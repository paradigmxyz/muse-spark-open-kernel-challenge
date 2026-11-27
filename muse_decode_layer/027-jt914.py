# okc: problem=muse_decode_layer
"""SGLang's decoder layer (baseline.py) with the sibling problems' wins folded in.

  dense projections   bf16_proj v31's clean kernel families on its table's shapes: a register-direct GEMV on a
                      lossless 12-bit weight format (zfmt), register-direct small GEMMs, TMA + wgmma GEMMs at
                      16 to 128 tokens, and pinned cublasLt algorithms; cuBLAS elsewhere. From 9 to 32 tokens the
                      router's BF16 hi + lo pair runs as two weight streams into one FP32 accumulator. Up to 8
                      tokens SGLang feeds the router the FP32 pre-norm output, so there it runs as an FP32
                      skinny kernel: FP32 weights and activations, FP32 FMAs, each weight row streamed once.
                      Up to 32 tokens the router, the routing and the pooler run as one launch, whose
                      pooler epilogue applies the pre-expert norm's gain and the experts its 1 / rms.
  experts             moe_w4a16 v11: at 1 token a dynamic-claim pair of PDL-chained persistent kernels, up to 16
                      a CUDA swap-AB weight-streaming kernel (one persistent grid, grid barrier), from 32
                      CUDA wgmma grouped GEMMs with the weights in registers (at 32 fed by the fused
                      pooler-router with the 1 / rms in the GEMM1 units, the real tiles' CTAs first, so each
                      expert streams once; our own design), all on losslessly repacked
                      NVFP4 weights with SwiGLU, the post-expert norm and the weighted sum fused in.

  attention glue      one Triton kernel does the QK-norm, RoPE on sliding layers, the FP8 q, and the FP8 k
                      and v stores to the step's cache rows (SGLang's kernel with its kv_store path, writing
                      every slot, plus the cache scales), replacing the QK-norm, three casts and
                      store_cache.
  expert glue         one Triton kernel does the pre-expert RMSNorm and turns the routed ids into local ids,
                      replacing F.rms_norm, the id arithmetic and the expert_map gather.
  boundaries          at 1, 8, 16 and 32 tokens SGLang's multi-CTA cluster norm-residual kernel; up to 8
                      tokens the unpooler writes its 1,024 columns into a buffer made with zeros in prepare.
  attention           attention_decode v55's kernels and its own dispatch for them: cluster kernels on page-1
                      sliding layers and on page-1 full layers below 8 requests, Triton split kernels, a
                      stream-K swap-AB decode kernel and an FP8-PV stream-K verify kernel on full layers; where
                      the sibling falls back to SGLang's chain, the layer's fused QK-norm store, then FA3.

Everything else runs as baseline.py does."""
# CUDA text shared verbatim by several sources below, each written as a concatenation of its pieces.
_SOFTMAX_FP8_BLOCK = r"""__device__ __forceinline__ void softmax_fp8(float* s, uint32_t* p, float* nb, float* has, float* o,
float sl, bool force, bool mask, int tbase, int hi, int lo0, int lo1, int lq) {
if (mask) {
const int c0 = tbase + lq;
#pragma unroll
for (int g = 0; g < 8; ++g)
#pragma unroll
for (int e = 0; e < 2; ++e) {
int tk = c0 + 8 * g + e;
if (tk > hi || tk <= lo0) s[4 * g + e] = -CUDART_INF_F;
if (tk > hi || tk <= lo1) s[4 * g + 2 + e] = -CUDART_INF_F;
}
}
#pragma unroll
for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
}
if (__any_sync(0xffffffff, force || mx[0] > RESC_AT || mx[1] > RESC_AT)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -CUDART_INF_F;
const float d = (has[k] != 0.f ? mx[k] > RESC_AT : vis) ? mx[k] - RESC_TO : 0.f;
const float alpha = exp2f(-d);
if (vis) has[k] = 1.f;
nb[k] -= d;
#pragma unroll
for (int g = 0; g < 8; ++g) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
#pragma unroll
for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
}
}
#pragma unroll
for (int i = 0; i < 32; ++i) s[i] = exp2f(s[i]);
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const float* x = s + 16 * kk;
p[4 * kk] = e4m3x4(x[0], x[1], x[4], x[5]);
p[4 * kk + 1] = e4m3x4(x[2], x[3], x[6], x[7]);
p[4 * kk + 2] = e4m3x4(x[8], x[9], x[12], x[13]);
p[4 * kk + 3] = e4m3x4(x[10], x[11], x[14], x[15]);
}
}
"""
_FULL_CLUSTER_BLOCK = r"""void full_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor k_cache,
torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor po, torch::Tensor pml, double qk_scale, int64_t q_len, int64_t cluster, int64_t nmax,
int64_t loop, int64_t push, int64_t la, int64_t G, int64_t P) {
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
const int batch = seq_lens.size(0);
#define FCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) { \
g101f::launch_full<L, C, N, LP, PU, LA>(qkv.data_ptr(), \
seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), k_cache.data_ptr(), \
v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), \
po.data_ptr<float>(), pml.data_ptr<float>(), (float)qk_scale, batch, (int)G, (int)P, stream); return; }
FCALLS
throw std::runtime_error("no full_cluster instance");
}
void full_merge(torch::Tensor po, torch::Tensor pml, torch::Tensor qkv, torch::Tensor v_scale, torch::Tensor out,
"""
_FULL_CLUSTER_KERNEL_BODY_2 = r"""vtr(doff + ((k + 1) & 1) * TCL8_VT);
}
wg_wait<0>();
}
}
} else {
tcl8_run<LOOP - 1>(ntiles, land, mask, kd, vr, q_lo, sbase + S::OFF_VH + wg * 2 * TCL8_VT, h, w, lane, 3 + wg,
sl, o, nb);
}
lsum[0] = o[32];
lsum[1] = o[34];
}
G5S(3) G5C(9) G5V(7, ntiles)
if constexpr (!PUSH) {
__syncthreads();
float* St = reinterpret_cast<float*>(smem + S::OFF_ST);
float2* Sml = reinterpret_cast<float2*>(smem + S::OFF_ST + 2 * 128 * 68 * 4);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float lk = lsum[k];
const int R = (2 * w + k) * 16 + h * 8 + g;
float* row = St + (s * 128 + R) * 68 + 2 * t;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8) *reinterpret_cast<float2*>(row + 8 * g8) = make_float2(o[4 * g8 + 2 * k], o[4 * g8 + 2 * k + 1]);
if (t == 0) Sml[s * 128 + R] = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
}
fence_async();
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
if constexpr (S::OVL) {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int R = (tid >> 4) + 32 * it, qd = tid & 15;
const float2 a0 = Sml[R], a1 = Sml[128 + R];
const float M = fmaxf(a0.x, a1.x), f0 = exp2f(a0.x - M), f1 = exp2f(a1.x - M);
const float4 o0 = *reinterpret_cast<const float4*>(St + R * 68 + 4 * qd);
const float4 o1 = *reinterpret_cast<const float4*>(St + (128 + R) * 68 + 4 * qd);
const int owner = R % C, rec = (R / C) * SRC + rank;
const uint32_t rbar = mapa(bar, owner);
push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * qd) * 4, owner),
make_float4(o0.x * f0 + o1.x * f1, o0.y * f0 + o1.y * f1, o0.z * f0 + o1.z * f1, o0.w * f0 + o1.w * f1), rbar);
if (qd == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, a0.y * f0 + a1.y * f1, rbar);
}
"""
_LDG_BODY = r"""const int row = n + (i >> 3);
*reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
}
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= ROWS + 2 * L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
int tok;
if (job < ROWS) tok = job >> 4;
else if (!is_v) tok = (job - ROWS) >> 1;
else tok = (job - ROWS - 2 * L) >> 1;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + tok);
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
"""
_ZBODY_BODY = r"""#pragma unroll
for (int s = 0; s < STAGES; s++)
if (s < KGW) fetch(s, s);
for (int i0 = 0; i0 < KGW; i0 += STAGES)
#pragma unroll
for (int s = 0; s < STAGES; s++) consume(s, i0 + s, true);
} else if constexpr (SCHED == 2) {
#pragma unroll
for (int s = 0; s < STAGES; s++) fetch(s, s);
for (int i0 = 0; i0 < KGW; i0 += 2 * STAGES) {
#pragma unroll
for (int s = 0; s < STAGES; s++)
if (i0 + STAGES + s < KGW) fetch(STAGES + s, i0 + STAGES + s);
#pragma unroll
for (int s = 0; s < STAGES; s++) consume(s, i0 + s, false);
#pragma unroll
for (int s = 0; s < STAGES; s++)
if (i0 + 2 * STAGES + s < KGW) fetch(s, i0 + 2 * STAGES + s);
#pragma unroll
for (int s = 0; s < STAGES; s++)
if (i0 + STAGES + s < KGW) consume(STAGES + s, i0 + STAGES + s, false);
}
} else {
for (int i0 = 0; i0 < KGW; i0 += STAGES) {
#pragma unroll
for (int s = 0; s < STAGES; s++) fetch(s, i0 + s);
#pragma unroll
for (int s = 0; s < STAGES; s++) consume(s, i0 + s, false);
}
}
#pragma unroll
for (int nb = 0; nb < NB; nb++)
part[kq * SLOTS + (rbl * NB + nb) * 32 + lane] = make_float4(c[nb][0], c[nb][1], c[nb][2], c[nb][3]);
}
__syncthreads();
float4 v[PER];
#pragma unroll
for (int p = 0; p < PER; p++) {
const int sl = tid + p * THREADS;
v[p] = make_float4(0.f, 0.f, 0.f, 0.f);
if (sl < SLOTS) {
#pragma unroll
for (int q = 0; q < NKQ; q++) {
const float4 u = part[q * SLOTS + sl];
v[p].x += u.x; v[p].y += u.y; v[p].z += u.z; v[p].w += u.w;
}
if constexpr (Rec::EXC) {
const int b = sl / (NB * 32), tok = (sl / 32) % NB * 8 + 2 * (sl & 3), r = (sl & 31) >> 2;
v[p].x += ecorr[b][r][tok];
v[p].y += ecorr[b][r][tok + 1];
v[p].z += ecorr[b][r + 8][tok];
v[p].w += ecorr[b][r + 8][tok + 1];
}
}
}
const size_t n0 = (size_t)rg * TW;
if (S == 1) {
"""
_ZBODY_BODY_2 = r"""const bf16* xb = x + g0 * 64 + 8 * t;
int xrow[NB];
#pragma unroll
for (int nb = 0; nb < NB; nb++) xrow[nb] = min(nb * 8 + g, M - 1) * K;
float c[NB][4];
#pragma unroll
for (int nb = 0; nb < NB; nb++) c[nb][0] = c[nb][1] = c[nb][2] = c[nb][3] = 0.f;
constexpr int SLOTS_W = SCHED == 2 ? 2 * STAGES : STAGES;
uint4 ring[SLOTS_W][Rec::CHUNKS];
uint4 xring[XRING ? SLOTS_W : 1][NB][2];
auto fetch = [&](int s, int gi) {
#pragma unroll
for (int ch = 0; ch < Rec::CHUNKS; ch++) ring[s][ch] = ldg_stream(wp + ((size_t)gi * Rec::CHUNKS + ch) * 32);
if constexpr (XRING) {
#pragma unroll
for (int nb = 0; nb < NB; nb++) {
xring[s][nb][0] = ldg_x(xb + xrow[nb] + gi * 64);
xring[s][nb][1] = ldg_x(xb + xrow[nb] + gi * 64 + 32);
}
}
};
auto consume = [&](int s, int gi, bool refill) {
uint4 xv[NB][2];
#pragma unroll
for (int nb = 0; nb < NB; nb++) {
if constexpr (XRING) {
xv[nb][0] = xring[s][nb][0];
xv[nb][1] = xring[s][nb][1];
} else {
xv[nb][0] = ldg_x(xb + xrow[nb] + gi * 64);
xv[nb][1] = ldg_x(xb + xrow[nb] + gi * 64 + 32);
}
}
const uint4 f[4] = {Rec::template frag<0>(ring[s], base4), Rec::template frag<1>(ring[s], base4),
Rec::template frag<2>(ring[s], base4), Rec::template frag<3>(ring[s], base4)};
if (refill && gi + STAGES < KGW) fetch(s, gi + STAGES);
#pragma unroll
for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[0], xv[nb][0].x, xv[nb][1].x);
#pragma unroll
for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[1], xv[nb][0].y, xv[nb][1].y);
#pragma unroll
for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[2], xv[nb][0].z, xv[nb][1].z);
#pragma unroll
for (int nb = 0; nb < NB; nb++) mma_bf16(c[nb], f[3], xv[nb][0].w, xv[nb][1].w);
};
"""
_LAUNCH_MERGE_BLOCK = r"""const float weight = exp2f(ml[i].x - M) * ml[i].y;
ls += weight;
const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
a.x += weight * x.x; a.y += weight * x.y;
a.z += weight * y.x; a.w += weight * y.y;
}
*reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
if (q == 0) Sml[pg] = make_float2(M, ls);
__syncthreads();
if (tid >= 32) return;
float Mx = -1e30f;
#pragma unroll
for (int g2 = 0; g2 < NG; g2++) Mx = fmaxf(Mx, Sml[g2].x);
float lt = 0.f;
float2 at = make_float2(0.f, 0.f);
#pragma unroll
for (int g2 = 0; g2 < NG; g2++) {
const float w = exp2f(Sml[g2].x - Mx);
lt += w * Sml[g2].y;
const float2 v = *reinterpret_cast<const float2*>(&So[g2][2 * tid]);
at.x += w * v.x; at.y += w * v.y;
}
const float f = vs / lt;
at.x *= f; at.y *= f;
float ss = at.x * at.x + at.y * at.y;
#pragma unroll
for (int k = 1; k < 32; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
const __nv_bfloat162 value = __floats2bfloat162_rn(at.x * rn * gate_sig.x, at.y * rn * gate_sig.y);
*(reinterpret_cast<uint32_t*>(out + (int64_t)tok * 1024 + head * 64) + output_pair) =
*reinterpret_cast<const uint32_t*>(&value);
G5M(2)
}
template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
int ncl, int tokens, bool hog, cudaStream_t stream) {
"""
_PACK_F16X2_BLOCK = r"""uint32_t x0, x1, x2, x3;
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
: "r"(vst + r * 128 + (((4 * h + ci) ^ sw) << 4)));
uint32_t y[8];
asm("{\n.reg .b16 a, b, c, d, e, f, g, h;\n"
"mov.b32 {a, b}, %8;\nmov.b32 {c, d}, %9;\nmov.b32 {e, f}, %10;\nmov.b32 {g, h}, %11;\n"
"cvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\ncvt.rn.f16x2.e4m3x2 %2, c;\ncvt.rn.f16x2.e4m3x2 %3, d;\n"
"cvt.rn.f16x2.e4m3x2 %4, e;\ncvt.rn.f16x2.e4m3x2 %5, f;\ncvt.rn.f16x2.e4m3x2 %6, g;\ncvt.rn.f16x2.e4m3x2 %7, h;\n}"
: "=r"(y[0]), "=r"(y[1]), "=r"(y[2]), "=r"(y[3]), "=r"(y[4]), "=r"(y[5]), "=r"(y[6]), "=r"(y[7])
: "r"(x0), "r"(x1), "r"(x2), "r"(x3));
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci) ^ sw) << 4)),
"r"(y[0]), "r"(y[1]), "r"(y[2]), "r"(y[3]) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(vt + r * 128 + (((2 * ci + 1) ^ sw) << 4)),
"r"(y[4]), "r"(y[5]), "r"(y[6]), "r"(y[7]) : "memory");
}
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
__device__ __forceinline__ float2 sum_f16x2(uint32_t x) {
return __half22float2(*reinterpret_cast<__half2*>(&x));
}
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) {
uint32_t r;
asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
"""
_FULL_MERGE_KERNEL_BODY = r"""}
}
*reinterpret_cast<float4*>(&So[pg][4 * q]) = a;
if (q == 0) Sml[pg] = make_float2(M, ls);
__syncthreads();
if (tid >= 16) return;
float Mx = -1e30f;
#pragma unroll
for (int g2 = 0; g2 < NG; g2++) Mx = fmaxf(Mx, Sml[g2].x);
float lt = 0.f;
float4 at = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int g2 = 0; g2 < NG; g2++) {
const float w = exp2f(Sml[g2].x - Mx);
lt += w * Sml[g2].y;
const float4 v = *reinterpret_cast<const float4*>(&So[g2][4 * q]);
at.x += w * v.x; at.y += w * v.y; at.z += w * v.z; at.w += w * v.w;
}
const float f = vs / lt;
at.x *= f; at.y *= f; at.z *= f; at.w *= f;
float ss = at.x * at.x + at.y * at.y + at.z * at.z + at.w * at.w;
#pragma unroll
for (int k = 1; k < 16; k <<= 1) ss += __shfl_xor_sync(0xffffu, ss, k);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + eps);
const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
auto sg = [](float x) { return 1.f / (1.f + __expf(-x)); };
__nv_bfloat162 y01 = __floats2bfloat162_rn(at.x * rn * sg(g01.x), at.y * rn * sg(g01.y));
__nv_bfloat162 y23 = __floats2bfloat162_rn(at.z * rn * sg(g23.x), at.w * rn * sg(g23.y));
uint2 yo;
yo.x = *reinterpret_cast<uint32_t*>(&y01);
yo.y = *reinterpret_cast<uint32_t*>(&y23);
*(reinterpret_cast<uint2*>(out + (int64_t)tok * 1024 + head * 64) + q) = yo;
G5M(2)
}
"""
_MMA_F16_BLOCK = r"""__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t pair) {
__half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
"""
_LDG_BLOCK = r"""const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int njobs = last ? JOBS : ROWS;
uint4 raw[JIT];
int64_t loc[JIT];
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
int tok, col;
if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
uint2 graw[GIT];
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const int R = rank + C * slot;
graw[it] = make_uint2(0, 0);
if (slot < RPR)
graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
}
"""
_CVTA_GENERIC_TO_SHARED_BLOCK = r"""const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = Shape<L, C>;
constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR;
constexpr int NIT = (S::PER + 31) / 32;
constexpr int JOBS = ROWS + 4 * L;
constexpr int JIT = (JOBS + 31) / 32;
constexpr int GIT = (RPR + 15) / 16;
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* Ks = smem;
uint8_t* Vs = smem + S::OFF_V;
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
float* Sl = Mx + 64;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int b = blockIdx.x / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - 1);
"""
_DIM3_HEAD = r"""if (L == 1) {
float* Sb = reinterpret_cast<float*>(Ks);
if (t == 0) Mx[s * 16 + R0] = m[0];
__syncthreads();
const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
const float f = exp2f(m[0] - M);
#pragma unroll
for (int c = 0; c < 4; c++)
*reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
if (t == 0) Sl[s * 16 + R0] = l[0] * f;
__syncthreads();
const int R = tid >> 4, q = tid & 15;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int sl = 0; sl < 4; sl++) {
const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}
const int owner = R % C, rec = (R / C) * C + rank;
const uint32_t rbar = mapa(bar, owner);
push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
if (q == 0) {
const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
}
"""
_FULL_MERGE_TERMINAL128_KERNEL_BODY = r"""__shared__ float So[NG][64];
__shared__ float2 Sml[NG];
const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
const int tid = threadIdx.x, q = tid & 15, pg = (tid >> 4) & 15;
const int u = tid & 31;
const int output_pair = (u & 16) | ((u & 3) << 2) | ((u >> 2) & 3);
G5M(0)
#ifdef G5STAMP
if (threadIdx.x == 0) { int sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); g5_mg[blockIdx.x * 4 + 3] = sm_; }
#endif
const uint32_t graw = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + output_pair);
const float vs = __ldg(vsp);
float2 gate_sig = make_float2(0.f, 0.f);
if (tid < 32) {
const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw));
gate_sig.x = 1.f / (1.f + __expf(-gate.x));
gate_sig.y = 1.f / (1.f + __expf(-gate.y));
}
asm volatile("" :: "f"(gate_sig.x), "f"(gate_sig.y) : "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
G5M(1)
static_assert(NG == 16, "this static-128 merge requires sixteen source groups");
"""
_PRMT_BLOCK = r"""__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)
| (__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16);
}
__device__ __forceinline__ void wgmma_e4m3_n72_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {OREGS}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
: OCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void pv_fp8(float* o, const uint32_t* p, uint32_t vt) {
wg_fence();
wgmma_e4m3_n72_rs(o, p, desc_il(vt));
wgmma_e4m3_n72_rs(o, p + 4, desc_il(vt + 256));
wg_commit();
}
"""
_SET_PDL_BLOCK = r"""
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
static int g_cpol = 0;
void set_cpol(int64_t p) { g_cpol = (int)p; }
__host__ inline void add_cpol(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
if (g_cpol == 0) return;
attr[cfg.numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[cfg.numAttrs].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_cpol;
cfg.numAttrs += 1;
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <math_constants.h>
namespace g101f {
__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
"""
_DIM3_BLOCK = r"""static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * C, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
(uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_cluster launch failed: ") + cudaGetErrorString(err));
}
}
"""
_DIM3_HEAD_2 = r"""acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
}
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
if (valid) {
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
}
}
"""
_FULL_CLUSTER_KERNEL_BODY_3 = r"""auto land = [&](const int k) {
if constexpr (S::TRICKLE) {
const int kn = k + LA;
if (kn < NTU) {
const int* PG = reinterpret_cast<const int*>(smem + S::OFF_PG);
const int r0 = 64 * (s + 2 * kn) + lr8;
issue8(kn, r0 < n_c ? PG[r0] : 0, r0 + 32 < n_c ? PG[r0 + 32] : 0);
}
asm volatile("cp.async.commit_group;\n" ::);
cp_wait<LA>();
} else {
[&]<int... K>(std::integer_sequence<int, K...>) { ((NTU - 1 - k == K ? cp_wait<K>() : void()), ...); }(
std::make_integer_sequence<int, NTU>{});
}
fence_async();
named_sync(7 + wg, 128);
if (k == 0) { G5S(2) G5C(8) }
};
float o[LOOP == 0 ? 32 : 36], nb[2] = {0.f, 0.f}, lsum[2];
int ntiles = 0;
if constexpr (LOOP == 0) {
const uint32_t vt = sbase + S::OFF_VH + wg * 8192, v_lo = desc_lo(vt);
float sacc[32], has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
uint32_t p[16];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
auto tile = [&](const int i, auto masked, const bool first) {
"""
_FULL_CLUSTER_KERNEL_BODY_4 = r"""}
}
const int lr = lane & 7, li = lane >> 3;
const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
float m = -1e30f, l = 0.f, o[4][2][4];
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int par = 0; par < 2; par++)
#pragma unroll
for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
auto step = [&](const int kr, auto masked) {
uint32_t kq[4][4], vq[4][4];
#pragma unroll
for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
ldsm4t(vq[0], voff + kr * 128);
ldsm4t(vq[1], voff2 + kr * 128);
ldsm4t(vq[2], voff + (kr + 16) * 128);
ldsm4t(vq[3], voff2 + (kr + 16) * 128);
float sc[4][4];
#pragma unroll
for (int nt = 0; nt < 4; nt++) {
#pragma unroll
for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
"""

_SWZ_BLOCK = (r"""}
__device__ __forceinline__ int swz(int row, int byte) {
return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15);
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
return r;
}
__device__ __forceinline__ void push4(uint32_t raddr, float4 v, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void push2(uint32_t raddr, float a, float b, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
::"r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
template <int L, int C>
struct Shape {
static constexpr int W = 2048;
static constexpr int ROWS = L * 16;
static constexpr int PER = (W - 1 + L + C - 1) / C;
static constexpr int NROW = (PER + 31) / 32 * 32;
static constexpr int RPR = ROWS / C;
static constexpr int RECV = RPR * C;
static constexpr int OFF_V = NROW * 128;
static constexpr int OFF_Q = 2 * NROW * 128;
static constexpr int OFF_RO = OFF_Q + ROWS * 64;
static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
static constexpr int OFF_MX = OFF_RML + RECV * 8;
static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
static constexpr int SMEM = OFF_BAR + 16;
};
template <int L, int C>
__global__ void __launch_bounds__(256, 1) slide_cluster_kernel(
""" + _CVTA_GENERIC_TO_SHARED_BLOCK + r"""const int per = (ncached + L + C - 1) / C;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? L : 0);
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NIT];
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int row = (tid >> 3) + 32 * it;
pg[it] = row < n_c ? __ldg(pt + row) : 0;
}
""" + _LDG_BLOCK + r"""if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * 264));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int row = (tid >> 3) + 32 * it;
if (row < n_c) {
const int64_t src = (int64_t)pg[it] * 128 + part * 16;
const uint32_t off = row * 128 + ((part ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
asm volatile("cp.async.commit_group;\n" ::);
for (int i = tid; i < (((n + 31) & ~31) - n) * 8; i += 256) {
""" + _LDG_BODY + r"""*reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
} else {
const int h = (job - ROWS) & 1;
uint8_t* cache = is_v ? vc : kc;
uint8_t* rows = is_v ? Vs : Ks;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
}
}
__syncthreads();
""")
_LAUNCH_SLIDE_BLOCK = (_DIM3_HEAD + r"""} else {
#pragma unroll
for (int half = 0; half < 2; half++) {
const int R = half ? R1 : R0;
const int owner = R % C, rec = (R / C) * C + rank;
const uint32_t rbar = mapa(bar, owner);
const uint32_t ro = mapa(sbase + S::OFF_RO + (rec * 64 + 4 * t) * 4, owner);
#pragma unroll
for (int c = 0; c < 4; c++)
push4(ro + 64 * c, make_float4(o[c][0][half * 2], o[c][1][half * 2], o[c][0][half * 2 + 1],
o[c][1][half * 2 + 1]), rbar);
if (t == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), m[half], l[half], rbar);
}
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
const int qd = tid & 15;
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const bool valid = slot < RPR;
const int sv = valid ? slot : 0;
const int R = rank + C * sv;
float2 ml[C];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < C; c++) {
ml[c] = Rml[sv * C + c];
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float w = exp2f(ml[c].x - M);
ls += w * ml[c].y;
const float4 v = *reinterpret_cast<const float4*>(Ro + (sv * C + c) * 64 + 4 * qd);
""" + _DIM3_HEAD_2 + r"""}
template <int L, int C>
void launch_slide(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
constexpr int SMEM = Shape<L, C>::SMEM;
auto kern = slide_cluster_kernel<L, C>;
""" + _DIM3_BLOCK + r"""#define INST(L, C) template void launch_slide<L, C>(const void*, const int*, const int*, int, const float*, void*, void*, \
const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);
""")
_SLIDE_CLUSTER_KERNEL_BODY_2 = r"""constexpr int SL = L == 1 ? 4 : 1;
const int h = warp & 1;
const int s = L == 1 ? warp >> 1 : 0;
const int mt = L == 1 ? 0 : warp >> 1;
const float scale = qk_scale * ksc;
const int R0 = L == 1 ? h * 8 + g : (2 * mt) * 16 + h * 8 + g;
const int R1 = R0 + 16;
uint32_t qf[4][4];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
const uint32_t* q1 = reinterpret_cast<const uint32_t*>(Qs + (L == 1 ? R0 : R1) * 64);
#pragma unroll
for (int kc = 0; kc < 4; kc++) {
const uint32_t w0 = q0[kc * 4 + t], w1 = L == 1 ? 0u : q1[kc * 4 + t];
qf[kc][0] = e4m3x2_to_h2(w0);
qf[kc][1] = e4m3x2_to_h2(w1);
qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
qf[kc][3] = e4m3x2_to_h2(w1 >> 16);
}
}
asm volatile("cp.async.wait_all;\n" ::: "memory");
__syncthreads();
const int lr = lane & 7, li = lane >> 3;
const uint32_t koff = sbase + lr * 128 + (((h * 4 + li) ^ lr) << 4);
const uint32_t voff = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + (li >> 1)) ^ lr) << 4);
const uint32_t voff2 = sbase + S::OFF_V + ((li & 1) * 8 + lr) * 128 + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][2][4];
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int par = 0; par < 2; par++)
#pragma unroll
for (int e = 0; e < 4; e++) o[c][par][e] = 0.f;
const int jmax = L - 1;
const int nstep = (n + 31) >> 5;
auto step = [&](const int kr, auto masked) {
uint32_t kq[4][4], vq[4][4];
#pragma unroll
for (int nt = 0; nt < 4; nt++) ldsm4(kq[nt], koff + (kr + nt * 8) * 128);
ldsm4t(vq[0], voff + kr * 128);
ldsm4t(vq[1], voff2 + kr * 128);
ldsm4t(vq[2], voff + (kr + 16) * 128);
ldsm4t(vq[3], voff2 + (kr + 16) * 128);
float sc[4][4];
#pragma unroll
for (int nt = 0; nt < 4; nt++) {
#pragma unroll
for (int e = 0; e < 4; e++) sc[nt][e] = 0.f;
#pragma unroll
for (int kc = 0; kc < 4; kc++)
mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
}
constexpr int HALVES = L == 1 ? 1 : 2;
#pragma unroll
for (int half = 0; half < HALVES; half++) {
const int p = seq + (L == 1 ? 0 : 2 * mt + half);
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
float v = sc[nt][half * 2 + e];
if constexpr (decltype(masked)::value) {
const int idx = kr + nt * 8 + 2 * t + e;
const int kpos = c0 + idx;
v = (idx < n && kpos <= p && kpos > p - W) ? v : -INFINITY;
sc[nt][half * 2 + e] = v;
}
mx = fmaxf(mx, v);
}
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
const float mnew = fmaxf(m[half], mx * scale);
const float alpha = exp2f(m[half] - mnew);
m[half] = mnew;
float sum = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const float pe = exp2f(fmaf(sc[nt][half * 2 + e], scale, -mnew));
sc[nt][half * 2 + e] = pe;
sum += pe;
}
l[half] = l[half] * alpha + sum;
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int par = 0; par < 2; par++) {
o[c][par][half * 2] *= alpha;
o[c][par][half * 2 + 1] *= alpha;
}
}
#pragma unroll
for (int ks = 0; ks < 2; ks++) {
const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), L == 1 ? 0u : pack_h2(sc[2 * ks][2], sc[2 * ks][3]),
pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]),
L == 1 ? 0u : pack_h2(sc[2 * ks + 1][2], sc[2 * ks + 1][3])};
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
for (int par = 0; par < 2; par++) {
const uint32_t sel = par ? 0x31u : 0x20u;
mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
}
}
}
};
for (int tt = s; tt < nstep; tt += SL) {
const int kr = tt * 32;
if (kr + 32 <= n && c0 + kr > seq + jmax - W && c0 + kr + 31 <= seq) step(kr, std::false_type{});
else step(kr, std::true_type{});
}
#pragma unroll
for (int half = 0; half < 2; half++) {
l[half] += __shfl_xor_sync(0xffffffffu, l[half], 1);
l[half] += __shfl_xor_sync(0xffffffffu, l[half], 2);
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
"""
_NAMED_SYNC_BLOCK = (r"""__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgmma_e4m3(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, %32, %33, p, 1, 1;\n}\n"
: QCONS : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
: QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void qk(float* s, uint32_t q_lo, uint32_t k_lo) {
wg_fence();
wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
wg_commit();
}
__device__ __forceinline__ void v_to_f16(uint32_t vt, uint32_t vst, int h, int t) {
const int r = t & 63, sw = r & 7;
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int ci = (t >> 6) + 2 * k;
""" + _PACK_F16X2_BLOCK)

_LDSM4_BLOCK = (r"""__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t addr) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
__half2 h = __floats2half2_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t pair) {
__half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(pair & 0xffffu), __NV_E4M3);
return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__device__ __forceinline__ uint32_t f2_to_e4m3x2(float lo, float hi) {
return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
""" + _SWZ_BLOCK + _SLIDE_CLUSTER_KERNEL_BODY_2 + _LAUNCH_SLIDE_BLOCK)
_FENCE_ASYNC_BLOCK = (r"""__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
""" + _NAMED_SYNC_BLOCK + r"""__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
hs[0] = hs[1] = 0;
#pragma unroll
for (int g = 0; g < 8; ++g)
#pragma unroll
for (int k = 0; k < 2; ++k) {
p[2 * g + k] = pack_f16x2(exp2f(x[4 * g + 2 * k]), exp2f(x[4 * g + 2 * k + 1]));
hs[k] = hadd2(hs[k], p[2 * g + k]);
}
}
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
float sl, bool force) {
#pragma unroll
for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
}
if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
const bool vis = mx[k] != -INFINITY;
const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
const float alpha = exp2f(-d);
if (vis) has[k] = 1.f;
nb[k] -= d;
l[k] *= alpha;
#pragma unroll
for (int g = 0; g < 8; ++g) {
s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d;
o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
}
}
}
uint32_t hs[2];
exp_pack(s, p, hs);
#pragma unroll
for (int k = 0; k < 2; ++k) {
float2 f = sum_f16x2(hs[k]);
l[k] += f.x + f.y;
}
}
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
wg_commit();
}
TCL8_BLOCK
#ifdef G5STAMP
__device__ long long g5_st[256 * 4 * 16];
#define G5S(e) if ((tid & 127) == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g5_st[(blockIdx.x * 4 + (tid >> 7)) * 16 + (e)] = t_; }
#define G5C(e) if ((tid & 127) == 0) g5_st[(blockIdx.x * 4 + (tid >> 7)) * 16 + (e)] = clock64();
#define G5V(e, v) if ((tid & 127) == 0) g5_st[(blockIdx.x * 4 + (tid >> 7)) * 16 + (e)] = (v);
__device__ long long g5_mg[256 * 4];
#define G5M(e) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); g5_mg[blockIdx.x * 4 + (e)] = t_; }
void g5_stamps(long long* dst) { cudaMemcpyFromSymbol(dst, g5_st, sizeof(g5_st)); }
void g5_mstamps(long long* dst) { cudaMemcpyFromSymbol(dst, g5_mg, sizeof(g5_mg)); }
#else
#define G5S(e)
#define G5C(e)
#define G5V(e, v)
#define G5M(e)
#endif
""")
_SLIDE_CLUSTER_KERNEL_BODY = (_SLIDE_CLUSTER_KERNEL_BODY_2)
_OCCUPANCY_FULL_BLOCK = (r"""template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full() {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA>(C * 64, attr);
int num = 0;
cudaOccupancyMaxActiveClusters(&num, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>, &cfg);
return num;
}
template <int NG, int PER>
__global__ void __launch_bounds__(NG * 16) full_merge_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
int L, int ncl) {
__shared__ float So[NG][64];
__shared__ float2 Sml[NG];
const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
const int tid = threadIdx.x, q = tid & 15, pg = tid >> 4;
G5M(0)
#ifdef G5STAMP
if (threadIdx.x == 0) { int sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); g5_mg[blockIdx.x * 4 + 3] = sm_; }
#endif
const uint2 graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + q);
const float vs = __ldg(vsp);
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
G5M(1)
float M = -1e30f, ls = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
for (int c0 = 0; c0 < ncl; c0 += NG * PER) {
float2 ml[PER];
uint2 o[PER];
#pragma unroll
for (int i = 0; i < PER; i++) {
const int c = c0 + pg + NG * i;
const int64_t r = ((int64_t)(b * ncl + c) * L + j) * 16 + head;
ml[i] = c < ncl ? pml[r] : make_float2(-1e30f, 0.f);
o[i] = c < ncl ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0u, 0u);
}
float Mn = M;
#pragma unroll
for (int i = 0; i < PER; i++) Mn = fmaxf(Mn, ml[i].x);
const float sc = exp2f(M - Mn);
M = Mn;
ls *= sc;
a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
#pragma unroll
for (int i = 0; i < PER; i++) {
const float w = exp2f(ml[i].x - M) * ml[i].y;
ls += w;
const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
a.x += w * x.x; a.y += w * x.y; a.z += w * y.x; a.w += w * y.y;
""" + _FULL_MERGE_KERNEL_BODY)
_FULL_CLUSTER_KERNEL_BODY = r"""#pragma unroll
for (int k = 0; k < 2; ++k) {
const int R = (2 * w + k) * 16 + h * 8 + g;
const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
*reinterpret_cast<uint32_t*>(smem + S::OFF_VH + ((R % C) * RPR + R / C) * 128 + (((8 * j + 2 * t) * 2) ^ (C == 2 ? ((R & 7) << 4) : 0))) =
pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k], o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
}
}
}
fence_async();
__syncthreads();
asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
if (lane == 0 && warp < C) {
const uint32_t rbar = mapa(bar, warp);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, warp)), "r"(sbase + S::OFF_VH + warp * RPR * 128),
"n"(RPR * 128), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_BML + rank * RPR * 8, warp)), "r"(sbase + S::OFF_VH + ROWS * 128 + warp * RPR * 8),
"n"(RPR * 8), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
}
}
G5S(4)
if constexpr (S::M63_DIRECT_GLOBAL) {
G5S(6)
return;
}
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
if constexpr (L == 8) { G5S(5) }
const int qd = tid & 15;
const int64_t pbase = ((int64_t)b * (G / C) + cl) * ROWS;
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + NTH / 16 * it;
if (slot >= RPR) continue;
const int R = rank + C * slot;
float2 ml[SRC];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < SRC; c++) {
if constexpr (L == 8 && PUSH) ml[c] = reinterpret_cast<const float2*>(smem + S::OFF_BML)[c * RPR + slot];
else ml[c] = Rml[slot * SRC + c];
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < SRC; c++) {
const float w = exp2f(ml[c].x - M);
ls += w * ml[c].y;
if constexpr (L == 8 && PUSH) {
const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + (c * RPR + slot) * 128 + ((8 * qd) ^ (C == 2 ? ((R & 7) << 4) : 0)));
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
const float wl = w * ml[c].y;
acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
} else {
const float4 v = *reinterpret_cast<const float4*>(Ro + (slot * SRC + c) * 64 + 4 * qd);
acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
}
}
if constexpr (S::H16) {
const float r = ls > 0.f ? 1.f / ls : 0.f;
*reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(po) + (pbase + R) * 256 + 8 * qd) =
make_uint2(pack_f16x2(acc.x * r, acc.y * r), pack_f16x2(acc.z * r, acc.w * r));
} else {
*reinterpret_cast<float4*>(po + (pbase + R) * 64 + 4 * qd) = acc;
}
if (qd == 0) pml[pbase + R] = make_float2(M, ls);
}
if constexpr (L == 8 && PUSH) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
if constexpr (L == 8) { G5S(6) }
}
"""
_TCL8_RUN_BLOCK = r"""asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
}
}
}
template <int PIPE, class Land, class Mask, class KD, class VR>
__device__ __forceinline__ void tcl8_run(const int nt, Land land, Mask mask, KD kd, VR vr, const uint32_t q_lo,
const uint32_t vt, const int h, const int w, const int lane, const int wbar,
const float sl, float* o, float* nb) {
float has[2] = {0.f, 0.f};
uint32_t p[8];
if (nt == 0) return;
if constexpr (PIPE == 0) {
float s0[32];
#pragma unroll 1
for (int k = 0; k < nt; ++k) {
land(k);
qk(s0, q_lo, kd(k));
vt_e4m3_warp(vr(k), vt, h, w, lane);
fence_async();
named_sync(wbar, 128);
wg_wait<0>();
const bool m = mask(s0, k);
softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
pv_fp8(o, p, vt);
wg_wait<0>();
}
} else if constexpr (PIPE == 1) {
float s0[32], s1[32];
land(0);
qk(s0, q_lo, kd(0));
vt_e4m3_warp(vr(0), vt, h, w, lane);
wg_wait<0>();
auto step = [&](const int k, float* sc, float* sn, const uint32_t vc, const uint32_t vn) {
if (k + 1 < nt) {
land(k + 1);
qk(sn, q_lo, kd(k + 1));
vt_e4m3_warp(vr(k + 1), vn, h, w, lane);
}
const bool m = mask(sc, k);
softmax_fp8(sc, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
fence_async();
named_sync(wbar, 128);
pv_fp8(o, p, vc);
wg_wait<0>();
};
#pragma unroll 1
for (int k = 0; k < nt; k += 2) {
step(k, s0, s1, vt, vt + TCL8_VT);
if (k + 1 < nt) step(k + 1, s1, s0, vt + TCL8_VT, vt);
}
} else {
float s0[32];
land(0);
qk(s0, q_lo, kd(0));
vt_e4m3_warp(vr(0), vt, h, w, lane);
wg_wait<0>();
#pragma unroll 1
for (int k = 0; k < nt; ++k) {
const bool m = mask(s0, k);
softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
fence_async();
named_sync(wbar, 128);
pv_fp8(o, p, vt + (k & 1) * TCL8_VT);
if (k + 1 < nt) {
land(k + 1);
qk(s0, q_lo, kd(k + 1));
vt_e4m3_warp(vr(k + 1), vt + ((k + 1) & 1) * TCL8_VT, h, w, lane);
}
wg_wait<0>();
}
}
}
"""


import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict


import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.hopper import warpgroup_mma, warpgroup_mma_wait
from triton.language.extra.cuda import gdc_wait
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch import nn
from torch.utils.cpp_extension import _get_build_directory, load

from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual
from sglang.srt.layers.muse_spark_layers import (
MuseSpark1xNormPreservingResidualConnection,
MuseSpark1xRMSNorm,
MuseSpark1xRMSNormWithInputScale,
)


class Weights(TypedDict):
 qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
 o: torch.Tensor                   # bfloat16 [8192, 1024]
 attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
 pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
 router: torch.Tensor              # float32 [256, 8192]
 router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
 pooler: torch.Tensor              # bfloat16 [4096, 8192]
 pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
 w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
 w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
 w13_gs: torch.Tensor              # float32 [32]
 w2: torch.Tensor                  # uint8 [32, 4096, 2048]
 w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
 w2_gs: torch.Tensor               # float32 [32]
 post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
 unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
 post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
 ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
 next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
 batch: int            # B sequences
 q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
 tokens: int           # T = B * L, request-major
 hidden: int           # 8192
 num_q_heads: int      # 16 per GPU under TP8
 num_kv_heads: int     # 2
 head_dim: int         # 64
 page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
 window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
 rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
 qk_scale_factor: float
 sm_scale: float       # 1/8
 kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
 n_experts: int        # 256
 top_k: int            # 8
 local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
 stream: torch.Tensor      # float32 [T, 8192], the residual stream
 attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
 k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
 v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
 positions: torch.Tensor   # int64 [T], each new token's position
 cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
 cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
 cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
 scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
 k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
 v_scale: torch.Tensor     # float32 []
 page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
 seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
 local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
 config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
PROJ_TABLE_LAYER = {("unpooler", 8): ("small", ("small", 8, 1, 1, 32, 4, False, False, 0, 1, 1), 1),
("unpooler", 1): ("small", ("small", 1, 1, 1, 16, 4, False, False, 0, 1, 1), 1)}
ROUTER_PRIORITY_MIN_TOKENS = 2
T128 = 128
STACK128 = True
POOLSPLIT = 2
POOLSPLIT_PDL = False
FUSED_POOLER_ROUTER_MIN_TOKENS = 32
GROUPED_MIN_M = 32
GROUPED_COMPACT = True
ROUTE_PREP = True
ROUTE_PREP_EARLY = False
COMBINE_WARPS = 8
BOUNDARY_CLUSTER = {1: 16, 8: 8, 16: 16, 32: 16}
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0



_UNITS = []
_UNITS_BUILD = []
_TENSOR_VIEW = """#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>
#ifndef OKC_TENSOR_VIEW
#define OKC_TENSOR_VIEW
struct OkcTensor {
  void* p;
  int64_t n, d, sz[8], st[8];
  void* data_ptr() const { return p; }
  template <class T> T* data_ptr() const { return static_cast<T*>(p); }
  int64_t numel() const { return n; }
  int64_t dim() const { return d; }
  int64_t size(int64_t i) const { return sz[i < 0 ? i + d : i]; }
  int64_t stride(int64_t i) const { return st[i < 0 ? i + d : i]; }
};
cudaStream_t okc_current_stream();
#endif
"""
_TENSOR_KERNEL = """namespace torch { using Tensor = OkcTensor; }
namespace at { struct BFloat16; namespace cuda { inline cudaStream_t getCurrentCUDAStream() { return okc_current_stream(); } } }
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error("check failed: " #cond); } while (0)
"""
_TENSOR_BIND = """inline OkcTensor okc_view(const at::Tensor& t) {
  OkcTensor v;
  v.p = t.data_ptr();
  v.n = t.numel();
  v.d = t.dim();
  for (int64_t i = 0; i < v.d; ++i) { v.sz[i] = t.size(i); v.st[i] = t.stride(i); }
  return v;
}
cudaStream_t okc_current_stream() { return at::cuda::getCurrentCUDAStream(); }
"""


class _UnitFn:

 def __init__(self, unit, fn):
  self.unit, self.fn, self.f = unit, fn, None

 def __call__(self, *args, **kwargs):
  if self.f is None:
   _UNITS_BUILD[0].result()
   self.f = getattr(self.unit["ext"], self.unit["tag"] + "__" + self.fn)
  return self.f(*args, **kwargs)


class _UnitModule:
 def __init__(self, unit):
  self._unit = unit

 def __getattr__(self, fn):
  if fn.startswith("__"):
   raise AttributeError(fn)
  return _UnitFn(self._unit, fn)


def _unit(name, cpp_sources, cuda_sources=None, functions=(), extra_cflags=None, extra_cuda_cflags=None,
extra_ldflags=None, with_cuda=None, verbose=False):
 flags = list(extra_cuda_cflags or [])
 unit = {"tag": name, "cpp": cpp_sources if isinstance(cpp_sources, str) else "\n".join(cpp_sources),
 "cuda": cuda_sources if isinstance(cuda_sources, str) or cuda_sources is None else "\n".join(cuda_sources),
 "functions": list(functions), "defines": [f[2:].replace("=", " ", 1) for f in flags if f.startswith("-D")],
 "fast": "--use_fast_math" in flags, "ldflags": list(extra_ldflags or [])}
 _UNITS.append(unit)
 return _UnitModule(unit)


def _split_includes(text):
 includes, body = [], []
 for line in text.split("\n"):
  (includes if line.lstrip().startswith("#include") else body).append(line)
 return includes, "\n".join(body)


def _tensor_api(unit):
 return unit["cuda"] is not None and "torch::Tensor" in unit["cuda"]


def _unit_cuda(unit):
 includes, body = _split_includes(unit["cuda"])
 keep = [i for i in dict.fromkeys(includes) if "torch/" not in i and "ATen/" not in i]
 return ("\n".join(f"#define {d}" for d in unit["defines"]) + "\n#include <cuda.h>\n#include <cuda_runtime.h>\n"
 + "\n".join(keep) + "\n" + (_TENSOR_VIEW + _TENSOR_KERNEL if _tensor_api(unit) else "")
 + f"namespace {unit['tag']} {{\n{body}\n}}  // namespace {unit['tag']}\n")


def _adapters(decls):
 out, sigs = [], {}
 for ret, fn, params in re.findall(r"([\w:]+)\s+(\w+)\s*\(([^)]*)\)\s*;", decls):
  plist = [p.strip() for p in params.split(",") if p.strip()]
  if "torch::Tensor" not in params:
   out.append(f"{ret} {fn}({params});")
   continue
  args = ", ".join(f"okc_view({p.split()[-1]})" if p.split()[0] == "torch::Tensor" else p.split()[-1] for p in plist)
  out.append(f"{ret} {fn}({params.replace('torch::Tensor', 'OkcTensor')});\n"
  f"{ret} {fn}({params}) {{ return {fn}({args}); }}")
  sigs[fn] = f"{ret} (*)({', '.join(p.rsplit(None, 1)[0] for p in plist)})"
 return "\n".join(out), sigs


def _unit_write(path, text):
 if os.path.exists(path):
  with open(path) as f:
   if f.read() == text:
    return
 with open(path, "w") as f:
  f.write(text)


def _build_group(name, units, fast):
 build_dir = _get_build_directory(name, False)
 sources, includes, sections, defs = [], [], [], []
 for unit in units:
  if unit["cuda"] is not None:
   path = os.path.join(build_dir, f"{unit['tag']}.cu")
   _unit_write(path, _unit_cuda(unit))
   sources.append(path)
  inc, body = _split_includes(unit["cpp"])
  includes += inc
  sigs = {}
  if _tensor_api(unit):
   body, sigs = _adapters(body)
  sections.append("\n".join(f"#define {d}" for d in unit["defines"]) + f"\nnamespace {unit['tag']} {{\n{body}\n}}\n"
  + "\n".join(f"#undef {d.split()[0]}" for d in unit["defines"]))
  defs += [f'm.def("{unit["tag"]}__{fn}", torch::wrap_pybind_function('
  + (f'static_cast<{sigs[fn]}>(&{unit["tag"]}::{fn})' if fn in sigs else f'{unit["tag"]}::{fn}') + f'), "{fn}");'
  for fn in unit["functions"]]
 binding = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n" + "\n".join(dict.fromkeys(includes))
 + "\n" + _TENSOR_VIEW + _TENSOR_BIND + "\n".join(sections)
 + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + "\n".join(defs) + "\n}\n")
 path = os.path.join(build_dir, "binding.cpp")
 _unit_write(path, binding)
 ext = load(name=name, sources=[path] + sources, extra_cflags=["-O3", "-std=c++20"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
 + (["--use_fast_math"] if fast else []),
 extra_ldflags=sorted({f for u in units for f in u["ldflags"]}), build_directory=build_dir)
 for unit in units:
  unit["ext"] = ext


def _build_units():
 groups = [(f"okc_decode_layer_{VERSION}_{tag}", [u for u in _UNITS if u["fast"] == fast], fast)
 for tag, fast in (("fast", True), ("precise", False))]
 with ThreadPoolExecutor(len(groups)) as pool:
  for f in [pool.submit(_build_group, *g) for g in groups]:
   f.result()


VERSION = "v129"

PROJ_PDL = False
PDL_KEYS = ("qkv", "attn", "o", "b1", "fz", "fz_trig", "moe", "unp", "b2", "oz")
PDL_OFF = dict.fromkeys(PDL_KEYS, False)
_FRONT = ("qkv", "attn", "o", "b1", "fz", "fz_trig")
_G6 = ("qkv", "attn", "o", "b1", "fz", "fz_trig", "moe", "unp", "b2")
_PDL_SETS = {(t, full): _FRONT if t == 8 else _G6 for t in (1, 8, 16, 128) for full in (False, True)}
_PDL_SETS.update({(32, full): _G6[1:] + ("oz",) for full in (False, True)})
_PDL_SETS.update({(256, full): ("qkv", "attn", "b1", "moe", "b2") for full in (False, True)})
_PDL_SETS[(1, False)] = _G6 + ("oz",)
_PDL_SETS.update({(128, full): tuple(k for k in _G6 if k != "moe") for full in (False, True)})
_PDL_SETS[(32, False)] = _G6 + ("oz",)
_PDL_SETS.update({(8, full): _FRONT + ("unp",) for full in (False, True)})
PROJ_OVERRIDE = {("o", 32): ("zfmt", ("z", 4, 1, 4, 4, 1, False, 0), 1),
("o", 1): ("zfmt", ("z", 4, 4, 1, 4, 1, False, 3), 1)}
PDL_CFG = {key: {k: k in keys for k in PDL_KEYS} for key, keys in _PDL_SETS.items()}
FAT_BND = {128: ("nr", 512, True), 256: ("nr", 512, False)}
FAT_LARGEM = {
('o', 128): (64, 1, 1, 1, 2, False, True),
}

PDL_CUDA = r"""
#include <cuda_runtime.h>
#if OKC_PDL
#define PDL_WAIT() asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define PDL_WAIT()
#define PDL_TRIGGER()
#endif
inline void add_pdl(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, bool pdl) {
cfg.attrs = attr;
if (!pdl) return;
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs++;
}
"""

SMALL_SIG = "(const void* x, const void* w, const void* w2, void* out, float* ws, int* c, int m, int n, int k, int split, bool pdl, int ldo, cudaStream_t s)"

SMALL_CUDA = r"""
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace cg = cooperative_groups;
__device__ __forceinline__ void mma_bf16_16816(float* c, const uint32_t* a, const uint32_t* b) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ uint4 lds128(const void* p) {
const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s));
return v;
}
__device__ __forceinline__ uint4 ld_stream(const void* p) { return __ldcs(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void mma_free(float* c, const uint32_t* a, const uint32_t* b) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
inline void check_launch(cudaError_t err, const char* what) {
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string(what) + " launch failed: " + cudaGetErrorString(err));
}
}
template <int MT, int WARPS, int STAGES, int KS, bool TWO_W, bool OUT_F32>
__global__ void __launch_bounds__(WARPS * 32) skinny_gemm_kernel(
const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ w2,
void* __restrict__ out, int m, int n, int k, int kps) {
constexpr int NT = WARPS * 32;
constexpr int ROWS = WARPS * 8;
constexpr int MP = MT * 16;
constexpr int NW = TWO_W ? 2 : 1;
constexpr int CH = KS / 8;
constexpr int RS = KS * 2 + 64;
constexpr int W_STAGE = ROWS * RS;
constexpr int X_STAGE = MP * RS;
constexpr int STAGE = NW * W_STAGE + X_STAGE;
extern __shared__ __align__(128) uint8_t smem[];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane & 3, r = lane >> 2;
const int n_block = blockIdx.x * ROWS;
const int split = gridDim.y;
const int k_begin = blockIdx.y * kps;
const int nstages = kps / KS;
auto issue = [&](int s, int buf) {
uint8_t* base = smem + buf * STAGE;
const int k0 = k_begin + s * KS;
#pragma unroll
for (int c = tid; c < ROWS * CH; c += NT) {
const int row = c / CH, kc = c % CH;
cp_async16(base + row * RS + kc * 16, w + (size_t)(n_block + row) * k + k0 + kc * 8, 16);
if (TWO_W) cp_async16(base + W_STAGE + row * RS + kc * 16, w2 + (size_t)(n_block + row) * k + k0 + kc * 8, 16);
}
for (int c = tid; c < m * CH; c += NT) {
const int row = c / CH, kc = c % CH;
cp_async16(base + NW * W_STAGE + row * RS + kc * 16, x + (size_t)row * k + k0 + kc * 8, 16);
}
};
float acc[MT][4];
#pragma unroll
for (int t = 0; t < MT; t++)
#pragma unroll
for (int j = 0; j < 4; j++) acc[t][j] = 0.f;
#pragma unroll
for (int s = 0; s < STAGES - 1; s++) {
if (s < nstages) issue(s, s);
cp_async_commit();
}
for (int s = 0; s < nstages; s++) {
cp_async_wait<STAGES - 2>();
__syncthreads();
if (s + STAGES - 1 < nstages) issue(s + STAGES - 1, (s + STAGES - 1) % STAGES);
cp_async_commit();
const uint8_t* base = smem + (s % STAGES) * STAGE;
const uint8_t* wrow = base + (warp * 8 + r) * RS + g * 16;
const uint8_t* w2row = wrow + W_STAGE;
const uint8_t* xbase = base + NW * W_STAGE + r * RS + g * 16;
#pragma unroll
for (int st = 0; st < KS / 32; st++) {
const uint4 wv = lds128(wrow + st * 64);
const uint32_t b1[2] = {wv.x, wv.y}, b2[2] = {wv.z, wv.w};
uint4 w2v;
if (TWO_W) w2v = lds128(w2row + st * 64);
#pragma unroll
for (int t = 0; t < MT; t++) {
const uint4 xa = lds128(xbase + (t * 16) * RS + st * 64);
const uint4 xb = lds128(xbase + (t * 16 + 8) * RS + st * 64);
const uint32_t a1[4] = {xa.x, xb.x, xa.y, xb.y};
const uint32_t a2[4] = {xa.z, xb.z, xa.w, xb.w};
mma_bf16_16816(acc[t], a1, b1);
mma_bf16_16816(acc[t], a2, b2);
if (TWO_W) {
const uint32_t c1[2] = {w2v.x, w2v.y}, c2[2] = {w2v.z, w2v.w};
mma_bf16_16816(acc[t], a1, c1);
mma_bf16_16816(acc[t], a2, c2);
}
}
}
}
cp_async_wait<0>();
if (split == 1) {
#pragma unroll
for (int t = 0; t < MT; t++) {
const int col = n_block + warp * 8 + 2 * g;
const int m0 = t * 16 + r, m1 = m0 + 8;
if (OUT_F32) {
float* o = reinterpret_cast<float*>(out);
if (m0 < m) { o[(size_t)m0 * n + col] = acc[t][0]; o[(size_t)m0 * n + col + 1] = acc[t][1]; }
if (m1 < m) { o[(size_t)m1 * n + col] = acc[t][2]; o[(size_t)m1 * n + col + 1] = acc[t][3]; }
} else {
__nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out);
if (m0 < m) o[((size_t)m0 * n + col) >> 1] = __floats2bfloat162_rn(acc[t][0], acc[t][1]);
if (m1 < m) o[((size_t)m1 * n + col) >> 1] = __floats2bfloat162_rn(acc[t][2], acc[t][3]);
}
}
return;
}
__syncthreads();
float* red = reinterpret_cast<float*>(smem);
#pragma unroll
for (int t = 0; t < MT; t++) {
const int lr = warp * 8 + 2 * g;
const int m0 = t * 16 + r;
red[lr * MP + m0] = acc[t][0];
red[(lr + 1) * MP + m0] = acc[t][1];
red[lr * MP + m0 + 8] = acc[t][2];
red[(lr + 1) * MP + m0 + 8] = acc[t][3];
}
cg::cluster_group cluster = cg::this_cluster();
cluster.sync();
const int rank = cluster.block_rank();
const int total = ROWS * m;
for (int idx = rank * NT + tid; idx < total; idx += split * NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
float sum = 0.f;
for (int b = 0; b < split; b++) sum += cluster.map_shared_rank(red, b)[lr * MP + mm];
const size_t o = (size_t)mm * n + n_block + lr;
if (OUT_F32) reinterpret_cast<float*>(out)[o] = sum;
else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(sum);
}
cluster.sync();
}
template <int MT, int WARPS, int STAGES, int KS, bool TWO_W, bool OUT_F32>
void launch_skinny(const void* x, const void* w, const void* w2, void* out, float*, int*, int m, int n, int k, int split, cudaStream_t stream) {
constexpr int ROWS = WARPS * 8;
constexpr int SMEM = STAGES * ((TWO_W ? 2 : 1) * ROWS + MT * 16) * (KS * 2 + 64);
auto kern = skinny_gemm_kernel<MT, WARPS, STAGES, KS, TWO_W, OUT_F32>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n / ROWS, split, 1);
cfg.blockDim = dim3(WARPS * 32, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1;
attr[0].val.clusterDim.y = split;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
check_launch(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (const __nv_bfloat16*)w2, out, m, n, k, k / split), "skinny");
}
#ifdef SMALL_PROBE
#define PROBE(i) if (threadIdx.x == 0) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); \
reinterpret_cast<unsigned long long*>(counters)[(blockIdx.y * gridDim.x + blockIdx.x) * 4 + (i)] = t; }
#else
#define PROBE(i)
#endif
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT, int COMB = 0>
__global__ void __launch_bounds__(RW * KW * 32, MINB) small_gemm_kernel(
const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, void* __restrict__ out,
float* __restrict__ ws, int* __restrict__ counters, int m, int n, int k, int kps, int ldo) {
constexpr int NT = RW * KW * 32;
constexpr int ROWS = RW * RG * 8;
constexpr int MT = (MR + 15) / 16;
constexpr int XH = MR <= 8 ? 1 : 2;
constexpr int MP = MT * 16;
constexpr int TS = TWO_W ? 512 : 256;
constexpr int NA = RG >= 4 ? 1 : 4 / RG;
__shared__ float red[KW * ROWS * MP];
constexpr bool PUSH = RED == 3 || RED == 4;
__shared__ float gather[PUSH ? (SPLIT - 1) * ROWS * MP : 1];
__shared__ __align__(8) uint64_t bar;
__shared__ int is_last;
static_assert(!COMB || (MR == 1 && RED == 0 && SPLIT == 1), "COMB is the 1-token form");
__shared__ __align__(16) __nv_bfloat16 xs[COMB ? 8 * NT : 8];
__shared__ float csq[COMB ? 4 * (NT / 32) : 1];
__shared__ int cpos[8], cn;
__shared__ float cw[8];
PROBE(0);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane & 3, r = lane >> 2;
const int rw = warp / KW, kw = warp % KW;
const int n0 = blockIdx.x * ROWS;
if constexpr (COMB) {
if (warp == 0) {
const int e = lane < 8 ? __ldg(counters + lane) : -1;
const bool v = e >= 0 && e < 32;
const unsigned vm = __ballot_sync(0xffffffffu, v);
int rank = 0;
#pragma unroll
for (int q = 0; q < 8; q++) {
const int eq = __shfl_sync(0xffffffffu, e, q);
rank += ((vm >> q) & 1u) && eq < e;
}
if (v) {
const int kq = __popc(vm & ((1u << lane) - 1));
cpos[kq] = rank;
cw[kq] = __ldg(ws + lane);
}
if (lane == 0) cn = __popc(vm);
}
}
if constexpr (PUSH) {
if (blockIdx.y == 0 && tid == 0) {
const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
if constexpr (RED == 4) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(b));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"((SPLIT - 1) * ROWS * m * 4));
} else {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"((SPLIT - 1) * min(ROWS * m, NT)));
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
constexpr bool PRE8 = OKC_PDL && MR == 8 && !TWO_W && !COMB;
const int kwlen = PRE8 ? 32 * U : kps / KW;
const int k0 = blockIdx.y * kps + kw * kwlen;
const __nv_bfloat16* wp = w + ((size_t)(n0 / 8 + rw * RG) * (k / 32) + k0 / 32) * TS + lane * 8;
const size_t group_stride = (size_t)(k / 32) * TS;
constexpr int CIT = COMB == 2 ? 4096 / KW / (32 * U) : 1;
uint4 wpre[CIT][RG][U];
float acc[NA][RG][MT][4];
#pragma unroll
for (int a = 0; a < NA; a++)
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int t = 0; t < MT; t++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[a][q][t][i] = 0.f;
const uint4 zero = make_uint4(0, 0, 0, 0);
uint4 wpre8[PRE8 ? RG : 1][PRE8 ? U : 1];
#if OKC_PDL
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int j = 0; j < U; j++) {
const __nv_bfloat16* p = wp + q * group_stride + j * TS;
if constexpr (PRE8) wpre8[q][j] = ld_stream(p);
else {
asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
if constexpr (TWO_W) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + 256));
}
}
PDL_WAIT();
if constexpr (MR != 8) PDL_TRIGGER();
asm volatile("" : "+l"(x));
#endif
if constexpr (COMB) {
constexpr int NW = NT / 32;
if constexpr (COMB == 2) {
#pragma unroll
for (int it = 0; it < CIT; it++)
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int j = 0; j < U; j++) wpre[it][q][j] = ld_stream(wp + q * group_stride + (it * U + j) * TS);
}
__syncthreads();
const float4* y = reinterpret_cast<const float4*>(x);
const int R = cn, k4 = k / 4;
float4 a[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
for (int c0 = 0; c0 < R; c0 += 4) {
const int nk = min(4, R - c0);
float4 v[4][2];
#pragma unroll
for (int q = 0; q < 4; q++) {
const float4* yr = y + (size_t)cpos[c0 + min(q, nk - 1)] * k4 + tid;
#pragma unroll
for (int h = 0; h < 2; h++) v[q][h] = q < nk ? __ldcg(yr + h * NT) : make_float4(0.f, 0.f, 0.f, 0.f);
}
#pragma unroll
for (int q = 0; q < 4; q++) {
float sq = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) sq += v[q][h].x * v[q][h].x + v[q][h].y * v[q][h].y + v[q][h].z * v[q][h].z + v[q][h].w * v[q][h].w;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
if (lane == 0) csq[q * NW + warp] = sq;
}
__syncthreads();
#pragma unroll
for (int q = 0; q < 4; q++) {
float ss = 0.f;
#pragma unroll
for (int w = 0; w < NW; w++) ss += csq[q * NW + w];
const float cf = q < nk ? cw[c0 + q] * rsqrtf(ss / k + 1e-8f) : 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) {
a[h].x += cf * v[q][h].x; a[h].y += cf * v[q][h].y; a[h].z += cf * v[q][h].z; a[h].w += cf * v[q][h].w;
}
}
__syncthreads();
}
#pragma unroll
for (int h = 0; h < 2; h++) {
const __nv_bfloat162 lo = __floats2bfloat162_rn(a[h].x, a[h].y), hi = __floats2bfloat162_rn(a[h].z, a[h].w);
uint2 ov;
ov.x = *reinterpret_cast<const uint32_t*>(&lo);
ov.y = *reinterpret_cast<const uint32_t*>(&hi);
reinterpret_cast<uint2*>(xs)[h * NT + tid] = ov;
}
__syncthreads();
}
for (int kk = 0; kk < kwlen; kk += 32 * U) {
uint4 wv[RG][U], w2v[RG][U], xv[MT][XH][U];
if constexpr (COMB == 2) {
#pragma unroll
for (int it = 0; it < CIT; it++)
if (kk == it * 32 * U)
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int j = 0; j < U; j++) wv[q][j] = wpre[it][q][j];
} else if (PRE8 && kk == 0) {
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int j = 0; j < U; j++) wv[q][j] = wpre8[q][j];
} else {
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int j = 0; j < U; j++) {
const __nv_bfloat16* p = wp + q * group_stride + (kk / 32 + j) * TS;
wv[q][j] = ld_stream(p);
if constexpr (TWO_W) w2v[q][j] = ld_stream(p + 256);
}
}
#pragma unroll
for (int t = 0; t < MT; t++)
#pragma unroll
for (int h = 0; h < XH; h++) {
const int row = t * 16 + h * 8 + r;
#pragma unroll
for (int j = 0; j < U; j++)
if constexpr (COMB) xv[t][h][j] = row < m ? *reinterpret_cast<const uint4*>(xs + k0 + kk + j * 32 + g * 8) : zero;
else if constexpr (PRE8) xv[t][h][j] = row < m ? __ldcg(reinterpret_cast<const uint4*>(x + (size_t)row * k + k0 + kk + j * 32 + g * 8)) : zero;
else xv[t][h][j] = row < m ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * k + k0 + kk + j * 32 + g * 8)) : zero;
}
#pragma unroll
for (int j = 0; j < U; j++)
#pragma unroll
for (int t = 0; t < MT; t++) {
const uint4 xa = xv[t][0][j], xb = XH == 2 ? xv[t][XH - 1][j] : zero;
const uint32_t a1[4] = {xa.x, xb.x, xa.y, xb.y};
const uint32_t a2[4] = {xa.z, xb.z, xa.w, xb.w};
#pragma unroll
for (int q = 0; q < RG; q++) {
const int a = (j * (TWO_W ? 4 : 2)) % NA;
const uint32_t b1[2] = {wv[q][j].x, wv[q][j].y}, b2[2] = {wv[q][j].z, wv[q][j].w};
mma_free(acc[a][q][t], a1, b1);
mma_free(acc[(a + 1) % NA][q][t], a2, b2);
if constexpr (TWO_W) {
const uint32_t c1[2] = {w2v[q][j].x, w2v[q][j].y}, c2[2] = {w2v[q][j].z, w2v[q][j].w};
mma_free(acc[(a + 2) % NA][q][t], a1, c1);
mma_free(acc[(a + 3) % NA][q][t], a2, c2);
}
}
}
}
PROBE(1);
float* mine = red + kw * ROWS * MP;
#pragma unroll
for (int q = 0; q < RG; q++)
#pragma unroll
for (int t = 0; t < MT; t++) {
float c[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
c[i] = acc[0][q][t][i];
#pragma unroll
for (int a = 1; a < NA; a++) c[i] += acc[a][q][t][i];
}
const int lr = (rw * RG + q) * 8 + 2 * g, m0 = t * 16 + r;
mine[lr * MP + m0] = c[0];
mine[(lr + 1) * MP + m0] = c[1];
mine[lr * MP + m0 + 8] = c[2];
mine[(lr + 1) * MP + m0 + 8] = c[3];
}
__syncthreads();
PROBE(2);
const int total = ROWS * m;
auto block_sum = [&](int lr, int mm) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < KW; q++) s += red[(q * ROWS + lr) * MP + mm];
return s;
};
auto store = [&](int mm, int lr, float v) {
const size_t o = (size_t)mm * ldo + n0 + lr;
if constexpr (OUT_F32) reinterpret_cast<float*>(out)[o] = v;
else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(v);
};
if constexpr (RED == 0) {
for (int idx = tid; idx < total; idx += NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
store(mm, lr, block_sum(lr, mm));
}
PROBE(3);
} else if constexpr (RED == 1) {
if constexpr (KW > 1) {
for (int idx = tid; idx < total; idx += NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
red[lr * MP + mm] = block_sum(lr, mm);
}
}
cg::cluster_group cluster = cg::this_cluster();
cluster.sync();
const int rank = cluster.block_rank();
for (int idx = rank * NT + tid; idx < total; idx += SPLIT * NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
float v[SPLIT];
#pragma unroll
for (int b = 0; b < SPLIT; b++) v[b] = cluster.map_shared_rank(red, b)[lr * MP + mm];
float s = 0.f;
#pragma unroll
for (int b = 0; b < SPLIT; b++) s += v[b];
store(mm, lr, s);
}
cluster.sync();
PROBE(3);
} else if constexpr (PUSH) {
asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
const uint32_t bar_local = (uint32_t)__cvta_generic_to_shared(&bar);
if (blockIdx.y) {
if (tid >= total) return;
uint32_t bar_remote, dst;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(bar_remote) : "r"(bar_local));
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(dst)
: "r"((uint32_t)__cvta_generic_to_shared(gather + (blockIdx.y - 1) * ROWS * MP)));
for (int idx = tid; idx < total; idx += NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
const float v = block_sum(lr, mm);
const uint32_t a = dst + (lr * MP + mm) * 4;
if constexpr (RED == 4)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
:: "r"(a), "r"(__float_as_uint(v)), "r"(bar_remote) : "memory");
else
asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(a), "f"(v) : "memory");
}
if constexpr (RED == 3)
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(bar_remote) : "memory");
return;
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" :: "r"(bar_local) : "memory");
for (int idx = tid; idx < total; idx += NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
float s = block_sum(lr, mm);
#pragma unroll
for (int b = 0; b < SPLIT - 1; b++) s += gather[(b * ROWS + lr) * MP + mm];
store(mm, lr, s);
}
PROBE(3);
} else {
for (int idx = tid; idx < total; idx += NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
ws[((size_t)blockIdx.y * m + mm) * n + n0 + lr] = block_sum(lr, mm);
}
__threadfence();
__syncthreads();
if (tid == 0) is_last = atomicAdd(counters + blockIdx.x, 1) == SPLIT - 1;
__syncthreads();
if (!is_last) return;
__threadfence();
for (int idx = tid; idx < total; idx += NT) {
const int mm = idx / ROWS, lr = idx % ROWS;
float v[SPLIT];
#pragma unroll
for (int b = 0; b < SPLIT; b++) v[b] = __ldcg(ws + ((size_t)b * m + mm) * n + n0 + lr);
float s = 0.f;
#pragma unroll
for (int b = 0; b < SPLIT; b++) s += v[b];
store(mm, lr, s);
}
if (tid == 0) counters[blockIdx.x] = 0;
}
}
template <int MR, int RB, int NT, int U, int MINB>
__global__ void __launch_bounds__(NT, MINB) fma_gemv_kernel(
const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int* __restrict__ counters,
int m, int n, int k) {
__shared__ float red[NT / 32][RB * MR];
PROBE(0);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int n0 = blockIdx.x * RB;
float acc[RB][MR];
#pragma unroll
for (int q = 0; q < RB; q++)
#pragma unroll
for (int mm = 0; mm < MR; mm++) acc[q][mm] = 0.f;
for (int c0 = tid; c0 < k / 4; c0 += NT * U) {
float4 wv[RB][U];
uint2 xv[MR][U];
#pragma unroll
for (int q = 0; q < RB; q++)
#pragma unroll
for (int i = 0; i < U; i++) wv[q][i] = __ldcs(reinterpret_cast<const float4*>(w + (size_t)(n0 + q) * k) + c0 + i * NT);
if (c0 == tid) { PDL_WAIT(); PDL_TRIGGER(); }
#pragma unroll
for (int mm = 0; mm < MR; mm++)
#pragma unroll
for (int i = 0; i < U; i++)
xv[mm][i] = mm < m ? __ldg(reinterpret_cast<const uint2*>(x + (size_t)mm * k) + c0 + i * NT) : make_uint2(0, 0);
#pragma unroll
for (int i = 0; i < U; i++)
#pragma unroll
for (int mm = 0; mm < MR; mm++) {
const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[mm][i].x));
const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[mm][i].y));
#pragma unroll
for (int q = 0; q < RB; q++) {
acc[q][mm] = fmaf(wv[q][i].x, x01.x, acc[q][mm]);
acc[q][mm] = fmaf(wv[q][i].y, x01.y, acc[q][mm]);
acc[q][mm] = fmaf(wv[q][i].z, x23.x, acc[q][mm]);
acc[q][mm] = fmaf(wv[q][i].w, x23.y, acc[q][mm]);
}
}
}
PDL_WAIT();
PROBE(1);
#pragma unroll
for (int q = 0; q < RB; q++)
#pragma unroll
for (int mm = 0; mm < MR; mm++) {
float v = acc[q][mm];
#pragma unroll
for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) red[warp][q * MR + mm] = v;
}
__syncthreads();
PROBE(2);
if (tid < RB * m) {
const int q = tid / m, mm = tid % m;
float s = 0.f;
#pragma unroll
for (int i = 0; i < NT / 32; i++) s += red[i][q * MR + mm];
out[(size_t)mm * n + n0 + q] = s;
}
PROBE(3);
}
template <int MR, int RB, int NT, int U, int MINB>
int occupancy_fma(int, int, int) {
int nb = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fma_gemv_kernel<MR, RB, NT, U, MINB>, NT, 0);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
return nb * sms;
}
template <int MR, int RB, int NT, int U, int MINB>
void launch_fma(const void* x, const void* w, const void*, void* out, float*, int* counters, int m, int n, int k, int, bool pdl, int, cudaStream_t stream) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n / RB, 1, 1);
cfg.blockDim = dim3(NT, 1, 1);
cfg.stream = stream;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
check_launch(cudaLaunchKernelEx(&cfg, fma_gemv_kernel<MR, RB, NT, U, MINB>, (const __nv_bfloat16*)x, (const float*)w, (float*)out, counters, m, n, k), "fma");
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
cudaLaunchConfig_t small_config(int n, int split, cudaStream_t stream, cudaLaunchAttribute* attr) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n / (RW * RG * 8), split, 1);
cfg.blockDim = dim3(RW * KW * 32, 1, 1);
cfg.stream = stream;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1;
attr[0].val.clusterDim.y = split;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = RED == 0 || RED == 2 ? 0 : 1;
return cfg;
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
int occupancy_small(int n, int, int split) {
auto kern = small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>;
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
if constexpr (RED != 0 && RED != 2) {
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = small_config<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(n, split, 0, attr);
int nc = 0;
cudaOccupancyMaxActiveClusters(&nc, kern, &cfg);
return nc * split;
}
int nb = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, RW * KW * 32, 0);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
return nb * sms;
}
template <int MT, int WARPS, int STAGES, int KS, bool TWO_W, bool OUT_F32>
int occupancy_skinny(int, int, int) {
constexpr int SMEM = STAGES * ((TWO_W ? 2 : 1) * WARPS * 8 + MT * 16) * (KS * 2 + 64);
int nb = 0;
cudaFuncSetAttribute(skinny_gemm_kernel<MT, WARPS, STAGES, KS, TWO_W, OUT_F32>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, skinny_gemm_kernel<MT, WARPS, STAGES, KS, TWO_W, OUT_F32>, WARPS * 32, SMEM);
return nb * 132;
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
void launch_small(const void* x, const void* w, const void*, void* out, float* ws, int* counters, int m, int n, int k, int split, bool pdl, int ldo, cudaStream_t stream) {
auto kern = small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = small_config<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(n, split, stream, attr);
add_pdl(cfg, attr, pdl);
check_launch(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, out, ws, counters, m, n, k, k / split, ldo), "small");
}
template <int COMB, int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
void launch_comb_mode(const void* x, const void* w, void* out, float* ws, int* counters, int m, int n, int k, int split, bool pdl, int ldo, cudaStream_t stream) {
if (k != 4096) throw std::runtime_error("the comb form needs k 4096");
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = small_config<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(n, split, stream, attr);
add_pdl(cfg, attr, pdl);
check_launch(cudaLaunchKernelEx(&cfg, small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT, COMB>,
(const __nv_bfloat16*)x, (const __nv_bfloat16*)w, out, ws, counters, m, n, k, k / split, ldo), "comb");
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
void launch_comb(const void* x, const void* w, const void*, void* out, float* ws, int* counters, int m, int n, int k, int split, bool pdl, int ldo, cudaStream_t stream) {
launch_comb_mode<1, MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(x, w, out, ws, counters, m, n, k, split, pdl, ldo, stream);
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
void launch_combw(const void* x, const void* w, const void*, void* out, float* ws, int* counters, int m, int n, int k, int split, bool pdl, int ldo, cudaStream_t stream) {
launch_comb_mode<2, MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT>(x, w, out, ws, counters, m, n, k, split, pdl, ldo, stream);
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
int occupancy_comb(int n, int k, int split) {
int nb = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT, 1>, RW * KW * 32, 0);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
return nb * sms;
}
template <int MR, int RW, int RG, int KW, int U, bool TWO_W, bool OUT_F32, int RED, int MINB, int SPLIT>
int occupancy_combw(int n, int k, int split) {
int nb = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, small_gemm_kernel<MR, RW, RG, KW, U, TWO_W, OUT_F32, RED, MINB, SPLIT, 2>, RW * KW * 32, 0);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
return nb * sms;
}
__device__ __forceinline__ uint4 ldg_nc_na(const void* p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
template <int THREADS, int RPB, int K, int MINB, int MODE>
__global__ void __launch_bounds__(THREADS, MINB) row_gemv_kernel(
const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ out) {
constexpr int NWARP = THREADS / 32;
constexpr int PER_ROW = K / (THREADS * 8);
constexpr int LPT = RPB * PER_ROW;
static_assert(K % (THREADS * 8) == 0, "K");
__shared__ float red[RPB][NWARP];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const __nv_bfloat16* src = w + (size_t)blockIdx.x * RPB * K;
uint4 wv[LPT];
#pragma unroll
for (int i = 0; i < LPT; i++) wv[i] = ldg_nc_na(src + (size_t)(i * THREADS + tid) * 8);
PDL_WAIT();
PDL_TRIGGER();
asm volatile("" : "+l"(x));
float acc[RPB];
#pragma unroll
for (int r = 0; r < RPB; r++) acc[r] = 0.f;
if constexpr (MODE == 0) {
uint4 xv[PER_ROW];
#pragma unroll
for (int j = 0; j < PER_ROW; j++) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (j * THREADS + tid) * 8));
#pragma unroll
for (int i = 0; i < LPT; i++) {
const int r = i / PER_ROW, j = i % PER_ROW;
const uint32_t wa[4] = {wv[i].x, wv[i].y, wv[i].z, wv[i].w}, xa[4] = {xv[j].x, xv[j].y, xv[j].z, xv[j].w};
#pragma unroll
for (int q = 0; q < 4; q++) {
acc[r] = fmaf(__uint_as_float(wa[q] << 16), __uint_as_float(xa[q] << 16), acc[r]);
acc[r] = fmaf(__uint_as_float(wa[q] & 0xffff0000u), __uint_as_float(xa[q] & 0xffff0000u), acc[r]);
}
}
} else {
uint32_t s[RPB];
#pragma unroll
for (int r = 0; r < RPB; r++) s[r] = 0;
#pragma unroll
for (int i = 0; i < LPT; i++) s[i / PER_ROW] += wv[i].x + wv[i].y + wv[i].z + wv[i].w;
#pragma unroll
for (int r = 0; r < RPB; r++) acc[r] = __uint_as_float(s[r] & 0x3fffffffu);
}
#pragma unroll
for (int r = 0; r < RPB; r++) {
#pragma unroll
for (int o = 16; o; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
if (NWARP > 1 && lane == 0) red[r][warp] = acc[r];
}
if constexpr (NWARP > 1) {
__syncthreads();
if (tid < RPB) {
float sum = 0.f;
#pragma unroll
for (int q = 0; q < NWARP; q++) sum += red[tid][q];
out[blockIdx.x * RPB + tid] = __float2bfloat16_rn(sum);
}
} else if (tid < RPB) {
out[blockIdx.x * RPB + tid] = __float2bfloat16_rn(acc[tid]);
}
}
template <int THREADS, int RPB, int K, int MINB, int MODE>
int occupancy_row(int, int, int) {
int nb = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, row_gemv_kernel<THREADS, RPB, K, MINB, MODE>, THREADS, 0);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
return nb * sms;
}
template <int THREADS, int RPB, int K, int MINB, int MODE>
void launch_row(const void* x, const void* w, const void*, void* out, float*, int*, int m, int n, int k, int, bool pdl, int, cudaStream_t stream) {
if (m != 1 || k != K || n % RPB != 0) throw std::runtime_error("row: needs m 1, k " + std::to_string(K) + ", n a multiple of RPB");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n / RPB, 1, 1);
cfg.blockDim = dim3(THREADS, 1, 1);
cfg.stream = stream;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
check_launch(cudaLaunchKernelEx(&cfg, row_gemv_kernel<THREADS, RPB, K, MINB, MODE>, (const __nv_bfloat16*)x, (const __nv_bfloat16*)w,
(__nv_bfloat16*)out), "row");
}
#ifndef PDL_PIN
#if OKC_PDL
#define PDL_PIN(p) asm volatile("" : "+l"(p))
#else
#define PDL_PIN(p)
#endif
#endif
__device__ __forceinline__ uint4 ztr_decode8(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
const uint32_t hi0 = (q & 0x87878787u) + base4;
const uint32_t hi1 = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
__byte_perm(lo1, hi1, 0x7362));
}
__device__ __forceinline__ uint32_t r11_lut(uint32_t l0, uint32_t l1, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(l0), "r"(l1), "r"(sel));
return d;
}
__device__ __forceinline__ uint4 r11_lut8(uint32_t lo0, uint32_t lo1, uint32_t sel, uint32_t l0) {
const uint32_t l1 = l0 | (0x01010101u << 7);
const uint32_t hl = r11_lut(l0, l1, sel), hh = r11_lut(l0, l1, sel >> 16);
return make_uint4(__byte_perm(lo0, hl, 0x6140), __byte_perm(lo0, hh, 0x6342), __byte_perm(lo1, hl, 0x7150),
__byte_perm(lo1, hh, 0x7352));
}
template <int DQ>
__device__ __forceinline__ uint4 r11_decode8a(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
if constexpr (DQ == 4) return r11_lut8(lo0, lo1, q & 0x77777777u, base4);
const uint32_t hi0 = (q & 0x83838383u) + base4;
const uint32_t hi1 = ((q >> 4) & 0x03030303u) + ((q & 0x08080808u) << 4) + base4;
return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
__byte_perm(lo1, hi1, 0x7362));
}
template <int DQ>
__device__ __forceinline__ uint4 r11_decode8b(uint32_t lo0, uint32_t lo1, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t base4) {
if constexpr (DQ == 4)
return r11_lut8(lo0, lo1, ((w0 >> 3) & 0x11111111u) | ((w1 >> 2) & 0x22222222u) | ((w2 >> 1) & 0x44444444u), base4);
const uint32_t hi0 = ((w1 >> 2) & 0x01010101u) + ((w2 >> 1) & 0x02020202u) + (((w0 >> 2) & 0x01010101u) << 7) + base4;
const uint32_t hi1 = ((w1 >> 6) & 0x01010101u) + ((w2 >> 5) & 0x02020202u) + (((w0 >> 6) & 0x01010101u) << 7) + base4;
return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
__byte_perm(lo1, hi1, 0x7362));
}
__device__ __forceinline__ uint32_t ztr_ld32w(const void* p) {
uint32_t v;
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
}
__device__ __forceinline__ uint32_t ztr_ld16w(const void* p) {
uint32_t v;
asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=r"(v) : "l"(p));
return v;
}
__device__ __forceinline__ void ztr_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int S>
__device__ __forceinline__ void ztr_ld(uint32_t* d, const void* p) {
if constexpr (S == 4) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
} else if constexpr (S == 2) {
uint2 v;
asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
d[0] = v.x; d[1] = v.y;
} else {
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(d[0]) : "l"(p));
}
}
template <int S>
__device__ __forceinline__ void ztr_ldx(uint32_t* d, const __nv_bfloat16* p) {
if constexpr (S == 2) {
const uint4 v = __ldg(reinterpret_cast<const uint4*>(p));
d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
} else {
const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
d[0] = v.x; d[1] = v.y;
}
}
template <int THREADS, int RPB, int KW, int K, int MINB, int ES, int MODE, int FMT = 0, int DQ = 0>
__global__ void __launch_bounds__(THREADS, MINB) ztr_gemv_kernel(
const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ rec, const int2* __restrict__ slots,
__nv_bfloat16* __restrict__ out, uint32_t base4, int tail) {
constexpr int NWARP = THREADS / 32, S = KW / 256, SEG = KW / 16, NSL = K / KW, PER = NSL / NWARP;
constexpr bool Z4 = RPB > 1 && MODE != 1 && FMT == 0;
static_assert(NSL % NWARP == 0 && (S == 1 || S == 2) && ES * RPB <= 32, "shape");
static_assert(FMT == 0 || (FMT == 6 && S == 2 && PER % 2 == 0 && RPB == 2 && MODE == 0), "fmt 6 shape");
constexpr int RS = FMT ? K / 8 * 11 : K / 2 * 3;
__shared__ float red[RPB][NWARP];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
const uint8_t* row = rec + (size_t)blockIdx.x * (FMT ? RPB * RS + tail : RPB * RS);
if (FMT == 6 && (const void*)slots != (const void*)rec) PDL_TRIGGER();
uint32_t lo[RPB][PER][2 * S], q[RPB][PER][S];
#pragma unroll
for (int r = 0; r < RPB; r++)
#pragma unroll
for (int i = 0; i < PER; i++) ztr_ld<2 * S>(lo[r][i], row + r * RS + (size_t)((i * NWARP + warp) * 32 + lane) * 8 * S);
#pragma unroll
for (int r = 0; r < RPB; r++)
#pragma unroll
for (int i = 0; i < PER; i++) {
if constexpr (FMT == 0) {
ztr_ld<S>(q[r][i], row + r * RS + K + (size_t)((i * NWARP + warp) * 32 + lane) * 4 * S);
} else if (i % 2 == 0) {
ztr_ld<2>(q[r][i], row + r * RS + K + (size_t)((i / 2 * NWARP + warp) * 32 + lane) * 8);
} else {
ztr_ld<1>(q[r][i], row + r * RS + K + K / 4 + (size_t)((i / 2 * NWARP + warp) * 32 + lane) * 4);
q[r][i][1] = 0u;
}
}
const int er = (lane / ES) % RPB;
int2 e = make_int2(0, 0);
float xe = 0.f;
if (FMT == 0 && (MODE == 0 || MODE == 4) && warp == 0) {
e = __ldg(slots + ((size_t)blockIdx.x * RPB + er) * ES + lane % ES);
if (MODE == 0) base4 += (uint32_t)e.x >> 31;
}
uint32_t ent = 0u, orow = 0u;
if constexpr (FMT == 6) {
const uint32_t hm0 = base4 >> 31;
const uint8_t* tl = row + RPB * RS;
if (4 + 4 * tid < tail) ent = ztr_ld32w(tl + 4 + 4 * tid);
if (tid < RPB) orow = ztr_ld16w(tl + 2 * tid);
base4 += (ent & hm0) + (orow >> 16) + (lo[RPB - 1][PER - 1][2 * S - 1] & hm0);
}
PDL_WAIT();
PDL_PIN(x);
if (FMT == 0 && (MODE == 0 || MODE == 4) && warp == 0) xe = __bfloat162float(x[e.x]);
float v[RPB];
if constexpr (MODE == 1) {
#pragma unroll
for (int r = 0; r < RPB; r++) {
uint32_t s = 0;
#pragma unroll
for (int i = 0; i < PER; i++) {
#pragma unroll
for (int j = 0; j < 2 * S; j++) s += lo[r][i][j];
#pragma unroll
for (int j = 0; j < S; j++) s += q[r][i][j];
}
v[r] = __uint_as_float(s & 0x3fffffffu);
}
} else {
uint32_t xa[PER][2 * S], xb[PER][2 * S];
#pragma unroll
for (int i = 0; i < PER; i++) {
const __nv_bfloat16* xs = x + (i * NWARP + warp) * KW + 4 * S * t;
ztr_ldx<S>(xa[i], xs + SEG * g);
ztr_ldx<S>(xb[i], xs + SEG * (g + 8));
}
#pragma unroll
for (int r = 0; r < RPB; r++) {
float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int i = 0; i < PER; i++) {
#pragma unroll
for (int s = 0; s < S; s++) {
uint4 d;
if constexpr (FMT == 0) d = ztr_decode8(lo[r][i][2 * s], lo[r][i][2 * s + 1], q[r][i][s], base4);
else if (i % 2 == 0 || s == 0) d = r11_decode8a<DQ>(lo[r][i][2 * s], lo[r][i][2 * s + 1], q[r][i][i % 2 == 0 ? s : 0], base4);
else d = r11_decode8b<DQ>(lo[r][i][2], lo[r][i][3], q[r][i ^ 1][0], q[r][i ^ 1][1], q[r][i][0], base4);
ztr_mma(c0, d.x, d.z, d.y, d.w, xa[i][2 * s], xa[i][2 * s + 1]);
ztr_mma(c1, d.x, d.z, d.y, d.w, xb[i][2 * s], xb[i][2 * s + 1]);
}
}
v[r] = g == 2 * t ? c0[0] + c1[2] : g == 2 * t + 1 ? c0[1] + c1[3] : 0.f;
if (!Z4 && FMT == 0 && (MODE == 0 || MODE == 4) && warp == 0 && lane < ES * RPB && er == r) v[r] = fmaf(__int_as_float(e.y), xe, v[r]);
if constexpr (FMT == 6) {
if (r == RPB - 1) {
const uint32_t b = base4 & 0xffu, w = (ent >> 15) & 0xffffu, e7 = (w >> 8) & 0x7fu;
const uint32_t c = (w & 0x80ffu) | (min(max(e7, b), b + 3u) << 8);
const float f = __uint_as_float(w << 16) - __uint_as_float(c << 16);
const float ex = (ent >> 31) ? f * __bfloat162float(x[ent & 0x1fffu]) : 0.f;
const uint32_t re = (ent >> 13) & 3u;
#pragma unroll
for (int rr = 0; rr < RPB; rr++)
if (rr == re) v[rr] += ex;
}
}
}
}
if constexpr (Z4) {
__shared__ float exc[ES * RPB];
if ((MODE == 0 || MODE == 4) && warp == 0 && lane < ES * RPB) exc[lane] = __int_as_float(e.y) * xe;
#pragma unroll
for (int r = 0; r < RPB; r++) {
v[r] += __shfl_xor_sync(0xffffffffu, v[r], 4);
v[r] += __shfl_xor_sync(0xffffffffu, v[r], 9);
v[r] += __shfl_xor_sync(0xffffffffu, v[r], 18);
if (lane == 0) red[r][warp] = v[r];
}
__syncthreads();
if (tid < RPB) {
float sum = 0.f;
#pragma unroll
for (int w = 0; w < NWARP; w++) sum += red[tid][w];
if (MODE == 0 || MODE == 4)
#pragma unroll
for (int j = 0; j < ES; j++) sum += exc[tid * ES + j];
out[blockIdx.x * RPB + tid] = __float2bfloat16_rn(sum);
}
} else {
#pragma unroll
for (int r = 0; r < RPB; r++) {
#pragma unroll
for (int o = 16; o; o >>= 1) v[r] += __shfl_xor_sync(0xffffffffu, v[r], o);
if (lane == 0) red[r][warp] = v[r];
}
__syncthreads();
if (tid < RPB) {
float sum = 0.f;
#pragma unroll
for (int w = 0; w < NWARP; w++) sum += red[tid][w];
out[FMT ? orow : blockIdx.x * RPB + tid] = __float2bfloat16_rn(sum);
}
}
PDL_TRIGGER();
}
template <int THREADS, int RPB, int KW, int K, int MINB, int ES, int MODE, int FMT = 0, int DQ = 0>
int occupancy_ztr(int, int, int) {
int nb = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, ztr_gemv_kernel<THREADS, RPB, KW, K, MINB, ES, MODE, FMT, DQ>, THREADS, 0);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
return nb * sms;
}
template <int THREADS, int RPB, int KW, int K, int MINB, int ES, int MODE, int FMT = 0, int DQ = 0>
void launch_ztr(const void* x, const void* w, const void* w2, void* out, float*, int*, int m, int n, int k, int base4, bool pdl, int, cudaStream_t stream) {
if (m != 1 || k != K || n % RPB != 0) throw std::runtime_error("ztr: needs m 1, k " + std::to_string(K) + ", n a multiple of RPB");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n / RPB, 1, 1);
cfg.blockDim = dim3(THREADS, 1, 1);
cfg.stream = stream;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
const uint32_t b4 = FMT ? (uint32_t)(base4 & 0xff) * 0x01010101u + (DQ == 4 ? 0x03020100u : 0u) : (uint32_t)base4;
check_launch(cudaLaunchKernelEx(&cfg, ztr_gemv_kernel<THREADS, RPB, KW, K, MINB, ES, MODE, FMT, DQ>, (const __nv_bfloat16*)x, (const uint8_t*)w,
(const int2*)w2, (__nv_bfloat16*)out, b4, FMT ? base4 >> 8 : 0), "ztr");
}
"""

SMALL_BINDING = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
typedef void (*launch_fn)(const void*, const void*, const void*, void*, float*, int*, int, int, int, int, bool, int, cudaStream_t);
typedef int (*occ_fn)(int, int, int);
DECLS
static const launch_fn TABLE[] = {ENTRIES};
static const occ_fn OCC[] = {OCCS};
int64_t small_occupancy(int64_t config_id, int64_t n, int64_t k, int64_t split) { return OCC[config_id](n, k, split); }
void small_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, torch::Tensor ws,
torch::Tensor counters, int64_t config_id, int64_t split, bool pdl) {
TORCH_CHECK(config_id >= 0 && config_id < (int64_t)(sizeof(TABLE) / sizeof(TABLE[0])) && TABLE[config_id], "unbuilt config id ", config_id);
TABLE[config_id](x.data_ptr(), w.data_ptr(), w2.data_ptr(), out.data_ptr(), ws.data_ptr<float>(), counters.data_ptr<int>(),
x.size(0), out.size(1), x.size(1), split, pdl, out.stride(0), at::cuda::getCurrentCUDAStream());
}
"""


def tile(w):
 n, k = w.shape
 return w.view(n // 8, 8, k // 32, 4, 8).permute(0, 2, 1, 3, 4).contiguous()


def tile_pair(hi, lo):
 return torch.stack([tile(hi), tile(lo)], dim=2).contiguous()



ZFMT_CUDA = (r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
typedef __nv_bfloat16 bf16;
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ldg_x(const bf16* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
template <int J>
__device__ __forceinline__ uint32_t word(const uint4& v) {
if constexpr (J == 0) return v.x;
else if constexpr (J == 1) return v.y;
else if constexpr (J == 2) return v.z;
else return v.w;
}
__device__ __forceinline__ uint4 z12_decode8(uint32_t lo0, uint32_t lo1, uint32_t q, uint32_t base4) {
const uint32_t hi0 = (q & 0x87878787u) + base4;
const uint32_t hi1 = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
return make_uint4(__byte_perm(lo0, hi0, 0x5140), __byte_perm(lo0, hi0, 0x7362), __byte_perm(lo1, hi1, 0x5140),
__byte_perm(lo1, hi1, 0x7362));
}
struct Bf16Record {
static constexpr int CHUNKS = 4;
static constexpr bool EXC = false;
template <int J>
__device__ static __forceinline__ uint4 frag(const uint4 (&r)[CHUNKS], uint32_t) { return r[J]; }
};
struct Z12Record {
static constexpr int CHUNKS = 3;
static constexpr bool EXC = true;
template <int J>
__device__ static __forceinline__ uint4 frag(const uint4 (&r)[CHUNKS], uint32_t base4) {
const uint4 d = z12_decode8(word<J>(r[0]), word<J>(r[1]), word<J>(r[2]), base4);
return make_uint4(d.x, d.z, d.y, d.w);
}
};
__device__ __forceinline__ void prefetch_x(const bf16* x, int M, int K, size_t cta, size_t ctas) {
const size_t lines = ((size_t)M * K * 2 + 127) / 128;
for (size_t l = cta * blockDim.x + threadIdx.x; l < lines; l += ctas * blockDim.x)
asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(x) + l * 128));
}
template <int NB>
__device__ __forceinline__ void apply_exceptions(const bf16* __restrict__ x, const int2* __restrict__ esc,
const int* __restrict__ eoff, int rb, int klo, int khi, int M, int K,
float (*ecorr)[NB * 8 + 1], int2* eslot, bool late = false,
bool trig = false) {
constexpr int TPL = NB * 4, EB = 16 / TPL;
const int lane = threadIdx.x & 31;
const int r = lane % 16, p = lane / 16;
const bool solo = M == 1;
float ea[TPL];
#pragma unroll
for (int q = 0; q < TPL; q++) ea[q] = 0.f;
const int e1 = eoff[rb + 1];
const unsigned below = (1u << lane) - 1;
for (int c0 = eoff[rb]; c0 < e1; c0 += 256) {
int2 v[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
const int idx = c0 + 32 * j + lane;
v[j] = idx < e1 ? __ldg(esc + idx) : make_int2(0, 0);
}
int ne = 0;
#pragma unroll
for (int j = 0; j < 8; j++) {
const int k = v[j].x & 0xFFFF;
const bool keep = c0 + 32 * j + lane < e1 && k >= klo && k < khi;
const unsigned mask = __ballot_sync(0xffffffffu, keep);
if (keep) eslot[ne + __popc(mask & below)] = v[j];
ne += __popc(mask);
}
__syncwarp();
int s0 = 0, s1 = ne;
for (int a = 0, b = ne; a < b;) { const int mid = (a + b) >> 1; if ((eslot[mid].x >> 16) < r) a = mid + 1; else b = mid; s0 = a; }
for (int a = s0, b = ne; a < b;) { const int mid = (a + b) >> 1; if ((eslot[mid].x >> 16) <= r) a = mid + 1; else b = mid; s1 = a; }
if (late) {
PDL_WAIT();
if (trig) PDL_TRIGGER();
late = false;
}
const int step = solo ? 2 * EB : EB;
for (int e = s0 + (solo ? p * EB : 0); e < s1; e += step) {
float xv[EB][TPL];
#pragma unroll
for (int j = 0; j < EB; j++) {
const int k = eslot[min(e + j, s1 - 1)].x & 0xFFFF;
#pragma unroll
for (int q = 0; q < TPL; q++) {
const int tok = solo ? 0 : p + 2 * q;
const bool ok = e + j < s1 && (solo ? q == 0 : tok < M);
xv[j][q] = ok ? __bfloat162float(x[(size_t)tok * K + k]) : 0.f;
}
}
#pragma unroll
for (int j = 0; j < EB; j++) {
const float d = e + j < s1 ? __int_as_float(eslot[e + j].y) : 0.f;
#pragma unroll
for (int q = 0; q < TPL; q++) ea[q] += d * xv[j][q];
}
}
__syncwarp();
}
if (late) {
PDL_WAIT();
if (trig) PDL_TRIGGER();
}
if (solo) ea[0] += __shfl_xor_sync(0xffffffffu, ea[0], 16);
#pragma unroll
for (int q = 0; q < TPL; q++) ecorr[r][p + 2 * q] = ea[q];
}
struct Epi {
const float* s; const float* al; const float* be; const float* wal; const float* wbe;
bf16* xs; float* uv; float* mom; const bf16* a; float* s1; float post_eps; float pre_eps;
};
__device__ __forceinline__ void split_scales(const Epi& e, int T, float2* qr) {
const int lane = threadIdx.x & 31, t = lane >> 2, j = lane & 3;
float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
if (t < T)
for (int c = j; c < 16; c += 4) {
const float4 v = __ldcg(reinterpret_cast<const float4*>(e.mom) + c * 8 + t);
m.x += v.x; m.y += v.y; m.z += v.z; m.w += v.w;
}
#pragma unroll
for (int d = 1; d < 4; d <<= 1) {
m.x += __shfl_xor_sync(0xffffffffu, m.x, d);
m.y += __shfl_xor_sync(0xffffffffu, m.y, d);
m.z += __shfl_xor_sync(0xffffffffu, m.z, d);
m.w += __shfl_xor_sync(0xffffffffu, m.w, d);
}
constexpr float INV = 1.0f / 8192.0f;
const float q = rsqrtf(m.x * INV + e.post_eps);
const float r = rsqrtf(fmaxf(fmaf(q, fmaf(q, m.w, 2.0f * m.z), m.y), 0.0f) * INV + e.pre_eps);
if (j == 0 && t < T) qr[t] = make_float2(q, r);
}
__device__ __forceinline__ void split_stream(const Epi& e, int T, const float2* qr, size_t cta, size_t ctas) {
__syncwarp();
for (size_t i = cta * 32 + (threadIdx.x & 31); i < (size_t)T * 8192; i += ctas * 32) {
const int n = i % 8192;
const float nb = __bfloat162float(__float2bfloat16_rn(__bfloat162float(e.a[i]) * qr[i / 8192].x));
e.s1[i] = fmaf(e.be[n], nb, e.al[n] * e.s[i]);
}
}
template <class Rec, int NW, int STAGES, int NB, int RB, bool XRING, int SCHED, bool NORM, bool SC = false,
int SPLIT = 0>
__device__ __forceinline__ void zbody(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
const int* __restrict__ eoff, bf16* __restrict__ out, float* __restrict__ acc, int* __restrict__ ticket,
int M, int N, int K, int S, uint32_t base4, bool pdl, bool trig, int rg, int sidx, size_t cta, size_t ctas,
const bf16* __restrict__ colw, float* __restrict__ rowss, int ldo, const int* __restrict__ rows = nullptr,
const int* __restrict__ ready = nullptr, const Epi* __restrict__ e = nullptr) {
static_assert(NW % RB == 0, "row blocks must split the warps evenly");
constexpr int NKQ = NW / RB, SLOTS = RB * NB * 32, THREADS = (NW + (Rec::EXC ? 1 : 0)) * 32;
constexpr int PER = (SLOTS + THREADS - 1) / THREADS, TW = 16 * RB;
static_assert(SPLIT != 2 || (NORM && !SC && SCHED != 3), "the split pooler waits early and stores per token");
static_assert(SPLIT != 3 || (PER == 1 && Rec::EXC && !NORM && !SC), "o's split epilogue keeps one slot per thread");
__shared__ __align__(16) float4 part[NKQ * SLOTS];
__shared__ float ecorr[Rec::EXC ? RB : 1][16][NB * 8 + 1];
__shared__ int2 eslot[Rec::EXC ? 256 : 1];
__shared__ int last;
__shared__ float2 qr[SPLIT == 2 ? 8 : 1];
__shared__ float mpre[SPLIT == 3 ? SLOTS : 1][12];
prefetch_x(x, M, K, cta, ctas);
const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
const int KG = K / 64, KGC = KG / S, KGW = KGC / NKQ;
if constexpr (SPLIT == 3) {
if (tid < SLOTS) {
const int tok = (tid / 32) % NB * 8 + 2 * (tid & 3);
const size_t n = (size_t)rg * TW + tid / (NB * 32) * 16 + ((tid & 31) >> 2);
const float* src[12] = {e->s + (size_t)tok * N + n, e->s + (size_t)tok * N + n + 8,
e->s + (size_t)(tok + 1) * N + n, e->s + (size_t)(tok + 1) * N + n + 8, e->al + n,
e->al + n + 8, e->be + n, e->be + n + 8, e->wal + n, e->wal + n + 8, e->wbe + n,
e->wbe + n + 8};
#pragma unroll
for (int i = 0; i < 12; i++) {
const bool ok = i >= 4 || (i < 2 ? tok < M : tok + 1 < M);
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
:: "r"((uint32_t)__cvta_generic_to_shared(&mpre[tid][i])), "l"(ok ? src[i] : e->al), "r"(ok ? 4 : 0)
: "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
}
bool exc_warp = false;
if constexpr (Rec::EXC) exc_warp = warp == NW;
if (exc_warp) {
const bool late = SCHED == 3 && OKC_PDL && pdl;
if (!late) {
PDL_WAIT();
if (trig) PDL_TRIGGER();
}
if constexpr (SPLIT == 2) {
split_scales(*e, M / 2, qr);
split_stream(*e, M / 2, qr, cta, ctas);
}
if constexpr (Rec::EXC)
for (int b = 0; b < RB; b++)
apply_exceptions<NB>(x, esc, eoff, rg * RB + b, sidx * KGC * 64, (sidx + 1) * KGC * 64, M, K, ecorr[b], eslot,
late && b == 0, trig);
} else {
const int rbl = warp % RB, kq = warp / RB;
const int g0 = sidx * KGC + kq * KGW;
const uint4* wp = w + ((size_t)(rg * RB + rbl) * KG + g0) * (Rec::CHUNKS * 32) + lane;
uint4 held[SCHED == 3 ? STAGES : 1][Rec::CHUNKS];
if constexpr (SCHED == 3) {
static_assert(!XRING, "SCHED 3 holds weights only");
if (OKC_PDL && pdl)
#pragma unroll
for (int s = 0; s < STAGES; s++)
#pragma unroll
for (int ch = 0; ch < Rec::CHUNKS; ch++) held[s][ch] = ldg_stream(wp + ((size_t)s * Rec::CHUNKS + ch) * 32);
} else if (SCHED != 4 && OKC_PDL && pdl) {
for (int s = 0; s < STAGES && s < KGW; s++)
for (int ch = 0; ch < Rec::CHUNKS; ch++)
asm volatile("prefetch.global.L2 [%0];" :: "l"(wp + ((size_t)s * Rec::CHUNKS + ch) * 32));
}
PDL_WAIT();
if (trig) PDL_TRIGGER();
""" + _ZBODY_BODY_2 + r"""if constexpr (SCHED == 3) {
#pragma unroll
for (int s = 0; s < STAGES; s++) {
if (OKC_PDL && pdl) {
#pragma unroll
for (int ch = 0; ch < Rec::CHUNKS; ch++) ring[s][ch] = held[s][ch];
} else {
fetch(s, s);
}
}
#pragma unroll
for (int s = 0; s < STAGES; s++) consume(s, s, false);
} else if constexpr (SCHED == 1) {
""" + _ZBODY_BODY + r"""if constexpr (SC) {
if (tid == 0) {
int r;
do asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(ready) : "memory");
while (r < 1);
}
__syncthreads();
}
#pragma unroll
for (int p = 0; p < PER; p++) {
const int sl = tid + p * THREADS;
const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
if (sl >= SLOTS) continue;
float4 u = v[p];
if constexpr (SPLIT == 2) {
const int tt = tok >> 1;
const bool ok = tok < M;
const float2 f = qr[ok ? tt : 0];
const float y0 = f.y * fmaf(f.x, u.y, u.x), y8 = f.y * fmaf(f.x, u.w, u.z);
float s0 = ok ? y0 * y0 + y8 * y8 : 0.f;
#pragma unroll
for (int d = 4; d < 32; d <<= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, d);
if ((sl & 28) == 0 && ok) atomicAdd(rowss + tt, s0);
if (ok) {
bf16* o = out + (size_t)tt * ldo + n0 + row;
o[0] = __float2bfloat16_rn(y0 * __bfloat162float(colw[n0 + row]));
o[8] = __float2bfloat16_rn(y8 * __bfloat162float(colw[n0 + row + 8]));
}
continue;
}
if constexpr (SPLIT == 3) {
const __nv_bfloat162 h0 = __floats2bfloat162_rn(u.x, u.y), h8 = __floats2bfloat162_rn(u.z, u.w);
bf16* o = out + (size_t)tok * ldo + n0 + row;
if (tok < M) { o[0] = h0.x; o[8] = h8.x; }
if (tok + 1 < M) { o[ldo] = h0.y; o[ldo + 8] = h8.y; }
asm volatile("cp.async.wait_all;" ::: "memory");
const float* mp = mpre[sl];
float4 m[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
const int tk = tok + j;
const float a0 = __bfloat162float(j ? h0.y : h0.x), a8 = __bfloat162float(j ? h8.y : h8.x);
const float s0 = mp[2 * j], s8 = mp[2 * j + 1];
const float r0 = mp[4] * s0, r8 = mp[5] * s8, c0 = mp[6] * a0, c8 = mp[7] * a8;
m[j] = tk < M ? make_float4(a0 * a0 + a8 * a8, r0 * r0 + r8 * r8, r0 * c0 + r8 * c8, c0 * c0 + c8 * c8)
: make_float4(0.f, 0.f, 0.f, 0.f);
if (tk < M) {
const size_t xr = (size_t)(2 * tk) * N + n0 + row;
const float u0 = mp[8] * s0, u8 = mp[9] * s8, v0 = mp[10] * a0, v8 = mp[11] * a8;
e->xs[xr] = __float2bfloat16_rn(u0);
e->xs[xr + 8] = __float2bfloat16_rn(u8);
e->xs[xr + N] = __float2bfloat16_rn(v0);
e->xs[xr + N + 8] = __float2bfloat16_rn(v8);
e->uv[xr] = u0;
e->uv[xr + 8] = u8;
e->uv[xr + N] = v0;
e->uv[xr + N + 8] = v8;
}
}
#pragma unroll
for (int d = 4; d < 32; d <<= 1)
#pragma unroll
for (int j = 0; j < 2; j++) {
m[j].x += __shfl_xor_sync(0xffffffffu, m[j].x, d);
m[j].y += __shfl_xor_sync(0xffffffffu, m[j].y, d);
m[j].z += __shfl_xor_sync(0xffffffffu, m[j].z, d);
m[j].w += __shfl_xor_sync(0xffffffffu, m[j].w, d);
}
if ((sl & 28) == 0)
#pragma unroll
for (int j = 0; j < 2; j++)
if (tok + j < M) {
float* d = e->mom + ((rg & 15) * 8 + tok + j) * 4;
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
:: "l"(d), "f"(m[j].x), "f"(m[j].y), "f"(m[j].z), "f"(m[j].w) : "memory");
}
continue;
}
if constexpr (NORM) {
float s0 = tok < M ? u.x * u.x + u.z * u.z : 0.f, s1 = tok + 1 < M ? u.y * u.y + u.w * u.w : 0.f;
#pragma unroll
for (int d = 4; d < 32; d <<= 1) {
s0 += __shfl_xor_sync(0xffffffffu, s0, d);
s1 += __shfl_xor_sync(0xffffffffu, s1, d);
}
if ((sl & 28) == 0) {
if (tok < M) atomicAdd(rowss + tok, s0);
if (tok + 1 < M) atomicAdd(rowss + tok + 1, s1);
}
const float w0 = __bfloat162float(colw[n0 + row]), w8 = __bfloat162float(colw[n0 + row + 8]);
u.x *= w0; u.y *= w0; u.z *= w8; u.w *= w8;
}
if constexpr (SC) {
const int k0 = (int)n0 + row, k1 = k0 + 8;
const int q0 = (k0 & ~63) + 16 * ((k0 >> 2) & 3) + 2 * ((k0 >> 4) & 3) + (k0 & 1) + 8 * ((k0 >> 1) & 1);
const int q1 = (k1 & ~63) + 16 * ((k1 >> 2) & 3) + 2 * ((k1 >> 4) & 3) + (k1 & 1) + 8 * ((k1 >> 1) & 1);
#pragma unroll
for (int h = 0; h < 2; h++) {
if (tok + h >= M) continue;
const int4* rp = reinterpret_cast<const int4*>(rows + (tok + h) * 8);
const int4 ra = __ldcg(rp), rb = __ldcg(rp + 1);
const int d[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
const bf16 a0 = __float2bfloat16_rn(h ? u.y : u.x), a1 = __float2bfloat16_rn(h ? u.w : u.z);
#pragma unroll
for (int e = 0; e < 8; e++)
if (d[e] >= 0) {
out[(size_t)d[e] * ldo + q0] = a0;
out[(size_t)d[e] * ldo + q1] = a1;
}
}
continue;
}
bf16* o = out + (size_t)tok * ldo + n0 + row;
if (tok < M) { o[0] = __float2bfloat16_rn(u.x); o[8] = __float2bfloat16_rn(u.z); }
if (tok + 1 < M) { o[ldo] = __float2bfloat16_rn(u.y); o[ldo + 8] = __float2bfloat16_rn(u.w); }
}
return;
}
#pragma unroll
for (int p = 0; p < PER; p++) {
const int sl = tid + p * THREADS;
const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
if (sl >= SLOTS) continue;
float* a = acc + (size_t)tok * N + n0 + row;
if (tok < M) { atomicAdd(a, v[p].x); atomicAdd(a + 8, v[p].z); }
if (tok + 1 < M) { atomicAdd(a + N, v[p].y); atomicAdd(a + N + 8, v[p].w); }
}
__threadfence();
__syncthreads();
if (tid == 0) last = atomicAdd(ticket + rg, 1) == S - 1;
__syncthreads();
if (!last) return;
__threadfence();
for (int i = tid; i < M * TW / 2; i += THREADS) {
const int tok = i / (TW / 2), pr = i % (TW / 2);
float2* a = reinterpret_cast<float2*>(acc + (size_t)tok * N + n0) + pr;
const float2 sum = __ldcg(a);
reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * ldo + n0)[pr] = __floats2bfloat162_rn(sum.x, sum.y);
__stcg(a, make_float2(0.f, 0.f));
}
if (tid == 0) ticket[rg] = 0;
}
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0)) * 32, OCC)
stream_gemv(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
const int* __restrict__ eoff, bf16* __restrict__ out, float* __restrict__ acc, int* __restrict__ ticket,
int M, int N, int K, int S, uint32_t base4, bool pdl, int ldo) {
zbody<Rec, NW, STAGES, NB, RB, XRING, SCHED, false>(x, w, esc, eoff, out, acc, ticket, M, N, K, S, base4, pdl, true,
blockIdx.x, blockIdx.y, (size_t)blockIdx.y * gridDim.x + blockIdx.x, (size_t)gridDim.x * gridDim.y,
nullptr, nullptr, ldo);
}
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
void launch(const void* x, const void* w, const void* esc, const int* eoff, void* out, float* acc, int* ticket,
int M, int N, int K, int S, uint32_t base4, bool pdl, int ldo, cudaStream_t st) {
if (M > NB * 8) throw std::runtime_error("stream_gemv: m exceeds this variant's token blocks");
if (N % (16 * RB) || K % 64 || (K / 64) % (S * (NW / RB) * STAGES))
throw std::runtime_error("stream_gemv: shape does not divide into this variant's blocks");
if (SCHED == 3 && K / 64 != S * (NW / RB) * STAGES)
throw std::runtime_error("stream_gemv: SCHED 3 needs STAGES to cover each warp's whole K share");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / (16 * RB), S, 1);
cfg.blockDim = dim3((NW + (Rec::EXC ? 1 : 0)) * 32, 1, 1);
cfg.stream = st;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
const cudaError_t err = cudaLaunchKernelEx(&cfg, stream_gemv<Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED>,
(const bf16*)x, (const uint4*)w, (const int2*)esc, eoff, (bf16*)out, acc, ticket, M, N, K, S, base4, pdl, ldo);
if (err != cudaSuccess) throw std::runtime_error(std::string("stream_gemv launch failed: ") + cudaGetErrorString(err));
}
__device__ __forceinline__ uint2 ksplit2_loadhalf(const uint4* p, int half) {
uint2 v;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x),"=r"(v.y) : "l"(reinterpret_cast<const uint2*>(p)+half));
return v;
}
template <int J, int NB>
__device__ __forceinline__ void ksplit2_half(float (&accum)[NB][4],
const uint2 (&r)[3], const uint4 (&xv)[NB][2], uint32_t base4) {
const uint4 d=z12_decode8(J%2?r[0].y:r[0].x,J%2?r[1].y:r[1].x,J%2?r[2].y:r[2].x,base4);
const uint4 f=make_uint4(d.x,d.z,d.y,d.w);
#pragma unroll
for(int nb=0;nb<NB;nb++) {
float* c=accum[nb];
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(f.x), "r"(f.y), "r"(f.z), "r"(f.w), "r"(word<J>(xv[nb][0])), "r"(word<J>(xv[nb][1])));
}
}
template <int NB>
__device__ __forceinline__ void ksplit2_rows(const bf16* __restrict__ x, const int2* __restrict__ esc,
const int* __restrict__ off, int rb, int M, int K, float (*ecorr)[NB*8+1]) {
constexpr int TPL=NB*4, EB=16/TPL;
const int lane=threadIdx.x&31,r=lane&15,p=lane>>4;
const int begin=__ldg(off+rb*16+r),end=__ldg(off+rb*16+r+1);
float ea[TPL]={};
for(int e=begin;e<end;e+=EB) {
int2 v[EB];
#pragma unroll
for(int j=0;j<EB;j++) v[j]=__ldg(esc+min(e+j,end-1));
float xv[EB][TPL];
#pragma unroll
for(int j=0;j<EB;j++)
#pragma unroll
for(int q=0;q<TPL;q++) {
const int tok=p+2*q;
xv[j][q]=(e+j<end && tok<M)?__bfloat162float(x[(size_t)tok*K+(v[j].x&65535)]):0.f;
}
#pragma unroll
for(int j=0;j<EB;j++)
#pragma unroll
for(int q=0;q<TPL;q++) ea[q]+=__int_as_float(v[j].y)*xv[j][q];
}
#pragma unroll
for(int q=0;q<TPL;q++)ecorr[r][p+2*q]=ea[q];
}
template <class Rec, int NW, int NB, int CL, int ST, int OCC, int RB>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0))*32, OCC)
ksplit2_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
const int* __restrict__ eoff, bf16* __restrict__ out, int M, int N, int K, uint32_t base4) {
constexpr int NT = (NW + (Rec::EXC ? 1 : 0))*32, LS=NB*32, SLOTS=RB*LS;
__shared__ __align__(16) float4 partial[NW*SLOTS];
extern __shared__ __align__(16) float4 received[];
__shared__ float ecorr[16][NB*8+1];
const int tid=threadIdx.x, warp=tid/32, lane=tid%32, g=lane/4, t=lane%4;
const int rank=blockIdx.y, rowgroup=blockIdx.x*RB;
const int KG=K/64, slice=KG/CL, count=((warp+1)*slice)/NW-(warp*slice)/NW;
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if constexpr(Rec::EXC) {
if(warp==NW && rank<RB)
ksplit2_rows<NB>(x,esc,eoff,rowgroup+rank,M,K,ecorr);
}
if(warp<NW) {
const int start=rank*slice+(warp*slice)/NW;
float accum[RB][NB][4] = {};
static_assert(RB==2 && ST==1);
const uint4* wa=w+((size_t)rowgroup*KG+start)*Rec::CHUNKS*32+lane;
uint2 record_a[3],record_b[3];
#pragma unroll
for(int ch=0;ch<3;ch++)record_a[ch]=ksplit2_loadhalf(wa+ch*32,0);
for(int gi=0;gi<count;gi++) {
uint4 xv[NB][2];
#pragma unroll
for(int nb=0;nb<NB;nb++) {
const bf16* xp=x+(size_t)min(nb*8+g,M-1)*K+(start+gi)*64+8*t;
xv[nb][0]=ldg_x(xp);xv[nb][1]=ldg_x(xp+32);
}
const uint4* ca=wa+(size_t)gi*Rec::CHUNKS*32;
const uint4* cb=ca+(size_t)KG*Rec::CHUNKS*32;
#pragma unroll
for(int ch=0;ch<3;ch++)record_b[ch]=ksplit2_loadhalf(cb+ch*32,0);
ksplit2_half<0,NB>(accum[0],record_a,xv,base4);
ksplit2_half<1,NB>(accum[0],record_a,xv,base4);
#pragma unroll
for(int ch=0;ch<3;ch++)record_a[ch]=ksplit2_loadhalf(ca+ch*32,1);
ksplit2_half<0,NB>(accum[1],record_b,xv,base4);
ksplit2_half<1,NB>(accum[1],record_b,xv,base4);
#pragma unroll
for(int ch=0;ch<3;ch++)record_b[ch]=ksplit2_loadhalf(cb+ch*32,1);
ksplit2_half<2,NB>(accum[0],record_a,xv,base4);
ksplit2_half<3,NB>(accum[0],record_a,xv,base4);
if(gi+1<count) {
#pragma unroll
for(int ch=0;ch<3;ch++)record_a[ch]=ksplit2_loadhalf(ca+Rec::CHUNKS*32+ch*32,0);
}
ksplit2_half<2,NB>(accum[1],record_b,xv,base4);
ksplit2_half<3,NB>(accum[1],record_b,xv,base4);
}
#pragma unroll
for(int rb=0;rb<RB;rb++)
#pragma unroll
for(int nb=0;nb<NB;nb++)
partial[warp*SLOTS+rb*LS+nb*32+lane]=make_float4(accum[rb][nb][0],accum[rb][nb][1],accum[rb][nb][2],accum[rb][nb][3]);
}
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
for(int sl=tid;sl<SLOTS;sl+=NT) {
float4 sum=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int q=0;q<NW;q++) {
const float4 v=partial[q*SLOTS+sl];
sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
}
const int rb=sl/LS, ll=sl%LS;
uint32_t addr,local=(uint32_t)__cvta_generic_to_shared(received+rank*LS+ll);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(addr) : "r"(local), "r"(rb));
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(addr),"f"(sum.x),"f"(sum.y),"f"(sum.z),"f"(sum.w) : "memory");
}
asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory");
for(int sl=tid;rank<RB && sl<LS;sl+=NT) {
float4 sum=received[sl];
#pragma unroll
for(int r=1;r<CL;r++) {
const float4 v=received[r*LS+sl];
sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
}
const int tok=(sl/32)*8+2*(sl&3), r=(sl&31)/4;
if constexpr(Rec::EXC) {
sum.x+=ecorr[r][tok];sum.y+=ecorr[r][tok+1];
sum.z+=ecorr[r+8][tok];sum.w+=ecorr[r+8][tok+1];
}
const int row=(rowgroup+rank)*16+r;
if(tok<M) {out[(size_t)tok*N+row]=__float2bfloat16_rn(sum.x);out[(size_t)tok*N+row+8]=__float2bfloat16_rn(sum.z);}
if(tok+1<M) {out[(size_t)(tok+1)*N+row]=__float2bfloat16_rn(sum.y);out[(size_t)(tok+1)*N+row+8]=__float2bfloat16_rn(sum.w);}
}
}
template <class Rec, int NW, int NB, int CL, int ST, int OCC, int RB>
void ksplit2_launch(const void* x,const void* w,const void* esc,const int* eoff,void* out,
int M,int N,int K,uint32_t base4,cudaStream_t stream) {
if(M>NB*8 || N%(16*RB) || K%(64*CL) || K/(64*CL)<NW) throw std::runtime_error("invalid ksplit shape");
auto fn=ksplit2_kernel<Rec,NW,NB,CL,ST,OCC,RB>;
constexpr int dynamic=CL*NB*32*sizeof(float4);
static bool configured=false;
if(!configured) {
auto err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic);
if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
configured=true;
}
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(N/(16*RB),CL,1);
cfg.dynamicSmemBytes=dynamic;
cfg.blockDim=dim3((NW+(Rec::EXC?1:0))*32,1,1);cfg.stream=stream;
cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim={1,CL,1};cfg.attrs=attr;cfg.numAttrs=1;
auto err=cudaLaunchKernelEx(&cfg,ksplit2_kernel<Rec,NW,NB,CL,ST,OCC,RB>,(const bf16*)x,(const uint4*)w,
(const int2*)esc,eoff,(bf16*)out,M,N,K,base4);
if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
}
""")

ZFMT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>
struct Bf16Record;
struct Z12Record;
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
void launch(const void* x, const void* w, const void* esc, const int* eoff, void* out, float* acc, int* ticket,
int M, int N, int K, int S, uint32_t base4, bool pdl, int ldo, cudaStream_t st);
void gemm(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor eoff, torch::Tensor out, torch::Tensor acc,
torch::Tensor ticket, int64_t cid, int64_t S, int64_t base4, bool pdl) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
const void *xp = x.data_ptr(), *wp = w.data_ptr(), *ep = esc.data_ptr();
const int* op = (const int*)eoff.data_ptr();
void* outp = out.data_ptr();
const int ldo = out.stride(0);
float* ap = (float*)acc.data_ptr();
int* tp = (int*)ticket.data_ptr();
cudaStream_t st = at::cuda::getCurrentCUDAStream();
switch (cid) {
CASES
default: TORCH_CHECK(false, "unknown zfmt variant ", cid);
}
}
"""

ZFMT_RECORDS = {"b": "Bf16Record", "z": "Z12Record"}
ZFMT_ACC_FLOATS = 32 * 8192
ZFMT_TICKETS = 4096


def pack_bf16(w):
 n, k = w.shape
 v = w.reshape(n // 16, 2, 8, k // 64, 2, 4, 4, 2)  # block, h, g, group, half, t, j, e: row 16b + 8h + g, k 64G + 32half + 8t + 2j + e
 v = v.permute(0, 3, 6, 2, 5, 4, 1, 7)  # block, group, j, g, t, half, h, e
 empty = torch.zeros((0, 2), dtype=torch.int32, device=w.device)
 return {"w": v.reshape(n // 16, k // 64, 4, 32, 8).contiguous(), "esc": empty,
 "eoff": torch.zeros(n // 16 + 1, dtype=torch.int32, device=w.device), "base4": 0}


def _window(e7, blocks):
 n, k = e7.shape
 key = (torch.arange(n, device=e7.device) // 16)[:, None] * 128 + e7
 hist = torch.bincount(key.flatten(), minlength=blocks * 128).view(blocks, 128)
 below = torch.cat([hist.new_zeros(blocks, 1), hist.cumsum(1)], 1)
 outside = 16 * k - (below[:, 8:] - below[:, :-8])  # [blocks, base]: weights outside [base, base + 8)
 score = outside.max(0).values * (n * k + 1) + outside.sum(0)
 return int(score.argmin())


def _records(low, nib, blocks, groups):
 split = (blocks, 2, 8, groups, 2, 4, 4, 2)  # block, h, g, group, half, t, j, e
 lows = low.reshape(split).permute(0, 3, 1, 2, 5, 6, 4, 7).reshape(blocks, groups, 2, 32, 16)
 q = nib.reshape(split).permute(0, 3, 2, 5, 6, 4, 7, 1)  # block, group, g, t, j, half, e, h
 g, h = q[..., 0], q[..., 1]  # nibbles sign << 3 | code of rows g and g + 8
 codes = (((g >> 3) << 7) | ((h & 7) << 4) | ((h >> 3) << 3) | (g & 7)).reshape(blocks, groups, 1, 32, 16)
 return torch.cat([lows, codes], 2).to(torch.uint8).contiguous()


def _from_records(rec, base):
 blocks, groups = rec.shape[:2]
 rec = rec.to(torch.int32)
 low = rec[:, :, :2].reshape(blocks, groups, 2, 8, 4, 4, 2, 2)  # block, group, h, g, t, j, half, e
 low = low.permute(0, 2, 3, 1, 6, 4, 5, 7).reshape(blocks * 16, groups * 64)
 q = rec[:, :, 2].reshape(blocks, groups, 8, 4, 4, 2, 2)  # block, group, g, t, j, half, e
 nib = torch.stack([((q >> 7) << 3) | (q & 7), (((q >> 3) & 1) << 3) | ((q >> 4) & 7)], -1)  # ..., h
 nib = nib.permute(0, 7, 2, 1, 5, 3, 4, 6).reshape(blocks * 16, groups * 64)
 return ((nib >> 3) << 15) | ((base + (nib & 7)) << 8) | low


def pack_z12(w):
 n, k = w.shape
 assert w.dtype == torch.bfloat16 and n % 16 == 0 and k % 64 == 0 and k < 65536
 blocks, groups = n // 16, k // 64
 bits = w.contiguous().view(torch.int16).int() & 0xFFFF
 e7 = (bits >> 8) & 0x7F
 base = _window(e7, blocks)
 code = (e7 - base).clamp(0, 7)
 nib = ((bits >> 15) << 3) | code
 low = bits & 0xFF
 dbits = ((bits >> 15) << 15) | ((base + code) << 8) | low
 del e7, code

 rows, ks = (dbits != bits).nonzero().unbind(1)
 dec = torch.where(dbits >= 32768, dbits - 65536, dbits).to(torch.int16).view(torch.bfloat16)
 exact = w[rows, ks].double() - dec[rows, ks].double()  # both BF16, so the FP64 difference is exact
 first = exact.float()
 second = (exact - first.double()).float()
 two = second != 0
 rows, ks, vals = torch.cat([rows, rows[two]]), torch.cat([ks, ks[two]]), torch.cat([first, second[two]])
 by_row = torch.argsort(rows * k + ks, stable=True)
 rows, ks, vals = (a[by_row] for a in (rows, ks, vals))
 esc = torch.stack([((rows % 16) << 16) | ks, vals.view(torch.int32).to(torch.int64)], 1).to(torch.int32).contiguous()
 eoff = torch.cat([rows.new_zeros(1), torch.cumsum(torch.bincount(rows // 16, minlength=blocks), 0)]).to(torch.int32)
 rowoff = torch.cat([rows.new_zeros(1), torch.cumsum(torch.bincount(rows, minlength=n), 0)]).to(torch.int32)

 rec = _records(low, nib, blocks, groups)
 del nib, low
 if not torch.equal(_from_records(rec, base), dbits):
  raise ValueError("12-bit records do not decode to the clamped weights")
 recon = dec.double().index_put_((rows, ks), vals.double(), accumulate=True)
 if not torch.equal(recon, w.double()):
  raise ValueError("12-bit format plus exceptions does not reproduce the weights exactly")
 return {"w": rec, "esc": esc, "eoff": eoff, "rowoff": rowoff, "base4": base * 0x01010101, "base": base, "nesc": len(rows),
 "emax": int((eoff[1:] - eoff[:-1]).max())}


RZ_CUDA = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>
__device__ __forceinline__ uint32_t rz_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void rz_mbar_init(uint64_t* bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(rz_smem(bar)), "r"(count));
}
__device__ __forceinline__ void rz_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rz_smem(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void rz_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(rz_smem(bar)) : "memory");
}
__device__ __forceinline__ void rz_wait(uint64_t* bar, int parity) {
asm volatile(
"{\n.reg .pred P1;\nRZ_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra.uni RZ_DONE;\nbra.uni RZ_WAIT;\nRZ_DONE:\n}\n" :: "r"(rz_smem(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void rz_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(rz_smem(dst)), "l"(src), "r"(bytes), "r"(rz_smem(bar)) : "memory");
}
__device__ __forceinline__ void rz_tma(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
:: "r"(rz_smem(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(rz_smem(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint4 rz_lds(const uint8_t* p) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rz_smem(p)));
return v;
}
__device__ __forceinline__ uint64_t rz_desc(const void* p) {
return (uint64_t)((rz_smem(p) & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void rz_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void rz_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void rz_wgwait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int NT> struct RzMma;
RZ_WGMMA
static PFN_cuTensorMapEncodeTiled_v12000 rz_encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
}
return fn;
}
"""

RZ_SIG = "(const void* x, const void* wrec, const void* esc, const int* eoff, void* out, int M, int N, int K, int S, uint32_t base4, cudaStream_t stream)"


def _rz_wgmma(nt):
 nd = nt // 2
 d = ", ".join(f"%{i}" for i in range(nd))
 body = "".join(
 f'"wgmma.mma_async.sync.aligned.m64n{nt}k16.f32.bf16.bf16 {{{d}}}, '
 f'{{{", ".join(f"%{nd + 4 * j + q}" for q in range(4))}}}, %{nd + 16 + j}, p, 1, 1, 0;\\n"\n        '
 for j in range(4))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
 ins = ", ".join([f'"r"(a[{j}].{c})' for j in range(4) for c in "xyzw"] + [f'"l"(desc + {2 * j})' for j in range(4)]
 + ['"r"(1)'])
 return f"""
template <> struct RzMma<{nt}> {{
  static __device__ __forceinline__ void run(float (&d)[{nd}], const uint4 (&a)[4], uint64_t desc) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 20}, 0;\\n"
        {body}"}}\\n"
        : {outs}
        : {ins}
        : "memory");
  }}
}};
"""


def rz_source(nts=(16, 32)):
 return RZ_CUDA.replace("RZ_WGMMA", "\n".join(_rz_wgmma(nt) for nt in nts))


def _rz_perm(device):
 v = torch.arange(64, device=device)
 half, t, j, e = v // 32, v % 32 // 8, v % 8 // 2, v % 2
 return 16 * j + 8 * half + 2 * t + e


def rz_pack(w, bm):
 n, k = w.shape
 perm = _rz_perm(w.device)
 p = pack_z12(w.view(n, k // 64, 64)[:, :, perm].reshape(n, k))
 esc = p["esc"].clone()
 kv = esc[:, 0] & 0xFFFF
 esc[:, 0] = (esc[:, 0] & ~0xFFFF) | (kv // 64 * 64 + perm[kv % 64]).to(torch.int32)
 rec = p["w"].view(n // bm, bm // 16, k // 64, 1536).permute(0, 2, 1, 3).contiguous()
 return {"w": rec, "esc": esc, "eoff": p["eoff"], "base4": p["base4"], "emax": p["emax"], "nesc": p["nesc"]}


RZ_TABLE = {}


SMALL_VARIANTS = [
('row', 256, 1, 4096, 8, 0),
('fma', 1, 1, 256, 4, 2),
('small', 8, 1, 1, 4, 8, True, True, 4, 4, 8),
('small', 16, 1, 1, 4, 8, True, True, 4, 4, 8),
('small', 32, 1, 1, 8, 8, True, True, 2, 1, 4),
]
WGP_VARIANTS = [
(1, 1, 4, 32, 1, 3, 3, 128, 1),
]
ZFMT_VARIANTS = [
('z', 16, 4, 1, 2, 1, False, 0),
('z', 4, 2, 1, 2, 1, False, 0),
('z', 8, 2, 1, 1, 1, True, 0),
('z', 4, 2, 1, 2, 1, True, 0),
('z', 8, 2, 1, 2, 1, False, 0),
('z', 16, 1, 1, 2, 1, False, 2),
('z', 16, 1, 1, 1, 1, False, 2),
('z', 4, 2, 2, 3, 1, False, 4),
('z', 8, 2, 2, 1, 1, True, 0),
('z', 4, 2, 2, 1, 1, False, 0),
('z', 4, 1, 4, 4, 1, True, 0),
('z', 4, 1, 4, 4, 1, False, 0),
('z', 4, 4, 1, 4, 1, False, 3),
]

KSPLIT_VARIANTS = []
KSPLIT2_VARIANTS = [
('z', 7, 4, 2, 1, 2, 2),
]

TABLE = {
('o', 1): ('zfmt', ('z', 4, 2, 1, 2, 1, False, 0), 1),
('pooler', 1): ('zfmt', ('z', 8, 2, 1, 1, 1, True, 0), 1),
('qkv_gate', 1): ('zfmt', ('z', 16, 1, 1, 2, 1, False, 2), 1),
('router', 1): ('small', ('fma', 1, 1, 256, 4, 2), 1),
('unpooler', 1): ('small', ('row', 256, 1, 4096, 8, 0), 1),
('o', 8): ('zfmt', ('z', 4, 2, 1, 2, 1, True, 0), 1),
('pooler', 8): ('zfmt', ('z', 8, 2, 1, 2, 1, False, 0), 1),
('qkv_gate', 8): ('zfmt', ('z', 16, 4, 1, 2, 1, False, 0), 1),
('router', 8): ('small', ('small', 8, 1, 1, 4, 8, True, True, 4, 4, 8), 8),
('unpooler', 8): ('zfmt', ('z', 16, 1, 1, 1, 1, False, 2), 1),
('o', 16): ('zfmt', ('z', 4, 2, 2, 3, 1, False, 4), 1),
('pooler', 16): ('zfmt', ('z', 8, 2, 2, 1, 1, True, 0), 1),
('qkv_gate', 16): None,
('router', 16): ('small', ('small', 16, 1, 1, 4, 8, True, True, 4, 4, 8), 8),
('unpooler', 16): ('zfmt', ('z', 4, 2, 2, 1, 1, False, 0), 1),
('o', 32): None,
('pooler', 32): ('ksplit2', ('z', 7, 4, 2, 1, 2, 2), 1),
('qkv_gate', 32): None,
('router', 32): ('small', ('small', 32, 1, 1, 8, 8, True, True, 2, 1, 4), 4),
('unpooler', 32): ('zfmt', ('z', 4, 1, 4, 4, 1, True, 0), 1),
}
FALLBACK = {
('o', 1): None,
('pooler', 1): None,
('qkv_gate', 1): None,
('o', 8): None,
('pooler', 8): None,
('qkv_gate', 8): None,
('unpooler', 8): None,
('o', 16): None,
('pooler', 16): None,
('qkv_gate', 16): None,
('unpooler', 16): None,
('pooler', 32): None,
('unpooler', 32): None,
}
EMAX_MAX = {1: 192, 8: 64, 16: 64, 32: 40}
TABLE_MS = (1, 8, 16, 32)
TMA_TABLE = {
('pooler', 128): 2,
}
TMA_BM = 64


def _tma_wgmma(bn):
 nreg = bn // 2
 regs = ", ".join(f"%{i}" for i in range(nreg))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return f"""
__device__ __forceinline__ void tp_wgmma_n{bn}(float* d, uint64_t da, uint64_t db) {{
    asm volatile(
        "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"
        : {outs}
        : "l"(da), "l"(db), "r"(1));
}}
"""


TMA_CUDA_SRC = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
__device__ __forceinline__ uint32_t tp_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void tp_mbar_init(uint64_t* bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tp_smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void tp_mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(tp_smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tp_mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(tp_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void tp_mbar_wait(uint64_t* bar, int parity) {
asm volatile(
"{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra.uni DONE;\nbra.uni LAB_WAIT;\nDONE:\n}\n" :: "r"(tp_smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tp_tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
:: "r"(tp_smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(tp_smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ uint64_t tp_make_desc(const void* p) {
uint64_t d = 0;
d |= (uint64_t)((tp_smem_u32(p) & 0x3FFFF) >> 4);
d |= (uint64_t)(16 >> 4) << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= 1ull << 62;
return d;
}
__device__ __forceinline__ void tp_wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void tp_wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void tp_wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
WGMMA_FNS
__device__ __forceinline__ void tp_store_bf16x4(__nv_bfloat16* dst, float4 v) {
__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
*reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
}
constexpr int BM = 64, BN = 128, BK = 64, STAGES = 8;
constexpr int WN = BN / 2;
constexpr int A_BYTES = BM * BK * 2;
constexpr int B_BYTES = BN * BK * 2;
constexpr int STAGE = A_BYTES + B_BYTES;
constexpr int RS = BM + 4;
constexpr int Q = BM / 4;
template <bool NORM>
__global__ void __launch_bounds__(384, 1) tma_proj_kernel(
const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap xmap,
__nv_bfloat16* __restrict__ out, int m, int n, int kb_total,
const __nv_bfloat16* __restrict__ gain, float* __restrict__ ss, const int* __restrict__ rows,
const int* __restrict__ ready) {
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
__shared__ __align__(8) uint64_t full[STAGES], empty[STAGES], recvbar;
const int wg = threadIdx.x / 128, tid = threadIdx.x % 128;
const int split = gridDim.y, rank = blockIdx.y;
const int kb0 = rank * kb_total / split, kb1 = (rank + 1) * kb_total / split;
const int nkb = kb1 - kb0;
const int row0 = blockIdx.x * BM;
if (threadIdx.x == 0) {
for (int s = 0; s < STAGES; s++) { tp_mbar_init(&full[s], 1); tp_mbar_init(&empty[s], 2); }
tp_mbar_init(&recvbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
float acc[WN / 2];
if (wg == 0) {
if (tid == 0) {
for (int i = 0, s = 0, lap = 0; i < nkb; i++) {
if (lap > 0) tp_mbar_wait(&empty[s], (lap - 1) & 1);
tp_mbar_expect_tx(&full[s], STAGE);
uint8_t* base = smem + s * STAGE;
tp_tma_load_2d(base, &wmap, &full[s], 0, (blockIdx.x * kb_total + kb0 + i) * BM);
tp_tma_load_2d(base + A_BYTES, &xmap, &full[s], (kb0 + i) * BK, 0);
if (++s == STAGES) { s = 0; lap++; }
}
}
} else {
#pragma unroll
for (int j = 0; j < WN / 2; j++) acc[j] = 0.f;
const int b_off = (wg - 1) * WN * 128;
for (int i = 0, s = 0, lap = 0, prev = 0; i < nkb; i++) {
tp_mbar_wait(&full[s], lap & 1);
const uint8_t* a = smem + s * STAGE;
const uint8_t* b = smem + s * STAGE + A_BYTES + b_off;
tp_wgmma_fence();
#pragma unroll
for (int kk = 0; kk < BK / 16; kk++) tp_wgmma_n64(acc, tp_make_desc(a + kk * 32), tp_make_desc(b + kk * 32));
tp_wgmma_commit();
tp_wgmma_wait<1>();
if (i > 0 && tid == 0) tp_mbar_arrive(&empty[prev]);
prev = s;
if (++s == STAGES) { s = 0; lap++; }
}
tp_wgmma_wait<0>();
}
__syncthreads();
float* red = reinterpret_cast<float*>(smem);
if (wg > 0) {
const int warp = tid / 32, lane = tid % 32;
const int r = warp * 16 + lane / 4;
#pragma unroll
for (int j = 0; j < WN / 8; j++) {
const int c = (wg - 1) * WN + j * 8 + 2 * (lane & 3);
red[c * RS + r] = acc[4 * j];
red[(c + 1) * RS + r] = acc[4 * j + 1];
red[c * RS + r + 8] = acc[4 * j + 2];
red[(c + 1) * RS + r + 8] = acc[4 * j + 3];
}
}
__syncthreads();
const int t0 = rank * m / split, t1 = (rank + 1) * m / split;
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
const int tmax = (m + split - 1) / split;
float* recv = reinterpret_cast<float*>(smem + STAGES * STAGE);
const uint32_t recv_s = tp_smem_u32(recv), bar_s = tp_smem_u32(&recvbar);
for (int i = 1; i < split; i++) {
const int o = (rank + i) % split;
const int ot0 = o * m / split, ot1 = (o + 1) * m / split;
const int slot = rank < o ? rank : rank - 1;
uint32_t rbase, rbar;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbase) : "r"(recv_s), "r"(o));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rbar) : "r"(bar_s), "r"(o));
for (int idx = threadIdx.x; idx < (ot1 - ot0) * Q; idx += 384) {
const int tl = idx / Q, q = idx % Q;
const float4 v = *reinterpret_cast<const float4*>(red + (ot0 + tl) * RS + q * 4);
const uint32_t dst = rbase + ((slot * tmax + tl) * RS + q * 4) * 4;
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
}
if (threadIdx.x == 0) tp_mbar_expect_tx(&recvbar, (split - 1) * (t1 - t0) * Q * 16);
tp_mbar_wait(&recvbar, 0);
if constexpr (NORM) {
if (threadIdx.x == 0) {
int v;
do asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ready) : "memory");
while (v < m);
}
__syncthreads();
}
for (int idx = threadIdx.x; idx < (t1 - t0) * Q; idx += 384) {
const int tl = idx / Q, q = idx % Q;
float4 sum = *reinterpret_cast<const float4*>(red + (t0 + tl) * RS + q * 4);
for (int b = 0; b < split - 1; b++) {
const float4 v = *reinterpret_cast<const float4*>(recv + (b * tmax + tl) * RS + q * 4);
sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
}
if constexpr (NORM) {
const unsigned half = 0xffffu << (threadIdx.x & 16);
float sq = sum.x * sum.x + sum.y * sum.y + sum.z * sum.z + sum.w * sum.w;
#pragma unroll
for (int d = 1; d < 16; d <<= 1) sq += __shfl_xor_sync(half, sq, d);
if (q == 0) atomicAdd(ss + t0 + tl, sq);
const uint2 gw = *reinterpret_cast<const uint2*>(gain + row0 + q * 4);
const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw.x));
const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw.y));
sum.x *= g01.x; sum.y *= g01.y; sum.z *= g23.x; sum.w *= g23.y;
const __nv_bfloat162 v01 = __floats2bfloat162_rn(sum.x, sum.y), v23 = __floats2bfloat162_rn(sum.z, sum.w);
const int4* rp = reinterpret_cast<const int4*>(rows + (t0 + tl) * 8);
const int4 ra = __ldcg(rp), rb = __ldcg(rp + 1);
const int d[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
const int col = row0 + 16 * (q & 3) + 2 * (q >> 2);
#pragma unroll
for (int s = 0; s < 8; s++)
if (d[s] >= 0) {
__nv_bfloat16* o = out + (size_t)d[s] * n + col;
*reinterpret_cast<__nv_bfloat162*>(o) = v01;
*reinterpret_cast<__nv_bfloat162*>(o + 8) = v23;
}
} else {
tp_store_bf16x4(out + (size_t)(t0 + tl) * n + row0 + q * 4, sum);
}
}
}
static PFN_cuTensorMapEncodeTiled_v12000 tp_encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
}
return fn;
}
static CUtensorMap tp_make_map(const void* ptr, int rows, int cols, int box_rows) {
CUtensorMap map;
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = tp_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
return map;
}
template <bool NORM>
void tma_launch(const void* x, const void* wp, void* out, int m, int n, int k, int split, const void* gain, float* ss,
const int* rows, const int* ready, cudaStream_t stream) {
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(tma_proj_kernel<NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 231424);
configured = true;
}
const int recv = (split - 1) * ((m + split - 1) / split) * RS * 4;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(n / BM, split, 1);
cfg.blockDim = dim3(384, 1, 1);
cfg.dynamicSmemBytes = STAGES * STAGE + recv + 1024;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1;
attr[0].val.clusterDim.y = split;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
const CUtensorMap wmap = tp_make_map(wp, n * (k / 64), 64, BM);
const CUtensorMap xmap = tp_make_map(x, m, k, BN);
cudaError_t err = cudaLaunchKernelEx(&cfg, tma_proj_kernel<NORM>, wmap, xmap, (__nv_bfloat16*)out, m, n, k / 64,
(const __nv_bfloat16*)gain, ss, rows, ready);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("tma_proj launch failed: ") + cudaGetErrorString(err));
}
}
template void tma_launch<false>(const void*, const void*, void*, int, int, int, int, const void*, float*, const int*, const int*, cudaStream_t);
template void tma_launch<true>(const void*, const void*, void*, int, int, int, int, const void*, float*, const int*, const int*, cudaStream_t);
"""

TMA_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
template <bool NORM>
void tma_launch(const void* x, const void* wp, void* out, int m, int n, int k, int split, const void* gain, float* ss,
const int* rows, const int* ready, cudaStream_t stream);
void tma_proj(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t split) {
tma_launch<false>(x.data_ptr(), wp.data_ptr(), out.data_ptr(), x.size(0), out.size(1), x.size(1), split,
nullptr, nullptr, nullptr, nullptr, at::cuda::getCurrentCUDAStream());
}
void tma_proj_norm(torch::Tensor x, torch::Tensor wp, torch::Tensor out, int64_t split, torch::Tensor gain,
torch::Tensor ss, torch::Tensor rows, torch::Tensor ready) {
tma_launch<true>(x.data_ptr(), wp.data_ptr(), out.data_ptr(), x.size(0), out.size(1), x.size(1), split,
gain.data_ptr(), ss.data_ptr<float>(), rows.data_ptr<int>(), ready.data_ptr<int>(),
at::cuda::getCurrentCUDAStream());
}
"""


def _tma_pack(w):
 n, k = w.shape
 return w.view(n // TMA_BM, TMA_BM, k // 64, 64).permute(0, 2, 1, 3).contiguous()
LARGEM_TABLE = {
('router', 32): (64, 1, 1, 32, 1, True, False),
('router', 128): (32, 1, 1, 16, 2, True, False),
('router', 256): (32, 1, 2, 8, 2, True, False),
}

LARGEM_CUDA = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ void cluster_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void sts_b32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
__device__ __forceinline__ uint4 lds_v4(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
return v;
}
__device__ __forceinline__ uint64_t desc(const void* p) {
uint64_t a = smem_u32(p);
return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void red4(float* d, float4 v) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void red2(float* d, float a, float b) {
asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(d), "f"(a), "f"(b) : "memory");
}
__device__ __forceinline__ void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acquire(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int BN> struct Mma;
WGMMA_STRUCTS
template <int BN, int STAGES, int KC, int KB, bool TWO_W, int NWG, bool ZF, bool EPI>
__global__ void __launch_bounds__(128 * (1 + NWG), 1) proj_kernel(
const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tw2,
void* __restrict__ out, int M, int N, int ktiles, int per, int ks, int* __restrict__ sync, bool pdl) {
static_assert(!ZF || (TWO_W && KC == 1), "zfill is the KC 1 router path");
static_assert(NWG == 2 || KC == 1, "the cluster reduction assumes 128-token tiles");
static_assert(!EPI || (!TWO_W && KC == 1), "the shared-memory epilogue is the bf16 KC 1 path");
constexpr int BM = 64 * NWG;
constexpr int A_BYTES = BM * 128;
constexpr int B_BYTES = BN * 128;
constexpr int NB = TWO_W ? 2 : 1;
constexpr int STAGE_BYTES = KB * (A_BYTES + NB * B_BYTES);
constexpr int W_OFF = KB * A_BYTES;
constexpr int NACC = BN / 2;
constexpr int LD = BN + 4;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
uint64_t* full = reinterpret_cast<uint64_t*>(smem + STAGES * STAGE_BYTES);
uint64_t* empty = full + STAGES;
constexpr bool zfill = ZF;
__shared__ int epoch_s, ticket_s;
int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;
if constexpr (ZF) {
const int tiles = gridDim.x * gridDim.y;
if (threadIdx.x == 0)
ticket_s = (int)atomicInc(reinterpret_cast<unsigned*>(sync + 2 * tiles), tiles * gridDim.z - 1);
__syncthreads();
bx = ticket_s % gridDim.x;
by = ticket_s / gridDim.x % gridDim.y;
bz = ticket_s / tiles;
}
const int tile = by * gridDim.x + bx;
int* flag = sync + gridDim.x * gridDim.y + tile;
const int wg = threadIdx.x / 128;
const int t = threadIdx.x % 128;
const int cz = KC > 1 ? cluster_rank() : 0;
const int n0 = bx * BN, m0 = by * BM;
const int k_step0 = bz * per;
const int nsteps = min(per, ktiles - k_step0);
if (threadIdx.x == 0) {
for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NWG); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
PDL_TRIGGER();
if (wg == 0) {
if constexpr (NWG == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
if (t == 0) {
const int wrow = bx * ktiles * KB * BN;
const int pre = OKC_PDL && pdl ? min(STAGES, nsteps) : 0;
for (int i = 0; i < pre; ++i) {
mbar_expect_tx(&full[i], STAGE_BYTES);
const int kt = k_step0 + i;
tma_load(smem + i * STAGE_BYTES + W_OFF, &tw, &full[i], 0, wrow + kt * KB * BN);
if (TWO_W) tma_load(smem + i * STAGE_BYTES + W_OFF + KB * B_BYTES, &tw2, &full[i], 0, wrow + kt * KB * BN);
}
PDL_WAIT();
for (int i = 0; i < pre; ++i) {
const int kt = k_step0 + i;
#pragma unroll
for (int kc = 0; kc < KB; ++kc) tma_load(smem + i * STAGE_BYTES + kc * A_BYTES, &tx, &full[i], (kt * KB + kc) * 64, m0);
}
for (int i = pre; i < nsteps; ++i) {
int s = i % STAGES;
mbar_wait(&empty[s], ((i / STAGES) & 1) ^ 1);
mbar_expect_tx(&full[s], STAGE_BYTES);
uint8_t* st = smem + s * STAGE_BYTES;
int kt = k_step0 + i;
#pragma unroll
for (int kc = 0; kc < KB; ++kc) tma_load(st + kc * A_BYTES, &tx, &full[s], (kt * KB + kc) * 64, m0);
tma_load(st + W_OFF, &tw, &full[s], 0, wrow + kt * KB * BN);
if (TWO_W) tma_load(st + W_OFF + KB * B_BYTES, &tw2, &full[s], 0, wrow + kt * KB * BN);
}
} else if (zfill && t >= 32) {
PDL_WAIT();
if (t == 32) epoch_s = atomicAdd(sync + tile, 1) / ks;
if (bz == 0) {
const int rows = min(BM, M - m0);
for (int idx = t - 32; idx < rows * BN / 4; idx += 96)
*reinterpret_cast<float4*>(static_cast<float*>(out) + (size_t)(m0 + idx / (BN / 4)) * N + n0 + (idx % (BN / 4)) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
__threadfence();
named_sync(2, 96);
if (t == 32) st_release(flag, epoch_s + 1);
}
named_arrive(3, 96 + 128 * NWG);
}
} else {
if constexpr (NWG == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
const int c = wg - 1;
float acc[NACC];
#pragma unroll
for (int j = 0; j < NACC; ++j) acc[j] = 0.f;
for (int i = 0; i < nsteps; ++i) {
int s = i % STAGES;
mbar_wait(&full[s], (i / STAGES) & 1);
uint8_t* st = smem + s * STAGE_BYTES;
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4 * KB; ++kk) {
const int kc = kk / 4, ko = (kk % 4) * 32;
uint64_t da = desc(st + kc * A_BYTES + c * 64 * 128 + ko);
Mma<BN>::run(acc, da, desc(st + W_OFF + kc * B_BYTES + ko));
if (TWO_W) Mma<BN>::run(acc, da, desc(st + W_OFF + (KB + kc) * B_BYTES + ko));
}
wg_commit();
wg_wait<1>();
if (i > 0 && t == 0) mbar_arrive(&empty[(i - 1) % STAGES]);
}
wg_wait<0>();
PDL_WAIT();
const int warp = t / 32, lane = t % 32;
const int row0 = c * 64 + warp * 16 + lane / 4;
const int col0 = (lane % 4) * 2;
if (KC > 1) {
named_sync(1, 256);
float* buf = reinterpret_cast<float*>(smem);
#pragma unroll
for (int j = 0; j < NACC; j += 2) {
int r = row0 + 8 * ((j / 2) % 2);
*reinterpret_cast<float2*>(buf + r * LD + (j / 4) * 8 + col0) = make_float2(acc[j], acc[j + 1]);
}
} else if constexpr (EPI) {
constexpr int TLD = BN * 2 + 16;
const uint32_t tile = smem_u32(smem);
named_sync(1, 128 * NWG);
#pragma unroll
for (int j = 0; j < NACC; j += 2) {
const __nv_bfloat162 v = __floats2bfloat162_rn(acc[j], acc[j + 1]);
sts_b32(tile + (row0 + 8 * ((j / 2) % 2)) * TLD + ((j / 4) * 8 + col0) * 2, *reinterpret_cast<const uint32_t*>(&v));
}
named_sync(1, 128 * NWG);
constexpr int CH = BN / 8;
for (int idx = threadIdx.x - 128; idx < BM * CH; idx += 128 * NWG) {
const int r = idx / CH, ch = idx % CH;
if (m0 + r < M)
*reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out) + (size_t)(m0 + r) * N + n0 + ch * 8) = lds_v4(tile + r * TLD + ch * 16);
}
} else {
if (zfill) {
named_sync(3, 96 + 128 * NWG);
if (t == 0 && c == 0) while (ld_acquire(flag) != epoch_s + 1) {}
named_sync(1, 128 * NWG);
}
#pragma unroll
for (int j = 0; j < NACC; j += 2) {
int r = m0 + row0 + 8 * ((j / 2) % 2);
size_t o = (size_t)r * N + n0 + (j / 4) * 8 + col0;
if (r >= M) continue;
if (!TWO_W) *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out) + o) = __floats2bfloat162_rn(acc[j], acc[j + 1]);
else if (ks > 1) red2(static_cast<float*>(out) + o, acc[j], acc[j + 1]);
else *reinterpret_cast<float2*>(static_cast<float*>(out) + o) = make_float2(acc[j], acc[j + 1]);
}
}
}
if (KC > 1) {
cluster_sync();
PDL_WAIT();
constexpr int R = (128 + KC - 1) / KC;
const int rows = min(R, 128 - cz * R);
const float* buf = reinterpret_cast<const float*>(smem);
for (int idx = threadIdx.x; idx < rows * BN / 4; idx += 384) {
int r = cz * R + idx / (BN / 4), c4 = (idx % (BN / 4)) * 4;
uint32_t local = smem_u32(buf + r * LD + c4);
float4 p[KC];
#pragma unroll
for (int q = 0; q < KC; ++q) {
uint32_t ra;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local), "r"(q));
asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(p[q].x), "=f"(p[q].y), "=f"(p[q].z), "=f"(p[q].w) : "r"(ra) : "memory");
}
float4 v = p[0];
#pragma unroll
for (int q = 1; q < KC; ++q) { v.x += p[q].x; v.y += p[q].y; v.z += p[q].z; v.w += p[q].w; }
if (m0 + r < M) {
size_t o = (size_t)(m0 + r) * N + n0 + c4;
if (TWO_W) {
if (ks > 1) red4(static_cast<float*>(out) + o, v);
else *reinterpret_cast<float4*>(static_cast<float*>(out) + o) = v;
} else {
__nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
*reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + o) = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
}
}
}
cluster_sync();
}
}
static CUtensorMap make_map(void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes, int box_rows) {
CUtensorMap m;
cuuint64_t dims[2] = {cols, rows};
cuuint64_t strides[1] = {row_bytes};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
return m;
}
template <int BN, int STAGES, int KC, int KB, bool TWO_W, int NWG, bool ZF, bool EPI>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t n, int64_t ks, torch::Tensor sync, bool pdl) {
int M = x.size(0), K = x.size(1), N = n;
int ktiles = K / (64 * KB);
int splits = KC * ks;
int per = (ktiles + splits - 1) / splits;
TORCH_CHECK(N % BN == 0 && K % (64 * KB) == 0 && per * (splits - 1) < ktiles && KB * BN <= 256 && (!ZF || ks > 1), "shape");
CUtensorMap tx = make_map(x.data_ptr(), M, K, (uint64_t)x.stride(0) * 2, 64 * NWG);
CUtensorMap tw = make_map(w.data_ptr(), (uint64_t)N * K / 64, 64, 128, KB * BN);
CUtensorMap tw2 = make_map(w2.data_ptr(), (uint64_t)N * K / 64, 64, 128, KB * BN);
constexpr int BM = 64 * NWG;
constexpr int SMEM = STAGES * KB * (BM * 128 + (TWO_W ? 2 : 1) * BN * 128) + 2 * STAGES * 8 + 1024;
static_assert(KC == 1 || 128 * (BN + 4) * 4 <= STAGES * KB * (BM * 128 + (TWO_W ? 2 : 1) * BN * 128), "reduction buffer");
auto kern = proj_kernel<BN, STAGES, KC, KB, TWO_W, NWG, ZF, EPI>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / BN, (M + BM - 1) / BM, splits);
cfg.blockDim = dim3(128 * (1 + NWG));
cfg.dynamicSmemBytes = SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
cfg.numAttrs = 0;
if (!ZF) {
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = KC;
cfg.numAttrs = 1;
}
cfg.attrs = attr;
add_pdl(cfg, attr, pdl);
cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tx, tw, tw2, out.data_ptr(), M, N, ktiles, per, (int)ks, sync.data_ptr<int>(), pdl);
TORCH_CHECK(e == cudaSuccess, "launch failed: ", cudaGetErrorString(e));
}
namespace swapk {
constexpr int ST = 4, STEPS = 8, WB = 16384, SB = WB + 32768, SMEM = ST * SB + 2 * ST * 8 + 1024;
__device__ __forceinline__ void bar_tx(uint32_t b, uint32_t n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t ph) {
asm volatile("{\n.reg .pred P;\nSWAP_W:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra SWAP_W;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ uint64_t sd(uint32_t a) { return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
__device__ __forceinline__ void half(const float* acc, int h, uint32_t stg, const CUtensorMap* to, int col, int t) {
const int warp = t / 32, lane = t % 32;
#pragma unroll
for (int g = 0; g < 8; ++g) {
const int r = g * 8 + (lane & 7), ch = warp * 2 + ((lane >> 3) & 1), a = 4 * (8 * h + g);
__nv_bfloat162 lo = __floats2bfloat162_rn(acc[a], acc[a + 1]), hi = __floats2bfloat162_rn(acc[a + 2], acc[a + 3]);
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(stg + r * 128 + ((ch ^ (r & 7)) << 4)), "r"(*reinterpret_cast<uint32_t*>(&lo)), "r"(*reinterpret_cast<uint32_t*>(&hi)) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
if (t == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(to), "r"(col), "r"(64 * h), "r"(stg) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
}
__global__ void __launch_bounds__(256, 1) kern(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap to, const uint8_t* __restrict__ wp) {
extern __shared__ __align__(1024) uint8_t raw[];
const uint32_t s0 = (smem_u32(raw) + 1023) & ~1023u, full = s0 + ST * SB, empty = full + ST * 8;
const int tid = threadIdx.x, wg = tid / 128, t = tid % 128, nt = blockIdx.x;
uint64_t pw, px;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
auto wissue = [&](int i) {
const uint32_t st = s0 + (i % ST) * SB, fb = full + (i % ST) * 8;
bar_tx(fb, SB);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" :: "r"(st), "l"(wp + ((size_t)nt * STEPS + i) * WB), "r"(WB), "r"(fb), "l"(pw) : "memory");
};
auto xissue = [&](int i) {
const uint32_t st = s0 + (i % ST) * SB, fb = full + (i % ST) * 8;
#pragma unroll
for (int kc = 0; kc < 2; ++kc)
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;" :: "r"(st + WB + kc * 16384), "l"(&tx), "r"(fb), "r"((2 * i + kc) * 64), "r"(0), "l"(px) : "memory");
};
if (tid == 0) {
asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(&to) : "memory");
for (int s = 0; s < ST; ++s) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(full + s * 8));
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(empty + s * 8));
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
for (int i = 0; i < ST; ++i) wissue(i);
PDL_WAIT();
for (int i = 0; i < ST; ++i) xissue(i);
}
__syncthreads();
PDL_TRIGGER();
if (wg == 0) {
if (t == 0)
for (int i = ST; i < STEPS; ++i) { bar_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1); wissue(i); xissue(i); }
return;
}
float acc[64];
#pragma unroll
for (int j = 0; j < 64; ++j) acc[j] = 0.f;
#pragma unroll 1
for (int i = 0; i < STEPS; ++i) {
const uint32_t st = s0 + (i % ST) * SB;
bar_wait(full + (i % ST) * 8, (i / ST) & 1);
wg_fence();
#pragma unroll
for (int kk = 0; kk < 8; ++kk) Mma<128>::run(acc, sd(st + (kk / 4) * 8192 + (kk % 4) * 32), sd(st + WB + (kk / 4) * 16384 + (kk % 4) * 32));
wg_commit();
wg_wait<1>();
if (i > 0 && t == 0 && i - 1 + ST < STEPS) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(empty + ((i - 1) % ST) * 8) : "memory");
}
wg_wait<0>();
if (t == 0) PDL_WAIT();
half(acc, 0, s0, &to, nt * 64, t);
half(acc, 1, s0 + 8192, &to, nt * 64, t);
if (t == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
}
void largem_swap(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool pdl) {
CUtensorMap tx = make_map(x.data_ptr(), x.size(0), 1024, (uint64_t)x.stride(0) * 2, 128), to = make_map(out.data_ptr(), x.size(0), 8192, 16384, 64);
cudaFuncSetAttribute(swapk::kern, cudaFuncAttributeMaxDynamicSharedMemorySize, swapk::SMEM);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(256);
cfg.dynamicSmemBytes = swapk::SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
cudaError_t e = cudaLaunchKernelEx(&cfg, swapk::kern, tx, to, static_cast<const uint8_t*>(w.data_ptr()));
TORCH_CHECK(e == cudaSuccess, "swap launch failed: ", cudaGetErrorString(e));
}
"""

LARGEM_WGMMA = r"""
template <> struct Mma<BN_> {
__device__ __forceinline__ static void run(float* d, uint64_t da, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %NS, 0;\n"
"wgmma.mma_async.sync.aligned.m64nBN_k16.f32.bf16.bf16 {REGS}, %NA, %NB, p, 1, 1, 0, 0;\n}\n"
: CONS : "l"(da), "l"(db), "r"(1));
}
};
"""

LARGEM_SIG = '(torch::Tensor x, torch::Tensor w, torch::Tensor w2, torch::Tensor out, int64_t n, int64_t ks, torch::Tensor sync, bool pdl)'
LARGEM_SMEM_LIMIT = 227 * 1024


def largem_stages(bn, kb, two, nwg):
 return min(8, (LARGEM_SMEM_LIMIT - 2048) // (kb * (64 * nwg * 128 + (2 if two else 1) * bn * 128)))


def largem_pack(w, bn):
 n, k = w.shape
 return w.view(n // bn, bn, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(n * k // 64, 64)
LT_TABLE = {
('o', 32): (66, 394, 35, 1, 0, 0, 7, 0, 5),
('o', 128): (66, 18, 35, 1, 0, 0, 6, 0, 5),
('qkv_gate', 256): (66, 27, 35, 1, 0, 0, 0, 0, 2),
('o', 256): (66, 20, 35, 1, 0, 0, 4, 0, 3),
('pooler', 256): (66, 18, 35, 1, 0, 0, 0, 0, 2),
('unpooler', 256): (66, 20, 35, 1, 0, 0, 4, 0, 2),
}

LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cstring>
#include <vector>
#define LT_CHECK(expr) do { cublasStatus_t s_ = (expr); TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, #expr, " -> ", (int)s_); } while (0)
struct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; };
static std::vector<LtPlan> lt_plans;
static LtPlan lt_descs(int64_t n, int64_t m, int64_t k, bool f32) {
LtPlan p;
const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k));
LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k));
LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, f32 ? CUDA_R_32F : CUDA_R_16BF, n, m, n));
return p;
}
static cublasStatus_t lt_algo(bool f32, const std::vector<int64_t>& c, cublasLtMatmulAlgo_t* algo) {
const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
cublasStatus_t s = cublasLtMatmulAlgoInit(at::cuda::getCurrentCUDABlasLtHandle(), CUBLAS_COMPUTE_32F, CUDA_R_32F,
CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)c[0], algo);
const cublasLtMatmulAlgoConfigAttributes_t attrs32[6] = {
CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION};
for (int i = 0; i < 6 && s == CUBLAS_STATUS_SUCCESS; i++) {
const uint32_t v = (uint32_t)c[1 + i];
s = cublasLtMatmulAlgoConfigSetAttribute(algo, attrs32[i], &v, sizeof(v));
}
const cublasLtMatmulAlgoConfigAttributes_t attrs16[2] = {CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
for (int i = 0; i < 2 && s == CUBLAS_STATUS_SUCCESS; i++) {
const uint16_t v = (uint16_t)c[7 + i];
s = cublasLtMatmulAlgoConfigSetAttribute(algo, attrs16[i], &v, sizeof(v));
}
return s;
}
int64_t lt_plan(int64_t n, int64_t m, int64_t k, bool f32, std::vector<int64_t> cfg) {
LtPlan p = lt_descs(n, m, k, f32);
LT_CHECK(lt_algo(f32, cfg, &p.algo));
lt_plans.push_back(p);
return (int64_t)lt_plans.size() - 1;
}
void lt_run(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, double beta) {
const LtPlan& p = lt_plans[plan];
const float alpha = 1.f, b = (float)beta;
LT_CHECK(cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b,
&b, out.data_ptr(), p.c, out.data_ptr(), p.c, &p.algo, ws.data_ptr(), ws.numel(),
at::cuda::getCurrentCUDAStream()));
}
"""


def _targs(v):
 return ", ".join(("true" if a else "false") if isinstance(a, bool) else str(a) for a in v)


def _build_small(pdl=0):
 wrappers = []
 built = [cid for cid, v in enumerate(SMALL_VARIANTS) if v in SMALL_BUILT[pdl]]
 for cid in built:
  v = SMALL_VARIANTS[cid]
  targs = _targs(v[1:])
  wrappers.append(f"void launch_{cid}{SMALL_SIG} {{ launch_{v[0]}<{targs}>(x, w, w2, out, ws, c, m, n, k, split, pdl, ldo, s); }}")
  wrappers.append(f"int occ_{cid}(int n, int k, int split) {{ return occupancy_{v[0]}<{targs}>(n, k, split); }}")
 ids = range(len(SMALL_VARIANTS))
 binding = (SMALL_BINDING.replace("DECLS", "\n".join(f"void launch_{cid}{SMALL_SIG}; int occ_{cid}(int, int, int);" for cid in built))
 .replace("ENTRIES", ", ".join(f"launch_{cid}" if cid in built else "nullptr" for cid in ids))
 .replace("OCCS", ", ".join(f"occ_{cid}" if cid in built else "nullptr" for cid in ids)))
 return _unit(
 name=f"okc_decode_layer_{VERSION}_small{pdl}",
 cpp_sources=[binding],
 cuda_sources=[PDL_CUDA + SMALL_CUDA + "\n" + "\n".join(wrappers)],
 functions=["small_gemm"],
 extra_cflags=["-O3", "-std=c++20"],
 extra_cuda_cflags=[f"-DOKC_PDL={pdl}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 ).small_gemm


QKV_STATIC_CUDA = (r"""
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int FM, int FK>
__global__ void __launch_bounds__((NW + (Rec::EXC ? 1 : 0)) * 32, OCC)
qkv_static_kernel(const bf16* __restrict__ x, const uint4* __restrict__ w, const int2* __restrict__ esc,
const int* __restrict__ eoff, bf16* __restrict__ out, float* __restrict__ acc, int* __restrict__ ticket,
int input_m, int N, int input_k, int input_s, uint32_t base4, bool pdl) {
constexpr int M=FM, K=FK, S=1;
static_assert(NW % RB == 0, "row blocks must split the warps evenly");
constexpr int NKQ = NW / RB, SLOTS = RB * NB * 32, THREADS = (NW + (Rec::EXC ? 1 : 0)) * 32;
constexpr int PER = (SLOTS + THREADS - 1) / THREADS, TW = 16 * RB;
__shared__ __align__(16) float4 part[NKQ * SLOTS];
__shared__ float ecorr[Rec::EXC ? RB : 1][16][NB * 8 + 1];
__shared__ int2 eslot[Rec::EXC ? 256 : 1];
__shared__ int last;
const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
const int rg = blockIdx.x, sidx = blockIdx.y;
const int KG = K / 64, KGC = KG / S, KGW = KGC / NKQ;
bool exc_warp = false;
if constexpr (Rec::EXC) exc_warp = warp == NW;
if (exc_warp) {
PDL_WAIT();
PDL_TRIGGER();
asm volatile("" : "+l"(x));
if constexpr (Rec::EXC)
for (int b = 0; b < RB; b++)
apply_exceptions<NB>(x, esc, eoff, rg * RB + b, sidx * KGC * 64, (sidx + 1) * KGC * 64, M, K, ecorr[b], eslot);
} else {
const int rbl = warp % RB, kq = warp / RB;
const int g0 = sidx * KGC + kq * KGW;
const uint4* wp = w + ((size_t)(rg * RB + rbl) * KG + g0) * (Rec::CHUNKS * 32) + lane;
if (OKC_PDL && pdl) {
for (int s = 0; s < STAGES && s < KGW; s++)
for (int ch = 0; ch < Rec::CHUNKS; ch++)
asm volatile("prefetch.global.L2 [%0];" :: "l"(wp + ((size_t)s * Rec::CHUNKS + ch) * 32));
}
PDL_WAIT();
PDL_TRIGGER();
asm volatile("" : "+l"(x));
""" + _ZBODY_BODY_2 + r"""if constexpr (SCHED == 1) {
""" + _ZBODY_BODY + r"""#pragma unroll
for (int p = 0; p < PER; p++) {
const int sl = tid + p * THREADS;
const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
if (sl >= SLOTS) continue;
bf16* o = out + (size_t)tok * N + n0 + row;
if (tok < M) { o[0] = __float2bfloat16_rn(v[p].x); o[8] = __float2bfloat16_rn(v[p].z); }
if (tok + 1 < M) { o[N] = __float2bfloat16_rn(v[p].y); o[N + 8] = __float2bfloat16_rn(v[p].w); }
}
return;
}
#pragma unroll
for (int p = 0; p < PER; p++) {
const int sl = tid + p * THREADS;
const int tok = (sl / 32) % NB * 8 + 2 * (sl & 3), row = sl / (NB * 32) * 16 + ((sl & 31) >> 2);
if (sl >= SLOTS) continue;
float* a = acc + (size_t)tok * N + n0 + row;
if (tok < M) { atomicAdd(a, v[p].x); atomicAdd(a + 8, v[p].z); }
if (tok + 1 < M) { atomicAdd(a + N, v[p].y); atomicAdd(a + N + 8, v[p].w); }
}
__threadfence();
__syncthreads();
if (tid == 0) last = atomicAdd(ticket + rg, 1) == S - 1;
__syncthreads();
if (!last) return;
__threadfence();
for (int i = tid; i < M * TW / 2; i += THREADS) {
const int tok = i / (TW / 2), pr = i % (TW / 2);
float2* a = reinterpret_cast<float2*>(acc + (size_t)tok * N + n0) + pr;
const float2 sum = __ldcg(a);
reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + n0)[pr] = __floats2bfloat162_rn(sum.x, sum.y);
__stcg(a, make_float2(0.f, 0.f));
}
if (tid == 0) ticket[rg] = 0;
}
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int FM, int FK>
void qkv_static_launch(const void* x, const void* w, const void* esc, const int* eoff, void* out, float* acc, int* ticket,
int M, int N, int K, int S, uint32_t base4, bool pdl, cudaStream_t st) {
if (M != FM || K != FK || S != 1) throw std::runtime_error("qkv static shape");
if (M > NB * 8) throw std::runtime_error("qkv_static_kernel: m exceeds this variant's token blocks");
if (N % (16 * RB) || K % 64 || (K / 64) % (S * (NW / RB) * STAGES))
throw std::runtime_error("qkv_static_kernel: shape does not divide into this variant's blocks");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / (16 * RB), S, 1);
cfg.blockDim = dim3((NW + (Rec::EXC ? 1 : 0)) * 32, 1, 1);
cfg.stream = st;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
const cudaError_t err = cudaLaunchKernelEx(&cfg, qkv_static_kernel<Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, FM, FK>,
(const bf16*)x, (const uint4*)w, (const int2*)esc, eoff, (bf16*)out, acc, ticket, M, N, K, S, base4, pdl);
if (err != cudaSuccess) throw std::runtime_error(std::string("qkv_static_kernel launch failed: ") + cudaGetErrorString(err));
}
""")

STATIC_VARIANTS = [
('z', 16, 4, 1, 2, 1, False, 0, 8, 8192),
]
STATIC_TABLE = {
('qkv_gate', 8): ('z', 16, 4, 1, 2, 1, False, 0, 8, 8192),
}


def _build_zfmt(pdl=0):
 cases, inst = [], []
 for vid, (rec, nw, st, nb, occ, rb, xr, sched) in enumerate(ZFMT_VARIANTS):
  if ZFMT_VARIANTS[vid] not in ZFMT_BUILT[pdl]:
   continue
  targs = f"{ZFMT_RECORDS[rec]}, {nw}, {st}, {nb}, {occ}, {rb}, {str(xr).lower()}, {sched}"
  cases.append(f"case {vid}: launch<{targs}>(xp, wp, ep, op, outp, ap, tp, M, N, K, S, (uint32_t)base4, pdl, ldo, st); break;")
  inst.append(f"template void launch<{targs}>(const void*, const void*, const void*, const int*, void*, float*, int*,"
  " int, int, int, int, uint32_t, bool, int, cudaStream_t);")
 for i, (rec, *v) in enumerate(KSPLIT_VARIANTS):
  targs = ZFMT_RECORDS[rec] + ", " + ", ".join(map(str, v))
  cases.append(f"case {100 + i}: ksplit_launch<{targs}>(xp, wp, ep, op, outp, M, N, K, (uint32_t)base4, st); break;")
  inst.append(f"template void ksplit_launch<{targs}>(const void*, const void*, const void*, const int*, void*, int, int, int,"
  " uint32_t, cudaStream_t);")
 for i, (rec, *v) in enumerate(KSPLIT2_VARIANTS):
  targs = ZFMT_RECORDS[rec] + ", " + ", ".join(map(str, v))
  cases.append(f"case {200 + i}: ksplit2_launch<{targs}>(xp, wp, ep, op, outp, M, N, K, (uint32_t)base4, st); break;")
  inst.append(f"template void ksplit2_launch<{targs}>(const void*, const void*, const void*, const int*, void*, int, int, int,"
  " uint32_t, cudaStream_t);")
 for i, (rec, nw, st, nb, occ, rb, xr, sched, fm, fk) in enumerate(STATIC_VARIANTS):
  targs = f"{ZFMT_RECORDS[rec]}, {nw}, {st}, {nb}, {occ}, {rb}, {str(xr).lower()}, {sched}, {fm}, {fk}"
  cases.append(f"case {400 + i}: qkv_static_launch<{targs}>(xp, wp, ep, op, outp, ap, tp, M, N, K, S, (uint32_t)base4, pdl, st);"
  " break;")
  inst.append(f"template void qkv_static_launch<{targs}>(const void*, const void*, const void*, const int*, void*, float*, int*,"
  " int, int, int, int, uint32_t, bool, cudaStream_t);")
 decl = ("template <class Rec, int NW, int NB, int CL, int ST, int OCC, int RB>\n"
 "void ksplit2_launch(const void*, const void*, const void*, const int*, void*, int, int, int, uint32_t, cudaStream_t);\n"
 "template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int FM, int FK>\n"
 "void qkv_static_launch(const void*, const void*, const void*, const int*, void*, float*, int*, int, int, int, int,"
 " uint32_t, bool, cudaStream_t);\n")
 return _unit(
 name=f"okc_decode_layer_{VERSION}_zfmt{pdl}",
 cpp_sources=[ZFMT_CPP.replace("void gemm(", decl + "\nvoid gemm(", 1).replace("CASES", "\n    ".join(cases))],
 cuda_sources=[PDL_CUDA + ZFMT_CUDA + QKV_STATIC_CUDA + "\n" + "\n".join(inst)],
 functions=["gemm"],
 extra_cuda_cflags=[f"-DOKC_PDL={pdl}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 ).gemm


def _build_lt():
 return _unit(
 name=f"okc_decode_layer_{VERSION}_lt",
 cpp_sources=[LT_SRC],
 functions=["lt_plan", "lt_run"],
 with_cuda=True,
 extra_ldflags=["-lcublasLt"],
 )


def _largem_name(v):
 bn, kc, kb, two, nwg, zf, epi = v
 return f"run_{bn}_{kc}_{kb}_{int(two)}_{nwg}_{int(zf)}_{int(epi)}"


def _largem_variant(layer, c):
 return (c[0], c[1], c[2], layer == "router", c[4], c[5], c[6])


def _build_largem(variants=None, tag="", pdl=None):
 variants = sorted(variants or {_largem_variant(layer, c) for (layer, _), c in LARGEM_TABLE.items()})
 structs = []
 for bn in sorted({v[0] for v in variants} | {128}):
  n = bn // 2
  structs.append(LARGEM_WGMMA.replace("BN_", str(bn))
  .replace("{REGS}", "{" + ", ".join(f"%{i}" for i in range(n)) + "}")
  .replace("%NA", f"%{n}").replace("%NB", f"%{n + 1}").replace("%NS", f"%{n + 2}")
  .replace("CONS", ", ".join(f'"+f"(d[{i}])' for i in range(n))))
 defs = []
 for v in variants:
  bn, kc, kb, two, nwg, zf, epi = v
  targs = f"{bn}, {largem_stages(bn, kb, two, nwg)}, {kc}, {kb}, {'true' if two else 'false'}, {nwg}, {'true' if zf else 'false'}, {'true' if epi else 'false'}"
  defs.append(f"void {_largem_name(v)}{LARGEM_SIG} {{ launch<{targs}>(x, w, w2, out, n, ks, sync, pdl); }}")
 mod = _unit(
 name=f"okc_decode_layer_{VERSION}_largem{tag}",
 cpp_sources="\n".join(f"void {_largem_name(v)}{LARGEM_SIG};" for v in variants) + "\nvoid largem_swap(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool pdl);",
 cuda_sources=PDL_CUDA + LARGEM_CUDA.replace("WGMMA_STRUCTS", "\n".join(structs)) + "\n".join(defs),
 functions=[_largem_name(v) for v in variants] + ["largem_swap"],
 extra_cuda_cflags=[f"-DOKC_PDL={int(PROJ_PDL if pdl is None else pdl)}", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
 extra_ldflags=["-lcuda"],
 )
 return {v: getattr(mod, _largem_name(v)) for v in variants} | {"swap": mod.largem_swap}


def swap_pack(w):
 j = torch.arange(64, device=w.device)
 r = torch.arange(64, device=w.device)[:, None]
 src = (((j >> 3) ^ (r & 7)) << 3) | (j & 7)
 return w.view(128, 64, 16, 64).permute(0, 2, 1, 3).gather(3, src.expand(128, 16, 64, 64)).contiguous()


def _build_tma():
 return _unit(
 name=f"okc_decode_layer_{VERSION}_tma_norm",
 cpp_sources=[TMA_CPP_SRC],
 cuda_sources=[TMA_CUDA_SRC.replace("WGMMA_FNS", _tma_wgmma(64))],
 functions=["tma_proj", "tma_proj_norm"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )


SM_LAYER = {
('qkv_gate', 16): ((24, 16, 5, 8, 4, 2, 1), (False, 2)),
('o', 32): ((64, 32, 3, 4, 4, 2, 1), (True, 2)),
('unpooler', 32): ((64, 32, 3, 4, 4, 2, 1), (True, 0)),
('qkv_gate', 8): ((24, 8, 5, 8, 4, 2, 1), (False, 0)),
}
SM_SMEM_LIMIT = 227 * 1024


SM_CUDA = r"""
__device__ __forceinline__ uint4 sm_ldm(const uint8_t* p) {
uint4 v;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(rz_smem(p)));
return v;
}
__device__ __forceinline__ int2 sm_e(const int2* p) {
int2 v;
asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(rz_smem(p)));
return v;
}
__device__ __forceinline__ uint4 sm_ldm2(const uint8_t* p) {
uint32_t d0, d1;
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(d0), "=r"(d1) : "r"(rz_smem(p)));
return make_uint4(d0, 0u, d1, 0u);
}
__device__ __forceinline__ uint2 sm_ld2(const uint8_t* p) {
uint2 v;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(rz_smem(p)));
return v;
}
__device__ __forceinline__ void sm_tma(void* dst, const CUtensorMap* map, uint64_t* bar, int c2) {
asm volatile(
"cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %3, %4}], [%2];\n"
:: "r"(rz_smem(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(rz_smem(bar)), "r"(0), "r"(c2) : "memory");
}
__device__ __forceinline__ uint32_t sm_word(const uint4& v, int j) { return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w; }
template <int R, int NT, int ST, int U, int NC, int NE, int MINB>
__global__ void __launch_bounds__((NC + 1 + NE) * 32, MINB) sm_kernel(
const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wrec, const int2* __restrict__ ptab, int lmax,
bf16* __restrict__ out, int M, int N, int K, uint32_t base4, bool pre, int trig) {
constexpr bool N8 = R % 16 != 0;
constexpr int RB = N8 ? 1 : R / 16, NBW = N8 ? R / 8 : 2, NTB = NT == 8 ? 1 : NT / 16, KQ = NC / RB, XB = NT * 128;
constexpr int RECB = N8 ? NBW * 768 : RB * 1536, THREADS = (NC + 1 + NE) * 32;
constexpr int STAGE = (U * (XB + RECB) + 1023) / 1024 * 1024, RP = R + (40 - R % 32) % 32, R4 = R / 4, CP = R + 1;
constexpr bool SW = NT == 8 && R >= 16;
constexpr int NP = N8 ? (NBW + 1) / 2 : 1;
static_assert(NC % RB == 0 && U % KQ == 0, "warps split the row blocks and the stage's units evenly");
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
__shared__ __align__(8) uint64_t full[ST], empty[ST];
const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
const int rt = blockIdx.x, nst = K / 64 / U;
const uint8_t* src = wrec + (size_t)rt * U * RECB;
const size_t sstride = (size_t)(N / R) * U * RECB;
int2* tab = reinterpret_cast<int2*>(smem + ST * STAGE);
float* ecorr = reinterpret_cast<float*>(tab + NE * lmax);
const uint32_t tabb = NE * lmax * 8;
auto issue = [&](int i) {
const int s = i % ST;
if (i >= ST) rz_wait(&empty[s], (i / ST - 1) & 1);
rz_expect_tx(&full[s], U * (RECB + XB) + (i == 0 ? tabb : 0));
uint8_t* st = smem + s * STAGE;
rz_bulk(st + U * XB, src + (size_t)i * sstride, U * RECB, &full[s]);
if (i == 0) rz_bulk(tab, reinterpret_cast<const uint8_t*>(ptab) + (size_t)rt * tabb, tabb, &full[s]);
sm_tma(st, &xmap, &full[s], i * U);
};
const int npre = pre ? (nst < ST ? nst : ST) : 1;
if (warp == NC && lane == 0) {
for (int s = 0; s < ST; s++) { rz_mbar_init(&full[s], 1); rz_mbar_init(&empty[s], NC + NE); }
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
if (pre)
for (int i = 0; i < npre; i++) {
rz_expect_tx(&full[i], U * (RECB + XB) + (i == 0 ? tabb : 0));
rz_bulk(smem + i * STAGE + U * XB, src + (size_t)i * sstride, U * RECB, &full[i]);
if (i == 0) rz_bulk(tab, reinterpret_cast<const uint8_t*>(ptab) + (size_t)rt * tabb, tabb, &full[i]);
}
}
PDL_WAIT();
if (trig == 1) PDL_TRIGGER();
if (warp == NC && lane == 0) {
if (pre)
for (int i = 0; i < npre; i++) sm_tma(smem + i * STAGE, &xmap, &full[i], i * U);
else
issue(0);
}
__syncthreads();
float c[NTB][NBW][4];
const int rb = warp % RB, kq = warp / RB;
if (warp == NC) {
if (lane == 0)
for (int i = npre; i < nst; i++) issue(i);
} else if (warp > NC) {
const int ew = warp - NC - 1;
float* cr = ecorr + ew * NT * CP;
if (lane < NT)
for (int q = 0; q < R; q++) cr[lane * CP + q] = 0.f;
rz_wait(&full[0], 0);
const int2* lp = tab + ew * lmax;
int2 e = sm_e(lp);
for (int i = 0; i < nst; i++) {
const int s = i % ST;
rz_wait(&full[s], (i / ST) & 1);
const uint8_t* st = smem + s * STAGE;
const int kbeg = i * U * 64, kend = kbeg + U * 64;
while (i % NE == ew && (e.x & 0xFFFF) < kend) {
if (lane < NT) {
const int kl = (e.x & 0xFFFF) - kbeg, u = kl >> 6, kc = kl & 63;
const bf16 v = *reinterpret_cast<const bf16*>(st + u * XB + lane * 128 + (((kc >> 3) ^ (lane & 7)) << 4) + (kc & 7) * 2);
cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
}
lp++;
e = sm_e(lp);
}
__syncwarp();
if (lane == 0) rz_arrive(&empty[s]);
}
} else {
#pragma unroll
for (int tb = 0; tb < NTB; tb++)
#pragma unroll
for (int nb = 0; nb < NBW; nb++) c[tb][nb][0] = c[tb][nb][1] = c[tb][nb][2] = c[tb][nb][3] = 0.f;
const int row = lane & 15, half = lane >> 4;
for (int i = 0; i < nst; i++) {
const int s = i % ST;
rz_wait(&full[s], (i / ST) & 1);
const uint8_t* st = smem + s * STAGE;
#pragma unroll
for (int uu = 0; uu < U / KQ; uu++) {
const int u = kq + uu * KQ;
const uint8_t* rec = st + U * XB + u * RECB;
uint4 r[N8 ? NBW : 3];
uint2 q8[N8 ? NBW : 1];
if constexpr (N8) {
#pragma unroll
for (int nb = 0; nb < NBW; nb++) {
r[nb] = rz_lds(rec + nb * 768 + lane * 16);
q8[nb] = sm_ld2(rec + nb * 768 + 512 + lane * 8);
}
} else {
const uint8_t* rp = rec + rb * 1536 + lane * 16;
r[0] = rz_lds(rp); r[1] = rz_lds(rp + 512); r[2] = rz_lds(rp + 1024);
}
const uint8_t* xt = st + u * XB + row * 128;
uint4 a[4][NTB];
#pragma unroll
for (int J = 0; J < 4; J++)
#pragma unroll
for (int tb = 0; tb < NTB; tb++) {
if constexpr (NT == 8) a[J][tb] = sm_ldm2(st + u * XB + (lane & 7) * 128 + (((2 * J + ((lane >> 3) & 1)) ^ (lane & 7)) << 4));
else a[J][tb] = sm_ldm(xt + (((2 * J + half) ^ (row & 7)) << 4) + tb * 2048);
}
if (uu == U / KQ - 1) {
__syncwarp();
if (lane == 0) rz_arrive(&empty[s]);
}
if constexpr (N8) {
#pragma unroll
for (int j = 0; j < 2; j++) {
uint4 d[NBW];
#pragma unroll
for (int nb = 0; nb < NBW; nb++)
d[nb] = j == 0 ? z12_decode8(r[nb].x, r[nb].y, q8[nb].x, base4) : z12_decode8(r[nb].z, r[nb].w, q8[nb].y, base4);
if constexpr (SW) {
#pragma unroll
for (int p = 0; p < NP; p++) {
const uint4 d0 = d[2 * p], d1 = 2 * p + 1 < NBW ? d[2 * p + 1 < NBW ? 2 * p + 1 : 0] : make_uint4(0u, 0u, 0u, 0u);
mma_bf16(c[0][p], make_uint4(d0.x, d1.x, d0.y, d1.y), a[2 * j][0].x, a[2 * j][0].z);
mma_bf16(c[0][p], make_uint4(d0.z, d1.z, d0.w, d1.w), a[2 * j + 1][0].x, a[2 * j + 1][0].z);
}
} else {
#pragma unroll
for (int tb = 0; tb < NTB; tb++)
#pragma unroll
for (int nb = 0; nb < NBW; nb++) mma_bf16(c[tb][nb], a[2 * j][tb], d[nb].x, d[nb].y);
#pragma unroll
for (int tb = 0; tb < NTB; tb++)
#pragma unroll
for (int nb = 0; nb < NBW; nb++) mma_bf16(c[tb][nb], a[2 * j + 1][tb], d[nb].z, d[nb].w);
}
}
} else {
#pragma unroll
for (int J = 0; J < 4; J++) {
const uint4 d = z12_decode8(sm_word(r[0], J), sm_word(r[1], J), sm_word(r[2], J), base4);
if constexpr (SW) {
mma_bf16(c[0][0], make_uint4(d.x, d.z, d.y, d.w), a[J][0].x, a[J][0].z);
} else {
#pragma unroll
for (int tb = 0; tb < NTB; tb++) {
mma_bf16(c[tb][0], a[J][tb], d.x, d.y);
mma_bf16(c[tb][1], a[J][tb], d.z, d.w);
}
}
}
}
}
}
}
__syncthreads();
if (trig == 2) PDL_TRIGGER();
float* red = reinterpret_cast<float*>(smem);
if (SW && warp < NC) {
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int p = 0; p < NP; p++) {
float* r0 = red + (kq * NT + 2 * t) * RP + (N8 ? 16 * p : rb * 16) + g;
r0[0] = c[0][p][0];
r0[RP] = c[0][p][1];
if (!N8 || 2 * p + 1 < NBW) {
r0[8] = c[0][p][2];
r0[RP + 8] = c[0][p][3];
}
}
} else if (warp < NC) {
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int tb = 0; tb < NTB; tb++)
#pragma unroll
for (int nb = 0; nb < NBW; nb++) {
float* r0 = red + (kq * NT + tb * 16 + g) * RP + rb * 16 + nb * 8 + 2 * t;
*reinterpret_cast<float2*>(r0) = make_float2(c[tb][nb][0], c[tb][nb][1]);
if constexpr (NT > 8) *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(c[tb][nb][2], c[tb][nb][3]);
}
}
__syncthreads();
for (int idx = threadIdx.x; idx < R4 * M; idx += THREADS) {
const int tt = idx / R4, row = (idx - tt * R4) * 4;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int q = 0; q < NE; q++) {
const float* e = ecorr + (q * NT + tt) * CP + row;
v.x += e[0]; v.y += e[1]; v.z += e[2]; v.w += e[3];
}
#pragma unroll
for (int q = 0; q < KQ; q++) {
const float4 u = *reinterpret_cast<const float4*>(red + (q * NT + tt) * RP + row);
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
*reinterpret_cast<uint2*>(out + (size_t)tt * N + (size_t)rt * R + row) =
make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}
}
template <int R, int NT, int ST, int U, int NC, int NE, int MINB>
void sm_launch(const void* x, const void* wrec, const void* ptab, int lmax, void* out, int M, int N, int K, uint32_t base4,
bool pdl, int trig, cudaStream_t stream) {
constexpr int STAGE = (U * (NT * 128 + (R % 16 ? R / 8 * 768 : R / 16 * 1536)) + 1023) / 1024 * 1024;
auto kern = sm_kernel<R, NT, ST, U, NC, NE, MINB>;
if (M > NT || N % R || K % (64 * U)) throw std::runtime_error("sm: shape does not divide into this variant's tiles");
const cudaError_t ea = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024 / MINB - 8192);
if (ea != cudaSuccess) throw std::runtime_error(std::string("sm attribute failed: ") + cudaGetErrorString(ea));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / R, 1, 1);
cfg.blockDim = dim3((NC + 1 + NE) * 32, 1, 1);
cfg.dynamicSmemBytes = ST * STAGE + 1024 + NE * (lmax * 8 + NT * (R + 1) * 4);
cfg.stream = stream;
CUtensorMap xmap;
cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
cuuint32_t box[3] = {64, (cuuint32_t)NT, (cuuint32_t)U};
cuuint32_t estr[3] = {1, 1, 1};
const CUresult r = rz_encode_fn()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) throw std::runtime_error("sm tensor map: " + std::to_string((int)r));
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, xmap, (const uint8_t*)wrec, (const int2*)ptab, lmax, (bf16*)out, M, N, K, base4, false, trig);
if (err != cudaSuccess) throw std::runtime_error(std::string("sm launch failed: ") + cudaGetErrorString(err));
}
"""

SM_SIG = "(const void* x, const void* wrec, const void* ptab, int lmax, void* out, int M, int N, int K, uint32_t base4, bool pdl, int trig, cudaStream_t stream)"


def sm_records8(w, base, R, U):
 n, k = w.shape
 bits = w.contiguous().view(torch.int16).int() & 0xFFFF
 low = bits & 0xFF
 nib = ((bits >> 15) << 3) | (((bits >> 8) & 0x7F) - base).clamp(0, 7)
 split = (n // 8, 8, k // 64, 2, 2, 2, 4, 2)  # block, g, unit, j, s, half, t, e: row 8 block + g, k 64 unit + 16 (2 j + s) + 8 half + 2 t + e
 lows = low.reshape(split).permute(0, 2, 1, 6, 3, 4, 5, 7).reshape(n // 8, k // 64, 32, 16)
 q = nib.reshape(split).permute(0, 2, 1, 6, 3, 5, 7, 4)  # block, unit, g, t, j, half, e, s
 a, b = q[..., 0], q[..., 1]
 codes = (((a >> 3) << 7) | ((b & 7) << 4) | ((b >> 3) << 3) | (a & 7)).reshape(n // 8, k // 64, 32, 8)
 rec = torch.cat([lows.flatten(2), codes.flatten(2)], 2).to(torch.uint8)  # [n8 block][unit][768]
 nb = R // 8
 return rec.view(n // R, nb, k // 64 // U, U, 768).permute(2, 0, 3, 1, 4).contiguous()


def sm_pack(w, R, U, NE):
 p = rz_pack(w, R if R % 16 == 0 else 16)
 esc, eoff = p["esc"], p["eoff"]
 block = torch.repeat_interleave(torch.arange(len(eoff) - 1, device=w.device), eoff[1:] - eoff[:-1])
 row = block * 16 + (esc[:, 0] >> 16).long()
 k = (esc[:, 0] & 0xFFFF).long()
 ctas = w.shape[0] // R
 key = (row // R) * NE + (k // 64 // U) % NE
 order = torch.argsort(key * 65536 + k, stable=True)
 counts = torch.bincount(key, minlength=ctas * NE)
 lmax = (int(counts.max()) + 2) // 2 * 2
 start = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
 pos = torch.arange(len(esc), device=w.device) - start[key[order]]
 tab = torch.zeros((ctas * NE, lmax, 2), dtype=torch.int32, device=w.device)
 tab[:, :, 0] = 0xFFFF
 tab[key[order], pos] = torch.stack([(((row % R) << 16) | k)[order].to(torch.int32), esc[:, 1][order]], 1)
 if R % 16:
  rec = sm_records8(w, p["base4"] & 0xFF, R, U)
 else:
  c, ku, rb, b = p["w"].shape  # [CTA][unit][row block][1536]
  rec = p["w"].view(c, ku // U, U, rb, b).permute(1, 0, 2, 3, 4).contiguous()
 return {"w": rec, "ptab": tab.contiguous(), "lmax": lmax, "base4": p["base4"]}


def _build_sm():
 variants = sorted({v for v, _ in SM_LAYER.values()})
 names = ["sm_" + "_".join(str(a) for a in v) for v in variants]
 defs = [f"void {nm}{SM_SIG} {{ sm_launch<{', '.join(str(a) for a in v)}>(x, wrec, ptab, lmax, out, M, N, K, base4, pdl, trig, stream); }}"
 for nm, v in zip(names, variants)]
 binding = "\n".join(f"void {nm}{SM_SIG};" for nm in names) + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void sm_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor ptab, int64_t lmax, torch::Tensor out, int64_t cid, int64_t base4,
bool pdl, int64_t trig) {
static void (*const fns[])""" + SM_SIG + " = {" + ", ".join(names) + r"""};
fns[cid](x.data_ptr(), w.data_ptr(), ptab.data_ptr(), (int)lmax, out.data_ptr(), x.size(0), out.size(1), x.size(1),
(uint32_t)base4, pdl, (int)trig, at::cuda::getCurrentCUDAStream());
}
"""
 mod = _unit(
 name=f"okc_decode_layer_{VERSION}_sm",
 cpp_sources=["#include <cstdint>\n#include <cuda_runtime.h>\n" + binding],
 cuda_sources=[PDL_CUDA + ZFMT_CUDA + rz_source() + SM_CUDA + "\n" + "\n".join(defs)],
 functions=["sm_gemm"],
 extra_cuda_cflags=["-DOKC_PDL=1", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 extra_ldflags=["-lcuda"],
 )
 return mod.sm_gemm, variants


RQ_LAYER = {
('qkv_gate', 32): ((6, True, False, 32, True), 7),
('pooler', 128): ((6, True, True, 128, True, 6, True), 4),
('qkv_gate', 128): ((6, True, False, 128, True), 7),
('unpooler', 128): ((6, True, False, 128, True, 6, True), 2),
}
RQ_TRIG = 1
RQ_TRIG_ROW = {('qkv_gate', 32): 2}


RQ_CUDA = r"""
static CUtensorMap rz_xmap(const void* x, int M, int K, int NT) {
CUtensorMap map;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)NT};
cuuint32_t estr[2] = {1, 1};
const CUresult r = rz_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box,
estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
return map;
}
constexpr int RQ_TMAX = 4;
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
uint32_t d;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
return d;
}
__device__ __forceinline__ void rq_rmma(float (&d)[8], uint64_t da, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %16, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %10, %11, p, 1, 1, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %12, %13, p, 1, 1, 0, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %14, %15, p, 1, 1, 0, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
: "l"(da), "l"(db), "l"(da + 2), "l"(db + 2), "l"(da + 4), "l"(db + 4), "l"(da + 6), "l"(db + 6), "r"(1)
: "memory");
}
template <int ST, bool SLAB, bool RT, int NT, bool TP, int ZL, bool DF1>
__global__ void __launch_bounds__(352, 1) rq_kernel(
const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap, const uint8_t* __restrict__ wrec,
const int2* __restrict__ ent, bf16* __restrict__ out,
unsigned long long* __restrict__ ticket, int M, int N, int K, uint32_t base4, bool pdl, int trig,
const uint8_t* __restrict__ rpack, float* __restrict__ part) {
constexpr int XB = NT * 128, RECB = 8 * 1536, RB = RT ? 2048 : 0, STAGE = XB + RECB + RB, RING = ST * STAGE;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
uint8_t* zscr = smem + RING + (SLAB ? 2 * NT * 128 : 0);
uint64_t* zgo = reinterpret_cast<uint64_t*>(zscr + 16);
auto xslot = [&](int s) { return smem + s * STAGE; };
auto wslot = [&](int s) { return smem + s * STAGE + XB; };
auto rslot = [&](int s) { return smem + s * STAGE + XB + RECB; };
__shared__ __align__(8) uint64_t full[ST], sfree[ST], tdone;
__shared__ unsigned long long target;
const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
const int rt = blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
const int KG = K / 64, kg0 = 2 * (ks * (KG / 2) / KS), nst = 2 * ((ks + 1) * (KG / 2) / KS) - kg0;
const int nb = gridDim.x * gridDim.y, cta = rt * KS + ks;
const uint8_t* src = wrec + ((size_t)ks * gridDim.x + rt) * RECB;
const size_t sstride = (size_t)nb * RECB;
auto wissue = [&](int i) {
const int s = i % ST;
if (i >= ST) rz_wait(&sfree[s], (i / ST - 1) & 1);
rz_expect_tx(&full[s], RECB + RB);
rz_bulk(wslot(s), src + (size_t)i * sstride, RECB, &full[s]);
if constexpr (RT) rz_bulk(rslot(s), rpack + ((size_t)rt * KG + kg0 + i) * RB, RB, &full[s]);
if constexpr (ZL != 0) if (i == (nst > ZL ? nst - ZL : 0)) { rz_expect_tx(zgo, 16); rz_bulk(zscr, src + (size_t)i * sstride, 16, zgo); }
};
auto xissue = [&](int i) {
const int s = i % ST;
if (i >= ST) rz_wait(&sfree[s], (i / ST - 1) & 1);
rz_expect_tx(&full[s], XB);
rz_tma(xslot(s), &xmap, &full[s], (kg0 + i) * 64, 0);
};
uint4 e0 = make_uint4(~0u, 0u, ~0u, 0u), e1 = e0;
if (warp < 8) {
const uint4* ep = reinterpret_cast<const uint4*>(ent + ((size_t)cta * 8 + warp) * 32 * RQ_TMAX + lane * RQ_TMAX);
e0 = __ldg(ep); e1 = __ldg(ep + 1);
}
const int npre = min(ST, nst);
if (warp == 8 && lane == 0) {
for (int s = 0; s < ST; s++) { rz_mbar_init(&full[s], 2); rz_mbar_init(&sfree[s], 8); }
rz_mbar_init(&tdone, 1);
if constexpr (ZL != 0) rz_mbar_init(zgo, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
asm volatile("prefetch.tensormap [%0];\n" :: "l"(reinterpret_cast<uint64_t>(&omap)) : "memory");
if (pdl) for (int i = 0; i < npre; i++) wissue(i);
else for (int i = 0; i < npre; i++) { wissue(i); xissue(i); }
}
__syncthreads();
if (trig == 1) PDL_TRIGGER();
if (pdl) {
PDL_WAIT();
if (warp == 8 && lane == 0) for (int i = 0; i < npre; i++) xissue(i);
__syncthreads();
}
if (warp >= 8) {
if (warp == 10) {
if constexpr (ZL != 0) rz_wait(zgo, 0);
const int units = M * N / 8, u1 = (int)((long long)(cta + 1) * units / nb);
for (int u = (int)((long long)cta * units / nb) + lane; u < u1; u += 32)
reinterpret_cast<uint4*>(out)[u] = make_uint4(0, 0, 0, 0);
__syncwarp();
if (lane == 0) {
__threadfence();
const unsigned long long t = atomicAdd(ticket, 1ull);
target = t - t % nb + nb;
if constexpr (TP) {
unsigned long long seen;
do {
asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(seen) : "l"(ticket) : "memory");
} while (seen < target);
asm volatile("fence.proxy.async.global;\n" ::: "memory");
}
rz_arrive(&tdone);
}
} else if (lane == 0 && warp < 10) {
if (warp == 8) for (int i = ST; i < nst; i++) wissue(i);
else for (int i = ST; i < nst; i++) xissue(i);
}
return;
}
const int rb = warp;
float acc[NT / 2], racc[8] = {};
#pragma unroll
for (int j = 0; j < NT / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
uint32_t ek[RQ_TMAX], ev[RQ_TMAX];
ek[0] = e0.x; ev[0] = e0.y; ek[1] = e0.z; ev[1] = e0.w;
ek[2] = e1.x; ev[2] = e1.y; ek[3] = e1.z; ev[3] = e1.w;
auto load_dec = [&](int i, uint4 (&a)[4]) {
const int s = i % ST;
rz_wait(&full[s], (i / ST) & 1);
const uint8_t* rp = wslot(s) + rb * 1536 + lane * 16;
uint4 r[3];
r[0] = rz_lds(rp); r[1] = rz_lds(rp + 512); r[2] = rz_lds(rp + 1024);
uint32_t hi[8];
#pragma unroll
for (int J = 0; J < 4; J++) {
const uint32_t q = J == 0 ? r[2].x : J == 1 ? r[2].y : J == 2 ? r[2].z : r[2].w;
if constexpr (DF1) {
const uint32_t q1 = __funnelshift_r(q, q, 4);
hi[2 * J] = (q & 0x87878787u) + base4;
hi[2 * J + 1] = (q1 & 0x87878787u) + base4;
} else {
hi[2 * J] = (q & 0x87878787u) + base4;
hi[2 * J + 1] = ((q >> 4) & 0x07070707u) + ((q & 0x08080808u) << 4) + base4;
}
}
const bool h0 = (ek[0] >> 8) == (unsigned)i;
if (__any_sync(0xffffffffu, h0)) {
const bool h1 = h0 && (ek[1] >> 8) == (unsigned)i;
const uint32_t v0 = h0 ? ev[0] : 0u, v1 = h1 ? ev[1] : 0u;
const uint32_t c0 = ek[0] & 7u, c1 = ek[1] & 7u;
#pragma unroll
for (int q = 0; q < 8; q++) hi[q] ^= (c0 == (unsigned)q ? v0 : 0u) ^ (c1 == (unsigned)q ? v1 : 0u);
const int n = (int)h0 + (int)h1;
#pragma unroll
for (int q = 0; q < RQ_TMAX; q++) {
const uint32_t k1 = q + 1 < RQ_TMAX ? ek[q + 1] : 0xFFFFFFFFu, k2 = q + 2 < RQ_TMAX ? ek[q + 2] : 0xFFFFFFFFu;
const uint32_t x1 = q + 1 < RQ_TMAX ? ev[q + 1] : 0u, x2 = q + 2 < RQ_TMAX ? ev[q + 2] : 0u;
ek[q] = n == 0 ? ek[q] : n == 1 ? k1 : k2;
ev[q] = n == 0 ? ev[q] : n == 1 ? x1 : x2;
}
}
#pragma unroll
for (int J = 0; J < 4; J++) {
const uint32_t lo0 = J == 0 ? r[0].x : J == 1 ? r[0].y : J == 2 ? r[0].z : r[0].w;
const uint32_t lo1 = J == 0 ? r[1].x : J == 1 ? r[1].y : J == 2 ? r[1].z : r[1].w;
a[J] = make_uint4(__byte_perm(lo0, hi[2 * J], 0x5140), __byte_perm(lo1, hi[2 * J + 1], 0x5140),
__byte_perm(lo0, hi[2 * J], 0x7362), __byte_perm(lo1, hi[2 * J + 1], 0x7362));
}
};
uint4 A[2][4];
auto stage = [&](int i, auto ph, auto last) {
constexpr int P = decltype(ph)::value;
load_dec(i, A[P]);
rz_fence();
RzMma<NT>::run(acc, A[P], rz_desc(xslot(i % ST)));
if constexpr (RT) rq_rmma(racc, rz_desc(xslot(i % ST) + (rb / 4) * 8192), rz_desc(rslot(i % ST)));
rz_commit();
if constexpr (decltype(last)::value) rz_wgwait<0>(); else rz_wgwait<1>();
if (i >= 1 && lane == 0) rz_arrive(&sfree[(i - 1) % ST]);
};
const std::false_type more;
const std::true_type fin;
const std::integral_constant<int, 0> P0;
const std::integral_constant<int, 1> P1;
for (int i = 0; i < nst - 2; i += 2) { stage(i, P0, more); stage(i + 1, P1, more); }
stage(nst - 2, P0, more);
stage(nst - 1, P1, fin);
#pragma unroll
for (int j = 0; j < NT / 2; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
if (trig == 2) PDL_TRIGGER();
if constexpr (RT) {
const int tk = 64 * (rb / 4) + 16 * (rb % 4) + lane / 4;
float* pp = part + ((size_t)ks * M + tk) * 256 + 8 * rt + 2 * (lane % 4);
if (tk < M) *reinterpret_cast<float2*>(pp) = make_float2(racc[0] + racc[4], racc[1] + racc[5]);
if (tk + 8 < M) *reinterpret_cast<float2*>(pp + 8 * 256) = make_float2(racc[2] + racc[6], racc[3] + racc[7]);
}
if constexpr (!SLAB) asm volatile("bar.sync 1, 256;\n" ::: "memory");
const int wg = rb / 4, wq = rb % 4;
uint8_t* slab = smem + (SLAB ? RING : 0) + wg * (NT * 128);
const int mi = lane / 8, t = lane % 8;
#pragma unroll
for (int j = 0; j < NT / 8; j += 2) {
const int tok = 8 * (j + mi / 2) + t;
const uint32_t addr = rz_smem(slab + tok * 128 + (((2 * wq + (mi & 1)) ^ t) << 4));
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
:: "r"(addr), "r"(rq_pk(acc[4 * j], acc[4 * j + 1])), "r"(rq_pk(acc[4 * j + 2], acc[4 * j + 3])),
"r"(rq_pk(acc[4 * j + 4], acc[4 * j + 5])), "r"(rq_pk(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
asm volatile("bar.sync %0, 128;\n" :: "r"(2 + wg) : "memory");
if ((threadIdx.x & 127) == 0) {
rz_wait(&tdone, 0);
if constexpr (!TP) {
const unsigned long long want = target;
unsigned long long seen;
do {
asm volatile("ld.acquire.gpu.global.u64 %0, [%1];\n" : "=l"(seen) : "l"(ticket) : "memory");
} while (seen < want);
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
:: "l"(reinterpret_cast<uint64_t>(&omap)), "r"(rt * 128 + 64 * wg), "r"(0), "r"(rz_smem((void*)slab)) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
}
static CUtensorMap rq_omap(void* out, int M, int N, int nt) {
CUtensorMap map;
cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)M};
cuuint64_t strides[1] = {(cuuint64_t)N * 2};
cuuint32_t box[2] = {64, (cuuint32_t)nt};
cuuint32_t estr[2] = {1, 1};
const CUresult r = rz_encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out, dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
return map;
}
template <int ST, bool SLAB, bool RT, int NT, bool TP, int ZL, bool DF1>
void rq_launch(const void* x, const void* wrec, const int2* ent, void* out, void* ticket,
const void* rpack, void* part,
int M, int N, int K, int KS, uint32_t base4, bool pdl, int trig, cudaStream_t stream) {
constexpr int SMEM = ST * (NT * 128 + 8 * 1536 + (RT ? 2048 : 0)) + 1024 + (SLAB ? 2 * NT * 128 : 0) + (ZL ? 32 : 0);
if (M > NT || N % 128 || K % 128 || (M * N) % 8 || K / 64 / KS < 4)
throw std::runtime_error("rq: shape does not divide into this variant's tiles");
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(rq_kernel<ST, SLAB, RT, NT, TP, ZL, DF1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / 128, KS, 1);
cfg.blockDim = dim3(352, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, pdl);
const CUtensorMap xmap = rz_xmap(x, M, K, NT), omap = rq_omap(out, M, N, NT);
const cudaError_t err = cudaLaunchKernelEx(&cfg, rq_kernel<ST, SLAB, RT, NT, TP, ZL, DF1>, xmap, omap, (const uint8_t*)wrec, ent,
(bf16*)out, (unsigned long long*)ticket, M, N, K, base4, pdl, trig, (const uint8_t*)rpack, (float*)part);
if (err != cudaSuccess) throw std::runtime_error(std::string("rq launch failed: ") + cudaGetErrorString(err));
}
"""

RQ_SIG = "(const void* x, const void* wrec, const int2* ent, void* out, void* ticket, const void* rpack, void* part, int M, int N, int K, int KS, uint32_t base4, bool pdl, int trig, cudaStream_t stream)"


def rq_pack(w, ks_n, df=False):
 n, k = w.shape
 p = rz_pack(w, 128)
 dev = w.device
 KG = k // 64
 nrt = n // 128
 bounds = torch.tensor([2 * (s_ * (KG // 2) // ks_n) for s_ in range(ks_n + 1)], device=dev)
 nst = [int(bounds[s_ + 1] - bounds[s_]) for s_ in range(ks_n)]
 rec = p["w"].view(nrt, KG, 8 * 1536)
 if df:
  rr = rec.view(nrt, KG, 8, 1536)
  q = rr[..., 1024:].reshape(nrt, KG, 8, 128, 4).to(torch.int32)
  q = (q & 0xF7) | (torch.roll(q, 1, -1) & 0x08)
  rec = torch.cat([rr[..., :1024], q.reshape(nrt, KG, 8, 512).to(torch.uint8)], -1).view(nrt, KG, 8 * 1536)
 smr = torch.zeros((max(nst), ks_n, nrt, 8 * 1536), dtype=rec.dtype, device=dev)
 for s_ in range(ks_n):
  smr[:nst[s_], s_] = rec[:, int(bounds[s_]):int(bounds[s_ + 1])].permute(1, 0, 2)
 bits = w.contiguous().view(torch.int16).int() & 0xFFFF
 base = p["base4"] & 0xFF
 code = (((bits >> 8) & 0x7F) - base).clamp(0, 7)
 dbits = ((bits >> 15) << 15) | ((base + code) << 8) | (bits & 0xFF)
 r, kk = (dbits != bits).nonzero().unbind(1)
 assert bool((((bits ^ dbits)[r, kk]) & 0xFF == 0).all()), "clamping must leave the low byte"
 kl = kk % 64
 J, half, t, e = kl // 16, (kl % 16) // 8, (kl % 8) // 2, kl % 2
 xv = (((bits ^ dbits)[r, kk] >> 8).long() << (8 * (2 * half + e)))
 xv = ((xv + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)
 split = torch.searchsorted(bounds, kk // 64, right=True) - 1
 stage = kk // 64 - bounds[split]
 rl = r % 128
 g, h = (rl % 16) % 8, (rl % 16) // 8
 cta = (r // 128) * ks_n + split
 tid = (cta * 8 + rl // 16) * 32 + 4 * g + t
 key = (stage << 8) | (2 * J + h)
 order = torch.argsort(tid * 65536 + key, stable=True)
 nthr = n // 128 * ks_n * 256
 count = torch.bincount(tid, minlength=nthr)
 off = torch.cat([count.new_zeros(1), torch.cumsum(count, 0)])
 slot = torch.arange(len(r), device=dev) - off[tid[order]]
 ent = torch.full((nthr * RQ_TMAX, 2), -1, dtype=torch.int64, device=dev)
 ent[:, 1] = 0
 keep = slot < RQ_TMAX
 ent[(tid[order] * RQ_TMAX + slot)[keep]] = torch.stack([key[order][keep], xv[order][keep].long()], 1)
 same = torch.bincount(tid * 64 + stage, minlength=1)
 return {"w": smr.contiguous(), "ent": ent.to(torch.int32).contiguous(), "base4": p["base4"], "nesc": len(r),
 "tmax": int(count.max()), "smax": int(same.max()), "exc_r": r, "exc_k": kk}


RQ_TMAX = 4


def _build_rq():
 variants = sorted({v for v, _ in RQ_LAYER.values()})
 names = ["rq_" + "_".join(str(int(a)) for a in v) for v in variants]
 defs = [f"void {nm}{RQ_SIG} {{ rq_launch<{v[0]}, {'true' if v[1] else 'false'}, {'true' if len(v) > 2 and v[2] else 'false'}, {v[3] if len(v) > 3 else 128}, {'true' if len(v) > 4 and v[4] else 'false'}, {v[5] if len(v) > 5 else 0}, {'true' if len(v) > 6 and v[6] else 'false'}>(x, wrec, ent, out, ticket, rpack, part, M, N, K, KS, base4, pdl, trig, stream); }}"
 for nm, v in zip(names, variants)]
 binding = "\n".join(f"void {nm}{RQ_SIG};" for nm in names) + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void rq_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor ent, torch::Tensor out, torch::Tensor ticket, torch::Tensor rpack,
torch::Tensor part, int64_t cid,
int64_t KS, int64_t base4, bool pdl, int64_t trig) {
static void (*const fns[])""" + RQ_SIG + " = {" + ", ".join(names) + r"""};
fns[cid](x.data_ptr(), w.data_ptr(), (const int2*)ent.data_ptr(), out.data_ptr(), ticket.data_ptr(), rpack.data_ptr(), part.data_ptr(), x.size(0), out.size(1),
x.size(1), KS, (uint32_t)base4, pdl, (int)trig, at::cuda::getCurrentCUDAStream());
}
"""
 mod = _unit(
 name=f"okc_decode_layer_{VERSION}_rq",
 cpp_sources=["#include <cstdint>\n#include <cuda_runtime.h>\n" + binding],
 cuda_sources=[PDL_CUDA + ZFMT_CUDA + rz_source(sorted({v[3] if len(v) > 3 else 128 for v in variants})) + RQ_CUDA + "\n" + "\n".join(defs)],
 functions=["rq_gemm"],
 extra_cuda_cflags=["-DOKC_PDL=1", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 extra_ldflags=["-lcuda"],
 )
 return mod.rq_gemm, variants

LM_T144 = {("qkv_gate", 256): ((5, 4), 4)}
T144_CUDA = r"""
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace t144 {
typedef __nv_bfloat16 bf16;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mb_init(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE_%=;\nbra WAIT_%=;\nDONE_%=:\n}\n" :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
:: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void reduce2(const CUtensorMap* m, int c0, int c1, uint32_t src) {
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(m), "r"(c0), "r"(c1), "r"(src) : "memory");
}
__device__ __forceinline__ uint64_t desc(uint32_t a) {
return ((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ uint32_t pk(float lo, float hi) {
uint32_t d;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
return d;
}
__device__ __forceinline__ void mma144(float* d, uint64_t da, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
"wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {REGS}, %72, %73, p, 1, 1, 0, 0;\n}\n"
: CONS : "l"(da), "l"(db), "r"(1));
}
constexpr int TT = 128, BN = 144, XB = TT * 128, WB = BN * 128, STAGE = XB + WB, NA = BN / 2, SLAB = 64 * BN * 2;
template <int ST, int ZL>
__global__ void __launch_bounds__(384, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap,
const __grid_constant__ CUtensorMap omap16, const bf16* __restrict__ wp, bf16* __restrict__ out,
unsigned long long* __restrict__ ticket, int M, int N, int K) {
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
__shared__ __align__(8) uint64_t full[ST], sfree[ST], tdone, zgo;
__shared__ __align__(16) uint8_t zscr[16];
__shared__ unsigned long long target;
const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
const int nrt = N / BN, nb = gridDim.x, cta = blockIdx.x;
const int tt = cta & 1, rt = (cta >> 1) % nrt, ks = (cta >> 1) / nrt, KS = nb / (2 * nrt);
const int KG = K / 64, kg0 = ks * KG / KS, nst = (ks + 1) * KG / KS - kg0;
const uint32_t sb = su32(smem);
const bf16* wsrc = wp + (size_t)(cta >> 1) * (WB / 2);
const size_t wstride = (size_t)(nb >> 1) * (WB / 2);
auto wissue = [&](int i) {
const int s = i % ST;
const uint32_t fb = su32(&full[s]);
if (i >= ST) mb_wait(su32(&sfree[s]), (i / ST - 1) & 1);
mb_expect(fb, WB);
bulk_g2s(sb + s * STAGE + XB, wsrc + (size_t)i * wstride, WB, fb);
if (i == (nst > ZL ? nst - ZL : 0)) { mb_expect(su32(&zgo), 16); bulk_g2s(su32(zscr), wsrc + (size_t)i * wstride, 16, su32(&zgo)); }
};
auto xissue = [&](int i) {
const int s = i % ST;
const uint32_t fb = su32(&full[s]);
if (i >= ST) mb_wait(su32(&sfree[s]), (i / ST - 1) & 1);
mb_expect(fb, XB);
tma2(sb + s * STAGE, &xmap, fb, (kg0 + i) * 64, tt * TT);
};
if (threadIdx.x == 0) {
for (int s = 0; s < ST; s++) { mb_init(su32(&full[s]), 2); mb_init(su32(&sfree[s]), 2); }
mb_init(su32(&tdone), 1);
mb_init(su32(&zgo), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&omap)) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&omap16)) : "memory");
#pragma unroll
for (int i = 0; i < ST; i++) { wissue(i); xissue(i); }
}
__syncthreads();
if (warp < 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
if (warp == 0 && lane == 0) {
for (int i = ST; i < nst; i++) wissue(i);
} else if (warp == 1 && lane == 0) {
for (int i = ST; i < nst; i++) xissue(i);
} else if (warp == 2) {
mb_wait(su32(&zgo), 0);
const int units = M * N / 8, u1 = (int)((long long)(cta + 1) * units / nb);
for (int u = (int)((long long)cta * units / nb) + lane; u < u1; u += 32)
reinterpret_cast<uint4*>(out)[u] = make_uint4(0, 0, 0, 0);
__syncwarp();
if (lane == 0) {
__threadfence();
const unsigned long long t = atomicAdd(ticket, 1ull);
target = t - t % nb + nb;
unsigned long long seen;
do {
asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(seen) : "l"(ticket) : "memory");
} while (seen < target);
asm volatile("fence.proxy.async.global;" ::: "memory");
mb_arrive(su32(&tdone));
}
}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
const int wg = warp / 4 - 1, wq = warp % 4;
float acc[NA];
#pragma unroll
for (int j = 0; j < NA; j++) asm volatile("mov.b32 %0, 0;" : "=f"(acc[j]));
for (int i = 0; i < nst; i++) {
const int s = i % ST;
mb_wait(su32(&full[s]), (i / ST) & 1);
const uint32_t stg = sb + s * STAGE;
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for (int kk = 0; kk < 4; kk++) mma144(acc, desc(stg + wg * 8192 + kk * 32), desc(stg + XB + kk * 32));
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if (i > 0 && (i - 1) + ST < nst && (threadIdx.x & 127) == 0) mb_arrive(su32(&sfree[(i - 1) % ST]));
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
for (int j = 0; j < NA; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
asm volatile("bar.sync 1, 256;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const uint32_t slab = sb + wg * SLAB;
const int mi = lane / 8, t = lane % 8;
#pragma unroll
for (int j = 0; j < BN / 8; j += 2) {
const int tok = wq * 16 + (mi & 1) * 8 + t, jj = j + mi / 2;
const uint32_t addr = jj < 16 ? slab + (jj / 8) * 8192 + tok * 128 + (((jj % 8) ^ (tok & 7)) << 4)
: slab + 16384 + tok * 32 + (jj - 16) * 16;
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(addr), "r"(pk(acc[4 * j], acc[4 * j + 1])), "r"(pk(acc[4 * j + 2], acc[4 * j + 3])),
"r"(pk(acc[4 * j + 4], acc[4 * j + 5])), "r"(pk(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
if ((threadIdx.x & 127) == 0) {
mb_wait(su32(&tdone), 0);
const int tok0 = tt * TT + wg * 64;
reduce2(&omap, rt * 128, tok0, slab);
reduce2(&omap, rt * 128 + 64, tok0, slab + 8192);
reduce2(&omap16, nrt * 128 + rt * 16, tok0, slab + 16384);
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
}
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
}
return fn;
}
static CUtensorMap map2(const void* p, uint64_t inner, uint64_t outer, uint32_t b0, uint32_t b1, bool swz, bool promote) {
CUtensorMap m;
cuuint64_t dims[2] = {inner, outer};
cuuint64_t strides[1] = {inner * 2};
cuuint32_t box[2] = {b0, b1};
cuuint32_t estr[2] = {1, 1};
const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed: " + std::to_string((int)r));
return m;
}
template <int ST, int ZL>
void launch(const void* x, const void* wp, void* out, void* ticket, int M, int N, int K, int KS, cudaStream_t stream) {
if (M != 2 * TT || N % BN || K % (64 * KS) || K / 64 / KS < ST) throw std::runtime_error("t144: shape");
constexpr int SMEM = ST * STAGE + 1024;
static_assert(2 * SLAB <= ST * STAGE, "t144: the slabs reuse the ring");
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern<ST, ZL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
int occ = 0, dev = 0, sms = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern<ST, ZL>, 384, SMEM);
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
if (occ * sms < 2 * (N / BN) * KS) throw std::runtime_error("t144: the grid is not one wave");
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(2 * (N / BN) * KS, 1, 1);
cfg.blockDim = dim3(384, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
const CUtensorMap xmap = map2(x, K, M, 64, TT, true, true);
const CUtensorMap omap = map2(out, N, M, 64, 64, true, false);
const CUtensorMap omap16 = map2(out, N, M, 16, 64, false, false);
const cudaError_t e = cudaLaunchKernelEx(&cfg, kern<ST, ZL>, xmap, omap, omap16, (const bf16*)wp, (bf16*)out,
(unsigned long long*)ticket, M, N, K);
if (e != cudaSuccess) throw std::runtime_error(std::string("t144 launch: ") + cudaGetErrorString(e));
}
}
"""



def t144_pack(w, ks):
 n, k = w.shape
 nrt, kg = n // 144, k // 64
 ns = kg // ks
 dev = w.device
 rt = torch.arange(nrt, device=dev)[:, None]
 rows = torch.cat([rt * 128 + torch.arange(128, device=dev), nrt * 128 + rt * 16 + torch.arange(16, device=dev)], 1)
 blk = w[rows.reshape(-1)].view(nrt, 144, ks, ns, 8, 8).permute(3, 2, 0, 1, 4, 5).reshape(ns, ks * nrt, 144, 8, 8)
 r = torch.arange(144, device=dev)
 src = torch.arange(8, device=dev)[None, :] ^ (r[:, None] % 8)
 return blk[:, :, r[:, None], src, :].reshape(ns, ks * nrt, 144, 64).contiguous()


def _build_t144():
 variants = sorted({v for v, _ in LM_T144.values()})
 names = [f"t144_{v[0]}_{v[1]}" for v in variants]
 sig = "(const void* x, const void* wp, void* out, void* ticket, int M, int N, int K, int KS, cudaStream_t s)"
 defs = [f"void {nm}{sig} {{ t144::launch<{v[0]}, {v[1]}>(x, wp, out, ticket, M, N, K, KS, s); }}" for nm, v in zip(names, variants)]
 binding = "\n".join(f"void {nm}{sig};" for nm in names) + r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void t144_gemm(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ticket, int64_t cid, int64_t KS) {
static void (*const fns[])""" + sig + " = {" + ", ".join(names) + r"""};
fns[cid](x.data_ptr(), wp.data_ptr(), out.data_ptr(), ticket.data_ptr(), x.size(0), out.size(1), x.size(1), KS, at::cuda::getCurrentCUDAStream());
}
"""
 src = T144_CUDA.replace("{REGS}", "{" + ", ".join(f"%{i}" for i in range(72)) + "}").replace("CONS", ", ".join(f'"+f"(d[{i}])' for i in range(72)))
 mod = _unit(name=f"okc_decode_layer_{VERSION}_t144", cpp_sources=["#include <cstdint>\n#include <cuda_runtime.h>\n" + binding],
 cuda_sources=[src + "\n" + "\n".join(defs)], functions=["t144_gemm"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"])
 return mod.t144_gemm, variants


def _proj_builds():
 return {name: fn() for name, fn in {"small": _build_small, "small_pdl": lambda: _build_small(1), "zfmt_pdl": lambda: _build_zfmt(1), "largem": _build_largem, "zfmt": _build_zfmt, "tma": _build_tma, "lt_mod": _build_lt, "sm": _build_sm, "rq": _build_rq, "t144": _build_t144}.items()}


def _fzs_pack(w, hi, lo, U, NE):
 dev, nst = w.device, 128 // U
 p = rz_pack(w, 32)
 rec = p["w"].view(128, nst, U, 2, 1536).permute(1, 0, 2, 3, 4).contiguous()
 esc, eoff = p["esc"], p["eoff"]
 row = torch.repeat_interleave(torch.arange(len(eoff) - 1, device=dev), (eoff[1:] - eoff[:-1]).long()) * 16 + (esc[:, 0] >> 16).long()
 k = (esc[:, 0] & 0xFFFF).long()
 cta, stg = row // 32, k // (64 * U)
 key = cta * NE + stg % NE
 order = torch.argsort((key * nst + (stg - nst // 4 * (cta // 32)) % nst) * 65536 + k)
 counts = torch.bincount(key, minlength=128 * NE)
 lmax = (int(counts.max()) + 2) // 2 * 2
 start = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
 pos = torch.arange(len(esc), device=dev) - start[key[order]]
 tab = torch.zeros((128 * NE, lmax, 2), dtype=torch.int32, device=dev)
 tab[:, :, 0] = 0xFFFF
 tab[key[order], pos] = torch.stack([(((row % 32) << 16) | k)[order].to(torch.int32), esc[:, 1][order]], 1)
 ar = lambda n, d: torch.arange(n, device=dev).view([n if i == d else 1 for i in range(6)])
 c, li, u, h, ln, wi = ar(128, 0), ar(nst // 4, 1), ar(U, 2), ar(2, 3), ar(32, 4), ar(8, 5)
 kk = ((c // 32) * (nst // 4) + li) * U * 64 + u * 64 + 16 * (wi // 2) + 2 * (ln % 4) + 8 * (wi % 2)
 rtr = torch.stack([hi, lo]).contiguous().view(torch.int32)[h, 8 * (c % 32) + ln // 4, kk // 2].contiguous()
 return {"w": rec, "tab": tab.contiguous(), "lmax": lmax, "base4": p["base4"], "rtr": rtr}


def _rt26_code(hb, lb, eb):
 hh, lh = hb >> 8, lb >> 8
 e = (hh & 0x7F) - eb
 zero = lb == 0
 d = torch.where(zero, 15, (hh & 0x7F) - (lh & 0x7F) - 4)
 if eb < 20 or int(e.min()) < 0 or int(e.max()) > 15 or bool(((d < 0) | (d > 8))[~zero].any()):
  return None
 x = torch.where(zero, 0, (hh >> 7) ^ (lh >> 7))
 code = ((hh >> 7) << 7) | ((d & 7) << 4) | e
 dbit = d >> 3
 h = (code & 0x8F) + eb
 s = ((code >> 4) & 7) + (dbit << 3) + 4
 lr = torch.where(s >= 16, 0, ((h - s) ^ (x << 7)) & 0xFF)
 if not (torch.equal((h << 8) | (hb & 0xFF), hb) and torch.equal((lr << 8) | (lb & 0xFF), lb)):
  return None
 return hb & 0xFF, lb & 0xFF, code, x, dbit


def _rt26_side(x, dbit):
 j = torch.arange(16, device=x.device)
 grp, b = j // 4, j % 4
 word = ((x << ((8 * b + 7 + grp) % 32)) | (dbit << ((8 * b + 3 + grp) % 32))).sum(-1)
 return torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)


def _rt26_pack(hi, lo, rtr):
 hb = hi.contiguous().view(torch.int16).long() & 0xFFFF
 lb = lo.contiguous().view(torch.int16).long() & 0xFFFF
 eb = int((hb >> 8 & 0x7F).max()) - 15
 perm = lambda v: v.view(16, 2, 8, 8, 8, 4, 4, 8).permute(0, 3, 4, 5, 2, 6, 1, 7).reshape(16, 8, 8, 4, 32, 16)
 c = _rt26_code(perm(hb), perm(lb), eb)
 if c is None:
  return None
 hl, ll, code, x, dbit = c
 planes = torch.stack([hl, ll, code], 4).to(torch.uint8).view(16, 8, 8, 12, 32, 16)
 side = _rt26_side(x, dbit).permute(0, 1, 2, 4, 3).contiguous().view(torch.uint8).view(16, 8, 8, 1, 32, 16)
 split = torch.cat([planes, side], 3).contiguous()
 rb = rtr.contiguous().view(torch.int16).long().view(-1, 2, 32, 16) & 0xFFFF
 c = _rt26_code(rb[:, 0], rb[:, 1], eb)
 if c is None:
  return None
 hl, ll, code, x, dbit = c
 nu = rb.shape[0]
 sm = torch.cat([hl.to(torch.uint8).view(nu, 512), ll.to(torch.uint8).view(nu, 512), code.to(torch.uint8).view(nu, 512),
 _rt26_side(x, dbit).contiguous().view(torch.uint8).view(nu, 128)], 1).contiguous()
 return {"w": split.view(-1), "s": sm.view(-1), "eb4": eb * 0x01010101}


def _rq_rpack(hi, lo):
 n, k = hi.shape
 w = torch.cat([hi.view(n // 8, 8, k), lo.view(n // 8, 8, k)], 1).view(n // 8, 16, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
 r = torch.arange(16, device=hi.device).view(16, 1)
 return w[:, :, r, torch.arange(8, device=hi.device).view(1, 8) ^ (r % 8)].contiguous()


def r11_pack(w, threads=256, align=16, dq=0):
 n, k = w.shape
 nw = threads // 32
 nsl = k // 512
 per = nsl // nw
 assert nsl % nw == 0 and per % 2 == 0 and n % 2 == 0, (n, k, threads)
 bits = w.contiguous().view(torch.int16).int() & 0xFFFF
 e7 = (bits >> 8) & 0x7F
 sign = bits >> 15
 low = bits & 0xFF
 hist = torch.bincount(e7.flatten(), minlength=128)
 b = int(torch.stack([hist[i:i + 4].sum() for i in range(124)]).argmax())
 off = (e7 - b).clamp(0, 3)
 outw = (e7 < b) | (e7 > b + 3)
 cnt = outw.sum(1)
 order = torch.argsort(cnt, stable=True)
 pairs = torch.stack([order[: n // 2], order.flip(0)[: n // 2]], 1)
 cap = int((cnt[pairs[:, 0]] + cnt[pairs[:, 1]]).max())
 if cap > threads:
  return None
 dbits = (sign << 15) | ((b + off) << 8) | low

 lows = low.view(n, nsl, 2, 8, 4, 2, 4).permute(0, 1, 3, 4, 5, 2, 6).reshape(n, k)

 def fields(t):
  v = t.view(n, per // 2, 2, nw, 2, 8, 4, 2, 4)  # n, p, odd, warp, h, g, t, s, i
  return v.permute(0, 1, 2, 3, 5, 6, 7, 8, 4).reshape(n, per // 2, 2, nw, 32, 2, 4, 2)  # n, p, odd, warp, lane, s, i, h
 so, oo = fields(sign), fields(off)
 if dq == 4:
  normal = (so[..., 0] << 2) | oo[..., 0] | (so[..., 1] << 6) | (oo[..., 1] << 4)

  def spare(t):
   return (t[:, :, 1, :, :, 1, :, 0] << 3) | (t[:, :, 1, :, :, 1, :, 1] << 7)
  w0 = normal[:, :, 0, :, :, 0] | spare(oo & 1)
  w1 = normal[:, :, 0, :, :, 1] | spare(oo >> 1)
  w2 = normal[:, :, 1, :, :, 0] | spare(so)
 else:
  normal = (so[..., 0] << 7) | oo[..., 0] | (so[..., 1] << 3) | (oo[..., 1] << 4)

  def spare(t):
   return (t[:, :, 1, :, :, 1, :, 0] << 2) | (t[:, :, 1, :, :, 1, :, 1] << 6)
  w0 = normal[:, :, 0, :, :, 0] | spare(so)
  w1 = normal[:, :, 0, :, :, 1] | spare(oo & 1)
  w2 = normal[:, :, 1, :, :, 0] | spare(oo >> 1)
 rec = torch.cat([lows, torch.stack([w0, w1], 4).reshape(n, k // 4), w2.reshape(n, k // 8)], 1).to(torch.uint8)

 r = rec.int()
 lb = r[:, :k].view(n, nsl, 8, 4, 2, 2, 4).permute(0, 1, 5, 2, 3, 4, 6).reshape(n, k)
 a = r[:, k:k + k // 4].view(n, per // 2, nw, 32, 2, 4)
 words = torch.stack([a[..., 0, :], a[..., 1, :], r[:, k + k // 4:].view(n, per // 2, nw, 32, 4)], 4)
 sgn = torch.zeros((n, per // 2, 2, nw, 32, 2, 4, 2), dtype=torch.int32, device=w.device)
 ofs = torch.zeros_like(sgn)
 if dq == 4:
  for odd, st, wi in ((0, 0, 0), (0, 1, 1), (1, 0, 2)):
   q = words[:, :, :, :, wi] & 0x77
   v = torch.stack([q & 7, q >> 4], -1)
   sgn[:, :, odd, :, :, st], ofs[:, :, odd, :, :, st] = v >> 2, v & 3

  def sp3(q):
   return torch.stack([(q >> 3) & 1, (q >> 7) & 1], -1)
  v = sp3(words[:, :, :, :, 0]) | (sp3(words[:, :, :, :, 1]) << 1) | (sp3(words[:, :, :, :, 2]) << 2)
  sgn[:, :, 1, :, :, 1], ofs[:, :, 1, :, :, 1] = v >> 2, v & 3
 else:
  for odd, st, wi in ((0, 0, 0), (0, 1, 1), (1, 0, 2)):
   q = words[:, :, :, :, wi]
   sgn[:, :, odd, :, :, st] = torch.stack([(q >> 7) & 1, (q >> 3) & 1], -1)
   ofs[:, :, odd, :, :, st] = torch.stack([q & 3, (q >> 4) & 3], -1)

  def sp(q):
   return torch.stack([(q >> 2) & 1, (q >> 6) & 1], -1)
  sgn[:, :, 1, :, :, 1] = sp(words[:, :, :, :, 0])
  ofs[:, :, 1, :, :, 1] = sp(words[:, :, :, :, 1]) | (sp(words[:, :, :, :, 2]) << 1)

 def unf(t):
  return t.view(n, per // 2, 2, nw, 8, 4, 2, 4, 2).permute(0, 1, 2, 3, 8, 4, 5, 6, 7).reshape(n, k)
 if not torch.equal((unf(sgn) << 15) | ((b + unf(ofs)) << 8) | lb, dbits):
  raise ValueError("r11 records do not decode to the clamped weights")

 nb = n // 2
 tail = -(-(4 + 4 * cap + 2 * rec.shape[1]) // align) * align - 2 * rec.shape[1]
 rows, ks = outw.nonzero().unbind(1)
 blk = torch.zeros(n, dtype=torch.int64, device=w.device)
 brow = torch.zeros(n, dtype=torch.int64, device=w.device)
 blk[pairs[:, 0]] = torch.arange(nb, device=w.device)
 blk[pairs[:, 1]] = torch.arange(nb, device=w.device)
 brow[pairs[:, 1]] = 1
 eb, er = blk[rows], brow[rows]
 srt = torch.argsort(eb * 2 * k + er * k + ks)
 eb, er, ks, rows = eb[srt], er[srt], ks[srt], rows[srt]
 bc = torch.bincount(eb, minlength=nb)
 j = torch.arange(len(eb), device=w.device) - (torch.cumsum(bc, 0) - bc)[eb]
 ent = torch.zeros((nb, cap), dtype=torch.int64, device=w.device)
 ent[eb, j] = ks.long() | (er << 13) | (bits[rows, ks].long() << 15) | (1 << 31)
 e32 = torch.where(ent >= 2 ** 31, ent - 2 ** 32, ent).to(torch.int32)
 hdr = pairs.to(torch.int32)
 t = torch.zeros((nb, tail), dtype=torch.uint8, device=w.device)
 t[:, :4] = torch.stack([hdr & 0xFF, hdr >> 8], 2).reshape(nb, 4).to(torch.uint8)
 t[:, 4: 4 + 4 * cap] = e32.contiguous().view(torch.uint8).view(nb, 4 * cap)

 full = dbits.clone()
 e = ent[ent != 0]
 bi = torch.arange(nb, device=w.device)[:, None].expand(nb, cap)[ent != 0]
 full[pairs[bi, (e >> 13) & 3], e & 0x1FFF] = ((e >> 15) & 0xFFFF).int()
 if not torch.equal(full, bits):
  raise ValueError("r11 blocks do not rebuild the weights")
 blocks = torch.cat([rec[pairs.flatten()].view(nb, 2 * rec.shape[1]), t], 1).contiguous()
 return {"w": blocks, "slots": blocks, "base4": (tail << 8) | b, "cap": cap, "tail": tail}


def _proj_prepare(weights, builds):
 state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
 router = weights["router"]
 hi = router.to(torch.bfloat16)
 lo = (router - hi.float()).to(torch.bfloat16)
 state["router_hi"] = hi.contiguous()
 state["router_lo"] = lo.contiguous()
 state["router_hi_t"] = hi.t().contiguous()
 state["router_lo_t"] = lo.t().contiguous()
 table = dict(TABLE)
 small_layers = {layer for (layer, _), c in {**TABLE, **PROJ_TABLE_LAYER}.items()
 if c and c[0] == "small" and c[1][0] == "small"}
 state["tiles"] = {layer: tile_pair(hi, lo) if layer == "router" else tile(state[layer]) for layer in small_layers}
 state["router"] = router.contiguous()
 state["small_ws"] = torch.zeros(16 * 32 * 8192, dtype=torch.float32, device=hi.device)
 state["small_counters"] = torch.zeros(8192 // 8, dtype=torch.int32, device=hi.device)
 state["largem_sync"] = {m: torch.zeros(2 * (256 // cfg[0]) * ((m + 63) // 64) + 1, dtype=torch.int32,
 device=hi.device)
 for (layer, m), cfg in LARGEM_TABLE.items() if layer == "router"}
 state["largem_nosync"] = torch.zeros(1, dtype=torch.int32, device=hi.device)
 state["wg_pack"] = {(layer, 64 * c[1][0]): wg_repack(state[layer], 64 * c[1][0])
 for (layer, _), c in TABLE.items() if c and c[0] == "wgp"}
 zkinds = {(layer, c[1][0]) for (layer, _), c in TABLE.items() if c and c[0] in ("zfmt", "ksplit", "ksplit2")}
 state["zpack"] = {(layer, kind): (pack_z12 if kind == "z" else pack_bf16)(state[layer]) for layer, kind in zkinds}
 for key, c in TABLE.items():
  if c is not None and c[0] in ("zfmt", "ksplit", "ksplit2") and c[1][0] == "z" and state["zpack"][(key[0], "z")]["emax"] > EMAX_MAX[key[1]]:
   table[key] = FALLBACK[key]
 state["zwork"] = {"acc": torch.zeros(ZFMT_ACC_FLOATS, dtype=torch.float32, device=hi.device),
 "ticket": torch.zeros(ZFMT_TICKETS, dtype=torch.int32, device=hi.device)}
 state["tma_pack"] = {layer: _tma_pack(state[layer]) for layer, _ in TMA_TABLE}
 state["largem_pack"] = {}
 for (layer, _), cfg in LARGEM_TABLE.items():
  for name in (("router_hi", "router_lo") if layer == "router" else (layer,)):
   state["largem_pack"][(name, cfg[0])] = largem_pack(state[name], cfg[0])
 state["rz_pack"] = {}
 for (layer, m), (v, _) in RZ_TABLE.items():
  if (layer, v[0]) not in state["rz_pack"]:
   state["rz_pack"][(layer, v[0])] = rz_pack(state[layer], v[0])
 state["sm_pack"], state["sm_table"] = {}, {}
 for (layer, m), (v, follow) in SM_LAYER.items():
  R, NT, ST, U, NC, NE, MINB = v
  key = (layer, R, U, NE)
  if key not in state["sm_pack"]:
   state["sm_pack"][key] = sm_pack(state[layer], R, U, NE)
  p = state["sm_pack"][key]
  stage = (U * (NT * 128 + (R // 8 * 768 if R % 16 else R // 16 * 1536)) + 1023) // 1024 * 1024
  if ST * stage + 1024 + NE * (p["lmax"] * 8 + NT * (R + 1) * 4) <= SM_SMEM_LIMIT // MINB - 8192:
   state["sm_table"][(layer, m)] = (v, key, follow)
 state["rq_pack"], state["rq_table"], state["rq_ticket"] = {}, {}, {}
 state["rq_rpack"] = _rq_rpack(state["router_hi"], state["router_lo"])
 packs = {}
 for key, (v, ks_n) in RQ_LAYER.items():
  df = len(v) > 6 and v[6]
  if (key[0], ks_n, df) not in packs:
   packs[(key[0], ks_n, df)] = rq_pack(state[key[0]], ks_n, df)
  p = packs[(key[0], ks_n, df)]
  if p["tmax"] <= RQ_TMAX and p["smax"] <= 2:
   state["rq_pack"][key] = p
   state["rq_table"][key] = (v, ks_n)
   state["rq_ticket"][key] = torch.zeros(1, dtype=torch.int64, device=hi.device)
 state.update(builds)
 state["sm"], state["sm_variants"] = state["sm"]
 state["rq"], state["rq_variants"] = state["rq"]
 state["t144"], state["t144_variants"] = state["t144"]
 state["t144_pack"] = {k: t144_pack(state[k[0]], ks) for k, (v, ks) in LM_T144.items()}
 state["t144_ticket"] = torch.zeros(1, dtype=torch.int64, device=hi.device)
 lt = state["lt_mod"]
 state["lt_ws"] = torch.empty(64 << 20, dtype=torch.uint8, device=hi.device)
 state["lt"] = {}
 for (layer, m), cfg in LT_TABLE.items():
  n, k = weights[layer].shape
  if layer == "router":
   state["lt"][(layer, m)] = tuple(lt.lt_plan(n, m, k, True, list(c)) for c in cfg)
  else:
   state["lt"][(layer, m)] = lt.lt_plan(n, m, k, False, list(cfg))
 state["r11"] = {}
 for key, c in R11_TABLE.items():
  packed = r11_pack(state[key[0]], align=R11_ALIGN[key], dq=c[1][9])
  if packed is not None:
   state["r11"][key] = packed
   table[key] = c
 state["table"] = table
 state["override"] = dict(PROJ_OVERRIDE)
 return state


def _proj_run(x, layer, n, state, out=None, dep=False, trig=False, over=False):
 m = x.shape[0]
 router = layer == "router"
 smc = state["sm_table"].get((layer, m))
 if smc is not None:
  v, key, (pd, tg) = smc
  p = state["sm_pack"][key]
  res = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  state["sm"](x, p["w"], p["ptab"], p["lmax"], res, state["sm_variants"].index(v), p["base4"], pd and dep,
  tg if dep or trig else 0)
  return res
 if over and (layer, m) in state["override"]:
  return _proj_family(x, layer, n, state, out, state["override"][(layer, m)], dep, trig)
 choice = None
 for tm in TABLE_MS:
  if m <= tm:
   choice = state["table"][(layer, tm)]
   break
 rzc = RZ_TABLE.get((layer, m))
 if rzc is not None:
  v, s = rzc
  packed = state["rz_pack"][(layer, v[0])]
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  state["rz"](x, packed["w"], packed["esc"], packed["eoff"], out, state["rz_variants"].index(v), s, packed["base4"])
  return out
 zs = STATIC_TABLE.get((layer, m))
 if zs is not None and choice is not None:
  packed = state["zpack"][(layer, zs[0])]
  work = state["zwork"]
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  state["zfmt" + ("_pdl" if dep or trig else "")](x, packed["w"], packed["esc"], packed["eoff"], out, work["acc"],
  work["ticket"], 400 + STATIC_VARIANTS.index(zs), 1,
  packed["base4"], dep)
  return out
 split = TMA_TABLE.get((layer, m))
 if split is not None:
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  state["tma"].tma_proj(x, state["tma_pack"][layer], out, split)
  return out
 big = LARGEM_TABLE.get((layer, m))
 if big is not None:
  bn, _, _, ks, _, zf, _ = big
  if router:
   w, w2 = state["largem_pack"][("router_hi", bn)], state["largem_pack"][("router_lo", bn)]
   sync = state["largem_sync"][m]
   out = (torch.zeros if ks > 1 and not zf else torch.empty)((m, n), dtype=torch.float32, device=x.device)
  else:
   w = w2 = state["largem_pack"][(layer, bn)]
   sync = state["largem_nosync"]
   out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  state["largem"][_largem_variant(layer, big)](x, w, w2, out, n, ks, sync, False)
  return out
 plan = state["lt"].get((layer, m))
 if plan is not None:
  lt, ws = state["lt_mod"], state["lt_ws"]
  if router:
   out = torch.empty((m, n), dtype=torch.float32, device=x.device)
   lt.lt_run(plan[0], x, state["router_hi"], out, ws, 0.0)
   lt.lt_run(plan[1], x, state["router_lo"], out, ws, 1.0)
   return out
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  lt.lt_run(plan, x, state[layer][:n], out, ws, 0.0)
  return out
 if choice is None:
  if router:
   acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
   acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
   return acc
  if out is None:
   return F.linear(x, state[layer][:n])
  return torch.mm(x, state[layer][:n].t(), out=out)
 return _proj_family(x, layer, n, state, out, choice, dep, trig)


def _proj_family(x, layer, n, state, out, choice, dep, trig):
 m = x.shape[0]
 router = layer == "router"
 pdl = dep
 sfx = "_pdl" if dep or trig else ""
 family, variant, split = choice
 if out is None:
  out = torch.empty((m, n), dtype=torch.float32 if router else torch.bfloat16, device=x.device)
 built = {"small": SMALL_BUILT, "zfmt": ZFMT_BUILT}.get(family)
 if built is not None and variant not in built[1 if sfx else 0]:
  if router:
   return out.copy_(x.double() @ state["router"].double().t())
  return torch.mm(x, state[layer][:n].t(), out=out)
 if family == "small":
  if variant[0] == "fma":
   w = state["router"]
  elif variant[0] == "row":
   w = state[layer][:n]
  elif variant[0] == "ztr":
   packed = state["r11"][(layer, 1)]
   state["small" + sfx](x, packed["w"], x if state["qkvte"] else packed["slots"], out, state["small_ws"], state["small_counters"],
   SMALL_VARIANTS.index(variant), packed["base4"], pdl)
   return out
  else:
   w = state["tiles"][layer][: n // 8]
  state["small" + sfx](x, w, w, out, state["small_ws"], state["small_counters"], SMALL_VARIANTS.index(variant), split,
  pdl)
 if family == "wgp":
  state["wg"](x, state["wg_pack"][(layer, 64 * variant[0])], out, WGP_VARIANTS.index(variant), 0)
 if family == "zfmt":
  packed = state["zpack"][(layer, variant[0])]
  work = state["zwork"]
  state["zfmt" + sfx](x, packed["w"], packed["esc"], packed["eoff"], out, work["acc"], work["ticket"],
  ZFMT_VARIANTS.index(variant), split, packed["base4"], pdl)
 if family == "ksplit":
  packed = state["zpack"][(layer, variant[0])]
  work = state["zwork"]
  state["zfmt"](x, packed["w"], packed["esc"], packed["eoff"], out, work["acc"], work["ticket"],
  100 + KSPLIT_VARIANTS.index(variant), 1, packed["base4"], False)
 if family == "ksplit2":
  packed = state["zpack"][(layer, variant[0])]
  work = state["zwork"]
  state["zfmt"](x, packed["w"], packed["esc"], packed["rowoff"], out, work["acc"], work["ticket"],
  200 + KSPLIT2_VARIANTS.index(variant), 1, packed["base4"], False)
 return out




@triton.jit
def _qk_norm_store_kernel(QKV, Q_OUT, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC, K_SCALE, V_SCALE,
eps, stride_qkv, n_rows,
NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr,
BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr, SCALED: tl.constexpr):
 tl.extra.cuda.gdc_wait()
 tl.extra.cuda.gdc_launch_dependents()
 HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
 rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
 row_mask = rows < n_rows
 cols = tl.arange(0, D)
 mask = row_mask[:, None]
 token = rows // HEADS
 head = rows % HEADS
 is_q = head < NUM_Q_HEADS
 is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
 is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
 src = token * stride_qkv + head * D
 raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
 rstd = tl.rsqrt(tl.sum(raw * raw, axis=1) / D + eps)
 x = raw * rstd[:, None]
 if HAS_ROPE:
  x = x.to(tl.bfloat16).to(tl.float32)
  xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(tl.float32)
  xp = (xp * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
  pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
  freq = cols // 2
  cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
  sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
  x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
 x = x.to(tl.bfloat16).to(tl.float32)
 x = tl.where(is_v[:, None], raw, x)
 if SCALED:
  x = tl.where(is_k[:, None], (x / tl.load(K_SCALE)).to(tl.bfloat16).to(tl.float32), x)
  x = tl.where(is_v[:, None], (x / tl.load(V_SCALE)).to(tl.bfloat16).to(tl.float32), x)
 x = tl.minimum(tl.maximum(x, -448.0), 448.0)
 loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
 kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
 kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
 tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
 tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], x, mask=mask & is_v[:, None])
 q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
 tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


@triton.jit
def _moe_entry_kernel(X, stride_x, W, Y, TOPK, LOCAL_START, LOCAL_IDS, eps, D: tl.constexpr, K: tl.constexpr):
 pid = tl.program_id(0)
 cols = tl.arange(0, D)
 x = tl.load(X + pid * stride_x + cols).to(tl.float32)
 rstd = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
 w = tl.load(W + cols).to(tl.float32)
 tl.store(Y + pid * D + cols, (x * rstd * w).to(tl.bfloat16))
 k = tl.arange(0, K)
 local = (tl.load(TOPK + pid * K + k) - tl.load(LOCAL_START) + 256) % 256
 tl.store(LOCAL_IDS + pid * K + k, tl.where(local < 32, local, -1))


def _moe_entry(x, topk_ids, local_start, state):
 tokens = x.shape[0]
 y = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=x.device)
 local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=x.device)
 _moe_entry_kernel[(tokens,)](x, x.stride(0), state["pre_expert_w"], y, topk_ids, local_start, local_ids, RMS_EPS,
 D=D_EXPERT, K=TOP_K, num_warps=8)
 return y, local_ids


BND_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace {
constexpr int BH = 8192;
__device__ __forceinline__ float2 bf2f(uint32_t v) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v)); }
__device__ __forceinline__ uint32_t f2bf(float2 v) {
const __nv_bfloat162 b = __float22bfloat162_rn(v);
return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ float2 rbf(float2 v) { return bf2f(f2bf(v)); }
template <int W>
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
for (int m = W / 2; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, W);
return v;
}
template <int NT, int C, bool FFN, bool ROUTER, bool PRE, bool ZERO>
__global__ void __launch_bounds__(NT) bnd_kernel(
const __nv_bfloat16* __restrict__ branch, const float* __restrict__ stream, __nv_bfloat16* __restrict__ out,
float* __restrict__ new_stream, float* __restrict__ router, const __nv_bfloat16* __restrict__ post_w,
const __nv_bfloat16* __restrict__ pre_w, const float* __restrict__ alpha, const float* __restrict__ beta,
float post_eps, float pre_eps, float* __restrict__ mom) {
constexpr int NW = NT / 32;
static_assert(C * NT * 8 == BH, "one 8-element vector per thread");
__shared__ float warp_sums[4][NW];
__shared__ __align__(16) float partials[C][4];
__shared__ __align__(8) uint64_t bar;
uint32_t rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const size_t base = (size_t)(blockIdx.x / C) * BH;
const int idx = rank * NT + tid;
const uint32_t bar_s = (uint32_t)__cvta_generic_to_shared(&bar);
if (tid == 0) {
asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(bar_s));
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar_s), "r"((C - 1) * 16));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if constexpr (!PRE) asm volatile("griddepcontrol.wait;" ::: "memory");
const float4* sp = reinterpret_cast<const float4*>(stream + base) + 2 * idx;
const float4* ap = reinterpret_cast<const float4*>(alpha) + 2 * idx;
const float4* bp = reinterpret_cast<const float4*>(beta) + 2 * idx;
const float4 s4[2] = {sp[0], sp[1]}, a4[2] = {ap[0], ap[1]}, b4[2] = {bp[0], bp[1]};
const uint4 pw = reinterpret_cast<const uint4*>(pre_w)[idx];
uint4 qw = make_uint4(0, 0, 0, 0);
if constexpr (FFN) qw = reinterpret_cast<const uint4*>(post_w)[idx];
const float* sf = reinterpret_cast<const float*>(s4);
const float* af = reinterpret_cast<const float*>(a4);
const float* bf = reinterpret_cast<const float*>(b4);
float res[8];
float residual_sum = 0.f;
#pragma unroll
for (int e = 0; e < 8; e++) {
res[e] = af[e] * sf[e];
residual_sum = fmaf(res[e], res[e], residual_sum);
}
if constexpr (PRE) asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr (ZERO)
if (rank == 0 && tid < 16) __stcg(reinterpret_cast<float4*>(mom) + tid * 8 + blockIdx.x / C, make_float4(0.f, 0.f, 0.f, 0.f));
const uint4 bv = reinterpret_cast<const uint4*>(branch + base)[idx];
const uint32_t* bw = reinterpret_cast<const uint32_t*>(&bv);
const uint32_t* qww = reinterpret_cast<const uint32_t*>(&qw);
float2 val[4];
float branch_sum = 0.f, cross_sum = 0.f, scaled_sum = 0.f;
#pragma unroll
for (int q = 0; q < 4; q++) {
float2 v = bf2f(bw[q]);
if constexpr (FFN) {
const float2 w = bf2f(qww[q]);
v.x *= w.x;
v.y *= w.y;
v = rbf(v);
}
val[q] = v;
const float2 sc = {bf[2 * q] * v.x, bf[2 * q + 1] * v.y};
branch_sum = fmaf(v.x, v.x, branch_sum);
branch_sum = fmaf(v.y, v.y, branch_sum);
cross_sum = fmaf(res[2 * q], sc.x, cross_sum);
cross_sum = fmaf(res[2 * q + 1], sc.y, cross_sum);
scaled_sum = fmaf(sc.x, sc.x, scaled_sum);
scaled_sum = fmaf(sc.y, sc.y, scaled_sum);
}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
float v0 = wsum<32>(branch_sum), v1 = wsum<32>(residual_sum), v2 = wsum<32>(cross_sum), v3 = wsum<32>(scaled_sum);
if (lane == 0) {
warp_sums[0][warp] = v0;
warp_sums[1][warp] = v1;
warp_sums[2][warp] = v2;
warp_sums[3][warp] = v3;
}
__syncthreads();
v0 = wsum<32>(lane < NW ? warp_sums[0][lane] : 0.f);
v1 = wsum<32>(lane < NW ? warp_sums[1][lane] : 0.f);
v2 = wsum<32>(lane < NW ? warp_sums[2][lane] : 0.f);
v3 = wsum<32>(lane < NW ? warp_sums[3][lane] : 0.f);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (tid < C && tid != (int)rank) {
uint32_t rd, rb;
const uint32_t ds = (uint32_t)__cvta_generic_to_shared(&partials[rank][0]);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(ds), "r"(tid));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar_s), "r"(tid));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rd), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(rb) : "memory");
}
uint32_t ready = 0;
while (!ready) {
asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
"selp.b32 %0, 1, 0, p;\n\t}" : "=r"(ready) : "r"(bar_s) : "memory");
}
const int slot = tid & (C - 1);
float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
if (slot != (int)rank) {
const float4 r = reinterpret_cast<const float4*>(partials)[slot];
t0 = r.x; t1 = r.y; t2 = r.z; t3 = r.w;
}
v0 += wsum<C>(t0);
v1 += wsum<C>(t1);
v2 += wsum<C>(t2);
v3 += wsum<C>(t3);
constexpr float INV = 1.0f / (float)BH;
const float post_rstd = rsqrtf(v0 * INV + post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, v3, 2.0f * v2), v1);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * INV + pre_eps);
const uint32_t* pww = reinterpret_cast<const uint32_t*>(&pw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
float4 ns[2], rt[2];
float* nsf = reinterpret_cast<float*>(ns);
float* rtf = reinterpret_cast<float*>(rt);
#pragma unroll
for (int q = 0; q < 4; q++) {
float2 nb = val[q];
nb.x *= post_rstd;
nb.y *= post_rstd;
nb = rbf(nb);
const float2 up = {fmaf(bf[2 * q], nb.x, res[2 * q]), fmaf(bf[2 * q + 1], nb.y, res[2 * q + 1])};
nsf[2 * q] = up.x;
nsf[2 * q + 1] = up.y;
float2 nm = {up.x * pre_rstd, up.y * pre_rstd};
const float2 w = bf2f(pww[q]);
nm.x *= w.x;
nm.y *= w.y;
ow[q] = f2bf(nm);
rtf[2 * q] = nm.x;
rtf[2 * q + 1] = nm.y;
}
reinterpret_cast<uint4*>(out + base)[idx] = ov;
float4* nsp = reinterpret_cast<float4*>(new_stream + base) + 2 * idx;
nsp[0] = ns[0];
nsp[1] = ns[1];
if constexpr (ROUTER) {
float4* rp = reinterpret_cast<float4*>(router + base) + 2 * idx;
rp[0] = rt[0];
rp[1] = rt[1];
}
}
template <int C, bool FFN, bool ROUTER, bool PRE, bool ZERO>
void launch_bnd(const void* branch, const float* stream, void* out, float* new_stream, float* router, const void* post_w,
const void* pre_w, const float* alpha, const float* beta, float post_eps, float pre_eps, int rows,
float* mom, cudaStream_t st) {
constexpr int NT = BH / (8 * C);
auto kern = bnd_kernel<NT, C, FFN, ROUTER, PRE, ZERO>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(rows * C, 1, 1);
cfg.blockDim = dim3(NT, 1, 1);
cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 2;
const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)branch, stream, (__nv_bfloat16*)out,
new_stream, router, (const __nv_bfloat16*)post_w,
(const __nv_bfloat16*)pre_w, alpha, beta, post_eps, pre_eps, mom);
if (err != cudaSuccess) throw std::runtime_error(std::string("boundary launch failed: ") + cudaGetErrorString(err));
}
}
void bnd_launch(const void* branch, const float* stream, void* out, float* new_stream, float* router, const void* post_w,
const void* pre_w, const float* alpha, const float* beta, float post_eps, float pre_eps, int rows,
int cluster, bool ffn, bool pre, float* mom, cudaStream_t st) {
#define BNDP(C, F, R, P, Z) launch_bnd<C, F, R, P, Z>(branch, stream, out, new_stream, router, post_w, pre_w, alpha, beta, post_eps, pre_eps, rows, mom, st)
#define BND(C, F, R, Z) { if (pre) BNDP(C, F, R, true, Z); else BNDP(C, F, R, false, Z); }
#define BND_C(C) if (cluster == C) { if (ffn && mom) BND(C, true, false, true) else if (ffn) BND(C, true, false, false) else if (router) BND(C, false, true, false) else BND(C, false, false, false) return; }
BND_C(16) BND_C(8) BND_C(4) BND_C(2) BND_C(1)
throw std::runtime_error("boundary: cluster must be 1, 2, 4, 8 or 16");
#undef BND_C
#undef BND
#undef BNDP
}
"""

BND_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void bnd_launch(const void* branch, const float* stream, void* out, float* new_stream, float* router, const void* post_w,
const void* pre_w, const float* alpha, const float* beta, float post_eps, float pre_eps, int rows,
int cluster, bool ffn, bool pre, float* mom, cudaStream_t st);
void boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream,
torch::Tensor router, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta,
double post_eps, double pre_eps, int64_t cluster, bool ffn, bool pre, torch::Tensor mom) {
bnd_launch(branch.data_ptr(), stream.data_ptr<float>(), out.data_ptr(), new_stream.data_ptr<float>(),
router.numel() ? router.data_ptr<float>() : nullptr, post_w.data_ptr(), pre_w.data_ptr(),
alpha.data_ptr<float>(), beta.data_ptr<float>(), (float)post_eps, (float)pre_eps, (int)branch.size(0),
(int)cluster, ffn, pre, mom.numel() ? (float*)mom.data_ptr() : nullptr, at::cuda::getCurrentCUDAStream());
}
"""


def _build_bnd():
 return _unit(
 name=f"okc_decode_layer_{VERSION}_bnd",
 cpp_sources=[BND_CPP],
 cuda_sources=[BND_CUDA],
 functions=["boundary"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 ).boundary


def _boundary_pdl(state, name, stream, branch, cluster, router, pre=True, zero=False):
 module = state[name]
 out = torch.empty_like(branch)
 new_stream = torch.empty_like(stream)
 router_out = torch.empty_like(stream) if router else state["bnd_empty"]
 ffn = name == "ffn_boundary"
 state["bnd"](branch, stream, out, new_stream, router_out, module._cc_post_weight if ffn else module._cc_pre_weight,
 module._cc_pre_weight, module._cc_alpha, module._cc_beta, module._post_norm.eps, module._pre_norm.eps,
 cluster, ffn, pre, state["bsplit"]["mom"] if zero else state["bnd_empty"])
 return out, new_stream, router_out if router else None

def _boundary(module, stream, branch, cluster, router):
 return fused_norm_residual(
 branch, stream, module._post_norm.eps, module._pre_norm.eps,
 post_norm_is_input_scale=module._post_norm_is_input_scale,
 post_weight=module._cc_post_weight if module._post_norm.has_weight else None,
 pre_weight=module._cc_pre_weight if module._pre_norm.has_weight else None,
 alpha=module._cc_alpha, beta=module._cc_beta, want_router=router, cluster_size=cluster)


_NR_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
constexpr int H = 8192;
#define LDC(p) (*(p))
struct NrParams {
const __nv_bfloat16* branch; const float* stream; __nv_bfloat16* out; float* nstream;
const __nv_bfloat16* post_w; const __nv_bfloat16* pre_w; const float* alpha; const float* beta;
float post_eps, pre_eps;
};
__device__ __forceinline__ float2 bf2(uint32_t w) { return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w)); }
__device__ __forceinline__ float2 rbf(float2 v) { return __bfloat1622float2(__float22bfloat162_rn(v)); }
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
const int lane = threadIdx.x & 31;
if (lane == 0) red[threadIdx.x >> 5] = v;
__syncthreads();
v = lane < NW ? red[lane] : 0.f;
#pragma unroll
for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
return v;
}
template <int NT, bool INSCALE, bool POSTW, bool PRE>
__global__ void __launch_bounds__(NT) nr_kernel(NrParams q) {
constexpr int P = H / (NT * 8), NW = NT / 32;
__shared__ float red[2 * NW];
const int tid = threadIdx.x;
const size_t base = (size_t)blockIdx.x * H;
uint4 prw[P], pow_[P], bv[P];
float4 al[P][2], be[P][2], sv[P][2];
if constexpr (!PRE) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int p = 0; p < P; ++p) {
const int i = tid + p * NT;
prw[p] = LDC(reinterpret_cast<const uint4*>(q.pre_w) + i);
if (POSTW) pow_[p] = LDC(reinterpret_cast<const uint4*>(q.post_w) + i);
#pragma unroll
for (int h = 0; h < 2; ++h) {
al[p][h] = LDC(reinterpret_cast<const float4*>(q.alpha) + 2 * i + h);
be[p][h] = LDC(reinterpret_cast<const float4*>(q.beta) + 2 * i + h);
}
}
if constexpr (PRE) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int p = 0; p < P; ++p) {
const int i = tid + p * NT;
bv[p] = *(reinterpret_cast<const uint4*>(q.branch + base) + i);
#pragma unroll
for (int h = 0; h < 2; ++h) sv[p][h] = *(reinterpret_cast<const float4*>(q.stream + base) + 2 * i + h);
}
float2 v[P][4];
float ss = 0.f;
#pragma unroll
for (int p = 0; p < P; ++p) {
const uint32_t bw[4] = {bv[p].x, bv[p].y, bv[p].z, bv[p].w};
const uint32_t ww[4] = {pow_[p].x, pow_[p].y, pow_[p].z, pow_[p].w};
#pragma unroll
for (int k = 0; k < 4; ++k) {
float2 x = bf2(bw[k]);
if (INSCALE && POSTW) {
const float2 w = bf2(ww[k]);
x.x *= w.x;
x.y *= w.y;
x = rbf(x);
}
v[p][k] = x;
ss = fmaf(x.x, x.x, ss);
ss = fmaf(x.y, x.y, ss);
}
}
ss = block_sum<NW>(ss, red);
const float r1 = rsqrtf(ss / (float)H + q.post_eps);
float ps = 0.f;
#pragma unroll
for (int p = 0; p < P; ++p) {
const int i = tid + p * NT;
const uint32_t ww[4] = {pow_[p].x, pow_[p].y, pow_[p].z, pow_[p].w};
const float* sf = reinterpret_cast<const float*>(sv[p]);
const float* af = reinterpret_cast<const float*>(al[p]);
const float* bf = reinterpret_cast<const float*>(be[p]);
float ns[8];
#pragma unroll
for (int k = 0; k < 4; ++k) {
float2 n = v[p][k];
n.x *= r1;
n.y *= r1;
if (!INSCALE && POSTW) {
const float2 w = bf2(ww[k]);
n.x *= w.x;
n.y *= w.y;
}
n = rbf(n);
float2 o;
o.x = af[2 * k] * sf[2 * k] + bf[2 * k] * n.x;
o.y = af[2 * k + 1] * sf[2 * k + 1] + bf[2 * k + 1] * n.y;
ns[2 * k] = o.x;
ns[2 * k + 1] = o.y;
v[p][k] = o;
ps = fmaf(o.x, o.x, ps);
ps = fmaf(o.y, o.y, ps);
}
float4* dst = reinterpret_cast<float4*>(q.nstream + base) + 2 * i;
if constexpr (!INSCALE) {
uint64_t pol_l; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_l));
{ const float4 sv_ = make_float4(ns[0], ns[1], ns[2], ns[3]); asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(dst), "f"(sv_.x), "f"(sv_.y), "f"(sv_.z), "f"(sv_.w), "l"(pol_l) : "memory"); }
{ const float4 sv_ = make_float4(ns[4], ns[5], ns[6], ns[7]); asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(dst + 1), "f"(sv_.x), "f"(sv_.y), "f"(sv_.z), "f"(sv_.w), "l"(pol_l) : "memory"); }
} else {
dst[0] = make_float4(ns[0], ns[1], ns[2], ns[3]);
dst[1] = make_float4(ns[4], ns[5], ns[6], ns[7]);
}
}
ps = block_sum<NW>(ps, red + NW);
const float r2 = rsqrtf(ps / (float)H + q.pre_eps);
#pragma unroll
for (int p = 0; p < P; ++p) {
const int i = tid + p * NT;
const uint32_t ww[4] = {prw[p].x, prw[p].y, prw[p].z, prw[p].w};
uint32_t o[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
float2 x = v[p][k];
x.x *= r2;
x.y *= r2;
const float2 w = bf2(ww[k]);
x.x *= w.x;
x.y *= w.y;
__nv_bfloat162 b = __float22bfloat162_rn(x);
o[k] = *reinterpret_cast<uint32_t*>(&b);
}
if constexpr (!INSCALE) {
uint64_t pol_l; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_l));
{ const uint4 sv_ = make_uint4(o[0], o[1], o[2], o[3]); asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(reinterpret_cast<uint4*>(q.out + base) + i), "r"(sv_.x), "r"(sv_.y), "r"(sv_.z), "r"(sv_.w), "l"(pol_l) : "memory"); }
} else {
*(reinterpret_cast<uint4*>(q.out + base) + i) = make_uint4(o[0], o[1], o[2], o[3]);
}
}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
template <int NT, bool INSCALE, bool POSTW, bool PRE>
void launch(const NrParams& q, int rows, cudaStream_t st) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(rows); cfg.blockDim = dim3(NT); cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, nr_kernel<NT, INSCALE, POSTW, PRE>, q);
}
template <int NT, bool PRE>
void dispatch(const NrParams& q, int rows, bool inscale, cudaStream_t st) {
if (q.post_w) {
if (inscale) launch<NT, true, true, PRE>(q, rows, st);
else launch<NT, false, true, PRE>(q, rows, st);
} else {
launch<NT, false, false, PRE>(q, rows, st);
}
}
}
void norm_residual(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor nstream,
torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta,
double post_eps, double pre_eps, bool inscale, int64_t threads, bool pre) {
TORCH_CHECK(branch.size(1) == H && alpha.numel() == H && beta.numel() == H && pre_w.numel() == H,
"the layer's boundary kernel needs H 8192, channel-wise gates and a pre-norm weight");
NrParams q;
q.branch = (const __nv_bfloat16*)branch.data_ptr(); q.stream = stream.data_ptr<float>();
q.out = (__nv_bfloat16*)out.data_ptr(); q.nstream = nstream.data_ptr<float>();
q.post_w = post_w.numel() ? (const __nv_bfloat16*)post_w.data_ptr() : nullptr;
q.pre_w = (const __nv_bfloat16*)pre_w.data_ptr();
q.alpha = alpha.data_ptr<float>(); q.beta = beta.data_ptr<float>();
q.post_eps = (float)post_eps; q.pre_eps = (float)pre_eps;
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const int rows = (int)branch.size(0);
if (threads == 1024) { if (pre) dispatch<1024, true>(q, rows, inscale, st); else dispatch<1024, false>(q, rows, inscale, st); }
else if (threads == 512) { if (pre) dispatch<512, true>(q, rows, inscale, st); else dispatch<512, false>(q, rows, inscale, st); }
else { if (pre) dispatch<256, true>(q, rows, inscale, st); else dispatch<256, false>(q, rows, inscale, st); }
}
"""


def _build_nr():
 return _unit(
 name=f"okc_decode_layer_{VERSION}_nr", cpp_sources="""void norm_residual(torch::Tensor branch, torch::Tensor stream,
            torch::Tensor out, torch::Tensor nstream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha,
            torch::Tensor beta, double post_eps, double pre_eps, bool inscale, int64_t threads, bool pre);""",
 cuda_sources=_NR_SRC, functions=["norm_residual"],
 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])


def _boundary_nr(state, name, stream, branch, threads, pre):
 module = state[name]
 out = torch.empty_like(branch)
 new = torch.empty_like(stream)
 state["nr"](branch, stream, out, new, module._cc_post_weight, module._cc_pre_weight, module._cc_alpha,
 module._cc_beta, module._post_norm.eps, module._pre_norm.eps, module._post_norm_is_input_scale,
 threads, pre)
 return out, new, None


def _boundary_fat(state, name, stream, branch, router):
 kind, size, pre = FAT_BND[branch.shape[0]]
 if kind == "bnd":
  return _boundary_pdl(state, name, stream, branch, size, router, pre)
 return _boundary_nr(state, name, stream, branch, size, pre)


_D = _FULLC = _HEAD = _STREAM = _V = _VSLIDE = None
_ROPE = {}


def _cos_sin(theta, d, device):
 cache = _ROPE.get(theta)
 if cache is None:
  inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
  freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
  cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
 return cache


TILE_ENGINE = (r"""
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
""" + _NAMED_SYNC_BLOCK + r"""template <bool EXP>
__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
hs[0] = hs[1] = 0;
#pragma unroll
for (int g = 0; g < 8; ++g)
#pragma unroll
for (int k = 0; k < 2; ++k) {
float a = x[4 * g + 2 * k], b = x[4 * g + 2 * k + 1];
p[2 * g + k] = EXP ? pack_f16x2(exp2f(a), exp2f(b)) : pack_f16x2(a, b);
hs[k] = hadd2(hs[k], p[2 * g + k]);
}
}
template <bool EXP = true>
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
float sl, bool force, bool mask, int tbase, int lim0, int lim1, int lane) {
if (mask) {
const int c0 = tbase + 2 * (lane & 3);
#pragma unroll
for (int g = 0; g < 8; ++g)
#pragma unroll
for (int e = 0; e < 2; ++e) {
int tk = c0 + 8 * g + e;
if (tk > lim0) s[4 * g + e] = -CUDART_INF_F;
if (tk > lim1) s[4 * g + 2 + e] = -CUDART_INF_F;
}
}
#pragma unroll
for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
float a = fmaxf(fmaxf(s[2 * k], s[2 * k + 1]), fmaxf(s[4 + 2 * k], s[5 + 2 * k]));
float b = fmaxf(fmaxf(s[8 + 2 * k], s[9 + 2 * k]), fmaxf(s[12 + 2 * k], s[13 + 2 * k]));
float c = fmaxf(fmaxf(s[16 + 2 * k], s[17 + 2 * k]), fmaxf(s[20 + 2 * k], s[21 + 2 * k]));
float d = fmaxf(fmaxf(s[24 + 2 * k], s[25 + 2 * k]), fmaxf(s[28 + 2 * k], s[29 + 2 * k]));
mx[k] = fmaxf(fmaxf(a, b), fmaxf(c, d));
}
uint32_t hs[2];
exp_pack<EXP>(s, p, hs);
if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
float alpha[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -CUDART_INF_F;
const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
alpha[k] = exp2f(-d);
if (vis) has[k] = 1.f;
nb[k] -= d;
l[k] *= alpha[k];
#pragma unroll
for (int g = 0; g < 8; ++g) {
s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d;
o[4 * g + 2 * k] *= alpha[k]; o[4 * g + 2 * k + 1] *= alpha[k];
}
}
exp_pack<EXP>(s, p, hs);
}
#pragma unroll
for (int k = 0; k < 2; ++k) {
float2 f = sum_f16x2(hs[k]);
l[k] += f.x + f.y;
}
}
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
wg_commit();
}
""")


TC_DECODE_BLOCK = r"""
__device__ __forceinline__ void wgmma_e4m3_n8(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_n8_ss(float* d, uint64_t da, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ bool bar_red_or(int id, bool v) {
uint32_t r;
asm volatile("{\n.reg .pred pi, po;\nsetp.ne.b32 pi, %1, 0;\nbarrier.cta.red.or.pred po, %2, 128, pi;\n"
"selp.b32 %0, 1, 0, po;\n}\n" : "=r"(r) : "r"((int)v), "r"(id) : "memory");
return r != 0;
}
__device__ __forceinline__ void store_pt(uint32_t pt, const float* p, int warp, int lane) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int k = warp * 16 + (lane >> 2) + 8 * (i >> 1), c = 2 * (lane & 3) + (i & 1);
asm volatile("st.shared.b16 [%0], %1;" :: "r"(pt + c * 128 + (((k >> 3) ^ c) << 4) + (k & 7) * 2),
"h"(__half_as_ushort(__float2half_rn(p[i]))) : "memory");
}
}
__device__ __forceinline__ void store_pt8(uint32_t pt, const float* p, int warp, int lane) {
const int g = lane >> 2, s = 16 * warp + 4 * (g >> 1) + (g & 1);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const uint32_t two = __nv_cvt_float2_to_fp8x2(make_float2(p[2 * k], p[2 * k + 1]), __NV_SATFINITE, __NV_E4M3);
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int c = 2 * (lane & 3) + e, sl = s + 2 * k;
asm volatile("st.shared.u8 [%0], %1;" :: "r"(pt + c * 128 + (((sl >> 4) ^ c) << 4) + (sl & 15)),
"r"((two >> (8 * e)) & 0xff) : "memory");
}
}
}
constexpr float PSHIFT = 6.f;
template <bool EXP, bool F8 = false>
__device__ __forceinline__ bool softmax_swapab(const float* s, float* p, float* nb, float* l, float* o, float sl,
bool force, int lim, int tbase, uint32_t pt, float* red, int h,
int warp, int lane) {
float x[4];
bool big = force;
#pragma unroll
for (int i = 0; i < 4; ++i) {
x[i] = fmaf(s[i], sl, nb[i & 1]);
if (tbase + warp * 16 + (lane >> 2) + 8 * (i >> 1) > lim) x[i] = -CUDART_INF_F;
big |= x[i] > 8.f;
p[i] = EXP ? exp2f(x[i]) : x[i];
}
if (F8) store_pt8(pt, p, warp, lane); else store_pt(pt, p, warp, lane);
fence_async();
const bool slow = bar_red_or(1 + h, big);
if (slow) {
float mx[2];
#pragma unroll
for (int e = 0; e < 2; ++e) {
mx[e] = fmaxf(x[e], x[2 + e]);
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 4));
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 8));
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 16));
}
if (lane < 4) *reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = make_float2(mx[0], mx[1]);
named_sync(1 + h, 128);
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int c = 2 * (lane & 3) + e;
float m = fmaxf(fmaxf(red[c], red[8 + c]), fmaxf(red[16 + c], red[24 + c]));
const float sh = F8 ? PSHIFT : 0.f;
const float d = force ? m - sh : (m > 8.f ? m - sh : 0.f);
const float alpha = exp2f(-d);
nb[e] -= d;
l[e] *= alpha;
o[e] *= alpha; o[2 + e] *= alpha;
x[e] -= d; x[2 + e] -= d;
p[e] = EXP ? exp2f(x[e]) : x[e];
p[2 + e] = EXP ? exp2f(x[2 + e]) : x[2 + e];
}
if (F8) store_pt8(pt, p, warp, lane); else store_pt(pt, p, warp, lane);
fence_async();
named_sync(1 + h, 128);
}
l[0] += p[0] + p[2];
l[1] += p[1] + p[3];
return slow;
}
__device__ __forceinline__ void pv_swapab(float* o, uint32_t v_lo, uint32_t pt_lo) {
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) wgmma_f16_n8_ss(o, desc(v_lo + kk * 128), desc(pt_lo + kk * 2));
wg_commit();
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
__device__ __forceinline__ void vt_frag(uint32_t* a, uint32_t vst, int h, int warp, int lane) {
const int ri = lane & 7;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int key = 32 * kk + lane;
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vst + key * 128 + (((4 * h + warp) ^ ri) << 4)));
a[4 * kk] = prmt(r0, r1, 0x6420);
a[4 * kk + 1] = prmt(r0, r1, 0x7531);
a[4 * kk + 2] = prmt(r2, r3, 0x6420);
a[4 * kk + 3] = prmt(r2, r3, 0x7531);
}
}
__device__ __forceinline__ void wgmma_e4m3_n8_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void pv_swapab8(float* o, const uint32_t* a, uint32_t pt_lo) {
wg_fence();
wgmma_e4m3_n8_rs(o, a, desc(pt_lo));
wgmma_e4m3_n8_rs(o, a + 4, desc(pt_lo + 2));
wg_commit();
}
template <int HINT = 0>
__device__ __forceinline__ void write_partial_swapab(const float* o, const float* nb, const float* l, float vscale,
float* OP, float* LSE, int64_t rowbase, float* red, int h,
int warp, int lane, bool f8 = false, uint64_t pol = 0) {
float ls[2];
#pragma unroll
for (int e = 0; e < 2; ++e) {
ls[e] = l[e];
ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 4);
ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 8);
ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 16);
}
if (lane < 4) *reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = make_float2(ls[0], ls[1]);
named_sync(1 + h, 128);
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int c = 2 * (lane & 3) + e;
const float lt = red[c] + red[8 + c] + red[16 + c] + red[24 + c];
const int64_t row = rowbase + h * 8 + c;
const float inv = vscale / lt;
if (f8) {
st_f32x2<HINT>(OP + row * 64 + warp * 16 + 2 * (lane >> 2), o[e] * inv, o[2 + e] * inv, pol);
} else {
const int d = warp * 16 + (lane >> 2);
OP[row * 64 + d] = o[e] * inv;
OP[row * 64 + d + 8] = o[2 + e] * inv;
}
if (warp == 0 && lane < 4) st_f32<HINT>(LSE + row, log2f(lt) - nb[e], pol);
}
}
"""

HINT_ENGINE = r"""
__device__ __forceinline__ uint64_t policy_first() {
uint64_t p;
asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
return p;
}
__device__ __forceinline__ uint64_t policy_last() {
uint64_t p;
asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
return p;
}
template <int HINT>
__device__ __forceinline__ void st_f32(float* a, float x, uint64_t pol) {
if (HINT) asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(a), "f"(x), "l"(pol) : "memory");
else *a = x;
}
template <int HINT>
__device__ __forceinline__ void st_f32x2(float* a, float x, float y, uint64_t pol) {
if (HINT) asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" :: "l"(a), "f"(x), "f"(y), "l"(pol) : "memory");
else *reinterpret_cast<float2*>(a) = make_float2(x, y);
}
template <int HINT>
__device__ __forceinline__ void page_load_h(int* pages, const int* pt, int tbase, int end, int P, int lane, uint64_t pol) {
#pragma unroll
for (int j = 0; j < 2; ++j) {
int tk = tbase + lane + 32 * j;
pages[j] = -1;
if (tk < end) {
if (HINT >= 2) asm("ld.global.nc.L2::cache_hint.s32 %0, [%1], %2;" : "=r"(pages[j]) : "l"(pt + tk / P), "l"(pol));
else pages[j] = __ldg(pt + tk / P);
}
}
}
template <int PW, int HINT>
__device__ __forceinline__ void tile_load_h(uint8_t* st, const uint8_t* K, const uint8_t* V, const int* pages, int lane,
int pw, int tbase, int P, uint64_t* full, uint64_t pol) {
const int c = lane & 7;
int rows[2];
#pragma unroll
for (int j = 0; j < 2; ++j) rows[j] = pages[j] >= 0 ? pages[j] * P + (tbase + lane + 32 * j) % P : -1;
#pragma unroll
for (int jj = 0; jj < 16 / PW; ++jj) {
const int j = jj * PW + pw;
int r = (lane >> 3) + 4 * j;
int row = __shfl_sync(0xffffffff, (j >> 3) ? rows[1] : rows[0], r & 31);
bool ok = row >= 0;
int64_t off = ok ? (int64_t)row * 128 + c * 16 : 0;
uint32_t dst = smem_u32(st + r * 128 + ((c ^ (r & 7)) << 4));
if (HINT) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(dst), "l"(K + off), "r"(ok ? 16 : 0), "l"(pol) : "memory");
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(dst + 8192), "l"(V + off), "r"(ok ? 16 : 0), "l"(pol) : "memory");
} else {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(K + off), "r"(ok ? 16 : 0) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(V + off), "r"(ok ? 16 : 0) : "memory");
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(full)) : "memory");
}
"""

TC_VERIFY_TILE = (r"""
constexpr float RESC_TO = 0.f, RESC_AT = 8.f;
constexpr float LIN_TO_ = 4.0f, LIN_AT_ = 8.5f;
__device__ __forceinline__ uint64_t desc_il(uint32_t addr) {
return (uint64_t(32u) << 32) | ((addr & 0x3FFFF) >> 4) | (8u << 16);
}
""" + _PRMT_BLOCK + r"""__device__ __forceinline__ void pv_fp8_lo(float* o, const uint32_t* p, uint32_t v_lo) {
wg_fence();
wgmma_e4m3_n72_rs(o, p, (uint64_t(32u) << 32) | v_lo);
wgmma_e4m3_n72_rs(o, p + 4, (uint64_t(32u) << 32) | (v_lo + 16));
wg_commit();
}
__device__ __forceinline__ bool elect_one() {
uint32_t e;
asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(e));
return e != 0;
}
__device__ __forceinline__ void wgmma_e4m3_f16acc(uint32_t* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void qk16(uint32_t* s, uint32_t q_lo, uint32_t k_lo) {
wg_fence();
wgmma_e4m3_f16acc(s, desc(q_lo), desc(k_lo), 0);
wgmma_e4m3_f16acc(s, desc(q_lo + 2), desc(k_lo + 2), 1);
wg_commit();
}
__device__ __forceinline__ uint32_t h2pack(float x) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
return r;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
uint32_t r;
asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ uint32_t hsub2(uint32_t a, uint32_t b) {
uint32_t r;
asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ uint32_t hex2(uint32_t x) {
uint32_t r;
asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
__device__ __forceinline__ float hmax_lohi(uint32_t v) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
return fmaxf(f.x, f.y);
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t a, uint32_t b) {
uint32_t r;
asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\nmov.b32 %0, {lo, hi};\n}" : "=r"(r) : "r"(a), "r"(b));
return r;
}
template <bool LIN = false>
__device__ __forceinline__ void softmax_f16(uint32_t* s, uint32_t* p, float* nb, float* has, float* o,
uint32_t sl2, bool force, bool mask, int tbase, int hi, int lo0, int lo1, int lq) {
if (mask) {
const int c0 = tbase + lq;
#pragma unroll
for (int g = 0; g < 8; ++g)
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int tk = c0 + 8 * g, lo = k ? lo1 : lo0;
uint32_t v = s[2 * g + k];
if (tk > hi || tk <= lo) v = (v & 0xFFFF0000u) | 0xFC00u;
if (tk + 1 > hi || tk + 1 <= lo) v = (v & 0xFFFFu) | 0xFC000000u;
s[2 * g + k] = v;
}
}
if constexpr (LIN) {
const float slf = __low2float(*reinterpret_cast<const __half2*>(&sl2));
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const uint32_t a = hmax2(hmax2(hmax2(s[k], s[2 + k]), s[4 + k]), hmax2(hmax2(s[6 + k], s[8 + k]), s[10 + k]));
const uint32_t b = hmax2(s[12 + k], s[14 + k]);
mx[k] = fmaf(hmax_lohi(hmax2(a, b)), slf, nb[k]);
}
if (__any_sync(0xffffffff, force || mx[0] > LIN_AT_ || mx[1] > LIN_AT_)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -CUDART_INF_F;
const float d = (has[k] != 0.f ? mx[k] > LIN_AT_ : vis) ? mx[k] - LIN_TO_ : 0.f;
const float nbn = (__half2float(__float2half_rn(fmaf(8.f, nb[k] - d, 1592.f))) - 1592.f) * 0.125f;
const float alpha = exp2f(nbn - nb[k]);
if (vis) has[k] = 1.f;
nb[k] = nbn;
#pragma unroll
for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
}
}
const uint32_t a8 = h2pack(8.f * slf);
const uint32_t c2[2] = {h2pack(fmaf(8.f, nb[0], 1592.f)), h2pack(fmaf(8.f, nb[1], 1592.f))};
#pragma unroll
for (int j = 0; j < 16; ++j) s[j] = hmax2(hfma2(s[j], a8, c2[j & 1]), 0x66006600u);
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const uint32_t* x = s + 8 * kk;
p[4 * kk] = prmt(x[0], x[2], 0x6420);
p[4 * kk + 1] = prmt(x[1], x[3], 0x6420);
p[4 * kk + 2] = prmt(x[4], x[6], 0x6420);
p[4 * kk + 3] = prmt(x[5], x[7], 0x6420);
}
} else {
const uint32_t nb2[2] = {h2pack(nb[0]), h2pack(nb[1])};
#pragma unroll
for (int j = 0; j < 16; ++j) s[j] = hfma2(s[j], sl2, nb2[j & 1]);
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const uint32_t a = hmax2(hmax2(s[k], s[2 + k]), hmax2(s[4 + k], s[6 + k]));
const uint32_t b = hmax2(hmax2(s[8 + k], s[10 + k]), hmax2(s[12 + k], s[14 + k]));
mx[k] = hmax_lohi(hmax2(a, b));
}
if (__any_sync(0xffffffff, force || mx[0] > RESC_AT || mx[1] > RESC_AT)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -CUDART_INF_F;
const float d = (has[k] != 0.f ? mx[k] > RESC_AT : vis) ? mx[k] - RESC_TO : 0.f;
const float nbn = __half2float(__float2half_rn(nb[k] - d));
const float de = nb[k] - nbn;
const float alpha = exp2f(-de);
if (vis) has[k] = 1.f;
nb[k] = nbn;
const uint32_t d2 = h2pack(de);
#pragma unroll
for (int g = 0; g < 8; ++g) s[2 * g + k] = hsub2(s[2 * g + k], d2);
#pragma unroll
for (int g = 0; g < 9; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
}
}
#pragma unroll
for (int j = 0; j < 16; ++j) s[j] = hex2(s[j]);
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const uint32_t* x = s + 8 * kk;
p[4 * kk] = e4m3x4_h(x[0], x[2]);
p[4 * kk + 1] = e4m3x4_h(x[1], x[3]);
p[4 * kk + 2] = e4m3x4_h(x[4], x[6]);
p[4 * kk + 3] = e4m3x4_h(x[5], x[7]);
}
}
}
""" + _SOFTMAX_FP8_BLOCK)

VKERNEL = r"""
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
constexpr int VT_BYTES = 4608;
constexpr int STAGE_BYTES = 16384 + 2 * VT_BYTES;
constexpr int MAXSEG = 64;
template <int STAGES>
constexpr int vsmem_bytes() { return STAGES * STAGE_BYTES + 8192 + 3 * STAGES * 8 + 7 * (MAXSEG + 1) * 4 + 16 + 1024; }
template <int THREADS, int MINB>
constexpr int max_regs() { return (65536 / (MINB * THREADS) / 8 * 8) > 248 ? 248 : (65536 / (MINB * THREADS) / 8 * 8); }
__device__ __forceinline__ int warp_incl_scan(int x, int lane) {
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
int y = __shfl_up_sync(0xffffffff, x, o);
if (lane >= o) x += y;
}
return x;
}
TC_VERIFY_TILE_BLOCK
__device__ __forceinline__ void wgmma_e4m3_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void v_transpose_owned(uint32_t vs, uint32_t vt, int pw, int lane, uint32_t ready0) {
const int mi=lane>>3, ri=lane&7, t=lane&3, j=lane>>2;
const uint32_t srcbase=vs+4096*pw+128*(8*(mi&1)+ri);
const uint32_t dstbase=vt+256*pw+512*(j>>2)+32*(j&3)+4*t;
{
const uint32_t src=srcbase+(((0+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 0], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 16], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 1024], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 1040], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 128], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 144], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 1152], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 1168], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
{
const uint32_t src=srcbase+(((2+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 2048], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 2064], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 3072], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 3088], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 2176], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 2192], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 3200], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 3216], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
fence_async();
asm volatile("bar.arrive %0, 192;"::"r"(ready0):"memory");
{
const uint32_t src=srcbase+(((4+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 4608], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 4624], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 5632], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 5648], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 4736], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 4752], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 5760], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 5776], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
{
const uint32_t src=srcbase+(((6+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 6656], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 6672], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 7680], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 7696], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 6784], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 6800], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 7808], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 7824], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
}
__device__ __forceinline__ void v_transpose_head0(uint32_t vs, uint32_t vt, int pw, int lane, uint32_t ready0) {
const int mi=lane>>3, ri=lane&7, t=lane&3, j=lane>>2;
const uint32_t srcbase=vs+4096*pw+128*(8*(mi&1)+ri);
const uint32_t dstbase=vt+256*pw+512*(j>>2)+32*(j&3)+4*t;
{
const uint32_t src=srcbase+(((0+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 0], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 16], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 1024], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 1040], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 128], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 144], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 1152], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 1168], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
{
const uint32_t src=srcbase+(((2+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 2048], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 2064], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 3072], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 3088], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 2176], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 2192], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 3200], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 3216], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
fence_async();
asm volatile("bar.arrive %0, 192;"::"r"(ready0):"memory");
}
__device__ __forceinline__ void v_transpose_head1(uint32_t vs, uint32_t vt, int pw, int lane, uint32_t ready0) {
const int mi=lane>>3, ri=lane&7, t=lane&3, j=lane>>2;
const uint32_t srcbase=vs+4096*pw+128*(8*(mi&1)+ri);
const uint32_t dstbase=vt+256*pw+512*(j>>2)+32*(j&3)+4*t;
{
const uint32_t src=srcbase+(((4+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 4608], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 4624], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 5632], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 5648], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 4736], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 4752], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 5760], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 5776], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
{
const uint32_t src=srcbase+(((6+(mi>>1))^ri)<<4);
uint32_t r0[4],r1[4];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 0];" : "=r"(r0[0]),"=r"(r0[1]),"=r"(r0[2]),"=r"(r0[3]) : "r"(src));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4 + 2048];" : "=r"(r1[0]),"=r"(r1[1]),"=r"(r1[2]),"=r"(r1[3]) : "r"(src));
asm volatile("st.shared.b32 [%0 + 6656], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 6672], %1;" :: "r"(dstbase),"r"(prmt(r0[0],r0[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 7680], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 7696], %1;" :: "r"(dstbase),"r"(prmt(r0[2],r0[3],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 6784], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 6800], %1;" :: "r"(dstbase),"r"(prmt(r1[0],r1[1],0x7531)) : "memory");
asm volatile("st.shared.b32 [%0 + 7808], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x6420)) : "memory");
asm volatile("st.shared.b32 [%0 + 7824], %1;" :: "r"(dstbase),"r"(prmt(r1[2],r1[3],0x7531)) : "memory");
}
}
__device__ __forceinline__ void v_transpose(uint32_t vs, uint32_t vt, int h, int lane) {
const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
#pragma unroll
for (int c = 0; c < 4; c += 2)
#pragma unroll
for (int g = 0; g < 4; ++g) {
const int key = 16 * g + 8 * (mi & 1) + ri, chunk = c + (mi >> 1);
const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
for (int cc = 0; cc < 2; ++cc) {
const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
const int d = 16 * (c + cc) + 2 * j;
const uint32_t dst = vt + (((d >> 3) * 4 + g) << 7) + ((d & 7) << 4) + 4 * t;
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
}
}
}
template <int HINT>
__device__ __forceinline__ void write_partial_ones(const float* o, const float* nb, float vscale, float* OP, float* LSE,
int64_t rowbase, int L, int h, int warp, int lane, uint64_t pol) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float lk = o[32 + 2 * k];
int j = 2 * warp + k;
if (j >= L) continue;
int64_t row = rowbase + j * 16 + h * 8 + (lane >> 2);
float inv = lk > 0.f ? vscale / lk : 0.f;
float* dst = OP + row * 64 + 2 * (lane & 3);
#pragma unroll
for (int g = 0; g < 8; ++g)
st_f32x2<HINT>(dst + 8 * g, o[4 * g + 2 * k] * inv, o[4 * g + 2 * k + 1] * inv, pol);
if ((lane & 3) == 0) st_f32<HINT>(LSE + row, lk > 0.f ? log2f(lk) - nb[k] : -CUDART_INF_F, pol);
}
}
template<int HINT>
__device__ __forceinline__ void tile_gather_early(uint32_t d0,const uint8_t* kl,const uint8_t* vl,int row,uint32_t full,uint32_t vfull,uint64_t pol,uint32_t rowb){
uint32_t rows[8];
#pragma unroll
for(int j=0;j<8;++j)asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x31f, 0xffffffff;":"=r"(rows[j]):"r"(row),"r"(4*j));
#pragma unroll
for(int kv=0;kv<2;++kv){
#pragma unroll
for(int j=0;j<8;++j){
const uint8_t* ptr;
asm volatile("mad.wide.u32 %0, %1, %2, %3;":"=l"(ptr):"r"(rows[j]),"r"(rowb),"l"(kv?vl:kl));
const uint32_t dst=((j&1)?d0^64u:d0)+512*j+8192*kv;
if(HINT)asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"::"r"(dst),"l"(ptr),"l"(pol):"memory");
else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(ptr):"memory");
}
if(kv==0)asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(full):"memory"); else asm volatile("cp.async.commit_group;":::"memory");
}
}
template <int HINT>
__device__ __forceinline__ void tile_gather_ahead(uint32_t d0, const uint8_t* kl, const uint8_t* vl, int row, uint32_t full,
uint64_t pol, uint32_t rowb) {
#pragma unroll
for (int group = 0; group < 4; ++group) {
const uint8_t* kptr[2];
const uint8_t* vptr[2];
#pragma unroll
for (int j = 0; j < 2; ++j) {
uint32_t r;
asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x31f, 0xffffffff;" : "=r"(r) : "r"(row), "r"(4 * (2 * group + j)));
asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(kptr[j]) : "r"(r), "r"(rowb), "l"(kl));
asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(vptr[j]) : "r"(r), "r"(rowb), "l"(vl));
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
const int jj = 2 * group + j;
const uint8_t* ks = kptr[j];
const uint8_t* vs = vptr[j];
const uint32_t dst = ((jj & 1) ? d0 ^ 64u : d0) + 512 * jj;
if (HINT) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(ks), "l"(pol) : "memory");
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(vs), "l"(pol) : "memory");
} else {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(ks) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + 8192), "l"(vs) : "memory");
}
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full) : "memory");
}
template <int HINT>
__device__ __forceinline__ void tile_gather(uint32_t d0, const uint8_t* kl, const uint8_t* vl, int row, uint32_t full,
uint64_t pol, uint32_t rowb) {
#pragma unroll
for (int jj = 0; jj < 8; ++jj) {
uint32_t r;
asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x31f, 0xffffffff;" : "=r"(r) : "r"(row), "r"(4 * jj));
const uint8_t* ks;
const uint8_t* vs;
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ks) : "r"(r), "r"(rowb), "l"(kl));
asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(vs) : "r"(r), "r"(rowb), "l"(vl));
const uint32_t dst = ((jj & 1) ? d0 ^ 64u : d0) + 512 * jj;
if (HINT) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(ks), "l"(pol) : "memory");
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst + 8192), "l"(vs), "l"(pol) : "memory");
} else {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(ks) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + 8192), "l"(vs) : "memory");
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full) : "memory");
}
__device__ __forceinline__ void mbar_wait_a(uint32_t bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive_a(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ float ex2f(float x) {
float r;
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ void producer_stage_qkv(uint32_t scratch_s, const __nv_bfloat16* QKV, int bj, int pt = threadIdx.x - 256) {
const uint8_t* qkv_bytes = reinterpret_cast<const uint8_t*>(QKV);
#pragma unroll
for (int chunk = pt; chunk < 384; chunk += 64) {
const int off = 16 * chunk;
const uint8_t* src;
if (off < 2048) src = qkv_bytes + (int64_t)bj * 4608 + off;
else {
const int kv = off - 2048;
src = qkv_bytes + ((int64_t)(bj >> 3) * 8 + (kv >> 9)) * 4608 + 2048 + (kv & 511);
}
const int swizzle_row = off < 2048 ? ((off >> 7) & 7) : (((off - 2048) >> 9) & 7);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
:: "r"(scratch_s + (off ^ (swizzle_row << 4))), "l"(src) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ uint4 producer_shared4(uint32_t addr, int row) {
uint4 u;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
: "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "r"(addr ^ (row << 4)) : "memory");
return u;
}
#define QSF 5.4730064863875f
__device__ __forceinline__ float bq_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void bq_split4(const float* x, uint32_t& hi, uint32_t& lo) {
const float a = bq_bf16(x[0] * QSF), b = bq_bf16(x[1] * QSF), c = bq_bf16(x[2] * QSF), d = bq_bf16(x[3] * QSF);
hi = e4m3x4(a, b, c, d);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = e4m3x4(a - h01.x, b - h01.y, c - h23.x, d - h23.y);
}
__device__ __forceinline__ void wgmma_e4m3_f16acc_rs(uint32_t* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void qk16x(uint32_t* s, uint32_t q_lo, const uint32_t* ql, uint32_t k_lo) {
wg_fence();
wgmma_e4m3_f16acc(s, desc(q_lo), desc(k_lo), 0);
wgmma_e4m3_f16acc(s, desc(q_lo + 2), desc(k_lo + 2), 1);
wgmma_e4m3_f16acc_rs(s, ql, desc(k_lo));
wgmma_e4m3_f16acc_rs(s, ql + 4, desc(k_lo + 2));
wg_commit();
}
__device__ __forceinline__ void producer_staged_newkey(
uint32_t scratch_s, uint8_t* __restrict__ K, uint8_t* __restrict__ V,
const float* __restrict__ KS, const float* __restrict__ VS, float* __restrict__ OP,
float* __restrict__ LSE, const long long* __restrict__ CL,
float qk_scale, float eps, int batch, int h, int bj) {
constexpr int L = 8;
const int lane = threadIdx.x & 31, G = gridDim.x;
const int g = lane >> 2, t = lane & 3;
const float ks = KS[0], vscale = VS[0];
const float sl = qk_scale * ks * 1.4426950408889634f / QSF;
const int b = bj >> 3, j = bj & 7;
const long long cl = __ldg(CL + bj);
const uint32_t kr = scratch_s + 2048 + g * 512 + h * 128 + t * 32;
const uint32_t vr = kr + 256;
uint4 uk[2], uv[2];
float sk = 0.f;
#pragma unroll
for (int c = 0; c < 2; ++c) {
uk[c] = producer_shared4(kr + 16 * c, g);
uv[c] = producer_shared4(vr + 16 * c, g);
const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&uk[c]);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 k = __bfloat1622float2(x[e]);
sk += k.x * k.x + k.y * k.y;
}
}
sk += __shfl_xor_sync(0xffffffff, sk, 1);
sk += __shfl_xor_sync(0xffffffff, sk, 2);
const float ik = rsqrtf(sk / 64.f + eps), iv = 1.f / vscale;
uint32_t k8[4], v8[4];
#pragma unroll
for (int c = 0; c < 2; ++c) {
const __nv_bfloat162* hk = reinterpret_cast<const __nv_bfloat162*>(&uk[c]);
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv[c]);
#pragma unroll
for (int e = 0; e < 2; ++e) {
const float2 ka = __bfloat1622float2(hk[2 * e]), kb = __bfloat1622float2(hk[2 * e + 1]);
const float2 va = __bfloat1622float2(hv[2 * e]), vb = __bfloat1622float2(hv[2 * e + 1]);
k8[2 * c + e] = e4m3x4(ka.x * ik / ks, ka.y * ik / ks, kb.x * ik / ks, kb.y * ik / ks);
v8[2 * c + e] = e4m3x4(va.x * iv, va.y * iv, vb.x * iv, vb.y * iv);
}
}
named_sync(3, 64);
if (g == j) {
*reinterpret_cast<uint4*>(K + cl * 128 + h * 64 + t * 16) = make_uint4(k8[0], k8[1], k8[2], k8[3]);
*reinterpret_cast<uint4*>(V + cl * 128 + h * 64 + t * 16) = make_uint4(v8[0], v8[1], v8[2], v8[3]);
}
const uint32_t pv_s = scratch_s + 6144 + h * 1024;
const uint32_t vp = (pv_s + g * 128 + t * 16) ^ (g << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
:: "r"(vp), "r"(v8[0]), "r"(v8[1]), "r"(v8[2]), "r"(v8[3]) : "memory");
uint32_t kh16[8];
#pragma unroll
for (int e = 0; e < 8; ++e) {
const __half2_raw kh = __nv_cvt_fp8x2_to_halfraw2((uint16_t)(k8[e >> 1] >> (16 * (e & 1))), __NV_E4M3);
kh16[e] = (uint32_t)kh.x | ((uint32_t)kh.y << 16);
}
const uint32_t kc_s = scratch_s + 2048 + h * 1024;
#pragma unroll
for (int c = 0; c < 2; ++c) {
const uint32_t addr = (kc_s + g * 128 + t * 32 + c * 16) ^ (g << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
:: "r"(addr), "r"(kh16[4*c]), "r"(kh16[4*c+1]), "r"(kh16[4*c+2]), "r"(kh16[4*c+3])
: "memory");
}
const uint32_t qc_s = scratch_s + h * 1024;
const uint32_t qr = qc_s + g * 128 + t * 32;
uint4 uq[2];
float sq = 0.f;
#pragma unroll
for (int c = 0; c < 2; ++c) {
uq[c] = producer_shared4(qr + 16 * c, g);
const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&uq[c]);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 q = __bfloat1622float2(x[e]);
sq += q.x * q.x + q.y * q.y;
}
}
sq += __shfl_xor_sync(0xffffffff, sq, 1);
sq += __shfl_xor_sync(0xffffffff, sq, 2);
const float iq = rsqrtf(sq / 64.f + eps);
#pragma unroll
for (int c = 0; c < 2; ++c) {
const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&uq[c]);
uint32_t qh16[4];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 q = __bfloat1622float2(x[e]);
const __half2 qh = __floats2half2_rn(bq_bf16(q.x * iq * QSF), bq_bf16(q.y * iq * QSF));
qh16[e] = *reinterpret_cast<const uint32_t*>(&qh);
}
const uint32_t addr = (qr + c * 16) ^ (g << 4);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
:: "r"(addr), "r"(qh16[0]), "r"(qh16[1]), "r"(qh16[2]), "r"(qh16[3]) : "memory");
}
__syncwarp();
float sc0 = 0.f, sc1 = 0.f, sc2 = 0.f, sc3 = 0.f;
#pragma unroll
for (int kc = 0; kc < 4; ++kc) {
const int off = g * 128 + kc * 32 + t * 8;
const uint32_t qa = (qc_s + off) ^ (g << 4), ka = (kc_s + off) ^ (g << 4);
uint32_t qlo, qhi, klo, khi;
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(qlo), "=r"(qhi) : "r"(qa) : "memory");
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(klo), "=r"(khi) : "r"(ka) : "memory");
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
: "+f"(sc0), "+f"(sc1), "+f"(sc2), "+f"(sc3) : "r"(qlo), "r"(qhi), "r"(klo), "r"(khi));
}
const float s0 = 2 * t <= j ? sc0 * sl : -CUDART_INF_F;
const float s1 = 2 * t + 1 <= j ? sc1 * sl : -CUDART_INF_F;
float mx = fmaxf(s0, s1);
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
const float pr0 = ex2f(s0 - mx), pr1 = ex2f(s1 - mx);
float den = pr0 + pr1;
den += __shfl_xor_sync(0xffffffff, den, 1);
den += __shfl_xor_sync(0xffffffff, den, 2);
#pragma unroll 1
for (int hp = 0; hp < 4; ++hp) {
const int hq = (lane >> 4) + 2 * hp;
const float den_h = __shfl_sync(0xffffffff, den, 4 * hq);
const float mx_h = __shfl_sync(0xffffffff, mx, 4 * hq);
const float inv = vscale / den_h;
const int dim = 4 * (lane & 15);
float ox = 0.f, oy = 0.f, oz = 0.f, ow = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float pk = __shfl_sync(0xffffffff, (k & 1) ? pr1 : pr0, 4 * hq + (k >> 1));
const uint32_t addr = (pv_s + k * 128 + dim) ^ (k << 4);
uint32_t packed;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packed) : "r"(addr) : "memory");
const __half2_raw va = __nv_cvt_fp8x2_to_halfraw2((uint16_t)packed, __NV_E4M3);
const __half2_raw vb = __nv_cvt_fp8x2_to_halfraw2((uint16_t)(packed >> 16), __NV_E4M3);
const float2 a = __half22float2(__half2(va)), b2 = __half22float2(__half2(vb));
ox += pk * a.x; oy += pk * a.y; oz += pk * b2.x; ow += pk * b2.y;
}
const int64_t row = ((int64_t)(G + batch + b) * L + j) * 16 + h * 8 + hq;
*reinterpret_cast<float4*>(OP + row * 64 + dim) = make_float4(ox * inv, oy * inv, oz * inv, ow * inv);
if ((lane & 15) == 0) LSE[row] = mx_h + log2f(den_h);
}
}
template <int STAGES, int MINB, int PW, int LAG, bool P1, bool WIN, int HINT, bool EARLY=false, bool LIN=false>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((max_regs<256 + 32 * PW, MINB>())) tcv_attn(
const __nv_bfloat16* __restrict__ QKV, uint8_t* __restrict__ K, uint8_t* __restrict__ V,
const int* __restrict__ PT, const int* __restrict__ SEQ, const float* __restrict__ KS, const float* __restrict__ VS,
const float* __restrict__ INV, float* __restrict__ OP, float* __restrict__ LSE, long long* __restrict__ DBG,
float qk_scale, float eps, int pt_stride, int batch, int page, int win, long long kpol, int rowb, const int* __restrict__ TBL,
const long long* __restrict__ CL, int chg) {
constexpr int L = 8;
const int P = P1 ? 1 : page;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
uint8_t* ring = smem;
uint8_t* qtile = smem + STAGES * STAGE_BYTES;
uint64_t* full = reinterpret_cast<uint64_t*>(qtile + 8192);
uint64_t* ready = full + STAGES;
uint64_t* empty = ready + STAGES;
int* seg_b = reinterpret_cast<int*>(empty + STAGES);
int* seg_lo = seg_b + MAXSEG + 1;
int* seg_hi = seg_lo + MAXSEG + 1;
int* seg_t0 = seg_hi + MAXSEG + 1;
int* seg_row = seg_t0 + MAXSEG + 1;
int* seg_len = seg_row + MAXSEG + 1;
int* seg_n = seg_len + MAXSEG + 1;
uint64_t* vfull=reinterpret_cast<uint64_t*>(seg_n+2);
uint64_t* jobdone = vfull + STAGES * PW;
if (threadIdx.x >= 256) {
const int64_t n = (int64_t)batch * pt_stride, per = (n + gridDim.x - 1) / gridDim.x;
const int64_t s0 = (int64_t)blockIdx.x * per, s1 = min(n, s0 + per);
const uintptr_t a1 = reinterpret_cast<uintptr_t>(PT + s1);
for (uintptr_t a = (reinterpret_cast<uintptr_t>(PT + s0) & ~uintptr_t(127)) + 128 * (threadIdx.x - 256); a < a1; a += 128 * 32 * PW)
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
if (threadIdx.x < 32) {
const int lane = threadIdx.x;
const int G = gridDim.x, g = blockIdx.x;
const int l0 = lane < batch ? SEQ[lane] : 0, l1 = lane + 32 < batch ? SEQ[lane + 32] : 0;
const int n0 = WIN ? min(l0, win - 1) : l0, n1 = WIN ? min(l1, win - 1) : l1;
int i0 = warp_incl_scan(n0, lane);
const int t0 = __shfl_sync(0xffffffff, i0, 31);
int i1 = warp_incl_scan(n1, lane) + t0;
const int raw_total = __shfl_sync(0xffffffff, i1, 31);
const int padk = (!WIN && raw_total >= 16 * G * 64) ? chg : 0;
const int total = raw_total + padk * batch;
const int T = (total + 63) >> 6;
int lo, hi;
if (T < 2 * G) {
const int w = max(((total + G - 1) / G + 63) / 64 * 64, 64);
lo = g * w; hi = min(lo + w, total);
} else {
lo = min((int)(((long long)T * TBL[g]) >> 16) << 6, total);
hi = min((int)(((long long)T * TBL[g + 1]) >> 16) << 6, total);
}
const int b0 = i0 - n0 + padk * lane, b1 = i1 - n1 + padk * (lane + 32);
int s0 = max(lo, b0) - b0, e0 = min(hi, b0 + n0) - b0;
int s1 = max(lo, b1) - b1, e1 = min(hi, b1 + n1) - b1;
const bool v0 = e0 > s0, v1 = e1 > s1;
const unsigned m0 = __ballot_sync(0xffffffff, v0), m1 = __ballot_sync(0xffffffff, v1);
const unsigned lt = (1u << lane) - 1;
int k0 = __popc(m0 & lt), k1 = __popc(m0) + __popc(m1 & lt);
int c0 = v0 ? (e0 - s0 + 63) >> 6 : 0, c1 = v1 ? (e1 - s1 + 63) >> 6 : 0;
int x0 = warp_incl_scan(c0, lane);
const int tt0 = __shfl_sync(0xffffffff, x0, 31);
int x1 = warp_incl_scan(c1, lane) + tt0;
if (v0) { seg_b[k0] = lane; seg_lo[k0] = s0 + l0 - n0; seg_hi[k0] = e0 + l0 - n0; seg_t0[k0] = x0 - c0; seg_row[k0] = g + lane; seg_len[k0] = l0; }
if (v1) { seg_b[k1] = lane + 32; seg_lo[k1] = s1 + l1 - n1; seg_hi[k1] = e1 + l1 - n1; seg_t0[k1] = x1 - c1; seg_row[k1] = g + lane + 32; seg_len[k1] = l1; }
if (lane == 31) {
const int ns = __popc(m0) + __popc(m1);
seg_t0[ns] = x1;
seg_n[0] = ns;
}
if (lane == 0)
for (int i = 0; i < STAGES; ++i) { mbar_init(&full[i], 32 * PW); mbar_init(&ready[i], PW); mbar_init(&empty[i], 2);  }
if (lane == 0) mbar_init(jobdone, 2);
}
__syncthreads();
const int nseg = seg_n[0];
if (nseg == 0) {
if constexpr (!WIN) {
static_assert(STAGES == 4, "new-key scratch reserves the fourth stage");
if (threadIdx.x >= 256 && blockIdx.x < batch * L) {
asm volatile("griddepcontrol.wait;" ::: "memory");
const uint32_t scratch_s = smem_u32(ring) + 3 * STAGE_BYTES;
for (int bj = blockIdx.x; bj < batch * L; bj += gridDim.x) {
producer_stage_qkv(scratch_s, QKV, bj);
asm volatile("cp.async.wait_group 0;" ::: "memory");
named_sync(3, 64);
producer_staged_newkey(scratch_s, K, V, KS, VS, OP, LSE, CL, qk_scale, eps, batch,
(threadIdx.x - 256) >> 5, bj);
named_sync(3, 64);
}
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
return;
}
const int ntiles = seg_t0[nseg];
if (threadIdx.x >= 256) {
static_assert(PW == 2, "the producer gather covers 32 rows per warp");
const int lane = threadIdx.x & 31, pw = (threadIdx.x - 256) >> 5;
const uint32_t ring_s = smem_u32(ring), bar_s = smem_u32(full);
const uint32_t vb_s=smem_u32(vfull)+8*STAGES*pw;
const int q = lane & 3, c = lane >> 2;
const uint8_t* kl = K + 16 * c;
const uint8_t* vl = V + 16 * c;
const uint32_t d0 = ring_s + 4096 * pw + 128 * q + ((c ^ q) << 4);
int kc = -1, nxt = 0, tb = 0, hi = 0;
const int* ptb = PT;
auto fetch = [&](int f, int& lo) {
int pg = 0;
lo = 0;
if (f < ntiles) {
tb += 64;
if (f == nxt) {
++kc;
nxt = seg_t0[kc + 1];
tb = seg_lo[kc];
hi = seg_hi[kc] - 1;
ptb = PT + (int64_t)seg_b[kc] * pt_stride;
}
const int tk = min(tb + 32 * pw + lane, hi);
pg = __ldg(ptb + tk / P);
lo = tk % P;
}
return pg;
};
int la, lb, lc;
int pa = fetch(0, la);
int pb = fetch(1, lb);
uint32_t ls = 0, lph = 0, ts = 0, tph = 0;
const bool owns_newkey = !WIN && blockIdx.x < batch * L;
const int initial_published = owns_newkey && !EARLY ? min(ntiles, 3) : 0;
if constexpr (!WIN) {
static_assert(STAGES == 4, "new-key scratch reserves the fourth stage");
if (owns_newkey && !EARLY) {
const uint32_t scratch_s = ring_s + 3 * STAGE_BYTES;
#pragma unroll 1
for (int i = 0; i < initial_published; ++i) {
const int pc = fetch(i + 2, lc);
mbar_wait_a(bar_s + 16 * STAGES + 8 * ls, lph ^ 1);
if constexpr (EARLY) tile_gather_early<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, vb_s+8*ls, (uint64_t)kpol, rowb); else if constexpr(P1 && !WIN) tile_gather_ahead<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb); else tile_gather<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb);
pa = pb; la = lb;
pb = pc; lb = lc;
if (++ls == STAGES) { ls = 0; lph ^= 1; }
if (i == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
producer_stage_qkv(scratch_s, QKV, blockIdx.x);
}
}
#pragma unroll 1
for (int i = 0; i < initial_published; ++i) {
if constexpr(EARLY) {
if(i==0) {
if(initial_published==3) asm volatile("cp.async.wait_group 3;":::"memory");
else if(initial_published==2) asm volatile("cp.async.wait_group 2;":::"memory");
else asm volatile("cp.async.wait_group 1;":::"memory");
} else if(i==1 && initial_published==3) asm volatile("cp.async.wait_group 1;":::"memory");
else asm volatile("cp.async.wait_group 0;":::"memory");
} else mbar_wait_a((EARLY ? vb_s : bar_s) + 8 * ts, tph);
const uint32_t vs = ring_s + ts * STAGE_BYTES + 8192;
if constexpr(EARLY) v_transpose_owned(vs, vs + 8192, pw, lane, 4+ts); else v_transpose(vs, vs + 8192 + pw * VT_BYTES, pw, lane);
fence_async();
if constexpr(EARLY)asm volatile("bar.arrive %0, 192;"::"r"(8+ts):"memory");
else { __syncwarp(); if(lane==0)mbar_arrive_a(bar_s+8*STAGES+8*ts); }
if (++ts == STAGES) { ts = 0; tph ^= 1; }
}
for (int bj = blockIdx.x; bj < batch * L; bj += gridDim.x) {
if (bj != blockIdx.x) producer_stage_qkv(scratch_s, QKV, bj);
asm volatile("cp.async.wait_group 0;" ::: "memory");
named_sync(3, 64);
producer_staged_newkey(scratch_s, K, V, KS, VS, OP, LSE, CL, qk_scale, eps, batch, pw, bj);
named_sync(3, 64);
}
}
}
const int transpose_begin = LAG + initial_published;
#pragma unroll 1
for (int i = initial_published; i < ntiles + LAG; ++i) {
if constexpr(EARLY) if(i>=transpose_begin) {
if (owns_newkey && i == transpose_begin + 3) mbar_wait_a(smem_u32(jobdone), 0);
const int pend = min(LAG - 1, ntiles - 1 - i + LAG);
if (pend >= 2) asm volatile("cp.async.wait_group 2;":::"memory");
else if (pend == 1) asm volatile("cp.async.wait_group 1;":::"memory");
else asm volatile("cp.async.wait_group 0;":::"memory");
const uint32_t vs=ring_s+ts*STAGE_BYTES+8192;
v_transpose_head0(vs,vs+8192,pw,lane,4+ts);
}
if (i < ntiles) {
const int pc = fetch(i + 2, lc);
mbar_wait_a(bar_s + 16 * STAGES + 8 * ls, lph ^ 1);
if constexpr (EARLY) tile_gather_early<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, vb_s+8*ls, (uint64_t)kpol, rowb); else if constexpr(P1 && !WIN) tile_gather_ahead<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb); else tile_gather<HINT>(d0 + ls * STAGE_BYTES, kl, vl, pa * P + la, bar_s + 8 * ls, (uint64_t)kpol, rowb);
pa = pb; la = lb;
pb = pc; lb = lc;
if (++ls == STAGES) { ls = 0; lph ^= 1; }
if (i == 0) asm volatile("" ::: "memory");
}
if (i >= transpose_begin) {
if constexpr(!EARLY)mbar_wait_a(bar_s + 8 * ts, tph);
const uint32_t vs = ring_s + ts * STAGE_BYTES + 8192;
if constexpr(EARLY) v_transpose_head1(vs, vs + 8192, pw, lane, 4+ts); else v_transpose(vs, vs + 8192 + pw * VT_BYTES, pw, lane);
fence_async();
if constexpr(EARLY)asm volatile("bar.arrive %0, 192;"::"r"(8+ts):"memory");
else { __syncwarp(); if(lane==0)mbar_arrive_a(bar_s+8*STAGES+8*ts); }
if (++ts == STAGES) { ts = 0; tph ^= 1; }
}
}
} else {
const int h = __shfl_sync(0xffffffff, threadIdx.x >> 7, 0), t = threadIdx.x & 127;
const int warp = __shfl_sync(0xffffffff, t >> 5, 0), lane = t & 31, lq = 2 * (lane & 3);
const float sl = qk_scale * KS[0] * 1.4426950408889634f / QSF;
const float vscale = VS[0];
const uint32_t ring_s = smem_u32(ring), bar_s = smem_u32(full);
const uint32_t q_lo = desc_lo(smem_u32(qtile) + h * 64), k_lo = desc_lo(ring_s + h * 64);
const uint32_t v_lo = (((ring_s + 16384 + h * VT_BYTES) & 0x3FFFF) >> 4) | (8u << 16);
#pragma unroll 1
for (int x = 0; x < STAGES; ++x)
if (!(EARLY && !WIN && x == 3 && h == 0 && blockIdx.x < batch * L)) asm volatile("st.shared.b32 [%0], %1;" :: "r"(ring_s + x * STAGE_BYTES + 16384 + h * VT_BYTES + 4096 + 4 * t),
"r"(0x38383838u) : "memory");
float o[36], nb[2], has[2];
uint32_t s16[16], p[8], ql[8];
const uint32_t sl2 = h2pack(sl);
int i = 0;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if constexpr(EARLY && !WIN) if (warp == 0 && blockIdx.x < batch * L) {
const uint32_t scratch_s = ring_s + 3 * STAGE_BYTES + 16384;
producer_stage_qkv(scratch_s, QKV, blockIdx.x, h * 32 + lane);
asm volatile("cp.async.wait_group 0;" ::: "memory");
named_sync(3, 64);
producer_staged_newkey(scratch_s, K, V, KS, VS, OP, LSE, CL, qk_scale, eps, batch, h, blockIdx.x);
named_sync(3, 64);
asm volatile("st.shared.v2.b32 [%0], {%1, %1};" :: "r"(ring_s + 3 * STAGE_BYTES + 16384 + 4096 + 8 * (h * 32 + lane)), "r"(0x38383838u) : "memory");
fence_async();
if (lane == 0) mbar_arrive_a(smem_u32(jobdone));
}
const int nsu = __shfl_sync(0xffffffff, nseg, 0);
for (int k = 0; k < nsu; ++k) {
const int b = seg_b[k], lo = __shfl_sync(0xffffffff, seg_lo[k], 0), hi = __shfl_sync(0xffffffff, seg_hi[k], 0);
const int n = __shfl_sync(0xffffffff, seg_len[k], 0);
{
const int r = t >> 1, half = t & 1;
const uint4* src = reinterpret_cast<const uint4*>(QKV + ((int64_t)b * L + (r >> 3)) * 2304 + (h * 8 + (r & 7)) * 64 + half * 32);
float f[32];
float ss = 0.f;
#pragma unroll
for (int c = 0; c < 4; ++c) {
uint4 u = src[c];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
for (int e = 0; e < 4; ++e) {
float2 x = __bfloat1622float2(hv[e]);
f[8 * c + 2 * e] = x.x;
f[8 * c + 2 * e + 1] = x.y;
ss += x.x * x.x + x.y * x.y;
}
}
ss += __shfl_xor_sync(0xffffffff, ss, 1);
const float inv = rsqrtf(ss / 64.f + eps);
#pragma unroll
for (int e = 0; e < 32; ++e) f[e] *= inv;
if (WIN) {
const float pos = (float)(n + (r >> 3));
#pragma unroll
for (int j = 0; j < 16; ++j) {
const float ang = pos * __ldg(INV + half * 16 + j);
const float kk = rintf(ang * 0.15915494309189535f);
const float red = fmaf(kk, 1.7484555314695172e-7f, fmaf(-kk, 6.2831854820251465f, ang));
const float sn = __sinf(red), cs = __cosf(red);
const float ev = f[2 * j], od = f[2 * j + 1];
f[2 * j] = ev * cs - od * sn;
f[2 * j + 1] = ev * sn + od * cs;
}
}
uint32_t wh[8], wl[8];
#pragma unroll
for (int e = 0; e < 8; ++e) bq_split4(f + 4 * e, wh[e], wl[e]);
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int ci = 2 * half + c;
*reinterpret_cast<uint4*>(qtile + r * 128 + (((4 * h + ci) ^ (r & 7)) << 4)) = make_uint4(wl[4 * c], wl[4 * c + 1], wl[4 * c + 2], wl[4 * c + 3]);
}
named_sync(1 + h, 128);
#pragma unroll
for (int v = 0; v < 8; ++v) {
const int rr = 16 * warp + (lane >> 2) + 8 * (v & 1), kb = 32 * (v >> 2) + 4 * (lane & 3) + 16 * ((v >> 1) & 1);
ql[v] = *reinterpret_cast<const uint32_t*>(qtile + rr * 128 + (((4 * h + (kb >> 4)) ^ (rr & 7)) << 4) + (kb & 15));
}
named_sync(1 + h, 128);
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int ci = 2 * half + c;
*reinterpret_cast<uint4*>(qtile + r * 128 + (((4 * h + ci) ^ (r & 7)) << 4)) = make_uint4(wh[4 * c], wh[4 * c + 1], wh[4 * c + 2], wh[4 * c + 3]);
}
}
fence_async();
named_sync(1 + h, 128);
#pragma unroll
for (int e = 0; e < 36; ++e) o[e] = 0.f;
nb[0] = nb[1] = has[0] = has[1] = 0.f;
const int lo0 = WIN ? n - win + 2 * warp : -1, lo1 = WIN ? n - win + 2 * warp + 1 : -1;
const uint32_t uq = __shfl_sync(0xffffffff, q_lo, 0), uk = __shfl_sync(0xffffffff, k_lo, 0);
const uint32_t uv = __shfl_sync(0xffffffff, v_lo, 0), ub = __shfl_sync(0xffffffff, bar_s, 0);
const int i0 = __shfl_sync(0xffffffff, i, 0), iend = __shfl_sync(0xffffffff, seg_t0[k + 1], 0);
const int mlim = __shfl_sync(0xffffffff, (hi - lo) & 63 ? iend - 1 : iend, 0);
const int wd = n - win + 7 - lo, wlim = wd < 0 ? i0 - 1 : i0 + wd / 64;
uint32_t bq = 4 + 4 * h;
asm volatile("" : "+r"(bq));
const bool arr = t == 0;
for (i = i0; i < iend; ++i) {
uint32_t stage = (uint32_t)i % STAGES;
asm volatile("" : "+r"(stage));
const uint32_t phase = (uint32_t)i / STAGES, so = stage * (STAGE_BYTES >> 4);
const uint32_t bar = ub + 8 * stage;
mbar_wait_a(bar, phase);
qk16x(s16, uq, ql, uk + so);
wg_wait<0>();
const bool mask = i >= mlim || (WIN && i <= wlim);
softmax_f16<LIN>(s16, p, nb, has, o, sl2, i == i0 || mask, mask, lo + 64 * (i - i0), hi - 1, lo0, lo1, lq);
if constexpr(EARLY)asm volatile("bar.sync %0, 192;"::"r"(bq+stage):"memory"); else mbar_wait_a(bar + 8 * STAGES, phase);
pv_fp8_lo(o, p, uv + so);
wg_wait<0>();
if (arr) mbar_arrive_a(bar + 16 * STAGES);
}
write_partial_ones<HINT>(o, nb, vscale, OP, LSE, (int64_t)seg_row[k] * L * 16, L, h, warp, lane, policy_last());
named_sync(1 + h, 128);
}
asm volatile("" :: "r"(h));
}
}
template <int STAGES, int MINB, int PW, int LAG, bool P1, bool WIN, int HINT>
void vlaunch(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks,
torch::Tensor vs, torch::Tensor inv, torch::Tensor op, torch::Tensor lse, torch::Tensor dbg, double qk_scale, double eps,
int64_t gx, int64_t page, int64_t win, int64_t pol, torch::Tensor tbl, torch::Tensor cl, int64_t chg) {
constexpr int SMEM = vsmem_bytes<STAGES>();
auto kern = tcv_attn<STAGES, MINB, PW, LAG, P1, WIN, HINT, false, !WIN>;
if constexpr(P1 && !WIN) if(seq.size(0)>=8)kern=tcv_attn<STAGES,MINB,PW,LAG,P1,WIN,HINT,true,true>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)gx);
cfg.blockDim = dim3(256 + 32 * PW);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = g_pdl ? 1 : 0;
cudaLaunchKernelEx(&cfg, kern,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()), k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(),
pt.data_ptr<int>(), seq.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), inv.data_ptr<float>(),
op.data_ptr<float>(), lse.data_ptr<float>(), dbg.numel() ? reinterpret_cast<long long*>(dbg.data_ptr<int64_t>()) : nullptr, (float)qk_scale,
(float)eps, (int)pt.stride(0), (int)seq.size(0), (int)page, (int)win, (long long)pol, 128, tbl.data_ptr<int>(),
reinterpret_cast<const long long*>(cl.data_ptr<int64_t>()), (int)chg);
}
#define VARGS qkv, k, v, pt, seq, ks, vs, inv, op, lse, dbg, qk_scale, eps, gx, page, win, pol, tbl, cl, chg
template <int STAGES, int MINB, int PW, int LAG, int HINT>
void vdispatch(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks,
torch::Tensor vs, torch::Tensor inv, torch::Tensor op, torch::Tensor lse, torch::Tensor dbg, double qk_scale, double eps,
int64_t gx, int64_t page, int64_t win, int64_t pol, torch::Tensor tbl, torch::Tensor cl, int64_t chg) {
if (win && page == 1) vlaunch<STAGES, MINB, PW, LAG, true, true, HINT>(VARGS);
else if (win) vlaunch<STAGES, MINB, PW, LAG, false, true, HINT>(VARGS);
else if (page == 1) vlaunch<STAGES, MINB, PW, LAG, true, false, HINT>(VARGS);
else vlaunch<STAGES, MINB, PW, LAG, false, false, HINT>(VARGS);
}
__global__ void l2_policy_probe(long long* out) { *out = (long long)policy_first(); }
int64_t tcv_l2_policy() {
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
long long* d = nullptr;
long long h = 0;
cudaMalloc(&d, sizeof(long long));
l2_policy_probe<<<1, 1, 0, stream>>>(d);
cudaMemcpyAsync(&h, d, sizeof(long long), cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);
cudaFree(d);
return h;
}
template <int STAGES, int MINB, int PW, int LAG>
int64_t vresidency() {
constexpr int SMEM = vsmem_bytes<STAGES>();
auto kern = tcv_attn<STAGES, MINB, PW, LAG, true, false, 0, false, true>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
int n = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 256 + 32 * PW, SMEM);
return n;
}
""".replace("TC_VERIFY_TILE_BLOCK", TC_VERIFY_TILE)


VVARIANT = (4, 2, 2, 3)  # STAGES, CTAs per SM, producer warps, transpose lag
VHINTS = (0, 1)  # L2 policy arms compiled into the extension (2 measured no better than 1)
VHINT = 1


def _v_module():
 regs = "{" + ", ".join(f"%{i}" for i in range(32)) + "}"
 cons = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 engine = TILE_ENGINE.replace("{QREGS}", regs).replace("QCONS", cons)
 oregs = "{" + ", ".join(f"%{i}" for i in range(36)) + "}"
 ocons = ", ".join(f'"+f"(d[{i}])' for i in range(36))
 kernel = VKERNEL.replace("{QREGS}", regs).replace("QCONS", cons).replace("{OREGS}", oregs).replace("OCONS", ocons)
 sig = ("(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor seq, "
 "torch::Tensor ks, torch::Tensor vs, torch::Tensor inv, torch::Tensor op, torch::Tensor lse, "
 "torch::Tensor dbg, double qk_scale, double eps, int64_t gx, int64_t page, int64_t win, int64_t hint, int64_t pol, "
 "torch::Tensor tbl, torch::Tensor cl, int64_t chg)")
 args = ", ".join(map(str, VVARIANT))
 return _unit(
 name="okc_attention_tcv_v61x",
 cpp_sources=f"void tcv_attn{sig};\nint64_t tcv_residency();\nint64_t tcv_l2_policy();\nvoid set_pdl(bool on);",
 cuda_sources=engine + HINT_ENGINE + kernel + f"void tcv_attn{sig} {{ "
 + " else ".join(f"if (hint == {x}) vdispatch<{args}, {x}>(qkv, k, v, pt, seq, ks, vs, inv, op, lse, dbg, "
 "qk_scale, eps, gx, page, win, pol, tbl, cl, chg);" for x in VHINTS) + " }\n"
 f"int64_t tcv_residency() {{ return vresidency<{args}>(); }}",
 functions=["tcv_attn", "tcv_residency", "tcv_l2_policy", "set_pdl"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )


_V_G = {}
V_CHG = 256  # virtual keys charged to each request start on large full calls
V_SHARES = None  # uniform stream-K split once the request-start charge carries the boundary cost
V_SHARES32 = None
_V_T = {}


def _v_table(device, g, batch=16):
 shares = V_SHARES if batch <= 24 else V_SHARES32
 key = (device, g, id(shares))
 if key not in _V_T:
  sh = torch.tensor(shares, dtype=torch.float64) if shares is not None and len(shares) == g else torch.ones(g, dtype=torch.float64)
  pre = torch.cat([torch.zeros(1, dtype=torch.float64), sh.cumsum(0) / sh.sum()])
  _V_T[key] = (pre * 65536).round().to(torch.int32).to(device)
 return _V_T[key]
_NO_STAMPS = torch.empty(0, dtype=torch.int64, device="cuda")
_M_STAMPS = _NO_STAMPS


def _v_grid(device):
 if device not in _V_G:
  _V_G[device] = torch.cuda.get_device_properties(device).multi_processor_count * _V.tcv_residency()
 return _V_G[device]


def _merge_heads(cnt):
 return 16 if cnt <= 16 else 4 if cnt <= 64 else 1


@triton.jit
def _gt(x):
 return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [x], dtype=tl.int64, is_pure=False, pack=1)


@triton.jit
def _vmerge(o_part, lse_part, seq_lens, qkv, cache_loc, k_cache, v_cache, k_scale_ptr, v_scale_ptr, cos_sin, out,
sl0, eps, G, tbl, mdbg, BATCH: tl.constexpr, BP: tl.constexpr, WIN: tl.constexpr, SC: tl.constexpr, H: tl.constexpr,
HINT: tl.constexpr, STAMP: tl.constexpr, CHG: tl.constexpr):
 bj = tl.program_id(0)
 hb = tl.program_id(1)
 if STAMP:
  t0 = _gt(bj)
 b = bj // 8
 j = bj % 8
 d = tl.arange(0, 64)
 hh = hb * H + tl.arange(0, H)
 row = qkv + bj.to(tl.int64) * 2304
 gate = tl.load(row + 1280 + hh[:, None] * 64 + d[None, :]).to(tl.float32)
 idx = tl.arange(0, BP)
 nn = tl.load(seq_lens + idx, mask=idx < BATCH, other=0)
 if WIN:
  nn = tl.minimum(nn, WIN - 1)
 raw_total = tl.sum(nn, 0)
 padk = tl.where((WIN == 0) & (raw_total >= 16 * G * 64), CHG, 0)
 total = raw_total + padk * BATCH
 excl = tl.sum(tl.where(idx < b, nn, 0), 0) + padk * b
 cb = tl.sum(tl.where(idx == b, nn, 0), 0)
 T = tl.cdiv(total, 64)
 w = tl.maximum(tl.cdiv(tl.cdiv(total, G), 64) * 64, 64)
 last = excl + cb - 1
 gi = tl.arange(0, 512)
 pre = tl.load(tbl + gi, mask=gi < G, other=0).to(tl.int64)
 bnd = ((T.to(tl.int64) * pre) >> 16) * 64
 bnd = tl.where(gi < G, bnd, 1 << 40)
 g0 = tl.where(T < 2 * G, excl // w, tl.sum((bnd <= excl).to(tl.int32), 0) - 1)
 g1 = tl.where(T < 2 * G, last // w, tl.sum((bnd <= last).to(tl.int32), 0) - 1)
 rr = g0 + b
 cnt = tl.where(cb > 0, g1 - g0 + 1, 0)
 if STAMP:
  t1 = _gt(cnt)
 tl.extra.cuda.gdc_wait()
 if STAMP:
  t2 = _gt(cnt)
 tl.extra.cuda.gdc_launch_dependents()
 sc = tl.arange(0, SC)
 valid = sc <= cnt
 source = tl.where(sc < cnt, rr + sc, G + BATCH + b)
 prow = (source * 8 + j)[:, None] * 16 + hh[None, :]
 if HINT:
  lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"), eviction_policy="evict_first")
  part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
  other=0.0, eviction_policy="evict_first")
 else:
  lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"))
  part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
  other=0.0)
 mx = tl.max(lse, 0)
 wt = tl.math.exp2(lse - mx[None, :])
 o = tl.sum(wt[:, :, None] * part, 0)
 den = tl.sum(wt, 0)
 for c0 in range(SC, cnt + 1, SC):
  sc = c0 + tl.arange(0, SC)
  valid = sc <= cnt
  source = tl.where(sc < cnt, rr + sc, G + BATCH + b)
  prow = (source * 8 + j)[:, None] * 16 + hh[None, :]
  if HINT:
   lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"), eviction_policy="evict_first")
   part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
   other=0.0, eviction_policy="evict_first")
  else:
   lse = tl.load(lse_part + prow, mask=valid[:, None], other=float("-inf"))
   part = tl.load(o_part + prow.to(tl.int64)[:, :, None] * 64 + d[None, None, :], mask=valid[:, None, None],
   other=0.0)
  m_new = tl.maximum(mx, tl.max(lse, 0))
  alpha = tl.math.exp2(mx - m_new)
  wt = tl.math.exp2(lse - m_new[None, :])
  o = o * alpha[:, None] + tl.sum(wt[:, :, None] * part, 0)
  den = den * alpha + tl.sum(wt, 0)
  mx = m_new
 o = o / den[:, None]
 if STAMP:
  t3 = _gt(tl.sum(tl.sum(o, 1), 0).to(tl.int32))
 y = o * tl.math.rsqrt(tl.sum(o * o, 1) / 64 + eps)[:, None] * tl.sigmoid(gate)
 tl.store(out + bj.to(tl.int64) * 1024 + hh[:, None] * 64 + d[None, :], y.to(tl.bfloat16))
 if STAMP:
  t4 = _gt(tl.sum(tl.sum(y, 1), 0).to(tl.int32))
  pid = bj * tl.num_programs(1) + hb
  tl.store(mdbg + pid * 8, t0)
  tl.store(mdbg + pid * 8 + 1, t1)
  tl.store(mdbg + pid * 8 + 2, t2)
  tl.store(mdbg + pid * 8 + 3, t3)
  tl.store(mdbg + pid * 8 + 4, t4)


def _verify(data, cfg):
 batch, page, win = cfg["batch"], cfg["page_size"], cfg["window"]
 tokens = batch * 8
 qkv = data["qkv"].view(tokens, -1)
 device = qkv.device
 pt = data["page_table"]
 g = max(_v_grid(device), tokens)
 tbl = _v_table(device, g, batch)
 rows = g + 2 * batch
 op = torch.empty((rows, 8, 16, 64), dtype=torch.float32, device=device)
 lse = torch.empty((rows, 8, 16), dtype=torch.float32, device=device)
 k_cache, v_cache = data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8)
 qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
 theta = cfg["rope_theta"]
 inv = _inv_freq(theta, device) if win else data["k_scale"]
 _V.tcv_attn(qkv, k_cache, v_cache, pt, data["seq_lens"], data["k_scale"], data["v_scale"], inv, op, lse,
 _NO_STAMPS, qk_scale, RMS_EPS, g, page, win, VHINT, _V_POL, tbl, data["cache_loc"], V_CHG)
 out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=device)
 cnt = g // batch + 2
 hpb = _merge_heads(cnt)
 sc = min(512, triton.next_power_of_2(cnt))
 nw = max(2, min(8, sc * hpb // 32))
 if (page, win) == (1, 0) and cnt <= 16:
  hpb, nw = 4, 1
 if (page, win) == (1, 0) and 16 < cnt <= 32:
  hpb, nw = 8, 4
 cos_sin = _cos_sin(theta, 64, device) if win else data["k_scale"]
 _vmerge[(tokens, 16 // hpb)](op, lse, data["seq_lens"], qkv, data["cache_loc"], k_cache, v_cache, data["k_scale"],
 data["v_scale"], cos_sin, out, qk_scale * LOG2E, RMS_EPS, g, tbl, _M_STAMPS,
 BATCH=batch, BP=triton.next_power_of_2(batch), WIN=win, SC=sc, H=hpb, HINT=VHINT > 0,
 STAMP=_M_STAMPS.numel() > 0, CHG=V_CHG, num_warps=nw, launch_pdl=True)
 return out.view(batch, 8, 1024)


LOG2E = 1.4426950408889634
QKV_WIDTH = tl.constexpr(2304)
SLIDE_CONFIGS = {
(1, 1): (32, 32, 1, 8, 2),
(16, 1): (128, 64, 1, 4, 1),
(32, 1): (256, 64, 1, 4, 1),
(1, 8): (32, 32, 1, 8, 2),
(16, 8): (256, 64, 1, 8, 1),
(32, 8): None,
}
SLIDE_PDL = True
SLIDE_F8 = True


QX_QSF = tl.constexpr(5.4730064863875)


@triton.jit
def _rope(x, xp, cos_sin, pos, dd, rr, ok):
 cs = cos_sin + pos.to(tl.int64)[:, None] * 64 + (dd // 2)[None, :]
 cos = tl.load(cs, mask=ok, other=0.0)
 sin = tl.load(cs + 32, mask=ok, other=0.0)
 sign = tl.where(dd % 2 == 0, -1.0, 1.0)[None, :]
 return (x * cos + sign * xp * sin) * rr


@triton.jit
def _update(qh, ql, k, v, mask, m, l, acc, scale, F8: tl.constexpr):
 if F8:
  s = (tl.dot(qh, tl.trans(k)) + tl.dot(ql, tl.trans(k)) * 0.0625) * (scale / QX_QSF)
 else:
  kb = tl.trans(k.to(tl.bfloat16))
  s = (tl.dot(qh.to(tl.bfloat16), kb) + tl.dot(ql.to(tl.bfloat16), kb) * 0.0625) * (scale / QX_QSF)
 s = tl.where(mask, s, float("-inf"))
 m_new = tl.maximum(m, tl.max(s, 1))
 alpha = tl.exp2(m - m_new)
 p = tl.exp2(s - m_new[:, None])
 l = l * alpha + tl.sum(p, 1)
 if F8:
  acc = acc * alpha[:, None] + tl.dot(p.to(tl.float8e4nv), v)
 else:
  acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16))
 return m_new, l, acc


@triton.jit
def _queries(qkv, cos_sin, b, seq, eps, L: tl.constexpr, M: tl.constexpr, ROPE: tl.constexpr = True):
 r = tl.arange(0, M)
 j = r // 16
 head = r % 16
 row_ok = j < L
 c = tl.arange(0, 128)
 dd = c % 64
 blk = ((c // 64)[None, :] == (head // 8)[:, None]) & row_ok[:, None]
 src = qkv + (b * L + j).to(tl.int64)[:, None] * QKV_WIDTH + head[:, None] * 64
 x = tl.load(src + dd[None, :], mask=blk, other=0.0).to(tl.float32)
 rr = tl.rsqrt(tl.sum(x * x, 1) / 64 + eps)[:, None]
 if ROPE:
  xp = tl.load(src + (dd ^ 1)[None, :], mask=blk, other=0.0).to(tl.float32)
  x = _rope(x, xp, cos_sin, seq + j, dd, rr, blk)
 else:
  x = x * rr
 a = (x * QX_QSF).to(tl.bfloat16).to(tl.float32)
 hi = a.to(tl.float8e4nv)
 return hi, ((a - hi.to(tl.float32)) * 16.0).to(tl.float8e4nv)


@triton.jit
def _write(m, l, acc, v_scale, o_part, lse_part, base, L: tl.constexpr, M: tl.constexpr):
 r = tl.arange(0, M)
 head = r % 16
 row_ok = r // 16 < L
 c = tl.arange(0, 128)
 blk = ((c // 64)[None, :] == (head // 8)[:, None]) & row_ok[:, None]
 live = l > 0
 lse = tl.where(live, m + tl.log2(tl.where(live, l, 1.0)), float("-inf"))
 o = acc * (v_scale / tl.where(live, l, 1.0))[:, None]
 idx = base + r
 tl.store(lse_part + idx, lse, mask=row_ok)
 tl.store(o_part + idx.to(tl.int64)[:, None] * 64 + (c % 64)[None, :], o, mask=blk)


@triton.jit
def _attend_write(qkv, cos_sin, b, seq, k, v, mask, eps, scale, v_scale, o_part, lse_part, base,
L: tl.constexpr, M: tl.constexpr, F8: tl.constexpr, ROPE: tl.constexpr = True):
 qh, ql = _queries(qkv, cos_sin, b, seq, eps, L, M, ROPE)
 m, l, acc = _update(qh, ql, k, v, mask, tl.full([M], -1e30, tl.float32), tl.zeros([M], tl.float32),
 tl.zeros([M, 128], tl.float32), scale, F8)
 _write(m, l, acc, v_scale, o_part, lse_part, base, L, M)


@triton.jit
def _slide_attend(qkv, seq_lens, page_table, pt_stride, cos_sin, k_cache, v_cache, cache_loc,
k_scale_ptr, v_scale_ptr, o_part, lse_part, qk_scale, eps,
L: tl.constexpr, M: tl.constexpr, P: tl.constexpr, CHUNK: tl.constexpr,
NSPLIT: tl.constexpr, WINDOW: tl.constexpr, PDL: tl.constexpr, BN: tl.constexpr,
STAGES: tl.constexpr, F8: tl.constexpr):
 b = tl.program_id(0)
 s = tl.program_id(1)
 if PDL:
  tl.extra.cuda.gdc_launch_dependents()
 seq = tl.load(seq_lens + b)
 k_scale = tl.load(k_scale_ptr)
 v_scale = tl.load(v_scale_ptr)
 scale = qk_scale * k_scale
 base = (b * (NSPLIT + 1) + s) * L * 16
 c = tl.arange(0, 128)
 j = tl.arange(0, M) // 16
 if (s < NSPLIT) and (BN == CHUNK):
  t = tl.maximum(seq - (WINDOW - 1), 0) + s * CHUNK + tl.arange(0, CHUNK)
  t_ok = t < seq
  page = tl.load(page_table + b * pt_stride + t // P, mask=t_ok, other=0)
  row = (page.to(tl.int64) * P + t % P) * 128
  k = tl.load(k_cache + row[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)
  v = tl.load(v_cache + row[:, None] + c[None, :], mask=t_ok[:, None], other=0.0)
  mask = t_ok[None, :] & (t[None, :] > seq + j[:, None] - WINDOW)
  _attend_write(qkv, cos_sin, b, seq, k, v, mask, eps, scale, v_scale, o_part, lse_part, base, L, M, F8)
 elif s < NSPLIT:
  t0 = tl.maximum(seq - (WINDOW - 1), 0) + s * CHUNK
  end = tl.minimum(seq, t0 + CHUNK)
  t = t0 + tl.arange(0, BN)
  page = tl.load(page_table + b * pt_stride + t // P, mask=t < end, other=0)
  row = (page.to(tl.int64) * P + t % P) * 128
  k = tl.load(k_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
  v = tl.load(v_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
  tn = t + BN
  page = tl.load(page_table + b * pt_stride + tn // P, mask=tn < end, other=0)
  qh, ql = _queries(qkv, cos_sin, b, seq, eps, L, M)
  m = tl.full([M], -1e30, tl.float32)
  l = tl.zeros([M], tl.float32)
  acc = tl.zeros([M, 128], tl.float32)
  for it in tl.range(0, CHUNK // BN, num_stages=1):
   kc = k
   vc = v
   tc = t
   row = (page.to(tl.int64) * P + tn % P) * 128
   k = tl.load(k_cache + row[:, None] + c[None, :], mask=(tn < end)[:, None], other=0.0)
   v = tl.load(v_cache + row[:, None] + c[None, :], mask=(tn < end)[:, None], other=0.0)
   t = tn
   tn = tn + BN
   page = tl.load(page_table + b * pt_stride + tn // P, mask=tn < end, other=0)
   mask = (tc < end)[None, :] & (tc[None, :] > seq + j[:, None] - WINDOW)
   m, l, acc = _update(qh, ql, kc, vc, mask, m, l, acc, scale, F8)
  _write(m, l, acc, v_scale, o_part, lse_part, base, L, M)
 else:
  jn = tl.arange(0, 16)
  n_ok = jn < L
  ok2 = n_ok[:, None]
  nrow = qkv + (b * L + jn).to(tl.int64)[:, None] * QKV_WIDTH + 1024
  x = tl.load(nrow + c[None, :], mask=ok2, other=0.0).to(tl.float32)
  xp = tl.load(nrow + (c ^ 1)[None, :], mask=ok2, other=0.0).to(tl.float32)
  xv = tl.load(nrow + 128 + c[None, :], mask=ok2, other=0.0).to(tl.float32)
  loc = tl.load(cache_loc + b * L + jn, mask=n_ok, other=0).to(tl.int64) * 128
  sq = x * x
  first = (c < 64)[None, :]
  ss = tl.where(first, tl.sum(tl.where(first, sq, 0.0), 1)[:, None], tl.sum(tl.where(first, 0.0, sq), 1)[:, None])
  nk = (_rope(x, xp, cos_sin, seq + jn, c % 64, tl.rsqrt(ss / 64 + eps), ok2) / k_scale).to(tl.float8e4nv)
  nv = (xv / v_scale).to(tl.float8e4nv)
  dst = loc[:, None] + c[None, :]
  tl.store(k_cache + dst, nk, mask=ok2)
  tl.store(v_cache + dst, nv, mask=ok2)
  nmask = n_ok[None, :] & (jn[None, :] <= j[:, None])
  _attend_write(qkv, cos_sin, b, seq, nk, nv, nmask, eps, scale, v_scale, o_part, lse_part, base, L, M, False)


@triton.jit
def _slide_merge(o_part, lse_part, qkv, out, eps, L: tl.constexpr, NS1: tl.constexpr, NSP: tl.constexpr,
PDL: tl.constexpr):
 tok = tl.program_id(0)
 head = tl.program_id(1)
 b = tok // L
 j = tok % L
 d = tl.arange(0, 64)
 gate = tl.load(qkv + tok.to(tl.int64) * QKV_WIDTH + 1280 + head * 64 + d).to(tl.float32)
 if PDL:
  tl.extra.cuda.gdc_wait()
  tl.extra.cuda.gdc_launch_dependents()
 sp = tl.arange(0, NSP)
 ok = sp < NS1
 idx = ((b * NS1 + sp) * L + j) * 16 + head
 lse = tl.load(lse_part + idx, mask=ok, other=float("-inf"))
 o = tl.load(o_part + idx.to(tl.int64)[:, None] * 64 + d[None, :], mask=ok[:, None], other=0.0)
 w = tl.exp2(lse - tl.max(lse, 0))
 a = tl.sum(w[:, None] * o, 0) / tl.sum(w, 0)
 y = a * tl.rsqrt(tl.sum(a * a, 0) / 64 + eps) * tl.sigmoid(gate)
 tl.store(out + tok.to(tl.int64) * 1024 + head * 64 + d, y.to(tl.bfloat16))


def _slide_config(batch, length):
 return SLIDE_CONFIGS[(1 if batch < 8 else 16 if batch < 24 else 32, 1 if length == 1 else 8)]


def _slide(data, cfg):
 batch, length = cfg["batch"], cfg["q_len"]
 chunk, bn, stages, warps, merge_warps = _slide_config(batch, length)
 window = cfg["window"]
 nsplit = triton.cdiv(window - 1, chunk)
 qkv = data["qkv"]
 device = qkv.device
 o_part = torch.empty((batch, nsplit + 1, length, 16, 64), dtype=torch.float32, device=device)
 lse_part = torch.empty((batch, nsplit + 1, length, 16), dtype=torch.float32, device=device)
 page_table = data["page_table"]
 _slide_attend[(batch, nsplit + 1)](
 qkv, data["seq_lens"], page_table, page_table.stride(0), _cos_sin(cfg["rope_theta"], 64, device),
 data["k_cache"], data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], o_part, lse_part,
 cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS,
 L=length, M=16 * length, P=cfg["page_size"], CHUNK=chunk, NSPLIT=nsplit, WINDOW=window,
 PDL=SLIDE_PDL, BN=bn, STAGES=stages, F8=SLIDE_F8, num_warps=warps)
 out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=device)
 _slide_merge[(batch * length, 16)](
 o_part, lse_part, qkv, out, RMS_EPS, L=length, NS1=nsplit + 1, NSP=triton.next_power_of_2(nsplit + 1),
 PDL=SLIDE_PDL, num_warps=merge_warps, launch_pdl=SLIDE_PDL)
 return out


FULL_SMALL_CONFIG = (256, 64, 4, 8, 3, 512)


@triton.jit
def _full_small_attend(qkv, seq_lens, page_table, pt_stride, k_cache, v_cache, cache_loc,
k_scale_ptr, v_scale_ptr, o_part, lse_part, qk_scale, eps,
L: tl.constexpr, M: tl.constexpr, P: tl.constexpr, CHUNK: tl.constexpr,
NSPLIT: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, NPT: tl.constexpr):
 b = tl.program_id(0)
 s = tl.program_id(1)
 tl.extra.cuda.gdc_launch_dependents()
 t0 = s * CHUNK
 t = t0 + tl.arange(0, BN)
 c = tl.arange(0, 128)
 page = tl.load(page_table + b * pt_stride + t // P, mask=t < NPT * P, other=-1)
 row = (page.to(tl.int64) * P + t % P) * 128
 k = tl.load(k_cache + row[:, None] + c[None, :], mask=(page >= 0)[:, None], other=0.0)
 v = tl.load(v_cache + row[:, None] + c[None, :], mask=(page >= 0)[:, None], other=0.0)
 seq = tl.load(seq_lens + b)
 if (s < NSPLIT) and (t0 >= seq):
  return
 k_scale = tl.load(k_scale_ptr)
 v_scale = tl.load(v_scale_ptr)
 scale = qk_scale * k_scale
 base = (b * (NSPLIT + 1) + s) * L * 16
 j = tl.arange(0, M) // 16
 if s < NSPLIT:
  end = tl.minimum(seq, t0 + CHUNK)
  qh, ql = _queries(qkv, qkv, b, seq, eps, L, M, False)
  m = tl.full([M], -1e30, tl.float32)
  l = tl.zeros([M], tl.float32)
  acc = tl.zeros([M, 128], tl.float32)
  v = tl.where((t < end)[:, None], v, tl.zeros_like(v))
  m, l, acc = _update(qh, ql, k, v, (t < end)[None, :], m, l, acc, scale, True)
  for blk in tl.range(t0 + BN, end, BN, num_stages=STAGES):
   t = blk + tl.arange(0, BN)
   page = tl.load(page_table + b * pt_stride + t // P, mask=t < end, other=0)
   row = (page.to(tl.int64) * P + t % P) * 128
   k = tl.load(k_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
   v = tl.load(v_cache + row[:, None] + c[None, :], mask=(t < end)[:, None], other=0.0)
   m, l, acc = _update(qh, ql, k, v, (t < end)[None, :], m, l, acc, scale, True)
  _write(m, l, acc, v_scale, o_part, lse_part, base, L, M)
 else:
  jn = tl.arange(0, 16)
  n_ok = jn < L
  ok2 = n_ok[:, None]
  nrow = qkv + (b * L + jn).to(tl.int64)[:, None] * QKV_WIDTH + 1024
  x = tl.load(nrow + c[None, :], mask=ok2, other=0.0).to(tl.float32)
  xv = tl.load(nrow + 128 + c[None, :], mask=ok2, other=0.0).to(tl.float32)
  loc = tl.load(cache_loc + b * L + jn, mask=n_ok, other=0).to(tl.int64) * 128
  sq = x * x
  first = (c < 64)[None, :]
  ss = tl.where(first, tl.sum(tl.where(first, sq, 0.0), 1)[:, None], tl.sum(tl.where(first, 0.0, sq), 1)[:, None])
  nk = (x * tl.rsqrt(ss / 64 + eps) / k_scale).to(tl.float8e4nv)
  nv = (xv / v_scale).to(tl.float8e4nv)
  dst = loc[:, None] + c[None, :]
  tl.store(k_cache + dst, nk, mask=ok2)
  tl.store(v_cache + dst, nv, mask=ok2)
  nmask = n_ok[None, :] & (jn[None, :] <= j[:, None])
  _attend_write(qkv, qkv, b, seq, nk, nv, nmask, eps, scale, v_scale, o_part, lse_part, base, L, M, False,
  False)


@triton.jit
def _full_small_merge(o_part, lse_part, seq_lens, qkv, out, eps, L: tl.constexpr, NSPLIT: tl.constexpr,
CHUNK: tl.constexpr, SB: tl.constexpr, SC: tl.constexpr):
 tok = tl.program_id(0)
 head = tl.program_id(1)
 b = tok // L
 j = tok % L
 d = tl.arange(0, 64)
 gate = tl.load(qkv + tok.to(tl.int64) * QKV_WIDTH + 1280 + head * 64 + d).to(tl.float32)
 seq = tl.load(seq_lens + b)
 ns = tl.cdiv(seq, CHUNK)
 tl.extra.cuda.gdc_wait()
 tl.extra.cuda.gdc_launch_dependents()
 sp = tl.arange(0, SB)
 lse = tl.load(lse_part + ((b * (NSPLIT + 1) + sp) * L + j) * 16 + head, mask=sp < ns, other=float("-inf"))
 nrow = ((b * (NSPLIT + 1) + NSPLIT) * L + j).to(tl.int64) * 16 + head
 lse_n = tl.load(lse_part + nrow)
 mx = tl.maximum(tl.max(lse, 0), lse_n)
 wn = tl.exp2(lse_n - mx)
 den = tl.sum(tl.exp2(lse - mx), 0) + wn
 o = wn * tl.load(o_part + nrow * 64 + d)
 for c0 in tl.static_range(0, NSPLIT, SC):
  sc = c0 + tl.arange(0, SC)
  valid = sc < ns
  row = ((b * (NSPLIT + 1) + sc) * L + j).to(tl.int64) * 16 + head
  w = tl.exp2(tl.load(lse_part + row, mask=valid, other=float("-inf")) - mx)
  part = tl.load(o_part + row[:, None] * 64 + d[None, :], mask=valid[:, None], other=0.0)
  o += tl.sum(w[:, None] * part, 0)
 a = o / den
 y = a * tl.rsqrt(tl.sum(a * a, 0) / 64 + eps) * tl.sigmoid(gate)
 tl.store(out + tok.to(tl.int64) * 1024 + head * 64 + d, y.to(tl.bfloat16))


def _full_small(data, cfg):
 batch, length = cfg["batch"], cfg["q_len"]
 chunk, bn, warps, merge_warps, stages, sc = FULL_SMALL_CONFIG
 page_table = data["page_table"]
 nsplit = triton.cdiv(page_table.shape[1] * cfg["page_size"], chunk)
 qkv = data["qkv"]
 device = qkv.device
 o_part = torch.empty((batch, nsplit + 1, length, 16, 64), dtype=torch.float32, device=device)
 lse_part = torch.empty((batch, nsplit + 1, length, 16), dtype=torch.float32, device=device)
 _full_small_attend[(batch, nsplit + 1)](
 qkv, data["seq_lens"], page_table, page_table.stride(0), data["k_cache"], data["v_cache"],
 data["cache_loc"], data["k_scale"], data["v_scale"], o_part, lse_part,
 cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS,
 L=length, M=16 * length, P=cfg["page_size"], CHUNK=chunk, NSPLIT=nsplit, BN=bn,
 STAGES=stages, NPT=page_table.shape[1], num_warps=warps)
 out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=device)
 _full_small_merge[(batch * length, 16)](
 o_part, lse_part, data["seq_lens"], qkv, out, RMS_EPS, L=length, NSPLIT=nsplit, CHUNK=chunk,
 SB=triton.next_power_of_2(nsplit + 1), SC=sc, num_warps=merge_warps, launch_pdl=True)
 return out



CLUSTER_SRC = (((r"""
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
static int g_cpol = 0;
void set_cpol(int64_t p) { g_cpol = (int)p; }
__host__ inline void add_cpol(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr) {
if (g_cpol == 0) return;
attr[cfg.numAttrs].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[cfg.numAttrs].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_cpol;
cfg.numAttrs += 1;
}
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
namespace g111 {
#ifdef G111STAMP
__device__ long long g111_st[256 * 12];
#define G111S(k, v) if (threadIdx.x == 0) g111_st[blockIdx.x * 12 + (k)] = (v);
void g111_stamps(long long* dst) { cudaMemcpyFromSymbol(dst, g111_st, sizeof(g111_st)); }
#else
#define G111S(k, v)
#endif
__device__ __forceinline__ long long gtime() {
long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
#ifdef G111STAMP
#define G111ENTRY { G111S(0, clock64()); G111S(8, gtime()); int sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); G111S(6, (long long)sm_); }
#else
#define G111ENTRY
#endif
""" + _MMA_F16_BLOCK + r"""__device__ __forceinline__ uint32_t bf16q_h2(float a, float b, float f) {
const float2 r = __bfloat1622float2(__floats2bfloat162_rn(a * f, b * f));
const __half2 h = __floats2half2_rn(r.x, r.y);
return *reinterpret_cast<const uint32_t*>(&h);
""") + _SWZ_BLOCK) + _SLIDE_CLUSTER_KERNEL_BODY + (_LAUNCH_SLIDE_BLOCK + r"""INST(8, 4) INST(8, 8) INST(8, 16)
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
return r;
}
template <int C, int TR, int ST, int NS>
struct StreamShape {
static constexpr int W = 2048;
static constexpr int ROWS = 16;
static constexpr int PER = (W + C - 1) / C;
static constexpr int SR = NS * TR;
static constexpr int NST = (PER + SR - 1) / SR;
static constexpr int SLOTS = (ROWS + C - 1) / C;
static constexpr int RECV = SLOTS * NS * C;
static constexpr int RING = (ST < NST ? ST : NST) * SR * 128;
static constexpr int OFF_V = RING;
static constexpr int OFF_Q = 2 * RING;
static constexpr int OFF_N = OFF_Q + ROWS * 128;
static constexpr int OFF_RO = OFF_N + 256;
static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
static constexpr int OFF_PART = OFF_RML + RECV * 8;
static constexpr int OFF_BAR = OFF_PART + SLOTS * C * 16 * 20;
static constexpr int SMEM = OFF_BAR + 16;
};
template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
__global__ void __launch_bounds__(64 * NS, MINB) slide_stream_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = StreamShape<C, TR, ST, NS>;
constexpr int PR = 8 * NS;
constexpr int W = S::W, ROWS = S::ROWS, SR = S::SR, NST = S::NST, RPT = SR / PR;
constexpr int NT = TR / 8, KS = TR / 16;
constexpr int JOBS = VT ? ROWS + 32 : ROWS + 4;
static_assert(VT == 0 || ST >= NST);
constexpr int JIT = (JOBS + PR - 1) / PR;
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int r = blockIdx.x / C;
const int b = VT ? r >> 3 : r;
const int jt = VT ? r & 7 : 0;
const int nblk = jt + 1;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - nblk);
const int per = (ncached + nblk + C - 1) / C;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
const int n_c = hi - lo;
const int n_t = n_c + (VT && last ? nblk : 0);
const int c0 = seq - ncached + lo;
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NST][RPT];
#pragma unroll
for (int i = 0; i < NST; i++)
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int row = i * SR + (tid >> 3) + PR * u;
pg[i][u] = row < n_c ? __ldg(pt + row) : 0;
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int njobs = last ? (VT ? ROWS + 4 * nblk : JOBS) : ROWS;
uint4 raw[JIT];
int64_t loc[JIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + PR * it;
int col, row = r;
if (job < ROWS) col = job * 64;
else if (VT) {
const int kj = job - ROWS, sub = kj & 3;
row = b * 8 + (kj >> 2);
col = sub < 2 ? 1024 + sub * 64 : 1152 + (sub - 2) * 64;
} else if (job < ROWS + 2) col = 1024 + (job - ROWS) * 64;
else col = 1152 + (job - ROWS - 2) * 64;
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)row * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + r);
}
}
constexpr bool EVEN = ROWS % C == 0;
const int owned = (ROWS - 1 - rank) / C + 1;
const int mslot = EVEN ? (tid >> 4) / C : tid >> 4, mgrp = EVEN ? (tid >> 4) % C : 0, qd = tid & 15;
const int mrow = rank + C * mslot;
uint2 graw = make_uint2(0, 0);
if (tid < 256 && mgrp == 0 && mslot < owned) graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)r * 2304 + 1280 + mrow * 64) + qd);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NS * C * 264));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
auto issue = [&](const int i) {
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int lr = (tid >> 3) + PR * u;
const int nb = i * SR + lr < n_c ? 16 : 0;
if (VT && i * SR + lr >= n_c && i * SR + lr < n_t) continue;
const int64_t src = (int64_t)pg[i][u] * 128 + part * 16;
const uint32_t off = ((i % ST) * SR + lr) * 128 + ((part ^ (lr & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
}
};
#pragma unroll
for (int i = 0; i < ST - 1; i++) {
if (i < NST && i * SR < n_t) issue(i);
asm volatile("cp.async.commit_group;\n" ::);
}
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + PR * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const int kj = job - ROWS;
const bool is_v = VT ? job >= ROWS && (kj & 3) >= 2 : job >= ROWS + 2;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + (job < ROWS ? jt : (VT ? kj >> 2 : 0)));
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
uint32_t qf[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
const __half2 hq = __floats2half2_rn(__bfloat162float(__float2bfloat16_rn(x[2 * i] * 5.4730064863875f)),
__bfloat162float(__float2bfloat16_rn(x[2 * i + 1] * 5.4730064863875f)));
qf[i] = *reinterpret_cast<const uint32_t*>(&hq);
}
*reinterpret_cast<uint4*>(Qs + job * 128 + part * 16) = make_uint4(qf[0], qf[1], qf[2], qf[3]);
} else if (VT) {
const int h = kj & 1, i = kj >> 2, rr = n_c + i;
if (i == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((h * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
(part & 1) * 8) = q8;
} else {
const int h = (job - ROWS) & 1;
*reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + S::OFF_N + (is_v ? 128 : 0) + h * 64 + part * 8) = q8;
}
}
__syncthreads();
const int h = warp & 1;
const int s = warp >> 1;
const float scale = qk_scale * ksc * (1.0f / 5.4730064863875f);
float sig[4];
{
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
sig[0] = 1.0f / (1.0f + __expf(-g0.x));
sig[1] = 1.0f / (1.0f + __expf(-g0.y));
sig[2] = 1.0f / (1.0f + __expf(-g1.x));
sig[3] = 1.0f / (1.0f + __expf(-g1.y));
}
uint32_t qb[4][2];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 128);
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
qb[kq][0] = q0[kq * 8 + 2 * t];
qb[kq][1] = q0[kq * 8 + 2 * t + 1];
}
}
const int lr = lane & 7, li = lane >> 3;
const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int e = 0; e < 4; e++) o[c][e] = 0.f;
auto step = [&](const int rb, const int kr, auto masked) {
constexpr int NU = TR / 16;
float sc[NU][4];
#pragma unroll
for (int u = 0; u < NU; u++) {
uint32_t ka[2][4];
ldsm4(ka[0], koff0 + (rb + 16 * u) * 128);
ldsm4(ka[1], koff1 + (rb + 16 * u) * 128);
#pragma unroll
for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
}
if constexpr (decltype(masked)::value) {
const bool ok0 = kr + 16 * u + g < n_t, ok1 = kr + 16 * u + 8 + g < n_t;
sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
}
}
float alpha[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
float mx = -INFINITY;
#pragma unroll
for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
const float mnew = fmaxf(m[j], mx * scale);
alpha[j] = exp2f(m[j] - mnew);
m[j] = mnew;
float sum = 0.f;
#pragma unroll
for (int u = 0; u < NU; u++) {
sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
sum += sc[u][j] + sc[u][2 + j];
}
l[j] = l[j] * alpha[j] + sum;
}
#pragma unroll
for (int c = 0; c < 4; c++) {
o[c][0] *= alpha[0];
o[c][1] *= alpha[1];
o[c][2] *= alpha[0];
o[c][3] *= alpha[1];
}
#pragma unroll
for (int u = 0; u < NU; u++) {
const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
uint32_t va[4];
ldsm4t(va, (jj ? koff1 : koff0) + S::OFF_V + (rb + 16 * u) * 128);
#pragma unroll
for (int cc = 0; cc < 2; cc++) {
const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
mma_f16(o[2 * jj + cc], a, b0, b1);
}
}
}
};
#pragma unroll
for (int i = 0; i < NST; i++) {
asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
__syncthreads();
if (i + ST - 1 < NST && (i + ST - 1) * SR < n_t) issue(i + ST - 1);
asm volatile("cp.async.commit_group;\n" ::);
const int kr = i * SR + s * TR;
const int rb = (i % ST) * SR + s * TR;
if (kr + TR <= n_t) step(rb, kr, std::false_type{});
else if (kr < n_t) step(rb, kr, std::true_type{});
}
if (!VT && last && s == 0) {
const uint8_t* kn = smem + S::OFF_N + h * 64;
const uint8_t* vn = kn + 128;
#pragma unroll
for (int j = 0; j < 2; j++) {
const uint8_t* qr = Qs + (h * 8 + 2 * t + j) * 128;
float dot = 0.f;
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t qh = *reinterpret_cast<const uint32_t*>(qr + 32 * c + 4 * g);
const uint32_t kh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(kn + 16 * c + 2 * g));
const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&qh));
const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kh));
dot = fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y, dot));
}
dot += __shfl_xor_sync(0xffffffffu, dot, 4);
dot += __shfl_xor_sync(0xffffffffu, dot, 8);
dot += __shfl_xor_sync(0xffffffffu, dot, 16);
const float mnew = fmaxf(m[j], dot * scale);
const float alpha = exp2f(m[j] - mnew);
const float p = exp2f(fmaf(dot, scale, -mnew));
m[j] = mnew;
l[j] = l[j] * alpha + (g == 0 ? p : 0.f);
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t vh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(vn + 16 * c + 2 * g));
const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
o[c][j] = fmaf(o[c][j], alpha, p * vf.x);
o[c][2 + j] = fmaf(o[c][2 + j], alpha, p * vf.y);
}
}
}
#pragma unroll
for (int j = 0; j < 2; j++) {
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#pragma unroll
for (int j = 0; j < 2; j++) {
const int R = h * 8 + 2 * t + j;
const int owner = R % C, rec = (R / C) * NS * C + NS * rank + s;
const uint32_t rbar = mapa(bar, owner);
const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 256 + 8 * g, owner);
#pragma unroll
for (int c = 0; c < 4; c++) push2(ro + 64 * c, o[c][j], o[c][2 + j], rbar);
if (g == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), m[j], l[j], rbar);
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
auto finish = [&](float4 acc, float ls) {
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 1);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 2);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 4);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)r * 1024 + mrow * 64 + qd * 4) = pk;
};
auto gather = [&](const int ps, const int pg, float& ls, float4& acc) {
const int base = ps * NS * C;
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < (NS * C + 15) / 16; k++)
if (qd + 16 * k < NS * C) M = fmaxf(M, Rml[base + qd + 16 * k].x);
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
ls = 0.f;
acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < NS; k++) {
const int rec = base + NS * pg + k;
const float2 ml = Rml[rec];
const float w = exp2f(ml.x - M);
ls += w * ml.y;
const float4 v = *reinterpret_cast<const float4*>(Ro + rec * 64 + 4 * qd);
acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
}
};
constexpr int NP = S::SLOTS * C;
float4* mpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
float* mlpart = reinterpret_cast<float*>(smem + S::OFF_PART + NP * 16 * 16);
if constexpr (EVEN) {
float ls;
float4 acc;
if (tid < 256) {
gather(mslot, mgrp, ls, acc);
mpart[tid] = acc;
mlpart[tid] = ls;
}
__syncthreads();
if (tid < 256 && mgrp == 0) {
#pragma unroll
for (int k = 1; k < C; k++) {
const float4 v = mpart[tid + 16 * k];
acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
ls += mlpart[tid + 16 * k];
}
finish(acc, ls);
}
} else {
#pragma unroll
for (int it = 0; it < (NP + 15) / 16; it++) {
const int p = (tid >> 4) + 16 * it;
const bool ok = tid < 256 && p < NP && p / C < owned;
float ls;
float4 acc;
gather(ok ? p / C : 0, ok ? p % C : 0, ls, acc);
if (ok) {
mpart[p * 16 + qd] = acc;
mlpart[p * 16 + qd] = ls;
}
}
__syncthreads();
if (tid < 256 && mslot < owned) {
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < C; k++) {
const float4 v = mpart[(mslot * C + k) * 16 + qd];
acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
ls += mlpart[(mslot * C + k) * 16 + qd];
}
finish(acc, ls);
}
}
}
template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
cudaLaunchConfig_t stream_config(int batch, cudaStream_t stream, cudaLaunchAttribute* attr) {
constexpr int SMEM = StreamShape<C, TR, ST, NS>::SMEM > PAD ? StreamShape<C, TR, ST, NS>::SMEM : PAD;
auto kern = slide_stream_kernel<C, TR, ST, MINB, PAD, NS, VT>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * C, 1, 1);
cfg.blockDim = dim3(64 * NS, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
return cfg;
}
template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
void launch_stream(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = stream_config<C, TR, ST, MINB, PAD, NS, VT>(VT ? batch * 8 : batch, stream, attr);
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, slide_stream_kernel<C, TR, ST, MINB, PAD, NS, VT>, (const __nv_bfloat16*)qkv, seq_lens,
page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
(__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_stream launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int TR, int ST, int MINB, int PAD, int NS, int VT>
int stream_clusters() {
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = stream_config<C, TR, ST, MINB, PAD, NS, VT>(64, nullptr, attr);
int n = 0;
cudaOccupancyMaxActiveClusters(&n, slide_stream_kernel<C, TR, ST, MINB, PAD, NS, VT>, &cfg);
return n;
}
template <int C, int NW, int TR>
struct HeadShape {
static constexpr int W = 2048;
static constexpr int PER = (W + C - 1) / C;
static constexpr int SR = NW * TR;
static constexpr int NST = (PER + SR - 1) / SR;
static constexpr int NWR = NW < 8 ? NW + 1 : 8;
static constexpr int NREC = NW * C + (NW < 8 ? 1 : 0);
static constexpr int RING = NST * SR * 128;
static constexpr int OFF_V = RING;
static constexpr int OFF_Q = 2 * RING;
static constexpr int OFF_N = OFF_Q + 16 * 64;
static constexpr int OFF_RO = OFF_N + 256;
static constexpr int OFF_RML = OFF_RO + NREC * 64 * 4;
static constexpr int OFF_PART = (OFF_RML + NREC * 8 + 15) / 16 * 16;
static constexpr int OFF_BAR = OFF_PART + 256 * 20;
static constexpr int SMEM = OFF_BAR + 16;
};
template <int N>
__device__ __forceinline__ void cp_wait() {
asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
template <int C, int NW, int TR>
__global__ void __launch_bounds__(256, 1) slide_head_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = HeadShape<C, NW, TR>;
constexpr int W = S::W, SR = S::SR, NST = S::NST, RPT = SR / 64, NWR = S::NWR, NREC = S::NREC, OWN = C / 8;
static_assert(C % 8 == 0 && SR % 64 == 0 && NST <= 4, "head split shape");
G111ENTRY
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int kh = (blockIdx.x / C) & 1;
const int b = blockIdx.x / (2 * C);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - 1);
const int per = (ncached + 1 + C - 1) / C;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NST][RPT];
#pragma unroll
for (int i = 0; i < NST; i++)
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int row = i * SR + (tid >> 2) + 64 * u;
pg[i][u] = row < n_c ? __ldg(pt + row) : 0;
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int job = tid >> 3;
const int njobs = last ? 10 : 8;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
uint4 raw = make_uint4(0, 0, 0, 0);
int64_t loc = 0;
if (job < njobs) {
const int col = job < 8 ? (8 * kh + job) * 64 : (job == 8 ? 1024 : 1152) + kh * 64;
raw = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)b * 2304 + col) + part);
if (job >= 8) loc = __ldg(cache_loc + b);
}
const bool owner = rank % OWN == 0;
const int mrow = 8 * kh + rank / OWN;
const int mgrp = tid >> 4, qd = tid & 15;
uint2 graw = make_uint2(0, 0);
if (owner && mgrp == 0) graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)b * 2304 + 1280 + mrow * 64) + qd);
if (tid == 0 && owner) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(NREC * 264));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#pragma unroll
for (int i = 0; i < NST; i++) {
if (i * SR < n_c) {
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int row = i * SR + (tid >> 2) + 64 * u;
const int ch = tid & 3;
const int nb = row < n_c ? 16 : 0;
const int64_t src = (int64_t)pg[i][u] * 128 + kh * 64 + ch * 16;
const uint32_t off = row * 128 + (((kh * 4 + ch) ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
}
}
asm volatile("cp.async.commit_group;\n" ::);
}
{
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job == 9;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job < njobs) {
float mul = 1.0f / vsc;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)seq;
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < 8 ? 1.0f : 1.0f / ksc;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < 8) {
*reinterpret_cast<uint2*>(Qs + (8 * kh + job) * 64 + part * 8) = q8;
} else {
*reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + S::OFF_N + (is_v ? 128 : 0) + kh * 64 + part * 8) = q8;
}
}
}
__syncthreads();
const int h = kh;
const int s = warp;
const float scale = qk_scale * ksc;
float sig[4];
{
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
sig[0] = 1.0f / (1.0f + __expf(-g0.x));
sig[1] = 1.0f / (1.0f + __expf(-g0.y));
sig[2] = 1.0f / (1.0f + __expf(-g1.x));
sig[3] = 1.0f / (1.0f + __expf(-g1.y));
}
uint32_t qb[4][2];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 64);
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint32_t w0 = q0[kq * 4 + t];
qb[kq][0] = e4m3x2_to_h2(w0);
qb[kq][1] = e4m3x2_to_h2(w0 >> 16);
}
}
const int lr = lane & 7, li = lane >> 3;
const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int e = 0; e < 4; e++) o[c][e] = 0.f;
auto step = [&](const int kr, auto masked) {
constexpr int NU = TR / 16;
float sc[NU][4];
#pragma unroll
for (int u = 0; u < NU; u++) {
uint32_t ka[2][4];
ldsm4(ka[0], koff0 + (kr + 16 * u) * 128);
ldsm4(ka[1], koff1 + (kr + 16 * u) * 128);
#pragma unroll
for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
}
if constexpr (decltype(masked)::value) {
const bool ok0 = kr + 16 * u + g < n_c, ok1 = kr + 16 * u + 8 + g < n_c;
sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
}
}
float alpha[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
float mx = -INFINITY;
#pragma unroll
for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
const float mnew = fmaxf(m[j], mx * scale);
alpha[j] = exp2f(m[j] - mnew);
m[j] = mnew;
float sum = 0.f;
#pragma unroll
for (int u = 0; u < NU; u++) {
sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
sum += sc[u][j] + sc[u][2 + j];
}
l[j] = l[j] * alpha[j] + sum;
}
#pragma unroll
for (int c = 0; c < 4; c++) {
o[c][0] *= alpha[0];
o[c][1] *= alpha[1];
o[c][2] *= alpha[0];
o[c][3] *= alpha[1];
}
#pragma unroll
for (int u = 0; u < NU; u++) {
const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
uint32_t va[4];
ldsm4t(va, (jj ? koff1 : koff0) + S::OFF_V + (kr + 16 * u) * 128);
#pragma unroll
for (int cc = 0; cc < 2; cc++) {
const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
mma_f16(o[2 * jj + cc], a, b0, b1);
}
}
}
};
#pragma unroll
for (int i = 0; i < NST; i++) {
if constexpr (NST == 1) cp_wait<0>();
else if (NST - 1 - i >= 3) cp_wait<3>();
else if (NST - 1 - i == 2) cp_wait<2>();
else if (NST - 1 - i == 1) cp_wait<1>();
else cp_wait<0>();
__syncthreads();
if (i == 0) G111S(1, clock64());
const int kr = i * SR + s * TR;
if (s < NW) {
if (kr + TR <= n_c) step(kr, std::false_type{});
else if (kr < n_c) step(kr, std::true_type{});
}
}
if (last && s == NWR - 1) {
const uint8_t* kn = smem + S::OFF_N + h * 64;
const uint8_t* vn = kn + 128;
#pragma unroll
for (int j = 0; j < 2; j++) {
const uint8_t* qr = Qs + (h * 8 + 2 * t + j) * 64;
float dot = 0.f;
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t qh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(qr + 16 * c + 2 * g));
const uint32_t kh2 = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(kn + 16 * c + 2 * g));
const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&qh));
const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kh2));
dot = fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y, dot));
}
dot += __shfl_xor_sync(0xffffffffu, dot, 4);
dot += __shfl_xor_sync(0xffffffffu, dot, 8);
dot += __shfl_xor_sync(0xffffffffu, dot, 16);
const float mnew = fmaxf(m[j], dot * scale);
const float alpha = exp2f(m[j] - mnew);
const float p = exp2f(fmaf(dot, scale, -mnew));
m[j] = mnew;
l[j] = l[j] * alpha + (g == 0 ? p : 0.f);
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t vh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(vn + 16 * c + 2 * g));
const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
o[c][j] = fmaf(o[c][j], alpha, p * vf.x);
o[c][2 + j] = fmaf(o[c][2 + j], alpha, p * vf.y);
}
}
}
#pragma unroll
for (int j = 0; j < 2; j++) {
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
}
G111S(2, clock64());
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
if (s < NW || (NW < 8 && last && s == NW)) {
#pragma unroll
for (int j = 0; j < 2; j++) {
const int own = (2 * t + j) * OWN, rec = s < NW ? rank * NW + s : NW * C;
const uint32_t rbar = mapa(bar, own);
const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 256 + 8 * g, own);
#pragma unroll
for (int c = 0; c < 4; c++) push2(ro + 64 * c, o[c][j], o[c][2 + j], rbar);
if (g == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, own), m[j], l[j], rbar);
}
}
G111S(3, clock64());
if (!owner) {
G111S(5, clock64());
G111S(9, gtime());
return;
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
G111S(4, clock64());
constexpr int NK = (NREC + 15) / 16;
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < NK; k++)
if (qd + 16 * k < NREC) M = fmaxf(M, Rml[qd + 16 * k].x);
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < NK; k++) {
const int rec = mgrp + 16 * k;
if (rec < NREC) {
const float2 ml = Rml[rec];
const float w = exp2f(ml.x - M);
ls += w * ml.y;
const float4 v = *reinterpret_cast<const float4*>(Ro + rec * 64 + 4 * qd);
acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
}
}
float4* gpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
float* lpart = reinterpret_cast<float*>(smem + S::OFF_PART + 256 * 16);
gpart[tid] = acc;
lpart[tid] = ls;
__syncthreads();
if (mgrp == 0) {
#pragma unroll
for (int k = 1; k < 16; k++) {
const float4 v = gpart[tid + 16 * k];
acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
ls += lpart[tid + 16 * k];
}
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)b * 1024 + mrow * 64 + qd * 4) = pk;
}
G111S(5, clock64());
G111S(9, gtime());
}
template <int C, int NW, int TR>
void launch_head(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
constexpr int SMEM = HeadShape<C, NW, TR>::SMEM;
auto kern = slide_head_kernel<C, NW, TR>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * 2 * C, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
if (g_pdl) {
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 2;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
(uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_head launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int NW, int TR>
struct HeadVtShape {
static constexpr int W = 2048;
static constexpr int PER = (W + C - 1) / C;
static constexpr int SR = NW * TR;
static constexpr int NST = (PER + SR - 1) / SR;
static constexpr int SLOTS = (8 + C - 1) / C;
static constexpr int NREC = NW * C;
static constexpr int RING = NST * SR * 128;
static constexpr int OFF_V = RING;
static constexpr int OFF_Q = 2 * RING;
static constexpr int OFF_RO = OFF_Q + 16 * 64;
static constexpr int OFF_RML = OFF_RO + SLOTS * NREC * 64 * 4;
static constexpr int OFF_PART = (OFF_RML + SLOTS * NREC * 8 + 15) / 16 * 16;
static constexpr int OFF_BAR = OFF_PART + 128 * 20;
static constexpr int SMEM = OFF_BAR + 16;
};
template <int C, int NW, int TR, int MINB>
__global__ void __launch_bounds__(256, MINB) slide_headvt_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = HeadVtShape<C, NW, TR>;
constexpr int W = S::W, SR = S::SR, NST = S::NST, RPT = SR / 64, NREC = S::NREC, SLOTS = S::SLOTS, GPS = 16 / SLOTS;
static_assert(SR % 64 == 0 && NST <= 4 && SLOTS <= 2, "head split shape");
G111ENTRY
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int cl = blockIdx.x / C;
const int kh = cl & 1;
const int row = cl >> 1;
const int b = cl >> 4;
const int jt = row & 7;
const int nblk = jt + 1;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - nblk);
const int per = (ncached + nblk + C - 1) / C;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
const int n_c = hi - lo;
const int n_t = n_c + (last ? nblk : 0);
const int c0 = seq - ncached + lo;
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NST][RPT];
#pragma unroll
for (int i = 0; i < NST; i++)
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int kr = i * SR + (tid >> 2) + 64 * u;
pg[i][u] = kr < n_c ? __ldg(pt + kr) : 0;
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int job = tid >> 3;
const int njobs = last ? 8 + 2 * nblk : 8;
const int bi = (job - 8) >> 1;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
uint4 raw = make_uint4(0, 0, 0, 0);
int64_t loc = 0;
if (job < njobs) {
const int col = job < 8 ? (8 * kh + job) * 64 : ((job & 1) ? 1152 : 1024) + kh * 64;
const int qrow = job < 8 ? row : b * 8 + bi;
raw = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)qrow * 2304 + col) + part);
if (job >= 8) loc = __ldg(cache_loc + row);
}
const int owned = rank < 8 ? (7 - rank) / C + 1 : 0;
const bool owner = owned > 0;
const int mgrp = tid >> 4, qd = tid & 15;
const int mslot = mgrp / GPS, sg = mgrp % GPS;
const int mrow = 8 * kh + rank + C * mslot;
uint2 graw = make_uint2(0, 0);
if (sg == 0 && mslot < owned) graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)row * 2304 + 1280 + mrow * 64) + qd);
if (tid == 0 && owner) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NREC * 264));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
#pragma unroll
for (int i = 0; i < NST; i++) {
if (i * SR < n_t) {
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int kr = i * SR + (tid >> 2) + 64 * u;
const int ch = tid & 3;
const int nb = kr < n_c ? 16 : 0;
if (kr >= n_c && kr < n_t) continue;
const int64_t src = (int64_t)pg[i][u] * 128 + kh * 64 + ch * 16;
const uint32_t off = kr * 128 + (((kh * 4 + ch) ^ (kr & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
}
}
asm volatile("cp.async.commit_group;\n" ::);
}
{
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= 8 && (job & 1);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job < njobs) {
float mul = 1.0f / vsc;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + (job < 8 ? jt : bi));
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < 8 ? 1.0f : 1.0f / ksc;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < 8) {
*reinterpret_cast<uint2*>(Qs + (8 * kh + job) * 64 + part * 8) = q8;
} else {
const int rr = n_c + bi;
if (bi == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((kh * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
(part & 1) * 8) = q8;
}
}
}
__syncthreads();
const int h = kh;
const int s = warp;
const float scale = qk_scale * ksc;
float sig[4];
{
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
sig[0] = 1.0f / (1.0f + __expf(-g0.x));
sig[1] = 1.0f / (1.0f + __expf(-g0.y));
sig[2] = 1.0f / (1.0f + __expf(-g1.x));
sig[3] = 1.0f / (1.0f + __expf(-g1.y));
}
uint32_t qb[4][2];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 64);
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint32_t w0 = q0[kq * 4 + t];
qb[kq][0] = e4m3x2_to_h2(w0);
qb[kq][1] = e4m3x2_to_h2(w0 >> 16);
}
}
const int lr = lane & 7, li = lane >> 3;
const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int e = 0; e < 4; e++) o[c][e] = 0.f;
auto step = [&](const int kr, auto masked) {
constexpr int NU = TR / 16;
float sc[NU][4];
#pragma unroll
for (int u = 0; u < NU; u++) {
uint32_t ka[2][4];
ldsm4(ka[0], koff0 + (kr + 16 * u) * 128);
ldsm4(ka[1], koff1 + (kr + 16 * u) * 128);
#pragma unroll
for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
}
if constexpr (decltype(masked)::value) {
const bool ok0 = kr + 16 * u + g < n_t, ok1 = kr + 16 * u + 8 + g < n_t;
sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
}
}
float alpha[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
float mx = -INFINITY;
#pragma unroll
for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
const float mnew = fmaxf(m[j], mx * scale);
alpha[j] = exp2f(m[j] - mnew);
m[j] = mnew;
float sum = 0.f;
#pragma unroll
for (int u = 0; u < NU; u++) {
sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
sum += sc[u][j] + sc[u][2 + j];
}
l[j] = l[j] * alpha[j] + sum;
}
#pragma unroll
for (int c = 0; c < 4; c++) {
o[c][0] *= alpha[0];
o[c][1] *= alpha[1];
o[c][2] *= alpha[0];
o[c][3] *= alpha[1];
}
#pragma unroll
for (int u = 0; u < NU; u++) {
const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
uint32_t va[4];
ldsm4t(va, (jj ? koff1 : koff0) + S::OFF_V + (kr + 16 * u) * 128);
#pragma unroll
for (int cc = 0; cc < 2; cc++) {
const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
mma_f16(o[2 * jj + cc], a, b0, b1);
}
}
}
};
#pragma unroll
for (int i = 0; i < NST; i++) {
if constexpr (NST == 1) cp_wait<0>();
else if (NST - 1 - i >= 3) cp_wait<3>();
else if (NST - 1 - i == 2) cp_wait<2>();
else if (NST - 1 - i == 1) cp_wait<1>();
else cp_wait<0>();
__syncthreads();
if (i == 0) G111S(1, clock64());
const int kr = i * SR + s * TR;
if (s < NW) {
if (kr + TR <= n_t) step(kr, std::false_type{});
else if (kr < n_t) step(kr, std::true_type{});
}
}
#pragma unroll
for (int j = 0; j < 2; j++) {
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
}
G111S(2, clock64());
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
if (s < NW) {
#pragma unroll
for (int j = 0; j < 2; j++) {
const int R = 2 * t + j;
const int own = R % C;
const int rec = (R / C) * NREC + rank * NW + s;
const uint32_t rbar = mapa(bar, own);
const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 256 + 8 * g, own);
#pragma unroll
for (int c = 0; c < 4; c++) push2(ro + 64 * c, o[c][j], o[c][2 + j], rbar);
if (g == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, own), m[j], l[j], rbar);
}
}
G111S(3, clock64());
if (!owner) {
G111S(5, clock64());
G111S(9, gtime());
return;
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
G111S(4, clock64());
const int sv = mslot < owned ? mslot : 0;
const float2* Rs = Rml + sv * NREC;
const float* Os = Ro + sv * NREC * 64;
constexpr int NK = (NREC + 15) / 16, NG = (NREC + GPS - 1) / GPS;
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < NK; k++)
if (qd + 16 * k < NREC) M = fmaxf(M, Rs[qd + 16 * k].x);
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < NG; k++) {
const int rec = sg + GPS * k;
if (rec < NREC) {
const float2 ml = Rs[rec];
const float w = exp2f(ml.x - M);
ls += w * ml.y;
const float4 v = *reinterpret_cast<const float4*>(Os + rec * 64 + 4 * qd);
acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
}
}
float4* gpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
float* lpart = reinterpret_cast<float*>(smem + S::OFF_PART + 128 * 16);
constexpr int WPS = 8 / SLOTS, HW = WPS / 2;
auto fold = [&]() {
acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16);
acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16);
acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
ls += __shfl_xor_sync(0xffffffffu, ls, 16);
};
fold();
if (lane < 16) {
gpart[warp * 16 + qd] = acc;
lpart[warp * 16 + qd] = ls;
}
__syncthreads();
if (warp % WPS == 0 && mslot < owned) {
const int w0 = warp + (lane >> 4) * HW;
acc = gpart[w0 * 16 + qd];
ls = lpart[w0 * 16 + qd];
#pragma unroll
for (int k = 1; k < HW; k++) {
const float4 v = gpart[(w0 + k) * 16 + qd];
acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
ls += lpart[(w0 + k) * 16 + qd];
}
fold();
}
if (sg == 0 && mslot < owned) {
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)row * 1024 + mrow * 64 + qd * 4) = pk;
}
G111S(5, clock64());
G111S(9, gtime());
}
template <int C, int NW, int TR, int MINB, int PAD>
cudaLaunchConfig_t headvt_config(int batch, cudaStream_t stream, cudaLaunchAttribute* attr) {
constexpr int SMEM = HeadVtShape<C, NW, TR>::SMEM > PAD ? HeadVtShape<C, NW, TR>::SMEM : PAD;
auto kern = slide_headvt_kernel<C, NW, TR, MINB>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * 16 * C, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
return cfg;
}
template <int C, int NW, int TR, int MINB, int PAD>
int headvt_clusters() {
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = headvt_config<C, NW, TR, MINB, PAD>(1, nullptr, attr);
int n = 0;
cudaOccupancyMaxActiveClusters(&n, slide_headvt_kernel<C, NW, TR, MINB>, &cfg);
return n;
}
template <int C, int NW, int TR, int MINB, int PAD>
void launch_headvt(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
auto kern = slide_headvt_kernel<C, NW, TR, MINB>;
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = headvt_config<C, NW, TR, MINB, PAD>(batch, stream, attr);
if (g_pdl) {
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 2;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
(uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_headvt launch failed: ") + cudaGetErrorString(err));
}
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgmma_e4m3_n8(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_e4m3_n8_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
__device__ __forceinline__ void store_pt8w(uint32_t pt, const float* p, int warp, int lane) {
const int g = lane >> 2;
const uint32_t x = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[0], p[1]), __NV_SATFINITE, __NV_E4M3) |
((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[2], p[3]), __NV_SATFINITE, __NV_E4M3) << 16);
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 4);
const uint32_t w = (g & 1) ? prmt(y, x, 0x7351) : prmt(x, y, 0x6240);
const int c = 2 * (lane & 3) + (g & 1), sb = 16 * warp + 4 * (g >> 1);
asm volatile("st.shared.u32 [%0], %1;" :: "r"(pt + c * 128 + (((sb >> 4) ^ c) << 4) + (sb & 15)), "r"(w) : "memory");
}
__device__ __forceinline__ void vt_frag(uint32_t* a, uint32_t vst, int h, int warp, int lane) {
const int ri = lane & 7;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const int key = 32 * kk + lane;
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vst + key * 128 + (((4 * h + warp) ^ ri) << 4)));
a[4 * kk] = prmt(r0, r1, 0x6420);
a[4 * kk + 1] = prmt(r0, r1, 0x7531);
a[4 * kk + 2] = prmt(r2, r3, 0x6420);
a[4 * kk + 3] = prmt(r2, r3, 0x7531);
}
}
constexpr float PSHIFT = 6.f;
__device__ __forceinline__ float pow2i(float d) {
const float t = fmaxf(d, -127.f) + 12582912.f;
return __int_as_float((__float_as_int(t) << 23) + (127 << 23));
}
__device__ __forceinline__ void wgmma_e4m3_n16_h(uint32_t* d, uint64_t da, uint64_t db, int acc) {
if (acc == 0)
asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, 0, 1, 1;\n"
: "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "l"(da), "l"(db));
else
asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f16.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, 1, 1, 1;\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "l"(da), "l"(db));
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
uint32_t r;
asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
__device__ __forceinline__ uint32_t h2of(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}
__device__ __forceinline__ float2 f2ofh(uint32_t v) {
float2 r;
asm("{\n.reg .f16 a, b;\nmov.b32 {a, b}, %2;\ncvt.f32.f16 %0, a;\ncvt.f32.f16 %1, b;\n}" : "=f"(r.x), "=f"(r.y) : "r"(v));
return r;
}
__device__ __forceinline__ uint32_t lin_h4n(uint32_t h0, uint32_t h1, uint32_t a2, uint32_t c2) {
h0 = hmax2u(hfma2u(h0, a2, c2), 0x66006600u);
h1 = hmax2u(hfma2u(h1, a2, c2), 0x66006600u);
return prmt(h0, h1, 0x6420);
}
__device__ __forceinline__ void store_pt8x(uint32_t pt, uint32_t x, int warp, int lane) {
const int g = lane >> 2;
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 4);
const uint32_t w = (g & 1) ? prmt(y, x, 0x7351) : prmt(x, y, 0x6240);
const int c = 2 * (lane & 3) + (g & 1), sb = 16 * warp + 4 * (g >> 1);
asm volatile("st.shared.u32 [%0], %1;" :: "r"(pt + c * 128 + (((sb >> 4) ^ c) << 4) + (sb & 15)), "r"(w) : "memory");
}
template <int C, int NS, int TR, int RC=1, bool ALIAS=false, bool LOCAL=false, bool TWOBUF=false, bool WHOLE=false>
struct FlatShape {
static constexpr int PN=LOCAL?1:NS;
static constexpr int W = 2048, ROWS = 16, SR = NS * TR;
static constexpr int PER = (W + C - 1) / C;
static constexpr int NST = (PER + SR - 1) / SR;
static constexpr int KV_ST = (TWOBUF && !WHOLE) ? 1 : NST;
static constexpr int OFF_V = KV_ST * SR * 128;
static constexpr int OFF_Q = 2 * OFF_V;
static constexpr int OFF_N = OFF_Q + 2048;
static constexpr int OFF_RO = ALIAS ? 0 : OFF_N + 256;
static constexpr int RS_F = (ALIAS || TWOBUF) ? 64 : 68;
static constexpr int OFF_RML = ALIAS ? OFF_N + 256 : OFF_RO + RC * PN * 16 * RS_F * 4;
static constexpr int OFF_BAR = OFF_RML + (ALIAS ? 1 : RC) * PN * 16 * 8;
static constexpr int SMEM = OFF_BAR + 16;
};
__device__ __forceinline__ void e72_mma_fp8(float* acc,const uint32_t* key,uint32_t qlo,uint32_t qhi) {
asm volatile(
"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
"{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
: "r"(key[0]), "r"(key[1]), "r"(key[2]), "r"(key[3]), "r"(qlo), "r"(qhi));
}
template <int C, int NS, int TR, int MINB, int MERGEMODE, int TAIL=0>
__global__ void __launch_bounds__(64 * NS, MINB) flat_slide_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale, float* __restrict__ parts, float2* __restrict__ mls, unsigned* __restrict__ tickets) {
constexpr int CL=(MERGEMODE&32768)?C:(MERGEMODE&512)?4:(MERGEMODE&256)?2:1, GC=C/CL;
using S = FlatShape<C, NS, TR, (MERGEMODE&1024)?CL:1, (MERGEMODE&524288)!=0, (MERGEMODE&16777216)!=0, ((MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0), (C==16 && NS==1 && (MINB==7 || MINB==8))>;
constexpr bool TWO_BUF=(MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0;
constexpr bool WHOLE=C==16 && NS==1 && (MINB==7 || MINB==8);
constexpr bool FAST_ADDR=(MERGEMODE&32768)!=0 && (MERGEMODE&256)!=0;
constexpr bool EARLY_K1=TWO_BUF && !WHOLE && (MERGEMODE&33554432)!=0;
constexpr bool EARLY_V1=TWO_BUF && !WHOLE && (MERGEMODE&8388608)!=0;
constexpr bool CONTIG_32=TWO_BUF && (MERGEMODE&128)!=0;
constexpr bool DIST_Q=TWO_BUF && (MERGEMODE&67108864)!=0;
constexpr bool EARLY_GATE=TWO_BUF && (MERGEMODE&65536)!=0;
constexpr bool TREE_MERGE=(MERGEMODE<0);
constexpr bool WIDE_FOLD=C==16 && NS==1 && (MINB==6 || MINB==7 || MINB==8);
constexpr bool LOCAL_FOLD=(MERGEMODE&16777216)!=0;
constexpr bool NOL=(MERGEMODE&32768)!=0 && !(MERGEMODE&262144) && !LOCAL_FOLD;
constexpr int PN=LOCAL_FOLD?1:NS;
static_assert(!LOCAL_FOLD || ((MERGEMODE&32768) && NS==4 && C==8
&& !(MERGEMODE&(524288|1024))), "local fold requires direct C8 NS4 without alias or leader");
static_assert(!LOCAL_FOLD || S::OFF_V>=NS*16*(68*4+8),
"consumed K storage must hold local O and m/l scratch");
constexpr bool RO_ALIAS=(MERGEMODE&524288)!=0;
constexpr int RS=(RO_ALIAS||TWO_BUF)?64:68;
constexpr bool RO_PAD=RO_ALIAS && (MERGEMODE&1048576)!=0;
static_assert(!RO_PAD || RO_ALIAS,"padded split records require first-stage aliasing");
static_assert(!RO_PAD || S::SR*128>=NS*16*34*4,"each first stage must hold padded half-records");
static_assert(!RO_ALIAS || ((MERGEMODE&32768) && (MERGEMODE&2048) && !(MERGEMODE&1024)
&& NS==4 && (TR==32 || TR==64)), "alias requires direct NS4/TR32-or64 K/V pipeline");
static_assert(!RO_ALIAS || S::SR*128>=NS*16*64*4,
"the first K stage must hold every received O record");
constexpr int VT = 0, ST = S::NST + 1;
constexpr bool PIPEKV = (MERGEMODE & 2048) != 0;
constexpr bool STAGGER=(!WHOLE || MINB==8) && (MERGEMODE&536870912)!=0;
constexpr bool PV_PUSH=(MERGEMODE&32768) && (MERGEMODE&32);
static_assert(!PV_PUSH || (((C==8 && NS==2)||(C==16 && NS==1)) && TR==64 && S::NST==2 && PIPEKV
&& !RO_ALIAS && !LOCAL_FOLD && !(MERGEMODE&1024)),
"PV fragment push requires direct C8 NS2 TR64 nonaliased two-stage PIPEKV");
static_assert(!(MERGEMODE&16) || STAGGER,"first-K query overlap requires stagger");
constexpr bool LOOKAHEAD=!TWO_BUF && (MERGEMODE&8388608)!=0;
static_assert(!STAGGER || (PIPEKV && S::NST==2 && !LOOKAHEAD), "stagger uses two interleaved K/V stages");
static_assert(!LOOKAHEAD || (PIPEKV && S::NST==2 && !RO_ALIAS), "two-tile lookahead needs two nonaliased stages");
static_assert(!PIPEKV || S::NST <= 4, "K/V pipeline needs at most eight async groups");
constexpr int PR = 8 * NS;
constexpr int W = S::W, ROWS = S::ROWS, SR = S::SR, NST = S::NST, RPT = SR / PR;
constexpr int NT = TR / 8, KS = TR / 16;
constexpr int JOBS = VT ? ROWS + 32 : ROWS + 4;
static_assert(VT == 0 || ST >= NST);
constexpr int JIT = (JOBS + PR - 1) / PR;
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
auto ro_offset = [&](const int rec,const int dim) {
if constexpr(RO_PAD) return (dim>=32?S::OFF_V:0)+(rec*34+(dim&31))*4;
else return S::OFF_RO+(rec*RS+dim)*4;
};
auto ro_ptr = [&](const int rec,const int dim) {
return reinterpret_cast<float*>(smem+ro_offset(rec,dim));
};
auto ro_shared = [&](const int rec,const int dim) {
return sbase+ro_offset(rec,dim);
};
auto ro_load2 = [&](const int rec,const int dim) {
if constexpr(RO_PAD) {
float2 v;
asm volatile("ld.shared.v2.f32 {%0,%1},[%2];"
:"=f"(v.x),"=f"(v.y):"r"(ro_shared(rec,dim)));
return v;
} else return *reinterpret_cast<const float2*>(Ro+rec*RS+dim);
};
auto ro_load4 = [&](const int rec,const int dim) {
if constexpr(RO_PAD) {
const float2 lo=ro_load2(rec,dim),hi=ro_load2(rec,dim+2);
return make_float4(lo.x,lo.y,hi.x,hi.y);
} else return *reinterpret_cast<const float4*>(Ro+rec*RS+dim);
};
const int rank = (MERGEMODE & 8) ? blockIdx.y : blockIdx.x % C;
const int r = (MERGEMODE & 8) ? blockIdx.x : blockIdx.x / C;
const int b = VT ? r >> 3 : r;
const int jt = VT ? r & 7 : 0;
const int nblk = jt + 1;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int cr=rank%CL;
if constexpr ((MERGEMODE & 64) && !(MERGEMODE & 32768)) if(tid==0) asm volatile("prefetch.global.L2 [%0];"::"l"(tickets+b*((!(MERGEMODE&32768)&&(MERGEMODE&2))?32:1)):"memory");
float ksc,vsc;
float4 inv;
const int njobs = last ? (VT ? ROWS + 4 * nblk : JOBS) : ROWS;
uint4 raw[JIT];
int64_t loc[JIT];
constexpr int GATE_ROUNDS = 16 / (4 * NS);
uint2 gate_raw[GATE_ROUNDS];
constexpr int WF_OWN=16/CL, WF_ROUNDS=(WF_OWN+2*NS-1)/(2*NS);
uint32_t warp_gate[WF_ROUNDS];
float iv_lane = 0.f;
uint32_t q_raw32 = 0, k_raw32 = 0, v_raw32 = 0;
uint32_t wide_k[2], wide_v[2];
int64_t loc0 = 0;
auto load_inputs = [&]() {
ksc=__ldg(ksp);vsc=__ldg(vsp);
if constexpr (DIST_Q) {
iv_lane = __ldg(inv_freq + lane);
asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr(C==16 && NS==1) {
if(warp==0) q_raw32=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)r*2304+cr*64)+lane);
else if(last) {
#pragma unroll
for(int kh=0;kh<2;kh++) {
wide_k[kh]=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)r*2304+1024+kh*64)+lane);
wide_v[kh]=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)r*2304+1152+kh*64)+lane);
}
loc0=__ldg(cache_loc+r);
}
if(tid<16) gate_raw[0]=__ldg(reinterpret_cast<const uint2*>(qkv+(int64_t)b*2304+1280+cr*64)+(tid&15));
} else {
if (warp < 2) {
q_raw32 = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)r * 2304 + (2 * cr + warp) * 64) + lane);
} else if (last) {
const int kh = warp - 2;
k_raw32 = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)r * 2304 + 1024 + kh * 64) + lane);
v_raw32 = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)r * 2304 + 1152 + kh * 64) + lane);
loc0 = __ldg(cache_loc + r);
}
if (tid < 32) {
const int R = (tid >> 4) * CL + cr, qd = tid & 15;
gate_raw[0] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)b * 2304 + 1280 + R * 64) + qd);
}
}
return;
}
inv=__ldg(reinterpret_cast<const float4*>(inv_freq) + part);
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + PR * it;
int col, row = r;
if (job < ROWS) col = job * 64;
else if (VT) {
const int kj = job - ROWS, sub = kj & 3;
row = b * 8 + (kj >> 2);
col = sub < 2 ? 1024 + sub * 64 : 1152 + (sub - 2) * 64;
} else if (job < ROWS + 2) col = 1024 + (job - ROWS) * 64;
else col = 1152 + (job - ROWS - 2) * 64;
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)row * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + r);
}
}
static_assert(!(MERGEMODE&262144) || ((MERGEMODE&32768) && !(MERGEMODE&1024)),
"warp fold requires distributed direct DSMEM ownership");
if constexpr(MERGEMODE&262144) {
#pragma unroll
for(int wi=0;wi<WF_ROUNDS;wi++) {
const int ws=(tid>>5)+wi*(2*NS),wr=ws*CL+cr;
if(ws<WF_OWN)
warp_gate[wi]=__ldg(reinterpret_cast<const uint32_t*>(
qkv+(int64_t)b*2304+1280+wr*64)+lane);
}
}
#pragma unroll
for (int it=0;it<GATE_ROUNDS;it++) {
const int R=(MERGEMODE&32768)?((tid>>4)+it*(4*NS))*CL+cr:(tid>>4)+it*(4*NS),qd=tid&15;
if(R<16) gate_raw[it]=__ldg(reinterpret_cast<const uint2*>(qkv+(int64_t)b*2304+1280+R*64)+qd);
}
};
int seq = __ldg(seq_lens + b);
if constexpr(MERGEMODE&4194304) {
load_inputs();
asm volatile("" : "+r"(seq) :: "memory");
}
const int ncached = min(seq, W - nblk);
const int per = (ncached + nblk + C - 1) / C;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
const int n_c = hi - lo;
const int n_t = n_c + (VT && last ? nblk : 0);
const int c0 = seq - ncached + lo;
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NST][RPT], pg_warp[NST][(RPT+7)/8];
if constexpr(MERGEMODE&2097152) {
static_assert((MERGEMODE&131072), "cooperative pages use pair-warp rows");
if constexpr(FAST_ADDR) {
#pragma unroll
for(int i=0;i<NST;i++) {
const int row=CONTIG_32 ? (i*SR + 32*warp + 4*part + (lane>>3)) : (i*SR+(tid>>6)*TR+((tid&63)>>3)+8*part);
pg_warp[i][0]=(row<n_c)?__ldg(pt+row):0;
}
} else {
#pragma unroll
for(int i=0;i<NST;i++) {
#pragma unroll
for(int j=0;j<(RPT+7)/8;j++) {
const int row=i*SR+(warp>>1)*TR+(warp&1)*4+(lane&3)+8*(lane>>2)+64*j;
pg_warp[i][j]=(lane+32*j<4*RPT && row<n_c)?__ldg(pt+row):0;
}
}
}
} else {
#pragma unroll
for (int i = 0; i < NST; i++)
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int row = i * SR + ((MERGEMODE&131072)?(tid>>6)*TR+((tid&63)>>3)+8*u:(tid>>3)+PR*u);
pg[i][u] = row < n_c ? __ldg(pt + row) : 0;
}
}
if constexpr(!(MERGEMODE&4194304)) load_inputs();
if constexpr(CL>1) {
const uint32_t bar=sbase+S::OFF_BAR;
if(tid==0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(bar),"r"(16*PN*264*((MERGEMODE&1024)?CL:1)));
if constexpr(DIST_Q) {
const uint32_t qbar=sbase+S::OFF_BAR+8;
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"::"r"(qbar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2048;"::"r"(qbar));
}
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
if constexpr(!RO_ALIAS) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
}
constexpr bool HELD_SRC = !TWO_BUF && (MERGEMODE&128)!=0;
static_assert(!HELD_SRC || (PIPEKV && !LOOKAHEAD),
"held addresses require matching K-then-V stage issues");
int64_t held_src[HELD_SRC?NST:1][RPT];
auto issue_kv = [&](const int i, auto values) {
if constexpr (FAST_ADDR && CONTIG_32) {
const int sub = lane >> 3;
const int lr_base = 32 * warp + sub;
const uint8_t* base_ptr = (decltype(values)::value ? vc : kc) + part * 16;
const uint32_t sb_common = sbase + ((TWO_BUF && !WHOLE) ? 0 : i * SR * 128) + (decltype(values)::value ? S::OFF_V : 0) + lr_base * 128;
const uint32_t sb0 = sb_common + ((part ^ sub) << 4);
const uint32_t sb1 = sb_common + ((part ^ sub ^ 4) << 4);
const int rem = n_c - (i * SR + lr_base);
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int nb = (4 * u < rem) ? 16 : 0;
const int page = __shfl_sync(0xffffffffu, pg_warp[i][0], u, 8);
const uint8_t* gptr;
asm("mad.wide.s32 %0, %1, 128, %2;" : "=l"(gptr) : "r"(page), "l"(base_ptr));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(((u & 1) ? sb1 : sb0) + u * 512), "l"(gptr), "r"(nb));
}
} else if constexpr (FAST_ADDR) {
const int lr_base = (MERGEMODE&131072) ? ((tid>>6)*TR+((tid&63)>>3)) : (tid>>3);
const uint8_t* base_ptr = (decltype(values)::value ? vc : kc) + part * 16;
const uint32_t sb_stage = sbase + ((TWO_BUF && !WHOLE) ? 0 : i * SR * 128) + (decltype(values)::value ? S::OFF_V : 0) + lr_base * 128 + ((part ^ (lr_base & 7)) << 4);
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int lr = lr_base + 8 * u;
const int nb = i * SR + lr < n_c ? 16 : 0;
const int page = __shfl_sync(0xffffffffu, pg_warp[i][0], u, 8);
const uint8_t* gptr;
asm("mad.wide.s32 %0, %1, 128, %2;" : "=l"(gptr) : "r"(page), "l"(base_ptr));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sb_stage + u * 1024), "l"(gptr), "r"(nb));
}
} else {
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int lr = (MERGEMODE&131072)?(tid>>6)*TR+((tid&63)>>3)+8*u:(tid>>3)+PR*u;
const int nb = i * SR + lr < n_c ? 16 : 0;
int64_t src;
if constexpr(HELD_SRC && decltype(values)::value) {
src=held_src[i][u];
} else {
src=(int64_t)((MERGEMODE&2097152)?__shfl_sync(0xffffffffu,pg_warp[i][u/8],4*(u%8)+(lane>>3)):pg[i][u]) * 128 + part * 16;
if constexpr(HELD_SRC) held_src[i][u]=src;
}
const uint32_t off = (((TWO_BUF && !WHOLE) ? 0 : i * SR) + lr) * 128 + ((part ^ (lr & 7)) << 4);
if constexpr(decltype(values)::value)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
else
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
}
}
};
auto issue = [&](const int i) {
#pragma unroll
for (int u = 0; u < RPT; u++) {
const int lr = (MERGEMODE&131072)?(tid>>6)*TR+((tid&63)>>3)+8*u:(tid>>3)+PR*u;
const int nb = i * SR + lr < n_c ? 16 : 0;
if (VT && i * SR + lr >= n_c && i * SR + lr < n_t) continue;
const int64_t src = (int64_t)((MERGEMODE&2097152)?__shfl_sync(0xffffffffu,pg_warp[i][u/8],4*(u%8)+(lane>>3)):pg[i][u]) * 128 + part * 16;
const uint32_t off = ((i % ST) * SR + lr) * 128 + ((part ^ (lr & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + off), "l"(kc + src), "r"(nb));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src), "r"(nb));
}
};
#pragma unroll
for (int i = 0; i < (PIPEKV ? 0 : ST - 1); i++) {
if (i < NST && i * SR < n_t) issue(i);
asm volatile("cp.async.commit_group;\n" ::);
}
if constexpr(LOOKAHEAD) {
#pragma unroll
for(int i=0;i<NST;i++) {
if(i*SR<n_t) issue_kv(i,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
#pragma unroll
for(int i=0;i<NST;i++) {
if(i*SR<n_t) issue_kv(i,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
} else if constexpr(PIPEKV) {
#pragma unroll
for(int i=0;i<(STAGGER?1:NST);i++) {
if(i*SR<n_t) issue_kv(i,std::false_type{});
asm volatile("cp.async.commit_group;\n":::"memory");
if constexpr(!(MERGEMODE&16)) {
if(i*SR<n_t) issue_kv(i,std::true_type{});
asm volatile("cp.async.commit_group;\n":::"memory");
}
}
}
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
if constexpr (DIST_Q) {
if constexpr(C==16 && NS==1) {
auto rounded = [&](uint32_t raw, float mul) {
const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
float ss=f.x*f.x+f.y*f.y;
#pragma unroll
for(int d=1;d<32;d*=2) ss+=__shfl_xor_sync(0xffffffffu,ss,d);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f), ang=(float)seq*iv_lane;
const float turns=rintf(ang*0.15915494309189535f);
const float red=fmaf(turns,1.7484555314695172e-7f,fmaf(-turns,6.2831854820251465f,ang));
const float sn=__sinf(red),cs=__cosf(red),e=f.x*rn,o=f.y*rn;
const uint32_t q2=f2_to_e4m3x2((e*cs-o*sn)*mul,(e*sn+o*cs)*mul);
const uint32_t q4=q2|(__shfl_down_sync(0xffffffffu,q2,1)<<16);
return make_uint2(__shfl_sync(0xffffffffu,q4,4*part),__shfl_sync(0xffffffffu,q4,4*part+2));
};
uint4 qr=make_uint4(0u,0u,0u,0u);
if(warp==0) {
const float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw32));
float ss=f.x*f.x+f.y*f.y;
#pragma unroll
for(int d=1;d<32;d*=2) ss+=__shfl_xor_sync(0xffffffffu,ss,d);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f), ang=(float)seq*iv_lane;
const float turns=rintf(ang*0.15915494309189535f);
const float red=fmaf(turns,1.7484555314695172e-7f,fmaf(-turns,6.2831854820251465f,ang));
const float sn=__sinf(red),cs=__cosf(red),e=f.x*rn,o=f.y*rn;
const uint32_t q2=bf16q_h2(e*cs-o*sn,e*sn+o*cs,qk_scale * 5.545177444479562f);
qr=make_uint4(__shfl_sync(0xffffffffu,q2,4*part),__shfl_sync(0xffffffffu,q2,4*part+1),__shfl_sync(0xffffffffu,q2,4*part+2),__shfl_sync(0xffffffffu,q2,4*part+3));
}
if(warp==1 && last) {
#pragma unroll
for(int kh=0;kh<2;kh++) {
const uint2 kr=rounded(wide_k[kh],kinv);
const float2 vf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wide_v[kh]));
const uint32_t v2=f2_to_e4m3x2(vf.x*vinv,vf.y*vinv);
const uint32_t v4=v2|(__shfl_down_sync(0xffffffffu,v2,1)<<16);
const uint2 vr=make_uint2(__shfl_sync(0xffffffffu,v4,4*part),__shfl_sync(0xffffffffu,v4,4*part+2));
if(lane<8) {
*reinterpret_cast<uint2*>(kc+loc0*128+kh*64+part*8)=kr;
*reinterpret_cast<uint2*>(vc+loc0*128+kh*64+part*8)=vr;
*reinterpret_cast<uint2*>(smem+S::OFF_N+kh*64+part*8)=kr;
*reinterpret_cast<uint2*>(smem+S::OFF_N+128+kh*64+part*8)=vr;
}
}
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
const uint32_t qbar=sbase+S::OFF_BAR+8;
if(warp==0) {
const uint32_t qoff=sbase+S::OFF_Q+cr*128+part*16;
const int sub=lane>>3;
#pragma unroll
for(int rr=0;rr<4;rr++) push4(mapa(qoff,4*sub+rr),make_float4(__uint_as_float(qr.x),__uint_as_float(qr.y),__uint_as_float(qr.z),__uint_as_float(qr.w)),mapa(qbar,4*sub+rr));
}
if constexpr((MERGEMODE&1073741824)!=0) {
if(0<n_t) issue_kv(0,std::true_type{});
asm volatile("cp.async.commit_group;" ::: "memory");
}
asm volatile("{.reg .pred p; WIDEQ_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0; @!p bra WIDEQ_%=;}"::"r"(qbar):"memory");
if(last) __syncthreads();
} else {
uint32_t q_lo = 0, q_hi = 0;
uint4 qh4 = make_uint4(0u, 0u, 0u, 0u);
if (warp < 2 || last) {
const uint32_t raw_w = (warp < 2) ? q_raw32 : k_raw32;
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_w));
float ss = f.x * f.x + f.y * f.y;
#pragma unroll
for (int d = 1; d < 32; d *= 2) ss += __shfl_xor_sync(0xffffffffu, ss, d);
const float r_norm = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float ang = (float)seq * iv_lane;
const float k_rot = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k_rot, 1.7484555314695172e-7f, fmaf(-k_rot, 6.2831854820251465f, ang));
const float sn = __sinf(red), cs = __cosf(red);
const float e = f.x * r_norm, o_val = f.y * r_norm;
const float mul = (warp < 2) ? 1.0f : kinv;
const uint32_t q2 = f2_to_e4m3x2((e * cs - o_val * sn) * mul, (e * sn + o_val * cs) * mul);
const uint32_t q4 = q2 | (__shfl_down_sync(0xffffffffu, q2, 1) << 16);
q_lo = __shfl_sync(0xffffffffu, q4, 4 * part);
q_hi = __shfl_sync(0xffffffffu, q4, 4 * part + 2);
if (warp < 2) {
const uint32_t qh2 = bf16q_h2(e * cs - o_val * sn, e * sn + o_val * cs, qk_scale * 5.545177444479562f);
qh4 = make_uint4(__shfl_sync(0xffffffffu, qh2, 4 * part), __shfl_sync(0xffffffffu, qh2, 4 * part + 1), __shfl_sync(0xffffffffu, qh2, 4 * part + 2), __shfl_sync(0xffffffffu, qh2, 4 * part + 3));
}
if (warp >= 2) {
const int kh = warp - 2;
if (lane < 8) {
const uint2 k8 = make_uint2(q_lo, q_hi);
*reinterpret_cast<uint2*>(kc + loc0 * 128 + kh * 64 + part * 8) = k8;
*reinterpret_cast<uint2*>(smem + S::OFF_N + kh * 64 + part * 8) = k8;
}
const float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw32));
const uint32_t v2 = f2_to_e4m3x2(vf.x * vinv, vf.y * vinv);
const uint32_t v4 = v2 | (__shfl_down_sync(0xffffffffu, v2, 1) << 16);
const uint32_t v_lo = __shfl_sync(0xffffffffu, v4, 4 * part);
const uint32_t v_hi = __shfl_sync(0xffffffffu, v4, 4 * part + 2);
if (lane < 8) {
const uint2 v8 = make_uint2(v_lo, v_hi);
*reinterpret_cast<uint2*>(vc + loc0 * 128 + kh * 64 + part * 8) = v8;
*reinterpret_cast<uint2*>(smem + S::OFF_N + 128 + kh * 64 + part * 8) = v8;
}
}
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (warp < 2) {
const int q_head = 2 * cr + warp;
const uint32_t q_off = sbase + S::OFF_Q + q_head * 128 + part * 16;
const uint32_t qbar = sbase + S::OFF_BAR + 8;
const int sub = lane >> 3;
const float4 qv = make_float4(__uint_as_float(qh4.x), __uint_as_float(qh4.y), __uint_as_float(qh4.z), __uint_as_float(qh4.w));
push4(mapa(q_off, 2 * sub), qv, mapa(qbar, 2 * sub));
push4(mapa(q_off, 2 * sub + 1), qv, mapa(qbar, 2 * sub + 1));
}
if constexpr ((MERGEMODE & 1073741824) != 0) {
if (0 < n_t) issue_kv(0, std::true_type{});
asm volatile("cp.async.commit_group;" ::: "memory");
}
{
const uint32_t qbar = sbase + S::OFF_BAR + 8;
asm volatile("{.reg .pred p; QWAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0; @!p bra QWAIT_%=;}" :: "r"(qbar) : "memory");
}
if (last) __syncthreads();
}
} else {
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + PR * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const int kj = job - ROWS;
const bool is_v = VT ? job >= ROWS && (kj & 3) >= 2 : job >= ROWS + 2;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + (job < ROWS ? jt : (VT ? kj >> 2 : 0)));
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
const float qf = qk_scale * 5.545177444479562f;
*reinterpret_cast<uint4*>(Qs + job * 128 + part * 16) = make_uint4(bf16q_h2(x[0], x[1], qf), bf16q_h2(x[2], x[3], qf), bf16q_h2(x[4], x[5], qf), bf16q_h2(x[6], x[7], qf));
} else if (VT) {
const int h = kj & 1, i = kj >> 2, rr = n_c + i;
if (i == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((h * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
(part & 1) * 8) = q8;
} else {
const int h = (job - ROWS) & 1;
*reinterpret_cast<uint2*>((is_v ? vc : kc) + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + S::OFF_N + (is_v ? 128 : 0) + h * 64 + part * 8) = q8;
}
}
__syncthreads();
}
if constexpr(!(MERGEMODE&1073741824)) {
if constexpr(STAGGER) {
if constexpr(MERGEMODE&16) {
if(0<n_t) issue_kv(0,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if constexpr(!(MERGEMODE&512)) {
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if constexpr(!(MERGEMODE&(256|512))) {
if(SR<n_t) issue_kv(1,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
}
}
const int h = warp & 1;
const int s = warp >> 1;
const float scale = 0.18033688011112042f * ksc;
uint32_t qb[4][2];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + (h * 8 + g) * 128);
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint2 w = *reinterpret_cast<const uint2*>(q0 + kq * 8 + 2 * t);
qb[kq][0] = w.x;
qb[kq][1] = w.y;
}
}
const int lr = lane & 7, li = lane >> 3;
const uint32_t xoff = ((li & 1) * 8 + lr) * 128;
const uint32_t koff0 = sbase + xoff + (((h * 4 + (li >> 1)) ^ lr) << 4);
const uint32_t koff1 = sbase + xoff + (((h * 4 + 2 + (li >> 1)) ^ lr) << 4);
float m[2] = {-1e30f, -1e30f}, l[2] = {0.f, 0.f}, o[4][4];
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int e = 0; e < 4; e++) o[c][e] = 0.f;
constexpr int NU = TR / 16;
constexpr bool SPLIT_K1=!WHOLE && (MERGEMODE&32768) && (MERGEMODE&8192);
constexpr bool MID_K1=!WHOLE && (MERGEMODE&32768) && (MERGEMODE&16384);
static_assert(!SPLIT_K1 || (((C==8 && NS==2)||(C==16 && NS==1)) && TR==64 && NU==4 && NST==2
&& PIPEKV && STAGGER && (MERGEMODE&512) && (MERGEMODE&16)
&& (MERGEMODE&131072) && !(MERGEMODE&(1024|4096|524288|16777216)) && !LOOKAHEAD),
"split K1 requires direct C8 NS2 TR64 pair-warp deferred K1/V1 first-K pipeline");
static_assert(!MID_K1 || SPLIT_K1,
"mid-score K1 requires direct 8192 and deferred-K1 mode 512");
auto tile_sync = [&]() {
if constexpr(MERGEMODE&131072) {
if constexpr(TWO_BUF || FAST_ADDR) {
if (tid < 64) asm volatile("bar.sync 1, 64;":::"memory");
else asm volatile("bar.sync 2, 64;":::"memory");
} else {
asm volatile("bar.sync %0, 64;"::"r"(1+(tid>>6)):"memory");
}
} else __syncthreads();
};
float sc[NU][4];
uint32_t tail_vbase[2], tail_pro[2], tail_pbar[2];
auto raw_score = [&](float sc[][4], const int rb, const int kr, auto masked) {
constexpr bool PRELOAD_K = !TWO_BUF && (MERGEMODE&33554432)!=0;
uint32_t ktiles[PRELOAD_K?NU:1][2][4];
if constexpr(PRELOAD_K) {
#pragma unroll
for(int u=0;u<NU;u++) {
ldsm4(ktiles[u][0],koff0+(rb+16*u)*128);
ldsm4(ktiles[u][1],koff1+(rb+16*u)*128);
}
}
#pragma unroll
for (int u = 0; u < NU; u++) {
auto& ka=ktiles[PRELOAD_K?u:0];
if constexpr(!PRELOAD_K) {
ldsm4(ka[0], koff0 + (rb + 16 * u) * 128);
ldsm4(ka[1], koff1 + (rb + 16 * u) * 128);
}
if constexpr (EARLY_K1) {
if (u == NU - 1 && kr < SR) {
tile_sync();
if (SR < n_t) issue_kv(1, std::false_type{});
asm volatile("cp.async.commit_group;" ::: "memory");
}
}
#pragma unroll
for (int e = 0; e < 4; e++) sc[u][e] = 0.f;
if constexpr(MERGEMODE&134217728) {
e72_mma_fp8(sc[u],ka[0],qb[0][0],qb[0][1]);
e72_mma_fp8(sc[u],ka[1],qb[1][0],qb[1][1]);
} else {
#pragma unroll
for (int kq = 0; kq < 4; kq++) {
const uint32_t* r = ka[kq >> 1] + 2 * (kq & 1);
const uint32_t a[4] = {e4m3x2_to_h2(r[0]), e4m3x2_to_h2(r[1]), e4m3x2_to_h2(r[0] >> 16), e4m3x2_to_h2(r[1] >> 16)};
mma_f16(sc[u], a, qb[kq][0], qb[kq][1]);
}
}
if constexpr (decltype(masked)::value) {
const bool ok0 = kr + 16 * u + g < n_t, ok1 = kr + 16 * u + 8 + g < n_t;
sc[u][0] = ok0 ? sc[u][0] : -INFINITY;
sc[u][1] = ok0 ? sc[u][1] : -INFINITY;
sc[u][2] = ok1 ? sc[u][2] : -INFINITY;
sc[u][3] = ok1 ? sc[u][3] : -INFINITY;
}
if constexpr(MID_K1 && !TWO_BUF) {
if(u==1 && rb<SR) {
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
}
}
};
auto normalize_columns = [&](float sc[][4], const bool zero) {
float mx[2] = {-INFINITY, -INFINITY}, alpha[2], mn[2], sum[2] = {0.f, 0.f};
#pragma unroll
for (int u = 0; u < NU; u++)
#pragma unroll
for (int j = 0; j < 2; j++) mx[j] = fmaxf(mx[j], fmaxf(sc[u][j], sc[u][2 + j]));
#pragma unroll
for (int d = 4; d <= 16; d *= 2)
#pragma unroll
for (int j = 0; j < 2; j++) mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffffu, mx[j], d));
#pragma unroll
for (int j = 0; j < 2; j++) {
mn[j] = fmaxf(zero ? -1e30f : m[j], mx[j] * scale);
if (!zero) alpha[j] = exp2f(m[j] - mn[j]);
m[j] = mn[j];
}
#pragma unroll
for (int u = 0; u < NU; u++)
#pragma unroll
for (int j = 0; j < 2; j++) {
sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mn[j]));
sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mn[j]));
sum[j] += sc[u][j] + sc[u][2 + j];
}
#pragma unroll
for (int j = 0; j < 2; j++) l[j] = zero ? sum[j] : l[j] * alpha[j] + sum[j];
if (!zero) {
#pragma unroll
for (int c = 0; c < 4; c++) {
o[c][0] *= alpha[0]; o[c][1] *= alpha[1];
o[c][2] *= alpha[0]; o[c][3] *= alpha[1];
}
}
};
auto normalize = [&](float sc[][4]) {
float alpha[2];
#pragma unroll
for (int j = 0; j < 2; j++) {
float mx = -INFINITY;
#pragma unroll
for (int u = 0; u < NU; u++) mx = fmaxf(mx, fmaxf(sc[u][j], sc[u][2 + j]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
const float mnew = fmaxf(m[j], mx * scale);
alpha[j] = exp2f(m[j] - mnew);
m[j] = mnew;
float sum = 0.f;
#pragma unroll
for (int u = 0; u < NU; u++) {
sc[u][j] = exp2f(fmaf(sc[u][j], scale, -mnew));
sc[u][2 + j] = exp2f(fmaf(sc[u][2 + j], scale, -mnew));
sum += sc[u][j] + sc[u][2 + j];
}
l[j] = l[j] * alpha[j] + sum;
}
#pragma unroll
for (int c = 0; c < 4; c++) {
o[c][0] *= alpha[0];
o[c][1] *= alpha[1];
o[c][2] *= alpha[0];
o[c][3] *= alpha[1];
}
};
auto value_buffer = [&](float sc[][4], const int rb, auto final_tag) {
constexpr bool FINAL_PATH=!(MERGEMODE&2) || decltype(final_tag)::value;
uint32_t pv_ro[2],pv_bar[2];
if constexpr(PV_PUSH && FINAL_PATH && (MERGEMODE&4)) {
if((MERGEMODE&2) || rb>=SR) {
#pragma unroll
for(int j=0;j<2;j++) {
const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
if constexpr(TAIL&131072) {
pv_ro[j]=tail_pro[j];pv_bar[j]=tail_pbar[j];
} else {
pv_ro[j]=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4,owner);
pv_bar[j]=mapa(sbase+S::OFF_BAR,owner);
}
}
}
}
constexpr bool PRELOAD_V = !TWO_BUF && (MERGEMODE&67108864)!=0;
uint32_t vtiles[PRELOAD_V?NU:1][PRELOAD_V?2:1][4];
if constexpr(PRELOAD_V) {
#pragma unroll
for(int u=0;u<NU;u++) {
#pragma unroll
for(int jj=0;jj<2;jj++) ldsm4t(vtiles[u][jj],(jj?koff1:koff0)+S::OFF_V+(rb+16*u)*128);
}
}
#pragma unroll
for (int u = 0; u < NU; u++) {
const uint32_t b0 = movtrans(pack_h2(sc[u][0], sc[u][1])), b1 = movtrans(pack_h2(sc[u][2], sc[u][3]));
if constexpr (EARLY_V1 && !FINAL_PATH) {
if (u == NU - 1) {
uint32_t va_last[2][4];
ldsm4t(va_last[0], koff0 + S::OFF_V + (rb + 16 * u) * 128);
ldsm4t(va_last[1], koff1 + S::OFF_V + (rb + 16 * u) * 128);
tile_sync();
if (SR < n_t) issue_kv(1, std::true_type{});
asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
#pragma unroll
for (int cc = 0; cc < 2; cc++) {
const uint32_t lo8 = va_last[jj][2 * cc], hi8 = va_last[jj][2 * cc + 1];
const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
mma_f16(o[2 * jj + cc], a, b0, b1);
}
}
continue;
}
}
#pragma unroll
for (int jj = 0; jj < 2; jj++) {
auto& va=vtiles[PRELOAD_V?u:0][PRELOAD_V?jj:0];
if constexpr(!PRELOAD_V) ldsm4t(va, ((TAIL&65536) && FINAL_PATH) ? tail_vbase[jj]+16*u*128 : (jj ? koff1 : koff0) + S::OFF_V + (rb + 16 * u) * 128);
#pragma unroll
for (int cc = 0; cc < 2; cc++) {
const uint32_t lo8 = va[2 * cc], hi8 = va[2 * cc + 1];
const uint32_t a[4] = {e4m3x2_to_h2(__byte_perm(lo8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(lo8, 0, 0x31u)),
e4m3x2_to_h2(__byte_perm(hi8, 0, 0x20u)), e4m3x2_to_h2(__byte_perm(hi8, 0, 0x31u))};
mma_f16(o[2 * jj + cc], a, b0, b1);
if constexpr(PV_PUSH && FINAL_PATH) {
if(((MERGEMODE&2) || rb>=SR) && u==NU-1) {
const int oc=2*jj+cc;
#pragma unroll
for(int j=0;j<2;j++) {
if constexpr(MERGEMODE&4) {
push2(pv_ro[j]+oc*64,o[oc][j],o[oc][2+j],pv_bar[j]);
} else {
const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
const uint32_t ro=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4+oc*64,owner);
const uint32_t rbar=mapa(sbase+S::OFF_BAR,owner);
push2(ro,o[oc][j],o[oc][2+j],rbar);
}
}
}
}
}
}
}
};
auto score = [&](const int rb, const int kr, auto masked) {
raw_score(sc,rb,kr,masked); normalize(sc);
};
auto value = [&](const int rb) { value_buffer(sc,rb,std::false_type{}); };
auto value_final = [&](const int rb) { value_buffer(sc,rb,std::true_type{}); };
auto step = [&](const int rb, const int kr, auto masked) {
score(rb,kr,masked);
value(rb);
};
if (!VT && last && s == 0) {
const uint8_t* kn = smem + S::OFF_N + h * 64;
const uint8_t* vn = kn + 128;
#pragma unroll
for (int j = 0; j < 2; j++) {
const uint8_t* qr = Qs + (h * 8 + 2 * t + j) * 128;
float dot = 0.f;
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t qh = *reinterpret_cast<const uint32_t*>(qr + 32 * c + 4 * g);
const uint32_t kh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(kn + 16 * c + 2 * g));
const float2 qf2 = __half22float2(*reinterpret_cast<const __half2*>(&qh));
const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kh));
dot = fmaf(qf2.x, kf2.x, fmaf(qf2.y, kf2.y, dot));
}
dot += __shfl_xor_sync(0xffffffffu, dot, 4);
dot += __shfl_xor_sync(0xffffffffu, dot, 8);
dot += __shfl_xor_sync(0xffffffffu, dot, 16);
const float mnew = fmaxf(m[j], dot * scale);
const float alpha = exp2f(m[j] - mnew);
const float p = exp2f(fmaf(dot, scale, -mnew));
m[j] = mnew;
l[j] = l[j] * alpha + (g == 0 ? p : 0.f);
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t vh = e4m3x2_to_h2(*reinterpret_cast<const uint16_t*>(vn + 16 * c + 2 * g));
const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vh));
o[c][j] = fmaf(o[c][j], alpha, p * vf.x);
o[c][2 + j] = fmaf(o[c][2 + j], alpha, p * vf.y);
}
}
}
if constexpr((MERGEMODE&1073741824) && !DIST_Q) {
if constexpr(STAGGER) {
if constexpr(MERGEMODE&16) {
if(0<n_t) issue_kv(0,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if constexpr(!(MERGEMODE&512)) {
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if constexpr(!(MERGEMODE&(256|512))) {
if(SR<n_t) issue_kv(1,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
}
}
if constexpr(PV_PUSH && !DIST_Q) asm volatile("barrier.cluster.wait.aligned;":::"memory");
if constexpr(LOOKAHEAD) {
float hold0[NU][4],hold1[NU][4];
const int kr0=s*TR,kr1=SR+s*TR;
asm volatile("cp.async.wait_group 3;":::"memory");tile_sync();
G111S(3,gtime());
if(kr0+TR<=n_t) raw_score(hold0,kr0,kr0,std::false_type{});
else if(kr0<n_t) raw_score(hold0,kr0,kr0,std::true_type{});
if(kr0<n_t) normalize(hold0);
asm volatile("cp.async.wait_group 2;":::"memory");tile_sync();
if(kr1+TR<=n_t) raw_score(hold1,kr1,kr1,std::false_type{});
else if(kr1<n_t) raw_score(hold1,kr1,kr1,std::true_type{});
asm volatile("cp.async.wait_group 1;":::"memory");tile_sync();
if(kr0<n_t) value_buffer(hold0,kr0,std::false_type{});
if(kr1<n_t) normalize(hold1);
asm volatile("cp.async.wait_group 0;":::"memory");tile_sync();
G111S(4,gtime());
if(kr1<n_t) value_buffer(hold1,kr1,std::false_type{});
} else if constexpr(PIPEKV) {
auto pipeline_stage = [&](auto stage_index) {
constexpr int i=decltype(stage_index)::value;
if constexpr(i<NST) {
constexpr int prior_groups=WHOLE?((MINB==8 && i==0)?1:2*(NST-i)-1):(i==0 && (MERGEMODE&512))?1:(i==0 && (MERGEMODE&256))?2:2*(NST-i)-1;
asm volatile("cp.async.wait_group %0;\n"::"n"(prior_groups):"memory");
tile_sync();
if constexpr(WHOLE && MINB==8 && i==0) {
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;" ::: "memory");
}
const int kr=i*SR+s*TR;
const int rb=(TWO_BUF&&!WHOLE)?(s*TR):kr;
if constexpr(i==0 && TWO_BUF && !WHOLE) {
if(kr+TR<=n_t) raw_score(sc,rb,kr,std::false_type{});
else if(kr<n_t) raw_score(sc,rb,kr,std::true_type{});
else if constexpr(EARLY_K1) asm volatile("cp.async.commit_group;":::"memory");
if constexpr(MID_K1 && !EARLY_K1) {
tile_sync();
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if(kr<n_t) {
if constexpr(TAIL&262144) normalize_columns(sc, !last || s != 0);
else normalize(sc);
}
if constexpr(!MID_K1 && !EARLY_K1) {
tile_sync();
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
} else if constexpr(i==0 && SPLIT_K1) {
if(kr+TR<=n_t) raw_score(sc,kr,kr,std::false_type{});
else if(kr<n_t) raw_score(sc,kr,kr,std::true_type{});
if constexpr(!MID_K1) {
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
} else {
if(kr>=n_t) asm volatile("cp.async.commit_group;":::"memory");
}
if(kr<n_t) normalize(sc);
} else {
if(kr+TR<=n_t) score(rb,kr,std::false_type{});
else if(kr<n_t) score(rb,kr,std::true_type{});
}
if constexpr(i==0 && (MERGEMODE&(256|512)) && !TWO_BUF) {
static_assert(WHOLE || (NST==2 && STAGGER && (MERGEMODE&16)),"deferred copies need two first-K stages");
if constexpr((MERGEMODE&512) && !SPLIT_K1) {
if(SR<n_t) issue_kv(1,std::false_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if(SR<n_t) issue_kv(1,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
if constexpr((TAIL&65536) && i==NST-1) {
if(kr<n_t) {
const int vb=(TWO_BUF&&!WHOLE)?(s*TR):kr;
asm volatile("mov.b32 %0,%2; mov.b32 %1,%3;"
: "=r"(tail_vbase[0]), "=r"(tail_vbase[1])
: "r"(koff0+S::OFF_V+vb*128), "r"(koff1+S::OFF_V+vb*128));
}
}
if constexpr((TAIL&131072) && PV_PUSH && (MERGEMODE&4) && i==NST-1) {
if(kr<n_t) {
#pragma unroll
for(int j=0;j<2;j++) {
const int R=h*8+2*t+j,owner=R%CL,rec=(R/CL)*(NS*CL)+cr*NS+s;
tail_pro[j]=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4,owner);
tail_pbar[j]=mapa(sbase+S::OFF_BAR,owner);
asm volatile("" : "+r"(tail_pro[j]), "+r"(tail_pbar[j]));
}
}
}
constexpr int v_prior=WHOLE?((MINB==8 && i==0)?1:2*(NST-i)-2):(TWO_BUF && !WHOLE && i==0)?1:2*(NST-i)-2;
asm volatile("cp.async.wait_group %0;\n"::"n"(v_prior):"memory");
tile_sync();
if constexpr(WHOLE && MINB==8 && i==0) {
if(SR<n_t) issue_kv(1,std::true_type{});
asm volatile("cp.async.commit_group;" ::: "memory");
}
auto value = [&](const int row) {
const int rbuf=(TWO_BUF&&!WHOLE)?(s*TR):row;
if constexpr(PV_PUSH && (MERGEMODE&2) && i==1) value_final(rbuf);
else value_buffer(sc,rbuf,std::false_type{});
};
if(kr<n_t) value(kr);
if constexpr(TWO_BUF && !WHOLE && i==0) {
if constexpr(EARLY_V1) {
if(kr>=n_t) asm volatile("cp.async.commit_group;":::"memory");
} else {
tile_sync();
if(SR<n_t) issue_kv(1,std::true_type{});
asm volatile("cp.async.commit_group;":::"memory");
}
}
if constexpr(RO_ALIAS && i==0)
asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
}
};
pipeline_stage(std::integral_constant<int,0>{});
pipeline_stage(std::integral_constant<int,1>{});
pipeline_stage(std::integral_constant<int,2>{});
pipeline_stage(std::integral_constant<int,3>{});
} else {
if constexpr(MERGEMODE&16384) {
#pragma unroll 1
for (int i = 0; i < NST; i++) {
asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
tile_sync();
if (i + ST - 1 < NST && (i + ST - 1) * SR < n_t) issue(i + ST - 1);
asm volatile("cp.async.commit_group;\n" ::);
const int kr = i * SR + s * TR;
const int rb = (i % ST) * SR + s * TR;
if (kr + TR <= n_t) step(rb, kr, std::false_type{});
else if (kr < n_t) step(rb, kr, std::true_type{});
}
} else {
#pragma unroll
for (int i = 0; i < NST; i++) {
asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2) : "memory");
tile_sync();
if (i + ST - 1 < NST && (i + ST - 1) * SR < n_t) issue(i + ST - 1);
asm volatile("cp.async.commit_group;\n" ::);
const int kr = i * SR + s * TR;
const int rb = (i % ST) * SR + s * TR;
if (kr + TR <= n_t) step(rb, kr, std::false_type{});
else if (kr < n_t) step(rb, kr, std::true_type{});
}
}
}
if constexpr (!NOL) {
#pragma unroll
for (int j = 0; j < 2; j++) {
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 4);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 8);
l[j] += __shfl_xor_sync(0xffffffffu, l[j], 16);
}
}
constexpr int ROUNDS=16/(4*NS);
const int qd=tid&15;
if constexpr(CL>1) {
const uint32_t bar=sbase+S::OFF_BAR;
if constexpr(!PV_PUSH) asm volatile("barrier.cluster.wait.aligned;":::"memory");
if constexpr(LOCAL_FOLD) {
__syncthreads();
float* local_o=reinterpret_cast<float*>(smem);
float2* local_ml=reinterpret_cast<float2*>(smem+NS*16*68*4);
#pragma unroll
for(int j=0;j<2;j++) {
const int R=h*8+2*t+j,rec=s*16+R;
#pragma unroll
for(int c=0;c<4;c++)
*reinterpret_cast<float2*>(local_o+rec*68+c*16+2*g)=make_float2(o[c][j],o[c][2+j]);
if(g==0) local_ml[rec]=make_float2(m[j],l[j]);
}
__syncthreads();
const int R=tid>>4,ld=tid&15;
float2 ml[NS];float4 v[NS];float M=-1e30f;
#pragma unroll
for(int u=0;u<NS;u++) {
ml[u]=local_ml[u*16+R];
v[u]=*reinterpret_cast<const float4*>(local_o+(u*16+R)*68+ld*4);
M=fmaxf(M,ml[u].x);
}
float L=0.f;float4 O=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int u=0;u<NS;u++) {
const float w=exp2f(ml[u].x-M);L+=w*ml[u].y;
O.x+=w*v[u].x;O.y+=w*v[u].y;O.z+=w*v[u].z;O.w+=w*v[u].w;
}
const int owner=R%CL,rec=(R/CL)*CL+cr;
const uint32_t rb=mapa(bar,owner);
const uint32_t ro=mapa(ro_shared(rec,ld*4),owner);
push2(ro,O.x,O.y,rb);
push2(ro+8,O.z,O.w,rb);
if(ld==0) push2(mapa(sbase+S::OFF_RML+rec*8,owner),M,L,rb);
} else {
#pragma unroll
for(int j=0;j<2;j++) {
const int R=h*8+2*t+j,owner=(MERGEMODE&1024)?0:R%CL,rec=((MERGEMODE&1024)?R:R/CL)*(NS*CL)+cr*NS+s;
const uint32_t rb=mapa(bar,owner);
if(!(PV_PUSH && SR+s*TR<n_t)) {
if constexpr(RO_PAD) {
#pragma unroll
for(int c=0;c<4;c++)
push2(mapa(ro_shared(rec,16*c+2*g),owner),o[c][j],o[c][2+j],rb);
} else {
const uint32_t ro=mapa(sbase+S::OFF_RO+rec*RS*4+2*g*4,owner);
#pragma unroll
for(int c=0;c<4;c++) push2(ro+c*64,o[c][j],o[c][2+j],rb);
}
}
if(g==0) push2(mapa(sbase+S::OFF_RML+rec*8,owner),m[j],NOL?0.f:l[j],rb);
}
}
G111S(11,gtime());
if constexpr(MERGEMODE&268435456) {
static_assert((MERGEMODE&32768) && !(MERGEMODE&1024), "retirement is direct-owner only");
constexpr int owners=(16/CL)*((MERGEMODE&262144)?32:16);
if(tid>=owners) return;
}
if constexpr(MERGEMODE&1024) if(cr!=0) return;
float early_sig[4];
if constexpr(EARLY_GATE) {
if(tid<32) {
const uint2 graw = gate_raw[0];
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
early_sig[0] = 1.f/(1.f+__expf(-g0.x));
early_sig[1] = 1.f/(1.f+__expf(-g0.y));
early_sig[2] = 1.f/(1.f+__expf(-g1.x));
early_sig[3] = 1.f/(1.f+__expf(-g1.y));
asm volatile("" : "+f"(early_sig[0]), "+f"(early_sig[1]), "+f"(early_sig[2]), "+f"(early_sig[3]));
}
}
asm volatile("{.reg .pred p; E72WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],0; @!p bra E72WAIT_%=;}"::"r"(bar):"memory");
constexpr int OWNED=(MERGEMODE&1024)?16:16/CL;
if constexpr(MERGEMODE&262144) {
constexpr int NR=PN*CL, MC=(NR+31)/32, VC=NR<4?NR:4;
static_assert(NR%VC==0,"whole record issue groups");
#pragma unroll
for(int wi=0;wi<WF_ROUNDS;wi++) {
const int slot=(tid>>5)+wi*(2*NS),R=slot*CL+cr;
if(slot<OWNED) {
float2 ml[MC];float ws[MC];float M=-1e30f;
#pragma unroll
for(int i=0;i<MC;i++) {
const int c=lane+32*i;
ml[i]=c<NR?Rml[slot*NR+c]:make_float2(-1e30f,0.f);
M=fmaxf(M,ml[i].x);
}
#pragma unroll
for(int d=1;d<32;d*=2)
M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,d));
float L=0.f;
#pragma unroll
for(int i=0;i<MC;i++) {
ws[i]=exp2f(ml[i].x-M);
L+=ws[i]*ml[i].y;
}
#pragma unroll
for(int d=1;d<32;d*=2)
L+=__shfl_xor_sync(0xffffffffu,L,d);
float ox=0.f,oy=0.f;
#pragma unroll
for(int c0=0;c0<NR;c0+=VC) {
float2 v[VC];
#pragma unroll
for(int c=0;c<VC;c++)
v[c]=ro_load2(slot*NR+c0+c,lane*2);
#pragma unroll
for(int c=0;c<VC;c++) {
const float w=__shfl_sync(0xffffffffu,ws[(c0+c)/32],(c0+c)%32);
ox+=w*v[c].x;oy+=w*v[c].y;
}
}
G111S(9,gtime());
const uint32_t raw=warp_gate[wi];
const float2 gate=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
const float gx=1.f/(1.f+__expf(-gate.x)),gy=1.f/(1.f+__expf(-gate.y));
const float sa=vsc/L,ax=ox*sa,ay=oy*sa;
float ss=ax*ax+ay*ay;
#pragma unroll
for(int d=1;d<32;d*=2)
ss+=__shfl_xor_sync(0xffffffffu,ss,d);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const __nv_bfloat162 result=__floats2bfloat162_rn(ax*rn*gx,ay*rn*gy);
*reinterpret_cast<__nv_bfloat162*>(out+(int64_t)b*1024+R*64+lane*2)=result;
}
}
} else {
#pragma unroll
for(int it=0;it<(OWNED+4*NS-1)/(4*NS);it++) {
const int slot=(WIDE_FOLD?(tid>>5):(tid>>4))+it*(4*NS),R=(MERGEMODE&1024)?slot:slot*CL+cr;
if(slot<OWNED) {
float L;float4 O;float M=-1e30f;
if constexpr(!TWO_BUF && (MERGEMODE&65536)) {
constexpr int NR=PN*CL, MC=(NR+15)/16, VC=NR<4?NR:4;
const unsigned mask=0x0000ffffu<<(lane&16);
float2 ml[MC];float ws[MC];
#pragma unroll
for(int i=0;i<MC;i++) {
int c=qd+16*i;
ml[i]=c<NR?Rml[slot*NR+c]:make_float2(-1e30f,0.f);
M=fmaxf(M,ml[i].x);
}
#pragma unroll
for(int d=1;d<16;d*=2) M=fmaxf(M,__shfl_xor_sync(mask,M,d));
L=0.f;
#pragma unroll
for(int i=0;i<MC;i++) { ws[i]=exp2f(ml[i].x-M);L+=ws[i]*ml[i].y; }
#pragma unroll
for(int d=1;d<16;d*=2) L+=__shfl_xor_sync(mask,L,d);
O=make_float4(0,0,0,0);
#pragma unroll
for(int c0=0;c0<NR;c0+=VC) {
float4 v[VC];
#pragma unroll
for(int c=0;c<VC;c++) v[c]=ro_load4(slot*NR+c0+c,qd*4);
#pragma unroll
for(int c=0;c<VC;c++) {
const float w=__shfl_sync(mask,ws[(c0+c)/16],(c0+c)%16,16);
O.x+=w*v[c].x;O.y+=w*v[c].y;O.z+=w*v[c].z;O.w+=w*v[c].w;
}
}
} else {
if constexpr(TREE_MERGE && (MERGEMODE&32768)) {
static_assert(PN*CL==16, "tree merge requires sixteen direct records");
if constexpr(WIDE_FOLD) {
float2 ml[8]; float4 v[8];
#pragma unroll
for(int c=0;c<8;c++) {
const int rec=slot*16+8*(lane>>4)+c;
ml[c]=Rml[rec];v[c]=ro_load4(rec,qd*4);
}
float m0=fmaxf(ml[0].x,ml[1].x),m1=fmaxf(ml[2].x,ml[3].x);
float m2=fmaxf(ml[4].x,ml[5].x),m3=fmaxf(ml[6].x,ml[7].x);
M=fmaxf(fmaxf(m0,m1),fmaxf(m2,m3));
M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,16));
float ls[2]={0.f,0.f};
float4 os[2]={make_float4(0.f,0.f,0.f,0.f),make_float4(0.f,0.f,0.f,0.f)};
#pragma unroll
for(int c=0;c<8;c++) {
const float w=exp2f(ml[c].x-M); const int ch=c&1;
ls[ch]+=w*ml[c].y;
os[ch].x+=w*v[c].x;os[ch].y+=w*v[c].y;os[ch].z+=w*v[c].z;os[ch].w+=w*v[c].w;
}
L=ls[0]+ls[1];
O=make_float4(os[0].x+os[1].x,os[0].y+os[1].y,os[0].z+os[1].z,os[0].w+os[1].w);
L+=__shfl_xor_sync(0xffffffffu,L,16);
O.x+=__shfl_xor_sync(0xffffffffu,O.x,16);O.y+=__shfl_xor_sync(0xffffffffu,O.y,16);
O.z+=__shfl_xor_sync(0xffffffffu,O.z,16);O.w+=__shfl_xor_sync(0xffffffffu,O.w,16);
} else {
float2 ml[PN*CL];float4 v[PN*CL];
#pragma unroll
for(int c=0;c<PN*CL;c++) {
const int rec=slot*(PN*CL)+c;
ml[c]=Rml[rec];v[c]=ro_load4(rec,qd*4);
}
const float merge_max_0_0=fmaxf(ml[0].x,ml[1].x);
const float merge_max_0_1=fmaxf(ml[2].x,ml[3].x);
const float merge_max_0_2=fmaxf(ml[4].x,ml[5].x);
const float merge_max_0_3=fmaxf(ml[6].x,ml[7].x);
const float merge_max_0_4=fmaxf(ml[8].x,ml[9].x);
const float merge_max_0_5=fmaxf(ml[10].x,ml[11].x);
const float merge_max_0_6=fmaxf(ml[12].x,ml[13].x);
const float merge_max_0_7=fmaxf(ml[14].x,ml[15].x);
const float merge_max_1_0=fmaxf(merge_max_0_0,merge_max_0_1);
const float merge_max_1_1=fmaxf(merge_max_0_2,merge_max_0_3);
const float merge_max_1_2=fmaxf(merge_max_0_4,merge_max_0_5);
const float merge_max_1_3=fmaxf(merge_max_0_6,merge_max_0_7);
const float merge_max_2_0=fmaxf(merge_max_1_0,merge_max_1_1);
const float merge_max_2_1=fmaxf(merge_max_1_2,merge_max_1_3);
const float merge_max_3_0=fmaxf(merge_max_2_0,merge_max_2_1);
M=fmaxf(-1e30f,merge_max_3_0);
float merge_l[2]={0.f,0.f};
float4 merge_o[2]={make_float4(0.f,0.f,0.f,0.f),make_float4(0.f,0.f,0.f,0.f)};
#pragma unroll
for(int c=0;c<PN*CL;c++) {
const float w=exp2f(ml[c].x-M);
const int chain=c%2;
merge_l[chain]+=w*ml[c].y;
merge_o[chain].x+=w*v[c].x;merge_o[chain].y+=w*v[c].y;
merge_o[chain].z+=w*v[c].z;merge_o[chain].w+=w*v[c].w;
}
L=merge_l[0]+merge_l[1];
O.x=merge_o[0].x+merge_o[1].x;
O.y=merge_o[0].y+merge_o[1].y;
O.z=merge_o[0].z+merge_o[1].z;
O.w=merge_o[0].w+merge_o[1].w;
}
} else {
float2 ml[PN*CL];float4 v[PN*CL];
#pragma unroll
for(int c=0;c<PN*CL;c++) {
const int rec=slot*(PN*CL)+c;
ml[c]=Rml[rec];v[c]=ro_load4(rec,qd*4);M=fmaxf(M,ml[c].x);
}
L=0.f;O=make_float4(0,0,0,0);
#pragma unroll
for(int c=0;c<PN*CL;c++) {
const float w=exp2f(ml[c].x-M);L+=w*ml[c].y;
O.x+=w*v[c].x;O.y+=w*v[c].y;O.z+=w*v[c].z;O.w+=w*v[c].w;
}
}
}
if constexpr(WIDE_FOLD) if(lane>=16) return;
if constexpr(MERGEMODE&32768) {
float sig[4];
if constexpr(EARLY_GATE) {
sig[0]=early_sig[0]; sig[1]=early_sig[1]; sig[2]=early_sig[2]; sig[3]=early_sig[3];
} else {
const uint2 graw = gate_raw[it];
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
sig[0]=1.f/(1.f+__expf(-g0.x)); sig[1]=1.f/(1.f+__expf(-g0.y));
sig[2]=1.f/(1.f+__expf(-g1.x)); sig[3]=1.f/(1.f+__expf(-g1.y));
}
const float sa = NOL ? 1.f : vsc / L;
const float epsv = NOL ? 1e-5f / (vsc * vsc) : 1e-5f;
const float a[4] = {O.x * sa, O.y * sa, O.z * sa, O.w * sa};
float ss = a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3];
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 1);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 2);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 4);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)b * 1024 + R * 64 + qd * 4) = pk;
} else {
const int rec=(b*16+R)*GC+rank/CL;
*reinterpret_cast<float4*>(parts+rec*64+qd*4)=O;
if(qd==0) mls[rec]=make_float2(M,L);
}
}
}
}
} else {
#pragma unroll
for (int j = 0; j < 2; j++) {
const int R = h * 8 + 2 * t + j, rec = s * 16 + R;
#pragma unroll
for (int c = 0; c < 4; c++)
*reinterpret_cast<float2*>(ro_ptr(rec,c*16+2*g)) = make_float2(o[c][j], o[c][j + 2]);
if (g == 0) Rml[rec] = make_float2(m[j], l[j]);
}
__syncthreads();
#pragma unroll
for (int it = 0; it < ROUNDS; it++) {
const int R = (tid >> 4) + it * (4 * NS);
float2 ml[NS];
float4 v[NS];
float M = -1e30f;
#pragma unroll
for (int s = 0; s < NS; s++) {
ml[s] = Rml[s * 16 + R];
v[s] = ro_load4(s*16+R,qd*4);
M = fmaxf(M, ml[s].x);
}
float L = 0.f;
float4 O = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for (int s = 0; s < NS; s++) {
const float w = exp2f(ml[s].x - M);
L += w * ml[s].y;
O.x += w*v[s].x; O.y += w*v[s].y; O.z += w*v[s].z; O.w += w*v[s].w;
}
const int rec = (b * 16 + R) * C + rank;
*reinterpret_cast<float4*>(parts + rec * 64 + qd * 4) = O;
if (qd == 0) mls[rec] = make_float2(M,L);
}
}
if constexpr(MERGEMODE & 4096) return;
if constexpr(MERGEMODE&32768) return;
if constexpr(CL>1 && !(MERGEMODE&1024)) {
__syncthreads();
asm volatile("barrier.cluster.arrive.aligned;":::"memory");
asm volatile("barrier.cluster.wait.aligned;":::"memory");
if(cr!=0) return;
}
__syncthreads();
unsigned* winner=reinterpret_cast<unsigned*>(smem+S::OFF_BAR+8);
if(tid==0) {
unsigned old;
asm volatile("atom.release.gpu.global.add.u32 %0,[%1],1;":"=r"(old):"l"(tickets+b*((MERGEMODE&2)?32:1)):"memory");
if(old==GC-1) asm volatile("fence.acq_rel.gpu;":::"memory");
*winner=old==GC-1;
}
__syncthreads();
if (!*winner) return;
constexpr int PREFML=(MERGEMODE&5)?(GC+15)/16:GC;
float4 allv[(MERGEMODE&8192)?ROUNDS:1][GC];
float2 allml[(MERGEMODE&8192)?ROUNDS:1][PREFML];
if constexpr(MERGEMODE&8192) {
#pragma unroll
for(int ri=0;ri<ROUNDS;ri++) {
const int rb=(b*16+(tid>>4)+ri*(4*NS))*GC;
#pragma unroll
for(int c=0;c<GC;c++) {
float4 v;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
:"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w)
:"l"(parts+(rb+c)*64+qd*4):"memory");
allv[ri][c]=v;
}
}
#pragma unroll
for(int ri=0;ri<ROUNDS;ri++) {
const int rb=(b*16+(tid>>4)+ri*(4*NS))*GC;
#pragma unroll
for(int c=0;c<PREFML;c++) {
const int mc=(MERGEMODE&5)?qd+16*c:c;
float2 v=make_float2(-1e30f,0.f);
if(mc<GC)
asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
:"=f"(v.x),"=f"(v.y):"l"(mls+rb+mc):"memory");
allml[ri][c]=v;
}
}
}
#pragma unroll
for (int it = 0; it < ROUNDS; it++) {
const int R = (tid >> 4) + it * (4 * NS);
const int base = (b * 16 + R) * GC;
float L; float4 O;
if constexpr ((MERGEMODE & 5) == 0) {
float2 ml[GC];
float M = -1e30f;
#pragma unroll
for (int c = 0; c < GC; c++) {
ml[c] = (MERGEMODE&8192)?allml[it][c]:mls[base + c];
M = fmaxf(M, ml[c].x);
}
L = 0.f;
O = make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for (int c0 = 0; c0 < GC; c0 += 4) {
float4 v[4];
#pragma unroll
for (int c = 0; c < 4; c++)
v[c] = (MERGEMODE&8192)?allv[it][c0+c]:*reinterpret_cast<const float4*>(parts + (base + c0 + c) * 64 + qd * 4);
#pragma unroll
for (int c = 0; c < 4; c++) {
const float w = exp2f(ml[c0 + c].x - M);
L += w * ml[c0 + c].y;
O.x += w*v[c].x; O.y += w*v[c].y; O.z += w*v[c].z; O.w += w*v[c].w;
}
}
} else {
constexpr int MC = (GC+15)/16;
float2 ml[MC];
float w[MC];
constexpr int VC = (MERGEMODE & 4) ? 4 : GC;
float4 v[VC];
#pragma unroll
for (int c=0;c<((MERGEMODE & 4)?0:GC);c++) v[c]=(MERGEMODE&8192)?allv[it][c]:*reinterpret_cast<const float4*>(parts+(base+c)*64+qd*4);
float M=-1e30f;
#pragma unroll
for (int i=0;i<MC;i++) {
ml[i]=(MERGEMODE&8192)?allml[it][i]:(qd+16*i<GC?mls[base+qd+16*i]:make_float2(-1e30f,0.f));
M=fmaxf(M,ml[i].x);
}
M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,1));
M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,2));
M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,4));
M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,8));
L=0.f;
#pragma unroll
for (int i=0;i<MC;i++) { w[i]=exp2f(ml[i].x-M);L+=w[i]*ml[i].y; }
L+=__shfl_xor_sync(0xffffffffu,L,1);
L+=__shfl_xor_sync(0xffffffffu,L,2);
L+=__shfl_xor_sync(0xffffffffu,L,4);
L+=__shfl_xor_sync(0xffffffffu,L,8);
O=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for (int c0=0;c0<GC;c0+=VC) {
if constexpr (MERGEMODE & 4) {
#pragma unroll
for(int c=0;c<VC;c++) v[c]=(MERGEMODE&8192)?allv[it][c0+c]:*reinterpret_cast<const float4*>(parts+(base+c0+c)*64+qd*4);
}
#pragma unroll
for (int c=0;c<VC;c++) {
float wc=__shfl_sync(0xffffffffu,w[(c0+c)/16],(c0+c)%16,16);
O.x+=wc*v[c].x; O.y+=wc*v[c].y; O.z+=wc*v[c].z; O.w+=wc*v[c].w;
}
}
}
const uint2 graw = gate_raw[it];
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
const float sig[4] = {1.f/(1.f+__expf(-g0.x)),1.f/(1.f+__expf(-g0.y)),1.f/(1.f+__expf(-g1.x)),1.f/(1.f+__expf(-g1.y))};
const float sa = NOL ? 1.f : vsc / L;
const float epsv = NOL ? 1e-5f / (vsc * vsc) : 1e-5f;
const float a[4] = {O.x * sa, O.y * sa, O.z * sa, O.w * sa};
float ss = a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3];
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 1);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 2);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 4);
ss += __shfl_xor_sync(0x0000ffffu << (lane & 16), ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)b * 1024 + R * 64 + qd * 4) = pk;
}
__syncthreads();
if(tid==0) tickets[b*((MERGEMODE&2)?32:1)]=0;
}
template<int GC>
__global__ void __launch_bounds__(32) flat_merge_epilogue(
const float* __restrict__ parts, const float2* __restrict__ mls,
const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out) {
const int b=blockIdx.x/16, head=blockIdx.x%16, lane=threadIdx.x;
const int base=(b*16+head)*GC;
static_assert(GC<=32,"one record per lane maximum");
float2 records[GC];
#pragma unroll
for(int c=0;c<GC;c++)
records[c]=*reinterpret_cast<const float2*>(parts+(base+c)*64+lane*2);
const float2 ml=lane<GC?mls[base+lane]:make_float2(-1e30f,0.f);
float M=ml.x;
#pragma unroll
for(int d=1;d<32;d*=2) M=fmaxf(M,__shfl_xor_sync(0xffffffffu,M,d));
const float w=lane<GC?exp2f(ml.x-M):0.f;
float L=w*ml.y;
#pragma unroll
for(int d=1;d<32;d*=2) L+=__shfl_xor_sync(0xffffffffu,L,d);
float ox=0.f,oy=0.f;
#pragma unroll
for(int c=0;c<GC;c++) {
const float wc=__shfl_sync(0xffffffffu,w,c);
ox+=wc*records[c].x;
oy+=wc*records[c].y;
}
const float sa=__ldg(vsp)/L;
const float ax=ox*sa,ay=oy*sa;
float ss=ax*ax+ay*ay;
#pragma unroll
for(int d=1;d<32;d*=2) ss+=__shfl_xor_sync(0xffffffffu,ss,d);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const uint32_t raw=__ldg(reinterpret_cast<const uint32_t*>(qkv+(int64_t)b*2304+1280+head*64)+lane);
const float2 gate=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
const float gx=1.f/(1.f+__expf(-gate.x)),gy=1.f/(1.f+__expf(-gate.y));
const __nv_bfloat162 result=__floats2bfloat162_rn(ax*rn*gx,ay*rn*gy);
*reinterpret_cast<__nv_bfloat162*>(out+(int64_t)b*1024+head*64+lane*2)=result;
}
template <int C, int NS, int TR, int MINB, int MERGEMODE, int TAIL=0>
void launch_flat(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream, float* parts, float2* mls, unsigned* tickets) {
auto kern = flat_slide_kernel<C,NS,TR,MINB,MERGEMODE,TAIL>;
constexpr int SMEM = FlatShape<C,NS,TR,(MERGEMODE&1024)?((MERGEMODE&512)?4:2):1, (MERGEMODE&524288)!=0, (MERGEMODE&16777216)!=0, ((MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0), (C==16 && NS==1 && (MINB==7 || MINB==8))>::SMEM;
static bool configured = false;
if (!configured) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); if constexpr(MERGEMODE&32768) cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1); configured = true; }
cudaLaunchConfig_t cfg = {};
cfg.gridDim = (MERGEMODE & 8) ? dim3(batch,C,1) : dim3(batch*C,1,1); cfg.blockDim = dim3(64*NS,1,1);
cfg.dynamicSmemBytes = SMEM; cfg.stream = stream;
cudaLaunchAttribute attr[2];
if (g_pdl) { attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1; cfg.attrs=attr; cfg.numAttrs=1; }
if constexpr(MERGEMODE&(256|512|32768)) {
constexpr int CL=(MERGEMODE&32768)?C:(MERGEMODE&512)?4:2;
attr[cfg.numAttrs].id=cudaLaunchAttributeClusterDimension;
attr[cfg.numAttrs].val.clusterDim={CL,1,1};cfg.attrs=attr;cfg.numAttrs++;
}
cudaError_t err = cudaLaunchKernelEx(&cfg,kern,(const __nv_bfloat16*)qkv,seq_lens,page_table,pts,inv_freq,
(uint8_t*)kc,(uint8_t*)vc,cache_loc,ksp,vsp,(__nv_bfloat16*)out,qk_scale,parts,mls,tickets);
if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
if constexpr(MERGEMODE & 4096) {
constexpr int CL=(MERGEMODE&32768)?C:(MERGEMODE&512)?4:(MERGEMODE&256)?2:1;
flat_merge_epilogue<C/CL><<<batch*16,32,0,stream>>>(
parts,mls,(const __nv_bfloat16*)qkv,vsp,(__nv_bfloat16*)out);
err=cudaGetLastError();
if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
}
template <int C, int NS, int TR, int MINB, int MERGEMODE, int TAIL=0>
int flat_resources(int what) {
auto kern = flat_slide_kernel<C,NS,TR,MINB,MERGEMODE,TAIL>;
constexpr int SM = FlatShape<C,NS,TR,(MERGEMODE&1024)?((MERGEMODE&512)?4:2):1, (MERGEMODE&524288)!=0, (MERGEMODE&16777216)!=0, ((MERGEMODE&32768)!=0 && !(MERGEMODE&524288) && (MERGEMODE&1048576)!=0), (C==16 && NS==1 && (MINB==7 || MINB==8))>::SMEM;
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SM);
cudaFuncAttributes a; cudaFuncGetAttributes(&a,kern);
int n=0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,kern,64*NS,SM);
return what==0 ? n : what==1 ? a.numRegs : what==2 ? SM : a.localSizeBytes;
}
void flat_run(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream, float* parts, void* mls, unsigned* tickets) {
switch(idx) {
case 0: launch_flat<16,1,64,8,-1498223753>(qkv,seq_lens,page_table,pts,inv_freq,kc,vc,cache_loc,ksp,vsp,out,qk_scale,batch,stream,parts,(float2*)mls,tickets); break;
case 1: launch_flat<8,2,64,3,-1540166793,458752>(qkv,seq_lens,page_table,pts,inv_freq,kc,vc,cache_loc,ksp,vsp,out,qk_scale,batch,stream,parts,(float2*)mls,tickets); break;
}
}
int flat_occupancy(int idx,int what) { switch(idx) {
case 0: return flat_resources<16,1,64,8,-1498223753>(what);
case 1: return flat_resources<8,2,64,3,-1540166793,458752>(what);
} return 0; }
#define D1Q_QSF 5.4730064863875f
__device__ __forceinline__ void d1q_split4(const float* x, float f, uint32_t& hi, uint32_t& lo) {
float v[4];
#pragma unroll
for (int k = 0; k < 4; k++) v[k] = __bfloat162float(__float2bfloat16_rn(x[k] * f));
hi = f2_to_e4m3x2(v[0], v[1]) | (f2_to_e4m3x2(v[2], v[3]) << 16);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = f2_to_e4m3x2((v[0] - h01.x) * 16.f, (v[1] - h01.y) * 16.f) | (f2_to_e4m3x2((v[2] - h23.x) * 16.f, (v[3] - h23.y) * 16.f) << 16);
}
__device__ __forceinline__ void d1q_wgmma_n16(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
: "l"(da), "l"(db), "r"(acc));
}
template <int L, int C>
struct WgShape {
static constexpr int W = 2048;
static constexpr int PER = (W + C - 1) / C;
static constexpr int T = (PER + 63) / 64;
static constexpr int SLOTS = (8 + C - 1) / C;
static constexpr int NREC = C;
static constexpr int RING = T * 64 * 128;
static constexpr int OFF_V = RING;
static constexpr int OFF_Q = 2 * RING;
static constexpr int OFF_QL = OFF_Q + 1024;
static constexpr int OFF_PT = OFF_QL + (L == 1 ? 1024 : 0);
static constexpr int OFF_RED = OFF_PT + T * 1024;
static constexpr int OFF_RO = OFF_RED + 256;
static constexpr int OFF_RML = OFF_RO + SLOTS * NREC * 64 * 4;
static constexpr int OFF_PART = (OFF_RML + SLOTS * NREC * 8 + 15) / 16 * 16;
static constexpr int OFF_BAR = OFF_PART + 128 * 20;
static constexpr int SMEM = OFF_BAR + 16 + 1024;
};
template <int L, int C, int MINB, int LM>
__global__ void __launch_bounds__(256, MINB) slide_wg_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = WgShape<L, C>;
constexpr int W = S::W, T = S::T, NREC = S::NREC, SLOTS = S::SLOTS, GPS = 16 / SLOTS;
constexpr int LMB = LM & 3;
constexpr bool LATE_L = (LM & 4) != 0;
constexpr bool NOL = LMB == 3;
static_assert(SLOTS <= 2 && T <= 8, "wg shape");
G111ENTRY
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
float* red = reinterpret_cast<float*>(smem + S::OFF_RED);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int cl = blockIdx.x / C;
const int kh = cl & 1;
const int row = cl >> 1;
const int b = row / L;
const int jt = row % L;
const int nblk = jt + 1;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int seq = __ldg(seq_lens + b);
const int guess = max(0, pts - L);
const int gcached = min(guess, W - nblk);
const int gper = (gcached + nblk + C - 1) / C;
const int glo = min(rank * gper, gcached);
const int ghi = last ? gcached : min((rank + 1) * gper, gcached);
const int gn = ghi - glo;
const int* gpt = page_table + (int64_t)b * pts + guess - gcached + glo;
int pg[T];
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
pg[u] = kr < gn ? __ldg(gpt + kr) : 0;
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int job = tid >> 3;
const int njobs = last ? 8 + 2 * nblk : 8;
const int bi = (job - 8) >> 1;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
uint4 raw = make_uint4(0, 0, 0, 0);
int64_t loc = 0;
static_assert((8 + 2 * L) * 8 * 16 <= T * 1024, "query rows fit the P^T area");
if (job < njobs) {
const int col = job < 8 ? (8 * kh + job) * 64 : ((job & 1) ? 1152 : 1024) + kh * 64;
const int qrow = job < 8 ? row : b * L + bi;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_PT + tid * 16),
"l"(reinterpret_cast<const uint4*>(qkv + (int64_t)qrow * 2304 + col) + part) : "memory");
if (job >= 8) loc = __ldg(cache_loc + row);
}
asm volatile("cp.async.commit_group;\n" ::);
const int owned = rank < 8 ? (7 - rank) / C + 1 : 0;
const bool owner = owned > 0;
const int mgrp = tid >> 4, qd = tid & 15;
const int mslot = LMB ? warp : mgrp / GPS, sg = LMB ? 0 : mgrp % GPS;
const int mrow = 8 * kh + rank + C * mslot;
uint2 graw = make_uint2(0, 0);
if (LMB) {
if (warp < owned) graw.x = __ldcg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)row * 2304 + 1280 + mrow * 64) + lane);
} else if (sg == 0 && mslot < owned) {
graw = __ldcg(reinterpret_cast<const uint2*>(qkv + (int64_t)row * 2304 + 1280 + mrow * 64) + qd);
}
if (tid == 0 && owner)
asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (int64_t)row * 1024 + (8 * kh + rank) * 64));
if (tid == 0 && owner) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NREC * 264));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const uint32_t off_base = sbase + (tid >> 2) * 128 + (((kh * 4 + (tid & 3)) ^ ((tid >> 2) & 7)) << 4);
const uint8_t* kc_ch = kc + kh * 64 + (tid & 3) * 16;
const uint8_t* vc_ch = vc + kh * 64 + (tid & 3) * 16;
int n_c = gn;
if (seq != guess) {
const int ncached = min(seq, W - nblk);
const int per = (ncached + nblk + C - 1) / C;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int* pt = page_table + (int64_t)b * pts + c0;
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
pg[u] = kr < n_c ? __ldg(pt + kr) : 0;
}
}
const int n_t = n_c + (last ? nblk : 0);
int64_t src_arr[T];
int nb_arr[T];
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
nb_arr[u] = kr < n_c ? 16 : 0;
src_arr[u] = (int64_t)pg[u] << 7;
if (kr >= n_c && kr < n_t) continue;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + u * 8192), "l"(kc_ch + src_arr[u]), "r"(nb_arr[u]));
}
asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
if (kr >= n_c && kr < n_t) continue;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + S::OFF_V + u * 8192), "l"(vc_ch + src_arr[u]), "r"(nb_arr[u]));
}
asm volatile("cp.async.commit_group;\n" ::);
asm volatile("cp.async.wait_group 2;\n" ::: "memory");
if (job < njobs) raw = *reinterpret_cast<const uint4*>(smem + S::OFF_PT + tid * 16);
{
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= 8 && (job & 1);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job < njobs) {
float mul = 1.0f / vsc;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + (job < 8 ? jt : bi));
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float rd = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(rd), c = __cosf(rd);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < 8 ? 1.0f : 1.0f / ksc;
}
uint2 q8;
if (job < 8 && L == 1) {
uint2 ql;
d1q_split4(x, D1Q_QSF, q8.x, ql.x);
d1q_split4(x + 4, D1Q_QSF, q8.y, ql.y);
const int qo = job * 128 + (((kh * 4 + (part >> 1)) ^ job) << 4) + (part & 1) * 8;
*reinterpret_cast<uint2*>(Qs + qo) = q8;
*reinterpret_cast<uint2*>(Qs + (S::OFF_QL - S::OFF_Q) + qo) = ql;
} else {
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
}
if (job < 8) {
if (L != 1) *reinterpret_cast<uint2*>(Qs + job * 128 + (((kh * 4 + (part >> 1)) ^ job) << 4) + (part & 1) * 8) = q8;
} else {
const int rr = n_c + bi;
if (bi == jt) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((kh * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
(part & 1) * 8) = q8;
}
}
}
cp_wait<1>();
fence_async();
__syncthreads();
G111S(1, clock64());
const int h = kh;
float o[4] = {0.f, 0.f, 0.f, 0.f}, mrec[2], lt[2];
uint32_t rbar0 = 0, rbar1 = 0, ro_addr0 = 0, ro_addr1 = 0;
const float sl = qk_scale * ksc / (L == 1 ? D1Q_QSF : 1.f);
const uint32_t ptb = sbase + S::OFF_PT;
float s[T][4];
if (warp < 4) {
const uint32_t k_lo = desc_lo(sbase + h * 64), q_lo = desc_lo(sbase + S::OFF_Q + h * 64);
#pragma unroll
for (int u = 0; u < T; u++)
#pragma unroll
for (int e = 0; e < 4; e++) s[u][e] = 0.f;
if constexpr (L == 1) {
float sx[T][8];
#pragma unroll
for (int u = 0; u < T; u++)
#pragma unroll
for (int e = 0; e < 8; e++) sx[u][e] = 0.f;
wg_fence();
#pragma unroll
for (int u = 0; u < T; u++) {
d1q_wgmma_n16(sx[u], desc(k_lo + u * 512), desc(q_lo), 0);
d1q_wgmma_n16(sx[u], desc(k_lo + u * 512 + 2), desc(q_lo + 2), 1);
}
wg_commit();
wg_wait<0>();
#pragma unroll
for (int u = 0; u < T; u++)
#pragma unroll
for (int e = 0; e < 4; e++) s[u][e] = fmaf(sx[u][e + 4], 0.0625f, sx[u][e]);
} else {
wg_fence();
#pragma unroll
for (int u = 0; u < T; u++) {
wgmma_e4m3_n8(s[u], desc(k_lo + u * 512), desc(q_lo), 0);
wgmma_e4m3_n8(s[u], desc(k_lo + u * 512 + 2), desc(q_lo + 2), 1);
}
wg_commit();
wg_wait<0>();
}
G111S(10, clock64());
float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
for (int u = 0; u < T; u++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int key = u * 64 + warp * 16 + g + 8 * (i >> 1);
s[u][i] = key < n_t ? s[u][i] : -INFINITY;
mx[i & 1] = fmaxf(mx[i & 1], s[u][i]);
}
#pragma unroll
for (int e = 0; e < 2; e++) {
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 4));
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 8));
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffffu, mx[e], 16));
}
if (lane < 4) *reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = make_float2(mx[0], mx[1]);
}
cp_wait<0>();
__syncthreads();
if (warp < 4) {
uint32_t a[T][8];
#pragma unroll
for (int u = 0; u < T; u++) vt_frag(a[u], sbase + S::OFF_V + u * 8192, h, warp, lane);
float ref[2], l[2] = {0.f, 0.f};
#pragma unroll
for (int e = 0; e < 2; e++) {
const int c = 2 * t + e;
const float m = fmaxf(fmaxf(red[c], red[8 + c]), fmaxf(red[16 + c], red[24 + c]));
ref[e] = m == -INFINITY ? 0.f : m * sl - PSHIFT;
mrec[e] = m == -INFINITY ? -1e30f : ref[e];
}
#pragma unroll
for (int u = 0; u < T; u++) {
#pragma unroll
for (int i = 0; i < 4; i++) {
s[u][i] = exp2f(fmaf(s[u][i], sl, -ref[i & 1]));
if constexpr (!NOL) l[i & 1] += s[u][i];
}
store_pt8w(ptb + u * 1024, s[u], warp, lane);
}
auto stage_l = [&]() {
#pragma unroll
for (int e = 0; e < 2; e++) {
l[e] += __shfl_xor_sync(0xffffffffu, l[e], 4);
l[e] += __shfl_xor_sync(0xffffffffu, l[e], 8);
l[e] += __shfl_xor_sync(0xffffffffu, l[e], 16);
}
if (lane < 4) *reinterpret_cast<float2*>(red + 32 + warp * 8 + 2 * lane) = make_float2(l[0], l[1]);
};
if constexpr (!LATE_L && !NOL) stage_l();
fence_async();
named_sync(1, 128);
G111S(11, clock64());
const uint32_t pt_lo = desc_lo(ptb);
wg_fence();
#pragma unroll
for (int u = 0; u < T; u++) {
wgmma_e4m3_n8_rs(o, a[u], desc(pt_lo + u * 64));
wgmma_e4m3_n8_rs(o, a[u] + 4, desc(pt_lo + u * 64 + 2));
}
wg_commit();
if constexpr (LATE_L && !NOL) {
stage_l();
named_sync(2, 128);
}
{
const int R0 = 2 * t, own0 = R0 % C, rec0 = (R0 / C) * NREC + rank;
const uint32_t ro_local = sbase + S::OFF_RO + rec0 * 256 + (warp * 16 + 2 * g) * 4;
rbar0 = mapa(bar, own0);
ro_addr0 = mapa(ro_local, own0);
rbar1 = mapa(bar, (R0 + 1) % C);
const int rec1 = ((R0 + 1) / C) * NREC + rank;
ro_addr1 = mapa(sbase + S::OFF_RO + rec1 * 256 + (warp * 16 + 2 * g) * 4, (R0 + 1) % C);
}
#pragma unroll
for (int e = 0; e < 2; e++) {
const int c = 2 * t + e;
lt[e] = NOL ? 0.f : red[32 + c] + red[40 + c] + red[48 + c] + red[56 + c];
}
asm volatile("" : "+r"(ro_addr0), "+r"(ro_addr1), "+r"(rbar0), "+r"(rbar1));
wg_wait<0>();
G111S(2, clock64());
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
if (warp < 4) {
push2(ro_addr0, o[0], o[2], rbar0);
push2(ro_addr1, o[1], o[3], rbar1);
if (warp == 0 && g == 0) {
#pragma unroll
for (int e = 0; e < 2; e++) {
const int R = 2 * t + e;
const int own = R % C;
const int rec = (R / C) * NREC + rank;
push2(mapa(sbase + S::OFF_RML + rec * 8, own), mrec[e], lt[e], e ? rbar1 : rbar0);
}
}
}
G111S(3, clock64());
if (!owner) {
G111S(5, clock64());
G111S(9, gtime());
return;
}
if (LMB && warp >= owned) return;
float sig[4];
{
asm volatile("" : "+r"(graw.x), "+r"(graw.y));
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]);
sig[0] = 1.0f / (1.0f + __expf(-g0.x));
sig[1] = 1.0f / (1.0f + __expf(-g0.y));
if constexpr (LMB == 0) {
const float2 g1 = __bfloat1622float2(gv[1]);
sig[2] = 1.0f / (1.0f + __expf(-g1.x));
sig[3] = 1.0f / (1.0f + __expf(-g1.y));
}
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
G111S(4, clock64());
if constexpr (LMB == 3) {
static_assert((NREC & (NREC - 1)) == 0 && NREC >= 4 && NREC <= 32, "LM 3 keeps one record per lane");
const float2* Rs = Rml + warp * NREC;
const float* Os = Ro + warp * NREC * 64 + 2 * lane;
float2 ml[NREC], v[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) ml[k] = Rs[k];
#pragma unroll
for (int k = 0; k < NREC; k++) v[k] = *reinterpret_cast<const float2*>(Os + k * 64);
const float m_own = Rs[lane & (NREC - 1)].x;
float mq[4] = {ml[0].x, ml[1].x, ml[2].x, ml[3].x};
#pragma unroll
for (int k = 4; k < NREC; k++) mq[k & 3] = fmaxf(mq[k & 3], ml[k].x);
const float w_own = exp2f(m_own - fmaxf(fmaxf(mq[0], mq[1]), fmaxf(mq[2], mq[3])));
const float epsv = 1e-5f / (vsc * vsc);
float a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float w = __shfl_sync(0xffffffffu, w_own, k);
a0 += w * v[k].x;
a1 += w * v[k].y;
}
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
*reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * 1024 + mrow * 64 + 2 * lane) =
__floats2bfloat162_rn(a0 * rn * sig[0], a1 * rn * sig[1]);
G111S(5, clock64());
G111S(9, gtime());
return;
}
if constexpr (LMB == 2) {
const float2* Rs = Rml + warp * NREC;
const float* Os = Ro + warp * NREC * 64 + 2 * lane;
float2 ml_own = (lane < NREC) ? Rs[lane] : make_float2(-INFINITY, 0.f);
float M = ml_own.x;
constexpr int R_SHFL = NREC <= 8 ? 8 : 16;
#pragma unroll
for (int x = 1; x < R_SHFL; x <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, x));
const float w_own = (lane < NREC) ? exp2f(ml_own.x - M) : 0.f;
const float wl_own = w_own * ml_own.y;
float ls = wl_own;
#pragma unroll
for (int x = 1; x < R_SHFL; x <<= 1) ls += __shfl_xor_sync(0xffffffffu, ls, x);
ls = __shfl_sync(0xffffffffu, ls, 0);
const float sa = vsc / ls;
float a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float2 v = *reinterpret_cast<const float2*>(Os + k * 64);
const float w = __shfl_sync(0xffffffffu, w_own, k);
a0 += w * v.x;
a1 += w * v.y;
}
a0 *= sa;
a1 *= sa;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
*reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * 1024 + mrow * 64 + 2 * lane) =
__floats2bfloat162_rn(a0 * rn * sig[0], a1 * rn * sig[1]);
G111S(5, clock64());
G111S(9, gtime());
return;
}
if constexpr (LMB == 1) {
const float2* Rs = Rml + warp * NREC;
const float* Os = Ro + warp * NREC * 64 + 2 * lane;
float2 ml[NREC], v[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
ml[k] = Rs[k];
v[k] = *reinterpret_cast<const float2*>(Os + k * 64);
}
float M = ml[0].x;
#pragma unroll
for (int k = 1; k < NREC; k++) M = fmaxf(M, ml[k].x);
float ls = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
const float w = exp2f(ml[k].x - M);
ls += w * ml[k].y;
a0 += w * v[k].x;
a1 += w * v[k].y;
}
const float sa = vsc / ls;
a0 *= sa;
a1 *= sa;
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
*reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * 1024 + mrow * 64 + 2 * lane) =
__floats2bfloat162_rn(a0 * rn * sig[0], a1 * rn * sig[1]);
G111S(5, clock64());
G111S(9, gtime());
return;
}
const int sv = mslot < owned ? mslot : 0;
const float2* Rs = Rml + sv * NREC;
const float* Os = Ro + sv * NREC * 64;
constexpr int NK = (NREC + 15) / 16, NG = (NREC + GPS - 1) / GPS;
float M = -INFINITY;
#pragma unroll
for (int k = 0; k < NK; k++)
if (qd + 16 * k < NREC) M = fmaxf(M, Rs[qd + 16 * k].x);
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 1));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 2));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 4));
M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 8));
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < NG; k++) {
const int rec = sg + GPS * k;
if (rec < NREC) {
const float2 ml = Rs[rec];
const float w = exp2f(ml.x - M);
ls += w * ml.y;
const float4 v = *reinterpret_cast<const float4*>(Os + rec * 64 + 4 * qd);
acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
}
}
float4* gpart = reinterpret_cast<float4*>(smem + S::OFF_PART);
float* lpart = reinterpret_cast<float*>(smem + S::OFF_PART + 128 * 16);
constexpr int WPS = 8 / SLOTS, HW = WPS / 2;
auto fold = [&]() {
acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16);
acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16);
acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
ls += __shfl_xor_sync(0xffffffffu, ls, 16);
};
fold();
if (lane < 16) {
gpart[warp * 16 + qd] = acc;
lpart[warp * 16 + qd] = ls;
}
__syncthreads();
if (warp % WPS == 0 && mslot < owned) {
const int w0 = warp + (lane >> 4) * HW;
acc = gpart[w0 * 16 + qd];
ls = lpart[w0 * 16 + qd];
#pragma unroll
for (int k = 1; k < HW; k++) {
const float4 v = gpart[(w0 + k) * 16 + qd];
acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
ls += lpart[(w0 + k) * 16 + qd];
}
fold();
}
if (sg == 0 && mslot < owned) {
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn * sig[i];
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)row * 1024 + mrow * 64 + qd * 4) = pk;
}
G111S(5, clock64());
G111S(9, gtime());
}
__device__ __forceinline__ void wgmma_e4m3_n16(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
: "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_e4m3_n16_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
#define VQS_QSF 5.4730064863875f
__device__ __forceinline__ float vqs_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void vqs_split4(const float* x, uint32_t& hi, uint32_t& lo) {
const float a0 = vqs_bf16(x[0] * VQS_QSF), a1 = vqs_bf16(x[1] * VQS_QSF), a2 = vqs_bf16(x[2] * VQS_QSF), a3 = vqs_bf16(x[3] * VQS_QSF);
hi = f2_to_e4m3x2(a0, a1) | (f2_to_e4m3x2(a2, a3) << 16);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = f2_to_e4m3x2(a0 - h01.x, a1 - h01.y) | (f2_to_e4m3x2(a2 - h23.x, a3 - h23.y) << 16);
}
template <int L, int C>
struct WgMtok2Shape {
static constexpr int W = 2048;
static constexpr int MAX_KEYS = W + 1;
static constexpr int PER = (MAX_KEYS + C - 1) / C;
static constexpr int T = (PER + 63) / 64;
static constexpr int QROWS = 16;
static constexpr int SLOTS = (QROWS + C - 1) / C;
static constexpr int NREC = C;
static constexpr int RING = T * 64 * 128;
static constexpr int OFF_V = RING;
static constexpr int OFF_Q = 2 * RING;
static constexpr int OFF_QL = OFF_Q + 2 * 1024;
static constexpr int OFF_PT = OFF_QL + 2 * 1024;
static constexpr int OFF_RED = OFF_PT + 2 * T * 1024;
static constexpr int OFF_RO = (OFF_RED + 512 + 15) / 16 * 16;
static constexpr int OFF_RML = OFF_RO + SLOTS * NREC * 64 * 4;
static constexpr int OFF_BAR = (OFF_RML + SLOTS * NREC * 8 + 15) / 16 * 16;
static constexpr int SMEM = OFF_BAR + 16 + 1024;
};
template <int L, int C, int MINB, int LM>
__global__ void __launch_bounds__(256, MINB) slide_wg_mtok2_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = WgMtok2Shape<L, C>;
constexpr int W = S::W, T = S::T, NREC = S::NREC, SLOTS = S::SLOTS, QROWS = S::QROWS;
G111ENTRY
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem_raw);
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
float* red = reinterpret_cast<float*>(smem + S::OFF_RED);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int cl = blockIdx.x / C;
const int kh = cl & 1;
const int tg = cl >> 1;
const int NG_CL = L / 2;
const int b = tg / NG_CL;
const int jt0 = (tg % NG_CL) * 2;
const int row0 = b * L + jt0;
const int nblk = jt0 + 2;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int owned = rank < QROWS ? (QROWS - 1 - rank) / C + 1 : 0;
const bool owner = owned > 0;
const int seq = __ldg(seq_lens + b);
const int guess = max(0, pts - L);
const int gcached = min(guess, W - 1 - jt0);
constexpr int per = T * 64;
const int glo = min(rank * per, gcached);
const int ghi = last ? gcached : min((rank + 1) * per, gcached);
const int gn = ghi - glo;
int c0 = guess - gcached + glo;
const int* gpt = page_table + (int64_t)b * pts + c0;
int pg[T];
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
pg[u] = kr < gn ? __ldg(gpt + kr) : 0;
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int job = tid >> 3;
const int njobs = last ? QROWS + 2 * nblk : QROWS;
const int bi = (job - QROWS) >> 1;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
uint4 raw = make_uint4(0, 0, 0, 0);
int64_t loc = 0;
if (job < njobs) {
const int q_tok = job >> 3, q_h = job & 7;
const int col = job < QROWS ? (8 * kh + q_h) * 64 : ((job & 1) ? 1152 : 1024) + kh * 64;
const int qrow = job < QROWS ? (row0 + q_tok) : (b * L + bi);
raw = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)qrow * 2304 + col) + part);
if (job >= QROWS && bi >= jt0) loc = __ldg(cache_loc + b * L + bi);
}
const int mslot = warp;
const int m_qrow = rank + C * mslot;
const int m_tok = m_qrow >> 3;
const int m_head = 8 * kh + (m_qrow & 7);
uint32_t graw_x = 0;
if (warp < owned) {
graw_x = __ldg(reinterpret_cast<const uint32_t*>(qkv + (int64_t)(row0 + m_tok) * 2304 + 1280 + m_head * 64) + lane);
}
if (tid == 0 && owner)
asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (int64_t)(row0 + (rank >> 3)) * 1024 + (8 * kh + (rank & 7)) * 64));
if (tid == 0 && owner) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(owned * NREC * 264));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const uint32_t off_base = sbase + (tid >> 2) * 128 + (((kh * 4 + (tid & 3)) ^ ((tid >> 2) & 7)) << 4);
const uint8_t* kc_ch = kc + kh * 64 + (tid & 3) * 16;
const uint8_t* vc_ch = vc + kh * 64 + (tid & 3) * 16;
int n_c = gn;
if (seq != guess) {
const int ncached = min(seq, W - 1 - jt0);
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
n_c = hi - lo;
c0 = seq - ncached + lo;
const int* pt = page_table + (int64_t)b * pts + c0;
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
pg[u] = kr < n_c ? __ldg(pt + kr) : 0;
}
}
const int n_t = n_c + (last ? nblk : 0);
int64_t src_arr[T];
int nb_arr[T];
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
nb_arr[u] = kr < n_c ? 16 : 0;
src_arr[u] = (int64_t)pg[u] << 7;
if (kr >= n_c && kr < n_t) continue;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + u * 8192), "l"(kc_ch + src_arr[u]), "r"(nb_arr[u]));
}
asm volatile("cp.async.commit_group;\n" ::);
{
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= QROWS && (job & 1);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job < njobs) {
float mul = 1.0f / vsc;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + (job < QROWS ? (jt0 + (job >> 3)) : bi));
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float rd = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(rd), c = __cosf(rd);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < QROWS ? 1.0f : 1.0f / ksc;
}
uint2 q8;
if (job < QROWS) {
uint2 q8l;
vqs_split4(x, q8.x, q8l.x);
vqs_split4(x + 4, q8.y, q8l.y);
const int qo = job * 128 + (((kh * 4 + (part >> 1)) ^ (job & 7)) << 4) + (part & 1) * 8;
*reinterpret_cast<uint2*>(Qs + qo) = q8;
*reinterpret_cast<uint2*>(Qs + (S::OFF_QL - S::OFF_Q) + qo) = q8l;
} else {
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
const int rr = n_c + bi;
if (bi >= jt0) *reinterpret_cast<uint2*>((is_v ? vc : kc) + loc * 128 + kh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(smem + (is_v ? S::OFF_V : 0) + rr * 128 + (((kh * 4 + (part >> 1)) ^ (rr & 7)) << 4) +
(part & 1) * 8) = q8;
}
}
}
#pragma unroll
for (int u = 0; u < T; u++) {
const int kr = (tid >> 2) + 64 * u;
if (kr >= n_c && kr < n_t) continue;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(off_base + S::OFF_V + u * 8192), "l"(vc_ch + src_arr[u]), "r"(nb_arr[u]));
}
asm volatile("cp.async.commit_group;\n" ::);
cp_wait<1>();
fence_async();
__syncthreads();
G111S(1, clock64());
const int h = kh;
float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
float mrec[2][2];
const float sl = qk_scale * ksc / VQS_QSF;
const uint32_t ptb = sbase + S::OFF_PT;
uint32_t s[T][4];
if (warp < 4) {
const uint32_t k_lo = desc_lo(sbase + h * 64), q_lo = desc_lo(sbase + S::OFF_Q + h * 64);
const uint32_t ql_lo = desc_lo(sbase + S::OFF_QL + h * 64);
wg_fence();
#pragma unroll
for (int u = 0; u < T; u++) {
wgmma_e4m3_n16_h(s[u], desc(k_lo + u * 512), desc(q_lo), 0);
wgmma_e4m3_n16_h(s[u], desc(k_lo + u * 512 + 2), desc(q_lo + 2), 1);
wgmma_e4m3_n16_h(s[u], desc(k_lo + u * 512), desc(ql_lo), 1);
wgmma_e4m3_n16_h(s[u], desc(k_lo + u * 512 + 2), desc(ql_lo + 2), 1);
}
wg_commit();
wg_wait<0>();
G111S(10, clock64());
const int klo0 = max(0, seq + jt0 - (W - 1) - c0);
const int khi0 = min(n_t, seq + jt0 + 1 - c0);
const int klo1 = max(0, seq + jt0 + 1 - (W - 1) - c0);
const int khi1 = min(n_t, seq + jt0 + 2 - c0);
const unsigned klen0 = (unsigned)max(0, khi0 - klo0);
const unsigned klen1 = (unsigned)max(0, khi1 - klo1);
uint32_t hm[2] = {0xFC00FC00u, 0xFC00FC00u};
#pragma unroll
for (int u = 0; u < T; u++) {
#pragma unroll
for (int r = 0; r < 2; r++) {
const int key = u * 64 + warp * 16 + g + 8 * r;
s[u][r] = ((unsigned)(key - klo0) < klen0) ? s[u][r] : 0xFC00FC00u;
hm[0] = hmax2u(hm[0], s[u][r]);
s[u][2 + r] = ((unsigned)(key - klo1) < klen1) ? s[u][2 + r] : 0xFC00FC00u;
hm[1] = hmax2u(hm[1], s[u][2 + r]);
}
}
#pragma unroll
for (int j = 0; j < 2; j++) {
hm[j] = hmax2u(hm[j], __shfl_xor_sync(0xffffffffu, hm[j], 4));
hm[j] = hmax2u(hm[j], __shfl_xor_sync(0xffffffffu, hm[j], 8));
hm[j] = hmax2u(hm[j], __shfl_xor_sync(0xffffffffu, hm[j], 16));
}
if (lane < 4) {
*reinterpret_cast<float2*>(red + warp * 8 + 2 * lane) = f2ofh(hm[0]);
*reinterpret_cast<float2*>(red + 64 + warp * 8 + 2 * lane) = f2ofh(hm[1]);
}
}
cp_wait<0>();
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
__syncthreads();
if (warp >= 4) {
G111S(3, clock64());
G111S(5, clock64());
G111S(9, gtime());
return;
}
if (warp < 4) {
uint32_t a[T][8];
#pragma unroll
for (int u = 0; u < T; u++) vt_frag(a[u], sbase + S::OFF_V + u * 8192, h, warp, lane);
float ref[2][2];
#pragma unroll
for (int j = 0; j < 2; j++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int c = j * 64 + 2 * t + e;
const float m = fmaxf(fmaxf(red[c], red[8 + c]), fmaxf(red[16 + c], red[24 + c]));
ref[j][e] = m == -INFINITY ? 0.f : floorf(fmaf(m, sl, -PSHIFT));
mrec[j][e] = m == -INFINITY ? -1e30f : ref[j][e];
}
{
const uint32_t a2 = h2of(8.f * sl, 8.f * sl);
#pragma unroll
for (int j = 0; j < 2; j++) {
const uint32_t c2 = h2of(1592.f - 8.f * ref[j][0], 1592.f - 8.f * ref[j][1]);
#pragma unroll
for (int u = 0; u < T; u++)
store_pt8x(ptb + u * 2048 + j * 1024, lin_h4n(s[u][2 * j], s[u][2 * j + 1], a2, c2), warp, lane);
}
}
fence_async();
named_sync(1, 128);
G111S(11, clock64());
const uint32_t pt_lo = desc_lo(ptb);
wg_fence();
#pragma unroll
for (int u = 0; u < T; u++) {
wgmma_e4m3_n16_rs(o, a[u], desc(pt_lo + u * 128));
wgmma_e4m3_n16_rs(o, a[u] + 4, desc(pt_lo + u * 128 + 2));
}
wg_commit();
if (warp == 0 && g == 0) {
#pragma unroll
for (int j = 0; j < 2; j++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int R = 8 * j + 2 * t + e;
const int own = R % C;
const int rec = (R / C) * NREC + rank;
push2(mapa(sbase + S::OFF_RML + rec * 8, own), mrec[j][e], 0.f, mapa(bar, own));
}
}
wg_wait<0>();
G111S(2, clock64());
}
if (warp < 4) {
#pragma unroll
for (int j = 0; j < 2; j++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int R = 8 * j + 2 * t + e;
const int own = R % C;
const int rec = (R / C) * NREC + rank;
const uint32_t rbar = mapa(bar, own);
push2(mapa(sbase + S::OFF_RO + rec * 256 + (warp * 16 + 2 * g) * 4, own), o[4 * j + e], o[4 * j + 2 + e], rbar);
}
}
G111S(3, clock64());
if (!owner) {
G111S(5, clock64());
G111S(9, gtime());
return;
}
if (warp >= owned) return;
float sig0, sig1;
{
const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(&graw_x);
const float2 g0 = __bfloat1622float2(gv);
sig0 = 1.0f / (1.0f + __expf(-g0.x));
sig1 = 1.0f / (1.0f + __expf(-g0.y));
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
G111S(4, clock64());
const float2* Rs = Rml + warp * NREC;
const float* Os = Ro + warp * NREC * 64 + 2 * lane;
float2 ml[NREC], v[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) {
ml[k] = Rs[k];
}
#pragma unroll
for (int k = 0; k < NREC; k++) {
v[k] = *reinterpret_cast<const float2*>(Os + k * 64);
}
float M = ml[0].x;
#pragma unroll
for (int k = 1; k < NREC; k++) M = fmaxf(M, ml[k].x);
const float epsv = 1e-5f / (vsc * vsc);
float w[NREC];
#pragma unroll
for (int k = 0; k < NREC; k++) w[k] = pow2i(ml[k].x - M);
float a0 = 0.f, a1 = 0.f;
#pragma unroll
for (int k = 0; k < NREC; k++) {
a0 += w[k] * v[k].x;
a1 += w[k] * v[k].y;
}
float ss = a0 * a0 + a1 * a1;
#pragma unroll
for (int x = 1; x < 32; x <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, x);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + epsv);
*reinterpret_cast<__nv_bfloat162*>(out + (int64_t)(row0 + m_tok) * 1024 + m_head * 64 + 2 * lane) =
__floats2bfloat162_rn(a0 * rn * sig0, a1 * rn * sig1);
G111S(5, clock64());
G111S(9, gtime());
}
template <int L, int C, int MINB, int PAD, int LM>
cudaLaunchConfig_t wg_config(int batch, cudaStream_t stream, cudaLaunchAttribute* attr) {
constexpr int RAW_SMEM = (L == 8) ? WgMtok2Shape<L, C>::SMEM : WgShape<L, C>::SMEM;
constexpr int SMEM = RAW_SMEM > PAD ? RAW_SMEM : PAD;
static bool configured = false;
if (!configured) {
if constexpr (L == 8) {
auto kern = slide_wg_mtok2_kernel<L, C, MINB, LM>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
} else {
auto kern = slide_wg_kernel<L, C, MINB, LM>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}
configured = true;
}
cudaLaunchConfig_t cfg = {};
constexpr int G_CL = (L == 8) ? (L / 2) : L;
cfg.gridDim = dim3(batch * G_CL * 2 * C, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = stream;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
add_cpol(cfg, attr);
return cfg;
}
template <int L, int C, int MINB, int PAD, int LM>
int wg_clusters() {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = wg_config<L, C, MINB, PAD, LM>(1, nullptr, attr);
int n = 0;
if constexpr (L == 8) {
cudaOccupancyMaxActiveClusters(&n, slide_wg_mtok2_kernel<L, C, MINB, LM>, &cfg);
} else {
cudaOccupancyMaxActiveClusters(&n, slide_wg_kernel<L, C, MINB, LM>, &cfg);
}
return n;
}
template <int L, int C, int MINB, int PAD, int LM>
void launch_wg(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
cudaLaunchAttribute attr[3];
cudaLaunchConfig_t cfg = wg_config<L, C, MINB, PAD, LM>(batch, stream, attr);
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err;
if constexpr (L == 8) {
auto kern = slide_wg_mtok2_kernel<L, C, MINB, LM>;
err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
(uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
} else {
auto kern = slide_wg_kernel<L, C, MINB, LM>;
err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
(uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
}
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_wg launch failed: ") + cudaGetErrorString(err));
}
}
}
using namespace g111;
void slide_head(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream) {
switch (idx) {
@@HEAD_CASES@@
}
}
void slide_stream(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream) {
switch (idx) {
@@STREAM_CASES@@
}
}
int stream_max_clusters(int idx) {
switch (idx) {
@@CLUSTER_CASES@@
}
return 0;
}
void slide_headvt(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream) {
switch (idx) {
@@HVT_CASES@@
}
}
int headvt_max_clusters(int idx) {
switch (idx) {
@@HVT_CLUSTER_CASES@@
}
return 0;
}
void slide_wg(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream) {
switch (idx) {
@@WG_CASES@@
}
}
int wg_max_clusters(int idx) {
switch (idx) {
@@WG_CLUSTER_CASES@@
}
return 0;
}
"""))

STREAM_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
void slide_stream(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream);
void slide_decode(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
slide_stream((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
(int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}
int stream_max_clusters(int idx);
int64_t stream_occupancy(int64_t idx) { return stream_max_clusters((int)idx); }
int headvt_max_clusters(int idx);
int64_t headvt_occupancy(int64_t idx) { return headvt_max_clusters((int)idx); }
void slide_headvt(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream);
void slide_verify_head(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
slide_headvt((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
(int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}
void slide_head(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream);
void slide_wg(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out,
float qk_scale, int batch, cudaStream_t stream);
int wg_max_clusters(int idx);
int64_t wg_occupancy(int64_t idx) { return wg_max_clusters((int)idx); }
void slide_wg_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
slide_wg((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
(int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}
void slide_decode_head(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t idx) {
slide_head((int)idx, qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale,
(int)seq_lens.size(0), at::cuda::getCurrentCUDAStream());
}
"""

PAD1 = 120 * 1024
STREAM_CONFIGS = [(16, 32, 2, 2, 0, 4, 0), (8, 16, 3, 4, 0, 4, 0), (6, 32, 3, 1, PAD1, 4, 0), (3, 32, 3, 1, PAD1, 4, 0)]
STREAM_ROUTE = {16: 2, 32: 3}
VT_CONFIGS = [(8, 64, 2, 1, PAD1, 4, 1)]
VT_BASE = len(STREAM_CONFIGS)
STREAM_CONFIGS = STREAM_CONFIGS + VT_CONFIGS
VT_IDX = 0
HEAD_CONFIGS = [(16, 2, 64)]
HEAD_IDX = 0
HVT_CONFIGS = [(8, 4, 64, 2, 0)]
HVT_IDX = 0
VERIFY1_HEAD = True
WG_CONFIGS = [(8, 9, 1, PAD1, 1), (1, 8, 1, 0, 7)]
WG_VERIFY1 = 0
WG_DECODE1 = 1
WG_POL = {0: 0, 1: 0}


def _stream_cases(fmt):
 return "\n".join(fmt.format(i, *c) for i, c in enumerate(STREAM_CONFIGS))


STREAM_CPP += r"""
namespace g111 {
void flat_run(int idx, const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq,
void* kc, void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream, float* parts, void* mls, unsigned* tickets);
int flat_occupancy(int idx, int what);
}
void flat_decode(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor kc, torch::Tensor vc, torch::Tensor cache_loc, torch::Tensor ksp, torch::Tensor vsp,
torch::Tensor out, double qk_scale, int64_t idx, torch::Tensor parts, torch::Tensor mls, torch::Tensor tickets) {
g111::flat_run((int)idx,qkv.data_ptr(),seq_lens.data_ptr<int>(),page_table.data_ptr<int>(),(int)page_table.stride(0),
inv_freq.data_ptr<float>(),kc.data_ptr(),vc.data_ptr(),cache_loc.data_ptr<int64_t>(),ksp.data_ptr<float>(),
vsp.data_ptr<float>(),out.data_ptr(),(float)qk_scale,(int)qkv.size(0),at::cuda::getCurrentCUDAStream(),
parts.data_ptr<float>(),mls.data_ptr(),(unsigned*)tickets.data_ptr());
}
int flat_occupancy(int64_t idx, int64_t what) { return g111::flat_occupancy((int)idx,(int)what); }
"""


def _stream_module():
 cpp = STREAM_CPP + "\nvoid set_pdl(bool on);\nvoid set_cpol(int64_t p);\n"
 return _unit(
 name="okc_attention_stream_v61x",
 cpp_sources=[cpp],
 cuda_sources=[CLUSTER_SRC.replace("@@HEAD_CASES@@", "\n".join(
 f"        case {i}: launch_head<{c}, {nw}, {tr}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, "
 "ksp, vsp, out, qk_scale, batch, stream); break;" for i, (c, nw, tr) in enumerate(HEAD_CONFIGS))).replace(
 "@@STREAM_CASES@@", _stream_cases(
 "        case {0}: launch_stream<{1}, {2}, {3}, {4}, {5}, {6}, {7}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, "
 "ksp, vsp, out, qk_scale, batch, stream); break;")).replace("@@CLUSTER_CASES@@", _stream_cases(
 "        case {0}: return stream_clusters<{1}, {2}, {3}, {4}, {5}, {6}, {7}>();")).replace(
 "@@HVT_CASES@@", "\n".join(
 f"        case {i}: launch_headvt<{', '.join(map(str, c))}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, "
 "cache_loc, ksp, vsp, out, qk_scale, batch, stream); break;" for i, c in enumerate(HVT_CONFIGS))).replace(
 "@@HVT_CLUSTER_CASES@@", "\n".join(
 f"        case {i}: return headvt_clusters<{', '.join(map(str, c))}>();" for i, c in enumerate(HVT_CONFIGS))).replace(
 "@@WG_CASES@@", "\n".join(
 f"        case {i}: launch_wg<{', '.join(map(str, c))}>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, "
 "cache_loc, ksp, vsp, out, qk_scale, batch, stream); break;" for i, c in enumerate(WG_CONFIGS))).replace(
 "@@WG_CLUSTER_CASES@@", "\n".join(
 f"        case {i}: return wg_clusters<{', '.join(map(str, c))}>();" for i, c in enumerate(WG_CONFIGS)))],
 functions=["flat_decode", "flat_occupancy", "slide_decode", "slide_decode_head", "slide_verify_head", "stream_occupancy", "headvt_occupancy",
 "slide_wg_run", "wg_occupancy", "set_pdl", "set_cpol"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )

_INV_FREQ = {}


def _inv_freq(theta, device):
 inv = _INV_FREQ.get(theta)
 if inv is None:
  inv = _INV_FREQ[theta] = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
 return inv


_FLAT_WORK = {}


def _flat_work(device, batch, c):
 key = (device.index, batch, c)
 work = _FLAT_WORK.get(key)
 if work is None:
  work = (torch.empty((batch,16,c,64),device=device,dtype=torch.float32),
  torch.empty((batch,16,c,2),device=device,dtype=torch.float32),
  torch.zeros((batch,32),device=device,dtype=torch.int32))
  _FLAT_WORK[key] = work
 return work
FLAT_CONFIGS = [(16, 1, 64, 8, -1498223753), (8, 2, 64, 3, -1540166793)]
FLAT_ROUTE = {16: 0, 32: 1}


def _flat_decode(data, cfg):
 qkv = data["qkv"]
 batch = cfg["batch"]
 idx = FLAT_ROUTE[batch]
 c = FLAT_CONFIGS[idx][0]
 work = _flat_work(qkv.device, batch, c)
 out = torch.empty((batch,1,1024),dtype=torch.bfloat16,device=qkv.device)
 _STREAM.flat_decode(qkv,data["seq_lens"],data["page_table"],_inv_freq(cfg["rope_theta"],qkv.device),
 data["k_cache"],data["v_cache"],data["cache_loc"],data["k_scale"],data["v_scale"],out,
 cfg["sm_scale"]*cfg["qk_scale_factor"]*LOG2E,idx,*work)
 return out


def _slide_decode(data, cfg):
 batch = cfg["batch"]
 if batch in FLAT_ROUTE:
  return _flat_decode(data, cfg)
 qkv = data["qkv"]
 out = torch.empty((batch, 1, 1024), dtype=torch.bfloat16, device=qkv.device)
 launch, idx = (_STREAM.slide_decode_head, HEAD_IDX) if batch == 1 else (_STREAM.slide_decode, STREAM_ROUTE.get(batch, 1))
 if batch == 1 and WG_DECODE1 is not None:
  launch, idx = _STREAM.slide_wg_run, WG_DECODE1
  _STREAM.set_cpol(WG_POL[idx])
 launch(qkv, data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], qkv.device), data["k_cache"],
 data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
 cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, idx)
 return out


VFLAT_BUILD = [(8, 4, 4, 2, 1), (8, 2, 2, 2, 2)]

VSLIDE_SRC = ((r"""
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
static int g_ring_policy = 0;
void set_ring_policy(int64_t p) { g_ring_policy = (int)p; }
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
namespace g61pw {
""" + _MMA_F16_BLOCK + r"""__device__ __forceinline__ int swz(int row, int byte) {
return row * 128 + ((((byte >> 4) ^ (row & 7))) << 4) + (byte & 15);
}
__device__ __forceinline__ uint32_t mapa(uint32_t addr, int rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
return r;
}
__device__ __forceinline__ void push4(uint32_t raddr, float4 v, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void push2(uint32_t raddr, float a, float b, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
::"r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t desc_lo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc(uint32_t lo) { return (uint64_t(64u | (1u << 30)) << 32) | lo; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgmma_e4m3(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, %32, %33, p, 1, 1;\n}\n"
: QCONS : "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void wgmma_f16_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
: QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_e4m3_n16(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
: "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ void qk16(float* s, uint32_t q_lo, uint32_t k_lo) {
wg_fence();
wgmma_e4m3_n16(s, desc(q_lo), desc(k_lo), 0);
wgmma_e4m3_n16(s, desc(q_lo + 2), desc(k_lo + 2), 1);
wg_commit();
}
__device__ __forceinline__ void qk(float* s, uint32_t q_lo, uint32_t k_lo) {
wg_fence();
wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
wg_commit();
}
template <int ROWS>
__device__ __forceinline__ void v_to_f16(uint32_t vt, uint32_t vst, int h, int t) {
const int r = t & (ROWS - 1), sw = r & 7;
if (ROWS == 16 && t >= 64) return;
#pragma unroll
for (int k = 0; k < (ROWS == 64 ? 2 : 1); ++k) {
const int ci = ROWS == 64 ? (t >> 6) + 2 * k : t >> 4;
""" + _PACK_F16X2_BLOCK + r"""template <int G>
__device__ __forceinline__ void exp_pack(const float* x, uint32_t* p, uint32_t* hs) {
hs[0] = hs[1] = 0;
#pragma unroll
for (int g = 0; g < G; ++g)
#pragma unroll
for (int k = 0; k < 2; ++k) {
p[2 * g + k] = pack_f16x2(exp2f(x[4 * g + 2 * k]), exp2f(x[4 * g + 2 * k + 1]));
hs[k] = hadd2(hs[k], p[2 * g + k]);
}
}
template <int G>
__device__ __forceinline__ void softmax_f16x2(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
float sl, bool force) {
#pragma unroll
for (int i = 0; i < 4 * G; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
}
if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
const bool vis = mx[k] != -INFINITY;
const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
const float alpha = exp2f(-d);
if (vis) has[k] = 1.f;
nb[k] -= d;
l[k] *= alpha;
#pragma unroll
for (int g = 0; g < 8; ++g) {
if (g < G) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
}
}
}
uint32_t hs[2];
exp_pack<G>(s, p, hs);
#pragma unroll
for (int k = 0; k < 2; ++k) {
float2 f = sum_f16x2(hs[k]);
l[k] += f.x + f.y;
}
}
__device__ __forceinline__ void pv(float* o, const uint32_t* p, uint32_t v_lo) {
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
wg_commit();
}
__device__ __forceinline__ uint64_t desc_il(uint32_t addr) {
return (uint64_t(32u) << 32) | ((addr & 0x3FFFF) >> 4) | (8u << 16);
}
__device__ __forceinline__ void wgmma_e4m3_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
__device__ __forceinline__ uint32_t e4m3x4(float a, float b, float c, float d) {
return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)
| (__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16);
}
__device__ __forceinline__ void v_transpose(uint32_t vs, uint32_t vt, int h, int kg, int lane) {
const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
#pragma unroll
for (int c = 0; c < 4; c += 2) {
const int key = 16 * kg + 8 * (mi & 1) + ri, chunk = c + (mi >> 1);
const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
for (int cc = 0; cc < 2; ++cc) {
const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
const int d = 16 * (c + cc) + 2 * j;
const uint32_t dst = vt + (((d >> 3) * 4 + kg) << 7) + ((d & 7) << 4) + 4 * t;
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst), "r"(prmt(a, b, 0x6420)) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + 16), "r"(prmt(a, b, 0x7531)) : "memory");
}
}
}
template <bool WIDE>
__device__ __forceinline__ void v_fill(uint32_t vs, uint32_t vt, int h, int w, int lane) {
if (WIDE || w == 0) v_transpose(vs, vt, h, w, lane);
else if (w == 1) {
const uint32_t dst = vt + (((lane >> 2) * 4 + 1) << 7) + (lane & 3) * 32;
asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst), "r"(0u) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst + 16), "r"(0u) : "memory");
}
}
template <int G>
__device__ __forceinline__ void softmax_fp8(float* s, uint32_t* p, float* nb, float* has, float* l, float* o,
float sl, bool force) {
#pragma unroll
for (int i = 0; i < 4 * G; ++i) s[i] = fmaf(s[i], sl, nb[(i >> 1) & 1]);
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
}
if (__any_sync(0xffffffff, force || mx[0] > 8.f || mx[1] > 8.f)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -INFINITY;
const float d = has[k] != 0.f ? (mx[k] > 8.f ? mx[k] : 0.f) : (vis ? mx[k] : 0.f);
const float alpha = exp2f(-d);
if (vis) has[k] = 1.f;
nb[k] -= d;
l[k] *= alpha;
#pragma unroll
for (int g = 0; g < 8; ++g) {
if (g < G) { s[4 * g + 2 * k] -= d; s[4 * g + 2 * k + 1] -= d; }
o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha;
}
}
}
#pragma unroll
for (int i = 0; i < 4 * G; ++i) s[i] = exp2f(s[i]);
#pragma unroll
for (int g = 0; g < G; ++g) {
l[0] += s[4 * g] + s[4 * g + 1];
l[1] += s[4 * g + 2] + s[4 * g + 3];
}
#pragma unroll
for (int kk = 0; kk < (G + 3) / 4; ++kk) {
const float* x = s + 16 * kk;
p[4 * kk] = e4m3x4(x[0], x[1], x[4], x[5]);
p[4 * kk + 1] = e4m3x4(x[2], x[3], x[6], x[7]);
p[4 * kk + 2] = G > 2 ? e4m3x4(x[8], x[9], x[12], x[13]) : 0u;
p[4 * kk + 3] = G > 2 ? e4m3x4(x[10], x[11], x[14], x[15]) : 0u;
}
}
template <bool WIDE>
__device__ __forceinline__ void pv_fp8(float* o, const uint32_t* p, uint32_t vt) {
wg_fence();
wgmma_e4m3_rs(o, p, desc_il(vt));
if (WIDE) wgmma_e4m3_rs(o, p + 4, desc_il(vt + 256));
wg_commit();
}
template <int L, int C>
struct Shape {
static constexpr int W = 2048;
static constexpr int ROWS = L * 16;
static constexpr int PERT = ((W - 1 + C - 1) / C + 63) / 64 * 64;
static constexpr int PER = L == 1 ? (W - 1 + L + C - 1) / C : PERT + 16;
static constexpr int NROW = L == 1 ? (PER + 31) / 32 * 32 : PER;
static constexpr int NG = (NROW + 63) / 64;
static constexpr int RPR = ROWS / C;
static constexpr int RECV = RPR * C;
static constexpr int OFF_V = NROW * 128;
static constexpr int OFF_Q = 2 * NROW * 128;
static constexpr int OFF_RO = OFF_Q + ROWS * 64;
static constexpr int OFF_RML = OFF_RO + RECV * 64 * (L == 1 ? 4 : 2);
static constexpr int OFF_MX = OFF_RML + RECV * 8;
static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
static constexpr int OFF_VH = (OFF_BAR + 16 + 1023) / 1024 * 1024;
static constexpr int SMEM = L == 1 ? OFF_BAR + 16 : OFF_VH + 2 * 8192;
};
template <int L, int C>
__global__ void __launch_bounds__(256, L == 1 ? 1 : 2) g5w_slide_kernel(
""" + _CVTA_GENERIC_TO_SHARED_BLOCK + r"""const int per = L == 1 ? (ncached + L + C - 1) / C : S::PERT;
const int lo = min(rank * per, ncached);
const int hi = last ? ncached : min((rank + 1) * per, ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? L : 0);
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NIT];
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int row = L == 1 ? (tid >> 3) + 32 * it : ((tid & 127) >> 2) + 32 * it;
pg[it] = row < n_c ? __ldg(pt + row) : 0;
}
""" + _LDG_BLOCK + r"""if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * (L == 1 ? 264 : 136)));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
if constexpr (L == 1) {
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int row = (tid >> 3) + 32 * it;
if (row < n_c) {
const int64_t src = (int64_t)pg[it] * 128 + part * 16;
const uint32_t off = row * 128 + ((part ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
asm volatile("cp.async.commit_group;\n" ::);
} else {
const int chunk = 4 * (tid >> 7) + (tid & 3);
#pragma unroll
for (int it = 0; it < 2 * S::NG; it++) {
const int row = ((tid & 127) >> 2) + 32 * it;
if (it < NIT && row < n_c) {
const int64_t src = (int64_t)pg[it < NIT ? it : 0] * 128 + chunk * 16;
const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
if (it & 1) asm volatile("cp.async.commit_group;\n" ::);
}
}
const int pend = L == 1 ? (n + 31) & ~31 : (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
for (int i = tid; i < (pend - n) * 8; i += 256) {
""" + _LDG_BODY + r"""if constexpr (L == 1) *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
else *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
} else {
const int h = (job - ROWS) & 1;
uint8_t* cache = is_v ? vc : kc;
uint8_t* rows = is_v ? Vs : Ks;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
}
}
if constexpr (L == 8) fence_async();
__syncthreads();
if constexpr (L == 1) {
""") + _SLIDE_CLUSTER_KERNEL_BODY + (_DIM3_HEAD + r"""}
} else {
constexpr int NG = S::NG;
const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
const float sl = qk_scale * ksc;
const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
const uint32_t vt = sbase + S::OFF_VH + h * 8192, v_lo = desc_lo(vt);
float o[32], sacc[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
uint32_t p[16];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
auto tile = [&](const int i, auto masked, auto wide) {
constexpr bool WIDE = decltype(wide)::value;
constexpr int G = WIDE ? 8 : 2;
[&]<int... K>(std::integer_sequence<int, K...>) { ((NG - 1 - i == K ? cp_wait<K>() : void()), ...); }(
std::make_integer_sequence<int, NG>{});
fence_async();
named_sync(1 + h, 128);
if constexpr (WIDE) qk(sacc, q_lo, k_lo + i * 512);
else qk16(sacc, q_lo, k_lo + i * 512);
v_to_f16<WIDE ? 64 : 16>(vt, sbase + S::OFF_V + i * 8192, h, tw);
fence_async();
named_sync(1 + h, 128);
wg_wait<0>();
const int kr = 64 * i;
if constexpr (decltype(masked)::value) {
#pragma unroll
for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
softmax_f16x2<G>(sacc, p, nb, has, l, o, sl, i == 0 || decltype(masked)::value);
wg_fence();
#pragma unroll
for (int kk = 0; kk < G / 2; ++kk) wgmma_f16_rs(o, p + 4 * kk, desc(v_lo + kk * 128));
wg_commit();
wg_wait<0>();
};
const int nfull = n >> 6, rem = n & 63;
for (int i = 0; i < nfull; ++i) {
const int kr = 64 * i;
if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
else tile(i, std::true_type{}, std::true_type{});
}
if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
__syncthreads();
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
const float inv = lk > 0.f ? 1.f / lk : 0.f;
const int R = (2 * w + k) * 16 + h * 8 + g;
const int row = (R % C) * RPR + R / C;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
*reinterpret_cast<uint32_t*>(smem + S::OFF_VH + row * 128 + (8 * g8 + 2 * t) * 2) =
pack_f16x2(o[4 * g8 + 2 * k] * inv, o[4 * g8 + 2 * k + 1] * inv);
if (t == 0) *reinterpret_cast<float2*>(Qs + row * 8) = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
}
fence_async();
__syncthreads();
for (int ow = warp; lane == 0 && ow < C; ow += 8) {
const uint32_t rbar = mapa(bar, ow);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, ow)), "r"(sbase + S::OFF_VH + ow * RPR * 128),
"n"(RPR * 128), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RML + rank * RPR * 8, ow)), "r"(sbase + S::OFF_Q + ow * RPR * 8),
"n"(RPR * 8), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
const int qd = tid & 15;
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const bool valid = slot < RPR;
const int sv = valid ? slot : 0;
const int R = rank + C * sv;
float2 ml[C];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < C; c++) {
ml[c] = Rml[L == 1 ? sv * C + c : c * RPR + sv];
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
float w = exp2f(ml[c].x - M);
ls += w * ml[c].y;
float4 v;
if constexpr (L == 1) {
v = *reinterpret_cast<const float4*>(Ro + (sv * C + c) * 64 + 4 * qd);
} else {
const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * RPR + sv) * 64 + 4 * qd) * 2);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
v = make_float4(a.x, a.y, b2.x, b2.y);
w *= ml[c].y;
}
""" + _DIM3_HEAD_2 + r"""if constexpr (L == 8) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
template <int L, int C>
void g5w_launch_slide(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
constexpr int SMEM = Shape<L, C>::SMEM;
auto kern = g5w_slide_kernel<L, C>;
""" + _DIM3_BLOCK + r"""template <int L, int C>
int g5w_occupancy_slide() {
auto kern = g5w_slide_kernel<L, C>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Shape<L, C>::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(C * 32, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = Shape<L, C>::SMEM;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
int num = 0;
cudaOccupancyMaxActiveClusters(&num, kern, &cfg);
return num;
}
template <int C, int ST>
struct Ring8 {
static constexpr int W = 2048, L = 8, ROWS = 128;
static constexpr int TMAX = (W - 1 + L + 63) / 64;
static constexpr int MAXT = (TMAX + C - 1) / C;
static constexpr int NIT = 2 * MAXT;
static constexpr int SL = (ROWS + C - 1) / C;
static constexpr int RQ = ROWS / C, RRM = ROWS % C;
static constexpr int OFF_Q = ST * 16384;
static constexpr int OFF_VH = OFF_Q + 8192;
static constexpr int OFF_RO = OFF_VH + 16384;
static constexpr int OFF_RML = OFF_RO + C * SL * 128;
static constexpr int OFF_NEW = OFF_RML + C * SL * 16;
static constexpr int OFF_BAR = OFF_NEW + 2048;
static constexpr int SMEM = OFF_BAR + 16;
};
template <int C, int ST>
__global__ void __launch_bounds__(256, 2) g6o_r_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = Ring8<C, ST>;
constexpr int L = 8, W = S::W, ROWS = S::ROWS, SL = S::SL, NIT = S::NIT;
constexpr int JOBS = ROWS + 4 * L;
constexpr int JIT = (JOBS + 31) / 32;
constexpr int GIT = (SL + 15) / 16;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
uint8_t* Nw = smem + S::OFF_NEW;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int rank = blockIdx.x % C;
const int b = blockIdx.x / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
const int prow = tw >> 2, chunk = 4 * h + (tw & 3);
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - 1);
const int T = (ncached + L + 63) >> 6;
const int lo = min(64 * (rank * T / C), ncached);
const int hi = last ? ncached : min(64 * ((rank + 1) * T / C), ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? L : 0);
const int cnt = S::RQ + (rank < S::RRM ? 1 : 0);
const int* pt = page_table + (int64_t)b * pts + c0;
int pg[NIT];
#pragma unroll
for (int it = 0; it < NIT; it++) {
const int row = prow + 32 * it;
pg[it] = row < n_c ? __ldg(pt + row) : 0;
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int njobs = last ? JOBS : ROWS;
uint4 raw[JIT];
int64_t loc[JIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
int tok, col;
if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
uint2 graw[GIT];
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const int R = rank + C * slot;
graw[it] = make_uint2(0, 0);
if (slot < cnt)
graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
}
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cnt * C * 144));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
auto fill_async = [&](const int tile, const int stage, const int p0, const int p1) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int row = prow + 32 * k, gr = 64 * tile + row;
if (gr < n_c) {
const int64_t src = (int64_t)(k ? p1 : p0) * 128 + chunk * 16;
const uint32_t off = sbase + stage * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(off + 8192), "l"(vc + src));
}
}
};
auto fill_sync = [&](const int tile, const int stage) {
#pragma unroll
for (int k = 0; k < 2; k++) {
const int row = prow + 32 * k, gr = 64 * tile + row;
if (gr >= n_c && gr < pend) {
uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (gr < n) {
kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
}
uint8_t* dst = smem + stage * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
*reinterpret_cast<uint4*>(dst) = kv;
*reinterpret_cast<uint4*>(dst + 8192) = vv;
}
}
};
fill_async(0, 0, pg[0], pg[1]);
asm volatile("cp.async.commit_group;\n" ::);
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= ROWS + 2 * L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
int tok;
if (job < ROWS) tok = job >> 4;
else if (!is_v) tok = (job - ROWS) >> 1;
else tok = (job - ROWS - 2 * L) >> 1;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + tok);
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
*reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
} else {
const int hh = (job - ROWS) & 1;
uint8_t* cache = is_v ? vc : kc;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8;
}
}
__syncthreads();
#pragma unroll
for (int s = 0; s < ST; s++) fill_sync(s, s);
fence_async();
__syncthreads();
const float sl = qk_scale * ksc;
const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
const uint32_t vt = sbase + S::OFF_VH + h * 4096;
float o[32], sacc[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
uint32_t p[8];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
auto tile = [&](const int i, auto masked, auto wide) {
constexpr bool WIDE = decltype(wide)::value;
constexpr int G = WIDE ? 8 : 2;
const int s = i % ST;
if (i == 0) cp_wait<0>();
else cp_wait<ST - 1>();
fence_async();
named_sync(1 + h, 128);
if (i == 0) {
#pragma unroll
for (int s1 = 1; s1 < ST; s1++) {
fill_async(s1, s1, pg[2 * s1 < NIT ? 2 * s1 : 0], pg[2 * s1 + 1 < NIT ? 2 * s1 + 1 : 0]);
asm volatile("cp.async.commit_group;\n" ::);
}
}
if constexpr (WIDE) qk(sacc, q_lo, k_lo + s * 1024);
else qk16(sacc, q_lo, k_lo + s * 1024);
v_fill<WIDE>(sbase + s * 16384 + 8192, vt, h, w, lane);
wg_wait<0>();
fence_async();
named_sync(1 + h, 128);
fill_async(i + ST, s, 2 * ST < NIT ? pg[2 * ST < NIT ? 2 * ST : 0] : 0, 2 * ST + 1 < NIT ? pg[2 * ST + 1 < NIT ? 2 * ST + 1 : 0] : 0);
fill_sync(i + ST, s);
asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll
for (int j = 0; j + 2 < NIT; j++) pg[j] = pg[j + 2];
const int kr = 64 * i;
if constexpr (decltype(masked)::value) {
#pragma unroll
for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i == 0 || decltype(masked)::value);
pv_fp8<WIDE>(o, p, vt);
wg_wait<0>();
};
const int nfull = n >> 6, rem = n & 63;
for (int i = 0; i < nfull; ++i) {
const int kr = 64 * i;
if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
else tile(i, std::true_type{}, std::true_type{});
}
if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
__syncthreads();
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
const float il = lk > 0.f ? 1.f / lk : 0.f;
const int R = (2 * w + k) * 16 + h * 8 + g;
const int ow = R % C;
const int row = ow * S::RQ + min(ow, S::RRM) + R / C;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
*reinterpret_cast<uint32_t*>(smem + S::OFF_VH + row * 128 + (8 * g8 + 2 * t) * 2) =
pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
if (t == 0) *reinterpret_cast<float4*>(Qs + row * 16) = make_float4(lk > 0.f ? -nb[k] : -1e30f, lk, 0.f, 0.f);
}
fence_async();
__syncthreads();
for (int ow = warp; lane == 0 && ow < C; ow += 8) {
const uint32_t rbar = mapa(bar, ow);
const int pre = ow * S::RQ + min(ow, S::RRM), oc = S::RQ + (ow < S::RRM ? 1 : 0);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RO + rank * SL * 128, ow)), "r"(sbase + S::OFF_VH + pre * 128),
"r"(oc * 128), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RML + rank * SL * 16, ow)), "r"(sbase + S::OFF_Q + pre * 16),
"r"(oc * 16), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
const int qd = tid & 15;
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const bool valid = slot < cnt;
const int sv = valid ? slot : 0;
const int R = rank + C * sv;
float2 ml[C];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < C; c++) {
ml[c] = *reinterpret_cast<const float2*>(smem + S::OFF_RML + (c * SL + sv) * 16);
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float wl = exp2f(ml[c].x - M) * ml[c].y;
ls += wl;
const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * SL + sv) * 64 + 4 * qd) * 2);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
}
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
if (valid) {
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
}
}
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
template <int C, int ST>
static cudaLaunchConfig_t g6o_rconfig(int batch, cudaLaunchAttribute* attr) {
static bool configured = false;
if (!configured) {
auto kern = g6o_r_kernel<C, ST>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring8<C, ST>::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * C, 1, 1);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = Ring8<C, ST>::SMEM;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
return cfg;
}
template <int C, int ST>
void g6o_rlaunch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = g6o_rconfig<C, ST>(batch, attr);
cfg.stream = stream;
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, g6o_r_kernel<C, ST>, (const __nv_bfloat16*)qkv, seq_lens, page_table,
pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
(__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_ring launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int ST>
int g6o_roccupancy() {
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = g6o_rconfig<C, ST>(32, attr);
int num = 0;
cudaOccupancyMaxActiveClusters(&num, g6o_r_kernel<C, ST>, &cfg);
return num;
}
#define G5_RING_CONFIGS(X) X(6, 2)
#define RING_INST(C, ST) template void g6o_rlaunch<C, ST>(const void*, const int*, const int*, int, const float*, \
void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t); \
template int g6o_roccupancy<C, ST>();
G5_RING_CONFIGS(RING_INST)
__device__ __forceinline__ void bar_init(uint32_t a, uint32_t n) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(a), "r"(parity) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t a) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void bar_cp_arrive(uint32_t a) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const uint8_t* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void vt_zero_hi(uint32_t vt, int lane) {
const uint32_t dst = vt + (((lane >> 2) * 4 + 1) << 7) + (lane & 3) * 32;
asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst), "r"(0u) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};" :: "r"(dst + 16), "r"(0u) : "memory");
}
template <int THREADS, int MINB>
constexpr int g6_regs() { return (65536 / (MINB * THREADS) / 8 * 8) > 248 ? 248 : (65536 / (MINB * THREADS) / 8 * 8); }
template <int C>
struct ShapeH6 {
using B = Shape<8, C>;
static constexpr int W = 2048, ROWS = 64;
static constexpr int PERT = B::PERT, NROW = B::NROW, NG = B::NG;
static constexpr int RPR = (ROWS + C - 1) / C;
static constexpr int RECV = RPR * C;
static constexpr int OFF_V = NROW * 128;
static constexpr int OFF_Q = 2 * NROW * 128;
static constexpr int OFF_RO = OFF_Q + 8192;
static constexpr int OFF_RML = OFF_RO + RECV * 128;
static constexpr int OFF_BAR = OFF_RML + RECV * 8;
static constexpr int OFF_VT = (OFF_BAR + 8 + 24 * NG + 1023) / 1024 * 1024;
static constexpr int OFF_X = OFF_VT + (NG * 4096 > 16384 ? NG * 4096 : 16384);
static constexpr int SMEM = OFF_X + 36 * 128 * 4;
static_assert(RECV * 128 <= 16384, "staged o rows fit the V^T area");
};
template <int C, int PW>
__global__ void __launch_bounds__(256 + 32 * PW, 1) g6h_slide_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
constexpr int L = 8;
using S = ShapeH6<C>;
constexpr int W = S::W, ROWS = S::ROWS, RPR = S::RPR, NG = S::NG;
constexpr int JOBS = ROWS + 2 * L;
constexpr int JIT = (JOBS + 31) / 32;
constexpr int RW = 64 / PW;
static_assert(RPR <= 16, "one merge row per 16 lanes");
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Ks = smem;
uint8_t* Vs = smem + S::OFF_V;
uint8_t* Qs = smem + S::OFF_Q;
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const uint32_t full = bar + 8, landed = full + 8 * NG;
const int rank = blockIdx.x % C;
const int h = (blockIdx.x / C) & 1;
const int b = blockIdx.x / (2 * C);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const int par = tid >> 7, tw = tid & 127, w = tw >> 5;
const bool producer = warp >= 8;
const int pw = warp - 8;
const bool last = rank == C - 1;
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - 1);
const int lo = min(rank * S::PERT, ncached);
const int hi = last ? ncached : min((rank + 1) * S::PERT, ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? L : 0);
const int ntile = (n + 63) >> 6;
const int* pt = page_table + (int64_t)b * pts + c0;
if (producer) {
if (lane == 0) {
#pragma unroll
for (int i = 0; i < NG; i++) bar_init(landed + 16 * i + 8 * pw, 32);
if (pw == 0) {
#pragma unroll
for (int i = 0; i < NG; i++) bar_init(full + 8 * i, PW);
}
}
__syncwarp();
int pg[NG][2 / PW];
#pragma unroll
for (int i = 0; i < NG; i++)
#pragma unroll
for (int k = 0; k < 2 / PW; k++) {
const int gr = 64 * i + RW * pw + lane + 32 * k;
pg[i][k] = gr < n_c ? __ldg(pt + gr) : 0;
}
const int chunk = 4 * h + (lane & 3);
#pragma unroll
for (int i = 0; i < NG; i++) {
if (i < ntile) {
#pragma unroll
for (int j = 0; j < RW / 8; j++) {
const int r = (lane >> 2) + 8 * j, row = 64 * i + RW * pw + r;
const int page = __shfl_sync(0xffffffffu, pg[i][j >> 2], r & 31);
if (row < n_c) {
const int64_t src = (int64_t)page * 128 + chunk * 16;
const uint32_t off = sbase + row * 128 + ((chunk ^ (row & 7)) << 4);
cp16(off, kc + src);
cp16(off + S::OFF_V, vc + src);
}
}
bar_cp_arrive(landed + 16 * i + 8 * pw);
}
}
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int njobs = producer ? 0 : last ? JOBS : ROWS;
uint4 raw[JIT];
int64_t loc[JIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
int tok, col;
if (job < ROWS) { tok = job >> 3; col = (8 * h + (job & 7)) * 64; }
else if (job < ROWS + L) { tok = job - ROWS; col = 1024 + h * 64; }
else { tok = job - ROWS - L; col = 1152 + h * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
const int gslot = tid >> 4;
const int gR = rank + C * gslot;
const bool gvalid = gslot < RPR && gR < ROWS;
uint2 graw = make_uint2(0, 0);
if (gvalid)
graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + (gR >> 3)) * 2304 + 1280 +
(8 * h + (gR & 7)) * 64) + (tid & 15));
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RECV * 136));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
if (!producer) {
const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
for (int i = tid; i < (pend - n) * 8; i += 256) {
const int row = n + (i >> 3);
*reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
}
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= ROWS + L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
const int tok = job < ROWS ? job >> 3 : is_v ? job - ROWS - L : job - ROWS;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + tok);
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
*reinterpret_cast<uint2*>(Qs + swz(job, h * 64 + part * 8)) = q8;
} else {
uint8_t* cache = is_v ? vc : kc;
uint8_t* rows = is_v ? Vs : Ks;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + h * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(rows + swz(n_c + tok, h * 64 + part * 8)) = q8;
}
}
fence_async();
}
__syncthreads();
const float sl = qk_scale * ksc;
float o[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
if (producer) {
for (int i = 0; i < ntile; i++) {
bar_wait(landed + 16 * i + 8 * pw, 0);
const uint32_t vs = sbase + S::OFF_V + i * 8192, vt = sbase + S::OFF_VT + i * 4096;
if (n - 64 * i > 16) {
#pragma unroll
for (int kk = 0; kk < 4 / PW; kk++) v_transpose(vs, vt, h, (4 / PW) * pw + kk, lane);
} else {
if (pw == 0) v_transpose(vs, vt, h, 0, lane);
if (pw == PW - 1) vt_zero_hi(vt, lane);
}
fence_async();
__syncwarp();
if (lane == 0) bar_arrive(full + 8 * i);
}
} else {
const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
const uint32_t vt0 = sbase + S::OFF_VT;
float sacc[32];
uint32_t p[8];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
auto tile = [&](const int i, auto masked, auto wide) {
constexpr bool WIDE = decltype(wide)::value;
constexpr int G = WIDE ? 8 : 2;
bar_wait(full + 8 * i, 0);
if constexpr (WIDE) qk(sacc, q_lo, k_lo + i * 512);
else qk16(sacc, q_lo, k_lo + i * 512);
wg_wait<0>();
const int kr = 64 * i;
if constexpr (decltype(masked)::value) {
#pragma unroll
for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i < 2 || decltype(masked)::value);
pv_fp8<WIDE>(o, p, vt0 + i * 4096);
wg_wait<0>();
};
const int nfull = n >> 6, rem = n & 63;
for (int i = par; i < nfull; i += 2) {
const int kr = 64 * i;
if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
else tile(i, std::true_type{}, std::true_type{});
}
if ((nfull & 1) == par) {
if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});
}
float* X = reinterpret_cast<float*>(smem + S::OFF_X) + tw;
if (par) {
#pragma unroll
for (int i = 0; i < 32; ++i) X[i * 128] = o[i];
#pragma unroll
for (int k = 0; k < 2; ++k) {
X[(32 + k) * 128] = l[k];
X[(34 + k) * 128] = has[k] != 0.f ? -nb[k] : -INFINITY;
}
asm volatile("bar.arrive 3, 256;" ::: "memory");
} else {
named_sync(3, 256);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float me = has[k] != 0.f ? -nb[k] : -INFINITY, mo = X[(34 + k) * 128];
float M = fmaxf(me, mo);
M = M == -INFINITY ? 0.f : M;
const float ae = exp2f(me - M), ao = exp2f(mo - M);
l[k] = l[k] * ae + X[(32 + k) * 128] * ao;
nb[k] = -M;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8) {
o[4 * g8 + 2 * k] = o[4 * g8 + 2 * k] * ae + X[(4 * g8 + 2 * k) * 128] * ao;
o[4 * g8 + 2 * k + 1] = o[4 * g8 + 2 * k + 1] * ae + X[(4 * g8 + 2 * k + 1) * 128] * ao;
}
}
}
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
__syncthreads();
if (par == 0) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
const float iv = lk > 0.f ? 1.f / lk : 0.f;
const int R = (2 * w + k) * 8 + g;
const int row = (R % C) * RPR + R / C;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
*reinterpret_cast<uint32_t*>(smem + S::OFF_VT + row * 128 + (8 * g8 + 2 * t) * 2) =
pack_f16x2(o[4 * g8 + 2 * k] * iv, o[4 * g8 + 2 * k + 1] * iv);
if (t == 0) *reinterpret_cast<float2*>(Qs + row * 8) = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
}
}
fence_async();
__syncthreads();
if (producer) return;
for (int ow = warp; lane == 0 && ow < C; ow += 8) {
const uint32_t rbar = mapa(bar, ow);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RO + rank * RPR * 128, ow)), "r"(sbase + S::OFF_VT + ow * RPR * 128),
"n"(RPR * 128), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RML + rank * RPR * 8, ow)), "r"(sbase + S::OFF_Q + ow * RPR * 8),
"n"(RPR * 8), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
{
const int qd = tid & 15;
const int sv = gvalid ? gslot : 0;
float2 ml[C];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < C; c++) {
ml[c] = Rml[c * RPR + sv];
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float wc = exp2f(ml[c].x - M) * ml[c].y;
ls += wc;
const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * RPR + sv) * 64 + 4 * qd) * 2);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
acc.x += wc * a.x; acc.y += wc * a.y; acc.z += wc * b2.x; acc.w += wc * b2.y;
}
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
if (gvalid) {
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)(b * L + (gR >> 3)) * 1024 + (8 * h + (gR & 7)) * 64 + qd * 4) = pk;
}
}
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
template <int C, int PW>
void g6h_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
auto kern = g6h_slide_kernel<C, PW>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, ShapeH6<C>::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * 2 * C, 1, 1);
cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
cfg.dynamicSmemBytes = ShapeH6<C>::SMEM;
cfg.stream = stream;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)qkv, seq_lens, page_table, pts, inv_freq,
(uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_headsplit launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int ST>
struct Ring6 {
static constexpr int W = 2048, L = 8, ROWS = 128;
static constexpr int TMAX = (W - 1 + L + 63) / 64;
static constexpr int SL = (ROWS + C - 1) / C;
static constexpr int RQ = ROWS / C, RRM = ROWS % C;
static constexpr int OFF_Q = ST * 16384;
static constexpr int OFF_VT = OFF_Q + 8192;
static constexpr int OFF_RO = OFF_VT + 16384;
static constexpr int OFF_RML = OFF_RO + C * SL * 128;
static constexpr int OFF_NEW = OFF_RML + C * SL * 16;
static constexpr int OFF_BAR = OFF_NEW + 2048;
static constexpr int SMEM = OFF_BAR + 8 + 16 * (3 * ST + 2);
};
template <int C, int ST, int PW>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((g6_regs<256 + 32 * PW, (PW > 2 ? 1 : 2)>())) g6r_slide8_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = Ring6<C, ST>;
constexpr int L = 8, W = S::W, ROWS = S::ROWS, SL = S::SL;
constexpr int JOBS = ROWS + 4 * L;
constexpr int JIT = (JOBS + 31) / 32;
constexpr int GIT = (SL + 15) / 16;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
uint8_t* Nw = smem + S::OFF_NEW;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const uint32_t full = bar + 8, kfree = full + 16 * ST, landed = kfree + 16 * ST, vfree = landed + 16 * ST;
const int rank = blockIdx.x % C;
const int b = blockIdx.x / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const bool producer = warp >= 8;
const int pw = warp - 8;
const int seq = __ldg(seq_lens + b);
const int ncached = min(seq, W - 1);
const int T = (ncached + L + 63) >> 6;
const int lo = min(64 * (rank * T / C), ncached);
const int hi = last ? ncached : min(64 * ((rank + 1) * T / C), ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? L : 0);
const int ntile = (n + 63) >> 6;
const int cnt = S::RQ + (rank < S::RRM ? 1 : 0);
const int* pt = page_table + (int64_t)b * pts + c0;
constexpr int PA = 4, NIT = 2 * PA;
constexpr int NS = PW > 2 ? PW / 2 : 1, HH = PW > 2 ? 1 : 2 / PW, JN = 8 / NS, KN = 4 / NS;
const int sub = PW > 2 ? pw >> 1 : 0;
auto head = [&](const int hh) { return PW > 2 ? (pw & 1) : pw + PW * hh; };
int pg[NIT];
auto page = [&](const int i, const int m) {
const int gr = 64 * i + lane + 32 * m;
return gr < n_c ? __ldg(pt + gr) : 0;
};
auto issue = [&](const int i) {
const int s = i % ST;
#pragma unroll
for (int hh = 0; hh < HH; hh++) {
const int h = head(hh);
if (i >= ST) bar_wait(kfree + 16 * s + 8 * h, (i / ST - 1) & 1);
const int chunk = 4 * h + (lane & 3);
#pragma unroll
for (int jx = 0; jx < JN; jx++) {
const int j = JN * sub + jx;
const int row = (lane >> 2) + 8 * j;
const int page = __shfl_sync(0xffffffffu, pg[j >> 2], row & 31);
if (64 * i + row < n_c) {
const int64_t src = (int64_t)page * 128 + chunk * 16;
const uint32_t off = sbase + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
cp16(off, kc + src);
cp16(off + 8192, vc + src);
}
}
bar_cp_arrive(landed + 16 * s + 8 * h);
}
#pragma unroll
for (int k = 0; k + 2 < NIT; k++) pg[k] = pg[k + 2];
pg[NIT - 2] = page(i + PA, 0);
pg[NIT - 1] = page(i + PA, 1);
};
const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
auto process = [&](const int j) {
const int s = j % ST, v = j & 1;
const uint32_t vs = sbase + s * 16384 + 8192;
#pragma unroll
for (int hh = 0; hh < HH; hh++) {
const int h = head(hh);
bar_wait(landed + 16 * s + 8 * h, (j / ST) & 1);
if (j >= 2) bar_wait(vfree + 16 * v + 8 * h, ((j >> 1) - 1) & 1);
if (64 * j + 64 > n_c) {
const int chunk = 4 * h + (lane & 3);
#pragma unroll
for (int jx = 0; jx < JN; jx++) {
const int row = (lane >> 2) + 8 * (JN * sub + jx), gr = 64 * j + row;
if (gr >= n_c && gr < pend) {
uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (gr < n) {
kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
}
uint8_t* dst = smem + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
*reinterpret_cast<uint4*>(dst) = kv;
*reinterpret_cast<uint4*>(dst + 8192) = vv;
}
}
__syncwarp();
}
const uint32_t vt = sbase + S::OFF_VT + v * 8192 + h * 4096;
if (n - 64 * j > 16) {
#pragma unroll
for (int kk = 0; kk < KN; kk++) v_transpose(vs, vt, h, KN * sub + kk, lane);
} else if (sub == 0) {
v_transpose(vs, vt, h, 0, lane);
vt_zero_hi(vt, lane);
}
fence_async();
__syncwarp();
if (lane == 0) bar_arrive(full + 16 * s + 8 * h);
}
};
if (producer) {
if (lane == 0) {
#pragma unroll
for (int hh = 0; hh < HH; hh++)
#pragma unroll
for (int s = 0; s < ST; s++)
if (sub == 0) bar_init(landed + 16 * s + 8 * head(hh), 32 * NS);
if (pw == 0) {
#pragma unroll
for (int s = 0; s < ST; s++)
#pragma unroll
for (int h = 0; h < 2; h++) {
bar_init(full + 16 * s + 8 * h, NS);
bar_init(kfree + 16 * s + 8 * h, 4);
}
#pragma unroll
for (int x = 0; x < 4; x++) bar_init(vfree + 8 * x, 4);
}
}
__syncwarp();
if constexpr (NS > 1) asm volatile("bar.sync 1, %0;\n" ::"n"(32 * PW) : "memory");
#pragma unroll
for (int k = 0; k < NIT; k++) pg[k] = page(k >> 1, k & 1);
if (ntile > 0) issue(0);
}
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
const float4 inv = __ldg(reinterpret_cast<const float4*>(inv_freq) + part);
const int njobs = producer ? 0 : last ? JOBS : ROWS;
uint4 raw[JIT];
int64_t loc[JIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
int tok, col;
if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
uint2 graw[GIT];
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const int R = rank + C * slot;
graw[it] = make_uint2(0, 0);
if (!producer && slot < cnt)
graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
}
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cnt * C * 144));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
if (!producer) {
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + 32 * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= ROWS + 2 * L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
int tok;
if (job < ROWS) tok = job >> 4;
else if (!is_v) tok = (job - ROWS) >> 1;
else tok = (job - ROWS - 2 * L) >> 1;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float pos = (float)(seq + tok);
const float iv[4] = {inv.x, inv.y, inv.z, inv.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float ang = pos * iv[i];
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
const float s = __sinf(red), c = __cosf(red);
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * c - o * s;
x[2 * i + 1] = e * s + o * c;
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
*reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
} else {
const int hh = (job - ROWS) & 1;
uint8_t* cache = is_v ? vc : kc;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8;
}
}
fence_async();
}
__syncthreads();
float o[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
if (producer) {
for (int k = 0; k < ntile; ++k) {
process(k);
#pragma unroll 1
for (int x = k == 0 ? 1 : k + 2; x <= k + 2 && x < ntile; ++x) issue(x);
}
} else {
const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
const float sl = qk_scale * ksc;
const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
const uint32_t vt = sbase + S::OFF_VT + h * 4096;
float sacc[32];
uint32_t p[8];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
auto tile = [&](const int i, auto masked, auto wide) {
constexpr bool WIDE = decltype(wide)::value;
constexpr int G = WIDE ? 8 : 2;
const int s = i % ST;
bar_wait(full + 16 * s + 8 * h, (i / ST) & 1);
if constexpr (WIDE) qk(sacc, q_lo, k_lo + s * 1024);
else qk16(sacc, q_lo, k_lo + s * 1024);
wg_wait<0>();
if (lane == 0) bar_arrive(kfree + 16 * s + 8 * h);
const int kr = 64 * i;
if constexpr (decltype(masked)::value) {
#pragma unroll
for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i == 0 || decltype(masked)::value);
pv_fp8<WIDE>(o, p, vt + (i & 1) * 8192);
wg_wait<0>();
if (lane == 0) bar_arrive(vfree + 16 * (i & 1) + 8 * h);
};
const int nfull = n >> 6, rem = n & 63;
for (int i = 0; i < nfull; ++i) {
const int kr = 64 * i;
if (c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq) tile(i, std::false_type{}, std::true_type{});
else tile(i, std::true_type{}, std::true_type{});
}
if (rem > 16) tile(nfull, std::true_type{}, std::true_type{});
else if (rem > 0) tile(nfull, std::true_type{}, std::false_type{});
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
__syncthreads();
if (!producer) {
const int h = tid >> 7, w = (tid & 127) >> 5;
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
const float il = lk > 0.f ? 1.f / lk : 0.f;
const int R = (2 * w + k) * 16 + h * 8 + g;
const int ow = R % C;
const int row = ow * S::RQ + min(ow, S::RRM) + R / C;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
*reinterpret_cast<uint32_t*>(smem + S::OFF_VT + row * 128 + (8 * g8 + 2 * t) * 2) =
pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
if (t == 0) *reinterpret_cast<float4*>(Qs + row * 16) = make_float4(lk > 0.f ? -nb[k] : -1e30f, lk, 0.f, 0.f);
}
}
fence_async();
__syncthreads();
if (producer) return;
for (int ow = warp; lane == 0 && ow < C; ow += 8) {
const uint32_t rbar = mapa(bar, ow);
const int pre = ow * S::RQ + min(ow, S::RRM), oc = S::RQ + (ow < S::RRM ? 1 : 0);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RO + rank * SL * 128, ow)), "r"(sbase + S::OFF_VT + pre * 128),
"r"(oc * 128), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(mapa(sbase + S::OFF_RML + rank * SL * 16, ow)), "r"(sbase + S::OFF_Q + pre * 16),
"r"(oc * 16), "r"(rbar) : "memory");
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
const int qd = tid & 15;
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const bool valid = slot < cnt;
const int sv = valid ? slot : 0;
const int R = rank + C * sv;
float2 ml[C];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < C; c++) {
ml[c] = *reinterpret_cast<const float2*>(smem + S::OFF_RML + (c * SL + sv) * 16);
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float wl = exp2f(ml[c].x - M) * ml[c].y;
ls += wl;
const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * SL + sv) * 64 + 4 * qd) * 2);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
}
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
if (valid) {
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
}
}
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
template <int C, int ST, int PW>
static cudaLaunchConfig_t g6r_config(int batch, cudaLaunchAttribute* attr) {
static bool configured = false;
if (!configured) {
auto kern = g6r_slide8_kernel<C, ST, PW>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Ring6<C, ST>::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * C, 1, 1);
cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
cfg.dynamicSmemBytes = Ring6<C, ST>::SMEM;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
return cfg;
}
template <int C, int ST, int PW>
void g6r_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = g6r_config<C, ST, PW>(batch, attr);
cfg.stream = stream;
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, g6r_slide8_kernel<C, ST, PW>, (const __nv_bfloat16*)qkv, seq_lens,
page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
(__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_ring launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int ST, int PW>
int g6r_occupancy() {
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = g6r_config<C, ST, PW>(32, attr);
int num = 0;
cudaOccupancyMaxActiveClusters(&num, g6r_slide8_kernel<C, ST, PW>, &cfg);
return num;
}
__device__ __forceinline__ void st_async2(uint32_t raddr, uint32_t a, uint32_t b, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
::"r"(raddr), "r"(a), "r"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ bool g1q_elect() {
uint32_t e;
asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(e));
return e != 0;
}
template <bool WIDE>
__device__ __forceinline__ void g1q_pv_lo(float* o, const uint32_t* p, uint32_t vl) {
wg_fence();
wgmma_e4m3_rs(o, p, (uint64_t(32u) << 32) | vl);
if constexpr (WIDE) wgmma_e4m3_rs(o, p + 4, (uint64_t(32u) << 32) | (vl + 16));
wg_commit();
}
__device__ __forceinline__ const uint8_t* g1q_row_ptr(const uint8_t* base, uint32_t row) {
uint64_t p;
asm("mad.wide.u32 %0, %1, 128, %2;" : "=l"(p) : "r"(row), "l"(base));
return reinterpret_cast<const uint8_t*>(p);
}
__device__ __forceinline__ void g1q_tail_wgmma_n32(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
"%16, %17, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
"+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
"+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
: "l"(da), "l"(db), "r"(acc));
}
#define G1QX_QSF 5.4730064863875f
template <int C, int ST>
struct G1qx {
static constexpr int OFF_QL = (Ring6<C, ST>::SMEM + 16 + 1023) / 1024 * 1024;
static constexpr int SMEM = OFF_QL + Ring6<C, ST>::ROWS * 64;
};
__device__ __forceinline__ float g1qx_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void g1qx_split4(const float* x, uint32_t& hi, uint32_t& lo) {
const float a0 = g1qx_bf16(x[0] * G1QX_QSF), a1 = g1qx_bf16(x[1] * G1QX_QSF);
const float a2 = g1qx_bf16(x[2] * G1QX_QSF), a3 = g1qx_bf16(x[3] * G1QX_QSF);
hi = f2_to_e4m3x2(a0, a1) | (f2_to_e4m3x2(a2, a3) << 16);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = f2_to_e4m3x2((a0 - h01.x) * 16.f, (a1 - h01.y) * 16.f) | (f2_to_e4m3x2((a2 - h23.x) * 16.f, (a3 - h23.y) * 16.f) << 16);
}
template <int WIDTH>
__device__ __forceinline__ void g1qx_qk(float* s, uint32_t q, uint32_t k, int acc) {
wg_fence();
if constexpr (WIDTH == 64) {
wgmma_e4m3(s, desc(q), desc(k), acc);
wgmma_e4m3(s, desc(q + 2), desc(k + 2), 1);
} else if constexpr (WIDTH == 32) {
g1q_tail_wgmma_n32(s, desc(q), desc(k), acc);
g1q_tail_wgmma_n32(s, desc(q + 2), desc(k + 2), 1);
} else {
wgmma_e4m3_n16(s, desc(q), desc(k), acc);
wgmma_e4m3_n16(s, desc(q + 2), desc(k + 2), 1);
}
wg_commit();
}
template <int C, int ST, int PW, bool PAIRED_TAIL = false>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((g6_regs<256 + 32 * PW, (PW > 2 ? 1 : 2)>())) g1q_slide8_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale) {
using S = Ring6<C, ST>;
constexpr int L = 8, W = S::W, ROWS = S::ROWS, SL = S::SL;
constexpr int QIT = 1;
constexpr int GIT = (SL + 15) / 16;
auto split_boundary = [](const int j, const int tiles) {
int boundary = 64 * (j * tiles / C);
if constexpr (PAIRED_TAIL) {
if ((j & 1) && j < C - 1)
boundary = 32 * (((j - 1) * tiles / C) + ((j + 1) * tiles / C));
}
return boundary;
};
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
uint8_t* Nw = smem + S::OFF_NEW;
float2* rope = reinterpret_cast<float2*>(smem + S::OFF_RO);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const uint32_t full = bar + 8, kfree = full + 16 * ST, landed = kfree + 16 * ST, vfree = landed + 16 * ST;
const uint32_t q_ready = vfree + 32, nw_ready = q_ready + 8;
const int rank = blockIdx.x % C;
const int b = blockIdx.x / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1;
const bool producer = warp >= 8;
const int pw = warp - 8;
const int seq = __ldg(seq_lens + b);
const int cnt = S::RQ + (rank < S::RRM ? 1 : 0);
constexpr int QB = ROWS / (C - 1), QBR = ROWS % (C - 1);
static_assert(QB + (QBR > 0) <= 32 && 4 * L <= 32, "one build pass");
const int nq = last ? 0 : QB + (rank < QBR ? 1 : 0);
constexpr int NS = PW > 2 ? PW / 2 : 1, HH = PW > 2 ? 1 : 2 / PW, JN = 8 / NS, KN = 4 / NS;
if (tid == 0) {
bar_init(bar, 1);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(cnt * C * 144));
bar_init(q_ready, 1);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(q_ready), "r"(2 * ROWS * 64));
bar_init(nw_ready, 256);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if (producer && lane == 0) {
const int sub = PW > 2 ? pw >> 1 : 0;
#pragma unroll
for (int hh = 0; hh < HH; hh++)
#pragma unroll
for (int s = 0; s < ST; s++)
if (sub == 0) bar_init(landed + 16 * s + 8 * (PW > 2 ? (pw & 1) : pw + PW * hh), 32 * NS);
if (pw == 0) {
#pragma unroll
for (int s = 0; s < ST; s++)
#pragma unroll
for (int h = 0; h < 2; h++) {
bar_init(full + 16 * s + 8 * h, NS);
bar_init(kfree + 16 * s + 8 * h, 4);
}
#pragma unroll
for (int x = 0; x < 4; x++) bar_init(vfree + 8 * x, 4);
}
}
__syncwarp();
if (producer) {
if constexpr (NS > 1) asm volatile("bar.sync 1, %0;\n" ::"n"(32 * PW) : "memory");
asm volatile("bar.arrive 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");
} else {
asm volatile("bar.arrive 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
}
asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
const int ncached = min(seq, W - 1);
const int T = (ncached + L + 63) >> 6;
const int lo = min(split_boundary(rank, T), ncached);
const int hi = last ? ncached : min(split_boundary(rank + 1, T), ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? L : 0);
const int ntile = (n + 63) >> 6;
const int* pt = page_table + (int64_t)b * pts + c0;
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
float o[32], nb[2] = {0.f, 0.f}, has[2] = {0.f, 0.f}, l[2] = {0.f, 0.f};
uint2 graw[GIT];
if (producer) {
constexpr int PA = 4, NIT = 2 * PA;
const int sub = PW > 2 ? pw >> 1 : 0;
auto head = [&](const int hh) { return PW > 2 ? (pw & 1) : pw + PW * hh; };
uint32_t issue_stage = 0, issue_phase = 0, process_stage = 0, process_phase = 0;
const int ph = __shfl_sync(0xffffffffu, head(0), 0);
const uint32_t pf = __shfl_sync(0xffffffffu, full + 8 * ph, 0);
const uint32_t pk = __shfl_sync(0xffffffffu, kfree + 8 * ph, 0);
const uint32_t pl = __shfl_sync(0xffffffffu, landed + 8 * ph, 0);
const uint32_t pv = __shfl_sync(0xffffffffu, vfree + 8 * ph, 0);
const uint32_t pvt = __shfl_sync(0xffffffffu, sbase + S::OFF_VT + 4096 * ph, 0);
const int chunk0 = 4 * ph + (lane & 3);
const int row0 = (lane >> 2) + 8 * JN * sub;
const uint32_t gather0 = sbase + row0 * 128 + ((chunk0 ^ (row0 & 7)) << 4);
const uint8_t* kbase = kc + chunk0 * 16;
const uint8_t* vbase = vc + chunk0 * 16;
int pg[NIT];
auto page = [&](const int i, const int m) {
const int gr = 64 * i + lane + 32 * m;
return gr < n_c ? __ldg(pt + gr) : 0;
};
auto issue = [&](const int i) {
const uint32_t s = issue_stage;
#pragma unroll
for (int hh = 0; hh < HH; hh++) {
const int h = head(hh);
if (i >= ST) bar_wait(pk + 16 * s, issue_phase ^ 1);
const int chunk = 4 * h + (lane & 3);
#pragma unroll
for (int jx = 0; jx < JN; jx++) {
const int j = JN * sub + jx;
const int row = (lane >> 2) + 8 * j;
const int page = __shfl_sync(0xffffffffu, pg[j >> 2], row & 31);
if (64 * i + row < n_c) {
const uint32_t off = gather0 + s * 16384 + jx * 1024;
cp16(off, g1q_row_ptr(kbase, page));
cp16(off + 8192, g1q_row_ptr(vbase, page));
}
}
bar_cp_arrive(pl + 16 * s);
}
#pragma unroll
for (int k = 0; k + 2 < NIT; k++) pg[k] = pg[k + 2];
pg[NIT - 2] = page(i + PA, 0);
pg[NIT - 1] = page(i + PA, 1);
if (++issue_stage == ST) { issue_stage = 0; issue_phase ^= 1; }
};
const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 :
PAIRED_TAIL && (n & 63) <= 32 ? (n & ~63) + 32 : (n + 63) & ~63;
auto process = [&](const int j) {
const uint32_t s = process_stage, v = j & 1;
const uint32_t vs = sbase + s * 16384 + 8192;
#pragma unroll
for (int hh = 0; hh < HH; hh++) {
const int h = head(hh);
bar_wait(pl + 16 * s, process_phase);
if (j >= 2) bar_wait(pv + 16 * v, ((j >> 1) - 1) & 1);
if (64 * j + 64 > n_c) {
if (last) bar_wait(nw_ready, 0);
const int chunk = 4 * h + (lane & 3);
#pragma unroll
for (int jx = 0; jx < JN; jx++) {
const int row = (lane >> 2) + 8 * (JN * sub + jx), gr = 64 * j + row;
if (gr >= n_c && gr < pend) {
uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (gr < n) {
kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
}
uint8_t* dst = smem + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
*reinterpret_cast<uint4*>(dst) = kv;
*reinterpret_cast<uint4*>(dst + 8192) = vv;
}
}
__syncwarp();
}
const uint32_t vt = pvt + v * 8192;
if (n - 64 * j > (PAIRED_TAIL ? 32 : 16)) {
#pragma unroll
for (int kk = 0; kk < KN; kk++) v_transpose(vs, vt, h, KN * sub + kk, lane);
} else if (sub == 0) {
v_transpose(vs, vt, h, 0, lane);
if (PAIRED_TAIL && n - 64 * j > 16) v_transpose(vs, vt, h, 1, lane);
else vt_zero_hi(vt, lane);
}
fence_async();
__syncwarp();
if (lane == 0) bar_arrive(pf + 16 * s);
}
if (++process_stage == ST) { process_stage = 0; process_phase ^= 1; }
};
#pragma unroll
for (int k = 0; k < NIT; k++) pg[k] = page(k >> 1, k & 1);
if (ntile > 0) issue(0);
asm volatile("bar.sync 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
for (int k = 0; k < ntile; ++k) {
process(k);
#pragma unroll 1
for (int x = k == 0 ? 1 : k + 2; x <= k + 2 && x < ntile; ++x) issue(x);
}
} else {
const int njobs = last ? 4 * L : nq;
uint4 raw[QIT];
int64_t loc[QIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < QIT; it++) {
const int j = (tid >> 3) + 32 * it;
int tok, col;
if (j < nq) { const int R = rank + (C - 1) * j; tok = R >> 4; col = (R & 15) * 64; }
else if (j < nq + 2 * L) { tok = (j - nq) >> 1; col = 1024 + ((j - nq) & 1) * 64; }
else { tok = (j - nq - 2 * L) >> 1; col = 1152 + ((j - nq - 2 * L) & 1) * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (j < njobs) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
if (j >= nq) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const int R = rank + C * slot;
graw[it] = make_uint2(0, 0);
if (slot < cnt)
graw[it] = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)(b * L + R / 16) * 2304 + 1280 + (R % 16) * 64) + (tid & 15));
}
{
const float ang = (float)(seq + (tid >> 5)) * __ldg(inv_freq + (tid & 31));
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
rope[tid] = make_float2(__cosf(red), __sinf(red));
}
asm volatile("bar.sync 4, 256;\n" ::: "memory");
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
uint2 q8[QIT], ql8[QIT];
#pragma unroll
for (int it = 0; it < QIT; it++) {
const int j = (tid >> 3) + 32 * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = j >= nq + 2 * L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
int tok;
if (j < nq) tok = (rank + (C - 1) * j) >> 4;
else if (!is_v) tok = (j - nq) >> 1;
else tok = (j - nq - 2 * L) >> 1;
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float4 cs0 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part];
const float4 cs1 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part + 1];
const float cv[4] = {cs0.x, cs0.z, cs1.x, cs1.z}, sv[4] = {cs0.y, cs0.w, cs1.y, cs1.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * cv[i] - o * sv[i];
x[2 * i + 1] = e * sv[i] + o * cv[i];
}
mul = j < nq ? 1.0f : kinv;
}
q8[it].x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8[it].y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (j < nq) {
g1qx_split4(x, q8[it].x, ql8[it].x);
g1qx_split4(x + 4, q8[it].y, ql8[it].y);
}
}
asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#pragma unroll
for (int it = 0; it < QIT; it++) {
const int j = (tid >> 3) + 32 * it;
if (j >= njobs) continue;
if (j < nq) {
const int R = rank + (C - 1) * j;
const uint32_t dst = sbase + S::OFF_Q + swz((R >> 4) * 8 + (R & 7), ((R >> 3) & 1) * 64 + part * 8);
#pragma unroll
for (int r = 0; r < C; r++) {
st_async2(mapa(dst, r), q8[it].x, q8[it].y, mapa(q_ready, r));
st_async2(mapa(dst + (G1qx<C, ST>::OFF_QL - S::OFF_Q), r), ql8[it].x, ql8[it].y, mapa(q_ready, r));
}
} else {
const bool is_v = j >= nq + 2 * L;
const int kj = is_v ? j - nq - 2 * L : j - nq, tok = kj >> 1, hh = kj & 1;
uint8_t* cache = is_v ? vc : kc;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8[it];
*reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8[it];
}
}
if (last) bar_arrive(nw_ready);
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
asm volatile(
"{\n.reg .pred p;\nWAITQ_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAITQ_%=;\n}\n" ::"r"(q_ready) : "memory");
fence_async();
asm volatile("bar.sync 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");
const int w = (tid & 127) >> 5;
const int h = __shfl_sync(0xffffffffu, tid >> 7, 0);
const float sl = qk_scale * ksc * (1.0f / G1QX_QSF);
const uint32_t uq = __shfl_sync(0xffffffffu, desc_lo(sbase + S::OFF_Q + h * 64), 0);
const uint32_t uql = __shfl_sync(0xffffffffu, desc_lo(sbase + G1qx<C, ST>::OFF_QL + h * 64), 0);
const uint32_t uk = __shfl_sync(0xffffffffu, desc_lo(sbase + h * 64), 0);
const uint32_t uv = __shfl_sync(0xffffffffu, (((sbase + S::OFF_VT + h * 4096) & 0x3ffffu) >> 4) | (8u << 16), 0);
const uint32_t ub = __shfl_sync(0xffffffffu, full + 8 * h, 0);
const uint32_t uf = __shfl_sync(0xffffffffu, kfree + 8 * h, 0);
const uint32_t vf = __shfl_sync(0xffffffffu, vfree + 8 * h, 0);
const int un = __shfl_sync(0xffffffffu, n, 0);
const int uc0 = __shfl_sync(0xffffffffu, c0, 0), us = __shfl_sync(0xffffffffu, seq, 0);
const int lo0 = seq + 2 * w - W + 1 - c0, lo1 = lo0 + 1;
const int hi0 = min(n - 1, seq + 2 * w - c0), hi1 = min(n - 1, seq + 2 * w + 1 - c0);
float sacc[32];
uint32_t p[8];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
uint32_t stage = 0, phase = 0;
auto tile = [&](const int i, bool masked, auto width) {
constexpr int WIDTH = decltype(width)::value;
constexpr bool WIDE = WIDTH == 64;
constexpr int G = WIDTH / 8;
const uint32_t sb = 16 * stage;
bar_wait(ub + sb, phase);
g1qx_qk<WIDTH>(sacc, uql, uk + stage * 1024, 0);
wg_wait<0>();
#pragma unroll
for (int x = 0; x < WIDTH / 2; ++x) sacc[x] *= 0.0625f;
g1qx_qk<WIDTH>(sacc, uq, uk + stage * 1024, 1);
wg_wait<0>();
if (g1q_elect()) bar_arrive(uf + sb);
if (masked) {
const int key = 64 * i + 2 * t;
#pragma unroll
for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = key + 8 * g8 + e;
if (idx < lo0 || idx > hi0) sacc[4 * g8 + e] = -INFINITY;
if (idx < lo1 || idx > hi1) sacc[4 * g8 + 2 + e] = -INFINITY;
}
}
softmax_fp8<G>(sacc, p, nb, has, l, o, sl, i == 0 || masked);
g1q_pv_lo<WIDE>(o, p, uv + (i & 1) * 512);
wg_wait<0>();
if (g1q_elect()) bar_arrive(vf + 16 * (i & 1));
if (++stage == ST) { stage = 0; phase ^= 1; }
};
const int nfull = un >> 6, rem = un & 63;
for (int i = 0; i < nfull; ++i) {
const int kr = 64 * i;
const bool masked = uc0 + kr <= us + (L - 1) - W || uc0 + kr + 63 > us;
tile(i, masked, std::integral_constant<int, 64>{});
}
if constexpr (PAIRED_TAIL) {
if (rem > 32) tile(nfull, true, std::integral_constant<int, 64>{});
else if (rem > 16) {
const int kr = 64 * nfull;
const bool masked = rem != 32 || uc0 + kr <= us + (L - 1) - W || uc0 + kr + 31 > us;
tile(nfull, masked, std::integral_constant<int, 32>{});
}
else if (rem > 0) tile(nfull, true, std::integral_constant<int, 16>{});
} else {
if (rem > 16) tile(nfull, true, std::integral_constant<int, 64>{});
else if (rem > 0) tile(nfull, true, std::integral_constant<int, 16>{});
}
}
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
if (producer) return;
{
const int h = tid >> 7, w = (tid & 127) >> 5;
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
const float il = lk > 0.f ? 1.f / lk : 0.f;
const int R = (2 * w + k) * 16 + h * 8 + g;
const int ow = R % C, rec = rank * SL + R / C;
const uint32_t rbar = mapa(bar, ow);
const uint32_t ro = mapa(sbase + S::OFF_RO + rec * 128, ow);
uint32_t a[8];
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8) a[g8] = pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
#pragma unroll
for (int gg = 0; gg < 8; gg += 4) {
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += 2) {
const uint32_t x = (t & 1) ? a[gg + s0] : a[gg + s0 + 1];
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 1);
if (t & 1) a[gg + s0] = y; else a[gg + s0 + 1] = y;
}
#pragma unroll
for (int s0 = 0; s0 < 2; ++s0) {
const uint32_t x = (t & 2) ? a[gg + s0] : a[gg + s0 + 2];
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 2);
if (t & 2) a[gg + s0] = y; else a[gg + s0 + 2] = y;
}
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(ro + 16 * (gg + t)), "r"(a[gg]), "r"(a[gg + 1]), "r"(a[gg + 2]), "r"(a[gg + 3]),
"r"(rbar) : "memory");
}
if (t == 0)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(mapa(sbase + S::OFF_RML + rec * 16, ow)), "f"(lk > 0.f ? -nb[k] : -1e30f), "f"(lk),
"f"(0.f), "f"(0.f), "r"(rbar) : "memory");
}
}
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\n"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
"@!p bra WAIT_%=;\n}\n" ::"r"(bar) : "memory");
const int qd = tid & 15;
#pragma unroll
for (int it = 0; it < GIT; it++) {
const int slot = (tid >> 4) + 16 * it;
const bool valid = slot < cnt;
const int sv = valid ? slot : 0;
const int R = rank + C * sv;
float2 ml[C];
float M = -INFINITY;
#pragma unroll
for (int c = 0; c < C; c++) {
ml[c] = *reinterpret_cast<const float2*>(smem + S::OFF_RML + (c * SL + sv) * 16);
M = fmaxf(M, ml[c].x);
}
float ls = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; c++) {
const float wl = exp2f(ml[c].x - M) * ml[c].y;
ls += wl;
const uint2 u = *reinterpret_cast<const uint2*>(smem + S::OFF_RO + ((c * SL + sv) * 64 + 4 * qd) * 2);
const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
acc.x += wl * a.x; acc.y += wl * a.y; acc.z += wl * b2.x; acc.w += wl * b2.y;
}
const float sa = vsc / ls;
const float a[4] = {acc.x * sa, acc.y * sa, acc.z * sa, acc.w * sa};
float ss = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&graw[it]);
const float2 g0 = __bfloat1622float2(gv[0]), g1 = __bfloat1622float2(gv[1]);
const float gs[4] = {g0.x, g0.y, g1.x, g1.y};
float y[4];
#pragma unroll
for (int i = 0; i < 4; i++) y[i] = a[i] * rn / (1.0f + __expf(-gs[i]));
if (valid) {
__nv_bfloat162 lo2 = __floats2bfloat162_rn(y[0], y[1]), hi2 = __floats2bfloat162_rn(y[2], y[3]);
uint2 pk = make_uint2(*reinterpret_cast<uint32_t*>(&lo2), *reinterpret_cast<uint32_t*>(&hi2));
*reinterpret_cast<uint2*>(out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + qd * 4) = pk;
}
}
}
template <int C, int ST, int PW, bool PAIRED_TAIL = false>
static cudaLaunchConfig_t g1q_config(int batch, cudaLaunchAttribute* attr) {
static bool configured = false;
if (!configured) {
auto kern = g1q_slide8_kernel<C, ST, PW, PAIRED_TAIL>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, G1qx<C, ST>::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * C, 1, 1);
cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
cfg.dynamicSmemBytes = G1qx<C, ST>::SMEM;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
if (g_ring_policy != 0) {
attr[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr[1].val.clusterSchedulingPolicyPreference = (cudaClusterSchedulingPolicy)g_ring_policy;
cfg.numAttrs = 2;
}
return cfg;
}
template <int C, int ST, int PW, bool PAIRED_TAIL>
void g1q_launch_impl(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
cudaLaunchAttribute attr[3];
cudaLaunchConfig_t cfg = g1q_config<C, ST, PW, PAIRED_TAIL>(batch, attr);
cfg.stream = stream;
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, g1q_slide8_kernel<C, ST, PW, PAIRED_TAIL>, (const __nv_bfloat16*)qkv, seq_lens,
page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp,
(__nv_bfloat16*)out, qk_scale);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("slide_ring launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int ST, int PW>
void g1q_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream) {
if constexpr (C == 12 && ST == 2 && PW == 2) {
if (batch == 16) {
g1q_launch_impl<C, ST, PW, true>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, ksp, vsp,
out, qk_scale, batch, stream);
return;
}
}
g1q_launch_impl<C, ST, PW, false>(qkv, seq_lens, page_table, pts, inv_freq, kc, vc, cache_loc, ksp, vsp,
out, qk_scale, batch, stream);
}
template <int C, int ST, int PW>
int g1q_occupancy() {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = g1q_config<C, ST, PW>(32, attr);
int num = 0;
cudaOccupancyMaxActiveClusters(&num, g1q_slide8_kernel<C, ST, PW>, &cfg);
return num;
}
__device__ __forceinline__ void flat_mma_n72(float* d,uint64_t da,uint64_t db,int acc) {
asm volatile("{.reg .pred p; setp.ne.b32 p,%38,0; wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},%36,%37,p,1,1;}"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]) : "l"(da),"l"(db),"r"(acc));
}
__device__ __forceinline__ void flat_mma_n8(float* d,uint64_t da,uint64_t db,int acc) {
asm volatile("{.reg .pred p; setp.ne.b32 p,%6,0; wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3},%4,%5,p,1,1;}"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "l"(da),"l"(db),"r"(acc));
}
constexpr float FLIN_TO = 2.125f, FLIN_AT = 8.75f;
__device__ __forceinline__ void wgmma_p_rs(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {QREGS}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: QCONS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ uint32_t flin_byte(float s, float a, float c) {
float y, z;
asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(s), "f"(a), "f"(c));
asm("fma.rn.f32 %0, %1, 128.0, 0f4B400000;" : "=f"(z) : "f"(y));
return __float_as_uint(z);
}
__device__ __forceinline__ uint32_t flin_pack(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
return prmt(prmt(a, b, 0x0040), prmt(c, d, 0x0040), 0x5410);
}
template <int G>
__device__ __forceinline__ void flin_bytes(const float* s, uint32_t* p, const float* nb, float sl) {
const float a = sl * 0.0625f, c[2] = {(nb[0] + 7.f) * 0.0625f, (nb[1] + 7.f) * 0.0625f};
uint32_t b[4 * G];
#pragma unroll
for (int i = 0; i < 4 * G; ++i) b[i] = flin_byte(s[i], a, c[(i >> 1) & 1]);
#pragma unroll
for (int kk = 0; kk < (G + 3) / 4; ++kk) {
const uint32_t* x = b + 16 * kk;
if constexpr (G == 1) {
p[0] = prmt(x[0], x[1], 0x0040) & 0xFFFFu;
p[1] = prmt(x[2], x[3], 0x0040) & 0xFFFFu;
} else {
p[4 * kk] = flin_pack(x[0], x[1], x[4], x[5]);
p[4 * kk + 1] = flin_pack(x[2], x[3], x[6], x[7]);
}
if constexpr (G > 2) {
p[4 * kk + 2] = flin_pack(x[8], x[9], x[12], x[13]);
p[4 * kk + 3] = flin_pack(x[10], x[11], x[14], x[15]);
} else {
p[4 * kk + 2] = 0u;
p[4 * kk + 3] = 0u;
}
}
}
template <int G>
__device__ __forceinline__ void flin_rescale(float* mx, float* nb, unsigned& has, float* o, float* lacc) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -INFINITY;
const float d = ((has & (1u << k)) != 0u ? mx[k] > FLIN_AT : vis) ? mx[k] - FLIN_TO : 0.f;
const float alpha = exp2f(-d);
if (vis) has |= 1u << k;
nb[k] -= d;
lacc[2 * k] *= alpha; lacc[2 * k + 1] *= alpha;
#pragma unroll
for (int g = 0; g < 8; ++g) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; }
}
}
template <int G>
__device__ __forceinline__ void flin_rowmax(const float* s, float* mx, const float* nb, float sl) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(s[2 * k], s[2 * k + 1]);
#pragma unroll
for (int g = 1; g < G; ++g) mx[k] = fmaxf(mx[k], fmaxf(s[4 * g + 2 * k], s[4 * g + 2 * k + 1]));
mx[k] = fmaf(mx[k], sl, nb[k]);
}
}
template <int G, bool SAT>
__device__ __forceinline__ void flat_softmax_lin(const float* s, uint32_t* p, float* nb, unsigned& has, float* o,
float* lacc, float sl, bool force) {
float mx[2];
if constexpr (SAT) {
flin_bytes<G>(s, p, nb, sl);
uint32_t over = 0u;
#pragma unroll
for (int j = 0; j < 4 * ((G + 3) / 4); ++j) over |= (p[j] + 0x01010101u) & ~0x7F7F7F7Fu;
if (__any_sync(0xffffffff, (force && has != 3u) || over != 0u)) {
flin_rowmax<G>(s, mx, nb, sl);
flin_rescale<G>(mx, nb, has, o, lacc);
flin_bytes<G>(s, p, nb, sl);
}
} else {
flin_rowmax<G>(s, mx, nb, sl);
if (__any_sync(0xffffffff, (force && has != 3u) || mx[0] > FLIN_AT || mx[1] > FLIN_AT))
flin_rescale<G>(mx, nb, has, o, lacc);
flin_bytes<G>(s, p, nb, sl);
}
}
__device__ __forceinline__ void flat_ones_rs(float* d, const uint32_t* a, uint32_t ones) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_il(ones)), "r"(1));
}
template <bool WIDE, bool ONES>
__device__ __forceinline__ void flat_pv_lin(float* o, float* lacc, const uint32_t* p, uint32_t vt, uint32_t ones) {
wg_fence();
wgmma_p_rs(o, p, desc_il(vt));
if (WIDE) wgmma_p_rs(o, p + 4, desc_il(vt + 256));
if (ONES) flat_ones_rs(lacc, p, ones);
if (WIDE && ONES) flat_ones_rs(lacc, p + 4, ones);
wg_commit();
}
#define QSF8 5.4730064863875f
__device__ __forceinline__ uint32_t bq8_e4(float a, float b, float c, float d) {
return __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3)
| (__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3) << 16);
}
__device__ __forceinline__ float bq8_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void bq8_split4(const float* x, uint32_t& hi, uint32_t& lo) {
const float a = bq8_bf16(x[0] * QSF8), b = bq8_bf16(x[1] * QSF8), c = bq8_bf16(x[2] * QSF8), d = bq8_bf16(x[3] * QSF8);
hi = bq8_e4(a, b, c, d);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = bq8_e4(a - h01.x, b - h01.y, c - h23.x, d - h23.y);
}
__device__ __forceinline__ void qkx(float* s, uint32_t q, uint32_t ql, uint32_t k) {
wg_fence();
wgmma_e4m3(s, desc(q), desc(k), 0);
wgmma_e4m3(s, desc(q + 2), desc(k + 2), 1);
wgmma_e4m3(s, desc(ql), desc(k), 1);
wgmma_e4m3(s, desc(ql + 2), desc(k + 2), 1);
wg_commit();
}
__device__ __forceinline__ void qk16x(float* s, uint32_t q, uint32_t ql, uint32_t k) {
wg_fence();
wgmma_e4m3_n16(s, desc(q), desc(k), 0);
wgmma_e4m3_n16(s, desc(q + 2), desc(k + 2), 1);
wgmma_e4m3_n16(s, desc(ql), desc(k), 1);
wgmma_e4m3_n16(s, desc(ql + 2), desc(k + 2), 1);
wg_commit();
}
__device__ __forceinline__ void flat_qk8x(float* d, uint32_t q, uint32_t ql, uint32_t k) {
wg_fence();
flat_mma_n8(d, desc(q), desc(k), 0);
flat_mma_n8(d, desc(q + 2), desc(k + 2), 1);
flat_mma_n8(d, desc(ql), desc(k), 1);
flat_mma_n8(d, desc(ql + 2), desc(k + 2), 1);
wg_commit();
}
template <int ST>
struct Flat46 {
static constexpr int OFF_Q = ST * 16384;
static constexpr int OFF_QL = OFF_Q + 8192;
static constexpr int OFF_VT = OFF_QL + 8192;
static constexpr int OFF_NVT = OFF_VT + 16384;
static constexpr int OFF_NEW = OFF_NVT + ((ST == 2 || ST == 4) ? 8192 : 0);
static constexpr int OFF_ROPE = OFF_NEW + 2048;
static constexpr int OFF_BAR = OFF_ROPE + 2048;
static constexpr int OFF_ONE = (OFF_BAR + 48 * ST + 48 + 127) / 128 * 128;
static constexpr int SMEM = OFF_ONE + 256;
};
__device__ __forceinline__ void flat_v_transpose(uint32_t vs, uint32_t vt, int h, int kg, int lane) {
const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
const int key = 16 * kg + 8 * (mi & 1) + ri;
const int chunk0 = mi >> 1, chunk1 = 2 + (mi >> 1);
const uint32_t src0 = vs + key * 128 + (((4 * h + chunk0) ^ (key & 7)) << 4);
const uint32_t src1 = vs + key * 128 + (((4 * h + chunk1) ^ (key & 7)) << 4);
uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%8];\n"
"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%4, %5, %6, %7}, [%9];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
: "r"(src0), "r"(src1));
const uint32_t dbase = vt + (((j >> 2) * 4 + kg) << 7) + ((j & 3) << 5) + 4 * t;
asm volatile("st.shared.b32 [%0], %1;\n"
"st.shared.b32 [%0+16], %2;\n"
"st.shared.b32 [%0+1024], %3;\n"
"st.shared.b32 [%0+1040], %4;\n"
"st.shared.b32 [%0+2048], %5;\n"
"st.shared.b32 [%0+2064], %6;\n"
"st.shared.b32 [%0+3072], %7;\n"
"st.shared.b32 [%0+3088], %8;\n"
:: "r"(dbase),
"r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)),
"r"(prmt(r2, r3, 0x6420)), "r"(prmt(r2, r3, 0x7531)),
"r"(prmt(r4, r5, 0x6420)), "r"(prmt(r4, r5, 0x7531)),
"r"(prmt(r6, r7, 0x6420)), "r"(prmt(r6, r7, 0x7531))
: "memory");
}
__device__ __forceinline__ void flat_new_v_transpose(uint32_t vs, uint32_t vt, int h, int kg, int lane) {
const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
const int logical = 8 * (mi & 1) + ri;
const int key = logical < 7 ? logical + 1 : 0;
const int chunk0 = mi >> 1, chunk1 = 2 + (mi >> 1);
const uint32_t src0 = vs + key * 128 + ((4 * h + chunk0) << 4);
const uint32_t src1 = vs + key * 128 + ((4 * h + chunk1) << 4);
uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%8];\n"
"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%4, %5, %6, %7}, [%9];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
: "r"(src0), "r"(src1));
const uint32_t dbase = vt + (((j >> 2) * 4 + kg) << 7) + ((j & 3) << 5) + 4 * t;
asm volatile("st.shared.b32 [%0], %1;\n"
"st.shared.b32 [%0+16], %2;\n"
"st.shared.b32 [%0+1024], %3;\n"
"st.shared.b32 [%0+1040], %4;\n"
"st.shared.b32 [%0+2048], %5;\n"
"st.shared.b32 [%0+2064], %6;\n"
"st.shared.b32 [%0+3072], %7;\n"
"st.shared.b32 [%0+3088], %8;\n"
:: "r"(dbase),
"r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)),
"r"(prmt(r2, r3, 0x6420)), "r"(prmt(r2, r3, 0x7531)),
"r"(prmt(r4, r5, 0x6420)), "r"(prmt(r4, r5, 0x7531)),
"r"(prmt(r6, r7, 0x6420)), "r"(prmt(r6, r7, 0x7531))
: "memory");
}
template <int C, int ST, int PW>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((ST == 4 ? 128 : g6_regs<256 + 32 * PW, 2>())) flat_slide8_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
const float* __restrict__ inv_freq, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
const int64_t* __restrict__ cache_loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
__nv_bfloat16* __restrict__ out, float qk_scale, uint8_t* __restrict__ partial_o,
float2* __restrict__ partial_ml, int* __restrict__ tickets) {
static_assert(ST >= 2, "the parent producer schedule requires two stages");
static_assert(PW == 2, "full-row producers use two warps");
using S = Flat46<ST>;
constexpr int L = 8, W = 2048, ROWS = 128, QIT = 5;
constexpr int NS = PW > 2 ? PW / 2 : 1, HH = PW > 2 ? 1 : 2 / PW, JN = 8 / NS, KN = 4 / NS;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Qs = smem + S::OFF_Q;
uint8_t* Nw = smem + S::OFF_NEW;
float2* rope = reinterpret_cast<float2*>(smem + S::OFF_ROPE);
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t full = sbase + S::OFF_BAR, kfree = full + 16 * ST, landed = kfree + 16 * ST;
const uint32_t vfree = landed + 16 * ST, nw_ready = vfree + 32;
int* winner = reinterpret_cast<int*>(smem + S::OFF_BAR + 48 * ST + 40);
const int rank = blockIdx.x % C, b = blockIdx.x / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
const bool last = rank == C - 1, producer = warp >= 8;
const int pw = warp - 8;
const int seq = __ldg(seq_lens + b);
if (tid == 0) bar_init(nw_ready, 256);
if (!producer) {
asm volatile("bar.arrive 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
}
const int ncached = min(seq, W - 1);
const bool compact = (ST == 2 || ST == 4) && C == 8 && ncached == W - 1;
const bool make_new = last || (compact && rank == 0);
const int T = (ncached + (compact ? 1 : L) + 63) >> 6;
const int base_lo = 64 * (rank * T / C);
const int base_hi = 64 * ((rank + 1) * T / C);
const int shift_lo = (ST == 2 && C == 8 && !compact && rank == C - 1) ? max(0, ncached + L - base_lo - 256) : 0;
const int shift_hi = (ST == 2 && C == 8 && !compact && rank == C - 2) ? max(0, ncached + L - base_hi - 256) : 0;
const int lo = min(base_lo + shift_lo, ncached);
const int hi = last ? ncached : min(base_hi + shift_hi, ncached);
const int n_c = hi - lo;
const int c0 = seq - ncached + lo;
const int n = n_c + (last ? (compact ? 1 : L) : 0);
const int ntile = (n + 63) >> 6;
const int* pt = page_table + (int64_t)b * pts + c0;
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
constexpr bool SAT = ST == 4;
constexpr bool ONES = ST != 2;
float o[32], nb[2] = {0.f, 0.f}, lacc[4] = {0.f, 0.f, 0.f, 0.f}; unsigned initialized = 0u;
if (producer) {
constexpr int PA = ST == 2 ? 1 : 4, NIT = PA;
const int sub = PW > 2 ? pw >> 1 : 0;
auto head = [&](const int hh) { return PW > 2 ? (pw & 1) : pw + PW * hh; };
uint64_t krow, vdelta;
uint32_t shared_base;
if constexpr (ST == 2) {
asm volatile("mov.u64 %0, %2; mov.u64 %1, %3;" : "=l"(krow), "=l"(vdelta) :
"l"((uint64_t)kc + (lane & 7) * 16), "l"((uint64_t)vc - (uint64_t)kc));
asm volatile("mov.u32 %0, %1;" : "=r"(shared_base) : "r"(sbase));
}
int pg[NIT];
auto page = [&](const int i, const int m) {
const int gr = 64 * i + 32 * pw + lane;
if constexpr (ST == 2) return n_c > 0 ? __ldg(pt + min(gr, n_c - 1)) : 0;
else return gr < n_c ? __ldg(pt + gr) : 0;
};
auto issue_copies = [&](const int i, const int s) {
if (ST != 2 || 64 * i < n_c) {
const int chunk = lane & 7;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int row = 32 * pw + (lane >> 3) + 4 * j;
const int page_id = __shfl_sync(0xffffffffu, pg[0], row & 31);
if constexpr (ST == 2) {
const uint32_t off = shared_base + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
asm volatile("{ .reg .u64 ks, vs;\n"
"mad.wide.u32 ks, %3, 128, %1;\n"
"add.u64 vs, ks, %2;\n"
"cp.async.cg.shared.global [%0], [ks], 16;\n"
"cp.async.cg.shared.global [%4], [vs], 16; }" ::
"r"(off), "l"(krow), "l"(vdelta), "r"(page_id), "r"(off + 8192) : "memory");
} else {
if (64 * i + row < n_c) {
const int64_t src = (int64_t)page_id * 128 + chunk * 16;
const uint32_t off = sbase + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
cp16(off, kc + src);
cp16(off + 8192, vc + src);
}
}
}
}
};
auto issue = [&](const int i) {
const int s = i % ST;
if (i >= ST) {
bar_wait(kfree + 16 * s, (i / ST - 1) & 1);
bar_wait(kfree + 16 * s + 8, (i / ST - 1) & 1);
}
issue_copies(i, s);
bar_cp_arrive(landed + 16 * s);
#pragma unroll
for (int k = 0; k + 1 < NIT; ++k) pg[k] = pg[k + 1];
pg[NIT - 1] = page(i + PA, 0);
};
const int pend = (n & 63) == 0 ? n : (n & 63) <= 16 ? (n & ~63) + 16 : (n + 63) & ~63;
auto process = [&](const int j) {
const int s = j % ST, v = j & 1;
const uint32_t vs = sbase + s * 16384 + 8192;
#pragma unroll
for (int hh = 0; hh < HH; hh++) {
const int h = head(hh);
bar_wait(landed + 16 * s, (j / ST) & 1);
if (j >= 2) bar_wait(vfree + 16 * v + 8 * h, ((j >> 1) - 1) & 1);
if (64 * j + 64 > n_c) {
if (last) bar_wait(nw_ready, 0);
const int chunk = 4 * h + (lane & 3);
#pragma unroll
for (int jx = 0; jx < JN; jx++) {
const int row = (lane >> 2) + 8 * (JN * sub + jx), gr = 64 * j + row;
if (gr >= n_c && gr < pend) {
uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
if (gr < n) {
kv = *reinterpret_cast<const uint4*>(Nw + (gr - n_c) * 128 + chunk * 16);
vv = *reinterpret_cast<const uint4*>(Nw + 1024 + (gr - n_c) * 128 + chunk * 16);
}
uint8_t* dst = smem + s * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
*reinterpret_cast<uint4*>(dst) = kv;
*reinterpret_cast<uint4*>(dst + 8192) = vv;
}
}
__syncwarp();
}
const uint32_t vt = sbase + S::OFF_VT + v * 8192 + h * 4096;
if (n - 64 * j > 16) {
#pragma unroll
for (int kk = 0; kk < KN; kk++) flat_v_transpose(vs, vt, h, KN * sub + kk, lane);
} else if (sub == 0) {
flat_v_transpose(vs, vt, h, 0, lane);
vt_zero_hi(vt, lane);
}
if constexpr ((ST == 2 || ST == 4) && C == 8) {
if (compact && rank == 0 && j == 0) {
bar_wait(nw_ready, 0);
const int row = lane >> 2, chunk = 4 * h + (lane & 3);
uint4 nk = make_uint4(0,0,0,0);
if (row < 7) {
nk = *reinterpret_cast<const uint4*>(Nw + (row + 1) * 128 + chunk * 16);
}
const int off = row * 128 + ((chunk ^ (row & 7)) << 4);
*reinterpret_cast<uint4*>(smem + 8192 + off) = nk;
__syncwarp();
const uint32_t nvbase = sbase + S::OFF_NVT + h * 4096;
flat_new_v_transpose(sbase + S::OFF_NEW + 1024, nvbase, h, 0, lane);
vt_zero_hi(nvbase, lane);
}
}
fence_async();
__syncwarp();
if (lane == 0) bar_arrive(full + 16 * s + 8 * h);
}
};
#pragma unroll
for (int k = 0; k < NIT; k++) pg[k] = page(k, 0);
if (ntile > 0) issue_copies(0, 0);
if (pw == 0 && lane == 0) {
#pragma unroll
for (int s = 0; s < ST; s++) {
bar_init(landed + 16 * s, 64);
#pragma unroll
for (int h = 0; h < 2; h++) {
bar_init(full + 16 * s + 8 * h, NS);
bar_init(kfree + 16 * s + 8 * h, 4);
}
}
#pragma unroll
for (int x = 0; x < 4; x++) bar_init(vfree + 8 * x, 4);
}
__syncwarp();
asm volatile("bar.sync 1, 64;" ::: "memory");
asm volatile("bar.arrive 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");
if (ntile > 0) {
bar_cp_arrive(landed);
#pragma unroll
for (int k = 0; k + 1 < NIT; ++k) pg[k] = pg[k + 1];
pg[NIT - 1] = page(PA, 0);
}
if constexpr(ST==2) { if(ntile>1) issue(1); }
else {
#pragma unroll 1
for(int qi=1;qi<ST && qi<ntile;++qi) issue(qi);
}
asm volatile("bar.sync 3, %0;\n" ::"n"(256 + 32 * PW) : "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
for (int k = 0; k < ntile; ++k) {
process(k);
#pragma unroll 1
for (int x = k + ST; x <= k + ST && x < ntile; ++x) issue(x);
}
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
uint4 raw_q[QIT];
int64_t new_loc=0;
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int job = (tid >> 3) + 32 * it;
raw_q[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + (job >> 4)) * 2304
+ (job & 15) * 64) + part);
}
if (make_new) {
const int j = tid >> 3;
const int tok = (j & 15) >> 1;
const int col = (j < 16 ? 1024 : 1152) + (j & 1) * 64;
raw_q[4] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
new_loc=__ldg(cache_loc+b*L+tok);
}
{
const float ang = (float)(seq + (tid >> 5)) * __ldg(inv_freq + (tid & 31));
const float k = rintf(ang * 0.15915494309189535f);
const float red = fmaf(k, 1.7484555314695172e-7f, fmaf(-k, 6.2831854820251465f, ang));
rope[tid] = make_float2(__cosf(red), __sinf(red));
}
asm volatile("bar.sync 4, 256;\n" ::: "memory");
const int njobs = make_new ? ROWS + 4 * L : ROWS;
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
#pragma unroll
for (int it = 0; it < QIT; it++) {
const int job = (tid >> 3) + 32 * it;
if (job >= njobs) continue;
int tok;
if (job < ROWS) tok = job >> 4;
else if (job < ROWS + 2 * L) tok = (job - ROWS) >> 1;
else tok = (job - ROWS - 2 * L) >> 1;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw_q[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= ROWS + 2 * L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
float mul = vinv;
if (!is_v) {
const float r = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
const float4 cs0 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part];
const float4 cs1 = reinterpret_cast<const float4*>(rope)[tok * 16 + 2 * part + 1];
const float cv[4] = {cs0.x, cs0.z, cs1.x, cs1.z}, sv[4] = {cs0.y, cs0.w, cs1.y, cs1.w};
#pragma unroll
for (int i = 0; i < 4; i++) {
const float e = x[2 * i] * r, o = x[2 * i + 1] * r;
x[2 * i] = e * cv[i] - o * sv[i];
x[2 * i + 1] = e * sv[i] + o * cv[i];
}
mul = job < ROWS ? 1.0f : kinv;
}
uint2 q8;
if (job < ROWS) {
uint2 q8l;
bq8_split4(x, q8.x, q8l.x);
bq8_split4(x + 4, q8.y, q8l.y);
const int qoff = swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8);
*reinterpret_cast<uint2*>(Qs + qoff) = q8;
*reinterpret_cast<uint2*>(smem + S::OFF_QL + qoff) = q8l;
} else {
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
const int hh = (job - ROWS) & 1;
const int64_t loc = new_loc;
uint8_t* cache = is_v ? vc : kc;
if (!compact || (last ? tok == 0 : tok > 0))
*reinterpret_cast<uint2*>(cache + loc * 128 + hh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(Nw + (is_v ? 1024 : 0) + tok * 128 + hh * 64 + part * 8) = q8;
}
}
if (make_new) bar_arrive(nw_ready);
if (tid < 64) reinterpret_cast<uint32_t*>(smem + S::OFF_ONE)[tid] = 0x38383838u;
fence_async();
asm volatile("bar.sync 2, %0;\n" ::"n"(256 + 32 * PW) : "memory");
const int h = tid >> 7, tw = tid & 127, w = tw >> 5;
const float sl = qk_scale * ksc / QSF8;
const uint32_t q_lo = __shfl_sync(0xffffffff, desc_lo(sbase + S::OFF_Q + h * 64), 0), k_lo = __shfl_sync(0xffffffff, desc_lo(sbase + h * 64), 0);
const uint32_t ql_lo = __shfl_sync(0xffffffff, desc_lo(sbase + S::OFF_QL + h * 64), 0);
float sacc[32];
uint32_t p[8];
#pragma unroll
for (int i = 0; i < 32; ++i) o[i] = 0.f;
auto tile = [&](const int i, const bool masked, auto width) {
constexpr int N = decltype(width)::value;
constexpr bool WIDE = N == 64;
constexpr int G = N / 8;
const int s = i % ST;
bar_wait(full + 16 * s + 8 * h, (i / ST) & 1);
if constexpr (WIDE) qkx(sacc, q_lo, ql_lo, k_lo + s * 1024);
else if constexpr(N==16) qk16x(sacc, q_lo, ql_lo, k_lo + s * 1024);
else flat_qk8x(sacc, q_lo, ql_lo, k_lo + s * 1024);
wg_wait<0>();
if (lane == 0) bar_arrive(kfree + 16 * s + 8 * h);
const int kr = 64 * i;
if (masked) {
#pragma unroll
for (int g8 = 0; g8 < G; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e, kpos = c0 + idx, pj = seq + 2 * w + k;
if (!(idx < n && kpos <= pj && kpos > pj - W)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
flat_softmax_lin<G, SAT>(sacc, p, nb, initialized, o, lacc, sl, i == 0 || masked);
flat_pv_lin<WIDE, ONES>(o, lacc, p, sbase + S::OFF_VT + h * 4096 + (i & 1) * 8192, sbase + S::OFF_ONE);
wg_wait<0>();
if (lane == 0) bar_arrive(vfree + 16 * (i & 1) + 8 * h);
};
if constexpr ((ST == 2 || ST == 4) && C == 8) {
if (compact && rank == 0) {
bar_wait(full+8*h,0);
float sf[36]; uint32_t pp[8],np[4]={};
wg_fence();
flat_mma_n72(sf,desc(q_lo),desc(k_lo),0);
flat_mma_n72(sf,desc(q_lo+2),desc(k_lo+2),1);
flat_mma_n72(sf,desc(ql_lo),desc(k_lo),1);
flat_mma_n72(sf,desc(ql_lo+2),desc(k_lo+2),1);
wg_commit(); wg_wait<0>();
if(lane==0) bar_arrive(kfree+8*h);
#pragma unroll
for(int k=0;k<2;++k)
#pragma unroll
for(int e=0;e<2;++e)
if(2*t+e<2*w+k) sf[2*k+e]=sf[32+2*k+e];
flat_softmax_lin<8, SAT>(sf,pp,nb,initialized,o,lacc,sl,true);
#pragma unroll
for(int k=0;k<2;++k) {
const uint32_t mask=(2*t<2*w+k?255u:0u)|(2*t+1<2*w+k?65280u:0u);
np[k]=pp[k]&mask;pp[k]&=~mask;
}
const uint32_t vt=sbase+S::OFF_VT+h*4096;
wg_fence();
wgmma_p_rs(o,pp,desc_il(vt));
wgmma_p_rs(o,pp+4,desc_il(vt+256));
wgmma_p_rs(o,np,desc_il(sbase+S::OFF_NVT+h*4096));
if constexpr (ONES) {
flat_ones_rs(lacc,pp,sbase+S::OFF_ONE);
flat_ones_rs(lacc,pp+4,sbase+S::OFF_ONE);
flat_ones_rs(lacc,np,sbase+S::OFF_ONE);
}
wg_commit();wg_wait<0>();
if(lane==0) bar_arrive(vfree+8*h);
}
}
const int nfull = n >> 6, rem = n & 63;
for (int i = compact && rank == 0 ? 1 : 0; i < nfull; ++i) {
const int kr = 64 * i;
const bool masked = !(c0 + kr > seq + (L - 1) - W && c0 + kr + 63 <= seq);
tile(i, masked, std::integral_constant<int,64>{});
}
if (rem > 16) tile(nfull, true, std::integral_constant<int,64>{});
else if (rem > 8) tile(nfull, true, std::integral_constant<int,16>{});
else if(rem > 0) tile(nfull, true, std::integral_constant<int,8>{});
}
uint32_t* flags = reinterpret_cast<uint32_t*>(tickets) + (int64_t)b * C * 8;
unsigned epoch = 0;
if (tid == 256) {
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n"
: "=r"(epoch) : "l"(flags + rank * 8) : "memory");
}
if (!producer) {
const int h = tid >> 7, w = (tid & 127) >> 5;
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk;
if constexpr (ONES) {
lk = lacc[2 * k];
} else {
float ao = 0.f;
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8) ao = fmaxf(ao, fmaxf(fabsf(o[4 * g8 + 2 * k]), fabsf(o[4 * g8 + 2 * k + 1])));
ao = fmaxf(ao, __shfl_xor_sync(0xffffffffu, ao, 1));
ao = fmaxf(ao, __shfl_xor_sync(0xffffffffu, ao, 2));
lk = (initialized >> k) & 1u ? fmaxf(ao, 1e-30f) * (1.f / 448.f) : 0.f;
}
const float il = lk > 0.f ? 1.f / lk : 0.f;
const int R = (2 * w + k) * 16 + h * 8 + g;
const int64_t rec = ((int64_t)b * C + rank) * ROWS + R;
uint32_t a[8];
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
a[g8] = pack_f16x2(o[4 * g8 + 2 * k] * il, o[4 * g8 + 2 * k + 1] * il);
#pragma unroll
for (int gg = 0; gg < 8; gg += 4) {
if constexpr(C != 8) {
#pragma unroll
for (int s0 = 0; s0 < 4; s0 += 2) {
const uint32_t x = (t & 1) ? a[gg + s0] : a[gg + s0 + 1];
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 1);
if (t & 1) a[gg + s0] = y; else a[gg + s0 + 1] = y;
}
#pragma unroll
for (int s0 = 0; s0 < 2; ++s0) {
const uint32_t x = (t & 2) ? a[gg + s0] : a[gg + s0 + 2];
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 2);
if (t & 2) a[gg + s0] = y; else a[gg + s0 + 2] = y;
}
}
*reinterpret_cast<uint4*>(partial_o + rec * 128 + 16 * (gg + t)) =
make_uint4(a[gg], a[gg + 1], a[gg + 2], a[gg + 3]);
}
if (t == 0) partial_ml[rec] = make_float2(lk > 0.f ? -nb[k] : -1e30f, lk);
}
}
static_assert(C > 0 && C <= 32, "one producer warp polls all request slices");
constexpr int RP = (ROWS + C - 1) / C, NR = RP > 8 ? 2 : 1, CG = C == 8 ? 1 : (4 / NR), CP = (C + CG - 1) / CG;
static_assert(RP <= 8 * NR, "gate overlap expects one row round per consumer");
const int qd = lane & 7, cg = C == 8 ? 0 : ((lane % (32 / NR)) >> 3);
const int qd16 = lane & 15;
const int d0_native = ((qd16 & 12) << 2) + ((qd16 & 3) << 1);
const int rec_off_native = 16 * (((qd16 & 8) >> 1) | (qd16 & 3)) + 8 * ((qd16 >> 2) & 1);
const int wr = warp * NR + lane / (32 / NR);
const int gate_row = rank * RP + wr;
float gate[C == 8 ? 4 : 8];
__syncthreads();
if (warp == 8) {
if (lane == 0) {
epoch += 1u;
asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
:: "l"(flags + rank * 8), "r"(epoch) : "memory");
}
epoch = __shfl_sync(0xffffffffu, epoch, 0);
constexpr unsigned wanted = 0xffffffffu >> (32 - C);
while (true) {
unsigned seen = 0;
if (lane < C) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
: "=r"(seen) : "l"(flags + lane * 8) : "memory");
}
const unsigned ready = __ballot_sync(0xffffffffu, seen == epoch);
if ((ready & wanted) == wanted) break;
}
} else if (!producer && cg == 0 && gate_row < ROWS && wr < RP) {
if constexpr (C == 8) {
const __nv_bfloat16* gptr = qkv + (int64_t)(b * L + gate_row / 16) * 2304 + 1280 + (gate_row % 16) * 64 + d0_native;
const uint2 gr = make_uint2(__ldg(reinterpret_cast<const uint32_t*>(gptr)),
__ldg(reinterpret_cast<const uint32_t*>(gptr + 8)));
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
for (int i = 0; i < 2; ++i) {
const float2 gs = __bfloat1622float2(gv[i]);
gate[2 * i] = 1.f / (1.f + __expf(-gs.x));
gate[2 * i + 1] = 1.f / (1.f + __expf(-gs.y));
}
asm volatile("" : "+f"(gate[0]), "+f"(gate[1]), "+f"(gate[2]), "+f"(gate[3]) :: "memory");
} else {
const uint4 gr = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + gate_row / 16) * 2304
+ 1280 + (gate_row % 16) * 64) + qd);
const __nv_bfloat162* gv = reinterpret_cast<const __nv_bfloat162*>(&gr);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 gs = __bfloat1622float2(gv[i]);
gate[2 * i] = 1.f / (1.f + __expf(-gs.x));
gate[2 * i + 1] = 1.f / (1.f + __expf(-gs.y));
}
asm volatile("" : "+f"(gate[0]), "+f"(gate[1]), "+f"(gate[2]), "+f"(gate[3]),
"+f"(gate[4]), "+f"(gate[5]), "+f"(gate[6]), "+f"(gate[7]) :: "memory");
}
}
__syncthreads();
if (!producer) {
#pragma unroll 1
for (int r0 = 0; r0 < RP; r0 += 8 * NR) {
const int R = rank * RP + r0 + wr;
const bool row_valid = R < ROWS && r0 + wr < RP;
const unsigned row_mask = __ballot_sync(0xffffffffu, row_valid);
if (row_valid) {
if constexpr (C == 8) {
float2 ml[8];
uint2 raw[8];
#pragma unroll
for (int c = 0; c < 8; ++c) {
const int64_t rec = ((int64_t)b * 8 + c) * ROWS + R;
ml[c] = partial_ml[rec];
raw[c] = *reinterpret_cast<const uint2*>(partial_o + rec * 128 + rec_off_native);
}
__syncwarp(row_mask);
float M = fmaxf(fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x)),
fmaxf(fmaxf(ml[4].x, ml[5].x), fmaxf(ml[6].x, ml[7].x)));
float ls = 0.f, a[4] = {};
#pragma unroll
for (int c = 0; c < 8; ++c) {
const float w = exp2f(ml[c].x - M) * ml[c].y;
ls += w;
const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&raw[c].x));
const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&raw[c].y));
a[0] += w * v0.x; a[1] += w * v0.y;
a[2] += w * v1.x; a[3] += w * v1.y;
}
float ss = (a[0] * a[0] + a[1] * a[1]) + (a[2] * a[2] + a[3] * a[3]);
#pragma unroll
for (int d = 1; d < 16; d *= 2) ss += __shfl_xor_sync(row_mask, ss, d);
const float rn = vsc * rsqrtf(ss * (vsc * vsc * (1.f / 64.f)) + 1e-5f * ls * ls);
__nv_bfloat16* dst = out + (int64_t)(b * L + R / 16) * 1024 + (R % 16) * 64 + d0_native;
const __nv_bfloat162 y0 = __floats2bfloat162_rn(a[0] * rn * gate[0], a[1] * rn * gate[1]);
const __nv_bfloat162 y1 = __floats2bfloat162_rn(a[2] * rn * gate[2], a[3] * rn * gate[3]);
*reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(&y0);
*reinterpret_cast<uint32_t*>(dst + 8) = *reinterpret_cast<const uint32_t*>(&y1);
} else {
float2 ml[CP];
uint4 raw[CP];
#pragma unroll
for (int i = 0; i < CP; ++i) {
const int c = cg + CG * i;
const int64_t rec = ((int64_t)b * C + c) * ROWS + R;
ml[i] = c < C ? partial_ml[rec] : make_float2(-1e30f,0.f);
raw[i] = c < C ? *reinterpret_cast<const uint4*>(partial_o + rec * 128 + qd * 16)
: make_uint4(0u,0u,0u,0u);
}
__syncwarp(row_mask);
float M = -1e30f;
#pragma unroll
for (int i = 0; i < CP; ++i) M=fmaxf(M,ml[i].x);
M=fmaxf(M,__shfl_xor_sync(row_mask,M,8));
if constexpr(CG==4) M=fmaxf(M,__shfl_xor_sync(row_mask,M,16));
float ls=0.f,a[8]={};
#pragma unroll
for (int i=0;i<CP;++i) {
const float w=exp2f(ml[i].x-M)*ml[i].y;
ls+=w;
const uint32_t u[4]={raw[i].x,raw[i].y,raw[i].z,raw[i].w};
#pragma unroll
for(int j=0;j<4;++j) {
const float2 v=__half22float2(*reinterpret_cast<const __half2*>(&u[j]));
a[2*j]+=w*v.x; a[2*j+1]+=w*v.y;
}
}
ls+=__shfl_xor_sync(row_mask,ls,8);
if constexpr(CG==4) ls+=__shfl_xor_sync(row_mask,ls,16);
#pragma unroll
for(int j=0;j<8;++j) {
a[j]+=__shfl_xor_sync(row_mask,a[j],8);
if constexpr(CG==4) a[j]+=__shfl_xor_sync(row_mask,a[j],16);
}
float ss=(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]+a[3]*a[3])
+(a[4]*a[4]+a[5]*a[5]+a[6]*a[6]+a[7]*a[7]);
#pragma unroll
for(int d=1;d<8;d*=2) ss+=__shfl_xor_sync(row_mask,ss,d);
const float rn=vsc*rsqrtf(ss*(vsc*vsc*(1.f/64.f))+1e-5f*ls*ls);
if(cg==0) {
uint32_t pk[4];
#pragma unroll
for(int i=0;i<4;++i) {
const __nv_bfloat162 y=__floats2bfloat162_rn(a[2*i]*rn*gate[2*i],
a[2*i+1]*rn*gate[2*i+1]);
pk[i]=*reinterpret_cast<const uint32_t*>(&y);
}
*reinterpret_cast<uint4*>(out+(int64_t)(b*L+R/16)*1024+(R%16)*64+qd*8)=
make_uint4(pk[0],pk[1],pk[2],pk[3]);
}
}
}
}
}
}
template <int C, int ST, int PW>
static cudaLaunchConfig_t flat_config(int batch, cudaLaunchAttribute* attr) {
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(flat_slide8_kernel<C, ST, PW>, cudaFuncAttributeMaxDynamicSharedMemorySize, Flat46<ST>::SMEM);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch * C, 1, 1);
cfg.blockDim = dim3(256 + 32 * PW, 1, 1);
cfg.dynamicSmemBytes = Flat46<ST>::SMEM;
cfg.attrs = attr;
attr[0].id = cudaLaunchAttributeCooperative;
attr[0].val.cooperative = 1;
cfg.numAttrs = 1;
return cfg;
}
template <int C, int ST, int PW>
void flat_launch(const void* qkv, const int* seq_lens, const int* page_table, int pts, const float* inv_freq, void* kc,
void* vc, const int64_t* cache_loc, const float* ksp, const float* vsp, void* out, float qk_scale,
int batch, cudaStream_t stream, void* partialO, void* partialML, int* ticket) {
cudaLaunchAttribute attr[2];
cudaLaunchConfig_t cfg = flat_config<C, ST, PW>(batch, attr);
cfg.stream = stream;
if (g_pdl) {
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 2;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, flat_slide8_kernel<C, ST, PW>, (const __nv_bfloat16*)qkv, seq_lens,
page_table, pts, inv_freq, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, (__nv_bfloat16*)out, qk_scale,
(uint8_t*)partialO, (float2*)partialML, ticket);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("flat_slide8 launch failed: ") + cudaGetErrorString(err));
}
}
template <int C, int ST, int PW>
int flat_occupancy() {
cudaLaunchAttribute attr[2];
(void)flat_config<C, ST, PW>(32, attr);
int num = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num, flat_slide8_kernel<C, ST, PW>, 256 + 32 * PW, Flat46<ST>::SMEM);
return num;
}
template void flat_launch<8, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<8, 2, 2>();
template void flat_launch<12, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<12, 2, 2>();
template void flat_launch<16, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<16, 2, 2>();
template void flat_launch<24, 2, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<24, 2, 2>();
template void flat_launch<8, 4, 2>(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*); template int flat_occupancy<8, 4, 2>();
G6_RING_INSTANCES
G6_HEAD_INSTANCES
}
"""))
RING_BUILD = [(6, 2, 2), (7, 2, 2), (8, 2, 2), (10, 2, 2), (12, 2, 2), (6, 6, 4)]
HEAD_BUILD = [(16, 2)]
G5_RING = [(6, 2)]
_RING_DECL = ("namespace g61pw {\n"
"template <int C, int ST, int PW> void g6r_launch(const void*, const int*, const int*, int, const float*, "
"void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
"template <int C, int ST, int PW> int g6r_occupancy();\n"
"template <int C, int ST, int PW> void g1q_launch(const void*, const int*, const int*, int, const float*, "
"void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
"template <int C, int ST, int PW> int g1q_occupancy();\n"
"template <int C, int PW> void g6h_launch(const void*, const int*, const int*, int, const float*, void*, "
"void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
"template <int C, int ST> void g6o_rlaunch(const void*, const int*, const int*, int, const float*, "
"void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t);\n"
"template <int C, int ST> int g6o_roccupancy();\n"
"}  // namespace g61pw\nusing namespace g61pw;\n"
)
_ARGS = "const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t"
VSLIDE_SRC = (VSLIDE_SRC.replace("{QREGS}", "{" + ", ".join(f"%{i}" for i in range(32)) + "}")
.replace("QCONS", ", ".join(f'"+f"(d[{i}])' for i in range(32)))
.replace("G6_RING_INSTANCES\n", "".join(
f"template void g6r_launch<{c}, {s}, {p}>({_ARGS}); template int g6r_occupancy<{c}, {s}, {p}>();\n"
f"template void g1q_launch<{c}, {s}, {p}>({_ARGS}); template int g1q_occupancy<{c}, {s}, {p}>();\n"
for c, s, p in RING_BUILD))
.replace("G6_HEAD_INSTANCES\n", "".join(
f"template void g6h_launch<{c}, {p}>({_ARGS});\n" for c, p in HEAD_BUILD)))

VSLIDE_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
""" + _RING_DECL + r"""
int64_t ring_occupancy(int64_t cluster, int64_t stages, int64_t pw) {
""" + "".join(f"    if (cluster == {c} && stages == {st} && pw == 0) return g6o_roccupancy<{c}, {st}>();\n"
for c, st in G5_RING) + "".join(f"    if (cluster == {c} && stages == {s} && pw == {p}) return g1q_occupancy<{c}, {s}, {p}>();\n"
for c, s, p in RING_BUILD) + r"""throw std::runtime_error("ring config not built");
}
void slide_verify(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t cluster, int64_t stages,
int64_t pw, int64_t split) {
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
const int batch = seq_lens.size(0);
#define ARGS qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), \
inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), \
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale, batch, stream
""" + "".join(f"    if (cluster == {c} && stages == {st} && pw == 0) return g6o_rlaunch<{c}, {st}>(ARGS);\n"
for c, st in G5_RING) + "".join(f"    if (stages < 0 && cluster == {c} && pw == {p}) return g6h_launch<{c}, {p}>(ARGS);\n"
for c, p in HEAD_BUILD) + "".join(
f"    if (split && cluster == {c} && stages == {s} && pw == {p}) return g1q_launch<{c}, {s}, {p}>(ARGS);\n"
f"    if (cluster == {c} && stages == {s} && pw == {p}) return g6r_launch<{c}, {s}, {p}>(ARGS);\n"
for c, s, p in RING_BUILD) + r"""throw std::runtime_error("slide config not built");
}
"""


VSLIDE_CPP += r"""
namespace g61pw {
template <int C, int ST, int PW> void flat_launch(const void*, const int*, const int*, int, const float*, void*, void*, const int64_t*, const float*, const float*, void*, float, int, cudaStream_t, void*, void*, int*);
template <int C, int ST, int PW> int flat_occupancy();
}
int64_t flat_residency(int64_t slices) {
if (slices == 8) return g61pw::flat_occupancy<8, 2, 2>();
if (slices == 12) return g61pw::flat_occupancy<12, 2, 2>();
if (slices == 16) return g61pw::flat_occupancy<16, 2, 2>();
if (slices == 24) return g61pw::flat_occupancy<24, 2, 2>();
throw std::runtime_error("flat config not built");
}
void flat_verify(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor inv_freq,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor cache_loc, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor out, double qk_scale, int64_t slices,
torch::Tensor partial_o, torch::Tensor partial_ml, torch::Tensor tickets) {
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
const int batch = seq_lens.size(0);
#define F46ARGS qkv.data_ptr(), seq_lens.data_ptr<int>(), page_table.data_ptr<int>(), (int)page_table.stride(0), \
inv_freq.data_ptr<float>(), k_cache.data_ptr(), v_cache.data_ptr(), cache_loc.data_ptr<int64_t>(), \
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), out.data_ptr(), (float)qk_scale, batch, stream, \
partial_o.data_ptr(), partial_ml.data_ptr(), tickets.data_ptr<int>()
if (slices == 8 && batch == 16) return g61pw::flat_launch<8, 4, 2>(F46ARGS);
if (slices == 8) return g61pw::flat_launch<8, 2, 2>(F46ARGS);
if (slices == 12) return g61pw::flat_launch<12, 2, 2>(F46ARGS);
if (slices == 16) return g61pw::flat_launch<16, 2, 2>(F46ARGS);
if (slices == 24) return g61pw::flat_launch<24, 2, 2>(F46ARGS);
#undef F46ARGS
throw std::runtime_error("flat config not built");
}
"""

def _vslide_module():
 return _unit(
 name="okc_attention_vslide_v61x",
 cpp_sources=[VSLIDE_CPP + "\nvoid set_pdl(bool on);\nvoid set_ring_policy(int64_t p);\n"],
 cuda_sources=[VSLIDE_SRC],
 functions=["slide_verify", "ring_occupancy", "flat_verify", "flat_residency", "set_pdl", "set_ring_policy"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )

RING_C = (6, 7, 8, 10, 12)
RING_ST, RING_PW = 2, 2
RING_CFG = {16: (12, 2, 2), 32: (7, 2, 2)}
RING_POLICY = {16: 2, 32: 0}
VQSPLIT = 1
HEAD_CFG = (16, 2)


def _ring_cfg(batch):
 c = RING_CFG.get(batch)
 if c is None:
  fits = [c for c in RING_C if _VSLIDE.ring_occupancy(c, RING_ST, RING_PW) >= batch] or [min(RING_C)]
  c = RING_CFG[batch] = (min(fits, key=lambda c: (-(-33 // c), c)), RING_ST, RING_PW)
 return c



VFLAT_CONFIGS = {16: 8, 32: 8}
_VFLAT_WORK = {}


def _vflat_work(device, batch, q_len, slices):
 key = (str(device), batch, q_len, slices)
 if key not in _VFLAT_WORK:
  _VFLAT_WORK[key] = (torch.empty((batch, slices, 128, 64), dtype=torch.float16, device=device),
  torch.empty((batch, slices, 128, 2), dtype=torch.float32, device=device),
  torch.zeros((batch, slices, 8), dtype=torch.int32, device=device))
 return _VFLAT_WORK[key]


def _flat_verify(data, cfg, out, slices):
 device, batch = data["qkv"].device, cfg["batch"]
 po, ml, tickets = _vflat_work(device, batch, cfg["q_len"], slices)
 _VSLIDE.flat_verify(data["qkv"], data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], out.device),
 data["k_cache"], data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
 cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, slices, po, ml, tickets)
 return out

def _slide_verify(data, cfg):
 batch, length = cfg["batch"], cfg["q_len"]
 qkv = data["qkv"]
 out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=qkv.device)
 if batch == 1:
  launch, idx = (_STREAM.slide_verify_head, HVT_IDX) if VERIFY1_HEAD else (_STREAM.slide_decode, VT_BASE + VT_IDX)
  if WG_VERIFY1 is not None:
   launch, idx = _STREAM.slide_wg_run, WG_VERIFY1
  launch(qkv, data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], qkv.device), data["k_cache"],
  data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
  cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, idx)
  return out
 if batch in VFLAT_CONFIGS:
  return _flat_verify(data, cfg, out, VFLAT_CONFIGS[batch])
 c, stages, pw = _ring_cfg(batch) if batch > 1 else (HEAD_CFG[0], -1, HEAD_CFG[1])
 _VSLIDE.set_ring_policy(RING_POLICY.get(batch, 0))
 _VSLIDE.slide_verify(qkv, data["seq_lens"], data["page_table"], _inv_freq(cfg["rope_theta"], qkv.device),
 data["k_cache"], data["v_cache"], data["cache_loc"], data["k_scale"], data["v_scale"], out,
 cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, c, stages, pw, VQSPLIT)
 return out


FULLC_SRC = ((_SET_PDL_BLOCK + r"""__device__ __forceinline__ void mma_e4m3(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
""") + _LDSM4_BLOCK + r"""INST(1, 4) INST(1, 8) INST(1, 16) INST(8, 4) INST(8, 8) INST(8, 16)
""" + _FENCE_ASYNC_BLOCK + (r"""#define VQF_QSF 5.4730064863875f
__device__ __forceinline__ float vqf_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void vqf_split4(const float* x, float mul, uint32_t& hi, uint32_t& lo) {
const float a0 = vqf_bf16(x[0] * mul * VQF_QSF), a1 = vqf_bf16(x[1] * mul * VQF_QSF);
const float a2 = vqf_bf16(x[2] * mul * VQF_QSF), a3 = vqf_bf16(x[3] * mul * VQF_QSF);
hi = f2_to_e4m3x2(a0, a1) | (f2_to_e4m3x2(a2, a3) << 16);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = f2_to_e4m3x2(a0 - h01.x, a1 - h01.y) | (f2_to_e4m3x2(a2 - h23.x, a3 - h23.y) << 16);
}
#define D1F_QSF 5.4730064863875f
__device__ __forceinline__ void d1f_split4(const float* x, float f, uint32_t& hi, uint32_t& lo) {
float v[4];
#pragma unroll
for (int k = 0; k < 4; k++) v[k] = __bfloat162float(__float2bfloat16_rn(x[k] * f));
hi = f2_to_e4m3x2(v[0], v[1]) | (f2_to_e4m3x2(v[2], v[3]) << 16);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = f2_to_e4m3x2((v[0] - h01.x) * 16.f, (v[1] - h01.y) * 16.f) | (f2_to_e4m3x2((v[2] - h23.x) * 16.f, (v[3] - h23.y) * 16.f) << 16);
}
__device__ __forceinline__ void qkx(float* s, uint32_t q_lo, uint32_t ql_lo, uint32_t k_lo) {
wg_fence();
wgmma_e4m3(s, desc(q_lo), desc(k_lo), 0);
wgmma_e4m3(s, desc(q_lo + 2), desc(k_lo + 2), 1);
wgmma_e4m3(s, desc(ql_lo), desc(k_lo), 1);
wgmma_e4m3(s, desc(ql_lo + 2), desc(k_lo + 2), 1);
wg_commit();
}
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
struct FShape {
static constexpr bool M63_DIRECT_GLOBAL = L == 8 && C == 2 && NMAX == 640 && LOOP == 4 && (PUSH == 1 || PUSH == 3);
static constexpr bool QX = L == 8 && C == 2 && NMAX == 640;
static constexpr bool QX1 = L == 1 && LOOP == 2;
static constexpr int ROWS = L * 16;
static constexpr int TILE = L == 1 ? 32 : 64;
static constexpr int NROW = NMAX;
static constexpr int NS = L == 1 && (LA == 3 || LA == 4 || (LA == 5 || LA == 6)) ? 5 : 4;
static constexpr int NTH = L == 1 ? NS * 64 : 512;
static constexpr int MINB = L == 1 && NMAX <= 384 ? 2 : 1;
static constexpr int SRC = C;
static constexpr int RECV = ROWS;
static constexpr int VH = L == 1 ? 0 : LOOP == 0 ? 4 * 8192 : 4 * 2 * TCL8_VT;
static constexpr bool OVL = 2 * NROW * 128 + (QX || QX1 ? 2 : 1) * ROWS * 64 + 544 + RECV * 264 + 1024 + VH > (MINB == 2 ? 113 : 226) * 1024;
static constexpr int OFF_V = NROW * 128;
static constexpr int OFF_Q = 2 * NROW * 128;
static constexpr int OFF_QL = OFF_Q + ROWS * 64;
static constexpr int OFF_MX = OFF_QL + (QX || QX1 ? ROWS * 64 : 0);
static constexpr int OFF_BAR = OFF_MX + 2 * NS * 16 * 4;
static constexpr int OFF_RO = OVL ? 0 : OFF_BAR + 16;
static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
static constexpr int END = OVL ? OFF_BAR + 16 : OFF_RML + RECV * 8;
static constexpr int OFF_VH = (END + 1023) / 1024 * 1024;
static constexpr bool TRICKLE = L == 8 && LA > 0 && LA < 100;
static constexpr int NT0 = L == 8 && LA > 0 ? (LA < 100 ? LA : LA - 100) : 1 << 20;
static constexpr int OFF_PG = OFF_VH + VH;
static constexpr int RAW_BYTES = L == 1 && (LA == 5 || LA == 6) ? NS * 16 * 64 * 4 : 0;
static constexpr int SMEM = RAW_BYTES + OFF_PG + (L == 1 ? NROW * 4 : 0) + (TRICKLE ? 128 * ((NROW / 64 + 1) / 2) * 4 : 0);
static constexpr int OFF_ST = 72 * 1024;
static_assert(L == 1 || (OFF_ST + 2 * 128 * 68 * 4 + 2 * 128 * 8 <= OFF_Q && (!OVL || OFF_RML + RECV * 8 <= OFF_ST)),
"staging overlaps");
static_assert(!OVL || OFF_RML + RECV * 8 <= OFF_V, "receive buffers exceed the K rows");
static constexpr int OFF_BML = OFF_RO + ROWS * 128;
static constexpr int OFF_X = OFF_ST;
static_assert(LA != 6 || (L == 1 && C == 2), "local bypass requires decode C2");
static constexpr int RBYTES = L == 1 && LA == 6 ? (RECV / 2) * 264 : L == 8 && PUSH ? ROWS * 136 : RECV * 264;
static_assert(L == 1 || !PUSH || (OFF_BML + ROWS * 8 <= OFF_X && OFF_X + 256 * 36 * 4 <= OFF_Q && ROWS * 136 <= VH),
"bulk push buffers overlap");
static_assert(SMEM <= 232448, "shared memory");
static constexpr bool H16 = L == 8;
};
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA, int FIXED_G = 0>
__global__ void __launch_bounds__(FShape<L, C, NMAX, LOOP, PUSH, LA>::NTH, FShape<L, C, NMAX, LOOP, PUSH, LA>::MINB) full_cluster_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int64_t* __restrict__ cache_loc,
const float* __restrict__ ksp, const float* __restrict__ vsp, float* __restrict__ po, float2* __restrict__ pml,
float qk_scale, int runtime_G, int P) {
const int G = FIXED_G ? FIXED_G : runtime_G;
using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
constexpr int ROWS = S::ROWS, RPR = ROWS / C, NROW = S::NROW, TILE = S::TILE, NTH = S::NTH, SRC = S::SRC;
constexpr int JOBS = ROWS + 4 * L;
constexpr int JIT = (JOBS + NTH / 8 - 1) / (NTH / 8);
constexpr int GIT = (RPR + NTH / 16 - 1) / (NTH / 16);
constexpr int NTU = L == 1 ? (NROW / 32 + S::NS - 1) / S::NS : (NROW / 64 + 1) / 2;
constexpr int PGU = 4 * NTU;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Ks = smem;
uint8_t* Vs = smem + S::OFF_V;
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
float* Sl = Mx + S::NS * 16;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int b = FIXED_G ? 0 : blockIdx.x / G, gi = blockIdx.x - b * G;
const int rank = gi % C, cl = gi / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
if constexpr (L == 8) { G5S(0) }
const int h = L == 1 ? warp & 1 : (tid >> 7) & 1;
const int s = L == 1 ? warp >> 1 : tid >> 8;
const int pt8 = L == 1 ? tid & 63 : tid & 255;
const int lr8 = L == 1 ? (pt8 >> 3) : (tid & 127) >> 2;
const int c0 = gi * P;
const int* pt = page_table + (int64_t)b * pts + c0;
const int pmax = min(P, pts - c0);
int pg[PGU];
#pragma unroll
for (int k = 0; k < NTU; k++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int row = L == 1 ? 32 * (s + S::NS * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * (e & 1);
pg[4 * k + e] = (L == 1 || e < 2) && row < pmax ? __ldg(pt + row) : 0;
}
const int seq = __ldg(seq_lens + b);
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
uint4 raw[JIT];
int64_t loc[JIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + NTH / 8 * it;
int tok, col;
if (job < ROWS) { tok = job >> 4; col = (job & 15) * 64; }
else if (job < ROWS + 2 * L) { tok = (job - ROWS) >> 1; col = 1024 + ((job - ROWS) & 1) * 64; }
else { tok = (job - ROWS - 2 * L) >> 1; col = 1152 + ((job - ROWS - 2 * L) & 1) * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < JOBS) {
if constexpr (L == 1) raw[it] = __ldcg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
else raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + part);
if (job >= ROWS) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
if constexpr (!S::M63_DIRECT_GLOBAL) {
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RBYTES));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
const int n_c = max(0, min(P, seq - c0));
const bool last = FIXED_G == 132 ? (seq >= c0 && (seq < c0 + P || gi == G - 1)) : gi == min(seq / P, G - 1);
const int n = n_c + (last ? L : 0);
const int chunk = L == 1 ? pt8 & 7 : 4 * h + (tid & 3);
auto issue8 = [&](const int k, const int p0, const int p1) {
#pragma unroll
for (int e = 0; e < 2; e++) {
const int row = 64 * (s + 2 * k) + lr8 + 32 * e;
if (row < n_c) {
const int64_t src = (int64_t)(e ? p1 : p0) * 128 + chunk * 16;
const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
};
if constexpr (L == 8 && LA > 0) {
#pragma unroll
for (int k = 0; k < NTU && k < S::NT0; k++) {
issue8(k, pg[4 * k], pg[4 * k + 1]);
asm volatile("cp.async.commit_group;\n" ::);
}
if constexpr (S::TRICKLE) {
int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
if (chunk == 0) {
#pragma unroll
for (int k = S::NT0; k < NTU; k++) {
PG[64 * (s + 2 * k) + lr8] = pg[4 * k];
PG[64 * (s + 2 * k) + lr8 + 32] = pg[4 * k + 1];
}
}
}
} else {
#pragma unroll
for (int k = 0; k < NTU; k++) {
if constexpr (L == 1) { if (k >= 1) continue; }
#pragma unroll
for (int e = 0; e < (L == 1 ? 4 : 2); e++) {
const int row = L == 1 ? 32 * (s + S::NS * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * e;
if (row < n_c) {
const int64_t src = (int64_t)pg[4 * k + e] * 128 + chunk * 16;
const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
asm volatile("cp.async.commit_group;\n" ::);
}
}
if constexpr (L == 1) {
if (chunk == 0) {
int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
#pragma unroll
for (int k = 1; k < NTU; ++k)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = 32 * (s + S::NS * k) + (pt8 >> 3) + 8 * e;
if (row < NROW) PG[row] = pg[4*k+e];
}
}
}
for (int i = tid; i < (((n + TILE - 1) & ~(TILE - 1)) - n) * 8; i += NTH) {
const int row = n + (i >> 3);
*reinterpret_cast<uint4*>(Ks + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(Vs + row * 128 + (i & 7) * 16) = make_uint4(0, 0, 0, 0);
}
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
const int njobs = last ? JOBS : ROWS;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = (tid >> 3) + NTH / 8 * it;
float x[8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
const bool is_v = job >= ROWS + 2 * L;
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
if (job >= njobs) continue;
int tok;
if (job < ROWS) tok = job >> 4;
else if (!is_v) tok = (job - ROWS) >> 1;
else tok = (job - ROWS - 2 * L) >> 1;
const float mul = is_v ? vinv : rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) * (job < ROWS ? 1.0f : kinv);
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
if (job < ROWS) {
if constexpr (S::QX1) {
uint2 qh, ql;
d1f_split4(x, mul * D1F_QSF, qh.x, ql.x);
d1f_split4(x + 4, mul * D1F_QSF, qh.y, ql.y);
const int qo = job * 64 + ((part * 8) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((job & 7) << 3) : 0));
*reinterpret_cast<uint2*>(Qs + qo) = qh;
*reinterpret_cast<uint2*>(Qs + (S::OFF_QL - S::OFF_Q) + qo) = ql;
}
else if constexpr (L == 1) *reinterpret_cast<uint2*>(Qs + job * 64 + ((part * 8) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((job & 7) << 3) : 0))) = q8;
else if constexpr (S::QX) {
uint2 qh, ql;
vqf_split4(x, mul, qh.x, ql.x);
vqf_split4(x + 4, mul, qh.y, ql.y);
const int qo = swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8);
*reinterpret_cast<uint2*>(Qs + qo) = qh;
*reinterpret_cast<uint2*>(Qs + (S::OFF_QL - S::OFF_Q) + qo) = ql;
}
else *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
} else {
const int hh = (job - ROWS) & 1;
uint8_t* cache = is_v ? vc : kc;
uint8_t* rows = is_v ? Vs : Ks;
*reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
*reinterpret_cast<uint2*>(rows + swz(n_c + tok, hh * 64 + part * 8)) = q8;
}
}
if constexpr (L == 8 && LOOP != 0) {
const uint32_t vt = sbase + S::OFF_VH + (tid >> 7) * 2 * TCL8_VT + 4096 + 4 * (tid & 127);
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt), "r"(0x38383838u) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt + TCL8_VT), "r"(0x38383838u) : "memory");
}
if constexpr (L == 8) fence_async();
__syncthreads();
if constexpr (L == 8) { G5S(1) }
if constexpr (L == 8 && LA > 100) {
#pragma unroll
for (int k = S::NT0; k < NTU; k++) {
issue8(k, pg[4 * k], pg[4 * k + 1]);
asm volatile("cp.async.commit_group;\n" ::);
}
}
if constexpr (L == 1) {
constexpr bool F8 = LOOP == 2;
constexpr float F8_PS = 6.f;
const float scale = qk_scale * ksc / (S::QX1 ? D1F_QSF : 1.f);
const int R0 = h * 8 + g;
uint32_t qf[4][4];
uint32_t qa[2][4];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
#pragma unroll
for (int kc = 0; kc < 4; kc++) {
const uint32_t w0 = q0[(kc * 4 + t) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R0 & 7) << 1) : 0)];
if constexpr (F8) {
qa[kc >> 1][(kc & 1) * 2] = w0;
qa[kc >> 1][(kc & 1) * 2 + 1] = S::QX1 ? q0[(S::OFF_QL - S::OFF_Q) / 4 + ((kc * 4 + t) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R0 & 7) << 1) : 0))] : 0u;
} else {
qf[kc][0] = e4m3x2_to_h2(w0);
qf[kc][1] = 0u;
qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
qf[kc][3] = 0u;
}
""" + _FULL_CLUSTER_KERNEL_BODY_4 + r"""if constexpr (F8) {
mma_e4m3(sc[nt], qa[0], kq[nt][0], kq[nt][1]);
mma_e4m3(sc[nt], qa[1], kq[nt][2], kq[nt][3]);
if constexpr (S::QX1) {
sc[nt][0] = fmaf(sc[nt][2], 0.0625f, sc[nt][0]);
sc[nt][1] = fmaf(sc[nt][3], 0.0625f, sc[nt][1]);
}
} else {
#pragma unroll
for (int kc = 0; kc < 4; kc++)
mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
}
}
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
float v = sc[nt][e];
if constexpr (decltype(masked)::value) {
v = kr + nt * 8 + 2 * t + e < n ? v : -INFINITY;
sc[nt][e] = v;
}
mx = fmaxf(mx, v);
}
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
const float mnew = fmaxf(m, mx * scale);
const float alpha = exp2f(m - mnew);
m = mnew;
float sum = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const float pe = exp2f(fmaf(sc[nt][e], scale, (F8 ? F8_PS : 0.f) - mnew));
sc[nt][e] = pe;
sum += pe;
}
l = l * alpha + sum;
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int par = 0; par < 2; par++) {
o[c][par][0] *= alpha;
o[c][par][1] *= alpha;
}
if constexpr (F8) {
const uint32_t pa[4] = {f2_to_e4m3x2(sc[0][0], sc[0][1]) | (f2_to_e4m3x2(sc[1][0], sc[1][1]) << 16), 0u,
f2_to_e4m3x2(sc[2][0], sc[2][1]) | (f2_to_e4m3x2(sc[3][0], sc[3][1]) << 16), 0u};
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int par = 0; par < 2; par++) {
const uint32_t sel = par ? 0x7531u : 0x6420u;
const uint32_t* v0 = vq[c >> 1];
const uint32_t* v1 = vq[2 + (c >> 1)];
mma_e4m3(o[c][par], pa, __byte_perm(v0[(c & 1) * 2], v0[(c & 1) * 2 + 1], sel),
__byte_perm(v1[(c & 1) * 2], v1[(c & 1) * 2 + 1], sel));
}
} else {
#pragma unroll
for (int ks = 0; ks < 2; ks++) {
const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), 0u,
pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]), 0u};
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
for (int par = 0; par < 2; par++) {
const uint32_t sel = par ? 0x31u : 0x20u;
mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
}
}
}
}
};
if constexpr (LA == 1 || LA == 3 || LA == 4 || (LA == 5 || LA == 6)) {
const uint32_t su = __shfl_sync(~0u, (uint32_t)s, 0);
const uint32_t nu = __shfl_sync(~0u, (uint32_t)n, 0);
int irow = 32 * (s + S::NS) + (pt8 >> 3);
uint32_t idst = sbase + irow * 128 + ((chunk ^ (irow & 7)) << 4);
uint32_t ipg = sbase + S::OFF_PG + irow * 4;
const uint8_t *kcc, *vcc;
asm volatile("mov.b64 %0, %1;" : "=l"(kcc) : "l"(kc + chunk * 16));
asm volatile("mov.b64 %0, %1;" : "=l"(vcc) : "l"(vc + chunk * 16));
#pragma unroll 1
for (uint32_t k = 0; k < NTU; k++) {
const uint32_t kr = 32 * (su + S::NS * k);
if (kr >= nu) break;
if (k + 1 < NTU) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
if (irow + 8 * e < n_c) {
int pg0;
asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg0) : "r"(ipg + 32 * e));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(idst + 1024 * e), "l"(kcc + (int64_t)pg0 * 128));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(idst + S::OFF_V + 1024 * e), "l"(vcc + (int64_t)pg0 * 128));
}
}
}
irow += S::NS * 32; idst += S::NS * 4096; ipg += S::NS * 128;
asm volatile("cp.async.commit_group;");
cp_wait<1>();
named_sync(1 + s, 64);
if (kr + 32 <= nu) step(kr, std::false_type{});
else step(kr, std::true_type{});
}
} else {
#pragma unroll 1
for (int k = 0; k < NTU; k++) {
const int kr = 32 * (s + S::NS * k);
if (kr >= n) break;
const int kn = k + 1;
if (kn < NTU) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = 32 * (s + S::NS * kn) + (pt8 >> 3) + 8 * e;
if (row < n_c) {
const int64_t src = (int64_t)reinterpret_cast<const int*>(smem + S::OFF_PG)[row] * 128 + chunk * 16;
const uint32_t off = row * 128 + ((chunk ^ (row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
}
asm volatile("cp.async.commit_group;");
cp_wait<1>();
named_sync(1 + s, 64);
if (kr + 32 <= n) step(kr, std::false_type{});
else step(kr, std::true_type{});
}
}
l += __shfl_xor_sync(0xffffffffu, l, 1);
l += __shfl_xor_sync(0xffffffffu, l, 2);
if constexpr ((LA == 5 || LA == 6)) {
float* Sb = reinterpret_cast<float*>(smem + S::SMEM - S::RAW_BYTES);
if (t == 0) { Mx[s * 16 + R0] = m; Sl[s * 16 + R0] = l; }
#pragma unroll
for (int c = 0; c < 4; ++c)
*reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + ((16 * c + 4 * t) ^ ((R0 & 1) << 4))) =
make_float4(o[c][0][0], o[c][1][0], o[c][0][1], o[c][1][1]);
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (tid < 256) {
const int R = tid >> 4, q = tid & 15;
float mm[S::NS], ll[S::NS];
float4 vals[S::NS];
#pragma unroll
for (int z = 0; z < S::NS; ++z) {
mm[z] = Mx[z * 16 + R]; ll[z] = Sl[z * 16 + R];
vals[z] = *reinterpret_cast<const float4*>(Sb + (z * 16 + R) * 64 + ((4 * q) ^ ((R & 1) << 4)));
}
float M = -INFINITY;
#pragma unroll
for (int z = 0; z < S::NS; ++z) M = fmaxf(M, mm[z]);
float4 acc = make_float4(0.f,0.f,0.f,0.f);
float den = 0.f;
#pragma unroll
for (int z = 0; z < S::NS; ++z) {
const float w = exp2f(mm[z] - M);
den += w * ll[z];
acc.x += w * vals[z].x; acc.y += w * vals[z].y;
acc.z += w * vals[z].z; acc.w += w * vals[z].w;
}
const int owner = R % C, rec = (R / C) * SRC + rank;
const uint32_t rbar = mapa(bar, owner);
if constexpr (LA == 6) {
if (owner != rank) {
push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), acc, rbar);
if (q == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, den, rbar);
}
__syncwarp();
if (owner == rank) {
asm volatile("{ .reg .pred p; LOCAL_WAIT_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra LOCAL_WAIT_%=; }" :: "r"(bar) : "memory");
const int peer_rec = (R / C) * SRC + (1 - rank);
const float2 ml = Rml[peer_rec];
const float4 v = *reinterpret_cast<const float4*>(Ro + peer_rec * 64 + 4 * q);
const float common = fmaxf(M, ml.x);
const float own_w = exp2f(M-common), peer_w = exp2f(ml.x-common);
acc.x = own_w*acc.x + peer_w*v.x; acc.y = own_w*acc.y + peer_w*v.y;
acc.z = own_w*acc.z + peer_w*v.z; acc.w = own_w*acc.w + peer_w*v.w;
const int64_t row = ((int64_t)b * (G / C) + cl) * ROWS + R;
*reinterpret_cast<float4*>(po + row * 64 + 4 * q) = acc;
if (q == 0) pml[row] = make_float2(common, own_w*den + peer_w*ml.y);
}
} else {
push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), acc, rbar);
if (q == 0) push2(mapa(sbase + S::OFF_RML + rec * 8, owner), M, den, rbar);
}
}
if constexpr (LA == 6) return;
} else {
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
float* Sb = reinterpret_cast<float*>(Ks);
if (t == 0) Mx[s * 16 + R0] = m;
__syncthreads();
float M = -INFINITY;
#pragma unroll
for (int si = 0; si < S::NS; ++si) M = fmaxf(M, Mx[si * 16 + R0]);
const float f = exp2f(m - M);
#pragma unroll
for (int c = 0; c < 4; c++)
*reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + ((16 * c + 4 * t) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R0 & 1) << 4) : 0))) =
make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
if (t == 0) Sl[s * 16 + R0] = l * f;
__syncthreads();
if (tid < 256) {
const int R = tid >> 4, q = tid & 15;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int sl = 0; sl < S::NS; sl++) {
const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + ((4 * q) ^ ((LA == 4 || (LA == 5 || LA == 6)) ? ((R & 1) << 4) : 0)));
a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}
const int owner = R % C, rec = (R / C) * SRC + rank;
const uint32_t rbar = mapa(bar, owner);
push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
if (q == 0) {
float Mr = -INFINITY, ltotal = 0.f;
#pragma unroll
for (int si = 0; si < S::NS; ++si) { Mr = fmaxf(Mr, Mx[si * 16 + R]); ltotal += Sl[si * 16 + R]; }
push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, ltotal, rbar);
}
}
}
} else {
const int wg = tid >> 7, w = (tid >> 5) & 3;
const float sl = qk_scale * ksc / (S::QX ? VQF_QSF : 1.f);
const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
const uint32_t ql_lo = desc_lo(sbase + S::OFF_QL + h * 64);
""" + _FULL_CLUSTER_KERNEL_BODY_3 + r"""if constexpr (S::QX) qkx(sacc, q_lo, ql_lo, k_lo + i * 512);
else qk(sacc, q_lo, k_lo + i * 512);
v_to_f16(vt, sbase + S::OFF_V + i * 8192, h, tid & 127);
fence_async();
named_sync(3 + wg, 128);
wg_wait<0>();
const int kr = 64 * i;
if constexpr (decltype(masked)::value) {
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e;
if (!(idx < n && c0 + idx <= seq + 2 * w + k)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
softmax_f16x2(sacc, p, nb, has, l, o, sl, first || decltype(masked)::value);
pv(o, p, v_lo);
wg_wait<0>();
};
#pragma unroll 1
for (int k = 0; k < NTU; ++k) {
const int i = s + 2 * k, kr = 64 * i;
if (kr >= n) break;
land(k);
if (kr + 64 <= n && c0 + kr + 63 <= seq) tile(i, std::false_type{}, k == 0);
else tile(i, std::true_type{}, k == 0);
ntiles++;
}
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
lsum[k] = lk;
}
} else {
#pragma unroll
for (int i = 0; i < 36; ++i) o[i] = 0.f;
const int ntl = (n + 63) >> 6;
ntiles = ntl > s ? (ntl - s + 1) >> 1 : 0;
auto mask = [&](float* sc, const int k) {
const int kr = 64 * (s + 2 * k);
const bool mk = !(kr + 64 <= n && c0 + kr + 63 <= seq);
if (mk) {
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e;
if (!(idx < n && c0 + idx <= seq + 2 * w + kk)) sc[4 * g8 + 2 * kk + e] = -INFINITY;
}
}
return mk;
};
auto kd = [&](const int k) { return k_lo + (s + 2 * k) * 512; };
auto vr = [&](const int k) { return sbase + S::OFF_V + (s + 2 * k) * 8192; };
if constexpr (LOOP == 4) {
static_assert(S::TRICKLE, "LOOP 4 is the trickle-issue loop");
const uint32_t su = __shfl_sync(~0u, s, 0), hu = __shfl_sync(~0u, h, 0), wu = __shfl_sync(~0u, w, 0);
const uint32_t sb = __shfl_sync(~0u, sbase, 0), unt = __shfl_sync(~0u, ntiles, 0);
const int kmask = __shfl_sync(~0u, max(0, ((min(n, seq - c0 + 1) >> 6) - (int)su + 1) >> 1), 0);
const uint32_t uql = desc_lo(sb + S::OFF_QL + hu * 64);
const uint32_t uq = desc_lo(sb + S::OFF_Q + hu * 64), vtb = sb + S::OFF_VH + (2 * su + hu) * 2 * TCL8_VT;
const uint32_t ul = ((vtb & 0x3FFFF) >> 4) | (8u << 16), wbar = 3 + 2 * su + hu, lbar = 7 + 2 * su + hu;
uint32_t uk = desc_lo(sb + hu * 64) + su * 512;
const int mi = lane >> 3, j = lane >> 2, key = 16 * wu + 8 * (mi & 1) + (lane & 7);
uint32_t vsrc = sb + S::OFF_V + su * 8192 + key * 128 + (((4 * hu + (mi >> 1)) ^ (lane & 7)) << 4);
const uint32_t doff = vtb + (((4 * (j >> 2) + wu) << 7) | (((2 * j) & 7) << 4) | (4 * t));
auto vtr = [&](const uint32_t dst) {
#pragma unroll
for (int c = 0; c < 4; c += 2) {
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(c ? vsrc ^ 32u : vsrc));
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024), "r"(prmt(r0, r1, 0x6420)) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024 + 16), "r"(prmt(r0, r1, 0x7531)) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024 + 1024), "r"(prmt(r2, r3, 0x6420)) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(dst + c * 1024 + 1040), "r"(prmt(r2, r3, 0x7531)) : "memory");
}
};
int irow = 64 * (int)su + lr8 + 128 * LA;
uint32_t idst = sb + irow * 128 + ((chunk ^ (lr8 & 7)) << 4), ipg = sb + S::OFF_PG + irow * 4;
const uint8_t *kcc, *vcc;
asm volatile("mov.b64 %0, %1;" : "=l"(kcc) : "l"(kc + chunk * 16));
asm volatile("mov.b64 %0, %1;" : "=l"(vcc) : "l"(vc + chunk * 16));
auto land_u = [&](const uint32_t kn) {
if (kn < NTU) {
#pragma unroll
for (int e = 0; e < 2; ++e) {
if (irow + 32 * e < n_c) {
int pg0;
asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg0) : "r"(ipg + 128 * e));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(idst + 4096 * e), "l"(kcc + (int64_t)pg0 * 128));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(idst + 4096 * e + S::OFF_V), "l"(vcc + (int64_t)pg0 * 128));
}
}
}
irow += 128;
idst += 16384;
ipg += 512;
asm volatile("cp.async.commit_group;\n" ::);
cp_wait<LA>();
fence_async();
named_sync(lbar, 128);
};
if (unt != 0) {
float s0[32], has[2] = {0.f, 0.f};
uint32_t p[8];
land_u(LA);
G5S(2) G5C(8)
if constexpr (S::QX) qkx(s0, uq, uql, uk);
else qk(s0, uq, uk);
vtr(doff);
wg_wait<0>();
#pragma unroll 1
for (uint32_t k = 0; k < unt; ++k) {
const bool m = (int)k >= kmask;
if (m) {
const int kr = 64 * ((int)su + 2 * (int)k);
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e;
if (!(idx < n && c0 + idx <= seq + 2 * (int)wu + kk)) s0[4 * g8 + 2 * kk + e] = -INFINITY;
}
}
softmax_fp8(s0, p, nb, has, o, sl, k == 0 || m, false, 0, 0, 0, 0, 2 * (lane & 3));
fence_async();
named_sync(wbar, 128);
pv_fp8_lo(o, p, ul + (k & 1) * (TCL8_VT >> 4));
if (k + 1 < unt) {
land_u(k + 1 + LA);
uk += 1024;
vsrc += 16384;
if constexpr (S::QX) qkx(s0, uq, uql, uk);
else qk(s0, uq, uk);
""" + _FULL_CLUSTER_KERNEL_BODY_2 + r"""} else if constexpr (PUSH == 3) {
static_assert(2*TCL8_VT == 9*128*8);
float2* X = reinterpret_cast<float2*>(smem + S::OFF_VH + wg*2*TCL8_VT);
const int u = tid & 127;
named_sync(3 + wg, 128);
if (s == 0) {
#pragma unroll
for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j+2],o[4*j+3]);
X[128*8+u]=make_float2(lsum[1]>0.f ? -nb[1] : -1e30f,lsum[1]);
} else {
#pragma unroll
for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j],o[4*j+1]);
X[128*8+u]=make_float2(lsum[0]>0.f ? -nb[0] : -1e30f,lsum[0]);
}
named_sync(12+h,256);
const float2* Y = reinterpret_cast<const float2*>(smem+S::OFF_VH+(wg^2)*2*TCL8_VT);
float2 peer[9];
#pragma unroll
for(int j=0;j<9;++j) peer[j]=Y[128*j+u];
auto publish = [&](auto owned) {
constexpr int K = decltype(owned)::value;
const float own_m=lsum[K]>0.f ? -nb[K] : -1e30f;
const float m0=K==0 ? own_m : peer[8].x;
const float m1=K==0 ? peer[8].x : own_m;
const float l0=K==0 ? lsum[K] : peer[8].y;
const float l1=K==0 ? peer[8].y : lsum[K];
const float M=fmaxf(m0,m1);
float f0=exp2f(m0-M),f1=exp2f(m1-M);
const float lc=l0*f0+l1*f1;
const float inv=lc>0.f ? 1.f/lc : 0.f;
f0*=inv;f1*=inv;
uint32_t packed[8];
#pragma unroll
for(int j=0;j<8;++j) {
const float x0=K==0 ? o[4*j+2*K] : peer[j].x;
const float y0=K==0 ? o[4*j+2*K+1] : peer[j].y;
const float x1=K==0 ? peer[j].x : o[4*j+2*K];
const float y1=K==0 ? peer[j].y : o[4*j+2*K+1];
packed[j]=pack_f16x2(x0*f0+x1*f1,y0*f0+y1*f1);
}
const int R=(2*w+K)*16+h*8+g;
const int64_t global_row=((int64_t)b*G+gi)*ROWS+R;
#pragma unroll
for(int base=0;base<8;base+=4) {
if(G!=128) {
#pragma unroll
for(int j=0;j<4;j+=2) {
const uint32_t v=(t&1)?packed[base+j]:packed[base+j+1];
const uint32_t other=__shfl_xor_sync(0xffffffffu,v,1);
if(t&1)packed[base+j]=other;else packed[base+j+1]=other;
}
#pragma unroll
for(int j=0;j<2;++j) {
const uint32_t v=(t&2)?packed[base+j]:packed[base+j+2];
const uint32_t other=__shfl_xor_sync(0xffffffffu,v,2);
if(t&2)packed[base+j]=other;else packed[base+j+2]=other;
}
}
uint8_t* dst=reinterpret_cast<uint8_t*>(po)+global_row*256+16*(base+t);
asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst),
"r"(packed[base]),"r"(packed[base+1]),"r"(packed[base+2]),"r"(packed[base+3]):"memory");
}
if(t==0)pml[global_row]=make_float2(M,lc);
};
if(s==0)publish(std::integral_constant<int,0>{});
else publish(std::integral_constant<int,1>{});
} else {
__syncthreads();
if constexpr (!S::M63_DIRECT_GLOBAL)
asm volatile("barrier.cluster.wait.aligned;\nbarrier.cluster.arrive.release.aligned;\n" ::: "memory");
float4* X = reinterpret_cast<float4*>(smem + S::OFF_X) + (tid & 255);
if (s == 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) X[256 * j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
X[256 * 8] = make_float4(lsum[0] > 0.f ? -nb[0] : -1e30f, lsum[0], lsum[1] > 0.f ? -nb[1] : -1e30f, lsum[1]);
}
__syncthreads();
if constexpr (C == 2 && NMAX == 640 && LOOP == 4 && PUSH == 1) {
G5S(10)
uint32_t packed[2][8];
float row_max[2], row_sum[2];
if (s == 0) {
const float4 ml1 = X[256 * 8];
const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
float f0[2], f1[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
const float M = fmaxf(m0, m1[k]);
f0[k] = exp2f(m0 - M);
f1[k] = exp2f(m1[k] - M);
const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
const float inv = lc > 0.f ? 1.f / lc : 0.f;
f0[k] *= inv;
f1[k] *= inv;
row_max[k] = M;
row_sum[k] = lc;
}
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float4 x = X[256 * j];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
packed[k][j] = pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k],
o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
}
}
}
G5S(11)
G5S(12)
if (s == 0) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int R = (2 * w + k) * 16 + h * 8 + g;
const int64_t global_row = ((int64_t)b * G + gi) * ROWS + R;
#pragma unroll
for (int base = 0; base < 8; base += 4) {
if (G != 128) {
#pragma unroll
for (int j = 0; j < 4; j += 2) {
const uint32_t v = (t & 1) ? packed[k][base + j] : packed[k][base + j + 1];
const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 1);
if (t & 1) packed[k][base + j] = other;
else packed[k][base + j + 1] = other;
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t v = (t & 2) ? packed[k][base + j] : packed[k][base + j + 2];
const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 2);
if (t & 2) packed[k][base + j] = other;
else packed[k][base + j + 2] = other;
}
}
uint8_t* dst = reinterpret_cast<uint8_t*>(po) + global_row * 256 + 16 * (base + t);
asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
:: "l"(dst), "r"(packed[k][base]), "r"(packed[k][base + 1]),
"r"(packed[k][base + 2]), "r"(packed[k][base + 3]) : "memory");
}
if (t == 0) pml[global_row] = make_float2(row_max[k], row_sum[k]);
}
}
G5S(13)
} else {
if (s == 0) {
const float4 ml1 = X[256 * 8];
const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
float f0[2], f1[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
const float M = fmaxf(m0, m1[k]);
f0[k] = exp2f(m0 - M);
f1[k] = exp2f(m1[k] - M);
const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
const float inv = lc > 0.f ? 1.f / lc : 0.f;
f0[k] *= inv;
f1[k] *= inv;
const int R = (2 * w + k) * 16 + h * 8 + g;
if (t == 0) reinterpret_cast<float2*>(smem + S::OFF_VH + ROWS * 128)[(R % C) * RPR + R / C] = make_float2(M, lc);
}
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float4 x = X[256 * j];
""") + _FULL_CLUSTER_KERNEL_BODY + r"""template <int L, int C, int NMAX, int LOOP, int PUSH, int LA, int FIXED_G = 0>
cudaLaunchConfig_t full_config(int grid, cudaLaunchAttribute* attr) {
using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
auto kern = full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA, FIXED_G>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(S::NTH, 1, 1);
cfg.dynamicSmemBytes = S::SMEM;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
add_cpol(cfg, attr);
return cfg;
}
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA, int FIXED_G>
void launch_full_impl(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
int batch, int G, int P, cudaStream_t stream) {
cudaLaunchAttribute attr[3];
cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA, FIXED_G>(batch * G, attr);
cfg.stream = stream;
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA, FIXED_G>, (const __nv_bfloat16*)qkv, seq_lens,
page_table, pts, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, po,
(float2*)pml, qk_scale, G, P);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("full_cluster launch failed: ") + cudaGetErrorString(err));
}
}
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
int batch, int G, int P, cudaStream_t stream) {
#define O16_FULL(FG) launch_full_impl<L,C,NMAX,LOOP,PUSH,LA,FG>(qkv,seq_lens,page_table,pts,kc,vc,cache_loc,ksp,vsp,po,pml,qk_scale,batch,G,P,stream)
if constexpr (L == 1 && C == 2 && NMAX == 608 && LA == 6) {
if (batch == 1 && G == 132) { O16_FULL(132); return; }
}
if constexpr (L == 8 && C == 2 && NMAX == 640 && PUSH == 3) {
if (batch == 1 && G == 128) { O16_FULL(128); return; }
}
O16_FULL(0);
#undef O16_FULL
}
""" + _OCCUPANCY_FULL_BLOCK + (r"""template <int NG, int PER>
__global__ void __launch_bounds__(NG * 16) full_merge_terminal128_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
int runtime_L, int runtime_ncl) {
constexpr int L=8,ncl=128;
""" + _FULL_MERGE_TERMINAL128_KERNEL_BODY + r"""float2 ml[8];
uint2 o[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
const int c = pg + 16 * i;
const int64_t r = ((int64_t)(b * 128 + c) * 8 + j) * 16 + head;
ml[i] = pml[r];
o[i] = *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q);
}
float M = -1e30f;
#pragma unroll
for (int i = 0; i < 8; ++i) M = fmaxf(M, ml[i].x);
float ls = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < 8; ++i) {
""" + _LAUNCH_MERGE_BLOCK + r"""auto kern = L == 8 && ncl == 128 && tokens == 8 ? full_merge_terminal128_kernel<16, PER> : full_merge_kernel<NG, PER>;
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(tokens * 16, 1, 1);
cfg.blockDim = dim3(L == 8 && ncl == 128 && tokens == 8 ? 256 : NG * 16, 1, 1);
cfg.stream = stream;
cfg.attrs = attr;
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 1;
if (hog) {
static bool configured[2] = {false, false};
const int which = L == 8 && ncl == 128 && tokens == 8;
if (!configured[which]) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
configured[which] = true;
}
cfg.dynamicSmemBytes = 120 * 1024;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)po, (const float2*)pml,
(const __nv_bfloat16*)qkv, vsp, (__nv_bfloat16*)out, eps, L, ncl);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("full_merge launch failed: ") + cudaGetErrorString(err));
}
}
template <int L, int NCL, int NTH>
__global__ void __launch_bounds__(NTH) m85_final_merge(const float* __restrict__ pof, const float2* __restrict__ pml,
const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out) {
constexpr int NG = NTH / 16, PER = (NCL + NG - 1) / NG, ncl = NCL;
constexpr float eps = 1e-5f;
const uint8_t* po = reinterpret_cast<const uint8_t*>(pof);
__shared__ float So[NG][64];
__shared__ float2 Sml[NG];
const int tok = blockIdx.x >> 4, head = blockIdx.x & 15, b = tok / L, j = tok - b * L;
const int tid = threadIdx.x, q = tid & 15, pg = tid >> 4;
G5M(0)
#ifdef G5STAMP
if (threadIdx.x == 0) { int sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); g5_mg[blockIdx.x * 4 + 3] = sm_; }
#endif
const uint2 graw = __ldg(reinterpret_cast<const uint2*>(qkv + (int64_t)tok * 2304 + 1280 + head * 64) + q);
const float vs = __ldg(vsp);
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
G5M(1)
float M = -1e30f, ls = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
for (int c0 = 0; c0 < ncl; c0 += NG * PER) {
float2 ml[PER];
uint2 o[PER];
float4 fo[PER];
#pragma unroll
for (int i = 0; i < PER; i++) {
const int c = c0 + pg + NG * i;
const int64_t r = ((int64_t)(b * ncl + c) * L + j) * 16 + head;
ml[i] = c < ncl ? pml[r] : make_float2(-1e30f, 0.f);
if constexpr (L == 8) o[i] = c < ncl ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0u, 0u);
else fo[i] = c < ncl ? *reinterpret_cast<const float4*>(po + r * 256 + 16 * q) : make_float4(0.f,0.f,0.f,0.f);
}
float Mn = M;
#pragma unroll
for (int i = 0; i < PER; i++) Mn = fmaxf(Mn, ml[i].x);
const float sc = exp2f(M - Mn);
M = Mn;
ls *= sc;
a.x *= sc; a.y *= sc; a.z *= sc; a.w *= sc;
#pragma unroll
for (int i = 0; i < PER; i++) {
const float w = exp2f(ml[i].x - M);
ls += w * ml[i].y;
if constexpr (L == 8) {
const float wl = w * ml[i].y;
const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&o[i].x));
const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&o[i].y));
a.x += wl * x.x; a.y += wl * x.y; a.z += wl * y.x; a.w += wl * y.y;
} else {
a.x += w * fo[i].x; a.y += w * fo[i].y; a.z += w * fo[i].z; a.w += w * fo[i].w;
}
""" + _FULL_MERGE_KERNEL_BODY + r"""template <>
__global__ __launch_bounds__(256) void m85_final_merge<1,66,32>(const float* __restrict__ po,
const float2* __restrict__ pml, const __nv_bfloat16* __restrict__ qkv,
const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out) {
const int tid=threadIdx.x, q=tid&15, pg=tid>>4, R=blockIdx.x;
__shared__ float values[16][64];
__shared__ float2 meta[16];
G5M(0)
const int d=tid&31;
const uint32_t raw=__ldg(reinterpret_cast<const uint32_t*>(qkv+1280+R*64)+d);
const float vs=__ldg(vsp);
float2 gates=make_float2(0.f,0.f);
if(tid<32) {
float2 g=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
gates.x=1.f/(1.f+exp2f(-g.x*1.4426950408889634f));
gates.y=1.f/(1.f+exp2f(-g.y*1.4426950408889634f));
}
asm volatile(""::"f"(gates.x),"f"(gates.y):"memory");
asm volatile("griddepcontrol.wait;":::"memory");
asm volatile("griddepcontrol.launch_dependents;":::"memory");
G5M(1)
float2 ml[5]; float4 v[5];
#pragma unroll
for(int i=0;i<5;++i) {
const int c=pg+16*i;
ml[i]=c<66?pml[c*16+R]:make_float2(-1e30f,0.f);
v[i]=c<66?*reinterpret_cast<const float4*>(po+(c*16+R)*64+4*q):make_float4(0.f,0.f,0.f,0.f);
}
G5M(3)
float m=-1e30f;
#pragma unroll
for(int i=0;i<5;++i)m=fmaxf(m,ml[i].x);
float l=0.f;float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int i=0;i<5;++i) {
const float w=exp2f(ml[i].x-m);
l+=w*ml[i].y;
a.x+=w*v[i].x;a.y+=w*v[i].y;a.z+=w*v[i].z;a.w+=w*v[i].w;
}
G5M(4)
*reinterpret_cast<float4*>(&values[pg][4*q])=a;
if(q==0)meta[pg]=make_float2(m,l);
__syncthreads();
G5M(5)
if(tid>=32)return;
float M=-1e30f;
#pragma unroll
for(int g=0;g<16;++g)M=fmaxf(M,meta[g].x);
float den=0.f;float2 b=make_float2(0.f,0.f);
#pragma unroll
for(int g=0;g<16;++g) {
const float w=exp2f(meta[g].x-M);
const float2 x=*reinterpret_cast<const float2*>(&values[g][2*tid]);
den+=w*meta[g].y;b.x+=w*x.x;b.y+=w*x.y;
}
G5M(6)
float ss=b.x*b.x+b.y*b.y;
#pragma unroll
for(int k=1;k<32;k<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,k);
const float inv_scale=den/vs;
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f*(inv_scale*inv_scale));
G5M(7)
const __nv_bfloat162 y=__floats2bfloat162_rn(b.x*rn*gates.x,b.y*rn*gates.y);
*reinterpret_cast<uint32_t*>(out+R*64+2*tid)=*reinterpret_cast<const uint32_t*>(&y);
G5M(2)
}
template <int L, int NCL, int NTH>
void m85_launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, cudaStream_t stream) {
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(L * 16, 1, 1);
cfg.blockDim = dim3(L == 1 && NCL == 66 ? 256 : NTH, 1, 1);
cfg.stream = stream;
cfg.attrs = attr;
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 1;
if constexpr (true) {
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(m85_final_merge<L, NCL, NTH>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
configured = true;
}
cfg.dynamicSmemBytes = 120 * 1024;
}
const cudaError_t err = cudaLaunchKernelEx(&cfg, m85_final_merge<L, NCL, NTH>, po,
reinterpret_cast<const float2*>(pml), reinterpret_cast<const __nv_bfloat16*>(qkv), vsp,
reinterpret_cast<__nv_bfloat16*>(out));
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("m66 merge launch failed: ") + cudaGetErrorString(err));
}
}
template void m85_launch_merge<1,66,32>(const float*, const float*, const void*, const float*, void*, cudaStream_t);
template void m85_launch_merge<8,64,128>(const float*, const float*, const void*, const float*, void*, cudaStream_t);
#define MINST(NG, PER) template void launch_merge<NG, PER>(const float*, const float*, const void*, const float*, void*, \
float, int, int, int, bool, cudaStream_t);
MINST(8, 9)
#define FINST(L, C, N, LP, PU, LA) template void launch_full<L, C, N, LP, PU, LA>(const void*, const int*, const int*, int, \
void*, void*, const int64_t*, const float*, const float*, float*, float*, float, int, int, int, cudaStream_t); \
template int occupancy_full<L, C, N, LP, PU, LA>();
FINSTANCES
}
"""))
TCL8_SRC = (r"""
constexpr int TCL8_VT = 4608;
TC_VERIFY_TILE_BLOCK
__device__ __forceinline__ void vt_e4m3_warp(uint32_t vs, uint32_t vt, int h, int w, int lane) {
const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
const int key = 16 * w + 8 * (mi & 1) + ri;
#pragma unroll
for (int c = 0; c < 4; c += 2) {
const int chunk = c + (mi >> 1);
const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
for (int cc = 0; cc < 2; ++cc) {
const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
const int d = 16 * (c + cc) + 2 * j;
const uint32_t dst = vt + (((d >> 3) * 4 + w) << 7) + ((d & 7) << 4) + 4 * t;
""" + _TCL8_RUN_BLOCK).replace("TC_VERIFY_TILE_BLOCK", TC_VERIFY_TILE)

FULL_CFG = {1: (2, 608, 0, 0, 0), 8: (8, 704, 4, 1, 1)}
FULL_D1_LOOP = 2
FULL_POL = {1: 0, 8: 0}
FULL_V1_POL = 0
FULL_V1 = (2, 640, 4, 3, 1, 128, 208)
FULL_MERGE = {1: 1, 8: 208}
FULL_LA = [1]

FULLC_CPP = (r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
namespace g101f {
template <int L, int NCL, int NTH>
void m85_launch_merge(const float*, const float*, const void*, const float*, void*, cudaStream_t);
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
int batch, int G, int P, cudaStream_t stream);
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full();
template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
int ncl, int tokens, bool hog, cudaStream_t stream);
}
""" + _FULL_CLUSTER_BLOCK + r"""double eps, int64_t q_len, int64_t ncl, int64_t ng2) {
const int64_t ng = ng2 % 100;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
const int tokens = out.size(0) * out.size(1);
if (ng2 == 400) {
if (q_len == 1 && ncl == 66) g101f::m85_launch_merge<1,66,32>(po.data_ptr<float>(), pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), stream);
else if (q_len == 8 && ncl == 64) g101f::m85_launch_merge<8,64,128>(po.data_ptr<float>(), pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), stream);
else throw std::runtime_error("unexpected m66 merge shape");
return;
}
#define MCALL(NG, PER) if (ng == NG) { g101f::launch_merge<NG, PER>(po.data_ptr<float>(), \
pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), (float)eps, (int)q_len, \
(int)ncl, tokens, ng2 >= 200, stream); return; }
MCALL(8, 9)
throw std::runtime_error("no full_merge instance");
}
int64_t full_occupancy(int64_t q_len, int64_t cluster, int64_t nmax, int64_t loop, int64_t push, int64_t la) {
#define OCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) \
return g101f::occupancy_full<L, C, N, LP, PU, LA>();
OCALLS
throw std::runtime_error("no full_cluster instance");
}
""")

def _fullc_module():
 insts = [(1,) + FULL_CFG[1], (1, 2, 608, 0, 0, 6), (1, 2, 608, FULL_D1_LOOP, 0, 6)] + [(8, 8, 704, 4, 1, la) for la in FULL_LA] + [(8,) + FULL_V1[:5]]
 src = (FULLC_SRC.replace("TCL8_BLOCK", TCL8_SRC)
 .replace("FINSTANCES", " ".join(f"FINST{i}" for i in insts))
 .replace("{QREGS}", "{" + ", ".join(f"%{i}" for i in range(32)) + "}")
 .replace("QCONS", ", ".join(f'"+f"(d[{i}])' for i in range(32)))
 .replace("{OREGS}", "{" + ", ".join(f"%{i}" for i in range(36)) + "}")
 .replace("OCONS", ", ".join(f'"+f"(d[{i}])' for i in range(36))))
 cpp = (FULLC_CPP.replace("FCALLS", " ".join(f"FCALL{i}" for i in insts))
 .replace("OCALLS", " ".join(f"OCALL{i}" for i in insts)) + "\nvoid set_pdl(bool on);\nvoid set_cpol(int64_t p);\n")
 return _unit(
 name="okc_attention_fullc_v61x",
 cpp_sources=[cpp],
 cuda_sources=[src],
 functions=["full_cluster", "full_merge", "full_occupancy", "set_pdl", "set_cpol"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )


@triton.jit
def _full_merge(po, pml, qkv, v_scale_ptr, out, eps, L: tl.constexpr, NCL: tl.constexpr, NCP: tl.constexpr):
 tok = tl.program_id(0)
 head = tl.program_id(1)
 b = tok // L
 j = tok % L
 d = tl.arange(0, 64)
 gate = tl.load(qkv + tok.to(tl.int64) * QKV_WIDTH + 1280 + head * 64 + d).to(tl.float32)
 v_scale = tl.load(v_scale_ptr)
 tl.extra.cuda.gdc_wait()
 tl.extra.cuda.gdc_launch_dependents()
 c = tl.arange(0, NCP)
 ok = c < NCL
 row = (b * NCL + c) * (L * 16) + j * 16 + head
 m = tl.load(pml + row * 2, mask=ok, other=float("-inf"))
 l = tl.load(pml + row * 2 + 1, mask=ok, other=0.0)
 o = tl.load(po + row.to(tl.int64)[:, None] * 64 + d[None, :], mask=ok[:, None], other=0.0)
 w = tl.exp2(m - tl.max(m, 0))
 a = tl.sum(w[:, None] * o, 0) * (v_scale / tl.sum(w * l, 0))
 y = a * tl.rsqrt(tl.sum(a * a, 0) / 64 + eps) * tl.sigmoid(gate)
 tl.store(out + tok.to(tl.int64) * 1024 + head * 64 + d, y.to(tl.bfloat16))


def _full_grid(pts, length, c, nmax):
 return c * triton.cdiv(triton.cdiv(pts, nmax - length), c)



def _full_cluster(data, cfg):
 batch, length = cfg["batch"], cfg["q_len"]
 c, nmax, lp, pu, la, gmin, mw = FULL_V1 if length == 8 and batch == 1 else FULL_CFG[length] + (0, FULL_MERGE[length])
 if batch == 1 and length == 1:
  la, lp = 6, FULL_D1_LOOP
 qkv, page_table = data["qkv"], data["page_table"]
 device = qkv.device
 grid = max(gmin, _full_grid(page_table.shape[1], length, c, nmax))
 direct_global = (batch == 1 and length == 8
 and (c, nmax, lp) == (2, 640, 4) and pu in (1, 3))
 ncl = grid if direct_global else grid // c
 _FULLC.set_cpol(FULL_V1_POL if length == 8 and batch == 1 else FULL_POL[length])
 po = torch.empty((batch, ncl, length * 16, 64), dtype=torch.float32, device=device)
 pml = torch.empty((batch, ncl, length * 16, 2), dtype=torch.float32, device=device)
 _FULLC.full_cluster(qkv, data["seq_lens"], page_table, data["k_cache"], data["v_cache"], data["cache_loc"],
 data["k_scale"], data["v_scale"], po, pml, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
 length, c, nmax, lp, pu, la, grid, triton.cdiv(page_table.shape[1] - length, grid))
 out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=device)
 if batch == 1 and ncl == (66 if length == 1 else 64):
  mw = 400
 if mw > 100:
  _FULLC.full_merge(po, pml, qkv, data["v_scale"], out, RMS_EPS, length, ncl, mw)
 else:
  _full_merge[(batch * length, 16)](po, pml, qkv, data["v_scale"], out, RMS_EPS, L=length, NCL=ncl,
  NCP=triton.next_power_of_2(ncl), num_warps=mw, launch_pdl=True)
 return out


DKERNEL = r"""
template<int PW,int HINT,bool CLAMP=false>
__device__ __forceinline__ void o24_page_direct(int* pages,const int* pt,int tb,int end,int lane,int pw,uint64_t pol) {
#pragma unroll
for(int jj=0;jj<16/PW;++jj) {
const int raw_tk=tb+(lane>>3)+16*pw+4*jj;
const int tk=CLAMP?min(raw_tk,end-1):raw_tk;
pages[jj]=-1;
if(CLAMP || tk<end) {
if constexpr(HINT>=2) asm("ld.global.nc.L2::cache_hint.s32 %0,[%1],%2;":"=r"(pages[jj]):"l"(pt+tk),"l"(pol));
else pages[jj]=__ldg(pt+tk);
}
}
}
template<int PW,int HINT,bool CLAMP=false>
__device__ __forceinline__ void o24_tile_direct(uint32_t st,const uint8_t* K,const uint8_t* V,const int* pages,int lane,int pw,uint32_t full,uint64_t pol) {
const uint64_t kb=reinterpret_cast<uint64_t>(K)+(lane&7)*16;
const uint64_t delta=reinterpret_cast<uint64_t>(V)-reinterpret_cast<uint64_t>(K);
const int r0=(lane>>3)+16*pw;
const uint32_t dst0=st+r0*128+(((lane&7)^(r0&7))<<4);
#pragma unroll
for(int jj=0;jj<16/PW;++jj) {
const bool ok=CLAMP || pages[jj]>=0;
const uint32_t row=uint32_t(CLAMP?pages[jj]:max(pages[jj],0));
uint64_t kp,vp;
asm("mad.wide.u32 %0,%1,128,%2;":"=l"(kp):"r"(row),"l"(kb));
asm("add.u64 %0,%1,%2;":"=l"(vp):"l"(kp),"l"(delta));
const int r=r0+4*jj;
const uint32_t dst=st+r*128+(((lane&7)^(r&7))<<4);
if constexpr(HINT) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"::"r"(dst),"l"(kp),"r"(ok?16:0),"l"(pol):"memory");
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0],[%1],16,%2,%3;"::"r"(dst+8192),"l"(vp),"r"(ok?16:0),"l"(pol):"memory");
} else {
asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dst),"l"(kp),"r"(ok?16:0):"memory");
asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(dst+8192),"l"(vp),"r"(ok?16:0):"memory");
}
}
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(full):"memory");
}
#include <type_traits>
template <int HINT = 0>
__device__ __forceinline__ void o24_write_partial(const float* o, const float* nb, const float* l, float vscale,
float* OP, float* LSE, int64_t rowbase, uint32_t red, int h,
int warp, int lane, bool f8 = false, uint64_t pol = 0) {
float ls[2];
#pragma unroll
for (int e = 0; e < 2; ++e) {
ls[e] = l[e];
ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 4);
ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 8);
ls[e] += __shfl_xor_sync(0xffffffff, ls[e], 16);
}
if (lane < 4) asm volatile("st.shared.v2.f32 [%0],{%1,%2};" :: "r"(red+(warp*8+2*lane)*4), "f"(ls[0]), "f"(ls[1]) : "memory");
named_sync(1 + h, 128);
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int c = 2 * (lane & 3) + e;
float v0,v1,v2,v3;
asm volatile("ld.shared.f32 %0,[%4]; ld.shared.f32 %1,[%4+32]; ld.shared.f32 %2,[%4+64]; ld.shared.f32 %3,[%4+96];" : "=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3) : "r"(red+c*4) : "memory");
const float lt = v0+v1+v2+v3;
const int64_t row = rowbase + h * 8 + c;
const float inv = vscale / lt;
if (f8) {
st_f32x2<HINT>(OP + row * 64 + warp * 16 + 2 * (lane >> 2), o[e] * inv, o[2 + e] * inv, pol);
} else {
const int d = warp * 16 + (lane >> 2);
OP[row * 64 + d] = o[e] * inv;
OP[row * 64 + d + 8] = o[2 + e] * inv;
}
if (warp == 0 && lane < 4) st_f32<HINT>(LSE + row, log2f(lt) - nb[e], pol);
}
}__device__ __forceinline__ void o24_store_pt8(uint32_t pt, const float* p, int warp, int lane) {
const int g = lane >> 2;
const uint32_t x = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[0], p[1]), __NV_SATFINITE, __NV_E4M3) |
((uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p[2], p[3]), __NV_SATFINITE, __NV_E4M3) << 16);
const uint32_t y = __shfl_xor_sync(0xffffffffu, x, 4);
uint32_t w;
if (g & 1) asm("prmt.b32 %0, %1, %2, 0x7351;" : "=r"(w) : "r"(y), "r"(x));
else asm("prmt.b32 %0, %1, %2, 0x6240;" : "=r"(w) : "r"(x), "r"(y));
const int c = 2 * (lane & 3) + (g & 1), sb = 16 * warp + 4 * (g >> 1);
asm volatile("st.shared.u32 [%0], %1;" :: "r"(pt + c * 128 + (((sb >> 4) ^ c) << 4) + (sb & 15)), "r"(w) : "memory");
}
template <bool FIRST, bool MASK>
__device__ __forceinline__ bool o24_softmax(const float* s, float* p, float* nb, float* l, float* o, float sl,
bool force, int lim, int tbase, uint32_t pt, uint32_t red, int h,
int warp, int lane) {
float x[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
x[i] = fmaf(s[i], sl, nb[i & 1]);
if (MASK && tbase + warp * 16 + (lane >> 2) + 8 * (i >> 1) > lim) x[i] = -CUDART_INF_F;
p[i] = exp2f(x[i]);
}
o24_store_pt8(pt, p, warp, lane);
fence_async();
float mx[2] = {fmaxf(x[0],x[2]),fmaxf(x[1],x[3])};
const bool slow = bar_red_or(1 + h, FIRST || fmaxf(mx[0],mx[1]) > 8.f);
if (slow) {
#pragma unroll
for (int e = 0; e < 2; ++e) {
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 4));
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 8));
mx[e] = fmaxf(mx[e], __shfl_xor_sync(0xffffffff, mx[e], 16));
}
if (lane < 4) asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(red + (warp*8+2*lane)*4), "f"(mx[0]), "f"(mx[1]) : "memory");
named_sync(1 + h, 128);
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int c = 2 * (lane & 3) + e;
float v0,v1,v2,v3;
asm volatile("ld.shared.f32 %0,[%4]; ld.shared.f32 %1,[%4+32]; ld.shared.f32 %2,[%4+64]; ld.shared.f32 %3,[%4+96];" : "=f"(v0),"=f"(v1),"=f"(v2),"=f"(v3) : "r"(red+c*4) : "memory");
float m = fmaxf(fmaxf(v0,v1),fmaxf(v2,v3));
const float sh = PSHIFT;
const float d = FIRST ? m - sh : (m > 8.f ? m - sh : 0.f);
const float alpha = exp2f(-d);
nb[e] -= d;
l[e] *= alpha;
o[e] *= alpha; o[2 + e] *= alpha;
x[e] -= d; x[2 + e] -= d;
p[e] = exp2f(x[e]);
p[2 + e] = exp2f(x[2 + e]);
}
o24_store_pt8(pt, p, warp, lane);
fence_async();
named_sync(1 + h, 128);
}
l[0] += p[0] + p[2];
l[1] += p[1] + p[3];
return slow;
}
__device__ __forceinline__ void o24_pv(float* o,const uint32_t* a,uint64_t pd) {
wg_fence();wgmma_e4m3_n8_rs(o,a,pd);wgmma_e4m3_n8_rs(o,a+4,pd+2);wg_commit();
}
static bool g_pdl = false;
void set_pdl(bool on) { g_pdl = on; }
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
constexpr int STAGE_BYTES = 16384;
constexpr int MAXSEG = 64;
template <int STAGES, bool F8, int MINB>
constexpr int dsmem_bytes() {
constexpr int n = STAGES * STAGE_BYTES + 2048 + (F8 ? 0 : 4 * 8192) + 4 * 1024 + 256 + 2 * STAGES * 8 +
6 * (MAXSEG + 1) * 4 + 1024;
return MINB == 2 && n < 233472 / 3 ? 233472 / 3 : n;
}
template <int THREADS, int MINB>
constexpr int max_regs() { return (65536 / (MINB * THREADS) / 8 * 8) > 248 ? 248 : (65536 / (MINB * THREADS) / 8 * 8); }
__device__ __forceinline__ int warp_incl_scan(int x, int lane) {
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
int y = __shfl_up_sync(0xffffffff, x, o);
if (lane >= o) x += y;
}
return x;
}
#define QSFD 5.4730064863875f
__device__ __forceinline__ float bqd_bf16(float x){return __bfloat162float(__float2bfloat16_rn(x));}
__device__ __forceinline__ uint32_t bqd_e4(float a,float b){return(uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a,b),__NV_SATFINITE,__NV_E4M3);}
__device__ __forceinline__ float2 bqd_f2(uint32_t x){return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x,__NV_E4M3)));}
__device__ __forceinline__ void o24_qkx(float* s,uint64_t kd,uint64_t qd){
wg_fence();wgmma_e4m3_n8(s,kd,qd,0);wgmma_e4m3_n8(s,kd+2,qd+2,1);wgmma_e4m3_n8(s,kd,qd+64,1);wgmma_e4m3_n8(s,kd+2,qd+66,1);wg_commit();
}
__device__ __forceinline__ void qk_swapabx(float* s,uint32_t k,uint32_t q){
wg_fence();wgmma_e4m3_n8(s,desc(k),desc(q),0);wgmma_e4m3_n8(s,desc(k+2),desc(q+2),1);wgmma_e4m3_n8(s,desc(k),desc(q+64),1);wgmma_e4m3_n8(s,desc(k+2),desc(q+66),1);wg_commit();
}
template <bool F8, int STAGES, int MINB, int PW, int DIAG, bool P1, int HINT, bool CLAMP=false>
__global__ void __launch_bounds__(256 + 32 * PW) __maxnreg__((P1 ? 72 : max_regs<256 + 32 * PW, MINB>())) tcsw_sk_decode(
const __nv_bfloat16* __restrict__ QKV, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
const int* __restrict__ PT, const int* __restrict__ ORIGINAL_PT, const int* __restrict__ SEQ, const float* __restrict__ KS, const float* __restrict__ VS,
float* __restrict__ OP, float* __restrict__ LSE, float qk_scale, float eps, int pt_stride, int batch, int page, int range_pad) {
const int P = P1 ? 1 : page;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
uint8_t* ring = smem;
uint8_t* qtile = smem + STAGES * STAGE_BYTES;
uint8_t* vbuf = qtile + 2048;
uint8_t* ptbuf = vbuf + (F8 ? 0 : 4 * 8192);
float* redbuf = reinterpret_cast<float*>(ptbuf + 4 * 1024);
uint64_t* full = reinterpret_cast<uint64_t*>(redbuf + 64);
uint64_t* empty = full + STAGES;
int* seg_b = reinterpret_cast<int*>(empty + STAGES);
int* seg_lo = seg_b + MAXSEG + 1;
int* seg_hi = seg_lo + MAXSEG + 1;
int* seg_t0 = seg_hi + MAXSEG + 1;
int* seg_row = seg_t0 + MAXSEG + 1;
int* seg_n = seg_row + MAXSEG + 1;
if (threadIdx.x >= 256 && batch <= 16) {
const int64_t n = (int64_t)batch * pt_stride, per = (n + gridDim.x - 1) / gridDim.x;
const int64_t s0 = (int64_t)blockIdx.x * per, s1 = min(n, s0 + per);
const uintptr_t a1 = reinterpret_cast<uintptr_t>(ORIGINAL_PT + s1);
for (uintptr_t a = (reinterpret_cast<uintptr_t>(ORIGINAL_PT + s0) & ~uintptr_t(127)) + 128 * (threadIdx.x - 256); a < a1; a += 128 * 32 * PW)
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
if (threadIdx.x < 32) {
const int lane = threadIdx.x;
const int G = gridDim.x, g = blockIdx.x;
int n0 = lane < batch ? SEQ[lane] : 0, n1 = lane + 32 < batch ? SEQ[lane + 32] : 0;
const int p0 = n0 + (lane < batch ? range_pad : 0), p1 = n1 + (lane + 32 < batch ? range_pad : 0);
int i0 = warp_incl_scan(p0, lane);
const int t0 = __shfl_sync(0xffffffff, i0, 31);
int i1 = warp_incl_scan(p1, lane) + t0;
const int total = __shfl_sync(0xffffffff, i1, 31);
const int w = max(((total + G - 1) / G + 63) / 64 * 64, 64);
const int lo = g * w, hi = min(lo + w, total);
int s0 = max(lo, i0 - p0) - (i0 - p0), e0 = min(hi, i0 - p0 + n0) - (i0 - p0);
int s1 = max(lo, i1 - p1) - (i1 - p1), e1 = min(hi, i1 - p1 + n1) - (i1 - p1);
const bool v0 = e0 > s0, v1 = e1 > s1;
const unsigned m0 = __ballot_sync(0xffffffff, v0), m1 = __ballot_sync(0xffffffff, v1);
const unsigned lt = (1u << lane) - 1;
int k0 = __popc(m0 & lt), k1 = __popc(m0) + __popc(m1 & lt);
int c0 = v0 ? (e0 - s0 + 63) >> 6 : 0, c1 = v1 ? (e1 - s1 + 63) >> 6 : 0;
int x0 = warp_incl_scan(c0, lane);
const int tt0 = __shfl_sync(0xffffffff, x0, 31);
int x1 = warp_incl_scan(c1, lane) + tt0;
if (v0) { seg_b[k0] = lane; seg_lo[k0] = s0; seg_hi[k0] = e0; seg_t0[k0] = x0 - c0; seg_row[k0] = g + lane; }
if (v1) { seg_b[k1] = lane + 32; seg_lo[k1] = s1; seg_hi[k1] = e1; seg_t0[k1] = x1 - c1; seg_row[k1] = g + lane + 32; }
if (lane == 31) {
const int ns = __popc(m0) + __popc(m1);
seg_t0[ns] = x1;
seg_n[0] = ns;
}
if (lane == 0)
for (int i = 0; i < STAGES; ++i) { mbar_init(&full[i], 32 * PW); mbar_init(&empty[i], F8 ? 8 : 2); }
}
__syncthreads();
const int nseg = seg_n[0];
if (nseg == 0) {
asm volatile("griddepcontrol.wait;" ::: "memory");
return;
}
const int ntiles = seg_t0[nseg];
if (threadIdx.x >= 256) {
const int lane = threadIdx.x & 31, pw = (threadIdx.x - 256) >> 5;
const uint64_t pol = policy_first();
int kc = 0;
const int ptt = threadIdx.x - 256;
auto pf_span = [&](const int* p0, int n) {
const uintptr_t a1 = reinterpret_cast<uintptr_t>(p0 + n);
for (uintptr_t a = (reinterpret_cast<uintptr_t>(p0) & ~uintptr_t(127)) + 128 * ptt; a < a1; a += 128 * 32 * PW)
asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
};
auto run_phase = [&](int begin, int stop, const int* table) {
auto fetch = [&](int i, int* pages, int& tb) {
if (i >= stop) {
if constexpr(P1 && PW==4) {
#pragma unroll
for(int j=0;j<4;++j) pages[j]=-1;
} else pages[0]=pages[1]=-1;
tb = 0;
return;
}
while (i >= seg_t0[kc + 1]) ++kc;
tb = seg_lo[kc] + 64 * (i - seg_t0[kc]);
if constexpr(P1 && PW==4) o24_page_direct<PW,HINT,CLAMP>(pages,table+(int64_t)seg_b[kc]*pt_stride,tb,seg_hi[kc],lane,pw,pol);
else page_load_h<HINT>(pages, table + (int64_t)seg_b[kc] * pt_stride, tb, seg_hi[kc], P, lane, pol);
};
auto produce = [&](int i, const int* pages, int tb) {
mbar_wait(&empty[i % STAGES], ((i / STAGES) & 1) ^ 1);
if (DIAG == 2 && i >= STAGES) mbar_arrive(&full[i % STAGES]);
else if constexpr(P1 && PW==4) o24_tile_direct<PW,HINT,CLAMP>(smem_u32(ring)+(i%STAGES)*STAGE_BYTES,K,V,pages,lane,pw,smem_u32(&full[i%STAGES]),pol);
else tile_load_h<PW, HINT>(ring + (i % STAGES) * STAGE_BYTES, K, V, pages, lane, pw, tb, P, &full[i % STAGES], pol);
};
int ra[P1&&PW==4?4:2], rb[P1&&PW==4?4:2], rc[P1&&PW==4?4:2], ta, tb, tc;
fetch(begin, ra, ta);
fetch(begin + 1, rb, tb);
for (int i = begin; i < stop; i += 3) {
fetch(i + 2, rc, tc);
produce(i, ra, ta);
if (i + 1 >= stop) break;
fetch(i + 3, ra, ta);
produce(i + 1, rb, tb);
if (i + 2 >= stop) break;
fetch(i + 4, rb, tb);
produce(i + 2, rc, tc);
}
};
if (P1 && (batch == 16 || batch == 32)) {
const int head = min(ntiles, batch==16 ? 24 : 22);
run_phase(0, head, ORIGINAL_PT);
asm volatile("griddepcontrol.wait;" ::: "memory");
for (int k = 0; k < (batch <= 16 ? nseg : 0); ++k) {
if (seg_t0[k + 1] <= head) continue;
const int lo = seg_lo[k] + 64 * max(0, head - seg_t0[k]);
pf_span(PT + (int64_t)seg_b[k] * pt_stride + lo, seg_hi[k] - lo);
}
run_phase(head, ntiles, PT);
} else {
run_phase(0, ntiles, PT);
}
asm volatile("cp.async.wait_all;" ::: "memory");
return;
}
const int h = __shfl_sync(0xffffffff, threadIdx.x >> 7, 0), t = threadIdx.x & 127, warp = t >> 5, lane = t & 31;
const float sl = qk_scale * KS[0] * 1.4426950408889634f / QSFD;
const float vscale = VS[0];
float o[4], sacc[4] = {0.f, 0.f, 0.f, 0.f}, p[4], nb[2], l[2];
float* red = redbuf + 32 * h;
const uint32_t ring_s = smem_u32(ring), vt0 = smem_u32(vbuf) + h * 16384, pt0 = smem_u32(ptbuf) + h * 2048;
const uint32_t q_lo = desc_lo(smem_u32(qtile) + h * 64), k_lo = desc_lo(ring_s + h * 64);
const int qr = t >> 4, qc = t & 15;
using o24_index = typename std::conditional<P1,unsigned,int>::type;
o24_index i = 0;
const uint64_t qd=desc(q_lo),kd=desc(k_lo),pd=desc(desc_lo(pt0));
const uint32_t red_s=smem_u32(red);
if (!(P1 && (batch == 16 || batch == 32))) asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
for (int k = 0; k < nseg; ++k) {
const int b=__shfl_sync(0xffffffff,seg_b[k],0),lo=__shfl_sync(0xffffffff,seg_lo[k],0),hi=__shfl_sync(0xffffffff,seg_hi[k],0),nt=__shfl_sync(0xffffffff,seg_t0[k+1]-seg_t0[k],0);
{
const uint2 u = *reinterpret_cast<const uint2*>(QKV + (int64_t)b * 2304 + (h * 8 + qr) * 64 + qc * 4);
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
float ss = a.x * a.x + a.y * a.y + c.x * c.x + c.y * c.y;
ss += __shfl_xor_sync(0xffffffff, ss, 1);
ss += __shfl_xor_sync(0xffffffff, ss, 2);
ss += __shfl_xor_sync(0xffffffff, ss, 4);
ss += __shfl_xor_sync(0xffffffff, ss, 8);
const float inv = rsqrtf(ss / 64.f + eps);
const float b0=bqd_bf16(a.x*inv*QSFD),b1=bqd_bf16(a.y*inv*QSFD),b2=bqd_bf16(c.x*inv*QSFD),b3=bqd_bf16(c.y*inv*QSFD);
const uint32_t h01=bqd_e4(b0,b1),h23=bqd_e4(b2,b3);
const float2 r01=bqd_f2(h01),r23=bqd_f2(h23);
const int qoff=qr*128+(((4*h+(qc>>2))^qr)<<4)+(qc&3)*4;
*reinterpret_cast<uint32_t*>(qtile+qoff)=h01|(h23<<16);
*reinterpret_cast<uint32_t*>(qtile+1024+qoff)=bqd_e4(b0-r01.x,b1-r01.y)|(bqd_e4(b2-r23.x,b3-r23.y)<<16);
}
fence_async();
named_sync(1 + h, 128);
o[0] = o[1] = o[2] = o[3] = 0.f;
nb[0] = nb[1] = l[0] = l[1] = 0.f;
auto step=[&]<bool FIRST,bool MASK>(int tt) {
const int stage = __shfl_sync(0xffffffff, i % STAGES, 0);
mbar_wait(&full[stage], (i / STAGES) & 1);
if (DIAG == 1) {
__syncwarp();
if (F8 ? lane == 0 : t == 0) mbar_arrive(&empty[stage]);
++i; return;
}
const uint32_t ptb = P1 && F8 ? pt0 : pt0 + (i & 1) * 1024;
if constexpr(P1 && F8) o24_qkx(sacc,kd+stage*(STAGE_BYTES>>4),qd);
else qk_swapabx(sacc, k_lo + stage * (STAGE_BYTES >> 4), q_lo);
if constexpr (F8) {
uint32_t a[8];
vt_frag(a, ring_s + stage * STAGE_BYTES + 8192, h, warp, lane);
wg_wait<0>();
__syncwarp();
if (lane == 0) mbar_arrive(&empty[stage]);
if constexpr(P1) {
o24_softmax<FIRST,MASK>(sacc,p,nb,l,o,sl,tt==0,hi-1,lo+64*tt,ptb,red_s,h,warp,lane);
o24_pv(o,a,pd);
} else {
softmax_swapab<true,true>(sacc,p,nb,l,o,sl,tt==0,hi-1,lo+64*tt,ptb,red,h,warp,lane);
pv_swapab8(o,a,desc_lo(ptb));
}
wg_wait<0>();
} else {
const uint32_t vt = vt0 + (i & 1) * 8192;
v_to_f16(vt, ring_s + stage * STAGE_BYTES + 8192, h, t);
wg_wait<0>();
softmax_swapab<true>(sacc, p, nb, l, o, sl, tt == 0, hi - 1, lo + 64 * tt, ptb, red, h, warp, lane);
if (t == 0) mbar_arrive(&empty[stage]);
pv_swapab(o, desc_lo(vt), desc_lo(ptb));
wg_wait<0>();
}
++i;
};
if constexpr(P1 && F8) {
step.template operator()<true,true>(0);
for(int tt=1;tt<nt-1;++tt) step.template operator()<false,false>(tt);
if(nt>1) step.template operator()<false,true>(nt-1);
} else {
for (int tt = 0; tt < nt; ++tt, ++i) {
const int stage = i % STAGES;
mbar_wait(&full[stage], (i / STAGES) & 1);
if (DIAG == 1) {
__syncwarp();
if (F8 ? lane == 0 : t == 0) mbar_arrive(&empty[stage]);
continue;
}
fence_async();
const uint32_t ptb = P1 && F8 ? pt0 : pt0 + (i & 1) * 1024;
if constexpr(P1 && F8) o24_qkx(sacc,kd+stage*(STAGE_BYTES>>4),qd);
else qk_swapabx(sacc, k_lo + stage * (STAGE_BYTES >> 4), q_lo);
if constexpr (F8) {
uint32_t a[8];
vt_frag(a, ring_s + stage * STAGE_BYTES + 8192, h, warp, lane);
wg_wait<0>();
__syncwarp();
if (lane == 0) mbar_arrive(&empty[stage]);
if constexpr(P1) {
o24_softmax<false,true>(sacc,p,nb,l,o,sl,tt==0,hi-1,lo+64*tt,ptb,red_s,h,warp,lane);
o24_pv(o,a,pd);
} else {
softmax_swapab<true,true>(sacc,p,nb,l,o,sl,tt==0,hi-1,lo+64*tt,ptb,red,h,warp,lane);
pv_swapab8(o,a,desc_lo(ptb));
}
wg_wait<0>();
} else {
const uint32_t vt = vt0 + (i & 1) * 8192;
v_to_f16(vt, ring_s + stage * STAGE_BYTES + 8192, h, t);
wg_wait<0>();
softmax_swapab<true>(sacc, p, nb, l, o, sl, tt == 0, hi - 1, lo + 64 * tt, ptb, red, h, warp, lane);
if (t == 0) mbar_arrive(&empty[stage]);
pv_swapab(o, desc_lo(vt), desc_lo(ptb));
wg_wait<0>();
}
}
}
if constexpr(P1) o24_write_partial<HINT>(o, nb, l, vscale, OP, LSE, (int64_t)seg_row[k] * 16, red_s, h, warp, lane, F8, policy_last());
else write_partial_swapab<HINT>(o, nb, l, vscale, OP, LSE, (int64_t)seg_row[k] * 16, red, h, warp, lane, F8, policy_last());
}
}
template <bool F8, int STAGES, int MINB, int PW, int DIAG, bool P1, int HINT>
void dlaunch(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor original_pt, torch::Tensor seq, torch::Tensor ks,
torch::Tensor vs, torch::Tensor op, torch::Tensor lse, double qk_scale, double eps, int64_t grid,
int64_t page, int64_t range_pad) {
constexpr int SMEM = dsmem_bytes<STAGES, F8, MINB>();
auto kern = seq.size(0)==16 ? tcsw_sk_decode<F8, STAGES, MINB, PW, DIAG, P1, HINT, true> : tcsw_sk_decode<F8, STAGES, MINB, PW, DIAG, P1, HINT, false>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
if(P1 && (seq.size(0)==16 || seq.size(0)==32)) cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(256 + 32 * PW);
cfg.dynamicSmemBytes = SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = (g_pdl || (P1 && (seq.size(0) == 16 || seq.size(0) == 32))) ? 1 : 0;
cudaLaunchKernelEx(&cfg, kern,
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>()), k.data_ptr<uint8_t>(), v.data_ptr<uint8_t>(),
pt.data_ptr<int>(), original_pt.data_ptr<int>(), seq.data_ptr<int>(), ks.data_ptr<float>(), vs.data_ptr<float>(), op.data_ptr<float>(),
lse.data_ptr<float>(), (float)qk_scale, (float)eps, (int)pt.stride(0), (int)seq.size(0), (int)page, (int)range_pad);
}
template <bool F8, int STAGES, int MINB, int PW, int DIAG>
int64_t dresidency() {
constexpr int SMEM = dsmem_bytes<STAGES, F8, MINB>();
auto kern = tcsw_sk_decode<F8, STAGES, MINB, PW, DIAG, true, 0>;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
int n = 0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 256 + 32 * PW, SMEM);
return n;
}
"""


DVARIANTS = [(1, 4, 2, 4, 0)]
DVARIANT = (1, 4, 2, 4, 0)
DECODE_SK_MIN_BATCH = 8
DHINTS = (0, 1)  # L2 policy arms compiled into the extension (2 measured no better than 1)
DHINT = 1


DECODE_RANGE_PAD = 256
DECODE_FIXED_MERGE = True
DECODE_MERGE_GROUPS = {16: 2, 32: 4}

DMERGE_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#ifndef DM7STAMP
#define DM7STAMP(phase) do {} while (0)
#endif
__device__ __forceinline__ float dm7_ex2(float x) {
float y;
asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ float dm7_sum16(float x) {
const unsigned active = __activemask();
#pragma unroll
for (int k = 8; k; k >>= 1) x += __shfl_xor_sync(active, x, k, 16);
return x;
}
__device__ __forceinline__ float4 dm7_bf4(const __nv_bfloat16* p) {
uint2 raw = *reinterpret_cast<const uint2*>(p);
float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ uint32_t dm7_pack8(float4 x) {
uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(x.x, x.y), __NV_SATFINITE, __NV_E4M3);
uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(x.z, x.w), __NV_SATFINITE, __NV_E4M3);
return lo | (hi << 16);
}
__device__ __forceinline__ float4 dm7_unpack8(uint32_t x) {
__half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)x, __NV_E4M3);
__half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x >> 16), __NV_E4M3);
return make_float4(__half2float(__ushort_as_half(lo.x)), __half2float(__ushort_as_half(lo.y)),
__half2float(__ushort_as_half(hi.x)), __half2float(__ushort_as_half(hi.y)));
}
__device__ __forceinline__ float4 dm7_scale4(float4 x, float a) {
return make_float4(x.x * a, x.y * a, x.z * a, x.w * a);
}
__device__ __forceinline__ float4 dm7_load4(const float* p) {
float4 x;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(x.x), "=f"(x.y), "=f"(x.z), "=f"(x.w) : "l"(p) : "memory");
return x;
}
__device__ __forceinline__ float dm7_load1(const float* p) {
float x;
asm volatile("ld.global.f32 %0, [%1];" : "=f"(x) : "l"(p) : "memory");
return x;
}
template <int N>
__device__ __forceinline__ void dm7_fold_n(const float* pm, const float* pl, const float4* po,
float& m, float& l, float4& o) {
float nm = m;
#pragma unroll
for (int p = 0; p < N; ++p) nm = fmaxf(nm, pm[p]);
const float base = nm == -CUDART_INF_F ? 0.f : nm;
const float a = dm7_ex2(m - base);
o = dm7_scale4(o, a);
l *= a;
#pragma unroll
for (int p = 0; p < N; ++p) {
const float w = dm7_ex2(pm[p] - base);
o.x = fmaf(w, po[p].x, o.x);
o.y = fmaf(w, po[p].y, o.y);
o.z = fmaf(w, po[p].z, o.z);
o.w = fmaf(w, po[p].w, o.w);
l = fmaf(w, pl[p], l);
}
m = nm;
}
template<int BATCH, int SC, int GROUPS>
__global__ __launch_bounds__(16 * GROUPS) __maxnreg__(GROUPS == 4 ? 40 : 255) void dmerge_fixed(
const float* __restrict__ OP, const float* __restrict__ LSE, const int* __restrict__ SEQ,
const __nv_bfloat16* __restrict__ QKV, const int64_t* __restrict__ LOC,
uint8_t* __restrict__ K, uint8_t* __restrict__ V, const float* __restrict__ KS,
const float* __restrict__ VS, __nv_bfloat16* __restrict__ OUT,
float sl0, float eps, int grid, int range_pad) {
constexpr int NP = SC / GROUPS;
const int b = blockIdx.x, h = blockIdx.y;
const int group = threadIdx.x >> 4, lane = threadIdx.x & 15, dim = lane * 4;
__shared__ float4 group_o[GROUPS][16];
__shared__ float2 group_ml[GROUPS];
DM7STAMP(0);
const __nv_bfloat16* row = QKV + (int64_t)b * 2304;
const float ks = KS[0], vs = VS[0];
float4 q = dm7_bf4(row + h * 64 + dim);
float4 k = dm7_bf4(row + 1024 + (h / 8) * 64 + dim);
float4 v = dm7_bf4(row + 1152 + (h / 8) * 64 + dim);
const float4 gate = dm7_bf4(row + 1280 + h * 64 + dim);
constexpr float lg2e = 1.4426950408889634f;
float4 gate_weight = make_float4(1.f / (1.f + dm7_ex2(-gate.x * lg2e)),
1.f / (1.f + dm7_ex2(-gate.y * lg2e)),
1.f / (1.f + dm7_ex2(-gate.z * lg2e)),
1.f / (1.f + dm7_ex2(-gate.w * lg2e)));
const float qss = dm7_sum16(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
const float kss = dm7_sum16(k.x*k.x + k.y*k.y + k.z*k.z + k.w*k.w);
{
const float iq=rsqrtf(qss*(1.f/64.f)+eps)*5.4730064863875f;
q=make_float4(__bfloat162float(__float2bfloat16_rn(q.x*iq)),__bfloat162float(__float2bfloat16_rn(q.y*iq)),__bfloat162float(__float2bfloat16_rn(q.z*iq)),__bfloat162float(__float2bfloat16_rn(q.w*iq)));
}
const uint32_t kb = dm7_pack8(dm7_scale4(k, rsqrtf(kss * (1.f/64.f) + eps) / ks));
const uint32_t vb = dm7_pack8(dm7_scale4(v, 1.f / vs));
k = dm7_unpack8(kb);
v = dm7_scale4(dm7_unpack8(vb), vs);
if (group == 0 && h % 8 == 0) {
const int64_t at = LOC[b] * 128 + (h / 8) * 64 + dim;
*reinterpret_cast<uint32_t*>(K + at) = kb;
*reinterpret_cast<uint32_t*>(V + at) = vb;
}
float m = dm7_sum16(q.x*k.x + q.y*k.y + q.z*k.z + q.w*k.w) * (sl0 * ks / 5.4730064863875f);
float l = group == 0 ? 1.f : 0.f;
float4 o = group == 0 ? v : make_float4(0.f, 0.f, 0.f, 0.f);
if (group != 0) m = -CUDART_INF_F;
const unsigned active = __activemask();
int total, excl;
if constexpr (GROUPS == 1) {
int inc0 = SEQ[lane] + range_pad;
int inc1 = BATCH == 32 ? SEQ[lane + 16] + range_pad : 0;
#pragma unroll
for (int off = 1; off < 16; off <<= 1) {
const int z0 = __shfl_up_sync(active, inc0, off, 16);
const int z1 = __shfl_up_sync(active, inc1, off, 16);
if (lane >= off) { inc0 += z0; inc1 += z1; }
}
const int total0 = __shfl_sync(active, inc0, 15, 16);
total = total0 + __shfl_sync(active, inc1, 15, 16);
excl = b == 0 ? 0 : b < 16 ? __shfl_sync(active, inc0, b - 1, 16)
: b == 16 ? total0 : total0 + __shfl_sync(active, inc1, b - 17, 16);
} else {
const int wl = threadIdx.x & 31;
int inc = wl < BATCH ? SEQ[wl] + range_pad : 0;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
const int z = __shfl_up_sync(active, inc, off);
if (wl >= off) inc += z;
}
total = __shfl_sync(active, inc, 31);
excl = b == 0 ? 0 : __shfl_sync(active, inc, b - 1);
}
const int n = SEQ[b];
const int width = max((((total + grid - 1) / grid + 63) / 64) * 64, 64);
const int r0 = excl / width + b;
const int cnt = n > 0 ? (excl + n - 1) / width - excl / width + 1 : 0;
DM7STAMP(1);
asm volatile("griddepcontrol.wait;"
: "+f"(gate_weight.x), "+f"(gate_weight.y), "+f"(gate_weight.z), "+f"(gate_weight.w)
: : "memory");
DM7STAMP(2);
for (int start = 0; start < cnt; start += SC) {
float4 partial[NP];
float partial_lse[NP];
#pragma unroll
for (int p = 0; p < NP; ++p) {
const int split = start + group + p * GROUPS;
const int row_id = (r0 + split) * 16 + h;
partial_lse[p] = -CUDART_INF_F;
partial[p] = make_float4(0.f, 0.f, 0.f, 0.f);
if (split < cnt) {
partial_lse[p] = dm7_load1(LSE + row_id);
partial[p] = dm7_load4(OP + (int64_t)row_id * 64 + dim);
}
}
__syncwarp(active);
float unit[NP];
#pragma unroll
for (int p = 0; p < NP; ++p) unit[p] = 1.f;
dm7_fold_n<NP>(partial_lse, unit, partial, m, l, o);
}
DM7STAMP(3);
if constexpr (GROUPS > 1) {
group_o[group][lane] = o;
if (lane == 0) group_ml[group] = make_float2(m, l);
if constexpr (GROUPS == 2) __syncwarp(active);
else __syncthreads();
}
if (group == 0) {
if constexpr (GROUPS > 1) {
float4 po[GROUPS - 1];
float gm[GROUPS - 1], gl[GROUPS - 1];
#pragma unroll
for (int g = 1; g < GROUPS; ++g) { po[g - 1] = group_o[g][lane]; gm[g - 1] = group_ml[g].x; gl[g - 1] = group_ml[g].y; }
dm7_fold_n<GROUPS - 1>(gm, gl, po, m, l, o);
}
o = dm7_scale4(o, 1.f / l);
const float ss = dm7_sum16(o.x*o.x + o.y*o.y + o.z*o.z + o.w*o.w);
const float inv = rsqrtf(ss * (1.f/64.f) + eps);
const float4 y = make_float4(o.x * inv * gate_weight.x, o.y * inv * gate_weight.y,
o.z * inv * gate_weight.z, o.w * inv * gate_weight.w);
const __nv_bfloat162 lo = __floats2bfloat162_rn(y.x, y.y);
const __nv_bfloat162 hi = __floats2bfloat162_rn(y.z, y.w);
const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
*reinterpret_cast<uint2*>(OUT + (int64_t)b * 1024 + h * 64 + dim) = packed;
}
DM7STAMP(4);
}
void dmerge_run(torch::Tensor op, torch::Tensor lse, torch::Tensor seq, torch::Tensor qkv,
torch::Tensor loc, torch::Tensor k, torch::Tensor v, torch::Tensor ks,
torch::Tensor vs, torch::Tensor out, double sl0, double eps, int64_t grid,
int64_t range_pad, int64_t groups) {
const int batch = (int)seq.size(0);
TORCH_CHECK(batch == 16 || batch == 32, "dmerge_fixed only supports batch 16 and 32");
TORCH_CHECK(groups == 1 || groups == 2 || groups == 4, "dmerge_fixed supports 1, 2, or 4 groups");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(batch, 16);
cfg.blockDim = dim3(16 * groups);
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr = {};
attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr.val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = &attr;
cfg.numAttrs = 1;
#define DM7_LAUNCH(B, G) cudaLaunchKernelEx(&cfg, dmerge_fixed<B, B == 16 ? 20 : 12, G>, \
op.data_ptr<float>(), lse.data_ptr<float>(), seq.data_ptr<int>(), \
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), loc.data_ptr<int64_t>(), k.data_ptr<uint8_t>(), \
v.data_ptr<uint8_t>(), ks.data_ptr<float>(), vs.data_ptr<float>(), \
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)sl0, (float)eps, (int)grid, (int)range_pad)
if (batch == 16) {
if (groups == 1) DM7_LAUNCH(16, 1);
else if (groups == 2) DM7_LAUNCH(16, 2);
else DM7_LAUNCH(16, 4);
} else {
if (groups == 1) DM7_LAUNCH(32, 1);
else if (groups == 2) DM7_LAUNCH(32, 2);
else DM7_LAUNCH(32, 4);
}
#undef DM7_LAUNCH
}
"""


DORDER_SRC = r"""
template<int ITEMS, int BITS, int HEAD, bool EARLY>
__global__ __launch_bounds__(256,8) void dorder_kernel(const int* __restrict__ src, const int* __restrict__ seq,
int* __restrict__ dst, int src_stride, int dst_stride, int batch, int range_pad, int shift) {
extern __shared__ __align__(16) unsigned char sort_raw[];
unsigned* scratch = reinterpret_cast<unsigned*>(sort_raw);
__shared__ int hist[8][32];
__shared__ int sbs[2][64], slos[2][64], shis[2][64], nss[2];
const int t=threadIdx.x, lane=t&31;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
auto segments = [&](int part) {
int* sb=sbs[part]; int* slo=slos[part]; int* shi=shis[part];
const int g=2*blockIdx.x+part, G=2*gridDim.x;
const int n0=lane<batch?seq[lane]:0, n1=lane+32<batch?seq[lane+32]:0;
const int p0=n0+(lane<batch?range_pad:0), p1=n1+(lane+32<batch?range_pad:0);
const int i0=warp_incl_scan(p0,lane);
const int i1=warp_incl_scan(p1,lane)+__shfl_sync(0xffffffff,i0,31);
const int total=__shfl_sync(0xffffffff,i1,31);
const int w=max(((total+G-1)/G+63)/64*64,64), lo=g*w, hi=min(lo+w,total);
const int x0=i0-p0, x1=i1-p1;
const int s0=max(lo,x0)-x0, e0=min(hi,x0+n0)-x0;
const int s1=max(lo,x1)-x1, e1=min(hi,x1+n1)-x1;
const unsigned m0=__ballot_sync(0xffffffff,e0>s0),m1=__ballot_sync(0xffffffff,e1>s1);
const unsigned lt=(1u<<lane)-1;
const int k0=__popc(m0&lt),k1=__popc(m0)+__popc(m1&lt);
if(e0>s0) {sb[k0]=lane;slo[k0]=s0;shi[k0]=e0;}
if(e1>s1) {sb[k1]=lane+32;slo[k1]=s1;shi[k1]=e1;}
if(lane==0)nss[part]=__popc(m0)+__popc(m1);
};
if constexpr(EARLY) {
constexpr int CAP=256*ITEMS;
unsigned* sorted=scratch+CAP+4;
const int w=t>>5;
if(t<64) segments(w);
__syncthreads();
if(t<2) {
int head_tiles=HEAD;
for(int k=0;k<nss[t];++k) {
const int whole=shis[t][k]-slos[t][k];
slos[t][k]+=min(whole,head_tiles*64);
head_tiles=max(0,head_tiles-(whole+63)/64);
}
}
__syncthreads();
const int nj=nss[0]+nss[1];
auto item=[&](int j,int& b,int& lo,int& n) {
const int p=j<nss[0]?0:1, k=p?j-nss[0]:j;
b=sbs[p][k]; lo=slos[p][k]; n=shis[p][k]-lo;
};
auto load=[&](int j) {
int b,lo,n; item(j,b,lo,n);
if(n>CAP) return;
const int* in=src+(int64_t)b*src_stride+lo;
const int a=((uintptr_t)in>>2)&3, h=min(n,(4-a)&3), nb=(n-h)>>2, tl=h+4*nb;
const unsigned* sk=scratch+a;
if(t<h) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(sk+t)),"l"(in+t):"memory");
for(int q=t;q<nb;q+=256)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(sk+h+4*q)),"l"(in+h+4*q):"memory");
if(t<n-tl) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned)__cvta_generic_to_shared(sk+tl+t)),"l"(in+tl+t):"memory");
asm volatile("cp.async.commit_group;":::"memory");
};
if(nj>0) load(0);
for(int j=1;j<nj;++j) {
int b,lo,n; item(j,b,lo,n);
const int* in=src+(int64_t)b*src_stride+lo;
const uintptr_t first=(uintptr_t)in&~uintptr_t(127), last=(uintptr_t)(in+max(n,1)-1)&~uintptr_t(127);
if(n>0) for(uintptr_t a=first+128*t;a<=last;a+=128*256) asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
}
for(int j=0;j<nj;++j) {
int b,lo,n; item(j,b,lo,n);
int* out=dst+(int64_t)b*dst_stride+lo;
const unsigned* sk=scratch+(((uintptr_t)(src+(int64_t)b*src_stride+lo)>>2)&3);
const int ao=((uintptr_t)out>>2)&3, ho=min(n,(4-ao)&3), nbo=(n-ho)>>2, tlo=ho+4*nbo;
unsigned* so=sorted+ao;
if(n==0 || n>CAP) {
if(n>CAP) { const int* in=src+(int64_t)b*src_stride+lo; for(int i=t;i<n;i+=256)out[i]=in[i]; }
if(j+1<nj) load(j+1);
continue;
}
hist[w][lane]=0;
asm volatile("cp.async.wait_all;":::"memory");
__syncthreads();
for(int i0=t;i0<n;i0+=2048) {
#pragma unroll
for(int u=0;u<8;++u)if(i0+256*u<n)atomicAdd(&hist[w][sk[i0+256*u]>>shift],1);
}
__syncthreads();
if(t<32) {
int counts[8],total=0;
#pragma unroll
for(int v=0;v<8;++v){counts[v]=hist[v][lane];total+=counts[v];}
int base=warp_incl_scan(total,lane)-total;
#pragma unroll
for(int v=0;v<8;++v){hist[v][lane]=base;base+=counts[v];}
}
__syncthreads();
for(int i0=t;i0<n;i0+=2048) {
unsigned key[8]; int pos[8];
#pragma unroll
for(int u=0;u<8;++u)key[u]=i0+256*u<n?sk[i0+256*u]:0;
#pragma unroll
for(int u=0;u<8;++u)if(i0+256*u<n)pos[u]=atomicAdd(&hist[w][key[u]>>shift],1);
#pragma unroll
for(int u=0;u<8;++u)if(i0+256*u<n)so[pos[u]]=key[u];
}
__syncthreads();
if(j+1<nj) load(j+1);
if(t<ho) out[t]=(int)so[t];
#pragma unroll 4
for(int q=t;q<nbo;q+=256) *reinterpret_cast<uint4*>(out+ho+4*q)=*reinterpret_cast<const uint4*>(so+ho+4*q);
if(t<n-tlo) out[tlo+t]=(int)so[tlo+t];
__syncthreads();
}
return;
}
for(int part=0;part<2;++part) {
if(t<32) segments(part);
__syncthreads();
const int* sb=sbs[part]; const int* slo=slos[part]; const int* shi=shis[part]; const int ns=nss[part];
int head_tiles = HEAD;
for(int k=0;k<ns;++k) {
const int whole = shi[k]-slo[k], head_rows = min(whole, head_tiles*64);
head_tiles = max(0, head_tiles-(whole+63)/64);
const int lo=slo[k]+head_rows, n=whole-head_rows, b=sb[k];
if(n==0)continue;
const int* in=src+(int64_t)b*src_stride+lo;
int* out=dst+(int64_t)b*dst_stride+lo;
constexpr int CAP=256*ITEMS;
if(n>CAP) {
for(int i=t;i<n;i+=256)out[i]=in[i];
} else {
uint16_t* ranks=reinterpret_cast<uint16_t*>(scratch+CAP);
uint16_t* inverse=ranks+CAP;
hist[t>>5][lane]=0;
for(int i=4*t;i<CAP;i+=1024) {
if(i+4<=n && ((uintptr_t)(in+i)&15)==0) {
unsigned addr=__cvta_generic_to_shared(scratch+i);
asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(addr),"l"(in+i):"memory");
} else {
#pragma unroll
for(int e=0;e<4;++e)scratch[i+e]=i+e<n?(unsigned)in[i+e]:0;
}
}
asm volatile("cp.async.commit_group;\ncp.async.wait_all;":::"memory");
__syncthreads();
for(int i=t;i<n;i+=1024) {
unsigned key[4];int ticket[4];
#pragma unroll
for(int j=0;j<4;++j)key[j]=i+256*j<n?scratch[i+256*j]:0;
#pragma unroll
for(int j=0;j<4;++j)if(i+256*j<n)ticket[j]=atomicAdd(&hist[t>>5][key[j]>>shift],1);
#pragma unroll
for(int j=0;j<4;++j)if(i+256*j<n)ranks[i+256*j]=(uint16_t)ticket[j];
}
__syncthreads();
if(t<32) {
int counts[8],total=0;
#pragma unroll
for(int w=0;w<8;++w){counts[w]=hist[w][lane];total+=counts[w];}
int base=warp_incl_scan(total,lane)-total;
#pragma unroll
for(int w=0;w<8;++w){hist[w][lane]=base;base+=counts[w];}
}
__syncthreads();
for(int i=t;i<n;i+=1024) {
unsigned pos[4];
#pragma unroll
for(int j=0;j<4;++j)if(i+256*j<n)pos[j]=hist[t>>5][scratch[i+256*j]>>shift]+ranks[i+256*j];
#pragma unroll
for(int j=0;j<4;++j)if(i+256*j<n)inverse[pos[j]]=(uint16_t)(i+256*j);
}
__syncthreads();
for(int i=t;i<n;i+=1024) {
unsigned value[4];
#pragma unroll
for(int j=0;j<4;++j)if(i+256*j<n)value[j]=scratch[inverse[i+256*j]];
#pragma unroll
for(int j=0;j<4;++j)if(i+256*j<n)out[i+256*j]=(int)value[j];
}
}
__syncthreads();
}
__syncthreads();
}
}
template<int ITEMS,int BITS,int HEAD,bool EARLY>
void dorder_launch(torch::Tensor pt,torch::Tensor seq,torch::Tensor ordered,int grid,int pad,int shift) {
auto kern=dorder_kernel<ITEMS,BITS,HEAD,EARLY>;
constexpr int SMEM=256*ITEMS*8+(EARLY?32:0);
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);
cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,100);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid/2);cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=SMEM;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,kern,pt.data_ptr<int>(),seq.data_ptr<int>(),ordered.data_ptr<int>(),
(int)pt.stride(0),(int)ordered.stride(0),(int)seq.size(0),pad,shift);
}
void dorder_run(torch::Tensor pt,torch::Tensor seq,torch::Tensor ordered,int64_t grid,int64_t pad,int64_t shift) {
if(seq.size(0)==16)dorder_launch<16,6,24,false>(pt,seq,ordered,(int)grid,(int)pad,(int)shift);
else dorder_launch<35,6,22,true>(pt,seq,ordered,(int)grid,(int)pad,(int)shift);
}
"""




def _d_module():
 regs = "{" + ", ".join(f"%{i}" for i in range(32)) + "}"
 cons = ", ".join(f'"+f"(d[{i}])' for i in range(32))
 engine = TILE_ENGINE.replace("{QREGS}", regs).replace("QCONS", cons)
 sig = ("(torch::Tensor qkv, torch::Tensor k, torch::Tensor v, torch::Tensor pt, torch::Tensor original_pt, torch::Tensor seq, "
 "torch::Tensor ks, torch::Tensor vs, torch::Tensor op, torch::Tensor lse, double qk_scale, double eps, "
 "int64_t grid, int64_t page, int64_t hint, int64_t range_pad)")
 defs, names = [], ["dmerge_run", "dorder_run"]
 decls = ["void dmerge_run(torch::Tensor op, torch::Tensor lse, torch::Tensor seq, torch::Tensor qkv, "
 "torch::Tensor loc, torch::Tensor k, torch::Tensor v, torch::Tensor ks, torch::Tensor vs, "
 "torch::Tensor out, double sl0, double eps, int64_t grid, int64_t range_pad, int64_t groups);"]
 for var in DVARIANTS:
  tag = "_".join(map(str, var))
  args = ", ".join(["true" if var[0] else "false"] + [str(x) for x in var[1:]])
  body = " else ".join(f"if (page {c} 1 && hint == {x}) dlaunch<{args}, {p1}, {x}>(qkv, k, v, pt, original_pt, seq, ks, vs, op, "
  "lse, qk_scale, eps, grid, page, range_pad);" for x in DHINTS for c, p1 in (("==", "true"), ("!=", "false")))
  defs.append(f"void tcsk_{tag}{sig} {{ {body} }}\nint64_t tcsk_res_{tag}() {{ return dresidency<{args}>(); }}")
  decls.append(f"void tcsk_{tag}{sig};\nint64_t tcsk_res_{tag}();")
  names += [f"tcsk_{tag}", f"tcsk_res_{tag}"]
 return _unit(
 name="okc_attention_tcsk_v61x",
 cpp_sources="\n".join(decls + ["void set_pdl(bool on);", "void dorder_run(torch::Tensor pt, torch::Tensor seq, torch::Tensor ordered, int64_t grid, int64_t pad, int64_t shift);"]),
 cuda_sources=engine + HINT_ENGINE + TC_DECODE_BLOCK + DKERNEL + DORDER_SRC + DMERGE_SRC + "\n".join(defs),
 functions=names + ["set_pdl"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )


_D_G = {}


def _d_grid(device, var):
 key = (device, var)
 if key not in _D_G:
  res = getattr(_D, "tcsk_res_" + "_".join(map(str, var)))()
  _D_G[key] = torch.cuda.get_device_properties(device).multi_processor_count * res
 return _D_G[key]


@triton.jit
def _dmerge(o_part, lse_part, seq_lens, qkv, cache_loc, k_cache, v_cache, k_scale_ptr, v_scale_ptr, out, sl0, eps,
G, BATCH: tl.constexpr, BP: tl.constexpr, SC: tl.constexpr, HINT: tl.constexpr, PAD: tl.constexpr = 0):
 b = tl.program_id(0)
 h = tl.program_id(1)
 hk = h // 8
 d = tl.arange(0, 64)
 ks = tl.load(k_scale_ptr)
 vs = tl.load(v_scale_ptr)
 row_q = qkv + b.to(tl.int64) * 2304
 gate = tl.load(row_q + 1280 + h * 64 + d).to(tl.float32)
 x = tl.load(row_q + h * 64 + d).to(tl.float32)
 q = (x * tl.rsqrt(tl.sum(x * x, 0) / 64 + eps)).to(tl.float8e4nv).to(tl.float32)
 kx = tl.load(row_q + 1024 + hk * 64 + d).to(tl.float32)
 k8 = (kx * tl.rsqrt(tl.sum(kx * kx, 0) / 64 + eps) / ks).to(tl.float8e4nv)
 v8 = (tl.load(row_q + 1152 + hk * 64 + d).to(tl.float32) / vs).to(tl.float8e4nv)
 own = (d * 0 + h % 8) == 0
 loc = tl.load(cache_loc + b) * 128 + hk * 64 + d
 tl.store(k_cache + loc, k8.to(tl.uint8, bitcast=True), mask=own)
 tl.store(v_cache + loc, v8.to(tl.uint8, bitcast=True), mask=own)
 mx = tl.sum(q * k8.to(tl.float32), 0) * (sl0 * ks)
 den = mx * 0 + 1.0
 o = v8.to(tl.float32) * vs
 n = tl.load(seq_lens + b)
 idx = tl.arange(0, BP)
 nn = tl.load(seq_lens + idx, mask=idx < BATCH, other=0)
 nn += tl.where(idx < BATCH, PAD, 0)
 total = tl.sum(nn, 0)
 excl = tl.sum(tl.where(idx < b, nn, 0), 0)
 w = tl.maximum(tl.cdiv(tl.cdiv(total, G), 64) * 64, 64)
 r0 = excl // w + b
 cnt = tl.where(n > 0, (excl + n - 1) // w - excl // w + 1, 0)
 tl.extra.cuda.gdc_wait()
 tl.extra.cuda.gdc_launch_dependents()
 for c0 in range(0, cnt, SC):
  sc = c0 + tl.arange(0, SC)
  valid = sc < cnt
  row = (r0 + sc) * 16 + h
  if HINT:
   lse = tl.load(lse_part + row, mask=valid, other=float("-inf"), eviction_policy="evict_first")
   part = tl.load(o_part + row.to(tl.int64)[:, None] * 64 + d[None, :], mask=valid[:, None], other=0.0,
   eviction_policy="evict_first")
  else:
   lse = tl.load(lse_part + row, mask=valid, other=float("-inf"))
   part = tl.load(o_part + row.to(tl.int64)[:, None] * 64 + d[None, :], mask=valid[:, None], other=0.0)
  m_new = tl.maximum(mx, tl.max(lse, 0))
  alpha = tl.math.exp2(mx - m_new)
  wt = tl.math.exp2(lse - m_new)
  o = o * alpha + tl.sum(wt[:, None] * part, 0)
  den = den * alpha + tl.sum(wt, 0)
  mx = m_new
 o = o / den
 y = o * tl.math.rsqrt(tl.sum(o * o, 0) / 64 + eps) * tl.sigmoid(gate)
 tl.store(out + b.to(tl.int64) * 1024 + h * 64 + d, y.to(tl.bfloat16))


def _decode_sk(data, cfg):
 batch, page = cfg["batch"], cfg["page_size"]
 qkv = data["qkv"].view(batch, -1)
 device = qkv.device
 g = _d_grid(device, DVARIANT)
 pad = DECODE_RANGE_PAD if batch in (16, 32) else 0
 op = torch.empty((g + batch, 16, 64), dtype=torch.float32, device=device)
 lse = torch.empty((g + batch, 16), dtype=torch.float32, device=device)
 k_cache, v_cache = data["k_cache"].view(torch.uint8), data["v_cache"].view(torch.uint8)
 qk_scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
 pt = data["page_table"]
 if page == 1 and batch in (16, 32):
  ordered = torch.empty_like(pt)
  shift = max(0, (data["k_cache"].shape[0] - 1).bit_length() - 5)
  _D.dorder_run(pt, data["seq_lens"], ordered, g, pad, shift)
  pt = ordered
 getattr(_D, "tcsk_" + "_".join(map(str, DVARIANT)))(
 qkv, k_cache, v_cache, pt, data["page_table"], data["seq_lens"], data["k_scale"], data["v_scale"], op, lse,
 qk_scale, RMS_EPS, g, page, DHINT, pad)
 out = torch.empty((batch, 1024), dtype=torch.bfloat16, device=device)
 if DECODE_FIXED_MERGE and batch in (16, 32):
  _D.dmerge_run(op, lse, data["seq_lens"], qkv, data["cache_loc"], k_cache, v_cache,
  data["k_scale"], data["v_scale"], out, qk_scale * LOG2E, RMS_EPS, g, pad,
  DECODE_MERGE_GROUPS[batch] if isinstance(DECODE_MERGE_GROUPS, dict) else DECODE_MERGE_GROUPS)
  return out.view(batch, 1, 1024)
 sc = min(512, triton.next_power_of_2(g // batch + 2))
 _dmerge[(batch, 16)](op, lse, data["seq_lens"], qkv, data["cache_loc"], k_cache, v_cache, data["k_scale"],
 data["v_scale"], out, qk_scale * LOG2E, RMS_EPS, g, BATCH=batch,
 BP=triton.next_power_of_2(batch), SC=sc, HINT=DHINT > 0, PAD=pad, num_warps=max(2, min(8, sc // 32)),
 launch_pdl=True)
 return out.view(batch, 1, 1024)


HEAD_FULLC_SRC = ((_SET_PDL_BLOCK) + _LDSM4_BLOCK + _FENCE_ASYNC_BLOCK + (r"""#define HQX_QSF 5.4730064863875f
__device__ __forceinline__ float hqx_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void hqx_split4(const float* x, float mul, uint32_t& hi, uint32_t& lo) {
const float a0 = hqx_bf16(x[0] * mul * HQX_QSF), a1 = hqx_bf16(x[1] * mul * HQX_QSF);
const float a2 = hqx_bf16(x[2] * mul * HQX_QSF), a3 = hqx_bf16(x[3] * mul * HQX_QSF);
hi = f2_to_e4m3x2(a0, a1) | (f2_to_e4m3x2(a2, a3) << 16);
const float2 h01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)hi, __NV_E4M3)));
const float2 h23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((uint16_t)(hi >> 16), __NV_E4M3)));
lo = f2_to_e4m3x2(a0 - h01.x, a1 - h01.y) | (f2_to_e4m3x2(a2 - h23.x, a3 - h23.y) << 16);
}
__device__ __forceinline__ void qk_head16x(uint32_t* s, uint32_t q, uint32_t ql, uint32_t k) {
const uint64_t high = uint64_t(32u | (2u << 30)) << 32;
wg_fence();
wgmma_e4m3_f16acc(s, high | q, high | k, 0);
wgmma_e4m3_f16acc(s, high | (q + 2), high | (k + 2), 1);
wgmma_e4m3_f16acc(s, high | ql, high | k, 1);
wgmma_e4m3_f16acc(s, high | (ql + 2), high | (k + 2), 1);
wg_commit();
}
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
struct FShape {
static constexpr bool HEAD = L == 8 && C == 2 && NMAX == 768 && LOOP == 4 && PUSH == 1;
static constexpr int RB = HEAD ? 64 : 128;
static constexpr bool M63_DIRECT_GLOBAL = L == 8 && C == 2 && NMAX == 768 && LOOP == 4 && PUSH == 1;
static constexpr int ROWS = L * 16;
static constexpr int TILE = L == 1 ? 32 : 64;
static constexpr int NROW = NMAX;
static constexpr int NTH = L == 1 || HEAD ? 256 : 512;
static constexpr int MINB = (L == 1 && NMAX <= 384) || HEAD ? 2 : 1;
static constexpr int SRC = C;
static constexpr int RECV = ROWS;
static constexpr int VH = L == 1 ? 0 : LOOP == 0 ? 4 * 8192 : (HEAD ? 2 : 4) * 2 * TCL8_VT;
static constexpr bool OVL = 2 * NROW * 128 + ROWS * 64 + 544 + RECV * 264 + 1024 + VH > (MINB == 2 ? 113 : 226) * 1024;
static constexpr int NMAX2 = HEAD ? 512 : NMAX;
static constexpr int RING = HEAD ? 3 : 0;
static constexpr int SROW = HEAD ? 2 * RING * 64 : NROW;
static constexpr int OFF_V = SROW * RB;
static constexpr int OFF_Q = 2 * SROW * RB;
static constexpr int OFF_QL = OFF_Q + (HEAD ? ROWS / 2 : ROWS) * 64;
static constexpr int OFF_MX = OFF_QL + (HEAD ? ROWS / 2 * 64 : 0);
static constexpr int OFF_BAR = OFF_MX + 2 * 4 * 16 * 4;
static constexpr int OFF_RO = OVL ? 0 : OFF_BAR + 16;
static constexpr int OFF_RML = OFF_RO + RECV * 64 * 4;
static constexpr int END = HEAD ? OFF_BAR + 16 : OVL ? OFF_BAR + 16 : OFF_RML + RECV * 8;
static constexpr int OFF_VH = (END + 1023) / 1024 * 1024;
static constexpr bool TRICKLE = L == 8 && LA > 0 && LA < 100;
static constexpr int NT0 = L == 8 && LA > 0 ? (LA < 100 ? LA : LA - 100) : 1 << 20;
static constexpr int OFF_PG = OFF_VH + VH;
static constexpr int SMEM = OFF_PG + (L == 1 ? NROW * 4 : 0) + (TRICKLE ? 128 * ((NROW / 64 + 1) / 2) * 4 : 0);
static constexpr int OFF_ST = 72 * 1024;
static_assert(HEAD || L == 1 || (OFF_ST + 2 * 128 * 68 * 4 + 2 * 128 * 8 <= OFF_Q && (!OVL || OFF_RML + RECV * 8 <= OFF_ST)),
"staging overlaps");
static_assert(HEAD || !OVL || OFF_RML + RECV * 8 <= OFF_V, "receive buffers exceed the K rows");
static constexpr int OFF_BML = OFF_RO + ROWS * 128;
static constexpr int OFF_X = HEAD ? 0 : OFF_ST;
static constexpr int RBYTES = L == 8 && PUSH ? ROWS * 136 : RECV * 264;
static_assert(HEAD || L == 1 || !PUSH || (OFF_BML + ROWS * 8 <= OFF_X && OFF_X + 256 * 36 * 4 <= OFF_Q && ROWS * 136 <= VH),
"bulk push buffers overlap");
static_assert(SMEM <= 232448, "shared memory");
static constexpr bool H16 = L == 8;
};
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
__global__ void __launch_bounds__(FShape<L, C, NMAX, LOOP, PUSH, LA>::NTH, FShape<L, C, NMAX, LOOP, PUSH, LA>::MINB) full_cluster_kernel(
const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ seq_lens, const int* __restrict__ page_table, int pts,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int64_t* __restrict__ cache_loc,
const float* __restrict__ ksp, const float* __restrict__ vsp, float* __restrict__ po, float2* __restrict__ pml,
float qk_scale, int runtime_G, int P) {
constexpr int G = 256;
using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
constexpr int ROWS = S::ROWS, RPR = ROWS / C, NROW = S::NROW, TILE = S::TILE, NTH = S::NTH, SRC = S::SRC;
constexpr int QR = S::HEAD ? ROWS / 2 : ROWS;
constexpr int JOBS = QR + (S::HEAD ? 2 : 4) * L;
constexpr int QLANES = S::HEAD ? 4 : 8;
constexpr int JIT = (JOBS + NTH / QLANES - 1) / (NTH / QLANES);
constexpr int GIT = (RPR + NTH / 16 - 1) / (NTH / 16);
constexpr int NTU = L == 1 ? (NROW / 32 + 3) / 4 : (NROW / 64 + 1) / 2;
constexpr int PGU = 4 * NTU;
constexpr int LAH = L == 1 && LA > 0 ? (LA < NTU ? LA : NTU) : 1;
extern __shared__ __align__(1024) uint8_t smem[];
uint8_t* Ks = smem;
uint8_t* Vs = smem + S::OFF_V;
uint8_t* Qs = smem + S::OFF_Q;
float* Ro = reinterpret_cast<float*>(smem + S::OFF_RO);
float2* Rml = reinterpret_cast<float2*>(smem + S::OFF_RML);
float* Mx = reinterpret_cast<float*>(smem + S::OFF_MX);
float* Sl = Mx + 64;
const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
const uint32_t bar = sbase + S::OFF_BAR;
const int b = 0, gi = blockIdx.x;
const int rank = gi % C, cl = gi / C;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int part = tid & 7;
if constexpr (L == 8) { G5S(0) }
const int h = S::HEAD ? rank : L == 1 ? warp & 1 : (tid >> 7) & 1;
const int s = S::HEAD ? tid >> 7 : L == 1 ? warp >> 1 : tid >> 8;
const int pt8 = L == 1 ? tid & 63 : tid & 255;
const int lr8 = L == 1 ? (pt8 >> 3) : (tid & 127) >> 2;
const bool owns_new = S::HEAD ? (gi >= G - 2) : false;
const int pi = gi / 2;
const int c0 = S::HEAD ? (pi < P ? pi * NMAX : P * NMAX + (pi - P) * S::NMAX2) : gi * P;
const int plen = S::HEAD ? (pi < P ? NMAX : S::NMAX2) : P;
const int* pt = page_table + (int64_t)b * pts + c0;
const int pmax = (S::HEAD && owns_new) ? 0 : min(plen, pts - c0);
int pg[PGU];
#pragma unroll
for (int k = 0; k < NTU; k++)
#pragma unroll
for (int e = 0; e < 4; e++) {
const int row = L == 1 ? 32 * (s + 4 * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * (e & 1);
pg[4 * k + e] = (L == 1 || e < 2) && row < pmax ? __ldg(pt + row) : 0;
}
const int seq = __ldg(seq_lens + b);
const float ksc = __ldg(ksp), vsc = __ldg(vsp);
uint4 raw[JIT], raw_hi[JIT];
const int qpart = tid & (QLANES - 1);
int64_t loc[JIT];
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = tid / QLANES + NTH / QLANES * it;
int tok, col;
if (job < QR) { tok = S::HEAD ? job >> 3 : job >> 4; col = (S::HEAD ? (job & 7) + h * 8 : job & 15) * 64; }
else if (job < QR + (S::HEAD ? L : 2 * L)) { tok = S::HEAD ? job - QR : (job - ROWS) >> 1; col = 1024 + (S::HEAD ? h : (job - ROWS) & 1) * 64; }
else { tok = S::HEAD ? job - QR - L : (job - ROWS - 2 * L) >> 1; col = 1152 + (S::HEAD ? h : (job - ROWS) & 1) * 64; }
raw[it] = make_uint4(0, 0, 0, 0);
if constexpr (S::HEAD) raw_hi[it] = make_uint4(0, 0, 0, 0);
loc[it] = 0;
if (job < JOBS && (!S::HEAD || job < QR || owns_new)) {
raw[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + (S::HEAD ? 2 * qpart : part));
if constexpr (S::HEAD) raw_hi[it] = __ldg(reinterpret_cast<const uint4*>(qkv + (int64_t)(b * L + tok) * 2304 + col) + 2 * qpart + 1);
if (job >= QR) loc[it] = __ldg(cache_loc + b * L + tok);
}
}
if constexpr (!S::M63_DIRECT_GLOBAL) {
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar));
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(S::RBYTES));
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
const int n_c = (S::HEAD && owns_new) ? 0 : max(0, min(plen, seq - c0));
const bool last = S::HEAD ? owns_new : (gi == min(seq / P, G - 1));
const int n = n_c + (last ? L : 0);
const int chunk = L == 1 ? pt8 & 7 : 4 * h + (tid & 3);
auto issue8 = [&](const int k, const int p0, const int p1) {
#pragma unroll
for (int e = 0; e < 2; e++) {
const int row = 64 * (s + 2 * k) + lr8 + 32 * e;
if (row < n_c) {
const int64_t src = (int64_t)(e ? p1 : p0) * 128 + chunk * 16;
const uint32_t off = row * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (row >> 1) & 3 : row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
};
if constexpr (L == 8 && LA > 0) {
static_assert(!S::HEAD || S::NT0 <= S::RING, "prologue tiles must sit in their own ring slots");
#pragma unroll
for (int k = 0; k < NTU && k < S::NT0; k++) {
issue8(k, pg[4 * k], pg[4 * k + 1]);
asm volatile("cp.async.commit_group;\n" ::);
}
if constexpr (S::TRICKLE) {
int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
if ((S::HEAD ? chunk & 3 : chunk) == 0) {
#pragma unroll
for (int k = S::NT0; k < NTU; k++) {
PG[64 * (s + 2 * k) + lr8] = pg[4 * k];
PG[64 * (s + 2 * k) + lr8 + 32] = pg[4 * k + 1];
}
}
}
} else {
#pragma unroll
for (int k = 0; k < NTU; k++) {
if constexpr (L == 1) { if (k >= LAH) continue; }
#pragma unroll
for (int e = 0; e < (L == 1 ? 4 : 2); e++) {
const int row = L == 1 ? 32 * (s + 4 * k) + (pt8 >> 3) + 8 * e : 64 * (s + 2 * k) + lr8 + 32 * e;
if (row < n_c) {
const int64_t src = (int64_t)pg[4 * k + e] * 128 + chunk * 16;
const uint32_t off = row * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (row >> 1) & 3 : row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
asm volatile("cp.async.commit_group;\n" ::);
}
}
if constexpr (L == 1) {
if ((S::HEAD ? chunk & 3 : chunk) == 0) {
int* PG = reinterpret_cast<int*>(smem + S::OFF_PG);
#pragma unroll
for (int k = LAH; k < NTU; ++k)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = 32 * (s + 4 * k) + (pt8 >> 3) + 8 * e;
if (row < NROW) PG[row] = pg[4*k+e];
}
}
}
for (int i = tid; i < (S::HEAD && (n >> 7) >= S::RING ? 0 : ((n + TILE - 1) & ~(TILE - 1)) - n) * (S::RB / 16); i += NTH) {
const int row = n + i / (S::RB / 16);
*reinterpret_cast<uint4*>(Ks + row * S::RB + (i % (S::RB / 16)) * 16) = make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(Vs + row * S::RB + (i % (S::RB / 16)) * 16) = make_uint4(0, 0, 0, 0);
}
const float kinv = 1.0f / ksc, vinv = 1.0f / vsc;
const int njobs = last ? JOBS : QR;
#pragma unroll
for (int it = 0; it < JIT; it++) {
const int job = tid / QLANES + NTH / QLANES * it;
if (job >= njobs) continue;
float x[S::HEAD ? 16 : 8];
const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv[i]);
x[2 * i] = f.x;
x[2 * i + 1] = f.y;
}
if constexpr (S::HEAD) {
const __nv_bfloat162* hv_hi = reinterpret_cast<const __nv_bfloat162*>(&raw_hi[it]);
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 f = __bfloat1622float2(hv_hi[i]);
x[8 + 2 * i] = f.x; x[9 + 2 * i] = f.y;
}
}
const bool is_v = job >= QR + (S::HEAD ? L : 2 * L);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; i++) ss += x[i] * x[i];
if constexpr (S::HEAD) {
float ss_hi = 0.f;
#pragma unroll
for (int i = 8; i < 16; i++) ss_hi += x[i] * x[i];
ss += ss_hi;
}
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if constexpr (!S::HEAD) ss += __shfl_xor_sync(0xffffffffu, ss, 4);
int tok;
if (job < QR) tok = S::HEAD ? job >> 3 : job >> 4;
else if (!is_v) tok = S::HEAD ? job - QR : (job - ROWS) >> 1;
else tok = S::HEAD ? job - QR - L : (job - ROWS - 2 * L) >> 1;
const float mul = is_v ? vinv : rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) * (job < QR ? 1.0f : kinv);
uint2 q8;
q8.x = f2_to_e4m3x2(x[0] * mul, x[1] * mul) | (f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
q8.y = f2_to_e4m3x2(x[4] * mul, x[5] * mul) | (f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
uint2 q8_hi;
if constexpr (S::HEAD) {
q8_hi.x = f2_to_e4m3x2(x[8] * mul, x[9] * mul) | (f2_to_e4m3x2(x[10] * mul, x[11] * mul) << 16);
q8_hi.y = f2_to_e4m3x2(x[12] * mul, x[13] * mul) | (f2_to_e4m3x2(x[14] * mul, x[15] * mul) << 16);
}
if (job < QR) {
if constexpr (L == 1) *reinterpret_cast<uint2*>(Qs + job * 64 + part * 8) = q8;
else if constexpr (S::HEAD) {
uint4 qh, ql;
hqx_split4(x, mul, qh.x, ql.x);
hqx_split4(x + 4, mul, qh.y, ql.y);
hqx_split4(x + 8, mul, qh.z, ql.z);
hqx_split4(x + 12, mul, qh.w, ql.w);
const int qo = job * 64 + ((qpart ^ ((job >> 1) & 3)) << 4);
*reinterpret_cast<uint4*>(Qs + qo) = qh;
*reinterpret_cast<uint4*>(Qs + (S::OFF_QL - S::OFF_Q) + qo) = ql;
}
else *reinterpret_cast<uint2*>(Qs + swz((job >> 4) * 8 + (job & 7), ((job >> 3) & 1) * 64 + part * 8)) = q8;
} else {
const int hh = S::HEAD ? h : (job - ROWS) & 1;
uint8_t* cache = is_v ? vc : kc;
uint8_t* rows = is_v ? Vs : Ks;
if constexpr (S::HEAD) *reinterpret_cast<uint4*>(cache + loc[it] * 128 + hh * 64 + qpart * 16) = make_uint4(q8.x, q8.y, q8_hi.x, q8_hi.y);
else *reinterpret_cast<uint2*>(cache + loc[it] * 128 + hh * 64 + part * 8) = q8;
if constexpr (S::HEAD) *reinterpret_cast<uint4*>(rows + (n_c+tok) * 64 + ((qpart ^ (((n_c+tok) >> 1) & 3)) << 4)) = make_uint4(q8.x, q8.y, q8_hi.x, q8_hi.y);
else *reinterpret_cast<uint2*>(rows + swz(n_c + tok, hh * 64 + part * 8)) = q8;
}
}
if constexpr (L == 8 && LOOP != 0) {
const uint32_t vt = sbase + S::OFF_VH + (tid >> 7) * 2 * TCL8_VT + 4224 + 4 * (tid & 127);
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt), "r"(0x38383838u) : "memory");
asm volatile("st.shared.b32 [%0], %1;" :: "r"(vt + TCL8_VT), "r"(0x38383838u) : "memory");
}
if constexpr (L == 8) fence_async();
__syncthreads();
if constexpr (L == 8) { G5S(1) }
if constexpr (L == 8 && LA > 100) {
#pragma unroll
for (int k = S::NT0; k < NTU; k++) {
issue8(k, pg[4 * k], pg[4 * k + 1]);
asm volatile("cp.async.commit_group;\n" ::);
}
}
if constexpr (L == 1) {
const float scale = qk_scale * ksc;
const int R0 = h * 8 + g;
uint32_t qf[4][4];
{
const uint32_t* q0 = reinterpret_cast<const uint32_t*>(Qs + R0 * 64);
#pragma unroll
for (int kc = 0; kc < 4; kc++) {
const uint32_t w0 = q0[kc * 4 + t];
qf[kc][0] = e4m3x2_to_h2(w0);
qf[kc][1] = 0u;
qf[kc][2] = e4m3x2_to_h2(w0 >> 16);
qf[kc][3] = 0u;
""" + _FULL_CLUSTER_KERNEL_BODY_4 + r"""#pragma unroll
for (int kc = 0; kc < 4; kc++)
mma_f16(sc[nt], qf[kc], e4m3x2_to_h2(kq[nt][kc]), e4m3x2_to_h2(kq[nt][kc] >> 16));
}
float mx = -INFINITY;
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
float v = sc[nt][e];
if constexpr (decltype(masked)::value) {
v = kr + nt * 8 + 2 * t + e < n ? v : -INFINITY;
sc[nt][e] = v;
}
mx = fmaxf(mx, v);
}
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
const float mnew = fmaxf(m, mx * scale);
const float alpha = exp2f(m - mnew);
m = mnew;
float sum = 0.f;
#pragma unroll
for (int nt = 0; nt < 4; nt++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const float pe = exp2f(fmaf(sc[nt][e], scale, -mnew));
sc[nt][e] = pe;
sum += pe;
}
l = l * alpha + sum;
#pragma unroll
for (int c = 0; c < 4; c++)
#pragma unroll
for (int par = 0; par < 2; par++) {
o[c][par][0] *= alpha;
o[c][par][1] *= alpha;
}
#pragma unroll
for (int ks = 0; ks < 2; ks++) {
const uint32_t pa[4] = {pack_h2(sc[2 * ks][0], sc[2 * ks][1]), 0u,
pack_h2(sc[2 * ks + 1][0], sc[2 * ks + 1][1]), 0u};
#pragma unroll
for (int c = 0; c < 4; c++) {
const uint32_t lo8 = vq[2 * ks + (c >> 1)][(c & 1) * 2], hi8 = vq[2 * ks + (c >> 1)][(c & 1) * 2 + 1];
#pragma unroll
for (int par = 0; par < 2; par++) {
const uint32_t sel = par ? 0x31u : 0x20u;
mma_f16(o[c][par], pa, e4m3x2_to_h2(__byte_perm(lo8, 0, sel)), e4m3x2_to_h2(__byte_perm(hi8, 0, sel)));
}
}
}
};
#pragma unroll 1
for (int k = 0; k < NTU; k++) {
const int kr = 32 * (s + 4 * k);
if (kr >= n) break;
const int kn = k + LAH;
if (kn < NTU) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int row = 32 * (s + 4 * kn) + (pt8 >> 3) + 8 * e;
if (row < n_c) {
const int64_t src = (int64_t)reinterpret_cast<const int*>(smem + S::OFF_PG)[row] * 128 + chunk * 16;
const uint32_t off = row * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (row >> 1) & 3 : row & 7)) << 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + off), "l"(kc + src));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sbase + S::OFF_V + off), "l"(vc + src));
}
}
}
asm volatile("cp.async.commit_group;");
cp_wait<LAH>();
named_sync(1 + s, 64);
if (kr + 32 <= n) step(kr, std::false_type{});
else step(kr, std::true_type{});
}
l += __shfl_xor_sync(0xffffffffu, l, 1);
l += __shfl_xor_sync(0xffffffffu, l, 2);
asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
float* Sb = reinterpret_cast<float*>(Ks);
if (t == 0) Mx[s * 16 + R0] = m;
__syncthreads();
const float M = fmaxf(fmaxf(Mx[R0], Mx[16 + R0]), fmaxf(Mx[32 + R0], Mx[48 + R0]));
const float f = exp2f(m - M);
#pragma unroll
for (int c = 0; c < 4; c++)
*reinterpret_cast<float4*>(Sb + (s * 16 + R0) * 64 + 16 * c + 4 * t) =
make_float4(o[c][0][0] * f, o[c][1][0] * f, o[c][0][1] * f, o[c][1][1] * f);
if (t == 0) Sl[s * 16 + R0] = l * f;
__syncthreads();
const int R = tid >> 4, q = tid & 15;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int sl = 0; sl < 4; sl++) {
const float4 v = *reinterpret_cast<const float4*>(Sb + (sl * 16 + R) * 64 + 4 * q);
a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
}
const int owner = R % C, rec = (R / C) * SRC + rank;
const uint32_t rbar = mapa(bar, owner);
push4(mapa(sbase + S::OFF_RO + (rec * 64 + 4 * q) * 4, owner), a, rbar);
if (q == 0) {
const float Mr = fmaxf(fmaxf(Mx[R], Mx[16 + R]), fmaxf(Mx[32 + R], Mx[48 + R]));
push2(mapa(sbase + S::OFF_RML + rec * 8, owner), Mr, Sl[R] + Sl[16 + R] + Sl[32 + R] + Sl[48 + R], rbar);
}
} else {
const int attend_c0 = (S::HEAD && last) ? seq : c0;
const int wg = tid >> 7, w = (tid >> 5) & 3;
const float sl = qk_scale * ksc / (S::HEAD ? HQX_QSF : 1.f);
const uint32_t q_lo = desc_lo(sbase + S::OFF_Q + h * 64), k_lo = desc_lo(sbase + h * 64);
""" + _FULL_CLUSTER_KERNEL_BODY_3 + r"""qk(sacc, q_lo, k_lo + i * 512);
v_to_f16(vt, sbase + S::OFF_V + i * 8192, h, tid & 127);
fence_async();
named_sync(3 + wg, 128);
wg_wait<0>();
const int kr = 64 * i;
if constexpr (decltype(masked)::value) {
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
for (int k = 0; k < 2; ++k)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e;
if (!(idx < n && attend_c0 + idx <= seq + 2 * w + k)) sacc[4 * g8 + 2 * k + e] = -INFINITY;
}
}
softmax_f16x2(sacc, p, nb, has, l, o, sl, first || decltype(masked)::value);
pv(o, p, v_lo);
wg_wait<0>();
};
#pragma unroll 1
for (int k = 0; k < NTU; ++k) {
const int i = s + 2 * k, kr = 64 * i;
if (kr >= n) break;
land(k);
if (kr + 64 <= n && attend_c0 + kr + 63 <= seq) tile(i, std::false_type{}, k == 0);
else tile(i, std::true_type{}, k == 0);
ntiles++;
}
#pragma unroll
for (int k = 0; k < 2; ++k) {
float lk = l[k];
lk += __shfl_xor_sync(0xffffffffu, lk, 1);
lk += __shfl_xor_sync(0xffffffffu, lk, 2);
lsum[k] = lk;
}
} else {
#pragma unroll
for (int i = 0; i < 36; ++i) o[i] = 0.f;
const int ntl = (n + 63) >> 6;
ntiles = ntl > s ? (ntl - s + 1) >> 1 : 0;
auto mask = [&](float* sc, const int k) {
const int kr = 64 * (s + 2 * k);
const bool mk = !(kr + 64 <= n && attend_c0 + kr + 63 <= seq);
if (mk) {
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e;
if (!(idx < n && attend_c0 + idx <= seq + 2 * w + kk)) sc[4 * g8 + 2 * kk + e] = -INFINITY;
}
}
return mk;
};
auto kd = [&](const int k) { return k_lo + (s + 2 * k) * 512; };
auto vr = [&](const int k) { return sbase + S::OFF_V + (s + 2 * k) * 8192; };
if constexpr (LOOP == 4) {
static_assert(S::TRICKLE, "LOOP 4 is the trickle-issue loop");
const uint32_t su = __shfl_sync(~0u, s, 0), hu = __shfl_sync(~0u, h, 0), wu = __shfl_sync(~0u, w, 0);
const uint32_t sb = __shfl_sync(~0u, sbase, 0), unt = __shfl_sync(~0u, ntiles, 0);
const int kmask = __shfl_sync(~0u, max(0, ((min(n, seq - attend_c0 + 1) >> 6) - (int)su + 1) >> 1), 0);
const uint32_t uql = desc_lo(sb + S::OFF_QL);
const uint32_t uq = desc_lo(sb + S::OFF_Q + (S::HEAD ? 0 : hu * 64)), vtb = sb + S::OFF_VH + (S::HEAD ? su : 2 * su + hu) * 2 * TCL8_VT;
const uint32_t ul = ((vtb & 0x3FFFF) >> 4) | (8u << 16), wbar = 3 + (S::HEAD ? su : 2 * su + hu), lbar = 7 + (S::HEAD ? su : 2 * su + hu);
uint32_t uk = desc_lo(sb + (S::HEAD ? 0 : hu * 64)) + su * (S::RB * 4);
const int mi = lane >> 3, ri = lane & 7, key = 16 * wu + 8 * (mi & 1) + ri;
uint32_t vsrc = sb + S::OFF_V + su * (64 * S::RB) + key * S::RB + ((((S::HEAD ? 0 : 4 * hu) + (mi >> 1)) ^ (S::HEAD ? (lane >> 1) & 3 : lane & 7)) << 4);
const uint32_t doff = vtb + ((ri >> 2) * 528 + wu * 128 + (((2 * ri) & 7) << 4) + (mi & 1) * 16 + (mi >> 1) * 1056);
auto vtr = [&](const uint32_t dst) {
#pragma unroll
for (int c = 0; c < 4; c += 2) {
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(c ? vsrc ^ 32u : vsrc));
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(dst + c * 1056),
"r"(prmt(r0, r1, 0x6420)), "r"(prmt(r0, r1, 0x7531)),
"r"(prmt(r2, r3, 0x6420)), "r"(prmt(r2, r3, 0x7531)) : "memory");
}
};
int irow = 64 * (int)su + lr8 + 128 * LA;
const uint32_t idst = sb + (64 * (int)su + lr8) * S::RB + (((S::HEAD ? chunk & 3 : chunk) ^ (S::HEAD ? (lr8 >> 1) & 3 : lr8 & 7)) << 4);
uint32_t ipg = sb + S::OFF_PG + irow * 4;
const uint8_t *kcc, *vcc;
asm volatile("mov.b64 %0, %1;" : "=l"(kcc) : "l"(kc + chunk * 16));
asm volatile("mov.b64 %0, %1;" : "=l"(vcc) : "l"(vc + chunk * 16));
auto issue_u = [&](const uint32_t kn) {
if (kn < NTU) {
#pragma unroll
for (int e = 0; e < 2; ++e) {
if (irow + 32 * e < n_c) {
int pg0;
asm volatile("ld.shared.b32 %0, [%1];" : "=r"(pg0) : "r"(ipg + 128 * e));
const uint32_t dst = idst + (kn % S::RING) * (128 * S::RB) + (32 * S::RB) * e;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(kcc + (int64_t)pg0 * 128));
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + S::OFF_V), "l"(vcc + (int64_t)pg0 * 128));
}
}
}
irow += 128;
ipg += 512;
asm volatile("cp.async.commit_group;\n" ::);
};
auto land_u = [&]() {
cp_wait<LA>();
if constexpr (!S::M63_DIRECT_GLOBAL) fence_async();
named_sync(lbar, 128);
};
if (unt != 0) {
uint32_t s16[16], p[8];
float has[2] = {0.f, 0.f};
const uint32_t sl2 = h2pack(sl);
issue_u(LA);
land_u();
G5S(2) G5C(8)
qk_head16x(s16, uq, uql, uk);
vtr(doff);
wg_wait<0>();
#pragma unroll
for (uint32_t k = 0; k < NTU; ++k) {
if (k >= unt) break;
if (k + 1 < unt) issue_u(k + 1 + LA);
const bool m = (int)k >= kmask;
if (m) {
const int kr = 64 * ((int)su + 2 * (int)k);
#pragma unroll
for (int g8 = 0; g8 < 8; ++g8)
#pragma unroll
for (int kk = 0; kk < 2; ++kk)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int idx = kr + 8 * g8 + 2 * t + e;
if (!(idx < n && attend_c0 + idx <= seq + 2 * (int)wu + kk))
s16[2 * g8 + kk] = e ? (s16[2 * g8 + kk] & 0xFFFFu) | 0xFC000000u : (s16[2 * g8 + kk] & 0xFFFF0000u) | 0xFC00u;
}
}
if (k == 0) softmax_head16<true>(s16, p, nb, has, o, sl2, true);
else softmax_head16<false>(s16, p, nb, has, o, sl2, m);
fence_async();
named_sync(wbar, 128);
pv_fp8_lo(o, p, ul + (k & 1) * (TCL8_VT >> 4));
if (k + 1 < unt) {
land_u();
const bool wrap = (k + 1) % S::RING == 0;
uk = wrap ? uk - (S::RING - 1) * 8 * S::RB : uk + 8 * S::RB;
vsrc = wrap ? vsrc - (S::RING - 1) * 128 * S::RB : vsrc + 128 * S::RB;
qk_head16x(s16, uq, uql, uk);
""" + _FULL_CLUSTER_KERNEL_BODY_2 + r"""} else if constexpr (S::HEAD) {
static_assert(2*TCL8_VT >= 9*128*8);
float2* X = reinterpret_cast<float2*>(smem + S::OFF_VH + wg*2*TCL8_VT);
const int u = tid & 127;
named_sync(3 + wg, 128);
if (s == 0) {
#pragma unroll
for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j+2],o[4*j+3]);
X[128*8+u]=make_float2(lsum[1]>0.f ? -nb[1] : -1e30f,lsum[1]);
} else {
#pragma unroll
for (int j=0;j<8;++j) X[128*j+u]=make_float2(o[4*j],o[4*j+1]);
X[128*8+u]=make_float2(lsum[0]>0.f ? -nb[0] : -1e30f,lsum[0]);
}
named_sync(12+h,256);
const float2* Y = reinterpret_cast<const float2*>(smem+S::OFF_VH+(wg^1)*2*TCL8_VT);
float2 peer[9];
#pragma unroll
for(int j=0;j<9;++j) peer[j]=Y[128*j+u];
auto publish = [&](auto owned) {
constexpr int K = decltype(owned)::value;
const float own_m=lsum[K]>0.f ? -nb[K] : -1e30f;
const float m0=K==0 ? own_m : peer[8].x;
const float m1=K==0 ? peer[8].x : own_m;
const float l0=K==0 ? lsum[K] : peer[8].y;
const float l1=K==0 ? peer[8].y : lsum[K];
const float M=fmaxf(m0,m1);
float f0=exp2f(m0-M),f1=exp2f(m1-M);
const float lc=l0*f0+l1*f1;
const float inv=lc>0.f ? 1.f/lc : 0.f;
f0*=inv;f1*=inv;
uint32_t packed[8];
#pragma unroll
for(int j=0;j<8;++j) {
const float x0=K==0 ? o[4*j+2*K] : peer[j].x;
const float y0=K==0 ? o[4*j+2*K+1] : peer[j].y;
const float x1=K==0 ? peer[j].x : o[4*j+2*K];
const float y1=K==0 ? peer[j].y : o[4*j+2*K+1];
packed[j]=pack_f16x2(x0*f0+x1*f1,y0*f0+y1*f1);
}
const int R=(2*w+K)*16+h*8+g;
const int64_t global_row=((int64_t)b*(G/2)+gi/2)*ROWS+R;
#pragma unroll
for(int base=0;base<8;base+=4) {
if(G!=256) {
#pragma unroll
for(int j=0;j<4;j+=2) {
const uint32_t v=(t&1)?packed[base+j]:packed[base+j+1];
const uint32_t other=__shfl_xor_sync(0xffffffffu,v,1);
if(t&1)packed[base+j]=other;else packed[base+j+1]=other;
}
#pragma unroll
for(int j=0;j<2;++j) {
const uint32_t v=(t&2)?packed[base+j]:packed[base+j+2];
const uint32_t other=__shfl_xor_sync(0xffffffffu,v,2);
if(t&2)packed[base+j]=other;else packed[base+j+2]=other;
}
}
uint8_t* dst=reinterpret_cast<uint8_t*>(po)+global_row*256+16*(base+t);
asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst),
"r"(packed[base]),"r"(packed[base+1]),"r"(packed[base+2]),"r"(packed[base+3]):"memory");
}
if(t==0)pml[global_row]=make_float2(M,lc);
};
if(s==0)publish(std::integral_constant<int,0>{});
else publish(std::integral_constant<int,1>{});
} else {
__syncthreads();
if constexpr (!S::M63_DIRECT_GLOBAL)
asm volatile("barrier.cluster.wait.aligned;\nbarrier.cluster.arrive.release.aligned;\n" ::: "memory");
float4* X = reinterpret_cast<float4*>(smem + S::OFF_X) + (tid & (S::HEAD ? 127 : 255));
if (s == 1) {
#pragma unroll
for (int j = 0; j < 8; ++j) X[(S::HEAD ? 128 : 256) * j] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
X[(S::HEAD ? 128 : 256) * 8] = make_float4(lsum[0] > 0.f ? -nb[0] : -1e30f, lsum[0], lsum[1] > 0.f ? -nb[1] : -1e30f, lsum[1]);
}
__syncthreads();
if constexpr (C == 2 && NMAX == 768 && LOOP == 4 && PUSH == 1) {
G5S(10)
uint32_t packed[2][8];
float row_max[2], row_sum[2];
if (s == 0) {
const float4 ml1 = X[(S::HEAD ? 128 : 256) * 8];
const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
float f0[2], f1[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
const float M = fmaxf(m0, m1[k]);
f0[k] = exp2f(m0 - M);
f1[k] = exp2f(m1[k] - M);
const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
const float inv = lc > 0.f ? 1.f / lc : 0.f;
f0[k] *= inv;
f1[k] *= inv;
row_max[k] = M;
row_sum[k] = lc;
}
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float4 x = X[(S::HEAD ? 128 : 256) * j];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float a = k ? x.z : x.x, b1 = k ? x.w : x.y;
packed[k][j] = pack_f16x2(o[4 * j + 2 * k] * f0[k] + a * f1[k],
o[4 * j + 2 * k + 1] * f0[k] + b1 * f1[k]);
}
}
}
G5S(11)
G5S(12)
if (s == 0) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int R = (2 * w + k) * 16 + h * 8 + g;
const int64_t global_row = ((int64_t)b * (S::HEAD ? G / 2 : G) + (S::HEAD ? gi / 2 : gi)) * ROWS + R;
#pragma unroll
for (int base = 0; base < 8; base += 4) {
if (G != 128 && !(S::HEAD && (G == 256 || G == 264))) {
#pragma unroll
for (int j = 0; j < 4; j += 2) {
const uint32_t v = (t & 1) ? packed[k][base + j] : packed[k][base + j + 1];
const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 1);
if (t & 1) packed[k][base + j] = other;
else packed[k][base + j + 1] = other;
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t v = (t & 2) ? packed[k][base + j] : packed[k][base + j + 2];
const uint32_t other = __shfl_xor_sync(0xffffffffu, v, 2);
if (t & 2) packed[k][base + j] = other;
else packed[k][base + j + 2] = other;
}
}
uint8_t* dst = reinterpret_cast<uint8_t*>(po) + global_row * 256 + 16 * (base + t);
asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
:: "l"(dst), "r"(packed[k][base]), "r"(packed[k][base + 1]),
"r"(packed[k][base + 2]), "r"(packed[k][base + 3]) : "memory");
}
if (t == 0) pml[global_row] = make_float2(row_max[k], row_sum[k]);
}
}
G5S(13)
} else {
if (s == 0) {
const float4 ml1 = X[(S::HEAD ? 128 : 256) * 8];
const float m1[2] = {ml1.x, ml1.z}, l1[2] = {ml1.y, ml1.w};
float f0[2], f1[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const float m0 = lsum[k] > 0.f ? -nb[k] : -1e30f;
const float M = fmaxf(m0, m1[k]);
f0[k] = exp2f(m0 - M);
f1[k] = exp2f(m1[k] - M);
const float lc = lsum[k] * f0[k] + l1[k] * f1[k];
const float inv = lc > 0.f ? 1.f / lc : 0.f;
f0[k] *= inv;
f1[k] *= inv;
const int R = (2 * w + k) * 16 + h * 8 + g;
if (t == 0) reinterpret_cast<float2*>(smem + S::OFF_VH + ROWS * 128)[(R % C) * RPR + R / C] = make_float2(M, lc);
}
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float4 x = X[(S::HEAD ? 128 : 256) * j];
""") + _FULL_CLUSTER_KERNEL_BODY + r"""template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
cudaLaunchConfig_t full_config(int grid, cudaLaunchAttribute* attr) {
using S = FShape<L, C, NMAX, LOOP, PUSH, LA>;
auto kern = full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>;
static bool configured = false;
if (!configured) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
configured = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(S::NTH, 1, 1);
cfg.dynamicSmemBytes = S::SMEM;
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = C;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
add_cpol(cfg, attr);
return cfg;
}
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
int batch, int G, int P, cudaStream_t stream) {
cudaLaunchAttribute attr[3];
cudaLaunchConfig_t cfg = full_config<L, C, NMAX, LOOP, PUSH, LA>(batch * G, attr);
cfg.stream = stream;
if (g_pdl) {
attr[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, full_cluster_kernel<L, C, NMAX, LOOP, PUSH, LA>, (const __nv_bfloat16*)qkv, seq_lens,
page_table, pts, (uint8_t*)kc, (uint8_t*)vc, cache_loc, ksp, vsp, po,
(float2*)pml, qk_scale, G, P);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("full_cluster launch failed: ") + cudaGetErrorString(err));
}
}
""" + _OCCUPANCY_FULL_BLOCK + (r"""template <int NG, int PER, int NC = 128>
__global__ void __launch_bounds__(NG * 16) full_merge_terminal128_kernel(const uint8_t* __restrict__ po, const float2* __restrict__ pml,
const __nv_bfloat16* __restrict__ qkv, const float* __restrict__ vsp, __nv_bfloat16* __restrict__ out, float eps,
int runtime_L, int runtime_ncl) {
constexpr int L=8,ncl=NC;
constexpr int NP=(NC+15)/16;
""" + _FULL_MERGE_TERMINAL128_KERNEL_BODY + r"""float2 ml[NP];
uint2 o[NP];
#pragma unroll
for (int i = 0; i < NP; ++i) {
const int c = pg + 16 * i;
const int64_t r = ((int64_t)(b * NC + c) * 8 + j) * 16 + head;
ml[i] = c < NC ? pml[r] : make_float2(-1e30f,0.f);
o[i] = c < NC ? *reinterpret_cast<const uint2*>(po + r * 256 + 8 * q) : make_uint2(0,0);
}
float M = -1e30f;
#pragma unroll
for (int i = 0; i < NP; ++i) M = fmaxf(M, ml[i].x);
float ls = 0.f;
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < NP; ++i) {
""" + _LAUNCH_MERGE_BLOCK + r"""auto kern = L == 8 && ncl == 132 && tokens == 8 ? full_merge_terminal128_kernel<16, PER, 132> : L == 8 && ncl == 128 && tokens == 8 ? full_merge_terminal128_kernel<16, PER> : full_merge_kernel<NG, PER>;
cudaLaunchAttribute attr[1];
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(tokens * 16, 1, 1);
cfg.blockDim = dim3(L == 8 && (ncl == 128 || ncl == 132) && tokens == 8 ? 256 : NG * 16, 1, 1);
cfg.stream = stream;
cfg.attrs = attr;
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 1;
if (hog) {
static bool configured[3] = {false, false, false};
const int which = L == 8 && tokens == 8 ? (ncl == 132 ? 2 : ncl == 128) : 0;
if (!configured[which]) {
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
configured[which] = true;
}
cfg.dynamicSmemBytes = 120 * 1024;
}
cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)po, (const float2*)pml,
(const __nv_bfloat16*)qkv, vsp, (__nv_bfloat16*)out, eps, L, ncl);
if (err != cudaSuccess) {
cudaGetLastError();
throw std::runtime_error(std::string("full_merge launch failed: ") + cudaGetErrorString(err));
}
}
#define MINST(NG, PER) template void launch_merge<NG, PER>(const float*, const float*, const void*, const float*, void*, \
float, int, int, int, bool, cudaStream_t);
MINST(8, 9)
#define FINST(L, C, N, LP, PU, LA) template void launch_full<L, C, N, LP, PU, LA>(const void*, const int*, const int*, int, \
void*, void*, const int64_t*, const float*, const float*, float*, float*, float, int, int, int, cudaStream_t); \
template int occupancy_full<L, C, N, LP, PU, LA>();
FINSTANCES
}
"""))
HEAD_FULLC_CPP = (r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
namespace g101f {
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
void launch_full(const void* qkv, const int* seq_lens, const int* page_table, int pts, void* kc, void* vc,
const int64_t* cache_loc, const float* ksp, const float* vsp, float* po, float* pml, float qk_scale,
int batch, int G, int P, cudaStream_t stream);
template <int L, int C, int NMAX, int LOOP, int PUSH, int LA>
int occupancy_full();
template <int NG, int PER>
void launch_merge(const float* po, const float* pml, const void* qkv, const float* vsp, void* out, float eps, int L,
int ncl, int tokens, bool hog, cudaStream_t stream);
}
""" + _FULL_CLUSTER_BLOCK + r"""double eps, int64_t q_len, int64_t ncl, int64_t ng2) {
const int64_t ng = ng2 % 100;
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
const int tokens = out.size(0) * out.size(1);
#define MCALL(NG, PER) if (ng == NG) { g101f::launch_merge<NG, PER>(po.data_ptr<float>(), \
pml.data_ptr<float>(), qkv.data_ptr(), v_scale.data_ptr<float>(), out.data_ptr(), (float)eps, (int)q_len, \
(int)ncl, tokens, ng2 >= 200, stream); return; }
MCALL(8, 9)
throw std::runtime_error("no full_merge instance");
}
int64_t full_occupancy(int64_t q_len, int64_t cluster, int64_t nmax, int64_t loop, int64_t push, int64_t la) {
#define OCALL(L, C, N, LP, PU, LA) if (q_len == L && cluster == C && nmax == N && loop == LP && push == PU && la == LA) \
return g101f::occupancy_full<L, C, N, LP, PU, LA>();
OCALLS
throw std::runtime_error("no full_cluster instance");
}
""")
HEAD_TCL8_SRC = ((r"""
constexpr int TCL8_VT = 4752;
constexpr float RESC_TO = 0.f, RESC_AT = 8.f;
__device__ __forceinline__ uint64_t desc_il(uint32_t addr) {
return (uint64_t(33u) << 32) | ((addr & 0x3FFFF) >> 4) | (8u << 16);
}
""" + _PRMT_BLOCK + r"""__device__ __forceinline__ void pv_fp8_lo(float* o, const uint32_t* p, uint32_t v_lo) {
wg_fence();
wgmma_e4m3_n72_rs(o, p, (uint64_t(33u) << 32) | v_lo);
wgmma_e4m3_n72_rs(o, p + 4, (uint64_t(33u) << 32) | (v_lo + 16));
wg_commit();
}
__device__ __forceinline__ bool elect_one() {
uint32_t e;
asm volatile("{\n.reg .pred p;\nelect.sync _|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(e));
return e != 0;
}
""" + _SOFTMAX_FP8_BLOCK + r"""__device__ __forceinline__ void wgmma_e4m3_f16acc(uint32_t* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1;\n}\n"
: "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
"+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
: "l"(da), "l"(db), "r"(acc));
}
__device__ __forceinline__ uint32_t h2pack(float x) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
return r;
}
__device__ __forceinline__ uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) {
uint32_t r;
asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ float hmax_lohi(uint32_t v) {
const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
return fmaxf(f.x, f.y);
}
__device__ __forceinline__ uint32_t hfma2_sat(uint32_t a, uint32_t b, uint32_t c) {
uint32_t r;
asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
return r;
}
constexpr float RL_TO = 2.125f, RL_AT = 8.75f;
template<bool FIRST>
__device__ __forceinline__ void softmax_head16(uint32_t* s, uint32_t* p, float* nb, float* has, float* o, uint32_t sl2, bool force) {
const float slf = __low2float(*reinterpret_cast<const __half2*>(&sl2));
float mx[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const uint32_t a = hmax2(hmax2(s[k], s[2 + k]), hmax2(s[4 + k], s[6 + k]));
const uint32_t b = hmax2(hmax2(s[8 + k], s[10 + k]), hmax2(s[12 + k], s[14 + k]));
mx[k] = fmaf(hmax_lohi(hmax2(a, b)), slf, nb[k]);
}
if (__any_sync(0xffffffff, force || mx[0] > RL_AT || mx[1] > RL_AT)) {
#pragma unroll
for (int k = 0; k < 2; ++k) {
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 1));
mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffff, mx[k], 2));
const bool vis = mx[k] != -CUDART_INF_F;
const float d = (FIRST ? vis : mx[k] > RL_AT) ? mx[k] - RL_TO : 0.f;
const float nbn = 16.f * __half2float(__float2half_ru((nb[k] - d + 7.f) * 0.0625f)) - 7.f;
const float alpha = exp2f(nbn - nb[k]);
if (vis) has[k] = 1.f;
nb[k] = nbn;
#pragma unroll
for (int g = 0; g < 9; ++g) { if constexpr (!FIRST) { o[4 * g + 2 * k] *= alpha; o[4 * g + 2 * k + 1] *= alpha; } }
}
}
const uint32_t a2 = h2pack(slf * 0.0625f);
const uint32_t c2[2] = {h2pack((nb[0] + 7.f) * 0.0625f), h2pack((nb[1] + 7.f) * 0.0625f)};
#pragma unroll
for (int j = 0; j < 16; ++j) s[j] = hfma2(hfma2_sat(s[j], a2, c2[j & 1]), 0x58005800u, 0x66006600u);
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const uint32_t* x = s + 8 * kk;
p[4 * kk] = prmt(x[0], x[2], 0x6420);
p[4 * kk + 1] = prmt(x[1], x[3], 0x6420);
p[4 * kk + 2] = prmt(x[4], x[6], 0x6420);
p[4 * kk + 3] = prmt(x[5], x[7], 0x6420);
}
}
template<bool FIRST>
__device__ __forceinline__ void vt_e4m3_warp(uint32_t vs, uint32_t vt, int h, int w, int lane) {
const int mi = lane >> 3, ri = lane & 7, t = lane & 3, j = lane >> 2;
const int key = 16 * w + 8 * (mi & 1) + ri;
#pragma unroll
for (int c = 0; c < 4; c += 2) {
const int chunk = c + (mi >> 1);
const uint32_t src = vs + key * 128 + (((4 * h + chunk) ^ (key & 7)) << 4);
uint32_t r0, r1, r2, r3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(src));
#pragma unroll
for (int cc = 0; cc < 2; ++cc) {
const uint32_t a = cc ? r2 : r0, b = cc ? r3 : r1;
const int d = 16 * (c + cc) + 2 * j;
const uint32_t dst = vt + ((d >> 3) * 528 + w * 128) + ((d & 7) << 4) + 4 * t;
""") + _TCL8_RUN_BLOCK)
def _head_module():
 insts = [(8,2,768,4,1,1)]
 src = (HEAD_FULLC_SRC.replace("TCL8_BLOCK", HEAD_TCL8_SRC)
 .replace("FINSTANCES", " ".join(f"FINST{i}" for i in insts))
 .replace("{QREGS}", "{" + ", ".join(f"%{i}" for i in range(32)) + "}")
 .replace("QCONS", ", ".join(f'"+f"(d[{i}])' for i in range(32)))
 .replace("{OREGS}", "{" + ", ".join(f"%{i}" for i in range(36)) + "}")
 .replace("OCONS", ", ".join(f'"+f"(d[{i}])' for i in range(36))))
 cpp = (HEAD_FULLC_CPP.replace("FCALLS", " ".join(f"FCALL{i}" for i in insts))
 .replace("OCALLS", " ".join(f"OCALL{i}" for i in insts)) + "\nvoid set_pdl(bool on);\nvoid set_cpol(int64_t p);\n")
 return _unit(
 name="okc_attention_headfull_v61x",
 cpp_sources=[cpp],
 cuda_sources=[src],
 functions=["full_cluster", "full_merge", "full_occupancy", "set_pdl", "set_cpol"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 )


_HEAD_ENABLED = True
_full_parent = _full_cluster

_HEAD_WAVES = {}


def _head_waves(device):
 if device not in _HEAD_WAVES:
  _HEAD_WAVES[device] = torch.cuda.get_device_properties(device).multi_processor_count // 2
 return _HEAD_WAVES[device]


def _full_head(data,cfg):
 qkv,pt=data["qkv"],data["page_table"]
 G=256;nc=128;L=8;device=qkv.device
 po=torch.empty((1,nc,128,64),dtype=torch.float32,device=device)
 ml=torch.empty((1,nc,128,2),dtype=torch.float32,device=device)
 _HEAD.set_cpol(0)
 _HEAD.full_cluster(qkv,data["seq_lens"],pt,data["k_cache"],data["v_cache"],data["cache_loc"],
 data["k_scale"],data["v_scale"],po,ml,cfg["sm_scale"]*cfg["qk_scale_factor"]*LOG2E,
 8,2,768,4,1,1,G,_head_waves(device))
 out=torch.empty((1,8,1024),dtype=torch.bfloat16,device=device)
 _FULLC.full_merge(po,ml,qkv,data["v_scale"],out,RMS_EPS,8,nc,208)
 return out

def _full_cluster(data,cfg):
 if (_HEAD_ENABLED and cfg["batch"]==1 and cfg["q_len"]==8
 and _full_grid(data["page_table"].shape[1],8,2,640)<=128):
  return _full_head(data,cfg)
 return _full_parent(data,cfg)

ATTN_PDL = False


def _attn_set_pdl(on):
 for _m in (_V, _STREAM, _VSLIDE, _FULLC, _D, _HEAD):
  _m.set_pdl(on)


_V_POL = None


def _prewarm():
 device = torch.device("cuda", torch.cuda.current_device())
 _inv_freq(ROPE_THETA, device)
 for batch in (16, 32):
  _flat_work(device, batch, FLAT_CONFIGS[FLAT_ROUTE[batch]][0])
  _vflat_work(device, batch, 8, VFLAT_CONFIGS[batch])
  _v_table(device, _v_grid(device), batch)
 _d_grid(device, DVARIANT)
 torch.cuda.synchronize()


def _attention_fused(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 tokens = batch * length
 qkv = data["qkv"].view(tokens, -1)
 device = qkv.device
 if (cfg["window"] == 2048 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and cfg["page_size"] == 1 and length == 1):
  return _slide_decode(data, cfg)
 if (cfg["window"] == 2048 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and cfg["page_size"] == 1 and length == 8):
  return _slide_verify(data, cfg)
 if (cfg["window"] and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and _slide_config(batch, length) is not None):
  return _slide(data, cfg)
 if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and cfg["page_size"] == 1 and batch < 8):
  return _full_cluster(data, cfg)
 if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and batch < 8 and length == 1):
  return _full_small(data, cfg)
 if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and length == 8 and batch <= 64):
  return _verify(data, cfg)
 if (cfg["window"] == 0 and hq == 16 and hkv == 2 and d == 64 and qkv.shape[-1] == QKV_WIDTH
 and length == 1 and DECODE_SK_MIN_BATCH <= batch <= 64):
  return _decode_sk(data, cfg)
 return None


ATTN_BUILDS = {"_D": _d_module, "_FULLC": _fullc_module, "_HEAD": _head_module, "_STREAM": _stream_module, "_V": _v_module, "_VSLIDE": _vslide_module}


LOCAL_COUNT = 32
SKINNY_MAX_M = 32
JT = 8
NBUF = 2
CHB = 8
KS = {1: (2, 8), 8: (8, 8), 16: (4, 8), 32: (2, 8)}
CLAIM_MAX_M = 1
MOE_PDL = False

CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace {
constexpr int KD = 4096;
constexpr int NW = 16;
constexpr int NT = NW * 32;
#ifdef SCALE_TABLE
constexpr bool SC6 = false;
#else
constexpr bool SC6 = true;
#endif
constexpr int UNIT16 = (SC6 ? 35840 : 36864) / 16;
constexpr int NCH = 64 / CHB;
constexpr int CHUNK16 = CHB * (SC6 ? 35 : 36);
constexpr int XP = KD + 8;
constexpr int MAXJ = 64;
constexpr int NC = (JT + 7) / 8;
#ifdef SCALE_TABLE
__device__ __forceinline__ uint32_t sdup(const uint32_t* lut, uint32_t sw, int byte) { return lut[(sw >> (8 * byte)) & 0xFFu]; }
__device__ __forceinline__ uint32_t spair(const uint32_t* lut, uint32_t w, int hi) {
return (__ldg(lut + ((w >> (16 * hi)) & 0xFFu)) & 0xFFFFu) | (__ldg(lut + ((w >> (16 * hi + 8)) & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t spair_sh(const uint32_t* lut, uint32_t w, int hi) {
return (lut[(w >> (16 * hi)) & 0xFFu] & 0xFFFFu) | (lut[(w >> (16 * hi + 8)) & 0xFFu] << 16);
}
#else
__device__ __forceinline__ uint32_t sdup(const uint32_t*, uint32_t sw, int byte) {
return __byte_perm(sw, 0u, byte ? 0x4141 : 0x4040) * 16u + 0x77807780u;
}
__device__ __forceinline__ uint32_t spair(const uint32_t*, uint32_t w, int hi) {
return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * 16u + 0x77807780u;
}
__device__ __forceinline__ uint32_t spair_sh(const uint32_t* lut, uint32_t w, int hi) { return spair(lut, w, hi); }
#endif
__device__ __forceinline__ uint32_t p6(uint32_t v, uint32_t c) {
uint32_t r;
asm("lop3.b32 %0, %1, 0x03F003F0, %2, 0xE2;" : "=r"(r) : "r"(v), "r"(c));
return r;
}
#define LD6(P, Q) { scw.x = *reinterpret_cast<const uint32_t*>(P + lane * 4); scw.y = *reinterpret_cast<const uint16_t*>(Q + lane * 2); }
__device__ __forceinline__ uint32_t n6(uint32_t lo, uint32_t hi) {
uint32_t r;
asm("lop3.b32 %0, %1, 0x00F000F0, %2, 0xE2;" : "=r"(r) : "r"(lo), "r"(hi));
return r;
}
__device__ __forceinline__ uint32_t v6(const uint32_t* scw, int k) {
return k == 6 ? n6(scw[0] << 4, scw[2] << 8) : k == 7 ? n6(scw[1] << 4, scw[2] << 6) : (k & 1) ? scw[k >> 1] >> 6 : scw[k >> 1];
}
__device__ __forceinline__ uint32_t g6(uint32_t w, uint32_t t, int b) {
return b == 0 ? w : b == 1 ? w >> 6 : b == 2 ? n6(w << 4, t) : t >> 6;
}
struct Params {
const uint4* w; const float* gs; const uint32_t* lut; const int* topk; const __nv_bfloat16* src;
__nv_bfloat16* inter; float* ybuf; float* ss; const __nv_bfloat16* nw; const float* topw; __nv_bfloat16* out;
float* rowss;
int M, lo;
};
struct ParamsR : Params { int* rflag; };
struct Shared {
uint32_t lut[256];
int wc[NW][32];
int jexp[MAXJ], jstart[MAXJ], jcnt[MAXJ];
float jsc[MAXJ];
__align__(16) float nws[MAXJ * 256 / 128 * 16];
int njob;
short rtok[NT];
short pos[NT];
float rstd[32];
};
constexpr int RED_FLOATS = 2 * NW * NC * 128;
constexpr size_t SH_BYTES = (sizeof(Shared) + 15) / 16 * 16;
constexpr size_t SMEM = SH_BYTES + RED_FLOATS * 4 + (size_t)2 * JT * XP * 2;
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint32_t ldg_stream1(const uint32_t* p) {
uint32_t r;
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
return r;
}
__device__ __forceinline__ uint2 ldg_stream2(const uint2* p) {
uint2 r;
asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
return r;
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dq(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
constexpr uint32_t M = 0x81C081C0u;
const uint32_t ax = __funnelshift_l(q, q, 3), bx = q ^ ax;
r0 = q & M;
r1 = ax & M;
r2 = (bx * 32u) & M;
r3 = __funnelshift_l(bx, bx, 11) & M;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <bool CG>
__device__ void route(const Params& p, Shared& S) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const uint32_t lv = tid < 256 ? __ldg(p.lut + tid) : 0u;
const float gsl = tid < 32 ? 128.f * __ldg(p.gs + tid) : 0.f;
int e = -1;
if (tid < p.M * 8) {
const int v = (CG ? __ldcg(p.topk + tid) : __ldg(p.topk + tid)) - p.lo;
e = (v >= 0 && v < 32) ? v : -1;
}
const unsigned peers = __match_any_sync(0xffffffffu, e);
const int rank = __popc(peers & ((1u << lane) - 1));
if (tid < 256) S.lut[tid] = lv;
S.wc[warp][lane] = 0;
__syncthreads();
if (e >= 0 && rank == 0) S.wc[warp][e] = __popc(peers);
__syncthreads();
if (warp == 0) {
int c[NW], tot = 0;
#pragma unroll
for (int w = 0; w < NW; ++w) { c[w] = S.wc[w][lane]; tot += c[w]; }
int incl = tot;
const int nj = (tot + JT - 1) / JT;
int jincl = nj;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, jincl, d);
if (lane >= d) { incl += a; jincl += b; }
}
const int off = incl - tot, j0 = jincl - nj;
int o = off;
#pragma unroll
for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o; o += c[w]; }
for (int q = 0; q < nj; ++q) {
const int a = q * tot / nj, b = (q + 1) * tot / nj;
S.jexp[j0 + q] = lane; S.jstart[j0 + q] = off + a; S.jcnt[j0 + q] = b - a; S.jsc[j0 + q] = gsl;
}
if (lane == 31) S.njob = jincl;
}
__syncthreads();
int ps = -1;
if (e >= 0) { ps = S.wc[warp][e] + rank; S.rtok[ps] = (short)(tid >> 3); }
S.pos[tid] = (short)ps;
__syncthreads();
}
template <int P, int KS, bool ROT, bool R>
__device__ __forceinline__ void phase_body(Params p, int* const rf) {
constexpr int UPJ = P == 0 ? 512 : 256;
constexpr int NG = NW / KS, CPW = NCH / KS;
extern __shared__ __align__(16) unsigned char smraw[];
Shared& S = *reinterpret_cast<Shared*>(smraw);
float* red = reinterpret_cast<float*>(smraw + SH_BYTES);
__nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(red + RED_FLOATS);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
const int gi = warp / KS, wk = warp % KS;
const bool early = P == 0 && ROT && R && rf != nullptr;
if (early) {
if (tid == 0) {
int f;
do asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(rf) : "memory");
while (f == 0);
}
__syncthreads();
} else {
if (P == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}
route<P == 0 && ROT && R>(p, S);
if (P == 0 && !early && blockIdx.x == 0 && tid < p.M * 8) p.ss[tid] = 0.f;
const int U = S.njob * UPJ, G = gridDim.x;
const int v0 = (int)((long long)blockIdx.x * U / G), v1 = (int)((long long)(blockIdx.x + 1) * U / G);
const int nu = v1 - v0 > gi ? (v1 - v0 - gi + NG - 1) / NG : 0;
const int nq = nu * CPW;
const int len = v1 - v0;
if (P == 1) {
if (tid < len) {
cp_async16(&S.nws[tid * 16 + 8], p.nw + ((v0 + tid) % UPJ) * 16);
cp_async16(&S.nws[tid * 16 + 12], p.nw + ((v0 + tid) % UPJ) * 16 + 8);
}
}
int rot = 0;
if (ROT && len > 0) {
const int jb = v0 / UPJ;
if ((v1 - 1) / UPJ == jb && jb > 0 && S.jexp[jb] == S.jexp[jb - 1]) {
int ja = jb - 1;
while (ja > 0 && S.jexp[ja - 1] == S.jexp[jb]) --ja;
const int pp = v0 - jb * UPJ;
const long long a = (long long)ja * UPJ + pp;
const long long cb = (a * G + U - 1) / U;
const int B = (int)(cb * U / G - (long long)ja * UPJ);
rot = B < pp + len ? B - pp : 0;
}
}
auto unit = [&](int iu) {
const int w = gi + NG * iu + rot;
return v0 + (ROT && w >= len ? w - len : w);
};
uint4 buf[NBUF][CHB + 1];
auto load = [&](uint4 (&b)[CHB + 1], int q) {
const int v = unit(q / CPW), c = wk * CPW + q % CPW;
const uint4* base = p.w + (size_t)(S.jexp[v / UPJ] * UPJ + v % UPJ) * UNIT16 + c * CHUNK16;
#pragma unroll
for (int k = 0; k < CHB; ++k) b[k] = ldg_stream(base + k * 32 + lane);
if constexpr (SC6) {
const uint2 v2 = ldg_stream2(reinterpret_cast<const uint2*>(base + CHB * 32) + lane);
b[CHB].x = v2.x; b[CHB].y = v2.y;
b[CHB].z = ldg_stream1(reinterpret_cast<const uint32_t*>(base + CHB * 32 + 16) + lane);
} else {
b[CHB] = ldg_stream(base + CHB * 32 + lane);
}
};
const int jA = v1 > v0 ? v0 / UPJ : 0, jB = v1 > v0 ? (v1 - 1) / UPJ : -1;
auto stage = [&]() {
for (int jj = jA; jj <= jB; ++jj) {
const int T = S.jcnt[jj], js = S.jstart[jj];
__nv_bfloat16* xd = xs + (jj - jA) * JT * XP;
for (int i = tid; i < T * (KD / 8); i += NT) {
const int n = i / (KD / 8), c = i % (KD / 8);
const int row = P == 0 ? (int)S.rtok[js + n] : js + n;
cp_async16(xd + n * XP + c * 8, p.src + (size_t)row * KD + c * 8);
}
}
};
if (P == 0 && !early) stage();
#pragma unroll
for (int i = 0; i < NBUF - 1; ++i)
if (i < nq) load(buf[i], i);
if (early) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
if (blockIdx.x == 0 && tid < p.M * 8) p.ss[tid] = 0.f;
stage();
}
if (P == 1) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (p.rowss && blockIdx.x == 0 && tid < p.M) p.rowss[tid] = 0.f;
if (ROT && R && rf && blockIdx.x == 0 && tid == 0) *rf = 0;
stage();
}
if (P == 0 && tid < 32) S.rstd[tid] = p.rowss && tid < p.M ? rsqrtf(__ldcg(p.rowss + tid) * (1.f / KD) + 1e-5f) : 1.f;
asm volatile("cp.async.wait_all;\n" ::: "memory");
if (P == 1 && tid < len) {
const uint4 h0 = *reinterpret_cast<const uint4*>(&S.nws[tid * 16 + 8]), h1 = *reinterpret_cast<const uint4*>(&S.nws[tid * 16 + 12]);
const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
for (int i = 0; i < 4; ++i)
*reinterpret_cast<float4*>(&S.nws[tid * 16 + 4 * i]) = make_float4(1.f + __uint_as_float(hw[2 * i] << 16), 1.f + __uint_as_float(hw[2 * i] & 0xffff0000u),
1.f + __uint_as_float(hw[2 * i + 1] << 16), 1.f + __uint_as_float(hw[2 * i + 1] & 0xffff0000u));
}
__syncthreads();
float acc[NC][4];
#pragma unroll
for (int nc = 0; nc < NC; ++nc) acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.f;
float* gred = red + gi * (2 * KS * NC * 128);
uint32_t sc6 = 0x7C007C00u;
for (int q0 = 0; q0 < nq; q0 += NBUF) {
#pragma unroll
for (int i = 0; i < NBUF; ++i) {
const int q = q0 + i;
if (q < nq) {
if (q + NBUF - 1 < nq) load(buf[(i + NBUF - 1) % NBUF], q + NBUF - 1);
const int iu = q / CPW, v = unit(iu), c = wk * CPW + q % CPW;
const int j = v / UPJ, u = v % UPJ, T = S.jcnt[j], ncj = (T + 7) >> 3;
const __nv_bfloat16* xl = xs + (j - jA) * JT * XP + g * XP + c * (64 * CHB) + t * 16;
const uint4 (&b)[CHB + 1] = buf[i];
const uint32_t* scw = &b[CHB].x;
#pragma unroll
for (int k = 0; k < CHB; ++k) {
const uint32_t sp = SC6 ? p6(v6(scw, k), sc6) : spair_sh(S.lut, scw[k >> 1], k & 1);
sc6 = sp;
const __nv_bfloat162 spb = *reinterpret_cast<const __nv_bfloat162*>(&sp);
const __nv_bfloat162 s0b = __low2bfloat162(spb), s1b = __high2bfloat162(spb);
const uint32_t s0 = *reinterpret_cast<const uint32_t*>(&s0b), s1 = *reinterpret_cast<const uint32_t*>(&s1b);
uint4 xa[NC][2];
#pragma unroll
for (int nc = 0; nc < NC; ++nc) {
if (NC == 1 || nc < ncj) {
const uint4* xp = reinterpret_cast<const uint4*>(xl + nc * 8 * XP + k * 64);
xa[nc][0] = xp[0]; xa[nc][1] = xp[1];
}
}
const uint32_t* qw = &b[k].x;
#pragma unroll
for (int s = 0; s < 4; ++s) {
uint32_t r0, r1, r2, r3;
dq(qw[s], r0, r1, r2, r3);
r0 = bmul(r0, s0); r1 = bmul(r1, s1); r2 = bmul(r2, s0); r3 = bmul(r3, s1);
#pragma unroll
for (int nc = 0; nc < NC; ++nc) {
if (NC == 1 || nc < ncj) {
const uint32_t* xw = &xa[nc][s >> 1].x;
mma(acc[nc], r0, r1, r2, r3, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
}
}
}
}
if (q % CPW == CPW - 1) {
float* rb = gred + (iu & 1) * (KS * NC * 128);
#pragma unroll
for (int nc = 0; nc < NC; ++nc) {
if (NC == 1 || nc < ncj) *reinterpret_cast<float4*>(&rb[((wk * NC + nc) * 32 + lane) * 4]) =
make_float4(acc[nc][0], acc[nc][1], acc[nc][2], acc[nc][3]);
acc[nc][0] = acc[nc][1] = acc[nc][2] = acc[nc][3] = 0.f;
}
if (KS > 1) asm volatile("bar.sync %0, %1;\n" ::"r"(1 + gi), "r"(KS * 32) : "memory");
else __syncwarp();
const int js = S.jstart[j];
const float sc = S.jsc[j];
const int gt = wk * 32 + lane;
if (P == 0) {
for (int o = gt; o < ncj * 64; o += KS * 32) {
const int nc = o >> 6, n = (o >> 3) & 7, gg = o & 7, tok = nc * 8 + n;
if (tok < T) {
const int L = 4 * gg + (n >> 1), cc = n & 1;
float ga = 0.f, up = 0.f;
#pragma unroll
for (int w = 0; w < KS; ++w) {
ga += rb[((w * NC + nc) * 32 + L) * 4 + cc];
up += rb[((w * NC + nc) * 32 + L) * 4 + 2 + cc];
}
const float rs = sc * S.rstd[S.rtok[js + tok]];
ga *= rs; up *= rs;
p.inter[(size_t)(js + tok) * KD + u * 8 + gg] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up);
}
}
} else {
for (int o = gt; o < ncj * 128; o += KS * 32) {
const int nc = o >> 7, n = (o >> 4) & 7, r = o & 15, tok = nc * 8 + n;
const int L = 4 * (r & 7) + (n >> 1), cc = (r >> 3) * 2 + (n & 1);
float y = 0.f;
#pragma unroll
for (int w = 0; w < KS; ++w) y += rb[((w * NC + nc) * 32 + L) * 4 + cc];
y *= sc * S.nws[(v - v0) * 16 + r];
float sq = 0.f;
if (tok < T) { p.ybuf[(size_t)(js + tok) * KD + u * 16 + r] = y; sq = y * y; }
sq += __shfl_xor_sync(0xffffffffu, sq, 8);
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 2);
sq += __shfl_xor_sync(0xffffffffu, sq, 1);
if (r == 0 && tok < T) atomicAdd(&p.ss[js + tok], sq);
}
}
}
}
}
}
}
template <int P, int KS, bool ROT = false>
__global__ void __launch_bounds__(NT, 1) phase_kernel(Params p) { phase_body<P, KS, ROT, false>(p, nullptr); }
template <int P, int KS>
__global__ void __launch_bounds__(NT, 1) phase_kernel_r(const ParamsR __grid_constant__ p) { phase_body<P, KS, true, true>(p, p.rflag); }
template __global__ void phase_kernel_r<0, 4>(const ParamsR __grid_constant__);
template __global__ void phase_kernel_r<1, 8>(const ParamsR __grid_constant__);
__global__ void __launch_bounds__(256) combine_kernel(Params p) {
__shared__ int es[8];
if (p.M != 8) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const int tid = threadIdx.x, tk = blockIdx.x >> 2, h4 = (blockIdx.x & 3) * 256 + tid;
int ej = -1;
if (tid < p.M * 8) {
const int v = __ldg(p.topk + tid) - p.lo;
ej = (v >= 0 && v < 32) ? v : -1;
}
if (tid >= tk * 8 && tid < tk * 8 + 8) es[tid - tk * 8] = ej;
__syncthreads();
int ps[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int i = tk * 8 + s, ei = es[s];
const int r = __syncthreads_count(ej >= 0 && (ej < ei || (ej == ei && tid < i)));
ps[s] = ei < 0 ? -1 : r;
}
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (p.M == 8) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (ps[s] >= 0) {
const float cf = __ldcg(p.topw + tk * 8 + s) * rsqrtf(__ldcg(p.ss + ps[s]) * (1.f / KD) + 1e-8f);
const float4 y = __ldcg(reinterpret_cast<const float4*>(p.ybuf) + (size_t)ps[s] * (KD / 4) + h4);
a.x += cf * y.x; a.y += cf * y.y; a.z += cf * y.z; a.w += cf * y.w;
}
}
__nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
uint2 o; o.x = *reinterpret_cast<uint32_t*>(&lo); o.y = *reinterpret_cast<uint32_t*>(&hi);
reinterpret_cast<uint2*>(p.out)[(size_t)tk * (KD / 4) + h4] = o;
}
template <typename K, typename... A>
void launch(K kern, int grid, int block, size_t smem, cudaStream_t st, bool pdl, A... args) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
cudaLaunchKernelEx(&cfg, kern, args...);
}
template <int P>
void launch_phase(int ks, int grid, cudaStream_t st, bool pdl, const Params& p, bool rot, int* rflag) {
constexpr int KR = P == 0 ? 4 : 8;
static bool init = false;
if (!init) {
cudaFuncSetAttribute(phase_kernel<P, KR, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
cudaFuncSetAttribute(phase_kernel_r<P, KR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
cudaFuncSetAttribute(phase_kernel<P, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
cudaFuncSetAttribute(phase_kernel<P, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
cudaFuncSetAttribute(phase_kernel<P, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
cudaFuncSetAttribute(phase_kernel<P, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM);
init = true;
}
if (rot && rflag) launch(phase_kernel_r<P, KR>, grid, NT, SMEM, st, pdl, ParamsR{p, rflag});
else if (rot) launch(phase_kernel<P, KR, true>, grid, NT, SMEM, st, pdl, p);
else if (ks == 1) launch(phase_kernel<P, 1>, grid, NT, SMEM, st, pdl, p);
else if (ks == 2) launch(phase_kernel<P, 2>, grid, NT, SMEM, st, pdl, p);
else if (ks == 4) launch(phase_kernel<P, 4>, grid, NT, SMEM, st, pdl, p);
else launch(phase_kernel<P, 8>, grid, NT, SMEM, st, pdl, p);
}
constexpr int DW = 8;
constexpr int DT = DW * 32;
struct DParams {
const uint4* w; const float* gs; const uint32_t* lut; const int* topk; const __nv_bfloat16* src;
__nv_bfloat16* inter; float* ybuf; const __nv_bfloat16* nw; const float* topw; __nv_bfloat16* out;
int* ctr;
float* rowss;
int M, lo;
};
struct DShared {
float red[2][DW][32][4];
uint32_t lut[256];
int wc[2][32];
int jexp[32], jstart[32], jcnt[32], ejob[32];
short rtok[64], pos[64], ent[64], cps[8][8], cslot[8][8];
int slot[2];
int nroute[8];
float rstd[8];
int njob;
__align__(16) __nv_bfloat16 xrow[DW][512 + 8];
};
__device__ void droute(const DParams& p, DShared& S) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifdef SCALE_TABLE
S.lut[tid] = __ldg(p.lut + tid);
#endif
int e = -1;
if (tid < p.M * 8) {
const int v = __ldg(p.topk + tid) - p.lo;
e = (v >= 0 && v < 32) ? v : -1;
}
unsigned peers = 0;
int rank = 0;
if (warp < 2) {
peers = __match_any_sync(0xffffffffu, e);
rank = __popc(peers & ((1u << lane) - 1));
S.wc[warp][lane] = 0;
}
if (tid < 8) S.nroute[tid] = 0;
__syncthreads();
if (warp < 2 && e >= 0 && rank == 0) S.wc[warp][e] = __popc(peers);
if (e >= 0) atomicAdd(&S.nroute[tid >> 3], 1);
__syncthreads();
if (warp == 0) {
const int c0 = S.wc[0][lane], tot = c0 + S.wc[1][lane], nz = tot > 0;
int incl = tot, jincl = nz;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, jincl, d);
if (lane >= d) { incl += a; jincl += b; }
}
const int off = incl - tot, j = jincl - nz;
S.wc[0][lane] = off; S.wc[1][lane] = off + c0;
S.ejob[lane] = j;
if (nz) { S.jexp[j] = lane; S.jstart[j] = off; S.jcnt[j] = tot; }
if (lane == 31) S.njob = jincl;
}
__syncthreads();
if (warp < 2) {
int ps = -1;
if (e >= 0) { ps = S.wc[warp][e] + rank; S.rtok[ps] = (short)(tid >> 3); }
S.pos[tid] = (short)ps;
S.ent[tid] = (short)(e >= 0 ? S.ejob[e] : -1);
const unsigned grp = (__ballot_sync(0xffffffffu, e >= 0) >> (lane & 24)) & 0xFFu;
if (e >= 0) {
const int k = __popc(grp & ((1u << (lane & 7)) - 1));
S.cps[tid >> 3][k] = (short)ps; S.cslot[tid >> 3][k] = (short)(tid & 7);
}
}
__syncthreads();
}
__device__ void droute1(const DParams& p, DShared& S) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#ifdef SCALE_TABLE
S.lut[tid] = __ldg(p.lut + tid);
#endif
if (warp == 0) {
int e = -1;
if (tid < 8) {
const int v = __ldg(p.topk + tid) - p.lo;
e = (v >= 0 && v < 32) ? v : -1;
}
const unsigned m = __reduce_or_sync(0xffffffffu, e >= 0 ? 1u << e : 0u);
const int j = __popc(m & ((1u << lane) - 1));
if ((m >> lane) & 1u) { S.jexp[j] = lane; S.jstart[j] = j; S.jcnt[j] = 1; S.rtok[j] = 0; }
if (lane == 0) S.njob = __popc(m);
}
__syncthreads();
}
__device__ __forceinline__ uint4 xsc64(uint4 v) {
const __nv_bfloat162 m = __halves2bfloat162(__ushort_as_bfloat16((unsigned short)0x5F80u), __ushort_as_bfloat16((unsigned short)0x5F80u));
uint32_t* w = &v.x;
#pragma unroll
for (int i = 0; i < 4; ++i) { __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&w[i]), m); w[i] = *reinterpret_cast<uint32_t*>(&r); }
return v;
}
#ifdef SCALE_TABLE
__device__ __forceinline__ float sdupf(const uint32_t* lut, uint32_t sw, int byte) { return __uint_as_float(lut[(sw >> (8 * byte)) & 0xFFu] & 0xFFFF0000u); }
#else
__device__ __forceinline__ float sdupf(const uint32_t*, uint32_t sw, int byte) {
return __uint_as_float(__byte_perm(sw, 0u, byte ? 0x4144 : 0x4044) * 16u + 0x77800000u);
}
#endif
__device__ __forceinline__ void dqt(uint32_t q, uint32_t t0, uint32_t t2, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
constexpr uint32_t M = 0x81C081C0u;
const uint32_t ax = __funnelshift_l(q, q, 3), bx = q ^ ax;
asm("lop3.b32 %0, %1, 0x81C081C0, %2, 0xC0;" : "=r"(r0) : "r"(q), "r"(t0));
asm("lop3.b32 %0, %1, 0x81C081C0, %2, 0xC0;" : "=r"(r1) : "r"(ax), "r"(t2));
r2 = (bx * 32u) & M;
r3 = __funnelshift_l(bx, bx, 11) & M;
}
template <int P>
__global__ void __launch_bounds__(DT, 2) claim_kernel(DParams p) {
constexpr int UPJ = P == 0 ? 512 : 256, UPS = P == 0 ? 9 : 8;
__shared__ __align__(16) DShared S;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, t = lane & 3;
__shared__ __align__(16) __nv_bfloat16 zrow[512 + 192];
if (tid < (512 + 192) / 8) reinterpret_cast<uint4*>(zrow)[tid] = make_uint4(0u, 0u, 0u, 0u);
if (P == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
const float rss = P == 0 && p.rowss && tid < 8 ? __ldcg(p.rowss) : 0.f;
uint4 wa[9], wb[9], xb[2][2], x0, x1;
__nv_bfloat16* xrow = S.xrow[warp];
auto loadx = [&](int row) {
const uint4* xr = reinterpret_cast<const uint4*>(p.src + (size_t)row * KD + warp * 512 + lane * 16);
x0 = __ldg(xr); x1 = __ldg(xr + 1);
};
auto storex = [&]() {
__syncwarp();
uint4* xs = reinterpret_cast<uint4*>(xrow + lane * 16);
if constexpr (P == 0) { xs[0] = xsc64(x0); xs[1] = xsc64(x1); } else { xs[0] = x0; xs[1] = x1; }
__syncwarp();
};
const __nv_bfloat16* xbase = xrow + 16 * t;
if ((lane >> 3) != t) {
const uint32_t xa = (uint32_t)__cvta_generic_to_shared(xbase), za = (uint32_t)__cvta_generic_to_shared(zrow);
xbase = zrow + (((xa + 16u - za) & 127u) >> 1);
}
auto ldx = [&](int k, uint4 (&xf)[2]) {
const uint4* xs = reinterpret_cast<const uint4*>(xbase + 64 * k);
xf[0] = xs[0]; xf[1] = xs[1];
};
unsigned rm = 0;
if (lane < 8) {
const int e = __ldg(p.topk + lane) - p.lo;
if (e >= 0 && e < 32) rm = 1u << e;
}
rm = __reduce_or_sync(0xffffffffu, rm);
unsigned long long jx = 0;
#pragma unroll
for (int j = 0, m = rm; j < 8; ++j, m &= m - 1) jx |= (unsigned long long)((__ffs(m) - 1) & 31) << (5 * j);
auto jexp = [&](int j) { return (int)((jx >> (5 * j)) & 31); };
int e0 = 32;
const bool early = (int)blockIdx.x < UPJ;
if (early) {
const int ea = lane < p.M * 8 ? __ldg(p.topk + lane) - p.lo : -1;
const int eb = lane + 32 < p.M * 8 ? __ldg(p.topk + lane + 32) - p.lo : -1;
const bool va = ea >= 0 && ea < 32, vb = eb >= 0 && eb < 32;
e0 = (int)__reduce_min_sync(0xffffffffu, (unsigned)min(va ? ea : 32, vb ? eb : 32));
if (P == 0 && e0 < 32) loadx(0);
if (e0 < 32) {
const uint4* base = p.w + (size_t)(e0 * UPJ + blockIdx.x) * UNIT16 + warp * CHUNK16;
#pragma unroll
for (int k = 0; k < (SC6 ? 8 : 9); ++k) wa[k] = ldg_stream(base + k * 32 + lane);
if constexpr (SC6) {
const uint2 v2 = ldg_stream2(reinterpret_cast<const uint2*>(base + 8 * 32) + lane);
wa[8].x = v2.x; wa[8].y = v2.y;
wa[8].z = ldg_stream1(reinterpret_cast<const uint32_t*>(base + 8 * 32 + 16) + lane);
}
}
}
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
droute1(p, S);
if (P == 0 && blockIdx.x == 0 && tid == 0) p.ctr[1] = 0;
const float rstd0 = p.rowss ? rsqrtf(rss * (1.f / KD) + 1e-5f) : 1.f;
const int U = __popc(rm) * UPJ, G = gridDim.x;
if (P == 0 && early && e0 < 32) storex();
const char* wl = reinterpret_cast<const char*>(p.w + warp * CHUNK16 + lane);
auto loadw = [&](uint4 (&slot)[9], int v, uint32_t dep) {
const uint32_t ui = ((uint32_t)jexp((unsigned)v / UPJ) * UPJ) | ((unsigned)v % UPJ);
const char* base = wl + (size_t)ui * (UNIT16 * 16);
asm volatile("" : "+l"(base) : "r"(dep));
#pragma unroll
for (int k = 0; k < (SC6 ? 8 : 9); ++k) slot[k] = ldg_stream(reinterpret_cast<const uint4*>(base + k * 512));
if constexpr (SC6) {
const uint2 v2 = ldg_stream2(reinterpret_cast<const uint2*>(base + 4096 - 8 * lane));
slot[8].x = v2.x; slot[8].y = v2.y;
slot[8].z = ldg_stream1(reinterpret_cast<const uint32_t*>(base + 4352 - 12 * lane));
}
};
int v = blockIdx.x, vn = blockIdx.x + G, jcur = -1;
if (!early && v < U) loadw(wa, v, 0u);
if (P == 1) {
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (blockIdx.x == 0 && tid == 0) p.ctr[0] = 0;
if (p.rowss && blockIdx.x == 0 && tid < p.M) p.rowss[tid] = 0.f;
}
if (v < U) {
jcur = (unsigned)v >> UPS;
if (P == 1 || !early) { loadx(P == 0 ? 0 : jcur); storex(); }
}
if (P == 1 && vn < U) {
const char* cb = reinterpret_cast<const char*>(p.w + (size_t)((jexp((unsigned)vn >> UPS) << UPS) + ((unsigned)vn & (UPJ - 1))) * UNIT16 + warp * CHUNK16);
asm volatile("prefetch.global.L2 [%0];" ::"l"(cb + lane * 128));
if (lane < CHUNK16 * 16 / 128 - 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(cb + (32 + lane) * 128));
}
auto unit = [&](uint4 (&cur)[9], uint4 (&nxt)[9], int i) {
const int j = (unsigned)v >> UPS, u = (unsigned)v & (UPJ - 1);
float acc[4] = {0.f, 0.f, 0.f, 0.f};
uint32_t t0[4] = {0u, 0u, 0u, 0u}, t2[4] = {0u, 0u, 0u, 0u};
ldx(0, xb[0]);
const uint32_t* scw = &cur[8].x;
uint32_t sc6 = 0x7C007C00u;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (k < 7) ldx(k + 1, xb[(k + 1) & 1]);
const uint32_t sw = scw[k >> 1] >> ((k & 1) * 16);
const uint32_t sp6 = p6(v6(scw, k), sc6);
sc6 = sp6;
const float f0 = SC6 ? __uint_as_float(sp6 << 16) : sdupf(S.lut, sw, 0), f1 = SC6 ? __uint_as_float(sp6 & 0xFFFF0000u) : sdupf(S.lut, sw, 1);
const uint32_t* qw = &cur[k].x;
float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int s = 0; s < 4; ++s) {
uint32_t qd = qw[s];
uint32_t r0, r1, r2, r3;
if (s == 0 && k >= 2) dqt(qd, t0[k & 3], t2[k & 3], r0, r1, r2, r3); else dq(qd, r0, r1, r2, r3);
if (k == 0 && s == 0 && vn < U) loadw(nxt, vn, r0);
const uint32_t* xw = &xb[k & 1][s >> 1].x;
mma(d, r0, r1, r2, r3, xw[(s & 1) * 2], xw[(s & 1) * 2 + 1]);
}
acc[0] = fmaf(d[0], f0, acc[0]);
acc[2] = fmaf(d[2], f1, acc[2]);
t0[(k + 2) & 3] = __float_as_uint(acc[0]);
t2[(k + 2) & 3] = __float_as_uint(acc[2]);
}
acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1);
acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 1);
acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 2);
acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 2);
const int jn = (unsigned)vn >> UPS;
const bool xp = P == 1 && vn < U && jn != jcur;
if (xp) { jcur = jn; loadx(jn); }
float* rb = &S.red[i & 1][0][0][0];
if ((lane & 3) == 0) *reinterpret_cast<float2*>(&rb[(warp * 32 + lane) * 4]) = make_float2(acc[0], acc[2]);
__syncthreads();
constexpr int T = 1;
const int js = j;
const float sc = 0x1p-57f * p.gs[jexp(j)];
if (P == 0) {
if (tid < T * 8) {
const int n = tid >> 3, gg = tid & 7, L = 4 * gg + (n >> 1), cc = n & 1;
float ga = 0.f, up = 0.f;
#pragma unroll
for (int w = 0; w < DW; ++w) { ga += rb[(w * 32 + L) * 4 + cc]; up += rb[(w * 32 + L) * 4 + 1 + cc]; }
const float rs = sc * rstd0;
ga *= rs; up *= rs;
p.inter[(size_t)(js + n) * KD + u * 8 + gg] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up * 0x1p64f);
}
} else {
if (tid < T * 16) {
const int n = tid >> 4, r = tid & 15;
const int L = 4 * (r & 7) + (n >> 1), cc = (r >> 3) + 2 * (n & 1);
float y = 0.f;
#pragma unroll
for (int w = 0; w < DW; ++w) y += rb[(w * 32 + L) * 4 + cc];
y *= sc * (1.f + __bfloat162float(p.nw[u * 16 + r]));
if (n < T) p.ybuf[(size_t)(js + n) * KD + u * 16 + r] = y;
}
}
if (xp) storex();
v = vn;
vn = vn < U ? vn + G : U;
};
for (int i = 0; v < U; i += 2) {
unit(wa, wb, i);
if (v >= U) break;
unit(wb, wa, i + 1);
}
}
__global__ void __launch_bounds__(DT) claim_combine_kernel(DParams p) {
__shared__ __align__(16) DShared S;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
droute(p, S);
asm volatile("griddepcontrol.wait;\n" ::: "memory");
float* sqb = &S.red[0][0][0][0];
const int R = S.nroute[0];
float4 a[4];
#pragma unroll
for (int q = 0; q < 4; ++q) a[q] = make_float4(0.f, 0.f, 0.f, 0.f);
for (int k0 = 0; k0 < R; k0 += 4) {
const int nk = min(4, R - k0);
float4 y[4][4];
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const float4* yr = reinterpret_cast<const float4*>(p.ybuf) + (size_t)S.cps[0][k0 + min(kk, nk - 1)] * (KD / 4) + tid;
#pragma unroll
for (int q = 0; q < 4; ++q) y[kk][q] = kk < nk ? __ldcg(yr + q * DT) : make_float4(0.f, 0.f, 0.f, 0.f);
}
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
float sq = 0.f;
#pragma unroll
for (int q = 0; q < 4; ++q) sq += y[kk][q].x * y[kk][q].x + y[kk][q].y * y[kk][q].y + y[kk][q].z * y[kk][q].z + y[kk][q].w * y[kk][q].w;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
if (lane == 0) sqb[kk * DW + warp] = sq;
}
__syncthreads();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
float ss = 0.f;
#pragma unroll
for (int w = 0; w < DW; ++w) ss += sqb[kk * DW + w];
const float cf = kk < nk ? p.topw[S.cslot[0][k0 + kk]] * rsqrtf(ss * (1.f / KD) + 1e-8f) : 0.f;
#pragma unroll
for (int q = 0; q < 4; ++q) {
a[q].x += cf * y[kk][q].x; a[q].y += cf * y[kk][q].y; a[q].z += cf * y[kk][q].z; a[q].w += cf * y[kk][q].w;
}
}
__syncthreads();
}
#pragma unroll
for (int q = 0; q < 4; ++q) {
__nv_bfloat162 lo = __floats2bfloat162_rn(a[q].x, a[q].y), hi = __floats2bfloat162_rn(a[q].z, a[q].w);
uint2 ov; ov.x = *reinterpret_cast<uint32_t*>(&lo); ov.y = *reinterpret_cast<uint32_t*>(&hi);
reinterpret_cast<uint2*>(p.out)[q * DT + tid] = ov;
}
}
constexpr int GSTEP = SC6 ? 2240 : 2304;
constexpr int GUNIT = 16 * GSTEP;
constexpr int GXS = 64 * 512;
constexpr int GSC = 8 * (SC6 ? 192 : 256);
constexpr int GFL = 3 * GXS + 4 * GSC;
constexpr int GSMEM = GFL + 64 * 4 + 48 + 128 * 4 + 64 + 1024;
constexpr int GEP = GFL + 64 * 4;
constexpr int GPF = GEP + 32;
constexpr int GRT = GEP + 48;
constexpr int GPFS = 2;
constexpr int CSTEP = 8 * GSTEP;
constexpr int GMB = GEP + 48 + 128 * 4;
template <int N> __host__ __device__ constexpr int gring() { return N <= 16 ? 4 : N <= 24 ? 3 : 0; }
constexpr int GNRB1 = 64, GNRB2 = 32;
struct GParams {
const uint8_t* w1; const uint8_t* w2; const float* gs1; const float* gs2; const uint32_t* lut; const int* cnt;
const int* lists;
const __nv_bfloat16* xg; __nv_bfloat16* inter; float* y;
int* sync;
const float* ssn;
float* ssp; const __nv_bfloat16* nw;
int P, maxt;
int slots;
};
__device__ __forceinline__ int ld_acquire(const int* a) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
return v;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16s(uint32_t s, const void* g) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
template <int I, int NI> __device__ __forceinline__ void xcopy(uint32_t s, const void* g, int nx) {
if constexpr (I < NI) {
if (I < nx) asm volatile("cp.async.cg.shared.global [%0+%2], [%1+%3], 16;\n" ::"r"(s), "l"(g), "n"(I * 1024), "n"(I * 16 * KD));
xcopy<I + 1, NI>(s, g, nx);
}
}
__device__ __forceinline__ uint64_t gdesc(uint32_t a) {
return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void ring_fill(uint32_t rg0, uint32_t mb0, const uint8_t* wblk, int t, int rd) {
const int s = t % rd;
mbar_expect(mb0 + s * 8, CSTEP);
bulk_g2s(rg0 + s * CSTEP, wblk + (size_t)t * CSTEP, CSTEP, mb0 + s * 8);
}
template <int N> struct Wg;
template <> struct Wg<8> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
template <> struct Wg<16> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
template <> struct Wg<32> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
template <> struct Wg<24> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
template <> struct Wg<40> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
"wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
template <> struct Wg<48> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
template <> struct Wg<64> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
__device__ __forceinline__ void dqs(uint32_t q, uint32_t sp, uint32_t (&a)[4]) {
uint32_t r0, r1, r2, r3;
dq(q, r0, r1, r2, r3);
const __nv_bfloat162 s = *reinterpret_cast<__nv_bfloat162*>(&sp);
const __nv_bfloat162 lo = __low2bfloat162(s), hi = __high2bfloat162(s);
__nv_bfloat162 v;
v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r0), lo); a[0] = *reinterpret_cast<uint32_t*>(&v);
v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r1), hi); a[1] = *reinterpret_cast<uint32_t*>(&v);
v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r2), lo); a[2] = *reinterpret_cast<uint32_t*>(&v);
v = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r3), hi); a[3] = *reinterpret_cast<uint32_t*>(&v);
}
template <int N, bool NORM, bool ACC2>
__device__ __forceinline__ void gtile(const GParams& p, uint8_t* sm, bool glu, int e, int cnt, int r0, int j0, int rb,
int tile) {
constexpr int XS = N * 512;
constexpr int RD = gring<N>();
constexpr int NSL = (N == 64 || (RD > 0 && N >= 32)) ? 3 : 4;
static_assert(NSL * XS + (RD > 0 ? RD * CSTEP : 4 * GSC) <= GFL, "the ring and the activation slots must fit the arena");
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, g = lane >> 2;
int* fl = reinterpret_cast<int*>(sm + GFL);
int* ep = reinterpret_cast<int*>(sm + GEP);
if (tid == 0) { ep[0] = glu; ep[1] = rb; ep[2] = e; ep[3] = r0; }
const uint8_t* wbase = glu ? p.w1 : p.w2;
const int ub = (e * (glu ? GNRB1 : GNRB2) + rb) * 8;
const uint8_t* wblk = wbase + (size_t)ub * GUNIT;
const uint8_t* wp = wblk + warp * GSTEP + lane * 16;
const uint32_t rg0 = smem_u32(sm + NSL * XS), mb0 = smem_u32(sm + GMB);
uint4 q[2][4];
if constexpr (RD == 0) {
#pragma unroll
for (int s = 0; s < 2; ++s)
#pragma unroll
for (int b = 0; b < 4; ++b) q[s][b] = ldg_stream(reinterpret_cast<const uint4*>(wp + s * CSTEP + b * 512));
} else if (tid == 0) {
#pragma unroll
for (int s = 0; s < RD; ++s) ring_fill(rg0, mb0, wblk, s, RD);
}
constexpr int SSL = GSC / 128;
const uint8_t* ssrc = wblk + (tid / SSL) * GSTEP + 2048 + (tid % SSL) * 16;
float nw0 = 0.f, nw1 = 0.f;
if constexpr (NORM && !ACC2) if (!glu && p.ssp) {
nw0 = 1.f + __bfloat162float(p.nw[rb * 128 + warp * 16 + g]);
nw1 = 1.f + __bfloat162float(p.nw[rb * 128 + warp * 16 + g + 8]);
}
const uint32_t ss0 = smem_u32(sm + NSL * XS) + tid * 16;
if (!glu) {
while (ld_acquire(p.sync + 1 + tile) < GNRB1) __nanosleep(256);
if (tid < N) fl[tid] = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
}
const uint32_t xs0 = smem_u32(sm);
const __nv_bfloat16* xsrc = (glu ? p.xg : p.inter) + (size_t)(r0 + (tid >> 5)) * KD + (tid & 31) * 8;
const uint32_t xd0 = xs0 + (lane >> 3) * (N * 128) + warp * 128 + (((lane & 7) ^ warp) << 4);
const int nx = (cnt - warp + 7) >> 3;
auto xload = [&](int ks) {
const uint32_t xs = xd0 + (ks % NSL) * XS;
if (RD == 0 && tid < 8 * SSL) cp_async16s(ss0 + (ks % NSL) * GSC, ssrc + ks * CSTEP);
xcopy<0, N / 8>(xs, xsrc + ks * 256, nx);
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
xload(0);
xload(1);
float* rsn = reinterpret_cast<float*>(fl);
if (NORM && glu && tid < N) rsn[tid] = tid < cnt ? reinterpret_cast<const float*>(sm + GRT)[p.lists[e * p.P + j0 + tid] >> 3] : 0.f;
float acc[N / 2];
#pragma unroll
for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
constexpr bool A2 = ACC2 && N <= 16;
float acc2[A2 ? N / 2 : 1];
#pragma unroll
for (int i = 0; i < (A2 ? N / 2 : 1); ++i) acc2[i] = 0.f;
uint32_t a[2][4][4];
const uint64_t d0 = gdesc(xs0);
#pragma unroll 1
for (int k0 = 0; k0 < 16; k0 += 2) {
#pragma unroll
for (int hb = 0; hb < 2; ++hb) {
const int ks = k0 + hb;
const bool more = ks + 2 < 16;
if (NSL == 3) wg_wait<0>();
asm volatile("cp.async.wait_group 1;\n" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncthreads();
if (more) xload(ks + 2);
else asm volatile("cp.async.commit_group;\n" ::: "memory");
const uint64_t d = d0 + (uint64_t)((ks % NSL) * (XS >> 4));
uint4 qr[4];
uint2 scw;
if constexpr (RD == 0) {
const uint8_t* sr = sm + NSL * XS + (ks % NSL) * GSC + warp * (GSC / 8);
if constexpr (SC6) LD6(sr, sr + 128) else scw = *reinterpret_cast<const uint2*>(sr + lane * 8);
#pragma unroll
for (int b = 0; b < 4; ++b) qr[b] = q[hb][b];
} else {
if (tid == 0 && ks >= 1 && ks - 1 + RD < 16) ring_fill(rg0, mb0, wblk, ks - 1 + RD, RD);
mbar_wait(mb0 + (ks % RD) * 8, (ks / RD) & 1);
const uint8_t* wr = sm + NSL * XS + (ks % RD) * CSTEP + warp * GSTEP;
#pragma unroll
for (int b = 0; b < 4; ++b) qr[b] = *reinterpret_cast<const uint4*>(wr + b * 512 + lane * 16);
if constexpr (SC6) LD6(wr + 2048, wr + 2176) else scw = *reinterpret_cast<const uint2*>(wr + 2048 + lane * 8);
}
uint32_t prs[4];
const uint32_t t6 = __byte_perm(scw.y, 0u, 0x1404);
#pragma unroll
for (int b = 0; b < 4; ++b)
prs[b] = SC6 ? p6(g6(scw.x, t6, b), b ? prs[b - 1] : 0x7C007C00u) : spair(p.lut, b < 2 ? scw.x : scw.y, b & 1);
#pragma unroll
for (int b = 0; b < 4; ++b) {
const uint32_t pr = prs[b];
const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
if (NSL == 4 || b >= 2) wg_wait<1>();
#pragma unroll
for (int s = 0; s < 4; ++s) dqs(w4[s], pr, a[b & 1][s]);
if (RD == 0 && more) q[hb][b] = ldg_stream(reinterpret_cast<const uint4*>(wp + (ks + 2) * CSTEP + b * 512));
wg_fence();
#pragma unroll
for (int s = 0; s < 4; ++s) Wg<N>::run(A2 && (b & 1) ? acc2 : acc, a[b & 1][s], d + (uint64_t)(b * (N * 8) + s * 2));
wg_commit();
}
}
}
wg_wait<0>();
#pragma unroll
for (int i = 0; i < N / 2; ++i) asm volatile("" : "+f"(acc[i])::"memory");
if constexpr (A2) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) {
asm volatile("" : "+f"(acc2[i])::"memory");
acc[i] += acc2[i];
}
}
if (const uint8_t* pb = *reinterpret_cast<const uint8_t* const*>(sm + GPF)) {
const uint8_t* wl = pb + (size_t)tid * 128;
#pragma unroll
for (int i = 0; i < 2; ++i)
if (tid + i * 256 < GPFS * CSTEP / 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(wl + i * 32768));
}
{
const bool glu = ep[0];
const int rb = ep[1], r0 = ep[3];
const float scl = 128.f * (glu ? p.gs1 : p.gs2)[ep[2]];
if (glu) {
__nv_bfloat16* inter = p.inter;
const int r = 8 * warp + g, tt = r >> 4, ss = (r >> 2) & 3, jj = r & 3;
const int col = rb * 64 + 16 * ss + 2 * tt + (jj & 1) + 8 * (jj >> 1);
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int n = 8 * j + 2 * t + c;
if (n < cnt) {
const float sn = NORM ? scl * rsn[n] : scl;
const float ga = acc[4 * j + c] * sn, up = acc[4 * j + 2 + c] * sn;
inter[(size_t)(r0 + n) * KD + col] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up);
}
}
} else {
__syncthreads();
float* y = p.y;
const int row = rb * 128 + warp * 16 + g;
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int n = 8 * j + 2 * t + c;
if (n < cnt) {
float* yr = y + (size_t)fl[n] * KD + row;
uint64_t pol_l; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_l));
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(yr), "f"(acc[4 * j + c] * scl), "l"(pol_l) : "memory");
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(yr + 8), "f"(acc[4 * j + 2 + c] * scl), "l"(pol_l) : "memory");
}
}
if constexpr (NORM && !ACC2) if (p.ssp) {
float* red = reinterpret_cast<float*>(sm);
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const float a0 = acc[4 * j + c] * scl * nw0, a1 = acc[4 * j + 2 + c] * scl * nw1;
float s = a0 * a0 + a1 * a1;
s += __shfl_xor_sync(0xffffffffu, s, 4);
s += __shfl_xor_sync(0xffffffffu, s, 8);
s += __shfl_xor_sync(0xffffffffu, s, 16);
if (g == 0) red[warp * N + 8 * j + 2 * t + c] = s;
}
__syncthreads();
if (tid < cnt) {
float s = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) s += red[w * N + tid];
p.ssp[(size_t)fl[tid] * 32 + rb] = s;
}
}
}
}
}
template <bool NORM, bool COMPACT, bool FIXCAP, bool ACC2>
__global__ void __launch_bounds__(256, 2) grouped_kernel(GParams p) {
extern __shared__ __align__(1024) uint8_t gsm_raw[];
uint8_t* sm = gsm_raw + ((1024 - (smem_u32(gsm_raw) & 1023)) & 1023);
const int tid = threadIdx.x, lane = tid & 31;
int* claim = reinterpret_cast<int*>(sm + GEP + 16);
if (tid == 0) {
*claim = (int)atomicInc(reinterpret_cast<unsigned*>(p.sync), gridDim.x - 1);
#pragma unroll
for (int s = 0; s < 4; ++s) mbar_init(smem_u32(sm + GMB) + s * 8, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const int c = p.cnt[lane], nt = (c + 63) >> 6;
int incl = nt, cincl = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int a = __shfl_up_sync(0xffffffffu, incl, d), b = __shfl_up_sync(0xffffffffu, cincl, d);
if (lane >= d) { incl += a; cincl += b; }
}
const int b1 = (COMPACT ? __shfl_sync(0xffffffffu, incl, 31) : p.maxt) * GNRB1;
if (NORM && tid < (p.P >> 3)) reinterpret_cast<float*>(sm + GRT)[tid] = rsqrtf(p.ssn[tid] * (1.f / KD) + 1e-5f);
__syncthreads();
const int item = *claim;
const bool glu = item < b1;
const int w = glu ? item : item - b1;
const int tile = glu ? w >> 6 : w >> 5, rb = glu ? w & 63 : w & 31;
const int e = __popc(__ballot_sync(0xffffffffu, incl <= tile));
if (e >= 32) return;
const int ts = __shfl_sync(0xffffffffu, incl - nt, e), ce = __shfl_sync(0xffffffffu, c, e);
const int cx = __shfl_sync(0xffffffffu, cincl - c, e);
const int j0 = (tile - ts) * 64, cnt = min(ce - j0, 64), r0 = (FIXCAP ? e * (p.P >> 3) : cx) + j0;
{
const int ni = item + p.slots, nb = b1 + (b1 / GNRB1) * GNRB2;
const bool nglu = ni < b1;
const int nw = nglu ? ni : ni - b1, ntile = nglu ? nw >> 6 : nw >> 5, nrb = nglu ? nw & 63 : nw & 31;
const int ne = __popc(__ballot_sync(0xffffffffu, incl <= ntile));
if (tid == 0)
*reinterpret_cast<const uint8_t**>(sm + GPF) = ni < nb && ne < 32
? (nglu ? p.w1 : p.w2) + (size_t)(ne * (nglu ? GNRB1 : GNRB2) + nrb) * 8 * GUNIT : nullptr;
}
if (cnt > 48) gtile<64, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
else if (cnt > 40) gtile<48, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
else if (cnt > 32) gtile<40, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
else if (cnt > 24) gtile<32, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
else if (cnt > 16) gtile<24, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
else if (cnt > 8) gtile<16, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
else gtile<8, NORM, ACC2>(p, sm, glu, e, cnt, r0, j0, rb, tile);
if (glu) {
__syncthreads();
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.sync + 1 + tile) : "memory");
}
}
template <bool NORM, bool COMPACT, bool FIXCAP = false, bool ACC2 = false>
void launch_grouped(const GParams& p, cudaStream_t st) {
static int slots = 0;
if (!slots) {
cudaFuncSetAttribute(grouped_kernel<NORM, COMPACT, FIXCAP, ACC2>, cudaFuncAttributeMaxDynamicSharedMemorySize, GSMEM);
int dev, sms, per;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, grouped_kernel<NORM, COMPACT, FIXCAP, ACC2>, 256, GSMEM);
slots = sms * per;
}
GParams q = p;
q.slots = slots;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((GNRB1 + GNRB2) * p.maxt); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = GSMEM; cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
const cudaError_t e = cudaLaunchKernelEx(&cfg, grouped_kernel<NORM, COMPACT, FIXCAP, ACC2>, q);
TORCH_CHECK(e == cudaSuccess, "launch of the grouped grid ", cfg.gridDim.x, ": ", cudaGetErrorString(e));
}
#define PG_ORDER_MIX 1
#define PG_PCLAIM 1
#define PG_EPI_FDIV 1
#define PG_EPI 1
#define PG_NW 16
#define PG_ACC2 0
#define PG_NW 16
constexpr int PG_CPS = 16 / PG_NW, PG_BLK = PG_NW / 8, PG_NT = PG_NW * 32 + 128, PG_RS = PG_CPS == 2 ? 2 : 3, PG_XSL = PG_CPS == 2 ? 2 : 3;
constexpr int PG_REGP = 32, PG_REGC = 112;
constexpr int PG_CS = PG_NW * GSTEP, PG_XS = 64 * 512;
constexpr int PG_OW = PG_XSL * PG_XS, PG_OB = PG_OW + PG_RS * PG_CS, PG_OQ = PG_OB + (2 * PG_RS + 2 * PG_XSL) * 8;
constexpr int PG_OT = PG_OQ + 64, PG_OR = PG_OT + 2 * 64 * 16, PG_OF = PG_OR + 128 * 4, PG_OE = PG_OF + 64 * 4;
#define PG_ES 17408
constexpr int PG_OR2 = PG_OE, PG_OM = PG_OR2 + 512, PG_OS = PG_OM + 512, PG_G1S = 272, PG_G2S = 1040;
constexpr int PG_SMEM = PG_OS + PG_ES + 1024;
#define PG_ACC2 0
constexpr int PG_NSTEP = 16, PG_UA = GNRB1 / PG_BLK, PG_UB = GNRB2 / PG_BLK;
struct PGMaps { CUtensorMap xg[8]; CUtensorMap in[8]; };
struct PGParams {
const uint8_t* w1; const uint8_t* w2; const float* gs1; const float* gs2; const uint32_t* lut; const int* cnt;
const int* lists; const __nv_bfloat16* xg; __nv_bfloat16* inter; float* y; int* sync; const float* ssn; int* done; int* zf; const int* rid; const float* rwt; const __nv_bfloat16* nw; __nv_bfloat16* out; float eps;
int P, maxt, nz;
};
__device__ __forceinline__ int pg_uni(int v) { return __shfl_sync(0xffffffffu, v, 0); }
__device__ __forceinline__ void pg_tma(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void mbar_arrive1(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void pg_s2g(void* dst, uint32_t src, uint32_t bytes) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void pg_s2gh(void* dst, uint32_t src, uint32_t bytes, uint64_t pol) {
asm volatile("cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;\n" ::"l"(dst), "r"(src), "r"(bytes), "l"(pol) : "memory");
}
__device__ __forceinline__ void pg_bar() { asm volatile("bar.sync 1, %0;\n" ::"n"(PG_NW * 32) : "memory"); }
template <> struct Wg<56> {
__device__ __forceinline__ static void run(float* d, const uint32_t (&a)[4], uint64_t db, int sd = 1) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
"wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd));
}
};
__device__ __forceinline__ void pg_decode(int UA, int v, bool& glu, int& t, int& u);
template <int N, bool NORM>
__device__ __forceinline__ void pg_seg(const PGParams& p, uint8_t* sm, int& seq, int& xseq, int& prev, const int v, const int UA,
const uint32_t mb0, const int half, const int k0, const int k1, const int sidx, int& ho) {
constexpr bool HOY = N * PG_G2S <= PG_ES;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
int* fl = reinterpret_cast<int*>(sm + PG_OF);
float* rsn = reinterpret_cast<float*>(sm + PG_OF);
const int4* tab = reinterpret_cast<const int4*>(sm + PG_OT) + 64;
bool glu; int t, u;
pg_decode(UA, v, glu, t, u);
const int par = pg_uni((seq >> 4) & 1);
{
const int4 tb = tab[t];
const int e = tb.x, j0 = tb.y, cnt = tb.z, r0 = tb.w;
if (tid < N) {
const int lv = tid < cnt ? p.lists[e * p.P + j0 + tid] : -1;
if (glu) { if (NORM) reinterpret_cast<float*>(sm + PG_OR2)[64 * par + tid] = lv >= 0 ? reinterpret_cast<const float*>(sm + PG_OR)[lv >> 3] : 0.f; }
else fl[tid] = lv;
}
}
const uint32_t xs0 = smem_u32(sm);
const uint64_t d0 = gdesc(xs0);
float d[N / 2];
float d2[N <= PG_ACC2 ? N / 2 : 1];
uint32_t af[2][2][4] = {};
uint32_t a2[2][4][4] = {};
auto step = [&](auto first, auto slot) {
constexpr bool FIRST = decltype(first)::value;
const int ws = pg_uni(seq % PG_RS), xsl = pg_uni(xseq % PG_XSL);
mbar_wait(mb0 + (2 * PG_RS + xsl) * 8, pg_uni((xseq / PG_XSL) & 1));
mbar_wait(mb0 + ws * 8, pg_uni((seq / PG_RS) & 1));
const uint8_t* wr = sm + PG_OW + ws * PG_CS + warp * GSTEP;
uint4 qr[4];
#pragma unroll
for (int b = 0; b < 4; ++b) qr[b] = *reinterpret_cast<const uint4*>(wr + b * 512 + lane * 16);
uint2 scw;
if constexpr (SC6) LD6(wr + 2048, wr + 2176) else scw = *reinterpret_cast<const uint2*>(wr + 2048 + lane * 8);
const uint32_t t6 = __byte_perm(scw.y, 0u, 0x1404);
uint32_t sc6 = 0x7C007C00u;
__syncwarp();
if (lane == 0) mbar_arrive1(mb0 + (PG_RS + ws) * 8);
const uint64_t dx = d0 + (uint64_t)(xsl * (PG_XS >> 4));
#pragma unroll
for (int b = 0; b < 4; ++b) {
const uint32_t pr = SC6 ? p6(g6(scw.x, t6, b), sc6) : spair(p.lut, b < 2 ? scw.x : scw.y, b & 1);
sc6 = pr;
const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int ci = 2 * b + h;
dqs(w4[2 * h], pr, af[ci & 1][0]);
dqs(w4[2 * h + 1], pr, af[ci & 1][1]);
wg_fence();
Wg<N>::run(d, af[ci & 1][0], dx + (uint64_t)(b * (N * 8) + (2 * h) * 2), (FIRST && ci == 0) ? 0 : 1);
Wg<N>::run(d, af[ci & 1][1], dx + (uint64_t)(b * (N * 8) + (2 * h + 1) * 2), 1);
wg_commit();
wg_wait<1>();
if (ci == 0 && prev >= 0) {
if (lane == 0) mbar_arrive1(mb0 + (2 * PG_RS + PG_XSL + prev) * 8);
prev = -1;
}
}
}
prev = xsl;
++seq; ++xseq;
};
auto stepa = [&](auto first) {
constexpr bool FIRST = decltype(first)::value;
const int ws = pg_uni(seq % PG_RS), xsl = pg_uni(xseq % PG_XSL);
mbar_wait(mb0 + (2 * PG_RS + xsl) * 8, pg_uni((xseq / PG_XSL) & 1));
mbar_wait(mb0 + ws * 8, pg_uni((seq / PG_RS) & 1));
const uint8_t* wr = sm + PG_OW + ws * PG_CS + warp * GSTEP;
uint4 qr[4];
#pragma unroll
for (int b = 0; b < 4; ++b) qr[b] = *reinterpret_cast<const uint4*>(wr + b * 512 + lane * 16);
uint2 scw;
if constexpr (SC6) LD6(wr + 2048, wr + 2176) else scw = *reinterpret_cast<const uint2*>(wr + 2048 + lane * 8);
const uint32_t t6 = __byte_perm(scw.y, 0u, 0x1404);
uint32_t sc6 = 0x7C007C00u;
__syncwarp();
if (lane == 0) mbar_arrive1(mb0 + (PG_RS + ws) * 8);
const uint64_t dx = d0 + (uint64_t)(xsl * (PG_XS >> 4));
#pragma unroll
for (int b = 0; b < 4; ++b) {
const uint32_t pr = SC6 ? p6(g6(scw.x, t6, b), sc6) : spair(p.lut, b < 2 ? scw.x : scw.y, b & 1);
sc6 = pr;
const uint32_t w4[4] = {qr[b].x, qr[b].y, qr[b].z, qr[b].w};
wg_wait<1>();
if (b == 1 && prev >= 0) {
if (lane == 0) mbar_arrive1(mb0 + (2 * PG_RS + PG_XSL + prev) * 8);
prev = -1;
}
#pragma unroll
for (int sx = 0; sx < 4; ++sx) dqs(w4[sx], pr, a2[b & 1][sx]);
wg_fence();
#pragma unroll
for (int sx = 0; sx < 4; ++sx)
Wg<N>::run((b & 1) ? d2 : d, a2[b & 1][sx], dx + (uint64_t)(b * (N * 8) + sx * 2), (FIRST && b < 2 && sx == 0) ? 0 : 1);
wg_commit();
}
prev = xsl;
++seq; ++xseq;
};
if constexpr (N <= PG_ACC2) {
stepa(std::true_type{});
#pragma unroll 1
for (int ks = 1; ks < PG_NSTEP; ++ks) stepa(std::false_type{});
} else {
step(std::true_type{}, std::integral_constant<int, 0>{});
#pragma unroll 1
for (int ks = k0 + 1; ks < k1; ++ks) step(std::false_type{}, std::integral_constant<int, 0>{});
}
wg_wait<0>();
if constexpr (N <= PG_ACC2) {
#pragma unroll
for (int i = 0; i < N / 2; ++i) d[i] += d2[i];
}
if (lane == 0) mbar_arrive1(mb0 + (2 * PG_RS + PG_XSL + prev) * 8);
prev = -1;
if (glu || HOY) {
mbar_wait(mb0 + PG_OM - PG_OB + 8, pg_uni((ho & 1) ^ 1));
++ho;
const int ee = tab[t].x;
const float sc = 128.f * (glu ? p.gs1 : p.gs2)[ee];
const int ww = warp & 7, wh = warp >> 3;
if (glu) {
const float* rs = reinterpret_cast<const float*>(sm + PG_OR2) + 64 * par;
const int r = 8 * ww + g, cl = wh * 64 + 16 * ((r >> 2) & 3) + 2 * (r >> 4) + (r & 1) + 8 * ((r >> 1) & 1);
__nv_bfloat16* te = reinterpret_cast<__nv_bfloat16*>(sm + PG_OS) + cl;
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int n = 8 * j + 2 * tq + c;
const float sn = NORM ? sc * rs[n] : sc;
const float ga = d[4 * j + c] * sn, up = d[4 * j + 2 + c] * sn;
te[n * (PG_G1S / 2)] = __float2bfloat16(__fdividef(ga, 1.f + __expf(-ga)) * up);
}
} else {
float* ty = reinterpret_cast<float*>(sm + PG_OS) + wh * 128 + ww * 16 + g;
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int n = 8 * j + 2 * tq + c;
ty[n * (PG_G2S / 4)] = d[4 * j + c] * sc;
ty[n * (PG_G2S / 4) + 8] = d[4 * j + 2 + c] * sc;
}
}
reinterpret_cast<volatile int*>(sm + PG_OQ)[12] = v;
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive1(mb0 + PG_OM - PG_OB);
return;
}
pg_bar();
const int4 tbe = tab[t];
const int e = tbe.x, cnt = tbe.z, r0 = tbe.w;
const int rb = PG_BLK * u + (warp >> 3), ww = warp & 7;
const float scl = 128.f * (glu ? p.gs1 : p.gs2)[e];
if (glu) {
const int r = 8 * ww + g, tt = r >> 4, ss = (r >> 2) & 3, jj = r & 3;
const int col = rb * 64 + 16 * ss + 2 * tt + (jj & 1) + 8 * (jj >> 1);
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int n = 8 * j + 2 * tq + c;
if (n < cnt) {
const float sn = NORM ? scl * rsn[n] : scl;
const float ga = d[4 * j + c] * sn, up = d[4 * j + 2 + c] * sn;
p.inter[(size_t)(r0 + n) * KD + col] = __float2bfloat16(ga / (1.f + __expf(-ga)) * up);
}
}
asm volatile("fence.proxy.async.global;\n" ::: "memory");
pg_bar();
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.done + t * PG_UA + u) : "memory");
} else {
const int row = rb * 128 + ww * 16 + g;
uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
for (int j = 0; j < N / 8; ++j)
#pragma unroll
for (int c = 0; c < 2; ++c) {
const int n = 8 * j + 2 * tq + c;
if (n < cnt) {
float* yr = p.y + (size_t)fl[n] * KD + row;
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(yr), "f"(d[4 * j + c] * scl), "l"(pol) : "memory");
asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(yr + 8), "f"(d[4 * j + 2 + c] * scl), "l"(pol) : "memory");
}
}
if (p.out) {
volatile int* hq = reinterpret_cast<volatile int*>(sm + PG_OQ);
const int kb = hq[13];
if (tid == 0) hq[14 + (kb & 1)] = e;
asm volatile("bar.arrive %0, %1;\n" :: "r"(2 + (kb & 1)), "n"(PG_NW * 32 + 32) : "memory");
pg_bar();
if (tid == 0) hq[13] = kb + 1;
} else pg_bar();
}
}
__device__ __forceinline__ void pg_decode(int UA, int v, bool& glu, int& t, int& u) {
glu = v < UA;
const int w = glu ? v : v - UA;
t = glu ? w / PG_UA : w / PG_UB;
u = glu ? w % PG_UA : w % PG_UB;
}
constexpr int PG_FC = 8192;
__device__ __forceinline__ int pg_claim(int* a) { int v; asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], 1;\n" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ void pg_fin(const PGParams& p, uint8_t* sm) {
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
volatile int* fq = reinterpret_cast<volatile int*>(sm + PG_OQ);
float* red = reinterpret_cast<float*>(sm);
volatile int* se0 = reinterpret_cast<volatile int*>(sm + 1024);
volatile float* sw0 = reinterpret_cast<volatile float*>(sm + 1088);
int* fc = p.done + PG_FC;
const uint4 nb = reinterpret_cast<const uint4*>(p.nw)[tid];
const float4 n0 = make_float4(1.f + __uint_as_float(nb.x << 16), 1.f + __uint_as_float(nb.x & 0xffff0000u), 1.f + __uint_as_float(nb.y << 16), 1.f + __uint_as_float(nb.y & 0xffff0000u));
const float4 n1 = make_float4(1.f + __uint_as_float(nb.z << 16), 1.f + __uint_as_float(nb.z & 0xffff0000u), 1.f + __uint_as_float(nb.w << 16), 1.f + __uint_as_float(nb.w & 0xffff0000u));
uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
const int M = p.P >> 3, last = M + (int)gridDim.x - 1;
if (tid == 0) {
const int t0 = pg_claim(fc + 32 * 32);
fq[10] = t0;
fq[9] = t0 == last;
}
pg_bar();
int tk = fq[10];
#pragma unroll 1
for (int it = 0; tk < M; ++it) {
const int par = it & 1;
volatile int* se = se0 + 8 * par;
volatile float* sw = sw0 + 8 * par;
if (tid < 8) {
const int e = p.rid[tk * 8 + tid];
const bool ok = e >= 0 && e < 32;
se[tid] = ok ? e : -1;
sw[tid] = p.rwt[tk * 8 + tid];
if (ok) {
const int target = 16 * ((p.cnt[e] + 63) >> 6);
while (ld_acquire(fc + 32 * e) < target) __nanosleep(64);
}
}
pg_bar();
int nxt = 0;
if (tid == 0) nxt = pg_claim(fc + 32 * 32);
unsigned msk = 0;
#pragma unroll
for (int s = 0; s < 8; ++s) msk |= (se[s] >= 0 ? 1u : 0u) << s;
const uint32_t st0 = smem_u32(sm + 4096) + 16 * 2 * tid;
{
unsigned mm = msk;
for (int j = 0; mm; ++j, mm &= mm - 1) {
const int s = __ffs(mm) - 1;
const float* yr = p.y + (size_t)(tk * 8 + s) * KD + 8 * tid;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(st0 + j * 16384), "l"(yr) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(st0 + j * 16384 + 16), "l"(yr + 4) : "memory");
}
}
asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
float4* stg = reinterpret_cast<float4*>(sm + 4096) + 2 * tid;
{
unsigned mm = msk;
for (int j = 0; mm; ++j, mm &= mm - 1) {
const float4 a0 = stg[j * 1024], b0 = stg[j * 1024 + 1];
const float4 a = make_float4(a0.x * n0.x, a0.y * n0.y, a0.z * n0.z, a0.w * n0.w);
const float4 b = make_float4(b0.x * n1.x, b0.y * n1.y, b0.z * n1.z, b0.w * n1.w);
stg[j * 1024] = a; stg[j * 1024 + 1] = b;
float v = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) red[j * 16 + warp] = v;
}
}
pg_bar();
float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
{
unsigned mm = msk;
for (int j = 0; mm; ++j, mm &= mm - 1) {
const int s = __ffs(mm) - 1;
const float4* rr = reinterpret_cast<const float4*>(red + j * 16);
const float4 q0 = rr[0], q1 = rr[1], q2 = rr[2], q3 = rr[3];
const float t = q0.x + q0.y + q0.z + q0.w + q1.x + q1.y + q1.z + q1.w + q2.x + q2.y + q2.z + q2.w + q3.x + q3.y + q3.z + q3.w;
const float r = rsqrtf(t * (1.f / KD) + p.eps) * sw[s];
const float4 a = stg[j * 1024], b = stg[j * 1024 + 1];
acc[0] += a.x * r; acc[1] += a.y * r; acc[2] += a.z * r; acc[3] += a.w * r;
acc[4] += b.x * r; acc[5] += b.y * r; acc[6] += b.z * r; acc[7] += b.w * r;
}
}
uint32_t o[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
o[k] = *reinterpret_cast<const uint32_t*>(&h);
}
asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p.out + (size_t)tk * KD + 8 * tid),
"r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]), "l"(pol) : "memory");
if (tid == 0) { fq[11 + par] = nxt; if (nxt == last) fq[9] = 1; }
pg_bar();
tk = fq[11 + par];
}
}
template <bool NORM, bool COMPACT, bool FIXCAP>
__global__ void __launch_bounds__(PG_NT, PG_CPS) pg_kernel(PGParams p, const __grid_constant__ PGMaps maps) {
extern __shared__ __align__(1024) uint8_t pg_raw[];
uint8_t* sm = pg_raw;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
volatile int* q = reinterpret_cast<volatile int*>(sm + PG_OQ);
int4* tab0 = reinterpret_cast<int4*>(sm + PG_OT);
int4* tab = tab0 + 64;
int* lt = reinterpret_cast<int*>(sm + PG_OM + 64);
const uint32_t rg0 = smem_u32(sm + PG_OW), mb0 = smem_u32(sm + PG_OB);
const int fe = blockIdx.x % 32, fu = blockIdx.x / 32;
if (tid == PG_NW * 32) {
for (int s = 0; s < PG_RS; ++s) { mbar_init(mb0 + s * 8, 1); mbar_init(mb0 + (PG_RS + s) * 8, PG_NW); }
for (int s = 0; s < PG_XSL; ++s) { mbar_init(mb0 + (2 * PG_RS + s) * 8, 1); mbar_init(mb0 + (2 * PG_RS + PG_XSL + s) * 8, PG_NW); }
mbar_init(mb0 + PG_OM - PG_OB, PG_NW); mbar_init(mb0 + PG_OM - PG_OB + 8, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
const uint8_t* fb = p.w1 + (size_t)(fe * GNRB1 + PG_BLK * fu) * (16 * CSTEP);
#pragma unroll
for (int ks = 0; ks < 0; ++ks) {
mbar_expect(mb0 + ks * 8, PG_CS);
#pragma unroll
for (int j = 0; j < PG_BLK; ++j) bulk_g2s(rg0 + ks * PG_CS + j * CSTEP, fb + (size_t)(16 * j + ks) * CSTEP, CSTEP, mb0 + ks * 8);
}
}
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
const int c = p.cnt[lane], nt = (c + 63) >> 6;
const bool hit = __shfl_sync(0xffffffffu, c, fe) > 0;
int incl = nt, cincl = c;
#pragma unroll
for (int dd = 1; dd < 32; dd <<= 1) {
const int a = __shfl_up_sync(0xffffffffu, incl, dd), b = __shfl_up_sync(0xffffffffu, cincl, dd);
if (lane >= dd) { incl += a; cincl += b; }
}
const int T = __shfl_sync(0xffffffffu, incl, 31);
if (warp == 0) {
const int ts = incl - nt, cx = cincl - c;
for (int k = 0; k < nt; ++k) {
const int j0 = k * 64;
tab0[ts + k] = make_int4(lane, j0, min(c - j0, 64), (FIXCAP ? lane * (p.P >> 3) : cx) + j0);
}
}
if (NORM && tid < (p.P >> 3)) reinterpret_cast<float*>(sm + PG_OR)[tid] = rsqrtf(p.ssn[tid] * (1.f / KD) + 1e-5f);
__syncthreads();
if (tid < T) {
const int4 my = tab0[tid];
int r = 0;
for (int k = 0; k < T; ++k) { const int z = tab0[k].z; r += (z > my.z) || (z == my.z && k < tid); }
const int A = T >> 1, NN = T - A, NF = NN >= 6 ? 4 : 0, K0 = NN - 1 - NF;
const int pos = r < A ? (r < K0 ? NF + 2 * r : NF + K0 + r) : r - A == NN - 1 ? T - 1 : r - A >= K0 ? r - A - K0 : NF + 2 * (r - A) + 1;
tab[pos] = my;
if (tid == T - 1 || tab0[tid + 1].x != my.x) lt[my.x] = pos;
}
const int UA = T * PG_UA, U = T * (PG_UA + PG_UB), G = gridDim.x;
const int UQ = U;
#define PG_TICKET(qv, v, half, k0, k1, sidx) do { v = qv; half = 0; k0 = 0; k1 = PG_NSTEP; sidx = -1; } while (0)
if (tid == 0) {
q[8] = 0;
q[13] = 0;
}
__syncthreads();
if (warp >= PG_NW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(PG_REGP));
if (warp == PG_NW) {
if (lane == 0) {
int n = 0, first = -1;
if (hit) { first = lt[fe] * PG_UA + fu; }
for (int i = 0;; ++i) {
int qv = first;
while (qv < 0) {
qv = (int)atomicInc(reinterpret_cast<unsigned*>(p.sync), (unsigned)(UQ + G - 1));
if (qv < UA && lt[tab[qv / PG_UA].x] == qv / PG_UA && tab[qv / PG_UA].x + 32 * (qv % PG_UA) < G) qv = -1;
}
const int k00 = first >= 0 ? 0 : 0;
first = -1;
q[i & 3] = qv;
__threadfence_block();
q[8] = i + 1;
if (qv >= UQ) break;
int v, half, k0, k1, sidx;
PG_TICKET(qv, v, half, k0, k1, sidx);
bool glu; int t, u;
pg_decode(UA, v, glu, t, u);
const int e = tab[t].x;
const uint8_t* wb = (glu ? p.w1 : p.w2) + (size_t)(e * (glu ? GNRB1 : GNRB2) + PG_BLK * u) * (16 * CSTEP);
for (int ks = k0 + k00; ks < k1; ++ks, ++n) {
const int ws = n % PG_RS;
if (n >= PG_RS) mbar_wait(mb0 + (PG_RS + ws) * 8, ((n / PG_RS) - 1) & 1);
mbar_expect(mb0 + ws * 8, PG_CS);
#pragma unroll
for (int j = 0; j < PG_BLK; ++j) bulk_g2s(rg0 + ws * PG_CS + j * CSTEP, wb + (size_t)(16 * j + ks) * CSTEP, CSTEP, mb0 + ws * 8);
}
}
}
return;
}
if (warp == PG_NW + 1) {
if (lane == 0) {
asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&maps) : "memory");
int n = 0;
for (int i = 0;; ++i) {
while (q[8] < i + 1) __nanosleep(64);
const int qv = q[i & 3];
if (qv >= UQ) break;
int v, half, k0, k1, sidx;
PG_TICKET(qv, v, half, k0, k1, sidx);
bool glu; int t, u;
pg_decode(UA, v, glu, t, u);
const int4 tb = tab[t];
const int N = ((tb.z + 7) >> 3) * 8;
const CUtensorMap* map = (glu ? maps.xg : maps.in) + (N >> 3) - 1;
for (int ks = k0; ks < k1; ++ks, ++n) {
const int xs = n % PG_XSL;
if (!glu) {
const int* df = p.done + t * PG_UA + (4 / PG_BLK) * ks;
#pragma unroll
for (int j = 0; j < 4 / PG_BLK; ++j) while (ld_acquire(df + j) < 1) __nanosleep(128);
}
if (n >= PG_XSL) mbar_wait(mb0 + (2 * PG_RS + PG_XSL + xs) * 8, ((n / PG_XSL) - 1) & 1);
mbar_expect(mb0 + (2 * PG_RS + xs) * 8, 4 * N * 128);
#pragma unroll
for (int kc = 0; kc < 4; ++kc) pg_tma(smem_u32(sm) + xs * PG_XS + kc * (N * 128), map, mb0 + (2 * PG_RS + xs) * 8, ks * 256 + kc * 64, tb.w);
}
}
}
return;
}
if (warp == PG_NW + 2) {
const uint32_t mf = mb0 + PG_OM - PG_OB, st = smem_u32(sm + PG_OS);
uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
for (int hs = 0;; ++hs) {
mbar_wait(mf, hs & 1);
const int v = q[12];
if (v < 0) {
asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive1(mf + 8);
return;
}
bool glu; int t, u;
pg_decode(UA, v, glu, t, u);
const int4 tb = tab[t];
if (glu) {
__nv_bfloat16* dst = p.inter + (size_t)tb.w * KD + PG_BLK * u * 64;
if (lane == 0) {
#pragma unroll 1
for (int n = 0; n < tb.z; ++n) pg_s2g(dst + (size_t)n * KD, st + n * PG_G1S, 256);
}
} else {
const int* lp = p.lists + tb.x * p.P + tb.y;
const int l0 = lane < tb.z ? lp[lane] : 0, l1 = lane + 32 < tb.z ? lp[lane + 32] : 0;
float* yb = p.y + PG_BLK * u * 128;
#pragma unroll 1
for (int n = 0; n < tb.z; ++n) {
const int row = __shfl_sync(0xffffffffu, n < 32 ? l0 : l1, n & 31);
if (lane == 0) pg_s2gh(yb + (size_t)row * KD, st + n * PG_G2S, 1024, pol);
}
}
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive1(mf + 8);
if (glu || p.out) {
asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
asm volatile("fence.proxy.async.global;\n" ::: "memory");
__syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(glu ? p.done + t * PG_UA + u : p.done + 8192 + 32 * tb.x) : "memory");
}
}
}
if (warp == PG_NW + 3 && p.out) {
for (int k = 0;; ++k) {
asm volatile("bar.sync %0, %1;\n" :: "r"(2 + (k & 1)), "n"(PG_NW * 32 + 32) : "memory");
const int e = q[14 + (k & 1)];
if (e < 0) break;
if (lane == 0) { __threadfence(); atomicAdd(p.done + 8192 + 32 * e, 1); }
__syncwarp();
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(PG_REGC));
int seq = 0, xseq = 0, prev = -1;
int ho = 0;
if (!hit) {
if (lane == 0) {
#pragma unroll
for (int s = 0; s < 0; ++s) { mbar_wait(mb0 + s * 8, 0); mbar_arrive1(mb0 + (PG_RS + s) * 8); }
}
seq = 0;
}
#pragma unroll 1
for (int i = 0;; ++i) {
while (q[8] < i + 1) __nanosleep(32);
const int qv = q[i & 3];
if (qv >= UQ) break;
int v, half, k0, k1, sidx;
PG_TICKET(qv, v, half, k0, k1, sidx);
const int ntt = [&] { bool glu; int t, u; pg_decode(UA, v, glu, t, u); return (tab[t].z + 7) >> 3; }();
switch (ntt) {
case 1: pg_seg<8, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
case 2: pg_seg<16, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
case 3: pg_seg<24, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
case 4: pg_seg<32, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
case 5: pg_seg<40, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
case 6: pg_seg<48, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
case 7: pg_seg<56, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
default: pg_seg<64, NORM>(p, sm, seq, xseq, prev, v, UA, mb0, half, k0, k1, sidx, ho); break;
}
}
mbar_wait(mb0 + PG_OM - PG_OB + 8, pg_uni((ho & 1) ^ 1));
if (tid == 0) q[12] = -1;
__syncwarp();
if (lane == 0) mbar_arrive1(mb0 + PG_OM - PG_OB);
mbar_wait(mb0 + PG_OM - PG_OB + 8, pg_uni(ho & 1));
if (p.out) {
pg_bar();
const int kb = q[13];
if (tid == 0) q[14 + (kb & 1)] = -1;
asm volatile("bar.arrive %0, %1;\n" :: "r"(2 + (kb & 1)), "n"(PG_NW * 32 + 32) : "memory");
pg_fin(p, sm);
}
else {
pg_bar();
if (tid == 0) {
__threadfence();
q[9] = atomicInc(reinterpret_cast<unsigned*>(p.sync + 127), G - 1) == (unsigned)(G - 1);
}
}
pg_bar();
if (q[9]) for (int i = tid; i < 64 * GNRB1; i += PG_NW * 32) p.done[i] = 0;
if (q[9]) for (int i = tid; i < p.nz; i += PG_NW * 32) p.zf[i] = 0;
if (q[9] && p.out) for (int i = tid; i < 33; i += PG_NW * 32) p.done[8192 + 32 * i] = 0;
}
static CUtensorMap pg_map(const void* ptr, uint64_t rows, uint32_t n) {
static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
if (!encode) {
cudaDriverEntryPointQueryResult qq;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &qq);
TORCH_CHECK(encode && qq == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
}
CUtensorMap map;
cuuint64_t dims[2] = {(cuuint64_t)KD, rows};
cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
cuuint32_t box[2] = {64, n};
cuuint32_t es[2] = {1, 1};
CUresult r = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
return map;
}
template <bool NORM, bool COMPACT, bool FIXCAP>
void launch_pg(const PGParams& p, const PGMaps& maps, cudaStream_t st) {
static int sms = 0;
if (!sms) {
cudaFuncSetAttribute(pg_kernel<NORM, COMPACT, FIXCAP>, cudaFuncAttributeMaxDynamicSharedMemorySize, PG_SMEM);
int dev; cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(sms * PG_CPS); cfg.blockDim = dim3(PG_NT); cfg.dynamicSmemBytes = PG_SMEM; cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = 1;
const cudaError_t e = cudaLaunchKernelEx(&cfg, pg_kernel<NORM, COMPACT, FIXCAP>, p, maps);
TORCH_CHECK(e == cudaSuccess, "launch of the persistent grouped grid: ", cudaGetErrorString(e));
}
constexpr int RP_LD = 4096 + 2 * 256;
struct RPParams {
const float* pooled; const float* bias; const __nv_bfloat16* gain; const int* local_start;
int* topk_ids; float* topk_w; int* ids; int* cnt; int* lists; __nv_bfloat16* xg; int* sync;
int T;
const __nv_bfloat16* pooled16; const float* part; int nparts;
};
__device__ __forceinline__ float rp_ex2(float x) {
float r;
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ float rp_div(float a, float b) {
float r;
asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
return r;
}
template <bool EARLY, bool SPLIT>
__global__ void __launch_bounds__(256) route_prep_kernel(const RPParams p) {
__shared__ __align__(16) uint32_t row[KD / 2];
__shared__ float red[8];
__shared__ int dst[8];
const int tok = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
uint2 gw[4];
#pragma unroll
for (int i = 0; i < 4; i++) gw[i] = __ldg(reinterpret_cast<const uint2*>(p.gain) + tid + 256 * i);
float bv[8];
if (warp == 0) {
#pragma unroll
for (int v = 0; v < 2; v++) {
const float4 b = __ldg(reinterpret_cast<const float4*>(p.bias + v * 128 + lane * 4));
bv[v * 4] = b.x; bv[v * 4 + 1] = b.y; bv[v * 4 + 2] = b.z; bv[v * 4 + 3] = b.w;
}
}
if (EARLY) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
asm volatile("griddepcontrol.wait;\n" ::: "memory");
if (!EARLY) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
if (tok == 0 && tid < 127) p.sync[1 + tid] = 0;
const float* x = p.pooled + (size_t)tok * RP_LD;
float4 lg[2][4];
if (SPLIT && warp == 0) {
#pragma unroll
for (int v = 0; v < 2; v++)
#pragma unroll
for (int q = 0; q < 4; q++)
if (q < p.nparts) lg[v][q] = __ldcs(reinterpret_cast<const float4*>(p.part + ((size_t)q * p.T + tok) * 256 + v * 128 + lane * 4));
}
float4 xv[4];
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 4; i++) {
if constexpr (SPLIT) {
const uint2 u = __ldcs(reinterpret_cast<const uint2*>(p.pooled16 + (size_t)tok * KD) + tid + 256 * i);
const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
xv[i] = make_float4(a.x, a.y, b.x, b.y);
} else {
xv[i] = __ldcs(reinterpret_cast<const float4*>(x) + tid + 256 * i);
}
ss += xv[i].x * xv[i].x + xv[i].y * xv[i].y + xv[i].z * xv[i].z + xv[i].w * xv[i].w;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[warp] = ss;
if constexpr (!SPLIT) __syncthreads();
if (warp == 0) {
float sc[8], key[8];
#pragma unroll
for (int v = 0; v < 2; v++) {
const int base = 4096 + v * 128 + lane * 4;
float4 h = make_float4(0.f, 0.f, 0.f, 0.f), l = h;
if constexpr (SPLIT) {
float4 t[4];
#pragma unroll
for (int q = 0; q < 4; q++)
if (q < p.nparts) t[q] = lg[v][q];
#pragma unroll
for (int q = 0; q < 4; q++)
if (q < p.nparts) { h.x += t[q].x; h.y += t[q].y; h.z += t[q].z; h.w += t[q].w; }
} else {
h = __ldcs(reinterpret_cast<const float4*>(x + base));
l = __ldcs(reinterpret_cast<const float4*>(x + base + 256));
}
const float gv[4] = {h.x + l.x, h.y + l.y, h.z + l.z, h.w + l.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
sc[v * 4 + j] = rp_div(1.0f, rp_ex2((0.0f - gv[j] * 0.1767766952966369f) * 1.4426950408889634f) + 1.0f);
key[v * 4 + j] = bv[v * 4 + j] + sc[v * 4 + j];
}
}
float score_sum = 0.f, out_score = 0.f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < 8; k++) {
float bk = key[0], bs = sc[0];
int bj = 0;
#pragma unroll
for (int j = 1; j < 8; j++)
if (key[j] > bk) { bk = key[j]; bs = sc[j]; bj = j; }
const int mine = (bj >> 2) * 128 + lane * 4 + (bj & 3);
const unsigned u = __float_as_uint(bk), kb = u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
const unsigned mx = __reduce_max_sync(0xffffffffu, kb);
const int be = (int)__reduce_min_sync(0xffffffffu, kb == mx ? (unsigned)mine : 0xffffffffu);
bs = __shfl_sync(0xffffffffu, bs, (be & 127) >> 2);
if (be == mine) {
#pragma unroll
for (int j = 0; j < 8; j++)
if (j == bj) key[j] = -__builtin_huge_valf();
}
score_sum += bs;
if (lane == k) { out_id = be; out_score = bs; }
}
score_sum += 1e-15f;
const float inv = rp_div(1.0f, score_sum);
if (lane < 8) {
const int local = (out_id - *p.local_start + 256) % 256;
const int e = local < 32 ? local : -1;
p.topk_ids[tok * 8 + lane] = out_id;
p.topk_w[tok * 8 + lane] = out_score * inv;
p.ids[tok * 8 + lane] = e;
int d = -1;
if (e >= 0) {
const int slot = atomicAdd(p.cnt + e, 1);
p.lists[e * p.T * 8 + slot] = tok * 8 + lane;
d = e * p.T + slot;
}
dst[lane] = d;
}
}
if constexpr (SPLIT) __syncthreads();
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) tot += red[w];
const float rstd = rsqrtf(tot * (1.f / KD) + 1e-5f);
#pragma unroll
for (int i = 0; i < 4; i++) {
const int c = tid + 256 * i, b = c >> 4, t = (c >> 2) & 3, s = c & 3;
const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&gw[i].x);
const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&gw[i].y);
const float y0 = __fmul_rn(__fmul_rn(xv[i].x, rstd), __low2float(g01));
const float y1 = __fmul_rn(__fmul_rn(xv[i].y, rstd), __high2float(g01));
const float y2 = __fmul_rn(__fmul_rn(xv[i].z, rstd), __low2float(g23));
const float y3 = __fmul_rn(__fmul_rn(xv[i].w, rstd), __high2float(g23));
const __nv_bfloat162 lo = __floats2bfloat162_rn(y0, y1), hi = __floats2bfloat162_rn(y2, y3);
row[32 * b + 8 * s + t] = *reinterpret_cast<const uint32_t*>(&lo);
row[32 * b + 8 * s + 4 + t] = *reinterpret_cast<const uint32_t*>(&hi);
}
__syncthreads();
const uint4 r0 = reinterpret_cast<const uint4*>(row)[tid], r1 = reinterpret_cast<const uint4*>(row)[tid + 256];
#pragma unroll
for (int k = 0; k < 8; k++) {
const int d = dst[k];
if (d >= 0) {
uint4* o = reinterpret_cast<uint4*>(p.xg + (size_t)d * KD);
o[tid] = r0;
o[tid + 256] = r1;
}
}
}
void launch_route_prep(const RPParams& p, bool pdl, bool early, cudaStream_t st) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(p.T); cfg.blockDim = dim3(256); cfg.stream = st;
cudaLaunchAttribute at[1];
at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
if (p.part) {
if (early) cudaLaunchKernelEx(&cfg, route_prep_kernel<true, true>, p);
else cudaLaunchKernelEx(&cfg, route_prep_kernel<false, true>, p);
} else if (early) cudaLaunchKernelEx(&cfg, route_prep_kernel<true, false>, p);
else cudaLaunchKernelEx(&cfg, route_prep_kernel<false, false>, p);
}
}
void run(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out, int64_t lo, int64_t grid,
int64_t ks_a, int64_t ks_b, bool pdl, torch::Tensor rowss, torch::Tensor rflag, bool early) {
TORCH_CHECK(x.size(0) <= 32 && grid >= 128, "the skinny path needs M <= 32 and a share shorter than one job");
cudaStream_t st = at::cuda::getCurrentCUDAStream();
Params p;
p.lut = (const uint32_t*)lut.data_ptr(); p.topk = topk.data_ptr<int>(); p.topw = topw.data_ptr<float>();
p.inter = (__nv_bfloat16*)inter.data_ptr(); p.ybuf = ybuf.data_ptr<float>(); p.ss = ss.data_ptr<float>();
p.nw = (const __nv_bfloat16*)nw.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
p.M = x.size(0); p.lo = (int)lo;
p.rowss = rowss.numel() ? rowss.data_ptr<float>() : nullptr;
p.w = (const uint4*)w13.data_ptr(); p.gs = gs13.data_ptr<float>(); p.src = (const __nv_bfloat16*)x.data_ptr();
const bool rot = p.M > 8 && ks_a == 4 && ks_b == 8;
int* const rf = early ? (int*)rflag.data_ptr() : nullptr;
launch_phase<0>((int)ks_a, (int)grid, st, pdl, p, rot, rf);
p.w = (const uint4*)w2.data_ptr(); p.gs = gs2.data_ptr<float>(); p.src = (const __nv_bfloat16*)inter.data_ptr();
launch_phase<1>((int)ks_b, (int)grid, st, true, p, rot, rf);
launch(combine_kernel, 4 * p.M, 256, 0, st, true, p);
}
void run_claim(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
torch::Tensor ybuf, torch::Tensor ctr,
torch::Tensor out, int64_t lo, int64_t sms, bool pdl, torch::Tensor rowss, bool combine) {
TORCH_CHECK(x.size(0) == 1, "the claim path needs M 1");
TORCH_CHECK(2 * sms <= 512, "claim A's first wave must lie in one W13 job");
cudaStream_t st = at::cuda::getCurrentCUDAStream();
DParams p;
p.lut = (const uint32_t*)lut.data_ptr(); p.topk = topk.data_ptr<int>(); p.topw = topw.data_ptr<float>();
p.inter = (__nv_bfloat16*)inter.data_ptr(); p.ybuf = ybuf.data_ptr<float>();
p.nw = (const __nv_bfloat16*)nw.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
p.ctr = ctr.data_ptr<int>();
p.M = x.size(0); p.lo = (int)lo;
p.rowss = rowss.numel() ? rowss.data_ptr<float>() : nullptr;
DParams pa = p, pb = p;
pa.w = (const uint4*)w13.data_ptr(); pa.gs = gs13.data_ptr<float>(); pa.src = (const __nv_bfloat16*)x.data_ptr();
pb.w = (const uint4*)w2.data_ptr(); pb.gs = gs2.data_ptr<float>(); pb.src = (const __nv_bfloat16*)inter.data_ptr();
launch(claim_kernel<0>, (int)(2 * sms), DT, 0, st, pdl, pa);
launch(claim_kernel<1>, (int)(2 * sms), DT, 0, st, true, pb);
if (combine) launch(claim_combine_kernel, 1, DT, 0, st, true, pb);
}
static GParams grouped_params(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2,
torch::Tensor lut, torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg,
torch::Tensor inter, torch::Tensor y, torch::Tensor sync, int64_t P, int64_t maxt) {
TORCH_CHECK(w13.size(1) == GNRB1 * 8 && w2.size(1) == GNRB2 * 8, "the grouped path needs I = H = 4096");
GParams p;
p.w1 = (const uint8_t*)w13.data_ptr(); p.w2 = (const uint8_t*)w2.data_ptr();
p.gs1 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.lut = (const uint32_t*)lut.data_ptr();
p.cnt = cnt.data_ptr<int>();
p.lists = lists.data_ptr<int>(); p.xg = (const __nv_bfloat16*)xg.data_ptr();
p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.sync = sync.data_ptr<int>();
p.ssn = nullptr; p.ssp = nullptr; p.nw = nullptr;
p.P = (int)P; p.maxt = (int)maxt;
return p;
}
void grouped(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
torch::Tensor sync, int64_t P, int64_t maxt) {
launch_grouped<false, true>(grouped_params(w13, w2, gs13, gs2, lut, cnt, lists, xg, inter, y, sync, P, maxt),
at::cuda::getCurrentCUDAStream());
}
void grouped_norm(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
torch::Tensor sync, int64_t P, int64_t maxt, torch::Tensor ssn, bool compact, torch::Tensor ssp, torch::Tensor nw) {
GParams p = grouped_params(w13, w2, gs13, gs2, lut, cnt, lists, xg, inter, y, sync, P, maxt);
TORCH_CHECK(P <= 128 * 8, "the grouped grid's 1 / rms table holds 128 tokens");
p.ssn = ssn.data_ptr<float>();
if (ssp.numel()) {
TORCH_CHECK(ssp.numel() >= P * 32, "the partial sums hold 32 slots a route");
p.ssp = ssp.data_ptr<float>(); p.nw = (const __nv_bfloat16*)nw.data_ptr();
}
if (compact && P == 128 * 8) launch_grouped<true, true, false, true>(p, at::cuda::getCurrentCUDAStream());
else if (compact) launch_grouped<true, true>(p, at::cuda::getCurrentCUDAStream());
else launch_grouped<true, false>(p, at::cuda::getCurrentCUDAStream());
}
void grouped_pg(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
torch::Tensor sync, int64_t P, int64_t maxt, torch::Tensor ssn, bool norm, bool fixcap, torch::Tensor done,
torch::Tensor rid, torch::Tensor rwt, torch::Tensor nw, torch::Tensor out, double eps) {
PGParams p;
p.w1 = (const uint8_t*)w13.data_ptr(); p.w2 = (const uint8_t*)w2.data_ptr();
p.gs1 = gs13.data_ptr<float>(); p.gs2 = gs2.data_ptr<float>(); p.lut = (const uint32_t*)lut.data_ptr();
p.cnt = cnt.data_ptr<int>(); p.lists = lists.data_ptr<int>(); p.xg = (const __nv_bfloat16*)xg.data_ptr();
p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.sync = sync.data_ptr<int>();
p.ssn = norm ? ssn.data_ptr<float>() : nullptr; p.done = done.data_ptr<int>();
const bool fin = out.numel() > 0;
TORCH_CHECK(!fin || (fixcap && (P >> 3) <= 4096 && done.numel() > 8192 + 32 * 33), "the in-engine combine runs on the FIXCAP path up to 4096 tokens");
p.zf = fixcap ? (int*)ssn.data_ptr() : nullptr; p.nz = fixcap ? (int)(P >> 3) : 0;
p.rid = fin ? (const int*)rid.data_ptr() : nullptr; p.rwt = fin ? rwt.data_ptr<float>() : nullptr;
p.nw = fin ? (const __nv_bfloat16*)nw.data_ptr() : nullptr; p.out = fin ? (__nv_bfloat16*)out.data_ptr() : nullptr; p.eps = (float)eps;
p.P = (int)P; p.maxt = (int)maxt;
PGMaps maps;
for (int i = 0; i < 8; ++i) { maps.xg[i] = pg_map(xg.data_ptr(), xg.size(0), 8 * (i + 1)); maps.in[i] = pg_map(inter.data_ptr(), inter.size(0), 8 * (i + 1)); }
cudaStream_t st = at::cuda::getCurrentCUDAStream();
if (norm) launch_pg<true, true, false>(p, maps, st);
else if (fixcap) launch_pg<false, true, true>(p, maps, st);
else launch_pg<false, true, false>(p, maps, st);
}
void grouped_fix(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
torch::Tensor sync, int64_t P, int64_t maxt) {
launch_grouped<false, true, true, true>(grouped_params(w13, w2, gs13, gs2, lut, cnt, lists, xg, inter, y, sync, P, maxt),
at::cuda::getCurrentCUDAStream());
}
void route_prep(torch::Tensor pooled, torch::Tensor bias, torch::Tensor gain, torch::Tensor local_start,
torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor ids, torch::Tensor cnt,
torch::Tensor lists, torch::Tensor xg, torch::Tensor sync, bool pdl, bool early) {
TORCH_CHECK(pooled.size(1) == RP_LD && pooled.stride(0) == RP_LD && gain.numel() == KD,
"route_prep needs the stacked FP32 [T, 4608] output and a 4096-wide gain");
RPParams p{pooled.data_ptr<float>(), bias.data_ptr<float>(), (const __nv_bfloat16*)gain.data_ptr(),
local_start.data_ptr<int>(), topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), ids.data_ptr<int>(),
cnt.data_ptr<int>(), lists.data_ptr<int>(), (__nv_bfloat16*)xg.data_ptr(), sync.data_ptr<int>(),
(int)pooled.size(0), nullptr, nullptr, 0};
launch_route_prep(p, pdl, early, at::cuda::getCurrentCUDAStream());
}
void route_prep_split(torch::Tensor pooled, torch::Tensor part, torch::Tensor bias, torch::Tensor gain,
torch::Tensor local_start, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor ids, torch::Tensor cnt,
torch::Tensor lists, torch::Tensor xg, torch::Tensor sync, bool pdl, bool early) {
TORCH_CHECK(pooled.size(1) == KD && pooled.stride(0) == KD && part.size(0) <= 4 && part.size(1) == pooled.size(0) && part.size(2) == 256,
"route_prep_split needs BF16 [T, 4096] pooler rows and [S, T, 256] logit partials");
RPParams p{nullptr, bias.data_ptr<float>(), (const __nv_bfloat16*)gain.data_ptr(),
local_start.data_ptr<int>(), topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), ids.data_ptr<int>(),
cnt.data_ptr<int>(), lists.data_ptr<int>(), (__nv_bfloat16*)xg.data_ptr(), sync.data_ptr<int>(),
(int)pooled.size(0), (const __nv_bfloat16*)pooled.data_ptr(), part.data_ptr<float>(), (int)part.size(0)};
launch_route_prep(p, pdl, early, at::cuda::getCurrentCUDAStream());
}
"""

CPP_SRC = """
void run(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
         torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
         torch::Tensor ybuf, torch::Tensor ss, torch::Tensor out, int64_t lo, int64_t grid,
         int64_t ks_a, int64_t ks_b, bool pdl, torch::Tensor rowss, torch::Tensor rflag, bool early);
void run_claim(torch::Tensor x, torch::Tensor topk, torch::Tensor topw, torch::Tensor w13, torch::Tensor w2,
               torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut, torch::Tensor nw, torch::Tensor inter,
               torch::Tensor ybuf, torch::Tensor ctr,
               torch::Tensor out, int64_t lo, int64_t sms, bool pdl, torch::Tensor rowss, bool combine);
void grouped(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
             torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
             torch::Tensor sync, int64_t P, int64_t maxt);
void grouped_norm(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
                  torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
                  torch::Tensor sync, int64_t P, int64_t maxt, torch::Tensor ssn, bool compact, torch::Tensor ssp, torch::Tensor nw);
void grouped_fix(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
                 torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
                 torch::Tensor sync, int64_t P, int64_t maxt);
void route_prep(torch::Tensor pooled, torch::Tensor bias, torch::Tensor gain, torch::Tensor local_start,
                torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor ids, torch::Tensor cnt,
                torch::Tensor lists, torch::Tensor xg, torch::Tensor sync, bool pdl, bool early);
void route_prep_split(torch::Tensor pooled, torch::Tensor part, torch::Tensor bias, torch::Tensor gain,
                      torch::Tensor local_start, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor ids,
                      torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor sync, bool pdl, bool early);
void grouped_pg(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor lut,
                torch::Tensor cnt, torch::Tensor lists, torch::Tensor xg, torch::Tensor inter, torch::Tensor y,
                torch::Tensor sync, int64_t P, int64_t maxt, torch::Tensor ssn, bool norm, bool fixcap, torch::Tensor done,
                torch::Tensor rid, torch::Tensor rwt, torch::Tensor nw, torch::Tensor out, double eps);
"""


def _build(table):
 return _unit(
 name=f"moe_fz_g3pub_jt{JT}_nb{NBUF}_c{CHB}_t{int(table)}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
 functions=["run", "run_claim", "grouped", "grouped_norm", "grouped_fix", "route_prep", "route_prep_split", "grouped_pg"],
 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DJT={JT}", f"-DNBUF={NBUF}", f"-DCHB={CHB}"]
 + (["-DSCALE_TABLE"] if table else []))


def _rotation(reg, bit):
 if reg == 3:
  return 14 if bit % 16 == 8 else 6
 return (0, 4, 10)[reg]


def _word_bit_positions():
 pos = []
 for h in range(2):
  for j in range(4):
   reg, half = h + 2 * (j >> 1), j & 1
   pos.append([(16 * half + off - _rotation(reg, 16 * half + off)) % 32 for off in (6, 7, 8, 15)])
 flat = [b for p in pos for b in p]
 assert sorted(flat) == list(range(32))
 return pos


def _dq_rows(dq):
 m = 0x81C081C0
 cols = [dq(1 << j) for j in range(32)]
 return [sum(((cols[j][o] >> b) & 1) << j for j in range(32)) for o in range(4) for b in range(32) if m >> b & 1]


def _dq_old(q):
 m, rl = 0x81C081C0, lambda x, k: ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF
 return q & m, (q * 16) & m, rl(q, 10) & m, ((q * 64) & 0x80C080C0) | (rl(q, 14) & 0x01000100)


def _dq_new(q):
 m, rl = 0x81C081C0, lambda x, k: ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF
 ax = rl(q, 3)
 bx = q ^ ax
 return q & m, ax & m, (bx << 5) & m, rl(bx, 11) & m


def _recode_groups():
 rows = [list(r) for r in zip(_dq_rows(_dq_new), _dq_rows(_dq_old))]
 for c in range(32):
  p = next(i for i in range(c, 32) if rows[i][0] >> c & 1)
  rows[c], rows[p] = rows[p], rows[c]
  for i in range(32):
   if i != c and rows[i][0] >> c & 1:
    rows[i] = [rows[i][0] ^ rows[c][0], rows[i][1] ^ rows[c][1]]
 masks = [0] * 32
 for i in range(32):
  for j in range(32):
   if rows[i][1] >> j & 1:
    masks[(i - j) % 32] |= 1 << j
 return [(d, m) for d, m in enumerate(masks) if m]


_RECODE = _recode_groups()


def _recode(word):
 out = torch.zeros_like(word)
 for d, m in _RECODE:
  t = word & m
  out ^= ((t << d) | (t >> (32 - d))) & 0xFFFFFFFF
 return out


def _pack_units(codes, sf, gate_up, table):
 rows = codes.shape[0]
 units = rows // 16
 dev = codes.device
 if gate_up:
  u = torch.arange(units, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
  order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
 else:
  order = torch.arange(rows, device=dev)
 c = codes[order]
 nch = 64 // CHB
 nib = torch.stack((c & 0xF, c >> 4), -1).reshape(units, 2, 8, nch, CHB, 4, 4, 4)  # u h g c b t s j
 nib = nib.permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(-1, 8).to(torch.int64)       # [u c b g t s], (h j)
 word = torch.zeros(nib.shape[0], dtype=torch.int64, device=dev)
 for el, bits in enumerate(_word_bit_positions()):
  for i, b in enumerate(bits):
   word |= ((nib[:, el] >> i) & 1) << b
 word = _recode(word).to(torch.int32).view(torch.uint8).reshape(units, nch, 512 * CHB)
 s = sf.view(torch.uint8)[order].reshape(units, 2, 8, nch, CHB, 4)                 # u h g c b t
 if table:
  s = s.permute(0, 3, 2, 5, 4, 1).reshape(units, nch, 64 * CHB)                     # u c g t b h
  return torch.cat((word, s), 2).reshape(units, 36864)
 n = s.permute(0, 3, 2, 5, 4, 1).reshape(units, nch, 32, 8, 2).to(torch.int64) - 0x48
 hs = 16 * torch.arange(2, device=dev)
 w0 = (n[..., 0, :] << (hs + 4)) + (n[..., 1, :] << (hs + 10)) + ((n[..., 6, :] & 15) << hs)
 w1 = (n[..., 2, :] << (hs + 4)) + (n[..., 3, :] << (hs + 10)) + ((n[..., 7, :] & 15) << hs)
 w2 = (n[..., 4, :] << (hs + 4)) + (n[..., 5, :] << (hs + 10)) + ((n[..., 6, :] >> 4) << hs) + ((n[..., 7, :] >> 4) << (hs + 2))
 w = torch.stack((w0.sum(-1), w1.sum(-1)), -1).to(torch.int32).view(torch.uint8).reshape(units, nch, 256)
 w2 = w2.sum(-1).to(torch.int32).view(torch.uint8).reshape(units, nch, 128)
 return torch.cat((word, w, w2), 2).reshape(units, 35840)


def _pack_grouped(codes, sf, gate_up, table):
 rows = codes.shape[0]
 units = rows // 16
 dev = codes.device
 if gate_up:
  u = torch.arange(units, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
  order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
 else:
  order = torch.arange(rows, device=dev)
 c = codes[order]
 nib = torch.stack((c & 0xF, c >> 4), -1).reshape(units, 2, 8, 16, 4, 4, 4, 4)     # u h g ks b t s j
 nib = nib.permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(-1, 8).to(torch.int64)          # [u ks b g t s], (h j)
 word = torch.zeros(nib.shape[0], dtype=torch.int64, device=dev)
 for el, bits in enumerate(_word_bit_positions()):
  for i, b in enumerate(bits):
   word |= ((nib[:, el] >> i) & 1) << b
 word = _recode(word).to(torch.int32).view(torch.uint8).reshape(units, 16, 2048)
 s = sf.view(torch.uint8)[order].reshape(units, 2, 8, 16, 4, 4)                     # u h g ks b t
 if table:
  s = s.permute(0, 3, 2, 5, 4, 1).reshape(units, 16, 256)                            # u ks g t b h
  return torch.cat((word, s), 2).reshape(units, 36864)
 n = s.permute(0, 3, 2, 5, 4, 1).reshape(units, 16, 32, 4, 2).to(torch.int64) - 0x48
 hs = 16 * torch.arange(2, device=dev)
 w = (n[..., 0, :] << (hs + 4)) + (n[..., 1, :] << (hs + 10)) + ((n[..., 2, :] & 15) << hs)
 w = w.sum(-1).to(torch.int32).view(torch.uint8).reshape(units, 16, 128)
 hb = (n[..., 2, :] >> 4) | (n[..., 3, :] << 2)
 hh = (hb[..., 0] | (hb[..., 1] << 8)).to(torch.int16).view(torch.uint8).reshape(units, 16, 64)
 return torch.cat((word, w, hh), 2).reshape(units, 35840)


@triton.jit
def _prep(ids_ptr, cnt_ptr, lists_ptr, x_ptr, xg_ptr, sync_ptr, P, E: tl.constexpr, PB: tl.constexpr,
K: tl.constexpr):
 gdc_wait()
 m = tl.program_id(0)
 j = tl.arange(0, PB)
 ids = tl.load(ids_ptr + j, mask=j < P, other=-1)
 local = (ids >= 0) & (ids < E)
 if m < E:
  tl.store(cnt_ptr + m, tl.sum((ids == m).to(tl.int32), axis=0))
 if m == 0:
  tl.store(sync_ptr + 1 + tl.arange(0, 128), tl.zeros([128], dtype=tl.int32), mask=tl.arange(0, 128) < 127)
 q = tl.arange(0, K)
 r = q % 16
 src = (q // 64) * 64 + ((r % 8) // 2) * 16 + ((q // 16) % 4) * 4 + (r % 2) + 2 * (r // 8)
 row = tl.load(x_ptr + m.to(tl.int64) * K + src)
 for s in tl.static_range(8):
  i = m * 8 + s
  e = tl.load(ids_ptr + i)
  if (e >= 0) & (e < E):
   pos = tl.sum(((ids == e) & (j < i)).to(tl.int32), axis=0)
   base = tl.sum((local & (ids < e)).to(tl.int32), axis=0)
   tl.store(lists_ptr + e * P + pos, i)
   tl.store(xg_ptr + (base + pos).to(tl.int64) * K + q, row)


def _scale_lut(device):
 b = torch.arange(256, dtype=torch.int32).to(torch.uint8).view(torch.float8_e4m3fn).float()
 v = (b * 2.0 ** 119).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
 return (v | (v << 16)).to(device)


@triton.jit
def _combine(y_ptr, ids_ptr, wt_ptr, nw_ptr, out_ptr, ss_ptr, ready_ptr, eps, E: tl.constexpr, H: tl.constexpr,
ZERO: tl.constexpr = False, TRIG: tl.constexpr = False):
 if TRIG:
  tl.extra.cuda.gdc_launch_dependents()
 gdc_wait()
 t = tl.program_id(0)
 if ZERO:
  tl.store(ss_ptr + t, 0.0)
  if t == 0:
   tl.store(ready_ptr, 0)
 cols = tl.arange(0, H)
 nw = tl.load(nw_ptr + cols).to(tl.float32) + 1.0
 acc = tl.zeros([H], dtype=tl.float32)
 for s in tl.static_range(8):
  ex = tl.load(ids_ptr + t * 8 + s)
  if (ex >= 0) & (ex < E):
   y = tl.load(y_ptr + (t * 8 + s).to(tl.int64) * H + cols) * nw
   r = tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
   acc += y * (r * tl.load(wt_ptr + t * 8 + s))
 tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16), eviction_policy="evict_last")


@triton.jit
def _combine_wide(y_ptr, ids_ptr, wt_ptr, nw_ptr, out_ptr, ss_ptr, ready_ptr, eps, E: tl.constexpr,
H: tl.constexpr, READY: tl.constexpr = False, TRIG: tl.constexpr = False, PRE: tl.constexpr = False):
 if TRIG:
  tl.extra.cuda.gdc_launch_dependents()
 t = tl.program_id(0)
 cols = tl.arange(0, H)
 k = t * 8 + tl.arange(0, 8)
 if PRE:
  ex = tl.load(ids_ptr + k, cache_modifier=".cg")
  wt = tl.load(wt_ptr + k, cache_modifier=".cg")
  nw = tl.load(nw_ptr + cols).to(tl.float32) + 1.0
 gdc_wait()
 if not PRE:
  ex = tl.load(ids_ptr + k)
  wt = tl.load(wt_ptr + k)
  nw = tl.load(nw_ptr + cols).to(tl.float32) + 1.0
 tl.store(ss_ptr + t, 0.0)
 if READY:
  if t == 0:
   tl.store(ready_ptr, 0)
 ok = (ex >= 0) & (ex < E)
 y = tl.load(y_ptr + k.to(tl.int64)[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
 y = y * nw[None, :]
 r = tl.rsqrt(tl.sum(y * y, axis=1) / H + eps) * wt
 tl.store(out_ptr + t * H + cols, tl.sum(y * r[:, None], axis=0).to(tl.bfloat16), eviction_policy="evict_last")


@triton.jit
def _combine_split(y_ptr, ids_ptr, wt_ptr, nw_ptr, ssp_ptr, out_ptr, ss_ptr, ready_ptr, eps, E: tl.constexpr,
H: tl.constexpr, Q: tl.constexpr):
 tl.extra.cuda.gdc_launch_dependents()
 pid = tl.program_id(0)
 t = pid // Q
 cols = (pid % Q) * (H // Q) + tl.arange(0, H // Q)
 k = t * 8 + tl.arange(0, 8)
 ex = tl.load(ids_ptr + k, cache_modifier=".cg")
 wt = tl.load(wt_ptr + k, cache_modifier=".cg")
 nw = tl.load(nw_ptr + cols).to(tl.float32) + 1.0
 gdc_wait()
 if pid % Q == 0:
  tl.store(ss_ptr + t, 0.0)
  if t == 0:
   tl.store(ready_ptr, 0)
 ok = (ex >= 0) & (ex < E)
 part = tl.load(ssp_ptr + k[:, None] * 32 + tl.arange(0, 32)[None, :], mask=ok[:, None], other=0.0)
 y = tl.load(y_ptr + k.to(tl.int64)[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
 r = tl.rsqrt(tl.sum(part, axis=1) / H + eps) * wt
 tl.store(out_ptr + t * H + cols, tl.sum(y * nw[None, :] * r[:, None], axis=0).to(tl.bfloat16),
 eviction_policy="evict_last")


def _positive_normal(sf):
 b = sf.view(torch.uint8)
 return bool(((b & 0x80 == 0) & (b & 0x78 != 0) & (b != 0x7F)).all())


def _moe_scale_table(weights):
 E = LOCAL_COUNT
 w13s, w2s = weights["w13_sf"][:E], weights["w2_sf"][:E]
 return not (_positive_normal(w13s) and _positive_normal(w2s) and bool((w13s.view(torch.uint8) >= 0x48).all())
 and bool((w2s.view(torch.uint8) >= 0x48).all()))


def _moe_prepare(weights):
 device = weights["w13"].device
 E = LOCAL_COUNT
 table = _moe_scale_table(weights)
 gs = 2304 if table else 2240
 w13p = torch.stack([_pack_units(weights["w13"][e], weights["w13_sf"][e], True, table) for e in range(E)])
 w2p = torch.stack([_pack_units(weights["w2"][e], weights["w2_sf"][e], False, table) for e in range(E)])
 gw13 = torch.stack([_pack_grouped(weights["w13"][e], weights["w13_sf"][e], True, table) for e in range(E)])
 gw2 = torch.stack([_pack_grouped(weights["w2"][e], weights["w2_sf"][e], False, table) for e in range(E)])
 gw13 = gw13.view(E, -1, 8, 16, gs).permute(0, 1, 3, 2, 4).reshape(E, -1, 16 * gs)
 gw2 = gw2.view(E, -1, 8, 16, gs).permute(0, 1, 3, 2, 4).reshape(E, -1, 16 * gs)
 state = {
 "w13p": w13p, "w2p": w2p, "lut": _scale_lut(device),
 "inter": torch.empty((SKINNY_MAX_M * TOP_K, 4096), dtype=torch.bfloat16, device=device),
 "ybuf": torch.empty((SKINNY_MAX_M * TOP_K, 4096), dtype=torch.float32, device=device),
 "ss": torch.empty((SKINNY_MAX_M * TOP_K,), dtype=torch.float32, device=device),
 "rflag": torch.zeros((1,), dtype=torch.int64, device=device),
 "ctr": torch.zeros((2,), dtype=torch.int32, device=device),
 "grid": torch.cuda.get_device_properties(device).multi_processor_count,
 "gw13": gw13, "gw2": gw2, "sync": torch.zeros((128,), dtype=torch.int32, device=device),
 "pgdone": torch.zeros((64 * 64 + 264 * 64 * 8 + 264 * 16384,), dtype=torch.int32, device=device),
 "gs13": weights["w13_gs"][:E].float().contiguous(), "gs2": weights["w2_gs"][:E].float().contiguous(),
 "nw": weights["post_expert_norm"].contiguous(), "E": E, "n13": weights["w13"].shape[1],
 }
 return state


def _ks(m):
 return KS[min(b for b in KS if b >= m)]


def _ph16_early(m):
 return 8 < m <= 16 and _ks(m) == (4, 8)


def _moe_skinny(x, ids, wts, state, rowss, pdl, early):
 out = torch.empty_like(x)
 state["ext"].run(x, ids, wts, state["w13p"], state["w2p"], state["gs13"],
 state["gs2"], state["lut"], state["nw"], state["inter"], state["ybuf"], state["ss"],
 out, 0, state["grid"], *_ks(x.shape[0]), pdl, rowss, state["rflag"], early)
 return out


def _moe_claim(x, ids, wts, state, rowss, pdl, combine):
 out = torch.empty_like(x)
 state["ext"].run_claim(x, ids, wts, state["w13p"], state["w2p"], state["gs13"],
 state["gs2"], state["lut"], state["nw"], state["inter"], state["ybuf"],
 state["ctr"], out, 0,
 state["grid"], pdl, rowss, combine)
 return out


def _moe_grouped_cuda(x, ids, wts, state, pdl=MOE_PDL, rowss=None):
 m, hdim = x.shape
 E = state["E"]
 n13 = state["n13"]
 p = m * TOP_K
 maxt = min(p, -(-p // 64) + E)
 dev = x.device
 cnt = torch.empty(E, dtype=torch.int32, device=dev)
 lists = torch.empty(E * p, dtype=torch.int32, device=dev)
 xg = torch.empty(p, hdim, dtype=torch.bfloat16, device=dev)
 _prep[(m,)](ids, cnt, lists, x, xg, state["sync"], p, E=E, PB=triton.next_power_of_2(p), K=hdim, num_warps=8, launch_pdl=pdl)
 inter = torch.empty(p, n13 // 2, dtype=torch.bfloat16, device=dev)
 y = torch.empty(p, hdim, dtype=torch.float32, device=dev)
 ext = state["ext"]
 out = torch.empty(m, hdim, dtype=torch.bfloat16, device=dev)
 if rowss is None:
  ext.grouped(state["gw13"], state["gw2"], state["gs13"], state["gs2"], state["lut"], cnt, lists, xg, inter, y, state["sync"], p, maxt)
  _combine[(m,)](y, ids, wts, state["nw"], out, y, y, POST_NORM_EPS, E=E, H=hdim, num_warps=8,
  launch_pdl=True)
  return out
 ext.grouped_norm(state["gw13"], state["gw2"], state["gs13"], state["gs2"], state["lut"], cnt, lists, xg, inter,
 y, state["sync"], p, maxt, rowss, GROUPED_COMPACT, y[:0], y[:0])
 _combine_wide[(m,)](y, ids, wts, state["nw"], out, rowss, rowss, POST_NORM_EPS, E=E, H=hdim, num_warps=COMBINE_WARPS,
 launch_pdl=True)
 return out


@triton.jit
def _lists(topk_ptr, ls_ptr, ids_ptr, cnt_ptr, lists_ptr, row_ptr, ready_ptr, sync_ptr, P, E: tl.constexpr,
PB: tl.constexpr):
 m = tl.program_id(0)
 j = tl.arange(0, PB)
 ls = tl.load(ls_ptr)
 g = (tl.load(topk_ptr + j, mask=j < P, other=0) - ls + 256) % 256
 ids = tl.where((j < P) & (g < E), g, -1)
 local = ids >= 0
 if m < E:
  tl.store(cnt_ptr + m, tl.sum((ids == m).to(tl.int32), axis=0))
 if m == 0:
  tl.store(sync_ptr + 1 + tl.arange(0, 128), tl.zeros([128], dtype=tl.int32), mask=tl.arange(0, 128) < 127)
 for s in tl.static_range(8):
  i = m * 8 + s
  e = (tl.load(topk_ptr + i) - ls + 256) % 256
  if e < E:
   pos = tl.sum(((ids == e) & (j < i)).to(tl.int32), axis=0)
   base = tl.sum((local & (ids < e)).to(tl.int32), axis=0)
   tl.store(lists_ptr + e * P + pos, i)
   tl.store(row_ptr + i, base + pos)
   tl.store(ids_ptr + i, e)
  else:
   tl.store(row_ptr + i, -1)
   tl.store(ids_ptr + i, -1)
 tl.debug_barrier()
 tl.atomic_add(ready_ptr, 1, sem="release")


def _t128_routes(topk_ids, local_start, ready, state):
 m = topk_ids.shape[0]
 p, E, dev = m * TOP_K, state["E"], topk_ids.device
 ids = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
 cnt = torch.empty(E, dtype=torch.int32, device=dev)
 lists = torch.empty(E * p, dtype=torch.int32, device=dev)
 rows = torch.empty(p, dtype=torch.int32, device=dev)
 _lists[(m,)](topk_ids, local_start, ids, cnt, lists, rows, ready, state["sync"], p, E=E,
 PB=triton.next_power_of_2(p), num_warps=8)
 return ids, cnt, lists, rows


def _moe_t128(xg, ids, wts, routes, ss, ready, state):
 m, hdim = ids.shape[0], xg.shape[1]
 E, n13 = state["E"], state["n13"]
 p = m * TOP_K
 maxt = min(p, -(-p // 64) + E)
 dev = xg.device
 cnt, lists = routes
 inter = torch.empty(p, n13 // 2, dtype=torch.bfloat16, device=dev)
 y = torch.empty(p, hdim, dtype=torch.float32, device=dev)
 state["ext"].grouped_pg(state["gw13"], state["gw2"], state["gs13"], state["gs2"], state["lut"], cnt, lists, xg,
 inter, y, state["sync"], p, maxt, ss, True, False, state["pgdone"], state["empty_f32"],
 state["empty_f32"], state["empty_f32"], state["empty_f32"], 0.0)
 out = torch.empty(m, hdim, dtype=torch.bfloat16, device=dev)
 _combine[(m,)](y, ids, wts, state["nw"], out, ss, ready, POST_NORM_EPS, E=E, H=hdim, ZERO=True, TRIG=True,
 num_warps=8,
 launch_pdl=True)
 return out


def _moe_t256_fix(pooled, local_start, state, pdl, part=None):
 m, dev = pooled.shape[0], pooled.device
 E, n13, p = state["E"], state["n13"], m * TOP_K
 maxt = min(p, -(-p // 64) + E)
 cnt = state["fx"][:E]
 topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
 wts = torch.empty((m, TOP_K), dtype=torch.float32, device=dev)
 ids = torch.empty((m, TOP_K), dtype=torch.int32, device=dev)
 lists = torch.empty(E * p, dtype=torch.int32, device=dev)
 xg = torch.empty((E * m, D_EXPERT), dtype=torch.bfloat16, device=dev)
 if part is None:
  state["ext"].route_prep(pooled, state["router_bias"], state["pre_expert_w"], local_start, topk_ids, wts, ids, cnt,
  lists, xg, state["sync"], pdl, ROUTE_PREP_EARLY)
 else:
  state["ext"].route_prep_split(pooled, part, state["router_bias"], state["pre_expert_w"], local_start, topk_ids,
  wts, ids, cnt, lists, xg, state["sync"], pdl, ROUTE_PREP_EARLY)
 inter = torch.empty((E * m, n13 // 2), dtype=torch.bfloat16, device=dev)
 y = torch.empty((p, D_EXPERT), dtype=torch.float32, device=dev)
 out = torch.empty((m, D_EXPERT), dtype=torch.bfloat16, device=dev)
 state["ext"].grouped_pg(state["gw13"], state["gw2"], state["gs13"], state["gs2"], state["lut"], cnt, lists, xg,
 inter, y, state["sync"], p, maxt, state["fx"], False, True, state["pgdone"], ids, wts,
 state["nw"], out, POST_NORM_EPS)
 return wts, topk_ids, out


def _moe_run(x, ids, wts, state, rowss, pdl=MOE_PDL, combine=True, early=False):
 if x.shape[0] <= CLAIM_MAX_M:
  return _moe_claim(x, ids, wts, state, rowss, pdl, combine)
 if x.shape[0] <= SKINNY_MAX_M:
  return _moe_skinny(x, ids, wts, state, rowss, pdl, early)
 return _moe_grouped_cuda(x, ids, wts, state, pdl)


def _qk_norm_store(qkv, data, cfg, state):
 tokens = cfg["tokens"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 q8 = torch.empty((tokens, hq, d), dtype=FP8, device=qkv.device)
 n_rows = tokens * (hq + 2 * hkv)
 block_m = 4 if n_rows < 1024 else 8
 has_rope = bool(cfg["rope_theta"])
 _qk_norm_store_kernel[(triton.cdiv(n_rows, block_m),)](
 qkv, q8, data["positions"], state["cos_sin"],
 data["k_cache"].view(-1, hkv * d), data["v_cache"].view(-1, hkv * d), data["cache_loc"],
 data["k_scale"], data["v_scale"], RMS_EPS, qkv.stride(0), n_rows,
 NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BLOCK_M=block_m, HAS_ROPE=has_rope,
 SCALED=cfg["kv_scale"] != 1.0, num_warps=4, launch_pdl=True)
 return q8



FZ_ROUTER_CTAS = 128
FZ_CFG = {1: (2, 3), 8: (2, 3), 16: (1, 2), 32: (2, 2)}
FZ_KSPLIT = (16, 2, 8, 4)

FZ_CUDA = r"""
struct FzParams {
const bf16* x; const uint4* w; const int2* esc; const int* eoff; bf16* out; const bf16* colw; float* rowss;
uint32_t base4;
const float* rx; const float* rw; const bf16* rhi; const bf16* rlo; const float* bias; const int* local_start;
float* logits; int* counter; int* topk_ids; float* topk_w; int* local_ids;
int* rows; int* cnt; int* lists; int* sync; int* ready;
int m; bool pdl; bool trig;
int tokens; float* mom; const float* s; const bf16* a; const float* al; const float* be; float* s1;
float post_eps; float pre_eps; const uint32_t* srtr; int slmax; const uint4* r26; uint32_t r26eb4;
};
struct FzParamsR : FzParams { int* rflag; };
template <int T, int PH, bool SPLIT = false>
__device__ __forceinline__ void router_fp32_rows(const FzParams& p, int row0, float* red, const float2* qr = nullptr) {
constexpr int ROWS = 2, NT = 256, K = 8192, PER = K / 4 / NT, WARPS = NT / 32, PP = PER / PH, V = SPLIT ? 2 * T : T;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const float* rx = p.rx;
if (tid < NT) {
float acc[V][ROWS];
#pragma unroll
for (int t = 0; t < V; t++)
#pragma unroll
for (int r = 0; r < ROWS; r++) acc[t][r] = 0.f;
#pragma unroll
for (int ph = 0; ph < PH; ph++) {
float4 wv[ROWS][PP];
#pragma unroll
for (int r = 0; r < ROWS; r++)
#pragma unroll
for (int i = 0; i < PP; i++) {
const float* a = p.rw + (size_t)(row0 + r) * K + ((ph * PP + i) * NT + tid) * 4;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(wv[r][i].x), "=f"(wv[r][i].y), "=f"(wv[r][i].z), "=f"(wv[r][i].w) : "l"(a));
}
if (ph == 0) {
PDL_WAIT();
asm volatile("" : "+l"(rx));
}
#pragma unroll
for (int t = 0; t < V; t++)
#pragma unroll
for (int i = 0; i < PP; i++) {
const float4 xv = __ldg(reinterpret_cast<const float4*>(rx + (size_t)t * K + ((ph * PP + i) * NT + tid) * 4));
#pragma unroll
for (int r = 0; r < ROWS; r++) {
acc[t][r] = fmaf(xv.x, wv[r][i].x, acc[t][r]);
acc[t][r] = fmaf(xv.y, wv[r][i].y, acc[t][r]);
acc[t][r] = fmaf(xv.z, wv[r][i].z, acc[t][r]);
acc[t][r] = fmaf(xv.w, wv[r][i].w, acc[t][r]);
}
}
}
#pragma unroll
for (int t = 0; t < V; t++)
#pragma unroll
for (int r = 0; r < ROWS; r++) {
float v = acc[t][r];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
if (lane == 0) red[warp * V * ROWS + t * ROWS + r] = v;
}
}
__syncthreads();
if (tid < T * ROWS) {
const int t = tid / ROWS, r = tid % ROWS;
float v = 0.f;
if constexpr (SPLIT) {
float v1 = 0.f;
#pragma unroll
for (int j = 0; j < WARPS; j++) {
v += red[j * V * ROWS + 2 * t * ROWS + r];
v1 += red[j * V * ROWS + (2 * t + 1) * ROWS + r];
}
v = qr[t].y * fmaf(qr[t].x, v1, v);
} else {
#pragma unroll
for (int j = 0; j < WARPS; j++) v += red[j * T * ROWS + tid];
}
p.logits[t * 256 + row0 + r] = v;
}
__threadfence();
}
__device__ __forceinline__ float4 fz_qtake(const FzParams& p, int i, bool z) {
longlong2* a = reinterpret_cast<longlong2*>(reinterpret_cast<long long*>(p.logits) + i);
const longlong2 u = __ldcg(a), w = __ldcg(a + 1);
if (z) {
__stcg(a, make_longlong2(0, 0));
__stcg(a + 1, make_longlong2(0, 0));
}
constexpr float s = 1.0f / 1099511627776.0f;
return make_float4(__ll2float_rn(u.x) * s, __ll2float_rn(u.y) * s, __ll2float_rn(w.x) * s, __ll2float_rn(w.y) * s);
}
template <int T, int RG, int R, int PH, int NBUF>
__device__ __forceinline__ void router_fp32_ksplit(const FzParams& p, int bid, float* sm) {
constexpr int NR = 256 / RG, KCH = 8192 / (FZ_ROUTER_CTAS / RG), RQ = NR / R, KQ = 32 / RQ;
constexpr int K4 = KCH / 8 / 4 / KQ, PP = K4 / PH;
static_assert(RQ * R == NR && KQ * RQ == 32 && PP * PH == K4 && PP > 0, "router split");
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kq = lane % KQ, rq = lane / KQ;
const int g = bid % RG, kc = bid / RG;
const int kw = warp * (KCH / 8) + kq * 4;
const float* wp = p.rw + (size_t)(g * NR + rq * R) * 8192 + kc * KCH + kw;
const float* rx = p.rx;
float4 wv[NBUF][R][PP];
#define FZ_RW_LOAD(ph)                                                                                          \
_Pragma("unroll") for (int r = 0; r < R; r++)                                                                 \
_Pragma("unroll") for (int i = 0; i < PP; i++) {                                                              \
const float* a = wp + (size_t)r * 8192 + ((ph) * PP + i) * KQ * 4;                                          \
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];"                                     \
: "=f"(wv[(ph) % NBUF][r][i].x), "=f"(wv[(ph) % NBUF][r][i].y), "=f"(wv[(ph) % NBUF][r][i].z),  \
"=f"(wv[(ph) % NBUF][r][i].w) : "l"(a));                                                     \
}
if (tid < 256) {
#pragma unroll
for (int b = 0; b < NBUF && b < PH; b++) { FZ_RW_LOAD(b) }
}
PDL_WAIT();
asm volatile("" : "+l"(rx));
for (int i = tid; i < T * KCH / 4; i += blockDim.x) {
const int t = i / (KCH / 4), c = i % (KCH / 4);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
:: "r"((uint32_t)__cvta_generic_to_shared(sm + t * KCH + c * 4)),
"l"(rx + (size_t)t * 8192 + kc * KCH + c * 4) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
asm volatile("cp.async.wait_all;" ::: "memory");
__syncthreads();
float acc[T][R];
#pragma unroll
for (int t = 0; t < T; t++)
#pragma unroll
for (int r = 0; r < R; r++) acc[t][r] = 0.f;
if (tid < 256) {
#pragma unroll
for (int ph = 0; ph < PH; ph++) {
#pragma unroll
for (int i = 0; i < PP; i++)
#pragma unroll
for (int t = 0; t < T; t++) {
const float4 xv = *reinterpret_cast<const float4*>(sm + t * KCH + kw + (ph * PP + i) * KQ * 4);
#pragma unroll
for (int r = 0; r < R; r++) {
acc[t][r] = fmaf(xv.x, wv[ph % NBUF][r][i].x, acc[t][r]);
acc[t][r] = fmaf(xv.y, wv[ph % NBUF][r][i].y, acc[t][r]);
acc[t][r] = fmaf(xv.z, wv[ph % NBUF][r][i].z, acc[t][r]);
acc[t][r] = fmaf(xv.w, wv[ph % NBUF][r][i].w, acc[t][r]);
}
}
if (ph + NBUF < PH) { FZ_RW_LOAD(ph + NBUF) }
}
#pragma unroll
for (int t = 0; t < T; t++)
#pragma unroll
for (int r = 0; r < R; r++)
#pragma unroll
for (int o = KQ / 2; o > 0; o >>= 1) acc[t][r] += __shfl_xor_sync(0xffffffffu, acc[t][r], o);
}
#undef FZ_RW_LOAD
__syncwarp();
if (tid < 256 && kq == 0)
#pragma unroll
for (int t = 0; t < T; t++)
#pragma unroll
for (int r = 0; r < R; r++) sm[(warp * NR + rq * R + r) * T + t] = acc[t][r];
__syncthreads();
if (tid < NR * T) {
const int row = tid % NR, t = tid / NR;
float v = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) v += sm[(j * NR + row) * T + t];
atomicAdd(reinterpret_cast<unsigned long long*>(p.logits) + t * 256 + g * NR + row,
(unsigned long long)__float2ll_rn(v * 1099511627776.0f));
}
__threadfence();
}
constexpr uint32_t RT26_SIGN = 0x80u * 0x01010101u;
__device__ __forceinline__ void rt26_hi(uint32_t c, uint32_t eb4, uint32_t hl, uint32_t& h01, uint32_t& h23) {
const uint32_t h4 = (c & 0x8f8f8f8fu) + eb4;
h01 = __byte_perm(hl, h4, 0x5140);
h23 = __byte_perm(hl, h4, 0x7362);
}
__device__ __forceinline__ void rt26_lo(uint32_t c, uint32_t sw, int grp, uint32_t eb4, uint32_t ll, uint32_t& l01,
uint32_t& l23) {
const uint32_t h4 = (c & 0x8f8f8f8fu) + eb4;
const uint32_t t = __funnelshift_r(sw, sw, grp);
const uint32_t s = ((c >> 4) & 0x07070707u) + (t & 0x08080808u) + 0x04040404u;
uint32_t zm;
asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(zm) : "r"(s << 3));
const uint32_t l4 = ((h4 - s) & ~zm) ^ (t & RT26_SIGN);
l01 = __byte_perm(l4, ll, 0x1504);
l23 = __byte_perm(l4, ll, 0x3726);
}
template <int NT8, int PH>
__device__ __forceinline__ void router_split_rows26(const FzParams& p, int bid, float* red) {
constexpr int WARPS = 8, S = 8, KCH = 8192 / S, WK = KCH / WARPS, CH = WK / 32 / PH, MPP = NT8 * 8 + 1, NQ = WK / 32;
static_assert(NQ == 4, "one side word a chunk, four chunks a lane");
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, r = lane >> 2;
const int g = bid % 16, kc = bid / 16;
const bf16* xp = p.x;
if (warp < WARPS) {
const uint4* rec = p.r26 + ((size_t)(g * S + kc) * WARPS + warp) * (NQ * 3 + 1) * 32 + lane;
const size_t xoff = (size_t)kc * KCH + warp * WK + 8 * t;
const uint32_t eb4 = p.r26eb4;
float acc[NT8][4];
#pragma unroll
for (int nt = 0; nt < NT8; nt++)
#pragma unroll
for (int j = 0; j < 4; j++) acc[nt][j] = 0.f;
uint4 sw;
#pragma unroll
for (int ph = 0; ph < PH; ph++) {
uint4 w[CH][3];
#pragma unroll
for (int c = 0; c < CH; c++)
#pragma unroll
for (int j = 0; j < 3; j++) w[c][j] = ldg_stream(rec + ((ph * CH + c) * 3 + j) * 32);
if (ph == 0) {
sw = ldg_stream(rec + NQ * 3 * 32);
PDL_WAIT();
asm volatile("" : "+l"(xp));
}
#pragma unroll
for (int c = 0; c < CH; c++) {
const int q = ph * CH + c;
const uint32_t s = q == 0 ? sw.x : q == 1 ? sw.y : q == 2 ? sw.z : sw.w;
const uint4 hl = w[c][0], ll = w[c][1], cb = w[c][2];
uint32_t hw[8], lw[8];
rt26_hi(cb.x, eb4, hl.x, hw[0], hw[1]);
rt26_hi(cb.y, eb4, hl.y, hw[2], hw[3]);
rt26_hi(cb.z, eb4, hl.z, hw[4], hw[5]);
rt26_hi(cb.w, eb4, hl.w, hw[6], hw[7]);
rt26_lo(cb.x, s, 0, eb4, ll.x, lw[0], lw[1]);
rt26_lo(cb.y, s, 1, eb4, ll.y, lw[2], lw[3]);
rt26_lo(cb.z, s, 2, eb4, ll.z, lw[4], lw[5]);
rt26_lo(cb.w, s, 3, eb4, ll.w, lw[6], lw[7]);
#pragma unroll
for (int nt = 0; nt < NT8; nt++) {
const uint4 xv = ldg_x(xp + (size_t)min(nt * 8 + r, p.m - 1) * 8192 + xoff + q * 32);
mma_bf16(acc[nt], make_uint4(hw[0], hw[4], hw[1], hw[5]), xv.x, xv.y);
mma_bf16(acc[nt], make_uint4(hw[2], hw[6], hw[3], hw[7]), xv.z, xv.w);
mma_bf16(acc[nt], make_uint4(lw[0], lw[4], lw[1], lw[5]), xv.x, xv.y);
mma_bf16(acc[nt], make_uint4(lw[2], lw[6], lw[3], lw[7]), xv.z, xv.w);
}
}
}
#pragma unroll
for (int nt = 0; nt < NT8; nt++) {
float* base = red + ((size_t)warp * 16 + r) * MPP + nt * 8 + 2 * t;
base[0] = acc[nt][0];
base[1] = acc[nt][1];
base[8 * MPP] = acc[nt][2];
base[8 * MPP + 1] = acc[nt][3];
}
}
__syncthreads();
if (tid < WARPS * 32)
for (int o = tid; o < 16 * p.m; o += WARPS * 32) {
const int mm = o / 16, lr = o % 16;
float v = 0.f;
#pragma unroll
for (int j = 0; j < WARPS; j++) v += red[((size_t)j * 16 + lr) * MPP + mm];
atomicAdd(p.logits + mm * 256 + g * 16 + lr, v);
}
__threadfence();
}
template <int NT8, int PH>
__device__ __forceinline__ void router_split_rows(const FzParams& p, int bid, float* red) {
constexpr int WARPS = 8, S = 8, KCH = 8192 / S, WK = KCH / WARPS, CH = WK / 32 / PH, MPP = NT8 * 8 + 1;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = lane & 3, r = lane >> 2;
const int g = bid % 16, kc = bid / 16;
const bf16* xp = p.x;
if (warp < WARPS) {
const size_t off = (size_t)(g * 16 + r) * 8192 + kc * KCH + warp * WK + 8 * t;
const size_t xoff = (size_t)kc * KCH + warp * WK + 8 * t;
float acc[NT8][4];
#pragma unroll
for (int nt = 0; nt < NT8; nt++)
#pragma unroll
for (int j = 0; j < 4; j++) acc[nt][j] = 0.f;
#pragma unroll
for (int ph = 0; ph < PH; ph++) {
uint4 w[CH][4];
#pragma unroll
for (int c = 0; c < CH; c++) {
const int k = (ph * CH + c) * 32;
w[c][0] = ldg_stream(reinterpret_cast<const uint4*>(p.rhi + off + k));
w[c][1] = ldg_stream(reinterpret_cast<const uint4*>(p.rhi + off + 8 * 8192 + k));
w[c][2] = ldg_stream(reinterpret_cast<const uint4*>(p.rlo + off + k));
w[c][3] = ldg_stream(reinterpret_cast<const uint4*>(p.rlo + off + 8 * 8192 + k));
}
if (ph == 0) {
PDL_WAIT();
asm volatile("" : "+l"(xp));
}
#pragma unroll
for (int c = 0; c < CH; c++)
#pragma unroll
for (int nt = 0; nt < NT8; nt++) {
const uint4 xv = ldg_x(xp + (size_t)min(nt * 8 + r, p.m - 1) * 8192 + xoff + (ph * CH + c) * 32);
#pragma unroll
for (int h = 0; h < 2; h++) {
const uint4 A = w[c][2 * h], B = w[c][2 * h + 1];
mma_bf16(acc[nt], make_uint4(A.x, B.x, A.y, B.y), xv.x, xv.y);
mma_bf16(acc[nt], make_uint4(A.z, B.z, A.w, B.w), xv.z, xv.w);
}
}
}
#pragma unroll
for (int nt = 0; nt < NT8; nt++) {
float* base = red + ((size_t)warp * 16 + r) * MPP + nt * 8 + 2 * t;
base[0] = acc[nt][0];
base[1] = acc[nt][1];
base[8 * MPP] = acc[nt][2];
base[8 * MPP + 1] = acc[nt][3];
}
}
__syncthreads();
if (tid < WARPS * 32)
for (int o = tid; o < 16 * p.m; o += WARPS * 32) {
const int mm = o / 16, lr = o % 16;
float v = 0.f;
#pragma unroll
for (int j = 0; j < WARPS; j++) v += red[((size_t)j * 16 + lr) * MPP + mm];
atomicAdd(p.logits + mm * 256 + g * 16 + lr, v);
}
__threadfence();
}
__device__ __forceinline__ float ex2_approx(float x) {
float r;
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ float div_full(float a, float b) {
float r;
asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
return r;
}
__device__ __forceinline__ float triton_sigmoid(float x) {
return div_full(1.0f, ex2_approx((0.0f - x) * 1.4426950408889634f) + 1.0f);
}
__device__ __forceinline__ void route_token_shfl(const FzParams& p, int tok) {
const int lane = threadIdx.x & 31;
float sc[8], key[8];
#pragma unroll
for (int v = 0; v < 2; v++) {
const int base = v * 128 + lane * 4;
const float4 g = __ldcg(reinterpret_cast<const float4*>(p.logits + tok * 256 + base));
const float4 b = __ldg(reinterpret_cast<const float4*>(p.bias + base));
__stcg(reinterpret_cast<float4*>(p.logits + tok * 256 + base), make_float4(0.f, 0.f, 0.f, 0.f));
const float gv[4] = {g.x, g.y, g.z, g.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
sc[v * 4 + j] = triton_sigmoid(gv[j] * 0.1767766952966369f);
key[v * 4 + j] = bv[j] + sc[v * 4 + j];
}
}
float score_sum = 0.f, out_score = 0.f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < 8; k++) {
float bk = key[0], bs = sc[0];
int bj = 0;
#pragma unroll
for (int j = 1; j < 8; j++)
if (key[j] > bk) { bk = key[j]; bs = sc[j]; bj = j; }
const int mine = (bj >> 2) * 128 + lane * 4 + (bj & 3);
int be = mine;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
const float os = __shfl_xor_sync(0xffffffffu, bs, o);
const int oe = __shfl_xor_sync(0xffffffffu, be, o);
if (ok > bk || (ok == bk && oe < be)) { bk = ok; bs = os; be = oe; }
}
if (be == mine) {
#pragma unroll
for (int j = 0; j < 8; j++)
if (j == bj) key[j] = -__builtin_huge_valf();
}
score_sum += bs;
if (lane == k) { out_id = be; out_score = bs; }
}
score_sum += 1e-15f;
const float inv = div_full(1.0f, score_sum);
if (lane < 8) {
const int local = (out_id - *p.local_start + 256) % 256;
p.topk_ids[tok * 8 + lane] = out_id;
p.topk_w[tok * 8 + lane] = out_score * inv;
p.local_ids[tok * 8 + lane] = local < 32 ? local : -1;
}
}
__device__ __forceinline__ void arrive_shfl(const FzParams& p, int* last, float* red) {
__syncthreads();
if (threadIdx.x == 0) *last = atomicAdd(p.counter, 1) == FZ_ROUTER_CTAS - 1;
__syncthreads();
if (!*last) return;
__threadfence();
for (int t = threadIdx.x >> 5; t < p.tokens; t += blockDim.x >> 5) route_token_shfl(p, t);
if (threadIdx.x == 0) *p.counter = 0;
}
__device__ __forceinline__ unsigned okey(float f) {
const unsigned u = __float_as_uint(f);
return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}
template <int RL, bool Q = false>
__device__ __forceinline__ void route_token(const FzParams& p, int tok, bool valid, const float4* bias, int ls) {
constexpr int L = RL == 0 ? 32 : RL, NV = 256 / (4 * L), E = 4 * NV;
const int lane = threadIdx.x & (L - 1);
float sc[E], key[E];
#pragma unroll
for (int v = 0; v < NV; v++) {
const int base = v * 4 * L + lane * 4;
float4 g;
if constexpr (Q) {
g = fz_qtake(p, tok * 256 + base, valid);
} else {
g = __ldcg(reinterpret_cast<const float4*>(p.logits + tok * 256 + base));
if (valid) __stcg(reinterpret_cast<float4*>(p.logits + tok * 256 + base), make_float4(0.f, 0.f, 0.f, 0.f));
}
const float4 b = bias[v];
const float gv[4] = {g.x, g.y, g.z, g.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
sc[v * 4 + j] = triton_sigmoid(gv[j] * 0.1767766952966369f);
key[v * 4 + j] = bv[j] + sc[v * 4 + j];
}
}
float score_sum = 0.f, out_score = 0.f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < 8; k++) {
float bk = key[0], bs = sc[0];
int bj = 0;
#pragma unroll
for (int j = 1; j < E; j++)
if (key[j] > bk) { bk = key[j]; bs = sc[j]; bj = j; }
const int mine = (bj >> 2) * 4 * L + lane * 4 + (bj & 3);
int be = mine;
if constexpr (RL == 0) {
const unsigned kb = okey(bk), mx = __reduce_max_sync(0xffffffffu, kb);
be = __reduce_min_sync(0xffffffffu, kb == mx ? (unsigned)mine : 0xffffffffu);
bs = __shfl_sync(0xffffffffu, bs, (be & 127) >> 2);
} else {
#pragma unroll
for (int o = L / 2; o > 0; o >>= 1) {
const float ok = __shfl_xor_sync(0xffffffffu, bk, o);
const float os = __shfl_xor_sync(0xffffffffu, bs, o);
const int oe = __shfl_xor_sync(0xffffffffu, be, o);
if (ok > bk || (ok == bk && oe < be)) { bk = ok; bs = os; be = oe; }
}
}
if (be == mine) {
#pragma unroll
for (int j = 0; j < E; j++)
if (j == bj) key[j] = -__builtin_huge_valf();
}
score_sum += bs;
if (lane == k) { out_id = be; out_score = bs; }
}
score_sum += 1e-15f;
const float inv = div_full(1.0f, score_sum);
if (lane < 8 && valid) {
const int local = (out_id - ls + 256) % 256;
p.topk_ids[tok * 8 + lane] = out_id;
p.topk_w[tok * 8 + lane] = out_score * inv;
p.local_ids[tok * 8 + lane] = local < 32 ? local : -1;
}
}
template <int RL, int KR, bool Q = false>
__device__ __forceinline__ void route_slice(const FzParams& p, int slot, const float4* bias, int ls) {
constexpr int TPW = RL == 0 ? 1 : 32 / RL;
const int sub = RL == 0 ? 0 : (threadIdx.x & 31) / RL;
const int nw = blockDim.x >> 5;
for (int t0 = ((threadIdx.x >> 5) + slot * nw) * TPW; t0 < p.m; t0 += KR * nw * TPW)
route_token<RL, Q>(p, min(t0 + sub, p.m - 1), t0 + sub < p.m, bias, ls);
}
__device__ __forceinline__ void route_lists(const FzParams& p) {
__shared__ int wc[8][32], ebase[32];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, P = p.m * 8;
if (tid < 256) wc[warp][lane] = 0;
if (tid < 127) p.sync[1 + tid] = 0;
__syncthreads();
int e = -1, rank = 0;
if (tid < 256) {
e = tid < P ? __ldcg(p.local_ids + tid) : -1;
const unsigned mm = __match_any_sync(0xffffffffu, e);
rank = __popc(mm & ((1u << lane) - 1));
if (e >= 0 && rank == 0) wc[warp][e] = __popc(mm);
}
__syncthreads();
if (tid < 32) {
int tot = 0;
#pragma unroll
for (int w = 0; w < 8; w++) {
const int c = wc[w][tid];
wc[w][tid] = tot;
tot += c;
}
p.cnt[tid] = tot;
int incl = tot;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int a = __shfl_up_sync(0xffffffffu, incl, d);
if (lane >= d) incl += a;
}
ebase[tid] = incl - tot;
}
__syncthreads();
if (tid < P) {
if (e >= 0) {
const int pos = wc[warp][e] + rank;
p.lists[e * P + pos] = tid;
p.rows[tid] = ebase[e] + pos;
} else {
p.rows[tid] = -1;
}
}
__threadfence();
__syncthreads();
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.ready) : "memory");
}
template <int LT, int RL, int KR, bool SC>
__device__ __forceinline__ bool arrive(const FzParams& p, int* last, float* red) {
constexpr int L = RL == 0 ? 32 : RL, NV = 256 / (4 * L);
float4 bias[NV];
#pragma unroll
for (int v = 0; v < NV; v++)
bias[v] = __ldg(reinterpret_cast<const float4*>(p.bias + v * 4 * L + (threadIdx.x & (L - 1)) * 4));
const int ls = __ldg(p.local_start);
__syncthreads();
if (threadIdx.x == 0) {
const int n = atomicAdd(p.counter, 1);
*last = FZ_ROUTER_CTAS - 1 - n;
if (KR > 1 && *last < KR) {
int c;
do asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(c) : "l"(p.counter) : "memory");
while (c < FZ_ROUTER_CTAS);
}
}
__syncthreads();
const int slot = *last;
if (slot >= KR) return false;
__threadfence();
if constexpr (LT == 8 && RL == 0 && KR == 1 && !SC) {
if (threadIdx.x == 0) p.counter[0] = 0;
route_slice<RL, KR, true>(p, slot, bias, ls);
return true;
}
route_slice<RL, KR>(p, slot, bias, ls);
if constexpr (SC) __threadfence();
__syncthreads();
if (threadIdx.x == 0) {
const bool fin = KR == 1 || atomicAdd(p.counter + 1, 1) == KR - 1;
if (fin) {
p.counter[0] = 0;
p.counter[1] = 0;
}
*last = fin;
}
if constexpr (SC) {
__syncthreads();
if (*last) {
__threadfence();
route_lists(p);
}
}
return true;
}
template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int RL,
int KR, bool SC, bool SPLIT>
__device__ __forceinline__ void fz_body(const FzParams& p, int* const rf) {
static_assert(Rec::EXC && NW == 8, "router CTAs use the 8 streaming warps");
constexpr bool KSPLIT = T > 0 && RL == 0;
static_assert(!SPLIT || (T > 0 && !KSPLIT && RL < 0 && !SC), "the split runs on the row router and the shuffle tail");
constexpr int KCH = 8192 / (FZ_ROUTER_CTAS / FZ_RG), NR8 = 8 * 256 / FZ_RG;
constexpr int RED = KSPLIT ? T * (KCH > NR8 ? KCH : NR8) : T > 0 ? 8 * T * (SPLIT ? 4 : 2) : 8 * 16 * (NB * 8 + 1);
__shared__ __align__(16) float red[RED];
__shared__ int last, ticket;
__shared__ float2 qr[SPLIT ? 8 : 1];
const Epi e{p.s, p.al, p.be, nullptr, nullptr, nullptr, nullptr, p.mom, p.a, p.s1, p.post_eps, p.pre_eps};
int cta = blockIdx.x;
if constexpr (SC) {
if (threadIdx.x == 0) ticket = (int)atomicInc(reinterpret_cast<unsigned*>(p.counter + 2), gridDim.x - 1);
__syncthreads();
cta = ticket;
}
if (cta < FZ_ROUTER_CTAS) {
if (threadIdx.x >= 256) {
PDL_WAIT();
if constexpr (SPLIT) split_scales(e, T, qr);
}
if constexpr (KSPLIT) router_fp32_ksplit<T, FZ_RG, FZ_RR, FZ_RPH, FZ_RNB>(p, cta, red);
else if constexpr (T > 0) router_fp32_rows<T, PH, SPLIT>(p, cta * 2, red, qr);
else if (p.r26) router_split_rows26<NB, PH>(p, cta, red);
else router_split_rows<NB, PH>(p, cta, red);
if constexpr (RL < 0) {
arrive_shfl(p, &last, red);
if constexpr (T == 0 && NB == 2) if (rf && last) {
__threadfence();
__syncthreads();
if (threadIdx.x == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(rf), "r"(1) : "memory");
}
} else arrive<T, RL, KR, SC>(p, &last, red);
return;
}
const int bid = cta - FZ_ROUTER_CTAS;
zbody<Rec, NW, STAGES, NB, RB, XRING, SCHED, true, SC, SPLIT ? 2 : 0>(p.x, p.w, p.esc, p.eoff, p.out, nullptr,
nullptr, p.m, 4096, 8192, 1, p.base4, p.pdl, p.trig, bid, 0, (size_t)bid, (size_t)(gridDim.x - FZ_ROUTER_CTAS),
p.colw, p.rowss, 4096, p.rows, p.ready, &e);
}
template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int RL,
int KR, bool SC, bool SPLIT>
__global__ void __launch_bounds__((NW + 1) * 32, OCC) fz_kernel(const FzParams __grid_constant__ p) { fz_body<T, PH, Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, RL, KR, SC, SPLIT>(p, nullptr); }
template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int RL,
int KR, bool SC, bool SPLIT>
__global__ void __launch_bounds__((NW + 1) * 32, OCC) fz_kernel_r(const FzParamsR __grid_constant__ p) { fz_body<T, PH, Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, RL, KR, SC, SPLIT>(p, p.rflag); }
template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int RL,
int KR, bool SC, bool SPLIT>
void fz_launch(const FzParams& p, cudaStream_t st, int* rflag) {
if (p.m > NB * 8 || (T > 0 && p.m != (SPLIT ? 2 * T : T)))
throw std::runtime_error("fz: token count outside this variant");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(FZ_ROUTER_CTAS + 4096 / (16 * RB), 1, 1);
cfg.blockDim = dim3((NW + 1) * 32, 1, 1);
cfg.stream = st;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, p.pdl);
cudaError_t err;
if constexpr (T == 0 && NB == 2) {
if (rflag) err = cudaLaunchKernelEx(&cfg, fz_kernel_r<T, PH, Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, RL, KR, SC, SPLIT>, FzParamsR{p, rflag});
else err = cudaLaunchKernelEx(&cfg, fz_kernel<T, PH, Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, RL, KR, SC, SPLIT>, p);
} else err = cudaLaunchKernelEx(&cfg, fz_kernel<T, PH, Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED, RL, KR, SC, SPLIT>, p);
if (err != cudaSuccess) throw std::runtime_error(std::string("fz launch failed: ") + cudaGetErrorString(err));
}
template <int KR>
__device__ __forceinline__ void route_wave(const FzParams& p, int slot, int* sh) {
__shared__ int fin;
float4 bias[2];
#pragma unroll
for (int v = 0; v < 2; v++) bias[v] = __ldg(reinterpret_cast<const float4*>(p.bias + v * 128 + (threadIdx.x & 31) * 4));
const int ls = __ldg(p.local_start);
if (threadIdx.x == 0) {
int c;
do asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(c) : "l"(p.counter + 3) : "memory");
while (c < 128);
}
__syncthreads();
__threadfence();
route_slice<0, KR>(p, slot, bias, ls);
__threadfence();
__syncthreads();
if (threadIdx.x == 0) {
fin = atomicAdd(p.counter + 1, 1) == KR - 1;
if (fin) {
p.counter[1] = 0;
p.counter[3] = 0;
}
}
__syncthreads();
if (fin) {
__threadfence();
route_lists(p);
}
}
struct FzoParams {
const bf16* x; const uint4* w; const int2* esc; const int* eoff; bf16* out; Epi e;
uint32_t base4; int m; int n; int k; bool pdl;
};
__device__ __forceinline__ uint32_t fs_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void fs_wait(uint64_t* bar, int parity) {
asm volatile("{\n.reg .pred P1;\nFS_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra.uni FS_DONE;\nbra.uni FS_WAIT;\nFS_DONE:\n}\n" :: "r"(fs_smem(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void fs_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
:: "r"(fs_smem(dst)), "l"(src), "r"(bytes), "r"(fs_smem(bar)) : "memory");
}
__device__ __forceinline__ uint4 fs_lds(const uint8_t* p) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(fs_smem(p)));
return v;
}
__device__ __forceinline__ uint4 fs_ldm(const uint8_t* p) {
uint4 v;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "r"(fs_smem(p)));
return v;
}
template <int U, int ST, int NE, int KR>
__global__ void __launch_bounds__((11 + NE) * 32, 1) fzs_kernel(const FzParams __grid_constant__ p,
const __grid_constant__ CUtensorMap xmap) {
constexpr int NC = 8, NT = 32, R = 32, KQ = 4, XB = NT * 128, RECB = 3072, RTB = 2048, CP = R + 1, RP = 40;
constexpr int STAGE = (U * (XB + RECB + RTB) + 1023) / 1024 * 1024, NST = 128 / U, NRS = NST / 4;
constexpr int NPRE = ST < NST ? ST : NST;
static_assert(U % KQ == 0 && NST % 4 == 0, "units split over the warps, K quarters over the stages");
extern __shared__ uint8_t fs_raw[];
uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(fs_raw) + 1023) & ~uintptr_t(1023));
__shared__ __align__(8) uint64_t full[ST], empty[ST];
__shared__ __align__(16) float4 rsum[NC * 64];
__shared__ __align__(8) uint64_t rdone;
__shared__ int ticket;
if (threadIdx.x == 0) ticket = (int)atomicInc(reinterpret_cast<unsigned*>(p.counter + 2), gridDim.x - 1);
__syncthreads();
if (ticket < KR) {
PDL_WAIT();
route_wave<KR>(p, ticket, reinterpret_cast<int*>(rsum));
return;
}
const int rt = ticket - KR, s0 = NRS * (rt >> 5);
const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0), lane = threadIdx.x % 32;
const uint8_t* src = reinterpret_cast<const uint8_t*>(p.w) + (size_t)rt * U * RECB;
const int rtb = p.r26 ? 1664 : RTB;
const uint8_t* rsrc = (p.r26 ? reinterpret_cast<const uint8_t*>(p.r26) : reinterpret_cast<const uint8_t*>(p.srtr)) + (size_t)rt * NRS * U * rtb;
int2* tab = reinterpret_cast<int2*>(smem + ST * STAGE);
float* ecorr = reinterpret_cast<float*>(tab + NE * p.slmax);
const uint32_t tabb = NE * p.slmax * 8;
auto recs = [&](int li) {
const int s = li % ST;
uint8_t* st = smem + s * STAGE;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fs_smem(&full[s])),
"r"(U * (RECB + XB) + (li < NRS ? U * rtb : 0) + (li == 0 ? tabb : 0)) : "memory");
fs_bulk(st + U * XB, src + (size_t)((li + s0) % NST) * 128 * U * RECB, U * RECB, &full[s]);
if (li < NRS) fs_bulk(st + U * (XB + RECB), rsrc + (size_t)li * U * rtb, U * rtb, &full[s]);
if (li == 0) fs_bulk(tab, reinterpret_cast<const uint8_t*>(p.esc) + (size_t)rt * tabb, tabb, &full[s]);
};
auto xbox = [&](int li) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %3, %4}], [%2];"
:: "r"(fs_smem(smem + (li % ST) * STAGE)), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(fs_smem(&full[li % ST])),
"r"(0), "r"((li + s0) % NST * U) : "memory");
};
if (warp == NC && lane == 0) {
for (int s = 0; s < ST; s++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fs_smem(&full[s])));
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(fs_smem(&empty[s])), "r"(NC + NE));
}
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(fs_smem(&rdone)), "r"(NC));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
if (p.pdl)
for (int li = 0; li < NPRE; li++) recs(li);
}
PDL_WAIT();
if (p.trig) PDL_TRIGGER();
if (warp == NC && lane == 0)
for (int li = 0; li < NPRE; li++) {
if (!p.pdl) recs(li);
xbox(li);
}
__syncthreads();
float c[2][2][4], rc[2][4];
const int rb = warp % 2, kq = warp / 2;
if (warp == NC) {
if (lane == 0)
for (int li = NPRE; li < NST; li++) {
fs_wait(&empty[li % ST], (li / ST - 1) & 1);
recs(li);
xbox(li);
}
} else if (warp > NC + NE) {
const int t = threadIdx.x - (NC + 1 + NE) * 32, tb = t >> 5, l = t & 31;
fs_wait(&rdone, 0);
float4 v = rsum[tb * 32 + l];
#pragma unroll
for (int w = 1; w < NC; w++) {
const float4 u = rsum[(w * 2 + tb) * 32 + l];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
float* d = p.logits + (tb * 16 + (l >> 2)) * 256 + 8 * (rt & 31) + 2 * (l & 3);
asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(d), "f"(v.x), "f"(v.y) : "memory");
asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};" :: "l"(d + 8 * 256), "f"(v.z), "f"(v.w) : "memory");
asm volatile("bar.sync 2, 64;" ::: "memory");
if (t == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.counter + 3) : "memory");
} else if (warp > NC) {
const int ew = warp - NC - 1;
float* cr = ecorr + ew * NT * CP;
for (int q = 0; q < R; q++) cr[lane * CP + q] = 0.f;
fs_wait(&full[0], 0);
const int2* lp = tab + ew * p.slmax;
int2 e = *lp;
for (int li = 0; li < NST; li++) {
const int s = li % ST, i = (li + s0) % NST;
fs_wait(&full[s], (li / ST) & 1);
const uint8_t* st = smem + s * STAGE;
while (i % NE == ew && (e.x & 0xFFFF) / (64 * U) == i) {
const int kl = (e.x & 0xFFFF) - i * U * 64, u = kl >> 6, kc = kl & 63;
const bf16 v = *reinterpret_cast<const bf16*>(st + u * XB + lane * 128 + (((kc >> 3) ^ (lane & 7)) << 4) + (kc & 7) * 2);
cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
e = *++lp;
}
__syncwarp();
if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fs_smem(&empty[s])) : "memory");
}
} else {
#pragma unroll
for (int tb = 0; tb < 2; tb++) {
rc[tb][0] = rc[tb][1] = rc[tb][2] = rc[tb][3] = 0.f;
#pragma unroll
for (int nb = 0; nb < 2; nb++) c[tb][nb][0] = c[tb][nb][1] = c[tb][nb][2] = c[tb][nb][3] = 0.f;
}
const int row = lane & 15, half = lane >> 4;
auto step = [&]<bool RTR, bool R26>(int li) {
const int s = li % ST;
fs_wait(&full[s], (li / ST) & 1);
const uint8_t* st = smem + s * STAGE;
#pragma unroll
for (int uu = 0; uu < U / KQ; uu++) {
const int u = kq + uu * KQ;
const uint8_t* rp = st + U * XB + u * RECB + rb * 1536 + lane * 16;
const uint4 r0 = fs_lds(rp), r1 = fs_lds(rp + 512), r2 = fs_lds(rp + 1024);
uint4 w0, w1;
if constexpr (RTR && R26) {
const uint8_t* wp = st + U * (XB + RECB) + u * 1664 + lane * 16;
const uint4 cb = fs_lds(wp + 1024);
if (rb == 0) {
const uint4 hl = fs_lds(wp);
rt26_hi(cb.x, p.r26eb4, hl.x, w0.x, w0.y);
rt26_hi(cb.y, p.r26eb4, hl.y, w0.z, w0.w);
rt26_hi(cb.z, p.r26eb4, hl.z, w1.x, w1.y);
rt26_hi(cb.w, p.r26eb4, hl.w, w1.z, w1.w);
} else {
const uint4 ll = fs_lds(wp + 512);
const uint32_t sw = *reinterpret_cast<const uint32_t*>(st + U * (XB + RECB) + u * 1664 + 1536 + lane * 4);
rt26_lo(cb.x, sw, 0, p.r26eb4, ll.x, w0.x, w0.y);
rt26_lo(cb.y, sw, 1, p.r26eb4, ll.y, w0.z, w0.w);
rt26_lo(cb.z, sw, 2, p.r26eb4, ll.z, w1.x, w1.y);
rt26_lo(cb.w, sw, 3, p.r26eb4, ll.w, w1.z, w1.w);
}
} else if constexpr (RTR) {
const uint8_t* wp = st + U * (XB + RECB) + u * RTB + rb * 1024 + lane * 32;
w0 = fs_lds(wp);
w1 = fs_lds(wp + 16);
}
const uint8_t* xt = st + u * XB + row * 128;
uint4 a[4][2];
#pragma unroll
for (int J = 0; J < 4; J++)
#pragma unroll
for (int tb = 0; tb < 2; tb++) a[J][tb] = fs_ldm(xt + (((2 * J + half) ^ (row & 7)) << 4) + tb * 2048);
if (uu == U / KQ - 1) {
__syncwarp();
if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fs_smem(&empty[s])) : "memory");
}
#pragma unroll
for (int J = 0; J < 4; J++) {
const uint4 d = z12_decode8(J == 0 ? r0.x : J == 1 ? r0.y : J == 2 ? r0.z : r0.w,
J == 0 ? r1.x : J == 1 ? r1.y : J == 2 ? r1.z : r1.w,
J == 0 ? r2.x : J == 1 ? r2.y : J == 2 ? r2.z : r2.w, p.base4);
#pragma unroll
for (int tb = 0; tb < 2; tb++) {
mma_bf16(c[tb][0], a[J][tb], d.x, d.y);
mma_bf16(c[tb][1], a[J][tb], d.z, d.w);
}
if constexpr (RTR) {
const uint4& w = J < 2 ? w0 : w1;
#pragma unroll
for (int tb = 0; tb < 2; tb++) mma_bf16(rc[tb], a[J][tb], J % 2 ? w.z : w.x, J % 2 ? w.w : w.y);
}
}
}
};
if (p.r26)
for (int li = 0; li < NRS; li++) step.template operator()<true, true>(li);
else
for (int li = 0; li < NRS; li++) step.template operator()<true, false>(li);
#pragma unroll
for (int tb = 0; tb < 2; tb++) rsum[(warp * 2 + tb) * 32 + lane] = make_float4(rc[tb][0], rc[tb][1], rc[tb][2], rc[tb][3]);
__syncwarp();
if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fs_smem(&rdone)) : "memory");
for (int li = NRS; li < NST; li++) step.template operator()<false, false>(li);
}
__syncthreads();
float* red = reinterpret_cast<float*>(smem);
if (warp < NC) {
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int tb = 0; tb < 2; tb++)
#pragma unroll
for (int nb = 0; nb < 2; nb++) {
float* r0 = red + (kq * NT + tb * 16 + g) * RP + rb * 16 + nb * 8 + 2 * t;
*reinterpret_cast<float2*>(r0) = make_float2(c[tb][nb][0], c[tb][nb][1]);
*reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(c[tb][nb][2], c[tb][nb][3]);
}
}
__syncthreads();
if (threadIdx.x >= 256) return;
const int tt = threadIdx.x >> 3, row = (threadIdx.x & 7) * 4, n = rt * R + row;
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int q = 0; q < NE; q++) {
const float* e = ecorr + (q * NT + tt) * CP + row;
v.x += e[0]; v.y += e[1]; v.z += e[2]; v.w += e[3];
}
#pragma unroll
for (int q = 0; q < KQ; q++) {
const float4 u = *reinterpret_cast<const float4*>(red + (q * NT + tt) * RP + row);
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
for (int d = 1; d < 8; d <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
if ((threadIdx.x & 7) == 0) atomicAdd(p.rowss + tt, ss);
const uint2 wv = __ldg(reinterpret_cast<const uint2*>(p.colw + n));
const __nv_bfloat162 w01 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x), w23 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * __low2float(w01), v.y * __high2float(w01));
const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * __low2float(w23), v.w * __high2float(w23));
const int q0 = (n & ~63) + 16 * ((n >> 2) & 3) + 2 * ((n >> 4) & 3);
if (threadIdx.x == 0) {
int r;
do asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(r) : "l"(p.ready) : "memory");
while (r < 1);
}
asm volatile("bar.sync 1, 256;" ::: "memory");
const int4* rp = reinterpret_cast<const int4*>(p.rows + tt * 8);
const int4 ra = __ldcg(rp), rb2 = __ldcg(rp + 1);
const int d8[8] = {ra.x, ra.y, ra.z, ra.w, rb2.x, rb2.y, rb2.z, rb2.w};
#pragma unroll
for (int e = 0; e < 8; e++)
if (d8[e] >= 0) {
bf16* o = p.out + (size_t)d8[e] * 4096 + q0;
*reinterpret_cast<__nv_bfloat162*>(o) = lo;
*reinterpret_cast<__nv_bfloat162*>(o + 8) = hi;
}
}
static PFN_cuTensorMapEncodeTiled_v12000 fs_encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&fn), 12000, cudaEnableDefault, &q);
if (q != cudaDriverEntryPointSuccess) throw std::runtime_error("cuTensorMapEncodeTiled not found");
}
return fn;
}
template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, int RL,
int KR, bool SC, bool SPLIT>
void fzs_launch(const FzParams& p, cudaStream_t st, int*) {
constexpr int U = NB, ST = STAGES, NE = SCHED;
constexpr int STAGE = (U * (32 * 128 + 3072 + 2048) + 1023) / 1024 * 1024;
if (p.m != 32) throw std::runtime_error("fzs: 32 tokens only");
auto kern = fzs_kernel<U, ST, NE, KR>;
const int smem = ST * STAGE + 1024 + NE * (p.slmax * 8 + 32 * 33 * 4);
const cudaError_t ea = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
if (ea != cudaSuccess) throw std::runtime_error(std::string("fzs attribute failed: ") + cudaGetErrorString(ea));
CUtensorMap xmap;
cuuint64_t dims[3] = {64, 32, 128};
cuuint64_t strides[2] = {8192 * 2, 128};
cuuint32_t box[3] = {64, 32, (cuuint32_t)U};
cuuint32_t estr[3] = {1, 1, 1};
const CUresult r = fs_encode_fn()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<bf16*>(p.x), dims, strides, box,
estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
if (r != CUDA_SUCCESS) throw std::runtime_error("fzs tensor map: " + std::to_string((int)r));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(KR + 128, 1, 1);
cfg.blockDim = dim3((11 + NE) * 32, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, p.pdl);
const cudaError_t err = cudaLaunchKernelEx(&cfg, kern, p, xmap);
if (err != cudaSuccess) throw std::runtime_error(std::string("fzs launch failed: ") + cudaGetErrorString(err));
}
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
__global__ void __launch_bounds__((NW + 1) * 32, OCC) fzo_kernel(const FzoParams __grid_constant__ p) {
zbody<Rec, NW, STAGES, NB, RB, XRING, SCHED, false, false, 3>(p.x, p.w, p.esc, p.eoff, p.out, nullptr, nullptr, p.m,
p.n, p.k, 1, p.base4, p.pdl, true, blockIdx.x, 0, blockIdx.x, gridDim.x, nullptr, nullptr, p.n, nullptr, nullptr,
&p.e);
}
template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED>
void fzo_launch(const FzoParams& p, cudaStream_t st) {
if (p.m > NB * 8 || p.n % (16 * RB) || p.k % 64 || (p.k / 64) % ((NW / RB) * STAGES))
throw std::runtime_error("fzo: shape outside this variant");
if (SCHED == 3 && p.k / 64 != (NW / RB) * STAGES)
throw std::runtime_error("fzo: SCHED 3 needs STAGES to cover each warp's whole K share");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(p.n / (16 * RB), 1, 1);
cfg.blockDim = dim3((NW + 1) * 32, 1, 1);
cfg.stream = st;
cudaLaunchAttribute attr[1];
add_pdl(cfg, attr, p.pdl);
const cudaError_t err = cudaLaunchKernelEx(&cfg, fzo_kernel<Rec, NW, STAGES, NB, OCC, RB, XRING, SCHED>, p);
if (err != cudaSuccess) throw std::runtime_error(std::string("fzo launch failed: ") + cudaGetErrorString(err));
}
"""

FZ_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
namespace okc_fz {
typedef __nv_bfloat16 bf16;
struct Z12Record;
struct FzParams {
const bf16* x; const uint4* w; const int2* esc; const int* eoff; bf16* out; const bf16* colw; float* rowss;
uint32_t base4;
const float* rx; const float* rw; const bf16* rhi; const bf16* rlo; const float* bias; const int* local_start;
float* logits; int* counter; int* topk_ids; float* topk_w; int* local_ids;
int* rows; int* cnt; int* lists; int* sync; int* ready;
int m; bool pdl; bool trig;
int tokens; float* mom; const float* s; const bf16* a; const float* al; const float* be; float* s1;
float post_eps; float pre_eps; const uint32_t* srtr; int slmax; const uint4* r26; uint32_t r26eb4;
};
struct Epi {
const float* s; const float* al; const float* be; const float* wal; const float* wbe;
bf16* xs; float* uv; float* mom; const bf16* a; float* s1; float post_eps; float pre_eps;
};
struct FzoParams {
const bf16* x; const uint4* w; const int2* esc; const int* eoff; bf16* out; Epi e;
uint32_t base4; int m; int n; int k; bool pdl;
};
DECLS
}
void fz(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor eoff, int64_t base4, torch::Tensor out,
torch::Tensor colw, torch::Tensor rowss, torch::Tensor rx, torch::Tensor rw, torch::Tensor rhi,
torch::Tensor rlo, torch::Tensor bias, torch::Tensor local_start, torch::Tensor logits,
torch::Tensor counter, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor local_ids, torch::Tensor rows,
torch::Tensor cnt, torch::Tensor lists, torch::Tensor sync, torch::Tensor ready, torch::Tensor mom,
torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor s1, double post_eps,
double pre_eps, torch::Tensor srtr, int64_t slmax, torch::Tensor r26, int64_t r26eb4, int64_t cid, bool pdl, bool trig, torch::Tensor rflag, bool early) {
okc_fz::FzParams p{(const okc_fz::bf16*)x.data_ptr(), (const uint4*)w.data_ptr(), (const int2*)esc.data_ptr(),
(const int*)eoff.data_ptr(), (okc_fz::bf16*)out.data_ptr(), (const okc_fz::bf16*)colw.data_ptr(),
rowss.data_ptr<float>(), (uint32_t)base4, (const float*)rx.data_ptr(), rw.data_ptr<float>(),
(const okc_fz::bf16*)rhi.data_ptr(), (const okc_fz::bf16*)rlo.data_ptr(), bias.data_ptr<float>(),
local_start.data_ptr<int>(), logits.data_ptr<float>(), counter.data_ptr<int>(), topk_ids.data_ptr<int>(),
topk_w.data_ptr<float>(), local_ids.data_ptr<int>(), rows.data_ptr<int>(), cnt.data_ptr<int>(),
lists.data_ptr<int>(), sync.data_ptr<int>(), ready.data_ptr<int>(), (int)x.size(0), pdl, trig,
(int)topk_ids.size(0), (float*)mom.data_ptr(), (const float*)s.data_ptr(), (const okc_fz::bf16*)a.data_ptr(),
(const float*)al.data_ptr(), (const float*)be.data_ptr(), (float*)s1.data_ptr(), (float)post_eps, (float)pre_eps,
(const uint32_t*)srtr.data_ptr(), (int)slmax, r26.numel() ? (const uint4*)r26.data_ptr() : nullptr, (uint32_t)r26eb4};
cudaStream_t st = at::cuda::getCurrentCUDAStream();
int* const rf = early ? (int*)rflag.data_ptr() : nullptr;
switch (cid) {
CASES
default: TORCH_CHECK(false, "unknown fz variant ", cid);
}
}
void fzo(torch::Tensor x, torch::Tensor w, torch::Tensor esc, torch::Tensor eoff, int64_t base4, torch::Tensor out,
torch::Tensor s, torch::Tensor al, torch::Tensor be, torch::Tensor wal, torch::Tensor wbe, torch::Tensor xs,
torch::Tensor uv, torch::Tensor mom, int64_t cid, bool pdl) {
okc_fz::FzoParams p{(const okc_fz::bf16*)x.data_ptr(), (const uint4*)w.data_ptr(), (const int2*)esc.data_ptr(),
(const int*)eoff.data_ptr(), (okc_fz::bf16*)out.data_ptr(),
{(const float*)s.data_ptr(), (const float*)al.data_ptr(), (const float*)be.data_ptr(),
(const float*)wal.data_ptr(), (const float*)wbe.data_ptr(), (okc_fz::bf16*)xs.data_ptr(),
(float*)uv.data_ptr(), (float*)mom.data_ptr(), nullptr, nullptr, 0.f, 0.f},
(uint32_t)base4, (int)x.size(0), (int)out.size(1), (int)x.size(1), pdl};
cudaStream_t st = at::cuda::getCurrentCUDAStream();
switch (cid) {
FZO_CASES
default: TORCH_CHECK(false, "unknown fzo variant ", cid);
}
}
"""


FZ_POOLER = {1: ("z", 8, 1, 1, 1, 1, True, 0), 8: ("z", 8, 1, 1, 2, 1, False, 0), 16: ("z", 8, 2, 2, 1, 1, True, 4),
32: ("z", 8, 1, 4, 1, 1, True, 0)}


FZ_ROUTE = (-1, 1, False)
FZ_KSPLIT_ROUTE = (0, 1, False)
FZ_SM = (1, 4, True)
FZ_POOLS = ("z", 8, 5, 4, 1, 2, True, 4)


BSPLIT_TOKENS = (1,)
FZO_VARIANTS = list(dict.fromkeys([TABLE[("o", t)][1] for t in BSPLIT_TOKENS]
+ [PROJ_OVERRIDE[("o", t)][1] for t in BSPLIT_TOKENS if ("o", t) in PROJ_OVERRIDE]))


def _fz_cases():
 cases = []
 for t in range(1, ROUTER_FP32_MAX_TOKENS + 1):
  tm = 1 if t == 1 else 8
  cases.append((t, tm, FZ_POOLER[tm], FZ_ROUTE))
 for tm in (16, 32):
  cases.append((0, tm, FZ_POOLER[tm], FZ_ROUTE))
 cases.append((8, 8, FZ_POOLER[8], FZ_KSPLIT_ROUTE))
 cases.append((0, 32, FZ_POOLS, FZ_SM))
 return cases


def _fz_targs(t, tm, v, rt, ns=""):
 rec, nw, st, nb, _, rb, xr, ring = v
 ph, occ = FZ_CFG[tm]
 rl, kr, sc = rt
 split = t in BSPLIT_TOKENS and rt == FZ_ROUTE
 return (f"{t}, {ph}, {ns}{ZFMT_RECORDS[rec]}, {nw}, {st}, {nb}, {occ}, {rb}, {str(xr).lower()}, "
 f"{str(ring).lower()}, {rl}, {kr}, {str(sc).lower()}, {str(split).lower()}")


def _fzo_targs(v, ns=""):
 rec, nw, st, nb, occ, rb, xr, ring = v
 return f"{ns}{ZFMT_RECORDS[rec]}, {nw}, {st}, {nb}, {occ}, {rb}, {str(xr).lower()}, {ring}"


def _fz_fn(rt):
 return "fzs_launch" if rt == FZ_SM else "fz_launch"


def _build_fz():
 cases = [(cid, c) for cid, c in enumerate(_fz_cases()) if c[0] == 0 or c[0] in FZ_FP32_TOKENS]
 head, body = ZFMT_CUDA.split("typedef __nv_bfloat16 bf16;")
 src = (PDL_CUDA + "#include <cuda.h>\n#include <cudaTypedefs.h>\n" + head + "namespace okc_fz {\ntypedef __nv_bfloat16 bf16;\nconstexpr int FZ_ROUTER_CTAS = "
 + f"{FZ_ROUTER_CTAS};\nconstexpr int FZ_RG = {FZ_KSPLIT[0]}, FZ_RR = {FZ_KSPLIT[1]}, "
 + f"FZ_RPH = {FZ_KSPLIT[2]}, FZ_RNB = {FZ_KSPLIT[3]};\n" + body + FZ_CUDA
 + "".join(f"template __global__ void fz_kernel_r<{_fz_targs(t, tm, v, rt)}>(const FzParamsR __grid_constant__);\n"
 for _, (t, tm, v, rt) in cases if t == 0 and v[3] == 2 and rt == FZ_ROUTE)
 + "\n".join(f"template void fzo_launch<{_fzo_targs(v)}>(const FzoParams&, cudaStream_t);" for v in FZO_VARIANTS)
 + "\n"
 + "\n".join(f"template void {_fz_fn(rt)}<{_fz_targs(t, tm, v, rt)}>(const FzParams&, cudaStream_t, int*);"
 for _, (t, tm, v, rt) in cases) + "\n}\n")
 decls = ("template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, "
 "int RL, int KR, bool SC, bool SPLIT> void fz_launch(const FzParams& p, cudaStream_t st, int* rflag);\n"
 "template <int T, int PH, class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED, "
 "int RL, int KR, bool SC, bool SPLIT> void fzs_launch(const FzParams& p, cudaStream_t st, int* rflag);\n"
 "template <class Rec, int NW, int STAGES, int NB, int OCC, int RB, bool XRING, int SCHED> "
 "void fzo_launch(const FzoParams& p, cudaStream_t st);")
 fzo_calls = "\n    ".join(f"case {cid}: okc_fz::fzo_launch<{_fzo_targs(v, 'okc_fz::')}>(p, st); break;"
 for cid, v in enumerate(FZO_VARIANTS))
 calls = "\n    ".join(f"case {cid}: okc_fz::{_fz_fn(rt)}<{_fz_targs(t, tm, v, rt, 'okc_fz::')}>(p, st, rf); break;"
 for cid, (t, tm, v, rt) in cases)
 return _unit(
 name=f"okc_decode_layer_{VERSION}_fz",
 cpp_sources=[FZ_CPP.replace("DECLS", decls).replace("FZO_CASES", fzo_calls).replace("CASES", calls)],
 cuda_sources=[src],
 functions=["fz", "fzo"],
 extra_cuda_cflags=["-DOKC_PDL=1", "-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
 )


def _fz_available(tokens, state):
 if tokens <= ROUTER_FP32_MAX_TOKENS and tokens not in FZ_FP32_TOKENS:
  return False
 if tokens in BSPLIT_TOKENS:
  return False
 tm = next(t for t in TABLE_MS if tokens <= t)
 return state["proj"]["table"][("pooler", tm)] == TABLE[("pooler", tm)]


def _o_row(tokens, state, over):
 proj = state["proj"]
 return proj["override"][("o", tokens)] if over and ("o", tokens) in proj["override"] else proj["table"][("o", tokens)]


def _bsplit_available(tokens, state, over):
 if tokens not in BSPLIT_TOKENS:
  return False
 row = _o_row(tokens, state, over)
 return (row is not None and row[0] == "zfmt" and row[1] in FZO_VARIANTS and row[2] == 1
 and state["proj"]["table"][("pooler", tokens)] == TABLE[("pooler", tokens)])


def _pooler_router(ffn_input, router_input, local_start, state, pdl, trig, fold=None, early=False):
 tokens = ffn_input.shape[0]
 dev = ffn_input.device
 packed = state["proj"]["zpack"][("pooler", "z")]
 pooled = fold[0] if fold else torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
 topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 topk_w = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
 local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 fp32 = tokens <= ROUTER_FP32_MAX_TOKENS
 tm = next(t for t in TABLE_MS if tokens <= t)
 rt = FZ_SM if fold else FZ_KSPLIT_ROUTE if tokens == 8 else FZ_ROUTE
 cid = _fz_cases().index((tokens if fp32 else 0, tm, FZ_POOLS if rt == FZ_SM else FZ_POOLER[tm], rt))
 sm = state["fzs"]
 if fold:
  packed = {"w": sm["w"], "esc": sm["tab"], "eoff": packed["eoff"], "base4": sm["base4"]}
 di = state["fz_idummy"]
 rows, cnt, lists = fold[1:] if fold else (di, di, di)
 b = state["bsplit"]
 r26 = state["r26"]
 state["fz"].fz(ffn_input, packed["w"], packed["esc"], packed["eoff"], packed["base4"], pooled,
 state["pre_expert_w"], state["pre_ss"], router_input if fp32 else ffn_input, state["router"],
 state["proj"]["router_hi"], state["proj"]["router_lo"], state["router_bias"], local_start,
 state["fz_logits"], state["fz_counter"], topk_ids, topk_w, local_ids, rows, cnt, lists,
 state["moe"]["sync"], state["t32_ready"], b["mom"], *(state["bnd_empty"],) * 5, *b["eps"], sm["rtr"], sm["lmax"] if fold else 0,
 r26["s" if fold else "w"] if r26 else state["r26_none"], r26["eb4"] if r26 else 0, cid, pdl, trig, state["moe"]["rflag"], early)
 return pooled, topk_w, topk_ids, local_ids


def _o_split(o, stream, state, pdl, over):
 packed = state["proj"]["zpack"][("o", "z")]
 b = state["bsplit"]
 a = torch.empty((o.shape[0], HIDDEN), dtype=torch.bfloat16, device=o.device)
 cid = FZO_VARIANTS.index(_o_row(o.shape[0], state, over)[1])
 state["fz"].fzo(o, packed["w"], packed["esc"], packed["eoff"], packed["base4"], a, stream, b["al"], b["be"],
 b["wal"], b["wbe"], b["xs"], b["uv"], b["mom"], cid, pdl)
 return a


def _pooler_router_split(tokens, stream, attn_output, local_start, state, pdl, trig):
 b = state["bsplit"]
 dev = b["xs"].device
 packed = state["proj"]["zpack"][("pooler", "z")]
 pooled = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
 topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 topk_w = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
 local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 stream1 = torch.empty_like(stream)
 tm = next(t for t in TABLE_MS if tokens <= t)
 cid = _fz_cases().index((tokens, tm, FZ_POOLER[tm], FZ_ROUTE))
 di = state["fz_idummy"]
 state["fz"].fz(b["xs"][:2 * tokens], packed["w"], packed["esc"], packed["eoff"], packed["base4"], pooled,
 state["pre_expert_w"], state["pre_ss"], b["uv"][:2 * tokens], state["router"],
 state["proj"]["router_hi"], state["proj"]["router_lo"], state["router_bias"], local_start,
 state["fz_logits"], state["fz_counter"], topk_ids, topk_w, local_ids, di, di, di,
 state["moe"]["sync"], state["t32_ready"], b["mom"], stream, attn_output, b["al"], b["be"], stream1,
 *b["eps"], state["fzs"]["rtr"], 0, state["r26_none"], 0, cid, pdl, trig, state["moe"]["rflag"], False)
 return pooled, topk_w, topk_ids, local_ids, stream1


def _t32_fold(ffn_input, router_input, local_start, state, pdl):
 m, dev, moe = ffn_input.shape[0], ffn_input.device, state["moe"]
 E, p = moe["E"], m * TOP_K
 xg = torch.empty((p, D_EXPERT), dtype=torch.bfloat16, device=dev)
 rows = torch.empty(p, dtype=torch.int32, device=dev)
 cnt = torch.empty(E, dtype=torch.int32, device=dev)
 lists = torch.empty(E * p, dtype=torch.int32, device=dev)
 _, topk_w, topk_ids, local_ids = _pooler_router(ffn_input, router_input, local_start, state, pdl["fz"],
 pdl["fz_trig"], (xg, rows, cnt, lists))
 maxt = min(p, -(-p // 64) + E)
 inter = torch.empty(p, moe["n13"] // 2, dtype=torch.bfloat16, device=dev)
 y = torch.empty(p, D_EXPERT, dtype=torch.float32, device=dev)
 moe["ext"].grouped_norm(moe["gw13"], moe["gw2"], moe["gs13"], moe["gs2"], moe["lut"], cnt, lists, xg, inter, y,
 moe["sync"], p, maxt, state["pre_ss"], GROUPED_COMPACT, moe["ssp"], moe["nw"])
 out = torch.empty(m, D_EXPERT, dtype=torch.bfloat16, device=dev)
 _combine_split[(4 * m,)](y, local_ids, topk_w, moe["nw"], moe["ssp"], out, state["pre_ss"], state["t32_ready"],
 POST_NORM_EPS, E=E, H=D_EXPERT, Q=4, num_warps=COMBINE_WARPS, launch_pdl=True)
 return out, topk_ids


del LARGEM_TABLE[("router", 32)]
UNPOOL_COMB = ("comb", 1, 1, 1, 16, 4, False, False, 0, 1, 1)
SMALL_VARIANTS.append(UNPOOL_COMB)
SMALL_VARIANTS += [c[1] for c in PROJ_TABLE_LAYER.values() if c[0] == "small" and c[1] not in SMALL_VARIANTS]
SMALL_VARIANTS.append(('ztr', 256, 2, 512, 8192, 4, 8, 0, 6, 4))
SMALL_BUILT = {0: [SMALL_VARIANTS[i] for i in (6,)] + [('ztr', 256, 2, 512, 8192, 4, 8, 0, 6, 4)], 1: [SMALL_VARIANTS[i] for i in (7, 5, 6)] + [('ztr', 256, 2, 512, 8192, 4, 8, 0, 6, 4)]}
R11_TABLE = {('qkv_gate', 1): ('small', ('ztr', 256, 2, 512, 8192, 4, 8, 0, 6, 4), 1)}
R11_ALIGN = {('qkv_gate', 1): 128}
ZFMT_BUILT = {0: [ZFMT_VARIANTS[i] for i in (7, 9, 10)], 1: [ZFMT_VARIANTS[i] for i in (1, 3, 5, 7, 9, 11, 12)]}
FZ_FP32_TOKENS = (1, 8)


def _proj(x, layer, n, state, out=None, dep=False, trig=False, over=False):
 proj = state["proj"]
 key = (layer, x.shape[0])
 tc = LM_T144.get(key)
 if tc is not None:
  res = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
  proj["t144"](x, proj["t144_pack"][key], res, proj["t144_ticket"], proj["t144_variants"].index(tc[0]), tc[1])
  return res
 rqc = proj["rq_table"].get(key)
 if rqc is not None:
  p = proj["rq_pack"][key]
  res = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
  proj["rq"](x, p["w"], p["ent"], res, proj["rq_ticket"][key], p["w"], res, proj["rq_variants"].index(rqc[0]), rqc[1], p["base4"], dep,
  RQ_TRIG_ROW.get(key, RQ_TRIG) if dep or trig else 0)
  return res
 if key == ("o", 128):
  res = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
  state["largem_pdl"]["swap"](x, proj["swap_pack"], res, dep)
  return res
 return _proj_run(x, layer, n, state["proj"], out, dep, trig, over)


def _unpool_comb(state, out, ids, wts, dep, trig):
 proj = state["proj"]
 w = proj["tiles"]["unpooler"][: out.shape[1] // 8]
 proj["small" + ("_pdl" if dep or trig else "")](state["moe"]["ybuf"][:1], w, w, out, wts, ids,
 SMALL_VARIANTS.index(UNPOOL_COMB), 1, dep)


UB_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace {
constexpr int UNT = 512, UKW = 16, UU = 4, UTS = 256, UNA = 4, UMP = 16, UROWS = 8, UK = 4096, UH = 8192, UG = 128;
__device__ __forceinline__ uint4 u_ld_stream(const void* p) { return __ldcs(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ void u_mma(float* c, const uint32_t* a, const uint32_t* b) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ float2 u_bf2f(uint32_t v) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v)); }
__device__ __forceinline__ uint32_t u_f2bf(float2 v) {
const __nv_bfloat162 b = __float22bfloat162_rn(v);
return *reinterpret_cast<const uint32_t*>(&b);
}
__device__ __forceinline__ float2 u_rbf(float2 v) { return u_bf2f(u_f2bf(v)); }
__global__ void __launch_bounds__(UNT, 1) ub_kernel(
const float* __restrict__ y, const __nv_bfloat16* __restrict__ w, const int* __restrict__ ids, const float* __restrict__ wts,
const float* __restrict__ stream, __nv_bfloat16* __restrict__ out, float* __restrict__ new_stream,
const __nv_bfloat16* __restrict__ post_w, const __nv_bfloat16* __restrict__ pre_w, const float* __restrict__ alpha,
const float* __restrict__ beta, float post_eps, float pre_eps, float* __restrict__ mom, float4* __restrict__ part,
unsigned* __restrict__ ctr) {
constexpr int NW = UNT / 32;
__shared__ float red[UKW * UROWS * UMP];
__shared__ __align__(16) __nv_bfloat16 xs[8 * UNT];
__shared__ float csq[4 * NW];
__shared__ int cpos[8], cn;
__shared__ float cw[8];
__shared__ float bs[UROWS];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane & 3, r = lane >> 2;
const int kw = warp, b = blockIdx.x;
unsigned ep = 0;
if (warp == 0) asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(ep) : "l"(ctr) : "memory");
if (warp == 0) {
const int e = lane < 8 ? __ldg(ids + lane) : -1;
const bool v = e >= 0 && e < 32;
const unsigned vm = __ballot_sync(0xffffffffu, v);
int rank = 0;
#pragma unroll
for (int q = 0; q < 8; q++) {
const int eq = __shfl_sync(0xffffffffu, e, q);
rank += ((vm >> q) & 1u) && eq < e;
}
if (v) {
const int kq = __popc(vm & ((1u << lane) - 1));
cpos[kq] = rank;
cw[kq] = __ldg(wts + lane);
}
if (lane == 0) cn = __popc(vm);
}
const int kwlen = UK / UKW;
const int k0 = kw * kwlen;
const __nv_bfloat16* wp = w + ((size_t)b * (UK / 32) + k0 / 32) * UTS + lane * 8;
float acc[UNA][4];
#pragma unroll
for (int a = 0; a < UNA; a++)
#pragma unroll
for (int i = 0; i < 4; i++) acc[a][i] = 0.f;
__shared__ __align__(16) float ubo[8][24];
__shared__ __align__(16) uint4 ubw[8][2];
if (tid < 8) {
const int bo = tid == 0 ? 8 * b : 1024 + 56 * b + 8 * (tid - 1);
const void* src[8] = {stream + bo, stream + bo + 4, alpha + bo, alpha + bo + 4, beta + bo, beta + bo + 4, pre_w + bo, post_w + bo};
void* dst[8] = {&ubo[tid][0], &ubo[tid][4], &ubo[tid][8], &ubo[tid][12], &ubo[tid][16], &ubo[tid][20], &ubw[tid][0], &ubw[tid][1]};
#pragma unroll
for (int i = 0; i < 8; i++)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(dst[i])), "l"(src[i]) : "memory");
asm volatile("cp.async.commit_group;\n" ::: "memory");
}
constexpr int USTEPS = UK / UKW / (32 * UU);
uint4 wpre[USTEPS][UU];
#pragma unroll
for (int s = 0; s < USTEPS; s++)
#pragma unroll
for (int j = 0; j < UU; j++) wpre[s][j] = u_ld_stream(wp + (s * UU + j) * UTS);
const int be = tid == 0 ? 8 * b : 1024 + 56 * b + 8 * (tid - 1);
float res[8], af[8], bf[8], sf[8];
uint4 pw = make_uint4(0, 0, 0, 0), qw = make_uint4(0, 0, 0, 0);
float residual_sum = 0.f;
asm volatile("griddepcontrol.wait;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
if (b == 0 && tid < 16) __stcg(reinterpret_cast<float4*>(mom) + tid * 8, make_float4(0.f, 0.f, 0.f, 0.f));
__syncthreads();
{
const float4* yv = reinterpret_cast<const float4*>(y);
const int R = cn, k4 = UK / 4;
float4 a[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
for (int c0 = 0; c0 < R; c0 += 4) {
const int nk = min(4, R - c0);
float4 v[4][2];
#pragma unroll
for (int q = 0; q < 4; q++) {
const float4* yr = yv + (size_t)cpos[c0 + min(q, nk - 1)] * k4 + tid;
#pragma unroll
for (int h = 0; h < 2; h++) v[q][h] = q < nk ? __ldcg(yr + h * UNT) : make_float4(0.f, 0.f, 0.f, 0.f);
}
#pragma unroll
for (int q = 0; q < 4; q++) {
float sq = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) sq += v[q][h].x * v[q][h].x + v[q][h].y * v[q][h].y + v[q][h].z * v[q][h].z + v[q][h].w * v[q][h].w;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
if (lane == 0) csq[q * NW + warp] = sq;
}
__syncthreads();
#pragma unroll
for (int q = 0; q < 4; q++) {
float ss = 0.f;
#pragma unroll
for (int ww = 0; ww < NW; ww++) ss += csq[q * NW + ww];
const float cf = q < nk ? cw[c0 + q] * rsqrtf(ss / UK + 1e-8f) : 0.f;
#pragma unroll
for (int h = 0; h < 2; h++) {
a[h].x += cf * v[q][h].x; a[h].y += cf * v[q][h].y; a[h].z += cf * v[q][h].z; a[h].w += cf * v[q][h].w;
}
}
__syncthreads();
}
#pragma unroll
for (int h = 0; h < 2; h++) {
const __nv_bfloat162 lo = __floats2bfloat162_rn(a[h].x, a[h].y), hi = __floats2bfloat162_rn(a[h].z, a[h].w);
uint2 ov;
ov.x = *reinterpret_cast<const uint32_t*>(&lo);
ov.y = *reinterpret_cast<const uint32_t*>(&hi);
reinterpret_cast<uint2*>(xs)[h * UNT + tid] = ov;
}
__syncthreads();
}
#pragma unroll
for (int kk = 0; kk < kwlen; kk += 32 * UU) {
uint4 wv[UU], xv[UU];
#pragma unroll
for (int j = 0; j < UU; j++) wv[j] = wpre[kk / (32 * UU)][j];
#pragma unroll
for (int j = 0; j < UU; j++) xv[j] = r < 1 ? *reinterpret_cast<const uint4*>(xs + k0 + kk + j * 32 + g * 8) : make_uint4(0, 0, 0, 0);
#pragma unroll
for (int j = 0; j < UU; j++) {
const uint4 xa = xv[j], xb = make_uint4(0, 0, 0, 0);
const uint32_t a1[4] = {xa.x, xb.x, xa.y, xb.y};
const uint32_t a2[4] = {xa.z, xb.z, xa.w, xb.w};
const int a = (j * 2) % UNA;
const uint32_t b1[2] = {wv[j].x, wv[j].y}, b2[2] = {wv[j].z, wv[j].w};
u_mma(acc[a], a1, b1);
u_mma(acc[(a + 1) % UNA], a2, b2);
}
}
float* mine = red + kw * UROWS * UMP;
{
float c[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
c[i] = acc[0][i];
#pragma unroll
for (int a = 1; a < UNA; a++) c[i] += acc[a][i];
}
const int lr = 2 * g, m0 = r;
mine[lr * UMP + m0] = c[0];
mine[(lr + 1) * UMP + m0] = c[1];
mine[lr * UMP + m0 + 8] = c[2];
mine[(lr + 1) * UMP + m0 + 8] = c[3];
}
__syncthreads();
if (tid < UROWS) {
float s = 0.f;
#pragma unroll
for (int q = 0; q < UKW; q++) s += red[(q * UROWS + tid) * UMP];
bs[tid] = __bfloat162float(__float2bfloat16_rn(s));
}
__syncthreads();
if (warp != 0) return;
asm volatile("cp.async.wait_all;\n" ::: "memory");
if (lane < 8) {
#pragma unroll
for (int e = 0; e < 8; e++) { sf[e] = ubo[lane][e]; af[e] = ubo[lane][8 + e]; bf[e] = ubo[lane][16 + e]; }
pw = ubw[lane][0]; qw = ubw[lane][1];
#pragma unroll
for (int e = 0; e < 8; e++) {
res[e] = af[e] * sf[e];
residual_sum = fmaf(res[e], res[e], residual_sum);
}
}
float val[8];
float branch_sum = 0.f, cross_sum = 0.f, scaled_sum = 0.f;
if (lane < 8) {
const uint32_t* qww = reinterpret_cast<const uint32_t*>(&qw);
#pragma unroll
for (int q = 0; q < 4; q++) {
float2 v = lane == 0 ? make_float2(bs[2 * q], bs[2 * q + 1]) : make_float2(0.f, 0.f);
const float2 wq = u_bf2f(qww[q]);
v.x *= wq.x;
v.y *= wq.y;
v = u_rbf(v);
val[2 * q] = v.x; val[2 * q + 1] = v.y;
const float2 sc = {bf[2 * q] * v.x, bf[2 * q + 1] * v.y};
branch_sum = fmaf(v.x, v.x, branch_sum);
branch_sum = fmaf(v.y, v.y, branch_sum);
cross_sum = fmaf(res[2 * q], sc.x, cross_sum);
cross_sum = fmaf(res[2 * q + 1], sc.y, cross_sum);
scaled_sum = fmaf(sc.x, sc.x, scaled_sum);
scaled_sum = fmaf(sc.y, sc.y, scaled_sum);
}
}
#pragma unroll
for (int m = 4; m >= 1; m >>= 1) {
branch_sum += __shfl_xor_sync(0xffffffffu, branch_sum, m, 8);
residual_sum += __shfl_xor_sync(0xffffffffu, residual_sum, m, 8);
cross_sum += __shfl_xor_sync(0xffffffffu, cross_sum, m, 8);
scaled_sum += __shfl_xor_sync(0xffffffffu, scaled_sum, m, 8);
}
const unsigned tag = (ep / UG) + 1u;
unsigned long long* pt = reinterpret_cast<unsigned long long*>(part);
if (lane == 0) {
const unsigned long long hi = (unsigned long long)tag << 32;
asm volatile("st.relaxed.gpu.v2.b64 [%0], {%1, %2};" :: "l"(pt + 4 * b), "l"(hi | __float_as_uint(branch_sum)),
"l"(hi | __float_as_uint(residual_sum)) : "memory");
asm volatile("st.relaxed.gpu.v2.b64 [%0], {%1, %2};" :: "l"(pt + 4 * b + 2), "l"(hi | __float_as_uint(cross_sum)),
"l"(hi | __float_as_uint(scaled_sum)) : "memory");
asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" :: "l"(ctr) : "memory");
}
unsigned long long pw8[UG / 32][4];
bool done;
unsigned cur;
do {
asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(ctr) : "memory");
} while ((int)(cur - tag * UG) < 0);
do {
done = true;
#pragma unroll
for (int i = 0; i < UG / 32; i++) {
asm volatile("ld.relaxed.gpu.v2.b64 {%0, %1}, [%2];" : "=l"(pw8[i][0]), "=l"(pw8[i][1]) : "l"(pt + 4 * (lane + 32 * i)) : "memory");
asm volatile("ld.relaxed.gpu.v2.b64 {%0, %1}, [%2];" : "=l"(pw8[i][2]), "=l"(pw8[i][3]) : "l"(pt + 4 * (lane + 32 * i) + 2) : "memory");
}
#pragma unroll
for (int i = 0; i < UG / 32; i++)
#pragma unroll
for (int c = 0; c < 4; c++) done &= (unsigned)(pw8[i][c] >> 32) == tag;
} while (!done);
float4 tq = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int i = 0; i < UG / 32; i++) {
tq.x += __uint_as_float((unsigned)pw8[i][0]); tq.y += __uint_as_float((unsigned)pw8[i][1]);
tq.z += __uint_as_float((unsigned)pw8[i][2]); tq.w += __uint_as_float((unsigned)pw8[i][3]);
}
#pragma unroll
for (int m = 16; m >= 1; m >>= 1) {
tq.x += __shfl_xor_sync(0xffffffffu, tq.x, m);
tq.y += __shfl_xor_sync(0xffffffffu, tq.y, m);
tq.z += __shfl_xor_sync(0xffffffffu, tq.z, m);
tq.w += __shfl_xor_sync(0xffffffffu, tq.w, m);
}
if (lane >= 8) return;
constexpr float INV = 1.0f / (float)UH;
const float post_rstd = rsqrtf(tq.x * INV + post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, tq.w, 2.0f * tq.z), tq.y);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * INV + pre_eps);
const uint32_t* pww = reinterpret_cast<const uint32_t*>(&pw);
uint4 ov;
uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
float4 ns[2];
float* nsf = reinterpret_cast<float*>(ns);
#pragma unroll
for (int q = 0; q < 4; q++) {
float2 nb = make_float2(val[2 * q], val[2 * q + 1]);
nb.x *= post_rstd;
nb.y *= post_rstd;
nb = u_rbf(nb);
const float2 up = {fmaf(bf[2 * q], nb.x, res[2 * q]), fmaf(bf[2 * q + 1], nb.y, res[2 * q + 1])};
nsf[2 * q] = up.x;
nsf[2 * q + 1] = up.y;
float2 nm = {up.x * pre_rstd, up.y * pre_rstd};
const float2 wq = u_bf2f(pww[q]);
nm.x *= wq.x;
nm.y *= wq.y;
ow[q] = u_f2bf(nm);
}
*reinterpret_cast<uint4*>(out + be) = ov;
float4* nsp = reinterpret_cast<float4*>(new_stream + be);
nsp[0] = ns[0];
nsp[1] = ns[1];
}
}
void ub_launch(const void* y, const void* w, const int* ids, const float* wts, const float* stream, void* out,
float* new_stream, const void* post_w, const void* pre_w, const float* alpha, const float* beta, float post_eps,
float pre_eps, float* mom, float* part, unsigned* ctr, cudaStream_t st) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(UG, 1, 1);
cfg.blockDim = dim3(UNT, 1, 1);
cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
const cudaError_t err = cudaLaunchKernelEx(&cfg, ub_kernel, (const float*)y, (const __nv_bfloat16*)w, ids, wts, stream,
(__nv_bfloat16*)out, new_stream, (const __nv_bfloat16*)post_w, (const __nv_bfloat16*)pre_w, alpha, beta, post_eps, pre_eps,
mom, reinterpret_cast<float4*>(part), ctr);
if (err != cudaSuccess) throw std::runtime_error(std::string("ub launch failed: ") + cudaGetErrorString(err));
}
"""

UB_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void ub_launch(const void* y, const void* w, const int* ids, const float* wts, const float* stream, void* out,
float* new_stream, const void* post_w, const void* pre_w, const float* alpha, const float* beta, float post_eps,
float pre_eps, float* mom, float* part, unsigned* ctr, cudaStream_t st);
void ub(torch::Tensor y, torch::Tensor w, torch::Tensor ids, torch::Tensor wts, torch::Tensor stream, torch::Tensor out,
torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta,
double post_eps, double pre_eps, torch::Tensor mom, torch::Tensor part, torch::Tensor ctr) {
ub_launch(y.data_ptr(), w.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), stream.data_ptr<float>(), out.data_ptr(),
new_stream.data_ptr<float>(), post_w.data_ptr(), pre_w.data_ptr(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
(float)post_eps, (float)pre_eps, mom.data_ptr<float>(), part.data_ptr<float>(), (unsigned*)ctr.data_ptr<int>(),
at::cuda::getCurrentCUDAStream());
}
"""


def _build_ub():
 return _unit(
 name=f"okc_decode_layer_{VERSION}_ub",
 cpp_sources=[UB_CPP],
 cuda_sources=[UB_CUDA],
 functions=["ub"],
 extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
 ).ub


def _unpool_bnd(state, stream, ids, wts):
 module = state["ffn_boundary"]
 out = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=stream.device)
 new_stream = torch.empty_like(stream)
 w = state["proj"]["tiles"]["unpooler"][: UNPOOL_SLICE // 8]
 state["ub"](state["moe"]["ybuf"][:1], w, ids, wts, stream, out, new_stream, module._cc_post_weight, module._cc_pre_weight,
 module._cc_alpha, module._cc_beta, module._post_norm.eps, module._pre_norm.eps, state["bsplit"]["mom"],
 state["ub_part"], state["ub_ctr"])
 return out, new_stream


def _router_split(x, state):
 return _proj_run(x, "router", N_EXPERTS, state["proj"])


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


def prepare(weights):
 _UNITS.clear()
 fz_ext, bnd_ext, nr_ext = _build_fz(), _build_bnd(), _build_nr()
 ub_ext = _build_ub()
 largem_pdl_ext = _build_largem({_largem_variant(layer, c) for (layer, _), c in FAT_LARGEM.items()}, "_pdl", 1)
 moe_ext = _build(_moe_scale_table(weights))
 attn_ext = {name: fn() for name, fn in ATTN_BUILDS.items()}
 proj_builds = _proj_builds()
 pool = ThreadPoolExecutor(1)
 _UNITS_BUILD[:] = [pool.submit(_build_units)]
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
 "proj": _proj_prepare({name: weights[name] for name in ("qkv_gate", "o", "pooler", "unpooler", "router")},
 proj_builds),
 "router": router.contiguous(),
 "pooler_router": torch.cat((weights["pooler"], hi, lo)).contiguous(),
 "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
 router_output_multiplier=0.1767766952966369,
 router_score_division_eps=1e-15),
 "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
 "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
 "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
 "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
 "pre_expert_w": (weights["pre_expert_norm"] + 1.0).contiguous(),
 "moe": _moe_prepare(weights),
 "side_stream": torch.cuda.Stream(device),
 "side_stream_hi": torch.cuda.Stream(device, priority=-1),
 "fz": fz_ext,
 "bnd": bnd_ext,
 "ub": ub_ext,
 "ub_part": torch.zeros((256, 4), dtype=torch.float32, device=device),
 "ub_ctr": torch.zeros((1,), dtype=torch.int32, device=device),
 "nr": nr_ext.norm_residual,
 "largem_pdl": largem_pdl_ext,
 "bnd_empty": torch.empty(0, dtype=torch.float32, device=device),
 "router_bias": weights["router_bias"].float().contiguous(),
 "fz_counter": torch.zeros((4,), dtype=torch.int32, device=device),
 "t32_ready": torch.zeros((1,), dtype=torch.int32, device=device),
 "fz_idummy": torch.zeros((1,), dtype=torch.int32, device=device),
 "fz_logits": torch.zeros((FUSED_POOLER_ROUTER_MIN_TOKENS, N_EXPERTS), dtype=torch.float32, device=device),
 "pre_ss": torch.zeros((FUSED_POOLER_ROUTER_MIN_TOKENS,), dtype=torch.float32, device=device),
 "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
 }
 state["fzs"] = _fzs_pack(state["proj"]["pooler"], hi, lo, FZ_POOLS[3], FZ_POOLS[7])
 state["r26"] = _rt26_pack(hi, lo, state["fzs"]["rtr"])
 state["r26_none"] = torch.empty(0, dtype=torch.uint8, device=device)
 del freqs
 state["moe"]["ext"] = moe_ext
 state["moe"]["empty_f32"] = torch.empty(0, dtype=torch.float32, device=device)
 state["moe"]["ssp"] = torch.empty(128 * 8 * 32, dtype=torch.float32, device=device)
 state["moe"]["fx"] = torch.zeros(4096, dtype=torch.int32, device=device)
 state["moe"]["router_bias"] = weights["router_bias"].float().contiguous()
 state["moe"]["pre_expert_w"] = (weights["pre_expert_norm"] + 1.0).contiguous()
 globals().update(attn_ext)
 _UNITS_BUILD[0].result()
 _attn_set_pdl(ATTN_PDL)
 globals()["_V_POL"] = _V.tcv_l2_policy()
 _prewarm()
 pool.shutdown()
 state["proj"]["table"].update(PROJ_TABLE_LAYER)
 state["proj"]["swap_pack"] = swap_pack(weights["o"].contiguous())
 for boundary in (state["attn_boundary"], state["ffn_boundary"]):
  boundary._ensure_cached_weights(torch.bfloat16)
 b1 = state["attn_boundary"]
 pw = b1._cc_pre_weight.float()
 rows = 2 * max(BSPLIT_TOKENS)
 state["bsplit"] = {
 "al": b1._cc_alpha, "be": b1._cc_beta,
 "wal": (pw * b1._cc_alpha).contiguous(), "wbe": (pw * b1._cc_beta).contiguous(),
 "xs": torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device),
 "uv": torch.empty((rows, HIDDEN), dtype=torch.float32, device=device),
 "mom": torch.zeros((16, 8, 4), dtype=torch.float32, device=device),
 "eps": (b1._post_norm.eps, b1._pre_norm.eps),
 }
 state["unpool_buf"] = torch.zeros((SLICED_UNPOOL_MAX_TOKENS, HIDDEN), dtype=torch.bfloat16, device=device)
 state["ss_pre"] = torch.zeros(T128, dtype=torch.float32, device=device)
 state["t128_ready"] = torch.zeros(1, dtype=torch.int32, device=device)
 torch.cuda.synchronize()
 return state


def _experts(x, topk_weights, topk_ids, local_start, state, pdl=False):
 x, local_ids = _moe_entry(x, topk_ids, local_start, state)
 return _moe_run(x, local_ids, topk_weights, state["moe"], state["moe"]["empty_f32"], pdl)


def _b1q_attention(data, cfg, qkv, gate, state):
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 device = qkv.device
 x = qkv[:, :(hq + 2 * hkv) * d].float().view(hq + 2 * hkv, d)
 q, k, v = x[:hq], x[hq:hq + hkv], x[hq + hkv:]
 q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + RMS_EPS)
 k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + RMS_EPS)
 if cfg["rope_theta"]:
  inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, d, 2, device=device).float() / d))
  ang = data["seq_lens"][:1].float()[:, None] * inv
  cos, sin = ang.cos(), ang.sin()
  q = torch.stack([q[:, 0::2] * cos - q[:, 1::2] * sin, q[:, 0::2] * sin + q[:, 1::2] * cos], -1).flatten(-2)
  k = torch.stack([k[:, 0::2] * cos - k[:, 1::2] * sin, k[:, 0::2] * sin + k[:, 1::2] * cos], -1).flatten(-2)
 loc = data["cache_loc"][:1].long()
 k8 = data["k_cache"].view(torch.uint8).view(-1, hkv, d)
 v8 = data["v_cache"].view(torch.uint8).view(-1, hkv, d)
 k8[loc] = (k / data["k_scale"]).to(FP8).view(torch.uint8)[None]
 v8[loc] = (v / data["v_scale"]).to(FP8).view(torch.uint8)[None]
 q = (q * cfg["qk_scale_factor"]).to(torch.bfloat16).float().view(hkv, hq // hkv, d)
 page = cfg["page_size"]
 pt = data["page_table"][0].long()
 pos = torch.arange(pt.numel() * page, device=device)
 rows = (pt[pos // page] * page + pos % page).clamp(0, k8.shape[0] - 1)
 seq = data["seq_lens"][0].long()
 visible = pos <= seq
 if cfg["window"]:
  visible &= pos > seq - cfg["window"]
 kf = k8[rows].view(FP8).float() * data["k_scale"]
 vf = v8[rows].view(FP8).float() * data["v_scale"]
 att = torch.einsum("kgd,skd->kgs", q, kf) * cfg["sm_scale"]
 att = att.masked_fill(~visible, float("-inf")).softmax(-1)
 out = torch.einsum("kgs,skd->kgd", att, vf).reshape(1, hq * d)
 return state["o_norm_gate"](out.to(torch.bfloat16), gate)


def _attention(data, cfg, qkv, gate, state):
 tokens = cfg["tokens"]
 adata = dict(data, qkv=qkv)
 if cfg["page_size"] != 1 and cfg["batch"] == 1 and cfg["q_len"] == 1:
  return _b1q_attention(data, cfg, qkv, gate, state)
 o = _attention_fused(adata) if cfg["q_len"] in (1, 8) else None
 if o is not None:
  return o.view(tokens, 1024)
 q8 = _qk_norm_store(qkv, data, cfg, state)
 return _fa3_attention(data, cfg, q8, gate, state)


def _fa3_attention(data, cfg, q8, gate, state):
 batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 k_cache, v_cache = data["k_cache"], data["v_cache"]
 scaled = cfg["kv_scale"] != 1.0
 window = cfg["window"]
 descale = {}
 if scaled:
  descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
  v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
 out = flash_attn_with_kvcache(
 q=q8,
 k_cache=k_cache,
 v_cache=v_cache,
 page_table=data["page_table"],
 cache_seqlens=data["cache_seqlens"],
 cu_seqlens_q=data["cu_seqlens_q"],
 max_seqlen_q=length,
 softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
 causal=True,
 window_size=(window - 1, 0) if window else (-1, -1),
 scheduler_metadata=data["scheduler_metadata"],
 **descale,
 )
 if isinstance(out, tuple):
  out = out[0]
 o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
 return o


def _pool_split(x, state):
 proj = state["proj"]
 key = ("pooler", x.shape[0])
 if POOLSPLIT == 1 or key not in proj["rq_pack"]:
  return _proj(x, "pooler", D_EXPERT, state, trig=True), _proj_run(x, "router", N_EXPERTS, proj).unsqueeze(0)
 p, (v, ks) = proj["rq_pack"][key], proj["rq_table"][key]
 res = torch.empty((x.shape[0], D_EXPERT), dtype=torch.bfloat16, device=x.device)
 part = torch.empty((ks, x.shape[0], N_EXPERTS), dtype=torch.float32, device=x.device)
 proj["rq"](x, p["w"], p["ent"], res, proj["rq_ticket"][key], proj["rq_rpack"], part, proj["rq_variants"].index(v), ks,
 p["base4"], POOLSPLIT_PDL, RQ_TRIG)
 return res, part


def kernel_fn(data, state):
 cfg = data["config"]
 batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 pdl = PDL_CFG.get((tokens, cfg["window"] == 0), PDL_OFF)
 state["proj"]["qkvte"] = tokens == 1 and cfg["window"] in (2048, 0) and cfg["page_size"] == 1
 qkv = _proj(data["attn_input"], "qkv_gate", 3 * 768, state, trig=pdl["qkv"])
 gate = qkv[:, hq * d + 2 * hkv * d:]
 _attn_set_pdl(pdl["attn"])
 o = _attention(data, cfg, qkv, gate, state)
 split = pdl["b1"] and _bsplit_available(tokens, state, pdl["oz"])
 if split:
  attn_output = _o_split(o, data["stream"], state, pdl["o"], pdl["oz"])  # all-reduce: identity
 else:
  attn_output = _proj(o, "o", HIDDEN, state, dep=pdl["o"], trig=pdl["b1"], over=pdl["oz"])  # all-reduce: identity

 split_router = tokens > ROUTER_FP32_MAX_TOKENS
 cluster = BOUNDARY_CLUSTER.get(tokens)
 fat = FAT_BND.get(tokens)
 if split:
  ffn_input, router_input = None, None
 elif fat and pdl["b1"]:
  ffn_input, stream, router_input = _boundary_fat(state, "attn_boundary", data["stream"], attn_output,
  not split_router)
 elif cluster and pdl["b1"]:
  ffn_input, stream, router_input = _boundary_pdl(
  state, "attn_boundary", data["stream"], attn_output, cluster, not split_router)
 elif cluster:
  ffn_input, stream, router_input = _boundary(
  state["attn_boundary"], data["stream"], attn_output, cluster, not split_router)
 else:
  ffn_input, stream, router_input = state["attn_boundary"](
  data["stream"], attn_output, branch_dtype=torch.bfloat16,
  router_dtype=None if split_router else torch.float32)
 if tokens == T128 and not STACK128:
  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream_hi"]
  side_stream.wait_stream(main_stream)
  with torch.cuda.stream(side_stream):
   logits = _router_split(ffn_input, state)
   topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
   local_ids, cnt, lists, rows = _t128_routes(topk_ids, data["local_start"], state["t128_ready"],
   state["moe"])
  xg = torch.empty((tokens * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=ffn_input.device)
  state["proj"]["tma"].tma_proj_norm(ffn_input, state["proj"]["tma_pack"]["pooler"], xg,
  TMA_TABLE[("pooler", T128)], state["pre_expert_w"], state["ss_pre"],
  rows, state["t128_ready"])
  main_stream.wait_stream(side_stream)
  expert_output = _moe_t128(xg, local_ids, topk_weights, (cnt, lists), state["ss_pre"], state["t128_ready"],
  state["moe"])
 elif tokens > FUSED_POOLER_ROUTER_MIN_TOKENS:
  part = None
  if tokens == T128 and POOLSPLIT:
   pooled, part = _pool_split(ffn_input, state)
  else:
   pooled = torch.mm(ffn_input, state["pooler_router"].t(), out_dtype=torch.float32)
  if ROUTE_PREP:
   topk_weights, topk_ids, expert_output = _moe_t256_fix(pooled, data["local_start"], state["moe"],
   pdl["moe"], part)
  else:
   expert_input = pooled[:, :D_EXPERT]
   logits = pooled[:, D_EXPERT:D_EXPERT + N_EXPERTS] + pooled[:, D_EXPERT + N_EXPERTS:]
   topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
   expert_output = _experts(expert_input, topk_weights, topk_ids, data["local_start"], state, pdl["moe"])
 elif _fz_available(tokens, state) and tokens == GROUPED_MIN_M:
  expert_output, topk_ids = _t32_fold(ffn_input, router_input, data["local_start"], state, pdl)
 elif split:
  expert_input, topk_weights, topk_ids, local_ids, stream = _pooler_router_split(
  tokens, data["stream"], attn_output, data["local_start"], state, pdl["fz"], pdl["fz_trig"])
  comb = tokens == 1 and pdl["unp"]
  expert_output = _moe_run(expert_input, local_ids, topk_weights, state["moe"], state["pre_ss"], pdl["moe"],
  not comb)
 elif _fz_available(tokens, state):
  early = _ph16_early(tokens)
  expert_input, topk_weights, topk_ids, local_ids = _pooler_router(ffn_input, router_input, data["local_start"],
  state, pdl["fz"], pdl["fz_trig"], early=early)
  if tokens >= GROUPED_MIN_M:
   expert_output = _moe_grouped_cuda(expert_input, local_ids, topk_weights, state["moe"], pdl["moe"],
   state["pre_ss"])
  else:
   expert_output = _moe_run(expert_input, local_ids, topk_weights, state["moe"], state["pre_ss"],
   pdl["moe"], early=early)
 else:
  side = "side_stream_hi" if tokens >= ROUTER_PRIORITY_MIN_TOKENS else "side_stream"
  main_stream, side_stream = torch.cuda.current_stream(), state[side]
  side_stream.wait_stream(main_stream)
  expert_input = _proj(ffn_input, "pooler", D_EXPERT, state)
  with torch.cuda.stream(side_stream):
   if split_router:
    logits = _router_split(ffn_input, state)
   else:
    logits = (router_input.double() @ state["router"].double().t()).float()
   topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
  main_stream.wait_stream(side_stream)
  expert_output = _experts(expert_input, topk_weights, topk_ids, data["local_start"], state)
 if split and comb and pdl["b2"] and cluster == 16:
  next_attn_input, stream = _unpool_bnd(state, stream, local_ids, topk_weights)
  return next_attn_input, stream, topk_ids
 if split and comb:
  ffn_output = state["unpool_buf"][:tokens]
  _unpool_comb(state, ffn_output[:, :UNPOOL_SLICE], local_ids, topk_weights, pdl["unp"], pdl["b2"])
 elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
  ffn_output = state["unpool_buf"][:tokens]
  _proj(expert_output, "unpooler", UNPOOL_SLICE, state, out=ffn_output[:, :UNPOOL_SLICE], dep=pdl["unp"],
  trig=pdl["b2"])
 else:
  ffn_output = _proj(expert_output, "unpooler", HIDDEN, state, dep=pdl["unp"], trig=pdl["b2"])

 if split:
  next_attn_input, stream, _ = _boundary_pdl(state, "ffn_boundary", stream, ffn_output, cluster, False,
  pre=pdl["b2"], zero=True)
 elif fat and pdl["b2"]:
  next_attn_input, stream, _ = _boundary_fat(state, "ffn_boundary", stream, ffn_output, False)
 elif cluster and pdl["b2"]:
  next_attn_input, stream, _ = _boundary_pdl(state, "ffn_boundary", stream, ffn_output, cluster, False)
 elif cluster:
  next_attn_input, stream, _ = _boundary(state["ffn_boundary"], stream, ffn_output, cluster, False)
 else:
  next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
 return next_attn_input, stream, topk_ids
