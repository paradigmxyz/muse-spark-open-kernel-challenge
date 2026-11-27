// Muse Spark NVFP4 routed experts, large-T (prefill) path, SM90. Team AkshitPareek (Open Kernel Challenge 2026).
//
// Helper kernels around two torch._grouped_mm BF16 GEMMs (FP32 accumulation):
//   pf_route    per-route position inside its local expert (two-level counting, no sort)
//   pf_offsets  padded per-expert row offsets for each round of G experts
//   pf_rows     row of each (token, slot) route, token of each row
//   pf_gather   A[row] = x[token(row)] for one round
//   pf_dequant  one round's experts: the OKC MoE's lossless KPERM/WGS NVFP4 copy -> BF16 [N, K], native row
//               and K order. E2M1 x E4M3 has at most 6 significant bits, so every BF16 weight is exact; the
//               per-expert global scales are applied to the FP32 values in pf_swiglu / pf_combine.
//   pf_swiglu   inter = bf16(silu(gs * gate) * (gs * up)), FP32 math
//   pf_combine  out[t] = sum_k w_k * post_norm(gs2 * y_k) (weight-first post-expert RMSNorm, eps 1e-8)
// No host synchronisation anywhere; every grid depends only on T, so the path is CUDA-graph capturable.
// The weight layout read here is the one written by moe_fused.py (_wgs_copy): per 256 rows and 256-K stage,
// 4 x (8 KB codes | 1 KB scales); see that file for the derivation of the index math below.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdint>
namespace okc_pf {
constexpr int H = 4096;
constexpr int I = 4096;
constexpr int NL = 32;
constexpr int TOPK = 8;
constexpr int CHUNK = 9216;
constexpr int64_t W13_BYTES = 18874368;
constexpr int64_t W2_BYTES = 9437184;
constexpr int W13_CHUNKS = (int)(W13_BYTES / CHUNK);
constexpr int W2_CHUNKS = (int)(W2_BYTES / CHUNK);
constexpr int CPB = 2;
__device__ __forceinline__ uint32_t rotr(uint32_t x, int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ uint2 decode4(uint32_t X0, uint32_t X1, __nv_bfloat162 s2) {
const uint32_t L0 = 0xC0800000u, L1 = 0xC0804000u, H0 = 0x3F3F3F00u, H1 = 0x40404040u;
uint32_t t0 = (X0 >> 6) & 0x00070007u, t1 = (X1 >> 6) & 0x00070007u;
uint32_t u = __byte_perm(t0, t1, 0x6420);
uint32_t v = u | (u >> 4);
uint32_t sel = __byte_perm(v, 0u, 0x0020);
uint32_t lo = __byte_perm(L0, L1, sel), hi = __byte_perm(H0, H1, sel);
uint32_t a = __byte_perm(lo, hi, 0x5140) | (X0 & 0x80008000u);
uint32_t b = __byte_perm(lo, hi, 0x7362) | (X1 & 0x80008000u);
__nv_bfloat162 fa = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s2);
__nv_bfloat162 fb = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), s2);
return make_uint2(*reinterpret_cast<uint32_t*>(&fa), *reinterpret_cast<uint32_t*>(&fb));
}
__device__ __forceinline__ __nv_bfloat16 e4m3_to_bf16(uint8_t s) {
__half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)s, __NV_E4M3);
return __float2bfloat16(__half2float(__half(h)));
}
__global__ void __launch_bounds__(256) k_dequant(const uint8_t* __restrict__ w13, const uint8_t* __restrict__ w2,
const int* __restrict__ rows13, const int* __restrict__ cnt,
int round, int G, __nv_bfloat16* __restrict__ slab13,
__nv_bfloat16* __restrict__ slab2) {
const int g = blockIdx.y, e = round * G + g;
if (cnt[e] == 0) return;
const int b13 = W13_CHUNKS / CPB;
const bool is13 = (int)blockIdx.x < b13;
const int cb = is13 ? blockIdx.x : blockIdx.x - b13;
const uint8_t* src = is13 ? w13 + (int64_t)e * W13_BYTES : w2 + (int64_t)e * W2_BYTES;
__nv_bfloat16* dst = is13 ? slab13 + (int64_t)g * (2 * I) * H : slab2 + (int64_t)g * H * I;
const int K = is13 ? H : I;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int f4 = lane & 3, f5 = (lane >> 2) & 3, dh = lane >> 4;
#pragma unroll
for (int ci = 0; ci < CPB; ++ci) {
const int c = cb * CPB + ci;
const int nub = c >> 6, st = (c >> 2) & 15, f1 = c & 3;
const uint8_t* ch = src + (int64_t)c * CHUNK;
const uint32_t* words = reinterpret_cast<const uint32_t*>(ch);
const uint16_t* scl = reinterpret_cast<const uint16_t*>(ch + 8192);
uint32_t wv[4][2];
uint16_t sv[4][2];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int rp = warp * 4 + i, f2 = rp >> 3, rsub = rp & 7;
#pragma unroll
for (int it = 0; it < 2; ++it) {
const int d7 = dh + 2 * it;
wv[i][it] = __ldg(words + ((((f4 * 4 + f2) * 32 + rsub * 4 + d7) * 4) + f5));
sv[i][it] = __ldg(scl + (((f2 * 8 + rsub) * 4 + d7) * 4 + f5));
}
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int rp = warp * 4 + i, f2 = rp >> 3, rsub = rp & 7;
const int sr0 = nub * 256 + f1 * 64 + f2 * 16 + rsub;
const int r0 = rows13 && is13 ? rows13[sr0] : sr0;
const int r1 = rows13 && is13 ? rows13[sr0 + 8] : sr0 + 8;
#pragma unroll
for (int it = 0; it < 2; ++it) {
const uint32_t x = wv[i][it];
const uint32_t X0 = x, X1 = rotr(x, 22), X2 = rotr(x, 19);
const uint32_t X3 = (((x >> 4) & 0x00010001u) << 6) | ((x & 0x00030003u) << 7) | ((x & 0x00080008u) << 12);
const __nv_bfloat16 s0 = e4m3_to_bf16((uint8_t)(sv[i][it] & 0xFF));
const __nv_bfloat16 s1 = e4m3_to_bf16((uint8_t)(sv[i][it] >> 8));
const uint2 o0 = decode4(X0, X2, __halves2bfloat162(s0, s0));
const uint2 o1 = decode4(X1, X3, __halves2bfloat162(s1, s1));
const int k = st * 256 + 4 * (32 * it + lane);
*reinterpret_cast<uint2*>(dst + (int64_t)r0 * K + k) = o0;
*reinterpret_cast<uint2*>(dst + (int64_t)r1 * K + k) = o1;
}
}
}
}
__global__ void __launch_bounds__(256) k_route(const int* __restrict__ ids, const int* __restrict__ ls, int n,
int* __restrict__ cnt, int* __restrict__ pos) {
__shared__ int sc[NL], sb[NL];
if (threadIdx.x < NL) sc[threadIdx.x] = 0;
__syncthreads();
const int i = blockIdx.x * blockDim.x + threadIdx.x;
int le = -1, local = -1;
if (i < n) {
le = ids[i] - ls[0];
if (le >= 0 && le < NL) local = atomicAdd(&sc[le], 1); else le = -1;
}
__syncthreads();
if (threadIdx.x < NL) sb[threadIdx.x] = sc[threadIdx.x] ? atomicAdd(&cnt[threadIdx.x], sc[threadIdx.x]) : 0;
__syncthreads();
if (i < n) pos[i] = le >= 0 ? sb[le] + local : -1;
}
__global__ void k_offsets(const int* __restrict__ cnt, int G, int align, int* __restrict__ offs,
int* __restrict__ start, int* __restrict__ nrows) {
const int e = threadIdx.x;
if (e >= NL) return;
const int r = e / G;
int incl = 0, pe = 0;
for (int j = r * G; j <= e; ++j) {
pe = (cnt[j] + align - 1) / align * align;
incl += pe;
}
offs[e] = incl;
start[e] = incl - pe;
if (e % G == G - 1) nrows[r] = incl;
}
__global__ void k_rows(const int* __restrict__ ids, const int* __restrict__ ls, const int* __restrict__ pos,
const int* __restrict__ start, int n, int G, int64_t cap, int* __restrict__ rowmap,
int* __restrict__ tor) {
const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n) return;
const int p = pos[i];
if (p < 0) { rowmap[i] = -1; return; }
const int le = ids[i] - ls[0];
const int row = start[le] + p;
rowmap[i] = row;
tor[(int64_t)(le / G) * cap + row] = i / TOPK;
}
__global__ void __launch_bounds__(128) k_gather(const __nv_bfloat16* __restrict__ x, const int* __restrict__ tor,
const int* __restrict__ nrows, int round,
__nv_bfloat16* __restrict__ A) {
const int nr = nrows[round];
for (int row = blockIdx.x; row < nr; row += gridDim.x) {
const uint4* s = reinterpret_cast<const uint4*>(x + (int64_t)tor[row] * H);
uint4* d = reinterpret_cast<uint4*>(A + (int64_t)row * H);
#pragma unroll
for (int j = 0; j < 4; ++j) d[threadIdx.x + 128 * j] = __ldg(s + threadIdx.x + 128 * j);
}
}
__global__ void __launch_bounds__(256) k_swiglu(const __nv_bfloat16* __restrict__ h, const int* __restrict__ offs,
const int* __restrict__ nrows, int round, int G,
const float* __restrict__ gs13, __nv_bfloat16* __restrict__ out) {
const int nr = nrows[round];
const int* of = offs + round * G;
for (int row = blockIdx.x; row < nr; row += gridDim.x) {
int g = 0;
while (g < G - 1 && row >= of[g]) ++g;
const float s = gs13[round * G + g];
const int j = threadIdx.x * 16;
const uint4* gp = reinterpret_cast<const uint4*>(h + (int64_t)row * (2 * I) + j);
const uint4* up = reinterpret_cast<const uint4*>(h + (int64_t)row * (2 * I) + I + j);
uint4 gv[2] = {gp[0], gp[1]}, uv[2] = {up[0], up[1]}, ov[2];
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(gv);
const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(uv);
__nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
for (int q = 0; q < 8; ++q) {
const float2 gf = __bfloat1622float2(g2[q]), uf = __bfloat1622float2(u2[q]);
const float ga = gf.x * s, gb = gf.y * s;
o2[q] = __floats2bfloat162_rn(ga / (1.0f + expf(-ga)) * (uf.x * s), gb / (1.0f + expf(-gb)) * (uf.y * s));
}
uint4* op = reinterpret_cast<uint4*>(out + (int64_t)row * I + j);
op[0] = ov[0];
op[1] = ov[1];
}
}
__global__ void __launch_bounds__(256) k_combine(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ ids,
const int* __restrict__ ls, const float* __restrict__ tw,
const int* __restrict__ rowmap, const float* __restrict__ gs2,
const __nv_bfloat16* __restrict__ norm_w, int T, int round, int G,
int first, int last, float* __restrict__ acc,
__nv_bfloat16* __restrict__ out) {
__shared__ float red[2][8];
const int j = threadIdx.x * 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
float eff[16];
{
const uint4* wp = reinterpret_cast<const uint4*>(norm_w + j);
uint4 wv[2] = {wp[0], wp[1]};
const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(wv);
#pragma unroll
for (int q = 0; q < 16; ++q) eff[q] = 1.0f + __bfloat162float(wb[q]);
}
const int l0 = ls[0];
int par = 0;
for (int t = blockIdx.x; t < T; t += gridDim.x) {
int sl[TOPK], ns = 0;
#pragma unroll
for (int k = 0; k < TOPK; ++k) {
const int le = ids[t * TOPK + k] - l0;
if (le >= 0 && le < NL && le / G == round) sl[ns++] = k;
}
if (ns == 0 && !first && !last) continue;
float a[16];
if (first) {
#pragma unroll
for (int q = 0; q < 16; ++q) a[q] = 0.0f;
} else {
const float4* ap = reinterpret_cast<const float4*>(acc + (int64_t)t * H + j);
#pragma unroll
for (int q = 0; q < 4; ++q) {
const float4 v = ap[q];
a[4 * q] = v.x; a[4 * q + 1] = v.y; a[4 * q + 2] = v.z; a[4 * q + 3] = v.w;
}
}
for (int si = 0; si < ns; ++si) {
const int k = sl[si];
const int le = ids[t * TOPK + k] - l0;
const int row = rowmap[t * TOPK + k];
const float s = gs2[le], w = tw[t * TOPK + k];
const uint4* yp = reinterpret_cast<const uint4*>(Y + (int64_t)row * H + j);
uint4 yv[2] = {yp[0], yp[1]};
const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(yv);
float y[16], ss = 0.0f;
#pragma unroll
for (int q = 0; q < 16; ++q) {
y[q] = __bfloat162float(yb[q]) * s * eff[q];
ss += y[q] * y[q];
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[par][warp] = ss;
__syncthreads();
float tot = 0.0f;
#pragma unroll
for (int q = 0; q < 8; ++q) tot += red[par][q];
par ^= 1;
const float sc = w * rsqrtf(tot / (float)H + 1e-8f);
#pragma unroll
for (int q = 0; q < 16; ++q) a[q] += sc * y[q];
}
if (last) {
uint4 ov[2];
__nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
for (int q = 0; q < 8; ++q) o2[q] = __floats2bfloat162_rn(a[2 * q], a[2 * q + 1]);
uint4* op = reinterpret_cast<uint4*>(out + (int64_t)t * H + j);
op[0] = ov[0];
op[1] = ov[1];
} else {
float4* ap = reinterpret_cast<float4*>(acc + (int64_t)t * H + j);
#pragma unroll
for (int q = 0; q < 4; ++q) ap[q] = make_float4(a[4 * q], a[4 * q + 1], a[4 * q + 2], a[4 * q + 3]);
}
}
}
}
static int pf_grid(int64_t want) {
const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
return (int)std::max<int64_t>(1, std::min<int64_t>(want, (int64_t)sms * 16));
}
void pf_route(torch::Tensor ids, torch::Tensor ls, torch::Tensor cnt, torch::Tensor pos, torch::Tensor offs,
torch::Tensor start, torch::Tensor nrows, torch::Tensor rowmap, torch::Tensor tor, int64_t G,
int64_t align, int64_t cap) {
const at::cuda::CUDAGuard guard(ids.device());
auto stream = at::cuda::getCurrentCUDAStream();
const int n = (int)ids.numel();
if (n == 0) return;
const int nb = (n + 255) / 256;
okc_pf::k_route<<<nb, 256, 0, stream>>>(ids.data_ptr<int>(), ls.data_ptr<int>(), n, cnt.data_ptr<int>(),
pos.data_ptr<int>());
okc_pf::k_offsets<<<1, 32, 0, stream>>>(cnt.data_ptr<int>(), (int)G, (int)align, offs.data_ptr<int>(),
start.data_ptr<int>(), nrows.data_ptr<int>());
okc_pf::k_rows<<<nb, 256, 0, stream>>>(ids.data_ptr<int>(), ls.data_ptr<int>(), pos.data_ptr<int>(),
start.data_ptr<int>(), n, (int)G, cap, rowmap.data_ptr<int>(),
tor.data_ptr<int>());
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pf_gather(torch::Tensor x, torch::Tensor tor, torch::Tensor nrows, int64_t round, torch::Tensor A) {
const at::cuda::CUDAGuard guard(x.device());
okc_pf::k_gather<<<pf_grid(A.size(0)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), tor.data_ptr<int>(), nrows.data_ptr<int>(), (int)round,
reinterpret_cast<__nv_bfloat16*>(A.data_ptr()));
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pf_dequant(torch::Tensor w13, torch::Tensor w2, torch::Tensor rows13, torch::Tensor cnt, int64_t round,
int64_t G, torch::Tensor slab13, torch::Tensor slab2) {
const at::cuda::CUDAGuard guard(w13.device());
dim3 grid(okc_pf::W13_CHUNKS / okc_pf::CPB + okc_pf::W2_CHUNKS / okc_pf::CPB, (unsigned)G);
okc_pf::k_dequant<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
w13.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), rows13.numel() ? rows13.data_ptr<int>() : nullptr,
cnt.data_ptr<int>(), (int)round, (int)G, reinterpret_cast<__nv_bfloat16*>(slab13.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(slab2.data_ptr()));
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pf_swiglu(torch::Tensor h, torch::Tensor offs, torch::Tensor nrows, int64_t round, int64_t G,
torch::Tensor gs13, torch::Tensor out) {
const at::cuda::CUDAGuard guard(h.device());
okc_pf::k_swiglu<<<pf_grid(h.size(0)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()), offs.data_ptr<int>(), nrows.data_ptr<int>(), (int)round,
(int)G, gs13.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pf_combine(torch::Tensor Y, torch::Tensor ids, torch::Tensor ls, torch::Tensor tw, torch::Tensor rowmap,
torch::Tensor gs2, torch::Tensor norm_w, int64_t round, int64_t G, int64_t first, int64_t last,
torch::Tensor acc, torch::Tensor out) {
const at::cuda::CUDAGuard guard(Y.device());
const int T = (int)out.size(0);
if (T == 0) return;
okc_pf::k_combine<<<pf_grid(T), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(Y.data_ptr()), ids.data_ptr<int>(), ls.data_ptr<int>(),
tw.data_ptr<float>(), rowmap.data_ptr<int>(), gs2.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()), T, (int)round, (int)G, (int)first, (int)last,
acc.numel() ? acc.data_ptr<float>() : nullptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
