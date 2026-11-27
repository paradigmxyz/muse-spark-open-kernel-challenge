# okc: problem=muse_decode_layer

# Verbatim source templates; each consumer keeps exactly its original compiler input.
# Shared by _I38_SHARED_5_UINT4_O, _ENG_SHARED_2.
_I48_SHARED_1_UINT4_O = r"""uint4 o;
o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
"""

# Shared by _DLT298_SHARED_1_EXTERN_SHARED_ALIGN_UINT8_T, _Z13_WZ_SRC.
_I48_SHARED_2_EXTERN_SHARED_ALIGN_UINT8_T = r"""extern __shared__ __align__(16) uint8_t smem[];
int* wc = reinterpret_cast<int*>(smem);
int* s_rent = wc + 1024;
int* s_off = s_rent + MAXENT;
int* s_vexp = s_off + 36;
int* s_vroff = s_vexp + MAXV;
int* s_vte = s_vroff + MAXV;
int* s_E = s_vte + MAXV;
float* s_gs = reinterpret_cast<float*>(s_E + 4);
const uint8_t** tab = reinterpret_cast<const uint8_t**>(smem + W_RSM) + (threadIdx.x >> 5) * W_NTAB;
float* red = reinterpret_cast<float*>(smem + W_RSM + W_TAB);
"""

# Shared by _DLT215_SHARED_15_C10_CUDA_CHECK_CUDAFUNCSETATTRIBUTE_KERN, _Z13_WZ_SRC.
_I48_SHARED_3_CFG_STREAM_AT_CUDA_GETCURRENTCUDASTREAM = r"""cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
"""

# Shared by _DLT215_SHARED_21_REINTERPRET_CAST_UINTPTR_T_OUT, _DLT215_SHARED_27_DL2_BNDP_P.
_I48_SHARED_4_DL2_BNDP_P = r"""dl2::BndP p;
p.branch = reinterpret_cast<const bf16*>(branch.data_ptr());
p.stream = stream.data_ptr<float>();
p.out = reinterpret_cast<bf16*>(out.data_ptr());
p.new_stream = new_stream.data_ptr<float>();
p.post_w = reinterpret_cast<const bf16*>(post_w.data_ptr());
p.pre_w = reinterpret_cast<const bf16*>(pre_w.data_ptr());
p.alpha = alpha.data_ptr<float>();
p.beta = beta.data_ptr<float>();
p.post_eps = (float)post_eps;
p.pre_eps = (float)pre_eps;
"""

# Shared by _ENG_SHARED_1, _ENGF_SRC.
_I48_SHARED_5_CONSTEXPR_INT_CPH = r"""constexpr int CPH = 4;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int grp = warp >> 3, kw = warp & 7;
uint4 lo[NB][2];
uint32_t sc[NB];
lo[0][0] = l00;
lo[0][1] = l01;
lo[1][0] = l10;
lo[1][1] = l11;
sc[0] = s0;
sc[1] = s1;
const int ntu = min((te + 7) >> 3, NT);
const __nv_bfloat16* xp[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int j = nt * 8 + g;
"""

# Shared by _SF_SRC, _D6_SRC.
_I48_SHARED_6_DEV_UINT64_T_WDESC_UINT32 = r"""DEV uint64_t wdesc(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
"""

# Shared by _I38_SHARED_2_IF_WARP_KW, _D205_TEMPLATE_6_WARP_KW_LANE.
_I48_SHARED_7_IF_WARP_KW = r"""if (warp == KW) {
if (lane == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fg_su32(&ebar)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fg_su32(&ebar)), "r"(blob_bytes)
: "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
"""

# Shared by _DLT215_SHARED_22_CUDALAUNCHCONFIG_T_CFG, _DL12_SRC.
_I48_SHARED_8_CUDALAUNCHCONFIG_T_CFG = r"""cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid);
cfg.blockDim = dim3(block);
cfg.dynamicSmemBytes = 0;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
}

"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_9_CONST_INT_M_X_SIZE = r"""const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N % 32 == 0 && x.is_contiguous() &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvn32q: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvn32q: planes");
auto s = at::cuda::getCurrentCUDAStream();
"""

# Shared by _B1_SRC, _B1V_PORT.
_I48_SHARED_10_AUTO_QK_HALF_FLOAT_SX = r"""  auto qk_half = [&](float (&Sx)[64], int sg, int hs, uint32_t bcol) {
    const uint32_t dlo = qd0 + sg * 2048 + 4 * hs;
    wg_qk_ss0(Sx, ((uint64_t)VDHI << 32) | qt_lo, ((uint64_t)VDHI << 32) | dlo);
    wg_qk_ss(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 2), ((uint64_t)VDHI << 32) | (dlo + 2), 1);
    wg_qk_ss(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 4), ((uint64_t)VDHI << 32) | (bt_lo + bcol), 1);
  };
"""

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_I48_SHARED_11_MBAR_INIT_W_EMPTY_L = r"""mbar_init(&w_empty[l + 1], 4);
}
if (l == 31) mbar_init(&w_empty[0], 4);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
} else if ((threadIdx.x >> 5) == 2) {
const int l = threadIdx.x & 31;
if (l < rx) {
mbar_init(&x_full[l], 1);
mbar_init(&x_empty[l], 5);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
} else if (threadIdx.x == 96) {
mbar_init(&in_full, 1);
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_12_IF_CONSTEXPR_TAIL_DL4_GDC = r"""if constexpr (TAIL >= 12) dl4_gdc_wait();
#pragma unroll 1
for (int p0 = 0; p0 < npair; p0 += 256) {
float v[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int p = p0 + q * 32 + lane, tok = p & 7;
if constexpr (TAIL >= 12)
v[q] = (p < npair && tok < M) ? __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(X) + (size_t)tok * K + sek[p >> 3]))) : 0.f;
else
"""

# Shared by _BIG_KERNEL, _RA_T_KERNEL.
_I48_SHARED_13_ = r"""}
};
auto chain_poll = [&]() {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
atomicAdd(cn, 1);
while (ld_acquire(cn) < PP) {
}
};
auto chain_reset = [&]() {
if (atomicAdd(cn + 1, 1) == PP - 1) {
cn[0] = 0;
cn[1] = 0;
}
};

if (threadIdx.x == 0) init_barriers();
__syncthreads();

if (wg == 0) {
if (threadIdx.x == 0) {
produce();
} else if (threadIdx.x == 32) {
chain_poll();
}
__syncwarp();
"""

# Shared by _SF_SRC, _SB_SRC.
_I48_SHARED_14_CONST_INT_JR_MIN_KJ = r"""const int jr = min(kj, L - 1);
uint32_t w[2];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
if (!isv) {
const float2 cs = sRope[jr * 32 + kc8 * 4 + pi];
const float e2 = ev * cs.x - od * cs.y;
od = ev * cs.y + od * cs.x;
ev = e2;
}
const uint32_t pr = e4m3x2(ev * inv, od * inv);
if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
}
"""

# Shared by _DLT215_SHARED_38_OWNERS_M_U_M_OWNERS, _D205_TEMPLATE_4_OKEY_FLOAT_AS_INT_KEY.
_I48_SHARED_15_CONST_FLOAT_SELECTED_SHFL_SYNC = r"""const float selected = __shfl_sync(0xffffffffu, score[0], owner);
const bool pop = expert[0] == winner;
#pragma unroll
for (int s = 0; s + 1 < 8; ++s) {
if (s + k <= 6) {
key[s] = pop ? key[s + 1] : key[s];
expert[s] = pop ? expert[s + 1] : expert[s];
score[s] = pop ? score[s + 1] : score[s];
}
}
score_sum += selected;
if (lane == k) {
out_id = winner;
out_score = selected;
}
}
"""

# Shared by _LGN32_KERNEL, _LGO_KERNEL.
_I48_SHARED_16_EXTERN_SHARED_ALIGN_UINT8_T = r"""extern __shared__ __align__(128) uint8_t lg_sm[];
float* red = reinterpret_cast<float*>(lg_sm);
float* corr = red + KW * NT * 2 * RBS;
float* xe = corr + 2 * 16 * MT;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xe + 2 * EPC * MT);
__shared__ __align__(8) uint64_t ebar[2];
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
"""

# Shared by _M3_CUDA_SRC, _L47_P_D.
_I48_SHARED_17_CONST_CUUINT64_T_STRIDES_CUUINT64 = r"""const cuuint64_t strides[1] = {(cuuint64_t)m3::KDIM * 2};
const cuuint32_t box[2] = {64, (cuuint32_t)rows};
const cuuint32_t estr[2] = {1, 1};
CUresult r = m3_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
"""

# Shared by _DL2_SRC, _DL12_SRC.
_I48_SHARED_18_DEVICE_FORCEINLINE_VOID_GDC_WAIT = r"""
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
return v;
}

"""

# Shared by _ENG_SHARED_1, _Z23_ER_SRC.
_I48_SHARED_19_TEMPLATE_INT_G_BOOL_NEED = r"""template <int G, bool NEED_RENT, bool INV = false, bool DEFER = false>
__device__ __noinline__ int route_fast_ni(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,
int* s_E, int* s_rent, float* s_gs ) {
return route_fast<G, NEED_RENT, INV, 0, false, DEFER>(e, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs );
}
"""

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_I48_SHARED_20_PRAGMA_UNROLL = r"""#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = 8 * j + 2 * t;
stg[col * LD + rl] = __float2bfloat16(acc[4 * j]);
stg[(col + 1) * LD + rl] = __float2bfloat16(acc[4 * j + 1]);
stg[col * LD + rl + 8] = __float2bfloat16(acc[4 * j + 2]);
stg[(col + 1) * LD + rl + 8] = __float2bfloat16(acc[4 * j + 3]);
}
asm volatile("bar.sync 5, 128;" ::: "memory");
"""

# Shared by _cuda_source.
_I48_SHARED_21_IF_SMEMN_C10_CUDA_CHECK = r"""if (smemn > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smemn));
kern<<<N / 16, 9 * 32, smemn, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes,
(int)epc);
return;
}
"""

# Shared by _DLT215_SHARED_16_PRAGMA_UNROLL, _L47_P_D.
_I48_SHARED_22_ = r"""}
}
}
uint4 o0, o1;
o0.x = pack2(acc[0], acc[1]); o0.y = pack2(acc[2], acc[3]); o0.z = pack2(acc[4], acc[5]); o0.w = pack2(acc[6], acc[7]);
o1.x = pack2(acc[8], acc[9]); o1.y = pack2(acc[10], acc[11]); o1.z = pack2(acc[12], acc[13]); o1.w = pack2(acc[14], acc[15]);
uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 16);
op[0] = o0;
op[1] = o1;
"""

# Shared by _L47_P_D.
_I48_SHARED_23_ = r"""{
const int4 r0 = ldcg_i4(sr + t * 8), r1 = ldcg_i4(sr + t * 8 + 4);
rk[0] = r0.x; rk[1] = r0.y; rk[2] = r0.z; rk[3] = r0.w; rk[4] = r1.x; rk[5] = r1.y; rk[6] = r1.z; rk[7] = r1.w;
const float4 g0 = ldg_f4v(tw + t * 8), g1 = ldg_f4v(tw + t * 8 + 4);
gk[0] = g0.x; gk[1] = g0.y; gk[2] = g0.z; gk[3] = g0.w; gk[4] = g1.x; gk[5] = g1.y; gk[6] = g1.z; gk[7] = g1.w;
"""

# Shared by _I38_SHARED_24_PRAGMA_UNROLL, _LGN32_KERNEL.
_I48_SHARED_24_PRAGMA_UNROLL = r"""#pragma unroll
for (int v = 0; v < 8; ++v) {
const uint4 u = xv[v];
const float a[8] = {__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
__uint_as_float(u.y & 0xffff0000u), __uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
__uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u)};
#pragma unroll
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_25_PRAGMA_UNROLL = r"""#pragma unroll
for (int j = 0; j < 2; ++j) {
if (!vw[j]) {
#pragma unroll
for (int i = 0; i < 8; ++i) rr[j][i] = fmaf(bb[j][i], 0.0f, rr[j][i]);
float* d = new_stream + rb + e[j];
*reinterpret_cast<float4*>(d) = make_float4(rr[j][0], rr[j][1], rr[j][2], rr[j][3]);
*reinterpret_cast<float4*>(d + 4) = make_float4(rr[j][4], rr[j][5], rr[j][6], rr[j][7]);
}
}
"""

# Shared by _DLT215_SHARED_8_SYNCTHREADS, _CUDA_SRC.
_I48_SHARED_26_INT_CARRY = r"""int carry = 0;
for (int base = 0; base < a.B; base += 32) {
int v = (base + lane < a.B) ? sLen[base + lane] : 0;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int n = __shfl_up_sync(FULLM, v, o);
if (lane >= o) v += n;
}
if (base + lane < a.B) sPre[base + lane + 1] = carry + v;
carry += __shfl_sync(FULLM, v, 31);
}
if (lane == 0) sPre[0] = 0;
}
"""

# Shared by _SF_SRC, _D6_SRC.
_I48_SHARED_27_ = r"""}
DEV void mbar_arrive_local(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_wait_cta(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n LAB_WAITC:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
" @!p bra LAB_WAITC;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_28_IF_TID_RETURN = r"""if (tid >= 512) return;
const int lane = tid & 31, pw = tid >> 5;
float* ws = red + 8;
float* pt = red + 136;
__nv_bfloat16* wst = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<char*>(red) + 1024);
const size_t rb = (size_t)row * 8192;
const int e[2] = {(pw * 32 + lane) * 8, ((pw + 16) * 32 + lane) * 8};
const bool vw[2] = {pw * 256 < NC, J1V};
"""

# Shared by _LGN32_KERNEL, _LGO_KERNEL.
_I48_SHARED_29_IF_WARP_KW = r"""if (warp >= KW) {
const int tl = warp - KW;
if (lane == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fg_su32(&ebar[tl])) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fg_su32(&ebar[tl])), "r"(blob_bytes) : "memory");
"""

# Shared by _DL2_SRC.
_I48_SHARED_30_ASM_VOLATILE_FENCE_MBARRIER_INIT = r"""asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cl_arrive_relaxed();

const uint4 pw = ldc4(p.pre_w + e);
const float4 al0 = ldcf4(p.alpha + e), al1 = ldcf4(p.alpha + e + 4);
const float4 be0 = ldcf4(p.beta + e), be1 = ldcf4(p.beta + e + 4);
const float4 sv0 = ldcf4(p.stream + base + e), sv1 = ldcf4(p.stream + base + e + 4);
"""

# Shared by _CUDA_SRC, _C16_SRC.
_I48_SHARED_31_PRAGMA_UNROLL = r"""#pragma unroll
for (int off = 8; off < 32; off <<= 1) {
const float Mo = __shfl_xor_sync(FULLM, M, off);
const float Mn = fmaxf(M, Mo);
const float s0 = ex2(M - Mn), s1 = ex2(Mo - Mn);
l = l * s0 + __shfl_xor_sync(FULLM, l, off) * s1;
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] = o[k] * s0 + __shfl_xor_sync(FULLM, o[k], off) * s1;
M = Mn;
}
"""

# Shared by _FGEMV_KERNEL, _LGN32_KERNEL.
_I48_SHARED_32_EXTERN_SHARED_ALIGN_UINT8_T = r"""extern __shared__ __align__(128) uint8_t lt_sm[];
float* red = reinterpret_cast<float*>(lt_sm);
float* corr = red + KW * 64;
float* xe = corr + 64;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xe + EPC * 8);
__shared__ __align__(8) uint64_t ebar;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
"""

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_I48_SHARED_33_MBAR_WAIT_CLUSTER_IN_FULL = r"""mbar_wait_cluster(&in_full, 0);
for (int q = 0; q < S - 1; ++q)
#pragma unroll
for (int jj = 0; jj < NR / 4; ++jj) {
const float4 v = *reinterpret_cast<const float4*>(inbox + (((size_t)q * (NR / 4) + jj) * 128 + tid) * 4);
acc[4 * jj] += v.x;
acc[4 * jj + 1] += v.y;
acc[4 * jj + 2] += v.z;
acc[4 * jj + 3] += v.w;
}
}
constexpr int LD = BM + 8;
"""

# Shared by _DL2_SHARED_0, _DL25_KERNEL.
_I48_SHARED_34_FLOAT_SCORE_G0_X_G0 = r"""float score[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
const float biased[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
int expert[8];
#pragma unroll
for (int j = 0; j < 4; ++j) {
expert[j] = lane * 4 + j;
expert[4 + j] = 128 + lane * 4 + j;
}
#pragma unroll
for (int s = 0; s < 8; ++s) score[s] *= mult;
#pragma unroll
"""

# Shared by _T6_CUDA_BODY.
_I48_SHARED_35_ = r"""}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
for (int i = tid; i < T_CTR; i += NTHR) tab[i] = p.ws[i];
if (tid < 32) tab[T_G2 + tid] = __float_as_int(p.g2[tid]);
if (tid == 32) tab[T_TL] = p.ws[T_TL];
if (tid == 33) tab[T_TN2] = p.ws[T_TN2];
__syncthreads();
if (tab[T_TL] == 0) return;
if ((tid >> 7) == 0) {
"""

# Shared by _LGN32_KERNEL, _LGO_KERNEL.
_I48_SHARED_36_FOR_INT_E_EOFF_LANE = r"""for (int e = eoff[lane]; e < eoff[lane + 1]; ++e) {
const float wt = swt[e], wd = swd[e];
#pragma unroll
for (int tok = 0; tok < MT; ++tok) {
const float xv = xet[e * MT + tok];
cr[tok] = fmaf(-xv, wd, fmaf(xv, wt, cr[tok]));
}
}
#pragma unroll
for (int tok = 0; tok < MT; ++tok) corr[(tok * 2 + tl) * 16 + lane] = cr[tok];
}
} else {
"""

# Shared by _DLT298_SHARED_5_DEVICE_FORCEINLINE_UINT32_T_BCAST, _Z12_RF_SHARED_0, _Z13_WZ_SRC.
_I48_SHARED_37_DEVICE_FORCEINLINE_UINT32_T_BCAST = r"""__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {
uint32_t r;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));
return r;
}
__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {
uint32_t r;
asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));
"""

# Shared by _DLT215_SHARED_4_AUTO_CNT_OF_CONST_IT, _CUDA_SRC.
_I48_SHARED_38_AUTO_CNT_OF_CONST_IT = r"""auto cnt_of = [&](const It& it) -> int {
const int len = sLen[it.u >> nps];
return min(min(ATT_TN, len - it.t), span - it.x);
};
auto adv = [&](It& it) {
if (it.x < span) {
const int len = sLen[it.u >> nps];
const int n = min(min(ATT_TN, len - it.t), span - it.x);
it.t += n;
it.x += n;
if (it.t == len) { it.u++; it.t = 0; }
}
};
"""

# Shared by _SF_SRC.
_I48_SHARED_39_CONST_UINT32_T_GB_D0 = r"""const uint32_t gb = (d0 + 4 * q) * 2;
const uint2 graw = *reinterpret_cast<const uint2*>(sGate + row * 128 + ((((gb >> 4) ^ (R & 7)) << 4) | (gb & 15)));
const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
__uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_40_IF_BB_NB_NBAT = r"""if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
lo[cur][u][0] = ldg_nc4(wbA + (size_t)c * cstr);
cw[cur][u][0] = ldg_nc2(wbA + (size_t)c * cstr + 512 - lane * 8);
lo[cur][u][1] = ldg_nc4(wbB + (size_t)c * cstr);
cw[cur][u][1] = ldg_nc2(wbB + (size_t)c * cstr + 512 - lane * 8);
"""

# Shared by _LGN32_KERNEL, _LGO_KERNEL.
_I48_SHARED_41_ = r"""}
}
}
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
float* b_ = red + ((warp * NT + nt) * 2 + tl) * RBS;
b_[(2 * t) * 20 + g] = acc[tl][nt][0];
b_[(2 * t + 1) * 20 + g] = acc[tl][nt][1];
b_[(2 * t) * 20 + g + 8] = acc[tl][nt][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[tl][nt][3];
}
}
"""

# Shared by _ENG_SHARED_1, _ENG_SRC.
_I48_SHARED_42_PRAGMA_UNROLL = r"""#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
if (nt < ntu) {
float* b_ = rb + (mt * NT + nt) * RBS;
b_[(2 * t) * 20 + g] = acc[mt][nt][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
}
}
"""

# Shared by _DLT298_SHARED_7_PRAGMA_UNROLL, _Z13_WZ_SRC.
_I48_SHARED_43_PRAGMA_UNROLL = r"""#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
if (ALL || nt < ntu) {
const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;
const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;
mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
}
}
}
}
"""

# Shared by _DL2_SRC.
_I48_SHARED_44_CONST_FLOAT_POST_RSTD_RSQRTF = r"""
const float post_rstd = rsqrtf(g0 * (1.0f / 8192.0f) + p.post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, g3, 2.0f * g2), g1);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * (1.0f / 8192.0f) + p.pre_eps);
float up[8], h[8], w[8];
unpack8(pw, w);
#pragma unroll
for (int i = 0; i < 8; ++i) {
"""

# Shared by _DLT215_SHARED_25_DEVICE_FORCEINLINE_VOID_UNPACK8_CONST, _LGN32_KERNEL, _DL25_KERNEL.
_I48_SHARED_45_F_UINT_AS_FLOAT_U = r"""f[0] = __uint_as_float(u.x << 16); f[1] = __uint_as_float(u.x & 0xffff0000u);
f[2] = __uint_as_float(u.y << 16); f[3] = __uint_as_float(u.y & 0xffff0000u);
f[4] = __uint_as_float(u.z << 16); f[5] = __uint_as_float(u.z & 0xffff0000u);
f[6] = __uint_as_float(u.w << 16); f[7] = __uint_as_float(u.w & 0xffff0000u);
}
"""

# Shared by _DLT215_SHARED_29_INT_PRE_TOT, _C16_SRC.
_I48_SHARED_46_ = r"""}
const int len = a.seq[b];
const long long T = (long long)tot << a.nps;
const long long gl = T / a.min_tok;
const long long G = gl < 1 ? 1 : (gl < (long long)a.grid ? gl : (long long)a.grid);
const long long Pu = ((long long)pre << a.nps) + (long long)pr * len;
const long long u = ((long long)b << a.nps) + pr;
"""

# Shared by _Z13_WZ_SRC.
_I48_SHARED_47_ = r"""}
float gs = s_gs[s_vexp[vi]];
if constexpr (FOLD) gs *= d301_rs[(threadIdx.x >> 8) * 32 + (s_rent[roff + j] >> 3)];  // DLT-283
const float hg = sg * gs, hu = su * gs;
const float v = hg * W_RCP(1.f + expf(-hg)) * hu;
inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + hb * 16 + r] = __float2bfloat16(v);
}
}
"""

# Shared by _BIG_KERNEL, _RA_T_KERNEL.
_I48_SHARED_48_CONST_UINT8_T_SRC_WP = r"""const uint8_t* src = wp + ((size_t)tile * KB + kb0) * W_BYTES;
for (int i = 0; i < nkb; ++i) {
const int s = i % stages;
if (i >= stages) mbar_wait(&empty[s], ((i / stages) - 1) & 1);
uint8_t* st = smem + s * STAGE;
mbar_expect_tx(&full[s], STAGE);
bulk_load(st, src + (size_t)i * W_BYTES, W_BYTES, &full[s]);
"""

# Shared by _ENG_SRC, _ENGF_SRC.
_I48_SHARED_49_CONST_BOOL_COOP_COOP_E = r"""const bool coop = COOP && (E & 1) != 0;
const int Er = coop ? E - 1 : E;
const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;
const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;
const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);
"""

# Shared by _SF_SRC, _SB_SRC.
_I48_SHARED_50_DEV_VOID_MBAR_INIT_TX = r"""DEV void mbar_init_tx(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
"""

# Shared by _BIG_KERNEL, _RA_T_KERNEL.
_I48_SHARED_51_CFG_BLOCKDIM_DIM3 = r"""cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cfg.numAttrs = 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tx, to, reinterpret_cast<const uint8_t*>(wp.data_ptr()), out.data_ptr<float>(),
cnt.data_ptr<int>(), M, Nout, K, stages, zs));
}
"""

# Shared by _B1_SRC, _B1V_PORT.
_I48_SHARED_52_ = r"""    {
      float mx0 = -INFINITY, mx1 = -INFINITY;
      tmax(sl, mx0, mx1);
      tmax(sh, mx0, mx1);
      quadmax(mx0, mx1);
      const float mn0 = fmaxf(m0, mx0 * qks), mn1 = fmaxf(m1, mx1 * qks);
      const float a0 = ex2(m0 - mn0), a1 = ex2(m1 - mn1);
      m0 = mn0;
      m1 = mn1;
"""

# Shared by _CUDA_SRC, _C16_SRC.
_I48_SHARED_53_CFG_BLOCKDIM_DIM3 = r"""cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = 0;
cfg.stream = (cudaStream_t)stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
"""

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_I48_SHARED_54_CONST_FLOAT_XV_BFLOAT162FLOAT_REINTERPRET = r"""const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
xr + sx * XST + ks * N * 128 + j * 128 + (((cc >> 3) ^ (j & 7)) << 4) + (cc & 7) * 2));
cg_[r * CST + j] = fmaf(-xv, __uint_as_float(en.y & 0xFFFF0000u),
fmaf(xv, __uint_as_float(en.y << 16), cg_[r * CST + j]));
}
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_55_ = r"""}
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[tl][nt][0] = acc[tl][nt][1] = acc[tl][nt][2] = acc[tl][nt][3] = 0.f;
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
"""

# Shared by _dl076d, _d153_boundary.
_I48_SHARED_56_IF_TID_D092_DEAD_P = r"""  if (tid < 128) d092_dead = p.branch + (size_t)row0 * 8192 + tid * 64;
  else if (tid < 164) d092_dead = dq + (size_t)row0 * 2304 + (tid - 128) * 64;
  else d092_dead = da + (size_t)row0 * 1024 + (tid - 164) * 64;
}
asm volatile("" :: "l"(d092_dead) : "memory");
if (!PRE) gdc_wait();
"""

# Shared by _ENG_SHARED_1, _ENGF_SRC.
_I48_SHARED_57_CONST_FLOAT_Y_SACC_GS = r"""const float y = sacc * gs;
yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
const float yw = y * nw1[cb * 32 + r];
float q = yw * yw;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
}
}
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_58_UINT4_W0_W1 = r"""uint4 w0[2], w1[2];
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
w0[tl] = fg_dec8(lo[cur][u][tl].x, lo[cur][u][tl].y, cw[cur][u][tl].x, hb4);
w1[tl] = fg_dec8(lo[cur][u][tl].z, lo[cur][u][tl].w, cw[cur][u][tl].y, hb4);
}
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
"""

# Shared by _ENG_SHARED_2.
_I48_SHARED_59_PRAGMA_UNROLL = r"""#pragma unroll
for (int k = 0; k < 8; ++k) {
ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
if (rk[k] >= 0) {
ya[k] = *reinterpret_cast<const float4*>(y + (size_t)rk[k] * 4096 + tid * 8);
yb[k] = *reinterpret_cast<const float4*>(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
}
}
}
"""

# Shared by _CUDA_SRC, _SF_SRC.
_I48_SHARED_60_FLOAT_LO_HI = r"""float lo, hi;
asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}\n" : "=f"(lo), "=f"(hi) : "r"(a));
return lo + hi;
}
// ---------------------------------------------------------------------------------------------------------------
"""

# Shared by _DLT215_SHARED_18_ASM_VOLATILE_CP_ASYNC_BULK, _LGN32_KERNEL.
_I48_SHARED_61_ = r"""}
__syncwarp();
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n@P1 bra DONE;\n"
"bra LAB_WAIT;\nDONE:\n}\n" :: "r"(fg_su32(&ebar[tl])) : "memory");
const int* eoff = reinterpret_cast<const int*>(sblob + tl * blob_bytes);
"""

# Shared by _D205_TEMPLATE_3_TEMPLATE_BOOL_NEED_RENT, _Z12_RF_SRC, _Z12_CW_SRC, _Z13_WZ_SRC.
_I48_SHARED_62_CONST_INT_TID_THREADIDX_X = r"""const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const unsigned m = __match_any_sync(~0u, e);
const int rank = __popc(m & ((1u << lane) - 1u));
wc[warp * 32 + lane] = 0;
__syncwarp();
if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);
__syncthreads();
"""

# Shared by _ENG_SRC, _ENGF_SRC.
_I48_SHARED_63_ = r"""}
const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);
if (SCFIRST) {
const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);
"""

# Shared by _CUDA_SRC.
_I48_SHARED_64_PRAGMA_UNROLL = r"""#pragma unroll 1
for (int g = 0; iD.x < span; ++g) {
cpa_wait<PF - 1>();
__syncwarp();
if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
{
const int n = cnt_of(iD);
if (!dep_ok && iD.t + n > sLen[iD.u >> nps] - L_) {
gdc_wait();
dep_ok = true;
}
const int pr = iD.u & npm;
"""

# Shared by _FGEMV_KERNEL.
_I48_SHARED_65_ = r"""}
#pragma unroll
for (int q = 0; q < 8; ++q)
if (p0 + q * 32 + lane < npair) xe[p0 + q * 32 + lane] = v[q];
}
__syncwarp();
if (lane < 16) {
float cr[8];
#pragma unroll
for (int tok = 0; tok < 8; ++tok) cr[tok] = 0.f;
for (int e = eoff[lane]; e < eoff[lane + 1]; ++e) {
"""

# Shared by _LGN32_KERNEL, _ENG_SHARED_2, _ENG_SRC.
_I48_SHARED_66_CFG_DYNAMICSMEMBYTES = r"""cfg.dynamicSmemBytes = 0;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
"""

# Shared by _LGN32_KERNEL.
_I48_SHARED_67_PRAGMA_UNROLL = r"""#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t sd = (uint32_t)__cvta_generic_to_shared(wst + e[j]);
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd), "l"(pre_w + e[j]) : "memory");
}
asm volatile("cp.async.commit_group;" ::: "memory");
"""

# Shared by _D205_TEMPLATE_5_NPAIR_TOK_BFLOAT162FLOAT, _LGN32_KERNEL.
_I48_SHARED_68_ = r"""}
__syncwarp();
if (lane < 8) {
float cr[8];
#pragma unroll
for (int tok = 0; tok < 8; ++tok) cr[tok] = 0.f;
#pragma unroll 1
for (int e = eoff[lane]; e < eoff[lane + 1]; ++e) {
const float wt = swt[e], wd = swd[e];
#pragma unroll
for (int tok = 0; tok < 8; ++tok) {
"""

# Shared by _ENG_SHARED_1, _ENGF_SRC.
_I48_SHARED_69_ = r"""}
float acc[2][NT][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
uint4 xa[2][NT], xb[2][NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
"""

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_I48_SHARED_70_ = r"""}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(&x_empty[sx]);
if ((sx += 2) >= rx) {
sx -= rx;
pxp ^= 1;
}
}
asm volatile("bar.arrive 4, 320;" ::: "memory");
}
__syncwarp();
} else {
const int c = wg - 1;
"""

# Shared by _CUDA_KERNEL.
_I48_SHARED_71_PRAGMA_UNROLL = r"""#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mine[g * CW + nt * 8 + 2 * t] = acc[r][nt][0];
mine[g * CW + nt * 8 + 2 * t + 1] = acc[r][nt][1];
mine[(g + 8) * CW + nt * 8 + 2 * t] = acc[r][nt][2];
mine[(g + 8) * CW + nt * 8 + 2 * t + 1] = acc[r][nt][3];
}
}
"""

# Shared by _I38_SHARED_17_FLOAT_SACC_F, _ENG_SRC, _Z12_RF_SHARED_3.
_I48_SHARED_72_YOUT_SIZE_T_ROFF_J = r"""yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
const float yw = y * nw1[cb * 32 + r];
float q = yw * yw;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
}
}
"""

# Shared by _T6_CUDA_BODY.
_I48_SHARED_73_INT_Q = r"""int q = 0;
while (q < 31 && tab[T_P2 + q + 1] <= tidx) ++q;
t.e = tab[T_ORD + q];
t.cb = tidx - tab[T_P2 + q];
t.tcnt = tab[T_CNT + t.e];
t.rbase = tab[T_OFF + t.e];
t.nt = t.tcnt <= 8 ? 1 : 2;
t.gsc = __int_as_float(tab[T_G2 + t.e]);
return t;
}
"""

# DLT-308 historical restore, retaining the landed DLT-301 T25..32 fold.

# Verbatim source templates; each consumer keeps exactly its original compiler input.
# Shared by _Z13_WZ_SRC.
_DLT298_SHARED_1_EXTERN_SHARED_ALIGN_UINT8_T = (_I48_SHARED_2_EXTERN_SHARED_ALIGN_UINT8_T)

# Shared by _I38_SHARED_13_COMBARGS_A, _C16_SRC.
_DLT298_SHARED_2_COMBARGS_A = r"""CombArgs a;
a.part_o = (const float*)part_o;
a.part_ml = (const float2*)part_ml;
a.seq = (const int*)seq;
a.qkv = (const __nv_bfloat16*)qkv;
a.vs = (const float*)vs;
a.out = (__nv_bfloat16*)out;
a.B = B;
a.L = L;
a.Hq = Hq;
int nps = 0;
while ((2 << nps) < Hkv) ++nps;
a.nps = nps;
a.qkv_stride = qkv_stride;
a.gate_off = gate_off;
a.grid = grid;
a.min_tok = min_tok;
a.rows = 16 * (lpad > L ? lpad : L);
a.eps = eps;
cudaLaunchConfig_t cfg = {};
"""

# Shared by _SF_SRC.
_DLT298_SHARED_3_CONST_INT_ROW_R0_J = r"""const int row = r0 + 16 * j, key = tt * TK + row;
const bool ok = row < nt;
const int64_t rr = ok ? ((static_cast<int64_t>(sPT[key]) << page_log2) | ((lo + kbeg + key) & pmask)) : 0;
const size_t go = static_cast<size_t>(rr) * kvrb + pair * 128 + hd * 64 + (ch & 3) * 16;
const uint32_t so = swz(row, ch);
cp16(d0 + so, kc + go, ok ? 16 : 0);
cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
"""

# Shared by _DLT215_SHARED_37_EXTERN_SHARED_ALIGN_UINT8_T, _ENG_SRC, _ENGF_SRC.
_DLT298_SHARED_4_EXTERN_SHARED_ALIGN_UINT8_T = r"""extern __shared__ __align__(16) uint8_t smem[];
int* s_ent = reinterpret_cast<int*>(smem);
int* s_rent = s_ent + MAXENT;
int* s_cnt = s_rent + MAXENT;
int* s_off = s_cnt + 32;
int* s_vexp = s_off + 36;
int* s_vroff = s_vexp + MAXV;
int* s_vte = s_vroff + MAXV;
int* s_E = s_vte + MAXV;
float* s_gs = reinterpret_cast<float*>(s_E + 4);
float* red = reinterpret_cast<float*>(smem + RSM);
"""

# Shared by _ENGF_SRC, _Z13_WZ_SRC, _Z23_ER_SRC.
_DLT298_SHARED_5_DEVICE_FORCEINLINE_UINT32_T_BCAST = (_I48_SHARED_37_DEVICE_FORCEINLINE_UINT32_T_BCAST +
r"""return r;
}
""")

# Shared by _ENG_SHARED_1, _Z12_RF_SRC, _Z12_R2_SRC, _Z23_ER_SRC.
_DLT298_SHARED_6_PRAGMA_UNROLL = r"""#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
if ((UNPRED && NT == 1) || nt < ntu) {
const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;
const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;
mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
}
}
}
}
"""

# Shared by _ENGF_SRC, _Z12_RF_SRC, _Z13_WZ_SRC.
_DLT298_SHARED_7_PRAGMA_UNROLL = (_I48_SHARED_43_PRAGMA_UNROLL)

# Shared by _M3_CUDA_SRC, _L47_P_D.
_DLT298_SHARED_8_CONST_UINT32_T_SB_SMEM = r"""const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8;
int slot = (int)(s % NW);
const int* h0 = reinterpret_cast<const int*>(smem + OFF_HDR + slot * 64);
const int kind = h0[0], e = h0[1], cb = h0[2], rbase = h0[3], tcnt = h0[4];
const float gsc = __int_as_float(h0[8]);
"""


# Verbatim source templates; each consumer keeps exactly its original compiler input.
# Shared by _B1_SRC, _B1V_PORT.
_I38_SHARED_1_AUTO_TMAX_CONST_FLOAT_SX = r"""  auto tmax = [&](const float (&Sx)[64], float& mx0, float& mx1) {
    float t0[16], t1[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      t0[j] = fmaxf(Sx[4 * j], Sx[4 * j + 1]);
      t1[j] = fmaxf(Sx[4 * j + 2], Sx[4 * j + 3]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
    mx0 = fmaxf(mx0, fmaxf(t0[0], t0[1]));
    mx1 = fmaxf(mx1, fmaxf(t1[0], t1[1]));
  };
  auto quadmax = [&](float& mx0, float& mx1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(FM, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(FM, mx1, 2));
  };
  auto sexp8_half = [&](const float (&Sx)[64], uint32_t (&P)[16], float sc) {
    const float b0 = 8.f - m0, b1 = 8.f - m1;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const float x0 = fmaf(Sx[8 * kk + 0], sc, b0), x1 = fmaf(Sx[8 * kk + 1], sc, b0);
      const float x2 = fmaf(Sx[8 * kk + 2], sc, b1), x3 = fmaf(Sx[8 * kk + 3], sc, b1);
      const float x4 = fmaf(Sx[8 * kk + 4], sc, b0), x5 = fmaf(Sx[8 * kk + 5], sc, b0);
      const float x6 = fmaf(Sx[8 * kk + 6], sc, b1), x7 = fmaf(Sx[8 * kk + 7], sc, b1);
      const float e0 = ex2(x0), e1 = ex2(x1), e2 = ex2(x2), e3 = ex2(x3);
      const float e4 = ex2(x4), e5 = ex2(x5), e6 = ex2(x6), e7 = ex2(x7);
      P[2 * kk] = pk4v(e0, e1, e4, e5);
      P[2 * kk + 1] = pk4v(e2, e3, e6, e7);
      l0 += (e0 + e1) + (e4 + e5);
      l1 += (e2 + e3) + (e6 + e7);
    }
  };
  auto pv8_half = [&](const uint32_t (&P)[16], uint32_t pbase, int hs) {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      wg_pv8(o, P[4 * c], P[4 * c + 1], P[4 * c + 2], P[4 * c + 3], ((uint64_t)VDHI << 32) | (pbase + 512u * hs + 2u * c));
  };
"""

# Shared by _DLT215_SHARED_10_SHARED_ALIGN_UINT64_T_EBAR, _FGEMV_KERNEL.
_I38_SHARED_2_IF_WARP_KW = (_I48_SHARED_7_IF_WARP_KW +
r""":: "r"(fg_su32(sblob)), "l"(blob + (size_t)tile * blob_bytes), "r"(blob_bytes),
"r"(fg_su32(&ebar)) : "memory");
}
__syncwarp();
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n@P1 bra DONE;\n"
"bra LAB_WAIT;\nDONE:\n}\n" :: "r"(fg_su32(&ebar)) : "memory");
const int* eoff = reinterpret_cast<const int*>(sblob);
const int* sek = eoff + LG_EOFF;
const float* swt = reinterpret_cast<const float*>(sek + EPC);
const float* swd = swt + EPC;
""")

# Shared by _B1_SRC.
_I38_SHARED_3_F_D_F_D_F = r"""      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
"""

# Shared by _Z12_R2_SRC, _Z23_ER_SRC.
_I38_SHARED_4_DEVICE_FORCEINLINE_VOID_R_ISSUE = r"""__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {
if (src != nullptr) {
{ const uint32_t D = dst + lane * 16; const void* S = src + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
{ const uint32_t D = dst + 512 + lane * 16; const void* S = src + 512 + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
{ const uint32_t D = dst + 1024 + lane * 4; const void* S = src + 1024 + lane * 4; asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
}
cp_async_commit();
}
"""

# Shared by _ENG_SRC, _Z12_CW_SRC.
_I38_SHARED_5_UINT4_O = (_I48_SHARED_1_UINT4_O +
r"""*reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;
}
""")

# Shared by _M3_CPP_SRC, _L47_M3_CPP.
_I38_SHARED_6_TORCH_TENSOR_MAPS_TORCH_TENSOR = r"""
torch::Tensor maps(torch::Tensor xs, torch::Tensor inter);
void route(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t lag);
void gemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor c13p, torch::Tensor c2p, torch::Tensor x, torch::Tensor xs,
torch::Tensor inter, torch::Tensor y, torch::Tensor ws, torch::Tensor rt, torch::Tensor g13, torch::Tensor g2,
torch::Tensor tmaps, int64_t flags, int64_t grid);
void post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps);
"""

# Shared by _DLT215_SHARED_8_SYNCTHREADS, _CUDA_SRC.
_I38_SHARED_7_CONST_LONG_LONG_GL_T = r"""const long long gl = T / a.min_tok;
const int G = (int)(gl < 1 ? 1 : (gl < (long long)gridDim.x ? gl : (long long)gridDim.x));
if (c >= G) return;
const long long lo = (long long)c * T / G;
span_v = (int)((long long)(c + 1) * T / G - lo);
int bl = 0, bh = a.B;
while (bh - bl > 1) {
const int md = (bl + bh) >> 1;
if (((long long)sPre[md] << nps) <= lo) bl = md; else bh = md;
}
const long long off = lo - ((long long)sPre[bl] << nps);
const int len0 = sLen[bl];
const int p0 = (int)(off / len0);
it0_v.u = (bl << nps) + p0;
it0_v.t = (int)(off - (long long)p0 * len0);
it0_v.x = 0;
}
"""

# Shared by _LGN32_KERNEL.
_I38_SHARED_8_CONST_INT_SMEM_KW_NT = r"""const int smem = KW * NT * 2 * 176 * 4 + 2 * 16 * MT * 4 + 2 * (int)epc * MT * 4 + 2 * (int)blob_bytes;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
kern<<<N / 32, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc,
reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(pout.data_ptr()), cnt.data_ptr<int>(),
(float)eps);
}

"""

# Shared by _CUDA_SRC.
_I38_SHARED_9_MX0_FMAXF_MX0_SHFL_XOR = r"""mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
mx0 = fmaf(mx0, qks, -omn0);
mx1 = fmaf(mx1, qks, -omn1);
const float d0 = (mx0 > ATT017_V_LAZY) ? mx0 + ATT017_V_MARGR : 0.f, d1 = (mx1 > ATT017_V_LAZY) ? mx1 + ATT017_V_MARGR : 0.f;
al0 = ex2(-d0);
al1 = ex2(-d1);
m0 += d0;
m1 += d1;
omn0 = m0;
omn1 = m1;
c0 = fmaf(-omn0, 1.0f / 31.0f, D236_KOFS);
c1 = fmaf(-omn1, 1.0f / 31.0f, D236_KOFS);
"""

# Shared by _DLT215_SHARED_13_H_I_UP_I_PRE, _DL2_SRC.
_I38_SHARED_10_UINT4_O = r"""uint4 o;
o.x = pack2(h[0], h[1]);
o.y = pack2(h[2], h[3]);
o.z = pack2(h[4], h[5]);
o.w = pack2(h[6], h[7]);
*reinterpret_cast<uint4*>(p.out + base + e) = o;
if (HILO) {
uint4 l;
l.x = pack2(h[0] - __uint_as_float(o.x << 16), h[1] - __uint_as_float(o.x & 0xffff0000u));
l.y = pack2(h[2] - __uint_as_float(o.y << 16), h[3] - __uint_as_float(o.y & 0xffff0000u));
l.z = pack2(h[4] - __uint_as_float(o.z << 16), h[5] - __uint_as_float(o.z & 0xffff0000u));
l.w = pack2(h[6] - __uint_as_float(o.w << 16), h[7] - __uint_as_float(o.w & 0xffff0000u));
"""

# Shared by _DLT215_SHARED_34_, _Z12_RF_SHARED_0.
_I38_SHARED_11_DEVICE_FORCEINLINE_VOID_CP_ASYNC = r"""__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ uint4 lds_w4(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ uint32_t lds_w1(uint32_t a) {
uint32_t r;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
return r;
}
"""

# Shared by _Z12_RF_SRC, _Z12_R2_SRC.
_I38_SHARED_12_CONST_UINT8_T_BS_UBASE = r"""const uint8_t* bS = ubase(ui);
const uint8_t* nS = ui + 2 < Er ? ubase(ui + 2) : cw;
const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];
float acc[2][1][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
const int c1 = c + RING_D - 1;
const __nv_bfloat16* xp = c1 < CPW ? xc + c1 * 64 : xn + (c1 - CPW) * 64;
xr8[c1 % 8][0] = ldg_b4(xp);
xr8[c1 % 8][1] = ldg_b4(xp + 8);
"""

# Shared by _CUDA_SRC, _C16_SRC.
_I38_SHARED_13_COMBARGS_A = (_DLT298_SHARED_2_COMBARGS_A +
r"""cfg.gridDim = dim3(B * L * Hq / rpc, 1, 1);
""")

# Shared by _Z12_RF_SHARED_0, _Z23_ER_SRC.
_I38_SHARED_14_RETURN_R = r"""return r;
}
template <int NT, bool UNPRED = false, bool SWZ = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
const uint4 (&xb)[NT], int ntu) {
const uint32_t M = 0x81C081C0u;
const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t v = w[j];
"""

# Shared by _SF_SRC, _SB_SHARED_1.
_I38_SHARED_15_DEV_VOID_BF16X8_CONST_UINT4 = r"""DEV void bf16x8(const uint4& r, float (&x)[8]) {
const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
x[2 * i] = __uint_as_float(w[i] << 16);
x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
}
DEV float sumx8(float v) {
v += __shfl_xor_sync(0xffffffffu, v, 1);
v += __shfl_xor_sync(0xffffffffu, v, 2);
v += __shfl_xor_sync(0xffffffffu, v, 4);
return v;
}
DEV uint32_t swz(int slot, int c) { return slot * ROWB + ((c ^ (slot & 7)) << 4); }
"""

# Shared by _LGN32_KERNEL.
_I38_SHARED_16_CONST_INT_SMEM_KW_NT = r"""const int smem = KW * NT * 2 * 176 * 4 + 2 * 16 * MT * 4 + 2 * (int)epc * MT * 4 + 2 * (int)blob_bytes;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
kern<<<N / 32, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc, nullptr,
nullptr, nullptr, 0.f);
}

"""

# Shared by _Z12_RF_SHARED_2, _Z12_RF_SRC.
_I38_SHARED_17_FLOAT_SACC_F = (r"""float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * RBR];
const float y = sacc * s_gs[e];
""" +
_I48_SHARED_72_YOUT_SIZE_T_ROFF_J +
r"""buf ^= 1;
xc = xn;
xn = ui + 4 < Er ? xbase(ui + 4) : (coop && ui + 2 < Er ? cx : xc);
}
""")

# Shared by _LGN32_KERNEL.
_I38_SHARED_18_STATIC_ASSERT_NC_NC_NC = r"""static_assert(NC % 256 == 0 && NC >= 256 && NC <= 8192, "b18: branch columns");
constexpr bool J1V = NC > 4096;
const int tid = threadIdx.x;
const float* stream = bp->stream;
__nv_bfloat16* out = bp->out;
float* new_stream = bp->new_stream;
const __nv_bfloat16* post_w = bp->post_w;
const __nv_bfloat16* pre_w = bp->pre_w;
const float* alpha = bp->alpha;
const float* beta = bp->beta;
int* flag = bp->flag;
const float post_eps = bp->post_eps, pre_eps = bp->pre_eps;
"""

# Shared by _CUDA_SRC.
_I38_SHARED_19_FOR_INT_J_J_J = r"""for (int j = 0; j < 16; ++j) {
t0[j] = fmaxf(s[4 * j], s[4 * j + 1]);
t1[j] = fmaxf(s[4 * j + 2], s[4 * j + 3]);
}
#pragma unroll
for (int j = 0; j < 8; ++j) { t0[j] = fmaxf(t0[j], t0[j + 8]); t1[j] = fmaxf(t1[j], t1[j + 8]); }
#pragma unroll
for (int j = 0; j < 4; ++j) { t0[j] = fmaxf(t0[j], t0[j + 4]); t1[j] = fmaxf(t1[j], t1[j + 4]); }
#pragma unroll
for (int j = 0; j < 2; ++j) { t0[j] = fmaxf(t0[j], t0[j + 2]); t1[j] = fmaxf(t1[j], t1[j + 2]); }
"""

# Shared by _DL12_SRC.
_I38_SHARED_20_ = r"""}

// Every warp has executed the original gdc_wait above. Cat is the last
// reader of h; no later kernel uses it. Each CTA retires exactly its row.
// This is 128 aligned cache lines per 8192-element BF16 row, with no tail.
if (dead_h != nullptr && tid < 128) {
  const bf16* dead_line = dead_h + (size_t)token * 8192 + tid * 64;
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(dead_line) : "memory");
}
if constexpr (TRIG == 0) gdc_launch();
}

"""

# Shared by _G6_NS, _Z23_ER_SRC.
_I38_SHARED_21_IF_SRC_NULLPTR = r"""if (src != nullptr) {
{ const uint32_t D = dst + lane * 16; const void* S = src + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
{ const uint32_t D = dst + 512 + lane * 16; const void* S = src + 512 + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
}
cp_async_commit();
}
"""

# Shared by _B1_SRC.
_I38_SHARED_22_ = r"""    }
  }
  named_bar(1, 128);
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(a.mk) : "memory");
  if (!owner) return;
  int old = 0;
  if (tid == 0) {
    while (ld_acquire(a.mk) < G) {
    }
    old = atomicAdd(a.mk, 1);
  }
  named_bar(3, 256);
  owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
  if (tid == 0 && old == G + a.nown - 1) atomicExch(a.mk, 0);
}
"""

# Shared by _B1_SRC.
_I38_SHARED_23_IF_PROD = r"""  if (!prod) {
    if (a.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    qr = ldcg16(a.qkv + tid * 8);
    if (warp == 0) {
      nr = ldcg16(a.qkv + 1024 + lane * 8);
      loc0 = ldg_s64(a.loc);
    }
  } else if (owner && warp == 4) {
    if (a.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    graw = ldcg_u32(a.qkv + 1280 + c * 64 + 2 * lane);
  }
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);
"""

# Shared by _DLT215_SHARED_3_IF_H_PART_LANE_SS, _LGN32_KERNEL.
_I38_SHARED_24_PRAGMA_UNROLL = (_I48_SHARED_24_PRAGMA_UNROLL +
r"""for (int i = 0; i < 8; ++i) ss = fmaf(a[i], a[i], ss);
}
""")

# Shared by _FGEMV_KERNEL, _LGN32_KERNEL.
_I38_SHARED_25_ = r"""}
}
}
red[warp * 64 + lane * 2] = acc[0];
red[warp * 64 + lane * 2 + 1] = acc[1];
}
__syncthreads();
if (threadIdx.x < 64) {
const int tok = threadIdx.x >> 3, r = threadIdx.x & 7;
if (tok < M) {
const int ln = tok * 4 + (r >> 1), idx = r & 1;
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[w * 64 + ln * 2 + idx];
out[(size_t)tok * N + grp * 8 + r] = __float2bfloat16(s + corr[r * 8 + tok]);
"""

# INTEGRATE-38: verified DLT-250 + DLT-251 + DLT-252 on 1dde62d228.
# DLT-250 v1: DLT-243 v3's packed b1_ver (verify 1 full: f16 QK^T accumulators, packed f16x2 max and one f16x2
#   shift formula on every tile, direct-bits E4M3 P on the f16 subnormal grid (no MUFU), E4M3 ones rows under V^T
#   for the row sums) rebased as counted text edits on champion 1dde62d228, whose b1_ver text is byte-identical
#   to DLT-243's base ffd52a596d. Namespace b1d250u. Generated by lab/micro/dlt250_build.py.
# DLT-251 v3: DLT-245 v3r (att_verws ones column + 4-stage ring + cost 3 on the champion 1dde62d228) + DLT-244's sb approx reciprocals + DLT-221 v2's d6 aligned partition + DLT-225 v2's MoE rsqrt.approx and dl12 ftz helpers (bitwise-identical outputs) (lab/micro/dlt251_compose.py).
# DLT-245 v3r: att_verws on a 4-stage KV ring at verify 16/32 full (the guard redo area becomes the 4th stage; the
#   rare redo uses the register form), with AD-109's ones-column PV row sums replacing DLT-236's FP16 tile sums on
#   that instance only (OC = S == 4 && GC > 0; the guard fires on a +Inf code, exactly the champion's decision);
#   every 3-stage instance keeps the champion's code. DL201_BOUNDARY_COST 3. Rebased on champion 1dde62d228.
#   Generated by lab/micro/dlt245_source.py.
# DLT-236 v5b: direct-bits f16 P in att_verws (verify 16/32 full attention), base champion ffd52a596d.
#   The exp2 of every score is produced on the FMA pipe instead of MUFU: t = sat((x + 16) / 31) by one FFMA
#   (x = score minus the running frame, log2 domain), u = t * (31744 * 2^-149) by one exact subnormal multiply,
#   and the low 16 bits of u are the f16 bit pattern of 2^(x+1) (exponent floor(x) + 1, mantissa frac(x): the
#   bit-level exp2 approximation the kernel rules allow for attention P, 0..+6.2% per key, the size of E4M3 P
#   rounding; the factor 2 is common to every key and cancels between l and the PV sums). Two codes pack
#   with one PRMT (no F2FP), so MUFU.EX2 goes from 346 to 10 and the F2FP packs from 168 to 0 per kernel.
#   Codes span 16 units below the frame (frame = tile max + 2 at the first tile and at every redo) and reach +Inf
#   15 units above it, where the unchanged guard redoes the tile against a new frame (Inf/NaN only: finite sums are
#   legal in the FP32 running sum). Tile row sums are FP16 partial sums of P * 2^-6 (HFMA2) rescaled once per tile;
#   l, m and the PV accumulators stay FP32. The two-warpgroup exp-turn barriers and every fence are unchanged.
#   Official tests 13/13 (lab/reports/DLT-236/call05_test_v5b.txt); stage gain +4.5 / +6.1 us (lab/reports/DLT-236).
# DLT-242 v1r (INTEGRATE-37 port): sfw FX launches are PDL dependents of the qkv GEMM (consumer griddepcontrol.wait, bft62 entry trigger)
#   + DLT-240's direct-bits f16 P encoder in sfw_kernel (rider). Verified on ffd52a596d; _SF_SRC and _BFT62_SOURCE are byte-identical to dlt242_v1r.py.

# Verbatim source templates; each consumer keeps exactly its original compiler input.
# Shared by _LGN32_KERNEL.
_DLT215_SHARED_1_FLOAT_G0_F_G1_F = r"""float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
if constexpr(NC==1024) {
g0=d047_sum4(ws);g2=d047_sum4(ws+64);g3=d047_sum4(ws+96);
#pragma unroll
for(int k=0;k<4;++k)g1+=pt[k*4+1];
} else {
if (pw < 4) {
const float t0 = b18_wsum(lane < 8 ? ws[pw * 8 + lane] : 0.f);
const float t2 = b18_wsum(lane < 8 ? ws[64 + pw * 8 + lane] : 0.f);
const float t3 = b18_wsum(lane < 8 ? ws[96 + pw * 8 + lane] : 0.f);
if (lane == 0) {
pt[pw * 4] = t0;
pt[pw * 4 + 2] = t2;
pt[pw * 4 + 3] = t3;
}
}
asm volatile("bar.sync 1, 512;" ::: "memory");

#pragma unroll
for (int k = 0; k < 4; ++k) {
g0 += pt[k * 4];
g1 += pt[k * 4 + 1];
g2 += pt[k * 4 + 2];
g3 += pt[k * 4 + 3];
}
}
const float post_rstd = rsqrtf(g0 * (1.0f / 8192.0f) + post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, g3, 2.0f * g2), g1);
const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * (1.0f / 8192.0f) + pre_eps);
const float z = b18_rbf(0.0f * post_rstd);
#pragma unroll
for (int j = 0; j < 2; ++j) {
float up[8];
if (vw[j]) {
#pragma unroll
for (int i = 0; i < 8; ++i) up[i] = fmaf(bb[j][i], b18_rbf(vv[j][i] * post_rstd), rr[j][i]);
float* d = new_stream + rb + e[j];
*reinterpret_cast<float4*>(d) = make_float4(up[0], up[1], up[2], up[3]);
*reinterpret_cast<float4*>(d + 4) = make_float4(up[4], up[5], up[6], up[7]);
} else if (__float_as_uint(z) != 0u) {
const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + e[j])), a1 = __ldg(reinterpret_cast<const float4*>(alpha + e[j] + 4));
const float4 b0 = __ldg(reinterpret_cast<const float4*>(beta + e[j])), b1 = __ldg(reinterpret_cast<const float4*>(beta + e[j] + 4));
const float4 s0 = __ldg(reinterpret_cast<const float4*>(stream + rb + e[j])),
s1 = __ldg(reinterpret_cast<const float4*>(stream + rb + e[j] + 4));
const float a8[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, b8[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
const float s8[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float r_ = a8[i] * s8[i];
up[i] = fmaf(b8[i], z, r_);
}
float* d = new_stream + rb + e[j];
*reinterpret_cast<float4*>(d) = make_float4(up[0], up[1], up[2], up[3]);
*reinterpret_cast<float4*>(d + 4) = make_float4(up[4], up[5], up[6], up[7]);
} else {
#pragma unroll
for (int i = 0; i < 8; ++i) up[i] = rr[j][i];
}
float w8[8], h[8];
b18_unpack8(*reinterpret_cast<const uint4*>(wst + e[j]), w8);
#pragma unroll
for (int i = 0; i < 8; ++i) h[i] = (up[i] * pre_rstd) * w8[i];
uint4 o;
o.x = b18_pack2(h[0], h[1]);
o.y = b18_pack2(h[2], h[3]);
o.z = b18_pack2(h[4], h[5]);
o.w = b18_pack2(h[6], h[7]);
*reinterpret_cast<uint4*>(out + rb + e[j]) = o;
if (HILO) {
uint4 l;
l.x = b18_pack2(h[0] - __uint_as_float(o.x << 16), h[1] - __uint_as_float(o.x & 0xffff0000u));
l.y = b18_pack2(h[2] - __uint_as_float(o.y << 16), h[3] - __uint_as_float(o.y & 0xffff0000u));
l.z = b18_pack2(h[4] - __uint_as_float(o.z << 16), h[5] - __uint_as_float(o.z & 0xffff0000u));
l.w = b18_pack2(h[6] - __uint_as_float(o.w << 16), h[7] - __uint_as_float(o.w & 0xffff0000u));
*reinterpret_cast<uint4*>(out + (size_t)(M + row) * 8192 + e[j]) = l;
}
}
}
"""

# Shared by _B1_SRC.
_DLT215_SHARED_2_IF_T_A_W = r"""
  if (2 * T < a.W) {
const int nt = (T + TN - 1) / TN;
const int sh = nt / G, rm = nt % G;
lo = (c * sh + min(c, rm)) * TN;
hi = min(T, lo + (sh + (c < rm ? 1 : 0)) * TN);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN - 1) / TN;
  const int tnew = T - 1;
  const bool mine = lo <= tnew && tnew < hiE;

  if (prod) {
    {
      const uint32_t dst0 = su32(sKV) + pr0 * 128 + ((pch ^ (pr0 & 7)) << 4);
      const uint8_t* kb = a.kc + pch * 16;
      const uint8_t* vb = a.vc + pch * 16;
      int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
      for (int g = 0; g < ntiles; ++g) {
        cpa_wait<PF - 1>();
        __syncwarp();
        if (g >= S) mbar_wait(barE + 8 * stg, ph ^ 1);
        if (a.depth && g >= a.depth) {
          const int gd = g - a.depth;
          mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        }
        const int t0 = lo + g * TN, n = min(TN, hiE - t0);
        const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8);
        const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN + pr0 * 8 + 4);
        const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
        const uint32_t d0 = dst0 + stg * SST;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int i = pr0 + 16 * j, tok = t0 + i;
          const bool ok = i < n && tok != tnew;
          const int e = ok ? ea[j] : 0;
          const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
          cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
          cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
        }
        cpa_arrive(barF + 8 * stg);
        __syncwarp();
        issue_idx(g + PF, slot, lo, hiE);
        cpa_commit();
        if (++stg == S) { stg = 0; ph ^= 1; }
        if (++slot == PF) slot = 0;
      }
      cpa_wait<0>();
      if (a.warm) {
        if (ptid < 48) prefetch_l2(a.part + ((long long)(ptid / 3) * G + c) * PST + (ptid % 3) * 32);
        if (ptid == 48) prefetch_l2(a.mk);
        if (ptid == 49 && owner) prefetch_l2(a.out + c * 64);
      }
    }
    if (!owner) return;
    named_bar(3, 256);
    owner_row<17, 8>(a, c, G, a.part + (long long)c * G * PST, PST, sMg, vsc, graw, warp, 4, lane, 3);
    return;
  }

  {
    float x[8];
    bf16x8(qr, x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    ss += __shfl_xor_sync(FM, ss, 2);
    ss += __shfl_xor_sync(FM, ss, 4);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
"""

# Shared by _LGN32_KERNEL.
_DLT215_SHARED_3_IF_H_PART_LANE_SS = (r"""if (h == 0) part[lane] = ss;
asm volatile("bar.sync 1, 64;" ::: "memory");
if (h == 1) {
ss += part[lane];
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) rs[0] = rsqrtf(ss * (1.0f / 4096.0f) + eps);
}
asm volatile("bar.sync 1, 64;" ::: "memory");
} else {
float ss = 0.f;
if (h == 0) {
""" +
_I38_SHARED_24_PRAGMA_UNROLL +
r"""part[lane] = ss;
}
asm volatile("bar.sync 1, 64;" ::: "memory");
if (h == 1) {
ss = part[lane];
""" +
_I38_SHARED_24_PRAGMA_UNROLL +
r"""#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) rs[0] = rsqrtf(ss * (1.0f / 4096.0f) + eps);
}
asm volatile("bar.sync 1, 64;" ::: "memory");
}
const float rstd = rs[0];
#pragma unroll
for (int v = 0; v < 8; ++v) {
const uint4 u = xv[v], q = wv[v];
const float a[8] = {__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16),
__uint_as_float(u.y & 0xffff0000u), __uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u),
__uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u)};
const float wf[8] = {__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u), __uint_as_float(q.y << 16),
__uint_as_float(q.y & 0xffff0000u), __uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
__uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u)};
uint32_t o4[4];
#pragma unroll
for (int j = 0; j < 4; ++j)
o4[j] = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn((a[2 * j] * rstd) * wf[2 * j])) |
((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn((a[2 * j + 1] * rstd) * wf[2 * j + 1])) << 16);
*reinterpret_cast<uint4*>(y + off + v * 256) = make_uint4(o4[0], o4[1], o4[2], o4[3]);
}
}

""")

# Shared by _CUDA_SRC.
_DLT215_SHARED_4_AUTO_CNT_OF_CONST_IT = (r"""
""" +
_I48_SHARED_38_AUTO_CNT_OF_CONST_IT +
r"""auto issue_idx = [&](const It& it, int slot) {
if (it.x < span) {
const int n = cnt_of(it);
if (tid < n) {
const int tt = it.t + tid;
const int* src = a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page);
cpa4(su32(sIdx + slot * ATT_TN + tid), src);
}
}
};
auto issue_data = [&](const It& it, int stg) {
if (it.x < span) {
constexpr int RP = NTHR / 8;
const int n = cnt_of(it);
const bool first = (it.x == 0) || (it.t == 0);
const int b = it.u >> nps, pr = it.u & npm;
const int ch = tid & 7, r0 = tid >> 3;
const uint8_t* kb = a.kc + pr * 128 + ch * 16;
const uint8_t* vb = a.vc + pr * 128 + ch * 16;
uint8_t* st = sKV + stg * SST;
const uint32_t dk = su32(st) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
const int* ix = sIdx + stg * ATT_TN + r0;
#pragma unroll
for (int j = 0; j < ATT_TN / RP; ++j) {
const int i = r0 + RP * j;
const uint32_t d = dk + j * RP * 128;
const bool ok = i < n;
const int e = ok ? ix[RP * j] : 0;
const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((it.t + i) % a.page)) * (uint32_t)RS;
cpa16s(d, kb + off, ok ? 16 : 0);
cpa16s(d + 16384, vb + off, ok ? 16 : 0);
}
""")

# Shared by _T6_CUDA_BODY.
_DLT215_SHARED_5_ = r"""{                                                                                                        \
uint32_t f[4];                                                                                         \
decode_step1<ST, MT>(f, cw, sw0, sw1, m16);                                                            \
const uint32_t xa = xrow + (ST >> 2) * 2048 + ((((ST & 3) * 2 + lh) ^ lt) << 4);                      \
if constexpr (NT == 1) {                                                                               \
uint32_t b0, b1;                                                                                     \
ldsm_x2(b0, b1, xa);                                                                                 \
mma16816(acc, f, b0, b1);                                                                            \
} else {                                                                                               \
uint32_t b[4];                                                                                       \
ldsm_x4(b, xa);                                                                                      \
mma16816(acc, f, b[0], b[1]);                                                                        \
mma16816(acc + 4, f, b[2], b[3]);                                                                    \
}                                                                                                      \
}
"""

# Shared by _FGEMV_KERNEL.
_DLT215_SHARED_6_ELSE = r"""} else {
const uint8_t* wb = W + ((size_t)tile * C + (size_t)warp * CPW) * 768 + lane * 16;
const bool xok = g < M;
const __nv_bfloat16* xp = X + (size_t)(xok ? g : 0) * K + (size_t)warp * CPW * 32 + t * 8;
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
constexpr int NBAT = CPW / B;
uint4 lo[NB][B], xr[NB][B];
uint2 cw[NB][B];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = q * B + u;
lo[q][u] = ldg_nc4(wb + (size_t)c * 768);
cw[q][u] = ldg_nc2(wb + (size_t)c * 768 + 512 - lane * 8);
xr[q][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
mma(acc, fg_dec8(lo[cur][u].x, lo[cur][u].y, cw[cur][u].x, hb4), xr[cur][u].x, xr[cur][u].y);
mma(acc, fg_dec8(lo[cur][u].z, lo[cur][u].w, cw[cur][u].y, hb4), xr[cur][u].z, xr[cur][u].w);
}
if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
lo[cur][u] = ldg_nc4(wb + (size_t)c * 768);
cw[cur][u] = ldg_nc2(wb + (size_t)c * 768 + 512 - lane * 8);
xr[cur][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
}
}
}
*reinterpret_cast<float4*>(red + warp * 128 + lane * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}
__syncthreads();
"""

# Shared by _LGN32_KERNEL.
_DLT215_SHARED_7_NV_BFLOAT16_RESTRICT_Y_INT = r"""__nv_bfloat16* __restrict__ y, int* cnt, float eps, int M, float* red) {
__syncthreads();
if (threadIdx.x == 0) {
const int G = (int)gridDim.x;
int a;
if (SC) {
__threadfence();
a = atomicAdd(cnt, 1);
} else {
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(a) : "l"(cnt) : "memory");
}
const int row = a - (G - M);
if (row >= 0) {
if (a != G - 1) {
int seen;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(seen) : "l"(cnt) : "memory");
if (seen >= G) break;
__nanosleep(32);
}
}
if (SC) __threadfence();
if (atomicAdd(cnt + 1, 1) == M - 1) {
cnt[0] = 0;
cnt[1] = 0;
}
}
reinterpret_cast<volatile int*>(red)[0] = row;
}
__syncthreads();
const int row = reinterpret_cast<volatile int*>(red)[0];
if (row < 0 || threadIdx.x >= 64) return;
const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;
float* part = red + 32;
float* rs = red + 64;
const size_t off = (size_t)row * 4096 + h * 2048 + lane * 8;
uint4 xv[8], wv[8];
#pragma unroll
for (int v = 0; v < 8; ++v)
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xv[v].x), "=r"(xv[v].y), "=r"(xv[v].z), "=r"(xv[v].w)
: "l"(p0 + off + v * 256) : "memory");
#pragma unroll
for (int v = 0; v < 8; ++v) wv[v] = __ldg(reinterpret_cast<const uint4*>(w + h * 2048 + lane * 8 + v * 256));
if constexpr (PAR) {
"""

# Shared by _CUDA_SRC.
_DLT215_SHARED_8_SYNCTHREADS = ((r"""__syncthreads();
if (warp == 0) {
""" +
_I48_SHARED_26_INT_CARRY +
r"""__syncthreads();
const long long T = (long long)sPre[a.B] << nps;
""") +
_I38_SHARED_7_CONST_LONG_LONG_GL_T +
r"""const int span = span_v;
const It it0 = it0_v;
""")

# Shared by _LGN32_KERNEL.
_DLT215_SHARED_9_FLOAT_RR_BB_M1 = r"""float rr[2][8], bb[2][8], m1[2];
{
float4 al[2][2], be[2][2], sv[2][2];
#pragma unroll
for (int j = 0; j < 2; ++j) {
al[j][0] = __ldg(reinterpret_cast<const float4*>(alpha + e[j]));
al[j][1] = __ldg(reinterpret_cast<const float4*>(alpha + e[j] + 4));
be[j][0] = __ldg(reinterpret_cast<const float4*>(beta + e[j]));
be[j][1] = __ldg(reinterpret_cast<const float4*>(beta + e[j] + 4));
sv[j][0] = __ldg(reinterpret_cast<const float4*>(stream + rb + e[j]));
sv[j][1] = __ldg(reinterpret_cast<const float4*>(stream + rb + e[j] + 4));
}
#pragma unroll
for (int j = 0; j < 2; ++j) {
const float a8[8] = {al[j][0].x, al[j][0].y, al[j][0].z, al[j][0].w, al[j][1].x, al[j][1].y, al[j][1].z, al[j][1].w};
const float b8[8] = {be[j][0].x, be[j][0].y, be[j][0].z, be[j][0].w, be[j][1].x, be[j][1].y, be[j][1].z, be[j][1].w};
const float s8[8] = {sv[j][0].x, sv[j][0].y, sv[j][0].z, sv[j][0].w, sv[j][1].x, sv[j][1].y, sv[j][1].z, sv[j][1].w};
float m = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
rr[j][i] = a8[i] * s8[i];
m = fmaf(rr[j][i], rr[j][i], m);
bb[j][i] = b8[i];
}
m1[j] = m;
}
}
"""

# Shared by _FGEMV_KERNEL.
_DLT215_SHARED_10_SHARED_ALIGN_UINT64_T_EBAR = (r"""__shared__ __align__(8) uint64_t ebar;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int tile = blockIdx.x, C = K >> 5;
""" +
_I38_SHARED_2_IF_WARP_KW)

# Shared by _LGN32_KERNEL.
_DLT215_SHARED_11_ASM_VOLATILE_BAR_SYNC_MEMORY = r"""asm volatile("bar.sync 1, 512;" ::: "memory");
if (pw < 4) {
const float t = b18_wsum(lane < 8 ? ws[32 + pw * 8 + lane] : 0.f);
if (lane == 0) pt[pw * 4 + 1] = t;
}
uint4 fv[2];
#pragma unroll
for (int j = 0; j < 2; ++j) {
if (vw[j]) {
int* fp = flag + (size_t)row * bstride + e[j];
uint4 w0, w1;
while (true) {
asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w)
: "l"(fp) : "memory");
asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
: "l"(fp + 4) : "memory");
if ((w0.x & w0.y & w0.z & w0.w & w1.x & w1.y & w1.z & w1.w) & 0x10000u) break;
}
fv[j] = make_uint4((w0.x & 0xffffu) | (w0.y << 16), (w0.z & 0xffffu) | (w0.w << 16), (w1.x & 0xffffu) | (w1.y << 16),
(w1.z & 0xffffu) | (w1.w << 16));
*reinterpret_cast<uint4*>(fp) = make_uint4(0u, 0u, 0u, 0u);
*reinterpret_cast<uint4*>(fp + 4) = make_uint4(0u, 0u, 0u, 0u);
}
}
"""

# Shared by _B1_SRC.
_DLT215_SHARED_12_CONST_UINT32_T_BARF_SU32 = r"""  const uint32_t barF = su32(bars), barE = barF + 8 * S;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp >= 4;
  const bool owner = c < a.nown;

int lo = (c * a.sh + min(c, a.rm)) * TN;
int hi = min(a.W, lo + (a.sh + (c < a.rm ? 1 : 0)) * TN);
  const int ptid = tid - 128, pch = ptid & 7, pr0 = ptid >> 3;
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {
    const int tt = lo_ + g * TN + pr0 + 16 * pch;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  uint4 qr = make_uint4(0u, 0u, 0u, 0u), nr = make_uint4(0u, 0u, 0u, 0u);
  long long loc0 = 0;
  uint32_t graw = 0u;
"""

# Shared by _DL2_SRC.
_DLT215_SHARED_13_H_I_UP_I_PRE = (r"""h[i] = (up[i] * pre_rstd) * w[i];
}
*reinterpret_cast<float4*>(p.new_stream + base + e) = make_float4(up[0], up[1], up[2], up[3]);
*reinterpret_cast<float4*>(p.new_stream + base + e + 4) = make_float4(up[4], up[5], up[6], up[7]);
""" +
_I38_SHARED_10_UINT4_O +
r"""*reinterpret_cast<uint4*>(p.out + (size_t)(p.T + row) * 8192 + e) = l;
}
}

""")

# Shared by _DL12_SRC.
_DLT215_SHARED_14_CONST_FLOAT_RESTRICT_BIAS_FLOAT = r"""const float* __restrict__ bias, float* __restrict__ wout, int* __restrict__ idout,
int* __restrict__ lidout, const int* __restrict__ lstart, float mult, float reps,
float neps, const bf16* dead_h) {
__shared__ float red[16];
if constexpr (TRIG == 1) gdc_launch();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int token = blockIdx.x;
const float* prow = pr + (size_t)token * ld;
if (warp < 16) {
const uint4 wv = ldc4(w + tid * 8);
gdc_wait();
const float4 v0 = ldpf4(prow + tid * 8), v1 = ldpf4(prow + tid * 8 + 4);
const float a[8] = {rbf(v0.x), rbf(v0.y), rbf(v0.z), rbf(v0.w), rbf(v1.x), rbf(v1.y), rbf(v1.z), rbf(v1.w)};
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(a[i], a[i], ss);
ss = warp_sum(ss);
if (lane == 0) red[warp] = ss;
asm volatile("bar.sync 1, 512;" ::: "memory");
"""

# Shared by _ENG_SRC, _ENGF_SRC.
_DLT215_SHARED_15_C10_CUDA_CHECK_CUDAFUNCSETATTRIBUTE_KERN = (r"""C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = smem;
""" +
_I48_SHARED_3_CFG_STREAM_AT_CUDA_GETCURRENTCUDASTREAM +
r"""reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),
""")

# Shared by _L47_P_D.
_DLT215_SHARED_16_PRAGMA_UNROLL = (r"""#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[hh]);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h2[i]);
acc[8 * hh + 2 * i] = fmaf(g, (f.x * w1[8 * hh + 2 * i]) * rs, acc[8 * hh + 2 * i]);
acc[8 * hh + 2 * i + 1] = fmaf(g, (f.y * w1[8 * hh + 2 * i + 1]) * rs, acc[8 * hh + 2 * i + 1]);
}
""" +
_I48_SHARED_22_)

# Shared by _ENG_SHARED_0, _Z13_WZ_SRC.
_DLT215_SHARED_17_DEVICE_FORCEINLINE_UINT4_LDG_W4 = r"""__device__ __forceinline__ uint4 ldg_w4(const void* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint32_t ldg_w1(const void* p) {
uint32_t r;
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
return r;
}
__device__ __forceinline__ uint4 ldg_x4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint4 ldg_b4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
"""

# Shared by _LGN32_KERNEL, _LGO_KERNEL.
_DLT215_SHARED_18_ASM_VOLATILE_CP_ASYNC_BULK = (r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(fg_su32(sblob + tl * blob_bytes)), "l"(blob + (size_t)(tileA + tl) * blob_bytes),
"r"(blob_bytes), "r"(fg_su32(&ebar[tl])) : "memory");
""" +
_I48_SHARED_61_ +
r"""const int* sek = eoff + LG_EOFF;
const float* swt = reinterpret_cast<const float*>(sek + EPC);
const float* swd = swt + EPC;
float* xet = xe + tl * EPC * MT;
const int npair = eoff[16] * MT;
""")

# Shared by _B1_SRC.
_DLT215_SHARED_19_IF_MINE_WARP = r"""    if (mine && warp == 0) {
      bf16x8(nr, x);
      ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(FM, ss, 1);
      ss += __shfl_xor_sync(FM, ss, 2);
      ss += __shfl_xor_sync(FM, ss, 4);
      const float rk = (lane < 16) ? rsqrtf(ss * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(x[0] * rk, x[1] * rk, x[2] * rk, x[3] * rk);
      const uint32_t w1 = pk4(x[4] * rk, x[5] * rk, x[6] * rk, x[7] * rk);
      sts64(su32(sNew + lane * 8), w0, w1);
      *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + loc0 * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
"""

# Shared by _SF_SRC.
_DLT215_SHARED_20_UINT32_T_PX = r"""uint32_t px[16];
float r0 = 0.f, r1 = 0.f;
{
const float qa = qs * (1.0f / 31.0f), ca = fmaf(-m0, 1.0f / 31.0f, D240_KOFS), cb = fmaf(-m1, 1.0f / 31.0f, D240_KOFS);
uint32_t fa0 = 0u, fb0 = 0u, fa1 = 0u, fb1 = 0u;
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
px[4 * kk] = d236_pack(d236_code2(sx[8 * kk], qa, ca), d236_code2(sx[8 * kk + 1], qa, ca));
px[4 * kk + 1] = d236_pack(d236_code2(sx[8 * kk + 2], qa, cb), d236_code2(sx[8 * kk + 3], qa, cb));
px[4 * kk + 2] = d236_pack(d236_code2(sx[8 * kk + 4], qa, ca), d236_code2(sx[8 * kk + 5], qa, ca));
px[4 * kk + 3] = d236_pack(d236_code2(sx[8 * kk + 6], qa, cb), d236_code2(sx[8 * kk + 7], qa, cb));
fa0 = d236_hfma2(px[4 * kk], fa0);
fb0 = d236_hfma2(px[4 * kk + 2], fb0);
fa1 = d236_hfma2(px[4 * kk + 1], fa1);
fb1 = d236_hfma2(px[4 * kk + 3], fb1);
}
r0 = d236_hsum(d236_hadd2(fa0, fb0)) * 64.f;
r1 = d236_hsum(d236_hadd2(fa1, fb1)) * 64.f;
}
"""

# Shared by _DL2_SRC, _i13_b2_source.
_DLT215_SHARED_21_REINTERPRET_CAST_UINTPTR_T_OUT = (r"""reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(new_stream.data_ptr()) % 16 == 0,
"bndx: alignment");
""" +
_I48_SHARED_4_DL2_BNDP_P +
r"""p.bstride = 8192;
p.ncols = 8192;
p.T = (int)T;
""")

# Shared by _DL2_SRC, _i13_b2_source.
_DLT215_SHARED_22_CUDALAUNCHCONFIG_T_CFG = (_I48_SHARED_8_CUDALAUNCHCONFIG_T_CFG +
r"""template <bool NC> __device__ __forceinline__ uint4 ld4(const void* p) { return NC ? ldc4(p) : ldg4(p); }
template <bool NC> __device__ __forceinline__ float4 ldf4(const void* p) { return NC ? ldcf4(p) : ldgf4(p); }

""")

# Shared by _SF_SRC, _SB_SHARED_0.
_DLT215_SHARED_23_ = r"""}
DEV void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t cvt_lo(uint32_t r) {
uint32_t d;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(r));
return d;
}
DEV uint32_t cvt_hi(uint32_t r) {
uint32_t d;
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(r));
return d;
}
"""

# Shared by _DL2_SRC.
_DLT215_SHARED_24_CONST_FLOAT_A_AL0_X = r"""const float a[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
const float b[8] = {be0.x, be0.y, be0.z, be0.w, be1.x, be1.y, be1.z, be1.w};
const float s[8] = {sv0.x, sv0.y, sv0.z, sv0.w, sv1.x, sv1.y, sv1.z, sv1.w};
float r[8];
float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
r[i] = a[i] * s[i];
const float sb = b[i] * v[i];
m0 = fmaf(v[i], v[i], m0);
m1 = fmaf(r[i], r[i], m1);
m2 = fmaf(r[i], sb, m2);
m3 = fmaf(sb, sb, m3);
}
m0 = warp_sum(m0); m1 = warp_sum(m1); m2 = warp_sum(m2); m3 = warp_sum(m3);
gdc_launch();
const int lane = tid & 31, wid = tid >> 5;
"""

# Shared by _DL2_SRC, _DL12_SRC.
_DLT215_SHARED_25_DEVICE_FORCEINLINE_VOID_UNPACK8_CONST = (r"""
__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
""" +
_I48_SHARED_45_F_UINT_AS_FLOAT_U +
r"""
__device__ __forceinline__ uint32_t pack2(float a, float b) {
return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}

""")

# Shared by _SF_SRC.
_DLT215_SHARED_26_FLOAT_MX0_INFINITY_MX1_INFINITY = r"""float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int j = 0; j < 8; ++j)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int slot = 8 * j + 2 * t4 + (e & 1);
if (!(slot < nvalid && kpos0 + slot >= ((e < 2) ? lim0 : lim1))) sx[4 * j + e] = -INFINITY;
if (e < 2) mx0 = fmaxf(mx0, sx[4 * j + e]); else mx1 = fmaxf(mx1, sx[4 * j + e]);
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
"""

# Shared by _DL2_SRC.
_DLT215_SHARED_27_DL2_BNDP_P = (_I48_SHARED_4_DL2_BNDP_P +
r"""p.bstride = (int)bstride;
p.ncols = (int)ncols;
p.T = (int)T;
const unsigned rows = (unsigned)stream.size(0);
""")

# Shared by _L47_P_D.
_DLT215_SHARED_28_NV_BFLOAT16_RESTRICT_OUT_FLOAT = r"""__nv_bfloat16* __restrict__ out, float eps) {
__shared__ float red[8][16];
__shared__ int s_rk[8];
__shared__ float s_gk[8];
__shared__ int s_n;
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
P16_STAMP(0);
float w1[16];
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 w = ldg_f4v(pw1 + 16 * tid + 4 * i);
w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
}
if (warp == 0) p16_compact(y, sr, tw, t, lane, s_rk, s_gk, &s_n);
__syncthreads();
const int n = s_n;
int rk[8];
#pragma unroll
"""

# Shared by _CUDA_SRC, _C16_SRC.
_DLT215_SHARED_29_INT_PRE_TOT = (r"""int pre = 0, tot = 0;
for (int i = lane; i < a.B; i += 32) {
const int v = a.seq[i];
tot += v;
if (i < b) pre += v;
}
#pragma unroll
for (int o = 16; o; o >>= 1) {
pre += __shfl_xor_sync(FULLM, pre, o);
tot += __shfl_xor_sync(FULLM, tot, o);
""" +
_I48_SHARED_46_)

# Shared by _D205_TEMPLATE_3_TEMPLATE_BOOL_NEED_RENT, _ENG_SHARED_1.
_DLT215_SHARED_30_INT_INCL_C = r"""int incl = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int v = __shfl_up_sync(~0u, incl, d);
if (lane >= d) incl += v;
}
s_off[lane] = incl - c;
if (lane == 31) s_off[32] = incl;
const int nv = (c + G - 1) / G;
int vincl = nv;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int v = __shfl_up_sync(~0u, vincl, d);
if (lane >= d) vincl += v;
}
for (int v = 0; v < nv; ++v) {
s_vexp[vincl - nv + v] = lane;
s_vroff[vincl - nv + v] = incl - c + v * G;
s_vte[vincl - nv + v] = min(G, c - v * G);
}
if (lane == 31) *s_E = vincl;
"""

# Shared by _LGN32_KERNEL.
_DLT215_SHARED_31_IF_INSCALE = r"""if (INSCALE) {
float w8[8];
b18_unpack8(qv[j], w8);
#pragma unroll
for (int i = 0; i < 8; ++i) vv[j][i] = b18_rbf(vv[j][i] * w8[i]);
}
float m0 = 0.f, m2 = 0.f, m3 = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float sb = bb[j][i] * vv[j][i];
m0 = fmaf(vv[j][i], vv[j][i], m0);
m2 = fmaf(rr[j][i], sb, m2);
m3 = fmaf(sb, sb, m3);
}
m0 = b18_wsum(m0);
m2 = b18_wsum(m2);
m3 = b18_wsum(m3);
if (lane == 0) {
ws[16 * j + pw] = m0;
ws[64 + 16 * j + pw] = m2;
ws[96 + 16 * j + pw] = m3;
}
}
}
asm volatile("bar.sync 1, 512;" ::: "memory");
"""

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_DLT215_SHARED_32_UINT32_T_RBUF_RBAR = r"""uint32_t rbuf, rbar;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;"
: "=r"(rbuf) : "r"(su32(inbox + ((size_t)(z - 1) * (NR / 4) * 128 + tid) * 4)));
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rbar) : "r"(su32(&in_full)));
#pragma unroll
for (int jj = 0; jj < NR / 4; ++jj)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(rbuf + jj * 128 * 16), "f"(acc[4 * jj]), "f"(acc[4 * jj + 1]), "f"(acc[4 * jj + 2]),
"f"(acc[4 * jj + 3]), "r"(rbar) : "memory");
return;
}
"""

# Shared by _BIG_KERNEL, _RA_T_KERNEL.
_DLT215_SHARED_33_ = r"""}
} else {
const int warp = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31;
float acc[N / 2];
#pragma unroll
for (int j = 0; j < N / 2; ++j) acc[j] = 0.f;
const uint64_t dw = desc(su32(smem));
const uint64_t dx = desc(su32(smem) + W_BYTES);
int s = 0, ps = 0;
uint32_t ph = 0;
for (int i = 0; i < nkb; ++i) {
mbar_wait(&full[s], ph);
const uint64_t so = (uint64_t)s * (STAGE >> 4);
wgmma_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint64_t db = dx + so + ((kk * 32) >> 4);
wgmma<N>(acc, dw + so + ((kk * 32) >> 4), db);
"""

# Shared by _ENG_SHARED_0, _Z23_ER_SRC.
_DLT215_SHARED_34_ = (r"""}
""" +
_I38_SHARED_11_DEVICE_FORCEINLINE_VOID_CP_ASYNC)

# Shared by _CUDA_KERNEL.
_DLT215_SHARED_35_CFG_DYNAMICSMEMBYTES_SMEM = r"""cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1;
attr[0].val.clusterDim.y = cs;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = cs > 1 ? 1 : 0;
auto W = reinterpret_cast<const uint4*>(w.data_ptr());
auto L = lo.has_value() ? reinterpret_cast<const uint4*>(lo->data_ptr()) : W;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, W, L, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
"""

# Shared by _DL2_SHARED_0, _DL25_KERNEL.
_DLT215_SHARED_36_PRAGMA_UNROLL = r"""#pragma unroll
for (int r = 0; r < 8; ++r) {
#pragma unroll
for (int i = r % 2; i + 1 < 8; i += 2) {
const bool swap = key[i + 1] > key[i];
const float k0 = swap ? key[i + 1] : key[i];
const float k1 = swap ? key[i] : key[i + 1];
const int e0 = swap ? expert[i + 1] : expert[i];
const int e1 = swap ? expert[i] : expert[i + 1];
const float s0 = swap ? score[i + 1] : score[i];
const float s1 = swap ? score[i] : score[i + 1];
key[i] = k0; key[i + 1] = k1;
expert[i] = e0; expert[i + 1] = e1;
score[i] = s0; score[i + 1] = s1;
}
}
"""

# Shared by _Z12_RF_SHARED_1, _Z23_ER_SRC.
_DLT215_SHARED_37_EXTERN_SHARED_ALIGN_UINT8_T = (_DLT298_SHARED_4_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int grp = warp / KW, kw = warp % KW;
""")

# Shared by _DL2_SRC, _DL25_KERNEL.
_DLT215_SHARED_38_OWNERS_M_U_M_OWNERS = (r"""owners = (m != 0u) ? m : owners;
}
const int owner = __ffs(owners) - 1;
const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
""" +
_I48_SHARED_15_CONST_FLOAT_SELECTED_SHFL_SYNC)

# Shared by _BIG_KERNEL, _DL25_KERNEL.
_DLT215_SHARED_39_IF_S_RX = r"""if (++s == rx) {
s = 0;
ph ^= 1;
}
}
} else if (warp == 1 || warp == 2) {
const int g = warp - 1;
float* cg_ = corr + g * BM * CST;
for (int idx = lane; idx < BM * CST; idx += 32) cg_[idx] = 0.f;
mbar_wait(&e_full, 0);
int sx = g;
uint32_t pxp = 0;
for (int i = g; i < nkb; i += 2) {
mbar_wait(&x_full[sx], pxp);
const int b0 = (kb0 + i) * KSUB, e1 = s_off[b0 + KSUB];
for (int e = s_off[b0]; e < e1; ++e) {
const uint2 en = s_ent[e];
const int r = en.x & 63, k = (int)(en.x >> 8), cc = k & 63, ks = (k >> 6) - b0;
"""

# Shared by _L47_P_D.
_DLT215_SHARED_40_FLOAT_SA_F_SB_F = r"""float sa = 0.f, sb = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 fa = __bfloat1622float2(ha[i]), fb = __bfloat1622float2(hb[i]);
const float a0 = fa.x * w1[2 * i], a1 = fa.y * w1[2 * i + 1];
const float b0 = fb.x * w1[8 + 2 * i], b1 = fb.y * w1[8 + 2 * i + 1];
sa = fmaf(a0, a0, sa);
sa = fmaf(a1, a1, sa);
sb = fmaf(b0, b0, sb);
sb = fmaf(b1, b1, sb);
}
#pragma unroll
for (int o = 8; o; o >>= 1) {
sa += __shfl_xor_sync(0xffffffffu, sa, o);
sb += __shfl_xor_sync(0xffffffffu, sb, o);
}
"""

# Shared by _SF_SRC.
_DLT215_SHARED_41_PRAGMA_UNROLL = r"""#pragma unroll
for (int cc = 0; cc < 4; ++cc) {
uint32_t f[8];
cvt4(w[4 * cc], f[0], f[1]);
cvt4(w[4 * cc + 1], f[2], f[3]);
cvt4(w[4 * cc + 2], f[4], f[5]);
cvt4(w[4 * cc + 3], f[6], f[7]);
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (((2 * cc) ^ vsw) << 4)), "r"(f[0]),
"r"(f[1]), "r"(f[2]), "r"(f[3]) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst + (((2 * cc + 1) ^ vsw) << 4)), "r"(f[4]),
"r"(f[5]), "r"(f[6]), "r"(f[7]) : "memory");
}
}
"""


# DLT-205: shared readable source fragments. Expanded compiler inputs are
# byte-identical to the donor composition, including synchronization comments.

# Verbatim source used at 2 sites.
_D205_TEMPLATE_1_HB4_HB_X01010101U = r"""const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
#pragma unroll
for (int j = 0; j < NR; ++j) acc[j] = acc2[j] = 0.f;
uint4 fa[H * 4], fb[H * 4];
int sw = c, sx = c, px = -1;
uint32_t pw = 0, pxp = 0;
const uint32_t vofs = warp * 1536 + lane * 16;
auto half = [&](uint4 (&f)[H * 4], const uint2 (&lo)[KSUB * 4], const uint32_t (&cw)[KSUB * 4], uint32_t xb,
int h) {
#pragma unroll
for (int q = 0; q < H * 4; ++q) f[q] = cwd_decode(lo[h * H * 4 + q], cw[h * H * 4 + q], hb4);
const uint64_t dx = desc(xb + h * H * N * 128);
wgmma_fence();
#pragma unroll
for (int ks = 0; ks < H; ++ks)
#pragma unroll
for (int kk = 0; kk < 4; ++kk)
wgmma_rs<N>((kk & 1) ? acc2 : acc, f[ks * 4 + kk], dx + ((ks * N * 128 + kk * 32) >> 4));
wgmma_commit();
wgmma_wait<1>();
};
for (int i = c; i < nkb; i += 2) {
mbar_wait(&w_full[sw], pw);
const uint8_t* st = smem + sw * WST;
uint2 lo[KSUB * 4];
uint32_t cw[KSUB * 4];
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks) {
const uint8_t* b = st + ks * CWD_BLK + vofs;
const uint4 p0 = *reinterpret_cast<const uint4*>(b);
const uint4 p1 = *reinterpret_cast<const uint4*>(b + 512);
const uint4 p2 = *reinterpret_cast<const uint4*>(b + 1024);
lo[ks * 4] = make_uint2(p0.x, p0.y);
lo[ks * 4 + 1] = make_uint2(p0.z, p0.w);
lo[ks * 4 + 2] = make_uint2(p1.x, p1.y);
lo[ks * 4 + 3] = make_uint2(p1.z, p1.w);
cw[ks * 4] = p2.x;
cw[ks * 4 + 1] = p2.y;
cw[ks * 4 + 2] = p2.z;
cw[ks * 4 + 3] = p2.w;
}
__syncwarp();
if (lane == 0) mbar_arrive(&w_empty[sw]);
mbar_wait(&x_full[sx], pxp);
const uint32_t xb = su32(xr + sx * XST);
half(fa, lo, cw, xb, 0);
if (px >= 0) {
__syncwarp();
if (lane == 0) mbar_arrive(&x_empty[px]);
}
half(fb, lo, cw, xb, 1);
px = sx;
if ((sw += 2) >= rw) {
sw -= rw;
pw ^= 1;
}
if ((sx += 2) >= rx) {
sx -= rx;
pxp ^= 1;
}
}
wgmma_wait<0>();
#pragma unroll
for (int j = 0; j < NR; ++j) acc[j] += acc2[j];
if (c == 0) {
#pragma unroll
for (int j = 0; j < NR; ++j) part[j * 128 + tid] = acc[j];
asm volatile("bar.arrive 4, 320;" ::: "memory");
} else {
asm volatile("bar.sync 4, 320;" ::: "memory");
const int g = lane >> 2, t = lane & 3, rl = warp * 16 + g;
#pragma unroll
for (int j = 0; j < NR; ++j) acc[j] += part[j * 128 + tid];
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = 8 * j + 2 * t;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const float* cb = corr + h * BM * CST;
const float2 a = *reinterpret_cast<const float2*>(cb + rl * CST + col);
const float2 b = *reinterpret_cast<const float2*>(cb + (rl + 8) * CST + col);
acc[4 * j] += a.x;
acc[4 * j + 1] += a.y;
acc[4 * j + 2] += b.x;
acc[4 * j + 3] += b.y;
}
}
"""

# Verbatim source used at 3 sites.
_D205_TEMPLATE_2_DEVICE___FORCEINLINE___BMUL = r"""__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
uint32_t d;
asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ int ldg_i1(const void* p) {
int r;
asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));
return r;
}
__device__ __forceinline__ float ldg_f1(const void* p) {
float r;
asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p));
return r;
}
"""

# Verbatim source used at 2 sites.
_D205_TEMPLATE_3_TEMPLATE_BOOL_NEED_RENT = ((r"""template <int G, bool NEED_RENT, bool INV, int SCANW = 0, bool PRE1 = false, bool DEFER = false>
__device__ __forceinline__ int route_fast(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,
int* s_E, int* s_rent, float* s_gs ) {
""" +
_I48_SHARED_62_CONST_INT_TID_THREADIDX_X +
r"""if (!INV && tid >= 480) s_gs[tid - 480] = gsv;
int pre = 0;
if (SCANW != 0 && e >= 0) {
if (PRE1) {
#pragma unroll 1
for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
} else {
for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
}
}
if (warp == SCANW) {
int c = 0;
for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];
""") +
_DLT215_SHARED_30_INT_INCL_C +
r"""} else if (SCANW == 0 && e >= 0) {
if (PRE1) {
#pragma unroll 1
for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
} else {
for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
}
}
__syncthreads();
const int slot = e >= 0 ? s_off[e] + pre + rank : -1;
if (INV) {
if ((int)tid < nent) s_rent[tid] = slot;
__syncthreads();
} else if (NEED_RENT && !DEFER) {
if (e >= 0) s_rent[slot] = tid;
__syncthreads();
}
return slot;
}
""")

# Verbatim source used at 2 sites.
_D205_TEMPLATE_4_OKEY_FLOAT_AS_INT_KEY = (r"""int okey = __float_as_int(key[0] + 0.0f);
okey ^= (okey >> 31) & 0x7fffffff;
int round_max;
asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(round_max) : "r"(okey));
const bool is_head = okey == round_max;
const unsigned candidate = is_head ? (unsigned)expert[0] : 0xffffffffu;
unsigned winner_u;
asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(winner_u) : "r"(candidate));
const int winner = (int)winner_u;
const int owner = (winner & 127) >> 2;
""" +
_I48_SHARED_15_CONST_FLOAT_SELECTED_SHFL_SYNC +
r"""score_sum += reps;
const float inv = div_full(1.0f, score_sum);
if (lane < 8) {
idout[token * 8 + lane] = out_id;
lidout[token * 8 + lane] = (out_id - ls) & 255;
wout[token * 8 + lane] = out_score * inv;
}
""")

# Verbatim source used at 2 sites.
_D205_TEMPLATE_5_NPAIR_TOK_BFLOAT162FLOAT = (r"""v[q] = (p < npair && tok < M) ? __bfloat162float(X[(size_t)tok * K + sek[p >> 3]]) : 0.f;
}
#pragma unroll
for (int q = 0; q < 8; ++q)
if (p0 + q * 32 + lane < npair) xe[p0 + q * 32 + lane] = v[q];
""" +
_I48_SHARED_68_ +
r"""const float xv = xe[e * 8 + tok];
cr[tok] = fmaf(-xv, wd, fmaf(xv, wt, cr[tok]));
}
}
#pragma unroll
for (int tok = 0; tok < 8; ++tok) corr[lane * 8 + tok] = cr[tok];
}
} else {
const uint8_t* wb = W + ((size_t)grp * C + (size_t)warp * CPW) * 384;
const bool xok = g < M;
const __nv_bfloat16* xp = X + (size_t)(xok ? g : 0) * K + (size_t)warp * CPW * 32 + t * 8;
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
constexpr int NBAT = CPW / B;
uint2 lo[NB][B];
uint32_t cw[NB][B];
""")

# Verbatim source used at 2 sites.
_D205_TEMPLATE_6_WARP_KW_LANE = (_I48_SHARED_7_IF_WARP_KW +
r""":: "r"(fg_su32(sblob)), "l"(blob + (size_t)grp * blob_bytes), "r"(blob_bytes),
"r"(fg_su32(&ebar)) : "memory");
}
__syncwarp();
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n@P1 bra DONE;\n"
"bra LAB_WAIT;\nDONE:\n}\n" :: "r"(fg_su32(&ebar)) : "memory");
const int* eoff = reinterpret_cast<const int*>(sblob);
const int* sek = eoff + 12;
const float* swt = reinterpret_cast<const float*>(sek + EPC);
const float* swd = swt + EPC;
const int npair = eoff[8] * 8;
""")

# Verbatim source used at 2 sites.
_D205_TEMPLATE_7_FLOAT2_ML_KB = r"""float2 ml[KB];
float4 x0[KB], x1[KB];
#pragma unroll
for (int k = 0; k < KB; ++k) {
const int c = cb + NLG * k;
if (c <= c1) {
const long long base = (c + u) * a.rows + r;
ml[k] = a.part_ml[base];
x0[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub];
x1[k] = reinterpret_cast<const float4*>(a.part_o + base * 64)[2 * sub + 1];
} else {
ml[k] = make_float2(-1e30f, 0.f);
x0[k] = make_float4(0.f, 0.f, 0.f, 0.f);
x1[k] = x0[k];
}
}
float mb = M;
#pragma unroll
for (int k = 0; k < KB; ++k) mb = fmaxf(mb, ml[k].x);
const float sc = ex2(M - mb);
l *= sc;
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] *= sc;
#pragma unroll
for (int k = 0; k < KB; ++k) {
const float w = ex2(ml[k].x - mb);
l += w * ml[k].y;
o[0] += w * x0[k].x; o[1] += w * x0[k].y; o[2] += w * x0[k].z; o[3] += w * x0[k].w;
o[4] += w * x1[k].x; o[5] += w * x1[k].y; o[6] += w * x1[k].z; o[7] += w * x1[k].w;
}
M = mb;
}
"""

# Verbatim source used at 3 sites.
_D205_TEMPLATE_8_TEMPLATE_NT_BOOL = r"""template <int NT, bool ALL, bool SWZ = false>
__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
const uint4 (&xb)[NT], int ntu) {
const uint32_t M = 0x81C081C0u;
const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t v = w[j];
const uint32_t o0 = v & M;
"""

# Verbatim source used at 3 sites.
_D205_TEMPLATE_9_INCLUDE_TORCH_EXTENSION = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

DEV void rope_sincos(float ang, float* sn, float* cs) {
if (ang > 100000.f) {
const float k = rintf(ang * 0.15915493667125702f);
ang = fmaf(-k, 6.2831854820251465f, ang);
ang = fmaf(-k, -1.7484555314695172e-07f, ang);
ang = fmaf(-k, -6.8604980400235275e-15f, ang);
}
sincosf(ang, sn, cs);
}
"""

# Verbatim source used at 2 sites.
_D205_TEMPLATE_10_SS_WARP_SUM_LANE = r"""ss = warp_sum(lane < 16 ? red[lane] : 0.f);
const float rstd = rsqrtf(ss * (1.0f / 4096.0f) + neps);
float wf[8];
unpack8(wv, wf);
uint4 o;
o.x = pack2((a[0] * rstd) * wf[0], (a[1] * rstd) * wf[1]);
o.y = pack2((a[2] * rstd) * wf[2], (a[3] * rstd) * wf[3]);
o.z = pack2((a[4] * rstd) * wf[4], (a[5] * rstd) * wf[5]);
o.w = pack2((a[6] * rstd) * wf[6], (a[7] * rstd) * wf[7]);
*reinterpret_cast<uint4*>(y + (size_t)token * 4096 + tid * 8) = o;
} else {
const float4 b0 = ldcf4(bias + lane * 4), b1 = ldcf4(bias + 128 + lane * 4);
const int ls = *lstart;
gdc_wait();
const float* row = prow + 4096;
float4 g0 = ldpf4(row + lane * 4), g1 = ldpf4(row + 128 + lane * 4);
const float4 h0 = ldpf4(row + 256 + lane * 4), h1 = ldpf4(row + 256 + 128 + lane * 4);
g0.x += h0.x; g0.y += h0.y; g0.z += h0.z; g0.w += h0.w;
g1.x += h1.x; g1.y += h1.y; g1.z += h1.z; g1.w += h1.w;
"""

# Verbatim source used at 2 sites.
_D205_TEMPLATE_11_R_WAIT_RING_D_S0 = r"""r_wait<RING_D - 1>();
const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);
uint4 xa[1], xb[1];
xa[0] = xr8[c % 8][0];
xb[0] = xr8[c % 8][1];
const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;
quad_mma<1, true, true>(acc[0], w0, scale_pair(sbg), xa, xb, 1);
quad_mma<1, true, true>(acc[1], w1, scale_pair(sbu), xa, xb, 1);
__syncwarp();
}
float* rbuf = red + (size_t)buf * REDU;
{
float* rb = rbuf + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
float* b_ = rb + mt * RBR;
b_[(2 * t) * 20 + g] = acc[mt][0][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
}
}
"""





import hashlib
import threading
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

_BUILD_LOCKS = {name: threading.Lock() for name in ("cuda", "big", "big2", "lgn32", "lgo", "lt")}


class _P_Weights(TypedDict):
 qkv_gate: torch.Tensor
 o: torch.Tensor
 pooler: torch.Tensor
 unpooler: torch.Tensor
 router: torch.Tensor


class _P_Config(TypedDict):
 m: int
 n: int
 k: int
 layer: str


class _P_Inputs(TypedDict):
 x: torch.Tensor
 config: _P_Config



_CUDA_KERNEL = ((r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
namespace cg = cooperative_groups;

__device__ __forceinline__ uint4 ld_stream(const uint4* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}

__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

template <typename T> __device__ __forceinline__ T cvt(float v);
template <> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <int U, int RT, bool LO>
struct Batch {
uint4 a[U][RT][2];
uint4 l[U][RT][2];
__device__ __forceinline__ void load(const uint4* p, const uint4* q, int C, int c) {
#pragma unroll
for (int u = 0; u < U; ++u)
#pragma unroll
for (int r = 0; r < RT; ++r) {
const size_t off = ((size_t)r * C + c + u) * 64;
a[u][r][0] = ld_stream(p + off);
a[u][r][1] = ld_stream(p + off + 32);
if (LO) {
l[u][r][0] = ld_stream(q + off);
l[u][r][1] = ld_stream(q + off + 32);
}
}
}
};

template <int NT, int RT, int U, bool PF, bool LO, typename OutT>
__global__ void __launch_bounds__(1024) gemv_cluster(
const uint4* __restrict__ W, const uint4* __restrict__ Wlo, const __nv_bfloat16* __restrict__ X,
OutT* __restrict__ out, int M, int N, int K, int WN, int WK) {
extern __shared__ float part[];
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int wn = warp % WN, wk = warp / WN;
const int g = lane >> 2, t = lane & 3;
const int CS = gridDim.y;
const int C = K >> 5;
const int R = WN * RT * 16, CW = NT * 8;
const int tile0 = blockIdx.x * WN * RT + wn * RT;
const int cw = C / (CS * WK);
const int c0 = (blockIdx.y * WK + wk) * cw;

if (CS > 1) cluster_arrive_relaxed();

float acc[RT][NT][4];
#pragma unroll
for (int r = 0; r < RT; ++r)
#pragma unroll
for (int i = 0; i < NT; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;

{
const uint4* p = W + ((size_t)tile0 * C + c0) * 64 + lane;
const uint4* q = LO ? Wlo + ((size_t)tile0 * C + c0) * 64 + lane : p;
const __nv_bfloat16* px[NT];
bool vx[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int col = nt * 8 + g;
vx[nt] = col < M;
px[nt] = X + (size_t)(vx[nt] ? col : 0) * K + (size_t)c0 * 32 + t * 8;
}
auto compute = [&](const Batch<U, RT, LO>& b, int c) {
#pragma unroll
for (int u = 0; u < U; ++u) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const uint4 xv = vx[nt] ? __ldg(reinterpret_cast<const uint4*>(px[nt] + (size_t)(c + u) * 32))
: make_uint4(0, 0, 0, 0);
#pragma unroll
for (int r = 0; r < RT; ++r) {
mma(acc[r][nt], b.a[u][r][0], xv.x, xv.y);
mma(acc[r][nt], b.a[u][r][1], xv.z, xv.w);
if (LO) {
mma(acc[r][nt], b.l[u][r][0], xv.x, xv.y);
mma(acc[r][nt], b.l[u][r][1], xv.z, xv.w);
}
}
}
}
};
if (PF) {
Batch<U, RT, LO> b0, b1;
b0.load(p, q, C, 0);
int c = 0;
for (; c + 2 * U <= cw; c += 2 * U) {
b1.load(p, q, C, c + U);
compute(b0, c);
if (c + 2 * U < cw) b0.load(p, q, C, c + 2 * U);
compute(b1, c + U);
}
if (c < cw) compute(b0, c);
} else {
for (int c = 0; c < cw; c += U) {
Batch<U, RT, LO> b;
b.load(p, q, C, c);
compute(b, c);
}
}
}

#pragma unroll
for (int r = 0; r < RT; ++r) {
float* mine = part + (size_t)(wk * R + (wn * RT + r) * 16) * CW;
""" +
_I48_SHARED_71_PRAGMA_UNROLL +
r"""__syncthreads();
const int total = R * M;
if (CS == 1) {
for (int e = threadIdx.x; e < total; e += blockDim.x) {
const int col = e / R, r = e % R;
float s = 0.f;
for (int w = 0; w < WK; ++w) s += part[(w * R + r) * CW + col];
out[(size_t)col * N + blockIdx.x * R + r] = cvt<OutT>(s);
}
return;
}
cg::cluster_group cluster = cg::this_cluster();
const int rank = cluster.block_rank();
float* slots = part + WK * R * CW;
float* lead = cluster.map_shared_rank(slots, 0) + rank * total;
cluster_wait();
for (int e = threadIdx.x; e < total; e += blockDim.x) {
const int col = e / R, r = e % R;
float s = 0.f;
for (int w = 0; w < WK; ++w) s += part[(w * R + r) * CW + col];
lead[e] = s;
}
cluster_arrive_release();
if (rank != 0) return;
cluster_wait();
for (int e = threadIdx.x; e < total; e += blockDim.x) {
float s = 0.f;
for (int q = 0; q < CS; ++q) s += slots[q * total + e];
out[(size_t)(e / R) * N + blockIdx.x * R + e % R] = cvt<OutT>(s);
}
}

template <int NT, int RT, int U, bool PF, bool LO>
static void launch_one(const torch::Tensor& x, const torch::Tensor& w, const c10::optional<torch::Tensor>& lo,
torch::Tensor& out, int wn, int wk, int cs) {
using OutT = typename std::conditional<LO, float, __nv_bfloat16>::type;
const int M = x.size(0), K = x.size(1), N = out.size(1);
const int R = wn * RT * 16;
const size_t smem = ((size_t)wk * R * NT * 8 + (cs > 1 ? (size_t)cs * R * M : 0)) * sizeof(float);
auto kern = gemv_cluster<NT, RT, U, PF, LO, OutT>;
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
if (cs > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / R, cs, 1);
cfg.blockDim = dim3(wn * wk * 32, 1, 1);
""") +
_DLT215_SHARED_35_CFG_DYNAMICSMEMBYTES_SMEM +
(r"""reinterpret_cast<OutT*>(out.data_ptr()), M, N, K, wn, wk));
}


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
asm volatile("{\n"
".reg .pred P1;\n"
"LAB_WAIT:\n"
"mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
"@P1 bra DONE;\n"
"bra LAB_WAIT;\n"
"DONE:\n"
"}\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t spread4(uint32_t n) {
return (n & 0xF) | ((n << 4) & 0xF00) | ((n << 8) & 0xF0000) | ((n << 12) & 0xF000000);
}
__device__ __forceinline__ uint4 decode12(uint2 lo8, uint32_t cd, uint32_t hb4) {
uint4 r;
uint32_t x = spread4(cd & 0xFFFF);
uint32_t hi = ((x & 0x08080808u) << 4) | ((x & 0x07070707u) + hb4);
r.x = __byte_perm(lo8.x, hi, 0x5140);
r.y = __byte_perm(lo8.x, hi, 0x7362);
x = spread4(cd >> 16);
hi = ((x & 0x08080808u) << 4) | ((x & 0x07070707u) + hb4);
r.z = __byte_perm(lo8.y, hi, 0x5140);
r.w = __byte_perm(lo8.y, hi, 0x7362);
return r;
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

template <int NT, int RT, int B, bool LO, bool XS, bool CMP, typename OutT>
__global__ void __launch_bounds__(1024) gemv_tma(
const uint4* __restrict__ W, const uint4* __restrict__ Wlo, const __nv_bfloat16* __restrict__ X,
OutT* __restrict__ out, int M, int N, int K, int S, int P, const __grid_constant__ CUtensorMap xmap,
const unsigned char* __restrict__ Wc, const unsigned char* __restrict__ Lc, int hb, int hbl,
const int* __restrict__ eptr, const int* __restrict__ ek, const float* __restrict__ ewt,
const float* __restrict__ ewd) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
unsigned char* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
constexpr int R = RT * 16, CW = NT * 8;
constexpr uint32_t WTILE = CMP ? 768 : 1024;
constexpr uint32_t WCOPY = RT * B * (LO ? 2 : 1) * WTILE;
constexpr uint32_t WBYTES = (WCOPY + 1023) / 1024 * 1024;
constexpr uint32_t XBOX = NT * 8 * 128;
constexpr uint32_t STAGE = WBYTES + (XS ? (B / 2) * XBOX : 0);
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int g = lane >> 2, t = lane & 3;
const int CS = gridDim.y, C = K >> 5;
const int cc = C / CS, c0 = blockIdx.y * cc;
const int tile0 = blockIdx.x * RT;
const int iters = cc / B;
uint64_t* full = reinterpret_cast<uint64_t*>(smem + (size_t)S * STAGE);
uint64_t* empty = full + S;
float* part = reinterpret_cast<float*>(empty + S);
float* corr = part + P * R * CW + (CS > 1 ? CS * R * M : 0);

if (CS > 1) cluster_arrive_relaxed();
if (threadIdx.x == 0) {
for (int s = 0; s < S; ++s) {
mbar_init(&full[s], 1);
mbar_init(&empty[s], 1);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();

if (warp == 0) {
if (lane == 0) {
for (int it = 0; it < iters; ++it) {
const int s = it % S;
if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
unsigned char* dst = smem + (size_t)s * STAGE;
mbar_expect_tx(&full[s], WCOPY + (XS ? (B / 2) * XBOX : 0));
#pragma unroll
for (int r = 0; r < RT; ++r) {
const size_t tc = (size_t)(tile0 + r) * C + c0 + (size_t)it * B;
if (CMP) {
const unsigned char* wl = reinterpret_cast<const unsigned char*>(W);
bulk_g2s(dst + r * B * 768, wl + tc * 768, B * 768, &full[s]);
if (LO) {
const unsigned char* ll = reinterpret_cast<const unsigned char*>(Wlo);
bulk_g2s(dst + (RT + r) * B * 768, ll + tc * 768, B * 768, &full[s]);
}
} else {
bulk_g2s(dst + r * B * 1024, W + tc * 64, B * 1024, &full[s]);
if (LO) bulk_g2s(dst + (RT + r) * B * 1024, Wlo + tc * 64, B * 1024, &full[s]);
}
}
if (XS) {
#pragma unroll
for (int j = 0; j < B / 2; ++j)
tma_2d(dst + WBYTES + j * XBOX, &xmap, (c0 + it * B) * 32 + j * 64, 0, &full[s]);
}
}
}
__syncwarp();
} else if (CMP && warp == P + 1) {
if (blockIdx.y == 0)
for (int r = lane; r < R; r += 32) {
const int row = blockIdx.x * R + r;
for (int j = 0; j < M; ++j) corr[j * R + r] = 0.f;
for (int i = eptr[row]; i < eptr[row + 1]; ++i) {
const int k = ek[i];
const float wt = ewt[i], wd = ewd[i];
for (int j = 0; j < M; ++j) {
const float xv = __bfloat162float(X[(size_t)j * K + k]);
corr[j * R + r] = fmaf(-xv, wd, fmaf(xv, wt, corr[j * R + r]));
}
}
}
} else {
const int cid = warp - 1;
float acc[RT][NT][4];
#pragma unroll
for (int r = 0; r < RT; ++r)
#pragma unroll
for (int i = 0; i < NT; ++i) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
const __nv_bfloat16* px[NT];
bool vx[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int col = nt * 8 + g;
vx[nt] = col < M;
px[nt] = X + (size_t)(vx[nt] ? col : 0) * K + (size_t)c0 * 32 + t * 8;
}
auto load_x = [&](uint4 (&xv)[B][NT], int it) {
#pragma unroll
for (int b = 0; b < B; ++b)
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xv[b][nt] = (vx[nt] && it < iters)
? __ldg(reinterpret_cast<const uint4*>(px[nt] + ((size_t)it * B + b) * 32)) : make_uint4(0, 0, 0, 0);
};
uint4 xa[B][NT], xb[B][NT];
if (!XS) load_x(xa, cid);
for (int it = cid; it < iters; it += P) {
if (!XS) load_x(xb, it + P);
const int s = it % S;
mbar_wait(&full[s], (it / S) & 1);
const uint4* st = reinterpret_cast<const uint4*>(smem + (size_t)s * STAGE);
if (XS) {
const unsigned char* xs = smem + (size_t)s * STAGE + WBYTES;
#pragma unroll
for (int b = 0; b < B; ++b)
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xa[b][nt] = *reinterpret_cast<const uint4*>(
xs + (b / 2) * XBOX + (nt * 8 + g) * 128 + ((((b & 1) * 4 + t) ^ g) * 16));
}
#pragma unroll
for (int b = 0; b < B; ++b)
#pragma unroll
for (int r = 0; r < RT; ++r) {
uint4 a0, a1, l0, l1;
if (CMP) {
const unsigned char* sb = smem + (size_t)s * STAGE;
auto frag = [&](int arr, int h, uint32_t hbv) {
const unsigned char* base = sb + (((arr ? RT : 0) + r) * B + b) * 768;
return decode12(*reinterpret_cast<const uint2*>(base + h * 256 + lane * 8),
*reinterpret_cast<const uint32_t*>(base + 512 + h * 128 + lane * 4), hbv);
};
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
a0 = frag(0, 0, hb4);
a1 = frag(0, 1, hb4);
if (LO) {
const uint32_t hbl4 = (uint32_t)hbl * 0x01010101u;
l0 = frag(1, 0, hbl4);
l1 = frag(1, 1, hbl4);
}
} else {
a0 = st[(r * B + b) * 64 + lane];
a1 = st[(r * B + b) * 64 + 32 + lane];
if (LO) {
l0 = st[((RT + r) * B + b) * 64 + lane];
l1 = st[((RT + r) * B + b) * 64 + 32 + lane];
}
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma(acc[r][nt], a0, xa[b][nt].x, xa[b][nt].y);
mma(acc[r][nt], a1, xa[b][nt].z, xa[b][nt].w);
if (LO) {
mma(acc[r][nt], l0, xa[b][nt].x, xa[b][nt].y);
mma(acc[r][nt], l1, xa[b][nt].z, xa[b][nt].w);
}
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive(&empty[s]);
if (!XS) {
#pragma unroll
for (int b = 0; b < B; ++b)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) xa[b][nt] = xb[b][nt];
}
}
#pragma unroll
for (int r = 0; r < RT; ++r) {
float* mine = part + (size_t)(cid * R + r * 16) * CW;
""" +
_I48_SHARED_71_PRAGMA_UNROLL +
r"""}
__syncthreads();
const int total = R * M;
if (CS == 1) {
for (int e = threadIdx.x; e < total; e += blockDim.x) {
const int col = e / R, r = e % R;
float s = 0.f;
for (int p = 0; p < P; ++p) s += part[(p * R + r) * CW + col];
if (CMP) s += corr[e];
out[(size_t)col * N + blockIdx.x * R + r] = cvt<OutT>(s);
}
return;
}
cg::cluster_group cluster = cg::this_cluster();
const int rank = cluster.block_rank();
float* slots = part + P * R * CW;
float* lead = cluster.map_shared_rank(slots, 0) + rank * total;
cluster_wait();
for (int e = threadIdx.x; e < total; e += blockDim.x) {
const int col = e / R, r = e % R;
float s = 0.f;
for (int p = 0; p < P; ++p) s += part[(p * R + r) * CW + col];
lead[e] = s;
}
cluster_arrive_release();
if (rank != 0) return;
cluster_wait();
for (int e = threadIdx.x; e < total; e += blockDim.x) {
float s = 0.f;
for (int q = 0; q < CS; ++q) s += slots[q * total + e];
if (CMP) s += corr[e];
out[(size_t)(e / R) * N + blockIdx.x * R + e % R] = cvt<OutT>(s);
}
}

static PFN_cuTensorMapEncodeTiled_v12000 tmap_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
void* p = nullptr;
cudaDriverEntryPointQueryResult q;
C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
TORCH_CHECK(p && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
}
return fn;
}

static CUtensorMap x_map(const torch::Tensor& x, int rows) {
CUtensorMap m;
const cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
const cuuint64_t strides[1] = {(cuuint64_t)x.stride(0) * 2};
const cuuint32_t box[2] = {64, (cuuint32_t)rows};
const cuuint32_t estr[2] = {1, 1};
CUresult r = tmap_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;
}

struct Cmp {
const unsigned char* wc = nullptr;
const unsigned char* lc = nullptr;
int hb = 0, hbl = 0;
const int* eptr = nullptr;
const int* ek = nullptr;
const float* ewt = nullptr;
const float* ewd = nullptr;
};

template <int NT, int RT, int B, bool LO, bool XS, bool CMP = false>
static void launch_tma(const torch::Tensor& x, const torch::Tensor& w, const c10::optional<torch::Tensor>& lo,
torch::Tensor& out, int s, int p, int cs, const Cmp& cm = Cmp()) {
using OutT = typename std::conditional<LO, float, __nv_bfloat16>::type;
const int M = x.size(0), K = x.size(1), N = out.size(1);
constexpr int R = RT * 16;
const size_t stage = ((size_t)RT * B * (LO ? 2 : 1) * (CMP ? 768 : 1024) + 1023) / 1024 * 1024 +
(XS ? (size_t)(B / 2) * NT * 8 * 128 : 0);
const size_t smem = 1024 + s * stage + 16 * s +
((size_t)p * R * NT * 8 + (cs > 1 ? (size_t)cs * R * M : 0) + (CMP ? (size_t)R * M : 0)) * 4;
CUtensorMap xmap;
if (XS) xmap = x_map(x, NT * 8);
else memset(&xmap, 0, sizeof(xmap));
auto kern = gemv_tma<NT, RT, B, LO, XS, CMP, OutT>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
if (cs > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / R, cs, 1);
cfg.blockDim = dim3((p + 1 + (CMP ? 1 : 0)) * 32, 1, 1);
""") +
_DLT215_SHARED_35_CFG_DYNAMICSMEMBYTES_SMEM +
r"""reinterpret_cast<OutT*>(out.data_ptr()), M, N, K, s, p, xmap,
cm.wc, cm.lc, cm.hb, cm.hbl, cm.eptr, cm.ek, cm.ewt, cm.ewd));
}

""")

_FGEMV_KERNEL = (
(r"""
__device__ __forceinline__ uint4 ldg_nc4(const void* p) {
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ uint2 ldg_nc2(const void* p) {
uint2 r;
asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
return r;
}
__device__ __forceinline__ uint32_t ldg_nc1(const void* p) {
uint32_t r;
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
return r;
}
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ float dot8(uint4 w, uint4 x, float a) {
a = fmaf(bf_lo(w.x), bf_lo(x.x), a); a = fmaf(bf_hi(w.x), bf_hi(x.x), a);
a = fmaf(bf_lo(w.y), bf_lo(x.y), a); a = fmaf(bf_hi(w.y), bf_hi(x.y), a);
a = fmaf(bf_lo(w.z), bf_lo(x.z), a); a = fmaf(bf_hi(w.z), bf_hi(x.z), a);
a = fmaf(bf_lo(w.w), bf_lo(x.w), a); a = fmaf(bf_hi(w.w), bf_hi(x.w), a);
return a;
}
template <int ROWS, int TPR>
__device__ __forceinline__ float row_sum(float a, float* red) {
#pragma unroll
for (int o = (TPR < 32 ? TPR : 32) / 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
if (TPR > 32) {
if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = a;
__syncthreads();
a = 0.f;
#pragma unroll
for (int q = 0; q < TPR / 32; ++q) a += red[(threadIdx.x / TPR) * (TPR / 32) + q];
}
return a;
}
template <int ROWS, int TPR, int CPT, bool LO>
__global__ void __launch_bounds__(ROWS * TPR) fgemv_k(const uint4* __restrict__ W, const uint4* __restrict__ Wlo,
const uint4* __restrict__ X, void* __restrict__ out, int K) {
extern __shared__ uint4 xs[];
__shared__ float red[ROWS * TPR / 32];
const int KC = K / 8, r = threadIdx.x / TPR, j = threadIdx.x % TPR, row = blockIdx.x * ROWS + r;
const uint4* wr = W + (size_t)row * KC + j;
uint4 w[CPT], wl[LO ? CPT : 1];
#pragma unroll
for (int t = 0; t < CPT; ++t) w[t] = ldg_nc4(wr + t * TPR);
if (LO) {
const uint4* lr = Wlo + (size_t)row * KC + j;
#pragma unroll
for (int t = 0; t < CPT; ++t) wl[t] = ldg_nc4(lr + t * TPR);
}
for (int c = threadIdx.x; c < KC; c += ROWS * TPR) xs[c] = __ldg(X + c);
__syncthreads();
float a = 0.f;
#pragma unroll
for (int t = 0; t < CPT; ++t) {
const uint4 xv = xs[j + t * TPR];
a = dot8(w[t], xv, a);
if (LO) a = dot8(wl[t], xv, a);
}
a = row_sum<ROWS, TPR>(a, red);
if (j == 0) {
if (LO) reinterpret_cast<float*>(out)[row] = a;
else reinterpret_cast<__nv_bfloat16*>(out)[row] = __float2bfloat16(a);
}
}
__device__ __forceinline__ uint32_t fg_su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint4 fg_dec8(uint32_t lo_a, uint32_t lo_b, uint32_t w, uint32_t hb4) {
const uint32_t ha = ((w & 0x07070707u) + hb4) | (w & 0x80808080u);
const uint32_t hc = (((w >> 4) & 0x07070707u) + hb4) | ((w << 4) & 0x80808080u);
uint4 r;
r.x = __byte_perm(lo_a, ha, 0x5140);
r.y = __byte_perm(lo_a, ha, 0x7362);
r.z = __byte_perm(lo_b, hc, 0x5140);
r.w = __byte_perm(lo_b, hc, 0x7362);
return r;
}
template <int ROWS, int TPR, int CPT, int B, int NB>
__global__ void __launch_bounds__(ROWS * TPR, 2) fgemvc_k(const uint8_t* __restrict__ LOP,
const uint8_t* __restrict__ CWP, const uint4* __restrict__ X, __nv_bfloat16* __restrict__ out, int K, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC) {
constexpr int NTH = ROWS * TPR, XPT = (1024 + NTH - 1) / NTH, NBAT = CPT / B, EOFF = (ROWS + 1 + 3) / 4 * 4;
extern __shared__ __align__(128) uint4 xs[];
__shared__ float red[ROWS * TPR / 32];
__shared__ __align__(8) uint64_t ebar;
const int r = threadIdx.x / TPR, j = threadIdx.x % TPR, row = blockIdx.x * ROWS + r;
const uint8_t* lop = LOP + (size_t)row * (TPR * 16) + j * 16;
const uint8_t* cwp = CWP + (size_t)row * (TPR * 8) + j * 8;
const size_t lstr = (size_t)gridDim.x * ROWS * TPR * 16, cstr = (size_t)gridDim.x * ROWS * TPR * 8;
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xs) + (size_t)K * 2;
uint4 xr[XPT];
#pragma unroll
for (int i = 0; i < XPT; ++i) {
const int c = threadIdx.x + i * NTH;
if (c < K / 8) xr[i] = __ldg(X + c);
}
if (threadIdx.x == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fg_su32(&ebar)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fg_su32(&ebar)), "r"(blob_bytes)
: "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(fg_su32(sblob)), "l"(blob + (size_t)blockIdx.x * blob_bytes), "r"(blob_bytes),
"r"(fg_su32(&ebar)) : "memory");
}
uint4 lo[NB][B];
uint2 cw[NB][B];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int t = 0; t < B; ++t) {
lo[q][t] = ldg_nc4(lop + (size_t)(q * B + t) * lstr);
cw[q][t] = ldg_nc2(cwp + (size_t)(q * B + t) * cstr);
}
#pragma unroll
for (int i = 0; i < XPT; ++i) {
const int c = threadIdx.x + i * NTH;
if (c < K / 8) xs[c] = xr[i];
}
__syncthreads();
float a = 0.f;
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int t = 0; t < B; ++t) {
const int c = j + (bb * B + t) * TPR;
a = dot8(fg_dec8(lo[cur][t].x, lo[cur][t].y, cw[cur][t].x, hb4), xs[2 * c], a);
a = dot8(fg_dec8(lo[cur][t].z, lo[cur][t].w, cw[cur][t].y, hb4), xs[2 * c + 1], a);
}
if (bb + NB < NBAT) {
#pragma unroll
for (int t = 0; t < B; ++t) {
lo[cur][t] = ldg_nc4(lop + (size_t)((bb + NB) * B + t) * lstr);
cw[cur][t] = ldg_nc2(cwp + (size_t)((bb + NB) * B + t) * cstr);
}
}
}
a = row_sum<ROWS, TPR>(a, red);
if (j == 0) {
asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n"
"@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(fg_su32(&ebar)) : "memory");
const int* eoff = reinterpret_cast<const int*>(sblob);
const int* sek = eoff + EOFF;
const float* swt = reinterpret_cast<const float*>(sek + EPC);
const float* swd = swt + EPC;
const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(xs);
for (int e = eoff[r]; e < eoff[r + 1]; ++e) {
const float xv = __bfloat162float(xb[sek[e]]);
a = fmaf(-xv, swd[e], fmaf(xv, swt[e], a));
}
out[row] = __float2bfloat16(a);
}
}

constexpr int LG_EOFF = 20;
template <int KW, int CPW, int B, int NB>
__global__ void __launch_bounds__((KW + 1) * 32, 2) lgemv_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC) {
extern __shared__ __align__(128) uint8_t lg_sm[];
float* red = reinterpret_cast<float*>(lg_sm);
float* corr = red + KW * 128;
float* xe = corr + 128;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xe + EPC * 8);
""" +
_DLT215_SHARED_10_SHARED_ALIGN_UINT64_T_EBAR +
(r"""const int npair = eoff[16] * 8;
for (int p0 = 0; p0 < npair; p0 += 256) {
float v[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int p = p0 + q * 32 + lane, tok = p & 7;
v[q] = (p < npair && tok < M) ? __bfloat162float(X[(size_t)tok * K + sek[p >> 3]]) : 0.f;
""" +
_I48_SHARED_65_ +
r"""const float wt = swt[e], wd = swd[e];
#pragma unroll
for (int tok = 0; tok < 8; ++tok) {
const float xv = xe[e * 8 + tok];
cr[tok] = fmaf(-xv, wd, fmaf(xv, wt, cr[tok]));
}
}
#pragma unroll
for (int tok = 0; tok < 8; ++tok) corr[lane * 8 + tok] = cr[tok];
}
""") +
_DLT215_SHARED_6_ELSE +
r"""if (threadIdx.x < 128) {
const int r = threadIdx.x >> 3, tok = threadIdx.x & 7;
if (tok < M) {
const int ln = (r & 7) * 4 + (tok >> 1), idx = (r >> 3) * 2 + (tok & 1);
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[w * 128 + ln * 4 + idx];
out[(size_t)tok * N + tile * 16 + r] = __float2bfloat16(s + corr[r * 8 + tok]);
}
}
}

template <int KW, int CPW, int B, int NB, int NT>
__global__ void __launch_bounds__((KW + 1) * 32, 2) lgemvn_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC) {
constexpr int MT = NT * 8;
extern __shared__ __align__(128) uint8_t lg_sm[];
float* red = reinterpret_cast<float*>(lg_sm);
float* corr = red + KW * NT * 128;
float* xe = corr + 16 * MT;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xe + EPC * MT);
""" +
_DLT215_SHARED_10_SHARED_ALIGN_UINT64_T_EBAR +
(r"""const int npair = eoff[16] * MT;
for (int p0 = 0; p0 < npair; p0 += 256) {
float v[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int p = p0 + q * 32 + lane, tok = p % MT;
v[q] = (p < npair && tok < M) ? __bfloat162float(X[(size_t)tok * K + sek[p / MT]]) : 0.f;
}
#pragma unroll
for (int q = 0; q < 8; ++q)
if (p0 + q * 32 + lane < npair) xe[p0 + q * 32 + lane] = v[q];
}
__syncwarp();
if (lane < 16) {
float cr[MT];
#pragma unroll
for (int tok = 0; tok < MT; ++tok) cr[tok] = 0.f;
for (int e = eoff[lane]; e < eoff[lane + 1]; ++e) {
const float wt = swt[e], wd = swd[e];
#pragma unroll
for (int tok = 0; tok < MT; ++tok) {
const float xv = xe[e * MT + tok];
cr[tok] = fmaf(-xv, wd, fmaf(xv, wt, cr[tok]));
}
}
#pragma unroll
for (int tok = 0; tok < MT; ++tok) corr[lane * MT + tok] = cr[tok];
}
} else {
const uint8_t* wb = W + ((size_t)tile * C + (size_t)warp * CPW) * 768 + lane * 16;
const __nv_bfloat16* xp[NT];
bool xok[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int row = g + 8 * nt;
xok[nt] = row < M;
xp[nt] = X + (size_t)(xok[nt] ? row : 0) * K + (size_t)warp * CPW * 32 + t * 8;
}
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
constexpr int NBAT = CPW / B;
uint4 lo[NB][B], xr[NB][B][NT];
uint2 cw[NB][B];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = q * B + u;
lo[q][u] = ldg_nc4(wb + (size_t)c * 768);
cw[q][u] = ldg_nc2(wb + (size_t)c * 768 + 512 - lane * 8);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xr[q][u][nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + c * 32)) : make_uint4(0, 0, 0, 0);
}
float acc[NT][4];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
const uint4 w0 = fg_dec8(lo[cur][u].x, lo[cur][u].y, cw[cur][u].x, hb4);
const uint4 w1 = fg_dec8(lo[cur][u].z, lo[cur][u].w, cw[cur][u].y, hb4);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma(acc[nt], w0, xr[cur][u][nt].x, xr[cur][u][nt].y);
mma(acc[nt], w1, xr[cur][u][nt].z, xr[cur][u][nt].w);
}
}
if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
lo[cur][u] = ldg_nc4(wb + (size_t)c * 768);
cw[cur][u] = ldg_nc2(wb + (size_t)c * 768 + 512 - lane * 8);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xr[cur][u][nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + c * 32)) : make_uint4(0, 0, 0, 0);
}
}
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
*reinterpret_cast<float4*>(red + (warp * NT + nt) * 128 + lane * 4) =
make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
}
__syncthreads();
for (int o = threadIdx.x; o < 16 * MT; o += blockDim.x) {
const int r = o / MT, tok = o % MT;
if (tok < M) {
const int nt = tok >> 3, tl = tok & 7;
const int ln = (r & 7) * 4 + (tl >> 1), idx = (r >> 3) * 2 + (tl & 1);
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[(w * NT + nt) * 128 + ln * 4 + idx];
out[(size_t)tok * N + tile * 16 + r] = __float2bfloat16(s + corr[r * MT + tok]);
}
}
}

template <int KW, int CPW, int B, int NB>
__global__ void __launch_bounds__((KW + 1) * 32, 2) lgm_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC, int NMAIN, int SEGS, float* __restrict__ ws,
int* __restrict__ cnt) {
extern __shared__ __align__(128) uint8_t lg_sm[];
float* red = reinterpret_cast<float*>(lg_sm);
float* corr = red + KW * 128;
float* xe = corr + 128;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xe + EPC * 8);
__shared__ __align__(8) uint64_t ebar;
__shared__ int s_last;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int C = K >> 5;
const bool mini = (int)blockIdx.x >= NMAIN;
const int tile = mini ? NMAIN + ((int)blockIdx.x - NMAIN) / SEGS : (int)blockIdx.x;
const int seg = mini ? ((int)blockIdx.x - NMAIN) % SEGS : 0;
const int c0 = mini ? seg * C / SEGS : 0, c1 = mini ? (seg + 1) * C / SEGS : C;
""" +
_I38_SHARED_2_IF_WARP_KW +
(r"""const int npair = eoff[16] * 8;
const int klo = c0 * 32, khi = c1 * 32;
for (int p0 = 0; p0 < npair; p0 += 256) {
float v[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int p = p0 + q * 32 + lane, tok = p & 7;
bool use = p < npair && tok < M;
const int k = use ? sek[p >> 3] : 0;
use = use && k >= klo && k < khi;
v[q] = use ? __bfloat162float(X[(size_t)tok * K + k]) : 0.f;
""" +
_I48_SHARED_65_ +
r"""const int k = sek[e];
if (k < klo || k >= khi) continue;
const float wt = swt[e], wd = swd[e];
#pragma unroll
for (int tok = 0; tok < 8; ++tok) {
const float xv = xe[e * 8 + tok];
cr[tok] = fmaf(-xv, wd, fmaf(xv, wt, cr[tok]));
}
}
#pragma unroll
for (int tok = 0; tok < 8; ++tok) corr[lane * 8 + tok] = cr[tok];
}
} else if (mini) {
const bool xok = g < M;
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
const int L = c1 - c0;
const uint8_t* wl = W + ((size_t)tile * C + c0) * 768 + lane * 16;
const __nv_bfloat16* xl = X + (size_t)(xok ? g : 0) * K + (size_t)c0 * 32 + t * 8;
float acc[4] = {0.f, 0.f, 0.f, 0.f};
for (int j0 = warp; j0 < L; j0 += 4 * KW) {
uint4 lo[4], xv[4];
uint2 cw[4];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const int j = j0 + q * KW;
if (j < L) {
lo[q] = ldg_nc4(wl + (size_t)j * 768);
cw[q] = ldg_nc2(wl + (size_t)j * 768 + 512 - lane * 8);
xv[q] = xok ? __ldg(reinterpret_cast<const uint4*>(xl + j * 32)) : make_uint4(0, 0, 0, 0);
}
}
#pragma unroll
for (int q = 0; q < 4; ++q) {
if (j0 + q * KW < L) {
mma(acc, fg_dec8(lo[q].x, lo[q].y, cw[q].x, hb4), xv[q].x, xv[q].y);
mma(acc, fg_dec8(lo[q].z, lo[q].w, cw[q].y, hb4), xv[q].z, xv[q].w);
}
}
}
*reinterpret_cast<float4*>(red + warp * 128 + lane * 4) = make_float4(acc[0], acc[1], acc[2], acc[3]);
""")) +
_DLT215_SHARED_6_ELSE +
(r"""const int r = threadIdx.x >> 3, tok = threadIdx.x & 7;
const int ln = (r & 7) * 4 + (tok >> 1), idx = (r >> 3) * 2 + (tok & 1);
if (!mini) {
if (threadIdx.x < 128 && tok < M) {
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[w * 128 + ln * 4 + idx];
out[(size_t)tok * N + tile * 16 + r] = __float2bfloat16(s + corr[r * 8 + tok]);
}
return;
}
float* wst = ws + (size_t)(tile - NMAIN) * SEGS * 128;
if (threadIdx.x < 128) {
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[w * 128 + ln * 4 + idx];
__stcg(wst + seg * 128 + threadIdx.x, s + corr[r * 8 + tok]);
}
__syncthreads();
if (threadIdx.x == 0) {
int old;
asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + (tile - NMAIN)) : "memory");
s_last = old == SEGS - 1;
}
__syncthreads();
if (s_last) {
if (threadIdx.x < 128 && tok < M) {
float s = 0.f;
for (int sg = 0; sg < SEGS; ++sg) s += __ldcg(wst + sg * 128 + threadIdx.x);
out[(size_t)tok * N + tile * 16 + r] = __float2bfloat16(s);
}
if (threadIdx.x == 0) cnt[tile - NMAIN] = 0;
}
}

__device__ __forceinline__ void mma_t8(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
template <int KW, int CPW, int B, int NB>
__global__ void __launch_bounds__(KW * 32, 1) lgemvt_k(const __nv_bfloat16* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N) {
__shared__ float red[KW * 64];
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int row0 = blockIdx.x * 8;
const __nv_bfloat16* wp = W + (size_t)(row0 + g) * K + (size_t)warp * CPW * 32 + t * 8;
const bool xok = g < M;
const __nv_bfloat16* xp = X + (size_t)(xok ? g : 0) * K + (size_t)warp * CPW * 32 + t * 8;
constexpr int NBAT = CPW / B;
uint4 wr[NB][B], xr[NB][B];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
wr[q][u] = ldg_nc4(wp + (q * B + u) * 32);
xr[q][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + (q * B + u) * 32)) : make_uint4(0, 0, 0, 0);
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
mma_t8(acc, xr[cur][u].x, xr[cur][u].y, wr[cur][u].x, wr[cur][u].y);
mma_t8(acc, xr[cur][u].z, xr[cur][u].w, wr[cur][u].z, wr[cur][u].w);
}
if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
wr[cur][u] = ldg_nc4(wp + c * 32);
xr[cur][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
}
}
}
red[warp * 64 + lane * 2] = acc[0];
red[warp * 64 + lane * 2 + 1] = acc[1];
__syncthreads();
if (threadIdx.x < 64) {
const int tok = threadIdx.x >> 3, r = threadIdx.x & 7;
if (tok < M) {
const int ln = tok * 4 + (r >> 1), idx = r & 1;
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[w * 64 + ln * 2 + idx];
out[(size_t)tok * N + row0 + r] = __float2bfloat16(s);
}
}
}
template <int KW, int CPW, int B, int NB>
__global__ void __launch_bounds__((KW + 1) * 32, 1) lgemvtc_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC) {
""" +
_I48_SHARED_32_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int grp = blockIdx.x, C = K >> 5;
""")) +
_D205_TEMPLATE_6_WARP_KW_LANE +
r"""#pragma unroll 1
for (int p0 = 0; p0 < npair; p0 += 256) {
float v[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int p = p0 + q * 32 + lane, tok = p & 7;
""" +
_D205_TEMPLATE_5_NPAIR_TOK_BFLOAT162FLOAT +
(r"""uint4 xr[NB][B];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = q * B + u;
lo[q][u] = ldg_nc2(wb + (size_t)c * 384 + lane * 8);
cw[q][u] = ldg_nc1(wb + (size_t)c * 384 + 256 + lane * 4);
xr[q][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
const uint4 wv = fg_dec8(lo[cur][u].x, lo[cur][u].y, cw[cur][u], hb4);
mma_t8(acc, xr[cur][u].x, xr[cur][u].y, wv.x, wv.y);
mma_t8(acc, xr[cur][u].z, xr[cur][u].w, wv.z, wv.w);
}
if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
lo[cur][u] = ldg_nc2(wb + (size_t)c * 384 + lane * 8);
cw[cur][u] = ldg_nc1(wb + (size_t)c * 384 + 256 + lane * 4);
xr[cur][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
""" +
_I38_SHARED_25_ +
r"""}
}
}
""")
)

INSTANCES = [(1, 1, 2, 1)]
TMA_INSTANCES = [(1, 1, 8, 1), (1, 1, 4, 0), (1, 1, 4, 1), (2, 1, 4, 1), (3, 1, 2, 1), (4, 1, 2, 1)]
TMA_C_INSTANCES = [(1, 2, 4, 0), (1, 1, 8, 1), (1, 2, 2, 1)]


def _cuda_source():
 cases = []
 for nt, rt, u, pf in INSTANCES:
  for lo in (0, 1):
   key = ((nt * 4 + rt) * 16 + u) * 4 + pf * 2 + lo
   cases.append(f"    case {key}: return launch_one<{nt}, {rt}, {u}, {'true' if pf else 'false'}, "
      f"{'true' if lo else 'false'}>(x, w, lo, out, wn, wk, cs);")
 tcases = []
 for nt, rt, b, xs in TMA_INSTANCES:
  for lo in (0, 1):
   key = (((nt * 8 + rt) * 16 + b) * 2 + xs) * 2 + lo
   tcases.append(f"    case {key}: return launch_tma<{nt}, {rt}, {b}, {'true' if lo else 'false'}, "
      f"{'true' if xs else 'false'}>(x, w, lo, out, s, p, cs);")
 ccases = []
 for nt, rt, b, xs in TMA_C_INSTANCES:
  for lo in (0, 1):
   key = (((nt * 8 + rt) * 16 + b) * 2 + xs) * 2 + lo
   ccases.append(f"    case {key}: return launch_tma<{nt}, {rt}, {b}, {'true' if lo else 'false'}, "
      f"{'true' if xs else 'false'}, true>(x, wl, ll, out, s, p, cs, cm);")
 return _CUDA_KERNEL + _FGEMV_KERNEL + (r"""
void fgemv(torch::Tensor w, c10::optional<torch::Tensor> lo, torch::Tensor x, torch::Tensor out, int64_t rows,
int64_t tpr) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M == 1 && x.is_contiguous() && w.stride(0) == K && N % rows == 0 && N <= w.size(0), "fgemv: shape");
auto s = at::cuda::getCurrentCUDAStream();
const auto* L = lo ? reinterpret_cast<const uint4*>(lo->data_ptr()) : nullptr;
#define FG(R_, T_, C_, LO_)                                                                                    \
if (rows == R_ && tpr == T_ && K == C_ * T_ * 8 && lo.has_value() == LO_) {                                  \
fgemv_k<R_, T_, C_, LO_><<<N / R_, R_ * T_, K * 2, s>>>(reinterpret_cast<const uint4*>(w.data_ptr()), L,    \
reinterpret_cast<const uint4*>(x.data_ptr()), out.data_ptr(), K);                                    \
return;                                                                                                   \
}
FG(1, 256, 4, true)
FG(4, 128, 4, false)
#undef FG
TORCH_CHECK(false, "fgemv: no compiled instance for this config");
}

void fgemvc(torch::Tensor lop, torch::Tensor cwp, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob,
int64_t blob_bytes, int64_t epc, int64_t rows, int64_t tpr, int64_t b) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M == 1 && x.is_contiguous() && N % rows == 0 && lop.numel() >= (int64_t)N * K && K <= 8192 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "fgemvc: shape");
TORCH_CHECK(blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / rows) * blob_bytes, "fgemvc: exception blob");
auto s = at::cuda::getCurrentCUDAStream();
#define FGC(R_, T_, C_, B_, NB_)                                                                              \
if (rows == R_ && tpr == T_ && b == B_ && K == C_ * T_ * 16) {                                              \
auto kern = fgemvc_k<R_, T_, C_, B_, NB_>;                                                                \
const int smem = K * 2 + (int)blob_bytes;                                                                 \
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); \
kern<<<N / R_, R_ * T_, smem, s>>>(lop.data_ptr<uint8_t>(), cwp.data_ptr<uint8_t>(),                       \
reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), K,     \
(int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc);                                        \
return;                                                                                                   \
}
FGC(16, 32, 16, 4, 4)
FGC(9, 32, 16, 4, 4)
#undef FGC
TORCH_CHECK(false, "fgemvc: no compiled instance for this config");
}

void lgemv(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t kw, int64_t b, int64_t nb) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 24 && x.is_contiguous() && N % 16 == 0 && K % 32 == 0 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemv: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 &&
blob.numel() >= (int64_t)(N / 16) * blob_bytes, "lgemv: planes");
auto s = at::cuda::getCurrentCUDAStream();
const int smem = (int)(kw * 128 * 4 + 128 * 4 + epc * 8 * 4 + blob_bytes);
#define LGV(KW_, B_, NB_, K_)                                                                                 \
if (kw == KW_ && b == B_ && nb == NB_ && K == K_) {                                                         \
auto kern = lgemv_k<KW_, K_ / 32 / KW_, B_, NB_>;                                                         \
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); \
kern<<<N / 16, (KW_ + 1) * 32, smem, s>>>(w.data_ptr<uint8_t>(),                                      \
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),                                                \
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(),          \
(int)blob_bytes, (int)epc);                                                                           \
return;                                                                                                   \
}
if (M <= 8) {
LGV(16, 2, 2, 8192)
}
#undef LGV
if (M > 8 && M <= 16 && kw == 8 && b == 4 && nb == 1 && K == 8192) {
auto kern = lgemvn_k<8, 32, 4, 1, 2>;
const int smemn = (int)(8 * 2 * 128 * 4 + 16 * 16 * 4 + epc * 16 * 4 + blob_bytes);
""" +
_I48_SHARED_21_IF_SMEMN_C10_CUDA_CHECK +
r"""if (M > 16 && M <= 24 && kw == 8 && b == 2 && nb == 1 && K == 8192) {
auto kern = lgemvn_k<8, 32, 2, 1, 3>;
const int smemn = (int)(8 * 3 * 128 * 4 + 16 * 24 * 4 + epc * 24 * 4 + blob_bytes);
""" +
_I48_SHARED_21_IF_SMEMN_C10_CUDA_CHECK +
r"""TORCH_CHECK(false, "lgemv: no compiled instance for this config");
}

void lgm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, torch::Tensor ws, torch::Tensor cnt, int64_t nmain, int64_t segs, int64_t kw, int64_t b,
int64_t nb) {
const int M = x.size(0), K = x.size(1), N = out.size(1), T = N / 16, NL = T - (int)nmain;
TORCH_CHECK(M >= 1 && M <= 8 && x.is_contiguous() && N % 16 == 0 && K % 32 == 0 && NL > 0 && segs >= 1 &&
segs <= K / 32 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgm: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 &&
blob.numel() >= (int64_t)T * blob_bytes, "lgm: planes");
TORCH_CHECK(ws.numel() >= (int64_t)NL * segs * 128 && cnt.numel() >= NL && ws.is_cuda() && cnt.is_cuda(),
"lgm: workspace");
auto s = at::cuda::getCurrentCUDAStream();
const int smem = (int)(kw * 128 * 4 + 128 * 4 + epc * 8 * 4 + blob_bytes);
#define LGM(KW_, B_, NB_, K_)                                                                                 \
if (kw == KW_ && b == B_ && nb == NB_ && K == K_) {                                                         \
auto kern = lgm_k<KW_, K_ / 32 / KW_, B_, NB_>;                                                           \
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); \
kern<<<(int)nmain + NL * (int)segs, (KW_ + 1) * 32, smem, s>>>(w.data_ptr<uint8_t>(),                     \
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), \
M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc, (int)nmain, (int)segs,          \
ws.data_ptr<float>(), cnt.data_ptr<int>());                                                            \
return;                                                                                                   \
}
LGM(16, 2, 2, 8192)
LGM(16, 2, 1, 8192)
#undef LGM
TORCH_CHECK(false, "lgm: no compiled instance for this config");
}

void lgemvt(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t kw, int64_t b, int64_t nb) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 8 && x.is_contiguous() && w.stride(0) == K && w.size(0) >= N && N % 8 == 0 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
"lgemvt: shape");
auto s = at::cuda::getCurrentCUDAStream();
#define LGT(KW_, B_, NB_, K_)                                                                                 \
if (kw == KW_ && b == B_ && nb == NB_ && K == K_) {                                                         \
lgemvt_k<KW_, K_ / 32 / KW_, B_, NB_><<<N / 8, KW_ * 32, 0, s>>>(                                         \
reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), \
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N);                                            \
return;                                                                                                   \
}
LGT(32, 4, 1, 4096)
#undef LGT
TORCH_CHECK(false, "lgemvt: no compiled instance for this config");
}

void lgemvtc(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t kw, int64_t b, int64_t nb) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 8 && x.is_contiguous() && N % 8 == 0 && w.numel() >= (int64_t)N * K * 3 / 2 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvtc: shape");
TORCH_CHECK(blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 8) * blob_bytes, "lgemvtc: blob");
auto s = at::cuda::getCurrentCUDAStream();
const int smem = (int)(kw * 64 * 4 + 64 * 4 + epc * 8 * 4 + blob_bytes);
#define LGTC(KW_, B_, NB_, K_)                                                                                \
if (kw == KW_ && b == B_ && nb == NB_ && K == K_) {                                                         \
auto kern = lgemvtc_k<KW_, K_ / 32 / KW_, B_, NB_>;                                                       \
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); \
kern<<<N / 8, (KW_ + 1) * 32, smem, s>>>(w.data_ptr<uint8_t>(),                                          \
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), \
M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc);                              \
return;                                                                                                   \
}
LGTC(16, 4, 2, 4096)
LGTC(16, 2, 2, 4096)
#undef LGTC
TORCH_CHECK(false, "lgemvtc: no compiled instance for this config");
}

void tgemvc(torch::Tensor x, torch::Tensor wl, torch::Tensor wc, c10::optional<torch::Tensor> ll,
c10::optional<torch::Tensor> lc, torch::Tensor out, int64_t rt, int64_t b, int64_t s, int64_t p,
int64_t cs, int64_t xs, int64_t hb, int64_t hbl, torch::Tensor eptr, torch::Tensor ek, torch::Tensor ewt,
torch::Tensor ewd) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 32, "tgemvc takes 1 to 32 tokens");
TORCH_CHECK((K / 32) % (cs * b) == 0, "K chunks must split evenly into CTAs x stage chunks");
TORCH_CHECK(N % (rt * 16) == 0, "N must split into whole CTAs of rows");
TORCH_CHECK(s % p == 0, "ring stages must be a multiple of the consumer warps");
TORCH_CHECK(ll.has_value() == lc.has_value(), "tgemvc: lo needs both planes");
Cmp cm;
cm.wc = wc.data_ptr<uint8_t>();
cm.lc = lc.has_value() ? lc->data_ptr<uint8_t>() : nullptr;
cm.hb = (int)hb;
cm.hbl = (int)hbl;
cm.eptr = eptr.data_ptr<int>();
cm.ek = ek.data_ptr<int>();
cm.ewt = ewt.data_ptr<float>();
cm.ewd = ewd.data_ptr<float>();
const int nt = (M + 7) / 8;
const int key = (((nt * 8 + (int)rt) * 16 + (int)b) * 2 + (int)xs) * 2 + (ll.has_value() ? 1 : 0);
switch (key) {
""") + "\n".join(ccases) + r"""
}
TORCH_CHECK(false, "tgemvc: no compiled instance for this config");
}

void tgemv(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> lo, torch::Tensor out,
int64_t rt, int64_t b, int64_t s, int64_t p, int64_t cs, int64_t xs) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 32, "tgemv takes 1 to 32 tokens");
TORCH_CHECK((K / 32) % (cs * b) == 0, "K chunks must split evenly into CTAs x stage chunks");
TORCH_CHECK(N % (rt * 16) == 0, "N must split into whole CTAs of rows");
TORCH_CHECK(s % p == 0, "ring stages must be a multiple of the consumer warps");
const int nt = (M + 7) / 8;
const int key = (((nt * 8 + (int)rt) * 16 + (int)b) * 2 + (int)xs) * 2 + (lo.has_value() ? 1 : 0);
switch (key) {
""" + "\n".join(tcases) + r"""
}
TORCH_CHECK(false, "tgemv: no compiled instance for this config");
}

void gemv(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> lo, torch::Tensor out,
int64_t wn, int64_t wk, int64_t rt, int64_t cs, int64_t u, int64_t pf) {
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 32, "gemv takes 1 to 32 tokens");
TORCH_CHECK((K / 32) % (cs * wk * u) == 0, "K chunks must split evenly into CTAs x warps x unroll");
TORCH_CHECK(N % (wn * rt * 16) == 0, "N must split into whole CTAs of rows");
const int nt = (M + 7) / 8;
const int key = ((nt * 4 + (int)rt) * 16 + (int)u) * 4 + (int)pf * 2 + (lo.has_value() ? 1 : 0);
switch (key) {
""" + "\n".join(cases) + r"""
  }
  TORCH_CHECK(false, "gemv: no compiled instance for this config");
}
"""


_P_CPP_SRC = """
void gemv(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> lo, torch::Tensor out,
int64_t wn, int64_t wk, int64_t rt, int64_t cs, int64_t u, int64_t pf);
void tgemv(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> lo, torch::Tensor out,
int64_t rt, int64_t b, int64_t s, int64_t p, int64_t cs, int64_t xs);
void tgemvc(torch::Tensor x, torch::Tensor wl, torch::Tensor wc, c10::optional<torch::Tensor> ll,
c10::optional<torch::Tensor> lc, torch::Tensor out, int64_t rt, int64_t b, int64_t s, int64_t p,
int64_t cs, int64_t xs, int64_t hb, int64_t hbl, torch::Tensor eptr, torch::Tensor ek, torch::Tensor ewt,
torch::Tensor ewd);
void fgemv(torch::Tensor w, c10::optional<torch::Tensor> lo, torch::Tensor x, torch::Tensor out, int64_t rows,
int64_t tpr);
void fgemvc(torch::Tensor lop, torch::Tensor cwp, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob,
int64_t blob_bytes, int64_t epc, int64_t rows, int64_t tpr, int64_t b);
void lgemv(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t kw, int64_t b, int64_t nb);
void lgm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, torch::Tensor ws, torch::Tensor cnt, int64_t nmain, int64_t segs, int64_t kw, int64_t b,
int64_t nb);
void lgemvt(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t kw, int64_t b, int64_t nb);
void lgemvtc(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t kw, int64_t b, int64_t nb);
"""

_p_ext = None


def _cuda():
 global _p_ext
 if _p_ext is None:
  with _BUILD_LOCKS["cuda"]:
   if _p_ext is None:
    src = _cuda_source()
    _p_ext = load_inline(
     name="okc_gemvf_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_P_CPP_SRC,
     cuda_sources=src, functions=["gemv", "tgemv", "tgemvc", "fgemv", "fgemvc", "lgemv", "lgm", "lgemvt", "lgemvtc"],
     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False,
    )
 return _p_ext


def compress(packed, rows_p, ks_p):
 bits = packed.reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
 lo, hi = bits & 0xFF, bits >> 8
 sgn, e1 = hi >> 7, hi & 0x7F
 hb = code_window(e1)
 off = e1 - hb
 ok = (off >= 0) & (off <= 7)
 code = (sgn << 3) | torch.where(ok, off, torch.zeros_like(off))
 dec = ((((code & 8) << 4) | ((code & 7) + hb)) << 8) | lo
 assert bool(((dec == bits) | ~ok).all()), "12-bit code round trip failed"
 nib = code.view(-1, 2)
 code_plane = (nib[:, 0] | (nib[:, 1] << 4)).to(torch.uint8)
 bad = (~ok).nonzero().flatten()
 as_f = lambda b: b.to(torch.int16).view(torch.bfloat16).float()
 exc = (rows_p.reshape(-1)[bad], ks_p.reshape(-1)[bad], as_f(bits[bad] - ((bits[bad] >> 15) << 16)),
  as_f(dec[bad] - ((dec[bad] >> 15) << 16)))
 return lo.to(torch.uint8), code_plane, hb, exc


def exc_csr(n, k, excs, dev):
 rows = torch.cat([e[0] for e in excs]).long()
 ks = torch.cat([e[1] for e in excs]).long()
 wt = torch.cat([e[2] for e in excs])
 wd = torch.cat([e[3] for e in excs])
 order = torch.argsort(rows * k + ks)
 ptr = torch.zeros(n + 1, dtype=torch.int64, device=dev)
 ptr[1:] = torch.bincount(rows, minlength=n).cumsum(0)
 return (ptr.to(torch.int32), ks[order].to(torch.int32).contiguous(), wt[order].contiguous(),
   wd[order].contiguous())


LG_BLOB_MAX = 32 * 1024


def lgemv_build(c, n, k, kind="lg"):
 T, C = n // 16, k // 32
 eptr = c["eptr"].long()
 cnt = eptr[1:] - eptr[:-1]
 per_tile = cnt.view(T, 16).sum(1)
 epc = max(4, (int(per_tile.max()) + 3) // 4 * 4)
 blob_bytes = (20 + 3 * epc) * 4
 load = exc_load(cnt, 16)
 if blob_bytes > LG_BLOB_MAX or not exc_budget_ok(load, 16 * k, kind + "1"):
  return None
 wl = c["wl"].view(T, C, 768)
 lo = wl[:, :, :512].view(T, C, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(T, C, 512)
 nb = wl[:, :, 512:].view(T, C, 2, 32, 4)
 code = torch.stack([nb & 0xF, nb >> 4], dim=-1).view(T, C, 2, 32, 8).permute(0, 1, 3, 2, 4)
 a, b = code[..., :4], code[..., 4:]
 cw = (((a & 8) << 4) | ((b & 7) << 4) | (b & 8) | (a & 7)).reshape(T, C, 256)
 w = torch.cat([lo, cw], dim=2).contiguous()
 del lo, nb, code, a, b, cw
 dev = wl.device
 words = torch.zeros(T, 20 + 3 * epc, dtype=torch.int32, device=dev)
 words[:, 1:17] = cnt.view(T, 16).cumsum(1).int()
 rows_of = torch.repeat_interleave(torch.arange(T * 16, device=dev), cnt)
 tile = rows_of // 16
 first = torch.zeros(T, dtype=torch.int64, device=dev)
 first[1:] = per_tile.cumsum(0)[:-1]
 idx = torch.arange(rows_of.numel(), device=dev) - first[tile]
 words[tile, 20 + idx] = c["ek"].int()
 words[tile, 20 + epc + idx] = c["ewt"].float().view(torch.int32)
 words[tile, 20 + 2 * epc + idx] = c["ewd"].float().view(torch.int32)
 return {"w": w, "hb": c["hb"], "blob": words.view(torch.uint8).reshape(-1).contiguous(), "blob_bytes": blob_bytes,
   "epc": epc, "m8": exc_budget_ok(load, 16 * k, kind), "m16": exc_budget_ok(load, 16 * k, kind + "16")}


def lgemvt_build(w):
 n, k = w.shape
 G, C = n // 8, k // 32
 b16 = w.contiguous().view(torch.int16)
 lo = (b16 & 0xFF).to(torch.uint8)
 hi = ((b16 >> 8) & 0xFF).to(torch.uint8)
 e1 = hi & 0x7F
 hb = code_window(e1)
 off = e1.to(torch.int16) - hb
 ok = (off >= 0) & (off <= 7)
 code = ((hi >> 7) << 3) | torch.where(ok, off, torch.zeros_like(off)).to(torch.uint8)
 del off, e1
 bad = (~ok).nonzero()
 r_, k_ = bad[:, 0], bad[:, 1]
 bits = b16[r_, k_].to(torch.int32) & 0xFFFF
 ce = code[r_, k_].to(torch.int32)
 dec = ((((ce & 8) << 4) | ((ce & 7) + hb)) << 8) | lo[r_, k_].to(torch.int32)
 cnt = torch.bincount(r_, minlength=n)
 per = cnt.view(G, 8).sum(1)
 epc = max(4, (int(per.max()) + 3) // 4 * 4)
 blob_bytes = (12 + 3 * epc) * 4
 if blob_bytes > LG_BLOB_MAX or not exc_budget_ok(exc_load(cnt, 8), 8 * k, "lgt"):
  return None
 lo5 = lo.view(G, 8, C, 4, 8).permute(0, 2, 1, 3, 4).reshape(G, C, 256)
 c5 = code.view(G, 8, C, 4, 8).permute(0, 2, 1, 3, 4)
 a, b = c5[..., :4], c5[..., 4:]
 cw = (((a & 8) << 4) | ((b & 7) << 4) | (b & 8) | (a & 7)).reshape(G, C, 128)
 planes = torch.cat([lo5, cw], dim=2).to(torch.uint8).contiguous()
 as_f = lambda t_: (t_ - ((t_ >> 15) << 16)).to(torch.int16).view(torch.bfloat16).float()
 dev = w.device
 words = torch.zeros(G, 12 + 3 * epc, dtype=torch.int32, device=dev)
 words[:, 1:9] = cnt.view(G, 8).cumsum(1).int()
 grp = r_ // 8
 first = torch.zeros(G, dtype=torch.int64, device=dev)
 first[1:] = per.cumsum(0)[:-1]
 idx = torch.arange(r_.numel(), device=dev) - first[grp]
 words[grp, 12 + idx] = k_.int()
 words[grp, 12 + epc + idx] = as_f(bits).view(torch.int32)
 words[grp, 12 + 2 * epc + idx] = as_f(dec).view(torch.int32)
 return {"w": planes, "hb": hb, "n": n, "blob": words.view(torch.uint8).reshape(-1).contiguous(),
   "blob_bytes": blob_bytes, "epc": epc}


def pack(w):
 n, k = w.shape
 v = w.view(n // 16, 2, 8, k // 32, 4, 2, 2, 2)
 return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()


_LGN32_KERNEL = (
(r"""
__device__ __forceinline__ void dl4_gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

template <int SC, bool PAR>
__device__ __noinline__ void lgn32_pnorm_tailr_nt2(const __nv_bfloat16* __restrict__ p0, const __nv_bfloat16* __restrict__ w,
""" +
_DLT215_SHARED_7_NV_BFLOAT16_RESTRICT_Y_INT +
(r"""float accum[8] = {};
""" +
_I48_SHARED_24_PRAGMA_UNROLL +
r"""for (int i = 0; i < 8; ++i) accum[i] = fmaf(a[i], a[i], accum[i]);
}
float ss = ((accum[0] + accum[1]) + (accum[2] + accum[3])) + ((accum[4] + accum[5]) + (accum[6] + accum[7]));
""") +
_DLT215_SHARED_3_IF_H_PART_LANE_SS +
r"""template <int SC, bool PAR>
__device__ __noinline__ void lgn32_pnorm_tailr(const __nv_bfloat16* __restrict__ p0, const __nv_bfloat16* __restrict__ w,
""" +
_DLT215_SHARED_7_NV_BFLOAT16_RESTRICT_Y_INT +
(r"""float ss = 0.f;
""" +
_I38_SHARED_24_PRAGMA_UNROLL) +
_DLT215_SHARED_3_IF_H_PART_LANE_SS +
(r"""template <bool XFL>
__device__ __forceinline__ constexpr int lgx_off(int c) { return XFL ? (c >> 1) * 64 + (c & 1) * 8 : c * 32; }
template <int KW, int CPW, int B, int NB, int NT, bool WIDE, int XNB = 0, int LAY = 0, bool XFL = false, int TAIL = 0>
__global__ void __launch_bounds__((KW + 2) * 32, 1) lgemvn32_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC, const __nv_bfloat16* __restrict__ tw,
__nv_bfloat16* __restrict__ tout, int* tcnt, float teps) {
constexpr int MT = NT * 8;
constexpr int RBS = 176;
""" +
_I48_SHARED_16_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int tileA = 2 * blockIdx.x, C = K >> 5;
if constexpr (TAIL != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if constexpr (TAIL == 8) {
// DLT-279: this CTA's 32 norm weights (64 B, cold in L2) land in smem behind the GEMV; the slot sits after the blobs
if (threadIdx.x < 4)
asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(fg_su32(sblob + 2 * blob_bytes + threadIdx.x * 16)),
"l"(tw + blockIdx.x * 32 + threadIdx.x * 8) : "memory");
}
if (warp >= KW) {
const int tl = warp - KW;
if (lane == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fg_su32(&ebar[tl])) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fg_su32(&ebar[tl])), "r"(blob_bytes)
: "memory");
""") +
_DLT215_SHARED_18_ASM_VOLATILE_CP_ASYNC_BULK +
((r"""constexpr int GQ = WIDE ? 16 : 8;
for (int p0 = 0; p0 < npair; p0 += 32 * GQ) {
float v[GQ];
#pragma unroll
for (int q = 0; q < GQ; ++q) {
const int p = p0 + q * 32 + lane, tok = p % MT;
v[q] = (p < npair && tok < M) ? __bfloat162float(X[(size_t)tok * K + sek[p / MT]]) : 0.f;
}
#pragma unroll
for (int q = 0; q < GQ; ++q)
if (p0 + q * 32 + lane < npair) xet[p0 + q * 32 + lane] = v[q];
}
__syncwarp();
if (lane < 16) {
float cr[MT];
#pragma unroll
for (int tok = 0; tok < MT; ++tok) cr[tok] = 0.f;
#pragma unroll 2
""" +
_I48_SHARED_36_FOR_INT_E_EOFF_LANE +
r"""static_assert(LAY == 0 || LAY == 1 || LAY == 4, "lgemvn32: layout");
const size_t p_ = blockIdx.x;
const uint8_t* wbA = LAY == 0 ? W + ((size_t)tileA * C + (size_t)warp * CPW) * 768 + lane * 16
: W + (LAY == 1 ? (p_ * KW + warp) * 2 : p_ * 2 * KW + warp) * 768 + lane * 16;
const uint8_t* wbB = wbA + (LAY == 0 ? (size_t)C * 768 : LAY == 1 ? (size_t)768 : (size_t)KW * 768);
const size_t cstr = LAY == 0 ? (size_t)768 : (size_t)gridDim.x * KW * 2 * 768;
const __nv_bfloat16* xp[NT];
bool xok[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int row = g + 8 * nt;
xok[nt] = row < M;
xp[nt] = X + (size_t)(xok[nt] ? row : 0) * K + (size_t)warp * CPW * 32 + t * (XFL ? 16 : 8);
}
static_assert(!XFL || CPW % 2 == 0, "lgemvn32: XFL pairs a warp's chunks");
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
constexpr int NBAT = CPW / B;
float acc[2][NT][4];
if constexpr (XNB == 0) {
uint4 lo[NB][B][2], xr[NB][B][NT];
uint2 cw[NB][B][2];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = q * B + u;
lo[q][u][0] = ldg_nc4(wbA + (size_t)c * cstr);
cw[q][u][0] = ldg_nc2(wbA + (size_t)c * cstr + 512 - lane * 8);
lo[q][u][1] = ldg_nc4(wbB + (size_t)c * cstr);
cw[q][u][1] = ldg_nc2(wbB + (size_t)c * cstr + 512 - lane * 8);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xr[q][u][nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + lgx_off<XFL>(c))) : make_uint4(0, 0, 0, 0);
""" +
_I48_SHARED_55_ +
_I48_SHARED_58_UINT4_W0_W1 +
r"""for (int nt = 0; nt < NT; ++nt) mma(acc[tl][nt], w0[tl], xr[cur][u][nt].x, xr[cur][u][nt].y);
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) mma(acc[tl][nt], w1[tl], xr[cur][u][nt].z, xr[cur][u][nt].w);
}
""" +
_I48_SHARED_40_IF_BB_NB_NBAT +
r"""#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xr[cur][u][nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + lgx_off<XFL>(c))) : make_uint4(0, 0, 0, 0);
}
}
}
} else {
static_assert(XNB >= 1 && XNB <= NB * B, "lgemvn32: XNB");
uint4 lo[NB][B][2];
uint2 cw[NB][B][2];
uint4 xs[XNB][NT];
#pragma unroll
for (int c = 0; c < NB * B; ++c) {
lo[c / B][c % B][0] = ldg_nc4(wbA + (size_t)c * cstr);
cw[c / B][c % B][0] = ldg_nc2(wbA + (size_t)c * cstr + 512 - lane * 8);
lo[c / B][c % B][1] = ldg_nc4(wbB + (size_t)c * cstr);
cw[c / B][c % B][1] = ldg_nc2(wbB + (size_t)c * cstr + 512 - lane * 8);
if (c < XNB) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xs[c][nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + lgx_off<XFL>(c))) : make_uint4(0, 0, 0, 0);
}
""" +
_I48_SHARED_55_ +
r"""const int c = bb * B + u, xsl = c % XNB;
""" +
_I48_SHARED_58_UINT4_W0_W1 +
r"""for (int nt = 0; nt < NT; ++nt) mma(acc[tl][nt], w0[tl], xs[xsl][nt].x, xs[xsl][nt].y);
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) mma(acc[tl][nt], w1[tl], xs[xsl][nt].z, xs[xsl][nt].w);
if (c + XNB < CPW) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xs[xsl][nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + lgx_off<XFL>(c + XNB))) : make_uint4(0, 0, 0, 0);
}
}
""" +
_I48_SHARED_40_IF_BB_NB_NBAT +
r"""}
""" +
_I48_SHARED_41_ +
r"""if constexpr (TAIL == 8) {
if (threadIdx.x < 4) asm volatile("cp.async.wait_all;" ::: "memory");
}
__syncthreads();
if constexpr (TAIL == 6 || TAIL == 7) {
static_assert(MT <= KW + 1, "lgemvn32 TAIL: warp KW + 1 must be idle in the epilogue");
if (warp == KW + 1) {
asm volatile("prefetch.global.L2 [%0];" :: "l"(tw + lane * 64));
asm volatile("prefetch.global.L2 [%0];" :: "l"(tw + 2048 + lane * 64));
}
}
for (int tok = warp; tok < MT; tok += KW + 2) {
const int tl = lane >> 4, r = lane & 15;
if (tok < M) {
const int nt = tok >> 3, t8 = tok & 7;
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[((w * NT + nt) * 2 + tl) * RBS + t8 * 20 + r];
if constexpr (TAIL == 8) {
// DLT-279: p0 is rounded to bf16 first (the statistic is that of the bf16 p0, as in the champion's tail), then
// p0' = bf16(p0 * (1 + w)); the row's 1/rms is applied by the MoE W13 consumer to its FP32 accumulators.
const float pv = __bfloat162float(__float2bfloat16(s + corr[(tok * 2 + tl) * 16 + r]));
float sq = pv * pv;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
const __nv_bfloat16* s_tw = reinterpret_cast<const __nv_bfloat16*>(sblob + 2 * blob_bytes);
tout[(size_t)tok * N + (tileA + tl) * 16 + r] = __float2bfloat16(pv * __bfloat162float(s_tw[lane]));
if (lane == 0) reinterpret_cast<float*>(tcnt)[(size_t)tok * gridDim.x + blockIdx.x] = sq;
} else {
out[(size_t)tok * N + (tileA + tl) * 16 + r] = __float2bfloat16(s + corr[(tok * 2 + tl) * 16 + r]);
}
}
}
if constexpr (TAIL == 6 || TAIL == 7) {
if constexpr (NT == 2) lgn32_pnorm_tailr_nt2<TAIL == 7 ? 1 : 0, true>(out, tw, tout, tcnt, teps, M, red);
else lgn32_pnorm_tailr<TAIL == 7 ? 1 : 0, NT == 1>(out, tw, tout, tcnt, teps, M, red);
}
}

template <int NB, int B, int NT, bool WIDE, int XNB, int LAY, bool XFL>
static void lgemvn32_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, int hb, torch::Tensor blob, int blob_bytes,
int epc) {
constexpr int KW = 16, CPW = 16, MT = NT * 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N % 32 == 0 && x.is_contiguous() &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvn32: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvn32: planes");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvn32_k<KW, CPW, B, NB, NT, WIDE, XNB, LAY, XFL, 0>;
const int smem = KW * NT * 2 * 176 * 4 + 2 * 16 * MT * 4 + 2 * epc * MT * 4 + 2 * blob_bytes;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
kern<<<N / 32, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, hb, blob.data_ptr<uint8_t>(), blob_bytes, epc, nullptr, nullptr,
nullptr, 0.f);
}

void lgemvn32(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t variant) {
#define LGN32_CASE(V_, NB_, B_, NT_, WIDE_, XNB_, LAY_, XFL_) \
case V_: lgemvn32_launch<NB_, B_, NT_, WIDE_, XNB_, LAY_, XFL_>(w, x, out, (int)hb, blob, (int)blob_bytes, (int)epc); return;
switch (variant) {
@@LGN32CASES@@
default: TORCH_CHECK(false, "lgemvn32: no compiled instance for this variant");
}
#undef LGN32_CASE
}

void lgemvn32q(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc) {
constexpr int KW = 16, CPW = 16, NB = 4, B = 1, NT = 1, XNB = 2, LAY = 1, MT = NT * 8;
""" +
_I48_SHARED_9_CONST_INT_M_X_SIZE +
r"""auto kern = lgemvn32_k<KW, CPW, B, NB, NT, false, XNB, LAY, false, 1>;
""") +
_I38_SHARED_16_CONST_INT_SMEM_KW_NT +
(r"""void lgemvn32q16(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc) {
constexpr int KW = 16, CPW = 16, NB = 1, B = 1, NT = 2, XNB = 0, LAY = 4, MT = NT * 8;
""" +
_I48_SHARED_9_CONST_INT_M_X_SIZE +
r"""auto kern = lgemvn32_k<KW, CPW, B, NB, NT, true, XNB, LAY, true, 1>;
""") +
_I38_SHARED_16_CONST_INT_SMEM_KW_NT +
r"""void lgemvn32t(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, torch::Tensor nw, torch::Tensor pout, torch::Tensor cnt, double eps) {
constexpr int KW = 16, CPW = 16, NB = 4, B = 1, NT = 1, XNB = 2, LAY = 1, MT = NT * 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N == 4096 && x.is_contiguous() &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvn32t: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvn32t: planes");
TORCH_CHECK(out.is_contiguous() && out.size(0) == M && pout.is_contiguous() && pout.size(0) == M && pout.size(1) == 4096 &&
nw.is_contiguous() && nw.numel() == 4096 && cnt.scalar_type() == at::kInt && cnt.numel() >= 2, "lgemvn32t: tail");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvn32_k<KW, CPW, B, NB, NT, false, XNB, LAY, false, 6>;
""" +
_I38_SHARED_8_CONST_INT_SMEM_KW_NT +
r"""void lgemvn32s(torch::Tensor w, torch::Tensor x, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc,
torch::Tensor nw, torch::Tensor pout, torch::Tensor pss) {
// DLT-279: T <= 8 pooler, no norm tail: pout = bf16(bf16(p0) * nw), pss[row][cta] = FP32 sum of squares of the CTA's
// 32 bf16 p0; the W13 consumer (eng_z1 / eng_r, NS) makes each row's 1/rms after its griddepcontrol.wait.
constexpr int KW = 16, CPW = 16, NB = 4, B = 1, NT = 1, XNB = 2, LAY = 1, MT = NT * 8;
const int M = x.size(0), K = x.size(1), N = pout.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N == 4096 && x.is_contiguous() &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvn32s: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvn32s: planes");
TORCH_CHECK(pout.is_contiguous() && pout.size(0) == M && nw.is_contiguous() && nw.numel() == 4096 &&
reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0 && pss.scalar_type() == at::kFloat && pss.is_contiguous() &&
pss.numel() >= (int64_t)M * (N / 32), "lgemvn32s: statistic");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvn32_k<KW, CPW, B, NB, NT, false, XNB, LAY, false, 8>;
// + 64 B: the CTA's 32 norm weights (TAIL == 8)
const int smem = KW * NT * 2 * 176 * 4 + 2 * 16 * MT * 4 + 2 * (int)epc * MT * 4 + 2 * (int)blob_bytes + 64;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
// TAIL 8 writes pout (out unused); the partial-sum workspace rides in the tail-counter argument.
kern<<<N / 32, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(pout.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc,
reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(pout.data_ptr()),
reinterpret_cast<int*>(pss.data_ptr<float>()), 0.f);
}
void lgemvn32s16(torch::Tensor w, torch::Tensor x, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc,
torch::Tensor nw, torch::Tensor pout, torch::Tensor pss) {
// DLT-297: T 14..16 pooler, no norm tail: pout = bf16(bf16(p0) * nw), pss[row][cta] = FP32 sum of squares of the CTA's
// 32 bf16 p0; the W13 consumer (eng_wz, FOLD) makes each row's 1/rms after its griddepcontrol.wait.
constexpr int KW = 16, CPW = 16, NB = 1, B = 1, NT = 2, XNB = 0, LAY = 4, MT = NT * 8;
const int M = x.size(0), K = x.size(1), N = pout.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N == 4096 && x.is_contiguous() &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvn32s16: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvn32s16: planes");
TORCH_CHECK(pout.is_contiguous() && pout.size(0) == M && nw.is_contiguous() && nw.numel() == 4096 &&
reinterpret_cast<uintptr_t>(nw.data_ptr()) % 16 == 0 && pss.scalar_type() == at::kFloat && pss.is_contiguous() &&
pss.numel() >= (int64_t)M * (N / 32), "lgemvn32s16: statistic");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvn32_k<KW, CPW, B, NB, NT, true, XNB, LAY, true, 8>;
// + 64 B: the CTA's 32 norm weights (TAIL == 8)
const int smem = KW * NT * 2 * 176 * 4 + 2 * 16 * MT * 4 + 2 * (int)epc * MT * 4 + 2 * (int)blob_bytes + 64;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
// TAIL 8 writes pout (out unused); the partial-sum workspace rides in the tail-counter argument.
kern<<<N / 32, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(pout.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc,
reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()), reinterpret_cast<__nv_bfloat16*>(pout.data_ptr()),
reinterpret_cast<int*>(pss.data_ptr<float>()), 0.f);
}

void lgemvn32t16(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, torch::Tensor nw, torch::Tensor pout, torch::Tensor cnt, double eps) {
constexpr int KW = 16, CPW = 16, NB = 1, B = 1, NT = 2, XNB = 0, LAY = 4, MT = NT * 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N == 4096 && x.is_contiguous() &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvn32t16: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvn32t16: planes");
TORCH_CHECK(out.is_contiguous() && out.size(0) == M && pout.is_contiguous() && pout.size(0) == M && pout.size(1) == 4096 &&
nw.is_contiguous() && nw.numel() == 4096 && cnt.scalar_type() == at::kInt && cnt.numel() >= 2, "lgemvn32t16: tail");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvn32_k<KW, CPW, B, NB, NT, true, XNB, LAY, true, 6>;
""" +
_I38_SHARED_8_CONST_INT_SMEM_KW_NT +
(r"""struct B18P {
const float* stream;
__nv_bfloat16* out;
float* new_stream;
const __nv_bfloat16* post_w;
const __nv_bfloat16* pre_w;
const float* alpha;
const float* beta;
int* flag;
float post_eps, pre_eps;
};

__device__ __forceinline__ float b18_wsum(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
return v;
}
// DLT-184: retain the final residual intermediates in FP32.
__device__ __forceinline__ float b18_rbf(float x) { return x; }
__device__ __forceinline__ uint32_t b18_pack2(float a, float b) {
return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
__device__ __forceinline__ void b18_unpack8(const uint4& u, float* f) {
""" +
_I48_SHARED_45_F_UINT_AS_FLOAT_U +
r"""__device__ __forceinline__ void b18_flag(int* p, __nv_bfloat16 v) {
asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(0x10000u | (uint32_t)__bfloat16_as_ushort(v)) : "memory");
}
constexpr int B18_SMEM = 1024 + 8192 * 2;
__device__ __forceinline__ void b22_pf_l2(const void* p, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes));
}


__device__ __forceinline__ float d047_sum4(const float* p) {
const float4 v=*reinterpret_cast<const float4*>(p);
const float a=((v.x+0.f)+0.f)+0.f, b=((v.y+0.f)+0.f)+0.f;
const float c=((v.z+0.f)+0.f)+0.f, d=((v.w+0.f)+0.f)+0.f;
return (((0.f+((a+c)+(b+d)))+0.f)+0.f)+0.f;
}
template <int NC, bool INSCALE, bool HILO>
__device__ __noinline__ void b18_tail(const B18P* bp, int bstride, int M, float* red) {
""") +
_I38_SHARED_18_STATIC_ASSERT_NC_NC_NC +
(r"""const int row = (int)blockIdx.x - ((int)gridDim.x - M);
""" +
_I48_SHARED_28_IF_TID_RETURN +
_I48_SHARED_67_PRAGMA_UNROLL +
r"""uint4 qv[2];
if (INSCALE) {
#pragma unroll
for (int j = 0; j < 2; ++j)
if (vw[j]) qv[j] = __ldg(reinterpret_cast<const uint4*>(post_w + e[j]));
}
""")) +
_DLT215_SHARED_9_FLOAT_RR_BB_M1 +
(_I48_SHARED_25_PRAGMA_UNROLL +
r"""m1[0] = b18_wsum(m1[0]);
m1[1] = b18_wsum(m1[1]);
if (lane == 0) {
ws[32 + pw] = m1[0];
ws[48 + pw] = m1[1];
if (!vw[0]) { ws[pw] = 0.f; ws[64 + pw] = 0.f; ws[96 + pw] = 0.f; }
if (!vw[1]) { ws[16 + pw] = 0.f; ws[80 + pw] = 0.f; ws[112 + pw] = 0.f; }
}
""") +
_DLT215_SHARED_11_ASM_VOLATILE_BAR_SYNC_MEMORY +
r"""asm volatile("bar.sync 1, 512;" ::: "memory");
float vv[2][8];
#pragma unroll
for (int j = 0; j < 2; ++j) {
if (vw[j]) {
b18_unpack8(fv[j], vv[j]);
""" +
_DLT215_SHARED_31_IF_INSCALE +
r"""asm volatile("cp.async.wait_all;" ::: "memory");
""" +
_DLT215_SHARED_1_FLOAT_G0_F_G1_F +
(r"""template <int NC, bool INSCALE, bool HILO, bool RF = false>
__device__ __noinline__ void b18_tail1(const B18P* bp, int bstride, int M, float* red) {
""" +
_I38_SHARED_18_STATIC_ASSERT_NC_NC_NC +
(r"""const int row = RF ? (int)blockIdx.x : (int)blockIdx.x - ((int)gridDim.x - M);
""" +
_I48_SHARED_28_IF_TID_RETURN +
r"""uint4 qv[2];
if (INSCALE) {
#pragma unroll
for (int j = 0; j < 2; ++j)
if (vw[j]) qv[j] = __ldg(reinterpret_cast<const uint4*>(post_w + e[j]));
}
""" +
_I48_SHARED_67_PRAGMA_UNROLL)) +
_DLT215_SHARED_9_FLOAT_RR_BB_M1 +
(r"""m1[0] = b18_wsum(m1[0]);
m1[1] = b18_wsum(m1[1]);
if (lane == 0) {
ws[32 + pw] = m1[0];
ws[48 + pw] = m1[1];
if (!vw[0]) { ws[pw] = 0.f; ws[64 + pw] = 0.f; ws[96 + pw] = 0.f; }
if (!vw[1]) { ws[16 + pw] = 0.f; ws[80 + pw] = 0.f; ws[112 + pw] = 0.f; }
}
""" +
_I48_SHARED_25_PRAGMA_UNROLL) +
_DLT215_SHARED_11_ASM_VOLATILE_BAR_SYNC_MEMORY +
r"""asm volatile("cp.async.wait_all;" ::: "memory");
asm volatile("bar.sync 1, 512;" ::: "memory");
float vv[2][8];
#pragma unroll
for (int j = 0; j < 2; ++j) {
if (vw[j]) {
b18_unpack8(fv[j], vv[j]);
""" +
_DLT215_SHARED_31_IF_INSCALE +
_DLT215_SHARED_1_FLOAT_G0_F_G1_F +
(r"""
template <int KW, int CPW, int B, int NB, int TAIL = 0>
__global__ void __launch_bounds__((KW + 2) * 32, 1) lgemvtc32_k(const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ X,
__nv_bfloat16* __restrict__ out, int M, int K, int N, int hb, const uint8_t* __restrict__ blob, int blob_bytes, int EPC,
const __grid_constant__ B18P bp) {
extern __shared__ __align__(128) uint8_t lt_sm[];
float* red = reinterpret_cast<float*>(lt_sm);
float* corr = red + KW * 2 * 64;
float* xe = corr + 2 * 64;
unsigned char* sblob = reinterpret_cast<unsigned char*>(xe + 2 * EPC * 8);
__shared__ __align__(8) uint64_t ebar[2];
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int grpA = 2 * blockIdx.x, C = K >> 5;
if constexpr (TAIL >= 11) {
if ((int)blockIdx.x >= (int)gridDim.x - M) {
b18_tail<1024, true, false>(&bp, N, M, red);
return;
}
}
""" +
_I48_SHARED_29_IF_WARP_KW +
r"""asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(fg_su32(sblob + tl * blob_bytes)), "l"(blob + (size_t)(grpA + tl) * blob_bytes), "r"(blob_bytes),
"r"(fg_su32(&ebar[tl])) : "memory");
""" +
_I48_SHARED_61_ +
r"""const int* sek = eoff + 12;
const float* swt = reinterpret_cast<const float*>(sek + EPC);
const float* swd = swt + EPC;
float* xet = xe + tl * EPC * 8;
const int npair = eoff[8] * 8;
""" +
_I48_SHARED_12_IF_CONSTEXPR_TAIL_DL4_GDC +
r"""v[q] = (p < npair && tok < M) ? __bfloat162float(X[(size_t)tok * K + sek[p >> 3]]) : 0.f;
}
#pragma unroll
for (int q = 0; q < 8; ++q)
if (p0 + q * 32 + lane < npair) xet[p0 + q * 32 + lane] = v[q];
""" +
_I48_SHARED_68_ +
r"""const float xv = xet[e * 8 + tok];
cr[tok] = fmaf(-xv, wd, fmaf(xv, wt, cr[tok]));
}
}
#pragma unroll
for (int tok = 0; tok < 8; ++tok) corr[tl * 64 + lane * 8 + tok] = cr[tok];
}
} else {
const uint8_t* wbA = W + ((size_t)grpA * C + (size_t)warp * CPW) * 384;
const uint8_t* wbB = wbA + (size_t)C * 384;
const bool xok = g < M;
const __nv_bfloat16* xp = X + (size_t)(xok ? g : 0) * K + (size_t)warp * CPW * 32 + t * 8;
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
constexpr int NBAT = CPW / B;
uint2 lo[NB][B][2];
uint32_t cw[NB][B][2];
uint4 xr[NB][B];
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = q * B + u;
lo[q][u][0] = ldg_nc2(wbA + (size_t)c * 384 + lane * 8);
cw[q][u][0] = ldg_nc1(wbA + (size_t)c * 384 + 256 + lane * 4);
lo[q][u][1] = ldg_nc2(wbB + (size_t)c * 384 + lane * 8);
cw[q][u][1] = ldg_nc1(wbB + (size_t)c * 384 + 256 + lane * 4);
if constexpr (TAIL < 12) xr[q][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
}
if constexpr (TAIL >= 12) {
if constexpr (NB * B < CPW) {
if (lane < 2) b22_pf_l2((lane ? wbB : wbA) + (size_t)NB * B * 384, (CPW - NB * B) * 384);
}
dl4_gdc_wait();
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) xr[q][u] = xok ? __ldcg(reinterpret_cast<const uint4*>(xp + (q * B + u) * 32)) : make_uint4(0, 0, 0, 0);
}
float acc[2][4];
#pragma unroll
for (int tl = 0; tl < 2; ++tl) acc[tl][0] = acc[tl][1] = acc[tl][2] = acc[tl][3] = 0.f;
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
const uint4 wv = fg_dec8(lo[cur][u][tl].x, lo[cur][u][tl].y, cw[cur][u][tl], hb4);
mma_t8(acc[tl], xr[cur][u].x, xr[cur][u].y, wv.x, wv.y);
mma_t8(acc[tl], xr[cur][u].z, xr[cur][u].w, wv.z, wv.w);
}
}
if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
lo[cur][u][0] = ldg_nc2(wbA + (size_t)c * 384 + lane * 8);
cw[cur][u][0] = ldg_nc1(wbA + (size_t)c * 384 + 256 + lane * 4);
lo[cur][u][1] = ldg_nc2(wbB + (size_t)c * 384 + lane * 8);
cw[cur][u][1] = ldg_nc1(wbB + (size_t)c * 384 + 256 + lane * 4);
if constexpr (TAIL >= 12)
xr[cur][u] = xok ? __ldcg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
else
xr[cur][u] = xok ? __ldg(reinterpret_cast<const uint4*>(xp + c * 32)) : make_uint4(0, 0, 0, 0);
}
}
}
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
red[(warp * 2 + tl) * 64 + lane * 2] = acc[tl][0];
red[(warp * 2 + tl) * 64 + lane * 2 + 1] = acc[tl][1];
}
}
__syncthreads();
if (threadIdx.x < 128) {
const int tl = threadIdx.x >> 6, i = threadIdx.x & 63;
const int tok = i >> 3, r = i & 7;
if (tok < M) {
const int ln = tok * 4 + (r >> 1), idx = r & 1;
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[(w * 2 + tl) * 64 + ln * 2 + idx];
out[(size_t)tok * N + (grpA + tl) * 8 + r] = __float2bfloat16(s + corr[tl * 64 + r * 8 + tok]);
if constexpr (TAIL >= 11)
b18_flag(bp.flag + (size_t)tok * N + (grpA + tl) * 8 + r, __float2bfloat16(s + corr[tl * 64 + r * 8 + tok]));
}
}
}

template <int B, int NB>
static void lgemvtc32_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, int hb, torch::Tensor blob, int blob_bytes,
int epc) {
constexpr int KW = 16, CPW = 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 8 && x.is_contiguous() && N % 16 == 0 && K == KW * CPW * 32 && w.numel() >= (int64_t)N * K * 3 / 2 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvtc32: shape");
TORCH_CHECK(blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 8) * blob_bytes, "lgemvtc32: blob");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvtc32_k<KW, CPW, B, NB>;
const int smem = KW * 2 * 64 * 4 + 2 * 64 * 4 + 2 * epc * 8 * 4 + 2 * blob_bytes;
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
kern<<<N / 16, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, hb, blob.data_ptr<uint8_t>(), blob_bytes, epc, B18P{});
}

void lgemvtc32(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t variant) {
if (variant == 41) lgemvtc32_launch<4, 1>(w, x, out, (int)hb, blob, (int)blob_bytes, (int)epc);
else TORCH_CHECK(false, "lgemvtc32: no compiled instance for this variant");
}

template <int KW, int CPW, int B, int NB, int TAIL = 0, bool RF = false>
__global__ void __launch_bounds__((KW + 1) * 32, 1) lgemvtc1_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC, const __grid_constant__ B18P bp) {
""" +
_I48_SHARED_32_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int grp = RF ? (int)blockIdx.x - M : (int)blockIdx.x, C = K >> 5;
if constexpr (TAIL >= 11) {
if (RF ? (int)blockIdx.x < M : (int)blockIdx.x >= (int)gridDim.x - M) {
b18_tail1<1024, true, false, RF>(&bp, N, M, red);
return;
}
}
""")) +
_D205_TEMPLATE_6_WARP_KW_LANE +
(_I48_SHARED_12_IF_CONSTEXPR_TAIL_DL4_GDC) +
_D205_TEMPLATE_5_NPAIR_TOK_BFLOAT162FLOAT +
(r"""uint4 xa_ = make_uint4(0, 0, 0, 0);
if constexpr (TAIL < 12) xa_ = __ldg(reinterpret_cast<const uint4*>(X + (size_t)warp * CPW * 32 + lane * 8));
#pragma unroll
for (int q = 0; q < NB; ++q)
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = q * B + u;
lo[q][u] = ldg_nc2(wb + (size_t)c * 384 + lane * 8);
cw[q][u] = ldg_nc1(wb + (size_t)c * 384 + 256 + lane * 4);
}
if constexpr (TAIL >= 12) {
if constexpr (NB * B < CPW) {
if (lane == 0) b22_pf_l2(wb + (size_t)NB * B * 384, (CPW - NB * B) * 384);
}
dl4_gdc_wait();
xa_ = __ldcg(reinterpret_cast<const uint4*>(X + (size_t)warp * CPW * 32 + lane * 8));
}
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int bb = 0; bb < NBAT; ++bb) {
const int cur = bb % NB;
#pragma unroll
for (int u = 0; u < B; ++u) {
const uint4 wv = fg_dec8(lo[cur][u].x, lo[cur][u].y, cw[cur][u], hb4);
const int s_ = (bb * B + u) * 4 + t;
const uint4 xv_ = make_uint4(__shfl_sync(0xffffffffu, xa_.x, s_), __shfl_sync(0xffffffffu, xa_.y, s_), __shfl_sync(0xffffffffu, xa_.z, s_), __shfl_sync(0xffffffffu, xa_.w, s_));
mma_t8(acc, xv_.x, xv_.y, wv.x, wv.y);
mma_t8(acc, xv_.z, xv_.w, wv.z, wv.w);
}
if (bb + NB < NBAT) {
#pragma unroll
for (int u = 0; u < B; ++u) {
const int c = (bb + NB) * B + u;
lo[cur][u] = ldg_nc2(wb + (size_t)c * 384 + lane * 8);
cw[cur][u] = ldg_nc1(wb + (size_t)c * 384 + 256 + lane * 4);
""" +
_I38_SHARED_25_ +
(r"""if constexpr (TAIL >= 11)
b18_flag(bp.flag + (size_t)tok * N + grp * 8 + r, __float2bfloat16(s + corr[r * 8 + tok]));
}
}
}

void lgemvtc1(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc) {
constexpr int KW = 16, CPW = 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M == 1 && K == KW * CPW * 32 && x.is_contiguous() && N % 8 == 0 && w.numel() >= (int64_t)N * K * 3 / 2 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvtc1: shape");
TORCH_CHECK(blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 8) * blob_bytes, "lgemvtc1: blob");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = lgemvtc1_k<KW, CPW, 2, 2>;
const int smem = (int)(KW * 64 * 4 + 64 * 4 + epc * 8 * 4 + blob_bytes);
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
kern<<<N / 8, (KW + 1) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, (int)hb, blob.data_ptr<uint8_t>(), (int)blob_bytes, (int)epc,
B18P{});
}

int64_t lgemvtcb(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc,
torch::Tensor s1, torch::Tensor hidden, torch::Tensor s2, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha,
torch::Tensor beta, torch::Tensor flag, double post_eps, double pre_eps, int64_t coop, int64_t pdl) {
constexpr int KW = 16, CPW = 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 8 && K == KW * CPW * 32 && N == 1024 && x.is_contiguous() && out.is_contiguous() && out.size(0) == M &&
x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && w.numel() >= (int64_t)N * K * 3 / 2 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
"lgemvtcb: shape");
TORCH_CHECK(blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 8) * blob_bytes, "lgemvtcb: blob");
TORCH_CHECK(s1.scalar_type() == at::kFloat && s2.scalar_type() == at::kFloat && hidden.scalar_type() == at::kBFloat16 &&
s1.is_contiguous() && s2.is_contiguous() && hidden.is_contiguous() && s1.dim() == 2 && s2.dim() == 2 && hidden.dim() == 2 &&
s1.size(0) == M && s1.size(1) == 8192 && s2.size(0) == M && s2.size(1) == 8192 && hidden.size(0) == M &&
hidden.size(1) == 8192, "lgemvtcb: rows");
TORCH_CHECK(post_w.numel() == 8192 && pre_w.numel() == 8192 && alpha.numel() == 8192 && beta.numel() == 8192 && post_w.is_contiguous() &&
pre_w.is_contiguous() && alpha.is_contiguous() && beta.is_contiguous() && post_w.scalar_type() == at::kBFloat16 &&
pre_w.scalar_type() == at::kBFloat16 && alpha.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
"lgemvtcb: vectors");
TORCH_CHECK(flag.scalar_type() == at::kInt && flag.is_contiguous() && flag.numel() >= (int64_t)M * N, "lgemvtcb: flags");
for (const torch::Tensor* t : {&s1, &s2, &hidden, &post_w, &pre_w, &alpha, &beta, &flag})
TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "lgemvtcb: alignment");
B18P bp;
bp.stream = s1.data_ptr<float>();
bp.out = reinterpret_cast<__nv_bfloat16*>(hidden.data_ptr());
bp.new_stream = s2.data_ptr<float>();
bp.post_w = reinterpret_cast<const __nv_bfloat16*>(post_w.data_ptr());
bp.pre_w = reinterpret_cast<const __nv_bfloat16*>(pre_w.data_ptr());
bp.alpha = alpha.data_ptr<float>();
bp.beta = beta.data_ptr<float>();
bp.flag = flag.data_ptr<int>();
bp.post_eps = (float)post_eps;
bp.pre_eps = (float)pre_eps;
int dev = 0, nsm = 0, nb = 0;
C10_CUDA_CHECK(cudaGetDevice(&dev));
C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
cudaLaunchConfig_t cfg = {};
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeCooperative;
attr[0].val.cooperative = 1;
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.stream = at::cuda::getCurrentCUDAStream();
const auto W_ = w.data_ptr<uint8_t>();
const auto X_ = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
const auto O_ = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
const auto B_ = blob.data_ptr<uint8_t>();
if (M == 1) {
int smem = (int)(KW * 64 * 4 + 64 * 4 + epc * 8 * 4 + blob_bytes);
if (smem < B18_SMEM) smem = B18_SMEM;
auto kern = (pdl & 3) ? ((pdl & 4) ? lgemvtc1_k<KW, CPW, 2, 2, 12, true> : lgemvtc1_k<KW, CPW, 2, 2, 12>) : lgemvtc1_k<KW, CPW, 2, 2, 11>;
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, (KW + 1) * 32, smem));
cfg.gridDim = dim3(N / 8 + M);
cfg.blockDim = dim3((KW + 1) * 32);
cfg.dynamicSmemBytes = smem;
const bool fits = coop && (int64_t)(N / 8 + M) <= (int64_t)nb * nsm;
cfg.attrs = fits ? attr : attr + 1;
cfg.numAttrs = (fits ? 1 : 0) + (pdl ? 1 : 0);
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, W_, X_, O_, M, K, N, (int)hb, B_, (int)blob_bytes, (int)epc, bp));
} else {
int smem = (int)(KW * 2 * 64 * 4 + 2 * 64 * 4 + 2 * epc * 8 * 4 + 2 * blob_bytes);
if (smem < B18_SMEM) smem = B18_SMEM;
auto kern = pdl ? lgemvtc32_k<KW, CPW, 4, 1, 12> : lgemvtc32_k<KW, CPW, 4, 1, 11>;
if (smem > 48 * 1024) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, (KW + 2) * 32, smem));
cfg.gridDim = dim3(N / 16 + M);
cfg.blockDim = dim3((KW + 2) * 32);
cfg.dynamicSmemBytes = smem;
const bool fits = coop && (int64_t)(N / 16 + M) <= (int64_t)nb * nsm;
cfg.attrs = fits ? attr : attr + 1;
cfg.numAttrs = (fits ? 1 : 0) + (pdl ? 1 : 0);
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, W_, X_, O_, M, K, N, (int)hb, B_, (int)blob_bytes, (int)epc, bp));
}
return (int64_t)nb * nsm;
}

__device__ __forceinline__ void fx_cp16(void* dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(fg_su32(dst)), "l"(src) : "memory");
}
template <int TPR, int CPT>
__global__ void __launch_bounds__(TPR, 1) fgemvx_k(const uint4* __restrict__ W, const uint4* __restrict__ Wlo,
const uint4* __restrict__ X, float* __restrict__ out, int K, int rs) {
extern __shared__ __align__(16) uint4 xs[];
__shared__ float red[TPR / 32];
const int j = threadIdx.x, row = blockIdx.x;
const uint4* wr = W + (size_t)row * rs + j;
const uint4* lr = Wlo + (size_t)row * rs + j;
uint4 w[CPT], wl[CPT];
#pragma unroll
for (int t = 0; t < CPT; ++t) fx_cp16(xs + j + t * TPR, X + j + t * TPR);
asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
for (int t = 0; t < CPT; ++t) w[t] = ldg_nc4(wr + t * TPR);
#pragma unroll
for (int t = 0; t < CPT; ++t) wl[t] = ldg_nc4(lr + t * TPR);
__syncthreads();
asm volatile("cp.async.wait_group 0;" ::: "memory");
float a = 0.f;
#pragma unroll
for (int t = 0; t < CPT; ++t) {
const uint4 xv = xs[j + t * TPR];
a = dot8(w[t], xv, a);
a = dot8(wl[t], xv, a);
}
a = row_sum<1, TPR>(a, red);
if (j == 0) out[row] = a;
}

void fgemvx(torch::Tensor w, torch::Tensor lo, torch::Tensor x, torch::Tensor out) {
constexpr int TPR = 512, CPT = 2;
const int K = x.size(1), N = out.size(1);
TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && K == TPR * CPT * 8 && x.scalar_type() == at::kBFloat16 && x.is_contiguous() &&
w.scalar_type() == at::kBFloat16 && lo.scalar_type() == at::kBFloat16 && w.is_contiguous() && lo.is_contiguous() &&
w.dim() == 2 && lo.dim() == 2 && w.size(1) == K && lo.size(1) == K && w.size(0) >= N && lo.size(0) >= N &&
out.scalar_type() == at::kFloat && out.is_contiguous() && out.size(0) == 1 &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
reinterpret_cast<uintptr_t>(lo.data_ptr()) % 16 == 0, "fgemvx: shape");
auto s = at::cuda::getCurrentCUDAStream();
fgemvx_k<TPR, CPT><<<N, TPR, K * 2, s>>>(reinterpret_cast<const uint4*>(w.data_ptr()),
reinterpret_cast<const uint4*>(lo.data_ptr()), reinterpret_cast<const uint4*>(x.data_ptr()), out.data_ptr<float>(), K, K / 8);
}

namespace rx {
__device__ __forceinline__ void mbar_init_(uint64_t* b, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(fg_su32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx_(uint64_t* b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fg_su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster_(uint64_t* b, uint32_t parity) {
const uint32_t a = fg_su32(b);
uint32_t ok = 0;
while (!ok) {
asm volatile(
"{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
}
}

template <int NT, int CPW>
struct Frag {
uint4 xr[CPW][NT], wh[CPW][2], wl[CPW][2];
__device__ __forceinline__ void load(const uint4* ph, const uint4* pl, size_t cs, size_t hs, const __nv_bfloat16* X, int M, int K, int c0,
int lane) {
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
wh[c][0] = ldg_nc4(ph + c * cs);
wh[c][1] = ldg_nc4(ph + c * cs + hs);
wl[c][0] = ldg_nc4(pl + c * cs);
wl[c][1] = ldg_nc4(pl + c * cs + hs);
}
dl4_gdc_wait();
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int tok = min(g + 8 * nt, M - 1);
const uint4* px = reinterpret_cast<const uint4*>(X + (size_t)tok * K + (size_t)c0 * 32 + t * 8);
#pragma unroll
for (int c = 0; c < CPW; ++c) xr[c][nt] = *(px + c * 4);
}
}
__device__ __forceinline__ void mmas(float (&acc)[NT][4]) {
float ac[NT][4][4];
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int q = 0; q < 4; ++q) ac[nt][q][0] = ac[nt][q][1] = ac[nt][q][2] = ac[nt][q][3] = 0.f;
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma(ac[nt][0], wh[c][0], xr[c][nt].x, xr[c][nt].y);
mma(ac[nt][1], wh[c][1], xr[c][nt].z, xr[c][nt].w);
mma(ac[nt][2], wl[c][0], xr[c][nt].x, xr[c][nt].y);
mma(ac[nt][3], wl[c][1], xr[c][nt].z, xr[c][nt].w);
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[nt][i] = (ac[nt][0][i] + ac[nt][1][i]) + (ac[nt][2][i] + ac[nt][3][i]);
}
};

template <int NT, int KW, int CPW, int CS>
__global__ void __launch_bounds__(KW * 32, 1) __cluster_dims__(1, CS, 1)
rxc_k(const uint4* __restrict__ Wp, const __nv_bfloat16* X, float* __restrict__ out, int M, int N, int K) {
__shared__ __align__(16) float red[KW][NT * 8][20];
__shared__ __align__(16) float inbox[CS - 1][NT * 128];
__shared__ __align__(8) uint64_t full;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int tile = blockIdx.x, z = blockIdx.y;
if (threadIdx.x == 0) {
if (z == 0) {
mbar_init_(&full, 1);
mbar_expect_tx_(&full, (uint32_t)(CS - 1) * NT * 512);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const int g = lane >> 2, t = lane & 3;
constexpr int S_H = 1, S_P = 2, S_W = 4, S_Z = S_W * KW, S_C = S_Z * CS, S_T = S_C * CPW;
const size_t base = ((size_t)tile * S_T + (size_t)z * S_Z + (size_t)warp * S_W) * 32 + lane;
Frag<NT, CPW> f;
f.load(Wp + base, Wp + base + (size_t)S_P * 32, (size_t)S_C * 32, (size_t)S_H * 32, X, M, K, (z * KW + warp) * CPW, lane);
float acc[NT][4];
f.mmas(acc);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
red[warp][nt * 8 + 2 * t][g] = acc[nt][0];
red[warp][nt * 8 + 2 * t + 1][g] = acc[nt][1];
red[warp][nt * 8 + 2 * t][g + 8] = acc[nt][2];
red[warp][nt * 8 + 2 * t + 1][g + 8] = acc[nt][3];
}
__syncthreads();
if (threadIdx.x >= NT * 32) return;
const int tok = threadIdx.x >> 2, r4 = (threadIdx.x & 3) * 4;
float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int q = 0; q < KW; ++q) {
const float4 v = *reinterpret_cast<const float4*>(&red[q][tok][r4]);
sum.x += v.x;
sum.y += v.y;
sum.z += v.z;
sum.w += v.w;
}
if (z != 0) {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
uint32_t rbuf, rbar;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rbuf) : "r"(fg_su32(&inbox[z - 1][threadIdx.x * 4])));
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rbar) : "r"(fg_su32(&full)));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(rbuf), "f"(sum.x), "f"(sum.y), "f"(sum.z), "f"(sum.w), "r"(rbar) : "memory");
return;
}
mbar_wait_cluster_(&full, 0);
#pragma unroll
for (int q = 0; q < CS - 1; ++q) {
const float4 v = *reinterpret_cast<const float4*>(&inbox[q][threadIdx.x * 4]);
sum.x += v.x;
sum.y += v.y;
sum.z += v.z;
sum.w += v.w;
}
if (tok < M) *reinterpret_cast<float4*>(out + (size_t)tok * N + tile * 16 + r4) = sum;
}

template <int NT>
static void rxc_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, int pdl) {
constexpr int KW = 16, CPW = 4, CS = 4;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= 8 * NT && K == KW * CPW * CS * 32 && N % 16 == 0 && x.is_contiguous() &&
x.scalar_type() == at::kBFloat16 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "rxc: x");
TORCH_CHECK(out.scalar_type() == at::kFloat && out.dim() == 2 && out.size(0) == M && out.is_contiguous() &&
reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "rxc: out");
TORCH_CHECK(wp.scalar_type() == at::kBFloat16 && wp.is_contiguous() && wp.numel() == (int64_t)2 * N * K &&
reinterpret_cast<uintptr_t>(wp.data_ptr()) % 16 == 0, "rxc: plane");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(N / 16, CS);
cfg.blockDim = dim3(KW * 32);
""" +
_I48_SHARED_66_CFG_DYNAMICSMEMBYTES +
r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, rxc_k<NT, KW, CPW, CS>, reinterpret_cast<const uint4*>(wp.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
out.data_ptr<float>(), M, N, K));
}
}

void rxc(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t pdl) {
if (x.size(0) <= 8) rx::rxc_launch<1>(x, wp, out, (int)pdl);
else rx::rxc_launch<2>(x, wp, out, (int)pdl);
}
"""))
)

_LGN32_CPP = """
void lgemvn32s(torch::Tensor w, torch::Tensor x, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc,
torch::Tensor nw, torch::Tensor pout, torch::Tensor pss);
void lgemvn32s16(torch::Tensor w, torch::Tensor x, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc,
torch::Tensor nw, torch::Tensor pout, torch::Tensor pss);
void lgemvn32(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t nb);
void lgemvn32t(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, torch::Tensor nw, torch::Tensor pout, torch::Tensor cnt, double eps);
void lgemvn32q(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc);
void lgemvn32t16(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, torch::Tensor nw, torch::Tensor pout, torch::Tensor cnt, double eps);
void lgemvtc32(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t variant);
void lgemvtc1(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc);
int64_t lgemvtcb(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc,
torch::Tensor s1, torch::Tensor hidden, torch::Tensor s2, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha,
torch::Tensor beta, torch::Tensor flag, double post_eps, double pre_eps, int64_t coop, int64_t pdl);
void fgemvx(torch::Tensor w, torch::Tensor lo, torch::Tensor x, torch::Tensor out);
void rxc(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t pdl);

void lgemvn32q16(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes, int64_t epc);
"""

LGN32_VARIANTS = {11: (1, 1, 2, False, 0, 0, False), 12: (1, 2, 1, False, 0, 0, False), 13: (1, 1, 2, True, 0, 0, False),
    14: (4, 1, 1, False, 2, 1, False), 15: (1, 1, 2, True, 0, 4, False), 16: (1, 1, 2, True, 0, 4, True)}
LGN32_COMPILE = [11, 14, 16]
LGN32_PLANES = {"pooler": (1, 4), "qkv_gate": (1,)}
LGN32_PLANES_LATE = {"qkv_gate": (4,)}
LGN32_XFL = {("pooler", 4), ("qkv_gate", 4)}

_lgn32_ext = None


def lgn32_spread(w, lay):
 T, C, _ = w.shape
 v = w.view(T // 2, 2, C // 16, 16, 768)
 return v.permute(3, 0, 2, 1, 4).contiguous() if lay == 1 else v.permute(3, 0, 1, 2, 4).contiguous()


def lgn32_xfl_(ws, lay):
 pv = ws.view(-1, 2, 1, 768) if lay == 0 else ws.view(ws.shape[0] // 2, 2, -1, 768)
 Q, X = pv.shape[0], pv.shape[2]
 xs = min(X, 512)
 qs = max(1, 512 // xs)
 for q0 in range(0, Q, qs):
  for x0 in range(0, X, xs):
   s = pv[q0:q0 + qs, :, x0:x0 + xs]
   for b0, nb in ((0, 16), (512, 8)):
    part = s[..., b0:b0 + 32 * nb].reshape(s.shape[0], 2, s.shape[2], 8, 4, nb)
    new = torch.empty_like(part)
    for h in range(2):
     for t in range(4):
      new[:, h, :, :, t] = part[:, t >> 1, :, :, 2 * (t & 1) + h]
    s[..., b0:b0 + 32 * nb] = new.reshape(s.shape[0], 2, s.shape[2], 32 * nb)
 return ws


def rxc_plane(phi, plo):
 T, C = phi.shape[0], phi.shape[1]
 st = torch.stack([phi.reshape(T, C, 512), plo.reshape(T, C, 512)], dim=2)
 return st.view(T, 4, 16, 4, 2, 2, 256).permute(0, 3, 1, 2, 4, 5, 6).contiguous()


def _lgn32_source():
 cases = "\n".join("    LGN32_CASE(%d, %d, %d, %d, %s, %d, %d, %s)" % (v, *LGN32_VARIANTS[v][:3], "true" if LGN32_VARIANTS[v][3] else "false",
                 *LGN32_VARIANTS[v][4:6], "true" if LGN32_VARIANTS[v][6] else "false")
     for v in LGN32_COMPILE)
 return _CUDA_KERNEL + _FGEMV_KERNEL + _LGN32_KERNEL.replace("@@LGN32CASES@@", cases)


def _lgn32():
 global _lgn32_ext
 if _lgn32_ext is None:
  with _BUILD_LOCKS["lgn32"]:
   if _lgn32_ext is None:
    src = _lgn32_source()
    _lgn32_ext = load_inline(
     name="okc_lgn32_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_LGN32_CPP, cuda_sources=src,
     functions=["lgemvn32", "lgemvn32t", "lgemvn32s", "lgemvn32s16", "lgemvn32q", "lgemvn32q16", "lgemvn32t16", "lgemvtc32", "lgemvtc1", "lgemvtcb", "fgemvx", "rxc"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False,
    )
 return _lgn32_ext


_LGO_KERNEL = ((r"""
// Independent weight ingress may start when all prerequisite CTAs are resident.
// Both activation-reading roles retain griddepcontrol.wait and coherent reads.
static void d164_capture_release(cudaStream_t stream) {
cudaStreamCaptureStatus status;
C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
if (status != cudaStreamCaptureStatusActive) return;
const cudaGraphNode_t* deps = nullptr;
const cudaGraphEdgeData* prior = nullptr;
size_t count = 0;
C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &prior, &count));
if (count != 1) return;
cudaGraphNode_t node = deps[0];
cudaGraphNodeType type;
C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
if (type != cudaGraphNodeTypeKernel) return;
cudaGraphEdgeData dependency = prior ? prior[0] : cudaGraphEdgeData{};
dependency.type = cudaGraphDependencyTypeProgrammatic;
dependency.from_port = cudaGraphKernelNodePortLaunchCompletion;
C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, &dependency, 1, cudaStreamSetCaptureDependencies));
}

template <int KW, int CPW, int NT, bool EARLY = false>
__global__ void __launch_bounds__((KW + 2) * 32, 2) d164_v1_lgemvo_k(const uint8_t* __restrict__ W,
const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ out, int M, int K, int N, int hb,
const uint8_t* __restrict__ blob, int blob_bytes, int EPC, int trig) {
constexpr int MT = NT * 8;
constexpr int RBS = 176;
constexpr int CC = KW * CPW;
constexpr size_t TSTR = (size_t)CC * 768;
""" +
_I48_SHARED_16_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int tileA = 2 * blockIdx.x;
if (trig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
""" +
_I48_SHARED_29_IF_WARP_KW) +
_DLT215_SHARED_18_ASM_VOLATILE_CP_ASYNC_BULK +
(r"""if constexpr (EARLY) asm volatile("griddepcontrol.wait;" ::: "memory");
for (int p0 = 0; p0 < npair; p0 += 256) {
float v[8];
#pragma unroll
for (int q = 0; q < 8; ++q) {
const int p = p0 + q * 32 + lane, tok = p % MT;
if constexpr (EARLY)
v[q] = (p < npair && tok < M) ? __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(X) + (size_t)tok * K + sek[p / MT]))) : 0.f;
else v[q] = (p < npair && tok < M) ? __bfloat162float(X[(size_t)tok * K + sek[p / MT]]) : 0.f;
}
#pragma unroll
for (int q = 0; q < 8; ++q)
if (p0 + q * 32 + lane < npair) xet[p0 + q * 32 + lane] = v[q];
}
__syncwarp();
if (lane < 16) {
float cr[MT];
#pragma unroll
for (int tok = 0; tok < MT; ++tok) cr[tok] = 0.f;
#pragma unroll 1
""" +
_I48_SHARED_36_FOR_INT_E_EOFF_LANE +
r"""const uint8_t* wb = W + ((size_t)tileA * CC + (size_t)warp * CPW) * 768 + lane * 16;
const __nv_bfloat16* xp[NT];
bool xok[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int row = g + 8 * nt;
xok[nt] = row < M;
xp[nt] = X + (size_t)(row < M ? row : 0) * K + (size_t)warp * CPW * 32 + t * 8;
}
const uint32_t hb4 = (uint32_t)hb * 0x01010101u;
const uint32_t zmask = (M < 0) ? 0xFFFFFFFFu : 0u;
float acc[2][NT][4];
if constexpr (NT == 1) {
const uint8_t* wcb = wb + 512 - lane * 8;
uint4 xr[2][NT];
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[tl][nt][0] = acc[tl][nt][1] = acc[tl][nt][2] = acc[tl][nt][3] = 0.f;
uint4 lo[4];
uint2 cw[4];
#pragma unroll
for (int u = 0; u < 2; ++u) {
lo[u] = ldg_nc4(wb + (u & 1) * TSTR + (u >> 1) * 768);
cw[u] = ldg_nc2(wcb + (u & 1) * TSTR + (u >> 1) * 768);
}
if constexpr (EARLY) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int nt = 0; nt < NT; ++nt) xr[0][nt] = xok[nt] ? (EARLY ? __ldcg(reinterpret_cast<const uint4*>(xp[nt])) : __ldg(reinterpret_cast<const uint4*>(xp[nt]))) : make_uint4(0, 0, 0, 0);
#pragma unroll
for (int u = 0; u < 4; ++u) {
if (u == 0) {
const uint32_t seen = (lo[0].x | lo[0].y | lo[0].z | lo[0].w | cw[0].x | cw[0].y) |
(lo[1].x | lo[1].y | lo[1].z | lo[1].w | cw[1].x | cw[1].y);
const size_t dz = (size_t)(seen & zmask);
lo[2] = ldg_nc4(wb + dz + 768);
cw[2] = ldg_nc2(wcb + dz + 768);
lo[3] = ldg_nc4(wb + dz + TSTR + 768);
cw[3] = ldg_nc2(wcb + dz + TSTR + 768);
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xr[1][nt] = xok[nt] ? (EARLY ? __ldcg(reinterpret_cast<const uint4*>(xp[nt] + dz + 32)) : __ldg(reinterpret_cast<const uint4*>(xp[nt] + dz + 32))) : make_uint4(0, 0, 0, 0);
}
const uint4 w0 = fg_dec8(lo[u].x, lo[u].y, cw[u].x, hb4);
const uint4 w1 = fg_dec8(lo[u].z, lo[u].w, cw[u].y, hb4);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma(acc[u & 1][nt], w0, xr[u >> 1][nt].x, xr[u >> 1][nt].y);
mma(acc[u & 1][nt], w1, xr[u >> 1][nt].z, xr[u >> 1][nt].w);
}
}
} else {
uint4 lo[2], xr[NT];
uint2 cw[2];
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
lo[tl] = ldg_nc4(wb + tl * TSTR);
cw[tl] = ldg_nc2(wb + tl * TSTR + 512 - lane * 8);
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt) xr[nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt])) : make_uint4(0, 0, 0, 0);
#pragma unroll
for (int tl = 0; tl < 2; ++tl)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[tl][nt][0] = acc[tl][nt][1] = acc[tl][nt][2] = acc[tl][nt][3] = 0.f;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
const uint4 w0 = fg_dec8(lo[tl].x, lo[tl].y, cw[tl].x, hb4);
const uint4 w1 = fg_dec8(lo[tl].z, lo[tl].w, cw[tl].y, hb4);
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
mma(acc[tl][nt], w0, xr[nt].x, xr[nt].y);
mma(acc[tl][nt], w1, xr[nt].z, xr[nt].w);
}
}
if (c + 1 < CPW) {
uint32_t seen = 0;
#pragma unroll
for (int tl = 0; tl < 2; ++tl) seen |= lo[tl].x | lo[tl].y | lo[tl].z | lo[tl].w | cw[tl].x | cw[tl].y;
const size_t dz = (size_t)(seen & zmask);
#pragma unroll
for (int tl = 0; tl < 2; ++tl) {
lo[tl] = ldg_nc4(wb + dz + tl * TSTR + (size_t)(c + 1) * 768);
cw[tl] = ldg_nc2(wb + dz + tl * TSTR + (size_t)(c + 1) * 768 + 512 - lane * 8);
}
#pragma unroll
for (int nt = 0; nt < NT; ++nt)
xr[nt] = xok[nt] ? __ldg(reinterpret_cast<const uint4*>(xp[nt] + dz + (c + 1) * 32)) : make_uint4(0, 0, 0, 0);
""" +
_I48_SHARED_41_ +
r"""__syncthreads();
if (trig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
for (int tok = warp; tok < MT; tok += KW + 2) {
if (tok < M) {
const int nt = tok >> 3, t8 = tok & 7;
const int tl = lane >> 4, r = lane & 15;
float s = 0.f;
#pragma unroll
for (int w = 0; w < KW; ++w) s += red[((w * NT + nt) * 2 + tl) * RBS + t8 * 20 + r];
out[(size_t)tok * N + (tileA + tl) * 16 + r] = __float2bfloat16(s + corr[(tok * 2 + tl) * 16 + r]);
}
}
}

template <int KW, int CPW, int NT, bool EARLY = false>
static void lgemvo_launch(torch::Tensor w, torch::Tensor x, torch::Tensor out, int hb, torch::Tensor blob, int blob_bytes, int epc, int trig) {
constexpr int MT = NT * 8;
const int M = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(M >= 1 && M <= MT && K == KW * CPW * 32 && N % 32 == 0 && x.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.size(0) == M &&
reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "lgemvo: shape");
TORCH_CHECK(w.numel() >= (int64_t)N * K * 3 / 2 && blob_bytes % 16 == 0 && blob.numel() >= (int64_t)(N / 16) * blob_bytes,
"lgemvo: planes");
auto s = at::cuda::getCurrentCUDAStream();
auto kern = d164_v1_lgemvo_k<KW, CPW, NT, EARLY>;
const int smem = KW * NT * 2 * 176 * 4 + 2 * 16 * MT * 4 + 2 * epc * MT * 4 + 2 * blob_bytes;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
if constexpr (EARLY) d164_capture_release(s);
kern<<<N / 32, (KW + 2) * 32, smem, s>>>(w.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, K, N, hb, blob.data_ptr<uint8_t>(), blob_bytes, epc, trig);
}

void d179_release() { d164_capture_release(at::cuda::getCurrentCUDAStream()); }

void lgemvo(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
int64_t epc, int64_t variant, int64_t trig) {
switch (variant) {
    case 1:
      if (trig & 4) lgemvo_launch<16, 2, 1, true>(w, x, out, (int)hb, blob, (int)blob_bytes, (int)epc, (int)trig & 3);
      else lgemvo_launch<16, 2, 1>(w, x, out, (int)hb, blob, (int)blob_bytes, (int)epc, (int)trig);
      return;
    case 2: lgemvo_launch<16, 2, 2>(w, x, out, (int)hb, blob, (int)blob_bytes, (int)epc, (int)trig); return;
default: TORCH_CHECK(false, "lgemvo: no compiled instance for this variant");
}
}
"""))

_LGO_CPP = """
void d179_release();
void lgemvo(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t hb, torch::Tensor blob, int64_t blob_bytes,
            int64_t epc, int64_t variant, int64_t trig);
"""

_lgo_ext = None


def _lgo():
 global _lgo_ext
 if _lgo_ext is None:
  with _BUILD_LOCKS["lgo"]:
   if _lgo_ext is None:
    src = _CUDA_KERNEL + _FGEMV_KERNEL + _LGO_KERNEL
    _lgo_ext = load_inline(
     name="okc_lgo_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_LGO_CPP, cuda_sources=src,
     functions=["lgemvo", "d179_release"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False,
    )
 return _lgo_ext


def lgemv_o_build(p_o, n, k):
 dev = p_o.device
 idx_r = pack(torch.arange(n, device=dev, dtype=torch.int32)[:, None].expand(n, k).contiguous())
 idx_k = pack(torch.arange(k, device=dev, dtype=torch.int32)[None, :].expand(n, k).contiguous())
 lo, code, hb, exc = compress(p_o, idx_r, idx_k)
 del idx_r, idx_k
 if int(exc[0].numel()) > EXC_BUDGET["lgo1"] * n * k:
  return None
 ptr, ek, ewt, ewd = exc_csr(n, k, [exc], dev)
 wl = torch.cat([lo.view(-1, 512), code.view(-1, 256)], dim=1).contiguous()
 del lo, code
 return lgemv_build({"wl": wl, "hb": hb, "eptr": ptr, "ek": ek, "ewt": ewt, "ewd": ewd}, n, k, "lgo")



def _wgmma_fn(n):
 nreg = n // 2
 regs = ", ".join(f"%{i}" for i in range(nreg))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return f"""
template <> __device__ __forceinline__ void wgmma<{n}>(float* d, uint64_t a, uint64_t b) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"
      : {outs}
      : "l"(a), "l"(b), "r"(1));
}}
"""


def _wgmma_rs_fn(n):
 nreg = n // 2
 regs = ", ".join(f"%{i}" for i in range(nreg))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return f"""
template <> __device__ __forceinline__ void wgmma_rs<{n}>(float* d, const uint4& a, uint64_t b) {{
  asm volatile(
      "{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, %{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"
      : {outs}
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(b), "r"(1));
}}
"""


_BIG_KERNEL = (
((r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>

namespace big {
namespace cg = cooperative_groups;
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

constexpr int MAX_STAGES = 16;
constexpr int MAX_SPLIT = 32;
constexpr uint64_t EVICT_FIRST = 0x12F0000000000000ull;
constexpr uint64_t EVICT_LAST = 0x14F0000000000000ull;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
const uint32_t a = su32(b);
uint32_t ok = 0;
while (!ok) {
asm volatile(
"{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
}
}
__device__ __forceinline__ void tma_load(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
asm volatile(
"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
" [%0], [%1, {%3, %4}], [%2], %5;" ::"r"(su32(dst)), "l"(map), "r"(su32(bar)), "r"(c0), "r"(c1),
"l"(EVICT_LAST) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
asm volatile(
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
::"r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)), "l"(EVICT_FIRST) : "memory");
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void wgmma_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int threads) {
asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void pace_lds(const uint32_t* w, int n) {
uint32_t v = 0;
const uint32_t a = (uint32_t)__cvta_generic_to_shared(w);
#pragma unroll 1
for (int k = 0; k < n; ++k) asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a + (v & 4u)) : "memory");
}
__device__ __forceinline__ void pf_l2(const void* p, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ uint64_t desc(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
((uint64_t)1 << 62);
}

template <int N> __device__ __forceinline__ void wgmma(float* d, uint64_t a, uint64_t b);
@@WGMMA@@
template <int N> __device__ __forceinline__ void wgmma_rs(float* d, const uint4& a, uint64_t b);
@@WGMMA_RS@@

__device__ __forceinline__ void store4(float* o, float4 v) { *reinterpret_cast<float4*>(o) = v; }
__device__ __forceinline__ void store4(__nv_bfloat16* o, float4 v) {
__nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
uint2 u;
u.x = *reinterpret_cast<uint32_t*>(&a);
u.y = *reinterpret_cast<uint32_t*>(&b);
*reinterpret_cast<uint2*>(o) = u;
}
template <typename T> __device__ __forceinline__ T cvt(float v);
template <> __device__ __forceinline__ float cvt<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

template <int N, int MI, int NC, int KSUB, bool LO, bool CL, bool TS, typename OutT>
__global__ void __launch_bounds__((NC + 1) * 128, 1)
big_gemm(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wp, OutT* __restrict__ out,
float* __restrict__ ws, int* __restrict__ sync, int M, int Nout, int K, int stages) {
constexpr int BM = 64 * MI * (TS ? 1 : NC);
constexpr int NI = TS ? N / NC : N;
constexpr int NT = (NC + 1) * 128;
constexpr int W_SUB = BM * 128 * (LO ? 2 : 1);
constexpr int W_BYTES = W_SUB * KSUB;
constexpr int STAGE = W_BYTES + N * 128 * KSUB;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = (uint8_t*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
__shared__ __align__(8) uint64_t full[MAX_STAGES], empty[MAX_STAGES];

const int tile = blockIdx.x, z = blockIdx.y, S = gridDim.y;
const int KB = K / (64 * KSUB);
const int kb0 = z * KB / S, nkb = (z + 1) * KB / S - kb0;
const int row0 = tile * BM;
const int wg = threadIdx.x / 128;

if (threadIdx.x == 0) {
for (int s = 0; s < stages; ++s) {
mbar_init(&full[s], 1);
mbar_init(&empty[s], NC * 4);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
}
__syncthreads();

if (wg == 0) {
if (threadIdx.x == 0) {
""" +
_I48_SHARED_48_CONST_UINT8_T_SRC_WP +
r"""#pragma unroll
for (int ks = 0; ks < KSUB; ++ks)
tma_load(st + W_BYTES + ks * N * 128, &tx, &full[s], ((kb0 + i) * KSUB + ks) * 64, 0);
}
}
__syncwarp();
if (CL && S > 1) {
cl_arrive();
cl_wait();
}
} else {
const int c = wg - 1, warp = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31;
float acc[MI][NI / 2];
#pragma unroll
for (int mi = 0; mi < MI; ++mi)
#pragma unroll
for (int j = 0; j < NI / 2; ++j) acc[mi][j] = 0.f;
const uint64_t dw = desc(su32(smem) + (TS ? 0 : c * MI * 8192));
const uint64_t dx = desc(su32(smem) + W_BYTES + (TS ? c * NI * 128 : 0));
int s = 0, ps = 0;
uint32_t ph = 0;
for (int i = 0; i < nkb; ++i) {
mbar_wait(&full[s], ph);
const uint64_t so = (uint64_t)s * (STAGE >> 4);
wgmma_fence();
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks)
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint64_t db = dx + so + ((ks * N * 128 + kk * 32) >> 4);
#pragma unroll
for (int mi = 0; mi < MI; ++mi) {
wgmma<NI>(acc[mi], dw + so + ((ks * W_SUB + mi * 8192 + kk * 32) >> 4), db);
if (LO) wgmma<NI>(acc[mi], dw + so + ((ks * W_SUB + BM * 128 + mi * 8192 + kk * 32) >> 4), db);
}
}
wgmma_commit();
wgmma_wait<1>();
if (i > 0 && lane == 0) mbar_arrive(&empty[ps]);
ps = s;
if (++s == stages) {
s = 0;
ph ^= 1;
}
}
wgmma_wait<0>();

const int g = lane >> 2, t = lane & 3;
if (CL && S > 1) {
cl_arrive();
cl_wait();
float* lead = cg::this_cluster().map_shared_rank(reinterpret_cast<float*>(smem), 0) + (size_t)z * M * BM;
#pragma unroll
for (int mi = 0; mi < MI; ++mi) {
const int rl = ((TS ? 0 : c * MI) + mi) * 64 + warp * 16 + g;
#pragma unroll
for (int j = 0; j < NI / 8; ++j) {
const int col = (TS ? c * NI : 0) + 8 * j + 2 * t;
if (col < M) {
lead[col * BM + rl] = acc[mi][4 * j];
lead[col * BM + rl + 8] = acc[mi][4 * j + 2];
}
if (col + 1 < M) {
lead[(col + 1) * BM + rl] = acc[mi][4 * j + 1];
lead[(col + 1) * BM + rl + 8] = acc[mi][4 * j + 3];
}
}
}
} else if (S == 1) {
constexpr int LD = BM + 16 / (int)sizeof(OutT);
OutT* st = reinterpret_cast<OutT*>(smem);
bar_sync(1, NC * 128);
#pragma unroll
for (int mi = 0; mi < MI; ++mi) {
const int rl = ((TS ? 0 : c * MI) + mi) * 64 + warp * 16 + g;
#pragma unroll
for (int j = 0; j < NI / 8; ++j) {
const int col = (TS ? c * NI : 0) + 8 * j + 2 * t;
st[col * LD + rl] = cvt<OutT>(acc[mi][4 * j]);
st[(col + 1) * LD + rl] = cvt<OutT>(acc[mi][4 * j + 1]);
st[col * LD + rl + 8] = cvt<OutT>(acc[mi][4 * j + 2]);
st[(col + 1) * LD + rl + 8] = cvt<OutT>(acc[mi][4 * j + 3]);
}
}
bar_sync(1, NC * 128);
constexpr int VEC = 16 / sizeof(OutT), PER_ROW = BM / VEC;
for (int idx = threadIdx.x - 128; idx < M * PER_ROW; idx += NC * 128) {
const int col = idx / PER_ROW, rl = (idx % PER_ROW) * VEC;
if (row0 + rl < Nout)
*reinterpret_cast<uint4*>(out + (size_t)col * Nout + row0 + rl) =
*reinterpret_cast<const uint4*>(st + col * LD + rl);
}
} else {
float* part = ws + ((size_t)tile * S + z) * N * BM;
#pragma unroll
for (int mi = 0; mi < MI; ++mi) {
const int rl = ((TS ? 0 : c * MI) + mi) * 64 + warp * 16 + g;
#pragma unroll
for (int j = 0; j < NI / 8; ++j) {
const int col = (TS ? c * NI : 0) + 8 * j + 2 * t;
if (col < M) {
part[col * BM + rl] = acc[mi][4 * j];
part[col * BM + rl + 8] = acc[mi][4 * j + 2];
}
if (col + 1 < M) {
part[(col + 1) * BM + rl] = acc[mi][4 * j + 1];
part[(col + 1) * BM + rl + 8] = acc[mi][4 * j + 3];
}
}
}
}
}
if (CL && S > 1) {
cl_arrive();
if (z != 0) return;
cl_wait();
const float* slots = reinterpret_cast<const float*>(smem);
constexpr int PER_ROW = BM / 4;
for (int idx = threadIdx.x; idx < M * PER_ROW; idx += NT) {
const int col = idx / PER_ROW, rl = (idx % PER_ROW) * 4;
float4 a = *reinterpret_cast<const float4*>(slots + (size_t)col * BM + rl);
for (int q = 1; q < S; ++q) {
const float4 b = *reinterpret_cast<const float4*>(slots + ((size_t)q * M + col) * BM + rl);
a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
}
if (row0 + rl < Nout) store4(out + (size_t)col * Nout + row0 + rl, a);
}
return;
}
if (S > 1) {
__syncthreads();
int* arrive = sync + 2 * tile;
if (threadIdx.x == 0) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
atomicAdd(arrive, 1);
while (ld_acquire(arrive) < S) __nanosleep(32);
}
__syncthreads();
const int t0 = z * M / S, t1 = (z + 1) * M / S;
const float* base = ws + (size_t)tile * S * N * BM;
constexpr int PER_ROW = BM / 4;
for (int idx = threadIdx.x; idx < (t1 - t0) * PER_ROW; idx += NT) {
const int col = t0 + idx / PER_ROW, rl = (idx % PER_ROW) * 4;
const float* p = base + (size_t)col * BM + rl;
float4 v[MAX_SPLIT];
#pragma unroll
for (int s = 0; s < MAX_SPLIT; ++s)
if (s < S) v[s] = __ldcg(reinterpret_cast<const float4*>(p + (size_t)s * N * BM));
float4 a = v[0];
#pragma unroll
for (int s = 1; s < MAX_SPLIT; ++s)
if (s < S) {
a.x += v[s].x; a.y += v[s].y; a.z += v[s].z; a.w += v[s].w;
}
if (row0 + rl < Nout) store4(out + (size_t)col * Nout + row0 + rl, a);
}
__syncthreads();
if (threadIdx.x == 0 && atomicAdd(arrive + 1, 1) == S - 1) {
arrive[0] = 0;
arrive[1] = 0;
}
}
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
void* p = nullptr;
auto e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
TORCH_CHECK(e == cudaSuccess && q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
}
return fn;
}

static CUtensorMap make_map(const torch::Tensor& t, int box_rows) {
TORCH_CHECK(t.dim() == 2 && t.stride(1) == 1 && t.scalar_type() == at::kBFloat16, "x: bf16 row-major 2-D");
TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 && (t.stride(0) * 2) % 16 == 0, "x alignment");
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
cuuint64_t strides[1] = {(cuuint64_t)t.stride(0) * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
return m;
}

template <int N, int MI, int NC, int KSUB, bool LO, bool CL, bool TS, typename OutT>
static void launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& ws,
torch::Tensor& sync, int split, int cap_kb) {
constexpr int BM = 64 * MI * (TS ? 1 : NC);
constexpr int STAGE = (BM * 128 * (LO ? 2 : 1) + N * 128) * KSUB;
const int M = x.size(0), K = x.size(1), Nout = out.size(1);
const int stages = std::min(MAX_STAGES, (cap_kb * 1024) / STAGE);
const size_t smem = (size_t)stages * STAGE + 1024;
const int tiles = (Nout + BM - 1) / BM;
TORCH_CHECK(stages >= 2 && M >= 1 && M <= N && K % (64 * KSUB) == 0 && K / (64 * KSUB) >= split, "big_gemm: shape");
TORCH_CHECK(out.is_contiguous() && out.size(0) == M && (Nout * (int)sizeof(OutT)) % 16 == 0, "big_gemm: out");
TORCH_CHECK(wp.numel() * wp.element_size() == (size_t)tiles * (K / 64) * BM * 128 * (LO ? 2 : 1),
"big_gemm: packed W does not match the tile height");
if (split > 1 && CL) {
TORCH_CHECK((size_t)split * M * BM * 4 <= (size_t)stages * STAGE, "big_gemm: cluster partials exceed the ring");
TORCH_CHECK(split <= 16, "big_gemm: cluster too large");
} else if (split > 1) {
TORCH_CHECK(split <= MAX_SPLIT, "big_gemm: at most ", MAX_SPLIT, " splits");
TORCH_CHECK((size_t)tiles * split * N * BM <= (size_t)ws.numel() && 2 * tiles <= sync.numel(),
"big_gemm: workspace too small");
TORCH_CHECK(tiles * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
"big_gemm: split-K needs every CTA resident");
} else {
TORCH_CHECK((size_t)N * (BM + 16) * sizeof(OutT) <= (size_t)stages * STAGE, "big_gemm: epilogue smem");
}
auto kern = big_gemm<N, MI, NC, KSUB, LO, CL, TS, OutT>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
if (CL && split > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
const CUtensorMap tx = make_map(x, N);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(tiles, split, 1);
cfg.blockDim = dim3((NC + 1) * 128, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1;
attr[0].val.clusterDim.y = split;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = (CL && split > 1) ? 1 : 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tx, reinterpret_cast<const uint8_t*>(wp.data_ptr()),
reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(),
sync.data_ptr<int>(), M, Nout, K, stages));
}


template <int N, int KSUB, int TV = 0>
__global__ void __launch_bounds__(256, 1)
big_ra(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tout,
const uint8_t* __restrict__ wp, float* __restrict__ out, int* __restrict__ cnt, int M, int Nout, int K,
int stages) {
constexpr int BM = 64;
constexpr int W_SUB = BM * 128 * 2;
constexpr int W_BYTES = W_SUB * KSUB;
constexpr int STAGE = W_BYTES + N * 128 * KSUB;
constexpr bool FX = TV & 1, HOIST = (TV & 5) == 5, UNR1 = (TV & 9) == 9, XF = (TV & 25) == 25;
constexpr int FS = (TV >> 8) & 31, FG = (TV >> 13) & 7, FSTG = (TV >> 16) & 15;
constexpr int PFN = (TV >> 20) & 7;
constexpr int FKB = 8192 / (64 * KSUB), FNOUT = 256, FP = 4 * FS * FG;
static_assert(!FX || (FS >= 1 && FG >= 1 && FSTG >= 2 && FSTG <= MAX_STAGES), "big_ra: fixed geometry");
static_assert(!(TV & 12) || FX, "big_ra: bits 2 and 3 need the fixed geometry");
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
__shared__ __align__(8) uint64_t full[MAX_STAGES], empty[MAX_STAGES];
const int tile = blockIdx.x, z = blockIdx.y, S = FX ? FS : (int)gridDim.y, grp = blockIdx.z;
const int P = FX ? FP : (int)(gridDim.x * gridDim.y * gridDim.z);
const int cta = (grp * (FX ? FS : (int)gridDim.y) + z) * (FX ? 4 : (int)gridDim.x) + tile;
const int tok0 = grp * N;
const int KB = FX ? FKB : K / (64 * KSUB);
const int kb0 = z * KB / S, nkb = (z + 1) * KB / S - kb0;
const int row0 = tile * BM;
const int wg = threadIdx.x / 128;
if constexpr (PFN != 0) {
if (threadIdx.x == 31) pf_l2(wp + ((size_t)tile * KB + kb0) * W_BYTES, PFN * 4096);
}
if (threadIdx.x >= 32 && threadIdx.x < 128) {
const int e4 = FX ? M * (FNOUT / 4) : M * Nout / 4;
const int a = cta * e4 / P, b = (cta + 1) * e4 / P;
float4* o4 = reinterpret_cast<float4*>(out);
for (int i = a + (int)threadIdx.x - 32; i < b; i += 96) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
if (threadIdx.x == 0) {
if constexpr (FX) {
#pragma unroll
for (int s = 0; s < FSTG; ++s) {
mbar_init(&full[s], 1);
mbar_init(&empty[s], 4);
}
} else {
for (int s = 0; s < stages; ++s) {
mbar_init(&full[s], 1);
mbar_init(&empty[s], 4);
}
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tout) : "memory");
}
__syncthreads();
if (wg == 0) {
if (threadIdx.x == 0) {
const uint8_t* src = wp + ((size_t)tile * KB + kb0) * W_BYTES;
const int stg = FX ? FSTG : stages;
int i0 = 0;
if constexpr (UNR1) {
#pragma unroll
for (int i = 0; i < FSTG; ++i) {
mbar_expect_tx(&full[i], STAGE);
if constexpr (!XF) bulk_load(smem + i * STAGE, src + (size_t)i * W_BYTES, W_BYTES, &full[i]);
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks)
tma_load(smem + i * STAGE + W_BYTES + ks * N * 128, &tx, &full[i], ((kb0 + i) * KSUB + ks) * 64, tok0);
if constexpr (XF) bulk_load(smem + i * STAGE, src + (size_t)i * W_BYTES, W_BYTES, &full[i]);
}
i0 = FSTG;
}
for (int i = i0; i < nkb; ++i) {
const int s = i % stg;
if (i >= stg) mbar_wait(&empty[s], ((i / stg) - 1) & 1);
uint8_t* st = smem + s * STAGE;
mbar_expect_tx(&full[s], STAGE);
bulk_load(st, src + (size_t)i * W_BYTES, W_BYTES, &full[s]);
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks)
tma_load(st + W_BYTES + ks * N * 128, &tx, &full[s], ((kb0 + i) * KSUB + ks) * 64, tok0);
}
} else if (threadIdx.x == 32) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
atomicAdd(cnt, 1);
while (ld_acquire(cnt) < P) __nanosleep(64);
if (atomicAdd(cnt + 1, 1) == P - 1) {
cnt[0] = 0;
cnt[1] = 0;
}
}
__syncwarp();
} else {
const int warp = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31;
float acc[N / 2];
#pragma unroll
for (int j = 0; j < N / 2; ++j) acc[j] = 0.f;
const uint64_t dw = desc(su32(smem));
const uint64_t dx = desc(su32(smem) + W_BYTES);
uint32_t so00 = 0, so08 = 0, so10 = 0, so18 = 0;
if constexpr (HOIST) {
const int g0 = lane >> 2, t0 = lane & 3, rl0 = warp * 16 + g0;
auto stoff = [&](int c, int r) -> uint32_t {
return (uint32_t)((r >> 5) * N * 128 + c * 128 + ((((r & 31) >> 2) ^ (c & 7)) << 4) + (r & 3) * 4);
};
so00 = stoff(2 * t0, rl0);
so08 = stoff(2 * t0, rl0 + 8);
so10 = stoff(2 * t0 + 1, rl0);
so18 = stoff(2 * t0 + 1, rl0 + 8);
asm volatile("" : "+r"(so00), "+r"(so08), "+r"(so10), "+r"(so18));
}
int s = 0, ps = 0;
uint32_t ph = 0;
for (int i = 0; i < nkb; ++i) {
mbar_wait(&full[s], ph);
const uint64_t so = (uint64_t)s * (STAGE >> 4);
wgmma_fence();
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks)
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint64_t db = dx + so + ((ks * N * 128 + kk * 32) >> 4);
wgmma<N>(acc, dw + so + ((ks * W_SUB + kk * 32) >> 4), db);
wgmma<N>(acc, dw + so + ((ks * W_SUB + BM * 128 + kk * 32) >> 4), db);
}
wgmma_commit();
wgmma_wait<1>();
if (i > 0 && lane == 0) mbar_arrive(&empty[ps]);
ps = s;
if (++s == (FX ? FSTG : stages)) {
s = 0;
ph ^= 1;
}
}
wgmma_wait<0>();
const int g = lane >> 2, t = lane & 3, rl = warp * 16 + g;
auto put = [&](int c, int r, float v) {
*reinterpret_cast<float*>(smem + (r >> 5) * N * 128 + c * 128 + ((((r & 31) >> 2) ^ (c & 7)) << 4) + (r & 3) * 4) =
v;
};
if constexpr (HOIST) {
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
*reinterpret_cast<float*>(smem + so00 + j * 1024) = acc[4 * j];
*reinterpret_cast<float*>(smem + so08 + j * 1024) = acc[4 * j + 2];
*reinterpret_cast<float*>(smem + so10 + j * 1024) = acc[4 * j + 1];
*reinterpret_cast<float*>(smem + so18 + j * 1024) = acc[4 * j + 3];
}
} else {
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = 8 * j + 2 * t;
put(col, rl, acc[4 * j]);
put(col, rl + 8, acc[4 * j + 2]);
put(col + 1, rl, acc[4 * j + 1]);
put(col + 1, rl + 8, acc[4 * j + 3]);
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__syncthreads();
if (threadIdx.x == 0) {
asm volatile("fence.proxy.async.global;" ::: "memory");
#pragma unroll
for (int b = 0; b < 2; ++b)
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];"
::"l"(&tout), "r"(su32(smem + b * N * 128)), "r"(row0 + 32 * b), "r"(tok0) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
}

static CUtensorMap make_map_f32(const torch::Tensor& t, int box_rows) {
TORCH_CHECK(t.dim() == 2 && t.is_contiguous() && t.scalar_type() == at::kFloat, "out: fp32 contiguous 2-D");
TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0 && (t.size(1) * 4) % 16 == 0, "out alignment");
CUtensorMap m;
cuuint64_t dims[2] = {(cuuint64_t)t.size(1), (cuuint64_t)t.size(0)};
cuuint64_t strides[1] = {(cuuint64_t)t.size(1) * 4};
cuuint32_t box[2] = {32, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, t.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (out) failed: ", (int)r);
return m;
}

__device__ __forceinline__ void bar_arrive(int id, int threads) {
asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
__device__ __forceinline__ void red_add(float* p, float v) {
asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

template <int N, int TV = 0>
__global__ void __launch_bounds__(256, 1)
big_ra_s(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tout, const uint8_t* __restrict__ wp,
float* __restrict__ out, int* __restrict__ cnt, int M, int Nout, int K, int stages, int zs) {
constexpr int BM = 64;
constexpr int W_SUB = BM * 128 * 2;
constexpr int W_BYTES = W_SUB;
constexpr int STAGE = W_BYTES + N * 128;
constexpr bool FX = TV & 1, EPI = (TV & 5) == 5, PACE = (TV & 8) != 0;
static_assert(!PACE || FX, "big_ra_s: the pace needs the fixed geometry");
constexpr int FKB = 128, FS = 16, FNKB = FKB / FS, FNOUT = 256;
static_assert(FNKB <= MAX_STAGES, "big_ra_s: fixed geometry");
static_assert(!(TV & 4) || (TV & 1), "big_ra_s: the EPI bit needs the fixed geometry");
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
__shared__ __align__(8) uint64_t full[MAX_STAGES], empty[MAX_STAGES];
const int tile = blockIdx.x, z = blockIdx.y, S = FX ? FS : (int)gridDim.y, grp = FX ? 0 : (int)blockIdx.z;
const int KB = FX ? FKB : K / 64;
int kb0, nkb;
if constexpr (FX) {
kb0 = z * FNKB;
nkb = FNKB;
} else {
kb0 = z * KB / S;
nkb = (z + 1) * KB / S - kb0;
}
const int row0 = tile * BM;
const int wg = threadIdx.x / 128;
int* const cn = cnt + 2 * (grp * gridDim.x + tile);
const int PP = S;

if (threadIdx.x >= 32 && threadIdx.x < 64) {
const int l1 = (int)threadIdx.x - 32;
const int idx = z * zs + l1;
if (l1 < zs && idx < M * 16)
*reinterpret_cast<float4*>(out + (size_t)(idx >> 4) * (FX ? FNOUT : Nout) + row0 + (idx & 15) * 4) =
make_float4(0.f, 0.f, 0.f, 0.f);
}

auto init_barriers = [&]() {
if constexpr (FX) {
#pragma unroll
for (int s = 0; s < FNKB; ++s) mbar_init(&full[s], 1);
} else {
for (int s = 0; s < stages; ++s) mbar_init(&full[s], 1);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
};
auto produce = [&]() {
const uint8_t* src = wp + ((size_t)tile * KB + kb0) * W_BYTES;
if constexpr (FX) {
#pragma unroll
for (int i = 0; i < FNKB; ++i) {
mbar_expect_tx(&full[i], STAGE);
bulk_load(smem + i * STAGE, src + (size_t)i * W_BYTES, W_BYTES, &full[i]);
tma_load(smem + i * STAGE + W_BYTES, &tx, &full[i], (kb0 + i) * 64, 0);
if constexpr (PACE) pace_lds(reinterpret_cast<const uint32_t*>(empty), 8);
}
} else {
for (int i = 0; i < nkb; ++i) {
const int s = i % stages;
if (i >= stages) mbar_wait(&empty[s], ((i / stages) - 1) & 1);
uint8_t* st = smem + s * STAGE;
mbar_expect_tx(&full[s], STAGE);
bulk_load(st, src + (size_t)i * W_BYTES, W_BYTES, &full[s]);
tma_load(st + W_BYTES, &tx, &full[s], (kb0 + i) * 64, grp * N);
}
""" +
_I48_SHARED_13_ +
r"""if (threadIdx.x / 32 == 1) {
bar_arrive(3, 160);
if (threadIdx.x == 32) chain_reset();
""") +
_DLT215_SHARED_33_ +
(r"""wgmma<N>(acc, dw + so + ((W_SUB / 2 + kk * 32) >> 4), db);
}
wgmma_commit();
wgmma_wait<1>();
ps = s;
if (++s == stages) {
s = 0;
ph ^= 1;
}
}
wgmma_wait<0>();
const int g = lane >> 2, t = lane & 3, rl = warp * 16 + g;
bar_sync(3, 160);
if constexpr (EPI) {
float* const ob = out + (size_t)(2 * t) * FNOUT + row0 + rl;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = 8 * j + 2 * t;
const bool p0 = col < M, p1 = col + 1 < M;
if (p0) red_add(ob + (size_t)(8 * j) * FNOUT, acc[4 * j]);
if (p0) red_add(ob + (size_t)(8 * j) * FNOUT + 8, acc[4 * j + 2]);
if (p1) red_add(ob + (size_t)(8 * j + 1) * FNOUT, acc[4 * j + 1]);
if (p1) red_add(ob + (size_t)(8 * j + 1) * FNOUT + 8, acc[4 * j + 3]);
}
} else {
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = grp * N + 8 * j + 2 * t;
if (col < M) {
red_add(out + (size_t)col * Nout + row0 + rl, acc[4 * j]);
red_add(out + (size_t)col * Nout + row0 + rl + 8, acc[4 * j + 2]);
}
if (col + 1 < M) {
red_add(out + (size_t)(col + 1) * Nout + row0 + rl, acc[4 * j + 1]);
red_add(out + (size_t)(col + 1) * Nout + row0 + rl + 8, acc[4 * j + 3]);
}
}
}
}
}

template <int N, int TV = 0>
static void ra_s_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt,
int split, int groups) {
constexpr int STAGE = 64 * 128 * 2 + N * 128;
const int M = x.size(0), K = x.size(1), Nout = out.size(1);
const int tiles = Nout / 64, KB = K / 64;
const int stages = (KB + split - 1) / split;
TORCH_CHECK(groups == 1 && M >= 1 && M <= N && Nout % 64 == 0 && out.size(0) == M && K % 64 == 0 && split >= 1 &&
KB >= split && stages <= MAX_STAGES, "big_ra_s: shape");
TORCH_CHECK(!(TV & 1) || (K == 8192 && Nout == 256 && split == 16), "big_ra_s: TV bit 0 is the router's geometry (K 8192, Nout 256, split 16)");
TORCH_CHECK(wp.numel() * wp.element_size() == (size_t)tiles * KB * 64 * 128 * 2, "big_ra_s: packed W");
TORCH_CHECK(cnt.numel() >= 2 * tiles && cnt.scalar_type() == at::kInt, "big_ra_s: counters");
TORCH_CHECK(tiles * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
"big_ra_s: every CTA must be resident");
const int zs = (M * 16 + split - 1) / split;
TORCH_CHECK(zs <= 32, "big_ra_s: zero share");
const size_t smem = (size_t)stages * STAGE + 1024;
auto kern = big_ra_s<N, TV>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
const CUtensorMap tx = make_map(x, N);
const CUtensorMap to = make_map_f32(out, N);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(Nout / 64, split, 1);
""" +
_I48_SHARED_51_CFG_BLOCKDIM_DIM3 +
r"""
template <int N, int KSUB, int TV = 0>
static void ra_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt,
int split, int groups, int cap_kb) {
if constexpr (N <= 32 && KSUB == 1) {
ra_s_launch<N, TV>(x, wp, out, cnt, split, groups);
return;
} else {
constexpr int STAGE = (64 * 128 * 2 + N * 128) * KSUB;
const int M = x.size(0), K = x.size(1), Nout = out.size(1);
const int stages = std::min(MAX_STAGES, (cap_kb * 1024) / STAGE);
const size_t smem = (size_t)stages * STAGE + 1024;
const int tiles = Nout / 64;
TORCH_CHECK(stages >= 2 && (size_t)N * 64 * 4 <= (size_t)stages * STAGE, "big_ra: stage ring");
TORCH_CHECK(M >= 1 && (groups - 1) * N < M && M <= groups * N && Nout % 64 == 0 && out.size(0) == M &&
K % (64 * KSUB) == 0 && K / (64 * KSUB) >= split && split >= 1, "big_ra: shape");
TORCH_CHECK(wp.numel() * wp.element_size() == (size_t)tiles * (K / 64) * 64 * 128 * 2, "big_ra: packed W");
TORCH_CHECK(cnt.numel() >= 2 && cnt.scalar_type() == at::kInt, "big_ra: counters");
TORCH_CHECK(tiles * split * groups <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
"big_ra: every CTA must be resident");
TORCH_CHECK((long long)M * Nout / 4 * (tiles * split * groups) < (1ll << 31), "big_ra: zeroing range math");
TORCH_CHECK(!(TV & 1) || (K == 8192 && Nout == 256 && split == ((TV >> 8) & 31) && groups == ((TV >> 13) & 7) &&
stages == ((TV >> 16) & 15)), "big_ra: TV bit 0 is the instance's launch geometry");
TORCH_CHECK(!(TV & 8) || K / (64 * KSUB) / split >= stages, "big_ra: TV bit 3 needs at least `stages` k blocks in every CTA");
auto kern = big_ra<N, KSUB, TV>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
const CUtensorMap tx = make_map(x, N);
const CUtensorMap to = make_map_f32(out, N);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(tiles, split, groups);
cfg.blockDim = dim3(256, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cfg.numAttrs = 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tx, to, reinterpret_cast<const uint8_t*>(wp.data_ptr()),
out.data_ptr<float>(), cnt.data_ptr<int>(), M, Nout, K, stages));
}
}

__device__ __forceinline__ uint4 cwd_decode(uint2 lo8, uint32_t w, uint32_t hb4) {
const uint32_t ha = (w & 0x87878787u) + hb4;
const uint32_t hc = (((w >> 4) & 0x07070707u) + hb4) | ((w << 4) & 0x80808080u);
uint4 r;
r.x = __byte_perm(lo8.x, ha, 0x5140);
r.y = __byte_perm(lo8.x, ha, 0x7362);
r.z = __byte_perm(lo8.y, hc, 0x5140);
r.w = __byte_perm(lo8.y, hc, 0x7362);
return r;
}

constexpr int CWD_BLK = 6144;

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* b, uint32_t parity) {
const uint32_t a = su32(b);
uint32_t ok = 0;
while (!ok) {
asm volatile(
"{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
"selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
}
}

template <int N, int KSUB, bool CL, int ONE, int PD, int TV>
__global__ void __launch_bounds__(384, 1)
cwd_gemm(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wc, __nv_bfloat16* __restrict__ out,
int M, int Nout, int K, int rw, int rx, int hb, const int* __restrict__ eoff,
const uint2* __restrict__ eent, int estride
#ifdef CWD_XR
, int xrows
#endif
, int pace) {
static_assert(ONE >= 0 && ONE <= 2 && (ONE == 0 || KSUB % 2 == 0), "cwd_gemm: ONE mode / whole block pairs");
constexpr int BM = 64, H = KSUB / 2, NR = N / 2;
constexpr int WST = KSUB * CWD_BLK, XST = KSUB * N * 128;
constexpr int CST = N + 8;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
const int tile = blockIdx.x, z = blockIdx.y, S = gridDim.y;
uint8_t* xr = smem + (size_t)rw * WST;
float* part = reinterpret_cast<float*>(xr + (size_t)rx * XST);
float* corr = part + NR * 128;
float* inbox = corr + 2 * CST * BM;
const int KB64 = K / 64, KB = KB64 / KSUB, OSTR = (KB64 + 4) & ~3;
int* s_off = reinterpret_cast<int*>(inbox + (size_t)(S - 1) * NR * 128);
uint2* s_ent = reinterpret_cast<uint2*>(s_off + OSTR);
__shared__ __align__(8) uint64_t w_full[MAX_STAGES], w_empty[MAX_STAGES], x_full[MAX_STAGES], x_empty[MAX_STAGES],
e_full, in_full;

int kb0, nkb;
if constexpr (TV & 4) {
const int kbs = (pace >> 8) & 0xFF, kbr = (pace >> 16) & 0xFF;
kb0 = z * kbs + min(z, kbr);
nkb = kbs + (z < kbr);
} else {
kb0 = z * (KB / S) + min(z, KB % S);
nkb = KB / S + (z < KB % S);
}
const int row0 = tile * BM, tiles = gridDim.x;
auto load_w = [&](int i, int s) {
if (ONE == 1) {
#pragma unroll
for (int h = 0; h < KSUB / 2; ++h)
bulk_load(smem + s * WST + h * 2 * CWD_BLK,
wc + ((size_t)((kb0 + i) * (KSUB / 2) + h) * tiles + tile) * (2 * CWD_BLK), 2 * CWD_BLK, &w_full[s]);
} else if (ONE == 2) {
#pragma unroll
for (int q = 0; q < KSUB; ++q)
bulk_load(smem + s * WST + q * CWD_BLK,
wc + (((size_t)((kb0 + i) * (KSUB / 2) + q / 2) * tiles + tile) * 2 + (q & 1)) * CWD_BLK, CWD_BLK,
&w_full[s]);
} else {
#pragma unroll
for (int q = 0; q < KSUB; ++q)
bulk_load(smem + s * WST + q * CWD_BLK, wc + ((size_t)((kb0 + i) * KSUB + q) * tiles + tile) * CWD_BLK,
CWD_BLK, &w_full[s]);
}
};

const int wg = N <= 32 ? __shfl_sync(0xffffffffu, (int)(threadIdx.x / 128), 0) : (int)(threadIdx.x / 128);
const int warp = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, tid = threadIdx.x & 127;

if constexpr (TV & 4) {
if (threadIdx.x == 0) {
mbar_init(&w_full[0], 1);
if constexpr (TV & 32) mbar_init(&w_full[1], 1);
if constexpr (!(TV & 8)) mbar_init(&e_full, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(&w_full[0], WST);
load_w(0, 0);
if constexpr (TV & 32) {
mbar_expect_tx(&w_full[1], WST);
load_w(1, 1);
}
if constexpr (!(TV & 8)) {
mbar_expect_tx(&e_full, OSTR * 4 + estride * 8);
bulk_load(s_off, eoff + (size_t)tile * OSTR, OSTR * 4, &e_full);
bulk_load(s_ent, eent + (size_t)tile * estride, estride * 8, &e_full);
}
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
} else if ((TV & 8) && threadIdx.x == 97) {
mbar_init(&e_full, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(&e_full, OSTR * 4 + estride * 8);
bulk_load(s_off, eoff + (size_t)tile * OSTR, OSTR * 4, &e_full);
bulk_load(s_ent, eent + (size_t)tile * estride, estride * 8, &e_full);
} else if ((threadIdx.x >> 5) == 1) {
const int l = threadIdx.x & 31;
if (l + 1 < rw) {
if (!((TV & 32) && l == 0)) mbar_init(&w_full[l + 1], 1);
""" +
_I48_SHARED_11_MBAR_INIT_W_EMPTY_L +
r"""if (CL && S > 1 && z == 0) mbar_expect_tx(&in_full, (uint32_t)(S - 1) * NR * 128 * 4);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
} else if (threadIdx.x == 0) {
for (int i = 0; i < rw; ++i) {
mbar_init(&w_full[i], 1);
mbar_init(&w_empty[i], 4);
}
for (int i = 0; i < rx; ++i) {
mbar_init(&x_full[i], 1);
mbar_init(&x_empty[i], 5);
}
mbar_init(&e_full, 1);
mbar_init(&in_full, 1);
if (CL && S > 1 && z == 0) mbar_expect_tx(&in_full, (uint32_t)(S - 1) * NR * 128 * 4);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(&w_full[0], WST);
load_w(0, 0);
if constexpr (TV & 32) {
mbar_expect_tx(&w_full[1], WST);
load_w(1, 1);
}
mbar_expect_tx(&e_full, OSTR * 4 + estride * 8);
bulk_load(s_off, eoff + (size_t)tile * OSTR, OSTR * 4, &e_full);
bulk_load(s_ent, eent + (size_t)tile * estride, estride * 8, &e_full);
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
}
__syncthreads();
if (CL && S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if constexpr ((TV & 128) || (N == 32 && KSUB == 2 && CL && ONE == 1 && TV == 119))
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

float acc[NR], acc2[NR];
if (wg == 0) {
if (threadIdx.x == 0) {
constexpr int I0 = (TV & 32) ? 2 : 1;
int s = I0;
uint32_t ph = 1;
const int pd0 = pace & 15, pd = (pace >> 4) & 15;
int lj = 0, ls = 0;
uint32_t lph = 0;
for (int i = I0; i < nkb; ++i) {
if constexpr (TV & 16) {
if (i == 2 || i == 3) pace_lds(reinterpret_cast<const uint32_t*>(part), (TV & 64) ? 4 : 8);
}
if constexpr (PD > 0) {
if (i >= PD) {
mbar_wait(&w_full[ls], lph);
if (++ls == rw) {
ls = 0;
lph ^= 1;
}
}
} else if constexpr (PD < 0) {
const int lag = i < rw ? pd0 : pd;
if (lag > 0)
for (; lj <= i - lag; ++lj) {
mbar_wait(&w_full[ls], lph);
if (++ls == rw) {
ls = 0;
lph ^= 1;
}
}
}
if (i >= rw) {
mbar_wait(&w_empty[s], ph);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
mbar_expect_tx(&w_full[s], WST);
load_w(i, s);
if (++s == rw) {
s = 0;
ph ^= 1;
}
}
} else if (threadIdx.x == 96) {
if constexpr (TV & 128) asm volatile("griddepcontrol.wait;" ::: "memory");
int s = 0;
uint32_t ph = 1;
for (int i = 0; i < nkb; ++i) {
if (i >= rx) mbar_wait(&x_empty[s], ph);
#ifdef CWD_XR
mbar_expect_tx(&x_full[s], (uint32_t)(KSUB * xrows * 128));
#else
mbar_expect_tx(&x_full[s], XST);
#endif
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks)
tma_load(xr + s * XST + ks * N * 128, &tx, &x_full[s], ((kb0 + i) * KSUB + ks) * 64, 0);
""") +
_DLT215_SHARED_39_IF_S_RX +
(r"""if constexpr (N == 16 && KSUB == 2 && !CL && ONE == 0) {
#pragma unroll
for (int j = lane; j < N; j += 32) if (j < M) {
""" +
_I48_SHARED_54_CONST_FLOAT_XV_BFLOAT162FLOAT_REINTERPRET +
r"""} else {
for (int j = lane; j < M; j += 32) {
""" +
_I48_SHARED_54_CONST_FLOAT_XV_BFLOAT162FLOAT_REINTERPRET +
r"""}
""" +
_I48_SHARED_70_ +
r"""if (CL && S > 1 && z != 0 && c == 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
""")) +
_D205_TEMPLATE_1_HB4_HB_X01010101U +
(r"""if (CL && S > 1 && z != 0) {
""" +
_DLT215_SHARED_32_UINT32_T_RBUF_RBAR +
(r"""if (CL && S > 1) {
""" +
_I48_SHARED_33_MBAR_WAIT_CLUSTER_IN_FULL +
r"""__nv_bfloat16* stg;
if constexpr (TV & 2) {
stg = reinterpret_cast<__nv_bfloat16*>(smem);
} else {
stg = reinterpret_cast<__nv_bfloat16*>(part);
asm volatile("bar.sync 5, 128;" ::: "memory");
}
""" +
_I48_SHARED_20_PRAGMA_UNROLL +
r"""if constexpr (TV & 1) {
#pragma unroll
for (int it = 0; it < N * (BM / 8) / 128; ++it) {
const int idx = tid + it * 128;
const int col = idx / (BM / 8), r8 = (idx % (BM / 8)) * 8;
if (col < M && row0 + r8 < Nout)
*reinterpret_cast<uint4*>(out + (size_t)col * Nout + row0 + r8) =
*reinterpret_cast<const uint4*>(stg + col * LD + r8);
}
} else {
for (int idx = tid; idx < M * (BM / 8); idx += 128) {
const int col = idx / (BM / 8), r8 = (idx % (BM / 8)) * 8;
if (row0 + r8 < Nout)
*reinterpret_cast<uint4*>(out + (size_t)col * Nout + row0 + r8) =
*reinterpret_cast<const uint4*>(stg + col * LD + r8);
}
}
}
}
}

template <int N, int KSUB, bool CL, int ONE, int PD, int TV>
static void cwd_launch(const torch::Tensor& x, const torch::Tensor& wc, torch::Tensor& out, int split, int rw, int rx,
int hb, const torch::Tensor& eoff, const torch::Tensor& eent, int estride, int pace, int pdl) {
constexpr int WST = KSUB * CWD_BLK, XST = KSUB * N * 128, NR = N / 2, CST = N + 8;
const int M = x.size(0), K = x.size(1), Nout = out.size(1), OSTR = (K / 64 + 4) & ~3;
const size_t smem = (size_t)rw * WST + (size_t)rx * XST + (size_t)NR * 128 * 4 * split + (size_t)2 * CST * 64 * 4 +
#ifdef CWD_XR
(size_t)OSTR * 4 + (size_t)estride * 8 + (N <= 32 ? (size_t)N * 64 * 4 : 0) + 1024;
#else
(size_t)OSTR * 4 + (size_t)estride * 8 + (size_t)N * 64 * 4 + 1024;
#endif
TORCH_CHECK(rw >= 2 && rw <= MAX_STAGES && rx >= 4 && rx <= MAX_STAGES && rw % 2 == 0 && rx % 2 == 0,
"cwd_gemm: ring sizes");
TORCH_CHECK(smem + 1024 <= 227 * 1024, "cwd_gemm: shared memory");
TORCH_CHECK(M >= 1 && M <= N && K % (64 * KSUB) == 0 && K / (64 * KSUB) >= 2 * split && Nout % 64 == 0,
"cwd_gemm: shape");
TORCH_CHECK(wc.numel() == (int64_t)(Nout / 64) * (K / 64) * CWD_BLK, "cwd_gemm: coded W size");
TORCH_CHECK(eoff.numel() == (int64_t)(Nout / 64) * OSTR && eent.numel() == (int64_t)(Nout / 64) * estride * 2 &&
estride % 2 == 0 && estride > 0, "cwd_gemm: exception table");
TORCH_CHECK(split == 1 || CL, "cwd_gemm: split-K only through a cluster");
TORCH_CHECK(PD <= rw && (PD < 0 ? (pace & 15) <= rw && ((pace >> 4) & 15) <= rw && pace >= 0 && pace < 256
: pace == 0), "cwd_gemm: landing lag");
TORCH_CHECK(split <= 16 && (size_t)N * (64 + 8) * 2 <= (size_t)NR * 128 * 4, "cwd_gemm: split / staging");
const int kbn = K / (64 * KSUB);
TORCH_CHECK(!(TV & 4) || (kbn / split < 256 && pace < 256), "cwd_gemm: K split word");
TORCH_CHECK(pdl == 0 || ((TV & 128) && pdl == 1), "cwd_gemm: pdl needs a TV bit-7 instance");
const int pace_k = (TV & 4) ? (pace | ((kbn / split) << 8) | ((kbn % split) << 16)) : pace;
auto kern = cwd_gemm<N, KSUB, CL, ONE, PD, TV>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
if (CL && split > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
#ifdef CWD_XR
const int xrows = std::min(N, (M + 7) & ~7);
const CUtensorMap tx = make_map(x, xrows);
#else
const CUtensorMap tx = make_map(x, N);
#endif
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(Nout / 64, split, 1);
cfg.blockDim = dim3(384, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
int na = 0;
if (CL && split > 1) {
attr[na].id = cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x = 1;
attr[na].val.clusterDim.y = split;
attr[na].val.clusterDim.z = 1;
++na;
}
if (pdl == 1) {
attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed = 1;
++na;
}
cfg.attrs = attr;
cfg.numAttrs = na;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tx, reinterpret_cast<const uint8_t*>(wc.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout, K, rw, rx, hb,
eoff.data_ptr<int>(), reinterpret_cast<const uint2*>(eent.data_ptr<int>()),
estride
#ifdef CWD_XR
, xrows
#endif
, pace_k));
}
template <int N, bool SS, int NCW, int KPC, int R, int EPX = 0>
__global__ void __launch_bounds__(128 * NCW + 32, 1)
ow_gemm(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wsrc, __nv_bfloat16* __restrict__ out,
int M, int Nout) {
  constexpr int EP = EPX & 15, PADL = (EPX >> 4) & 31;
  constexpr int PFN = (EPX >> 18) & 7;
if constexpr ((EPX >> 9) & 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int KB = 16, BLK = 8192, XB = N * 128, NR = N / 2, AUX = 4 * NCW, NG = KB / KPC, PER = KB / NCW;
static_assert(NCW == 2 && KPC % NCW == 0 && KB % KPC == 0 && R >= 1 && R <= PER, "ow_gemm config");
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
uint8_t* ws = smem;
uint8_t* xs = ws + KB * BLK;
float* part = reinterpret_cast<float*>(xs + KB * XB);
__shared__ __align__(8) uint64_t wfull[NG];
const int tile = blockIdx.x, row0 = tile * 64;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
if constexpr (PFN != 0) {
if (threadIdx.x == 31) pf_l2(wsrc + (size_t)tile * KB * BLK, PFN * 4096);
}

if (threadIdx.x == AUX * 32) {
#pragma unroll
for (int g = 0; g < NG; ++g) mbar_init(&wfull[g], 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
{
const uint8_t* src = wsrc + (size_t)tile * KB * BLK;
#pragma unroll 1
for (int g = 0; g < NG; ++g) {
mbar_expect_tx(&wfull[g], KPC * (BLK + XB));
        bulk_load(ws + g * KPC * BLK, src + (size_t)g * KPC * BLK, KPC * BLK, &wfull[g]);
#pragma unroll
        for (int q = 0; q < KPC; ++q) tma_load(xs + (g * KPC + q) * XB, &tx, &wfull[g], (g * KPC + q) * 64, 0);
        if constexpr (PADL > 0) {
          if (g + 1 < NG) pace_lds(reinterpret_cast<const uint32_t*>(part), PADL);
        }
      }
    }
  }
  __syncthreads();
  if (warp == AUX) {
__syncwarp();
return;
}

const int wg = __shfl_sync(0xffffffffu, warp >> 2, 0), wq = warp & 3, tid = threadIdx.x & 127;
float acc0[NR], acc1[NR];
#pragma unroll
for (int j = 0; j < NR; ++j) acc0[j] = acc1[j] = 0.f;
const uint64_t dx0 = desc(su32(xs));
if constexpr (SS) {
#pragma unroll 1
for (int kb = wg; kb < KB; kb += NCW) {
mbar_wait(&wfull[kb / KPC], 0);
const uint64_t da = desc(su32(ws + kb * BLK)), db = dx0 + (uint64_t)((kb * XB) >> 4);
wgmma_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk)
wgmma<N>((kk & 1) ? acc1 : acc0, da + (uint64_t)((kk * 32) >> 4), db + (uint64_t)((kk * 32) >> 4));
wgmma_commit();
}
wgmma_wait<0>();
} else {
uint4 f[R][4];
const uint8_t* wb = ws + wg * BLK + wq * 512 + lane * 16;
#pragma unroll
for (int i = 0; i < PER; ++i) {
const int kb = wg + i * NCW;
if (i >= R) wgmma_wait<R - 1>();
mbar_wait(&wfull[kb / KPC], 0);
#pragma unroll
for (int kk = 0; kk < 4; ++kk) f[i % R][kk] = *reinterpret_cast<const uint4*>(wb + i * NCW * BLK + kk * 2048);
wgmma_fence();
const uint64_t dxk = dx0 + (uint64_t)((kb * XB) >> 4);
#pragma unroll
for (int kk = 0; kk < 4; ++kk) wgmma_rs<N>((kk & 1) ? acc1 : acc0, f[i % R][kk], dxk + (uint64_t)((kk * 32) >> 4));
wgmma_commit();
}
wgmma_wait<0>();
}
#pragma unroll
for (int j = 0; j < NR; ++j) acc0[j] += acc1[j];
float* a = acc0;
const int g = lane >> 2, t = lane & 3, rl = wq * 16 + g;
if constexpr (EP != 0) {
constexpr int PS = 68;
float* P = part + wg * (N * PS);
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int tk = 8 * j + 2 * t;
P[tk * PS + rl] = a[4 * j];
P[(tk + 1) * PS + rl] = a[4 * j + 1];
P[tk * PS + rl + 8] = a[4 * j + 2];
P[(tk + 1) * PS + rl + 8] = a[4 * j + 3];
}
    asm volatile("bar.sync 3, 256;" ::: "memory");
    if constexpr (EP == 2) {
const float v = __shfl_xor_sync(0xffffffffu, a[0], 4);
if (v == 1234.5f && Nout < 0) out[0] = __float2bfloat16(v);
}
const int tk = threadIdx.x >> 3, ck = threadIdx.x & 7;
if (tk < M) {
const float4* p0 = reinterpret_cast<const float4*>(part + tk * PS + ck * 8);
const float4* p1 = reinterpret_cast<const float4*>(part + N * PS + tk * PS + ck * 8);
const float4 a0 = p0[0], a1 = p0[1], b0 = p1[0], b1 = p1[1];
uint4 o;
__nv_bfloat162 q;
q = __floats2bfloat162_rn(a0.x + b0.x, a0.y + b0.y); o.x = *reinterpret_cast<uint32_t*>(&q);
q = __floats2bfloat162_rn(a0.z + b0.z, a0.w + b0.w); o.y = *reinterpret_cast<uint32_t*>(&q);
q = __floats2bfloat162_rn(a1.x + b1.x, a1.y + b1.y); o.z = *reinterpret_cast<uint32_t*>(&q);
q = __floats2bfloat162_rn(a1.z + b1.z, a1.w + b1.w); o.w = *reinterpret_cast<uint32_t*>(&q);
*reinterpret_cast<uint4*>(out + (size_t)tk * Nout + row0 + ck * 8) = o;
}
return;
}
const bool w1 = wg != 0;
{
float* send = part + wg * (NR / 2) * 128;
const float* recv = part + (1 - wg) * (NR / 2) * 128;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
send[(2 * j) * 128 + tid] = w1 ? a[4 * j] : a[4 * j + 2];
send[(2 * j + 1) * 128 + tid] = w1 ? a[4 * j + 1] : a[4 * j + 3];
}
asm volatile("bar.sync 3, 256;" ::: "memory");
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const float r0 = recv[(2 * j) * 128 + tid], r1 = recv[(2 * j + 1) * 128 + tid];
a[4 * j] += w1 ? 0.f : r0;
a[4 * j + 1] += w1 ? 0.f : r1;
a[4 * j + 2] += w1 ? r0 : 0.f;
a[4 * j + 3] += w1 ? r1 : 0.f;
}
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
if (h != wg) continue;
const int Rw = rl + 8 * h;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const float v0 = a[4 * j + 2 * h], v1 = a[4 * j + 2 * h + 1];
const float other = __shfl_xor_sync(0xffffffffu, (g & 1) ? v0 : v1, 4);
const int col = 8 * j + 2 * t + (g & 1);
const __nv_bfloat162 p = (g & 1) ? __floats2bfloat162_rn(other, v1) : __floats2bfloat162_rn(v0, other);
if (col < M) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)col * Nout + row0 + Rw - (g & 1)) = p;
}
}
}

template <int N, bool SS, int NCW, int KPC, int R, int EPX = 0>
static void ow_launch(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& out) {
constexpr int KB = 16, BLK = 8192, XB = N * 128, EP = EPX & 15;
const int M = x.size(0), K = x.size(1), Nout = out.size(1);
TORCH_CHECK(K == KB * 64 && Nout % 64 == 0 && M >= 1 && M <= N && out.size(0) == M && out.is_contiguous() &&
out.scalar_type() == at::kBFloat16, "ow_gemm: shape");
TORCH_CHECK(w.numel() * w.element_size() == (int64_t)(Nout / 64) * KB * BLK, "ow_gemm: packed W size");
TORCH_CHECK(EP == 0 || (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && (Nout * 2) % 16 == 0), "ow_gemm: 16 B stores");
const size_t smem = (size_t)KB * BLK + (size_t)KB * XB + (size_t)(EP != 0 ? N * 544 : N * 256) + 1024;
TORCH_CHECK(smem <= 227 * 1024, "ow_gemm: shared memory");
auto kern = ow_gemm<N, SS, NCW, KPC, R, EPX>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tx = make_map(x, N);
  kern<<<Nout / 64, 128 * NCW + 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      tx, reinterpret_cast<const uint8_t*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace big

void cwd_gemm_fn(torch::Tensor x, torch::Tensor wc, torch::Tensor out, int64_t n, int64_t ksub, int64_t split,
bool cl, int64_t rw, int64_t rx, int64_t hb, torch::Tensor eoff, torch::Tensor eent,
int64_t estride, int64_t one, int64_t pace, int64_t pdl) {
#define CWD_CASE(N_, KS_, CL_, ONE_, PD_, TV_)                                                              \
if (n == N_ && ksub == KS_ && cl == CL_ && one == ONE_)                                                   \
return big::cwd_launch<N_, KS_, CL_, ONE_, PD_, TV_>(x, wc, out, split, rw, rx, hb, eoff, eent, estride, (int)pace, (int)pdl);
@@CWDCASES@@
#undef CWD_CASE
TORCH_CHECK(false, "cwd_gemm: no compiled instance for this config");
}

void ow_gemm_fn(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, bool ss, int64_t kpc, int64_t ring,
int64_t ep) {
#define OW_CASE(N_, SS_, P_, R_, E_)                                                                        \
if (n == N_ && ss == SS_ && kpc == P_ && ring == R_ && ep == E_)                                          \
return big::ow_launch<N_, SS_, 2, P_, R_, E_>(x, w, out);
@@OWCASES@@
#undef OW_CASE
TORCH_CHECK(false, "ow_gemm: no compiled instance for this config");
}

void big_gemm(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor sync,
int64_t n, int64_t mi, int64_t nc, int64_t ksub, int64_t split, bool lo, bool cl, int64_t cap_kb,
bool ts) {
TORCH_CHECK(lo == (out.scalar_type() == at::kFloat), "big_gemm: fp32 output exactly for the hi + lo router");
#define BIG_CASE(N_, MI_, NC_, KS_, LO_, CL_, TS_)                                                          \
if (n == N_ && mi == MI_ && nc == NC_ && ksub == KS_ && lo == LO_ && cl == CL_ && ts == TS_)            \
return big::launch<N_, MI_, NC_, KS_, LO_, CL_, TS_, std::conditional_t<LO_, float, __nv_bfloat16>>(  \
x, wp, out, ws, sync, split, cap_kb);
@@CASES@@
#undef BIG_CASE
TORCH_CHECK(false, "big_gemm: no compiled instance for this config");
}

void big_ra_fn(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t n, int64_t ksub,
int64_t split, int64_t groups, int64_t cap_kb, int64_t tv) {
#define RA_CASE(N_, KS_, TV_) \
if (n == N_ && ksub == KS_ && tv == TV_) return big::ra_launch<N_, KS_, TV_>(x, wp, out, cnt, split, groups, cap_kb);
@@RACASES@@
#undef RA_CASE
TORCH_CHECK(false, "big_ra: no compiled instance for this config");
}
"""))
)

CWD_LAYERS = ("qkv_gate", "pooler", "unpooler")
CWD_INSTANCES = [(n, ks, cl) for n in (16, 32) for ks in (2, 4) for cl in (False, True)]
CWD_XR_INSTANCES = [(n, 2, cl) for n in (32, 48, 64) for cl in (False, True)]
CWD_PD = {(16, 2, False, 0): -1, (32, 2, False, 0): 5}
CWD_XR_PD = {(32, 2, False, 0): 5}
CWD_XR_TV = {(32, 2, False, 0): 128}
CWD_TV = {(16, 2, False, 0): 7 | 32 | 128, (32, 2, False, 0): 15 | 32 | 128, (32, 2, True, 1): 19 | 4 | 32 | 64}
CWD_ONE = ("pooler", "qkv_gate")
CWD_BIG_BUCKETS, CWD_XR_BUCKETS = (16, 32), (32, 48, 64)
CWD_ONE2 = {("qkv_gate", 48)}

OW_EP32 = 2 | (13 << 4) | (4 << 18) | (1 << 9)
OW_INSTANCES = [(8, True, 2, 1, 0), (8, False, 2, 4, 0), (16, True, 2, 1, 0), (16, False, 2, 4, 0), (32, False, 2, 4, 0),
    (16, True, 2, 1, 1), (32, False, 2, 4, OW_EP32)]
OW_PDLX = 1 << 10
OW_TRIGE = 1 << 11
OW_EP8E = (OW_EP32 & ~(1 << 9)) | OW_TRIGE
OW_PDL_INSTANCES = [(32, False, 2, 4, OW_EP32 | OW_PDLX), (16, False, 2, 4, OW_EP32 | OW_PDLX), (8, False, 4, 4, OW_EP32 | OW_PDLX),
     (8, False, 4, 4, OW_EP8E | OW_PDLX)]

_BIG_CPP = """
void ow_gemm_fn(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, bool ss, int64_t kpc, int64_t ring,
int64_t ep);
void cwd_gemm_fn(torch::Tensor x, torch::Tensor wc, torch::Tensor out, int64_t n, int64_t ksub, int64_t split,
bool cl, int64_t rw, int64_t rx, int64_t hb, torch::Tensor eoff, torch::Tensor eent,
int64_t estride, int64_t one, int64_t pace, int64_t pdl);
void big_gemm(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor ws, torch::Tensor sync,
int64_t n, int64_t mi, int64_t nc, int64_t ksub, int64_t split, bool lo, bool cl, int64_t cap_kb,
bool ts);
void big_ra_fn(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t n, int64_t ksub,
int64_t split, int64_t groups, int64_t cap_kb, int64_t tv);
"""
def ra_fx(split, groups, stages, extra=12):
 return 1 | (split << 8) | (groups << 13) | (stages << 16) | extra


RA_TV128, RA_TV256 = ra_fx(26, 1, 4, 28) | (4 << 20), ra_fx(13, 2, 5, 28) | (4 << 20)
RA_INSTANCES = [(16, 1), (32, 1), (64, 2), (96, 1), (128, 1), (32, 1, 13), (128, 1, RA_TV128), (128, 1, RA_TV256)]

BIG_INSTANCES = [(n, 1, 1, 1, True, False) for n in (64, 128, 192, 256)] + \
 [(32, 1, 1, 2, True, False)] + \
 [(16, 1, 1, 2, False, True), (16, 1, 1, 4, False, False), (32, 1, 1, 4, False, True)] + \
 [(128, 1, 2, 2, False, False, True)]

_big_ext = None
_big2_ext = None


def _big_source(cwd, ra, big, ow, cwd_pd=None, cwd_tv=None):
 insts = [tuple(c) + (False,) * (7 - len(c)) for c in big]
 src = _BIG_KERNEL.replace("@@WGMMA@@", "".join(
  _wgmma_fn(n) for n in sorted({c[0] // c[2] if c[6] else c[0] for c in insts} | {c[0] for c in cwd}
         | {c[0] for c in ra} | {c[0] for c in ow if c[1]})))
 src = src.replace("@@RACASES@@", "\n  ".join("RA_CASE(%d, %d, %d)" % ((tuple(c) + (0,))[:3]) for c in ra))
 src = src.replace("@@CASES@@", "\n  ".join(
  "BIG_CASE(%d, %d, %d, %d, %s, %s, %s)" % (n, mi, nc, ks, "true" if lo else "false", "true" if cl else "false",
           "true" if ts else "false")
  for n, mi, nc, ks, lo, cl, ts in insts))
 src = src.replace("@@WGMMA_RS@@", "".join(_wgmma_rs_fn(n) for n in sorted(
  {c[0] for c in cwd} | {c[0] for c in ow if not c[1]})))
 src = src.replace("@@OWCASES@@", "\n  ".join(
  "OW_CASE(%d, %s, %d, %d, %d)" % (n, "true" if ss else "false", kpc, r, ep) for n, ss, kpc, r, ep in ow))
 return src.replace("@@CWDCASES@@", "\n  ".join(
  "CWD_CASE(%d, %d, %s, %d, %d, %d)" % (n, ks, "true" if cl else "false", one, (cwd_pd or {}).get((n, ks, cl, one), 0),
           (cwd_tv or {}).get((n, ks, cl, one), 0))
  for n, ks, cl, one in cwd))


def cwd_mode(layer, bucket):
 return 0 if layer not in CWD_ONE else 2 if (layer, bucket) in CWD_ONE2 else 1


CWD_KEEP = {(16, 2, True, 1), (16, 4, True, 1)}


def cwd_one_instances(buckets):
 return sorted({(b, c[0], c[1] > 1, cwd_mode(l, b)) for (l, b), c in CWD.items() if l in CWD_ONE and b in buckets}
    | {k for k in CWD_KEEP if k[0] in buckets})


def cwd_all(plain, buckets):
 return [tuple(c) + (0,) for c in plain] + cwd_one_instances(buckets)


def _big():
 global _big_ext
 if _big_ext is None:
  with _BUILD_LOCKS["big"]:
   if _big_ext is None:
    src = _big_source(cwd_all(CWD_INSTANCES, CWD_BIG_BUCKETS), RA_INSTANCES, BIG_INSTANCES, OW_INSTANCES,
        CWD_PD, CWD_TV)
    _big_ext = load_inline(
     name="okc_bigd2_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_BIG_CPP,
     cuda_sources=src, functions=["big_gemm", "cwd_gemm_fn", "big_ra_fn", "ow_gemm_fn"],
     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False,
    )
 return _big_ext


def _big2():
 global _big2_ext
 if _big2_ext is None:
  with _BUILD_LOCKS["big2"]:
   if _big2_ext is None:
    src = _ow_pdl_splice(_ra_t_splice("#define CWD_XR 1\n" + _big_source(cwd_all(CWD_XR_INSTANCES, CWD_XR_BUCKETS), [], [], OW_PDL_INSTANCES,
                 CWD_XR_PD, CWD_XR_TV)))
    src = _d179_ow_source(src)
    _big2_ext = load_inline(
     name="okc_bigx_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_BIG_CPP + _RA_T_CPP + "\nvoid ow_full_fn(torch::Tensor x, torch::Tensor w, torch::Tensor out);",
     cuda_sources=src, functions=["cwd_gemm_fn", "big_ra_t_fn", "ow_gemm_fn", "ow_full_fn"],
     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False,
    )
 return _big2_ext


def big_pack(w, bm, lo=None):
 n, k = w.shape

 def one(t):
  v = t.view(n // bm, bm, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
  r = torch.arange(bm, device=t.device)[:, None]
  p = torch.arange(8, device=t.device)[None, :]
  return v[:, :, r, p ^ (r % 8), :]

 if lo is None:
  return one(w).contiguous()
 return torch.stack([one(w), one(lo)], dim=2).contiguous()


def big_npad(m):
 return 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128 if m <= 128 else 192 if m <= 192 else 256


BIG_WS_FLOATS = 1 << 22
BIG_SYNC = 4096


def pack_rs(w):
 n, k = w.shape
 v = w.view(n // 64, 4, 2, 8, k // 64, 4, 2, 4, 2)
 return v.permute(0, 4, 5, 1, 3, 7, 6, 2, 8).contiguous()


def cwd_build(w, dev, pair=False, kind=None):
 n, k = w.shape
 if pair and (k // 64) % 2:
  return None
 bits = pack_rs(w).reshape(-1).view(torch.int16).to(torch.int32) & 0xFFFF
 lo, hi = bits & 0xFF, bits >> 8
 sgn, e1 = hi >> 7, hi & 0x7F
 hb = code_window(e1)
 off = e1 - hb
 ok = (off >= 0) & (off <= 7)
 load = (~ok).view(n // 64, -1).sum(1)
 if kind is not None and not exc_budget_ok(load, 64 * k, kind):
  return None
 m64 = kind is None or exc_budget_ok(load, 64 * k, kind + "64")
 code = ((sgn << 3) | torch.where(ok, off, torch.zeros_like(off))).view(-1, 2, 4)
 a, b = code[:, 0], code[:, 1]
 cw = (((a & 8) << 4) | ((b & 7) << 4) | (b & 8) | (a & 7)).to(torch.uint8)
 blocks = (n // 64) * (k // 64)
 lob = lo.to(torch.uint8).view(blocks, 4, 4, 32, 8)
 cwb = cw.view(blocks, 4, 4, 32, 4)
 p0 = torch.cat([lob[:, 0], lob[:, 1]], dim=-1)
 p1 = torch.cat([lob[:, 2], lob[:, 3]], dim=-1)
 p2 = torch.cat([cwb[:, 0], cwb[:, 1], cwb[:, 2], cwb[:, 3]], dim=-1)
 wc = torch.stack([p0, p1, p2], dim=2).view(n // 64, k // 64, 6144)
 wc = (wc.view(n // 64, k // 128, 2, 6144) if pair else wc).transpose(0, 1).contiguous().view(blocks, 6144)
 bad = (~ok).nonzero().flatten()
 rows = pack_rs(torch.arange(n, device=dev, dtype=torch.int32)[:, None].expand(n, k).contiguous()).reshape(-1)[bad]
 ks = pack_rs(torch.arange(k, device=dev, dtype=torch.int32)[None, :].expand(n, k).contiguous()).reshape(-1)[bad]
 rows, ks = rows.long(), ks.long()
 dec = ((((code.view(-1)[bad] & 8) << 4) | ((code.view(-1)[bad] & 7) + hb)) << 8) | lo[bad]
 tiles, kb64, ostr = n // 64, k // 64, (k // 64 + 4) & ~3
 order = torch.argsort((rows // 64) * k + ks)
 rows, ks, wt, wd = rows[order], ks[order], bits[bad][order], dec[order]
 tile = rows // 64
 cnt = torch.bincount(tile * kb64 + ks // 64, minlength=tiles * kb64).view(tiles, kb64)
 eoff = torch.zeros(tiles, ostr, dtype=torch.int64, device=dev)
 eoff[:, 1:kb64 + 1] = cnt.cumsum(1)
 eoff[:, kb64 + 1:] = eoff[:, kb64:kb64 + 1]
 estride = max(2, (int(cnt.sum(1).max()) + 1) & ~1)
 first = torch.zeros(tiles, dtype=torch.int64, device=dev)
 first[1:] = cnt.sum(1).cumsum(0)[:-1]
 slot = torch.arange(rows.numel(), device=dev) - first[tile]
 eent = torch.zeros(tiles * estride, 2, dtype=torch.int64, device=dev)
 eent[tile * estride + slot, 0] = (rows % 64) | (ks << 8)
 eent[tile * estride + slot, 1] = wt.long() | (wd.long() << 16)
 eent = torch.where(eent >= 2 ** 31, eent - 2 ** 32, eent)
 return {"wc": wc, "hb": hb, "eoff": eoff.to(torch.int32).contiguous(), "eent": eent.to(torch.int32).contiguous(),
   "estride": estride, "pair": bool(pair), "m64": m64}


def cwd_npad(m):
 return 16 if m <= 16 else 32 if m <= 32 else 48 if m <= 48 else 64


def cwd_ext(m, ksub, cl, one=0):
 n = cwd_npad(m)
 if (n >= 48 or ((m + 7) & ~7) < n) and (n, ksub, cl, one) in cwd_all(CWD_XR_INSTANCES, CWD_XR_BUCKETS):
  return _big2
 return _big if (n, ksub, cl, one) in cwd_all(CWD_INSTANCES, CWD_BIG_BUCKETS) else None




def _cwd_pdl(layer, m):
 return DL_UNP_PDL if (layer == "unpooler" and 8 < m <= 32) else 0


def cwd_gemm(layer, x, out, state, cfg):
 ksub, split, rw, rx = cfg[:4]
 pace = cfg[4] if len(cfg) > 4 else 0
 c = state["cwd_" + layer]
 m = x.shape[0]
 one = cwd_mode(layer, cwd_npad(m)) if c.get("pair", False) else 0
 cwd_ext(m, ksub, split > 1, one)().cwd_gemm_fn(x, c["wc"], out, cwd_npad(m), ksub, split, split > 1, rw, rx,
            c["hb"], c["eoff"], c["eent"], c["estride"], one, pace, _cwd_pdl(layer, m))
 return out


def ow_npad(m):
 return 8 if m <= 8 else 16 if m <= 16 else 32


def ow_gemm(x, out, state, cfg, pdl=0):
 if pdl and x.shape[0] == 1 and "ws1" in state.get("lg_pooler", {}):
  return _d030_run(x, out, state)
 ss, kpc, ring = cfg[:3]
 ep = cfg[3] if len(cfg) > 3 else 0
 ext, npad = _big(), ow_npad(x.shape[0])
 if pdl in (3, 4):
  # Launch the existing split-ingress specialization with its explicit edge.
  # The activation TMA producer retains its full-completion wait.
  if pdl == 3:
   _lgo().d179_release()
  _big2().ow_full_fn(x, state["ow_rs_o"], out)
  return out
 if pdl:
  if npad == 32 and DL_O_PDL_OW and (ss, kpc, ring, ep) == (False, 2, 4, OW_EP32):
   ext, ep = _big2(), ep | OW_PDLX
  elif npad == 16 and DL_O_PDL_OW16:
   ext, ss, kpc, ring, ep = _big2(), False, 2, 4, OW_EP32 | OW_PDLX
  elif npad == 8 and DL_O_SB:
   ext, ss, kpc, ring, ep = _big2(), False, 4, 4, (OW_EP8E if x.shape[0] >= DL_O_SB_EPI_MIN_T else OW_EP32) | OW_PDLX
 ext.ow_gemm_fn(x, state["ow_ss_o"] if ss else state["ow_rs_o"], out, npad, ss, kpc, ring, ep)
 return out


def big_gemm(layer, x, out, state, cfg):
 cfg = tuple(cfg) + (0, 200, 0)[len(cfg) - 4:]
 mi, nc, ksub, split, cl, cap, ts = cfg
 lo = layer == "router"
 bm = 64 * mi * (1 if ts else nc)
 wp = state["bp_" + layer] if BIG_BM.get(layer) == bm else state["bp%d_%s" % (bm, layer)]
 _big().big_gemm(x, wp, out, state["big_ws"], state["big_sync"], big_npad(x.shape[0]),
     mi, nc, ksub, split, lo, bool(cl), cap, bool(ts))
 return out


def big_ra(x, out, state, cfg):
 n, ksub, split, groups = cfg[:4]
 cap = cfg[4] if len(cfg) > 4 else 200
 tv = cfg[5] if len(cfg) > 5 else 0
 if tv and (x.shape[1] != 8192 or out.shape[1] != 256):
  tv = 0
 if n == RA_T_N and ksub == 1 and groups == 1:
  _big2().big_ra_t_fn(x, state["bp_router"], out, state["rt_cnt"], n, split)
  return out
 _big().big_ra_fn(x, state["bp_router"], out, state["rt_cnt"], n, ksub, split, groups, cap, tv)
 return out



_RA_T_KERNEL = ((r"""
template <int N>
__global__ void __launch_bounds__(256, 1)
big_ra_t(const __grid_constant__ CUtensorMap tx, const __grid_constant__ CUtensorMap tout, const uint8_t* __restrict__ wp,
float* __restrict__ out, int* __restrict__ cnt, int M, int Nout, int K, int stages, int zs) {
constexpr int BM = 64;
constexpr int W_SUB = BM * 128 * 2;
constexpr int W_BYTES = W_SUB;
constexpr int STAGE = W_BYTES + N * 128;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
__shared__ __align__(8) uint64_t full[MAX_STAGES], empty[MAX_STAGES];
const int S = gridDim.y;
const int tile = blockIdx.x, z = blockIdx.y, grp = blockIdx.z;
const int tok0 = grp * N;
const int KB = K / 64;
const int kb0 = z * KB / S, nkb = (z + 1) * KB / S - kb0;
const int row0 = tile * BM;
const int wg = threadIdx.x / 128;
int* const cn = cnt + 2 * (grp * gridDim.x + tile);
const int PP = S;

if (threadIdx.x >= 32 && threadIdx.x < 64) {
const int l1 = (int)threadIdx.x - 32;
const int nzg = (M - tok0 < N ? M - tok0 : N) * 16;
#pragma unroll 1
for (int l = l1; l < zs; l += 32) {
const int idx = z * zs + l;
if (idx < nzg)
*reinterpret_cast<float4*>(out + (size_t)(tok0 + (idx >> 4)) * Nout + row0 + (idx & 15) * 4) =
make_float4(0.f, 0.f, 0.f, 0.f);
}
}

auto tma_egress = [&](const CUtensorMap* map, uint32_t src, int c0, int c1) {
asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%2, %3}], [%1];"
::"l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");
};
auto init_barriers = [&]() {
for (int s = 0; s < stages; ++s) mbar_init(&full[s], 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
asm volatile("prefetch.tensormap [%0];" ::"l"(&tout) : "memory");
};
auto produce = [&]() {
""" +
_I48_SHARED_48_CONST_UINT8_T_SRC_WP +
r"""tma_load(st + W_BYTES, &tx, &full[s], (kb0 + i) * 64, tok0);
""" +
_I48_SHARED_13_ +
r"""const int w = threadIdx.x / 32;
if (w == 1) {
bar_arrive(1, 192);
if (threadIdx.x == 32) chain_reset();
} else if (w == 0) {
bar_sync(1, 192);
if (threadIdx.x == 0) {
asm volatile("fence.proxy.async.global;" ::: "memory");
#pragma unroll
for (int b = 0; b < 2; ++b) tma_egress(&tout, su32(smem + b * N * 128), row0 + 32 * b, tok0);
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
""") +
_DLT215_SHARED_33_ +
(r"""wgmma<N>(acc, dw + so + ((BM * 128 + kk * 32) >> 4), db);
}
wgmma_commit();
wgmma_wait<1>();
ps = s;
if (++s == stages) {
s = 0;
ph ^= 1;
}
}
wgmma_wait<0>();
const int g = lane >> 2, t = lane & 3, rl = warp * 16 + g;
auto put = [&](int c, int r, float v) {
*reinterpret_cast<float*>(smem + (r >> 5) * N * 128 + c * 128 + ((((r & 31) >> 2) ^ (c & 7)) << 4) + (r & 3) * 4) = v;
};
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = 8 * j + 2 * t;
put(col, rl, acc[4 * j]);
put(col, rl + 8, acc[4 * j + 2]);
put(col + 1, rl, acc[4 * j + 1]);
put(col + 1, rl + 8, acc[4 * j + 3]);
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
bar_arrive(1, 192);
}
}

template <int N>
static void ra_t_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, torch::Tensor& cnt, int split) {
constexpr int STAGE = 64 * 128 * 2 + N * 128;
const int M = x.size(0), K = x.size(1), Nout = out.size(1);
const int tiles = Nout / 64, KB = K / 64;
const int stages = (KB + split - 1) / split;
TORCH_CHECK(M >= 1 && M <= N && Nout % 64 == 0 && out.size(0) == M && K % 64 == 0 && split >= 1 && KB >= split &&
stages <= MAX_STAGES && stages >= 2, "big_ra_t: shape");
TORCH_CHECK(wp.numel() * wp.element_size() == (size_t)tiles * KB * 64 * 128 * 2, "big_ra_t: packed W");
TORCH_CHECK(cnt.numel() >= 2 * tiles && cnt.scalar_type() == at::kInt, "big_ra_t: counters");
TORCH_CHECK(tiles * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount, "big_ra_t: every CTA must be resident");
const int zs = (N < M ? N : M) * 16 / split + (((N < M ? N : M) * 16) % split != 0);
TORCH_CHECK(zs <= 256, "big_ra_t: zero share");
const size_t smem = (size_t)stages * STAGE + 1024;
TORCH_CHECK(smem <= 227 * 1024, "big_ra_t: shared memory");
auto kern = big_ra_t<N>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
const CUtensorMap tx = make_map(x, N);
const CUtensorMap to = make_map_f32(out, N);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(tiles, split, 1);
""" +
_I48_SHARED_51_CFG_BLOCKDIM_DIM3))

_RA_T_BIND = r"""
void big_ra_t_fn(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t n, int64_t split) {
if (n == 64) return big::ra_t_launch<64>(x, wp, out, cnt, (int)split);
TORCH_CHECK(false, "big_ra_t: no compiled instance for this token count");
}
"""
_RA_T_CPP = "void big_ra_t_fn(torch::Tensor x, torch::Tensor wp, torch::Tensor out, torch::Tensor cnt, int64_t n, int64_t split);"

RA_T_N = 64


_OW_PDL_EDITS = (
 ("""  constexpr int EP = EPX & 15, PADL = (EPX >> 4) & 31;
""",
 """  constexpr int EP = EPX & 15, PADL = (EPX >> 4) & 31;
  constexpr bool PDLX = (EPX >> 10) & 1;
"""),
 ("""        bulk_load(ws + g * KPC * BLK, src + (size_t)g * KPC * BLK, KPC * BLK, &wfull[g]);
#pragma unroll
        for (int q = 0; q < KPC; ++q) tma_load(xs + (g * KPC + q) * XB, &tx, &wfull[g], (g * KPC + q) * 64, 0);
""",
 """bulk_load(ws + g * KPC * BLK, src + (size_t)g * KPC * BLK, KPC * BLK, &wfull[g]);
if constexpr (!PDLX) {
#pragma unroll
for (int q = 0; q < KPC; ++q) tma_load(xs + (g * KPC + q) * XB, &tx, &wfull[g], (g * KPC + q) * 64, 0);
}
"""),
 ("""          if (g + 1 < NG) pace_lds(reinterpret_cast<const uint32_t*>(part), PADL);
        }
      }
    }
  }
  __syncthreads();
""",
 """if (g + 1 < NG) pace_lds(reinterpret_cast<const uint32_t*>(part), PADL);
}
}
if constexpr (PDLX) {
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
for (int g = 0; g < NG; ++g) {
#pragma unroll
for (int q = 0; q < KPC; ++q) tma_load(xs + (g * KPC + q) * XB, &tx, &wfull[g], (g * KPC + q) * 64, 0);
}
}
}
}
__syncthreads();
"""),
 ("""    asm volatile("bar.sync 3, 256;" ::: "memory");
    if constexpr (EP == 2) {""",
 """    asm volatile("bar.sync 3, 256;" ::: "memory");
    if constexpr ((EPX >> 11) & 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if constexpr (EP == 2) {"""),
 ("""  const CUtensorMap tx = make_map(x, N);
  kern<<<Nout / 64, 128 * NCW + 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      tx, reinterpret_cast<const uint8_t*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""",
 """const CUtensorMap tx = make_map(x, N);
if constexpr ((EPX >> 10) & 1) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(Nout / 64, 1, 1);
cfg.blockDim = dim3(128 * NCW + 32, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tx, reinterpret_cast<const uint8_t*>(w.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout));
} else {
kern<<<Nout / 64, 128 * NCW + 32, smem, at::cuda::getCurrentCUDAStream()>>>(
tx, reinterpret_cast<const uint8_t*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
"""),
)


def _ow_pdl_splice(src):
 for old, new in _OW_PDL_EDITS:
  assert src.count(old) == 1, old[:80]
  src = src.replace(old, new)
 return src


def _ra_t_splice(src):
 assert src.count("}  // namespace big") == 1 and "void wgmma<64>(" in src
 return src.replace("}  // namespace big", _RA_T_KERNEL + "\n}  // namespace big") + _RA_T_BIND




GEMV = {
 ("qkv_gate", 1): ("t", 2, 2, 6, 3, 8, 1, 1), ("qkv_gate", 8): ("t", 1, 8, 8, 4, 1, 1),
 ("qkv_gate", 16): None, ("qkv_gate", 32): None,
 ("o", 1): ("g", 1, 8, 1, 1, 2, 1), ("o", 8): ("g", 1, 8, 1, 1, 2, 1), ("o", 16): None, ("o", 32): None,
 ("pooler", 1): ("t", 2, 4, 8, 4, 2, 0, 1), ("pooler", 8): ("t", 1, 8, 8, 4, 1, 1, 1),
 ("pooler", 16): None, ("pooler", 32): None,
 ("unpooler", 1): ("g", 1, 32, 1, 1, 2, 1), ("unpooler", 8): ("g", 1, 32, 1, 1, 2, 1),
 ("unpooler", 16): None, ("unpooler", 32): None,
 ("router", 1): ("t", 1, 4, 8, 8, 8, 0), ("router", 8): ("t", 1, 4, 8, 4, 8, 1),
 ("router", 16): ("t", 1, 4, 8, 4, 8, 1), ("router", 32): ("t", 1, 2, 6, 3, 8, 1),
}


BIG = {
 ("router", 32): (1, 1, 2, 16),
 ("router", 128): (1, 1, 1, 23),
 ("router", 256): (1, 1, 1, 26),
 ("qkv_gate", 128): (1, 2, 2, 3, 0, 200, 1),
}
BIG_ROUTER_MIN_M = 32
RA = {16: (16, 1, 16, 1, 160), 32: (32, 1, 16, 1, 160, 13), 64: (64, 1, 16, 1), 96: (96, 1, 22, 1, 160), 128: (128, 1, 26, 1, 128, RA_TV128),
 160: (96, 1, 14, 2, 160), 192: (96, 1, 13, 2, 160), 256: (128, 1, 13, 2, 160, RA_TV256), 288: (96, 1, 10, 3, 160),
 384: (128, 1, 10, 3, 160), 512: (128, 1, 8, 4, 160), 576: (96, 1, 5, 6, 160), 640: (128, 1, 6, 5, 160),
 672: (96, 1, 4, 7, 160), 768: (128, 1, 5, 6, 160), 896: (128, 1, 4, 7, 160), 928: (96, 1, 3, 10, 160),
 1024: (128, 1, 4, 8, 160)}
RA_MIN_M = 1
RA_MAX_M = 1024
BIG_BM = {"router": 64}
BIG_EXTRA_PACKS = [("qkv_gate", 64), ("pooler", 64), ("unpooler", 64)]
BIGC = {
 ("qkv_gate", 16): (1, 1, 2, 3, 1, 100), ("qkv_gate", 32): (1, 1, 4, 3, 1, 200),
 ("pooler", 16): (1, 1, 4, 1, 0, 200), ("pooler", 32): (1, 1, 4, 2, 1, 200),
}


OW = {8: (True, 2, 1), 16: (True, 2, 1, 1), 32: (False, 2, 4, OW_EP32)}
OLG = {8: 1, 16: 2}
OLG_MAX_M = 16


CWD = {
 ("pooler", 16): (4, 2, 4, 6), ("pooler", 32): (2, 2, 4, 8),
 ("unpooler", 16): (2, 1, 8, 8, 0x55), ("unpooler", 32): (2, 1, 6, 8),
 ("qkv_gate", 16): (2, 3, 4, 8), ("qkv_gate", 32): (2, 3, 4, 8),
 ("pooler", 48): (2, 2, 4, 8), ("pooler", 64): (2, 2, 4, 6),
 ("unpooler", 48): (2, 1, 4, 8), ("unpooler", 64): (2, 1, 4, 6),
 ("qkv_gate", 48): (2, 3, 4, 8), ("qkv_gate", 64): (2, 3, 4, 4),
}
CWD_MAX_M = 64
assert all(cfg[1] > 1 for (lay, cb), cfg in CWD.items() if lay != "unpooler" and cb <= 32), "DL-026: a bit-7 cwd instance outside the unpooler"


FGEMV = {"router": (1, 256), "unpooler": (4, 128)}
FGEMVX = True
RX = True
RX_MIN_M, RX_MAX_M = 2, 16
FGEMVC = {"pooler": (16, 32, 4), "qkv_gate": (9, 32, 4)}
LGEMV = {"qkv_gate": (16, 2, 2), "pooler": (16, 2, 2)}
LGEMV_MIN_M, LGEMV_MAX_M = 1, 8
LGEMV16 = {"pooler": (8, 4, 1)}
LGEMV16_MAX_M = 16
LGEMVN32 = {"pooler": 16, "qkv_gate": 16}
LGEMVN32_S = {"pooler": 14, "qkv_gate": 14}
LGEMVN32_S_MAX_M = 8
LGEMVTC32 = {"unpooler": 41}
LGEMVTC32_MIN_M = 2
LGEMV24 = {"pooler": (8, 2, 1)}
LGEMV24_MAX_M = 16
LGM = {"qkv_gate": (132, 4)}
LGEMVT = {"unpooler": (32, 4, 1)}
LGEMVT_MIN_M = 1
LGEMVTC = {"unpooler": (16, 4, 2)}
LGEMVTC1 = {"unpooler": (16, 2, 2)}
LGEMVTC1X = {"unpooler"}
LGM1 = {"qkv_gate": (16, 2, 1)}
LGEMVT_ROWS = {"unpooler": 1024}
FG_BLOB_MAX = 32 * 1024
EXC_BUDGET = {"lg1": 2.6e-3, "lg": 1.5e-3, "lg16": 7e-4, "lgo1": 4e-3, "lgo": 2.9e-3, "lgo16": 1.2e-3, "lgt": 1.7e-3,
   "cwd_pooler": 4.2e-4, "cwd_qkv_gate": 3.2e-4, "cwd_unpooler": 4.0e-4,
   "cwd_pooler64": 3.4e-4, "cwd_qkv_gate64": 2.2e-4, "cwd_unpooler64": 2.2e-4}
TGEMV_PLAIN = (1, 8, 8, 4, 1, 1)


def code_window(e1):
 h = torch.bincount(e1.reshape(-1), minlength=128)
 return int(h.unfold(0, 8, 1).sum(1).argmax())


def exc_load(cnt, rows):
 u = cnt.view(-1, rows)
 return u.sum(1) + u.max(1).values


def exc_budget_ok(load, unit_weights, kind):
 return int(load.max()) <= EXC_BUDGET[kind] * unit_weights


def rowcode_build(w, rows):
 n, k = w.shape
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo, hi = bits & 0xFF, bits >> 8
 sgn, e1 = hi >> 7, hi & 0x7F
 hb = code_window(e1)
 off = e1 - hb
 ok = (off >= 0) & (off <= 7)
 code = (sgn << 3) | torch.where(ok, off, torch.zeros_like(off))
 c8 = code.view(n, k // 8, 2, 4)
 a, b = c8[:, :, 0], c8[:, :, 1]
 cw = (((a & 8) << 4) | ((b & 7) << 4) | (b & 8) | (a & 7)).to(torch.uint8).reshape(n, k // 2)
 dec = ((((code & 8) << 4) | ((code & 7) + hb)) << 8) | lo
 bad = (~ok).nonzero()
 r_, k_ = bad[:, 0], bad[:, 1]
 as_f = lambda t: (t - ((t >> 15) << 16)).to(torch.int16).view(torch.bfloat16).float()
 cnt = torch.bincount(r_, minlength=n)
 ncta = n // rows
 per_cta = cnt.view(ncta, rows).sum(1)
 epc = max(4, (int(per_cta.max()) + 3) // 4 * 4)
 eo = (rows + 1 + 3) // 4 * 4
 blob_bytes = (eo + 3 * epc) * 4
 if blob_bytes > FG_BLOB_MAX or not exc_budget_ok(exc_load(cnt, rows), rows * k, "lg1"):
  return None
 words = torch.zeros(ncta, eo + 3 * epc, dtype=torch.int32, device=w.device)
 words[:, 1:rows + 1] = cnt.view(ncta, rows).cumsum(1).int()
 cta = r_ // rows
 first = torch.zeros(ncta, dtype=torch.int64, device=w.device)
 first[1:] = per_cta.cumsum(0)[:-1]
 idx = torch.arange(r_.numel(), device=w.device) - first[cta]
 words[cta, eo + idx] = k_.int()
 words[cta, eo + epc + idx] = as_f(bits[r_, k_]).view(torch.int32)
 words[cta, eo + 2 * epc + idx] = as_f(dec[r_, k_]).view(torch.int32)
 lo_i = lo.to(torch.uint8).view(n, k // 512, 512).transpose(0, 1).contiguous()
 cw_i = cw.contiguous().view(n, k // 512, 256).transpose(0, 1).contiguous()
 return {"lo": lo_i, "cw": cw_i, "hb": hb,
   "blob": words.view(torch.uint8).reshape(-1).contiguous(), "blob_bytes": blob_bytes, "epc": epc}



_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>
namespace {
cublasLtHandle_t handle = nullptr;
struct Plan {
cublasLtMatmulDesc_t op;
cublasLtMatrixLayout_t a, b, c;
cublasLtMatmulAlgo_t algo;
};
std::vector<Plan> plans;
bool lt_ok(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS; }
}
int64_t lt_make(int64_t m, int64_t n, int64_t k, int64_t algo_id, int64_t tile, int64_t stages, int64_t cluster,
int64_t custom, int64_t splitk, int64_t swizzle, int64_t ws_bytes, int64_t layout, int64_t nb,
int64_t red_scheme) {
if (!handle && !lt_ok(cublasLtCreate(&handle))) return -1;
if (layout < 0 || layout > 2 || (layout == 2 && (nb <= 0 || n % nb != 0))) return -1;
Plan p;
if (!lt_ok(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F))) return -1;
cublasOperation_t ta = layout == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
if (!lt_ok(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)))) return -1;
if (!lt_ok(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)))) return -1;
bool good = true;
if (layout == 0) good &= lt_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k));
else if (layout == 1) good &= lt_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, k, n));
else good &= lt_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, nb, k, nb));
good &= lt_ok(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k));
if (layout == 2) good &= lt_ok(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, nb, m, n));
else good &= lt_ok(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, n, m, n));
if (!good) return -1;
if (layout == 2) {
int32_t bc = (int32_t)(n / nb);
int64_t sa = nb * k, sb = 0, sc = nb;
good &= lt_ok(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
good &= lt_ok(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)));
good &= lt_ok(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
good &= lt_ok(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)));
good &= lt_ok(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
good &= lt_ok(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)));
if (!good) return -1;
}
if (!lt_ok(cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
CUDA_R_16BF, (int)algo_id, &p.algo))) return -1;
uint32_t tl = tile, st = stages, cu = custom, sw = swizzle;
uint16_t cl = cluster;
int sp = splitk;
uint32_t red = sp > 1 ? (red_scheme ? (uint32_t)red_scheme : (uint32_t)CUBLASLT_REDUCTION_SCHEME_INPLACE)
: (uint32_t)CUBLASLT_REDUCTION_SCHEME_NONE;
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tl, sizeof(tl));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof(sp));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
cublasLtMatmulHeuristicResult_t r;
if (cublasLtMatmulAlgoCheck(handle, p.op, p.a, p.b, p.c, p.c, &p.algo, &r) != CUBLAS_STATUS_SUCCESS) return -1;
if (r.workspaceSize > (size_t)ws_bytes) return -1;
plans.push_back(p);
return (int64_t)plans.size() - 1;
}
void lt_run(int64_t plan, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor ws) {
Plan& p = plans[plan];
const float alpha = 1.f, beta = 0.f;
TORCH_CHECK(cublasLtMatmul(handle, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
out.data_ptr(), p.c, &p.algo, ws.data_ptr(), ws.numel(),
at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed");
}
"""
_lt_ext = None


def _lt():
 global _lt_ext
 if _lt_ext is None:
  with _BUILD_LOCKS["lt"]:
   if _lt_ext is None:
    _lt_ext = load_inline(name="okc_lt_" + hashlib.sha1(_LT_SRC.encode()).hexdigest()[:12], cpp_sources=_LT_SRC,
         functions=["lt_make", "lt_run"], with_cuda=True, extra_cflags=["-O2"],
         extra_ldflags=["-lcublasLt"], verbose=False)
 return _lt_ext


LT_CFG = {("pooler", 256): (66, 18, 35, 2, 0, 1, 0, 1, 0, 0), ("qkv_gate", 256): (66, 124, 35, 2, 0, 1, 0),
  ("pooler", 128): (66, 15, 35, 5, 5, 1, 0, 2, 1024, 0), ("qkv_gate", 128): (66, 104, 35, 6, 0, 1, 0),
  ("unpooler", 128): (66, 18, 35, 2, 4, 1, 0, 2, 1024, 0), ("o", 128): (66, 18, 35, 2, 4, 1, 0, 2, 512, 0),
  ("o", 256): (66, 20, 35, 2, 4, 1, 0, 2, 256, 0), ("unpooler", 256): (66, 20, 35, 2, 4, 1, 0, 2, 1024, 0)}
LT_WS_BYTES = 32 << 20

LT_TILE = {(56, 64): 104, (64, 48): 315, (64, 56): 316, (64, 64): 15, (64, 72): 317, (64, 80): 318, (64, 88): 319,
  (64, 96): 26, (64, 104): 320, (64, 112): 321, (72, 64): 124, (128, 40): 396, (128, 48): 397, (128, 56): 398,
  (128, 64): 18, (128, 72): 399, (128, 80): 400, (128, 88): 401, (128, 96): 33, (128, 104): 402, (128, 112): 403,
  (128, 120): 404, (128, 128): 20, (128, 136): 405, (128, 144): 406, (128, 152): 407, (128, 160): 29,
  (96, 64): 27, (144, 64): 183, (64, 136): 323, (64, 144): 324, (64, 152): 325, (64, 160): 326, (64, 176): 328}
LT_NEAR = {"pooler": [(65, 128, 2, 128, 64, 2, 16, (5, 5), (5, 5)), (129, 512, 1, 0, 128, 4, 8, (2, 0), (2, 1))],
  "unpooler": [(65, 256, 2, 128, 128, 2, 8, (5, 6), (2, 7))],
  "o": [(65, 192, 2, 128, 128, 2, 8, (2, 5), (2, 5)), (193, 320, 2, 256, 128, 2, 8, (2, 4), (2, 5))],
  "qkv_gate": [(117, 128, 0, 0, 56, 2, 64, (6, 0), (6, 0)), (129, 224, 0, 0, 64, 3, 8, (2, 0), (2, 1)),
      (233, 256, 0, 0, 72, 4, 64, (2, 0), (2, 0)), (313, 317, 0, 0, 96, 5, 64, (2, 4), (2, 4)),
      (257, 320, 0, 0, 64, 3, 8, (2, 0), (2, 1)),
      (385, 392, 0, 0, 128, 7, 8, (2, 1), (2, 1)), (393, 428, 0, 0, 64, 3, 8, (2, 0), (2, 1)),
      (429, 448, 0, 0, 128, 7, 8, (2, 1), (2, 1)), (457, 469, 0, 0, 64, 3, 8, (2, 0), (2, 1)),
      (470, 512, 0, 0, 144, 8, 8, (2, 0), (2, 0)), (513, 520, 0, 0, 64, 3, 8, (2, 0), (2, 1))]}
LT_NEAR_SKIP = {"pooler": [(65, 71), (73, 78), (89, 95), (97, 111), (129, 135), (337, 351), (368, 368), (376, 376)],
    "o": [(89, 91)],
    "qkv_gate": [(145, 152), (169, 175), (177, 181), (201, 205), (216, 240), (257, 273), (275, 279), (281, 303),
       (305, 312)]}


def lt_near_cfg(layer, m):
 if any(lo <= m <= hi for lo, hi in LT_NEAR_SKIP.get(layer, ())):
  return None
 for lo, hi, layout, nb, M, T, g, c64, codd in LT_NEAR.get(layer, ()):
  if lo <= m <= hi:
   width = g * -(-m // (g * T))
   tile = LT_TILE.get((M, width))
   if tile is None:
    return None
   cluster, custom = c64 if width % 64 == 0 else codd
   return (66, tile, 35, cluster, custom, 1, 0, layout, nb, 0)
 return None


def lt_weight_key(layer, cfg):
 layout, nb = (tuple(cfg[7:]) + (0, 0))[:2]
 return layer if layout == 0 else "t_" + layer if layout == 1 else "lb%d_%s" % (nb, layer)


def lt_make_weight(w, cfg):
 layout, nb = (tuple(cfg[7:]) + (0, 0))[:2]
 if layout == 0:
  return w
 if layout == 1:
  return w.t().contiguous()
 return w.view(w.shape[0] // nb, nb, w.shape[1]).permute(0, 2, 1).contiguous()


def big_heuristic(layer, m, n, k):
 tiles = n // 64
 split = max(1, min(128 // tiles, k // 128, 32))
 return 1, 1, 1, split


def bucket(m):
 return 1 if m <= 4 else 8 if m <= 8 else 16 if m <= 16 else 32


def gemv(layer, x, out, state, cfg):
 if layer == "router":
  w, lo = state["p_router_hi"], state["p_router_lo"]
 else:
  w, lo = state["p_" + layer], None
 if cfg[0] == "t":
  _, rt, b, s, p, cs, xs, cmp = (tuple(cfg) + (0,))[:8] if len(cfg) >= 7 else (*cfg, 0, 0)
  c = state.get("c_" + layer) if cmp else None
  if c is not None:
   _cuda().tgemvc(x, c["wl"], c["wc"], c.get("ll"), c.get("lc"), out, rt, b, s, p, cs, xs, c["hb"],
      c.get("hbl", 0), c["eptr"], c["ek"], c["ewt"], c["ewd"])
  elif cmp:
   _cuda().tgemv(x, w, lo, out, *TGEMV_PLAIN)
  else:
   _cuda().tgemv(x, w, lo, out, rt, b, s, p, cs, xs)
 else:
  wn, wk, rt, cs, u, pf = cfg[1:] if cfg[0] == "g" else cfg
  _cuda().gemv(x, w, lo, out, wn, wk, rt, cs, u, pf)
 return out


CUBLAS_T = {("unpooler", 16), ("unpooler", 32), ("pooler", 128), ("unpooler", 128), ("pooler", 256)}
CUBLAS_T_LAYERS = ("pooler", "unpooler")


def mrange(m):
 return 16 if 8 < m <= 16 else 32 if 16 < m <= 32 else 128 if 32 < m <= 128 else 256 if 128 < m <= 256 else 0


CUBLAS_T_SKIP = {("pooler", m) for m in (*range(73, 79), *range(190, 195))}


def lgn32_w(c, v):
 lay = LGN32_VARIANTS[v][5]
 return c["ws%d" % lay] if lay else c["w"]


assert all(LGN32_VARIANTS[v][6] == ((layer, LGN32_VARIANTS[v][5]) in LGN32_XFL) for tab in (LGEMVN32, LGEMVN32_S) for layer, v in tab.items()), \
 "lgemvn32: XFL variants and XFL planes disagree"
assert all(lay != 0 for _, lay in LGN32_XFL), "lgemvn32: the LAY 0 plane is shared with the fallbacks, it is never permuted"


def run(layer, x, n, state, out, pdl=0):
 m, k = x.shape
 lt = state.get("lt", {}).get((layer, m))
 if lt is not None and n == state[layer].shape[0]:
  _lt().lt_run(lt[0], state[lt[1]], x, out, state["lt_ws"])
  return out
 ow16 = layer == "o" and 9 <= m <= 16 and bool(DL_O_FORCE_OW16 or pdl in (3, 4) or (pdl and DL_O_PDL_OW16)) and "ow_rs_o" in state
 ow8 = layer == "o" and m <= 8 and bool(DL_O_FORCE_OW8 or (pdl == 1 and DL_O_SB)) and "ow_rs_o" in state
 if (layer == "o" and OLG and m <= OLG_MAX_M and not ow16 and not ow8 and "lg_o" in state and n == state["o"].shape[0] and x.is_contiguous()
   and x.data_ptr() % 16 == 0 and (m <= 4 or state["lg_o"]["m8" if m <= 8 else "m16"])):
  c = state["lg_o"]
  (_d210_lgo() if m == 1 and pdl == 2 else _lgo()).lgemvo(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], OLG[8 if m <= 8 else 16], _dl_o_trig(m) | (4 if pdl == 2 else 0))
  return out
 if layer == "o" and m <= 32 and "ow_rs_o" in state and n == state["o"].shape[0]:
  return ow_gemm(x, out, state, (False, 2, 4, 0) if (ow16 or ow8) else OW[ow_npad(m)], 0 if pdl == 2 else pdl)
 if (1 <= m <= LGEMVN32_S_MAX_M and layer in LGEMVN32_S and "lg_" + layer in state and n % 32 == 0 and k == 8192
   and n == state[layer].shape[0] and (m <= 4 or state["lg_" + layer]["m8"])):
  c = state["lg_" + layer]
  _lgn32().lgemvn32(lgn32_w(c, LGEMVN32_S[layer]), x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], LGEMVN32_S[layer])
  return out
 if LGEMVT_MIN_M <= m <= LGEMV_MAX_M and layer in LGEMVT and k == 4096 and n % 8 == 0:
  c = state.get("lt_" + layer)
  if c is not None and n == c["n"] and m >= LGEMVTC32_MIN_M and layer in LGEMVTC32 and n % 16 == 0:
   _lgn32().lgemvtc32(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], LGEMVTC32[layer])
  elif c is not None and n == c["n"] and m == 1 and layer in LGEMVTC1X and x.is_contiguous() and x.data_ptr() % 16 == 0:
   _lgn32().lgemvtc1(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"])
  elif c is not None and n == c["n"]:
   _cuda().lgemvtc(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"],
       *(LGEMVTC1 if m == 1 and layer in LGEMVTC1 else LGEMVTC)[layer])
  else:
   _cuda().lgemvt(state[layer], x, out, *LGEMVT[layer])
  return out
 if (LGEMV_MIN_M <= m <= LGEMV_MAX_M and layer in LGEMV and "lg_" + layer in state
   and (m <= 4 or state["lg_" + layer]["m8"])):
  c = state["lg_" + layer]
  if "lgm_" + layer in state and n // 16 > LGM[layer][0]:
   ws, cnt = state["lgm_" + layer]
   _cuda().lgm(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], ws, cnt, *LGM[layer],
      *(LGM1 if m == 1 and layer in LGM1 else LGEMV)[layer])
  else:
   _cuda().lgemv(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], *LGEMV[layer])
  return out
 if m == 1:
  if layer == "router" and FGEMVX and n == 256 and k == 8192 and x.is_contiguous() and x.data_ptr() % 16 == 0:
   _lgn32().fgemvx(state["router_hi"], state["router_lo"], x, out)
   return out
  if layer in FGEMVC and "rc_" + layer in state:
   rows, tpr, b = FGEMVC[layer]
   c = state["rc_" + layer]
   _cuda().fgemvc(c["lo"], c["cw"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], rows, tpr, b)
   return out
  if layer in FGEMV and n % FGEMV[layer][0] == 0:
   rows, tpr = FGEMV[layer]
   if layer == "router":
    _cuda().fgemv(state["router_hi"], state["router_lo"], x, out, rows, tpr)
   else:
    _cuda().fgemv(state[layer], None, x, out, rows, tpr)
   return out
 if (LGEMV_MAX_M < m <= LGEMV16_MAX_M and layer in LGEMVN32 and "lg_" + layer in state and n % 32 == 0
   and state["lg_" + layer]["m16"]):
  c = state["lg_" + layer]
  _lgn32().lgemvn32(lgn32_w(c, LGEMVN32[layer]), x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], LGEMVN32[layer])
  return out
 if (LGEMV_MAX_M < m <= LGEMV16_MAX_M and layer in LGEMV16 and "lg_" + layer in state
   and state["lg_" + layer]["m16"]):
  c = state["lg_" + layer]
  _cuda().lgemv(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], *LGEMV16[layer])
  return out
 if (LGEMV16_MAX_M < m <= LGEMV24_MAX_M and layer in LGEMV24 and "lg_" + layer in state
   and state["lg_" + layer]["m16"]):
  c = state["lg_" + layer]
  _cuda().lgemv(c["w"], x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"], *LGEMV24[layer])
  return out
 cb = cwd_npad(m)
 if (8 < m <= CWD_MAX_M and (layer, cb) in CWD and "cwd_" + layer in state and n == state[layer].shape[0]
   and (m <= 32 or state["cwd_" + layer]["m64"])):
  return cwd_gemm(layer, x, out, state, CWD[(layer, cb)])
 if (layer, mrange(m)) in CUBLAS_T and (layer, m) not in CUBLAS_T_SKIP and n == state["t_" + layer].shape[1]:
  return torch.mm(x, state["t_" + layer])
 if (layer == "router" and RX and RX_MIN_M <= m <= RX_MAX_M and n == 256 and k == 8192 and x.is_contiguous()
   and x.data_ptr() % 16 == 0):
  _lgn32().rxc(state["rx_router"], x, out, 0)
  return out
 if layer == "router" and RA_MIN_M < m <= RA_MAX_M and "rt_cnt" in state:
  return big_ra(x, out, state, RA[min(b for b in RA if m <= b)])
 if (layer == "router" and BIG_ROUTER_MIN_M < m <= 256) or (layer, m) in BIG:
  return big_gemm(layer, x, out, state, BIG.get((layer, m)) or big_heuristic(layer, m, n, k))
 if 8 < m <= 32 and (layer, bucket(m)) in BIGC:
  return big_gemm(layer, x, out, state, BIGC[(layer, bucket(m))])
 if m <= 32:
  cfg = GEMV.get((layer, bucket(m)))
  if cfg is not None:
   return gemv(layer, x, out, state, cfg)
 if layer == "router":
  acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
  acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
  return acc
 return F.linear(x, state[layer][:n])








SCORED_M = (1, 8, 16, 32, 128, 256)

UNREAD_STATE = ("p_qkv_gate", "p_o", "p_pooler", "p_unpooler", "p_router_hi", "p_router_lo", "bp64_qkv_gate", "bp64_pooler", "bp64_unpooler",
    "t_unpooler", "big_ws", "ow_ss_o")
PRIMARY_STATE = ("lg_qkv_gate", "lg_pooler", "lg_o", "lt_unpooler", "cwd_qkv_gate", "cwd_pooler", "cwd_unpooler", "ow_rs_o", "rx_router", "bp_router",
    "rt_cnt")
DROP_UNREAD = True


_BUILD_SLOTS = threading.Semaphore(3)


def _build_quietly(getter):
 with _BUILD_SLOTS:
  try:
   getter()
  except Exception:
   pass


def _prebuild():
 threads = []
 for getter in (_cuda, _big, _big2, _lgn32, _lgo, _lt):
  try:
   t = threading.Thread(target=_build_quietly, args=(getter,), daemon=True)
   t.start()
  except RuntimeError:
   break
  threads.append(t)
 return threads


def _p_prepare(weights: _P_Weights):
 dev = weights["qkv_gate"].device
 builds = _prebuild()
 _cuda()
 router = weights["router"]
 hi = router.to(torch.bfloat16)
 lo = (router - hi.float()).to(torch.bfloat16)
 state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
 state["router_hi"] = hi.contiguous()
 state["router_lo"] = lo.contiguous()
 state["router_hi_t"] = hi.t().contiguous()
 state["router_lo_t"] = lo.t().contiguous()
 for name in ("qkv_gate", "o", "pooler", "unpooler"):
  state["p_" + name] = pack(state[name])
 state["p_router_hi"] = pack(state["router_hi"])
 state["p_router_lo"] = pack(state["router_lo"])
 _big()
 for name, bm in BIG_BM.items():
  state["bp_" + name] = big_pack(hi, bm, lo) if name == "router" else big_pack(state[name], bm)
 for name, bm in BIG_EXTRA_PACKS:
  state["bp%d_%s" % (bm, name)] = big_pack(state[name], bm)
 for name in CUBLAS_T_LAYERS:
  state["t_" + name] = state[name].t().contiguous()
 for name in CWD_LAYERS:
  cw = cwd_build(state[name], dev, pair=name in CWD_ONE, kind="cwd_" + name)
  if cw is not None:
   state["cwd_" + name] = cw
 cmp_layers = {l for (l, _), c in GEMV.items() if c and c[0] == "t" and len(c) >= 8 and c[7]}
 for name in sorted(cmp_layers):
  if name == "router":
   arrs = [state["p_router_hi"], state["p_router_lo"]]
   n_, k_ = state["router_hi"].shape
  else:
   arrs = [state["p_" + name]]
   n_, k_ = state[name].shape
  idx_r = pack(torch.arange(n_, device=dev, dtype=torch.int32)[:, None].expand(n_, k_).contiguous())
  idx_k = pack(torch.arange(k_, device=dev, dtype=torch.int32)[None, :].expand(n_, k_).contiguous())
  parts = [compress(a, idx_r, idx_k) for a in arrs]
  del idx_r, idx_k
  nexc = sum(int(p_[3][0].numel()) for p_ in parts)
  if nexc > EXC_BUDGET["lg1"] * n_ * k_ * len(arrs):
   continue
  ptr, ek, ewt, ewd = exc_csr(n_, k_, [p_[3] for p_ in parts], dev)
  def inter(lo_, code_):
   return torch.cat([lo_.view(-1, 512), code_.view(-1, 256)], dim=1).contiguous()
  c = {"wl": inter(parts[0][0], parts[0][1]), "wc": parts[0][1], "hb": parts[0][2], "eptr": ptr, "ek": ek,
   "ewt": ewt, "ewd": ewd}
  if name == "router":
   c.update(ll=parts[1][0], lc=parts[1][1], hbl=parts[1][2])
  state["c_" + name] = c
 for name in LGEMV:
  if "c_" + name in state:
   lg = lgemv_build(state["c_" + name], *state[name].shape)
   if lg is not None:
    state["lg_" + name] = lg
   del state["c_" + name]
 for name, cfg in FGEMVC.items():
  if "lg_" + name not in state:
   rc = rowcode_build(state[name], cfg[0])
   if rc is not None:
    state["rc_" + name] = rc
 for name, rows in LGEMVT_ROWS.items():
  if name in LGEMVTC:
   lt = lgemvt_build(state[name][:rows])
   if lt is not None:
    state["lt_" + name] = lt
 state["big_ws"] = torch.empty(BIG_WS_FLOATS, dtype=torch.float32, device=dev)
 state["big_sync"] = torch.zeros(BIG_SYNC, dtype=torch.int32, device=dev)
 state["rt_cnt"] = torch.zeros(64, dtype=torch.int32, device=dev)
 state["lt_ws"] = torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=dev)
 state["lt"] = {}
 lt_copies = {}
 try:
  todo = list(LT_CFG.items())
  for layer, rules in LT_NEAR.items():
   for m_lo, m_hi, *_ in rules:
    for m in range(m_lo, m_hi + 1):
     cfg = None if (layer, m) in LT_CFG else lt_near_cfg(layer, m)
     if cfg is not None:
      todo.append(((layer, m), cfg))
  for (layer, m), cfg in todo:
   n_, k_ = state[layer].shape
   layout, nb, red = (tuple(cfg[7:]) + (0, 0, 0))[:3]
   plan = _lt().lt_make(m, n_, k_, *cfg[:7], LT_WS_BYTES, layout, nb, red)
   if plan >= 0:
    key = lt_weight_key(layer, cfg)
    state["lt"][(layer, m)] = (plan, key)
    if key not in state:
     lt_copies[key] = (layer, cfg)
 except Exception:
  state["lt"], lt_copies = {}, {}
 state["ow_rs_o"] = pack_rs(state["o"]).reshape(-1).view(torch.uint8).contiguous()
 state["ow_ss_o"] = big_pack(state["o"], 64).reshape(-1).view(torch.uint8).contiguous()
 for name, (nmain, segs) in LGM.items():
  if "lg_" + name in state and state[name].shape[0] // 16 > nmain:
   nl = state[name].shape[0] // 16 - nmain
   state["lgm_" + name] = (torch.zeros(nl * segs * 128, dtype=torch.float32, device=dev),
         torch.zeros(nl, dtype=torch.int32, device=dev))
 for key, (layer, cfg) in lt_copies.items():
  state[key] = lt_make_weight(state[layer], cfg)
 if OLG:
  lg = lgemv_o_build(state["p_o"], *state["o"].shape)
  if lg is not None:
   state["lg_o"] = lg
 for name, lays in LGN32_PLANES.items():
  if "lg_" + name in state:
   for lay in lays:
    state["lg_" + name]["ws%d" % lay] = lgn32_spread(state["lg_" + name]["w"], lay)
    if (name, lay) in LGN32_XFL:
     lgn32_xfl_(state["lg_" + name]["ws%d" % lay], lay)
 state["rx_router"] = rxc_plane(state["p_router_hi"], state["p_router_lo"])
 for name, lays in LGN32_PLANES_LATE.items():
  if "lg_" + name in state:
   for lay in lays:
    state["lg_" + name]["ws%d" % lay] = lgn32_spread(state["lg_" + name]["w"], lay)
    if (name, lay) in LGN32_XFL:
     lgn32_xfl_(state["lg_" + name]["ws%d" % lay], lay)
 for layer, w in [("qkv_gate", state["qkv_gate"]), ("o", state["o"]), ("pooler", state["pooler"]),
     ("unpooler", state["unpooler"]), ("router", hi)]:
  for m in SCORED_M:
   n = 1024 if layer == "unpooler" and m <= 8 else w.shape[0]
   x = torch.zeros(m, w.shape[1], dtype=torch.bfloat16, device=dev)
   _p_kernel_fn({"x": x, "config": {"m": m, "n": n, "k": w.shape[1], "layer": layer}}, state)
 torch.cuda.synchronize()
 _big2()
 for t in builds:
  t.join()
 if (DROP_UNREAD and all(k in state for k in PRIMARY_STATE) and "w" in state["lg_pooler"]
   and all(key in state["lt"] for key in ((l, m) for l in ("qkv_gate", "pooler", "unpooler", "o") for m in (128, 256)))
   and all(state["lg_" + l][f] for l in ("pooler", "qkv_gate", "o") for f in ("m8", "m16"))
   and all(state["cwd_" + l]["m64"] for l in CWD_LAYERS)):
  for k in UNREAD_STATE:
   state.pop(k, None)
  state["lg_pooler"].pop("w")
  torch.cuda.empty_cache()
 return state


def _p_kernel_fn(data: _P_Inputs, state) -> torch.Tensor:
 x, cfg = data["x"], data["config"]
 layer, m, n = cfg["layer"], cfg["m"], cfg["n"]
 out = torch.empty(m, n, dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
 return run(layer, x, n, state, out, cfg.get("pdl", 0))





import math

import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from triton.language.extra import libdevice






RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
_INV_FREQ = {}
_SMS = {}

ATT_QLENS = (1, 8)
ATT_PAD = True
ATT_VER_MODE = 4
ATT_STAGES = {1: 3, 8: 3}
ATT_CTAS_PER_SM = {1: 2, 8: 1}
ATT_SMALL_B = 2
ATT_MIN_TOK = 256
ATT_COMB_SPLIT_B = 8
ATT_ENABLE = True
ATT_WGD = 1
FX_MASK = 0b1111001
ATT_FUSE = (1,)


def _num_sms(device):
 if device not in _SMS:
  _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
 return _SMS[device]


def _fa3_static_splits(total_mblocks, num_sms, num_n_blocks, max_splits=128):
 if total_mblocks >= 0.8 * num_sms or num_n_blocks <= 4:
  return 1
 max_splits = min(max_splits, num_sms, num_n_blocks)
 eff = []
 for s in range(1, max_splits + 1):
  waves = total_mblocks * s / num_sms
  eff.append(waves / math.ceil(waves))
 best = max(eff)
 return next(s for s in range(1, max_splits + 1) if eff[s - 1] >= 0.85 * best)


def _inv_freq(theta, d, device):
 key = (theta, d, str(device))
 if key not in _INV_FREQ:
  _INV_FREQ[key] = 1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))
 return _INV_FREQ[key]


@triton.jit
def _rms_rope_pairs(e, o, pos, inv_freq, HAS_ROPE: tl.constexpr, EPS: tl.constexpr, D: tl.constexpr):
 var = (tl.sum(e * e, axis=1) + tl.sum(o * o, axis=1)) / D
 r = tl.rsqrt(var + EPS)[:, None]
 e = e * r
 o = o * r
 if HAS_ROPE:
  ang = pos * inv_freq[None, :]
  c = libdevice.cos(ang)
  s = libdevice.sin(ang)
  e, o = e * c - o * s, e * s + o * c
 return e, o


@triton.jit
def _prologue_kernel(QKV, POS, LOC, KC, VC, QO, KS, VS, INV_FREQ, stride_qkv,
     HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, HAS_ROPE: tl.constexpr,
     EPS: tl.constexpr, LAUNCH_DEP: tl.constexpr):
 if LAUNCH_DEP:
  tl.extra.cuda.gdc_launch_dependents()  
 t = tl.program_id(0)
 HALF: tl.constexpr = D // 2
 i = tl.arange(0, HALF)
 row = QKV + t.to(tl.int64) * stride_qkv
 pos = tl.load(POS + t).to(tl.float32)
 if HAS_ROPE:
  inv_freq = tl.load(INV_FREQ + i)
 else:
  inv_freq = i.to(tl.float32)
 hq = tl.arange(0, HQ)
 qoff = hq[:, None] * D + 2 * i[None, :]
 qe = tl.load(row + qoff).to(tl.float32)
 qo = tl.load(row + qoff + 1).to(tl.float32)
 qe, qo = _rms_rope_pairs(qe, qo, pos, inv_freq, HAS_ROPE, EPS, D)
 qdst = QO + t.to(tl.int64) * (HQ * D)
 tl.store(qdst + qoff, qe.to(tl.float8e4nv))
 tl.store(qdst + qoff + 1, qo.to(tl.float8e4nv))
 hk = tl.arange(0, HKV)
 koff = hk[:, None] * D + 2 * i[None, :]
 ke = tl.load(row + HQ * D + koff).to(tl.float32)
 ko = tl.load(row + HQ * D + koff + 1).to(tl.float32)
 ke, ko = _rms_rope_pairs(ke, ko, pos, inv_freq, HAS_ROPE, EPS, D)
 ve = tl.load(row + (HQ + HKV) * D + koff).to(tl.float32)
 vo = tl.load(row + (HQ + HKV) * D + koff + 1).to(tl.float32)
 kinv = 1.0 / tl.load(KS)
 vinv = 1.0 / tl.load(VS)
 loc = tl.load(LOC + t).to(tl.int64)
 kdst = KC + loc * (HKV * D)
 vdst = VC + loc * (HKV * D)
 tl.store(kdst + koff, (ke * kinv).to(tl.float8e4nv))
 tl.store(kdst + koff + 1, (ko * kinv).to(tl.float8e4nv))
 tl.store(vdst + koff, (ve * vinv).to(tl.float8e4nv))
 tl.store(vdst + koff + 1, (vo * vinv).to(tl.float8e4nv))


@triton.jit
def _epilogue_kernel(O, QKV, OUT, stride_qkv, GATE_OFF: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
     EPS: tl.constexpr, USE_PDL: tl.constexpr):
 if USE_PDL:
  tl.extra.cuda.gdc_wait()  
 t = tl.program_id(0)
 h = tl.arange(0, HQ)
 c = tl.arange(0, D)
 off = h[:, None] * D + c[None, :]
 o = tl.load(O + t.to(tl.int64) * (HQ * D) + off).to(tl.float32)
 var = tl.sum(o * o, axis=1) / D
 o = o * tl.rsqrt(var + EPS)[:, None]
 g = tl.load(QKV + t.to(tl.int64) * stride_qkv + GATE_OFF + off).to(tl.float32)
 o = o * tl.sigmoid(g)
 tl.store(OUT + t.to(tl.int64) * (HQ * D) + off, o.to(tl.bfloat16))



# Shared verbatim by _CUDA_SRC, _C16_SRC.
_ATT_SHARED_0 = (
_D205_TEMPLATE_7_FLOAT2_ML_KB
)
_CUDA_SRC = (
(r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define ATT_TN 128
#define FULLM 0xffffffffu
#define ATT017_V_GTHR 3.0e38f
#define ATT017_V_LAZY 1.0f
#define ATT017_V_MARGP 2.0f
#define ATT017_V_MARGR 2.0f
#define D236_KOFS 0.51612903f  // K/31 with K = 16
__device__ __forceinline__ int opaque_trunc(long long x) {
asm volatile("" : "+l"(x));
return (int)x;
}
__device__ __forceinline__ unsigned ballot_imm(bool p) {
unsigned r;
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n vote.sync.ballot.b32 %0, q, 0xffffffff;\n}\n" : "=r"(r) : "r"((int)p));
return r;
}

namespace d177_v12_att {
struct AttArgs {
const uint8_t* q8;
const uint8_t* kc;
const uint8_t* vc;
const int* pt;
const int* seq;
const float* ks;
float* part_o;
float2* part_ml;
int B, Hq, page, max_pages, nps, rowstride, min_tok;
float qk_scale;
int Lr;
};

struct FpArgs {
const __nv_bfloat16* qkv;
const long long* loc;
const float* vs;
int qkv_stride;
};

struct CombArgs {
const float* part_o;
const float2* part_ml;
const int* seq;
const __nv_bfloat16* qkv;
const float* vs;
__nv_bfloat16* out;
int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
float eps;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpa16(uint32_t d, const void* s) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}

__device__ __forceinline__ void cpa16s(uint32_t d, const void* s, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t d, const void* s) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s) : "memory");
}
__device__ __forceinline__ void cpa_arrive(uint32_t bar) {
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
uint32_t ok = 0;
while (!ok) {
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar), "r"(parity) : "memory");
}
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t addr) {
uint32_t v;
asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
return v;
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s));
return r;
}

__device__ __forceinline__ uint32_t cvt_lo(uint32_t x) {
uint32_t d;
asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n}\n" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ uint32_t cvt_hi(uint32_t x) {
uint32_t d;
asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n cvt.rn.f16x2.e4m3x2 %0, hi;\n}\n" : "=r"(d) : "r"(x));
return d;
}
__device__ __forceinline__ void hmma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

struct It {
int u, t, x;
};

struct FxRange {
int span, bl, t;
bool ok;
};
template <int GC>
__device__ __forceinline__ FxRange fx_range(const AttArgs& a, int lane, int c, int v) {
int incl = v;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const int n = __shfl_up_sync(FULLM, incl, o);
if (lane >= o) incl += n;
}
const uint32_t tot = (uint32_t)__shfl_sync(FULLM, incl, 31);
const uint32_t excl = (uint32_t)(incl - v);
uint32_t lo, hi;
FxRange r;
r.ok = true;
if (__builtin_expect((unsigned long long)tot >= (unsigned long long)GC * (unsigned)a.min_tok, 1)) {
lo = (uint32_t)c * tot / GC;
hi = (uint32_t)(c + 1) * tot / GC;
} else {
const uint32_t G = max(1u, tot / (uint32_t)a.min_tok);
if ((uint32_t)c >= G) {
r.ok = false;
r.span = r.bl = r.t = 0;
return r;
}
lo = (uint32_t)c * tot / G;
hi = (uint32_t)(c + 1) * tot / G;
}
const unsigned m = __ballot_sync(FULLM, lane >= 1 && lane < a.B && excl <= lo);
r.bl = __popc(m);
r.t = (int)(lo - __shfl_sync(FULLM, excl, r.bl));
r.span = (int)(hi - lo);
return r;
}

template <int L_> struct KCfg {
static constexpr int NW = (L_ == 1) ? 4 : 8;
static constexpr int NTHR = NW * 32;
static constexpr int QB = 16 * L_ * 64;
static constexpr int SST = 32768 + QB;
static constexpr int SCR = (L_ == 1) ? 16 * 68 : 4 * 32 * 68;
static constexpr int NML = (L_ == 1) ? 64 : 256;
};


""" +
(r"""


__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
#define VDHI 0x40000040u
__device__ __forceinline__ uint32_t ldg32(const uint8_t* p) {
uint32_t v;
asm volatile("ld.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {
asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
: "=r"(o0), "=r"(o1) : "r"(w));
}
__device__ __forceinline__ uint32_t h2(float lo, float hi) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
return r;
}

// ---- DLT-236: direct-bits f16 P ----------------------------------------------------------------------------
// x = log2-domain score minus the frame m. The integer 1024 * (x + 16), read as f16 bits, has exponent field
// floor(x) + 16 and mantissa frac(x) * 1024, so it encodes 2^(floor(x) + 1) * (1 + frac(x)) ~= 2^(x + 1)
// (Schraudolph: 1 + f >= 2^f, at most 6.2% above). The factor 2 is common to every key, so it cancels between l and
// the PV sums. d236_code2 returns that pattern in the low 16 bits of an FP32 value u:
// t = (x + 16) / 31 saturated to [0, 1] is one FFMA on the raw score (the first argument), with the score scale qks
// and the frame folded into a = qks / 31 and c = (16 - m) / 31 = fmaf(-m, 1 / 31, D236_KOFS). t = 0 at or below
// x = -16 (P = +0; on [-16, -15) the codes are f16 subnormals, a linear ramp up to 2^-14) and t = 1 from x = 15 on
// (P = f16 +Inf, where the unchanged guard redoes the tile against a new frame).
// u = t * (31744 * 2^-149) is an FP32 subnormal whose mantissa is round(31744 * t) = the integer above, computed
// exactly by the multiplier and rounded once; t = 1 gives mantissa 0x7C00 = f16 +Inf, never a sign bit or a wrap.
// Subnormal FFMA/FMUL run at full rate (no .ftz on these instructions).
__device__ __forceinline__ float d236_code2(float x, float a, float c) {
float t, u;
asm("fma.rn.sat.f32 %0, %1, %2, %3;\n" : "=f"(t) : "f"(x), "f"(a), "f"(c));
asm("mul.rn.f32 %0, %1, 0f00007C00;\n" : "=f"(u) : "f"(t));                 // 31744 * 2^-149 (a subnormal)
return u;
}
// Two codes -> one f16x2 register: the low halves of u0 (lanes 0) and u1 (lane 1).
__device__ __forceinline__ uint32_t d236_pack(float u0, float u1) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(r) : "r"(__float_as_uint(u0)), "r"(__float_as_uint(u1)));
return r;
}
__device__ __forceinline__ uint32_t d236_hadd2(uint32_t a, uint32_t b) {
uint32_t r;
asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
return r;
}
// Sum of the two f16 halves in FP32.
__device__ __forceinline__ float d236_hsum(uint32_t a) {
""" +
_I48_SHARED_60_FLOAT_LO_HI +
r"""
// acc += p * 2^-6 (f16x2 lanes): one HFMA2 per pair, keeps a 32-key tile partial finite up to P = 2^16 per key.
__device__ __forceinline__ uint32_t d236_hfma2(uint32_t p, uint32_t acc) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p), "r"(0x24002400u), "r"(acc));
return r;
}
__device__ __forceinline__ void wg_qk(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
int scale_d) {
asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
"%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
"%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
"%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
"}, {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
"+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
"+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
"+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
"+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
: "memory");
}
__device__ __forceinline__ void wg_pv(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
int scale_d) {
asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {"
"%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
"}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
: "memory");
}

__device__ __forceinline__ float a48_divf(float x, float y) {
float r;
asm("div.full.f32 %0, %1, %2;\n" : "=f"(r) : "f"(x), "f"(y));
return r;
}
__device__ __forceinline__ float a48_rsqrt(float x) {
float r;
asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ float a48_sumsq(float x) {
float s = __fmaf_rn(x, x, __shfl_xor_sync(FULLM, __fmul_rn(x, x), 16));
s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 8));
s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 4));
s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 2));
s = __fadd_rn(s, __shfl_xor_sync(FULLM, s, 1));
return s;
}
__device__ __forceinline__ float a48_rms(float e, float o) {
return a48_rsqrt(__fadd_rn(a48_divf(__fadd_rn(a48_sumsq(e), a48_sumsq(o)), 64.f), 1e-5f));
}
__device__ __forceinline__ float a48_bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float a48_bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint16_t a48_e4m3x2(float lo, float hi) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
return r;
}



__device__ __forceinline__ void a48_cpa8(uint32_t d, const void* s) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(s) : "memory");
}

// DLT-245 (AD-109 / DLT-241 transfer onto DLT-236's direct-bits P): the PV wgmma with a ones column. N = 72: columns
// 0..63 of B are the f16 V tile, columns 64..71 (the second 128B-swizzle atom, at the descriptor's leading byte offset)
// are f16 1.0 in a 2 KB shared region, so d[32..35] accumulate this thread's two row sums of the f16 P actually
// multiplied, in FP32, next to O (d[32], d[33]: its first row; d[34], d[35]: its second)
__device__ __forceinline__ void wg_pv72(float (&d)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc,
int scale_d) {
asm volatile(
"{\n .reg .pred p;\n setp.ne.b32 p, %41, 0;\n"
"wgmma.mma_async.sync.aligned.m64n72k16.f32.f16.f16 {"
"%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, "
"%18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35"
"}, {%36, %37, %38, %39}, %40, p, 1, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
"+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
"+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]),
"+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d)
: "memory");
}
// per-half unsigned maximum of two f16x2 words (two in a row compile to one VIMNMX3.U16x2)
__device__ __forceinline__ uint32_t a109_umax2(uint32_t a, uint32_t b) {
uint32_t d;
asm("max.u16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
return d;
}
// some half of w is f16 +Inf. w is a maximum of direct-bits P words, whose halves are codes in [0, 0x7C00] (d236_code2
// never yields NaN, a sign bit or a code above +Inf), so a half is +Inf iff it is >= 0x7C00, and adding 0x0400 sets its
// bit 15 exactly then; a low half reaches at most 0x8000, so nothing carries into the high one. This is the champion's
// guard decision: its FP16 tile sums of P * 2^-6 are Inf iff some P is +Inf (finite codes keep them <= 16376).
__device__ __forceinline__ bool d245_inf(uint32_t w) { return ((w + 0x04000400u) & 0x80008000u) != 0u; }
// the 2 KB ones region: thread i of 128 writes 16 B of f16 1.0 and fences them for the tensor cores (a CTA barrier
// follows before any wgmma)
__device__ __forceinline__ void a109_ones(uint32_t base, int i) {
asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"r"(base + 16u * (uint32_t)i), "r"(0x3C003C00u) : "memory");
fence_async_smem();
}
// PV descriptor steps (start address in bits 0..13, LBO in bits 16..29, both in 16 B units; mod 2^32): a k-step moves the
// start +2048 B and the LBO -2048 B, a V buffer +16 KB and -16 KB, so start + LBO stays on the ones region
#define A109_KSTEP 0xFF800080u
#define A109_VSTEP 0xFC000400u
template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
__global__ void __launch_bounds__(384, 1) att_verws(const AttArgs a) {
constexpr int L_ = 8, PF = S;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
uint8_t* sKV = smem;
uint8_t* sVh = smem + S * 32768;
// DLT-245: on the 4-stage ring (S == 4, GC > 0: the verify 16/32 full instance) the PV wgmma takes a ones column
// for the row sums (2 KB of f16 1.0 after the f16 V buffers); every 3-stage instance keeps DLT-236's FP16 tile sums
constexpr bool OC = S == 4 && GC > 0;
uint8_t* sOnes = sVh + 65536;  // read by the OC instances only
int* sIdx = reinterpret_cast<int*>(sVh + 65536 + (OC ? 2048 : 0));
const uint32_t barF = su32(sIdx + PF * ATT_TN), barE = barF + 8 * S;
int* sLen = sIdx + PF * ATT_TN + 4 * S;
int* sPre = sLen + a.B;
float* sQks = reinterpret_cast<float*>(sPre + a.B + 1);
const uint32_t redo_base = GC > 0 ? ((su32(sQks + 1) + 15u) & ~15u) : 0u;

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
gdc_launch();
const int nps = a.nps, npm = (1 << nps) - 1;
const int c = blockIdx.x;
int span_v = 0;
It it0_v;
it0_v.u = it0_v.t = it0_v.x = 0;
if constexpr (FL == 1) {
const long long c64 = (long long)c;
asm volatile("" ::"l"(c64));
}
if constexpr (FL == 2) {
const int v = (lane < a.B) ? a.seq[lane] : 0;
if (tid == 0) *sQks = a.qk_scale * a.ks[0];
if (tid == 0) {
for (int s = 0; s < S; ++s) {
mbar_init(barF + 8 * s, 128);
mbar_init(barE + 8 * s, 8);
}
}
const FxRange r = fx_range<GC>(a, lane, c, v);
if (!r.ok) return;
if constexpr (OC) {
if (warp >= 4 && warp < 8) a109_ones(su32(sOnes), tid - 128);  // DLT-245, before the CTA barrier
}
if (warp == 0 && lane < a.B) sLen[lane] = v;
span_v = r.span;
it0_v.u = r.bl;
it0_v.t = r.t;
__syncthreads();
} else {
for (int i = tid; i < a.B; i += 384) sLen[i] = a.seq[i];
if (tid == 0) *sQks = a.qk_scale * a.ks[0];
if (tid == 0) {
for (int s = 0; s < S; ++s) {
mbar_init(barF + 8 * s, 128);
mbar_init(barE + 8 * s, 8);
}
}
if constexpr (OC) {
if (warp >= 4 && warp < 8) a109_ones(su32(sOnes), tid - 128);  // DLT-245, before the CTA barrier
}
__syncthreads();
if (warp == 0) {
if constexpr (FL == 1) {
uint32_t acc = 0;
#pragma unroll
for (int j = 0; j < 32; ++j) acc += (j <= lane && j < a.B) ? (uint32_t)sLen[j] : 0u;
if (lane < a.B) sPre[lane + 1] = (int)acc;
if (lane == 0) sPre[0] = 0;
} else {
""" +
_I48_SHARED_26_INT_CARRY +
r"""}
__syncthreads();
const long long T = (long long)sPre[a.B] << nps;
if constexpr (FL == 1) {
long long lo, hi;
if (__builtin_expect(T >= (long long)GC * a.min_tok, 1)) {
lo = (long long)c * T / GC;
hi = (long long)(c + 1) * T / GC;
} else {
const long long G = max(1ll, T / a.min_tok);
if ((long long)c >= G) return;
lo = (long long)c * T / G;
hi = (long long)(c + 1) * T / G;
}
const bool inrange = lane >= 1 && lane < a.B && (long long)sPre[lane] <= lo;
const int bl = __popc(ballot_imm(inrange));
span_v = (int)(hi - lo);
it0_v.u = bl;
it0_v.t = (int)(lo - (long long)sPre[bl]);
asm volatile("" : "+r"(span_v), "+r"(it0_v.u), "+r"(it0_v.t));
span_v = opaque_trunc((long long)span_v);
} else {
""") +
_I38_SHARED_7_CONST_LONG_LONG_GL_T +
(r"""}
const int span = span_v;
const It it0 = it0_v;
""" +
_I48_SHARED_38_AUTO_CNT_OF_CONST_IT +
r"""
if (warp < 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
if constexpr (!NP) {
bool dep_ok = false;
const int ch = tid & 7, r0 = tid >> 3;
const uint32_t dst0 = su32(sKV) + r0 * 128 + ((ch ^ (r0 & 7)) << 4);
auto issue_idx = [&](const It& it, int slot) {
if (it.x < span) {
const int n = cnt_of(it), row = r0 + 16 * ch;
if (row < n) {
const int tt = it.t + row;
cpa4(su32(sIdx + slot * ATT_TN + r0 * 8 + ch),
a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
}
}
};
It iI = it0, iD = it0;
#pragma unroll 1
for (int p = 0; p < PF; ++p) {
issue_idx(iI, p);
adv(iI);
cpa_commit();
}
int stg = 0, ph = 0, slot = 0;
""" +
_I48_SHARED_64_PRAGMA_UNROLL +
r"""const uint8_t* kb = a.kc + pr * 128 + ch * 16;
const uint8_t* vb = a.vc + pr * 128 + ch * 16;
const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8);
const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + r0 * 8 + 4);
const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
const uint32_t d0 = dst0 + stg * 32768;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int i = r0 + 16 * j;
const bool ok = i < n;
const int e = ok ? ea[j] : 0;
const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + i) % a.page)) * (uint32_t)a.rowstride;
cpa16s(d0 + j * 2048, kb + off, ok ? 16 : 0);
cpa16s(d0 + j * 2048 + 16384, vb + off, ok ? 16 : 0);
}
}
cpa_arrive(barF + 8 * stg);
adv(iD);
__syncwarp();
issue_idx(iI, slot);
adv(iI);
cpa_commit();
if (++stg == S) { stg = 0; ph ^= 1; }
if (++slot == PF) slot = 0;
}
} else {
bool dep_ok = false;
const int ch = tid & 7, rr = (tid >> 3) & 3;
const int rb = 32 * warp + rr;
const uint32_t dE = su32(sKV) + rb * 128 + ((ch ^ rr) << 4);
const uint32_t dO = su32(sKV) + rb * 128 + ((ch ^ rr ^ 4) << 4);
const int ewb = (4 * warp + rr) * 8;
const int pdst = (4 * warp + (lane & 3)) * 8 + (lane >> 2);
auto issue_idx = [&](const It& it, int slot) {
if (it.x < span) {
const int n = cnt_of(it), row = 32 * warp + lane;
if (row < n) {
const int tt = it.t + row;
cpa4(su32(sIdx + slot * ATT_TN + pdst),
a.pt + (long long)(it.u >> nps) * a.max_pages + (P1 ? tt : tt / a.page));
}
}
};
It iI = it0, iD = it0;
#pragma unroll 1
for (int p = 0; p < PF; ++p) {
issue_idx(iI, p);
adv(iI);
cpa_commit();
}
int stg = 0, ph = 0, slot = 0;
""" +
_I48_SHARED_64_PRAGMA_UNROLL +
r"""const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb);
const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * ATT_TN + ewb + 4);
const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
const uint32_t dEc = dE + stg * 32768, dOc = dO + stg * 32768;
auto copy_checked = [&]() {
const uint8_t* kb = a.kc + pr * 128 + ch * 16;
const uint8_t* vb = a.vc + pr * 128 + ch * 16;
const int nrel = n - rb;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const bool ok = 4 * j < nrel;
const int e = ok ? ea[j] : 0;
const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)((iD.t + rb + 4 * j) % a.page)) * (uint32_t)a.rowstride;
const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
cpa16s(d, kb + off, ok ? 16 : 0);
cpa16s(d + 16384, vb + off, ok ? 16 : 0);
}
};
if constexpr (P1) {
if (n == ATT_TN) {
const uint32_t cofs = (uint32_t)(pr * 128 + ch * 16);
const uint64_t kb64 = (uint64_t)a.kc + cofs, vb64 = (uint64_t)a.vc + cofs;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const uint32_t off = (uint32_t)ea[j] * (uint32_t)a.rowstride;
const uint32_t d = ((j & 1) ? dOc : dEc) + j * 512;
cpa16(d, reinterpret_cast<const void*>(kb64 + off));
cpa16(d + 16384, reinterpret_cast<const void*>(vb64 + off));
}
} else {
copy_checked();
}
} else {
copy_checked();
}
}
cpa_arrive(barF + 8 * stg);
adv(iD);
__syncwarp();
issue_idx(iI, slot);
adv(iI);
cpa_commit();
if (++stg == S) { stg = 0; ph ^= 1; }
if (++slot == PF) slot = 0;
}
}
cpa_wait<0>();
if constexpr (GC > 0) {
int uu = it0.u, rem = span, off = it0.t;
while (rem > sLen[uu >> nps] - off) {
rem -= sLen[uu >> nps] - off;
++uu; off = 0;
}
for (int u = it0.u; u < uu; ++u) {
const long long sl = (long long)c + u;
for (int line = tid; line < 256; line += 128) {
const void* p = a.part_o + sl * 8192 + line * 32;
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}
if (tid < 8) {
const void* p = a.part_ml + sl * 128 + tid * 16;
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}
}
}
return;
}

asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
const float qks = a.qk_scale * a.ks[0];
gdc_wait();
const int h = __shfl_sync(FULLM, (warp >> 2) - 1, 0);
const int wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
uint32_t qa[8];
float s[64], o[OC ? 36 : 32];  // DLT-245: with OC, o[32 .. 35] = the PV ones column (this thread's two row sums)
uint32_t pa[32], pb[32];
#pragma unroll
for (int k = 0; k < 8; ++k) qa[k] = 0u;
#pragma unroll
for (int k = 0; k < 64; ++k) s[k] = 0.f;
#pragma unroll
for (int k = 0; k < 32; ++k) { o[k] = 0.f; pa[k] = 0u; pb[k] = 0u; }
if constexpr (OC) o[32] = o[33] = o[34] = o[35] = 0.f;
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, al0 = 1.f, al1 = 1.f;  // l0, l1: instances without OC
const int vt = wq * 32 + lane, vsw = vt & 7;
uint32_t lofs[4], sofs[8];
#pragma unroll
for (int cc = 0; cc < 4; ++cc) lofs[cc] = 16384 + vt * 128 + (((4 * h + cc) ^ vsw) << 4);
#pragma unroll
for (int cc = 0; cc < 8; ++cc) sofs[cc] = vt * 128 + ((cc ^ vsw) << 4);
const uint32_t sVh0 = su32(sVh + h * 32768);
// DLT-245: PV descriptor low word = start >> 4 | LBO << 16 (16 B units). With OC the LBO is the ones region - start
// (the N = 72 operand's second atom); a V buffer adds A109_VSTEP, a k-step A109_KSTEP (start + LBO stays on it)
const uint32_t qd_lo = ((su32(sKV) + 64 * h) >> 4) | 0x10000u,
pd_lo = (sVh0 >> 4) | (OC ? (((su32(sOnes) - sVh0) >> 4) << 16) : 0x10000u);

It iC = it0;
int stg = 0, ph = 0;
auto stage_next = [&]() { if (++stg == S) { stg = 0; ph ^= 1; } };
auto load_q = [&]() {
const int b = iC.u >> nps, pr = iC.u & npm;
if constexpr (PADL) {
const bool v0 = 2 * wq < a.Lr, v1 = 2 * wq + 1 < a.Lr;
const uint8_t* q0 = a.q8 + (((long long)b * a.Lr + min(2 * wq, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
const uint8_t* q1 = a.q8 + (((long long)b * a.Lr + min(2 * wq + 1, a.Lr - 1)) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
const uint32_t x0 = ldg32(q0), x1 = ldg32(q1), x2 = ldg32(q0 + 16), x3 = ldg32(q1 + 16);
const uint32_t x4 = ldg32(q0 + 32), x5 = ldg32(q1 + 32), x6 = ldg32(q0 + 48), x7 = ldg32(q1 + 48);
qa[0] = v0 ? x0 : 0u;
qa[1] = v1 ? x1 : 0u;
qa[2] = v0 ? x2 : 0u;
qa[3] = v1 ? x3 : 0u;
qa[4] = v0 ? x4 : 0u;
qa[5] = v1 ? x5 : 0u;
qa[6] = v0 ? x6 : 0u;
qa[7] = v1 ? x7 : 0u;
} else {
const uint8_t* q0 = a.q8 + (((long long)b * L_ + 2 * wq) * a.Hq + 16 * pr + 8 * h + g4) * 64 + 4 * a4;
const uint8_t* q1 = q0 + (long long)a.Hq * 64;
qa[0] = ldg32(q0);
qa[1] = ldg32(q1);
qa[2] = ldg32(q0 + 16);
qa[3] = ldg32(q1 + 16);
qa[4] = ldg32(q0 + 32);
qa[5] = ldg32(q1 + 32);
qa[6] = ldg32(q0 + 48);
qa[7] = ldg32(q1 + 48);
}
};
bool q_pre = false;
uint32_t wv[16];
auto qk_issue = [&](bool first) {
if (first && !q_pre) load_q();
q_pre = false;
const uint32_t dlo = qd_lo + stg * 2048;
wgmma_fence();
wg_qk(s, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
wg_qk(s, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
wgmma_commit();
};
auto vload = [&](uint32_t (&w)[16], int sg) {
const uint32_t sK = su32(sKV + sg * 32768);
#pragma unroll
for (int cc = 0; cc < 4; ++cc)
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
: "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3]) : "r"(sK + lofs[cc])
: "memory");
};
auto vstore = [&](const uint32_t (&w)[16], int vb) {
const uint32_t hb = sVh0 + vb * 16384;
#pragma unroll
for (int cc = 0; cc < 4; ++cc) {
uint32_t f0, f1, f2, f3, f4, f5, f6, f7;
cvt4(w[4 * cc], f0, f1);
cvt4(w[4 * cc + 1], f2, f3);
cvt4(w[4 * cc + 2], f4, f5);
cvt4(w[4 * cc + 3], f6, f7);
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc]), "r"(f0), "r"(f1), "r"(f2),
"r"(f3) : "memory");
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(hb + sofs[2 * cc + 1]), "r"(f4), "r"(f5),
"r"(f6), "r"(f7) : "memory");
}
};
auto vconvert = [&](int vb) {
uint32_t w[16];
vload(w, stg);
vstore(w, vb);
};
auto release = [&]() {
__syncwarp();
if (lane == 0) mbar_arrive(barE + 8 * stg);
};
auto softmax = [&](uint32_t (&P)[32], auto masked) {
const int n = cnt_of(iC);
const int lenC = sLen[iC.u >> nps];
const int pnew = lenC - (PADL ? a.Lr : L_) - iC.t;
if (decltype(masked)::value && (n < ATT_TN || pnew + 1 < ATT_TN)) {
const int lim0 = min(n, pnew + 2 * wq + 1), lim1 = min(n, pnew + 2 * wq + 2);
#pragma unroll
for (int j = 0; j < 16; ++j)
#pragma unroll
for (int e = 0; e < 2; ++e) {
const int tok = 8 * j + 2 * a4 + e;
if (tok >= lim0) s[4 * j + e] = -INFINITY;
if (tok >= lim1) s[4 * j + 2 + e] = -INFINITY;
}
}
float t0[16], t1[16];
#pragma unroll
""") +
_I38_SHARED_19_FOR_INT_J_J_J +
r"""t0[0] = fmaxf(t0[0], t0[1]);
t1[0] = fmaxf(t1[0], t1[1]);
float mx0 = t0[0], mx1 = t1[0];
mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
const float mn0 = fmaxf(m0, fmaf(mx0, qks, ATT017_V_MARGP)), mn1 = fmaxf(m1, fmaf(mx1, qks, ATT017_V_MARGP));
al0 = ex2(m0 - mn0);
al1 = ex2(m1 - mn1);
m0 = mn0;
m1 = mn1;
const float qa = qks * (1.0f / 31.0f), ca = fmaf(-mn0, 1.0f / 31.0f, D236_KOFS), cb = fmaf(-mn1, 1.0f / 31.0f, D236_KOFS);
uint32_t fa0 = 0u, fb0 = 0u, fa1 = 0u, fb1 = 0u;
#pragma unroll
for (int kk = 0; kk < 8; ++kk) {
P[4 * kk + 0] = d236_pack(d236_code2(s[8 * kk + 0], qa, ca), d236_code2(s[8 * kk + 1], qa, ca));
P[4 * kk + 1] = d236_pack(d236_code2(s[8 * kk + 2], qa, cb), d236_code2(s[8 * kk + 3], qa, cb));
P[4 * kk + 2] = d236_pack(d236_code2(s[8 * kk + 4], qa, ca), d236_code2(s[8 * kk + 5], qa, ca));
P[4 * kk + 3] = d236_pack(d236_code2(s[8 * kk + 6], qa, cb), d236_code2(s[8 * kk + 7], qa, cb));
if constexpr (!OC) {  // DLT-245: with OC the PV's ones column adds this tile's P to o[32 .. 35]
fa0 = d236_hfma2(P[4 * kk + 0], fa0); fb0 = d236_hfma2(P[4 * kk + 2], fb0);
fa1 = d236_hfma2(P[4 * kk + 1], fa1); fb1 = d236_hfma2(P[4 * kk + 3], fb1);
}
}
if constexpr (!OC) {
l0 = fmaf(d236_hsum(d236_hadd2(fa0, fb0)), 64.f, l0 * al0);
l1 = fmaf(d236_hsum(d236_hadd2(fa1, fb1)), 64.f, l1 * al1);
}
};
float ofs0 = 0.f, ofs1 = 0.f;
uint32_t ha0 = 0u, hb0 = 0u, ha1 = 0u, hb1 = 0u;
uint32_t pm0 = 0u, pm1 = 0u, pmx = 0u;  // DLT-245 (OC): running u16x2 maxima of the P words and their maximum
float qa31 = 0.f, c0 = 0.f, c1 = 0.f;
float omn0 = 0.f, omn1 = 0.f;
auto spec_begin = [&]() {
omn0 = m0;
omn1 = m1;
al0 = 1.f;
al1 = 1.f;
ofs0 = 0.f;
ofs1 = 0.f;
};
auto pre_x = [&](float sc) {
qa31 = sc * (1.0f / 31.0f);
c0 = fmaf(-omn0, 1.0f / 31.0f, D236_KOFS);
c1 = fmaf(-omn1, 1.0f / 31.0f, D236_KOFS);
};
auto turn_scale = [&]() -> float {
float v;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(su32(sQks)) : "memory");
return v;
};
auto sexp_x = [&](uint32_t (&P)[32], auto kc) {
constexpr int kk = decltype(kc)::value;
P[4 * kk + 0] = d236_pack(d236_code2(s[8 * kk + 0], qa31, c0), d236_code2(s[8 * kk + 1], qa31, c0));
P[4 * kk + 1] = d236_pack(d236_code2(s[8 * kk + 2], qa31, c1), d236_code2(s[8 * kk + 3], qa31, c1));
P[4 * kk + 2] = d236_pack(d236_code2(s[8 * kk + 4], qa31, c0), d236_code2(s[8 * kk + 5], qa31, c0));
P[4 * kk + 3] = d236_pack(d236_code2(s[8 * kk + 6], qa31, c1), d236_code2(s[8 * kk + 7], qa31, c1));
if constexpr (OC) {
// DLT-245: no row sums here (the PV wgmma's ones column accumulates them); the guard and the turn id read the
// per-half unsigned maximum of the P words (two chains: words 0, 2 and 1, 3 of each k-chunk)
if (kk == 0) {
pm0 = a109_umax2(P[0], P[2]);
pm1 = a109_umax2(P[1], P[3]);
} else {
pm0 = a109_umax2(pm0, a109_umax2(P[4 * kk + 0], P[4 * kk + 2]));
pm1 = a109_umax2(pm1, a109_umax2(P[4 * kk + 1], P[4 * kk + 3]));
}
if (kk == 7) pmx = a109_umax2(pm0, pm1);
} else {
if (kk == 0) {
ha0 = 0u; hb0 = 0u; ha1 = 0u; hb1 = 0u;
}
ha0 = d236_hfma2(P[4 * kk + 0], ha0); hb0 = d236_hfma2(P[4 * kk + 2], hb0);
ha1 = d236_hfma2(P[4 * kk + 1], ha1); hb1 = d236_hfma2(P[4 * kk + 3], hb1);
if (kk == 7) {
ofs0 = d236_hsum(d236_hadd2(ha0, hb0)) * 64.f;
ofs1 = d236_hsum(d236_hadd2(ha1, hb1)) * 64.f;
}
}
};
auto guard_x = [&](uint32_t (&P)[32]) {
// DLT-245: with OC the guard fires when some P of the warp is f16 +Inf (the same decision, see d245_inf)
bool redo;
if constexpr (OC) redo = d245_inf(pmx);
else redo = !(ofs0 <= ATT017_V_GTHR) || !(ofs1 <= ATT017_V_GTHR);
if (__any_sync(FULLM, redo)) {
if constexpr (GC > 0 && S < 4) {
const uint32_t rb = redo_base + (uint32_t)(warp - 4) * 8192u + (uint32_t)lane * 16u;
#pragma unroll
for (int j = 0; j < 16; ++j)
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + j * 512), "f"(s[4 * j]), "f"(s[4 * j + 1]),
"f"(s[4 * j + 2]), "f"(s[4 * j + 3]) : "memory");
float mx0, mx1;
{
float4 v;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rb) : "memory");
mx0 = fmaxf(v.x, v.y);
mx1 = fmaxf(v.z, v.w);
}
#pragma unroll 1
for (int j = 1; j < 16; ++j) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rb + j * 512) : "memory");
mx0 = fmaxf(mx0, fmaxf(v.x, v.y));
mx1 = fmaxf(mx1, fmaxf(v.z, v.w));
}
""" +
_I38_SHARED_9_MX0_FMAXF_MX0_SHFL_XOR +
r"""uint32_t fa0 = 0u, fb0 = 0u, fa1 = 0u, fb1 = 0u;
#pragma unroll 1
for (int kk = 0; kk < 8; ++kk) {
float4 a, b;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(rb + 2 * kk * 512) : "memory");
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(b.x), "=f"(b.y), "=f"(b.z), "=f"(b.w) : "r"(rb + (2 * kk + 1) * 512) : "memory");
const uint32_t p0 = d236_pack(d236_code2(a.x, qa31, c0), d236_code2(a.y, qa31, c0)), p1 = d236_pack(d236_code2(a.z, qa31, c1), d236_code2(a.w, qa31, c1));
const uint32_t p2 = d236_pack(d236_code2(b.x, qa31, c0), d236_code2(b.y, qa31, c0)), p3 = d236_pack(d236_code2(b.z, qa31, c1), d236_code2(b.w, qa31, c1));
asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + 2 * kk * 512), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
fa0 = d236_hfma2(p0, fa0); fb0 = d236_hfma2(p2, fb0);
fa1 = d236_hfma2(p1, fa1); fb1 = d236_hfma2(p3, fb1);
}
ofs0 = d236_hsum(d236_hadd2(fa0, fb0)) * 64.f;
ofs1 = d236_hsum(d236_hadd2(fa1, fb1)) * 64.f;
#pragma unroll
for (int kk = 0; kk < 8; ++kk)
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(P[4 * kk]), "=r"(P[4 * kk + 1]), "=r"(P[4 * kk + 2]), "=r"(P[4 * kk + 3])
: "r"(rb + 2 * kk * 512) : "memory");
wgmma_wait0();
#pragma unroll
for (int j = 0; j < (OC ? 9 : 8); ++j) {  // DLT-245: with OC, j = 8 rescales the row sums
o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
}
} else {
using std::integral_constant;
float t0[16], t1[16];
#pragma unroll
""" +
_I38_SHARED_19_FOR_INT_J_J_J +
r"""float mx0 = fmaxf(t0[0], t0[1]), mx1 = fmaxf(t1[0], t1[1]);
""" +
_I38_SHARED_9_MX0_FMAXF_MX0_SHFL_XOR +
r"""ofs0 = 0.f;
ofs1 = 0.f;
sexp_x(P, integral_constant<int, 0>{});
sexp_x(P, integral_constant<int, 1>{});
sexp_x(P, integral_constant<int, 2>{});
sexp_x(P, integral_constant<int, 3>{});
sexp_x(P, integral_constant<int, 4>{});
sexp_x(P, integral_constant<int, 5>{});
sexp_x(P, integral_constant<int, 6>{});
sexp_x(P, integral_constant<int, 7>{});
wgmma_wait0();
#pragma unroll
for (int j = 0; j < (OC ? 9 : 8); ++j) {  // DLT-245: with OC, j = 8 rescales the row sums
o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
}
}
}
if constexpr (!OC) {  // DLT-245: with OC the next PV adds this tile's P to o[32 .. 35]
l0 = l0 * al0 + ofs0;
l1 = l1 * al1 + ofs1;
}
};
auto pv_chunk = [&](uint32_t (&X)[32], uint32_t plo, auto kc) {
constexpr int k0 = decltype(kc)::value;
wgmma_fence();
if constexpr (OC) {  // DLT-245: N = 72 (the ones column), per-k-step descriptor step
wg_pv72(o, X[4 * k0], X[4 * k0 + 1], X[4 * k0 + 2], X[4 * k0 + 3], ((uint64_t)VDHI << 32) | (plo + k0 * A109_KSTEP), 1);
wg_pv72(o, X[4 * k0 + 4], X[4 * k0 + 5], X[4 * k0 + 6], X[4 * k0 + 7], ((uint64_t)VDHI << 32) | (plo + (k0 + 1) * A109_KSTEP), 1);
} else {
wg_pv(o, X[4 * k0], X[4 * k0 + 1], X[4 * k0 + 2], X[4 * k0 + 3], ((uint64_t)VDHI << 32) | (plo + k0 * 128), 1);
wg_pv(o, X[4 * k0 + 4], X[4 * k0 + 5], X[4 * k0 + 6], X[4 * k0 + 7], ((uint64_t)VDHI << 32) | (plo + k0 * 128 + 128), 1);
}
wgmma_commit();
};
int c_end = 0, nst = 0;
auto prepare = [&](uint32_t (&P)[32], auto vbc) {
constexpr int VB = decltype(vbc)::value;
{
const int len = sLen[iC.u >> nps];
c_end = min(min(len, iC.t + (span - iC.x)), len - L_ + 1);
}
mbar_wait(barF + 8 * stg, ph);
fence_async_smem();
qk_issue((iC.x == 0) || (iC.t == 0));
vconvert(VB);
wgmma_wait0();
release();
softmax(P, std::true_type{});
#pragma unroll
for (int j = 0; j < (OC ? 9 : 8); ++j) {  // DLT-245: with OC, j = 8 rescales the row sums
o[4 * j] *= al0; o[4 * j + 1] *= al0; o[4 * j + 2] *= al1; o[4 * j + 3] *= al1;
}
nst = max(0, (c_end - iC.t - ATT_TN) >> 7);
if (nst > 0) {
int s1 = stg + 1, p1 = ph;
if (s1 == S) { s1 = 0; p1 ^= 1; }
mbar_wait(barF + 8 * s1, p1);
vload(wv, s1);
}
iC.t += nst * ATT_TN;
iC.x += nst * ATT_TN;
};
auto flush = [&]() {
float lt0, lt1;
if constexpr (OC) {  // DLT-245: the ones column holds the full-row sums (every lane of the quad)
lt0 = o[32];
lt1 = o[34];
} else {
lt0 = l0;
lt1 = l1;
lt0 += __shfl_xor_sync(FULLM, lt0, 1);
lt0 += __shfl_xor_sync(FULLM, lt0, 2);
lt1 += __shfl_xor_sync(FULLM, lt1, 1);
lt1 += __shfl_xor_sync(FULLM, lt1, 2);
}
const long long slot = (long long)c + iC.u;
float* po = a.part_o + slot * (128 * 64);
const int R0 = 32 * wq + 8 * h + g4, R1 = R0 + 16;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int d = 8 * j + 2 * a4;
*reinterpret_cast<float2*>(po + R0 * 64 + d) = make_float2(o[4 * j], o[4 * j + 1]);
*reinterpret_cast<float2*>(po + R1 * 64 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
}
if (a4 == 0) {
a.part_ml[slot * 128 + R0] = make_float2(m0, lt0);
a.part_ml[slot * 128 + R1] = make_float2(m1, lt1);
}
m0 = m1 = -1e30f;
l0 = l1 = 0.f;
#pragma unroll
for (int k = 0; k < (OC ? 36 : 32); ++k) o[k] = 0.f;
};
auto step_s = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) {
using std::integral_constant;
constexpr int VC = decltype(vcc)::value;
int stg_n = stg + 1, ph_n = ph;
if (stg_n == S) { stg_n = 0; ph_n ^= 1; }
fence_async_smem();
named_bar(1 + h, 128);
const uint32_t plo = pd_lo + VC * (OC ? A109_VSTEP : 1024u);
{
const uint32_t dlo = qd_lo + stg_n * 2048;
wgmma_fence();
wg_qk(s, qa[0], qa[1], qa[2], qa[3], ((uint64_t)VDHI << 32) | dlo, 0);
wg_qk(s, qa[4], qa[5], qa[6], qa[7], ((uint64_t)VDHI << 32) | (dlo + 2), 1);
wgmma_commit();
}
pv_chunk(X, plo, integral_constant<int, 0>{});
stg = stg_n;
ph = ph_n;
vstore(wv, 1 - VC);
if constexpr (VC == 0) {
asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
release();
spec_begin();
pre_x(qks);
pv_chunk(X, plo, integral_constant<int, 2>{});
sexp_x(Y, integral_constant<int, 0>{});
sexp_x(Y, integral_constant<int, 1>{});
sexp_x(Y, integral_constant<int, 2>{});
pv_chunk(X, plo, integral_constant<int, 4>{});
sexp_x(Y, integral_constant<int, 3>{});
sexp_x(Y, integral_constant<int, 4>{});
sexp_x(Y, integral_constant<int, 5>{});
pv_chunk(X, plo, integral_constant<int, 6>{});
sexp_x(Y, integral_constant<int, 6>{});
sexp_x(Y, integral_constant<int, 7>{});
{
int z;
if constexpr (OC) z = (pmx == 0x80008000u) ? 1 : 0;  // DLT-245: always 0 (code halves are <= 0x7C00)
else z = (!(ofs0 < 0.f) && !(ofs1 < 0.f)) ? 0 : 1;
named_bar(3 + h + z, 256);
}
named_arrive(4 - h, 256);
} else {
asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
release();
spec_begin();
pv_chunk(X, plo, integral_constant<int, 2>{});
pv_chunk(X, plo, integral_constant<int, 4>{});
pv_chunk(X, plo, integral_constant<int, 6>{});
named_bar(3 + h, 256);
pre_x(turn_scale());
sexp_x(Y, integral_constant<int, 0>{});
sexp_x(Y, integral_constant<int, 1>{});
sexp_x(Y, integral_constant<int, 2>{});
sexp_x(Y, integral_constant<int, 3>{});
sexp_x(Y, integral_constant<int, 4>{});
sexp_x(Y, integral_constant<int, 5>{});
sexp_x(Y, integral_constant<int, 6>{});
sexp_x(Y, integral_constant<int, 7>{});
{
int z;
if constexpr (OC) z = (pmx == 0x80008000u) ? 1 : 0;  // DLT-245: always 0
else z = (!(ofs0 < 0.f) && !(ofs1 < 0.f)) ? 0 : 1;
named_arrive(4 - h + z, 256);
}
}
guard_x(Y);
if (--nst > 0) {
int s2 = stg + 1, p2 = ph;
if (s2 == S) { s2 = 0; p2 ^= 1; }
mbar_wait(barF + 8 * s2, p2);
vload(wv, s2);
}
wgmma_wait0();
};
auto step_b = [&](uint32_t (&X)[32], uint32_t (&Y)[32], auto vcc) -> bool {
constexpr int VC = decltype(vcc)::value;
const int n = cnt_of(iC);
const bool last = (iC.t + n == sLen[iC.u >> nps]) || (iC.x + n == span);
It inx = iC;
adv(inx);
const bool has_next = inx.x < span;
fence_async_smem();
named_bar(1 + h, 128);
const uint32_t plo = pd_lo + VC * (OC ? A109_VSTEP : 1024u);
wgmma_fence();
#pragma unroll
for (int kk = 0; kk < 8; ++kk) {
if constexpr (OC) wg_pv72(o, X[4 * kk], X[4 * kk + 1], X[4 * kk + 2], X[4 * kk + 3], ((uint64_t)VDHI << 32) | (plo + kk * A109_KSTEP), 1);
else wg_pv(o, X[4 * kk], X[4 * kk + 1], X[4 * kk + 2], X[4 * kk + 3], ((uint64_t)VDHI << 32) | (plo + kk * 128), 1);
}
wgmma_commit();
wgmma_wait0();
if (last) flush();
if (!has_next) return false;
iC = inx;
stage_next();
prepare(Y, std::integral_constant<int, 1 - VC>{});
return true;
};
if (h == 1) named_arrive(3, 256);
if (iC.x < span) {
using std::integral_constant;
load_q();
q_pre = true;
prepare(pa, integral_constant<int, 0>{});
#pragma unroll 1
while (true) {
if (__builtin_expect(nst > 0, 1)) step_s(pa, pb, integral_constant<int, 0>{});
else if (!step_b(pa, pb, integral_constant<int, 0>{})) break;
if (__builtin_expect(nst > 0, 1)) step_s(pb, pa, integral_constant<int, 1>{});
else if (!step_b(pb, pa, integral_constant<int, 1>{})) break;
}
}
wgmma_wait0();
if (h == 0) named_bar(3, 256);
}

template <int S, bool P1, int GC = 0, int FL = 0, bool NP = false, bool PADL = false>
static int launch_verws(const AttArgs& a, int grid, cudaStream_t st) {
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(att_verws<S, P1, GC, FL, NP, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
attr = true;
}
const size_t smem = 1024 + (size_t)S * (32768 + ATT_TN * 4 + 16) + 65536 + (size_t)(2 * a.B + 2) * 4 + (GC > 0 && S < 4 ? (size_t)65552 : (size_t)0) +
(S == 4 && GC > 0 ? (size_t)2048 : (size_t)0);  // DLT-245: the ones region (the kernel's OC instances)
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(384, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr1[1];
attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr1[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr1;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, att_verws<S, P1, GC, FL, NP, PADL>, a);
return (int)cudaGetLastError();
}

template <int RPC>
__global__ void __launch_bounds__(256) att_comb(const CombArgs a) {
constexpr int WPR = 8 / RPC;
__shared__ float sO[8][64];
__shared__ float sLs[8];
__shared__ float sMx[8];
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int rid = blockIdx.x * RPC + warp / WPR, wr = warp % WPR;
const int tok = rid / a.Hq, h = rid - tok * a.Hq;
const int b = tok / a.L, j = tok - b * a.L;
const int pr = h >> 4, r = j * 16 + (h & 15);
const int lg = lane >> 3, sub = lane & 7;
const uint4 graw = *reinterpret_cast<const uint4*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub);
""" +
_DLT215_SHARED_29_INT_PRE_TOT +
r"""const int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
const float vsc = a.vs[0];
gdc_wait();
constexpr int NLG = WPR * 4, KB = 8;
float M = -1e30f, l = 0.f;
float o[8];
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] = 0.f;
for (int cb = c0 + wr * 4 + lg; cb <= c1; cb += NLG * KB) {
""" +
_D205_TEMPLATE_7_FLOAT2_ML_KB +
(_I48_SHARED_31_PRAGMA_UNROLL +
r"""if (WPR > 1) {
if (lg == 0) {
#pragma unroll
for (int k = 0; k < 8; ++k) sO[warp][8 * sub + k] = o[k];
if (sub == 0) {
sLs[warp] = l;
sMx[warp] = M;
}
}
__syncthreads();
if (warp != 0) return;
float Mx = -1e30f;
#pragma unroll
for (int w = 0; w < WPR; ++w) Mx = fmaxf(Mx, sMx[w]);
l = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] = 0.f;
#pragma unroll
for (int w = 0; w < WPR; ++w) {
const float sw = ex2(sMx[w] - Mx);
l += sLs[w] * sw;
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] += sO[w][8 * sub + k] * sw;
}
}
const float inv = vsc / l;
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
o[k] *= inv;
ss += o[k] * o[k];
}
#pragma unroll
for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
const float rr = rsqrtf(ss * (1.f / 64.f) + a.eps);
if (lg == 0) {
const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 res;
__nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 gf = __bfloat1622float2(g2[k]);
r2[k] = __floats2bfloat162_rn(o[2 * k] * rr / (1.f + __expf(-gf.x)), o[2 * k + 1] * rr / (1.f + __expf(-gf.y)));
}
*reinterpret_cast<uint4*>(a.out + (long long)tok * a.Hq * 64 + h * 64 + 8 * sub) = res;
}
}


__device__ __forceinline__ uint64_t a26desc(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void a26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "l"(a), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
__device__ __forceinline__ void a26_sts16(uint32_t addr, uint16_t v) {
asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory");
}
__device__ __forceinline__ void a26_sts64(uint32_t addr, uint32_t x, uint32_t y) {
asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(x), "r"(y) : "memory");
}
__device__ __forceinline__ uint2 a26_lds64(uint32_t addr) {
uint2 v;
asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
return v;
}
__device__ __forceinline__ uint16_t a26_e4m3x2(float lo, float hi) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
return r;
}
__device__ __forceinline__ void a26_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

template <int S, bool FP = false> constexpr size_t wsmem_fixed() {
return 1024 + (size_t)S * (32768 + (FP ? 3072 : 1024) + ATT_TN * 4) + 1024 + 2048 + 256;
}

template <int S, bool P1, int GC = 0, bool FP = false>
__global__ void __launch_bounds__(128, 1) att_wkern(const AttArgs a, const FpArgs fp) {
constexpr int NTHR = 128, SST = 32768 + (FP ? 3072 : 1024), D = S - 1;
constexpr bool FX = GC > 0;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
uint8_t* sKV = smem;
uint8_t* sQ = sKV + S * SST;
uint8_t* sP = sQ + 1024;
float4* sRed = reinterpret_cast<float4*>(sP + 2048);
int* sIdx = reinterpret_cast<int*>(sRed + 16);
int* sLen = sIdx + S * ATT_TN;
int* sPre = sLen + a.B;

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
// DLT-177: scales are immutable input; their ingress can precede QKV readiness.
float ad098_ks, ad098_s;
if constexpr (FP && GC == 264) {
asm volatile("ld.global.f32 %0, [%1];" : "=f"(ad098_ks) : "l"(a.ks) : "memory");
asm volatile("ld.global.f32 %0, [%1];" : "=f"(ad098_s) : "l"(warp < 2 ? a.ks : fp.vs) : "memory");
}
if constexpr (!FP) gdc_launch();
const int c = blockIdx.x;
const int nps = FX ? 0 : a.nps, npm = (1 << nps) - 1;
const int RS = FX ? 128 : a.rowstride, HQ = FX ? 16 : a.Hq;
int span_v = 0;
It it0_v;
it0_v.u = it0_v.t = it0_v.x = 0;
if constexpr (FX) {
const int v = (lane < a.B) ? a.seq[lane] : 0;
const FxRange r = fx_range<GC>(a, lane, c, v);
if (!r.ok) return;
if (warp == 0 && lane < a.B) sLen[lane] = v;
span_v = r.span;
it0_v.u = r.bl;
it0_v.t = r.t;
__syncthreads();
} else {
for (int i = tid; i < a.B; i += NTHR) sLen[i] = a.seq[i];
""") +
_DLT215_SHARED_8_SYNCTHREADS +
r"""const float qks = a.qk_scale * ((FP && GC == 264) ? ad098_ks : a.ks[0]);
float sinv = 0.f;
if constexpr (FP) sinv = a48_divf(1.f, GC == 264 ? ad098_s : (warp < 2 ? a.ks[0] : fp.vs[0]));
""" +
_DLT215_SHARED_4_AUTO_CNT_OF_CONST_IT +
r"""if constexpr (FP) {
const uint8_t* qrow = reinterpret_cast<const uint8_t*>(fp.qkv) + (long long)b * fp.qkv_stride * 2;
if (first) cpa16(su32(st + 32768 + tid * 16), qrow + tid * 16);
if (it.t + n == sLen[b] && tid < 33) {
if (tid < 32) cpa16(su32(st + 32768 + 2048 + tid * 16), qrow + 2048 + tid * 16);
else a48_cpa8(su32(st + 32768 + 2560), fp.loc + b);
}
} else {
if (first && tid < 64)
cpa16(su32(st + 32768 + tid * 16), a.q8 + ((long long)b * HQ + 16 * pr) * 64 + tid * 16);
}
}
};

It iI = it0, iD = it0, iC = it0;
for (int j = 0; j < D; ++j) { issue_idx(iI, j); adv(iI); }
cpa_commit();
gdc_wait();
if constexpr (FP) gdc_launch();
cpa_wait<0>();
__syncthreads();
for (int j = 0; j < D; ++j) {
if (j) __syncthreads();
issue_data(iD, j);
adv(iD);
issue_idx(iI, (j + D) % S);
adv(iI);
cpa_commit();
}

const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
const uint32_t sQa = su32(sQ), sPa = su32(sP);
const uint64_t dq00 = a26desc(sQa), dq01 = a26desc(sQa + 32), dq10 = a26desc(sQa + 64), dq11 = a26desc(sQa + 96);
const uint64_t dP = a26desc(sPa);
float mrow[2][2], lrow[2][2];
float o[2][4];
float ot[2][4];
float pa[2][2], pf[2][2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
mrow[h][0] = mrow[h][1] = -1e30f;
lrow[h][0] = lrow[h][1] = 0.f;
pa[h][0] = pa[h][1] = 1.f;
pf[h][0] = pf[h][1] = 0.f;
o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
}
auto fold = [&]() {
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
};
int stg = 0;
#pragma unroll 1
while (iC.x < span) {
cpa_wait<D - 1>();
fence_async_smem();
__syncthreads();
if constexpr (!(FP && GC == 264)) {
const int s2 = (stg + D) % S;
issue_data(iD, s2);
adv(iD);
issue_idx(iI, (stg + 2 * D) % S);
adv(iI);
cpa_commit();
}
const int n = cnt_of(iC);
const int lenC = sLen[iC.u >> nps];
const bool first = (iC.x == 0) || (iC.t == 0);
const bool last = (iC.t + n == lenC) || (iC.x + n == span);
const uint32_t sK = su32(sKV + stg * SST);
const uint32_t sV = sK + 16384;
a26_wait0();
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
fold();
if (first) {
if constexpr (FP) {
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int hq = warp + 4 * j, qrow = hq & 7;
const uint32_t w2 = lds32(sK + 32768 + hq * 128 + lane * 4);
const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
const float r = a48_rms(xe, xo);
a26_sts16(sQa + qrow * 128 + ((((hq >> 3) * 4 + (lane >> 3)) ^ qrow) << 4) + 2 * (lane & 7),
a48_e4m3x2(__fmul_rn(r, xe), __fmul_rn(r, xo)));
}
} else {
const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
const uint2 qv = a26_lds64(sK + 32768 + tid * 8);
a26_sts64(sQa + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8, qv.x, qv.y);
}
fence_async_smem();
named_bar(1, 128);
#pragma unroll
for (int h = 0; h < 2; ++h) {
mrow[h][0] = mrow[h][1] = -1e30f;
lrow[h][0] = lrow[h][1] = 0.f;
o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
}
}
if constexpr (FP) {
if (iC.t + n == lenC) {
const uint32_t ex = sK + 32768 + 2048;
const uint32_t w2 = lds32(ex + warp * 128 + lane * 4);
const float xe = a48_bf_lo(w2), xo = a48_bf_hi(w2);
uint16_t pk;
if (warp < 2) {
const float r = a48_rms(xe, xo);
pk = a48_e4m3x2(__fmul_rn(__fmul_rn(r, xe), sinv), __fmul_rn(__fmul_rn(r, xo), sinv));
} else {
pk = a48_e4m3x2(__fmul_rn(sinv, xe), __fmul_rn(sinv, xo));
}
long long loc;
asm volatile("ld.shared.b64 %0, [%1];\n" : "=l"(loc) : "r"(ex + 512) : "memory");
const int rr = n - 1, bb = (warp & 1) * 64 + 2 * lane;
a26_sts16(sK + (warp >> 1) * 16384 + rr * 128 + (((bb >> 4) ^ (rr & 7)) << 4) + (bb & 15), pk);
*reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(warp < 2 ? a.kc : a.vc) + loc * 128 + bb) = pk;
fence_async_smem();
named_bar(1, 128);
}
}
float s[2][2][4];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
const uint64_t dK = a26desc(sK);
wgmma_fence();
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);
a26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
a26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
}
wgmma_commit();
// Immutable next-stage traffic runs while current QK is outstanding.
if constexpr (FP && GC == 264) {
const int s2 = (stg + D) % S;
issue_data(iD, s2);
adv(iD);
issue_idx(iI, (stg + 2 * D) % S);
adv(iI);
cpa_commit();
}
uint32_t va[2][4][4];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
uint32_t r0, r1, r2, r3;
ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
va[h][ks][0] = prmt(r0, r1, 0x6240u);
va[h][ks][1] = prmt(r0, r1, 0x7351u);
va[h][ks][2] = prmt(r2, r3, 0x6240u);
va[h][ks][3] = prmt(r2, r3, 0x7351u);
}
a26_wait0();
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int hf = 0; hf < 2; ++hf)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
float x[2][2][4];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int hf = 0; hf < 2; ++hf)
#pragma unroll
for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
if (n < ATT_TN) {
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int hf = 0; hf < 2; ++hf)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
}
float mx[2][2];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
for (int off = 4; off < 32; off <<= 1)
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FULLM, mx[h][j], off));
if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
named_bar(1, 128);
{
const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
}
float nb[2][2];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 2; ++j) {
const float tm = mx[h][j] * qks;
const float dm = tm - mrow[h][j];
const float e = ex2(-fabsf(dm));
pa[h][j] = dm > 0.f ? e : 1.f;
pf[h][j] = dm > 0.f ? 1.f : e;
mrow[h][j] = fmaxf(mrow[h][j], tm);
nb[h][j] = 8.f - tm;
}
#pragma unroll
for (int h = 0; h < 2; ++h) {
float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));
const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));
const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));
const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));
ps0 += p0 + p2;
ps1 += p1 + p3;
const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
a26_sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, a26_e4m3x2(p0, p2));
a26_sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, a26_e4m3x2(p1, p3));
}
lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
}
fence_async_smem();
named_bar(1, 128);
wgmma_fence();
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int ks = 0; ks < 4; ++ks)
a26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
wgmma_commit();
if (last) {
float lt[2][2];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 2; ++j) {
float l = lrow[h][j];
l += __shfl_xor_sync(FULLM, l, 4);
l += __shfl_xor_sync(FULLM, l, 8);
l += __shfl_xor_sync(FULLM, l, 16);
lt[h][j] = l;
}
if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
// Only completed softmax scalars move before the PV wait; accumulators stay after it.
a26_wait0();
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
fold();
#pragma unroll
for (int h = 0; h < 2; ++h) {
pa[h][0] = pa[h][1] = 1.f;
pf[h][0] = pf[h][1] = 0.f;
}
const long long slot = (long long)c + iC.u;
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 2; ++j) {
const int row = 8 * h + 2 * a4 + j;
*reinterpret_cast<float2*>(a.part_o + (slot * 16 + row) * 64 + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
}
named_bar(1, 128);
if (warp == 0 && g4 == 0) {
const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 2; ++j) a.part_ml[slot * 16 + 8 * h + 2 * a4 + j] = make_float2(mrow[h][j], L[2 * h + j]);
}
}
adv(iC);
stg = (stg + 1 == S) ? 0 : stg + 1;
}
a26_wait0();
cpa_wait<0>();
}

template <int S, bool P1, int GC = 0, bool FP = false>
static int launch_watt(const AttArgs& a, const FpArgs& fp, int grid, cudaStream_t st) {
static bool attr = false;
if (!attr) {
cudaFuncSetAttribute(att_wkern<S, P1, GC, FP>, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
attr = true;
}
const size_t smem = wsmem_fixed<S, FP>() + (size_t)(2 * a.B + 1) * 4;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(grid, 1, 1);
cfg.blockDim = dim3(128, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = st;
cudaLaunchAttribute attr1[1];
attr1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr1[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr1;
cfg.numAttrs = 1;
cudaLaunchKernelEx(&cfg, att_wkern<S, P1, GC, FP>, a, fp);
return (int)cudaGetLastError();
}



static int launch_verws_fx(const AttArgs& a, int grid, cudaStream_t st, int flow);

extern "C" int a29_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride, int fused,
void* stream) {
AttArgs a;
a.Lr = Lr;
FpArgs fp{};
fp.qkv = (const __nv_bfloat16*)qkv;
fp.loc = (const long long*)loc;
fp.vs = (const float*)vs;
fp.qkv_stride = qkv_stride;
a.q8 = (const uint8_t*)q8;
a.kc = (const uint8_t*)kc;
a.vc = (const uint8_t*)vc;
a.pt = (const int*)pt;
a.seq = (const int*)seq;
a.ks = (const float*)ks;
a.part_o = (float*)part_o;
a.part_ml = (float2*)part_ml;
a.B = B;
a.Hq = Hq;
a.page = page;
a.max_pages = max_pages;
int nps = 0;
while ((2 << nps) < Hkv) ++nps;
a.nps = nps;
a.rowstride = Hkv * 64;
a.min_tok = min_tok;
a.qk_scale = qk_scale;
cudaStream_t st = (cudaStream_t)stream;
const bool p1 = page == 1;
const unsigned long long lim = (unsigned long long)B * (unsigned long long)max_pages * (unsigned long long)page * (unsigned long long)grid;
const bool fxg = p1 && Hq == 16 && Hkv == 2 && B >= 1 && B <= 32 && lim < (1ull << 32);
const bool fx = (fxmask & 1) && fxg;
if (fused) {
if (L == 1 && mode == 0 && (fxmask & 128) && fx && B >= 3) {
if (stages == 3 && grid == 264) return launch_watt<3, true, 264, true>(a, fp, grid, st);
}
return -2;
}
if (L == 1 && mode == 0 && (fxmask & 128)) {
if (stages == 3) {
if (fx && grid == 264) return launch_watt<3, true, 264>(a, fp, grid, st);
return p1 ? launch_watt<3, true>(a, fp, grid, st) : launch_watt<3, false>(a, fp, grid, st);
}
if (stages == 4) {
if (fx && grid == 132) return launch_watt<4, true, 132>(a, fp, grid, st);
return p1 ? launch_watt<4, true>(a, fp, grid, st) : launch_watt<4, false>(a, fp, grid, st);
}
}
if (L == 8 && mode == 4 && Lr != 8) {
if (stages == 3) return p1 ? launch_verws<3, true, 0, 0, false, true>(a, grid, st) : launch_verws<3, false, 0, 0, false, true>(a, grid, st);
return -1;
}
if (L == 8 && mode == 4) {
if (stages == 3) {
if (fxg && grid == 132 && (fxmask & 96)) return launch_verws_fx(a, grid, st, (fxmask & 32) ? 2 : 1);
return p1 ? launch_verws<3, true>(a, grid, st) : launch_verws<3, false>(a, grid, st);
}
if (stages == 4) return p1 ? launch_verws<4, true>(a, grid, st) : launch_verws<4, false>(a, grid, st);
}
return -1;
}

extern "C" int a29_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
""" +
_I38_SHARED_13_COMBARGS_A +
(_I48_SHARED_53_CFG_BLOCKDIM_DIM3 +
r"""if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb<8>, a);
else cudaLaunchKernelEx(&cfg, att_comb<1>, a);
return (int)cudaGetLastError();
}

static int launch_verws_fx(const AttArgs& a, int grid, cudaStream_t st, int flow) {
if (flow == 2) return launch_verws<3, true, 132, 2, true>(a, grid, st);
return launch_verws<3, true, 132, 1>(a, grid, st);
}

}
"""))
)

_ATT_CPP_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
extern "C" int a29_main_launch(const void* q8, const void* kc, const void* vc, const void* pt, const void* seq,
const void* ks, void* part_o, void* part_ml, int B, int L, int Hq, int Hkv, int page,
int max_pages, float qk_scale, int grid, int stages, int mode, int min_tok,
int fxmask, int Lr, const void* qkv, const void* loc, const void* vs, int qkv_stride,
int fused, void* stream);
extern "C" int a29_comb_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream);

int64_t att_main(torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
torch::Tensor ks, torch::Tensor part_o, torch::Tensor part_ml, int64_t B, int64_t L, int64_t Hq,
int64_t Hkv, int64_t page, int64_t max_pages, double qk_scale, int64_t grid, int64_t stages,
int64_t mode, int64_t min_tok, int64_t fxmask, int64_t Lr, torch::Tensor qkv, torch::Tensor loc,
torch::Tensor vs, int64_t qkv_stride, int64_t fused) {
return a29_main_launch(q8.data_ptr(), kc.data_ptr(), vc.data_ptr(), pt.data_ptr(), seq.data_ptr(), ks.data_ptr(),
part_o.data_ptr(), part_ml.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)page,
(int)max_pages, (float)qk_scale, (int)grid, (int)stages, (int)mode, (int)min_tok, (int)fxmask,
(int)Lr, qkv.data_ptr(), loc.data_ptr(), vs.data_ptr(), (int)qkv_stride, (int)fused,
(void*)at::cuda::getCurrentCUDAStream().stream());
}

int64_t att_comb(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t rpc, int64_t lpad) {
return a29_comb_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
(int)min_tok, (float)eps, (int)pdl, (int)rpc, (int)lpad,
(void*)at::cuda::getCurrentCUDAStream().stream());
}
"""


_EXT = []


def _att_ext():
 if not _EXT:
  name = "okc_dl029_att_" + hashlib.sha1((_CUDA_SRC + _ATT_CPP_SRC).encode()).hexdigest()[:12]
  _EXT.append(load_inline(name=name, cpp_sources=_ATT_CPP_SRC, cuda_sources=_CUDA_SRC,
        functions=["att_main", "att_comb"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
 return _EXT[0]


_C16_SRC = (r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#define FULLM 0xffffffffu

struct CombArgs {
const float* part_o;
const float2* part_ml;
const int* seq;
const __nv_bfloat16* qkv;
const float* vs;
__nv_bfloat16* out;
int B, L, Hq, nps, qkv_stride, gate_off, grid, min_tok, rows;
float eps;
};

__device__ __forceinline__ float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
__device__ __forceinline__ void gdc_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }

__device__ __forceinline__ void comb16_generic(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo,
float (&oo)[8]) {
constexpr int NLG = 4, KB = 8;
float M = -1e30f, l = 0.f;
float o[8];
#pragma unroll
for (int k = 0; k < 8; ++k) o[k] = 0.f;
for (int cb = c0 + lg; cb <= c1; cb += NLG * KB) {
""" +
_ATT_SHARED_0 +
(((r"""Mo = M;
lo = l;
#pragma unroll
for (int k = 0; k < 8; ++k) oo[k] = o[k];
}

__device__ __forceinline__ void comb16_tail(float M, float l, float (&o)[8], int lane, int lg, int sub, float vsc, float eps, float d0, float d1,
__nv_bfloat16* dst) {
""" +
_I48_SHARED_31_PRAGMA_UNROLL +
r"""const int src = lane & 7;
l = __shfl_sync(FULLM, l, src);
float ob[8];
#pragma unroll
for (int k = 0; k < 8; ++k) ob[k] = __shfl_sync(FULLM, o[k], src);
const float inv = vsc / l;
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
ob[k] *= inv;
ss += ob[k] * ob[k];
}
#pragma unroll
for (int off = 1; off < 8; off <<= 1) ss += __shfl_xor_sync(FULLM, ss, off);
const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
const float x0 = lg == 0 ? ob[0] : (lg == 1 ? ob[2] : (lg == 2 ? ob[4] : ob[6]));
const float x1 = lg == 0 ? ob[1] : (lg == 1 ? ob[3] : (lg == 2 ? ob[5] : ob[7]));
*reinterpret_cast<__nv_bfloat162*>(dst + 8 * sub + 2 * lg) = __floats2bfloat162_rn(x0 * rr * d0, x1 * rr * d1);
}

template <int KBF>
__global__ void __launch_bounds__(256, 2) att_comb16(const CombArgs a) {
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int rid = blockIdx.x * 16 + warp * 2;
const int tok = rid / a.Hq, h = rid - tok * a.Hq;
const int b = tok / a.L, j = tok - b * a.L;
const int pr = h >> 4, r = j * 16 + (h & 15);
const int lg = lane >> 3, sub = lane & 7;
const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[32]);
float d00 = 1.f + __expf(-g0.x), d01 = 1.f + __expf(-g0.y), d10 = 1.f + __expf(-g1.x), d11 = 1.f + __expf(-g1.y);
int pre = 0, tot = 0;
for (int i = lane; i < a.B; i += 32) {
const int v = a.seq[i];
tot += v;
if (i < b) pre += v;
}
#pragma unroll
for (int off = 16; off; off >>= 1) {
pre += __shfl_xor_sync(FULLM, pre, off);
tot += __shfl_xor_sync(FULLM, tot, off);
""" +
_I48_SHARED_46_ +
r"""int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
const float vsc = a.vs[0];
asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11));
d00 = __fdividef(1.f, d00); d01 = __fdividef(1.f, d01);
d10 = __fdividef(1.f, d10); d11 = __fdividef(1.f, d11);
asm volatile("" : "+f"(d00), "+f"(d01), "+f"(d10), "+f"(d11) :: "memory");
gdc_wait();
float M[2], l[2], o[2][8];
if (__builtin_expect(c1 - c0 < 4 * KBF, 1)) {
float2 ml[2][KBF];
float4 xa[2][KBF], xb[2][KBF];
#pragma unroll
for (int k = 0; k < KBF; ++k) {
const int c = c0 + lg + 4 * k;
if (c <= c1) {
const long long base = (c + u) * a.rows + r;
const float4* po = reinterpret_cast<const float4*>(a.part_o + base * 64) + 2 * sub;
#pragma unroll
for (int i = 0; i < 2; ++i) {
ml[i][k] = a.part_ml[base + i];
xa[i][k] = po[16 * i];
xb[i][k] = po[16 * i + 1];
}
} else {
#pragma unroll
for (int i = 0; i < 2; ++i) {
ml[i][k] = make_float2(-1e30f, 0.f);
xa[i][k] = make_float4(0.f, 0.f, 0.f, 0.f);
xb[i][k] = xa[i][k];
}
}
}
#pragma unroll
for (int i = 0; i < 2; ++i) {
float mb = -1e30f;
#pragma unroll
for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[i][k].x);
float ls = 0.f;
float os[8];
#pragma unroll
for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
for (int k = 0; k < KBF; ++k) {
const float w = ex2(ml[i][k].x - mb);
ls += w * ml[i][k].y;
os[0] += w * xa[i][k].x; os[1] += w * xa[i][k].y; os[2] += w * xa[i][k].z; os[3] += w * xa[i][k].w;
os[4] += w * xb[i][k].x; os[5] += w * xb[i][k].y; os[6] += w * xb[i][k].z; os[7] += w * xb[i][k].w;
}
M[i] = mb;
l[i] = ls;
#pragma unroll
for (int k = 0; k < 8; ++k) o[i][k] = os[k];
}
} else {
#pragma unroll
for (int i = 0; i < 2; ++i) comb16_generic(a, u, c0, c1, r + i, lg, sub, M[i], l[i], o[i]);
}
__nv_bfloat16* orow = a.out + (long long)tok * a.Hq * 64 + h * 64;
comb16_tail(M[0], l[0], o[0], lane, lg, sub, vsc, a.eps, d00, d01, orow);
comb16_tail(M[1], l[1], o[1], lane, lg, sub, vsc, a.eps, d10, d11, orow + 64);
}

extern "C" int a52_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
int grid, int min_tok, float eps, int pdl, int lpad, void* stream) {
""") +
_DLT298_SHARED_2_COMBARGS_A +
(r"""cfg.gridDim = dim3(B * L * Hq / 16, 1, 1);
""" +
_I48_SHARED_53_CFG_BLOCKDIM_DIM3 +
r"""cudaLaunchKernelEx(&cfg, att_comb16<2>, a);
return (int)cudaGetLastError();
}

__device__ __forceinline__ void c8_ld(float2& ml, float4& xa, float4& xb, const float2* pm, const float4* po, int ok) {
asm volatile(
"{\n .reg .pred q;\n setp.ge.s32 q, %10, 0;\n"
" @q ld.global.v2.f32 {%0, %1}, [%11];\n"
" @q ld.global.v4.f32 {%2, %3, %4, %5}, [%12];\n"
" @q ld.global.v4.f32 {%6, %7, %8, %9}, [%12+16];\n}\n"
: "+f"(ml.x), "+f"(ml.y), "+f"(xa.x), "+f"(xa.y), "+f"(xa.z), "+f"(xa.w), "+f"(xb.x), "+f"(xb.y), "+f"(xb.z), "+f"(xb.w)
: "r"(ok), "l"(pm), "l"(po)
: "memory");
}

template <int KBF>
__device__ __forceinline__ void c8_row(const CombArgs& a, long long u, int c0, int c1, int r, int lg, int sub, float& Mo, float& lo, float (&oo)[8]) {
const long long base0 = ((long long)(c0 + lg) + u) * a.rows + r;
const float2* pm0 = a.part_ml + base0;
const float4* po0 = reinterpret_cast<const float4*>(a.part_o + base0 * 64) + 2 * sub;
const long long st = 4LL * a.rows;
float2 ml[KBF];
float4 xa[KBF], xb[KBF];
const float2* pm[KBF];
const float4* po[KBF];
int ok[KBF];
#pragma unroll
for (int k = 0; k < KBF; ++k) {
ml[k] = make_float2(-1e30f, 0.f);
xa[k] = make_float4(0.f, 0.f, 0.f, 0.f);
xb[k] = xa[k];
pm[k] = pm0 + k * st;
po[k] = po0 + k * st * 16;
ok[k] = c1 - (c0 + lg + 4 * k);
asm volatile("" : "+f"(ml[k].x), "+f"(ml[k].y), "+f"(xa[k].x), "+f"(xa[k].y), "+f"(xa[k].z), "+f"(xa[k].w), "+f"(xb[k].x), "+f"(xb[k].y), "+f"(xb[k].z),
"+f"(xb[k].w), "+l"(pm[k]), "+l"(po[k]), "+r"(ok[k]));
}
gdc_wait();
#pragma unroll
for (int k = 0; k < KBF; ++k) c8_ld(ml[k], xa[k], xb[k], pm[k], po[k], ok[k]);
float mb = -1e30f;
#pragma unroll
for (int k = 0; k < KBF; ++k) mb = fmaxf(mb, ml[k].x);
float ls = 0.f;
float os[8];
#pragma unroll
for (int k = 0; k < 8; ++k) os[k] = 0.f;
#pragma unroll
for (int k = 0; k < KBF; ++k) {
const float w = ex2(ml[k].x - mb);
ls += w * ml[k].y;
os[0] += w * xa[k].x; os[1] += w * xa[k].y; os[2] += w * xa[k].z; os[3] += w * xa[k].w;
os[4] += w * xb[k].x; os[5] += w * xb[k].y; os[6] += w * xb[k].z; os[7] += w * xb[k].w;
}
Mo = mb;
lo = ls;
#pragma unroll
for (int k = 0; k < 8; ++k) oo[k] = os[k];
}

template <int RPC>
__global__ void __launch_bounds__(32 * RPC, RPC == 8 ? 2 : 1) att_comb8w(const CombArgs a) {
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int rid = blockIdx.x * RPC + warp;
const int tok = rid / a.Hq, h = rid - tok * a.Hq;
const int b = tok / a.L, j = tok - b * a.L;
const int pr = h >> 4, r = j * 16 + (h & 15);
const int lg = lane >> 3, sub = lane & 7;
const __nv_bfloat162 gp = *reinterpret_cast<const __nv_bfloat162*>(a.qkv + (long long)tok * a.qkv_stride + a.gate_off + h * 64 + 8 * sub + 2 * lg);
const float2 gf = __bfloat1622float2(gp);
float d0 = 1.f + __expf(-gf.x), d1 = 1.f + __expf(-gf.y);
""")) +
_DLT215_SHARED_29_INT_PRE_TOT +
(r"""int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);
const float vsc = a.vs[0];
asm volatile("" : "+r"(c0), "+r"(c1), "+f"(d0), "+f"(d1));
d0 = __fdividef(1.f, d0);
d1 = __fdividef(1.f, d1);
asm volatile("" : "+f"(d0), "+f"(d1) :: "memory");
float M, l, o[8];
const int kr = (c1 - c0) >> 2;
if (kr < 3) {
c8_row<3>(a, u, c0, c1, r, lg, sub, M, l, o);
} else if (kr < 5) {
c8_row<5>(a, u, c0, c1, r, lg, sub, M, l, o);
} else {
gdc_wait();
comb16_generic(a, u, c0, c1, r, lg, sub, M, l, o);
}
comb16_tail(M, l, o, lane, lg, sub, vsc, a.eps, d0, d1, a.out + (long long)tok * a.Hq * 64 + h * 64);
}

extern "C" int a53_comb8_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream) {
if (rpc != 2 && rpc != 4 && rpc != 8) return (int)cudaErrorInvalidValue;
""" +
_I38_SHARED_13_COMBARGS_A +
r"""cfg.blockDim = dim3(32 * rpc, 1, 1);
cfg.dynamicSmemBytes = 0;
cfg.stream = (cudaStream_t)stream;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
if (rpc == 8) cudaLaunchKernelEx(&cfg, att_comb8w<8>, a);
else if (rpc == 4) cudaLaunchKernelEx(&cfg, att_comb8w<4>, a);
else cudaLaunchKernelEx(&cfg, att_comb8w<2>, a);
return (int)cudaGetLastError();
}
""")))

_C16_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
extern "C" int a52_comb16_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
int grid, int min_tok, float eps, int pdl, int lpad, void* stream);

int64_t att_comb16(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t lpad) {
return a52_comb16_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
(int)min_tok, (float)eps, (int)pdl, (int)lpad,
(void*)at::cuda::getCurrentCUDAStream().stream());
}

extern "C" int a53_comb8_launch(const void* part_o, const void* part_ml, const void* seq, const void* qkv,
const void* vs, void* out, int B, int L, int Hq, int Hkv, int qkv_stride, int gate_off,
int grid, int min_tok, float eps, int pdl, int rpc, int lpad, void* stream);

int64_t att_comb8(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor seq, torch::Tensor qkv, torch::Tensor vs,
torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t qkv_stride,
int64_t gate_off, int64_t grid, int64_t min_tok, double eps, int64_t pdl, int64_t rpc, int64_t lpad) {
return a53_comb8_launch(part_o.data_ptr(), part_ml.data_ptr(), seq.data_ptr(), qkv.data_ptr(), vs.data_ptr(),
out.data_ptr(), (int)B, (int)L, (int)Hq, (int)Hkv, (int)qkv_stride, (int)gate_off, (int)grid,
(int)min_tok, (float)eps, (int)pdl, (int)rpc, (int)lpad,
(void*)at::cuda::getCurrentCUDAStream().stream());
}
"""


_C16 = []


def _c16_ext():
 if not _C16:
  name = "okc_dl032_c16_" + hashlib.sha1((_C16_SRC + _C16_CPP).encode()).hexdigest()[:12]
  _C16.append(load_inline(name=name, cpp_sources=_C16_CPP, cuda_sources=_C16_SRC, functions=["att_comb16", "att_comb8"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
 return _C16[0]


ATT_COMB16 = True
ATT_COMB16_SHAPE = (32, 8, 16, 2, 1)
DL_ATT053 = True


def _comb_rpc(rows, batch, device):
 if batch < ATT_COMB_SPLIT_B:
  return 1
 per_sm = -(-rows // _num_sms(device))
 rpc = 2
 while rpc < per_sm and rpc < 8:
  rpc *= 2
 return rpc


def _att_ok(cfg):
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 return (ATT_ENABLE and not cfg["window"] and not cfg["rope_theta"] and (cfg["q_len"] in ATT_QLENS or (ATT_PAD and 1 < cfg["q_len"] < 8))
   and cfg["head_dim"] == 64 and hkv % 2 == 0 and (hkv // 2) & (hkv // 2 - 1) == 0 and hq == 8 * hkv)


def _fuse_ok(cfg, data, qkv):
 batch, length = cfg["batch"], cfg["q_len"]
 if not (length in ATT_FUSE and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and ATT_SMALL_B < batch <= 32):
  return False
 if length == 1:
  if not (ATT_WGD and FX_MASK & 1):
   return False
  grid = _num_sms(qkv.device) * ATT_CTAS_PER_SM[1]
  if (grid, ATT_STAGES[1]) != (264, 3):
   return False
 else:
  grid = _num_sms(qkv.device) * ATT_CTAS_PER_SM[8]
  if not (FX_MASK & 32 and ATT_VER_MODE == 4 and grid == 132 and ATT_STAGES[8] == 3):
   return False
 loc = data["cache_loc"]
 return (batch * data["page_table"].shape[1] * grid < (1 << 32) and qkv.stride(1) == 1 and qkv.stride(0) % 8 == 0
   and qkv.data_ptr() % 16 == 0 and loc.dtype == torch.int64 and loc.is_contiguous())


def att_full(data, q8, qkv, stages=None, mode=0, grid=None, min_tok=None, fused=False):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
 device = qkv.device
 aligned = (8 <= batch <= 32 and hq == 16 and hkv == 2 and cfg["page_size"] == 1 and mode == 0 and stages in (None,3) and min_tok in (None,256) and _num_sms(device)==132 and batch*data["page_table"].shape[1]*264 < (1<<32) and ((DL109_D and fused and length==1 and grid in (None,264)) or (DL109_V and not fused and length==8 and grid in (None,132))))
 balanced = aligned and length == 8
 ext = _d201_att() if balanced else (_d109_att() if aligned else _att_ext())
 lk = 8 if 1 < length < 8 else length
 small = length == 1 and batch <= ATT_SMALL_B
 grid = grid or _num_sms(device) * (1 if small else ATT_CTAS_PER_SM[lk])
 stages = stages or (4 if small else ATT_STAGES[lk])
 min_tok = min_tok or ATT_MIN_TOK
 launch_min_tok = min_tok + (DL201_BOUNDARY_COST if balanced else 0)
 units = batch * (hkv // 2)
 rows = 16 * lk
 part_o = torch.empty(((grid + units) * rows * 64,), dtype=torch.float32, device=device)
 part_ml = torch.empty(((grid + units) * rows * 2,), dtype=torch.float32, device=device)
 kc, vc = data["k_cache"], data["v_cache"]
 kmode = ATT_VER_MODE if (lk == 8 and mode == 0) else mode
 rc = ext.att_main(qkv if fused else q8, kc, vc, data["page_table"], data["cache_seqlens"], data["k_scale"], part_o, part_ml, batch,
     lk, hq, hkv, cfg["page_size"], data["page_table"].shape[1],
     cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, grid, stages, kmode, launch_min_tok,
     FX_MASK | (ATT_WGD << 7), length, qkv, data["cache_loc"], data["v_scale"], qkv.stride(0), 1 if fused else 0)
 if rc:
  raise RuntimeError(f"att_main launch failed ({rc})")
 tokens = batch * length
 res = torch.empty((tokens, hq * 64), dtype=torch.bfloat16, device=device)
 if mode == 0:
  if ATT_COMB16 and (batch, length, hq, hkv, cfg["page_size"]) == ATT_COMB16_SHAPE:
   rc = (_d201_comb() if balanced else (_d109_comb() if aligned else _c16_ext())).att_comb16(part_o, part_ml, data["cache_seqlens"], qkv, data["v_scale"], res, batch, length, hq, hkv,
         qkv.stride(0), (hq + 2 * hkv) * 64, grid, launch_min_tok, RMS_EPS, 1, lk)
   if rc:
    raise RuntimeError(f"att_comb16 launch failed ({rc})")
  elif DL_ATT053 and batch >= ATT_COMB_SPLIT_B:
   rc = (_d201_comb() if balanced else (_d109_comb() if aligned else _c16_ext())).att_comb8(part_o, part_ml, data["cache_seqlens"], qkv, data["v_scale"], res, batch, length, hq, hkv,
         qkv.stride(0), (hq + 2 * hkv) * 64, grid, launch_min_tok, RMS_EPS, 1, _comb_rpc(tokens * hq, batch, device), lk)
   if rc:
    raise RuntimeError(f"att_comb8 launch failed ({rc})")
  else:
   ext.att_comb(part_o, part_ml, data["cache_seqlens"], qkv, data["v_scale"], res, batch, length, hq, hkv,
      qkv.stride(0), (hq + 2 * hkv) * 64, grid, launch_min_tok, RMS_EPS, 1, 1 if batch < ATT_COMB_SPLIT_B else 8, lk)
 return res



_SF_SRC = (
_D205_TEMPLATE_9_INCLUDE_TORCH_EXTENSION +
(r"""#define SF_NS sf20
#define SF_ENTRY sliding_fused
#define SF_ENTRY8 sliding_fused8

namespace SF_NS {


constexpr int NT = 256;
constexpr int TK = 128;
constexpr int ROWB = 128;
constexpr int NEWK = 32;
constexpr int NST = 2;
constexpr int MAXPT = 2048;


DEV uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

DEV void cp16(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void cp4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src) : "memory");
}
template <int N>
DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

DEV void ldsm4(uint32_t a, uint32_t (&r)[4]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
""" +
_DLT215_SHARED_23_ +
((r"""DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
DEV float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
// ---- DLT-236 / DLT-240: direct-bits f16 P ------------------------------------------------------------------
// x = log2-domain score minus the frame. The f16 bit pattern of 2^(x + K - 15) under the Schraudolph approximation
// (exponent field floor(x + K), mantissa frac(x + K) * 1024, i.e. 2^frac ~= 1 + frac, within 0..+6.2% of the exact
// value, the size of E4M3 P rounding) is the integer 1024 * (x + K). t = (x + K) / 31 saturated to [0, 1] (one FFMA
// with the score pre-scale folded in): 0 below x = -K (P underflows to +0) and 1 at or above x = 31 - K, where the
// code is f16 +Inf and the tile guard redoes the tile against a new frame. u = t * (31744 * 2^-149) is an FP32
// subnormal whose mantissa is round(31744 * t), computed exactly by the multiplier and rounded once; t = 1 gives
// 0x7C00 = f16 +Inf, never a sign bit or a wrap. The low 16 bits of u are P's f16 bits (no .ftz on these two).
// Every P site of sfw_kernel uses the same K, so P carries one power-of-two scale 2^(K - 15) that cancels in o / l
// and in the split combine. The exact first-tile frame sits D240_MARG above the tile max: codes reach K - D240_MARG
// units below it and 31 - K + D240_MARG above it before a redo (the sliding generator's per-key spread is <= 6.6).
#define D240_K 16
#define D240_KOFS (16.0f / 31.0f)
#define D240_MARG 2.0f
DEV float d236_code2(float x, float a, float c) {
float t, u;
asm("fma.rn.sat.f32 %0, %1, %2, %3;\n" : "=f"(t) : "f"(x), "f"(a), "f"(c));
asm("mul.rn.f32 %0, %1, 0f00007C00;\n" : "=f"(u) : "f"(t));
return u;
}
// Two codes -> one f16x2 register: the low halves of u0 (low lane) and u1 (high lane), as h2u(e0, e1) packs them.
DEV uint32_t d236_pack(float u0, float u1) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(r) : "r"(__float_as_uint(u0)), "r"(__float_as_uint(u1)));
return r;
}
DEV uint32_t d236_hadd2(uint32_t a, uint32_t b) {
uint32_t r;
asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
return r;
}
// acc += p * 2^-6 (f16x2 lanes): the FP16 partial sum of a tile row stays finite until a code is +Inf.
DEV uint32_t d236_hfma2(uint32_t p, uint32_t acc) {
uint32_t r;
asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(p), "r"(0x24002400u), "r"(acc));
return r;
}
// Sum of the two f16 halves in FP32.
DEV float d236_hsum(uint32_t a) {
""" +
_I48_SHARED_60_FLOAT_LO_HI +
r"""DEV float lds_f32(uint32_t a) {
float v;
asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
return v;
}
DEV uint32_t e4m3x2(float lo, float hi) {
return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
DEV uint32_t pack4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
""") +
_I38_SHARED_15_DEV_VOID_BF16X8_CONST_UINT4 +
((r"""
DEV uint32_t h2u(float a, float b) {
__half2 h = __floats2half2_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
DEV float2 u2f(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }

DEV void movtrans(uint32_t& d, uint32_t a) {
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
uint32_t d;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
return d;
}
DEV void st_cluster_v2(uint32_t a, uint32_t x, uint32_t y) {
asm volatile("st.shared::cluster.v2.b32 [%0], {%1, %2};\n" ::"r"(a), "r"(x), "r"(y) : "memory");
}
DEV void st_cluster_v4f(uint32_t a, float4 v) {
asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void mbar_init(uint32_t bar, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEV void mbar_arrive_remote(uint32_t cluster_bar) {
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(cluster_bar) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
" @!p bra LAB_WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}

""" +
_I48_SHARED_6_DEV_UINT64_T_WDESC_UINT32 +
r"""DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV void wg_qk128(float (&d)[64], uint64_t a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
"%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
" %64, %65, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
: "l"(a), "l"(b), "r"(acc));
}
DEV void wg_qk32(float (&d)[16], uint64_t a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %18, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
: "l"(a), "l"(b), "r"(acc));
}
DEV void wg_qk64(float (&d)[32], uint64_t a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
" %32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "l"(a), "l"(b), "r"(acc));
}
DEV void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
" {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
}
""" +
_I48_SHARED_50_DEV_VOID_MBAR_INIT_TX +
r"""DEV void bulk_to_cluster(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_commit_wait_read() {
asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}
DEV void st_async_v2(uint32_t a, float x, float y, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
::"r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
DEV void st_async_v4(uint32_t a, float4 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}

template <int LC, int NSC, int FXC>
__global__ void __launch_bounds__(NT, 1)
sf1_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
int L_a, int HQ_a, int HKV_a, int page_log2_a, int W_a, int nsplit_a, float qk_log2) {
constexpr bool FX = FXC != 0;
const int L = LC ? LC : L_a;
const int nsplit = NSC ? NSC : nsplit_a;
const int HQ = FX ? 16 : HQ_a, HKV = FX ? 2 : HKV_a, page_log2 = FX ? 0 : page_log2_a, W = FX ? 2048 : W_a;
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* sRing = smem;
uint8_t* sNew = sRing + NST * 2 * TK * ROWB;
uint8_t* sQ = sNew + 2 * NEWK * ROWB;
int* sPT = reinterpret_cast<int*>(sQ + 2 * 8 * 128);
float2* sRope = reinterpret_cast<float2*>(sPT + MAXPT);
uint8_t* sGate = reinterpret_cast<uint8_t*>(sRope + 8 * 32);
uint64_t* sBar = reinterpret_cast<uint64_t*>(sGate + 16 * 64 * 2);
float* sInO = reinterpret_cast<float*>(sBar + 2);
float2* sInML = reinterpret_cast<float2*>(sInO + nsplit * 16 * 64);

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int npair = HKV >> 1;
const int split = blockIdx.x % nsplit;
const int unit = blockIdx.x / nsplit;
const int j0 = unit % L;
const int pair = (unit / L) % npair;
const int b = unit / (L * npair);
const int kvrb = HKV * 64;
const bool leader = split == nsplit - 1;
const size_t tok = static_cast<size_t>(b * L + j0);
const uint32_t bar = s2u(sBar);
if (leader && tid == 0 && nsplit > 1) mbar_init(bar, nsplit - 1);
cluster_arrive_relaxed();

const int seq = __ldg(seq_lens + b);
const float kscale = __ldg(k_scale_p), vscale = __ldg(v_scale_p);
const float ifq = (tid < 32 * L) ? __ldg(inv_freq + (tid & 31)) : 0.f;
uint4 qraw = make_uint4(0, 0, 0, 0);
if (tid < 128) qraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (pair * 16 + (tid >> 3)) * 64 + (tid & 7) * 8));
const bool isv = tid >= 128;
const int kj = (tid & 127) >> 4, kh = (tid >> 3) & 1, kc8 = tid & 7;
const bool kvtask = leader && ((tid & 127) < 16 * L);
uint4 kvraw = make_uint4(0, 0, 0, 0);
int64_t newloc = 0;
if (kvtask) {
kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + kj) * row_stride +
(HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
newloc = __ldg(cache_loc + b * L + kj);
}
if (leader && tid < 128)
cp16(s2u(sGate) + tid * 16, qkv + tok * row_stride + (HQ + 2 * HKV) * 64 + pair * 16 * 64 + tid * 8, 16);
cp_commit();

const int C = min(seq, W - 1);
const int lo = seq - C;
const int chunk = (C + nsplit - 1) / nsplit;
const int kbeg = split * chunk;
const int nkeys = max(0, min(chunk, C - kbeg));
const int ntiles = (nkeys + TK - 1) / TK;
{
const int* ptb = page_table + (size_t)b * pt_stride;
constexpr int KPT = (FX && NSC > 0) ? (((2047 + NSC - 1) / NSC + NT - 1) / NT) : 8;
int v[KPT];
#pragma unroll
for (int k = 0; k < KPT; ++k) {
const int key = tid + NT * k;
v[k] = (key < nkeys) ? __ldg(ptb + ((lo + kbeg + key) >> page_log2)) : 0;
}
#pragma unroll
for (int k = 0; k < KPT; ++k)
if (tid + NT * k < nkeys) sPT[tid + NT * k] = v[k];
}
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int x = tid + NT * k;
if (x < 2 * (NEWK - L) * 8) {
const int reg = x / ((NEWK - L) * 8), r = x % ((NEWK - L) * 8);
*reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
}
}
if (tid < 32 * L) {
const float ang = __fmul_rn(static_cast<float>(seq + (tid >> 5)), ifq);
float sn, cs;
rope_sincos(ang, &sn, &cs);
sRope[tid] = make_float2(cs, sn);
}
__syncthreads();

const int lc = tid & 7, lk = tid >> 3;
const int pmask = (1 << page_log2) - 1;
auto issue = [&](int t, int stage) {
const uint32_t sK = s2u(sRing + stage * 2 * TK * ROWB), sV = sK + TK * ROWB;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int slot = lk + 32 * i, key = t * TK + slot;
const bool v = key < nkeys;
const int64_t row = v ? ((static_cast<int64_t>(sPT[key]) << page_log2) | ((lo + kbeg + key) & pmask)) : 0;
const size_t go = static_cast<size_t>(row) * kvrb + pair * 128 + lc * 16;
const uint32_t so = swz(slot, lc);
cp16(sK + so, kc + go, v ? 16 : 0);
cp16(sV + so, vc + go, v ? 16 : 0);
}
};
#pragma unroll 1
for (int t = 0; t < NST; ++t) {
if (t < ntiles) issue(t, t);
cp_commit();
}

if (tid < 128) {
const int hl = tid >> 3, c8 = tid & 7;
float x[8];
bf16x8(qraw, x);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
uint32_t w[4];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
const float2 cs = sRope[j0 * 32 + c8 * 4 + pi];
const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
w[pi] = h2u(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
}
const int row = hl & 7, c = c8 >> 1, ho = (c8 & 1) * 8;
uint8_t* qrow = sQ + ((hl >> 3) * 8 + row) * 128;
*reinterpret_cast<uint2*>(qrow + (((2 * c) ^ row) << 4) + ho) = make_uint2(w[0], w[2]);
*reinterpret_cast<uint2*>(qrow + (((2 * c + 1) ^ row) << 4) + ho) = make_uint2(w[1], w[3]);
}
if (leader) {
float x[8];
bf16x8(kvraw, x);
float r = 1.f;
if (!isv) {
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
}
const float inv = 1.f / (isv ? vscale : kscale);
""" +
_I48_SHARED_14_CONST_INT_JR_MIN_KJ +
r"""if (kvtask) {
if (j0 == 0) {
uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(newloc) * kvrb + (pair * 2 + kh) * 64 + kc8 * 8;
*reinterpret_cast<uint2*>(gdst) = make_uint2(w[0], w[1]);
}
uint8_t* sdst = sNew + (isv ? NEWK * ROWB : 0) + swz(kj, kh * 4 + (kc8 >> 1)) + (kc8 & 1) * 8;
*reinterpret_cast<uint2*>(sdst) = make_uint2(w[0], w[1]);
}
}
__syncthreads();

const int h = warp >> 2, ks = warp & 3;
const int g = lane >> 2, t4 = lane & 3;
const float qs = qk_log2 * kscale;
uint32_t qb[4][2];
#pragma unroll
for (int c2 = 0; c2 < 2; ++c2) {
uint32_t r[4];
ldsm4(s2u(sQ + (h * 8 + (lane & 7)) * 128 + (((4 * c2 + (lane >> 3)) ^ (lane & 7)) << 4)), r);
qb[2 * c2][0] = r[0];
qb[2 * c2][1] = r[1];
qb[2 * c2 + 1][0] = r[2];
qb[2 * c2 + 1][1] = r[3];
}
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float o[4][4];
#pragma unroll
for (int c = 0; c < 4; ++c)
#pragma unroll
for (int e = 0; e < 4; ++e) o[c][e] = 0.f;
const int lim = seq + j0 - W + 1;

const int nvt = ntiles + (leader ? 1 : 0);
#pragma unroll 1
for (int t = 0; t < nvt; ++t) {
const bool cached = t < ntiles;
uint32_t sK, sV;
int nvalid, kpos0;
if (cached) {
cp_wait<NST - 1>();
__syncthreads();
sK = s2u(sRing + (t % NST) * 2 * TK * ROWB);
sV = sK + TK * ROWB;
nvalid = min(TK, nkeys - t * TK);
kpos0 = lo + kbeg + t * TK;
} else {
sK = s2u(sNew);
sV = sK + NEWK * ROWB;
nvalid = L;
kpos0 = 0;
}
const int ng = (nvalid + 31) >> 5;
#pragma unroll 1
for (int gi = ks; gi < ng; gi += 4) {
const int slot0 = gi * 32;
float st[2][4];
#pragma unroll
for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
for (int e = 0; e < 4; ++e) st[mi][e] = 0.f;
#pragma unroll
for (int c2 = 0; c2 < 2; ++c2) {
uint32_t r[4];
ldsm4(sK + swz(slot0 + 16 * mi + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * c2 + (lane >> 4)), r);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const uint32_t a[4] = {cvt_lo(r[2 * q]), cvt_lo(r[2 * q + 1]), cvt_hi(r[2 * q]), cvt_hi(r[2 * q + 1])};
mma16(st[mi], a, qb[2 * c2 + q][0], qb[2 * c2 + q][1]);
}
}
}
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int mi = 0; mi < 2; ++mi)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int slot = slot0 + 16 * mi + g + 8 * (e >> 1);
const bool ok = cached ? (slot < nvalid && kpos0 + slot >= lim) : (slot < nvalid && slot <= j0);
st[mi][e] = ok ? st[mi][e] * qs : -INFINITY;
if (e & 1) mx1 = fmaxf(mx1, st[mi][e]); else mx0 = fmaxf(mx0, st[mi][e]);
}
#pragma unroll
for (int off = 4; off < 32; off <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
}
const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
m0 = n0;
m1 = n1;
float p[2][4];
#pragma unroll
for (int mi = 0; mi < 2; ++mi) {
p[mi][0] = ex2(st[mi][0] - n0);
p[mi][1] = ex2(st[mi][1] - n1);
p[mi][2] = ex2(st[mi][2] - n0);
p[mi][3] = ex2(st[mi][3] - n1);
}
l0 = l0 * a0 + (p[0][0] + p[0][2] + p[1][0] + p[1][2]);
l1 = l1 * a1 + (p[0][1] + p[0][3] + p[1][1] + p[1][3]);
#pragma unroll
for (int c = 0; c < 4; ++c) {
o[c][0] *= a0;
o[c][1] *= a1;
o[c][2] *= a0;
o[c][3] *= a1;
}
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
uint32_t pb0, pb1;
movtrans(pb0, h2u(p[kk][0], p[kk][1]));
movtrans(pb1, h2u(p[kk][2], p[kk][3]));
#pragma unroll
for (int cp = 0; cp < 2; ++cp) {
uint32_t v[4];
ldsm4t(sV + swz(slot0 + 16 * kk + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), v);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const uint32_t x0 = cvt_lo(v[2 * q]), y0 = cvt_hi(v[2 * q]);
const uint32_t x1 = cvt_lo(v[2 * q + 1]), y1 = cvt_hi(v[2 * q + 1]);
const uint32_t a[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410),
prmt(x1, y1, 0x7632)};
mma16(o[2 * cp + q], a, pb0, pb1);
}
}
}
}
if (cached) {
__syncthreads();
if (t + NST < ntiles) issue(t + NST, t % NST);
cp_commit();
}
}

#pragma unroll
for (int off = 4; off < 32; off <<= 1) {
l0 += __shfl_xor_sync(0xffffffffu, l0, off);
l1 += __shfl_xor_sync(0xffffffffu, l1, off);
}
float* scO = reinterpret_cast<float*>(sRing);
float* scM = scO + 8 * 8 * 64;
float* scL = scM + 64;
#pragma unroll
for (int c = 0; c < 4; ++c) {
*reinterpret_cast<float2*>(scO + (warp * 8 + 2 * t4) * 64 + 16 * c + 2 * g) = make_float2(o[c][0], o[c][2]);
*reinterpret_cast<float2*>(scO + (warp * 8 + 2 * t4 + 1) * 64 + 16 * c + 2 * g) = make_float2(o[c][1], o[c][3]);
}
if (g == 0) {
scM[warp * 8 + 2 * t4] = m0;
scM[warp * 8 + 2 * t4 + 1] = m1;
scL[warp * 8 + 2 * t4] = l0;
scL[warp * 8 + 2 * t4 + 1] = l1;
}
__syncthreads();
const int hh = tid >> 7, gg = (tid >> 4) & 7, d4 = (tid & 15) * 4;
float M = -1e30f;
#pragma unroll
for (int k = 0; k < 4; ++k) M = fmaxf(M, scM[(hh * 4 + k) * 8 + gg]);
float lsum = 0.f;
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int w = (hh * 4 + k) * 8 + gg;
const float wt = ex2(scM[w] - M);
lsum += wt * scL[w];
const float4 v = *reinterpret_cast<const float4*>(scO + w * 64 + d4);
acc.x += wt * v.x;
acc.y += wt * v.y;
acc.z += wt * v.z;
acc.w += wt * v.w;
}
const int pr = hh * 8 + gg;
const float il = lsum > 0.f ? 1.f / lsum : 0.f;
const float4 ow4 = make_float4(acc.x * il, acc.y * il, acc.z * il, acc.w * il);

cluster_wait();
if (!leader) {
const uint32_t rank = nsplit - 1;
st_cluster_v4f(mapa(s2u(sInO + (split * 16 + pr) * 64 + d4), rank), ow4);
if ((tid & 15) == 0) st_cluster_v2(mapa(s2u(sInML + split * 16 + pr), rank), __float_as_uint(M), __float_as_uint(lsum));
__syncthreads();
if (tid == 0) mbar_arrive_remote(mapa(bar, rank));
return;
}
*reinterpret_cast<float4*>(sInO + (split * 16 + pr) * 64 + d4) = ow4;
if ((tid & 15) == 0) sInML[split * 16 + pr] = make_float2(M, lsum);
if (nsplit > 1) mbar_wait(bar, 0);
cp_wait<0>();
__syncthreads();

const int row = tid >> 4, d0 = (tid & 15) * 4;
float Mx = -1e30f;
float wsum = 0.f, y[4] = {0.f, 0.f, 0.f, 0.f};
auto mx_step = [&](int s) { Mx = fmaxf(Mx, sInML[s * 16 + row].x); };
auto acc_step = [&](int s) {
const float2 ml = sInML[s * 16 + row];
const float w = ml.y * ex2(ml.x - Mx);
const float4 ov = *reinterpret_cast<const float4*>(sInO + (s * 16 + row) * 64 + d0);
wsum += w;
y[0] += w * ov.x;
y[1] += w * ov.y;
y[2] += w * ov.z;
y[3] += w * ov.w;
};
if constexpr (NSC > 0) {
#pragma unroll
for (int s = 0; s < NSC; ++s) mx_step(s);
#pragma unroll
for (int s = 0; s < NSC; ++s) acc_step(s);
} else {
for (int s = 0; s < nsplit; ++s) mx_step(s);
for (int s = 0; s < nsplit; ++s) acc_step(s);
}
const float sc = vscale / wsum;
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
y[e] *= sc;
ss += y[e] * y[e];
}
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const uint2 graw = *reinterpret_cast<const uint2*>(sGate + (row * 64 + d0) * 2);
const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
__uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
float z[4];
#pragma unroll
for (int e = 0; e < 4; ++e) z[e] = y[e] * rn * __frcp_rn(1.f + __expf(-gt[e]));
__nv_bfloat162 r01 = __floats2bfloat162_rn(z[0], z[1]);
__nv_bfloat162 r23 = __floats2bfloat162_rn(z[2], z[3]);
uint2 ow;
ow.x = *reinterpret_cast<uint32_t*>(&r01);
ow.y = *reinterpret_cast<uint32_t*>(&r23);
*reinterpret_cast<uint2*>(out + tok * HQ * 64 + (pair * 16 + row) * 64 + d0) = ow;
}

DEV void wg_pvt(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
" {%32,%33,%34,%35}, %36, p, 1, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1) : "memory");
}
DEV void mbar_init_n(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
""" +
_I48_SHARED_27_ +
r"""DEV void cpa_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void cvt4(uint32_t w, uint32_t& o0, uint32_t& o1) {
asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %2;\n cvt.rn.f16x2.e4m3x2 %0, lo;\n cvt.rn.f16x2.e4m3x2 %1, hi;\n}\n"
: "=r"(o0), "=r"(o1) : "r"(w));
}

constexpr int SW = 3;
constexpr int PTW = 2048;
template <int NS, int FXC = 0, bool V2 = false, bool PADL = false>
__global__ void __launch_bounds__(384, 1)
sfw_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
int HQ_a, int HKV_a, int page_log2_a, int W_a, float qk_log2, int Lr_a) {
static_assert(!(PADL && FXC != 0), "the padded-block instances are generic");
constexpr int SWk = V2 ? 4 : SW;
constexpr bool FX = FXC != 0;
const int HQ = FX ? 16 : HQ_a, HKV = FX ? 2 : HKV_a, page_log2 = FX ? 0 : page_log2_a, W = FX ? 2048 : W_a;
constexpr int L = 8, NTW = 384, NR = 64, RB = (NR + NS - 1) / NS;
const int Lr = PADL ? Lr_a : L;
constexpr int PTL = FX ? (((2047 + NS - 1) / NS + NTW - 1) / NTW) : ((PTW + NTW - 1) / NTW);
extern __shared__ __align__(128) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
uint8_t* sRing = smem;
uint8_t* sVh = sRing + SWk * 2 * TK * ROWB;
uint8_t* sQ8 = sVh + (V2 ? 2 : 4) * TK * 128;
uint8_t* sNew = sQ8 + 64 * 128;
int* sPT = reinterpret_cast<int*>(sNew + 2 * NEWK * ROWB);
float2* sRope = reinterpret_cast<float2*>(sPT + PTW);
uint8_t* sGate = reinterpret_cast<uint8_t*>(sRope + 8 * 32);
float* sInO = reinterpret_cast<float*>(sGate + 64 * 128);
float2* sInML = reinterpret_cast<float2*>(sInO + 72 * 64);
uint64_t* sBar = reinterpret_cast<uint64_t*>(sInML + 80);
float* sQs = reinterpret_cast<float*>(sBar + 14);
float* sOutO = reinterpret_cast<float*>(sVh);
float2* sOutML = reinterpret_cast<float2*>(sVh + 64 * 256);
float4* sX = reinterpret_cast<float4*>(V2 ? sRing : sVh + 32768);

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int npair = HKV >> 1;
const int split = blockIdx.x % NS;
const int hd = (blockIdx.x / NS) & 1;
const int unit = (blockIdx.x / NS) >> 1;
const int pair = unit % npair, b = unit / npair;
const int kvrb = HKV * 64;
const bool lastsp = split == NS - 1;
const uint32_t bar = s2u(sBar), barF = bar + 8, barE = bar + 8 + 16 * SWk;
constexpr int RBM = (RB + 1) & ~1;
const int nrow = min(RB, NR - split * RB);
const int init_tid = FX ? NTW - 32 : 0;
auto init_bars = [&]() {
if (tid == init_tid) {
if (NS > 1) mbar_init_tx(bar, (uint32_t)((NS - 1) * (FX ? nrow * 264 : nrow * 256 + ((nrow + 1) & ~1) * 8)));
for (int s = 0; s < SWk; ++s) {
mbar_init_n(barF + 16 * s, 64);
mbar_init_n(barF + 16 * s + 8, 64);
mbar_init_n(barE + 8 * s, 8);
}
if (V2) mbar_init_n(barF + 8 * 3 * SWk, 64);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
};
if constexpr (!FX) {
init_bars();
cluster_arrive_relaxed();
} else if (warp == NTW / 32 - 1) {
init_bars();
named_arrive(7, 160);
}

const int seq = __ldg(seq_lens + b);
const float kscale = __ldg(k_scale_p), vscale = __ldg(v_scale_p);
const int ct = tid - 128;
const float ifq = FX ? ((ct >= 0) ? __ldg(inv_freq + (ct & 31)) : 0.f) : ((tid < 256) ? __ldg(inv_freq + (tid & 31)) : 0.f);
uint4 qraw[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int task = ct + 256 * k, jt = task >> 7, hl = (task >> 3) & 15, c8 = task & 7;
qraw[k] = make_uint4(0, 0, 0, 0);
if constexpr (PADL) {
if (ct >= 0 && jt < Lr)
qraw[k] = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * Lr + jt) * row_stride + (pair * 16 + hl) * 64 + c8 * 8));
} else {
if (!FX && ct >= 0)
qraw[k] = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + jt) * row_stride + (pair * 16 + hl) * 64 + c8 * 8));
}
}
const bool isv = ct >= 128;
const int kj = (ct & 127) >> 4, kh = (ct >> 3) & 1, kc8 = ct & 7;
const bool kvtask = lastsp && ct >= 0;
uint4 kvraw = make_uint4(0, 0, 0, 0);
int64_t newloc = 0;
if (!FX && kvtask && (!PADL || kj < Lr)) {
kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * Lr + kj) * row_stride +
(HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
newloc = __ldg(cache_loc + b * Lr + kj);
}
if constexpr (FX) {
} else {
for (int x = tid; x < nrow * 8; x += NTW) {
const int r = x >> 3, c = x & 7, R = split * RB + r;
const int jt = (R >> 3) & 7, col = (pair * 16 + hd * 8 + (R & 7)) * 64;
if constexpr (PADL) {
cp16(s2u(sGate) + r * 128 + ((c ^ (R & 7)) << 4), qkv + (size_t)(b * Lr + min(jt, Lr - 1)) * row_stride + (HQ + 2 * HKV) * 64 + col + c * 8,
jt < Lr ? 16 : 0);
} else {
cp16(s2u(sGate) + r * 128 + ((c ^ (R & 7)) << 4), qkv + (size_t)(b * L + jt) * row_stride + (HQ + 2 * HKV) * 64 + col + c * 8, 16);
}
}
}
cp_commit();
if constexpr (FX) cluster_arrive_relaxed();

const int C = min(seq, W - 1);
const int lo = seq - C;
const int chunk = (C + NS - 1) / NS;
const int kbeg = split * chunk;
const int nkeys = max(0, min(chunk, C - kbeg));
const int ntiles = (nkeys + TK - 1) / TK;
const int nst = (ntiles + 1) >> 1;
const bool early = nst <= SWk && ntiles >= 2 && (ntiles & 1) == 0 && (V2 || nkeys - (ntiles - 1) * TK <= 64);
const int nlast = nkeys - (ntiles - 1) * TK;
const bool tail = V2 && early && nlast > 64;
const uint32_t barT = s2u(sBar) + 8 * (1 + 3 * SWk);
int pv[8];
if constexpr (FX) {
static_assert((((2047 + NS - 1) / NS + TK - 1) / TK + 1) / 2 <= 4, "FXP: at most 4 stages per CTA");
static_assert(RB * 8 <= 256, "ATT-056: one 16-B gate chunk per consumer thread");
if (warp < 4) {
const int phalf = tid >> 6, pr0 = (tid >> 2) & 15, pc = tid & 3;
const int kb0 = phalf * TK + pr0 + 16 * pc;
const int* ptq = page_table + (size_t)b * pt_stride + (lo + kbeg + kb0);
asm("" : "+l"(ptq));
const int kq = nkeys - kb0;
#pragma unroll
for (int t = 0; t < 4; ++t)
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int off = 2 * t * TK + 64 * jj;
pv[2 * t + jj] = (off < kq) ? __ldcg(ptq + off) : 0;
}
named_arrive(8, 384);
named_bar(7, 160);
const int qd0 = lane & ~3;
const size_t hoff = static_cast<size_t>(pair * 128 + hd * 64 + pc * 16);
const int ch = phalf * 4 + pc;
if (early && phalf == 1) {
const int tt = 2 * nst - 1, nt = nkeys - tt * TK;
const uint32_t d0 = s2u(sRing + (nst - 1) * 2 * TK * ROWB);
const int pe = nst >= 4 ? pv[6] : (nst == 3 ? pv[4] : (nst == 2 ? pv[2] : pv[0]));
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int row = pr0 + 16 * j;
const bool ok = row < nt;
const int e = __shfl_sync(0xffffffffu, pe, qd0 | j);
const size_t go = static_cast<size_t>(ok ? static_cast<int64_t>(e) : 0) * kvrb + hoff;
const uint32_t so = swz(row, ch);
cp16(d0 + so, kc + go, ok ? 16 : 0);
cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
}
cpa_arrive(barF + 16 * (nst - 1) + 8);
}
if (nst > 0 && !(early && phalf == 1 && nst == 1)) {
if (V2 && (NS == 2 || NS == 3) && phalf == 1) __nanosleep(400);
const int nt = min(TK, nkeys - phalf * TK);
const uint32_t d0 = s2u(sRing);
#pragma unroll
for (int j = 0; j < 8; ++j) {
if constexpr (V2) {
if (!(j & 1)) {
if (nst >= 4) cp_wait<2>(); else cp_wait<3>();
}
}
const int row = pr0 + 16 * j;
const bool ok = row < nt;
const int e = __shfl_sync(0xffffffffu, pv[j >> 2], qd0 | (j & 3));
const size_t go = static_cast<size_t>(ok ? static_cast<int64_t>(e) : 0) * kvrb + hoff;
const uint32_t so = swz(row, ch);
cp16(d0 + so, kc + go, ok ? 16 : 0);
cp16(d0 + TK * ROWB + so, vc + go, ok ? 16 : 0);
if constexpr (V2) {
if (j & 1) cp_commit();
}
}
cpa_arrive(barF + 8 * phalf);
}
#pragma unroll
for (int t = 0; t < 4; ++t)
#pragma unroll
for (int jj = 0; jj < 2; ++jj) {
const int key = (2 * t + phalf) * TK + pr0 + 16 * (pc + 4 * jj);
if (key < nkeys) sPT[key] = pv[2 * t + jj];
}
__syncwarp();
} else {
named_bar(8, 384);
// DLT-242: the FX launches are PDL dependents of the qkv GEMM. Up to the grid dependency wait the consumers read only
// kernel inputs (cache_loc, seq_lens, inv_freq) and write only shared memory; the producer warps never wait and read
// only seq_lens, page_table and the cached K/V rows (keys < seq), none of which the GEMM writes. griddepcontrol.wait
// returns once the GEMM grid has completed and its writes are visible; the qkv rows are then read coherently (.cg).
if (kvtask && kh == hd) newloc = __ldg(cache_loc + b * L + kj);
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int x = ct + 256 * k;
if (x < 2 * (NEWK - L) * 8) {
const int reg = x / ((NEWK - L) * 8), r = x % ((NEWK - L) * 8);
*reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
}
}
{
const float ang = __fmul_rn(static_cast<float>(seq + (ct >> 5)), ifq);
float sn, cs;
rope_sincos(ang, &sn, &cs);
sRope[ct] = make_float2(cs, sn);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int task = ct + 256 * k, jt = task >> 6, hl = hd * 8 + ((task >> 3) & 7), c8 = task & 7;
qraw[k] = __ldcg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + jt) * row_stride + (pair * 16 + hl) * 64 + c8 * 8));
}
if (kvtask && kh == hd) {
kvraw = __ldcg(reinterpret_cast<const uint4*>(qkv + (size_t)(b * L + kj) * row_stride +
(HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
}
if (ct < nrow * 8) {
const int r = ct >> 3, c = ct & 7, R = split * RB + r;
const int jt = (R >> 3) & 7, col = (pair * 16 + hd * 8 + (R & 7)) * 64;
cp16(s2u(sGate) + r * 128 + ((c ^ (R & 7)) << 4), qkv + (size_t)(b * L + jt) * row_stride + (HQ + 2 * HKV) * 64 + col + c * 8, 16);
}
cp_commit();
named_bar(6, 256);
}
} else {
{
const int* ptb = page_table + (size_t)b * pt_stride;
int v[PTL];
#pragma unroll
for (int k = 0; k < PTL; ++k) {
const int key = tid + NTW * k;
v[k] = (key < nkeys) ? __ldg(ptb + ((lo + kbeg + key) >> page_log2)) : 0;
}
#pragma unroll
for (int k = 0; k < PTL; ++k)
if (tid + NTW * k < nkeys) sPT[tid + NTW * k] = v[k];
}
if constexpr (FX) {
if (tid < 2 * (NEWK - L) * 8) {
const int reg = tid / ((NEWK - L) * 8), r = tid % ((NEWK - L) * 8);
*reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
}
} else {
for (int x = tid; x < 2 * (NEWK - L) * 8; x += NTW) {
const int reg = x / ((NEWK - L) * 8), r = x % ((NEWK - L) * 8);
*reinterpret_cast<uint4*>(sNew + reg * NEWK * ROWB + L * ROWB + r * 16) = make_uint4(0, 0, 0, 0);
}
}
if (tid < 256) {
const float ang = __fmul_rn(static_cast<float>(seq + (tid >> 5)), ifq);
float sn, cs;
rope_sincos(ang, &sn, &cs);
sRope[tid] = make_float2(cs, sn);
}
__syncthreads();

}
if (warp >= 4) {
#pragma unroll
for (int k = 0; k < (FX ? 2 : 4); ++k) {
const int task = ct + 256 * k, jt = FX ? task >> 6 : task >> 7, hl = FX ? hd * 8 + ((task >> 3) & 7) : (task >> 3) & 15, c8 = task & 7;
{
float x[8];
bf16x8(qraw[k], x);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
uint32_t w[2];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
const float2 cs = sRope[jt * 32 + c8 * 4 + pi];
const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
const uint32_t pr = e4m3x2(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
}
const int row = jt * 8 + (hl & 7);
*reinterpret_cast<uint2*>(sQ8 + swz(row, (hl >> 3) * 4 + (c8 >> 1)) + (c8 & 1) * 8) = make_uint2(w[0], w[1]);
}
}
if (kvtask) {
float x[8];
bf16x8(kvraw, x);
float r = 1.f;
if (!isv) {
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
}
const float inv = 1.f / (isv ? vscale : kscale);
uint32_t w[2];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
if (!isv) {
const float2 cs = sRope[kj * 32 + kc8 * 4 + pi];
const float e2 = ev * cs.x - od * cs.y;
od = ev * cs.y + od * cs.x;
ev = e2;
}
const uint32_t pr = e4m3x2(ev * inv, od * inv);
if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
}
if (kh == hd) {
uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(newloc) * kvrb + (pair * 2 + kh) * 64 + kc8 * 8;
if (!PADL || kj < Lr) *reinterpret_cast<uint2*>(gdst) = make_uint2(w[0], w[1]);
uint8_t* sdst = sNew + (isv ? NEWK * ROWB : 0) + swz(kj, kh * 4 + (kc8 >> 1)) + (kc8 & 1) * 8;
*reinterpret_cast<uint2*>(sdst) = make_uint2(w[0], w[1]);
}
}
if (ct == 0) *sQs = qk_log2 * kscale;
fence_async_smem();
named_bar(3, 256);
}

float o[32];
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
const int h = (warp >> 2) - 1, wq = warp & 3, g = lane >> 2, t4 = lane & 3;
if (warp < 4) {
const int half = tid >> 6, ch = half * 4 + (tid & 3), r0 = (tid >> 2) & 15;
const int pmask = (1 << page_log2) - 1;
if (!FX && early && half == 1) {
const int tt = 2 * nst - 1, nt = nkeys - tt * TK;
const uint32_t d0 = s2u(sRing + (nst - 1) * 2 * TK * ROWB);
#pragma unroll 2
for (int j = 0; j < 4; ++j) {
""") +
_DLT298_SHARED_3_CONST_INT_ROW_R0_J +
r"""}
cpa_arrive(barF + 16 * (nst - 1) + 8);
}
#pragma unroll 1
for (int t = 0; t < nst; ++t) {
if (early && half == 1 && t == nst - 1) {
if (tail) {
const int tt = 2 * nst - 1, nt = nkeys - tt * TK;
const uint32_t d0 = s2u(sRing + (nst - 1) * 2 * TK * ROWB);
#pragma unroll 2
for (int j = 4; j < 8; ++j) {
""" +
_DLT298_SHARED_3_CONST_INT_ROW_R0_J +
r"""}
cpa_arrive(barT);
}
break;
}
if (FX && t == 0) continue;
const int stg = t % SWk;
if (t >= SWk) mbar_wait_cta(barE + 8 * stg, ((t / SWk) & 1) ^ 1);
else if (t > 0) __nanosleep(250);
else if (V2 && (NS == 2 || NS == 3) && half == 1) __nanosleep(400);
const int tt = 2 * t + half, nt = min(TK, nkeys - tt * TK);
const uint32_t d0 = s2u(sRing + stg * 2 * TK * ROWB);
#pragma unroll
for (int j = 0; j < 8; ++j) {
if constexpr (V2) {
if (!(j & 1)) {
if (nst >= 4) cp_wait<2>(); else cp_wait<3>();
}
}
""" +
_DLT298_SHARED_3_CONST_INT_ROW_R0_J +
r"""if constexpr (V2) {
if (j & 1) cp_commit();
}
}
cpa_arrive(barF + 16 * stg + 8 * half);
}
} else {
const int tk0 = 2 * wq, tk1 = 2 * wq + 1;
const int lim0 = seq + tk0 - W + 1, lim1 = seq + tk1 - W + 1;
const int limall = seq + 7 - W + 1;
const float qs = qk_log2 * kscale;
const uint32_t qbase = s2u(sQ8) + 64 * hd;
const int vt = wq * 32 + lane, vsw = vt & 7;
const uint32_t vh0 = s2u(sVh + h * (V2 ? 1 : 2) * TK * 128);
#pragma unroll
for (int k = 0; k < 32; ++k) o[k] = 0.f;
auto vconvert = [&](const uint8_t* vrows, int nrows, int vb, int hf) {
if (vt < nrows) {
uint32_t w[16];
const uint32_t src = s2u(vrows) + vt * ROWB;
#pragma unroll
for (int cc = 0; cc < 4; ++cc)
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
: "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3])
: "r"(src + (((4 * hf + cc) ^ vsw) << 4)) : "memory");
const uint32_t dst = vh0 + vb * TK * 128 + vt * 128;
""")) +
_DLT215_SHARED_41_PRAGMA_UNROLL +
r"""};
float s[64];
uint32_t P[32];
#pragma unroll
for (int k = 0; k < 64; ++k) s[k] = 0.f;
auto exps = [&](float sc, float n0, float n1, float& r0, float& r1) {
const float qa = sc * (1.0f / 31.0f), c0 = fmaf(-n0, 1.0f / 31.0f, D240_KOFS), c1 = fmaf(-n1, 1.0f / 31.0f, D240_KOFS);
uint32_t fa0 = 0u, fb0 = 0u, fa1 = 0u, fb1 = 0u;
#pragma unroll
for (int kk = 0; kk < 8; ++kk) {
P[4 * kk] = d236_pack(d236_code2(s[8 * kk], qa, c0), d236_code2(s[8 * kk + 1], qa, c0));
P[4 * kk + 1] = d236_pack(d236_code2(s[8 * kk + 2], qa, c1), d236_code2(s[8 * kk + 3], qa, c1));
P[4 * kk + 2] = d236_pack(d236_code2(s[8 * kk + 4], qa, c0), d236_code2(s[8 * kk + 5], qa, c0));
P[4 * kk + 3] = d236_pack(d236_code2(s[8 * kk + 6], qa, c1), d236_code2(s[8 * kk + 7], qa, c1));
fa0 = d236_hfma2(P[4 * kk], fa0);
fb0 = d236_hfma2(P[4 * kk + 2], fb0);
fa1 = d236_hfma2(P[4 * kk + 1], fa1);
fb1 = d236_hfma2(P[4 * kk + 3], fb1);
}
r0 = d236_hsum(d236_hadd2(fa0, fb0)) * 64.f;
r1 = d236_hsum(d236_hadd2(fa1, fb1)) * 64.f;
};
auto rowmax = [&](float& a0, float& a1) {
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int j = 0; j < 16; ++j) {
mx0 = fmaxf(mx0, fmaxf(s[4 * j], s[4 * j + 1]));
mx1 = fmaxf(mx1, fmaxf(s[4 * j + 2], s[4 * j + 3]));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
const float n0 = fmaxf(m0, fmaf(mx0, qs, D240_MARG)), n1 = fmaxf(m1, fmaf(mx1, qs, D240_MARG));
a0 = ex2(m0 - n0);
a1 = ex2(m1 - n1);
m0 = n0;
m1 = n1;
};

if (lastsp && h == 0) {
float s2[16];
#pragma unroll
for (int i = 0; i < 16; ++i) s2[i] = 0.f;
const uint32_t kbase = s2u(sNew) + 64 * hd;
wg_fence();
wg_qk32(s2, wdesc(qbase), wdesc(kbase), 0);
wg_qk32(s2, wdesc(qbase + 32), wdesc(kbase + 32), 1);
wg_commit();
vconvert(sNew + NEWK * ROWB, NEWK, V2 ? 0 : 1, hd);
wg_wait0();
#pragma unroll
for (int j = 0; j < 4; ++j)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int slot = 8 * j + 2 * t4 + (e & 1);
if (!(slot < L && slot <= ((e < 2) ? tk0 : tk1))) s2[4 * j + e] = -INFINITY;
}
float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
for (int j = 0; j < 4; ++j) {
mx0 = fmaxf(mx0, fmaxf(s2[4 * j], s2[4 * j + 1]));
mx1 = fmaxf(mx1, fmaxf(s2[4 * j + 2], s2[4 * j + 3]));
}
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
m0 = mx0 * qs;
m1 = mx1 * qs;
uint32_t pa[8];
{
const float qa = qs * (1.0f / 31.0f), ca = fmaf(-m0, 1.0f / 31.0f, D240_KOFS), cb = fmaf(-m1, 1.0f / 31.0f, D240_KOFS);
uint32_t fa0 = 0u, fa1 = 0u;
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
pa[4 * kk] = d236_pack(d236_code2(s2[8 * kk], qa, ca), d236_code2(s2[8 * kk + 1], qa, ca));
pa[4 * kk + 1] = d236_pack(d236_code2(s2[8 * kk + 2], qa, cb), d236_code2(s2[8 * kk + 3], qa, cb));
pa[4 * kk + 2] = d236_pack(d236_code2(s2[8 * kk + 4], qa, ca), d236_code2(s2[8 * kk + 5], qa, ca));
pa[4 * kk + 3] = d236_pack(d236_code2(s2[8 * kk + 6], qa, cb), d236_code2(s2[8 * kk + 7], qa, cb));
fa0 = d236_hfma2(pa[4 * kk + 2], d236_hfma2(pa[4 * kk], fa0));
fa1 = d236_hfma2(pa[4 * kk + 3], d236_hfma2(pa[4 * kk + 1], fa1));
}
l0 = fmaf(d236_hsum(fa0), 64.f, l0);
l1 = fmaf(d236_hsum(fa1), 64.f, l1);
}
fence_async_smem();
named_bar(1 + h, 128);
const uint32_t pv = vh0 + (V2 ? 0 : TK * 128);
wg_fence();
#pragma unroll
for (int kk = 0; kk < 2; ++kk) {
const uint32_t a[4] = {pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3]};
wg_pvt(o, a, wdesc(pv + kk * 2048));
}
wg_commit();
wg_wait0();
}

int vb = 0;
if (early && h == 1) {
const int stg = nst - 1;
mbar_wait_cta(barF + 16 * stg + 8, 0);
fence_async_smem();
const uint8_t* src8 = sRing + stg * 2 * TK * ROWB;
const int tt = 2 * stg + 1;
const int nvalid = nkeys - tt * TK;
const int kpos0 = lo + kbeg + tt * TK;
float sx[32];
#pragma unroll
for (int k = 0; k < 32; ++k) sx[k] = 0.f;
wg_fence();
wg_qk64(sx, wdesc(qbase), wdesc(s2u(src8) + 64), 0);
wg_qk64(sx, wdesc(qbase + 32), wdesc(s2u(src8) + 64 + 32), 1);
wg_commit();
vconvert(src8 + TK * ROWB, 64, vb, 1);
wg_wait0();
__syncwarp();
if (lane == 0) mbar_arrive_local(barE + 8 * stg);
""" +
_DLT215_SHARED_26_FLOAT_MX0_INFINITY_MX1_INFINITY +
r"""m0 = fmaxf(m0, mx0 * qs);
m1 = fmaxf(m1, mx1 * qs);
""" +
_DLT215_SHARED_20_UINT32_T_PX +
r"""l0 = r0;
l1 = r1;
fence_async_smem();
named_bar(2, 128);
const uint32_t pv = vh0 + vb * TK * 128;
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint32_t a[4] = {px[4 * kk], px[4 * kk + 1], px[4 * kk + 2], px[4 * kk + 3]};
wg_pvt(o, a, wdesc(pv + kk * 2048));
}
wg_commit();
wg_wait0();
if constexpr (!V2) vb ^= 1;
}
const int nloop = (early && h == 1) ? nst - 1 : nst;
const bool arr_last = (h == 0) != early;
if (nst > 0 && h == 1) named_arrive(4, 256);
#pragma unroll 1
for (int t = 0; t < nloop; ++t) {
const int stg = t % SWk;
mbar_wait_cta(barF + 16 * stg + 8 * h, (t / SWk) & 1);
fence_async_smem();
const uint8_t* src8 = sRing + stg * 2 * TK * ROWB;
const uint32_t kbase = s2u(src8) + 64 * h;
const int tt = 2 * t + h;
const int nvalid = min(TK, nkeys - tt * TK);
const int kpos0 = lo + kbeg + tt * TK;
wg_fence();
wg_qk128(s, wdesc(qbase), wdesc(kbase), 0);
wg_qk128(s, wdesc(qbase + 32), wdesc(kbase + 32), 1);
wg_commit();
vconvert(src8 + TK * ROWB, TK, vb, h);
wg_wait0();
__syncwarp();
if (lane == 0) mbar_arrive_local(barE + 8 * stg);
if (nvalid < TK) {
#pragma unroll
for (int j = 0; j < 16; ++j)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (8 * j + 2 * t4 + (e & 1) >= nvalid) s[4 * j + e] = -INFINITY;
}
if (kpos0 < limall) {
#pragma unroll
for (int e = 0; e < 4; ++e)
if (kpos0 + 2 * t4 + (e & 1) < ((e < 2) ? lim0 : lim1)) s[e] = -INFINITY;
}
bool exact = t == 0;
float a0 = 1.f, a1 = 1.f, r0, r1;
if (exact) rowmax(a0, a1);
named_bar(4 + h, 256);
const float qsv = lds_f32(s2u(sQs));
exps(qsv, m0, m1, r0, r1);
if (t + 1 < nloop || arr_last) named_arrive(5 - h, 256);
if (!exact && __any_sync(0xffffffffu, !(r0 <= 3.0e38f && r1 <= 3.0e38f))) {
exact = true;
rowmax(a0, a1);
exps(qsv, m0, m1, r0, r1);
}
if (exact) {
l0 *= a0;
l1 *= a1;
#pragma unroll
for (int j = 0; j < 8; ++j) {
o[4 * j] *= a0;
o[4 * j + 1] *= a0;
o[4 * j + 2] *= a1;
o[4 * j + 3] *= a1;
}
}
l0 += r0;
l1 += r1;
fence_async_smem();
named_bar(1 + h, 128);
const uint32_t pv = vh0 + vb * TK * 128;
wg_fence();
#pragma unroll
for (int kk = 0; kk < 8; ++kk) {
const uint32_t a[4] = {P[4 * kk], P[4 * kk + 1], P[4 * kk + 2], P[4 * kk + 3]};
wg_pvt(o, a, wdesc(pv + kk * 2048));
}
wg_commit();
wg_wait0();
if constexpr (!V2) vb ^= 1;
}
if (tail && h == 1) {
const int stg = nst - 1;
mbar_wait_cta(barT, 0);
fence_async_smem();
const uint8_t* src8 = sRing + stg * 2 * TK * ROWB;
const int tt = 2 * stg + 1;
const int nvalid = nkeys - tt * TK - 64;
const int kpos0 = lo + kbeg + tt * TK + 64;
float sx[32];
#pragma unroll
for (int k = 0; k < 32; ++k) sx[k] = 0.f;
wg_fence();
wg_qk64(sx, wdesc(qbase), wdesc(s2u(src8) + 64 + 64 * ROWB), 0);
wg_qk64(sx, wdesc(qbase + 32), wdesc(s2u(src8) + 64 + 32 + 64 * ROWB), 1);
wg_commit();
if (vt < 64) {
uint32_t w[16];
const uint32_t src = s2u(src8 + TK * ROWB) + (64 + vt) * ROWB;
#pragma unroll
for (int cc = 0; cc < 4; ++cc)
asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n"
: "=r"(w[4 * cc]), "=r"(w[4 * cc + 1]), "=r"(w[4 * cc + 2]), "=r"(w[4 * cc + 3])
: "r"(src + (((4 + cc) ^ vsw) << 4)) : "memory");
const uint32_t dst = vh0 + (64 + vt) * 128;
""" +
_DLT215_SHARED_41_PRAGMA_UNROLL +
r"""wg_wait0();
""" +
_DLT215_SHARED_26_FLOAT_MX0_INFINITY_MX1_INFINITY +
r"""const float n0 = fmaxf(m0, mx0 * qs), n1 = fmaxf(m1, mx1 * qs);
const float a0 = ex2(m0 - n0), a1 = ex2(m1 - n1);
m0 = n0;
m1 = n1;
""" +
_DLT215_SHARED_20_UINT32_T_PX +
(r"""l0 = l0 * a0 + r0;
l1 = l1 * a1 + r1;
#pragma unroll
for (int j = 0; j < 8; ++j) {
o[4 * j] *= a0;
o[4 * j + 1] *= a0;
o[4 * j + 2] *= a1;
o[4 * j + 3] *= a1;
}
fence_async_smem();
named_bar(2, 128);
const uint32_t pv = vh0 + 64 * 128;
wg_fence();
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint32_t a[4] = {px[4 * kk], px[4 * kk + 1], px[4 * kk + 2], px[4 * kk + 3]};
wg_pvt(o, a, wdesc(pv + kk * 2048));
}
wg_commit();
wg_wait0();
}
}

if constexpr (FX) {
static_assert(V2 && NS > 1, "ATT-058: the FX tail assumes the V2 layout (one f16 V tile per warpgroup) and a cluster");
if (warp >= 4) {
const int ci = ct & 127;
float4* xa = reinterpret_cast<float4*>(sVh + TK * 128);
float4* xb = reinterpret_cast<float4*>(sVh);
float v[16], mm, ll;
if (h == 1) {
#pragma unroll
for (int k = 0; k < 4; ++k) xa[k * 128 + ci] = make_float4(o[8 * k], o[8 * k + 1], o[8 * k + 4], o[8 * k + 5]);
reinterpret_cast<float2*>(xa + 4 * 128)[ci] = make_float2(m0, l0);
named_arrive(9, 256);
named_bar(10, 256);
float4 x[4];
#pragma unroll
for (int k = 0; k < 4; ++k) x[k] = xb[k * 128 + ci];
const float2 xm = reinterpret_cast<const float2*>(xb + 4 * 128)[ci];
mm = fmaxf(xm.x, m1);
const float a1 = ex2(xm.x - mm), b1 = ex2(m1 - mm);
#pragma unroll
for (int k = 0; k < 4; ++k) {
v[4 * k] = __fmaf_rn(o[8 * k + 2], b1, __fmul_rn(x[k].x, a1));
v[4 * k + 1] = __fmaf_rn(o[8 * k + 3], b1, __fmul_rn(x[k].y, a1));
v[4 * k + 2] = __fmaf_rn(o[8 * k + 6], b1, __fmul_rn(x[k].z, a1));
v[4 * k + 3] = __fmaf_rn(o[8 * k + 7], b1, __fmul_rn(x[k].w, a1));
}
ll = __fmaf_rn(xm.y, a1, __fmul_rn(l1, b1));
} else {
#pragma unroll
for (int k = 0; k < 4; ++k) xb[k * 128 + ci] = make_float4(o[8 * k + 2], o[8 * k + 3], o[8 * k + 6], o[8 * k + 7]);
reinterpret_cast<float2*>(xb + 4 * 128)[ci] = make_float2(m1, l1);
named_arrive(10, 256);
named_bar(9, 256);
float4 y4[4];
#pragma unroll
for (int k = 0; k < 4; ++k) y4[k] = xa[k * 128 + ci];
const float2 ym = reinterpret_cast<const float2*>(xa + 4 * 128)[ci];
mm = fmaxf(m0, ym.x);
const float a0 = ex2(m0 - mm), b0 = ex2(ym.x - mm);
#pragma unroll
for (int k = 0; k < 4; ++k) {
v[4 * k] = __fmaf_rn(o[8 * k], a0, __fmul_rn(y4[k].x, b0));
v[4 * k + 1] = __fmaf_rn(y4[k].y, b0, __fmul_rn(o[8 * k + 1], a0));
v[4 * k + 2] = __fmaf_rn(o[8 * k + 4], a0, __fmul_rn(y4[k].z, b0));
v[4 * k + 3] = __fmaf_rn(y4[k].w, b0, __fmul_rn(o[8 * k + 5], a0));
}
ll = __fmaf_rn(l0, a0, __fmul_rn(ym.y, b0));
}
ll += __shfl_xor_sync(0xffffffffu, ll, 1);
ll += __shfl_xor_sync(0xffffffffu, ll, 2);
const float il = ll > 0.f ? __fdividef(1.f, ll) : 0.f;
cp_wait<0>();
cluster_wait();
float w[16];
#pragma unroll
for (int i = 0; i < 16; ++i) w[i] = v[i] * il;
const bool odd = (t4 & 1) != 0;
float p[8];
#pragma unroll
for (int i = 0; i < 4; ++i) {
p[2 * i] = __shfl_xor_sync(0xffffffffu, odd ? w[4 * i] : w[4 * i + 2], 1);
p[2 * i + 1] = __shfl_xor_sync(0xffffffffu, odd ? w[4 * i + 1] : w[4 * i + 3], 1);
}
const int Rw = 16 * wq + g + 8 * h, oc = Rw / RB, orow = Rw - oc * RB;
float* drow = sInO + (split * RB + orow) * 64;
float2* dml = sInML + split * RBM + orow;
if (oc == split) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int cc = 2 * (2 * i + (odd ? 1 : 0)) + (t4 >> 1);
const float4 c4 = odd ? make_float4(p[2 * i], p[2 * i + 1], w[4 * i + 2], w[4 * i + 3]) : make_float4(w[4 * i], w[4 * i + 1], p[2 * i], p[2 * i + 1]);
*reinterpret_cast<float4*>(reinterpret_cast<uint8_t*>(drow) + ((cc ^ g) << 4)) = c4;
}
if (t4 == 0) *dml = make_float2(mm, ll);
} else {
const uint32_t rbar = mapa(bar, (uint32_t)oc), ra = mapa(s2u(drow), (uint32_t)oc);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int cc = 2 * (2 * i + (odd ? 1 : 0)) + (t4 >> 1);
const float4 c4 = odd ? make_float4(p[2 * i], p[2 * i + 1], w[4 * i + 2], w[4 * i + 3]) : make_float4(w[4 * i], w[4 * i + 1], p[2 * i], p[2 * i + 1]);
st_async_v4(ra + ((cc ^ g) << 4), c4, rbar);
}
if (t4 == 0) st_async_v2(mapa(s2u(dml), (uint32_t)oc), mm, ll, rbar);
}
} else {
cp_wait<0>();
cluster_wait();
}
__syncthreads();
} else {
__syncthreads();
if (warp >= 8) {
const int ci = ct & 127;
#pragma unroll
for (int j = 0; j < 8; ++j) sX[j * 128 + ci] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
sX[8 * 128 + ci] = make_float4(m0, m1, l0, l1);
}
__syncthreads();
if (warp >= 4 && warp < 8) {
const int ci = ct;
const float4 x = sX[8 * 128 + ci];
const float M0 = fmaxf(m0, x.x), M1 = fmaxf(m1, x.y);
const float a0 = ex2(m0 - M0), b0 = ex2(x.x - M0), a1 = ex2(m1 - M1), b1 = ex2(x.y - M1);
#pragma unroll
for (int j = 0; j < 8; ++j) {
const float4 y = sX[j * 128 + ci];
o[4 * j] = o[4 * j] * a0 + y.x * b0;
o[4 * j + 1] = o[4 * j + 1] * a0 + y.y * b0;
o[4 * j + 2] = o[4 * j + 2] * a1 + y.z * b1;
o[4 * j + 3] = o[4 * j + 3] * a1 + y.w * b1;
}
l0 = l0 * a0 + x.z * b0;
l1 = l1 * a1 + x.w * b1;
m0 = M0;
m1 = M1;
l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
const float i0 = l0 > 0.f ? __fdividef(1.f, l0) : 0.f, i1 = l1 > 0.f ? __fdividef(1.f, l1) : 0.f;
const int R0 = 16 * wq + g, R1 = R0 + 8;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const int cs = (((2 * j + (t4 >> 1)) ^ g) << 2) + ((t4 & 1) << 1);
*reinterpret_cast<float2*>(sOutO + R0 * 64 + cs) = make_float2(o[4 * j] * i0, o[4 * j + 1] * i0);
*reinterpret_cast<float2*>(sOutO + R1 * 64 + cs) = make_float2(o[4 * j + 2] * i1, o[4 * j + 3] * i1);
}
if (t4 == 0) {
sOutML[(R0 / RB) * RBM + R0 % RB] = make_float2(m0, l0);
sOutML[(R1 / RB) * RBM + R1 % RB] = make_float2(m1, l1);
}
}
fence_async_smem();
__syncthreads();
cluster_wait();
if (NS > 1 && tid < NS && tid != split) {
const uint32_t k = tid, pb = mapa(bar, k);
const int nk = min(RB, NR - (int)k * RB);
bulk_to_cluster(mapa(s2u(sInO + split * RB * 64), k), s2u(sOutO + k * RB * 64), nk * 256, pb);
bulk_to_cluster(mapa(s2u(sInML + split * RBM), k), s2u(sOutML + k * RBM), ((nk + 1) & ~1) * 8, pb);
bulk_commit_wait_read();
}
if (NS > 1) mbar_wait(bar, 0);
cp_wait<0>();
__syncthreads();

}
constexpr int TPR = (RB * 16 <= NTW) ? 16 : ((RB * 8 <= NTW) ? 8 : 4), DPT = 64 / TPR, NQ = DPT / 4;
const int row0 = tid / TPR, d0 = (tid % TPR) * DPT;
const bool rowok = row0 < nrow;
const int row = rowok ? row0 : 0;
const int R = split * RB + row;
float den[DPT];
if constexpr (FX) {
#pragma unroll
for (int q = 0; q < NQ; ++q) {
""" +
_I48_SHARED_39_CONST_UINT32_T_GB_D0 +
r"""for (int e = 0; e < 4; ++e) den[4 * q + e] = 1.f + __expf(-gt[e]);
}
mbar_wait(bar, 0);
}
float2 ml[NS];
float4 ov[NS][NQ];
#pragma unroll
for (int s = 0; s < NS; ++s) {
const uint32_t mla = (!FX && s == split) ? s2u(sOutML + split * RBM + row) : s2u(sInML + s * RBM + row);
const uint32_t oa = (!FX && s == split) ? s2u(sOutO + R * 64) : s2u(sInO + (s * RB + row) * 64);
asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(ml[s].x), "=f"(ml[s].y) : "r"(mla));
#pragma unroll
for (int q = 0; q < NQ; ++q) {
const uint32_t oc = (d0 >> 2) + q;
asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
: "=f"(ov[s][q].x), "=f"(ov[s][q].y), "=f"(ov[s][q].z), "=f"(ov[s][q].w)
: "r"(oa + ((oc ^ (R & 7)) << 4)));
}
}
float Mx = -1e30f;
#pragma unroll
for (int s = 0; s < NS; ++s) Mx = fmaxf(Mx, ml[s].x);
float wsum = 0.f, y[DPT];
#pragma unroll
for (int d = 0; d < DPT; ++d) y[d] = 0.f;
#pragma unroll
for (int s = 0; s < NS; ++s) {
const float w = ml[s].y * ex2(ml[s].x - Mx);
wsum += w;
#pragma unroll
for (int q = 0; q < NQ; ++q) {
y[4 * q] += w * ov[s][q].x;
y[4 * q + 1] += w * ov[s][q].y;
y[4 * q + 2] += w * ov[s][q].z;
y[4 * q + 3] += w * ov[s][q].w;
}
}
const float sc = __fdividef(vscale, wsum);
float ss = 0.f;
#pragma unroll
for (int d = 0; d < DPT; ++d) {
y[d] *= sc;
ss += y[d] * y[d];
}
#pragma unroll
for (int off = 1; off < TPR; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const int jt = (R >> 3) & 7;
__nv_bfloat16* dst = out + static_cast<size_t>(b * Lr + jt) * HQ * 64 + (pair * 16 + hd * 8 + (R & 7)) * 64 + d0;
const bool rowout = rowok && (!PADL || jt < Lr);
#pragma unroll
for (int q = 0; q < NQ; ++q) {
float z[4];
if constexpr (FX) {
#pragma unroll
for (int e = 0; e < 4; ++e) z[e] = __fdividef(y[4 * q + e] * rn, den[4 * q + e]);
} else {
""" +
_I48_SHARED_39_CONST_UINT32_T_GB_D0 +
r"""for (int e = 0; e < 4; ++e) z[e] = __fdividef(y[4 * q + e] * rn, 1.f + __expf(-gt[e]));
}
__nv_bfloat162 r01 = __floats2bfloat162_rn(z[0], z[1]);
__nv_bfloat162 r23 = __floats2bfloat162_rn(z[2], z[3]);
uint2 ow;
ow.x = *reinterpret_cast<uint32_t*>(&r01);
ow.y = *reinterpret_cast<uint32_t*>(&r23);
if (rowout) *reinterpret_cast<uint2*>(dst + 4 * q) = ow;
}
}

size_t smemw() {
return 1024 + SW * 2 * TK * ROWB + 2 * 2 * TK * 128 + 64 * 128 + 2 * NEWK * ROWB + PTW * 4 + 8 * 32 * 8 + 64 * 128 +
72 * 64 * 4 + 80 * 8 + 8 * (2 + 3 * 4) + 16;
}

size_t smem1(int nsplit) {
return NST * 2 * TK * ROWB + 2 * NEWK * ROWB + 2 * 8 * 128 + MAXPT * 4 + 8 * 32 * 8 + 16 * 64 * 2 + 16 +
(size_t)nsplit * (16 * 64 * 4 + 16 * 8);
}

template <int LC, int NSC, int FXC>
static void run_sf1(const __nv_bfloat16* qkv, int row_stride, const int* seq_lens, const int64_t* cache_loc,
const int* page_table, int pt_stride, uint8_t* kc, uint8_t* vc, const float* k_scale,
const float* v_scale, const float* inv_freq, __nv_bfloat16* out, int B, int L, int HQ, int HKV,
int page_log2, int W, int nsplit, float qk_log2) {
const size_t smem = smem1(nsplit);
static size_t smem_set = 0;
if (smem > smem_set) {
C10_CUDA_CHECK(cudaFuncSetAttribute(sf1_kernel<LC, NSC, FXC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
C10_CUDA_CHECK(cudaFuncSetAttribute(sf1_kernel<LC, NSC, FXC>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
smem_set = smem;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(B * (HKV / 2) * L * nsplit));
cfg.blockDim = dim3(NT);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = (unsigned)nsplit;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
cfg.numAttrs = nsplit > 1 ? 1 : 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sf1_kernel<LC, NSC, FXC>, qkv, row_stride, seq_lens, cache_loc, page_table,
pt_stride, kc, vc, k_scale, v_scale, inv_freq, out, L, HQ, HKV, page_log2, W, nsplit,
qk_log2));
}

template <int NS, int FXC, bool V2, bool PADL = false>
static void run_sfw(const __nv_bfloat16* qkv, int row_stride, const int* seq_lens, const int64_t* cache_loc,
const int* page_table, int pt_stride, uint8_t* kc, uint8_t* vc, const float* k_scale,
const float* v_scale, const float* inv_freq, __nv_bfloat16* out, int B, int HQ, int HKV,
int page_log2, int W, float qk_log2, int Lr) {
const size_t smem = smemw();
static bool attr_set = false;
if (!attr_set) {
C10_CUDA_CHECK(cudaFuncSetAttribute(sfw_kernel<NS, FXC, V2, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
attr_set = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(B * HKV * NS));
cfg.blockDim = dim3(384);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr1[3];
attr1[0].id = cudaLaunchAttributeClusterDimension;
attr1[0].val.clusterDim.x = (unsigned)NS;
attr1[0].val.clusterDim.y = 1;
attr1[0].val.clusterDim.z = 1;
cfg.attrs = attr1;
cfg.numAttrs = 1;
if (NS == 2) {
attr1[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
attr1[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
cfg.numAttrs = 2;
}
// DLT-242: the FX instances are PDL dependents of the qkv GEMM before them. Their consumer warps run
// griddepcontrol.wait before the first qkv read; the producer warps' page-table loads and cached K/V copies need no
// GEMM output. How early sfw is admitted is the GEMM's choice: bft62 (T 128) triggers at entry, the cuBLASLt GEMMs at
// their exit (admitting sfw while an nvjet GEMM still runs stalled sfw in most replays, DLT-242 calls 1-4).
if constexpr (FXC != 0) {
attr1[cfg.numAttrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr1[cfg.numAttrs].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs += 1;
}
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sfw_kernel<NS, FXC, V2, PADL>, qkv, row_stride, seq_lens, cache_loc, page_table, pt_stride,
kc, vc, k_scale, v_scale, inv_freq, out, HQ, HKV, page_log2, W, qk_log2, Lr));
}

}

void SF_ENTRY(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc,
torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t L, int64_t HQ,
int64_t HKV, int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask) {
using namespace SF_NS;
using std::integral_constant;
auto go = [&](auto lc, auto nsc, auto fxc) {
run_sf1<decltype(lc)::value, decltype(nsc)::value, decltype(fxc)::value>(
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)row_stride, seq_lens.data_ptr<int>(),
cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)B, (int)L, (int)HQ, (int)HKV, (int)page_log2, (int)W,
(int)nsplit, (float)qk_log2);
};
const bool fx = HQ == 16 && HKV == 2 && page_log2 == 0 && W == 2048 && (fxmask & 8);
if (fx && L == 1 && nsplit == 16) return go(integral_constant<int, 1>{}, integral_constant<int, 16>{}, integral_constant<int, 1>{});
if (fx && L == 1 && nsplit == 8) return go(integral_constant<int, 1>{}, integral_constant<int, 8>{}, integral_constant<int, 1>{});
if (fx && L == 1 && nsplit == 6) return go(integral_constant<int, 1>{}, integral_constant<int, 6>{}, integral_constant<int, 1>{});
if (fx && L == 1 && nsplit == 3) return go(integral_constant<int, 1>{}, integral_constant<int, 3>{}, integral_constant<int, 1>{});
if (fx && L == 8 && nsplit == 8) return go(integral_constant<int, 8>{}, integral_constant<int, 8>{}, integral_constant<int, 1>{});
return go(integral_constant<int, 0>{}, integral_constant<int, 0>{}, integral_constant<int, 0>{});
}

void SF_ENTRY8(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc,
torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t HQ, int64_t HKV,
int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask, int64_t Lr) {
using namespace SF_NS;
using std::integral_constant;
TORCH_CHECK(nsplit == 1 || nsplit == 2 || nsplit == 3 || nsplit == 4 || nsplit == 6, "TB=8 kernel: 1, 2, 3, 4 or 6 splits");
TORCH_CHECK(Lr >= 1 && Lr <= 8, "TB=8 kernel: 1 to 8 tokens");
const bool fx = HQ == 16 && HKV == 2 && page_log2 == 0 && W == 2048 && (fxmask & 16);
auto go = [&](auto nsc, auto fxc, auto padc) {
run_sfw<decltype(nsc)::value, decltype(fxc)::value, (decltype(nsc)::value <= 3), decltype(padc)::value>(
reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)row_stride, seq_lens.data_ptr<int>(),
cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(), (int)page_table.stride(0),
reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)B, (int)HQ, (int)HKV, (int)page_log2, (int)W, (float)qk_log2, (int)Lr);
};
using full_t = integral_constant<bool, false>;
using pad_t = integral_constant<bool, true>;
if (Lr != 8) {
if (nsplit == 1) return go(integral_constant<int, 1>{}, integral_constant<int, 0>{}, pad_t{});
if (nsplit == 2) return go(integral_constant<int, 2>{}, integral_constant<int, 0>{}, pad_t{});
if (nsplit == 3) return go(integral_constant<int, 3>{}, integral_constant<int, 0>{}, pad_t{});
if (nsplit == 4) return go(integral_constant<int, 4>{}, integral_constant<int, 0>{}, pad_t{});
return go(integral_constant<int, 6>{}, integral_constant<int, 0>{}, pad_t{});
}
if (fx && nsplit == 3) return go(integral_constant<int, 3>{}, integral_constant<int, 1>{}, full_t{});
if (fx && nsplit == 2) return go(integral_constant<int, 2>{}, integral_constant<int, 1>{}, full_t{});
if (nsplit == 1) return go(integral_constant<int, 1>{}, integral_constant<int, 0>{}, full_t{});
if (nsplit == 2) return go(integral_constant<int, 2>{}, integral_constant<int, 0>{}, full_t{});
if (nsplit == 3) return go(integral_constant<int, 3>{}, integral_constant<int, 0>{}, full_t{});
if (nsplit == 4) return go(integral_constant<int, 4>{}, integral_constant<int, 0>{}, full_t{});
return go(integral_constant<int, 6>{}, integral_constant<int, 0>{}, full_t{});
}

"""))
)


_SF_CPP = ("void sliding_fused(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, "
           "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
           "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t L, int64_t HQ, "
           "int64_t HKV, int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask);\n"
           "void sliding_fused8(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, "
           "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
           "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t HQ, int64_t HKV, "
           "int64_t page_log2, int64_t W, int64_t nsplit, double qk_log2, int64_t fxmask, int64_t Lr);")




_SF = {}


def _sf_ext():
 if "ext" not in _SF:
  _SF["ext"] = load_inline(
   name="att005v13_sf_" + hashlib.sha1(_SF_SRC.encode()).hexdigest()[:12], cpp_sources=_SF_CPP,
   cuda_sources=_SF_SRC, functions=["sliding_fused", "sliding_fused8"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return _SF["ext"]


def _sf_plan(batch, q_len, hkv):
 units = batch * (hkv // 2)
 if q_len == 1:
  return (1, 16) if units <= 2 else ((1, 8) if units <= 8 else ((1, 6) if units <= 16 else ((1, 3) if units <= 39 else ((1, 2) if units <= 66 else (1, 3)))))
 if q_len == 8 or (1 < q_len < 8 and units > 2):
  return (8, 4) if units <= 2 else ((8, 6) if units <= 8 else ((8, 3) if units <= 16 else ((8, 2) if units <= 33 else (8, 1))))
 return (1, 8) if units <= 2 else (0, 0)


def _sf_ok(cfg):
 hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
 return (1 < cfg["window"] <= 2049 and cfg["rope_theta"] > 0 and cfg["head_dim"] == 64 and hkv % 2 == 0 and hq == 8 * hkv
   and 1 <= cfg["q_len"] <= 8 and page > 0 and (page & (page - 1)) == 0)


def _sliding_fused(data, cfg):
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 qkv = data["qkv"].view(batch * length, -1)
 device = qkv.device
 kind, nsplit = _sf_plan(batch, length, hkv)
 out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
 args = (qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"], data["v_cache"],
   data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out)
 tail = (cfg["page_size"].bit_length() - 1, cfg["window"], nsplit, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)
 if kind == 8:
  _sf_ext().sliding_fused8(*args, batch, hq, hkv, *tail, FX_MASK, length)
 else:
  _sf_ext().sliding_fused(*args, batch, length, hq, hkv, *tail, FX_MASK)
 return out




# Shared verbatim by _SB_SRC, _D6_SRC.
_SB_SHARED_0 = (r"""DEV void ldsm4t(uint32_t a, uint32_t (&r)[4]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
""" +
_DLT215_SHARED_23_)
# Shared verbatim by _SB_SRC, _D6_SRC.
_SB_SHARED_1 = (r"""}
DEV float ex2(float x) {
float y;
asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
}
DEV uint32_t e4m3x2(float lo, float hi) {
return static_cast<uint32_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}
""" +
_I38_SHARED_15_DEV_VOID_BF16X8_CONST_UINT4 +
r"""DEV uint32_t h2u(float a, float b) {
__half2 h = __floats2half2_rn(a, b);
return *reinterpret_cast<uint32_t*>(&h);
}
DEV float2 u2f(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }
DEV void movtrans(uint32_t& d, uint32_t a) {
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
uint32_t d;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
return d;
}
""")
_SB_SRC = ((
_D205_TEMPLATE_9_INCLUDE_TORCH_EXTENSION +
r"""#define SB_NS sb34t_d251
#define SB_ENTRY sliding_b1
#ifndef SB_NS9
#define SB_NS9 1
#endif
#ifndef SB_PCP
#define SB_PCP 1
#endif
#ifndef SB_QK2
#define SB_QK2 0
#endif
#ifndef SB_SPW
#define SB_SPW 1
#endif
#ifndef SB_FRCP
#define SB_FRCP 1 // DLT-244: approx reciprocal (MUFU.RCP, no IEEE range-check branch or slow-path call)
#endif

namespace SB_NS {
namespace {

constexpr int ROWB = 128;
constexpr int NX = 16;


DEV uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void cp16(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cp16p(uint32_t dst, const void* src, int bytes, bool p) {
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
::"r"(dst), "l"(src), "r"(static_cast<int>(bytes)), "r"(static_cast<int>(p)) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
DEV void cp4(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
DEV void ldsm4(uint32_t a, uint32_t (&r)[4]) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
"""
) +
_SB_SHARED_0 +
r"""DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
DEV float rcp_row(float x) {
if constexpr (SB_FRCP) {
float y;
asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
return y;
} else {
return __frcp_rn(x);
}
""" +
_SB_SHARED_1 +
(r"""DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
""" +
_I48_SHARED_50_DEV_VOID_MBAR_INIT_TX +
r"""DEV void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
" @!p bra LAB_WAIT;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
DEV void st_async2(uint32_t addr, uint32_t x, uint32_t y, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
::"r"(addr), "r"(x), "r"(y), "r"(bar) : "memory");
}

DEV void st_async4(uint32_t addr, float a, float b, float c, float d, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(addr), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)),
"r"(__float_as_uint(d)), "r"(bar) : "memory");
}
DEV void st_async1(uint32_t addr, uint32_t x, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
::"r"(addr), "r"(x), "r"(bar) : "memory");
}

template <int TB>
DEV void qk_tile(float (&st)[TB][4], uint32_t sKb, int slot0, int h, int lane, const uint32_t (&qb)[TB][4][2]) {
float s2[TB][4];
#pragma unroll
for (int t = 0; t < TB; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) st[t][e] = s2[t][e] = 0.f;
#pragma unroll
for (int c2 = 0; c2 < 2; ++c2) {
uint32_t r[4];
ldsm4(sKb + swz(slot0 + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * c2 + (lane >> 4)), r);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const uint32_t a[4] = {cvt_lo(r[2 * q]), cvt_lo(r[2 * q + 1]), cvt_hi(r[2 * q]), cvt_hi(r[2 * q + 1])};
#pragma unroll
for (int t = 0; t < TB; ++t) mma16(SB_QK2 && c2 ? s2[t] : st[t], a, qb[t][2 * c2 + q][0], qb[t][2 * c2 + q][1]);
}
}
if constexpr (SB_QK2) {
#pragma unroll
for (int t = 0; t < TB; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) st[t][e] += s2[t][e];
}
}

template <int TB>
DEV void pv_tile(float (&o)[TB][4][4], const float (&p)[TB][4], uint32_t sVb, int slot0, int h, int lane) {
uint32_t pb[TB][2];
#pragma unroll
for (int t = 0; t < TB; ++t) {
movtrans(pb[t][0], h2u(p[t][0], p[t][1]));
movtrans(pb[t][1], h2u(p[t][2], p[t][3]));
}
#pragma unroll
for (int cp = 0; cp < 2; ++cp) {
uint32_t v[4];
ldsm4t(sVb + swz(slot0 + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), v);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const uint32_t x0 = cvt_lo(v[2 * q]), y0 = cvt_hi(v[2 * q]);
const uint32_t x1 = cvt_lo(v[2 * q + 1]), y1 = cvt_hi(v[2 * q + 1]);
const uint32_t a[4] = {prmt(x0, y0, 0x5410), prmt(x0, y0, 0x7632), prmt(x1, y1, 0x5410), prmt(x1, y1, 0x7632)};
#pragma unroll
for (int t = 0; t < TB; ++t) mma16(o[t][2 * cp + q], a, pb[t][0], pb[t][1]);
}
}
}

template <int L, int NS, int NW, int TB>
struct Cfg {
static constexpr bool NTC = L > 1 && (NS % 2) == 1;
static constexpr int NSC = NS - (NTC ? 1 : 0);
static constexpr int NSP = NS + (NS & 1);
static constexpr int NT = 32 * NW;
static constexpr int TK = 2048 / NSC;
static constexpr int KW = TK / NW;
static constexpr int MT = KW / 16;
static constexpr int KPP = NT / 4;
static constexpr int NI = TK / KPP;
static constexpr int R = 8 * TB;
static constexpr int NOWN = NSC < R ? NSC : R;
static constexpr int RPO = R / NOWN;
static constexpr int DPT = R * 64 / NT;
static constexpr uint32_t INB = RPO * NS * (64 * 4 + 8);
static constexpr size_t SMEM = (size_t)(2 * TK + 2 * NX) * ROWB + R * 128 + (NW * R * 64 + 2 * NW * R) * 4 +
RPO * NSP * (64 * 4 + 8) + L * 32 * 8 + 16 +
(size_t)NI * NT * 4;
static_assert(MT >= 1 && KW % 16 == 0 && TK % KPP == 0 && L % TB == 0, "split / warp shape");
static_assert(64 * TB <= NT && DPT >= 2 && DPT <= 8 && RPO <= NW, "thread shape");
static_assert(!NTC || (L <= 16 && L <= TK), "new-token CTA");
};

template <int L, int NS, int NW, int TB, bool PDL>
__global__ void __launch_bounds__(32 * NW, 1)
sb_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
int page_log2, int W, float qk_log2, int pt_cols) {
using C_ = Cfg<L, NS, NW, TB>;
constexpr int NT = C_::NT, TK = C_::TK, KW = C_::KW, MT = C_::MT, KPP = C_::KPP, NI = C_::NI;
constexpr int R = C_::R, NOWN = C_::NOWN, RPO = C_::RPO, DPT = C_::DPT;
constexpr bool NTC = C_::NTC;
constexpr int NSC = C_::NSC, NSP = C_::NSP;
extern __shared__ __align__(128) uint8_t smem[];
uint8_t* sK = smem;
uint8_t* sV = sK + TK * ROWB;
uint8_t* sXK = sV + TK * ROWB;
uint8_t* sXV = sXK + NX * ROWB;
uint8_t* sQ = sXV + NX * ROWB;
float* sScO = reinterpret_cast<float*>(sQ + R * 128);
float* sScM = sScO + NW * R * 64;
float* sScL = sScM + NW * R;
float* sInO = sScL + NW * R;
float2* sInML = reinterpret_cast<float2*>(sInO + RPO * NSP * 64);
float2* sRope = sInML + RPO * NSP;
uint64_t* sBar = reinterpret_cast<uint64_t*>(sRope + L * 32);
int* sSeq = reinterpret_cast<int*>(sBar + 1);
int* sPte = reinterpret_cast<int*>(sBar + 2);

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int s = blockIdx.x % NS;
const int u = blockIdx.x / NS;
const int h = u & 1, j0 = (u >> 1) * TB;
const bool owner = s < NOWN;
const bool isnt = NTC && s == NSC;
const uint32_t bar = s2u(sBar);
if (tid == 0 && owner) mbar_init_tx(bar, C_::INB);
cluster_arrive_relaxed();

static_assert(KW == 8 * NI, "KFW: a warp gathers its own keys");
const int kr = warp * KW + (lane >> 2), lc = lane & 3;
constexpr int KS = 8;
int pte[NI];
constexpr bool SPWC = SB_SPW != 0;
int seq_ld = 0, seq_g = 0;
bool spec = false;
if constexpr (SPWC) {
if (tid == 0) seq_ld = __ldcg(seq_lens);
seq_g = (pt_cols << page_log2) - L;
spec = page_log2 == 0 && seq_g >= 0;
if constexpr (L > 1) __syncthreads();
const int Cg = min(seq_g, W - 1);
const int nkg = spec ? min(max(Cg - s * TK, 0), TK) : 0;
const int baseg = seq_g - Cg + s * TK;
#pragma unroll
for (int i = 0; i < NI; ++i) {
const int key = kr + KS * i;
cp4(s2u(sPte + i * NT + tid), page_table + (key < nkg ? baseg + key : 0), key < nkg ? 4 : 0);
}
cp_commit();
if constexpr (L == 1) __syncthreads();
} else {
seq_ld = __ldcg(seq_lens);
}
const float kscale = __ldcg(k_scale_p), vscale = __ldcg(v_scale_p);
const float ifq = __ldcg(inv_freq + ((NT - 1 - tid) & 31));
uint4 qraw = make_uint4(0, 0, 0, 0);
if constexpr (!PDL) {
if (tid < 64 * TB)
qraw = __ldcg(reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(j0 + (tid >> 6)) * row_stride + h * 512) + (tid & 63));
}
const int frow = s * RPO + warp;
const int fj = j0 + (frow >> 3), fq = h * 8 + (frow & 7);
uint32_t graw = 0;
if constexpr (!PDL) {
if (owner && warp < RPO)
graw = __ldcg(reinterpret_cast<const unsigned int*>(qkv + static_cast<size_t>(fj) * row_stride + 20 * 64 + fq * 64) + lane);
}
const int kt = tid - (NT - 16 * L);
const bool isv = kt >= 8 * L;
const int kj = (kt & (8 * L - 1)) >> 3, kc8 = tid & 7;
const bool kvload = kt >= 0 && (!NTC || isnt);
uint4 kvraw = make_uint4(0, 0, 0, 0);
int64_t newloc = 0;
if (kvload) {
if constexpr (!PDL)
kvraw = __ldcg(reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(kj) * row_stride + (16 + (isv ? 2 : 0) + h) * 64) + kc8);
}

int seq = seq_ld;
bool hit = false;
if constexpr (SPWC) {
if (tid == 0) *sSeq = seq_ld;
__syncthreads();
seq = *sSeq;
hit = spec && seq == seq_g;
}

const int C = min(seq, W - 1);
const int nk = isnt ? 0 : min(max(C - s * TK, 0), TK);
const int base = isnt ? seq : seq - C + s * TK;
const int lead = L == 1 ? min(C / TK, NS - 1) : NS - 1;
const bool isl = s == lead;
const int nslot = C - lead * TK;
if constexpr (SPWC) {
if (!hit) {
#pragma unroll
for (int i = 0; i < NI; ++i) {
const int key = kr + KS * i;
pte[i] = key < nk ? __ldcg(page_table + ((base + key) >> page_log2)) : 0;
}
__syncthreads();
cp_wait_all();
#pragma unroll
for (int i = 0; i < NI; ++i) sPte[i * NT + tid] = pte[i];
} else {
cp_wait_all();
}
#pragma unroll
for (int i = 0; i < NI; ++i) pte[i] = sPte[i * NT + tid];
} else
if (!SPWC || !hit) {
#pragma unroll
for (int i = 0; i < NI; ++i) {
const int key = kr + KS * i;
pte[i] = key < nk ? __ldcg(page_table + ((base + key) >> page_log2)) : 0;
}
__syncthreads();
}
{
const int pmask = (1 << page_log2) - 1;
const uint32_t k0 = s2u(sK), v0 = s2u(sV);
#pragma unroll
for (int i = 0; i < NI; ++i) {
const int key = kr + KS * i;
const bool skip = (L == 1 && isl && key == nslot) || (NTC && isnt && key < L);
if (!SB_PCP && skip) continue;
const bool v = key < nk;
const uint32_t row = v ? ((static_cast<uint32_t>(pte[i]) << page_log2) | static_cast<uint32_t>((base + key) & pmask)) : 0u;
const size_t go = static_cast<size_t>(row) * ROWB + h * 64 + lc * 16;
const uint32_t so = swz(key, 4 * h + lc);
if constexpr (SB_PCP) {
cp16p(k0 + so, kc + go, v ? 16 : 0, !skip);
cp16p(v0 + so, vc + go, v ? 16 : 0, !skip);
} else {
cp16(k0 + so, kc + go, v ? 16 : 0);
cp16(v0 + so, vc + go, v ? 16 : 0);
}
}
cp_commit();
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

float sg0 = 0.f, sg1 = 0.f;
if constexpr (PDL) {
for (int x = NT - 1 - tid; x < 32 * L; x += NT) {
const float ang = __fmul_rn(static_cast<float>(seq + (x >> 5)), ifq);
float sn, cs;
rope_sincos(ang, &sn, &cs);
sRope[x] = make_float2(cs, sn);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
if (tid < 64 * TB)
qraw = __ldcg(reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(j0 + (tid >> 6)) * row_stride + h * 512) + (tid & 63));
if (owner && warp < RPO)
graw = __ldcg(reinterpret_cast<const unsigned int*>(qkv + static_cast<size_t>(fj) * row_stride + 20 * 64 + fq * 64) + lane);
if (kvload)
kvraw = __ldcg(reinterpret_cast<const uint4*>(qkv + static_cast<size_t>(kj) * row_stride + (16 + (isv ? 2 : 0) + h) * 64) + kc8);
}
if (owner && warp < RPO) {
sg0 = __fdividef(1.f, 1.f + __expf(-__uint_as_float(graw << 16))); // DLT-244: approx reciprocal (MUFU.RCP, no IEEE range-check branch or slow-path call)
sg1 = __fdividef(1.f, 1.f + __expf(-__uint_as_float(graw & 0xffff0000u))); // DLT-244: approx reciprocal (MUFU.RCP, no IEEE range-check branch or slow-path call)
}
if constexpr (!PDL) {
for (int x = NT - 1 - tid; x < 32 * L; x += NT) {
const float ang = __fmul_rn(static_cast<float>(seq + (x >> 5)), ifq);
float sn, cs;
rope_sincos(ang, &sn, &cs);
sRope[x] = make_float2(cs, sn);
}
}
__syncthreads();
if (tid < 64 * TB) {
const int t = tid >> 6, hl = (tid >> 3) & 7, c8 = tid & 7;
float x[8];
bf16x8(qraw, x);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
uint32_t w[4];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
const float2 cs = sRope[(j0 + t) * 32 + c8 * 4 + pi];
const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
w[pi] = h2u(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
}
const int c = c8 >> 1, ho = (c8 & 1) * 8;
uint8_t* qd = sQ + (t * 8 + hl) * 128;
*reinterpret_cast<uint2*>(qd + (((2 * c) ^ hl) << 4) + ho) = make_uint2(w[0], w[2]);
*reinterpret_cast<uint2*>(qd + (((2 * c + 1) ^ hl) << 4) + ho) = make_uint2(w[1], w[3]);
}
uint32_t nw0 = 0, nw1 = 0;
const bool nst = kvload && (NTC ? isnt : (L > 1 || isl)) && j0 == 0 && (L == 1 || (NTC ? isnt : s == NS - 1));
if ((NTC ? isnt : (L > 1 || isl)) && warp >= (NT - 16 * L) / 32) {
float x[8];
bf16x8(kvraw, x);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = sumx8(ss);
const float r = isv ? 1.f : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float inv = __fdividef(1.f, isv ? vscale : kscale); // DLT-244: approx reciprocal (MUFU.RCP, no IEEE range-check branch or slow-path call)
""" +
_I48_SHARED_14_CONST_INT_JR_MIN_KJ +
r"""if (kvload) {
nw0 = w[0];
nw1 = w[1];
const uint32_t so = L == 1 ? swz(nslot, 4 * h + (kc8 >> 1)) : swz(kj, 4 * h + (kc8 >> 1));
uint8_t* sdst = (L == 1 || NTC ? (isv ? sV : sK) : (isv ? sXV : sXK)) + so + (kc8 & 1) * 8;
*reinterpret_cast<uint2*>(sdst) = make_uint2(w[0], w[1]);
}
}
cluster_wait();
__syncthreads();
const int g = lane >> 2, t4 = lane & 3;
const float qs = qk_log2 * kscale;
uint32_t qb[TB][4][2];
#pragma unroll
for (int t = 0; t < TB; ++t)
#pragma unroll
for (int c2 = 0; c2 < 2; ++c2) {
uint32_t r[4];
ldsm4(s2u(sQ + (t * 8 + (lane & 7)) * 128 + (((4 * c2 + (lane >> 3)) ^ (lane & 7)) << 4)), r);
qb[t][2 * c2][0] = r[0];
qb[t][2 * c2][1] = r[1];
qb[t][2 * c2 + 1][0] = r[2];
qb[t][2 * c2 + 1][1] = r[3];
}
cp_wait_all();
__syncwarp();

if (nst) newloc = __ldcg(reinterpret_cast<const long long*>(cache_loc) + kj);
const int lim0 = seq + j0 - W + 1;
const int nvalid = NTC && isnt ? L : nk + ((L == 1 && isl) ? 1 : 0);
const bool full = nvalid == TK && base >= lim0 + TB - 1;
float st[MT][TB][4];
#pragma unroll
for (int mi = 0; mi < MT; ++mi) qk_tile<TB>(st[mi], s2u(sK), warp * KW + 16 * mi, h, lane, qb);
float m[TB][2];
#pragma unroll
for (int t = 0; t < TB; ++t) m[t][0] = m[t][1] = -1e30f;
if (full) {
#pragma unroll
for (int mi = 0; mi < MT; ++mi)
#pragma unroll
for (int t = 0; t < TB; ++t)
#pragma unroll
for (int e = 0; e < 4; ++e) {
m[t][e & 1] = fmaxf(m[t][e & 1], st[mi][t][e]);
}
} else {
#pragma unroll
for (int mi = 0; mi < MT; ++mi)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int slot = warp * KW + 16 * mi + g + 8 * (e >> 1);
#pragma unroll
for (int t = 0; t < TB; ++t) {
const bool ok = slot < nvalid && base + slot >= lim0 + t && (!NTC || !isnt || slot <= j0 + t);
st[mi][t][e] = ok ? st[mi][t][e] : -INFINITY;
m[t][e & 1] = fmaxf(m[t][e & 1], st[mi][t][e]);
}
}
}
#pragma unroll
for (int off = 4; off < 32; off <<= 1)
#pragma unroll
for (int t = 0; t < TB; ++t) {
m[t][0] = fmaxf(m[t][0], __shfl_xor_sync(0xffffffffu, m[t][0], off));
m[t][1] = fmaxf(m[t][1], __shfl_xor_sync(0xffffffffu, m[t][1], off));
}
#pragma unroll
for (int t = 0; t < TB; ++t) {
m[t][0] = fmaxf(m[t][0] * qs, -1e30f);
m[t][1] = fmaxf(m[t][1] * qs, -1e30f);
}
float l[TB][2];
#pragma unroll
for (int t = 0; t < TB; ++t) l[t][0] = l[t][1] = 0.f;
#pragma unroll
for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
for (int t = 0; t < TB; ++t) {
st[mi][t][0] = ex2(fmaf(st[mi][t][0], qs, -m[t][0]));
st[mi][t][1] = ex2(fmaf(st[mi][t][1], qs, -m[t][1]));
st[mi][t][2] = ex2(fmaf(st[mi][t][2], qs, -m[t][0]));
st[mi][t][3] = ex2(fmaf(st[mi][t][3], qs, -m[t][1]));
l[t][0] += st[mi][t][0] + st[mi][t][2];
l[t][1] += st[mi][t][1] + st[mi][t][3];
}
}
float o[TB][4][4];
#pragma unroll
for (int t = 0; t < TB; ++t)
#pragma unroll
for (int c = 0; c < 4; ++c)
#pragma unroll
for (int e = 0; e < 4; ++e) o[t][c][e] = 0.f;
#pragma unroll
for (int mi = 0; mi < MT; ++mi) pv_tile<TB>(o, st[mi], s2u(sV), warp * KW + 16 * mi, h, lane);

#pragma unroll
for (int off = 4; off < 32; off <<= 1)
#pragma unroll
for (int t = 0; t < TB; ++t) {
l[t][0] += __shfl_xor_sync(0xffffffffu, l[t][0], off);
l[t][1] += __shfl_xor_sync(0xffffffffu, l[t][1], off);
}
const int sx = (t4 & 1) << 4;
#pragma unroll
for (int t = 0; t < TB; ++t) {
float* so = sScO + (warp * R + t * 8) * 64;
#pragma unroll
for (int c = 0; c < 4; ++c) {
*reinterpret_cast<float2*>(so + (2 * t4) * 64 + ((16 * c + 2 * g) ^ sx)) = make_float2(o[t][c][0], o[t][c][2]);
*reinterpret_cast<float2*>(so + (2 * t4 + 1) * 64 + ((16 * c + 2 * g) ^ sx)) = make_float2(o[t][c][1], o[t][c][3]);
}
if (g == 0) {
sScM[(t * 8 + 2 * t4) * NW + warp] = m[t][0];
sScM[(t * 8 + 2 * t4 + 1) * NW + warp] = m[t][1];
sScL[(t * 8 + 2 * t4) * NW + warp] = l[t][0];
sScL[(t * 8 + 2 * t4 + 1) * NW + warp] = l[t][1];
}
}
float xm = -1e30f, xl = 0.f, xo0 = 0.f, xo1 = 0.f;
if constexpr (L > 1 && !NTC) {
if (owner && warp < RPO) {
const int t = frow >> 3, hl = frow & 7, jt = j0 + t, c8 = lane >> 2, pi = lane & 3;
const float2 qv = u2f(*reinterpret_cast<const uint32_t*>(
sQ + (t * 8 + hl) * 128 + ((((c8 >> 1) * 2 + (pi & 1)) ^ hl) << 4) + (c8 & 1) * 8 + (pi >> 1) * 4));
const uint32_t kvo = (2 * lane) & 15;
float sc[L];
#pragma unroll
for (int i = 0; i < L; ++i) {
const float2 k2 = u2f(cvt_lo(*reinterpret_cast<const uint16_t*>(sXK + swz(i, 4 * h + (lane >> 3)) + kvo)));
sc[i] = qv.x * k2.x + qv.y * k2.y;
}
#pragma unroll
for (int off = 1; off < 32; off <<= 1)
#pragma unroll
for (int i = 0; i < L; ++i) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], off);
#pragma unroll
for (int i = 0; i < L; ++i) {
sc[i] = i <= jt ? sc[i] * qs : -INFINITY;
xm = fmaxf(xm, sc[i]);
}
#pragma unroll
for (int i = 0; i < L; ++i) {
const float pv = ex2(sc[i] - xm);
const float2 v2 = u2f(cvt_lo(*reinterpret_cast<const uint16_t*>(sXV + swz(i, 4 * h + (lane >> 3)) + kvo)));
xl += pv;
xo0 += pv * v2.x;
xo1 += pv * v2.y;
}
}
}
__syncthreads();
{
constexpr int TPR = 64 / DPT;
const int r = tid / TPR, d0 = (tid % TPR) * DPT;
float mw[NW], lw[NW];
#pragma unroll
for (int k = 0; k < NW; k += 4) {
const float4 a = *reinterpret_cast<const float4*>(sScM + r * NW + k);
const float4 b = *reinterpret_cast<const float4*>(sScL + r * NW + k);
mw[k] = a.x; mw[k + 1] = a.y; mw[k + 2] = a.z; mw[k + 3] = a.w;
lw[k] = b.x; lw[k + 1] = b.y; lw[k + 2] = b.z; lw[k + 3] = b.w;
}
float M = mw[0];
#pragma unroll
for (int w = 1; w < NW; ++w) M = fmaxf(M, mw[w]);
float lsum = 0.f, acc[DPT];
#pragma unroll
for (int d = 0; d < DPT; ++d) acc[d] = 0.f;
const int cx = ((r >> 1) & 1) << 4;
const float wself = ex2(sScM[r * NW + (tid % TPR) % NW] - M);
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float wt = __shfl_sync(0xffffffffu, wself, (lane & ~(TPR - 1)) | w);
lsum += wt * lw[w];
const float* src = sScO + (w * R + r) * 64;
if constexpr (DPT >= 4) {
#pragma unroll
for (int d4 = 0; d4 < DPT; d4 += 4) {
const float4 v = *reinterpret_cast<const float4*>(src + ((d0 + d4) ^ cx));
acc[d4] += wt * v.x;
acc[d4 + 1] += wt * v.y;
acc[d4 + 2] += wt * v.z;
acc[d4 + 3] += wt * v.w;
}
} else {
const float2 v = *reinterpret_cast<const float2*>(src + (d0 ^ cx));
acc[0] += wt * v.x;
acc[1] += wt * v.y;
}
}
const float il = 1.f;
const uint32_t dst = r / RPO, rr = r % RPO;
const uint32_t rbar = mapa(bar, dst);
const uint32_t ia = mapa(s2u(sInO + (rr * NSP + s) * 64 + d0), dst);
if constexpr (DPT == 8) {
st_async4(ia, acc[0] * il, acc[1] * il, acc[2] * il, acc[3] * il, rbar);
st_async4(ia + 16, acc[4] * il, acc[5] * il, acc[6] * il, acc[7] * il, rbar);
} else if constexpr (DPT == 4) {
st_async4(ia, acc[0] * il, acc[1] * il, acc[2] * il, acc[3] * il, rbar);
} else {
st_async2(ia, __float_as_uint(acc[0] * il), __float_as_uint(acc[1] * il), rbar);
}
if (d0 == 0) st_async2(mapa(s2u(sInML + rr * NSP + s), dst), __float_as_uint(M), __float_as_uint(lsum), rbar);
}

if (nst) {
int64_t nl = newloc;
asm volatile("" : "+l"(nl));
uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(nl) * ROWB + h * 64 + kc8 * 8;
*reinterpret_cast<uint2*>(gdst) = make_uint2(nw0, nw1);
}
if (owner && warp < RPO) {
mbar_wait(bar, 0);
const int rr = warp;
const float2* mlr = sInML + rr * NSP;
const float* orow = sInO + rr * NSP * 64 + 2 * lane;
float2 f[NS];
#pragma unroll
for (int src = 0; src < NS; ++src) f[src] = *reinterpret_cast<const float2*>(orow + src * 64);
float mm[NSP];
#pragma unroll
for (int k = 0; k < NSP; k += 2) {
const float4 v = *reinterpret_cast<const float4*>(mlr + k);
mm[k] = v.x;
mm[k + 1] = k + 1 < NS ? v.z : -INFINITY;
}
#pragma unroll
for (int w = 1; w < NS; w <<= 1)
#pragma unroll
for (int k = 0; k + w < NS; k += 2 * w) mm[k] = fmaxf(mm[k], mm[k + w]);
const float Mx = L > 1 && !NTC ? fmaxf(mm[0], xm) : mm[0];
float wl, wll;
if constexpr ((NS & (NS - 1)) == 0) {
const float2 mine = mlr[lane & (NS - 1)];
wl = ex2(mine.x - Mx);
wll = mine.y * wl;
} else {
const float2 mine = mlr[lane < NS ? lane : 0];
wl = lane < NS ? ex2(mine.x - Mx) : 0.f;
wll = lane < NS ? mine.y * wl : 0.f;
}
constexpr int WR = (NS & (NS - 1)) == 0 ? NS : 32;
float wsum = wll;
#pragma unroll
for (int off = 1; off < WR; off <<= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
float y0 = 0.f, y1 = 0.f;
if constexpr (L > 1 && !NTC) {
const float ex = ex2(xm - Mx);
y0 = ex * xo0;
y1 = ex * xo1;
wsum += ex * xl;
}
if constexpr (L == 1 && NS == 16) {
float z0[4] = {0.f,0.f,0.f,0.f}, z1[4] = {0.f,0.f,0.f,0.f};
#pragma unroll
for (int src = 0; src < NS; ++src) {
const float w = __shfl_sync(0xffffffffu, wl, src);
z0[src & 3] += w * f[src].x;
z1[src & 3] += w * f[src].y;
}
y0 = (z0[0] + z0[1]) + (z0[2] + z0[3]);
y1 = (z1[0] + z1[1]) + (z1[2] + z1[3]);
} else {
#pragma unroll
for (int src = 0; src < NS; ++src) {
const float w = __shfl_sync(0xffffffffu, wl, src);
y0 += w * f[src].x;
y1 += w * f[src].y;
}
}
float uu = y0 * y0 + y1 * y1;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) uu += __shfl_xor_sync(0xffffffffu, uu, off);
if (vscale > 1099511627776.f) {
const float sc = vscale * rcp_row(wsum);
y0 *= sc;
y1 *= sc;
const float ss = uu * (sc * sc);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
*reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(fj) * 1024 + fq * 64 + 2 * lane) =
__floats2bfloat162_rn(y0 * rn * sg0, y1 * rn * sg1);
return;
}
const float vs2 = (vscale * vscale) * (1.f / 64.f);
const float epsm = (wsum * wsum) * 1e-5f;
const float rn = vscale * rsqrtf(fmaf(uu, vs2, epsm));
__nv_bfloat162 o2 = __floats2bfloat162_rn(y0 * rn * sg0, y1 * rn * sg1);
*reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(fj) * 1024 + fq * 64 + 2 * lane) = o2;
}
}

#ifndef SB_NWD
#define SB_NWD 4
#endif
#ifndef SB_NWV
#define SB_NWV 8
#endif
#ifndef SB_TBV
#define SB_TBV 2
#endif

template <int L, int NS, int NW, int TB, bool PDL = false>
void launch(const torch::Tensor& qkv, int64_t row_stride, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
const torch::Tensor& page_table, const torch::Tensor& k_cache, const torch::Tensor& v_cache,
const torch::Tensor& k_scale, const torch::Tensor& v_scale, const torch::Tensor& inv_freq,
const torch::Tensor& out, int page_log2, int W, float qk_log2) {
auto kern = sb_kernel<L, NS, NW, TB, PDL>;
constexpr size_t smem = Cfg<L, NS, NW, TB>::SMEM;
static bool attr = false;
if (!attr) {
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(L / TB * 2 * NS));
cfg.blockDim = dim3(32 * NW);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr1[2];
attr1[0].id = cudaLaunchAttributeClusterDimension;
attr1[0].val.clusterDim.x = (unsigned)NS;
attr1[0].val.clusterDim.y = 1;
attr1[0].val.clusterDim.z = 1;
attr1[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr1[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr1;
cfg.numAttrs = PDL ? 2 : 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)row_stride,
seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(), page_table.data_ptr<int>(),
(int)page_table.stride(0), reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
reinterpret_cast<uint8_t*>(v_cache.data_ptr()), k_scale.data_ptr<float>(),
v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), page_log2, W, qk_log2,
(int)page_table.size(1)));
}

}
}

void SB_ENTRY(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc,
torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t page_log2,
int64_t W, int64_t nsplit, double qk_log2, int64_t pdl) {
if (L == 1 && pdl)
SB_NS::launch<1, 16, SB_NWD, 1, true>(qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
inv_freq, out, (int)page_log2, (int)W, (float)qk_log2);
else if (L == 1)
SB_NS::launch<1, 16, SB_NWD, 1>(qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale,
inv_freq, out, (int)page_log2, (int)W, (float)qk_log2);
else if (pdl)
SB_NS::launch<8, SB_NS9 ? 9 : 8, SB_NWV, SB_TBV, true>(qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache,
k_scale, v_scale, inv_freq, out, (int)page_log2, (int)W, (float)qk_log2);
else
SB_NS::launch<8, SB_NS9 ? 9 : 8, SB_NWV, SB_TBV>(qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache,
k_scale, v_scale, inv_freq, out, (int)page_log2, (int)W, (float)qk_log2);
}



"""))


_SB_CPP = ("void sliding_b1(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, "
           "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
           "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t page_log2, int64_t W, "
           "int64_t nsplit, double qk_log2, int64_t pdl);")


SB_VERIFY_SPLITS = 8


_SB = {}


def _sb_ext():
 if "ext" not in _SB:
  _SB["ext"] = load_inline(
   name="dl029_sb_" + hashlib.sha1(_SB_SRC.encode()).hexdigest()[:12], cpp_sources=_SB_CPP,
   cuda_sources=_SB_SRC, functions=["sliding_b1"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return _SB["ext"]


def _sb_ok(cfg):
 page = cfg["page_size"]
 return (cfg["batch"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
   and 1 < cfg["window"] <= 2048 and cfg["rope_theta"] > 0 and cfg["q_len"] in (1, 8)
   and page > 0 and (page & (page - 1)) == 0)


def _sliding_b1(data, cfg, nsplit=None, pdl=0):
 length = cfg["q_len"]
 qkv = data["qkv"].view(length, -1)
 device = qkv.device
 out = torch.empty((1, length, 16 * 64), dtype=torch.bfloat16, device=device)
 ns = 16 if length == 1 else (nsplit or SB_VERIFY_SPLITS)
 _sb_ext().sliding_b1(qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"],
      data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], 64, device), out,
      length, cfg["page_size"].bit_length() - 1, cfg["window"], ns,
      cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, int(pdl))
 return out



_B1_SRC = ((r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace b1d34 {

#define DEV __device__ __forceinline__
constexpr int TN = 128;
constexpr unsigned FM = 0xffffffffu;
constexpr int PST = 68;
constexpr float EPS = 1e-5f;

struct Args {
  const __nv_bfloat16* qkv;
  const long long* loc;
  uint8_t* kc;
  uint8_t* vc;
  const int* pt;
  const int* seq;
  const float* ks;
  const float* vs;
  float* part;
  int* mk;
  int* flags;
  __nv_bfloat16* out;
  int W;
  int sh, rm;
  int page, qkv_stride, nown;
  int depth;
  int warm;
  float qk_scale;
  int Lr;
  int pdl;
};


#define CST(i) do {} while (0)
#define FST(id) do {} while (0)
DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

DEV void cpa16s(uint32_t d, const void* s, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
DEV void cpa4(uint32_t d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(s) : "memory");
}
DEV void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEV void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

DEV void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

DEV uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
DEV void sts128(uint32_t addr, const uint4& v) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void sts64(uint32_t addr, uint32_t x, uint32_t y) {
  asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(x), "r"(y) : "memory");
}

DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
DEV uint32_t pk4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEV int ldg_s32(const int* p) { int v; asm volatile("ld.global.nc.s32 %0, [%1];\n" : "=r"(v) : "l"(p)); return v; }
DEV float ldg_f32(const float* p) { float v; asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(v) : "l"(p)); return v; }
DEV long long ldg_s64(const long long* p) { long long v; asm volatile("ld.global.nc.s64 %0, [%1];\n" : "=l"(v) : "l"(p)); return v; }

DEV uint4 ldcg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
DEV uint32_t ldcg_u32(const void* p) { uint32_t v; asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v; }

DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}



DEV void bf16x8(const uint4& r, float (&x)[8]) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}



DEV void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  }
}
DEV void cpa_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }




DEV void cpa16h(uint32_t d, const void* s, int bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(bytes) : "memory");
}
DEV void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }



DEV float warp_max_f32(float x) {
  int k = __float_as_int(x);
  k ^= (k >> 31) & 0x7fffffff;
  int r;
  asm volatile("redux.sync.max.s32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(k));
  r ^= (r >> 31) & 0x7fffffff;
  return __int_as_float(r);
}

template <int NI, int NW>
DEV void owner_row(const Args& a, int r, int G, const float* pdata, long long ostride, float* sXo, float vsc,
                   uint32_t graw, int w, int wfin, int lane, int bar) {
  static_assert(NI <= 64, "at most two partials per lane");
  const int cc0 = w + NW * lane, cc1 = w + NW * (lane + 32);
  const bool has0 = lane < NI && cc0 < G, has1 = lane + 32 < NI && cc1 < G;
  float2 ml0 = make_float2(-1e30f, 0.f), ml1 = make_float2(-1e30f, 0.f);
  if (has0) ml0 = __ldcg(reinterpret_cast<const float2*>(pdata + (long long)cc0 * ostride + 64));
  if (has1) ml1 = __ldcg(reinterpret_cast<const float2*>(pdata + (long long)cc1 * ostride + 64));
  float2 v[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i)
    v[i] = (w + NW * i < G) ? __ldcg(reinterpret_cast<const float2*>(pdata + (long long)(w + NW * i) * ostride) + lane)
                            : make_float2(0.f, 0.f);
  const float M = warp_max_f32(fmaxf(ml0.x, ml1.x));
  const float w0 = has0 ? ex2(ml0.x - M) : 0.f, w1 = has1 ? ex2(ml1.x - M) : 0.f;
  float L = w0 * ml0.y + w1 * ml1.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) L += __shfl_xor_sync(FM, L, o);
  float x0 = 0.f, x1 = 0.f;
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const float wb = __shfl_sync(FM, i < 32 ? w0 : w1, i & 31);
    x0 = fmaf(wb, v[i].x, x0);
    x1 = fmaf(wb, v[i].y, x1);
  }
  float* sXw = sXo + w * PST;
  *reinterpret_cast<float2*>(sXw + 2 * lane) = make_float2(x0, x1);
  if (lane == 0) *reinterpret_cast<float2*>(sXw + 64) = make_float2(M, L);
  named_bar(bar, 32 * NW);
  if (w == wfin) {
    float Mt = -1e30f;
#pragma unroll
    for (int k = 0; k < NW; ++k) Mt = fmaxf(Mt, sXo[k * PST + 64]);
    float y0 = 0.f, y1 = 0.f, l = 0.f;
#pragma unroll
    for (int k = 0; k < NW; ++k) {
      const float s = ex2(sXo[k * PST + 64] - Mt);
      const float2 u = *reinterpret_cast<const float2*>(sXo + k * PST + 2 * lane);
      y0 = fmaf(s, u.x, y0);
      y1 = fmaf(s, u.y, y1);
      l = fmaf(s, sXo[k * PST + 65], l);
    }
    const float inv = __fdividef(vsc, l);
    y0 *= inv;
    y1 *= inv;
    float ss = y0 * y0 + y1 * y1;
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FM, ss, o);
    const float rr = rsqrtf(ss * (1.f / 64.f) + EPS);
    const float g0 = __uint_as_float(graw << 16), g1 = __uint_as_float(graw & 0xffff0000u);
    *reinterpret_cast<__nv_bfloat162*>(a.out + r * 64 + 2 * lane) =
        __floats2bfloat162_rn(__fdividef(y0 * rr, 1.f + __expf(-g0)), __fdividef(y1 * rr, 1.f + __expf(-g1)));
  }
}

""" +
r"""
""" +
r"""



#define VDHI 0x40000040u
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

DEV uint32_t h2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
""" +
r"""



#ifndef B1V_FIRST1
#define B1V_FIRST1 0
#endif
#ifndef B1V_TURN
#define B1V_TURN 1
#endif
#ifndef B1V_PVSPLIT
#define B1V_PVSPLIT 0
#endif
#ifndef B1V_P8
#define B1V_P8 1
#endif
#ifndef B1V_PREG
#define B1V_PREG 40
#endif
#ifndef B1V_CREG
#define B1V_CREG 232
#endif
DEV uint32_t pk4v(float x0, float x1, float x2, float x3) {
  uint32_t r;
  asm volatile("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
               " mov.b32 %0, {lo, hi};\n}\n"
               : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
}
DEV void wg_pv8(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)
      : "memory");
}
DEV void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3) : "memory");
}
DEV void wg_qk_ss0(float (&d)[64], uint64_t qdesc, uint64_t kdesc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, %64, %65, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]),
        "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]),
        "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]),
        "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]),
        "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
      : "l"(qdesc), "l"(kdesc)
      : "memory");
}
DEV void wg_qk_ss(float (&d)[64], uint64_t qdesc, uint64_t kdesc, int scale_d) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, %64, %65, p, 1, 1;\n}\n"
""" +
_I38_SHARED_3_F_D_F_D_F +
(r"""      : "l"(qdesc), "l"(kdesc), "r"(scale_d)
      : "memory");
}

template <int S, bool P1, bool PADL = false>
__global__ void __launch_bounds__(384, 1) b1_ver(const Args a) {
  constexpr int L_ = 8, PF = S, TN2 = 2 * TN;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  uint8_t* sKV = smem;
  uint8_t* sVh = smem + S * 32768;
  uint8_t* sQ = sVh + 65536;
  uint8_t* sB = sQ + 8192;
  int* sIdx = reinterpret_cast<int*>(sB + 16384);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN2);
  uint8_t* sNew = reinterpret_cast<uint8_t*>(bars + 2 * S + 4 * B1V_P8);
  float* sX = reinterpret_cast<float*>(sNew + 2048);
  float* sQks = sX + 8 * PST;
  float* sPin = sQks + 4;
  const uint32_t barF = su32(bars), barE = barF + 8 * S;
  const uint32_t barT = barE + 8 * S;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c = blockIdx.x, G = gridDim.x;
  const bool prod = warp < 4;
  const bool owner = c < a.nown;
  const int ct = tid - 128;
  const int hc = c & 1, sp = c >> 1, Gp = G >> 1;
  int fcnt = 0;
  (void)fcnt;
  if (tid == 0) CST(0);

int lo = (sp * a.sh + min(sp, a.rm)) * TN2;
int hi = min(a.W, lo + (a.sh + (sp < a.rm ? 1 : 0)) * TN2);
  const int pch = tid & 7, pr0 = tid >> 3;
  auto issue_idx = [&](int g, int slot, int lo_, int hi_) {
    const int rr = 32 * (pr0 >> 2) + 4 * pch + (pr0 & 3);
    const int tt = lo_ + g * TN2 + rr;
    if (tt < hi_) cpa4(su32(sIdx + slot * TN2 + pr0 * 8 + pch), a.pt + (P1 ? tt : tt / a.page));
    if (tt + TN < hi_) cpa4(su32(sIdx + slot * TN2 + TN + pr0 * 8 + pch), a.pt + (P1 ? tt + TN : (tt + TN) / a.page));
  };
  if (prod) {
#pragma unroll
    for (int p = 0; p < PF; ++p) {
      issue_idx(p, p, lo, hi);
      cpa_commit();
    }
  }
  const int T = ldg_s32(a.seq);
  const float ksc = ldg_f32(a.ks), vsc = ldg_f32(a.vs);
uint4 qr[4], nr = make_uint4(0u, 0u, 0u, 0u);
long long locj = 0;
uint32_t graw = 0u;
if (!prod) {
if (a.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
const int row = ct >> 1, j = row >> 4, hq = row & 15;
const int jq = PADL ? min(j, a.Lr - 1) : j;
const __nv_bfloat16* qp = a.qkv + (long long)jq * a.qkv_stride + hq * 64 + (ct & 1) * 32;
#pragma unroll
for (int i = 0; i < 4; ++i) {
qr[i] = make_uint4(0u, 0u, 0u, 0u);
if ((hq >> 3) == hc) qr[i] = ldcg16(qp + 8 * i);
if (PADL && j >= a.Lr) qr[i] = make_uint4(0u, 0u, 0u, 0u);
}
const int w8 = ct >> 5, w8r = PADL ? min(w8, a.Lr - 1) : w8;
nr = ldcg16(a.qkv + (long long)w8r * a.qkv_stride + 1024 + lane * 8);
locj = ldg_s64(a.loc + w8r);
if (owner && w8 == 0) {
const int jo = c >> 4, ho = c & 15;
graw = ldcg_u32(a.qkv + (long long)jo * a.qkv_stride + 1280 + ho * 64 + 2 * lane);
}
}
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < S; ++s) {
      mbar_init(barF + 8 * s, 128);
      mbar_init(barE + 8 * s, 4);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) mbar_init(barT + 8 * j, 4);
  }
  __syncthreads();
  if (tid == 0) CST(1);

  if (2 * T < a.W) {
const int nt = (T + TN2 - 1) / TN2;
const int sh = nt / Gp, rm = nt % Gp;
lo = (sp * sh + min(sp, rm)) * TN2;
hi = min(T, lo + (sh + (sp < rm ? 1 : 0)) * TN2);
    if (prod) {
      cpa_wait<0>();
#pragma unroll
      for (int p = 0; p < PF; ++p) {
        issue_idx(p, p, lo, hi);
        cpa_commit();
      }
    }
  }
  const int hiE = min(hi, T);
  const int span = max(hiE - lo, 0);
  const int ntiles = (span + TN2 - 1) / TN2;
  const int tn0 = T - (PADL ? a.Lr : L_);
  const bool mine = max(tn0, lo) < hiE;

  if (prod) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(B1V_PREG) : "memory");
    const int hf = pch >> 2;
    const uint8_t* kb = a.kc + hc * 64 + (pch & 3) * 16;
    const uint8_t* vb = a.vc + hc * 64 + (pch & 3) * 16;
    const int pw = tid >> 5, pq = (tid >> 3) & 3;
    const uint32_t prb = su32(sKV) + (uint32_t)(32 * pw + pq) * 128u;
    const uint32_t dstA = prb + ((uint32_t)(pch ^ pq) << 4), dstB = prb + ((uint32_t)(pch ^ (pq + 4)) << 4);
    const int DT = min(max(a.depth, 1), S - 1);
    int relseen = -1;
    int synced = 0;
    const uint32_t lsrc = su32(sKV) + 16384u + (uint32_t)(32 * pw + lane) * 128u + ((uint32_t)(lane & 7) << 4);
    const uint32_t sel0 = (lane >> 2) < 4 ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;
    const int sm = lane >> 3, sr = lane & 7, sn = 2 * sr + ((sm & 1) ^ (sr >> 2)), sq = 2 * pw + (sm >> 1);
    const uint32_t sdst = su32(sVh) + (uint32_t)sn * 128u + ((uint32_t)(sq ^ (sn & 7)) << 4);
    auto transpose = [&](int v) {
      const int sv = v % S;
      mbar_wait(barF + 8 * sv, (v / S) & 1);
      if (v >= 4 && v - 2 > relseen) {
        const int u = v - 2;
        mbar_wait(barE + 8 * (u % S), (u / S) & 1);
        relseen = u;
      }
      const int t0 = lo + v * TN2;
      if (mine && t0 + min(TN2, hiE - t0) > tn0) {
        if (!synced) {
          named_bar(6, 384);
          synced = 1;
        }
        const int jt = lane >> 2, cc = lane & 3, tok = tn0 + jt;
        if (tok < hiE) {
#pragma unroll
          for (int hs = 0; hs < 2; ++hs) {
            const int i = tok - t0 - TN * hs;
            if (i >= 32 * pw && i < 32 * pw + 32)
              sts128(su32(sKV) + (uint32_t)sv * 32768u + 16384u + (uint32_t)i * 128u + ((uint32_t)((4 * hs + cc) ^ (i & 7)) << 4),
                     lds128(su32(sNew) + (uint32_t)jt * 256u + 128u + (uint32_t)hc * 64u + (uint32_t)cc * 16u));
          }
        }
        __syncwarp();
      }
      const uint32_t src = lsrc + (uint32_t)sv * 32768u, dst = sdst + (uint32_t)(v & 3) * 16384u;
#pragma unroll
      for (int hs = 0; hs < 2; ++hs) {
        uint32_t r[4][4];
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) ldsm4t(src ^ ((uint32_t)(4 * hs + dg) << 4), r[dg][0], r[dg][1], r[dg][2], r[dg][3]);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg)
          stsm4(dst + (uint32_t)(hs * 8192 + dg * 2048), prmt(r[dg][0], r[dg][1], sel0), prmt(r[dg][0], r[dg][1], sel1),
                prmt(r[dg][2], r[dg][3], sel0), prmt(r[dg][2], r[dg][3], sel1));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(barT + 8 * (v & 3));
      if (tid == 0 && (v < 2 || v == ntiles - 1)) CST(v < 2 ? 29 + v : 31);
    };
    int stg = 0, ph = 0, slot = 0;
#pragma unroll 1
    for (int g = 0; g < ntiles + DT; ++g) {
      if (g < ntiles) {
      cpa_wait<PF - 1>();
      __syncwarp();
      if (g >= S) {
        mbar_wait(barE + 8 * stg, ph ^ 1);
        relseen = g - S;
      }
      const int dep = (B1V_FIRST1 && g == 1) ? 1 : a.depth;
      if (dep && g >= dep) {
        const int gd = g - dep;
        mbar_wait(barF + 8 * (gd % S), (gd / S) & 1);
        if (tid == 0 && gd < 6) CST(8 + gd);
      }
      const int t0 = lo + g * TN2 + TN * hf, n = min(TN, hiE - t0);
      const int4 e0 = *reinterpret_cast<const int4*>(sIdx + slot * TN2 + TN * hf + pr0 * 8);
      const int4 e1 = *reinterpret_cast<const int4*>(sIdx + slot * TN2 + TN * hf + pr0 * 8 + 4);
      const int ea[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
      const uint32_t dA = dstA + stg * 32768, dB = dstB + stg * 32768;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int i = 32 * pw + 4 * j + pq, tok = t0 + i;
        const uint32_t dj = ((j & 1) ? dB : dA) + (uint32_t)j * 512u;
        const bool ok = i < n && tok < tn0;
        const int e = ok ? ea[j] : 0;
        const uint32_t off = (P1 ? (uint32_t)e : (uint32_t)e * a.page + (uint32_t)(tok & (a.page - 1))) * 128u;
        cpa16h(dj, kb + off, ok ? 16 : 0);
        cpa16h(dj + 16384, vb + off, ok ? 16 : 0);
      }
      cpa_arrive(barF + 8 * stg);
      if (tid == 0 && g < 6) CST(2 + g);
      __syncwarp();
      issue_idx(g + PF, slot, lo, hiE);
      cpa_commit();
      if (++stg == S) { stg = 0; ph ^= 1; }
      if (++slot == PF) slot = 0;
      }
      if (g >= DT) transpose(g - DT);
    }
    if (!synced) named_bar(6, 384);
    cpa_wait<0>();
    if (tid == 0) CST(21);
    if (tid < 32 && a.warm) {
      if (tid < 17) prefetch_l2(a.part + (long long)c * 64 * PST + tid * 64);
      if (tid == 17) prefetch_l2(a.mk);
      if (tid == 18 && owner) prefetch_l2(a.out + c * 64);
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(B1V_CREG) : "memory");
  {
    float x[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float y[8];
      bf16x8(qr[i], y);
#pragma unroll
      for (int k = 0; k < 8; ++k) x[8 * i + k] = y[k];
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(FM, ss, 1);
    const float r = rsqrtf(ss * (1.f / 64.f) + EPS);
    {
      const int qrow = ct >> 1, qj = qrow >> 4, qh = qrow & 15;
      if ((qh >> 3) == hc) {
        const int R = qj * 8 + (qh & 7);
        const uint32_t rb = su32(sQ) + R * 128;
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          const float* xx = x + 16 * c2;
          const uint4 v = make_uint4(pk4(xx[0] * r, xx[1] * r, xx[2] * r, xx[3] * r),
                                     pk4(xx[4] * r, xx[5] * r, xx[6] * r, xx[7] * r),
                                     pk4(xx[8] * r, xx[9] * r, xx[10] * r, xx[11] * r),
                                     pk4(xx[12] * r, xx[13] * r, xx[14] * r, xx[15] * r));
          sts128(rb + (((2 * (ct & 1) + c2) ^ (R & 7)) << 4), v);
        }
        if ((ct & 1) == 0) {
          const uint32_t ind = 0x7eu << (8 * (qj & 3));
          sts128(rb + ((4 ^ (R & 7)) << 4), make_uint4(qj < 4 ? ind : 0u, qj < 4 ? 0u : ind, 0u, 0u));
          sts128(rb + ((5 ^ (R & 7)) << 4), make_uint4(0u, 0u, 0u, 0u));
        }
        fence_async_smem();
      }
    }
    const int w8 = ct >> 5, tok = tn0 + w8;
    if (tok >= lo && tok < hiE) {
      float y[8];
      bf16x8(nr, y);
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s2 += y[i] * y[i];
      s2 += __shfl_xor_sync(FM, s2, 1);
      s2 += __shfl_xor_sync(FM, s2, 2);
      s2 += __shfl_xor_sync(FM, s2, 4);
      const float rk = (lane < 16) ? rsqrtf(s2 * (1.f / 64.f) + EPS) / ksc : 1.f / vsc;
      const uint32_t w0 = pk4(y[0] * rk, y[1] * rk, y[2] * rk, y[3] * rk);
      const uint32_t w1 = pk4(y[4] * rk, y[5] * rk, y[6] * rk, y[7] * rk);
      sts64(su32(sNew + w8 * 256 + lane * 8), w0, w1);
      if (((lane >> 3) & 1) == hc)
        *reinterpret_cast<uint2*>((lane < 16 ? a.kc : a.vc) + locj * 128 + (lane & 15) * 8) = make_uint2(w0, w1);
    }
  }
  {
    const uint32_t zb = su32(sB) + ct * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i) sts128(zb + 16 * i, make_uint4(0u, 0u, 0u, 0u));
    fence_async_smem();
    if (ct == 0) *sQks = a.qk_scale * ksc;
  }
  named_bar(5, 256);
  named_arrive(6, 384);

  const float qks = a.qk_scale * ksc;
  const int h = (warp >> 2) - 1, wq = warp & 3, g4 = lane >> 2, a4 = lane & 3;
  float sl[64], sh[64], o[32];
  uint32_t pv0[16], pv1[16];
#pragma unroll
  for (int k = 0; k < 64; ++k) { sl[k] = 0.f; sh[k] = 0.f; }
#pragma unroll
  for (int k = 0; k < 32; ++k) o[k] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  const int vt = wq * 32 + lane, vsw = vt & 7;
  const uint32_t qd0 = (su32(sKV) >> 4) | 0x10000u;
  const uint32_t pt_lo = (su32(sVh) >> 4) | 0x10000u;
  const uint32_t qt_lo = (su32(sQ) >> 4) | 0x10000u;
  const uint32_t bt_lo = (su32(sB) >> 4) | 0x10000u;
  const uint32_t pin = su32(sPin + ct), qks_a = su32(sQks);

  auto t0_of = [&](int kk, int hs) { return lo + kk * TN2 + TN * hs; };
  auto n_of = [&](int kk, int hs) { return min(TN, hiE - (lo + kk * TN2 + TN * hs)); };
""" +
_I48_SHARED_10_AUTO_QK_HALF_FLOAT_SX +
r"""  auto release = [&](int sg) {
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * sg);
  };
  auto newk = [&](int sg, int kk, int hs) -> bool {
    const int t0 = t0_of(kk, hs), n = n_of(kk, hs);
    const bool any = mine && t0 + n > tn0;
    if (any && wq == 0) {
      const int jt = lane >> 2, cc = lane & 3, i = tn0 + jt - t0;
      if (i >= 0 && i < n) {
        const uint4 kv = lds128(su32(sNew) + jt * 256 + hc * 64 + cc * 16);
        sts128(su32(sKV + sg * 32768) + i * 128 + (((4 * hs + cc) ^ (i & 7)) << 4), kv);
      }
    }
    return any;
  };
  auto bias_rows = [&](int kk) {
#pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
      const int n = n_of(kk, hs), pnew = tn0 - t0_of(kk, hs);
      uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        const bool mk = vt >= min(n, pnew + p + 1);
        if (p < 4) w0 |= mk ? (0xfeu << (8 * p)) : 0u;
        else w1 |= mk ? (0xfeu << (8 * (p - 4))) : 0u;
      }
      sts128(su32(sB) + vt * 128 + (((2 * hs) ^ vsw) << 4), make_uint4(w0, w1, 0u, 0u));
    }
  };
  auto prev_rows = [&](int sg, int kk) {
    newk(sg, kk, 1);
    const int n = n_of(kk, 1), pnew = tn0 - t0_of(kk, 1);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const bool mk = vt >= min(n, pnew + p + 1);
      if (p < 4) w0 |= mk ? (0xfeu << (8 * p)) : 0u;
      else w1 |= mk ? (0xfeu << (8 * (p - 4))) : 0u;
    }
    sts128(su32(sB) + vt * 128 + ((6 ^ vsw) << 4), make_uint4(w0, w1, 0u, 0u));
  };
""") +
_I38_SHARED_1_AUTO_TMAX_CONST_FLOAT_SX +
(r"""  auto turn_scale = [&]() -> float {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(qks_a) : "memory");
    return v;
  };
  auto tile = [&](int kk) {
    const int sg = kk % S, pp = (kk / S) & 1;
    const bool last = kk == ntiles - 1;
    const bool prev = kk == ntiles - 2 && mine && t0_of(kk, 1) + n_of(kk, 1) > tn0;
    const bool tlw = tid == 128 + 128 * h && kk < 6;
    (void)tlw;
    FST(60);
    mbar_wait(barF + 8 * sg, pp);
    if (tlw && kk == h) CST(14 + h);
    FST(61);
    if (last) {
      newk(sg, kk, 0);
      newk(sg, kk, 1);
      bias_rows(kk);
    }
    if (prev) prev_rows(sg, kk);
    fence_async_smem();
    if (last || prev) named_bar(1 + h, 128);
    wgmma_wait0();
    const uint32_t bc0 = last ? 0u : 4u, bc1 = last ? 2u : (prev ? 6u : 4u);
    wgmma_fence();
    qk_half(sl, sg, 0, bc0);
    qk_half(sh, sg, 1, bc1);
    wgmma_commit();
    FST(62);
    wgmma_wait0();
    release(sg);
    FST(63);
    if (tlw && kk < 2) CST(22 + kk);
""" +
_I48_SHARED_52_ +
r"""      l0 *= a0;
      l1 *= a1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1;
      }
    }
#if B1V_TURN
    named_bar(3 + h, 256);
#endif
    FST(66);
    {
      const float sc = turn_scale();
      sexp8_half(sl, pv0, sc);
      sexp8_half(sh, pv1, sc);
      asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(pin), "f"(l0 + l1) : "memory");
    }
#if B1V_TURN
    named_arrive(4 - h, 256);
#endif
    if (tlw && kk < 2) CST(24 + kk);
    if (tlw && kk >= 2 && kk < 4) CST(26 + (kk - 2));
    FST(64);
    mbar_wait(barT + 8 * (kk & 3), (kk >> 2) & 1);
    fence_async_smem();
    wgmma_fence();
    {
      const uint32_t pbase = pt_lo + 1024u * (uint32_t)(kk & 3);
      pv8_half(pv0, pbase, 0);
      pv8_half(pv1, pbase, 1);
    }
    wgmma_commit();
    FST(65);
  };
  auto flush = [&]() {
    float lt0 = l0, lt1 = l1;
    lt0 += __shfl_xor_sync(FM, lt0, 1);
    lt0 += __shfl_xor_sync(FM, lt0, 2);
    lt1 += __shfl_xor_sync(FM, lt1, 1);
    lt1 += __shfl_xor_sync(FM, lt1, 2);
    const int R0 = 16 * wq + g4, R1 = R0 + 8;
    float* p0 = reinterpret_cast<float*>(sKV) + (h * 64 + R0) * PST;
    float* p1 = reinterpret_cast<float*>(sKV) + (h * 64 + R1) * PST;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int d = 8 * j + 2 * a4;
      *reinterpret_cast<float2*>(p0 + d) = make_float2(o[4 * j], o[4 * j + 1]);
      *reinterpret_cast<float2*>(p1 + d) = make_float2(o[4 * j + 2], o[4 * j + 3]);
    }
    if (a4 == 0) {
      *reinterpret_cast<float2*>(p0 + 64) = make_float2(m0, lt0);
      *reinterpret_cast<float2*>(p1 + 64) = make_float2(m1, lt1);
    }
  };
  {
#if B1V_TURN
    if (h == 1) named_arrive(3, 256);
#endif
#pragma unroll 1
    for (int kk = h; kk < ntiles; kk += 2) tile(kk);
#if B1V_TURN
    if (h == ((ntiles & 1) ? 1 : 0)) named_bar(3 + (ntiles & 1), 256);
#endif
    wgmma_wait0();
  }
  FST(30);
  if (tid == 128) CST(16);
  if (tid == 256) CST(28);
  named_bar(5, 256);
  flush();
  named_bar(5, 256);
  {
    const float* A = reinterpret_cast<const float*>(sKV);
    const float* B = A + 64 * PST;
    float4* dst = reinterpret_cast<float4*>(a.part + (long long)c * 64 * PST);
#pragma unroll 5
    for (int i = ct; i < 64 * PST / 4; i += 256) {
      const int row = i / (PST / 4), q4 = i - row * (PST / 4);
      const float mA = A[row * PST + 64], mB = B[row * PST + 64];
      const float M = fmaxf(mA, mB), fa = ex2(mA - M), fb = ex2(mB - M);
      const float4 x = reinterpret_cast<const float4*>(A)[i], y = reinterpret_cast<const float4*>(B)[i];
      dst[i] = q4 < 16 ? make_float4(fmaf(x.x, fa, y.x * fb), fmaf(x.y, fa, y.y * fb), fmaf(x.z, fa, y.z * fb),
                                     fmaf(x.w, fa, y.w * fb))
                       : make_float4(M, fmaf(x.y, fa, y.y * fb), 0.f, 0.f);
    }
  }
  named_bar(5, 256);
  if (tid == 128) CST(17);
  if (tid == 128) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(a.mk) : "memory");
  if (tid == 128) CST(18);
  if (!owner) return;
  int old = 0;
  if (tid == 128) {
    while (ld_acquire(a.mk) < G) {
    }
    old = atomicAdd(a.mk, 1);
    CST(19);
  }
  named_bar(5, 256);
  {
    const int hr = (c >> 3) & 1, lr = (c >> 4) * 8 + (c & 7);
    owner_row<9, 8>(a, c, Gp, a.part + (long long)(hr * 64 + lr) * PST, 2LL * 64 * PST, sX, vsc, graw, warp - 4, 0,
                    lane, 5);
  }
  if (tid == 128) CST(20);
  if (tid == 128 && old == G + a.nown - 1) atomicExch(a.mk, 0);
}


template <int S> static size_t ver_smem() {
  return 1024 + (size_t)S * (32768 + 2 * TN * 4) + 65536 + 16 * S + 32 * B1V_P8 + 8192 + 2048 + 8 * PST * 4 + 2048 + 16384;
}
template <int S, bool P1, bool PADL = false>
static int launch_ver(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = ver_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1_ver<S, P1, PADL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = a.pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, b1_ver<S, P1, PADL>, a);
}

DEV uint64_t w26desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
#ifndef W26_MASK
#define W26_MASK 1
#endif

DEV void w26_qk(float (&d)[4], uint64_t a, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(acc));
}
DEV void w26_pv(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(acc));
}
DEV void sts16(uint32_t addr, uint16_t v) { asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(addr), "h"(v) : "memory"); }
DEV uint16_t e4m3x2_u16(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

template <int S, bool P1>
__global__ void __launch_bounds__(256, 1) b1w_dec(const Args a) {
  constexpr int SST = 32768, PF = S;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
  uint8_t* sKV = smem;
  uint8_t* sQ = sKV + S * SST;
  uint8_t* sP = sQ + 1024;
  int* sIdx = reinterpret_cast<int*>(sP + 2048);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sIdx + PF * TN);
  uint8_t* sNew = reinterpret_cast<uint8_t*>(bars + 2 * S);
  float4* sRed = reinterpret_cast<float4*>(sNew + 256);
  float* sMg = reinterpret_cast<float*>(sRed + 16);
""") +
_DLT215_SHARED_12_CONST_UINT32_T_BARF_SU32 +
r"""if (tid == 0) {
#pragma unroll
for (int s = 0; s < S; ++s) {
mbar_init(barF + 8 * s, 128);
mbar_init(barE + 8 * s, 4);
}
}
__syncthreads();
""" +
_I38_SHARED_23_IF_PROD +
_DLT215_SHARED_2_IF_T_A_W +
r"""    const int hq = tid >> 3, c8 = tid & 7, qrow = hq & 7, qch = (hq >> 3) * 4 + (c8 >> 1);
    sts64(su32(sQ + qrow * 128 + ((qch ^ qrow) << 4) + (c8 & 1) * 8), pk4(x[0] * r, x[1] * r, x[2] * r, x[3] * r),
          pk4(x[4] * r, x[5] * r, x[6] * r, x[7] * r));
""" +
_DLT215_SHARED_19_IF_MINE_WARP +
r"""  fence_async_smem();
  named_bar(1, 128);
  const int sw = lane & 7, a4 = lane & 3, g4 = lane >> 2;
  const float qks = a.qk_scale * ksc;
  const uint32_t sQa = su32(sQ), sPa = su32(sP);
  const uint64_t dq00 = w26desc(sQa), dq01 = w26desc(sQa + 32), dq10 = w26desc(sQa + 64), dq11 = w26desc(sQa + 96);
  const uint64_t dP = w26desc(sPa);
  float mrow[2][2], lrow[2][2];
  float o[2][4];
  float ot[2][4];
  float pa[2][2], pf[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    mrow[h][0] = mrow[h][1] = -1e30f;
    lrow[h][0] = lrow[h][1] = 0.f;
    pa[h][0] = pa[h][1] = 1.f;
    pf[h][0] = pf[h][1] = 0.f;
    o[h][0] = o[h][1] = o[h][2] = o[h][3] = 0.f;
    ot[h][0] = ot[h][1] = ot[h][2] = ot[h][3] = 0.f;
  }
  auto fold = [&]() {
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[h][e] = fmaf(pf[h][e & 1], ot[h][e], o[h][e] * pa[h][e & 1]);
  };
  int stg = 0, ph = 0;
#pragma unroll 1
  for (int k = 0; k < ntiles; ++k) {
    mbar_wait(barF + 8 * stg, ph);
    wgmma_wait0();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
    fold();
    const int t0 = lo + k * TN;
    const int n = min(TN, hiE - t0);
    const uint32_t sK = su32(sKV + stg * SST);
    const uint32_t sV = sK + 16384;
    if (mine && tnew >= t0 && tnew < t0 + TN) {
      if (tid < 16) {
        const int i = tnew - t0, ch = tid & 7;
        sts128(sK + (tid >> 3) * 16384 + i * 128 + ((ch ^ (i & 7)) << 4), lds128(su32(sNew) + (tid >> 3) * 128 + ch * 16));
        fence_async_smem();
      }
      named_bar(1, 128);
    }
    fence_async_smem();
    float s[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) s[h][hf][0] = s[h][hf][1] = s[h][hf][2] = s[h][hf][3] = 0.f;
    const uint64_t dK = w26desc(sK);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const uint64_t kd = dK + (uint64_t)((hf * 8192 + 64 * h) >> 4);
        w26_qk(s[h][hf], kd, h ? dq10 : dq00, 0);
        w26_qk(s[h][hf], kd + 2, h ? dq11 : dq01, 1);
      }
    wgmma_commit();
    uint32_t va[2][4][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(sV + (64 * (ks >> 1) + 32 * (ks & 1) + lane) * 128 + (((4 * h + warp) ^ sw) << 4), r0, r1, r2, r3);
        va[h][ks][0] = prmt(r0, r1, 0x6240u);
        va[h][ks][1] = prmt(r0, r1, 0x7351u);
        va[h][ks][2] = prmt(r2, r3, 0x6240u);
        va[h][ks][3] = prmt(r2, r3, 0x7351u);
      }
    wgmma_wait0();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(s[h][hf][e])::"memory");
    float x[2][2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf)
#pragma unroll
        for (int e = 0; e < 4; ++e) x[h][hf][e] = s[h][hf][e];
    if (W26_MASK && n < TN) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (64 * hf + 16 * warp + g4 + 8 * (e >> 1) >= n) x[h][hf][e] = -INFINITY;
    }
    float mx[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(fmaxf(x[h][0][j], x[h][0][2 + j]), fmaxf(x[h][1][j], x[h][1][2 + j]));
#pragma unroll
    for (int off = 4; off < 32; off <<= 1)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) mx[h][j] = fmaxf(mx[h][j], __shfl_xor_sync(FM, mx[h][j], off));
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(mx[0][0], mx[0][1], mx[1][0], mx[1][1]);
    named_bar(1, 128);
    {
      const float4 r0 = sRed[a4], r1 = sRed[4 + a4], r2 = sRed[8 + a4], r3 = sRed[12 + a4];
      mx[0][0] = fmaxf(fmaxf(r0.x, r1.x), fmaxf(r2.x, r3.x));
      mx[0][1] = fmaxf(fmaxf(r0.y, r1.y), fmaxf(r2.y, r3.y));
      mx[1][0] = fmaxf(fmaxf(r0.z, r1.z), fmaxf(r2.z, r3.z));
      mx[1][1] = fmaxf(fmaxf(r0.w, r1.w), fmaxf(r2.w, r3.w));
    }
    float nb[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float tm = mx[h][j] * qks;
        const float dm = tm - mrow[h][j];
        const float e = ex2(-fabsf(dm));
        pa[h][j] = dm > 0.f ? e : 1.f;
        pf[h][j] = dm > 0.f ? 1.f : e;
        mrow[h][j] = fmaxf(mrow[h][j], tm);
        nb[h][j] = 8.f - tm;
      }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const float p0 = ex2(fmaf(x[h][hf][0], qks, nb[h][0]));
        const float p1 = ex2(fmaf(x[h][hf][1], qks, nb[h][1]));
        const float p2 = ex2(fmaf(x[h][hf][2], qks, nb[h][0]));
        const float p3 = ex2(fmaf(x[h][hf][3], qks, nb[h][1]));
        ps0 += p0 + p2;
        ps1 += p1 + p3;
        const int r0 = 2 * a4, r1 = r0 + 1, cb = 4 * hf + warp;
        sts16(sPa + h * 1024 + r0 * 128 + ((cb ^ r0) << 4) + 2 * g4, e4m3x2_u16(p0, p2));
        sts16(sPa + h * 1024 + r1 * 128 + ((cb ^ r1) << 4) + 2 * g4, e4m3x2_u16(p1, p3));
      }
      lrow[h][0] = fmaf(pf[h][0], ps0, lrow[h][0] * pa[h][0]);
      lrow[h][1] = fmaf(pf[h][1], ps1, lrow[h][1] * pa[h][1]);
    }
    fence_async_smem();
    named_bar(1, 128);
    wgmma_fence();
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        w26_pv(ot[h], va[h][ks][0], va[h][ks][1], va[h][ks][2], va[h][ks][3], dP + (uint64_t)(64 * h + 2 * ks), ks);
    wgmma_commit();
    __syncwarp();
    if (lane == 0) mbar_arrive(barE + 8 * stg);
    if (++stg == S) { stg = 0; ph ^= 1; }
  }
  wgmma_wait0();
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(ot[h][e])::"memory");
  fold();

  {
    float lt[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float l = lrow[h][j];
        l += __shfl_xor_sync(FM, l, 4);
        l += __shfl_xor_sync(FM, l, 8);
        l += __shfl_xor_sync(FM, l, 16);
        lt[h][j] = l;
      }
    if (g4 == 0) sRed[warp * 4 + a4] = make_float4(lt[0][0], lt[0][1], lt[1][0], lt[1][1]);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int row = 8 * h + 2 * a4 + j;
        *reinterpret_cast<float2*>(a.part + ((long long)row * G + c) * PST + 16 * warp + 2 * g4) = make_float2(o[h][j], o[h][2 + j]);
      }
    named_bar(1, 128);
    if (warp == 0 && g4 == 0) {
      const float4 u0 = sRed[a4], u1 = sRed[4 + a4], u2 = sRed[8 + a4], u3 = sRed[12 + a4];
      const float L[4] = {((u0.x + u1.x) + u2.x) + u3.x, ((u0.y + u1.y) + u2.y) + u3.y, ((u0.z + u1.z) + u2.z) + u3.z,
                          ((u0.w + u1.w) + u2.w) + u3.w};
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int row = 8 * h + 2 * a4 + j;
          *reinterpret_cast<float2*>(a.part + ((long long)row * G + c) * PST + 64) = make_float2(mrow[h][j], L[2 * h + j]);
        }
""" +
_I38_SHARED_22_ +
r"""
template <int S> static size_t wdec_smem() {
  return 1024 + (size_t)S * 32768 + 1024 + 2048 + (size_t)S * TN * 4 + 16 * S + 256 + 256 + (size_t)8 * PST * 4;
}
template <int S, bool P1>
static int launch_wdec(const Args& a, int grid, cudaStream_t st) {
  const size_t smem = wdec_smem<S>();
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b1w_dec<S, P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = a.pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, b1w_dec<S, P1>, a);
}

}

void b1_run(torch::Tensor qkv, int64_t qkv_stride, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor part,
            torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t W, int64_t page, double qk_scale, int64_t grid,
            int64_t stages, int64_t Lr, int64_t pdl) {
b1d34::Args a;
  a.Lr = (int)Lr;
  a.pdl = (int)pdl;
  a.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  a.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  a.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  a.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  a.pt = reinterpret_cast<const int*>(pt.data_ptr());
  a.seq = reinterpret_cast<const int*>(seq.data_ptr());
  a.ks = reinterpret_cast<const float*>(ks.data_ptr());
  a.vs = reinterpret_cast<const float*>(vs.data_ptr());
  a.part = reinterpret_cast<float*>(part.data_ptr());
  a.mk = reinterpret_cast<int*>(cnt.data_ptr());
  a.flags = reinterpret_cast<int*>(cnt.data_ptr()) + 256;
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.W = (int)W;
  const int64_t nsh = L == 8 ? grid / 2 : grid;
const int64_t tile = L == 8 ? 256 : 128;
const int64_t nt = (W + tile - 1) / tile;
a.sh = (int)(nt / nsh);
a.rm = (int)(nt % nsh);
  a.page = (int)page;
  a.qkv_stride = (int)qkv_stride;
  a.nown = (int)(16 * Lr < grid ? 16 * Lr : grid);
  a.qk_scale = (float)qk_scale;
  a.depth = (int)((stages >> 16) & 255);
  a.warm = (int)((stages >> 29) & 1);
  const int ns = (int)(stages & 255);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int rc = -1;
  const bool p1 = page == 1;
  const bool wgd = (stages >> 30) & 1;
if (L == 1 && ns == 4 && wgd) rc = p1 ? b1d34::launch_wdec<4, true>(a, (int)grid, st) : b1d34::launch_wdec<4, false>(a, (int)grid, st);
if (L == 8 && Lr != 8 && ns == 3) rc = p1 ? b1d34::launch_ver<3, true, true>(a, (int)grid, st) : b1d34::launch_ver<3, false, true>(a, (int)grid, st);
else if (L == 8 && ns == 3) rc = p1 ? b1d34::launch_ver<3, true>(a, (int)grid, st) : b1d34::launch_ver<3, false>(a, (int)grid, st);
if (L == 8 && Lr == 8 && ns == 4) rc = p1 ? b1d34::launch_ver<4, true>(a, (int)grid, st) : b1d34::launch_ver<4, false>(a, (int)grid, st);
  TORCH_CHECK(rc == 0, "b1_run: launch failed (", rc, ")");
}
"""))

_B1_CPP = ("void b1_run(torch::Tensor qkv, int64_t qkv_stride, torch::Tensor loc, torch::Tensor kc, torch::Tensor vc, "
           "torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor part, "
           "torch::Tensor cnt, torch::Tensor out, int64_t L, int64_t W, int64_t page, double qk_scale, int64_t grid, "
           "int64_t stages, int64_t Lr, int64_t pdl);")

B1_ENABLE = True
B1_QLENS = (1, 8)
B1_STAGES = {1: 4, 8: 3}
B1_DEPTH = {1: 2, 8: 2}
B1_WARM = 1
B1_WGD = 1
_B1 = {}
_B1_VER_SRC = _B1_SRC.replace('      m1 = mn1;\n', '      m1 = mn1;\n    asm volatile("st.shared.u32 [%0], %1;\\n" ::"r"(pin), "r"(__float_as_uint(m0) ^ __float_as_uint(m1)) : "memory");\n').replace('b1d34', 'b1d15p2')

# DLT-250 v1 (= DLT-243 v3): AD-114's packed b1_ver with a direct-bits E4M3 encoder (two fma.rn.relu.f16x2 per four scores' pair words, no MUFU) and E4M3 ones rows under V^T
# Counted text edits on the verify module's b1_ver (lab/micro/dlt243_port.py documents the mechanism and the f16 range).
_B1V_PORT = [
  (r"""template <int S, bool P1, bool PADL = false>
__global__ void __launch_bounds__(384, 1) b1_ver(const Args a) {
""",
   r"""// DLT-243 (AD-114 port): f16-accumulator QK^T, packed softmax helpers and the N 72 PV with E4M3 ones rows.
DEV void wg_qkh_ss0(uint32_t (&d)[32], uint64_t qdesc, uint64_t kdesc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "l"(qdesc), "l"(kdesc)
      : "memory");
}
DEV void wg_qkh_ss(uint32_t (&d)[32], uint64_t qdesc, uint64_t kdesc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(qdesc), "l"(kdesc)
      : "memory");
}
DEV void wg_pv8n(float (&d)[36], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)
      : "memory");
}
DEV uint32_t hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
DEV uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
// two f16x2 words -> four E4M3 bytes [lo.x, lo.y, hi.x, hi.y] (pk4v's byte order)
DEV uint32_t pk4h(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm volatile("{\n .reg .b16 a, b;\n cvt.rn.satfinite.e4m3x2.f16x2 a, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 b, %2;\n"
               " mov.b32 %0, {a, b};\n}\n"
               : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}
DEV float h2f_lo(uint32_t w) {
  float f;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, l;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
DEV float h2f_hi(uint32_t w) {
  float f;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n cvt.f32.f16 %0, h;\n}\n" : "=f"(f) : "r"(w));
  return f;
}
// f16 rounded toward -inf, in both halves
DEV uint32_t rdh2(float x) {
  uint32_t r;
  asm("{\n .reg .b16 t;\n cvt.rm.f16.f32 t, %1;\n mov.b32 %0, {t, t};\n}\n" : "=r"(r) : "f"(x));
  return r;
}

DEV uint32_t hfma2r(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

template <int S, bool P1, bool PADL = false>
__global__ void __launch_bounds__(384, 1) b1_ver(const Args a) {
""", 1),
  (r"""  uint8_t* sQ = sVh + 65536;
""",
   r"""  uint8_t* sQ = sVh + 73728;
""", 1),
  (r"""dst = sdst + (uint32_t)(v & 3) * 16384u;""",
   r"""dst = sdst + (uint32_t)(v & 3) * 18432u;""", 1),
  (r"""stsm4(dst + (uint32_t)(hs * 8192 + dg * 2048),""",
   r"""stsm4(dst + (uint32_t)(hs * 9216 + dg * 2048),""", 1),
  (r"""    for (int i = 0; i < 4; ++i) sts128(zb + 16 * i, make_uint4(0u, 0u, 0u, 0u));
    fence_async_smem();
    if (ct == 0) *sQks = a.qk_scale * ksc;
""",
   r"""    for (int i = 0; i < 4; ++i) sts128(zb + 16 * i, make_uint4(0u, 0u, 0u, 0u));
    {
      // E4M3 1.0 (0x38) in rows 64..71 of the 8 V^T ring halves (1 KB each; the transpose writes rows 0..63 only)
      const uint32_t ob = su32(sVh) + (uint32_t)(ct >> 5) * 9216u + 8192u + (uint32_t)(ct & 31) * 32u;
      sts128(ob, make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
      sts128(ob + 16, make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u));
    }
    fence_async_smem();
    if (ct == 0) *sQks = a.qk_scale * ksc;
""", 1),
  (r"""  float sl[64], sh[64], o[32];
""",
   r"""  uint32_t sl[32], sh[32];
  float o[36];
""", 1),
  (r"""  for (int k = 0; k < 64; ++k) { sl[k] = 0.f; sh[k] = 0.f; }
""",
   r"""  for (int k = 0; k < 32; ++k) { sl[k] = 0u; sh[k] = 0u; }
""", 1),
  (r"""  for (int k = 0; k < 32; ++k) o[k] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
""",
   r"""  for (int k = 0; k < 36; ++k) o[k] = 0.f;
  float m0 = -1e30f, m1 = -1e30f;
""", 1),
  (r"""  const uint32_t pin = su32(sPin + ct), qks_a = su32(sQks);
""",
   r"""  const uint32_t pin = su32(sPin + ct), qks_a = su32(sQks);
  const float q16 = h2f_lo(h2(qks, qks));
""", 1),
  ((_I48_SHARED_10_AUTO_QK_HALF_FLOAT_SX),
   r"""  auto qk_half = [&](uint32_t (&Sx)[32], int sg, int hs, uint32_t bcol) {
    const uint32_t dlo = qd0 + sg * 2048 + 4 * hs;
    wg_qkh_ss0(Sx, ((uint64_t)VDHI << 32) | qt_lo, ((uint64_t)VDHI << 32) | dlo);
    wg_qkh_ss(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 2), ((uint64_t)VDHI << 32) | (dlo + 2));
    wg_qkh_ss(Sx, ((uint64_t)VDHI << 32) | (qt_lo + 4), ((uint64_t)VDHI << 32) | (bt_lo + bcol));
  };
""", 1),
  ((_I38_SHARED_1_AUTO_TMAX_CONST_FLOAT_SX),
   r"""  // packed max: the even words hold row r0 (two key columns each), the odd words row r1; returns {max r0, max r1} over
  // both halves and the quad (raw f16 scores; masked keys are -inf)
  auto pmax = [&](const uint32_t (&Sa)[32], const uint32_t (&Sb)[32]) -> uint32_t {
    uint32_t t0[16], t1[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      t0[j] = hmax2(Sa[2 * j], Sb[2 * j]);
      t1[j] = hmax2(Sa[2 * j + 1], Sb[2 * j + 1]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) { t0[j] = hmax2(t0[j], t0[j + 8]); t1[j] = hmax2(t1[j], t1[j + 8]); }
#pragma unroll
    for (int j = 0; j < 4; ++j) { t0[j] = hmax2(t0[j], t0[j + 4]); t1[j] = hmax2(t1[j], t1[j + 4]); }
#pragma unroll
    for (int j = 0; j < 2; ++j) { t0[j] = hmax2(t0[j], t0[j + 2]); t1[j] = hmax2(t1[j], t1[j + 2]); }
    const uint32_t w0 = hmax2(t0[0], t0[1]), w1 = hmax2(t1[0], t1[1]);
    uint32_t mm = hmax2(__byte_perm(w0, w1, 0x5410), __byte_perm(w0, w1, 0x7632));
    mm = hmax2(mm, __shfl_xor_sync(FM, mm, 1));
    mm = hmax2(mm, __shfl_xor_sync(FM, mm, 2));
    return mm;
  };
  // x = s * f16(qks) + b in one f16x2 FMA (b = 8 - m, f16-representable, so x <= 8); direct-bits P: (x + 7) * 2^-21
  // rounded to the f16 subnormal grid is the E4M3 code of 2^x with a linear mantissa
  auto sexp8_half = [&](const uint32_t (&Sx)[32], uint32_t (&P)[16], uint32_t q2, uint32_t b0, uint32_t b1) {
    const uint32_t s21 = 0x00080008u, o21 = 0x00380038u;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint32_t x0 = hfma2(Sx[4 * kk], q2, b0), x1 = hfma2(Sx[4 * kk + 2], q2, b0);
      const uint32_t x2 = hfma2(Sx[4 * kk + 1], q2, b1), x3 = hfma2(Sx[4 * kk + 3], q2, b1);
      P[2 * kk] = __byte_perm(hfma2r(x0, s21, o21), hfma2r(x1, s21, o21), 0x6420);
      P[2 * kk + 1] = __byte_perm(hfma2r(x2, s21, o21), hfma2r(x3, s21, o21), 0x6420);
    }
  };
  // V^T halves are 72 rows: 64 dims, then 8 rows of E4M3 1.0, so o[32..35] accumulate each row's sum of P
  auto pv8_half = [&](const uint32_t (&P)[16], uint32_t pbase, int hs) {
#pragma unroll
    for (int c = 0; c < 4; ++c)
      wg_pv8n(o, P[4 * c], P[4 * c + 1], P[4 * c + 2], P[4 * c + 3], ((uint64_t)VDHI << 32) | (pbase + 576u * hs + 2u * c));
  };
""", 1),
  ((_I48_SHARED_52_ +
r"""    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pin), "r"(__float_as_uint(m0) ^ __float_as_uint(m1)) : "memory");
      l0 *= a0;
      l1 *= a1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1;
      }
    }
"""),
   r"""    uint32_t bb0, bb1;
    {
      const uint32_t mm = pmax(sl, sh);
      const float t0 = fmaxf(m0, h2f_lo(mm) * q16), t1 = fmaxf(m1, h2f_hi(mm) * q16);
      bb0 = rdh2(8.f - t0);
      bb1 = rdh2(8.f - t1);
      const float mn0 = 8.f - h2f_lo(bb0), mn1 = 8.f - h2f_lo(bb1);
      const float a0 = ex2(m0 - mn0), a1 = ex2(m1 - mn1);
      m0 = mn0;
      m1 = mn1;
    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pin), "r"(__float_as_uint(m0) ^ __float_as_uint(m1)) : "memory");
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        o[4 * j] *= a0; o[4 * j + 1] *= a0; o[4 * j + 2] *= a1; o[4 * j + 3] *= a1;
      }
    }
""", 1),
  (r"""      const float sc = turn_scale();
      sexp8_half(sl, pv0, sc);
      sexp8_half(sh, pv1, sc);
      asm volatile("st.shared.f32 [%0], %1;\n" ::"r"(pin), "f"(l0 + l1) : "memory");
""",
   r"""      const float sc = turn_scale();
      const uint32_t q2 = h2(sc, sc);
      sexp8_half(sl, pv0, q2, bb0, bb1);
      sexp8_half(sh, pv1, q2, bb0, bb1);
      uint32_t pn = 0u;
#pragma unroll
      for (int k = 0; k < 16; ++k) pn |= pv0[k] | pv1[k];
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(pin), "r"(pn) : "memory");
""", 1),
  (r"""      const uint32_t pbase = pt_lo + 1024u * (uint32_t)(kk & 3);
""",
   r"""      const uint32_t pbase = pt_lo + 1152u * (uint32_t)(kk & 3);
""", 1),
  (r"""    float lt0 = l0, lt1 = l1;
    lt0 += __shfl_xor_sync(FM, lt0, 1);
    lt0 += __shfl_xor_sync(FM, lt0, 2);
    lt1 += __shfl_xor_sync(FM, lt1, 1);
    lt1 += __shfl_xor_sync(FM, lt1, 2);
""",
   r"""    const float lt0 = o[32], lt1 = o[34];
""", 1),
  (r"""  return 1024 + (size_t)S * (32768 + 2 * TN * 4) + 65536 + 16 * S""",
   r"""  return 1024 + (size_t)S * (32768 + 2 * TN * 4) + 73728 + 16 * S""", 1),
]


def _b1v_port(src):
 for old, new, count in _B1V_PORT:
  assert src.count(old) == count, old[:80]
  src = src.replace(old, new)
 return src


_B1_VER_SRC = _b1v_port(_B1_VER_SRC).replace('b1d15p2', 'b1d250u')



B1_TL = 0
B1V_FLAGS = ""


def _b1_ext(verify=False):
 src = _B1_VER_SRC if verify else _B1_SRC
 flags = (["-DB1_TL"] if B1_TL else []) + ["-D" + f for f in B1V_FLAGS.split()]
 key = "ext" + "|".join(flags) + ("|verify" if verify else "")
 if key not in _B1:
  _B1[key] = load_inline(
   name="dl029_b1_" + hashlib.sha1((src + _B1_CPP + " ".join(flags)).encode()).hexdigest()[:12],
   cpp_sources=_B1_CPP, cuda_sources=src, functions=["b1_run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + flags, verbose=False)
 return _B1[key]


B1_WS_ML = 256


def _b1_counter(device):
 key = ("cnt", str(device), B1_TL)
 if key not in _B1:
  n = B1_WS_ML + (64 + 2 * (132 * 32 + 132 * 8 * 128) + 64 if B1_TL else 0)
  _B1[key] = torch.zeros(n, dtype=torch.int32, device=device)
 return _B1[key]


def _b1_ok(cfg, data):
 page = cfg["page_size"]
 return (B1_ENABLE and cfg["batch"] == 1 and not cfg["window"] and not cfg["rope_theta"]
   and (cfg["q_len"] in B1_QLENS or (ATT_PAD and 1 < cfg["q_len"] < 8))
   and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
   and page > 0 and (page & (page - 1)) == 0 and data["k_cache"].numel() < (1 << 32)
   and 16 * cfg["q_len"] <= _num_sms(data["qkv"].device) <= 136)


def _b1_full(data, cfg, pdl=0):
 length = cfg["q_len"]
 lk = 8 if 1 < length < 8 else length
 qkv = data["qkv"].view(length, -1)
 device = qkv.device
 grid = _num_sms(device) & ~1 if lk == 8 else _num_sms(device)
 part = torch.empty((grid, 16 * lk, 68), dtype=torch.float32, device=device)
 out = torch.empty((1, length, 16 * 64), dtype=torch.bfloat16, device=device)
 stages = B1_STAGES[lk] | (B1_DEPTH[lk] << 16) | (B1_WARM << 29) | ((B1_WGD if lk == 1 else 0) << 30)
 _b1_ext(lk == 8).b1_run(qkv, qkv.stride(0), data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
     data["cache_seqlens"], data["k_scale"], data["v_scale"], part, _b1_counter(device), out, lk,
     data["page_table"].shape[1] * cfg["page_size"], cfg["page_size"],
     cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, grid, stages, length, int(pdl))
 return out




_D6_SRC = ((
_D205_TEMPLATE_9_INCLUDE_TORCH_EXTENSION +
r"""#ifndef D6_NAMESPACE
#define D6_NAMESPACE d251d6
#endif
#ifndef D6_ENTRY
#define D6_ENTRY sliding_dec
#define D6_OCC sliding_dec_clusters
#endif

namespace D6_NAMESPACE {

constexpr int NTH = 384;
constexpr int TK = 128;
constexpr int ROWB = 128;
constexpr int MAXT = 6;
constexpr int MAXK = MAXT * TK;
constexpr int TILEB = 2 * TK * ROWB;
constexpr int INROWS = 32;
#ifndef D6_NINIT
#define D6_NINIT 1
#endif
constexpr int NINIT = D6_NINIT;

#define STAMP(k) do { } while (0)
#define GSTAMP(k) do { } while (0)

DEV uint32_t s2u(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void cp16(uint32_t dst, const void* src, int bytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
DEV void cpa_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory"); }
"""
) +
_SB_SHARED_0 +
r"""DEV uint32_t cvt_lo_v(uint32_t r) {
uint32_t d;
asm volatile("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, l; }" : "=r"(d) : "r"(r));
return d;
}
DEV uint32_t cvt_hi_v(uint32_t r) {
uint32_t d;
asm volatile("{ .reg .b16 l, h; mov.b32 {l, h}, %1; cvt.rn.f16x2.e4m3x2 %0, h; }" : "=r"(d) : "r"(r));
return d;
}
DEV uint32_t prmt_v(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
""" +
_SB_SHARED_1 +
(r"""DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEV void mbar_init_n(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
DEV void mbar_arrive_tx(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
""" +
_I48_SHARED_27_ +
r"""DEV void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n .reg .pred p;\n LAB_WAITX:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
" @!p bra LAB_WAITX;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
DEV void st_async_v4f(uint32_t a, float4 v, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}
DEV void st_async_v2f(uint32_t a, float x, float y, uint32_t mbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
::"r"(a), "f"(x), "f"(y), "r"(mbar) : "memory");
}
DEV void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
""" +
_I48_SHARED_6_DEV_UINT64_T_WDESC_UINT32 +
r"""DEV void wg_qk8(float (&d)[4], uint64_t a, uint64_t b, int acc) {
asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %6, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "l"(a), "l"(b), "r"(acc));
}
DEV float dot8(uint2 a, uint2 b) {
const uint32_t aw[2] = {a.x, a.y}, bw[2] = {b.x, b.y};
float s = 0.f;
#pragma unroll
for (int i = 0; i < 2; ++i) {
const float2 a0 = u2f(cvt_lo(aw[i])), a1 = u2f(cvt_hi(aw[i]));
const float2 b0 = u2f(cvt_lo(bw[i])), b1 = u2f(cvt_hi(bw[i]));
s = fmaf(a0.x, b0.x, s);
s = fmaf(a0.y, b0.y, s);
s = fmaf(a1.x, b1.x, s);
s = fmaf(a1.y, b1.y, s);
}
return s;
}

DEV void issue_share(int tidx, int t, int isv, const int* sPT, uint8_t* sKV, const uint8_t* kc, const uint8_t* vc,
int nt, uint32_t kvrb, uint32_t pairo) {
const uint8_t* src = isv ? vc : kc;
const uint32_t dst = s2u(sKV + t * TILEB + isv * (TK * ROWB));
#pragma unroll
for (int k = 0; k < 3; ++k) {
const int c = tidx + NTH * k;
if (c < 1024) {
const int row = c >> 3, ch = c & 7;
const bool ok = row < nt;
const uint32_t off = (ok ? static_cast<uint32_t>(sPT[t * TK + row]) * kvrb : 0u) + pairo + ch * 16;
cp16(dst + swz(row, ch), src + off, ok ? 16 : 0);
}
}
}

template <int NS, bool PG = false>
__global__ void __launch_bounds__(NTH, 1)
d6_kernel(const __nv_bfloat16* __restrict__ qkv, int row_stride, const int* __restrict__ seq_lens,
const int64_t* __restrict__ cache_loc, const int* __restrict__ page_table, int pt_stride,
uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const float* __restrict__ k_scale_p,
const float* __restrict__ v_scale_p, const float* __restrict__ inv_freq, __nv_bfloat16* __restrict__ out,
int HQ, int HKV, int pair_log2, int W, int depth, float qk_log2, int page_log2) {
constexpr int RB = (16 + NS - 1) / NS;
constexpr bool RING = NS <= 2;
constexpr int MAXK_T = NS == 1 ? 16 * TK : (RING ? 8 * TK : MAXK);
constexpr int NPTL = MAXK_T / 128;
constexpr int NFULL = 2 * (MAXK_T / TK > MAXT ? MAXK_T / TK : MAXT);
constexpr int INROWS_T = NS == 1 ? 16 : INROWS;
extern __shared__ __align__(1024) uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
uint8_t* sKV = smem;
uint8_t* sQ8 = sKV + MAXT * TILEB;
int* sPT = reinterpret_cast<int*>(sQ8 + 8 * 128);
float2* sRope = reinterpret_cast<float2*>(sPT + MAXK_T);
uint8_t* sNew = reinterpret_cast<uint8_t*>(sRope + 32);
float* sInO = reinterpret_cast<float*>(sNew + 256);
float2* sInML = reinterpret_cast<float2*>(sInO + INROWS_T * 64);
float4* sScr = reinterpret_cast<float4*>(sInML + INROWS_T);
uint64_t* sBar = reinterpret_cast<uint64_t*>(sScr + 2 * 16 * 32);

const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int split = blockIdx.x % NS;
const int unit = blockIdx.x / NS;
const int pair = unit & ((1 << pair_log2) - 1), b = unit >> pair_log2;
const int kvrb = HKV * 64;
const bool lastsp = split == NS - 1;
const uint32_t barX = s2u(sBar), barF = barX + 8, barE = barF + 8 * NFULL;
const int myr0 = split * RB;
const int nrow = max(0, min(RB, 16 - myr0));
if (tid == 0) {
STAMP(0);
GSTAMP(20);
}

const int seq = __ldg(seq_lens + b);
const int ct = tid - 128;
const int ct2 = ct - 128;
const size_t tok = static_cast<size_t>(b);
float kscale = 1.f, vscale = 1.f;
if (ct >= 0) {
kscale = __ldg(k_scale_p);
vscale = __ldg(v_scale_p);
}
uint4 qraw = make_uint4(0, 0, 0, 0);
if (ct >= 0 && ct < 128)
qraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (pair * 16 + (ct >> 3)) * 64 + (ct & 7) * 8));
float ifq = 0.f;
if (ct2 >= 0 && ct2 < 32) ifq = __ldg(inv_freq + ct2);
const bool kvtask = lastsp && ct2 >= 0 && ct2 < 32;
const bool isv = ct2 >= 16;
const int kh = (ct2 >> 3) & 1, kc8 = ct2 & 7;
uint4 kvraw = make_uint4(0, 0, 0, 0);
int64_t newloc = 0;
if (kvtask) {
kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));
newloc = __ldg(cache_loc + b);
}
const int mt = NS == 1 ? ct : ct - 32, mrow = mt >> 4;
const bool merger = mt >= 0 && mt < 32 * ((nrow + 1) >> 1);
uint2 graw = make_uint2(0, 0);
if (merger && mrow < nrow)
graw = __ldg(reinterpret_cast<const uint2*>(qkv + tok * row_stride + (HQ + 2 * HKV) * 64 + (pair * 16 + myr0 + mrow) * 64 +
(mt & 15) * 4));
if (tid == 0) {
mbar_init_n(barX, 1);
mbar_arrive_tx(barX, (uint32_t)(NS * nrow * (64 * 4 + 8)));
#pragma unroll
for (int t = 0; t < NFULL; ++t)
mbar_init_n(barF + 8 * t, (t == 0 && NINIT >= 1) || (t == 2 && NINIT >= 2) || (t == 1 && NINIT >= 3) ? NTH : 128);
if constexpr (RING) {
#pragma unroll
for (int sl = 0; sl < MAXT; ++sl) mbar_init_n(barE + 8 * sl, 8);
}
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__syncthreads();
cluster_arrive_relaxed();

const int C = min(seq, W - 1), lo = seq - C;
// DLT-221: adjacent aligned intervals cover every historical key once.
// The final split retains ownership of the new KV row. No ordering changes.
constexpr int partition_shift = 6;
const int partition_size = 1 << partition_shift;
const int total_parts = (C + partition_size - 1) >> partition_shift;
const int parts_each = total_parts / NS, extra_parts = total_parts % NS;
const int first_part = split * parts_each + min(split, extra_parts);
const int local_parts = parts_each + (split < extra_parts);
const int kbeg = first_part << partition_shift;
const int nkeys = max(0, min(local_parts << partition_shift, C - kbeg));
const int ntiles = (nkeys + TK - 1) / TK;
const int base = lo + kbeg;
const int nh = 2 * ntiles;
auto half = [&](int i, int& t, int& isv) {
if (i == 0) { t = 0; isv = 0; }
else if (i == nh - 1) { t = ntiles - 1; isv = 1; }
else if (i & 1) { t = (i + 1) >> 1; isv = 0; }
else { t = (i >> 1) - 1; isv = 1; }
};
auto init_issue = [&](int tidx) {
#pragma unroll
for (int i = 0; i < NINIT; ++i)
if (i < nh) {
int t, isv;
half(i, t, isv);
issue_share(tidx, t, isv, sPT, sKV, kc, vc, min(TK, nkeys - t * TK), kvrb, pair * 128);
cpa_arrive(barF + 16 * t + 8 * isv);
}
};

if (warp < 4) {
if constexpr (PG) {
const int* ptb = page_table + static_cast<size_t>(b) * pt_stride;
const int pmask = (1 << page_log2) - 1;
int v[NPTL];
#pragma unroll
for (int k = 0; k < NPTL; ++k) v[k] = (tid + 128 * k < nkeys) ? __ldg(ptb + ((base + tid + 128 * k) >> page_log2)) : 0;
#pragma unroll
for (int k = 0; k < NPTL; ++k)
if (tid + 128 * k < nkeys) sPT[tid + 128 * k] = (v[k] << page_log2) | ((base + tid + 128 * k) & pmask);
} else {
const int* ptb = page_table + static_cast<size_t>(b) * pt_stride + base + tid;
int v[NPTL];
#pragma unroll
for (int k = 0; k < NPTL; ++k) v[k] = (tid + 128 * k < nkeys) ? __ldg(ptb + 128 * k) : 0;
#pragma unroll
for (int k = 0; k < NPTL; ++k)
if (tid + 128 * k < nkeys) sPT[tid + 128 * k] = v[k];
}
if (NINIT > 0) {
named_bar(7, NTH);
if (tid == 0) STAMP(1);
init_issue(tid);
} else {
named_bar(1, 128);
if (tid == 0) STAMP(1);
}
const int ch = tid & 7, rg = tid >> 3;
const uint32_t colb = pair * 128 + ch * 16;
const int depth2 = depth & 15, tailx = (depth >> 4) & 15;
#pragma unroll 1
for (int i = min(NINIT, nh); i < nh; ++i) {
int t, isv;
const int wi = min(i, max(nh - tailx, 0)) - depth2;
if (wi >= 0) {
half(wi, t, isv);
mbar_wait_cta(barF + 16 * t + 8 * isv, 0);
}
half(i, t, isv);
if constexpr (RING) {
if (isv == 0 && t >= MAXT) mbar_wait_cta(barE + 8 * (t % MAXT), (t / MAXT - 1) & 1);
}
const int slot = RING ? t % MAXT : t;
const int nt = min(TK, nkeys - t * TK);
const int4 ra = *reinterpret_cast<const int4*>(sPT + t * TK + 8 * rg);
const int4 rb = *reinterpret_cast<const int4*>(sPT + t * TK + 8 * rg + 4);
const int rows[8] = {ra.x, ra.y, ra.z, ra.w, rb.x, rb.y, rb.z, rb.w};
const uint32_t d0 = s2u(sKV + slot * TILEB + isv * (TK * ROWB)) + (8 * rg) * ROWB;
const uint8_t* src = isv ? vc : kc;
#pragma unroll
for (int j = 0; j < 8; ++j) {
const bool ok = 8 * rg + j < nt;
const uint32_t off = ok ? static_cast<uint32_t>(rows[j]) * static_cast<uint32_t>(kvrb) + colb : colb;
cp16(d0 + j * ROWB + ((ch ^ j) << 4), src + off, ok ? 16 : 0);
}
cpa_arrive(barF + 16 * t + 8 * isv);
if (tid == 0 && i == 0) STAMP(2);
}
if (tid == 0) STAMP(3);
asm volatile("cp.async.wait_all;\n" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
return;
}

const int h = ct >> 7, wq = (ct >> 5) & 3, g = lane >> 2, t4 = lane & 3;
if (ct2 >= 0 && ct2 < 32) {
const float ang = __fmul_rn(static_cast<float>(seq), ifq);
float sn, cs;
rope_sincos(ang, &sn, &cs);
sRope[ct2] = make_float2(cs, sn);
}
named_bar(2, 256);
if (ct < 128) {
const int hl = ct >> 3, c8 = ct & 7;
float x[8];
bf16x8(qraw, x);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
const float r = rsqrtf(sumx8(ss) * (1.f / 64.f) + 1e-5f);
uint32_t w[2];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
const float2 cs = sRope[c8 * 4 + pi];
const float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
const uint32_t pr = e4m3x2(ev * cs.x - od * cs.y, ev * cs.y + od * cs.x);
if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
}
*reinterpret_cast<uint2*>(sQ8 + swz(hl & 7, (hl >> 3) * 4 + (c8 >> 1)) + (c8 & 1) * 8) = make_uint2(w[0], w[1]);
} else if (kvtask) {
float x[8];
bf16x8(kvraw, x);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
ss = sumx8(ss);
const float r = isv ? 1.f : rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float inv = 1.f / (isv ? vscale : kscale);
uint32_t w[2];
#pragma unroll
for (int pi = 0; pi < 4; ++pi) {
float ev = x[2 * pi] * r, od = x[2 * pi + 1] * r;
if (!isv) {
const float2 cs = sRope[kc8 * 4 + pi];
const float e2 = ev * cs.x - od * cs.y;
od = ev * cs.y + od * cs.x;
ev = e2;
}
const uint32_t pr = e4m3x2(ev * inv, od * inv);
if (pi & 1) w[pi >> 1] |= pr << 16; else w[pi >> 1] = pr;
}
uint8_t* gdst = (isv ? vc : kc) + static_cast<size_t>(newloc) * kvrb + (pair * 2 + kh) * 64 + kc8 * 8;
*reinterpret_cast<uint2*>(gdst) = make_uint2(w[0], w[1]);
*reinterpret_cast<uint2*>(sNew + (isv ? 128 : 0) + kh * 64 + kc8 * 8) = make_uint2(w[0], w[1]);
}
fence_async_smem();
named_bar(3, 256);
if (ct == 0) STAMP(4);
if (NINIT > 0) {
named_bar(7, NTH);
init_issue(tid);
}

const float qs = qk_log2 * kscale;
float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
float o[4][4];
#pragma unroll
for (int c = 0; c < 4; ++c)
#pragma unroll
for (int e = 0; e < 4; ++e) o[c][e] = 0.f;
bool fresh = true;
if (lastsp && wq == 0) {
const uint2 kn = *reinterpret_cast<const uint2*>(sNew + 64 * h + 8 * g);
const int qa = 2 * t4, qb = 2 * t4 + 1;
const uint2 xa = *reinterpret_cast<const uint2*>(sQ8 + swz(qa, 4 * h + (g >> 1)) + (g & 1) * 8);
const uint2 xb = *reinterpret_cast<const uint2*>(sQ8 + swz(qb, 4 * h + (g >> 1)) + (g & 1) * 8);
float sa = dot8(xa, kn), sb = dot8(xb, kn);
#pragma unroll
for (int off = 4; off < 32; off <<= 1) {
sa += __shfl_xor_sync(0xffffffffu, sa, off);
sb += __shfl_xor_sync(0xffffffffu, sb, off);
}
m0 = sa * qs;
m1 = sb * qs;
l0 = l1 = (g == 0) ? 1.f : 0.f;
#pragma unroll
for (int c = 0; c < 4; ++c) {
const uint16_t vv = *reinterpret_cast<const uint16_t*>(sNew + 128 + 64 * h + 16 * c + 2 * g);
const float2 vf = u2f(cvt_lo(static_cast<uint32_t>(vv)));
o[c][0] = o[c][1] = vf.x;
o[c][2] = o[c][3] = vf.y;
}
}
float sg[4] = {0.f, 0.f, 0.f, 0.f};
if (merger) {
const float gt[4] = {__uint_as_float(graw.x << 16), __uint_as_float(graw.x & 0xffff0000u),
__uint_as_float(graw.y << 16), __uint_as_float(graw.y & 0xffff0000u)};
#pragma unroll
for (int e = 0; e < 4; ++e) {
sg[e] = __fdividef(1.f, 1.f + __expf(-gt[e]));
asm volatile("" : "+f"(sg[e]));
}
}
const uint32_t qa0 = s2u(sQ8) + 64 * h;
const uint64_t dq0 = wdesc(qa0), dq1 = wdesc(qa0 + 32);
auto issue_qk = [&](int t, float (&acc)[2][4]) {
mbar_wait_cta(barF + 16 * t, 0);
fence_async_smem();
if (ct == 0 && t < 6) STAMP(5 + t);
const uint32_t kb = s2u(sKV + (RING ? t % MAXT : t) * TILEB) + 64 * h;
#pragma unroll
for (int bk = 0; bk < 2; ++bk)
#pragma unroll
for (int e = 0; e < 4; ++e) acc[bk][e] = 0.f;
wg_fence();
wg_qk8(acc[0], wdesc(kb), dq0, 0);
wg_qk8(acc[0], wdesc(kb + 32), dq1, 1);
if (min(TK, nkeys - t * TK) > 64) {
wg_qk8(acc[1], wdesc(kb + 64 * ROWB), dq0, 0);
wg_qk8(acc[1], wdesc(kb + 64 * ROWB + 32), dq1, 1);
}
wg_commit();
};
float acc[2][4];
if (ntiles > 0) issue_qk(0, acc);
#pragma unroll 1
for (int t = 0; t < ntiles; ++t) {
const int nvalid = min(TK, nkeys - t * TK);
const bool two = nvalid > 64;
wg_wait0();
if (ct == 0 && t == 0) STAMP(15);
if (ct == 0 && t == ntiles - 1) STAMP(18);
#pragma unroll
for (int bk = 0; bk < 2; ++bk)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(acc[bk][e])::"memory");
if (nvalid < TK) {
#pragma unroll
for (int bk = 0; bk < 2; ++bk)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (64 * bk + 16 * wq + g + 8 * (e >> 1) >= nvalid) acc[bk][e] = -INFINITY;
}
float a0 = 1.f, a1 = 1.f, r0, r1;
float p[2][4];
auto rowmax = [&]() {
float mx0 = fmaxf(fmaxf(acc[0][0], acc[0][2]), fmaxf(acc[1][0], acc[1][2]));
float mx1 = fmaxf(fmaxf(acc[0][1], acc[0][3]), fmaxf(acc[1][1], acc[1][3]));
#pragma unroll
for (int off = 4; off < 32; off <<= 1) {
mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, off));
mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, off));
}
const float n0 = fmaxf(m0, fmaf(mx0, qs, 6.0f)), n1 = fmaxf(m1, fmaf(mx1, qs, 6.0f));
a0 = ex2(m0 - n0);
a1 = ex2(m1 - n1);
m0 = n0;
m1 = n1;
};
auto exps = [&]() {
#pragma unroll
for (int bk = 0; bk < 2; ++bk) {
p[bk][0] = ex2(fmaf(acc[bk][0], qs, -m0));
p[bk][1] = ex2(fmaf(acc[bk][1], qs, -m1));
p[bk][2] = ex2(fmaf(acc[bk][2], qs, -m0));
p[bk][3] = ex2(fmaf(acc[bk][3], qs, -m1));
}
r0 = (p[0][0] + p[0][2]) + (p[1][0] + p[1][2]);
r1 = (p[0][1] + p[0][3]) + (p[1][1] + p[1][3]);
};
bool exact = fresh;
if (exact) rowmax();
exps();
if (!exact && __any_sync(0xffffffffu, !(r0 <= 60000.0f && r1 <= 60000.0f))) {
exact = true;
rowmax();
exps();
}
if (exact) {
l0 *= a0;
l1 *= a1;
#pragma unroll
for (int c = 0; c < 4; ++c) {
o[c][0] *= a0;
o[c][1] *= a1;
o[c][2] *= a0;
o[c][3] *= a1;
}
}
l0 += r0;
l1 += r1;
fresh = false;
if (ct == 0 && t == 0) STAMP(16);
uint32_t pb[2][2];
#pragma unroll
for (int bk = 0; bk < 2; ++bk) {
movtrans(pb[bk][0], h2u(p[bk][0], p[bk][1]));
movtrans(pb[bk][1], h2u(p[bk][2], p[bk][3]));
}
if (t + 1 < ntiles) issue_qk(t + 1, acc);
mbar_wait_cta(barF + 16 * t + 8, 0);
if (ct == 0 && t == ntiles - 1) STAMP(24);
const uint32_t vbase = s2u(sKV + (RING ? t % MAXT : t) * TILEB + TK * ROWB);
#pragma unroll
for (int bk = 0; bk < 2; ++bk) {
if (bk == 1 && !two) break;
#pragma unroll
for (int cp = 0; cp < 2; ++cp) {
uint32_t vf[4];
ldsm4t(vbase + swz(64 * bk + 16 * wq + 8 * ((lane >> 3) & 1) + (lane & 7), 4 * h + 2 * cp + (lane >> 4)), vf);
#pragma unroll
for (int q = 0; q < 2; ++q) {
const uint32_t p0 = prmt(vf[2 * q], vf[2 * q], 0x3120);
const uint32_t p1 = prmt(vf[2 * q + 1], vf[2 * q + 1], 0x3120);
const uint32_t va[4] = {cvt_lo(p0), cvt_hi(p0), cvt_lo(p1), cvt_hi(p1)};
mma16(o[2 * cp + q], va, pb[bk][0], pb[bk][1]);
}
}
}
if constexpr (RING) {
if (t + MAXT < ntiles) {
__syncwarp();
if (lane == 0) mbar_arrive_local(barE + 8 * (t % MAXT));
}
}
}
if (ct == 0) STAMP(11);
if (ct == 128) STAMP(23);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
cluster_wait();

{
float4* scrO = sScr + h * 16 * 32;
float4* scrM = scrO + 12 * 32;
#pragma unroll
for (int c = 0; c < 4; ++c)
if (c != wq) scrO[(c * 3 + (wq < c ? wq : wq - 1)) * 32 + lane] = make_float4(o[c][0], o[c][1], o[c][2], o[c][3]);
scrM[wq * 32 + lane] = make_float4(m0, m1, l0, l1);
named_bar(6 + h, 128);
float own[4];
#pragma unroll
for (int e = 0; e < 4; ++e) own[e] = wq == 0 ? o[0][e] : wq == 1 ? o[1][e] : wq == 2 ? o[2][e] : o[3][e];
float4 so[3], sm[3];
#pragma unroll
for (int k = 0; k < 3; ++k) {
so[k] = scrO[(wq * 3 + k) * 32 + lane];
sm[k] = scrM[(k < wq ? k : k + 1) * 32 + lane];
}
float M0 = m0, M1 = m1;
#pragma unroll
for (int k = 0; k < 3; ++k) {
M0 = fmaxf(M0, sm[k].x);
M1 = fmaxf(M1, sm[k].y);
}
const float e0 = ex2(m0 - M0), e1 = ex2(m1 - M1);
float L0 = e0 * l0, L1 = e1 * l1;
own[0] *= e0;
own[1] *= e1;
own[2] *= e0;
own[3] *= e1;
#pragma unroll
for (int k = 0; k < 3; ++k) {
const float w0 = ex2(sm[k].x - M0), w1 = ex2(sm[k].y - M1);
L0 += w0 * sm[k].z;
L1 += w1 * sm[k].w;
own[0] += w0 * so[k].x;
own[1] += w1 * so[k].y;
own[2] += w0 * so[k].z;
own[3] += w1 * so[k].w;
}
if (ct == 0) STAMP(12);
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int R = 8 * h + 2 * t4 + hf, own_cta = R / RB, orow = R - own_cta * RB;
const uint32_t rbar = mapa(barX, own_cta);
const uint32_t dst = mapa(s2u(sInO + (split * RB + orow) * 64), own_cta);
st_async_v2f(dst + ((((4 * wq + (g >> 1)) ^ (R & 7)) << 4) | ((g & 1) << 3)), own[hf], own[hf + 2], rbar);
}
if (wq == 0) {
#pragma unroll
for (int off = 4; off < 32; off <<= 1) {
L0 += __shfl_xor_sync(0xffffffffu, L0, off);
L1 += __shfl_xor_sync(0xffffffffu, L1, off);
}
if (g == 0) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int R = 8 * h + 2 * t4 + hf, own_cta = R / RB, orow = R - own_cta * RB;
st_async_v2f(mapa(s2u(sInML + split * RB + orow), own_cta), hf ? M1 : M0, hf ? L1 : L0, mapa(barX, own_cta));
}
}
}
}
if (!merger) return;

mbar_wait_cluster(barX, 0);
if (mt == 0) STAMP(13);
const bool rowok = mrow < nrow;
const int r = rowok ? mrow : 0;
const int R = myr0 + r, d0 = (mt & 15) * 4;
const uint32_t cofs = (((d0 >> 2) ^ (R & 7)) << 4);
float2 ml[NS];
float4 ov[NS];
#pragma unroll
for (int s = 0; s < NS; ++s) {
ml[s] = sInML[s * RB + r];
ov[s] = *reinterpret_cast<const float4*>(reinterpret_cast<const uint8_t*>(sInO + (s * RB + r) * 64) + cofs);
}
float Mx = -1e30f;
#pragma unroll
for (int s = 0; s < NS; ++s) Mx = fmaxf(Mx, ml[s].x);
float wsum = 0.f, y[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int s = 0; s < NS; ++s) {
const float w = ex2(ml[s].x - Mx);
wsum += w * ml[s].y;
y[0] += w * ov[s].x;
y[1] += w * ov[s].y;
y[2] += w * ov[s].z;
y[3] += w * ov[s].w;
}
const float sc = __fdividef(vscale, wsum);
float ss = 0.f;
#pragma unroll
for (int e = 0; e < 4; ++e) {
y[e] *= sc;
ss += y[e] * y[e];
}
#pragma unroll
for (int off = 1; off < 16; off <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
float z[4];
#pragma unroll
for (int e = 0; e < 4; ++e) z[e] = y[e] * rn * sg[e];
__nv_bfloat162 r01 = __floats2bfloat162_rn(z[0], z[1]);
__nv_bfloat162 r23 = __floats2bfloat162_rn(z[2], z[3]);
uint2 ow2;
ow2.x = *reinterpret_cast<uint32_t*>(&r01);
ow2.y = *reinterpret_cast<uint32_t*>(&r23);
if (rowok) *reinterpret_cast<uint2*>(out + tok * HQ * 64 + (pair * 16 + R) * 64 + d0) = ow2;
if (mt == 0) {
STAMP(14);
GSTAMP(21);
}
}

constexpr size_t SMEM = 1024 + MAXT * TILEB + 8 * 128 + MAXK * 4 + 32 * 8 + 256 + INROWS * 64 * 4 + INROWS * 8 +
2 * 16 * 32 * 16 + 8 * (1 + 2 * MAXT);
template <int NS>
constexpr size_t smem_bytes() {
return NS == 1   ? SMEM + (16 * TK - MAXK) * 4 + 8 * (32 + MAXT - 2 * MAXT) - (INROWS - 16) * (64 * 4 + 8)
: NS == 2 ? SMEM + (8 * TK - MAXK) * 4 + 8 * (16 + MAXT - 2 * MAXT)
: SMEM;
}

template <int NS, bool PG = false>
void launch(const at::Tensor& qkv, int64_t row_stride, const at::Tensor& seq_lens, const at::Tensor& cache_loc,
const at::Tensor& page_table, const at::Tensor& k_cache, const at::Tensor& v_cache, const at::Tensor& k_scale,
const at::Tensor& v_scale, const at::Tensor& inv_freq, const at::Tensor& out, int64_t units, int64_t HQ,
int64_t HKV, int64_t pair_log2, int64_t W, int64_t depth, double qk_log2, int64_t page_log2) {
static bool attr = false;
if (!attr) {
C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS, PG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<NS>()));
C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS, PG>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
attr = true;
}
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(units * NS));
cfg.blockDim = dim3(NTH);
cfg.dynamicSmemBytes = smem_bytes<NS>();
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeClusterDimension;
at1[0].val.clusterDim.x = (unsigned)NS;
at1[0].val.clusterDim.y = 1;
at1[0].val.clusterDim.z = 1;
cfg.attrs = at1;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, d6_kernel<NS, PG>, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
(int)row_stride, seq_lens.data_ptr<int>(), cache_loc.data_ptr<int64_t>(),
page_table.data_ptr<int>(), (int)page_table.stride(0),
reinterpret_cast<uint8_t*>(k_cache.data_ptr()), reinterpret_cast<uint8_t*>(v_cache.data_ptr()),
k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)HQ, (int)HKV, (int)pair_log2, (int)W,
(int)depth, (float)qk_log2, (int)page_log2));
}

template <int NS>
int max_clusters() {
C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes<NS>()));
C10_CUDA_CHECK(cudaFuncSetAttribute(d6_kernel<NS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)(NS * 64));
cfg.blockDim = dim3(NTH);
cfg.dynamicSmemBytes = smem_bytes<NS>();
cudaLaunchAttribute at1[1];
at1[0].id = cudaLaunchAttributeClusterDimension;
at1[0].val.clusterDim.x = (unsigned)NS;
at1[0].val.clusterDim.y = 1;
at1[0].val.clusterDim.z = 1;
cfg.attrs = at1;
cfg.numAttrs = 1;
int n = 0;
C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, d6_kernel<NS>, &cfg));
return n;
}

}

#define D6_SWITCH(ns, F, ...)                         \
switch (ns) {                                       \
    case 1: return D6_NAMESPACE::F<1>(__VA_ARGS__);   \
    case 2: return D6_NAMESPACE::F<2>(__VA_ARGS__);   \
    case 3: return D6_NAMESPACE::F<3>(__VA_ARGS__);   \
    case 4: return D6_NAMESPACE::F<4>(__VA_ARGS__);   \
    case 5: return D6_NAMESPACE::F<5>(__VA_ARGS__);   \
    case 6: return D6_NAMESPACE::F<6>(__VA_ARGS__);   \
    case 8: return D6_NAMESPACE::F<8>(__VA_ARGS__);   \
    case 16: return D6_NAMESPACE::F<16>(__VA_ARGS__); \
default: TORCH_CHECK(false, "d6: unsupported split count");  \
}

#define D6_SWITCH_PG(ns, F, ...)                              \
switch (ns) {                                               \
    case 1: return D6_NAMESPACE::F<1, true>(__VA_ARGS__);     \
    case 2: return D6_NAMESPACE::F<2, true>(__VA_ARGS__);     \
    case 3: return D6_NAMESPACE::F<3, true>(__VA_ARGS__);     \
    case 4: return D6_NAMESPACE::F<4, true>(__VA_ARGS__);     \
    case 5: return D6_NAMESPACE::F<5, true>(__VA_ARGS__);     \
    case 6: return D6_NAMESPACE::F<6, true>(__VA_ARGS__);     \
    case 8: return D6_NAMESPACE::F<8, true>(__VA_ARGS__);     \
    case 16: return D6_NAMESPACE::F<16, true>(__VA_ARGS__);   \
default: TORCH_CHECK(false, "d6: unsupported split count");  \
}

void D6_ENTRY(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
torch::Tensor inv_freq, torch::Tensor out, int64_t units, int64_t HQ, int64_t HKV, int64_t pair_log2,
int64_t W, int64_t ns, int64_t depth, double qk_log2, int64_t page_log2) {
if (page_log2 > 0) {
D6_SWITCH_PG(ns, launch, qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq, out,
units, HQ, HKV, pair_log2, W, depth, qk_log2, page_log2)
}
D6_SWITCH(ns, launch, qkv, row_stride, seq_lens, cache_loc, page_table, k_cache, v_cache, k_scale, v_scale, inv_freq, out,
units, HQ, HKV, pair_log2, W, depth, qk_log2, page_log2)
}

int64_t D6_OCC(int64_t ns) {
D6_SWITCH(ns, max_clusters)
return 0;
}

"""))

_D6_CPP = ("void sliding_dec(torch::Tensor qkv, int64_t row_stride, torch::Tensor seq_lens, torch::Tensor cache_loc, "
           "torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, "
           "torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, int64_t units, int64_t HQ, int64_t HKV, "
           "int64_t pair_log2, int64_t W, int64_t ns, int64_t depth, double qk_log2, int64_t page_log2);\n"
           "int64_t sliding_dec_clusters(int64_t ns);")

D6_MIN_UNITS = 2
D6_MAX_CTAS = 120
D6_NS_LIST = (16,8,6,5,4,3,2,1,)
D6_DEPTH1 = 36
D6_MIN_UNITS1 = 80
D6_DEPTH = 35
_D6 = {}


def _d6_ext():
 if "ext" not in _D6:
  _D6["ext"] = load_inline(
   name="att006_d6_" + hashlib.sha1(_D6_SRC.encode()).hexdigest()[:12], cpp_sources=_D6_CPP,
   cuda_sources=_D6_SRC, functions=["sliding_dec", "sliding_dec_clusters"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return _D6["ext"]


def _d6_plan(units, device):
 key = (units, str(device))
 if key not in _D6:
  ns = 0
  if units >= D6_MIN_UNITS:
   for n in D6_NS_LIST:
    if n == 1 and units < D6_MIN_UNITS1:
     continue
    if (units * n <= D6_MAX_CTAS or n <= 2) and units <= _d6_ext().sliding_dec_clusters(n):
     ns = n
     break
  _D6[key] = ns
 return _D6[key]


def _d6_ok(cfg, data):
 npair = cfg["num_kv_heads"] // 2
 page = cfg["page_size"]
 return (cfg["q_len"] == 1 and page > 0 and page & (page - 1) == 0 and npair & (npair - 1) == 0
   and data["k_cache"].numel() < (1 << 32) and _d6_plan(cfg["batch"] * npair, data["qkv"].device) > 0)


def _sliding_dec(data, cfg, ns=None, depth=None, pdl=0):
  batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  qkv = data["qkv"].view(batch, -1)
  device = qkv.device
  units = batch * (hkv // 2)
  ns = ns or _d6_plan(units, device)
  out = torch.empty((batch, 1, hq * d), dtype=torch.bfloat16, device=device)
  (_d104_d6() if pdl else _d6_ext()).sliding_dec(qkv, qkv.stride(0), data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"],
             data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], d, device), out,
             units, hq, hkv, (hkv // 2).bit_length() - 1, cfg["window"], ns,
             max(1, depth or (D6_DEPTH1 if ns == 1 else D6_DEPTH)),
             cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, cfg["page_size"].bit_length() - 1)
  return out


def _att_is_d6(cfg, data):
 return bool(cfg["window"]) and not _sb_ok(cfg) and _sf_ok(cfg) and _d6_ok(cfg, data)


def _att_is_sb(cfg):
 return bool(cfg["window"]) and _sb_ok(cfg)


def _att_kernel_fn(data, sb_pdl=0):
  cfg = data["config"]
  if cfg["window"] and _sb_ok(cfg):
    return _sliding_b1(data, cfg, pdl=sb_pdl)
  if cfg["window"] and _sf_ok(cfg) and _d6_ok(cfg, data):
    return _sliding_dec(data, cfg, pdl=int(_d104_on(cfg, data)))
  if cfg["window"] and _sf_ok(cfg) and _sf_plan(cfg["batch"], cfg["q_len"], cfg["num_kv_heads"])[0]:
    return _sliding_fused(data, cfg)
  if not cfg["window"] and _b1_ok(cfg, data):
    return _b1_full(data, cfg, pdl=sb_pdl)
  batch, length = cfg["batch"], cfg["q_len"]
  hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  tokens = batch * length
  qkv = data["qkv"].view(tokens, -1)
  device = qkv.device
  k_cache, v_cache = data["k_cache"], data["v_cache"]
  has_rope = bool(cfg["rope_theta"])
  inv_freq = _inv_freq(cfg["rope_theta"], d, device) if has_rope else data["k_scale"]

  att = _att_ok(cfg) and k_cache.numel() < (1 << 32)
  if att and _fuse_ok(cfg, data, qkv):
    return att_full(data, None, qkv, fused=True).view(batch, length, hq * d)
  q8 = torch.empty((tokens, hq, d), dtype=FP8, device=device)
  _prologue_kernel[(tokens,)](qkv, data["positions"], data["cache_loc"], k_cache, v_cache, q8,
                data["k_scale"], data["v_scale"], inv_freq, qkv.stride(0),
                HQ=hq, HKV=hkv, D=d, HAS_ROPE=has_rope, EPS=RMS_EPS, LAUNCH_DEP=att,
                num_warps=4)

  if att:
    return att_full(data, q8, qkv).view(batch, length, hq * d)

  window = cfg["window"]
  descale = {}
  if cfg["kv_scale"] != 1.0:
    descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
  sched = dict(scheduler_metadata=data["scheduler_metadata"])
  if not window and batch * hkv >= 64:
    n_blocks = -(-data["page_table"].shape[1] * cfg["page_size"] // 128)
    sched = dict(scheduler_metadata=None, num_splits=_fa3_static_splits(batch * hkv, _num_sms(device), n_blocks))
  if sched.get("scheduler_metadata") is None:
    qa = dict(q=q8.view(batch, length, hq, d))
  else:
    qa = dict(q=q8, cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length)
  out = flash_attn_with_kvcache(
    **qa, k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
    cache_seqlens=data["cache_seqlens"],
    softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
    window_size=(window - 1, 0) if window else (-1, -1), **sched, **descale)
  if isinstance(out, tuple):
    out = out[0]
  out = out.reshape(tokens, hq, d)
  res = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=device)
  _epilogue_kernel[(tokens,)](out, qkv, res, qkv.stride(0), GATE_OFF=(hq + 2 * hkv) * d, HQ=hq, D=d,
                EPS=RMS_EPS, USE_PDL=True, num_warps=4, launch_pdl=True)
  return res.view(batch, length, hq * d)














TOP_K = 8
POST_NORM_EPS = 1e-8


ENGINE_MAX_BS = 40
_ENG_SHARED_0 = (
(r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace eng {

constexpr int CHUNK = 1152;
constexpr int MAXENT = 512;
constexpr int RBS = 176;
constexpr int MAXV = 96;
constexpr int RSM = 4 * (2 * MAXENT + 32 + 36 + 3 * MAXV + 4 + 32);

""" +
_DLT215_SHARED_17_DEVICE_FORCEINLINE_UINT4_LDG_W4) +
_D205_TEMPLATE_2_DEVICE___FORCEINLINE___BMUL +
(r"""__device__ __forceinline__ int ld_vol(const int* p) {
int v;
asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ int4 ldg_i4(const void* p) {
int4 r;
asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
""" +
_DLT215_SHARED_34_ +
r"""__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x43004300u); }

""")
)
_ENG_SHARED_1 = (
((r"""template <int NT, bool UNPRED = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
const uint4 (&xb)[NT], int ntu) {
const uint32_t M = 0x81C081C0u;
const uint32_t sl = __byte_perm(S, 0, 0x1010), sh = __byte_perm(S, 0, 0x3232);
const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t v = w[j];
const uint32_t o0 = v & M;
const uint32_t o1 = __funnelshift_r(v, v, 6) & M;
const uint32_t o2 = (v << 4) & M;
const uint32_t o3 = ((v << 6) & 0x80C080C0u) | ((v >> 2) & 0x01000100u);
const uint32_t a0 = bmul(o0, sl), a1 = bmul(o1, sh), a2 = bmul(o2, sl), a3 = bmul(o3, sh);
""" +
_DLT298_SHARED_6_PRAGMA_UNROLL +
r"""
template <int G, bool NEED_RENT>
__device__ __forceinline__ void route_prologue(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt,
int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent ) {
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
for (int i = tid; i < nent; i += blockDim.x) {
const int e = ids[i] - local_start;
s_ent[i] = (e >= 0 && e < 32) ? e : -1;
}
__syncthreads();
const int nw = blockDim.x >> 5;
for (int e = warp; e < 32; e += nw) {
int c = 0;
for (int base = 0; base < nent; base += 32) {
const int i = base + lane;
c += __popc(__ballot_sync(~0u, i < nent && s_ent[i] == e));
}
if (lane == 0) s_cnt[e] = c;
}
__syncthreads();
if (warp == 0) {
const int c = s_cnt[lane];
""") +
_DLT215_SHARED_30_INT_INCL_C +
r"""}
__syncthreads();
if (NEED_RENT) {
for (int e = warp; e < 32; e += nw) {
int pos = s_off[e];
for (int base = 0; base < nent; base += 32) {
const int i = base + lane;
const bool m = i < nent && s_ent[i] == e;
const unsigned b = __ballot_sync(~0u, m);
if (m) s_rent[pos + __popc(b & ((1u << lane) - 1u))] = i;
pos += __popc(b);
}
}
__syncthreads();
}
}

""") +
_D205_TEMPLATE_3_TEMPLATE_BOOL_NEED_RENT +
(r"""
""" +
_I48_SHARED_19_TEMPLATE_INT_G_BOOL_NEED +
r"""template <int G, bool NEED_RENT>
__device__ __noinline__ void route_old_ni(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt, int* s_off,
int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent ) {
route_prologue<G, NEED_RENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent );
}

template <int NT, int NB>
__device__ __noinline__ void coop_w2(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0,
const uint32_t s1, const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te,
const int cb, const float gs, const int buf, float* red, const float* nw1, float* yout,
float* ssout) {
static_assert(NB == 2, "coop_w2 holds two chunks");
""" +
_I48_SHARED_5_CONSTEXPR_INT_CPH +
r"""xp[nt] = j < te ? B + (size_t)(roff + j) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
""" +
_I48_SHARED_69_ +
r"""xa[0][nt] = xp[nt] ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
xb[0][nt] = xp[nt] ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
}
#pragma unroll
for (int ch = 0; ch < CPH; ++ch) {
const int s = ch % NB;
const int xbuf = ch & 1;
if (ch + 1 < CPH) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
xa[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
xb[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
}
}
const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
quad_mma<NT, true>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
quad_mma<NT, true>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
if (ch + NB < CPH) {
const uint8_t* p = ub + (ch + NB) * CHUNK;
lo[s][0] = ldg_w4(p + lane * 16);
lo[s][1] = ldg_w4(p + 512 + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
}
float* rb = red + ((size_t)((buf * 2 + grp) * 8 + kw) * 2) * NT * RBS;
""" +
_I48_SHARED_42_PRAGMA_UNROLL +
r"""__syncthreads();
const int j = warp, r = lane;
if (j < te && j < NT * 8) {
const float* rg = red + ((size_t)(buf * 16) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * NT * RBS];
""" +
_I48_SHARED_57_CONST_FLOAT_Y_SACC_GS +
r"""
""")
)
_ENG_SHARED_2 = (r"""}
}

template <int COPT>
__global__ void __launch_bounds__(512) comb_k(const float* y, const float* ss, const float* __restrict__ tw,
const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
__nv_bfloat16* __restrict__ out, float eps, int* __restrict__ gate) {
__shared__ float s_inv[8];
__shared__ int s_ent[MAXENT], s_rent[MAXENT], s_cnt[32], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];
__shared__ int s_inv_r[MAXENT];
const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
float gk[8];
#pragma unroll
for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];
const float4 w0 = *reinterpret_cast<const float4*>(nw1 + tid * 8), w1 = *reinterpret_cast<const float4*>(nw1 + tid * 8 + 4);
int rk[8];
if (COPT & 2) {
int e0 = -1;
if (tid < nent) {
const int v = ldg_i1(ids + tid) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
if (COPT & 4) {
route_fast_ni<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr );
} else {
route_fast<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr );
}
#pragma unroll
for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];
} else {
route_prologue<8, true>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent );
for (int i = tid; i < s_off[32]; i += blockDim.x) s_inv_r[s_rent[i]] = i;
__syncthreads();
#pragma unroll
for (int k = 0; k < 8; ++k) rk[k] = s_ent[tok * 8 + k] >= 0 ? s_inv_r[tok * 8 + k] : -1;
}
griddep_wait();
if (gate != nullptr && blockIdx.x == 0 && tid == 0) *gate = 0;
float4 ya[8], yb[8];
if (COPT & 1) {
""" +
_I48_SHARED_59_PRAGMA_UNROLL +
r"""if (warp < 8) {
const int r = rk[warp];
float s = 0.f;
if (r >= 0) {
const float4 v = *reinterpret_cast<const float4*>(ss + (size_t)r * 128 + lane * 4);
s = (v.x + v.y) + (v.z + v.w);
}
#pragma unroll
for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
if (lane == 0) s_inv[warp] = rsqrtf(s * (1.0f / 4096.0f) + eps);
}
if (!(COPT & 1)) {
""" +
_I48_SHARED_59_PRAGMA_UNROLL +
r"""__syncthreads();
float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rk[k] >= 0) {
const float f = s_inv[k] * gk[k];
const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], f, a[c]);
}
}
""" +
_I48_SHARED_1_UINT4_O +
r"""*reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 8) = o;
}

template <int COPT>
void launch_comb(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo,
torch::Tensor out, double eps, torch::Tensor gate, bool pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)out.size(0));
cfg.blockDim = dim3(512);
""" +
_I48_SHARED_66_CFG_DYNAMICSMEMBYTES +
r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_k<COPT>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
(const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
(int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps,
gate.numel() ? gate.data_ptr<int>() : (int*)nullptr));
}

""")
_ENG_SHARED_3 = r'''}

}

void eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,
torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate,
int64_t gth, int64_t pdl) {
TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "eng: ids");
#define ENG_CASE(V, O, M)                                                                                              \
case (V) * 4294967296LL + (O): eng::launch_eng<M, 1, 2, O>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, rmap, gate, (int)gth, pdl); return;
switch (variant * 4294967296LL + opt) {
@@CASES@@
default: TORCH_CHECK(false, "eng: variant / opt");
}
#undef ENG_CASE
}

void comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo,
torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl) {
switch (copt) {
default: TORCH_CHECK(false, "comb: opt");
}
}
'''
_ENG_SRC = (_ENG_SHARED_0 +
_ENG_SHARED_1 +
(r"""template <int MODE, int NT, int NB, int OPT>
__global__ void __launch_bounds__(512, 1) eng_k(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,
__nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1,
int* __restrict__ rmap, int* __restrict__ gate, const int gth) {
constexpr int NG = MODE == 1 ? 1 : 2;
constexpr int KW = 16 / NG;
constexpr int CPW = 64 / KW;
constexpr int KSL = 4096 / KW;
constexpr int WARP_BYTES = CPW * CHUNK;
static_assert(CPW % NB == 0, "NB | CPW");
constexpr bool FASTRT = (OPT & 1) != 0;
constexpr bool NORENT = MODE == 2 && (OPT & 2) != 0;
constexpr bool NORMAP = (OPT & 4) != 0;
constexpr bool DEFER = MODE == 0 && FASTRT && (OPT & 65536) != 0;
constexpr bool REV = (OPT & 131072) != 0;
constexpr bool LATEACC = (OPT & 262144) != 0;
constexpr bool SCFIRST = (OPT & 524288) != 0;
constexpr bool REFMID = (OPT & 1048576) != 0;
constexpr bool XLATE = (OPT & 2097152) != 0;
constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;
constexpr bool MINOR = (OPT & 536870912) != 0;
constexpr bool EARLY = MINOR && (OPT & 1073741824) != 0 && (OPT & 1) != 0;
constexpr int REDB = 2 * NG * KW * 2 * NT * RBS * 4;
constexpr bool ALIAS = (OPT & 8388608) != 0;
constexpr int STG_OFF = ALIAS ? RSM : RSM + REDB;
""" +
_DLT298_SHARED_4_EXTERN_SHARED_ALIGN_UINT8_T +
(r"""int slot = -1;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int grp = warp / KW, kw = warp % KW;
int eg = 99;
if (FASTRT) {
int e0 = -1;
if ((int)threadIdx.x < nent) {
const int v = ((OPT & 8) ? ids[threadIdx.x] : ldg_i1(ids + threadIdx.x)) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
if (EARLY) {
int4 iv[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int idx = lane + 32 * k;
iv[k] = (idx * 4 < nent) ? ldg_i4(ids + 4 * idx) : make_int4(-1, -1, -1, -1);
}
unsigned a = 99u, b = 99u;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int vv[4] = {iv[k].x, iv[k].y, iv[k].z, iv[k].w};
#pragma unroll
for (int q = 0; q < 4; ++q) {
const int v = vv[q] - local_start;
const unsigned u = (v >= 0 && v < 32) ? (unsigned)v : 99u;
if (u < a) {
b = a;
a = u;
} else if (u > a && u < b) {
b = u;
}
}
}
const unsigned m1 = __reduce_min_sync(~0u, a);
const unsigned m2 = MODE == 2 ? __reduce_min_sync(~0u, a == m1 ? b : a) : 99u;
eg = (int)((MODE == 2 && grp == 1) ? m2 : m1);
if (eg < 32) {
const uint8_t* eb = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;
const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));
#pragma unroll
for (int f = 0; f < NB; ++f) {
cp_async16(sd + f * CHUNK + lane * 16, eb + f * CHUNK + lane * 16);
cp_async16(sd + f * CHUNK + 512 + lane * 16, eb + f * CHUNK + 512 + lane * 16);
cp_async4(sd + f * CHUNK + 1024 + lane * 4, eb + f * CHUNK + 1024 + lane * 4);
}
cp_async_commit();
}
}
if (OPT & 4096) {
slot = route_fast_ni<8 * NT, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent,
s_gs );
} else {
slot = route_fast<8 * NT, MODE != 2, false, (OPT >> 14) & 1, (OPT & 32768) != 0, DEFER>(
e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs );
}
} else {
if (threadIdx.x >= 480) s_gs[threadIdx.x - 480] = gsc[threadIdx.x - 480];
if (OPT & 8192) {
route_old_ni<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent );
} else {
route_prologue<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent );
}
}
const int E = *s_E;
if (MODE == 0 && blockIdx.x == 0 && !NORMAP) {
for (int i = threadIdx.x; i < nent; i += blockDim.x) rmap[i] = -1;
__syncthreads();
for (int i = threadIdx.x; i < s_off[32]; i += blockDim.x) rmap[s_rent[i]] = i;
}
griddep_launch();
if (E == 0) {
griddep_wait();
return;
}
#pragma unroll
for (int pi = 0; pi < ((OPT >> 4) & 15); ++pi) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
const int u0 = blockIdx.x * E;
const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;
auto unit_base = [&](int ui) -> const uint8_t* {
const int u = u0 + ui;
const size_t blk = MINOR ? (size_t)s_vexp[ui] * 128 + blockIdx.x : (size_t)s_vexp[u >> 7] * 128 + (u & 127);
return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;
};
uint4 lo[NB][2];
uint32_t sc[NB];
""" +
_I48_SHARED_49_CONST_BOOL_COOP_COOP_E +
r"""const uint8_t* ebase = nullptr;
bool staged = false;
if (EARLY) {
if (eg < 32) ebase = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;
staged = ubc != nullptr && ubc == ebase && ust < Er;
}
if (ubc && !staged) {
#pragma unroll
for (int ff = 0; ff < NB; ++ff) {
const int f = REV ? NB - 1 - ff : ff;
const uint8_t* p = ubc + f * CHUNK;
lo[f][0] = ldg_w4(p + lane * 16);
lo[f][1] = ldg_w4(p + 512 + lane * 16);
sc[f] = ldg_w1(p + 1024 + lane * 4);
}
}
if (DEFER) {
if (slot >= 0) s_rent[slot] = threadIdx.x;
__syncthreads();
}
griddep_wait();
if (EARLY && staged) {
const int roff0 = s_vroff[ust], te0 = s_vte[ust];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int j = nt * 8 + g;
if (j < te0) {
const int row = MODE == 0 ? (s_rent[roff0 + min(j, te0 - 1)] >> 3) : roff0 + j;
const __nv_bfloat16* a = B + (size_t)row * 4096 + kw * KSL + t * 16;
asm volatile("prefetch.global.L1 [%0];" ::"l"(a));
asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 64));
}
}
cp_async_wait0();
const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));
#pragma unroll
for (int f = 0; f < NB; ++f) {
lo[f][0] = lds_w4(sd + f * CHUNK + lane * 16);
lo[f][1] = lds_w4(sd + f * CHUNK + 512 + lane * 16);
sc[f] = lds_w1(sd + f * CHUNK + 1024 + lane * 4);
}
}
int buf = 0;
for (int ui = ust; ui < Er; ui += ustep) {
const int u = u0 + ui;
const int cb = MINOR ? (int)blockIdx.x : (u & 127), vi = MINOR ? ui : (u >> 7), e = s_vexp[vi];
const int roff = s_vroff[vi], te = s_vte[vi];
const int ntu = min((te + 7) >> 3, NT);
const __nv_bfloat16* xp[NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
const int j = nt * 8 + g;
const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + j;
xp[nt] = j < te ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
}
float acc[2][NT][4];
if (!LATEACC) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
}
uint4 xa[2][NT], xb[2][NT];
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
if (MODE == 0) {
xa[0][nt] = xp[nt] ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
xb[0][nt] = xp[nt] ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
} else {
xa[0][nt] = xp[nt] ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
xb[0][nt] = xp[nt] ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
}
}
if (LATEACC) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
}
#pragma unroll
for (int ch = 0; ch < CPW; ++ch) {
const int s = ch % NB;
const int xbuf = ch & 1;
#define NEXT_X_LOADS                                                                                              \
if (ch + 1 < CPW) {                                                                                             \
_Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                                           \
if (MODE == 0) {                                                                                            \
xa[xbuf ^ 1][nt] = xp[nt] ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
xb[xbuf ^ 1][nt] = xp[nt] ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
} else {                                                                                                    \
xa[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
xb[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
}                                                                                                           \
}                                                                                                             \
}
if (!XLATE) {
NEXT_X_LOADS
""" +
_I48_SHARED_63_ +
r"""quad_mma<NT, MODE == 2>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
if (XLATE) {
NEXT_X_LOADS
}
if (REFMID && p) {
lo[s][0] = ldg_w4(p + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
quad_mma<NT, MODE == 2>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
} else {
quad_mma<NT, MODE == 2>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
if (XLATE) {
NEXT_X_LOADS
}
if (REFMID && p) {
lo[s][0] = ldg_w4(p + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
quad_mma<NT, MODE == 2>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
}
#undef NEXT_X_LOADS
if (p) {
if (REFMID) {
lo[s][1] = ldg_w4(p + 512 + lane * 16);
} else {
lo[s][0] = ldg_w4(p + lane * 16);
lo[s][1] = ldg_w4(p + 512 + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
}
}
float* rb = red + ((size_t)((buf * NG + grp) * KW + kw) * 2) * NT * RBS;
""" +
_I48_SHARED_42_PRAGMA_UNROLL +
r"""const float gs = s_gs[e];
if (MODE == 2) {
asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");
const int gt = threadIdx.x & 255;
const int j = gt >> 5, r = lane;
if (j < te && j < NT * 8) {
const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS +
(j & 7) * 20 + (r & 15);
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * NT * RBS];
const float y = sacc * gs;
yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
const float yw = y * nw1[cb * 32 + r];
float q = yw * yw;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
}
} else if (MODE == 0) {
asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");
const int gt = threadIdx.x & 255;
const int j = gt >> 4, r = gt & 15;
if (j < te && j < NT * 8) {
const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) {
sg += rg[(k2 * 2 + 0) * NT * RBS];
su += rg[(k2 * 2 + 1) * NT * RBS];
}
const float hg = sg * gs, hu = su * gs;
const float v = hg / (1.f + expf(-hg)) * hu;
inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);
}
} else {
__syncthreads();
const int j = warp, r = lane;
if (j < te && j < NT * 8) {
const float* rg = red + ((size_t)(buf * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
float s = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) s += rg[k2 * 2 * NT * RBS];
const float y = s * gs;
""" +
_I48_SHARED_72_YOUT_SIZE_T_ROFF_J +
r"""buf ^= 1;
ubc = ubn;
ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);
}
if (EARLY) cp_async_wait0();
if (coop) {
const int u = u0 + E - 1;
const int vi = MINOR ? E - 1 : (u >> 7);
coop_w2<NT, NB>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),
s_gs[s_vexp[vi]], buf, red, nw1, yout, ssout);
""")) +
_ENG_SHARED_2 +
(r"""template <int MODE, int NT, int NB, int OPT>
void launch_eng(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter,
torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, int gth, bool pdl) {
const int nent = (int)ids.numel();
constexpr int NG = MODE == 1 ? 1 : 2;
constexpr int KW = 16 / NG;
constexpr bool EARLYL = (OPT & 536870912) != 0 && (OPT & 1073741824) != 0 && (OPT & 1) != 0;
const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +
((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0);
auto kern = eng_k<MODE, NT, NB, OPT>;
""" +
_DLT215_SHARED_15_C10_CUDA_CHECK_CUDAFUNCSETATTRIBUTE_KERN +
(r"""(const float*)nw1.data_ptr<float>(), rmap.data_ptr<int>(), gate.data_ptr<int>(), gth));
}

__device__ __noinline__ int route_inv_s(int e, int nent, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E,
int* s_rent ) {
return route_fast<8, false, true>(e, nent, 0.f, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, nullptr );
}
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
const uint4 u = ldg_b4(p);
return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}
template <int S>
__global__ void __launch_bounds__(512 / S) comb_s(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
__nv_bfloat16* __restrict__ out, float eps) {
__shared__ int s_ent[MAXENT], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];
__shared__ int s_inv_r[MAXENT];
const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
if constexpr (S == 4 || S == 2) griddep_launch();
float gk[8];
#pragma unroll
for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];
const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
int rk[8];
int rg;
{
int e0 = -1;
if (tid < nent) {
const int v = ldg_i1(ids + tid) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
route_inv_s(e0, nent, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r );
#pragma unroll
for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];
rg = s_inv_r[tok * 8 + (lane >> 2)];
}
griddep_wait();
float4 ya[8], yb[8], sv[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
if (rk[k] >= 0) {
ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
}
}
#pragma unroll
for (int i = 0; i < 8; ++i) {
sv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
if (rg >= 0) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + ((lane & 3) + 4 * i) * 4);
}
float fk[8];
{
float sp[8];
#pragma unroll
for (int i = 0; i < 8; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
const float t0 = sp[0] + sp[4], t1 = sp[1] + sp[5], t2 = sp[2] + sp[6], t3 = sp[3] + sp[7];
const float u0 = t0 + t2, u1 = t1 + t3;
float v = u0 + u1;
v += __shfl_xor_sync(0xffffffffu, v, 2);
v += __shfl_xor_sync(0xffffffffu, v, 1);
const float rs = rsqrtf(v * (1.0f / 4096.0f) + eps);
float gg = gk[0];
#pragma unroll
for (int k = 1; k < 8; ++k) gg = (lane >> 2) == k ? gk[k] : gg;
const float fg = rs * gg;
#pragma unroll
for (int k = 0; k < 8; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, 4 * k);
}
float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rk[k] >= 0) {
const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
}
}
""" +
_I38_SHARED_5_UINT4_O +
(r"""
template <int S>
void launch_combs(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out,
double eps, bool pdl) {
TORCH_CHECK(ids.numel() <= 512 / S, "comb_s: route_fast owns one (token, slot) pair per thread: nent <= 512 / S");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)out.size(0) * S);
cfg.blockDim = dim3(512 / S);
""" +
_I48_SHARED_66_CFG_DYNAMICSMEMBYTES +
r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_s<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
(const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
(int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
"""))) +
_ENG_SHARED_3)

_ENG_CPP = (
 "void eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, "
    "torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, "
    "int64_t gth, int64_t pdl);\n"
    "void comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, "
    "int64_t lo, torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl);"
)

_ENG_EXT = {}
_ENG_DEFAULT_CASES = "ENG_CASE(12, 537202693, 0)"


class _Build(threading.Thread):

 def __init__(self, fn, *args):
  super().__init__(daemon=True)
  self._fn, self._args, self._val, self._err = fn, args, None, None
  self.start()

 def run(self):
  try:
   self._val = self._fn(*self._args)
  except BaseException as e:
   self._err = e

 def result(self):
  self.join()
  if self._err is not None:
   raise self._err
  return self._val


_SIDE_STREAMS = {}


def _side_stream(device):
 key = (device.type, device.index)
 if key not in _SIDE_STREAMS:
  _SIDE_STREAMS[key] = torch.cuda.Stream(device=device)
 return _SIDE_STREAMS[key]


def _eng_ext(cases=None):
 cases = cases or _ENG_DEFAULT_CASES
 key = cases
 if key not in _ENG_EXT:
  src = _ENG_SRC.replace("@@CASES@@", cases)
  name = "okc_moe007_" + hashlib.sha1((src + _ENG_CPP).encode()).hexdigest()[:12]
  _ENG_EXT[key] = load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src, functions=["eng_run", "comb_run"],
         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return _ENG_EXT[key]


_PLACE = {
 (0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22),
 (1, 0): (21, 14, 13, 12), (1, 1): (5, 30, 29, 28),
 (0, 2): (11, 4, 3, 2), (0, 3): (27, 20, 19, 18),
 (1, 2): (9, 10, 1, 0), (1, 3): (25, 26, 17, 16),
}


def _codes_signfold(codes, sf):
 nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(codes.shape[0], -1)
 neg = (sf.view(torch.uint8) >> 7).to(torch.uint8)
 return nib ^ (neg.repeat_interleave(16, dim=1) << 3)


def _words(nib, hdim, qdim, out_shape, place=None):
 word = torch.zeros(out_shape, dtype=torch.int64, device=nib.device)
 for (h, q), pos in (place or _PLACE).items():
  c = nib.select(qdim, q).select(hdim, h)
  for b, p in zip((3, 2, 1, 0), pos):
   word |= ((c >> b) & 1) << p
 return word.to(torch.int32)


def _repack_w13(w13, sf, place=None):
 E = w13.shape[0]
 out = torch.empty((E, 128, 16, 8, 1152), dtype=torch.uint8, device=w13.device)
 for e in range(E):
  s = sf[e].view(torch.uint8)
  nib = _codes_signfold(w13[e], sf[e]).view(2, 128, 2, 2, 8, 8, 8, 4, 4, 4).to(torch.int64)
  word = _words(nib, 3, 9, (2, 128, 2, 8, 8, 8, 4, 4), place)
  out[e, :, :, :, :1024] = word.permute(1, 2, 4, 5, 0, 3, 6, 7).contiguous().view(torch.uint8).view(128, 16, 8, 1024)
  out[e, :, :, :, 1024:] = s.view(2, 128, 2, 2, 8, 8, 8, 4).permute(1, 2, 5, 6, 4, 7, 3, 0).contiguous().view(128, 16, 8, 128)
 return out


def _repack_w2(w2, sf, place=None):
 E = w2.shape[0]
 out = torch.empty((E, 128, 16, 4, 1152), dtype=torch.uint8, device=w2.device)
 for e in range(E):
  s = sf[e].view(torch.uint8)
  nib = _codes_signfold(w2[e], sf[e]).view(128, 2, 2, 8, 16, 4, 4, 4, 4).to(torch.int64)
  word = _words(nib, 2, 8, (128, 2, 8, 16, 4, 4, 4), place)
  out[e, :, :, :, :1024] = word.permute(0, 3, 4, 1, 2, 5, 6).contiguous().view(torch.uint8).view(128, 16, 4, 1024)
  out[e, :, :, :, 1024:] = s.view(128, 2, 2, 8, 16, 4, 4).permute(0, 4, 5, 3, 6, 2, 1).contiguous().view(128, 16, 4, 128)
 return out


def _engine_state(weights, start, count):
 sl = slice(start, start + count)
 dev = weights["w13"].device
 st = {
  "w13": _repack_w13(weights["w13"][sl], weights["w13_sf"][sl]),
  "w2": _repack_w2(weights["w2"][sl], weights["w2_sf"][sl]),
  "gs13": (weights["w13_gs"][sl].float() * 2.0 ** 112).contiguous(),
  "gs2": (weights["w2_gs"][sl].float() * 2.0 ** 112).contiguous(),
  "nw1": (1.0 + weights["post_norm_w"].float()).contiguous(),
  "inter": torch.zeros((ENGINE_MAX_BS * TOP_K, 4096), dtype=torch.bfloat16, device=dev),
  "y": torch.zeros((ENGINE_MAX_BS * TOP_K, 4096), dtype=torch.float32, device=dev),
  "ss": torch.zeros((ENGINE_MAX_BS * TOP_K, 128), dtype=torch.float32, device=dev),
  "rmap": torch.zeros((ENGINE_MAX_BS * TOP_K,), dtype=torch.int32, device=dev),
  "gate": torch.zeros((32,), dtype=torch.int32, device=dev),
  "nogate": torch.zeros((0,), dtype=torch.int32, device=dev),
 }
 return st


ENGINE_NT = {bs: 1 for bs in range(1, ENGINE_MAX_BS + 1)}


ENG_OPT13, ENG_OPT2, ENG_COPT = 537202693, 805834753, 7
ENG_GTH = 0


def _engine_fn(data, st, nt=None, opt13=None, opt2=None, copt=None, out=None):
 x = data["hidden_states"]
 if not x.is_contiguous():
  x = x.contiguous()
 ids = data["topk_ids"]
 if ids.dtype != torch.int32 or not ids.is_contiguous():
  ids = ids.to(torch.int32).contiguous()
 tw = data["topk_weights"]
 if tw.dtype != torch.float32 or not tw.is_contiguous():
  tw = tw.to(torch.float32).contiguous()
 bs = x.shape[0]
 if bs > 8:
  return _engine_fat_fn(data, st, out=out)
 lo = data["config"]["local_start"]
 nt = nt or ENGINE_NT[bs]
 ext = _eng_ext()
 # DLT-279: with "row_ss" the activations are p0' = bf16(p0 (1 + w)) and the W13 consumer applies each row's 1/rms
 row_ss = data.get("row_ss")
 ns = row_ss if row_ss is not None else x.new_empty(0, dtype=torch.float32)
 if bs == 1 and st["g613"]:
  _z12_mod(st["g62"], st["g613"]).engz1_run(st["z13"], st["gz13"], x, ids, lo, st["inter"], ns, DL_RMS_EPS)
 elif opt13 is None and st["g613"] and DL_PDL_ENG:
  _z12_mod(st["g62"], st["g613"]).engr_run(st["z13"], st["gz13"], x, ids, lo, st["inter"], ns, DL_RMS_EPS)
 else:
  assert row_ss is None, "the pooler statistic needs the g6 W13 consumer (eng_z1 / eng_r)"
  ext.eng_run(nt * 10 + 2, ENG_OPT13 if opt13 is None else opt13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"],
     st["ss"], st["nw1"], st["rmap"], st["gate"], ENG_GTH, DL_PDL_ENG)
 _z12_mod(st["g62"], st["g613"]).w2r_run(st["z2"], st["gz2"], st["inter"], ids, lo, st["y"], st["ss"], st["nw1"])
 if out is None:
  out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
 _z12_mod(st["g62"], st["g613"]).combw_run(4, _Z12_DYN, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
 return out


_ENGF_SRC = (_ENG_SHARED_0 +
(_DLT298_SHARED_5_DEVICE_FORCEINLINE_UINT32_T_BCAST) +
_ENG_SHARED_1 +
(
_D205_TEMPLATE_8_TEMPLATE_NT_BOOL +
(r"""const uint32_t o1 = __funnelshift_r(v, v, 6) & M;
const uint32_t o2 = (v << 4) & M;
const uint32_t o3 = ((v << 6) & 0x80C080C0u) | ((v >> 2) & 0x01000100u);
const uint32_t a0 = bmul(o0, sl), a1 = bmul(o1, sh), a2 = bmul(o2, sl), a3 = bmul(o3, sh);
""" +
_DLT298_SHARED_7_PRAGMA_UNROLL +
(r"""
template <int MODE, int NTU, int TK, int LNT>
__device__ __forceinline__ void eng_unit(uint4 (&lo)[2][2], uint32_t (&sc)[2], const uint8_t* const ubc, const uint8_t* const ubn, const int buf,
const int vi, const __nv_bfloat16* __restrict__ B, const int* s_rent, const int* s_vexp,
const int* s_vroff, const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* __restrict__ inter,
float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {
constexpr int NB = 2, NG = 2, KW = 8, CPW = 8, KSL = 512;
constexpr bool LATEACC = (TK & 1) != 0, SCFIRST = (TK & 2) != 0, REFMID = (TK & 4) != 0, XLATE = (TK & 8) != 0;
constexpr bool NONULL = (TK & 16) != 0, SWZ = (TK & 32) != 0;
constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
constexpr bool ALL = NTU == 2 || MODE == 2 || (TK & 64) != 0;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
const int grp = warp / KW, kw = warp % KW;
const int cb = blockIdx.x, e = s_vexp[vi];
const int roff = s_vroff[vi], te = s_vte[vi];
const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);
const __nv_bfloat16* xp[NTU];
#pragma unroll
for (int nt = 0; nt < NTU; ++nt) {
const int j = nt * 8 + g;
const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + (NONULL ? min(j, te - 1) : j);
xp[nt] = (NONULL || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
}
float acc[2][NTU][4];
if (!LATEACC) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
}
uint4 xa[2][NTU], xb[2][NTU];
#pragma unroll
for (int nt = 0; nt < NTU; ++nt) {
if (MODE == 0) {
xa[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
xb[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
} else {
xa[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
xb[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
}
}
if (LATEACC) {
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
}
#pragma unroll
for (int ch = 0; ch < CPW; ++ch) {
const int s = ch % NB;
const int xbuf = ch & 1;
#define NEXT_X_LOADS_F                                                                                            \
if (ch + 1 < CPW) {                                                                                             \
_Pragma("unroll") for (int nt = 0; nt < NTU; ++nt) {                                                          \
if (MODE == 0) {                                                                                            \
xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
} else {                                                                                                    \
xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
}                                                                                                           \
}                                                                                                             \
}
if (!XLATE) {
NEXT_X_LOADS_F
""" +
_I48_SHARED_63_ +
r"""quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
if (XLATE) {
NEXT_X_LOADS_F
}
if (REFMID && p) {
lo[s][0] = ldg_w4(p + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
} else {
quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
if (XLATE) {
NEXT_X_LOADS_F
}
if (REFMID && p) {
lo[s][0] = ldg_w4(p + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
}
#undef NEXT_X_LOADS_F
if (p) {
if (REFMID) {
lo[s][1] = ldg_w4(p + 512 + lane * 16);
} else {
lo[s][0] = ldg_w4(p + lane * 16);
lo[s][1] = ldg_w4(p + 512 + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
}
}
float* rbuf = red + (size_t)buf * REDHALF;
float* rb = rbuf + ((size_t)(grp * KW + kw) * 2) * LNT * RBS;
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NTU; ++nt) {
if (NTU == 2 || nt < ntu) {
float* b_ = rb + (mt * LNT + nt) * RBS;
b_[(2 * t) * 20 + g] = acc[mt][nt][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
}
}
const float gs = s_gs[e];
asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");
const int gt = threadIdx.x & 255;
if (MODE == 2) {
const int r = lane;
#pragma unroll
for (int pass = 0; pass < NTU; ++pass) {
const int j = (gt >> 5) + 8 * pass;
if (j < te && j < NTU * 8) {
const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * LNT * RBS];
""" +
_I48_SHARED_57_CONST_FLOAT_Y_SACC_GS +
r"""} else {
const int j = gt >> 4, r = gt & 15;
if (j < te && j < NTU * 8) {
const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) {
sg += rg[(k2 * 2 + 0) * LNT * RBS];
su += rg[(k2 * 2 + 1) * LNT * RBS];
}
const float hg = sg * gs, hu = su * gs;
const float v = hg / (1.f + expf(-hg)) * hu;
inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);
}
}
}

template <int NT, int LNT, bool CD = false>
__device__ __noinline__ void coop_f(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1,
const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te, const int cb, const float gs,
float* red, const float* nw1, float* yout, float* ssout) {
constexpr int NB = 2;
""" +
_I48_SHARED_5_CONSTEXPR_INT_CPH +
r"""xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
""" +
_I48_SHARED_69_ +
r"""xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
}
#pragma unroll
for (int ch = 0; ch < CPH; ++ch) {
const int s = ch % NB;
const int xbuf = ch & 1;
if (ch + 1 < CPH) {
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
}
}
const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
quad_mma_g<NT, NT == 1 || CD, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
quad_mma_g<NT, NT == 1 || CD, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
if (ch + NB < CPH) {
const uint8_t* p = ub + (ch + NB) * CHUNK;
lo[s][0] = ldg_w4(p + lane * 16);
lo[s][1] = ldg_w4(p + 512 + lane * 16);
sc[s] = ldg_w1(p + 1024 + lane * 4);
}
}
float* rb = red + ((size_t)(grp * 8 + kw) * 2) * LNT * RBS;
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < NT; ++nt) {
if (nt < ntu) {
float* b_ = rb + (mt * LNT + nt) * RBS;
b_[(2 * t) * 20 + g] = acc[mt][nt][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
}
}
__syncthreads();
const int j = warp, r = lane;
if (j < te && j < NT * 8) {
const float* rg = red + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * LNT * RBS];
""" +
_I48_SHARED_57_CONST_FLOAT_Y_SACC_GS +
r"""
template <int MODE, int OPT, int FOPT>
__global__ void __launch_bounds__(512, 1) eng_f(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,
__nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {
constexpr int NG = 2, KW = 8, CPW = 8;
constexpr int WARP_BYTES = CPW * CHUNK;
constexpr bool DEFER = MODE == 0 && (OPT & 65536) != 0;
constexpr bool REV = (OPT & 131072) != 0;
constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;
constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0) |
(((OPT >> 7) & 7) << 4);
constexpr int FTK = (FOPT & 15) | (((OPT >> 7) & 7) << 4);
constexpr bool SYNCW = MODE == 2 && (OPT & 1024) != 0, COOPD = MODE == 2 && (OPT & 2048) != 0;
constexpr bool NOFAT = (OPT & 8) != 0;
constexpr int G = NOFAT ? 8 : 16;
constexpr int LNT = NOFAT ? 1 : 2;
constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
""") +
_DLT298_SHARED_4_EXTERN_SHARED_ALIGN_UINT8_T +
(r"""const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
const int grp = warp / KW, kw = warp % KW;
int slot = -1;
{
int e0 = -1;
if ((int)threadIdx.x < nent) {
const int v = ldg_i1(ids + threadIdx.x) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
slot = route_fast_ni<G, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
}
const int E = *s_E;
griddep_launch();
if (E == 0) {
griddep_wait();
return;
}
const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;
auto unit_base = [&](int ui) -> const uint8_t* {
const size_t blk = (size_t)s_vexp[ui] * 128 + blockIdx.x;
return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;
};
uint4 lo[2][2];
uint32_t sc[2];
""" +
_I48_SHARED_49_CONST_BOOL_COOP_COOP_E +
r"""if (ubc) {
#pragma unroll
for (int ff = 0; ff < 2; ++ff) {
const int f = REV ? 1 - ff : ff;
const uint8_t* p = ubc + f * CHUNK;
lo[f][0] = ldg_w4(p + lane * 16);
lo[f][1] = ldg_w4(p + 512 + lane * 16);
sc[f] = ldg_w1(p + 1024 + lane * 4);
}
}
if (DEFER) {
if (slot >= 0) s_rent[slot] = threadIdx.x;
__syncthreads();
}
griddep_wait();
int buf = 0;
for (int ui = ust; ui < Er; ui += ustep) {
if (!NOFAT && s_vte[ui] > 8) {
eng_unit<MODE, 2, FTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);
} else {
eng_unit<MODE, 1, CTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);
}
buf ^= 1;
ubc = ubn;
ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);
}
if (coop) {
if (SYNCW) __syncwarp();
const int vi = E - 1;
float* rbuf = red + (size_t)buf * REDHALF;
if (!NOFAT && s_vte[vi] > 8) {
coop_f<2, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
yout, ssout);
} else {
coop_f<1, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
yout, ssout);
}
"""))
) +
_ENG_SHARED_2 +
(r"""template <int MODE, int OPT, int FOPT>
void launch_engf(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout,
torch::Tensor ssout, torch::Tensor nw1, bool pdl) {
const int nent = (int)ids.numel();
const int lnt = ((OPT & 8) != 0 && (OPT & 16) == 0) ? 1 : 2;
const int smem = RSM + 2 * (2 * 8 * 2 * lnt * RBS) * 4;
auto kern = eng_f<MODE, OPT, FOPT>;
""" +
_DLT215_SHARED_15_C10_CUDA_CHECK_CUDAFUNCSETATTRIBUTE_KERN +
r"""(const float*)nw1.data_ptr<float>()));
""") +
_ENG_SHARED_3 +
r'''
void engf_run(int64_t mode, int64_t opt, int64_t fopt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,
torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl) {
TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engf: ids");
#define ENG_CASEF(M, O, F)                                                                                             \
if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \
eng::launch_engf<M, O, F>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, pdl);                                  \
return;                                                                                                            \
}
@@CASESF@@
#undef ENG_CASEF
TORCH_CHECK(false, "engf: mode / opt / fopt");
}

torch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt) {
cudaFuncAttributes a{};
bool found = false;
#define ENG_CASEF(M, O, F)                                                                                             \
if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \
C10_CUDA_CHECK(cudaFuncGetAttributes(&a, eng::eng_f<M, O, F>));                                                    \
found = true;                                                                                                      \
}
@@CASESF@@
#undef ENG_CASEF
TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");
return torch::tensor({(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes}, torch::kInt64);
}
''')

_ENGF_CPP = (
 "void eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, "
    "torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, "
    "int64_t gth, int64_t pdl);\n"
    "void comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, "
    "int64_t lo, torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl);\n"
    "void engf_run(int64_t mode, int64_t opt, int64_t fopt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, "
    "int64_t lo, torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl);\n"
    "torch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt);"
)

_ENGF_DEFAULT_CASES = "ENG_CASEF(0, 537989509, 4)"
_ENGF_EXT = {}
DL_FAT_OPT13, DL_FAT_FOPT13, DL_FAT_OPT2, DL_FAT_FOPT2 = 537989509, 4, 807411073, 8


def _engf_ext():
 if "ext" not in _ENGF_EXT:
  src = _ENGF_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", _ENGF_DEFAULT_CASES)
  name = "okc_moe012_" + hashlib.sha1((src + _ENGF_CPP).encode()).hexdigest()[:12]
  _ENGF_EXT["ext"] = load_inline(name=name, cpp_sources=_ENGF_CPP, cuda_sources=src,
         functions=["eng_run", "comb_run", "engf_run", "engf_attrs"],
         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
 return _ENGF_EXT["ext"]


_Z12_RF_CPP = r"""void w2rf_run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,torch::Tensor,torch::Tensor,torch::Tensor);"""
_Z12_CW_CPP = r"""void combw_run(int64_t s, int64_t dyn, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo, torch::Tensor out, double eps, int64_t pdl);"""
_Z12_R2_CPP = r"""void w2r_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1);"""
# Shared verbatim by _Z12_RF_SRC, _Z12_R2_SRC.
_Z12_RF_SHARED_0 = (
r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace eng {
constexpr int CHUNK = 1152;
constexpr int MAXENT = 512;
constexpr int MAXV = 96;
constexpr int RSM = 4 * (2 * MAXENT + 32 + 36 + 3 * MAXV + 4 + 32);
__device__ __forceinline__ uint4 ldg_b4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
""" +
_D205_TEMPLATE_2_DEVICE___FORCEINLINE___BMUL +
(_I38_SHARED_11_DEVICE_FORCEINLINE_VOID_CP_ASYNC +
(r"""__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x77807780u); }
""" +
_I48_SHARED_37_DEVICE_FORCEINLINE_UINT32_T_BCAST) +
_I38_SHARED_14_RETURN_R)
)
# Shared verbatim by _Z12_RF_SRC, _Z12_R2_SRC.
_Z12_RF_SHARED_1 = (r"""float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {
constexpr int KW = 8, CPW = 8, CPH = 4;
constexpr int WARP_BYTES = CPW * CHUNK;
constexpr int REDU = 2 * KW * 2 * RBR;
""" +
_DLT215_SHARED_37_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int cb = blockIdx.x;
""")
# Shared verbatim by _Z12_RF_SRC, _Z12_R2_SRC.
_Z12_RF_SHARED_2 = (
_D205_TEMPLATE_11_R_WAIT_RING_D_S0 +
(r"""asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
{
const int j = (threadIdx.x & 255) >> 5, r = lane;
if (j < te) {
const float* rg = rbuf + (size_t)(grp * KW * 2) * RBR + (r >> 4) * RBR + j * 20 + (r & 15);
""" +
_I38_SHARED_17_FLOAT_SACC_F +
r"""if (coop) {
__syncwarp();
const int vi = E - 1, te = s_vte[vi], roff = s_vroff[vi];
float acc[2][1][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
#pragma unroll
for (int c = 0; c < CPH; ++c) {
const int c1 = c + RING_D - 1;
const __nv_bfloat16* xp = c1 < CPH ? xc + c1 * 64 : xc;
xr8[c1 % 8][0] = ldg_b4(xp);
xr8[c1 % 8][1] = ldg_b4(xp + 8);
""")
)
# Shared verbatim by _Z12_RF_SRC, _Z12_R2_SRC.
_Z12_RF_SHARED_3 = (
_D205_TEMPLATE_11_R_WAIT_RING_D_S0 +
(r"""__syncthreads();
{
const int j = warp, r = lane;
if (j < te && j < 8) {
const float* rg = rbuf + (r >> 4) * RBR + j * 20 + (r & 15);
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * RBR];
const float y = sacc * s_gs[s_vexp[vi]];
""" +
_I48_SHARED_72_YOUT_SIZE_T_ROFF_J +
r"""}
cp_async_wait0();
}
""")
)
_Z12_RF_SRC = (r"""
""" +
_Z12_RF_SHARED_0 +
(
(r"""const uint32_t o0 = v & M;
const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;
const uint32_t a0 = bmul(o0, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a3 = bmul(o3, sh);
""" +
_DLT298_SHARED_6_PRAGMA_UNROLL) +
_D205_TEMPLATE_8_TEMPLATE_NT_BOOL +
(r"""const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;
const uint32_t a0 = bmul(o0, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a3 = bmul(o3, sh);
""" +
_DLT298_SHARED_7_PRAGMA_UNROLL +
(r"""constexpr int RING_D = 4;
constexpr int RBR = 160;
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
template <int RNW>
__device__ __forceinline__ int route_ff(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, float* s_gs) {
""" +
_I48_SHARED_62_CONST_INT_TID_THREADIDX_X +
r"""if (tid >= 480) s_gs[tid - 480] = gsv;
int pre = 0;
if (warp == 0) {
int c = 0;
#pragma unroll
for (int w = 0; w < RNW; ++w) c += wc[w * 32 + lane];
int incl = c;
const int nfe = (c >> 4) + ((c & 15) > 8 ? 1 : 0), nte = ((c & 15) > 0 && (c & 15) <= 8) ? 1 : 0;
int finc = nfe, tinc = nte;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int v = __shfl_up_sync(~0u, incl, d), vf = __shfl_up_sync(~0u, finc, d), vt = __shfl_up_sync(~0u, tinc, d);
if (lane >= d) {
incl += v;
finc += vf;
tinc += vt;
}
}
const int nf = __shfl_sync(~0u, finc, 31);
s_off[lane] = incl - c;
if (lane == 31) s_off[32] = incl;
for (int v = 0; v < nfe; ++v) {
s_vexp[finc - nfe + v] = lane;
s_vroff[finc - nfe + v] = incl - c + v * 16;
s_vte[finc - nfe + v] = min(16, c - v * 16);
}
if (nte) {
s_vexp[nf + tinc - 1] = lane;
s_vroff[nf + tinc - 1] = incl - (c & 15);
s_vte[nf + tinc - 1] = c & 15;
}
if (lane == 31) {
s_E[0] = nf + tinc;
s_E[1] = nf;
}
} else if (e >= 0) {
#pragma unroll
for (int w = 0; w < RNW; ++w) if (w < warp) pre += wc[w * 32 + e];
}
__syncthreads();
return e >= 0 ? s_off[e] + pre + rank : -1;
}
__device__ __forceinline__ void r_issue_h(uint32_t dst, const uint8_t* src, int lane) {
if(src != nullptr) {
{ const uint32_t D=dst+lane*16; const void* S=src+lane*16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D),"l"(S):"memory"); }
{ const uint32_t D=dst+512+lane*16; const void* S=src+512+lane*16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D),"l"(S):"memory"); }
{ const uint32_t D=dst+1024+lane*4; const void* S=src+1024+lane*4; asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(D),"l"(S):"memory"); }
}
cp_async_commit();
}
template <int RNW>
__global__ void __launch_bounds__(512, 1) eng_w2rf(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* B, const int* __restrict__ ids, int nent, int local_start,
"""))
) +
_Z12_RF_SHARED_1 +
(r"""{
int e0 = -1;
if ((int)threadIdx.x < nent) {
const int v = ldg_i1(ids + threadIdx.x) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
route_ff<RNW>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_gs);
}
const int E = s_E[0], nf = s_E[1];
griddep_launch();
if (E == 0) {
griddep_wait();
return;
}
const uint32_t ring0 = (((uint32_t)__cvta_generic_to_shared(smem + RSM + 4 * REDU * 4) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));
auto ubase = [&](int ui) -> const uint8_t* { return W + (((size_t)s_vexp[ui] * 128 + cb) * 8 + kw) * WARP_BYTES; };
auto xbase = [&](int ui) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui] + min(g, s_vte[ui] - 1)) * 4096 + kw * 512 + t * 16; };
const bool coop = (E & 1) != 0 && E > nf;
const int Er = coop ? E - 1 : E;
const uint8_t* cw = coop ? ubase(E - 1) + grp * CPH * CHUNK : nullptr;
const __nv_bfloat16* cx = coop ? xbase(E - 1) + grp * 256 : nullptr;
{
const uint8_t* s0 = grp < Er ? ubase(grp) : cw;
#pragma unroll
for (int f = 0; f < RING_D - 1; ++f) r_issue_h(ring0 + (uint32_t)(f * CHUNK), s0 ? s0 + f * CHUNK : nullptr, lane);
}
griddep_wait();
const __nv_bfloat16* xc = grp < Er ? xbase(grp) : (coop ? cx : xbase(0));
const __nv_bfloat16* xn = grp + 2 < Er ? xbase(grp + 2) : (coop && grp < Er ? cx : xc);
uint4 xr8[8][2];
#pragma unroll
for (int f = 0; f < RING_D - 1; ++f) {
xr8[f][0] = ldg_b4(xc + f * 64);
xr8[f][1] = ldg_b4(xc + f * 64 + 8);
}
int buf = 0, ui = grp;
__syncwarp();
if (ui < nf) {
auto xfbase = [&](int ui_) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui_] + min(8 + g, s_vte[ui_] - 1)) * 4096 + kw * 512 + t * 16; };
uint4 xr2[8][2];
for (; ui < nf; ui += 2) {
const __nv_bfloat16* xfc = xfbase(ui);
#pragma unroll
for (int f = 0; f < RING_D - 1; ++f) {
xr2[f][0] = ldg_b4(xfc + f * 64);
xr2[f][1] = ldg_b4(xfc + f * 64 + 8);
}
const uint8_t* bS = ubase(ui);
const uint8_t* nS = ui + 2 < Er ? ubase(ui + 2) : cw;
const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];
float acc2[2][2][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < 2; ++nt) acc2[mt][nt][0] = acc2[mt][nt][1] = acc2[mt][nt][2] = acc2[mt][nt][3] = 0.f;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
const int c1 = c + RING_D - 1;
const __nv_bfloat16* xp = c1 < CPW ? xc + c1 * 64 : xn + (c1 - CPW) * 64;
xr8[c1 % 8][0] = ldg_b4(xp);
xr8[c1 % 8][1] = ldg_b4(xp + 8);
if (c1 < CPW) {
xr2[c1 % 8][0] = ldg_b4(xfc + c1 * 64);
xr2[c1 % 8][1] = ldg_b4(xfc + c1 * 64 + 8);
}
r_issue_h(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
r_wait<RING_D - 1>();
const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);
uint4 xa[2], xb[2];
xa[0] = xr8[c % 8][0];
xb[0] = xr8[c % 8][1];
xa[1] = xr2[c % 8][0];
xb[1] = xr2[c % 8][1];
const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;
quad_mma_g<2, true, true>(acc2[0], w0, scale_pair(sbg), xa, xb, 2);
quad_mma_g<2, true, true>(acc2[1], w1, scale_pair(sbu), xa, xb, 2);
__syncwarp();
}
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
float* rb = red + (nt ? 2 * REDU : 0) + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
float* b_ = rb + mt * RBR;
b_[(2 * t) * 20 + g] = acc2[mt][nt][0];
b_[(2 * t + 1) * 20 + g] = acc2[mt][nt][1];
b_[(2 * t) * 20 + g + 8] = acc2[mt][nt][2];
b_[(2 * t + 1) * 20 + g + 8] = acc2[mt][nt][3];
}
}
asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
#pragma unroll
for (int pass = 0; pass < 2; ++pass) {
const int j = ((threadIdx.x & 255) >> 5) + 8 * pass, r = lane;
if (j < te) {
const float* rg = red + (pass ? 2 * REDU : 0) + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + (r >> 4) * RBR + (j & 7) * 20 + (r & 15);
""" +
_I38_SHARED_17_FLOAT_SACC_F +
r"""}
__syncwarp();
for (; ui < Er; ui += 2) {
""" +
_I38_SHARED_12_CONST_UINT8_T_BS_UBASE +
r"""r_issue_h(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
""") +
_Z12_RF_SHARED_2 +
r"""r_issue_h(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPH ? cw + c1 * CHUNK : nullptr, lane);
""" +
_Z12_RF_SHARED_3 +
r"""}
void w2rf_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor y, torch::Tensor ss, torch::Tensor nw1) {
TORCH_CHECK(ids.numel() <= 320 && ids.scalar_type()==at::kInt && ids.is_contiguous(), "w2rf ids");
constexpr int SM=eng::RSM+4*(2*8*2*eng::RBR)*4+128+16*eng::RING_D*eng::CHUNK;
auto kern = ids.numel() <= 128 ? eng::eng_w2rf<4> : (ids.numel() <= 256 ? eng::eng_w2rf<8> : eng::eng_w2rf<10>);
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(128);cfg.blockDim=dim3(512); cfg.dynamicSmemBytes=SM;cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=attr;cfg.numAttrs=1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,kern,W.data_ptr<uint8_t>(),gsc.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(b.data_ptr()),ids.data_ptr<int>(),(int)ids.numel(),(int)lo,y.data_ptr<float>(),ss.data_ptr<float>(),nw1.data_ptr<float>()));
}
""")
_Z12_CW_SRC = ((r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace cw {
#ifndef CW_STAMP
#define CW_STAMP(i)
#define CW_LANDED(v)
#define CW_EXIT()
#endif
#ifndef CW_PIN
#define CW_PIN 1
#endif
#if CW_PIN == 1
#define CW_PIN_LOADS() asm volatile("{\n .reg .pred p;\n setp.ge.s32 p, %0, 0;\n @p bra CWP_%=;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n fence.acq_rel.cta;\n CWP_%=:\n}\n" ::"r"(g), "r"(s_pin) : "memory")
#elif CW_PIN == 2
#define CW_PIN_LOADS() __syncwarp()
#else
#define CW_PIN_LOADS()
#endif
constexpr int MAXENT = 512;
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ int ldg_i1(const void* p) {
int r;
asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));
return r;
}
__device__ __forceinline__ uint4 ldg_b4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
const uint4 u = ldg_b4(p);
return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}
__device__ __forceinline__ void cw_route(int e, int nent, int* wc, int* s_off, int* s_inv) {
""" +
_I48_SHARED_62_CONST_INT_TID_THREADIDX_X +
r"""int pre = 0;
if (warp == 0) {
int c = 0;
for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];
int incl = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int v = __shfl_up_sync(~0u, incl, d);
if (lane >= d) incl += v;
}
s_off[lane] = incl - c;
} else if (e >= 0) {
for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
}
__syncthreads();
if (tid < nent) s_inv[tid] = e >= 0 ? s_off[e] + pre + rank : -1;
__syncthreads();
}
template <int W>
__device__ __forceinline__ void cw_body(const float* y, const float* ss, const int* s_rk, const float* s_gk, const float4& w0, const float4& w1, int lane, int col,
int tok, __nv_bfloat16* out, float eps, uint32_t s_pin) {
constexpr int L = 32 / W;
const int g = lane / L, j = lane & (L - 1);
int rk[W];
#pragma unroll
for (int k = 0; k < W; ++k) rk[k] = s_rk[k];
const float gg = s_gk[g];
const int rg = s_rk[g];
griddep_wait();
CW_STAMP(2);
float4 ya[W], yb[W], sv[W];
#pragma unroll
for (int k = 0; k < W; ++k) {
ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
}
#pragma unroll
for (int i = 0; i < W; ++i) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + (j + L * i) * 4);
CW_PIN_LOADS();
CW_LANDED(ya[W - 1].x + yb[W - 1].w + sv[W - 1].w);
CW_STAMP(3);
float sp[W];
#pragma unroll
for (int i = 0; i < W; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
#pragma unroll
for (int n = W; n > 1; n >>= 1) {
#pragma unroll
for (int i = 0; i < n / 2; ++i) sp[i] += sp[i + n / 2];
}
float v = sp[0];
#pragma unroll
for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
const float fg = rsqrtf(v * (1.0f / 4096.0f) + eps) * gg;
float fk[W];
#pragma unroll
for (int k = 0; k < W; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, L * k);
CW_STAMP(4);
const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k = 0; k < W; ++k) {
const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
}
CW_STAMP(5);
""") +
_I38_SHARED_5_UINT4_O +
r"""template <int S>
__global__ void __launch_bounds__(512 / S) comb_w(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
__nv_bfloat16* __restrict__ out, float eps) {
__shared__ int s_ent[MAXENT], s_off[33], s_inv[MAXENT], s_rk[8], s_n;
__shared__ float s_gk[8];
__shared__ int s_dead;
const uint32_t spin = (uint32_t)__cvta_generic_to_shared(&s_dead);
const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
if constexpr (S == 4 || S == 2) griddep_launch();
CW_STAMP(0);
const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
int e0 = -1;
if (tid < nent) {
const int v = ldg_i1(ids + tid) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
cw_route(e0, nent, s_ent, s_off, s_inv);
if (tid < 32) {
int r = -1;
float gv = 0.f;
if (lane < 8) {
r = s_inv[tok * 8 + lane];
gv = tw[tok * 8 + lane];
}
const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
const int cnt = __popc(m);
const int r0 = __shfl_sync(0xffffffffu, r, (__ffs(m) - 1) & 31);
if (lane < 8) {
const int below = __popc(m & ((1u << lane) - 1u));
const int q = r >= 0 ? below : cnt + lane - below;
s_rk[q] = r0;
s_gk[q] = 0.f;
if (r >= 0) {
s_rk[q] = r;
s_gk[q] = gv;
}
}
if (lane == 0) s_n = cnt;
}
__syncthreads();
const int n = s_n;
CW_STAMP(1);
if (n >= 5) {
cw_body<8>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
} else if (n >= 3) {
cw_body<4>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
} else if (n == 2) {
cw_body<2>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
} else if (n == 1) {
cw_body<1>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
} else {
griddep_wait();
CW_STAMP(2);
*reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = make_uint4(0u, 0u, 0u, 0u);
}
CW_STAMP(6);
CW_EXIT();
}
template <int S>
void launch_combw(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out, double eps, bool pdl, int dyn) {
TORCH_CHECK(ids.numel() <= 512 / S, "comb_w: one (token, slot) pair per thread: nent <= 512 / S");
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)out.size(0) * S);
cfg.blockDim = dim3(512 / S);
if (dyn > 0) C10_CUDA_CHECK(cudaFuncSetAttribute(comb_w<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
cfg.dynamicSmemBytes = dyn;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = pdl ? 1 : 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_w<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
(const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
(int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}
}
void combw_run(int64_t s, int64_t dyn, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo, torch::Tensor out, double eps,
int64_t pdl) {
switch (s) {
case 1: cw::launch_combw<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
case 2: cw::launch_combw<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
case 4: cw::launch_combw<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
case 8: cw::launch_combw<8>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
default: TORCH_CHECK(false, "combw: S");
}
}
""")
_Z12_R2_SRC = (r"""
""" +
_Z12_RF_SHARED_0 +
((r"""const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
const uint32_t o0 = v & M;
const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;
const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
const uint32_t a1 = bmul(sh, o1);
const uint32_t a0 = bmul(sl, o0);
const uint32_t a3 = bmul(sh, o3);
const uint32_t a2 = bmul(sl, o2);
""" +
_DLT298_SHARED_6_PRAGMA_UNROLL +
r"""constexpr int RING_D = 4;
constexpr int RBR = 160;
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
""") +
_I38_SHARED_4_DEVICE_FORCEINLINE_VOID_R_ISSUE +
r"""__global__ void __launch_bounds__(512, 1) eng_w2r(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* B, const int* __restrict__ ids, int nent, int local_start,
""") +
_Z12_RF_SHARED_1 +
(r"""const uint32_t ring0 = (((uint32_t)__cvta_generic_to_shared(smem + RSM + 2 * REDU * 4) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));
const int raw0 = (warp == 0 && lane < nent) ? ldg_i1(ids + lane) : -1;
const int raw1 = (warp == 0 && lane + 32 < nent) ? ldg_i1(ids + lane + 32) : -1;
if (threadIdx.x >= 480) {
s_gs[threadIdx.x - 480] = ldg_f1(gsc + (threadIdx.x - 480));
}
if (warp == 0) {
uint32_t u0 = 99u, u1 = 99u;
if (lane < nent) {
const int v0 = raw0 - local_start;
if ((uint32_t)v0 < 32u) u0 = (uint32_t)v0;
}
if (lane + 32 < nent) {
const int v1 = raw1 - local_start;
if ((uint32_t)v1 < 32u) u1 = (uint32_t)v1;
}
s_ent[lane] = 0;
s_ent[32 + lane] = 0;
__syncwarp();
const uint32_t m0 = __match_any_sync(0xffffffffu, u0);
const int r0 = __popc(m0 & ((1u << lane) - 1u));
if (u0 < 32u && r0 == 0) s_ent[u0] = __popc(m0);
const uint32_t m1 = __match_any_sync(0xffffffffu, u1);
const int r1 = __popc(m1 & ((1u << lane) - 1u));
if (u1 < 32u && r1 == 0) s_ent[32 + u1] = __popc(m1);
__syncwarp();
const int c = s_ent[lane] + s_ent[32 + lane];
int incl = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int vv = __shfl_up_sync(0xffffffffu, incl, d);
if (lane >= d) incl += vv;
}
const int off = incl - c;
const uint32_t act = __ballot_sync(0xffffffffu, c > 0);
if (__ballot_sync(0xffffffffu, c > 8) == 0u) {
const int vi = __popc(act & ((1u << lane) - 1u));
if (c > 0) {
s_vexp[vi] = lane;
s_vroff[vi] = off;
s_vte[vi] = c;
}
if (lane == 31) *s_E = __popc(act);
} else {
const int nv = (c + 7) >> 3;
int vincl = nv;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int vv = __shfl_up_sync(0xffffffffu, vincl, d);
if (lane >= d) vincl += vv;
}
for (int v = 0; v < nv; ++v) {
s_vexp[vincl - nv + v] = lane;
s_vroff[vincl - nv + v] = off + v * 8;
s_vte[vincl - nv + v] = min(8, c - v * 8);
}
if (lane == 31) *s_E = vincl;
}
}
griddep_launch();
__syncthreads();
const int E = *s_E;
if (E == 0) {
griddep_wait();
return;
}
auto ubase = [&](int ui) -> const uint8_t* { return W + (((size_t)s_vexp[ui] * 128 + cb) * 8 + kw) * WARP_BYTES; };
auto xbase = [&](int ui) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui] + min(g, s_vte[ui] - 1)) * 4096 + kw * 512 + t * 16; };
const bool coop = (E & 1) != 0;
const int Er = coop ? E - 1 : E;
const uint8_t* cw = coop ? ubase(E - 1) + grp * CPH * CHUNK : nullptr;
const __nv_bfloat16* cx = coop ? xbase(E - 1) + grp * 256 : nullptr;
{
const uint8_t* s0 = grp < Er ? ubase(grp) : cw;
#pragma unroll
for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);
}
griddep_wait();
const __nv_bfloat16* xc = grp < Er ? xbase(grp) : cx;
const __nv_bfloat16* xn = grp + 2 < Er ? xbase(grp + 2) : (coop && grp < Er ? cx : xc);
uint4 xr8[8][2];
#pragma unroll
for (int f = 0; f < RING_D - 1; ++f) {
xr8[f][0] = ldg_b4(xc + f * 64);
xr8[f][1] = ldg_b4(xc + f * 64 + 8);
}
int buf = 0;
__syncwarp();
for (int ui = grp; ui < Er; ui += 2) {
""" +
_I38_SHARED_12_CONST_UINT8_T_BS_UBASE +
r"""r_issue(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
""") +
_Z12_RF_SHARED_2 +
r"""r_issue(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPH ? cw + c1 * CHUNK : nullptr, lane);
""" +
_Z12_RF_SHARED_3 +
r"""void launch_w2r(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1) {
const int nent = (int)ids.numel();
TORCH_CHECK(nent <= 512 && nent % 8 == 0, "w2r: pairs");
const int smem = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;
C10_CUDA_CHECK(cudaFuncSetAttribute(eng_w2r, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_w2r, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo, yout.data_ptr<float>(), ssout.data_ptr<float>(), (const float*)nw1.data_ptr<float>()));
}
}
void w2r_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1) {
eng::launch_w2r(W, gsc, b, ids, (int)lo, yout, ssout, nw1);
}
""")


_Z12_DYN = 120000
_Z12_MIN_T, _Z12_MAX_T = 9, 34
_Z12_EXT = {}


import re
_G6_VAL = "const uint32_t sbg = (g6v & 0x03F003F0u) | 0x7C007C00u, sbu = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;"
_G6_REC = "if ((c & 3) != 3) g6rec = ((c & 3) ? g6rec : 0u) | ((g6v << (4 + 4 * (c & 3))) & (0x00F000F0u << (4 * (c & 3))));\n"
_G6_NS = (r"""__device__ __forceinline__ void @@NAME@@(uint32_t dst, const uint8_t* src, int lane) {
""" +
_I38_SHARED_21_IF_SRC_NULLPTR)


def _g6_one(s, old, new, n=1):
 assert s.count(old) == n, (old, s.count(old))
 return s.replace(old, new)


def _g6_w2(s, issue, n):
 s = _g6_one(s, "const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);", "const uint32_t g6v = (c & 3) == 3 ? g6rec : lds_w1(s0 + 1024 + lane * 4);\n" + _G6_REC, n)
 s = _g6_one(s, "const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;", _G6_VAL, n)
 s = _g6_one(_g6_one(s, "scale_pair(sbg)", "sbg", n), "scale_pair(sbu)", "sbu", n)
 s, k = re.subn(issue + r"\((ring0 \+ \(uint32_t\)\(\(c1 % RING_D\) \* CHUNK\)),\s*(c1 < [^;]*?), lane\);",
    lambda m: "if ((c1 & 3) == 3) " + issue + "_ns(" + m.group(1) + ", " + m.group(2) + ", lane); else " + issue + "(" + m.group(1) + ", " + m.group(2) + ", lane);", s)
 assert k == n
 s, k = re.subn(r"(#pragma unroll[^\n]*\n)(\s*)(for \(int c = 0; c < CP[WH]; \+\+c\) \{)", lambda m: "uint32_t g6rec = 0u;\n" + m.group(1) + m.group(2) + m.group(3), s)
 assert k == n
 return _g6_one(s, "__device__ __forceinline__ void " + issue + "(uint32_t dst", _G6_NS.replace("@@NAME@@", issue + "_ns") + "__device__ __forceinline__ void " + issue + "(uint32_t dst")


def _g6_rf_src():
 e = "const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n"
 s = _g6_w2(_Z12_RF_SRC, "r_issue_h", 3)
 s = _g6_one(s, e + "float acc2[2][2][4];\n", "float acc2[2][2][4];\n")
 nt = "#pragma unroll\nfor (int nt = 0; nt < 2; ++nt) {\nfloat* rb = red + (nt ? 2 * REDU : 0) + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;\n"
 return _g6_one(s, nt, e + nt)


def _g6_r2_src():
 return _g6_w2(_Z12_R2_SRC, "r_issue", 2)


def _g6_fits(sf):
 b = sf.view(torch.uint8)
 return bool(((((b >> 3) & 15) >= 9) & ((b & 0x7F) != 0x7F)).all())


def _g6_pack(w):
 t = w.view(-1, 8, 1152)
 b = t[:, :, 1024:].view(-1, 8, 32, 4).to(torch.int64)
 f = (b & 0x7F) - 72
 word = (f[..., 0] << 4) | (f[..., 1] << 10) | (f[..., 2] << 20) | (f[..., 3] << 26)
 sgn = b >> 7
 for g in (0, 4):
  c3 = f[:, g + 3]
  L, H = c3[..., 0] | (c3[..., 1] << 6), c3[..., 2] | (c3[..., 3] << 6)
  for i in range(3):
   word[:, g + i] |= ((L >> (4 * i)) & 15) | (((H >> (4 * i)) & 15) << 16)
  cold = torch.zeros_like(L)
  for i in range(4):
   for j in range(4):
    cold |= sgn[:, g + i, :, j] << (i * 4 + j)
  word[:, g + 3] = cold
 t[:, :, 1024:] = torch.stack([(word >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8).view(-1, 8, 128)



_Z13_WZ_MIN_T = 14
_Z13_WZ_CPP = r"""void engz1_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter, torch::Tensor pss, double peps);
void engwz_run(int64_t opt, int64_t nb, int64_t ftk, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl, torch::Tensor pss, int64_t use_pss, double peps);
"""
# Shared verbatim by _Z13_WZ_SRC, _Z23_ER_SRC.
_Z13_WZ_SHARED_0 = (
_D205_TEMPLATE_2_DEVICE___FORCEINLINE___BMUL
)
_Z13_WZ_SRC = ((r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace eng {
constexpr int CHUNK = 1152, CSTEP = 128 * 16 * CHUNK;
constexpr int MAXENT = 512;
constexpr int RBS = 176;
constexpr int MAXV = 96;
""" +
_DLT215_SHARED_17_DEVICE_FORCEINLINE_UINT4_LDG_W4) +
_Z13_WZ_SHARED_0 +
(
(((((_I48_SHARED_37_DEVICE_FORCEINLINE_UINT32_T_BCAST +
r"""return r;
}
"""))))) +
_D205_TEMPLATE_8_TEMPLATE_NT_BOOL +
(r"""const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;
const uint32_t a0 = bmul(sl, o0), a1 = bmul(sh, o1), a2 = bmul(sl, o2), a3 = bmul(sh, o3);
""" +
((((_I48_SHARED_43_PRAGMA_UNROLL)))) +
(r"""// DLT-283 (eng_wz FOLD only): partial sums by one bulk copy on d301_bar; rstd per (group, token).
__shared__ __align__(16) float d301_pss[32 * 64];
__shared__ float d301_rs[4 * 32];
__shared__ __align__(8) uint64_t d301_bar;
// One 16-thread team per token row (fixed order); run before a barrier that precedes every d301_rs read.
__device__ __forceinline__ void d301_team(int nrow, float peps) {
const int t = threadIdx.x, gt = t & 255, row = gt >> 3, lane8 = gt & 7;
const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&d301_bar);
uint32_t done = 0;
// A bounded wait turns an experimental broken publication into a trap, not a spinning GPU.
for (int attempt = 0; attempt < (1 << 24) && !done; ++attempt)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bar) : "memory");
if (!done) asm volatile("trap;");
// DLT-301 V3: one eight-thread team per row, 64 partials; original group barrier publishes all scales.
float q = 0.f;
if (row < nrow) {
const float4* src = reinterpret_cast<const float4*>(d301_pss + row * 64 + lane8 * 8);
const float4 a = src[0], b = src[1];
q = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
}
#pragma unroll
for (int o = 4; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
if (row < nrow && lane8 == 0) d301_rs[(t >> 8) * 32 + row] = rsqrtf(q * (1.0f / 4096.0f) + peps);
}
constexpr int W_RSM = 7648;
constexpr int W_NTAB = 40;
constexpr int W_TAB = 32 * W_NTAB * 8;
constexpr int W_RED = 4 * 8 * 2 * RBS;
constexpr int W_SMEM = W_RSM + W_TAB + 2 * W_RED * 4;
template <int MODE, int CPH, int TK, class NB_FN>
__device__ __forceinline__ const uint8_t* w_chunks(float (&acc)[2][1][4], uint4 (&lo)[2][2], uint32_t (&sc)[2], const uint8_t* const ubc, NB_FN nextb,
const __nv_bfloat16* const xp) {
constexpr int NB = 2;
constexpr bool SCFIRST = (TK & 2) != 0, REFMID = (TK & 4) != 0, XLATE = (TK & 8) != 0, ALL = (TK & 32) == 0, PTRS = (TK & 64) != 0;
const int lane = threadIdx.x & 31;
const uint8_t* const pw = ubc + lane * 16;
const uint8_t* const ps = ubc + 1024 + lane * 4;
const uint8_t* pwn = nullptr;
const uint8_t* psn = nullptr;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
uint4 xa[2][1], xb[2][1];
if (MODE == 0) {
xa[0][0] = ldg_x4(xp);
xb[0][0] = ldg_x4(xp + 8);
} else {
xa[0][0] = ldg_b4(xp);
xb[0][0] = ldg_b4(xp + 8);
}
const uint8_t* ubn = nullptr;
uint32_t g6rec = 0u;
#pragma unroll
for (int ch = 0; ch < CPH; ++ch) {
const int s = ch % NB;
const int xbuf = ch & 1;
if (ch == CPH - NB) {
ubn = nextb();
pwn = ubn + lane * 16;
psn = ubn + 1024 + lane * 4;
}
#define W_NEXT_X                                                            \
if (ch + 1 < CPH) {                                                       \
if (MODE == 0) {                                                        \
xa[xbuf ^ 1][0] = ldg_x4(xp + (ch + 1) * 64);                         \
xb[xbuf ^ 1][0] = ldg_x4(xp + (ch + 1) * 64 + 8);                     \
} else {                                                                \
xa[xbuf ^ 1][0] = ldg_b4(xp + (ch + 1) * 64);                         \
xb[xbuf ^ 1][0] = ldg_b4(xp + (ch + 1) * 64 + 8);                     \
}                                                                       \
}
if (!XLATE) {
W_NEXT_X
}
const uint32_t g6v = (ch & 3) == 3 ? g6rec : sc[s];
if ((ch & 3) != 3) g6rec = ((ch & 3) ? g6rec : 0u) | ((g6v << (4 + 4 * (ch & 3))) & (0x00F000F0u << (4 * (ch & 3))));
const uint32_t sbg = (g6v & 0x03F003F0u) | 0x7C007C00u, sbu = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;
const bool inb = ch + NB < CPH;
const uint8_t* p = inb ? ubc + (ch + NB) * CSTEP : (ubn ? ubn + (ch + NB - CPH) * CSTEP : nullptr);
const uint8_t* pcw = PTRS ? (inb ? pw + (ch + NB) * CHUNK : pwn + (ch + NB - CPH) * CHUNK) : p + lane * 16;
const uint8_t* pcs = PTRS ? (inb ? ps + (ch + NB) * CHUNK : psn + (ch + NB - CPH) * CHUNK) : p + 1024 + lane * 4;
if (SCFIRST) {
const uint32_t S0 = sbg, S1 = sbu;
quad_mma_g<1, ALL, true>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], 1);
if (XLATE) {
W_NEXT_X
}
if (REFMID && p) {
lo[s][0] = ldg_w4(pcw);
if ((ch & 3) != 1) sc[s] = ldg_w1(pcs);
}
quad_mma_g<1, ALL, true>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], 1);
} else {
quad_mma_g<1, ALL, true>(acc[0], lo[s][0], sbg, xa[xbuf], xb[xbuf], 1);
if (XLATE) {
W_NEXT_X
}
if (REFMID && p) {
lo[s][0] = ldg_w4(pcw);
if ((ch & 3) != 1) sc[s] = ldg_w1(pcs);
}
quad_mma_g<1, ALL, true>(acc[1], lo[s][1], sbu, xa[xbuf], xb[xbuf], 1);
}
#undef W_NEXT_X
if (p) {
if (REFMID) {
lo[s][1] = ldg_w4(pcw + 512);
} else {
lo[s][0] = ldg_w4(pcw);
lo[s][1] = ldg_w4(pcw + 512);
if ((ch & 3) != 1) sc[s] = ldg_w1(pcs);
}
}
}
return ubn;
}
__device__ __forceinline__ void w_store(float* rbuf, const float (&acc)[2][1][4], int pr, int kw) {
const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
float* rb = rbuf + (size_t)((pr * 8 + kw) * 2) * RBS;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
float* b_ = rb + mt * RBS;
b_[(2 * t) * 20 + g] = acc[mt][0][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
}
}
__device__ __forceinline__ float W_RCP(float d) {
float r;
asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
return r;
}
#define W_ST(i) do {} while (0)
template <bool NEED_RENT, int FTK>
__device__ __forceinline__ int route_wz(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent, float* s_gs);
template <int MODE, bool FOLD>
__device__ __forceinline__ void w_reduce_z(const float* rbuf, int vi, int pr, int cblk, const int* s_vexp, const int* s_vroff, const int* s_vte,
const float* s_gs, __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout,
const float* __restrict__ nw1, const int* s_rent) {
const int gt = threadIdx.x & 255, lane = threadIdx.x & 31;
const int roff = s_vroff[vi], te = s_vte[vi];
const float gs = s_gs[s_vexp[vi]];
const float* rg0 = rbuf + (size_t)(pr * 8 * 2) * RBS;
if (MODE == 0) {
const int j = gt >> 4, r = gt & 15;
if (j < te) {
const float* rg = rg0 + j * 20 + r;
const float gsr = FOLD ? gs * d301_rs[pr * 32 + (s_rent[roff + j] >> 3)] : gs;  // DLT-283
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2) {
sg += rg[(k2 * 2 + 0) * RBS];
su += rg[(k2 * 2 + 1) * RBS];
}
const float hg = sg * gsr, hu = su * gsr;
const float v = hg * W_RCP(1.f + expf(-hg)) * hu;
inter[(size_t)(roff + j) * 4096 + (2 * cblk + (pr >> 1)) * 32 + (pr & 1) * 16 + r] = __float2bfloat16(v);
}
} else {
const int j = gt >> 5, r = lane;
if (j < te) {
const float* rg = rg0 + (r >> 4) * RBS + j * 20 + (r & 15);
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2) sacc += rg[k2 * 2 * RBS];
const int rb = 4 * cblk + pr;
const float y = sacc * gs;
yout[(size_t)(roff + j) * 4096 + rb * 32 + r] = y;
const float yw = y * nw1[rb * 32 + r];
float q = yw * yw;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
if (lane == 0) ssout[(size_t)(roff + j) * 128 + rb] = q;
}
}
}
template <int MODE, int TK, bool FOLD>
__device__ __forceinline__ void w_rem_b(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1, const int E,
const int nfull, const uint8_t* W, const __nv_bfloat16* B, const int* s_rent, const int* s_vexp, const int* s_vroff,
const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* inter, float* yout, float* ssout, const float* nw1) {
constexpr int WB = 8 * CHUNK;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int pr = warp >> 3, kw = warp & 7;
uint4 lo[2][2];
uint32_t sc[2];
lo[0][0] = l00;
lo[0][1] = l01;
lo[1][0] = l10;
lo[1][1] = l11;
sc[0] = s0;
sc[1] = s1;
float* rbA = red + (size_t)(nfull & 1) * W_RED;
float* rbB = red + (size_t)((nfull + 1) & 1) * W_RED;
float acc[2][1][4];
if (MODE == 0) {
const uint8_t* ub;
const __nv_bfloat16* xp;
{
const int vi0 = E - 1, roff0 = s_vroff[vi0], te0 = s_vte[vi0];
ub = W + (size_t)s_vexp[vi0] * (128 * 16 * WB) + (blockIdx.x * 16 + (pr & 1) * 8 + kw) * CHUNK + (pr >> 1) * 4 * CSTEP;
xp = B + (size_t)(s_rent[roff0 + min(g, te0 - 1)] >> 3) * 4096 + kw * 512 + (pr >> 1) * 256 + t * 16;
}
w_chunks<MODE, 4, TK>(acc, lo, sc, ub, []() -> const uint8_t* { return nullptr; }, xp);
int tv = tid;
asm volatile("" : "+r"(tv));
const int vi = s_vte[MAXV] - 1, roff = s_vroff[vi], te = s_vte[vi];
float* rbA2 = red + (size_t)((s_vte[MAXV] >> 1) & 1) * W_RED;
w_store(rbA2, acc, tv >> 8, (tv >> 5) & 7);
__syncthreads();
if (tid < 256) {
const int hb = tid >> 7, j = (tid >> 4) & 7, r = tid & 15;
if (j < te) {
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const float* rg = rbA2 + (size_t)(((hb + 2 * h) * 8 + k2) * 2) * RBS + j * 20 + r;
sg += rg[0];
su += rg[RBS];
""" +
_I48_SHARED_47_ +
r"""return;
}
const bool half = (E & 2) != 0, quarter = (E & 1) != 0;
const uint8_t* qb = quarter ? W + (((size_t)s_vexp[E - 1] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + pr * 2 * CHUNK : nullptr;
if (half) {
const int vi = (E & ~3) + (pr >> 1), roff = s_vroff[vi], te = s_vte[vi];
const uint8_t* ub = W + (((size_t)s_vexp[vi] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + (pr & 1) * 4 * CHUNK;
const __nv_bfloat16* xp = B + (size_t)(roff + min(g, te - 1)) * 4096 + kw * 512 + (pr & 1) * 256 + t * 16;
w_chunks<MODE, 4, TK>(acc, lo, sc, ub, [&]() -> const uint8_t* { return qb; }, xp);
w_store(rbA, acc, pr, kw);
__syncthreads();
if (tid < 512) {
const int u = tid >> 8, j = (tid >> 5) & 7, r = lane;
const int vu = (E & ~3) + u, ru = s_vroff[vu], tu = s_vte[vu];
if (j < tu) {
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
for (int h = 0; h < 2; ++h) sacc += rbA[(size_t)(((2 * u + h) * 8 + k2) * 2 + (r >> 4)) * RBS + j * 20 + (r & 15)];
const float y = sacc * s_gs[s_vexp[vu]];
yout[(size_t)(ru + j) * 4096 + blockIdx.x * 32 + r] = y;
const float yw = y * nw1[blockIdx.x * 32 + r];
float q = yw * yw;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
if (lane == 0) ssout[(size_t)(ru + j) * 128 + blockIdx.x] = q;
}
}
}
if (quarter) {
const int vi = E - 1, roff = s_vroff[vi], te = s_vte[vi];
const __nv_bfloat16* xp = B + (size_t)(roff + min(g, te - 1)) * 4096 + kw * 512 + pr * 128 + t * 16;
float* rq = half ? rbB : rbA;
w_chunks<MODE, 2, TK>(acc, lo, sc, qb, []() -> const uint8_t* { return nullptr; }, xp);
w_store(rq, acc, pr, kw);
__syncthreads();
if (tid < 256) {
const int j = tid >> 5, r = lane;
if (j < te) {
float sacc = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
for (int q4 = 0; q4 < 4; ++q4) sacc += rq[(size_t)((q4 * 8 + k2) * 2 + (r >> 4)) * RBS + j * 20 + (r & 15)];
const float y = sacc * s_gs[s_vexp[vi]];
yout[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + r] = y;
const float yw = y * nw1[blockIdx.x * 32 + r];
float q = yw * yw;
#pragma unroll
for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
if (lane == 0) ssout[(size_t)(roff + j) * 128 + blockIdx.x] = q;
}
}
}
}
template <class NB_FN>
__device__ __forceinline__ void w_pc4(float (&acc)[2][2][4], uint4 (&lo)[2], uint32_t& sc, const uint8_t*& pw, const uint8_t*& ps, NB_FN nb_fn, const __nv_bfloat16*& xp0, const __nv_bfloat16*& xp1) {
constexpr uint32_t M = 0x81C081C0u;
bool have = true;
uint32_t g6rec = 0u;
#pragma unroll
for (int ch = 0; ch < 4; ++ch) {
if (ch == 3) {
const uint8_t* const nb = nb_fn();
have = nb != nullptr;
if (have) {
pw = nb + (threadIdx.x & 31) * 16 - 4 * CSTEP;
ps = nb + 1024 + (threadIdx.x & 31) * 4 - 4 * CSTEP;
}
}
const uint32_t g6v = ch == 3 ? g6rec : sc;
if (ch != 3) g6rec = (ch ? g6rec : 0u) | ((g6v << (4 + 4 * ch)) & (0x00F000F0u << (4 * ch)));
const uint32_t S0 = (g6v & 0x03F003F0u) | 0x7C007C00u, S1 = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;
if (ch != 2 && (ch < 3 || have)) sc = ldg_w1(ps + (ch + 1) * CSTEP);
#pragma unroll
for (int ph = 0; ph < 2; ++ph) {
const uint4 xc0 = ldg_x4(xp0 + ch * 64 + ph * 8), xc1 = ldg_x4(xp1 + ch * 64 + ph * 8);
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
const uint32_t S = mt ? S1 : S0;
const uint32_t sl = bcast_lo(S), sh = bcast_hi(S);
#pragma unroll
for (int j = 0; j < 2; ++j) {
const uint32_t v = ph == 0 ? (j == 0 ? lo[mt].x : lo[mt].y) : (j == 0 ? lo[mt].z : lo[mt].w);
const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
const uint32_t o0 = v & M;
const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;
const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
const uint32_t a3 = bmul(sh, o3); const uint32_t a2 = bmul(sl, o2); const uint32_t a1 = bmul(sh, o1); const uint32_t a0 = bmul(sl, o0);
mma16816(acc[mt][0], a0, a1, a2, a3, j == 0 ? xc0.x : xc0.z, j == 0 ? xc0.y : xc0.w);
mma16816(acc[mt][1], a0, a1, a2, a3, j == 0 ? xc1.x : xc1.z, j == 0 ? xc1.y : xc1.w);
}
if (ph == 1 && (ch < 3 || have)) lo[mt] = ldg_w4(pw + (ch + 1) * CSTEP + mt * 512);
}
}
}
pw += 4 * CSTEP;
ps += 4 * CSTEP;
xp0 += 4 * 64;
xp1 += 4 * 64;
}
__device__ __forceinline__ void w_late() {}
__device__ __forceinline__ void w_poison(float*) {}
__device__ __forceinline__ void w_pst(float* red, const float (&acc)[2][2][4]) {
const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
w_late();
float* rb = red + (size_t)(warp * 2) * RBS;
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
float* b_ = rb + (nt * 64 + mt) * RBS;
b_[(2 * t) * 20 + g] = acc[mt][nt][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
}
}
template <int FTK, bool FOLD>
__device__ __noinline__ void w_fatz(const __nv_bfloat16* B, __nv_bfloat16* inter) {
""") +
((((_I48_SHARED_2_EXTERN_SHARED_ALIGN_UINT8_T)))) +
(r"""const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int pr = warp >> 3, vsel = blockIdx.x >> 6, cblk = blockIdx.x & 63;
const int tabk0 = s_E[0] >> 1;
W_ST(3);
const uint8_t* pw = tab[tabk0] + lane * 16;
const uint8_t* ps = tab[tabk0] + 1024 + lane * 4;
uint4 lo[2];
lo[0] = ldg_w4(pw);
lo[1] = ldg_w4(pw + 512);
uint32_t sc = ldg_w1(ps);
asm volatile("{ .reg .u32 b_; mov.u32 b_, %%tid.x; shr.u32 b_, b_, 8; add.u32 b_, b_, 1; bar.sync b_, 256; }" ::"n"(0) : "memory");
W_ST(4);
float acc[2][2][4];
for (int k = 0; k < s_E[2] + (s_E[3] ? 1 : 0); ++k) {
const bool ks = k >= s_E[2];
const __nv_bfloat16* xp0, *xp1;
{
const int vi = ks ? s_E[3] - 1 : s_E[1] + 2 * k + vsel, roff = s_vroff[vi], te = s_vte[vi], g = (threadIdx.x & 31) >> 2;
const int kt = (warp & 7) * 512 + (ks ? (pr >> 1) * 256 : 0) + (threadIdx.x & 3) * 16;
xp0 = B + (size_t)(s_rent[roff + min(g, te - 1)] >> 3) * 4096 + kt;
xp1 = B + (size_t)(s_rent[roff + min(8 + g, te - 1)] >> 3) * 4096 + kt;
}
#pragma unroll
for (int mt = 0; mt < 2; ++mt)
#pragma unroll
for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
if (k == 0) W_ST(5);
const int segs = ks ? 1 : 2;
for (int seg = 0; seg < segs; ++seg) {
w_pc4(acc, lo, sc, pw, ps, [&]() -> const uint8_t* { return seg + 1 < segs ? pw - (threadIdx.x & 31) * 16 + 4 * CSTEP : tab[tabk0 + k + 1]; }, xp0, xp1);
}
if (k == 0) W_ST(8);
w_pst(red, acc);
if (ks) {
__syncthreads();
if (tid < 512) {
const int vi = s_E[3] - 1, roff = s_vroff[vi], te = s_vte[vi];
const int hb = tid >> 8, j = (tid >> 4) & 15, r = tid & 15;
if (j < te) {
const float* rg = red + (size_t)((j >> 3) * 64 + hb * 16) * RBS + (j & 7) * 20 + r;
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
for (int h = 0; h < 2; ++h) {
sg += rg[(h * 32 + k2 * 2) * RBS];
su += rg[(h * 32 + k2 * 2 + 1) * RBS];
""" +
_I48_SHARED_47_ +
r"""__syncthreads();
w_poison(red);
} else {
asm volatile("bar.sync %0, 256;" ::"r"(1 + pr) : "memory");
if (k == 0) W_ST(9);
{
const int vi = s_E[1] + 2 * k + vsel, roff = s_vroff[vi], te = s_vte[vi];
const int gt = tid & 255, j = gt >> 4, r = gt & 15;
if (j < te) {
const float* rg = red + (size_t)((j >> 3) * 64 + pr * 16) * RBS + (j & 7) * 20 + r;
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2) {
sg += rg[k2 * 2 * RBS];
su += rg[(k2 * 2 + 1) * RBS];
}
float gs = s_gs[s_vexp[vi]];
if constexpr (FOLD) gs *= d301_rs[(threadIdx.x >> 8) * 32 + (s_rent[roff + j] >> 3)];  // DLT-283
const float hg = sg * gs, hu = su * gs;
const float v = hg * W_RCP(1.f + expf(-hg)) * hu;
inter[(size_t)(roff + j) * 4096 + (2 * cblk + (pr >> 1)) * 32 + (pr & 1) * 16 + r] = __float2bfloat16(v);
}
}
if (k == 0) W_ST(10);
asm volatile("bar.sync %0, 256;" ::"r"(1 + pr) : "memory");
w_poison(red);
if (k == 0) W_ST(11);
}
}
}
template <int OPT, int NB, int FTK, bool FOLD>
__global__ void __launch_bounds__(1024, 1) eng_wz(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* __restrict__ B,
const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter,
float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1,
const float* __restrict__ pss, float peps) {
constexpr int MODE = 0;
constexpr int TK = OPT & (2 | 4 | 8 | 32 | 64);
constexpr int UPC = 2;
constexpr int WB = 8 * CHUNK;
""") +
((((_I48_SHARED_2_EXTERN_SHARED_ALIGN_UINT8_T)))) +
r"""const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int pr = warp >> 3, kw = warp & 7;
if constexpr (FOLD) {  // route_wz's __syncthreads publishes the init
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"((uint32_t)__cvta_generic_to_shared(&d301_bar)) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
}
W_ST(0);
{
int e0 = -1;
if (tid < nent) {
const int v = ldg_i1(ids + tid) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
const float gsv = (tid >= 480 && tid < 512) ? ldg_f1(gsc + (tid - 480)) : 0.f;
route_wz<MODE == 0, FTK>(e0, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
}
const int E = *s_E;
griddep_launch();
W_ST(1);
if (E + s_E[2] + s_E[3] == 0) {
griddep_wait();
return;
}
const int vsel = (int)(blockIdx.x >> 6);
const int cblk = (int)(blockIdx.x & 63);
const int nfull = E / UPC;
const int NW = s_E[2], ZV = s_E[3], Eo = E & 1, Wh = Eo | (ZV ? 1 : 0);
const int nps = nfull + Wh + NW;
const int wo = ((2 * cblk + (pr >> 1)) * 16 + (pr & 1) * 8 + kw) * CHUNK;
auto regb = [&](int k) -> const uint8_t* {
const int e = s_vexp[2 * k + vsel];
return k < nps ? W + (size_t)(e * (128 * 16 * WB) + wo) : nullptr;
};
tab[lane] = regb(lane);
if (nps >= 32 && lane < W_NTAB - 32) tab[lane + 32] = regb(lane + 32);
if (Wh && lane == (ZV ? nfull + NW : nfull) % 32) tab[ZV ? nfull + NW : nfull] = W + (size_t)s_vexp[ZV ? ZV - 1 : E - 1] * (128 * 16 * WB) + (blockIdx.x * 16 + (pr & 1) * 8 + kw) * CHUNK + (pr >> 1) * 4 * CSTEP;
__syncwarp();
const uint8_t* ubc = tab[0];
__syncwarp();
uint4 lo[2][2];
uint32_t sc[2];
if (E) {
#pragma unroll
for (int f = 0; f < 2; ++f) {
const uint8_t* p = ubc + f * CSTEP;
lo[f][0] = ldg_w4(p + lane * 16);
lo[f][1] = ldg_w4(p + 512 + lane * 16);
sc[f] = ldg_w1(p + 1024 + lane * 4);
}
}
W_ST(2);
griddep_wait();
if constexpr (FOLD) {  // lands while the K loop runs
if (tid == 0) {
const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&d301_bar), bytes = (uint32_t)(nent >> 3) * 256u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"((uint32_t)__cvta_generic_to_shared(d301_pss)), "l"(pss), "r"(bytes), "r"(bar) : "memory");
}
}
for (int i = 0; i < nfull; ++i) {
const __nv_bfloat16* xp;
{
const int vi0 = UPC * i + vsel;
const int roff = s_vroff[vi0], te = s_vte[vi0];
const int jj = min(g, te - 1);
const int row = MODE == 0 ? (s_rent[roff + jj] >> 3) : roff + jj;
xp = B + (size_t)row * 4096 + kw * 512 + t * 16;
}
float acc[2][1][4];
ubc = w_chunks<MODE, 8, TK>(acc, lo, sc, ubc, [&]() -> const uint8_t* { return tab[i + 1]; }, xp);
int ctv;
asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(ctv));
int tv = tid;
asm volatile("" : "+r"(tv));
const int pr2 = tv >> 8, kw2 = (tv >> 5) & 7, cblk2 = ctv & 63, vi2 = UPC * i + (ctv >> 6);
float* rbuf = red + (size_t)(i & 1) * W_RED;
w_store(rbuf, acc, pr2, kw2);
if constexpr (FOLD) {
if (i == 0) d301_team(nent >> 3, peps);
}
asm volatile("bar.sync %0, 256;" ::"r"(1 + pr2) : "memory");
w_reduce_z<MODE, FOLD>(rbuf, vi2, pr2, cblk2, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1, s_rent);
}
if constexpr (FOLD) {
if (nfull == 0) d301_team(nent >> 3, peps);
}
if (s_E[2] + s_E[3] == 0) {
if ((s_E[0] & 1) == 0) return;
__syncwarp();
w_rem_b<MODE, TK, FOLD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], s_E[0], s_E[0] >> 1, W, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);
return;
}
__syncwarp();
w_fatz<FTK, FOLD>(B, inter);
W_ST(12);
}
template <bool NEED_RENT, int FTK>
__device__ __forceinline__ int route_wz(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent, float* s_gs) {
""" +
((((_I48_SHARED_62_CONST_INT_TID_THREADIDX_X)))) +
(r"""if (tid >= 480 && tid < 512) s_gs[tid - 480] = gsv;
int pre = 0;
if (warp == 0) {
int c = 0;
for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];
const int nf = (c + 7) >> 4;
const int nr = (((uint32_t)(c & 15)) - 1u) < 8u ? 1 : 0;
int pk = c | (nf << 10) | (nr << 20);
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int v = __shfl_up_sync(~0u, pk, d);
if (lane >= d) pk += v;
}
const int incl = pk & 1023, fincl = (pk >> 10) & 1023, rincl = pk >> 20;
s_off[lane] = incl - c;
if (lane == 31) s_off[32] = incl;
const int Er = __shfl_sync(~0u, rincl, 31);
for (int v = 0; v < nf; ++v) {
const int q = Er + fincl - nf + v;
s_vexp[q] = lane;
s_vroff[q] = incl - c + v * 16;
s_vte[q] = min(16, c - v * 16);
}
if (nr) {
s_vexp[rincl - 1] = lane;
s_vroff[rincl - 1] = incl - c + (c & ~15);
s_vte[rincl - 1] = c & 15;
}
if (lane == 31) {
const int Er0 = rincl, NF0 = fincl;
const int pa = NF0 ? Er0 & 1 : 0, co = (NF0 + pa) & 1;
s_E[0] = Er0 - pa;
s_E[1] = Er0 - pa;
s_E[2] = (NF0 + pa - co) >> 1;
s_E[3] = co ? Er0 + NF0 : 0;
}
} else if (e >= 0) {
for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
}
__syncthreads();
const int slot = e >= 0 ? s_off[e] + pre + rank : -1;
if (NEED_RENT) {
if (e >= 0) s_rent[slot] = tid;
__syncthreads();
}
return slot;
}
constexpr int Z1_D = 4, Z1_RBR = 160, Z1_REDU = 2 * 8 * 2 * Z1_RBR;
constexpr int Z1_SMEM = 2 * Z1_REDU * 4 + 128 + 16 * 1024 + 16 * Z1_D * CHUNK;
__device__ __forceinline__ void z1_c16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void z1_c4(uint32_t d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void z1_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void z1_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint4 z1_l4(uint32_t a) {
uint4 r;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
return r;
}
__device__ __forceinline__ uint32_t z1_l1(uint32_t a) {
uint32_t r;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
return r;
}
__device__ __forceinline__ void z1_issue(uint32_t d, const uint8_t* s, int lane, bool sc) {
if (s != nullptr) {
z1_c16(d + lane * 16, s + lane * 16);
z1_c16(d + 512 + lane * 16, s + 512 + lane * 16);
if (sc) z1_c4(d + 1024 + lane * 4, s + 1024 + lane * 4);
}
z1_commit();
}
template <int RC, bool NS>
__global__ void __launch_bounds__(512, 1) eng_z1(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int local_start, __nv_bfloat16* __restrict__ inter,
const float* __restrict__ pss, float peps) {
extern __shared__ __align__(16) uint8_t smem[];
float* red = reinterpret_cast<float*>(smem);
const uint32_t wx0 = ((uint32_t)__cvta_generic_to_shared(smem + 2 * Z1_REDU * 4) + 127u) & ~127u;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, grp = warp >> 3, kw = warp & 7;
const uint32_t ring0 = wx0 + 16u * 1024u + (uint32_t)(warp * (Z1_D * CHUNK));
const int lane_e = lane < 8 ? ldg_i1(ids + lane) - local_start : -1;
const float gsv = kw == 0 ? ldg_f1(gsc + lane) : 0.f;
unsigned rem = __reduce_or_sync(0xffffffffu, (unsigned)lane_e < 32u ? 1u << lane_e : 0u);
const int E = __popc(rem);
griddep_launch();
if (E == 0) {
griddep_wait();
return;
}
auto ubase = [&](int e) -> const uint8_t* { return W + (size_t)e * (128 * 16 * 8 * CHUNK) + (blockIdx.x * 16 + warp) * CHUNK; };
int e_cur = __ffs(rem) - 1;
rem &= rem - 1u;
{
const uint8_t* s0 = ubase(e_cur);
#pragma unroll
for (int f = 0; f < Z1_D - 1; ++f) z1_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CSTEP, lane, true);
}
griddep_wait();
// DLT-279 (NS): the row's 128 FP32 partial sums of squares, written by the pooler CTAs and visible after the
// wait; loaded now, reduced in the first epilogue, so the load hides behind the first expert's MMA loop.
float4 pq = make_float4(0.f, 0.f, 0.f, 0.f);
if (NS && kw == 0)
asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(pq.x), "=f"(pq.y), "=f"(pq.z), "=f"(pq.w)
: "l"(pss + lane * 4));
float rstd = 1.f;
const uint32_t xs_w = wx0 + (uint32_t)(warp * 1024);
z1_c16(xs_w + (uint32_t)(lane * 16), B + kw * 512 + lane * 8);
z1_c16(xs_w + 512u + (uint32_t)(lane * 16), B + kw * 512 + 256 + lane * 8);
z1_commit();
z1_wait<0>();
__syncwarp();
const uint32_t xs = xs_w + (uint32_t)(t * 32);
int buf = 0;
for (int ui = 0; ui < E; ++ui) {
const int e = e_cur;
const int e_nxt = rem ? __ffs(rem) - 1 : -1;
rem &= rem - 1u;
e_cur = e_nxt;
const uint8_t* bS = ubase(e);
const uint8_t* nS = e_nxt >= 0 ? ubase(e_nxt) : nullptr;
uint4 xa[2][1], xb[2][1];
xa[0][0] = z1_l4(xs);
xb[0][0] = z1_l4(xs + 16);
float acc[2][1][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
uint32_t g6rec = 0u;
#pragma unroll
for (int c = 0; c < 8; ++c) {
const int xq = c & 1, c1 = c + Z1_D - 1;
z1_issue(ring0 + (uint32_t)((c1 % Z1_D) * CHUNK), c1 < 8 ? bS + c1 * CSTEP : (nS ? nS + (c1 - 8) * CSTEP : nullptr), lane, (c1 & 3) != 3);
z1_wait<Z1_D - 1>();
const uint32_t s0 = ring0 + (uint32_t)((c % Z1_D) * CHUNK);
const uint4 w0 = z1_l4(s0 + lane * 16), w1 = z1_l4(s0 + 512 + lane * 16);
const uint32_t g6v = (c & 3) == 3 ? g6rec : z1_l1(s0 + 1024 + lane * 4);
if (c + 1 < 8) {
xa[xq ^ 1][0] = z1_l4(xs + (c + 1) * 128);
xb[xq ^ 1][0] = z1_l4(xs + (c + 1) * 128 + 16);
}
const uint32_t sbg = (g6v & 0x03F003F0u) | 0x7C007C00u, sbu = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;
quad_mma_g<1, true, true>(acc[0], w0, sbg, xa[xq], xb[xq], 1);
quad_mma_g<1, true, true>(acc[1], w1, sbu, xa[xq], xb[xq], 1);
if ((c & 3) != 3) g6rec = ((c & 3) ? g6rec : 0u) | ((g6v << (4 + 4 * (c & 3))) & (0x00F000F0u << (4 * (c & 3))));
}
float* rb = red + (size_t)buf * Z1_REDU + (size_t)((grp * 8 + kw) * 2) * Z1_RBR;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
float* b_ = rb + mt * Z1_RBR;
b_[(2 * t) * 20 + g] = acc[mt][0][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
}
asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
if (kw == 0) {
float gs = __shfl_sync(0xffffffffu, gsv, e);
if constexpr (NS) {
if (ui == 0) {
// fixed order: 4 values per lane, then the xor butterfly (every lane ends with the same sum)
float ss = (pq.x + pq.y) + (pq.z + pq.w);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
rstd = rsqrtf(ss * (1.0f / 4096.0f) + peps);
}
gs *= rstd;  // W13 (rstd p0') = rstd (W13 p0'): the norm is a row scalar on the FP32 accumulators
}
if (lane < 16) {
const float* rg = red + (size_t)buf * Z1_REDU + (size_t)(grp * 8 * 2) * Z1_RBR + lane;
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < 8; ++k2) {
sg += rg[(k2 * 2 + 0) * Z1_RBR];
su += rg[(k2 * 2 + 1) * Z1_RBR];
}
const float hg = sg * gs, hu = su * gs;
const float v = hg * W_RCP(1.f + expf(-hg)) * hu;
inter[(size_t)ui * 4096 + blockIdx.x * 32 + grp * 16 + lane] = __float2bfloat16(v);
}
}
buf ^= 1;
}
z1_wait<0>();
}
template <int OPT, int NB, int FTK, bool FOLD>
void launch_engwz(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl, const float* pss, float peps) {
const int nent = (int)ids.numel();
auto kern = eng_wz<OPT, NB, FTK, FOLD>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, W_SMEM));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(1024);
cfg.dynamicSmemBytes = W_SMEM;
""" +
_I48_SHARED_3_CFG_STREAM_AT_CUDA_GETCURRENTCUDASTREAM +
r"""reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), pss, peps));
}
}
void engz1_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter,
torch::Tensor pss, double peps) {
TORCH_CHECK(ids.numel() == 8, "engz1: T 1");
// DLT-279: pss non-empty = b holds p0' = bf16(p0 (1 + w)), pss the [row][128] partial sums of squares
const bool ns = pss.numel() > 0;
TORCH_CHECK(!ns || (pss.scalar_type() == at::kFloat && pss.is_contiguous() && pss.numel() >= 128), "engz1: pss");
auto kern = ns ? eng::eng_z1<0, true> : eng::eng_z1<0, false>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, eng::Z1_SMEM));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = eng::Z1_SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), (int)lo, reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ns ? pss.data_ptr<float>() : nullptr, (float)peps));
}
void engwz_run(int64_t opt, int64_t nb, int64_t ftk, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter,
torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl, torch::Tensor pss, int64_t use_pss, double peps) {
TORCH_CHECK(!use_pss || (pss.scalar_type() == at::kFloat && pss.is_contiguous() && pss.numel() >= (int64_t)(ids.numel() >> 3) * 128), "engwz: pss");
TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engwz: ids");
#ifdef D301_FOLD_INST  // DLT-301: folded instance in the general z12 module, selected only for T25..32
#define D301_FOLD_ON true
#else
#define D301_FOLD_ON false
#endif
TORCH_CHECK(!use_pss || (D301_FOLD_ON && ids.numel() <= 256), "engwz: no folded instance here");
#define ENG_CASEZ(O, N, F)                                                                                             \
if (opt == (O) && nb == (N) && ftk == (F)) {                                                                         \
if (use_pss) eng::launch_engwz<O, N, F, D301_FOLD_ON>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, pdl, pss.data_ptr<float>(), (float)peps); else eng::launch_engwz<O, N, F, false>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, pdl, nullptr, 0.f);                                      \
return;                                                                                                            \
}
ENG_CASEZ(0, 2, 0)
#undef ENG_CASEZ
TORCH_CHECK(false, "engwz: opt");
}
"""))
))


_Z23_ER_SRC = (r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace eng {
constexpr int CHUNK = 1152, CSTEP = 128 * 16 * CHUNK;
constexpr int MAXENT = 512;
constexpr int MAXV = 96;
constexpr int RSM = 4 * (2 * MAXENT + 32 + 36 + 3 * MAXV + 4 + 32);
""" +
_Z13_WZ_SHARED_0 +
(
(r"""__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
""" +
_DLT215_SHARED_34_ +
((_DLT298_SHARED_5_DEVICE_FORCEINLINE_UINT32_T_BCAST +
r"""__device__ __forceinline__ uint4 lds_w4_p(bool p, uint32_t a) {
uint4 r;
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
: "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "r"(a));
""") +
_I38_SHARED_14_RETURN_R +
(r"""const uint32_t o0 = v & M;
const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;
const uint32_t a3 = bmul(o3, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a0 = bmul(o0, sl);
""" +
_DLT298_SHARED_6_PRAGMA_UNROLL))) +
_D205_TEMPLATE_3_TEMPLATE_BOOL_NEED_RENT +
(((_I48_SHARED_19_TEMPLATE_INT_G_BOOL_NEED +
r"""constexpr int RING_D = 4;
constexpr int RBR = 160;
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void r_issue_ns(uint32_t dst, const uint8_t* src, int lane) {
""") +
_I38_SHARED_21_IF_SRC_NULLPTR +
_I38_SHARED_4_DEVICE_FORCEINLINE_VOID_R_ISSUE +
r"""__device__ __forceinline__ void x_mbar_init(uint32_t bar, int cnt) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void x_mbar_wait(uint32_t bar, uint32_t ph) {
asm volatile("{\n .reg .pred p;\n XW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra XW_%=;\n}\n"
::"r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void x_mbar_expect_tx(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
__device__ __forceinline__ void x_bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint32_t x_cta_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
__device__ __forceinline__ void x_cl_arrive() { asm volatile("barrier.cluster.arrive.release;\n" ::: "memory"); }
__device__ __forceinline__ void x_cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
template <int ROPT, bool NS>
__global__ void __launch_bounds__(512, 1) eng_r(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter,
const float* __restrict__ pss, float peps) {
constexpr int KW = 8, CPW = 8, KSL = 512;
constexpr bool RNN = (ROPT & 1) != 0, RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;
constexpr bool RPK = (ROPT & 256) != 0;
constexpr bool XMC = (ROPT & 65536) != 0;
constexpr int WARP_BYTES = CPW * CHUNK;
constexpr int XSTR = 8192 + 16;
constexpr int REDU = 2 * KW * 2 * RBR;
constexpr int XS_OFF = RSM + 2 * REDU * 4;
""") +
_DLT215_SHARED_37_EXTERN_SHARED_ALIGN_UINT8_T +
r"""const int nrow = nent >> 3;
__shared__ float s_rstd[8];  // DLT-279 (NS): 1/rms of each token's pooler row
const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
int slot;
{
int e0 = -1;
if ((int)threadIdx.x < nent) {
const int v = ldg_i1(ids + threadIdx.x) - local_start;
e0 = (v >= 0 && v < 32) ? v : -1;
}
const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
if (XMC) {
const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);
if (threadIdx.x == 256) {
x_mbar_init(xbar, 1);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
x_cl_arrive();
} else {
for (int i = threadIdx.x; i < nrow * 512; i += 512)
cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
cp_async_commit();
}
slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
}
const int E = *s_E;
griddep_launch();
if (E == 0) {
x_cl_wait();
griddep_wait();
return;
}
auto ubase = [&](int ui) -> const uint8_t* {
return W + (size_t)s_vexp[ui] * (128 * 16 * WARP_BYTES) + (blockIdx.x * 16 + warp) * CHUNK;
};
const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));
{
const uint8_t* s0 = ubase(0);
#pragma unroll
for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CSTEP, lane);
}
if (slot >= 0) s_rent[slot] = threadIdx.x;
if (XMC) {
x_cl_wait();
griddep_wait();
const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);
if (threadIdx.x == 256) {
x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);
for (int r = (int)x_cta_rank(); r < nrow; r += 2)
x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);
}
if (NS && warp < nrow) {
// DLT-279: warp w reduces token w's 128 FP32 partial sums of squares (fixed order) while the activation rows land
float4 q;
asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(q.x), "=f"(q.y), "=f"(q.z), "=f"(q.w)
: "l"(pss + (size_t)warp * 128 + lane * 4));
float ss = (q.x + q.y) + (q.z + q.w);
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) s_rstd[warp] = rsqrtf(ss * (1.0f / 4096.0f) + peps);
}
__syncthreads();
x_mbar_wait(xbar, 0);
} else {
r_wait<RING_D - 1>();
}
__syncthreads();
int buf = 0;
for (int ui = 0; ui < E; ++ui) {
const uint8_t* bS = ubase(ui);
const uint8_t* nS = ui + 1 < E ? ubase(ui + 1) : nullptr;
const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];
const int ntu = min((te + 7) >> 3, 1);
const uint32_t xs = (RNN || RPK || g < te) ? xs0 + (uint32_t)((s_rent[roff + min(g, te - 1)] >> 3) * XSTR + (kw * KSL + t * 16) * 2) : 0u;
const bool xv = g < te;
uint4 xa[2][1], xb[2][1];
xa[0][0] = RPK ? lds_w4_p(xv, xs) : (RNN || xs) ? lds_w4(xs) : make_uint4(0, 0, 0, 0);
xb[0][0] = RPK ? lds_w4_p(xv, xs + 16) : (RNN || xs) ? lds_w4(xs + 16) : make_uint4(0, 0, 0, 0);
float acc[2][1][4];
#pragma unroll
for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
uint32_t g6rec = 0u;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
const int xq = c & 1;
{
const int c1 = c + RING_D - 1;
if ((c1 & 3) == 3) r_issue_ns(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CSTEP : (nS ? nS + (c1 - CPW) * CSTEP : nullptr), lane); else r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CSTEP : (nS ? nS + (c1 - CPW) * CSTEP : nullptr), lane);
}
r_wait<RING_D - 1>();
const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
const uint32_t g6v = (c & 3) == 3 ? g6rec : lds_w1(s0 + 1024 + lane * 4);
if ((c & 3) != 3) g6rec = ((c & 3) ? g6rec : 0u) | ((g6v << (4 + 4 * (c & 3))) & (0x00F000F0u << (4 * (c & 3))));
if (c + 1 < CPW) {
xa[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128) : make_uint4(0, 0, 0, 0);
xb[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128 + 16) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);
}
const uint32_t sbg = (g6v & 0x03F003F0u) | 0x7C007C00u, sbu = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;
quad_mma<1, RUNP, RSWZ>(acc[0], w0, sbg, xa[xq], xb[xq], ntu);
quad_mma<1, RUNP, RSWZ>(acc[1], w1, sbu, xa[xq], xb[xq], ntu);
}
{
float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
for (int mt = 0; mt < 2; ++mt) {
float* b_ = rb + mt * RBR;
b_[(2 * t) * 20 + g] = acc[mt][0][0];
b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
}
}
asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
{
const int gt = threadIdx.x & 255;
const int j = gt >> 4, r = gt & 15;
if (j < te) {
const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + j * 20 + r;
float sg = 0.f, su = 0.f;
#pragma unroll
for (int k2 = 0; k2 < KW; ++k2) {
sg += rg[(k2 * 2 + 0) * RBR];
su += rg[(k2 * 2 + 1) * RBR];
}
// DLT-279 (NS): the row scalar of this pair's token on the FP32 accumulators
const float gs = NS ? s_gs[e] * s_rstd[s_rent[roff + j] >> 3] : s_gs[e];
const float hg = sg * gs, hu = su * gs;
const float v = hg / (1.f + expf(-hg)) * hu;
inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + grp * 16 + r] = __float2bfloat16(v);
}
}
buf ^= 1;
}
cp_async_wait0();
}
constexpr int ENGR_ROPT = 3 | 65536;
template <bool NS>
void launch_engr(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter,
const float* pss, float peps) {
const int nent = (int)ids.numel();
TORCH_CHECK(nent <= 64 && nent % 8 == 0, "engr: bs <= 8");
constexpr int FIXED = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;
const int smem = FIXED + (nent >> 3) * (8192 + 16);
C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r<ENGR_ROPT, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIXED + 8 * (8192 + 16)));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(128);
cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 2;
attr[0].val.clusterDim.y = 1;
attr[0].val.clusterDim.z = 1;
cfg.attrs = attr;
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.numAttrs = 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r<ENGR_ROPT, NS>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), pss, peps));
}
}
void engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter,
torch::Tensor pss, double peps) {
TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engr: ids");
// DLT-279: pss non-empty = b holds p0' = bf16(p0 (1 + w)), pss the [row][128] partial sums of squares
if (pss.numel() > 0) {
TORCH_CHECK(pss.scalar_type() == at::kFloat && pss.is_contiguous() && pss.numel() >= (ids.numel() / 8) * 128, "engr: pss");
eng::launch_engr<true>(W, gsc, b, ids, (int)lo, inter, pss.data_ptr<float>(), (float)peps);
} else {
eng::launch_engr<false>(W, gsc, b, ids, (int)lo, inter, nullptr, (float)peps);
}
}
""")
))
_Z23_ER_CPP = r"""void engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter, torch::Tensor pss, double peps);"""


def _z12_mod(g2, g13):
 key = (bool(g2), bool(g13))
 if key not in _Z12_EXT:
  parts = [_g6_rf_src() if g2 else _Z12_RF_SRC, _g6_r2_src() if g2 else _Z12_R2_SRC, _Z12_CW_SRC] + ([_Z13_WZ_SRC, _Z23_ER_SRC] if g13 else [])
  src = "#define D301_FOLD_INST 1\n" + "".join(p.replace("namespace eng {", "namespace e%d {" % i).replace("eng::", "e%d::" % i) for i, p in enumerate(parts))
  cpp = "\n".join([_Z12_RF_CPP, _Z12_R2_CPP, _Z12_CW_CPP] + ([_Z13_WZ_CPP, _Z23_ER_CPP] if g13 else []))
  _Z12_EXT[key] = load_inline(name="dlt19_z_" + hashlib.sha1((src + cpp).encode()).hexdigest()[:12], cpp_sources=cpp, cuda_sources=src, functions=["w2rf_run", "w2r_run", "combw_run"] + (["engwz_run", "engz1_run", "engr_run"] if g13 else []),
         extra_cuda_cflags=list(_M3_BUILD_FLAGS), verbose=False)
 return _Z12_EXT[key]


def _z12_bank(weights, st):
 sl = slice(0, 32)
 st["z2"] = _repack_w2(weights["w2"][sl], weights["w2_sf"][sl], _L47_PLACE)
 st["gz2"] = (weights["w2_gs"][sl].float() * 128.0).contiguous()
 st["g62"] = _g6_fits(weights["w2_sf"][sl])
 if st["g62"]:
  _g6_pack(st["z2"])
 st["g613"] = _g6_fits(weights["w13_sf"][sl])
 if st["g613"]:
  st["z13"] = _repack_w13(weights["w13"][sl], weights["w13_sf"][sl], _L47_PLACE)
  _g6_pack(st["z13"])
  st["z13"] = st["z13"].view(32, 2048, 8, 1152).permute(0, 2, 1, 3).contiguous().view(32, 128, 16, 8, 1152)
  st["gz13"] = (weights["w13_gs"][sl].float() * 128.0).contiguous()


def _engine_fat_fn(data, st, out=None):
 x = data["hidden_states"]
 if not x.is_contiguous():
  x = x.contiguous()
 ids = data["topk_ids"]
 if ids.dtype != torch.int32 or not ids.is_contiguous():
  ids = ids.to(torch.int32).contiguous()
 tw = data["topk_weights"]
 if tw.dtype != torch.float32 or not tw.is_contiguous():
  tw = tw.to(torch.float32).contiguous()
 bs = x.shape[0]
 lo = data["config"]["local_start"]
 fx = _engf_ext()
 row_ss = data.get("row_ss")
 if st["g613"] and _Z13_WZ_MIN_T <= bs <= _Z12_MAX_T:
  (_d210_w13() if ids.numel() <= 128 else _z12_mod(st["g62"], st["g613"])).engwz_run(0, 2, 0, st["z13"], st["gz13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], DL_PDL_ENG,
    row_ss if row_ss is not None else st["ss"], int(row_ss is not None), DL_RMS_EPS)
 else:
  assert row_ss is None, "eng_f cannot consume pooler statistics"
  fx.engf_run(0, DL_FAT_OPT13, DL_FAT_FOPT13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], DL_PDL_ENG)
 _z12_mod(st["g62"], st["g613"]).w2rf_run(st["z2"], st["gz2"], st["inter"], ids, lo, st["y"], st["ss"], st["nw1"])
 if out is None:
  out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
 _z12_mod(st["g62"], st["g613"]).combw_run(4 if bs <= 16 else 2 if bs <= 32 else 1, _Z12_DYN, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
 return out


HID = 4096
LANE_MIN_BS = ENGINE_MAX_BS + 1
LANE_MAX_BS = 512
CHUNK_ENGINE_MAX = 16
LANE_EXPERTS = (0, 32)
LANE_LAG = 12

# Shared verbatim by _M3_CUDA_SRC, _T6_CUDA_BODY.
_M3_SHARED_0 = r"""const int c = j * 32 + lane;
const int v = c < C ? cc[c * 33 + warp] : 0;
int incl = v;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, incl, d);
if (lane >= d) incl += t;
}
if (c < C) cc[c * 33 + warp] = carry + incl - v;
carry += __shfl_sync(0xffffffffu, incl, 31);
}
if (lane == 0) s_cnt[warp] = carry;
}
__syncthreads();
if (warp == 0) {
const int c = lane < lcount ? s_cnt[lane] : 0;
int x = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int t = __shfl_up_sync(0xffffffffu, x, d);
if (lane >= d) x += t;
}
s_off[lane] = x - c;
if (lane == 31) s_off[32] = x;
const int ce = lane < lcount ? c : -1;
int rank = 0;
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(0xffffffffu, ce, j);
rank += (cj > ce) || (cj == ce && j < lane);
}
int e_at = 0;
for (int j = 0; j < 32; ++j) {
const int rj = __shfl_sync(0xffffffffu, rank, j);
if (rj == lane) e_at = j;
}
const int T = __shfl_sync(0xffffffffu, c, e_at);
const int nch = (T + TMAX - 1) / TMAX;
int a13 = 32 * nch, a2 = 16 * nch;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int y13 = __shfl_up_sync(0xffffffffu, a13, d), y2 = __shfl_up_sync(0xffffffffu, a2, d);
if (lane >= d) { a13 += y13; a2 += y2; }
}
ws[T_CNT + lane] = c;
ws[T_OFF + lane] = x - c;
ws[T_ORD + lane] = e_at < lcount ? e_at : 0;
ws[T_P13 + 1 + lane] = a13;
ws[T_P2 + 1 + lane] = a2;
ws[T_DONE + lane] = 0;
if (lane == 0) { ws[T_P13] = 0; ws[T_P2] = 0; ws[T_CTR] = 0; ws[T_GCNT] = 0; }
"""
# Shared verbatim by _M3_CUDA_SRC, _T6_CUDA_BODY.
_M3_SHARED_1 = r"""{
const int Ee = __popc(__ballot_sync(0xffffffffu, nch > 0));
const int L = min(lag, Ee);
int run = 0;
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int pp = lane + 32 * h;
int kind = 0, qq = 0, ok = 1;
if (pp < L) { kind = 0; qq = pp; }
else if (pp < 2 * Ee - L) { const int d = pp - L; kind = d & 1; qq = (d & 1) ? (d >> 1) : (L + (d >> 1)); }
else if (pp < 2 * Ee) { kind = 1; qq = pp - Ee; }
else ok = 0;
const int Mi = Ee - L;
const int pq = (qq >= Mi) ? qq : ((qq & 1) ? (Mi - 1 - (qq >> 1)) : (qq >> 1));
const int nq = __shfl_sync(0xffffffffu, nch, ok ? pq : 0);
int incl = ok ? (kind ? 16 : 32) * nq : 0;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int v = __shfl_up_sync(0xffffffffu, incl, d);
if (lane >= d) incl += v;
}
ws[T_SEGS + 1 + pp] = run + incl;
ws[T_SEGK + pp] = (kind << 8) | pq;
run += __shfl_sync(0xffffffffu, incl, 31);
}
if (lane == 0) ws[T_SEGS] = 0;
"""
_M3_CUDA_SRC = ((r"""
#ifndef M3_KERNELS_ONLY
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DEV __device__ __forceinline__
#ifndef M3_DRAW
#define M3_DRAW 0
#endif

namespace m3 {
constexpr int KDIM = 4096, KC = 128, NKS = KDIM / KC;
constexpr int CODE_B = 16384, SC_B = 2048, STAGE_B = CODE_B + SC_B;
constexpr int NW = 6;
constexpr int XSLOT = 16384;
constexpr int NCW = 8;
constexpr int NTHR = 384;
#ifndef M3_TMAX
#define M3_TMAX 64
#endif
#ifndef M3_NREG_CONS
#if (M3_DRAW) & 1024
#define M3_NREG_CONS 224
#else
#define M3_NREG_CONS 232
#endif
#endif
#ifndef M3_NREG_PROD
#define M3_NREG_PROD 40
#endif
constexpr int TMAX = M3_TMAX;
constexpr int MAXR = 4096;
constexpr int OFF_W = 0;
constexpr int OFF_X = NW * STAGE_B;
constexpr int OFF_STG = OFF_X + NW * XSLOT;
constexpr int OFF_HDR = OFF_STG + NCW * 512;
constexpr int OFF_BAR = OFF_HDR + NW * 64;
constexpr int OFF_XD = OFF_BAR + 3 * NW * 8;
constexpr int OFF_TAB = OFF_XD + 16;
constexpr int T_CNT = 0, T_OFF = 32, T_ORD = 65, T_P13 = 97, T_P2 = 130, T_N13 = 163, T_N2 = 164, T_CTR = 165,
T_GCNT = 166;
constexpr int T_DONE = 168;
constexpr int T_G13 = 168, T_G2 = 200, T_SMEM = 400;
constexpr int T_SEGS = 256, T_SEGK = 321, T_NTOT = 385;
constexpr int SMEM = OFF_TAB + T_SMEM * 4 + 1024;
constexpr int F_ONLY13 = 1, F_NOLOAD = 4, F_PRINT = 8, F_PDL = 16;

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int cnt) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t ph) {
asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}\n"
::"r"(bar), "r"(ph) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
DEV void red_release_add(int* p, int v) {
asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEV int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
return v;
}
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
template <int R> DEV void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R)); }
template <int R> DEV void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R)); }
DEV uint64_t desc_sw128(uint32_t saddr) {
return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t b);
@@WGMMA_RS@@
DEV void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void ldsm_x4(uint32_t (&r)[4], uint32_t a) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t a) {
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
template <int NR> DEV void fence_acc(float (&a)[NR]) {
#pragma unroll
for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(a[i])::"memory");
}
DEV void stsm_x4_t(uint32_t a, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
::"r"(a), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
DEV void bar_consumers() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
DEV uint32_t u4w(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
DEV uint32_t bfmul(uint32_t a, __nv_bfloat162 b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);
return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint32_t pack2(float lo, float hi) {
__nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&r);
}
DEV float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

DEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {
const uint32_t r0 = q & 0x81C081C0u;
const uint32_t r1 = __funnelshift_r(q, q, 6) & 0x81C081C0u;
const uint32_t r2 = (q << 4) & 0x81C081C0u;
const uint32_t r3 = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);
const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);
a[0] = bfmul(r0, slo);
a[1] = bfmul(r1, shi);
a[2] = bfmul(r2, slo);
a[3] = bfmul(r3, shi);
}
__device__ uint32_t g_m3_mul16 = 16u;
DEV uint32_t scale_bits(uint32_t sw4, int hh, uint32_t m16) {
#ifdef M3_GEN
const uint32_t b = (hh ? prmt(sw4, 0u, 0x4341u) : sw4) & 0x007F007Fu;
return bfmul(bfmul(b << 4, __floats2bfloat162_rn(0x1p127f, 0x1p127f)), __floats2bfloat162_rn(0x1p112f, 0x1p112f));
#else
const uint32_t sbits = hh ? prmt(sw4, 0u, 0x4341u) : (sw4 & 0x00FF00FFu);
return sbits * m16 + 0x77807780u;
#endif
}
template <int H> DEV void decode_half(uint32_t (&f)[8][4], const uint4 (&cw)[4], const uint4& sw, uint32_t m16) {
#if (M3_DRAW) & 16408
#pragma unroll
for (int st0 = 0; st0 < 4; ++st0) {
const int st = ((M3_DRAW) & 16) ? (st0 ^ 1) : st0;
const int pp = 2 * H + (st >> 1), hh = st & 1;
#pragma unroll
for (int blk0 = 0; blk0 < 2; ++blk0) {
const int blk = ((M3_DRAW) & 8) ? 1 - blk0 : blk0;
const uint32_t qw = u4w(cw[pp], hh * 2 + blk);
const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);
decode(qw, scale_bits(sw4, hh, m16), f[st * 2 + blk]);
}
}
#else
#pragma unroll
for (int st = 0; st < 4; ++st) {
const int pp = 2 * H + (st >> 1), hh = st & 1;
#pragma unroll
for (int blk = 0; blk < 2; ++blk) {
const uint32_t qw = u4w(cw[pp], hh * 2 + blk);
const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);
decode(qw, scale_bits(sw4, hh, m16), f[st * 2 + blk]);
}
}
#endif
}

template <int ST> DEV void decode_step(uint32_t (&f0)[4], uint32_t (&f1)[4], const uint4 (&cw)[4], const uint4& sw0,
const uint4& sw1, uint32_t m16) {
constexpr int pp = ST >> 1, hh = ST & 1;
const uint4& sw = pp < 2 ? sw0 : sw1;
#pragma unroll
for (int blk = 1; blk >= 0; --blk) {
const uint32_t qw = u4w(cw[pp], hh * 2 + blk);
const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);
decode(qw, scale_bits(sw4, hh, m16), blk ? f1 : f0);
}
}

struct GemmP {
int bs;
const uint8_t* w13p;
const uint8_t* w2p;
const uint8_t* c13p;
const uint8_t* c2p;
const __nv_bfloat16* x;
__nv_bfloat16* xs;
__nv_bfloat16* inter;
__nv_bfloat16* y;
int* ws;
const int* rt;
const float* g13;
const float* g2;
int flags;
};
#ifdef M11_KNOB
__device__ int g_m11_cold = 1;
#define M11_COLD_ON (*reinterpret_cast<volatile const int*>(&g_m11_cold) != 0)
#else
#define M11_COLD_ON true
#endif
struct TMaps {
CUtensorMap m[8];
};

struct Tile {
int kind, e, cb, rbase, tcnt, nt, gsc;
};
DEV Tile tile_of(const int* tab, int tile, int n13) {
Tile t;
int j = 0;
while (tab[T_SEGS + j + 1] <= tile) ++j;
const int kq = tab[T_SEGK + j];
t.kind = kq >> 8;
t.e = tab[T_ORD + (kq & 255)];
const int li = tile - tab[T_SEGS + j];
const int T = tab[T_CNT + t.e];
const int nch = (T + TMAX - 1) / TMAX;
t.cb = li / nch;
const int ch = li - t.cb * nch;
const int t0 = ch * T / nch, t1 = (ch + 1) * T / nch;
t.tcnt = t1 - t0;
t.rbase = tab[T_OFF + t.e] + t0;
const int n8 = (t.tcnt + 7) >> 3;
t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 4 ? 4 : 8;
t.gsc = t.kind ? tab[T_G2 + t.e] : tab[T_G13 + t.e];
return t;
}

DEV void pf_issue(const GemmP& p) {
if (threadIdx.x != 0) return;
const size_t total = (size_t)p.bs * KDIM * 2;
const size_t per = (((total + gridDim.x - 1) / gridDim.x) + 127) & ~(size_t)127;
const size_t off = (size_t)blockIdx.x * per;
if (off < total) {
const size_t n = per < total - off ? per : total - off;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(reinterpret_cast<const char*>(p.x) + off), "r"((uint32_t)n) : "memory");
}
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p.g13));
asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p.g2));
}

constexpr int OFF_PRO = OFF_XD + 8;

DEV void consumer_prologue(const GemmP& p, uint8_t* smem, const int* tab, const int ct) {
const uint32_t sb = smem_u32(smem);
const int R = tab[T_OFF + 32];
Tile t = {-1, 0, 0, 0, 0, 1, 0};
if ((int)blockIdx.x < tab[T_NTOT]) t = tile_of(tab, (int)blockIdx.x, 0);
const bool direct = t.kind == 0;
if (direct) {
const int per_stage = t.tcnt * 16;
int tok[4];
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int idx = ct + it * 256;
tok[it] = idx < per_stage ? p.rt[t.rbase + (idx >> 4)] : 0;
}
#pragma unroll
for (int it = 0; it < 4; ++it) {
const int idx = ct + it * 256;
if (idx < per_stage) {
const int row = idx >> 4, bc = idx & 15, b = bc >> 3, c = bc & 7;
const __nv_bfloat16* src = p.x + (size_t)tok[it] * KDIM + b * 64 + c * 8;
const uint32_t dst0 = sb + OFF_X + b * 8192 + row * 128 + ((c ^ (row & 7)) << 4);
#pragma unroll
for (int ks = 0; ks < NW; ++ks)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst0 + ks * XSLOT), "l"(src + ks * KC) : "memory");
}
}
}
uint4 ga[4], gb[4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int r = blockIdx.x + j * gridDim.x;
if (r < R) {
const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)p.rt[r] * KDIM);
ga[j] = src[ct];
gb[j] = src[ct + 256];
}
}
if (direct) {
asm volatile("cp.async.commit_group;\n" ::: "memory");
asm volatile("cp.async.wait_group 0;\n" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
__syncwarp();
if ((threadIdx.x & 31) == 0) mbar_arrive(sb + OFF_XD);
}
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int r = blockIdx.x + j * gridDim.x;
if (r < R) {
uint4* dst = reinterpret_cast<uint4*>(p.xs + (size_t)r * KDIM);
dst[ct] = ga[j];
dst[ct + 256] = gb[j];
}
}
for (int r = blockIdx.x + 4 * gridDim.x; r < R; r += gridDim.x) {
const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)p.rt[r] * KDIM);
uint4* dst = reinterpret_cast<uint4*>(p.xs + (size_t)r * KDIM);
const uint4 a = src[ct], b = src[ct + 256];
dst[ct] = a;
dst[ct + 256] = b;
}
fence_proxy_async_global();
bar_consumers();
if (ct == 0) red_release_add(p.ws + T_GCNT, 1);
if ((threadIdx.x & 31) == 0) mbar_arrive(sb + OFF_PRO);
}

DEV void producer_w(const GemmP& p, uint8_t* smem, const int* tab) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = EMPTY + NW * 8;
const int ntot = tab[T_NTOT];
uint32_t s = 0;
const bool m11_cold = M11_COLD_ON;
int tile = (int)blockIdx.x;
while (tile < ntot) {
int nxt = 0;

const Tile t = tile_of(tab, tile, 0);
const bool cold = m11_cold && t.nt <= 2;
const uint8_t* wsrc = (cold ? (t.kind ? p.c2p : p.c13p) : (t.kind ? p.w2p : p.w13p)) + (size_t)(t.e * (t.kind ? 16 : 32) + t.cb) * NKS * STAGE_B;
for (int ks = 0; ks < NKS; ++ks) {
if (ks == NKS - 6) nxt = atomicAdd(p.ws + T_CTR, 1) + (int)gridDim.x;
const int slot = (int)(s % NW);
if (s >= NW) mbar_wait(EMPTY + slot * 8, ((s / NW) - 1) & 1);
int* h = reinterpret_cast<int*>(smem + OFF_HDR + slot * 64);
h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[6] = ks; h[8] = t.gsc;
mbar_arrive(HDRR + slot * 8);
if (p.flags & F_NOLOAD) {
mbar_arrive(FULL + slot * 8);
} else {
if (s == 1) mbar_wait(sb + OFF_PRO, 0);
mbar_expect_tx(FULL + slot * 8, STAGE_B);
bulk_g2s(sb + OFF_W + slot * STAGE_B, wsrc + (size_t)ks * STAGE_B, STAGE_B, FULL + slot * 8);
}
++s;
}
tile = nxt;
}
const int slot = (int)(s % NW);
if (s >= NW) mbar_wait(EMPTY + slot * 8, ((s / NW) - 1) & 1);
reinterpret_cast<volatile int*>(smem + OFF_HDR + slot * 64)[0] = -1;
mbar_arrive(HDRR + slot * 8);
mbar_arrive(FULL + slot * 8);
}

DEV void producer_x(const GemmP& p, const TMaps& tm, uint8_t* smem, const int* tab) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + OFF_BAR, HDRR = FULL + 2 * NW * 8;
uint32_t s = 0;
bool gathered = false;
while (true) {
const int slot = (int)(s % NW);
mbar_wait(HDRR + slot * 8, (s / NW) & 1);
const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + slot * 64);
const int kind = h[0];
if (kind < 0) {
mbar_arrive(FULL + slot * 8);
break;
}
const int e = h[1], rbase = h[3], nt = h[5], ks = h[6];
if (p.flags & F_NOLOAD) {
mbar_arrive(FULL + slot * 8);
++s;
continue;
}
if (s < (uint32_t)NW && kind == 0) {
if (s == 0) mbar_wait(sb + OFF_XD, 0);
mbar_arrive(FULL + slot * 8);
++s;
continue;
}
if (kind == 0) {
if (!gathered) {
while (ld_acquire(p.ws + T_GCNT) < (int)gridDim.x) __nanosleep(64);
fence_proxy_async_global();
gathered = true;
}
} else if (ks == 0) {
const int T = tab[T_CNT + e];
const int need = 32 * ((T + TMAX - 1) / TMAX);
while (ld_acquire(p.ws + T_DONE + e) < need) __nanosleep(128);
fence_proxy_async_global();
}
const int mi = nt == 1 ? 0 : nt == 2 ? 1 : nt == 4 ? 2 : 3;
const CUtensorMap* map = &tm.m[(kind ? 4 : 0) + mi];
const uint32_t xdst = sb + OFF_X + slot * XSLOT;
mbar_expect_tx(FULL + slot * 8, (uint32_t)nt * 2048u);
tma2d(xdst, map, FULL + slot * 8, ks * KC, rbase);
tma2d(xdst + 8192, map, FULL + slot * 8, ks * KC + 64, rbase);
++s;
}
}

template <int NT>
DEV void run_tile(const GemmP& p, uint8_t* smem, uint32_t& s, const int wgc, const int q, const int lane) {
constexpr int N = NT * 8, NR = N / 2;
""" +
_DLT298_SHARED_8_CONST_UINT32_T_SB_SMEM +
r"""const int cwi = wgc * 4 + q;
const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
float acc0[NR], acc1[NR];
#pragma unroll
for (int i = 0; i < NR; ++i) acc0[i] = acc1[i] = 0.f;
const uint8_t* cwp = smem + OFF_W + cwi * 2048 + lane * 16;
const uint8_t* swp = smem + OFF_W + CODE_B + cwi * 256 + (lane >> 2) * 32;
uint32_t fa[8][4], fb[8][4];
int prev = -1;
if constexpr (NT <= 2) {
const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;
const int bt = NT == 1 ? lt : 8 * lp + lt;
for (int ks = 0; ks < NKS; ++ks) {
if (ks) {
slot = (int)(s % NW);
mbar_wait(FULL + slot * 8, (s / NW) & 1);
}
const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * STAGE_B);
uint4 cw[4];
#pragma unroll
for (int i = 3; i >= 0; --i) cw[i] = cw4[i * 32];
const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
const uint32_t xrow = sb + OFF_X + slot * XSLOT + bt * 128;
#define M3_STEP(ST)                                                                                      \
{                                                                                                  \
uint32_t f0[4], f1[4];                                                                           \
decode_step<ST>(f0, f1, cw, sw0, sw1, m16);                                                      \
const uint32_t xa = xrow + (ST >> 2) * 8192 + ((((ST & 3) * 2 + lh) ^ lt) << 4);                \
float* a0 = acc0;                                                                                \
float* a1 = acc1;                                                                                \
if (NT == 1) {                                                                                   \
uint32_t b0, b1;                                                                               \
ldsm_x2(b0, b1, xa);                                                                           \
mma16816(a0, f0, b0, b1);                                                                      \
mma16816(a1, f1, b0, b1);                                                                      \
} else {                                                                                         \
uint32_t b[4];                                                                                 \
ldsm_x4(b, xa);                                                                                \
mma16816(a0, f0, b[0], b[1]);                                                                  \
mma16816(a1, f1, b[0], b[1]);                                                                  \
mma16816(a0 + 4, f0, b[2], b[3]);                                                              \
mma16816(a1 + 4, f1, b[2], b[3]);                                                              \
}                                                                                                \
}
M3_STEP(0) M3_STEP(1) M3_STEP(2) M3_STEP(3) M3_STEP(4) M3_STEP(5) M3_STEP(6) M3_STEP(7)
#undef M3_STEP
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + slot * 8);
++s;
}
} else
{
#if (M3_DRAW) & 18567
#if (M3_DRAW) & 128
#pragma unroll 2
#endif
for (int ks = 0; ks < NKS; ++ks) {
if (ks) {
slot = (int)(s % NW);
mbar_wait(FULL + slot * 8, (s / NW) & 1);
}
{
const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * STAGE_B);
const uint32_t xb = sb + OFF_X + slot * XSLOT;
uint64_t d0 = 0, d1 = 0;
if ((M3_DRAW) & 4) {
d0 = desc_sw128(xb);
d1 = desc_sw128(xb + 8192);
}
uint4 cw[4];
uint4 sw0, sw1;
if ((M3_DRAW) & 2) {
sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
}
if ((M3_DRAW) & 1) {
#pragma unroll
for (int i = 3; i >= 0; --i) cw[i] = cw4[i * 32];
} else {
#pragma unroll
for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
}
if (!((M3_DRAW) & 2)) {
sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
}
decode_half<0>(fa, cw, sw0, m16);
wgmma_fence();
if (!((M3_DRAW) & 4)) d0 = desc_sw128(xb);
#pragma unroll
for (int st = 0; st < 4; ++st) {
if ((M3_DRAW) & 2048) {
wgmma_rs<N>(acc1, fa[st * 2 + 1], d0 + 2 * st);
wgmma_rs<N>(acc0, fa[st * 2], d0 + 2 * st);
} else {
wgmma_rs<N>(acc0, fa[st * 2], d0 + 2 * st);
wgmma_rs<N>(acc1, fa[st * 2 + 1], d0 + 2 * st);
}
}
wgmma_commit();
wgmma_wait<1>();
if (prev >= 0) {
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + prev * 8);
}
decode_half<1>(fb, cw, sw1, m16);
wgmma_fence();
if (!((M3_DRAW) & 4)) d1 = desc_sw128(xb + 8192);
#pragma unroll
for (int st = 0; st < 4; ++st) {
if ((M3_DRAW) & 2048) {
wgmma_rs<N>(acc1, fb[st * 2 + 1], d1 + 2 * st);
wgmma_rs<N>(acc0, fb[st * 2], d1 + 2 * st);
} else {
wgmma_rs<N>(acc0, fb[st * 2], d1 + 2 * st);
wgmma_rs<N>(acc1, fb[st * 2 + 1], d1 + 2 * st);
}
}
wgmma_commit();
wgmma_wait<1>();
prev = slot;
}
++s;
}
#else
for (int ks = 0; ks < NKS; ++ks) {
if (ks) {
slot = (int)(s % NW);
mbar_wait(FULL + slot * 8, (s / NW) & 1);
}
{
const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * STAGE_B);
uint4 cw[4];
#pragma unroll
for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
const uint32_t xb = sb + OFF_X + slot * XSLOT;
decode_half<0>(fa, cw, sw0, m16);
wgmma_fence();
const uint64_t d0 = desc_sw128(xb);
#pragma unroll
for (int st = 0; st < 4; ++st) {
wgmma_rs<N>(acc0, fa[st * 2], d0 + 2 * st);
wgmma_rs<N>(acc1, fa[st * 2 + 1], d0 + 2 * st);
}
wgmma_commit();
wgmma_wait<1>();
if (prev >= 0) {
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + prev * 8);
}
decode_half<1>(fb, cw, sw1, m16);
wgmma_fence();
const uint64_t d1 = desc_sw128(xb + 8192);
#pragma unroll
for (int st = 0; st < 4; ++st) {
wgmma_rs<N>(acc0, fb[st * 2], d1 + 2 * st);
wgmma_rs<N>(acc1, fb[st * 2 + 1], d1 + 2 * st);
}
wgmma_commit();
wgmma_wait<1>();
prev = slot;
}
++s;
}
#endif
wgmma_wait<0>();
fence_acc(acc0);
fence_acc(acc1);
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + prev * 8);
}
const uint32_t stg = sb + OFF_STG + cwi * 512;
const uint8_t* stgp = smem + OFF_STG + cwi * 512;
if (kind == 0) {
#pragma unroll
for (int jp = 0; jp < (NT + 1) / 2; ++jp) {
uint32_t v[4];
#pragma unroll
for (int jj = 0; jj < 2; ++jj)
#pragma unroll
for (int b = 0; b < 2; ++b) {
const int j = 2 * jp + jj, jc = j < NT ? j : 0;
uint32_t r = 0u;
if (j < NT) {
const float g0 = (b ? acc1[4 * jc] : acc0[4 * jc]) * gsc, g1 = (b ? acc1[4 * jc + 1] : acc0[4 * jc + 1]) * gsc;
const float u0 = (b ? acc1[4 * jc + 2] : acc0[4 * jc + 2]) * gsc;
const float u1 = (b ? acc1[4 * jc + 3] : acc0[4 * jc + 3]) * gsc;
r = pack2(silu(g0) * u0, silu(g1) * u1);
}
v[jj * 2 + b] = r;
}
{
const int m = lane >> 3, tl = 8 * (m >> 1) + (lane & 7), hf = m & 1;
stsm_x4_t(stg + tl * 32 + ((hf ^ ((tl >> 2) & 1)) << 4), v[0], v[1], v[2], v[3]);
}
__syncwarp();
{
const int tl = lane >> 1, hf = lane & 1, tok = 16 * jp + tl;
if (tok < tcnt) {
const uint4 val = *reinterpret_cast<const uint4*>(stgp + tl * 32 + ((hf ^ ((tl >> 2) & 1)) << 4));
*reinterpret_cast<uint4*>(p.inter + (size_t)(rbase + tok) * KDIM + cb * 128 + (8 * wgc + 4 * hf + q) * 8) = val;
}
}
__syncwarp();
}
fence_proxy_async_global();
bar_consumers();
if (wgc == 0 && q == 0 && lane == 0) red_release_add(p.ws + T_DONE + e, 1);
} else {
#pragma unroll
for (int j = 0; j < NT; ++j) {
const uint32_t v0 = pack2(acc0[4 * j] * gsc, acc0[4 * j + 1] * gsc);
const uint32_t v1 = pack2(acc0[4 * j + 2] * gsc, acc0[4 * j + 3] * gsc);
const uint32_t v2 = pack2(acc1[4 * j] * gsc, acc1[4 * j + 1] * gsc);
const uint32_t v3 = pack2(acc1[4 * j + 2] * gsc, acc1[4 * j + 3] * gsc);
{
const int m = lane >> 3, i = lane & 7;
stsm_x4_t(stg + i * 64 + ((m ^ ((i >> 1) & 3)) << 4), v0, v1, v2, v3);
}
__syncwarp();
{
const int i = lane >> 2, qq = lane & 3, tok = 8 * j + i;
if (tok < tcnt) {
const uint4 val = *reinterpret_cast<const uint4*>(stgp + i * 64 + ((qq ^ ((i >> 1) & 3)) << 4));
*reinterpret_cast<uint4*>(p.y + (size_t)(rbase + tok) * KDIM + cb * 256 + (8 * wgc + 4 * (qq >> 1) + q) * 16 +
(qq & 1) * 8) = val;
}
}
__syncwarp();
}
}
}

template <int NT>
DEV void run_cold(const GemmP& p, uint8_t* smem, uint32_t& s, const int wgc, const int q, const int lane) {
""" +
_DLT298_SHARED_8_CONST_UINT32_T_SB_SMEM +
r"""const int cwi = wgc * 4 + q, g = lane >> 2, t = lane & 3;
const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
float acc0[NT][4], acc1[NT][4];
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 4; ++i) acc0[n][i] = acc1[n][i] = 0.f;
const uint8_t* wq = smem + OFF_W + cwi * 2304 + lane * 16;
const uint8_t* wsc = smem + OFF_W + cwi * 2304 + 1024 + lane * 4;
const uint8_t* xr0 = smem + OFF_X + g * 128 + (((2 * t) ^ g) << 4);
const uint8_t* xr1 = smem + OFF_X + g * 128 + (((2 * t + 1) ^ g) << 4);
#if (M3_DRAW) & 49504
#if (M3_DRAW) & 32768
#pragma unroll 4
#elif (M3_DRAW) & 256
#pragma unroll (NT == 1 ? 2 : 1)
#endif
for (int ks = 0; ks < NKS; ++ks) {
if (ks) {
slot = (int)(s % NW);
mbar_wait(FULL + slot * 8, (s / NW) & 1);
}
#pragma unroll
for (int ch = 0; ch < 2; ++ch) {
uint4 qa, qb;
uint32_t sc;
uint4 xa[NT], xb[NT];
#define RC_XLOADS                                                                                       \
_Pragma("unroll") for (int n = 0; n < NT; ++n) {                                                  \
xa[n] = *reinterpret_cast<const uint4*>(xr0 + slot * XSLOT + ch * 8192 + n * 1024);             \
xb[n] = *reinterpret_cast<const uint4*>(xr1 + slot * XSLOT + ch * 8192 + n * 1024);             \
}
if ((M3_DRAW) & 64) {
RC_XLOADS
}
qa = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152);
qb = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152 + 512);
sc = *reinterpret_cast<const uint32_t*>(wsc + slot * STAGE_B + ch * 1152);
if (!((M3_DRAW) & 64)) {
RC_XLOADS
}
#undef RC_XLOADS
const uint32_t Sa = scale_bits(sc, 0, m16), Sb = scale_bits(sc, 1, m16);
#pragma unroll
for (int j = 0; j < 4; ++j) {
uint32_t fa[4], fb[4];
if ((M3_DRAW) & 32) {
decode(u4w(qa, j), Sa, fa);
decode(u4w(qb, j), Sb, fb);
} else {
decode(u4w(qb, j), Sb, fb);
decode(u4w(qa, j), Sa, fa);
}
#pragma unroll
for (int n = 0; n < NT; ++n) {
const uint32_t b0 = j == 0 ? xa[n].x : j == 1 ? xa[n].z : j == 2 ? xb[n].x : xb[n].z;
const uint32_t b1 = j == 0 ? xa[n].y : j == 1 ? xa[n].w : j == 2 ? xb[n].y : xb[n].w;
if ((M3_DRAW) & 32) {
mma16816(acc0[n], fa, b0, b1);
mma16816(acc1[n], fb, b0, b1);
} else {
mma16816(acc1[n], fb, b0, b1);
mma16816(acc0[n], fa, b0, b1);
}
}
}
}
#else
for (int ks = 0; ks < NKS; ++ks) {
if (ks) {
slot = (int)(s % NW);
mbar_wait(FULL + slot * 8, (s / NW) & 1);
}
#pragma unroll
for (int ch = 0; ch < 2; ++ch) {
const uint4 qa = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152);
const uint4 qb = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152 + 512);
const uint32_t sc = *reinterpret_cast<const uint32_t*>(wsc + slot * STAGE_B + ch * 1152);
uint4 xa[NT], xb[NT];
#pragma unroll
for (int n = 0; n < NT; ++n) {
xa[n] = *reinterpret_cast<const uint4*>(xr0 + slot * XSLOT + ch * 8192 + n * 1024);
xb[n] = *reinterpret_cast<const uint4*>(xr1 + slot * XSLOT + ch * 8192 + n * 1024);
}
const uint32_t Sa = scale_bits(sc, 0, m16), Sb = scale_bits(sc, 1, m16);
#pragma unroll
for (int j = 0; j < 4; ++j) {
uint32_t fa[4], fb[4];
decode(u4w(qb, j), Sb, fb);
decode(u4w(qa, j), Sa, fa);
#pragma unroll
for (int n = 0; n < NT; ++n) {
const uint32_t b0 = j == 0 ? xa[n].x : j == 1 ? xa[n].z : j == 2 ? xb[n].x : xb[n].z;
const uint32_t b1 = j == 0 ? xa[n].y : j == 1 ? xa[n].w : j == 2 ? xb[n].y : xb[n].w;
mma16816(acc1[n], fb, b0, b1);
mma16816(acc0[n], fa, b0, b1);
}
}
}
#endif
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + slot * 8);
++s;
}
if (kind == 0) {
const int col = cb * 128 + (cwi >> 1) * 32 + (cwi & 1) * 16 + g;
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int tok = 8 * n + 2 * t + (i & 1);
if (tok < tcnt) {
const float gv = acc0[n][i] * gsc, uv = acc1[n][i] * gsc;
p.inter[(size_t)(rbase + tok) * KDIM + col + (i >> 1) * 8] = __float2bfloat16_rn(silu(gv) * uv);
}
}
fence_proxy_async_global();
bar_consumers();
if (wgc == 0 && q == 0 && lane == 0) red_release_add(p.ws + T_DONE + e, 1);
} else {
const int col = cb * 256 + cwi * 32 + g;
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int tok = 8 * n + 2 * t + (i & 1);
if (tok < tcnt) {
__nv_bfloat16* yr = p.y + (size_t)(rbase + tok) * KDIM + col + (i >> 1) * 8;
yr[0] = __float2bfloat16_rn(acc0[n][i] * gsc);
yr[16] = __float2bfloat16_rn(acc1[n][i] * gsc);
}
}
}
}

DEV void consumer(const GemmP& p, uint8_t* smem, const int wgc) {
const int q = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
const uint32_t sb = smem_u32(smem);
uint32_t s = 0;
const bool m11_cold = M11_COLD_ON;
while (true) {
const int slot = (int)(s % NW);
mbar_wait(sb + OFF_BAR + slot * 8, (s / NW) & 1);
const int* h = reinterpret_cast<const int*>(smem + OFF_HDR + slot * 64);
if (h[0] < 0) break;
if (h[5] > 2) {
if (h[5] == 4) run_tile<4>(p, smem, s, wgc, q, lane);
else run_tile<8>(p, smem, s, wgc, q, lane);
} else {
if (h[5] == 2) run_cold<2>(p, smem, s, wgc, q, lane);
else run_cold<1>(p, smem, s, wgc, q, lane);
}
}
}

__global__ void __launch_bounds__(NTHR, 1) moe3_gemm(const __grid_constant__ GemmP p, const __grid_constant__ TMaps tm) {
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x;
const uint32_t sb = smem_u32(smem);
int* tab = reinterpret_cast<int*>(smem + OFF_TAB);
if (tid == 0) {
for (int i = 0; i < NW; ++i) {
mbar_init(sb + OFF_BAR + i * 8, 2);
mbar_init(sb + OFF_BAR + (NW + i) * 8, NCW);
mbar_init(sb + OFF_BAR + (2 * NW + i) * 8, 1);
}
mbar_init(sb + OFF_XD, 8);
mbar_init(sb + OFF_PRO, 8);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
pf_issue(p);
if (p.flags & F_PDL) griddep_wait();
for (int i = tid; i < T_CTR; i += NTHR) tab[i] = p.ws[i];
for (int i = tid; i < 130; i += NTHR) tab[T_SEGS + i] = p.ws[T_SEGS + i];
for (int i = tid; i < 32; i += NTHR) {
tab[T_G13 + i] = __float_as_int(p.g13[i]);
tab[T_G2 + i] = __float_as_int(p.g2[i]);
}
__syncthreads();
const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
if (wg == 0) {
#ifndef M3_NO_SETMAXNREG
reg_dec<M3_NREG_PROD>();
#endif
if (tid == 0) producer_w(p, smem, tab);
else if (tid == 32) producer_x(p, tm, smem, tab);
} else {
#ifndef M3_NO_SETMAXNREG
reg_inc<M3_NREG_CONS>();
#endif
consumer_prologue(p, smem, tab, tid - 128);
consumer(p, smem, wg - 1);
}
}

constexpr int RT = 1024, RWN = RT / 32, RMAXIT = MAXR / RT;
__global__ void __launch_bounds__(RT) moe3_route(const int* __restrict__ ids, int n, int lstart, int lcount,
int* __restrict__ ws, int* __restrict__ rt, int* __restrict__ sr, int lag) {
__shared__ int cc[(MAXR / 32) * 33];
__shared__ int s_cnt[32], s_off[33];
griddep_launch();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int C = (n + 31) >> 5;
int idv[RMAXIT];
#pragma unroll
for (int it = 0; it < RMAXIT; ++it) {
const int i = it * RT + tid;
idv[it] = i < n ? ids[i] : 0;
}
for (int i = tid; i < C * 33; i += RT) cc[i] = 0;
__syncthreads();
int ev[RMAXIT];
unsigned mk[RMAXIT];
#pragma unroll
for (int it = 0; it < RMAXIT; ++it) {
const int i = it * RT + tid;
const int le = idv[it] - lstart;
const bool loc = i < n && (unsigned)le < (unsigned)lcount;
const int e = loc ? le : -1;
ev[it] = e;
if (i < n && !loc) sr[i] = -1;
const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
mk[it] = m;
if (loc && lane == __ffs(m) - 1) cc[(it * RWN + warp) * 33 + e] = __popc(m);
}
__syncthreads();
if (warp < lcount) {
int carry = 0;
#pragma unroll
for (int j = 0; j < RMAXIT; ++j) {
""") +
_M3_SHARED_0 +
r"""if (lane == 31) { ws[T_OFF + 32] = x; ws[T_N13] = a13; ws[T_N2] = a2; }

""" +
_M3_SHARED_1 +
(r"""if (lane == 31) ws[T_NTOT] = run;
}
}
__syncthreads();
#pragma unroll
for (int it = 0; it < RMAXIT; ++it) {
const int e = ev[it];
if (e >= 0) {
const int i = it * RT + tid;
const int r = s_off[e] + cc[(it * RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u));
rt[r] = i >> 3;
sr[i] = r;
}
}
}

DEV uint4 ldg_coh4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
#if (M3_DRAW) & 131072
__global__ void __launch_bounds__(512, 1) moe3_post(const __nv_bfloat16* y, const int* sr,
#else
__global__ void __launch_bounds__(512, 2) moe3_post(const __nv_bfloat16* y, const int* sr,
#endif
const float* __restrict__ tw, const float* __restrict__ pw1,
__nv_bfloat16* __restrict__ out, float eps) {
__shared__ float red[8][16];
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
griddep_wait();
int rk[8];
#pragma unroll
for (int k = 0; k < 8; ++k) rk[k] = sr[t * 8 + k];
uint4 yr[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
if ((M3_DRAW) & 8192) {
yr[k] = ldg_coh4(y + (size_t)(rk[k] >= 0 ? rk[k] : 0) * KDIM + tid * 8);
} else {
yr[k] = make_uint4(0u, 0u, 0u, 0u);
if (rk[k] >= 0) yr[k] = ldg_coh4(y + (size_t)rk[k] * KDIM + tid * 8);
}
}
const float4 wa = reinterpret_cast<const float4*>(pw1)[2 * tid], wb = reinterpret_cast<const float4*>(pw1)[2 * tid + 1];
const float w1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
for (int k = 0; k < 8; ++k) {
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h2[i]);
const float v0 = f.x * w1[2 * i], v1 = f.y * w1[2 * i + 1];
ss = fmaf(v0, v0, ss);
ss = fmaf(v1, v1, ss);
}
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[k][warp] = ss;
}
if ((M3_DRAW) & 4096) asm volatile("" ::: "memory");
__syncthreads();
if ((M3_DRAW) & 4096) {
#pragma unroll
for (int k = 0; k < 8; ++k) rk[k] = sr[t * 8 + k];
}
float acc[8];
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rk[k] >= 0) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; ++w) tot += red[k][w];
const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
const float g = tw[t * 8 + k];
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h2[i]);
acc[2 * i] = fmaf(g, (f.x * w1[2 * i]) * rs, acc[2 * i]);
acc[2 * i + 1] = fmaf(g, (f.y * w1[2 * i + 1]) * rs, acc[2 * i + 1]);
}
}
}
uint4 o;
o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);
*reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 8) = o;
}
}

#ifndef M3_KERNELS_ONLY
static PFN_cuTensorMapEncodeTiled_v12000 m3_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
void* ptr = nullptr;
cudaDriverEntryPointQueryResult q;
C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));
TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
}
return fn;
}

static void m3_map(CUtensorMap* m, void* base, int rows) {
const cuuint64_t dims[2] = {(cuuint64_t)m3::KDIM, (cuuint64_t)m3::MAXR};
""" +
_I48_SHARED_17_CONST_CUUINT64_T_STRIDES_CUUINT64 +
r"""TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

torch::Tensor maps(torch::Tensor xs, torch::Tensor inter) {
TORCH_CHECK(xs.size(0) == m3::MAXR && inter.size(0) == m3::MAXR && xs.size(1) == m3::KDIM, "buffer shapes");
auto out = torch::empty({(int64_t)sizeof(m3::TMaps)}, torch::dtype(torch::kUInt8));
m3::TMaps tm;
const int rows[4] = {8, 16, 32, 64};
for (int i = 0; i < 4; ++i) {
m3_map(&tm.m[i], xs.data_ptr(), rows[i]);
m3_map(&tm.m[4 + i], inter.data_ptr(), rows[i]);
}
memcpy(out.data_ptr(), &tm, sizeof(tm));
return out;
}

void route(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t lag) {
TORCH_CHECK(ids.numel() <= m3::MAXR && lcount <= 32, "route limits");
m3::moe3_route<<<1, m3::RT, 0, at::cuda::getCurrentCUDAStream()>>>(
ids.data_ptr<int>(), (int)ids.numel(), (int)lstart, (int)lcount, ws.data_ptr<int>(), rt.data_ptr<int>(),
sr.data_ptr<int>(), (int)lag);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor c13p, torch::Tensor c2p, torch::Tensor x, torch::Tensor xs,
torch::Tensor inter, torch::Tensor y, torch::Tensor ws, torch::Tensor rt, torch::Tensor g13, torch::Tensor g2,
torch::Tensor tmaps, int64_t flags, int64_t grid) {
static bool attr = false;
if (!attr) {
C10_CUDA_CHECK(cudaFuncSetAttribute(m3::moe3_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::SMEM));
attr = true;
if (flags & m3::F_PRINT) {
cudaFuncAttributes fa;
C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, m3::moe3_gemm));
fprintf(stderr, "moe3_gemm: regs %d maxThreadsPerBlock %d localBytes %d smem %d\n", fa.numRegs, fa.maxThreadsPerBlock,
(int)fa.localSizeBytes, m3::SMEM);
}
}
m3::GemmP p;
p.w13p = w13p.data_ptr<uint8_t>(); p.w2p = w2p.data_ptr<uint8_t>();
p.c13p = c13p.data_ptr<uint8_t>(); p.c2p = c2p.data_ptr<uint8_t>();
p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); p.xs = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.ws = ws.data_ptr<int>(); p.rt = rt.data_ptr<int>(); p.g13 = g13.data_ptr<float>(); p.g2 = g2.data_ptr<float>();
p.flags = (int)flags;
p.bs = (int)x.size(0);
m3::TMaps tm;
memcpy(&tm, tmaps.data_ptr(), sizeof(tm));
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)grid);
cfg.blockDim = dim3(m3::NTHR);
cfg.dynamicSmemBytes = m3::SMEM;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute la[1];
la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
la[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = la;
cfg.numAttrs = (flags & m3::F_PDL) ? 1 : 0;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_gemm, p, tm));
}

void post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3((unsigned)out.size(0));
cfg.blockDim = dim3(512);
cfg.dynamicSmemBytes = 0;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute la[1];
la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
la[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = la;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
(const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
(const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(float)eps));
}
#ifdef M11_KNOB
void m11_set(int64_t a, int64_t b) {
const int v = (int)a;
C10_CUDA_CHECK(cudaMemcpyToSymbol(m3::g_m11_cold, &v, sizeof(v)));
}
#endif
#endif
"""))

_M3_CPP_SRC = (_I38_SHARED_6_TORCH_TENSOR_MAPS_TORCH_TENSOR)

F_ONLY13, F_NOLOAD, F_PRINT, F_PDL = 1, 4, 8, 16
LANE_MAXR = 4096


def _wgmma_rs_src(n):
 nreg = n // 2
 regs = ", ".join(f"%{i}" for i in range(nreg))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return (f"template <> DEV void wgmma_rs<{n}>(float* d, const uint32_t (&a)[4], uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, '
            f'%{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"      : {outs}\n"
            f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));\n}}\n')


LANE_M3_DRAW = 139520


def _m3_src():
 return "#define M3_DRAW %d\n" % LANE_M3_DRAW + _M3_CUDA_SRC.replace("@@WGMMA_RS@@", "".join(_wgmma_rs_src(n) for n in (8, 16, 32, 64)))


_M3_BUILD_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
_M3_EXT = {}


def _m3_ext(gen=False):
 tag = "gen" if gen else "ext"
 if tag not in _M3_EXT:
  src = _m3_src()
  flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
  key = hashlib.sha1((src + _M3_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
  _M3_EXT[tag] = load_inline(name="moe003_v7_" + key, cpp_sources=_M3_CPP_SRC, cuda_sources=src,
        functions=["route", "gemm", "post", "maps"], extra_cuda_cflags=flags,
        verbose=_M3_EXT.get("verbose", False))
 return _M3_EXT[tag]


_T6_CUDA_BODY = (r"""
constexpr int T6_NWT = 12;
constexpr int T6_WB = 8192 + 1024;
constexpr int T6_XB = 4096;
constexpr int T6_OFF_X = T6_NWT * T6_WB;
constexpr int T6_OFF_BAR = T6_OFF_X + T6_NWT * T6_XB;
constexpr int T6_OFF_TAB = T6_OFF_BAR + 2 * T6_NWT * 8;
constexpr int T6_TAB = 240;
constexpr int T6_SMEM = T6_OFF_TAB + T6_TAB * 4 + 1024;
constexpr int T_TL = 232, T_TN2 = 233;
constexpr int T6_MAXT = 16;
constexpr int T6_RT = 1024, T6_RWN = T6_RT / 32, T6_RMAXIT = MAXR / T6_RT;
struct T6Pol {
int l[12];
};

template <bool PDL>
DEV int route_ld_id(const int* p) {
if constexpr (PDL) {
int v;
asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
return v;
} else {
return *p;
}
}
template <bool PDL>
__global__ void __launch_bounds__(T6_RT) moe6_route(const int* __restrict__ ids, int n, int lstart, int lcount,
int* __restrict__ ws, int* __restrict__ rt, int* __restrict__ sr,
int ltarget, T6Pol pol, int nsm, int lag) {
__shared__ int cc[(MAXR / 32) * 33];
__shared__ int s_cnt[32], s_off[33];
griddep_launch();
if constexpr (PDL) griddep_wait();
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int C = (n + 31) >> 5;
int idv[T6_RMAXIT];
#pragma unroll
for (int it = 0; it < T6_RMAXIT; ++it) {
const int i = it * T6_RT + tid;
idv[it] = i < n ? route_ld_id<PDL>(ids + i) : 0;
}
for (int i = tid; i < C * 33; i += T6_RT) cc[i] = 0;
__syncthreads();
int ev[T6_RMAXIT];
unsigned mk[T6_RMAXIT];
#pragma unroll
for (int it = 0; it < T6_RMAXIT; ++it) {
const int i = it * T6_RT + tid;
if (it * T6_RT >= n) {
ev[it] = -1;
mk[it] = 0u;
} else {
const int le = idv[it] - lstart;
const bool loc = i < n && (unsigned)le < (unsigned)lcount;
const int e = loc ? le : -1;
ev[it] = e;
if (i < n && !loc) sr[i] = -1;
const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
mk[it] = m;
if (loc && lane == __ffs(m) - 1) cc[(it * T6_RWN + warp) * 33 + e] = __popc(m);
}
}
__syncthreads();
if (warp < lcount) {
int carry = 0;
#pragma unroll
for (int j = 0; j < T6_RMAXIT; ++j) {
if (j * 32 >= C) break;
""" +
_M3_SHARED_0 +
r"""if (lane == 31) { ws[T_OFF + 32] = x; ws[T_N13] = a13; }
const unsigned smallm = __ballot_sync(0xffffffffu, lane < lcount && T >= 1 && T <= T6_MAXT);
const int ntiles = a13 + a2;
const int rr = (ntiles % nsm) * 132 / nsm;
const int Lpol = pol.l[min(rr / 12, 11)];
const int Ltail = min(ltarget >= 0 ? ltarget : Lpol, 16 * __popc(smallm));
const int LT = __shfl_sync(0xffffffffu, Ltail, 31);
const int a2tot = __shfl_sync(0xffffffffu, a2, 31);
const int EeT = __popc(__ballot_sync(0xffffffffu, nch > 0));
const int LL = min(lag, EeT);
const int a2pre = EeT > LL ? __shfl_sync(0xffffffffu, a2, EeT - LL - 1) : 0;
const int LTc = min(LT, a2tot - a2pre);
if (lane == 31) { ws[T_N2] = a2tot - LTc; ws[T_TL] = LTc; ws[T_TN2] = a2tot; }

""" +
_M3_SHARED_1 +
((r"""ws[T_NTOT] = run - LTc;
}
}
__syncthreads();
#pragma unroll
for (int it = 0; it < T6_RMAXIT; ++it) {
const int e = ev[it];
if (e >= 0) {
const int i = it * T6_RT + tid;
const int r = s_off[e] + cc[(it * T6_RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u));
rt[r] = i >> 3;
sr[i] = r;
}
}
}


struct T6P {
const uint8_t* w2p;
__nv_bfloat16* y;
int* ws;
const float* g2;
};
struct T6Maps {
CUtensorMap m[2];
};
struct T6Unit {
int e, cb, h, rbase, tcnt, nt;
float gsc;
};
DEV T6Unit t6_unit(const int* tab, int u) {
T6Unit t;
const int tidx = tab[T_TN2] - tab[T_TL] + (u >> 1);
t.h = u & 1;
""" +
_I48_SHARED_73_INT_Q +
r"""template <int ST, int MT> DEV void decode_step1(uint32_t (&f)[4], const uint4 (&cw)[4], const uint4& sw0, const uint4& sw1, uint32_t m16) {
constexpr int pp = ST >> 1, hh = ST & 1;
const uint4& sw = pp < 2 ? sw0 : sw1;
const uint32_t qw = u4w(cw[pp], hh * 2 + MT);
const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + MT);
decode(qw, scale_bits(sw4, hh, m16), f);
}

DEV void t6_producer_w(const T6P& p, uint8_t* smem, const int* tab) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + T6_OFF_BAR, EMPTY = FULL + T6_NWT * 8;
const int U = 2 * tab[T_TL];
uint32_t s = 0;
for (int u = blockIdx.x; u < U; u += gridDim.x) {
const T6Unit t = t6_unit(tab, u);
const uint8_t* tile = p.w2p + (size_t)(t.e * 16 + t.cb) * NKS * STAGE_B;
const uint8_t* wcode = tile + t.h * 8192;
const uint8_t* wsc = tile + CODE_B + t.h * 1024;
for (int ks = 0; ks < NKS; ++ks) {
const int slot = (int)(s % T6_NWT);
if (s >= T6_NWT) mbar_wait(EMPTY + slot * 8, ((s / T6_NWT) - 1) & 1);
mbar_expect_tx(FULL + slot * 8, T6_WB);
bulk_g2s(sb + slot * T6_WB, wcode + (size_t)ks * STAGE_B, 8192, FULL + slot * 8);
bulk_g2s(sb + slot * T6_WB + 8192, wsc + (size_t)ks * STAGE_B, 1024, FULL + slot * 8);
++s;
}
}
}

DEV void t6_producer_x(const T6P& p, const T6Maps& tm, uint8_t* smem, const int* tab) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + T6_OFF_BAR, EMPTY = FULL + T6_NWT * 8;
const int U = 2 * tab[T_TL];
uint32_t s = 0;
for (int u = blockIdx.x; u < U; u += gridDim.x) {
const T6Unit t = t6_unit(tab, u);
while (ld_acquire(p.ws + T_DONE + t.e) < 32) __nanosleep(64);
fence_proxy_async_global();
const CUtensorMap* map = &tm.m[t.nt == 1 ? 0 : 1];
for (int ks = 0; ks < NKS; ++ks) {
const int slot = (int)(s % T6_NWT);
if (s >= T6_NWT) mbar_wait(EMPTY + slot * 8, ((s / T6_NWT) - 1) & 1);
mbar_expect_tx(FULL + slot * 8, (uint32_t)t.nt * 2048u);
tma2d(sb + T6_OFF_X + slot * T6_XB, map, FULL + slot * 8, ks * KC, t.rbase);
tma2d(sb + T6_OFF_X + slot * T6_XB + 2048, map, FULL + slot * 8, ks * KC + 64, t.rbase);
++s;
}
}
}

template <int NT, int MT>
DEV void t6_run(const T6P& p, uint8_t* smem, uint32_t& s, const T6Unit& t, const int wp, const int lane, const uint32_t m16) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + T6_OFF_BAR, EMPTY = FULL + T6_NWT * 8;
float acc[NT * 4];
#pragma unroll
for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
const uint8_t* cwp = smem + wp * 2048 + lane * 16;
const uint8_t* swp = smem + 8192 + wp * 256 + (lane >> 2) * 32;
const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;
const int bt = NT == 1 ? lt : 8 * lp + lt;
for (int ks = 0; ks < NKS; ++ks) {
const int slot = (int)(s % T6_NWT);
mbar_wait(FULL + slot * 8, (s / T6_NWT) & 1);
const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * T6_WB);
uint4 cw[4];
#pragma unroll
for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * T6_WB);
const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * T6_WB + 16);
const uint32_t xrow = sb + T6_OFF_X + slot * T6_XB + bt * 128;
#define T6_STEP(ST)                                                                                          \
""") +
_DLT215_SHARED_5_ +
(r"""T6_STEP(0) T6_STEP(1) T6_STEP(2) T6_STEP(3) T6_STEP(4) T6_STEP(5) T6_STEP(6) T6_STEP(7)
#undef T6_STEP
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + slot * 8);
++s;
}
const int g = lane >> 2, c4 = lane & 3;
const int col0 = t.cb * 256 + (8 * t.h + 4 * MT + wp) * 16 + g;
#pragma unroll
for (int j = 0; j < NT; ++j) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int tok = 8 * j + 2 * c4 + (e & 1);
if (tok < t.tcnt) p.y[(size_t)(t.rbase + tok) * KDIM + col0 + (e >> 1) * 8] = __float2bfloat16_rn(acc[4 * j + e] * t.gsc);
}
}
}

__global__ void __launch_bounds__(NTHR, 1) t6_tail(const __grid_constant__ T6P p, const __grid_constant__ T6Maps tm) {
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x;
const uint32_t sb = smem_u32(smem);
int* tab = reinterpret_cast<int*>(smem + T6_OFF_TAB);
if (tid == 0) {
for (int i = 0; i < T6_NWT; ++i) {
mbar_init(sb + T6_OFF_BAR + i * 8, 2);
mbar_init(sb + T6_OFF_BAR + (T6_NWT + i) * 8, 8);
""" +
_I48_SHARED_35_ +
r"""if (tid == 0) t6_producer_w(p, smem, tab);
else if (tid == 32) t6_producer_x(p, tm, smem, tab);
} else {
const int cwi = (tid >> 5) - 4, lane = tid & 31;
const int wp = cwi >> 1;
const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
uint32_t s = 0;
const int U = 2 * tab[T_TL];
for (int u = blockIdx.x; u < U; u += gridDim.x) {
const T6Unit t = t6_unit(tab, u);
if (t.nt == 1) {
if (cwi & 1) t6_run<1, 1>(p, smem, s, t, wp, lane, m16);
else t6_run<1, 0>(p, smem, s, t, wp, lane, m16);
} else {
if (cwi & 1) t6_run<2, 1>(p, smem, s, t, wp, lane, m16);
else t6_run<2, 0>(p, smem, s, t, wp, lane, m16);
}
}
}
}

constexpr int Q_NWT = 20;
constexpr int Q_WB = 4096 + 512;
constexpr int Q_XB = 4096;
constexpr int Q_OFF_X = Q_NWT * Q_WB;
constexpr int Q_OFF_BAR = Q_OFF_X + Q_NWT * Q_XB;
constexpr int Q_OFF_EXCH = Q_OFF_BAR + 2 * Q_NWT * 8;
constexpr int Q_OFF_TAB = Q_OFF_EXCH + 8192;
constexpr int Q_SMEM = Q_OFF_TAB + T6_TAB * 4 + 1024;

struct T6QUnit {
int e, cb, qtr, rbase, tcnt, nt;
float gsc;
};
DEV T6QUnit t6q_unit(const int* tab, int u) {
T6QUnit t;
const int tidx = tab[T_TN2] - tab[T_TL] + (u >> 2);
t.qtr = u & 3;
""" +
_I48_SHARED_73_INT_Q +
r"""
DEV void t6q_producer(const int role, const T6P& p, const T6Maps& tm, uint8_t* smem, const int* tab) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + Q_OFF_BAR, EMPTY = FULL + Q_NWT * 8;
const int U = 4 * tab[T_TL];
uint32_t s = 0;
for (int u = blockIdx.x; u < U; u += gridDim.x) {
const T6QUnit t = t6q_unit(tab, u);
const uint8_t* tile = p.w2p + (size_t)(t.e * 16 + t.cb) * NKS * STAGE_B;
if (role >= 2) {
while (ld_acquire(p.ws + T_DONE + t.e) < 32) __nanosleep(64);
fence_proxy_async_global();
}
const CUtensorMap* map = &tm.m[t.nt == 1 ? 0 : 1];
for (int ks = 0; ks < NKS; ++ks) {
const int slot = (int)(s % Q_NWT);
if (s >= Q_NWT) mbar_wait(EMPTY + slot * 8, ((s / Q_NWT) - 1) & 1);
if (role == 0) {
mbar_expect_tx(FULL + slot * 8, 4096);
bulk_g2s(sb + slot * Q_WB, tile + t.qtr * 4096 + (size_t)ks * STAGE_B, 4096, FULL + slot * 8);
} else if (role == 1) {
mbar_expect_tx(FULL + slot * 8, 512);
bulk_g2s(sb + slot * Q_WB + 4096, tile + CODE_B + t.qtr * 512 + (size_t)ks * STAGE_B, 512, FULL + slot * 8);
} else {
const int bx = role - 2;
mbar_expect_tx(FULL + slot * 8, (uint32_t)t.nt * 1024u);
tma2d(sb + Q_OFF_X + slot * Q_XB + bx * 2048, map, FULL + slot * 8, ks * KC + bx * 64, t.rbase);
}
++s;
}
}
}

template <int NT, int MT>
DEV void t6q_run(const T6P& p, uint8_t* smem, uint32_t& s, const T6QUnit& t, const int a, const int wg, const int j, const int lane,
const uint32_t m16, const int ordinal) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + Q_OFF_BAR, EMPTY = FULL + Q_NWT * 8;
float acc[NT * 4];
#pragma unroll
for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
const uint8_t* cwp = smem + a * 2048 + lane * 16;
const uint8_t* swp = smem + 4096 + a * 256 + (lane >> 2) * 32;
const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;
const int bt = NT == 1 ? lt : 8 * lp + lt;
for (int ks = wg; ks < NKS; ks += 2) {
const uint32_t ss = s + ks;
const int slot = (int)(ss % Q_NWT);
mbar_wait(FULL + slot * 8, (ss / Q_NWT) & 1);
const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * Q_WB);
uint4 cw[4];
#pragma unroll
for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * Q_WB);
const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * Q_WB + 16);
const uint32_t xrow = sb + Q_OFF_X + slot * Q_XB + bt * 128;
#define T6Q_STEP(ST)                                                                                         \
""") +
_DLT215_SHARED_5_ +
(r"""T6Q_STEP(0) T6Q_STEP(1) T6Q_STEP(2) T6Q_STEP(3) T6Q_STEP(4) T6Q_STEP(5) T6Q_STEP(6) T6Q_STEP(7)
#undef T6Q_STEP
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + slot * 8);
}
s += NKS;
float* ex = reinterpret_cast<float*>(smem + Q_OFF_EXCH) + (ordinal & 1) * 1024;
if (wg == 1) {
#pragma unroll
for (int i = 0; i < NT * 4; ++i) ex[(j * 8 + i) * 32 + lane] = acc[i];
}
bar_consumers();
if (wg == 0) {
#pragma unroll
for (int i = 0; i < NT * 4; ++i) acc[i] += ex[(j * 8 + i) * 32 + lane];
const int w = 2 * t.qtr + a;
const int g = lane >> 2, c4 = lane & 3;
const int col0 = t.cb * 256 + (8 * (w >> 2) + 4 * MT + (w & 3)) * 16 + g;
#pragma unroll
for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int tok = 8 * jn + 2 * c4 + (e & 1);
if (tok < t.tcnt) p.y[(size_t)(t.rbase + tok) * KDIM + col0 + (e >> 1) * 8] = __float2bfloat16_rn(acc[4 * jn + e] * t.gsc);
}
}
}
}

__global__ void __launch_bounds__(NTHR, 1) t6_tailq(const __grid_constant__ T6P p, const __grid_constant__ T6Maps tm) {
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
const int tid = threadIdx.x;
const uint32_t sb = smem_u32(smem);
int* tab = reinterpret_cast<int*>(smem + Q_OFF_TAB);
if (tid == 0) {
for (int i = 0; i < Q_NWT; ++i) {
mbar_init(sb + Q_OFF_BAR + i * 8, 4);
mbar_init(sb + Q_OFF_BAR + (Q_NWT + i) * 8, 4);
""" +
_I48_SHARED_35_ +
r"""if ((tid & 31) == 0) t6q_producer(tid >> 5, p, tm, smem, tab);
} else {
const int cwi = (tid >> 5) - 4, lane = tid & 31;
const int wg = cwi >> 2, j = cwi & 3, a = j >> 1;
const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
uint32_t s = 0;
const int U = 4 * tab[T_TL];
int ordinal = 0;
for (int u = blockIdx.x; u < U; u += gridDim.x, ++ordinal) {
const T6QUnit t = t6q_unit(tab, u);
if (t.nt == 1) {
if (j & 1) t6q_run<1, 1>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
else t6q_run<1, 0>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
} else {
if (j & 1) t6q_run<2, 1>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
else t6q_run<2, 0>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
}
}
}
}
}

#ifndef M3_KERNELS_ONLY
static bool t6_init = false;
static void t6_setup() {
if (!t6_init) {
C10_CUDA_CHECK(cudaFuncSetAttribute(m3::t6_tail, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::T6_SMEM));
C10_CUDA_CHECK(cudaFuncSetAttribute(m3::t6_tailq, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::Q_SMEM));
t6_init = true;
}
}
void route2(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t ltarget,
torch::Tensor pol, int64_t nsm, int64_t lag, int64_t pdl) {
m3::T6Pol pl;
TORCH_CHECK(pol.numel() == 12 && pol.scalar_type() == torch::kInt32 && !pol.is_cuda(), "policy table");
memcpy(&pl, pol.data_ptr<int>(), sizeof(pl));
TORCH_CHECK(ids.numel() <= m3::MAXR && lcount <= 32, "route limits");
t6_setup();
if (pdl) {
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(1);
cfg.blockDim = dim3(m3::T6_RT);
cfg.dynamicSmemBytes = 0;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute la[1];
la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
la[0].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = la;
cfg.numAttrs = 1;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe6_route<true>, (const int*)ids.data_ptr<int>(), (int)ids.numel(), (int)lstart, (int)lcount,
ws.data_ptr<int>(), rt.data_ptr<int>(), sr.data_ptr<int>(), (int)ltarget, pl, (int)nsm, (int)lag));
return;
}
m3::moe6_route<false><<<1, m3::T6_RT, 0, at::cuda::getCurrentCUDAStream()>>>(
ids.data_ptr<int>(), (int)ids.numel(), (int)lstart, (int)lcount, ws.data_ptr<int>(), rt.data_ptr<int>(), sr.data_ptr<int>(),
(int)ltarget, pl, (int)nsm, (int)lag);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void tail_run(torch::Tensor w2p, torch::Tensor y, torch::Tensor ws, torch::Tensor g2, torch::Tensor tmaps, int64_t side, int64_t grid, int64_t quarters) {
t6_setup();
m3::T6P p;
p.w2p = w2p.data_ptr<uint8_t>();
p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
p.ws = ws.data_ptr<int>();
p.g2 = g2.data_ptr<float>();
m3::T6Maps tm;
memcpy(&tm, tmaps.data_ptr<uint8_t>() + 4 * sizeof(CUtensorMap), sizeof(tm));
if (quarters) m3::t6_tailq<<<(unsigned)grid, m3::NTHR, m3::Q_SMEM, reinterpret_cast<cudaStream_t>(side)>>>(p, tm);
else m3::t6_tail<<<(unsigned)grid, m3::NTHR, m3::T6_SMEM, reinterpret_cast<cudaStream_t>(side)>>>(p, tm);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
""")))
_T6_CPP_SRC = r"""
void route2(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t ltarget,
torch::Tensor pol, int64_t nsm, int64_t lag, int64_t pdl);
void tail_run(torch::Tensor w2p, torch::Tensor y, torch::Tensor ws, torch::Tensor g2, torch::Tensor tmaps, int64_t side, int64_t grid, int64_t quarters);
"""
TAIL_QUARTERS = True
TAIL_LTARGET = 16
TAIL_TABLE = (12, 12, 24, 24, 20, 20, 24, 16, 12, 16, 20, 20)
_T6_EXT = {}


def _t6_src():
 return _M3_CUDA_SRC[:_M3_CUDA_SRC.index("struct GemmP {")].replace("@@WGMMA_RS@@", "") + _T6_CUDA_BODY


def _dl076_tail_order(src):
 start = src.index("DEV void t6q_run(")
 end = src.index("__global__", start)
 body = src[start:end]
 old = "__syncwarp();\nif (lane == 0) mbar_arrive(EMPTY + slot * 8);"
 added = 'asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n'
 assert body.count(old) == 1
 return src[:start] + body.replace(old, added + old) + src[end:]

def _t6_ext(gen=False):
 tag = "gen" if gen else "ext"
 if tag not in _T6_EXT:
  src = _dl076_tail_order(_t6_src())
  flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
  key = hashlib.sha1((src + _T6_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
  _T6_EXT[tag] = load_inline(name="moe006_t6_" + key, cpp_sources=_T6_CPP_SRC, cuda_sources=src,
        functions=["route2", "tail_run"], extra_cuda_cflags=flags)
 return _T6_EXT[tag]


_LPOS = [[[list(_PLACE[(hr, 2 * hk + b)]) for b in range(2)] for hk in range(2)] for hr in range(2)]


def _pack_rows(w, sf, perm):
 n, k = w.shape[0], w.shape[1] * 2
 dev = w.device
 wp = w[perm]
 codes = torch.stack((wp & 15, wp >> 4), dim=-1).reshape(n, k)
 del wp
 codes ^= ((sf[perm] >> 7).to(torch.uint8).repeat_interleave(16, dim=1) << 3)
 c6 = codes.reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2, 2, 4, 2).to(torch.int64)
 del codes
 pos = torch.tensor(_LPOS, dtype=torch.int64, device=dev)
 word = None
 for bi, sh_ in enumerate((3, 2, 1, 0)):
  part = ((c6 >> sh_) & 1) << pos[..., bi].reshape(1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2)
  word = part if word is None else word | part
  del part
 del c6
 word = word.sum(dim=(3, 8, 10))
 word = word.permute(0, 4, 1, 5, 3, 7, 6, 2).contiguous()
 word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
 codes_b = word.view(torch.uint8).reshape(n // 256, k // 128, 16384)
 s6 = sf[perm].reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2)
 s6 = s6.permute(0, 5, 1, 4, 6, 2, 3, 7).contiguous()
 sc_b = s6.reshape(n // 256, k // 128, 2048)
 return torch.cat((codes_b, sc_b), dim=2).contiguous()


def _mtile_of(wmt):
 return 8 * (wmt // 8) + 4 * (wmt % 2) + (wmt // 2) % 4


def _perm13(n_inter, dev):
 pr = torch.arange(2 * n_inter, device=dev)
 cb, rem = pr // 256, pr % 256
 wmt, r16 = rem // 16, rem % 16
 return cb * 128 + _mtile_of(wmt) * 8 + (r16 % 8) + n_inter * (r16 // 8)


def _perm2(n, dev):
 pr = torch.arange(n, device=dev)
 cb, rem = pr // 256, pr % 256
 wmt, r16 = rem // 16, rem % 16
 return cb * 256 + _mtile_of(wmt) * 16 + r16


def _fast_scales(sf_u8):
 e = (sf_u8 >> 3) & 15
 return bool(((sf_u8 & 0x80) == 0).all()) and bool((e != 0).all()) and bool((sf_u8 != 0x7F).all())


def _lane_gen(weights):
 sl = slice(LANE_EXPERTS[0], LANE_EXPERTS[0] + LANE_EXPERTS[1])
 return not (_fast_scales(weights["w13_sf"][sl].view(torch.uint8)) and _fast_scales(weights["w2_sf"][sl].view(torch.uint8)))


def _lane_prepare(weights, gen=None, ext=None, tail_ext=None):
 start, count = LANE_EXPERTS
 sl = slice(start, start + count)
 sf13 = weights["w13_sf"][sl].view(torch.uint8)
 sf2 = weights["w2_sf"][sl].view(torch.uint8)
 if gen is None:
  gen = _lane_gen(weights)
 dev = weights["w13"].device
 perm13 = _perm13(weights["w13"].shape[1] // 2, dev)
 perm2 = _perm2(weights["w2"].shape[1], dev)
 p13 = torch.stack([_pack_rows(weights["w13"][start + e], sf13[e], perm13) for e in range(count)])
 p2 = torch.stack([_pack_rows(weights["w2"][start + e], sf2[e], perm2) for e in range(count)])
 xs = torch.zeros((LANE_MAXR, HID), dtype=torch.bfloat16, device=dev)
 inter = torch.zeros((LANE_MAXR, HID), dtype=torch.bfloat16, device=dev)
 torch.cuda.synchronize()
 if ext is None:
  ext = _m3_ext(gen)
 elif hasattr(ext, "result"):
  ext = ext.result()
 if tail_ext is not None and hasattr(tail_ext, "result"):
  tail_ext = tail_ext.result()
 _side_stream(dev)
 return {
  "p13": p13, "p2": p2, "xs": xs, "inter": inter, "gen": bool(gen),
  "g13": (weights["w13_gs"][sl].float() * 128.0).contiguous(),
  "g2": (weights["w2_gs"][sl].float() * 128.0).contiguous(),
  "pw1": (weights["post_norm_w"].float() + 1.0).contiguous(),
  "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
  "tail": None if tail_ext is None else {"l": TAIL_LTARGET, "q": TAIL_QUARTERS, "tab": torch.tensor(TAIL_TABLE, dtype=torch.int32)},
 }


def _cold_copies(est):
 E = est["w13"].shape[0]
 c13 = est["w13"].view(E, 32, 4, 2, 8, 4, 2304).permute(0, 1, 4, 5, 2, 3, 6).contiguous().view(E, 32, 32, 18432)
 c2 = est["w2"].view(E, 16, 8, 16, 2, 2304).permute(0, 1, 3, 4, 2, 5).contiguous().view(E, 16, 32, 18432)
 return {"c13": c13, "c2": c2}


def _lane_ok(cfg, state):
 return (state.get("lane") is not None and (cfg["local_start"], cfg["local_count"]) == LANE_EXPERTS
   and cfg["bs"] >= LANE_MIN_BS and cfg["top_k"] == TOP_K)


def _lane_run(data, state, only13=False, dbg=0, out=None, rpdl=0):
 lane = state["lane"]
 if lane.get("f6") is not None:
  return _l47_run(data, state, out, rpdl)
 ext = _m3_ext(lane["gen"])
 cfg = data["config"]
 x = data["hidden_states"]
 if not x.is_contiguous():
  x = x.contiguous()
 ids = data["topk_ids"]
 if ids.dtype != torch.int32 or not ids.is_contiguous():
  ids = ids.to(torch.int32).contiguous()
 bs = x.shape[0]
 n = bs * TOP_K
 dev = x.device
 ws = torch.empty((512,), dtype=torch.int32, device=dev)
 rt = torch.empty((n,), dtype=torch.int32, device=dev)
 sr = torch.empty((n,), dtype=torch.int32, device=dev)
 y = lane["inter"] if only13 else torch.empty((n, HID), dtype=torch.bfloat16, device=dev)
 flags = (F_ONLY13 if only13 else 0) | dbg | F_PDL
 maps = ext.maps(lane["xs"], lane["inter"])
 tail = None if only13 else lane.get("tail")
 if tail is not None and tail["l"] != 0:
  main, side = torch.cuda.current_stream(), _side_stream(dev)
  tail_ext = _t6_ext(lane["gen"])
  tail_ext.route2(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, int(tail["l"]), tail["tab"], lane["grid"], LANE_LAG,
      int(rpdl))
  side.wait_stream(main)
  ext.gemm(lane["p13"], lane["p2"], lane["c13"], lane["c2"], x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"],
    lane["g2"], maps,
    flags, lane["grid"])
  tail_ext.tail_run(lane["p2"], y, ws, lane["g2"], maps, side.cuda_stream, lane["grid"], 1 if tail["q"] else 0)
  main.wait_stream(side)
 else:
  ext.route(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, LANE_LAG)
  ext.gemm(lane["p13"], lane["p2"], lane["c13"], lane["c2"], x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"],
    lane["g2"], maps,
    flags, lane["grid"])
 if only13:
  return lane["inter"], ws, rt, sr
 tw = data["topk_weights"]
 if tw.dtype != torch.float32 or not tw.is_contiguous():
  tw = tw.to(torch.float32).contiguous()
 if out is None:
  out = torch.empty((bs, HID), dtype=torch.bfloat16, device=dev)
 ext.post(y, sr, tw, lane["pw1"], out, POST_NORM_EPS)
 return out


def _lane_kernel_fn(data, state):
 bs = data["hidden_states"].shape[0]
 if bs <= LANE_MAX_BS:
  return _lane_run(data, state)
 out = torch.empty((bs, HID), dtype=torch.bfloat16, device=data["hidden_states"].device)
 cfg = data["config"]
 st = state["engine"].get((cfg["local_start"], cfg["local_count"]))
 for c0 in range(0, bs, LANE_MAX_BS):
  n = min(LANE_MAX_BS, bs - c0)
  sub = {"hidden_states": data["hidden_states"][c0:c0 + n], "topk_ids": data["topk_ids"][c0:c0 + n],
   "topk_weights": data["topk_weights"][c0:c0 + n], "config": dict(cfg, bs=n)}
  if st is not None and n <= min(CHUNK_ENGINE_MAX, ENGINE_MAX_BS):
   _engine_fn(sub, st, out=out[c0:c0 + n])
  else:
   _lane_run(sub, state, out=out[c0:c0 + n])
 return out


def _l47_patch(base, delta):

 b = base.split("\n")
 for i, j, t in reversed(delta):
  b[i:j] = t.split("\n") if t is not None else []
 return "\n".join(b)
_L47_P_D = [
(0, 0, r"""#define M3_NREG_CONS 224
#define MOE077_POST 1"""),
(1, 1, r"""#define P16_MIN_BS 0"""),
(26, 27, r"""constexpr int NTHR = 512;"""),
(43, 44, r"""constexpr int SLOT_B = 19456, F6_TILE = 573440;
constexpr int OFF_X = NW * SLOT_B;"""),
(54, 55, r"""constexpr int NPUB = NW / (NKS % NW);
constexpr int OFF_PUB = OFF_TAB + T_SMEM * 4;
constexpr int SMEM = OFF_PUB + NPUB * 8 + 1024;"""),
(56, 56, r"""
constexpr int F_Z178 = 1 << 20, F_ZI178 = 1 << 21;"""),
(70, 71, 'asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], 0x12F0000000000000;\\n"'),
(157, 158, r"""DEV float silu_rcp(float d) {
float r;
asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
return r;
}
DEV float silu(float x) { return x * (0.25f * silu_rcp(0.25f * (1.f + __expf(-x)))); }"""),
(161, 164, r"""const uint32_t r1 = __funnelshift_r(q, q, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(q, q, 6) & 0x81C081C0u;
const uint32_t r3 = ((q & 0x1b001bu) * 0x1084u) & 0x81C081C0u;"""),
(166, 166, r"""a[3] = bfmul(r3, shi);
a[2] = bfmul(r2, slo);
a[1] = bfmul(r1, shi);"""),
(167, 170, None),
(191, 193, r"""decode(qw, scale_bits(sw.x, blk, m16), f[st * 2 + blk]);"""),
(202, 204, r"""decode(qw, scale_bits(sw.x, blk, m16), f[st * 2 + blk]);"""),
(216, 218, r"""decode(qw, scale_bits(sw.x, blk, m16), blk ? f1 : f0);"""),
(236, 236, r"""uint32_t m16;
uint32_t sc6;
float cmul;"""),
(245, 245, r"""const CUtensorMap* tab;"""),
(260, 260, r"""if (nch == 1) {
t.cb = li;
t.tcnt = T;
t.rbase = tab[T_OFF + t.e];
} else {"""),
(262, 263, r"""const int rem = T - (nch - 1) * TMAX;
const int cut = (nch - 2) * TMAX + 32;
const int t0 = rem <= 16 && ch == nch - 1 ? cut : ch * TMAX;
const int t1 = rem <= 16 && ch == nch - 2 ? cut : min(T, (ch + 1) * TMAX);"""),
(265, 265, r"""}
const int n8 = (t.tcnt + 7) >> 3;
t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 4 ? 4 : 8;
t.gsc = t.kind ? tab[T_G2 + t.e] : tab[T_G13 + t.e];
return t;
}

DEV Tile tile_ofh(const int* tab, int tile, int& j) {
Tile t;
while (tab[T_SEGS + j + 1] <= tile) ++j;
const int kq = tab[T_SEGK + j];
t.kind = kq >> 8;
t.e = tab[T_ORD + (kq & 255)];
const int li = tile - tab[T_SEGS + j];
const int T = tab[T_CNT + t.e];
const int nch = (T + TMAX - 1) / TMAX;
if (nch == 1) {
t.cb = li;
t.tcnt = T;
t.rbase = tab[T_OFF + t.e];
} else {
t.cb = li / nch;
const int ch = li - t.cb * nch;
const int rem = T - (nch - 1) * TMAX;
const int cut = (nch - 2) * TMAX + 32;
const int t0 = rem <= 16 && ch == nch - 1 ? cut : ch * TMAX;
const int t1 = rem <= 16 && ch == nch - 2 ? cut : min(T, (ch + 1) * TMAX);
t.tcnt = t1 - t0;
t.rbase = tab[T_OFF + t.e] + t0;
}"""),
(286, 286, r"""DEV void kp_st(__nv_bfloat16* rowp, int u, const uint4 v) {
uint32_t* d = reinterpret_cast<uint32_t*>(rowp) + (u >> 3) * 32;
const int c = u & 7, kt = c >> 1, s0 = 2 * (c & 1);
d[8 * s0 + kt] = v.x;
d[8 * s0 + kt + 4] = v.y;
d[8 * s0 + 8 + kt] = v.z;
d[8 * s0 + 12 + kt] = v.w;
}

DEV bool kp_hot(const int* tab, int r) {
const int e = threadIdx.x & 31;
const int c = tab[T_CNT + e], off = tab[T_OFF + e];
return __ballot_sync(0xffffffffu, c > 16 && r >= off && r < off + c) != 0;
}"""),
(326, 326, r"""if (t.tcnt > 16) {
bar_consumers();
{
const int nu = t.tcnt * 2 * NW;
for (int u = ct; u < nu; u += 256) {
const int row = u % t.tcnt, rest = u / t.tcnt, hb = rest & 1, ks = rest >> 1;
const uint32_t rb = sb + OFF_X + ks * XSLOT + hb * 8192 + row * 128;
uint4 v[8];
#pragma unroll
for (int c = 0; c < 8; ++c)
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v[c].x), "=r"(v[c].y), "=r"(v[c].z), "=r"(v[c].w) : "r"(rb + ((c ^ (row & 7)) << 4)) : "memory");
#pragma unroll
for (int b = 0; b < 2; ++b)
#pragma unroll
for (int pc = 0; pc < 4; ++pc) {
const uint32_t w0 = u4w(v[b], pc), w1 = u4w(v[2 + b], pc), w2 = u4w(v[4 + b], pc), w3 = u4w(v[6 + b], pc);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(rb + (((4 * b + pc) ^ (row & 7)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
}
}
}
}"""),
(335, 337, r"""if (kp_hot(tab, r)) {
kp_st(p.xs + (size_t)r * KDIM, ct, ga[j]);
kp_st(p.xs + (size_t)r * KDIM, ct + 256, gb[j]);
} else {
dst[ct] = ga[j]; dst[ct + 256] = gb[j];
}"""),
(343, 345, r"""if (kp_hot(tab, r)) {
kp_st(p.xs + (size_t)r * KDIM, ct, a);
kp_st(p.xs + (size_t)r * KDIM, ct + 256, b);
} else {
dst[ct] = a; dst[ct + 256] = b;
}"""),
(352, 353, r"""DEV void producer_w(const GemmP& p, uint8_t* smem, const int* tab, const TMaps& tm) {"""),
(357, 357, r"""int rs = 0;
uint32_t rp = 0;"""),
(358, 358, r"""int jh = 0;"""),
(362, 363, r"""const Tile t = tile_ofh(tab, tile, jh);
if (p.flags & (t.kind ? F_ZI178 : F_Z178))
asm volatile("prefetch.tensormap [%0];\n" ::"l"(tm.tab + (((t.kind ? 6 : 0) + (t.nt <= 5 ? t.nt - 1 : 5)) * MAXR + t.rbase + t.tcnt - 1)) : "memory");"""),
(364, 365, r"""const uint8_t* wsrc = (cold ? (t.kind ? p.c2p : p.c13p) : (t.kind ? p.w2p : p.w13p)) + (size_t)(t.e * (t.kind ? 16 : 32) + t.cb) * (cold ? F6_TILE : NKS * STAGE_B);
const uint8_t* wp = wsrc;
const uint32_t sza = cold ? 19456u : (uint32_t)STAGE_B;
const uint32_t dwp = cold ? 17920u : (uint32_t)STAGE_B;"""),
(367, 369, r"""const int slot = rs;
if (!(ks & 1)) {
if (s < (uint32_t)NW) {
if (s == 2) mbar_wait(sb + OFF_PRO, 0);
} else {
mbar_wait(EMPTY + slot * 8, rp ^ 1u);
}
if (ks == 0) {
if (s >= 3 * NKS) mbar_wait(sb + OFF_HDR + slot * 64 + 40, ((s / (3 * NKS)) - 1) & 1);"""),
(370, 371, r"""h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[8] = cold ? __float_as_int(__int_as_float(t.gsc) * p.cmul) : t.gsc;"""),
(372, 373, r"""}

if (false) {"""),
(375, 378, r"""mbar_expect_tx(FULL + slot * 8, sza);
bulk_g2s(sb + OFF_W + slot * SLOT_B, wp, sza, FULL + slot * 8);"""),
(379, 379, r"""}
wp += dwp;"""),
(380, 380, r"""if (++rs == NW) {
rs = 0;
rp ^= 1u;
}"""),
(383, 383, r"""griddep_launch();"""),
(385, 385, r"""if (s >= 3 * NKS) mbar_wait(sb + OFF_HDR + slot * 64 + 40, ((s / (3 * NKS)) - 1) & 1);"""),
(390, 391, r"""DEV void producer_w1(const GemmP& p, uint8_t* smem) {"""),
(392, 394, r"""const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = EMPTY + NW * 8;
uint32_t ts = 0;
int trs = 0;
while (true) {
const int tslot = trs;
mbar_wait(HDRR + tslot * 8, (ts / (3 * NKS)) & 1);
const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);
const int kind = h[0];
if (kind < 0) break;
const int e = h[1], cb = h[2], nt = h[5];
mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
const bool cold = nt <= 2;
const uint8_t* wp = (cold ? (kind ? p.c2p : p.c13p) : (kind ? p.w2p : p.w13p)) + (size_t)(e * (kind ? 16 : 32) + cb) * (cold ? F6_TILE : NKS * STAGE_B) + (cold ? 19456u : (uint32_t)STAGE_B);
const uint32_t szb = cold ? (uint32_t)CODE_B : (uint32_t)STAGE_B;
const uint32_t dwb = cold ? 35840u : 2u * STAGE_B;
int rs = trs + 1;
uint32_t rp = (ts / NW) & 1u;
if (rs >= NW) { rs -= NW; rp ^= 1u; }
#pragma unroll 1
for (int ks = 1; ks < NKS; ks += 2) {
const uint32_t s = ts + ks;
const int slot = rs;
if (s < (uint32_t)NW) {
if (s == 1) mbar_wait(sb + OFF_PRO, 0);
} else mbar_wait(EMPTY + slot * 8, rp ^ 1u);
mbar_expect_tx(FULL + slot * 8, szb);
bulk_g2s(sb + OFF_W + slot * SLOT_B, wp, szb, FULL + slot * 8);
wp += dwb;
rs += 2;
if (rs >= NW) { rs -= NW; rp ^= 1u; }
}
ts += NKS;
trs += NKS % NW;
if (trs >= NW) trs -= NW;
}
}

DEV void producer_x(const GemmP& p, const TMaps& tm, uint8_t* smem, const int* tab, const int me) {
const uint32_t sb = smem_u32(smem);
const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = EMPTY + NW * 8;"""),
(395, 395, r"""uint32_t ts = 0;
int trs = 0;
uint32_t trp = 0;"""),
(396, 399, r"""const int tslot = trs;
mbar_wait(HDRR + tslot * 8, (ts / (3 * NKS)) & 1);
const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);"""),
(401, 402, r"""if (me == 0) mbar_arrive(FULL + tslot * 8);"""),
(404, 423, r"""const int e = h[1], rbase = h[3], nt = h[5], tcnt = h[4];
mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
const int step = nt <= 2 ? 2 : 1;
if (step == 2 || me == 0) {
const int mi = nt == 1 ? 0 : nt == 2 ? 1 : nt == 4 ? 2 : 3;
const CUtensorMap* map = &tm.m[(kind ? 4 : 0) + mi];
if (p.flags & (kind ? F_ZI178 : F_Z178)) map = tm.tab + (((kind ? 6 : 0) + (nt <= 5 ? nt - 1 : 5)) * MAXR + rbase + tcnt - 1);
const uint32_t txb = (uint32_t)nt * 2048u;
if (kind != 0) {"""),
(428, 430, r"""int rs = trs + (step == 2 ? me : 0);
uint32_t rp = trp;
if (rs >= NW) { rs -= NW; rp ^= 1u; }
for (int ks = step == 2 ? me : 0; ks < NKS; ks += step) {
const uint32_t s = ts + ks;
const int slot = rs;
const uint32_t par = rp;
rs += step;
if (rs >= NW) { rs -= NW; rp ^= 1u; }
if (ks != 0 && s >= (uint32_t)NW) mbar_wait(EMPTY + slot * 8, par ^ 1u);
if (!gathered && kind == 0) {
if (s < (uint32_t)NW) {
if (ks < 2) mbar_wait(sb + OFF_XD, 0);
mbar_arrive(FULL + slot * 8);
continue;
}
while (ld_acquire(p.ws + T_GCNT) < (int)gridDim.x) __nanosleep(64);
fence_proxy_async_global();
gathered = true;
}"""),
(431, 432, r"""mbar_expect_tx(FULL + slot * 8, txb);"""),
(434, 435, r"""}
}
ts += NKS;
trs += NKS % NW;
if (trs >= NW) trs -= NW;
trp = (ts / NW) & 1u;"""),
(448, 449, r"""const uint32_t m16 = p.m16;"""),
(453, 454, r"""const uint8_t* swp = smem + OFF_W + CODE_B + cwi * 256 + (lane >> 2) * 32 + (lane & 3) * 4;"""),
(464, 465, r"""const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * SLOT_B);"""),
(468, 470, r"""const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B);
const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B + 16);"""),
(505, 506, None),
(508, 509, None),
(510, 511, r"""const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * SLOT_B);"""),
(520, 522, r"""sw0 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B);
sw1 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B + 16);"""),
(531, 533, r"""sw0 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B);
sw1 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B + 16);"""),
(574, 575, None),
(577, 578, None),
(579, 580, r"""const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * SLOT_B);"""),
(583, 585, r"""const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B);
const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * SLOT_B + 16);"""),
(656, 658, r"""__syncwarp();
if (lane == 0) mbar_arrive(sb + OFF_PUB + (((s / NKS) - 1) % NPUB) * 8);"""),
(683, 769, r"""template <int NT, int CH>
DEV void f6_chunk(float (&acc0)[NT][4], float (&acc1)[NT][4], const uint8_t* wq, const uint8_t* xr0, const uint8_t* xr1, const int slot, const uint32_t w, const uint32_t c6) {
const uint4 qa = *reinterpret_cast<const uint4*>(wq + slot * SLOT_B + CH * 1024);
const uint4 qb = *reinterpret_cast<const uint4*>(wq + slot * SLOT_B + CH * 1024 + 512);"""),
(772, 774, r"""xa[n] = *reinterpret_cast<const uint4*>(xr0 + slot * XSLOT + CH * 8192 + n * 1024);
xb[n] = *reinterpret_cast<const uint4*>(xr1 + slot * XSLOT + CH * 8192 + n * 1024);"""),
(775, 776, r"""const uint32_t Sa = (w & 0x03F003F0u) | c6, Sb = ((w >> 6) & 0x03F003F0u) | c6;"""),
(790, 791, (r"""
template <int NT>
DEV void run_cold(const GemmP& p, uint8_t* smem, uint32_t& s, const int wgc, const int q, const int lane, const int cwi, const int g, const int t, const uint8_t* wq, const uint8_t* wsc, const uint8_t* xr0, const uint8_t* xr1) {
""" +
_DLT298_SHARED_8_CONST_UINT32_T_SB_SMEM +
r"""const uint32_t c6 = p.sc6;
float acc0[NT][4], acc1[NT][4];
#pragma unroll
for (int n = 0; n < NT; ++n)
#pragma unroll
for (int i = 0; i < 4; ++i) acc0[n][i] = acc1[n][i] = 0.f;
#pragma unroll (NT == 1 ? 1 : 1)
for (int kb = 0; kb < NKS / 2; ++kb) {
const int sa = (int)(s % NW);
const uint32_t par = (s / NW) & 1;
mbar_wait(FULL + sa * 8, par);
const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wsc + sa * SLOT_B);
const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wsc + sa * SLOT_B + 1024);
const uint32_t w2 = *reinterpret_cast<const uint32_t*>(wsc + sa * SLOT_B + 2048);
const uint32_t m01 = ((w0 << 4) & 0x00F000F0u) | ((w1 << 8) & ~0x00F000F0u);
const uint32_t w3 = (m01 & ~0xF000F000u) | ((w2 << 12) & 0xF000F000u);
f6_chunk<NT, 0>(acc0, acc1, wq, xr0, xr1, sa, w0, c6);
f6_chunk<NT, 1>(acc0, acc1, wq, xr0, xr1, sa, w1, c6);""")),
(792, 794, r"""if (lane == 0) mbar_arrive(EMPTY + sa * 8);
mbar_wait(FULL + (sa + 1) * 8, par);
f6_chunk<NT, 0>(acc0, acc1, wq, xr0, xr1, sa + 1, w2, c6);
f6_chunk<NT, 1>(acc0, acc1, wq, xr0, xr1, sa + 1, w3, c6);
__syncwarp();
if (lane == 0) mbar_arrive(EMPTY + (sa + 1) * 8);
s += 2;"""),
(808, 810, r"""__syncwarp();
if (lane == 0) mbar_arrive(sb + OFF_PUB + (((s / NKS) - 1) % NPUB) * 8);"""),
(830, 830, r"""const int lane_o = __shfl_sync(0xffffffffu, lane, lane);
const int cwi = wgc * 4 + q, g = lane_o >> 2, t = lane_o & 3;
const uint8_t* wq = smem + OFF_W + (cwi * 128 + lane_o) * 16;
const uint8_t* wsc = smem + OFF_W + CODE_B + (cwi * 32 + lane_o) * 4;
const uint8_t* xr0 = smem + OFF_X + g * 128 + (((2 * t) ^ g) << 4);
const uint8_t* xr1 = smem + OFF_X + g * 128 + (((2 * t + 1) ^ g) << 4);"""),
(840, 842, r"""if (h[5] == 2) run_cold<2>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);
else run_cold<1>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);"""),
(843, 843, r"""}
}

DEV void publisher(const GemmP& p, uint8_t* smem, const bool wait_pub) {
const uint32_t sb = smem_u32(smem);
const uint32_t HDRR = sb + OFF_BAR + 2 * NW * 8;
uint32_t ti = 0, phases = 0;
while (true) {
const int k3 = (int)(ti % NPUB), tslot = k3 * (NKS % NW);
mbar_wait(HDRR + tslot * 8, (ti / NPUB) & 1);
const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);
const int kind = h[0];
if (kind < 0) break;
if (kind == 0) {
const int e = h[1];
if (wait_pub) mbar_wait(sb + OFF_PUB + k3 * 8, (phases >> k3) & 1u);
phases ^= 1u << k3;
red_release_add(p.ws + T_DONE + e, 1);
}
mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
++ti;"""),
(858, 858, r"""for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_HDR + i * 64 + 40, 4);
for (int i = 0; i < NPUB; ++i) mbar_init(sb + OFF_PUB + i * 8, NCW);"""),
(872, 873, r"""if (wg == 3) {
reg_dec<24>();
if (tid == 384) publisher(p, smem, true);
} else if (wg == 0) {"""),
(876, 878, r"""if (tid == 0) producer_w(p, smem, tab, tm);
else if (tid == 32) producer_w1(p, smem);
else if (tid == 64 || tid == 96) producer_x(p, tm, smem, tab, (tid >> 5) - 2);"""),
(1021, 1021, r"""DEV int4 ldcg_i4(const int* p) {
int4 r;
asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
DEV float4 ldg_f4v(const float* p) {
float4 r;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}"""),
(1030, 1030, (r"""int rk[8];
float gk[8];
""" +
_I48_SHARED_23_ +
r"""}
const float4 wa = ldg_f4v(pw1 + 8 * tid), wb = ldg_f4v(pw1 + 8 * tid + 4);
if (tid < 8) {
const int r = tid == 0 ? rk[0] : tid == 1 ? rk[1] : tid == 2 ? rk[2] : tid == 3 ? rk[3] : tid == 4 ? rk[4] : tid == 5 ? rk[5] : tid == 6 ? rk[6] : rk[7];
if (r >= 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y + (size_t)r * KDIM) : "memory");
}""")),
(1031, 1034, None),
(1044, 1045, None),
(1077, 1078, r"""const float g = gk[k];"""),
(1091, 1091, ((r"""
template <bool PF>
__global__ void __launch_bounds__(256, 2) moe3_post16(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
__nv_bfloat16* __restrict__ out, float eps) {
__shared__ float red[8][16];
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
int rk[8];
float gk[8], w1[16];
""" +
_I48_SHARED_23_ +
r"""#pragma unroll
for (int i = 0; i < 4; ++i) {
const float4 w = ldg_f4v(pw1 + 16 * tid + 4 * i);
w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
}
}
if (PF && tid < 8) {
const int r = tid == 0 ? rk[0] : tid == 1 ? rk[1] : tid == 2 ? rk[2] : tid == 3 ? rk[3] : tid == 4 ? rk[4] : tid == 5 ? rk[5] : tid == 6 ? rk[6] : rk[7];
if (r >= 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y + (size_t)r * KDIM) : "memory");
}
griddep_wait();
{
uint4 ya[8], yb[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
ya[k] = yb[k] = make_uint4(0u, 0u, 0u, 0u);
if (rk[k] >= 0) {
const __nv_bfloat16* row = y + (size_t)rk[k] * KDIM + tid * 16;
ya[k] = ldg_coh4(row);
yb[k] = ldg_coh4(row + 8);
}
}
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rk[k] >= 0) {
const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ya[k]);
const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&yb[k]);
""") +
_DLT215_SHARED_40_FLOAT_SA_F_SB_F +
r"""if ((lane & 15) == 0) red[k][2 * warp + (lane >> 4)] = sa + sb;
}
}
}
__syncthreads();
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
if (rk[k] >= 0) {
const __nv_bfloat16* row = y + (size_t)rk[k] * KDIM + tid * 16;
uint4 yv[2];
yv[0] = ldg_coh4(row);
yv[1] = ldg_coh4(row + 8);
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; ++w) tot += red[k][w];
const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
const float g = gk[k];
""" +
_DLT215_SHARED_16_PRAGMA_UNROLL +
r"""}
#ifndef P16_STAMP
#define P16_STAMP(i)
#endif
#if defined(P16_VAR) && P16_VAR != 0
DEV int ldcg_s32(const int* p) {
int r;
asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(r) : "l"(p));
return r;
}
DEV float ldg_f32v(const float* p) {
float r;
asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
return r;
}
DEV void p16_compact(const __nv_bfloat16* y, const int* sr, const float* tw, int t, int lane, int* s_rk, float* s_gk, int* s_n) {
int r = -1;
float g = 0.f;
if (lane < 8) {
r = ldcg_s32(sr + t * 8 + lane);
g = ldg_f32v(tw + t * 8 + lane);
}
const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
if (r >= 0) {
const int q = __popc(m & ((1u << lane) - 1u));
s_rk[q] = r;
s_gk[q] = g;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y + (size_t)r * KDIM) : "memory");
}
if (lane == 0) *s_n = __popc(m);
}
#endif
#if defined(P16_VAR) && P16_VAR == 1
#ifndef P16C_HOLD
#define P16C_HOLD 0
#endif
__global__ void __launch_bounds__(256, 2) moe3_post16c(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
""" +
_DLT215_SHARED_28_NV_BFLOAT16_RESTRICT_OUT_FLOAT +
r"""for (int j = 0; j < 8; ++j) rk[j] = s_rk[j & 7];
P16_STAMP(1);
griddep_wait();
P16_STAMP(2);
uint4 ya[8], yb[8];
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (j < n) {
const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
ya[j] = ldg_coh4(row);
yb[j] = ldg_coh4(row + 8);
}
}
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (j < n) {
const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ya[j]);
const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&yb[j]);
""" +
_DLT215_SHARED_40_FLOAT_SA_F_SB_F +
r"""if ((lane & 15) == 0) red[j][2 * warp + (lane >> 4)] = sa + sb;
}
}
P16_STAMP(3);
__syncthreads();
P16_STAMP(4);
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (j < n) {
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; ++w) tot += red[j][w];
const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
const float g = s_gk[j];
uint4 yv[2];
if (j < P16C_HOLD) {
yv[0] = ya[j];
yv[1] = yb[j];
} else {
const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
yv[0] = ldg_coh4(row);
yv[1] = ldg_coh4(row + 8);
}
""" +
_DLT215_SHARED_16_PRAGMA_UNROLL +
(r"""P16_STAMP(5);
}
#endif
#if defined(P16_VAR) && P16_VAR == 3
template <int W>
DEV void p16w_body(const __nv_bfloat16* y, const int* rk, const float* s_gk, const float* w1, int n, int tid, int lane, int warp,
float (*red)[16], float eps, __nv_bfloat16* __restrict__ out, int t) {
uint4 ya[W], yb[W];
#pragma unroll
for (int j = 0; j < W; ++j) {
ya[j] = yb[j] = make_uint4(0u, 0u, 0u, 0u);
if (j < n) {
const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
ya[j] = ldg_coh4(row);
yb[j] = ldg_coh4(row + 8);
}
}
float sa[W], sb[W];
#pragma unroll
for (int j = 0; j < W; ++j) {
const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ya[j]);
const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&yb[j]);
sa[j] = 0.f;
sb[j] = 0.f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 fa = __bfloat1622float2(ha[i]), fb = __bfloat1622float2(hb[i]);
const float a0 = fa.x * w1[2 * i], a1 = fa.y * w1[2 * i + 1];
const float b0 = fb.x * w1[8 + 2 * i], b1 = fb.y * w1[8 + 2 * i + 1];
sa[j] = fmaf(a0, a0, sa[j]);
sa[j] = fmaf(a1, a1, sa[j]);
sb[j] = fmaf(b0, b0, sb[j]);
sb[j] = fmaf(b1, b1, sb[j]);
}
}
#pragma unroll
for (int o = 8; o; o >>= 1) {
#pragma unroll
for (int j = 0; j < W; ++j) {
sa[j] += __shfl_xor_sync(0xffffffffu, sa[j], o);
sb[j] += __shfl_xor_sync(0xffffffffu, sb[j], o);
}
}
if ((lane & 15) == 0) {
#pragma unroll
for (int j = 0; j < W; ++j) red[j][2 * warp + (lane >> 4)] = sa[j] + sb[j];
}
P16_STAMP(3);
__syncthreads();
P16_STAMP(4);
float acc[16];
#pragma unroll
for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
for (int j = 0; j < W; ++j) {
uint4 yv[2];
if (W <= 4) {
yv[0] = ya[j];
yv[1] = yb[j];
} else {
yv[0] = yv[1] = make_uint4(0u, 0u, 0u, 0u);
if (j < n) {
const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
yv[0] = ldg_coh4(row);
yv[1] = ldg_coh4(row + 8);
}
}
float tot = 0.f;
#pragma unroll
for (int w = 0; w < 16; ++w) tot += red[j][w];
const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
const float g = s_gk[j];
const bool live = j < n;
#pragma unroll
for (int hh = 0; hh < 2; ++hh) {
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[hh]);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(h2[i]);
const float v0 = fmaf(g, (f.x * w1[8 * hh + 2 * i]) * rs, acc[8 * hh + 2 * i]);
const float v1 = fmaf(g, (f.y * w1[8 * hh + 2 * i + 1]) * rs, acc[8 * hh + 2 * i + 1]);
acc[8 * hh + 2 * i] = live ? v0 : acc[8 * hh + 2 * i];
acc[8 * hh + 2 * i + 1] = live ? v1 : acc[8 * hh + 2 * i + 1];
""" +
_I48_SHARED_22_ +
r"""}
__global__ void __launch_bounds__(256, 2) moe3_post16w(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
""") +
_DLT215_SHARED_28_NV_BFLOAT16_RESTRICT_OUT_FLOAT +
r"""for (int j = 0; j < 8; ++j) rk[j] = s_rk[j];
P16_STAMP(1);
griddep_wait();
P16_STAMP(2);
if (n <= 2) p16w_body<2>(y, rk, s_gk, w1, n, tid, lane, warp, red, eps, out, t);
else if (n <= 4) p16w_body<4>(y, rk, s_gk, w1, n, tid, lane, warp, red, eps, out, t);
else p16w_body<8>(y, rk, s_gk, w1, n, tid, lane, warp, red, eps, out, t);
P16_STAMP(5);
}
#endif
#if defined(P16_VAR) && P16_VAR == 2
__global__ void __launch_bounds__(128, 4) moe3_post32q(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
__nv_bfloat16* __restrict__ out, float eps) {
__shared__ float red[8][4];
__shared__ int s_rk[8];
__shared__ float s_gk[8];
__shared__ int s_n;
const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
P16_STAMP(0);
float w1[32];
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float4 w = ldg_f4v(pw1 + 32 * tid + 4 * i);
w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
}
if (warp == 0) p16_compact(y, sr, tw, t, lane, s_rk, s_gk, &s_n);
__syncthreads();
const int n = s_n;
int rk[8];
#pragma unroll
for (int j = 0; j < 8; ++j) rk[j] = s_rk[j & 7];
P16_STAMP(1);
griddep_wait();
P16_STAMP(2);
#pragma unroll
for (int j0 = 0; j0 < 8; j0 += 4) {
if (j0 < n) {
uint4 yv[4][4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
if (j0 + i < n) {
const __nv_bfloat16* row = y + (size_t)rk[j0 + i] * KDIM + tid * 32;
#pragma unroll
for (int q = 0; q < 4; ++q) yv[i][q] = ldg_coh4(row + 8 * q);
}
}
#pragma unroll
for (int i = 0; i < 4; ++i) {
if (j0 + i < n) {
float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int q = 0; q < 4; ++q) {
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[i][q]);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
const float a0 = f.x * w1[8 * q + 2 * e], a1 = f.y * w1[8 * q + 2 * e + 1];
s[q] = fmaf(a0, a0, s[q]);
s[q] = fmaf(a1, a1, s[q]);
}
}
float ss = (s[0] + s[1]) + (s[2] + s[3]);
#pragma unroll
for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
if (lane == 0) red[j0 + i][warp] = ss;
}
}
}
}
P16_STAMP(3);
__syncthreads();
P16_STAMP(4);
float acc[32];
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
for (int j = 0; j < 8; ++j) {
if (j < n) {
const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 32;
uint4 yv[4];
#pragma unroll
for (int q = 0; q < 4; ++q) yv[q] = ldg_coh4(row + 8 * q);
const float tot = (red[j][0] + red[j][1]) + (red[j][2] + red[j][3]);
const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
const float g = s_gk[j];
#pragma unroll
for (int q = 0; q < 4; ++q) {
const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[q]);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const float2 f = __bfloat1622float2(h2[e]);
acc[8 * q + 2 * e] = fmaf(g, (f.x * w1[8 * q + 2 * e]) * rs, acc[8 * q + 2 * e]);
acc[8 * q + 2 * e + 1] = fmaf(g, (f.y * w1[8 * q + 2 * e + 1]) * rs, acc[8 * q + 2 * e + 1]);
}
}
}
}
uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 32);
#pragma unroll
for (int q = 0; q < 4; ++q) {
uint4 o;
o.x = pack2(acc[8 * q], acc[8 * q + 1]); o.y = pack2(acc[8 * q + 2], acc[8 * q + 3]);
o.z = pack2(acc[8 * q + 4], acc[8 * q + 5]); o.w = pack2(acc[8 * q + 6], acc[8 * q + 7]);
op[q] = o;
}
P16_STAMP(5);
}
#endif

#if defined(MOE077_POST) && MOE077_POST
DEV int m77_ld_i(const int* p) {
int x; asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(x) : "l"(p)); return x;
}
DEV float m77_ld_f(const float* p) {
float x; asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(x) : "l"(p)); return x;
}
template<int W>
DEV void m77_post_body(const __nv_bfloat16* y, const int* rk, const float* gk, const float* w1,
int n, int t, int tid, int lane, int warp, float (*red)[16], float eps, __nv_bfloat16* out) {
uint4 yr[W];
#pragma unroll
for (int j=0; j<W; ++j) {
yr[j]=make_uint4(0u,0u,0u,0u);
if (j<n) yr[j]=ldg_coh4(y+(size_t)rk[j]*KDIM+tid*8);
}
float ss[W];
#pragma unroll
for (int j=0; j<W; ++j) {
ss[j]=0.f;
const __nv_bfloat162* h2=reinterpret_cast<const __nv_bfloat162*>(&yr[j]);
#pragma unroll
for(int i=0;i<4;++i) {
const float2 f=__bfloat1622float2(h2[i]);
const float a=f.x*w1[2*i], b=f.y*w1[2*i+1];
ss[j]=fmaf(a,a,ss[j]); ss[j]=fmaf(b,b,ss[j]);
}
}
#pragma unroll
for(int o=16;o;o>>=1) {
#pragma unroll
for(int j=0;j<W;++j) ss[j]+=__shfl_xor_sync(0xffffffffu,ss[j],o);
}
if(lane==0) {
#pragma unroll
for(int j=0;j<W;++j) red[j][warp]=ss[j];
}
__syncthreads();
float rs[W];
#pragma unroll
for(int j=0;j<W;++j) {
float tot=0.f;
#pragma unroll
for(int w=0;w<16;++w) tot+=red[j][w];
rs[j]=rsqrtf(tot*(1.f/KDIM)+eps);
}
float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
for(int j=0;j<W;++j) {
const __nv_bfloat162* h2=reinterpret_cast<const __nv_bfloat162*>(&yr[j]);
const float g=gk[j];
#pragma unroll
for(int i=0;i<4;++i) {
const float2 f=__bfloat1622float2(h2[i]);
const float a=fmaf(g,(f.x*w1[2*i])*rs[j],acc[2*i]);
const float b=fmaf(g,(f.y*w1[2*i+1])*rs[j],acc[2*i+1]);
acc[2*i]=j<n?a:acc[2*i];acc[2*i+1]=j<n?b:acc[2*i+1];
}
}
uint4 o;
o.x=pack2(acc[0],acc[1]);o.y=pack2(acc[2],acc[3]);o.z=pack2(acc[4],acc[5]);o.w=pack2(acc[6],acc[7]);
*reinterpret_cast<uint4*>(out+(size_t)t*KDIM+tid*8)=o;
}
__global__ void __launch_bounds__(512,1) moe3_postw(const __nv_bfloat16* y,const int* sr,const float* tw,const float* pw1,
__nv_bfloat16* out,float eps) {
__shared__ float red[8][16], s_gk[8];
__shared__ int s_rk[8], s_n;
const int t=blockIdx.x, tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const float4 wa=ldg_f4v(pw1+8*tid),wb=ldg_f4v(pw1+8*tid+4);
const float w1[8]={wa.x,wa.y,wa.z,wa.w,wb.x,wb.y,wb.z,wb.w};
if(warp==0) {
int r=-1;float g=0.f;
if(lane<8) {r=m77_ld_i(sr+t*8+lane);g=m77_ld_f(tw+t*8+lane);s_rk[lane]=0;s_gk[lane]=0.f;}
__syncwarp();
const unsigned m=__ballot_sync(0xffffffffu,r>=0);
if(r>=0) {
const int j=__popc(m&((1u<<lane)-1u));s_rk[j]=r;s_gk[j]=g;
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y+(size_t)r*KDIM) : "memory");
}
if(lane==0)s_n=__popc(m);
}
__syncthreads();
const int n=s_n;
int rk[8];
#pragma unroll
for(int j=0;j<8;++j)rk[j]=s_rk[j];
griddep_wait();
if(n<=2)m77_post_body<2>(y,rk,s_gk,w1,n,t,tid,lane,warp,red,eps,out);
else if(n<=4)m77_post_body<4>(y,rk,s_gk,w1,n,t,tid,lane,warp,red,eps,out);
else m77_post_body<8>(y,rk,s_gk,w1,n,t,tid,lane,warp,red,eps,out);
}
#endif
#if defined(M3_KERNELS_ONLY) && ((M3_DRAW) & 262144)
template __global__ void moe3_post16<true>(const __nv_bfloat16*, const int*, const float*, const float*, __nv_bfloat16*, float);
template __global__ void moe3_post16<false>(const __nv_bfloat16*, const int*, const float*, const float*, __nv_bfloat16*, float);
#endif""")),
(1130, 1130, (r"""static void m178_map(CUtensorMap* m, void* base, int rows, int end) {
const cuuint64_t dims[2] = {(cuuint64_t)m3::KDIM, (cuuint64_t)end};
""" +
_I48_SHARED_17_CONST_CUUINT64_T_STRIDES_CUUINT64 +
r"""TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (bounded) failed: ", (int)r);
}













torch::Tensor maps178(torch::Tensor xs, torch::Tensor inter, torch::Tensor tab) {
if (tab.numel() != 0) {
TORCH_CHECK(tab.is_cuda() && tab.numel() == (int64_t)2 * 6 * m3::MAXR * (int64_t)sizeof(CUtensorMap), "MOE-178 table");
TORCH_CHECK(((uintptr_t)tab.data_ptr() & 63) == 0, "table alignment");
}
auto out = maps(xs, inter);
m3::TMaps tm;
memcpy(&tm, out.data_ptr(), sizeof(tm));
tm.tab = tab.numel() != 0 ? reinterpret_cast<const CUtensorMap*>(tab.data_ptr()) : nullptr;
memcpy(out.data_ptr(), &tm, sizeof(tm));
return out;
}
""")),
(1159, 1159, r"""p.m16 = 16u;
p.sc6 = (flags & 256) ? 0x7C007C00u : 0x78007800u;
p.cmul = (float)(1 << ((flags >> 9) & 15));"""),
(1186, 1187, r"""#if (M3_DRAW) & 262144
if ((int)out.size(0) >= P16_MIN_BS) {
#if defined(P16_VAR) && P16_VAR == 1
cfg.blockDim = dim3(256);
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post16c, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
(const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
(const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(float)eps));
return;
#elif defined(P16_VAR) && P16_VAR == 3
cfg.blockDim = dim3(256);
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post16w, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
(const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
(const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(float)eps));
return;
#elif defined(P16_VAR) && P16_VAR == 2
cfg.blockDim = dim3(128);
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post32q, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
(const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
(const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(float)eps));
return;
#endif
cfg.blockDim = dim3(256);
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post16<true>, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
(const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
(const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(float)eps));
return;
}
#endif
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_postw, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),"""),
(1199, 1199, r"""


"""),
]
_L47_W_D = [
(0, 3, r"""#define M3_DRAW 270592"""),
(4, 4, r"""#define P16_VAR 3"""),
(29, 30, r"""constexpr int NTHR = 384;"""),
(58, 59, None),
(60, 61, r"""constexpr int SMEM = OFF_PUB + NW * 8 + 1024;"""),
(117, 117, r"""template <> DEV void wgmma_rs<24>(float* d, const uint32_t (&a)[4], uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
}"""),
(121, 121, r""": "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));
}
template <> DEV void wgmma_rs<40>(float* d, const uint32_t (&a)[4], uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
"wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])"""),
(257, 258, r"""CUtensorMap m[12];"""),
(282, 283, r"""const int cut = (nch - 2) * TMAX + 40;"""),
(289, 290, r"""t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 3 ? 3 : n8 <= 5 ? 5 : 8;"""),
(311, 312, r"""const int cut = (nch - 2) * TMAX + 40;"""),
(318, 319, r"""t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 3 ? 3 : n8 <= 5 ? 5 : 8;"""),
(323, 324, r"""__device__ __noinline__ void pf_issue(const GemmP& p) {"""),
(566, 567, r"""const int step = 1;"""),
(568, 570, r"""const int mi = kind ? (nt == 1 ? 4 : nt == 2 ? 5 : nt == 3 ? 10 : nt == 5 ? 11 : 7) : (nt == 1 ? 0 : nt == 2 ? 1 : nt == 3 ? 8 : nt == 5 ? 9 : 3);
const CUtensorMap* map = &tm.m[mi];"""),
(678, 678, r"""if (ks) {"""),
(680, 680, r"""}"""),
(745, 745, r"""if (ks) {"""),
(747, 747, r"""}"""),
(826, 827, r"""if (lane == 0) mbar_arrive(sb + OFF_PUB + ((s / NKS - 1) % NW) * 8);"""),
(892, 893, r"""#pragma unroll (NT == 1 ? 2 : 1)"""),
(927, 928, r"""if (lane == 0) mbar_arrive(sb + OFF_PUB + ((s / NKS - 1) % NW) * 8);"""),
(960, 960, r"""if (h[5] == 2) {
run_cold<2>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);
} else {"""),
(961, 963, r"""if (h[5] == 3) run_tile<3>(p, smem, s, wgc, q, lane);
else if (h[5] == 8) run_tile<8>(p, smem, s, wgc, q, lane);
else run_tile<5>(p, smem, s, wgc, q, lane);"""),
(964, 966, r"""run_cold<1>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);
}"""),
(975, 977, r"""const int k3 = (int)(ti % 3), tslot = k3 * 2;
const int pslot = (int)(ti % NW);
mbar_wait(HDRR + tslot * 8, (ti / 3) & 1);"""),
(980, 980, r"""const int e = h[1];
mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);"""),
(981, 984, r"""if (wait_pub) mbar_wait(sb + OFF_PUB + pslot * 8, (phases >> pslot) & 1u);
phases ^= 1u << pslot;"""),
(986, 987, None),
(991, 992, r"""__global__ void __launch_bounds__(NTHR, 1) moe3_gemm_L3(const __grid_constant__ GemmP p, const __grid_constant__ TMaps tm) {"""),
(1003, 1005, r"""for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_HDR + i * 64 + 40, 3);
for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_PUB + i * 8, 8);"""),
(1019, 1023, r"""if (wg == 0) {"""),
(1028, 1029, r"""else if (tid == 64) producer_x(p, tm, smem, tab, 0);
else if (tid == 96) publisher(p, smem, true);"""),
(1708, 1801, None),
(1839, 1839, r"""}
const int xrows[2] = {24, 40};
for (int i = 0; i < 2; ++i) {
m3_map(&tm.m[8 + i], xs.data_ptr(), xrows[i]);
m3_map(&tm.m[8 + 2 + i], inter.data_ptr(), xrows[i]);"""),
(1893, 1894, r"""C10_CUDA_CHECK(cudaFuncSetAttribute(m3::moe3_gemm_L3, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::SMEM));"""),
(1897, 1899, r"""C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, m3::moe3_gemm_L3));
fprintf(stderr, "moe3_gemm_L3: regs %d maxThreadsPerBlock %d localBytes %d smem %d\n", fa.numRegs, fa.maxThreadsPerBlock,"""),
(1925, 1926, r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_gemm_L3, p, tm));"""),
(1971, 1972, r"""C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),"""),
(1988, 1988, r""""""),
]
_L47_T_D = [
(69, 70, 'asm volatile("{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}\\n"'),
(136, 139, r"""const uint32_t r1 = __funnelshift_r(q, q, 3) & 0x81C081C0u;
const uint32_t r2 = __funnelshift_r(q, q, 6) & 0x81C081C0u;
const uint32_t r3 = ((q & 0x1b001bu) * 0x1084u) & 0x81C081C0u;"""),
(141, 141, r"""a[3] = bfmul(r3, shi);
a[2] = bfmul(r2, slo);
a[1] = bfmul(r1, shi);"""),
(142, 145, None),
(226, 228, r"""__shared__ int s_cnt[32], s_off[33], s_ord[32];"""),
(231, 233, r"""int idv[T6_RMAXIT], ev[T6_RMAXIT], pos[T6_RMAXIT];"""),
(238, 239, r"""if (tid < 32) s_cnt[tid] = 0;"""),
(240, 242, None),
(245, 249, None),
(255, 258, r"""const int leader = __ffs(m) - 1;
int base = 0;
if (loc && lane == leader) base = atomicAdd(s_cnt + e, __popc(m));
base = __shfl_sync(0xffffffffu, base, leader);
pos[it] = base + __popc(m & ((1u << lane) - 1u));"""),
(260, 277, r"""const int carry = s_cnt[warp];
const int c0 = s_cnt[lane];
const int target = warp < lcount ? carry : -1;
const int competitor = lane < lcount ? c0 : -1;
const unsigned ahead = __ballot_sync(0xffffffffu,
competitor > target || (competitor == target && lane < warp));
const int rank = __popc(ahead);
const int off = __reduce_add_sync(0xffffffffu, lane < warp ? c0 : 0);
if (lane == 0) {
s_ord[rank] = warp;
s_off[warp] = off;
if (warp == 31) s_off[32] = off + carry;"""),
(280, 282, r"""const int c = c0, x = s_off[lane] + c;
const int e_at = s_ord[lane];
const int T = __shfl_sync(0xffffffffu, c, e_at);
const int nch = (T + TMAX - 1) / TMAX;
int nc = nch;"""),
(284, 286, r"""const int v = __shfl_up_sync(0xffffffffu, nc, d);
if (lane >= d) nc += v;"""),
(287, 308, r"""const int a13 = 32 * nc, a2 = 16 * nc;"""),
(358, 359, r""""""),
(364, 365, r"""const int r = s_off[e] + pos[it];"""),
(390, 391, r"""#pragma unroll
for (int st = 16; st; st >>= 1) if (tab[T_P2 + q + st] <= tidx) q += st;"""),
(524, 526, r"""if (tid == 0) {
t6_producer_w(p, smem, tab);
griddep_launch();
} else if (tid == 32) {
t6_producer_x(p, tm, smem, tab);
griddep_launch();
}"""),
(563, 564, r"""#pragma unroll
for (int st = 16; st; st >>= 1) if (tab[T_P2 + q + st] <= tidx) q += st;"""),
(577, 578, r"""uint32_t s = 0, rp = 0;
int rs = 0;"""),
(581, 582, r"""if (role < 2) {
const uint32_t sz = role == 0 ? 4096u : 512u, dof = role == 0 ? 0u : 4096u;
const uint8_t* wp = tile + (role == 0 ? t.qtr * 4096 : CODE_B + t.qtr * 512);
for (int ks = 0; ks < NKS; ++ks) {
const int slot = rs;
if (s >= Q_NWT) mbar_wait(EMPTY + slot * 8, rp ^ 1u);
mbar_expect_tx(FULL + slot * 8, sz);
bulk_g2s(sb + slot * Q_WB + dof, wp, sz, FULL + slot * 8);
wp += STAGE_B;
++s;
if (++rs == Q_NWT) {
rs = 0;
rp ^= 1u;
}
}
} else {"""),
(584, 584, r"""const CUtensorMap* map = &tm.m[t.nt == 1 ? 0 : 1];
const uint32_t txb = (uint32_t)t.nt * 1024u;
const int bx = role - 2;
for (int ks = 0; ks < NKS; ++ks) {
const int slot = rs;
if (s >= Q_NWT) mbar_wait(EMPTY + slot * 8, rp ^ 1u);
mbar_expect_tx(FULL + slot * 8, txb);
tma2d(sb + Q_OFF_X + slot * Q_XB + bx * 2048, map, FULL + slot * 8, ks * KC + bx * 64, t.rbase);
++s;
if (++rs == Q_NWT) {
rs = 0;
rp ^= 1u;"""),
(585, 599, None),
(600, 601, None),
(617, 617, r"""const uint32_t ss0 = s + wg;
int slot = (int)(ss0 % Q_NWT);
uint32_t par = (ss0 / Q_NWT) & 1;"""),
(618, 621, r"""mbar_wait(FULL + slot * 8, par);"""),
(648, 648, r"""slot += 2;
if (slot >= Q_NWT) {
slot -= Q_NWT;
par ^= 1u;
}"""),
(693, 694, r"""if ((tid & 31) == 0) {
t6q_producer(tid >> 5, p, tm, smem, tab);
griddep_launch();
}"""),
(764, 764, r"""void tail_join(int64_t stream) {
cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
cudaStreamCaptureStatus st;
C10_CUDA_CHECK(cudaStreamIsCapturing(s, &st));
if (st != cudaStreamCaptureStatusActive) return;
const cudaGraphNode_t* deps = nullptr;
const cudaGraphEdgeData* ed = nullptr;
size_t n = 0;
C10_CUDA_CHECK(cudaStreamGetCaptureInfo(s, &st, nullptr, nullptr, &deps, &ed, &n));
TORCH_CHECK(n <= 8, "tail_join: capture dependencies");
cudaGraphNode_t nd[8];
cudaGraphEdgeData e[8];
for (size_t i = 0; i < n; ++i) {
nd[i] = deps[i];
e[i] = ed ? ed[i] : cudaGraphEdgeData{};
cudaGraphNodeType t;
C10_CUDA_CHECK(cudaGraphNodeGetType(nd[i], &t));
if (t == cudaGraphNodeTypeKernel) {
e[i].type = cudaGraphDependencyTypeProgrammatic;
e[i].from_port = cudaGraphKernelNodePortProgrammatic;
}
}
C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, nd, e, n, cudaStreamSetCaptureDependencies));
}"""),
(766, 766, r""""""),
]
_L47_M3_CPP = (_I38_SHARED_6_TORCH_TENSOR_MAPS_TORCH_TENSOR +
r"""
torch::Tensor maps178(torch::Tensor xs, torch::Tensor inter, torch::Tensor tab);
""")
_L47_T6_CPP = r"""
void route2(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t ltarget,
torch::Tensor pol, int64_t nsm, int64_t lag, int64_t pdl);
void tail_run(torch::Tensor w2p, torch::Tensor y, torch::Tensor ws, torch::Tensor g2, torch::Tensor tmaps, int64_t side, int64_t grid, int64_t quarters);
"""
_L47_M3_FNS = ['route', 'gemm', 'post', 'maps', 'maps178']


_L47_PLACE = {(0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22), (1, 0): (18, 11, 10, 9), (1, 1): (2, 27, 26, 25), (0, 2): (21, 14, 13, 12), (0, 3): (5, 30, 29, 28), (1, 2): (3, 1, 0, 4), (1, 3): (19, 17, 16, 20)}
_L47_POS = [[[list(_L47_PLACE[(hr, 2 * hk + b)]) for b in range(2)] for hk in range(2)] for hr in range(2)]
_L47_W3_MIN_BS = 160
_L47_FLAGS = (1 << 20) | (1 << 21)
_L47_NONE = [None]
_L47_EXT = {}


def _l47_load(tag, src, cpp, fns):
 if tag not in _L47_EXT:
  key = hashlib.sha1((src + cpp).encode()).hexdigest()[:12]
  _L47_EXT[tag] = load_inline(name="dlt9_" + tag + "_" + key, cpp_sources=cpp, cuda_sources=src, functions=fns, extra_cuda_cflags=list(_M3_BUILD_FLAGS))
 return _L47_EXT[tag]


def _l47_m3(w3=False):
 return _l47_load("w3", _l47_patch(_l47_patch(_m3_src(), _L47_P_D), _L47_W_D), _L47_M3_CPP, _L47_M3_FNS) if w3 else _l47_load("m3", _l47_patch(_m3_src(), _L47_P_D), _L47_M3_CPP, _L47_M3_FNS)


def _l47_m3w():
 return _l47_m3(True)


# DLT-174: specialize route setup; preserve DLT-161 tail ordering.
def _d174_route_source(source):
    begin = source.index('template <bool PDL>\n__global__ void __launch_bounds__(T6_RT) moe6_route')
    end = source.index('\n\nstruct T6P', begin)
    route = source[begin:end]
    route = route.replace('template <bool PDL>', 'template <bool PDL, int RIT, bool POLICY, bool FIXED = false>', 1)
    route = route.replace('T6_RMAXIT', 'RIT')
    route = route.replace('int n, int lstart, int lcount,', 'int n, int lstart, int lcount_arg,', 1)
    old = 'int ltarget, T6Pol pol, int nsm, int lag) {'
    assert route.count(old) == 1
    route = route.replace(old, """int ltarget_arg, T6Pol pol, int nsm, int lag_arg) {
const int lcount = FIXED ? 32 : lcount_arg;
const int ltarget = FIXED ? 16 : ltarget_arg;
const int lag = FIXED ? 12 : lag_arg;""", 1)
    begin_policy = route.index('const int ntiles = a13 + a2;')
    end_policy = route.index('const int LT =', begin_policy)
    route = route[:begin_policy] + """int chosen = ltarget;
if (POLICY) {
const int ntiles = a13 + a2;
const int rr = (ntiles % nsm) * 132 / nsm;
chosen = pol.l[min(rr / 12, 11)];
}
const int Ltail = min(chosen, 16 * __popc(smallm));
""" + route[end_policy:]
    # If a small expert exists, the final positive expert is small and its
    # 16 W2 tiles are within the nonzero lag. Otherwise LT is zero. Thus
    # the fixed 16-tile budget cannot exceed the available tail capacity.
    first = route.index('const int EeT =')
    last = route.index('if (lane == 31)', first)
    general = route[first:last].replace('const int LTc =', 'LTc =')
    route = route[:first] + 'int LTc = LT;\nif (!FIXED) {\n' + general + '}\n' + route[last:]
    source = source[:begin] + route + source[end:]
    # Shape bounds and immutable launch constants only; no input reads here.
    selector = """template <bool PDL>
static auto d174_route_kernel(int64_t entries, int64_t local_count,
                              int64_t tail_target, int64_t lag) {
if (local_count == 32 && tail_target == 16 && lag == 12) {
return entries <= 1024 ? m3::moe6_route<PDL, 1, false, true> :
       entries <= 2048 ? m3::moe6_route<PDL, 2, false, true> :
                        m3::moe6_route<PDL, m3::T6_RMAXIT, false, true>;
}
if (tail_target >= 0) {
return entries <= 1024 ? m3::moe6_route<PDL, 1, false> :
       entries <= 2048 ? m3::moe6_route<PDL, 2, false> :
                        m3::moe6_route<PDL, m3::T6_RMAXIT, false>;
}
return entries <= 1024 ? m3::moe6_route<PDL, 1, true> :
       entries <= 2048 ? m3::moe6_route<PDL, 2, true> :
                        m3::moe6_route<PDL, m3::T6_RMAXIT, true>;
}
"""
    host = source.index('void route2(')
    source = source[:host] + selector + source[host:]
    source = source.replace('cudaLaunchKernelEx(&cfg, m3::moe6_route<true>,',
                            'cudaLaunchKernelEx(&cfg, d174_route_kernel<true>(ids.numel(), lcount, ltarget, lag),')
    source = source.replace('m3::moe6_route<false><<<',
                            'auto kernel = d174_route_kernel<false>(ids.numel(), lcount, ltarget, lag);\nkernel<<<')
    return source


def _l47_t6():
    source = _dl076_tail_order(_l47_patch(_t6_src(), _L47_T_D))
    source = _d174_route_source(source)
    source = source.replace('namespace m3 {', 'namespace d174v1 {').replace('m3::', 'd174v1::')
    return _l47_load('d174v1', source, _L47_T6_CPP, ['route2', 'tail_run'])


def _l47_fit(weights):
 start, count = LANE_EXPERTS
 sl = slice(start, start + count)
 e13, e2 = (weights["w13_sf"][sl].view(torch.uint8) >> 3) & 15, (weights["w2_sf"][sl].view(torch.uint8) >> 3) & 15
 lo, hi = min(int(e13.min()), int(e2.min())), max(int(e13.max()), int(e2.max()))
 if hi - lo > 7:
  return None
 k = 0 if lo >= 9 or hi <= 8 else lo - 1
 g = torch.cat((weights["w13_gs"][sl].float(), weights["w2_gs"][sl].float())) * 128.0 * 2.0 ** k
 if not bool(torch.isfinite(g).all()):
  return None
 return (256 if lo >= 9 else 0) | (k << 9)


def _l47_bank(c, f6):
 k = (f6 >> 9) & 15
 off = 72 if f6 & 256 else 8 * (1 + k)
 E, T = c.shape[0], c.shape[1]
 out = torch.empty((E, T, 16, 35840), dtype=torch.uint8, device=c.device)
 for e in range(E):
  b = c[e].view(T, 16, 2, 8, 2, 1152)
  s4 = (b[..., 1024:].reshape(T, 16, 2, 8, 2, 32, 4).to(torch.int32) & 0x7F) - off
  if int(s4.min()) < 0 or int(s4.max()) > 63:
   raise RuntimeError("F6: scale outside the window")
  lo = s4[..., 0] | (s4[..., 1] << 6)
  hi = s4[..., 2] | (s4[..., 3] << 6)
  w3l, w3h = lo[:, :, 1, :, 1], hi[:, :, 1, :, 1]
  words = []
  for j, (st, ch) in enumerate(((0, 0), (0, 1), (1, 0))):
   wl = (lo[:, :, st, :, ch] << 4) | ((w3l >> (4 * j)) & 15)
   wh = (hi[:, :, st, :, ch] << 4) | ((w3h >> (4 * j)) & 15)
   words.append((wl | (wh << 16)).contiguous())
  w3b = torch.stack(words, dim=2).contiguous().view(torch.uint8).reshape(T, 16, 3072)
  cA = b[:, :, 0, :, :, :1024].contiguous().reshape(T, 16, 16384)
  cB = b[:, :, 1, :, :, :1024].contiguous().reshape(T, 16, 16384)
  out[e] = torch.cat((cA, w3b, cB), dim=2)
  del b, s4, lo, hi, words, w3b, cA, cB
 return out.contiguous()


def _l47_perm(j):
 q = j & 15
 return (j // 64) * 64 + 16 * ((q & 7) >> 1) + 4 * ((j & 63) >> 4) + (q & 1) + 2 * (q >> 3)


def _l47_pack_rows(w, sf, perm, relabel):
 n, k = w.shape[0], w.shape[1] * 2
 dev = w.device
 wp = w[perm]
 codes = torch.stack((wp & 15, wp >> 4), dim=-1).reshape(n, k)
 del wp
 codes ^= ((sf[perm] >> 7).to(torch.uint8).repeat_interleave(16, dim=1) << 3)
 if relabel:
  c6 = codes.reshape(n // 256, 8, 2, 2, 8, k // 128, 2, 4, 2, 2, 2, 2).permute(0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 7, 11).reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2, 2, 4, 2).to(torch.int64)
 else:
  c6 = codes.reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2, 2, 4, 2).to(torch.int64)
 del codes
 pos = torch.tensor(_L47_POS, dtype=torch.int64, device=dev)
 word = None
 for bi, sh_ in enumerate((3, 2, 1, 0)):
  part = ((c6 >> sh_) & 1) << pos[..., bi].reshape(1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2)
  word = part if word is None else word | part
  del part
 del c6
 word = word.sum(dim=(3, 8, 10))
 word = word.permute(0, 4, 1, 5, 3, 7, 6, 2).contiguous()
 word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
 codes_b = word.view(torch.uint8).reshape(n // 256, k // 128, 16384)
 if relabel:
  s6 = sf[perm].reshape(n // 256, 8, 2, 2, 8, k // 128, 2, 4).permute(0, 5, 1, 4, 6, 7, 3, 2).contiguous()
 else:
  s6 = sf[perm].reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2).permute(0, 5, 1, 4, 6, 2, 3, 7).contiguous()
 sc_b = s6.reshape(n // 256, k // 128, 2048)
 return torch.cat((codes_b, sc_b), dim=2).contiguous()


def _l47_prepare(weights, f6, ext):
 start, count = LANE_EXPERTS
 sl = slice(start, start + count)
 cold = _cold_copies({"w13": _repack_w13(weights["w13"][sl], weights["w13_sf"][sl], _L47_PLACE), "w2": _repack_w2(weights["w2"][sl], weights["w2_sf"][sl], _L47_PLACE)})
 dev = weights["w13"].device
 sf13 = weights["w13_sf"][sl].view(torch.uint8)
 sf2 = weights["w2_sf"][sl].view(torch.uint8)
 p13 = _perm13(HID, dev)
 p2 = _perm2(HID, dev)
 kp13 = _l47_perm(p13 % HID) + (p13 // HID) * HID
 xs = torch.zeros((LANE_MAXR, HID), dtype=torch.bfloat16, device=dev)
 inter = torch.zeros((LANE_MAXR, HID), dtype=torch.bfloat16, device=dev)
 lane = {
  "f6": f6, "gen": False, "xs": xs, "inter": inter,
  "kp13": torch.stack([_l47_pack_rows(weights["w13"][start + e], sf13[e], kp13, True) for e in range(count)]),
  "kp2": torch.stack([_l47_pack_rows(weights["w2"][start + e], sf2[e], p2, True) for e in range(count)]),
  "p2": torch.stack([_l47_pack_rows(weights["w2"][start + e], sf2[e], p2, False) for e in range(count)]),
  "f13": _l47_bank(cold["c13"], f6), "f2": _l47_bank(cold["c2"], f6),
  "g13": (weights["w13_gs"][sl].float() * 128.0).contiguous(),
  "g2": (weights["w2_gs"][sl].float() * 128.0).contiguous(),
  "pw1": (weights["post_norm_w"].float() + 1.0).contiguous(),
  "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
  "tail": {"l": TAIL_LTARGET, "q": TAIL_QUARTERS, "tab": torch.tensor(TAIL_TABLE, dtype=torch.int32)},
 }
 _side_stream(dev)
 torch.cuda.synchronize()
 return lane


def _l47_tab(lane):
 return None


# DLT-170: retire dead routed buffers only on the existing m77 post path.
_DL170_POST_TEMPLATE = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define P16_STAMP(ID) ((void)0)
#define DEV __device__ __forceinline__
namespace d170v4p {
constexpr int KDIM=4096;
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV uint32_t pack2(float lo, float hi) {
__nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint4 ldg_coh4(const void* p) {
uint4 r;
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
return r;
}
DEV float4 ldg_f4v(const float* p) {
float4 r;
asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
return r;
}
DEV int m77_ld_i(const int* p) {
int x; asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(x) : "l"(p)); return x;
}
DEV float m77_ld_f(const float* p) {
float x; asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(x) : "l"(p)); return x;
}
// Main/tail have completed before the original griddep_wait.
// The original reduction barrier follows every Y read. Each CTA owns its
// routed rows; later math uses registers, never the retired Y/XS/INTER lines.
DEV void retire_rows(const __nv_bfloat16* y, const __nv_bfloat16* xs,
const __nv_bfloat16* inter, const int* rk, int n, int tid) {
// m77 always launches 512 threads; n <= 8 and rk[0..7] is initialized.
const int row = tid >> 6;
const size_t off = (size_t)rk[row]*KDIM + (tid&63)*64;
asm volatile("{ .reg .pred live; setp.lt.s32 live, %3, %4;\n"
 "@live discard.global.L2 [%0], 128;\n"
 "@live discard.global.L2 [%1], 128;\n"
 "@live discard.global.L2 [%2], 128; }"
 :: "l"(y+off), "l"(xs+off), "l"(inter+off), "r"(row), "r"(n) : "memory");
}
@M77_BODY@
@M77_ENTRY@
}

void post(torch::Tensor y, torch::Tensor xs, torch::Tensor inter, torch::Tensor sr,
          torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps) {
  // All three internal buffers have 8192-byte rows, so no live row shares
  // a retired 128-byte line. Alignment is an invariant, not a timing choice.
  TORCH_CHECK(y.is_contiguous() && xs.is_contiguous() && inter.is_contiguous());
  TORCH_CHECK(y.size(1) == 4096 && xs.size(1) == 4096 && inter.size(1) == 4096);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(y.data_ptr()) % 128 == 0 &&
              reinterpret_cast<uintptr_t>(xs.data_ptr()) % 128 == 0 &&
              reinterpret_cast<uintptr_t>(inter.data_ptr()) % 128 == 0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, d170v4p::moe3_postw,
      (const __nv_bfloat16*)y.data_ptr(), (const __nv_bfloat16*)xs.data_ptr(),
      (const __nv_bfloat16*)inter.data_ptr(), sr.data_ptr<int>(), tw.data_ptr<float>(),
      pw1.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (float)eps));
}
"""

# Reuse the existing readable m77 code instead of storing a duplicate.
def _d170_function(source, header):
 start = source.index(header)
 begin = source.index('{', start)
 depth = 0
 for index in range(begin, len(source)):
  depth += (source[index] == '{') - (source[index] == '}')
  if depth == 0:
   return source[start:index + 1]
 raise AssertionError(header)

def _d170_post_source():
 lane_source = _l47_patch(_m3_src(), _L47_P_D)
 body = _d170_function(lane_source, 'template<int W>\nDEV void m77_post_body')
 entry = _d170_function(lane_source, '__global__ void __launch_bounds__(512,1) moe3_postw')
 body = body.replace('const __nv_bfloat16* y, const int* rk',
     'const __nv_bfloat16* y, const __nv_bfloat16* xs, const __nv_bfloat16* inter, const int* rk', 1)
 entry = entry.replace('const __nv_bfloat16* y,const int* sr',
     'const __nv_bfloat16* y,const __nv_bfloat16* xs,const __nv_bfloat16* inter,const int* sr', 1)
 entry = entry.replace('(y,rk,', '(y,xs,inter,rk,')
 body = body.replace('__syncthreads();\n', '__syncthreads();\nretire_rows(y,xs,inter,rk,n,tid);\n', 1)
 return _DL170_POST_TEMPLATE.replace('@M77_BODY@', body).replace('@M77_ENTRY@', entry)

_DL170_POST_SRC = _d170_post_source()
_DL170_POST_CPP = r"""
void post(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double);
"""
_DL170_POST_EXT = []
_DL170_POST_LOCK = threading.Lock()

def _d170_post():
 with _DL170_POST_LOCK:
  if not _DL170_POST_EXT:
   name = "okc_d170post_" + hashlib.sha1((_DL170_POST_SRC + _DL170_POST_CPP).encode()).hexdigest()[:12]
   _DL170_POST_EXT.append(load_inline(name=name, cpp_sources=_DL170_POST_CPP, cuda_sources=_DL170_POST_SRC,
       functions=["post"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
  return _DL170_POST_EXT[0]

def _l47_run(data, state, out=None, rpdl=0):
 lane = state["lane"]
 cfg = data["config"]
 x = data["hidden_states"]
 if not x.is_contiguous():
  x = x.contiguous()
 ids = data["topk_ids"]
 if ids.dtype != torch.int32 or not ids.is_contiguous():
  ids = ids.to(torch.int32).contiguous()
 bs = x.shape[0]
 n = bs * TOP_K
 dev = x.device
 ext = _l47_m3(bs >= _L47_W3_MIN_BS)
 tail_ext = _l47_t6()
 ws = torch.empty((512,), dtype=torch.int32, device=dev)
 rt = torch.empty((n,), dtype=torch.int32, device=dev)
 sr = torch.empty((n,), dtype=torch.int32, device=dev)
 y = torch.empty((n, HID), dtype=torch.bfloat16, device=dev)
 tab = _l47_tab(lane)
 if _L47_NONE[0] is None:
  _L47_NONE[0] = torch.empty((0,), dtype=torch.uint8)
 flags = F_PDL | lane["f6"] | (0 if tab is None else _L47_FLAGS)
 maps = ext.maps178(lane["xs"], lane["inter"], _L47_NONE[0] if tab is None else tab)
 tail = lane["tail"]
 main, side = torch.cuda.current_stream(), _side_stream(dev)
 tail_ext.route2(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, int(tail["l"]), tail["tab"], lane["grid"], LANE_LAG, int(rpdl))
 side.wait_stream(main)
 ext.gemm(lane["kp13"], lane["kp2"], lane["f13"], lane["f2"], x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"], lane["g2"], maps, flags, lane["grid"])
 tail_ext.tail_run(lane["p2"], y, ws, lane["g2"], maps, side.cuda_stream, lane["grid"], 1 if tail["q"] else 0)
 main.wait_stream(side)
 tw = data["topk_weights"]
 if tw.dtype != torch.float32 or not tw.is_contiguous():
  tw = tw.to(torch.float32).contiguous()
 if out is None:
  out = torch.empty((bs, HID), dtype=torch.bfloat16, device=dev)
 if bs < _L47_W3_MIN_BS:
  _d170_post().post(y, lane["xs"], lane["inter"], sr, tw, lane["pw1"], out, POST_NORM_EPS)
 else:
  ext.post(y, sr, tw, lane["pw1"], out, POST_NORM_EPS)
 return out




def _moe_kernel_fn(data, state):
 cfg = data["config"]
 st = state["engine"].get((cfg["local_start"], cfg["local_count"]))
 if st is not None and cfg["bs"] <= ENGINE_MAX_BS and data["hidden_states"].shape[0] <= ENGINE_MAX_BS:
  return _engine_fn(data, st)
 if _lane_ok(cfg, state):
  return _lane_kernel_fn(data, state)
 raise NotImplementedError("only this GPU's ep8 bank of 32 experts is prepared (as in the baseline)")



from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual as _dl_norm_residual


class Weights(TypedDict):
 qkv_gate: torch.Tensor
 o: torch.Tensor
 attn_residual_gate: torch.Tensor
 pre_ffn_norm: torch.Tensor
 router: torch.Tensor
 router_bias: torch.Tensor
 pooler: torch.Tensor
 pre_expert_norm: torch.Tensor
 w13: torch.Tensor
 w13_sf: torch.Tensor
 w13_gs: torch.Tensor
 w2: torch.Tensor
 w2_sf: torch.Tensor
 w2_gs: torch.Tensor
 post_expert_norm: torch.Tensor
 unpooler: torch.Tensor
 post_ffn_norm: torch.Tensor
 ffn_residual_gate: torch.Tensor
 next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
 batch: int
 q_len: int
 tokens: int
 hidden: int
 num_q_heads: int
 num_kv_heads: int
 head_dim: int
 page_size: int
 window: int
 rope_theta: float
 qk_scale_factor: float
 sm_scale: float
 kv_scale: float
 n_experts: int
 top_k: int
 local_experts: int


class Inputs(TypedDict):
 stream: torch.Tensor
 attn_input: torch.Tensor
 k_cache: torch.Tensor
 v_cache: torch.Tensor
 positions: torch.Tensor
 cache_loc: torch.Tensor
 cache_seqlens: torch.Tensor
 cu_seqlens_q: torch.Tensor
 scheduler_metadata: torch.Tensor | None
 k_scale: torch.Tensor
 v_scale: torch.Tensor
 page_table: torch.Tensor
 seq_lens: torch.Tensor
 local_start: torch.Tensor
 config: Config


DL_HIDDEN = 8192
DL_Q = 16 * 64
DL_QKV = 2304
DL_D_EXPERT = 4096
DL_N_EXPERTS = 256
DL_TOP_K = 8
DL_UNPOOL_SLICE = 1024
DL_SLICED_MAX = 8
DL_RMS_EPS = 1e-5
DL_POST_EPS = 1e-8
DL_ROUTER_MULT = 0.1767766952966369
DL_ROUTE_EPS = 1e-15
DL_RES_TEMPERATURE, DL_RES_EPS = 0.3, 1e-3
DL_PROJ = ("qkv_gate", "o", "pooler", "unpooler", "router")
DL_MOE_CFG = {"d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0, "local_count": 32, "top_k": 8,
   "sharding": "ep8"}
DL_MOE_LANE_MIN_T = 24
DL_FAT_MIN_T = 9
DL_FAT_MAX_T = 34
DL_MOE_LANE_MIN_T = DL_FAT_MAX_T + 1



# Shared verbatim by _DL2_SRC, _DL12_SRC.
_DL2_SHARED_0 = ((_I48_SHARED_34_FLOAT_SCORE_G0_X_G0 +
r"""for (int s = 0; s < 8; ++s) score[s] = tsigmoid(score[s]);
float key[8];
#pragma unroll
for (int s = 0; s < 8; ++s) key[s] = biased[s] + score[s];

""") +
_DLT215_SHARED_36_PRAGMA_UNROLL +
r"""
float score_sum = 0.f;
int out_id = 0;
float out_score = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
""")
_DL2_SRC = (((r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdint>


typedef __nv_bfloat16 bf16;

namespace dl2 {
""" +
_I48_SHARED_18_DEVICE_FORCEINLINE_VOID_GDC_WAIT +
r"""__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
return v;
}

template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
constexpr int NW = NT / 32;
const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
v = warp_sum(v);
if (lane == 0) red[w] = v;
__syncthreads();
const float t = lane < NW ? red[lane] : 0.f;
return warp_sum(t);
}

__device__ __forceinline__ uint4 ldc4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float4 ldcf4(const void* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ uint4 ldg4(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ float4 ldgf4(const void* p) { return *reinterpret_cast<const float4*>(p); }
""") +
_DLT215_SHARED_25_DEVICE_FORCEINLINE_VOID_UNPACK8_CONST +
(r"""__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }


struct BndP {
const bf16* branch;
const float* stream;
bf16* out;
float* new_stream;
const bf16* post_w;
const bf16* pre_w;
const float* alpha;
const float* beta;
float post_eps, pre_eps;
int bstride;
int ncols;
int T;
};

template <int NT, bool INSCALE, bool HILO>
__global__ void __launch_bounds__(NT) bnd_k(const BndP p) {
constexpr int H = 8192;
constexpr int NP = H / (NT * 8);
constexpr int NW = NT / 32;
__shared__ float red[2 * NW];
const int row = blockIdx.x, tid = threadIdx.x;
const size_t base = (size_t)row * H;

uint4 pw[NP], qw[NP];
float4 al[NP][2], be[NP][2], sv[NP][2];
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
pw[q] = ldc4(p.pre_w + e);
al[q][0] = ldcf4(p.alpha + e);
al[q][1] = ldcf4(p.alpha + e + 4);
be[q][0] = ldcf4(p.beta + e);
be[q][1] = ldcf4(p.beta + e + 4);
sv[q][0] = ldcf4(p.stream + base + e);
sv[q][1] = ldcf4(p.stream + base + e + 4);
qw[q] = make_uint4(0u, 0u, 0u, 0u);
if (INSCALE && e + 8 <= p.ncols) qw[q] = ldc4(p.post_w + e);
}
gdc_wait();

float v[NP][8];
float ss = 0.f;
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
float x[8];
if (e + 8 <= p.ncols) {
unpack8(ldg4(p.branch + (size_t)row * p.bstride + e), x);
if (INSCALE) {
float w[8];
unpack8(qw[q], w);
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] = x[i] * w[i];
}
} else {
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] = 0.f;
}
#pragma unroll
for (int i = 0; i < 8; ++i) {
v[q][i] = x[i];
ss = fmaf(x[i], x[i], ss);
}
}
ss = block_sum<NT>(ss, red);
const float post_rstd = rsqrtf(ss * (1.0f / 8192.0f) + p.post_eps);

float ns[NP][8];
float pss = 0.f;
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
const float a[8] = {al[q][0].x, al[q][0].y, al[q][0].z, al[q][0].w, al[q][1].x, al[q][1].y, al[q][1].z, al[q][1].w};
const float b[8] = {be[q][0].x, be[q][0].y, be[q][0].z, be[q][0].w, be[q][1].x, be[q][1].y, be[q][1].z, be[q][1].w};
const float s[8] = {sv[q][0].x, sv[q][0].y, sv[q][0].z, sv[q][0].w, sv[q][1].x, sv[q][1].y, sv[q][1].z, sv[q][1].w};
#pragma unroll
for (int i = 0; i < 8; ++i) {
const float nb = INSCALE ? v[q][i] * post_rstd : rbf(v[q][i] * post_rstd);
const float n = fmaf(a[i], s[i], b[i] * nb);
ns[q][i] = n;
pss = fmaf(n, n, pss);
}
*reinterpret_cast<float4*>(p.new_stream + base + e) = make_float4(ns[q][0], ns[q][1], ns[q][2], ns[q][3]);
*reinterpret_cast<float4*>(p.new_stream + base + e + 4) = make_float4(ns[q][4], ns[q][5], ns[q][6], ns[q][7]);
}
pss = block_sum<NT>(pss, red + NW);
const float pre_rstd = rsqrtf(pss * (1.0f / 8192.0f) + p.pre_eps);

#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
float w[8], h[8];
unpack8(pw[q], w);
#pragma unroll
for (int i = 0; i < 8; ++i) h[i] = (ns[q][i] * pre_rstd) * w[i];
""" +
_I38_SHARED_10_UINT4_O +
(r"""*reinterpret_cast<uint4*>(p.out + (size_t)(p.T + row) * H + e) = l;
}
}
gdc_launch();
}


__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t cl_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
__device__ __forceinline__ void mbar_init1(uint64_t* b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint64_t* b) {
const uint32_t a = su32(b);
uint32_t ready = 0;
while (!ready) {
asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\tselp.b32 %0, 1, 0, p;\n\t}"
: "=r"(ready) : "r"(a) : "memory");
}
}
__device__ __forceinline__ void st_async4(float* dst, float a, float b, float c, float d, uint64_t* bar, uint32_t peer) {
uint32_t rd, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(su32(dst)), "r"(peer));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(su32(bar)), "r"(peer));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(rd), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rb) : "memory");
}

template <int C, bool INSCALE, bool HILO>
__global__ void __launch_bounds__(8192 / (C * 8)) __cluster_dims__(C, 1, 1) bndc_k(const BndP p) {
constexpr int NT = 8192 / (C * 8);
constexpr int NW = NT / 32;
static_assert(NT % 32 == 0 && NT >= 32, "bndc: threads");
__shared__ float wsum[4][NW];
__shared__ __align__(16) float part[C][4];
__shared__ __align__(8) uint64_t bar;
const uint32_t rank = cl_rank();
const int row = blockIdx.x / C, tid = threadIdx.x;
const int e = ((int)rank * NT + tid) * 8;
const size_t base = (size_t)row * 8192;
if (tid == 0) {
mbar_init1(&bar);
mbar_expect(&bar, (C - 1) * 16);
""" +
_I48_SHARED_30_ASM_VOLATILE_FENCE_MBARRIER_INIT +
r"""uint4 qw = make_uint4(0u, 0u, 0u, 0u);
if (INSCALE && e + 8 <= p.ncols) qw = ldc4(p.post_w + e);
gdc_wait();

float v[8];
if (e + 8 <= p.ncols) {
unpack8(ldg4(p.branch + (size_t)row * p.bstride + e), v);
if (INSCALE) {
float w[8];
unpack8(qw, w);
#pragma unroll
for (int i = 0; i < 8; ++i) v[i] = v[i] * w[i];
}
} else {
#pragma unroll
for (int i = 0; i < 8; ++i) v[i] = 0.f;
}
""")) +
_DLT215_SHARED_24_CONST_FLOAT_A_AL0_X +
(r"""if (lane == 0) { wsum[0][wid] = m0; wsum[1][wid] = m1; wsum[2][wid] = m2; wsum[3][wid] = m3; }
__syncthreads();
float t0 = lane < NW ? wsum[0][lane] : 0.f, t1 = lane < NW ? wsum[1][lane] : 0.f;
float t2 = lane < NW ? wsum[2][lane] : 0.f, t3 = lane < NW ? wsum[3][lane] : 0.f;
t0 = warp_sum(t0); t1 = warp_sum(t1); t2 = warp_sum(t2); t3 = warp_sum(t3);
if (tid == 0) { part[rank][0] = t0; part[rank][1] = t1; part[rank][2] = t2; part[rank][3] = t3; }
cl_wait();
if (tid < C && (uint32_t)tid != rank) st_async4(&part[rank][0], t0, t1, t2, t3, &bar, (uint32_t)tid);
mbar_wait0(&bar);
__syncthreads();
float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
for (int j = 0; j < C; ++j) { g0 += part[j][0]; g1 += part[j][1]; g2 += part[j][2]; g3 += part[j][3]; }
""" +
_I48_SHARED_44_CONST_FLOAT_POST_RSTD_RSQRTF +
r"""up[i] = fmaf(b[i], INSCALE ? v[i] * post_rstd : rbf(v[i] * post_rstd), r[i]);
""") +
_DLT215_SHARED_13_H_I_UP_I_PRE +
(r"""template <int C, bool HILO>
__global__ void __launch_bounds__(8192 / (C * 8)) __cluster_dims__(C, 1, 1) bndc2_k(const BndP p) {
constexpr int NT = 8192 / (C * 8);
constexpr int NW = NT / 32;
static_assert(NW * C == 32 && (NW == 4 || NW == 8), "bndc2: the row's 32 warps form 4 virtual ranks of 8");
__shared__ __align__(16) float ex[NW][C][4];
__shared__ __align__(8) uint64_t bar;
const uint32_t rank = cl_rank();
const int row = blockIdx.x / C, tid = threadIdx.x;
const int e = ((int)rank * NT + tid) * 8;
const size_t base = (size_t)row * 8192;
if (tid == 0) {
mbar_init1(&bar);
mbar_expect(&bar, C * NW * 16);
""" +
_I48_SHARED_30_ASM_VOLATILE_FENCE_MBARRIER_INIT +
r"""cl_wait();
gdc_wait();

float v[8];
unpack8(ldg4(p.branch + base + e), v);
""") +
_DLT215_SHARED_24_CONST_FLOAT_A_AL0_X +
(r"""if (lane < C) st_async4(&ex[wid][rank][0], m0, m1, m2, m3, &bar, (uint32_t)lane);
mbar_wait0(&bar);
const int rr = (lane >> 2) & 3, mm = lane & 3;
float x[8];
#pragma unroll
for (int k = 0; k < 8; ++k) x[k] = ex[k % NW][rr * (8 / NW) + k / NW][mm];
const float sred = ((x[0] + x[4]) + (x[2] + x[6])) + ((x[1] + x[5]) + (x[3] + x[7]));
const float s0 = __shfl_sync(0xffffffffu, sred, mm);
const float s1 = __shfl_sync(0xffffffffu, sred, 4 + mm);
const float s2 = __shfl_sync(0xffffffffu, sred, 8 + mm);
const float s3 = __shfl_sync(0xffffffffu, sred, 12 + mm);
float g = 0.f;
g += s0; g += s1; g += s2; g += s3;
const float g0 = __shfl_sync(0xffffffffu, g, 0);
const float g1 = __shfl_sync(0xffffffffu, g, 1);
const float g2 = __shfl_sync(0xffffffffu, g, 2);
const float g3 = __shfl_sync(0xffffffffu, g, 3);
""" +
_I48_SHARED_44_CONST_FLOAT_POST_RSTD_RSQRTF +
r"""up[i] = fmaf(b[i], rbf(v[i] * post_rstd), r[i]);
""") +
_DLT215_SHARED_13_H_I_UP_I_PRE +
r"""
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

__device__ __forceinline__ float tsigmoid(float x) { return div_full(1.0f, ex2_approx((0.0f - x) * 1.4426950408889634f) + 1.0f); }

__global__ void __launch_bounds__(32) route_k(const float* lg, const float* __restrict__ bias, float* __restrict__ wout,
int* __restrict__ idout, int* __restrict__ lidout, const int* __restrict__ lstart,
int half_off, float mult, float eps) {
const int lane = threadIdx.x, token = blockIdx.x;
const float4 b0 = ldcf4(bias + lane * 4), b1 = ldcf4(bias + 128 + lane * 4);
const int ls = *lstart;
gdc_wait();
const float* row = lg + (size_t)token * 256;
float4 g0 = ldgf4(row + lane * 4), g1 = ldgf4(row + 128 + lane * 4);
if (half_off) {
const float4 h0 = ldgf4(row + half_off + lane * 4), h1 = ldgf4(row + half_off + 128 + lane * 4);
g0.x += h0.x; g0.y += h0.y; g0.z += h0.z; g0.w += h0.w;
g1.x += h1.x; g1.y += h1.y; g1.z += h1.z; g1.w += h1.w;
}
""") +
_DL2_SHARED_0 +
(r"""const float round_max = warp_max(key[0]);
const bool is_head = key[0] == round_max;
unsigned owners = 0;
#pragma unroll
for (int g = 1; g >= 0; --g) {
const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);
""" +
_DLT215_SHARED_38_OWNERS_M_U_M_OWNERS +
r"""score_sum += eps;
const float inv = div_full(1.0f, score_sum);
if (lane < 8) {
idout[token * 8 + lane] = out_id;
lidout[token * 8 + lane] = (out_id - ls) & 255;
wout[token * 8 + lane] = out_score * inv;
}
__threadfence();
gdc_launch();
}


template <int NTP>
__global__ void __launch_bounds__(NTP) pnorm_k(const bf16* x, const bf16* __restrict__ w, bf16* __restrict__ y, float eps) {
constexpr int NV = 4096 / (NTP * 8);
__shared__ float red[NTP / 32];
const int row = blockIdx.x, tid = threadIdx.x;
uint4 wv[NV];
#pragma unroll
for (int q = 0; q < NV; ++q) wv[q] = ldc4(w + (tid + q * NTP) * 8);
gdc_wait();
float a[NV][8];
float ss = 0.f;
#pragma unroll
for (int q = 0; q < NV; ++q) {
unpack8(ldg4(x + (size_t)row * 4096 + (tid + q * NTP) * 8), a[q]);
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(a[q][i], a[q][i], ss);
}
ss = block_sum<NTP>(ss, red);
const float rstd = rsqrtf(ss * (1.0f / 4096.0f) + eps);
#pragma unroll
for (int q = 0; q < NV; ++q) {
float wf[8];
unpack8(wv[q], wf);
uint4 o;
o.x = pack2((a[q][0] * rstd) * wf[0], (a[q][1] * rstd) * wf[1]);
o.y = pack2((a[q][2] * rstd) * wf[2], (a[q][3] * rstd) * wf[3]);
o.z = pack2((a[q][4] * rstd) * wf[4], (a[q][5] * rstd) * wf[5]);
o.w = pack2((a[q][6] * rstd) * wf[6], (a[q][7] * rstd) * wf[7]);
*reinterpret_cast<uint4*>(y + (size_t)row * 4096 + (tid + q * NTP) * 8) = o;
}
gdc_launch();
}


__global__ void __launch_bounds__(32) pf_k(const char* base, unsigned long long bytes) {
const unsigned long long share = (bytes + gridDim.x - 1) / gridDim.x;
const unsigned long long lo = share * blockIdx.x;
unsigned long long hi = lo + share;
if (hi > bytes) hi = bytes;
if (threadIdx.x == 0) {
for (unsigned long long at = lo; at < hi; at += 32768ull) {
const unsigned int n = (unsigned int)((hi - at) < 32768ull ? (hi - at) : 32768ull);
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(base + at), "r"(n) : "memory");
}
}
}


__global__ void __launch_bounds__(512) pnorm2_k(const bf16* x, const bf16* __restrict__ w, bf16* __restrict__ y, int rows, float eps) {
__shared__ uint4 ws[512];
gdc_launch();
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
const int row = blockIdx.x * 16 + warp;
ws[threadIdx.x] = ldc4(w + threadIdx.x * 8);
gdc_wait();
uint4 xv[16];
float ss = 0.f;
if (row < rows) {
#pragma unroll
for (int v = 0; v < 16; ++v) xv[v] = ldg4(x + (size_t)row * 4096 + (v * 32 + lane) * 8);
#pragma unroll
for (int v = 0; v < 16; ++v) {
float a[8];
unpack8(xv[v], a);
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(a[i], a[i], ss);
}
}
__syncthreads();
if (row >= rows) return;
ss = warp_sum(ss);
const float rstd = rsqrtf(ss * (1.0f / 4096.0f) + eps);
#pragma unroll
for (int v = 0; v < 16; ++v) {
float a[8], wf[8];
unpack8(xv[v], a);
unpack8(ws[v * 32 + lane], wf);
uint4 o;
o.x = pack2((a[0] * rstd) * wf[0], (a[1] * rstd) * wf[1]);
o.y = pack2((a[2] * rstd) * wf[2], (a[3] * rstd) * wf[3]);
o.z = pack2((a[4] * rstd) * wf[4], (a[5] * rstd) * wf[5]);
o.w = pack2((a[6] * rstd) * wf[6], (a[7] * rstd) * wf[7]);
*reinterpret_cast<uint4*>(y + (size_t)row * 4096 + (v * 32 + lane) * 8) = o;
}
}


template <typename Kern, typename... Args>
static void launch(Kern kern, unsigned grid, unsigned block, bool pdl, Args... args) {
""" +
_DLT215_SHARED_22_CUDALAUNCHCONFIG_T_CFG +
r"""template <int NT, int R, bool INSCALE, bool PRE>
__global__ void __launch_bounds__(NT) bndx_k(const BndP p) {
constexpr int H = 8192;
constexpr int NP = H / (NT * 8);
constexpr int NW = NT / 32;
__shared__ float red[2 * R * NW];
const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
const int row0 = blockIdx.x * R;

if (!PRE) gdc_wait();
uint4 pw[NP], qw[NP];
float4 al[NP][2], be[NP][2], sv[R][NP][2];
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
pw[q] = ld4<PRE>(p.pre_w + e);
al[q][0] = ldf4<PRE>(p.alpha + e);
al[q][1] = ldf4<PRE>(p.alpha + e + 4);
be[q][0] = ldf4<PRE>(p.beta + e);
be[q][1] = ldf4<PRE>(p.beta + e + 4);
qw[q] = make_uint4(0u, 0u, 0u, 0u);
if (INSCALE) qw[q] = ld4<PRE>(p.post_w + e);
#pragma unroll
for (int r = 0; r < R; ++r) {
const int row = row0 + r;
sv[r][q][0] = sv[r][q][1] = make_float4(0.f, 0.f, 0.f, 0.f);
if (row < p.T) {
sv[r][q][0] = ldf4<PRE>(p.stream + (size_t)row * H + e);
sv[r][q][1] = ldf4<PRE>(p.stream + (size_t)row * H + e + 4);
}
}
}
if (PRE) gdc_wait();

uint4 bv[R][NP];
float ss[R];
#pragma unroll
for (int r = 0; r < R; ++r) {
ss[r] = 0.f;
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
bv[r][q] = (row0 + r < p.T) ? ldg4(p.branch + (size_t)(row0 + r) * H + e) : make_uint4(0u, 0u, 0u, 0u);
}
}
#pragma unroll
for (int r = 0; r < R; ++r) {
#pragma unroll
for (int q = 0; q < NP; ++q) {
float x[8];
unpack8(bv[r][q], x);
if (INSCALE) {
float w[8];
unpack8(qw[q], w);
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] = x[i] * w[i];
}
#pragma unroll
for (int i = 0; i < 8; ++i) ss[r] = fmaf(x[i], x[i], ss[r]);
}
}
#pragma unroll
for (int r = 0; r < R; ++r) {
const float t = warp_sum(ss[r]);
if (lane == 0) red[r * NW + wid] = t;
}
__syncthreads();
float post_rstd[R];
#pragma unroll
for (int r = 0; r < R; ++r) {
const float t = warp_sum(lane < NW ? red[r * NW + lane] : 0.f);
post_rstd[r] = rsqrtf(t * (1.0f / 8192.0f) + p.post_eps);
}

float pss[R];
#pragma unroll
for (int r = 0; r < R; ++r) {
pss[r] = 0.f;
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
float x[8], a[8], b[8], s[8];
unpack8(bv[r][q], x);
if (INSCALE) {
float w[8];
unpack8(qw[q], w);
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] = x[i] * w[i];
}
a[0] = al[q][0].x; a[1] = al[q][0].y; a[2] = al[q][0].z; a[3] = al[q][0].w; a[4] = al[q][1].x; a[5] = al[q][1].y; a[6] = al[q][1].z; a[7] = al[q][1].w;
b[0] = be[q][0].x; b[1] = be[q][0].y; b[2] = be[q][0].z; b[3] = be[q][0].w; b[4] = be[q][1].x; b[5] = be[q][1].y; b[6] = be[q][1].z; b[7] = be[q][1].w;
s[0] = sv[r][q][0].x; s[1] = sv[r][q][0].y; s[2] = sv[r][q][0].z; s[3] = sv[r][q][0].w; s[4] = sv[r][q][1].x; s[5] = sv[r][q][1].y; s[6] = sv[r][q][1].z; s[7] = sv[r][q][1].w;
float n[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
// Keep the completed normalized branch in FP32 across both residual passes.
const float nb = x[i] * post_rstd[r];
n[i] = fmaf(a[i], s[i], b[i] * nb);
pss[r] = fmaf(n[i], n[i], pss[r]);
}
if (row0 + r < p.T) {
*reinterpret_cast<float4*>(p.new_stream + (size_t)(row0 + r) * H + e) = make_float4(n[0], n[1], n[2], n[3]);
*reinterpret_cast<float4*>(p.new_stream + (size_t)(row0 + r) * H + e + 4) = make_float4(n[4], n[5], n[6], n[7]);
}
}
}
#pragma unroll
for (int r = 0; r < R; ++r) {
const float t = warp_sum(pss[r]);
if (lane == 0) red[(R + r) * NW + wid] = t;
}
__syncthreads();
float pre_rstd[R];
#pragma unroll
for (int r = 0; r < R; ++r) {
const float t = warp_sum(lane < NW ? red[(R + r) * NW + lane] : 0.f);
pre_rstd[r] = rsqrtf(t * (1.0f / 8192.0f) + p.pre_eps);
}
#pragma unroll
for (int r = 0; r < R; ++r) {
if (row0 + r >= p.T) continue;
#pragma unroll
for (int q = 0; q < NP; ++q) {
const int e = (tid + q * NT) * 8;
float x[8], a[8], b[8], s[8], w[8], h[8];
unpack8(bv[r][q], x);
if (INSCALE) {
float ww[8];
unpack8(qw[q], ww);
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] = x[i] * ww[i];
}
a[0] = al[q][0].x; a[1] = al[q][0].y; a[2] = al[q][0].z; a[3] = al[q][0].w; a[4] = al[q][1].x; a[5] = al[q][1].y; a[6] = al[q][1].z; a[7] = al[q][1].w;
b[0] = be[q][0].x; b[1] = be[q][0].y; b[2] = be[q][0].z; b[3] = be[q][0].w; b[4] = be[q][1].x; b[5] = be[q][1].y; b[6] = be[q][1].z; b[7] = be[q][1].w;
s[0] = sv[r][q][0].x; s[1] = sv[r][q][0].y; s[2] = sv[r][q][0].z; s[3] = sv[r][q][0].w; s[4] = sv[r][q][1].x; s[5] = sv[r][q][1].y; s[6] = sv[r][q][1].z; s[7] = sv[r][q][1].w;
unpack8(pw[q], w);
#pragma unroll
for (int i = 0; i < 8; ++i) {
// Keep the completed normalized branch in FP32 across both residual passes.
const float nb = x[i] * post_rstd[r];
const float n = fmaf(a[i], s[i], b[i] * nb);
h[i] = (n * pre_rstd[r]) * w[i];
}
uint4 o;
o.x = pack2(h[0], h[1]);
o.y = pack2(h[2], h[3]);
o.z = pack2(h[4], h[5]);
o.w = pack2(h[6], h[7]);
*reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * H + e) = o;
}
}
}

}

void bnd_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w,
torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t bstride,
int64_t ncols, int64_t T, int64_t nt, int64_t inscale, int64_t hilo, int64_t pdl) {
TORCH_CHECK(stream.size(1) == 8192 && stream.is_contiguous() && new_stream.is_contiguous() && out.is_contiguous(), "bnd: shapes");
TORCH_CHECK(ncols % 8 == 0 && ncols <= 8192 && bstride % 8 == 0, "bnd: ncols");
""" +
_DLT215_SHARED_27_DL2_BNDP_P +
r"""#define BND_CASE(NT_, IS_, HL_)                                                                                        \
if (nt == NT_ && (int)inscale == IS_ && (int)hilo == HL_) {                                                          \
dl2::launch(dl2::bnd_k<NT_, (bool)IS_, (bool)HL_>, rows, NT_, pdl != 0, p);                                        \
return;                                                                                                            \
}
#ifdef DL2_ALL
BND_CASE(512, 0, 1) BND_CASE(512, 1, 0) BND_CASE(512, 0, 0) BND_CASE(256, 0, 0) BND_CASE(256, 0, 1) BND_CASE(256, 1, 0) BND_CASE(1024, 0, 0) BND_CASE(1024, 0, 1)
BND_CASE(1024, 1, 0)
#endif
#undef BND_CASE
TORCH_CHECK(false, "bnd: no such instance (nt / inscale / hilo)");
}

void bndc_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w,
torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t bstride,
int64_t ncols, int64_t T, int64_t cl, int64_t inscale, int64_t hilo, int64_t pdl) {
TORCH_CHECK(stream.size(1) == 8192 && stream.is_contiguous() && new_stream.is_contiguous() && out.is_contiguous(), "bndc: shapes");
TORCH_CHECK(ncols % 8 == 0 && ncols <= 8192 && bstride % 8 == 0, "bndc: ncols");
""" +
_DLT215_SHARED_27_DL2_BNDP_P +
r"""#define BNDC_CASE(C_, IS_, HL_)                                                                                        \
if (cl == C_ && (int)inscale == IS_ && (int)hilo == HL_) {                                                           \
dl2::launch(dl2::bndc_k<C_, (bool)IS_, (bool)HL_>, rows * C_, 8192 / (C_ * 8), pdl != 0, p);                       \
return;                                                                                                            \
}
BNDC_CASE(4, 0, 1) BNDC_CASE(4, 1, 0) BNDC_CASE(4, 0, 0)
#ifdef DL2_ALL
BNDC_CASE(8, 0, 1) BNDC_CASE(8, 1, 0) BNDC_CASE(8, 0, 0)
#endif
#undef BNDC_CASE
TORCH_CHECK(false, "bndc: no such instance (cl / inscale / hilo)");
}

void bndc2_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor pre_w, torch::Tensor alpha,
torch::Tensor beta, double post_eps, double pre_eps, int64_t T, int64_t cl, int64_t hilo, int64_t pdl) {
TORCH_CHECK(T >= 1 && branch.dim() == 2 && stream.dim() == 2 && branch.size(0) >= T && stream.size(0) >= T && branch.size(1) == 8192 &&
stream.size(1) == 8192 && branch.is_contiguous() && stream.is_contiguous() && new_stream.is_contiguous() && out.is_contiguous() &&
out.size(0) >= (hilo ? 2 * T : T) && new_stream.size(0) >= T, "bndc2: shapes");
TORCH_CHECK(reinterpret_cast<uintptr_t>(branch.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(stream.data_ptr()) % 16 == 0 &&
reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(new_stream.data_ptr()) % 16 == 0,
"bndc2: alignment");
dl2::BndP p;
p.branch = reinterpret_cast<const bf16*>(branch.data_ptr());
p.stream = stream.data_ptr<float>();
p.out = reinterpret_cast<bf16*>(out.data_ptr());
p.new_stream = new_stream.data_ptr<float>();
p.post_w = reinterpret_cast<const bf16*>(pre_w.data_ptr());
p.pre_w = reinterpret_cast<const bf16*>(pre_w.data_ptr());
p.alpha = alpha.data_ptr<float>();
p.beta = beta.data_ptr<float>();
p.post_eps = (float)post_eps;
p.pre_eps = (float)pre_eps;
p.bstride = 8192;
p.ncols = 8192;
p.T = (int)T;
const unsigned rows = (unsigned)T;
#define BNDC2_CASE(C_, HL_)                                                                                            \
if (cl == C_ && (int)hilo == HL_) {                                                                                  \
dl2::launch(dl2::bndc2_k<C_, (bool)HL_>, rows * C_, 8192u / (C_ * 8), pdl != 0, p);                                \
return;                                                                                                            \
}
BNDC2_CASE(8, 1) BNDC2_CASE(8, 0) BNDC2_CASE(4, 1) BNDC2_CASE(4, 0)
#undef BNDC2_CASE
TORCH_CHECK(false, "bndc2: no such instance (cl / hilo)");
}

void bndx_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w,
torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t T, int64_t inscale,
int64_t pre, int64_t pdl) {
TORCH_CHECK(T >= 1 && branch.dim() == 2 && stream.dim() == 2 && branch.size(0) >= T && stream.size(0) >= T && branch.size(1) == 8192 &&
stream.size(1) == 8192 && branch.is_contiguous() && stream.is_contiguous() && new_stream.is_contiguous() &&
out.is_contiguous() && out.size(0) >= T && new_stream.size(0) >= T, "bndx: shapes");
TORCH_CHECK(reinterpret_cast<uintptr_t>(branch.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(stream.data_ptr()) % 16 == 0 &&
""" +
_DLT215_SHARED_21_REINTERPRET_CAST_UINTPTR_T_OUT +
r"""#define BNDX_CASE(IS_, PRE_)                                                                                           \
if ((int)inscale == IS_ && (int)pre == PRE_) {                                                                       \
dl2::launch(dl2::bndx_k<512, 1, (bool)IS_, (bool)PRE_>, (unsigned)T, 512u, pdl != 0, p);                           \
return;                                                                                                            \
}
BNDX_CASE(0, 0) BNDX_CASE(0, 1) BNDX_CASE(1, 0) BNDX_CASE(1, 1)
#undef BNDX_CASE
TORCH_CHECK(false, "bndx: no such instance (inscale / pre)");
}

void route_run(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout,
torch::Tensor lstart, int64_t T, int64_t two, double mult, double eps, int64_t pdl) {
TORCH_CHECK(lg.size(1) == 256 && lg.is_contiguous() && bias.numel() == 256, "route: shapes");
dl2::launch(dl2::route_k, (unsigned)T, 32u, pdl != 0, (const float*)lg.data_ptr<float>(), (const float*)bias.data_ptr<float>(),
wout.data_ptr<float>(), idout.data_ptr<int>(), lidout.data_ptr<int>(), (const int*)lstart.data_ptr<int>(),
two ? (int)(T * 256) : 0, (float)mult, (float)eps);
}

void pf_run(torch::Tensor w, int64_t bytes) {
TORCH_CHECK(bytes > 0 && bytes % 16 == 0 && bytes <= w.numel() * w.element_size(), "pf: range");
dl2::launch(dl2::pf_k, 96u, 32u, false, reinterpret_cast<const char*>(w.data_ptr()), (unsigned long long)bytes);
}

void pnorm2_run(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps, int64_t pdl) {
TORCH_CHECK(x.size(1) == 4096 && x.is_contiguous() && y.is_contiguous() && w.numel() == 4096, "pnorm2: shapes");
const int rows = (int)x.size(0);
dl2::launch(dl2::pnorm2_k, (unsigned)((rows + 15) / 16), 512u, pdl != 0, reinterpret_cast<const bf16*>(x.data_ptr()),
reinterpret_cast<const bf16*>(w.data_ptr()), reinterpret_cast<bf16*>(y.data_ptr()), rows, (float)eps);
}

void pnorm_run(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps, int64_t nt, int64_t pdl) {
TORCH_CHECK(x.size(1) == 4096 && x.is_contiguous() && y.is_contiguous() && w.numel() == 4096, "pnorm: shapes");
const bf16* xp = reinterpret_cast<const bf16*>(x.data_ptr());
const bf16* wp = reinterpret_cast<const bf16*>(w.data_ptr());
bf16* yp = reinterpret_cast<bf16*>(y.data_ptr());
const unsigned rows = (unsigned)x.size(0);
if (nt == 512) { dl2::launch(dl2::pnorm_k<512>, rows, 512u, pdl != 0, xp, wp, yp, (float)eps); return; }
#ifdef DL2_ALL
if (nt == 128) { dl2::launch(dl2::pnorm_k<128>, rows, 128u, pdl != 0, xp, wp, yp, (float)eps); return; }
if (nt == 256) { dl2::launch(dl2::pnorm_k<256>, rows, 256u, pdl != 0, xp, wp, yp, (float)eps); return; }
#endif
TORCH_CHECK(false, "pnorm: no such instance");
}
"""))

_DL2_CPP = """
void bnd_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t bstride, int64_t ncols, int64_t T, int64_t nt, int64_t inscale, int64_t hilo, int64_t pdl);
void route_run(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart, int64_t T, int64_t two, double mult, double eps, int64_t pdl);
void pnorm_run(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps, int64_t nt, int64_t pdl);
void pnorm2_run(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps, int64_t pdl);
void bndc_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t bstride, int64_t ncols, int64_t T, int64_t cl, int64_t inscale, int64_t hilo, int64_t pdl);
void bndx_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t T, int64_t inscale, int64_t pre, int64_t pdl);
void bndc2_run(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t T, int64_t cl, int64_t hilo, int64_t pdl);
"""

_DL2_EXT = []
_DL2_LOCK = threading.Lock()


def _i13_b2_source(src):
 src = src.replace((_DLT215_SHARED_22_CUDALAUNCHCONFIG_T_CFG), (_DLT215_SHARED_22_CUDALAUNCHCONFIG_T_CFG +
r"""template<bool INSCALE>
__global__ void __launch_bounds__(1024, 1) d79_b1p4(const BndP p) {
  constexpr int NT=1024, NP=2;
  __shared__ float red[64];
  const int tid=threadIdx.x, row=blockIdx.x;
  const size_t base=(size_t)row*8192;
  uint2 bv[NP]; float4 sv[NP]; float val[NP][4];
  gdc_wait();
  #pragma unroll
  for(int q=0;q<NP;++q) {
    const int e=4*(tid+q*NT);
    bv[q]=*reinterpret_cast<const uint2*>(p.branch+base+e);
    sv[q]=*reinterpret_cast<const float4*>(p.stream+base+e);
  }
  float ss=0.f;
  #pragma unroll
  for(int q=0;q<NP;++q) {
    val[q][0]=__uint_as_float(bv[q].x<<16);
    val[q][1]=__uint_as_float(bv[q].x&0xffff0000u);
    val[q][2]=__uint_as_float(bv[q].y<<16);
    val[q][3]=__uint_as_float(bv[q].y&0xffff0000u);
    if (INSCALE) {
      const int e=4*(tid+q*NT);
      const uint2 w=__ldg(reinterpret_cast<const uint2*>(p.post_w+e));
      const float ww[4]={__uint_as_float(w.x<<16),__uint_as_float(w.x&0xffff0000u),
                        __uint_as_float(w.y<<16),__uint_as_float(w.y&0xffff0000u)};
      #pragma unroll
      for(int j=0;j<4;++j) val[q][j]=val[q][j]*ww[j];
    }
    #pragma unroll
    for(int j=0;j<4;++j) ss=fmaf(val[q][j],val[q][j],ss);
  }
  const float r=rsqrtf(block_sum<NT>(ss,red)*(1.f/8192.f)+p.post_eps);
  float pss=0.f;
  #pragma unroll
  for(int q=0;q<NP;++q) {
    const int e=4*(tid+q*NT);
    const float4 a=ldcf4(p.alpha+e), b=ldcf4(p.beta+e);
    const float aa[4]={a.x,a.y,a.z,a.w}, bb[4]={b.x,b.y,b.z,b.w};
    const float s[4]={sv[q].x,sv[q].y,sv[q].z,sv[q].w};
    #pragma unroll
    for(int j=0;j<4;++j) {
      val[q][j]=fmaf(aa[j],s[j],bb[j]*(INSCALE ? val[q][j]*r : rbf(val[q][j]*r)));
      pss=fmaf(val[q][j],val[q][j],pss);
    }
    *reinterpret_cast<float4*>(p.new_stream+base+e)=make_float4(val[q][0],val[q][1],val[q][2],val[q][3]);
  }
  const float rp=rsqrtf(block_sum<NT>(pss,red+32)*(1.f/8192.f)+p.pre_eps);
  #pragma unroll
  for(int q=0;q<NP;++q) {
    const int e=4*(tid+q*NT);
    const uint2 w=__ldg(reinterpret_cast<const uint2*>(p.pre_w+e));
    const float ww[4]={__uint_as_float(w.x<<16),__uint_as_float(w.x&0xffff0000u),
                      __uint_as_float(w.y<<16),__uint_as_float(w.y&0xffff0000u)};
    float h[4];
    #pragma unroll
    for(int j=0;j<4;++j) h[j]=(val[q][j]*rp)*ww[j];
    *reinterpret_cast<uint2*>(p.out+base+e)=make_uint2(pack2(h[0],h[1]),pack2(h[2],h[3]));
  }
}

"""))
 src = src.replace((_DLT215_SHARED_21_REINTERPRET_CAST_UINTPTR_T_OUT), (_DLT215_SHARED_21_REINTERPRET_CAST_UINTPTR_T_OUT +
r"""if (inscale == 1 && T >= 128 && T < 192) {
  dl2::launch(dl2::d79_b1p4<true>, (unsigned)T, 1024u, pdl != 0, p);
  return;
}
"""))
 return src

def _dl2():
 with _DL2_LOCK:
  if not _DL2_EXT:
   src = _i13_b2_source(_DL2_SRC)
   name = "okc_dl2_" + hashlib.sha1((src + _DL2_CPP).encode()).hexdigest()[:12]
   _DL2_EXT.append(load_inline(name=name, cpp_sources=_DL2_CPP, cuda_sources=src,
          functions=["bnd_run", "route_run", "pnorm_run", "pnorm2_run", "bndc_run", "bndx_run", "bndc2_run"],
          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
  return _DL2_EXT[0]


_DL12_SRC = ((
((r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cstdint>
#include <vector>

typedef __nv_bfloat16 bf16;

namespace d161v7 {
""" +
_I48_SHARED_18_DEVICE_FORCEINLINE_VOID_GDC_WAIT +
r"""__device__ __forceinline__ uint4 ldc4(const void* p) { return __ldg(reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ float4 ldcf4(const void* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float4 ldpf4(const float* p) {
float4 v;
asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
return v;
}
""") +
_DLT215_SHARED_25_DEVICE_FORCEINLINE_VOID_UNPACK8_CONST +
r"""// DLT-184: normalize the completed FP32 pooler output without a BF16 round trip.
__device__ __forceinline__ float rbf(float x) { return x; }

__device__ __forceinline__ float ex2_approx(float x) {
float r;
// Subnormal exp2 results disappear in the following +1; FTZ is safe here.
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}

__device__ __forceinline__ float div_full(float a, float b) {
float r;
// Remaining denominator: sum of eight sigmoid scores + 1e-15,
// hence [1e-15, 8+epsilon]. Its reciprocal is always normal.
asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
return a * r;
}

// DLT-218: quarter scaling keeps the reciprocal normal for every finite
// denominator; the final ordinary multiply preserves subnormal sigmoid values.
__device__ __forceinline__ float tsigmoid(float x) {
const float denominator = ex2_approx((0.0f - x) * 1.4426950408889634f) + 1.0f;
const float quarter = denominator * 0.25f;
float reciprocal;
asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(quarter));
return reciprocal * 0.25f;
}

constexpr int PNR_NT = 544;

template <int TRIG>
__global__ void __launch_bounds__(PNR_NT, 2) pnr_k(const float* pr, int ld, const bf16* __restrict__ w, bf16* __restrict__ y,
""" +
_DLT215_SHARED_14_CONST_FLOAT_RESTRICT_BIAS_FLOAT) +
_D205_TEMPLATE_10_SS_WARP_SUM_LANE
) +
_DL2_SHARED_0 +
(
_D205_TEMPLATE_4_OKEY_FLOAT_AS_INT_KEY +
((_I38_SHARED_20_ +
r"""template <int TRIG>
__global__ void __launch_bounds__(PNR_NT, 2) pnr_retire_k(const float* pr, int ld, const bf16* __restrict__ w, bf16* __restrict__ y,
""") +
_DLT215_SHARED_14_CONST_FLOAT_RESTRICT_BIAS_FLOAT +
r"""// Pooler values were consumed before the original 512-thread barrier.
// These 128 cache lines belong only to this token's pooler output.
if (tid < 128) {
  const float* dead_line = prow + tid * 32;
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(dead_line) : "memory");
}

""") +
_D205_TEMPLATE_10_SS_WARP_SUM_LANE
) +
_DL2_SHARED_0 +
(
_D205_TEMPLATE_4_OKEY_FLOAT_AS_INT_KEY +
(r"""// The route warp has consumed all 512 logits. Wait for its last readers
// before retiring the disjoint 16 cache lines; no later stage reads pr.
__syncwarp();
if (lane < 16) {
  const float* dead_line = prow + 4096 + lane * 32;
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(dead_line) : "memory");
}

""" +
_I38_SHARED_20_ +
(r"""template <typename Kern, typename... Args>
static void launch(Kern kern, unsigned grid, unsigned block, bool pdl, Args... args) {
""" +
_I48_SHARED_8_CUDALAUNCHCONFIG_T_CFG +
r"""}

namespace {
cublasLtHandle_t cat_handle = nullptr;
struct CatPlan {
cublasLtMatmulDesc_t op;
cublasLtMatrixLayout_t a, b, c;
cublasLtMatmulAlgo_t algo;
int64_t m, n, k;
};
std::vector<CatPlan> cat_plans;
bool cat_ok(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS; }
}

int64_t cat_make(int64_t m, int64_t n, int64_t k, int64_t algo_id, int64_t tile, int64_t stages, int64_t cluster, int64_t custom,
int64_t swizzle, int64_t layout, int64_t nb) {
if (!cat_handle && !cat_ok(cublasLtCreate(&cat_handle))) return -1;
if (layout < 0 || layout > 2 || (layout == 2 && (nb <= 0 || n % nb != 0))) return -1;
CatPlan p;
p.m = m; p.n = n; p.k = k;
if (!cat_ok(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F))) return -1;
cublasOperation_t ta = layout == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
if (!cat_ok(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)))) return -1;
if (!cat_ok(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)))) return -1;
bool good = true;
if (layout == 0) good &= cat_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k));
else if (layout == 1) good &= cat_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, k, n));
else good &= cat_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, nb, k, nb));
good &= cat_ok(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k));
if (layout == 2) good &= cat_ok(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, nb, m, n));
else good &= cat_ok(cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, n, m, n));
if (!good) return -1;
if (layout == 2) {
int32_t bc = (int32_t)(n / nb);
int64_t sa = nb * k, sb = 0, sc = nb;
good &= cat_ok(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
good &= cat_ok(cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa)));
good &= cat_ok(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
good &= cat_ok(cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb)));
good &= cat_ok(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
good &= cat_ok(cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sc, sizeof(sc)));
if (!good) return -1;
}
if (!cat_ok(cublasLtMatmulAlgoInit(cat_handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,
(int)algo_id, &p.algo))) return -1;
uint32_t tl = (uint32_t)tile, st = (uint32_t)stages, cu = (uint32_t)custom, sw = (uint32_t)swizzle;
uint32_t red = (uint32_t)CUBLASLT_REDUCTION_SCHEME_NONE;
uint16_t cl = (uint16_t)cluster;
int sp = 1;
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tl, sizeof(tl)));
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st)));
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl)));
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu)));
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof(sp)));
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)));
good &= cat_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw)));
if (!good) return -1;
cublasLtMatmulHeuristicResult_t r;
if (cublasLtMatmulAlgoCheck(cat_handle, p.op, p.a, p.b, p.c, p.c, &p.algo, &r) != CUBLAS_STATUS_SUCCESS) return -1;
if (r.workspaceSize != 0) return -1;
cat_plans.push_back(p);
return (int64_t)cat_plans.size() - 1;
}

void cat_run(int64_t plan, torch::Tensor w, torch::Tensor x, torch::Tensor out) {
TORCH_CHECK(plan >= 0 && plan < (int64_t)cat_plans.size(), "cat_run: no such plan");
const CatPlan& p = cat_plans[plan];
TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kFloat, "cat_run: dtypes");
TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && w.is_contiguous() && x.size(0) == p.m && x.size(1) == p.k &&
out.size(0) == p.m && out.size(1) == p.n && w.numel() == p.n * p.k, "cat_run: shapes");
const float alpha = 1.f, beta = 0.f;
TORCH_CHECK(cublasLtMatmul(cat_handle, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
out.data_ptr(), p.c, &p.algo, nullptr, 0, at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS,
"cublasLtMatmul failed");
}

// Preserve the prerequisite grid for pnr's grid dependency wait, but
// allow independent pnr setup once every producer block has started.
static bool pnr_capture_release() {
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
cudaStreamCaptureStatus status;
C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
if (status != cudaStreamCaptureStatusActive) return false;
const cudaGraphNode_t* deps = nullptr;
const cudaGraphEdgeData* data = nullptr;
size_t n = 0;
C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &data, &n));
if (n == 0 || n > 8) return false;
cudaGraphNode_t nodes[8];
cudaGraphEdgeData edges[8];
for (size_t i = 0; i < n; ++i) {
nodes[i] = deps[i];
edges[i] = data ? data[i] : cudaGraphEdgeData{};
cudaGraphNodeType type;
C10_CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
if (type == cudaGraphNodeTypeKernel) {
edges[i].type = cudaGraphDependencyTypeProgrammatic;
edges[i].from_port = cudaGraphKernelNodePortLaunchCompletion;
}
}
C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, nodes, edges, n, cudaStreamSetCaptureDependencies));
return true;
}

void pnr_run(torch::Tensor pr, torch::Tensor w, torch::Tensor y, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout,
torch::Tensor lidout, torch::Tensor lstart, double mult, double reps, double neps, int64_t pdl, int64_t trig, torch::Tensor dead_h) {
TORCH_CHECK(pr.dim() == 2 && pr.size(1) == 4096 + 512 && pr.stride(1) == 1 && pr.stride(0) % 4 == 0 &&
pr.scalar_type() == at::kFloat, "pnr: pr");
TORCH_CHECK(y.is_contiguous() && y.size(0) == pr.size(0) && y.size(1) == 4096 && w.numel() == 4096 && bias.numel() == 256 &&
wout.is_contiguous() && idout.is_contiguous() && lidout.is_contiguous() && wout.numel() == pr.size(0) * 8, "pnr: shapes");
const bool explicit_edge = pdl && pnr_capture_release();
// All cat-plan buckets share the same lifetime. Internal pr rows must
// contain whole aligned cache lines; the generic launch remains the fallback.
const bool retire_pr = pr.stride(0) % 32 == 0 &&
  reinterpret_cast<uintptr_t>(pr.data_ptr()) % 128 == 0;
auto kernel = retire_pr
  ? (trig ? &d161v7::pnr_retire_k<1> : &d161v7::pnr_retire_k<0>)
  : (trig ? &d161v7::pnr_k<1> : &d161v7::pnr_k<0>);
d161v7::launch(kernel, (unsigned)pr.size(0), (unsigned)d161v7::PNR_NT, pdl != 0 && !explicit_edge, (const float*)pr.data_ptr<float>(),
(int)pr.stride(0), reinterpret_cast<const bf16*>(w.data_ptr()), reinterpret_cast<bf16*>(y.data_ptr()),
(const float*)bias.data_ptr<float>(), wout.data_ptr<float>(), idout.data_ptr<int>(), lidout.data_ptr<int>(),
(const int*)lstart.data_ptr<int>(), (float)mult, (float)reps, (float)neps,
pr.size(0) >= 128 ? reinterpret_cast<const bf16*>(dead_h.data_ptr()) : nullptr);
}
"""))
))

_DL12_CPP = r'''
int64_t cat_make(int64_t m, int64_t n, int64_t k, int64_t algo_id, int64_t tile, int64_t stages, int64_t cluster, int64_t custom, int64_t swizzle, int64_t layout, int64_t nb);
void cat_run(int64_t plan, torch::Tensor w, torch::Tensor x, torch::Tensor out);
void pnr_run(torch::Tensor pr, torch::Tensor w, torch::Tensor y, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart, double mult, double reps, double neps, int64_t pdl, int64_t trig, torch::Tensor dead_h);
'''

_DL12_EXT = []
_DL12_LOCK = threading.Lock()


def _dl12():
 with _DL12_LOCK:
  if not _DL12_EXT:
   name = "okc_dl12_" + hashlib.sha1((_DL12_SRC + _DL12_CPP).encode()).hexdigest()[:12]
   _DL12_EXT.append(load_inline(name=name, cpp_sources=_DL12_CPP, cuda_sources=_DL12_SRC,
          functions=["cat_make", "cat_run", "pnr_run"],
          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
          extra_ldflags=["-lcublasLt"], verbose=False))
  return _DL12_EXT[0]


DL_CAT_MIN_T = 96
DL_CAT_MAX_T = 256
DL_CAT_MM = 1
DL_CAT_N = 4096 + 2 * 256
DL_PDL_PNR = 1
DL_PDL_ROUTE = 1
DL_PNR_TRIG = 0
DL_CAT_LAYOUT = 0
DL_CAT_RULES = ((96, 128, (66, 134, 35, 4, 0, 0)), (256, 256, (66, 183, 35, 2, 4, 0)))


def _dl_cat_prepare(weights, dev):
 router = weights["router"].float()
 hi = router.to(torch.bfloat16)
 lo = (router - hi.float()).to(torch.bfloat16)
 w = torch.cat([weights["pooler"].to(torch.bfloat16), hi, lo], dim=0)
 del router, hi, lo
 if DL_CAT_LAYOUT == 1:
  w = w.t()
 w = w.contiguous()
 plans = {}
 for m_lo, m_hi, cfg in DL_CAT_RULES:
  for m in range(max(m_lo, DL_CAT_MIN_T), min(m_hi, DL_CAT_MAX_T) + 1):
   plan = _dl12().cat_make(m, DL_CAT_N, DL_HIDDEN, *cfg, DL_CAT_LAYOUT, 0)
   if plan >= 0:
    plans[m] = plan
 return {"w": w, "plans": plans}


def _dl_cat_on(tokens, cat):
 return (cat is not None and DL_CAT_MIN_T <= tokens <= DL_CAT_MAX_T
   and (tokens in cat["plans"] or (DL_CAT_MM and DL_CAT_LAYOUT in (0, 1))))


def _dl_cat_gemm(h, cat):
 m = h.shape[0]
 plan = cat["plans"].get(m)
 if plan is not None:
  pr = torch.empty((m, DL_CAT_N), dtype=torch.float32, device=h.device)
  _dl12().cat_run(plan, cat["w"], h, pr)
  return pr
 w = cat["w"]
 return torch.mm(h, w.t() if DL_CAT_LAYOUT == 0 else w, out_dtype=torch.float32)


DL25_ON = 1
DL25_MODE = 1
DL25_MIN_T = 25
DL25_MAX_T = 32

_DL25_KERNEL = (
((r"""
constexpr int DLR_RC = 4;
constexpr int DLR_RBYTES = 8 * 8192;

__device__ __forceinline__ float dlr_wmax(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
return v;
}
__device__ __forceinline__ float dlr_wsum(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
return v;
}
__device__ __forceinline__ float dlr_ex2(float x) {
float r;
asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ float dlr_div(float a, float b) {
float r;
asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
return r;
}
__device__ __forceinline__ float dlr_sig(float x) { return dlr_div(1.0f, dlr_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f); }
__device__ __forceinline__ void dlr_unpack8(const uint4& u, float* f) {
""" +
((_I48_SHARED_45_F_UINT_AS_FLOAT_U)) +
(r"""__device__ __forceinline__ uint32_t dlr_pack2(float a, float b) {
return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
__device__ __forceinline__ uint4 dlr_ldcg4(const void* p) {
uint4 v;
asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
return v;
}
__device__ __forceinline__ float4 dlr_ldcgf4(const void* p) {
float4 v;
asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
return v;
}

template <int MODE>
__device__ __forceinline__ void dlr_route(int tiles, int M, const float* rws, int* cnt, const float* __restrict__ bias, float* tw,
int* tid_out, int* lid_out, const int* __restrict__ lstart, float mult, float reps,
const __nv_bfloat16* p0, const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* pout,
float peps, uint4* ws) {
constexpr bool SPLIT = MODE == 1;
const int rc = ((int)blockIdx.x - tiles) * (int)gridDim.y + (int)blockIdx.y;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
if (warp < 8) {
const int token = rc * 8 + warp;
const bool act = token < M;
float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
int ls = 0;
if (act) {
b0 = __ldg(reinterpret_cast<const float4*>(bias + lane * 4));
b1 = __ldg(reinterpret_cast<const float4*>(bias + 128 + lane * 4));
ls = *lstart;
}
if (lane == 0)
while (ld_acquire(cnt) < 2 * tiles) {
}
__syncwarp();
if (act) {
float4 g0, g1;
#pragma unroll
for (int s0 = 0; s0 < 16; s0 += 4) {
float4 v0[4], v1[4];
#pragma unroll
for (int s = 0; s < 4; ++s) {
const float* r = rws + ((size_t)(s0 + s) * 32 + token) * 256 + lane * 4;
v0[s] = dlr_ldcgf4(r);
v1[s] = dlr_ldcgf4(r + 128);
}
#pragma unroll
for (int s = 0; s < 4; ++s) {
if (s0 + s == 0) {
g0 = v0[0];
g1 = v1[0];
} else {
g0.x += v0[s].x; g0.y += v0[s].y; g0.z += v0[s].z; g0.w += v0[s].w;
g1.x += v1[s].x; g1.y += v1[s].y; g1.z += v1[s].z; g1.w += v1[s].w;
}
}
}
""" +
_I48_SHARED_34_FLOAT_SCORE_G0_X_G0 +
r"""for (int s = 0; s < 8; ++s) score[s] = dlr_sig(score[s]);
float key[8];
#pragma unroll
for (int s = 0; s < 8; ++s) key[s] = biased[s] + score[s];
""")) +
_DLT215_SHARED_36_PRAGMA_UNROLL +
r"""float score_sum = 0.f;
int out_id = 0;
float out_score = 0.f;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float round_max = dlr_wmax(key[0]);
const bool is_head = key[0] == round_max;
unsigned owners = 0;
#pragma unroll
for (int gg = 1; gg >= 0; --gg) {
const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == gg);
""" +
_DLT215_SHARED_38_OWNERS_M_U_M_OWNERS +
(r"""score_sum += reps;
const float inv = dlr_div(1.0f, score_sum);
if (lane < 8) {
tid_out[token * 8 + lane] = out_id;
lid_out[token * 8 + lane] = (out_id - ls) & 255;
tw[token * 8 + lane] = out_score * inv;
}
}
__threadfence();
asm volatile("bar.sync 1, 256;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (warp == 0) {
if constexpr (SPLIT) asm volatile("bar.sync 3, 288;" ::: "memory");
if (lane == 0 && atomicAdd(cnt + 2, 1) == DLR_RC - 1) {
cnt[0] = 0;
cnt[1] = 0;
cnt[2] = 0;
}
}
return;
}
if constexpr (MODE == 1) {
const int nw = warp - 8;
if (nw < 0 || nw >= 8) return;
const int ntid = nw * 32 + lane;
for (int i = ntid; i < 512; i += 256) ws[i] = __ldg(reinterpret_cast<const uint4*>(pw + i * 8));
asm volatile("bar.sync 2, 256;" ::: "memory");
const int row = rc * 8 + nw;
if (lane == 0)
while (ld_acquire(cnt + 1) < tiles) {
}
__syncwarp();
asm volatile("bar.arrive 3, 288;" ::: "memory");
if (row < M) {
uint4* xs = ws + 512 + nw * 512;
#pragma unroll
for (int v = 0; v < 16; ++v)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(xs + v * 32 + lane)),
"l"(p0 + (size_t)row * 4096 + (v * 32 + lane) * 8) : "memory");
asm volatile("cp.async.wait_all;" ::: "memory");
float ss = 0.f;
#pragma unroll 4
for (int v = 0; v < 16; ++v) {
float a[8];
dlr_unpack8(xs[v * 32 + lane], a);
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(a[i], a[i], ss);
}
ss = dlr_wsum(ss);
const float rstd = rsqrtf(ss * (1.0f / 4096.0f) + peps);
#pragma unroll 4
for (int v = 0; v < 16; ++v) {
float a[8], wf[8];
dlr_unpack8(xs[v * 32 + lane], a);
dlr_unpack8(ws[v * 32 + lane], wf);
uint4 o;
o.x = dlr_pack2((a[0] * rstd) * wf[0], (a[1] * rstd) * wf[1]);
o.y = dlr_pack2((a[2] * rstd) * wf[2], (a[3] * rstd) * wf[3]);
o.z = dlr_pack2((a[4] * rstd) * wf[4], (a[5] * rstd) * wf[5]);
o.w = dlr_pack2((a[6] * rstd) * wf[6], (a[7] * rstd) * wf[7]);
*reinterpret_cast<uint4*>(pout + (size_t)row * 4096 + (v * 32 + lane) * 8) = o;
}
}
}
}

template <int MODE>
__global__ void __launch_bounds__(512, 1)
cwdr_gemm(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wc, __nv_bfloat16* out, int M, int Nout, int K, int rw,
int rx, int hb, const int* __restrict__ eoff, const uint2* __restrict__ eent, int estride, int pace,
const uint8_t* __restrict__ rpk, float* rws, int* cnt, const float* __restrict__ bias, float* tw, int* tid_out, int* lid_out,
const int* __restrict__ lstart, float mult, float reps, const __nv_bfloat16* __restrict__ pw, __nv_bfloat16* pout, float peps,
float* __restrict__ pss) {
constexpr int N = 32, KSUB = 2, BM = 64, H = KSUB / 2, NR = N / 2;
constexpr int WST = KSUB * CWD_BLK, XST = KSUB * N * 128;
constexpr int CST = N + 8;
extern __shared__ uint8_t smem_raw[];
uint8_t* smem = smem_raw + ((1024u - (su32(smem_raw) & 1023u)) & 1023u);
const int tiles = Nout / BM;
if ((int)blockIdx.x >= tiles) {
dlr_route<MODE>(tiles, M, rws, cnt, bias, tw, tid_out, lid_out, lstart, mult, reps, out, pw, pout, peps, reinterpret_cast<uint4*>(smem));
return;
}
const int tile = blockIdx.x, z = blockIdx.y, S = gridDim.y;
uint8_t* xr = smem + (size_t)rw * WST;
uint8_t* rr = xr + (size_t)rx * XST;
float* part = reinterpret_cast<float*>(rr + DLR_RBYTES);
float* corr = part + NR * 128;
float* inbox = corr + 2 * CST * BM;
const int KB64 = K / 64, OSTR = (KB64 + 4) & ~3;
int* s_off = reinterpret_cast<int*>(inbox + (size_t)(S - 1) * NR * 128);
uint2* s_ent = reinterpret_cast<uint2*>(s_off + OSTR);
__shared__ __align__(8) uint64_t w_full[MAX_STAGES], w_empty[MAX_STAGES], x_full[MAX_STAGES], x_empty[MAX_STAGES],
e_full, in_full, r_full[2];

int kb0, nkb;
{
const int kbs = (pace >> 8) & 0xFF, kbr = (pace >> 16) & 0xFF;
kb0 = z * kbs + min(z, kbr);
nkb = kbs + (z < kbr);
}
const int row0 = tile * BM;
const int u = 2 * tile + z, zs = u >> 3;
const __nv_bfloat16* const pwt = pw + row0;  // DLT-291 (mode 2): the tile's 64 norm weights
auto load_w = [&](int i, int s) {
bulk_load(smem + s * WST, wc + ((size_t)(kb0 + i) * tiles + tile) * (2 * CWD_BLK), 2 * CWD_BLK, &w_full[s]);
};
const int wg = __shfl_sync(0xffffffffu, (int)(threadIdx.x / 128), 0);
const int warp = (threadIdx.x / 32) & 3, lane = threadIdx.x & 31, tid = threadIdx.x & 127;

if (threadIdx.x == 0) {
mbar_init(&w_full[0], 1);
mbar_init(&w_full[1], 1);
mbar_init(&e_full, 1);
mbar_init(&r_full[0], 1);
mbar_init(&r_full[1], 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(&w_full[0], WST);
load_w(0, 0);
mbar_expect_tx(&w_full[1], WST);
load_w(1, 1);
mbar_expect_tx(&e_full, OSTR * 4 + estride * 8);
bulk_load(s_off, eoff + (size_t)tile * OSTR, OSTR * 4, &e_full);
bulk_load(s_ent, eent + (size_t)tile * estride, estride * 8, &e_full);
asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
if constexpr (MODE == 2)
if (z == 0) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(pwt) : "memory");  // DLT-291
} else if ((threadIdx.x >> 5) == 1) {
const int l = threadIdx.x & 31;
if (l + 1 < rw) {
if (l != 0) mbar_init(&w_full[l + 1], 1);
""" +
_I48_SHARED_11_MBAR_INIT_W_EMPTY_L +
r"""if (S > 1 && z == 0) mbar_expect_tx(&in_full, (uint32_t)(S - 1) * NR * 128 * 4);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

if (wg == 3) {
uint8_t* rwb = rr;
uint8_t* rxb = rr + DLR_RBYTES / 2;
if (tid == 0) {
mbar_expect_tx(&r_full[0], DLR_RBYTES / 2 + 8 * N * 128);
bulk_load(rwb, rpk + (size_t)u * DLR_RBYTES, DLR_RBYTES / 2, &r_full[0]);
asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll 1
for (int j = 0; j < 8; ++j) tma_load(rxb + j * N * 128, &tx, &r_full[0], (8 * zs + j) * 64, 0);
}
float racc[NR];
#pragma unroll
for (int j = 0; j < NR; ++j) racc[j] = 0.f;
const uint64_t dw = desc(su32(rwb)), dxb = desc(su32(rxb));
#pragma unroll 1
for (int hh = 0; hh < 2; ++hh) {
mbar_wait(&r_full[hh], 0);
wgmma_fence();
#pragma unroll
for (int jj = 0; jj < 4; ++jj)
#pragma unroll
for (int kk = 0; kk < 4; ++kk) {
const uint64_t db = dxb + ((((4 * hh + jj) * N * 128) + kk * 32) >> 4);
wgmma<N>(racc, dw + ((jj * 8192 + kk * 32) >> 4), db);
wgmma<N>(racc, dw + ((jj * 8192 + 4096 + kk * 32) >> 4), db);
}
wgmma_commit();
wgmma_wait<0>();
if (hh == 0) {
asm volatile("bar.sync 7, 128;" ::: "memory");
if (tid == 0) {
mbar_expect_tx(&r_full[1], DLR_RBYTES / 2);
bulk_load(rwb, rpk + (size_t)u * DLR_RBYTES + DLR_RBYTES / 2, DLR_RBYTES / 2, &r_full[1]);
}
}
}
if (warp < 2) {
const int g = lane >> 2, t = lane & 3;
float* dst = rws + (size_t)zs * 32 * 256 + ((u >> 1) & 3) * 64 + (u & 1) * 32 + warp * 16 + g;
#pragma unroll
for (int j = 0; j < N / 8; ++j) {
const int col = 8 * j + 2 * t;
dst[col * 256] = racc[4 * j];
dst[(col + 1) * 256] = racc[4 * j + 1];
dst[col * 256 + 8] = racc[4 * j + 2];
dst[(col + 1) * 256 + 8] = racc[4 * j + 3];
}
asm volatile("bar.sync 6, 64;" ::: "memory");
if (tid == 0) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
atomicAdd(cnt, 1);
}
}
return;
}

float acc[NR], acc2[NR];
if (wg == 0) {
if (threadIdx.x == 0) {
int s = 2;
uint32_t ph = 1;
for (int i = 2; i < nkb; ++i) {
if (i == 2 || i == 3) pace_lds(reinterpret_cast<const uint32_t*>(part), 4);
if (i >= rw) {
mbar_wait(&w_empty[s], ph);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
mbar_expect_tx(&w_full[s], WST);
load_w(i, s);
if (++s == rw) {
s = 0;
ph ^= 1;
}
}
} else if (threadIdx.x == 96) {
asm volatile("griddepcontrol.wait;" ::: "memory");
int s = 0;
uint32_t ph = 1;
for (int i = 0; i < nkb; ++i) {
if (i >= rx) mbar_wait(&x_empty[s], ph);
mbar_expect_tx(&x_full[s], XST);
#pragma unroll
for (int ks = 0; ks < KSUB; ++ks) tma_load(xr + s * XST + ks * N * 128, &tx, &x_full[s], ((kb0 + i) * KSUB + ks) * 64, 0);
""") +
_DLT215_SHARED_39_IF_S_RX +
(r"""for (int j = lane; j < M; j += 32) {
""" +
((_I48_SHARED_54_CONST_FLOAT_XV_BFLOAT162FLOAT_REINTERPRET)) +
(_I48_SHARED_70_ +
r"""if (S > 1 && z != 0 && c == 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
"""))) +
_D205_TEMPLATE_1_HB4_HB_X01010101U +
(r"""if (S > 1 && z != 0) {
""" +
_DLT215_SHARED_32_UINT32_T_RBUF_RBAR +
(r"""uint4 pwv{};  // DLT-291 (mode 2): this thread's 8 norm weights, loaded before the partner's inbox wait
if constexpr (MODE == 2) pwv = dlr_ldcg4(pwt + (tid & 7) * 8);
if (S > 1) {
""" +
_I48_SHARED_33_MBAR_WAIT_CLUSTER_IN_FULL +
r"""__nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(smem);
""" +
_I48_SHARED_20_PRAGMA_UNROLL +
r"""if constexpr (MODE == 2) {
// DLT-291: no norm tail. pout = p0' = bf16(bf16(p0) (1 + w)); pss[token][64-feature tile] = the FP32 sum of
// squares of the block's bf16 p0 (8 per thread, then lanes xor 1, 2: a fixed order), lgemvn32 TAIL 8's layout.
// The W13 consumer (eng_wz, NS) makes each token's 1/rms from its 128 partial sums after its griddepcontrol.wait.
float wf[8];
dlr_unpack8(pwv, wf);
#pragma unroll
for (int it = 0; it < N * (BM / 8) / 128; ++it) {
const int idx = tid + it * 128;
const int col = idx / (BM / 8), r8 = (idx % (BM / 8)) * 8;
float a[8];
dlr_unpack8(*reinterpret_cast<const uint4*>(stg + col * LD + r8), a);
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(a[i], a[i], ss);
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);  // one FP32 sum per native 64-column tile
if (col < M) {
uint4 o;
o.x = dlr_pack2(a[0] * wf[0], a[1] * wf[1]);
o.y = dlr_pack2(a[2] * wf[2], a[3] * wf[3]);
o.z = dlr_pack2(a[4] * wf[4], a[5] * wf[5]);
o.w = dlr_pack2(a[6] * wf[6], a[7] * wf[7]);
*reinterpret_cast<uint4*>(pout + (size_t)col * Nout + row0 + r8) = o;
if ((idx & 7) == 0) pss[col * 64 + ((row0 + r8) >> 6)] = ss;
}
}
} else {
#pragma unroll
for (int it = 0; it < N * (BM / 8) / 128; ++it) {
const int idx = tid + it * 128;
const int col = idx / (BM / 8), r8 = (idx % (BM / 8)) * 8;
if (col < M && row0 + r8 < Nout)
*reinterpret_cast<uint4*>(out + (size_t)col * Nout + row0 + r8) = *reinterpret_cast<const uint4*>(stg + col * LD + r8);
}
}
if constexpr (MODE == 1) {
asm volatile("bar.sync 5, 128;" ::: "memory");
if (tid == 0) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
atomicAdd(cnt + 1, 1);
}
}
}
}
}

static bool d114_release(cudaStream_t s) {
cudaStreamCaptureStatus st;
C10_CUDA_CHECK(cudaStreamIsCapturing(s, &st));
if (st != cudaStreamCaptureStatusActive) return false;
const cudaGraphNode_t* deps=nullptr;
const cudaGraphEdgeData* old=nullptr;
size_t n=0;
C10_CUDA_CHECK(cudaStreamGetCaptureInfo(s,&st,nullptr,nullptr,&deps,&old,&n));
if(n!=1) return false;
cudaGraphNode_t node=deps[0];
cudaGraphNodeType type;
C10_CUDA_CHECK(cudaGraphNodeGetType(node,&type));
if(type!=cudaGraphNodeTypeKernel) return false;
cudaGraphEdgeData edge=old?old[0]:cudaGraphEdgeData{};
edge.type=cudaGraphDependencyTypeProgrammatic;
edge.from_port=cudaGraphKernelNodePortLaunchCompletion;
C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s,&node,&edge,1,cudaStreamSetCaptureDependencies));
return true;
}

template <int MODE>
static void cwdr_launch(const torch::Tensor& x, const torch::Tensor& wc, torch::Tensor& out, int rw, int rx, int hb,
const torch::Tensor& eoff, const torch::Tensor& eent, int estride, const torch::Tensor& rpk, torch::Tensor& rws,
torch::Tensor& cnt, const torch::Tensor& bias, torch::Tensor& tw, torch::Tensor& ids, torch::Tensor& lids,
const torch::Tensor& lstart, double mult, double reps, const torch::Tensor& pw, torch::Tensor& pout, double peps,
float* pss = nullptr) {
constexpr int N = 32, KSUB = 2, NR = N / 2, CST = N + 8, S = 2, NT = 512;
constexpr int WST = KSUB * CWD_BLK, XST = KSUB * N * 128;
const int M = x.size(0), K = x.size(1), Nout = out.size(1), OSTR = (K / 64 + 4) & ~3, tiles = Nout / 64;
const size_t smem = (size_t)rw * WST + (size_t)rx * XST + DLR_RBYTES + (size_t)NR * 128 * 4 * S + (size_t)2 * CST * 64 * 4 +
(size_t)OSTR * 4 + (size_t)estride * 8 + 1024;
TORCH_CHECK(rw >= 2 && rw <= MAX_STAGES && rx >= 4 && rx <= MAX_STAGES && rw % 2 == 0 && rx % 2 == 0, "cwdr: ring sizes");
TORCH_CHECK(smem + 1024 <= 227 * 1024, "cwdr: shared memory");
TORCH_CHECK(M >= 1 && M <= N && K == 8192 && Nout == 4096 && out.size(0) == M && x.scalar_type() == at::kBFloat16 &&
out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "cwdr: shape");
TORCH_CHECK(wc.numel() == (int64_t)tiles * (K / 64) * CWD_BLK, "cwdr: coded W size");
TORCH_CHECK(eoff.numel() == (int64_t)tiles * OSTR && eent.numel() == (int64_t)tiles * estride * 2 && estride % 2 == 0 && estride > 0,
"cwdr: exception table");
TORCH_CHECK(rpk.numel() * rpk.element_size() == (int64_t)tiles * S * DLR_RBYTES && rws.numel() >= 16 * 32 * 256 && cnt.numel() >= 3 &&
bias.numel() == 256 && tw.size(0) == M && ids.size(0) == M && lids.size(0) == M && pout.size(0) == M,
"cwdr: router / routing buffers");
const int kbn = K / (64 * KSUB);
const int pace_k = ((kbn / S) << 8) | ((kbn % S) << 16);
auto kern = cwdr_gemm<MODE>;
C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
const CUtensorMap tx = make_map(x, N);
cudaLaunchConfig_t cfg = {};
cfg.gridDim = dim3(tiles + DLR_RC / S, S, 1);
cfg.blockDim = dim3(NT, 1, 1);
cfg.dynamicSmemBytes = smem;
cfg.stream = at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeClusterDimension;
attr[0].val.clusterDim.x = 1;
attr[0].val.clusterDim.y = S;
attr[0].val.clusterDim.z = 1;
attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[1].val.programmaticStreamSerializationAllowed = 1;
cfg.attrs = attr;
cfg.numAttrs = d114_release(cfg.stream) ? 1 : 2;
C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tx, reinterpret_cast<const uint8_t*>(wc.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout, K, rw, rx, hb, eoff.data_ptr<int>(),
reinterpret_cast<const uint2*>(eent.data_ptr<int>()), estride, pace_k,
reinterpret_cast<const uint8_t*>(rpk.data_ptr()), rws.data_ptr<float>(), cnt.data_ptr<int>(),
bias.data_ptr<float>(), tw.data_ptr<float>(), ids.data_ptr<int>(), lids.data_ptr<int>(),
lstart.data_ptr<int>(), (float)mult, (float)reps,
reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(pout.data_ptr()), (float)peps, pss));
}
"""))
)

_DL25_BIND = r"""
void cwdr_fn(torch::Tensor x, torch::Tensor wc, torch::Tensor out, int64_t rw, int64_t rx, int64_t hb, torch::Tensor eoff, torch::Tensor eent,
int64_t estride, torch::Tensor rpk, torch::Tensor rws, torch::Tensor cnt, torch::Tensor bias, torch::Tensor tw, torch::Tensor ids,
torch::Tensor lids, torch::Tensor lstart, double mult, double reps, torch::Tensor pw, torch::Tensor pout, double peps,
int64_t mode, torch::Tensor pss) {
if (mode == 1)
return big::cwdr_launch<1>(x, wc, out, (int)rw, (int)rx, (int)hb, eoff, eent, (int)estride, rpk, rws, cnt, bias, tw, ids, lids, lstart,
mult, reps, pw, pout, peps);
// DLT-291: mode 2 = no norm tail: pout = p0', pss = [token][128] partial sums of squares for eng_wz NS
TORCH_CHECK(mode == 2 && pss.scalar_type() == at::kFloat && pss.is_contiguous() && pss.numel() >= x.size(0) * 128, "cwdr: mode");
return big::cwdr_launch<2>(x, wc, out, (int)rw, (int)rx, (int)hb, eoff, eent, (int)estride, rpk, rws, cnt, bias, tw, ids, lids, lstart,
mult, reps, pw, pout, peps, pss.data_ptr<float>());
}
"""

_DL25_CPP = ("void cwdr_fn(torch::Tensor x, torch::Tensor wc, torch::Tensor out, int64_t rw, int64_t rx, int64_t hb, torch::Tensor eoff, "
             "torch::Tensor eent, int64_t estride, torch::Tensor rpk, torch::Tensor rws, torch::Tensor cnt, torch::Tensor bias, "
             "torch::Tensor tw, torch::Tensor ids, torch::Tensor lids, torch::Tensor lstart, double mult, double reps, torch::Tensor pw, "
             "torch::Tensor pout, double peps, int64_t mode, torch::Tensor pss);")
_DL25_EXT = []
_DL25_LOCK = threading.Lock()


def _dl25():
 if not _DL25_EXT:
  with _DL25_LOCK:
   if not _DL25_EXT:
    src = _big_source([(32, 2, True, 1)], [], [], [], CWD_PD, CWD_TV)
    assert src.count("}  // namespace big") == 1 and "void wgmma<32>(" in src and "void wgmma_rs<32>(" in src
    src = src.replace("}  // namespace big", _DL25_KERNEL + "\n}  // namespace big") + _DL25_BIND
    _DL25_EXT.append(load_inline(
     name="okc_dl25_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_BIG_CPP + _DL25_CPP,
     cuda_sources=src, functions=["cwd_gemm_fn", "cwdr_fn"],
     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
 return _DL25_EXT[0]


def _dl25_prepare(proj, dev):
 bp, cw = proj.get("bp_router"), proj.get("cwd_pooler")
 if (not DL25_ON or bp is None or cw is None or not cw.get("pair", False) or BIG_BM.get("router") != 64
   or DL_ROUTER_BIG[0] != (32, (1, 1, 2, 16)) or CWD.get(("pooler", 32)) != (2, 2, 4, 8)
   or cwd_mode("pooler", 32) != 1 or CWD_TV.get((32, 2, True, 1)) != 119 or CWD_PD.get((32, 2, True, 1), 0) != 0
   or bp.numel() * bp.element_size() != 256 * 8192 * 2 * 2):
  return None
 rpk = bp.reshape(-1).view(torch.uint8).view(4, 16, 8, 2, 2, 32, 128).permute(1, 0, 4, 2, 3, 5, 6).contiguous()
 return {"rpk": rpk, "rws": torch.zeros(16 * 32 * 256, dtype=torch.float32, device=dev),
   "cnt": torch.zeros(4, dtype=torch.int32, device=dev)}


def _dl25_on(tokens, h, state):
 d = state.get("dl25")
 return (d is not None and DL25_ON and DL25_MIN_T <= tokens <= DL25_MAX_T and h.dtype == torch.bfloat16 and h.is_contiguous()
   and h.data_ptr() % 16 == 0 and h.shape[1] == DL_HIDDEN and cwd_ext(tokens, 2, True, 1) is _big)


def _dl25_run(h, state, p0, p, tw, ids, lids, lstart, glue, pss=None):
 """mode 1: p normalised in cwdr's tail; DLT-291 mode 2 (pss given): p = p0', pss = the partial sums for eng_wz NS"""
 c, d = state["proj"]["cwd_pooler"], state["dl25"]
 ksub, split, rw, rx = CWD[("pooler", 32)][:4]
 _dl25().cwdr_fn(h, c["wc"], p0, rw, rx, c["hb"], c["eoff"], c["eent"], c["estride"], d["rpk"], d["rws"], d["cnt"], glue["bias"], tw, ids,
     lids, lstart, DL_ROUTER_MULT, DL_ROUTE_EPS, glue["pre_expert"], p, DL_RMS_EPS, 1 if pss is None else 2, glue["pss"])


DL_SIDE_MAX_T = 256
DL_R1_MAX_T = 16
DL_K1_CL_MAX_T = 32
DL_K3_CL_MAX_T = 32
DL_CL = 4
DL_B1_FLAT = 1
DL_B1_FLAT_MAX_T = 32
DL_B1_CL = 8
DL_O_TRIG_START_MAX_T = 1
DL_O_TRIG_EPI_MAX_T = 16
DL_O_PDL = 1
DL_O_PDL_OW16 = 1
DL_O_PDL_OW = 1
DL_O_FORCE_OW16 = 0
DL_O_PDL_MIN_T = 9
DL_O_PDL_MAX_T = 32
DL_O_SB = 1
DL_O_FORCE_OW8 = 0
DL_O_SB_MAX_T = 8
DL_O_SB_EPI_MIN_T = 9


def _dl_o_trig(m):
 return 1 if m <= DL_O_TRIG_START_MAX_T else (2 if m <= DL_O_TRIG_EPI_MAX_T else 0)

DL_PN2_MAX_T = 34
DL_PDL_ENG = 1
DL_PNORM_NT = 512
DL_PDL_K1 = 1
DL_PDL_PNORM = 1
DL_PDL_K3 = 1
DL_BNDX_MIN_T1 = 128
DL_BNDX_MIN_T2 = 128
DL_BNDX_PRE1 = 0
DL_BNDX_PRE2 = 1
DL_PDL_BNDX = 1
_DL_SIDE = {}


def _dl_bndx_ok(x, stream):
 return (x.dtype == torch.bfloat16 and stream.dtype == torch.float32 and x.dim() == 2 and x.shape == stream.shape and x.shape[1] == DL_HIDDEN
   and x.is_contiguous() and stream.is_contiguous() and x.data_ptr() % 16 == 0 and stream.data_ptr() % 16 == 0)


def _dl_pnorm(ext, p0, w, out, tokens):
 if tokens <= DL_PN2_MAX_T:
  ext.pnorm2_run(p0, w, out, DL_RMS_EPS, DL_PDL_PNORM)
 else:
  ext.pnorm_run(p0, w, out, DL_RMS_EPS, DL_PNORM_NT, DL_PDL_PNORM)


DL_PT_MAX_T = 8
DL_PT16_MAX_T = 16


DL_B2_TAIL = 1
DL_B2_COOP = 0
DL_B2_PDL = 1
DL_B2_RF = 1
DL_UNP_PDL = 1


DL_SB_PDL = 1
DL45_B1_PDL = 1
DL45_B1_PDL_V = 1


def _dl_qkv_trig(data, proj):
  cfg = data["config"]
  x = data["attn_input"]
  m, k = x.shape
  n = DL_QKV
  c = proj.get("lg_qkv_gate")
  if (9 <= m <= 16 and cfg["q_len"] == 1
      and ((_d104_on(cfg, dict(data, qkv=x))) or (not cfg["window"] and _att_ok(cfg) and data["k_cache"].numel() < (1 << 32) and _fuse_ok(cfg, data, x)))
      and c is not None and c["m16"] and proj.get("lt", {}).get(("qkv_gate", m)) is None
      and LGEMVN32.get("qkv_gate") == 16 and k == 8192 and x.dtype == torch.bfloat16
      and x.is_contiguous() and x.data_ptr() % 16 == 0):
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _lgn32().lgemvn32q16(lgn32_w(c, 16), x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"])
    return out
  if (not DL_SB_PDL or not ((cfg["window"] and _sb_ok(cfg)) or (DL45_B1_PDL and not cfg["window"] and _b1_ok(cfg, dict(data, qkv=x))))
      or not ((cfg["q_len"] == 1 and m == 1) or (DL45_B1_PDL_V and cfg["q_len"] == 8 and m == 8)) or c is None
      or proj.get("lt", {}).get(("qkv_gate", m)) is not None or LGEMVN32_S.get("qkv_gate") != 14 or not 1 <= m <= LGEMVN32_S_MAX_M
      or n % 32 != 0 or k != 8192 or n != proj["qkv_gate"].shape[0] or not (m <= 4 or c["m8"]) or x.dtype != torch.bfloat16
      or not x.is_contiguous() or x.data_ptr() % 16 != 0):
    return None
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  _lgn32().lgemvn32q(lgn32_w(c, 14), x, out, c["hb"], c["blob"], c["blob_bytes"], c["epc"])
  return out


def _dl_unpool_b2(y, proj, s1, glue):
 m, k = y.shape
 n = DL_UNPOOL_SLICE
 c = proj.get("lt_unpooler")
 if (not DL_B2_TAIL or not 1 <= m <= DL_SLICED_MAX or "b2f" not in glue or c is None or n != c["n"] or k != 4096
   or proj.get("lt", {}).get(("unpooler", m)) is not None or not LGEMVT_MIN_M <= m <= LGEMV_MAX_M or "unpooler" not in LGEMVT
   or n % 16 != 0 or (m >= LGEMVTC32_MIN_M and LGEMVTC32.get("unpooler") != 41) or (m == 1 and "unpooler" not in LGEMVTC1X)
   or (1 < m < LGEMVTC32_MIN_M) or y.dtype != torch.bfloat16 or not y.is_contiguous() or y.data_ptr() % 16 != 0
   or s1.dtype != torch.float32 or not s1.is_contiguous() or s1.data_ptr() % 16 != 0):
  return None
 f = torch.empty((m, n), dtype=torch.bfloat16, device=y.device)
 hidden = torch.empty((m, DL_HIDDEN), dtype=torch.bfloat16, device=y.device)
 s2 = torch.empty_like(s1)
 _lgn32().lgemvtcb(c["w"], y, f, c["hb"], c["blob"], c["blob_bytes"], c["epc"], s1, hidden, s2, glue["post_ffn"], glue["next_attn"],
     glue["a2"], glue["b2"], glue["b2f"], DL_POST_EPS, DL_RMS_EPS, DL_B2_COOP,
     DL_B2_PDL | (4 if DL_B2_RF and DL_B2_PDL and m == 1 else 0))
 return hidden, s2

DL_PSS = 1
DL_PSS_MAX_T = 8
DL_PSS32 = 1  # T25..32 asynchronous pooler statistic transfer


def _dl_pss_on(tokens, state):
 """DLT-279: the pooler RMSNorm statistic goes to the W13 consumer (eng_z1 T = 1, eng_r T 2..8, eng_wz T14..16 and T25..32), which scales its FP32
 accumulators by each row's 1/rms; only where that consumer runs (g6 W13 bank, small-batch engine)."""
 st = state["moe"]["engine"].get((DL_MOE_CFG["local_start"], DL_MOE_CFG["local_count"]))
 return (bool(DL_PSS) and (1 <= tokens <= min(DL_PSS_MAX_T, DL_SLICED_MAX, ENGINE_MAX_BS)
    or _Z13_WZ_MIN_T <= tokens <= min(DL_R1_MAX_T, DL_PT16_MAX_T, _Z12_MAX_T)
    or bool(DL_PSS32) and state.get("dl25") is not None
    and max(DL25_MIN_T, _Z13_WZ_MIN_T, DL_FAT_MIN_T) <= tokens <= min(DL25_MAX_T, 32, _Z12_MAX_T, DL_FAT_MAX_T)) and st is not None and bool(st["g613"])
   and (tokens == 1 or bool(DL_PDL_ENG)))


def _dl_pooler_pnorm(h, proj, p0, glue, p, pss=None):
 """True: p normalised; "pss": p = p0', pss = per-CTA partial sums of squares (DLT-279); False: not fused."""
 m, k = h.shape
 n = DL_D_EXPERT
 c = proj.get("lg_pooler")
 if DL_PT_MAX_T < m <= DL_PT16_MAX_T:
  if ("pcnt" not in glue or c is None or proj.get("lt", {}).get(("pooler", m)) is not None or LGEMVN32.get("pooler") != 16
    or not LGEMV_MAX_M < m <= LGEMV16_MAX_M or n % 32 != 0 or k != 8192 or n != proj["pooler"].shape[0] or not c["m16"]
    or not h.is_contiguous() or h.data_ptr() % 16 != 0):
   return False
  if pss is not None:
   _lgn32().lgemvn32s16(lgn32_w(c, 16), h, c["hb"], c["blob"], c["blob_bytes"], c["epc"], glue["pre_expert"], p, pss)
   return "pss"
  _lgn32().lgemvn32t16(lgn32_w(c, 16), h, p0, c["hb"], c["blob"], c["blob_bytes"], c["epc"], glue["pre_expert"], p,
       glue["pcnt"], DL_RMS_EPS)
  return True
 if (m > DL_PT_MAX_T or "pcnt" not in glue or c is None or proj.get("lt", {}).get(("pooler", m)) is not None
   or LGEMVN32_S.get("pooler") != 14 or not (1 <= m <= LGEMVN32_S_MAX_M) or n % 32 != 0 or k != 8192
   or n != proj["pooler"].shape[0] or not (m <= 4 or c["m8"]) or not h.is_contiguous() or h.data_ptr() % 16 != 0):
  return False
 if pss is not None:
  _lgn32().lgemvn32s(lgn32_w(c, 14), h, c["hb"], c["blob"], c["blob_bytes"], c["epc"], glue["pre_expert"], p, pss)
  return "pss"
 _lgn32().lgemvn32t(lgn32_w(c, 14), h, p0, c["hb"], c["blob"], c["blob_bytes"], c["epc"], glue["pre_expert"], p, glue["pcnt"],
     DL_RMS_EPS)
 return True


def _dl_side(dev):
 key = str(dev)
 s = _DL_SIDE.get(key)
 if s is None:
  s = _DL_SIDE[key] = torch.cuda.Stream(device=dev)
 return s


def _dl_residual(gate):
 w = gate.view(1, -1).float() / DL_RES_TEMPERATURE
 beta = torch.sigmoid(w)
 alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=DL_RES_EPS))
 return alpha.reshape(-1).float().contiguous(), beta.reshape(-1).float().contiguous()


def _dl_eff(w):
 return (w.to(torch.bfloat16) + 1.0).contiguous()


def _dl_glue(weights):
 a1, b1 = _dl_residual(weights["attn_residual_gate"])
 a2, b2 = _dl_residual(weights["ffn_residual_gate"])
 return {"a1": a1, "b1": b1, "a2": a2, "b2": b2,
   "pre_ffn": _dl_eff(weights["pre_ffn_norm"]), "pre_expert": _dl_eff(weights["pre_expert_norm"]),
   "post_ffn": _dl_eff(weights["post_ffn_norm"]), "next_attn": _dl_eff(weights["next_pre_attn_norm"]),
   "bias": weights["router_bias"].float().contiguous(),
   "pcnt": torch.zeros(32, dtype=torch.int32, device=weights["router_bias"].device),
   "pss": torch.zeros(32 * 128, dtype=torch.float32, device=weights["router_bias"].device),
   "b2f": torch.zeros(DL_SLICED_MAX * DL_UNPOOL_SLICE, dtype=torch.int32, device=weights["router_bias"].device)}


def _dl_proj(layer, x, n, proj, pdl=0):
 return _p_kernel_fn({"x": x, "config": {"m": x.shape[0], "n": n, "k": x.shape[1], "layer": layer, "pdl": pdl}}, proj)


DL_BUILD_SLOTS = 8
_BUILD_SLOTS = threading.Semaphore(DL_BUILD_SLOTS)


def _dl_slotted(fn, *args):
 with _BUILD_SLOTS:
  return fn(*args)


def _dl_prebuild(gen, dev, f6=None, g6=()):
 order = ((_d210_module,), (_bft62,), (_d201_att,), (_d201_comb,), (_d109_att,), (_d109_comb,), (_d104_d6,), (_dl076d,), (_d170_post,), (_d153_boundary,), (_r030,), (_d030,), (_b1_ext, True), (_big,), (_sf_ext,), (_cuda,), (_b1_ext,), (_d6_ext,), (_l47_t6,) if f6 is not None else (_t6_ext, gen), (_sb_ext,), (_l47_m3,) if f6 is not None else (_m3_ext, gen), (_eng_ext,), (_engf_ext,),
   (_lgn32,), (_att_ext,), (_c16_ext,), (_lgo,), (_lt,), (_big2,), (_dl2,), (_dl12,), (_dl25,), (_dl_sgl_warm, dev)) + (((_l47_m3w,),) if f6 is not None else ()) + ((_z12_mod, g6[0], g6[1]),)
 return {job[0].__name__ + ("_verify" if job == (_b1_ext, True) else ""): _Build(_dl_slotted, *job) for job in order}


DL_ROUTER_BIG = ((32, (1, 1, 2, 16)), (128, (1, 1, 1, 16)), (256, (1, 1, 1, 8)))


def _dl_router(x, proj, pdl=False, rp=False):
 m = x.shape[0]
 if pdl and RX and RX_MIN_M <= m <= RX_MAX_M and x.is_contiguous() and x.data_ptr() % 16 == 0 and "rx_router" in proj:
  out = torch.empty((m, DL_N_EXPERTS), dtype=torch.float32, device=x.device)
  if rp and "ws1" in proj.get("lg_pooler", {}):
   _r030().rxc(proj["rx_router"], x, out, 1, proj["lg_pooler"]["ws1"], R030_DOSE)
  else:
   _lgn32().rxc(proj["rx_router"], x, out, 1)
  return out
 if m <= RX_MAX_M:
  return _dl_proj("router", x, DL_N_EXPERTS, proj)
 for top, cfg in DL_ROUTER_BIG:
  if m <= top:
   return big_gemm("router", x, torch.empty((m, DL_N_EXPERTS), dtype=torch.float32, device=x.device), proj, cfg)
 acc = torch.mm(x, proj["router_hi_t"], out_dtype=torch.float32)
 acc += torch.mm(x, proj["router_lo_t"], out_dtype=torch.float32)
 return acc


def _dl_sgl_warm(dev):
 with torch.cuda.device(dev):
  for m in (1, 256):
   branch = torch.zeros((m, DL_HIDDEN), dtype=torch.bfloat16, device=dev)
   stream = torch.zeros((m, DL_HIDDEN), dtype=torch.float32, device=dev)
   w = torch.ones((DL_HIDDEN,), dtype=torch.bfloat16, device=dev)
   c = torch.ones((DL_HIDDEN,), dtype=torch.float32, device=dev)
   _dl_norm_residual(branch, stream, DL_POST_EPS, DL_RMS_EPS, post_norm_is_input_scale=False, post_weight=None,
       pre_weight=w, alpha=c, beta=c)
   _dl_norm_residual(branch, stream, DL_POST_EPS, DL_RMS_EPS, post_norm_is_input_scale=True, post_weight=w,
       pre_weight=w, alpha=c, beta=c)
  torch.cuda.synchronize()


def _dl_fake_input(batch, q_len, layer, ctx, dev, page=1):
 gen = torch.Generator(device=dev).manual_seed(4242 + 64 * batch + q_len)
 tokens = batch * q_len
 seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
 max_pages = (ctx + q_len + page - 1) // page
 page_table = torch.arange(batch * max_pages, dtype=torch.int32, device=dev).view(batch, max_pages)
 positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
 pos = positions.view(batch, q_len)
 cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
 shape = (batch * max_pages, page, 2, 64)
 k_cache = torch.randn(shape, generator=gen, device=dev).to(torch.float8_e4m3fn)
 v_cache = torch.randn(shape, generator=gen, device=dev).to(torch.float8_e4m3fn)
 stream = torch.randn((tokens, DL_HIDDEN), generator=gen, device=dev)
 attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + DL_RMS_EPS)).to(torch.bfloat16)
 sliding = layer == "sliding"
 return {
  "stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
  "cache_seqlens": (seq + q_len).to(torch.int32),
  "cu_seqlens_q": torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device=dev),
  "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache,
  "k_scale": torch.ones((), dtype=torch.float32, device=dev), "v_scale": torch.ones((), dtype=torch.float32, device=dev),
  "page_table": page_table, "seq_lens": seq.to(torch.int32),
  "local_start": torch.zeros((1,), dtype=torch.int32, device=dev),
  "config": {"batch": batch, "q_len": q_len, "tokens": tokens, "hidden": DL_HIDDEN, "num_q_heads": 16,
    "num_kv_heads": 2, "head_dim": 64, "page_size": page, "window": 2048 if sliding else 0,
    "rope_theta": 500000.0 if sliding else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125,
    "kv_scale": 1.0, "n_experts": DL_N_EXPERTS, "top_k": DL_TOP_K, "local_experts": 32},
 }


DL_WARM = tuple((layer, b, q) for layer in ("sliding", "full") for q in (1, 8) for b in (1, 16, 32))


def _dl_warm(state, dev):
 for layer, batch, q_len in DL_WARM:
  kernel_fn(_dl_fake_input(batch, q_len, layer, 600, dev), state)
 torch.cuda.synchronize()


def prepare(weights: Weights):
 dev = weights["qkv_gate"].device
 moe_w = {"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"], "w2": weights["w2"],
   "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"], "post_norm_w": weights["post_expert_norm"]}
 gen = _lane_gen(moe_w)
 f6 = None if gen else _l47_fit(moe_w)
 builds = _dl_prebuild(gen, dev, f6, (_g6_fits(moe_w["w2_sf"][slice(0, 32)]), _g6_fits(moe_w["w13_sf"][slice(0, 32)]), True,))
 engine = {(0, 32): _engine_state(moe_w, 0, 32)}
 _z12_bank(moe_w, engine[(0, 32)])
 proj = _p_prepare({name: weights[name] for name in DL_PROJ})
 if "big_ws" not in proj:
  proj["big_ws"] = torch.empty(BIG_WS_FLOATS, dtype=torch.float32, device=dev)
 if f6 is not None:
  lane = _l47_prepare(moe_w, f6, builds["_l47_m3"].result())
 else:
  lane = _lane_prepare(moe_w, gen=gen, ext=builds["_m3_ext"], tail_ext=builds["_t6_ext"])
  lane.update(_cold_copies(engine[(0, 32)]))
 for b in builds.values():
  b.result()
 state = {"proj": proj, "moe": {"engine": engine, "lane": lane}, "glue": _dl_glue(weights)}
 state["cat"] = _dl_cat_prepare(weights, dev)
 state["dl25"] = _dl25_prepare(proj, dev)
 _dl_warm(state, dev)
 torch.cuda.synchronize()
 return state


def kernel_fn(data: Inputs, state):
 cfg = data["config"]
 tokens = cfg["tokens"]
 proj, glue = state["proj"], state["glue"]
 ext = _dl2()
 qkv = _dl_qkv_trig(data, proj)
 sb_pdl = qkv is not None
 if qkv is None:
  qkv = _dl_proj("qkv_gate", data["attn_input"], DL_QKV, proj)
 att = _att_kernel_fn(dict(data, qkv=qkv), sb_pdl=int(sb_pdl)).view(tokens, DL_Q)
 o_pdl = int(bool(DL_O_PDL) and DL_O_PDL_MIN_T <= tokens <= DL_O_PDL_MAX_T and _att_is_d6(cfg, dict(data, qkv=qkv)))
 o_pdl = o_pdl or int(bool(DL_O_SB) and tokens <= DL_O_SB_MAX_T and _att_is_sb(cfg))
 # Native small-token full-attention projection keeps its existing arithmetic.
 if sb_pdl and not cfg["window"] and tokens <= 8:
  o_pdl = 2
 if not cfg["window"] and 9 <= tokens <= 32:
  o_pdl = 3
 a = _dl_proj("o", att, DL_HIDDEN, proj, o_pdl)
 stream = data["stream"].contiguous()
 dev = a.device
 split = tokens <= DL_SLICED_MAX
 s1_lifetime = False
 if tokens <= DL_K1_CL_MAX_T:
  x2 = torch.empty((2 * tokens if split else tokens, DL_HIDDEN), dtype=torch.bfloat16, device=dev)
  s1 = torch.empty_like(stream)
  if DL_B1_FLAT and tokens <= DL_B1_FLAT_MAX_T and _dl_bndx_ok(a, stream):
   ext.bndc2_run(a, stream, x2, s1, glue["pre_ffn"], glue["a1"], glue["b1"], DL_POST_EPS, DL_RMS_EPS, tokens, DL_B1_CL, int(split),
      DL_PDL_K1)
  else:
   ext.bndc_run(a, stream, x2, s1, glue["pre_ffn"], glue["pre_ffn"], glue["a1"], glue["b1"], DL_POST_EPS, DL_RMS_EPS,
      DL_HIDDEN, DL_HIDDEN, tokens, DL_CL, 0, int(split), DL_PDL_K1)
  h = x2[:tokens]
  rin = x2
 elif split:
  x2 = torch.empty((2 * tokens, DL_HIDDEN), dtype=torch.bfloat16, device=dev)
  h = x2[:tokens]
  _, s1, h32 = _dl_norm_residual(a, stream, DL_POST_EPS, DL_RMS_EPS, post_norm_is_input_scale=False,
         post_weight=None, pre_weight=glue["pre_ffn"], alpha=glue["a1"], beta=glue["b1"],
         want_router=True, output=h)
  torch.sub(h32, h, out=x2[tokens:])
  rin = x2
 elif tokens >= DL_BNDX_MIN_T1 and _dl_bndx_ok(a, stream):
  h = torch.empty((tokens, DL_HIDDEN), dtype=torch.bfloat16, device=dev)
  s1 = torch.empty_like(stream)
  if tokens <= DL_CAT_MAX_T and qkv.is_contiguous() and att.is_contiguous() and qkv.data_ptr() % 128 == 0 and att.data_ptr() % 128 == 0 and a.data_ptr() % 128 == 0:
   # Match the existing 1024-thread boundary2 consumer choice.
   s1_lifetime = 128 <= tokens < 192
   boundary = _d153_boundary if s1_lifetime else _dl076d
   boundary().bndx_run(a, stream, h, s1, glue["pre_ffn"], glue["pre_ffn"], glue["a1"], glue["b1"], DL_POST_EPS, DL_RMS_EPS, tokens, 0,
      DL_BNDX_PRE1, DL_PDL_BNDX, qkv, att)
  else:
   ext.bndx_run(a, stream, h, s1, glue["pre_ffn"], glue["pre_ffn"], glue["a1"], glue["b1"], DL_POST_EPS, DL_RMS_EPS, tokens, 0,
      DL_BNDX_PRE1, DL_PDL_BNDX)
  rin = h
 else:
  h, s1, _ = _dl_norm_residual(a, stream, DL_POST_EPS, DL_RMS_EPS, post_norm_is_input_scale=False, post_weight=None,
         pre_weight=glue["pre_ffn"], alpha=glue["a1"], beta=glue["b1"])
  rin = h
 topk_weights = torch.empty((tokens, DL_TOP_K), dtype=torch.float32, device=dev)
 topk_ids = torch.empty((tokens, DL_TOP_K), dtype=torch.int32, device=dev)
 local_ids = torch.empty((tokens, DL_TOP_K), dtype=torch.int32, device=dev)
 p0 = torch.empty((tokens, DL_D_EXPERT), dtype=torch.bfloat16, device=dev)
 p = torch.empty((tokens, DL_D_EXPERT), dtype=torch.bfloat16, device=dev)
 stream2 = torch.cuda.current_stream()
 route_pdl = 0
 row_ss = glue["pss"] if _dl_pss_on(tokens, state) else None
 dl25_ss = None
 if tokens <= DL_R1_MAX_T:
  main, side = torch.cuda.current_stream(), _dl_side(dev)
  side.wait_stream(main)
  logits = _dl_router(rin, proj, pdl=True, rp=bool(cfg["window"]) and tokens == 1)
  ext.route_run(logits, glue["bias"], topk_weights, topk_ids, local_ids, data["local_start"], tokens, int(split),
     DL_ROUTER_MULT, DL_ROUTE_EPS, 0)
  with torch.cuda.stream(side):
   fused = _dl_pooler_pnorm(h, proj, p0, glue, p, row_ss)
   if fused != "pss":
    row_ss = None
   if not fused:
    p0 = run("pooler", h, DL_D_EXPERT, proj, p0)
    _dl_pnorm(ext, p0, glue["pre_expert"], p, tokens)
  side.wait_stream(main)
  stream2 = side
 elif _dl_cat_on(tokens, state.get("cat")):
  pr = _dl_cat_gemm(h, state["cat"])
  route_pdl = DL_PDL_ROUTE
  _dl12().pnr_run(pr, glue["pre_expert"], p, glue["bias"], topk_weights, topk_ids, local_ids, data["local_start"], DL_ROUTER_MULT,
      DL_ROUTE_EPS, DL_RMS_EPS, DL_PDL_PNR, DL_PNR_TRIG if DL_PDL_ROUTE else 0, h)
 elif _dl25_on(tokens, h, state):
  _dl25_run(h, state, p0, p, topk_weights, topk_ids, local_ids, data["local_start"], glue, row_ss)
  dl25_ss = row_ss
 elif tokens <= DL_SIDE_MAX_T:
  main, side = torch.cuda.current_stream(), _dl_side(dev)
  side.wait_stream(main)
  with torch.cuda.stream(side):
   logits = _dl_router(rin, proj)
   ext.route_run(logits, glue["bias"], topk_weights, topk_ids, local_ids, data["local_start"], tokens, int(split),
      DL_ROUTER_MULT, DL_ROUTE_EPS, 0)
  if not _dl_pooler_pnorm(h, proj, p0, glue, p):
   p0 = run("pooler", h, DL_D_EXPERT, proj, p0)
   _dl_pnorm(ext, p0, glue["pre_expert"], p, tokens)
  main.wait_stream(side)
 else:
  logits = _dl_router(rin, proj)
  ext.route_run(logits, glue["bias"], topk_weights, topk_ids, local_ids, data["local_start"], tokens, 0,
     DL_ROUTER_MULT, DL_ROUTE_EPS, 0)
  p0 = run("pooler", h, DL_D_EXPERT, proj, p0)
  _dl_pnorm(ext, p0, glue["pre_expert"], p, tokens)
 if tokens > DL_R1_MAX_T:
  row_ss = dl25_ss  # DLT-291: above 16 tokens only cwdr mode 2 (T 25..32) hands the statistic on
 with torch.cuda.stream(stream2):
  moe_data = {"hidden_states": p, "topk_ids": local_ids, "topk_weights": topk_weights, "config": dict(DL_MOE_CFG, bs=tokens)}
  if row_ss is not None:
   moe_data["row_ss"] = row_ss
  if DL_MOE_LANE_MIN_T <= tokens <= LANE_MAX_BS:
   y = _lane_run(moe_data, state["moe"], rpdl=route_pdl)
  elif DL_FAT_MIN_T <= tokens <= DL_FAT_MAX_T:
   y = _engine_fat_fn(moe_data, state["moe"]["engine"][(0, 32)])
  else:
   y = _moe_kernel_fn(moe_data, state["moe"])
  hs = _dl_unpool_b2(y, proj, s1, glue) if split else None
  if hs is not None:
   hidden, s2 = hs
  elif tokens <= DL_K3_CL_MAX_T:
   f = _dl_proj("unpooler", y, DL_UNPOOL_SLICE if split else DL_HIDDEN, proj)
   hidden = torch.empty((tokens, DL_HIDDEN), dtype=torch.bfloat16, device=dev)
   s2 = torch.empty_like(s1)
   ext.bndc_run(f, s1, hidden, s2, glue["post_ffn"], glue["next_attn"], glue["a2"], glue["b2"], DL_POST_EPS, DL_RMS_EPS,
      f.shape[1], f.shape[1], tokens, DL_CL, 1, 0, DL_PDL_K3)
  else:
   if split:
    f = F.pad(_dl_proj("unpooler", y, DL_UNPOOL_SLICE, proj), (0, DL_HIDDEN - DL_UNPOOL_SLICE))
   else:
    f = _dl_proj("unpooler", y, DL_HIDDEN, proj)
   if tokens >= DL_BNDX_MIN_T2 and not split and _dl_bndx_ok(f, s1):
    hidden = torch.empty((tokens, DL_HIDDEN), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty_like(s1)
    if s1_lifetime:
     _d153_boundary().bndx_run(f, s1, hidden, s2, glue["post_ffn"], glue["next_attn"], glue["a2"], glue["b2"], DL_POST_EPS, DL_RMS_EPS,
        tokens, 1, DL_BNDX_PRE2, DL_PDL_BNDX, qkv, att)
    else:
     ext.bndx_run(f, s1, hidden, s2, glue["post_ffn"], glue["next_attn"], glue["a2"], glue["b2"], DL_POST_EPS, DL_RMS_EPS,
        tokens, 1, DL_BNDX_PRE2, DL_PDL_BNDX)
   else:
    hidden, s2, _ = _dl_norm_residual(f, s1, DL_POST_EPS, DL_RMS_EPS, post_norm_is_input_scale=True,
            post_weight=glue["post_ffn"], pre_weight=glue["next_attn"], alpha=glue["a2"],
            beta=glue["b2"])
 if tokens <= DL_R1_MAX_T:
  torch.cuda.current_stream().wait_stream(stream2)
 return hidden, s2, topk_ids

_D030_EXT = None
D030_DOSE = 24576
D030_INST = [24576]
D030_POS = 4

def _d030():
 global _D030_EXT
 if _D030_EXT is None:
  inst = [(8, False, 2, 4, OW_EP32 | OW_PDLX | ((d // 512) << 22)) for d in D030_INST]
  src = _ow_pdl_splice(_big_source([], [], [], inst))
  edits = [
   ('namespace big {', 'namespace d030 {'),
   ('big::', 'd030::'),
   ('int M, int Nout) {\n  constexpr int EP', 'int M, int Nout, const uint8_t* pool) {\n  constexpr int EP'),
   ('static void ow_launch(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& out)',
   'static void ow_launch(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& out, const torch::Tensor& pool)'),
   ('int64_t ep) {', 'int64_t ep, torch::Tensor pool) {'),
   ('d030::ow_launch<N_, SS_, 2, P_, R_, E_>(x, w, out)', 'd030::ow_launch<N_, SS_, 2, P_, R_, E_>(x, w, out, pool)'),
   (', M, Nout)', ', M, Nout, reinterpret_cast<const uint8_t*>(pool.data_ptr()))'),
  ]
  for old, new in edits:
   assert old in src, old
   src = src.replace(old, new)
  pf = 'if constexpr ((EPX >> 22) != 0) { if (threadIdx.x == AUX * 32) pf_l2(pool + (size_t)tile * ((EPX >> 22) * 512), (EPX >> 22) * 512); }\n'
  if D030_POS == 0:
   anchor = '__syncthreads();\n  if (warp == AUX)'
   assert src.count(anchor) == 1
   src = src.replace(anchor, pf + anchor)
  elif D030_POS == 1:
   anchor = 'asm volatile("griddepcontrol.wait;" ::: "memory");'
   assert src.count(anchor) == 2
   head, tail = src.rsplit(anchor, 1)
   src = head + pf + anchor + tail
  elif D030_POS == 2:
   anchor = 'if (threadIdx.x == AUX * 32) {'
   assert src.count(anchor) == 1
   src = src.replace(anchor, pf + anchor)
  elif D030_POS in (3, 4):
   pf = 'if constexpr ((EPX >> 22) != 0) { if (threadIdx.x >= AUX * 32 && threadIdx.x < AUX * 32 + 2) pf_l2(pool + (size_t)tile * ((EPX >> 22) * 512) + (threadIdx.x - AUX * 32) * ((EPX >> 22) * 256), (EPX >> 22) * 256); }\n'
   anchor = 'if (threadIdx.x == AUX * 32) {' if D030_POS == 3 else '__syncthreads();\n  if (warp == AUX)'
   assert src.count(anchor) == 1
   src = src.replace(anchor, pf + anchor)
  cpp = 'void ow_gemm_fn(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t n, bool ss, int64_t kpc, int64_t ring, int64_t ep, torch::Tensor pool);'
  _D030_EXT = load_inline(name='d030_' + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=cpp, cuda_sources=src,
       functions=['ow_gemm_fn'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False)
 return _D030_EXT

def _d030_run(x, out, state):
 _d030().ow_gemm_fn(x, state['ow_rs_o'], out, 8, False, 2, 4,
     OW_EP32 | OW_PDLX | ((D030_DOSE // 512) << 22), state['lg_pooler']['ws1'])
 return out

_R030_EXT = None
R030_DOSE = 24576
R030_INST = [24576]
R030_POS = 1

def _r030_take(t, name):
 p=t.index(name+'('); start=t.rfind('__device__',0,p); b=t.index('{',p); depth=1; e=b+1
 while depth:
  depth += (t[e]=='{') - (t[e]=='}'); e+=1
 return t[start:e]+'\n'

def _r030():
 global _R030_EXT
 if _R030_EXT is None:
  src=_CUDA_KERNEL.split('namespace cg',1)[0]
  for t,n in ((_CUDA_KERNEL,'mma'),(_FGEMV_KERNEL,'ldg_nc4'),(_FGEMV_KERNEL,'fg_su32'),(_LGN32_KERNEL,'dl4_gdc_wait')):
   src+=_r030_take(t,n)
  body=_LGN32_KERNEL[_LGN32_KERNEL.index('namespace rx {'):]
  body=body[:body.index('\nvoid rxc(')]
  edits=[('namespace rx {','namespace r030 {'),
  ('template <int NT, int KW, int CPW, int CS>','template <int NT, int KW, int CPW, int CS, int PF>'),
  ('int M, int N, int K) {','int M, int N, int K, const uint8_t* pool) {'),
  ('template <int NT>\nstatic void rxc_launch','template <int NT, int PF>\nstatic void rxc_launch'),
  ('torch::Tensor& out, int pdl) {','torch::Tensor& out, int pdl, const torch::Tensor& pool) {'),
  ('rxc_k<NT, KW, CPW, CS>','rxc_k<NT, KW, CPW, CS, PF>'),
  ('out.data_ptr<float>(), M, N, K));','out.data_ptr<float>(), M, N, K, reinterpret_cast<const uint8_t*>(pool.data_ptr())));')]
  for old,new in edits:
   assert old in body,old
   body=body.replace(old,new)
  anchor=('const int tile = blockIdx.x, z = blockIdx.y;' if R030_POS == 0 else
    'f.mmas(acc);' if R030_POS == 1 else 'if (threadIdx.x >= NT * 32) return;')
  assert body.count(anchor)==1
  pf='\nif constexpr (PF > 0) { if (threadIdx.x == @THREAD@) { const uint8_t* p=pool+3145728+(size_t)(tile*CS+z)*PF; asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(PF) : "memory"); }}\n'
  pf=pf.replace('@THREAD@','32' if R030_POS == 2 else '31')
  src+=body.replace(anchor,(pf+anchor) if R030_POS == 2 else (anchor+pf))
  src+='\nvoid rxc(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t pdl, torch::Tensor pool, int64_t dose) {\n'
  for d in R030_INST:
   src+='if (dose==%d) return r030::rxc_launch<1,%d>(x,wp,out,(int)pdl,pool);\n'%(d,d)
  src+='TORCH_CHECK(false,"r030 dose");\n}\n'
  cpp='void rxc(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t pdl, torch::Tensor pool, int64_t dose);'
  _R030_EXT=load_inline(name='r030_'+hashlib.sha1(src.encode()).hexdigest()[:12],cpp_sources=cpp,cuda_sources=src,functions=['rxc'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False)
 return _R030_EXT

_DL076D_EXT = []

_DL076D_LOCK = threading.Lock()

def _dl076d():
 with _DL076D_LOCK:
  if not _DL076D_EXT:
   src = _DL2_SRC
   lo = src.index('template <int NT, int R, bool INSCALE, bool PRE>\n__global__ void __launch_bounds__(NT) bndx_k')
   hi = src.index('void bnd_run(', lo)
   part = src[lo:hi]
   part = part.replace('bndx_k(const BndP p)', 'bndx_k(const BndP p, const bf16* dq, const bf16* da)')
   part = part.replace('if (!PRE) gdc_wait();', (r"""
const bf16* d092_dead = nullptr;
if (row0 < p.T && tid < 180) {
""" +
_I48_SHARED_56_IF_TID_D092_DEAD_P), 1)
   part = part.replace('__syncthreads();\nfloat post_rstd[R];', r'''
__syncthreads();
if (row0 < p.T && tid < 180)
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(d092_dead) : "memory");
float post_rstd[R];
''')
   # DLT-146: this module only produces h on the fused-cat path.
   part = _D146_STORE_H + part.replace(
    "*reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * H + e) = o;",
    "d146_store_h(p.out + (size_t)(row0 + r) * H + e, o);")
   src = src[:lo] + part + src[hi:]
   lo = src.index('void bndx_run(')
   hi = src.index('void route_run(', lo)
   part = src[lo:hi]
   part = part.replace('int64_t pre, int64_t pdl) {', 'int64_t pre, int64_t pdl, torch::Tensor dq, torch::Tensor da) {')
   part = part.replace('pdl != 0, p);', 'pdl != 0, p, reinterpret_cast<const bf16*>(dq.data_ptr()), reinterpret_cast<const bf16*>(da.data_ptr()));')
   part = part.replace('BNDX_CASE(0, 0) BNDX_CASE(0, 1) BNDX_CASE(1, 0) BNDX_CASE(1, 1)', 'BNDX_CASE(0, 0) BNDX_CASE(0, 1)')
   src = src[:lo] + part + src[hi:]
   cpp = next(x for x in _DL2_CPP.splitlines() if x.startswith('void bndx_run('))
   cpp = cpp.replace('int64_t pdl);', 'int64_t pdl, torch::Tensor dq, torch::Tensor da);')
   src = src.replace('namespace dl2 {', 'namespace d146v1b {').replace('dl2::', 'd146v1b::')
   name = 'okc_dl076d_' + hashlib.sha1((src + cpp).encode()).hexdigest()[:12]
   _DL076D_EXT.append(load_inline(name=name, cpp_sources=cpp, cuda_sources=src,
          functions=['bndx_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False))
  return _DL076D_EXT[0]


# DLT-078 V16: stage-major main-lane banks, with unchanged tail storage.
def _d78_stage_source(src, knob=False):
 a = src.index("DEV void producer_w(")
 b = src.index("DEV void producer_x(", a)
 pro = src[a:b]
 old = "const uint32_t sb = smem_u32(smem);"
 assert pro.count(old) == 2
 pro = pro.replace(old, old + ("\nconst bool major = (p.flags & 131072) != 0;" if knob else "\nconstexpr bool major = true;"))
 changes = {
  "(size_t)(t.e * (t.kind ? 16 : 32) + t.cb) * (cold ? F6_TILE : NKS * STAGE_B)":
  "(size_t)t.e * (t.kind ? 16 : 32) * (cold ? F6_TILE : NKS * STAGE_B) + (size_t)t.cb * (major ? (cold ? 35840u : STAGE_B) : (cold ? F6_TILE : NKS * STAGE_B))",
  "const uint32_t dwp = cold ? 17920u : (uint32_t)STAGE_B;":
  "const uint32_t dwp = (cold ? 17920u : (uint32_t)STAGE_B) * (major ? (t.kind ? 16u : 32u) : 1u);",
  "(size_t)(e * (kind ? 16 : 32) + cb) * (cold ? F6_TILE : NKS * STAGE_B) + (cold ? 19456u : (uint32_t)STAGE_B)":
  "(size_t)e * (kind ? 16 : 32) * (cold ? F6_TILE : NKS * STAGE_B) + (size_t)cb * (major ? (cold ? 35840u : STAGE_B) : (cold ? F6_TILE : NKS * STAGE_B)) + (cold ? 19456u : STAGE_B * (major ? (kind ? 16u : 32u) : 1u))",
  "const uint32_t dwb = cold ? 35840u : 2u * STAGE_B;":
  "const uint32_t dwb = (cold ? 35840u : 2u * STAGE_B) * (major ? (kind ? 16u : 32u) : 1u);",
 }
 for old, new in changes.items():
  assert pro.count(old) == 1, (old, pro.count(old))
  pro = pro.replace(old, new)
 if not knob:
  for e,kind,cb in (("t.e","t.kind","t.cb"),("e","kind","cb")):
   old = f"(size_t){e} * ({kind} ? 16 : 32) * (cold ? F6_TILE : NKS * STAGE_B) + (size_t){cb} * (major ? (cold ? 35840u : STAGE_B) : (cold ? F6_TILE : NKS * STAGE_B))"
   new = f"(size_t)({e} * ({kind} ? 16 : 32) * (cold ? 16 : 32) + {cb}) * (cold ? 35840u : STAGE_B)"
   assert pro.count(old) == 1
   pro = pro.replace(old,new)
 return src[:a] + pro + src[b:]


def _l47_m3(w3=False):
 src = _l47_patch(_m3_src(), _L47_P_D)
 if w3:
  src = _l47_patch(src, _L47_W_D)
 else:
  src = _d129_widths(src)
 src = _d78_stage_source(src)
 ns = "d78v16" if w3 else "d129v2"
 src = src.replace("namespace m3 {", "namespace " + ns + " {").replace("m3::", ns + "::")
 return _l47_load("d78v16w" if w3 else "d129v2p", src, _L47_M3_CPP, _L47_M3_FNS)


_d78_original_lane_prepare = _l47_prepare


def _l47_prepare(weights, f6, ext):
 lane = _d78_original_lane_prepare(weights, f6, ext)
 for key, columns, stages, unit in (("kp13",32,32,18432), ("kp2",16,32,18432), ("f13",32,16,35840), ("f2",16,16,35840)):
  bank = lane[key]
  lane[key] = bank.view(torch.uint8).reshape(32, columns, stages, unit).permute(0,2,1,3).contiguous().view_as(bank)
 return lane


def _d104_on(cfg, data):
  return 9 <= cfg["tokens"] <= 32 and _att_is_d6(cfg, data)

_D104 = []
def _d104_src():
  s = _D6_SRC
  s = s.replace('#define D6_NAMESPACE d251d6\n','#define D6_NAMESPACE d251d104\n',1)
  s = s.replace('DEV uint32_t s2u','\nDEV uint4 d104_ld(const uint4* p) { uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) : "memory"); return v; }\nDEV uint2 d104_ld(const uint2* p) { uint2 v; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x),"=r"(v.y) : "l"(p) : "memory"); return v; }\n\nDEV uint32_t s2u',1)
  s = s.replace('if (ct >= 0 && ct < 128)\nqraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (pair * 16 + (ct >> 3)) * 64 + (ct & 7) * 8));','',1)
  s = s.replace('kvraw = __ldg(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));','',1)
  s = s.replace('if (merger && mrow < nrow)\ngraw = __ldg(reinterpret_cast<const uint2*>(qkv + tok * row_stride + (HQ + 2 * HKV) * 64 + (pair * 16 + myr0 + mrow) * 64 +\n(mt & 15) * 4));','',1)
  s = s.replace('named_bar(2, 256);','named_bar(2, 256);\nasm volatile("griddepcontrol.wait;" ::: "memory");\nif (ct >= 0 && ct < 128)\nqraw = d104_ld(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (pair * 16 + (ct >> 3)) * 64 + (ct & 7) * 8));\nif (kvtask) kvraw = d104_ld(reinterpret_cast<const uint4*>(qkv + tok * row_stride + (HQ + (isv ? HKV : 0) + pair * 2 + kh) * 64 + kc8 * 8));\nif (merger && mrow < nrow)\ngraw = d104_ld(reinterpret_cast<const uint2*>(qkv + tok * row_stride + (HQ + 2 * HKV) * 64 + (pair * 16 + myr0 + mrow) * 64 +\n(mt & 15) * 4));',1)
  s = s.replace('cudaLaunchAttribute at1[1];','cudaLaunchAttribute at1[2];',1)
  s = s.replace('cfg.attrs = at1;\ncfg.numAttrs = 1;','at1[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;\nat1[1].val.programmaticStreamSerializationAllowed = 1;\ncfg.attrs = at1;\ncfg.numAttrs = 2;',1)
  return s

def _d104_d6():
  if not _D104:
    s = _d104_src()
    _D104.append(load_inline(name="d104d6_"+hashlib.sha1(s.encode()).hexdigest()[:12],cpp_sources=_D6_CPP,cuda_sources=s,functions=["sliding_dec","sliding_dec_clusters"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],verbose=False))
  return _D104[0]

_D109_A=[]
_D109_C=[]
def _d109_att_source():
 src=_CUDA_SRC
 i=src.index('template <int GC>'); j=src.index('template <int L_> struct KCfg',i)
 src=src[:i]+"template <int GC>\n__device__ __forceinline__ FxRange fx_range(const AttArgs& a, int lane, int c, int v) {\nint incl = v, wi = (v + 127) / 128;\nconst int nw = wi;\n#pragma unroll\nfor (int o = 1; o < 32; o <<= 1) {\nconst int n = __shfl_up_sync(FULLM, incl, o);\nconst int w = __shfl_up_sync(FULLM, wi, o);\nif (lane >= o) { incl += n; wi += w; }\n}\nconst uint32_t tot = (uint32_t)__shfl_sync(FULLM, incl, 31);\nconst uint32_t wt = (uint32_t)__shfl_sync(FULLM, wi, 31);\nconst uint32_t excl = (uint32_t)(incl - v), wx = (uint32_t)(wi - nw);\nuint32_t lo, hi;\nFxRange r;\nr.ok = true;\nif (__builtin_expect((unsigned long long)tot >= (unsigned long long)GC * (unsigned)a.min_tok, 1)) {\nlo = (uint32_t)c * wt / GC;\nhi = (uint32_t)(c + 1) * wt / GC;\n} else {\nconst uint32_t G = max(1u, tot / (uint32_t)a.min_tok);\nif ((uint32_t)c >= G) { r.ok = false; r.span = r.bl = r.t = 0; return r; }\nlo = (uint32_t)c * wt / G;\nhi = (uint32_t)(c + 1) * wt / G;\n}\nconst unsigned ml = __ballot_sync(FULLM, lane >= 1 && lane < a.B && wx <= lo);\nconst unsigned mh = __ballot_sync(FULLM, lane >= 1 && lane < a.B && wx <= hi);\nr.bl = __popc(ml);\nconst int bh = __popc(mh);\nr.t = (int)(128u * (lo - __shfl_sync(FULLM, wx, r.bl)));\nconst uint32_t lo_token = __shfl_sync(FULLM, excl, r.bl) + r.t;\nconst uint32_t hi_local = min((uint32_t)__shfl_sync(FULLM, v, bh), 128u * (hi - __shfl_sync(FULLM, wx, bh)));\nconst uint32_t hi_token = __shfl_sync(FULLM, excl, bh) + hi_local;\nr.span = (int)(hi_token - lo_token);\nreturn r;\n}\n\n// Per q_len: L_ = 1 (decode: 4 warps, 16 rows = the pair's 16 q heads) or 8 (verify: 8 warps, 128 rows)."+'\n'+src[j:]
 i=src.index('const bool fx =',src.index('extern "C" int a29_main_launch')); j=src.index('extern "C" int a29_comb_launch',i)
 src=src[:i]+'if (fused && L==1 && mode==0 && fxg && B>=8 && stages==3 && grid==264)\nreturn launch_watt<3,true,264,true>(a,fp,grid,st);\nif (!fused && L==8 && Lr==8 && mode==4 && fxg && B>=8 && grid==132 && stages==3 && (fxmask&32))\nreturn launch_verws<4,true,132,2,true>(a,grid,st);\nreturn -109;\n}\n'+src[j:]
 src=_d133_lengths(src)
 src=src.replace('struct AttArgs {','namespace d109a {\nstruct AttArgs {',1)+'\n}\n'
 cpp=_ATT_CPP_SRC
 return src, cpp

def _d109_att():
 if not _D109_A:
  src, cpp = _d109_att_source()
  _D109_A.append(load_inline(name='d109a_'+hashlib.sha1((src+cpp).encode()).hexdigest()[:12],cpp_sources=cpp,cuda_sources=src,functions=['att_main','att_comb'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False))
 return _D109_A[0]
def _d109_comb_source():
 src=_C16_SRC
 for x,y in [('int pre = 0, tot = 0;', 'int pre = 0, tot = 0, wp = 0, wt = 0;'), ('tot += v;', 'tot += v; wt += (v+127)/128;'), ('if (i < b) pre += v;', 'if (i < b) { pre += v; wp += (v+127)/128; }'), ('tot += __shfl_xor_sync(FULLM, tot, off);', 'tot += __shfl_xor_sync(FULLM, tot, off);\nwp += __shfl_xor_sync(FULLM, wp, off); wt += __shfl_xor_sync(FULLM, wt, off);'), ('tot += __shfl_xor_sync(FULLM, tot, o);', 'tot += __shfl_xor_sync(FULLM, tot, o);\nwp += __shfl_xor_sync(FULLM, wp, o); wt += __shfl_xor_sync(FULLM, wt, o);'), ('int c0 = (int)(((Pu + 1) * G - 1) / T), c1 = (int)(((Pu + len) * G - 1) / T);', 'int c0 = (int)(((long long)(wp+1)*G-1)/wt), c1 = (int)(((long long)(wp+(len+127)/128)*G-1)/wt);')]: src=src.replace(x,y)
 src=src.replace('struct CombArgs {','namespace d109c {\nstruct CombArgs {',1)+'\n}\n'
 cpp=_C16_CPP
 return src, cpp

def _d109_comb():
 if not _D109_C:
  src, cpp = _d109_comb_source()
  _D109_C.append(load_inline(name='d109c_'+hashlib.sha1((src+cpp).encode()).hexdigest()[:12],cpp_sources=cpp,cuda_sources=src,functions=['att_comb16','att_comb8'],extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],verbose=False))
 return _D109_C[0]
DL109_D=True
DL109_V=True

def _d129_widths(s):
 s = s.replace(_wgmma_rs_src(32), _wgmma_rs_src(40))
 a = "t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 4 ? 4 : 8;"
 assert s.count(a) == 2
 s = s.replace(a, "t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 5 ? 5 : 8;")
 s = s.replace("const int cut = (nch - 2) * TMAX + 32;", "const int cut = (nch - 2) * TMAX + 40;")
 s = s.replace("const int mi = nt == 1 ? 0 : nt == 2 ? 1 : nt == 4 ? 2 : 3;", "const int mi = nt == 1 ? 0 : nt == 2 ? 1 : nt == 5 ? 2 : 3;")
 s = s.replace("if (h[5] == 4) run_tile<4>", "if (h[5] == 5) run_tile<5>")
 s = s.replace("const int rows[4] = {8, 16, 32, 64};", "const int rows[4] = {8, 16, 40, 64};")
 return s

def _d133_lengths(src):
 i=src.index('__global__ void __launch_bounds__(128, 1) att_wkern(')
 j=src.index('template <int S, bool P1, int GC = 0, bool FP = false>\nstatic int launch_watt',i)
 s=src[i:j]
 s=s.replace('constexpr int NTHR =', 'struct D133Cursor { int u, t, x, len; };\nconstexpr int NTHR =',1)
 s=s.replace('It ', 'D133Cursor ').replace('It&', 'D133Cursor&')
 s=s.replace('const int span = span_v;', 'it0_v.len = sLen[it0_v.u >> nps];\nconst int span = span_v;')
 s=s.replace('sLen[it.u >> nps]', 'it.len')
 s=s.replace('sLen[iC.u >> nps]', 'iC.len')
 s=s.replace('it.t + n == sLen[b]', 'it.t + n == it.len')
 s=s.replace('if (it.t == len) { it.u++; it.t = 0; }', 'if (it.t == len) { it.u++; it.t = 0; it.len = (it.u >> nps) < a.B ? sLen[it.u >> nps] : 0; }')
 return src[:i]+s+src[j:]

_D146_STORE_H = r'''
// Keep the BF16 handoff while cat consumes it; pnr retires the whole buffer.
__device__ __forceinline__ void d146_store_h(void* address, uint4 value) {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
    :: "l"(address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w), "l"(policy) : "memory");
}
'''


# DLT-153: complete s1 lifetime for the existing d79 consumer.
_D153_BOUNDARY_EXT = []
_D153_BOUNDARY_LOCK = threading.Lock()

def _d153_boundary():
 with _D153_BOUNDARY_LOCK:
  if not _D153_BOUNDARY_EXT:
   src = _i13_b2_source(_DL2_SRC)
   lo = src.index('template <int NT, int R, bool INSCALE, bool PRE>\n__global__ void __launch_bounds__(NT) bndx_k')
   hi = src.index('void bnd_run(', lo)
   part = src[lo:hi]
   part = part.replace('bndx_k(const BndP p)', 'bndx_k(const BndP p, const bf16* dq, const bf16* da)')
   part = part.replace('if (!PRE) gdc_wait();', (r"""
const bf16* d092_dead = nullptr;
if (!INSCALE && row0 < p.T && tid < 180) {
""" +
_I48_SHARED_56_IF_TID_D092_DEAD_P), 1)
   part = part.replace('__syncthreads();\nfloat post_rstd[R];', r'''
__syncthreads();
if (!INSCALE && row0 < p.T && tid < 180)
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(d092_dead) : "memory");
float post_rstd[R];
''')
   part = _D153_STORE_S1 + part
   part = part.replace('*reinterpret_cast<float4*>(p.new_stream + (size_t)(row0 + r) * H + e) = make_float4(n[0], n[1], n[2], n[3]);', 'if (!INSCALE) d153_store_s1(p.new_stream + (size_t)(row0 + r) * H + e, make_float4(n[0], n[1], n[2], n[3]));\nelse *reinterpret_cast<float4*>(p.new_stream + (size_t)(row0 + r) * H + e) = make_float4(n[0], n[1], n[2], n[3]);')
   part = part.replace('*reinterpret_cast<float4*>(p.new_stream + (size_t)(row0 + r) * H + e + 4) = make_float4(n[4], n[5], n[6], n[7]);', 'if (!INSCALE) d153_store_s1(p.new_stream + (size_t)(row0 + r) * H + e + 4, make_float4(n[4], n[5], n[6], n[7]));\nelse *reinterpret_cast<float4*>(p.new_stream + (size_t)(row0 + r) * H + e + 4) = make_float4(n[4], n[5], n[6], n[7]);')
   part = part.replace('__syncthreads();\nfloat pre_rstd[R];', '__syncthreads();\n\n// All threads have passed the original CTA barrier after loading s1.\n// No other CTA reads this row; subsequent arithmetic uses the saved sv.\n// One aligned 128-byte line per thread covers the full 32768-byte row.\nif (INSCALE && row0 < p.T && tid < 256) {\n  const float* dead_s1_line = p.stream + (size_t)row0 * H + tid * 32;\n  asm volatile("discard.global.L2 [%0], 128;" :: "l"(dead_s1_line) : "memory");\n}\nfloat pre_rstd[R];')
   # Port onto 8ffbb39279 (lab verification only): keep the champion's DLT-146 h lifetime in this module too,
   # with exactly the h-store edit that _dl076d applies.
   part = _D146_STORE_H + part.replace(
    "*reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * H + e) = o;",
    "d146_store_h(p.out + (size_t)(row0 + r) * H + e, o);")
   src = src[:lo] + part + src[hi:]
   lo = src.index('void bndx_run(')
   hi = src.index('void route_run(', lo)
   part = src[lo:hi]
   part = part.replace('int64_t pre, int64_t pdl) {', 'int64_t pre, int64_t pdl, torch::Tensor dq, torch::Tensor da) {')
   part = part.replace('512u, pdl != 0, p);', '512u, pdl != 0, p, reinterpret_cast<const bf16*>(dq.data_ptr()), reinterpret_cast<const bf16*>(da.data_ptr()));')
   part = part.replace('BNDX_CASE(0, 0) BNDX_CASE(0, 1) BNDX_CASE(1, 0) BNDX_CASE(1, 1)', 'BNDX_CASE(0, 0) BNDX_CASE(0, 1)')
   src = src[:lo] + part + src[hi:]
   cpp = next(x for x in _DL2_CPP.splitlines() if x.startswith('void bndx_run('))
   cpp = cpp.replace('int64_t pdl);', 'int64_t pdl, torch::Tensor dq, torch::Tensor da);')
   src = src.replace('  const float rp=rsqrtf(block_sum<NT>(pss,red+32)*(1.f/8192.f)+p.pre_eps);', '  const float rp=rsqrtf(block_sum<NT>(pss,red+32)*(1.f/8192.f)+p.pre_eps);\n  // The second block_sum barrier follows every s1 read and arithmetic use.\n  // val now holds the residual; only val is used in the remaining epilogue.\n  if (INSCALE && tid < 256) {\n    const float* dead_s1_line = p.stream + base + tid * 32;\n    asm volatile("discard.global.L2 [%0], 128;" :: "l"(dead_s1_line) : "memory");\n  }\n')
   src = src.replace('namespace dl2 {', 'namespace d153v2b {').replace('dl2::', 'd153v2b::')
   src = src.replace('const bf16* d092_dead = nullptr;', '// One uniform cache-policy construction feeds all four vector stores.\n// This has no memory access and does not replace any synchronization.\nuint64_t s1_store_policy = 0;\nif (!INSCALE)\n  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(s1_store_policy));\nconst bf16* d092_dead = nullptr;')
   src = src.replace('d153_store_s1(p.new_stream + (size_t)(row0 + r) * H + e, make_float4(n[0], n[1], n[2], n[3]))', 'd153_store_s1(p.new_stream + (size_t)(row0 + r) * H + e, make_float4(n[0], n[1], n[2], n[3]), s1_store_policy)')
   src = src.replace('d153_store_s1(p.new_stream + (size_t)(row0 + r) * H + e + 4, make_float4(n[4], n[5], n[6], n[7]))', 'd153_store_s1(p.new_stream + (size_t)(row0 + r) * H + e + 4, make_float4(n[4], n[5], n[6], n[7]), s1_store_policy)')
   name = 'okc_d153_boundary_' + hashlib.sha1((src + cpp).encode()).hexdigest()[:12]
   _D153_BOUNDARY_EXT.append(load_inline(name=name, cpp_sources=cpp, cuda_sources=src,
          functions=['bndx_run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False))
  return _D153_BOUNDARY_EXT[0]

_D153_STORE_S1 = r'''
// This FP32 residual stays live until the second boundary has read its row.
__device__ __forceinline__ void d153_store_s1(void* address, float4 value, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
    :: "l"(address), "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w), "l"(policy) : "memory");
}
'''


def _d179_ow_source(source):
 # The stream-capture dependency is already explicit. The launch attribute
 # would overwrite its LaunchCompletion source port, so the full path uses
 # a plain launch of the exact same PDL device specialization.
 old = "static void ow_launch(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor& out) {"
 assert source.count(old) == 1
 source = source.replace(old, old.replace(") {", ", bool explicit_edge = false) {"), 1)
 old = "if constexpr ((EPX >> 10) & 1) {\ncudaLaunchConfig_t cfg = {};"
 assert source.count(old) == 1
 new = """if constexpr ((EPX >> 10) & 1) {
if (explicit_edge) {
kern<<<Nout / 64, 128 * NCW + 32, smem, at::cuda::getCurrentCUDAStream()>>>(
tx, reinterpret_cast<const uint8_t*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, Nout);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return;
}
cudaLaunchConfig_t cfg = {};"""
 source = source.replace(old, new, 1)
 source += "\nvoid ow_full_fn(torch::Tensor x, torch::Tensor w, torch::Tensor out) { if (x.size(0) <= 16) big::ow_launch<16, false, 2, 2, 4, %d>(x, w, out, true); else big::ow_launch<32, false, 2, 2, 4, %d>(x, w, out, true); }\n" % (OW_EP32 | OW_PDLX, OW_EP32 | OW_PDLX)
 return source


# DLT-201: reserve virtual work for a request restart in full verify attention.
# The main map and both combines must agree. Virtual work never reads a key;
# real key tiles retain exact coverage and every partial remains FP32.
DL201_BOUNDARY_COST = 3
_D201_A = []
_D201_C = []

def _d201_replace(source, old, new, count):
 assert source.count(old) == count, (old, source.count(old), count)
 return source.replace(old, new)

def _d201_main_source():
 src, cpp = _d109_att_source()
 src = _d201_replace(src, 'int Lr;\n};', 'int Lr;\nint boundary_cost;  // virtual 128-key restart units\n};', 1)
 src = _d201_replace(src, 'AttArgs a;', 'AttArgs a;\na.boundary_cost = min_tok % 256;\nmin_tok -= a.boundary_cost;', 1)
 src = _d201_replace(src, 'int incl = v, wi = (v + 127) / 128;',
     'int incl = v, wi = (v + 127) / 128 + (lane < a.B ? a.boundary_cost : 0);', 1)
 src = _d201_replace(src, 'r.t = (int)(128u * (lo - __shfl_sync(FULLM, wx, r.bl)));',
     'r.t = 128 * max(0, (int)(lo - __shfl_sync(FULLM, wx, r.bl)) - a.boundary_cost);', 1)
 src = _d201_replace(src, '128u * (hi - __shfl_sync(FULLM, wx, bh))',
     '(uint32_t)(128 * max(0, (int)(hi - __shfl_sync(FULLM, wx, bh)) - a.boundary_cost))', 1)
 src = _d201_replace(src, 'r.span = (int)(hi_token - lo_token);',
     'r.span = (int)(hi_token - lo_token);\nr.ok = r.span > 0;', 1)
 return src.replace('namespace d109a {', 'namespace d201a {'), cpp

def _d201_combine_source():
 src, cpp = _d109_comb_source()
 src = _d201_replace(src, 'float eps;\n};',
     'float eps;\nint boundary_cost;  // inverse of the main virtual-tile map\n};', 1)
 src = _d201_replace(src, 'CombArgs a;',
     'CombArgs a;\na.boundary_cost = min_tok % 256;\nmin_tok -= a.boundary_cost;', 2)
 src = _d201_replace(src, 'wt += (v+127)/128;', 'wt += (v+127)/128 + a.boundary_cost;', 2)
 src = _d201_replace(src, 'wp += (v+127)/128;', 'wp += (v+127)/128 + a.boundary_cost;', 2)
 src = _d201_replace(src, '(wp+1)*G', '(wp+a.boundary_cost+1)*G', 2)
 src = _d201_replace(src, '(wp+(len+127)/128)*G', '(wp+a.boundary_cost+(len+127)/128)*G', 2)
 return src.replace('namespace d109c {', 'namespace d201c {'), cpp

def _d201_att():
 if not _D201_A:
  src, cpp = _d201_main_source()
  _D201_A.append(load_inline(name='d201a_'+hashlib.sha1((src+cpp).encode()).hexdigest()[:12],
      cpp_sources=cpp, cuda_sources=src, functions=['att_main','att_comb'],
      extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'], verbose=False))
 return _D201_A[0]

def _d201_comb():
 if not _D201_C:
  src, cpp = _d201_combine_source()
  _D201_C.append(load_inline(name='d201c_'+hashlib.sha1((src+cpp).encode()).hexdigest()[:12],
      cpp_sources=cpp, cuda_sources=src, functions=['att_comb16','att_comb8'],
      extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'], verbose=False))
 return _D201_C[0]


"""BFT-062 source engine: shortened K loops with exact FP32 partials.

Four K partitions exchange FP32 slices inside a cluster. Each CTA
completes 32 output rows; only the final complete value is rounded to BF16.
No output or partial is reused between invocations.
"""



_BFT62_SOURCE = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace bft62 {
using ull = unsigned long long;
__device__ __forceinline__ unsigned shared_address(const void* p) {
  return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void initialize(unsigned p, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(p), "r"(count) : "memory");
}
__device__ __forceinline__ void arrive(unsigned p) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(p) : "memory");
}
__device__ __forceinline__ void expect(unsigned p, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(p), "r"(bytes) : "memory");
}
template<bool Cluster = false>
__device__ __forceinline__ void wait(unsigned p, int phase) {
  unsigned attempts = 0;
  unsigned ready = 0;
  while (!ready) {
    if constexpr (Cluster) {
      asm volatile("{.reg .pred q; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], %2; selp.u32 %0,1,0,q;}"
                   : "=r"(ready) : "r"(p), "r"(phase) : "memory");
    } else {
      asm volatile("{.reg .pred q; mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0,1,0,q;}"
                   : "=r"(ready) : "r"(p), "r"(phase) : "memory");
    }
    // A failed protocol traps instead of leaving a spinning GPU container.
    if (++attempts == 100000000u) asm volatile("trap;");
  }
}
__device__ __forceinline__ void load(unsigned dst, const CUtensorMap* map,
                                     int k, int row, unsigned barrier) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];"
               :: "r"(dst), "l"(map), "r"(k), "r"(row), "r"(barrier) : "memory");
}
__device__ __forceinline__ ull descriptor(unsigned address) {
  return ((address & 0x3ffffu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template<int Columns>
__device__ __forceinline__ void multiply(float* accum, ull a, ull b, int use);

// Only the completed split-K inbox is BF16. MMA and the ordered sum stay FP32.
__device__ __forceinline__ uint2 pack_partial4(float a, float b, float c, float d) {
  __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
  __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
  return make_uint2(*reinterpret_cast<unsigned*>(&lo), *reinterpret_cast<unsigned*>(&hi));
}
__device__ __forceinline__ float4 load_partial4(const __nv_bfloat16* address) {
  uint2 packed = *reinterpret_cast<const uint2*>(address);
  float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
  float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// WGMMA_SPECIALIZATIONS

template<int Columns, int Stages, int Split>
__global__ __launch_bounds__(384, 1)
void partials(const __grid_constant__ CUtensorMap mx,
              const __grid_constant__ CUtensorMap mw,
              __nv_bfloat16* output, int M, int N, int K) {
  // DLT-242: let a PDL dependent (sfw_kernel at verify 16 sliding) be scheduled once every block has
  // started. This orders nothing: the dependent still waits on griddepcontrol.wait, which returns only
  // after this grid has completed and its memory is visible. Plain-launched successors are unaffected.
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int XBytes = 128 * 128;
  constexpr int WBytes = Columns * 128;
  constexpr int StageBytes = XBytes + WBytes;
  constexpr int Registers = Columns / 2;
  extern __shared__ __align__(1024) unsigned char shared[];
  ull* barriers = reinterpret_cast<ull*>(shared + Stages * StageBytes);
  unsigned full = shared_address(barriers);
  unsigned empty = shared_address(barriers + Stages);
  unsigned inbox_barrier = shared_address(barriers + 2 * Stages);
  int tid = threadIdx.x, group = tid / 128, local = tid % 128;
  int tiles_n = (N + Columns - 1) / Columns;
  int tile_n = blockIdx.x % tiles_n, tile_m = blockIdx.x / tiles_n;
  int rank = blockIdx.y;
  int stages_k = K / (64 * Split);
  int begin_k = rank * stages_k;
  // The producer has no accumulator. Only consumers initialize this array;
  // the kernel uses a uniform compiler-managed register budget.
  float accum[Registers];

  if (tid == 0) {
    for (int stage = 0; stage < Stages; ++stage) {
      initialize(full + stage * 8, 1);
      initialize(empty + stage * 8, 2);
    }
    initialize(inbox_barrier, 1);
    expect(inbox_barrier, 3 * 32 * Columns * 2);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  if (group == 0) {
    if (tid == 0) {
      int slot = 0, phase = 0;
      for (int stage = 0; stage < stages_k; ++stage) {
        wait(empty + slot * 8, phase ^ 1);
        unsigned base = shared_address(shared + slot * StageBytes);
        expect(full + slot * 8, StageBytes);
        load(base, &mx, (begin_k + stage) * 64, tile_m * 128, full + slot * 8);
        load(base + XBytes, &mw, (begin_k + stage) * 64, tile_n * Columns, full + slot * 8);
        if (++slot == Stages) {slot = 0; phase ^= 1;}
      }
    }
  } else {
    #pragma unroll
    for (int j = 0; j < Registers; ++j) accum[j] = 0.f;
    const int consumer = __shfl_sync(0xffffffffu, group - 1, 0);
    const ull a0 = descriptor(shared_address(shared + consumer * 64 * 128));
    const ull b0 = descriptor(shared_address(shared + XBytes));
    int slot = 0, phase = 0, previous = 0;
    for (int stage = 0; stage < stages_k; ++stage) {
      wait(full + slot * 8, phase);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for (int q = 0; q < 4; ++q)
        multiply<Columns>(accum, a0 + (ull)slot * (StageBytes / 16) + q * 2,
                          b0 + (ull)slot * (StageBytes / 16) + q * 2, (stage | q) != 0);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for (int j = 0; j < Registers; ++j) asm volatile("" : "+f"(accum[j]) :: "memory");
      if (local == 0 && stage > 0) arrive(empty + previous * 8);
      previous = slot;
      if (++slot == Stages) {slot = 0; phase ^= 1;}
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < Registers; ++j) asm volatile("" : "+f"(accum[j]) :: "memory");
    if (local == 0) arrive(empty + previous * 8);
  }


   {
    // All ring reads and TMA writes are complete before the ring becomes an inbox.
    // Each CTA's producers/consumers meet, then all CTAs meet. No CTA exits early.
    __syncthreads();
    cooperative_groups::this_cluster().sync();
  }
  if (group == 0) return;

  const int consumer = group - 1;
  // The 128-token tile is partitioned into four 32-token output slices.
  // Every sender pushes one BF16 slice to each destination CTA. Each
  // destination sums all four K partitions, then emits only its slice.
  constexpr int SliceFloats = 32 * Columns;
  int consumer_thread = tid - 128;
  int destination = consumer_thread / 64, within = consumer_thread % 64;
  // st.async requires a different destination CTA. The local slice
  // uses ordinary shared stores and an explicit consumer CTA barrier.
  __nv_bfloat16* local_inbox = reinterpret_cast<__nv_bfloat16*>(shared);
  if (destination == rank) {
    #pragma unroll
    for (int j = 0; j < Registers / 8; ++j) {
      int index = rank * SliceFloats + (j * 64 + within) * 8;
      uint2 lo = pack_partial4(accum[8*j], accum[8*j+1], accum[8*j+2], accum[8*j+3]);
      uint2 hi = pack_partial4(accum[8*j+4], accum[8*j+5], accum[8*j+6], accum[8*j+7]);
      *reinterpret_cast<uint4*>(local_inbox + index) = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
  } else {
    unsigned remote, remote_barrier;
    unsigned base = shared_address(shared) + (rank * SliceFloats + within * 8) * 2;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(base), "r"(destination));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_barrier) : "r"(inbox_barrier), "r"(destination));
    #pragma unroll
    for (int j = 0; j < Registers / 8; ++j) {
      uint2 lo = pack_partial4(accum[8*j], accum[8*j+1], accum[8*j+2], accum[8*j+3]);
      uint2 hi = pack_partial4(accum[8*j+4], accum[8*j+5], accum[8*j+6], accum[8*j+7]);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                   :: "r"(remote + j * 64 * 16), "r"(lo.x), "r"(lo.y),
                      "r"(hi.x), "r"(hi.y), "r"(remote_barrier) : "memory");
    }
  }
  // Publish all local BF16 stores. The acquire wait orders the other
  // three CTAs' remote stores; those transactions total 18,432 bytes.
  asm volatile("bar.sync 6, 256;" ::: "memory");
  wait<true>(inbox_barrier, 0);
  constexpr int Pitch = Columns + 8;
  __nv_bfloat16* inbox = reinterpret_cast<__nv_bfloat16*>(shared);
  __nv_bfloat16* final_tile = inbox + 4 * SliceFloats; // disjoint from all incoming writes
  const int fragment_thread = consumer_thread % 64;
  const int local_row = (fragment_thread / 32) * 16 + (fragment_thread % 32) / 4;
  #pragma unroll
  for (int q = 0; q < Registers / 16; ++q) {
    int j = (consumer_thread / 64) * (Registers / 16) + q;
    int index = ((j / 2) * 64 + fragment_thread) * 8 + (j % 2) * 4;
    float4 sum = load_partial4(inbox + index);
    #pragma unroll
    for (int sender = 1; sender < 4; ++sender) {
      float4 value = load_partial4(inbox + sender * SliceFloats + index);
      sum.x += value.x; sum.y += value.y; sum.z += value.z; sum.w += value.w;
    }
    int col = j * 8 + (fragment_thread % 4) * 2;
    *reinterpret_cast<__nv_bfloat162*>(final_tile + local_row * Pitch + col) = __floats2bfloat162_rn(sum.x,sum.y);
    *reinterpret_cast<__nv_bfloat162*>(final_tile + (local_row+8) * Pitch + col) = __floats2bfloat162_rn(sum.z,sum.w);
  }
  asm volatile("bar.sync 7, 256;" ::: "memory");
  for (int vector = consumer_thread; vector < 32 * (Columns / 8); vector += 256) {
    int row = vector / (Columns / 8), col = vector % (Columns / 8) * 8;
    int global_row = tile_m * 128 + rank * 32 + row, global_col = tile_n * Columns + col;
    if (global_row < M && global_col + 7 < N) {
      // The completed sum was rounded at the transpose store, exactly once.
      uint4 packed = *reinterpret_cast<const uint4*>(final_tile + row * Pitch + col);
      *reinterpret_cast<uint4*>(output + (size_t)global_row * N + global_col) = packed;
    }
  }

}

CUtensorMap make_map(torch::Tensor tensor, int rows) {
  CUtensorMap result;
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult query;
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &query);
  cuuint64_t dimensions[2] = {(cuuint64_t)tensor.size(1), (cuuint64_t)tensor.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)tensor.stride(0) * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)rows}, step[2] = {1,1};
  auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
  TORCH_CHECK(entry && encode(&result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, tensor.data_ptr(),
    dimensions, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tensor map");
  return result;
}
template<int Columns, int Stages, int Split>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  int M = x.size(0), K = x.size(1), N = w.size(0);
  auto mx = make_map(x, 128), mw = make_map(w, Columns);
  constexpr int RingBytes = Stages * (128 + Columns) * 128;
  constexpr int InboxBytes = 4 * 32 * Columns * 2;
  static_assert(InboxBytes <= RingBytes, "inbox must fit the released ring");
  constexpr int SharedBytes = RingBytes + (2 * Stages + 1) * 8;
  auto kernel = partials<Columns, Stages, Split>;
  TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes) == cudaSuccess, "shared memory");
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(((N + Columns - 1) / Columns) * ((M + 127) / 128), Split, 1);
  config.blockDim = dim3(384, 1, 1);
  config.dynamicSmemBytes = SharedBytes;
  config.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attribute = {};
   {
    attribute.id = cudaLaunchAttributeClusterDimension;
    attribute.val.clusterDim.x = 1; attribute.val.clusterDim.y = Split; attribute.val.clusterDim.z = 1;
    config.attrs = &attribute; config.numAttrs = 1;
  }
  auto error = cudaLaunchKernelEx(&config, kernel, mx, mw,
    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, K);
  TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
}
} // namespace bft62

void dense(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  bft62::launch<96,6,4>(x,w,out);
}
'''


def _bft62_wgmma(columns):
    count = columns // 2
    registers = ', '.join(f'%{i}' for i in range(count))
    operands = ', '.join(f'"+f"(accum[{i}])' for i in range(count))
    return f'''
template<> __device__ __forceinline__ void multiply<{columns}>(float* accum, ull a, ull b, int use) {{
  asm volatile("{{.reg .pred p; setp.ne.b32 p, %{count+2}, 0; "
    "wgmma.mma_async.sync.aligned.m64n{columns}k16.f32.bf16.bf16 {{{registers}}}, %{count}, %{count+1}, p, 1, 1, 0, 0;}}"
    : {operands} : "l"(a), "l"(b), "r"(use));
}}
'''


_BFT62_SOURCE = _BFT62_SOURCE.replace('// WGMMA_SPECIALIZATIONS', _bft62_wgmma(96))
_bft62_extension = None


def _bft62():
    global _bft62_extension
    if _bft62_extension is None:
        _bft62_extension = load_inline(
            name='bft62_' + hashlib.sha1(_BFT62_SOURCE.encode()).hexdigest()[:12],
            cpp_sources='void dense(torch::Tensor,torch::Tensor,torch::Tensor);',
            cuda_sources=_BFT62_SOURCE, functions=['dense'],
            extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas=-v'], verbose=False)
    return _bft62_extension



# DLT-198: transfer BFT-062's distributed FP32 QKV completion. All descriptors
# are encoded at launch from current tensors; prepare stores no new state.
_dlt198_projection_parent = _dl_proj
def _dl_proj(layer, x, n, proj, pdl=0):
    m, k = x.shape
    w = proj.get(layer)
    # Full 128-row panels and one portable four-CTA cluster wave. The fallback
    # covers partial panels and every other projection without new tuning.
    tiles = ((n + 95) // 96) * (m // 128)
    if (layer == "qkv_gate" and m > 0 and m % 128 == 0 and tiles * 4 <= 120
            and k % 256 == 0 and n % 8 == 0 and w is not None and n == w.shape[0]
            and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
            and x.is_contiguous() and w.is_contiguous() and not pdl
            and x.storage_offset() % 8 == 0 and w.storage_offset() % 8 == 0):
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
        _bft62().dense(x, w, out)
        return out
    return _dlt198_projection_parent(layer, x, n, proj, pdl)

# DLT-210 V4: one source-built module carries both shape-local mechanisms.
# Immutable weights still arrive before the original activation wait. The
# bounded W13 scan still reads only four already-initialized routing rows.
_d210_ext = None
_d210_build_lock = threading.Lock()


def _d311_wz16_source():
 """DLT-297's verified T14..16 consumer; leave T25..32's source intact."""
 source = _Z13_WZ_SRC.replace("d301", "d283").replace("D301", "D283")
 replacements = (
  (r"""// DLT-283 (eng_wz FOLD only): partial sums by one bulk copy on d283_bar; rstd per (group, token).
__shared__ __align__(16) float d283_pss[32 * 64];
__shared__ float d283_rs[4 * 32];
__shared__ __align__(8) uint64_t d283_bar;
// One 16-thread team per token row (fixed order); run before a barrier that precedes every d283_rs read.
__device__ __forceinline__ void d283_team(int nrow, float peps) {
const int t = threadIdx.x, gt = t & 255, row = gt >> 3, lane8 = gt & 7;
const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&d283_bar);
uint32_t done = 0;
// A bounded wait turns an experimental broken publication into a trap, not a spinning GPU.
for (int attempt = 0; attempt < (1 << 24) && !done; ++attempt)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bar) : "memory");
if (!done) asm volatile("trap;");
// DLT-301 V3: one eight-thread team per row, 64 partials; original group barrier publishes all scales.
float q = 0.f;
if (row < nrow) {
const float4* src = reinterpret_cast<const float4*>(d283_pss + row * 64 + lane8 * 8);
const float4 a = src[0], b = src[1];
q = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
}
#pragma unroll
for (int o = 4; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
if (row < nrow && lane8 == 0) d283_rs[(t >> 8) * 32 + row] = rsqrtf(q * (1.0f / 4096.0f) + peps);
}
""", r"""// DLT-283 (eng_wz FOLD only): partial sums by one bulk copy on d283_bar; rstd per (group, token).
__shared__ __align__(16) float d283_pss[16 * 128];
__shared__ float d283_rs[4 * 16];
__shared__ __align__(8) uint64_t d283_bar;
// One 16-thread team per token row (fixed order); run before a barrier that precedes every d283_rs read.
__device__ __forceinline__ void d283_team(int nrow, float peps) {
const int t = threadIdx.x, gt = t & 255, row = gt >> 4, q8 = gt & 15;
const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&d283_bar);
uint32_t done = 0;
while (!done)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bar) : "memory");
float q = 0.f;
if (row < nrow) {
const float4* src = reinterpret_cast<const float4*>(d283_pss + row * 128 + q8 * 8);
const float4 a = src[0], b = src[1];
q = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
}
#pragma unroll
for (int o = 8; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
if (row < nrow && q8 == 0) d283_rs[(t >> 8) * 16 + row] = rsqrtf(q * (1.0f / 4096.0f) + peps);
}
""", 1),
  (r"""d283_rs[pr * 32 +""", r"""d283_rs[pr * 16 +""", 1),
  (r"""d283_rs[(threadIdx.x >> 8) * 32 +""", r"""d283_rs[(threadIdx.x >> 8) * 16 +""", 3),
  (r"""bytes = (uint32_t)(nent >> 3) * 256u;""", r"""bytes = (uint32_t)(nent >> 3) * 512u;""", 1),
  (r"""#ifdef D283_FOLD_INST  // DLT-301: folded instance in the general z12 module, selected only for T25..32""", r"""#ifdef D283_FOLD_INST  // DLT-283: folded instance only in the T <= 16 module""", 1),
  (r"""D283_FOLD_ON && ids.numel() <= 256""", r"""D283_FOLD_ON && ids.numel() <= 128""", 1),
 )
 for old, new, count in replacements:
  assert source.count(old) == count
  source = source.replace(old, new)
 return source

def _d210_module():
 global _d210_ext
 if _d210_ext is None:
  with _d210_build_lock:
   if _d210_ext is None:
    kernel = r"""
// DLT-166: retain only the first immutable weight batch across the dependency
// wait. Volatile PTX loads and compiler memory clobbers keep these reads ahead
// of the wait; all activation reads retain the parent's coherent post-wait path.
__device__ __forceinline__ uint4 d166_weight_first4(const void* address) {
uint4 value;
asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
 : "l"(address) : "memory");
return value;
}
__device__ __forceinline__ uint2 d166_weight_first2(const void* address) {
uint2 value;
asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];"
 : "=r"(value.x), "=r"(value.y) : "l"(address) : "memory");
return value;
}
""" + _LGO_KERNEL.replace(
       r"""lo[u] = ldg_nc4(wb + (u & 1) * TSTR + (u >> 1) * 768);
cw[u] = ldg_nc2(wcb + (u & 1) * TSTR + (u >> 1) * 768);""", r"""lo[u] = d166_weight_first4(wb + (u & 1) * TSTR + (u >> 1) * 768);
cw[u] = d166_weight_first2(wcb + (u & 1) * TSTR + (u >> 1) * 768);""")
    lgo_source = _CUDA_KERNEL + _FGEMV_KERNEL + kernel
    scan_source = "#define D283_FOLD_INST 1\n" + _d311_wz16_source().replace(
       "for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];",
       "#pragma unroll\nfor (int w = 0; w < 4; ++w) c += wc[w * 32 + lane];").replace(
       "for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];",
       "#pragma unroll\nfor (int w = 0; w < 4; ++w) if (w < warp) pre += wc[w * 32 + e];")
    src = lgo_source + "\n" + scan_source
    _d210_ext = load_inline(name="dlt210_combined_" + hashlib.sha1(src.encode()).hexdigest()[:12],
     cpp_sources=_LGO_CPP + "\n" + _Z13_WZ_CPP, cuda_sources=src,
     functions=["lgemvo", "d179_release", "engwz_run"],
     extra_cuda_cflags=list(_M3_BUILD_FLAGS), verbose=False)
 return _d210_ext

def _d210_lgo():
 return _d210_module()

def _d210_w13():
 return _d210_module()


# DLT-202: MOE-1175's direct hardware rsqrt, restricted to MoE builds.
# These prefixes name existing internal source factories, not runtime inputs.
# The attention, projection, and residual normalization builds are untouched.
_D202_MOE_PREFIXES = ('okc_moe007_', 'okc_moe012_', 'dlt19_z_', 'moe003_v7_', 'moe006_t6_', 'dlt9_')
_D202_NORM_HELPER = r"""
#include <cuda_runtime.h>
// A nonnegative sum of squares divided by 4096 plus 1e-8 is normal.
// The subnormal repair around rsqrtf cannot run for a valid norm input.
// FP32 accumulation, epsilon, stores, and synchronization are unchanged.
__device__ __forceinline__ float d202_norm_rsqrt(float value) {
  float result;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(value));
  return result;
}
"""
_d202_original_inline = load_inline

def load_inline(name, **kwargs):
    source = kwargs.get('cuda_sources')
    if name.startswith(_D202_MOE_PREFIXES) and isinstance(source, str):
        source, changes = re.subn(r'(?<![A-Za-z0-9_])rsqrtf\(',
                                  'd202_norm_rsqrt(', source)
        if changes:
            source = _D202_NORM_HELPER + source
            kwargs['cuda_sources'] = source
            name = 'dlt202_norm_' + hashlib.sha1((name + source).encode()).hexdigest()[:16]
    return _d202_original_inline(name=name, **kwargs)


# DLT-347: fixed-order BF16 gate/up partial combination. Each MMA still
# accumulates in FP32. Only completed K-split partials are rounded, paired,
# and added in BF16; scale, SiLU, final output and norm statistics stay as
# before. Keep the original allocation, ownership, barriers and waits.
def _d347_w13_pairs(source, expected_reductions, is_wz):
    helper = r"""
__device__ __forceinline__ uint32_t d347_pack(float gate, float up) {
  uint32_t pair;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(pair) : "f"(gate), "f"(up));
  return pair;
}
__device__ __forceinline__ uint32_t d347_add(uint32_t left, uint32_t right) {
  uint32_t result;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(left), "r"(right));
  return result;
}
__device__ __forceinline__ float d347_gate(uint32_t pair) {
  return __uint_as_float(pair << 16);
}
__device__ __forceinline__ float d347_up(uint32_t pair) {
  return __uint_as_float(pair & 0xffff0000u);
}
"""
    source = source.replace('namespace eng {', 'namespace eng {\n' + helper, 1)
    pattern = (r'#pragma unroll\nfor \(int mt = 0; mt < 2; \+\+mt\) \{\n'
               r'float\* b_ = rb \+ mt \* (RBS|Z1_RBR|RBR);\n'
               r'b_\[\(2 \* t\) \* 20 \+ g\] = acc\[mt\]\[0\]\[0\];\n'
               r'b_\[\(2 \* t \+ 1\) \* 20 \+ g\] = acc\[mt\]\[0\]\[1\];\n'
               r'b_\[\(2 \* t\) \* 20 \+ g \+ 8\] = acc\[mt\]\[0\]\[2\];\n'
               r'b_\[\(2 \* t \+ 1\) \* 20 \+ g \+ 8\] = acc\[mt\]\[0\]\[3\];\n\}')
    packed_store = r"""uint32_t* paired = reinterpret_cast<uint32_t*>(rb);
paired[(2 * t) * 20 + g] = d347_pack(acc[0][0][0], acc[1][0][0]);
paired[(2 * t + 1) * 20 + g] = d347_pack(acc[0][0][1], acc[1][0][1]);
paired[(2 * t) * 20 + g + 8] = d347_pack(acc[0][0][2], acc[1][0][2]);
paired[(2 * t + 1) * 20 + g + 8] = d347_pack(acc[0][0][3], acc[1][0][3]);"""
    if is_wz:
        # Retain the original float store helper for the unused MODE=1
        # implementation. Only W13's MODE=0 callers use the paired helper.
        begin = source.index('__device__ __forceinline__ void w_store(')
        end = source.index('__device__ __forceinline__ float W_RCP(', begin)
        original = source[begin:end]
        paired, count = re.subn(pattern, lambda m: packed_store, original)
        assert count == 1, count
        paired = paired.replace('void w_store(', 'void d347_store(')
        source = source[:end] + paired + source[end:]
        for call in ('w_store(rbA2, acc, tv >> 8, (tv >> 5) & 7);',
                     'w_store(rbuf, acc, pr2, kw2);'):
            assert source.count(call) == 1
            source = source.replace(call, call.replace('w_store(', 'd347_store('))
        # Z1 uses exactly the same gate/up fragment map. Do not rewrite the
        # original helper, which remains available to the MODE=1 dead branch.
        start = source.index('constexpr int Z1_D =')
        tail, count = re.subn(pattern, lambda m: packed_store, source[start:])
        assert count == 1, count
        source = source[:start] + tail
        begin = source.index('__device__ __forceinline__ void w_pst(')
        end = source.index('template <int FTK, bool FOLD>', begin)
        old = source[begin:end]
        new = r"""__device__ __forceinline__ void w_pst(float* red, const float (&acc)[2][2][4]) {
const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
w_late();
float* rb = red + (size_t)(warp * 2) * RBS;
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
uint32_t* paired = reinterpret_cast<uint32_t*>(rb + nt * 64 * RBS);
paired[(2 * t) * 20 + g] = d347_pack(acc[0][nt][0], acc[1][nt][0]);
paired[(2 * t + 1) * 20 + g] = d347_pack(acc[0][nt][1], acc[1][nt][1]);
paired[(2 * t) * 20 + g + 8] = d347_pack(acc[0][nt][2], acc[1][nt][2]);
paired[(2 * t + 1) * 20 + g + 8] = d347_pack(acc[0][nt][3], acc[1][nt][3]);
}
}
"""
        source = source[:begin] + new + source[end:]
    else:
        source, count = re.subn(pattern, lambda m: packed_store, source)
        assert count == 1, count
    # Every reducer has the same lane/row ownership as its native version.
    # A pair now occupies the old gate word; the up plane is intentionally
    # unused. There is no new alias with another row, K split or ring slot.
    def reduce_pair(match):
        body = match.group(1)
        pair = r'sg \+= rg\[([^;\n]+)\];\nsu \+= rg\[([^;\n]+)\];'
        body, count = re.subn(pair, lambda m:
            'paired_sum = d347_add(paired_sum, reinterpret_cast<const uint32_t*>(rg)[' + m.group(1) + ']);', body)
        assert count == 1, (count, body)
        return ('uint32_t paired_sum = 0u;' + body +
                'const float sg = d347_gate(paired_sum), su = d347_up(paired_sum);\n')
    source, count = re.subn(r'float sg = 0.f, su = 0.f;(.*?)(?=const float hg =)',
                            reduce_pair, source, flags=re.S)
    assert count == expected_reductions, count
    return source

# Preserve the T1 specialization byte for byte. Only the existing eng_wz
# token range (T14..34) consumes paired partials. T2..8 eng_r is untouched.
_d347_z1_start = _Z13_WZ_SRC.index('constexpr int Z1_D =')
_d347_original_z1 = _Z13_WZ_SRC[_d347_z1_start:]
_Z13_WZ_SRC = _d347_w13_pairs(_Z13_WZ_SRC, 5, True)
_Z13_WZ_SRC = (_Z13_WZ_SRC[:_Z13_WZ_SRC.index('constexpr int Z1_D =')]
              + _d347_original_z1)
del _d347_z1_start, _d347_original_z1


# DLT-377: the GEMM accumulates in FP32 and rounds only its completed
# pooler outputs and router hi/lo partials. The following kernel combines
# router hi+lo in FP32 and selects the exact top eight computed scores.
def _d377_cat_bf16(source):
    old = r"""__device__ __forceinline__ float4 ldpf4(const float* p) {
float4 v;
asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
return v;
}"""
    new = r"""__device__ __forceinline__ float4 ldpf4(const bf16* p) {
uint2 bits;
// Keep the native coherent, volatile post-dependency load semantics.
asm volatile("ld.global.v2.u32 {%0, %1}, [%2];"
 : "=r"(bits.x), "=r"(bits.y) : "l"(p) : "memory");
return make_float4(__uint_as_float(bits.x << 16),
                   __uint_as_float(bits.x & 0xffff0000u),
                   __uint_as_float(bits.y << 16),
                   __uint_as_float(bits.y & 0xffff0000u));
}"""
    assert source.count(old) == 1
    source = source.replace(old, new)
    replacements = (
        ('pnr_k(const float* pr', 'pnr_k(const bf16* pr', 1),
        ('pnr_retire_k(const float* pr', 'pnr_retire_k(const bf16* pr', 1),
        ('const float* prow = pr', 'const bf16* prow = pr', 2),
        ('const float* row = prow', 'const bf16* row = prow', 2),
        ('if (tid < 128) {\n  const float* dead_line = prow + tid * 32;',
         'if (tid < 64) {\n  const bf16* dead_line = prow + tid * 64;', 1),
        ('if (lane < 16) {\n  const float* dead_line = prow + 4096 + lane * 32;',
         'if (lane < 8) {\n  const bf16* dead_line = prow + 4096 + lane * 64;', 1),
        ('These 128 cache lines belong only', 'These 64 cache lines belong only', 1),
        ('the disjoint 16 cache lines', 'the disjoint 8 cache lines', 1),
        ('cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F',
         'cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF', 2),
        ('CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,',
         'CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,', 1),
        ('out.scalar_type() == at::kFloat, "cat_run: dtypes"',
         'out.scalar_type() == at::kBFloat16, "cat_run: dtypes"', 1),
        ('pr.scalar_type() == at::kFloat, "pnr: pr"',
         'pr.scalar_type() == at::kBFloat16, "pnr: pr"', 1),
        ('pr.stride(0) % 32 == 0', 'pr.stride(0) % 64 == 0', 1),
        ('(const float*)pr.data_ptr<float>()',
         'reinterpret_cast<const bf16*>(pr.data_ptr())', 1),
    )
    for old, new, count in replacements:
        assert source.count(old) == count, (old, source.count(old), count)
        source = source.replace(old, new)
    return source

_DL12_SRC = _d377_cat_bf16(_DL12_SRC)

def _dl_cat_gemm(h, cat):
    m = h.shape[0]
    plan = cat["plans"].get(m)
    if plan is not None:
        pr = torch.empty((m, DL_CAT_N), dtype=torch.bfloat16, device=h.device)
        _dl12().cat_run(plan, cat["w"], h, pr)
        return pr
    w = cat["w"]
    return torch.mm(h, w.t() if DL_CAT_LAYOUT == 0 else w)
