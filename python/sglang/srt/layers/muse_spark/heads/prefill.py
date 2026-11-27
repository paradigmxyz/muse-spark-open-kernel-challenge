import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl
import torch.nn.functional as F
def _empty(device,*shape,dtype=torch.bfloat16):
	return torch.empty(shape,dtype=dtype,device=device)
def _build_extension(prefix,cpp,cuda,functions=None,flags=('-std=c++20',),**kwargs):
	return load_inline(prefix+hashlib.sha1(str((cpp,cuda)).encode()).hexdigest()[:16],cpp,cuda,functions=functions,
	extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a',*flags],**kwargs)
HIDDEN = 8192
D_EXPERT = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
COPY_SLOTS = 4
HQ,HD = (16,64)
Q_SIZE = HQ*HD
ROPE_THETA = 500000.0
LOG2E = 1.4426950408889634
KS,WBLK = (64,4608)
MOE_FINE_ORDER_SHIFT = 8
X3_MIN_T = 2048
MAX_PADDED_ROWS_PER_EXPERT = 256
STK_MIN_T,STK_MAX_T = (512,1536)
SIDE_STREAM = None
def _residual(gate):
	w = gate.float()/0.3
	beta = torch.sigmoid(w)
	alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w)*(1.0+beta),min=0.001))
	return (alpha,beta)
def _split_router(router):
	hi = router.to(torch.bfloat16)
	lo = (router-hi.float()).to(torch.bfloat16)
	return torch.cat([hi,lo],0)
def _fast_scales_ok(weights):
	return all(
		(bool(((_canon_scales(weights[k])[1]>=8)&(_canon_scales(weights[k])[1]<=126)).all()) for k in ('w13_sf','w2_sf'))
	)
def _canon_scales(sf):
	b = sf.view(torch.uint8)
	zero = b&127==0
	neg = (b&128!=0)&~zero
	canon = torch.where(zero,torch.full_like(b,56),b&127)
	return (zero,canon,neg)
def prepare(weights,experts):
	global SIDE_STREAM
	dev = weights['qkv_gate'].device
	st = {}
	for n in ('qkv_gate','o','pooler','unpooler'):
		st[n] = weights[n].contiguous()
	st['router_fp32'] = weights['router'].float().contiguous()
	st['router_hilo'] = _split_router(st['router_fp32'])
	for n in ('router_bias','w13_gs','w2_gs'):
		st[n] = weights[n].float().contiguous()
	st['a1'],st['b1'] = _residual(weights['attn_residual_gate'])
	st['a2'],st['b2'] = _residual(weights['ffn_residual_gate'])
	for n in ('pre_ffn_norm','post_ffn_norm','next_pre_attn_norm'):
		st['g_'+n] = weights[n].contiguous()
		st['boundary_eff_'+n] = (weights[n].float()+1.0).bfloat16()
	for n in ('pre_expert_norm','post_expert_norm'):
		st['e_'+n] = weights[n].to(torch.bfloat16)+1.0
	st['inv_freq'] = 1.0/ROPE_THETA**(torch.arange(0,HD,2,device=dev).float()/HD)
	st['mod'] = _build(_fast_scales_ok(weights))
	st['w13r'],st['w2r'] = experts['wA'],experts['wB']
	assert st['w13r'].numel()==32*32*64*9216
	assert st['w2r'].numel()==32*16*64*9216
	k = torch.arange(256,device=dev)
	s,c = k>>4,k&15
	k = 16*(4*(c>>1&3)+(s&3))+4*(s>>2)+(c&1|c>>3<<1)
	st['wgs_perm'] = (torch.arange(16,device=dev)[:,None]*256+k[None,:]).reshape(-1)
	st['e_pre_expert_norm'] = st['e_pre_expert_norm'].index_select(0,st['wgs_perm'])
	st['no_zero'] = _empty(dev,0,dtype=torch.int32)
	st['smem'] = 227*1024
	st['mod'].moe_init(st['smem'])
	st['nsm'] = torch.cuda.get_device_properties(dev).multi_processor_count
	if SIDE_STREAM is None:
		SIDE_STREAM = torch.cuda.Stream(device=dev)
	_init_lt(st,dev)
	if st.get('lt') is not None:
		st['lt2_wt'] = {
		name: st[LT_GEMMS[name][0]].t().contiguous() for name,
		rules in LT2_RANGES.items() if any((lay&2 for _,_,lay,_ in rules))
		}
	torch.cuda.synchronize()
	_pfy()
	_warm_prefill_jit(st)
	return st
LT_GEMMS = {
		'qkv': ('qkv_gate',False),'o': ('o',False),'router': ('router_hilo',True),'pooler': ('pooler',False),
		'unpooler': ('unpooler',False),'pr_stack': ('pr_stack',True)
}
LT_WORKSPACE_BYTES = 64<<20
def _lt_config(tile,option=1,cluster=3):
	return [66,tile,1,0,0,option,35,0,cluster]
_QKV_SHORT_LT = {512: _lt_config(135,2,9),576: _lt_config(33,3,7),704: _lt_config(402,5,3)}
LT2_RANGES = {
	'pr_stack': [(512,768,0,_lt_config(185,4)),(2048,4095,2,_lt_config(408,3,5))],
	'unpooler': [(736,768,2,_lt_config(32,5,2))],
	'qkv': [(6144,1073741824,0,_lt_config(457)),(512,768,0,_lt_config(455,1,2)),(2912,3016,0,_lt_config(496,5,2))],
	'o': [(448,2047,0,_lt_config(20,0,2)),(2048,8191,0,_lt_config(408)),(8192,1<<30,0,_lt_config(201,2,5))],
	'pooler': [(10240,1<<30,0,_lt_config(29))],
}
LT_WS0_MM = ('pooler','unpooler')
LT_WS0_MIN_T = 2048
_UNPOOLER_GRID = [
	(2048,184,2,5),(2080,347),(2144,29),(2176,29,3,5),(2208,29),(2272,421,5,3),
	(2336,335),(2368,465,5,3),(2400,0,0,0),(2432,201,2,2),(2464,347),(2496,29),
	(2592,340),(2624,335),(2656,414,5,3),(2720,189,2,5),(2848,29),(2912,184,2,2),
	(2976,197,2,5),(3104,414,5,3),(3168,502,7,5),(3200,29),(3232,20,3,5),(3360,465,5,3),
	(3392,421,5,3),(3488,29),(3552,201,2,5),(3616,184,0,3),(3680,197,0,3),(3712,184,0,3),
	(3744,184,2,5),(3872,347),(3904,184,0,3),(3936,421,5,3),(4064,184,2,5),(4111,)
]
LT2_RANGES['unpooler'] += [
	(max(point-15,2048),following[0]-16,0,_lt_config(tile,*options) if tile else None)
	for (point,tile,*options),following in zip(_UNPOOLER_GRID,_UNPOOLER_GRID[1:])
]+\
		[(4096,1<<30,0,_lt_config(197,2,5))]
def _build_lt():
	return _build_extension('okc_prefill_lt_',LT_GLUE,None,['lt_heur','lt_heur_sm','lt_add','lt_run'],
	extra_cflags=['-O3','-std=c++20'],extra_ldflags=['-lcublasLt'],with_cuda=True)
LT2_RANGES = {k: [r for r in rules if not (r[2]&2)] for k,rules in LT2_RANGES.items()}
_init_lt = None
def _mm_raw(st,x,name,side=False,out=None):
	T = x.shape[0]
	if T<=8 and name=='router':
		logits = F.linear(x.float(),st['router_fp32'])
		return torch.cat((logits,torch.zeros_like(logits)),dim=1)
	if T<=8 and name=='unpooler':
		return F.pad(torch.mm(x,st['unpooler'][:1024].t()),(0,7168))
	wn,f32 = LT_GEMMS[name]
	w = st[wn]
	lt = st.get('lt')
	if lt is not None:
		plans = _LT_PLANS.setdefault((x.device,lt,tuple(w.shape),f32,st['lt_ws'].numel()),{})
		if (T,name) not in plans:
			plan = -1
			if (name=='qkv' and (T in _QKV_SHORT_LT or 584<=T<=672) and w.shape==(2304,8192)
				and st.get('nsm')==132 and torch.cuda.get_device_capability(x.device)==(9,0)):
				cfg = _QKV_SHORT_LT.get(T)
				plan = lt.lt_heur_sm(T,*w.shape,st['nsm']) if cfg is None else lt.lt_add(T,*w.shape,False,0,cfg,0)
			if plan==-1:
				plan = next((lt.lt_add(T,*w.shape,f32,rule[2],rule[3],st['lt_ws'].numel()) if rule[3] else 'mm'
					for rule in LT2_RANGES.get(name,()) if rule[0]<=T<=rule[1]),None)
			if plan in (None,-1) and (name in LT_WS0_MM and T>=LT_WS0_MIN_T or name=='router'):
				plan = lt.lt_heur(T,*w.shape,f32,0)
			plans[T,name] = None if plan==-1 else plan
		plan = plans[T,name]
		if plan is not None and plan!='mm':
			if out is None:
				out = _empty(x.device,T,w.shape[0],dtype=torch.float32 if f32 else torch.bfloat16)
			lt.lt_run(plan,x,w,st['lt2_wt'].get(name,w),out,st['lt_ws_side'] if side else st['lt_ws'])
			return out
	if out is not None:
		return torch.mm(x,w.t(),out=out)
	return torch.mm(x,w.t(),out_dtype=torch.float32) if f32 else torch.mm(x,w.t())
_LT_PLANS = {}
def _mm(st,x,name,side=False,out=None):
	out = _mm_raw(st,x,name,side,out)
	return out
LT_GLUE = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
using torch::Tensor;
using i64 = int64_t;
struct Plan {
	cublasLtMatmulDesc_t op;
	cublasLtMatrixLayout_t a, b, c;
	cublasLtMatmulAlgo_t algo;
	bool pk;
	bool no_ws0;
};
static std::vector<Plan> plans;
static cublasLtHandle_t lt;
static Plan make(i64 m, i64 n, i64 k, bool f32, i64 lay) {
	if (!lt) TORCH_CHECK(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate");
	Plan p{};
	p.pk = lay & 2;
	cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
	cublasOperation_t ta = p.pk ? CUBLAS_OP_N : CUBLAS_OP_T;
	cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
	cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, p.pk ? n : k, p.pk ? k : n, p.pk ? n : k);
	cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);
	cublasLtMatrixLayoutCreate(&p.c, f32 ? CUDA_R_32F : CUDA_R_16BF, n, m, n);
	return p;
}
static i64 keep(Plan& p, bool ok) {
	if (!ok) {
		cublasLtMatrixLayoutDestroy(p.a); cublasLtMatrixLayoutDestroy(p.b); cublasLtMatrixLayoutDestroy(p.c);
		cublasLtMatmulDescDestroy(p.op);
		return -1;
	}
	plans.push_back(p);
	return (i64)plans.size() - 1;
}
static bool fits(Plan& p, i64 ws) {
	cublasLtMatmulHeuristicResult_t r{};
	return cublasLtMatmulAlgoCheck(lt, p.op, p.a, p.b, p.c, p.c, &p.algo, &r) == CUBLAS_STATUS_SUCCESS &&
				 r.state == CUBLAS_STATUS_SUCCESS && r.workspaceSize <= (size_t)ws;
}
static i64 lt_heur_impl(i64 m, i64 n, i64 k, bool f32, i64 ws, int sms) {
	Plan p = make(m, n, k, f32, 0);
	if (sms > 0 && cublasLtMatmulDescSetAttribute(
					p.op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sms, sizeof(sms)) != CUBLAS_STATUS_SUCCESS) {
		return keep(p, false);
	}
	cublasLtMatmulPreference_t pref;
	cublasLtMatmulPreferenceCreate(&pref);
	uint64_t w = (uint64_t)ws;
	cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w));
	cublasLtMatmulHeuristicResult_t r{};
	int cnt = 0;
	cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 1, &r, &cnt);
	cublasLtMatmulPreferenceDestroy(pref);
	if (sms > 0 && cnt > 0) {
		int32_t split_k = 0;
		size_t received = 0;
		if (r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize != 0 ||
				cublasLtMatmulAlgoConfigGetAttribute(&r.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
																						&split_k, sizeof(split_k), &received) != CUBLAS_STATUS_SUCCESS ||
				split_k > 1) {
			return keep(p, false);
		}
	}
	p.algo = r.algo;
	return keep(p, cnt > 0);
}
i64 lt_heur(i64 m, i64 n, i64 k, bool f32, i64 ws) {
	return lt_heur_impl(m, n, k, f32, ws, 0);
}
i64 lt_heur_sm(i64 m, i64 n, i64 k, i64 sms) {
	return lt_heur_impl(m, n, k, false, 0, static_cast<int>(sms));
}
i64 lt_add(i64 m, i64 n, i64 k, bool f32, i64 lay, std::vector<i64> cfg, i64 ws) {
	Plan p = make(m, n, k, f32, lay);
	const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;
	cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &p.algo);
	for (int i = 1; i < 9; i++) {
		uint32_t v = (uint32_t)cfg[i];
		uint16_t h = (uint16_t)cfg[i];
		cublasLtMatmulAlgoConfigSetAttribute(&p.algo, (cublasLtMatmulAlgoConfigAttributes_t)i, i < 7 ? (void*)&v : &h,
																				 i < 7 ? sizeof(v) : sizeof(h));
	}
	return keep(p, fits(p, ws));
}
void lt_run(i64 id, Tensor x, Tensor w, Tensor wt, Tensor out, Tensor ws) {
	Plan& p = plans.at(id);
	const float one = 1.f, zero = 0.f;
	auto mm = [&](void* wsp, size_t bytes) {
		return cublasLtMatmul(lt, p.op, &one, p.pk ? wt.data_ptr() : w.data_ptr(), p.a, x.data_ptr(), p.b, &zero, out.data_ptr(), p.c,
													out.data_ptr(), p.c, &p.algo, wsp, bytes, c10::cuda::getCurrentCUDAStream());
	};
	cublasStatus_t s = CUBLAS_STATUS_NOT_SUPPORTED;
	if (!p.no_ws0 && (s = mm(nullptr, 0)) != CUBLAS_STATUS_SUCCESS) p.no_ws0 = true;
	if (s != CUBLAS_STATUS_SUCCESS) s = mm(ws.data_ptr(), (size_t)ws.numel());
	TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLtMatmul failed: ", (int)s);
}
'''
_PFY_SRC = r'''
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
namespace pfy {
using u32 = uint32_t;
using u64 = uint64_t;
#define REG4(c,v,k) c(v[k]),c(v[k+1]),c(v[k+2]),c(v[k+3])
#define REG8(c,v,k) REG4(c,v,k),REG4(c,v,k+4)
#define REG32(c,v) REG8(c,v,0),REG8(c,v,8),REG8(c,v,16),REG8(c,v,24)
#define ACC32 "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define QK_A u32 a0, u32 a1, u32 a2, u32 a3
#define QK_IN "r"(a0),"r"(a1),"r"(a2),"r"(a3)
DEVI void pv64(float (&o)[32], QK_A, u64 bd) {
	asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {" ACC32 "},{%32,%33,%34,%35},%36,1,1,1;"
							 : REG32("+f", o) : QK_IN, "l"(bd));
}
constexpr int HKV = 2, NST = 8, TK = 8192, TSTR = 2 * TK, ST = TSTR + 1024, STU = ST >> 4, BAR = NST * ST, NJ = 4,
							SMEM = BAR + 16 * NST + 20 * NJ + 1024, OBOFF = (SMEM + 1023) & ~1023, SMEM_O = OBOFF + 3 * TK + 1024,
							QSOFF = (SMEM_O + 1023) & ~1023, SMEM_Q = QSOFF + 12288 + 1024, PREG = 24, CREG = 200;
constexpr float M_INIT = -1e30f;
#define PREFILL_STEP_QKF 1
DEVI void mbar_init(u32 b, u32 n) { asm volatile("mbarrier.init.shared.b64 [%0],%1;" ::"r"(b), "r"(n)); }
DEVI void mbar_wait(u32 b, u32 par) {
	asm volatile("{.reg .pred p;W:mbarrier.try_wait.parity.shared.b64 p,[%0],%1,0;@!p bra W;}" ::"r"(b), "r"(par) : "memory");
}
DEVI void mbar_arrive(u32 b) { asm volatile("mbarrier.arrive.shared.b64 _,[%0];" ::"r"(b) : "memory"); }
DEVI void mbar_expect(u32 b, u32 n) { asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;" ::"r"(b), "r"(n) : "memory"); }
DEVI void bulk(u32 d, const void *s, u32 n, u32 b) {
	asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];" ::"r"(d), "l"(s), "r"(n), "r"(b) : "memory");
}
DEFINE_WGMMA_SYNC()
DEVI u32 dlo(u32 a) { return (a >> 4) | 0x10000u; }
DEVI u64 dsetk(u32 lo) { return lo | 0x8000002000000000ull; }
DEVI u64 dsetv(u32 lo) { return lo | 0x8000004000000000ull; }
template <int N> DEVI void pin(float (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
template <int N> DEVI void pinu(u32 (&r)[N]) {
#pragma unroll
	for (int i = 0; i < N; i++) asm volatile("" : "+r"(r[i]) :: "memory");
}
DEVI float ex2(float y) { float r; asm("ex2.approx.f32 %0,%1;" : "=f"(r) : "f"(y)); return r; }
DEVI float ex2z(float y) { float r; asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(y)); return r; }
DEVI u32 pack_bf16(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
#define ACC64 ACC32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define REG64(c,v) REG8(c,v,0),REG8(c,v,8),REG8(c,v,16),REG8(c,v,24),REG8(c,v,32),REG8(c,v,40),REG8(c,v,48),REG8(c,v,56)
#define WG_QKF(NAME, ARGS, APTX, SD, CONS, ...) \
	DEVI void NAME(float (&s)[64], ARGS, u64 bd) { \
		asm volatile("wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {" ACC64 "}," APTX "," #SD ",1,1;" \
								 : REG64(CONS, s) : __VA_ARGS__, "l"(bd)); }
WG_QKF(qkf0, QK_A, "{%64,%65,%66,%67},%68", 0, "=f", QK_IN)
WG_QKF(qkf1, QK_A, "{%64,%65,%66,%67},%68", 1, "+f", QK_IN)
WG_QKF(qkfs0, u64 ad, "%64,%65", 0, "=f", "l"(ad))
WG_QKF(qkfs1, u64 ad, "%64,%65", 1, "+f", "l"(ad))
DEVI u32 p4(float x0, float x1, float x2, float x3) {
	u32 r;
	asm("{.reg .b16 l,h;cvt.rn.satfinite.e4m3x2.f32 l,%2,%1;cvt.rn.satfinite.e4m3x2.f32 h,%4,%3;mov.b32 %0,{l,h};}"
			: "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
	return r;
}
DEVI void hoist_f32(float m0, float m1, float a, float (&ht)[4]) {
	constexpr float thr = 0.f;
	ht[0] = m0 + thr / a; ht[1] = m1 + thr / a;
	ht[2] = 8.f - m0 * a; ht[3] = 8.f - m1 * a;
}
template <int MASK, class SYNC>
DEVI void softmax_f32(float (&s)[64], float (&o)[32], float (&ls)[2], u32 (&pa)[16], float &m0, float &m1, float a,
                      float (&ht)[4], SYNC &&sync, int first, int vis0, int vis1, int lo0, int lo1,
                      bool fz) {
	if constexpr (MASK == 1 || MASK == 2) {
		const int A[2] = {lo0 - first, lo1 - first}, B[2] = {vis0 - first, vis1 - first};
#pragma unroll
		for (int i = 0; i < 64; i++) {
			const int k = 8 * (i >> 2) + (i & 1), r = (i >> 1) & 1;
			if (MASK == 1 ? k < A[r] : k > B[r]) s[i] = __int_as_float(0xff800000);
		}
	}
	if constexpr (MASK == 3) {
		auto rowmask = [](int A, int B) {
			u32 w = 0;
#pragma unroll
			for (int e = 0; e < 2; e++) {
				int lo = (A - e + 7) >> 3, hi = (B - e) >> 3;
				lo = lo < 0 ? 0 : (lo > 16 ? 16 : lo);
				hi = hi > 15 ? 15 : (hi < -1 ? -1 : hi);
				w |= ((0xFFFFu << lo) & 0xFFFFu & (0xFFFFu >> (15 - hi))) << (16 * e);
			}
			return w;
		};
		const u32 W[2] = {rowmask(lo0 - first, vis0 - first), rowmask(lo1 - first, vis1 - first)};
#pragma unroll
		for (int i = 0; i < 64; i++)
			if (!((W[(i >> 1) & 1] >> (16 * (i & 1) + (i >> 2))) & 1)) s[i] = __int_as_float(0xff800000);
	}
	float ps[2];
	auto pexp = [&]() {
#pragma unroll
	for (int c = 0; c < 4; c++)
#pragma unroll
		for (int k = 0; k < 4; k++) {
			const int b = 16 * c + 8 * (k >> 1) + 2 * (k & 1);
			const float off = (k & 1) ? ht[3] : ht[2];
			auto p4 = [&](float x0, float x1, float x2, float x3) {
				const float q = (x0 + x1) + (x2 + x3);
				ps[k & 1] = (c == 0 && k < 2) ? q : ps[k & 1] + q;
				return pfy::p4(x0, x1, x2, x3);
			};
      pa[4 * c + k] = p4(ex2z(fmaf(s[b], a, off)), ex2z(fmaf(s[b + 1], a, off)),
                               ex2z(fmaf(s[b + 4], a, off)), ex2z(fmaf(s[b + 5], a, off)));
		}
	};
	auto tree = [&](float (&t)[2]) {
#pragma unroll
		for (int rr = 0; rr < 2; rr++) {
			float v[16];
#pragma unroll
			for (int j = 0; j < 16; j++) v[j] = fmaxf(s[4 * j + 2 * rr], s[4 * j + 2 * rr + 1]);
#pragma unroll
			for (int j = 0; j < 8; j++) v[j] = fmaxf(v[j], v[j + 8]);
#pragma unroll
			for (int j = 0; j < 4; j++) v[j] = fmaxf(v[j], v[j + 4]);
			t[rr] = fmaxf(fmaxf(v[0], v[2]), fmaxf(v[1], v[3]));
		}
	};
	float t[2];
  tree(t);
  const bool go = __any_sync(~0u, (t[0] > ht[0]) | (t[1] > ht[1]));
	sync();
	if (go) {
		float t0 = t[0], t1 = t[1];
#pragma unroll
		for (int d = 1; d <= 2; d *= 2) {
			t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, d));
			t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, d));
		}
		float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
		if (!fz) {
			float al0 = ex2((m0 - n0) * a), al1 = ex2((m1 - n1) * a);
#pragma unroll
			for (int i = 0; i < 32; i++) o[i] *= (i & 2) ? al1 : al0;
			ls[0] *= al0; ls[1] *= al1;
		}
		m0 = n0; m1 = n1;
    hoist_f32(m0, m1, a, ht);
	}
  pexp();
	ls[0] += ps[0]; ls[1] += ps[1];
}
DEVI u32 phys(u32 a) { return a ^ (((a >> 7) & 3) << 4); }
template <bool AS = false> DEVI void gather_quarter(uint8_t *sm, const int bar, const int tid, uint8_t *kt, const long long tstride, const uint8_t *kc,
															 const uint8_t *vc, const int *pt, const long long pw, const int page, const int b, const int lb,
															 const int s_b, const int win, const int t, const int q) {
	const int pc = tid & 3, hd = tid >> 3 & 1, jt = (tid >> 3 & ~1) + (tid >> 2 & 1);
	const int tf = win ? (s_b - win + 1 > 0 ? (s_b - win + 1) >> 7 : 0) : 0, k0 = (t + tf) * 128 + q * 32;
	if (t + tf >= s_b >> 7) asm volatile("griddepcontrol.wait;" ::: "memory");
	long long row[2];
#pragma unroll
	for (int u = 0; u < 2; u++) {
		const int key = k0 + u * 16 + jt;
		row[u] = key >= lb ? -1 : page == 1 ? (long long)pt[b * pw + key] : (long long)pt[b * pw + key / page] * page + key % page;
	}
	uint4 r[4];
	if constexpr (AS) {
		const u32 sb = (u32)__cvta_generic_to_shared(sm), sv = sb + 8192;
#pragma unroll
		for (int i = 0; i < 4; i++)
			asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(i & 2 ? sv + (i & 1) * 2048 + tid * 16 : sb + hd * 2048 + phys(((i & 1) * 16 + jt) * 64 + pc * 16)),
									 "l"((i & 2 ? vc : kc) + (row[i & 1] < 0 ? 0 : row[i & 1]) * 128 + hd * 64 + pc * 16), "r"(row[i & 1] < 0 ? 0 : 16) : "memory");
		asm volatile("cp.async.wait_all;" ::: "memory");
		r[2] = *(const uint4 *)(sm + 8192 + tid * 16);
		r[3] = *(const uint4 *)(sm + 10240 + tid * 16);
	} else {
#pragma unroll
		for (int i = 0; i < 4; i++)
			r[i] = row[i & 1] < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4 *)((i & 2 ? vc : kc) + row[i & 1] * 128 + hd * 64 + pc * 16);
	}
#pragma unroll
	for (int u = 0; u < 2; u++) {
		const int j = u * 16 + jt, k = (j & 1) + 2 * ((j >> 3) & 1) + 4 * ((j >> 1) & 3) + 16 * (j >> 4);
		if (!AS) *(uint4 *)(sm + hd * 2048 + phys(j * 64 + pc * 16)) = r[u];
		const u32 w[4] = {r[2 + u].x, r[2 + u].y, r[2 + u].z, r[2 + u].w};
#pragma unroll
		for (int x = 0; x < 16; x++) {
			const int d = pc * 16 + x;
			sm[4096 + hd * 2048 + (d ^ pc) * 32 + (k ^ (d & 2) << 3 ^ hd << 4)] = (uint8_t)(w[x >> 2] >> (8 * (x & 3)));
		}
	}
	asm volatile("bar.sync %0, 128;" ::"r"(bar) : "memory");
	const int d = tid >> 1, slot = (q & 1) ^ ((d >> 2) & 1);
#pragma unroll
	for (int hh = 0; hh < 2; hh++) {
		uint8_t *kd = kt + (size_t)(b * HKV + hh) * tstride + (size_t)t * TSTR;
		*(uint4 *)(kd + q * 2048 + tid * 16) = *(const uint4 *)(sm + hh * 2048 + tid * 16);
		*(uint4 *)(kd + TK + (d >> 3) * 1024 + (q >> 1) * 512 + (d & 7) * 64 + slot * 32 + (tid & 1) * 16) =
				*(const uint4 *)(sm + 4096 + hh * 2048 + (d ^ d >> 4) * 32 + ((tid & 1) ^ hh) * 16);
	}
}
__global__ void __launch_bounds__(128, 16) tile_gather(uint8_t *kt, const long long tstride, const uint8_t *kc, const uint8_t *vc,
																											 const int *pt, const long long pw, const int page, const int *lens, const int L,
																											 const int B, const int win, int *seq, int *perm, int *jctr) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	extern __shared__ __align__(16) uint8_t gather_sm[];
	const int tid = threadIdx.x, bq = blockIdx.x, TI = (int)(tstride / TSTR), b = (bq >> 2) / TI;
	if (bq == 0) {
		for (int i = tid; i < B; i += 128) seq[i] = lens[i] - L;
		if (jctr && tid == 0) *jctr = 0;
		if (perm)
			for (int i = tid; i < B; i += 128) {
				int r = 0;
				for (int x = 0; x < B; x++) r += lens[x] > lens[i] || (lens[x] == lens[i] && x < i);
				perm[r] = i;
			}
	}
	gather_quarter<true>(gather_sm, 0, tid, kt, tstride, kc, vc, pt, pw, page, b, lens[b], lens[b] - L, win, (bq >> 2) % TI, bq & 3);
}
template <int WGS, bool IGK = false, bool TRG = false, bool CARRY = false, bool MIX = false>
__global__ __launch_bounds__(128 * WGS + 128, 1) void walk(const uint8_t *q8, uint8_t *kt, uint16_t *out_b, float *out_f,
																													 float *ml, const int *seq, const int L, const int B, const long long tstride,
																													 const float a_in, const int win_in, const int NS, const float *__restrict__ ksc,
																													 const int lpt, int *jctr, const uint8_t *__restrict__ kc, const uint8_t *__restrict__ vc,
                                                           const int *__restrict__ pt, const long long pw, const int page, const int soff, int *rdy, int *done) {
	static_assert(!CARRY || (TRG && !IGK));
	auto q_start = [&](int b) { return b * L; };
	const int win = TRG ? win_in : 0;
	const int nsplit = CARRY ? 1 : NS;
	constexpr bool QS = WGS == 3 && !TRG;
	const float a = ksc ? a_in * __ldg(ksc) : a_in;
	extern __shared__ uint8_t sm_raw[];
	const u32 sraw = (u32)__cvta_generic_to_shared(sm_raw), base = (sraw + 1023) & ~1023u;
	const int tid = threadIdx.x, lane = tid & 31, cta = blockIdx.x, ncta = gridDim.x;
	const int warp = (tid & 127) >> 5;
	const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
	const int qt = (L + 7) >> 3, njobs = (qt + WGS - 1) / WGS, jobs = B * HKV * njobs * nsplit;
	const u32 barf = base + BAR, bare = barf + 8 * NST, dbase = dlo(base);
	const u32 jfull = bare + 8 * NST, jempty = jfull + 8 * NJ, jslot = jempty + 8 * NJ;
	auto job_of = [&](const int k) { return k * ncta + (!CARRY && lpt && (k & 1) ? ncta - 1 - cta : cta); };
	struct Job { int b, h, sp, qf, s_b, begin, end; };
	auto decode_job = [&](int index, bool broadcast) {
		int J = index / nsplit, sp = index % nsplit;

		const int splits = nsplit, rq = J / (HKV * njobs);
		const int b = !CARRY && lpt ? __ldg(seq + B + (jctr ? B - 1 - rq : rq)) : rq;
		const int j2 = J % (HKV * njobs);
		const int h = j2 & 1, qf = (j2 >> 1) * WGS;
		int s_b = seq[b] - (IGK ? soff : 0);
		if (broadcast) s_b = __shfl_sync(0xffffffffu, s_b, 0);
		const int T = ((s_b + (qf + WGS - 1) * 8 + 7) >> 7) + 1;
		const int Ts = win ? (s_b + qf * 8 - win + 1 > 0 ? (s_b + qf * 8 - win + 1) >> 7 : 0) : 0;
		const int per = (T - Ts + splits - 1) / splits;

		const int begin = Ts + sp * per;
		return Job{b, h, sp, qf, s_b, begin, begin + per < T ? begin + per : T};
	};
	if constexpr (IGK) {
		const int nq = 4 * B * (int)(tstride / TSTR), g = tid >> 7;
		for (int c = cta + g * ncta; c < nq; c += (blockDim.x >> 7) * ncta) {
			const int b = (c >> 2) % B;
			gather_quarter(sm_raw + g * 8192, 1 + g, tid & 127, kt, tstride, kc, vc, pt, pw, page, b, seq[b], seq[b] - soff, win, c / (4 * B), c & 3);
			asm volatile("bar.sync %0, 128;" ::"r"(1 + g) : "memory");
			if ((tid & 127) == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(rdy) : "memory");
		}
		__syncthreads();
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	if (tid == 0) {
		for (int i = 0; i < NST; i++) { mbar_init(barf + 8 * i, 1); mbar_init(bare + 8 * i, 4 * WGS); }
		for (int i = 0; i < NJ; i++) { mbar_init(jfull + 8 * i, 1); mbar_init(jempty + 8 * i, 4 * WGS); }
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	asm volatile("bar.sync 0;" ::: "memory");
	if (wg == WGS) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
		if (tid != 128 * WGS) return;
		if (!IGK) asm volatile("griddepcontrol.wait;" ::: "memory");
		int g = 0;
		bool igok = false;
		for (int k = 0;; ++k) {
			int JJ;
			if (!CARRY && jctr) {
				const int idx = atomicAdd(jctr, 1);
				JJ = idx < jobs ? jobs - 1 - idx : -1;
				const int js = k & (NJ - 1);
				if (k >= NJ) mbar_wait(jempty + 8 * js, ((k - NJ) / NJ) & 1);
				asm volatile("st.shared.u32 [%0], %1;" ::"r"(jslot + 4 * js), "r"(JJ) : "memory");
				mbar_arrive(jfull + 8 * js);
				if (JJ < 0) break;
			} else {
				if (k * ncta >= jobs) break;
				JJ = job_of(k);
				if (JJ >= jobs) continue;
			}
			const auto [b, h, sp, qf, s_b, a_, b_] = decode_job(JJ, false);
			const int tf = win ? (s_b - win + 1 > 0 ? (s_b - win + 1) >> 7 : 0) : 0;
			if (a_ >= b_) continue;
			for (int t = a_ + int(CARRY && k > 0); t <= b_; t++) {
				const int sl = g & (NST - 1);
				if (g >= NST) mbar_wait(bare + 8 * sl, ((g - NST) / NST) & 1);
				const u32 bf = barf + 8 * sl, sb = base + sl * ST;
				if (IGK && !igok) {
					const int nch = 4 * B * (int)(tstride / TSTR);
					int fv;
					do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(fv) : "l"(rdy) : "memory"); } while (fv < nch);
					asm volatile("fence.proxy.async.global;" ::: "memory");
					igok = true;
				}
				mbar_expect(bf, 2 * TK);
				size_t off = (size_t)(b * HKV + h) * tstride + (size_t)(t - tf) * TSTR;
				if constexpr (CARRY) {
					if (t == b_ && JJ + ncta < jobs) {
						const auto nx = decode_job(JJ + ncta, false);
						const int ntf = nx.s_b - win + 1 > 0 ? (nx.s_b - win + 1) >> 7 : 0;
						off = (size_t)(nx.b * HKV + nx.h) * tstride + (size_t)(nx.begin - ntf) * TSTR;
					}
				}
				bulk(sb, kt + off, 2 * TK, bf);
				g++;
			}
		}
		if constexpr (TRG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		if (IGK) {
			__threadfence();
			if (atomicAdd(done, 1) == ncta - 1) {
				rdy[0] = 0;
				*done = 0;
				__threadfence();
			}
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WGS == 3 ? 160 : CREG));
	asm volatile("griddepcontrol.wait;" ::: "memory");
	const int l = lane & 3, r0 = 2 * (8 * warp + (lane >> 2)), r1 = r0 + 1;
	int g = 0;
	float s[64];
	float o[32], ls[2];
	u32 p[16];
	u32 s2[32], p2[16];
	const u32 qsb = base + QSOFF + 4096 * (wg < 3 ? wg : 0), dq = (qsb >> 4) | 0x10000u;
	auto wait_stage = [&](const int gg) { const unsigned u = (unsigned)gg; mbar_wait(barf + 8 * (u & (NST - 1)), (u / NST) & 1); };
	auto release = [&](const int gg) { if (lane == 0) mbar_arrive(bare + 8 * ((unsigned)gg & (NST - 1))); };
	const int i0 = r0 >> 3, i1 = r1 >> 3, j0 = r0 & 7, j1 = r1 & 7;
	u32 qa[8];
	auto load_q = [&](const int b, const int h, const int t0) {
		const bool in0 = t0 + i0 < L, in1 = t0 + i1 < L;
		const u32 *q0 = (const u32 *)(q8 + (size_t)(q_start(b) + t0 + i0) * 1024 + (h * 8 + j0) * 64);
		const u32 *q1 = (const u32 *)(q8 + (size_t)(q_start(b) + t0 + i1) * 1024 + (h * 8 + j1) * 64);
#pragma unroll
		for (int c = 0; c < 2; c++) {
			qa[4 * c] = in0 ? q0[8 * c + l] : 0;
			qa[4 * c + 1] = in1 ? q1[8 * c + l] : 0;
			qa[4 * c + 2] = in0 ? q0[8 * c + 4 + l] : 0;
			qa[4 * c + 3] = in1 ? q1[8 * c + 4 + l] : 0;
		}
	};
	auto store_q = [&](const int b, const int h, const int t0) {
		const int tq = tid & 127, f = tq >> 1, hf = tq & 1;
		const int lr = (f & ~15) + 2 * (f & 7) + ((f >> 3) & 1), tok = t0 + (lr >> 3), hd = h * 8 + (lr & 7);
		uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
		if (tok < L) {
			const uint4 *src = (const uint4 *)(q8 + (size_t)(q_start(b) + tok) * 1024 + hd * 64 + hf * 32);
			v0 = src[0];
			v1 = src[1];
		}
		const u32 e0 = (u32)(f * 64 + hf * 32), e1 = e0 + 16;
		asm volatile("bar.sync %0, 128;" ::"r"(8 + wg) : "memory");
		asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(qsb + (e0 ^ (((e0 >> 7) & 3) << 4))), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w) : "memory");
		asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(qsb + (e1 ^ (((e1 >> 7) & 3) << 4))), "r"(v1.x), "r"(v1.y), "r"(v1.z), "r"(v1.w) : "memory");
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		asm volatile("bar.sync %0, 128;" ::"r"(8 + wg) : "memory");
	};
	for (int k = 0;; ++k) {
		int JJ;
		if (!CARRY && jctr) {
			const int js = k & (NJ - 1);
			mbar_wait(jfull + 8 * js, (k / NJ) & 1);
			asm volatile("ld.shared.u32 %0, [%1];" : "=r"(JJ) : "r"(jslot + 4 * js) : "memory");
			__syncwarp();
			if (lane == 0) mbar_arrive(jempty + 8 * js);
			if (JJ < 0) break;
		} else {
			if (k * ncta >= jobs) break;
			JJ = job_of(k);
			if (JJ >= jobs) continue;
		}
		const auto [b, h, sp, qf, s_b, a_, b_] = decode_job(JJ, true);
		const int t0 = (qf + wg) * 8;
		const int vis0 = s_b + t0 + i0, vis1 = s_b + t0 + i1;
		const int T0 = (s_b + t0 + 1) >> 7;
		const int lo0 = win ? s_b + t0 + i0 - win + 1 : 0, lo1 = win ? s_b + t0 + i1 - win + 1 : 0;
		const int lom = win ? s_b + t0 + 7 - win + 1 : 0, Tl = lom > 0 ? (lom + 127) >> 7 : 0;
		const bool in0 = t0 + i0 < L, in1 = t0 + i1 < L;
#pragma unroll
		for (int i = 0; i < 32; i++) o[i] = 0.f;
		ls[0] = ls[1] = 0.f;
		float m0 = M_INIT, m1 = M_INIT;
    float ht[4];
    hoist_f32(m0, m1, a, ht);
		if (a_ < b_) {
			if constexpr (QS) store_q(b, h, t0);
			else if (!CARRY || k == 0) load_q(b, h, t0);
			auto issue_pv = [&](const u32 (&probabilities)[16], const u32 value) {
#pragma unroll
				for (int c = 0; c < 4; c++)
					pv64(o, probabilities[4 * c], probabilities[4 * c + 1], probabilities[4 * c + 2], probabilities[4 * c + 3],
							 dsetv(value + 2 * (c & 1) + 32 * (c >> 1)));
			};
			auto issue_qk = [&](float (&scores)[64], const u32 dk) {
				if constexpr (QS) {
					qkfs0(scores, dsetk(dq), dsetk(dk));
					qkfs1(scores, dsetk(dq + 2), dsetk(dk + 2));
				} else {
					qkf0(scores, qa[0], qa[1], qa[2], qa[3], dsetk(dk));
					qkf1(scores, qa[4], qa[5], qa[6], qa[7], dsetk(dk + 2));
				}
			};
			auto stage_desc = [&](const int stage) { return dbase + ((unsigned)stage & (NST - 1)) * STU; };
			auto start_qk = [&](float (&scores)[64], const int stage) {
				wait_stage(stage);
				wg_fence();
				issue_qk(scores, stage_desc(stage));
				wg_commit();
				wg_wait<0>();
			};
			const int g0 = g;
			if (!CARRY || k == 0) start_qk(s, g0);
			int ring_stage = g0;
			u32 ring_offset = 8 * ((unsigned)g0 & (NST - 1));
			auto step = [&]<bool PAIR = false>(const int tile, const int mask = 0, const bool first_zero = false) {
				if constexpr (PAIR) {
					static_assert(!PAIR, "FP32 walk: single steps");
				} else {
					const int first = 128 * tile + 2 * l;
					auto sync = [&]() {
						if constexpr (PREFILL_STEP_QKF && !TRG) {
							if (!first_zero) {
								wg_wait<0>();
								pin(o);
								pinu(p);
								release(g0 + tile - a_ - 1);
							}
						}
					};
#define SOFTMAX_ONE(MASKED) softmax_f32<MASKED>(s, o, ls, p, m0, m1, a, ht, sync, first, vis0, vis1, lo0, lo1, !TRG && first_zero)
					const int md = TRG ? mask : (mask & 2);
					if (md == 0) SOFTMAX_ONE(0);
					else if (md == 1) SOFTMAX_ONE(1);
					else if (md == 2 && !(TRG && first_zero)) SOFTMAX_ONE(2);
					else SOFTMAX_ONE(3);
#undef SOFTMAX_ONE
				}
				if constexpr (CARRY) {
					if (tile + 1 == b_ && JJ + ncta < jobs) {
						const auto nx = decode_job(JJ + ncta, true);
						load_q(nx.b, nx.h, (nx.qf + wg) * 8);
					}
				}
				const int stage = ring_stage;
				const int next = stage + 1;
				const int after = g0 + (tile + 3 < b_ ? tile + 3 : b_) - a_;
				const u32 next_offset = (ring_offset + 8) & (8 * NST - 1);
				mbar_wait(barf + next_offset, ((unsigned)next / NST) & 1);
				if constexpr (PAIR) wait_stage(after);
				const u32 value = dbase + ring_offset * (STU / 8) + (TK >> 4);
				const u32 key = dbase + next_offset * (STU / 8);
				pin(o);
				pinu(p);
				if constexpr (PAIR) pinu(p2);
				wg_fence();
				if constexpr (PREFILL_STEP_QKF && !TRG) {
					issue_qk(s, key);
					wg_commit();
					issue_pv(p, value);
					wg_commit();
					wg_wait<1>();
					pin(s);
				} else {
				issue_pv(p, value);
				if constexpr (PAIR && MIX) issue_qk(s, key);
				if constexpr (PAIR) issue_pv(p2, stage_desc(stage + 1) + (TK >> 4));
				if constexpr (!(PAIR && MIX)) issue_qk(s, key);
				wg_commit();
				wg_wait<0>();
				pin(o);
				pin(s);
				if constexpr (PAIR) pinu(s2);
				if (lane == 0) mbar_arrive(bare + ring_offset);
				if constexpr (PAIR) release(stage + 1);
				}
				ring_offset = next_offset;
				ring_stage = next;
			};
			const int Te = T0 < b_ ? T0 : b_, Tb = Tl > a_ + 1 ? Tl : a_ + 1;
			step(a_, (a_ < Tl ? 1 : 0) | (a_ >= T0 ? 2 : 0), true);
			if constexpr (TRG) {
				int t = a_ + 1;
				for (; t < (Tb < T0 ? Tb : T0) && t < b_; t++) step(t, 1);
				for (; t < Tb && t < b_; t++) step(t, 3);
			}
			{
				int t = Tb;
				for (; t < Te; t++) step(t, false);
			}
			for (int t = Tb > Te ? Tb : Te; t < b_; t++) step(t, 2);
			if constexpr (PREFILL_STEP_QKF && !TRG) {
				wg_wait<0>();
				pin(o);
				release(g0 + b_ - a_ - 1);
			}
			if (!CARRY || JJ + ncta >= jobs) release(g0 + b_ - a_);
			g = g0 + b_ - a_ + int(!CARRY);
#pragma unroll
			for (int d = 1; d <= 2; d *= 2) {
				ls[0] += __shfl_xor_sync(~0u, ls[0], d);
				ls[1] += __shfl_xor_sync(~0u, ls[1], d);
			}
		}
		const int request_splits = NS;
		const int row_start = q_start(b);
		const size_t row0 = (size_t)(row_start + t0 + i0) * 16 + h * 8 + j0,
								 row1 = (size_t)(row_start + t0 + i1) * 16 + h * 8 + j1;
		if ((CARRY || request_splits == 1) && TRG) {
			const float inv0 = 1.f / ls[0], inv1 = 1.f / ls[1];
			const u32 ob = base + OBOFF + wg * 8192;
			asm volatile("bar.sync %0, 128;" ::"r"(2 + wg) : "memory");
#pragma unroll
			for (int jj = 0; jj < 8; jj++) {
				asm volatile("st.shared.u32 [%0], %1;" ::"r"(ob + r0 * 128 + ((jj ^ ((r0 >> 1) & 7)) << 4) + 4 * l), "r"(pack_bf16(o[4 * jj] * inv0, o[4 * jj + 1] * inv0)) : "memory");
				asm volatile("st.shared.u32 [%0], %1;" ::"r"(ob + r1 * 128 + ((jj ^ ((r1 >> 1) & 7)) << 4) + 4 * l), "r"(pack_bf16(o[4 * jj + 2] * inv1, o[4 * jj + 3] * inv1)) : "memory");
			}
			asm volatile("bar.sync %0, 128;" ::"r"(2 + wg) : "memory");
			const int q = tid & 127, rw = q >> 1, hf = q & 1, ti = rw >> 3;
			if (t0 + ti < L) {
				uint16_t *dst = out_b + ((size_t)(q_start(b) + t0 + ti) * 16 + h * 8 + (rw & 7)) * 64 + hf * 32;
#pragma unroll
				for (int c = 0; c < 4; c++) {
					const int ch = hf * 4 + c;
					uint4 x;
					asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(ob + rw * 128 + ((ch ^ ((rw >> 1) & 7)) << 4)) : "memory");
					*(uint4 *)(dst + c * 8) = x;
				}
			}
		} else if (request_splits == 1) {
			const float inv0 = 1.f / ls[0], inv1 = 1.f / ls[1];
#pragma unroll
			for (int jj = 0; jj < 8; jj++) {
				const int d = 8 * jj + 2 * l;
				if (in0) *(u32 *)(out_b + row0 * 64 + d) = pack_bf16(o[4 * jj] * inv0, o[4 * jj + 1] * inv0);
				if (in1) *(u32 *)(out_b + row1 * 64 + d) = pack_bf16(o[4 * jj + 2] * inv1, o[4 * jj + 3] * inv1);
			}
		} else {
			const size_t sb = (size_t)sp * (B * L) * 16;
#pragma unroll
			for (int jj = 0; jj < 8; jj++) {
				const int d = 8 * jj + 2 * l;
				if (in0) *(float2 *)(out_f + (sb + row0) * 64 + d) = make_float2(o[4 * jj], o[4 * jj + 1]);
				if (in1) *(float2 *)(out_f + (sb + row1) * 64 + d) = make_float2(o[4 * jj + 2], o[4 * jj + 3]);
			}
			if (l == 0) {
				if (in0) *(float2 *)(ml + (sb + row0) * 2) = make_float2(m0 * a, ls[0]);
				if (in1) *(float2 *)(ml + (sb + row1) * 2) = make_float2(m1 * a, ls[1]);
			}
		}
	}
}
}
DEVI float ex2a(float x) {
	float y;
	asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
	return y;
}
DEVI float divf(float x, float y) {
	float r;
	asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
	return r;
}
DEVI void bf8(const uint4 u, float (&x)[8]) {
	const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
	for (int i = 0; i < 4; i++) {
		x[2 * i] = __uint_as_float(w[i] << 16);
		x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
	}
}
template <int NS>
__global__ __launch_bounds__(1024, 1) void merge_norm(const void *o, const float *ml, const uint16_t *qkv, uint16_t *out,
																											 const float *vs, const int T, const int n) {
	const int tid = threadIdx.x, h = (tid >> 3) & 15, d = (tid & 7) * 8, ta = blockIdx.x * n, te = min(ta + n, T), t1 = ta + (tid >> 7);
	auto gate = [&](const int t) { return *(const uint4 *)(qkv + (size_t)t * 2304 + 1280 + h * 64 + d); };
	uint4 gu = t1 < te ? gate(t1) : make_uint4(0, 0, 0, 0);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	for (int t = t1; t < te; t += 8) {
		if (t != t1) gu = gate(t);
		const size_t r = (size_t)t * 16 + h;
		float x[8], g[8], ss = 0.f;
		if constexpr (NS == 1) {
			bf8(__ldcg((const uint4 *)((const uint16_t *)o + r * 64 + d)), x);
		} else {
			float mx = -INFINITY, den = 0.f;
			float2 stats[NS];
			alignas(16) float v[NS][8];
#pragma unroll
			for (int s = 0; s < NS; s++) {
				const size_t rs = (size_t)s * T * 16 + r;
				stats[s] = __ldcg((const float2 *)(ml + rs * 2));
				mx = fmaxf(mx, stats[s].x);
				*(float4*)v[s] = __ldcg((const float4 *)((const float *)o + rs * 64 + d));
				*(float4*)(v[s] + 4) = __ldcg((const float4 *)((const float *)o + rs * 64 + d + 4));
			}
#pragma unroll
			for (int i = 0; i < 8; i++) x[i] = 0.f;
#pragma unroll
			for (int s = 0; s < NS; s++) {
				const float w = ex2a(stats[s].x - mx);
				den += w * stats[s].y;
#pragma unroll
				for (int i = 0; i < 8; i++) x[i] += w * v[s][i];
			}
#pragma unroll
			for (int i = 0; i < 8; i++) x[i] = divf(x[i], den);
		}
		const float sc = vs ? *vs : 1.f;
#pragma unroll
		for (int i = 0; i < 8; i++) {
			x[i] = __uint_as_float(pfy::pack_bf16(x[i] * sc, 0.f) << 16);
			ss += x[i] * x[i];
		}
#pragma unroll
		for (int k = 1; k < 8; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
		float rr;
		asm("rsqrt.approx.f32 %0, %1;" : "=f"(rr) : "f"(ss / 64.f + 1e-5f));
		bf8(gu, g);
		auto gated = [&](const int i) { return x[i] * rr * divf(1.f, 1.f + ex2a(-g[i] * 1.44269504f)); };
		uint32_t p[4];
#pragma unroll
		for (int i = 0; i < 4; i++) p[i] = pfy::pack_bf16(gated(2 * i), gated(2 * i + 1));
		__stcg((uint4 *)(out + r * 64 + d), make_uint4(p[0], p[1], p[2], p[3]));
	}
}
static decltype(&pfy::walk<2>) walk_fn(const int wgs, const bool ig, const bool tr, const bool carry = false, const bool mix = false) {
	if (mix) return pfy::walk<3, false, false, false, true>;
	if (carry) return wgs == 3 ? pfy::walk<3, false, true, true> : pfy::walk<2, false, true, true>;
	if (!tr) return wgs == 3 ? pfy::walk<3> : pfy::walk<2>;
	if (ig) return wgs == 3 ? pfy::walk<3, true, true> : pfy::walk<2, true, true>;
	return wgs == 3 ? pfy::walk<3, false, true> : pfy::walk<2, false, true>;
}
using TensorRef = const Tensor&;
void pfy_init() {
	cudaFuncSetAttribute(walk_fn(3, false, false, false, true), cudaFuncAttributeMaxDynamicSharedMemorySize, pfy::SMEM_Q);
	for (int w = 2; w <= 3; w++)
		for (int v = 0; v < 3; v++) cudaFuncSetAttribute(walk_fn(w, v == 2, v > 0), cudaFuncAttributeMaxDynamicSharedMemorySize, v ? pfy::SMEM_O : (w == 3 ? pfy::SMEM_Q : pfy::SMEM));
	for (int w = 2; w <= 3; w++) cudaFuncSetAttribute(walk_fn(w, false, true, true), cudaFuncAttributeMaxDynamicSharedMemorySize, pfy::SMEM_O);
	for (int i = 1; i <= 2; i++) cudaFuncSetAttribute((i == 1 ? merge_norm<1> : merge_norm<2>), cudaFuncAttributeMaxDynamicSharedMemorySize, pfy::SMEM_O);
}
void pfy_ng(TensorRef o, TensorRef ml, TensorRef qkv, Tensor out, TensorRef vs, int64_t T, int64_t ns) {
	const int n = (int)((T + 131) / 132);
	launch((ns == 1 ? merge_norm<1> : merge_norm<2>), (unsigned)((T + n - 1) / n), 1024, pfy::SMEM_O, o, ml, qkv, out, ptr_or_null(vs), T, n);
}
void pfy_walk(TensorRef q8, TensorRef kt, Tensor out_b, Tensor out_f, Tensor ml, TensorRef lens, Tensor seq, int64_t L, int64_t B,
							double a, int64_t ctas, int64_t wgs, int64_t win, int64_t ns, TensorRef ksc, int64_t lpt, int64_t dyn, TensorRef kc,
							TensorRef vc, TensorRef pt, int64_t page, Tensor rdy) {
	const bool ig = rdy.numel() > 0, tr = win > 0;
	const long long ts = kt.stride(1), pw = pt.size(1);
	int *sq = seq.data_ptr<int>(), *rp = ig ? rdy.data_ptr<int>() : nullptr;
	if (!ig) {
		launch(pfy::tile_gather, (unsigned)(4 * B * (ts / pfy::TSTR)), 128, 12288, kt, ts, kc, vc, pt, pw, page, lens, L, B, win, seq,
					 lpt ? sq + B : nullptr, dyn ? sq + 2 * B : nullptr);
	}
  launch(walk_fn((int)wgs, ig, tr, tr && !ig && ns == 1 && !lpt && !dyn, !tr && wgs == 3 && L > 528 && L <= 1056), (unsigned)ctas, 128 * wgs + 128,
				 tr ? pfy::SMEM_O : (wgs == 3 ? pfy::SMEM_Q : pfy::SMEM), q8, kt, out_b, out_f, ml, ig ? lens : seq, L, B, ts, a, win, ns,
         ptr_or_null(ksc), lpt, dyn ? sq + 2 * B : nullptr, kc, vc, pt, pw, page, ig ? L : 0, rp, rp ? rp + 1 : nullptr);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
#define BIND(fn) module.def(#fn, torch::wrap_pybind_function(fn), #fn);
	BIND(pfy_init) BIND(pfy_walk) BIND(pfy_ng)
}
'''
IG_MAX_CHUNKS = 132
_IG_BUF = {}
_NO_SCALE = {}
PFY_STEP_US = {2: 0.584,3: 0.835}
PFY_JOB_STEPS = 2
PFY_MERGE_US,PFY_MERGE_TOKEN_US = (0.584,0.00117)
PFY_NS_MAX = 8
_PFY = None
NG_BT2_T = 2048
def _pfy_plan(L,win,keys,nsm=132):
	best = None
	for w in (3,2):
		jobs = 2*(((L+7)//8+w-1)//w)
		tiles = ((min(win+8*w,keys) if win else keys)+127)//128+1
		for ns in range(1,PFY_NS_MAX+1):
			per = -(-tiles//ns)
			if ns>1 and per<2:
				break
			step = (per+PFY_JOB_STEPS)*PFY_STEP_US[w]
			cost = -(-jobs*ns//nsm)*step
			if ns>1:
				cost += PFY_MERGE_US+L*ns*PFY_MERGE_TOKEN_US
			if best is None or cost<best[0]-1e-09:
				best = (cost,w,ns)
	return best[1:]
def _pfy():
	global _PFY
	if _PFY is None:
		_PFY = _build_extension('pfy_','',_LAUNCH_SRC+_PFY_SRC,flags=())
		_PFY.pfy_init()
		_IG_BUF[torch.cuda.current_device()] = torch.zeros((1<<16)+1,dtype=torch.int32,device='cuda')
	return _PFY
def _pfx_attention(q,st,data,qkv,ns,wgs):
	cfg = data['config']
	L,B,win,page = (cfg['q_len'],cfg['batch'],cfg['window'],cfg['page_size'])
	ksc = data['k_scale'].float().reshape(1) if cfg['kv_scale']!=1.0 else None
	m = _pfy()
	dev = q.device
	pages = data['page_table'].shape[1]*page
	T = (min(pages,win+L+127)+127>>7)+3 if win else (pages+127>>7)+2
	k_t = _empty(dev,B,2,T,16384,dtype=torch.uint8)
	lens32 = data['cache_seqlens'].to(torch.int32).contiguous()
	deep = (
		not win and B==1 and L>=4096
		and wgs==3 and ns==2 and pages>=4*L
	)
	dyn = int(not win and (B>1 or 4*L>pages or deep))
	lpt = int(B>1 and (not win))
	seq = _empty(dev,2*B+1,dtype=torch.int32)
	ig = bool(win and B*T<=IG_MAX_CHUNKS)
	ib = _IG_BUF[dev.index if dev.index is not None else torch.cuda.current_device()]
	pt32 = data['page_table'].to(torch.int32).contiguous()
	kc8,vc8 = data['k_cache'].view(torch.uint8),data['v_cache'].view(torch.uint8)
	st['mod'].prep(
		qkv,data['positions'],data['cache_loc'],st['inv_freq'],q,kc8,vc8,data['k_scale'],data['v_scale'],
		int(bool(cfg['rope_theta']))|2*(cfg['kv_scale']!=1.0)
	)
	if ns>1:
		out_f = _empty(dev,ns,B*L,16,64,dtype=torch.float32)
		ml = _empty(dev,ns,B*L,16,2,dtype=torch.float32)
		out_b = out_f
	else:
		out_b = _empty(dev,B*L,16,64)
		out_f = ml = _empty(dev,1,dtype=torch.float32)
	if ksc is None:
		ksc = _NO_SCALE.setdefault(dev,_empty(dev,0,dtype=torch.float32))
	m.pfy_walk(
			q.view(torch.uint8).contiguous(),k_t,out_b,out_f,ml,lens32,seq,L,B,cfg['sm_scale']*cfg['qk_scale_factor']*LOG2E,132,wgs,win,ns,ksc,lpt,dyn,
			kc8,vc8,pt32,page,ib[:2] if ig else seq[:0]
	)
	return out_b if ns==1 else (out_f,ml)
@triton.jit(do_not_specialize=["T"])
def _pfy_ng_kernel(
    o_ptr, ml_ptr, qkv_ptr, out_ptr, T, vs_ptr, NS: tl.constexpr, HAS_VS: tl.constexpr, BT: tl.constexpr,
    PDL: tl.constexpr
):
  r = tl.arange(0, BT * 16)
  t = tl.program_id(0) * BT + r // 16
  h = (r % 16)[:, None]
  j = tl.arange(0, 64)[None, :]
  ok = (t < T)[:, None]
  t2 = t.to(tl.int64)[:, None]
  g = tl.load(qkv_ptr + t2 * 2304 + 1280 + h * 64 + j, mask=ok, other=0.0).to(tl.float32)
  if PDL:
    tl.extra.cuda.gdc_wait()
  if NS == 1:
    o = tl.load(o_ptr + t2 * 1024 + h * 64 + j, mask=ok, other=0.0).to(tl.float32)
  else:
    mx = tl.full((BT * 16, 1), -float('inf'), tl.float32)
    for s in tl.static_range(NS):
      mx = tl.maximum(mx, tl.load(ml_ptr + ((s * T + t2) * 16 + h) * 2, mask=ok, other=0.0))
    acc = tl.zeros((BT * 16, 64), tl.float32)
    den = tl.zeros((BT * 16, 1), tl.float32)
    for s in tl.static_range(NS):
      base = (s * T + t2) * 16 + h
      w = tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", constraints="=f,f",
          args=[tl.load(ml_ptr + base * 2, mask=ok, other=0.0) - mx], dtype=tl.float32, is_pure=True, pack=1)
      den += w * tl.load(ml_ptr + base * 2 + 1, mask=ok, other=1.0)
      acc += w * tl.load(o_ptr + base * 64 + j, mask=ok, other=0.0)
    o = acc / den
  if HAS_VS:
    o = o * tl.load(vs_ptr)
  o = o.to(tl.bfloat16).to(tl.float32)
  rr = tl.rsqrt(tl.sum(o * o, 1) / 64.0 + 1e-05)[:, None]
  y = o * rr * tl.sigmoid(g)
  tl.store(out_ptr + t2 * 1024 + h * 64 + j, y.to(tl.bfloat16), mask=ok)
def _pfy_ng(att,qkv,og,T,ns,vs,v_scale,win=0,plan_rows=None):
	L = T if plan_rows is None else plan_rows
	blk = bool(win and ns==1 and (not vs))
	bt = 2 if blk and L>=NG_BT2_T else 1
	o,ml = att if ns>1 else (att,att)
	if win and ns<3 and 528<L<=1056:
		e = _NO_SCALE.setdefault(og.device,_empty(og.device,0,dtype=torch.float32))
		_pfy().pfy_ng(o,ml,qkv,og,v_scale if vs else e,T,ns)
		return
	_pfy_ng_kernel[(T+bt-1)//bt,](
			o,ml,qkv,og,T,v_scale,NS=ns,HAS_VS=vs,BT=bt,PDL=blk,num_warps=4,
			**dict(launch_pdl=True) if blk else {}
	)
_LAUNCH_SRC = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <array>
#include <unordered_map>
using torch::Tensor;
struct DevicePtr {
	void* p;
	template <class T> operator T*() const { return (T*)p; }
};
static DevicePtr ptr(const Tensor& t) { return {t.data_ptr()}; }
static DevicePtr ptr_or_null(const Tensor& t) { return {t.numel() ? t.data_ptr() : nullptr}; }
template <class T> static T arg(T x) { return x; }
static DevicePtr arg(const Tensor& t) { return ptr(t); }
template <class... Params, class... Args>
static void launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
	cudaLaunchAttribute pdl{cudaLaunchAttributeProgrammaticStreamSerialization};
	pdl.val.programmaticStreamSerializationAllowed = 1;
	cudaLaunchConfig_t config{grid, block, smem, c10::cuda::getCurrentCUDAStream(), &pdl, 1};
	cudaLaunchKernelEx(&config, kernel, ((Params)arg(args))...);
}
#define DEVI __device__ __forceinline__
#define DEFINE_WGMMA_SYNC() \
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); } \
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); } \
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
'''
GLUE = r'''
using namespace okc_moe;
typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
	const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static void weight_maps(CUtensorMap* wmap, CUtensorMap& smap, const Tensor& w) {
	static std::unordered_map<const void*, std::array<CUtensorMap, 4>> cache;
	if (auto hit = cache.find(w.data_ptr()); hit != cache.end()) {
		for (int k = 0; k < 3; ++k) wmap[k] = hit->second[k];
		smap = hit->second[3];
		return;
	}
	static EncodeTiled encode = nullptr;
	if (!encode) {
		void* f = nullptr;
		cudaDriverEntryPointQueryResult q;
		TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) == cudaSuccess && f,
								"cuTensorMapEncodeTiled");
		encode = (EncodeTiled)f;
	}
	TORCH_CHECK(w.numel() % WREC == 0, "weight records");
	const cuuint64_t records = w.numel() / WREC, wdims[3] = {256, 4, records}, wstrides[2] = {2048, WREC};
	const cuuint32_t unit[3] = {1, 1, 1};
	for (int k = 0; k < 3; ++k) {
		const cuuint32_t box[3] = {256, (cuuint32_t)(1 << k), 2};
		TORCH_CHECK(encode(&wmap[k], CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), wdims, wstrides, box, unit,
											 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
											 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "weight map");
	}
	const cuuint64_t sdims[2] = {128, records}, sstrides[1] = {WREC};
	const cuuint32_t sbox[2] = {128, 2};
	TORCH_CHECK(encode(&smap, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, (u8*)w.data_ptr() + 8192, sdims, sstrides, sbox, unit,
										 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
										 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "scale map");
	cache[w.data_ptr()] = {wmap[0], wmap[1], wmap[2], smap};
}
void pr_route(Tensor logits, int lo_col, Tensor bias, Tensor local_start, Tensor ids, Tensor weights, Tensor lid, Tensor pos,
							Tensor counts) {
	int T = logits.size(0);
	launch(pr_route_kernel<false>, (T + PR_RW - 1) / PR_RW, PR_RW * 32, 0, logits, logits.stride(0), lo_col, bias, local_start, ids,
				 weights, lid, pos, counts, nullptr, T);
}
void pr_pack(Tensor logits, Tensor bias, Tensor ids, Tensor packed) {
	const int T = logits.size(0);
	launch(pr_route_kernel<true>, (T + PR_RW - 1) / PR_RW, PR_RW * 32, 0, logits, logits.stride(0), 256, bias,
				 nullptr, ids, nullptr, nullptr, nullptr, nullptr, packed, T);
}
void pr_local(Tensor r, Tensor local_start, Tensor ids, Tensor weights, Tensor lid, Tensor pos, Tensor counts) {
	int T = r.size(0);
	launch(pr_local_kernel, (T + PR_RW - 1) / PR_RW, PR_RW * 32, 0, (const float*)r.data_ptr(), (int)r.stride(0),
				 local_start, ids, weights, lid, pos, counts, T);
}
static void cp_split_assign(Tensor ids, Tensor of, Tensor exp, Tensor ws, Tensor lstart, Tensor lid, Tensor pos, Tensor cnt) {
	const int n = ids.numel();
	int* w = ws.data_ptr<int>();
	launch(cp_split_kernel, 1, 256, 0, exp, w, w + 256, cnt, (int)cnt.numel());
	launch(cp_assign_kernel<false>, (n + 255) / 256, 256, 0, ids, of, w + 256, lstart, lid, pos, cnt, n,
				 nullptr, 0, nullptr, nullptr, nullptr);
}
void cp_route(Tensor ids, Tensor of, Tensor exp, Tensor ws, Tensor lstart, Tensor lid, Tensor pos, Tensor cnt) {
	const int n = ids.numel();
	launch(cp_count_kernel<false>, std::min((n + 255) / 256, 132), 256, 0, ids, ws, n, nullptr, 0);
	cp_split_assign(ids, of, exp, ws, lstart, lid, pos, cnt);
}
static void cp_assign_packed(Tensor packed, Tensor ids, Tensor weights, Tensor of, int* share,
														 Tensor lstart, Tensor lid, Tensor pos, Tensor cnt, bool claim = false) {
	const int n = ids.numel();
	launch(cp_assign_kernel<true>, (n + 255) / 256, 256, 0, nullptr, of, share, lstart, lid, pos, cnt, n,
				 packed, (int)packed.stride(0), ids, weights, claim ? share + CP_N : nullptr);
}
void cp_route_packed(Tensor packed, Tensor ids, Tensor weights, Tensor of, Tensor exp, Tensor ws,
										 Tensor lstart, Tensor lid, Tensor pos, Tensor cnt) {
	const int n = ids.numel();
	launch(cp_count_kernel<true>, std::min((n + 255) / 256, 132), 256, 0,
				 nullptr, ws, n, packed, (int)packed.stride(0));
	int* w = ws.data_ptr<int>();
	launch(cp_split_kernel, 1, 256, 0, exp, w, w + 256, cnt, (int)cnt.numel());
	cp_assign_packed(packed, ids, weights, of, w + 256, lstart, lid, pos, cnt);
}
void cp_route_packed_quota(Tensor packed, Tensor ids, Tensor weights, Tensor of, Tensor exp, Tensor ws, Tensor hist,
										Tensor lstart, Tensor lid, Tensor pos, Tensor cnt, Tensor speed, int64_t claim) {
	const int n = ids.numel();
	int* w = ws.data_ptr<int>();
	const int blocks = std::min((n + 255) / 256, 132);
	launch(cp_quota_count_kernel, blocks, 256, 0, packed, (int)packed.stride(0), of, w, hist, n);
	launch(cp_quota_split_kernel, 1, 256, 0, exp, w, hist, w + 256, cnt, (int)cnt.numel(),
				 speed.numel() ? speed.data_ptr<int>() : nullptr, (int)claim);
	cp_assign_packed(packed, ids, weights, of, w + 256, lstart, lid, pos, cnt, claim != 0);
}
void moe_gather_plan_rd(Tensor rows, Tensor norm_weight, Tensor lid, Tensor pos, Tensor counts, Tensor xt, Tensor rrow,
												Tensor tiles, Tensor ntiles, int fine, Tensor rdst, int nown) {
	int T = rows.size(0);
	bool wide = T >= 2048;
	launch(wide ? moe_gather_kernel<128, false, false, 0, false> : moe_gather_kernel<256, false, false, 0, false>,
				 T, wide ? 128 : 256, 0, rows, rows.stride(0), norm_weight, lid, pos, counts, xt, rrow, tiles,
				 ntiles, fine, (void*)ptr_or_null(rdst), nown, (const long long*)nullptr, 0, (const long long*)nullptr, 0LL, 0);
}
void moe_gather_plan_addr(Tensor rows, Tensor norm_weight, Tensor lid, Tensor pos, Tensor counts, Tensor xt, Tensor rrow,
													Tensor tiles, Tensor ntiles, int fine, Tensor rdst, int nown, Tensor peers) {
	launch(moe_gather_kernel<128, true, false, 0, false>, rows.size(0), 128, 0, rows, rows.stride(0), norm_weight, lid, pos, counts,
				 xt, rrow, tiles, ntiles, fine, (void*)ptr(rdst), nown, (const long long*)ptr(peers), 0, (const long long*)nullptr, 0LL, 0);
}
void moe_gather_pooled_direct(Tensor rows, Tensor norm_weight, Tensor lid, Tensor pos, Tensor counts, Tensor xt,
													Tensor rrow, Tensor tiles, Tensor ntiles, int fine, Tensor rdst, int nown, Tensor peers,
													int lo, int hi, Tensor producers, long long pool_offset, int rank, bool tma) {
	TORCH_CHECK(lo >= 0 && hi > lo && hi <= nown && rows.size(0) == nown * peers.numel(), "pooled band geometry");
	TORCH_CHECK(peers.numel() == 8 && producers.numel() == 8 && rank >= 0 && rank < 8,
							"direct pooled gather requires eight ranks");
	auto kernel = tma ? moe_gather_kernel<128, true, true, 1, true> : moe_gather_kernel<128, true, true, 0, true>;
	launch(kernel, 8 * (hi - lo), 128, tma ? 8192 : 0,
				 rows, rows.stride(0), norm_weight, lid, pos, counts, xt, rrow, tiles, ntiles, fine,
				 (void*)ptr(rdst), nown, (const long long*)ptr(peers), lo, (const long long*)ptr(producers), pool_offset, rank);
}
void moe_gather_plan(Tensor rows, Tensor norm_weight, Tensor lid, Tensor pos, Tensor counts, Tensor xt, Tensor rrow,
										 Tensor tiles, Tensor ntiles, int fine) {
	moe_gather_plan_rd(rows, norm_weight, lid, pos, counts, xt, rrow, tiles, ntiles, fine, torch::empty({0}, rows.options().dtype(torch::kInt32)), 1);
}
static void (*const kFusedKernels[])(FusedArgs) = {moe_fused_persistent<2>, moe_fused_persistent<3>, moe_fused_persistent<4>};
void moe_init(int smem) {
	for (auto kernel : kFusedKernels) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
	cudaFuncSetAttribute(moe_fused_persistent<3, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
void moe_fused(Tensor w13, Tensor w2, Tensor w13c, Tensor w2c, Tensor xt, Tensor inter, Tensor y, Tensor tiles, Tensor ntiles, Tensor gs13, Tensor gs2,
							 int ctas, int smem, Tensor counter, Tensor done, int flags, Tensor g2ctr, Tensor rdst, Tensor peers,
							 Tensor claims, Tensor won) {
	int fine = flags >> 8 & 7;
	FusedArgs args{{nullptr, ptr(w13), ptr(xt), ptr(tiles), ptr(ntiles), ptr(gs13), ptr(inter), 64, ptr(counter), 16, 64},
								 {fine == 2 && g2ctr.numel() ? (int*)ptr(g2ctr) + 1 : nullptr, ptr(w2), ptr(inter), ptr(tiles), ptr(ntiles),
									ptr(gs2), ptr(y), 32, ptr(counter), 16, 64},
								 ptr(done), flags, ptr_or_null(rdst), ptr_or_null(peers), ptr_or_null(claims), ptr_or_null(won)};
	weight_maps(args.g1.wmap, args.g1.smap, w13);
	weight_maps(args.g2.wmap, args.g2.smap, w2);
	if (w13c.numel()) weight_maps(args.g1.cmap, args.g1.csmap, w13c), weight_maps(args.g2.cmap, args.g2.csmap, w2c);
	const bool resolved = fine == 3 && rdst.numel() && rdst.scalar_type() == torch::kInt64;
	const auto kernel = resolved ? moe_fused_persistent<3, true> : kFusedKernels[fine - 2];
	launch(kernel, ctas, MOE_FUSED_THREADS, smem, args);
}
void prep(Tensor qkv, Tensor pos, Tensor loc, Tensor inv_freq, Tensor q8, Tensor k_cache, Tensor v_cache, Tensor k_scale,
					Tensor v_scale, int flags) {
	PrepArgs args{ptr(qkv), ptr(pos), ptr(loc), ptr(inv_freq), ptr(q8), ptr(k_cache), ptr(v_cache), ptr(k_scale), ptr(v_scale),
								flags | (pos.element_size() > 4) * 4 | (loc.element_size() > 4) * 8, (int)qkv.size(0)};
	if (args.rows >= 1024)
		launch(prep_kernel<2>, (args.rows + 1) / 2, 256, 0, args);
	else
		launch(prep_kernel<1>, args.rows, 128, 0, args);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#define BIND(fn) m.def(#fn, &fn);
	BIND(pr_route) BIND(pr_pack) BIND(pr_local) BIND(prep) BIND(moe_gather_plan) BIND(moe_gather_plan_rd) BIND(moe_gather_plan_addr) BIND(moe_gather_pooled_direct) BIND(cp_route) BIND(cp_route_packed) BIND(cp_route_packed_quota) BIND(moe_init) BIND(moe_fused)
}
'''
_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
template <class T> using Input = const T* __restrict__;
DEVI void pdl_enter() {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
}
#define UNROLL _Pragma("unroll")
#define ASM_MEM(CODE, ...) asm volatile(CODE :: __VA_ARGS__ : "memory")
namespace okc_moe {
using QueuePtr = volatile long long*;
using FlagPtr = volatile int*;
constexpr int KS = 64;
constexpr int WBLK = 4608; constexpr int WREC = 9216;
DEVI u32 smem_u32(const void* p) { return static_cast<u32>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(u32 bar, u32 count) {
	ASM_MEM("mbarrier.init.shared.b64 [%0], %1;", "r"(bar), "r"(count));
}
DEVI bf162 u32_bf162(u32 v) { return *(bf162*)&v; }
DEVI float4 bf4(uint2 v) {
	const float2 lo = __bfloat1622float2(u32_bf162(v.x));
	const float2 hi = __bfloat1622float2(u32_bf162(v.y));
	return make_float4(lo.x, lo.y, hi.x, hi.y);
}
DEVI float4 g4(const bf16* g) { return bf4(__ldg(reinterpret_cast<const uint2*>(g))); }
DEVI float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI float4 g1p4(const bf16* g) {
	const float4 value = g4(g);
	return make_float4(bfr(1.f + value.x), bfr(1.f + value.y), bfr(1.f + value.z), bfr(1.f + value.w));
}
DEVI void mbar_wait(u32 bar, u32 parity) {
	ASM_MEM("{\n.reg .pred P1;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n@!P1 bra WAIT_%=;\n}\n", "r"(bar), "r"(parity));
}
DEVI void mbar_arrive(u32 bar) {
	u64 s; (void)s;
	asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(s) : "r"(bar) : "memory");
}
DEVI void mbar_expect_tx(u32 bar, u32 bytes) {
	ASM_MEM("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;", "r"(bar), "r"(bytes));
}
DEVI void slot_proxy_fence() { ASM_MEM("fence.proxy.async.shared::cta;"); }
DEVI void bulk_g2s_ef(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
	ASM_MEM("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;", "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol));
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
	ASM_MEM("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];", "r"(dst), "l"(src), "r"(bytes), "r"(bar));
}
DEVI void tma3(u32 dst, const CUtensorMap* map, int c1, int c2, u32 bar) {
	ASM_MEM("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];",
					"r"(dst), "l"(map), "r"(0), "r"(c1), "r"(c2), "r"(bar));
}
DEVI void tma2(u32 dst, const CUtensorMap* map, int c1, u32 bar) {
	ASM_MEM("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];",
					"r"(dst), "l"(map), "r"(0), "r"(c1), "r"(bar));
}
DEVI void bulk_s2g(void* dst, u32 src, u32 bytes) {
	ASM_MEM("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;", "l"(dst), "r"(src), "r"(bytes));
}
DEFINE_WGMMA_SYNC()
DEVI void named_bar_sync(int id, int n) { ASM_MEM("bar.sync %0, %1;", "r"(id), "r"(n)); }
DEVI u64 desc_sw128(u32 saddr) {
	u64 d = (saddr & 0x3FFFF) >> 4;
	return d | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
#define F4(k) "+f"(d[k]),"+f"(d[k+1]),"+f"(d[k+2]),"+f"(d[k+3])
#define F8(k) F4(k),F4(k+4)
#define O16 F8(0),F8(8)
#define O32 O16,F8(16),F8(24)
#define O48 O32,F8(32),F8(40)
#define O64 O48,F8(48),F8(56)
#define O80 O64,F8(64),F8(72)
#define O96 O80,F8(80),F8(88)
#define O104 O96,F8(96)
#define O112 O104,F8(104)
#define O128 O112,F8(112),F8(120)
#define R4 "%0,%1,%2,%3"
#define R8 R4 ",%4,%5,%6,%7"
#define R16 R8 ",%8,%9,%10,%11,%12,%13,%14,%15"
#define R32 R16 ",%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31"
#define R48 R32 ",%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47"
#define R64 R48 ",%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63"
#define R80 R64 ",%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79"
#define R96 R80 ",%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95"
#define R104 R96 ",%96,%97,%98,%99,%100,%101,%102,%103"
#define R112 R104 ",%104,%105,%106,%107,%108,%109,%110,%111"
#define R128 R112 ",%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127"
#define R20 R16 ",%16,%17,%18,%19"
#define R24 R20 ",%20,%21,%22,%23"
#define R36 R32 ",%32,%33,%34,%35"
#define R40 R36 ",%36,%37,%38,%39"
#define R68 R64 ",%64,%65,%66,%67"
#define R72 R68 ",%68,%69,%70,%71"
#define O24 O16,F8(16)
#define O40 O32,F8(32)
#define O72 O64,F8(64)
template <int N> DEVI void wgmma_rs(float (&d)[128], const u32 (&a)[4], u64 desc);
#define WGMMA_RS(N, R, A, D, ...) \
	template <> DEVI void wgmma_rs<N>(float (&d)[128], const u32 (&a)[4], u64 desc) { \
		asm volatile( \
			"wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" R "}, {" A "}, %" #D ", 1, 1, 1, 0;\n" \
			: __VA_ARGS__ : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc)); }
WGMMA_RS(8, R4, "%4,%5,%6,%7", 8, F4(0))
WGMMA_RS(16, R8, "%8,%9,%10,%11", 12, F8(0))
WGMMA_RS(32, R16, "%16,%17,%18,%19", 20, O16)
WGMMA_RS(96, R48, "%48,%49,%50,%51", 52, O48)
WGMMA_RS(208, R104, "%104,%105,%106,%107", 108, O104)
WGMMA_RS(224, R112, "%112,%113,%114,%115", 116, O112)
WGMMA_RS(64, R32, "%32,%33,%34,%35", 36, O32)
WGMMA_RS(128, R64, "%64,%65,%66,%67", 68, O64)
WGMMA_RS(256, R128, "%128,%129,%130,%131", 132, O128)
WGMMA_RS(160, R80, "%80,%81,%82,%83", 84, O80)
WGMMA_RS(192, R96, "%96,%97,%98,%99", 100, O96)
WGMMA_RS(48, R24, "%24,%25,%26,%27", 28, O24)
WGMMA_RS(80, R40, "%40,%41,%42,%43", 44, O40)
WGMMA_RS(144, R72, "%72,%73,%74,%75", 76, O72)
#undef WGMMA_RS
template <int N, int OFF> DEVI void wgmma_rs_at(float (&d)[128], const u32 (&a)[4], u64 desc) {
	wgmma_rs<N>(*reinterpret_cast<float (*)[128]>(&d[OFF]), a, desc);
}
DEVI u32 bf162_u32(bf162 v) { return *(u32*)&v; }
DEVI u32 bf16x2(float lo, float hi) { return bf162_u32(__floats2bfloat162_rn(lo, hi)); }
DEVI void mma16816(float* c, const u32 (&a)[4], u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI uint32_t swiglu2(float g0, float g1, float u0, float u1, float cs) {
	uint32_t gp, up;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(gp) : "f"(g1 * cs), "f"(g0 * cs));
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(up) : "f"(u1 * cs), "f"(u0 * cs));
	g0 = __uint_as_float(gp << 16); g1 = __uint_as_float(gp & 0xffff0000u);
	u0 = __uint_as_float(up << 16); u1 = __uint_as_float(up & 0xffff0000u);
	const float y0 = __fdividef(g0, 1.f + __expf(-g0)) * u0;
	const float y1 = __fdividef(g1, 1.f + __expf(-g1)) * u1;
	uint32_t out;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(y1), "f"(y0));
	return out;
}
DEVI void ldsm_x4(u32 (&r)[4], u32 addr) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
							 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI void stsm_x1(u32 a, u32 r0) {
	ASM_MEM("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};", "r"(a), "r"(r0));
}
DEVI void stsm_x2(u32 a, u32 r0, u32 r1) {
	ASM_MEM("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};", "r"(a), "r"(r0), "r"(r1));
}
DEVI void stsm_x4(u32 a, const u32 (&r)[4]) {
	ASM_MEM("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};", "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]));
}
#ifndef MOE_FAST_SCALE
#define MOE_FAST_SCALE 1
#endif
DEVI u32 scale_pair_sel(u32 w, int hi, u32 m16 = 16u) {
#if MOE_FAST_SCALE
	return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
#else
	const u32 s2 = (w >> (16 * hi)) & 0xFFFF;
	u32 h2;
	asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}\n" : "=r"(h2) : "r"(s2));
	u32 r = ((h2 >> 3) & 0x0FFF0FFFu) + 0x73807380u;
	if ((s2 & 0x7Fu) == 0) r &= 0xFFFF0000u;
	if ((s2 & 0x7F00u) == 0) r &= 0x0000FFFFu;
	return r;
#endif
}
DEVI u32 opaque_zero() { u32 z; asm volatile("mov.u32 %0, 0;" : "=r"(z)); return z; }
DEVI void convert8(u32 q, u32 sb, u32 (&a)[4], u32 m16 = 16u, u32 m64 = 64u) {
	const bf162 s = u32_bf162(sb), slo = __low2bfloat162(s), shi = __high2bfloat162(s);
	constexpr u32 M = 0x81C081C0u;
	const u32 r0 = q & M; const u32 r1 = __funnelshift_l(q, q, 10) & M;
	const u32 r2 = __funnelshift_l(q, q, 13) & M;
	const u32 r3 = ((q << 2) & 0x00400040u) | ((q << 7) & 0x01800180u) | ((q << 12) & 0x80008000u);
	a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
	a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
	a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
	a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}
#define DECODE_WEIGHT(WORDS, SCALE, HALF, DEST) \
	const u32 q = j == 0 ? (WORDS).x : j == 1 ? (WORDS).y : j == 2 ? (WORDS).z : (WORDS).w; \
	convert8(q, scale_pair_sel((SCALE), (HALF), m16), DEST, m16, m64)
struct Args {
	int* g2ctr;
	const u8 *wrep, *xt;
	const int4* tiles;
	const int* ntiles;
	const float* gscale;
	u8* out;
	int NT;
	int* counter;
	u32 mul16, mul64;
	CUtensorMap wmap[3], smap, cmap[3], csmap;
};
constexpr int SLOT = 43008, NSLOT = 4;
static_assert(256 * 128 + 4096 + 2048 <= SLOT, "WGS N256 stage");
static_assert(2 * (128 * 128 + 4096) + 2048 <= SLOT, "WGS N128 stage");
static_assert(4 * (32 * 128 + 4096) + 2048 <= SLOT, "WGS N32 stage");
DEVI constexpr int kps_for(int n) { return n >= 160 ? 1 : (n <= 32 ? 4 : 2); }
DEVI int acquire_cta(uint32_t address) {
	int value;
	asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
	return value;
}
DEVI void release_cta(const volatile void* address, int value) {
	ASM_MEM("st.release.cta.shared.b32 [%0], %1;", "r"(smem_u32((const void*)address)), "r"(value));
}
DEVI void enqueue_out(QueuePtr pubq, void* dst, int* done, int kind, int amount, int row0 = 0, int nreal = 0) {
	FlagPtr cnt = (FlagPtr)pubq - 3;
	const int n = *cnt;
	QueuePtr e = pubq + 4 * (n & 7);
	e[0] = (long long)dst;
	e[1] = (long long)done;
	FlagPtr ei = (FlagPtr)e;
	ei[4] = kind; ei[5] = amount; ei[6] = row0; ei[7] = nreal;
	*cnt = n + 1;
	release_cta(pubq - 2, n + 1);
}
DEVI void wait_staging_free(QueuePtr pubq) {
	const int n = *((FlagPtr)pubq - 3);
	const u32 a = smem_u32((const void*)((FlagPtr)pubq - 2));
	for (int f;;) {
		f = acquire_cta(a);
		if (f >= n) break;
	}
}
struct FusedArgs {
	Args g1, g2;
	int* done;
	int flags;
	const int* rdst;
	const long long* peers;
	const long long* claims;
	int* won;
};
template <bool RESOLVED>
DEVI void ystore(const FusedArgs& fa, u8* dst, uint4 v) {
	const size_t off = (size_t)(dst - (u8*)fa.g2.out);
	if constexpr (RESOLVED) {
		const auto base = __ldg((const unsigned long long*)fa.rdst + (off >> 13));
		if (base) *(uint4*)(base + (off & 8191)) = v;
	} else {
		if (!fa.peers) { *(uint4*)dst = v; return; }
		const int d = __ldg(fa.rdst + (off >> 13));
		if (d < 0) return;
		*(uint4*)((u8*)__ldg(fa.peers + (d >> 24)) + ((size_t)(d & 0xffffff) << 13) + (off & 8191)) = v;
	}
}
#define MOE_FUSED_THREADS 384
#ifndef COPY_SLOTS
#define COPY_SLOTS 4
#endif
template <int N, int FINE, int NMW, bool RESOLVED>
DEVI void consumer_item(const Args& p, u8* ring, u8* stg, u32 bars, int& slot, u32& ph,
												int e, int row0, int ntile, bool GATED, int* done, QueuePtr pubq, int nreal,
												const FusedArgs& fa, u32 ibar, FlagPtr iring, const int4* iti, int& ik, u32& iph) {
	constexpr bool X3 = FINE >= 3, ROLL = FINE == 2;
	constexpr int IMADN = ROLL ? 32 : 64;
	const u32 zz_ = N <= IMADN ? opaque_zero() : 0u;
	const u32 m16 = N <= IMADN ? p.mul16 : 16u + zz_;
	const u32 m64 = N <= IMADN ? p.mul64 : 64u + zz_;
	constexpr int KPS = kps_for(N);
	constexpr int XB = N * 128;
	const int ctid = threadIdx.x - 128, wg = ctid >> 7, w = (ctid >> 5) & 3, lane = ctid & 31, g = lane >> 2;
	constexpr bool GROUP4 = N <= 128 && N != 96 && (N == 32 || NMW == N);
	constexpr int NACC = GROUP4 ? (N <= 32 ? 4 : 2) : 1;
	float acc[128], acc2[128], acc3[128], acc4[128];
#define ZERO_ACC(ACC, COUNT) \
	UNROLL for (int i = 0; i < (COUNT); ++i) ACC[i] = 0.f
	ZERO_ACC(acc, NMW / 2);
	ZERO_ACC(acc2, NACC > 1 ? NMW / 2 : 0);
	ZERO_ACC(acc3, NACC > 2 ? NMW / 2 : 0);
	ZERO_ACC(acc4, NACC > 3 ? NMW / 2 : 0);
#undef ZERO_ACC
	constexpr bool SPLIT = N == 256 && NMW == N && KPS == 1 && FINE >= 3;
	constexpr int TD = SPLIT ? 1 : 0, HA = N / 2;
	const Args* pp = &p;
	int cprev = -1;
	for (bool cont = false;; cont = true) {
	const Args& p = *pp;
	int ts[SPLIT ? TD : 1];
	constexpr bool HM = N == 32 && KPS == 4;
	const int nblk = HM ? min(4, max(1, (nreal + 7) >> 3)) : 4;
	const bool hmrun = HM && nblk <= 1 && (!ROLL || NMW == 8);
	u32 afrag[GROUP4 ? 4 : 2][4];
	int prev = cprev;
	const int woff = wg * (KPS * 2048) + w * 512 + lane * 16, soff = KPS * 4096 + wg * 1024 + w * 256 + lane * 8;
	mbar_wait(bars + 8 * slot, ph);
	uint4 nwq = *(const uint4*)(ring + slot * SLOT + KPS * XB + woff);
	uint2 nsc = *(const uint2*)(ring + slot * SLOT + KPS * XB + soff);
#define LOAD_SPLIT_SLOT(FRAGMENT) \
	u8* st = ring + slot * SLOT; \
	mbar_wait(bars + 8 * slot, ph); \
	const uint4 wq = *(const uint4*)(st + XB + woff); \
	const uint2 sc = *(const uint2*)(st + XB + soff); \
	UNROLL \
	for (int j = 0; j < 4; ++j) { \
		DECODE_WEIGHT(wq, j < 2 ? sc.x : sc.y, j & 1, FRAGMENT[j]); \
	}
	if (hmrun) {
		for (int it = 0; it < KS / KPS; ++it) {
			u8* st = ring + slot * SLOT;
			if (it > 0) mbar_wait(bars + 8 * slot, ph);
			const u8* wb = st + KPS * XB + wg * (KPS * 2048) + w * 2048;
			const u8* sb_ = st + KPS * XB + KPS * 4096 + wg * 1024;
			uint4 hq[4];
			uint2 hs[4];
UNROLL
			for (int r = 0; r < 4; ++r) {
				hq[r] = *(const uint4*)(wb + (r * 32 + lane) * 16);
				hs[r] = *(const uint2*)(sb_ + r * 256 + lane * 8);
			}
			const u32 xbase = smem_u32(st + w * XB);
UNROLL
			for (int j = 0; j < 4; ++j) {
				u32 ha[4][4];
UNROLL
				for (int r = 0; r < 4; ++r) {
					DECODE_WEIGHT(hq[r], j < 2 ? hs[r].x : hs[r].y, j & 1, ha[r]);
				}
UNROLL
				for (int q2 = 0; q2 < 2; ++q2) {
					if (2 * q2 < nblk) {
						const int mrow = 8 * (2 * q2 + (lane >> 4)) + (lane & 7);
						const int chunk = (2 * j + ((lane >> 3) & 1)) ^ (lane & 7);
						u32 bfr[4];
						ldsm_x4(bfr, xbase + mrow * 128 + (chunk << 4));
UNROLL
						for (int r = 0; r < 4; ++r) {
							float* ca = r == 0 ? acc : r == 1 ? acc2 : r == 2 ? acc3 : acc4;
							mma16816(ca + 8 * q2, ha[r], bfr[0], bfr[1]);
							if (2 * q2 + 1 < nblk) mma16816(ca + 8 * q2 + 4, ha[r], bfr[2], bfr[3]);
						}
					}
				}
			}
			mbar_arrive(bars + 8 * NSLOT + 8 * slot);
			if (++slot == NSLOT) { slot = 0; ph ^= 1; }
		}
	} else {
	for (int it = cont ? 1 : 0; it < KS / KPS - TD; ++it) {
		u8* st = ring + slot * SLOT;
		const u8* wbase = st + KPS * XB + woff;
		const u8* sbase = st + KPS * XB + soff;
		const u64 dbase = desc_sw128(smem_u32(st));
		if (it > 0) {
			mbar_wait(bars + 8 * slot, ph);
			nwq = *(const uint4*)(wbase);
			nsc = *(const uint2*)(sbase);
		}
UNROLL
		for (int kk = 0; kk < KPS; ++kk) {
			const uint4 wq = nwq;
			const uint2 sc = nsc;
			if (kk + 1 < KPS) {
				nwq = *(const uint4*)(wbase + (kk + 1) * 2048);
				nsc = *(const uint2*)(sbase);
			}
			const u64 desc = dbase + (u64)((kk * XB) >> 4);
			if constexpr (GROUP4) {
UNROLL
				for (int pr = 0; pr < 2; ++pr) {
UNROLL
					for (int u = 0; u < 2; ++u) {
						const int j = 2 * pr + u;
						DECODE_WEIGHT(wq, pr == 0 ? sc.x : sc.y, u, afrag[2 * pr + u]);
					}
					wg_fence();
UNROLL
					for (int u = 0; u < 2; ++u) {
						const int j = 2 * pr + u;
						wgmma_rs<NMW>(NACC > 2 ? ((kk & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
																 : ((NACC > 1 && (kk & 1)) ? acc2 : acc),
												afrag[2 * pr + u], desc + 2 * j);
					}
					wg_commit();
					wg_wait<1>();
					if (kk == 0 && pr == 0 && prev >= 0) { mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
				}
			} else {
UNROLL
				for (int j = 0; j < 4; ++j) {
					const u32 q = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
					const u32 sw = j < 2 ? sc.x : sc.y;
					convert8(q, scale_pair_sel(sw, j & 1, m16), afrag[j & 1], m16, m64);
					wg_fence();
					if constexpr (SPLIT) {
						wgmma_rs<HA>(acc, afrag[j & 1], desc + 2 * j);
						wgmma_rs_at<N - HA, HA / 2>(acc, afrag[j & 1], desc + 2 * j + HA * 8);
					} else wgmma_rs<NMW>(acc, afrag[j & 1], desc + 2 * j);
					wg_commit();
					wg_wait<1>();
					if (kk == 0 && j == 0 && prev >= 0) { mbar_arrive(bars + 8 * NSLOT + 8 * prev); }
				}
			}
		}
		prev = slot;
		if (++slot == NSLOT) { slot = 0; ph ^= 1; }
	}
	if constexpr (SPLIT) {
		u32 fr[TD][4][4];
		u64 td[TD];
UNROLL
		for (int d = 0; d < TD; ++d) {
			LOAD_SPLIT_SLOT(fr[d]);
			ts[d] = slot;
			td[d] = desc_sw128(smem_u32(st));
			wg_fence();
UNROLL
			for (int j = 0; j < 4; ++j) wgmma_rs<HA>(acc, fr[d][j], td[d] + 2 * j);
			wg_commit();
			if (++slot == NSLOT) { slot = 0; ph ^= 1; }
		}
UNROLL
		for (int d = 0; d < TD; ++d)
UNROLL
			for (int j = 0; j < 4; ++j) wgmma_rs_at<N - HA, HA / 2>(acc, fr[d][j], td[d] + 2 * j + HA * 8);
		wg_commit();
		wg_wait<1>();
	} else wg_wait<0>();
	mbar_arrive(bars + 8 * NSLOT + 8 * prev);
	}
	bool nx = false;
	int npk = 0;
	int4 nti = make_int4(0, 0, 0, 0);
	u32 nf[4][4];
	u64 nd = 0;
	auto mid = [&]() {
		if constexpr (SPLIT) {
			mbar_wait(ibar + 8 * ik, iph);
			npk = iring[ik];
			nti = iti[ik];
			nx = npk >= 0 && nti.z == 256 && (!(npk & 1) || !GATED);
			if (nx) {
				mbar_arrive(ibar + 16 + 8 * ik);
				ik ^= 1;
				if (ik == 0) iph ^= 1;
				LOAD_SPLIT_SLOT(nf);
				nd = desc_sw128(smem_u32(st));
UNROLL
				for (int i = 0; i < HA / 2; ++i) acc[i] = 0.f;
				wg_fence();
UNROLL
				for (int j = 0; j < 4; ++j) wgmma_rs<HA>(acc, nf[j], nd + 2 * j);
				wg_commit();
				wg_wait<1>();
			} else wg_wait<0>();
UNROLL
			for (int d = 0; d < TD; ++d) mbar_arrive(bars + 8 * NSLOT + 8 * ts[d]);
		}
	};
	if (hmrun) {
	} else if constexpr (NACC > 3) {
UNROLL
		for (int i = 0; i < NMW / 2; ++i) acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
	} else if constexpr (NACC > 1) {
UNROLL
		for (int i = 0; i < NMW / 2; ++i) acc[i] += acc2[i];
	}
	const float cs = p.gscale[e & 63] * 128.f;
	if (ctid == 0) wait_staging_free(pubq);
	named_bar_sync(1, 256);
	if (hmrun) {
		constexpr int HMRED = NMW < 16 ? 4 : 8;
		float* red = (float*)stg;
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			if (h == 1 && nblk <= 2) break;
			if (h) named_bar_sync(1, 256);
#pragma unroll
			for (int r = 0; r < 4; ++r) {
				const float* ca = r == 0 ? acc : r == 1 ? acc2 : r == 2 ? acc3 : acc4;
#pragma unroll
				for (int i = 0; i < HMRED; ++i) red[(((wg * 4 + r) * 4 + w) * 8 + i) * 32 + lane] = ca[8 * h + i];
			}
			named_bar_sync(1, 256);
#pragma unroll
			for (int i = 0; i < HMRED; ++i) {
				float s = 0.f;
#pragma unroll
				for (int kq = 0; kq < 4; ++kq) s += red[(((wg * 4 + w) * 4 + kq) * 8 + i) * 32 + lane];
				acc[8 * h + i] = s;
			}
		}
		named_bar_sync(1, 256);
	}
	if (GATED) {
		const int q = wg * 4 + w;
#define GATE32(J4, OFF) do { \
			u32 r[4]; \
			_Pragma("unroll") for (int u = 0; u < 4; ++u) { \
				const int jj = 4 * (OFF) + u; \
				r[u] = swiglu2(acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3], cs); \
			} \
			const int rr = lane & 7, tokr = 8 * (4 * (J4) + (lane >> 3)) + rr; \
			stsm_x4(smem_u32(stg + tokr * 128 + ((q ^ rr) << 4)), r); \
		} while (0)
		if constexpr (X3 && N == 32) {
			if (hmrun) {
				const u32 r = swiglu2(acc[0], acc[1], acc[2], acc[3], cs);
				const int tok = lane & 7;
				stsm_x1(smem_u32(stg + tok * 128 + ((q ^ tok) << 4)), r);
				for (int off = ctid * 16; off < 24 * 128; off += 256 * 16) *(uint4*)(stg + 8 * 128 + off) = make_uint4(0, 0, 0, 0);
			} else {
#pragma unroll
				for (int j4 = 0; j4 < N / 32; ++j4) GATE32(j4, j4);
			}
		} else if constexpr (NMW < 32) {
			u32 r[2];
#pragma unroll
			for (int u = 0; u < NMW / 8; ++u) r[u] = swiglu2(acc[4 * u], acc[4 * u + 1], acc[4 * u + 2], acc[4 * u + 3], cs);
			const int tok = lane & (NMW - 1);
			const u32 addr = smem_u32(stg + tok * 128 + ((q ^ (tok & 7)) << 4));
			if constexpr (NMW == 8) stsm_x1(addr, r[0]);
			else stsm_x2(addr, r[0], r[1]);
			for (int off = ctid * 16; off < (N - NMW) * 128; off += 256 * 16) *(uint4*)(stg + NMW * 128 + off) = make_uint4(0, 0, 0, 0);
		} else {
			if constexpr (ROLL && N >= 160 && !SPLIT) {
#pragma unroll 1
				for (int c = 0; c < NMW / 64; ++c) {
#pragma unroll
					for (int j4l = 0; j4l < 2; ++j4l) GATE32(2 * c + j4l, j4l);
#pragma unroll
					for (int i = 0; i < NMW / 2 - 32; ++i) acc[i] = acc[i + 32];
				}
				if constexpr (NMW % 64 >= 32) GATE32(NMW / 32 - 1, 0);
			} else {
#pragma unroll
				for (int j4 = 0; j4 < NMW / 32; ++j4) {
					if (j4 == HA / 32) mid();
					GATE32(j4, j4);
				}
			}
			constexpr int T0 = NMW / 32 * 32, A0 = ROLL && N >= 160 ? NMW % 64 / 32 * 16 : T0 / 2, T8 = NMW % 32 >= 16 ? 16 : 0;
			if constexpr (NMW % 32 >= 16) {
				u32 r[2];
#pragma unroll
				for (int u = 0; u < 2; ++u) {
					const int jj = A0 / 4 + u;
					r[u] = swiglu2(acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3], cs);
				}
				const int rr = lane & 7, tokr = T0 + (lane & 15);
				stsm_x2(smem_u32(stg + tokr * 128 + ((q ^ rr) << 4)), r[0], r[1]);
			}
			if constexpr (NMW % 16 == 8) {
				constexpr int a = A0 + T8 / 2;
				const int rr = lane & 7;
				stsm_x1(smem_u32(stg + (T0 + T8 + rr) * 128 + ((q ^ rr) << 4)), swiglu2(acc[a], acc[a + 1], acc[a + 2], acc[a + 3], cs));
			}
		}
#undef GATE32
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		named_bar_sync(1, 256);
		if (ctid == 0) enqueue_out(pubq, p.out + (size_t)row0 * 8192 + (size_t)ntile * N * 128, done, 0, N * 128);
	} else {
		auto gemm2_half = [&]<int half, int NJ>() {
			if (half) named_bar_sync(1, 256);
			if constexpr (NJ >= 2) {
UNROLL
				for (int j2 = 0; j2 < NJ / 2; ++j2) {
					u32 r[4];
UNROLL
					for (int u = 0; u < 2; ++u) {
						const int ai = 4 * (2 * j2 + u + half * 16);
						r[2 * u] = bf16x2(acc[ai] * cs, acc[ai + 1] * cs);
						r[2 * u + 1] = bf16x2(acc[ai + 2] * cs, acc[ai + 3] * cs);
					}
					const int m = lane >> 3, rr = lane & 7, tl = 8 * ((FINE == 2 ? 0 : 2 * j2) + (m >> 1)) + rr;
					stsm_x4(smem_u32(stg + tl * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2) + (FINE == 2 ? j2 * 16 * 272 : 0), r);
				}
			}
			if constexpr (NJ & 1) {
				constexpr int ai = 4 * (NJ - 1 + half * 16);
				const u32 r0 = bf16x2(acc[ai] * cs, acc[ai + 1] * cs);
				const u32 r1 = bf16x2(acc[ai + 2] * cs, acc[ai + 3] * cs);
				const int rr = lane & 7, m = lane >> 3;
				stsm_x2(smem_u32(stg + (8 * (NJ - 1) + rr) * 272 + ((wg * 4 + w) * 16 + 8 * (m & 1)) * 2), r0, r1);
			}
			constexpr int ntok = 8 * NJ;
			named_bar_sync(1, 256);
			if (half == (N > 128 ? 1 : 0)) {
				if (ctid == 0)
					enqueue_out(pubq, p.out + ((size_t)(row0 + half * 128) * 4096 + ntile * 128) * 2,
											p.g2ctr ? p.g2ctr + (row0 >> 5) : done, 1, ntok, row0, p.g2ctr ? (N >> 5) : nreal);
			} else {
				for (int i = ctid; i < ntok * 16; i += 256)
					ystore<RESOLVED>(fa, p.out + ((size_t)(row0 + half * 128 + (i >> 4)) * 4096 + ntile * 128) * 2 + (i & 15) * 16,
								 *(const uint4*)(stg + (i >> 4) * 272 + (i & 15) * 16));
			}
		};
		if constexpr (X3 && N == 32) {
			if (hmrun) gemm2_half.template operator()<0, 1>();
			else gemm2_half.template operator()<0, NMW / 8>();
		} else gemm2_half.template operator()<0, (N > 128 ? 16 : NMW / 8)>();
		mid();
		if constexpr (N > 128) gemm2_half.template operator()<1, (NMW - 128) / 8>();
	}
	if constexpr (SPLIT) {
		if (nx) {
UNROLL
			for (int i = HA / 2; i < N / 2; ++i) acc[i] = 0.f;
			wg_fence();
UNROLL
			for (int j = 0; j < 4; ++j) wgmma_rs_at<N - HA, HA / 2>(acc, nf[j], nd + 2 * j + HA * 8);
			wg_commit();
			cprev = slot;
			if (++slot == NSLOT) { slot = 0; ph ^= 1; }
			GATED = !(npk & 1);
			pp = GATED ? &fa.g1 : &fa.g2;
			ntile = npk >> 1 & 63; e = nti.x; row0 = nti.y; nreal = nti.w;
			done = GATED ? fa.done + (npk >> 7) : nullptr;
			continue;
		}
		wg_wait<0>();
	}
	break;
	}
}
template <int FINE, bool RESOLVED = false>
__global__ void __launch_bounds__(MOE_FUSED_THREADS, 1) moe_fused_persistent(const __grid_constant__ FusedArgs fa) {
	pdl_enter();
	if (fa.g2.g2ctr != nullptr && blockIdx.x == 0 && threadIdx.x == 0)
		ASM_MEM("st.release.gpu.global.b32 [%0], %1;", "l"(fa.g2.g2ctr - 1), "r"(1));
	extern __shared__ __align__(1024) u8 smem_raw[];
	const u32 raw = smem_u32(smem_raw);
	const u32 pad = ((raw + 1023) & ~1023u) - raw;
	u8* base = smem_raw + pad;
	const u32 bars = smem_u32(base);
	const u32 ibar = bars + 16 * NSLOT;
	FlagPtr iring = (FlagPtr)(base + 512);
	int4* iti = (int4*)(base + 768);
	u8* ring = base + 1024;
	u8* stg = ring + NSLOT * SLOT;
	QueuePtr pubq = (QueuePtr)(base + 256);
	if (threadIdx.x == 0) {
		*(FlagPtr)(base + 240) = 0;
		*(FlagPtr)(base + 244) = 0;
		*(FlagPtr)(base + 248) = 0;
		for (int s = 0; s < NSLOT; ++s) {
			mbar_init(bars + 8 * s, 1);
			mbar_init(bars + 8 * NSLOT + 8 * s, 8 * 32);
		}
		for (int k = 0; k < 2; ++k) {
			mbar_init(ibar + 8 * k, 1);
			mbar_init(ibar + 16 + 8 * k, 256);
		}
		ASM_MEM("fence.mbarrier_init.release.cluster;");
	}
	__syncthreads();
	const int nt = *fa.g1.ntiles, ntr = fa.won ? fa.g1.ntiles[1] : nt;
	const int n1 = ntr * fa.g1.NT, n2 = n1 + ntr * fa.g2.NT, n3 = n2 + (nt - ntr) * fa.g1.NT;
	const int nitems = n3 + (nt - ntr) * fa.g2.NT;
	int slot = 0;
	u32 ph = 0;
	if (threadIdx.x < 128) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
		if (threadIdx.x == 0) {
			int k = 0;
			u32 iph = 0;
			while (true) {
				mbar_wait(ibar + 16 + 8 * k, iph ^ 1);
				const int item = atomicAdd(fa.g1.counter, 1);
				const bool second = (item >= n1 && item < n2) || item >= n3;
				const Args& p = second ? fa.g2 : fa.g1;
				const int it2 = item < n1 ? item : item < n2 ? item - n1 : item < n3 ? item - n2 : item - n3;
				const int tile = it2 / p.NT + (item >= n2 ? ntr : 0), ntile = it2 % p.NT;
				if (item >= n2 && item < nitems) {
					int* w = fa.won + tile - ntr;
					int v;
					if (!second && ntile == 0) {
						const int c = (p.tiles[tile].x >> 8) - 1;
						v = atomicAdd_system((int*)fa.claims[c / COPY_SLOTS] + c, 1) & 1 ? 2 : 1;
						ASM_MEM("st.release.gpu.global.b32 [%0], %1;", "l"(w), "r"(v));
						if (v == 1) atomicAdd(fa.won + 63, 1);
					} else {
						while (true) {
							asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(w) : "memory");
							if (v) break;
							__nanosleep(32);
						}
					}
					if (v == 2) continue;
				}
				int4 ti = make_int4(0, 0, 0, 0);
				if (item < nitems) iti[k] = ti = p.tiles[tile];
				iring[k] = item < nitems ? tile << 7 | ntile << 1 | second : -1;
				mbar_arrive(ibar + 8 * k);
				if (item >= nitems) break;
				const int e = ti.x & 63, row0 = ti.y, n = ti.z;
				if (second) {
					const int need = fa.g1.NT;
					int v;
					while (true) {
						asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
						if (v >= need) break;
						__nanosleep(64);
					}
					ASM_MEM("fence.proxy.async.global;");
				}
				const int kps = kps_for(n);
				const u32 xb = n * 128;
				const bool cpy = e >= 32;
				const int rec0 = ((e & 31) * (p.NT >> 1) + (ntile >> 1)) * 64 + (ntile & 1) * 2;
				const u8* xsrc = p.xt + (size_t)row0 * 8192;
				for (int it = 0; it < KS / kps; ++it) {
					mbar_wait(bars + 8 * NSLOT + 8 * slot, ph ^ 1);
					slot_proxy_fence();
					const u32 full = bars + 8 * slot;
					const bool lx = !(fa.flags & 1) || it < NSLOT, lw = !(fa.flags & 2) || it < NSLOT;
					mbar_expect_tx(full, (lx ? kps * xb : 0) + (lw ? kps * 4096 + 2048 : 0) + (!lx && !lw ? 16 : 0));
					const u32 dst = smem_u32(ring + slot * SLOT);
					if (lx) bulk_g2s(dst, xsrc + (size_t)it * kps * xb, kps * xb, full);
					if (lw) {
						const int ks0 = it * kps, rec = rec0 + (ks0 >> 2) * 4;
						tma3(dst + kps * xb, &(cpy ? p.cmap : p.wmap)[kps == 1 ? 0 : kps == 2 ? 1 : 2], ks0 & 3, rec, full);
						tma2(dst + kps * xb + kps * 4096, cpy ? &p.csmap : &p.smap, rec, full);
					}
					if (!lx && !lw) bulk_g2s(dst, xsrc, 16, full);
					if (++slot == NSLOT) { slot = 0; ph ^= 1; }
				}
				k ^= 1;
				if (k == 0) iph ^= 1;
			}
		} else if (threadIdx.x >= 32 && threadIdx.x < 64) {
			const int lane = threadIdx.x - 32;
			const u32 stg_s = smem_u32(stg);
			int seen = 0;
			while (true) {
				int r = acquire_cta(smem_u32(base + 240));
				r = __shfl_sync(0xffffffffu, r, 0);
				const int avail = r < 0 ? -r - 1 : r;
				while (seen < avail) {
					QueuePtr e = pubq + 4 * (seen & 7);
					u8* dst = (u8*)(e[0]);
					int* d = (int*)(e[1]);
					const int kind = ((FlagPtr)e)[4], amount = ((FlagPtr)e)[5];
					if (kind == 0) {
						if (lane == 0) {
							bulk_s2g(dst, stg_s, amount);
							ASM_MEM("cp.async.bulk.commit_group;");
							ASM_MEM("cp.async.bulk.wait_group.read 0;");
						}
					} else {
						for (int i = lane; i < amount * 16; i += 32) {
							const int tl = i >> 4, c = i & 15;
							ystore<RESOLVED>(fa, dst + (size_t)tl * 8192 + c * 16, *(const uint4*)(stg + tl * 272 + c * 16));
						}
					}
					__syncwarp();
					release_cta(base + 248, seen + 1);
					if (lane == 0) {
						if (d) {
							if (kind == 0) {
								ASM_MEM("cp.async.bulk.wait_group 0;");
								ASM_MEM("fence.proxy.async.global;");
							}
							ASM_MEM("fence.acq_rel.gpu;");
							const int nb = kind == 1 ? ((FlagPtr)e)[7] : 1;
							for (int j = 0; j < nb; ++j) atomicAdd(d + j, 1);
						}
					}
					++seen;
				}
				if (r < 0) break;
				__nanosleep(64);
			}
			ASM_MEM("cp.async.bulk.wait_group 0;");
		}
	} else {
		asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
		int k = 0;
		u32 iph = 0;
		QueuePtr pq = pubq;
		while (true) {
			mbar_wait(ibar + 8 * k, iph);
			const int pk = iring[k];
			const int4 ti = iti[k];
			mbar_arrive(ibar + 16 + 8 * k);
			if (pk < 0) {
				if (threadIdx.x == 128) {
					const int pubn = *(FlagPtr)(base + 244);
					release_cta(base + 240, -(pubn + 1));
				}
				break;
			}
			k ^= 1;
			if (k == 0) iph ^= 1;
			const bool first = !(pk & 1);
			const Args& p = first ? fa.g1 : fa.g2;
			const int tile = pk >> 7, ntile = pk >> 1 & 63;
			int* dn = first ? fa.done + tile : nullptr;
#define ITEM(N, W) consumer_item<N, FINE, W, RESOLVED>(p, ring, stg, bars, slot, ph, ti.x, ti.y, ntile, first, dn, pq, ti.w, fa, ibar, iring, iti, k, iph)
			const int d8 = (ti.z - ti.w) >> 3;
			if constexpr (FINE == 4) if (ti.z == 208) { ITEM(208, 208); continue; }
#define TRIMMED_CASE(N, W) \
	case N: if (FINE != 2 || d8 < 2) ITEM(N, N); else ITEM(N, W); break
			switch (ti.z) {
				case 32:
					if constexpr (FINE == 2) { if (ti.w <= 8) ITEM(32, 8); else if (ti.w <= 16) ITEM(32, 16); else ITEM(32, 32); }
					else ITEM(32, 32);
					break;
				TRIMMED_CASE(64, 48);
				TRIMMED_CASE(96, 80);
				case 128: ITEM(128, 128); break;
				case 224: ITEM(224, 224); break;
				TRIMMED_CASE(160, 144);
				case 192: ITEM(192, 192); break;
				default: ITEM(256, 256); break;
			}
#undef TRIMMED_CASE
#undef ITEM
		}
	}
}
#undef DECODE_WEIGHT
#undef LOAD_SPLIT_SLOT
struct ExpertTiles {
	int full, r, na;
	DEVI ExpertTiles(int count, int fine) : full(count >> 8), r(count & 255), na(fine == 4 && r > 192 && r <= 208 ? 208 : (r + 31) & ~31) {}
	DEVI int rows() const { return full * 256 + na; }
};
template <bool NO_UNROLL = false>
DEVI int plan_warp(int4* __restrict__ tiles, int e, const ExpertTiles& x, int r0, int base) {
UNROLL
	for (int k = 0; k < 8; ++k) {
		const int w = 256 - 32 * k;
		const bool a = x.na == w || (k == 1 && x.na == 208);
		const int n = (k ? 0 : x.full) + a;
		int v = n;
UNROLL
		for (int o = 1; o < 32; o <<= 1) {
			const int u = __shfl_up_sync(0xffffffffu, v, o);
			if ((e & 31) >= o) v += u;
		}
		int4* t = tiles + base + v - n;
		if (k == 0) {
			if constexpr (NO_UNROLL) {
#pragma unroll 1
				for (int i = 0; i < x.full; ++i) *t++ = make_int4(e, r0 + 256 * i, 256, 256);
			} else {
				for (int i = 0; i < x.full; ++i) *t++ = make_int4(e, r0 + 256 * i, 256, 256);
			}
		}
		if (a) *t = make_int4(e, r0 + 256 * x.full, x.na, x.r);
		base += __shfl_sync(0xffffffffu, v, 31);
	}
	return base;
}
template <int NW> DEVI float block_sum(float v, float* red, int tid) {
UNROLL
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	if ((tid & 31) == 0) red[tid >> 5] = v;
	__syncthreads();
	float t = 0.f;
UNROLL
	for (int i = 0; i < NW; ++i) t += red[i];
	return t;
}
DEVI int expert_row_start(int tid, const ExpertTiles& x) {
	int s = x.rows();
UNROLL
	for (int o = 1; o < 32; o <<= 1) {
		const int u = __shfl_up_sync(0xffffffffu, s, o);
		if (tid >= o) s += u;
	}
	return s - x.rows();
}
struct SlotPlan {
	ExpertTiles x, c, xq, cq;
	int r0, rc, rq, rcq;
	DEVI SlotPlan(Input<int> counts, int e, int fine, bool plan, int4* tiles, int* ntiles, bool claim = false)
			: x(counts[e], fine), c(e < COPY_SLOTS ? counts[32 + e] : 0, fine),
				xq(claim ? counts[32 + COPY_SLOTS + e] : 0, fine), cq(claim && e < COPY_SLOTS ? counts[64 + COPY_SLOTS + e] : 0, fine) {
		r0 = expert_row_start(e, x);
		rc = __shfl_sync(0xffffffffu, r0 + x.rows(), 31) + expert_row_start(e, c);
		rq = __shfl_sync(0xffffffffu, rc + c.rows(), 31) + expert_row_start(e, xq);
		rcq = __shfl_sync(0xffffffffu, rq + xq.rows(), 31) + expert_row_start(e, cq);
		if (plan) {
			const int b = plan_warp<true>(tiles, e, x, r0, 0);
			int n = plan_warp<true>(tiles, 32 + e, c, rc, b);
			const int m = n;
			if (claim) {
				const unsigned lt = (1u << e) - 1, hq = __ballot_sync(0xffffffffu, xq.rows() > 0), hc = __ballot_sync(0xffffffffu, cq.rows() > 0);
				if (xq.rows()) tiles[n + __popc(hq & lt)] = make_int4(e | counts[2 * (32 + COPY_SLOTS) + e] << 8, rq, xq.full ? 256 : xq.na, xq.full ? 256 : xq.r);
				n += __popc(hq);
				if (cq.rows()) tiles[n + __popc(hc & lt)] = make_int4((32 + e) | counts[2 * (32 + COPY_SLOTS) + 32 + e] << 8, rcq, cq.full ? 256 : cq.na, cq.full ? 256 : cq.r);
				n += __popc(hc);
			}
			if (e == 0) *ntiles = n, ntiles[1] = m;
		}
	}
};
#define GATHER_PARAMETERS \
	Input<void> src, int ps, Input<bf16> gw, Input<int> lid, Input<int> pos, Input<int> counts, \
	u8* __restrict__ xt, int* __restrict__ rrow, int4* __restrict__ tiles, int* __restrict__ ntiles, int fine, \
	void* __restrict__ rdst, int nown, const long long* __restrict__ peers, int band_start, \
	const long long* __restrict__ producers, long long pool_offset, int rank
template <int GT, bool RESOLVED, bool BANDED, bool TMA, bool DIRECT>
__global__ void __launch_bounds__(GT, 1)
moe_gather_kernel(GATHER_PARAMETERS) {
	pdl_enter();
	const int owner = DIRECT ? (blockIdx.x + rank) & 7 : blockIdx.y;
	const int row = band_start + (DIRECT ? blockIdx.x >> 3 : blockIdx.x);
	const int tok = BANDED ? owner * nown + row : blockIdx.x;
	const int tid = threadIdx.x;
	constexpr int NCH = 512 / GT;
	__shared__ float red[GT / 32];
	__shared__ int off_s[32 + COPY_SLOTS], offq_s[32 + COPY_SLOTS], mn[8], mlr[8];
	const bool claim = fine & 16;
	fine &= 15;
	__shared__ long long mrow[8];
	extern __shared__ __align__(128) u8 pooled_row[];
	__shared__ __align__(8) u64 pooled_ready;
	uint4 v[NCH];
	auto load_row = [&]() {
		const void* slab = DIRECT ? (const void*)(__ldg(producers + owner) + pool_offset) : src;
		const u32* row_source = (const u32*)slab + (size_t)tok * 2048;
		if constexpr (TMA) {
			const u32 bar = smem_u32(&pooled_ready);
			if (tid == 0) {
				mbar_init(bar, 1);
				asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
				mbar_expect_tx(bar, 8192);
				bulk_g2s(smem_u32(pooled_row), row_source, 8192, bar);
				mbar_wait(bar, 0);
			}
			__syncthreads();
			row_source = (const u32*)pooled_row;
		}
		const int G = tid & 31;
		const u32* xs = row_source + (tid >> 5) * 128 + 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
UNROLL
		for (int i = 0; i < NCH; ++i) {
			const u32* x = xs + GT * 4 * i;
			v[i] = make_uint4(x[0], x[32], x[64], x[96]);
		}
	};
	auto norm_row = [&]() {
		float ss = 0.f;
UNROLL
		for (int i = 0; i < NCH; ++i) {
			const bf162* h = (const bf162*)&v[i];
UNROLL
			for (int u = 0; u < 4; ++u) {
				const float2 a = __bfloat1622float2(h[u]);
				ss += a.x * a.x;
				ss += a.y * a.y;
			}
		}
		const float rr = rsqrtf(block_sum<GT / 32>(ss, red, tid) / 4096.f + 1e-5f);
UNROLL
		for (int i = 0; i < NCH; ++i) {
			u32* w = (u32*)&v[i];
UNROLL
			for (int u = 0; u < 2; ++u) {
				const float4 g = g4(gw + 8 * (tid + GT * i) + 4 * u);
				const float2 x0 = __bfloat1622float2(u32_bf162(w[2 * u])), x1 = __bfloat1622float2(u32_bf162(w[2 * u + 1]));
				w[2 * u] = bf16x2(x0.x * rr * g.x, x0.y * rr * g.y);
				w[2 * u + 1] = bf16x2(x1.x * rr * g.z, x1.y * rr * g.w);
			}
		}
	};
	if (tid < 32) {
		const SlotPlan sp(counts, tid, fine, tok == 0, tiles, ntiles, claim);
		off_s[tid] = sp.r0;
		offq_s[tid] = sp.rq;
		if (tid < COPY_SLOTS) off_s[32 + tid] = sp.rc, offq_s[32 + tid] = sp.rcq;
		if (rdst && tok == 0) {
			__syncwarp();
			const int nt = *(volatile int*)ntiles;
			for (int q = 0; q < nt; ++q) {
				const volatile int* tq = (const volatile int*)(tiles + q);
				const int row0 = tq[1], n = tq[2], nreal = tq[3];
				for (int r = nreal + tid; r < n; r += 32) {
					if constexpr (RESOLVED) ((unsigned long long*)rdst)[row0 + r] = 0;
					else ((int*)rdst)[row0 + r] = -1;
				}
			}
		}
	}
	__syncwarp();
	if (tid < 8) {
		const int l = lid[tok * 8 + tid];
		if (l < 0) {
			rrow[tok * 8 + tid] = -1;
			mn[tid] = 0;
		} else {
			const int p = pos[tok * 8 + tid], tl = p >> 8, q = l >= 64;
			const ExpertTiles x(counts[q ? l - 64 + 32 + COPY_SLOTS : l], fine);
			const int row0 = (q ? offq_s[l - 64] : off_s[l]) + 256 * tl, lr = p & 255, n = tl < x.full ? 256 : x.na;
			rrow[tok * 8 + tid] = row0 + lr;
			if (rdst) {
				const int owner = tok / nown, slot = (tok % nown) * 8 + tid;
				if constexpr (RESOLVED) ((unsigned long long*)rdst)[row0 + lr] = __ldg(peers + owner) + (size_t)slot * 8192;
				else ((int*)rdst)[row0 + lr] = owner << 24 | slot;
			}
			mrow[tid] = (long long)row0 * 8192 + lr * 128;
			mn[tid] = n;
			mlr[tid] = lr;
		}
	}
	__syncthreads();
	if ((mn[0] | mn[1] | mn[2] | mn[3] | mn[4] | mn[5] | mn[6] | mn[7]) == 0) return;
	load_row();
	norm_row();
UNROLL
	for (int k = 0; k < 8; ++k) {
		const int n = mn[k];
		if (n == 0) continue;
		u8* row = xt + mrow[k] + (size_t)(tid >> 3) * n * 128 + (((tid & 7) ^ (mlr[k] & 7)) << 4);
UNROLL
		for (int i = 0; i < NCH; ++i) *(uint4*)(row + (size_t)(GT / 8 * i) * n * 128) = v[i];
	}
}
#undef GATHER_PARAMETERS
#undef UNROLL
#undef ASM_MEM
DEVI u32 qk_e4m3x2(float lo, float hi) {
	uint16_t r;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
	return r;
}
DEVI uint2 qk_pack8(const float (&x)[8]) {
	return make_uint2(qk_e4m3x2(x[0], x[1]) | (qk_e4m3x2(x[2], x[3]) << 16), qk_e4m3x2(x[4], x[5]) | (qk_e4m3x2(x[6], x[7]) << 16));
}
DEVI void qk_load8(const bf16* p, float (&x)[8]) {
	const uint4 v = *reinterpret_cast<const uint4*>(p);
	const bf162* h = reinterpret_cast<const bf162*>(&v);
#pragma unroll
	for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(h[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
}
DEVI void qk_norm_rope8(float (&x)[8], const float* cs, const float* sn, int d0, bool rope) {
	float ss = 0.f;
#pragma unroll
	for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
#pragma unroll
	for (int k = 1; k < 8; k <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
	const float r = rsqrtf(ss / 64.f + 1e-5f);
#pragma unroll
	for (int i = 0; i < 8; ++i) x[i] *= r;
	if (rope) {
#pragma unroll
		for (int j = 0; j < 4; ++j) {
			const float c = cs[d0 / 2 + j], s = sn[d0 / 2 + j];
			const float e = x[2 * j], o = x[2 * j + 1];
			x[2 * j] = e * c - o * s;
			x[2 * j + 1] = o * c + e * s;
		}
	}
}
struct PrepArgs {
	const bf16* qkv; const void* pos; const void* loc; const float* invf; u8* q8; u8* kc; u8* vc;
	const float* ksc; const float* vsc; int fl; int rows;
};
template <int ROWS>
__global__ void __launch_bounds__(128 * ROWS, 16 / ROWS) prep_kernel(const PrepArgs a) {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int slot = threadIdx.x >> 7;
	const int tid = threadIdx.x & 127;
	__shared__ float cos_rows[ROWS][32], sin_rows[ROWS][32];
	float* s_cos = cos_rows[slot];
	float* s_sin = sin_rows[slot];
	const int t = blockIdx.x * ROWS + slot;
	const bool live = t < a.rows;
	const bool rope = a.fl & 1;
	if (rope) {
		if (live && tid < 32) {
			const float pf = a.fl & 4 ? (float)((const long long*)a.pos)[t] : (float)((const int*)a.pos)[t];
			const float ang = __fmul_rn(pf, a.invf[tid]);
			double sd, cd;
			sincos((double)ang, &sd, &cd);
			s_cos[tid] = (float)cd;
			s_sin[tid] = (float)sd;
		}
		__syncthreads();
	}
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (!live) return;
	const bf16* row = a.qkv + (size_t)t * 2304;
	const int d0 = (tid & 7) * 8;
	float x[8], y[8];
	qk_load8(row + (tid >> 3) * 64 + d0, x);
	if (tid < 32) qk_load8(row + (tid < 16 ? 1024 + (tid >> 3) * 64 + d0 : 1152 + (tid - 16) * 8), y);
	qk_norm_rope8(x, s_cos, s_sin, d0, rope);
	*reinterpret_cast<uint2*>(a.q8 + (size_t)t * 1024 + (tid >> 3) * 64 + d0) = qk_pack8(x);
	if (tid < 32) {
		float z[8];
#pragma unroll
		for (int i = 0; i < 8; ++i) z[i] = y[i];
		qk_norm_rope8(z, s_cos, s_sin, d0, rope);
		if (tid < 16)
#pragma unroll
			for (int i = 0; i < 8; ++i) y[i] = z[i];
		if (a.fl & 2) {
			const float sc = tid < 16 ? *a.ksc : *a.vsc;
#pragma unroll
			for (int i = 0; i < 8; ++i) y[i] = __fdiv_rn(y[i], sc);
		}
		const long long lrow = a.fl & 8 ? ((const long long*)a.loc)[t] : (long long)((const int*)a.loc)[t];
		*reinterpret_cast<uint2*>(tid < 16 ? a.kc + lrow * 128 + (tid >> 3) * 64 + d0 : a.vc + lrow * 128 + (tid - 16) * 8) = qk_pack8(y);
	}
}
}
namespace okc_moe {
#define PR_RW 4
constexpr int CP_MIN_SHARE = 256;
constexpr int CP_N = 8 * COPY_SLOTS;
template <bool Packed>
__global__ void __launch_bounds__(256) cp_count_kernel(Input<int> ids, int* __restrict__ tot, int n,
		const float* packed, int stride) {
	__shared__ int s[256];
	s[threadIdx.x] = 0;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	__syncthreads();
	for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
		int expert;
		if constexpr (Packed) {
			const auto off = (size_t)(i >> 3) * stride + (i & 7);
			expert = __float_as_int(packed[off]);
		} else {
			expert = ids[i];
		}
		atomicAdd(&s[expert], 1);
	}
	__syncthreads();
	if (s[threadIdx.x]) atomicAdd(&tot[threadIdx.x], s[threadIdx.x]);
}
constexpr int CP_BINS = 64, CP_PITCH = CP_BINS + 1;
constexpr int CP_QUOTA_ROUNDS = 8;
__global__ void __launch_bounds__(256)
cp_quota_count_kernel(const float* packed, int stride, Input<int> of, int* __restrict__ tot,
											int* __restrict__ hist, int n) {
	__shared__ int rows[256 + CP_N * CP_BINS];
	for (int i = threadIdx.x; i < 256 + CP_N * CP_BINS; i += 256) rows[i] = 0;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	__syncthreads();
	for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
		const size_t off = (size_t)(i >> 3) * stride + (i & 7);
		const int e = __float_as_int(packed[off]), c = of[e];
		const unsigned bucket = (unsigned)i * 2654435761u >> 26;
		const int j = c < 0 ? e : 256 + c * CP_BINS + bucket;
		atomicAdd(rows + j, 1);
	}
	__syncthreads();
	if (rows[threadIdx.x]) atomicAdd(tot + threadIdx.x, rows[threadIdx.x]);
	for (int i = threadIdx.x; i < CP_N * CP_BINS; i += 256)
		if (rows[256 + i]) atomicAdd(hist + i, rows[256 + i]);
}
DEVI int cp_tile_rows(int n) { return (n + 31) & ~31; }
DEVI int cp_prefix_sum(int n, int lane) {
	for (int off = 1; off < 32; off *= 2) {
		const int val = __shfl_up_sync(0xffffffff, n, off);
		if (lane >= off) n += val;
	}
	return n;
}
DEVI int cp_weighted_rows(int rows, int weight) { return (rows * weight) >> 6; }
__global__ void __launch_bounds__(256)
cp_quota_split_kernel(Input<int> exp, int* __restrict__ tot, int* __restrict__ hist,
											int* __restrict__ share, int* __restrict__ cnt, int ncnt, Input<int> speed, int claim) {
	__shared__ int cuts[CP_N][CP_PITCH];
	__shared__ int rows[8], cost[8], weight[8], expected[CP_N], order[CP_N], choice[CP_N], other[CP_N];
	__shared__ unsigned long long best;
	const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (t < ncnt) cnt[t] = 0;
	if (t < 8) weight[t] = speed ? speed[t] : 1024;
	for (int c = warp; c < CP_N; c += 8) {
		const int i = c * CP_BINS + lane;
		const int left = hist[i], right = hist[i + 32];
		hist[i] = hist[i + 32] = 0;
		const int a = cp_prefix_sum(left, lane), b = cp_prefix_sum(right, lane);
		const int first = __shfl_sync(0xffffffff, a, 31);
		cuts[c][lane + 1] = a;
		cuts[c][lane + 33] = first + b;
		if (lane == 0) cuts[c][0] = 0;
		if (lane == 31) tot[exp[c]] = first + b;
	}
	__syncthreads();
	const int my_rows = tot[t];
	const int full = __reduce_add_sync(0xffffffff, my_rows);
	if (lane == 0) rows[warp] = full;
	tot[t] = 0;
	if (t < CP_N) {
		const int n = cuts[t][CP_BINS];
		int index = 0;
		for (int c = 0; c < CP_N; ++c)
			index += cuts[c][CP_BINS] > n || (cuts[c][CP_BINS] == n && c < t);
		order[index] = t;
	}
	__syncthreads();
	if (t == 0) {
		for (int k = 0; k < CP_N; ++k) {
			const int c = order[k], home = exp[c] >> 5, copy = c / COPY_SLOTS;
			const int wh = weight[home], wc = weight[copy];
			const int balance = (rows[home] * wh - rows[copy] * wc) / (wh + wc);
			int n = min(max(balance, 0), cuts[c][CP_BINS]);
			if (n < CP_MIN_SHARE) n = 0;
			rows[home] -= n;
			rows[copy] += n;
			expected[c] = n;
		}
	}
	const int padded = __reduce_add_sync(0xffffffff, cp_tile_rows(my_rows));
	if (lane == 0) cost[warp] = padded;
	__syncthreads();
	const int copy = t / 8, part = t % 8;
	const int home_rank = exp[copy] >> 5, copy_rank = copy / COPY_SLOTS;
	const int n = cuts[copy][CP_BINS];
	int closest = (1 << 29);
	for (int b = part; b <= CP_BINS; b += 8) {
		const int moved = cuts[copy][b];
		if (b == 0 || moved >= CP_MIN_SHARE)
			closest = min(closest, abs(moved - expected[copy]) * 128 + b);
	}
	for (int off = 4; off; off >>= 1)
		closest = min(closest, __shfl_xor_sync(0xffffffff, closest, off, 8));
	if (part == 0) {
		const int b = closest % 128, move = cuts[copy][b];
		choice[copy] = b;
		atomicAdd(cost + home_rank, cp_tile_rows(n - move) - cp_tile_rows(n));
		atomicAdd(cost + copy_rank, cp_tile_rows(move));
	}
	__syncthreads();
	constexpr unsigned long long NoMove = ~0ull;
	for (int round = 0; round < CP_QUOTA_ROUNDS; ++round) {
		if (part == 0) {
			int peak = 0;
			for (int rank = 0; rank < 8; ++rank)
				if (rank != home_rank && rank != copy_rank) peak = max(peak, cp_weighted_rows(cost[rank], weight[rank]));
			other[copy] = peak;
		}
		if (t == 0) best = NoMove;
		__syncthreads();
		const int old = cuts[copy][choice[copy]];
		const int wh = weight[home_rank], wc = weight[copy_rank];
		const int before = max(cp_weighted_rows(cost[home_rank], wh), cp_weighted_rows(cost[copy_rank], wc));
		const int home = cost[home_rank] - cp_tile_rows(n - old), target = cost[copy_rank] - cp_tile_rows(old);
		unsigned long long key = NoMove;
		for (int b = part; b <= CP_BINS; b += 8) {
			const int moved = cuts[copy][b];
			if (b != 0 && moved < CP_MIN_SHARE) continue;
			const int after = max(cp_weighted_rows(home + cp_tile_rows(n - moved), wh),
														cp_weighted_rows(target + cp_tile_rows(moved), wc));
			if (after < before) {
				const unsigned peak = max(after, other[copy]), gain = before - after;
				const auto option = (static_cast<unsigned long long>(peak) << 32)
														| (static_cast<unsigned long long>(0xfffff - gain) << 12)
														| (copy * 128 + b);
				key = min(key, option);
			}
		}
		for (int off = 16; off; off >>= 1)
			key = min(key, __shfl_xor_sync(0xffffffff, key, off));
		if (lane == 0) atomicMin(&best, key);
		__syncthreads();
		const auto winner = best;
		__syncthreads();
		if (winner == NoMove) break;
		if (t == 0) {
			const int c = (winner & 4095) / 128, b = winner % 128;
			const int all = cuts[c][CP_BINS], before = cuts[c][choice[c]], after = cuts[c][b];
			cost[exp[c] >> 5] += cp_tile_rows(all - after) - cp_tile_rows(all - before);
			cost[c / COPY_SLOTS] += cp_tile_rows(after) - cp_tile_rows(before);
			choice[c] = b;
		}
		__syncthreads();
	}
	if (t < CP_N) {
		int lo = choice[t], hi = lo;
		for (int side = 0; claim && (lo > 0 || hi < CP_BINS); side ^= 1) {
			const bool left = (side && lo > 0) || hi == CP_BINS;
			const int l2 = left ? lo - 1 : lo, h2 = left ? hi : hi + 1;
			if (cuts[t][h2] - cuts[t][l2] > 256) break;
			lo = l2, hi = h2;
		}
		share[t] = choice[t] * (65536 / CP_BINS);
		if (claim) share[CP_N + t] = lo * (65536 / CP_BINS), share[2 * CP_N + t] = hi * (65536 / CP_BINS);
	}
}
__global__ void __launch_bounds__(256) cp_split_kernel(Input<int> exp, int* __restrict__ tot, int* __restrict__ share,
																												int* __restrict__ cnt, int ncnt) {
	__shared__ int load[8], ct[CP_N], ex[CP_N], order[CP_N];
	const int t = threadIdx.x;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (t < ncnt) cnt[t] = 0;
	int v = tot[t];
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	if ((t & 31) == 0) load[t >> 5] = v;
	if (t < CP_N) ex[t] = exp[t], ct[t] = tot[exp[t]];
	__syncthreads();
	tot[t] = 0;
	if (t < CP_N) {
		int k = 0;
		for (int j = 0; j < CP_N; ++j) k += ct[j] > ct[t] || (ct[j] == ct[t] && j < t);
		order[k] = t;
	}
	__syncthreads();
	if (t == 0)
		for (int k = 0; k < CP_N; ++k) {
			const int c = order[k], o = ex[c] >> 5, g = c / COPY_SLOTS;
			int x = min(max((load[o] - load[g]) / 2, 0), ct[c]);
			if (x < CP_MIN_SHARE) x = 0;
			load[o] -= x;
			load[g] += x;
			share[c] = ct[c] ? (int)(((long long)x << 16) / ct[c]) : 0;
		}
}
template <bool Packed>
__global__ void __launch_bounds__(256) cp_assign_kernel(Input<int> ids, Input<int> of, Input<int> share,
																												 Input<int> lstart, int* __restrict__ lid, int* __restrict__ pos,
																												 int* __restrict__ cnt, int n, const float* packed, int stride,
																												 int* __restrict__ ids_out, float* __restrict__ weights,
																												 Input<int> qlo) {
	constexpr int NS = 32 + COPY_SLOTS;
	__shared__ int s_c[2 * NS], s_b[2 * NS];
	const int i = blockIdx.x * 256 + threadIdx.x, t = threadIdx.x;
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (t < 2 * NS) s_c[t] = 0;
	__syncthreads();
	int l = -1, lp = 0, sl = 0;
	if (i < n) {
		int e;
		if constexpr (Packed) {
			const size_t off = (size_t)(i >> 3) * stride + (i & 7);
			e = __float_as_int(packed[off]);
			ids_out[i] = e;
			weights[i] = packed[off + 8];
		} else {
			e = ids[i];
		}
		const int c = of[e];
		const int h = (int)((unsigned)i * 2654435761u >> 16), me = *lstart >> 5;
		if (qlo && c >= 0 && h >= qlo[c] && h < qlo[CP_N + c]) {
			l = c / COPY_SLOTS == me ? 32 + c % COPY_SLOTS : e >> 5 == me ? e & 31 : -1;
			if (l >= 0) cnt[2 * NS + l] = c + 1, sl = NS + l, l += 64;
		} else {
			const bool cp = c >= 0 && h < share[c];
			l = (cp ? c / COPY_SLOTS : e >> 5) == me ? (cp ? 32 + c % COPY_SLOTS : e & 31) : -1;
			sl = l;
		}
		lid[i] = l;
		if (l >= 0) lp = atomicAdd(&s_c[sl], 1);
	}
	__syncthreads();
	if (t < 2 * NS) s_b[t] = s_c[t] ? atomicAdd(&cnt[t], s_c[t]) : 0;
	__syncthreads();
	if (l >= 0) pos[i] = s_b[sl] + lp;
}
template <bool PackOnly>
__global__ void __launch_bounds__(PR_RW * 32) pr_route_kernel(const float* __restrict__ logits, int ls, int lo,
																														const float* __restrict__ bias, const int* __restrict__ lstart,
																														int* __restrict__ ids, float* __restrict__ wout, int* __restrict__ lid,
																														int* __restrict__ pos, int* __restrict__ cnt, float* __restrict__ packed, int T) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	__shared__ int s_cnt[32], s_base[32];
	const int t = blockIdx.x * PR_RW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
	if constexpr (!PackOnly) {
		if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
		__syncthreads();
	}
	int e_mine = 0, loc = 0, lpos = 0;
	bool local = false;
	float w_mine = 0.f;
	if (t < T) {
		const float* lg = logits + (size_t)t * ls;
		float sv[8], bv[8];
		int ex[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const int e = lane + 32 * j;
			const float x = (lo ? lg[e] + lg[lo + e] : lg[e]) * 0.1767766952966369f;
			sv[j] = 1.f / (1.f + expf(-x));
			bv[j] = sv[j] + bias[e];
			ex[j] = e;
		}
#pragma unroll
		for (int pass = 0; pass < 8; ++pass) {
#pragma unroll
			for (int j = pass & 1; j + 1 < 8; j += 2) {
				if (bv[j + 1] > bv[j]) {
					const float tb = bv[j]; bv[j] = bv[j + 1]; bv[j + 1] = tb;
					const float ts = sv[j]; sv[j] = sv[j + 1]; sv[j + 1] = ts;
					const int te = ex[j]; ex[j] = ex[j + 1]; ex[j + 1] = te;
				}
			}
		}
		int sel_e[8];
		float sel_s[8];
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			const uint32_t u = __float_as_uint(bv[0]);
			const uint32_t key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
			const uint32_t mk = __reduce_max_sync(0xffffffffu, key);
			const int be = (int)__reduce_min_sync(0xffffffffu, key == mk ? (uint32_t)ex[0] : 0xffffffffu);
			sel_s[k] = __shfl_sync(0xffffffffu, sv[0], be & 31);
			sel_e[k] = be;
			if (ex[0] == be) {
#pragma unroll
				for (int j = 0; j < 7; ++j) { bv[j] = bv[j + 1]; sv[j] = sv[j + 1]; ex[j] = ex[j + 1]; }
				bv[7] = -INFINITY; ex[7] = 0x7fffffff;
			}
		}
		float sum = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k) sum += sel_s[k];
		e_mine = sel_e[0];
		float sk = sel_s[0];
#pragma unroll
		for (int k = 1; k < 8; ++k) {
			if (lane == k) { e_mine = sel_e[k]; sk = sel_s[k]; }
		}
		w_mine = sk / (sum + 1e-15f);
		if constexpr (!PackOnly) {
			loc = (e_mine - *lstart + 256) % 256;
			local = lane < 8 && loc < 32;
			if (local) lpos = atomicAdd(&s_cnt[loc], 1);
		}
	}
	if constexpr (!PackOnly) {
		__syncthreads();
		if (threadIdx.x < 32) {
			const int c = s_cnt[threadIdx.x];
			s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
		}
		__syncthreads();
	}
	if (t < T && lane < 8) {
		ids[t * 8 + lane] = e_mine;
		if constexpr (PackOnly) {
			packed[t * 16 + lane] = __int_as_float(e_mine);
			packed[t * 16 + 8 + lane] = w_mine;
		} else {
			wout[t * 8 + lane] = w_mine;
			lid[t * 8 + lane] = local ? loc : -1;
			pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
		}
	}
}
__global__ void __launch_bounds__(PR_RW * 32) pr_local_kernel(const float* __restrict__ r, int rs, const int* __restrict__ lstart,
																														int* __restrict__ ids, float* __restrict__ wout, int* __restrict__ lid,
																														int* __restrict__ pos, int* __restrict__ cnt, int T) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	__shared__ int s_cnt[32], s_base[32];
	const int t = blockIdx.x * PR_RW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
	if (threadIdx.x < 32) s_cnt[threadIdx.x] = 0;
	__syncthreads();
	int e_mine = 0, loc = 0, lpos = 0;
	bool local = false;
	float w_mine = 0.f;
	if (t < T && lane < 8) {
		e_mine = __float_as_int(r[(size_t)t * rs + lane]);
		w_mine = r[(size_t)t * rs + 8 + lane];
		loc = (e_mine - *lstart + 256) % 256;
		local = loc < 32;
		if (local) lpos = atomicAdd(&s_cnt[loc], 1);
	}
	__syncthreads();
	if (threadIdx.x < 32) {
		const int c = s_cnt[threadIdx.x];
		s_base[threadIdx.x] = c ? atomicAdd(cnt + threadIdx.x, c) : 0;
	}
	__syncthreads();
	if (t < T && lane < 8) {
		ids[t * 8 + lane] = e_mine;
		wout[t * 8 + lane] = w_mine;
		lid[t * 8 + lane] = local ? loc : -1;
		pos[t * 8 + lane] = local ? s_base[loc] + lpos : 0;
	}
}
}
'''
def _build(fast_scales=True):
	return _build_extension('okc_prefill_moe_','',('' if fast_scales else '#define MOE_FAST_SCALE 0\n')+_LAUNCH_SRC+_CUDA_SRC+GLUE)
@triton.jit
def _combine_wait(ptr, target: tl.constexpr):
  value = tl.load(ptr, volatile=True)
  while value < target if target else value == 0:
    value = tl.load(ptr, volatile=True)
  tl.atomic_add(ptr, 0, sem='acquire', scope='gpu')
@triton.jit(do_not_specialize=["ctr_ptr"])
def _combine_preloaded_rows(
    y_ptr, rrow_ptr, w_ptr, pw_ptr, out_ptr, H: tl.constexpr, PDL: tl.constexpr=False, ctr_ptr=None,
    TC: tl.constexpr=False, EVP: tl.constexpr=''
):
  t = tl.program_id(0)
  h = tl.arange(0, H)
  slots = t * 8 + tl.arange(0, 8)
  pw = tl.load(pw_ptr + h).to(tl.float32)
  if TC:
    _combine_wait(ctr_ptr, 0)
  if PDL and (not TC):
    tl.extra.cuda.gdc_wait()
  rows = tl.load(rrow_ptr + slots)
  weights = tl.load(w_ptr + slots)
  acc = tl.zeros([H], tl.float32)
  for k in tl.static_range(8):
    index = tl.full([1], k, tl.int32)
    row = tl.sum(tl.gather(rows, index, 0), 0)
    weight = tl.sum(tl.gather(weights, index, 0), 0)
    if row >= 0:
      if TC:
        _combine_wait(ctr_ptr + 1 + (row >> 5), 32)
      y = tl.load(y_ptr + row.to(tl.int64) * H + h, cache_modifier='.cg' if TC else '',
                  eviction_policy='' if TC else EVP).to(tl.float32) * pw
      rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08)
      acc += y * (rr * weight)
  tl.store(out_ptr + t.to(tl.int64) * H + h, acc.to(tl.bfloat16))
@triton.jit(do_not_specialize=["T", "g0"])
def _owner_combine(src, w_ptr, pw_ptr, out_ptr, T, g0, H: tl.constexpr):
  """Row r of this GPU (global row g0 + r): its 8 (row, k) expert outputs from the moe region's slots r * 8 + k,
    each post-expert-normed and weighted as _combine_preloaded_rows does, summed in FP32, rounded once."""
  r = tl.program_id(0)
  t = g0 + r
  h = tl.arange(0, H)
  acc = tl.zeros([H], tl.float32)
  if t < T:
    base = src + (r * 8).to(tl.int64) * H + h
    x0 = tl.load(base, eviction_policy='evict_first')
    x1 = tl.load(base + H, eviction_policy='evict_first')
    x2 = tl.load(base + 2 * H, eviction_policy='evict_first')
    x3 = tl.load(base + 3 * H, eviction_policy='evict_first')
    x4 = tl.load(base + 4 * H, eviction_policy='evict_first')
    x5 = tl.load(base + 5 * H, eviction_policy='evict_first')
    x6 = tl.load(base + 6 * H, eviction_policy='evict_first')
    x7 = tl.load(base + 7 * H, eviction_policy='evict_first')
    pw = tl.load(pw_ptr + h).to(tl.float32)
    wb = w_ptr + t.to(tl.int64) * 8
    y = x0.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb))
    y = x1.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 1))
    y = x2.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 2))
    y = x3.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 3))
    y = x4.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 4))
    y = x5.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 5))
    y = x6.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 6))
    y = x7.to(tl.float32) * pw; acc += y * (tl.rsqrt(tl.sum(y * y, 0) / H + 1e-08) * tl.load(wb + 7))
  tl.store(out_ptr + r.to(tl.int64) * H + h, acc.to(tl.bfloat16))
_PREFILL_JIT_DEVICES = set()
def _warm_prefill_jit(st):
	dev = st['pooler'].device
	if dev in _PREFILL_JIT_DEVICES:
		return
	bf,fp,ix = st['pooler'],st['router_bias'],st['no_zero']
	for ns in range(1,PFY_NS_MAX+1):
		o = bf if ns==1 else fp
		_pfy_ng_kernel.warmup(o,o,bf,bf,17,fp,NS=ns,HAS_VS=False,
			BT=1,PDL=False,num_warps=4,grid=(1,))
	for bt in (1,2):
		_pfy_ng_kernel.warmup(bf,bf,bf,bf,17,fp,NS=1,HAS_VS=False,
			BT=bt,PDL=True,num_warps=4,launch_pdl=True,grid=(1,))
	for tc,evp in ((True,''),(False,''),(False,'evict_first')):
		_combine_preloaded_rows.warmup(bf,ix,fp,bf,bf,H=D_EXPERT,
			PDL=True,ctr_ptr=ix if tc else None,TC=tc,EVP=evp,
			num_warps=8,launch_pdl=True,grid=(1,))
	_PREFILL_JIT_DEVICES.add(dev)
