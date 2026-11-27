# okc: problem=muse_bf16_proj
# kernel built by pj at uc berkeley - looking for internships! https://www.linkedin.com/in/pjmullin/
# ---- R-CUDA: CUDA source templates. Every *_SRC below is assembled from readable parts: shared fragments (_CU_*,
# whole C++ blocks used by more than one source, like #include headers), generated wgmma wrappers (_wgmma_specs),
# .replace() patch templates for near-copies, and plain literals. The assembled text is byte-identical to the
# hand-written sources (sha256 checked by lanes/R-CUDA/mk_compact.py).
def _wgmma_spec(fn, guard, n, rs=False, sc=None):
    """One explicit specialization fn<n> of the wgmma.mma_async m64n{n}k16 f32.bf16.bf16 wrapper: A from shared memory
    (descriptor da) or, with rs=True, from 4 registers; B from shared memory (descriptor db); n / 2 FP32 accumulators.
    sc=None: scale-d is the constant 1; sc="sc": scale-d comes from the extra int argument sc."""
    nd = n // 2
    acc = ", ".join("%%%d" % i for i in range(nd))
    outs = ", ".join('"+f"(d[%d])' % i for i in range(nd))
    if rs:
        args = "const uint4& a, uint64_t db"
        ops = "{%s}, %%%d, p, 1, 1, 0" % (", ".join("%%%d" % (nd + i) for i in range(4)), nd + 4)
        ins = '"r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db)'
        pred = nd + 5
    else:
        args = "uint64_t da, uint64_t db"
        ops = "%%%d, %%%d, p, 1, 1, 0, 0" % (nd, nd + 1)
        ins = '"l"(da), "l"(db)'
        pred = nd + 2
    if sc:
        args += ", int " + sc
    return (
        "template <> __device__ __forceinline__ void %s<%d>(float (&d)[%d], %s) {\n" % (fn, n, nd, args)
        + "#if !%s\n" % guard
        + '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n' % pred
        + '    "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %s;\\n}\\n"\n' % (n, acc, ops)
        + "    : %s\n" % outs
        + '    : %s, "r"(%s));\n' % (ins, sc or 1)
        + "#endif\n"
        + "}\n")


def _wgmma_specs(fn, guard, ns, rs=False, sc=None):
    return "".join(_wgmma_spec(fn, guard, n, rs, sc) for n in ns)

_CU_launch_14 = """int launch(const uint8_t* W, const void* x, float* out, int m, const long long* p, cudaStream_t st) {
  constexpr int GRID = 128, NT = EG == 3 ? 288 : 256;
  if (m < 1 || m > 8 * NT8) return 901;
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(W) & 255)) return 903;
  if (EG == 3 && (p[0] <= 0 || (p[0] & 63))) return 905;
  auto kern = msk<NT8, EG, HF>;
  static int ready = 0;
  if (!ready) {
    int dev = 0, sms = 0, per = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, NT, 0);
    if (e != cudaSuccess) return 1100 + (int)e;
    if (per * sms < GRID) return 1200;
    ready = 1;
  }
  Args args{W, reinterpret_cast<const uint16_t*>(x), out, reinterpret_cast<int*>(const_cast<uint8_t*>(W) + p[0]),
            reinterpret_cast<unsigned long long*>(p[1]), m};
  kern<<<GRID, NT, 0, st>>>(args);
  return (int)cudaGetLastError();
}


"""
_CU_dd_cap2_b_cpssm_reduce_2 = """R12RSB_CPSSD void dd_cap2_b_cpssm_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) dd_cap2_b_cpssm_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}

"""
_CU_mma16816_5 = """#pragma unroll
        for (int b = 0; b < NB; ++b) {
          if (ROUTER) mma16816(acc[b], w, xb[b][kk], xb[b][kk]);
          else mma16816(acc[b], w, xb[b][2 * kk], xb[b][2 * kk + 1]);
        }
      }
    }
  }
  STAMP(6);
  float* red = reinterpret_cast<float*>(smem + C::RED_OFF);
"""
_CU_st_gl_f4_2 = """__device__ __forceinline__ void st_gl_f4(void* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ld_acq(const unsigned* p) {
  uint32_t v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
"""
_CU_kept_3 = """#pragma unroll
    for (int i = 0; i < 4 * JH; ++i) kept[i] = acc[i];
  }
  if (ZM == 3) {
    if (dbg && ct == 0) { dbg[7] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
    return;
  }
  if (ZM == 1 || ZM == 4 || ZM == 5 || ZM == 6) asm volatile("bar.sync 2, 160;" ::: "memory");
  if (ZM == 6) {
"""
_CU_mbar_wait_17 = """#pragma unroll 1
    for (int i = 0; i < nst; ++i) {
      mbar_wait(bars + 8 * st, ph);
      if (i == 0) en = ld_sh_u2(ep);
      const uint32_t sd = base + (uint32_t)(st * C::SB);
      const int kst = sb0(i) * 64, kend = kst + snk(i) * 64;
      while (OKCCW_HMODE != 4 && OKCCW_HMODE != 7 && __any_sync(0xffffffffu, (int)(en.x & 0xFFFFFu) < kend)) {
        const int kl = (int)(en.x & 0xFFFFFu) - kst;
        const int rr = (int)(en.x >> 24);
#if OKCCW_WIN
        const float w = (g == (rr & 7)) ? (__uint_as_float(en.y) - __uint_as_float((a.t0 & 0xFFu) << 24)) : 0.f;
#else
        const float w = (g == (rr & 7)) ? __uint_as_float(en.y) : 0.f;
#endif
        const float w0 = rr < 8 ? w : 0.f, w1 = rr < 8 ? 0.f : w;
        const uint32_t kc = (uint32_t)(kl & 63);
        const uint32_t xa = sd + (uint32_t)((kl >> 6) * C::BTILE + t2 * 128) + ((kc & 7u) << 1);
        const uint32_t s0 = ((kc >> 3) ^ (uint32_t)t2) << 4, s1 = ((kc >> 3) ^ (uint32_t)(t2 + 1)) << 4;
        ep += 8;
        en = ld_sh_u2(ep);
"""
_CU_min_10 = """#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (!(XV & 8)) w[slot][j][l] = v18s_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(OPT & 2)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = v18s_ldx(xp);
          xv[slot][n][1] = v18s_ldx(xp + 8);
        }
      }
    };
"""
_CU_pf_l2 = """__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }


R12QKA_D_GVOP void order_point(uint32_t T0, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & T0) == 0x80000000u) never(p);
}


#define R12QKA_GV_D __device__ __forceinline__

R12QKA_GV_D int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
R12QKA_GV_D uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
R12QKA_GV_D float4 lds4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
R12QKA_GV_D float ldsf(uint32_t a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a));
  return v;
}

"""
_CU_OKCWG_NO_SM90A = """#define OKCWG_NO_SM90A 1
#else
#define OKCWG_NO_SM90A 0
#endif
__device__ __forceinline__ void wg_fence() {
#if !OKCWG_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !OKCWG_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
"""
_CU_c11p = _CU_pf_l2.replace('R12QKA_GV', 'F11').replace("""v;
}

""", """v;
}
""").replace("""p));
  return v""", """p));
  return v;
}
F11_D int2 ldw2(const int2* p) {
  int2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
F11_D uint32_t ldu(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v""").replace("""
R12QKA_D_GVOP void order_point(uint32_t T0, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & T0) == 0x80000000u) never(p);
}


""", """namespace c11p {
""").replace('__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }', """#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>""")
_CU_cpa4 = """F11_D void cpa4(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
F11_D void cpa16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
F11_D void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
F11_D void cpa_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
F11_D uint32_t ldsu(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
F11_D uint4 ldsu4(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
F11_D void order_point(uint32_t T0, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & T0) == 0x80000000u) never(p);
}

"""
_CU_d_start = """F11_D uint32_t d_start(uint32_t d) { return (d & 0xffffffu) << 2; }
F11_D uint32_t d_cnt(uint32_t d) { return d >> 24; }
template <int NC>
F11_D void esc_copy16(const Esc11& E, uint32_t a, uint32_t z, int lane, uint32_t dst) {
  const uint4* src = reinterpret_cast<const uint4*>(E.ptr + E.N + a);
  const uint32_t nch = (z - a + 3) >> 2;
"""
_CU_r10ro = """namespace r10ro { namespace ol {
#define R10RO_OD __device__ __forceinline__
R10RO_OD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
R10RO_OD void ol_wait(uint32_t b, int ph) {
  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");
}
R10RO_OD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }
R10RO_OD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }
R10RO_OD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");
}
R10RO_OD void ol_mma96(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]) : "l"(w),"l"(x));
}
"""
_CU_ol_projection = """__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(
    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,__nv_bfloat16* out,int m,int so,const uint8_t* xg) {
  static_assert(!XCP || (PIPE & 2), "XCP needs the producer warpgroup");
#if R10RO_RT_NO_SM90A
  asm volatile("trap;");
#else
  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  if constexpr(HINT) {
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  } else {
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
  }
  auto loadxk=[&](int i,int kc) {
    const int s=i%ST;
    ol_tma(base+s*SB+AB+(uint32_t)(kc*T*128),&tx,mt*T,i*(BK/64)+kc,full+s*8,px);
  };
  auto loadw=[&](int i) {
    const int s=i%ST, pt=tid-CT;
    const uint8_t* wsrc=so?w+((long)i*gridDim.x+nt)*AB:w+((long)nt*IT+i)*AB;
    #pragma unroll 4
    for(int q=pt;q<AB/16;q+=128)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(base+s*SB+(uint32_t)(q*16)),"l"(wsrc+(size_t)q*16) : "memory");
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  };
  auto loadx=[&](int i) {
    const int s=i%ST, pt=tid-CT;
    const uint32_t xb=base+s*SB+AB;
    #pragma unroll 4
    for(int q=pt;q<T*(BK/64)*8;q+=128) {
      const int c=q&7, tt=(q>>3)%T, kc=(q>>3)/T, tok=mt*T+tt;
      const uint32_t dst=xb+(uint32_t)((kc*T+tt)*128+((c^(tt&7))<<4));
      const uint8_t* src=xg+((size_t)(tok<m?tok:0)*1024+(size_t)i*BK+kc*64+c*8)*2;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst),"l"(src),"r"(tok<m?16:0) : "memory");
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  };
  auto load=[&](int i) {
    int s=i%ST;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(XCP==1?AB:XCP==2?SB-AB:SB) : "memory");
    if constexpr(XCP==2) {
    } else if constexpr(PACK==1) {
      const uint8_t* src=so?w+((long)i*gridDim.x+nt)*AB:w+((long)nt*IT+i)*AB;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");
    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
    if constexpr(XCP!=1 && XCP!=3) ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
  };
  if(tid==((PIPE&2)?CT:0)) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(full+s*8),"n"((XCP==1||XCP==2)?129:1) : "memory");
      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i);
  }
  __syncthreads();
  if((PIPE&2) && tid>=CT) {
    if constexpr(XCP==3) {
      const int pw_=(tid-CT)>>5, kc=pw_-1;
      if((tid&31)==0 && kc>=0 && kc<BK/64) {
        #pragma unroll 1
        for(int i=0;i<ST && i<IT;i++) loadxk(i,kc);
      }
      if((tid&31)==0 && (tid==CT || (kc>=0 && kc<BK/64))) {
        #pragma unroll 1
        for(int i=ST;i<IT;i++) {
          ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          if(tid==CT) load(i); else loadxk(i,kc);
        }
      }
    } else if constexpr(XCP) {
      #pragma unroll 1
      for(int i=0;i<ST && i<IT;i++) { if constexpr(XCP==2) loadw(i); else loadx(i); }
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {
        ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);
        if(tid==CT)load(i);
        if constexpr(XCP==2) loadw(i); else loadx(i);
      }
    } else if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      if constexpr(XCP==1||XCP==2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
        if constexpr(BN==96) ol_mma96(a,aw,ax);
if constexpr(BN==128) ol_mma128(a,aw,ax);
if constexpr(BN==160) ol_mma160(a,aw,ax);
if constexpr(BN==192) ol_mma192(a,aw,ax);
if constexpr(BN==224) ol_mma224(a,aw,ax);
if constexpr(BN==256) ol_mma256(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-((PIPE&1)?1:0);
      if(done>=0 && done+ST<IT && tid%128==0) {
        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);
        else load(done+ST);
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
      uint32_t d=base+2*(cb*72+rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
    }
  }
  __syncthreads();
  for(int q=tid;q<T*(R/8);q+=TH) {
    int token=q/(R/8),row=(q%(R/8))*8;
    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
  }
#endif
}

"""
_CU_r11qka = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <vector>

namespace r11qka {
namespace kq {


#define R11QKA_D __device__ __forceinline__

constexpr int OPT_FULLU = 32768;
"""
_CU_OPT_EARLYW = """constexpr int OPT_EARLYW = 2048;

R11QKA_D int4 ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

R11QKA_D uint4 ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

R11QKA_D uint32_t lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

R11QKA_D uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

"""
_CU_Emit = _CU_dd_cap2_b_cpssm_reduce_2.replace('dd_cap2_b_cpssm_', '').replace('R12RSB_CPSSD', """template <class Emit>
R11QKA_D""")
_CU_R11QKA_K1 = """#define R11QKA_K1(F, ST, RED, CM, DEC, OPT) \\
  launch_k1<F, 1, 1, ST, RED, 256, CM, 2304, 8192, 1, 4, 8, 4, DEC, OPT>(wp, xp, op, ep, m, N, K, T0, T1, pol, st, info)
#define R11QKA_G16(F, MT, ST, CM, DEC, OPT, MINB) \\
  launch_k3<F, MT, 1, ST, 0, 512, CM, 2304, 8192, 1, 16, 8, 1, DEC, OPT, MINB>(wp, xp, op, ep, m, N, K, T0, T1, -1, st, info)
#define R11QKA_G8(F, MT, ST, RED, CM, DEC, OPT, MINB) \\
  launch_k3<F, MT, 1, ST, RED, 256, CM, 2304, 8192, 1, 8, 8, 2, DEC, OPT, MINB>(wp, xp, op, ep, m, N, K, T0, T1, -1, st, info)
#define R11QKA_G4(F, MT, ST, RED, CM, DEC, OPT, MINB) \\
  launch_k3<F, MT, 1, ST, RED, 128, CM, 2304, 8192, 1, 4, 8, 4, DEC, OPT, MINB>(wp, xp, op, ep, m, N, K, T0, T1, -1, st, info)
#define R11QKA_N1(OPT) \\
  launch_k3<1, 1, 1, 2, 2, 256, 1, 2304, 8192, 1, 4, 8, 4, 2, OPT, 0>(wp, xp, op, ep, m, N, K, T0, T1, -1, st, info)
#define R11QKA_K2G(F, MT, ST, RED, MINB, CWR, CWK, CS, XM, DEC, OPT) \\
  launch_k2<F, MT, 1, ST, RED, 128 * CWR * CWK / 4, MINB, 0, 2304, 8192, CWR, CWK, 8, CS, XM, DEC, OPT>(wp, xp, op, ep, m, N, K, T0, T1, pol, st, info)
#define R11QKA_K2(F, ST, RED, MINB, XM, DEC, OPT) \\
  launch_k2<F, 2, 1, ST, RED, 128, MINB, 0, 2304, 8192, 1, 4, 8, 4, XM, DEC, OPT>(wp, xp, op, ep, m, N, K, T0, T1, pol, st, info)

"""
_CU_gv = _CU_pf_l2.replace('R12QKA_GV_D', 'R11QKA_GV_D').replace("""}


#""", """}
namespace gv {


#""").replace("""
R12QKA_D_GVOP void order_point(uint32_t T0, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & T0) == 0x80000000u) never(p);
""", '').replace('__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }', """#undef R11QKA_K1
#undef R11QKA_K2""")
_CU_mma16816_6 = _CU_mma16816_5.replace("""RED_OFF);
""", """RED_OFF);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
""").replace('STAMP', 'R11RTM_STAMP')
_CU_order_point_2 = """template <int OPT>
R12QKB_D void order_point(int m, void* p) {
  if constexpr (!(OPT & OPT_NOORD)) {
    uint32_t t;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
    if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
  }
}

R12QKB_D uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

R12QKB_D void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
R12QKB_D void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
R12QKB_D void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
R12QKB_D uint4 lds16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

R12QKB_D uint32_t cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

R12QKB_D uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

R12QKB_D void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

R12QKB_D void mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

R12QKB_D void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
R12QKB_D void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
R12QKB_D void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

R12QKB_D void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

R12QKB_D bool mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

R12QKB_D uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

R12QKB_D void wait_bar(uint32_t bar) {
  if (mbar_try(bar)) return;
  const uint64_t t0 = gtime();
  while (!mbar_try(bar))
    if (gtime() - t0 > 20000000ull) __trap();
}

R12QKB_D void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

R12QKB_D void store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

"""
_CU_r12rsb = _CU_OPT_EARLYW.replace('1QKA_', '2RSB_CPSS').replace(' prmt', ' dd_cap2_b_cpssm_prmt').replace('lde', 'dd_cap2_b_cpssm_lde').replace('ldx', 'dd_cap2_b_cpssm_ldx').replace('ldw', 'dd_cap2_b_cpssm_ldw').replace(""";

R12RSB_CPSSD""", """;

namespace r12rsb {



#define R12RSB_CPSSD __device__ __forceinline__

R12RSB_CPSSD""").replace("""constexpr int OPT_EARLYW = 2048;
""", """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>
""")
_CU_r12rsb_c_bulk_2 = """R12RSB_CPSSD void r12rsb_c_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
R12RSB_CPSSD bool r12rsb_c_try(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
R12RSB_CPSSD uint64_t r12rsb_c_gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
R12RSB_CPSSD void r12rsb_c_wait(uint32_t bar, uint32_t par) {
  if (r12rsb_c_try(bar, par)) return;
  const uint64_t t0 = r12rsb_c_gtime();
  while (!r12rsb_c_try(bar, par))
    if (r12rsb_c_gtime() - t0 > 20000000ull) __trap();
}

"""
_CU_dd_cap2_b_cpssm_order_point = _CU_order_point_2.replace('QKB_', 'RSB_CPSS').replace('mbar_try', 'dd_cap2_b_cpssm_mbar_try').replace('gtime', 'dd_cap2_b_cpssm_gtime').replace("""v); }

""", """v); }

R12RSB_CPSSD void dd_cap2_b_cpssm_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
R12RSB_CPSSD void dd_cap2_b_cpssm_store(float* p, float v) { *p = v; }

""").replace(""" { *p = __float2bfloat16_rn(v); }

""", """ {
  return make_float4(__shfl_xor_sync(0xffffffffu, v.x, o), __shfl_xor_sync(0xffffffffu, v.y, o),
                     __shfl_xor_sync(0xffffffffu, v.z, o), __shfl_xor_sync(0xffffffffu, v.w, o));
}

""").replace('void store(__nv_bfloat16* p, float v', 'float4 dd_cap2_b_cpssm_shfl_xor4(const float4& v, int o').replace('add4', 'dd_cap2_b_cpssm_add4').replace('wait_bar', 'dd_cap2_b_cpssm_wait_bar').replace('st_async4', 'dd_cap2_b_cpssm_st_async4').replace('cl_wait', 'dd_cap2_b_cpssm_cl_wait').replace('cl_arrive', 'dd_cap2_b_cpssm_cl_arrive').replace('fence_init', 'dd_cap2_b_cpssm_fence_init').replace('mbar_expect', 'dd_cap2_b_cpssm_mbar_expect').replace('mbar_init', 'dd_cap2_b_cpssm_mbar_init').replace(' mapa', ' dd_cap2_b_cpssm_mapa').replace('cta_rank', 'dd_cap2_b_cpssm_rank').replace("""R12RSB_CPSSD void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
R12RSB_CPSSD void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
R12RSB_CPSSD void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
R12RSB_CPSSD uint4 lds16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

""", '').replace('smem_u32', 'dd_cap2_b_cpssm_smem_u32').replace("""
  }""", '').replace('never', 'dd_cap2_b_cpssm_never').replace(""";
    if""", """;
  if""").replace(""";
    """, """;
  """).replace("""if constexpr (!(OPT & OPT_NOORD)) {
    """, '').replace('order_point', 'dd_cap2_b_cpssm_order_point').replace("""template <int OPT>
""", '')
_CU_R12MDC_NO_SM90A = """#define R12MDC_NO_SM90A 1
#else
#define R12MDC_NO_SM90A 0
#endif
#define R12MDC_SMD __device__ __forceinline__
#define R12MDC_MTD __device__ __forceinline__
#define R12MDC_OD __device__ __forceinline__

namespace r12mdc { namespace dd {
R12MDC_OD uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
"""
_CU_r12mdc = _CU_OPT_EARLYW.replace('1QKA_', '2MDC_SM').replace(' prmt', ' r12mdc_sm_prmt').replace('lde', 'r12mdc_sm_lde').replace('ldx', 'r12mdc_sm_ldx').replace('ldw', 'r12mdc_sm_ldw').replace(""";

R12MDC_SMD""", """;



R12MDC_SMD""").replace('constexpr int OPT_EARLYW = 2048;', 'namespace r12mdc { namespace sm {')
_CU_r12mdc_sm_decx = _CU_dd_cap2_b_cpssm_order_point.replace('dd_cap2_b_cps', 'r12mdc_').replace('RSB_CPSS', 'MDC_SM').replace("""v; }

""", """v; }

template <int FMT> struct R11mdaSmFmt;
template <> struct R11mdaSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct R11mdaSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct R11mdaSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct R11mdaSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT, int DEC>
R12MDC_SMD void r12mdc_sm_decode(const int4 (&w)[R11mdaSmFmt<FMT>::NL], uint32_t (&A)[R11mdaSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
#pragma unroll
    for (int l = 0; l < R11mdaSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
""").replace('R12MDC_SMD void r12mdc_sm_order_point', """template <int DEC>
R12MDC_SMD void r12mdc_sm_decx(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (DEC) ::r12mdc::dd::dec(L0, L1, C, T0, a);
  else r12mdc_sm_dec(L0, L1, C, T0, T1, a);
}

__device__ __noinline__ void r12mdc_sm_never(void* p) { asm volatile("trap;"); }

R12MDC_SMD void r12mdc_sm_order_point""")
_CU_min_11 = _CU_min_10.replace('v18s', 'r12mdc_sm').replace(') if constexpr (!(XV & 8)', '').replace("""#pragma unroll
        for (int l""", """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l""")
_CU_min_12 = _CU_min_11.replace('r12mdc_sm_ldx', 'r12mdc_mt_ldx').replace("""};
""", """};
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    r12mdc_mt_order_point(m, outp);
    if constexpr (XM == 3 || XM == 5) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
      __syncthreads();
    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""").replace(' 8)', ' (XM >= 9 ? 32 : 8))').replace('(n', '((tg * MT + n)').replace('!(OPT & 2', '(XM == 0 || XM == 6 || XM == 9 || XM == 10').replace('r12mdc_sm_ldw', 'r12mdc_mt_ldw').replace(' w', ' if (XM != 4 || tg == 0) w')
_CU_dep = """#pragma unroll
  for (int n = 0; n < N; ++n) {
    if (n + DEP < N) {
      const size_t dep = (size_t)(w[n][0].x & zero);
#pragma unroll
      for (int p = 0; p < 3; ++p) w[n + DEP][p] = ldw(wp + dep + (n + DEP) * 1536 + p * 512);
    }
    const int i = n / U, u = n % U;
    const uint32_t L0[4] = {w[n][0].x, w[n][0].y, w[n][0].z, w[n][0].w};
    const uint32_t L1[4] = {w[n][1].x, w[n][1].y, w[n][1].z, w[n][1].w};
    const uint32_t Cw[4] = {w[n][2].x, w[n][2].y, w[n][2].z, w[n][2].w};
"""
_CU_Emit_2 = _CU_Emit.replace('add4', 'smtrace_add4').replace('reduce', 'smtrace_reduce').replace('R11QKA_D', 'R9UN_SMD')
_CU_t16cp = _CU_r12rsb.replace('R12RSB_CPSS', 'T16CP_SM3').replace('dd_cap2_b_cpssm', 'v18s').replace('r12rsb', 't16cp').replace("""#include <cuda.h>
""", '')
_CU_v18s_order_point = _CU_dd_cap2_b_cpssm_order_point.replace('dd_cap2_b_cpssm', 'v18s').replace('R12RSB_CPSS', 'T16CP_SM3')
_CU_Emit_3 = _CU_Emit_2.replace('smtrace', 'v18s').replace('R9UN_SMD', 'T16CP_SM3D')
_CU_dec8f = """R12QKA_GV_D void dec8f(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, float (&f)[8]) {
  uint32_t rot;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
  const uint32_t lh = (C & 0x87878787u) + T0, hh = (rot & 0x87878787u) + T0;
  const uint32_t p0 = prmt(L0, lh, 0x5140u), p1 = prmt(L0, lh, 0x7362u);
  const uint32_t p2 = prmt(L1, hh, 0x5140u), p3 = prmt(L1, hh, 0x7362u);
  f[0] = __uint_as_float(p0 << 16); f[1] = __uint_as_float(p0 & 0xffff0000u);
  f[2] = __uint_as_float(p1 << 16); f[3] = __uint_as_float(p1 & 0xffff0000u);
  f[4] = __uint_as_float(p2 << 16); f[5] = __uint_as_float(p2 & 0xffff0000u);
  f[6] = __uint_as_float(p3 << 16); f[7] = __uint_as_float(p3 & 0xffff0000u);
}

"""
_CU_gvk = """__global__ void __launch_bounds__(NW * 32, 1) gvk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                  __nv_bfloat16* __restrict__ out, const uint4* __restrict__ esc,
                                                  int ecap, uint32_t T0, int N) {
  extern __shared__ __align__(16) float xs[];
  constexpr int K = KU * 1024;
  constexpr int NB = sched_nb(SC), MB = sched_mb(SC);
  static_assert(KU == 8, "schedules cover 8 units");
  static_assert(!XO || (XS && DB && !XF), "XO = XS + DB with the x loads first");
  static_assert(!XF || (XS && !DB), "XF stages x (straight-line) before W; its barrier precedes the W issue");
  static_assert(!XS || (NW * 32 >= K / 16 && 2 * NW * 32 >= K / 8), "XS: 1 or 2 x chunks per thread");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x * NW + warp;
  const int G = gridDim.x * NW;
  constexpr int USTR = C11 ? 88 : 96;
  const size_t ustride = (size_t)G * USTR;
  const int4* wq = wp + (size_t)row * USTR + lane;
  const uint32_t zero = T0 >> 31;
  int4 w[D + 1][MB][3];
  if constexpr (!C11 && EPF) {
    if (lane < 2) pf_l2(reinterpret_cast<const unsigned char*>(esc + (size_t)row * ecap) + (lane ? ecap * 16 - 1 : 0));
  }
  auto issue0 = [&]() {
"""
_CU_x4 = """#pragma unroll
        for (int p = 0; p < 3; ++p) w[bb][b][p] = loadplane<C11>(wq + (size_t)(sched_st(SC, bb) + b) * ustride, p, lane);
  };
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  auto xstore = [&](int c, const uint4 v) {
    const float4 a = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                 __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    const float4 bq = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                                  __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    reinterpret_cast<float4*>(xs)[2 * c] = a;
    reinterpret_cast<float4*>(xs)[2 * c + 1] = bq;
  };
  const int c1 = tid + NW * 32 < K / 8 ? tid + NW * 32 : tid;
  uint4 xv0, xv1;
  if constexpr (XO) {
    xv0 = __ldg(x4 + tid);
    xv1 = __ldg(x4 + c1);
    issue0();
    xstore(tid, xv0);
    xstore(c1, xv1);
  } else if constexpr (XF) {
    xv0 = __ldg(x4 + tid);
    xv1 = __ldg(x4 + c1);
    xstore(tid, xv0);
    xstore(c1, xv1);
    __syncthreads();
    order_point(T0, out);
    issue0();
  } else if constexpr (XS) {
    issue0();
    xv0 = __ldg(x4 + tid);
    xv1 = __ldg(x4 + c1);
    xstore(tid, xv0);
    xstore(c1, xv1);
  } else {
    issue0();
    for (int c = tid; c < K / 8; c += NW * 32) {
      const uint4 v = __ldg(x4 + c);
      const float4 a = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                   __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
      const float4 bq = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                                    __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
      reinterpret_cast<float4*>(xs)[2 * c] = a;
      reinterpret_cast<float4*>(xs)[2 * c + 1] = bq;
    }
  }
  uint4 e = make_uint4(0xffffffffu, 0u, 0u, 0u);
  if constexpr (!C11 && !EPF && !DB) {
    if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane);
  }
  if constexpr (!XF) __syncthreads();
  if constexpr (DB) {
    order_point(T0, out);
    if constexpr (!C11 && !EPF) {
      if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane);
    }
  }
  if constexpr (C11 && PF) {
    const uint32_t* ep = reinterpret_cast<const uint32_t*>(esc);
    const uint32_t a=__ldg(ep+row), z=__ldg(ep+row+1);
    if(a+lane*32<z) pf_l2(ep+N+1+a+lane*32);
  }
  const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)(lane * 16);
  float acc[NA];
"""
_CU_f = """#pragma unroll
      for (int g = 0; g < 4; ++g) {
        float f[8];
        if constexpr (C11) {
          uint32_t cw = g == 0 ? Cw[0] : g == 1 ? (Cw[0] >> 24) | (Cw[1] << 8) : g == 2 ? (Cw[1] >> 16) | (Cw[2] << 16) : Cw[2] >> 8;
          dec11f(L0[g],L1[g],cw,T0,f);
        } else dec8f(L0[g], L1[g], Cw[g], T0, f);
        const float4 xa = lds4(xu + (uint32_t)(g * 1024)), xc = lds4(xu + (uint32_t)(g * 1024 + 512));
        acc[0 % NA] = fmaf(f[0], xa.x, acc[0 % NA]); acc[1 % NA] = fmaf(f[1], xa.y, acc[1 % NA]);
        acc[2 % NA] = fmaf(f[2], xa.z, acc[2 % NA]); acc[3 % NA] = fmaf(f[3], xa.w, acc[3 % NA]);
        acc[4 % NA] = fmaf(f[4], xc.x, acc[4 % NA]); acc[5 % NA] = fmaf(f[5], xc.y, acc[5 % NA]);
        acc[6 % NA] = fmaf(f[6], xc.z, acc[6 % NA]); acc[7 % NA] = fmaf(f[7], xc.w, acc[7 % NA]);
      }
    }
  }
"""
_CU_launch = """int launch(const int4* wp, const __nv_bfloat16* x, __nv_bfloat16* out, const uint4* esc, int ecap, uint32_t T0,
           cudaStream_t st, int N) {
  constexpr int KU = 8;
  auto kern = gvk<SC, NW, KU, D, NA, XS, DB, XO, XF, EPF, C11, PF>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, KU * 1024 * 4) != cudaSuccess) return 3;
    attr = true;
  }
  kern<<<N / NW, NW * 32, KU * 1024 * 4, st>>>(wp, x, out, esc, ecap, T0, N);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

}
"""
_CU_mbar_wait = """__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\\n.reg .pred P1;\\nLAB_WAIT:\\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n"
      "@P1 bra DONE;\\nbra LAB_WAIT;\\nDONE:\\n}\\n" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
"""
_CU_mma16816 = """__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

"""
_CU_max_clusters = """int max_clusters(int S, int smem) {
  using C = Cfg<NB, G, WK, KC, ROUTER>;
  auto kern = gemv2<NB, G, WK, KC, ROUTER>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S * 16, 1, 1);
  cfg.blockDim = dim3(C::THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
  if (e != cudaSuccess) return -(int)e;
  return n;
}

}
"""
_CU_mbar_wait_2 = """__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\\n.reg .pred P1;\\nLAB_WAIT:\\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n"
      "@P1 bra DONE;\\nbra LAB_WAIT;\\nDONE:\\n}\\n" :: "r"(bar), "r"(parity) : "memory");
}
"""
_CU_st_async_v4 = """__device__ __forceinline__ void st_async_v4(uint32_t addr, float a, float b, float c, float d, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(mbar) : "memory");
}
"""
_CU_mbar_wait_cl = _CU_mbar_wait_2.replace('parity.', 'parity.acquire.cluster.').replace('mbar_wait', 'mbar_wait_cl')
_CU_wgmma = """#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            wgmma<BN>(acc, da + (uint64_t)((j * C::ATILE + kk * 32) >> 4), db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
            if constexpr (NA == 2)
              wgmma<BN>(acc, da + (uint64_t)((j * C::ATILE + 8192 + kk * 32) >> 4), db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
          }
      } else {
"""
_CU_CUresult = """typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                  CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

"""
_CU_CUDART_VERSION = """#if CUDART_VERSION >= 12050
  if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#else
  if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
#endif
  if (q != cudaDriverEntryPointSuccess) return nullptr;
  return reinterpret_cast<EncodeTiledFn>(fn);
}

"""
_CU_dec8 = """__device__ __forceinline__ uint4 dec8(uint32_t lo0, uint32_t lo1, uint32_t c, uint32_t t0, uint32_t t1) {
  const uint32_t cm = c & 0x77777777u;
  const uint32_t h0 = prmt(t0, t1, cm) | (c & 0x80808080u);
  const uint32_t h1 = prmt(t0, t1, __umulhi(cm, 0x10000u)) | ((c * 16u) & 0x80808080u);
  return make_uint4(prmt(lo0, h0, 0x5140u), prmt(lo0, h0, 0x7362u), prmt(lo1, h1, 0x5140u), prmt(lo1, h1, 0x7362u));
}
"""
_CU_ow = """#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const int ow = (int)((a.jmap >> (8 * jj)) & 0xFull), sl = (int)((a.jmap >> (8 * jj + 4)) & 0xFull);
      if (ow != s) {
        const uint32_t la = rbuf + (uint32_t)(((s * capj + sl) * 128 + tid) * 16);
        st_async_v4(mapa(la, (uint32_t)ow), acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3],
                    mapa(rbar, (uint32_t)ow));
      }
    }
    if (s < NJ) {
      mbar_wait_cl(rbar, 0);
      if (OKCCW_ST && tid == 0) dbg[6] = gtime();
"""
_CU_q = """#pragma unroll 1
        for (int r = 0; r < S; ++r) {
          float4 q;
          if (r == s) q = make_float4(acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3]);
          else q = ld_sh_v4(rbuf + (uint32_t)(((r * capj + sl) * 128 + tid) * 16));
          v0 += q.x; v1 += q.y; v2 += q.z; v3 += q.w;
        }
        stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_bf16(v0, v1), pack_bf16(v2, v3));
      }
      __syncwarp();
"""
_CU_tk = """#pragma unroll 1
      for (int c = lane; c < 2 * ntok; c += 32) {
        const int tk = c >> 1;
        if ((int)((a.jmap >> (8 * (tk >> 3))) & 0xFull) != s) continue;
        st_gl_v4(outp + (size_t)tk * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)(tk * C::SROW + (c & 1) * 16)));
      }
    }
  }
  if (OKCCW_ST && tid == 0) { dbg[9] = gtime(); dbg[20] = (unsigned long long)clk(); }
#endif
}

"""
_CU_launch_2 = """int launch(const void* Wc, const void* x, void* out, const long long* p, cudaStream_t stream) {
  using C = Cfg2<BN, KPS>;
  static EncodeTiledFn enc = get_encode();
  if (!enc) return 900;
  const int m = (int)p[0], N = (int)p[1], K = (int)p[2], S = (int)p[3], stages = (int)p[4], smem = (int)p[5];
  const int grid = (int)p[6], TS = (int)p[8], wcap = (int)p[11];
  const int capj = (C::NJ + S - 1) / S;
  const int need = 1024 + stages * C::SB + (S > 1 ? S * capj * 2048 : 0) + 32 * wcap + 16 * stages + 8;
  if (stages * C::SB < C::EPB + 4 * C::SOUTW) return 902;
  if (NWG != 1 || m < 1 || TS != 1 || S < 1 || S > 8 || m > BN || K % 64 || N % 64 || smem > 232448 ||
      grid != (N / 64) * S || wcap < 1 || stages < 2 || smem < need || (K / 64) / S < 1 || K / 64 > 255)
    return 901;
  CUtensorMap tm;
"""
_CU_OKCCW_X3D = """#if OKCCW_X3D
  cuuint64_t dims[3] = {64u, (cuuint64_t)m, (cuuint64_t)(K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  cuuint32_t box[3] = {64u, (cuuint32_t)BN, (cuuint32_t)KPS};
  cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
#else
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)BN};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
#endif
  if (r != CUDA_SUCCESS) return 800 + (int)r;
  auto kern = cwk<NWG, BN, KPS>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 1000 + (int)e;
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return 1100 + (int)e;
    attr = true;
  }
  const unsigned long long tw = (unsigned long long)p[9];
  Args a{};
  a.Wc = reinterpret_cast<const uint8_t*>(Wc); a.out = out; a.dbg = reinterpret_cast<unsigned long long*>(p[7]);
  a.eblk = reinterpret_cast<const uint2*>(p[10]);
  a.m = m; a.N = N; a.KB = K / 64; a.S = S; a.stages = stages; a.wcap = wcap;
  a.t0 = (uint32_t)(tw & 0xffffffffull); a.t1 = (uint32_t)(tw >> 32);
  a.off_rbuf = (uint32_t)(stages * C::SB);
  a.off_epart = 0;
  a.off_sout = (uint32_t)C::EPB;
  a.off_ebuf = a.off_rbuf + (uint32_t)(S > 1 ? S * capj * 2048 : 0);
  a.off_bars = a.off_ebuf + (uint32_t)(32 * wcap);
  a.kbp = 0ull;
  for (int i = 0; i <= S && i < 8; ++i) a.kbp |= (unsigned long long)((i * (K / 64)) / S) << (8 * i);
  a.kb8 = S == 8 ? K / 64 : 0;
  a.capj = capj;
  a.jmap = 0ull; a.ownp = 0u;
  for (int jj = 0; jj < C::NJ; ++jj) {
    a.jmap |= (unsigned long long)((jj % S) | ((jj / S) << 4)) << (8 * jj);
    a.ownp += 1u << (4 * (jj % S));
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(C::THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, kern, tm, a);
}

}

"""
_CU_SK_TL = """#ifdef SK_TL
  long long tl[12] = {0};
  uint64_t g0 = gtime();
  tl[0] = clk();
#endif
  const int tid = threadIdx.x;
  const int rb = blockIdx.x / S, s = blockIdx.x % S;
  const uint32_t sbase = smem_u32(smem);
  const uint32_t full0 = sbase + C::BAR_OFF, rfull = full0 + 8 * CPC, ebar = rfull + 8, xbar = ebar + 8;
  const int m_eff = a.m < C::TOK ? a.m : C::TOK;
  const __nv_bfloat16* xg = a.x + s * (CPC * C::KPC);
  if (!SK_X_BULK) {
    const uint32_t xs = sbase + C::XS_OFF;
"""
_CU_p = """#pragma unroll
      for (int it = 0; it < (C::NU + C::NTH - 1) / C::NTH; ++it) {
        const int p = tid + it * C::NTH;
        if (C::NU % C::NTH == 0 || p < C::NU)
          cp_async16(xs + (tok * C::RSU + p) * 16, xg + (size_t)tok * a.K + p * 8);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const int warp = tid >> 5, lane = tid & 31;
  const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(a.Wp) + ((size_t)rb * (CPC * S) + s * CPC) * C::CHUNK_BYTES;
  if (SK_ISSUE_PER_WARP && !SK_X_BULK && CPC <= C::NWC) {
    if (lane == 0 && warp < CPC) {
      mbar_init(full0 + 8 * warp, 1);
      if (warp == 0 && S > 1) mbar_init(rfull, 1);
      if (warp == 0 && COMP) mbar_init(ebar, 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (COMP && warp == 0) {
        mbar_expect_tx(ebar, (uint32_t)a.esc_bytes);
        tma_load_1d(sbase + C::ESC_OFF, a.esc + (size_t)blockIdx.x * a.esc_bytes, (uint32_t)a.esc_bytes, ebar);
      }
      mbar_expect_tx(full0 + 8 * warp, C::CHUNK_BYTES);
      tma_load_1d(sbase + warp * C::CHUNK_BYTES, wsrc + (size_t)warp * C::CHUNK_BYTES, C::CHUNK_BYTES, full0 + 8 * warp);
      if (S > 1 && warp == 0) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  } else if (tid == 0) {
"""
_CU_cta = """#pragma unroll
    for (int i = 0; i < CPC; ++i) mbar_init(full0 + 8 * i, 1);
    if (S > 1) mbar_init(rfull, 1);
    if (COMP) mbar_init(ebar, 1);
    if (SK_X_BULK) mbar_init(xbar, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (SK_X_BULK) {
      mbar_expect_tx(xbar, (uint32_t)(m_eff * C::NU * 16));
"""
_CU_mbar_expect_tx = """#pragma unroll
    for (int i = 0; i < CPC; ++i) {
      mbar_expect_tx(full0 + 8 * i, C::CHUNK_BYTES);
      tma_load_1d(sbase + i * C::CHUNK_BYTES, wsrc + (size_t)i * C::CHUNK_BYTES, C::CHUNK_BYTES, full0 + 8 * i);
    }
    if (S > 1) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  STAMP(1);
  if (!SK_X_BULK) asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  STAMP(2);
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (!SK_LATE_CLUSTER_WAIT) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (SK_X_BULK) mbar_wait(xbar, 0);
  STAMP(3);

  const int j = warp / WK, kq = warp % WK;
  const int g = lane >> 2, t = lane & 3;
  const int v0 = ROUTER ? kq * (C::KCW / 4) : kq * (C::KCW / 2);
  float acc[NB][4];
"""
_CU_tok = """#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int tok = 8 * b + 2 * t + (v & 1);
      const int row = j * 16 + g + 8 * (v >> 1);
      red[(kq * C::TOK + tok) * C::RS + row] = acc[b][v];
    }
  }
  if (COMP) mbar_wait(ebar, 0);
  __syncthreads();
  STAMP(7);
  const int row0 = rb * C::ROWS;
  if (S == 1) {
"""
_CU_idx = """#pragma unroll
    for (int it = 0; it < C::OUT_IT; ++it) {
      const int idx = tid + it * C::NTH;
      const int tok = idx / C::ROWS, r = idx % C::ROWS;
      if (tok < m_eff) {
        const float sum = cta_partial<C, WK, COMP>(red, smem, tok, r);
        if (ROUTER) reinterpret_cast<float*>(a.out)[(size_t)tok * a.N + row0 + r] = sum;
        else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)tok * a.N + row0 + r] = __float2bfloat16_rn(sum);
      }
    }
  } else {
    const uint32_t recv = sbase + C::RECV_OFF;
    if (SK_LATE_CLUSTER_WAIT) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    float mine[C::OUT_IT];
"""
_CU_idx_2 = """#pragma unroll
    for (int it = 0; it < C::OUT_IT; ++it) {
      const int idx = tid + it * C::NTH;
      const int tok = idx / C::ROWS, r = idx % C::ROWS;
      const int d = r / C::RPS;
      mine[it] = 0.f;
      if (tok < m_eff) {
        const float sum = cta_partial<C, WK, COMP>(red, smem, tok, r);
        if (d == s) mine[it] = sum;
        else st_async_f32(mapa(recv + ((s * C::TOK + tok) * C::RPS + (r - d * C::RPS)) * 4, d), sum, mapa(rfull, d));
      }
    }
    if (tid == 0) mbar_expect_tx(rfull, (uint32_t)((S - 1) * m_eff * C::RPS * 4));
    STAMP(8);
    const float* rv = reinterpret_cast<const float*>(smem + C::RECV_OFF);
"""
_CU___float2bfloat16_rn = """#pragma unroll
        for (int q = 0; q < S; ++q)
          if (q != s) sum += rv[(q * C::TOK + tok) * C::RPS + rr];
        if (ROUTER) reinterpret_cast<float*>(a.out)[(size_t)tok * a.N + row0 + r] = sum;
        else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)tok * a.N + row0 + r] = __float2bfloat16_rn(sum);
      }
    }
    STAMP(9);
  }
"""
_CU_launch_3 = """int launch(const void* Wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
  using C = Cfg<NB, G, WK, KC, ROUTER, S, CPC, COMP>;
  auto kern = skgemv<NB, G, WK, KC, ROUTER, S, CPC, COMP>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (e != cudaSuccess) return 1000 + (int)e;
    attr = true;
  }
  if (COMP && (p[8] < 16 || p[8] > C::ESC_MAX || p[8] % 16 || p[7] == 0)) return 901;
  const unsigned long long ta = (unsigned long long)p[5], tb = (unsigned long long)p[6];
  Args a{reinterpret_cast<const uint4*>(Wp), reinterpret_cast<const __nv_bfloat16*>(x), out,
         reinterpret_cast<long long*>(p[4]), reinterpret_cast<const uint8_t*>(p[7]),
         (int)p[0], (int)p[1], (int)p[2], (int)p[8],
         (uint32_t)(ta & 0xffffffffull), (uint32_t)(ta >> 32), (uint32_t)(tb & 0xffffffffull), (uint32_t)(tb >> 32)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)p[3], 1, 1);
  cfg.blockDim = dim3(C::NTH, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = S > 1 ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, kern, a);
}

}
"""
_CU_st_async_v4_2 = _CU_st_async_v4.replace('addr', 'raddr').replace('(mbar', '(rbar').replace(' mbar', ' rbar')
_CU_dec_block = """__device__ __forceinline__ void dec_block(uint4 (&A)[4], uint32_t ca, uint32_t t0, uint32_t t1) {
  const uint4 l0 = ld_sh_u4(ca), l1 = ld_sh_u4(ca + 512), c = ld_sh_u4(ca + 1024);
  A[0] = dec8(l0.x, l0.y, c.x, t0, t1);
  A[1] = dec8(l0.z, l0.w, c.y, t0, t1);
  A[2] = dec8(l1.x, l1.y, c.z, t0, t1);
  A[3] = dec8(l1.z, l1.w, c.w, t0, t1);
}
"""
_CU_Cfg = """struct Cfg {
  static constexpr int THREADS = 384;
  static constexpr int CTILE = SS ? 8192 : 6144;
  static constexpr int WSEG = 1536;
  static constexpr int XT = BN * 128;
  static constexpr int SB = XT + 2 * CTILE;
  static constexpr int NJ = BN / 8;
  static constexpr int RECV = NJ * 128 * 16;
  static constexpr int SROW = 144;
  static constexpr int PBMAX = 16384;
  static constexpr int STGR = (232448 - 1024 - RECV - PBMAX - 512) / (SB + 16);
  static constexpr int STGC = (STGR > OKCM8_STGMAX ? OKCM8_STGMAX : STGR) & ~1;
};

"""
_CU_OKCM8_NO_SM90A = """#if OKCM8_NO_SM90A
  asm volatile("trap;");
#else
  using C = Cfg<BN, SS>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int lane = tid & 31;
  uint32_t r_;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r_));
  const int r = (int)r_;
  const int P = a.P;
  int rt, p, rr;
  bool single = false;
  if (a.mode == 1) {
    rt = (int)blockIdx.x / 7;
    const int jj = (int)blockIdx.x - rt * 7 - ((rt * 7) & 1);
    single = jj < 0 || jj > 5;
    p = single ? 3 : (jj >> 1);
    rr = single ? 0 : r;
  } else {
    const int gp = (int)(blockIdx.x >> 1);
    rt = gp / P; p = gp - rt * P; rr = r;
  }
  const int nsrc = P - 1 + a.mode;
  const int srcq = single ? P - 1 : p;
  const uint32_t kr = p == 0 ? a.kr[0] : p == 1 ? a.kr[1] : p == 2 ? a.kr[2] : a.kr[3];
  const int g_lo = (int)(kr & 255u), g_hi = (int)((kr >> 8) & 255u);
  const int c0 = (int)((kr >> 16) & 255u), c1 = (int)(kr >> 24);
  const int nk0 = rr == 0 ? c0 - g_lo : g_hi - c0;
  const int nk1 = rr == 0 ? c1 - g_lo : g_hi - c1;
  const int nb = nk0 > nk1 ? nk0 : nk1;
  const int STG = a.stages;
  const uint32_t recv = base + a.off_recv, pblk = base + a.off_patch, bars = base + a.off_bars;
  const uint32_t pbar = bars + (uint32_t)(16 * STG), rbar = pbar + 8, xbar = pbar + 16;
  unsigned long long* dbg = OKCM8_ST ? a.dbg + (size_t)blockIdx.x * 16 : nullptr;
  const uint64_t t_entry = OKCM8_ST ? gtime() : 0ull;

  if (warp > 8) {
    named_sync(1, 384);
    reg_dec<40>();
    cluster_arrive_rlx();
    return;
  }
  if (warp == 8) {
    const bool l0 = lane == 0;
    asm volatile("{\\n.reg .pred P;\\nsetp.ne.b32 P, %1, 0;\\n@P prefetch.tensormap [%0];\\n}\\n"
                 :: "l"(&tmx), "r"((int)l0) : "memory");
    const uint64_t pw = pol_first(), px = pol_last();
    const uint8_t* w0 = a.Wc + (size_t)(2 * rt) * a.KB * C::CTILE;
    const uint8_t* w1 = w0 + (size_t)a.KB * C::CTILE;
    auto kb_of = [&](int i) { return rr == 0 ? g_lo + i : g_hi - 1 - i; };
    auto issue = [&](int i, int st) {
      const uint32_t fb = bars + 8 * st, sd = base + (uint32_t)(st * C::SB);
      const int kb = kb_of(i);
      if constexpr (OKCM8_NOLOAD) { mbar_arrive_if(fb, l0); return; }
      mbar_expect_tx_p(fb, (uint32_t)(C::XT + (i < nk0 ? C::CTILE : 0) + (i < nk1 ? C::CTILE : 0)), l0);
      if (i < nk0) bulk_g2s_p(sd + C::XT, w0 + (size_t)kb * C::CTILE, C::CTILE, fb, pw, l0);
      if (i < nk1) bulk_g2s_p(sd + C::XT + C::CTILE, w1 + (size_t)kb * C::CTILE, C::CTILE, fb, pw, l0);
      tma2d_p(sd, &tmx, kb * 64, 0, fb, px, l0);
    };
    const int n0 = STG < nb ? STG : nb;
    mbar_init_p(bars, 1, l0);
    mbar_init_p(pbar, 1, l0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    issue(0, 0);
    mbar_expect_tx_p(pbar, (uint32_t)a.pbytes, l0);
    bulk_g2s_p(pblk, a.patch + (size_t)blockIdx.x * a.pbytes, (uint32_t)a.pbytes, pbar, pw, l0);
"""
_CU_mbar_init_p = """#pragma unroll 1
    for (int i = 0; i < STG; ++i) mbar_init_p(bars + 8 * (STG + i), 8, l0);
    mbar_init_p(rbar, 1, l0);
    mbar_init_p(xbar, 1, l0);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx_p(rbar, (uint32_t)C::RECV, l0);
    if (OKCM8_ST && l0) { dbg[0] = t_entry; dbg[1] = gtime(); }
    __syncwarp();
    named_sync(1, 384);
    reg_dec<40>();
    cluster_arrive_rlx();
    int st = 0; uint32_t ph = 0;
"""
_CU___ballot_sync = """#pragma unroll 1
      while (done < nsrc) {
        const unsigned set = __ballot_sync(0xffffffffu, lane < nsrc && ld_acq(fl) != 0u);
        const int pre = __ffs(~set) - 1;
        if (pre > done) {
          asm volatile("fence.proxy.async.global;" ::: "memory");
"""
_CU_mbar_wait_3 = """#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
              mbar_wait(bars + 8 * (STG + st), ph);
              bulk_g2s_p(base + (uint32_t)(st * C::SB), src + c * CH, CH, xbar, pw, l0);
              if (++st == STG) { st = 0; ph ^= 1; }
            }
          }
          done = pre;
        }
        if (++it > (1 << 24)) asm volatile("trap;");
      }
    }
    cluster_wait_acq();
    return;
  }

  named_sync(1, 384);
  reg_inc<232>();
  cluster_arrive_rlx();
  const int h = warp >> 2, wl = warp & 3;
  const int nkh = h == 0 ? nk0 : nk1;
  uint32_t t0 = a.t0, t1 = a.t1;
  asm volatile("" : "+r"(t0), "+r"(t1));
  const uint32_t eidx = pblk + (uint32_t)((h * 4 + wl) * a.nkmax * 16);
  const uint32_t eent = pblk + (uint32_t)(8 * a.nkmax * 16);
  float acc[BN / 2];
"""
_CU_mbar_wait_4 = """#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
  mbar_wait(pbar, 0);
  if (OKCM8_WGOFF > 0 && h == 1) { const long long c0_ = clock64(); while (clock64() - c0_ < OKCM8_WGOFF) {} }
  const uint32_t woff = (uint32_t)(C::XT + h * C::CTILE + wl * C::WSEG + lane * 16);
  long long cyc[4] = {0, 0, 0, 0};
  int st = 0; uint32_t ph = 0;
  int pst0 = -1, pst1 = -1;
  uint32_t rp = eidx;
  uint4 Rn = make_uint4(63u | (63u << 8), 0u, 0u, 0u);
  if constexpr (OKCM8_HMODE != 4 && !SS) { if (nkh > 0) Rn = ld_sh_u4(rp); }
  auto take = [&](int i, uint4 (&L)[3], uint4& R) -> uint32_t {
    long long ck0 = 0;
    if (OKCM8_ST == 2) ck0 = clock64();
    R = Rn;
    if constexpr (OKCM8_HMODE != 4 && !SS) { rp += 16; if (i + 1 < nkh) Rn = ld_sh_u4(rp); }
    if constexpr (!OKCM8_NOWAIT) mbar_wait(bars + 8 * st, ph);
    if (OKCM8_ST == 2) cyc[0] += clock64() - ck0;
    if (OKCM8_ST && (tid & 127) == 0 && i == 0) { dbg[4 + h] = gtime(); if (h == r) dbg[12] = (unsigned long long)clock64(); }
    const uint32_t sd = base + (uint32_t)(st * C::SB);
    if constexpr (OKCM8_HMODE != 4 && !SS) {
      L[0] = ld_sh_u4(sd + woff); L[1] = ld_sh_u4(sd + woff + 512); L[2] = ld_sh_u4(sd + woff + 1024);
    }
    if (++st == STG) { st = 0; ph ^= 1; }
    return sd;
  };
  auto decode = [&](uint4 (&A)[4], const uint4 (&L)[3], const uint4& R) {
    asm volatile("" : "+r"(t0), "+r"(t1));
    if constexpr (OKCM8_HMODE == 2) {
      A[0] = L[0]; A[1] = L[1]; A[2] = L[2]; A[3] = L[0];
    } else {
      uint32_t t0v = t0;
      if constexpr (OKCM8_HMODE != 3) {
        t0v = (R.x & 63u) == (uint32_t)lane ? R.y : t0v;
        t0v = ((R.x >> 8) & 63u) == (uint32_t)lane ? R.z : t0v;
      }
      A[0] = dec8(L[0].x, L[0].y, L[2].x, t0v, t1);
      A[1] = dec8(L[0].z, L[0].w, L[2].y, t0v, t1);
      A[2] = dec8(L[1].x, L[1].y, L[2].z, t0v, t1);
      A[3] = dec8(L[1].z, L[1].w, L[2].w, t0v, t1);
    }
    if constexpr (OKCM8_HMODE != 3) {
      const uint32_t nfb = (R.x >> 16) & 2047u;
      if (nfb) {
        uint32_t ea = eent + R.w * 32u;
"""
_CU_ld_sh_u4 = """#pragma unroll 1
        for (uint32_t e = 0; e < nfb; ++e, ea += 32) {
          const uint4 x0 = ld_sh_u4(ea), x1 = ld_sh_u4(ea + 16);
          fix_one(A, (int)(x0.x & 31u) == lane, (x0.x >> 5) & 3u, x1);
        }
      }
    }
  };
  auto release_prev = [&]() {
    if (pst0 >= 0) mbar_arrive_if(bars + 8 * (STG + pst0), lane == 0);
    if (pst1 >= 0) mbar_arrive_if(bars + 8 * (STG + pst1), lane == 0);
  };
  if constexpr (OKCM8_LEAN && !SS && OKCM8_HMODE == 0 && OKCM8_G == 1 && OKCM8_ST != 2) {
    constexpr int R = C::STGC;
    const uint32_t wb = base + woff;
    const uint64_t db0 = desc_sw128(base);
    uint4 Ra = Rn, Rb = make_uint4(63u | (63u << 8), 0u, 0u, 0u);
    uint4 A0[4], A1[4];
    uint32_t phl = 0;
    int i = 0;
    auto stage = [&](auto sc, uint4 (&A)[4], const uint4& Rc, uint4& Rnx, int ii, bool first) {
      constexpr int sl = decltype(sc)::value;
      if (ii + 1 < nkh) Rnx = ld_sh_u4(rp + (uint32_t)((ii + 1) * 16));
      mbar_wait(bars + 8 * sl, phl);
      if (OKCM8_ST && first && (tid & 127) == 0) { dbg[4 + h] = gtime(); if (h == r) dbg[12] = (unsigned long long)clock64(); }
      const uint32_t ws = wb + (uint32_t)(sl * C::SB);
      const uint4 l0 = ld_sh_u4(ws), l1 = ld_sh_u4(ws + 512), cc = ld_sh_u4(ws + 1024);
      uint32_t t0v = (Rc.x & 63u) == (uint32_t)lane ? Rc.y : t0;
      t0v = ((Rc.x >> 8) & 63u) == (uint32_t)lane ? Rc.z : t0v;
      if constexpr (OKCM8_DEPL) {
        wg_wait<1>();
        if (ii >= 2) mbar_arrive_if(bars + 8 * (STG + (sl + R - 2) % R), lane == 0);
      }
      A[0] = dec8(l0.x, l0.y, cc.x, t0v, t1);
      A[1] = dec8(l0.z, l0.w, cc.y, t0v, t1);
      A[2] = dec8(l1.x, l1.y, cc.z, t0v, t1);
      A[3] = dec8(l1.z, l1.w, cc.w, t0v, t1);
      const uint32_t nfb = (Rc.x >> 16) & 2047u;
      if (nfb) {
        uint32_t ea = eent + Rc.w * 32u;
"""
_CU_t128 = """#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
  if (OKCM8_ST && (tid & 127) == 0) dbg[h == r ? 7 : 6] = gtime();
  if (OKCM8_ST == 1 && (tid & 127) == 0 && h == r) { dbg[13] = (unsigned long long)clock64(); dbg[14] = (unsigned long long)nkh; }
  if (OKCM8_ST == 2 && (tid & 127) == 0 && nkh > 0)
    for (int k = 0; k < 4; ++k) dbg[12 + k] += (unsigned long long)(cyc[k] / nkh) << (32 * h);
  const int t128 = tid & 127;
  if (!single && h != r) {
    cluster_wait_acq();
    const uint32_t rb = mapa(recv, (uint32_t)(1 - r)), rm = mapa(rbar, (uint32_t)(1 - r));
"""
_CU_st_sh_v4 = """#pragma unroll
        for (int j = 0; j < C::NJ; ++j)
          st_sh_v4(recv + (uint32_t)((j * 128 + t128) * 16), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_sync(hb, 128);
        if (t128 == 0) {
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                       :: "l"(dst), "r"(recv), "r"((uint32_t)C::RECV) : "memory");
          asm volatile("cp.async.bulk.commit_group;\\ncp.async.bulk.wait_group 0;" ::: "memory");
          asm volatile("fence.proxy.async.global;" ::: "memory");
          __threadfence();
          atomicExch(a.cnt + (tile * 2 + h) * 4 + srcq, 1u);
        }
      } else {
"""
_CU_OKCM8_NO_SM90A_2 = _CU_OKCM8_NO_SM90A.replace("""
      tma2d_p""", """
      if (OKCM8_AB != 1) tma2d_p""").replace(""";
      if (i < nk1""", """;
      if (OKCM8_AB != 2 && i < nk1""").replace('if (i ', 'if (OKCM8_AB != 2 && i ').replace(')),', '))),').replace(') + (i', """) +
                                                                     (i""").replace(':XT + (', ':XT) + (OKCM8_AB == 2 ? 0 : (').replace('(C', '((OKCM8_AB == 1 ? 0 : C').replace(' 16 ', ' 32 ').replace(' a.mode', ' (MODE == 1)').replace('= 1) {', '= 1 || MODE == 2) {').replace('a.mode', 'MODE')
_CU_mbar_init_p_2 = _CU_mbar_init_p.replace(""";
    asm""", """;
    mbar_init_p(xbar + 8, 1, l0);
    mbar_init_p(xbar + 16, 1, l0);
    asm""")
_CU_mbar_wait_5 = """#pragma unroll 1
    for (int i = STG; i < nb; ++i) {
      mbar_wait(bars + 8 * (STG + st), ph);
      issue(i, st);
      if (++st == STG) { st = 0; ph ^= 1; }
    }
    if (OKCM8_ST && l0) dbg[2] = gtime();
    if (MODE < 2 && !single && P > 1 && p == P - 1 && OKCM8_XB == 2) {
      constexpr int SRC = C::RECV;
      const int jb = nb >= STG ? nb : STG;
"""
_CU_mbar_wait_6 = """#pragma unroll 1
    for (int i = nkh; i < nb; ++i) {
      mbar_wait(bars + 8 * st, ph);
      mbar_arrive_if(bars + 8 * (STG + st), lane == 0);
      if (++st == STG) { st = 0; ph ^= 1; }
    }
    if (OKCM8_HP && OKCM8_XB == 2 && MODE < 2 && P > 1 && p == P - 1 && nsrc > 1) {
      constexpr int SRC = C::RECV;
      const int s0 = nb >= STG ? nb % STG : 0;
      uint32_t sbk[4];
"""
_CU_v0 = """#pragma unroll
          for (int j = 0; j < C::NJ; ++j) {
            const int v0 = j * 2048, k0 = v0 / C::SB, o0 = v0 - k0 * C::SB;
            const int vq = q * SRC + j * 2048, kq = vq / C::SB, oq = vq - kq * C::SB;
            const float4 u = ld_sh_v4(sbk[k0] + (uint32_t)o0), w = ld_sh_v4(sbk[kq] + (uint32_t)oq);
            st_sh_v4(sbk[k0] + (uint32_t)o0, u.x + w.x, u.y + w.y, u.z + w.z, u.w + w.w);
          }
        }
      }
      if (OKCM8_ST && t128 == 0) dbg[27] = gtime();
      named_sync(5, 256);
    }
    return;
  }
  if (!single) {
    cluster_wait_acq();
    mbar_wait_cl(rbar, 0);
    if (OKCM8_ST && t128 == 0) dbg[9] = gtime();
"""
_CU_ld_sh_v4 = """#pragma unroll
    for (int j = 0; j < C::NJ; ++j) {
      const float4 q = ld_sh_v4(recv + (uint32_t)((j * 128 + t128) * 16));
      acc[4 * j] += q.x; acc[4 * j + 1] += q.y; acc[4 * j + 2] += q.z; acc[4 * j + 3] += q.w;
    }
    }
  }
  const int tile = rt;
  if constexpr (MODE == 4) {
    auto epi4 = [&](auto qc) {
      constexpr int Q = decltype(qc)::value, JH = C::NJ / 2, JLO = Q * JH, OLO = (1 - Q) * JH;
      const uint32_t kro = Q == 0 ? a.kr[1] : a.kr[0];
      const int lo_o = (int)(kro & 255u), hi_o = (int)((kro >> 8) & 255u);
      const int c0o = (int)((kro >> 16) & 255u), c1o = (int)(kro >> 24);
      const int nk0o = rr == 0 ? c0o - lo_o : hi_o - c0o, nk1o = rr == 0 ? c1o - lo_o : hi_o - c1o;
      const int nbo = nk0o > nk1o ? nk0o : nk1o;
      const int so = nbo >= STG ? nbo % STG : nbo, sm = nb >= STG ? nb % STG : nb;
      const uint32_t rdst = mapa(base + (uint32_t)(so * C::SB) + (uint32_t)(t128 * 16), (uint32_t)(r ^ 2));
      const uint32_t rsb = mapa(xbar, (uint32_t)(r ^ 2));
      mbar_wait_cl(xbar + 8, 0);
      if (OKCM8_ST && t128 == 0) dbg[16] = gtime();
"""
_CU_launch_4 = """int launch(const void* Wc, const void* x, void* out, const long long* q, cudaStream_t stream) {
  using C = Cfg<BN, SS>;
  static EncodeTiledFn enc = get_encode();
  if (!enc) return 900;
  const int m = (int)q[0], N = (int)q[1], K = (int)q[2], P = (int)q[3], stages = (int)q[4], smem = (int)q[5];
  const int grid = (int)q[6], pbytes = (int)q[10], nkmax = (int)q[11];
  const int mode = (int)q[18];
  if (m < 1 || m > BN || N % 128 || K % 64 || K / 64 > 255 || P < 1 || P > 4 || stages < 2 || mode < 0 || mode > 5 ||
      mode == 3 || mode == 4 || grid != ((mode == 1 || mode == 2) ? (N / 128) * 7 : (N / 128) * 2 * P) ||
      ((mode == 1 || mode == 2) && (P != 3 || grid % 2)) || (mode == 5 && (P != 2 || grid % 4 || BN > 128)) ||
      (mode == 2 && (BN > 128 || 2 * ((C::NJ + 3) / 4) * 8 * C::SROW > C::RECV)) ||
      grid > 132 || pbytes < 16 || pbytes % 16 || smem > 232448)
    return 901;
  const int nsrc = P - 1 + (mode == 1);
  const uint32_t off_recv = (uint32_t)(stages * C::SB);
  const uint32_t off_patch = off_recv + (uint32_t)C::RECV;
  const uint32_t off_bars = off_patch + (uint32_t)pbytes;
  if (1024 + (int)off_bars + 16 * stages + (mode >= 2 ? 40 : 24) > smem) return 902;
  if (C::RECV < BN * C::SROW) return 903;
  if (mode < 2 && P > 1 && stages < 2 * nsrc) return 905;
  if (OKCM8_LEAN && !SS && stages != C::STGC) return 906;
  if (8 * nkmax * 16 > pbytes) return 904;
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)BN};
  cuuint32_t es[2] = {1u, 1u};
  CUresult cr = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 800 + (int)cr;
  CUtensorMap tmo;
  {
    cuuint64_t od[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t os[1] = {(cuuint64_t)N * 2};
    cuuint32_t ob[2] = {64u, (cuuint32_t)(mode == 5 ? BN / 2 : BN)};
    CUresult cr2 = enc(&tmo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out, od, os, ob, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (cr2 != CUDA_SUCCESS) return 850 + (int)cr2;
  }
  auto kern = mode == 5 ? m8k_rs5<BN, SS, 5> : mode == 2 ? m8k_rs<BN, SS, 2> : m8k<BN, SS>;
  const int ki = mode == 5 ? 2 : mode == 2 ? 1 : 0;
  static bool attr[3] = {false, false, false};
  if (!attr[ki]) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 1000 + (int)e;
    attr[ki] = true;
  }
  const unsigned long long tw = (unsigned long long)q[8];
  Args a{};
  a.Wc = reinterpret_cast<const uint8_t*>(Wc); a.out = reinterpret_cast<__nv_bfloat16*>(out);
  a.ws = reinterpret_cast<float4*>(q[12]); a.cnt = reinterpret_cast<unsigned*>(q[13]);
  a.patch = reinterpret_cast<const uint8_t*>(q[9]); a.dbg = reinterpret_cast<unsigned long long*>(q[7]);
  a.m = m; a.N = N; a.KB = K / 64; a.P = P; a.stages = stages; a.pbytes = pbytes; a.nkmax = nkmax; a.mode = mode;
  a.t0 = (uint32_t)(tw & 0xffffffffull); a.t1 = (uint32_t)(tw >> 32);
  for (int i = 0; i < 4; ++i) a.kr[i] = (uint32_t)q[14 + i];
  a.off_recv = off_recv; a.off_patch = off_patch; a.off_bars = off_bars;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(C::THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, kern, tm, tmo, a);
}

}

"""
_CU_Cfg_2 = """struct Cfg {
  static constexpr int S = R_KB / NK;
  static constexpr int WB = CW ? 12288 : 16384;
  static constexpr int XB = BN * 128;
  static constexpr int NSL = (NST > 0 && NST < NK) ? NST : NK;
  static constexpr bool RING = NSL < NK;
  static constexpr bool EXT = NST > 0;
  static constexpr int X_OFF = NSL * WB;
  static constexpr int RECV_OFF = X_OFF + NSL * XB;
  static constexpr int RECV = PAIR ? BN * 128 : 0;
  static constexpr int MERGE_OFF = RECV_OFF + RECV;
  static constexpr int MERGE = CW ? 4 * BN * 64 : 0;
  static constexpr int ESC_OFF = MERGE_OFF + MERGE;
  static constexpr int ESC_MAX = CW ? 4 * 256 * 8 : 0;
  static constexpr int BAR_OFF = ESC_OFF + ESC_MAX;
  static constexpr int SMEM = 1024 + BAR_OFF + 8 * (NK + 3 + (EXT ? 2 * NK : 0)) + 64;
  static constexpr int SROW = 272;
  static constexpr int NCOMP = 4 * TT * S;
  static constexpr int NZ = 4;
  static constexpr int NTHR = CW ? 288 : 256;
  static constexpr int PW = CW ? 8 : 0;
  static constexpr int NTILE = 4 * TT * (PAIR ? 2 : 1);
  static constexpr int CONTRIB = PAIR ? S / 2 : S;
  static constexpr int TOKT = PAIR ? BN / 2 : BN;
  static constexpr int J = BN / 8, JH = PAIR ? J / 2 : J;
  static_assert(BN % 16 == 0 && BN >= 16 && BN <= 256, "BN");
  static_assert(R_KB % NK == 0 && (!PAIR || S % 2 == 0), "slices");
  static_assert(NTILE <= 32 && NTILE % NZ == 0, "counter tiles");
  static_assert(!CW || (!PAIR && TT == 1), "CW 1: no pairs, one token tile");
  static_assert(SMEM <= 232448, "smem");
  static_assert(!EXT || (CW == 0 && NSL >= 2), "ring / ext: CW 0, >= 2 slots");
  static_assert(BN * SROW <= RECV_OFF, "ZM 6 staging (token rows 0..BN-1) stays below the receive area");
};

"""
_CU_OKCRT_NO_SM90A = """#if OKCRT_NO_SM90A
  asm volatile("trap;");
#else
  using C = Cfg<BN, NK, PAIR, TT, CW, NST>;
  constexpr int NTHR = C::NTHR;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int bid = blockIdx.x;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)bid * 16 : nullptr;
  const long long c0 = clk();
  if ((ZM == 4 || ZM == 5 || ZM == 6) && bid >= C::NCOMP) {
    if (dbg && tid == 0) dbg[0] = gtime();
    constexpr int TPZ = C::NTILE / C::NZ;
    const int z = bid - C::NCOMP;
"""
_CU_tile = """#pragma unroll 1
    for (int q = 0; q < TPZ; ++q) {
      const int tile = z * TPZ + q;
      constexpr int HP = PAIR ? 2 : 1;
      const int rt = tile / (TT * HP), tt = (tile / HP) % TT, hh = tile % HP;
      const int t0 = tt * BN + hh * C::TOKT, t1 = min(t0 + C::TOKT, a.m);
      zero_tile(a.out, rt, t0, t1, tid, NTHR);
    }
    __syncthreads();
    if (tid < TPZ) publish(a.ctr + 32 + z * TPZ + tid, a.flags);
    if (dbg && tid == 0) { dbg[10] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
    return;
  }
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int s = bid % C::S, tt = (bid / C::S) % TT, rt = bid / (C::S * TT), kb0 = s * NK;
  const int h = PAIR ? (s & 1) : 0;
  const int tile = (rt * TT + tt) * (PAIR ? 2 : 1) + h;
  const bool zeroer = ZM == 1 && s == h;
  const uint32_t bars = base + (uint32_t)C::BAR_OFF;
  const uint32_t rbar = bars + 8u * NK, ebar = rbar + 8u, xbar = ebar + 8u;
  const uint32_t emp = xbar + 8u;
  const uint32_t fbl = emp + 8u * NK;
  constexpr bool hl = C::EXT && (OPT & 1);
  constexpr bool ph = PAIR && (OPT & 2);
  const bool xsep = !C::RING && (a.flags & 128) != 0;
  if (tid == C::PW * 32) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    for (int i = 0; i < NK; ++i) mbar_init(bars + 8 * i, 1);
    mbar_init(rbar, 1);
    mbar_init(ebar, 1);
    mbar_init(xbar, 1);
    if (C::RING)
      for (int i = 0; i < NK - C::NSL; ++i) mbar_init(emp + 8 * i, 4);
    if (C::EXT)
      for (int i = 0; i < NK; ++i) mbar_init(fbl + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const uint64_t pw = pol_first(), px = pol_last();
    const uint8_t* wsrc = a.Wp + ((size_t)rt * R_KB + kb0) * C::WB;
    const int xt = tt * BN;
    if (CW) {
      const uint32_t eb = (uint32_t)(4 * a.wcap * 8);
      mbar_expect_tx(ebar, eb);
      bulk_g2s(base + (uint32_t)C::ESC_OFF, a.esc + (size_t)bid * 4 * a.wcap, eb, ebar, px);
    }
    if (xsep) {
      mbar_expect_tx(xbar, (uint32_t)(NK * C::XB));
"""
_CU_mbar_expect_tx_2 = """#pragma unroll
      for (int i = 0; i < C::NSL; ++i) {
        if constexpr (hl) {
          mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB / 2 + C::XB));
          mbar_expect_tx(fbl + 8 * i, (uint32_t)(C::WB / 2));
          tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
          bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
          bulk_g2s(base + (uint32_t)(i * C::WB + C::WB / 2), wsrc + (size_t)i * C::WB + C::WB / 2,
                   (uint32_t)(C::WB / 2), fbl + 8 * i, pw);
        } else {
          mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB + C::XB));
          tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
          bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)C::WB, bars + 8 * i, pw);
        }
      }
    }
    if (dbg) {
      uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      dbg[0] = gtime(); dbg[1] = (unsigned long long)(clk() - c0); dbg[9] = sm;
    }
  }
  __syncwarp();
  if (CW) asm volatile("bar.sync 1, 288;" ::: "memory");
  else asm volatile("bar.sync 1, 256;" ::: "memory");
  if (PAIR) cluster_arrive_relaxed();
  if (warp == C::PW) {
    if ((ZM == 1 || ZM == 4 || ZM == 5 || ZM == 6) && lane == 0) {
      const int e = atomicAdd(a.ctr + tile, 1) / C::CONTRIB;
      if (!(a.flags & 16)) mbar_wait(bars + 8 * ((a.flags & 64) ? 0 : NK - 1), 0);
      int v, guard = 0;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.ctr + 32 + tile) : "memory");
        if (++guard > (1 << 24)) asm volatile("trap;");
      } while (v <= e);
      if (dbg) dbg[6] = (unsigned long long)(clk() - c0);
    }
    if (ZM == 1 || ZM == 4 || ZM == 5 || ZM == 6) { __syncwarp(); asm volatile("bar.arrive 2, 160;" ::: "memory"); }
    if (PAIR) { __syncwarp(); cluster_wait_acq(); }
    return;
  }
  if (warp < 4) {
    if (CW) {
      const int hw = warp, g = lane >> 2, t2 = 2 * (lane & 3);
      constexpr int J = C::J;
      float ea[BN / 2];
"""
_CU___syncwarp = """#pragma unroll
      for (int jj = 0; jj < J; ++jj) st_sh_v4(mp + (uint32_t)(jj * 512), ea[4 * jj], ea[4 * jj + 1], ea[4 * jj + 2], ea[4 * jj + 3]);
      __syncwarp();
      if (dbg && lane == 0) dbg[11 + hw] = (unsigned long long)(clk() - c0);
      asm volatile("bar.arrive 6, 256;" ::: "memory");
      return;
    }
    if (C::RING && warp == 1) {
      if (lane == 0) {
        const uint64_t pw = pol_first(), px = pol_last();
        const uint8_t* wsrc = a.Wp + ((size_t)rt * R_KB + kb0) * C::WB;
"""
_CU_sl = """#pragma unroll 1
        for (int i = C::NSL; i < NK; ++i) {
          const int sl = i % C::NSL;
          mbar_wait(emp + 8 * (i - C::NSL), 0);
          if (dbg && i == C::NSL) dbg[13] = (unsigned long long)(clk() - c0);
          if constexpr (hl) {
            mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB / 2 + C::XB));
            mbar_expect_tx(fbl + 8 * i, (uint32_t)(C::WB / 2));
            tma2d(base + (uint32_t)(C::X_OFF + sl * C::XB), &tmx, (kb0 + i) * 64, tt * BN, bars + 8 * i, px);
            bulk_g2s(base + (uint32_t)(sl * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            bulk_g2s(base + (uint32_t)(sl * C::WB + C::WB / 2), wsrc + (size_t)i * C::WB + C::WB / 2,
                     (uint32_t)(C::WB / 2), fbl + 8 * i, pw);
          } else {
            mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB + C::XB));
            tma2d(base + (uint32_t)(C::X_OFF + sl * C::XB), &tmx, (kb0 + i) * 64, tt * BN, bars + 8 * i, px);
            bulk_g2s(base + (uint32_t)(sl * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)C::WB, bars + 8 * i, pw);
          }
        }
        if (dbg) dbg[14] = (unsigned long long)(clk() - c0);
      }
      __syncwarp();
    }
    if (ZM == 1) {
      if (warp == 1) {
      } else if (zeroer) {
        const int t0 = tt * BN + h * C::TOKT, t1 = min(t0 + C::TOKT, a.m);
        zero_tile(a.out, rt, t0, t1, tid - 64, 64);
        __syncwarp();
        asm volatile("bar.sync 3, 64;" ::: "memory");
        if (tid == 64) {
          publish(a.ctr + 32 + tile, a.flags);
          if (dbg) dbg[10] = (unsigned long long)(clk() - c0);
        }
      }
    }
    if (PAIR) { __syncwarp(); cluster_wait_acq(); }
    return;
  }
  const int w = warp - 4, g = lane >> 2, t = lane & 3, ct = tid - 128;
  float acc[BN / 2];
"""
_CU_mbar_wait_7 = """#pragma unroll
    for (int i = 0; i < NK; ++i) {
      mbar_wait(bars + 8 * i, 0);
      if (dbg && tid == 128) {
        if (i == 0) dbg[2] = (unsigned long long)(clk() - c0);
        if (i == NK - 1) dbg[3] = (unsigned long long)(clk() - c0);
      }
      const int sl = i % C::NSL;
      const uint32_t sw = base + (uint32_t)(sl * C::WB), sx = base + (uint32_t)(C::X_OFF + sl * C::XB);
      wg_fence();
      if (ph && i == NK - 1) {
        cluster_wait_acq();
        if (h == 0) {
          mma_split<BN, 1, hl>(acc, sw, sx, fbl + 8 * i);
          wg_wait<1>();
          fence_half<BN, 1>(acc);
          send_half<BN, C::JH, 1>(acc, rbp, rmp, ct);
          wg_wait<0>();
        } else {
          mma_split<BN, 0, hl>(acc, sw, sx, fbl + 8 * i);
          wg_wait<1>();
          fence_half<BN, 0>(acc);
          send_half<BN, C::JH, 0>(acc, rbp, rmp, ct);
          wg_wait<0>();
        }
      } else {
        if constexpr (hl) {
"""
_CU_f32 = """#pragma unroll
      for (int q = 0; q < 4; ++q)
        asm volatile("st.shared.f32 [%0], %1;" :: "r"(base + (uint32_t)((8 * (j0 + jj) + 2 * t + (q & 1)) * C::SROW +
                     (16 * w + g + 8 * (q >> 1)) * 4)), "f"(kept[4 * jj + q]) : "memory");
    asm volatile("bar.sync 4, 128;" ::: "memory");
    const int k0 = j0 * 8, nk = min(JH * 8, a.m - tt * BN - k0);
    for (int i = ct; i < nk * 16; i += 128) {
      const int tk = k0 + (i >> 4), c4 = i & 15;
      const float4 v = ld_sh_v4(base + (uint32_t)(tk * C::SROW + c4 * 16));
      red_v4(a.out + (size_t)(tt * BN + tk) * R_N + rt * 64 + 4 * c4, v.x, v.y, v.z, v.w);
    }
    if (dbg && ct == 0) { dbg[7] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
    return;
  }
  const int b = g & 3, ga = g >> 2;
  const int rowb = rt * 64 + 16 * w + 4 * ga + 8 * (b >> 1);
"""
_CU_launch_5 = """int launch(const void* W, const void* x, void* out, const long long* q, cudaStream_t stream) {
  using C = Cfg<BN, NK, PAIR, TT, CW, NST>;
  static EncodeTiledFn enc = get_encode();
  if (!enc) return 900;
  const int m = (int)q[0], flags = (int)q[3];
  if (m < 1 || m > BN * TT) return 901;
  int* ctr = nullptr;
  if (ZM == 1 || ZM == 4 || ZM == 5 || ZM == 6) {
    if (q[1] <= 0 || (q[1] & 63)) return 905;
    ctr = reinterpret_cast<int*>(reinterpret_cast<char*>(const_cast<void*>(W)) + q[1]);
  }
  const uint2* esc = nullptr;
  int wcap = 0;
  if (CW) {
    if (q[6] <= 0 || (q[6] & 15) || q[7] < 1 || q[7] > 256 || (q[7] * 32) % 16) return 906;
    esc = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(W) + q[6]);
    wcap = (int)q[7];
  }
  if ((reinterpret_cast<uintptr_t>(out) & 15) || (reinterpret_cast<uintptr_t>(x) & 15)) return 903;
  CUtensorMap tm;
  {
    cuuint64_t dims[2] = {(cuuint64_t)(R_KB * 64), (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)R_KB * 64 * 2};
    cuuint32_t box[2] = {64u, (cuuint32_t)BN};
    cuuint32_t es[2] = {1u, 1u};
    CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                     m > 128 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 800 + (int)r;
  }
  auto kern = rtk<BN, NK, PAIR, ZM, TT, CW, NST, OPT>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (e != cudaSuccess) return 1000 + (int)e;
    e = cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    if (e != cudaSuccess) return 1100 + (int)e;
    attr = true;
  }
  if (ZM == 0 && (flags & 2)) {
    cudaError_t e = cudaMemsetAsync(out, 0, (size_t)m * R_N * sizeof(float), stream);
    if (e != cudaSuccess) return 1200 + (int)e;
  }
  const unsigned long long th = (unsigned long long)q[4], tl = (unsigned long long)q[5];
  Args args{reinterpret_cast<const uint8_t*>(W), reinterpret_cast<float*>(out), ctr,
            reinterpret_cast<unsigned long long*>(q[2]), esc, m, flags, wcap,
            (uint32_t)(th & 0xffffffffull), (uint32_t)(th >> 32), (uint32_t)(tl & 0xffffffffull), (uint32_t)(tl >> 32)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C::NCOMP + ((ZM == 4 || ZM == 5 || ZM == 6) ? C::NZ : 0), 1, 1);
  cfg.blockDim = dim3(C::NTHR, 1, 1);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  if (PAIR) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
  }
  return (int)cudaLaunchKernelEx(&cfg, kern, tm, args);
}

}
"""
_CU_dec8f_2 = _CU_dec8f.replace('R12QKA_GV_D', 'F11_D')
_CU_h8 = """F11_D void h8(uint32_t X, uint32_t Y, uint32_t Z, uint32_t T0, uint32_t (&H)[8]) {
  const uint32_t M83 = 0x83838383u, M81 = 0x81818181u, M02 = 0x02020202u;
  H[0] = (rr(X, 3) & M83) | T0;
  H[1] = (rr(X, 6) & M83) | T0;
  H[2] = (rr(Y, 2) & M83) | T0;
  H[3] = (rr(Y, 5) & M83) | T0;
  H[4] = (rr(Z, 2) & M83) | T0;
  H[5] = (rr(Z, 5) & M83) | T0;
  H[6] = (Z & M81) | ((X & M02) | T0);
  H[7] = (Y & M81) | ((rr(X, 31) & M02) | T0);
}
"""
_CU_h2 = """F11_D void h2(uint32_t X, uint32_t Y, uint32_t Z, uint32_t T0, uint32_t& Ha, uint32_t& Hb) {
  const uint32_t M83 = 0x83838383u, M81 = 0x81818181u, M02 = 0x02020202u;
  if constexpr (g == 0) { Ha = (rr(X, 3) & M83) | T0; Hb = (rr(X, 6) & M83) | T0; }
  else if constexpr (g == 1) { Ha = (rr(Y, 2) & M83) | T0; Hb = (rr(Y, 5) & M83) | T0; }
  else if constexpr (g == 2) { Ha = (rr(Z, 2) & M83) | T0; Hb = (rr(Z, 5) & M83) | T0; }
  else { Ha = (Z & M81) | ((X & M02) | T0); Hb = (Y & M81) | ((rr(X, 31) & M02) | T0); }
}
"""
_CU_dec11f = _CU_dec8f_2.replace('lh', 'Ha').replace('hh', 'Hb').replace("""
  uint32_t rot;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
  const uint32_t Ha = (C & 0x87878787u) + T0, Hb = (rot & 0x87878787u) + T0;""", '').replace('T0', 'Hb').replace('C', 'Ha').replace('dec8f', 'dec11f')
_CU_fma_unit12 = """F11_D void fma_unit12(const int4& w0, const int4& w1, const int4& w2, uint32_t T0, uint32_t xu, float (&acc)[NA]) {
  const uint32_t L0[4] = {(uint32_t)w0.x, (uint32_t)w0.y, (uint32_t)w0.z, (uint32_t)w0.w};
  const uint32_t L1[4] = {(uint32_t)w1.x, (uint32_t)w1.y, (uint32_t)w1.z, (uint32_t)w1.w};
  const uint32_t Cw[4] = {(uint32_t)w2.x, (uint32_t)w2.y, (uint32_t)w2.z, (uint32_t)w2.w};
"""
_CU_f_2 = """#pragma unroll
  for (int g = 0; g < 4; ++g) {
    float f[8];
    dec8f(L0[g], L1[g], Cw[g], T0, f);
    const float4 xa = lds4(xu + (uint32_t)(g * 1024)), xc = lds4(xu + (uint32_t)(g * 1024 + 512));
    acc[0 % NA] = fmaf(f[0], xa.x, acc[0 % NA]); acc[1 % NA] = fmaf(f[1], xa.y, acc[1 % NA]);
    acc[2 % NA] = fmaf(f[2], xa.z, acc[2 % NA]); acc[3 % NA] = fmaf(f[3], xa.w, acc[3 % NA]);
    acc[4 % NA] = fmaf(f[4], xc.x, acc[4 % NA]); acc[5 % NA] = fmaf(f[5], xc.y, acc[5 % NA]);
    acc[6 % NA] = fmaf(f[6], xc.z, acc[6 % NA]); acc[7 % NA] = fmaf(f[7], xc.w, acc[7 % NA]);
  }
}
"""
_CU_fma_unit11 = """F11_D void fma_unit11(const int4& w0, const int4& w1, uint32_t X, uint32_t Y, uint32_t Z, uint32_t T0, uint32_t xu,
                      float (&acc)[NA]) {
  const uint32_t L0[4] = {(uint32_t)w0.x, (uint32_t)w0.y, (uint32_t)w0.z, (uint32_t)w0.w};
  const uint32_t L1[4] = {(uint32_t)w1.x, (uint32_t)w1.y, (uint32_t)w1.z, (uint32_t)w1.w};
"""
_CU_esc_round = """F11_D float esc_round(const Esc11& E, uint32_t cnt, int lane, int i, uint32_t src, uint32_t xs0, float acc) {
  if ((uint32_t)(lane + 32 * i) < cnt) {
    const uint32_t e = ldsu(src + (uint32_t)((lane + 32 * i) * 4));
    const float xv = ldsf(xs0 + (e & 0x1fffu) * 4u);
    acc = fmaf(__uint_as_float(e & 0xffff0000u), xv, acc);
    acc = fmaf(-E.c0, xv, acc);
  }
  return acc;
}
"""
_CU_pk = """__global__ void __launch_bounds__(512, 1) pk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                             __nv_bfloat16* __restrict__ out, const uint4* __restrict__ esc, int ecap,
                                             uint32_t T0, Esc11 E, float post) {
  extern __shared__ __align__(16) float xs[];
  constexpr int N = 4096, KU = 8, NA = 2;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row0 = (blockIdx.x * 16 + warp) * 2;
  const uint32_t zero = T0 >> 31;
  int4 w[2][2][3];
  int4 v[2][5];
  int2 cb[2];
  uint32_t ea[2] = {0, 0}, ez[2] = {0, 0};
  const int4* bq = wp + (size_t)(row0 >> 1) * 176 + lane;
  const size_t bstride = (size_t)(N / 2) * 176;
  const uint32_t esm = (uint32_t)__cvta_generic_to_shared(xs) + 32768u + (uint32_t)(warp * 1536);
  if constexpr (FMT == 0) {
"""
_CU_q_2 = """#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint4 q = j ? xx1 : xx0;
    const int c = tid + j * 512;
    reinterpret_cast<float4*>(xs)[2 * c] = make_float4(__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                                       __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u));
    reinterpret_cast<float4*>(xs)[2 * c + 1] = make_float4(__uint_as_float(q.z << 16),
                                                           __uint_as_float(q.z & 0xffff0000u),
                                                           __uint_as_float(q.w << 16),
                                                           __uint_as_float(q.w & 0xffff0000u));
  }
  __syncthreads();
  order_point(T0, out);
  if constexpr (FMT == 1 && (ESM == 2 || ESM == 4 || ESM == 5 || ESM == 6 || ESM == 7)) esc_copy16<3>(E, ea[0], ez[1], lane, esm);
  uint4 e12[2];
  uint32_t e11[2][NE];
  uint32_t cnt[2] = {0, 0};
"""
_CU_esc_round_2 = """#pragma unroll
        for (int r = 0; r < 2; ++r)
          acc[r][1] = esc_round(E, ez[r] - ea[r], lane, u - AP, esm + (ea[r] - ea[0]) * 4u, xs0_, acc[r][1]);
      }
    }
    const uint32_t CX[2] = {(uint32_t)v[cur][4].x, (uint32_t)v[cur][4].w};
    const uint32_t CY[2] = {(uint32_t)v[cur][4].y, (uint32_t)cb[cur].x};
    const uint32_t CZ[2] = {(uint32_t)v[cur][4].z, (uint32_t)cb[cur].y};
"""
_CU_f_3 = """#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float f[8];
        const uint32_t* l0 = reinterpret_cast<const uint32_t*>(&v[cur][2 * r]);
        const uint32_t* l1 = reinterpret_cast<const uint32_t*>(&v[cur][2 * r + 1]);
        uint32_t Ha, Hb;
        if (g == 0) h2<0>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
        else if (g == 1) h2<1>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
        else if (g == 2) h2<2>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
        else h2<3>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
        dec11f(l0[g], l1[g], Ha, Hb, f);
        acc[r][0 % NA] = fmaf(f[0], a.x, acc[r][0 % NA]); acc[r][1 % NA] = fmaf(f[1], a.y, acc[r][1 % NA]);
        acc[r][2 % NA] = fmaf(f[2], a.z, acc[r][2 % NA]); acc[r][3 % NA] = fmaf(f[3], a.w, acc[r][3 % NA]);
        acc[r][4 % NA] = fmaf(f[4], b.x, acc[r][4 % NA]); acc[r][5 % NA] = fmaf(f[5], b.y, acc[r][5 % NA]);
        acc[r][6 % NA] = fmaf(f[6], b.z, acc[r][6 % NA]); acc[r][7 % NA] = fmaf(f[7], b.w, acc[r][7 % NA]);
      }
      if constexpr (OPV & 2) {
        if (u == S0 - 1 && g == 0) {
          qn = __shfl_sync(0xffffffffu, qc, 0);
          if (qn < NP) issue(qn, nx);
          if constexpr (OPV & 1) order_point(T0, out);
        }
      }
    }
  }
  float zs[2];
"""
_CU_R10RO_RT_NO_SM90A = _CU_OKCRT_NO_SM90A.replace(""";
  if""", """;
  if (dbg && tid == 0) dbg[15] = gtime();
  if""").replace('OKCRT_NO_SM90A', 'R10RO_RT_NO_SM90A')
_CU_tile_2 = _CU_tile.replace("""
    if (CW) {
      const uint32_t eb = (uint32_t)(4 * a.wcap * 8);
      mbar_expect_tx(ebar, eb);
      bulk_g2s(base + (uint32_t)C::ESC_OFF, a.esc + (size_t)bid * 4 * a.wcap, eb, ebar, px);
    }
    if (xsep) {
      mbar_expect_tx(xbar, (uint32_t)(NK * C::XB));""", '').replace("""WB;
    const""", """WB;
        const size_t wstp = (a.flags & 1024) ? (size_t)4 * C::S * C::WB : (size_t)C::WB;
        const""").replace(' = a', ' = (a.flags & 1024) ? a.Wp + ((size_t)rt * C::S + s) * C::WB : a').replace("""();
    const """, """();
        const """).replace(' pol_last', ' (a.flags & 8192) ? pol_normal() : pol_last').replace(' = pol_first', ' = (a.flags & 4096) ? pol_normal() : pol_first').replace(""";
    const""", """;
      }
      asm volatile("bar.sync 5, 128;" ::: "memory");
      if (lane == 0) {
        const""").replace("""");
    asm """, """");
        asm """).replace(""";
    asm""", """;
        asm""").replace("""EXT)
      for""", """EXT)
          for""").replace("""4);
    if """, """4);
        if """).replace(""")
      for""", """)
          for""").replace("""1);
    if """, """1);
        if """).replace("""1);
    mbar_init(xbar""", """1);
        mbar_init(xbar""").replace("""1);
    mbar_init(ebar""", """1);
        mbar_init(ebar""").replace(""";
    mbar_init""", """;
        mbar_init""").replace(""";
    for""", """;
        for""").replace("""{
    asm""", """{
        asm""").replace('C::PW * 32', '0').replace("""
  if""", """
  if constexpr ((OPT & 128) != 0 && CW == 0) {
    if (warp < 4) {
      if""")
_CU_mbar_expect_tx_3 = """#pragma unroll 1
        for (int i = warp; i < C::NSL; i += 4) {
          mbar_expect_tx(bars + 8 * i, (uint32_t)(((OPT & 16) ? 0 : C::WB) + ((OPT & 8) ? 0 : C::XB)));
          if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
          if constexpr (!(OPT & 16)) {
            if (a.flags & 65536) {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
              bulk_g2s(base + (uint32_t)(i * C::WB + C::WB / 2), wsrc + (size_t)i * wstp + C::WB / 2, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            } else {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C::WB, bars + 8 * i, pw);
            }
          }
        }
        if (dbg && warp == 0) {
          uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
          dbg[0] = gtime(); dbg[1] = (unsigned long long)(clk() - c0); dbg[9] = sm;
        }
      }
    }
  } else if (tid == C::PW * 32) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    for (int i = 0; i < NK; ++i) mbar_init(bars + 8 * i, (C::WRES && i >= C::NSL) ? 2 : 1);
    mbar_init(rbar, 1);
    mbar_init(ebar, 1);
    mbar_init(xbar, 1);
    if (C::RING)
      for (int i = 0; i < NK - C::NSL; ++i) mbar_init(emp + 8 * i, 4);
    if (C::EXT)
      for (int i = 0; i < NK; ++i) mbar_init(fbl + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const uint64_t pw = (a.flags & 4096) ? pol_normal() : pol_first(), px = (a.flags & 8192) ? pol_normal() : pol_last();
    const uint8_t* wsrc = (a.flags & 1024) ? a.Wp + ((size_t)rt * C::S + s) * C::WB : a.Wp + ((size_t)rt * R_KB + kb0) * C::WB;
        const size_t wstp = (a.flags & 1024) ? (size_t)4 * C::S * C::WB : (size_t)C::WB;
    const int xt = tt * BN;
    if (CW) {
      const uint32_t eb = (uint32_t)(4 * a.wcap * 8);
      mbar_expect_tx(ebar, eb);
      bulk_g2s(base + (uint32_t)C::ESC_OFF, a.esc + (size_t)bid * 4 * a.wcap, eb, ebar, px);
    }
    if (xsep) {
      mbar_expect_tx(xbar, (uint32_t)(NK * C::XB));
"""
_CU_launch_6 = _CU_launch_5.replace("""

}
""", """

""").replace(' CU_TENSOR_MAP_L2_PROMOTION_L2_256B', ' (flags & 32768) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B').replace('m > 128', '(flags & 2048)')
_CU_f32_2 = """#pragma unroll
    for (int q = 0; q < 4; ++q)
      asm volatile("st.shared.f32 [%0], %1;" :: "r"(stg + (uint32_t)((8 * (j0 + jj) + 2 * t + (q & 1)) * C::SROW +
                   (16 * w + g + 8 * (q >> 1)) * 4)), "f"(kept[4 * jj + q]) : "memory");
  asm volatile("bar.sync 4, 128;" ::: "memory");
  const int k0 = j0 * 8, nk = min(JH * 8, a.m - PH * BN - k0);
  for (int i = ct; i < nk * 16; i += 128) {
    const int tk = k0 + (i >> 4), c4 = i & 15;
    const float4 v = ld_sh_v4(stg + (uint32_t)(tk * C::SROW + c4 * 16));
    red_v4(a.out + (size_t)(PH * BN + tk) * R_N + rt * 64 + 4 * c4, v.x, v.y, v.z, v.w);
  }
}

"""
_CU_mbar_expect_tx_4 = """#pragma unroll
      for (int i = 0; i < NK; ++i) {
        mbar_expect_tx(bars + 8 * i, (uint32_t)(((OPT & 16) ? 0 : C::WB) + ((OPT & 8) ? 0 : C::XB)));
        mbar_expect_tx(bars + 8 * (NK + i), (uint32_t)((OPT & 8) ? 0 : C::XB));
        if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, 0, bars + 8 * i, px);
        if constexpr (!(OPT & 16)) {
            if (a.flags & 65536) {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
              bulk_g2s(base + (uint32_t)(i * C::WB + C::WB / 2), wsrc + (size_t)i * wstp + C::WB / 2, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            } else {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C::WB, bars + 8 * i, pw);
            }
          }
        if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + C::PX + i * C::XB), &tmx, (kb0 + i) * 64, BN, bars + 8 * (NK + i), px);
      }
    } else {
"""
_CU_mbar_wait_8 = """#pragma unroll
  for (int i = 0; i < NK; ++i) {
    mbar_wait(bars + 8 * i, 0);
    if (dbg && tid == 128 && i == 0) dbg[2] = (unsigned long long)(clk() - c0);
    const uint32_t sw = base + (uint32_t)(i * C::WB), sx = base + (uint32_t)(C::X_OFF + i * C::XB);
    wg_fence();
    if constexpr (!(OPT & 4)) {
"""
_CU_launch_p = _CU_launch_6.replace("""

""", """

} }

""").replace("""1;
  }
  """, """1;
  """).replace(""";
    cfg""", """;
  cfg""").replace("""cudaLaunchAttributeClusterDimension;
    at""", """cudaLaunchAttributeClusterDimension;
  at""").replace("""if (PAIR) {
    """, '').replace(' 6) ?', ' 6 ?').replace('(ZM == 4 || ZM == 5 || ', '').replace("""wcap,
            (uint32_t)(th & 0xffffffffull), (uint32_t)(th >> 32), (uint32_t)(tl & 0xffffffffull), (uint32_t)(tl >> 32)""", '0, 0u, 0u, 0u, 0u').replace(' esc,', ' nullptr,').replace("""  if (ZM == 0 && (flags & 2)) {
    cudaError_t e = cudaMemsetAsync(out, 0, (size_t)m * R_N * sizeof(float), stream);
    if (e != cudaSuccess) return 1200 + (int)e;
  }
  const unsigned long long th = (unsigned long long)q[4], tl = (unsigned long long)q[5];
""", '').replace('PAIR, ZM, TT, CW, NST', 'ZM').replace('rtk', 'rtp').replace("""
  }
  const uint2* esc = nullptr;
  int wcap = 0;
  if (CW) {
    if (q[6] <= 0 || (q[6] & 15) || q[7] < 1 || q[7] > 256 || (q[7] * 32) % 16) return 906;
    esc = reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(W) + q[6]);
    wcap = (int)q[7];
  }""", '').replace(""";
    ctr""", """;
  int* ctr""").replace("""int* ctr = nullptr;
  if (ZM == 1 || ZM == 4 || ZM == 5 || ZM == 6) {
    """, '').replace(' TT)', ' BN)').replace(' BN ', ' 2 ').replace(', PAIR, TT, CW, NST', '').replace('Cfg', 'PCfg').replace('launch', 'launch_p')
_CU_ol_mma128 = """R10RO_OD void ol_mma128(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));
}
"""
_CU_ol_launch_t = """int ol_launch_t(const void* x,const void* w,void* out,int m,cudaStream_t stream,int so=0) {
  constexpr int T=BN*TW,R=PACK==2?32:64;
  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW,XCP>;
  static bool configured=false;
  if(!configured) {
    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
    configured=true;
  }
  if (m < 1 || m > 256) return 901;
  CUtensorMap tw,tx;
  int rc=ol_map(&tw,w,8192,64,BK,PACK==2);if(rc)return rc;
  rc=ol_map(&tx,x,m,T,XCP==3?64:BK);if(rc)return rc;
  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m,so,(const uint8_t*)x);
  return int(cudaGetLastError());
}
} }

"""
_CU_mma = """R11QKA_D void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

"""
_CU_dec_old = """R11QKA_D void dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = prmt(T0, T1, cm);
  const uint32_t hhi = prmt(T0, T1, cm >> 16);
  a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
"""
_CU_dec_diet = """R11QKA_D void dec_diet(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = prmt(L0, low_high, 0x5140u);
  a[1] = prmt(L0, low_high, 0x7362u);
  a[2] = prmt(L1, high_high, 0x5140u);
  a[3] = prmt(L1, high_high, 0x7362u);
}
"""
_CU_k1 = """__global__ void __launch_bounds__(NTMAX) k1(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0,
    uint32_t T1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = Fmt<FMT>::NL;
  constexpr bool C12 = FMT == 1;
  constexpr bool PUSH = RED == 2 || RED == 3 || RED == 5;
  constexpr bool XU = OPT & OPT_XU, WFIRST = OPT & OPT_WFIRST;
  static_assert(RED == 2 || RED == 3 || RED == 5, "k1 end games: 2, 3, 5");
  static_assert(RED != 5 || MT == 1, "k1 RED 5 (BUNDLE_QKV owner path) is MT 1 only");
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
  const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
  const int S = CS ? CS : gridDim.y;
  const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
  const int G = GX * S * NW;
  const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
  const int rt0 = (blockIdx.x * WR + wr) * RT;
  const int c0 = (blockIdx.y * WK + wk) * KU;
  const int TV = min(4 * MT, (m + 1) >> 1);
  const uint32_t bar = smem_u32(&s_bar);

  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto loadw = [&](int slot, int s) {
"""
_CU_rank = """#pragma unroll
    for (int s = 0; s < ST; ++s) loadw(s, s);
  }

  uint32_t rank = 0;
  if constexpr (PUSH) {
    rank = cta_rank();
    if constexpr (RED == 5) {
      if (tid == 0) mbar_init(bar, 1);
      __syncthreads();
      if (tid == 0) {
        const int parts = (S - 1) * NW;
        mbar_expect(bar, parts * RT * TV * 128u / S);
        fence_init();
      }
    } else {
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        mbar_init(bar, 1);
        mbar_expect(bar, parts * RT * TV * 128u);
        fence_init();
      }
    }
    cl_arrive();
  }

  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (C12) my_e = lde(esc + (size_t)gw * 32 + lane);

  if constexpr (WFIRST) {
"""
_CU_b = """#pragma unroll
        for (int n = 0; n < MT; ++n) {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
      }
      if (si + ST < KU) load(s, si + ST);
      order_point<OPT>(m, outp);
      if constexpr (C12) {
"""
_CU_acc = """#pragma unroll
          for (int q = 0; q < 4; ++q) mma(acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    }
  }

  const float (&r)[RT][MT][4] = acc;
  const int RB = WR * RT * 16;
  const int row0 = blockIdx.x * RB;
  auto emit_compact = [&](int idx, float4 v) {
    const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
    const float vv[4] = {v.x, v.y, v.z, v.w};
"""
_CU_idx_3 = """#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const int idx = ((wr * RT + j) * TV + t) * 8 + g;
        push(idx, rank * WK + wk, make_float4(r[j][0][0], r[j][0][1], r[j][0][2], r[j][0][3]));
      }
    }
    __syncthreads();
    wait_bar(bar);
    reduce(recv, OWN, S * WK, OWN, tid, nt, [&](int idx, float4 v) { emit_compact(rank * OWN + idx, v); });
  } else {
    const int NIc = WR * RT * TV * 8;
    const int t = lane & 3, g = lane >> 2;
    float4* recv = reinterpret_cast<float4*>(smem);
    if constexpr (RED == 2) {
      cl_wait();
      if (t < TV) {
        const uint32_t rbar = mapa(bar, 0);
"""
_CU_part = """#pragma unroll
          for (int n = 0; n < MT; ++n)
            if (n * 4 + t < TV)
              part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
      }
      __syncthreads();
      cl_wait();
      const uint32_t rbar = mapa(bar, 0);
      reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
        float4* dst = recv + (size_t)rank * NIc + idx;
        if (rank == 0) *dst = v;
        else st_async4(mapa(smem_u32(dst), 0), v, rbar);
      });
      if (rank != 0) return;
      __syncthreads();
      wait_bar(bar);
      reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
    }
  }
}

"""
_CU_min = """#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const int r = min(n * 8 + (lane >> 2), m - 1), q0 = 2 * (lane & 3);
          const uint32_t ra = xb + (uint32_t)(r * 128);
          const uint4 z0 = lds16(ra + (uint32_t)((q0 ^ (r & 7)) << 4)), z1 = lds16(ra + (uint32_t)(((q0 + 1) ^ (r & 7)) << 4));
          b[n][0] = z0.x; b[n][1] = z0.y; b[n][2] = z0.z; b[n][3] = z0.w;
          b[n][4] = z1.x; b[n][5] = z1.y; b[n][6] = z1.z; b[n][7] = z1.w;
        }
        __syncwarp();
      }
      if (si + ST < KU) load(s, si + ST);
      else if constexpr (XM == 1) cp_commit();
      order_point<OPT>(m, outp);
      if constexpr (EARLYW) {
        if (si == 0) cl_wait();
      }
      if constexpr (C12) {
"""
_CU_launch_k1 = """static int launch_k1(const int4* wp, const __nv_bfloat16* x, void* out, const uint32_t* esc, int m, int N, int K,
                     uint32_t T0, uint32_t T1, int pol, cudaStream_t stream, Info* info) {
  static int max_dyn = -1;
  auto kern = k1<FMT, MT, RT, ST, RED, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, DEC, OPT>;
  return launch_common(kern, false, FMT, MT, RT, ST, RED, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, wp, x, out, esc, m, N, K,
                       T0, T1, pol, stream, max_dyn, info);
}

"""
_CU_R11QKA_NO_TWINS = """#ifndef R11QKA_NO_TWINS
  switch (v) {
    case 0: return R11QKA_K1(0, 2, 2, 0, 2, 0);
    case 1: return R11QKA_K1(0, 2, 5, 8, 5, 0);
    case 2: return R11QKA_K1(0, 2, 2, 8, 0, 0);
    case 4: pol = 0; return R11QKA_K2(0, 1, 5, 6, 7, 2, 0);
    case 5: return R11QKA_K2(0, 1, 3, 0, 7, 5, 0);
    default: return -98;
  }
#else
  (void)pol;
  return -97;
#endif
}
"""
_CU_accs = """#pragma unroll
  for (int i = 1; i < NA; ++i) acc[0] += acc[i];
  float accs = acc[0];
  if (e.x != 0xffffffffu) {
    const float xv = ldsf((uint32_t)__cvta_generic_to_shared(xs) + e.x * 4u);
    accs = fmaf(__uint_as_float(e.y << 16), xv, accs);
    accs = fmaf(-__uint_as_float(e.z << 16), xv, accs);
  }
"""
_CU_launch_7 = _CU_launch.replace("""

}
""", """

}
}

""").replace('T0, N', 'T0').replace('<N', '<2304').replace(', XS, DB, XO, XF, EPF, C11, PF', '').replace(', int N', '')
_CU_r11qka_run = """void r11qka_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "r11qka: W must be cuda uint8");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "r11qka: x");
  if (variant < 1000) {
    TORCH_CHECK(p.size() >= 4, "r11qka: params");
    const bool query = variant < 0;
    const int v = query ? (int)(-1 - variant) : (int)variant;
    const int fmt = (int)p[0];
    TORCH_CHECK(fmt == 1, "r11qka: 12-bit packs only");
    TORCH_CHECK((int)p[3] == 1, "r11qka: pack kind");
    const int m = (int)x.size(0), K = (int)x.size(1);
    int N = 2304;
    if (!query) {
      TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.dim() == 2 &&
                      out.size(0) == m, "r11qka: out");
      N = (int)out.size(1);
    } else {
      TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == torch::kInt64 && out.numel() >= 8, "r11qka: query out");
    }
    TORCH_CHECK(N == 2304 && K == 8192, "r11qka: qkv_gate only (N 2304, K 8192)");
    const int64_t esc_off = p[1];
    const int64_t units = (int64_t)(N / 16) * (K / 64);
    const int64_t wbytes = units * 1536;
    TORCH_CHECK(esc_off == wbytes && W.numel() >= wbytes + units / 8 * 32 * 4, "r11qka: W size / offset");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "r11qka: x alignment");
    const uint8_t* base = W.data_ptr<uint8_t>();
    const int4* wp = reinterpret_cast<const int4*>(base);
    const uint32_t* ep = reinterpret_cast<const uint32_t*>(base + esc_off);
    const uint64_t t01 = (uint64_t)p[2];
    const uint32_t T0 = (uint32_t)(t01 & 0xffffffffu), T1 = (uint32_t)(t01 >> 32);
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    r11qka::kq::Info info{};
    const int rc = r11qka::kq::dispatch(v, fmt, wp, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                        query ? nullptr : out.data_ptr(), ep, m, N, K, T0, T1, st,
                                        query ? &info : nullptr);
    TORCH_CHECK(rc == 0, "r11qka: variant ", v, " m ", m, " rc ", rc);
    if (query) {
      int64_t* o = out.data_ptr<int64_t>();
      o[0] = info.regs; o[1] = info.local; o[2] = info.static_smem; o[3] = info.dyn_smem;
      o[4] = info.clusters; o[5] = info.ctas_per_sm; o[6] = info.threads; o[7] = info.grid;
    }
    return;
  }
  if (variant >= 2000 && variant < 3000) {
    TORCH_CHECK(p.size() >= 3, "r11qka: gv params");
    TORCH_CHECK(x.size(0) == 1 && x.size(1) == 8192, "r11qka: gv is qkv_gate m1 only");
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.numel() == 2304, "r11qka: gv out");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "r11qka: x alignment");
    const int64_t eoff = p[0];
    const int ecap = (int)p[1];
    TORCH_CHECK(eoff == (int64_t)2304 * 8192 * 3 / 2 && ecap >= 1 && ecap <= 32 &&
                    W.numel() >= eoff + (int64_t)2304 * ecap * 16, "r11qka: gv W size / escapes");
    const uint8_t* base = W.data_ptr<uint8_t>();
    const int4* wp = reinterpret_cast<const int4*>(base);
    const uint4* esc = reinterpret_cast<const uint4*>(base + eoff);
    const uint32_t T0 = (uint32_t)p[2];
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    int rc = -1;
    switch ((int)variant) {
      case 2002: rc = r11qka::gv::launch<1, 18, 1, 2>(wp, xp, o, esc, ecap, T0, st); break;
      default: break;
    }
    TORCH_CHECK(rc == 0, "r11qka: gv variant ", variant, " rc ", rc);
    return;
  }
  TORCH_CHECK(false, "r11qka: variant ", variant, " not in this delivery");
}
"""
_CU_launch_8 = _CU_launch_5.replace("""

}
""", """

}

""").replace("""
                     m > 128 ? CU_TENSOR_MAP_L2_PROMOTION_NONE :""", '')
_CU_c12_dec = """__device__ __forceinline__ uint4 c12_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T) {
  uint32_t rot;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
  const uint32_t hl = (C & 0x87878787u) + T;
  const uint32_t hh = (rot & 0x87878787u) + T;
  return make_uint4(prmt(L0, hl, 0x5140u), prmt(L0, hl, 0x7362u), prmt(L1, hh, 0x5140u), prmt(L1, hh, 0x7362u));
}
"""
_CU_R11RTM_RD_NO_SM90A = """#if R11RTM_RD_NO_SM90A
  asm volatile("trap;");
#else
  using C = Cfg<BN, NWG, KS, FMT, EG>;
  constexpr int NB = C::NB, KC = C::KC, S = C::S, J = C::J, XBLK = C::XBLK;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, wg = tid >> 7, T = tid & 127;
  const int bid = blockIdx.x;
  if constexpr (EG == 3) {
    if (bid >= C::NCOMP) {
      const int z = bid - C::NCOMP;
      for (int i = tid; i < a.m * 16; i += C::NT)
        stg4(a.out + (size_t)(i >> 4) * 256 + z * 64 + 4 * (i & 15), 0.f, 0.f, 0.f, 0.f);
      __syncthreads();
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(a.ctr + 32 + z) : "memory");
      return;
    }
  }
  const int s = bid % S, rt = bid / S;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)bid * 8 : nullptr;
  if (dbg && tid == 0) dbg[0] = gtime();
  const int kstep0 = s * (KC / 16) + wg * KS;
  const uint32_t xs = sbase + (uint32_t)(wg * NB * XBLK);
  constexpr int NLD = FMT ? 3 * KS / 2 : 2 * KS;
  uint4 R[NLD];
  {
    const uint8_t* wp = FMT ? a.Wp + ((size_t)(rt * 256 + kstep0 / 2) * 3) * 2048 + (size_t)T * 16
                            : a.Wp + ((size_t)(rt * 512 + kstep0) * 2) * 2048 + (size_t)T * 16;
"""
_CU_v0_2 = """#pragma unroll
    for (int j = 0; j < J; ++j) {
      const float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];
      const float own = sel4(v0, v1, v2, v3, bb);
      const float x1 = __shfl_xor_sync(0xffffffffu, sel4(v0, v1, v2, v3, bb ^ 1), 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, sel4(v0, v1, v2, v3, bb ^ 2), 8);
      const float x3 = __shfl_xor_sync(0xffffffffu, sel4(v0, v1, v2, v3, bb ^ 3), 12);
      const float r0 = bb == 0 ? own : bb == 1 ? x1 : bb == 2 ? x2 : x3;
      const float r1 = bb == 1 ? own : bb == 0 ? x1 : bb == 3 ? x2 : x3;
      const float r2 = bb == 2 ? own : bb == 3 ? x1 : bb == 0 ? x2 : x3;
      const float r3 = bb == 3 ? own : bb == 2 ? x1 : bb == 1 ? x2 : x3;
      const int tok = 8 * j + 2 * t4 + (bb & 1);
      if (tok < a.m) red4(a.out + (size_t)tok * 256 + rowb, r0, r1, r2, r3);
    }
    if (dbg && tid == 0) dbg[6] = gtime();
  }
#endif
}

"""
_CU_mma16816_2 = """__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
"""
_CU_msk = """__global__ void __launch_bounds__(EG == 3 ? 288 : 256, 1) msk(const Args a) {
  constexpr int S = 8, NW = 256;
  __shared__ __align__(16) float red[8][NT8][32][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int bid = blockIdx.x, s = bid % S, rt = bid / S;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)bid * 8 : nullptr;
  if (dbg && tid == 0) dbg[0] = gtime();
  if constexpr (EG == 3) {
    if (tid >= NW) {
      int epoch = 0;
      if (HF == 0 && tid == NW) epoch = atomicAdd(a.ctr + rt, 1) / S;
      if (s == 0) {
        for (int i = tid - NW; i < a.m * 4; i += 32)
          stg4(a.out + (size_t)(i >> 2) * 256 + rt * 16 + 4 * (i & 3), 0.f, 0.f, 0.f, 0.f);
        __syncwarp();
        if (tid == NW) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(a.ctr + 32 + rt) : "memory");
      }
      int old = 0;
      if (HF == 1 && tid == NW) old = atomicAdd(a.ctr + rt, 1);
      if (HF == 1) { __syncwarp(); asm volatile("bar.arrive 5, %0;" :: "n"(NW + 32) : "memory"); }
      if (HF == 1 && tid == NW) epoch = old / S;
      if (tid == NW) {
        int v, guard = 0;
        do {
          v = ld_acq_s32(a.ctr + 32 + rt);
          if (++guard > (1 << 24)) asm volatile("trap;");
        } while (v <= epoch);
        if (dbg) dbg[5] = gtime();
      }
      __syncwarp();
      asm volatile("bar.arrive 3, 64;" ::: "memory");
      return;
    }
  }
  if constexpr (EG == 3 && HF == 1) asm volatile("bar.sync 5, %0;" :: "n"(NW + 32) : "memory");
  const uint8_t* wp = a.Wp + (size_t)(rt * 256 + s * 32 + warp * 4) * 2048 + (size_t)lane * 16;
  const uint16_t* xp = a.x + (size_t)g * 8192 + (size_t)(s * 1024 + warp * 128) + 8 * t;
  uint4 A[16], B[4][NT8];
"""
_CU_launch_9 = _CU_launch_14
_CU_r11rtm_run = """void r11rtm_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(1) == 8192,
              "r11rtm: x must be cuda bf16 [m, 8192] contiguous");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous() && out.size(1) == 256 &&
              out.size(0) == x.size(0), "r11rtm: out must be cuda fp32 [m, 256] contiguous");
  TORCH_CHECK(W.is_cuda() && W.is_contiguous(), "r11rtm: W");
  const int m = (int)x.size(0);
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  long long q[16] = {0};
  q[0] = m;
  for (size_t i = 0; i < p.size() && i < 7; ++i) q[1 + i] = p[i];
  for (size_t i = 0; i < p.size() && i < 8; ++i) q[8 + i] = p[i];
  int rc = -1;
  switch ((int)variant) {
    case 0: rc = r11rtm::rt::launch<16,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = r11rtm::rt::launch<32,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4: rc = r11rtm::sk::launch<1,2,4,16,true,8,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: TORCH_CHECK(m == 1, "rr_scalar: m 1"); rc = r11rtm::rs1::rr_scalar((int64_t)W.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), m, (int64_t)s, 0); break;
    case 100: rc = r11rtm::ms::launch<1,3,0>(reinterpret_cast<const uint8_t*>(W.data_ptr()), x.data_ptr(), out.data_ptr<float>(), m, q + 8, s); break;
    case 84: rc = r11rtm::fi::launch<16,4,0,6,1,0,0,0,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 85: rc = r11rtm::fi::launch<32,4,0,6,1,0,0,0,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: TORCH_CHECK(false, "r11rtm: unknown variant ", variant);
  }
  TORCH_CHECK(rc == 0, "r11rtm: launch failed: variant ", variant, " rc ", rc);
}
"""
_CU_dd_cap2_b_cpssm_mma = _CU_mma.replace(' mma', ' dd_cap2_b_cpssm_mma').replace('R11QKA_D', 'R12RSB_CPSSD')
_CU_dd_cap2_b_cpssm_dec = _CU_dec_diet.replace('prmt', 'dd_cap2_b_cpssm_prmt').replace("""}
""", """}

""").replace('uint32_t*', 'uint32_t T1, uint32_t*').replace('dec_diet', 'dd_cap2_b_cpssm_dec').replace('R11QKA_D', 'R12RSB_CPSSD')
_CU_rs_patch_ubrx16 = """R12RSB_CPSSD void rs_patch_ubrx16(uint32_t (&A)[16], uint32_t e, uint32_t lane) {
  const uint32_t reg = (e >> 8) & 31u;
  if (reg >= 16u) return;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
  const uint32_t xl = (((e >> 13) & 31u) == lane) ? xr : 0u;
  asm volatile(
      "{\\n\\t"
      "rs_us: .branchtargets rs_u0, rs_u1, rs_u2, rs_u3, rs_u4, rs_u5, rs_u6, rs_u7, rs_u8, rs_u9, rs_u10, rs_u11, rs_u12, rs_u13, rs_u14, rs_u15;\\n\\t"
      "brx.idx.uni %16, rs_us;\\n\\t"
      "rs_u0: xor.b32 %0, %0, %17; bra.uni rs_ud;\\n\\t"
      "rs_u1: xor.b32 %1, %1, %17; bra.uni rs_ud;\\n\\t"
      "rs_u2: xor.b32 %2, %2, %17; bra.uni rs_ud;\\n\\t"
      "rs_u3: xor.b32 %3, %3, %17; bra.uni rs_ud;\\n\\t"
      "rs_u4: xor.b32 %4, %4, %17; bra.uni rs_ud;\\n\\t"
      "rs_u5: xor.b32 %5, %5, %17; bra.uni rs_ud;\\n\\t"
      "rs_u6: xor.b32 %6, %6, %17; bra.uni rs_ud;\\n\\t"
      "rs_u7: xor.b32 %7, %7, %17; bra.uni rs_ud;\\n\\t"
      "rs_u8: xor.b32 %8, %8, %17; bra.uni rs_ud;\\n\\t"
      "rs_u9: xor.b32 %9, %9, %17; bra.uni rs_ud;\\n\\t"
      "rs_u10: xor.b32 %10, %10, %17; bra.uni rs_ud;\\n\\t"
      "rs_u11: xor.b32 %11, %11, %17; bra.uni rs_ud;\\n\\t"
      "rs_u12: xor.b32 %12, %12, %17; bra.uni rs_ud;\\n\\t"
      "rs_u13: xor.b32 %13, %13, %17; bra.uni rs_ud;\\n\\t"
      "rs_u14: xor.b32 %14, %14, %17; bra.uni rs_ud;\\n\\t"
      "rs_u15: xor.b32 %15, %15, %17;\\n\\t"
      "rs_ud:\\n\\t"
      "}"
      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]), "+r"(A[8]),
        "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
      : "r"(reg), "r"(xl));
}

"""
_CU_dd_cap2_b_cpssm_reduce = _CU_dd_cap2_b_cpssm_reduce_2
_CU_dd_cap2_b_cpssm_gemv = """__global__ void __launch_bounds__(NTMAX, (XV & 32) ? 2 : 0) dd_cap2_b_cpssm_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0, uint32_t T1,
    uint32_t U0, uint32_t U1) {
  const int m = CM ? CM : m_arg;
  const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
  const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
  constexpr int NL = CpsSmFmt<FMT>::NL, NA = CpsSmFmt<FMT>::NA;
  constexpr bool C12 = FMT == 1 || FMT == 3;
  constexpr bool HILO = FMT >= 2;
  constexpr bool NOMMA = DIAG & 1, NOX = DIAG & 2, NORED = DIAG & 4, RO = DIAG & 8, EMPTY = DIAG & 16;
  constexpr bool RO_STORE = DIAG & 32, RO_CODE = DIAG & 64, NOSTORE = DIAG & 128;
  constexpr bool PUSH = (RED == 2 || RED == 3) && !NORED && !RO && !EMPTY;
  using OutT = typename std::conditional<HILO, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar;
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  if constexpr (EMPTY) {
    return;
  } else {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = CWR ? CWR * CWK * 32 : blockDim.x;
    const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
    const int S = CS ? CS : gridDim.y;
    const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
    const int G = GX * S * NW;
    const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
    const int rt0 = (blockIdx.x * WR + wr) * RT;
    const int c0 = (blockIdx.y * WK + wk) * KU;
    const int TV = min(4 * MT, (m + 1) >> 1);
    const uint32_t bar = dd_cap2_b_cpssm_smem_u32(&s_bar);
    uint32_t rank = 0;
    if constexpr (PUSH) {
      rank = dd_cap2_b_cpssm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        dd_cap2_b_cpssm_mbar_init(bar, 1);
        dd_cap2_b_cpssm_mbar_expect(bar, parts * RT * TV * 128u);
        dd_cap2_b_cpssm_fence_init();
      }
      dd_cap2_b_cpssm_cl_arrive();
    }

    uint32_t my_e = 0xFFFFFFFFu;
    if constexpr (C12 && !RO) my_e = dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);

    const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
    const size_t sstride = (size_t)G * (RT * NL * 32);
    const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;

    int4* rawring = reinterpret_cast<int4*>(smem);
    uint32_t r12rsb_rb = 0;
    if constexpr ((XV & 8) && CP > 0) {
      static_assert(RED == 0 && !(DIAG & 28), "XV & 8: RED 0 layout only");
      r12rsb_rb = dd_cap2_b_cpssm_smem_u32(smem) + (uint32_t)(rawbytes + (WK > 1 ? NW * RT * MT * 512 : 0)) +
                (uint32_t)(warp * CP * 8);
      if (lane == 0) {
"""
_CU_dd_cap2_b_cpssm_fence_init = """#pragma unroll
        for (int q = 0; q < CP; ++q) dd_cap2_b_cpssm_mbar_init(r12rsb_rb + 8u * q, 1);
        dd_cap2_b_cpssm_fence_init();
      }
      __syncwarp();
    }
    auto stage_weights = [&](int slot, int si) {
      if constexpr (CP > 0 && (XV & 8)) {
        __syncwarp();
        if (si < KU && lane == 0) {
          dd_cap2_b_cpssm_mbar_expect(r12rsb_rb + 8u * slot, (uint32_t)(RT * NL * 512));
"""
_CU_r12rsb_c_bulk = """#pragma unroll
          for (int j = 0; j < RT; ++j)
            r12rsb_c_bulk(dd_cap2_b_cpssm_smem_u32(rawring + (((slot * NW + warp) * RT + j) * NL) * 32),
                        wq - lane + (size_t)si * sstride + j * NL * 32, (uint32_t)(NL * 512), r12rsb_rb + 8u * slot);
        }
      } else if constexpr (CP > 0) {
        if (si < KU) {
"""
_CU_w = """#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
        } else {
          uint4 r12rsb_xu[MT][2];
          if constexpr ((XV & 4) && !NOX) {
"""
_CU_min_2 = """#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              r12rsb_xu[n][0] = dd_cap2_b_cpssm_ldx(xp);
              r12rsb_xu[n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
            }
          }
          if constexpr ((XV & 16) && CP > 0 && !HILO && !NOMMA && !NOX) {
            if constexpr (XV & 8) r12rsb_c_wait(r12rsb_rb + 8u * (uint32_t)(si % CP), (uint32_t)((si / CP) & 1));
            else asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
            uint32_t b[MT][8];
"""
_CU_b_2 = """#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (XV & 4) {
              b[n][0] = r12rsb_xu[n][0].x; b[n][1] = r12rsb_xu[n][0].y; b[n][2] = r12rsb_xu[n][0].z; b[n][3] = r12rsb_xu[n][0].w;
              b[n][4] = r12rsb_xu[n][1].x; b[n][5] = r12rsb_xu[n][1].y; b[n][6] = r12rsb_xu[n][1].z; b[n][7] = r12rsb_xu[n][1].w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          if (si + ST < KU) load(s, si + ST);
          dd_cap2_b_cpssm_order_point(m, outp);
          if constexpr (C12) {
"""
_CU_useq = """#pragma unroll
            for (int j = 0; j < RT; ++j) {
              const uint32_t useq = (uint32_t)(si * RT + j);
              if ((nxt >> 18) == useq) {
                do {
                  if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(A[j], nxt);
                  ++ep;
                  nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                } while ((nxt >> 18) == useq);
              }
            }
          }
"""
_CU_A = """#pragma unroll
                  for (int h = 0; h < NA; ++h)
                    fold ^= A[j][16 * h + 4 * q] ^ A[j][16 * h + 4 * q + 1] ^ A[j][16 * h + 4 * q + 2] ^
                            A[j][16 * h + 4 * q + 3];
                  fold ^= b[n][2 * q] ^ b[n][2 * q + 1];
                } else {
                  dd_cap2_b_cpssm_mma(acc[0][j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                  if constexpr (HILO) dd_cap2_b_cpssm_mma(acc[NA - 1][j][n], A[j] + 16 + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
                }
              }
        }
      }
    }

    if constexpr (CP > 0 && !(XV & 8)) asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (RO) {
      if constexpr (RO_CODE) {
        if (warp == 0) {
          uint32_t a = fold, b = fold ^ 1u, c = fold ^ 2u, d = fold ^ 3u;
          const uint32_t k = (uint32_t)m | 1u;
"""
_CU_fold = """#pragma unroll
          for (int q = 0; q < 64; ++q)
            asm volatile("mad.lo.u32 %0, %0, %4, %5;\\n mad.lo.u32 %1, %1, %4, %5;\\n mad.lo.u32 %2, %2, %4, %5;\\n"
                         " mad.lo.u32 %3, %3, %4, %5;" : "+r"(a), "+r"(b), "+r"(c), "+r"(d) : "r"(k), "r"(q));
          fold = a ^ b ^ c ^ d;
        }
      }
      if constexpr (RO_STORE) {
        if ((lane & 3) == 0)
          dd_cap2_b_cpssm_store(out + rt0 * 16 + (lane >> 2), __uint_as_float(fold & 0x3fffffffu));
      } else {
        if (fold == 0x9e3779b9u) dd_cap2_b_cpssm_store(out, 1.f);
      }
      return;
    } else {
      float r[RT][MT][4];
"""
_CU_RB = """#pragma unroll
          for (int c = 0; c < 4; ++c) r[j][n][c] = HILO ? acc[0][j][n][c] + acc[NA - 1][j][n][c] : acc[0][j][n][c];
      if constexpr (NOMMA) {
        if (fold == 0x9e3779b9u) r[0][0][0] = 1.f;
      }

      const int RB = WR * RT * 16;
      const int row0 = blockIdx.x * RB;
      if (NORED || (RED == 0 && WK == 1)) {
"""
_CU_tok_2 = """#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = n * 8 + 2 * (lane & 3) + (c & 1);
              const int row = (rt0 + j) * 16 + (lane >> 2) + 8 * (c >> 1);
              if (NOSTORE ? __float_as_uint(r[j][n][c]) == 0x9e3779b9u : tok < m)
                dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, r[j][n][c]);
            }
        return;
      }
      if constexpr (!NORED) {
        auto emit_full = [&](int idx, float4 v) {
          const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
          const float vv[4] = {v.x, v.y, v.z, v.w};
"""
_CU_tok_3 = """#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
            const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        auto emit_compact = [&](int idx, float4 v) {
          const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
          const float vv[4] = {v.x, v.y, v.z, v.w};
"""
_CU_tok_4 = """#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int tok = 2 * t + (c & 1);
            const int row = row0 + tile * 16 + g + 8 * (c >> 1);
            if (tok < m) dd_cap2_b_cpssm_store(out + (size_t)tok * N + row, vv[c]);
          }
        };
        if constexpr (RED == 0 || RED == 1) {
          float4* part = reinterpret_cast<float4*>(smem + rawbytes);
          const int NI = WR * RT * MT * 32;
"""
_CU_part_2 = """#pragma unroll
            for (int n = 0; n < MT; ++n)
              part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] =
                  make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
          __syncthreads();
          if constexpr (RED == 0) {
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, emit_full);
          } else {
            float4* csum = part + (size_t)NW * RT * MT * 32;
            dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) { csum[idx] = v; });
            cooperative_groups::cluster_group cl = cooperative_groups::this_cluster();
            cl.sync();
            const int rk = (int)cl.block_rank();
            const int per = (NI + S - 1) / S;
            const int e1 = min(NI, (rk + 1) * per);
            for (int idx = rk * per + tid; idx < e1; idx += nt) {
              float4 v = *cl.map_shared_rank(csum + idx, 0);
              for (int q = 1; q < S; ++q) dd_cap2_b_cpssm_add4(v, *cl.map_shared_rank(csum + idx, q));
              emit_full(idx, v);
            }
            cl.sync();
          }
        } else {
          const int NIc = WR * RT * TV * 8;
          const int t = lane & 3, g = lane >> 2;
          float4* recv = reinterpret_cast<float4*>(smem + rawbytes);
          if constexpr (RED == 2) {
            dd_cap2_b_cpssm_cl_wait();
            if (t < TV) {
              const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
"""
_CU_tn = """#pragma unroll
                for (int n = 0; n < MT; ++n) {
                  const int tn = n * 4 + t;
                  if (tn < TV) {
                    const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
                    float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
                    const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
                    if (rank == 0) *dst = v;
                    else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
                  }
                }
            }
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
          } else {
            float4* part = recv + (size_t)S * NIc;
            if (t < TV) {
"""
_CU_part_3 = """#pragma unroll
                for (int n = 0; n < MT; ++n)
                  if (n * 4 + t < TV)
                    part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                        make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
            }
            __syncthreads();
            dd_cap2_b_cpssm_cl_wait();
            const uint32_t rbar = dd_cap2_b_cpssm_mapa(bar, 0);
            dd_cap2_b_cpssm_reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
              float4* dst = recv + (size_t)rank * NIc + idx;
              if (rank == 0) *dst = v;
              else dd_cap2_b_cpssm_st_async4(dd_cap2_b_cpssm_mapa(dd_cap2_b_cpssm_smem_u32(dst), 0), v, rbar);
            });
            if (rank != 0) return;
            __syncthreads();
            dd_cap2_b_cpssm_wait_bar(bar);
            dd_cap2_b_cpssm_reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
          }
        }
      }
    }
  }
}

"""
_CU_dd_cap2_b_cpssm_launch_t = """static int dd_cap2_b_cpssm_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                       int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = dd_cap2_b_cpssm_gemv<FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, CP, XV>;
  const int policy = query / 100;
  query %= 100;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  if ((CWR && WR != CWR) || (CWK && WK != CWK) || (CKU && KU != CKU) || (CS && S != CS)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  const bool cl = RED != 0;
  if (!cl && S != 1) return -9;
  if (cl && (S < 2 || S > 16)) return -9;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (!(DIAG & 28)) {
    if (RED == 0) sm = WK > 1 ? (size_t)NW * RT * MT * 512 : 0;
    else if (RED == 1) sm = (size_t)(NW + WR) * RT * MT * 512;
    else if (RED == 2) sm = (size_t)S * NW * RT * TV * 128;
    else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  }
  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  if constexpr (XV & 8) sm += (size_t)CP * NW * 8;
  static int max_dyn = -1;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = dd_cap2_b_cpssm_smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    if (cl) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = (cudaStream_t)stream;
  if (cl) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    lc.numAttrs = 2;
  }
  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
  if (query == 1) {
    int v = 0;
    cudaError_t e = cl ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                       : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<void*>(out), reinterpret_cast<const uint32_t*>(esc), m, N, K, WR, WK, KU,
                     (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (uint32_t)(u01 & 0xffffffff),
                     (uint32_t)((uint64_t)u01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}




"""
_CU_r12rsb_run = """void r12rsb_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(p.size() >= 11 && p[10] == variant, "r12rsb: params do not belong to variant ", variant);
  TORCH_CHECK(W.is_cuda() && W.is_contiguous() && W.scalar_type() == at::kByte, "r12rsb: W must be contiguous cuda uint8");
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.dim() == 2, "r12rsb: x");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.dim() == 2, "r12rsb: out");
  const int m = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  TORCH_CHECK(out.size(0) == m && N == p[4] && K == p[5], "r12rsb: shape mismatch");
  TORCH_CHECK(((uintptr_t)x.data_ptr() & 15) == 0 && ((uintptr_t)W.data_ptr() & 15) == 0, "r12rsb: alignment");
  TORCH_CHECK(p[1] > 0 && p[1] % 16 == 0 && p[1] < W.numel(), "r12rsb: escape offset");
  r12rsb::r12rsb_launch_fn c12 = nullptr, tw = nullptr;
  r12rsb::r12rsb_xs_fn xsf = nullptr;
  switch ((int)variant) {
    case 2799: xsf = &r12rsb::r12rsb_xs_launch_t<4,2,8,16,2,2,4096,8192,3675776>; break;
    case 2821: xsf = &r12rsb::r12rsb_xs_launch_t<4,2,8,16,2,2,4096,8192,20452992>; break;
    case 2833: xsf = &r12rsb::r12rsb_xs_launch_t<4,2,8,16,2,2,4096,8192,137893504>; break;
    case 2843: xsf = &r12rsb::r12rsb_xs_launch_t<4,2,8,16,2,2,4096,8192,406328960>; break;
    case 2845: xsf = &r12rsb::r12rsb_xs_launch_t<4,2,8,16,2,2,4096,8192,540546688>; break;
    default: TORCH_CHECK(false, "r12rsb: unknown variant ", variant);
  }
  if (xsf != nullptr) {
    TORCH_CHECK(p[0] == 1, "r12rsb: xs variant ", variant, " is 12-bit only");
    const int64_t wpx = (int64_t)W.data_ptr();
    const int rc = xsf(wpx, (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), wpx + p[1], m, N, K,
                       (uint32_t)(p[2] & 0xffffffff), (int64_t)at::cuda::getCurrentCUDAStream().stream(), 0,
                       p.size() > 11 ? p[11] : (int64_t)0);
    TORCH_CHECK(rc == 0, "r12rsb: xs launch rc ", rc, " variant ", variant);
    return;
  }
  r12rsb::r12rsb_launch_fn fn = p[0] ? c12 : tw;
  TORCH_CHECK(fn != nullptr, "r12rsb: variant ", variant, " has no instance for fmt ", p[0]);
  const int64_t wp = (int64_t)W.data_ptr();
  const int rc = fn(wp, (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), wp + p[1], m, N, K, (int)p[6], (int)p[7],
                    (int)p[8], (int)p[9], p[2], p[3], (int64_t)at::cuda::getCurrentCUDAStream().stream(), 0);
  TORCH_CHECK(rc == 0, "r12rsb: launch rc ", rc, " variant ", variant);
}
"""
_CU_dec = _CU_dec_diet.replace("""}
""", """}
} }

""").replace('dec_diet', 'dec').replace('R11QKA_D', 'R12MDC_OD')
_CU_r12mdc_sm_dec = """R12MDC_SMD void r12mdc_sm_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = r12mdc_sm_prmt(T0, T1, cm);
  const uint32_t hhi = r12mdc_sm_prmt(T0, T1, cm >> 16);
  a[0] = r12mdc_sm_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = r12mdc_sm_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = r12mdc_sm_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = r12mdc_sm_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

"""
_CU_u = """#pragma unroll
    for (int h = 0; h < R11mdaSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      r12mdc_sm_decx<DEC>(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      r12mdc_sm_decx<DEC>(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      r12mdc_sm_decx<DEC>(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      r12mdc_sm_decx<DEC>(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

"""
_CU_r12mdc_sm_reduce = _CU_dd_cap2_b_cpssm_reduce.replace('dd_cap2_b_cps', 'r12mdc_').replace('R12RSB_CPSSD', 'R12MDC_SMD')
_CU_r12mdc_sm_gemv = _CU_dd_cap2_b_cpssm_gemv.replace('dd_cap2_b_cps', 'r12mdc_').replace('Cps', 'R11mda').replace("""reinterpret_cast<int4*>(smem);
    uint32_t r12rsb_rb = 0;
    if constexpr ((XV & 8) && CP > 0) {
      static_assert(RED == 0 && !(DIAG & 28), "XV & 8: RED 0 layout only");
      r12rsb_rb = r12mdc_sm_smem_u32(smem) + (uint32_t)(rawbytes + (WK > 1 ? NW * RT * MT * 512 : 0)) +
                (uint32_t)(warp * CP * 8);
      if (lane == 0""", '[&](int slot, int s').replace('* rawring', """ w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load""").replace(""";

    const""", """;

    }

    const""").replace("""    uint32_t my_e = 0xFFFFFFFFu;
""", '').replace('0;', """0, my_e = 0xFFFFFFFFu;
    if constexpr (!(OPT & 1)) {""").replace(' = min', ' = (OPT & 8) ? 4 * MT : min').replace("""  const int rawbytes = CP * WR * WK * RT * NL * 512;
""", '').replace(', (XV & 32) ? 2 : 0', '')
_CU_r12mdc_sm_rank = """#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    if constexpr (!(OPT & 4)) r12mdc_sm_order_point(m, outp);
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = r12mdc_sm_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        r12mdc_sm_mbar_init(bar, 1);
        r12mdc_sm_mbar_expect(bar, parts * RT * TV * 128u);
        r12mdc_sm_fence_init();
      }
      r12mdc_sm_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = r12mdc_sm_lde(esc + (size_t)gw * 32 + lane);

    }

    float acc[NA][RT][MT][4];
"""
_CU_w_2 = """#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) r12mdc_sm_order_point(m, outp);
        } else {
          uint32_t b[MT][8];
"""
_CU_min_3 = """#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr (OPT & 2) {
              const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
              uint4 u = r12mdc_sm_ldx(xp), v = r12mdc_sm_ldx(xp + 8);
              b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
              b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
            } else {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }
          uint32_t A[RT][NA * 16];
"""
_CU_useq_2 = _CU_useq.replace('dd_cap2_b_cpssm_patch', 'r12mdc_sm_patch')
_CU_A_2 = _CU_A.replace('dd_cap2_b_cps', 'r12mdc_').replace("""    if constexpr (CP > 0 && !(XV & 8)) asm volatile("cp.async.wait_group 0;" ::: "memory");
""", '')
_CU_fold_2 = _CU_fold.replace('dd_cap2_b_cps', 'r12mdc_')
_CU_tok_5 = _CU_tok_2.replace('dd_cap2_b_cpssm_store', 'r12mdc_sm_store')
_CU_tok_6 = _CU_tok_3.replace("""{
          const""", """{
          if constexpr (OPT & 8) { emit_full(idx, v); return; }
          const""").replace('dd_cap2_b_cpssm_store', 'r12mdc_sm_store')
_CU_tok_7 = _CU_tok_4.replace(' = WR', ' = (OPT & 16) ? WR * RT * TV * 8 : WR').replace(' + rawbytes', '').replace('dd_cap2_b_cpssm_store', 'r12mdc_sm_store')
_CU_part_4 = _CU_part_2.replace('dd_cap2_b_cps', 'r12mdc_').replace(' + rawbytes', '').replace(' emit_full)', ' [&](int idx, float4 v) { if constexpr (OPT & 16) emit_compact(idx, v); else emit_full(idx, v); })').replace('part[', """if (!(OPT & 16) || n * 4 + (lane & 3) < TV)
              part[(OPT & 16) ? (size_t)wk * NI + ((wr * RT + j) * TV + n * 4 + (lane & 3)) * 8 + (lane >> 2) : """)
_CU_tn_2 = _CU_tn.replace('dd_cap2_b_cps', 'r12mdc_').replace('g;', 'g);').replace(' = (', ' = ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : (')
_CU_part_5 = _CU_part_3.replace('dd_cap2_b_cps', 'r12mdc_').replace('g]', 'g)]').replace('NIc + (', 'NIc + ((OPT & 8) ? ((wr * RT + j) * MT + n) * 32 + lane : (')
_CU_r12mdc_sm_launch_t = _CU_dd_cap2_b_cpssm_launch_t.replace('dd_cap2_b_cps', 'r12mdc_').replace("""




""", """



""").replace("""



""", """


} }

""").replace("""  if (query == 3) { int v=0; cudaError_t e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,kern,nt,sm); return e==cudaSuccess?v:-11; }
  if (query == 4) return (int)sm;
""", '').replace(' 2;', ' 1;').replace("""at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
    at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(policy);
    """, '').replace('[2', '[1').replace("""  sm += (size_t)CP * NW * RT * CpsSmFmt<FMT>::NL * 512;
  if constexpr (XV & 8) sm += (size_t)CP * NW * 8;
""", '').replace(' = std', ' = (OPT & 8) ? 4 * MT : std').replace("""CP, XV>;
  const int policy = query / 100;
  query %= 100;""", 'OPT>;')
_CU_b_3 = """#pragma unroll
              for (int e = 0; e < 8; ++e) b[n][e] = 0x3f803f80u;
            } else if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) {
              b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
              b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
            }
          }

          r12mdc_mt_order_point(m, outp);
          if constexpr (C12) {
"""
_CU_tok_8 = _CU_tok_3.replace('dd_cap2_b_cpssm_store', 'r12mdc_mt_store')
_CU_sxm_walk = """R12MDC_MTD void sxm_walk(uint32_t (&A)[16], uint32_t useq, uint32_t& nxt, int& ep, uint32_t my_e, int lane) {
  if ((nxt >> 18) == useq) {
    do {
      if (lane == (int)((nxt >> 13) & 31u)) r12mdc_mt_patch<16>(A, nxt);
      ++ep;
      nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
    } while ((nxt >> 18) == useq);
  }
}

"""
_CU_sxmk = """__global__ void __launch_bounds__(256) sxmk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                            void* __restrict__ outp, const uint32_t* __restrict__ esc, int m,
                                            uint32_t T0, uint32_t T1) {
  constexpr int NL = 3, WR = 2, WK = 4, NW = WR * WK, MT = 2, KU = 4, N = 8192, K = 1024;
  constexpr int DEC = (SCH & M_DD0) ? 0 : 1;
  constexpr int G = (N / (WR * 16)) * NW;
  constexpr size_t sstride = (size_t)G * (NL * 32);
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = NW * 32;
  const int wr = warp % WR, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;
  const int c0 = wk * KU;
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  const __nv_bfloat16* xp0 = x0 + (size_t)min(lane >> 2, m - 1) * K;
  const __nv_bfloat16* xp1 = x0 + (size_t)min(8 + (lane >> 2), m - 1) * K;
  const uint32_t z = (uint32_t)m >> 16;
  int4 w[KU][NL];
  uint4 xa[KU][MT], xb[KU][MT];
  auto ldw3 = [&](int s, size_t d) {
"""
_CU_sxm_launch = """int sxm_launch(const uint8_t* W, const void* x, void* out, const long long* q, cudaStream_t st) {
  const int m = (int)q[0];
  if (q[1] != 1) return 961;
  if (m < 1 || m > 16) return 962;
  const uint64_t t01 = (uint64_t)q[3];
  sxmk<SCH><<<256, 256, 8 * 2 * 512, st>>>(reinterpret_cast<const int4*>(W), reinterpret_cast<const __nv_bfloat16*>(x), out,
                                           reinterpret_cast<const uint32_t*>(W + q[2]), m, (uint32_t)(t01 & 0xffffffffu),
                                           (uint32_t)(t01 >> 32));
  return cudaGetLastError() == cudaSuccess ? 0 : 963;
}
}
}


"""
_CU_r12mdc_run = """void r12mdc_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(1) == 1024,
              "r12mdc_run: x must be contiguous bf16 [m, 1024]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == x.size(0) &&
              out.size(1) == 8192, "r12mdc_run: out must be contiguous bf16 [m, 8192]");
  TORCH_CHECK(W.is_cuda() && W.is_contiguous(), "r12mdc_run: W");
  long long q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  q[0] = (long long)x.size(0);
  for (size_t i = 0; i < p.size() && i < 7; ++i) q[i + 1] = p[i];
  if (variant != 30 && (variant < 901 || variant > 909))
    TORCH_CHECK(p.size() >= 3 && q[2] > 0 && (q[2] & 15) == 0 && q[2] + 4 <= W.numel() * W.element_size(),
                "r12mdc_run: bad escape offset");
  const int rc = r12mdc::dispatch(variant, reinterpret_cast<const uint8_t*>(W.data_ptr()), x.data_ptr(), out.data_ptr(), q,
                                  at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc == 0, "r12mdc_run: variant ", variant, " rc ", rc);
}
"""
_CU_omk = """__global__ void __launch_bounds__((TPC / TPW) * KS * 32, MINB) omk(const uint8_t* __restrict__ W, const uint16_t* __restrict__ x,
                                                                   uint16_t* __restrict__ out, const uint4* __restrict__ esc,
                                                                   int m, uint32_t T, int ecap) {
  constexpr int NW = (TPC / TPW) * KS, U = 16 / KS, N = TPW * U, KW = 1024 / KS, NB = KW / 32, RPC = 16 * TPC;
  static_assert(KS == 2 || KS == 4 || KS == 8 || KS == 16, "KS");
  static_assert(TPC % TPW == 0 && KS >= TPW && NW >= TPC, "TPW");
  static_assert(DEP >= 1 && DEP <= N, "DEP");
  __shared__ __align__(16) float4 red[TPC][KS][32];
  __shared__ float ecorr[8][RPC];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int tg = warp / KS, ks = warp % KS;
  uint4 en = make_uint4(0u, 0u, 0u, 0u);
  if (ESC && warp == NW - 1 && lane < ecap) en = ldw(esc + (size_t)blockIdx.x * ecap + lane);
  uint4 xb[NB];
  {
    const uint16_t* xp = x + (size_t)g * 1024 + ks * KW + 8 * t;
"""
_CU_launch_10 = """int launch(const uint8_t* W, long long wbytes, const void* x, void* out, int m, const long long* p, cudaStream_t st) {
  constexpr int RPC = 16 * TPC, NT = (TPC / TPW) * KS * 32;
  if (m < 1 || m > 8) return 901;
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(W) & 15) || (p[0] & 15) || p[2] < 1 || p[2] > 32)
    return 903;
  if (p[0] < 8192LL * 1024 * 3 / 2 || p[0] + p[2] * 16 * (8192 / RPC) > wbytes) return 904;
  omk<TPC, KS, TPW, DEP, ESC, MINB><<<8192 / RPC, NT, 0, st>>>(W, reinterpret_cast<const uint16_t*>(x),
                                                              reinterpret_cast<uint16_t*>(out),
                                                              reinterpret_cast<const uint4*>(W + p[0]), m, (uint32_t)p[1],
                                                              (int)p[2]);
  return (int)cudaGetLastError();
}
}

"""
_CU_mbar_wait_9 = _CU_mbar_wait_2.replace('" ', """"
      """).replace('DONE;', 'DONE;\\nmov.u32 t1, %%clock; sub.u32 t1,t1,t0; setp.gt.u32 PTO,t1,2147483648; @PTO trap;').replace('P1;', 'P1, PTO; .reg .u32 t0,t1; mov.u32 t0, %%clock;')
_CU_mbar_wait_cl_2 = _CU_mbar_wait_9.replace('parity.', 'parity.acquire.cluster.').replace('mbar_wait', 'mbar_wait_cl')
_CU_U30QK_NO_SM90A = """#if U30QK_NO_SM90A
  asm volatile("trap;");
#else
  constexpr int AB = 8192, BBF = 144 * 128, BBH = 72 * 128, SB = AB + BBF;
  constexpr int HV = 9 * 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base = smem_u32(smem);
  const uint32_t rxs = base + a.stages * SB;
  const uint32_t bars = rxs + 18432;
  const uint32_t rxbar = bars + 2 * a.stages * 8;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);
  const int b = blockIdx.x, NT = a.N / 144;
  const int mt = b % a.TS, nt = (b / a.TS) % NT, kh = b / (a.TS * NT);
  const int KBh = a.KB / 2, d = a.mode & 0xff, FD = (a.mode >> 8) & 0xff, L = KBh - d, NS = 2 * d;
  const int tok0 = (a.m >= 64 && mt * 64 > a.m - 64) ? a.m - 64 : mt * 64, col0 = nt * 144, pid = nt * a.TS + mt;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)b * 16 : nullptr;
  if (tid == 0) {
    if (dbg) { dbg[0] = gtime(); dbg[1] = smid_u32(); }
    for (int i = 0; i < a.stages; i++) { mbar_init(bars + i * 8, 1); mbar_init(bars + (a.stages + i) * 8, 4); }
    mbar_init(rxbar, 1);
    mbar_init(rxbar + 8, 1);
    mbar_init(rxbar + 16, 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (EI != 0) {
      const int kd0 = kh ? KBh + d : 0;
      mbar_expect_tx(bars, AB + BBF);
      bulk_g2s<0>(base + AB, a.Wp + ((size_t)nt * a.KB + kd0) * BBF, BBF, bars, pol_last());
      tma2d<0>(base, &tmx, kd0 * 64, tok0, bars, pol_last());
    }
  }
  if (tid == 32) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  __syncthreads();
  if (wg == 0) {
    if (tid == 0) {
      const uint64_t pol = pol_last();
      int st = EI ? 1 : 0; uint32_t ph = 0;
      const int kd0 = kh ? KBh + d : 0;
      const uint8_t* wsrc = a.Wp + ((size_t)nt * a.KB + kd0) * BBF;
      for (int i = EI ? 1 : 0; i < L; i++) {
        mbar_wait(bars + (a.stages + st) * 8, ph ^ 1);
        const uint32_t sd = base + st * SB, fb = bars + st * 8;
        mbar_expect_tx(fb, AB + BBF);
        bulk_g2s<0>(sd + AB, wsrc + (size_t)i * BBF, BBF, fb, pol);
        tma2d<0>(sd, &tmx, (kd0 + i) * 64, tok0, fb, pol);
        if (++st == a.stages) { st = 0; ph ^= 1; }
      }
      const int ks0 = KBh - d;
      const uint8_t* wsrc2 = a.Wp + ((size_t)nt * a.KB + ks0) * BBF + kh * BBH;
      const int JS = (EG == 2 || EG == 5) ? (NS < a.stages ? NS : a.stages) : NS;
      for (int i = 0; i < JS; i++) {
        mbar_wait(bars + (a.stages + st) * 8, ph ^ 1);
        const uint32_t sd = base + st * SB, fb = bars + st * 8;
        mbar_expect_tx(fb, AB + BBH);
        bulk_g2s<0>(sd + AB, wsrc2 + (size_t)i * BBF, BBH, fb, pol);
        tma2d<0>(sd, &tmx, (ks0 + i) * 64, tok0, fb, pol);
        if (++st == a.stages) { st = 0; ph ^= 1; }
      }
      if constexpr (EG == 5 && DIAG == 0) {
        mbar_wait(rxbar + 16, 0);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        red_add_gpu(a.flags + pid * 2 + (kh ^ 1), 4u);
        if (dbg) dbg[5] = gtime();
      }
      if constexpr (EG == 2 && DIAG == 0) {
        mbar_wait(rxbar + 16, 0);
        float4* dst = a.ws + ((size_t)pid * 2 + (kh ^ 1)) * HV;
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(rxs), "r"(18432u) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        if (dbg) dbg[4] = gtime();
      }
      for (int i = JS; i < NS; i++) {
        mbar_wait(bars + (a.stages + st) * 8, ph ^ 1);
        const uint32_t sd = base + st * SB, fb = bars + st * 8;
        mbar_expect_tx(fb, AB + BBH);
        bulk_g2s<0>(sd + AB, wsrc2 + (size_t)i * BBF, BBH, fb, pol);
        tma2d<0>(sd, &tmx, (ks0 + i) * 64, tok0, fb, pol);
        if (++st == a.stages) { st = 0; ph ^= 1; }
      }
      if constexpr (EG == 2 && DIAG == 0) {
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        red_add_gpu(a.flags + pid * 2 + (kh ^ 1), 4u);
        if (dbg) dbg[5] = gtime();
      }
      if constexpr (EG == 4 && DIAG == 0) {
        mbar_wait(rxbar + 16, 0);
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        red_add_gpu(a.flags + pid * 2 + (kh ^ 1), 4u);
        if (dbg) dbg[5] = gtime();
      }
      if constexpr (DIAG == 0) {
        uint32_t* f = a.flags + pid * 2 + kh;
        {
          uint32_t c0; asm volatile("mov.u32 %0, %%clock;" : "=r"(c0));
          while (ld_acq_u32(f) != 4u) {
            __nanosleep(32);
            uint32_t c1; asm volatile("mov.u32 %0, %%clock;" : "=r"(c1));
            if (c1 - c0 > 0x80000000u) asm volatile("trap;");
          }
        }
        st_relaxed_u32(f, 0u);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        if (dbg) dbg[6] = gtime();
        if (EG == 1) mbar_wait(rxbar + 8, 0);
        mbar_expect_tx(rxbar, 18432u);
        bulk_g2s<0>(rxs, a.ws + ((size_t)pid * 2 + kh) * HV, 18432u, rxbar, pol);
      }
    } else if (EG == 1 && DIAG == 0 && (tid >> 5) == 1) {
      named_sync(3, 160);
      if (lane == 0) {
        float4* dst = a.ws + ((size_t)pid * 2 + (kh ^ 1)) * HV;
        asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(rxs), "r"(18432u) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        asm volatile("fence.proxy.async.global;" ::: "memory");
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        red_add_gpu(a.flags + pid * 2 + (kh ^ 1), 4u);
        mbar_arrive(rxbar + 8);
        if (dbg) dbg[5] = gtime();
      }
    }
    return;
  }
  const int ci = tid & 127;
  float acck[36], accs[36];
"""
_CU_wgmma_2 = """#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      wgmma<72>(acck, da + ((kk * 32) >> 4), dk + ((kk * 32) >> 4));
      wgmma<72>(accs, da + ((kk * 32) >> 4), ds + ((kk * 32) >> 4));
    }
    wg_commit();
    wg_wait<1>();
    if (i > 0) mbar_arrive_if(bars + (a.stages + pst) * 8, lane == 0);
    pst = st;
    if (++st == a.stages) { st = 0; ph ^= 1; }
  }
  if (dbg != nullptr && ci == 0) dbg[3] = gtime();
  for (int i = 0; i < NS; i++) {
    mbar_wait(bars + st * 8, ph);
    const uint32_t sd = base + st * SB;
    const uint64_t da = desc_sw128(sd), dk = desc_sw128(sd + AB);
    wg_fence();
"""
_CU_f32_3 = """#pragma unroll
        for (int q = 0; q < 9; q++)
          asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(rxs + (q * 128 + ci) * 16), "f"(accs[4 * q]),
                       "f"(accs[4 * q + 1]), "f"(accs[4 * q + 2]), "f"(accs[4 * q + 3]) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive_if(rxbar + 16, lane == 0);
        if (dbg != nullptr && ci == 0) dbg[12] = gtime();
      }
    }
    if constexpr (DIAG == 0 && EG == 1) {
      if (i == 0) {
"""
_CU_OKCM8_NO_SM90A_3 = _CU_OKCM8_NO_SM90A_2.replace(""" 0;
    """, """ 0);
    """).replace("""{
    const bool l0 = """, '&& (').replace("""if (warp > 8) {
    named_sync(1, 384);
    reg_dec<40>();
    cluster_arrive_rlx();
    return;
  }
  if""", """{
    const bool l0 =""")
_CU_named_sync = """#pragma unroll 1
    for (int i = 1; i < n0; ++i) issue(i, i);
  }
  if (warp > 8) {
    named_sync(1, 384);
    reg_dec<40>();
    cluster_arrive_rlx();
    return;
  }
  if (warp == 8) {
    const bool l0 = lane == 0;
    asm volatile("{\\n.reg .pred P;\\nsetp.ne.b32 P, %1, 0;\\n@P prefetch.tensormap [%0];\\n}\\n"
                 :: "l"(&tmx), "r"((int)l0) : "memory");
    const uint64_t pw = pol_first(), px = pol_last();
    const uint8_t* w0 = a.Wc + (size_t)(2 * rt) * a.KB * C::CTILE;
    const uint8_t* w1 = w0 + (size_t)a.KB * C::CTILE;
    auto kb_of = [&](int i) { return rr == 0 ? g_lo + i : g_hi - 1 - i; };
    auto issue = [&](int i, int st) {
      const uint32_t fb = bars + 8 * st, sd = base + (uint32_t)(st * C::SB);
      const int kb = kb_of(i);
      if constexpr (OKCM8_NOLOAD) { mbar_arrive_if(fb, l0); return; }
      mbar_expect_tx_p(fb, (uint32_t)((OKCM8_AB == 1 ? 0 : C::XT) + (OKCM8_AB == 2 ? 0 : (i < nk0 ? C::CTILE : 0) +
                                                                     (i < nk1 ? C::CTILE : 0))), l0);
      if (OKCM8_AB != 2 && i < nk0) bulk_g2s_p(sd + C::XT, w0 + (size_t)kb * C::CTILE, C::CTILE, fb, pw, l0);
      if (OKCM8_AB != 2 && i < nk1) bulk_g2s_p(sd + C::XT + C::CTILE, w1 + (size_t)kb * C::CTILE, C::CTILE, fb, pw, l0);
      if (OKCM8_AB != 1) tma2d_p(sd, &tmx, kb * 64, 0, fb, px, l0);
    };
"""
_CU_useq_3 = _CU_useq_2.replace('r12mdc_sm_patch', 'smtrace_patch')
_CU_fold_3 = _CU_fold_2.replace('r12mdc_sm', 'smtrace')
_CU_tok_9 = _CU_tok_5.replace('r12mdc_sm_store', 'smtrace_store')
_CU_v18s_mma = _CU_mma.replace(' mma', ' v18s_mma').replace('R11QKA_D', 'T16CP_SM3D')
_CU_v18s_dec = _CU_r12mdc_sm_dec.replace('r12mdc_sm', 'v18s').replace('R12MDC_SMD', 'T16CP_SM3D')
_CU_t16cp_dec_x = """T16CP_SM3D void t16cp_dec_x(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (XV & 1) {
    uint32_t rotated;
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
    const uint32_t low_high = (C & 0x87878787u) + T0;
    const uint32_t high_high = (rotated & 0x87878787u) + T0;
    a[0] = v18s_prmt(L0, low_high, 0x5140u);
    a[1] = v18s_prmt(L0, low_high, 0x7362u);
    a[2] = v18s_prmt(L1, high_high, 0x5140u);
    a[3] = v18s_prmt(L1, high_high, 0x7362u);
  } else {
    v18s_dec(L0, L1, C, T0, T1, a);
  }
}

"""
_CU_u_2 = """#pragma unroll
    for (int h = 0; h < Sm3Fmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      t16cp_dec_x<XV>(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      t16cp_dec_x<XV>(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      t16cp_dec_x<XV>(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      t16cp_dec_x<XV>(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

"""
_CU_rs_patch_ubrx16_2 = _CU_rs_patch_ubrx16.replace('R12RSB_CPSSD', 'T16CP_SM3D')
_CU_v18s_gemv = _CU_r12mdc_sm_gemv.replace('r12mdc_sm', 'v18s').replace('R11mdaSm', 'Sm3').replace('= (size_t)', '= (XV & 4) ? (size_t)NW * (RT * NL * 32) : (size_t)').replace(' = wp', """ = (XV & 4) ? wp + ((size_t)(blockIdx.y * GX + blockIdx.x) * KU * NW + warp) * (RT * NL * 32) + lane
                              : wp""")
_CU_R9CP = """#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    constexpr int R9CP = 2;
    const uint32_t t16cp_ring = v18s_smem_u32(smem) + (uint32_t)(NW * RT * MT * 512);
    auto t16cp_stage = [&](int slot, int si) {
      if constexpr (XV & 8) {
        static_assert(RED == 0 && !(XV & 2) && !RO, "XV & 8: RED 0, no XV 2");
        if (si < KU) {
"""
_CU_dst = """#pragma unroll
            for (int l = 0; l < NL; ++l) {
              const uint32_t dst = t16cp_ring + (uint32_t)(((((slot * NW + warp) * RT + j) * NL + l) * 32 + lane) * 16);
              const int4* src = wq + (size_t)si * sstride + (j * NL + l) * 32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    if constexpr (XV & 8) {
"""
_CU_src = """#pragma unroll
              for (int l = 0; l < NL; ++l) {
                const uint32_t src = t16cp_ring + (uint32_t)((((((si % R9CP) * NW + warp) * RT + j) * NL + l) * 32 + lane) * 16);
                int4& v = w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
"""
_CU_v18s_decode = """#pragma unroll
          for (int j = 0; j < RT; ++j) v18s_decode<FMT, XV>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (XV & 8) t16cp_stage(si % R9CP, si + R9CP);
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
          if constexpr (C12) {
"""
_CU_useq_4 = _CU_useq_3.replace("""
          }
""", """
          }
          if constexpr ((XV & 2) && !NOX) {
            if (si == 0) v18s_wait_bar(bar);
""").replace('smtrace_patch', 'v18s_patch').replace("""
                  if""", """
                  if constexpr ((XV & 134217728) != 0 && NA == 1) rs_patch_ubrx16(A[j], nxt, (uint32_t)lane); else
                  if""")
_CU_min_4 = """#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const uint32_t xa = t16cp_xsm + (uint32_t)min(n * 8 + (lane >> 2), m - 1) * (uint32_t)(2 * K + 16) +
                                  (uint32_t)(2 * (c0 * 64 + si * 64 + (lane & 3) * 16));
              asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(b[n][0]), "=r"(b[n][1]), "=r"(b[n][2]), "=r"(b[n][3])
                           : "r"(xa) : "memory");
              asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(b[n][4]), "=r"(b[n][5]), "=r"(b[n][6]), "=r"(b[n][7])
                           : "r"(xa + 16u) : "memory");
            }
          }
"""
_CU_tok_10 = _CU_tok_9.replace('smtrace_store', 'v18s_store')
_CU_tok_11 = _CU_tok_6.replace('r12mdc_sm_store', 'v18s_store')
_CU_tok_12 = _CU_tok_7.replace('r12mdc_sm_store', 'v18s_store')
_CU_v18s_launch_t = _CU_r12mdc_sm_launch_t.replace('r12mdc_sm', 'v18s').replace(""" }

""", """ }


""").replace("""} }
""", '').replace("""}
  static""", """}
  if constexpr ((XV & 2) && !(DIAG & 10)) sm = (((size_t)NW * RT * MT * 512 + 127) & ~(size_t)127) + (size_t)m * (2 * K + 16);
  if constexpr (XV & 8) sm = (size_t)NW * RT * MT * 512 + (size_t)2 * NW * RT * Sm3Fmt<FMT>::NL * 512;
  static""").replace('OPT>', 'OPT, XV>')
_CU_t16cp_run = _CU_r12rsb_run.replace('r12rsb', 't16cp').replace("""  }
  if (xsf != nullptr) {
    TORCH_CHECK(p[0] == 1, "t16cp: xs variant ", variant, " is 12-bit only");
    const int64_t wpx = (int64_t)W.data_ptr();
    const int rc = xsf(wpx, (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), wpx + p[1], m, N, K,
                       (uint32_t)(p[2] & 0xffffffff), (int64_t)at::cuda::getCurrentCUDAStream().stream(), 0,
                       p.size() > 11 ? p[11] : (int64_t)0);
    TORCH_CHECK(rc == 0, "t16cp: xs launch rc ", rc, " variant ", variant);
    return;
""", '').replace("""&t16cp::t16cp_xs_launch_t<4,2,8,16,2,2,4096,8192,137893504>; break;
    case 2843: xsf = &t16cp::t16cp_xs_launch_t<4,2,8,16,2,2,4096,8192,406328960>; break;
    case 2845: xsf = &t16cp::t16cp_xs_launch_t<4,2,8,16,2,2,4096,8192,540546688>""", 'nullptr').replace("""break;
    case 2833: xsf""", 'tw').replace('4096,8192,20452992', '4,16,1,2,134217728').replace(',8,16,2,2,4,', ',8,16,8192,4096,2,4,').replace('4,2,8,16,8192', '4,2,1,2,0,0,256,16,8192').replace('&t16cp::t16cp_xs_launch_t<4,2,1', '&t16cp::dd_cap2_b_cpssm_launch_t<1,2,1').replace('2821: xsf', '1625: c12').replace('4096,8192,3675776>', '134217728>; tw = nullptr').replace('16,2,', '16,1,').replace('t16cp_xs_launch_t<4,2', 'dd_cap2_b_cpssm_launch_t<1,2,1,2,0,0,256,16,4096,8192,1').replace('2799: xsf', '1615: c12').replace("""  t16cp::t16cp_xs_fn xsf = nullptr;
""", '')
_CU_never = """__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }
"""
_CU_sched_st = """__host__ __device__ constexpr int sched_st(int sc, int i) {
  return sc == 0 ? (i < 8 ? i : 8)
       : sc == 1 ? (i < 4 ? 2 * i : 8)
       : sc == 2 ? (i < 2 ? 4 * i : 8)
       : sc == 3 ? (i < 4 ? 2 * i : (i == 4 ? 7 : 8))
       : (i == 0 ? 0 : (i < 5 ? 2 * i - 1 : 8));
}
__host__ __device__ constexpr int sched_nb(int sc) { return sc == 0 ? 8 : sc == 1 ? 4 : sc == 2 ? 2 : 5; }
"""
_CU_sched_st_2 = """#pragma unroll
    for (int bb = 0; bb < D && bb < NB; ++bb)
#pragma unroll
      for (int b = 0; b < sched_st(SC, bb + 1) - sched_st(SC, bb); ++b)
"""
_CU_part_6 = """#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
"""
_CU_cur = """#pragma unroll
  for (int bt = 0; bt < NB; ++bt) {
    const int cur = bt % (D + 1);
    if (bt + D < NB) {
      const size_t dep = (size_t)((uint32_t)w[cur][0][0].x & zero);
      const int nx = (bt + D) % (D + 1);
#pragma unroll
      for (int b = 0; b < sched_st(SC, bt + D + 1) - sched_st(SC, bt + D); ++b)
"""
_CU_sched_st_3 = """#pragma unroll
    for (int b = 0; b < sched_st(SC, bt + 1) - sched_st(SC, bt); ++b) {
      const int u = sched_st(SC, bt) + b;
      const uint32_t xu = xb + (uint32_t)(u * 1024 * 4);
      const uint32_t L0[4] = {(uint32_t)w[cur][b][0].x, (uint32_t)w[cur][b][0].y, (uint32_t)w[cur][b][0].z,
                              (uint32_t)w[cur][b][0].w};
      const uint32_t L1[4] = {(uint32_t)w[cur][b][1].x, (uint32_t)w[cur][b][1].y, (uint32_t)w[cur][b][1].z,
                              (uint32_t)w[cur][b][1].w};
      const uint32_t Cw[4] = {(uint32_t)w[cur][b][2].x, (uint32_t)w[cur][b][2].y, (uint32_t)w[cur][b][2].z,
                              (uint32_t)w[cur][b][2].w};
"""
_CU_accs_2 = """#pragma unroll
  for (int o = 16; o > 0; o >>= 1) accs += __shfl_xor_sync(0xffffffffu, accs, o);
  if (lane == 0) out[row] = __float2bfloat16_rn(accs);
}

"""
_CU_smem_u32 = """__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
"""
_CU_cluster_rank = """__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
"""
_CU_mapa = """__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
"""
_CU_st_async_f32 = """__device__ __forceinline__ void st_async_f32(uint32_t addr, float v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
               :: "r"(addr), "f"(v), "r"(mbar) : "memory");
}
"""
_CU_w_3 = """#pragma unroll
      for (int kk = 0; kk < C::KCW; ++kk) {
        const uint4 w = ap[kk * 32];
"""
_CU_smem_u32_2 = """__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
"""
_CU_mbar_init = """__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
"""
_CU_mbar_arrive = """__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
"""
_CU_pol_first = """__device__ __forceinline__ uint64_t pol_first() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
"""
_CU_pol_last = """__device__ __forceinline__ uint64_t pol_last() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
"""
_CU_bulk_g2s = """__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;"
      :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
"""
_CU_st_cl_f32 = """__device__ __forceinline__ void st_cl_f32(uint32_t addr, float v) {
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void st_sh_f32(uint32_t addr, float v) {
  asm volatile("st.shared.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
"""
_CU___CUDA_ARCH__ = """#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)
"""
_CU_wg_wait = """template <int N> __device__ __forceinline__ void wg_wait() {
"""
_CU_named_sync_2 = """__device__ __forceinline__ void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
"""
_CU_fence_reg = """__device__ __forceinline__ void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
"""
_CU_reg_dealloc = """template <int NWG> __device__ __forceinline__ void reg_dealloc() {
"""
_CU_reg_alloc = """template <int NWG> __device__ __forceinline__ void reg_alloc() {
"""
_CU_desc_sw128 = """__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
"""
_CU_gtime = """__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

"""
_CU_wgmma_3 = """template <int N> __device__ __forceinline__ void wgmma(float (&d)[N / 2], uint64_t da, uint64_t db);
"""
_CU_Args = """struct Args {
  const uint8_t* Wp;
  void* out;
  unsigned long long* dbg;
  int m, N, KB, S, stages, capj, TS;
  int Q;
  float4* ws;
  int* cnt;
};

"""
_CU_Cfg_3 = """struct Cfg {
  static constexpr int THREADS = (NWG + 1) * 128;
  static constexpr int BM = 64 * NWG;
  static constexpr int ATILE = 8192 * NA;
  static constexpr int BTILE = BN * 128;
  static constexpr int SB = KPS * (NWG * ATILE + BTILE);
  static constexpr int NJ = BN / 8;
  static constexpr int NW = NWG * 4;
  static constexpr int NU = NJ * NW;
};

"""
_CU_mbar_arrive_if = """__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool p) {
  asm volatile("{\\n.reg .pred P;\\nsetp.ne.b32 P, %1, 0;\\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\\n}\\n"
               :: "r"(bar), "r"((int)p) : "memory");
}
"""
_CU_cluster_arrive_relaxed = """__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
"""
_CU_cluster_wait_acq = """__device__ __forceinline__ void cluster_wait_acq() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
"""
_CU_st_cl_v4 = """__device__ __forceinline__ void st_cl_v4(uint32_t addr, float a, float b, float c, float d) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void st_sh_bf16(uint32_t addr, float v) {
  const __nv_bfloat16 h = __float2bfloat16_rn(v);
  asm volatile("st.shared.b16 [%0], %1;" :: "r"(addr), "h"(*reinterpret_cast<const unsigned short*>(&h)) : "memory");
}
"""
_CU_ld_sh_u4_2 = """__device__ __forceinline__ uint4 ld_sh_u4(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
"""
_CU_pack_bf16 = """__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
"""
_CU_stmatrix_x2_trans = """__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
"""
_CU_st_sh_v4f = """__device__ __forceinline__ void st_sh_v4f(uint32_t addr, float a, float b, float c, float d) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
"""
_CU_gbase_flag = """__device__ __forceinline__ void* gbase_flag(uint8_t* smem_raw, uint32_t base, uint32_t rbar) {
  return smem_raw + (rbar + 8 - smem_u32(smem_raw));
}
"""
_CU_st_gl_v4 = """__device__ __forceinline__ void st_gl_v4(void* p, const uint4& v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
"""
_CU_get_encode = """static EncodeTiledFn get_encode() {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
"""
_CU_OKCCW_NO_SM90A = """#define OKCCW_NO_SM90A 1
#else
#define OKCCW_NO_SM90A 0
#endif
#ifndef OKCCW_HMODE
#define OKCCW_HMODE 0
#endif
#ifndef OKCCW_ST
#define OKCCW_ST 0
#endif
#ifndef OKCCW_SERIAL
#define OKCCW_SERIAL 0
#endif
#ifndef OKCCW_TAIL1
#define OKCCW_TAIL1 0
#endif
#ifndef OKCCW_PLAYOUT
#define OKCCW_PLAYOUT 1
#endif
#ifndef OKCCW_NWGC
#define OKCCW_NWGC 2
#endif
#ifndef OKCCW_EARLYREL
#define OKCCW_EARLYREL 0
#endif
#ifndef OKCCW_X3D
#define OKCCW_X3D 1
#endif
#ifndef OKCCW_EHELP
#define OKCCW_EHELP 1
#endif
#ifndef OKCCW_ORDER
#define OKCCW_ORDER 2
#endif

"""
_CU_mbar_init_p_3 = """__device__ __forceinline__ void mbar_init_p(uint32_t bar, uint32_t count, bool p) {
  asm volatile("{\\n.reg .pred P;\\nsetp.ne.b32 P, %2, 0;\\n@P mbarrier.init.shared::cta.b64 [%0], %1;\\n}\\n"
               :: "r"(bar), "r"(count), "r"((int)p) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_p(uint32_t bar, uint32_t bytes, bool p) {
  asm volatile("{\\n.reg .pred P;\\nsetp.ne.b32 P, %2, 0;\\n@P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n}\\n"
               :: "r"(bar), "r"(bytes), "r"((int)p) : "memory");
}
"""
_CU_bulk_g2s_p = """__device__ __forceinline__ void bulk_g2s_p(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol,
                                           bool p) {
  asm volatile(
      "{\\n.reg .pred P;\\nsetp.ne.b32 P, %5, 0;\\n"
      "@P cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n}\\n"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol), "r"((int)p) : "memory");
}
__device__ __forceinline__ void tma2d_p(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol,
                                        bool p) {
  asm volatile(
      "{\\n.reg .pred P;\\nsetp.ne.b32 P, %6, 0;\\n"
      "@P cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;\\n}\\n"
      :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol), "r"((int)p) : "memory");
}
"""
_CU_tma3d_p = """__device__ __forceinline__ void tma3d_p(uint32_t dst, const void* tmap, int c0, int c1, int c2, uint32_t bar,
                                        uint64_t pol, bool p) {
  asm volatile(
      "{\\n.reg .pred P;\\nsetp.ne.b32 P, %7, 0;\\n"
      "@P cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4}], [%5], %6;\\n}\\n"
      :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol), "r"((int)p) : "memory");
}
"""
_CU_cluster_arrive_rlx = """__device__ __forceinline__ void cluster_arrive_rlx() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
"""
_CU_OKCCW_STASYNC_B32 = """#ifndef OKCCW_STASYNC_B32
#define OKCCW_STASYNC_B32 0
#endif
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
#if OKCCW_STASYNC_B32
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(__float_as_uint(a)), "r"(__float_as_uint(b)), "r"(__float_as_uint(c)),
                  "r"(__float_as_uint(d)), "r"(rbar) : "memory");
#else
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
#endif
}
"""
_CU_OKCCW_NO_SM90A_2 = """#if !OKCCW_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
"""
_CU_OKCCW_NO_SM90A_3 = """#if !OKCCW_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
"""
_CU_OKCCW_NO_SM90A_4 = """#if !OKCCW_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
"""
_CU_named_arrive = """__device__ __forceinline__ void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
"""
_CU_st_sh_v4_2 = """__device__ __forceinline__ void st_sh_v4(uint32_t addr, float a, float b, float c, float d) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
"""
_CU_gtime_2 = """__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
"""
_CU_clk = """__device__ __forceinline__ long long clk() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
"""
_CU_prmt = """__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
"""
_CU_ld_sh_u2 = """__device__ __forceinline__ uint2 ld_sh_u2(uint32_t addr) {
  uint2 v; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory"); return v;
}
"""
_CU_ld_sh_v4_2 = """__device__ __forceinline__ float4 ld_sh_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
"""
_CU_ld_sh_bf16f = """__device__ __forceinline__ float ld_sh_bf16f(uint32_t addr) {
  unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return __uint_as_float((uint32_t)v << 16);
}
"""
_CU_dec_block_2 = """__device__ __forceinline__ void dec_block(uint4 (&A)[4], uint32_t ca, uint32_t t0, uint32_t t1) {
"""
_CU_wgmma_rs_ = """template <int N> __device__ __forceinline__ void wgmma_rs_(float (&d)[N / 2], const uint4& a, uint64_t db);
"""
_CU_OKCCW_NO_SM90A_5 = _wgmma_specs('wgmma_rs_', 'OKCCW_NO_SM90A', range(8, 257, 8), rs=True)
_CU_Args_2 = """struct Args {
  const uint8_t* Wc;
  void* out;
  unsigned long long* dbg;
  const uint2* eblk;
  int m, N, KB, S, stages, wcap;
  uint32_t t0, t1;
  uint32_t off_rbuf, off_sout, off_ebuf, off_epart, off_bars;
  unsigned long long kbp;
  int kb8;
  unsigned long long jmap;
  uint32_t ownp;
  int capj;
};

template <int BN, int KPS>
struct Cfg2 {
  static constexpr int NWGC = OKCCW_NWGC;
  static constexpr int PWARP = 4 * NWGC;
  static constexpr int THREADS = 32 * (PWARP + 1 + 4);
  static constexpr int EPB = NWGC * BN * 256;
  static constexpr int CTILE = 6144;
  static constexpr int WSEG = 1536;
  static constexpr int BTILE = BN * 128;
  static constexpr int SB = KPS * (CTILE + BTILE);
  static constexpr int NJ = BN / 8;
  static constexpr int SROW = 48;
  static constexpr int SOUTW = BN * SROW;
};

"""
_CU_cwk = """__global__ void __launch_bounds__(32 * (4 * OKCCW_NWGC + 5), 1)
cwk(const __grid_constant__ CUtensorMap tmx, const Args a) {
#if OKCCW_NO_SM90A
  asm volatile("trap;");
#else
  static_assert(NWG == 1, "cw2: 64 rows per CTA");
  static_assert(OKCCW_EHELP, "cw2: escapes by helper warps (in-consumer escapes measured 1-3 us slower)");
  using C = Cfg2<BN, KPS>;
  constexpr int NJ = C::NJ;
  const uint64_t t_entry = OKCCW_ST ? gtime() : 0ull;
  const long long c_entry = OKCCW_ST ? clk() : 0ll;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  uint32_t s_, cl_;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(s_));
  asm("mov.u32 %0, %%clusterid.x;" : "=r"(cl_));
  const int s = (int)s_, rt = (int)cl_;
  const int STG = a.stages, S = a.S;
  const int kb_lo = (int)((a.kbp >> (8 * s)) & 0xFFull);
  const int nk = (s + 1 < 8 ? (int)((a.kbp >> (8 * (s + 1))) & 0xFFull) : a.kb8) - kb_lo;
  const int nkm = OKCCW_TAIL1 ? nk - 1 : nk;
  const int nst = (nkm + KPS - 1) / KPS + (OKCCW_TAIL1 ? 1 : 0);
  auto sb0 = [&](int i) { return (OKCCW_TAIL1 && i == nst - 1) ? nk - 1 : i * KPS; };
  auto snk = [&](int i) { return (OKCCW_TAIL1 && i == nst - 1) ? 1 : min(KPS, nkm - i * KPS); };
  auto sbytes = [&](int i) { return (uint32_t)(snk(i) * C::CTILE + (OKCCW_X3D ? KPS : snk(i)) * C::BTILE); };
  const int capj = a.capj;
  const uint32_t rbuf = base + a.off_rbuf, sout = base + a.off_sout, ebuf = base + a.off_ebuf, bars = base + a.off_bars;
  const uint32_t epart = base + a.off_epart;
  const uint32_t rbar = bars + (uint32_t)(16 * STG);
  unsigned long long* dbg = OKCCW_ST ? a.dbg + (size_t)blockIdx.x * 24 : nullptr;

  if (warp == C::PWARP) {
    const bool l0 = (tid & 31) == 0;
    asm volatile("{\\n.reg .pred P;\\nsetp.ne.b32 P, %1, 0;\\n@P prefetch.tensormap [%0];\\n}\\n"
                 :: "l"(&tmx), "r"((int)l0) : "memory");
    const uint64_t pw = pol_first(), px = pol_last();
    const uint8_t* wsrc = a.Wc + ((size_t)rt * a.KB + kb_lo) * C::CTILE;
    const int n0 = STG < nst ? STG : nst;
    auto issue_w = [&](int i) {
      bulk_g2s_p(base + (uint32_t)(i * C::SB + C::BTILE * KPS), wsrc + (size_t)sb0(i) * C::CTILE,
                 (uint32_t)(snk(i) * C::CTILE), bars + 8 * i, pw, l0);
    };
    auto issue_x = [&](int i) {
      if constexpr (OKCCW_X3D) {
        tma3d_p(base + (uint32_t)(i * C::SB), &tmx, 0, 0, kb_lo + sb0(i), bars + 8 * i, px, l0);
      } else {
#pragma unroll 1
        for (int j = 0; j < snk(i); ++j)
          tma2d_p(base + (uint32_t)(i * C::SB + j * C::BTILE), &tmx, (kb_lo + sb0(i) + j) * 64, 0, bars + 8 * i, px, l0);
      }
    };
    mbar_init_p(bars, 1, l0);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx_p(bars, sbytes(0) + (uint32_t)(32 * a.wcap), l0);
    issue_w(0);
    issue_x(0);
    bulk_g2s_p(ebuf, a.eblk + (size_t)blockIdx.x * 4 * a.wcap, (uint32_t)(32 * a.wcap), bars, pw, l0);
    if (OKCCW_ST && l0) dbg[15] = gtime();
#pragma unroll 1
    for (int i = 1; i < n0; ++i) mbar_init_p(bars + 8 * i, 1, l0);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll 1
    for (int i = 1; i < n0; ++i) {
      mbar_expect_tx_p(bars + 8 * i, sbytes(i), l0);
      if (OKCCW_ORDER == 0) { issue_x(i); issue_w(i); }
      else { issue_w(i); issue_x(i); }
      if (OKCCW_ST && l0 && i < 4) dbg[15 + i] = gtime();
    }
#pragma unroll 1
    for (int i = n0; i < STG; ++i) mbar_init_p(bars + 8 * i, 1, l0);
#pragma unroll 1
    for (int i = 0; i < STG; ++i) mbar_init_p(bars + 8 * (STG + i), C::PWARP + 4, l0);
    if (S > 1) mbar_init_p(rbar, 1, l0);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (S > 1 && s < NJ)
      mbar_expect_tx_p(rbar, (uint32_t)((S - 1) * ((a.ownp >> (4 * s)) & 0xFu) * 2048), l0);
    if (OKCCW_ST && l0) {
      uint32_t smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      dbg[2] = gtime();
      dbg[0] = t_entry;
      dbg[1] = (unsigned long long)smid | ((unsigned long long)s << 32);
      dbg[19] = (unsigned long long)c_entry;
    }
  }
  __syncthreads();
  if (S > 1) cluster_arrive_rlx();
  if (warp == C::PWARP) {
    const bool l0 = (tid & 31) == 0;
    const uint64_t pw = pol_first(), px = pol_last();
    const uint8_t* wsrc = a.Wc + ((size_t)rt * a.KB + kb_lo) * C::CTILE;
    int st = 0; uint32_t ph = 1;
    long long pw_acc = 0;
    for (int i = STG; i < nst; ++i) {
      const int kb = sb0(i);
      const int nkb = snk(i);
      const long long tw0 = OKCCW_ST ? clk() : 0;
      mbar_wait(bars + 8 * (STG + st), ph ^ 1);
      if (OKCCW_ST) pw_acc += clk() - tw0;
      const uint32_t fb = bars + 8 * st;
      mbar_expect_tx_p(fb, sbytes(i), l0);
      const uint32_t sd = base + (uint32_t)(st * C::SB);
      if constexpr (OKCCW_X3D) {
        tma3d_p(sd, &tmx, 0, 0, kb_lo + kb, fb, px, l0);
      } else {
#pragma unroll 1
        for (int j = 0; j < nkb; ++j) tma2d_p(sd + j * C::BTILE, &tmx, (kb_lo + kb + j) * 64, 0, fb, px, l0);
      }
      bulk_g2s_p(sd + C::BTILE * KPS, wsrc + (size_t)kb * C::CTILE, (uint32_t)(nkb * C::CTILE), fb, pw, l0);
      if (++st == STG) { st = 0; ph ^= 1; }
    }
    if (OKCCW_ST && l0) { dbg[10] = gtime(); dbg[12] = (unsigned long long)pw_acc; }
    return;
  }

  if (warp > C::PWARP) {
    const int hw = warp - C::PWARP - 1, lane = tid & 31;
    const int g = lane >> 2, t2 = 2 * (lane & 3);
    float ea[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) ea[i] = 0.f;
    uint32_t ep = ebuf + (uint32_t)(hw * a.wcap * 8);
    uint2 en = make_uint2(0u, 0u);
    int st = 0; uint32_t ph = 0;
"""
_CU_ld_sh_bf16f_2 = """#pragma unroll
        for (int jj = 0; jj < NJ; ++jj) {
          const float x0 = ld_sh_bf16f(xa + jj * 1024 + s0), x1 = ld_sh_bf16f(xa + jj * 1024 + 128 + s1);
          ea[4 * jj + 0] = fmaf(w0, x0, ea[4 * jj + 0]);
          ea[4 * jj + 1] = fmaf(w0, x1, ea[4 * jj + 1]);
          ea[4 * jj + 2] = fmaf(w1, x0, ea[4 * jj + 2]);
          ea[4 * jj + 3] = fmaf(w1, x1, ea[4 * jj + 3]);
        }
      }
      __syncwarp();
      mbar_arrive_if(bars + 8 * (STG + st), lane == 0);
      if (++st == STG) { st = 0; ph ^= 1; }
    }
    named_sync(2, 128 * C::NWGC + 128);
    const uint32_t pp = OKCCW_PLAYOUT ? epart + (uint32_t)((hw * 32 + lane) * 16)
                                      : epart + (uint32_t)((hw * 32 + lane) * (BN / 2) * 4);
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj)
      st_sh_v4(pp + (uint32_t)(jj * (OKCCW_PLAYOUT ? 2048 : 16)), ea[4 * jj], ea[4 * jj + 1], ea[4 * jj + 2], ea[4 * jj + 3]);
    if (OKCCW_ST && hw == 0 && lane == 0) dbg[5] = gtime();
    named_arrive(1, 128 * C::NWGC + 128);
    return;
  }

  const int wg = warp >> 2, wl = warp & 3, lane = tid & 31;
  const uint32_t t0 = a.t0, t1 = a.t1;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
  long long cw_acc = 0, cb_acc = 0;
  {
    int st = 0; uint32_t ph = 0, pst = 0;
    for (int i = 0; i < nst; ++i) {
      const int nkb = snk(i);
      const long long tc0 = OKCCW_ST ? clk() : 0;
      mbar_wait(bars + 8 * st, ph);
      const long long tc1 = OKCCW_ST ? clk() : 0;
      if (OKCCW_ST && tid == 0 && i == 0) dbg[3] = gtime();
      if (OKCCW_ST && tid == 0 && i == nst - 1) dbg[11] = gtime();
      const uint32_t sd = base + (uint32_t)(st * C::SB);
      const uint32_t ca = sd + C::BTILE * KPS + (uint32_t)(wl * C::WSEG + lane * 16);
      const uint64_t db = desc_sw128(sd);
      if constexpr (OKCCW_HMODE != 4) {
        constexpr int JPW = (KPS + C::NWGC - 1) / C::NWGC;
        uint4 A[JPW][4];
#pragma unroll
        for (int jj = 0; jj < JPW; ++jj) {
          const int j = jj * C::NWGC + wg;
          if (j < nkb) {
            dec_block(A[jj], ca + j * C::CTILE, t0, t1);
            wg_fence();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              if constexpr (OKCCW_HMODE == 9) acc[kk] += __uint_as_float(A[jj][kk].x ^ A[jj][kk].y ^ A[jj][kk].z ^ A[jj][kk].w) * 1e-30f;
              else wgmma_rs_<BN>(acc, A[jj][kk], db + (uint64_t)((j * C::BTILE + kk * 32) >> 4));
            }
          }
        }
      }
      wg_commit();
      if constexpr (OKCCW_EARLYREL) {
        wg_wait<0>();
        if (OKCCW_ST) { const long long tc2 = clk(); cw_acc += tc1 - tc0; cb_acc += tc2 - tc1; }
        mbar_arrive_if(bars + 8 * (STG + st), lane == 0);
      } else {
        wg_wait<1>();
        if (OKCCW_ST) { const long long tc2 = clk(); cw_acc += tc1 - tc0; cb_acc += tc2 - tc1; }
        if (i > 0) mbar_arrive_if(bars + 8 * (STG + pst), lane == 0);
      }
      pst = st;
      if (++st == STG) { st = 0; ph ^= 1; }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
  if (OKCCW_ST && tid == 0) { dbg[4] = gtime(); dbg[13] = (unsigned long long)cw_acc; dbg[14] = (unsigned long long)cb_acc; }

  constexpr int NMERGE = 128 * C::NWGC + 128;
  named_sync(2, NMERGE);
  if (wg > 0) {
    const uint32_t pp = OKCCW_PLAYOUT ? epart + (uint32_t)((wg * NJ * 128 + wl * 32 + lane) * 16)
                                      : epart + (uint32_t)(((wg * 4 + wl) * 32 + lane) * (BN / 2) * 4);
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj)
      st_sh_v4(pp + (uint32_t)(jj * (OKCCW_PLAYOUT ? 2048 : 16)), acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3]);
    named_arrive(1, NMERGE);
    return;
  }
  named_sync(1, NMERGE);
#pragma unroll 1
  for (int src = 0; src < C::NWGC; ++src) {
    const uint32_t pp = OKCCW_PLAYOUT ? epart + (uint32_t)((src * NJ * 128 + wl * 32 + lane) * 16)
                                      : epart + (uint32_t)(((src * 4 + wl) * 32 + lane) * (BN / 2) * 4);
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj) {
      const float4 q = ld_sh_v4(pp + (uint32_t)(jj * (OKCCW_PLAYOUT ? 2048 : 16)));
      acc[4 * jj] += q.x; acc[4 * jj + 1] += q.y; acc[4 * jj + 2] += q.z; acc[4 * jj + 3] += q.w;
    }
  }

  const int ntok = min(BN, a.m);
  const uint32_t so = sout + (uint32_t)(wl * C::SOUTW);
  const uint32_t srow = so + (uint32_t)((lane & 7) * C::SROW + ((lane >> 3) & 1) * 16);
  __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)rt * 64 + wl * 16;
  if (S == 1) {
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj)
      stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_bf16(acc[4 * jj], acc[4 * jj + 1]),
                        pack_bf16(acc[4 * jj + 2], acc[4 * jj + 3]));
    __syncwarp();
#pragma unroll 1
    for (int c = lane; c < 2 * ntok; c += 32)
      st_gl_v4(outp + (size_t)(c >> 1) * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)((c >> 1) * C::SROW + (c & 1) * 16)));
  } else {
    cluster_wait_acq();
"""
_CU_ow_2 = """#pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
        const int ow = (int)((a.jmap >> (8 * jj)) & 0xFull), sl = (int)((a.jmap >> (8 * jj + 4)) & 0xFull);
        if (ow != s) continue;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
"""
_CU_SK_ISSUE_PER_WARP = """#ifndef SK_ISSUE_PER_WARP
#define SK_ISSUE_PER_WARP 0
#endif
#ifndef SK_LATE_CLUSTER_WAIT
#define SK_LATE_CLUSTER_WAIT 0
#endif
#ifndef SK_X_BULK
#define SK_X_BULK 0
#endif

"""
_CU_mbar_wait_cluster = "".join([
    _CU_mbar_wait_cl.replace('mbar_wait_cl', 'mbar_wait_cluster'),
    """__device__ __forceinline__ void tma_load_1d(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
""",
])
_CU_mma16816_3 = _CU_mma16816.replace("""

""", """
""")
_CU_gtime_3 = "".join([
    """__device__ __forceinline__ uint64_t gtime() {
  uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__device__ __forceinline__ long long clk() { long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); return c; }

""",
    _CU_dec8.replace("""}
""", """}

""").replace(' prmt(t0, t1, __umulhi', ' prmt(tb0, tb1, __umulhi').replace('t0, t1', 'ta0, ta1').replace('t1', """ta1,
                                      uint32_t tb0, uint32_t tb1""").replace('t0', 'ta0'),
])
_CU_bool = """template <int NB, int G, int WK, int KC, bool ROUTER, int S, int CPC, bool COMP>
"""
_CU_Cfg_4 = """struct Cfg {
  static constexpr int NWC = G * WK;
  static constexpr int NTH = NWC * 32;
  static constexpr int KCW = KC / WK;
  static constexpr int TILE_BYTES = COMP ? 384 : 512;
  static constexpr int CHUNK_BYTES = G * KC * TILE_BYTES;
  static constexpr int WARP_U4 = KCW * TILE_BYTES / 16;
  static constexpr int ROWS = G * 16;
  static constexpr int RS = ROWS + 4;
  static constexpr int RPS = ROWS / S;
  static constexpr int TOK = NB * 8;
  static constexpr int XREGS = ROUTER ? KCW : 2 * KCW;
  static constexpr int XV4 = XREGS / 4;
  static constexpr int XU = ROUTER ? KC : 2 * KC;
  static constexpr int KPC = ROUTER ? 8 * KC : 16 * KC;
  static constexpr int NU = CPC * XU;
  static constexpr int RSU = NU + ((4 - NU % 8) % 8);
  static constexpr int ESC_MAX = COMP ? 2048 : 0;
  static constexpr int ESC_HDR = ((ROWS + 1) * 2 + 3) / 4 * 4;
  static constexpr int XS_OFF = CPC * CHUNK_BYTES;
  static constexpr int RED_OFF = XS_OFF + TOK * RSU * 16;
  static constexpr int RECV_OFF = RED_OFF + WK * TOK * RS * 4;
  static constexpr int ESC_OFF = RECV_OFF + (S > 1 ? S * TOK * RPS * 4 : 0);
  static constexpr int BAR_OFF = ESC_OFF + ESC_MAX;
  static constexpr int SMEM = BAR_OFF + (CPC + 3) * 8;
  static constexpr int OUT_IT = (TOK * ROWS + NTH - 1) / NTH;
  static_assert(XREGS % 4 == 0, "x run must be whole 16-byte loads");
  static_assert(!COMP || KCW % 4 == 0, "compressed warp group = whole 16-byte code segments");
  static_assert(ROWS % S == 0, "reduce-scatter rows");
  static_assert(NU * 8 <= 65536, "escape k index is 16 bits");
  static_assert(SMEM <= 232448 - 1024, "smem");
};

template <class C, int WK, bool COMP>
__device__ __forceinline__ float cta_partial(const float* red, const uint8_t* sm, int tok, int r) {
  float sum = 0.f;
#pragma unroll
  for (int q = 0; q < WK; ++q) sum += red[(q * C::TOK + tok) * C::RS + r];
  if constexpr (COMP) {
    const uint16_t* off = reinterpret_cast<const uint16_t*>(sm + C::ESC_OFF);
    const uint32_t* ent = reinterpret_cast<const uint32_t*>(sm + C::ESC_OFF + C::ESC_HDR);
    const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(sm + C::XS_OFF) + tok * C::RSU * 8;
    const int e1 = off[r + 1];
#pragma unroll 1
    for (int e = off[r]; e < e1; ++e) {
      const uint32_t en = ent[e];
      sum = fmaf(__uint_as_float(en & 0xffff0000u), __bfloat162float(xh[en & 0xffffu]), sum);
    }
  }
  return sum;
}

struct Args {
  const uint4* Wp; const __nv_bfloat16* x; void* out; long long* dbg; const uint8_t* esc;
  int m, N, K, esc_bytes;
  uint32_t ta0, ta1, tb0, tb1;
};

"""
_CU_SK_TL_2 = """#ifdef SK_TL
#define STAMP(i) do { if (threadIdx.x == 0) tl[i] = clk(); } while (0)
#else
#define STAMP(i) do { } while (0)
#endif

"""
_CU_skgemv = """__global__ void __launch_bounds__(Cfg<NB, G, WK, KC, ROUTER, S, CPC, COMP>::NTH, 1) skgemv(const Args a) {
  using C = Cfg<NB, G, WK, KC, ROUTER, S, CPC, COMP>;
  extern __shared__ __align__(1024) uint8_t smem[];
"""
_CU_m_eff = """#pragma unroll 1
    for (int tok = 0; tok < m_eff; ++tok) {
"""
_CU_tma_load_1d = """#pragma unroll 1
      for (int tok = 0; tok < m_eff; ++tok)
        tma_load_1d(sbase + C::XS_OFF + tok * C::RSU * 16, xg + (size_t)tok * a.K, C::NU * 16, xbar);
    }
    if (COMP) {
      mbar_expect_tx(ebar, (uint32_t)a.esc_bytes);
      tma_load_1d(sbase + C::ESC_OFF, a.esc + (size_t)blockIdx.x * a.esc_bytes, (uint32_t)a.esc_bytes, ebar);
    }
"""
_CU_ring = """#pragma unroll
  for (int b = 0; b < NB; ++b) { acc[b][0] = 0.f; acc[b][1] = 0.f; acc[b][2] = 0.f; acc[b][3] = 0.f; }
  const uint4* ring = reinterpret_cast<const uint4*>(smem);
  const uint4* xsp = reinterpret_cast<const uint4*>(smem + C::XS_OFF) + g * C::RSU + 4 * v0 + t;
#pragma unroll
  for (int c = 0; c < CPC; ++c) {
    mbar_wait(full0 + 8 * c, 0);
"""
_CU_SK_TL_3 = """#ifdef SK_TL
    if (c == 0) STAMP(4);
    if (c == CPC - 1) STAMP(5);
#endif
    const uint4* xp = xsp + c * C::XU;
    uint32_t xb[NB][C::XREGS];
"""
_CU_make_uint4 = """#pragma unroll
      for (int v = 0; v < C::XV4; ++v) {
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (8 * b + g < m_eff) q = xp[b * 8 * C::RSU + 4 * v];
        xb[b][4 * v + 0] = q.x; xb[b][4 * v + 1] = q.y; xb[b][4 * v + 2] = q.z; xb[b][4 * v + 3] = q.w;
      }
    }
    if constexpr (COMP) {
      const uint4* wp = ring + c * (C::CHUNK_BYTES / 16) + warp * C::WARP_U4 + lane;
      uint4 lw[C::KCW / 2], cw[C::KCW / 4];
#pragma unroll
      for (int q = 0; q < C::KCW / 2; ++q) lw[q] = wp[q * 32];
#pragma unroll
      for (int q = 0; q < C::KCW / 4; ++q) cw[q] = wp[(C::KCW / 2 + q) * 32];
#pragma unroll
      for (int kk = 0; kk < C::KCW; ++kk) {
        const uint4 l = lw[kk >> 1];
        const uint4 c4 = cw[kk >> 2];
        const uint32_t cc = (kk & 3) == 0 ? c4.x : (kk & 3) == 1 ? c4.y : (kk & 3) == 2 ? c4.z : c4.w;
        const uint4 w = dec8((kk & 1) ? l.z : l.x, (kk & 1) ? l.w : l.y, cc, a.ta0, a.ta1, a.tb0, a.tb1);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          if (ROUTER) mma16816(acc[b], w, xb[b][kk], xb[b][kk]);
          else mma16816(acc[b], w, xb[b][2 * kk], xb[b][2 * kk + 1]);
        }
      }
    } else {
      const uint4* ap = ring + c * (C::CHUNK_BYTES / 16) + (j * KC + kq * C::KCW) * 32 + lane;
"""
_CU_mma16816_4 = _CU_mma16816_5
_CU_idx_4 = """#pragma unroll
    for (int it = 0; it < C::OUT_IT; ++it) {
      const int idx = tid + it * C::NTH;
      const int tok = idx / C::ROWS, r = idx % C::ROWS;
      if (tok < m_eff && r / C::RPS == s) {
        mbar_wait_cluster(rfull, 0);
        const int rr = r - s * C::RPS;
        float sum = mine[it];
"""
_CU_SK_TL_4 = """#ifdef SK_TL
  STAMP(10);
  if (threadIdx.x == 0 && a.dbg) {
    long long* d = a.dbg + (size_t)blockIdx.x * 16;
    d[0] = (long long)g0; d[1] = (long long)gtime();
    for (int i = 0; i < 11; ++i) d[2 + i] = tl[i] - tl[0];
  }
#endif
}

"""
_CU_OKCM8_NO_SM90A_4 = """#define OKCM8_NO_SM90A 1
#else
#define OKCM8_NO_SM90A 0
#endif
#ifndef OKCM8_HMODE
#define OKCM8_HMODE 0
#endif
#ifndef OKCM8_PIPE
#define OKCM8_PIPE 1
#endif
#ifndef OKCM8_G
#define OKCM8_G 1
#endif
#ifndef OKCM8_TMAST
#define OKCM8_TMAST 1
#endif
#ifndef OKCM8_STGMAX
#define OKCM8_STGMAX 8
#endif
#ifndef OKCM8_PUBT
#define OKCM8_PUBT 0
#endif
#ifndef OKCM8_DEPL
#define OKCM8_DEPL 0
#endif
#ifndef OKCM8_LEAN
#define OKCM8_LEAN 1
#endif
#ifndef OKCM8_WGOFF
#define OKCM8_WGOFF 0
#endif
#ifndef OKCM8_NOWAIT
#define OKCM8_NOWAIT 0
#endif
#ifndef OKCM8_NOLOAD
#define OKCM8_NOLOAD 0
#endif
#define OKCM8_XB 0
#define OKCM8_HP 0
#define OKCM8_RSP 0
#define OKCM8_AB 0
#define OKCM8_PA 1
#define OKCM8_EP5 0
#ifndef OKCM8_ST
#define OKCM8_ST 0
#endif

"""
_CU_mbar_wait_10 = """__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
#pragma unroll 1
  for (int it = 0; it < (1 << 24); ++it) {
    asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\\nselp.u32 %0, 1, 0, P1;\\n}\\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (ok) return;
  }
  asm volatile("trap;");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  uint32_t ok;
#pragma unroll 1
  for (int it = 0; it < (1 << 24); ++it) {
    asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\\n"
                 "selp.u32 %0, 1, 0, P1;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (ok) return;
  }
  asm volatile("trap;");
}
"""
_CU_OKCM8_NO_SM90A_5 = """#if !OKCM8_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
"""
_CU_OKCM8_NO_SM90A_6 = """#if !OKCM8_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
"""
_CU_OKCM8_NO_SM90A_7 = """#if !OKCM8_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
"""
_CU_reg_dec = """template <int NREG> __device__ __forceinline__ void reg_dec() {
#if !OKCM8_NO_SM90A
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" :: "n"(NREG) : "memory");
#endif
}
template <int NREG> __device__ __forceinline__ void reg_inc() {
#if !OKCM8_NO_SM90A
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" :: "n"(NREG) : "memory");
#endif
}
"""
_CU_st_gl_f4 = _CU_st_gl_f4_2
_CU_dec8_2 = _CU_dec8.replace('* 16u', '<< 4').replace('__umulhi(cm, 0x10000u)', 'cm >> 16')
_CU_fix_one = """__device__ __forceinline__ void fix_one(uint4 (&A)[4], bool p, uint32_t sl, const uint4& f) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const bool q = p && sl == (uint32_t)kk;
    A[kk].x = q ? f.x : A[kk].x; A[kk].y = q ? f.y : A[kk].y; A[kk].z = q ? f.z : A[kk].z; A[kk].w = q ? f.w : A[kk].w;
  }
}
__device__ __forceinline__ void patch_block(uint4 (&A)[4], const uint4& r0, const uint4& r1, uint32_t eent, int lane) {
  const uint32_t cnt = r0.x & 2047u;
  fix_one(A, cnt != 0u && (int)(r0.y & 31u) == lane, r0.y >> 5, r1);
  if (cnt > 1u) {
    uint32_t ea = eent + (r0.x >> 11) * 32u;
#pragma unroll 1
    for (uint32_t e = 1; e < cnt; ++e, ea += 32) {
      const uint4 x0 = ld_sh_u4(ea), x1 = ld_sh_u4(ea + 16);
      fix_one(A, (int)(x0.y & 31u) == lane, x0.y >> 5, x1);
    }
  }
}

"""
_CU_wgmma_rs = """template <int N> __device__ __forceinline__ void wgmma_rs(float (&d)[N / 2], const uint4& a, uint64_t db);
"""
_CU_wgmma_ss = """template <int N> __device__ __forceinline__ void wgmma_ss(float (&d)[N / 2], uint64_t da, uint64_t db);
"""
_CU_OKCM8_NO_SM90A_8 = "".join([
    _wgmma_specs('wgmma_rs', 'OKCM8_NO_SM90A', range(80, 193, 16), rs=True),
    _wgmma_specs('wgmma_ss', 'OKCM8_NO_SM90A', range(80, 193, 16)),
])
_CU_Args_3 = """struct Args {
  const uint8_t* Wc;
  __nv_bfloat16* out;
  float4* ws;
  unsigned* cnt;
  const uint8_t* patch;
  unsigned long long* dbg;
  int m, N, KB, P, stages, pbytes, nkmax, mode;
  uint32_t t0, t1;
  uint32_t kr[4];
  uint32_t off_recv, off_patch, off_bars;
};

"""
_CU_m8k = """m8k(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
"""
_CU_cta_2 = """#pragma unroll 1
    for (int i = 1; i < STG; ++i) mbar_init_p(bars + 8 * i, 1, l0);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
"""
_CU_issue = """#pragma unroll 1
    for (int i = 1; i < n0; ++i) issue(i, i);
"""
_CU_mbar_wait_11 = """#pragma unroll 1
    for (int i = STG; i < nb; ++i) {
      mbar_wait(bars + 8 * (STG + st), ph);
      issue(i, st);
      if (++st == STG) { st = 0; ph ^= 1; }
    }
    if (OKCM8_ST && l0) dbg[2] = gtime();
    if (!single && P > 1 && p == P - 1) {
      constexpr uint32_t CH = (uint32_t)(C::NJ / 2) * 2048u;
      mbar_expect_tx_p(xbar, (uint32_t)nsrc * 2u * CH, l0);
      const unsigned* fl = a.cnt + (rt * 2 + rr) * 4 + (lane < nsrc ? lane : 0);
      int done = 0, it = 0;
"""
_CU_src_2 = """#pragma unroll 1
          for (int q = done; q < pre; ++q) {
            const char* src = reinterpret_cast<const char*>(a.ws + ((size_t)((rt * 2 + rr) * 3 + q) * C::NJ) * 128);
"""
_CU_ld_sh_u4_3 = """#pragma unroll 1
        for (uint32_t e = 0; e < nfb; ++e, ea += 32) {
          const uint4 x0 = ld_sh_u4(ea), x1 = ld_sh_u4(ea + 16);
          fix_one(A, (int)(x0.x & 31u) == lane, (x0.x >> 5) & 3u, x1);
        }
      }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        wgmma_rs<BN>(acc, A[kk], db0 + (uint64_t)(((sl * C::SB) >> 4) + kk * 2));
      wg_commit();
      if constexpr (!OKCM8_DEPL) {
        wg_wait<1>();
        if (!first) mbar_arrive_if(bars + 8 * (STG + (sl + R - 1) % R), lane == 0);
      }
    };
#pragma unroll 1
    for (; i + R <= nkh; i += R) {
      [&]<int... S_>(std::integer_sequence<int, S_...>) {
        ((S_ % 2 == 0 ? stage(std::integral_constant<int, S_>{}, A0, Ra, Rb, i + S_, i + S_ == 0)
                      : stage(std::integral_constant<int, S_>{}, A1, Rb, Ra, i + S_, false)), ...);
      }(std::make_integer_sequence<int, R>{});
      static_assert(R % 2 == 0, "lean loop: even ring depth");
      phl ^= 1u;
    }
    [&]<int... S_>(std::integer_sequence<int, S_...>) {
      ((i + S_ < nkh ? (S_ % 2 == 0 ? stage(std::integral_constant<int, S_>{}, A0, Ra, Rb, i + S_, i + S_ == 0)
                                    : stage(std::integral_constant<int, S_>{}, A1, Rb, Ra, i + S_, false))
                     : void()), ...);
    }(std::make_integer_sequence<int, R>{});
    const int done = nkh;
    pst0 = done > 0 ? (done - 1) % R : -1;
    pst1 = (OKCM8_DEPL && done > 1) ? (done - 2) % R : -1;
    st = done % R;
    ph = (uint32_t)((done / R) & 1);
  } else {
    constexpr int G = (OKCM8_G == 2 && BN <= 128) ? 2 : 1;
    uint4 Ab[2][G][4];
#pragma unroll 1
    for (int g = 0; g < nkh; g += 2 * G) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int i = g + G * u;
        if (i >= nkh) break;
        const bool two = G == 2 && i + 1 < nkh;
        uint4 L0[3], L1[3], R0, R1;
        const int s0 = st;
        const uint32_t sd0 = take(i, L0, R0);
        const int s1 = two ? st : -1;
        const uint32_t sd1 = two ? take(i + 1, L1, R1) : sd0;
        long long ck1 = 0, ck2 = 0, ck3 = 0;
        if (OKCM8_ST == 2) ck1 = clock64();
        if constexpr (OKCM8_HMODE != 4 && SS) {
          const uint64_t d0 = desc_sw128(sd0), a0 = desc_sw128(sd0 + C::XT + h * C::CTILE);
          wg_fence();
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wgmma_ss<BN>(acc, a0 + (uint64_t)(kk * 2), d0 + (uint64_t)(kk * 2));
          if (two) {
            const uint64_t d1 = desc_sw128(sd1), a1 = desc_sw128(sd1 + C::XT + h * C::CTILE);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wgmma_ss<BN>(acc, a1 + (uint64_t)(kk * 2), d1 + (uint64_t)(kk * 2));
          }
          wg_commit();
          wg_wait<1>();
        } else if constexpr (OKCM8_HMODE != 4) {
          decode(Ab[u][0], L0, R0);
          if (two) decode(Ab[u][G - 1], L1, R1);
          if constexpr (OKCM8_HMODE == 1) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) acc[kk] += __uint_as_float(Ab[u][0][kk].x ^ Ab[u][G - 1][kk].y) * 1e-30f;
          } else {
            if (OKCM8_ST == 2) { asm volatile("" ::: "memory"); ck2 = clock64(); }
            wg_fence();
            const uint64_t d0 = desc_sw128(sd0), d1 = desc_sw128(sd1);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) wgmma_rs<BN>(acc, Ab[u][0][kk], d0 + (uint64_t)(kk * 2));
            if (two) {
#pragma unroll
              for (int kk = 0; kk < 4; ++kk) wgmma_rs<BN>(acc, Ab[u][G - 1][kk], d1 + (uint64_t)(kk * 2));
            }
            wg_commit();
            if (OKCM8_ST == 2) ck3 = clock64();
            wg_wait<1>();
            if (OKCM8_ST == 2) { const long long ck4 = clock64(); cyc[1] += ck2 - ck1; cyc[2] += ck3 - ck2; cyc[3] += ck4 - ck3; }
          }
        }
        release_prev();
        pst0 = s0; pst1 = s1;
      }
    }
  }
  wg_wait<0>();
  release_prev();
"""
_CU_st_async_v4_3 = """#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
      st_async_v4(rb + (uint32_t)((j * 128 + t128) * 16), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3], rm);
    if (OKCM8_ST && t128 == 0) dbg[8] = gtime();
"""
_CU_mbar_wait_12 = """#pragma unroll 1
    for (int i = nkh; i < nb; ++i) {
      mbar_wait(bars + 8 * st, ph);
      mbar_arrive_if(bars + 8 * (STG + st), lane == 0);
      if (++st == STG) { st = 0; ph ^= 1; }
    }
    return;
  }
  if (!single) {
    cluster_wait_acq();
    mbar_wait_cl(rbar, 0);
    if (OKCM8_ST && t128 == 0) dbg[9] = gtime();
#pragma unroll
    for (int j = 0; j < C::NJ; ++j) {
      const float4 q = ld_sh_v4(recv + (uint32_t)((j * 128 + t128) * 16));
      acc[4 * j] += q.x; acc[4 * j + 1] += q.y; acc[4 * j + 2] += q.z; acc[4 * j + 3] += q.w;
    }
  }
  const int tile = rt;
  if (P > 1) {
    const int hb = 2 + h;
    if (single || p < P - 1) {
      float4* dst = a.ws + ((size_t)((tile * 2 + h) * 3 + srcq) * C::NJ) * 128 + t128;
      if constexpr (OKCM8_PUBT) {
        named_sync(hb, 128);
"""
_CU___threadfence = """#pragma unroll
        for (int j = 0; j < C::NJ; ++j) st_gl_f4(dst + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
        __threadfence();
        named_sync(hb, 128);
        if (t128 == 0) atomicExch(a.cnt + (tile * 2 + h) * 4 + srcq, 1u);
      }
      if (OKCM8_ST && t128 == 0) dbg[10] = gtime();
      return;
    }
    mbar_wait(xbar, 0);
    if (OKCM8_ST && t128 == 0) dbg[15] = gtime();
    const int s0 = nb >= STG ? nb % STG : 0;
#pragma unroll 1
    for (int q = 0; q < nsrc; ++q) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const uint32_t cb = base + (uint32_t)(((s0 + 2 * q + c) % STG) * C::SB) + (uint32_t)(t128 * 16);
#pragma unroll
        for (int jj = 0; jj < C::NJ / 2; ++jj) {
          const int j = c * (C::NJ / 2) + jj;
          const float4 v = ld_sh_v4(cb + (uint32_t)(jj * 2048));
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
      }
    }
    if (t128 < nsrc) a.cnt[(tile * 2 + h) * 4 + t128] = 0u;
    if (OKCM8_ST && t128 == 0) dbg[3] = gtime();
  }
  named_sync(2 + h, 128);
  const uint32_t stg = recv;
  if constexpr (OKCM8_TMAST) {
    const uint32_t cch = (uint32_t)(2 * wl + ((lane >> 3) & 1));
    const uint32_t srow = stg + (uint32_t)((lane & 7) * 128) + ((cch ^ (uint32_t)(lane & 7)) << 4);
"""
_CU_stmatrix_x2_trans_2 = """#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
      stmatrix_x2_trans(srow + (uint32_t)(j * 1024), pack_bf16(acc[4 * j], acc[4 * j + 1]),
                        pack_bf16(acc[4 * j + 2], acc[4 * j + 3]));
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_sync(2 + h, 128);
    if (t128 == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"(&tmo), "r"(rt * 128 + h * 64), "r"(0), "r"(stg) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  } else {
    const uint32_t srow = stg + (uint32_t)((lane & 7) * C::SROW + ((lane >> 3) & 1) * 16 + wl * 32);
#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
      stmatrix_x2_trans(srow + (uint32_t)(j * 8 * C::SROW), pack_bf16(acc[4 * j], acc[4 * j + 1]),
                        pack_bf16(acc[4 * j + 2], acc[4 * j + 3]));
    named_sync(2 + h, 128);
    __nv_bfloat16* outp = a.out + (size_t)rt * 128 + h * 64;
    const int ntok = a.m < BN ? a.m : BN;
"""
_CU_st_gl_v4_2 = """#pragma unroll 1
    for (int c = t128; c < ntok * 8; c += 128)
      st_gl_v4(outp + (size_t)(c >> 3) * a.N + (c & 7) * 8, ld_sh_u4(stg + (uint32_t)((c >> 3) * C::SROW + (c & 7) * 16)));
  }
  if (OKCM8_ST && t128 == 0) dbg[11] = gtime();
#endif
}

"""
_CU_m8k_rs = """m8k_rs(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
"""
_CU_fl = "".join([
    """#pragma unroll 1
      for (int q = 0; q < nsrc; ++q) mbar_expect_tx_p(xbar + 8 * q, (uint32_t)SRC, l0);
      const unsigned* fl = a.cnt + (rt * 2 + rr) * 4 + (lane < nsrc ? lane : 0);
      int nxt = 0, it = 0;
""",
    _CU___ballot_sync.replace('done', 'nxt').replace("""");
""", """");
          if (OKCM8_ST && l0) { const unsigned long long tn = gtime(); for (int q = nxt; q < pre; ++q) dbg[21 + q] = tn; }
"""),
    """#pragma unroll 1
          for (int q = nxt; q < pre; ++q) {
            const char* src = reinterpret_cast<const char*>(a.ws + ((size_t)((rt * 2 + rr) * 3 + q) * C::NJ) * 128);
            const int v0 = q * SRC, v1 = v0 + SRC;
#pragma unroll 1
            for (int k = v0 / C::SB; k * C::SB < v1; ++k) {
              const int lo = v0 > k * C::SB ? v0 : k * C::SB, hi = v1 < (k + 1) * C::SB ? v1 : (k + 1) * C::SB;
              const int j = jb + k, sl = j % STG;
              if (j - STG < nb) mbar_wait(bars + 8 * (STG + sl), (uint32_t)(((j / STG) + 1) & 1));
              bulk_g2s_p(base + (uint32_t)(sl * C::SB + (lo - k * C::SB)), src + (lo - v0), (uint32_t)(hi - lo),
                         xbar + 8 * q, pw, l0);
            }
          }
          nxt = pre;
        }
        if (++it > (1 << 24)) asm volatile("trap;");
      }
    }
    if (MODE < 2 && !single && P > 1 && p == P - 1 && OKCM8_XB == 1) {
      constexpr uint32_t CH = (uint32_t)(C::NJ / 2) * 2048u;
      const int jb = nb >= STG ? nb : STG;
#pragma unroll 1
      for (int q = 0; q < nsrc; ++q) mbar_expect_tx_p(xbar + 8 * q, 2u * CH, l0);
      const unsigned* fl = a.cnt + (rt * 2 + rr) * 4 + (lane < nsrc ? lane : 0);
      const unsigned all = (1u << nsrc) - 1u;
      unsigned done = 0u;
      int it = 0;
#pragma unroll 1
      while (done != all) {
        const unsigned set = __ballot_sync(0xffffffffu, lane < nsrc && ld_acq(fl) != 0u);
        unsigned nw = set & ~done;
        if (nw) {
          asm volatile("fence.proxy.async.global;" ::: "memory");
          if (OKCM8_ST && l0) {
            const unsigned long long tn = gtime();
            for (int q = 0; q < nsrc; ++q) if ((nw >> q) & 1u) dbg[21 + q] = tn;
          }
#pragma unroll 1
          while (nw) {
            const int q = __ffs(nw) - 1;
            nw &= nw - 1u;
            const char* src = reinterpret_cast<const char*>(a.ws + ((size_t)((rt * 2 + rr) * 3 + q) * C::NJ) * 128);
#pragma unroll 1
            for (int c = 0; c < 2; ++c) {
              const int j = jb + 2 * q + c, sl = j % STG;
              if (j - STG < nb) mbar_wait(bars + 8 * (STG + sl), (uint32_t)(((j / STG) + 1) & 1));
              bulk_g2s_p(base + (uint32_t)(sl * C::SB), src + c * CH, CH, xbar + 8 * q, pw, l0);
            }
          }
          done |= set;
        }
        if (++it > (1 << 24)) asm volatile("trap;");
      }
    }
    if (MODE < 2 && !single && P > 1 && p == P - 1 && !OKCM8_XB) {
      constexpr uint32_t CH = (uint32_t)(C::NJ / 2) * 2048u;
      mbar_expect_tx_p(xbar, (uint32_t)nsrc * 2u * CH, l0);
      const unsigned* fl = a.cnt + (rt * 2 + rr) * 4 + (lane < nsrc ? lane : 0);
      int done = 0, it = 0;
""",
])
_CU_mbar_wait_13 = """#pragma unroll
      for (int k = 0; k < 4; ++k) sbk[k] = base + (uint32_t)(((s0 + k) % STG) * C::SB) + (uint32_t)(t128 * 16);
      mbar_wait(xbar, 0);
#pragma unroll
      for (int q = 1; q < 3; ++q) {
        if (q < nsrc) {
          mbar_wait(xbar + 8 * q, 0);
"""
_CU_ld_sh_v4_3 = """#pragma unroll
    for (int j = 0; j < C::NJ; ++j) {
      const float4 q = ld_sh_v4(recv + (uint32_t)((j * 128 + t128) * 16));
      acc[4 * j] += q.x; acc[4 * j + 1] += q.y; acc[4 * j + 2] += q.z; acc[4 * j + 3] += q.w;
    }
  }
  const int tile = rt;
  if constexpr (MODE >= 2) {
    const int hb = 2 + h;
    const int so = single && h == 1;
    unsigned* cb = a.cnt + (tile * 2 + h) * 16;
    auto rs_epi = [&](auto qc, auto npc) {
      constexpr int Q = decltype(qc)::value, NP = decltype(npc)::value;
      constexpr int JLO = (Q * C::NJ) / NP, JHI = ((Q + 1) * C::NJ) / NP, JN = JHI - JLO;
      const float4* wsr = a.ws + (size_t)((tile * 2 + h) * 4) * C::NJ * 128 + t128;
      float4* wsw = a.ws + (size_t)((tile * 2 + h) * 4 + Q) * C::NJ * 128 + t128;
"""
_CU___threadfence_2 = "".join([
    """#pragma unroll
      for (int j = 0; j < C::NJ; ++j)
        if (j < JLO || j >= JHI) st_gl_f4(wsw + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      if (OKCM8_ST && t128 == 0) dbg[so ? 24 : 16] = gtime();
      __threadfence();
      if (OKCM8_ST && t128 == 0) dbg[so ? 25 : 17] = gtime();
      named_sync(hb, 128);
      if (t128 < NP && t128 != Q) atomicExch(cb + t128 * 4 + Q, 1u);
      if (OKCM8_ST && t128 == 0) dbg[so ? 26 : 10] = gtime();
      if (wl == 0) {
        const unsigned* fl = cb + Q * 4 + (lane & 3);
        int it = 0;
#pragma unroll 1
        while (!__all_sync(0xffffffffu, lane >= NP || lane == Q || ld_acq(fl) != 0u))
          if (++it > (1 << 24)) asm volatile("trap;");
      }
      named_sync(hb, 128);
      if (OKCM8_ST && t128 == 0) dbg[so ? 28 : 18] = gtime();
      float4 v[NP - 1][JN];
#pragma unroll
      for (int i = 0; i < NP - 1; ++i) {
        const int q2 = i + (i >= Q ? 1 : 0);
#pragma unroll
        for (int jj = 0; jj < JN; ++jj) v[i][jj] = ld_cg_f4(wsr + (size_t)(q2 * C::NJ + JLO + jj) * 128);
      }
      if (wl == 0 && lane < NP && lane != Q) cb[Q * 4 + lane] = 0u;
#pragma unroll
      for (int jj = 0; jj < JN; ++jj) {
        const int j = JLO + jj;
        float4 t = v[0][jj];
#pragma unroll
        for (int i = 1; i < NP - 1; ++i) { t.x += v[i][jj].x; t.y += v[i][jj].y; t.z += v[i][jj].z; t.w += v[i][jj].w; }
        acc[4 * j] += t.x; acc[4 * j + 1] += t.y; acc[4 * j + 2] += t.z; acc[4 * j + 3] += t.w;
      }
      if (OKCM8_ST && t128 == 0) dbg[so ? 29 : 19] = gtime();
      const uint32_t stg = recv + (single ? (uint32_t)(h * (C::RECV / 2)) : 0u);
      const uint32_t srow = stg + (uint32_t)((lane & 7) * C::SROW + ((lane >> 3) & 1) * 16 + wl * 32);
#pragma unroll
      for (int jj = 0; jj < JN; ++jj) {
        const int j = JLO + jj;
        stmatrix_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_bf16(acc[4 * j], acc[4 * j + 1]),
                          pack_bf16(acc[4 * j + 2], acc[4 * j + 3]));
      }
      named_sync(hb, 128);
      __nv_bfloat16* outp = a.out + (size_t)rt * 128 + h * 64;
      const int t_hi = (8 * JHI < a.m) ? 8 * JHI : a.m;
#pragma unroll 1
      for (int c = t128; c < (t_hi - 8 * JLO) * 8; c += 128)
        st_gl_v4(outp + (size_t)(8 * JLO + (c >> 3)) * a.N + (c & 7) * 8,
                 ld_sh_u4(stg + (uint32_t)((c >> 3) * C::SROW + (c & 7) * 16)));
      if (OKCM8_ST && t128 == 0) dbg[so ? 30 : 11] = gtime();
    };
    using I0 = std::integral_constant<int, 0>; using I1 = std::integral_constant<int, 1>;
    using I2 = std::integral_constant<int, 2>; using I3 = std::integral_constant<int, 3>;
    using I4 = std::integral_constant<int, 4>;
    if constexpr (MODE == 2) {
      if (single) rs_epi(I3{}, I4{}); else if (p == 0) rs_epi(I0{}, I4{}); else if (p == 1) rs_epi(I1{}, I4{});
      else rs_epi(I2{}, I4{});
    } else if (OKCM8_RSP && P == 2) {
      if (p == 0) rs_epi(I0{}, I2{}); else rs_epi(I1{}, I2{});
    } else if (OKCM8_RSP) {
      if (p == 0) rs_epi(I0{}, I3{}); else if (p == 1) rs_epi(I1{}, I3{}); else rs_epi(I2{}, I3{});
    }
    return;
  }
  if (P > 1) {
    const int hb = 2 + h;
    if (single || p < P - 1) {
      float4* dst = a.ws + ((size_t)((tile * 2 + h) * 3 + srcq) * C::NJ) * 128 + t128;
      const int so = (single && h == 1) ? 8 : 0;
      if constexpr (OKCM8_PUBT) {
        const uint32_t stg = single ? base + (uint32_t)(h * C::RECV) : recv;
        if (single) named_sync(4, 256); else named_sync(hb, 128);
""",
    _CU_st_sh_v4.replace('recv', 'stg').replace(""";
          atomicExch""", """;
          if (OKCM8_ST) dbg[17 + so] = gtime();
          atomicExch""").replace('\\ncp', """" ::: "memory");
          if (OKCM8_ST) dbg[16 + so] = gtime();
          asm volatile("cp""").replace('dst', 'dst - t128'),
    """#pragma unroll
        for (int j = 0; j < C::NJ; ++j) st_gl_f4(dst + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
        if (OKCM8_ST && t128 == 0) dbg[16 + so] = gtime();
        __threadfence();
        if (OKCM8_ST && t128 == 0) dbg[17 + so] = gtime();
        named_sync(hb, 128);
        if (t128 == 0) atomicExch(a.cnt + (tile * 2 + h) * 4 + srcq, 1u);
      }
      if (OKCM8_ST && t128 == 0) dbg[10 + (so ? 16 : 0)] = gtime();
      return;
    }
    if (!OKCM8_XB) {
      mbar_wait(xbar, 0);
      if (OKCM8_ST && t128 == 0) dbg[15] = gtime();
    }
    const int s0 = nb >= STG ? nb % STG : 0;
#pragma unroll 1
    for (int q = 0; q < nsrc; ++q) {
      if (OKCM8_XB == 1) {
        mbar_wait(xbar + 8 * q, 0);
        if (OKCM8_ST && t128 == 0) { dbg[18 + q] = gtime(); if (q == nsrc - 1) dbg[15] = dbg[18 + q]; }
      }
#pragma unroll
      for (int c = 0; c < 2 && OKCM8_XB != 2; ++c) {
        const uint32_t cb = base + (uint32_t)(((s0 + 2 * q + c) % STG) * C::SB) + (uint32_t)(t128 * 16);
#pragma unroll
        for (int jj = 0; jj < C::NJ / 2; ++jj) {
          const int j = c * (C::NJ / 2) + jj;
          const float4 v = ld_sh_v4(cb + (uint32_t)(jj * 2048));
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
      }
    }
    if constexpr (OKCM8_XB == 2) {
      constexpr int SRC = C::RECV;
      uint32_t sbk[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) sbk[k] = base + (uint32_t)(((s0 + k) % STG) * C::SB) + (uint32_t)(t128 * 16);
      if (OKCM8_HP && nsrc > 1) {
        named_sync(5, 256);
        if (OKCM8_ST && t128 == 0) dbg[15] = gtime();
#pragma unroll
        for (int j = 0; j < C::NJ; ++j) {
          const int v = j * 2048, k = v / C::SB, off = v - k * C::SB;
          const float4 x4 = ld_sh_v4(sbk[k] + (uint32_t)off);
          acc[4 * j] += x4.x; acc[4 * j + 1] += x4.y; acc[4 * j + 2] += x4.z; acc[4 * j + 3] += x4.w;
        }
      }
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        if (q < nsrc && !(OKCM8_HP && nsrc > 1)) {
          mbar_wait(xbar + 8 * q, 0);
          if (OKCM8_ST && t128 == 0) { dbg[18 + q] = gtime(); if (q == nsrc - 1) dbg[15] = dbg[18 + q]; }
#pragma unroll
          for (int j = 0; j < C::NJ; ++j) {
            const int v = q * SRC + j * 2048, k = v / C::SB, off = v - k * C::SB;
            const float4 x4 = ld_sh_v4(sbk[k] + (uint32_t)off);
            acc[4 * j] += x4.x; acc[4 * j + 1] += x4.y; acc[4 * j + 2] += x4.z; acc[4 * j + 3] += x4.w;
          }
        }
      }
    }
    if (t128 < nsrc) a.cnt[(tile * 2 + h) * 4 + t128] = 0u;
    if (OKCM8_ST && t128 == 0) dbg[3] = gtime();
  }
  named_sync(2 + h, 128);
  const uint32_t stg = recv;
  if constexpr (OKCM8_TMAST) {
    const uint32_t cch = (uint32_t)(2 * wl + ((lane >> 3) & 1));
    const uint32_t srow = stg + (uint32_t)((lane & 7) * 128) + ((cch ^ (uint32_t)(lane & 7)) << 4);
""",
])
_CU_m8k_rs5 = """m8k_rs5(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
"""
_CU_mbar_init_p_4 = "".join([
    _CU_mbar_init_p_2.replace("""0;
""", """0;
    const int nks = rk == 0 ? nk1 : nk0;
    int jn = nks;
    auto hand = [&](int j) {
      const int sl = j % STG;
      mbar_wait(bars + 8 * sl, (uint32_t)((j / STG) & 1));
      if (l0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 4;" :: "r"(bars + 8 * (STG + sl)) : "memory");
    };
    (void)hand;
"""),
    _CU_mbar_wait_5.replace("""{
      mbar_wait""", """{
      if (MODE == 5 && OKCM8_PA) { while (jn <= i - STG) hand(jn++); }
      mbar_wait"""),
])
_CU_mbar_wait_14 = "".join([
    _CU_mbar_wait_3.replace(""");
    return""", """);
      const uint32_t gb = mapa(xbar + 8, (uint32_t)(MODE == 4 ? (r ^ 2) : (r ^ 1)));
      if (l0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(gb) : "memory");
      if (OKCM8_ST && l0) dbg[21] = gtime();
    } else {
      cluster_wait_acq();
    }
    return""").replace("""
    cluster_wait_acq""", """
    if constexpr (MODE == 4 || MODE == 5) {
      mbar_expect_tx_p(xbar, (uint32_t)((C::NJ / 2) * 2048), l0);
      if (MODE == 5 && OKCM8_PA) { while (jn <= nb - STG) hand(jn++); }
      if (nb >= STG) mbar_wait(bars + 8 * (STG + st), ph);
      cluster_wait_acq"""),
    _CU_mbar_wait_4.replace(' r)', ' rk)'),
    _CU_ld_sh_u4.replace(' r)', ' rk)'),
])
_CU_t128_2 = "".join([
    _CU_t128.replace('mapa(recv, (uint32_t)(1 - r)), rm = mapa(rbar, (uint32_t)(1 - r))', 'a.ws + (size_t)(((rt * 2 + p) * 2 + h) * C::NJ) * 128 + t128').replace("""cluster_wait_acq();
    const uint32_t rb""", """if constexpr (MODE == 5) {
      float4* dst""").replace('!= r) ', '!= rk) ').replace(' r)', ' rk)').replace(' r ', ' rk '),
    """#pragma unroll
      for (int j = 0; j < C::NJ; ++j) st_gl_f4(dst + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      if (OKCM8_ST && t128 == 0) dbg[22] = gtime();
      __threadfence();
      named_sync(2 + h, 128);
      if (t128 < 2) atomicExch(a.cnt + (((rt * 2 + h) * 2 + t128) * 2 + p), 1u);
      if (OKCM8_ST && t128 == 0) dbg[8] = gtime();
    } else {
    cluster_wait_acq();
    const uint32_t rb = mapa(recv, (uint32_t)(r ^ 1)), rm = mapa(rbar, (uint32_t)(r ^ 1));
#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
      st_async_v4(rb + (uint32_t)((j * 128 + t128) * 16), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3], rm);
    if (OKCM8_ST && t128 == 0) dbg[8] = gtime();
    }
""",
    _CU_mbar_wait_6.replace(' = nkh', ' = (MODE == 5 && OKCM8_PA) ? nb : nkh'),
])
_CU_v0_3 = _CU_v0.replace(""";
    mbar_wait_cl""", """;
    if constexpr (MODE != 5) {
    mbar_wait_cl""")
_CU_st_async_v4_4 = "".join([
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
        st_async_v4(rdst + (uint32_t)(jj * 2048), acc[4 * (OLO + jj)], acc[4 * (OLO + jj) + 1], acc[4 * (OLO + jj) + 2],
                    acc[4 * (OLO + jj) + 3], rsb);
      if (OKCM8_ST && t128 == 0) dbg[17] = gtime();
      mbar_wait_cl(xbar, 0);
      if (OKCM8_ST && t128 == 0) dbg[18] = gtime();
      const uint32_t mys = base + (uint32_t)(sm * C::SB) + (uint32_t)(t128 * 16);
#pragma unroll
      for (int jj = 0; jj < JH; ++jj) {
        const float4 v = ld_sh_v4(mys + (uint32_t)(jj * 2048));
        acc[4 * (JLO + jj)] += v.x; acc[4 * (JLO + jj) + 1] += v.y; acc[4 * (JLO + jj) + 2] += v.z; acc[4 * (JLO + jj) + 3] += v.w;
      }
      if (OKCM8_ST && t128 == 0) dbg[19] = gtime();
      named_sync(2 + h, 128);
      const uint32_t stg = recv;
      const uint32_t cch = (uint32_t)(2 * wl + ((lane >> 3) & 1));
      const uint32_t srow = stg + (uint32_t)((lane & 7) * 128) + ((cch ^ (uint32_t)(lane & 7)) << 4);
""",
    _CU_ld_sh_v4.replace('j', 'jj').replace("""(r ^ 2));
      mbar_wait_cl""", """(r ^ 1));
      mbar_wait_cl""").replace(' 2)', ' 1)').replace('epi4', 'epi5').replace(' 4', ' 5').replace("""const int tile = rt;
  """, '').replace("""}
    }""", """};
    if (p == 0) epi4(std::integral_constant<int, 0>{}); else epi4(std::integral_constant<int, 1>{});
    return;""").replace('acc[4 * jj] += q.x; acc[4 * jj + 1] += q.y; acc[4 * jj + 2] += q.z; acc[4 * jj + 3] += q.w', """}
      if (OKCM8_ST && t128 == 0) dbg[11] = gtime()""").replace(' 16))', """ 64), "r"(JLO * 8), "r"(stg) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory")""").replace('t128)', 'h').replace('(jj', """jj * 1024), pack_bf16(acc[4 * (JLO + jj)], acc[4 * (JLO + jj) + 1]),
                          pack_bf16(acc[4 * (JLO + jj) + 2], acc[4 * (JLO + jj) + 3]));
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_sync(2 + h, 128);
      if (t128 == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&tmo), "r"(rt""").replace(""" {
      const float4 q = ld_sh_v4(recv""", """
        stmatrix_x2_trans(srow""").replace(' C::NJ;', ' JH;').replace("""
    for""", """
      for"""),
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
        st_async_v4(rdst + (uint32_t)(jj * 2048), acc[4 * (OLO + jj)], acc[4 * (OLO + jj) + 1], acc[4 * (OLO + jj) + 2],
                    acc[4 * (OLO + jj) + 3], rsb);
      if (OKCM8_ST && t128 == 0) dbg[17] = gtime();
      unsigned* fl = a.cnt + ((rt * 2 + h) * 2 + Q) * 2;
      const float4* w0 = a.ws + (size_t)((((rt * 2 + 0) * 2 + h) * C::NJ + JLO) * 128) + t128;
      const float4* w1 = a.ws + (size_t)((((rt * 2 + 1) * 2 + h) * C::NJ + JLO) * 128) + t128;
      float4 v0[JH], v1[JH];
      if constexpr (OKCM8_EP5) {
        int it = 0;
#pragma unroll 1
        while (__shfl_sync(0xffffffffu, lane == 0 ? ld_acq(fl) : 0u, 0) == 0u) if (++it > (1 << 24)) asm volatile("trap;");
        __syncwarp();
#pragma unroll
        for (int jj = 0; jj < JH; ++jj) v0[jj] = ld_cg_f4(w0 + jj * 128);
#pragma unroll 1
        while (__shfl_sync(0xffffffffu, lane == 0 ? ld_acq(fl + 1) : 0u, 0) == 0u) if (++it > (1 << 24)) asm volatile("trap;");
        __syncwarp();
#pragma unroll
        for (int jj = 0; jj < JH; ++jj) v1[jj] = ld_cg_f4(w1 + jj * 128);
        if (OKCM8_ST && t128 == 0) dbg[10] = gtime();
        named_sync(2 + h, 128);
      } else {
        if (wl == 0) {
          int it = 0;
#pragma unroll 1
          while (!__all_sync(0xffffffffu, lane >= 2 || ld_acq(fl + lane) != 0u))
            if (++it > (1 << 24)) asm volatile("trap;");
        }
        named_sync(2 + h, 128);
        if (OKCM8_ST && t128 == 0) dbg[10] = gtime();
#pragma unroll
        for (int jj = 0; jj < JH; ++jj) { v0[jj] = ld_cg_f4(w0 + jj * 128); v1[jj] = ld_cg_f4(w1 + jj * 128); }
      }
      if (wl == 0 && lane < 2) fl[lane] = 0u;
      mbar_wait_cl(xbar, 0);
      if (OKCM8_ST && t128 == 0) dbg[18] = gtime();
      const uint32_t mys = base + (uint32_t)(sm * C::SB) + (uint32_t)(t128 * 16);
#pragma unroll
      for (int jj = 0; jj < JH; ++jj) {
        const float4 d = ld_sh_v4(mys + (uint32_t)(jj * 2048));
        constexpr int J0 = JLO;
        const int j = J0 + jj;
        acc[4 * j] += (v0[jj].x + v1[jj].x) + d.x; acc[4 * j + 1] += (v0[jj].y + v1[jj].y) + d.y;
        acc[4 * j + 2] += (v0[jj].z + v1[jj].z) + d.z; acc[4 * j + 3] += (v0[jj].w + v1[jj].w) + d.w;
      }
      if (OKCM8_ST && t128 == 0) dbg[19] = gtime();
      const uint32_t stg = recv;
      const uint32_t cch = (uint32_t)(2 * wl + ((lane >> 3) & 1));
      const uint32_t srow = stg + (uint32_t)((lane & 7) * 128) + ((cch ^ (uint32_t)(lane & 7)) << 4);
#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
        stmatrix_x2_trans(srow + (uint32_t)(jj * 1024), pack_bf16(acc[4 * (JLO + jj)], acc[4 * (JLO + jj) + 1]),
                          pack_bf16(acc[4 * (JLO + jj) + 2], acc[4 * (JLO + jj) + 3]));
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      named_sync(2 + h, 128);
      if (t128 == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"(&tmo), "r"(rt * 128 + h * 64), "r"(JLO * 8), "r"(stg) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      if (OKCM8_ST && t128 == 0) dbg[11] = gtime();
    };
    if (p == 0) epi5(std::integral_constant<int, 0>{}); else epi5(std::integral_constant<int, 1>{});
    return;
  }
  if constexpr (MODE == 2 || MODE == 3) {
    const int hb = 2 + h;
    const int so = single && h == 1;
    unsigned* cb = a.cnt + (tile * 2 + h) * 16;
    auto rs_epi = [&](auto qc, auto npc) {
      constexpr int Q = decltype(qc)::value, NP = decltype(npc)::value;
      constexpr int JLO = (Q * C::NJ) / NP, JHI = ((Q + 1) * C::NJ) / NP, JN = JHI - JLO;
      const float4* wsr = a.ws + (size_t)((tile * 2 + h) * 4) * C::NJ * 128 + t128;
      float4* wsw = a.ws + (size_t)((tile * 2 + h) * 4 + Q) * C::NJ * 128 + t128;
""",
])
_CU_CUresult_2 = _CU_CUresult.replace("""

""", """
""")
_CU_mbar_try = """__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\\nselp.u32 %0, 1, 0, P1;\\n}\\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ uint32_t mbar_try_cl(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\\n"
               "selp.u32 %0, 1, 0, P1;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t guard = 0;
  while (!mbar_try(bar, parity)) { if (++guard > (1u << 26)) asm volatile("trap;"); }
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  uint32_t guard = 0;
  while (!mbar_try_cl(bar, parity)) { if (++guard > (1u << 26)) asm volatile("trap;"); }
}
"""
_CU_cluster_arrive_relaxed_2 = """__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
"""
_CU_ld_sh_u2_2 = """__device__ __forceinline__ uint2 ld_sh_u2(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
"""
_CU_red_v4 = """__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void st_v4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
"""
_CU_fence_u4 = """__device__ __forceinline__ void fence_u4(uint4& r) { asm volatile("" : "+r"(r.x), "+r"(r.y), "+r"(r.z), "+r"(r.w) :: "memory"); }
"""
_CU_sel4 = """__device__ __forceinline__ float sel4(float a, float b, float c, float d, int i) {
  return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
}
"""
_CU_dec_block_3 = _CU_dec_block.replace("""}
""", """}

""")
_CU_Args_4 = """struct Args {
  const uint8_t* Wp;
  float* out;
  int* ctr;
  unsigned long long* dbg;
  const uint2* esc;
  int m, flags, wcap;
  uint32_t th0, th1, tl0, tl1;
};

template <int BN, int NK, int PAIR, int TT, int CW, int NST>
"""
_CU_zero_tile = """__device__ __forceinline__ void zero_tile(float* out, int rt, int t0, int t1, int i0, int nthr) {
  for (int i = i0; i < (t1 - t0) * 16; i += nthr)
    st_v4(out + (size_t)(t0 + (i >> 4)) * R_N + rt * 64 + 4 * (i & 15), 0.f, 0.f, 0.f, 0.f);
}
"""
_CU_publish = """__device__ __forceinline__ void publish(int* p, int flags) {
  if (flags & 8) {
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p) : "memory");
  } else {
    __threadfence();
    atomicAdd(p, 1);
  }
}

template <int BN, int P, bool HL>
__device__ __forceinline__ void mma_split(float (&acc)[BN / 2], uint32_t sw, uint32_t sx, uint32_t lobar) {
  constexpr int H = BN / 2, Q = BN / 4;
  float (&dp)[Q] = *reinterpret_cast<float (*)[Q]>(&acc[P * Q]);
  float (&dq)[Q] = *reinterpret_cast<float (*)[Q]>(&acc[(1 - P) * Q]);
  const uint32_t xp = sx + (uint32_t)(P * H * 128), xq = sx + (uint32_t)((1 - P) * H * 128);
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_ss<H>(dp, desc_sw128(sw + kk * 32), desc_sw128(xp + kk * 32));
  if constexpr (HL) {
    wg_commit();
    mbar_wait(lobar, 0);
    wg_fence();
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wgmma_ss<H>(dp, desc_sw128(sw + 8192 + kk * 32), desc_sw128(xp + kk * 32));
  wg_commit();
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    wgmma_ss<H>(dq, desc_sw128(sw + kk * 32), desc_sw128(xq + kk * 32));
    wgmma_ss<H>(dq, desc_sw128(sw + 8192 + kk * 32), desc_sw128(xq + kk * 32));
  }
  wg_commit();
}
template <int BN, int P>
__device__ __forceinline__ void fence_half(float (&acc)[BN / 2]) {
#pragma unroll
  for (int i = 0; i < BN / 4; ++i) fence_reg(acc[P * (BN / 4) + i]);
}
"""
_CU_send_half = """__device__ __forceinline__ void send_half(const float (&acc)[BN / 2], uint32_t rb, uint32_t rm, int ct) {
#pragma unroll
  for (int jj = 0; jj < JH; ++jj)
    st_async_v4(rb + (uint32_t)((jj * 128 + ct) * 16), acc[4 * (P * JH + jj)], acc[4 * (P * JH + jj) + 1],
                acc[4 * (P * JH + jj) + 2], acc[4 * (P * JH + jj) + 3], rm);
}

"""
_CU_PAIR = """template <int BN, int NK, int PAIR, int ZM, int TT, int CW, int NST, int OPT>
"""
_CU_rtk = """__global__ void __launch_bounds__(Cfg<BN, NK, PAIR, TT, CW, NST>::NTHR, 1) rtk(const __grid_constant__ CUtensorMap tmx, const Args a) {
"""
_CU_tma2d = """#pragma unroll
      for (int i = 0; i < NK; ++i)
        tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, xt, xbar, px);
"""
_CU_mbar_expect_tx_5 = """#pragma unroll
      for (int i = 0; i < NK; ++i) {
        mbar_expect_tx(bars + 8 * i, (uint32_t)C::WB);
        bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)C::WB, bars + 8 * i, pw);
      }
    } else {
"""
_CU_mbar_wait_15 = """#pragma unroll
      for (int i = 0; i < BN / 2; ++i) ea[i] = 0.f;
      mbar_wait(ebar, 0);
      if (dbg && lane == 0 && hw == 0) dbg[15] = (unsigned long long)(clk() - c0);
      uint32_t ep = base + (uint32_t)(C::ESC_OFF + hw * a.wcap * 8);
      uint2 en = ld_sh_u2(ep);
      if (xsep) mbar_wait(xbar, 0);
#pragma unroll 1
      for (int i = 0; i < NK; ++i) {
        if (!xsep) mbar_wait(bars + 8 * i, 0);
        const uint32_t sx = base + (uint32_t)(C::X_OFF + i * C::XB);
        const int kend = (i + 1) * 64;
        int guard = 0;
        while (__any_sync(0xffffffffu, (int)(en.x & 0xFFFFFu) < kend)) {
          const int kl = (int)(en.x & 0xFFFFFu) - i * 64;
          const int rr = (int)(en.x >> 24);
          const float w = (g == (rr & 7)) ? __uint_as_float(en.y) : 0.f;
          const float w0 = rr < 8 ? w : 0.f, w1 = rr < 8 ? 0.f : w;
          const uint32_t kc = (uint32_t)(kl & 63);
          const uint32_t xa = sx + (uint32_t)(t2 * 128) + ((kc & 7u) << 1);
          const uint32_t s0 = ((kc >> 3) ^ (uint32_t)t2) << 4, s1 = ((kc >> 3) ^ (uint32_t)(t2 + 1)) << 4;
          ep += 8;
          en = ld_sh_u2(ep);
#pragma unroll
          for (int jj = 0; jj < J; ++jj) {
            const float x0 = ld_sh_bf16f(xa + jj * 1024 + s0), x1 = ld_sh_bf16f(xa + jj * 1024 + 128 + s1);
            ea[4 * jj + 0] = fmaf(w0, x0, ea[4 * jj + 0]);
            ea[4 * jj + 1] = fmaf(w0, x1, ea[4 * jj + 1]);
            ea[4 * jj + 2] = fmaf(w1, x0, ea[4 * jj + 2]);
            ea[4 * jj + 3] = fmaf(w1, x1, ea[4 * jj + 3]);
          }
          if (++guard > 4096) asm volatile("trap;");
        }
      }
      const uint32_t mp = base + (uint32_t)(C::MERGE_OFF + (hw * J * 32 + lane) * 16);
"""
_CU_peer = """#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
  if (xsep) mbar_wait(xbar, 0);
  const uint32_t peer = (uint32_t)((bid & 1) ^ 1);
  const uint32_t rbp = PAIR ? mapa(base + (uint32_t)C::RECV_OFF, peer) : 0u, rmp = PAIR ? mapa(rbar, peer) : 0u;
  if (CW) {
    uint4 Ah[2][4], Al[2][4];
#pragma unroll
    for (int i = 0; i < NK; ++i) {
      mbar_wait(bars + 8 * i, 0);
      if (dbg && tid == 128) {
        if (i == 0) dbg[2] = (unsigned long long)(clk() - c0);
        if (i == NK - 1) dbg[3] = (unsigned long long)(clk() - c0);
      }
      const uint32_t sw = base + (uint32_t)(i * C::WB) + (uint32_t)(w * 1536 + lane * 16);
      const uint32_t sx = base + (uint32_t)(C::X_OFF + i * C::XB);
      dec_block(Ah[i & 1], sw, a.th0, a.th1);
      dec_block(Al[i & 1], sw + 6144, a.tl0, a.tl1);
#pragma unroll
      for (int q = 0; q < 4; ++q) { fence_u4(Ah[i & 1][q]); fence_u4(Al[i & 1][q]); }
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = desc_sw128(sx + kk * 32);
        wgmma_rs<BN>(acc, Ah[i & 1][kk], db);
        wgmma_rs<BN>(acc, Al[i & 1][kk], db);
      }
      wg_commit();
      wg_wait<1>();
    }
  } else {
"""
_CU_wg_commit = """#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wgmma_ss<BN>(acc, desc_sw128(sw + kk * 32), desc_sw128(sx + kk * 32));
          wg_commit();
          mbar_wait(fbl + 8 * i, 0);
          wg_fence();
"""
_CU_desc_sw128_2 = """#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wgmma_ss<BN>(acc, desc_sw128(sw + 8192 + kk * 32), desc_sw128(sx + kk * 32));
        } else {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t db = desc_sw128(sx + kk * 32);
            wgmma_ss<BN>(acc, desc_sw128(sw + kk * 32), db);
            wgmma_ss<BN>(acc, desc_sw128(sw + 8192 + kk * 32), db);
          }
        }
        wg_commit();
      }
      if (C::RING && i >= 1 && i - 1 < NK - C::NSL) {
        if constexpr (hl) wg_wait<2>(); else wg_wait<1>();
        if (lane == 0) mbar_arrive(emp + 8 * (i - 1));
      }
    }
  }
  wg_wait<0>();
"""
_CU_mp = """#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
  if (dbg && tid == 128) dbg[4] = (unsigned long long)(clk() - c0);
  if (CW) {
    asm volatile("bar.sync 6, 256;" ::: "memory");
    const uint32_t mp = base + (uint32_t)(C::MERGE_OFF + (w * C::J * 32 + lane) * 16);
"""
_CU_ld_sh_v4_4 = """#pragma unroll
    for (int jj = 0; jj < C::J; ++jj) {
      const float4 v = ld_sh_v4(mp + (uint32_t)(jj * 512));
      acc[4 * jj] += v.x; acc[4 * jj + 1] += v.y; acc[4 * jj + 2] += v.z; acc[4 * jj + 3] += v.w;
    }
  }
  constexpr int JH = C::JH;
  const int j0 = PAIR ? h * JH : 0;
  float kept[4 * JH];
  if (PAIR) {
    if (!ph) {
      cluster_wait_acq();
      if (h == 0) send_half<BN, JH, 1>(acc, rbp, rmp, ct);
      else send_half<BN, JH, 0>(acc, rbp, rmp, ct);
    }
    if (h == 0) {
"""
_CU_kept = """#pragma unroll
        for (int q = 0; q < 4; ++q) kept[4 * jj + q] = acc[4 * jj + q];
    } else {
"""
_CU_mbar_wait_cl_3 = """#pragma unroll
        for (int q = 0; q < 4; ++q) kept[4 * jj + q] = acc[4 * (JH + jj) + q];
    }
    if (ct == 0) mbar_expect_tx(rbar, (uint32_t)(JH * 128 * 16));
    mbar_wait_cl(rbar, 0);
#pragma unroll
    for (int jj = 0; jj < JH; ++jj) {
      const float4 v = ld_sh_v4(base + (uint32_t)(C::RECV_OFF + (jj * 128 + ct) * 16));
      kept[4 * jj] += v.x; kept[4 * jj + 1] += v.y; kept[4 * jj + 2] += v.z; kept[4 * jj + 3] += v.w;
    }
    if (dbg && ct == 0) dbg[5] = (unsigned long long)(clk() - c0);
  } else {
"""
_CU_kept_2 = _CU_kept_3
_CU_v0_4 = """#pragma unroll
  for (int jj = 0; jj < JH; ++jj) {
    const int j = j0 + jj;
    const float v0 = kept[4 * jj], v1 = kept[4 * jj + 1], v2 = kept[4 * jj + 2], v3 = kept[4 * jj + 3];
    float r0, r1, r2, r3;
    {
      const float own = sel4(v0, v1, v2, v3, b);
      const float x1 = __shfl_xor_sync(0xffffffffu, sel4(v0, v1, v2, v3, b ^ 1), 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, sel4(v0, v1, v2, v3, b ^ 2), 8);
      const float x3 = __shfl_xor_sync(0xffffffffu, sel4(v0, v1, v2, v3, b ^ 3), 12);
      r0 = b == 0 ? own : b == 1 ? x1 : b == 2 ? x2 : x3;
      r1 = b == 1 ? own : b == 0 ? x1 : b == 3 ? x2 : x3;
      r2 = b == 2 ? own : b == 3 ? x1 : b == 0 ? x2 : x3;
      r3 = b == 3 ? own : b == 2 ? x1 : b == 1 ? x2 : x3;
    }
    const int tok = tt * BN + 8 * j + 2 * t + (b & 1);
    if (tok < a.m) {
      float* o = a.out + (size_t)tok * R_N + rowb;
      if (ZM == 2) st_v4(o, r0, r1, r2, r3);
      else if (ZM != 5) red_v4(o, r0, r1, r2, r3);
    }
    if (ZM == 5)
      st_sh_v4(base + (uint32_t)((8 * j + 2 * t + (b & 1)) * C::SROW + (16 * w + 4 * ga + 8 * (b >> 1)) * 4), r0, r1, r2, r3);
  }
  if (ZM == 5) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 4, 128;" ::: "memory");
    if (warp == 4) {
      asm volatile("fence.proxy.async.global;" ::: "memory");
      const int k0 = PAIR ? h * (BN / 2) : 0, k1 = min(PAIR ? k0 + BN / 2 : BN, a.m - tt * BN);
      for (int k = k0 + lane; k < k1; k += 32) {
        float* dst = a.out + (size_t)(tt * BN + k) * R_N + rt * 64;
        const uint32_t src = base + (uint32_t)(k * C::SROW);
        asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
                     :: "l"(dst), "r"(src) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  }
  if (dbg && ct == 0) { dbg[7] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
#endif
}

"""
_CU_NST = """template <int BN, int NK, int PAIR, int ZM, int TT, int CW, int NST = 0, int OPT = 0>
"""
_CU_cp_commit = """__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
"""
_CU_Esc11 = """struct Esc11 {
  const uint32_t* ptr;
  int N;
  float c0;
};

"""
_CU_f_4 = _CU_f_2.replace("""
}
""", """
}

""").replace('Cw[g], T0', 'Ha, Hb').replace('dec8f', """uint32_t Ha, Hb;
    if (g == 0) h2<0>(X, Y, Z, T0, Ha, Hb);
    else if (g == 1) h2<1>(X, Y, Z, T0, Ha, Hb);
    else if (g == 2) h2<2>(X, Y, Z, T0, Ha, Hb);
    else h2<3>(X, Y, Z, T0, Ha, Hb);
    dec11f""")
_CU_lane = """#pragma unroll
  for (int i = 0; i < NE; ++i) e[i] = ((uint32_t)(lane + 32 * i) < cnt) ? ldu(ent + lane + 32 * i) : 0u;
}
"""
_CU_ok = """#pragma unroll
  for (int i = 0; i < NE; ++i) {
    const bool ok = (uint32_t)(lane + 32 * i) < cnt;
    cpa4(dst + (uint32_t)((lane + 32 * i) * 4), ok ? (const void*)(ent + lane + 32 * i) : (const void*)E.ptr, ok ? 4u : 0u);
  }
  cpa_commit();
}
"""
_CU_c = """#pragma unroll
  for (int j = 0; j < NC; ++j) {
    const uint32_t c = (uint32_t)(lane + 32 * j);
    if (c < nch) cpa16(dst + c * 16u, src + c, 16u);
  }
  cpa_commit();
}
"""
_CU_ldsu = """#pragma unroll
  for (int i = 0; i < NE; ++i) {
    if ((uint32_t)(lane + 32 * i) < cnt) {
      const uint32_t e = ldsu(src + (uint32_t)((lane + 32 * i) * 4));
      const float xv = ldsf(xs0 + (e & 0x1fffu) * 4u);
      acc = fmaf(__uint_as_float(e & 0xffff0000u), xv, acc);
      xsum += xv;
    }
  }
  return fmaf(-E.c0, xsum, acc);
}
"""
_CU_ldsf = """#pragma unroll
  for (int i = 0; i < NE; ++i) {
    if ((uint32_t)(lane + 32 * i) < cnt) {
      const float xv = ldsf(xs0 + (e[i] & 0x1fffu) * 4u);
      acc = fmaf(__uint_as_float(e[i] & 0xffff0000u), xv, acc);
      xsum += xv;
    }
  }
  return fmaf(-E.c0, xsum, acc);
}

template <int FMT, int NW, int NE, int ESM, int AP = 2>
__global__ void __launch_bounds__(NW * 32, 1) gk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                 __nv_bfloat16* __restrict__ out, const uint4* __restrict__ esc,
                                                 int ecap, uint32_t T0, Esc11 E, float post) {
  extern __shared__ __align__(16) float xs[];
  constexpr int K = 8192, NB = 4, NA = 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x * NW + warp;
  const int G = gridDim.x * NW;
  const uint32_t zero = T0 >> 31;
  const size_t ustride = (size_t)G * 96;
  const int4* wq = wp + (size_t)row * 96 + lane;
  const int4* bq = wp + (size_t)row * 176 + lane;
  const size_t bstride = (size_t)G * 176;
  int4 w[2][2][3];
  int4 v[2][5];
  int2 cb[2];
  uint32_t ea = 0, ez = 0;
  const uint32_t esm = (uint32_t)__cvta_generic_to_shared(xs) + 32768u + (uint32_t)(warp * 1024);
  if constexpr (FMT == 0) {
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int p = 0; p < 3; ++p) w[0][b][p] = ldw(wq + (size_t)b * ustride + p * 32);
    if constexpr (ESM == 1) {
      const bool ok = lane < ecap;
      cpa16(esm + lane * 16, ok ? (const void*)(esc + (size_t)row * ecap + lane) : (const void*)esc, ok ? 16u : 0u);
      cpa_commit();
    }
  } else {
#pragma unroll
    for (int p = 0; p < 5; ++p) v[0][p] = ldw(bq + p * 32);
    cb[0] = ldw2(reinterpret_cast<const int2*>(bq - lane + 160) + lane);
    if constexpr (ESM == 3) {
    } else if constexpr (ESM == 2 || ESM == 4 || ESM == 5 || ESM == 6) {
      const uint32_t d = ldu(E.ptr + row);
      ea = d_start(d);
      ez = ea + d_cnt(d);
    } else {
      ea = ldu(E.ptr + row);
      ez = ldu(E.ptr + row + 1);
    }
  }
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  auto xstore = [&](int c, const uint4 q) {
    const float4 a = make_float4(__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                 __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u));
    const float4 bq4 = make_float4(__uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                                   __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u));
    reinterpret_cast<float4*>(xs)[2 * c] = a;
    reinterpret_cast<float4*>(xs)[2 * c + 1] = bq4;
  };
  const int c1 = tid + NW * 32 < K / 8 ? tid + NW * 32 : tid;
  const uint4 xv0 = __ldg(x4 + tid), xv1 = __ldg(x4 + c1);
  xstore(tid, xv0);
  xstore(c1, xv1);
  __syncthreads();
  order_point(T0, out);
  if constexpr (FMT == 1 && (ESM == 2 || ESM == 4 || ESM == 5 || ESM == 6)) esc_copy16<2>(E, ea, ez, lane, esm);
  uint4 e12 = make_uint4(0xffffffffu, 0u, 0u, 0u);
  if constexpr (FMT == 0 && ESM == 0) {
    if (lane < ecap) e12 = __ldg(esc + (size_t)row * ecap + lane);
  }
  uint32_t e11[NE];
#pragma unroll
  for (int i = 0; i < NE; ++i) e11[i] = 0;
  uint32_t cnt = 0;
  const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)(lane * 16);
  float acc[NA];
"""
_CU_cur_2 = """#pragma unroll
  for (int bt = 0; bt < NB; ++bt) {
    const int cur = bt & 1, nx = cur ^ 1;
    if constexpr (FMT == 0) {
      if (bt + 1 < NB) {
        const size_t dep = (size_t)((uint32_t)w[cur][0][0].x & zero);
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
          for (int p = 0; p < 3; ++p) w[nx][b][p] = ldw(wq + dep + (size_t)(2 * (bt + 1) + b) * ustride + p * 32);
      }
#pragma unroll
      for (int b = 0; b < 2; ++b)
        fma_unit12<NA>(w[cur][b][0], w[cur][b][1], w[cur][b][2], T0, xb + (uint32_t)((2 * bt + b) * 4096), acc);
    } else {
      const uint32_t dep = (uint32_t)v[cur][0].x & zero;
      if (bt + 1 < NB) {
        const int4* nb = bq + dep + (size_t)(bt + 1) * bstride;
#pragma unroll
        for (int p = 0; p < 5; ++p) v[nx][p] = ldw(nb + p * 32);
        cb[nx] = ldw2(reinterpret_cast<const int2*>(nb - lane + 160) + lane);
      }
      if (bt == 0) {
        cnt = ez - ea;
        if constexpr (ESM == 1) esc_issue_sm<NE>(E, ea + dep, cnt, lane, esm);
        else if constexpr (ESM == 0) esc_issue<NE>(E, ea, cnt, lane, dep, e11);
      }
      if constexpr (ESM == 5) {
        if (bt == AP) {
          order_point(T0, out);
          cpa_wait();
          __syncwarp();
          acc[1] = esc_apply_sm<NE>(E, ez - ea, lane, esm, (uint32_t)__cvta_generic_to_shared(xs), acc[1]);
        }
      }
      if constexpr (ESM == 6) {
        if (bt >= AP) {
          if (bt == AP) {
            order_point(T0, out);
            cpa_wait();
            __syncwarp();
          }
          const uint32_t xs0_ = (uint32_t)__cvta_generic_to_shared(xs);
          const int r0 = (bt - AP) * 2;
#pragma unroll
          for (int i = 0; i < 2; ++i)
            if (r0 + i < NE) acc[1] = esc_round(E, ez - ea, lane, r0 + i, esm, xs0_, acc[1]);
        }
      }
      fma_unit11<NA>(v[cur][0], v[cur][1], (uint32_t)v[cur][4].x, (uint32_t)v[cur][4].y, (uint32_t)v[cur][4].z, T0,
                     xb + (uint32_t)((2 * bt) * 4096), acc);
      fma_unit11<NA>(v[cur][2], v[cur][3], (uint32_t)v[cur][4].w, (uint32_t)cb[cur].x, (uint32_t)cb[cur].y, T0,
                     xb + (uint32_t)((2 * bt + 1) * 4096), acc);
    }
  }
#pragma unroll
  for (int i = 1; i < NA; ++i) acc[0] += acc[i];
  float accs = acc[0];
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs);
  if constexpr (ESM == 1 || ESM == 2 || ESM == 4) {
    cpa_wait();
    __syncwarp();
  }
  if constexpr (FMT == 0 && ESM != 3 && ESM != 5 && ESM != 6 && ESM != 7) {
    if constexpr (ESM == 1) e12 = ldsu4(esm + lane * 16);
    if (e12.x != 0xffffffffu && lane < ecap) {
      const float xv = ldsf(xs0 + e12.x * 4u);
      accs = fmaf(__uint_as_float(e12.y << 16), xv, accs);
      accs = fmaf(-__uint_as_float(e12.z << 16), xv, accs);
    }
  } else if constexpr (FMT == 1 && ESM != 3 && ESM != 4 && ESM != 5 && ESM != 6) {
    if constexpr (ESM == 2) accs = esc_apply_sm<NE>(E, ez - ea, lane, esm, xs0, accs);
    else if constexpr (ESM == 1) accs = esc_apply_sm<NE>(E, cnt, lane, esm, xs0, accs);
    else accs = esc_apply<NE>(E, cnt, lane, e11, xs0, accs);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) accs += __shfl_xor_sync(0xffffffffu, accs, o);
  if (lane == 0) out[row] = __float2bfloat16_rn(accs * post);
}

template <int FMT, int NE, int ESM, int AP = 5, int AP2 = AP>
"""
_CU_ok_2 = """#pragma unroll
      for (int p = 0; p < 3; ++p) w[0][r][p] = ldw(wp + ((size_t)row0 + r) * 96 + p * 32 + lane);
    if constexpr (ESM == 1) {
      const bool ok = lane < ecap;
#pragma unroll
      for (int r = 0; r < 2; ++r)
        cpa16(esm + r * 512 + lane * 16, ok ? (const void*)(esc + (size_t)(row0 + r) * ecap + lane) : (const void*)esc,
              ok ? 16u : 0u);
      cpa_commit();
    }
  } else {
#pragma unroll
    for (int p = 0; p < 5; ++p) v[0][p] = ldw(bq + p * 32);
    cb[0] = ldw2(reinterpret_cast<const int2*>(bq - lane + 160) + lane);
    if constexpr (ESM == 3) {
    } else if constexpr (ESM == 2 || ESM == 4 || ESM == 5 || ESM == 6 || ESM == 7) {
      const uint32_t d0 = ldu(E.ptr + row0), d1 = ldu(E.ptr + row0 + 1);
      ea[0] = d_start(d0);
      ez[0] = ea[0] + d_cnt(d0);
      ea[1] = d_start(d1);
      ez[1] = ea[1] + d_cnt(d1);
    } else {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      ea[r] = ldu(E.ptr + row0 + r);
      ez[r] = ldu(E.ptr + row0 + r + 1);
    }
    }
  }
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  const uint4 xx0 = __ldg(xp + tid), xx1 = __ldg(xp + tid + 512);
"""
_CU_make_uint4_2 = """#pragma unroll
  for (int r = 0; r < 2; ++r) {
    e12[r] = make_uint4(0xffffffffu, 0, 0, 0);
    if constexpr (FMT == 0 && ESM == 0) {
      if (lane < ecap) e12[r] = __ldg(esc + (size_t)(row0 + r) * ecap + lane);
    }
#pragma unroll
    for (int i = 0; i < NE; ++i) e11[r][i] = 0;
  }
  const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs) + lane * 16;
  float acc[2][NA];
"""
_CU_cur_3 = """#pragma unroll
    for (int j = 0; j < NA; ++j) acc[r][j] = 0;
#pragma unroll
  for (int u = 0; u < KU; ++u) {
    const int cur = u & 1, nx = cur ^ 1;
    if constexpr (FMT == 0) {
      if (u + 1 < KU) {
        const size_t dep = (uint32_t)w[cur][0][0].x & zero;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int p = 0; p < 3; ++p)
            w[nx][r][p] = ldw(wp + dep + ((size_t)(u + 1) * N + row0 + r) * 96 + p * 32 + lane);
      }
    } else {
      const uint32_t dep = (uint32_t)v[cur][0].x & zero;
      if (u + 1 < KU) {
        const int4* nb = bq + dep + (size_t)(u + 1) * bstride;
#pragma unroll
        for (int p = 0; p < 5; ++p) v[nx][p] = ldw(nb + p * 32);
        cb[nx] = ldw2(reinterpret_cast<const int2*>(nb - lane + 160) + lane);
      }
      if (u == 0 && ESM < 2) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          cnt[r] = ez[r] - ea[r];
          if constexpr (ESM == 1) esc_issue_sm<NE>(E, ea[r] + dep, cnt[r], lane, esm + r * NE * 128);
          else if constexpr (ESM == 0) esc_issue<NE>(E, ea[r], cnt[r], lane, dep, e11[r]);
        }
      }
    }
    if constexpr (FMT == 1 && ESM == 5) {
      if (u == AP) {
        order_point(T0, out);
        cpa_wait();
        __syncwarp();
        const uint32_t xs0_ = (uint32_t)__cvta_generic_to_shared(xs);
#pragma unroll
        for (int r = 0; r < 2; ++r)
          acc[r][1] = esc_apply_sm<NE>(E, ez[r] - ea[r], lane, esm + (ea[r] - ea[0]) * 4u, xs0_, acc[r][1]);
      }
    }
    if constexpr (FMT == 1 && ESM == 7) {
      constexpr int A0 = AP < AP2 ? AP : AP2;
      if (u == A0) {
        order_point(T0, out);
        cpa_wait();
        __syncwarp();
      }
      if (u == AP || u == AP2) {
        const uint32_t xs0_ = (uint32_t)__cvta_generic_to_shared(xs);
#pragma unroll
        for (int r = 0; r < 2; ++r)
          if ((r == 0 && u == AP) || (r == 1 && u == AP2))
            acc[r][1] = esc_apply_sm<NE>(E, ez[r] - ea[r], lane, esm + (ea[r] - ea[0]) * 4u, xs0_, acc[r][1]);
      }
    }
    if constexpr (FMT == 1 && ESM == 6) {
      if (u >= AP && u - AP < NE) {
        if (u == AP) {
          order_point(T0, out);
          cpa_wait();
          __syncwarp();
        }
        const uint32_t xs0_ = (uint32_t)__cvta_generic_to_shared(xs);
"""
_CU_lds4 = """#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 a = lds4(xb + u * 4096 + g * 1024), b = lds4(xb + u * 4096 + g * 1024 + 512);
"""
_CU_f_5 = """#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float f[8];
        if constexpr (FMT == 0) {
          const uint32_t* l0 = reinterpret_cast<const uint32_t*>(&w[cur][r][0]);
          const uint32_t* l1 = reinterpret_cast<const uint32_t*>(&w[cur][r][1]);
          const uint32_t* c = reinterpret_cast<const uint32_t*>(&w[cur][r][2]);
          dec8f(l0[g], l1[g], c[g], T0, f);
        } else {
          const uint32_t* l0 = reinterpret_cast<const uint32_t*>(&v[cur][2 * r]);
          const uint32_t* l1 = reinterpret_cast<const uint32_t*>(&v[cur][2 * r + 1]);
          uint32_t Ha, Hb;
          if (g == 0) h2<0>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
          else if (g == 1) h2<1>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
          else if (g == 2) h2<2>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
          else h2<3>(CX[r], CY[r], CZ[r], T0, Ha, Hb);
          dec11f(l0[g], l1[g], Ha, Hb, f);
        }
        acc[r][0 % NA] = fmaf(f[0], a.x, acc[r][0 % NA]); acc[r][1 % NA] = fmaf(f[1], a.y, acc[r][1 % NA]);
        acc[r][2 % NA] = fmaf(f[2], a.z, acc[r][2 % NA]); acc[r][3 % NA] = fmaf(f[3], a.w, acc[r][3 % NA]);
        acc[r][4 % NA] = fmaf(f[4], b.x, acc[r][4 % NA]); acc[r][5 % NA] = fmaf(f[5], b.y, acc[r][5 % NA]);
        acc[r][6 % NA] = fmaf(f[6], b.z, acc[r][6 % NA]); acc[r][7 % NA] = fmaf(f[7], b.w, acc[r][7 % NA]);
      }
    }
  }
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs);
  if constexpr (ESM == 1 || ESM == 2 || ESM == 4) {
    cpa_wait();
    __syncwarp();
  }
"""
_CU_z = """#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float z = acc[r][0];
"""
_CU_ldsf_2 = """#pragma unroll
    for (int j = 1; j < NA; ++j) z += acc[r][j];
    if constexpr (FMT == 0 && ESM == 3) {
    } else if constexpr (FMT == 0) {
      if constexpr (ESM == 1) e12[r] = ldsu4(esm + r * 512 + lane * 16);
      if (e12[r].x != 0xffffffffu && lane < ecap) {
        const float xv = ldsf(xs0 + e12[r].x * 4);
        z = fmaf(__uint_as_float(e12[r].y << 16), xv, z);
        z = fmaf(-__uint_as_float(e12[r].z << 16), xv, z);
      }
    } else if constexpr (ESM != 3 && ESM != 4 && ESM != 5 && ESM != 6 && ESM != 7) {
      if constexpr (ESM == 2) {
        z = esc_apply_sm<NE>(E, ez[r] - ea[r], lane, esm + (ea[r] - ea[0]) * 4u, xs0, z);
      } else if constexpr (ESM == 1) z = esc_apply_sm<NE>(E, cnt[r], lane, esm + r * NE * 128, xs0, z);
      else z = esc_apply<NE>(E, cnt[r], lane, e11[r], xs0, z);
    }
"""
_CU_dec8a = """__device__ __forceinline__ uint4 dec8a(uint32_t lo0, uint32_t lo1, uint32_t c, uint32_t b4) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(c));
  const uint32_t h0 = (c & 0x87878787u) + b4, h1 = (r & 0x87878787u) + b4;
  return make_uint4(prmt(lo0, h0, 0x5140u), prmt(lo0, h0, 0x7362u), prmt(lo1, h1, 0x5140u), prmt(lo1, h1, 0x7362u));
}
"""
_CU_OKCCW_HMODE = """#if OKCCW_HMODE == 8
  const uint4 l0 = make_uint4(ca, ca * 3u, ca ^ t0, ca + t1), l1 = make_uint4(ca * 5u, ca ^ 77u, ca + 9u, t0 ^ ca),
              c = make_uint4(ca * 7u, ca ^ t1, ca + 3u, ca * 11u);
#else
  const uint4 l0 = ld_sh_u4(ca), l1 = ld_sh_u4(ca + 512), c = ld_sh_u4(ca + 1024);
#endif
#if OKCCW_ADEC
  const uint32_t b4 = (t0 & 0xFFu) * 0x01010101u;
  A[0] = dec8a(l0.x, l0.y, c.x, b4);
  A[1] = dec8a(l0.z, l0.w, c.y, b4);
  A[2] = dec8a(l1.x, l1.y, c.z, b4);
  A[3] = dec8a(l1.z, l1.w, c.w, b4);
#else
  A[0] = dec8(l0.x, l0.y, c.x, t0, t1);
  A[1] = dec8(l0.z, l0.w, c.y, t0, t1);
  A[2] = dec8(l1.x, l1.y, c.z, t0, t1);
  A[3] = dec8(l1.z, l1.w, c.w, t0, t1);
#endif
}

"""
_CU_mbar_wait_16 = _CU_mbar_wait_17
_CU_launch_11 = "".join([
    _CU_launch_2.replace('stream', """stream,
           CUtensorMapL2promotion l2p = CU_TENSOR_MAP_L2_PROMOTION_L2_256B"""),
    _CU_OKCCW_X3D.replace('CU_TENSOR_MAP_L2_PROMOTION_L2_256B', 'l2p').replace("""

}

""", """

}
"""),
])
_CU_pol_normal = """__device__ __forceinline__ uint64_t pol_normal() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p)); return p;
}
"""
_CU_XCP = """template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int XCP=0>
"""
_CU_OLEncode = """using OLEncode=decltype(&cuTensorMapEncodeTiled);
inline int ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {
  static OLEncode encode=nullptr;
  if(!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
    if(rc!=cudaSuccess || !encode) return -100;
  }
  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
"""
_CU_OPT_XU = """constexpr int OPT_XU = 1;
constexpr int OPT_NOORD = 2;
constexpr int OPT_WFIRST = 8;
constexpr int OPT_XS = 16;
constexpr int OPT_DNOMMA = 32;
constexpr int OPT_DNORED = 64;
constexpr int OPT_DNOX = 128;
constexpr int OPT_DNOW = 256;
constexpr int OPT_DNOCB = 512;
constexpr int OPT_PRED = 1024;
constexpr int OPT_DNOWAIT = 4096;
constexpr int OPT_W0W = 8192;
constexpr int OPT_XFIRST = 16384;
"""
_CU_x87ff87ffu = """#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = (a[q] & 0x87ff87ffu) + T0;
}
"""
_CU_never_2 = """__device__ __noinline__ void never(void* p) { asm volatile("trap;"); }

"""
_CU_cp_commit_2 = """R11QKA_D void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
"""
_CU_cp_wait = """R11QKA_D void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
"""
_CU_fence_init = """R11QKA_D void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
R11QKA_D void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
"""
_CU_Fmt = """template <int FMT> struct Fmt;
template <> struct Fmt<0> { static constexpr int NL = 4; };
"""
_CU_Fmt_2 = """template <> struct Fmt<1> { static constexpr int NL = 3; };

"""
_CU_A_3 = """#pragma unroll
    for (int l = 0; l < 4; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
    dec<DEC>(w[0].x, w[0].y, w[2].x, T0, T1, A + 0);
    dec<DEC>(w[0].z, w[0].w, w[2].y, T0, T1, A + 4);
    dec<DEC>(w[1].x, w[1].y, w[2].z, T0, T1, A + 8);
    dec<DEC>(w[1].z, w[1].w, w[2].w, T0, T1, A + 12);
  }
}

"""
_CU_part_7 = """#pragma unroll
  for (int r = 0; r < NR; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}

"""
_CU_NTMAX = """template <int FMT, int MT, int RT, int ST, int RED, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS,
          int DEC, int OPT>
"""
_CU_loadx = """#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][j][l] = ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
  };
  auto loadx = [&](int slot, int s) {
    if constexpr (!XU) {
"""
_CU_min_5 = """#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = ldx(xp);
        xv[slot][n][1] = ldx(xp + 8);
      }
    }
  };
  auto load = [&](int slot, int s) {
    loadw(slot, s);
    loadx(slot, s);
  };
  if constexpr (WFIRST) {
"""
_CU_order_point = """#pragma unroll
    for (int s = 0; s < ST; ++s) loadx(s, s);
  } else {
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
  }
  order_point<OPT>(m, outp);

  float acc[RT][MT][4];
"""
_CU_nxt = """#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;
  uint32_t nxt = 0xFFFFFFFFu;
  int ep = 0;
  if constexpr (C12) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll (((OPT & OPT_FULLU) && CKU) ? CKU : 1)
  for (int i = 0; i < KU; i += ST) {
"""
_CU_si = """#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if (ST == 3 && si >= KU) break;
      uint32_t b[MT][8];
      if constexpr (XU) {
"""
_CU_min_6 = """#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          const uint4 z0 = ldx(xp), z1 = ldx(xp + 8);
          b[n][0] = z0.x; b[n][1] = z0.y; b[n][2] = z0.z; b[n][3] = z0.w;
          b[n][4] = z1.x; b[n][5] = z1.y; b[n][6] = z1.z; b[n][7] = z1.w;
        }
        order_point<OPT>(m, outp);
      }
      uint32_t A[RT][16];
"""
_CU_decode = """#pragma unroll
      for (int j = 0; j < RT; ++j) decode<FMT, DEC>(w[s][j], A[j], T0, T1);
      if constexpr (!XU) {
"""
_CU_useq_5 = """#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const uint32_t useq = (uint32_t)(si * RT + j);
          if ((nxt >> 18) == useq) {
            do {
              if (lane == (int)((nxt >> 13) & 31u)) patch<16>(A[j], nxt);
              ++ep;
              nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
            } while ((nxt >> 18) == useq);
          }
        }
      }
"""
_CU_tok_13 = """#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * t + (c & 1);
      const int row = row0 + tile * 16 + g + 8 * (c >> 1);
      if (tok < m) store(out + (size_t)tok * N + row, vv[c]);
    }
  };
  if constexpr (RED == 5) {
    const int NI = WR * RT * TV * 8, OWN = NI / S;
    float4* recv = reinterpret_cast<float4*>(smem);
    const int t = lane & 3, g = lane >> 2;
    cl_wait();
    auto push = [&](int idx, int part, float4 v) {
      const int owner = idx / OWN, local = idx % OWN;
      float4* dst = recv + (size_t)part * OWN + local;
      if (rank == (uint32_t)owner) *dst = v;
      else st_async4(mapa(smem_u32(dst), owner), v, mapa(bar, owner));
    };
    if (t < TV) {
"""
_CU_tn_3 = """#pragma unroll
          for (int n = 0; n < MT; ++n) {
            const int tn = n * 4 + t;
            if (tn < TV) {
              const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
              float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
              const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
              if (rank == 0) *dst = v;
              else st_async4(mapa(smem_u32(dst), 0), v, rbar);
            }
          }
      }
      if (rank != 0) return;
      __syncthreads();
      wait_bar(bar);
      reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
    } else {
      float4* part = recv + (size_t)S * NIc;
      if (t < TV) {
"""
_CU_NTMAX_2 = """template <int FMT, int MT, int RT, int ST, int RED, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS,
          int DEC, int OPT, int MINB>
"""
_CU_k3 = _CU_k1.replace(""";
  auto""", """;
  const int XOFF = (RED == 0 ? 1 : S) * NW * RT * MT * 512;
  const uint32_t xsw = smem_u32(smem) + (uint32_t)(XOFF + warp * (ST * MT * 1024));
  const int XR = min(m, MT * 8);
  const __nv_bfloat16* xg = x + (size_t)c0 * 64;
  auto""").replace(""");
  static_assert""", """);
  static_assert(!(XS && XU), "k3: XS and XU are exclusive");
  static_assert""").replace('games: ', 'games: 0, ').replace(' "k1 end', ' "k3 end').replace("""
  static_assert(RED =""", """
  static_assert(RED == 0 || RED =""").replace('OPT_WFIRST', """OPT_WFIRST, XS = OPT & OPT_XS;
  constexpr bool DNOMMA = OPT & OPT_DNOMMA, DNORED = OPT & OPT_DNORED, DNOX = OPT & OPT_DNOX, DNOW = OPT & OPT_DNOW;
  constexpr bool DNOCB = OPT & OPT_DNOCB, PRED = OPT & OPT_PRED, EARLYW = (OPT & OPT_EARLYW) && PUSH;
  constexpr bool DNOWAIT = OPT & OPT_DNOWAIT, W0W = OPT & OPT_W0W""").replace(') k1', ', MINB) k3')
_CU_ldw = """#pragma unroll
      for (int l = 0; l < NL; ++l) {
        if constexpr (DNOW) w[slot][j][l] = make_int4((int)(T0 ^ (uint32_t)s), (int)(T1 + l), lane ^ j, (int)gw + s);
        else w[slot][j][l] = ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      }
  };
  auto loadx = [&](int slot, int s) {
    if constexpr (XS) {
      const uint32_t d0 = xsw + (uint32_t)(slot * (MT * 1024));
      for (int c = lane; c < XR * 8; c += 32)
        cp_async16(d0 + (uint32_t)((c >> 3) * 128 + (c & 7) * 16), xg + (size_t)(c >> 3) * K + s * 64 + (c & 7) * 8);
      cp_commit();
    } else if constexpr (DNOX) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        xv[slot][n][0] = make_uint4(T0 + s, T1, (uint32_t)lane, (uint32_t)n);
        xv[slot][n][1] = make_uint4(T1 + s, T0, (uint32_t)lane, (uint32_t)n);
      }
    } else if constexpr (!XU) {
"""
_CU_rank_2 = _CU_rank.replace("""
    cl_arrive""", """
    if constexpr (!DNOCB) cl_arrive""").replace('PUSH', 'PUSH && !DNORED')
_CU_cp_wait_2 = "".join([
    """#pragma unroll
      for (int j = 0; j < RT; ++j) decode<FMT, DEC>(w[s][j], A[j], T0, T1);
      if constexpr (XS) {
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t xb = xsw + (uint32_t)(s * (MT * 1024) + (lane & 3) * 32);
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const uint32_t ra = xb + (uint32_t)(min(n * 8 + (lane >> 2), m - 1) * 128);
          const uint4 z0 = lds16(ra), z1 = lds16(ra + 16);
          b[n][0] = z0.x; b[n][1] = z0.y; b[n][2] = z0.z; b[n][3] = z0.w;
          b[n][4] = z1.x; b[n][5] = z1.y; b[n][6] = z1.z; b[n][7] = z1.w;
        }
        __syncwarp();
      } else if constexpr (!XU) {
""",
    _CU_b.replace(""";
      if""", """;
      if constexpr (EARLYW) {
        if (si == 0) cl_wait();
      }
      if""").replace(""";
      order_point""", """;
      else if constexpr (XS) cp_commit();
      order_point"""),
])
_CU___uint_as_float = "".join([
    _CU_acc.replace(""");
    """, """);
          }
    """).replace('q) ', """q) {
            if constexpr (DNOMMA)
              acc[j][n][q] += __uint_as_float((A[j][4 * q] ^ A[j][4 * q + 1] ^ A[j][4 * q + 2] ^ A[j][4 * q + 3] ^
                                               b[n][2 * q] ^ b[n][2 * q + 1]) & 0x3f7fffffu);
            else """),
    """#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * t + (c & 1);
      const int row = row0 + tile * 16 + g + 8 * (c >> 1);
      if (tok < m) store(out + (size_t)tok * N + row, vv[c]);
    }
  };
  if constexpr (DNORED) {
    const int t = lane & 3, g = lane >> 2;
    if (t < TV) {
""",
])
_CU_emit_compact = """#pragma unroll
        for (int n = 0; n < MT; ++n)
          if (n * 4 + t < TV)
            emit_compact(((wr * RT + j) * TV + n * 4 + t) * 8 + g,
                         make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]));
    }
  } else if constexpr (RED == 0) {
    const int NIc = WR * RT * TV * 8;
    const int t = lane & 3, g = lane >> 2;
    float4* part = reinterpret_cast<float4*>(smem);
    if (t < TV) {
"""
_CU_part_8 = "".join([
    """#pragma unroll
        for (int n = 0; n < MT; ++n)
          if (n * 4 + t < TV)
            part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
                make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
    }
    __syncthreads();
    reduce(part, NIc, WK, NIc, tid, nt, emit_compact);
  } else if constexpr (RED == 5) {
    const int NI = WR * RT * TV * 8, OWN = NI / S;
    float4* recv = reinterpret_cast<float4*>(smem);
    const int t = lane & 3, g = lane >> 2;
    if constexpr (!EARLYW) cl_wait();
    auto push = [&](int idx, int part, float4 v) {
      const int owner = idx / OWN, local = idx % OWN;
      float4* dst = recv + (size_t)part * OWN + local;
      if (rank == (uint32_t)owner) *dst = v;
      else st_async4(mapa(smem_u32(dst), owner), v, mapa(bar, owner));
    };
    if (t < TV) {
""",
    _CU_idx_3.replace("""
      cl_wait""", """
      if constexpr (!DNOCB && !EARLYW && !DNOWAIT) cl_wait"""),
])
_CU_tn_4 = """#pragma unroll
          for (int n = 0; n < MT; ++n) {
            const int tn = n * 4 + t;
            if (tn < TV) {
              const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
              float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
              const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
              if (rank == 0) *dst = v;
              else st_async4(mapa(smem_u32(dst), 0), v, rbar);
            }
          }
      }
      if (rank != 0) return;
      __syncthreads();
      wait_bar(bar);
      if constexpr (PRED) {
        const int P = S * WK, PT = nt / NIc;
        float4* red = recv + (size_t)P * NIc;
        const int slot = tid % NIc, pg = tid / NIc;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int p = pg; p < P; p += PT) add4(v, recv[(size_t)p * NIc + slot]);
        for (int o = NIc; o < 32; o <<= 1) {
          v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
          v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
        }
        if (lane < NIc) red[(size_t)warp * NIc + lane] = v;
        __syncthreads();
        if (tid < NIc) {
          float4 u = red[tid];
          for (int w2 = 1; w2 < nt / 32; ++w2) add4(u, red[(size_t)w2 * NIc + tid]);
          emit_compact(tid, u);
        }
      } else {
        reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
      }
    } else {
      float4* part = recv + (size_t)S * NIc;
      if (t < TV) {
"""
_CU_part_9 = "".join([
    _CU_part.replace(""");
      const""", """);
      }
      const""").replace("""
      cl_wait""", """
      } else {
        __syncthreads();
        if constexpr (!EARLYW && !DNOWAIT && !DNOCB) cl_wait""").replace("""}
      __syncthreads""", """}
      if constexpr (W0W) {
        if (warp == 0) cl_wait();
        __syncthreads"""),
    """template <int FMT, int MT, int RT, int ST, int RED, int NTMAX, int MINB, int CM, int CN, int CK, int CWR, int CWK, int CKU,
          int CS, int XM, int DEC, int OPT>
""",
    _CU_k1.replace('auto loadw', """const int XOFF1 = RED == 6 ? (1 + WK) * WR * RT * MT * 512 : NW * RT * MT * 512;
  const uint32_t xsw = smem_u32(smem) + (uint32_t)(XOFF1 + warp * (ST * MT * 1024));
  const int XR = min(m, MT * 8);
  const __nv_bfloat16* xg = x + (size_t)c0 * 64;
  auto load""").replace(""";
  int4""", """;

  int4""").replace(""";

  const""", """;
  (void)rt0;
  uint32_t rank = 0;
  if constexpr (PUSH) {
    rank = cta_rank();
    if constexpr (RED == 3) {
      if (rank == 0) {
        const uint32_t parts = (uint32_t)((S - 1) * WR);
        if (tid == 0) { mbar_init(bar, 1); fence_init(); }
        __syncthreads();
        if (tid == 0) { mbar_expect(bar, parts * RT * TV * 128u); fence_init(); }
      }
    } else {
      if constexpr (RED >= 5) {
        if (tid == 0) mbar_init(bar, 1);
        __syncthreads();
      }
      if ((RED >= 5 || rank == 0) && tid == 0) {
        const uint32_t parts = (uint32_t)((S - 1) * NW);
        if constexpr (RED < 5) mbar_init(bar, 1);
        if constexpr (RED == 6) {
          mbar_expect(bar, (S - 1) * WR * RT * MTT * 512u / S);
        } else if constexpr (RED >= 5) {
          mbar_expect(bar, (S - 1) * NW * RT * MTT * 512u / S);
        } else mbar_expect(bar, parts * RT * TV * 128u);
        fence_init();
      }
    }
    cl_arrive();
  }

  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (C12) my_e = lde(esc + (size_t)gw * 32 + lane);

  const""").replace(' MT,', ' MTT,').replace('31,', """31;
  const int""").replace(""");
  __nv_bfloat16""", """);
  constexpr bool EARLYW = (OPT & OPT_EARLYW) && PUSH;
  __nv_bfloat16""").replace('(BUNDLE_QKV owner path) is MT 1 only', '/ 6 receive area').replace(' "k1 RED', """ "k2 x modes: 0, 1, 7");
  static_assert(XM != 1 || RED >= 5, "k2 XM 1: ring after the RED""").replace('= 1, ', '= 1 || XM == 7, ').replace('| MT ', '| XM ').replace('RED != 5', 'XM == 0').replace('5"', '5, 6"').replace('"k1', '"k2').replace('== 5, "', '== 5 || RED == 6, "').replace("""== 3 || RED == 5;
  constexpr bool XU = OPT & OPT_XU, WFIRST = OPT & OPT_WFIRST""", '<= 6').replace('= 2 || RED <', '= 2 && RED <').replace(' RED == 2', ' RED >= 2').replace('NL;', 'NL, MTT = MT;').replace(') k1', ', (MINB > 0 ? MINB : 1)) k2'),
])
_CU_d0 = """#pragma unroll
      for (int l = 0; l < NL; ++l) w[slot][j][l] = ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
    if constexpr (XM == 1) {
      const uint32_t d0 = xsw + (uint32_t)(slot * (MT * 1024));
      for (int c = lane; c < XR * 8; c += 32) {
        const int r = c >> 3, q = c & 7;
        cp_async16(d0 + (uint32_t)(r * 128 + ((q ^ (r & 7)) << 4)), xg + (size_t)r * K + s * 64 + q * 8);
      }
      cp_commit();
    }
    if constexpr (XM == 0) {
"""
_CU_si_2 = """#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if (ST == 3 && si >= KU) break;
      uint32_t b[MT][8];
      if constexpr (XM == 7) {
"""
_CU_b_4 = """#pragma unroll
      for (int j = 0; j < RT; ++j) decode<FMT, DEC>(w[s][j], A[j], T0, T1);
      if constexpr (XM == 0) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
      }
      if constexpr (XM == 1) {
        cp_wait<ST - 1>();
        __syncwarp();
        const uint32_t xb = xsw + (uint32_t)(s * (MT * 1024));
"""
_CU_acc_2 = "".join([
    _CU_acc.replace('TV', 'MTT').replace('3, t', '5, n').replace('7', '31').replace(' g', ' ln').replace('emit_compact', 'emit_full'),
    """#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) store(out + (size_t)tok * N + row, vv[c]);
    }
  };
  auto emit_compact = [&](int idx, float4 v) {
    const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * t + (c & 1);
      const int row = row0 + tile * 16 + g + 8 * (c >> 1);
      if (tok < m) store(out + (size_t)tok * N + row, vv[c]);
    }
  };
  if constexpr (RED == 6) {
    const int NI = WR * RT * MTT * 32;
    const int OWN = NI / S;
    float4* recv = reinterpret_cast<float4*>(smem);
    float4* part = recv + (size_t)S * OWN;
""",
])
_CU_gi = """#pragma unroll
      for (int n = 0; n < MT; n++) {
        const int gi = ((wr * RT + j) * MTT + n) * 32 + lane;
        part[(size_t)wk * NI + gi] = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
      }
    __syncthreads();
    if constexpr (!EARLYW) cl_wait();
    for (int idx = tid; idx < NI; idx += nt) {
      float4 v = part[idx];
      for (int w2 = 1; w2 < WK; ++w2) add4(v, part[(size_t)w2 * NI + idx]);
      const int dst_rank = idx / OWN, li = idx % OWN;
      float4* dst = recv + (size_t)rank * OWN + li;
      if (rank == (uint32_t)dst_rank) *dst = v;
      else st_async4(mapa(smem_u32(dst), dst_rank), v, mapa(bar, dst_rank));
    }
    __syncthreads();
    wait_bar(bar);
    for (int idx = tid; idx < OWN; idx += nt) {
      float4 v = recv[idx];
      for (int r2 = 1; r2 < S; ++r2) add4(v, recv[(size_t)r2 * OWN + idx]);
      emit_full(rank * OWN + idx, v);
    }
  } else if constexpr (RED >= 5) {
    const int NI = WR * RT * MTT * 32;
    const int OWN = NI / S;
    float4* recv = reinterpret_cast<float4*>(smem);
    auto emit_owned = [&](int idx, float4 v) { emit_full(rank * OWN + idx, v); };
    if constexpr (!EARLYW) cl_wait();
"""
_CU_global_idx = """#pragma unroll
      for (int n = 0; n < MT; n++) {
        const int global_idx = ((wr * RT + j) * MTT + n) * 32 + lane;
        const int dst_rank = global_idx / OWN, idx = global_idx % OWN;
        float4* dst = recv + (rank * WK + wk) * OWN + idx;
        const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
        if (rank == (uint32_t)dst_rank) *dst = v;
        else st_async4(mapa(smem_u32(dst), dst_rank), v, mapa(bar, dst_rank));
      }
    __syncthreads();
    wait_bar(bar);
    reduce(recv, OWN, S * WK, OWN, tid, nt, emit_owned);
  } else {
    const int NIc = WR * RT * TV * 8;
    const int t = lane & 3, g = lane >> 2;
    float4* recv = reinterpret_cast<float4*>(smem);
    if constexpr (RED == 2) {
      if constexpr (!EARLYW) cl_wait();
      if (t < TV) {
        const uint32_t rbar = mapa(bar, 0);
"""
_CU_part_10 = "".join([
    _CU_part.replace("""
      cl_wait""", """
      if constexpr (!EARLYW) cl_wait"""),
    """static int smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

struct Info {
  int regs, local, static_smem, dyn_smem, clusters, ctas_per_sm, threads, grid;
};


""",
])
_CU_launch_common = """static int launch_common(Kern kern, bool k2style, int FMT_, int MT, int RT, int ST, int RED, int NTMAX, int CM, int CN,
                         int CK, int WR, int WK, int KU, int S, const int4* wp, const __nv_bfloat16* x, void* out,
                         const uint32_t* esc, int m, int N, int K, uint32_t T0, uint32_t T1, int pol,
                         cudaStream_t stream, int& max_dyn, Info* info, bool xs = false, bool pred = false,
                         bool xs2 = false) {
  (void)FMT_;
  if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
  const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
  if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
  if (N % RB) return -2;
  if ((int64_t)S * WK * KU * 64 != K) return -3;
  if ((ST != 3 && KU % ST) || KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  if (S < 1 || S > 16 || ((S == 1) != (RED == 0))) return -9;
  if (k2style && RED >= 5 && (WR * RT * MT * 32) % S) return -14;
  const int TV = std::min(4 * MT, (m + 1) / 2);
  size_t sm = 0;
  if (RED == 0) sm = (size_t)NW * RT * TV * 128;
  else if (RED == 5) sm = k2style ? (size_t)NW * RT * MT * 512 : (size_t)NW * RT * TV * 128;
  else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * MT * 512;
  else if (RED == 2) sm = (size_t)(S + (pred ? 1 : 0)) * NW * RT * TV * 128;
  else sm = (size_t)(S + WK) * WR * RT * TV * 128;
  if (xs) sm = (size_t)(RED == 0 ? 1 : S) * NW * RT * MT * 512 + (size_t)NW * ST * MT * 1024;
  if (xs2) sm += (size_t)NW * ST * MT * 1024;
  if (max_dyn < 0) {
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    max_dyn = smem_optin() - (int)fa.sharedSizeBytes;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  }
  if ((int64_t)sm > max_dyn) return -6;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[2];
  lc.gridDim = dim3(N / RB, S, 1);
  lc.blockDim = dim3(nt, 1, 1);
  lc.dynamicSmemBytes = sm;
  lc.stream = stream;
  lc.attrs = at;
  lc.numAttrs = 0;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 1;
    at[0].val.clusterDim.y = S;
    at[0].val.clusterDim.z = 1;
    lc.numAttrs = 1;
    if (pol >= 0) {
      at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
      at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(pol);
      lc.numAttrs = 2;
    }
  }
  if (info) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    info->regs = fa.numRegs;
    info->local = (int)fa.localSizeBytes;
    info->static_smem = (int)fa.sharedSizeBytes;
    info->dyn_smem = (int)sm;
    int v = 0;
    info->clusters = S > 1 ? (cudaOccupancyMaxActiveClusters(&v, kern, &lc) == cudaSuccess ? v : -11) : 0;
    cudaGetLastError();
    v = 0;
    info->ctas_per_sm = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm) == cudaSuccess ? v : -11;
    cudaGetLastError();
    info->threads = nt;
    info->grid = (N / RB) * S;
    return 0;
  }
  cudaLaunchKernelEx(&lc, kern, wp, x, out, esc, m, N, K, WR, WK, KU, T0, T1);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

"""
_CU_launch_k3 = "".join([
    _CU_launch_k1.replace(' info);', ' info, (OPT & OPT_XS) != 0, (OPT & OPT_PRED) != 0);').replace('OPT>', 'OPT, MINB>').replace(' k1', ' k3').replace('launch_k1', 'launch_k3'),
    """template <int FMT, int MT, int RT, int ST, int RED, int NTMAX, int MINB, int CM, int CN, int CK, int CWR, int CWK,
          int CKU, int CS, int XM, int DEC, int OPT>
""",
    _CU_launch_k1.replace(' info);', ' info, false, false, XM == 1);').replace('kern, false, ', 'kern, true, ').replace(' DEC', ' XM, DEC').replace('<FMT, MT, RT, ST, RED, NTMAX, CM, CN, CK, CWR, CWK,', '<FMT, MT, RT, ST, RED, NTMAX, MINB, CM, CN, CK, CWR, CWK,').replace(' k1', ' k2').replace('launch_k1', 'launch_k2'),
])
_CU_pack_kind_of = """static int pack_kind_of(int v) { return (v == 2) ? 2 : 1; }

static bool has_twin(int v) { return v == 0 || v == 1 || v == 2 || v == 4 || v == 5; }

"""
_CU_sched_mb = """__host__ __device__ constexpr int sched_mb(int sc) { return sc == 0 ? 1 : sc == 2 ? 4 : 2; }

"""
_CU_ldw_2 = """#pragma unroll
        for (int p = 0; p < 3; ++p)
          w[nx][b][p] = ldw(wq + dep + (size_t)(sched_st(SC, bt + D) + b) * ustride + p * 32);
    }
"""
_CU_f_6 = _CU_f.replace("""if constexpr (C11) {
          uint32_t cw = g == 0 ? Cw[0] : g == 1 ? (Cw[0] >> 24) | (Cw[1] << 8) : g == 2 ? (Cw[1] >> 16) | (Cw[2] << 16) : Cw[2] >> 8;
          dec11f(L0[g],L1[g],cw,T0,f);
        } else """, '')
_CU_launch_12 = "".join([
    _CU_launch_3.replace("""

}
""", """

}

"""),
    """namespace rs1 {
template<int M, int NT, int ST>
__global__ void rr_scalar_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                float* __restrict__ y, int m) {
  constexpr int K=8192;
  int tid=threadIdx.x, row=blockIdx.x, lane=tid&31, warp=tid>>5;
  float acc[M][4]={};
  float4 ww[ST];
  uint2 xx[ST][M];
  auto ld=[&](int slot,int i) {
    ww[slot]=reinterpret_cast<const float4*>(w+row*K)[i];
    #pragma unroll
    for(int t=0;t<M;t++) {
      if(t<m) xx[slot][t]=reinterpret_cast<const uint2*>(x+t*K)[i];
    }
  };
  #pragma unroll
  for(int s=0;s<ST;s++) ld(s,tid+s*NT);
  #pragma unroll 1
  for(int base=tid;base<K/4;base+=ST*NT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      float4 v=ww[s];
      uint2 a[M];
      #pragma unroll
      for(int t=0;t<M;t++) a[t]=xx[s][t];
      if(base+(s+ST)*NT<K/4) ld(s,base+(s+ST)*NT);
      #pragma unroll
      for(int t=0;t<M;t++) if(t<m) {
        __nv_bfloat162 z0=*reinterpret_cast<__nv_bfloat162*>(&a[t].x);
        __nv_bfloat162 z1=*reinterpret_cast<__nv_bfloat162*>(&a[t].y);
        float2 f0=__bfloat1622float2(z0),f1=__bfloat1622float2(z1);
        acc[t][0]=fmaf(v.x,f0.x,acc[t][0]);
        acc[t][1]=fmaf(v.y,f0.y,acc[t][1]);
        acc[t][2]=fmaf(v.z,f1.x,acc[t][2]);
        acc[t][3]=fmaf(v.w,f1.y,acc[t][3]);
      }
    }
  }
  __shared__ float sums[M][NT/32];
  #pragma unroll
  for(int t=0;t<M;t++) if(t<m) {
    float v=(acc[t][0]+acc[t][1])+(acc[t][2]+acc[t][3]);
    #pragma unroll
    for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
    if(lane==0) sums[t][warp]=v;
  }
  __syncthreads();
  if(warp==0) {
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
      float v=lane<NT/32?sums[t][lane]:0.f;
      #pragma unroll
      for(int d=16;d;d>>=1) v+=__shfl_down_sync(0xffffffff,v,d);
      if(lane==0) y[t*256+row]=v;
    }
  }
}

int rr_scalar(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {
  auto kern=rr_scalar_kernel<1,512,2>;
  if(query==2) {
    cudaFuncAttributes fa;
    if(cudaFuncGetAttributes(&fa,kern)!=cudaSuccess) return -10;
    return fa.numRegs*1000+(int)std::min<size_t>(fa.localSizeBytes,999);
  }
  if(m!=1) return -5;
  kern<<<256,512,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)out,m);
  return cudaGetLastError()==cudaSuccess?0:-8;
}


}

namespace rd2 {

""",
])
_CU_ldg_na = """__device__ __forceinline__ uint4 ldg_na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void sts4u(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 lds4u(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ void sts4(uint32_t addr, float a, float b, float c, float d) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ float4 lds4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
__device__ __forceinline__ float lds_bf16f(uint32_t addr) {
  unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ void stg4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void red4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t srcsz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(srcsz) : "memory");
}
"""
_CU_cp_wait_3 = """__device__ __forceinline__ void cp_wait(int n) {
  switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
  }
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
"""
_CU_ld_acq_s32 = """__device__ __forceinline__ int ld_acq_s32(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
"""
_CU_sel4_2 = """__device__ __forceinline__ float sel4(float a, float b, float c, float d, int i) {
  return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;
}

"""
_CU_Args_5 = """

struct Args {
  const uint8_t* Wp;
  const uint4* esc;
  const uint16_t* x;
  float* out;
  int* ctr;
  unsigned long long* dbg;
  int m;
  uint32_t th, tl;
};

"""
_CU_Cfg_5 = """struct Cfg {
  static constexpr int NB = KS / 4;
  static constexpr int KC = NWG * KS * 16;
  static constexpr int S = 8192 / KC;
  static constexpr int J = BN / 8;
  static constexpr int XBLK = BN * 128;
  static constexpr int XREG = NWG * NB * XBLK;
  static constexpr int ECAP = 64;
  static constexpr int ESM = FMT ? NWG * ECAP * 16 : 0;
  static constexpr int SMEM = 1024 + XREG + ESM;
  static constexpr int NT = NWG * 128;
  static constexpr int NCOMP = 4 * S;
  static constexpr int NZ = EG == 3 ? 4 : 0;
  static_assert(KS % 4 == 0 && NB >= 2 && NB <= 4 && 8192 % KC == 0, "KS");
  static_assert(BN % 8 == 0 && BN >= 8 && BN <= 64, "BN");
  static_assert(J * 128 * 16 <= NB * XBLK, "reduce buffer fits the warpgroup's x region");
  static_assert(FMT == 0 || KS % 2 == 0, "c12 step pairs");
};

"""
_CU_rdk2 = """__global__ void __launch_bounds__(NWG * 128, 1) rdk2(const Args a) {
"""
_CU_make_uint4_3 = """#pragma unroll
    for (int i = 0; i < NLD; ++i) R[i] = ldg_na(wp + (size_t)i * 2048);
  }
  uint4 my_esc = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
  if constexpr (FMT == 1) {
    if (T < C::ECAP) my_esc = ldg_na(a.esc + ((size_t)(rt * S + s) * NWG + wg) * C::ECAP + T);
  }
  {
    constexpr int XI = (BN * 8 + 127) / 128;
    const int n0 = T >> 3, c = T & 7;
    const uint32_t sx0 = xs + (uint32_t)(n0 * 128 + ((c ^ (n0 & 7)) << 4));
    const uint16_t* gx[XI];
    uint32_t sz[XI];
#pragma unroll
    for (int i = 0; i < XI; ++i) {
      const int n = n0 + 16 * i;
      const bool ok = n < a.m && (BN * 8 >= 128 || T < BN * 8);
      gx[i] = ok ? a.x + (size_t)n * 8192 + (size_t)kstep0 * 16 + c * 8 : a.x;
      sz[i] = ok ? 16u : 0u;
    }
"""
_CU_cp_commit_3 = """#pragma unroll
      for (int i = 0; i < XI; ++i)
        if (BN * 8 >= 128 || T < BN * 8) cp16(sx0 + (uint32_t)(b * XBLK + i * 2048), gx[i] + (sz[i] ? b * 64 : 0), sz[i]);
      cp_commit();
    }
  }
  int epoch = 0;
  if constexpr (EG == 3) {
    if (tid == 0) epoch = atomicAdd(a.ctr + rt, 1) / S;
  }
  if (dbg && tid == 0) dbg[1] = gtime();
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
  uint4 A[2 * KS];
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    cp_wait(NB - 1 - b);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_sync(1 + wg, 128);
    if (dbg && tid == 0 && b == 0) dbg[2] = gtime();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int st = 4 * b + q;
      if constexpr (FMT == 0) {
        A[2 * st] = R[2 * st];
        A[2 * st + 1] = R[2 * st + 1];
      } else {
        const uint4 U0 = R[3 * (st >> 1)], U1 = R[3 * (st >> 1) + 1], U2 = R[3 * (st >> 1) + 2];
        if ((st & 1) == 0) {
          A[2 * st] = c12_dec(U0.x, U0.y, U2.x, a.th);
          A[2 * st + 1] = c12_dec(U1.x, U1.y, U2.z, a.tl);
        } else {
          A[2 * st] = c12_dec(U0.z, U0.w, U2.y, a.th);
          A[2 * st + 1] = c12_dec(U1.z, U1.w, U2.w, a.tl);
        }
      }
      fence_u4(A[2 * st]);
      fence_u4(A[2 * st + 1]);
    }
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int st = 4 * b + q;
      const uint64_t db = desc_sw128(xs + (uint32_t)(b * XBLK + q * 32));
      wgmma_rs<BN>(acc, A[2 * st], db);
      wgmma_rs<BN>(acc, A[2 * st + 1], db);
    }
    wg_commit();
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
  if (dbg && tid == 0) dbg[3] = gtime();
  const int w = T >> 5, lane = T & 31, g = lane >> 2, t4 = lane & 3;
  if constexpr (FMT == 1) {
    const uint32_t eb = sbase + (uint32_t)(C::XREG + wg * C::ECAP * 16);
    if (T < C::ECAP) sts4u(eb + (uint32_t)(T * 16), my_esc);
    bar_sync(1 + wg, 128);
#pragma unroll 1
    for (int e = 0; e < C::ECAP; ++e) {
      const uint4 en = lds4u(eb + (uint32_t)(e * 16));
      if (en.x == 0xFFFFFFFFu) break;
      const int r = (int)(en.x >> 8), kl = (int)(en.x & 0xFFu);
      const float corr = (__uint_as_float(en.y & 0xFFFF0000u) - __uint_as_float(en.y << 16)) +
                         (__uint_as_float(en.z & 0xFFFF0000u) - __uint_as_float(en.z << 16));
      if ((r >> 4) == w && (r & 7) == g) {
        const int half = (r >> 3) & 1, b = kl >> 6, kc = kl & 63;
#pragma unroll
        for (int j = 0; j < J; ++j) {
          const int n = 8 * j + 2 * t4;
          const uint32_t xa0 = xs + (uint32_t)(b * XBLK + n * 128 + ((((kc >> 3) ^ (n & 7))) << 4) + (kc & 7) * 2);
          const uint32_t xa1 = xs + (uint32_t)(b * XBLK + (n + 1) * 128 + ((((kc >> 3) ^ ((n + 1) & 7))) << 4) + (kc & 7) * 2);
          const float v0 = corr * lds_bf16f(xa0), v1 = corr * lds_bf16f(xa1);
          if (half == 0) { acc[4 * j] += v0; acc[4 * j + 1] += v1; }
          else { acc[4 * j + 2] += v0; acc[4 * j + 3] += v1; }
        }
      }
    }
  }
  if constexpr (NWG > 1) {
    if constexpr (FMT == 1) bar_sync(1 + wg, 128);
    if (wg > 0) {
#pragma unroll
      for (int j = 0; j < J; ++j)
        sts4(xs + (uint32_t)((j * 128 + T) * 16), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    __syncthreads();
    if (wg == 0) {
#pragma unroll
      for (int ww = 1; ww < NWG; ++ww)
#pragma unroll
        for (int j = 0; j < J; ++j) {
          const float4 v = lds4(sbase + (uint32_t)(ww * NB * XBLK + (j * 128 + T) * 16));
          acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
        }
    }
  }
  if (dbg && tid == 0) dbg[4] = gtime();
  if constexpr (EG == 2) {
    if (wg == 0 && a.m < 0) {
#pragma unroll
      for (int j = 0; j < J; ++j) stg4(a.out + (j * 128 + T) * 4, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    return;
  }
  if constexpr (EG == 3) {
    if (wg != 0) return;
    if (tid == 0) {
      int v, guard = 0;
      do {
        v = ld_acq_s32(a.ctr + 32 + rt);
        if (++guard > (1 << 24)) asm volatile("trap;");
      } while (v <= epoch);
      if (dbg) dbg[5] = gtime();
    }
    bar_sync(1, 128);
    const int bb = g & 3, ga = g >> 2;
    const int rowb = rt * 64 + 16 * w + 4 * ga + 8 * (bb >> 1);
"""
_CU_launch_13 = _CU_launch_14.replace("""


""", """


namespace ms {
using rd2::ldg_na; using rd2::red4; using rd2::stg4; using rd2::gtime; using rd2::ld_acq_s32; using rd2::sel4;

""").replace("""


""", """

}

""").replace(', 0,', ', C::SMEM,').replace('GRID, NT,', 'GRID, C::NT,').replace('m}', 'm, (uint32_t)p[3], (uint32_t)p[4]}').replace("""]),
            """, """]) : nullptr,
            """).replace('out, reinterpret_cast', """out,
            EG == 3 ? reinterpret_cast""").replace('{W,', '{W, FMT ? reinterpret_cast<const uint4*>(W + p[2]) : nullptr,').replace(' 0)', ' C::SMEM)').replace(', NT,', ', C::NT,').replace('cudaError_t ', '').replace("""{
    """, """{
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (e != cudaSuccess) return 1000 + (int)e;
    """).replace(', HF', '').replace('msk<NT8', 'rdk2<BN, NWG, KS, FMT').replace("""
  auto""", """
  if (FMT == 1 && (p[2] <= 0 || (p[2] & 15))) return 906;
  auto""").replace('8 * NT8', 'BN').replace('128, NT = EG == 3 ? 288 : 256', 'C::NCOMP + C::NZ').replace("""
  constexpr""", """
  using C = Cfg<BN, NWG, KS, FMT, EG>;
  constexpr""")
_CU_ldg_x = """__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

struct Args {
  const uint8_t* Wp;
  const uint16_t* x;
  float* out;
  int* ctr;
  unsigned long long* dbg;
  int m;
};

template <int NT8, int EG, int HF>
"""
_CU_ldg_x_2 = """#pragma unroll
  for (int b = 0; b < 4; ++b) {
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt)
      B[b][nt] = (8 * nt + g < a.m) ? ldg_x(xp + (size_t)(8 * nt) * 8192 + b * 32) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int q = 0; q < 4; ++q) A[4 * b + q] = ldg_na(wp + (size_t)(4 * b + q) * 512);
  }
  if (dbg && tid == 0) dbg[1] = gtime();
  float c[NT8][4];
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt)
#pragma unroll
    for (int q = 0; q < 4; ++q) c[nt][q] = 0.f;
#pragma unroll
  for (int b = 0; b < 4; ++b)
"""
_CU_xb = "".join([
    """#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
          const uint4& xb = B[b][nt];
          mma16816(c[nt], A[4 * b + 2 * sg + p], sg ? xb.z : xb.x, sg ? xb.w : xb.y);
        }
  if (dbg && tid == 0) dbg[2] = gtime();
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt)
    *reinterpret_cast<float4*>(&red[warp][nt][lane][0]) = make_float4(c[nt][0], c[nt][1], c[nt][2], c[nt][3]);
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (warp != 0) return;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    float4 v = *reinterpret_cast<const float4*>(&red[0][nt][lane][0]);
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float4 u = *reinterpret_cast<const float4*>(&red[w][nt][lane][0]);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    c[nt][0] = v.x; c[nt][1] = v.y; c[nt][2] = v.z; c[nt][3] = v.w;
  }
  if (dbg && tid == 0) dbg[3] = gtime();
  if constexpr (EG == 2) {
    if (a.m < 0) stg4(a.out + lane * 4, c[0][0], c[0][1], c[0][2], c[0][3]);
    return;
  }
  if constexpr (EG == 3) {
    asm volatile("bar.sync 3, 64;" ::: "memory");
    const int bb = g & 3, ga = g >> 2;
    const int rowb = rt * 16 + 4 * ga + 8 * (bb >> 1);
""",
    _CU_v0_2.replace('j', 'nt').replace("""#endif
""", '').replace('[6', '[4').replace('t4', 't').replace(' acc[4 * nt + 3', ' c[nt][3').replace(' acc[4 * nt + 2', ' c[nt][2').replace('acc[4 * nt + ', 'c[nt][').replace('acc[4 * nt', 'c[nt][0').replace('J', 'NT8'),
    """template <int NT8, int EG, int HF = 0>
""",
])
_CU_mstk = "".join([
    _CU_msk.replace('2048', '1024').replace('128', '256').replace('B[4][NT8', 'X[8').replace('uint4 A', """const bool xok = g < a.m;
  uint4 Wf""").replace('s * 1024 + ', 's * 2048 + ').replace(' 4)', ' 8)').replace('* 32 ', '* 64 ').replace("""if constexpr (EG == 3 && HF == 1) asm volatile("bar.sync 5, %0;" :: "n"(NW + 32) : "memory");
  """, '').replace("""      int old = 0;
      if (HF == 1 && tid == NW) old = atomicAdd(a.ctr + rt, 1);
      if (HF == 1) { __syncwarp(); asm volatile("bar.arrive 5, %0;" :: "n"(NW + 32) : "memory"); }
      if (HF == 1 && tid == NW) epoch = old / S;
""", '').replace('& 3)', '& 1)').replace(' 16 ', ' 8 ').replace(' 2)', ' 1)').replace(' 4;', ' 2;').replace('HF == 0 && ', '').replace('NT8][32][4', '32').replace('float', 'float2').replace(' 8,', ' 4,').replace('msk', 'mstk'),
    """#pragma unroll
  for (int b = 0; b < 8; ++b) {
    X[b] = xok ? ldg_x(xp + b * 32) : make_uint4(0u, 0u, 0u, 0u);
    Wf[2 * b] = ldg_na(wp + (size_t)(2 * b) * 512);
    Wf[2 * b + 1] = ldg_na(wp + (size_t)(2 * b + 1) * 512);
  }
  if (dbg && tid == 0) dbg[1] = gtime();
  float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int b = 0; b < 8; ++b)
""",
])
_CU_wv = """#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint4& wv = Wf[2 * b + p];
        const uint4 av = make_uint4(sg ? X[b].z : X[b].x, 0u, sg ? X[b].w : X[b].y, 0u);
        mma16816(c, av, sg ? wv.z : wv.x, sg ? wv.w : wv.y);
      }
  if (dbg && tid == 0) dbg[2] = gtime();
  red[warp][lane] = make_float2(c[0], c[1]);
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (warp != 0) return;
  float2 v = red[0][lane];
#pragma unroll
  for (int w = 1; w < 8; ++w) { const float2 u = red[w][lane]; v.x += u.x; v.y += u.y; }
  if (dbg && tid == 0) dbg[3] = gtime();
  if constexpr (EG == 2) {
    if (a.m < 0) stg4(a.out + lane * 4, v.x, v.y, 0.f, 0.f);
    return;
  }
  if constexpr (EG == 3) {
    asm volatile("bar.sync 3, 64;" ::: "memory");
    if (g < a.m)
      asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(a.out + (size_t)g * 256 + rt * 8 + 2 * t),
                   "f"(v.x), "f"(v.y) : "memory");
    if (dbg && tid == 0) dbg[4] = gtime();
  }
}

"""
_CU_launchT = _CU_launch_9.replace("""


""", """

}

""").replace('msk<NT8, EG, HF', 'mstk<EG').replace(' * NT8', '').replace('launch', 'launchT')
_CU_dd_cap2_b_cpssm_never = """__device__ __noinline__ void dd_cap2_b_cpssm_never(void* p) { asm volatile("trap;"); }

"""
_CU_CpsSmFmt = """template <int FMT> struct CpsSmFmt;
template <> struct CpsSmFmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct CpsSmFmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct CpsSmFmt<2> { static constexpr int NL = 8, NA = 2; };
template <> struct CpsSmFmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT>
"""
_CU_A_4 = """#pragma unroll
    for (int l = 0; l < CpsSmFmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
#pragma unroll
    for (int h = 0; h < CpsSmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      dd_cap2_b_cpssm_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
      dd_cap2_b_cpssm_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
      dd_cap2_b_cpssm_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
      dd_cap2_b_cpssm_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
    }
  }
}

"""
_CU_DIAG = """template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int CP, int XV>
"""
_CU_dd_cap2_b_cpssm_smem_u32 = """#pragma unroll
          for (int j=0; j<RT; ++j)
#pragma unroll
            for (int l=0; l<NL; ++l) {
              const uint32_t dst=dd_cap2_b_cpssm_smem_u32(rawring + (((slot*NW+warp)*RT+j)*NL+l)*32+lane);
              const int4* src=wq+(size_t)si*sstride+(j*NL+l)*32;
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
#pragma unroll
    for (int q=0; q<CP; ++q) stage_weights(q,q);
    int4 w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load = [&](int slot, int s) {
"""
_CU_min_7 = """#pragma unroll
        for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = dd_cap2_b_cpssm_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
      if constexpr (!NOX && !RO && !(XV & 4)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
          xv[slot][n][0] = dd_cap2_b_cpssm_ldx(xp);
          xv[slot][n][1] = dd_cap2_b_cpssm_ldx(xp + 8);
        }
      }
    };
#pragma unroll
    for (int s = 0; s < ST; ++s) load(s, s);
    dd_cap2_b_cpssm_order_point(m, outp);

    float acc[NA][RT][MT][4];
"""
_CU_fold_4 = """#pragma unroll
          for (int c = 0; c < 4; ++c) acc[h][j][n][c] = 0.f;
    uint32_t fold = 0;
    uint32_t nxt = 0xFFFFFFFFu;
    int ep = 0;
    if constexpr (C12 && !RO) nxt = __shfl_sync(0xffffffffu, my_e, 0);

#pragma unroll 1
    for (int i = 0; i < KU; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int si = i + s;
        if (ST == 3 && si >= KU) break;
        if constexpr (RO) {
"""
_CU_dd_cap2_b_cpssm_smem_u32_2 = """#pragma unroll
            for (int j=0; j<RT; ++j)
#pragma unroll
              for (int l=0; l<NL; ++l) {
                const uint32_t src=dd_cap2_b_cpssm_smem_u32(rawring+((((si%CP)*NW+warp)*RT+j)*NL+l)*32+lane);
                int4& v=w[s][j][l];
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(src) : "memory");
              }
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) dd_cap2_b_cpssm_decode<FMT>(w[s][j], A[j], T0, T1, U0, U1);
          if constexpr (CP > 0) stage_weights(si%CP,si+CP);
          uint32_t b[MT][8];
"""
_CU_part_11 = """#pragma unroll
          for (int n = 0; n < MT; ++n) {
            if constexpr (NOX) {
"""
_CU_NOMMA = """#pragma unroll
              for (int q = 0; q < 4; ++q) {
                if constexpr (NOMMA) {
"""
_CU_dd_cap2_b_cpssm_smem_optin = """static int dd_cap2_b_cpssm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

"""
_CU_part_12 = """template <int MT, int WR, int WK, int KU, int CP, int XS, int CN, int CK, int XV>
"""
_CU_DIAG_2 = """template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT>
"""
_CU_DIAG_3 = """template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int XM, int TG, int DEC>
"""
_CU_PIPE = """template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int DIRECT,int WB,int XPOL>
"""
_CU_ldw_3 = "".join([
    """__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
""",
    _CU_c12_dec.replace('hl', 'lh').replace("""T;
  const uint32_t""", 'T,').replace('c12_dec', 'dec'),
    _CU_mma16816_2.replace('mma16816', 'mma'),
    """__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

""",
])
_CU_MINB = """template <int TPC, int KS, int TPW, int DEP, int ESC, int MINB>
"""
_CU_wp = """#pragma unroll
    for (int b = 0; b < NB; ++b) xb[b] = g < m ? ldx(xp + 32 * b) : make_uint4(0u, 0u, 0u, 0u);
  }
  const uint8_t* wp = W + (size_t)(blockIdx.x * NW + warp) * (N * 1536) + lane * 16;
  uint4 w[N][3];
#pragma unroll
  for (int n = 0; n < DEP; ++n)
"""
_CU_part_13 = """#pragma unroll
  for (int i = 0; i < TPW; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
"""
_CU_b_5 = """#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = 4 * u + j, b = s >> 1;
      const uint4 a = dec(L0[j], L1[j], Cw[j], T);
      mma(acc[i], a, (s & 1) ? xb[b].z : xb[b].x, (s & 1) ? xb[b].w : xb[b].y);
    }
  }
#pragma unroll
  for (int i = 0; i < TPW; ++i) red[tg * TPW + i][ks][lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  __syncthreads();
  if (warp < TPC) {
    float4 v = red[warp][0][lane];
#pragma unroll
    for (int s = 1; s < KS; ++s) {
      const float4 u4 = red[warp][s][lane];
      v.x += u4.x; v.y += u4.y; v.z += u4.z; v.w += u4.w;
    }
    const int ra = 16 * warp + g, rb = ra + 8, t0 = 2 * t, t1 = t0 + 1;
    if constexpr (ESC != 0) {
      if (t0 < m) { v.x += ecorr[t0][ra]; v.z += ecorr[t0][rb]; }
      if (t1 < m) { v.y += ecorr[t1][ra]; v.w += ecorr[t1][rb]; }
    }
    const size_t R = (size_t)blockIdx.x * RPC;
    if (t0 < m) {
      out[(size_t)t0 * 8192 + R + ra] = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
      out[(size_t)t0 * 8192 + R + rb] = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
    }
    if (t1 < m) {
      out[(size_t)t1 * 8192 + R + ra] = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
      out[(size_t)t1 * 8192 + R + rb] = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
    }
  }
}

"""
_CU_MINB_2 = """template <int TPC, int KS, int TPW, int DEP, int ESC, int MINB, int G>
"""
_CU_b_6 = """b[n][0] = z0.x; b[n][1] = z0.y; b[n][2] = z0.z; b[n][3] = z0.w;
b[n][4] = z1.x; b[n][5] = z1.y; b[n][6] = z1.z; b[n][7] = z1.w;
}
"""
_CU_store = """if (tok < m) store(out + (size_t)tok * N + row, vv[c]);
}
};
"""
_CU_st_async4 = """if (rank == (uint32_t)dst_rank) *dst = v;
else st_async4(mapa(smem_u32(dst), dst_rank), v, mapa(bar, dst_rank));
}
"""
_CU_make_float4 = """const float4 v = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
"""
_CU_DIAG_4 = """template <int DIAG, int EG, int EI>
__global__ void __launch_bounds__(256, 1)
"""
_CU_wg_commit_2 = """#pragma unroll
    for (int kk = 0; kk < 4; kk++) wgmma<72>(acck, da + ((kk * 32) >> 4), dk + ((kk * 32) >> 4));
    wg_commit();
    wg_wait<1>();
    mbar_arrive_if(bars + (a.stages + pst) * 8, lane == 0);
    pst = st;
    if (++st == a.stages) { st = 0; ph ^= 1; }
    if constexpr (DIAG == 0 && EG == 2) {
      if (i == 0) {
"""
_CU_f32_4 = "".join([
    _CU_f32_3.replace("""0) {
""", """0) {
        float4* dst = a.ws + ((size_t)pid * 2 + (kh ^ 1)) * HV;
""").replace('= 1)', '= 4 || EG == 5))').replace('& EG', '& (EG').replace('[12', '[4').replace("""__syncwarp();
        mbar_arrive_if(rxbar + 16, lane == 0""", 'asm volatile("bar.arrive 3, 160;" ::: "memory"'),
    """#pragma unroll
        for (int q = 0; q < 9; q++) st_gl_v4f(dst + q * 128 + ci, accs[4 * q], accs[4 * q + 1], accs[4 * q + 2], accs[4 * q + 3]);
        __syncwarp();
        mbar_arrive_if(rxbar + 16, lane == 0);
        if (dbg != nullptr && ci == 0) dbg[4] = gtime();
      }
    }
    if constexpr (DIAG == 0 && EG == 0) {
      if (i == 0) {
        float4* dst = a.ws + ((size_t)pid * 2 + (kh ^ 1)) * HV;
#pragma unroll
        for (int q = 0; q < 9; q++) st_gl_v4f(dst + q * 128 + ci, accs[4 * q], accs[4 * q + 1], accs[4 * q + 2], accs[4 * q + 3]);
        if (dbg != nullptr && ci == 0) dbg[4] = gtime();
      }
      if (i == FD || (FD >= NS && i == NS - 1)) {
        __syncwarp();
        if (lane == 0) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); red_add_gpu(a.flags + pid * 2 + (kh ^ 1), 1u); }
        if (dbg != nullptr && ci == 0) dbg[5] = gtime();
      }
    }
  }
  wg_wait<0>();
  if (dbg != nullptr && ci == 0) { dbg[10] = clk64(); dbg[11] = gtime(); }
  if constexpr (DIAG == 0) {
    mbar_wait(rxbar, 0);
    add_rx_smem<36, 9, 0>(acck, rxs, ci);
    if (dbg != nullptr && ci == 0) dbg[7] = gtime();
  }
  named_sync(2, 128);
  store_part<36, 0, 9>(acck, rxs, &tmo, a.out, a.N, a.m, tok0, col0 + kh * 72, ci, lane, 2);
  if (dbg != nullptr && ci == 0) dbg[8] = gtime();
#endif
}

""",
])
_CU_CUDART_VERSION_2 = _CU_CUDART_VERSION.replace("""

""", """


""")
_CU_DIAG_5 = """template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int DEC, int LF, int OP>
"""
_CU_v18s_never = """__device__ __noinline__ void v18s_never(void* p) { asm volatile("trap;"); }

"""
_CU_Sm3Fmt = """template <int FMT> struct Sm3Fmt;
template <> struct Sm3Fmt<0> { static constexpr int NL = 4, NA = 1; };
template <> struct Sm3Fmt<1> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<2> { static constexpr int NL = 8, NA = 2; };
"""
_CU_A_5 = """#pragma unroll
    for (int l = 0; l < Sm3Fmt<FMT>::NL; ++l) {
      A[4 * l + 0] = (uint32_t)w[l].x;
      A[4 * l + 1] = (uint32_t)w[l].y;
      A[4 * l + 2] = (uint32_t)w[l].z;
      A[4 * l + 3] = (uint32_t)w[l].w;
    }
  } else {
"""
_CU_DIAG_6 = """template <int FMT, int MT, int RT, int ST, int RED, int DIAG, int NTMAX, int CM, int CN, int CK, int CWR, int CWK, int CKU, int CS, int OPT, int XV>
"""
_CU_min_8 = _CU_min_10
_CU_min_9 = "".join([
    _CU_min_3.replace('r12mdc_sm', 'v18s').replace('uint32_t A[RT][NA * 16]', """if constexpr (XV & 8) {
            asm volatile("cp.async.wait_group %0;" :: "n"(R9CP - 1) : "memory")""").replace("""0x3f803f80u;
            }""", """0x3f803f80u;
            } else if constexpr (XV & 2) {
            }"""),
    """#pragma unroll
            for (int j = 0; j < RT; ++j)
""",
])
_CU_A_6 = "".join([
    _CU_A.replace('dd_cap2_b_cpssm', 'v18s').replace('8)', '8').replace('CP > 0 && !(', ''),
    _CU_fold_3.replace('smtrace', 'v18s'),
])
_CU_part_14 = _CU_part_4.replace('r12mdc_sm', 'v18s')
_CU_tn_5 = _CU_tn_2.replace('r12mdc_sm', 'v18s')
_CU_part_15 = "".join([
    _CU_part_5.replace('r12mdc_sm', 'v18s'),
    """static int v18s_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

""",
])
# ---- end R-CUDA templates
_ZBR_R14F_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define R12QKA_D_GVOP __device__ __forceinline__
namespace gv {

""",
    _CU_never,
    _CU_pf_l2,
    _CU_dec8f,
    _CU_sched_st,
    """__host__ __device__ constexpr int sched_mb(int sc) { return sc == 0 ? 1 : sc == 2 ? 4 : 2; }


R12QKA_GV_D uint32_t ldw32(const uint32_t* p) { uint32_t v; asm volatile("ld.global.nc.L1::no_allocate.u32 %0,[%1];":"=r"(v):"l"(p)); return v; }
template<bool C11> R12QKA_GV_D int4 loadplane(const int4* q,int p,int lane) {
 if constexpr (!C11) return ldw(q+p*32);
 if (p<2) return ldw(q+p*32);
 const uint32_t* c=reinterpret_cast<const uint32_t*>(q-lane+64)+lane;
 return make_int4(ldw32(c),ldw32(c+32),ldw32(c+64),0);
}
R12QKA_GV_D uint32_t spread3(uint32_t c) {
 return (c&7u) | ((c&0x38u)<<1) | ((c&0x1c0u)<<2) | ((c&0xe00u)<<3);
}
R12QKA_GV_D void dec11f(uint32_t L0,uint32_t L1,uint32_t C,uint32_t T0,float (&f)[8]) {
 uint32_t t0=T0+0x03020100u, t1=t0|0x80808080u;
 uint32_t lo=prmt(t0,t1,spread3(C)),hi=prmt(t0,t1,spread3(C>>12));
 uint32_t p0=prmt(L0,lo,0x5140),p1=prmt(L0,lo,0x7362),p2=prmt(L1,hi,0x5140),p3=prmt(L1,hi,0x7362);
 f[0]=__uint_as_float(p0<<16); f[1]=__uint_as_float(p0&0xffff0000u);
 f[2]=__uint_as_float(p1<<16); f[3]=__uint_as_float(p1&0xffff0000u);
 f[4]=__uint_as_float(p2<<16); f[5]=__uint_as_float(p2&0xffff0000u);
 f[6]=__uint_as_float(p3<<16); f[7]=__uint_as_float(p3&0xffff0000u);
}

template <int SC, int NW, int KU, int D, int NA, int XS, int DB, int XO, int XF, int EPF, bool C11, bool PF>
""",
    _CU_gvk,
    _CU_sched_st_2,
    _CU_x4,
    _CU_part_6,
    _CU_cur,
    """#pragma unroll
        for (int p = 0; p < 3; ++p)
          w[nx][b][p] = loadplane<C11>(wq + dep + (size_t)(sched_st(SC, bt + D) + b) * ustride, p, lane);
    }
""",
    _CU_sched_st_3,
    _CU_f,
    """#pragma unroll
  for (int i = 1; i < NA; ++i) acc[0] += acc[i];
  float accs = acc[0];
  if constexpr (!C11 && EPF) {
    if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane);
  }
  if constexpr (C11) {
    const uint32_t* ep = reinterpret_cast<const uint32_t*>(esc);
    const uint32_t a = __ldg(ep+row), z = __ldg(ep+row+1);
    ep += N+1;
    for (uint32_t i=a+lane;i<z;i+=32) {
      const uint32_t e=__ldg(ep+i), k=e&8191u, bits=e>>13;
      const uint32_t wrong=(bits&0x80ffu)|((T0&127u)<<8);
      const float xv=ldsf((uint32_t)__cvta_generic_to_shared(xs)+k*4);
      accs=fmaf(__uint_as_float(bits<<16),xv,accs);
      accs=fmaf(-__uint_as_float(wrong<<16),xv,accs);
    }
  } else {
  if (e.x != 0xffffffffu) {
    const float xv = ldsf((uint32_t)__cvta_generic_to_shared(xs) + e.x * 4u);
    accs = fmaf(__uint_as_float(e.y << 16), xv, accs);
    accs = fmaf(-__uint_as_float(e.z << 16), xv, accs);
  }
  }
""",
    _CU_accs_2,
    """template <int SC, int NW, int D, int NA, int XS = 0, int DB = 0, int XO = 0, int XF = 0, int EPF = 0, bool C11 = false, bool PF = false>
""",
    _CU_launch,
    """namespace gv {
template<int D,int NA>
__global__ __launch_bounds__(512,1) void pairk(const int4* __restrict__ wp,const __nv_bfloat16* __restrict__ x,__nv_bfloat16* __restrict__ out,const uint4* __restrict__ esc,int ecap,uint32_t T0) {
 extern __shared__ __align__(16) float xs[];
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5,row0=(blockIdx.x*16+warp)*2;
 constexpr int N=4096,KU=8;
 uint32_t zero=T0>>31;
 int4 w[D+1][2][3];
 #pragma unroll
 for(int u=0;u<D;++u)
 #pragma unroll
 for(int r=0;r<2;++r)
 #pragma unroll
 for(int p=0;p<3;++p)w[u][r][p]=ldw(wp+((size_t)u*N+row0+r)*96+p*32+lane);
 const uint4* xp=reinterpret_cast<const uint4*>(x);
 uint4 xx0=__ldg(xp+tid),xx1=__ldg(xp+tid+512);
 #pragma unroll
 for(int j=0;j<2;++j){
  uint4 v=j?xx1:xx0;int c=tid+j*512;
  reinterpret_cast<float4*>(xs)[2*c]=make_float4(__uint_as_float(v.x<<16),__uint_as_float(v.x&0xffff0000u),__uint_as_float(v.y<<16),__uint_as_float(v.y&0xffff0000u));
  reinterpret_cast<float4*>(xs)[2*c+1]=make_float4(__uint_as_float(v.z<<16),__uint_as_float(v.z&0xffff0000u),__uint_as_float(v.w<<16),__uint_as_float(v.w&0xffff0000u));
 }
 __syncthreads();order_point(T0,out);
 uint4 e[2];
 #pragma unroll
 for(int r=0;r<2;++r){e[r]=make_uint4(0xffffffffu,0,0,0);if(lane<ecap)e[r]=__ldg(esc+(size_t)(row0+r)*ecap+lane);}
 uint32_t xb=(uint32_t)__cvta_generic_to_shared(xs)+lane*16;
 float acc[2][NA];
 #pragma unroll
 for(int r=0;r<2;++r)
 #pragma unroll
 for(int j=0;j<NA;++j)acc[r][j]=0;
 #pragma unroll
 for(int u=0;u<KU;++u){
  constexpr int MOD=D+1;int cur=u%MOD;
  if(u+D<KU){
   size_t dep=(uint32_t)w[cur][0][0].x&zero;
   #pragma unroll
   for(int r=0;r<2;++r)
   #pragma unroll
   for(int p=0;p<3;++p)w[(u+D)%MOD][r][p]=ldw(wp+dep+((size_t)(u+D)*N+row0+r)*96+p*32+lane);
  }
  #pragma unroll
  for(int g=0;g<4;++g){
   const float4 a=lds4(xb+u*4096+g*1024),b=lds4(xb+u*4096+g*1024+512);
   #pragma unroll
   for(int r=0;r<2;++r){
    const uint32_t* l0=reinterpret_cast<const uint32_t*>(&w[cur][r][0]);
    const uint32_t* l1=reinterpret_cast<const uint32_t*>(&w[cur][r][1]);
    const uint32_t* c=reinterpret_cast<const uint32_t*>(&w[cur][r][2]);
    float f[8];dec8f(l0[g],l1[g],c[g],T0,f);
    acc[r][0%NA]=fmaf(f[0],a.x,acc[r][0%NA]);acc[r][1%NA]=fmaf(f[1],a.y,acc[r][1%NA]);
    acc[r][2%NA]=fmaf(f[2],a.z,acc[r][2%NA]);acc[r][3%NA]=fmaf(f[3],a.w,acc[r][3%NA]);
    acc[r][4%NA]=fmaf(f[4],b.x,acc[r][4%NA]);acc[r][5%NA]=fmaf(f[5],b.y,acc[r][5%NA]);
    acc[r][6%NA]=fmaf(f[6],b.z,acc[r][6%NA]);acc[r][7%NA]=fmaf(f[7],b.w,acc[r][7%NA]);
   }
  }
 }
 #pragma unroll
 for(int r=0;r<2;++r){
  float z=acc[r][0];
  #pragma unroll
  for(int j=1;j<NA;++j)z+=acc[r][j];
  if(e[r].x!=0xffffffffu){float xv=ldsf((uint32_t)__cvta_generic_to_shared(xs)+e[r].x*4);z=fmaf(__uint_as_float(e[r].y<<16),xv,z);z=fmaf(-__uint_as_float(e[r].z<<16),xv,z);}
  #pragma unroll
  for(int i=16;i>0;i>>=1)z+=__shfl_xor_sync(0xffffffffu,z,i);
  if(lane==0)out[row0+r]=__float2bfloat16_rn(z);
 }
}
template<int D,int NA>int pairlaunch(const int4* w,const __nv_bfloat16* x,__nv_bfloat16* o,const uint4* e,int ec,uint32_t t,cudaStream_t st){
 pairk<D,NA><<<128,512,32768,st>>>(w,x,o,e,ec,t);
 return cudaGetLastError()==cudaSuccess?0:4;
}
}
void r14fresh_run(int64_t v,torch::Tensor W,torch::Tensor x,torch::Tensor out,std::vector<int64_t> p){
 const auto* base=W.data_ptr<uint8_t>();
 const auto* wp=reinterpret_cast<const int4*>(base);
 const auto* ep=reinterpret_cast<const uint4*>(base+p[0]);
 const auto* xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
 auto* op=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 auto st=at::cuda::getCurrentCUDAStream();
 int rc=-1; int n=out.size(1);
 if(n==2304){
 if(v==0)rc=gv::launch<1,18,1,2,1,1>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==1)rc=gv::launch<1,18,1,2,1,1,0,0,0,true>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==3)rc=gv::launch<1,18,1,4,1,1,0,0,0,true,true>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==2)rc=gv::launch<1,18,1,4,1,1,0,0,0,true>(wp,xp,op,ep,p[1],p[2],st,n);
 } else if(n==4096){
 if(v==10)rc=gv::pairlaunch<1,2>(wp,xp,op,ep,p[1],p[2],st);
 if(v==11)rc=gv::pairlaunch<2,2>(wp,xp,op,ep,p[1],p[2],st);
 if(v==12)rc=gv::pairlaunch<2,4>(wp,xp,op,ep,p[1],p[2],st);
 if(v==4)rc=gv::launch<1,32,1,2>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==0)rc=gv::launch<1,32,1,2,1,1>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==1)rc=gv::launch<1,32,1,2,1,1,0,0,0,true>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==3)rc=gv::launch<1,32,1,4,1,1,0,0,0,true,true>(wp,xp,op,ep,p[1],p[2],st,n);
 if(v==2)rc=gv::launch<1,32,1,4,1,1,0,0,0,true>(wp,xp,op,ep,p[1],p[2],st,n);
 }
 TORCH_CHECK(rc==0,"fresh launch failure ",rc);
}
""",
])
"""Dense projections for Muse Spark Open on H200.

- m <= 64, big layers (qkv_gate, pooler, unpooler): LOSSLESS 12-bit weights (raw low byte + 4-bit sign/exponent-pair
  code into a per-matrix table, escapes added exactly from per-warp sparse lists), decoded in registers with byte
  permutes straight into wgmma RS A fragments, decode and wgmma interleaved per 64-k block, streamed by 1-D TMA bulk
  copies (25% fewer HBM bytes, bit-exact weights), split-K over a thread-block cluster with st.async DSMEM pushes.
- m <= 8 fallback: the same 12-bit format in an mma.sync GEMV.
- m <= 32 otherwise: swap-AB mma.sync GEMV, weights repacked into MMA-fragment order, TMA bulk ring, x staged once per
  CTA, thread-block-cluster split-K with a DSMEM reduce-scatter (st.async).
- Router: FP32 weights as an exact BF16 hi + lo pair in one MMA stream (x reused) with FP32 accumulation.
- Router m <= 32 (m 17..32: x by 2-D TMA), unpooler 1024-row slice (m <= 8), o (m <= 8, 12-bit lossless weights):
  latency-bound small GEMV. Router m 129..256: hi/lo wgmma split-K over 128 non-cluster CTAs, red.add into the output. The x slice is requested
  first, then one thread issues every weight TMA of the CTA at kernel entry (the CTA's whole slice stays resident in
  smem, one mbarrier per chunk), cluster split-K with a relaxed cluster arrive and a one-step DSMEM reduce-scatter.
- m = 16..128 big layers: swap-AB wgmma streaming GEMM (weights pre-swizzled for 128-byte swizzle, TMA), cluster split-K.
- Everything else: cuBLAS as SGLang.
"""
import hashlib
import os
from typing import TypedDict
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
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
CUDA_SRC = "".join([
    """
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc2 {

""",
    _CU_smem_u32,
    """__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
""",
    _CU_mbar_wait,
    _CU_mbar_wait.replace('parity.', 'parity.acquire.cluster.').replace('mbar_wait', 'mbar_wait_cluster'),
    """__device__ __forceinline__ void tma_load_1d(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void named_bar_sync(int id, int nthreads) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthreads) : "memory");
}
""",
    _CU_cluster_rank,
    _CU_mapa,
    _CU_st_async_f32,
    _CU_mma16816,
    """template <int NB, int G, int WK, int KC, bool ROUTER>
struct Cfg {
  static constexpr int NWC = G * WK;
  static constexpr int NTH = NWC * 32;
  static constexpr int THREADS = NTH + 32;
  static constexpr int KCW = KC / WK;
  static constexpr int CHUNK_BYTES = G * KC * 512;
  static constexpr int CHUNK_U4 = CHUNK_BYTES / 16;
  static constexpr int ROWS = G * 16;
  static constexpr int RS = ROWS + 4;
  static constexpr int TOK = NB * 8;
  static constexpr int XREGS = ROUTER ? KCW : 2 * KCW;
  static constexpr int XV4 = XREGS / 4;
  static constexpr int XU = ROUTER ? KC : 2 * KC;
  static_assert(XREGS % 4 == 0, "x run must be whole 16-byte loads");
};

__device__ __forceinline__ uint64_t gtime() {
  uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}

struct Args {
  const uint4* Wp; const __nv_bfloat16* x; void* out; unsigned long long* dbg;
  int m, N, Kx, CPG, S, RB, RBmax, RSU, stages, xgroups;
  int xs_off, red_off, recv_off, bar_off;
};

template <int NB, int G, int WK, int KC, bool ROUTER>
__global__ void __launch_bounds__(Cfg<NB, G, WK, KC, ROUTER>::THREADS, 1) gemv2(const Args a) {
  using C = Cfg<NB, G, WK, KC, ROUTER>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint4* ring = reinterpret_cast<uint4*>(smem);
  uint4* xs = reinterpret_cast<uint4*>(smem + a.xs_off);
  float* red = reinterpret_cast<float*>(smem + a.red_off);
  float* recv = reinterpret_cast<float*>(smem + a.recv_off);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + a.bar_off);
  uint64_t* empty = full + a.stages;
  uint64_t* rfull = empty + a.stages;

  const int S = a.S, STG = a.stages;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int s = S > 1 ? (int)cluster_rank() : 0;
  const int cl = blockIdx.x / S, ncl = gridDim.x / S;
  const int m_eff = a.m < C::TOK ? a.m : C::TOK;
  const int CPC = a.CPG / S;
  const int nrb = (a.RB - cl + ncl - 1) / ncl;
  const int nchunks = nrb * CPC;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)blockIdx.x * 8 : nullptr;
  if (dbg && threadIdx.x == 0) dbg[0] = gtime();

  if (warp == C::NWC) {
    if (lane == 0) {
      for (int i = 0; i < STG; ++i) { mbar_init(&full[i], 1); mbar_init(&empty[i], C::NWC); }
      for (int i = 0; i < a.RBmax; ++i) mbar_init(&rfull[i], 1);
      if (S > 1) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      else asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncwarp();
    asm volatile("bar.arrive 2, %0;" :: "r"(C::THREADS) : "memory");
    if (S > 1) cluster_arrive();
    if (lane == 0) {
      int st = 0; uint32_t ph = 0;
      for (int i = 0; i < nchunks; ++i) {
        const int rbl = i / CPC, lc = i - rbl * CPC;
        const long long chunk = (long long)(cl + rbl * ncl) * a.CPG + s * CPC + lc;
        if (i >= STG) mbar_wait(&empty[st], ph ^ 1);
        mbar_expect_tx(&full[st], C::CHUNK_BYTES);
        tma_load_1d(ring + (size_t)st * C::CHUNK_U4, a.Wp + chunk * C::CHUNK_U4, C::CHUNK_BYTES, &full[st]);
        if (dbg && i == 0) dbg[1] = gtime();
        if (++st == STG) { st = 0; ph ^= 1; }
      }
    }
    return;
  }

  const int kx0 = s * CPC * (ROUTER ? 8 * KC : 16 * KC);
  const int ngx = a.xgroups < CPC ? a.xgroups : CPC;
  const int cpgx = (CPC + ngx - 1) / ngx;
  for (int gi = 0; gi * cpgx < CPC; ++gi) {
    const int u0 = gi * cpgx * C::XU;
    const int nu = ((gi + 1) * cpgx < CPC ? cpgx : CPC - gi * cpgx) * C::XU;
    for (int u = threadIdx.x; u < m_eff * nu; u += C::NTH) {
      const int tok = u / nu, p = u0 + (u - tok * nu);
      cp_async16(xs + tok * a.RSU + p, a.x + (size_t)tok * a.Kx + kx0 + p * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  const int ngx_eff = (CPC + cpgx - 1) / cpgx;
  if (ngx_eff == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
  named_bar_sync(2, C::THREADS);
  if (S > 1) { cluster_arrive(); cluster_wait(); }
  if (dbg && threadIdx.x == 0) dbg[2] = gtime();

  const int j = warp / WK, kq = warp % WK;
  const int g = lane >> 2, t = lane & 3;
  const int v0 = ROUTER ? kq * (C::KCW / 4) : kq * (C::KCW / 2);
  bool ok[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) ok[b] = (8 * b + g) < m_eff;

  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; ++b) { acc[b][0] = 0.f; acc[b][1] = 0.f; acc[b][2] = 0.f; acc[b][3] = 0.f; }

  int st = 0; uint32_t ph = 0;
  for (int rbl = 0; rbl < nrb; ++rbl) {
    for (int lc = 0; lc < CPC; ++lc) {
      if (ngx_eff > 1 && rbl == 0 && lc % cpgx == 0) {
        const int left = ngx_eff - 1 - lc / cpgx;
        if (left >= 3) asm volatile("cp.async.wait_group 3;" ::: "memory");
        else if (left == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
        else if (left == 1) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        named_bar_sync(1, C::NTH);
      }
      mbar_wait(&full[st], ph);
      if (dbg && threadIdx.x == 0 && rbl == 0 && lc == 0) dbg[3] = gtime();
      const uint4* ap = ring + (size_t)st * C::CHUNK_U4 + (j * KC + kq * C::KCW) * 32 + lane;
      const uint4* xp = xs + g * a.RSU + lc * C::XU + 4 * v0 + t;
      uint32_t xb[NB][C::XREGS];
#pragma unroll
      for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int v = 0; v < C::XV4; ++v) {
          uint4 q = make_uint4(0u, 0u, 0u, 0u);
          if (ok[b]) q = xp[b * 8 * a.RSU + 4 * v];
          xb[b][4 * v + 0] = q.x; xb[b][4 * v + 1] = q.y; xb[b][4 * v + 2] = q.z; xb[b][4 * v + 3] = q.w;
        }
      }
""",
    _CU_w_3,
    """#pragma unroll
        for (int b = 0; b < NB; ++b) {
          if (ROUTER) mma16816(acc[b], w, xb[b][kk], xb[b][kk]);
          else mma16816(acc[b], w, xb[b][2 * kk], xb[b][2 * kk + 1]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[st]);
      if (++st == STG) { st = 0; ph ^= 1; }
    }

    if (dbg && threadIdx.x == 0 && rbl == nrb - 1) dbg[4] = gtime();
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int tok = 8 * b + 2 * t + (v & 1);
        const int row = j * 16 + g + 8 * (v >> 1);
        red[(kq * C::TOK + tok) * C::RS + row] = acc[b][v];
      }
      acc[b][0] = 0.f; acc[b][1] = 0.f; acc[b][2] = 0.f; acc[b][3] = 0.f;
    }
    named_bar_sync(1, C::NTH);
    const int rb = cl + rbl * ncl;
    const int row0 = rb * C::ROWS;
    if (S == 1) {
      for (int idx = threadIdx.x; idx < m_eff * C::ROWS; idx += C::NTH) {
        const int tok = idx / C::ROWS, r = idx - tok * C::ROWS;
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < WK; ++q) sum += red[(q * C::TOK + tok) * C::RS + r];
        if (ROUTER) reinterpret_cast<float*>(a.out)[(size_t)tok * a.N + row0 + r] = sum;
        else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)tok * a.N + row0 + r] = __float2bfloat16_rn(sum);
      }
    } else {
      const int RPS = C::ROWS / S;
      float* rbase = recv + (size_t)rbl * C::TOK * C::ROWS;
      const uint32_t rbar_local = smem_u32(&rfull[rbl]);
      for (int idx = threadIdx.x; idx < m_eff * C::ROWS; idx += C::NTH) {
        const int tok = idx / C::ROWS, r = idx - tok * C::ROWS;
        const int d = r / RPS;
        if (d == s) continue;
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < WK; ++q) sum += red[(q * C::TOK + tok) * C::RS + r];
        const uint32_t laddr = smem_u32(rbase + ((size_t)s * C::TOK + tok) * RPS + (r - d * RPS));
        st_async_f32(mapa(laddr, d), sum, mapa(rbar_local, d));
      }
      if (threadIdx.x == 0) mbar_expect_tx(&rfull[rbl], (uint32_t)((S - 1) * m_eff * RPS * 4));
      if (dbg && threadIdx.x == 0 && rbl == nrb - 1) dbg[5] = gtime();
      mbar_wait_cluster(&rfull[rbl], 0);
      if (dbg && threadIdx.x == 0 && rbl == nrb - 1) dbg[6] = gtime();
      for (int idx = threadIdx.x; idx < m_eff * RPS; idx += C::NTH) {
        const int tok = idx / RPS, rr = idx - tok * RPS;
        const int r = s * RPS + rr;
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < WK; ++q) sum += red[(q * C::TOK + tok) * C::RS + r];
        for (int q = 0; q < S; ++q)
          if (q != s) sum += rbase[((size_t)q * C::TOK + tok) * RPS + rr];
        if (ROUTER) reinterpret_cast<float*>(a.out)[(size_t)tok * a.N + row0 + r] = sum;
        else reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)tok * a.N + row0 + r] = __float2bfloat16_rn(sum);
      }
    }
    named_bar_sync(1, C::NTH);
  }
  if (dbg && threadIdx.x == 0) dbg[7] = gtime();
}

template <int NB, int G, int WK, int KC, bool ROUTER>
int launch(const void* Wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
  using C = Cfg<NB, G, WK, KC, ROUTER>;
  auto kern = gemv2<NB, G, WK, KC, ROUTER>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024);
    if (e != cudaSuccess) return 1000 + (int)e;
    attr = true;
  }
  const int smem = (int)p[13], grid = (int)p[14];
  if (smem > 232448 - 1024) return 999;
  Args a{reinterpret_cast<const uint4*>(Wp), reinterpret_cast<const __nv_bfloat16*>(x), out,
         reinterpret_cast<unsigned long long*>(p[15]), (int)p[0], (int)p[1], (int)p[2], (int)p[3], (int)p[4],
         (int)p[5], (int)p[6], (int)p[7], (int)p[8], (int)p[16] > 1 ? (int)p[16] : 1, (int)p[9], (int)p[10], (int)p[11], (int)p[12]};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(C::THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)p[4]; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, kern, a);
}

template <int NB, int G, int WK, int KC, bool ROUTER>
""",
    _CU_max_clusters,
    """#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okcwg {

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_wait_2,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s,
    _CU_cluster_rank,
    _CU_mapa,
    _CU_st_cl_f32,
    _CU___CUDA_ARCH__,
    _CU_OKCWG_NO_SM90A,
    _CU_wg_wait,
    """#if !OKCWG_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_named_sync_2,
    _CU_fence_reg,
    """#ifndef OKCWG_SETMAXNREG
#define OKCWG_SETMAXNREG 0
#endif
""",
    _CU_reg_dealloc,
    """#if !OKCWG_NO_SM90A
  if constexpr (OKCWG_SETMAXNREG && NWG == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");
#endif
}
""",
    _CU_reg_alloc,
    """#if !OKCWG_NO_SM90A
  if constexpr (OKCWG_SETMAXNREG && NWG == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");
#endif
}
""",
    _CU_desc_sw128,
    _CU_gtime,
    _CU_wgmma_3,
    _wgmma_specs('wgmma', 'OKCWG_NO_SM90A', range(8, 257, 8)),
    """
""",
    _CU_Args,
    """template <int NWG, int BN, int KPS, int NA>
""",
    _CU_Cfg_3,
    _CU_mbar_arrive_if,
    _CU_cluster_arrive_relaxed,
    _CU_cluster_wait_acq,
    _CU_st_cl_v4,
    _CU_ld_sh_u4_2,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_st_async_v4,
    _CU_st_sh_v4f,
    _CU_mbar_wait_cl,
    _CU_gbase_flag,
    _CU_st_gl_v4,
    """__device__ __forceinline__ float4 ld_sh_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}

template <int NWG, int BN, int KPS, int NA>
__global__ void __launch_bounds__(Cfg<NWG, BN, KPS, NA>::THREADS, 1)
wgk(const __grid_constant__ CUtensorMap tmx, const Args a) {
#if OKCWG_NO_SM90A
  asm volatile("trap;");
#else
  using C = Cfg<NWG, BN, KPS, NA>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t sraw = smem_u32(smem_raw);
  const uint32_t base = (sraw + 1023u) & ~1023u;
  const int STG = a.stages;
  const uint32_t bars = base + (uint32_t)(STG * C::SB);
  const int tid = threadIdx.x, lane = tid & 31;
  const int wgi = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int S = a.S;
  const int s = (int)(blockIdx.x % (unsigned)S);
  const int Q = a.Q;
  const int rtbq = blockIdx.x / S;
  const int q = rtbq % Q, rtb = rtbq / Q;
  const int rt = rtb / a.TS, tb = rtb - rt * a.TS;
  const int tok0 = tb * BN;
  const int part = q * S + s, nparts = Q * S;
  const int kb_lo = (part * a.KB) / nparts, kb_hi = ((part + 1) * a.KB) / nparts;
  const int nk = kb_hi - kb_lo;
  const int nst = (nk + KPS - 1) / KPS;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)blockIdx.x * 8 : nullptr;
  if (dbg && tid == 0) dbg[0] = gtime();

  const uint32_t rbar = bars + (uint32_t)(16 * STG);
  const uint32_t rrecv = bars + (uint32_t)(16 * STG + 64);
  if (tid == 0) {
    for (int i = 0; i < STG; ++i) {
      mbar_init(bars + 8 * i, 1);
      mbar_init(bars + 8 * (STG + i), C::NW);
    }
    if (NA == 2 && S > 1) mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid == 32) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  __syncthreads();
  if (NA == 2 && S > 1) cluster_arrive_relaxed();

  if (wgi == 0) {
    reg_dealloc<NWG>();
    if (tid == 0) {
      const uint64_t pw = pol_first(), px = pol_last();
      const uint8_t* wsrc = a.Wp + (size_t)rt * NWG * a.KB * C::ATILE;
      int st = 0; uint32_t ph = 0;
      for (int i = 0; i < nst; ++i) {
        const int kb = kb_lo + i * KPS;
        const int nkb = min(KPS, kb_hi - kb);
        mbar_wait(bars + 8 * (STG + st), ph ^ 1);
        const uint32_t fb = bars + 8 * st;
        mbar_expect_tx(fb, (uint32_t)(nkb * (NWG * C::ATILE + C::BTILE)));
        const uint32_t sd = base + (uint32_t)(st * C::SB);
#pragma unroll
        for (int w = 0; w < NWG; ++w)
          bulk_g2s(sd + w * KPS * C::ATILE, wsrc + ((size_t)w * a.KB + kb) * C::ATILE, (uint32_t)(nkb * C::ATILE), fb, pw);
        for (int j = 0; j < nkb; ++j)
          tma2d(sd + NWG * KPS * C::ATILE + j * C::BTILE, &tmx, (kb + j) * 64, tok0, fb, px);
        if (++st == STG) { st = 0; ph ^= 1; }
      }
    }
    if (S > 1) {
      __syncwarp();
      if constexpr (NA == 2) {
        cluster_wait_acq();
      } else {
        cluster_arrive_relaxed(); cluster_wait_acq();
        cluster_arrive_rel(); cluster_wait_acq();
      }
    }
    return;
  }
  reg_alloc<NWG>();
  const int cw = wgi - 1;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
  {
    int st = 0; uint32_t ph = 0, pst = 0;
    for (int i = 0; i < nst; ++i) {
      const int nkb = min(KPS, nk - i * KPS);
      mbar_wait(bars + 8 * st, ph);
      const uint32_t sd = base + (uint32_t)(st * C::SB);
      const uint64_t da = desc_sw128(sd + cw * KPS * C::ATILE);
      const uint64_t db = desc_sw128(sd + NWG * KPS * C::ATILE);
      wg_fence();
      if (nkb == KPS) {
#pragma unroll
        for (int j = 0; j < KPS; ++j)
""",
    _CU_wgmma,
    """#pragma unroll 1
        for (int j = 0; j < nkb; ++j)
""",
    _CU_wgmma.replace(' else {', """
      wg_commit();
      wg_wait<1>();
      if (i > 0) mbar_arrive_if(bars + 8 * (STG + pst), lane == 0);
      pst = st;
      if (++st == STG) { st = 0; ph ^= 1; }
    }
  }
  wg_wait<0>();"""),
    """#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc[i]);
  if (dbg && tid == 128) dbg[2] = gtime();
  if (dbg && tid == NWG * 128 + 96) dbg[1] = gtime();

  const int wid = (tid >> 5) - 4;
  const int capj = a.capj;
  constexpr int RS = C::BM + 8;
  const int jlo = s * capj, jhi = min((s + 1) * capj, C::NJ);
  const uint32_t stage_out = base + (uint32_t)((S > 1 ? S : 0) * capj * C::NW * 512);
  const uint32_t srow = stage_out + (uint32_t)((((lane & 7) * RS) + 64 * cw + 16 * (wid & 3) + 8 * ((lane >> 3) & 1)) * 2);
  if constexpr (NA == 2) {
    float* outf = reinterpret_cast<float*>(a.out);
    const int g = lane >> 2, t = lane & 3;
    const int row = rt * C::BM + 64 * cw + 16 * (wid & 3) + g;
    if (S == 1) {
#pragma unroll
      for (int j = 0; j < C::NJ; ++j) {
        const int tok = tok0 + 8 * j + 2 * t;
        if (tok < a.m) { outf[(size_t)tok * a.N + row] = acc[4 * j]; outf[(size_t)tok * a.N + row + 8] = acc[4 * j + 2]; }
        if (tok + 1 < a.m) {
          outf[(size_t)(tok + 1) * a.N + row] = acc[4 * j + 1]; outf[(size_t)(tok + 1) * a.N + row + 8] = acc[4 * j + 3];
        }
      }
    } else {
      cluster_wait_acq();
      if (dbg && tid == 128) dbg[3] = gtime();
      int d = 0;
      uint32_t rb = mapa(rrecv, 0u), rm = mapa(rbar, 0u);
#pragma unroll
      for (int j = 0; j < C::NJ; ++j) {
        while (j >= (d + 1) * capj) { ++d; rb = mapa(rrecv, (uint32_t)d); rm = mapa(rbar, (uint32_t)d); }
        const uint32_t off = (uint32_t)((((s * capj + (j - d * capj)) * C::NW + wid) * 32 + lane) * 16);
        if (d == s) st_sh_v4f(rrecv + off, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
        else st_async_v4(rb + off, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3], rm);
      }
      const int jn = max(0, jhi - jlo);
      if (tid == 128) mbar_expect_tx(rbar, (uint32_t)((S - 1) * jn * C::NW * 512));
      mbar_wait_cl(rbar, 0);
      named_sync(1, NWG * 128);
      if (dbg && tid == 128) dbg[4] = gtime();
      float4* wsq = a.ws + (size_t)rtb * Q * C::NJ * C::NW * 32;
#pragma unroll 1
      for (int jl = 0; jl < jn; ++jl) {
        float4 v = ld_sh_v4(rrecv + (uint32_t)(((jl * C::NW + wid) * 32 + lane) * 16));
#pragma unroll 1
        for (int src = 1; src < S; ++src) {
          const float4 r = ld_sh_v4(rrecv + (uint32_t)((((src * capj + jl) * C::NW + wid) * 32 + lane) * 16));
          v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        if (Q > 1) {
          wsq[((size_t)q * C::NJ + (jlo + jl)) * C::NW * 32 + wid * 32 + lane] = v;
          continue;
        }
        const int tok = tok0 + 8 * (jlo + jl) + 2 * t;
        if (tok < a.m) { outf[(size_t)tok * a.N + row] = v.x; outf[(size_t)tok * a.N + row + 8] = v.z; }
        if (tok + 1 < a.m) { outf[(size_t)(tok + 1) * a.N + row] = v.y; outf[(size_t)(tok + 1) * a.N + row + 8] = v.w; }
      }
      if (Q > 1 && jn > 0) {
        __threadfence();
        named_sync(1, NWG * 128);
        volatile int* flag = reinterpret_cast<volatile int*>(gbase_flag(smem_raw, base, rbar));
        int* cnt = a.cnt + rtb * S + s;
        if (tid == 128) *flag = (atomicAdd(cnt, 1) == Q - 1);
        named_sync(1, NWG * 128);
        if (dbg && tid == 128) dbg[6] = gtime();
        if (*flag) {
          __threadfence();
#pragma unroll 1
          for (int jl = 0; jl < jn; ++jl) {
            float4 r[16];
#pragma unroll
            for (int qq = 0; qq < 16; ++qq)
              if (qq < Q) r[qq] = __ldcg(wsq + ((size_t)qq * C::NJ + (jlo + jl)) * C::NW * 32 + wid * 32 + lane);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int qq = 0; qq < 16; ++qq)
              if (qq < Q) { v.x += r[qq].x; v.y += r[qq].y; v.z += r[qq].z; v.w += r[qq].w; }
            const int tok = tok0 + 8 * (jlo + jl) + 2 * t;
            if (tok < a.m) { outf[(size_t)tok * a.N + row] = v.x; outf[(size_t)tok * a.N + row + 8] = v.z; }
            if (tok + 1 < a.m) {
              outf[(size_t)(tok + 1) * a.N + row] = v.y; outf[(size_t)(tok + 1) * a.N + row + 8] = v.w;
            }
          }
          if (tid == 128) *cnt = 0;
        }
      }
    }
    if (dbg && tid == 128) dbg[5] = gtime();
    return;
  }
  if (S == 1) {
    named_sync(1, NWG * 128);
    if (dbg && tid == 128) dbg[3] = gtime();
#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
      stmatrix_x2_trans(srow + (uint32_t)(j * 8 * RS * 2), pack_bf16(acc[4 * j], acc[4 * j + 1]),
                        pack_bf16(acc[4 * j + 2], acc[4 * j + 3]));
  } else {
    cluster_arrive_relaxed(); cluster_wait_acq();
    if (dbg && tid == 128) dbg[3] = gtime();
    int d = 0;
    uint32_t rbase = mapa(base, 0u);
#pragma unroll
    for (int j = 0; j < C::NJ; ++j) {
      while (j >= (d + 1) * capj) { ++d; rbase = mapa(base, (uint32_t)d); }
      st_cl_v4(rbase + (uint32_t)((((s * capj + (j - d * capj)) * C::NW + wid) * 32 + lane) * 16),
               acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    cluster_arrive_rel(); cluster_wait_acq();
    if (dbg && tid == 128) dbg[4] = gtime();
#pragma unroll 1
    for (int jl = 0; jl < jhi - jlo; ++jl) {
      float4 v = ld_sh_v4(base + (uint32_t)(((jl * C::NW + wid) * 32 + lane) * 16));
#pragma unroll 1
      for (int src = 1; src < S; ++src) {
        const float4 r = ld_sh_v4(base + (uint32_t)((((src * capj + jl) * C::NW + wid) * 32 + lane) * 16));
        v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
      }
      stmatrix_x2_trans(srow + (uint32_t)(jl * 8 * RS * 2), pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
    }
  }
  if (dbg && tid == 128) dbg[6] = gtime();
  named_sync(1, NWG * 128);
  if (dbg && tid == 128) dbg[7] = gtime();
  {
    constexpr int CH = C::BM / 8;
    const int t0 = 8 * jlo, t1 = min(8 * jhi, a.m - tok0);
    const int items = (t1 - t0) * CH;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)(tok0 + t0) * a.N + (size_t)rt * C::BM;
    constexpr int NT = NWG * 128;
    int it = tid - 128;
    for (; it + 3 * NT < items; it += 4 * NT) {
      uint4 v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int i2 = it + q * NT, tl = i2 / CH, c = i2 - tl * CH;
        v[q] = ld_sh_u4(stage_out + (uint32_t)((tl * RS + c * 8) * 2));
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int i2 = it + q * NT, tl = i2 / CH, c = i2 - tl * CH;
        st_gl_v4(out + (size_t)tl * a.N + c * 8, v[q]);
      }
    }
    for (; it < items; it += NT) {
      const int tl = it / CH, c = it - tl * CH;
      st_gl_v4(out + (size_t)tl * a.N + c * 8, ld_sh_u4(stage_out + (uint32_t)((tl * RS + c * 8) * 2)));
    }
  }
  if (dbg && tid == 128) dbg[5] = gtime();
#endif
}

""",
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int NWG, int BN, int KPS, int NA = 1>
int launch(const void* Wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
  using C = Cfg<NWG, BN, KPS, NA>;
  static EncodeTiledFn enc = get_encode();
  if (!enc) return 900;
  const int m = (int)p[0], N = (int)p[1], K = (int)p[2], S = (int)p[3], stages = (int)p[4], smem = (int)p[5];
  const int grid = (int)p[6];
  const int TS = (int)(p[8] & 0xFFFF);
  const int Q = ((int)((p[8] >> 20) & 0xFF)) > 0 ? (int)((p[8] >> 20) & 0xFF) : 1;
  if (m < 1 || TS < 1 || m > BN * TS || K % 64 || N % C::BM || smem > 232448 || grid != (N / C::BM) * TS * S * Q) return 901;
  const long long wbytes = (long long)(N / 64) * (K / 64) * 8192 * NA;
  float4* ws = reinterpret_cast<float4*>(const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(Wp)) + wbytes);
  int* cnt = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(ws) + (8LL << 20));
  if (Q > 1) {
    if (NA != 2 || S < 2) return 904;
    if ((long long)(N / 64) * TS * Q * C::NJ * C::NW * 512 > (8LL << 20) || (N / 64) * TS * S > 16384 || Q > 16) return 905;
  }
  {
    const long long capj = (C::NJ + S - 1) / S;
    long long need = 1024 + (long long)stages * C::SB + 16LL * stages;
    if (NA == 2 && S > 1) need += (long long)S * capj * C::NW * 512 + 64;
    if (NA == 1) {
      const long long epi = (S > 1 ? S : 0) * capj * C::NW * 512 + capj * 8 * (C::BM + 8) * 2;
      if ((long long)stages * C::SB < epi) return 903;
    }
    if (stages < 2 || smem < need) return 902;
  }
  CUtensorMap tm;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)BN};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return 800 + (int)r;
  auto kern = wgk<NWG, BN, KPS, NA>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 1000 + (int)e;
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return 1100 + (int)e;
    attr = true;
  }
  Args a{reinterpret_cast<const uint8_t*>(Wp), out, reinterpret_cast<unsigned long long*>(p[7]), m, N, K / 64, S,
         stages, (C::NJ + S - 1) / S, TS, Q, ws, cnt};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(C::THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
  cfg.attrs = at; cfg.numAttrs = ((p[8] >> 16) & 1) ? 2 : 1;
  if (S == 1) { cfg.attrs = nullptr; cfg.numAttrs = 0; }
  return (int)cudaLaunchKernelEx(&cfg, kern, tm, a);
}

template <int NWG, int BN, int KPS, int NA = 1>
""",
    _CU_max_clusters.replace("""

}
""", """

}

""").replace(' - 1024', """);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1""").replace('gemv2<NB, G, WK, KC, ROUTER', 'wgk<NWG, BN, KPS, NA').replace('NB, G, WK, KC, ROUTER', 'NWG, BN, KPS, NA'),
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okccw {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCCW_NO_SM90A,
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cl,
    _CU_mbar_arrive_if,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s,
    _CU_mbar_init_p_3,
    _CU_bulk_g2s_p,
    _CU_tma3d_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_OKCCW_STASYNC_B32,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCCW_NO_SM90A_2,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCCW_NO_SM90A_3,
    _CU_wg_wait,
    _CU_OKCCW_NO_SM90A_4,
    _CU_fence_reg,
    _CU_named_sync_2,
    _CU_named_arrive,
    _CU_st_sh_v4_2,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_prmt,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_bf16f,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_st_gl_v4,
    _CU_dec8,
    _CU_dec_block_2,
    """#if OKCCW_HMODE == 8
  const uint4 l0 = make_uint4(ca, ca * 3u, ca ^ t0, ca + t1), l1 = make_uint4(ca * 5u, ca ^ 77u, ca + 9u, t0 ^ ca),
              c = make_uint4(ca * 7u, ca ^ t1, ca + 3u, ca * 11u);
#else
  const uint4 l0 = ld_sh_u4(ca), l1 = ld_sh_u4(ca + 512), c = ld_sh_u4(ca + 1024);
#endif
  A[0] = dec8(l0.x, l0.y, c.x, t0, t1);
  A[1] = dec8(l0.z, l0.w, c.y, t0, t1);
  A[2] = dec8(l1.x, l1.y, c.z, t0, t1);
  A[3] = dec8(l1.z, l1.w, c.w, t0, t1);
}

""",
    _CU_wgmma_rs_,
    _CU_OKCCW_NO_SM90A_5,
    """
""",
    _CU_Args_2,
    """template <int NWG, int BN, int KPS>
""",
    _CU_cwk,
    _CU_mbar_wait_17.replace("""#endif
""", '').replace("""#if OKCCW_WIN
        const float w = (g == (rr & 7)) ? (__uint_as_float(en.y) - __uint_as_float((a.t0 & 0xFFu) << 24)) : 0.f;
#else
""", ''),
    _CU_ld_sh_bf16f_2,
    _CU_ow,
    _CU_ow_2,
    _CU_q,
    _CU_tk,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int NWG, int BN, int KPS>
""",
    _CU_launch_2,
    _CU_OKCCW_X3D,
    """#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

""",
    _CU_SK_ISSUE_PER_WARP,
    """namespace okcsk {

""",
    _CU_smem_u32,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cluster,
    _CU_mapa,
    _CU_st_async_f32,
    _CU_mma16816_3,
    _CU_prmt,
    _CU_gtime_3,
    _CU_bool,
    _CU_Cfg_4,
    _CU_SK_TL_2,
    _CU_bool,
    _CU_skgemv,
    _CU_SK_TL,
    _CU_m_eff,
    _CU_p,
    _CU_cta,
    _CU_tma_load_1d,
    _CU_mbar_expect_tx,
    _CU_ring,
    _CU_SK_TL_3,
    """#pragma unroll
    for (int b = 0; b < NB; ++b) {
""",
    _CU_make_uint4,
    _CU_w_3,
    _CU_mma16816_4,
    """#pragma unroll
  for (int b = 0; b < NB; ++b) {
""",
    _CU_tok,
    _CU_idx,
    _CU_idx_2,
    _CU_idx_4,
    _CU___float2bfloat16_rn,
    _CU_SK_TL_4,
    _CU_bool,
    _CU_launch_3,
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef WR_RED_V4
#define WR_RED_V4 1
#endif
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

""",
    _CU_SK_ISSUE_PER_WARP,
    """namespace okcsu {

""",
    _CU_smem_u32,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cluster,
    _CU_mapa,
    _CU_st_async_f32,
    _CU_mma16816_3,
    _CU_prmt,
    _CU_gtime_3,
    _CU_bool,
    _CU_Cfg_4,
    _CU_SK_TL_2,
    _CU_bool,
    _CU_skgemv,
    _CU_SK_TL,
    _CU_m_eff,
    _CU_p,
    _CU_cta,
    _CU_tma_load_1d,
    _CU_mbar_expect_tx,
    _CU_ring,
    _CU_SK_TL_3,
    """#pragma unroll
    for (int b = 0; b < NB; ++b) {
""",
    _CU_make_uint4,
    _CU_w_3,
    _CU_mma16816_4,
    """#pragma unroll
  for (int b = 0; b < NB; ++b) {
""",
    _CU_tok,
    _CU_idx,
    _CU_idx_2,
    _CU_idx_4,
    _CU___float2bfloat16_rn,
    _CU_SK_TL_4,
    _CU_bool,
    _CU_launch_3,
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>

namespace okcm8 {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCM8_NO_SM90A_4,
    _CU_smem_u32_2,
    _CU_gtime_2,
    _CU_mbar_init_p_3,
    _CU_mbar_arrive_if,
    _CU_mbar_wait_10,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_st_async_v4_2,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCM8_NO_SM90A_5,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCM8_NO_SM90A_6,
    _CU_wg_wait,
    _CU_OKCM8_NO_SM90A_7,
    _CU_fence_reg,
    _CU_reg_dec,
    _CU_named_sync_2,
    _CU_ld_sh_v4_2,
    _CU_st_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_st_gl_v4,
    _CU_st_gl_f4,
    _CU_desc_sw128,
    _CU_prmt,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_dec8_2,
    _CU_dec_block,
    _CU_fix_one,
    _CU_wgmma_rs,
    _CU_wgmma_ss,
    _CU_OKCM8_NO_SM90A_8,
    """
""",
    _CU_Args_3,
    """template <int BN, int SS>
""",
    _CU_Cfg,
    """template <int BN, int SS>
__global__ void __launch_bounds__(384, 1)
""",
    _CU_m8k,
    _CU_OKCM8_NO_SM90A,
    _CU_cta_2,
    _CU_issue,
    _CU_mbar_init_p,
    _CU_mbar_wait_11,
    _CU___ballot_sync,
    _CU_src_2,
    _CU_mbar_wait_3,
    _CU_mbar_wait_4,
    _CU_ld_sh_u4,
    _CU_ld_sh_u4_3,
    _CU_t128,
    _CU_st_async_v4_3,
    _CU_mbar_wait_12,
    _CU_st_sh_v4,
    _CU___threadfence,
    _CU_stmatrix_x2_trans_2,
    _CU_st_gl_v4_2,
    """template <int BN, int SS, int MODE>
__global__ void __launch_bounds__(384, 1)
""",
    _CU_m8k_rs,
    _CU_OKCM8_NO_SM90A_2,
    _CU_cta_2,
    _CU_issue,
    _CU_mbar_init_p_2,
    _CU_mbar_wait_5,
    _CU_fl,
    _CU___ballot_sync,
    _CU_src_2,
    _CU_mbar_wait_3,
    _CU_mbar_wait_4,
    _CU_ld_sh_u4,
    _CU_ld_sh_u4_3,
    _CU_t128,
    _CU_st_async_v4_3,
    _CU_mbar_wait_6,
    _CU_mbar_wait_13,
    _CU_v0,
    _CU_ld_sh_v4_3,
    _CU___threadfence_2,
    _CU_stmatrix_x2_trans_2,
    _CU_st_gl_v4_2,
    """template <int BN, int SS, int MODE>
__global__ void __launch_bounds__(384, 1)
""",
    _CU_m8k_rs5,
    _CU_OKCM8_NO_SM90A_2.replace("""= r;
  """, """= rk;
    if (MODE == 5) { rt = (int)(blockIdx.x >> 2); p = r; }
  """).replace("""r_;
  const""", """r_;
  const int rk = MODE == 4 ? (r & 1) : MODE == 5 ? (int)((blockIdx.x >> 1) & 1u) : r;
  const"""),
    _CU_cta_2,
    _CU_issue,
    _CU_mbar_init_p_4,
    _CU_fl,
    _CU___ballot_sync,
    _CU_src_2,
    _CU_mbar_wait_14,
    _CU_ld_sh_u4_3,
    _CU_t128_2,
    _CU_mbar_wait_13,
    _CU_v0_3,
    _CU_ld_sh_v4,
    _CU_st_async_v4_4,
    _CU___threadfence_2,
    _CU_stmatrix_x2_trans_2,
    _CU_st_gl_v4_2,
    _CU_CUresult_2,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int BN, int SS>
""",
    _CU_launch_4,
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okcrt {

""",
    _CU___CUDA_ARCH__,
    """#define OKCRT_NO_SM90A 1
#else
#define OKCRT_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_try,
    _CU_pol_last,
    _CU_pol_first,
    _CU_bulk_g2s,
    _CU_mapa,
    _CU_cluster_arrive_relaxed_2,
    _CU_cluster_wait_acq,
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    _CU_ld_sh_bf16f,
    _CU_st_sh_v4_2,
    _CU_red_v4,
    """__device__ __forceinline__ void wg_fence() {
#if !OKCRT_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !OKCRT_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !OKCRT_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_sel4,
    _CU_prmt,
    _CU_dec8,
    _CU_dec_block_3,
    _CU_wgmma_ss,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_ss', 'OKCRT_NO_SM90A', range(8, 129, 8)),
    _wgmma_specs('wgmma_rs', 'OKCRT_NO_SM90A', range(16, 129, 16), rs=True),
    """
constexpr int R_KB = 128, R_N = 256;
""",
    _CU_Args_4,
    _CU_Cfg_2,
    _CU_zero_tile,
    _CU_publish,
    """template <int BN, int JH, int P>
""",
    _CU_send_half,
    _CU_PAIR,
    _CU_rtk,
    _CU_OKCRT_NO_SM90A,
    _CU_tile,
    _CU_tma2d,
    _CU_mbar_expect_tx_5,
    _CU_mbar_expect_tx_2,
    _CU_mbar_wait_15,
    _CU___syncwarp,
    _CU_sl,
    _CU_peer,
    _CU_mbar_wait_7,
    _CU_wg_commit,
    _CU_desc_sw128_2,
    _CU_mp,
    _CU_ld_sh_v4_4,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_kept,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_mbar_wait_cl_3,
    _CU_kept_2,
    """#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
""",
    _CU_f32,
    _CU_v0_4,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    _CU_NST,
    _CU_launch_5,
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okcrs {

""",
    _CU___CUDA_ARCH__,
    """#define OKCRS_NO_SM90A 1
#else
#define OKCRS_NO_SM90A 0
#endif
#ifndef OKCRS_MODE
#define OKCRS_MODE 0
#endif
#ifndef OKCRS_ST
#define OKCRS_ST 0
#endif
#ifndef OKCRS_PRO
#define OKCRS_PRO 64
#endif
#ifndef OKCRS_XTMA
#define OKCRS_XTMA 1
#endif
#ifndef OKCRS_XS
#define OKCRS_XS 0
#endif
#ifndef OKCRS_ROT
#define OKCRS_ROT 0
#endif
#ifndef OKCRS_PROF
#define OKCRS_PROF 0
#endif
#ifndef OKCRS_XINS
#define OKCRS_XINS 0
#endif
#ifndef OKCRS_L2H
#define OKCRS_L2H 0
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ long long clk64() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
""",
    _CU_gtime_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    """__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\\nselp.u32 %0, 1, 0, P1;\\n}\\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  if (mbar_try(bar, parity)) return;
  const uint64_t t0 = gtime();
  while (!mbar_try(bar, parity))
    if (gtime() - t0 > 200000000ull) asm volatile("trap;");
}
__device__ __forceinline__ void mbar_wait_nt(uint32_t bar, uint32_t parity) {
  if (mbar_try(bar, parity)) return;
  const uint64_t t0 = gtime();
  while (!mbar_try(bar, parity))
    if (gtime() - t0 > 200000000ull) break;
}
__device__ __forceinline__ bool mbar_try_cl(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\\n"
               "selp.u32 %0, 1, 0, P1;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
  if (mbar_try_cl(bar, parity)) return;
  const uint64_t t0 = gtime();
  while (!mbar_try_cl(bar, parity))
    if (gtime() - t0 > 200000000ull) asm volatile("trap;");
}
""",
    _CU_pol_last,
    _CU_pol_first,
    """__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint64_t pol) {
#if OKCRS_L2H == 1
  (void)pol;
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
#elif OKCRS_L2H == 2
  asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
#elif OKCRS_L2H == 3
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
#else
  (void)pol;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
#endif
}
__device__ __forceinline__ void tma3d(uint32_t dst, const void* tmap, int c0, int c1, int c2, uint32_t bar,
                                      uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4}], [%5], %6;"
      :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16z(uint32_t dst, const void* src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
""",
    _CU_cp_commit,
    """template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
""",
    _CU_prmt,
    _CU_dec8,
    """template<bool FIX> __device__ __forceinline__ uint4 dec8w(uint32_t lo0, uint32_t lo1, uint32_t c, uint32_t pair, uint32_t base) {
  uint32_t cr; asm("shf.r.wrap.b32 %0,%1,%1,4;" : "=r"(cr) : "r"(c));
  uint32_t h0=(c & 0x87878787u)+base, h1=(cr & 0x87878787u)+base;
  if constexpr(FIX) {
    uint32_t m0=(c & 0x07070707u)+0x7f7f7f7fu;
    uint32_t m1=(cr & 0x07070707u)+0x7f7f7f7fu;
    m0=prmt(m0,m0,0xba98u); m1=prmt(m1,m1,0xba98u);
    const uint32_t p=(pair & 127u)*0x01010101u;
    h0=((h0&m0)|(p&~m0))|(c&0x80808080u);
    h1=((h1&m1)|(p&~m1))|(cr&0x80808080u);
  }
  return make_uint4(prmt(lo0,h0,0x5140u),prmt(lo0,h0,0x7362u),prmt(lo1,h1,0x5140u),prmt(lo1,h1,0x7362u));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
""",
    _CU_fence_reg,
    _CU_desc_sw128,
    _CU_wgmma_rs_,
    _wgmma_specs('wgmma_rs_', 'OKCRS_NO_SM90A', range(16, 33, 8), rs=True),
    _CU_named_sync_2,
    _CU_named_arrive,
    _CU_st_sh_v4_2,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    """__device__ __forceinline__ float ld_sh_bf16(uint32_t addr) {
  unsigned short v; asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ void st_gl_v4(void* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ void stsm_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
""",
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_st_async_v4_2.replace("""}
""", """}

"""),
    """struct Args {
  const uint8_t* Wc;
  const __nv_bfloat16* x;
  const uint2* rec;
  const uint2* dent;
  __nv_bfloat16* out;
  unsigned long long* dbg;
  int m, N, K, KB, S, kbh, ewd;
  uint32_t t0, t1, arbase;
  unsigned long long jmap;
  uint32_t ownp;
  int capj;
};

template <int BN, int NWG, int D, int NK>
struct Cfg {
  static constexpr int NJ = BN / 8;
  static constexpr int TILE = BN * 128;
  static constexpr int THREADS = 128 * NWG;
  static constexpr int WWARP = D * 1536;
  static constexpr int XS = OKCRS_XS ? OKCRS_XS : D;
  static constexpr int OFF_W = NWG * XS * TILE;
  static constexpr int OFF_RBUF = OFF_W + 4 * NWG * WWARP;
  static constexpr int OFF_META = OFF_RBUF + 2 * ((NJ + 1) / 2) * 2048;
  static constexpr int SROW = 48;
  static constexpr int NU = NK / NWG;
  static_assert(BN % 8 == 0 && BN >= 16 && BN <= 32 && NWG >= 1 && D >= 2 && D % 2 == 0 && NK % NWG == 0 &&
                NU >= D, "cfg");
  static_assert(4 * BN * SROW <= NWG * XS * TILE, "store staging lives in the consumed x rings");
  static_assert(XS >= D && (XS == D || OKCRS_XTMA), "a deeper x ring needs TMA x");
  static_assert(NJ * 512 <= WWARP, "a warp's merge partial lives in its own consumed weight ring");
};

template <int BN, int NWG, int D, int NK>
__global__ void __launch_bounds__(Cfg<BN, NWG, D, NK>::THREADS, 1)
rsk(const __grid_constant__ CUtensorMap tmx, const Args a) {
#if OKCRS_NO_SM90A
  asm volatile("trap;");
#else
  using C = Cfg<BN, NWG, D, NK>;
  constexpr int NJ = C::NJ;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = warp >> 2, wl = warp & 3, wt = tid & 127;
  uint32_t s_, cl_;
  asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(s_));
  asm("mov.u32 %0, %%clusterid.x;" : "=r"(cl_));
  const int s = (int)s_, rt = (int)cl_, KB = a.KB, S = a.S;
  constexpr int nk = NK;
  const int kb_lo = s * nk;
  constexpr int nu = C::NU;
  const uint8_t* wb = a.Wc + (((size_t)rt * KB + kb_lo + g) * 4 + wl) * 1536 + lane * 16;
  constexpr size_t USTR = (size_t)NWG * 6144;
  const int rot = OKCRS_ROT ? (int)((blockIdx.x * (unsigned)OKCRS_ROT) % (unsigned)nu) : 0;
  auto ur = [&](const int v) { const int w = v + rot; return w >= nu ? w - nu : w; };
  constexpr int XS = C::XS;
  const uint32_t xr = base + (uint32_t)(g * XS * C::TILE);
  const uint32_t wr = base + (uint32_t)(C::OFF_W + warp * C::WWARP + lane * 16);
  const int ewd = a.ewd;
  const uint32_t meta = base + (uint32_t)(C::OFF_META + g * (((nu * 32 + ewd * 8) + 15) & ~15));
  const uint32_t myrec = meta + (uint32_t)(wl * 8), dents = meta + (uint32_t)(nu * 32);
  constexpr int XQ = BN / 16;
  const __nv_bfloat16* xs[XQ];
  uint32_t xdo[XQ], xby[XQ];
#pragma unroll
  for (int i = 0; i < XQ; ++i) {
    const int q = wt + 128 * i, tok = q >> 3, ch = q & 7;
    const bool ok = tok < a.m;
    xs[i] = a.x + (size_t)(ok ? tok : 0) * a.K + (size_t)(kb_lo + g) * 64 + ch * 8;
    xdo[i] = (uint32_t)(tok * 128 + ((ch ^ (tok & 7)) << 4));
    xby[i] = ok ? 16u : 0u;
  }
  constexpr size_t XSTR = (size_t)NWG * 64;
  const uint64_t pw = pol_first();
#if OKCRS_MODE & 2
  constexpr bool XL = false;
#else
  constexpr bool XL = true;
#endif
#pragma unroll
  for (int d = 0; d < D; ++d) {
    const uint8_t* src = wb + (size_t)ur(d) * USTR;
    cp_async16(wr + d * 1536, src, pw); cp_async16(wr + d * 1536 + 512, src + 512, pw);
    cp_async16(wr + d * 1536 + 1024, src + 1024, pw);
    if (d == 0) {
      const int nrq = nu * 2, ndq = ewd / 2;
      for (int q = wt; q < nrq + ndq; q += 128) {
        if (q < nrq) {
          const int uu = q >> 1, hf = q & 1;
          cp_async16z(meta + (uint32_t)(q * 16), a.rec + ((size_t)rt * KB + kb_lo + g + NWG * uu) * 4 + 2 * hf, 16u);
        } else {
          cp_async16z(dents + (uint32_t)((q - nrq) * 16), a.dent + (size_t)blockIdx.x * ewd + 2 * (q - nrq), 16u);
        }
      }
    }
    if (XL && d <= D - 2) {
#pragma unroll
      for (int i = 0; i < XQ; ++i) cp_async16z(xr + (uint32_t)(d * C::TILE) + xdo[i], xs[i] + (size_t)ur(d) * XSTR, xby[i]);
    }
    cp_commit();
#if OKCRS_PRO
    if (d + 1 < OKCRS_PRO && d + 1 < D) __syncthreads();
#endif
  }
  unsigned long long* dbg = OKCRS_ST ? a.dbg + (size_t)blockIdx.x * 8 : nullptr;
  if (OKCRS_ST && tid == 0) { dbg[0] = gtime(); }
  const uint32_t rbuf = base + C::OFF_RBUF;
  const uint32_t rbar = base + (uint32_t)(C::OFF_META + NWG * (((nu * 32 + ewd * 8) + 15) & ~15));
  const uint32_t xbar = rbar + 16u + (uint32_t)(g * XS * 8);
  if (OKCRS_XTMA && wt == 0) {
    for (int i = 0; i < XS; ++i) mbar_init(xbar + 8u * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  }
  if (S > 1) {
    if (tid == 0) {
      mbar_init(rbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      if (s < NJ) mbar_expect_tx(rbar, (uint32_t)((S - 1) * ((a.ownp >> (4 * s)) & 0xFu) * 2048));
    }
    cluster_arrive_rlx();
  }
  const uint32_t t0 = a.t0, t1 = a.t1, t0z = a.t0 & ~0xFFu;
  const uint32_t arbase=a.arbase;
  float acc[BN / 2], eacc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; eacc[i] = 0.f; fence_reg(acc[i]); }
#if OKCRS_MODE & 1
  uint32_t fold = 0;
#endif
  long long prof[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const long long pl0 = OKCRS_PROF ? clk64() : 0;
  const uint64_t pg0 = OKCRS_PROF ? gtime() : 0;
  uint4 A[2][4];
  auto unit = [&](const int u, const int d) {
    const int xsl = XS == D ? d : u % XS;
    const uint32_t xt = xr + (uint32_t)(xsl * C::TILE), ws = wr + (uint32_t)(d * 1536);
    const long long pc0 = OKCRS_PROF ? clk64() : 0;
    cp_wait<OKCRS_XTMA ? D - 1 : D - 2>();
    const long long pc1 = OKCRS_PROF ? clk64() : 0;
    if (!OKCRS_XTMA || u < D - 1) {
#if !(OKCRS_MODE & 8)
      fence_async_smem();
#endif
#if !(OKCRS_MODE & 16)
      named_sync(1 + g, 128);
#endif
    } else {
      const int nth = xsl < D - 1 ? u / XS - 1 : u / XS;
      mbar_wait_nt(xbar + 8u * xsl, (uint32_t)nth & 1u);
    }
    if (OKCRS_PROF) { const long long pc2 = clk64(); prof[0] += pc1 - pc0; prof[1] += pc2 - pc1; }
    if (OKCRS_ST && tid == 0 && u == 0) dbg[1] = gtime();
    const uint4 v0 = ld_sh_u4(ws), v1 = ld_sh_u4(ws + 512), v2 = ld_sh_u4(ws + 1024);
    const uint2 R = ld_sh_u2(myrec + (uint32_t)(ur(u) * 32));
    uint4 (&Ab)[4] = A[d & 1];
    if (R.y & 0x80000000u) {
      uint32_t tg=t0;
      tg=(R.x&31u)==(uint32_t)lane ? (t0z | ((R.x>>10)&127u)) : tg;
      tg=((R.x>>5)&31u)==(uint32_t)lane ? (t0z | ((R.x>>17)&127u)) : tg;
      Ab[0]=dec8(v0.x,v0.y,v2.x,tg,t1);
      Ab[1]=dec8(v0.z,v0.w,v2.y,tg,t1);
      Ab[2]=dec8(v1.x,v1.y,v2.z,tg,t1);
      Ab[3]=dec8(v1.z,v1.w,v2.w,tg,t1);
    } else {
      Ab[0]=dec8w<false>(v0.x,v0.y,v2.x,0,arbase);
      Ab[1]=dec8w<false>(v0.z,v0.w,v2.y,0,arbase);
      Ab[2]=dec8w<false>(v1.x,v1.y,v2.z,0,arbase);
      Ab[3]=dec8w<false>(v1.z,v1.w,v2.w,0,arbase);
    }
    const long long pd0 = OKCRS_PROF ? clk64() : 0;
    if (u + D < nu) {
      const uint8_t* src = wb + (size_t)ur(u + D) * USTR;
      cp_async16(ws, src, pw); cp_async16(ws + 512, src + 512, pw); cp_async16(ws + 1024, src + 1024, pw);
    }
    const long long pd1 = OKCRS_PROF ? clk64() : 0;
#if OKCRS_MODE & 1
    fold ^= (Ab[0].x ^ Ab[1].y) ^ (Ab[2].z ^ Ab[3].w);
#else
    const uint64_t db = desc_sw128(xt);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs_<BN>(acc, Ab[kk], db + (uint64_t)(kk * 2));
    wg_commit();
#endif
    const long long pd2 = OKCRS_PROF ? clk64() : 0;
#if OKCRS_XINS
    {
      uint32_t z = R.x ^ (uint32_t)u;
#pragma unroll
      for (int i = 0; i < OKCRS_XINS; ++i) asm volatile("add.u32 %0, %0, %1;" : "+r"(z) : "r"((uint32_t)i * 7u + 1u));
      eacc[0] += (z == 0x9e3779b9u) ? 1e-30f : 0.f;
    }
#endif
    const uint32_t nd = (OKCRS_MODE & 64) ? 0u : (R.x >> 24);
    if (nd) {
#pragma unroll 1
      for (uint32_t e = 0; e < nd; ++e) {
        const uint2 E = ld_sh_u2(dents + ((R.y & 0x7fffffffu) + e) * 8u);
        const uint32_t kk = E.x & 63u, rr = (E.x >> 8) & 15u;
        const float wv = __uint_as_float(E.y);
        const bool mine = (uint32_t)(lane >> 2) == (rr & 7u);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const uint32_t tk = (uint32_t)(8 * j + 2 * (lane & 3));
          const float x0 = ld_sh_bf16(xt + tk * 128u + ((((kk >> 3) ^ (tk & 7u)) << 4) | ((kk & 7u) << 1)));
          const float x1 = ld_sh_bf16(xt + (tk + 1u) * 128u + ((((kk >> 3) ^ ((tk + 1u) & 7u)) << 4) | ((kk & 7u) << 1)));
          const float d0 = mine ? wv * x0 : 0.f, d1 = mine ? wv * x1 : 0.f;
          if (rr >> 3) { eacc[4 * j + 2] += d0; eacc[4 * j + 3] += d1; }
          else { eacc[4 * j] += d0; eacc[4 * j + 1] += d1; }
        }
      }
    }
    if (OKCRS_PROF) { prof[3] += pd0 - pc1; prof[4] += pd1 - pd0; prof[5] += pd2 - pd1; prof[6] += clk64() - pd2; }
    const long long pc3 = OKCRS_PROF ? clk64() : 0;
#if !(OKCRS_MODE & 1)
    wg_wait<1>();
#endif
    if (OKCRS_PROF) prof[2] += clk64() - pc3;
    if (OKCRS_XTMA) {
      if (XL && wt == 0) {
        const int v0 = u == 0 ? D - 1 : u - 1 + XS, v1 = u == 0 ? XS - 1 : u - 1 + XS;
        for (int v = v0; v <= v1 && v < nu; ++v) {
          const int sv = v % XS;
          mbar_expect_tx(xbar + 8u * sv, (uint32_t)C::TILE);
          tma3d(xr + (uint32_t)(sv * C::TILE), &tmx, 0, 0, kb_lo + g + NWG * ur(v), xbar + 8u * sv, pol_last());
        }
      }
    } else if (XL && u + D - 1 < nu && u >= 1) {
      const uint32_t xd = xr + (uint32_t)(((d + D - 1) % D) * C::TILE);
#pragma unroll
      for (int i = 0; i < XQ; ++i) cp_async16z(xd + xdo[i], xs[i] + (size_t)ur(u + D - 1) * XSTR, xby[i]);
    }
    if (!OKCRS_XTMA && XL && u == 0) {
      const uint32_t xd = xr + (uint32_t)((D - 1) * C::TILE);
#pragma unroll
      for (int i = 0; i < XQ; ++i) cp_async16z(xd + xdo[i], xs[i] + (size_t)ur(D - 1) * XSTR, xby[i]);
    }
    cp_commit();
    if (OKCRS_PROF) prof[7] += clk64() - pc3;
  };
  constexpr int NR = nu / D, REM = nu % D;
#pragma unroll 1
  for (int r = 0; r < NR; ++r) {
#pragma unroll
    for (int d = 0; d < D; ++d) unit(r * D + d, d);
  }
#pragma unroll
  for (int d = 0; d < REM; ++d) unit(NR * D + d, d);
#if !(OKCRS_MODE & 1)
  wg_wait<0>();
#endif
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { fence_reg(acc[i]); acc[i] += eacc[i]; }
#if OKCRS_MODE & 1
  acc[0] += __uint_as_float(fold & 0x00800000u);
#endif
  if (OKCRS_ST && tid == 0) dbg[2] = gtime();
  if (OKCRS_PROF && lane == 0) {
    unsigned long long* pp = a.dbg + ((size_t)blockIdx.x * (4 * NWG) + warp) * 12;
    pp[0] = (unsigned long long)prof[0]; pp[1] = (unsigned long long)prof[1]; pp[2] = (unsigned long long)prof[2];
    pp[3] = (unsigned long long)(clk64() - pl0); pp[4] = pg0; pp[5] = gtime() - pg0;
    for (int i = 3; i < 8; ++i) pp[3 + i] = (unsigned long long)prof[i];
  }
  if (g > 0) {
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj)
      st_sh_v4(wr + (uint32_t)(jj * 512), acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3]);
    named_arrive(15, 128 * NWG);
    return;
  }
  if (NWG > 1) {
    named_sync(15, 128 * NWG);
#pragma unroll 1
    for (int src = 1; src < NWG; ++src) {
#pragma unroll
      for (int jj = 0; jj < NJ; ++jj) {
        const float4 q = ld_sh_v4(wr + (uint32_t)(src * 4 * C::WWARP + jj * 512));
        acc[4 * jj] += q.x; acc[4 * jj + 1] += q.y; acc[4 * jj + 2] += q.z; acc[4 * jj + 3] += q.w;
      }
    }
  }
  const int ntok = min(BN, a.m);
  const uint32_t so = base + (uint32_t)(wl * BN * C::SROW);
  const uint32_t srow = so + (uint32_t)((lane & 7) * C::SROW + ((lane >> 3) & 1) * 16);
  __nv_bfloat16* outp = a.out + (size_t)rt * 64 + wl * 16;
  if (S == 1) {
#pragma unroll
    for (int jj = 0; jj < NJ; ++jj)
      stsm_x2_trans(srow + (uint32_t)(jj * 8 * C::SROW), pack_bf16(acc[4 * jj], acc[4 * jj + 1]),
                    pack_bf16(acc[4 * jj + 2], acc[4 * jj + 3]));
    __syncwarp();
#pragma unroll 1
    for (int c = lane; c < 2 * ntok; c += 32)
      st_gl_v4(outp + (size_t)(c >> 1) * a.N + (c & 1) * 8, ld_sh_u4(so + (uint32_t)((c >> 1) * C::SROW + (c & 1) * 16)));
  } else {
    const int capj = a.capj;
    cluster_wait_acq();
""",
    _CU_ow.replace('tid', 'wt').replace("""      if (OKCCW_ST && wt == 0) dbg[6] = gtime();
""", ''),
    _CU_ow_2,
    _CU_q.replace('tid', 'wt').replace('stmatrix_x2_trans', 'stsm_x2_trans'),
    _CU_tk.replace(' dbg[20] = (unsigned long long)clk(); }', '').replace('{ dbg[9', 'dbg[3').replace('OKCCW_ST', 'OKCRS_ST'),
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int BN, int NWG, int D, int NK>
int launch(const void* Wc, const void* x, void* out, const long long* p, cudaStream_t stream) {
  using C = Cfg<BN, NWG, D, NK>;
  const int m = (int)p[0], N = (int)p[1], K = (int)p[2], S = (int)p[3], smem = (int)p[4], ewd = (int)p[7];
  const int KB = K / 64;
  const int kbh = S > 0 ? KB / S : 0;
  const int nu = kbh / NWG;
  const int need = 1024 + C::OFF_META + NWG * (((nu * 32 + ewd * 8) + 15) & ~15) + 16 + NWG * C::XS * 8;
  if (m < 1 || m > BN || K % 64 || N % 64 || S < 1 || S > 2 || KB % S || kbh != NK || ewd < 0 ||
      ewd % 2 || smem < need || smem > 232448)
    return 901;
  static EncodeTiledFn encf = get_encode();
  if (!encf) return 900;
  CUtensorMap tm;
  cuuint64_t dims[3] = {64u, (cuuint64_t)m, (cuuint64_t)KB};
  cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
  cuuint32_t box[3] = {64u, (cuuint32_t)BN, 1u};
  cuuint32_t es[3] = {1u, 1u, 1u};
  CUresult cr = encf(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) return 800 + (int)cr;
  auto kern = rsk<BN, NWG, D, NK>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 1000 + (int)e;
    attr = true;
  }
  const unsigned long long tw = (unsigned long long)p[8];
  Args a{};
  a.Wc = reinterpret_cast<const uint8_t*>(Wc);
  a.x = reinterpret_cast<const __nv_bfloat16*>(x);
  a.rec = reinterpret_cast<const uint2*>(p[5]);
  a.dent = reinterpret_cast<const uint2*>(p[6]);
  a.out = reinterpret_cast<__nv_bfloat16*>(out);
  a.dbg = reinterpret_cast<unsigned long long*>(p[9]);
  a.m = m; a.N = N; a.K = K; a.KB = KB; a.S = S; a.kbh = kbh; a.ewd = ewd;
  a.t0 = (uint32_t)(tw & 0xffffffffull); a.t1 = (uint32_t)(tw >> 32);
  a.arbase=(uint32_t)p[10];
  a.capj = (C::NJ + S - 1) / S;
  a.jmap = 0ull; a.ownp = 0u;
  for (int jj = 0; jj < C::NJ; ++jj) {
    a.jmap |= (unsigned long long)((jj % S) | ((jj / S) << 4)) << (8 * jj);
    a.ownp += 1u << (4 * (jj % S));
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((N / 64) * S), 1, 1);
  cfg.blockDim = dim3(C::THREADS, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, kern, tm, a);
}

}
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>


__global__ void okc_occ_dummy(int* p) { if (p && threadIdx.x == 54321) p[0] = 1; }
int64_t occ_clusters(int64_t smem, int64_t cs) {
  cudaFuncSetAttribute(okc_occ_dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(okc_occ_dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)(cs * 64)); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = (size_t)smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = -1; if (cudaOccupancyMaxActiveClusters(&n, okc_occ_dummy, &cfg) != cudaSuccess) { cudaGetLastError(); return -1; }
  return n;
}

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
__global__ void okc_tel_spin(unsigned long long* o, int iters) {
  unsigned long long g0, g1; long long c0 = clock64();
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g0));
  float a = threadIdx.x;
  for (int i = 0; i < iters; ++i) a = a * 1.0000001f + 0.5f;
  long long c1 = clock64();
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(g1));
  if (threadIdx.x == 0 && blockIdx.x == 0) { o[0] = (unsigned long long)(c1 - c0); o[1] = g1 - g0; o[2] = (unsigned long long)a; }
}
__global__ void okc_tel_read(const int4* __restrict__ p, long long n, int* sink) {
  int4 acc = make_int4(0, 0, 0, 0);
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
    int4 v = __ldcs(p + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w; }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7654321) sink[0] = 1;
}
std::vector<int64_t> telemetry(torch::Tensor buf, torch::Tensor big) {
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  okc_tel_spin<<<132, 128, 0, s>>>((unsigned long long*)buf.data_ptr(), 200000);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  long long n = big.numel() * big.element_size() / 16;
  okc_tel_read<<<528, 512, 0, s>>>((const int4*)big.data_ptr(), n, (int*)buf.data_ptr() + 8);
  cudaEventRecord(e0, s);
  okc_tel_read<<<528, 512, 0, s>>>((const int4*)big.data_ptr(), n, (int*)buf.data_ptr() + 8);
  cudaEventRecord(e1, s); cudaEventSynchronize(e1);
  float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); cudaEventDestroy(e0); cudaEventDestroy(e1);
  unsigned long long h[3]; cudaMemcpy(h, buf.data_ptr(), 24, cudaMemcpyDeviceToHost);
  return {(int64_t)h[0], (int64_t)h[1], (int64_t)(ms * 1e6)};
}
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void run(int64_t kind, int64_t cfg, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  long long q[40]; for (int i = 0; i < 40; ++i) q[i] = i < (int)p.size() ? p[i] : 0;
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  int rc = -1;
  if (kind == 0) { switch (cfg) {
    case 0: rc = okc2::launch<1,2,4,16,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okc2::launch<1,1,8,32,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 2: rc = okc2::launch<1,4,2,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 3: rc = okc2::launch<1,1,8,32,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4: rc = okc2::launch<2,2,4,16,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: rc = okc2::launch<4,2,4,16,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 2) { switch (cfg) {
    case 0: rc = okcwg::launch<1,16,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okcwg::launch<1,24,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 2: rc = okcwg::launch<1,32,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 3: rc = okcwg::launch<1,40,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4: rc = okcwg::launch<1,48,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: rc = okcwg::launch<1,56,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 6: rc = okcwg::launch<1,64,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 7: rc = okcwg::launch<1,80,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 8: rc = okcwg::launch<1,96,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 9: rc = okcwg::launch<1,112,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 10: rc = okcwg::launch<1,128,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 11: rc = okcwg::launch<1,144,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 12: rc = okcwg::launch<1,160,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 13: rc = okcwg::launch<1,176,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 14: rc = okcwg::launch<1,192,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 15: rc = okcwg::launch<1,16,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 16: rc = okcwg::launch<1,24,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 17: rc = okcwg::launch<1,32,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 18: rc = okcwg::launch<1,40,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 19: rc = okcwg::launch<1,48,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 20: rc = okcwg::launch<1,56,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 21: rc = okcwg::launch<1,64,2,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 22: rc = okcwg::launch<1,80,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 23: rc = okcwg::launch<1,96,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 24: rc = okcwg::launch<1,112,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 25: rc = okcwg::launch<1,128,1,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 3) { switch (cfg) {
    case 0: rc = okccw::launch<1,8,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okccw::launch<1,16,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 2: rc = okccw::launch<1,24,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 3: rc = okccw::launch<1,32,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4: rc = okccw::launch<1,40,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: rc = okccw::launch<1,48,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 6: rc = okccw::launch<1,56,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 7: rc = okccw::launch<1,64,2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 4) { switch (cfg) {
    case 0: rc = okcsk::launch<1,2,4,16,true,8,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okcsk::launch<2,1,8,32,true,4,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 2: rc = okcsk::launch<1,1,8,32,false,2,4,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 3: rc = okcsk::launch<1,4,4,16,false,1,4,true>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 16) { switch (cfg) {
    case 0: rc = okcsu::launch<1,2,4,8,false,2,16,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 8) { switch (cfg) {
    case 0: rc = okcm8::launch<80,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okcm8::launch<96,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 2: rc = okcm8::launch<112,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 3: rc = okcm8::launch<128,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4: rc = okcm8::launch<144,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: rc = okcm8::launch<160,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 6: rc = okcm8::launch<176,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 7: rc = okcm8::launch<192,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 14) { switch (cfg) {
    case 0: rc = okcrt::launch<16,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okcrt::launch<32,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 2: rc = okcrt::launch<48,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 3: rc = okcrt::launch<64,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4: rc = okcrt::launch<48,8,1,6,2,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: rc = okcrt::launch<64,8,1,6,2,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 6: rc = okcrt::launch<80,8,1,6,2,0,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 7: rc = okcrt::launch<96,8,1,6,2,0,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 8: rc = okcrt::launch<112,8,1,6,2,0,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 9: rc = okcrt::launch<128,8,1,6,2,0,4>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  if (kind == 12) { switch (cfg) {
    case 0: rc = okcrs::launch<16,4,4,64>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = okcrs::launch<32,4,4,64>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break; } }
  TORCH_CHECK(rc == 0, "launch failed: kind ", kind, " cfg ", cfg, " rc ", rc);
}""",
])
KINDS = {"v2": [[1, 2, 4, 16, False], [1, 1, 8, 32, False], [1, 4, 2, 8, False], [1, 1, 8, 32, True], [2, 2, 4, 16, True], [4, 2, 4, 16, True]], "w": [[1, 16, 4], [1, 24, 4], [1, 32, 4], [1, 40, 2], [1, 48, 2], [1, 56, 2], [1, 64, 2], [1, 80, 2], [1, 96, 2], [1, 112, 2], [1, 128, 2], [1, 144, 2], [1, 160, 2], [1, 176, 1], [1, 192, 1], [1, 16, 2, 2], [1, 24, 2, 2], [1, 32, 2, 2], [1, 40, 2, 2], [1, 48, 2, 2], [1, 56, 2, 2], [1, 64, 2, 2], [1, 80, 1, 2], [1, 96, 1, 2], [1, 112, 1, 2], [1, 128, 1, 2]], "cw": [[1, 8, 4], [1, 16, 4], [1, 24, 4], [1, 32, 4], [1, 40, 4], [1, 48, 4], [1, 56, 4], [1, 64, 2]], "sk": [[1, 2, 4, 16, True, 8, 8, False], [2, 1, 8, 32, True, 4, 8, False], [1, 1, 8, 32, False, 2, 4, False], [1, 4, 4, 16, False, 1, 4, True]], "su": [[1, 2, 4, 8, False, 2, 16, False]], "m8": [[80, 0], [96, 0], [112, 0], [128, 0], [144, 0], [160, 0], [176, 0], [192, 0]], "rt": [[16, 4, 0, 6, 1, 0], [32, 4, 0, 6, 1, 0], [48, 4, 0, 6, 1, 0], [64, 4, 0, 6, 1, 0], [48, 8, 1, 6, 2, 0], [64, 8, 1, 6, 2, 0], [80, 8, 1, 6, 2, 0, 4], [96, 8, 1, 6, 2, 0, 4], [112, 8, 1, 6, 2, 0, 4], [128, 8, 1, 6, 2, 0, 4]], "rs": [[16, 4, 4, 64], [32, 4, 4, 64]]}
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import threading as _pb_th
_PB_BUILD = {}  # compile-time diet: every serial module build runs in a background thread, bound at module end
_C11_SRC = "".join([
    _CU_c11p,
    _CU_never,
    _CU_cpa4,
    _CU_dec8f_2,
    """F11_D uint32_t rr(uint32_t x, int r) {
  uint32_t d;
  asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r));
  return d;
}
""",
    _CU_h8,
    """template <int g>
""",
    _CU_h2,
    _CU_dec11f,
    _CU_Esc11,
    """template <int NA>
""",
    _CU_fma_unit12,
    _CU_f_2,
    """template <int NA>
""",
    _CU_fma_unit11,
    _CU_f_4,
    """template <int NE>
F11_D void esc_issue(const Esc11& E, uint32_t ea, uint32_t cnt, int lane, uint32_t dep, uint32_t (&e)[NE]) {
  const uint32_t* ent = E.ptr + E.N + 1 + ea + dep;
""",
    _CU_lane,
    """template <int NE>
F11_D void esc_issue_sm(const Esc11& E, uint32_t ea, uint32_t cnt, int lane, uint32_t dst) {
  const uint32_t* ent = E.ptr + E.N + 1 + ea;
""",
    _CU_ok,
    _CU_d_start,
    _CU_c,
    """template <int NE>
F11_D float esc_apply_sm(const Esc11& E, uint32_t cnt, int lane, uint32_t src, uint32_t xs0, float acc) {
  float xsum = 0.f;
""",
    _CU_ldsu,
    _CU_esc_round,
    """template <int NE>
F11_D float esc_apply(const Esc11& E, uint32_t cnt, int lane, const uint32_t (&e)[NE], uint32_t xs0, float acc) {
  float xsum = 0.f;
""",
    _CU_ldsf,
    _CU_part_6,
    _CU_cur_2,
    _CU_pk,
    """#pragma unroll
    for (int r = 0; r < 2; ++r)
""",
    _CU_ok_2,
    _CU_q_2,
    _CU_make_uint4_2,
    """#pragma unroll
  for (int r = 0; r < 2; ++r)
""",
    _CU_cur_3,
    _CU_esc_round_2,
    _CU_lds4,
    _CU_f_5,
    _CU_z,
    _CU_ldsf_2,
    """#pragma unroll
    for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffffu, z, i);
    if (lane == 0) out[row0 + r] = __float2bfloat16_rn(z * post);
  }
}
}

void c11p_run(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  const auto* base = W.data_ptr<uint8_t>();
  const auto* wp = reinterpret_cast<const int4*>(base);
  const auto* ep = reinterpret_cast<const uint4*>(base + p[0]);
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto st = at::cuda::getCurrentCUDAStream();
  c11p::Esc11 E;
  E.ptr = reinterpret_cast<const uint32_t*>(base + p[0]);
  E.N = (int)p[5];
  uint32_t pb = (uint32_t)p[3], cb = (uint32_t)p[4];
  float post, c0;
  memcpy(&post, &pb, 4);
  memcpy(&c0, &cb, 4);
  E.c0 = c0;
  const uint32_t T0 = (uint32_t)p[2];
  TORCH_CHECK(v == 0 && E.N == 4096, "c11p: pooler m1 only");
  static bool attr = false;
  auto k = c11p::pk<1, 5, 7, 2, 4>;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess, "c11p attr");
    attr = true;
  }
  k<<<128, 512, 32768 + 16 * 1536, st>>>(wp, xp, op, ep, 0, T0, E, post);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "c11p launch failure");
}
""",
])
_CMPP_SRC = "".join([
    _CU_c11p.replace('F11', 'CMPP').replace('c11p', 'cmpp').replace('#include <cuda_runtime', """#include <cstring>
#include <cuda_runtime"""),
    _CU_never,
    _CU_cpa4.replace('F11', 'CMPP'),
    _CU_dec8f_2.replace('F11_D', 'CMPP_D'),
    """CMPP_D uint32_t rr(uint32_t x, int r) {
  uint32_t d;
  asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r));
  return d;
}
""",
    _CU_h8.replace('F11_D', 'CMPP_D'),
    """template <int g>
""",
    _CU_h2.replace('F11_D', 'CMPP_D'),
    _CU_dec11f.replace('F11_D', 'CMPP_D'),
    _CU_Esc11,
    """template <int NA>
""",
    _CU_fma_unit12.replace('F11_D', 'CMPP_D'),
    _CU_f_2,
    """template <int NA>
""",
    _CU_fma_unit11.replace('F11_D', 'CMPP_D'),
    _CU_f_4,
    """template <int NE>
CMPP_D void esc_issue(const Esc11& E, uint32_t ea, uint32_t cnt, int lane, uint32_t dep, uint32_t (&e)[NE]) {
  const uint32_t* ent = E.ptr + E.N + 1 + ea + dep;
""",
    _CU_lane,
    """template <int NE>
CMPP_D void esc_issue_sm(const Esc11& E, uint32_t ea, uint32_t cnt, int lane, uint32_t dst) {
  const uint32_t* ent = E.ptr + E.N + 1 + ea;
""",
    _CU_ok,
    _CU_d_start.replace('F11', 'CMPP'),
    _CU_c,
    """template <int NE>
CMPP_D float esc_apply_sm(const Esc11& E, uint32_t cnt, int lane, uint32_t src, uint32_t xs0, float acc) {
  float xsum = 0.f;
""",
    _CU_ldsu,
    _CU_esc_round.replace('F11_D', 'CMPP_D'),
    """template <int NE>
CMPP_D float esc_apply(const Esc11& E, uint32_t cnt, int lane, const uint32_t (&e)[NE], uint32_t xs0, float acc) {
  float xsum = 0.f;
""",
    _CU_ldsf,
    _CU_part_6,
    _CU_cur_2,
    _CU_pk,
    """#pragma unroll
    for (int r = 0; r < 2; ++r)
""",
    _CU_ok_2,
    _CU_q_2,
    _CU_make_uint4_2,
    """#pragma unroll
  for (int r = 0; r < 2; ++r)
""",
    _CU_cur_3,
    _CU_esc_round_2,
    _CU_lds4,
    _CU_f_5,
    _CU_z,
    _CU_ldsf_2,
    """#pragma unroll
    for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffffu, z, i);
    if (lane == 0) out[row0 + r] = __float2bfloat16_rn(z * post);
  }
}

template <int NE, int AP, int AP2, int TBD, int OPV>
""",
    _CU_pk.replace('if constexpr (FMT == 0) {', """int* s_cnt = reinterpret_cast<int*>(xs + (32768 + 16 * 1536) / 4);
  float* s_slot = xs + (32768 + 16 * 1536 + 16) / 4;""").replace("""  int4 w[2][2][3];
""", '').replace("""= 2;
  """, """= 2, S0 = KU - TBD, NP = 16 * TBD;
  static_assert(TBD >= 1 && TBD <= 3, "pkp: TBD 1..3");
  static_assert(AP < S0 && AP2 < S0, "pkp: escape-apply units must stay static");
  """).replace("""const uint4* __restrict__ esc, int ecap,
                                             """, '').replace("""
                                             """, """
                                              """).replace(' pk', ' pkp'),
    """#pragma unroll
  for (int p = 0; p < 5; ++p) v[0][p] = ldw(bq + p * 32);
  cb[0] = ldw2(reinterpret_cast<const int2*>(bq - lane + 160) + lane);
  {
    const uint32_t d0 = ldu(E.ptr + row0), d1 = ldu(E.ptr + row0 + 1);
    ea[0] = d_start(d0);
    ez[0] = ea[0] + d_cnt(d0);
    ea[1] = d_start(d1);
    ez[1] = ea[1] + d_cnt(d1);
  }
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  const uint4 xx0 = __ldg(xp + tid), xx1 = __ldg(xp + tid + 512);
""",
    _CU_q_2.replace("""NE];
  uint32_t cnt[2] = {0, 0};""", 'NA];').replace("""uint4 e12[2];
  uint32_t e11""", """const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs) + lane * 16;
  float acc""").replace('if constexpr (FMT == 1 && (ESM == 2 || ESM == 4 || ESM == 5 || ESM == 6 || ESM == 7)) ', '').replace("""}
  """, """}
  if (tid == 0) *s_cnt = 0;
  """),
    """#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < NA; ++j) acc[r][j] = 0;
  int qn = NP;
  auto issue = [&](int q, int slot) {
    const int4* nb = wp + (size_t)(blockIdx.x * 16 + (q & 15)) * 176 + lane + (size_t)(S0 + (q >> 4)) * bstride;
    if (slot == 0) {
#pragma unroll
      for (int p = 0; p < 5; ++p) v[0][p] = ldw(nb + p * 32);
      cb[0] = ldw2(reinterpret_cast<const int2*>(nb - lane + 160) + lane);
    } else {
#pragma unroll
      for (int p = 0; p < 5; ++p) v[1][p] = ldw(nb + p * 32);
      cb[1] = ldw2(reinterpret_cast<const int2*>(nb - lane + 160) + lane);
    }
  };
#pragma unroll
  for (int u = 0; u < S0; ++u) {
    const int cur = u & 1, nx = cur ^ 1;
    const uint32_t dep = (uint32_t)v[cur][0].x & zero;
    int qc = 0;
    if (u + 1 < S0) {
      const int4* nb = bq + dep + (size_t)(u + 1) * bstride;
#pragma unroll
      for (int p = 0; p < 5; ++p) v[nx][p] = ldw(nb + p * 32);
      cb[nx] = ldw2(reinterpret_cast<const int2*>(nb - lane + 160) + lane);
    } else {
      if (lane == 0) qc = atomicAdd(s_cnt, 1 + (int)dep);
      if constexpr (!(OPV & 2)) {
        qn = __shfl_sync(0xffffffffu, qc, 0);
        if (qn < NP) issue(qn, nx);
        if constexpr (OPV & 1) order_point(T0, out);
      }
    }
    {
      constexpr int A0 = AP < AP2 ? AP : AP2;
      if (u == A0) {
        order_point(T0, out);
        cpa_wait();
        __syncwarp();
      }
      if (u == AP || u == AP2) {
        const uint32_t xs0_ = (uint32_t)__cvta_generic_to_shared(xs);
""",
    _CU_esc_round_2.replace(', u - AP', '').replace('esc_round', 'esc_apply_sm<NE>').replace("""
          """, """
          if ((r == 0 && u == AP) || (r == 1 && u == AP2))
            """),
    _CU_lds4,
    _CU_f_3,
    _CU_z,
    """#pragma unroll
    for (int j = 1; j < NA; ++j) z += acc[r][j];
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffffu, z, i);
    zs[r] = z;
  }
  auto step = [&]<int CUR>() -> bool {
    const int q = qn, ow = q & 15, jq = q >> 4, uq = S0 + jq;
    const uint32_t dep = (uint32_t)v[CUR][0].x & zero;
    int qc = 0;
    if (lane == 0) qc = atomicAdd(s_cnt, 1 + (int)dep);
    if constexpr (!(OPV & 2)) {
      qn = __shfl_sync(0xffffffffu, qc, 0);
      if (qn < NP) issue(qn, CUR ^ 1);
      if constexpr (OPV & 1) order_point(T0, out);
    }
    float ap[2][NA];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < NA; ++j) ap[r][j] = 0;
    const uint32_t CX[2] = {(uint32_t)v[CUR][4].x, (uint32_t)v[CUR][4].w};
    const uint32_t CY[2] = {(uint32_t)v[CUR][4].y, (uint32_t)cb[CUR].x};
    const uint32_t CZ[2] = {(uint32_t)v[CUR][4].z, (uint32_t)cb[CUR].y};
    const uint32_t xu = xb + (uint32_t)uq * 4096u;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float4 a = lds4(xu + g * 1024), b = lds4(xu + g * 1024 + 512);
""",
    _CU_f_3.replace('acc', 'ap').replace('cur', 'CUR').replace("""  }
  float zs[2];
""", '').replace('nx', 'CUR ^ 1').replace('u == S0 - 1 && ', ''),
    """#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float z = ap[r][0];
#pragma unroll
      for (int j = 1; j < NA; ++j) z += ap[r][j];
#pragma unroll
      for (int i = 16; i > 0; i >>= 1) z += __shfl_xor_sync(0xffffffffu, z, i);
      if (lane == 0) s_slot[(ow * TBD + jq) * 2 + r] = z;
    }
    return qn < NP;
  };
  constexpr int PS = S0 & 1;
  if (qn < NP) {
#pragma unroll 1
    while (true) {
      if (!step.template operator()<PS>()) break;
      if (!step.template operator()<PS ^ 1>()) break;
    }
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float z = zs[r];
#pragma unroll
      for (int j = 0; j < TBD; ++j) z += s_slot[(warp * TBD + j) * 2 + r];
      out[row0 + r] = __float2bfloat16_rn(z * post);
    }
  }
}
}

void cmpp_run(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(p.size() >= 6 && p[5] == 4096, "cmpp: C11 params");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(0) == 1 && x.size(1) == 8192,
              "cmpp: pooler m1 x");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == 4096, "cmpp: out");
  TORCH_CHECK(W.is_cuda() && W.is_contiguous() && W.scalar_type() == at::kByte && p[0] > 0 && p[0] < W.numel(), "cmpp: W");
  const auto* base = W.data_ptr<uint8_t>();
  const auto* wp = reinterpret_cast<const int4*>(base);
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cmpp::Esc11 E;
  E.ptr = reinterpret_cast<const uint32_t*>(base + p[0]);
  E.N = (int)p[5];
  uint32_t pb = (uint32_t)p[3], cbits = (uint32_t)p[4];
  float post, c0;
  memcpy(&post, &pb, 4);
  memcpy(&c0, &cbits, 4);
  E.c0 = c0;
  const uint32_t T0 = (uint32_t)p[2];
  void (*k)(const int4*, const __nv_bfloat16*, __nv_bfloat16*, uint32_t, cmpp::Esc11, float) = nullptr;
  switch ((int)v) {
    case 122: k = cmpp::pkp<5, 2, 4, 2, 2>; break;
    default: TORCH_CHECK(false, "cmpp: unknown variant ", v);
  }
  static bool attr[4][4] = {};
  const int t = (int)((v - 100) / 10), o = (int)(v % 10);
  if (!attr[t][o]) {
    TORCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess, "cmpp attr");
    attr[t][o] = true;
  }
  k<<<128, 512, 32768 + 16 * 1536 + 512, st>>>(wp, xp, op, T0, E, post);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "cmpp: launch failure");
}
""",
])


def _pb_build(key, fn, kw):
    try:
        _PB_BUILD[key] = fn(**kw)
    except BaseException as e:  # re-raised (or handled by the layer's own fallback) at the join
        _PB_BUILD[key] = e


_pb_ths = [_pb_th.Thread(target=_pb_build, args=('_ext', load_inline, dict(name="okc_bf16_" + hashlib.sha256(CUDA_SRC.encode()).hexdigest()[:16], cpp_sources="void run(int64_t kind, int64_t cfg, torch::Tensor W, torch::Tensor x, torch::Tensor out, "
                "std::vector<int64_t> p);\nint64_t occ_clusters(int64_t smem, int64_t cs);\n"
                "std::vector<int64_t> telemetry(torch::Tensor buf, torch::Tensor big);", cuda_sources=CUDA_SRC, functions=["run", "occ_clusters", "telemetry"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3", "-std=c++20"], verbose=False))),
           _pb_th.Thread(target=_pb_build, args=('_r14f_ext', load_inline, dict(name='r14pool_65e4ffa1d94b', cpp_sources='void r14fresh_run(int64_t,torch::Tensor,torch::Tensor,torch::Tensor,std::vector<int64_t>);', cuda_sources=_ZBR_R14F_SRC, functions=['r14fresh_run'], extra_cflags=['-O3','-std=c++20'], extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a','-Xptxas','-v'], verbose=False))),
           _pb_th.Thread(target=_pb_build, args=('_c11_ext', load_inline, dict(name="c11pool_3140abe3f1db", cpp_sources="void c11p_run(int64_t,torch::Tensor,torch::Tensor,torch::Tensor,std::vector<int64_t>);", cuda_sources=_C11_SRC, functions=["c11p_run"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3", "-std=c++20"], verbose=False))),
           _pb_th.Thread(target=_pb_build, args=('_cmpp_ext', load_inline, dict(name="cmpp_5ffb41735a0e", cpp_sources="void cmpp_run(int64_t,torch::Tensor,torch::Tensor,torch::Tensor,std::vector<int64_t>);", cuda_sources=_CMPP_SRC, functions=["cmpp_run"], extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3", "-std=c++20"], verbose=False)))]
for _t in _pb_ths:
    _t.start()
"""Torch-only drop-in for the compressed (lossless 12-bit split-byte) small-m GEMV in cgemv_core.cu.txt (namespace okcc).

No ctypes / subprocess / file IO. The dispatcher calls
    okcc::launch<CFGS_C[i]>(cw.data.data_ptr(), x, out, params, stream)
with (i, params) = plan(cw, m, N).

Format: per BF16 weight the low byte (exponent bit 0 + 7 mantissa bits) is kept raw; the high byte (sign + exponent bits
7..1) becomes a 4-bit code = sign + 3-bit index into a per-matrix 8-entry table of exponent pairs. T[0] = 0 (pair 0 =
zeros / subnormals / lowest binade, encoded exactly) doubles as the escape: an escaped weight is stored as +0.0 and its
exact bf16 value is added by the kernel from a sparse per-plan list into the FP32 partials. T[1..7] = the 7 most
frequent nonzero pairs of the matrix, computed here (held-out weights adapt). Router: separate hi / lo tables.
"""
TILE_BYTES = 384
SMEM_LIMIT = 232448 - 1024
COMBOS = ((1, 8, 32), (2, 4, 16), (4, 2, 8), (8, 1, 4))
COMBOS8 = ((1, 8, 64), (2, 4, 32), (4, 2, 16), (8, 1, 8))
def _cfgs():
    c = []
    for nb in (1, 2, 4):
        for (g, wk, kc) in COMBOS:
            c.append((nb, g, wk, kc, False))
        c.append((nb, 1, 8, 32, True))
    for nb in (1, 2, 4):
        for (g, wk, kc) in COMBOS8:
            c.append((nb, g, wk, kc, False))
        c.append((nb, 1, 8, 64, True))
    return c
CFGS_C = _cfgs()
CFG_INDEX = {c: i for i, c in enumerate(CFGS_C)}
BEST = {
    (2304, 8192, 1): (2, 4, 16, 1, 72, None, 1, 10.53, 12.29),
    (2304, 8192, 8): (8, 1, 8, 4, 18, None, 1, 11.90, 12.48),
    (2304, 8192, 16): (8, 1, 8, 4, 18, None, 1, 13.54, 14.43),
    (4096, 8192, 1): (2, 4, 16, 1, 128, 8, 1, 14.34, 17.22),
    (4096, 8192, 8): (2, 4, 16, 1, 128, None, 4, 15.74, 18.94),
    (4096, 8192, 16): (2, 4, 16, 2, 64, None, 1, 18.82, 20.83),
    (8192, 4096, 16): (2, 4, 16, 1, 132, None, 1, 16.38, 19.07),
}
def m_bucket(m):
    for b in (1, 8, 16, 32):
        if m <= b:
            return b
    return None
def layouts(N, K):
    """(G, WK, KC) layouts that plan() may use for this matrix (encode each one used)."""
    return sorted({v[:3] for (n, k, _), v in BEST.items() if n == N and k == K})
def pack_normal(W, G, KC):
    N, K = W.shape
    NT, KT = N // 16, K // 16
    assert NT % G == 0 and KT % KC == 0
    v = W.reshape(NT // G, G, 2, 8, KT // KC, KC // 2, 4, 2, 2, 2)
    return v.permute(0, 4, 1, 5, 7, 3, 6, 8, 2, 9).contiguous().view(-1)
def pack_router_parts(hi, lo, G, KC):
    N, K = hi.shape
    NT, KT8 = N // 16, K // 8
    assert NT % G == 0 and KT8 % KC == 0
    v = torch.stack([hi, lo]).reshape(2, NT // G, G, 2, 8, KT8 // KC, KC // 4, 4, 4, 2)
    return v.permute(1, 5, 2, 6, 8, 4, 7, 0, 3, 9).contiguous().view(-1)
def router_split(W32):
    hi = W32.to(torch.bfloat16)
    lo = (W32 - hi.float()).to(torch.bfloat16)
    return hi, lo
def _table(pair):
    """pair: int32 tensor of exponent pairs (0..127). T[0] = 0, T[1..7] = the 7 most frequent nonzero pairs."""
    hist = torch.bincount(pair.flatten(), minlength=128).cpu()
    hist[0] = 0
    order = torch.argsort(hist, descending=True, stable=True).tolist()
    T = [0] + [p for p in order if hist[p] > 0][:7]
    for p in range(1, 128):
        if len(T) == 8:
            break
        if p not in T:
            T.append(p)
    lut = torch.full((128,), -1, dtype=torch.int32)
    for i, p in enumerate(T):
        lut[p] = i
    return T, lut.to(pair.device), hist
def _tword(T):
    return sum(int(v) << (8 * i) for i, v in enumerate(T))
def _s64(v):
    return v - (1 << 64) if v >= (1 << 63) else v
class CW:
    """Compressed weights of one matrix for one (G, WK, KC) fragment layout.
    .data uint8 [RB*CPG chunks * 12 KB], .ta / .tb table words, .esc / .eoff global escape list (sorted by (row block,
    chunk); CSR over RB*CPG) kept for tests; the kernel reads per-plan lists built by plan()."""
    def __init__(self, W, G, WK, KC, router=False):
        self.G, self.WK, self.KC, self.router = G, WK, KC, router
        parts = list(router_split(W)) if router else [W]
        N, K = parts[0].shape
        self.N, self.K = N, K
        ROWS, KPC = 16 * G, (8 * KC if router else 16 * KC)
        assert N % ROWS == 0 and K % KPC == 0 and KC % WK == 0 and (KC // WK) % 4 == 0
        RB, CPG, NWC, KCW = N // ROWS, K // KPC, G * WK, KC // WK
        self.RB, self.CPG = RB, CPG
        codes, lows, self.tables, self.hists = [], [], [], []
        er, ec, ev, ep = [], [], [], []
        for pi, P in enumerate(parts):
            b = P.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            pair = (b >> 8) & 0x7F
            T, lut, hist = _table(pair)
            idx = lut[pair.long()]
            esc = idx < 0
            r, c = esc.nonzero(as_tuple=True)
            er.append(r); ec.append(c); ev.append(b[r, c]); ep.append(torch.full_like(r, pi))
            b = torch.where(esc, torch.zeros_like(b), b)
            idx = torch.where(esc, torch.zeros_like(idx), idx)
            codes.append((idx | (((b >> 15) & 1) << 3)).to(torch.uint8))
            lows.append((b & 0xFF).to(torch.uint8))
            self.tables.append(T); self.hists.append(hist)
            del b, pair, idx, esc
        if router:
            cP = pack_router_parts(codes[0], codes[1], G, KC)
            lP = pack_router_parts(lows[0], lows[1], G, KC)
        else:
            cP, lP = pack_normal(codes[0], G, KC), pack_normal(lows[0], G, KC)
        del codes, lows
        cP = cP.view(RB, CPG, NWC, KCW, 32, 8).to(torch.int64)
        word = torch.zeros(cP.shape[:-1], dtype=torch.int64, device=cP.device)
        for e in range(8):
            ix, sg = cP[..., e] & 7, cP[..., e] >> 3
            if e < 4:
                word |= (ix << (4 * e)) | (sg << (8 * e + 7))
            else:
                word |= (ix << (16 + 4 * (e - 4))) | (sg << (8 * (e - 4) + 3))
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        del cP
        low_b = lP.view(RB, CPG, NWC, KCW // 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(
            RB, CPG, NWC, KCW // 2 * 512)
        code_b = word.view(RB, CPG, NWC, KCW // 4, 4, 32).permute(0, 1, 2, 3, 5, 4).contiguous().view(
            torch.uint8).reshape(RB, CPG, NWC, KCW // 4 * 512)
        self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
        del lP, word, low_b, code_b
        r, c, v, p = torch.cat(er), torch.cat(ec), torch.cat(ev), torch.cat(ep)
        key = (r // ROWS) * CPG + c // KPC
        order = torch.argsort(key, stable=True)
        r, c, v, p, key = r[order], c[order], v[order], p[order], key[order]
        self.er, self.ec, self.ev, self.ep = r, c, v, p
        ex = (c | ((r % ROWS) << 16) | (p << 31)).to(torch.int64)
        ex = torch.where(ex >= 2 ** 31, ex - 2 ** 32, ex).to(torch.int32)
        self.esc = torch.stack([ex, v.to(torch.int32)], dim=1).contiguous()
        if self.esc.shape[0] == 0:
            self.esc = torch.zeros((1, 2), dtype=torch.int32, device=W.device)
        cnt = torch.bincount(key, minlength=RB * CPG)
        self.eoff = torch.cat([torch.zeros(1, dtype=torch.int64, device=W.device), cnt.cumsum(0)]).to(torch.int32)
        self.n_esc = int(r.shape[0])
        self.n_w = N * K * len(parts)
        self.ta = _tword(self.tables[0])
        self.tb = _tword(self.tables[-1])
        total_bytes = self.data.numel() + self.n_esc * 8 + self.eoff.numel() * 4
        self.bits_per_weight = total_bytes * 8 / self.n_w
        self.esc_rate = self.n_esc / self.n_w
        self._esc_cache = {}
    def stats(self):
        return (f"G{self.G}W{self.WK}K{self.KC} {self.data.numel() / 2 ** 20:.2f} MiB + {self.n_esc} escapes "
                f"({100 * self.esc_rate:.4f}%) = {self.bits_per_weight:.3f} bits/w, tables "
                + " / ".join("[" + ",".join(f"{v:#04x}" for v in T) + "]" for T in self.tables))
def encode(W, G, WK, KC, router=False):
    return CW(W, G, WK, KC, router)
DEBUG_NOESC = False
def plan_escapes(cw, N, ROWS, CPG, S, CPC, ncl, KPC, grid):
    """Escape list for one launch plan: [grid][nslot][32] uint2, CTA = cl*S + s, lane = row % 32 (exclusive owner of
    its rows in the escape partials). x = k_local | row << 16 | rbl << 23 | pad << 30 | lo << 31, y = bf16 bits."""
    key0 = (N, ROWS, CPG, S, CPC, ncl, KPC, grid, DEBUG_NOESC)
    if key0 in cw._esc_cache:
        return cw._esc_cache[key0]
    r, c, v, p = cw.er, cw.ec, cw.ev, cw.ep
    if DEBUG_NOESC:
        r, c, v, p = r[:0], c[:0], v[:0], p[:0]
    keep = r < N
    r, c, v, p = r[keep], c[keep], v[keep], p[keep]
    dev = cw.data.device
    PAD = 0x40000000
    if r.numel() == 0:
        e = torch.zeros((grid, 1, 32, 2), dtype=torch.int64, device=dev)
        e[..., 0] = PAD
        res = (e.to(torch.int32).view(-1, 2).contiguous(), 1)
        cw._esc_cache[key0] = res
        return res
    rb, rowl = r // ROWS, r % ROWS
    s = (c // KPC) // CPC
    cl, rbl = rb % ncl, rb // ncl
    assert int(rbl.max()) < 128
    cta = cl * S + s
    kl = c - s * CPC * KPC
    lane = rowl % 32
    key = cta * 32 + lane
    order = torch.argsort(key, stable=True)
    key, kl, rowl, rbl, v, p, cta, lane = (t[order] for t in (key, kl, rowl, rbl, v, p, cta, lane))
    n = key.numel()
    first = torch.searchsorted(key, key, right=False)
    slot = torch.arange(n, device=dev) - first
    nslot = int(slot.max()) + 1
    X = torch.full((grid, nslot, 32), PAD, dtype=torch.int64, device=dev)
    Y = torch.zeros((grid, nslot, 32), dtype=torch.int64, device=dev)
    X[cta, slot, lane] = kl | (rowl << 16) | (rbl << 23) | (p << 31)
    Y[cta, slot, lane] = v.to(torch.int64)
    X = torch.where(X >= 2 ** 31, X - 2 ** 32, X)
    res = (torch.stack([X, Y], dim=-1).to(torch.int32).view(-1, 2).contiguous(), nslot)
    cw._esc_cache[key0] = res
    return res
def _al(v, a):
    return (v + a - 1) // a * a
def make_params(cw, m, S=1, ncl=None, stages=None, N=None, xgroups=1, num_sms=132):
    """-> (cfg index into CFGS_C, params list exactly as okcc::launch reads it, desc, smem). Raises AssertionError
    for an invalid config. N < cw.N: the first N rows (unpooler slice) of the same compressed matrix."""
    G, WK, KC, router = cw.G, cw.WK, cw.KC, cw.router
    N, K = (N or cw.N), cw.K
    assert N <= cw.N and N % (16 * G) == 0 and 1 <= m <= 32
    nb = next(v for v in (1, 2, 4) if 8 * v >= m)
    cfg = CFG_INDEX[(nb, G, WK, KC, router)]
    tok = nb * 8
    m_eff = min(m, tok)
    NT = N // 16
    KT = K // 8 if router else K // 16
    assert NT % G == 0 and KT % (KC * S) == 0 and (16 * G) % S == 0
    CPG = KT // KC
    RB = NT // G
    CPC = CPG // S
    XU = KC if router else 2 * KC
    KRU = CPC * XU
    RSU = KRU + ((4 - KRU % 8) % 8)
    ROWS, RS = 16 * G, 16 * G + 4
    ncl = min(RB, ncl or max(1, num_sms // S))
    RBmax = -(-RB // ncl)
    chunk = G * KC * TILE_BYTES
    xs_bytes = m_eff * RSU * 16
    red_bytes = WK * tok * RS * 4
    recv_bytes = RBmax * tok * ROWS * 4 if S > 1 else 0
    assert RBmax <= 127, "row block index has 7 bits in the escape list"
    esc, nslot = plan_escapes(cw, N, ROWS, CPG, S, CPC, ncl, (8 if router else 16) * KC, ncl * S)
    esc_bytes = RBmax * m_eff * ROWS * 4
    fixed = xs_bytes + red_bytes + recv_bytes + esc_bytes + RBmax * 8 + 96
    st = stages or 16
    while st > 2 and st * (chunk + 16) + fixed > SMEM_LIMIT:
        st -= 1
    xs_off = st * chunk
    red_off = _al(xs_off + xs_bytes, 16)
    recv_off = _al(red_off + red_bytes, 16)
    esc_off = _al(recv_off + recv_bytes, 16)
    bar_off = _al(esc_off + esc_bytes, 16)
    smem = bar_off + (2 * st + RBmax) * 8
    assert smem <= SMEM_LIMIT, smem
    grid = ncl * S
    params = [m, N, K, CPG, S, RB, RBmax, RSU, st, xs_off, red_off, recv_off, bar_off, smem, grid, 0,
              _s64(cw.ta), _s64(cw.tb), esc.data_ptr(), nslot, esc_off, xgroups]
    desc = f"G{G}W{WK}K{KC}S{S}c{ncl}st{st}" + (f"x{xgroups}" if xgroups > 1 else "")
    return cfg, params, desc, smem
def plan(cw, m, N=None):
    """(cfg index into CFGS_C, params) for x [m, K] @ W[:N].T with this compressed matrix, or None when compressed is
    not the measured winner for (N, K, m) with this layout (then use the uncompressed v2)."""
    N = N or cw.N
    mb = m_bucket(m)
    if mb is None:
        return None
    b = BEST.get((N, cw.K, mb))
    if b is None or b[:3] != (cw.G, cw.WK, cw.KC):
        return None
    G, WK, KC, S, ncl, stages, xg = b[:7]
    cfg, params, _, _ = make_params(cw, m, S=S, ncl=ncl, stages=stages, N=N, xgroups=xg)
    return cfg, params
C_COMPILED = {tuple(c): i for i, c in enumerate(KINDS.get("c", []))}
"""Torch-only glue for the wgmma swap-AB GEMM (wg_core.cu.txt, namespace okcwg) in a load_inline submission.

    CFGS_W                 list of (NWG, BN, KPS): instantiate okcwg::launch<NWG, BN, KPS> in exactly this order.
    CFGS_R                 router instances (NWG, BN, KPS, NA=2): okcwg::launch<NWG, BN, KPS, 2>, same calling convention,
                           out is FP32 [m, N]; Wp = rpack(W32) (BF16 hi/lo pair tiles); plan with rplan(N, K, m).
    wpack(W)                W [N, K] bf16 -> packed bf16 tensor (lossless permutation; prepare() time).
    wplan(N, K, m)          -> (index into CFGS_W, params) or None (keep cuBLAS / the GEMV path).
                           params = python ints exactly as launch<> reads p[0..8]:
                           [m, N, K, S, stages, dyn_smem_bytes, grid, 0 (dbg ptr), TS]
Call: okcwg::launch<CFGS_W[i]>(Wp, x, out, params, stream) with x [m, K] bf16 contiguous, out [m, N] bf16
contiguous (fully written by the kernel, no zero-init needed), Wp = wpack(W). Graph-capturable (no host sync; the
x tensor map is encoded on the host per call from the pointer). Requires N % 64 == 0, K % 64 == 0, 1 <= m <= 256.

Selection rule (from cold-L2 CUDA-graph timings on an H200 vs cuBLAS, see RESULTS.md):
  - the kernel streams W once; it wins or ties while the layer is HBM-bound: K >= 1024 for m <= 64, K >= 2048
    above that (o-like short-K layers lose at m >= 96), and m <= 192 unless the grid is small (< 120 CTAs);
  - m <= 8 is left to the GEMV path, m > 192 to cuBLAS / the 2-warpgroup variant.
  - one consumer warpgroup (BM = 64 weight rows per CTA), BN = m rounded up to 8 (<= 64) or 16, KPS = k blocks
    per stage (4 for BN <= 32, 2 up to 160, else 1), split-K S = min(3, 132 // (N / 64)) as a thread-block cluster
    (S <= 3 keeps every cluster co-resident at ~200 KB smem).
"""
SMEM_MAX = 232448
_BN_SMALL = [16, 24, 32, 40, 48, 56, 64]
_BN_MID = [80, 96, 112, 128, 144, 160, 176, 192]
def _kps(bn):
    return 4 if bn <= 32 else (2 if bn <= 160 else 1)
CFGS_W = [(1, bn, _kps(bn)) for bn in _BN_SMALL + _BN_MID]
_IDX = {c: i for i, c in enumerate(CFGS_W)}
def wpack(W):
    """[N, K] bf16 -> [N/64][K/64][64][64] bf16 smem images, 16-byte chunk c of row r at chunk c ^ (r % 8)."""
    N, K = W.shape
    assert W.dtype == torch.bfloat16 and N % 64 == 0 and K % 64 == 0
    NT, KB = N // 64, K // 64
    v = W.contiguous().view(NT, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=W.device)
    idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] % 8)
    return v[:, :, r[:, None], idx, :].contiguous().view(-1)
def _stage_bytes(nwg, bn, kps):
    return kps * (nwg * 8192 + bn * 128)
def _epi_bytes(nwg, bn, S):
    capj = -(-(bn // 8) // S)
    return (S if S > 1 else 0) * capj * 4 * nwg * 512 + capj * 8 * (64 * nwg + 8) * 2
def wplan(N, K, m):
    if m < 9 or m > 192 or N % 64 or K % 64 or K < 1024:
        return None
    if K < 2048 and m > 64:
        return None
    nwg = 1
    bn = 8 * (-(-m // 8)) if m <= 64 else 16 * (-(-m // 16))
    cfg = (nwg, bn, _kps(bn))
    if cfg not in _IDX:
        return None
    tiles = N // 64
    KB = K // 64
    S = max(1, min(3, 132 // tiles))
    while S > 1 and KB // S < 8:
        S -= 1
    grid = tiles * S
    if m > 160 and grid < 120:
        return None
    sb = _stage_bytes(*cfg)
    stages = (SMEM_MAX - 1024 - 64) // (sb + 16)
    if stages < 2 or stages * sb < _epi_bytes(nwg, bn, S):
        return None
    smem = 1024 + stages * sb + 16 * stages
    return _IDX[cfg], [m, N, K, S, stages, smem, grid, 0, 1]
_RBN_K2 = [16, 24, 32, 40, 48, 56, 64]
_RBN_K1 = [80, 96, 112, 128]
CFGS_R = [(1, bn, 2, 2) for bn in _RBN_K2] + [(1, bn, 1, 2) for bn in _RBN_K1]
_RIDX = {c: i for i, c in enumerate(CFGS_R)}
def rpack(W32):
    """FP32 [N, K] -> hi = bf16(W), lo = bf16(W - hi); [N/64][K/64][2][64][64] bf16 smem images."""
    hi = W32.to(torch.bfloat16)
    lo = (W32.float() - hi.float()).to(torch.bfloat16)
    N, K = W32.shape
    ph = wpack(hi).view(N // 64, K // 64, 1, 64 * 64)
    pl = wpack(lo).view(N // 64, K // 64, 1, 64 * 64)
    return torch.cat([ph, pl], dim=2).contiguous().view(-1)
def rplan(N, K, m):
    """Router plan: 64-row hi/lo tiles, token tiles TS = 2 (BN = ceil(m/2) rounded up to an instance), split-K S = 8
    as one thread-block cluster (st.async + mbarrier reduction into the owner CTA), full smem (1 CTA per SM).
    Measured (pod 2, cold-L2 graph): m=17-64 5.9-6.2 us, m=128 7.2, m=256 ~10.7 vs 9.7-11.5 for cat-cuBLAS+add."""
    if m < 17 or m > 256 or N % 64 or K % 64 or K // 64 < 16:
        return None
    ts = 2
    half = -(-m // ts)
    cfg = None
    for c in CFGS_R:
        if c[1] >= half:
            cfg = c
            break
    if cfg is None:
        return None
    _, bn, kps, _ = cfg
    S = 8
    sb = kps * (8192 * 2 + bn * 128)
    capj = -(-(bn // 8) // S)
    recv = S * capj * 4 * 512 + 64
    stages = (SMEM_MAX - 1024 - recv) // (sb + 16)
    if stages < 2:
        return None
    smem = 1024 + stages * sb + 16 * stages + recv
    grid = (N // 64) * ts * S
    return _RIDX[cfg], [m, N, K, S, stages, smem, grid, 0, ts | (1 << 16)]
W_COMPILED = {tuple(c): i for i, c in enumerate(KINDS.get("w", []))}
"""Torch-only glue for lane bigover's cw2 kernel (cw2_core.cu.txt, namespace okccw, same launch<1, BN, KPS> and the
same 12 params as agents/cwgmma, so the submission template's kind-3 path is unchanged).

    cw_CFGS_CW                 list of (NWG=1, BN, KPS): instantiate okccw::launch<NWG, BN, KPS> in exactly this order.
    cw_encode(W)               W [N, K] bf16 -> cw_CWEnc (prepare() time, lossless; holds every device buffer).
    cw_plan(enc, N, K, m)      -> (index into cw_CFGS_CW, params) or None.
                            params = [m, N, K, S, stages, dyn_smem_bytes, grid, 0 (dbg ptr), TS, table word,
                                      escape lists ptr, wcap]
IMPORTANT (graph capture): the first cw_plan() for a layer and split S builds that layer's escape lists (torch ops, a
host sync). Call cw_plan() for every m you will serve at prepare() time; later calls hit the cache, allocate nothing.

Weight format and layout: identical to agents/cwgmma/cwsub.py (agent C's lossless 12-bit split-byte BF16 laid out as
wgmma RS A fragments, [N/64][K/64][4 warps][1536 B]); the encoder below is a verbatim copy.

Escapes (exponent pair not in the 8-entry table, ~0.04-0.055 % of the weights) decode to +0.0; their exact values are
added by the CTA's 4 escape helper warps (helper w covers the rows of consumer warp w, accumulating in registers in
the wgmma fragment layout; merged into the result once at the end): per CTA and warp w a k-sorted list of
(k_local | rr << 24, fp32 bits) with rr = row - 16 w within the CTA's 64-row tile, k_local = k - 64 kb_lo(split),
ended and padded by k_local = 0xFFFFF. Layout [grid][4][wcap] uint2, CTA = (rt * TS + tb) * S + s.
"""
cw_SMEM_MAX = 232448
cw_CTILE = 6144
cw__BN = [8, 16, 24, 32, 40, 48, 56, 64]
def cw__kps(bn):
    return 4 if bn <= 56 else 2
cw_CFGS_CW = [(1, bn, cw__kps(bn)) for bn in cw__BN]
cw__IDX = {c: i for i, c in enumerate(cw_CFGS_CW)}
def cw__table(pair):
    """pair: int32 tensor of exponent pairs (0..127). T[0] = 0, T[1..7] = the 7 most frequent nonzero pairs."""
    hist = torch.bincount(pair.flatten(), minlength=128).cpu()
    hist[0] = 0
    order = torch.argsort(hist, descending=True, stable=True).tolist()
    T = [0] + [p for p in order if hist[p] > 0][:7]
    for p in range(1, 128):
        if len(T) == 8:
            break
        if p not in T:
            T.append(p)
    lut = torch.full((128,), -1, dtype=torch.int32)
    for i, p in enumerate(T):
        lut[p] = i
    return T, lut.to(pair.device)
def cw__frag(t, N, K):
    """[N, K] -> [N/64, K/64, 4 warps, 4 slabs, 32 lanes, 8 elements] in the wgmma register-A fragment order."""
    v = t.reshape(N // 64, 4, 2, 8, K // 64, 4, 2, 4, 2)
    return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).reshape(N // 64, K // 64, 4, 4, 32, 8)
class cw_CWEnc:
    """Compressed weights of one BF16 matrix: .data uint8 [N/64 * K/64 * 6144], .tword (table T as one 64-bit word),
    raw escape coordinates (.er, .ec, .ev) and per-split escape lists (built lazily, cached: params hold raw ptrs)."""
    def __init__(self, W):
        assert W.dtype == torch.bfloat16 and W.dim() == 2
        N, K = W.shape
        assert N % 64 == 0 and K % 64 == 0
        self.N, self.K = N, K
        b = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        pair = (b >> 8) & 0x7F
        T, lut = cw__table(pair)
        self.T = T
        idx = lut[pair.long()]
        esc = idx < 0
        r, c = esc.nonzero(as_tuple=True)
        self.er, self.ec, self.ev = r.to(torch.int64), c.to(torch.int64), b[r, c].to(torch.int64)
        b = torch.where(esc, torch.zeros_like(b), b)
        idx = torch.where(esc, torch.zeros_like(idx), idx)
        code = (idx | (((b >> 15) & 1) << 3)).to(torch.int64)
        low = (b & 0xFF).to(torch.uint8)
        del pair, esc
        cF = cw__frag(code, N, K)
        word = torch.zeros(cF.shape[:-1], dtype=torch.int64, device=W.device)
        for e in range(8):
            ix, sg = cF[..., e] & 7, cF[..., e] >> 3
            if e < 4:
                word |= (ix << (4 * e)) | (sg << (8 * e + 7))
            else:
                word |= (ix << (16 + 4 * (e - 4))) | (sg << (8 * (e - 4) + 3))
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        del cF, code
        RT, KB = N // 64, K // 64
        lF = cw__frag(low, N, K)
        low_b = lF.reshape(RT, KB, 4, 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(RT, KB, 4, 1024)
        code_b = word.permute(0, 1, 2, 4, 3).contiguous().view(torch.uint8).reshape(RT, KB, 4, 512)
        self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
        del lF, low_b, code_b, word
        self.tword = sum(int(v) << (8 * i) for i, v in enumerate(T))
        self.n_esc = int(r.numel())
        self.bits_per_weight = (self.data.numel() + 8 * self.n_esc) * 8 / (N * K)
        self._esc = {}
    def escapes(self, S, TS=1):
        """(lists [grid * 4 * wcap, 2] int32, wcap) for split-K S and TS token tiles (see the module doc)."""
        key0 = (S, TS)
        if key0 in self._esc:
            return self._esc[key0]
        N, K = self.N, self.K
        KB = K // 64
        RT = N // 64
        dev = self.data.device
        r, c, v = self.er, self.ec, self.ev
        rt, rl = r // 64, r % 64
        w, rr = rl // 16, rl % 16
        kb = c // 64
        s = ((kb + 1) * S - 1) // KB
        kb_lo = (s * KB) // S
        kl = c - 64 * kb_lo
        nkeys = RT * S * 4
        key = (rt * S + s) * 4 + w
        order = torch.argsort(key * K + kl, stable=True)
        key, kl, rr, v = key[order], kl[order], rr[order], v[order]
        cnt = torch.bincount(key, minlength=nkeys) if key.numel() else torch.zeros(nkeys, dtype=torch.int64,
                                                                                    device=dev)
        wcap = int(cnt.max()) + 1 if cnt.numel() else 1
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(key.numel(), device=dev) - start[key]
        blk = torch.zeros((nkeys, wcap, 2), dtype=torch.int64, device=dev)
        blk[..., 0] = 0xFFFFF
        blk[key, pos, 0] = kl | (rr << 24)
        blk[key, pos, 1] = v << 16
        blk = blk.view(RT, 1, S, 4, wcap, 2).expand(RT, TS, S, 4, wcap, 2).reshape(-1, 2)
        blk = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32).contiguous()
        res = (blk, wcap)
        self._esc[key0] = res
        return res
    def stats(self):
        return (f"{self.data.numel() / 2 ** 20:.2f} MiB + {self.n_esc} escapes ({100 * self.n_esc / (self.N * self.K):.4f}%)"
                f" = {self.bits_per_weight:.3f} bits/w, T = [" + ",".join(f"{v:#04x}" for v in self.T) + "]")
def cw_encode(W):
    return cw_CWEnc(W)
def cw_stage_bytes(bn, kps):
    return kps * (cw_CTILE + bn * 128)
cw_NWGC = 2
def cw_fixed_bytes(bn, S, wcap):
    """everything but the ring: alignment slack, split-K receive buffer, escape lists, barrier tail (the end-of-kernel
    partials and transpose staging reuse the consumed ring)"""
    nj = bn // 8
    capj = -(-nj // S)
    return 1024 + (S * capj * 2048 if S > 1 else 0) + 32 * wcap + 8
def cw_make_params(enc, m, cfg, S, stages=None, TS=1):
    """-> params list for okccw::launch<cfg> (cw2) or raises AssertionError."""
    nwg, bn, kps = cfg
    N, K = enc.N, enc.K
    assert nwg == 1 and bn * TS >= m and N % 64 == 0 and K % 64 == 0 and (K // 64) // S >= 1
    sb = cw_stage_bytes(bn, kps)
    blk, wcap = enc.escapes(S, TS)
    fixed = cw_fixed_bytes(bn, S, wcap)
    st_max = (cw_SMEM_MAX - fixed) // (sb + 16)
    st = min(stages or st_max, st_max)
    assert st >= 2 and st * sb >= cw_NWGC * bn * 256 + 4 * bn * 48, "ring too small"
    smem = fixed + st * (sb + 16)
    assert smem <= cw_SMEM_MAX
    grid = (N // 64) * TS * S
    return [m, N, K, S, st, smem, grid, 0, TS, enc.tword - (1 << 64) if enc.tword >= (1 << 63) else enc.tword,
            blk.data_ptr(), wcap]
def cw_default_cfg(m):
    bn = 8 * (-(-m // 8))
    return (1, bn, cw__kps(bn))
def cw_split_for(N, K):
    """s15's rule (agent W): S = min(3, 132 // row tiles), keeping >= 8 k-blocks per split"""
    tiles = N // 64
    KB = K // 64
    S = max(1, min(3, 132 // tiles))
    while S > 1 and KB // S < 8:
        S -= 1
    return S
def cw_plan(enc, N, K, m, m_min=1):
    """cw2 for 1 <= m <= 64 on the big layers (K >= 4096). m > 64 -> None (x traffic per byte of weights dominates).
    m_min lets the caller keep another path for small m."""
    if m < max(1, m_min) or m > 64 or N != enc.N or K != enc.K or N % 64 or K % 64 or K < 4096:
        return None
    if enc.bits_per_weight > 12.6:
        return None
    cfg = cw_default_cfg(m)
    if cfg not in cw__IDX:
        return None
    S = cw_split_for(N, K)
    if enc.escapes(S)[1] > 1024:
        return None
    try:
        params = cw_make_params(enc, m, cfg, S)
    except AssertionError:
        return None
    return cw__IDX[cfg], params
CW_COMPILED = {tuple(c): i for i, c in enumerate(KINDS.get("cw", []))}
V2_ID = {tuple(c): i for i, c in enumerate(KINDS["v2"])}
SMEM_LIMIT_V2 = 232448 - 1024
def v2_pack_normal(W, G, KC):
    """Fragment-order repack (lossless permutation): chunk = G n-tiles x KC k-tiles, lane-contiguous 16-B A fragments,
    k permuted so each lane's B fragment run is 16-B pieces 4a+t of the chunk."""
    N, K = W.shape
    NT, KT = N // 16, K // 16
    v = W.reshape(NT // G, G, 2, 8, KT // KC, KC // 2, 4, 2, 2, 2)
    return v.permute(0, 4, 1, 5, 7, 3, 6, 8, 2, 9).contiguous().view(-1)
def v2_pack_router(W32, G, KC):
    """FP32 router as BF16 hi + lo in the A columns 2t+h (hi) and 2t+8+h (lo) of the same k (x reused, one MMA)."""
    hi = W32.to(torch.bfloat16)
    lo = (W32 - hi.float()).to(torch.bfloat16)
    N, K = W32.shape
    NT, KT8 = N // 16, K // 8
    v = torch.stack([hi, lo]).reshape(2, NT // G, G, 2, 8, KT8 // KC, KC // 4, 4, 4, 2)
    return v.permute(1, 5, 2, 6, 8, 4, 7, 0, 3, 9).contiguous().view(-1)
def _al16(v):
    return (v + 15) // 16 * 16
def v2_params(N, K, m, G, WK, KC, router, S, ncl, xgroups=1):
    nb = (m + 7) // 8
    cfg = V2_ID.get((nb, G, WK, KC, router))
    if cfg is None:
        return None
    tok = nb * 8
    m_eff = min(m, tok)
    NT = N // 16
    KT = K // 8 if router else K // 16
    if NT % G or KT % (KC * S) or (16 * G) % S:
        return None
    CPG = KT // KC
    RB = NT // G
    CPC = CPG // S
    XU = KC if router else 2 * KC
    KRU = CPC * XU
    RSU = KRU + ((4 - KRU % 8) % 8)
    ROWS, RS = 16 * G, 16 * G + 4
    ncl = min(RB, ncl)
    RBmax = -(-RB // ncl)
    xs_bytes = m_eff * RSU * 16
    red_bytes = WK * tok * RS * 4
    recv_bytes = RBmax * tok * ROWS * 4 if S > 1 else 0
    fixed = xs_bytes + red_bytes + recv_bytes + RBmax * 8 + 64
    st = 12
    while st > 2 and st * (16384 + 16) + fixed > SMEM_LIMIT_V2:
        st -= 1
    xs_off = st * 16384
    red_off = _al16(xs_off + xs_bytes)
    recv_off = _al16(red_off + red_bytes)
    bar_off = _al16(recv_off + recv_bytes)
    smem = bar_off + (2 * st + RBmax) * 8
    if smem > SMEM_LIMIT_V2 or st < 3:
        return None
    return cfg, [m, N, K, CPG, S, RB, RBmax, RSU, st, xs_off, red_off, recv_off, bar_off, smem, ncl * S, 0, xgroups]
def v2_choose(N, K, m, router):
    """(G, WK, KC, S, ncl, xgroups) for the uncompressed GEMV, or None to use another path. From H200 sweeps."""
    if m > 32 or N % 16 or K % 512:
        return None
    NT = N // 16
    if router:
        if m <= 8:
            return (1, 8, 32, 4, 16, 1)
        return (2, 4, 16, 8, 8, 1) if NT % 2 == 0 and (K // 8) % 128 == 0 else None
    if K <= 1024:
        return None
    if m <= 8:
        rows_target = 132
        big_x = m * K * 2 >= 96 * 1024
        if big_x and NT >= 2 * rows_target - 8 and (K // 16) % 32 == 0:
            return (1, 8, 32, 1, min(NT, rows_target), 2)
        for (G, WK, KC) in ((2, 4, 16), (4, 2, 8), (1, 8, 32)):
            if NT % G == 0 and (K // 16) % KC == 0 and 64 <= NT // G <= 2 * rows_target:
                return (G, WK, KC, 1, min(NT // G, rows_target), 2 if big_x else 1)
        return (1, 8, 32, 1, min(NT, 132), 2 if big_x else 1) if (K // 16) % 32 == 0 else None
    return None
SK_ID = {tuple(c): i for i, c in enumerate(KINDS.get("sk", []))}
SK_SMEM_LIMIT = 232448 - 1024
SK_ESC_MAX = 2048
SK_TABLE = {
    ("router", 1): (1, 2, 4, 16, True, 8, 8, False),
    ("router", 2): (2, 1, 8, 32, True, 4, 8, False),
    ("slice", 1): (1, 1, 8, 32, False, 2, 4, False),
    ("o", 1): (1, 4, 4, 16, False, 1, 4, True),
}
SK_M_MAX = {"router": 16, "slice": 8, "o": 8}
def sk_smem(NB, G, WK, KC, router, S, CPC, comp):
    """Shared memory of okcsk::launch<...> (mirrors Cfg::SMEM in the core)."""
    XU = KC if router else 2 * KC
    NU = CPC * XU
    RSU = NU + ((4 - NU % 8) % 8)
    ROWS, TOK = 16 * G, 8 * NB
    return (CPC * G * KC * (384 if comp else 512) + TOK * RSU * 16 + WK * TOK * (ROWS + 4) * 4
            + (S * TOK * (ROWS // S) * 4 if S > 1 else 0) + (SK_ESC_MAX if comp else 0) + (CPC + 3) * 8)
def sk_class(N, K, router):
    if router and K == 8192:
        return "router"
    if not router and N == 1024 and K == 4096:
        return "slice"
    if not router and K == 1024:
        return "o"
    return None
def sk_choose(N, K, m, router):
    """Config tuple of the small GEMV for x [m, K] @ W[:N].T, or None (another path). The smallest table entry whose
    8-token blocks cover m (tokens beyond m are masked in the kernel).
    Measured on H200 (cold-L2 CUDA-graph replay, judge order, same run as s15):
      router m=1 5.86 -> 3.58, m=8 6.21 -> 3.84, m=16 6.78 -> 4.32; slice m=1 4.77 -> 3.39, m=8 5.54 -> 4.06;
      o (compressed) m=1 6.08 -> 5.09, m=4 5.79 -> 5.12, m=8 5.98 -> 5.50 (m >= 16 loses to cuBLAS)."""
    cls = sk_class(N, K, router)
    if cls is None or m < 1 or m > SK_M_MAX[cls]:
        return None
    nb = (m + 7) // 8
    for NB in (1, 2, 4):
        c = SK_TABLE.get((cls, NB)) if NB >= nb else None
        if c is None:
            continue
        _, G, WK, KC, R, S, CPC, comp = c
        KT = K // 8 if R else K // 16
        if N % (16 * G) or KT != KC * S * CPC or sk_smem(*c) > SK_SMEM_LIMIT or tuple(c) not in SK_ID:
            return None
        return c
    return None
def sk_escape_blocks(cw, n, G, S, CPC, router):
    """Per-CTA escape blocks of the compressed small GEMV: int32 [grid][EB / 4] = u16 off[ROWS + 1] (row CSR of this
    CTA's escaped weights) | u32 entries (k_local | bf16 bits << 16). Returns (tensor, EB) or None when too many."""
    ROWS = 16 * G
    KS = CPC * (8 if router else 16) * cw.KC
    dev = cw.data.device
    keep = cw.er < n
    r, c, v = cw.er[keep].long(), cw.ec[keep].long(), cw.ev[keep].long() & 0xFFFF
    grid = (n // ROWS) * S
    key = ((r // ROWS) * S + c // KS) * ROWS + r % ROWS
    order = torch.argsort(key, stable=True)
    key, kl, v = key[order], (c % KS)[order], v[order]
    cnt = torch.bincount(key, minlength=grid * ROWS).view(grid, ROWS)
    per = cnt.sum(1)
    hdr = ((ROWS + 1) * 2 + 3) // 4 * 4
    EB = (hdr + 4 * int(per.max()) + 15) // 16 * 16
    if EB > SK_ESC_MAX:
        return None
    off = torch.zeros((grid, ROWS + 2), dtype=torch.int64, device=dev)
    off[:, 1:ROWS + 1] = cnt.cumsum(1)
    words = torch.zeros((grid, EB // 4), dtype=torch.int64, device=dev)
    words[:, : (ROWS + 2) // 2] = off[:, 0::2] | (off[:, 1::2] << 16)
    cta = key // ROWS
    start = torch.cumsum(per, 0) - per
    pos = torch.arange(key.numel(), device=dev) - start[cta]
    words[cta, hdr // 4 + pos] = kl | (v << 16)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous(), EB
def sk_key(layer, n, c):
    """State key of a config's weights: the v2 pack depends on (G, KC) only; the compressed layout also on WK (warp
    groups) and its escape blocks on the K split (S, CPC)."""
    NB, G, WK, KC, R, S, CPC, comp = c
    return (layer, n, G, KC, WK, S, CPC, True) if comp else (layer, n, G, KC, False)
def sk_params(state, layer, n, K, m, c):
    """(weights tensor, params) for okcsk::launch with config c, or None (pack or escape table missing)."""
    NB, G, WK, KC, R, S, CPC, comp = c
    grid = (n // (16 * G)) * S
    e = state["skp"].get(sk_key(layer, n, c))
    if e is None:
        return None
    if not comp:
        return e, [m, n, K, grid, 0]
    cw, esc, EB = e
    return cw.data, [m, n, K, grid, 0, _s64(cw.ta), _s64(cw.tb), esc.data_ptr(), EB]
def sk_prepare(state, name, W, n):
    """Packs (and for the compressed variant the 12-bit encoding + escape blocks) for every config sk_choose uses."""
    router = name == "router"
    N, K = W.shape
    for m in range(1, 17):
        c = sk_choose(n, K, m, router)
        if c is None:
            continue
        NB, G, WK, KC, R, S, CPC, comp = c
        key = sk_key(name, n, c)
        if key in state["skp"]:
            continue
        Wn = W if n == N else W[:n].contiguous()
        if not comp:
            state["skp"][key] = v2_pack_router(Wn, G, KC) if router else v2_pack_normal(Wn, G, KC)
            continue
        cw = encode(Wn, G, WK, KC, router)
        blocks = sk_escape_blocks(cw, n, G, S, CPC, router) if cw.bits_per_weight <= 12.5 else None
        if blocks is not None:
            state["skp"][key] = (cw, blocks[0], blocks[1])
SKR_ID = {tuple(c): i for i, c in enumerate(KINDS.get("skr", []))}
def skr_choose(N, K, m):
    """(NB, G, WK, KC, S, CPC) of okcskr::launch for the router x [m, K] @ W.T (FP32 out), or None.
    Like the small GEMV, but thread 0 requests x as one 2-D TMA box per chunk, interleaved with the weight chunks, so
    the weight stream starts at entry for any m (no per-token x loop). Measured on H200 (judge order, same run):
    router m=24 5.73 / 5.66 -> 4.70 / 4.70, m=32 5.73 / 5.60 -> 4.80 / 4.67 (s18: agent W's wgmma router)."""
    if m < 17 or m > 32:
        return None
    c = (4, 2, 4, 16, 8, 8)
    NB, G, WK, KC, S, CPC = c
    if N % (16 * G) or K != 8 * KC * S * CPC or tuple(c) not in SKR_ID:
        return None
    return c
WR_ID = {tuple(c): i for i, c in enumerate(KINDS.get("wr", []))}
def wr_plan(state, N, K, m):
    """(cfg index, params) of okcwr::launch (agent W's hi/lo wgmma mainloop, split-K over Q = 8 CTAs per tile without
    clusters, partials added with red.global.add.v4.f32 into the output each CTA zeroed at entry) or None.
    Measured on H200 (judge order, same run as s18): router m=160 8.77 -> 8.10, m=192 9.28 -> 7.87,
    m=224 10.11 -> 9.02, m=256 10.66 -> 8.77 (m=128 ties agent W's cluster kernel, so it starts at 129)."""
    cfg = (1, 64, 2, 2)
    if m < 129 or m > 256 or N % 64 or K % 64 or tuple(cfg) not in WR_ID or "wr_cnt" not in state:
        return None
    _, bn, kps, _ = cfg
    Q, ts = 8, -(-m // bn)
    if (K // 64) % Q:
        return None
    sb = kps * (8192 * 2 + bn * 128)
    nst = -(-((K // 64) // Q) // kps)
    stages = max(2, min(nst, (SMEM_MAX - 1024 - 64) // (sb + 16)))
    smem = 1024 + stages * sb + 16 * stages + 64
    grid = (N // 64) * ts * Q
    return WR_ID[tuple(cfg)], [m, N, K, 1, stages, smem, grid, 0, ts | (Q << 20), state["wr_cnt"].data_ptr()]
"""Lane dec planner (kind 16, namespace okcsu, plug-in "su"), two su_claims:
1. unpooler 1024-row slice at m = su_SU_M_LO..SU_M_HI: the base small GEMV (okcsk code in its own namespace okcsu) with
   32-row CTAs and 8-KB chunks, config (NB, G, WK, KC, ROUTER, S, CPC, COMP) = (1, 2, 4, 8, False, 2, 16, False),
   grid = 1024 / 32 * 2 = 64 CTAs (cluster pairs split K): half the x-slice traffic of the base (1, 1, 8, 32, .., 2,
   4, ..) config. Pod (lane dec r6, kernel-level copy-A/B, judge cadence): m8 -0.16..-0.26 us, m7 -0.12..-0.21,
   m5 / m6 ~-0.06; m <= 4 no gain (left to the base path).
2. pooler / unpooler at m = su_SU_CW_LO..SU_CW_HI (33..64): the base cw2 path (kind 3; base _cand(.., "cw"), already
   compiled for BN 40..64). Pod judge-cadence ratios vs SGLang (t_force.py, s49): pooler x1.26-1.37 (default path W
   x1.12-1.18), unpooler x1.17-1.21 (default cuBLAS x0.98-1.01). su_prepare() builds cw2's escape lists for both layers
   (both splits it may use) so no plan ever builds GPU tables at call time.

su_prepare(state, weights): the v2 fragment-order pack (lossless permutation) of the slice W[:1024] for (G, KC) = (2, 8);
cw2 plans warmed for pooler / unpooler at m 33 and 64.
su_cand(): claim 1 -> (su_KIND, 0, pack, [m, 1024, K, grid, 0], False); claim 2 -> the base cw2 candidate (or None: the
base paths decide). Every tensor comes from the state handed to su_cand().
"""
su_KIND = 16
su_CFGS = [[1, 2, 4, 8, False, 2, 16, False]]
su_SU_M_LO = 5
su_SU_M_HI = 8
su_SU_N = 1024
su_SU_K = 4096
su_SU_G = 2
su_SU_KC = 8
su_SU_S = 2
su_SU_CW_LO = 33
su_SU_CW_HI = 64
su_SU_CW_LAYERS = ("pooler", "unpooler")
def su_claims(layer, K, m):
    if layer in su_SU_CW_LAYERS and su_SU_CW_LO <= m <= su_SU_CW_HI:
        return True
    return layer == "unpooler" and K == su_SU_K and su_SU_M_LO <= m <= su_SU_M_HI
def su_pack_normal(W, G, KC):
    """v2 fragment-order repack (= the base v2_pack_normal): chunk = G n-tiles x KC k-tiles, lane-contiguous A
    fragments, k permuted so each lane's B fragment run is 16-B pieces 4a + t of the chunk."""
    N, K = W.shape
    NT, KT = N // 16, K // 16
    v = W.reshape(NT // G, G, 2, 8, KT // KC, KC // 2, 4, 2, 2, 2)
    return v.permute(0, 4, 1, 5, 7, 3, 6, 8, 2, 9).contiguous().view(-1)
def su_prepare(state, weights):
    state["su"] = {}
    W = state["w"]["unpooler"] if "w" in state else weights.get("unpooler")
    if W is not None and W.dtype == torch.bfloat16 and W.dim() == 2 and W.shape[0] >= su_SU_N and W.shape[1] == su_SU_K:
        state["su"]["pack"] = su_pack_normal(W[:su_SU_N].contiguous(), su_SU_G, su_SU_KC)
    for layer in su_SU_CW_LAYERS:
        if layer in state.get("w", {}):
            N = state["w"][layer].shape[0]
            for m in (su_SU_CW_LO, su_SU_CW_HI):
                _cand(state, layer, N, m, "cw")
def su_cand(state, layer, n, K, m):
    if layer in su_SU_CW_LAYERS and su_SU_CW_LO <= m <= su_SU_CW_HI:
        return _cand(state, layer, n, m, "cw")
    st = state.get("su", {})
    if "pack" not in st or layer != "unpooler" or n != su_SU_N or K != su_SU_K or not (su_SU_M_LO <= m <= su_SU_M_HI):
        return None
    grid = (su_SU_N // (16 * su_SU_G)) * su_SU_S
    return (su_KIND, 0, st["pack"], [m, su_SU_N, K, grid, 0], False)
assert su_KIND == 16 and [list(c) for c in su_CFGS] == KINDS['su']
"""(lane m128c) Planner for core m8y (m8y_core.cu.txt = m8w + kernel m8k_rs5 for mode 5, m8_RSP5 dict: the pooler's 2 pair
groups with cluster pairs = (group 0, group 1) of one in-pair rank, in-pair step through ws, cross-group
reduce-scatter by DSMEM; CTA c = tile * 4 + rank * 2 + group). Below: the m8w planner docs.
(lane m128b) Planner for core m8w (m8w_core.cu.txt, namespace okcm8, kind 8) = m8q_plan.py (s44; identical plans for
pooler / unpooler) + mode 2 "m8_S7-m8_RS" for qkv_gate (m8_RS dict; kernel m8k_rs, + 16 B of barriers). m8q_plan.py = c13's lean
m8 planner (m8l_plan.py,
identical plans for pooler / unpooler, mode 0) + mode 1 ("m8_S7") for qkv_gate at m = 65..128: 7 CTAs per 128-row tile =
3 in-tile cluster pairs (groups 0..2, group 2 = combiner) + 1 single CTA (both row halves of its k range, kr slot 3;
its cluster partner is the adjacent tile's single), grid = 7 x tiles = 126 for qkv_gate. Escape records are laid out
per CTA through a generic (tile, half, k block) -> (CTA, local stage) table that reproduces mode 0's m8_layout exactly.
params q: [m, N, K, P, stages, smem, grid, dbg, table word, patch ptr, pbytes, nkmax, ws ptr, cnt ptr, kr0..kr3, mode]
"""
m8_KIND = 8
m8_BNS = [80, 96, 112, 128, 144, 160, 176, 192]
m8_CFGS = [[bn, 0] for bn in m8_BNS]
m8_SMEM_MAX = 232448
m8_CTILE = 6144
m8_SPLITS = {(4096, 8192): (2, 2, 4), (2304, 8192): (3, 3, 2), (8192, 4096): (1, 2, 0), (8192, 1024): (1, 2, 0)}
m8_S7 = {(2304, 8192): (34, 19, 2)}
m8_RS = {(2304, 8192): (36, 18, 2)}
m8_RSP = {}
m8_RSP5 = {(4096, 8192): (2, 2, 0)}
m8_LAYERS_CLAIMED = ("pooler", "unpooler", "qkv_gate")
m8_M_LO, m8_M_HI = 65, 128
m8_UP_HI = 192
def m8_bn_for(m):
    bn = max(80, -(-m // 16) * 16)
    return bn if bn in m8_BNS else None
def m8_kranges(KB, P, D, E=0, Dc=None):
    """per group (g_lo, g_hi, c0, c1); interior boundary p moves p * E blocks earlier (earlier groups finish first);
    in-pair stagger D (the last group: Dc, default D)"""
    out = []
    for p in range(P):
        lo = 0 if p == 0 else round(p * KB / P) - p * E
        hi = KB if p == P - 1 else round((p + 1) * KB / P) - (p + 1) * E
        mid = (lo + hi) // 2
        dd = D if (Dc is None or p < P - 1) else Dc
        d = max(0, min(dd, mid - lo - 1, hi - mid - 1))
        out.append((lo, hi, mid + d, mid - d))
    return out
def m8_kranges_s7(KB, Rs, S, D, Dc=None):
    """mode 1: [pair 0, pair 1, pair 2 (combiner), single] as (lo, hi, c0, c1); k order: pair 0, pair 1, single, pair 2.
    D: in-pair stagger of the source pairs, Dc: of the combiner pair (default D)"""
    def pair(lo, hi, dd):
        mid = (lo + hi) // 2
        d = max(0, min(dd, mid - lo - 1, hi - mid - 1))
        return (lo, hi, mid + d, mid - d)
    a, b, c = Rs, 2 * Rs, 2 * Rs + S
    assert 0 < a < b < c < KB
    return [pair(0, a, D), pair(a, b, D), pair(c, KB, D if Dc is None else Dc), (b, c, c, c)]
def m8_layout(T, KB, P, kr, mode):
    """CTA m8_layout -> (grid, nkmax, lut_cta [T, 2, KB], lut_i [T, 2, KB], inv_rt [grid], inv_kb [grid, 2, nkmax]):
    which CTA (and local stage) streams row half h of tile t at k block kb, and the inverse."""
    grid = T * (7 if mode in (1, 2) else 2 * P)
    roles = []
    for c in range(grid):
        if mode in (1, 2):
            t = c // 7
            jj = c - 7 * t - ((7 * t) & 1)
            if jj < 0 or jj > 5:
                roles.append((t, kr[3], 0))
            else:
                assert (jj & 1) == (c & 1)
                roles.append((t, kr[jj >> 1], c & 1))
        elif mode == 5:
            roles.append((c >> 2, kr[c & 1], (c >> 1) & 1))
        else:
            gp = c >> 1
            roles.append((gp // P, kr[gp % P], c & 1))
    nk = []
    for (t, (lo, hi, c0, c1), rr) in roles:
        nk.append([(c0 - lo) if rr == 0 else (hi - c0), (c1 - lo) if rr == 0 else (hi - c1)])
    nkmax = max(max(v) for v in nk)
    lut_cta = torch.full((T, 2, KB), -1, dtype=torch.int64)
    lut_i = torch.full((T, 2, KB), -1, dtype=torch.int64)
    inv_rt = torch.zeros(grid, dtype=torch.int64)
    inv_kb = torch.full((grid, 2, nkmax), -1, dtype=torch.int64)
    for c, (t, (lo, hi, c0, c1), rr) in enumerate(roles):
        inv_rt[c] = t
        for h in range(2):
            ch = (c0, c1)[h]
            for i in range(nk[c][h]):
                kb = lo + i if rr == 0 else hi - 1 - i
                assert lut_cta[t, h, kb] < 0, "k block covered twice"
                lut_cta[t, h, kb] = c
                lut_i[t, h, kb] = i
                inv_kb[c, h, i] = kb
    assert int(lut_cta.min()) >= 0, "k block not covered"
    return grid, nkmax, lut_cta, lut_i, inv_rt, inv_kb
def m8_stage_bytes(bn):
    return bn * 128 + 2 * m8_CTILE
def m8__frag_words(Wbits, rows, ks):
    """exact BF16 A fragment words {(g, k..k+1), (g+8, k..), (g, k+8..), (g+8, k+8..)} of lanes at (rows, ks)"""
    out = []
    for (dr, dk) in ((0, 0), (8, 0), (0, 8), (8, 8)):
        lo = Wbits[rows + dr, ks + dk].to(torch.int64) & 0xFFFF
        hi = Wbits[rows + dr, ks + dk + 1].to(torch.int64) & 0xFFFF
        out.append(lo | (hi << 16))
    return torch.stack(out, -1)
def m8_make_params(enc, m, bn, P, kr, pblk, pbytes, nkmax, ws, cnt, stages=None, mode=0):
    N, K = enc.N, enc.K
    assert m <= bn and N % 128 == 0 and K % 64 == 0 and K // 64 <= 255 and P <= 4
    sb = m8_stage_bytes(bn)
    recv = bn * 256
    fixed = 1024 + recv + pbytes + (40 if mode in (2, 5) else 24)
    st_max = (m8_SMEM_MAX - fixed) // (sb + 16)
    stc = min((m8_SMEM_MAX - 1024 - recv - 16384 - 512) // (sb + 16), 8) & ~1
    st = stc
    assert 2 <= st <= st_max and st * sb >= 2 * bn * 144
    assert P == 1 or mode >= 2 or st >= 2 * (P - 1 + mode)
    smem = fixed + st * (sb + 16)
    assert smem <= m8_SMEM_MAX
    grid = (N // 128) * (7 if mode in (1, 2) else 2 * P)
    assert mode in (0, 3, 5) or (P == 3 and len(kr) == 4 and grid % 2 == 0)
    assert mode != 5 or (P == 2 and grid % 4 == 0 and bn <= 128)
    assert grid <= 132
    tw = enc.tword
    q = [m, N, K, P, st, smem, grid, 0, tw - (1 << 64) if tw >= (1 << 63) else tw, pblk.data_ptr(), pbytes, nkmax,
         ws.data_ptr() if ws is not None else 0, cnt.data_ptr() if cnt is not None else 0]
    for g in range(4):
        if g < len(kr):
            lo, hi, c0, c1 = kr[g]
            q.append(lo | (hi << 8) | (c0 << 16) | (c1 << 24))
        else:
            q.append(0)
    q.append(mode)
    return q
def m8_ws_bytes(N, P, bn):
    """P > 1: sources' partial sums ws[(tile, half)][source <= 4][BN/8][128 thr] float4 (modes 0 / 1 use 3 sources)"""
    return (N // 128) * 2 * 4 * (bn // 8) * 2048 if P > 1 else 16
def m8_claims(layer, K, m):
    if layer == "unpooler" and m8_M_HI < m <= m8_UP_HI:
        return m <= 160 or m % 16 == 0
    return layer in m8_LAYERS_CLAIMED and m8_M_LO <= m <= m8_M_HI
def m8__split(N, K):
    return m8_SPLITS.get((N, K))
def m8_prepare(state, weights):
    """lane m128's own 12-bit encoding + escape records per (layer, split), workspace + counters (untimed)."""
    state["m8_enc"], state["m8_pb"] = {}, {}
    dev = weights["pooler"].device
    need_ws = 16
    for layer in m8_LAYERS_CLAIMED:
        W = weights[layer]
        N, K = W.shape
        s7 = m8_S7.get((N, K))
        rs = m8_RS.get((N, K))
        rsp = m8_RSP.get((N, K))
        rsp5 = m8_RSP5.get((N, K))
        sp = m8__split(N, K)
        if sp is None and s7 is None and rs is None and rsp is None and rsp5 is None:
            continue
        enc = m8_encode(W.contiguous())
        if enc.bits_per_weight > 12.6:
            continue
        if rsp5 is not None:
            P, mode = 2, 5
            kr = m8_kranges(K // 64, *rsp5)
        elif rsp is not None:
            P, mode = rsp[0], 3
            kr = m8_kranges(K // 64, *rsp)
        elif rs is not None:
            P, mode = 3, 2
            kr = m8_kranges_s7(K // 64, *rs)
        elif s7 is not None:
            P, mode = 3, 1
            kr = m8_kranges_s7(K // 64, *s7)
        else:
            P, D, E = sp
            mode = 0
            kr = m8_kranges(K // 64, P, D, E)
        pblk, pbytes, nkmax, X = m8_patch2(enc, W.contiguous().view(torch.int16), P, kr, mode)
        if pbytes > 16 * 1024:
            continue
        state["m8_enc"][layer] = enc
        state["m8_pb"][layer] = (P, kr, pblk, pbytes, nkmax, mode)
        need_ws = max(need_ws, m8_ws_bytes(N, P, max(m8_BNS)))
    state["m8_ws"] = torch.zeros(need_ws // 4, dtype=torch.float32, device=dev)
    state["m8_cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
def m8_cand(state, layer, n, K, m):
    pb = state.get("m8_pb", {}).get(layer)
    if pb is None:
        return None
    enc = state["m8_enc"][layer]
    if n != enc.N or K != enc.K:
        return None
    bn = m8_bn_for(m)
    if bn is None:
        return None
    P, kr, pblk, pbytes, nkmax, mode = pb
    try:
        q = m8_make_params(enc, m, bn, P, kr, pblk, pbytes, nkmax, state["m8_ws"], state["m8_cnt"], mode=mode)
    except AssertionError:
        return None
    return (m8_KIND, m8_BNS.index(bn), enc.data, q, False)
def m8__table(pair):
    """T[0] = 0, T[1..7] = the 7 most frequent nonzero exponent pairs (as cw2)."""
    hist = torch.bincount(pair.flatten(), minlength=128).cpu()
    hist[0] = 0
    order = torch.argsort(hist, descending=True, stable=True).tolist()
    T = [0] + [p for p in order if hist[p] > 0][:7]
    for p in range(1, 128):
        if len(T) == 8:
            break
        if p not in T:
            T.append(p)
    lut = torch.full((128,), -1, dtype=torch.int32)
    for i, p in enumerate(T):
        lut[p] = i
    return T, lut.to(pair.device)
def m8__frag(t, N, K):
    """[N, K] -> [N/64, K/64, 4 warps, 4 slabs, 32 lanes, 8 elements] in the wgmma register-A fragment order."""
    v = t.reshape(N // 64, 4, 2, 8, K // 64, 4, 2, 4, 2)
    return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).reshape(N // 64, K // 64, 4, 4, 32, 8)
class m8_Enc:
    """cw2's lossless 12-bit m8_layout ([N/64][K/64][4 warps][1536 B]), except that an escaped weight (exponent pair not
    in the table) keeps its true sign and low byte with table index 0; the kernel decodes it exactly by substituting
    that lane's T[0] (patch records), or replaces the lane-slab fragment (fallback)."""
    def __init__(self, W):
        assert W.dtype == torch.bfloat16 and W.dim() == 2
        N, K = W.shape
        assert N % 64 == 0 and K % 64 == 0
        self.N, self.K = N, K
        b = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        pair = (b >> 8) & 0x7F
        T, lut = m8__table(pair)
        self.T = T
        idx = lut[pair.long()]
        esc = idx < 0
        r, c = esc.nonzero(as_tuple=True)
        self.er, self.ec, self.ev = r.to(torch.int64), c.to(torch.int64), b[r, c].to(torch.int64)
        idx = torch.where(esc, torch.zeros_like(idx), idx)
        code = (idx | (((b >> 15) & 1) << 3)).to(torch.int64)
        low = (b & 0xFF).to(torch.uint8)
        zp = ((pair == 0) & ~esc).to(torch.int32)
        self.zlane = m8__frag(zp, N, K).sum(dim=(3, 5))
        del pair, esc, zp
        cF = m8__frag(code, N, K)
        word = torch.zeros(cF.shape[:-1], dtype=torch.int64, device=W.device)
        for e in range(8):
            ix, sg = cF[..., e] & 7, cF[..., e] >> 3
            if e < 4:
                word |= (ix << (4 * e)) | (sg << (8 * e + 7))
            else:
                word |= (ix << (16 + 4 * (e - 4))) | (sg << (8 * (e - 4) + 3))
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        del cF, code
        RT, KB = N // 64, K // 64
        lF = m8__frag(low, N, K)
        low_b = lF.reshape(RT, KB, 4, 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(RT, KB, 4, 1024)
        code_b = word.permute(0, 1, 2, 4, 3).contiguous().view(torch.uint8).reshape(RT, KB, 4, 512)
        self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
        del lF, low_b, code_b, word
        self.tword = sum(int(v) << (8 * i) for i, v in enumerate(T))
        self.n_esc = int(r.numel())
        self.bits_per_weight = (self.data.numel() * 8 + 32 * self.n_esc) / (N * K)
def m8_encode(W):
    return m8_Enc(W)
def m8_patch2(enc, Wbits, P, kr, mode=0):
    """Escape records for split (P, kr): per CTA [8 warps][nkmax] 16-B records {L1 | L2 << 8 | nfb << 16, T0 word for
    lane L1, T0 word for L2, fallback offset} (L = 63: none) + [X] 32-B fallback records {lane | slab << 5, 0, 0, 0,
    exact fragment}. -> (uint8 tensor [grid * pbytes], pbytes, nkmax, X)"""
    N, K = enc.N, enc.K
    KB = K // 64
    T = N // 128
    dev = enc.data.device
    grid, nkmax, lut_cta, lut_i, inv_rt, inv_kb = m8_layout(T, KB, P, kr, mode)
    lut_cta, lut_i, inv_rt, inv_kb = lut_cta.to(dev), lut_i.to(dev), inv_rt.to(dev), inv_kb.to(dev)
    nrec = 8 * nkmax
    t0w = enc.tword & 0xFFFFFFFF
    r, c, v = enc.er.to(dev).long(), enc.ec.to(dev).long(), enc.ev.to(dev).long()
    out_rec = torch.zeros((grid, nrec, 4), dtype=torch.int64, device=dev)
    out_rec[..., 0] = 63 | (63 << 8)
    X = 0
    xr = None
    if r.numel():
        rt, rl = r // 128, r % 128
        h, w, rr = rl // 64, (rl % 64) // 16, rl % 16
        kb = c // 64
        cta = lut_cta[rt, h, kb]
        i = lut_i[rt, h, kb]
        cw = h * 4 + w
        kl = c % 64
        kk, kq = kl // 16, kl % 16
        lane = (rr % 8) * 4 + (kq % 8) // 2
        pairv = (v >> 8) & 0x7F
        rec_id = (cta * 8 + cw) * nkmax + i
        lk = rec_id * 32 + lane
        rt64, w64 = rt * 2 + h, w
        zl = enc.zlane[rt64, kb, w64, lane]
        keys, inv = torch.unique(lk, return_inverse=True)
        pmin = torch.full((keys.numel(),), 1 << 30, dtype=torch.int64, device=dev).scatter_reduce(0, inv, pairv, "amin")
        pmax = torch.full((keys.numel(),), -1, dtype=torch.int64, device=dev).scatter_reduce(0, inv, pairv, "amax")
        zmax = torch.zeros((keys.numel(),), dtype=torch.int64, device=dev).scatter_reduce(0, inv, zl.long(), "amax")
        ok = (pmin == pmax) & (zmax == 0)
        k_rec, k_lane = keys // 32, keys % 32
        okl = ok.clone()
        rank_in = torch.zeros_like(k_rec)
        if okl.any():
            kr_ok = k_rec[okl]
            first = torch.ones_like(kr_ok, dtype=torch.bool)
            first[1:] = kr_ok[1:] != kr_ok[:-1]
            start = torch.cumsum(first.long(), 0) - 1
            seg_start = torch.nonzero(first).flatten()
            pos = torch.arange(kr_ok.numel(), device=dev) - seg_start[start]
            rank_in[okl] = pos
        sub = okl & (rank_in < 2)
        t0sub = (t0w & ~0xFF) | pmin
        rec_flat = out_rec.view(-1, 4)
        s1 = sub & (rank_in == 0)
        s2 = sub & (rank_in == 1)
        rec_flat[k_rec[s1], 0] = (rec_flat[k_rec[s1], 0] & ~63) | k_lane[s1]
        rec_flat[k_rec[s1], 1] = t0sub[s1]
        rec_flat[k_rec[s2], 0] = (rec_flat[k_rec[s2], 0] & ~(63 << 8)) | (k_lane[s2] << 8)
        rec_flat[k_rec[s2], 2] = t0sub[s2]
        fb_lane = ~sub
        esc_fb = fb_lane[inv]
        if esc_fb.any():
            ls = lane | (kk << 5)
            key2 = torch.unique(rec_id[esc_fb] * 128 + ls[esc_fb])
            f_rec, f_ls = key2 // 128, key2 % 128
            f_lane, f_kk = f_ls % 32, f_ls // 32
            f_cta, f_rem = f_rec // nrec, f_rec % nrec
            f_cw, f_i = f_rem // nkmax, f_rem % nkmax
            f_rt = inv_rt[f_cta]
            f_h, f_w = f_cw // 4, f_cw % 4
            f_kb = inv_kb[f_cta, f_h, f_i]
            g, t = f_lane // 4, f_lane % 4
            rows = f_rt * 128 + f_h * 64 + f_w * 16 + g
            ks = f_kb * 64 + f_kk * 16 + 2 * t
            frag = m8__frag_words(Wbits, rows, ks)
            cnt = torch.bincount(f_rec, minlength=grid * nrec).view(grid, nrec)
            assert int(cnt.max()) < 2048
            xoff = torch.cumsum(cnt, 1) - cnt
            X = int(cnt.sum(1).max())
            rec_flat2 = out_rec.view(grid, nrec, 4)
            rec_flat2[..., 0] |= cnt << 16
            rec_flat2[..., 3] = xoff
            fstart = torch.cumsum(cnt.view(-1), 0) - cnt.view(-1)
            fpos = torch.arange(f_rec.numel(), device=dev) - fstart[f_rec]
            xr = torch.zeros((grid, X, 8), dtype=torch.int64, device=dev)
            xr[f_cta, xoff[f_cta, f_rem] + fpos, 0] = f_ls
            xr[f_cta, xoff[f_cta, f_rem] + fpos, 4:8] = frag
    parts = [out_rec.view(grid, nrec * 4)]
    if X:
        parts.append(xr.view(grid, X * 8))
    out = torch.cat(parts, 1)
    out = torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32).contiguous()
    pbytes = out.shape[1] * 4
    return out.view(torch.uint8).view(-1), pbytes, nkmax, X
assert m8_KIND == 8 and [list(c) for c in m8_CFGS] == KINDS['m8']
"""Lane rtr plug-in, extended by lane rt256 (kind 14, namespace okcrt, name "rt"): router x [m, 8192] @ W[256, 8192].T
for m = rt_R_LO..R_HI.
FP32 W runs as the exact BF16 hi + lo pair (agent W's rpack images, own copy), FP32 accumulation, FP32 output.
Kernel okcrt::launch<BN, NK, PAIR, ZM, TT, CW> (rt_core.cu.txt):
- m <= 64: 128 compute CTAs = 4 row tiles (64 rows) x 32 k-slices (256 k; the whole 64 KB hi/lo slice + x issued at
  entry), one consumer warpgroup runs two swapped wgmma m64nBNk16 per k16 step (hi rows, then lo rows, one FP32
  accumulator); the partial is staged [token][64 rows] in the freed weight smem and added with full-line
  red.global.add.v4.f32 (2 tokens x 256 B per warp instruction); no clusters.
- m 65..128: 4 row tiles x 2 token tiles x 16 k-slices (128 KB slice), cluster pairs swap token halves through DSMEM
  before the adds.
- m 129..256 (lane rt256): the same grid with BN = 80 / 96 / 112 / 128 tokens per token tile; the W + x slice no
  longer fits smem from BN 96 on, so k-blocks run through an NST-slot ring (template arg 7; k-blocks 0..NST-1 issued
  at entry, the rest refilled by warp 1 as the consumer releases slots).
- 4 extra zeroer CTAs (highest block indices, no stream) clear the output and publish per-tile monotonic counters
  (red.release); each compute CTA checks its tile's counter once its first k-block landed and adds after its stream."""
rt_KIND = 14
rt_CFGS = [[16, 4, 0, 6, 1, 0], [32, 4, 0, 6, 1, 0], [48, 4, 0, 6, 1, 0], [64, 4, 0, 6, 1, 0],
        [48, 8, 1, 6, 2, 0], [64, 8, 1, 6, 2, 0],
        [80, 8, 1, 6, 2, 0, 4], [96, 8, 1, 6, 2, 0, 4], [112, 8, 1, 6, 2, 0, 4], [128, 8, 1, 6, 2, 0, 4]]
rt_R_LO = 9
rt_R_HI = 256
rt_FLAGS = 8 | 64
rt_SLOT = 256
def rt_claims(layer, K, m):
    return layer == "router" and K == 8192 and rt_R_LO <= m <= rt_R_HI
def rt_pick(m):
    if m <= 64:
        bn = 16 * (-(-m // 16))
        return next(i for i, c in enumerate(rt_CFGS) if c[0] == bn and c[4] == 1)
    bn = 16 * (-(-m // 32))
    return next(i for i, c in enumerate(rt_CFGS) if c[0] == bn and c[4] == 2)
def rt_cand(state, layer, n, K, m):
    """Plans carry no raw pointers: the counters sit inside the one tensor the plan passes as W (byte offset), so the
    judge's tensor-cloned state copies each carry their own."""
    if layer != "router" or n != 256 or K != 8192 or not (rt_R_LO <= m <= rt_R_HI):
        return None
    e = state.get("rt_w")
    if e is None:
        return None
    rw, ctr_off = e
    ci = rt_pick(m)
    return (rt_KIND, ci, rw, [m, ctr_off + rt_SLOT * ci, 0, rt_FLAGS, 0, 0, 0, 0], True)
def rt_prepare(state, weights):
    Wr = weights["router"]
    if tuple(Wr.shape) != (256, 8192) or Wr.dtype != torch.float32:
        return
    rp = state.get("rp")
    if rp is None:
        rp = rpack(Wr)
    rpb = rp.contiguous().view(torch.uint8).view(-1)
    ctr_off = (rpb.numel() + 63) // 64 * 64
    rw = torch.zeros(ctr_off + rt_SLOT * len(rt_CFGS), dtype=torch.uint8, device=Wr.device)
    rw[: rpb.numel()].copy_(rpb)
    state["rt_w"] = (rw, ctr_off)
assert rt_KIND == 14 and [list(c) for c in rt_CFGS] == KINDS['rt']
"""Lane rsk32 planner (kind 12, namespace okcrs, plug-in "rs"): cp.async-streamed 12-bit wgmma GEMM for pooler and
unpooler (8192 rows) at m = 9..32 (pooler: S = 2 cluster split-K, unpooler: S = 1).

rs_prepare(state, weights): per claimed layer, its own lossless 12-bit encoding (cw2's layout and rs_table: raw low byte +
3-bit exponent-pair index + sign, [N/64][K/64][4 warps][1536 B]) in which an escaped weight (exponent pair not in the
rs_table) is either decoded exactly by substituting its pair for T[0] in its lane (it keeps its sign and low byte with
index 0; at most 2 such lanes per (16-row group, 64-k block), the lane's escapes share one pair and it has no true
zero-pair weight) or stored as +0.0 and added exactly from x ("direct" escapes, rare).
Records, one uint2 per group unit gu = (row tile, k-block, warp) in cw2 order: x = L1 | L2 << 5 | P1 << 10 | P2 << 17 |
nd << 24 (lanes and pairs of the two substitutions, nd direct escapes), y = index of the unit's first direct entry in
its CTA's list; direct entries per CTA [grid][ewd] uint2 {k in block | row in group << 8, fp32 bits}.
rs_cand(): (rs_KIND, cfg index, weight data, params, False) with
params = [m, N, K, S, dyn smem bytes, rs_records ptr, direct entries ptr, ewd, rs_table word, 0 (dbg ptr)].
Every pointer is derived from the state handed to rs_cand() (copy-safe).
"""
rs_KIND = 12
rs_CFGS = [[16, 4, 4, 64], [32, 4, 4, 64]]
rs_RS_LAYERS = {"pooler": 2, "unpooler": 1}
rs_M_LO = 9
rs_M_HI = 32
rs_SMEM_MAX = 232448
rs_EWD_MAX = 4096
def rs_claims(layer, K, m):
    return layer in rs_RS_LAYERS and rs_M_LO <= m <= rs_M_HI
def rs_smem_bytes(cfg, nk, ewd, xs=0):
    """dynamic shared memory of okcrs::launch (mirrors Cfg and the launch check in the core; xs = OKCRS_XS)"""
    BN, NWG, D, NK = cfg
    XS = xs or D
    NJ = BN // 8
    nu = nk // NWG
    off_meta = NWG * XS * BN * 128 + 4 * NWG * D * 1536 + 2 * ((NJ + 1) // 2) * 2048
    return 1024 + off_meta + NWG * ((nu * 32 + ewd * 8 + 15) & ~15) + 16 + NWG * XS * 8
def rs_table(pair):
    """cw2's rs_table: T[0] = 0, T[1..7] = the 7 most frequent nonzero exponent pairs"""
    hist = torch.bincount(pair.flatten(), minlength=128).cpu()
    hist[0] = 0
    order = torch.argsort(hist, descending=True, stable=True).tolist()
    T = [0] + [p for p in order if hist[p] > 0][:7]
    for p in range(1, 128):
        if len(T) == 8:
            break
        if p not in T:
            T.append(p)
    lut = torch.full((128,), -1, dtype=torch.int32)
    for i, p in enumerate(T):
        lut[p] = i
    return T, lut.to(pair.device)
def rs_frag(t, N, K):
    """[N, K] -> [N/64, K/64, 4 groups, 4 slabs, 32 lanes, 8 elements] (mma A fragment order, cw2's layout)"""
    v = t.reshape(N // 64, 4, 2, 8, K // 64, 4, 2, 4, 2)
    return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).reshape(N // 64, K // 64, 4, 4, 32, 8)
class rs_Enc:
    """lossless 12-bit weights + per (16-row group, 64-k block) escape rs_records (canonical, independent of the CTA
    split): .data uint8, .tword, .rec int64 [N/16 * K/64, 4], direct escapes .dg (group unit), .dw0, .dw1"""
    def __init__(self, W):
        assert W.dtype == torch.bfloat16 and W.dim() == 2
        N, K = W.shape
        assert N % 64 == 0 and K % 64 == 0
        self.N, self.K = N, K
        KB = K // 64
        dev = W.device
        b = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        pair = (b >> 8) & 0x7F
        hist=torch.bincount(pair.flatten(),minlength=128).cpu()
        base=max(range(121),key=lambda v:int(hist[v:v+8].sum()))
        self.arbase=base*0x01010101
        self.fix=~rs_frag((pair>=base)&(pair<base+8),N,K).all(dim=(3,4,5)).reshape(-1)
        T, lut = rs_table(pair)
        self.T = T
        idx = lut[pair.long()]
        esc = idx < 0
        r, c = esc.nonzero(as_tuple=True)
        r, c = r.long(), c.long()
        ev = b[r, c].long()
        zp = ((pair == 0) & ~esc).to(torch.int32)
        zlane = rs_frag(zp, N, K).sum(dim=(3, 5)).reshape(-1)
        del zp
        g, kb = r // 16, c // 64
        gu = (g // 4 * KB + kb) * 4 + g % 4
        lane = (r % 8) * 4 + (c % 8) // 2
        lu = gu * 32 + lane
        pv = (ev >> 8) & 0x7F
        ngu = (N // 16) * KB
        rec = torch.zeros((ngu, 4), dtype=torch.int64, device=dev)
        rec[:, 0] = 63 | (63 << 8)
        sub = torch.zeros(r.numel(), dtype=torch.bool, device=dev)
        if r.numel():
            keys, inv = torch.unique(lu, return_inverse=True)
            nk = keys.numel()
            pmin = torch.full((nk,), 1 << 30, dtype=torch.int64, device=dev).scatter_reduce(0, inv, pv, "amin")
            pmax = torch.full((nk,), -1, dtype=torch.int64, device=dev).scatter_reduce(0, inv, pv, "amax")
            ok = (pmin == pmax) & (zlane[keys] == 0)
            kg, kl = keys // 32, keys % 32
            rank = torch.zeros(nk, dtype=torch.int64, device=dev)
            if ok.any():
                kgo = kg[ok]
                first = torch.ones_like(kgo, dtype=torch.bool)
                first[1:] = kgo[1:] != kgo[:-1]
                seg = torch.cumsum(first.long(), 0) - 1
                starts = torch.nonzero(first).flatten()
                rank[ok] = torch.arange(kgo.numel(), device=dev) - starts[seg]
            subk = ok & (rank < 2)
            t0w = self_t0 = sum(int(v) << (8 * i) for i, v in enumerate(T[:4]))
            t0s = (t0w & ~0xFF) | pmin
            s1, s2 = subk & (rank == 0), subk & (rank == 1)
            rec[kg[s1], 0] = (rec[kg[s1], 0] & ~63) | kl[s1]
            rec[kg[s1], 1] = t0s[s1]
            rec[kg[s2], 0] = (rec[kg[s2], 0] & ~(63 << 8)) | (kl[s2] << 8)
            rec[kg[s2], 2] = t0s[s2]
            sub = subk[inv]
        dsel = ~sub
        dgu = gu[dsel]
        order = torch.argsort(dgu, stable=True)
        self.dg = dgu[order]
        self.dw0 = ((c[dsel] % 64) | ((r[dsel] % 16) << 8))[order]
        self.dw1 = ev[dsel][order]
        cnt = torch.bincount(self.dg, minlength=ngu) if self.dg.numel() else torch.zeros(ngu, dtype=torch.int64,
                                                                                        device=dev)
        assert int(cnt.max() if cnt.numel() else 0) < 2048
        rec[:, 0] |= cnt << 16
        self.dstart = torch.cumsum(cnt, 0) - cnt
        self.dcnt = cnt
        self.rec = rec
        self.n_esc, self.n_direct = int(r.numel()), int(dsel.sum())
        bz = b.clone()
        if self.n_direct:
            bz[r[dsel], c[dsel]] = 0
        idx = torch.where(esc, torch.zeros_like(idx), idx)
        code = (idx | (((bz >> 15) & 1) << 3)).to(torch.int64)
        low = (bz & 0xFF).to(torch.uint8)
        del esc, bz
        cF = rs_frag(code, N, K)
        word = torch.zeros(cF.shape[:-1], dtype=torch.int64, device=dev)
        for e in range(8):
            ix, sg = cF[..., e] & 7, cF[..., e] >> 3
            if e < 4:
                word |= (ix << (4 * e)) | (sg << (8 * e + 7))
            else:
                word |= (ix << (16 + 4 * (e - 4))) | (sg << (8 * (e - 4) + 3))
        ncode=(((pair-base)&7)|(((b>>15)&1)<<3)).long()
        nF=rs_frag(ncode,N,K)
        nword=torch.zeros_like(word)
        for e in range(8):
            ix,sg=nF[...,e]&7,nF[...,e]>>3
            if e<4:
                nword|=(ix<<(8*e))|(sg<<(8*e+7))
            else:
                nword|=(ix<<(8*(e-4)+4))|(sg<<((8*(e-4)+11)%32))
        word=torch.where(self.fix.view(N//64,K//64,4,1,1),word,nword)
        del ncode,nF,nword,pair
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        del cF, code
        RT = N // 64
        lF = rs_frag(low, N, K)
        lF = torch.where(self.fix.view(N//64,K//64,4,1,1,1),lF,rs_frag((b&255).to(torch.uint8),N,K))
        del b
        low_b = lF.reshape(RT, KB, 4, 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(RT, KB, 4, 1024)
        code_b = word.permute(0, 1, 2, 4, 3).contiguous().view(torch.uint8).reshape(RT, KB, 4, 512)
        self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
        del lF, low_b, code_b, word
        self.tword = sum(int(v) << (8 * i) for i, v in enumerate(T))
        self.bits_per_weight = (self.data.numel() * 8 + 64 * self.n_esc) / (N * K)
def rs_records(enc, S):
    """(rec int32 [N/16 * KB, 2], dent int32 [grid * ewd, 2], ewd) for split S (CTA = row tile * S + split)"""
    N, K = enc.N, enc.K
    KB = K // 64
    nk = KB // S
    dev = enc.data.device
    R = enc.rec
    L1, L2 = R[:, 0] & 63, (R[:, 0] >> 8) & 63
    P1, P2 = R[:, 1] & 0x7F, R[:, 2] & 0x7F
    has1, has2 = L1 != 63, L2 != 63
    L1 = torch.where(has1, L1, torch.zeros_like(L1)); P1 = torch.where(has1, P1, torch.zeros_like(P1))
    L2 = torch.where(has2, L2, L1); P2 = torch.where(has2, P2, P1)
    nd = enc.dcnt
    assert int(nd.max()) <= 255
    ngu = R.shape[0]
    grid = (N // 64) * S
    gu = torch.arange(ngu, device=dev)
    rt, kb = gu // (4 * KB), (gu // 4) % KB
    cta = rt * S + kb // nk
    first = (rt * KB + (kb // nk) * nk) * 4
    ldx = enc.dstart - enc.dstart[first]
    x = L1 | (L2 << 5) | (P1 << 10) | (P2 << 17) | (nd << 24)
    assert int(ldx.max()) < 2**31
    x=torch.where(enc.fix,x,torch.zeros_like(x))
    ldx=ldx|(enc.fix.to(torch.int64)<<31)
    rec = torch.stack([x, ldx], dim=1)
    rec = torch.where(rec >= 2 ** 31, rec - 2 ** 32, rec).to(torch.int32).contiguous()
    per = torch.zeros(grid, dtype=torch.int64, device=dev).scatter_add_(0, cta, nd)
    ewd = int(per.max()) if per.numel() else 0
    ewd = (ewd + 1) // 2 * 2
    dent = torch.zeros((grid, max(ewd, 2), 2), dtype=torch.int64, device=dev)
    if enc.dg.numel():
        dcta = cta[enc.dg]
        pos = torch.arange(enc.dg.numel(), device=dev) - enc.dstart[first[enc.dg]]
        dent[dcta, pos, 0] = enc.dw0
        dent[dcta, pos, 1] = enc.dw1 << 16
    dent = torch.where(dent >= 2 ** 31, dent - 2 ** 32, dent).to(torch.int32).contiguous()
    return rec, dent, ewd
def rs_cfg_index(m, nk=64):
    bn = 16 if m <= 16 else 32
    for i, c in enumerate(rs_CFGS):
        if c[0] == bn and c[3] == nk:
            return i
    return None
def rs_make_params(st, m):
    enc, S = st["enc"], st["S"]
    nk = (enc.K // 64) // S
    ci = rs_cfg_index(m, nk)
    if ci is None:
        return None
    smem = rs_smem_bytes(rs_CFGS[ci], nk, st["ewd"])
    if smem > rs_SMEM_MAX:
        return None
    tw = enc.tword
    return ci, [m, enc.N, enc.K, S, smem, st["rec"].data_ptr(), st["dent"].data_ptr(), st["ewd"],
                tw - (1 << 64) if tw >= (1 << 63) else tw, 0, enc.arbase]
def rs_prepare(state, weights):
    state["rs_lane"] = {}
    for layer, S in rs_RS_LAYERS.items():
        W = weights.get(layer)
        if W is None or W.dtype != torch.bfloat16 or W.dim() != 2:
            continue
        N, K = W.shape
        if N % 64 or K % 64 or (K // 64) % S or (K // 64) // S < 2:
            continue
        enc = rs_Enc(W.contiguous())
        if enc.bits_per_weight > 12.6 or int(enc.dcnt.max() if enc.dcnt.numel() else 0) > 255:
            continue
        rec, dent, ewd = rs_records(enc, S)
        if ewd > rs_EWD_MAX:
            continue
        state["rs_lane"][layer] = {"enc": enc, "rec": rec, "dent": dent, "ewd": ewd, "S": S, "N": N, "K": K}
def rs_cand(state, layer, n, K, m):
    st = state.get("rs_lane", {}).get(layer)
    if st is None or not (rs_M_LO <= m <= rs_M_HI) or n != st["N"] or K != st["K"]:
        return None
    r = rs_make_params(st, m)
    if r is None:
        return None
    return (rs_KIND, r[0], st["enc"].data, r[1], False)
assert rs_KIND == 12 and [list(c) for c in rs_CFGS] == KINDS['rs']
"""Lane rs8 planner (kind 13, namespace okcrq, plug-in "rq"): 12-bit wgmma GEMM over all SMs with 16-row reduction
units for qkv_gate / pooler (K = 8192) at 2 <= m <= 8.

rq_prepare(state, weights): per claimed layer, its own lossless 12-bit encoding (lane rsk32's rs encoder: cw2's layout and
rq_table, raw low byte + 3-bit exponent-pair index + sign, [N/64][K/64][4][1536 B]; an escaped weight is decoded exactly
by substituting its pair for T[0] in its lane, at most 2 lanes per (16-row group, 64-k block), or stored as +0.0 and
added exactly from x: "direct"), the partition (P = SMs / 2 clusters of 2; rank h = K half h; stream-K over the
(16-row group, quad of 4 k-blocks) space of a half, pair p owns quads [p qq + min(p, rr), + qq + (p < rr))), per-CTA
rq_records in the kernel's local unit order (4 (quad - Qp) + warp), per-CTA direct-escape lists and the publish buffer
(FP32, armed with the sentinel 0xFFFFFFFF; the owner re-arms it after every read).
rq_cand(): (rq_KIND, 0, weight data, params, False) with params = [m, N, K, P, dyn smem bytes, rq_records ptr, direct entries
ptr, ewd, rq_table word, pub ptr, rmax, 0 (dbg ptr)]. Every pointer is derived from the state handed to rq_cand().
"""
EXTRA_LANES = [{"name": 'su', "claims": su_claims, "cand": su_cand, "prepare": su_prepare}, {"name": 'm8', "claims": m8_claims, "cand": m8_cand, "prepare": m8_prepare}, {"name": 'rt', "claims": rt_claims, "cand": rt_cand, "prepare": rt_prepare}, {"name": 'rs', "claims": rs_claims, "cand": rs_cand, "prepare": rs_prepare}]
CCAP = {}
def _fits(params):
    S, grid = int(params[3]), int(params[6])
    return S <= 2 or not CCAP or grid // S <= CCAP.get(S, 0)
M_REPS = (1, 8, 16, 32, 64, 128, 256)
def _cand(state, layer, n, m, path):
    """One candidate path for (layer, n, m): (kind, cfg, weight tensor, params, router), or None if unavailable."""
    W = state["w"][layer]
    K = W.shape[1]
    router = layer == "router"
    if path == "c" and not router and m <= 32:
        for key, cw in state["cw"].items():
            if key[0] != layer:
                continue
            if key[1] != n and not (key[1] > n and plan(cw, m, n) is not None):
                continue
            r = plan(cw, m, n)
            if r is not None and tuple(CFGS_C[r[0]]) in C_COMPILED:
                return (1, C_COMPILED[tuple(CFGS_C[r[0]])], cw.data, r[1], False)
    if path == "w" and not router and "w" in KINDS:
        r = wplan(n, K, m)
        if r is not None and not _fits(r[1]):
            r = None
        if r is not None and tuple(CFGS_W[r[0]]) in W_COMPILED:
            return (2, W_COMPILED[tuple(CFGS_W[r[0]])], state["wp"][layer], r[1], False)
    if path == "cw" and not router and "cw" in KINDS and layer in state["cwenc"]:
        enc = state["cwenc"][layer]
        r = cw_plan(enc, n, K, m)
        if r is not None and not _fits(r[1]):
            try:
                r = (r[0], cw_make_params(enc, m, cw_CFGS_CW[r[0]], 2))
            except AssertionError:
                r = None
        if r is not None and tuple(cw_CFGS_CW[r[0]]) in CW_COMPILED:
            return (3, CW_COMPILED[tuple(cw_CFGS_CW[r[0]])], enc.data, r[1], False)
    if path == "r" and router and "w" in KINDS:
        r = rplan(n, K, m)
        if r is not None and tuple(CFGS_R[r[0]]) in W_COMPILED and "rp" in state:
            return (2, W_COMPILED[tuple(CFGS_R[r[0]])], state["rp"], r[1], True)
    if path == "sk" and "sk" in KINDS:
        c = sk_choose(n, K, m, router)
        r = sk_params(state, layer, n, K, m, c) if c is not None else None
        if r is not None:
            return (4, SK_ID[tuple(c)], r[0], r[1], router)
    if path == "wr" and router and "wr" in KINDS and "rp" in state:
        r = wr_plan(state, n, K, m)
        if r is not None:
            return (6, r[0], state["rp"], r[1], True)
    if path == "skr" and router and "skr" in KINDS:
        c = skr_choose(n, K, m)
        Wp = state["skp"].get(sk_key(layer, n, (0, c[1], c[2], c[3], True, c[4], c[5], False))) if c is not None else None
        if Wp is not None:
            return (5, SKR_ID[tuple(c)], Wp, [m, n, K, (n // (16 * c[1])) * c[4], 0], True)
    if path == "v2":
        c = v2_choose(n, K, m, router)
        if c is not None:
            G, WK, KC, S, ncl, xg = c
            Wp = state["packs"].get((layer, G, KC))
            r = v2_params(n, K, m, G, WK, KC, router, S, ncl, xg) if Wp is not None else None
            if r is not None:
                return (0, r[0], Wp, r[1], router)
    return None
PREF = [
    (lambda layer, K, m: layer == "router" and m <= 16, ("sk", "v2")),
    (lambda layer, K, m: layer == "router" and m <= 32, ("skr", "r", "v2")),
    (lambda layer, K, m: layer == "router" and 129 <= m <= 256, ("wr", "r", "v2")),
    (lambda layer, K, m: layer == "router", ("r", "v2")),
    (lambda layer, K, m: K <= 1024, ("sk",)),
    (lambda layer, K, m: m <= 8, ("sk", "cw", "c", "v2")),
    (lambda layer, K, m: m <= 32, ("cw", "w", "c", "v2")),
    (lambda layer, K, m: K < 8192, ()),
    (lambda layer, K, m: True, ("w",)),
]
def _build(state, layer, n, m, force=None):
    """Pick the path for (layer, n, m). Returns (kind, cfg, weight tensor, params, router) or None for cuBLAS.
    Pure python at call time: every GPU-side table it needs was built in prepare()."""
    K = state["w"][layer].shape[1]
    if force is None:
        for lane in EXTRA_LANES:
            if lane["claims"](layer, K, m):
                r = lane["cand"](state, layer, n, K, m)
                if r is not None:
                    return r
    elif isinstance(force, str) and force.startswith("lane:"):
        lane = next(l for l in EXTRA_LANES if l["name"] == force[5:])
        return lane["cand"](state, layer, n, K, m)
    order = force if force is not None else next(p for (f, p) in PREF if f(layer, K, m))
    for path in order:
        r = _cand(state, layer, n, m, path)
        if r is not None:
            return r
    return None
def prepare(weights):
    CCAP.clear()
    CCAP.update({cs: int(_ext.occ_clusters(232448 - 1024, cs)) for cs in (3, 4, 6, 8)})
    state = {"w": {k: v.contiguous() for k, v in weights.items()}, "packs": {}, "cw": {}, "wp": {}, "plans": {},
             "cwenc": {}, "skp": {}}
    hi = weights["router"].to(torch.bfloat16)
    lo = (weights["router"] - hi.float()).to(torch.bfloat16)
    state["router_hilo_t"] = torch.cat([hi, lo], 0).t().contiguous()
    for name, W in weights.items():
        router = name == "router"
        N, K = W.shape
        ns = sorted({N, 1024}) if name == "unpooler" else [N]
        if not router:
            for n_rows in ns:
                for (G, WK, KC) in layouts(n_rows, K):
                    cw = encode(W[:n_rows].contiguous() if n_rows < N else W, G, WK, KC)
                    if cw.bits_per_weight <= 12.5:
                        state["cw"][(name, n_rows, G, WK, KC)] = cw
            if "w" in KINDS:
                state["wp"][name] = wpack(W)
            if "cw" in KINDS and K >= 2048:
                state["cwenc"][name] = cw_encode(W)
        elif "w" in KINDS:
            state["rp"] = rpack(W)
        for m in M_REPS:
            for n in ns:
                c = v2_choose(n, K, m, router)
                if c is not None and (name, c[0], c[2]) not in state["packs"]:
                    G, KC = c[0], c[2]
                    state["packs"][(name, G, KC)] = v2_pack_router(W, G, KC) if router else v2_pack_normal(W, G, KC)
    for name, W in weights.items():
        for n in (sorted({W.shape[0], 1024}) if name == "unpooler" else [W.shape[0]]):
            sk_prepare(state, name, W, n)
    if "wr" in KINDS:
        state["wr_cnt"] = torch.zeros(1024, dtype=torch.int32, device=weights["router"].device)
    if "skr" in KINDS:
        Wr = weights["router"]
        c = skr_choose(Wr.shape[0], Wr.shape[1], 32)
        if c is not None:
            key = sk_key("router", Wr.shape[0], (0, c[1], c[2], c[3], True, c[4], c[5], False))
            if key not in state["skp"]:
                state["skp"][key] = v2_pack_router(Wr, c[1], c[3])
    for lane in EXTRA_LANES:
        lane["prepare"](state, weights)
    for name, W in weights.items():
        N, K = W.shape
        for n in (sorted({N, 1024}) if name == "unpooler" else [N]):
            for m in M_REPS:
                state["plans"][(name, n, m)] = _build(state, name, n, m)
    torch.cuda.synchronize()
    state["_owner"] = state["w"]["qkv_gate"].data_ptr()
    return state
def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    if state.get("_owner") != state["w"]["qkv_gate"].data_ptr():
        state["plans"] = {}
        state["_owner"] = state["w"]["qkv_gate"].data_ptr()
    layer, n, m = cfg["layer"], cfg["n"], x.shape[0]
    key = (layer, n, m)
    if key not in state["plans"]:
        state["plans"][key] = _build(state, layer, n, m)
    p = state["plans"][key]
    if p is not None and x.is_contiguous():
        kind, ci, Wt, params, router = p
        if params[0] != m:
            params = [m] + list(params[1:])
        out = torch.empty((m, n), device=x.device, dtype=torch.float32 if router else torch.bfloat16)
        _ext.run(kind, ci, Wt, x, out, params)
        return out
    W = state["w"][layer]
    if layer != "router":
        return x @ W[:n].T
    if m <= 8:
        return F.linear(x.float(), W)
    acc = torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)
    return acc[:, :n] + acc[:, n:]
# Arithmetic decoder technique derived from Nathen Fernandes decodediet, MIT.
# MIT License
# 
# Copyright (c) 2026 Nathen Fernandes
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import os as _r8os
from torch.utils.cpp_extension import load_inline as _r8_load_inline
R8LT_WS_BYTES = 128 << 20
R8LT_FIXED = [
    ("lt_qkv256_nathen", "qkv_gate", 256, 0, [66, 124, 1, 0, 0, 0, 35, 0, 2]),
    ("lt_pool128_nathen", "pooler", 128, 2, [66, 15, 1, 0, 0, 4, 35, 0, 2]),
    ("lt_pool256_nathen", "pooler", 256, 3, [66, 18, 1, 0, 0, 0, 35, 0, 2]),
    ("lt_unp128_nathen", "unpooler", 128, 2, [66, 18, 1, 0, 0, 3, 35, 0, 5]),
    ("lt_unp256_nathen", "unpooler", 256, 3, [66, 20, 1, 0, 0, 4, 35, 0, 2]),
    ("lt_o256_nathen", "o", 256, 2, [66, 17, 1, 0, 0, 0, 35, 0, 2]),
]
_R8LT = {"ws": None, "tmp": None, "wt": {}}
def _r8lt_bufs():
    if _R8LT["ws"] is None:
        _R8LT["ws"] = torch.empty(R8LT_WS_BYTES, dtype=torch.uint8, device="cuda")
        _R8LT["tmp"] = torch.empty(256 * 512, dtype=torch.float32, device="cuda")
    return _R8LT
def _r8lt_weight(w, layer, layout):
    """Build from current weights without a process-wide weight cache."""
    W = w[layer]
    if layer == "router":
        hi = W.to(torch.bfloat16)
        lo = (W - hi.float()).to(torch.bfloat16)
        W = torch.cat([hi, lo], 0)
    W = W.contiguous()
    t = W.t().contiguous() if layout >= 2 else W
    return t, t.shape[1]
def _r8lt_params(w, layer, n, layout, cfg, mode):
    st = _r8lt_bufs()
    t, ldw = _r8lt_weight(w, layer, layout)
    K = w[layer].shape[1]
    lo_off = (n * K if layout < 2 else n) if layer == "router" else 0
    p = [layout] + [int(v) for v in cfg] + [mode, st["ws"].data_ptr(), st["ws"].numel(), st["tmp"].data_ptr(),
                                             ldw, lo_off]
    return t, p
def _r8lt_check(ext, t, p, m, n, K):
    o = torch.zeros(4, dtype=torch.int64)
    getattr(ext, "r8lt_run")(-2, t, t, o, p + [m, n, K])
    return int(o[0]), int(o[1]), int(o[3])
def R8LT_PACK(w, layer, n, variant):
    lb, L, m, lay, cfg = R8LT_FIXED[variant]
    t, p = _r8lt_params(w, layer, n, lay, cfg, 0)
    ok, ws, ver = _r8lt_check(R8_EXT["r8lt"], t, p, m, n, w[layer].shape[1])
    if not ok:
        raise RuntimeError("r8lt pinned config rejected here (cuBLASLt %d): layout %d cfg %s" % (ver, lay, cfg))
    return t, p
_R8LT_SRC = """#include <cuda_runtime.h>

namespace r8lt {

__global__ void add_halves(const float* __restrict__ tmp, float* __restrict__ out, int m, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int per_row = n >> 2;
  if (i >= m * per_row) return;
  const int r = i / per_row, c = (i - r * per_row) << 2;
  const float4 a = *reinterpret_cast<const float4*>(tmp + (size_t)r * 2 * n + c);
  const float4 b = *reinterpret_cast<const float4*>(tmp + (size_t)r * 2 * n + n + c);
  *reinterpret_cast<float4*>(out + (size_t)r * n + c) = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

}

extern "C" int r8lt_add_halves(const float* tmp, float* out, int m, int n, void* stream) {
  const int total = m * (n >> 2);
  if (total <= 0 || (n & 3)) return (int)cudaErrorInvalidValue;
  void* args[] = {(void*)&tmp, (void*)&out, (void*)&m, (void*)&n};
  return (int)cudaLaunchKernel((const void*)r8lt::add_halves, dim3((total + 255) / 256), dim3(256), args, 0,
                               reinterpret_cast<cudaStream_t>(stream));
}
"""
_R8LT_HOST = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <library_types.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

extern "C" int r8lt_add_halves(const float* tmp, float* out, int m, int n, void* stream);

#if !defined(R8LT_NO_HDR) && defined(__has_include)
#if __has_include(<cublasLt.h>)
#include <cublasLt.h>
#define R8LT_HDR 1
#endif
#endif

namespace r8lt {

#ifdef R8LT_HDR
using Algo = cublasLtMatmulAlgo_t;
using Heur = cublasLtMatmulHeuristicResult_t;
constexpr int kCompute32F = CUBLAS_COMPUTE_32F;
constexpr int kOpN = CUBLAS_OP_N, kOpT = CUBLAS_OP_T;
constexpr int kDescTransA = CUBLASLT_MATMUL_DESC_TRANSA, kDescTransB = CUBLASLT_MATMUL_DESC_TRANSB;
constexpr int kLayOrder = CUBLASLT_MATRIX_LAYOUT_ORDER, kOrderRow = CUBLASLT_ORDER_ROW;
constexpr int kPrefWs = CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES;
constexpr int kPrefRed = CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK;
constexpr int kRedNone = CUBLASLT_REDUCTION_SCHEME_NONE, kRedInplace = CUBLASLT_REDUCTION_SCHEME_INPLACE;
constexpr int kRedCompute = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
constexpr int kCapSplitK = CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, kCapRedMask = CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK;
constexpr int kCapSwz = CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, kCapTiles = CUBLASLT_ALGO_CAP_TILE_IDS;
constexpr int kCapCustomMax = CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, kCapStages = CUBLASLT_ALGO_CAP_STAGES_IDS;
constexpr int kCapFlags = CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS;
constexpr uint64_t kAccMask = CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK;
constexpr uint64_t kAcc32F = CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F;
constexpr uint64_t kInTF32 = CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32;
#else
struct Algo { uint64_t data[8]; };
struct Heur { Algo algo; size_t workspaceSize; int state; float wavesCount; int reserved[4]; };
constexpr int kCompute32F = 68;
constexpr int kOpN = 0, kOpT = 1;
constexpr int kDescTransA = 3, kDescTransB = 4;
constexpr int kLayOrder = 1, kOrderRow = 1;
constexpr int kPrefWs = 1, kPrefRed = 3;
constexpr int kRedNone = 0, kRedInplace = 1, kRedCompute = 2;
constexpr int kCapSplitK = 0, kCapRedMask = 1, kCapSwz = 2, kCapTiles = 6, kCapCustomMax = 7, kCapStages = 13;
constexpr int kCapFlags = 15;
constexpr uint64_t kAccMask = 0xffull << 8, kAcc32F = 0x02ull << 8, kInTF32 = 0x04ull << 16;
#endif
static_assert(sizeof(Algo) == 64, "cublasLtMatmulAlgo_t is 8 x uint64");

typedef int (*FnCreate)(void**);
typedef size_t (*FnVersion)();
typedef int (*FnDescCreate)(void**, int, int);
typedef int (*FnSet)(void*, int, const void*, size_t);
typedef int (*FnLayCreate)(void**, int, uint64_t, uint64_t, int64_t);
typedef int (*FnPrefCreate)(void**);
typedef int (*FnDestroy)(void*);
typedef int (*FnHeur)(void*, void*, void*, void*, void*, void*, void*, int, Heur*, int*);
typedef int (*FnCheck)(void*, void*, void*, void*, void*, void*, const Algo*, Heur*);
typedef int (*FnAlgoInit)(void*, int, int, int, int, int, int, int, Algo*);
typedef int (*FnCfgSet)(Algo*, int, const void*, size_t);
typedef int (*FnCfgGet)(const Algo*, int, void*, size_t, size_t*);
typedef int (*FnCapGet)(const Algo*, int, void*, size_t, size_t*);
typedef int (*FnMatmul)(void*, void*, const void*, const void*, void*, const void*, void*, const void*, const void*,
                        void*, void*, void*, const Algo*, void*, size_t, cudaStream_t);

struct Fns {
  bool ok = false;
  size_t version = 0;
  void* h = nullptr;
  FnCreate create; FnVersion getVersion; FnDescCreate descCreate; FnSet descSet; FnLayCreate layCreate; FnSet laySet;
  FnPrefCreate prefCreate; FnSet prefSet; FnDestroy prefDestroy; FnHeur heur; FnCheck check; FnAlgoInit algoInit;
  FnCfgSet cfgSet; FnCfgGet cfgGet; FnCapGet capGet; FnMatmul matmul;
};

static std::mutex g_mu;

static Fns* fns() {
  static Fns f;
  static bool tried = false;
  if (tried) return f.ok ? &f : nullptr;
  tried = true;
  const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
  void* lib = nullptr;
  for (const char* nm : names) {
    lib = dlopen(nm, RTLD_NOW | RTLD_NOLOAD);
    if (lib) break;
  }
  for (int i = 0; !lib && i < 3; ++i) lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
  if (!lib) return nullptr;
#define R8LT_SYM(field, type, name) f.field = (type)dlsym(lib, #name); if (!f.field) return nullptr;
  R8LT_SYM(create, FnCreate, cublasLtCreate)
  R8LT_SYM(getVersion, FnVersion, cublasLtGetVersion)
  R8LT_SYM(descCreate, FnDescCreate, cublasLtMatmulDescCreate)
  R8LT_SYM(descSet, FnSet, cublasLtMatmulDescSetAttribute)
  R8LT_SYM(layCreate, FnLayCreate, cublasLtMatrixLayoutCreate)
  R8LT_SYM(laySet, FnSet, cublasLtMatrixLayoutSetAttribute)
  R8LT_SYM(prefCreate, FnPrefCreate, cublasLtMatmulPreferenceCreate)
  R8LT_SYM(prefSet, FnSet, cublasLtMatmulPreferenceSetAttribute)
  R8LT_SYM(prefDestroy, FnDestroy, cublasLtMatmulPreferenceDestroy)
  R8LT_SYM(heur, FnHeur, cublasLtMatmulAlgoGetHeuristic)
  R8LT_SYM(check, FnCheck, cublasLtMatmulAlgoCheck)
  R8LT_SYM(algoInit, FnAlgoInit, cublasLtMatmulAlgoInit)
  R8LT_SYM(cfgSet, FnCfgSet, cublasLtMatmulAlgoConfigSetAttribute)
  R8LT_SYM(cfgGet, FnCfgGet, cublasLtMatmulAlgoConfigGetAttribute)
  R8LT_SYM(capGet, FnCapGet, cublasLtMatmulAlgoCapGetAttribute)
  R8LT_SYM(matmul, FnMatmul, cublasLtMatmul)
#undef R8LT_SYM
  f.version = f.getVersion();
  if (f.create(&f.h) != 0) return nullptr;
  f.ok = true;
  return &f;
}

struct Geo {
  int layout, m, nn, k;
  int64_t ldw, ldd;
  bool f32out;
};

struct Desc {
  void* op = nullptr;
  void* a = nullptr;
  void* b = nullptr;
  void* d = nullptr;
};

static bool make_desc(Fns* F, const Geo& g, Desc& D) {
  const bool row = g.layout & 1, packed = g.layout >= 2;
  if (F->descCreate(&D.op, kCompute32F, CUDA_R_32F) != 0) return false;
  const int ta = (!row && !packed) ? kOpT : kOpN;
  const int tb = (row && !packed) ? kOpT : kOpN;
  if (F->descSet(D.op, kDescTransA, &ta, sizeof(ta)) || F->descSet(D.op, kDescTransB, &tb, sizeof(tb))) return false;
  const int bf = CUDA_R_16BF, dt = g.f32out ? CUDA_R_32F : CUDA_R_16BF;
  const uint64_t m = g.m, nn = g.nn, k = g.k;
  if (row) {
    if (F->layCreate(&D.a, bf, m, k, (int64_t)k)) return false;
    if (packed ? F->layCreate(&D.b, bf, k, nn, g.ldw) : F->layCreate(&D.b, bf, nn, k, g.ldw)) return false;
    if (F->layCreate(&D.d, dt, m, nn, g.ldd)) return false;
    const int order = kOrderRow;
    if (F->laySet(D.a, kLayOrder, &order, sizeof(order)) || F->laySet(D.b, kLayOrder, &order, sizeof(order)) ||
        F->laySet(D.d, kLayOrder, &order, sizeof(order))) return false;
  } else {
    if (packed ? F->layCreate(&D.a, bf, nn, k, g.ldw) : F->layCreate(&D.a, bf, k, nn, g.ldw)) return false;
    if (F->layCreate(&D.b, bf, k, m, (int64_t)k)) return false;
    if (F->layCreate(&D.d, dt, nn, m, g.ldd)) return false;
  }
  return true;
}

static bool cfg_set(Algo& a, int attr, int64_t v) {
  if (attr >= 7) {
    const uint16_t s = (uint16_t)v;
    return fns()->cfgSet(&a, attr, &s, sizeof(s)) == 0;
  }
  const uint32_t s = (uint32_t)v;
  return fns()->cfgSet(&a, attr, &s, sizeof(s)) == 0;
}

static void cfg_get(const Algo& a, int64_t* c9) {
  for (int i = 0; i < 9; ++i) {
    size_t wr = 0;
    if (i >= 7) {
      uint16_t s = 0;
      fns()->cfgGet(&a, i, &s, sizeof(s), &wr);
      c9[i] = s;
    } else {
      uint32_t s = 0;
      fns()->cfgGet(&a, i, &s, sizeof(s), &wr);
      c9[i] = s;
    }
  }
}

static uint64_t impl_flags(const Algo& a) {
  uint64_t f = 0;
  size_t wr = 0;
  if (fns()->capGet(&a, kCapFlags, &f, sizeof(f), &wr) != 0) return 0;
  return f;
}

static bool numerics_ok(const Algo& a, const int64_t* c9, bool f32out) {
  const uint64_t f = impl_flags(a);
  if ((f & kAccMask) != kAcc32F) return false;
  if (f & kInTF32) return false;
  const int64_t split = c9[2], red = c9[3];
  if (red != kRedNone && red != kRedCompute && !(f32out && red == kRedInplace)) return false;
  if (split > 1 && red == kRedNone) return false;
  return true;
}

static int64_t validate(Fns* F, const Desc& D, const Algo& a, bool f32out, int64_t ws_cap) {
  int64_t c9[9];
  cfg_get(a, c9);
  if (!numerics_ok(a, c9, f32out)) return -1;
  Heur r;
  memset(&r, 0, sizeof(r));
  if (F->check(F->h, D.op, D.a, D.b, D.d, D.d, &a, &r) != 0) return -1;
  if (r.state != 0 || (int64_t)r.workspaceSize > ws_cap) return -1;
  return (int64_t)r.workspaceSize;
}

static bool algo_from(Fns* F, const int64_t* c9, bool f32out, Algo& a) {
  memset(&a, 0, sizeof(a));
  const int dt = f32out ? CUDA_R_32F : CUDA_R_16BF;
  if (F->algoInit(F->h, kCompute32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, dt, dt, (int)c9[0], &a) != 0) return false;
  for (int i = 1; i < 9; ++i)
    if (!cfg_set(a, i, c9[i]) && c9[i] != 0) return false;
  return true;
}

struct Plan {
  int64_t key[16];
  Desc D;
  Algo algo;
  int64_t ws = -1;
};
static std::vector<Plan*> g_plans;

static Plan* get_plan(const Geo& g, const int64_t* c9, int64_t ws_cap) {
  int64_t key[16] = {g.layout, g.m, g.nn, g.k, g.ldw, g.ldd, g.f32out, c9[0], c9[1], c9[2], c9[3], c9[4], c9[5],
                     c9[6], c9[7], c9[8]};
  for (Plan* p : g_plans)
    if (!memcmp(p->key, key, sizeof(key))) return p;
  Fns* F = fns();
  Plan* p = new Plan();
  memcpy(p->key, key, sizeof(key));
  if (F && make_desc(F, g, p->D) && algo_from(F, c9, g.f32out, p->algo)) p->ws = validate(F, p->D, p->algo, g.f32out, ws_cap);
  g_plans.push_back(p);
  return p;
}

static Geo geo_of(int layout, int mode, int64_t ldw, int m, int n, int k) {
  Geo g;
  g.layout = layout;
  g.m = m;
  g.k = k;
  g.ldw = ldw;
  g.f32out = mode != 0;
  g.nn = mode == 1 ? 2 * n : n;
  g.ldd = g.nn;
  return g;
}

static void put_row(int64_t* row, const int64_t* c9, int64_t ws, int64_t waves) {
  for (int i = 0; i < 9; ++i) row[i] = c9[i];
  row[9] = ws;
  row[10] = waves;
  row[11] = 0;
}

static void heuristics(const std::vector<int64_t>& p, torch::Tensor out) {
  const int layout = (int)p[0], mode = (int)p[1];
  const int64_t ldw = p[2], ws_cap = p[3];
  const int m = (int)p[4], n = (int)p[5], k = (int)p[6], maxc = (int)p[7];
  int64_t* o = out.data_ptr<int64_t>();
  memset(o, 0, sizeof(int64_t) * (maxc + 1) * 12);
  Fns* F = fns();
  if (!F) return;
  o[1] = (int64_t)F->version;
  const Geo g = geo_of(layout, mode, ldw, m, n, k);
  Desc D;
  if (!make_desc(F, g, D)) { o[2] = -1; return; }
  void* pref = nullptr;
  if (F->prefCreate(&pref) != 0) return;
  const uint64_t cap = (uint64_t)ws_cap;
  const uint32_t redmask = (uint32_t)(kRedNone | kRedCompute | (mode != 0 ? kRedInplace : 0));
  F->prefSet(pref, kPrefWs, &cap, sizeof(cap));
  F->prefSet(pref, kPrefRed, &redmask, sizeof(redmask));
  std::vector<Heur> res(256);
  int cnt = 0;
  const int rc = F->heur(F->h, D.op, D.a, D.b, D.d, D.d, pref, 256, res.data(), &cnt);
  F->prefDestroy(pref);
  o[2] = rc;
  int w = 0;
  for (int i = 0; i < cnt && w < maxc; ++i) {
    if (res[i].state != 0) continue;
    int64_t c9[9];
    cfg_get(res[i].algo, c9);
    if (!numerics_ok(res[i].algo, c9, g.f32out)) continue;
    put_row(o + (size_t)(w + 1) * 12, c9, (int64_t)res[i].workspaceSize, (int64_t)(res[i].wavesCount * 1000.f));
    ++w;
  }
  o[0] = w;
}

static std::vector<uint32_t> cap_list(const Algo& a, int attr) {
  size_t bytes = 0;
  fns()->capGet(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {};
  std::vector<uint32_t> v(bytes / sizeof(uint32_t));
  if (fns()->capGet(&a, attr, v.data(), bytes, &bytes) != 0) return {};
  return v;
}

static uint32_t cap_int(const Algo& a, int attr) {
  uint32_t v = 0;
  size_t wr = 0;
  fns()->capGet(&a, attr, &v, sizeof(v), &wr);
  return v;
}

static void expand(const std::vector<int64_t>& p, torch::Tensor out) {
  const int layout = (int)p[0], mode = (int)p[10];
  const int64_t ws_cap = p[12], ldw = p[14];
  const int m = (int)p[16], n = (int)p[17], k = (int)p[18], maxc = (int)p[19];
  int64_t* o = out.data_ptr<int64_t>();
  memset(o, 0, sizeof(int64_t) * (maxc + 1) * 12);
  Fns* F = fns();
  if (!F) return;
  o[1] = (int64_t)F->version;
  const Geo g = geo_of(layout, mode, ldw, m, n, k);
  Desc D;
  if (!make_desc(F, g, D)) return;
  int64_t base[9];
  for (int i = 0; i < 9; ++i) base[i] = p[1 + i];
  Algo a0;
  if (!algo_from(F, base, g.f32out, a0)) return;
  std::vector<std::vector<int64_t>> cands;
  auto with = [&](int f, int64_t v) { std::vector<int64_t> c(base, base + 9); c[f] = v; return c; };
  if (cap_int(a0, kCapSplitK)) {
    const uint32_t rm = cap_int(a0, kCapRedMask);
    for (int s : {1, 2, 3, 4, 6, 8, 12, 16}) {
      if (s > 1 && (rm & kRedCompute)) { auto c = with(2, s); c[3] = kRedCompute; cands.push_back(c); }
      if (s > 1 && mode != 0 && (rm & kRedInplace)) { auto c = with(2, s); c[3] = kRedInplace; cands.push_back(c); }
      if (s == 1) { auto c = with(2, 1); c[3] = kRedNone; cands.push_back(c); }
    }
  }
  for (int64_t s = 0; s <= (int64_t)cap_int(a0, kCapSwz); ++s) cands.push_back(with(4, s));
  const int64_t cmax = std::min<int64_t>(cap_int(a0, kCapCustomMax), 15);
  for (int64_t c = 0; c <= cmax; ++c) cands.push_back(with(5, c));
  for (int cl : {0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) cands.push_back(with(8, cl));
  for (uint32_t st : cap_list(a0, kCapStages)) cands.push_back(with(6, st));
  for (uint32_t t : cap_list(a0, kCapTiles)) cands.push_back(with(1, t));
  int w = 0;
  std::vector<std::vector<int64_t>> seen;
  for (auto& c : cands) {
    if (w >= maxc) break;
    bool dup = false;
    for (auto& s : seen) dup = dup || s == c;
    if (dup) continue;
    seen.push_back(c);
    Algo a;
    if (!algo_from(F, c.data(), g.f32out, a)) continue;
    int64_t c9[9];
    cfg_get(a, c9);
    bool same = true;
    for (int i = 0; i < 9; ++i) same = same && c9[i] == c[i];
    if (!same) continue;
    const int64_t ws = validate(F, D, a, g.f32out, ws_cap);
    if (ws < 0) continue;
    put_row(o + (size_t)(w + 1) * 12, c9, ws, 0);
    ++w;
  }
  o[0] = w;
}

}

void r8lt_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  using namespace r8lt;
  std::lock_guard<std::mutex> lock(g_mu);
  if (variant == -1) {
    TORCH_CHECK(p.size() >= 8 && !out.is_cuda() && out.scalar_type() == torch::kLong, "r8lt heuristics args");
    heuristics(p, out);
    return;
  }
  if (variant == -3) {
    TORCH_CHECK(p.size() >= 20 && !out.is_cuda() && out.scalar_type() == torch::kLong, "r8lt expand args");
    expand(p, out);
    return;
  }
  TORCH_CHECK(p.size() >= 16, "r8lt: 16 run params expected");
  const int layout = (int)p[0], mode = (int)p[10];
  const int64_t c9[9] = {p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]};
  const int64_t ws_cap = p[12], ldw = p[14], lo_off = p[15];
  if (variant == -2) {
    TORCH_CHECK(p.size() >= 19 && !out.is_cuda() && out.scalar_type() == torch::kLong && out.numel() >= 4,
                "r8lt check args");
    int64_t* o = out.data_ptr<int64_t>();
    const Geo g = geo_of(layout, mode, ldw, (int)p[16], (int)p[17], (int)p[18]);
    Plan* pl = get_plan(g, c9, ws_cap);
    o[0] = pl->ws >= 0;
    o[1] = pl->ws;
    o[2] = pl->ws >= 0 ? (int64_t)impl_flags(pl->algo) : 0;
    o[3] = fns() ? (int64_t)fns()->version : -1;
    return;
  }
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "r8lt x");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dim() == 2 && out.size(0) == x.size(0), "r8lt out");
  TORCH_CHECK(out.scalar_type() == (mode == 0 ? torch::kBFloat16 : torch::kFloat32), "r8lt out dtype");
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == torch::kBFloat16 && W.is_contiguous(), "r8lt W");
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  const Geo g = geo_of(layout, mode, ldw, m, n, k);
  Plan* pl = get_plan(g, c9, ws_cap);
  TORCH_CHECK(pl->ws >= 0, "r8lt: config rejected (layout ", layout, " mode ", mode, " algo ", c9[0], " tile ", c9[1],
              ") at m ", m, " n ", n, " k ", k);
  Fns* F = fns();
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  void* ws = reinterpret_cast<void*>(p[11]);
  const bool xa = layout & 1;
  const float one = 1.f, zero = 0.f;
  const uint16_t* Wp = reinterpret_cast<const uint16_t*>(W.data_ptr());
  auto mm = [&](const void* w, void* d, const float* beta) {
    const void* A = xa ? x.data_ptr() : w;
    const void* B = xa ? w : x.data_ptr();
    const int rc = F->matmul(F->h, pl->D.op, &one, A, pl->D.a, B, pl->D.b, beta, d, pl->D.d, d, pl->D.d, &pl->algo, ws,
                             (size_t)pl->ws, s);
    TORCH_CHECK(rc == 0, "r8lt: cublasLtMatmul rc ", rc);
  };
  if (mode == 0) {
    mm(Wp, out.data_ptr(), &zero);
  } else if (mode == 1) {
    float* tmp = reinterpret_cast<float*>(p[13]);
    mm(Wp, tmp, &zero);
    const int rc = r8lt_add_halves(tmp, out.data_ptr<float>(), m, n, reinterpret_cast<void*>(s));
    TORCH_CHECK(rc == 0, "r8lt: add_halves launch rc ", rc);
  } else {
    mm(Wp, out.data_ptr(), &zero);
    mm(Wp + lo_off, out.data_ptr(), &one);
  }
}
"""
R10QK3_NIB = {1: (0, 8, 16, 24, 4, 12, 20, 28), 2: (0, 4, 8, 12, 16, 20, 24, 28)}
R10QK3_POS = {1: (7, 15, 23, 31, 11, 19, 27, 3), 2: (3, 19, 7, 23, 11, 27, 15, 31)}
R10QK3_DEC = {0: 2, 1: 5, 2: 0, 4: 2, 5: 5, 10: 2, 11: 2, 12: 2, 13: 2, 14: 2, 15: 2, 16: 2, 20: 2, 21: 5, 22: 5,
             23: 5, 30: 2, 31: 2, 32: 5, 33: 2, 35: 5,
             40: 2, 41: 2, 42: 2, 43: 2, 44: 2, 45: 5, 46: 2, 47: 2, 50: 2, 51: 2, 52: 2, 53: 2, 60: 5, 61: 2,
             141: 2, 142: 2, 143: 2, 144: 2, 145: 2, 146: 2, 147: 2, 148: 2, 149: 2, 150: 2, 151: 2, 154: 2, 155: 2, 156: 2, 158: 2, 162: 2,
             70: 2, 71: 2, 72: 2, 73: 2, 74: 2, 75: 2, 76: 2, 77: 5, 78: 2, 79: 2, 80: 2, 81: 2}
R10QK3_G4, R10QK3_G16, R10QK3_G8, R10QK3_G4W2 = (1, 1, 4, 8, 4), (1, 1, 16, 8, 1), (1, 1, 8, 8, 2), (1, 2, 4, 8, 4)
def _r10qk3_geo(v):
    if 40 <= v <= 49 or 70 <= v <= 75 or v == 80:
        return R10QK3_G16
    if 50 <= v <= 59 or v == 79:
        return R10QK3_G8
    if v == 61:
        return R10QK3_G4W2
    if 140 <= v <= 149:
        return (1, 4, 2, 8, 8)
    return R10QK3_G4
R10QK3_TWIN = (0, 1, 2, 4, 5)
R10QK3_ESC_CAP = 32
R10QK3_CACHE = {}
def _r10qk3_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r10qk3_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _r10qk3_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in mma A-fragment order (Nathen)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _r10qk3_c12(v, kind):
    """Nathen's 12-bit unit format: [r, c, 1536] = 512 B low bytes (values 0-15) | 512 B (16-31) | 512 B code words
    (per lane 4 x u32: 8 x 3-bit delta of the 7 high exponent bits from the matrix base + 8 sign bits). Values outside
    the 8-wide base window are stored with delta 0 and listed as escapes (r, c, lane, value, xor7)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(R10QK3_NIB[kind], device=dev).long()
    pos = torch.tensor(R10QK3_POS[kind], device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _r10qk3_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def _r10qk3_c12_unpack(data, base, esc, kind):
    """Inverse of _r10qk3_c12 (Nathen's pack-time exactness proof)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = torch.tensor(R10QK3_NIB[kind], device=dev).long()
    pos = torch.tensor(R10QK3_POS[kind], device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def _r10qk3_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _r10qk3_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def _r10qk3_stream(data, esc, rt, wr, wk, ku, s):
    """Stream order [ku][G warps][unit] and per-warp escape lists (Nathen sm_stream); None if a list overflows."""
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    tab = torch.full((G, R10QK3_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if esc is not None and esc[0].numel():
        er, ec, el, ev, x7 = esc
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > R10QK3_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        tab[g_s, rank] = _r10qk3_i32(entry)
    return wp, tab
def _r10qk3_t01(base, kind, dec):
    if kind == 2:
        t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
        t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
        v = t0 | t1 << 32
        return v - 2 ** 64 if v >= 2 ** 63 else v
    return base * 0x01010101 if dec == 2 else (base << 8 | base << 24)
def R10QK3_PACK(w, layer, n, variant, force_twin=False):
    if layer != "qkv_gate" or n != 2304:
        raise ValueError("r10qk3: qkv_gate only")
    v = int(variant)
    if v not in R10QK3_DEC:
        raise ValueError("r10qk3: unknown variant %d" % v)
    dec = R10QK3_DEC[v]
    kind = 2 if dec == 0 else 1
    wq = w[layer][:n].contiguous() if isinstance(w, dict) else w[:n].contiguous()
    geo = _r10qk3_geo(v)
    key = (kind, geo, int(wq.data_ptr()), tuple(wq.shape), bool(force_twin))
    if key not in R10QK3_CACHE:
        units = _r10qk3_units(wq)
        res = None
        if not force_twin:
            data, base, esc = _r10qk3_c12(units, kind)
            if torch.equal(_r10qk3_c12_unpack(data, base, esc, kind), units):
                st = _r10qk3_stream(data, esc, *geo)
                if st is not None:
                    res = (1, st[0], st[1], base, int(esc[0].numel()))
        if res is None:   # Nathen's whole-matrix BF16 twin (same launch shape on uncompressed weights)
            st = _r10qk3_stream(_r10qk3_bf16_bytes(units), None, *geo)
            res = (0, st[0], st[1], 0, 0)
        fmt, wp, tab, base, nesc = res
        W = torch.cat([wp.view(torch.uint8).reshape(-1), tab.view(torch.uint8).reshape(-1)]).contiguous()
        R10QK3_CACHE[key] = (W, fmt, wp.numel(), base, nesc)
    W, fmt, off, base, nesc = R10QK3_CACHE[key]
    if fmt == 0 and v not in R10QK3_TWIN:
        raise ValueError("r10qk3: 12-bit escape list overflow and variant %d has no BF16 twin" % v)
    return W, [fmt, off, _r10qk3_t01(base, kind, dec) if fmt else 0, kind, nesc]
R10QK7_SMEM_MAX = 232448
R10QK7_CTILE = 6144
R10QK7_NWGC = 2
R10QK7_CACHE = {}
R10QK7_BN = {0: 32, 40: 32, 41: 32, 50: 32}
R10QK7_WIN = (40, 41, 50)
R10QK7_LAYL = (50,)
R10QK7_SPLIT = {20: (4, 2), 21: (4, 2), 22: (4, 3)}
def _r10qk7_table(pair):
    """pair: int32 tensor of exponent pairs (0..127). T[0] = 0, T[1..7] = the 7 most frequent nonzero pairs."""
    hist = torch.bincount(pair.flatten(), minlength=128).cpu()
    hist[0] = 0
    order = torch.argsort(hist, descending=True, stable=True).tolist()
    T = [0] + [p for p in order if hist[p] > 0][:7]
    for p in range(1, 128):
        if len(T) == 8:
            break
        if p not in T:
            T.append(p)
    lut = torch.full((128,), -1, dtype=torch.int32)
    for i, p in enumerate(T):
        lut[p] = i
    return T, lut.to(pair.device)
def _r10qk7_frag(t, N, K):
    """[N, K] -> [N/64, K/64, 4 warps, 4 slabs, 32 lanes, 8 elements] in the wgmma register-A fragment order."""
    v = t.reshape(N // 64, 4, 2, 8, K // 64, 4, 2, 4, 2)
    return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).reshape(N // 64, K // 64, 4, 4, 32, 8)
def _r10qk7_wtable(pair):
    """Window table: T = [base .. base + 7], base = argmax of the 8-wide window weight count (Nathen's 12-bit rule)."""
    hist = torch.bincount(pair.flatten(), minlength=128).cpu()
    win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    T = list(range(base, base + 8))
    lut = torch.full((128,), -1, dtype=torch.int32)
    for i, p in enumerate(T):
        lut[p] = i
    return T, lut.to(pair.device)
class _R10qk7Enc:
    """Compressed weights of one BF16 matrix: .data uint8 [N/64 * K/64 * 6144], .tword (table T as one 64-bit word),
    raw escape coordinates (.er, .ec, .ev) and per-split escape lists (built lazily, cached: params hold raw ptrs)."""
    def __init__(self, W, window=False, layout_l=False):
        assert W.dtype == torch.bfloat16 and W.dim() == 2
        N, K = W.shape
        assert N % 64 == 0 and K % 64 == 0
        self.N, self.K = N, K
        b = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        pair = (b >> 8) & 0x7F
        T, lut = _r10qk7_wtable(pair) if window else _r10qk7_table(pair)
        self.T = T
        idx = lut[pair.long()]
        esc = idx < 0
        r, c = esc.nonzero(as_tuple=True)
        self.er, self.ec, self.ev = r.to(torch.int64), c.to(torch.int64), b[r, c].to(torch.int64)
        b = torch.where(esc, torch.zeros_like(b), b)
        idx = torch.where(esc, torch.zeros_like(idx), idx)
        code = (idx | (((b >> 15) & 1) << 3)).to(torch.int64)
        low = (b & 0xFF).to(torch.uint8)
        del pair, esc
        cF = _r10qk7_frag(code, N, K)
        word = torch.zeros(cF.shape[:-1], dtype=torch.int64, device=W.device)
        self.layout_l = layout_l
        for e in range(8):
            ix, sg = cF[..., e] & 7, cF[..., e] >> 3
            if layout_l:
                if e < 4:
                    word |= (ix << (8 * e)) | (sg << (8 * e + 7))
                else:
                    j = e - 4
                    word |= (ix << (8 * j + 4)) | (sg << ((8 * j + 11) % 32))
            elif e < 4:
                word |= (ix << (4 * e)) | (sg << (8 * e + 7))
            else:
                word |= (ix << (16 + 4 * (e - 4))) | (sg << (8 * (e - 4) + 3))
        word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
        del cF, code
        RT, KB = N // 64, K // 64
        lF = _r10qk7_frag(low, N, K)
        low_b = lF.reshape(RT, KB, 4, 2, 2, 32, 8).permute(0, 1, 2, 3, 5, 4, 6).reshape(RT, KB, 4, 1024)
        code_b = word.permute(0, 1, 2, 4, 3).contiguous().view(torch.uint8).reshape(RT, KB, 4, 512)
        self.data = torch.cat([low_b, code_b], dim=3).contiguous().view(-1)
        del lF, low_b, code_b, word
        self.tword = sum(int(v) << (8 * i) for i, v in enumerate(T))
        self.n_esc = int(r.numel())
        self.bits_per_weight = (self.data.numel() + 8 * self.n_esc) * 8 / (N * K)
        self._esc = {}
    def escapes(self, S, TS=1):
        """(lists [grid * 4 * wcap, 2] int32, wcap) for split-K S and TS token tiles (see the module doc)."""
        key0 = (S, TS)
        if key0 in self._esc:
            return self._esc[key0]
        N, K = self.N, self.K
        KB = K // 64
        RT = N // 64
        dev = self.data.device
        r, c, v = self.er, self.ec, self.ev
        rt, rl = r // 64, r % 64
        w, rr = rl // 16, rl % 16
        kb = c // 64
        s = ((kb + 1) * S - 1) // KB
        kb_lo = (s * KB) // S
        kl = c - 64 * kb_lo
        nkeys = RT * S * 4
        key = (rt * S + s) * 4 + w
        order = torch.argsort(key * K + kl, stable=True)
        key, kl, rr, v = key[order], kl[order], rr[order], v[order]
        cnt = torch.bincount(key, minlength=nkeys) if key.numel() else torch.zeros(nkeys, dtype=torch.int64,
                                                                                    device=dev)
        wcap = int(cnt.max()) + 1 if cnt.numel() else 1
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(key.numel(), device=dev) - start[key]
        blk = torch.zeros((nkeys, wcap, 2), dtype=torch.int64, device=dev)
        blk[..., 0] = 0xFFFFF
        blk[key, pos, 0] = kl | (rr << 24)
        blk[key, pos, 1] = v << 16
        blk = blk.view(RT, 1, S, 4, wcap, 2).expand(RT, TS, S, 4, wcap, 2).reshape(-1, 2)
        blk = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32).contiguous()
        res = (blk, wcap)
        self._esc[key0] = res
        return res
    def stats(self):
        return (f"{self.data.numel() / 2 ** 20:.2f} MiB + {self.n_esc} escapes ({100 * self.n_esc / (self.N * self.K):.4f}%)"
                f" = {self.bits_per_weight:.3f} bits/w, T = [" + ",".join(f"{v:#04x}" for v in self.T) + "]")
def _r10qk7_encode(W, window=False, layout_l=False):
    return _R10qk7Enc(W, window, layout_l)
def R10QK7_PACK(w, layer, n, variant):
    if layer != "qkv_gate" or n != 2304:
        raise ValueError("r10qk7: qkv_gate only")
    v = int(variant)
    bn = R10QK7_BN[v]
    kps = 4
    W = w[layer][:n].contiguous() if isinstance(w, dict) else w[:n].contiguous()
    win = v in R10QK7_WIN
    lay = v in R10QK7_LAYL
    key = (int(W.data_ptr()), tuple(W.shape), win, lay)
    if key not in R10QK7_CACHE:
        R10QK7_CACHE[key] = _r10qk7_encode(W, win, lay)
    enc = R10QK7_CACHE[key]
    N, K = enc.N, enc.K
    tiles, KB = N // 64, K // 64
    S = max(1, min(3, 132 // tiles))
    while S > 1 and KB // S < 8:
        S -= 1
    if v in R10QK7_SPLIT:
        S = R10QK7_SPLIT[v][0]
    blk, wcap = enc.escapes(S, 1)
    nj = bn // 8
    capj = -(-nj // S)
    fixed = 1024 + (S * capj * 2048 if S > 1 else 0) + 32 * wcap + 8
    sb = kps * (R10QK7_CTILE + bn * 128)
    st = (R10QK7_SMEM_MAX - fixed) // (sb + 16)
    if v in R10QK7_SPLIT:
        st = min(st, R10QK7_SPLIT[v][1])
    assert st >= 2 and st * sb >= R10QK7_NWGC * bn * 256 + 4 * bn * 48, "r10qk7: ring too small"
    smem = fixed + st * (sb + 16)
    grid = tiles * S
    data = enc.data.view(-1)
    pad = (-data.numel()) % 16
    parts = [data] + ([torch.zeros(pad, dtype=torch.uint8, device=data.device)] if pad else [])
    off = data.numel() + pad
    Wt = torch.cat(parts + [blk.contiguous().view(torch.uint8).view(-1)]).contiguous()
    tw = enc.tword - (1 << 64) if enc.tword >= (1 << 63) else enc.tword
    return Wt, [bn, N, K, S, st, smem, grid, 0, 1, tw, off, wcap]
_R10QK7_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <vector>

#define OKCCW_HMODE 0
#undef OKCCW_WIN
#define OKCCW_WIN 0
#undef OKCCW_ADEC
#define OKCCW_ADEC 0
namespace r10qk7a {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCCW_NO_SM90A,
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cl,
    _CU_mbar_arrive_if,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s,
    _CU_mbar_init_p_3,
    _CU_bulk_g2s_p,
    _CU_tma3d_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_OKCCW_STASYNC_B32,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCCW_NO_SM90A_2,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCCW_NO_SM90A_3,
    _CU_wg_wait,
    _CU_OKCCW_NO_SM90A_4,
    _CU_fence_reg,
    _CU_named_sync_2,
    _CU_named_arrive,
    _CU_st_sh_v4_2,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_prmt,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_bf16f,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_st_gl_v4,
    _CU_dec8,
    _CU_dec8a,
    _CU_dec_block_2,
    _CU_OKCCW_HMODE,
    _CU_wgmma_rs_,
    _CU_OKCCW_NO_SM90A_5,
    """
""",
    _CU_Args_2,
    """template <int NWG, int BN, int KPS>
""",
    _CU_cwk,
    _CU_mbar_wait_16,
    _CU_ld_sh_bf16f_2,
    _CU_ow,
    _CU_ow_2,
    _CU_q,
    _CU_tk,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int NWG, int BN, int KPS>
""",
    _CU_launch_11,
    """#undef OKCCW_WIN
#define OKCCW_WIN 1
#undef OKCCW_ADEC
#define OKCCW_ADEC 0
namespace r10qk7w {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCCW_NO_SM90A,
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cl,
    _CU_mbar_arrive_if,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s,
    _CU_mbar_init_p_3,
    _CU_bulk_g2s_p,
    _CU_tma3d_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_OKCCW_STASYNC_B32,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCCW_NO_SM90A_2,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCCW_NO_SM90A_3,
    _CU_wg_wait,
    _CU_OKCCW_NO_SM90A_4,
    _CU_fence_reg,
    _CU_named_sync_2,
    _CU_named_arrive,
    _CU_st_sh_v4_2,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_prmt,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_bf16f,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_st_gl_v4,
    _CU_dec8,
    _CU_dec8a,
    _CU_dec_block_2,
    _CU_OKCCW_HMODE,
    _CU_wgmma_rs_,
    _CU_OKCCW_NO_SM90A_5,
    """
""",
    _CU_Args_2,
    """template <int NWG, int BN, int KPS>
""",
    _CU_cwk,
    _CU_mbar_wait_16,
    _CU_ld_sh_bf16f_2,
    _CU_ow,
    _CU_ow_2,
    _CU_q,
    _CU_tk,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int NWG, int BN, int KPS>
""",
    _CU_launch_11,
    """#undef OKCCW_WIN
#define OKCCW_WIN 1
#undef OKCCW_ADEC
#define OKCCW_ADEC 1
namespace r10qk7v {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCCW_NO_SM90A,
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cl,
    _CU_mbar_arrive_if,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s,
    _CU_mbar_init_p_3,
    _CU_bulk_g2s_p,
    _CU_tma3d_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_OKCCW_STASYNC_B32,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCCW_NO_SM90A_2,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCCW_NO_SM90A_3,
    _CU_wg_wait,
    _CU_OKCCW_NO_SM90A_4,
    _CU_fence_reg,
    _CU_named_sync_2,
    _CU_named_arrive,
    _CU_st_sh_v4_2,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_prmt,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_bf16f,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_st_gl_v4,
    _CU_dec8,
    _CU_dec8a,
    _CU_dec_block_2,
    _CU_OKCCW_HMODE,
    _CU_wgmma_rs_,
    _CU_OKCCW_NO_SM90A_5,
    """
""",
    _CU_Args_2,
    """template <int NWG, int BN, int KPS>
""",
    _CU_cwk,
    _CU_mbar_wait_16,
    _CU_ld_sh_bf16f_2,
    _CU_ow,
    _CU_ow_2,
    _CU_q,
    _CU_tk,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int NWG, int BN, int KPS>
""",
    _CU_launch_11,
    """void r10qk7_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(p.size() >= 12, "r10qk7: params");
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "r10qk7: W");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "r10qk7: x");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous(), "r10qk7: out");
  TORCH_CHECK(p[10] > 0 && p[10] % 16 == 0 && p[10] < W.numel(), "r10qk7: escape offset");
  long long q[12];
  for (int i = 0; i < 12; ++i) q[i] = (long long)p[i];
  q[0] = (long long)x.size(0);
  q[7] = 0;
  q[10] = (long long)reinterpret_cast<uintptr_t>(W.data_ptr<uint8_t>() + p[10]);
  TORCH_CHECK(q[1] == out.size(1) && q[2] == x.size(1) && out.size(0) == x.size(0) && x.size(0) <= 32, "r10qk7: shapes");
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const void* Wc = W.data_ptr();
  int rc = -99;
  const CUtensorMapL2promotion P256 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B, PNONE = CU_TENSOR_MAP_L2_PROMOTION_NONE;
  switch ((int)variant) {
    case 0: rc = r10qk7a::launch<1, 32, 4>(Wc, x.data_ptr(), out.data_ptr(), q, s, P256); break;
    case 40: rc = r10qk7w::launch<1, 32, 4>(Wc, x.data_ptr(), out.data_ptr(), q, s, P256); break;
    case 41: rc = r10qk7w::launch<1, 32, 4>(Wc, x.data_ptr(), out.data_ptr(), q, s, PNONE); break;
    case 50: rc = r10qk7v::launch<1, 32, 4>(Wc, x.data_ptr(), out.data_ptr(), q, s, P256); break;
    default: break;
  }
  TORCH_CHECK(rc == 0, "r10qk7: variant ", variant, " rc ", rc);
}
""",
])
_R10QK7_HOST = ""
R10RO_SLOT = 256
R10RO_NSLOT = 120
_R10RO_SO = {50: 4, 51: 4, 52: 8, 53: 8, 54: 4, 55: 4, 56: 4, 57: 4, 67: 4, 68: 4}
def _r10ro_wpack(W):
    """[N, K] bf16 -> [N/64][K/64][64 x 64] smem images, 16-byte chunk c of row r at chunk c ^ (r % 8) (= s54 wpack)."""
    N, K = W.shape
    NT, KB = N // 64, K // 64
    v = W.contiguous().view(NT, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=W.device)
    idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] % 8)
    return v[:, :, r[:, None], idx, :].contiguous().view(NT, KB, 64 * 64)
_R10RO_OL = {38: (128, 0), 39: (128, 1), 46: (64, 0), 47: (64, 1), 114: (64, 0),
             115: (64, 1)}
def _r10ro_olpack(W, bk, so):
    """Nathen's OLAYER pack (= s57's o m128 route PACK): [128 row tiles][16 k64 blocks][64 x 64] 128B-swizzled images.
    so: stage-major [IT stages][128 row tiles][BK / 64 blocks] so every stage reads one contiguous region."""
    cols = torch.arange(64, device=W.device)[None, :] ^ (torch.arange(64, device=W.device)[:, None] & 7) * 8
    tiled = W.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    p = tiled.gather(-1, cols.expand(128, 16, 64, 64)).contiguous()
    if so:
        sb = bk // 64
        p = p.view(128, 16 // sb, sb, 64, 64).permute(1, 0, 2, 3, 4).contiguous()
    return p
def R10RO_PACK(w, layer, n, variant):
    if variant in _R10RO_OL:
        if layer != "o" or n != 8192:
            raise ValueError("r10ro ol: o only")
        bk, so = _R10RO_OL[variant]
        return _r10ro_olpack(w["o"].contiguous(), bk, so), [so]
    if layer != "router" or n != 256 or not (0 <= variant < R10RO_NSLOT):
        raise ValueError("r10ro: router only")
    Wr = w["router"]
    hi = Wr.to(torch.bfloat16)
    lo = (Wr.float() - hi.float()).to(torch.bfloat16)
    ph = _r10ro_wpack(hi).view(4, 128, 1, 4096)
    pl = _r10ro_wpack(lo).view(4, 128, 1, 4096)
    rp4 = torch.cat([ph, pl], 2).contiguous()
    if variant in _R10RO_SO:
        nk = _R10RO_SO[variant]
        rp4 = rp4.view(4, 128 // nk, nk, 8192).permute(2, 0, 1, 3).contiguous()
    rp = rp4.view(-1).view(torch.uint8)
    off = (rp.numel() + 63) // 64 * 64
    buf = torch.zeros(off + R10RO_SLOT * R10RO_NSLOT, dtype=torch.uint8, device=Wr.device)
    buf[: rp.numel()].copy_(rp)
    flags = 8 | 64 | (512 if variant in (32, 33, 34, 37, 44, 45, 54, 55) else 0) | (1024 if variant in _R10RO_SO else 0)
    if 70 <= variant <= 81:
        flags |= (2048, 4096, 8192)[(variant - 70) % 3]
    if variant in (82, 83, 84):
        flags |= 128
    if variant in (4, 9, 10, 13, 14, 15, 27, 67, 68, 88, 113):
        flags |= 2048
    if variant in (16, 17, 18, 19, 27):
        flags |= 65536
    if variant in (24, 25, 26):
        flags |= 32768
    if variant in (64, 65, 89):
        flags |= 16384
    return buf, [off + R10RO_SLOT * variant, 0, flags]
_R10RO_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace r10ro { namespace rt {

""",
    _CU___CUDA_ARCH__,
    """#define R10RO_RT_NO_SM90A 1
#else
#define R10RO_RT_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_try,
    _CU_pol_last,
    _CU_pol_normal,
    """__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
""",
    _CU_pol_first,
    _CU_bulk_g2s,
    _CU_mapa,
    _CU_cluster_arrive_relaxed_2,
    _CU_cluster_wait_acq,
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    _CU_ld_sh_bf16f,
    _CU_st_sh_v4_2,
    _CU_red_v4,
    """__device__ __forceinline__ void wg_fence() {
#if !R10RO_RT_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !R10RO_RT_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !R10RO_RT_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_sel4,
    _CU_prmt,
    _CU_dec8,
    _CU_dec_block_3,
    _CU_wgmma_ss,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_ss', 'R10RO_RT_NO_SM90A', (8, 16, 32, 64, 128, 192, 256)),
    _wgmma_specs('wgmma_rs', 'R10RO_RT_NO_SM90A', (16, 32, 64, 128, 256), rs=True),
    """
constexpr int R_KB = 128, R_N = 256;
""",
    _CU_Args_4,
    _CU_Cfg_2.replace('NST', 'NSX').replace('= NSL *', '= (WRES ? NK : NSL) *').replace("""128;
  static""", """128;
  static constexpr bool WRES = NST < 0;
  static constexpr int NSX = NST < 0 ? -NST : NST;
  static"""),
    _CU_zero_tile,
    _CU_publish,
    """template <int BN, int JH, int P>
""",
    _CU_send_half,
    """template <int BN, int JH, int P>
__device__ __forceinline__ void stage_half(const float (&acc)[BN / 2], uint32_t sb, int ct) {
#pragma unroll
  for (int jj = 0; jj < JH; ++jj)
    st_sh_v4(sb + (uint32_t)((jj * 128 + ct) * 16), acc[4 * (P * JH + jj)], acc[4 * (P * JH + jj) + 1],
             acc[4 * (P * JH + jj) + 2], acc[4 * (P * JH + jj) + 3]);
}

""",
    _CU_PAIR,
    _CU_rtk,
    _CU_R10RO_RT_NO_SM90A,
    _CU_tile_2,
    _CU_mbar_expect_tx_3,
    _CU_tma2d,
    """#pragma unroll
      for (int i = 0; i < NK; ++i) {
        mbar_expect_tx(bars + 8 * i, (uint32_t)C::WB);
        bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C::WB, bars + 8 * i, pw);
      }
    } else {
""",
    _CU_mbar_expect_tx_2.replace("""pw);
        }
      """, """pw);
            }
          }
        }
      }
      if (!hl && (a.flags & 16384)) {
        if constexpr (!(OPT & 8))
          for (int i = 0; i < C::NSL; ++i)
            tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
      }
      if constexpr (C::WRES) {
        for (int i = C::NSL; i < NK; ++i) {
          mbar_expect_tx(bars + 8 * i, (uint32_t)((OPT & 16) ? 0 : C::WB));
          if constexpr (!(OPT & 16)) {
            if (a.flags & 65536) {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
              bulk_g2s(base + (uint32_t)(i * C::WB + C::WB / 2), wsrc + (size_t)i * wstp + C::WB / 2, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            } else {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C::WB, bars + 8 * i, pw);
            }
          }
        }
      """).replace('* C::WB, (uint32_t)C', """* C::WB / 2), bars + 8 * i, pw);
              bulk_g2s(base + (uint32_t)(i * C::WB + C::WB / 2), wsrc + (size_t)i * wstp + C::WB / 2, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            } else {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C""").replace('size_t)i * C::WB /', 'size_t)i * wstp, (uint32_t)(C::WB /').replace(""", (kb0 + i) * 64, xt, bars + 8 * i, px);
          bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp""", """, (kb0 + i) * 64, xt, bars + 8 * i, px);
          if constexpr (!(OPT & 16)) {
            if (a.flags & 65536) {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp""").replace("""XB));
          tma2d(""", """XB)));
          if constexpr (!(OPT & 8)) tma2d(""").replace('(C::WB + C::', '(C::WB) + ((OPT & 8) ? 0 : C::').replace(' (uint32_t)(C::WB)', ' (uint32_t)(((OPT & 16) ? 0 : C::WB)').replace(""";
        }""", """;
        } else if (a.flags & 16384) {
          mbar_expect_tx(bars + 8 * i, (uint32_t)(((OPT & 16) ? 0 : C::WB) + ((OPT & 8) ? 0 : C::XB)));
          if constexpr (!(OPT & 16)) {
            if (a.flags & 65536) {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
              bulk_g2s(base + (uint32_t)(i * C::WB + C::WB / 2), wsrc + (size_t)i * wstp + C::WB / 2, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            } else {
              bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C::WB, bars + 8 * i, pw);
            }
          }
        }""").replace(')i * C::WB + C', ')i * wstp + C').replace(' C::WB,', ' wstp,'),
    _CU_mbar_wait_15,
    _CU___syncwarp.replace("""WB;
""", """WB;
        const size_t wstp = (a.flags & 1024) ? (size_t)4 * C::S * C::WB : (size_t)C::WB;
""").replace(' = a', ' = (a.flags & 1024) ? a.Wp + ((size_t)rt * C::S + s) * C::WB : a').replace(' = pol_last', ' = (a.flags & 8192) ? pol_normal() : pol_last').replace(' pol_first', ' (a.flags & 4096) ? pol_normal() : pol_first').replace('1)', '1 && !(OPT & 2048))'),
    _CU_sl.replace("""pw);
          }
        """, """pw);
            }
          }
          }
        """).replace('* C::WB, (uint32_t)C', """* C::WB / 2), bars + 8 * i, pw);
              bulk_g2s(base + (uint32_t)(sl * C::WB + C::WB / 2), wsrc + (size_t)i * wstp + C::WB / 2, (uint32_t)(C::WB / 2), bars + 8 * i, pw);
            } else {
              bulk_g2s(base + (uint32_t)(sl * C::WB), wsrc + (size_t)i * wstp, (uint32_t)C""").replace('size_t)i * C::WB /', 'size_t)i * wstp, (uint32_t)(C::WB /').replace(""" + i) * 64, tt * BN, bars + 8 * i, px);
            bulk_g2s(base + (uint32_t)(sl * C::WB), wsrc + (size_t)i * wstp""", """ + i) * 64, tt * BN, bars + 8 * i, px);
            if constexpr (!(OPT & 16)) {
            if (a.flags & 65536) {
              bulk_g2s(base + (uint32_t)(sl * C::WB), wsrc + (size_t)i * wstp""").replace("""XB));
            tma2d(""", """XB)));
            if constexpr (!(OPT & 8)) tma2d(""").replace('(C::WB + C::', '(C::WB) + ((OPT & 8) ? 0 : C::').replace(' (uint32_t)(C::WB)', ' (uint32_t)(((OPT & 16) ? 0 : C::WB)').replace(""";
          }""", """;
          } else if constexpr (C::WRES) {
            mbar_expect_tx(bars + 8 * i, (uint32_t)((OPT & 8) ? 0 : C::XB));
            if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + sl * C::XB), &tmx, (kb0 + i) * 64, tt * BN, bars + 8 * i, px);
          }""").replace('i * C::WB + ', 'i * wstp + ').replace(' C::WB,', ' wstp,'),
    _CU_peer,
    _CU_mbar_wait_7.replace('(sl', '((C::WRES ? i : sl)'),
    _CU_wg_commit,
    """#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wgmma_ss<BN>(acc, desc_sw128(sw + 8192 + kk * 32), desc_sw128(sx + kk * 32));
        } else {
          if constexpr (!(OPT & 4)) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint64_t db = desc_sw128(sx + kk * 32);
            wgmma_ss<BN>(acc, desc_sw128(sw + kk * 32), db);
            wgmma_ss<BN>(acc, desc_sw128(sw + 8192 + kk * 32), db);
          }
          }
        }
        wg_commit();
      }
      if (C::RING && i >= 1 && i - 1 < NK - C::NSL) {
        if constexpr (hl) wg_wait<2>(); else wg_wait<1>();
        if constexpr ((OPT & 2048) != 0 && !hl && !C::WRES) {
          asm volatile("bar.sync 9, 128;" ::: "memory");
          if (ct == 0) {
            const int j = i - 1 + C::NSL, sl2 = j % C::NSL;
            const uint64_t pw2 = pol_first(), px2 = pol_last();
            const uint8_t* wsrc2 = (a.flags & 1024) ? a.Wp + ((size_t)rt * C::S + s) * C::WB : a.Wp + ((size_t)rt * R_KB + kb0) * C::WB;
            const size_t wstp2 = (a.flags & 1024) ? (size_t)4 * C::S * C::WB : (size_t)C::WB;
            mbar_expect_tx(bars + 8 * j, (uint32_t)(((OPT & 16) ? 0 : C::WB) + ((OPT & 8) ? 0 : C::XB)));
            if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + sl2 * C::XB), &tmx, (kb0 + j) * 64, tt * BN, bars + 8 * j, px2);
            if constexpr (!(OPT & 16)) bulk_g2s(base + (uint32_t)(sl2 * C::WB), wsrc2 + (size_t)j * wstp2, (uint32_t)C::WB, bars + 8 * j, pw2);
          }
        } else {
          if (lane == 0) mbar_arrive(emp + 8 * (i - 1));
        }
      }
    }
  }
  wg_wait<0>();
""",
    _CU_mp,
    """#pragma unroll
    for (int jj = 0; jj < C::J; ++jj) {
      const float4 v = ld_sh_v4(mp + (uint32_t)(jj * 512));
      acc[4 * jj] += v.x; acc[4 * jj + 1] += v.y; acc[4 * jj + 2] += v.z; acc[4 * jj + 3] += v.w;
    }
  }
  constexpr int JH = C::JH;
  const int j0 = PAIR ? h * JH : 0;
  float kept[4 * JH];
  if (PAIR) {
    if (!ph) {
      if constexpr ((OPT & 256) != 0) {
        const uint32_t stg = base + (uint32_t)C::X_OFF;
        if (h == 0) stage_half<BN, JH, 1>(acc, stg, ct);
        else stage_half<BN, JH, 0>(acc, stg, ct);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 7, 128;" ::: "memory");
        cluster_wait_acq();
        if (ct == 0) {
          bulk_s2c(rbp, stg, (uint32_t)(JH * 128 * 16), rmp);
          asm volatile("cp.async.bulk.commit_group;" ::: "memory");
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        }
      } else {
        cluster_wait_acq();
        if (h == 0) send_half<BN, JH, 1>(acc, rbp, rmp, ct);
        else send_half<BN, JH, 0>(acc, rbp, rmp, ct);
      }
    }
    if (h == 0) {
#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_kept,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_mbar_wait_cl_3,
    _CU_kept_3.replace("""6) {
""", """6) {
#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
""").replace("""{
    """, """{
    float sink = 0.f;
#pragma unroll
    for (int i = 0; i < 4 * JH; ++i) sink += kept[i];
    if (a.flags & (1 << 30)) a.out[ct] = sink;
    """),
    _CU_f32.replace("""{
      """, """{
      const int i = (OPT & 32) ? (i0 + r8rot) % r8tot : i0;
      """).replace('16; i ', """16;
    const int r8rot = ((OPT & 32) && r8tot > 0) ? (int)(((unsigned)s * 2654435761u) % (unsigned)r8tot) : 0;
    for (int i0 = ct; i0 < r8tot; i0 """).replace('for (int i = ct; i <', 'const int r8tot ='),
    _CU_v0_4,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    _CU_NST,
    _CU_launch_6,
    """template <int BN, int NK>
struct PCfg {
  static constexpr int NPH = 2;
  static constexpr int S = R_KB / NK;
  static constexpr int WB = 16384;
  static constexpr int XB = BN * 128;
  static constexpr int X_OFF = NK * WB;
  static constexpr int PX = NK * XB;
  static constexpr int RECV_OFF = X_OFF + NPH * PX;
  static constexpr int RECV = BN * 128;
  static constexpr int BAR_OFF = RECV_OFF + NPH * RECV;
  static constexpr int NB = NPH * NK + NPH;
  static constexpr int SMEM = 1024 + BAR_OFF + 8 * NB + 64;
  static constexpr int SROW = 272;
  static constexpr int NCOMP = 4 * S;
  static constexpr int NZ = 4;
  static constexpr int NTHR = 256;
  static constexpr int NTILE = 4 * NPH * 2;
  static constexpr int CONTRIB = S / 2;
  static constexpr int TOKT = BN / 2;
  static constexpr int J = BN / 8, JH = J / 2;
  static_assert(BN % 16 == 0 && BN >= 32 && BN <= 256, "BN");
  static_assert(R_KB % NK == 0 && S % 2 == 0, "slices");
  static_assert(NTILE <= 32 && NTILE % NZ == 0, "counter tiles");
  static_assert(BN * SROW <= PX, "staging fits one phase's x area");
  static_assert(SMEM <= 232448, "smem");
};

template <int BN, int NK, int ZM, int PH>
__device__ __forceinline__ void rtp_epi(const float (&acc)[BN / 2], const Args& a, uint32_t base, uint32_t rbar_own,
                                        uint32_t rbp, uint32_t rmp, int h, int rt, int w, int g, int t, int ct) {
  using C = PCfg<BN, NK>;
  constexpr int JH = C::JH;
  if (PH == 0) cluster_wait_acq();
  if (h == 0) send_half<BN, JH, 1>(acc, rbp, rmp, ct);
  else send_half<BN, JH, 0>(acc, rbp, rmp, ct);
  float kept[4 * JH];
  if (h == 0) {
#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
#pragma unroll
      for (int q = 0; q < 4; ++q) kept[4 * jj + q] = acc[4 * jj + q];
  } else {
#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
#pragma unroll
      for (int q = 0; q < 4; ++q) kept[4 * jj + q] = acc[4 * (JH + jj) + q];
  }
  if (ct == 0) mbar_expect_tx(rbar_own, (uint32_t)(JH * 128 * 16));
  mbar_wait_cl(rbar_own, 0);
#pragma unroll
  for (int jj = 0; jj < JH; ++jj) {
    const float4 v = ld_sh_v4(base + (uint32_t)(C::RECV_OFF + PH * C::RECV + (jj * 128 + ct) * 16));
    kept[4 * jj] += v.x; kept[4 * jj + 1] += v.y; kept[4 * jj + 2] += v.z; kept[4 * jj + 3] += v.w;
  }
  if (ZM == 3) {
    float sink = 0.f;
#pragma unroll
    for (int i = 0; i < 4 * JH; ++i) sink += kept[i];
    if (a.flags & (1 << 30)) a.out[ct] = sink;
    return;
  }
  if (PH == 0) asm volatile("bar.sync 2, 160;" ::: "memory");
  const uint32_t stg = base + (uint32_t)(C::X_OFF + PH * C::PX);
  const int j0 = h * JH;
#pragma unroll
  for (int jj = 0; jj < JH; ++jj)
""",
    _CU_f32_2,
    """template <int BN, int NK, int ZM, int OPT>
__global__ void __launch_bounds__(256, 1) rtp(const __grid_constant__ CUtensorMap tmx, const Args a) {
""",
    _CU_R10RO_RT_NO_SM90A.replace("""
    if (dbg && tid == 0) dbg[0] = gtime();""", '').replace('(ZM == 4 || ZM == 5 || ZM == 6) && ', '').replace(""", PAIR, TT, CW, NST>;
  constexpr int NTHR = C::NTHR;""", '>;').replace('Cfg', 'PCfg'),
    _CU_tile_2.replace('q', 'qq').replace('HP', '2').replace('tt', 'ph').replace("""        const int xt = ph * BN;
""", '').replace("""
        mbar_init(rbar, 1);
        mbar_init(ebar, 1);
        mbar_init(xbar, 1);
        if (C::RING)
          for (int i = 0; i < NK - C::NSL; ++i) mbar_init(emp + 8 * i, 4);
        if (C::EXT)
          for (int i = 0; i < NK; ++i) mbar_init(fbl + 8 * i, 1);""", '').replace('< NK;', '< C::NB;').replace('!= 0 && CW == 0) ', '').replace('constexpr ((', 'constexpr (').replace("""const uint32_t emp = xbar + 8u;
  const uint32_t fbl = emp + 8u * NK;
  constexpr bool hl = C::EXT && (OPT & 1);
  constexpr bool ph = PAIR && (OPT & 2);
  const bool xsep = !C::RING && (a.flags & 128) != 0;
  """, '').replace('rbar + 8u, xbar = ebar', 'rbar0').replace('NK, ebar', '(uint32_t)(C::NPH * NK), rbar1').replace(' rbar ', ' rbar0 ').replace(""") : 0;
  const int tile = (rt * TT + ph) * (PAIR ? 2 : 1) + h;
  const bool zeroer = ZM == 1 && s == h""", '').replace('PAIR ? (', '').replace(') % TT, rt = bid / (C::S * TT)', '').replace(' (bid', ' bid').replace('S, ph =', 'S, rt =').replace(' NTHR', ' C::NTHR').replace(' TT', ' C::NPH').replace('TT', 'C::NPH').replace("""constexpr int 2 = PAIR ? 2 : 1;
      """, ''),
    _CU_mbar_expect_tx_3.replace("""
      const uint32_t eb = (uint32_t)(4 * a.wcap * 8);
      mbar_expect_tx(ebar, eb);
      bulk_g2s(base + (uint32_t)C::ESC_OFF, a.esc + (size_t)bid * 4 * a.wcap, eb, ebar, px);
    }
    if (xsep) {
      mbar_expect_tx(xbar, (uint32_t)(NK * C::XB));""", '').replace('CW', 'a.flags & 512').replace("""const int xt = tt * BN;
    """, '').replace("""(C::WRES && i >= C::NSL) ? 2 : 1);
    mbar_init(rbar, 1);
    mbar_init(ebar, 1);
    mbar_init(xbar, 1);
    if (C::RING)
      for (int i = 0; i < NK - C::NSL; ++i) mbar_init(emp + 8 * i, 4);
    if (C::EXT)
      for (int i = 0; i < NK; ++i) mbar_init(fbl + 8 * i, """, '').replace('NK', 'C::NB').replace('C::PW * 32', '0').replace("""}
        }""", """}
          if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + C::PX + i * C::XB), &tmx, (kb0 + i) * 64, BN, bars + 8 * (NK + i), px);
        }""").replace('xt', '0').replace("""));
          if constexpr""", """));
          mbar_expect_tx(bars + 8 * (NK + i), (uint32_t)((OPT & 8) ? 0 : C::XB));
          if constexpr""").replace('C::NSL', 'NK'),
    _CU_mbar_expect_tx_4,
    _CU_mbar_expect_tx_4.replace("""
    } else {
""", """
""").replace("""        if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + C::PX + i * C::XB), &tmx, (kb0 + i) * 64, BN, bars + 8 * (NK + i), px);
""", '').replace("""        mbar_expect_tx(bars + 8 * (NK + i), (uint32_t)((OPT & 8) ? 0 : C::XB));
""", ''),
    """#pragma unroll
      for (int i = 0; i < NK; ++i) {
        mbar_expect_tx(bars + 8 * (NK + i), (uint32_t)((OPT & 8) ? 0 : C::XB));
        if constexpr (!(OPT & 8)) tma2d(base + (uint32_t)(C::X_OFF + C::PX + i * C::XB), &tmx, (kb0 + i) * 64, BN, bars + 8 * (NK + i), px);
      }
    }
    if (dbg) {
      uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      dbg[0] = gtime(); dbg[1] = (unsigned long long)(clk() - c0); dbg[9] = sm;
    }
  }
  __syncwarp();
  asm volatile("bar.sync 1, 256;" ::: "memory");
  cluster_arrive_relaxed();
  if (warp == 0) {
    if (ZM == 6 && lane == 0) {
      const int ta = (rt * C::NPH + 0) * 2 + h, tb = (rt * C::NPH + 1) * 2 + h;
      const int ea = atomicAdd(a.ctr + ta, 1) / C::CONTRIB;
      const int eb = atomicAdd(a.ctr + tb, 1) / C::CONTRIB;
      if (!(a.flags & 16)) mbar_wait(bars + 8 * ((a.flags & 64) ? 0 : NK - 1), 0);
      int v, guard = 0;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.ctr + 32 + ta) : "memory");
        if (++guard > (1 << 24)) asm volatile("trap;");
      } while (v <= ea);
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.ctr + 32 + tb) : "memory");
        if (++guard > (1 << 24)) asm volatile("trap;");
      } while (v <= eb);
      if (dbg) dbg[6] = (unsigned long long)(clk() - c0);
    }
    if (ZM == 6) { __syncwarp(); asm volatile("bar.arrive 2, 160;" ::: "memory"); }
    __syncwarp();
    cluster_wait_acq();
    return;
  }
  if (warp < 4) {
    __syncwarp();
    cluster_wait_acq();
    return;
  }
  const int w = warp - 4, g = lane >> 2, t = lane & 3, ct = tid - 128;
  float acc0[BN / 2], acc1[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; fence_reg(acc0[i]); fence_reg(acc1[i]); }
  const uint32_t peer = (uint32_t)((bid & 1) ^ 1);
  const uint32_t rbp0 = mapa(base + (uint32_t)C::RECV_OFF, peer), rmp0 = mapa(rbar0, peer);
  const uint32_t rbp1 = mapa(base + (uint32_t)(C::RECV_OFF + C::RECV), peer), rmp1 = mapa(rbar1, peer);
  if constexpr (OPT & 64) {
#pragma unroll
    for (int st = 0; st < NK + 2; ++st) {
      if (st < NK) {
        mbar_wait(bars + 8 * st, 0);
        if (dbg && tid == 128 && st == 0) dbg[2] = (unsigned long long)(clk() - c0);
        const uint32_t sw = base + (uint32_t)(st * C::WB), sx = base + (uint32_t)(C::X_OFF + st * C::XB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = desc_sw128(sx + kk * 32);
          wgmma_ss<BN>(acc0, desc_sw128(sw + kk * 32), db);
          wgmma_ss<BN>(acc0, desc_sw128(sw + 8192 + kk * 32), db);
        }
        wg_commit();
      }
      if (st >= 2) {
        const int i = st - 2;
        mbar_wait(bars + 8 * (NK + i), 0);
        if (dbg && tid == 128 && i == NK - 1) dbg[3] = (unsigned long long)(clk() - c0);
        const uint32_t sw = base + (uint32_t)(i * C::WB), sx = base + (uint32_t)(C::X_OFF + C::PX + i * C::XB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = desc_sw128(sx + kk * 32);
          wgmma_ss<BN>(acc1, desc_sw128(sw + kk * 32), db);
          wgmma_ss<BN>(acc1, desc_sw128(sw + 8192 + kk * 32), db);
        }
        wg_commit();
      }
    }
    wg_wait<3>();
  } else {
""",
    _CU_mbar_wait_8,
    """#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = desc_sw128(sx + kk * 32);
        wgmma_ss<BN>(acc0, desc_sw128(sw + kk * 32), db);
        wgmma_ss<BN>(acc0, desc_sw128(sw + 8192 + kk * 32), db);
      }
    }
  }
  wg_commit();
""",
    _CU_mbar_wait_8.replace('+ i', '+ C::PX + i').replace('[2', '[3').replace('= 0)', '= NK - 1)').replace(' i,', ' (NK + i),'),
    """#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = desc_sw128(sx + kk * 32);
        wgmma_ss<BN>(acc1, desc_sw128(sw + kk * 32), db);
        wgmma_ss<BN>(acc1, desc_sw128(sw + 8192 + kk * 32), db);
      }
    }
  }
  wg_commit();
  wg_wait<1>();
  }
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc0[i]);
  if (dbg && tid == 128) dbg[4] = (unsigned long long)(clk() - c0);
  rtp_epi<BN, NK, ZM, 0>(acc0, a, base, rbar0, rbp0, rmp0, h, rt, w, g, t, ct);
  if (dbg && tid == 128) dbg[12] = (unsigned long long)(clk() - c0);
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) fence_reg(acc1[i]);
  if (dbg && tid == 128) dbg[5] = (unsigned long long)(clk() - c0);
  rtp_epi<BN, NK, ZM, 1>(acc1, a, base, rbar1, rbp1, rmp1, h, rt, w, g, t, ct);
  if (dbg && ct == 0) { dbg[7] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
#endif
}

template <int BN, int NK, int ZM, int OPT>
""",
    _CU_launch_p,
    _CU_r10ro,
    _CU_ol_mma128,
    """R10RO_OD void ol_mma160(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79}, %80, %81, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]) : "l"(w),"l"(x));
}
R10RO_OD void ol_mma192(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95}, %96, %97, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]) : "l"(w),"l"(x));
}
R10RO_OD void ol_mma224(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111}, %112, %113, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]),"+f"(a[96]),"+f"(a[97]),"+f"(a[98]),"+f"(a[99]),"+f"(a[100]),"+f"(a[101]),"+f"(a[102]),"+f"(a[103]),"+f"(a[104]),"+f"(a[105]),"+f"(a[106]),"+f"(a[107]),"+f"(a[108]),"+f"(a[109]),"+f"(a[110]),"+f"(a[111]) : "l"(w),"l"(x));
}
R10RO_OD void ol_mma256(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]),"+f"(a[64]),"+f"(a[65]),"+f"(a[66]),"+f"(a[67]),"+f"(a[68]),"+f"(a[69]),"+f"(a[70]),"+f"(a[71]),"+f"(a[72]),"+f"(a[73]),"+f"(a[74]),"+f"(a[75]),"+f"(a[76]),"+f"(a[77]),"+f"(a[78]),"+f"(a[79]),"+f"(a[80]),"+f"(a[81]),"+f"(a[82]),"+f"(a[83]),"+f"(a[84]),"+f"(a[85]),"+f"(a[86]),"+f"(a[87]),"+f"(a[88]),"+f"(a[89]),"+f"(a[90]),"+f"(a[91]),"+f"(a[92]),"+f"(a[93]),"+f"(a[94]),"+f"(a[95]),"+f"(a[96]),"+f"(a[97]),"+f"(a[98]),"+f"(a[99]),"+f"(a[100]),"+f"(a[101]),"+f"(a[102]),"+f"(a[103]),"+f"(a[104]),"+f"(a[105]),"+f"(a[106]),"+f"(a[107]),"+f"(a[108]),"+f"(a[109]),"+f"(a[110]),"+f"(a[111]),"+f"(a[112]),"+f"(a[113]),"+f"(a[114]),"+f"(a[115]),"+f"(a[116]),"+f"(a[117]),"+f"(a[118]),"+f"(a[119]),"+f"(a[120]),"+f"(a[121]),"+f"(a[122]),"+f"(a[123]),"+f"(a[124]),"+f"(a[125]),"+f"(a[126]),"+f"(a[127]) : "l"(w),"l"(x));
}

""",
    _CU_XCP,
    _CU_ol_projection,
    _CU_OLEncode,
    _CU_XCP,
    _CU_ol_launch_t,
    """namespace r10ro { namespace mb {
__global__ void occ_dummy(int* p) { if (p && threadIdx.x == 54321) p[0] = 1; }
} }

int r10ro_dispatch(int64_t v, const void* W, const void* x, void* out, const long long* q, cudaStream_t s) {
  using namespace r10ro::rt;
  switch (v) {
    case 38: case 39: return r10ro::ol::ol_launch_t<128, 128, 4, 3, 1, 1, 1>(x, W, out, (int)q[0], s, (int)q[1]);
    case 46: case 47: return r10ro::ol::ol_launch_t<256, 64, 5, 3, 1, 1, 1>(x, W, out, (int)q[0], s, (int)q[1]);
    case 114: case 115: return r10ro::ol::ol_launch_t<128, 64, 8, 3, 1, 1, 1>(x, W, out, (int)q[0], s, (int)q[1]);
    case 98: {
      int n = -1;
      cudaFuncSetAttribute(r10ro::mb::occ_dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)q[1]);
      cudaFuncSetAttribute(r10ro::mb::occ_dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3((unsigned)(q[0] * 64)); cfg.blockDim = dim3((unsigned)q[2]);
      cfg.dynamicSmemBytes = (size_t)q[1];
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = (unsigned)q[0]; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
      cfg.attrs = at; cfg.numAttrs = 1;
      if (cudaOccupancyMaxActiveClusters(&n, r10ro::mb::occ_dummy, &cfg) != cudaSuccess) { cudaGetLastError(); n = -1; }
      return cudaMemcpy(out, &n, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess ? 0 : 997;
    }
    default: return 990;
  }
}

void r10ro_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  long long q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int k = 0;
  if (variant < 90 || variant >= 100) q[k++] = (long long)x.size(0);
  for (size_t i = 0; i < p.size() && k < 8; ++i) q[k++] = p[i];
  const int rc = r10ro_dispatch(variant, W.data_ptr(), x.data_ptr(), out.data_ptr(), q, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(rc == 0, "r10ro_run: variant ", variant, " rc ", rc);
}
""",
])
_R10RO_HOST = ""
R11QKA_K_NIB = {1: (0, 8, 16, 24, 4, 12, 20, 28), 2: (0, 4, 8, 12, 16, 20, 24, 28)}
R11QKA_K_POS = {1: (7, 15, 23, 31, 11, 19, 27, 3), 2: (3, 19, 7, 23, 11, 27, 15, 31)}
R11QKA_K_DEC = {13: 2, 413: 2, 158: 2, 858: 2}
R11QKA_K_G4, R11QKA_K_G16, R11QKA_K_G8, R11QKA_K_G4W2 = (1, 1, 4, 8, 4), (1, 1, 16, 8, 1), (1, 1, 8, 8, 2), (1, 2, 4, 8, 4)
def _r11qka_k_geo(v):
    if 40 <= v <= 49 or 70 <= v <= 75 or v == 80:
        return R11QKA_K_G16
    if 50 <= v <= 59 or v == 79:
        return R11QKA_K_G8
    if v == 61:
        return R11QKA_K_G4W2
    if 140 <= v <= 149:
        return (1, 4, 2, 8, 8)
    return R11QKA_K_G4
R11QKA_K_TWIN = (0, 1, 2, 4, 5)
R11QKA_K_ESC_CAP = 32
R11QKA_K_CACHE = {}
def _r11qka_k_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r11qka_k_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _r11qka_k_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in mma A-fragment order (Nathen)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _r11qka_k_c12(v, kind):
    """Nathen's 12-bit unit format: [r, c, 1536] = 512 B low bytes (values 0-15) | 512 B (16-31) | 512 B code words
    (per lane 4 x u32: 8 x 3-bit delta of the 7 high exponent bits from the matrix base + 8 sign bits). Values outside
    the 8-wide base window are stored with delta 0 and listed as escapes (r, c, lane, value, xor7)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(R11QKA_K_NIB[kind], device=dev).long()
    pos = torch.tensor(R11QKA_K_POS[kind], device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _r11qka_k_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def _r11qka_k_c12_unpack(data, base, esc, kind):
    """Inverse of _r11qka_k_c12 (Nathen's pack-time exactness proof)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = torch.tensor(R11QKA_K_NIB[kind], device=dev).long()
    pos = torch.tensor(R11QKA_K_POS[kind], device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def _r11qka_k_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _r11qka_k_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def _r11qka_k_stream(data, esc, rt, wr, wk, ku, s):
    """Stream order [ku][G warps][unit] and per-warp escape lists (Nathen sm_stream); None if a list overflows."""
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    tab = torch.full((G, R11QKA_K_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if esc is not None and esc[0].numel():
        er, ec, el, ev, x7 = esc
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > R11QKA_K_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        tab[g_s, rank] = _r11qka_k_i32(entry)
    return wp, tab
def _r11qka_k_t01(base, kind, dec):
    if kind == 2:
        t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
        t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
        v = t0 | t1 << 32
        return v - 2 ** 64 if v >= 2 ** 63 else v
    return base * 0x01010101 if dec == 2 else (base << 8 | base << 24)
def _r11qka_k_pack(w, layer, n, variant, force_twin=False):
    if layer != "qkv_gate" or n != 2304:
        raise ValueError("r11qka: qkv_gate only")
    v = int(variant)
    if v not in R11QKA_K_DEC:
        raise ValueError("r11qka: unknown variant %d" % v)
    dec = R11QKA_K_DEC[v]
    kind = 2 if dec == 0 else 1
    wq = w[layer][:n].contiguous() if isinstance(w, dict) else w[:n].contiguous()
    geo = _r11qka_k_geo(v)
    key = (kind, geo, int(wq.data_ptr()), tuple(wq.shape), bool(force_twin))
    if key not in R11QKA_K_CACHE:
        units = _r11qka_k_units(wq)
        res = None
        if not force_twin:
            data, base, esc = _r11qka_k_c12(units, kind)
            if torch.equal(_r11qka_k_c12_unpack(data, base, esc, kind), units):
                st = _r11qka_k_stream(data, esc, *geo)
                if st is not None:
                    res = (1, st[0], st[1], base, int(esc[0].numel()))
        if res is None:   # Nathen's whole-matrix BF16 twin (same launch shape on uncompressed weights)
            st = _r11qka_k_stream(_r11qka_k_bf16_bytes(units), None, *geo)
            res = (0, st[0], st[1], 0, 0)
        fmt, wp, tab, base, nesc = res
        W = torch.cat([wp.view(torch.uint8).reshape(-1), tab.view(torch.uint8).reshape(-1)]).contiguous()
        R11QKA_K_CACHE[key] = (W, fmt, wp.numel(), base, nesc)
    W, fmt, off, base, nesc = R11QKA_K_CACHE[key]
    if fmt == 0 and v not in R11QKA_K_TWIN:
        raise ValueError("r11qka: 12-bit escape list overflow and variant %d has no BF16 twin" % v)
    return W, [fmt, off, _r11qka_k_t01(base, kind, dec) if fmt else 0, kind, nesc]
R11QKA_G_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
R11QKA_G_POS = (7, 15, 23, 31, 11, 19, 27, 3)
R11QKA_G_CACHE = {}
def _r11qka_g_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r11qka_g_encode(Wq):
    """W [2304, 8192] bf16 -> (stream uint8 [8 units][2304 rows][3 planes][32 lanes][16 B], escape table
    [2304][ecap] x {k, true bits, wrong bits, 0} uint32, ecap, base). Weight (r, k), k = u * 1024 + g * 256 + h * 128
    + l * 4 + j, sits at unit u, lane l, group g (word g of each plane), element e = 4 h + j of Nathen's kind-1 code."""
    N, K = Wq.shape
    assert K == 8192 and N == 2304
    dev = Wq.device
    bits = Wq.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    eh = (bits >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    sign = (bits >> 15) & 1
    low = bits & 255
    d5, s5, l5 = (t.view(N, 8, 4, 2, 32, 4).permute(0, 1, 4, 2, 3, 5).reshape(N, 8, 32, 4, 8).long()
                  for t in (d, sign, low))
    nib = torch.tensor(R11QKA_G_NIB, device=dev).long()
    pos = torch.tensor(R11QKA_G_POS, device=dev).long()
    C = ((d5 << nib) | (s5 << pos)).sum(-1)
    L0 = (l5[..., 0] | (l5[..., 1] << 8) | (l5[..., 2] << 16) | (l5[..., 3] << 24))
    L1 = (l5[..., 4] | (l5[..., 5] << 8) | (l5[..., 6] << 16) | (l5[..., 7] << 24))
    planes = torch.stack([L0, L1, C], dim=3)
    planes = planes.permute(1, 0, 3, 2, 4).contiguous()
    stream = _r11qka_g_i32(planes).view(torch.uint8).reshape(-1)
    r, k = (~inwin).nonzero(as_tuple=True)
    tb = bits[r, k].long()
    wb = ((sign[r, k] << 15) | (base << 8) | low[r, k]).long()
    cnt = torch.bincount(r, minlength=N) if r.numel() else torch.zeros(N, dtype=torch.int64, device=dev)
    ecap = int(cnt.max()) + 1 if r.numel() else 1
    assert ecap <= 32, "r11qka: escape list too long"
    tab = torch.zeros((N, ecap, 4), dtype=torch.int64, device=dev)
    tab[..., 0] = 0xFFFFFFFF
    if r.numel():
        order = torch.argsort(r * K + k)
        r, k, tb, wb = r[order], k[order], tb[order], wb[order]
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.arange(r.numel(), device=dev) - start[r]
        tab[r, slot, 0] = k
        tab[r, slot, 1] = tb
        tab[r, slot, 2] = wb
    esc = _r11qka_g_i32(tab).view(torch.uint8).reshape(-1)
    return stream, esc, ecap, base, int(r.numel())
def _r11qka_g_pack(w, layer, n, variant):
    if layer != "qkv_gate" or n != 2304:
        raise ValueError("r11qka: qkv_gate only")
    Wq = w[layer][:n].contiguous() if isinstance(w, dict) else w[:n].contiguous()
    key = (int(Wq.data_ptr()), tuple(Wq.shape))
    if key not in R11QKA_G_CACHE:
        stream, esc, ecap, base, nesc = _r11qka_g_encode(Wq)
        Wt = torch.cat([stream, esc]).contiguous()
        R11QKA_G_CACHE[key] = (Wt, stream.numel(), ecap, base, nesc)
    Wt, off, ecap, base, nesc = R11QKA_G_CACHE[key]
    return Wt, [off, ecap, base * 0x01010101]
def R11QKA_PACK(w, layer, n, variant):
    v = int(variant)
    if v == 2002:
        return _r11qka_g_pack(w, layer, n, v)
    if v >= 1000:
        raise ValueError("r11qka: variant %d not in this delivery" % v)
    return _r11qka_k_pack(w, layer, n, v)
_R11QKA_SRC = "".join([
    _CU_r11qka,
    _CU_OPT_XU,
    _CU_OPT_EARLYW,
    _CU_mma,
    _CU_dec_old,
    _CU_dec_diet,
    """R11QKA_D void dec_dc5(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = prmt(L0, C, 0x5140u);
  a[1] = prmt(L0, C, 0x7362u);
  a[2] = prmt(L1, hi, 0x5140u);
  a[3] = prmt(L1, hi, 0x7362u);
""",
    _CU_x87ff87ffu,
    """template <int DEC>
R11QKA_D void dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (DEC == 0) dec_old(L0, L1, C, T0, T1, a);
  else if constexpr (DEC == 2) dec_diet(L0, L1, C, T0, a);
  else dec_dc5(L0, L1, C, T0, a);
}

""",
    _CU_never_2,
    """template <int OPT>
R11QKA_D void order_point(int m, void* p) {
  if constexpr (!(OPT & OPT_NOORD)) {
    uint32_t t;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
    if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
  }
}

R11QKA_D uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

R11QKA_D void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
""",
    _CU_cp_commit_2,
    """template <int N>
""",
    _CU_cp_wait,
    """R11QKA_D uint4 lds16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}

R11QKA_D uint32_t cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

R11QKA_D uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}

R11QKA_D void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

R11QKA_D void mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}

""",
    _CU_fence_init,
    """R11QKA_D void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }

R11QKA_D void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}

R11QKA_D bool mbar_try(uint32_t bar) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
               " selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
  return ok != 0;
}

R11QKA_D uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

R11QKA_D void wait_bar(uint32_t bar) {
  if (mbar_try(bar)) return;
  const uint64_t t0 = gtime();
  while (!mbar_try(bar))
    if (gtime() - t0 > 20000000ull) __trap();
}

R11QKA_D void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

R11QKA_D void store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

""",
    _CU_Fmt,
    _CU_Fmt_2,
    """template <int FMT, int DEC>
R11QKA_D void decode(const int4 (&w)[Fmt<FMT>::NL], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
  if constexpr (FMT == 0) {
""",
    _CU_A_3,
    """template <int NR>
R11QKA_D void patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    _CU_Emit,
    _CU_NTMAX,
    _CU_k1,
    """#pragma unroll
    for (int j = 0; j < RT; ++j)
""",
    _CU_loadx,
    _CU_min_5,
    _CU_rank,
    _CU_order_point,
    """#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
""",
    _CU_nxt,
    _CU_si,
    _CU_min_6,
    _CU_decode,
    _CU_b,
    _CU_useq_5,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_acc,
    _CU_tok_13,
    _CU_idx_3,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_tn_3,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_part,
    _CU_NTMAX_2,
    _CU_k3,
    """#pragma unroll
    for (int j = 0; j < RT; ++j)
""",
    _CU_ldw,
    _CU_min_5,
    _CU_rank_2,
    _CU_order_point,
    """#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
""",
    _CU_nxt,
    _CU_si,
    _CU_min_6,
    _CU_cp_wait_2,
    _CU_useq_5,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU___uint_as_float,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_emit_compact,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_part_8,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_tn_4,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_part_9,
    """#pragma unroll
    for (int j = 0; j < RT; ++j)
""",
    _CU_d0,
    """#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = ldx(xp);
        xv[slot][n][1] = ldx(xp + 8);
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  order_point<OPT>(m, outp);

  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
""",
    _CU_nxt,
    _CU_si_2,
    _CU_min_6,
    _CU_b_4,
    _CU_min,
    _CU_useq_5,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_acc_2,
    """#pragma unroll
    for (int j = 0; j < RT; j++)
""",
    _CU_gi,
    """#pragma unroll
    for (int j = 0; j < RT; j++)
""",
    _CU_global_idx,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_tn_3,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_part_10,
    """template <class Kern>
""",
    _CU_launch_common,
    _CU_NTMAX,
    _CU_launch_k1,
    _CU_NTMAX_2,
    _CU_launch_k3,
    _CU_R11QKA_K1,
    _CU_pack_kind_of,
    """static int dispatch(int v, int fmt, const int4* wp, const __nv_bfloat16* xp, void* op, const uint32_t* ep, int m, int N,
                    int K, uint32_t T0, uint32_t T1, cudaStream_t st, Info* info) {
  int pol = -1;
  if (fmt == 1) {
    switch (v) {
      case 13: return R11QKA_K1(1, 2, 2, 1, 2, 0);
      case 158: pol = 0; return launch_k2<1, 1, 1, 2, 5, 128, 5, 8, 2304, 8192, 1, 4, 8, 4, 0, 2, 0>(wp, xp, op, ep, m, N, K, T0, T1, pol, st, info);
      case 858: pol = 2; return launch_k2<1, 1, 1, 2, 5, 128, 5, 8, 2304, 8192, 1, 4, 8, 4, 0, 2, OPT_FULLU>(wp, xp, op, ep, m, N, K, T0, T1, pol, st, info);
      case 413: pol = 2; return R11QKA_K1(1, 2, 2, 1, 2, 0);
      default: return -99;
    }
  }
""",
    _CU_R11QKA_NO_TWINS,
    _CU_gv,
    _CU_dec8f_2.replace('F11_D', 'R11QKA_GV_D'),
    _CU_sched_st,
    _CU_sched_mb,
    """template <int SC, int NW, int KU, int D, int NA>
__global__ void __launch_bounds__(NW * 32, 1) gvk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                  __nv_bfloat16* __restrict__ out, const uint4* __restrict__ esc,
                                                  int ecap, uint32_t T0) {
  extern __shared__ __align__(16) float xs[];
  constexpr int K = KU * 1024;
  constexpr int NB = sched_nb(SC), MB = sched_mb(SC);
  static_assert(KU == 8, "schedules cover 8 units");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x * NW + warp;
  const int G = gridDim.x * NW;
  const size_t ustride = (size_t)G * 96;
  const int4* wq = wp + (size_t)row * 96 + lane;
  const uint32_t zero = T0 >> 31;
  int4 w[D + 1][MB][3];
#pragma unroll
  for (int bb = 0; bb < D && bb < NB; ++bb)
#pragma unroll
    for (int b = 0; b < sched_st(SC, bb + 1) - sched_st(SC, bb); ++b)
#pragma unroll
      for (int p = 0; p < 3; ++p) w[bb][b][p] = ldw(wq + (size_t)(sched_st(SC, bb) + b) * ustride + p * 32);
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  for (int c = tid; c < K / 8; c += NW * 32) {
    const uint4 v = __ldg(x4 + c);
    const float4 a = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                 __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
    const float4 bq = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                                  __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    reinterpret_cast<float4*>(xs)[2 * c] = a;
    reinterpret_cast<float4*>(xs)[2 * c + 1] = bq;
  }
  uint4 e = make_uint4(0xffffffffu, 0u, 0u, 0u);
  if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane);
  __syncthreads();
  const uint32_t xb = (uint32_t)__cvta_generic_to_shared(xs) + (uint32_t)(lane * 16);
  float acc[NA];
""",
    _CU_part_6,
    _CU_cur,
    _CU_ldw_2,
    _CU_sched_st_3,
    _CU_f_6,
    _CU_accs,
    _CU_accs_2,
    """template <int SC, int NW, int D, int NA>
""",
    _CU_launch_7,
    _CU_r11qka_run,
])
_R11QKA_HOST = ""
R11RTM_RT = {0: 16, 1: 32}
R11RTM_SK = {4: (2, 16)}
R11RTM_MS = {100: 1}
R11RTM_FI = {84: 16, 85: 32}
_R11RTM_CACHE = {}
def _r11rtm_wpack(W):
    N, K = W.shape
    v = W.contiguous().view(N // 64, 64, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=W.device)
    idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] % 8)
    return v[:, :, r[:, None], idx, :].contiguous().view(-1)
def _r11rtm_v2_pack_router(hi, lo, G, KC):
    """s54c v2_pack_router on the exact hi / lo pair."""
    N, K = hi.shape
    NT, KT8 = N // 16, K // 8
    v = torch.stack([hi, lo]).reshape(2, NT // G, G, 2, 8, KT8 // KC, KC // 4, 4, 4, 2)
    return v.permute(1, 5, 2, 6, 8, 4, 7, 0, 3, 9).contiguous().view(-1)
def _r11rtm_hilo(w):
    key = ("hilo", w["router"].data_ptr())
    if key not in _R11RTM_CACHE:
        Wr = w["router"]
        if tuple(Wr.shape) != (256, 8192) or Wr.dtype != torch.float32:
            raise ValueError("r11rtm: router W must be fp32 [256, 8192]")
        hi = Wr.to(torch.bfloat16)
        lo = (Wr.float() - hi.float()).to(torch.bfloat16)
        _R11RTM_CACHE[key] = (hi, lo)
    return _R11RTM_CACHE[key]
def _r11rtm_mspack(M):
    """bf16 [256, 8192] -> [16 rt][256 blocks of 32 k][2 steps][32 lanes][8]: mma.sync m16n8k16 A fragments with the
    in-block k permutation: lane (g, t), step s holds rows g / g + 8 at physical k 8t + 4s + {0, 1} (a0 / a1) and
    8t + 4s + {2, 3} (a2 / a3)."""
    return M.contiguous().view(16, 2, 8, 256, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
def _r11rtm_msunpack(F):
    return F.view(16, 256, 2, 8, 4, 2, 2, 2).permute(0, 6, 3, 1, 4, 2, 5, 7).contiguous().view(256, 8192)
def R11RTM_PACK(w, layer, n, variant):
    if layer != "router" or n != 256:
        raise ValueError("r11rtm: router only")
    hi, lo = _r11rtm_hilo(w)
    if variant in R11RTM_RT or variant in R11RTM_FI:
        ph = _r11rtm_wpack(hi).view(4, 128, 1, 4096)
        pl = _r11rtm_wpack(lo).view(4, 128, 1, 4096)
        rp = torch.cat([ph, pl], 2).contiguous().view(-1).view(torch.uint8)
        off = (rp.numel() + 63) // 64 * 64
        buf = torch.zeros(off + 256, dtype=torch.uint8, device=hi.device)
        buf[: rp.numel()].copy_(rp)
        return buf, [off, 0, 72]
    if variant in R11RTM_SK:
        G, KC = R11RTM_SK[variant]
        return _r11rtm_v2_pack_router(hi, lo, G, KC).contiguous(), [256, 8192, (256 // (16 * G)) * 8, 0]
    if variant == 5:
        return w["router"].contiguous(), []
    if variant not in R11RTM_MS:
        raise ValueError("r11rtm: unknown variant %d" % variant)
    if torch.cuda.get_device_properties(hi.device).multi_processor_count < 128:
        raise ValueError("r11rtm: ms needs 128 co-resident CTAs")
    fh, fl = _r11rtm_mspack(hi), _r11rtm_mspack(lo)
    if not (torch.equal(_r11rtm_msunpack(fh), hi) and torch.equal(_r11rtm_msunpack(fl), lo)):
        raise ValueError("r11rtm: ms pack round trip failed")
    f = torch.stack([fh, fl], 3).contiguous().view(-1).view(torch.uint8)
    off = (f.numel() + 255) // 256 * 256
    buf = torch.zeros(off + 256, dtype=torch.uint8, device=hi.device)
    buf[: f.numel()].copy_(f)
    return buf, [off, 0]
_R11RTM_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace r11rtm {
namespace rt {

""",
    _CU___CUDA_ARCH__,
    """#define R11RTM_RT_NO_SM90A 1
#else
#define R11RTM_RT_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_try,
    _CU_pol_last,
    _CU_pol_first,
    _CU_bulk_g2s,
    _CU_mapa,
    _CU_cluster_arrive_relaxed_2,
    _CU_cluster_wait_acq,
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    _CU_ld_sh_bf16f,
    _CU_st_sh_v4_2,
    _CU_red_v4,
    """__device__ __forceinline__ void wg_fence() {
#if !R11RTM_RT_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !R11RTM_RT_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !R11RTM_RT_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_sel4,
    _CU_prmt,
    _CU_dec8,
    _CU_dec_block_3,
    _CU_wgmma_ss,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_ss', 'R11RTM_RT_NO_SM90A', range(8, 129, 8)),
    _wgmma_specs('wgmma_rs', 'R11RTM_RT_NO_SM90A', range(16, 129, 16), rs=True),
    """
constexpr int R_KB = 128, R_N = 256;
""",
    _CU_Args_4,
    _CU_Cfg_2,
    _CU_zero_tile,
    _CU_publish,
    """template <int BN, int JH, int P>
""",
    _CU_send_half,
    _CU_PAIR,
    _CU_rtk,
    _CU_OKCRT_NO_SM90A.replace('OKCRT_NO_SM90A', 'R11RTM_RT_NO_SM90A'),
    _CU_tile,
    _CU_tma2d,
    _CU_mbar_expect_tx_5,
    _CU_mbar_expect_tx_2,
    _CU_mbar_wait_15,
    _CU___syncwarp,
    _CU_sl,
    _CU_peer,
    _CU_mbar_wait_7,
    _CU_wg_commit,
    _CU_desc_sw128_2,
    _CU_mp,
    _CU_ld_sh_v4_4,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_kept,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_mbar_wait_cl_3,
    _CU_kept_2,
    """#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
""",
    _CU_f32,
    _CU_v0_4,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    _CU_NST,
    _CU_launch_8,
    """#define R11RTM_SK_ISSUE_PER_WARP 0
#define R11RTM_SK_LATE_CLUSTER_WAIT 0
#define R11RTM_SK_X_BULK 0
namespace sk {

""",
    _CU_smem_u32,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cluster,
    _CU_mapa,
    _CU_st_async_f32,
    _CU_mma16816_3,
    _CU_prmt,
    _CU_gtime_3,
    _CU_bool,
    _CU_Cfg_4,
    """#ifdef R11RTM_SK_TL
#define R11RTM_STAMP(i) do { if (threadIdx.x == 0) tl[i] = clk(); } while (0)
#else
#define R11RTM_STAMP(i) do { } while (0)
#endif

""",
    _CU_bool,
    _CU_skgemv,
    _CU_SK_TL.replace('SK_X_BULK', 'R11RTM_SK_X_BULK').replace('SK_TL', 'R11RTM_SK_TL'),
    _CU_m_eff,
    _CU_p.replace('SK_X_BULK', 'R11RTM_SK_X_BULK').replace('SK_ISSUE_PER_WARP', 'R11RTM_SK_ISSUE_PER_WARP'),
    _CU_cta.replace('SK_X_BULK', 'R11RTM_SK_X_BULK'),
    _CU_tma_load_1d,
    _CU_mbar_expect_tx.replace('STAMP', 'R11RTM_STAMP').replace('SK_X_BULK', 'R11RTM_SK_X_BULK').replace('SK_LATE_CLUSTER_WAIT', 'R11RTM_SK_LATE_CLUSTER_WAIT'),
    _CU_ring,
    """#ifdef R11RTM_SK_TL
    if (c == 0) R11RTM_STAMP(4);
    if (c == CPC - 1) R11RTM_STAMP(5);
#endif
    const uint4* xp = xsp + c * C::XU;
    uint32_t xb[NB][C::XREGS];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
""",
    _CU_make_uint4,
    _CU_w_3,
    _CU_mma16816_6,
    _CU_tok.replace('STAMP', 'R11RTM_STAMP'),
    _CU_idx.replace('SK_LATE_CLUSTER_WAIT', 'R11RTM_SK_LATE_CLUSTER_WAIT'),
    _CU_idx_2.replace('STAMP', 'R11RTM_STAMP'),
    _CU_idx_4,
    _CU___float2bfloat16_rn.replace('STAMP', 'R11RTM_STAMP'),
    """#ifdef R11RTM_SK_TL
  R11RTM_STAMP(10);
  if (threadIdx.x == 0 && a.dbg) {
    long long* d = a.dbg + (size_t)blockIdx.x * 16;
    d[0] = (long long)g0; d[1] = (long long)gtime();
    for (int i = 0; i < 11; ++i) d[2 + i] = tl[i] - tl[0];
  }
#endif
}

""",
    _CU_bool,
    _CU_launch_12,
    _CU___CUDA_ARCH__,
    """#define R11RTM_RD_NO_SM90A 1
#else
#define R11RTM_RD_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_ldg_na,
    _CU_cp_commit,
    _CU_cp_wait_3,
    """__device__ __forceinline__ void wg_fence() {
#if !R11RTM_RD_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !R11RTM_RD_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !R11RTM_RD_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_ld_acq_s32,
    _CU_prmt,
    _CU_c12_dec,
    _CU_sel4_2,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_rs', 'R11RTM_RD_NO_SM90A', range(8, 65, 8), rs=True),
    _CU_Args_5,
    """template <int BN, int NWG, int KS, int FMT, int EG>
""",
    _CU_Cfg_5,
    """template <int BN, int NWG, int KS, int FMT, int EG>
""",
    _CU_rdk2,
    _CU_R11RTM_RD_NO_SM90A,
    _CU_make_uint4_3,
    """#pragma unroll
    for (int b = 0; b < NB; ++b) {
""",
    _CU_cp_commit_3,
    _CU_v0_2,
    """template <int BN, int NWG, int KS, int FMT, int EG>
""",
    _CU_launch_13,
    _CU_mma16816_2,
    _CU_ldg_x,
    _CU_msk,
    _CU_ldg_x_2,
    """#pragma unroll
    for (int sg = 0; sg < 2; ++sg)
""",
    _CU_xb,
    _CU_launch_9,
    """template <int EG>
""",
    _CU_mstk,
    """#pragma unroll
    for (int sg = 0; sg < 2; ++sg)
""",
    _CU_wv,
    """template <int EG>
""",
    _CU_launchT,
    """namespace fi {

""",
    _CU___CUDA_ARCH__,
    """#define R11RTM_FI_NO_SM90A 1
#else
#define R11RTM_FI_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_try,
    _CU_pol_last,
    _CU_pol_first,
    _CU_bulk_g2s,
    _CU_mapa,
    _CU_cluster_arrive_relaxed_2,
    _CU_cluster_wait_acq,
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    _CU_ld_sh_bf16f,
    _CU_st_sh_v4_2,
    _CU_red_v4,
    """__device__ __forceinline__ void wg_fence() {
#if !R11RTM_FI_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !R11RTM_FI_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !R11RTM_FI_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_sel4,
    _CU_prmt,
    _CU_dec8,
    _CU_dec_block_3,
    _CU_wgmma_ss,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_ss', 'R11RTM_FI_NO_SM90A', range(8, 129, 8)),
    _wgmma_specs('wgmma_rs', 'R11RTM_FI_NO_SM90A', range(16, 129, 16), rs=True),
    """
constexpr int R_KB = 128, R_N = 256;
""",
    _CU_Args_4,
    _CU_Cfg_2,
    _CU_zero_tile,
    _CU_publish,
    """template <int BN, int JH, int P>
""",
    _CU_send_half,
    """template <int BN, int NK, int PAIR, int ZM, int TT, int CW, int NST, int OPT, int FI>
""",
    _CU_rtk,
    _CU_OKCRT_NO_SM90A.replace('OKCRT_NO_SM90A', 'R11RTM_FI_NO_SM90A'),
    _CU_tile.replace("""
    for (int i = 0; i < NK; +""", """
    for (int i = 0; i < NWF; ++i) mbar_init(bars + 8 * i, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      const uint8_t* wsrc0 = a.Wp + ((size_t)rt * R_KB + kb0) * C::WB;
      const uint64_t pw0 = pol_first();
      for (int i = 0; i < NWF; ++i) {
        mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB + C::XB));
        bulk_g2s(base + (uint32_t)(i * C::WB), wsrc0 + (size_t)i * C::WB, (uint32_t)C::WB, bars + 8 * i, pw0);
      }
      if (dbg) dbg[12] = gtime();
      if (FI != 5) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    }
    for (int i = NWF; i < NK; +""").replace(""";
    for""", """;
    if constexpr (FIX) {
      for""").replace("""{
    asm""", """{
    if (!FIX || FI == 5) asm""").replace(""";
  if""", """;
  constexpr bool FIX = FI != 0 && !CW && !(OPT & 1);
  constexpr int NWF = !FIX ? 0 : FI == 1 ? 1 : FI == 3 ? 2 : C::NSL;
  if""").replace("""}
  const""", """}
  if (dbg && tid == C::PW * 32) dbg[11] = gtime();
  const"""),
    _CU_tma2d,
    _CU_mbar_expect_tx_5,
    _CU_mbar_expect_tx_2.replace("""pw);
        }
      """, """pw);
          }
          if (dbg && i == 0 && !FIX) dbg[12] = gtime();
        }
      """).replace("""C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
          bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)C""", """C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
          } else {
            mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB + C::XB));
            tma2d(base + (uint32_t)(C::X_OFF + i * C::XB), &tmx, (kb0 + i) * 64, xt, bars + 8 * i, px);
            bulk_g2s(base + (uint32_t)(i * C::WB), wsrc + (size_t)i * C::WB, (uint32_t)C""").replace("""
          mbar_expect_tx(bars + 8 * i, (uint32_t)(C::WB + C::XB));
          """, """
          if (i < NWF) {
            """),
    _CU_mbar_wait_15,
    _CU___syncwarp,
    _CU_sl,
    _CU_peer,
    _CU_mbar_wait_7.replace("""c0);
        if""", """c0); dbg[15] = gtime(); }
        if""").replace('0) dbg', '0) { dbg'),
    _CU_wg_commit,
    _CU_desc_sw128_2,
    _CU_mp,
    _CU_ld_sh_v4_4,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_kept,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_mbar_wait_cl_3,
    _CU_kept_2,
    """#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
""",
    _CU_f32,
    _CU_v0_4,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int BN, int NK, int PAIR, int ZM, int TT, int CW, int NST = 0, int OPT = 0, int FI = 0>
""",
    _CU_launch_8.replace("""

}

""", """

}

}

""").replace('OPT', 'OPT, FI'),
    _CU_r11rtm_run,
])
_R11RTM_HOST = ""
R11RTO_ECAP = 32
_R11RTO_CACHE = {}
def _r11rto_hilo(w):
    key = ("hilo", w["router"].data_ptr())
    if key not in _R11RTO_CACHE:
        Wr = w["router"]
        if tuple(Wr.shape) != (256, 8192) or Wr.dtype != torch.float32:
            raise ValueError("r11rto: router W must be fp32 [256, 8192]")
        hi = Wr.to(torch.bfloat16)
        lo = (Wr.float() - hi.float()).to(torch.bfloat16)
        _R11RTO_CACHE[key] = (hi, lo)
    return _R11RTO_CACHE[key]
def _r11rto_i32(t):
    t = t & 0xFFFFFFFF
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
def _r11rto_cs_half(M):
    """[256, 8192] bf16 -> per (row, thread T, group of 8 consecutive k): low-byte words [256,512,2,2], code words
    [256,512,2] (decodediet nibble layout), window base, decoded bits, escape mask (both [256, 8192])."""
    bits = M.contiguous().view(torch.int16).to(torch.int64).view(256, 512, 2, 8) & 0xFFFF
    L, H = bits & 0xFF, bits >> 8
    eh, sg = H & 0x7F, H >> 7
    hist = torch.bincount(eh.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = eh - base
    esc = (d < 0) | (d > 7)
    d = torch.where(esc, torch.zeros_like(d), d)
    dec = (((sg << 7) | (base + d)) << 8) | L
    C = torch.zeros(bits.shape[:3], dtype=torch.int64, device=M.device)
    for i in range(4):
        C |= d[..., i] << (8 * i)
        C |= sg[..., i] << (8 * i + 7)
        C |= d[..., 4 + i] << (8 * i + 4)
        C |= sg[..., 4 + i] << ((8 * i + 11) % 32)
    Lw = torch.stack([L[..., 0] | (L[..., 1] << 8) | (L[..., 2] << 16) | (L[..., 3] << 24),
                      L[..., 4] | (L[..., 5] << 8) | (L[..., 6] << 16) | (L[..., 7] << 24)], -1)
    return Lw, C, base, dec.view(256, 8192), esc.view(256, 8192), bits.view(256, 8192)
def _r11rto_cs(w):
    key = ("cs", w["router"].data_ptr())
    if key in _R11RTO_CACHE:
        return _R11RTO_CACHE[key]
    hi, lo = _r11rto_hilo(w)
    Lh, Ch, bh, dh, eh_, bth = _r11rto_cs_half(hi)
    Ll, Cl, bl, dl, el_, btl = _r11rto_cs_half(lo)
    u0 = Lh.reshape(256, 512, 4)
    u1 = Ll.reshape(256, 512, 4)
    u2 = torch.stack([Ch[..., 0], Ch[..., 1], Cl[..., 0], Cl[..., 1]], -1)
    stream = _r11rto_i32(torch.stack([u0, u1, u2], 0).contiguous())
    anye = eh_ | el_
    rr, kk = anye.nonzero(as_tuple=True)
    cnt = torch.bincount(rr, minlength=256)
    if int(cnt.max()) > R11RTO_ECAP - 1:
        _R11RTO_CACHE[key] = None
        return None
    order = torch.argsort(rr * 8192 + kk, stable=True)
    ro, ko = rr[order], kk[order]
    start = torch.cumsum(cnt, 0) - cnt
    slot = 1 + torch.arange(ro.numel(), device=ro.device) - start[ro]
    ent = torch.zeros((256, R11RTO_ECAP, 4), dtype=torch.int64, device=ro.device)
    ent[:, 0, 0] = cnt
    ent[ro, slot, 0] = ko
    ent[ro, slot, 1] = (bth[ro, ko] << 16) | dh[ro, ko]
    ent[ro, slot, 2] = (btl[ro, ko] << 16) | dl[ro, ko]
    esc = _r11rto_i32(ent.contiguous())
    res = (stream, esc, bh * 0x01010101, bl * 0x01010101, int(anye.sum()), int(cnt.max()), bh, bl)
    _R11RTO_CACHE[key] = res
    return res
def _r11rto_mspack(M):
    return M.contiguous().view(16, 2, 8, 256, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
def R11RTO_PACK(w, layer, n, variant):
    if layer != "router" or n != 256:
        raise ValueError("r11rto: router only")
    if variant == 5:
        return w["router"].contiguous(), []
    hi, lo = _r11rto_hilo(w)
    dev = hi.device
    if variant == 100:
        f = torch.stack([_r11rto_mspack(hi), _r11rto_mspack(lo)], 3).contiguous().view(-1).view(torch.uint8)
        off = (f.numel() + 255) // 256 * 256
        buf = torch.zeros(off + 256, dtype=torch.uint8, device=dev)
        buf[: f.numel()].copy_(f)
        return buf, [off, 0]
    if variant not in (140, 141, 142, 143):
        raise ValueError("r11rto: unknown variant %d" % variant)
    res = _r11rto_cs(w)
    if res is None:
        return w["router"].contiguous(), [-1, 0, 0, 0]
    stream, esc, th, tl, nesc, mx, bh, bl = res
    sb, eb = stream.view(-1).view(torch.uint8), esc.view(-1).view(torch.uint8)
    esc_off = (sb.numel() + 255) // 256 * 256
    buf = torch.zeros(esc_off + eb.numel() + 256, dtype=torch.uint8, device=dev)
    buf[: sb.numel()].copy_(sb)
    buf[esc_off: esc_off + eb.numel()].copy_(eb)
    return buf, [esc_off, th, tl, 0]
_R11RTO_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace r11rto {
namespace rt {

""",
    _CU___CUDA_ARCH__,
    """#define R11RTO_RT_NO_SM90A 1
#else
#define R11RTO_RT_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_try,
    _CU_pol_last,
    _CU_pol_first,
    _CU_bulk_g2s,
    _CU_mapa,
    _CU_cluster_arrive_relaxed_2,
    _CU_cluster_wait_acq,
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    _CU_ld_sh_bf16f,
    _CU_st_sh_v4_2,
    _CU_red_v4,
    """__device__ __forceinline__ void wg_fence() {
#if !R11RTO_RT_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !R11RTO_RT_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !R11RTO_RT_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_sel4,
    _CU_prmt,
    _CU_dec8,
    _CU_dec_block_3,
    _CU_wgmma_ss,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_ss', 'R11RTO_RT_NO_SM90A', range(8, 129, 8)),
    _wgmma_specs('wgmma_rs', 'R11RTO_RT_NO_SM90A', range(16, 129, 16), rs=True),
    """
constexpr int R_KB = 128, R_N = 256;
""",
    _CU_Args_4,
    _CU_Cfg_2,
    _CU_zero_tile,
    _CU_publish,
    """template <int BN, int JH, int P>
""",
    _CU_send_half,
    _CU_PAIR,
    _CU_rtk,
    _CU_OKCRT_NO_SM90A.replace('OKCRT_NO_SM90A', 'R11RTO_RT_NO_SM90A'),
    _CU_tile,
    _CU_tma2d,
    _CU_mbar_expect_tx_5,
    _CU_mbar_expect_tx_2,
    _CU_mbar_wait_15,
    _CU___syncwarp,
    _CU_sl,
    _CU_peer,
    _CU_mbar_wait_7,
    _CU_wg_commit,
    _CU_desc_sw128_2,
    _CU_mp,
    _CU_ld_sh_v4_4,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_kept,
    """#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
""",
    _CU_mbar_wait_cl_3,
    _CU_kept_2,
    """#pragma unroll
    for (int jj = 0; jj < JH; ++jj)
""",
    _CU_f32,
    _CU_v0_4,
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    _CU_NST,
    _CU_launch_8,
    """#define R11RTO_SK_ISSUE_PER_WARP 0
#define R11RTO_SK_LATE_CLUSTER_WAIT 0
#define R11RTO_SK_X_BULK 0
namespace sk {

""",
    _CU_smem_u32,
    _CU_mbar_init,
    _CU_mbar_wait_2,
    _CU_mbar_wait_cluster,
    _CU_mapa,
    _CU_st_async_f32,
    _CU_mma16816_3,
    _CU_prmt,
    _CU_gtime_3,
    _CU_bool,
    _CU_Cfg_4,
    """#ifdef R11RTO_SK_TL
#define R11RTO_STAMP(i) do { if (threadIdx.x == 0) tl[i] = clk(); } while (0)
#else
#define R11RTO_STAMP(i) do { } while (0)
#endif

""",
    _CU_bool,
    _CU_skgemv,
    _CU_SK_TL.replace('SK_X_BULK', 'R11RTO_SK_X_BULK').replace('SK_TL', 'R11RTO_SK_TL'),
    _CU_m_eff,
    _CU_p.replace('SK_X_BULK', 'R11RTO_SK_X_BULK').replace('SK_ISSUE_PER_WARP', 'R11RTO_SK_ISSUE_PER_WARP'),
    _CU_cta.replace('SK_X_BULK', 'R11RTO_SK_X_BULK'),
    _CU_tma_load_1d,
    _CU_mbar_expect_tx.replace('STAMP', 'R11RTO_STAMP').replace('SK_X_BULK', 'R11RTO_SK_X_BULK').replace('SK_LATE_CLUSTER_WAIT', 'R11RTO_SK_LATE_CLUSTER_WAIT'),
    _CU_ring,
    """#ifdef R11RTO_SK_TL
    if (c == 0) R11RTO_STAMP(4);
    if (c == CPC - 1) R11RTO_STAMP(5);
#endif
    const uint4* xp = xsp + c * C::XU;
    uint32_t xb[NB][C::XREGS];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
""",
    _CU_make_uint4,
    _CU_w_3,
    _CU_mma16816_6.replace('R11RTM_STAMP', 'R11RTO_STAMP'),
    _CU_tok.replace('STAMP', 'R11RTO_STAMP'),
    _CU_idx.replace('SK_LATE_CLUSTER_WAIT', 'R11RTO_SK_LATE_CLUSTER_WAIT'),
    _CU_idx_2.replace('STAMP', 'R11RTO_STAMP'),
    _CU_idx_4,
    _CU___float2bfloat16_rn.replace('STAMP', 'R11RTO_STAMP'),
    """#ifdef R11RTO_SK_TL
  R11RTO_STAMP(10);
  if (threadIdx.x == 0 && a.dbg) {
    long long* d = a.dbg + (size_t)blockIdx.x * 16;
    d[0] = (long long)g0; d[1] = (long long)gtime();
    for (int i = 0; i < 11; ++i) d[2 + i] = tl[i] - tl[0];
  }
#endif
}

""",
    _CU_bool,
    _CU_launch_12,
    _CU___CUDA_ARCH__,
    """#define R11RTO_RD_NO_SM90A 1
#else
#define R11RTO_RD_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_ldg_na,
    _CU_cp_commit,
    _CU_cp_wait_3,
    """__device__ __forceinline__ void wg_fence() {
#if !R11RTO_RD_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !R11RTO_RD_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !R11RTO_RD_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_ld_acq_s32,
    _CU_prmt,
    _CU_c12_dec,
    _CU_sel4_2,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_rs', 'R11RTO_RD_NO_SM90A', range(8, 65, 8), rs=True),
    _CU_Args_5,
    """template <int BN, int NWG, int KS, int FMT, int EG>
""",
    _CU_Cfg_5,
    """template <int BN, int NWG, int KS, int FMT, int EG>
""",
    _CU_rdk2,
    _CU_R11RTM_RD_NO_SM90A.replace('R11RTM_RD_NO_SM90A', 'R11RTO_RD_NO_SM90A'),
    _CU_make_uint4_3,
    """#pragma unroll
    for (int b = 0; b < NB; ++b) {
""",
    _CU_cp_commit_3,
    _CU_v0_2,
    """template <int BN, int NWG, int KS, int FMT, int EG>
""",
    _CU_launch_13,
    _CU_mma16816_2,
    _CU_ldg_x,
    _CU_msk,
    _CU_ldg_x_2,
    """#pragma unroll
    for (int sg = 0; sg < 2; ++sg)
""",
    _CU_xb,
    _CU_launch_9,
    """template <int EG>
""",
    _CU_mstk,
    """#pragma unroll
    for (int sg = 0; sg < 2; ++sg)
""",
    _CU_wv,
    """template <int EG>
""",
    _CU_launchT,
    """namespace cs {
using rd2::ldg_na; using rd2::c12_dec; using rd2::gtime;

template <int ESC>
__global__ void __launch_bounds__(512) csk(const uint8_t* __restrict__ Wp, const uint16_t* __restrict__ x,
                                          float* __restrict__ y, const uint4* __restrict__ esc, uint32_t th, uint32_t tl,
                                          unsigned long long* dbg) {
  constexpr int ECAP = 32;
  __shared__ float sums[16];
  __shared__ uint4 elist[ECAP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, row = blockIdx.x;
  if (dbg && tid == 0) dbg[(size_t)row * 8] = gtime();
  uint4 en3 = make_uint4(0u, 0u, 0u, 0u);
  if (ESC == 3 && warp == 0) en3 = ldg_na(esc + (size_t)row * ECAP + lane);
  const size_t wo = ((size_t)row * 512 + tid) * 16;
  const uint4 U0 = ldg_na(Wp + wo), U1 = ldg_na(Wp + (size_t)256 * 512 * 16 + wo), U2 = ldg_na(Wp + (size_t)2 * 256 * 512 * 16 + wo);
  uint4 X0, X1;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(X0.x), "=r"(X0.y), "=r"(X0.z), "=r"(X0.w) : "l"(x + 16 * tid));
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(X1.x), "=r"(X1.y), "=r"(X1.z), "=r"(X1.w) : "l"(x + 16 * tid + 8));
  float ecorr = 0.f;
  if ((ESC == 2 || ESC == 3) && warp == 0) {
    const uint4 en = ESC == 3 ? en3 : ldg_na(esc + (size_t)row * ECAP + lane);
    const int cnt = __shfl_sync(0xffffffffu, (int)en.x, 0);
    if (lane >= 1 && lane <= cnt) {
      const int k = (int)en.x;
      unsigned short xb;
      asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(x + k));
      const float corr = (__uint_as_float(en.y & 0xFFFF0000u) - __uint_as_float(en.y << 16)) +
                         (__uint_as_float(en.z & 0xFFFF0000u) - __uint_as_float(en.z << 16));
      ecorr = corr * __uint_as_float((uint32_t)xb << 16);
    }
  }
  uint4 my_e = make_uint4(0u, 0u, 0u, 0u);
  if (ESC == 1 && warp == 0) my_e = ldg_na(esc + (size_t)row * ECAP + lane);
  const uint4 ha = c12_dec(U0.x, U0.y, U2.x, th), hb = c12_dec(U0.z, U0.w, U2.y, th);
  const uint4 la = c12_dec(U1.x, U1.y, U2.z, tl), lb = c12_dec(U1.z, U1.w, U2.w, tl);
  const uint32_t hw[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
  const uint32_t lw[8] = {la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w};
  const uint32_t xw[8] = {X0.x, X0.y, X0.z, X0.w, X1.x, X1.y, X1.z, X1.w};
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float x0 = __uint_as_float(xw[i] << 16), x1 = __uint_as_float(xw[i] & 0xFFFF0000u);
    acc0 = fmaf(x0, __uint_as_float(hw[i] << 16), acc0);
    acc0 = fmaf(x0, __uint_as_float(lw[i] << 16), acc0);
    acc1 = fmaf(x1, __uint_as_float(hw[i] & 0xFFFF0000u), acc1);
    acc1 = fmaf(x1, __uint_as_float(lw[i] & 0xFFFF0000u), acc1);
  }
  float v = acc0 + acc1 + ecorr;
  if constexpr (ESC == 1) {
    if (warp == 0) elist[lane] = my_e;
    __syncthreads();
    const int cnt = (int)elist[0].x;
#pragma unroll 1
    for (int e = 1; e <= cnt; ++e) {
      const uint4 en = elist[e];
      const int k = (int)en.x;
      if ((k >> 4) == tid) {
        const float corr = (__uint_as_float(en.y & 0xFFFF0000u) - __uint_as_float(en.y << 16)) +
                           (__uint_as_float(en.z & 0xFFFF0000u) - __uint_as_float(en.z << 16));
        v = fmaf(corr, __uint_as_float((uint32_t)x[k] << 16), v);
      }
    }
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
  if (lane == 0) sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = lane < 16 ? sums[lane] : 0.f;
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
    if (lane == 0) y[row] = s;
  }
  if (dbg && tid == 0) dbg[(size_t)row * 8 + 1] = gtime();
}

template <int ESC>
int launch(const uint8_t* W, const void* x, float* out, int m, const long long* p, cudaStream_t st) {
  if (m != 1) return 901;
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(W) & 255) || (p[0] & 15)) return 903;
  csk<ESC><<<256, 512, 0, st>>>(W, reinterpret_cast<const uint16_t*>(x), out, reinterpret_cast<const uint4*>(W + p[0]),
                                (uint32_t)p[1], (uint32_t)p[2], reinterpret_cast<unsigned long long*>(p[3]));
  return (int)cudaGetLastError();
}
}

}

""",
    _CU_r11rtm_run.replace('r11rtm', 'r11rto').replace("""), out.data_ptr(), q, s); break;
    default""", """), out.data_ptr(), m, q + 8, s); break;
    case 142: if (q[8] < 0) { TORCH_CHECK(m == 1, "rr_scalar: m 1"); rc = r11rto::rs1::rr_scalar((int64_t)W.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), m, (int64_t)s, 0); } else rc = r11rto::cs::launch<2>(reinterpret_cast<const uint8_t*>(W.data_ptr()), x.data_ptr(), out.data_ptr<float>(), m, q + 8, s); break;
    case 143: if (q[8] < 0) { TORCH_CHECK(m == 1, "rr_scalar: m 1"); rc = r11rto::rs1::rr_scalar((int64_t)W.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), m, (int64_t)s, 0); } else rc = r11rto::cs::launch<3>(reinterpret_cast<const uint8_t*>(W.data_ptr()), x.data_ptr(), out.data_ptr<float>(), m, q + 8, s); break;
    default""").replace(', out.data_ptr(), m', ', out.data_ptr<float>(), m').replace(',0,0,0,1>(W.data_ptr(), x.data_ptr(), out.data_ptr<', ',0,0,0,1>(W.data_ptr()), x.data_ptr(), out.data_ptr<').replace('32,4,0,6,1,0,0,0,1', '0>(reinterpret_cast<const uint8_t*').replace('= r11rto::fi::launch<0', '= r11rto::rs1::rr_scalar((int64_t)W.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), m, (int64_t)s, 0); } else rc = r11rto::cs::launch<0').replace('85:', '141: if (q[8] < 0) { TORCH_CHECK(m == 1, "rr_scalar: m 1");').replace("""data_ptr(), out.data_ptr(), q, s); break;
    case 141""", """data_ptr(), out.data_ptr(), m, q + 8, s); break;
    case 141""").replace(', out.data_ptr(), m', ', out.data_ptr<float>(), m').replace('1>(W.data_ptr(), x.data_ptr', '1>(W.data_ptr()), x.data_ptr').replace('16,4,0,6,1,0,0,0,1', '1>(reinterpret_cast<const uint8_t*').replace('fi', 'rs1::rr_scalar((int64_t)W.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), m, (int64_t)s, 0); } else rc = r11rto::cs').replace('84:', '140: if (q[8] < 0) { TORCH_CHECK(m == 1, "rr_scalar: m 1");').replace("""    case 0: rc = r11rto::rt::launch<16,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 1: rc = r11rto::rt::launch<32,4,0,6,1,0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
""", ''),
])
_R11RTO_HOST = ""
R11MDUJ_NS = "r11mduj"
R11MDUJ_ESC_CAP = 32
R11MDUJ_K = 4096
R11MDUJ_N = 1024
R11MDUJ_LAYOUT = {0: ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31)),
               1: ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3))}
_A = (1, 1, 1, 2, 2, 0, 256, 1, 1024, 4096, 1, 8, 2, 4)
_B = (1, 1, 1, 2, 2, 0, 512, 8, 1024, 4096, 1, 16, 2, 2)
R11MDUJ_INST = [
    _A + (0, 0, 0),                                          # 0  m1 v0 Nathen exact
    (0,) + _A[1:] + (0, 0, 0),                               # 1  m1 v0 BF16 twin (Nathen's fallback)
    _A + (0, 0, 1),
    _A + (0, 1, 0),
    _A[:4] + (3,) + _A[5:] + (0, 0, 1),
    _A + (1, 0, 1),
    _A + (1, 1, 1),
    (1, 1, 1, 2, 2, 0, 512, 1, 1024, 4096, 1, 16, 2, 2, 0, 0, 1),
    _B + (0, 0, 0),                                          # 8  m8 v0 Nathen exact
    (0,) + _B[1:] + (0, 0, 0),
    _B + (0, 0, 1),
    _B + (0, 1, 0),
    _B[:4] + (3,) + _B[5:] + (0, 0, 1),
    _B + (1, 0, 1),
    (1, 1, 2, 1, 3, 0, 512, 8, 1024, 4096, 1, 16, 1, 4, 0, 0, 1),
    (1, 1, 4, 1, 3, 0, 256, 8, 1024, 4096, 1, 8, 1, 8, 0, 0, 1),
    (1, 1, 2, 1, 3, 0, 256, 8, 1024, 4096, 1, 8, 1, 8, 0, 0, 1),
    (1, 1, 2, 1, 3, 0, 512, 8, 1024, 4096, 1, 16, 1, 4, 1, 1, 1),
    (1, 1, 1, 2, 2, 0, 256, 8, 1024, 4096, 1, 8, 2, 4, 0, 0, 1),
    _A[:7] + (0,) + _A[8:] + (0, 0, 0),
    _B[:7] + (0,) + _B[8:] + (0, 0, 0),
    (0,) + _A[1:7] + (0,) + _A[8:] + (0, 0, 0),
    (0,) + _B[1:7] + (0,) + _B[8:] + (0, 0, 0),
    (1, 1, 1, 2, 0, 0, 1024, 1, 1024, 4096, 1, 32, 2, 1, 0, 0, 1),
]
R11MDUJ_VAR = {
    100: (0, 1, False), 101: (2, None, False), 102: (3, None, False), 103: (4, None, False), 104: (5, None, False),
    105: (6, None, False), 106: (7, None, False), 199: (0, 1, True),
    800: (8, 9, False), 801: (10, None, False), 802: (11, None, False), 803: (12, None, False), 804: (13, None, False),
    805: (14, None, False), 806: (15, None, False), 807: (16, None, False), 808: (17, None, False),
    809: (18, None, False), 899: (8, 9, True),
    107: (23, None, False),
    300: (19, 21, False), 500: (20, 22, False),
}
R11MDUJ_LOG = []
def _r11mduj_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order (L3391)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _r11mduj_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _r11mduj_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r11mduj_bf16_bytes(v):
    """BF16 twin: per lane 4 x int4 of 8 raw values (L3404)."""
    r, c = v.shape[:2]
    words = _r11mduj_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def _r11mduj_c12_bytes(v, dec):
    """12-bit pack (L3409; dec 1 = decodediet code-bit layout of v18d L5905). -> (bytes [r, c, 1536], base, escapes)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(R11MDUJ_LAYOUT[dec][0], device=dev).long()
    pos = torch.tensor(R11MDUJ_LAYOUT[dec][1], device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _r11mduj_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def _r11mduj_c12_unpack(data, base, esc, dec):
    """Inverse of _r11mduj_c12_bytes (L3432), the exactness proof of the pack."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor(R11MDUJ_LAYOUT[dec][0], device=dev).long()
    pos = torch.tensor(R11MDUJ_LAYOUT[dec][1], device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def _r11mduj_table(base, dec):
    """Decoder constants as one int64 (lo32 = T0, hi32 = T1): L3448 (old table) / v18d L5944 (base * 0x01010101)."""
    if dec:
        return base * 16843009
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v
def _r11mduj_pack_format(w, fmt, dec):
    """Whole-matrix units of one format, or None if the 12-bit pack is not exact (L3454, FMT 0 / 1 only)."""
    v = _r11mduj_units(w)
    if fmt == 0:
        return {"data": _r11mduj_bf16_bytes(v).contiguous(), "t01": 0, "esc": None, "fmt": 0}
    data, base, esc = _r11mduj_c12_bytes(v, dec)
    if not torch.equal(_r11mduj_c12_unpack(data, base, esc, dec), v):
        return None
    esc = esc + (torch.zeros_like(esc[0]),)
    return {"data": data, "t01": _r11mduj_table(base, dec), "esc": esc, "fmt": 1, "base": base, "n_esc": int(esc[0].numel())}
def _r11mduj_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights + per-warp escape lists for one launch geometry, None if a list overflows (L3485)."""
    data = pk["data"]
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, R11MDUJ_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > R11MDUJ_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7
                 | x7[order].long())
        esc[g_s, rank] = _r11mduj_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "fmt": pk["fmt"], "G": G,
            "max_esc": int((esc != -1).sum(1).max())}
def _r11mduj_assemble(sp, inst, n):
    """One uint8 tensor = [stream | pad to 256 | escape lists int32 [G, 32]] and the run() params."""
    fmt, mt, rt, st, red, diag, ntmax, cm, cn, ck, cwr, cwk, cku, cs, dec, lf, op = R11MDUJ_INST[inst]
    sb = sp["wp"].numel()
    off = (sb + 255) // 256 * 256
    eb = sp["esc"].numel() * 4
    W = torch.zeros(off + eb, dtype=torch.uint8, device=sp["wp"].device)
    W[:sb] = sp["wp"]
    W[off:] = sp["esc"].contiguous().view(-1).view(torch.uint8)
    params = [inst, cm, n, R11MDUJ_K, cwr, cwk, cku, cs, int(sp["t01"]), 0, off, eb, sb, sp["G"]]
    return W, params
def _r11mduj_ext():
    ext = globals().get("R8_EXT", {}).get(R11MDUJ_NS) if isinstance(globals().get("R8_EXT"), dict) else None
    return ext
def _r11mduj_launch(ext, W, params, x, out):
    getattr(ext, R11MDUJ_NS + "_run")(0, W, x, out, params)
def _r11mduj_verify(ext, W, params, w_rows, inst):
    """Nathen's plan verification (L3614): every column as a one-hot input must reproduce its weight column exactly,
    then random inputs with a spike row against FP64 at a quarter of the judge tolerance (L3565)."""
    fmt, mt, rt, st, red, diag, ntmax, cm, cn, ck, cwr, cwk, cku, cs, dec, lf, op = R11MDUJ_INST[inst]
    n, k = w_rows.shape
    dev = w_rows.device
    mm = cm or 8 * mt
    got = torch.empty(k // mm, mm, n, dtype=torch.bfloat16, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        _r11mduj_launch(ext, W, params, eye[i], got[i])
    if not bool(torch.equal(got.view(k, n), w_rows.t().to(torch.bfloat16))):
        return False
    lo = 1 if mt == 1 else 4 * mt + 1
    ms = [cm] if cm else sorted({lo, (lo + 8 * mt) // 2, 8 * mt})
    seed = 11
    gen = torch.Generator(device=dev).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=dev)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        _r11mduj_launch(ext, W, params, x, out)
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if (not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > 0.01 / 4
                or float(rows.max()) > 0.01 or float(rows[m - 1]) > 0.00025):
            return False
    return True
def _r11mduj_plan(w_rows, inst, n):
    fmt, mt, rt, st, red, diag, ntmax, cm, cn, ck, cwr, cwk, cku, cs, dec, lf, op = R11MDUJ_INST[inst]
    pk = _r11mduj_pack_format(w_rows, fmt, dec)
    if pk is None:
        R11MDUJ_LOG.append("inst %d: 12-bit pack not exact" % inst)
        return None
    sp = _r11mduj_stream(pk, rt, cwr, cwk, cku, cs)
    if sp is None:
        R11MDUJ_LOG.append("inst %d: escape list overflow" % inst)
        return None
    W, params = _r11mduj_assemble(sp, inst, n)
    ext = _r11mduj_ext()
    if ext is not None and not _r11mduj_verify(ext, W, params, w_rows, inst):
        R11MDUJ_LOG.append("inst %d: verification failed" % inst)
        return None
    R11MDUJ_LOG.append("inst %d fmt %d max_esc/warp %d n_esc %d" % (inst, fmt, sp["max_esc"], pk.get("n_esc", 0)))
    return W, params
def _r11mduj_pack_un(w, layer, n, variant):
    if layer != "unpooler" or n != R11MDUJ_N or int(variant) not in R11MDUJ_VAR:
        raise ValueError("r11mduj serves only the unpooler 1024-row slice (m <= 8) variants of R11MDUJ_VAR")
    i12, i16, force16 = R11MDUJ_VAR[int(variant)]
    w_rows = w[layer][:n].contiguous()
    plan = None if force16 else _r11mduj_plan(w_rows, i12, n)
    if plan is None and i16 is not None:  # Nathen's whole-matrix BF16 twin (same launch shape, uncompressed)
        plan = _r11mduj_plan(w_rows, i16, n)
    if plan is None:
        raise ValueError("r11mduj variant %d: 12-bit pack / verification failed and it has no BF16 twin" % variant)
    return plan
R11MDUJ_UG_VAR = {2001: 16, 2013: 16, 2023: 16, 2033: 16}
R11MDUJ_STATS = {}
R11MDUJ_G_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
R11MDUJ_G_POS = (7, 15, 23, 31, 11, 19, 27, 3)
def _r11mduj_g_encode(Wq):
    """W [1024, 4096] bf16 -> (stream uint8 [4 units][1024 rows][3 planes][32 lanes][16 B], escape table
    [1024][ecap] x {k, true bits, wrong bits, 0} uint32, ecap, base, n_esc). qk's v2002 layout: weight (r, k),
    k = u * 1024 + g * 256 + h * 128 + l * 4 + j, at unit u, lane l, group g, element e = 4 h + j (decodediet code)."""
    N, K = Wq.shape
    assert K == 4096 and N == 1024
    dev = Wq.device
    bits = Wq.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    eh = (bits >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    sign = (bits >> 15) & 1
    low = bits & 255
    d5, s5, l5 = (t.view(N, 4, 4, 2, 32, 4).permute(0, 1, 4, 2, 3, 5).reshape(N, 4, 32, 4, 8).long()
                  for t in (d, sign, low))
    nib = torch.tensor(R11MDUJ_G_NIB, device=dev).long()
    pos = torch.tensor(R11MDUJ_G_POS, device=dev).long()
    C = ((d5 << nib) | (s5 << pos)).sum(-1)
    L0 = (l5[..., 0] | (l5[..., 1] << 8) | (l5[..., 2] << 16) | (l5[..., 3] << 24))
    L1 = (l5[..., 4] | (l5[..., 5] << 8) | (l5[..., 6] << 16) | (l5[..., 7] << 24))
    planes = torch.stack([L0, L1, C], dim=3)
    planes = planes.permute(1, 0, 3, 2, 4).contiguous()
    stream = _r11mduj_i32(planes).view(torch.uint8).reshape(-1)
    r, k = (~inwin).nonzero(as_tuple=True)
    tb = bits[r, k].long()
    wb = ((sign[r, k] << 15) | (base << 8) | low[r, k]).long()
    cnt = torch.bincount(r, minlength=N) if r.numel() else torch.zeros(N, dtype=torch.int64, device=dev)
    ecap = int(cnt.max()) + 1 if r.numel() else 1
    if ecap > 32:
        raise ValueError("r11mduj ug: escape list too long (%d)" % ecap)
    tab = torch.zeros((N, ecap, 4), dtype=torch.int64, device=dev)
    tab[..., 0] = 0xFFFFFFFF
    if r.numel():
        order = torch.argsort(r * K + k)
        r, k, tb, wb = r[order], k[order], tb[order], wb[order]
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.arange(r.numel(), device=dev) - start[r]
        tab[r, slot, 0] = k
        tab[r, slot, 1] = tb
        tab[r, slot, 2] = wb
    esc = _r11mduj_i32(tab).view(torch.uint8).reshape(-1)
    return stream, esc, ecap, base, int(r.numel())
def _r11mduj_ug_pack(w_rows, variant):
    stream, esc, ecap, base, nesc = _r11mduj_g_encode(w_rows)
    off = (stream.numel() + 255) // 256 * 256
    buf = torch.zeros(off + esc.numel(), dtype=torch.uint8, device=w_rows.device)
    buf[: stream.numel()].copy_(stream)
    buf[off:].copy_(esc)
    R11MDUJ_STATS[variant] = (1, base, nesc, ecap)
    return buf, [off, ecap, base * 0x01010101]
def R11MDUJ_PACK(w, layer, n, variant):
    if int(variant) in R11MDUJ_UG_VAR:
        if layer != "unpooler" or n != 1024:
            raise ValueError("r11mduj ug: unpooler 1024-row slice only")
        w_rows = w[layer][:n].contiguous()
        if tuple(w_rows.shape) != (1024, 4096) or w_rows.dtype != torch.bfloat16:
            raise ValueError("r11mduj ug: bf16 [1024, 4096] slice expected")
        return _r11mduj_ug_pack(w_rows, int(variant))
    return _r11mduj_pack_un(w, layer, n, variant)
R12QKB_K_NIB = {1: (0, 8, 16, 24, 4, 12, 20, 28), 2: (0, 4, 8, 12, 16, 20, 24, 28)}
R12QKB_K_POS = {1: (7, 15, 23, 31, 11, 19, 27, 3), 2: (3, 19, 7, 23, 11, 27, 15, 31)}
R12QKB_K_DEC = {}
R12QKB_K_G4, R12QKB_K_G16, R12QKB_K_G8, R12QKB_K_G4W2 = (1, 1, 4, 8, 4), (1, 1, 16, 8, 1), (1, 1, 8, 8, 2), (1, 2, 4, 8, 4)
def _r12qkb_k_geo(v):
    if 40 <= v <= 49 or 70 <= v <= 75 or v == 80:
        return R12QKB_K_G16
    if 50 <= v <= 59 or v == 79:
        return R12QKB_K_G8
    if v == 61:
        return R12QKB_K_G4W2
    if 140 <= v <= 149:
        return (1, 4, 2, 8, 8)
    return R12QKB_K_G4
R12QKB_K_TWIN = (0, 1, 2, 4, 5)
R12QKB_K_ESC_CAP = 32
R12QKB_K_CACHE = {}
def _r12qkb_k_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r12qkb_k_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _r12qkb_k_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in mma A-fragment order (Nathen)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _r12qkb_k_c12(v, kind):
    """Nathen's 12-bit unit format: [r, c, 1536] = 512 B low bytes (values 0-15) | 512 B (16-31) | 512 B code words
    (per lane 4 x u32: 8 x 3-bit delta of the 7 high exponent bits from the matrix base + 8 sign bits). Values outside
    the 8-wide base window are stored with delta 0 and listed as escapes (r, c, lane, value, xor7)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(R12QKB_K_NIB[kind], device=dev).long()
    pos = torch.tensor(R12QKB_K_POS[kind], device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _r12qkb_k_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def _r12qkb_k_c12_unpack(data, base, esc, kind):
    """Inverse of _r12qkb_k_c12 (Nathen's pack-time exactness proof)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 0xFFFFFFFF
    nib = torch.tensor(R12QKB_K_NIB[kind], device=dev).long()
    pos = torch.tensor(R12QKB_K_POS[kind], device=dev).long()
    d = ((code[..., None] >> nib) & 7).reshape(r, c, 32, 32)
    sg = ((code[..., None] >> pos) & 1).reshape(r, c, 32, 32)
    val = ((sg << 15) | ((base + d) << 8)).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def _r12qkb_k_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _r12qkb_k_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def _r12qkb_k_stream(data, esc, rt, wr, wk, ku, s):
    """Stream order [ku][G warps][unit] and per-warp escape lists (Nathen sm_stream); None if a list overflows."""
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    tab = torch.full((G, R12QKB_K_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if esc is not None and esc[0].numel():
        er, ec, el, ev, x7 = esc
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > R12QKB_K_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        entry = (seq_s.long() << 18) | (el[order].long() << 13) | (reg.long() << 8) | (
            (ev[order] % 2).long() << 7) | x7[order].long()
        tab[g_s, rank] = _r12qkb_k_i32(entry)
    return wp, tab
def _r12qkb_k_t01(base, kind, dec):
    if kind == 2:
        t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
        t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
        v = t0 | t1 << 32
        return v - 2 ** 64 if v >= 2 ** 63 else v
    return base * 0x01010101 if dec == 2 else (base << 8 | base << 24)
def _r12qkb_k_pack(w, layer, n, variant, force_twin=False):
    if layer != "qkv_gate" or n != 2304:
        raise ValueError("r12qkb: qkv_gate only")
    v = int(variant)
    if v not in R12QKB_K_DEC:
        raise ValueError("r12qkb: unknown variant %d" % v)
    dec = R12QKB_K_DEC[v]
    kind = 2 if dec == 0 else 1
    wq = w[layer][:n].contiguous() if isinstance(w, dict) else w[:n].contiguous()
    geo = _r12qkb_k_geo(v)
    key = (kind, geo, int(wq.data_ptr()), tuple(wq.shape), bool(force_twin))
    if key not in R12QKB_K_CACHE:
        units = _r12qkb_k_units(wq)
        res = None
        if not force_twin:
            data, base, esc = _r12qkb_k_c12(units, kind)
            if torch.equal(_r12qkb_k_c12_unpack(data, base, esc, kind), units):
                st = _r12qkb_k_stream(data, esc, *geo)
                if st is not None:
                    res = (1, st[0], st[1], base, int(esc[0].numel()))
        if res is None:   # Nathen's whole-matrix BF16 twin (same launch shape on uncompressed weights)
            st = _r12qkb_k_stream(_r12qkb_k_bf16_bytes(units), None, *geo)
            res = (0, st[0], st[1], 0, 0)
        fmt, wp, tab, base, nesc = res
        W = torch.cat([wp.view(torch.uint8).reshape(-1), tab.view(torch.uint8).reshape(-1)]).contiguous()
        R12QKB_K_CACHE[key] = (W, fmt, wp.numel(), base, nesc)
    W, fmt, off, base, nesc = R12QKB_K_CACHE[key]
    if fmt == 0 and v not in R12QKB_K_TWIN:
        raise ValueError("r12qkb: 12-bit escape list overflow and variant %d has no BF16 twin" % v)
    return W, [fmt, off, _r12qkb_k_t01(base, kind, dec) if fmt else 0, kind, nesc]
R12QKB_G_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
R12QKB_G_POS = (7, 15, 23, 31, 11, 19, 27, 3)
R12QKB_G_CACHE = {}
def _r12qkb_g_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r12qkb_g_encode(Wq):
    """W [2304, 8192] bf16 -> (stream uint8 [8 units][2304 rows][3 planes][32 lanes][16 B], escape table
    [2304][ecap] x {k, true bits, wrong bits, 0} uint32, ecap, base). Weight (r, k), k = u * 1024 + g * 256 + h * 128
    + l * 4 + j, sits at unit u, lane l, group g (word g of each plane), element e = 4 h + j of Nathen's kind-1 code."""
    N, K = Wq.shape
    assert K == 8192 and N == 2304
    dev = Wq.device
    bits = Wq.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    eh = (bits >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    sign = (bits >> 15) & 1
    low = bits & 255
    d5, s5, l5 = (t.view(N, 8, 4, 2, 32, 4).permute(0, 1, 4, 2, 3, 5).reshape(N, 8, 32, 4, 8).long()
                  for t in (d, sign, low))
    nib = torch.tensor(R12QKB_G_NIB, device=dev).long()
    pos = torch.tensor(R12QKB_G_POS, device=dev).long()
    C = ((d5 << nib) | (s5 << pos)).sum(-1)
    L0 = (l5[..., 0] | (l5[..., 1] << 8) | (l5[..., 2] << 16) | (l5[..., 3] << 24))
    L1 = (l5[..., 4] | (l5[..., 5] << 8) | (l5[..., 6] << 16) | (l5[..., 7] << 24))
    planes = torch.stack([L0, L1, C], dim=3)
    planes = planes.permute(1, 0, 3, 2, 4).contiguous()
    stream = _r12qkb_g_i32(planes).view(torch.uint8).reshape(-1)
    r, k = (~inwin).nonzero(as_tuple=True)
    tb = bits[r, k].long()
    wb = ((sign[r, k] << 15) | (base << 8) | low[r, k]).long()
    cnt = torch.bincount(r, minlength=N) if r.numel() else torch.zeros(N, dtype=torch.int64, device=dev)
    ecap = int(cnt.max()) + 1 if r.numel() else 1
    assert ecap <= 32, "r12qkb: escape list too long"
    tab = torch.zeros((N, ecap, 4), dtype=torch.int64, device=dev)
    tab[..., 0] = 0xFFFFFFFF
    if r.numel():
        order = torch.argsort(r * K + k)
        r, k, tb, wb = r[order], k[order], tb[order], wb[order]
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.arange(r.numel(), device=dev) - start[r]
        tab[r, slot, 0] = k
        tab[r, slot, 1] = tb
        tab[r, slot, 2] = wb
    esc = _r12qkb_g_i32(tab).view(torch.uint8).reshape(-1)
    return stream, esc, ecap, base, int(r.numel())
def _r12qkb_g_pack(w, layer, n, variant):
    if layer != "qkv_gate" or n != 2304:
        raise ValueError("r12qkb: qkv_gate only")
    Wq = w[layer][:n].contiguous() if isinstance(w, dict) else w[:n].contiguous()
    key = (int(Wq.data_ptr()), tuple(Wq.shape))
    if key not in R12QKB_G_CACHE:
        stream, esc, ecap, base, nesc = _r12qkb_g_encode(Wq)
        Wt = torch.cat([stream, esc]).contiguous()
        R12QKB_G_CACHE[key] = (Wt, stream.numel(), ecap, base, nesc)
    Wt, off, ecap, base, nesc = R12QKB_G_CACHE[key]
    return Wt, [off, ecap, base * 0x01010101]
R12QKB_G_VARIANTS = (2002, 2022)
def R12QKB_PACK(w, layer, n, variant):
    v = int(variant)
    if v in R12QKB_G_VARIANTS:
        return _r12qkb_g_pack(w, layer, n, v)
    if v >= 1000:
        raise ValueError("r12qkb: variant %d not in this delivery" % v)
    return _r12qkb_k_pack(w, layer, n, v)
_R12QKB_SRC = "".join([
    _CU_r11qka.replace("""__forceinline__

""", """__forceinline__
#define R12QKB_D_GVOP __device__ __forceinline__

""").replace('R11QKA_D', 'R12QKB_D').replace('r11qka', 'r12qkb'),
    _CU_OPT_XU,
    _CU_OPT_EARLYW.replace('1QKA', '2QKB').replace("""v;
}

R12QKB_D uint32_t prmt""", """v;
}

R12QKB_D void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
R12QKB_D void pf_bulk(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

R12QKB_D uint32_t prmt""").replace('constexpr', """constexpr int OPT_PF1 = 65536;
constexpr int OPT_PF2 = 131072;
constexpr int OPT_PFB = 262144;
constexpr"""),
    _CU_mma.replace('R11QKA_D', 'R12QKB_D'),
    _CU_dec_old.replace('R11QKA_D', 'R12QKB_D'),
    _CU_dec_diet.replace('R11QKA_D', 'R12QKB_D'),
    """R12QKB_D void dec_dc5(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t hi;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
  a[0] = prmt(L0, C, 0x5140u);
  a[1] = prmt(L0, C, 0x7362u);
  a[2] = prmt(L1, hi, 0x5140u);
  a[3] = prmt(L1, hi, 0x7362u);
""",
    _CU_x87ff87ffu,
    """template <int DEC>
R12QKB_D void dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (DEC == 0) dec_old(L0, L1, C, T0, T1, a);
  else if constexpr (DEC == 2) dec_diet(L0, L1, C, T0, a);
  else dec_dc5(L0, L1, C, T0, a);
}

""",
    _CU_never_2,
    _CU_order_point_2,
    _CU_Fmt,
    _CU_Fmt_2,
    """template <int FMT, int DEC>
R12QKB_D void decode(const int4 (&w)[Fmt<FMT>::NL], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
  if constexpr (FMT == 0) {
""",
    _CU_A_3,
    """template <int NR>
R12QKB_D void patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    _CU_Emit.replace('R11QKA_D', 'R12QKB_D'),
    _CU_NTMAX,
    _CU_k1,
    """#pragma unroll
    for (int j = 0; j < RT; ++j)
""",
    _CU_loadx,
    _CU_min_5,
    _CU_rank,
    _CU_order_point,
    """#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
""",
    _CU_nxt,
    _CU_si,
    _CU_min_6,
    _CU_decode,
    _CU_b,
    _CU_useq_5,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_acc,
    _CU_tok_13,
    _CU_idx_3,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_tn_3,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_part,
    _CU_NTMAX_2,
    _CU_k3,
    """#pragma unroll
    for (int j = 0; j < RT; ++j)
""",
    _CU_ldw,
    _CU_min_5,
    _CU_rank_2,
    _CU_order_point,
    """#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
""",
    _CU_nxt,
    _CU_si,
    _CU_min_6,
    _CU_cp_wait_2,
    _CU_useq_5,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU___uint_as_float,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_emit_compact,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_part_8,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_tn_4,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_part_9,
    """#pragma unroll
    for (int j = 0; j < RT; ++j)
""",
    _CU_d0,
    """#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = ldx(xp);
        xv[slot][n][1] = ldx(xp + 8);
      }
    }
  };
  constexpr int PFD = (OPT & OPT_PF2) ? 2 : (OPT & OPT_PF1) ? 1 : 0;
  auto pf = [&](int u) {
    if constexpr (PFD > 0) {
      if (u < KU) {
        if constexpr (OPT & OPT_PFB) {
          if (lane == 0) pf_bulk(wq + (size_t)u * sstride, (uint32_t)(RT * NL * 512));
        } else {
          if (lane < RT * NL * 4) pf_l2(wq + (size_t)u * sstride + 7 * lane);
        }
      }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; ++s) load(s, s);
  if constexpr (PFD > 0) {
#pragma unroll
    for (int d = 0; d < PFD; ++d) pf(ST + d);
  }
  order_point<OPT>(m, outp);

  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
""",
    _CU_nxt,
    _CU_si_2,
    _CU_min_6,
    _CU_b_4,
    _CU_min.replace(""";
      order_point""", """;
      if constexpr (PFD > 0) pf(si + ST + PFD);
      order_point"""),
    _CU_useq_5,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_acc_2,
    """#pragma unroll
    for (int j = 0; j < RT; j++)
""",
    _CU_gi,
    """#pragma unroll
    for (int j = 0; j < RT; j++)
""",
    _CU_global_idx,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_tn_3,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
""",
    _CU_part_10,
    """template <class Kern>
""",
    _CU_launch_common,
    _CU_NTMAX,
    _CU_launch_k1,
    _CU_NTMAX_2,
    _CU_launch_k3,
    _CU_R11QKA_K1.replace('1QKA', '2QKB'),
    _CU_pack_kind_of,
    """static int dispatch(int v, int fmt, const int4* wp, const __nv_bfloat16* xp, void* op, const uint32_t* ep, int m, int N,
                    int K, uint32_t T0, uint32_t T1, cudaStream_t st, Info* info) {
  int pol = -1;
  if (fmt == 1) {
    switch (v) {
      default: return -99;
    }
  }
""",
    _CU_R11QKA_NO_TWINS.replace('1QKA', '2QKB'),
    _CU_gv.replace('1QKA', '2QKB').replace("""


""", """
using kq::pf_l2;
R12QKB_D_GVOP void order_point(uint32_t T0, void* p) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & T0) == 0x80000000u) kq::never(p);
}


"""),
    _CU_dec8f_2.replace('F11_D', 'R12QKB_GV_D'),
    _CU_sched_st,
    _CU_sched_mb,
    """template <int SC, int NW, int KU, int D, int NA, int XS, int DB, int XO, int XF, int EPF>
""",
    _CU_gvk.replace('USTR', '96').replace('!C11 && ', '').replace("""  constexpr int 96 = C11 ? 88 : 96;
""", '').replace(', int N', ''),
    _CU_sched_st_2,
    _CU_x4.replace("""  if constexpr (C11 && PF) {
    const uint32_t* ep = reinterpret_cast<const uint32_t*>(esc);
    const uint32_t a=__ldg(ep+row), z=__ldg(ep+row+1);
    if(a+lane*32<z) pf_l2(ep+N+1+a+lane*32);
  }
""", '').replace('(!C11 && !EPF)', '(!EPF)').replace('!C11 && ', '').replace(', p, lane', ' + p * 32').replace('loadplane<C11>', 'ldw'),
    _CU_part_6,
    _CU_cur,
    _CU_ldw_2,
    _CU_sched_st_3,
    _CU_f_6,
    _CU_accs.replace(""";
  if""", """;
  if constexpr (EPF) {
    if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane);
  }
  if"""),
    _CU_accs_2,
    """template <int SC, int NW, int D, int NA, int XS = 0, int DB = 0, int XO = 0, int XF = 0, int EPF = 0>
""",
    _CU_launch_7.replace('NA', 'NA, XS, DB, XO, XF, EPF'),
    _CU_r11qka_run.replace('1qka', '2qkb').replace(""";
      default""", """;
      case 2022: rc = r12qkb::gv::launch<1, 18, 1, 2, 1, 1>(wp, xp, o, esc, ecap, T0, st); break;
      default"""),
])
_R12QKB_HOST = ""
R12RSB_NIB_DD = (0, 8, 16, 24, 4, 12, 20, 28)
R12RSB_SIGN_DD = (7, 15, 23, 31, 11, 19, 27, 3)
R12RSB_ESC_CAP = 32
R12RSB_K = {"pooler": 8192, "unpooler": 4096, "o": 1024}
R12RSB_VARIANTS = {
}
R12RSB_XS = {
    272: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 1664),
    279: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 5760),
    2794: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 530048),
    2799: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 3675776),
    2821: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 20452992),
    2833: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 137893504),
    2843: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 406328960),
    2845: ('pooler', 4096, 8192, 4, 2, 8, 16, 2, 2, 540546688),
}
R12RSB_STATS = {}
def R12RSB_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order (v18s_units)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def R12RSB_units_std(w):
    """BF16 [n, k] -> [n/16, k/64, 32 lanes, 32 values], STANDARD mma.m16n8k16 A order (xs kernel, B by ldmatrix):
    lane (g, t), value (q, p, h, e) = W[16 r + g + 8 h][64 c + 16 q + 8 p + 2 t + e] (register 4q + 2p + h, half e)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def R12RSB_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def R12RSB_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def R12RSB_bf16_bytes(v):
    r, c = v.shape[:2]
    words = R12RSB_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def R12RSB_c12_bytes(v):
    """dd_cap2_b_cpssm_c12_bytes: (bytes [r, c, 1536], base, escapes)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(R12RSB_NIB_DD, device=dev).long()
    pos = torch.tensor(R12RSB_SIGN_DD, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = R12RSB_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def R12RSB_c12_unpack(data, base, esc):
    """Inverse of R12RSB_c12_bytes (Nathen's exactness proof at pack time)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor(R12RSB_NIB_DD, device=dev).long()
    pos = torch.tensor(R12RSB_SIGN_DD, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def R12RSB_pack_format(w, fmt, std=False):
    """fmt 0 (BF16 units) / 1 (12-bit decodediet); None if the 12-bit pack is not exact."""
    v = R12RSB_units_std(w) if std else R12RSB_units(w)
    if fmt == 0:
        return {"data": R12RSB_bf16_bytes(v).contiguous(), "t01": 0, "u01": 0, "esc": None, "fmt": 0}
    data, base, esc = R12RSB_c12_bytes(v)
    if not torch.equal(R12RSB_c12_unpack(data, base, esc), v):
        return None
    esc = esc + (torch.full_like(esc[0], 0),)
    return {"data": data.contiguous(), "t01": base * 16843009, "u01": 0, "esc": esc, "fmt": 1,
            "n_esc": int(esc[0].numel()), "base": base}
def R12RSB_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered units (step-major over the whole grid, as the kernel reads them) + per-warp escape lists."""
    data = pk["data"]
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, R12RSB_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > R12RSB_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7
                 | x7[order].long())
        esc[g_s, rank] = R12RSB_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}
def R12RSB_PACK(w, layer, n, variant):
    """-> (uint8 [stream | pad | escape lists int32 [G, 32]], [fmt, esc_off, t01, u01, N, K, WR, WK, KU, S, variant])"""
    if variant in R12RSB_XS:
        lay, nn, kk, MT, WR, WK, KU, CP, XS, XV = R12RSB_XS[variant]
        RT, S, twin, std = 1, 1, False, True
    elif variant in R12RSB_VARIANTS:
        lay, nn, kk, MT, RT, ST, RED, NT, WR, WK, KU, S, CP, XV, twin = R12RSB_VARIANTS[variant]
        std = False
    else:
        raise ValueError("r12rsb: unknown variant %d" % variant)
    if layer != lay or n != nn:
        raise ValueError("r12rsb: variant %d is %s n %d" % (variant, lay, nn))
    W = w[layer][:n].contiguous()
    K = W.shape[1]
    assert W.dtype == torch.bfloat16 and K == R12RSB_K[layer] == kk
    pk = R12RSB_pack_format(W, 1, std)
    sp = None if pk is None else R12RSB_stream(pk, RT, WR, WK, KU, S)
    if sp is None:                                   # Nathen: fall back to the BF16 twin of the same geometry
        if not twin:
            raise RuntimeError("r12rsb: 12-bit pack does not fit variant %d (no twin compiled)" % variant)
        sp = R12RSB_stream(R12RSB_pack_format(W, 0), RT, WR, WK, KU, S)
    wp, esc = sp["wp"], sp["esc"].contiguous()
    off = (wp.numel() + 15) // 16 * 16
    buf = torch.zeros(off + esc.numel() * 4, dtype=torch.uint8, device=W.device)
    buf[:wp.numel()] = wp
    buf[off:] = esc.view(torch.uint8).view(-1)
    R12RSB_STATS[variant] = (sp["fmt"], 0 if pk is None else pk.get("n_esc", 0), sp["max_esc"],
                            -1 if pk is None else pk.get("base", -1))
    return buf, [sp["fmt"], off, int(sp["t01"]), int(sp["u01"]), n, K, WR, WK, KU, S, variant]
_R12RSB_SRC = "".join([
    _CU_r12rsb,
    _CU_dd_cap2_b_cpssm_mma,
    _CU_dd_cap2_b_cpssm_dec,
    _CU_r12rsb_c_bulk_2,
    _CU_dd_cap2_b_cpssm_never,
    _CU_dd_cap2_b_cpssm_order_point,
    _CU_CpsSmFmt,
    """R12RSB_CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
""",
    _CU_A_4,
    """template <int NR>
R12RSB_CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    _CU_rs_patch_ubrx16,
    """R12RSB_CPSSD void rs_patch_usel16(uint32_t (&A)[16], uint32_t e, uint32_t lane) {
  dd_cap2_b_cpssm_patch<16>(A, (((e >> 13) & 31u) == lane) ? e : (e & ~0xFFu));
}

template <class Emit>
""",
    _CU_dd_cap2_b_cpssm_reduce,
    _CU_DIAG,
    _CU_dd_cap2_b_cpssm_gemv,
    _CU_dd_cap2_b_cpssm_fence_init,
    _CU_r12rsb_c_bulk,
    _CU_dd_cap2_b_cpssm_smem_u32,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_min_7,
    """#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_w,
    _CU_min_2,
    """#pragma unroll
            for (int n = 0; n < MT; ++n) {
              if constexpr (XV & 4) {
                b[n][0] = r12rsb_xu[n][0].x; b[n][1] = r12rsb_xu[n][0].y; b[n][2] = r12rsb_xu[n][0].z; b[n][3] = r12rsb_xu[n][0].w;
                b[n][4] = r12rsb_xu[n][1].x; b[n][5] = r12rsb_xu[n][1].y; b[n][6] = r12rsb_xu[n][1].z; b[n][7] = r12rsb_xu[n][1].w;
              } else {
                b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
                b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
              }
            }
            if (si + ST < KU) load(s, si + ST);
            dd_cap2_b_cpssm_order_point(m, outp);
#pragma unroll
            for (int j = 0; j < RT; ++j) {
              int4 wj[NL];
#pragma unroll
              for (int l = 0; l < NL; ++l) {
                const uint32_t src = dd_cap2_b_cpssm_smem_u32(rawring + ((((si % CP) * NW + warp) * RT + j) * NL + l) * 32 + lane);
                asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(wj[l].x), "=r"(wj[l].y), "=r"(wj[l].z), "=r"(wj[l].w) : "r"(src) : "memory");
              }
              uint32_t Aj[NA * 16];
              dd_cap2_b_cpssm_decode<FMT>(wj, Aj, T0, T1, U0, U1);
              if constexpr (C12) {
                const uint32_t useq = (uint32_t)(si * RT + j);
                if ((nxt >> 18) == useq) {
                  do {
                    if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<NA * 16>(Aj, nxt);
                    ++ep;
                    nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
                  } while ((nxt >> 18) == useq);
                }
              }
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) dd_cap2_b_cpssm_mma(acc[0][j][n], Aj + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
            }
            stage_weights(si % CP, si + CP);
            continue;
          }
          if constexpr (CP > 0) {
            if constexpr (XV & 8) r12rsb_c_wait(r12rsb_rb + 8u * (uint32_t)(si % CP), (uint32_t)((si / CP) & 1));
            else asm volatile("cp.async.wait_group %0;" :: "n"(CP-1) : "memory");
""",
    _CU_dd_cap2_b_cpssm_smem_u32_2,
    _CU_part_11,
    _CU_b_2,
    _CU_useq,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A,
    _CU_fold,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_2,
    _CU_tok_3,
    _CU_tok_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_2,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_3,
    _CU_dd_cap2_b_cpssm_smem_optin,
    _CU_DIAG,
    _CU_dd_cap2_b_cpssm_launch_t,
    """#define R12RSB_XSD __device__ __forceinline__

R12RSB_XSD void r12rsb_xs_mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
R12RSB_XSD void r12rsb_xs_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(tx) : "memory");
}
R12RSB_XSD void r12rsb_xs_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
R12RSB_XSD bool r12rsb_xs_try(uint32_t bar, uint32_t par) {
  uint32_t ok;
  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}"
               : "=r"(ok) : "r"(bar), "r"(par) : "memory");
  return ok != 0;
}
R12RSB_XSD void r12rsb_xs_wait(uint32_t bar, uint32_t par) {
  if (r12rsb_xs_try(bar, par)) return;
  const uint64_t t0 = dd_cap2_b_cpssm_gtime();
  while (!r12rsb_xs_try(bar, par))
    if (dd_cap2_b_cpssm_gtime() - t0 > 20000000ull) __trap();
}
R12RSB_XSD void r12rsb_xs_tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
R12RSB_XSD void r12rsb_xs_ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

template <int MT, int WR, int WK, int KU, int CP, int XS, int XV = 0>
struct R10mdXsCfg {
  static constexpr int XBS = (XV & 256) ? 4 : ((XV & 512) ? 2 : 1);
  static constexpr int XRS = ((XV & 128) && !(XV & 1024)) ? XBS * 128 + 16 : 128;
  static constexpr int NW = WR * WK, NT = NW * 32, NL = 3, MP = 8 * MT;
  static constexpr int XB = (XV & 1024) ? XBS * MP * 128 : MP * XRS;
  static constexpr int XR = WK * XS * XB;
  static constexpr int WRB = CP * NW * NL * 512;
  static constexpr int PB = NW * MT * 512;
  static constexpr int BB = 2 * WK * XS * 8;
  static constexpr int SMEM = 1024 + XR + WRB + PB + BB;
};

""",
    _CU_part_12,
    """__global__ void __launch_bounds__(WR * WK * 32, 1) r12rsb_xs_gemv(
    const __grid_constant__ CUtensorMap tmx, const int4* __restrict__ wp, __nv_bfloat16* __restrict__ out,
    const uint32_t* __restrict__ esc, int m, uint32_t T0, unsigned long long* __restrict__ dbg,
    const __nv_bfloat16* __restrict__ xg) {
  using C = R10mdXsCfg<MT, WR, WK, KU, CP, XS, XV>;
  constexpr bool XB1D = (XV & 128) != 0;
  constexpr int XBS = C::XBS;
  constexpr bool X3 = (XV & 1024) != 0;
  static_assert(!X3 || XB1D, "r12rsb x3 needs the xb refill mode (XV & 128)");
  static_assert(XBS == 1 || (XB1D && KU % XBS == 0), "r12rsb xbb: KU multiple of XBS, xb only");
  constexpr bool ST = (XV & 64) != 0;
  unsigned long long* sd = ST ? dbg + (size_t)blockIdx.x * 16 : nullptr;
  if constexpr (ST) { if (threadIdx.x == 0) { sd[0] = dd_cap2_b_cpssm_gtime(); uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); sd[10] = sm_; } }
  long long tw_w = 0, tw_x = 0, tw_e = 0, t_loop = 0;
  constexpr int NW = C::NW, NT = C::NT, NL = C::NL, XB = C::XB;
  constexpr int GX = CN / (WR * 16), G = GX * NW;
  static_assert(WK * KU * 64 == CK, "r12rsb xs: full K per CTA");
  static_assert(MT % 2 == 0 && XS >= ((XV & 128) ? 1 : 2) && CP >= 1, "r12rsb xs: MT even, XS >= 2 (xb: >= 1)");
  static_assert((XV & 128) || XS >= ((XV & 1) ? 3 : 2), "r12rsb xs: lag-2 refill needs XS >= 3");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const uint32_t sraw = dd_cap2_b_cpssm_smem_u32(smem_raw);
  const uint32_t xr0 = (sraw + 1023u) & ~1023u;
  const uint32_t wr0 = xr0 + C::XR;
  const uint32_t pr0 = wr0 + C::WRB;
  const uint32_t fb0 = pr0 + C::PB;
  const uint32_t eb0 = fb0 + WK * XS * 8;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wr = warp % WR, wk = warp / WR;
  const int gw = blockIdx.x * NW + warp;
  const int c0 = wk * KU;
  const int4* wq = wp + (size_t)gw * (NL * 32) + lane;
  constexpr size_t sstride = (size_t)G * (NL * 32);
  uint32_t my_e_early = 0u;
  if constexpr ((XV & 2097152) != 0) my_e_early = dd_cap2_b_cpssm_lde(esc + (size_t)(blockIdx.x * (WR * WK) + (threadIdx.x >> 5)) * 32 + (threadIdx.x & 31));
  if constexpr (!XB1D || X3) {
    if (threadIdx.x == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
  }
  if constexpr (XV & 8192) {
    if (threadIdx.x == 32) {
      const uint32_t tot = (uint32_t)m * CK * 2u;
      const uint32_t per = ((tot + gridDim.x - 1) / gridDim.x + 15u) & ~15u;
      const uint32_t beg = blockIdx.x * per;
      if (beg < tot) {
        const uint32_t len = min(per, tot - beg);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(reinterpret_cast<const char*>(xg) + beg), "r"(len) : "memory");
      }
    }
  }
  auto stage_w = [&](int slot, int si) {
    if (si < KU) {
#pragma unroll
      for (int l = 0; l < NL; ++l) {
        const uint32_t dst = wr0 + (uint32_t)((((slot * NW + warp) * NL + l) * 32 + lane) * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(wq + (size_t)si * sstride + l * 32)
                     : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (!(XV & 4096)) {
#pragma unroll
    for (int q = 0; q < CP; ++q) {
      stage_w(q, q);
      if constexpr ((XV & 524288) != 0) { if (q + 1 < CP) __syncthreads(); }
    }
  }
  const bool leader = (wr == 0) && (lane == 0);
  const uint32_t fb = fb0 + (uint32_t)(wk * XS * 8), eb = eb0 + (uint32_t)(wk * XS * 8);
  const uint32_t xr = xr0 + (uint32_t)(wk * XS * XB);
  auto xb_fill = [&](int s, int chunk) {
    if constexpr (X3) {
      if (lane == 0) {
        if (((XV & 262144) != 0) && (wk & 1) && chunk >= c0 + XS * XBS) {
          r12rsb_xs_arrive(fb + 8u * s);
          return;
        }
        r12rsb_xs_expect(fb + 8u * s, (uint32_t)XB);
        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
                     " [%0], [%1, {%2, %3, %4}], [%5];"
                     :: "r"(xr + (uint32_t)(s * XB)), "l"(&tmx), "r"(0), "r"(0), "r"(chunk), "r"(fb + 8u * s)
                     : "memory");
      }
      return;
    }
    if (lane == 0) r12rsb_xs_expect(fb + 8u * s, (uint32_t)(m * 128 * XBS));
    __syncwarp();
    if (lane < m)
      r12rsb_c_bulk(xr + (uint32_t)(s * XB + lane * C::XRS), xg + (size_t)lane * CK + (size_t)chunk * 64,
                   (uint32_t)(128 * XBS), fb + 8u * s);
  };
  if constexpr ((XV & 1048576) != 0) { stage_w(0, 0); __syncthreads(); }
  unsigned int* xcnt = reinterpret_cast<unsigned int*>(smem_raw + (eb - sraw));
  if constexpr (XB1D) {
    if (wr == 0) {
      if (lane == 0) {
#pragma unroll
        for (int s = 0; s < XS; ++s) {
          r12rsb_xs_mbar_init(fb + 8u * s, 1);
          xcnt[2 * s] = 0u;
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      __syncwarp();
#pragma unroll
      for (int s = 0; s < XS; ++s)
        if (s * XBS < KU) xb_fill(s, c0 + s * XBS);
    }
    if (!X3 && m < C::MP) {
      for (int i = tid; i < WK * XS * (C::MP - m) * 8 * XBS; i += NT) {
        const int chunk16 = i % (8 * XBS), rr = i / (8 * XBS), row = m + rr % (C::MP - m), slab = rr / (C::MP - m);
        const uint32_t a = xr0 + (uint32_t)(slab * XB + row * C::XRS + chunk16 * 16);
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" :: "r"(a), "r"(0u) : "memory");
      }
    }
  }
  if constexpr (XV & 4096) {
#pragma unroll
    for (int q = ((XV & 1048576) != 0) ? 1 : 0; q < CP; ++q) {
      stage_w(q, q);
      if constexpr ((XV & 524288) != 0) { if (q + 1 < CP) __syncthreads(); }
    }
  }
  if (!XB1D && leader) {
#pragma unroll
    for (int s = 0; s < XS; ++s) {
      r12rsb_xs_mbar_init(fb + 8u * s, 1);
      r12rsb_xs_mbar_init(eb + 8u * s, WR);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
    for (int s = 0; s < XS; ++s)
      if (s < KU) {
        r12rsb_xs_expect(fb + 8u * s, (uint32_t)XB);
        r12rsb_xs_tma2d(xr + (uint32_t)(s * XB), &tmx, (c0 + s) * 64, 0, fb + 8u * s);
      }
  }
  const uint32_t my_e = ((XV & 2097152) != 0) ? my_e_early : dd_cap2_b_cpssm_lde(esc + (size_t)gw * 32 + lane);
  __syncthreads();
  if constexpr (ST) { if (threadIdx.x == 0) sd[1] = dd_cap2_b_cpssm_gtime(); t_loop = clock64(); }
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[n][c] = 0.f;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  constexpr bool R12PF = (XV & 268435456) != 0;
  uint32_t r12rsb_nx2 = 0u;
  if constexpr (R12PF) r12rsb_nx2 = __shfl_sync(0xffffffffu, my_e, 1);
  const uint32_t lrow = (uint32_t)((lane & 7) + 8 * (lane >> 4));
  const uint32_t lsw = (uint32_t)(lane & 7), lhi = (uint32_t)((lane >> 3) & 1);
#pragma unroll 1
  for (int si = 0; si < KU; ++si) {
    const int slot = si % CP;
    long long c0w = 0;
    if constexpr (ST) c0w = clock64();
    asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
    int4 w[NL];
#pragma unroll
    for (int l = 0; l < NL; ++l) {
      if constexpr ((XV & 131072) != 0) { if (si > 0) { w[l] = make_int4(lane + l, si, warp, l); continue; } }
      const uint32_t src = wr0 + (uint32_t)((((slot * NW + warp) * NL + l) * 32 + lane) * 16);
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(w[l].x), "=r"(w[l].y), "=r"(w[l].z), "=r"(w[l].w)
                   : "r"(src) : "memory");
    }
    if constexpr (ST) {
      asm volatile("" :: "r"(w[0].x), "r"(w[1].x), "r"(w[2].x));
      tw_w += clock64() - c0w;
      if (si == 0 && lane == 0) {
        const unsigned long long g = dd_cap2_b_cpssm_gtime();
        atomicMin(sd + 8, g);
        atomicMax(sd + 9, g);
      }
    }
    uint32_t A[16];
    dd_cap2_b_cpssm_dec(w[0].x, w[0].y, w[2].x, T0, 0u, A + 0);
    dd_cap2_b_cpssm_dec(w[0].z, w[0].w, w[2].y, T0, 0u, A + 4);
    dd_cap2_b_cpssm_dec(w[1].x, w[1].y, w[2].z, T0, 0u, A + 8);
    dd_cap2_b_cpssm_dec(w[1].z, w[1].w, w[2].w, T0, 0u, A + 12);
    stage_w(slot, si + CP);
    if (((XV & 16777216) == 0) && (nxt >> 18) == (uint32_t)si) {
      do {
        if constexpr ((XV & 134217728) != 0) rs_patch_ubrx16(A, nxt, (uint32_t)lane); else
        if constexpr ((XV & 536870912) != 0) rs_patch_usel16(A, nxt, (uint32_t)lane); else
        if (lane == (int)((nxt >> 13) & 31u)) dd_cap2_b_cpssm_patch<16>(A, nxt);
        ++ep;
        if constexpr (R12PF) {
          nxt = r12rsb_nx2;
          r12rsb_nx2 = ep + 1 < 32 ? __shfl_sync(0xffffffffu, my_e, ep + 1) : 0xFFFFFFFFu;
        } else {
          nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        }
      } while ((nxt >> 18) == (uint32_t)si);
    }
    const int xbt = si / XBS, xj = si % XBS;
    const int xs = xbt % XS;
    long long c0x = 0;
    if constexpr (ST) c0x = clock64();
    r12rsb_xs_wait(fb + 8u * xs, (uint32_t)((xbt / XS) & 1));
    if constexpr (ST) tw_x += clock64() - c0x;
    const uint32_t xt = xr + (uint32_t)(xs * XB);
    uint32_t bk0 = 0, bk1 = 0, bk2 = 0, bk3 = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int np = 0; np < MT / 2; ++np) {
        const uint32_t row = lrow + 16u * np;
        uint32_t b0, b1, b2, b3;
        if constexpr ((XV & 65536) != 0) {
          if (np == 0) {
            const uint32_t ch = ((uint32_t)(2 * q) + lhi) ^ lsw;
            r12rsb_xs_ldsm4(xt + ((uint32_t)xj * C::MP + row) * 128u + ch * 16u, b0, b1, b2, b3);
            bk0 = b0; bk1 = b1; bk2 = b2; bk3 = b3;
          } else { b0 = bk0 ^ 1u; b1 = bk1; b2 = bk2; b3 = bk3; }
        } else if constexpr (X3) {
          const uint32_t ch = ((uint32_t)(2 * q) + lhi) ^ lsw;
          r12rsb_xs_ldsm4(xt + ((uint32_t)xj * C::MP + row) * 128u + ch * 16u, b0, b1, b2, b3);
        } else {
          const uint32_t ch = XB1D ? ((uint32_t)(8 * xj + 2 * q) + lhi) : (((uint32_t)(2 * q) + lhi) ^ lsw);
          r12rsb_xs_ldsm4(xt + row * (uint32_t)C::XRS + ch * 16u, b0, b1, b2, b3);
        }
        dd_cap2_b_cpssm_mma(acc[2 * np], A + 4 * q, b0, b1);
        dd_cap2_b_cpssm_mma(acc[2 * np + 1], A + 4 * q, b2, b3);
      }
    }
    __syncwarp();
    if constexpr (XB1D) {
      if (xj != XBS - 1) continue;
      uint32_t last = 0;
      if (lane == 0) {
        last = atomicAdd(xcnt + 2 * xs, 1u) == (unsigned)(WR - 1) ? 1u : 0u;
        if (last) xcnt[2 * xs] = 0u;
      }
      last = __shfl_sync(0xffffffffu, last, 0);
      if (last && (xbt + XS) * XBS < KU) xb_fill(xs, c0 + (xbt + XS) * XBS);
      continue;
    }
    if (lane == 0) r12rsb_xs_arrive(eb + 8u * xs);
    constexpr int LAG = (XV & 1) ? 2 : 1;
    if (leader && si >= LAG) {
      const int ps = si - LAG;
      if (ps + XS < KU) {
        const int pxs = ps % XS;
        long long c0e = 0;
        if constexpr (ST) c0e = clock64();
        r12rsb_xs_wait(eb + 8u * pxs, (uint32_t)((ps / XS) & 1));
        if constexpr (ST) tw_e += clock64() - c0e;
        r12rsb_xs_expect(fb + 8u * pxs, (uint32_t)XB);
        r12rsb_xs_tma2d(xr + (uint32_t)(pxs * XB), &tmx, (c0 + ps + XS) * 64, 0, fb + 8u * pxs);
      }
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  if constexpr (ST) {
    if (lane == 0) {
      atomicMax(sd + 2, dd_cap2_b_cpssm_gtime());
      atomicAdd(sd + 4, (unsigned long long)tw_w);
      atomicAdd(sd + 5, (unsigned long long)tw_x);
      atomicAdd(sd + 6, (unsigned long long)tw_e);
      atomicAdd(sd + 7, (unsigned long long)(clock64() - t_loop));
    }
  }
  float4* part = reinterpret_cast<float4*>(smem_raw + (pr0 - sraw));
#pragma unroll
  for (int n = 0; n < MT; ++n)
    part[((size_t)warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  const int NI = WR * MT * 32;
  const int row0 = blockIdx.x * WR * 16;
  dd_cap2_b_cpssm_reduce(part, NI, WK, NI, tid, NT, [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, wrr = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + wrr * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) out[(size_t)tok * CN + row] = __float2bfloat16_rn(vv[c]);
    }
  });
  if constexpr (ST) {
    __syncthreads();
    if (threadIdx.x == 0) sd[3] = dd_cap2_b_cpssm_gtime();
  }
}

typedef CUresult (*R10mdEncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                       const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                       CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static R10mdEncodeTiledFn r12rsb_get_encode() {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
""",
    _CU_CUDART_VERSION.replace('EncodeTiledFn', 'R10mdEncodeTiledFn').replace(""") != cudaSuccess) return nullptr;
#else""", """) != cudaSuccess)
    return nullptr;
#else"""),
    _CU_part_12,
    """static int r12rsb_xs_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, uint32_t T0,
                             int64_t stream, int query, int64_t dbg) {
  using C = R10mdXsCfg<MT, WR, WK, KU, CP, XS, XV>;
  auto kern = r12rsb_xs_gemv<MT, WR, WK, KU, CP, XS, CN, CK, XV>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if (query == 4) return C::SMEM;
  if (N != CN || K != CK || m < 1 || m > 8 * MT) return -12;
  static R10mdEncodeTiledFn enc = ((XV & 128) && !(XV & 1024)) ? nullptr : r12rsb_get_encode();
  if (!enc && (!(XV & 128) || (XV & 1024))) return -20;
  static int attr = -1;
  if (attr < 0) {
    attr = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess ? 1 : 0;
  }
  if (attr != 1) return -6;
  CUtensorMap tm;
  memset(&tm, 0, sizeof(tm));
  if (XV & 1024) {
    cuuint64_t dims[3] = {64u, (cuuint64_t)m, (cuuint64_t)(K / 64)};
    cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128u};
    cuuint32_t box[3] = {64u, (cuuint32_t)(8 * MT), (cuuint32_t)C::XBS};
    cuuint32_t es[3] = {1u, 1u, 1u};
    CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, reinterpret_cast<void*>(x), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                     (XV & 2048) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return -22;
  }
  if (!(XV & 128)) {
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64u, (cuuint32_t)(8 * MT)};
  cuuint32_t es[2] = {1u, 1u};
  CUresult r = enc(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(x), dims, strides, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) return -21;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(CN / (WR * 16), 1, 1);
  lc.blockDim = dim3(C::NT, 1, 1);
  lc.dynamicSmemBytes = C::SMEM;
  lc.stream = (cudaStream_t)stream;
  lc.numAttrs = 0;
  cudaLaunchKernelEx(&lc, kern, tm, reinterpret_cast<const int4*>(wp), reinterpret_cast<__nv_bfloat16*>(out),
                     reinterpret_cast<const uint32_t*>(esc), m, T0, reinterpret_cast<unsigned long long*>(dbg),
                     reinterpret_cast<const __nv_bfloat16*>(x));
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

typedef int (*r12rsb_xs_fn)(int64_t, int64_t, int64_t, int64_t, int, int, int, uint32_t, int64_t, int, int64_t);

typedef int (*r12rsb_launch_fn)(int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, int, int64_t, int64_t,
                              int64_t, int);

}

""",
    _CU_r12rsb_run,
])
_R12RSB_HOST = ""
R12MDC_ESC_CAP = 32
R12MDC_SIGN_OLD = (3, 19, 7, 23, 11, 27, 15, 31)
R12MDC_NIB_DD = (0, 8, 16, 24, 4, 12, 20, 28)
R12MDC_SIGN_DD = (7, 15, 23, 31, 11, 19, 27, 3)
R12MDC_VARIANTS = {
    30: ('ol', None, 0, 0),
    905: ('ol', None, 0, 0),
    902: ('ol', None, 0, 0),
    20: ('mt', (1, 2, 4, 4, 1), 0, 0),
    23: ('mt', (1, 2, 4, 4, 1), 0, 1),
    2401: ('mt', (1, 2, 4, 4, 1), 0, 1),
    2404: ('mt', (1, 2, 4, 4, 1), 0, 1),
    2406: ('mt', (1, 2, 4, 4, 1), 0, 1),
    2407: ('mt', (1, 2, 4, 4, 1), 0, 1),
    2408: ('mt', (1, 2, 4, 4, 1), 0, 1),
    2409: ('mt', (1, 2, 4, 4, 1), 0, 1),
}
R12MDC_STATS = {}
def _r12mdc_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r12mdc_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _r12mdc_units(w, layout):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] (16-bit patterns). layout 0 = Nathen's v18s_units
    (k permuted to match his x-at-use B fragments), 5 = mt_wp0_units layout 5 (natural mma / wgmma A order)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _r12mdc_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _r12mdc_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def _r12mdc_codepos(dd, dev):
    nib = torch.tensor(R12MDC_NIB_DD if dd else tuple(range(0, 32, 4)), device=dev).long()
    pos = torch.tensor(R12MDC_SIGN_DD if dd else R12MDC_SIGN_OLD, device=dev).long()
    return nib, pos
def _r12mdc_c12_bytes(v, dd):
    """Nathen's v18s_c12_bytes (dd=0) / v18d_native_c12_bytes (dd=1): (bytes [r, c, 1536], base, escapes)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib, pos = _r12mdc_codepos(dd, dev)
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _r12mdc_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def _r12mdc_c12_unpack(data, base, esc, dd):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib, pos = _r12mdc_codepos(dd, dev)
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def _r12mdc_table(base, dd):
    if dd:
        return base * 16843009
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v
def _r12mdc_entries(g_e, seq, el, ev, x7, G, cap):
    """Nathen's per-warp escape lists: int32 [G, cap] of seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7, sorted
    by seq inside each warp, -1 padded; None if a list overflows."""
    dev = g_e.device
    esc = torch.full((G, cap), -1, dtype=torch.int32, device=dev)
    if g_e.numel() == 0:
        return esc, 0
    if int(seq.max()) >= (1 << 14) - 1:
        return None, None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > cap:
        return None, int(counts.max())
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = g_e[order], seq[order]
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _r12mdc_i32(entry)
    return esc, int(counts.max())
def _r12mdc_stream(data, esc, rt, wr, wk, ku, s):
    """Nathen's v18s_stream / mt_wp0_stream: whole-grid stream order (each step of the grid is one contiguous region)."""
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None, None, None
    gx, nw = R // (wr * rt), wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    wp = data.view(R * C, B)[(tile * C + chunk).reshape(-1)].contiguous().view(-1)
    if esc is None:
        return wp, torch.full((G, R12MDC_ESC_CAP), -1, dtype=torch.int32, device=dev), 0
    er, ec, el, ev, x7 = esc
    bx_e, rem = er // (wr * rt), er % (wr * rt)
    wr_e, j_e = rem // rt, rem % rt
    by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    wk_e, s_e = rem2 // ku, rem2 % ku
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    lists, mx = _r12mdc_entries(g_e, s_e * rt + j_e, el, ev, x7, G, R12MDC_ESC_CAP)
    return wp, lists, mx
def _r12mdc_join(wp, lists):
    off = (wp.numel() + 255) // 256 * 256
    buf = torch.zeros(off + lists.numel() * 4, dtype=torch.uint8, device=wp.device)
    buf[: wp.numel()].copy_(wp)
    buf[off:].copy_(lists.contiguous().view(torch.uint8).view(-1))
    return buf, off
def _r12mdc_pack_olayer(weight):
    """Nathen's pack_olayer (v18 L1258): [128 row tiles][16 k-blocks][64 rows][64 k], 16-byte chunk c of row r at c ^ (r & 7)."""
    columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
    tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
    return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
def R12MDC_PACK(w, layer, n, variant):
    if layer != "o" or n != 8192 or variant not in R12MDC_VARIANTS:
        raise ValueError("r12mdc: o (8192 x 1024) only, known variants only")
    W = w["o"].contiguous()
    if tuple(W.shape) != (8192, 1024) or W.dtype != torch.bfloat16:
        raise ValueError("r12mdc: o weight must be bf16 [8192, 1024]")
    fam, geo, layout, dd = R12MDC_VARIANTS[variant]
    if fam == "ol":
        return _r12mdc_pack_olayer(W), []
    units = _r12mdc_units(W, layout)
    data, base, esc = _r12mdc_c12_bytes(units, dd)
    fmt = 1
    if not torch.equal(_r12mdc_c12_unpack(data, base, esc, dd), units):
        fmt = 0
    if fmt:
        wp, lists, mx = _r12mdc_stream(data, esc, *geo)
        if lists is None:
            fmt = 0
    if not fmt:                                        # Nathen's whole-matrix BF16 twin: same geometry, 2048 B units
        b16 = _r12mdc_bf16_bytes(units)
        wp, lists, mx = _r12mdc_stream(b16, None, *geo)
        base = 0
    if wp is None:
        raise ValueError("r12mdc: geometry does not tile o")
    buf, off = _r12mdc_join(wp, lists)
    t01 = _r12mdc_table(base, dd) if fmt else 0
    R12MDC_STATS[variant] = (fmt, base, int(esc[0].numel()), mx)
    return buf, [fmt, off, t01]
_R12MDC_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

""",
    _CU___CUDA_ARCH__,
    _CU_R12MDC_NO_SM90A,
    _CU_dec,
    _CU_r12mdc,
    _CU_mma.replace(' mma', ' r12mdc_sm_mma').replace('R11QKA_D', 'R12MDC_SMD'),
    _CU_r12mdc_sm_dec,
    _CU_r12mdc_sm_decx,
    _CU_u,
    """template <int NR>
R12MDC_SMD void r12mdc_sm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    """template <class Emit>
""",
    _CU_r12mdc_sm_reduce,
    _CU_DIAG_2,
    _CU_r12mdc_sm_gemv,
    _CU_min_11,
    _CU_r12mdc_sm_rank,
    """#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_w_2,
    _CU_part_11,
    _CU_min_3,
    """#pragma unroll
          for (int j = 0; j < RT; ++j) r12mdc_sm_decode<FMT, (OPT >> 5) & 1>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) r12mdc_sm_order_point(m, outp);
          if constexpr (C12) {
""",
    _CU_useq_2,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A_2,
    _CU_fold_2,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_5,
    _CU_tok_6,
    _CU_tok_7,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_4,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn_2,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_5,
    """static int r12mdc_sm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

""",
    _CU_DIAG_2,
    _CU_r12mdc_sm_launch_t,
    _CU_r12mdc.replace('R12MDC_SMD', 'R12MDC_MTD').replace('r12mdc_sm_prmt', 'r12mdc_mt_prmt').replace('r12mdc_sm_lde', 'r12mdc_mt_lde').replace('r12mdc_sm_ldx', 'r12mdc_mt_ldx').replace('r12mdc_sm_ldw', 'r12mdc_mt_ldw').replace(' sm', ' mt'),
    _CU_mma.replace(' mma', ' r12mdc_mt_mma').replace('R11QKA_D', 'R12MDC_MTD'),
    _CU_r12mdc_sm_dec.replace('r12mdc_sm_prmt', 'r12mdc_mt_prmt').replace('r12mdc_sm_dec', 'r12mdc_mt_dec').replace('R12MDC_SMD', 'R12MDC_MTD'),
    _CU_r12mdc_sm_decx.replace('R12MDC_SMD', 'R12MDC_MTD').replace('R11mdaSmFmt', 'R11mdaMtFmt').replace('r12mdc_sm_mbar_try', 'r12mdc_mt_mbar_try').replace('r12mdc_sm_gtime', 'r12mdc_mt_gtime').replace('r12mdc_sm_never', 'r12mdc_mt_never').replace('r12mdc_sm_store', 'r12mdc_mt_store').replace('r12mdc_sm_decode', 'r12mdc_mt_decode').replace('r12mdc_sm_shfl_xor4', 'r12mdc_mt_shfl_xor4').replace('r12mdc_sm_add4', 'r12mdc_mt_add4').replace('r12mdc_sm_wait_bar', 'r12mdc_mt_wait_bar').replace('r12mdc_sm_st_async4', 'r12mdc_mt_st_async4').replace('r12mdc_sm_cl_wait', 'r12mdc_mt_cl_wait').replace('r12mdc_sm_cl_arrive', 'r12mdc_mt_cl_arrive').replace('r12mdc_sm_fence_init', 'r12mdc_mt_fence_init').replace('r12mdc_sm_mbar_expect', 'r12mdc_mt_mbar_expect').replace('r12mdc_sm_mbar_init', 'r12mdc_mt_mbar_init').replace('r12mdc_sm_mapa', 'r12mdc_mt_mapa').replace('r12mdc_sm_rank', 'r12mdc_mt_rank').replace('r12mdc_sm_smem_u32', 'r12mdc_mt_smem_u32').replace('r12mdc_sm_order_point', 'r12mdc_mt_order_point').replace(' r12mdc_sm_dec(', ' r12mdc_mt_dec(').replace('r12mdc_sm_decx', 'r12mdc_mt_decx'),
    _CU_u.replace('r12mdc_sm_decx', 'r12mdc_mt_decx').replace('R11mdaSmFmt', 'R11mdaMtFmt'),
    """template <int NR>
R12MDC_MTD void r12mdc_mt_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    """template <class Emit>
""",
    _CU_dd_cap2_b_cpssm_reduce.replace('dd_cap2_b_cpssm', 'r12mdc_mt').replace('R12RSB_CPSSD', 'R12MDC_MTD'),
    _CU_DIAG_3,
    _CU_dd_cap2_b_cpssm_gemv.replace('dd_cap2_b_cpssm', 'r12mdc_mt').replace('CpsSm', 'R11mdaMt').replace("""reinterpret_cast<int4*>(smem);
    uint32_t r12rsb_rb = 0;
    if constexpr ((XV & 8) && CP > 0) {
      static_assert(RED == 0 && !(DIAG & 28), "XV & 8: RED 0 layout only");
      r12rsb_rb = r12mdc_mt_smem_u32(smem) + (uint32_t)(rawbytes + (WK > 1 ? NW * RT * MT * 512 : 0)) +
                (uint32_t)(warp * CP * 8);
      if (lane == 0""", '[&](int slot, int s').replace('* rawring', """ w[ST][RT][NL];
    uint4 xv[ST][MT][2];
    auto load""").replace('* 16;', '* (XM >= 9 ? 8 : 16);').replace("""}

    """, """}

    if constexpr (XM == 2 || XM == 3 || XM == 5) {
      const int ks = K / S;
      for (int v = tid; v < MTT * 8 * ks / 8; v += nt) {
        const int t = v / (ks / 8), c = v % (ks / 8);
        const void* src = x + (size_t)min(t, m - 1) * K + blockIdx.y * ks + c * 8;
        void* dst = sx + t * (ks + 8) + c * 8;
        if constexpr (XM == 3 || XM == 5) {
          const uint32_t sa = r12mdc_mt_smem_u32(dst);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(src) : "memory");
        } else *reinterpret_cast<uint4*>(dst) = r12mdc_mt_ldx(src);
      }
      if constexpr (XM == 3 || XM == 5) asm volatile("cp.async.commit_group;" ::: "memory");
      else __syncthreads();
    }
    """).replace('* TV ', '* (RED == 4 ? MTT * 4 : TV) ').replace(' 2 ?', ' 2 || RED == 4) ?').replace('= RED', '= (RED').replace(' MT,', ' MTT,').replace(' * 32 :', ' * TG * 32 :').replace('31,', """31;
    const int""").replace(', lane', ', warp = pw / TG, tg = pw % TG, lane').replace('x, warp =', 'x, pw =').replace('512', """2048 : 0;
  int4* sw = reinterpret_cast<int4*>(smem + xbytes)""").replace('RT * NL * 2048', 'RT * NA * 2048').replace('* WK *', """* (K / (CS ? CS : gridDim.y) + 8) * 2 : 0;
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(smem);
  const int wbytes = XM == 4 ? CWR * CWK *""").replace('* WR *', '* 8 *').replace('CP', '(XM == 2 || XM == 3 || XM == 5) ? MTT').replace('rawbytes', 'xbytes').replace('= 3) ', '= 3 || RED == 4) ').replace('NA;', 'NA, MTT = MT * TG;').replace(', (XV & 32) ? 2 : 0', ''),
    _CU_min_12,
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          r12mdc_mt_order_point(m, outp);
        } else {
          int4 current[RT][NL];
#pragma unroll
          for(int j=0;j<RT;++j)
#pragma unroll
            for(int z=0;z<NL;++z)current[j][z]=w[s][j][z];
          if(si+ST<KU)load(s,si+ST);
          uint32_t b[MT][8];
          if constexpr (XM == 7 || XM == 8 || XM == 11) {
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              const __nv_bfloat16* xp = x0 + (size_t)min((tg * MT + n) * 8 + (lane >> 2), m - 1) * K + si * 64;
              const uint4 z0=r12mdc_mt_ldx(xp), z1=r12mdc_mt_ldx(xp+(XM >= 9 ? 32 : 8));
              b[n][0]=z0.x; b[n][1]=z0.y; b[n][2]=z0.z; b[n][3]=z0.w;
              b[n][4]=z1.x; b[n][5]=z1.y; b[n][6]=z1.z; b[n][7]=z1.w;
            }
            r12mdc_mt_order_point(m, outp);
          }
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) if (XM != 4 || tg == 0) r12mdc_mt_decode<FMT, DEC>(current[j], A[j], T0, T1, U0, U1);
""",
    _CU_part_11,
    _CU_b_3,
    _CU_useq_2.replace("""
          }
""", """
          }
          if constexpr (XM == 4) {
            if (tg == 0) {
""").replace('r12mdc_sm_patch', 'r12mdc_mt_patch').replace(' = (', ' = (XM == 4 && tg != 0) ? 0xFFFFFFFEu : ('),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q)
                  sw[((warp * RT + j) * NA * 4 + q) * 32 + lane] =
                    make_int4(A[j][q*4], A[j][q*4+1], A[j][q*4+2], A[j][q*4+3]);
            }
            __syncthreads();
            if (tg != 0) {
#pragma unroll
              for (int j = 0; j < RT; ++j)
#pragma unroll
                for (int q = 0; q < NA * 4; ++q) {
                  const int4 v = sw[((warp * RT + j) * NA * 4 + q) * 32 + lane];
                  A[j][q*4]=v.x; A[j][q*4+1]=v.y; A[j][q*4+2]=v.z; A[j][q*4+3]=v.w;
                }
            }
          }
          if constexpr (XM == 6 || XM == 8 || XM == 10) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
              for (int n = 0; n < MT; ++n)
#pragma unroll
                for (int j = 0; j < RT; ++j)
                  r12mdc_mt_mma(acc[0][j][n], A[j] + q * 4, b[n][2*q], b[n][2*q+1]);
          } else if constexpr (XM == 5) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
              for (int np = 0; np < (MT + 1) / 2; ++np) {
                const int tok = tg * MT * 8 + np * 16 + (lane & 7) + (MT == 1 ? 0 : (lane >> 4) * 8);
                const int col = (wk * KU + si) * 64 + q * 16 + ((lane >> 3) & 1) * 8;
                const uint32_t addr = r12mdc_mt_smem_u32(sx + tok * (K / S + 8) + col);
                uint32_t b0,b1,b2,b3;
                if constexpr (MT == 1)
                  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
                else
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
#pragma unroll
                for (int j = 0; j < RT; ++j) {
                  r12mdc_mt_mma(acc[0][j][np * 2], A[j] + q * 4, b0, b1);
                  if constexpr (MT > 1) r12mdc_mt_mma(acc[0][j][np * 2 + 1], A[j] + q * 4, b2, b3);
                }
              }
            }
          } else {
#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n) {
              uint32_t bx[8];
              if constexpr (XM >= 1 && XM <= 4 && !NOX) {
                const int tok = min((tg * MT + n) * 8 + (lane >> 2), m - 1);
                const __nv_bfloat16* xp;
                if constexpr (XM == 2 || XM == 3 || XM == 5)
                  xp = sx + (size_t)tok * (K / S + 8) + (wk * KU + si) * 64 + (lane & 3) * 16;
                else xp = x0 + (size_t)tok * K + si * 64;
                uint4 z0, z1;
                if constexpr (XM == 2 || XM == 3 || XM == 5) {
                  z0 = *reinterpret_cast<const uint4*>(xp);
                  z1 = *reinterpret_cast<const uint4*>(xp + 8);
                } else {
                  z0 = r12mdc_mt_ldx(xp); z1 = r12mdc_mt_ldx(xp + (XM >= 9 ? 32 : 8));
                }
                bx[0]=z0.x; bx[1]=z0.y; bx[2]=z0.z; bx[3]=z0.w;
                bx[4]=z1.x; bx[5]=z1.y; bx[6]=z1.z; bx[7]=z1.w;
              }
""",
    _CU_NOMMA,
    _CU_A_2.replace('r12mdc_sm_mma', 'r12mdc_mt_mma').replace("""}
        }""", """}
            }
          }
          if constexpr (XM == 4) __syncthreads();
        }""").replace("""1]);
                }""", """1]));
                }""").replace('4 * q, b[n][2 * q], b[n][2 * q + 1]))', '4 * q, b[n][2 * q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b[n][2 * q + 1]))').replace('16 + 4 * q, b[n][2 * q', '16 + 4 * q, ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[n][2 * q').replace('1]);', '1]));').replace('q], ', 'q]), ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : ').replace(', b[', ', ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b[').replace('1];', '1]);').replace('q] ^ b', 'q]) ^ ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q + 1] : b').replace('^= b', '^= ((XM >= 1 && XM <= 4 && !NOX) ? bx[2 * q] : b'),
    _CU_fold.replace('dd_cap2_b_cpssm', 'r12mdc_mt'),
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_5.replace('MT', 'MTT').replace('r12mdc_sm_store', 'r12mdc_mt_store').replace('= n ', '= (tg * MT + n) '),
    _CU_tok_8,
    _CU_tok_4.replace('MT', 'MTT').replace('rawbytes', 'xbytes + wbytes').replace('dd_cap2_b_cpssm_store', 'r12mdc_mt_store'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_2.replace('dd_cap2_b_cpssm', 'r12mdc_mt').replace('(t', '(RED == 4 || t').replace('2)', '2 || RED == 4)').replace('rawbytes', 'xbytes + wbytes').replace(' = WR', ' = RED == 4 ? WR * RT * MTT * 32 : WR').replace('* MT *', '* MTT *').replace(' j', ' tg').replace('RT * MT ', 'RT + j) * MTT ').replace('[(', '[(('),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn_2.replace(' (t ', ' (RED == 4 || t ').replace('r12mdc_sm_reduce', """if constexpr (RED == 4) r12mdc_mt_reduce(recv, NIc, S * WK, NIc, tid, nt, emit_full);
            else r12mdc_mt_reduce""").replace('r12mdc_sm_wait_bar', 'r12mdc_mt_wait_bar').replace('r12mdc_sm_st_async4(r12mdc_sm_mapa(r12mdc_sm_smem_u32', 'r12mdc_mt_st_async4(r12mdc_mt_mapa(r12mdc_mt_smem_u32').replace('g)', 'g').replace('+ j) * MT', '+ j) * MTT + tg * MT').replace('((OPT & 8)', 'RED == 4').replace('(tn', '(RED == 4 || tn').replace('= n ', '= (tg * MT + n) '),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_3.replace('dd_cap2_b_cpssm', 'r12mdc_mt').replace('+ n ', '+ (tg * MT + n) ').replace('(n', '((tg * MT + n)'),
    """static int r12mdc_mt_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

""",
    _CU_DIAG_3,
    _CU_r12mdc_sm_launch_t.replace('r12mdc_sm_smem_optin', 'r12mdc_mt_smem_optin').replace("""}
  static""", """}
  if (XM == 2 || XM == 3 || XM == 5) sm += (size_t)MT * TG * 8 * (K / S + 8) * 2;
  if (XM == 4) sm += (size_t)WR * WK * RT * R11mdaMtFmt<FMT>::NA * 2048;
  static""").replace("""* RT * TV * 128;
    """, """* RT * (RED == 4 ? MT * TG * 4 : TV) * 128;
    """).replace('= 2) sm', '= 2 || RED == 4) sm').replace('* 512;', '* TG * 512;').replace(' * MT * 512', ' * MT * TG * 512').replace('* MT, ', '* MT * TG, ').replace(' (OPT & 8) ? 4 * MT :', '').replace('* 8)', '* TG * 8)').replace('* 32', '* TG * 32').replace('OPT', 'XM, TG, DEC').replace('r12mdc_sm_gemv', 'r12mdc_mt_gemv').replace('r12mdc_sm_launch_t', 'r12mdc_mt_launch_t'),
    """namespace r12mdc {
namespace sxm {
using namespace ::r12mdc::mt;
enum : int {
  M_X23A = 1,
  M_W3L = 2,
  M_DD0 = 4,
  M_X23M0 = 8,
  M_G = 16,
  M_W2A = 32,
  M_ELATE = 64,
};

""",
    _CU_sxm_walk,
    """template <int SCH>
""",
    _CU_sxmk,
    """#pragma unroll
    for (int l = 0; l < NL; ++l) w[s][l] = r12mdc_mt_ldw(wq + s * sstride + l * 32 + d);
  };
  auto ldx2 = [&](int s, size_t d) {
    xa[s][0] = r12mdc_mt_ldx(xp0 + s * 64 + d); xb[s][0] = r12mdc_mt_ldx(xp0 + s * 64 + 8 + d);
    xa[s][1] = r12mdc_mt_ldx(xp1 + s * 64 + d); xb[s][1] = r12mdc_mt_ldx(xp1 + s * 64 + 8 + d);
  };
  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (!(SCH & M_ELATE)) my_e = r12mdc_mt_lde(esc + (size_t)gw * 32 + lane);
  ldw3(0, 0); ldx2(0, 0); ldw3(1, 0); ldx2(1, 0);
  if constexpr (SCH & M_W2A) ldw3(2, 0);
  const uint32_t dA = (uint32_t)(w[0][0].x ^ w[0][1].x ^ w[0][2].x ^ w[1][0].x ^ w[1][1].x ^ w[1][2].x) ^
                      xa[0][0].x ^ xb[0][0].x ^ xa[0][1].x ^ xb[0][1].x ^ xa[1][0].x ^ xb[1][0].x ^ xa[1][1].x ^ xb[1][1].x ^
                      ((SCH & M_ELATE) ? 0u : my_e);
  const size_t depA = (size_t)((dA ^ ((SCH & M_W2A) ? (uint32_t)(w[2][0].x ^ w[2][1].x ^ w[2][2].x) : 0u)) & z);
  if constexpr (!(SCH & M_W2A)) ldw3(2, depA);
  if constexpr (!(SCH & M_W3L)) ldw3(3, depA);
  if constexpr (SCH & M_X23A) { ldx2(2, depA); ldx2(3, depA); }
  if constexpr (SCH & M_ELATE) my_e = r12mdc_mt_lde(esc + (size_t)gw * 32 + lane + depA);
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
  for (int s = 0; s < KU; ++s) {
    uint32_t A[16];
    if constexpr (SCH & M_G) {
      if (s >= 2) {
        const uint32_t gz = __float_as_uint(acc[0][3]) & __float_as_uint(acc[1][3]) & z;
#pragma unroll
        for (int l = 0; l < NL; ++l) { w[s][l].x ^= gz; w[s][l].y ^= gz; w[s][l].z ^= gz; w[s][l].w ^= gz; }
      }
    }
    r12mdc_mt_decode<1, DEC>(w[s], A, T0, T1, 0u, 0u);
    sxm_walk(A, (uint32_t)s, nxt, ep, my_e, lane);
    const uint32_t b[MT][8] = {{xa[s][0].x, xa[s][0].y, xa[s][0].z, xa[s][0].w, xb[s][0].x, xb[s][0].y, xb[s][0].z, xb[s][0].w},
                               {xa[s][1].x, xa[s][1].y, xa[s][1].z, xa[s][1].w, xb[s][1].x, xb[s][1].y, xb[s][1].z, xb[s][1].w}};
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) r12mdc_mt_mma(acc[n], A + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
    if (s < 2) {
      const size_t dm = (size_t)(__float_as_uint(acc[0][3]) & __float_as_uint(acc[1][3]) & z);
      if constexpr (SCH & M_X23M0) {
        if (s == 0) { ldx2(2, dm); ldx2(3, dm); }
      } else if constexpr (!(SCH & M_X23A)) {
        ldx2(s + 2, dm);
      }
      if constexpr (SCH & M_W3L) { if (s == 0) ldw3(3, dm); }
    }
  }
  const int row0 = blockIdx.x * (WR * 16);
  constexpr int NI = WR * MT * 32;
  float4* part = reinterpret_cast<float4*>(smem);
#pragma unroll
  for (int n = 0; n < MT; ++n)
    part[((size_t)warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  r12mdc_mt_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) r12mdc_mt_store(out + (size_t)tok * N + row, vv[c]);
    }
  });
  (void)wr;
}

template <int SCH>
""",
    _CU_sxm_launch,
    _CU_r10ro.replace('0RO', '2MDC').replace("""));
}
""", """));
}
R12MDC_OD void ol_mma64(float* a,uint64_t w,uint64_t x) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]) : "l"(w),"l"(x));
}
""").replace(',"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47])', '').replace('49', '17').replace('48', '16').replace(',%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47', '').replace('m64n96k16', 'm64n32k16').replace('ol_mma96', 'ol_mma32').replace(""");
}
R12MDC_OD void ol_arrive""", """);
}
R12MDC_OD void ol_waitb(uint32_t b,int ph) {

  asm volatile("{ .reg .pred ready, expired; .reg .b64 start, now, elapsed;\\n"
    "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\\n"
    "mov.u64 start, %%globaltimer;\\n"
    "WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @ready bra DONE;\\n"
    "mov.u64 now, %%globaltimer; sub.u64 elapsed,now,start;\\n"
    "setp.gt.u64 expired,elapsed,20000000; @expired trap; bra WAIT;\\n"
    "DONE: }" :: "r"(b), "r"(ph) : "memory");

}
template<int WB> R12MDC_OD void ol_waitx(uint32_t b,int ph) { if constexpr(WB) ol_waitb(b,ph); else ol_wait(b,ph); }
R12MDC_OD void ol_arrive""").replace(', int', ',int').replace("""#define R12MDC_OD __device__ __forceinline__
""", '').replace('r10ro', 'r12mdc'),
    _CU_ol_mma128.replace("""}
""", """}

""").replace('R10RO_OD', 'R12MDC_OD'),
    _CU_PIPE,
    _CU_ol_projection.replace("""}
#""", """}
  }
#""").replace("""}
  }
  __syncthreads(""", """}
  }
  if constexpr(!DIRECT) {
  __syncthreads(""").replace("""
    }
  }
  """, """
    }
    }
  }
  """).replace(""" "memory");
    asm volatile("bar""", """ "memory");
    if constexpr(DIRECT) {
    int row=(tid%128/32)*16+(tid%32)/4;
    int col=2*(tid%4);
    #pragma unroll
    for(int j=0;j<BN/8;j++) {
      #pragma unroll
      for(int h=0;h<2;h++) {
        int token=mt*T+(tid/128)*BN+col+8*j;
        if(token<m) out[(long)token*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h]);
        if(token+1<m) out[(long)(token+1)*8192+nt*R+row+8*h]=__float2bfloat16_rn(a[4*j+2*h+1]);
      }
    }
    } else {
    asm volatile("bar""").replace("""if constexpr(BN==160) ol_mma160(a,aw,ax);
if constexpr(BN==192) ol_mma192(a,aw,ax);
if constexpr(BN==224) ol_mma224(a,aw,ax);
if constexpr(BN==256) ol_mma256(a,aw,ax);
""", '').replace(""";
if""", """;
        if constexpr(BN==64) ol_mma64(a,aw,ax);
        if""").replace('96) ol_mma96', '32) ol_mma32').replace("""
      if constexpr(XCP==1||XCP==2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");""", '').replace("""
      ol_wait""", """
      ol_waitx<WB>""").replace("""
        ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);
        if(tid==CT)load(i);
        if constexpr(XCP==2) loadw(i); else loadx(i);
      }
    } else if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait""", 'ol_waitx<WB>').replace("""for(int i=0;i<ST && i<IT;i++) { if constexpr(XCP==2) loadw(i); else loadx(i); }
      #pragma unroll 1
      """, '').replace("""load(i); else loadxk(i,kc);
        }
      }
    } else if constexpr(XCP) """, '').replace("""if constexpr(XCP==3) {
      const int pw_=(tid-CT)>>5, kc=pw_-1;
      if((tid&31)==0 && kc>=0 && kc<BK/64) {
        #pragma unroll 1
        for(int i=0;i<ST && i<IT;i++) loadxk(i,kc);
      }
      if((tid&31)==0 && (tid==CT || (kc>=0 && kc<BK/64))) {
        #pragma unroll 1
        for(int i=ST;i<IT;i++) {
          ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);
          """, '').replace(',"n"((XCP==1||XCP==2)?129:1)', '').replace('shared::cta.b64 [%0],%1;" :: "r"(full', 'shared::cta.b64 [%0],1;" :: "r"(full').replace('if constexpr(XCP!=1 && XCP!=3) ', '').replace(' src=so?w+((long)i*gridDim.x+nt)*AB:w+', ' src=w+').replace("""if constexpr(XCP==2) {
    } else """, '').replace('XCP==1?AB:XCP==2?SB-AB:', '').replace("""  auto loadxk=[&](int i,int kc) {
    const int s=i%ST;
    ol_tma(base+s*SB+AB+(uint32_t)(kc*T*128),&tx,mt*T,i*(BK/64)+kc,full+s*8,px);
  };
  auto loadw=[&](int i) {
    const int s=i%ST, pt=tid-CT;
    const uint8_t* wsrc=so?w+((long)i*gridDim.x+nt)*AB:w+((long)nt*IT+i)*AB;
    #pragma unroll 4
    for(int q=pt;q<AB/16;q+=128)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(base+s*SB+(uint32_t)(q*16)),"l"(wsrc+(size_t)q*16) : "memory");
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  };
  auto loadx=[&](int i) {
    const int s=i%ST, pt=tid-CT;
    const uint32_t xb=base+s*SB+AB;
    #pragma unroll 4
    for(int q=pt;q<T*(BK/64)*8;q+=128) {
      const int c=q&7, tt=(q>>3)%T, kc=(q>>3)/T, tok=mt*T+tt;
      const uint32_t dst=xb+(uint32_t)((kc*T+tt)*128+((c^(tt&7))<<4));
      const uint8_t* src=xg+((size_t)(tok<m?tok:0)*1024+(size_t)i*BK+kc*64+c*8)*2;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst),"l"(src),"r"(tok<m?16:0) : "memory");
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(full+s*8) : "memory");
  };
""", '').replace("""));
  }""", """));
    else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(px));
  }""").replace(""");
    asm """, """);
    if constexpr(XPOL==0) asm """).replace('R10RO_RT_NO_SM90A', 'R12MDC_NO_SM90A').replace("""
  static_assert(!XCP || (PIPE & 2), "XCP needs the producer warpgroup");""", '').replace(',int so,const uint8_t* xg', ''),
    _CU_OLEncode,
    _CU_PIPE,
    _CU_ol_launch_t.replace(',so,(const uint8_t*)x', '').replace('XCP==3?64:', '').replace(' (m < 1 || m > ', '(m<1||m>').replace('XCP', 'DIRECT,WB,XPOL').replace(',int so=0', ''),
    """namespace r12mdc {
#if defined(R12MDC_NO_TWIN) && R12MDC_NO_TWIN
#define R12MDC_TW(e) 995
#else
#define R12MDC_TW(e) (e)
#endif
#define R12MDC_SMX(F, MT, RT, ST, DIAG, NTMAX, WR, WK, KU, OPT) \\
  sm::r12mdc_sm_launch_t<F, MT, RT, ST, 0, DIAG, NTMAX, 0, 8192, 1024, WR, WK, KU, 1, OPT>( \\
      wp, ex, eo, es, m, 8192, 1024, WR, WK, KU, 1, t01, 0, st, 0)
#define R12MDC_MTX(F, MT, ST, DIAG, XM, DEC) \\
  mt::r12mdc_mt_launch_t<F, MT, 1, ST, 0, DIAG, 256, 0, 8192, 1024, 2, 4, 4, 1, XM, 1, DEC>( \\
      wp, ex, eo, es, m, 8192, 1024, 2, 4, 4, 1, t01, 0, st, 0)
int dispatch(int64_t v, const uint8_t* W, const void* x, void* out, const long long* q, cudaStream_t s) {
  const int m = (int)q[0];
  const bool c12 = q[1] != 0;
  const long long t01 = q[3];
  const int64_t wp = (int64_t)W, ex = (int64_t)x, eo = (int64_t)out, es = (int64_t)(W + q[2]), st = (int64_t)s;
  (void)c12; (void)t01; (void)wp; (void)ex; (void)eo; (void)es; (void)st;
  switch (v) {
    case 30: return ol::ol_launch_t<32, 128, 8, 1, 1, 1, 1, 1, 1, 0>(x, W, out, m, s);
    case 905: return ol::ol_launch_t<32, 128, 5, 1, 1, 1, 1, 1, 1, 0>(x, W, out, m, s);
    case 902: return ol::ol_launch_t<32, 128, 6, 1, 1, 1, 1, 1, 1, 0>(x, W, out, m, s);
    case 20: return c12 ? R12MDC_MTX(1, 2, 1, 0, 7, 0) : R12MDC_TW(R12MDC_MTX(0, 2, 1, 0, 7, 0));
    case 23: return c12 ? R12MDC_MTX(1, 2, 1, 0, 7, 1) : R12MDC_TW(R12MDC_MTX(0, 2, 1, 0, 7, 1));
    case 2401: return c12 ? sxm::sxm_launch<0>(W, x, out, q, s) : 961;
    case 2404: return c12 ? sxm::sxm_launch<8>(W, x, out, q, s) : 961;
    case 2406: return c12 ? sxm::sxm_launch<24>(W, x, out, q, s) : 961;
    case 2407: return c12 ? sxm::sxm_launch<26>(W, x, out, q, s) : 961;
    case 2408: return c12 ? sxm::sxm_launch<56>(W, x, out, q, s) : 961;
    case 2409: return c12 ? sxm::sxm_launch<88>(W, x, out, q, s) : 961;
    default: return 990;
  }
}
#undef R12MDC_SMX
#undef R12MDC_MTX
#undef R12MDC_TW
}

""",
    _CU_r12mdc_run,
])
_R12MDC_HOST = ""
R12RSD_SIGN_OLD = (3, 19, 7, 23, 11, 27, 15, 31)
R12RSD_NIB_DD = (0, 8, 16, 24, 4, 12, 20, 28)
R12RSD_SIGN_DD = (7, 15, 23, 31, 11, 19, 27, 3)
R12RSD_ESC_CAP = 32
R12RSD_K = {"pooler": 8192, "unpooler": 4096}
def R12RSD_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order (v18s_units)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def R12RSD_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def R12RSD_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def R12RSD_bf16_bytes(v):
    r, c = v.shape[:2]
    words = R12RSD_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def R12RSD_c12_bytes(v, dd):
    """v18s_c12_bytes (dd False) / dd_cap2_b_cpssm_c12_bytes (dd True): (bytes [r, c, 1536], base, escapes)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(R12RSD_NIB_DD, device=dev).long() if dd else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(R12RSD_SIGN_DD if dd else R12RSD_SIGN_OLD, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = R12RSD_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def R12RSD_c12_unpack(data, base, esc, dd):
    """Inverse of R12RSD_c12_bytes (Nathen's exactness proof at pack time)."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor(R12RSD_NIB_DD, device=dev).long() if dd else (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(R12RSD_SIGN_DD if dd else R12RSD_SIGN_OLD, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def R12RSD_table(base, dd):
    if dd:
        return base * 16843009
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v
def R12RSD_pack_format(w, fmt, dd):
    """v18s_pack_format for fmt 0 (BF16 units) / 1 (12-bit); None if the 12-bit pack is not exact."""
    v = R12RSD_units(w)
    if fmt == 0:
        return {"data": R12RSD_bf16_bytes(v).contiguous(), "t01": 0, "u01": 0, "esc": None, "fmt": 0}
    data, base, esc = R12RSD_c12_bytes(v, dd)
    if not torch.equal(R12RSD_c12_unpack(data, base, esc, dd), v):
        return None
    esc = esc + (torch.full_like(esc[0], 0),)
    return {"data": data.contiguous(), "t01": R12RSD_table(base, dd), "u01": 0, "esc": esc, "fmt": 1,
            "n_esc": int(esc[0].numel()), "base": base}
def R12RSD_stream(pk, rt, wr, wk, ku, s, cta_major=False):
    """v18s_stream: stream-ordered units + per-warp escape lists, or None on overflow. cta_major (ours, variant 5):
    unit (cta, step, warp, j) at ((cta * KU + step) * NW + warp) * RT + j instead of (step, global warp, j)."""
    data = pk["data"]
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk)
    if cta_major:
        idx = idx.view(ku, G // nw, nw, rt).permute(1, 0, 2, 3)
    idx = idx.reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, R12RSD_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > R12RSD_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7
                 | x7[order].long())
        esc[g_s, rank] = R12RSD_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "u01": pk["u01"], "fmt": pk["fmt"],
            "max_esc": int((esc != -1).sum(1).max())}
R14SMA_ESC_CAP = 32
R14SMA_SIGN_OLD = (3, 19, 7, 23, 11, 27, 15, 31)
R14SMA_NIB_DD = (0, 8, 16, 24, 4, 12, 20, 28)
R14SMA_SIGN_DD = (7, 15, 23, 31, 11, 19, 27, 3)
R14SMA_VARIANTS = {1: ("sm", (1, 4, 8, 2, 1), 0, 0)}
R14SMA_OM = {
    200: (4, 4, 1, 4, 1, 1),
    201: (4, 4, 1, 2, 1, 1),
    202: (2, 8, 1, 2, 1, 2),
    204: (4, 8, 1, 2, 1, 1),
    205: (1, 8, 1, 2, 1, 4),
    210: (4, 16, 4, 4, 1, 1),
    211: (4, 8, 4, 8, 1, 1),
    212: (4, 8, 4, 4, 1, 1),
    213: (2, 16, 2, 2, 1, 2),
    214: (4, 16, 2, 2, 1, 1),
    206: (4, 16, 4, 4, 0, 1),
    235: (2, 16, 2, 1, 1, 2),
    236: (2, 16, 2, 2, 1, 2),
    237: (2, 16, 2, 2, 1, 2),
    238: (2, 16, 2, 1, 1, 2),
    239: (4, 4, 1, 2, 1, 1),
    240: (4, 8, 4, 4, 1, 1),
    241: (4, 4, 1, 2, 1, 1),
    242: (4, 4, 1, 2, 1, 1),
    243: (4, 8, 4, 4, 1, 1),
    244: (4, 8, 4, 4, 1, 1),
}
R14SMA_STATS = {}
R14SMA_SX = {
    300: 0,
    301: 18682,
    302: 26874,
    303: 22774,
    304: 30966,
    305: 234,
    306: 84218,
    307: 2298,
    308: 149626,
}
def _r14sma_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r14sma_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)
def _r14sma_units(w, layout):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] (16-bit patterns). layout 0 = Nathen's v18s_units
    (k permuted to match his x-at-use B fragments), 5 = mt_wp0_units layout 5 (natural mma / wgmma A order)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    if layout == 5:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)
def _r14sma_bf16_bytes(v):
    r, c = v.shape[:2]
    words = _r14sma_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)
def _r14sma_codepos(dd, dev):
    nib = torch.tensor(R14SMA_NIB_DD if dd else tuple(range(0, 32, 4)), device=dev).long()
    pos = torch.tensor(R14SMA_SIGN_DD if dd else R14SMA_SIGN_OLD, device=dev).long()
    return nib, pos
def _r14sma_c12_bytes(v, dd):
    """Nathen's v18s_c12_bytes (dd=0) / v18d_native_c12_bytes (dd=1): (bytes [r, c, 1536], base, escapes)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib, pos = _r14sma_codepos(dd, dev)
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _r14sma_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)
def _r14sma_c12_unpack(data, base, esc, dd):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib, pos = _r14sma_codepos(dd, dev)
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val
def _r14sma_table(base, dd):
    if dd:
        return base * 16843009
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v
def _r14sma_entries(g_e, seq, el, ev, x7, G, cap):
    """Nathen's per-warp escape lists: int32 [G, cap] of seq << 18 | lane << 13 | reg << 8 | half << 7 | xor7, sorted
    by seq inside each warp, -1 padded; None if a list overflows."""
    dev = g_e.device
    esc = torch.full((G, cap), -1, dtype=torch.int32, device=dev)
    if g_e.numel() == 0:
        return esc, 0
    if int(seq.max()) >= (1 << 14) - 1:
        return None, None
    counts = torch.bincount(g_e, minlength=G)
    if int(counts.max()) > cap:
        return None, int(counts.max())
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = g_e[order], seq[order]
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2
    entry = seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 | x7[order].long()
    esc[g_s, rank] = _r14sma_i32(entry)
    return esc, int(counts.max())
def _r14sma_stream(data, esc, rt, wr, wk, ku, s):
    """Nathen's v18s_stream / mt_wp0_stream: whole-grid stream order (each step of the grid is one contiguous region)."""
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None, None, None
    gx, nw = R // (wr * rt), wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    wp = data.view(R * C, B)[(tile * C + chunk).reshape(-1)].contiguous().view(-1)
    if esc is None:
        return wp, torch.full((G, R14SMA_ESC_CAP), -1, dtype=torch.int32, device=dev), 0
    er, ec, el, ev, x7 = esc
    bx_e, rem = er // (wr * rt), er % (wr * rt)
    wr_e, j_e = rem // rt, rem % rt
    by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    wk_e, s_e = rem2 // ku, rem2 % ku
    g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
    lists, mx = _r14sma_entries(g_e, s_e * rt + j_e, el, ev, x7, G, R14SMA_ESC_CAP)
    return wp, lists, mx
def _r14sma_join(wp, lists):
    off = (wp.numel() + 255) // 256 * 256
    buf = torch.zeros(off + lists.numel() * 4, dtype=torch.uint8, device=wp.device)
    buf[: wp.numel()].copy_(wp)
    buf[off:].copy_(lists.contiguous().view(torch.uint8).view(-1))
    return buf, off
_R14SMA_CACHE = {}
_R14SMA_OWNER = None
def _r14sma_w32(v):
    v = v & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
def _r14sma_om_index(tpc, ks, tpw, dev):
    """(row, k) of every om element, shape [NC, NW, N = TPW * U units, 4 steps, 32 lanes, 8]: warp w = (tile group
    w // KS, k-slice w % KS); unit n = (tile i = n // U, unit u = n % U); group e0..e7 of (lane g t, step s = 4u + j) =
    W[g][k0], W[g][k0+1], W[g+8][k0], W[g+8][k0+1], W[g][k0+2], W[g][k0+3], W[g+8][k0+2], W[g+8][k0+3] of the tile with
    k0 = ks * KW + 32 (s >> 1) + 8 t + 4 (s & 1): decodediet's words (e0,e1) (e2,e3) (e4,e5) (e6,e7) = A fragment a0..a3."""
    NW, U, KW, RPC = (tpc // tpw) * ks, 16 // ks, 1024 // ks, 16 * tpc
    N, NC = tpw * U, 8192 // RPC
    c = torch.arange(NC, device=dev).view(NC, 1, 1, 1, 1, 1)
    w = torch.arange(NW, device=dev).view(1, NW, 1, 1, 1, 1)
    n = torch.arange(N, device=dev).view(1, 1, N, 1, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 1, 4, 1, 1)
    l = torch.arange(32, device=dev).view(1, 1, 1, 1, 32, 1)
    e = torch.arange(8, device=dev).view(1, 1, 1, 1, 1, 8)
    tile, kslice = (w // ks) * tpw + n // U, w % ks
    g, t = l >> 2, l & 3
    s = 4 * (n % U) + j
    k0 = kslice * KW + 32 * (s >> 1) + 8 * t + 4 * (s & 1)
    row = c * RPC + 16 * tile + g + 8 * ((e >> 1) & 1)
    k = k0 + (e & 1) + 2 * (e >> 2)
    shp = (NC, NW, N, 4, 32, 8)
    return row.expand(shp), k.expand(shp)
def _r14sma_om(W, tpc, ks, tpw):
    """om pack: (buf, [escape byte offset, T, ECAP]) or None on escape-list overflow."""
    key = ("om", W.data_ptr(), tpc, ks, tpw)
    if key in _R14SMA_CACHE:
        return _R14SMA_CACHE[key]
    dev = W.device
    RPC = 16 * tpc
    NC = 8192 // RPC
    bits = W.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    row, k = _r14sma_om_index(tpc, ks, tpw, dev)
    G = bits[row, k]
    L, H = G & 0xFF, G >> 8
    sg, eh = H >> 7, H & 0x7F
    hist = torch.bincount(eh.flatten(), minlength=128)
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = eh - base
    escm = (d < 0) | (d > 7)
    d = torch.where(escm, torch.zeros_like(d), d)
    wrong = (((sg << 7) | (base + d)) << 8) | L
    C = torch.zeros(G.shape[:5], dtype=torch.int64, device=dev)
    for i in range(4):
        C |= d[..., i] << (8 * i)
        C |= sg[..., i] << (8 * i + 7)
        C |= d[..., 4 + i] << (8 * i + 4)
        C |= sg[..., 4 + i] << ((8 * i + 11) % 32)
    L0 = L[..., 0] | (L[..., 1] << 8) | (L[..., 2] << 16) | (L[..., 3] << 24)
    L1 = L[..., 4] | (L[..., 5] << 8) | (L[..., 6] << 16) | (L[..., 7] << 24)
    words = torch.stack([L0, L1, C], 3).permute(0, 1, 2, 3, 5, 4).contiguous()
    stream = _r14sma_w32(words).view(-1).view(torch.uint8)
    ci = torch.arange(NC, device=dev).view(NC, 1, 1, 1, 1, 1).expand(G.shape)
    sel = escm.nonzero(as_tuple=True)
    ec, er, ek, et, ew = ci[sel], row[sel], k[sel], G[sel], wrong[sel]
    cnt = torch.bincount(ec, minlength=NC)
    ecap = R14SMA_ESC_CAP
    if int(cnt.max()) > ecap - 1:
        _R14SMA_CACHE[key] = None
        return None
    order = torch.argsort(ec * 8192 * 1024 + er * 1024 + ek, stable=True)
    ec, er, ek, et, ew = ec[order], er[order], ek[order], et[order], ew[order]
    start = torch.cumsum(cnt, 0) - cnt
    slot = 1 + torch.arange(ec.numel(), device=dev) - start[ec]
    ent = torch.zeros((NC, ecap, 4), dtype=torch.int64, device=dev)
    ent[:, 0, 0] = cnt
    ent[ec, slot, 0] = ek | ((er - ec * RPC) << 16)
    ent[ec, slot, 1] = et
    ent[ec, slot, 2] = ew
    lists = _r14sma_w32(ent).view(-1).view(torch.uint8)
    off = (stream.numel() + 255) // 256 * 256
    buf = torch.zeros(off + lists.numel() + 256, dtype=torch.uint8, device=dev)
    buf[: stream.numel()].copy_(stream)
    buf[off: off + lists.numel()].copy_(lists)
    R14SMA_STATS[("om", tpc, ks, tpw)] = (base, int(escm.sum()), int(cnt.max()))
    res = (buf, [off, base * 0x01010101, ecap])
    _R14SMA_CACHE[key] = res
    return res
def R14SMA_PACK(w, layer, n, variant):
    if layer != "o" or n != 8192:
        raise ValueError("r14sma: o (8192 x 1024) only")
    global _R14SMA_OWNER
    W = w["o"].contiguous()
    if _R14SMA_OWNER is not W:
        _R14SMA_CACHE.clear()
        _R14SMA_OWNER = W
    if tuple(W.shape) != (8192, 1024) or W.dtype != torch.bfloat16:
        raise ValueError("r14sma: o weight must be bf16 [8192, 1024]")
    if variant in R14SMA_OM:
        tpc, ks, tpw = R14SMA_OM[variant][:3]
        res = _r14sma_om(W, tpc, ks, tpw)
        if res is not None:
            return res
        buf, prm = _r14sma_twin(W)
        return buf, [-1] + prm
    if variant != 1 and variant not in R14SMA_SX:
        raise ValueError("r14sma: unknown variant %d" % variant)
    buf, prm = _r14sma_twin(W)
    if variant in R14SMA_SX and prm[0] != 1:
        raise ValueError("r14sma: sx needs the 12-bit pack")
    return buf, prm
def _r14sma_twin(W):
    key = ("twin", W.data_ptr())
    if key in _R14SMA_CACHE:
        return _R14SMA_CACHE[key]
    fam, geo, layout, dd = R14SMA_VARIANTS[1]
    units = _r14sma_units(W, layout)
    data, base, esc = _r14sma_c12_bytes(units, dd)
    fmt = 1
    if not torch.equal(_r14sma_c12_unpack(data, base, esc, dd), units):
        fmt = 0
    if fmt:
        wp, lists, mx = _r14sma_stream(data, esc, *geo)
        if lists is None:
            fmt = 0
    if not fmt:
        b16 = _r14sma_bf16_bytes(units)
        wp, lists, mx = _r14sma_stream(b16, None, *geo)
        base = 0
    if wp is None:
        raise ValueError("r14sma: geometry does not tile o")
    buf, off = _r14sma_join(wp, lists)
    t01 = _r14sma_table(base, dd) if fmt else 0
    R14SMA_STATS[1] = (fmt, base, int(esc[0].numel()), mx)
    _R14SMA_CACHE[key] = (buf, [fmt, off, t01])
    return _R14SMA_CACHE[key]
_R14SMA_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <cooperative_groups.h>

""",
    _CU___CUDA_ARCH__,
    _CU_R12MDC_NO_SM90A.replace('2MDC', '4SMA').replace('r12mdc', 'r14sma'),
    _CU_dec.replace('R12MDC_OD', 'R14SMA_OD'),
    _CU_r12mdc.replace('2mdc', '4sma').replace('2MDC', '4SMA'),
    _CU_mma.replace(' mma', ' r14sma_sm_mma').replace('R11QKA_D', 'R14SMA_SMD'),
    _CU_r12mdc_sm_dec.replace('2mdc', '4sma').replace('R12MDC_SMD', 'R14SMA_SMD'),
    _CU_r12mdc_sm_decx.replace('2mdc', '4sma').replace('2MDC', '4SMA').replace('R11mdaSmFmt', 'R12mdaSmFmt'),
    _CU_u.replace('2mdc', '4sma').replace('R11mdaSmFmt', 'R12mdaSmFmt'),
    """template <int NR>
R14SMA_SMD void r14sma_sm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    """template <class Emit>
""",
    _CU_r12mdc_sm_reduce.replace('2mdc', '4sma').replace('R12MDC_SMD', 'R14SMA_SMD'),
    _CU_DIAG_2,
    _CU_r12mdc_sm_gemv.replace('2mdc', '4sma').replace('R11mdaSmFmt', 'R12mdaSmFmt'),
    _CU_min_11.replace('2mdc', '4sma'),
    _CU_r12mdc_sm_rank.replace('2mdc', '4sma'),
    """#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_w_2.replace('r12mdc_sm_order_point', 'r14sma_sm_order_point'),
    _CU_part_11,
    _CU_min_3.replace('2mdc', '4sma'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j) r14sma_sm_decode<FMT, (OPT >> 5) & 1>(w[s][j], A[j], T0, T1, U0, U1);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) r14sma_sm_order_point(m, outp);
          if constexpr (C12) {
""",
    _CU_useq_2.replace('r12mdc_sm_patch', 'r14sma_sm_patch'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A_2.replace('2mdc', '4sma'),
    _CU_fold_2.replace('2mdc', '4sma'),
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_5.replace('r12mdc_sm_store', 'r14sma_sm_store'),
    _CU_tok_6.replace('r12mdc_sm_store', 'r14sma_sm_store'),
    _CU_tok_7.replace('r12mdc_sm_store', 'r14sma_sm_store'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_4.replace('2mdc', '4sma'),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn_2.replace('2mdc', '4sma'),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_5.replace('2mdc', '4sma'),
    """static int r14sma_sm_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

""",
    _CU_DIAG_2,
    _CU_r12mdc_sm_launch_t.replace('2mdc', '4sma'),
    """namespace r14sma {
namespace om {
""",
    _CU_ldw_3,
    _CU_MINB,
    _CU_omk,
    _CU_wp,
    """#pragma unroll
    for (int p = 0; p < 3; ++p) w[n][p] = ldw(wp + n * 1536 + p * 512);
  if constexpr (ESC != 0) {
    if (warp == NW - 1) {
#pragma unroll
      for (int i = lane; i < 8 * RPC; i += 32) (&ecorr[0][0])[i] = 0.f;
      __syncwarp();
      const int cnt = __shfl_sync(0xffffffffu, (int)en.x, 0);
      if (lane >= 1 && lane <= cnt) {
        const int k = (int)(en.x & 0xFFFFu), r = (int)(en.x >> 16);
        const float tv = bf(en.y & 0xFFFFu), wv = bf(en.z & 0xFFFFu);
        for (int tok = 0; tok < m; ++tok) {
          unsigned short xs;
          asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(x + (size_t)tok * 1024 + k));
          const float xv = bf((uint32_t)xs);
          atomicAdd(&ecorr[tok][r], fmaf(tv, xv, -(wv * xv)));
        }
      }
    }
  }
  const uint32_t zero = T >> 31;
  float acc[TPW][4];
""",
    _CU_part_13,
    _CU_dep,
    _CU_b_5,
    _CU_MINB,
    _CU_launch_10,
    """namespace omx {
""",
    _CU_ldw_3,
    _CU_MINB_2,
    _CU_omk.replace('- 1 &', """- 1);
  if (ESC && !(G & 128) && is_helper &""").replace('& warp', '& helper_tok < 8) : (warp').replace("""0u);
  if (ESC &&""", """0u);
  const int helper_tok = NW - 1 - warp;
  const bool is_helper = (G & 32) ? (helper_tok < m &&""").replace("""3;
  const""", """3;
  if constexpr (G & 128) {
    constexpr int HW = (G & 256) ? 4 : 8;
    if (warp >= NW) {
      uint4 en = make_uint4(0u, 0u, 0u, 0u);
      if (lane < ecap) en = ldw(esc + (size_t)blockIdx.x * ecap + lane);
      const int cnt = __shfl_sync(0xffffffffu, (int)en.x, 0);
      for (int tok = warp - NW; tok < 8; tok += HW) {
        for (int r = lane; r < RPC; r += 32) ecorr[tok][r] = 0.f;
        __syncwarp();
        if (tok < m && lane >= 1 && lane <= cnt) {
          const int k = (int)(en.x & 0xFFFFu), r = (int)(en.x >> 16);
          unsigned short xs;
          asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(x + (size_t)tok * 1024 + k));
          const float xv = bf((uint32_t)xs);
          atomicAdd(&ecorr[tok][r], fmaf(bf(en.y & 0xFFFFu), xv, -(bf(en.z & 0xFFFFu) * xv)));
        }
      }
      __syncthreads();
      return;
    }
  }
  const""").replace('omk', 'omg').replace('KS *', 'KS + ((G & 128) ? ((G & 256) ? 4 : 8) : 0)) *').replace('__launch_bounds__', '__launch_bounds__('),
    _CU_wp,
    """#pragma unroll
    for (int p = 0; p < 3; ++p) w[n][p] = ldw(wp + n * 1536 + p * 512);
  if constexpr ((G & 4) && DEP < N) {
    const uint32_t zero0 = T >> 31;
    const size_t dep0 = (size_t)((((G & 2) ? (w[0][0].x ^ w[0][1].x ^ w[0][2].x ^ xb[0].x ^ xb[NB - 1].y) : w[0][0].x) ^ ((G & 8) ? en.x : 0u)) & zero0);
#pragma unroll
    for (int p = 0; p < 3; ++p) w[DEP][p] = ldw(wp + dep0 + DEP * 1536 + p * 512);
  }
  if constexpr (ESC != 0 && (G & 32)) {
    if (is_helper) {
      for (int r = lane; r < RPC; r += 32) ecorr[helper_tok][r] = 0.f;
      __syncwarp();
      const int cnt = __shfl_sync(0xffffffffu, (int)en.x, 0);
      const bool valid = lane >= 1 && lane <= cnt;
      const int k = (int)(en.x & 0xFFFFu), r = valid ? (int)(en.x >> 16) : -1;
      float corr = 0.f;
      if (valid) {
        unsigned short xs;
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(x + (size_t)helper_tok * 1024 + k));
        const float xv = bf((uint32_t)xs);
        corr = fmaf(bf(en.y & 0xFFFFu), xv, -(bf(en.z & 0xFFFFu) * xv));
      }
      if constexpr (G & 64) {
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int rr = __shfl_up_sync(0xffffffffu, r, d);
          const float c = __shfl_up_sync(0xffffffffu, corr, d);
          if (valid && lane >= d && rr == r) corr += c;
        }
        const int next_r = __shfl_down_sync(0xffffffffu, r, 1);
        if (valid && (lane == 31 || next_r != r)) ecorr[helper_tok][r] = corr;
      } else {
        if (valid) atomicAdd(&ecorr[helper_tok][r], corr);
      }
    }
  } else if constexpr (ESC != 0 && !(G & 128)) {
    if (warp == NW - 1) {
#pragma unroll
      for (int i = lane; i < 8 * RPC; i += 32) (&ecorr[0][0])[i] = 0.f;
      __syncwarp();
      const int cnt = __shfl_sync(0xffffffffu, (int)en.x, 0);
      if (lane >= 1 && lane <= cnt) {
        const int k = (int)(en.x & 0xFFFFu), r = (int)(en.x >> 16);
        const float tv = bf(en.y & 0xFFFFu), wv = bf(en.z & 0xFFFFu);
        if constexpr (G & 16) {
          unsigned short xs[8];
#pragma unroll
          for (int tok = 0; tok < 8; ++tok) {
            xs[tok] = 0;
            if (tok < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs[tok]) : "l"(x + (size_t)tok * 1024 + k));
          }
#pragma unroll
          for (int tok = 0; tok < 8; ++tok) {
            if (tok < m) {
              const float xv = bf((uint32_t)xs[tok]);
              atomicAdd(&ecorr[tok][r], fmaf(tv, xv, -(wv * xv)));
            }
          }
        } else {
        for (int tok = 0; tok < m; ++tok) {
          unsigned short xs;
          asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(x + (size_t)tok * 1024 + k));
          const float xv = bf((uint32_t)xs);
          atomicAdd(&ecorr[tok][r], fmaf(tv, xv, -(wv * xv)));
        }
        }
      }
    }
  }
  const uint32_t zero = T >> 31;
  float acc[TPW][4];
""",
    _CU_part_13,
    _CU_dep.replace("""U;
    const""", """U;
    if constexpr (G & 1) {
      if (n >= DEP) {
        const uint32_t gz = __float_as_uint(acc[(n - 1) / U][3]) & zero;
#pragma unroll
        for (int p = 0; p < 3; ++p) { w[n][p].x ^= gz; w[n][p].y ^= gz; w[n][p].z ^= gz; w[n][p].w ^= gz; }
      }
    }
    const""").replace('x &', 'x ^ w[n][1].x ^ w[n][2].x ^ xb[0].x ^ xb[NB - 1].y) : w[n][0].x) &').replace(')(w', ')(((G & 2) ? (w').replace('N)', 'N && !((G & 4) && n == 0))'),
    _CU_b_5,
    _CU_MINB_2,
    _CU_launch_10.replace('MINB', 'MINB, G').replace('omk', 'omg').replace('KS *', 'KS + ((G & 128) ? ((G & 256) ? 4 : 8) : 0)) *').replace('(TPC', '((TPC').replace('launch', 'launch_g'),
    """namespace sx {
using namespace ::r14sma::sm;
enum : int {
  S_LFIRST = 1,
  S_X0P = 2,
  S_X1P = 4,
  S_X1T2 = 8,
  S_U12P = 16,
  S_DEPW = 32,
  S_DEPX = 64,
  S_DEPE = 128,
  S_OP = 256,
  S_U1P = 512,
  S_SHFLP = 1024,
  S_DEPU12 = 2048,
  S_DEPX1 = 4096,
  S_OP2 = 8192,
  S_MMA0 = 16384,
  S_DEPU1 = 32768,
  S_NOESC = 65536,
  S_ELATE = 131072,
};

""",
    _CU_sxm_walk.replace('r12mdc_mt_patch', 'r14sma_sm_patch').replace('sxm_walk', 'sx_walk').replace('R12MDC_MTD', 'R14SMA_SMD'),
    """template <int SCH>
""",
    _CU_sxmk.replace('[&](int s, size_t d) {', """0xFFFFFFFFu;
  if constexpr ((SCH & S_LFIRST) && !(SCH & (S_NOESC | S_ELATE))) my_e = r14sma_sm_lde(esc + (size_t)gw * 32 + lane);""").replace("""xa[KU][MT], xb[KU][MT];
  auto ldw3""", """xa0, xb0, xa1, xb1;
  uint32_t my_e""").replace('w[KU]', 'w0[NL], w1').replace("""
  const __nv_bfloat16* xp1 = x0 + (size_t)min(8 + (lane >> 2), m - 1) * K;""", '').replace('xp0', 'xp').replace(' KU;', ' 2;').replace("""
  constexpr int DEC = (SCH & M_DD0) ? 0 : 1;""", '').replace(', MT = 2, KU = 4', '').replace(' 4', ' 8').replace('= 2,', '= 4,').replace('256) sxmk', '1024) sxk'),
    """#pragma unroll
  for (int l = 0; l < NL; ++l) w0[l] = r14sma_sm_ldw(wq + l * 32);
  if constexpr (SCH & S_X0P) { xa0 = r14sma_sm_ldx(xp); xb0 = r14sma_sm_ldx(xp + 8); }
  if constexpr (SCH & (S_U12P | S_U1P)) w1[2] = r14sma_sm_ldw(wq + sstride + 2 * 32);
  if constexpr (SCH & S_U1P) { w1[0] = r14sma_sm_ldw(wq + sstride); w1[1] = r14sma_sm_ldw(wq + sstride + 32); }
  if constexpr (SCH & S_X1P) { xa1 = r14sma_sm_ldx(xp + 64); xb1 = r14sma_sm_ldx(xp + 72); }
  if constexpr (!(SCH & (S_LFIRST | S_NOESC | S_ELATE))) my_e = r14sma_sm_lde(esc + (size_t)gw * 32 + lane);
  if constexpr (SCH & S_OP) r14sma_sm_order_point(m, outp);
  uint32_t d = 0;
  if constexpr (SCH & S_DEPW) d |= (uint32_t)(w0[0].x ^ w0[1].x ^ w0[2].x);
  if constexpr ((SCH & S_DEPX) && (SCH & S_X0P)) d |= xa0.x ^ xb0.x;
  if constexpr ((SCH & S_DEPE) && !(SCH & (S_NOESC | S_ELATE))) d |= my_e;
  if constexpr ((SCH & S_DEPU12) && (SCH & (S_U12P | S_U1P))) d |= (uint32_t)w1[2].x;
  if constexpr ((SCH & S_DEPX1) && (SCH & S_X1P)) d |= xa1.x ^ xb1.x;
  if constexpr ((SCH & S_DEPU1) && (SCH & S_U1P)) d |= (uint32_t)(w1[0].x ^ w1[1].x ^ w1[2].x);
  const size_t dep = (size_t)(d & z);
  if constexpr (!(SCH & S_U1P)) {
    w1[0] = r14sma_sm_ldw(wq + sstride + dep);
    w1[1] = r14sma_sm_ldw(wq + sstride + 32 + dep);
    if constexpr (!(SCH & S_U12P)) w1[2] = r14sma_sm_ldw(wq + sstride + 2 * 32 + dep);
  }
  if constexpr ((SCH & S_X1T2) && !(SCH & S_X1P)) { xa1 = r14sma_sm_ldx(xp + 64 + dep); xb1 = r14sma_sm_ldx(xp + 72 + dep); }
  if constexpr ((SCH & S_ELATE) && !(SCH & S_NOESC)) my_e = r14sma_sm_lde(esc + (size_t)gw * 32 + lane + dep);
  if constexpr (SCH & S_OP2) r14sma_sm_order_point(m, outp);
  uint32_t nxt = 0xFFFFFFFFu;
  int ep = 0;
  if constexpr (SCH & S_SHFLP) nxt = __shfl_sync(0xffffffffu, my_e, 0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  {
    if constexpr (!(SCH & S_X0P)) { xa0 = r14sma_sm_ldx(xp); xb0 = r14sma_sm_ldx(xp + 8); }
    const uint32_t b[8] = {xa0.x, xa0.y, xa0.z, xa0.w, xb0.x, xb0.y, xb0.z, xb0.w};
    uint32_t A[16];
    r14sma_sm_decode<1, 0>(w0, A, T0, T1, 0u, 0u);
    if constexpr (!(SCH & S_SHFLP)) nxt = __shfl_sync(0xffffffffu, my_e, 0);
    sx_walk(A, 0u, nxt, ep, my_e, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) r14sma_sm_mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
  }
  {
    if constexpr (!(SCH & (S_X1P | S_X1T2))) { xa1 = r14sma_sm_ldx(xp + 64); xb1 = r14sma_sm_ldx(xp + 72); }
    const uint32_t b[8] = {xa1.x, xa1.y, xa1.z, xa1.w, xb1.x, xb1.y, xb1.z, xb1.w};
    uint32_t A[16];
    uint32_t T0b = T0;
    if constexpr (SCH & S_MMA0) T0b ^= __float_as_uint(acc[3]) & z;
    r14sma_sm_decode<1, 0>(w1, A, T0b, T1, 0u, 0u);
    sx_walk(A, 1u, nxt, ep, my_e, lane);
#pragma unroll
    for (int q = 0; q < 4; ++q) r14sma_sm_mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
  }
  const int row0 = blockIdx.x * (WR * 16);
  constexpr int NI = WR * 32;
  float4* part = reinterpret_cast<float4*>(smem);
  part[(size_t)warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  r14sma_sm_reduce(part, NI, WK, NI, tid, nt, [&](int idx, float4 v) {
    const int ln = idx & 31, tile = idx >> 5;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) r14sma_sm_store(out + (size_t)tok * N + row, vv[c]);
    }
  });
}

template <int SCH>
""",
    _CU_sxm_launch.replace(""";
}
}""", """;
}""").replace(""",
                                           (""", """,
                                        (""").replace("""
                                           """, """
                                        """).replace('256, 256, 8 * 2', '128, 1024, 32').replace('sxmk', 'sxk').replace(' 16', ' 8').replace('sxm_launch', 'sx_launch'),
    """#if defined(R14SMA_NO_TWIN) && R14SMA_NO_TWIN
#define R14SMA_TW(e) 995
#else
#define R14SMA_TW(e) (e)
#endif
#define R14SMA_SM(F, MT, ST, NTMAX, CM, WR, WK, KU, OPT) \\
  sm::r14sma_sm_launch_t<F, MT, 1, ST, 0, 0, NTMAX, CM, 8192, 1024, WR, WK, KU, 1, OPT>( \\
      wp, ex, eo, es, m, 8192, 1024, WR, WK, KU, 1, t01, 0, st, 0)
int twin(const uint8_t* W, const void* x, void* out, const long long* q, cudaStream_t s) {
  const int m = (int)q[0];
  const bool c12 = q[1] != 0;
  const long long t01 = q[3];
  const int64_t wp = (int64_t)W, ex = (int64_t)x, eo = (int64_t)out, es = (int64_t)(W + q[2]), st = (int64_t)s;
  return c12 ? R14SMA_SM(1, 1, 2, 1024, 0, 4, 8, 2, 7) : R14SMA_TW(R14SMA_SM(0, 1, 2, 1024, 0, 4, 8, 2, 7));
}
#undef R14SMA_SM
#undef R14SMA_TW
int dispatch(int64_t variant, const uint8_t* Wb, long long wbytes, const void* x, void* out, int m, const long long* q,
             bool fb, cudaStream_t s) {
  if (variant == 1 || fb) return twin(Wb, x, out, q, s);

  switch ((int)variant) {
    case 213: return om::launch<2, 16, 2, 2, 1, 2>(Wb, wbytes, x, out, m, q + 1, s);
    case 235: return omx::launch_g<2, 16, 2, 1, 1, 2, 15>(Wb, wbytes, x, out, m, q + 1, s);
    case 236: return omx::launch_g<2, 16, 2, 2, 1, 2, 32>(Wb, wbytes, x, out, m, q + 1, s);
    case 237: return omx::launch_g<2, 16, 2, 2, 1, 2, 96>(Wb, wbytes, x, out, m, q + 1, s);
    case 238: return omx::launch_g<2, 16, 2, 1, 1, 2, 47>(Wb, wbytes, x, out, m, q + 1, s);
    case 239: return omx::launch_g<4, 4, 1, 2, 1, 1, 32>(Wb, wbytes, x, out, m, q + 1, s);
    case 240: return omx::launch_g<4, 8, 4, 4, 1, 1, 32>(Wb, wbytes, x, out, m, q + 1, s);
    case 241: return omx::launch_g<4, 4, 1, 2, 1, 1, 128>(Wb, wbytes, x, out, m, q + 1, s);
    case 242: return omx::launch_g<4, 4, 1, 2, 1, 1, 384>(Wb, wbytes, x, out, m, q + 1, s);
    case 243: return omx::launch_g<4, 8, 4, 4, 1, 1, 128>(Wb, wbytes, x, out, m, q + 1, s);
    case 244: return omx::launch_g<4, 8, 4, 4, 1, 1, 384>(Wb, wbytes, x, out, m, q + 1, s);
    default: return 990;
  }
}
}

""",
    _CU_r12mdc_run.replace('2mdc', '4sma').replace('" rc', '" m ", m, " rc').replace("""q,
                                  at::cuda::getCurrentCUDAStream()""", 'm, q, fb, s').replace('reinterpret_cast<const uint8_t*>(W.data_ptr())', 'Wb, wbytes').replace(""");
  const""", """);
    TORCH_CHECK(variant < 300 || q[2] + 4096LL * 128 <= wbytes, "r14sma_run: short escape lists");
  } else {
    TORCH_CHECK(p.size() >= 3, "r14sma_run: om params");
  }
  const""").replace("""W.numel() * W.element_size(),
                """, 'wbytes, ').replace(' 909))', '= 300) {').replace('!= 30 && (variant < 901', '== 1 || fb').replace('i]', """i + sh];
  const uint8_t* Wb = reinterpret_cast<const uint8_t*>(W.data_ptr());
  const long long wbytes = (long long)W.numel() * (long long)W.element_size()""").replace('; i <', '; i + sh <').replace('(0);', """() >= 1 && p[0] < 0;
  const size_t sh = fb ? 1 : 0;""").replace('(long long)x', """m;
  const bool fb = variant >= 200 && variant < 300 && p""").replace(""";
  long""", """;
  const int m = (int)x.size(0);
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  long"""),
])
_R14SMA_HOST = ""
def R14KXL_PACK(w, layer, n, variant):
    if int(variant) != 615:
        raise ValueError("r14kxl: unsupported variant")
    return R10QK3_PACK(w, layer, n, 155)
_R14KXL_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <vector>
namespace r14kxl {
namespace kq {
#define R11QKA_D __device__ __forceinline__
constexpr int OPT_FULLU = 32768;
constexpr int OPT_KXL = 524288;
""",
    _CU_OPT_XU,
    """constexpr int OPT_EARLYW = 2048;
R11QKA_D int4 ldw(const int4* p) {
int4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
R11QKA_D uint4 ldx(const void* p) {
uint4 v;
asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
R11QKA_D uint32_t lde(const uint32_t* p) {
uint32_t v;
asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
return v;
}
R11QKA_D uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
return d;
}
R11QKA_D void mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
R11QKA_D void dec_old(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
const uint32_t cm = C & 0x77777777u;
const uint32_t hlo = prmt(T0, T1, cm);
const uint32_t hhi = prmt(T0, T1, cm >> 16);
a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}
R11QKA_D void dec_diet(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
uint32_t rotated;
asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
const uint32_t low_high = (C & 0x87878787u) + T0;
const uint32_t high_high = (rotated & 0x87878787u) + T0;
a[0] = prmt(L0, low_high, 0x5140u);
a[1] = prmt(L0, low_high, 0x7362u);
a[2] = prmt(L1, high_high, 0x5140u);
a[3] = prmt(L1, high_high, 0x7362u);
}
R11QKA_D void dec_dc5(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
uint32_t hi;
asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(hi) : "r"(C));
a[0] = prmt(L0, C, 0x5140u);
a[1] = prmt(L0, C, 0x7362u);
a[2] = prmt(L1, hi, 0x5140u);
a[3] = prmt(L1, hi, 0x7362u);
#pragma unroll
for (int q = 0; q < 4; ++q) a[q] = (a[q] & 0x87ff87ffu) + T0;
}
template <int DEC>
R11QKA_D void dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
if constexpr (DEC == 0) dec_old(L0, L1, C, T0, T1, a);
else if constexpr (DEC == 2) dec_diet(L0, L1, C, T0, a);
else dec_dc5(L0, L1, C, T0, a);
}
""",
    _CU_never,
    """template <int OPT>
R11QKA_D void order_point(int m, void* p) {
if constexpr (!(OPT & OPT_NOORD)) {
uint32_t t;
asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) never(p);
}
}
R11QKA_D uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
R11QKA_D void cp_async16(uint32_t dst, const void* src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
""",
    _CU_cp_commit_2,
    """template <int N>
""",
    _CU_cp_wait,
    """R11QKA_D uint4 lds16(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
return v;
}
R11QKA_D uint32_t cta_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
R11QKA_D uint32_t mapa(uint32_t a, uint32_t rank) {
uint32_t d;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
return d;
}
R11QKA_D void mbar_init(uint32_t bar, uint32_t count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
R11QKA_D void mbar_expect(uint32_t bar, uint32_t tx) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx) : "memory");
}
""",
    _CU_fence_init,
    """R11QKA_D void cl_wait() { asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); }
R11QKA_D void st_async4(uint32_t ra, float4 v, uint32_t rbar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
R11QKA_D bool mbar_try(uint32_t bar) {
uint32_t ok;
asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\\n"
" selp.u32 %0, 1, 0, p;\\n}" : "=r"(ok) : "r"(bar) : "memory");
return ok != 0;
}
R11QKA_D uint64_t gtime() {
uint64_t t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
return t;
}
R11QKA_D void wait_bar(uint32_t bar) {
if (mbar_try(bar)) return;
const uint64_t t0 = gtime();
while (!mbar_try(bar))
if (gtime() - t0 > 20000000ull) __trap();
}
R11QKA_D void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
R11QKA_D void store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
""",
    _CU_Fmt,
    """template <> struct Fmt<1> { static constexpr int NL = 3; };
template <int FMT, int DEC>
R11QKA_D void decode(const int4 (&w)[Fmt<FMT>::NL], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
if constexpr (FMT == 0) {
#pragma unroll
for (int l = 0; l < 4; ++l) {
A[4 * l + 0] = (uint32_t)w[l].x;
A[4 * l + 1] = (uint32_t)w[l].y;
A[4 * l + 2] = (uint32_t)w[l].z;
A[4 * l + 3] = (uint32_t)w[l].w;
}
} else {
dec<DEC>(w[0].x, w[0].y, w[2].x, T0, T1, A + 0);
dec<DEC>(w[0].z, w[0].w, w[2].y, T0, T1, A + 4);
dec<DEC>(w[1].x, w[1].y, w[2].z, T0, T1, A + 8);
dec<DEC>(w[1].z, w[1].w, w[2].w, T0, T1, A + 12);
}
}
template <int NR>
R11QKA_D void patch(uint32_t (&A)[NR], uint32_t e) {
const uint32_t reg = (e >> 8) & 31u;
const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
for (int r = 0; r < NR; ++r)
if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
R11QKA_D void reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
for (int idx = tid; idx < NI; idx += nt) {
float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
for (int p = 0; p < P; ++p) add4(v, src[(size_t)p * PSTR + idx]);
emit(idx, v);
}
}
template <int FMT, int MT, int RT, int ST, int RED, int NTMAX, int MINB, int CM, int CN, int CK, int CWR, int CWK, int CKU,
int CS, int XM, int DEC, int OPT>
__global__ void __launch_bounds__(NTMAX, (MINB > 0 ? MINB : 1)) k2(
const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
const uint32_t* __restrict__ esc, int m_arg, int N_arg, int K_arg, int WR_arg, int WK_arg, int KU_arg, uint32_t T0,
uint32_t T1) {
const int m = CM ? CM : m_arg;
const int N = CN ? CN : N_arg, K = CK ? CK : K_arg;
const int WR = CWR ? CWR : WR_arg, WK = CWK ? CWK : WK_arg, KU = CKU ? CKU : KU_arg;
constexpr int NL = Fmt<FMT>::NL, MTT = MT;
constexpr bool C12 = FMT == 1;
constexpr bool PUSH = RED >= 2 && RED <= 6;
static_assert(RED == 2 || RED == 3 || RED == 5 || RED == 6, "k2 end games: 2, 3, 5, 6");
static_assert(XM == 0 || XM == 1 || XM == 7, "k2 x modes: 0, 1, 7");
static_assert(XM != 1 || RED >= 5, "k2 XM 1: ring after the RED 5 / 6 receive area");
constexpr bool EARLYW = (OPT & OPT_EARLYW) && PUSH;
constexpr bool XL = XM == 0 && (OPT & OPT_KXL) != 0;
__nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
extern __shared__ __align__(16) unsigned char smem[];
__shared__ __align__(8) uint64_t s_bar;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int nt = CWR ? CWR * CWK * 32 : blockDim.x;
const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
const int S = CS ? CS : gridDim.y;
const int GX = CN ? CN / (WR * RT * 16) : gridDim.x;
const int G = GX * S * NW;
const int gw = (blockIdx.y * GX + blockIdx.x) * NW + warp;
const int rt0 = (blockIdx.x * WR + wr) * RT;
const int c0 = (blockIdx.y * WK + wk) * KU;
const int TV = min(4 * MTT, (m + 1) >> 1);
const uint32_t bar = smem_u32(&s_bar);
(void)rt0;
uint32_t rank = 0;
if constexpr (PUSH) {
rank = cta_rank();
if constexpr (RED == 3) {
if (rank == 0) {
const uint32_t parts = (uint32_t)((S - 1) * WR);
if (tid == 0) { mbar_init(bar, 1); fence_init(); }
__syncthreads();
if (tid == 0) { mbar_expect(bar, parts * RT * TV * 128u); fence_init(); }
}
} else {
if constexpr (RED >= 5) {
if (tid == 0) mbar_init(bar, 1);
__syncthreads();
}
if ((RED >= 5 || rank == 0) && tid == 0) {
const uint32_t parts = (uint32_t)((S - 1) * NW);
if constexpr (RED < 5) mbar_init(bar, 1);
if constexpr (RED == 6) {
mbar_expect(bar, (S - 1) * WR * RT * MTT * 512u / S);
} else if constexpr (RED >= 5) {
mbar_expect(bar, (S - 1) * NW * RT * MTT * 512u / S);
} else mbar_expect(bar, parts * RT * TV * 128u);
fence_init();
}
}
cl_arrive();
}
uint32_t my_e = 0xFFFFFFFFu;
if constexpr (C12) my_e = lde(esc + (size_t)gw * 32 + lane);
const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
const size_t sstride = (size_t)G * (RT * NL * 32);
const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
int4 w[ST][RT][NL];
uint4 xv[ST][MT][2];
const int XOFF1 = RED == 6 ? (1 + WK) * WR * RT * MT * 512 : NW * RT * MT * 512;
const uint32_t xsw = smem_u32(smem) + (uint32_t)(XOFF1 + warp * (ST * MT * 1024));
const int XR = min(m, MT * 8);
const __nv_bfloat16* xg = x + (size_t)c0 * 64;
auto loadx = [&](int slot, int s) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
xv[slot][n][0] = ldx(xp);
xv[slot][n][1] = ldx(xp + 8);
}
};
auto load = [&](int slot, int s) {
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int l = 0; l < NL; ++l) w[slot][j][l] = ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
if constexpr (XM == 1) {
const uint32_t d0 = xsw + (uint32_t)(slot * (MT * 1024));
for (int c = lane; c < XR * 8; c += 32) {
const int r = c >> 3, q = c & 7;
cp_async16(d0 + (uint32_t)(r * 128 + ((q ^ (r & 7)) << 4)), xg + (size_t)r * K + s * 64 + q * 8);
}
cp_commit();
}
if constexpr (XM == 0 && !XL) loadx(slot, s);
};
#pragma unroll
for (int s = 0; s < ST; ++s) {
load(s, s);
if constexpr (XL) loadx(s, s);
}
order_point<OPT>(m, outp);
float acc[RT][MT][4];
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int n = 0; n < MT; ++n)
#pragma unroll
for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;
uint32_t nxt = 0xFFFFFFFFu;
int ep = 0;
if constexpr (C12) nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll (((OPT & OPT_FULLU) && CKU) ? CKU : 1)
for (int i = 0; i < KU; i += ST) {
#pragma unroll
for (int s = 0; s < ST; ++s) {
const int si = i + s;
if (ST == 3 && si >= KU) break;
uint32_t b[MT][8];
if constexpr (XM == 7) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
const uint4 z0 = ldx(xp), z1 = ldx(xp + 8);
""",
    _CU_b_6,
    """order_point<OPT>(m, outp);
}
uint32_t A[RT][16];
#pragma unroll
for (int j = 0; j < RT; ++j) decode<FMT, DEC>(w[s][j], A[j], T0, T1);
if constexpr (XM == 0) {
#pragma unroll
for (int n = 0; n < MT; ++n) {
b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
}
}
if constexpr (XM == 1) {
cp_wait<ST - 1>();
__syncwarp();
const uint32_t xb = xsw + (uint32_t)(s * (MT * 1024));
#pragma unroll
for (int n = 0; n < MT; ++n) {
const int r = min(n * 8 + (lane >> 2), m - 1), q0 = 2 * (lane & 3);
const uint32_t ra = xb + (uint32_t)(r * 128);
const uint4 z0 = lds16(ra + (uint32_t)((q0 ^ (r & 7)) << 4)), z1 = lds16(ra + (uint32_t)(((q0 + 1) ^ (r & 7)) << 4));
""",
    _CU_b_6,
    """__syncwarp();
}
if (si + ST < KU) load(s, si + ST);
else if constexpr (XM == 1) cp_commit();
order_point<OPT>(m, outp);
if constexpr (EARLYW) {
if (si == 0) cl_wait();
}
if constexpr (C12) {
#pragma unroll
for (int j = 0; j < RT; ++j) {
const uint32_t useq = (uint32_t)(si * RT + j);
if ((nxt >> 18) == useq) {
do {
if (lane == (int)((nxt >> 13) & 31u)) patch<16>(A[j], nxt);
++ep;
nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
} while ((nxt >> 18) == useq);
}
}
}
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int n = 0; n < MT; ++n)
#pragma unroll
for (int q = 0; q < 4; ++q) mma(acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
if constexpr (XL) {
if (si + ST < KU) loadx(s, si + ST);
}
}
}
const float (&r)[RT][MT][4] = acc;
const int RB = WR * RT * 16;
const int row0 = blockIdx.x * RB;
auto emit_full = [&](int idx, float4 v) {
const int ln = idx & 31, rest = idx >> 5, n = rest % MTT, tile = rest / MTT;
const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
""",
    _CU_store,
    """auto emit_compact = [&](int idx, float4 v) {
const int g = idx & 7, rest = idx >> 3, t = rest % TV, tile = rest / TV;
const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int c = 0; c < 4; ++c) {
const int tok = 2 * t + (c & 1);
const int row = row0 + tile * 16 + g + 8 * (c >> 1);
""",
    _CU_store,
    """if constexpr (RED == 6) {
const int NI = WR * RT * MTT * 32;
const int OWN = NI / S;
float4* recv = reinterpret_cast<float4*>(smem);
float4* part = recv + (size_t)S * OWN;
#pragma unroll
for (int j = 0; j < RT; j++)
#pragma unroll
for (int n = 0; n < MT; n++) {
const int gi = ((wr * RT + j) * MTT + n) * 32 + lane;
part[(size_t)wk * NI + gi] = make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
}
__syncthreads();
if constexpr (!EARLYW) cl_wait();
for (int idx = tid; idx < NI; idx += nt) {
float4 v = part[idx];
for (int w2 = 1; w2 < WK; ++w2) add4(v, part[(size_t)w2 * NI + idx]);
const int dst_rank = idx / OWN, li = idx % OWN;
float4* dst = recv + (size_t)rank * OWN + li;
""",
    _CU_st_async4,
    """__syncthreads();
wait_bar(bar);
for (int idx = tid; idx < OWN; idx += nt) {
float4 v = recv[idx];
for (int r2 = 1; r2 < S; ++r2) add4(v, recv[(size_t)r2 * OWN + idx]);
emit_full(rank * OWN + idx, v);
}
} else if constexpr (RED >= 5) {
const int NI = WR * RT * MTT * 32;
const int OWN = NI / S;
float4* recv = reinterpret_cast<float4*>(smem);
auto emit_owned = [&](int idx, float4 v) { emit_full(rank * OWN + idx, v); };
if constexpr (!EARLYW) cl_wait();
#pragma unroll
for (int j = 0; j < RT; j++)
#pragma unroll
for (int n = 0; n < MT; n++) {
const int global_idx = ((wr * RT + j) * MTT + n) * 32 + lane;
const int dst_rank = global_idx / OWN, idx = global_idx % OWN;
float4* dst = recv + (rank * WK + wk) * OWN + idx;
""",
    _CU_make_float4,
    _CU_st_async4,
    """__syncthreads();
wait_bar(bar);
reduce(recv, OWN, S * WK, OWN, tid, nt, emit_owned);
} else {
const int NIc = WR * RT * TV * 8;
const int t = lane & 3, g = lane >> 2;
float4* recv = reinterpret_cast<float4*>(smem);
if constexpr (RED == 2) {
if constexpr (!EARLYW) cl_wait();
if (t < TV) {
const uint32_t rbar = mapa(bar, 0);
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int n = 0; n < MT; ++n) {
const int tn = n * 4 + t;
if (tn < TV) {
const int idx = ((wr * RT + j) * TV + tn) * 8 + g;
float4* dst = recv + (size_t)(rank * WK + wk) * NIc + idx;
""",
    _CU_make_float4,
    """if (rank == 0) *dst = v;
else st_async4(mapa(smem_u32(dst), 0), v, rbar);
}
}
}
if (rank != 0) return;
__syncthreads();
wait_bar(bar);
reduce(recv, NIc, S * WK, NIc, tid, nt, emit_compact);
} else {
float4* part = recv + (size_t)S * NIc;
if (t < TV) {
#pragma unroll
for (int j = 0; j < RT; ++j)
#pragma unroll
for (int n = 0; n < MT; ++n)
if (n * 4 + t < TV)
part[(size_t)wk * NIc + ((wr * RT + j) * TV + n * 4 + t) * 8 + g] =
make_float4(r[j][n][0], r[j][n][1], r[j][n][2], r[j][n][3]);
}
__syncthreads();
if constexpr (!EARLYW) cl_wait();
const uint32_t rbar = mapa(bar, 0);
reduce(part, NIc, WK, NIc, tid, nt, [&](int idx, float4 v) {
float4* dst = recv + (size_t)rank * NIc + idx;
if (rank == 0) *dst = v;
else st_async4(mapa(smem_u32(dst), 0), v, rbar);
});
if (rank != 0) return;
__syncthreads();
wait_bar(bar);
reduce(recv, NIc, S, NIc, tid, nt, emit_compact);
}
}
}
static int smem_optin() {
static int v = -1;
if (v < 0) {
int dev = 0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
}
return v;
}
struct Info {
int regs, local, static_smem, dyn_smem, clusters, ctas_per_sm, threads, grid;
};
template <class Kern>
static int launch_common(Kern kern, bool k2style, int FMT_, int MT, int RT, int ST, int RED, int NTMAX, int CM, int CN,
int CK, int WR, int WK, int KU, int S, const int4* wp, const __nv_bfloat16* x, void* out,
const uint32_t* esc, int m, int N, int K, uint32_t T0, uint32_t T1, int pol,
cudaStream_t stream, int& max_dyn, Info* info, bool xs = false, bool pred = false,
bool xs2 = false) {
(void)FMT_;
if ((CM && m != CM) || (CN && N != CN) || (CK && K != CK)) return -12;
const int NW = WR * WK, nt = NW * 32, RB = WR * RT * 16;
if (WR < 1 || WK < 1 || nt > NTMAX) return -1;
if (N % RB) return -2;
if ((int64_t)S * WK * KU * 64 != K) return -3;
if ((ST != 3 && KU % ST) || KU < ST) return -4;
if (m < 1 || m > MT * 8) return -5;
if (S < 1 || S > 16 || ((S == 1) != (RED == 0))) return -9;
if (k2style && RED >= 5 && (WR * RT * MT * 32) % S) return -14;
const int TV = std::min(4 * MT, (m + 1) / 2);
size_t sm = 0;
if (RED == 0) sm = (size_t)NW * RT * TV * 128;
else if (RED == 5) sm = k2style ? (size_t)NW * RT * MT * 512 : (size_t)NW * RT * TV * 128;
else if (RED == 6) sm = (size_t)(1 + WK) * WR * RT * MT * 512;
else if (RED == 2) sm = (size_t)(S + (pred ? 1 : 0)) * NW * RT * TV * 128;
else sm = (size_t)(S + WK) * WR * RT * TV * 128;
if (xs) sm = (size_t)(RED == 0 ? 1 : S) * NW * RT * MT * 512 + (size_t)NW * ST * MT * 1024;
if (xs2) sm += (size_t)NW * ST * MT * 1024;
if (max_dyn < 0) {
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa, kern);
max_dyn = smem_optin() - (int)fa.sharedSizeBytes;
cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_dyn);
cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}
if ((int64_t)sm > max_dyn) return -6;
cudaLaunchConfig_t lc = {};
cudaLaunchAttribute at[2];
lc.gridDim = dim3(N / RB, S, 1);
lc.blockDim = dim3(nt, 1, 1);
lc.dynamicSmemBytes = sm;
lc.stream = stream;
lc.attrs = at;
lc.numAttrs = 0;
if (S > 1) {
at[0].id = cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x = 1;
at[0].val.clusterDim.y = S;
at[0].val.clusterDim.z = 1;
lc.numAttrs = 1;
if (pol >= 0) {
at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
at[1].val.clusterSchedulingPolicyPreference = static_cast<cudaClusterSchedulingPolicy>(pol);
lc.numAttrs = 2;
}
}
if (info) {
cudaFuncAttributes fa;
if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
info->regs = fa.numRegs;
info->local = (int)fa.localSizeBytes;
info->static_smem = (int)fa.sharedSizeBytes;
info->dyn_smem = (int)sm;
int v = 0;
info->clusters = S > 1 ? (cudaOccupancyMaxActiveClusters(&v, kern, &lc) == cudaSuccess ? v : -11) : 0;
cudaGetLastError();
v = 0;
info->ctas_per_sm = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, nt, sm) == cudaSuccess ? v : -11;
cudaGetLastError();
info->threads = nt;
info->grid = (N / RB) * S;
return 0;
}
cudaLaunchKernelEx(&lc, kern, wp, x, out, esc, m, N, K, WR, WK, KU, T0, T1);
return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
template <int FMT, int MT, int RT, int ST, int RED, int NTMAX, int MINB, int CM, int CN, int CK, int CWR, int CWK,
int CKU, int CS, int XM, int DEC, int OPT>
static int launch_k2(const int4* wp, const __nv_bfloat16* x, void* out, const uint32_t* esc, int m, int N, int K,
uint32_t T0, uint32_t T1, int pol, cudaStream_t stream, Info* info) {
static int max_dyn = -1;
auto kern = k2<FMT, MT, RT, ST, RED, NTMAX, MINB, CM, CN, CK, CWR, CWK, CKU, CS, XM, DEC, OPT>;
return launch_common(kern, true, FMT, MT, RT, ST, RED, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, wp, x, out, esc, m, N, K,
T0, T1, pol, stream, max_dyn, info, false, false, XM == 1);
}
static int dispatch(int v, int fmt, const int4* wp, const __nv_bfloat16* xp, void* op,
const uint32_t* ep, int m, int N, int K, uint32_t T0, uint32_t T1,
cudaStream_t st, Info* info) {
if (v != 615 || fmt != 1) return -99;
const int pol = 0;
return launch_k2<1, 2, 1, 2, 5, 128, 5, 16, 2304, 8192, 1, 4, 8, 4, 0, 2, OPT_KXL>(wp, xp, op, ep, m, N, K, T0, T1, pol, st, info);
}
}
}
void r14kxl_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
TORCH_CHECK(W.is_cuda() && W.scalar_type() == torch::kUInt8 && W.is_contiguous(), "r11qka: W must be cuda uint8");
TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "r11qka: x");
if (variant < 1000) {
TORCH_CHECK(p.size() >= 4, "r11qka: params");
const bool query = variant < 0;
const int v = query ? (int)(-1 - variant) : (int)variant;
const int fmt = (int)p[0];
TORCH_CHECK(fmt == 1, "r11qka: 12-bit packs only");
TORCH_CHECK((int)p[3] == 1, "r11qka: pack kind");
const int m = (int)x.size(0), K = (int)x.size(1);
int N = 2304;
if (!query) {
TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous() && out.dim() == 2 &&
out.size(0) == m, "r11qka: out");
N = (int)out.size(1);
} else {
TORCH_CHECK(out.device().is_cpu() && out.scalar_type() == torch::kInt64 && out.numel() >= 8, "r11qka: query out");
}
TORCH_CHECK(N == 2304 && K == 8192, "r11qka: qkv_gate only (N 2304, K 8192)");
const int64_t esc_off = p[1];
const int64_t units = (int64_t)(N / 16) * (K / 64);
const int64_t wbytes = units * 1536;
TORCH_CHECK(esc_off == wbytes && W.numel() >= wbytes + units / 8 * 32 * 4, "r11qka: W size / offset");
TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "r11qka: x alignment");
const uint8_t* base = W.data_ptr<uint8_t>();
const int4* wp = reinterpret_cast<const int4*>(base);
const uint32_t* ep = reinterpret_cast<const uint32_t*>(base + esc_off);
const uint64_t t01 = (uint64_t)p[2];
const uint32_t T0 = (uint32_t)(t01 & 0xffffffffu), T1 = (uint32_t)(t01 >> 32);
cudaStream_t st = at::cuda::getCurrentCUDAStream();
r14kxl::kq::Info info{};
const int rc = r14kxl::kq::dispatch(v, fmt, wp, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
query ? nullptr : out.data_ptr(), ep, m, N, K, T0, T1, st,
query ? &info : nullptr);
TORCH_CHECK(rc == 0, "r11qka: variant ", v, " m ", m, " rc ", rc);
if (query) {
int64_t* o = out.data_ptr<int64_t>();
o[0] = info.regs; o[1] = info.local; o[2] = info.static_smem; o[3] = info.dyn_smem;
o[4] = info.clusters; o[5] = info.ctas_per_sm; o[6] = info.threads; o[7] = info.grid;
}
return;
}
TORCH_CHECK(false, "r14kxl: unsupported variant");
}
""",
])
_R14KXL_HOST = ""
# ---- lane u30m2 (core sha256 57d0175ce582f9fd, probe sha256 a24c31781d266f34)


# ---- lane u30so (core sha256 9a60858c12a91a80, probe sha256 8b53870878d74398)


# ---- lane u30qk (core sha256 3e3b88ea7977f3ec, probe sha256 c5654800b7f3de46)

U30QK_VARIANTS = {4308: "EG2 d8", 4306: "EG2 d6", 4015: "EG0 d8 FD6", 4003: "EG0 d6 FD3", 4405: "EG0 d5 FD4",
                  4506: "EG0 d6 FD5", 4204: "EG0 d4 FD2"}  # 44xx..42xx: HARVEST H2 (judge probe 61c5c1c3)

def _u30qk_image(W):
    """BF16 [2304, 8192] -> okcm9 smem image [16 tiles][128 k-blocks][144 rows][64 k], 128B swizzle applied per row."""
    N, K = W.shape
    v = W.contiguous().view(N // 144, 144, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    row = torch.arange(144, device=W.device)
    idx = torch.arange(8, device=W.device)[None, :] ^ (row[:, None] % 8)
    return v[:, :, row[:, None], idx, :].contiguous().view(-1)

def U30QK_PACK(w, layer, n, variant):
    if layer != "qkv_gate" or n != 2304 or variant not in U30QK_VARIANTS:
        raise ValueError("u30qk: qkv_gate (2304 x 8192) only, known variants only")
    W = w["qkv_gate"].contiguous()
    if tuple(W.shape) != (2304, 8192) or W.dtype != torch.bfloat16 or not W.is_cuda:
        raise ValueError("u30qk: qkv_gate weight must be cuda bf16 [2304, 8192]")
    img = _u30qk_image(W)
    img_b = img.numel() * 2                                  # 37,748,736 B
    ws_off = (img_b + 1023) // 1024 * 1024
    fl_off = ws_off + 64 * 2 * 9 * 128 * 16                  # ws: [pairs][2 halves][9][128] float4 FP32 partials
    buf = torch.zeros(fl_off + 128 * 4, dtype=torch.uint8, device=W.device)   # flags [pairs][2] int32, zero at rest
    buf[:img_b].copy_(img.view(torch.uint8))
    stages = 8
    smem = stages * (8192 + 144 * 128) + 18432 + (2 * stages + 3) * 8
    return buf, [stages, smem, ws_off, fl_off]
_U30QK_SRC = "".join([
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace u30qk {
""",
    _CU___CUDA_ARCH__,
    """#define U30QK_NO_SM90A 1
#else
#define U30QK_NO_SM90A 0
#endif

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_arrive_if,
    _CU_mbar_wait_9,
    _CU_mbar_wait_cl_2,
    _CU_pol_last,
    """template <int DST>
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  if constexpr (DST == 1)
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
template <int DST>
__device__ __forceinline__ void tma2d(uint32_t dst, const void* tmap, int c0, int c1, uint32_t bar, uint64_t pol) {
  if constexpr (DST == 1)
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3}], [%4], %5;" :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
  else
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%2, %3}], [%4], %5;" :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void wg_fence() {
#if !U30QK_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !U30QK_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !U30QK_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_desc_sw128,
    _CU_gtime_2,
    """__device__ __forceinline__ uint64_t clk64() { uint64_t c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c)); return c; }
__device__ __forceinline__ uint32_t smid_u32() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait;" ::: "memory"); }
""",
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_st_gl_f4_2.replace("""; return v;
}
""", """; return v;
}
__device__ __forceinline__ void red_add_gpu(uint32_t* p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_relaxed_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t elect_one() {
  uint32_t pred = 0;
  asm volatile("{\\n.reg .pred P;\\n.reg .b32 R;\\nelect.sync R|P, 0xffffffff;\\nselp.u32 %0, 1, 0, P;\\n}\\n" : "=r"(pred));
  return pred;
}
""").replace('global.b32 ', 'global.u32 ').replace('unsigned', 'uint32_t').replace('ld_acq', 'ld_acq_u32').replace(' float4*', ' void*').replace('ld_cg_f4', 'ld_cg_v4').replace('st_gl_f4', 'st_gl_v4f'),
    _CU_named_sync_2,
    _CU_fence_reg,
    _CU_pack_bf16,
    """__device__ __forceinline__ void stm_n(uint32_t addr, uint32_t a, uint32_t b) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1,%2};" :: "r"(addr), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void tstore(const void* tm, uint32_t src, int c, int r) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1,%2}], [%3];"
               :: "l"(tm), "r"(c), "r"(r), "r"(src) : "memory");
}

""",
    _CU_wgmma_3,
    _wgmma_specs('wgmma', 'U30QK_NO_SM90A', (72,)),
    """
struct Args {
  const uint8_t* Wp;
  void* out;
  void* out2;
  float4* ws;
  uint32_t* flags;
  unsigned long long* dbg;
  const __nv_bfloat16* x;
  int m, N, KB, stages, TS, S, ord, px, mode;
};

template <int NACC, int JO, int NJ>
__device__ __forceinline__ void store_part(float (&acc)[NACC], uint32_t stg, const CUtensorMap* tm, void* outp, int N, int m,
                                           int tokrow0, int colbase, int ci, int lane, int barid) {
  constexpr int NP = NJ / 8;
  const int sr = (ci >> 5) * 16 + (lane & 15);
#pragma unroll
  for (int j = 0; j < NP * 8; j++) {
    const uint32_t dst = stg + (j / 8) * 8192 + sr * 128 + (((j % 8) ^ (sr & 7)) * 16);
    stm_n(dst, pack_bf16(acc[4 * (JO + j)], acc[4 * (JO + j) + 1]), pack_bf16(acc[4 * (JO + j) + 2], acc[4 * (JO + j) + 3]));
  }
  const int row = tokrow0 + (ci >> 5) * 16 + (lane >> 2), col = colbase + (lane & 3) * 2;
  __nv_bfloat16* out = (__nv_bfloat16*)outp;
#pragma unroll
  for (int j = NP * 8; j < NJ; j++) {
    const uint32_t lo = pack_bf16(acc[4 * (JO + j)], acc[4 * (JO + j) + 1]);
    const uint32_t hi = pack_bf16(acc[4 * (JO + j) + 2], acc[4 * (JO + j) + 3]);
    if (row < m) asm volatile("st.global.u32 [%0], %1;" :: "l"(out + (size_t)row * N + col + j * 8), "r"(lo) : "memory");
    if (row + 8 < m) asm volatile("st.global.u32 [%0], %1;" :: "l"(out + (size_t)(row + 8) * N + col + j * 8), "r"(hi) : "memory");
  }
  if constexpr (NP > 0) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_sync(barid, 128);
    if (ci == 0) {
#pragma unroll
      for (int p = 0; p < NP; p++) tstore(tm, stg + p * 8192, colbase + p * 64, tokrow0);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  }
}

template <int NACC, int NV4, int JO>
__device__ __forceinline__ void push_dsmem(const float (&acc)[NACC], uint32_t rrx, uint32_t rbar, int ci) {
#pragma unroll
  for (int i = 0; i < NV4; i++)
    st_async_v4(rrx + (i * 128 + ci) * 16, acc[4 * (JO + i)], acc[4 * (JO + i) + 1], acc[4 * (JO + i) + 2], acc[4 * (JO + i) + 3], rbar);
}
template <int NACC, int NV4, int JO>
__device__ __forceinline__ void add_rx_smem(float (&acc)[NACC], uint32_t rxs, int ci) {
#pragma unroll
  for (int i = 0; i < NV4; i++) {
    const float4 v = ld_sh_v4(rxs + (i * 128 + ci) * 16);
    acc[4 * (JO + i)] += v.x; acc[4 * (JO + i) + 1] += v.y; acc[4 * (JO + i) + 2] += v.z; acc[4 * (JO + i) + 3] += v.w;
  }
}
template <int NACC, int NV4, int JO>
__device__ __forceinline__ void push_l2(const float (&acc)[NACC], float4* dst, int ci) {
#pragma unroll
  for (int i = 0; i < NV4; i++)
    st_gl_v4f(dst + i * 128 + ci, acc[4 * (JO + i)], acc[4 * (JO + i) + 1], acc[4 * (JO + i) + 2], acc[4 * (JO + i) + 3]);
}
template <int NACC, int NV4, int JO>
__device__ __forceinline__ void add_rx_l2(float (&acc)[NACC], const float4* src, int ci) {
#pragma unroll
  for (int i = 0; i < NV4; i++) {
    const float4 v = ld_cg_v4(src + i * 128 + ci);
    acc[4 * (JO + i)] += v.x; acc[4 * (JO + i) + 1] += v.y; acc[4 * (JO + i) + 2] += v.z; acc[4 * (JO + i) + 3] += v.w;
  }
}

template <int NWG, int BN, int DIAG, int END, int DST>
__global__ void __launch_bounds__((NWG + 1) * 128, 1)
kq(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const __grid_constant__ CUtensorMap tmo2,
   const __grid_constant__ CUtensorMap tmxw, const Args a) {
#if U30QK_NO_SM90A
  asm volatile("trap;");
#else
  constexpr int AB = 8192, BB = BN * 128, SB = NWG * AB + BB;
  constexpr int NACC = BN / 2;
  constexpr int NJ = BN / 8;
  constexpr int PAY = (NWG == 2) ? NACC : NACC / 2;
  constexpr int NV4 = PAY / 4;
  constexpr uint32_t RXB = 128u * PAY * 4u;
  static_assert(SB % 1024 == 0, "stage size must keep 1024 B alignment");
  static_assert(END == 0 || NWG == 2 || (NJ % 2 == 0), "NWG 1 split needs an even octet count");
  static_assert(END == 0 || RXB <= 18432, "rx region is 18432 B");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base = smem_u32(smem);
  const uint32_t rxs = base + a.stages * SB;
  const uint32_t bars = rxs + 18432;
  const uint32_t rxbar = bars + 2 * a.stages * 8;
  const int tid = threadIdx.x, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffff, tid >> 7, 0);
  const int b = blockIdx.x;
  int kh, mt, nt;
  if (a.ord == 0) { kh = b % a.S; mt = (b / a.S) % a.TS; nt = b / (a.S * a.TS); }
  else if (a.ord == 1) { mt = b % a.TS; kh = (b / a.TS) % a.S; nt = b / (a.S * a.TS); }
  else if (a.ord == 2) { const int lo = b & 1, r = b >> 1; kh = r % a.S; mt = (r / a.S) % a.TS; nt = (r / (a.S * a.TS)) * 2 + lo; }
  else { mt = b % a.TS; nt = (b / a.TS) % (a.N / BN); kh = b / (a.TS * (a.N / BN)); }
  const int KBc = a.KB / a.S, kb0 = kh * KBc;
  const int tok0 = mt * (NWG * 64), col0 = nt * BN;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)b * 16 : nullptr;
  if (tid == 0) {
    if (dbg) { dbg[0] = gtime(); dbg[1] = smid_u32() | ((unsigned long long)cl_rank() << 16); }
    for (int i = 0; i < a.stages; i++) { mbar_init(bars + i * 8, 1); mbar_init(bars + (a.stages + i) * 8, 4 * NWG); }
    if constexpr (END == 1) { mbar_init(rxbar, 1); mbar_expect_tx(rxbar, RXB); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid == 32) { asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory"); asm volatile("prefetch.tensormap [%0];" :: "l"(&tmxw) : "memory"); }
  __syncthreads();
  if constexpr (END == 1) cl_arrive_relaxed();
  if (wg == 0) {
    if (((DST & 4) == 0 && tid == 0) || ((DST & 4) != 0 && tid < 32)) {
      const uint64_t pol = pol_last();
      int st = 0; uint32_t ph = 0;
      const uint8_t* wsrc = a.Wp + ((size_t)nt * a.KB + kb0) * BB;
      for (int kb = 0; kb < KBc; kb++) {
        mbar_wait(bars + (a.stages + st) * 8, ph ^ 1);
        const uint32_t sd = base + st * SB, fb = bars + st * 8;
        if ((DST & 4) == 0 || elect_one()) {
          if constexpr (DIAG == 2) {
            mbar_arrive(fb);
          } else {
            mbar_expect_tx(fb, SB);
            bulk_g2s<DST & 1>(sd + NWG * AB, wsrc + (size_t)kb * BB, BB, fb, pol);
            if constexpr ((DST & 2) != 0) {
              tma2d<DST & 1>(sd, &tmxw, (kb0 + kb) * 64, tok0, fb, pol);
            } else {
#pragma unroll
              for (int g = 0; g < NWG; g++) tma2d<DST & 1>(sd + g * AB, &tmx, (kb0 + kb) * 64, tok0 + g * 64, fb, pol);
            }
          }
        }
        if constexpr ((DST & 4) != 0) __syncwarp();
        if (++st == a.stages) { st = 0; ph ^= 1; }
      }
    }
    if constexpr (END == 1) { __syncwarp(); cl_wait(); }
    return;
  }
  const int cw = wg - 1, ci = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int j = 0; j < NACC; j++) { acc[j] = 0.f; fence_reg(acc[j]); }
  {
    int st = 0, pst = 0; uint32_t ph = 0;
    for (int kb = 0; kb < KBc; kb++) {
      mbar_wait(bars + st * 8, ph);
      if (dbg != nullptr && kb == 0 && ci == 0) { dbg[2 + 2 * cw] = gtime(); dbg[9 + 2 * cw] = clk64(); }
      if constexpr (DIAG == 1) {
        mbar_arrive_if(bars + (a.stages + st) * 8, lane == 0);
      } else {
        const uint32_t sd = base + st * SB;
        const uint64_t da = desc_sw128(sd + cw * AB), db = desc_sw128(sd + NWG * AB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; kk++) wgmma<BN>(acc, da + ((kk * 32) >> 4), db + ((kk * 32) >> 4));
        wg_commit();
        wg_wait<1>();
        if (kb > 0) mbar_arrive_if(bars + (a.stages + pst) * 8, lane == 0);
        pst = st;
      }
      if (++st == a.stages) { st = 0; ph ^= 1; }
    }
  }
  if constexpr (DIAG != 1) wg_wait<0>();
  if (dbg != nullptr && ci == 0) { dbg[3 + 2 * cw] = gtime(); dbg[10 + 2 * cw] = clk64(); }
  const int tokw = tok0 + cw * 64;
  if constexpr (END == 0) {
    const bool second = (a.S == 2 && kh == 1);
    void* op = second ? a.out2 : a.out;
    const CUtensorMap* tm = second ? &tmo2 : &tmo;
    store_part<NACC, 0, NJ>(acc, rxs + cw * ((NJ / 8) * 8192), tm, op, a.N, a.m, tokw, col0, ci, lane, 2 + cw);
    if (dbg != nullptr && ci == 0) dbg[8] = gtime();
  } else if constexpr (END == 1) {
    const uint32_t peer = cl_rank() ^ (uint32_t)a.px;
    cl_wait();
    const uint32_t rrx = mapa_u32(rxs, peer), rbar = mapa_u32(rxbar, peer);
    if constexpr (NWG == 2) {
      if (cw != kh) {
        push_dsmem<NACC, NV4, 0>(acc, rrx, rbar, ci);
        if (dbg != nullptr && ci == 0) dbg[6] = gtime();
        return;
      }
      mbar_wait_cl(rxbar, 0);
      add_rx_smem<NACC, NV4, 0>(acc, rxs, ci);
      if (dbg != nullptr && ci == 0) dbg[7] = gtime();
      named_sync(2 + cw, 128);
      store_part<NACC, 0, NJ>(acc, rxs, &tmo, a.out, a.N, a.m, tokw, col0, ci, lane, 2 + cw);
    } else {
      if (kh == 0) push_dsmem<NACC, NV4, NJ / 2>(acc, rrx, rbar, ci); else push_dsmem<NACC, NV4, 0>(acc, rrx, rbar, ci);
      if (dbg != nullptr && ci == 0) dbg[6] = gtime();
      mbar_wait_cl(rxbar, 0);
      if (kh == 0) add_rx_smem<NACC, NV4, 0>(acc, rxs, ci); else add_rx_smem<NACC, NV4, NJ / 2>(acc, rxs, ci);
      if (dbg != nullptr && ci == 0) dbg[7] = gtime();
      named_sync(2, 128);
      if (kh == 0) store_part<NACC, 0, NJ / 2>(acc, rxs, &tmo, a.out, a.N, a.m, tokw, col0, ci, lane, 2);
      else store_part<NACC, NJ / 2, NJ / 2>(acc, rxs, &tmo, a.out, a.N, a.m, tokw, col0 + BN / 2, ci, lane, 2);
    }
    if (dbg != nullptr && ci == 0) dbg[8] = gtime();
  } else {
    const int pid = nt * a.TS + mt;
    constexpr int HV = NV4 * 128;
    if constexpr (NWG == 2) {
      if (cw != kh) {
        push_l2<NACC, NV4, 0>(acc, a.ws + ((size_t)pid * 2 + cw) * HV, ci);
        __syncwarp();
        if (lane == 0) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); red_add_gpu(a.flags + pid * 2 + cw, 1u); }
        if (dbg != nullptr && ci == 0) dbg[6] = gtime();
        return;
      }
      if (ci == 0) {
        uint32_t* f = a.flags + pid * 2 + kh;
        while (ld_acq_u32(f) != 4u) { __nanosleep(20); }
        st_relaxed_u32(f, 0u);
      }
      named_sync(2 + cw, 128);
      add_rx_l2<NACC, NV4, 0>(acc, a.ws + ((size_t)pid * 2 + kh) * HV, ci);
      if (dbg != nullptr && ci == 0) dbg[7] = gtime();
      store_part<NACC, 0, NJ>(acc, rxs, &tmo, a.out, a.N, a.m, tokw, col0, ci, lane, 2 + cw);
    } else {
      const int peer = kh ^ 1;
      if (kh == 0) push_l2<NACC, NV4, NJ / 2>(acc, a.ws + ((size_t)pid * 2 + peer) * HV, ci);
      else push_l2<NACC, NV4, 0>(acc, a.ws + ((size_t)pid * 2 + peer) * HV, ci);
      __syncwarp();
      if (lane == 0) { asm volatile("fence.acq_rel.gpu;" ::: "memory"); red_add_gpu(a.flags + pid * 2 + peer, 1u); }
      if (dbg != nullptr && ci == 0) dbg[6] = gtime();
      if (ci == 0) {
        uint32_t* f = a.flags + pid * 2 + kh;
        while (ld_acq_u32(f) != 4u) { __nanosleep(20); }
        st_relaxed_u32(f, 0u);
      }
      named_sync(2, 128);
      if (kh == 0) add_rx_l2<NACC, NV4, 0>(acc, a.ws + ((size_t)pid * 2 + kh) * HV, ci);
      else add_rx_l2<NACC, NV4, NJ / 2>(acc, a.ws + ((size_t)pid * 2 + kh) * HV, ci);
      if (dbg != nullptr && ci == 0) dbg[7] = gtime();
      if (kh == 0) store_part<NACC, 0, NJ / 2>(acc, rxs, &tmo, a.out, a.N, a.m, tokw, col0, ci, lane, 2);
      else store_part<NACC, NJ / 2, NJ / 2>(acc, rxs, &tmo, a.out, a.N, a.m, tokw, col0 + BN / 2, ci, lane, 2);
    }
    if (dbg != nullptr && ci == 0) dbg[8] = gtime();
  }
#endif
}

""",
    _CU_CUresult_2,
    """static EncodeTiledFn get_encode() {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
  if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess) return nullptr;
  if (q != cudaDriverEntryPointSuccess) return nullptr;
  return reinterpret_cast<EncodeTiledFn>(fn);
}

template <int NWG, int BN, int DIAG, int END, int DST>
int launch(const void* wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
  static EncodeTiledFn enc = get_encode();
  if (!enc) return 900;
  const int m = (int)p[0], N = (int)p[1], K = (int)p[2], stages = (int)p[3], smem = (int)p[4];
  const int S = (int)p[5], CL = (int)p[6], ord = (int)p[7];
  const int TS = (m + 64 * NWG - 1) / (64 * NWG);
  constexpr int SB = NWG * 8192 + BN * 128;
  if (N % BN || K % (64 * S) || m < 1 || stages < 2 || S < 1 || S > 2 ||
      smem < stages * SB + 18432 + (2 * stages + 2) * 8 || smem > 232448) return 901;
  int px = 0;
  if (END == 1) {
    if (S != 2) return 902;
    if (CL == 2 && ord == 0) px = 1;
    else if (CL == 4 && ord != 0) px = 2;
    else return 904;
  }
  if (ord == 2 && ((N / BN) % 2)) return 905;
  if (CL == 4 && ord == 1 && TS != 2) return 906;
  if (END == 2 && (S != 2 || p[9] == 0 || p[10] == 0)) return 903;
  void* out2 = p[8] ? (void*)p[8] : out;
  CUtensorMap tmx, tmo, tmo2, tmxw;
  cuuint32_t es[2] = {1, 1};
  for (int t = 0; t < 2; t++) {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m}, strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)(t ? 64 * NWG : 64)};
    CUresult r = enc(t ? &tmxw : &tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 800 + r;
  }
  for (int t = 0; t < 2; t++) {
    cuuint64_t od[2] = {(cuuint64_t)N, (cuuint64_t)m}, os[1] = {(cuuint64_t)N * 2};
    cuuint32_t ob[2] = {64, 64};
    CUresult r = enc(t ? &tmo2 : &tmo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t ? out2 : out, od, os, ob, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 850 + r;
  }
  auto kernel = kq<NWG, BN, DIAG, END, DST>;
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 1000 + e;
    attr = true;
  }
  Args a{(const uint8_t*)wp, out, out2, (float4*)p[9], (uint32_t*)p[10], (unsigned long long*)p[11], (const __nv_bfloat16*)x, m, N, K / 64, stages, TS, S, ord, px, (int)p[12]};
  const int grid = (N / BN) * TS * S;
  if (CL > 1) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3((NWG + 1) * 128); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, tmx, tmo, tmo2, tmxw, a);
    return e == cudaSuccess ? 0 : 2000 + e;
  }
  kernel<<<grid, (NWG + 1) * 128, smem, stream>>>(tmx, tmo, tmo2, tmxw, a);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 3000 + e;
}

""",
    _CU_DIAG_4,
    """kqa(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
""",
    _CU_U30QK_NO_SM90A,
    """#pragma unroll
  for (int j = 0; j < 36; j++) { acck[j] = 0.f; accs[j] = 0.f; fence_reg(acck[j]); fence_reg(accs[j]); }
  int st = 0, pst = 0; uint32_t ph = 0;
  const uint32_t offk = AB + kh * BBH, offs = AB + (kh ^ 1) * BBH;
  for (int i = 0; i < L; i++) {
    mbar_wait(bars + st * 8, ph);
    if (dbg != nullptr && i == 0 && ci == 0) { dbg[2] = gtime(); dbg[9] = clk64(); }
    const uint32_t sd = base + st * SB;
    const uint64_t da = desc_sw128(sd), dk = desc_sw128(sd + offk), ds = desc_sw128(sd + offs);
    wg_fence();
""",
    _CU_wgmma_2,
    _CU_wg_commit_2,
    _CU_f32_3,
    _CU_f32_4,
    _CU_DIAG_4,
    """kqa2(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
""",
    _CU_U30QK_NO_SM90A.replace('acck[36], accs[36', 'acc[72').replace(' + kh * BBH', '').replace('wsrc2 = a.Wp + ', 'wsrc2 = wimg + ').replace('= a.Wp ', '= wimg ').replace("""0;
      const uint8_t""", """0;
      const uint8_t* wimg = a.Wp + (kh ? (size_t)a.N * a.KB * 128 : 0);
      const uint8_t""").replace(', a.Wp + (', ', a.Wp + (kh ? (size_t)a.N * a.KB * 128 : 0) + ('),
    """#pragma unroll
  for (int j = 0; j < 72; j++) { acc[j] = 0.f; fence_reg(acc[j]); }
  float (&acck)[36] = *reinterpret_cast<float (*)[36]>(&acc[0]);
  float (&accs)[36] = *reinterpret_cast<float (*)[36]>(&acc[36]);
  int st = 0, pst = 0; uint32_t ph = 0;
  for (int i = 0; i < L; i++) {
    mbar_wait(bars + st * 8, ph);
    if (dbg != nullptr && i == 0 && ci == 0) { dbg[2] = gtime(); dbg[9] = clk64(); }
    const uint32_t sd = base + st * SB;
    const uint64_t da = desc_sw128(sd), db = desc_sw128(sd + AB);
    wg_fence();
""",
    _CU_wgmma_2.replace("""
      wgmma<72>(accs, da + ((kk * 32) >> 4), ds + ((kk * 32) >> 4));
    }""", '').replace(', dk +', ', db +').replace("""{
      wgmma<72>(acck""", 'wgmma<144>(acc'),
    _CU_wg_commit_2,
    _CU_f32_3,
    _CU_f32_4,
    """template <int DIAG, int EG, int EI = 0, int K2 = 0>
int launch_a(const void* wp, const void* x, void* out, const long long* p, cudaStream_t stream) {
  static EncodeTiledFn enc = get_encode();
  if (!enc) return 900;
  const int m = (int)p[0], N = (int)p[1], K = (int)p[2], stages = (int)p[3], smem = (int)p[4];
  const int TS = (m + 63) / 64, d = (int)(p[12] & 0xff);
  constexpr int SB = 8192 + 144 * 128;
  if (N % 144 || K % 128 || m < 1 || stages < 2 || d < 1 || d >= K / 128 || (N / 144) * TS * 2 > 128 ||
      smem < stages * SB + 18432 + (2 * stages + 3) * 8 || smem > 232448 || p[9] == 0 || p[10] == 0) return 901;
  CUtensorMap tmx, tmo;
  cuuint32_t es[2] = {1, 1};
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m}, strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, 64};
    CUresult r = enc(&tmx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 800 + r;
  }
  {
    cuuint64_t od[2] = {(cuuint64_t)N, (cuuint64_t)m}, os[1] = {(cuuint64_t)N * 2};
    cuuint32_t ob[2] = {64, 64};
    CUresult r = enc(&tmo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out, od, os, ob, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return 850 + r;
  }
  auto kernel = [] { if constexpr (K2 != 0) return kqa2<DIAG, EG, EI>; else return kqa<DIAG, EG, EI>; }();
  static bool attr = false;
  if (!attr) {
    cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
    if (e != cudaSuccess) return 1000 + e;
    attr = true;
  }
  Args a{(const uint8_t*)wp, out, out, (float4*)p[9], (uint32_t*)p[10], (unsigned long long*)p[11], (const __nv_bfloat16*)x,
         m, N, K / 64, stages, TS, 2, 3, 0, (int)p[12]};
  kernel<<<(N / 144) * TS * 2, 256, smem, stream>>>(tmx, tmo, a);
  cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 3000 + e;
}
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
void u30qk_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(1) == 8192,
              "u30qk_run: x must be contiguous bf16 [m, 8192]");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.dim() == 2 &&
              out.size(0) == x.size(0) && out.size(1) == 2304, "u30qk_run: out must be contiguous bf16 [m, 2304]");
  TORCH_CHECK(p.size() >= 4 && p[2] >= 2304LL * 8192 * 2 && (p[2] & 1023) == 0 && p[3] >= p[2] + 64LL * 2 * 9 * 128 * 16 &&
              (p[3] & 255) == 0, "u30qk_run: params");
  TORCH_CHECK(W.is_cuda() && W.is_contiguous() && W.numel() * W.element_size() >= p[3] + 128 * 4, "u30qk_run: W buffer");
  uint8_t* wb = reinterpret_cast<uint8_t*>(W.data_ptr());
  long long q[13] = {x.size(0), 2304, 8192, p[0], p[1], 2, 1, 3, 0, (long long)(wb + p[2]), (long long)(wb + p[3]), 0, 0};
  const cudaStream_t s = at::cuda::getCurrentCUDAStream();
  int rc = 990;
  switch (variant) {
    case 4308: q[12] = 8; rc = u30qk::launch_a<0, 2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4306: q[12] = 6; rc = u30qk::launch_a<0, 2>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4015: q[12] = 8 | (6 << 8); rc = u30qk::launch_a<0, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4003: q[12] = 6 | (3 << 8); rc = u30qk::launch_a<0, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4405: q[12] = 5 | (4 << 8); rc = u30qk::launch_a<0, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4506: q[12] = 6 | (5 << 8); rc = u30qk::launch_a<0, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 4204: q[12] = 4 | (2 << 8); rc = u30qk::launch_a<0, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break;
  }
  TORCH_CHECK(rc == 0, "u30qk_run: variant ", variant, " rc ", rc);
}
""",
])
_U30QK_HOST = ""
# ---- lane u32o (core sha256 4bf3683d7c9e634e, probe sha256 c379eb7d2b864323)
U32O_CAP = 32

U32O_NIB = (0, 8, 16, 24, 4, 12, 20, 28)

U32O_SIGN = (7, 15, 23, 31, 11, 19, 27, 3)

U32O_VARIANTS = {72: (1, 0, 4), 51: (1, 0, 4), 101: (1, 0, 4)}

U32O_STATS = {}

def _u32o_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _u32o_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] in the mma / wgmma A fragment order (layout 5)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _u32o_c12(v):
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(U32O_NIB, device=dev).long()
    pos = torch.tensor(U32O_SIGN, device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _u32o_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)

def _u32o_unpack(data, base, esc):
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor(U32O_NIB, device=dev).long()
    pos = torch.tensor(U32O_SIGN, device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

U32O_LAYER_K = {"o": 1024, "unpooler": 4096}

def U32O_PACK(w, layer, n, variant):
    v = int(variant)
    want = "unpooler" if 2000 <= v < 3000 else "o"
    if layer != want or n != 8192 or v not in U32O_VARIANTS:
        raise ValueError("u32o: %s (8192 rows) only, known variants only" % want)
    K = U32O_LAYER_K[layer]
    W = w[layer] if isinstance(w, dict) else w
    W = W[:n].contiguous()
    if tuple(W.shape) != (8192, K) or W.dtype != torch.bfloat16:
        raise ValueError("u32o: weight must be bf16 [8192, %d]" % K)
    vt = U32O_VARIANTS[int(variant)]
    ups, rot, nwg = vt[:3]
    ks = len(vt) > 3 and vt[3]
    lay = len(vt) > 4 and vt[4]                       # 1: unit-major W [g][nt][w][1536] (grid-stream order)
    NU = K // 64
    nst = NU // ups
    units = _u32o_units(W)                                   # [512 row tiles][NU units][32][32]
    data, base, esc = _u32o_c12(units)
    if not torch.equal(_u32o_unpack(data, base, esc), units):
        raise ValueError("u32o: 12-bit pack not exact")
    if lay:
        wp = data.view(128, 4, NU, 1536).permute(2, 0, 1, 3).contiguous().view(-1)   # [g][nt][w][1536]
    else:
        wp = data.view(128, 4, NU, 1536).permute(0, 2, 1, 3).contiguous().view(-1)   # [nt][g][w][1536]
    er, ec, el, ev, x7 = esc
    dev = W.device
    lists = torch.full((512 * nwg, U32O_CAP), -1, dtype=torch.int32, device=dev)
    mx = 0
    if er.numel():
        nt_e = er // 4                                        # row tile er = 4 nt + w
        rot_e = ((nt_e * (rot if rot > 1 else 1)) % nst) if rot else torch.zeros_like(nt_e)
        vst = (ec // ups - rot_e) % nst                       # visit index of the unit's stage
        visit = vst * ups + ec % ups
        if ks:                                                # KS: warpgroup owns k16 steps [4/nwg wg, ...)
            g_e = er * nwg + (ev // 2) // 4 // (4 // nwg)
        else:
            g_e = er * nwg + vst % nwg                        # list id = (row tile, consumer warpgroup)
        counts = torch.bincount(g_e, minlength=512 * nwg)
        mx = int(counts.max())
        if mx > U32O_CAP:
            raise ValueError("u32o: escape list overflow (%d > %d)" % (mx, U32O_CAP))
        order = torch.argsort(g_e * 64 + visit)
        g_s = g_e[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2
        entry = (ec[order].long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7 |
                 x7[order].long())
        lists[g_s, rank] = _u32o_i32(entry)
    off = (wp.numel() + 255) // 256 * 256
    buf = torch.zeros(off + lists.numel() * 4, dtype=torch.uint8, device=dev)
    buf[: wp.numel()].copy_(wp)
    buf[off:].copy_(lists.contiguous().view(torch.uint8).view(-1))
    t0 = base * 16843009
    U32O_STATS[int(variant)] = (base, int(er.numel()), mx)
    return buf, [off, t0, K]
_U32O_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace u32o {
#define U32O_D __device__ __forceinline__

U32O_D uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
U32O_D uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
U32O_D void dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(C));
  const uint32_t lh = (C & 0x87878787u) + T0;
  const uint32_t hh = (r & 0x87878787u) + T0;
  a[0] = prmt(L0, lh, 0x5140u);
  a[1] = prmt(L0, lh, 0x7362u);
  a[2] = prmt(L1, hh, 0x5140u);
  a[3] = prmt(L1, hh, 0x7362u);
}
U32O_D void patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
U32O_D void keep(const uint32_t (&A)[16]) {
  asm volatile("" :: "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(A[4]), "r"(A[5]), "r"(A[6]), "r"(A[7]),
               "r"(A[8]), "r"(A[9]), "r"(A[10]), "r"(A[11]), "r"(A[12]), "r"(A[13]), "r"(A[14]), "r"(A[15]) : "memory");
}
U32O_D void mbar_init(uint32_t b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory");
}
U32O_D void mbar_expect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory");
}
U32O_D void mbar_wait(uint32_t b, int ph) {
  asm volatile("{.reg .pred p; WAITL: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAITL;}"
               :: "r"(b), "r"(ph) : "memory");
}
U32O_D void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
U32O_D void tma3(uint32_t dst, const void* map, int c1, int c2, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {0, %2, %3}], [%4], %5;"
               :: "r"(dst), "l"(map), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");
}
U32O_D uint4 lds(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
U32O_D uint32_t lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
U32O_D uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
U32O_D uint64_t desc(uint32_t a) { return uint64_t((a & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62); }
template <int BN> U32O_D void mma(float* d, const uint32_t* a, uint64_t b);
template <> U32O_D void mma<8>(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1, 0;"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
template <> U32O_D void mma<16>(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}
template <> U32O_D void mma<32>(float* d, const uint32_t* a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),
      "+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(b));
}

constexpr int NSTAMP = 48;
__device__ unsigned long long u32o_stamps[128 * 4 * NSTAMP];

template <int BN, int UPS, int ST, int PM, int ROT, int DIAG, int NWG, int OPT>
__global__ void __launch_bounds__(128 * NWG + (PM == 2 ? 32 : 0), 1)
ok(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ W, const uint32_t* __restrict__ esc,
   __nv_bfloat16* __restrict__ out, int m, uint32_t T0) {
  constexpr int NU = 16, NST = NU / UPS;
  constexpr int XU = BN * 128, WU = 4 * 1536;
  constexpr int XS = UPS * XU, WS = UPS * WU, SB = XS + WS;
  static_assert(NST * UPS == NU, "UPS must divide 16");
  static_assert(NWG == 1 || ((NWG == 2 || NWG == 4) && PM != 1 && (NST % NWG) == 0), "NWG 2/4: PM 0 / 2, NST % NWG == 0");
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t base = (sa(sm) + 1023u) & ~1023u;
  const uint32_t xb = base, wb = base + NST * XS, pb = wb + NST * WS, bars = pb + ((OPT & 2) ? NWG : NWG - 1) * BN * 256;
  static_assert(!(OPT & 16) || NWG >= 3, "chain needs >= 2 partial slots");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = blockIdx.x;
  const int wg = warp >> 2, wq = warp & 3;
  const int rot = ROT ? (nt % NST) : 0;
  const uint8_t* wsrc = W + (size_t)nt * (NU * WU);
  unsigned long long* stp = u32o_stamps + ((size_t)nt * 4 + wq) * NSTAMP;
  auto stamp = [&](int i) {
    if constexpr (DIAG & 4) {
      if (lane == 0 && wg < NWG) stp[i] = gtime();
    }
  };
  if (wg == 0) stamp(0);
  if constexpr (OPT & 1) {
    if (tid == 0) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tx)) : "memory");
  }
  uint32_t my_e = 0xFFFFFFFFu;
  if (wg < NWG) my_e = lde(esc + ((size_t)(nt * 4 + wq) * NWG + wg) * 32 + lane);
  auto stage_of = [&](int v) { return ROT ? ((v + rot) % NST) : v; };
  auto issue = [&](int v) {
    uint64_t pw, px;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
    const int sr = stage_of(v);
    const uint32_t b = bars + sr * 8;
    mbar_expect(b, SB);
    if constexpr (OPT & 64) {
#pragma unroll
      for (int u = 0; u < UPS; ++u)
        bulk(wb + sr * WS + u * WU, W + ((size_t)(sr * UPS + u) * gridDim.x + nt) * WU, WU, b, pw);
    } else {
      bulk(wb + sr * WS, wsrc + (size_t)sr * WS, WS, b, pw);
    }
    tma3(xb + sr * XS, &tx, 0, sr * UPS, b, px);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) mbar_init(bars + s * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    constexpr int N0 = PM == 0 ? NST : ST;
#pragma unroll
    for (int v = 0; v < N0; ++v) issue(v);
  }
  __syncthreads();
  if (wg == 0) stamp(1);
  if constexpr (PM == 2) {
    if (wg == NWG) {
      if (lane == 0) {
#pragma unroll 1
        for (int v = ST; v < NST; ++v) {
          mbar_wait(bars + stage_of(v - ST) * 8, 0);
          issue(v);
        }
      }
      return;
    }
  }
  float acc[BN / 2];
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("mov.f32 %0, 0f00000000;" : "=f"(acc[j]) :: "memory");
  float acc2[(OPT & 128) ? BN / 2 : 1];
#pragma unroll
  for (int j = 0; j < ((OPT & 128) ? BN / 2 : 1); j++) asm volatile("mov.f32 %0, 0f00000000;" : "=f"(acc2[j]) :: "memory");
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  uint32_t A[2][16];
  constexpr int NUW = NU / NWG;
#pragma unroll
  for (int k = 0; k < NUW; ++k) {
    const int vl = k / UPS, u = k % UPS, ab = k & 1;
    const int v = vl * NWG + wg;
    const int sr = stage_of(v);
    if (u == 0) {
      stamp(18 + (v < 16 ? v : 15));
      mbar_wait(bars + sr * 8, 0);
      stamp(2 + (v < 16 ? v : 15));
    }
    const int g = sr * UPS + u;
    const uint32_t wa = wb + (uint32_t)(sr * WS + (u * 4 + wq) * 1536 + lane * 16);
    const uint4 p0 = lds(wa), p1 = lds(wa + 512), p2 = lds(wa + 1024);
    if (k >= 2) {
      if constexpr (!(DIAG & 1)) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      keep(A[ab]);
    }
    dec(p0.x, p0.y, p2.x, T0, A[ab] + 0);
    dec(p0.z, p0.w, p2.y, T0, A[ab] + 4);
    dec(p1.x, p1.y, p2.z, T0, A[ab] + 8);
    dec(p1.z, p1.w, p2.w, T0, A[ab] + 12);
    if ((nxt >> 18) == (uint32_t)g) {
      do {
        if (lane == (int)((nxt >> 13) & 31u)) patch(A[ab], nxt);
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == (uint32_t)g);
    }
    if constexpr (!(DIAG & 1)) {
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      const uint32_t xa = xb + (uint32_t)(sr * XS + u * XU);
      if constexpr (OPT & 128) {
#pragma unroll
        for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc2[j]) :: "memory");
        mma<BN>(acc, A[ab] + 0, desc(xa + 0));
        mma<BN>(acc2, A[ab] + 8, desc(xa + 64));
        mma<BN>(acc, A[ab] + 4, desc(xa + 32));
        mma<BN>(acc2, A[ab] + 12, desc(xa + 96));
      } else if ((OPT & 1024) && k == NUW - 1 && wg == NWG - 1) {
        keep(A[ab]);
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) mma<BN>(acc, A[ab] + 4 * q, desc(xa + q * 32));
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
      for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
      if constexpr (OPT & 128) {
#pragma unroll
        for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc2[j]) :: "memory");
      }
    } else {
      keep(A[ab]);
    }
    if constexpr (PM == 1) {
      if (u == UPS - 1 && v + ST < NST && tid == 0) issue(v + ST);
    }
  }
  if constexpr (!(DIAG & 1)) asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  keep(A[0]);
  keep(A[1]);
#pragma unroll
  for (int j = 0; j < BN / 2; j++) asm volatile("" : "+f"(acc[j]) :: "memory");
  if constexpr (OPT & 128) {
#pragma unroll
    for (int j = 0; j < BN / 2; j++) { asm volatile("" : "+f"(acc2[j]) :: "memory"); acc[j] += acc2[j]; }
  }
  const int t128 = tid & 127;
  if constexpr (NWG > 1 && (OPT & 16)) {
    stamp(34 + wg);
    if (wg > 0) {
      asm volatile("bar.sync %0, 256;" :: "r"(wg) : "memory");
      const float4* prt = reinterpret_cast<const float4*>(sm + (pb + ((wg - 1) & 1) * BN * 256 - sa(sm)));
      float4 pv[BN / 8];
#pragma unroll
      for (int j4 = 0; j4 < BN / 8; j4++) pv[j4] = prt[j4 * 128 + t128];
#pragma unroll
      for (int j4 = 0; j4 < BN / 8; j4++) {
        acc[4 * j4] += pv[j4].x; acc[4 * j4 + 1] += pv[j4].y; acc[4 * j4 + 2] += pv[j4].z; acc[4 * j4 + 3] += pv[j4].w;
      }
    }
    if (wg != NWG - 1) {
      float4* prt = reinterpret_cast<float4*>(sm + (pb + (wg & 1) * BN * 256 - sa(sm)));
#pragma unroll
      for (int j4 = 0; j4 < BN / 8; j4++)
        prt[j4 * 128 + t128] = make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]);
      asm volatile("bar.arrive %0, 256;" :: "r"(wg + 1) : "memory");
      stamp(38 + wg);
      return;
    }
    stamp(43);
  } else
  if constexpr (NWG > 1 && (OPT & 2)) {
    static_assert(!(OPT & 2) || (BN / 8) % NWG == 0 || NWG % (BN / 8) == 0, "reduce-scatter split");
    stamp(34 + wg);
    float4* part = reinterpret_cast<float4*>(sm + (pb - sa(sm)));
#pragma unroll
    for (int j4 = 0; j4 < BN / 8; j4++)
      part[(wg * (BN / 8) + j4) * 128 + t128] = make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]);
    asm volatile("bar.sync 1, %0;" :: "n"(128 * NWG) : "memory");
    stamp(42);
    const int row = wq * 16 + lane / 4, col = 2 * (lane % 4);
#pragma unroll
    for (int j4 = 0; j4 < BN / 8; j4++) {
      if (j4 % NWG != wg) continue;
      float4 sacc = part[j4 * 128 + t128];
#pragma unroll
      for (int k = 1; k < NWG; ++k) {
        const float4 q = part[(k * (BN / 8) + j4) * 128 + t128];
        sacc.x += q.x; sacc.y += q.y; sacc.z += q.z; sacc.w += q.w;
      }
      const float vv[4] = {sacc.x, sacc.y, sacc.z, sacc.w};
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int t = col + 8 * j4;
        const size_t o = (size_t)nt * 64 + row + 8 * h;
        if (t < m) out[(size_t)t * 8192 + o] = __float2bfloat16_rn(vv[2 * h]);
        if (t + 1 < m) out[(size_t)(t + 1) * 8192 + o] = __float2bfloat16_rn(vv[2 * h + 1]);
      }
    }
    if (wg == NWG - 1) stamp(47);
    return;
  } else
  if constexpr (NWG > 1) {
    stamp(34 + wg);
    if (wg != NWG - 1) {
      float4* part = reinterpret_cast<float4*>(sm + (pb + wg * BN * 256 - sa(sm)));
#pragma unroll
      for (int j4 = 0; j4 < BN / 8; j4++)
        part[j4 * 128 + t128] = make_float4(acc[4 * j4], acc[4 * j4 + 1], acc[4 * j4 + 2], acc[4 * j4 + 3]);
      asm volatile("bar.arrive 1, %0;" :: "n"(128 * NWG) : "memory");
      stamp(38 + wg);
      return;
    }
    asm volatile("bar.sync 1, %0;" :: "n"(128 * NWG) : "memory");
    stamp(42);
    if constexpr (!(OPT & 256)) {
    float4 pv[NWG - 1][BN / 8];
#pragma unroll
    for (int k = 0; k < NWG - 1; ++k) {
      const float4* part = reinterpret_cast<const float4*>(sm + (pb + k * BN * 256 - sa(sm)));
#pragma unroll
      for (int j4 = 0; j4 < BN / 8; j4++) pv[k][j4] = part[j4 * 128 + t128];
    }
#pragma unroll
    for (int k = 0; k < NWG - 1; ++k)
#pragma unroll
      for (int j4 = 0; j4 < BN / 8; j4++) {
        acc[4 * j4] += pv[k][j4].x; acc[4 * j4 + 1] += pv[k][j4].y; acc[4 * j4 + 2] += pv[k][j4].z; acc[4 * j4 + 3] += pv[k][j4].w;
      }
    }
    stamp(43);
  } else {
    stamp(34);
  }
  const int row = wq * 16 + lane / 4, col = 2 * (lane % 4);
  if constexpr (OPT & 2048) {
    static_assert(NWG > 1, "staged stores reuse the warpgroup-0 partial slot");
    const uint32_t stg = pb;
    asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
    for (int j = 0; j < BN / 8; j++) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]);
      __nv_bfloat162 hi = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
      const int rb = wq * 16 + ((lane & 15) >> 3) * 8, cb = 8 * j + (lane & 7);
      const uint32_t d = stg + 2u * (uint32_t)(cb * 72 + rb);
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                   :: "r"(d), "r"(*reinterpret_cast<uint32_t*>(&lo)), "r"(*reinterpret_cast<uint32_t*>(&hi)) : "memory");
    }
    asm volatile("bar.sync 2, 128;" ::: "memory");
    const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(sm + (stg - sa(sm)));
#pragma unroll
    for (int q = t128; q < BN * 8; q += 128) {
      const int token = q >> 3, r8 = (q & 7) * 8;
      if (token < m)
        *reinterpret_cast<uint4*>(out + (size_t)token * 8192 + (size_t)nt * 64 + r8) =
            *reinterpret_cast<const uint4*>(sb + token * 72 + r8);
    }
  } else if constexpr (OPT & 32) {
    const bool odd = (lane >> 2) & 1;
    const int re = row & ~1;
#pragma unroll
    for (int j = 0; j < BN / 8; j++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];
        const float give = odd ? a0 : a1;
        const float got = __shfl_xor_sync(0xffffffffu, give, 4);
        const int t = col + 8 * j + (odd ? 1 : 0);
        const float lo = odd ? got : a0, hi = odd ? a1 : got;
        if (t < m && !(OPT & 512)) {
          __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * 8192 + (size_t)nt * 64 + re + 8 * h) = v;
        }
      }
  } else {
#pragma unroll
  for (int j = 0; j < BN / 8; j++)
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int t = col + 8 * j;
      const size_t o = (size_t)nt * 64 + row + 8 * h;
      if (t < m) out[(size_t)t * 8192 + o] = __float2bfloat16_rn(acc[4 * j + 2 * h]);
      if (t + 1 < m) out[(size_t)(t + 1) * 8192 + o] = __float2bfloat16_rn(acc[4 * j + 2 * h + 1]);
    }
  }
  stamp(47);
}

using Enc = decltype(&cuTensorMapEncodeTiled);
inline int xmap(CUtensorMap* tm, const void* ptr, int rows, int box, int ups) {
  static Enc encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    auto rc = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (rc != cudaSuccess || !encode) return -100;
  }
  uint64_t dims[] = {64, uint64_t(rows), 16}, stride[] = {2048, 128};
  uint32_t b[] = {64, uint32_t(box), uint32_t(ups)}, es[] = {1, 1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)ptr, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template <int BN, int UPS, int ST, int PM, int ROT, int DIAG, int NWG = 1, int OPT = 0>
int launch(const void* x, const uint8_t* W, const uint32_t* E, void* out, int m, uint32_t T0, cudaStream_t s) {
  constexpr int NST = 16 / UPS;
  constexpr int SMEM = NST * UPS * (BN * 128 + 6144) + ((OPT & 2) ? NWG : NWG - 1) * BN * 256 + NST * 8 + 1024;
  auto fn = ok<BN, UPS, ST, PM, ROT, DIAG, NWG, OPT>;
  static bool configured = false;
  if (!configured) {
    int rc = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (rc) return 700 + rc;
    configured = true;
  }
  if (m < 1 || m > BN) return 901;
  CUtensorMap tm;
  int rc = xmap(&tm, x, m, BN, UPS);
  if (rc) return rc;
  fn<<<128, 128 * NWG + (PM == 2 ? 32 : 0), SMEM, s>>>(tm, W, E, reinterpret_cast<__nv_bfloat16*>(out), m, T0);
  return int(cudaGetLastError());
}

int dispatch(int64_t v, const void* x, const uint8_t* W, const uint32_t* E, void* out, int m, uint32_t T0, cudaStream_t s) {
  switch (v) {
    case 72: return launch<32, 1, 8, 2, 0, 0, 4, 33>(x, W, E, out, m, T0, s);
    case 51: return launch<32, 1, 8, 2, 0, 0, 4, 1>(x, W, E, out, m, T0, s);
    case 101: return launch<32, 1, 8, 2, 0, 0, 4, 1 + 2048>(x, W, E, out, m, T0, s);
    default: return 990;
  }
}
}

""",
    _CU_r12mdc_run.replace('r12mdc', 'u32o').replace(""" q,
                                  """, """
                                (int)x.size(0), (uint32_t)p[1], """).replace('W.data_ptr()), x.data_ptr(', 'Wb + p[0]').replace('uint8_t', 'uint32_t').replace(' reinterpret_cast', ' x.data_ptr(), Wb, reinterpret_cast').replace(""",
                \"""", ', "').replace(' + 4', ' + 128 * 4 * 4 * 32 * 4').replace('&& q[2] +', '&& p[0] +').replace('15', '255').replace('(q[2', '(p[0').replace('3 && q[2', """2, "u32o_run: W / params");
  const uint8_t* Wb = reinterpret_cast<const uint8_t*>(W.data_ptr());
  TORCH_CHECK(p[0""").replace("""i < 7; ++i) q[i + 1] = p[i];
  if (variant != 30 && (variant < 901 || variant > 909))
    TORCH_CHECK(""", '').replace(""", "u32o_run: W");
  long long q[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  q[0] = (long long)x.size(0);
  for (size_t i = 0; i < p.size()""", ''),
])
_U32O_HOST = ""
# ---- lane u30rs (core sha256 15ca2c0a254e1a38, probe sha256 741eda4b437861fc)

U30RS_VAR = {519: 0, 515: 1, 517: 2}

U30RS_SLOT = 256

def u30rs_wpack(W):
    """[N, K] bf16 -> [N/64][K/64][64][64] bf16 smem images, 16-byte chunk c of row r at chunk c ^ (r % 8)."""
    N, K = W.shape
    NT, KB = N // 64, K // 64
    v = W.contiguous().view(NT, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=W.device)
    idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] % 8)
    return v[:, :, r[:, None], idx, :].contiguous().view(-1)

def U30RS_PACK(w, layer, n, variant):
    """rpack (the live okcrt hi / lo images) + zero-initialised monotonic counters (never reset)."""
    W = w[layer]
    if layer != "router" or tuple(W.shape) != (256, 8192) or W.dtype != torch.float32 or n != 256:
        raise ValueError("u30rs: router [256, 8192] fp32 only")
    if int(variant) not in U30RS_VAR:
        raise ValueError("u30rs: unknown variant")
    hi = W.to(torch.bfloat16)
    lo = (W.float() - hi.float()).to(torch.bfloat16)
    ph = u30rs_wpack(hi).view(4, 128, 1, 4096)
    pl = u30rs_wpack(lo).view(4, 128, 1, 4096)
    rp = torch.cat([ph, pl], dim=2).contiguous().view(-1).view(torch.uint8)
    ctr_off = (rp.numel() + 1023) // 1024 * 1024
    buf = torch.zeros(ctr_off + U30RS_SLOT * 4, dtype=torch.uint8, device=W.device)
    buf[: rp.numel()].copy_(rp)
    return buf, [ctr_off + U30RS_SLOT * U30RS_VAR[int(variant)], 0, 8 | 64, 0]
_U30RS_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
""",
    _CU___CUDA_ARCH__,
    """#define U30RS_NO_SM90A 1
#else
#define U30RS_NO_SM90A 0
#endif
namespace u30rs {
""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_try,
    _CU_pol_last,
    _CU_pol_first,
    _CU_bulk_g2s,
    _CU_mapa,
    _CU_cluster_arrive_relaxed_2,
    _CU_cluster_wait_acq,
    _CU_st_async_v4,
    _CU_ld_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_ld_sh_u2_2,
    _CU_ld_sh_bf16f,
    _CU_st_sh_v4_2,
    _CU_red_v4,
    """__device__ __forceinline__ void wg_fence() {
#if !U30RS_NO_SM90A
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if !U30RS_NO_SM90A
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
""",
    _CU_wg_wait,
    """#if !U30RS_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_fence_reg,
    _CU_fence_u4,
    _CU_desc_sw128,
    _CU_gtime_2,
    _CU_clk,
    _CU_sel4,
    _CU_prmt,
    _CU_dec8,
    _CU_dec_block_3,
    _CU_wgmma_ss,
    _CU_wgmma_rs,
    _wgmma_specs('wgmma_ss', 'U30RS_NO_SM90A', range(8, 129, 8)),
    _wgmma_specs('wgmma_rs', 'U30RS_NO_SM90A', range(16, 129, 16), rs=True),
    """
constexpr int R_KB = 128, R_N = 256;
""",
    _CU_zero_tile,
    """__device__ __forceinline__ void publish(int* p) {
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p) : "memory");
}

""",
    _CU_CUresult_2,
    _CU_get_encode,
    _CU_CUDART_VERSION_2,
    """template <int BN, int NK, int TT, int NST>
struct CfgS {
  static constexpr int S = R_KB / NK;
  static constexpr int NP = NK + 1;
  static constexpr int WB = 16384, XB = BN * 128, XH = XB / 2;
  static constexpr int NSL = (NST > 0 && NST < NP) ? NST : NP;
  static constexpr bool RING = NSL < NP;
  static constexpr int X_OFF = NSL * WB;
  static constexpr int RECV_OFF = X_OFF + NSL * XB;
  static constexpr int RECV = BN * 128;
  static constexpr int BAR_OFF = RECV_OFF + RECV;
  static constexpr int SMEM = 1024 + BAR_OFF + 8 * (2 * NP + 4) + 64;
  static constexpr int SROW = 272;
  static constexpr int NCOMP = 4 * TT * S;
  static constexpr int NZ = 4;
  static constexpr int NTHR = 256;
  static constexpr int NTILE = 4 * TT * 2;
  static constexpr int CONTRIB = S / 2;
  static constexpr int TOKT = BN / 2;
  static constexpr int J = BN / 8, JH = J / 2;
  static_assert(BN % 32 == 0 && BN >= 32 && BN <= 256, "BN");
  static_assert(R_KB % NK == 0 && S % 2 == 0 && NK >= 2, "slices");
  static_assert(NTILE <= 32 && NTILE % NZ == 0, "counter tiles");
  static_assert(SMEM <= 232448, "smem");
  static_assert(BN * SROW <= RECV_OFF, "staging stays below the receive area");
};
struct ArgsS {
  const uint8_t* Wp; float* out; int* ctr; unsigned long long* dbg; int m, flags, opt;
};
template <int BN>
__device__ __forceinline__ void mma_own(float (&dq)[BN / 4], uint32_t sw, uint32_t sxh) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint64_t db = desc_sw128(sxh + kk * 32);
    wgmma_ss<BN / 2>(dq, desc_sw128(sw + kk * 32), db);
    wgmma_ss<BN / 2>(dq, desc_sw128(sw + 8192 + kk * 32), db);
  }
}
template <int BN, int NK, int TT, int NST, int E>
__device__ __forceinline__ void issue_s(const CUtensorMap* tmx, const CUtensorMap* tmh, const ArgsS& a, uint32_t base,
                                        uint32_t bars, int p, int rt, int tt, int s, int h, uint64_t pw, uint64_t px) {
  using C = CfgS<BN, NK, TT, NST>;
  const int sl = p % C::NSL;
  const int q = E ? (p == 0 ? NK : p - 1) : p;
  const int kb = (q < NK) ? s * NK + q : (s ^ 1) * NK + NK - 1;
  const uint32_t bar = bars + 8u * (uint32_t)p;
  const uint32_t xd = base + (uint32_t)(C::X_OFF + sl * C::XB);
  if (E && q == NK) pw = px;
  if (q < NK - 1) {
    mbar_expect_tx(bar, (uint32_t)(C::WB + C::XB));
    tma2d(xd, tmx, kb * 64, tt * BN, bar, px);
  } else {
    mbar_expect_tx(bar, (uint32_t)(C::WB + C::XH));
    tma2d(xd + (uint32_t)(h * C::XH), tmh, kb * 64, tt * BN + h * (BN / 2), bar, px);
  }
  bulk_g2s(base + (uint32_t)(sl * C::WB), a.Wp + ((size_t)rt * R_KB + kb) * C::WB, (uint32_t)C::WB, bar, pw);
}

template <int BN, int NK, int TT, int NST, int E>
__global__ void __launch_bounds__(256, 1) rts(const __grid_constant__ CUtensorMap tmx,
                                              const __grid_constant__ CUtensorMap tmh, const ArgsS a) {
""",
    _CU_OKCRT_NO_SM90A.replace('THR', 'P').replace('(ZM == 4 || ZM == 5 || ZM == 6) && ', '').replace('16', '32').replace('PAIR, TT, CW', 'TT').replace('Cfg', 'CfgS').replace('OKCRT_NO_SM90A', 'U30RS_NO_SM90A'),
    """#pragma unroll 1
    for (int q = 0; q < TPZ; ++q) {
      const int tile = z * TPZ + q;
      const int rt = tile / (TT * 2), tt = (tile / 2) % TT, hh = tile % 2;
      const int t0 = tt * BN + hh * C::TOKT, t1 = min(t0 + C::TOKT, a.m);
      zero_tile(a.out, rt, t0, t1, tid, C::NTHR);
    }
    __syncthreads();
    if (tid < TPZ) publish(a.ctr + 32 + z * TPZ + tid);
    if (dbg && tid == 0) { dbg[10] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
    return;
  }
  const uint32_t base = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const int s = bid % C::S, tt = (bid / C::S) % TT, rt = bid / (C::S * TT);
  const int h = s & 1;
  const int tile = (rt * TT + tt) * 2 + h;
  const uint32_t bars = base + (uint32_t)C::BAR_OFF;
  const uint32_t rbar = bars + 8u * NP;
  const uint32_t emp = rbar + 8u;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmx) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tmh) : "memory");
    for (int i = 0; i < NP; ++i) mbar_init(bars + 8 * i, 1);
    mbar_init(rbar, 1);
    if (C::RING)
      for (int i = 0; i < NP - C::NSL; ++i) mbar_init(emp + 8 * i, 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const uint64_t pw = pol_first(), px = pol_last();
#pragma unroll
    for (int p = 0; p < C::NSL; ++p) issue_s<BN, NK, TT, NST, E>(&tmx, &tmh, a, base, bars, p, rt, tt, s, h, pw, px);
    if (dbg) {
      uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      dbg[0] = gtime(); dbg[1] = (unsigned long long)(clk() - c0); dbg[9] = sm;
    }
  }
  __syncwarp();
  asm volatile("bar.sync 1, 256;" ::: "memory");
  cluster_arrive_relaxed();
  if (warp == 0) {
    if (lane == 0) {
      const int e = atomicAdd(a.ctr + tile, 1) / C::CONTRIB;
      if (!(a.flags & 16)) mbar_wait(bars + 8 * ((a.flags & 64) ? 0 : NP - 1), 0);
      int v, guard = 0;
      do {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.ctr + 32 + tile) : "memory");
        if (++guard > (1 << 24)) asm volatile("trap;");
      } while (v <= e);
      if (dbg) dbg[6] = (unsigned long long)(clk() - c0);
    }
    __syncwarp(); asm volatile("bar.arrive 2, 160;" ::: "memory");
    __syncwarp(); cluster_wait_acq();
    return;
  }
  if (warp < 4) {
    if (C::RING && warp == 1) {
      if (lane == 0) {
        const uint64_t pw = pol_first(), px = pol_last();
#pragma unroll 1
        for (int p = C::NSL; p < NP; ++p) {
          mbar_wait(emp + 8 * (p - C::NSL), 0);
          issue_s<BN, NK, TT, NST, E>(&tmx, &tmh, a, base, bars, p, rt, tt, s, h, pw, px);
        }
      }
      __syncwarp();
    }
    __syncwarp(); cluster_wait_acq();
    return;
  }
  const int w = warp - 4, g = lane >> 2, t = lane & 3, ct = tid - 128;
  float acc[BN / 2];
#pragma unroll
  for (int i = 0; i < BN / 2; ++i) { acc[i] = 0.f; fence_reg(acc[i]); }
  float acco[BN / 4];
#pragma unroll
  for (int i = 0; i < BN / 4; ++i) { acco[i] = 0.f; fence_reg(acco[i]); }
  const uint32_t peer = (uint32_t)((bid & 1) ^ 1);
  const uint32_t rbp = mapa(base + (uint32_t)C::RECV_OFF, peer), rmp = mapa(rbar, peer);
  constexpr int JH = C::JH;
  constexpr int PF0 = E ? 1 : 0, PF1 = E ? NK - 1 : NK - 2;
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    mbar_wait(bars + 8 * i, 0);
    if (dbg && tid == 128 && i == 0) dbg[2] = (unsigned long long)(clk() - c0);
    if (dbg && tid == 128 && i == NP - 1) dbg[3] = (unsigned long long)(clk() - c0);
    const int sl = i % C::NSL;
    const uint32_t sw = base + (uint32_t)(sl * C::WB), sx = base + (uint32_t)(C::X_OFF + sl * C::XB);
    wg_fence();
    if (i >= PF0 && i <= PF1) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint64_t db = desc_sw128(sx + kk * 32);
        wgmma_ss<BN>(acc, desc_sw128(sw + kk * 32), db);
        wgmma_ss<BN>(acc, desc_sw128(sw + 8192 + kk * 32), db);
      }
    } else {
      mma_own<BN>(acco, sw, sx + (uint32_t)(h * C::XH));
    }
    wg_commit();
    if (i == PF1) {
      wg_wait<0>();
#pragma unroll
      for (int k = 0; k < BN / 2; ++k) fence_reg(acc[k]);
      if (C::RING && i >= 1 && i - 1 < NP - C::NSL && lane == 0) mbar_arrive(emp + 8 * (i - 1));
      float snd[4 * JH];
      if (h == 0) {
#pragma unroll
        for (int k = 0; k < 4 * JH; ++k) snd[k] = acc[4 * JH + k];
      } else {
#pragma unroll
        for (int k = 0; k < 4 * JH; ++k) snd[k] = acc[k];
      }
      cluster_wait_acq();
#pragma unroll
      for (int jj = 0; jj < JH; ++jj)
        st_async_v4(rbp + (uint32_t)((jj * 128 + ct) * 16), snd[4 * jj], snd[4 * jj + 1], snd[4 * jj + 2], snd[4 * jj + 3], rmp);
      if (dbg && tid == 128) dbg[11] = (unsigned long long)(clk() - c0);
    } else if (C::RING && i >= 1 && i - 1 < NP - C::NSL) {
      wg_wait<1>();
      if (lane == 0) mbar_arrive(emp + 8 * (i - 1));
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < BN / 4; ++i) fence_reg(acco[i]);
  if (dbg && tid == 128) dbg[4] = (unsigned long long)(clk() - c0);
  const int j0 = h * JH;
  float kept[4 * JH];
  if (h == 0) {
#pragma unroll
    for (int i = 0; i < 4 * JH; ++i) kept[i] = acc[i] + acco[i];
  } else {
#pragma unroll
    for (int i = 0; i < 4 * JH; ++i) kept[i] = acc[4 * JH + i] + acco[i];
  }
  if (ct == 0) mbar_expect_tx(rbar, (uint32_t)(JH * 128 * 16));
  mbar_wait_cl(rbar, 0);
#pragma unroll
  for (int jj = 0; jj < JH; ++jj) {
    const float4 v = ld_sh_v4(base + (uint32_t)(C::RECV_OFF + (jj * 128 + ct) * 16));
    kept[4 * jj] += v.x; kept[4 * jj + 1] += v.y; kept[4 * jj + 2] += v.z; kept[4 * jj + 3] += v.w;
  }
  if (dbg && ct == 0) dbg[5] = (unsigned long long)(clk() - c0);
  asm volatile("bar.sync 2, 160;" ::: "memory");
#pragma unroll
  for (int jj = 0; jj < JH; ++jj)
""",
    _CU_f32_2.replace('stg', 'base').replace('PH', 'tt').replace("""
}""", """
  if (dbg && ct == 0) { dbg[7] = (unsigned long long)(clk() - c0); dbg[8] = gtime(); }
#endif
}"""),
    """template <int BN, int NK, int TT, int NST, int E>
""",
    _CU_launch_p.replace('PCfg', 'CfgS').replace(""" }

""", """
""").replace(', args', ', th, args').replace(' : 0)', '').replace('(ZM == 6 ? ', '').replace('flags, 0, 0u, 0u, 0u, 0u', '(int)q[3], (int)q[4]').replace('nullptr, ', '').replace(""",
            reinterpret_cast""", """,
             reinterpret_cast""").replace('Args', 'ArgsS').replace("""    e = cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared);
    if (e != cudaSuccess) return 1100 + (int)e;
""", '').replace('ZM, OPT', 'TT, NST, E').replace('rtp', 'rts').replace("""
  auto""", """
  static int nsm = 0;
  if (!nsm) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
      return 907;
  }
  if (C::NCOMP + C::NZ > nsm) return 908;
  auto""").replace("""
                     (flags & 2048) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : (flags & 32768) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     """, ' prom, ').replace('enc(&', 'enc(k ? &th : &').replace(')BN', ')(k ? BN / 2 : BN)').replace("""tm;
  """, """tm, th;
  for (int k = 0; k < 2; ++k) """).replace("""
  CUtensorMap""", """
  const CUtensorMapL2promotion prom = m > 128 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
  CUtensorMap""").replace('* BN)', '* TT)').replace('> 2 ', '> BN ').replace('], flags = (int)q[3', '').replace('NK>', 'NK, TT, NST>').replace('launch_p', 'launch_rts'),
    _CU_r11rtm_run.replace('r11rtm', 'u30rs').replace("""16,true,8,8,false>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 5: TORCH_CHECK(m == 1, "rr_scalar: m 1"); rc = u30rs::rs1::rr_scalar((int64_t)W.data_ptr(), (int64_t)x.data_ptr(), (int64_t)out.data_ptr(), m, (int64_t)s, 0); break;
    case 100: rc = u30rs::ms::launch<1,3,0>(reinterpret_cast<const uint8_t*>(W.data_ptr()), x.data_ptr(), out.data_ptr<float>(), m, q + 8, s); break;
    case 84: rc = u30rs::fi::launch<16,4,0,6,1,0,0,0,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 85: rc = u30rs::fi::launch<32,4,0,6,1,0,0,0,1""", '0').replace('sk::launch<1', 'launch_rts<128,8').replace(' 4', ' 519').replace('rt::launch<32,4,0,6,1', 'launch_rts<128,8,2,5').replace(' 1', ' 517').replace('rt::launch<16,4,0,6,1', 'launch_rts<64,8,2,0').replace(' 0:', ' 515:').replace("""
  for (size_t i = 0; i < p.size() && i < 8; ++i) q[8 + i] = p[i];""", '').replace(' 7', ' 15'),
])
_U30RS_HOST = ""
# ---- lane u30ml (core sha256 b2615d4daf817ab1, probe sha256 7291fab7c0575c66)

U30ML_CTILE = 6144

U30ML_BN = 128

def _u30ml_al(v, a=256):
    return (v + a - 1) // a * a

def U30ML_PACK(w, layer, n, variant):
    if (variant, layer) not in ((2, "qkv_gate"), (5, "pooler")):
        raise ValueError("u30ml: (variant, layer) must be (2, qkv_gate) or (5, pooler)")
    W = w[layer].contiguous()
    N, K = W.shape
    if n != N or K % 64:
        raise ValueError("u30ml: shape")
    if variant == 2:
        if (N, K) not in m8_RS:
            raise ValueError("u30ml: no S7-RS split for this shape")
        P, mode = 3, 2
        kr = m8_kranges_s7(K // 64, *m8_RS[(N, K)])
    else:
        if (N, K) not in m8_RSP5:
            raise ValueError("u30ml: no mode-5 split for this shape")
        P, mode = 2, 5
        kr = m8_kranges(K // 64, *m8_RSP5[(N, K)])
    enc = m8_encode(W)
    if enc.bits_per_weight > 12.6:
        raise ValueError("u30ml: weights not 12-bit encodable")
    pblk, pbytes, nkmax, _x = m8_patch2(enc, W.view(torch.int16), P, kr, mode)
    if pbytes > 16384 or pbytes % 16 or 8 * nkmax * 16 > pbytes:
        raise ValueError("u30ml: patch blocks")
    data = enc.data.contiguous().view(torch.uint8).view(-1)
    pb = pblk.contiguous().view(torch.uint8).view(-1)
    off_patch = data.numel()
    off_ws = _u30ml_al(off_patch + pb.numel())
    ws_bytes = m8_ws_bytes(N, P, U30ML_BN)
    off_flag = _u30ml_al(off_ws + ws_bytes)
    Wp = torch.zeros(off_flag + 4096, dtype=torch.uint8, device=W.device)
    Wp[:off_patch] = data
    Wp[off_patch:off_patch + pb.numel()] = pb
    bn = U30ML_BN
    sb = bn * 128 + 2 * U30ML_CTILE
    recv = bn * 256
    fixed = 1024 + recv + pbytes + 40
    st = min((232448 - 1024 - recv - 16384 - 512) // (sb + 16), 8) & ~1
    smem = fixed + st * (sb + 16)
    if not (2 <= st and smem <= 232448):
        raise ValueError("u30ml: smem")
    grid = (N // 128) * (7 if mode == 2 else 2 * P)
    tw = enc.tword
    q = [0, N, K, P, st, smem, grid, 0, tw - (1 << 64) if tw >= (1 << 63) else tw, off_patch, pbytes, nkmax,
         off_ws, off_flag]
    for g in range(4):
        if g < len(kr):
            lo, hi, c0, c1 = kr[g]
            q.append(lo | (hi << 8) | (c0 << 16) | (c1 << 24))
        else:
            q.append(0)
    q.append(mode)
    return Wp, q
_U30ML_SRC = "".join([
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>

namespace u30ml {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCM8_NO_SM90A_4,
    _CU_smem_u32_2,
    _CU_gtime_2,
    _CU_mbar_init_p_3,
    _CU_mbar_arrive_if,
    _CU_mbar_wait_10,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_st_async_v4_2,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCM8_NO_SM90A_5,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCM8_NO_SM90A_6,
    _CU_wg_wait,
    _CU_OKCM8_NO_SM90A_7,
    _CU_fence_reg,
    _CU_reg_dec,
    _CU_named_sync_2,
    _CU_ld_sh_v4_2,
    _CU_st_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_st_gl_v4,
    _CU_st_gl_f4,
    _CU_desc_sw128,
    _CU_prmt,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_dec8_2,
    _CU_dec_block,
    _CU_fix_one,
    _CU_wgmma_rs,
    _CU_wgmma_ss,
    _CU_OKCM8_NO_SM90A_8,
    """
""",
    _CU_Args_3,
    """template <int BN, int SS>
""",
    _CU_Cfg.replace("""

""", """


"""),
    """template <int BN, int SS, int MODE>
__global__ void __launch_bounds__(384, 1)
""",
    _CU_m8k_rs,
    _CU_OKCM8_NO_SM90A_3,
    _CU_cta_2,
    _CU_named_sync,
    _CU_mbar_init_p_2,
    _CU_mbar_wait_5,
    _CU_fl,
    _CU___ballot_sync,
    _CU_src_2,
    _CU_mbar_wait_3,
    _CU_mbar_wait_4,
    _CU_ld_sh_u4,
    _CU_ld_sh_u4_3,
    _CU_t128,
    _CU_st_async_v4_3,
    _CU_mbar_wait_6,
    _CU_mbar_wait_13,
    _CU_v0,
    _CU_ld_sh_v4_3,
    _CU___threadfence_2,
    _CU_stmatrix_x2_trans_2,
    _CU_st_gl_v4_2,
    """template <int BN, int SS, int MODE>
__global__ void __launch_bounds__(384, 1)
""",
    _CU_m8k_rs5,
    _CU_OKCM8_NO_SM90A_3.replace("""= r;
  """, """= rk;
    if (MODE == 5) { rt = (int)(blockIdx.x >> 2); p = r; }
  """).replace("""r_;
  const""", """r_;
  const int rk = MODE == 4 ? (r & 1) : MODE == 5 ? (int)((blockIdx.x >> 1) & 1u) : r;
  const"""),
    _CU_cta_2,
    _CU_named_sync,
    _CU_mbar_init_p_4,
    _CU_fl,
    _CU___ballot_sync,
    _CU_src_2,
    _CU_mbar_wait_14,
    _CU_ld_sh_u4_3,
    _CU_t128_2,
    _CU_mbar_wait_13,
    _CU_v0_3,
    _CU_ld_sh_v4,
    _CU_st_async_v4_4,
    _CU___threadfence_2,
    _CU_stmatrix_x2_trans_2,
    _CU_st_gl_v4_2,
    _CU_CUresult_2,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int BN, int SS>
""",
    _CU_launch_4.replace(' : m8k<BN, SS>', '').replace(' mode == 2 ? m8k_rs', ' m8k_rs').replace("""
  auto""", """
  if (mode != 2 && mode != 5) return 901;
  auto"""),
    """#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void u30ml_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK((variant == 2 || variant == 5) && p.size() >= 19 && p[18] == variant, "u30ml: variant / params");
  long long q[40];
  for (int i = 0; i < 40; ++i) q[i] = i < (int)p.size() ? p[i] : 0;
  const uintptr_t b = reinterpret_cast<uintptr_t>(W.data_ptr());
  q[0] = (long long)x.size(0);
  q[7] = 0;
  q[9] = (long long)(b + (uintptr_t)p[9]);
  q[12] = (long long)(b + (uintptr_t)p[12]);
  q[13] = (long long)(b + (uintptr_t)p[13]);
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  const int rc = u30ml::launch<128, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s);
  TORCH_CHECK(rc == 0, "u30ml_run rc ", rc);
}
""",
])
_U30ML_HOST = ""
# ---- lane u30sb (core sha256 d19ce01be9d9d9cf, probe sha256 d7ba924eff740f35)

U30SB_P, U30SB_D, U30SB_E = 1, 2, 0

U30SB_CTILE = 6144

def _u30sb_so_pack(enc, P, kr, grid):
    """enc.data [N/64][KB][6144] -> [nbmax][grid][2][6144] uint8 (mode 0 roles: CTA c = (tile c >> 1, rank c & 1))."""
    KB = enc.K // 64
    d = enc.data.view(enc.N // 64, KB, U30SB_CTILE)
    roles, nbmax = [], 0
    for c in range(grid):
        gp, rr = c >> 1, c & 1
        rt, p = gp // P, gp % P
        lo, hi, c0, c1 = kr[p]
        nk = [(c0 - lo) if rr == 0 else (hi - c0), (c1 - lo) if rr == 0 else (hi - c1)]
        nbmax = max(nbmax, max(nk))
        roles.append((rt, rr, lo, hi, nk))
    out = torch.zeros((nbmax, grid, 2, U30SB_CTILE), dtype=torch.uint8, device=enc.data.device)
    for c, (rt, rr, lo, hi, nk) in enumerate(roles):
        for h in range(2):
            if nk[h] == 0:
                continue
            i = torch.arange(nk[h], device=enc.data.device)
            kb = (lo + i) if rr == 0 else (hi - 1 - i)
            out[: nk[h], c, h] = d[2 * rt + h, kb]
    return out.view(-1)

def U30SB_PACK(w, layer, n, variant):
    if layer != "unpooler" or n != 8192 or variant != 128:
        raise ValueError("u30sb: unpooler, variant 128 only")
    W = w["unpooler"].contiguous()
    N, K = W.shape
    if (N, K) != (8192, 4096):
        raise ValueError("u30sb: shape")
    enc = m8_encode(W)
    if enc.bits_per_weight > 12.6:
        raise ValueError("u30sb: weights not 12-bit encodable")
    kr = m8_kranges(K // 64, U30SB_P, U30SB_D, U30SB_E)
    pblk, pbytes, nkmax, _x = m8_patch2(enc, W.view(torch.int16), U30SB_P, kr, 0)
    if pbytes > 16384 or pbytes % 16:
        raise ValueError("u30sb: patch blocks")
    grid = (N // 128) * 2 * U30SB_P
    so = _u30sb_so_pack(enc, U30SB_P, kr, grid)
    Wp = torch.cat([so, pblk.contiguous().view(torch.uint8)]).contiguous()
    bn = 128
    sb = bn * 128 + 2 * U30SB_CTILE
    recv = bn * 256
    fixed = 1024 + recv + pbytes + 24
    st = min((232448 - 1024 - recv - 16384 - 512) // (sb + 16), 8) & ~1
    smem = fixed + st * (sb + 16)
    if not (2 <= st and smem <= 232448):
        raise ValueError("u30sb: smem")
    tw = enc.tword
    q = [0, N, K, U30SB_P, st, smem, grid, 0, tw - (1 << 64) if tw >= (1 << 63) else tw, so.numel(), pbytes, nkmax,
         0, 0]
    for g in range(4):
        if g < len(kr):
            lo, hi, c0, c1 = kr[g]
            q.append(lo | (hi << 8) | (c0 << 16) | (c1 << 24))
        else:
            q.append(0)
    q.append(0)                                                  # mode 0
    return Wp, q
_U30SB_SRC = "".join([
    """#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>

namespace u30sb {

""",
    _CU___CUDA_ARCH__,
    _CU_OKCM8_NO_SM90A_4,
    _CU_smem_u32_2,
    _CU_gtime_2,
    _CU_mbar_init_p_3,
    _CU_mbar_arrive_if,
    _CU_mbar_wait_10,
    _CU_pol_first,
    _CU_pol_last,
    _CU_bulk_g2s_p,
    _CU_mapa,
    _CU_cluster_arrive_rlx,
    _CU_cluster_wait_acq,
    _CU_st_async_v4_2,
    """__device__ __forceinline__ void wg_fence() {
""",
    _CU_OKCM8_NO_SM90A_5,
    """__device__ __forceinline__ void wg_commit() {
""",
    _CU_OKCM8_NO_SM90A_6,
    _CU_wg_wait,
    _CU_OKCM8_NO_SM90A_7,
    _CU_fence_reg,
    _CU_reg_dec,
    _CU_named_sync_2,
    _CU_ld_sh_v4_2,
    _CU_st_sh_v4_2,
    _CU_ld_sh_u4_2,
    _CU_st_gl_v4,
    _CU_st_gl_f4,
    _CU_desc_sw128,
    _CU_prmt,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_dec8_2,
    _CU_dec_block,
    _CU_fix_one,
    _CU_wgmma_rs,
    _CU_wgmma_ss,
    _CU_OKCM8_NO_SM90A_8,
    """
""",
    _CU_Args_3,
    """template <int BN, int SS>
""",
    _CU_Cfg,
    """template <int BN, int SS>
__global__ void __launch_bounds__(384, 1)
""",
    _CU_m8k,
    _CU_OKCM8_NO_SM90A.replace(""");
      tma2d_p""", """);
      }
      tma2d_p""").replace('w1 + (size_t)kb *', 'ws_ +').replace("""pw, l0);
      if (i """, """pw, l0);
        if (i """).replace('w0 + (size_t)kb * C::CTILE', 'ws_').replace(""");
      if (""", """);
      const uint8_t* ws_ = a.Wc + ((size_t)i * gridDim.x + blockIdx.x) * 2 * C::CTILE;
      if (i < nk0 && i < nk1) {
        bulk_g2s_p(sd + C::XT, ws_, 2 * C::CTILE, fb, pw, l0);
      } else {
        if (""").replace(""" 0;
    """, """ 0);
    """).replace("""{
    const bool l0 = """, '&& (').replace("""if (warp > 8) {
    named_sync(1, 384);
    reg_dec<40>();
    cluster_arrive_rlx();
    return;
  }
  if""", """{
    const bool l0 ="""),
    _CU_cta_2,
    _CU_named_sync.replace('if (OKCM8_AB != 1) ', """}
      """).replace('w1 + (size_t)kb *', 'ws_ +').replace(""";
      if (OKCM8_AB != 2 && i < nk1""", """;
      if (i < nk1""").replace(""" l0);
      if (i""", """ l0);
        if (i""").replace('w0 + (size_t)kb * C::CTILE', 'ws_').replace('& i', """& i < nk1) {
        bulk_g2s_p(sd + C::XT, ws_, 2 * C::CTILE, fb, pw, l0);
      } else {
        if (i""").replace('OKCM8_AB != 2', 'i < nk0').replace(""");
      if (""", """);
      const uint8_t* ws_ = a.Wc + ((size_t)i * gridDim.x + blockIdx.x) * 2 * C::CTILE;
      if (""").replace(')),', '),').replace("""
                                                                     """, ' ').replace(') + (OKCM8_AB == 2 ? 0 :', ' +').replace('(OKCM8_AB == 1 ? 0 : ', ''),
    _CU_mbar_init_p,
    _CU_mbar_wait_11,
    _CU___ballot_sync,
    _CU_src_2,
    _CU_mbar_wait_3,
    _CU_mbar_wait_4,
    _CU_ld_sh_u4,
    _CU_ld_sh_u4_3,
    _CU_t128,
    _CU_st_async_v4_3,
    _CU_mbar_wait_12,
    _CU_st_sh_v4,
    _CU___threadfence,
    _CU_stmatrix_x2_trans_2,
    """#pragma unroll 1
    for (int c = t128; c < ntok * 8; c += 128)
      st_gl_v4(outp + (size_t)(c >> 3) * a.N + (c & 7) * 8, ld_sh_u4(stg + (uint32_t)((c >> 3) * C::SROW + (c & 7) * 16)));
  }
  if (OKCM8_ST && t128 == 0) dbg[11] = gtime();
#endif
}


""",
    _CU_CUresult_2,
    _CU_get_encode,
    _CU_CUDART_VERSION,
    """template <int BN, int SS>
""",
    _CU_launch_4.replace('mode == 5 ? 2 : mode == 2 ? 1 : ', '').replace(' mode == 5 ? m8k_rs5<BN, SS, 5> : mode == 2 ? m8k_rs<BN, SS, 2> :', '').replace("""
  auto""", """
  if (mode != 0) return 907;
  auto"""),
    """#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void u30sb_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(variant == 128, "u30sb: variant 128 only");
  long long q[40];
  for (int i = 0; i < 40; ++i) q[i] = i < (int)p.size() ? p[i] : 0;
  q[0] = (long long)x.size(0);
  q[9] = (long long)(reinterpret_cast<uintptr_t>(W.data_ptr()) + (uintptr_t)p[9]);
  cudaStream_t s = c10::cuda::getCurrentCUDAStream();
  const int rc = u30sb::launch<128, 0>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s);
  TORCH_CHECK(rc == 0, "u30sb_run rc ", rc);
}
""",
])
_U30SB_HOST = ""
# ---- lane ttm9 (core sha256 bda4657773ba86b2, probe sha256 5477cc9c80ed92d9)


TTM9_VARIANTS = (0, 1)

def _ttm9_pack(W, bn):
    N, K = W.shape
    v = W.contiguous().view(N // bn, bn, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    row = torch.arange(bn, device=W.device)
    idx = torch.arange(8, device=W.device)[None, :] ^ (row[:, None] % 8)
    return v[:, :, row[:, None], idx, :].contiguous().view(-1)

def TTM9_PACK(w, layer, n, variant):
    if layer != "pooler" or n != 4096 or variant not in TTM9_VARIANTS:
        raise ValueError("ttm9: pooler only")
    W = w["pooler"]
    if tuple(W.shape) != (4096, 8192) or W.dtype != torch.bfloat16:
        raise ValueError("ttm9: pooler weight must be bf16 [4096, 8192]")
    bn, kps, m = 128, 1, 256
    stages = (232448 - 1088) // (kps * (8192 + bn * 128) + 16)
    smem = 1088 + stages * (kps * (8192 + bn * 128) + 16)
    return _ttm9_pack(W, bn), [m, n, W.shape[1], 1, stages, smem, (n // bn) * ((m + 63) // 64), 0, (m + 63) // 64]
_TTM9_SRC = "".join([
    """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ unsigned long long ttm9_stamps[1024 * 4];
__device__ __forceinline__ unsigned long long ttm9_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
namespace ttm9 {

""",
    _CU_smem_u32_2,
    _CU_mbar_init,
    _CU_mbar_arrive,
    _CU_mbar_wait_9.replace(""""
      :""", '" :'),
    _CU_pol_first,
    _CU_pol_last,
    _CU_pol_normal,
    _CU_bulk_g2s,
    _CU_cluster_rank,
    _CU_mapa,
    _CU_st_cl_f32,
    _CU___CUDA_ARCH__,
    _CU_OKCWG_NO_SM90A.replace('OKCWG', 'TTM9'),
    _CU_wg_wait,
    """#if !TTM9_NO_SM90A
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
#endif
}
""",
    _CU_named_sync_2,
    _CU_fence_reg,
    """#ifndef TTM9_SETMAXNREG
#define TTM9_SETMAXNREG 0
#endif
""",
    _CU_reg_dealloc,
    """#if !TTM9_NO_SM90A
  if constexpr (TTM9_SETMAXNREG && NWG == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n" ::: "memory");
#endif
}
""",
    _CU_reg_alloc,
    """#if !TTM9_NO_SM90A
  if constexpr (TTM9_SETMAXNREG && NWG == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n" ::: "memory");
#endif
}
""",
    _CU_desc_sw128,
    _CU_gtime,
    _CU_wgmma_3,
    _wgmma_specs('wgmma', 'TTM9_NO_SM90A', (72, 128)),
    _CU_Args,
    """template <int NWG, int BN, int KPS, int NA>
""",
    _CU_Cfg_3,
    _CU_mbar_arrive_if,
    _CU_cluster_arrive_relaxed,
    _CU_cluster_wait_acq,
    _CU_st_cl_v4,
    _CU_ld_sh_u4_2,
    _CU_pack_bf16,
    _CU_stmatrix_x2_trans,
    _CU_st_async_v4,
    _CU_st_sh_v4f,
    _CU_mbar_wait_cl_2.replace(""""
      :""", '" :'),
    _CU_gbase_flag,
    _CU_st_gl_v4,
    """__device__ __forceinline__ float4 ld_sh_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}



__device__ __forceinline__ void stm_n(uint32_t addr,uint32_t a,uint32_t b){
  asm volatile("stmatrix.sync.aligned.m8n8.x2.shared.b16 [%0], {%1,%2};"::"r"(addr),"r"(a),"r"(b):"memory");
}
__device__ __forceinline__ void tstore(const void* tm,uint32_t src,int c,int r){
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1,%2}], [%3];"::"l"(tm),"r"(c),"r"(r),"r"(src):"memory");
}
template <int NWG, int BN, int KPS, int NA, int OPT>
__global__ void __launch_bounds__((NWG+1)*128,1)
orient(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const Args a) {
#if TTM9_NO_SM90A
  asm volatile("trap;");
#else
  static_assert(NWG==1 && NA==1 && BN>=64 && BN%8==0);
  constexpr int AB=8192, BB=BN*128, SB=KPS*(NWG*AB+BB);
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base=smem_u32(smem), bars=base+a.stages*SB;
  const int tid=threadIdx.x, lane=tid&31;
  const int wg=__shfl_sync(0xffffffff,tid>>7,0);
  const int mt=blockIdx.x%a.TS, nt=blockIdx.x/a.TS;
  const int tok0=mt*(NWG*64), col0=nt*BN;
  unsigned long long* dbg=a.dbg?a.dbg+blockIdx.x*8:nullptr;
  if constexpr(OPT&16) { if(tid==0) ttm9_stamps[blockIdx.x*4+0]=ttm9_gt(); }
  const int n0=(OPT&1)?(a.stages<a.KB/KPS?a.stages:a.KB/KPS):0;
  if(tid==0){
    if(dbg)dbg[0]=gtime();
    for(int i=0;i<a.stages;i++){mbar_init(bars+i*8,1);mbar_init(bars+(a.stages+i)*8,4*NWG);}
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
    if constexpr(OPT&1) {
      const uint64_t px=(OPT&8)?pol_first():pol_last(),pw=(OPT&2)?pol_first():((OPT&4)?pol_normal():pol_last());
      for(int st=0;st<n0;st++){
        const int kb=st*KPS;
        const uint32_t sd=base+st*SB, fb=bars+st*8;
        mbar_expect_tx(fb,SB);
        bulk_g2s(sd+NWG*KPS*AB,a.Wp+((size_t)nt*a.KB+kb)*BB,KPS*BB,fb,pw);
#pragma unroll
        for(int j=0;j<KPS;j++)
#pragma unroll
          for(int g=0;g<NWG;g++)tma2d(sd+(g*KPS+j)*AB,&tmx,(kb+j)*64,tok0+g*64,fb,px);
      }
    }
  }
  if(tid==32 && !(OPT&1))asm volatile("prefetch.tensormap [%0];"::"l"(&tmx):"memory");
  __syncthreads();
  if(wg==0){
    if(tid==0){
      const uint64_t px=(OPT&8)?pol_first():pol_last(),pw=(OPT&2)?pol_first():((OPT&4)?pol_normal():pol_last());
      int st=0;unsigned ph=0;
      if constexpr(OPT&1) { st=n0%a.stages; ph=(n0==a.stages)?1u:0u; }
      for(int kb=n0*KPS;kb<a.KB;kb+=KPS){
        mbar_wait(bars+(a.stages+st)*8,ph^1);
        const uint32_t sd=base+st*SB, fb=bars+st*8;
        mbar_expect_tx(fb,SB);
        bulk_g2s(sd+NWG*KPS*AB,a.Wp+((size_t)nt*a.KB+kb)*BB,KPS*BB,fb,pw);
#pragma unroll
        for(int j=0;j<KPS;j++)
#pragma unroll
          for(int g=0;g<NWG;g++)tma2d(sd+(g*KPS+j)*AB,&tmx,(kb+j)*64,tok0+g*64,fb,px);
        if(++st==a.stages){st=0;ph^=1;}
      }
    }
    return;
  }
  float acc[BN/2];
#pragma unroll
  for(int j=0;j<BN/2;j++){acc[j]=0.f;fence_reg(acc[j]);}
  int st=0;unsigned ph=0,pst=0;
  for(int kb=0;kb<a.KB;kb+=KPS){
    mbar_wait(bars+st*8,ph);
    if constexpr(OPT&16) { if(tid==128 && (kb==0 || kb+KPS>=a.KB)) ttm9_stamps[blockIdx.x*4+(kb==0?1:2)]=ttm9_gt(); }
    const uint32_t sd=base+st*SB;
    const uint64_t da=desc_sw128(sd+(wg-1)*KPS*AB),db=desc_sw128(sd+NWG*KPS*AB);
    wg_fence();
#pragma unroll
    for(int j=0;j<KPS;j++)
#pragma unroll
      for(int kk=0;kk<4;kk++)wgmma<BN>(acc,da+((j*AB+kk*32)>>4),db+((j*BB+kk*32)>>4));
    wg_commit();wg_wait<1>();
    if(kb>0)mbar_arrive_if(bars+(a.stages+pst)*8,lane==0);
    pst=st;
    if(++st==a.stages){st=0;ph^=1;}
  }
  wg_wait<0>();
  if(dbg && tid==128)dbg[2]=gtime();

  named_sync(1, NWG*128);
  const int cw=wg-1, ci=(tid-128)&127;
  const int sr=(ci>>5)*16+(lane&15);
  const uint32_t stage=base+cw*64*BN*2;
#pragma unroll
  for(int j=0;j<(BN/64)*8;j++){
    const uint32_t dst=stage+(j/8)*8192+sr*128+(((j%8)^(sr&7))*16);
    stm_n(dst,pack_bf16(acc[4*j],acc[4*j+1]),pack_bf16(acc[4*j+2],acc[4*j+3]));
  }
  const int row=tok0+cw*64+(ci>>5)*16+(lane>>2), col=col0+(lane&3)*2;
  __nv_bfloat16* out=(__nv_bfloat16*)a.out;
#pragma unroll
  for(int j=(BN/64)*8;j<BN/8;j++){
    uint32_t lo=pack_bf16(acc[4*j],acc[4*j+1]);
    uint32_t hi=pack_bf16(acc[4*j+2],acc[4*j+3]);
    if(row<a.m)asm volatile("st.global.u32 [%0],%1;"::"l"(out+(size_t)row*a.N+col+j*8),"r"(lo):"memory");
    if(row+8<a.m)asm volatile("st.global.u32 [%0],%1;"::"l"(out+(size_t)(row+8)*a.N+col+j*8),"r"(hi):"memory");
  }
  asm volatile("fence.proxy.async.shared::cta;":::"memory");
  named_sync(2+cw,128);
  if(ci==0){
#pragma unroll
    for(int j=0;j<BN/64;j++)tstore(&tmo,stage+j*8192,col0+j*64,tok0+cw*64);
    asm volatile("cp.async.bulk.commit_group;":::"memory");
    asm volatile("cp.async.bulk.wait_group 0;":::"memory");
  }
  if(dbg && tid==128)dbg[5]=gtime();
  if constexpr(OPT&16) { if(tid==128) ttm9_stamps[blockIdx.x*4+3]=ttm9_gt(); }
#endif
}
""",
    _CU_CUresult,
    _CU_get_encode,
    _CU_CUDART_VERSION_2,
    """template<int NWG,int BN,int KPS,int NA=1,int OPT=0>
int launch(const void* wp,const void* x,void* out,const long long* p,cudaStream_t stream){
  static EncodeTiledFn enc=get_encode();if(!enc)return 900;
  const int m=p[0],N=p[1],K=p[2],stages=p[4],smem=p[5],ts=(m+64*NWG-1)/(64*NWG);
  if(N%BN || K%(64*KPS) || m<1 || m>256 || stages<2 ||
     smem<1024+stages*(KPS*(NWG*8192+BN*128)+16) || smem>232448)return 901;
  CUtensorMap tm,to;
  cuuint64_t dims[2]={(cuuint64_t)K,(cuuint64_t)m},strides[1]={(cuuint64_t)K*2};
  cuuint32_t box[2]={64,64},es[2]={1,1};
  CUresult r=enc(&tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(x),dims,strides,box,es,
    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  if(r!=CUDA_SUCCESS)return 800+r;
  {
    cuuint64_t odims[2]={(cuuint64_t)N,(cuuint64_t)m},ostr[1]={(cuuint64_t)N*2};
    cuuint32_t obox[2]={64,64};
    r=enc(&to,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,out,odims,ostr,obox,es,
      CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(r!=CUDA_SUCCESS)return 850+r;
  }

  auto kernel=orient<NWG,BN,KPS,NA,OPT>;
  static bool attr=false;if(!attr){cudaError_t e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,232448);if(e!=cudaSuccess)return 1000+e;attr=true;}
  Args a{(const uint8_t*)wp,out,(unsigned long long*)p[7],m,N,K/64,1,stages,0,ts,1,nullptr,nullptr};
  kernel<<<(N/BN)*ts,(NWG+1)*128,smem,stream>>>(tm,to,a);
  return cudaGetLastError();
}
template<int NWG,int BN,int KPS,int NA=1>
int max_clusters(int S,int smem){return 132;}
}


void ttm9_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(p.size() >= 9, "ttm9: params");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2, "ttm9: x");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == x.size(0) &&
              out.size(1) == p[1], "ttm9: out");
  long long q[9];
  for (int i = 0; i < 9; ++i) q[i] = p[i];
  q[0] = x.size(0);
  q[7] = 0;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  int rc = 990;
  switch (variant) {
    case 1: rc = ttm9::launch<1,128,1,1,3>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    case 0: rc = ttm9::launch<1,128,1,1,1>(W.data_ptr(), x.data_ptr(), out.data_ptr(), q, s); break;
    default: break;
  }
  TORCH_CHECK(rc == 0, "ttm9_run: variant ", variant, " rc ", rc);
}
""",
])
_TTM9_HOST = ""

# ---- lane u30un (core sha256 8fd3448edb9898db, probe sha256 0cfe6cd4b6814b94)

U30UN_NS = "u30un"

U30UN_ESC_CAP = 32

U30UN_K = 4096

U30UN_N = 1024

U30UN_LAYOUT = {0: ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31)),
                1: ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3))}

U30UN_INST = [(1, 1, 1, 2, 0, 0, 1024, 8, 1024, 4096, 1, 32, 2, 1, 1, 0, 1)]

U30UN_VAR = {936: (0, None, False)}

U30UN_LOG = []

def _u30un_units(w):
    """BF16 [n, k] -> int32 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order (L3391)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _u30un_i16(v):
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)

def _u30un_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _u30un_bf16_bytes(v):
    """BF16 twin: per lane 4 x int4 of 8 raw values (L3404)."""
    r, c = v.shape[:2]
    words = _u30un_i16(v.view(r, c, 32, 4, 8).permute(0, 1, 3, 2, 4)).contiguous()
    return words.view(torch.uint8).view(r, c, 2048)

def _u30un_c12_bytes(v, dec):
    """12-bit pack (L3409; dec 1 = decodediet code-bit layout of v18d L5905). -> (bytes [r, c, 1536], base, escapes)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = v & 255
    sign = v >> 15
    eh = v >> 8 & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
    base = int(window.argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = torch.tensor(U30UN_LAYOUT[dec][0], device=dev).long()
    pos = torch.tensor(U30UN_LAYOUT[dec][1], device=dev).long()
    code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
    code = _u30un_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
    lo8 = lo.to(torch.uint8)
    data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return data, base, (er, ec, el, ev, xor7)

def _u30un_c12_unpack(data, base, esc, dec):
    """Inverse of _u30un_c12_bytes (L3432), the exactness proof of the pack."""
    r, c = data.shape[:2]
    dev = data.device
    p = data.view(r, c, 3, 32, 16)
    lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
    code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
    nib = torch.tensor(U30UN_LAYOUT[dec][0], device=dev).long()
    pos = torch.tensor(U30UN_LAYOUT[dec][1], device=dev).long()
    d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
    sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
    val = (sg << 15 | base + d << 8).to(torch.int32) | lo
    er, ec, el, ev, xor7 = esc
    val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
    return val

def _u30un_table(base, dec):
    """Decoder constants as one int64 (lo32 = T0, hi32 = T1): L3448 (old table) / v18d L5944 (base * 0x01010101)."""
    if dec:
        return base * 16843009
    t0 = base | base + 1 << 8 | base + 2 << 16 | base + 3 << 24
    t1 = base + 4 | base + 5 << 8 | base + 6 << 16 | base + 7 << 24
    v = t0 | t1 << 32
    return v - 2 ** 64 if v >= 2 ** 63 else v

def _u30un_pack_format(w, fmt, dec):
    """Whole-matrix units of one format, or None if the 12-bit pack is not exact (L3454, FMT 0 / 1 only)."""
    v = _u30un_units(w)
    if fmt == 0:
        return {"data": _u30un_bf16_bytes(v).contiguous(), "t01": 0, "esc": None, "fmt": 0}
    data, base, esc = _u30un_c12_bytes(v, dec)
    if not torch.equal(_u30un_c12_unpack(data, base, esc, dec), v):
        return None
    esc = esc + (torch.zeros_like(esc[0]),)
    return {"data": data, "t01": _u30un_table(base, dec), "esc": esc, "fmt": 1, "base": base, "n_esc": int(esc[0].numel())}

def _u30un_stream(pk, rt, wr, wk, ku, s):
    """Stream-ordered weights + per-warp escape lists for one launch geometry, None if a list overflows (L3485)."""
    data = pk["data"]
    R, C, B = data.shape
    if R % (wr * rt) or C != s * wk * ku:
        return None
    gx = R // (wr * rt)
    nw = wr * wk
    G = gx * s * nw
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    wp = data.view(R * C, B)[idx].contiguous().view(-1)
    esc = torch.full((G, U30UN_ESC_CAP), -1, dtype=torch.int32, device=dev)
    if pk["esc"] is not None and pk["esc"][0].numel():
        er, ec, el, ev, x7, half = pk["esc"]
        bx_e, rem = er // (wr * rt), er % (wr * rt)
        wr_e, j_e = rem // rt, rem % rt
        by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
        wk_e, s_e = rem2 // ku, rem2 % ku
        g_e = (by_e * gx + bx_e) * nw + wk_e * wr + wr_e
        seq = s_e * rt + j_e
        if int(seq.max()) >= (1 << 14) - 1:
            return None
        counts = torch.bincount(g_e, minlength=G)
        if int(counts.max()) > U30UN_ESC_CAP:
            return None
        order = torch.argsort(g_e * (1 << 14) + seq)
        g_s, seq_s = g_e[order], seq[order]
        rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
        reg = ev[order] // 2 + 16 * half[order]
        entry = (seq_s.long() << 18 | el[order].long() << 13 | reg.long() << 8 | (ev[order] % 2).long() << 7
                 | x7[order].long())
        esc[g_s, rank] = _u30un_i32(entry)
    return {"wp": wp, "esc": esc, "t01": pk["t01"], "fmt": pk["fmt"], "G": G,
            "max_esc": int((esc != -1).sum(1).max())}

def _u30un_assemble(sp, inst, n):
    """One uint8 tensor = [stream | pad to 256 | escape lists int32 [G, 32]] and the run() params."""
    fmt, mt, rt, st, red, diag, ntmax, cm, cn, ck, cwr, cwk, cku, cs, dec, lf, op = U30UN_INST[inst]
    sb = sp["wp"].numel()
    off = (sb + 255) // 256 * 256
    eb = sp["esc"].numel() * 4
    W = torch.zeros(off + eb, dtype=torch.uint8, device=sp["wp"].device)
    W[:sb] = sp["wp"]
    W[off:] = sp["esc"].contiguous().view(-1).view(torch.uint8)
    params = [inst, cm, n, U30UN_K, cwr, cwk, cku, cs, int(sp["t01"]), 0, off, eb, sb, sp["G"]]
    return W, params

def _u30un_ext():
    ext = globals().get("R8_EXT", {}).get(U30UN_NS) if isinstance(globals().get("R8_EXT"), dict) else None
    return ext

def _u30un_launch(ext, W, params, x, out):
    getattr(ext, U30UN_NS + "_run")(0, W, x, out, params)

def _u30un_verify(ext, W, params, w_rows, inst):
    """Nathen's plan verification (L3614): every column as a one-hot input must reproduce its weight column exactly,
    then random inputs with a spike row against FP64 at a quarter of the judge tolerance (L3565)."""
    fmt, mt, rt, st, red, diag, ntmax, cm, cn, ck, cwr, cwk, cku, cs, dec, lf, op = U30UN_INST[inst]
    n, k = w_rows.shape
    dev = w_rows.device
    mm = cm or 8 * mt
    got = torch.empty(k // mm, mm, n, dtype=torch.bfloat16, device=dev)
    eye = torch.eye(k, dtype=torch.bfloat16, device=dev).view(k // mm, mm, k)
    for i in range(k // mm):
        _u30un_launch(ext, W, params, eye[i], got[i])
    if not bool(torch.equal(got.view(k, n), w_rows.t().to(torch.bfloat16))):
        return False
    lo = 1 if mt == 1 else 4 * mt + 1
    ms = [cm] if cm else sorted({lo, (lo + 8 * mt) // 2, 8 * mt})
    seed = 11
    gen = torch.Generator(device=dev).manual_seed(seed)
    for m in ms:
        x = torch.randn((m, k), generator=gen, device=dev)
        x[m - 1].zero_()
        x[m - 1, (seed * 131 + m) % k] = 16.0
        x = x.to(torch.bfloat16)
        ref = (x.double() @ w_rows.double().T).to(torch.bfloat16).double()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        _u30un_launch(ext, W, params, x, out)
        diff = out.double() - ref
        rows = diff.norm(dim=1) / torch.maximum(ref.norm(dim=1), 0.1 * ref.norm(dim=1).mean())
        if (not bool(torch.isfinite(out).all()) or float(diff.norm() / ref.norm()) > 0.01 / 4
                or float(rows.max()) > 0.01 or float(rows[m - 1]) > 0.00025):
            return False
    return True

def _u30un_plan(w_rows, inst, n):
    fmt, mt, rt, st, red, diag, ntmax, cm, cn, ck, cwr, cwk, cku, cs, dec, lf, op = U30UN_INST[inst]
    pk = _u30un_pack_format(w_rows, fmt, dec)
    if pk is None:
        U30UN_LOG.append("inst %d: 12-bit pack not exact" % inst)
        return None
    sp = _u30un_stream(pk, rt, cwr, cwk, cku, cs)
    if sp is None:
        U30UN_LOG.append("inst %d: escape list overflow" % inst)
        return None
    W, params = _u30un_assemble(sp, inst, n)
    ext = _u30un_ext()
    if ext is not None and not _u30un_verify(ext, W, params, w_rows, inst):
        U30UN_LOG.append("inst %d: verification failed" % inst)
        return None
    U30UN_LOG.append("inst %d fmt %d max_esc/warp %d n_esc %d" % (inst, fmt, sp["max_esc"], pk.get("n_esc", 0)))
    return W, params

def U30UN_PACK(w, layer, n, variant):
    if layer != "unpooler" or n != U30UN_N or int(variant) not in U30UN_VAR:
        raise ValueError("u30un serves only the unpooler 1024-row slice at m8 (variant 936)")
    i12, i16, force16 = U30UN_VAR[int(variant)]
    w_rows = w[layer][:n].contiguous()
    plan = None if force16 else _u30un_plan(w_rows, i12, n)
    if plan is None and i16 is not None:  # Nathen's whole-matrix BF16 twin (same launch shape, uncompressed)
        plan = _u30un_plan(w_rows, i16, n)
    if plan is None:
        raise ValueError("u30un variant %d: 12-bit pack / escape lists / verification failed" % variant)
    return plan
_U30UN_SRC = "".join([
    _CU_r12rsb.replace('dd_cap2_b_cpssm', 'smtrace').replace('12RSB_CPSS', '9UN_SM').replace("""r12rsb {

""", """u30un {
""").replace(""">

""", """>
#include <vector>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

""").replace("""#include <cuda.h>
""", '').replace("""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#""", '#'),
    _CU_mma.replace(' mma', ' smtrace_mma').replace('R11QKA_D', 'R9UN_SMD'),
    """R9UN_SMD void smtrace_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t hlo = smtrace_prmt(T0, T1, cm);
  const uint32_t hhi = smtrace_prmt(T0, T1, cm >> 16);
  a[0] = smtrace_prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
  a[1] = smtrace_prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
  a[2] = smtrace_prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
  a[3] = smtrace_prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
}

""",
    _CU_dec.replace('prmt', 'smtrace_prmt').replace('dec', 'smtrace_dec_dd').replace("""} }
""", '').replace('R12MDC_OD', 'R9UN_SMD'),
    _CU_r12mdc_sm_decx.replace('r12mdc_sm', 'smtrace').replace('12MDC', '9UN').replace('R11mda', '').replace("""else {
""", """else {
#pragma unroll
    for (int h = 0; h < SmFmt<FMT>::NA; ++h) {
      const int4* u = w + 3 * h;
      const uint32_t t0 = h ? U0 : T0, t1 = h ? U1 : T1;
      if constexpr (DEC == 1) {
        smtrace_dec_dd(u[0].x, u[0].y, u[2].x, t0, A + 16 * h + 0);
        smtrace_dec_dd(u[0].z, u[0].w, u[2].y, t0, A + 16 * h + 4);
        smtrace_dec_dd(u[1].x, u[1].y, u[2].z, t0, A + 16 * h + 8);
        smtrace_dec_dd(u[1].z, u[1].w, u[2].w, t0, A + 16 * h + 12);
      } else {
        smtrace_dec(u[0].x, u[0].y, u[2].x, t0, t1, A + 16 * h + 0);
        smtrace_dec(u[0].z, u[0].w, u[2].y, t0, t1, A + 16 * h + 4);
        smtrace_dec(u[1].x, u[1].y, u[2].z, t0, t1, A + 16 * h + 8);
        smtrace_dec(u[1].z, u[1].w, u[2].w, t0, t1, A + 16 * h + 12);
      }
    }
  }
}

template <int NR>
R9UN_SMD void smtrace_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""").replace("""template <int DEC>
R9UN_SMD void smtrace_decx(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (DEC) ::r12mdc::dd::dec(L0, L1, C, T0, a);
  else smtrace_dec(L0, L1, C, T0, T1, a);
}

""", ''),
    _CU_part_7,
    _CU_Emit_2,
    _CU_DIAG_5,
    _CU_r12mdc_sm_gemv.replace('r12mdc_sm', 'smtrace').replace('R11mda', '').replace("""

    }
""", """
""").replace("""}

    """, """}

    uint32_t my_e = 0xFFFFFFFFu;
    """).replace(""";
      }""", """;
      }
      if (rank == 0) {
        __syncthreads();
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          smtrace_mbar_expect(bar,parts*RT*TV*128u);
        }
      }""").replace("""        smtrace_mbar_expect(bar, parts * RT * TV * 128u);
""", '').replace("""!(OPT & 1)) {
    if constexpr (PUSH""", 'PUSH && !LF').replace(', my_e = 0xFFFFFFFFu', '').replace(' (OPT & 8) ? 4 * MT :', ''),
    _CU_min_12.replace('r12mdc_mt', 'smtrace').replace(""");
    }""", """);
        if(tid==0) {
          const uint32_t parts=RED==2?(uint32_t)((S-1)*NW):(uint32_t)((S-1)*WR);
          smtrace_mbar_expect(bar,parts*RT*TV*128u);
        }
      }
      smtrace_cl_arrive();
    }""").replace("""
      __syncthreads""", """
      }
      if (rank == 0) {
        __syncthreads""").replace("""
      asm volatile("cp.async.wait_group 0;" ::: "memory\"""", """
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        smtrace_mbar_init(bar, 1);
        smtrace_fence_init(""").replace('5', '0').replace('3 || XM', '0 && tid').replace('constexpr (XM =', """constexpr (PUSH && LF) {
      rank = smtrace_rank();
      if (rank =""").replace("""
    smtrace_order_point""", """
    if constexpr (OP) smtrace_order_point(m_arg, outp);
    else smtrace_order_point""").replace('(XM >= 9 ? 32 : 8)', '8').replace('(tg * MT + n)', 'n').replace(' && (XM == 0 || XM == 6 || XM == 9 || XM == 10)', '').replace(') if (XM != 4 || tg == 0', ''),
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point(m, outp);
        } else {
          uint32_t A[RT][NA * 16];
#pragma unroll
          for (int j = 0; j < RT; ++j) smtrace_decode<FMT, DEC>(w[s][j], A[j], T0, T1, U0, U1);
          uint32_t b[MT][8];
""",
    _CU_part_11,
    _CU_b_3.replace("""
          r12mdc_mt_order_point""", """          if (si + ST < KU) load(s, si + ST);
          smtrace_order_point""").replace('if constexpr ((XM == 0 || XM == 6 || XM == 9 || XM == 10)) ', ''),
    _CU_useq_3,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A_2.replace('r12mdc_sm', 'smtrace'),
    _CU_fold_3,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_9,
    _CU_tok_8.replace('r12mdc_mt_store', 'smtrace_store'),
    _CU_tok_4.replace(' + rawbytes', '').replace('dd_cap2_b_cpssm_store', 'smtrace_store'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_2.replace('dd_cap2_b_cpssm', 'smtrace').replace(' + rawbytes', ''),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn.replace('dd_cap2_b_cpssm', 'smtrace'),
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_3.replace('dd_cap2_b_cpssm', 'smtrace'),
    """static int smtrace_smem_optin() {
  static int v = -1;
  if (v < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  }
  return v;
}

""",
    _CU_DIAG_5,
    _CU_r12mdc_sm_launch_t.replace('r12mdc_sm', 'smtrace').replace("""
} }

""", '').replace(' (OPT & 8) ? 4 * MT :', '').replace('OPT', 'DEC, LF, OP'),
    """int smtrace_launch(int inst, int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
              int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  switch (inst) {
    case 0: return smtrace_launch_t<1, 1, 1, 2, 0, 0, 1024, 8, 1024, 4096, 1, 32, 2, 1, 1, 0, 1>(wp, x, out, esc, m, N, K, WR, WK, KU, S, t01, u01, stream, query);
    default: return -99;
  }
}

static const int kInst[1][8] = {
  {1, 1, 8, 1024, 32, 2, 1, 1}};
static const int kNumInst = 1;

}

void u30un_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  (void)variant;
  TORCH_CHECK(p.size() >= 14, "u30un: params");
  const int inst = (int)p[0];
  TORCH_CHECK(inst >= 0 && inst < u30un::kNumInst, "u30un: instance ", inst);
  const int* ci = u30un::kInst[inst];
  const int fmt = ci[0], rt = ci[1], cm = ci[2], cn = ci[3], cwk = ci[4], cku = ci[5], cs = ci[6], cwr = ci[7];
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == at::kByte && W.is_contiguous(), "u30un: W must be a cuda uint8 tensor");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2, "u30un: x");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.dim() == 2, "u30un: out");
  const int m = (int)x.size(0), N = (int)p[2], K = (int)p[3];
  TORCH_CHECK(N == cn && K == 4096 && x.size(1) == K && out.size(0) == m && out.size(1) == N, "u30un: shape");
  TORCH_CHECK(cm ? m == cm : (m >= 1 && m <= 8), "u30un: m ", m, " not served by instance ", inst);
  TORCH_CHECK(p[4] == cwr && p[5] == cwk && p[6] == cku && p[7] == cs, "u30un: cfg");
  const int64_t G = (int64_t)(cn / (cwr * rt * 16)) * cs * cwr * cwk;
  const int64_t nl = fmt ? 3 : 4;
  TORCH_CHECK(p[13] == G && p[12] == G * cku * rt * nl * 512 && p[11] == G * 128 && p[10] >= p[12] &&
              p[10] % 16 == 0 && p[10] + p[11] <= W.numel(), "u30un: W layout");
  const uint8_t* base = W.data_ptr<uint8_t>();
  TORCH_CHECK(((uintptr_t)base % 16) == 0 && ((uintptr_t)x.data_ptr() % 16) == 0, "u30un: alignment");
  const cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const int rc = u30un::smtrace_launch(inst, (int64_t)base, (int64_t)x.data_ptr(), (int64_t)out.data_ptr(),
                                      (int64_t)(base + p[10]), m, N, K, cwr, cwk, cku, cs, p[8], p[9], (int64_t)s, 0);
  TORCH_CHECK(rc == 0, "u30un: launch failed rc ", rc, " inst ", inst);
}
""",
])
_U30UN_HOST = ""
# ---- lane u31m1 (core sha256 cdc5b630bf239e8e, probe sha256 716aecfa8cecc032)
def U31M1_PACK(w, layer, n, variant):
    v = int(variant)
    if 3000 <= v < 4000:
        if layer != "unpooler" or n != 1024:
            raise ValueError("u31m1 ug: unpooler 1024-row slice only")
        return R11MDUJ_PACK(w, layer, n, 2033)
    raise ValueError("u31m1: variant %d" % v)
_U31M1_SRC = "".join([
    _CU_gv.replace('QKA_GV_D', 'MDUJ_UG').replace("""}

""", """}
""").replace("""

R11MDUJ_UG""", """


namespace ug {
R11MDUJ_UG""").replace("""#define R11MDUJ_UG __device__ __forceinline__
""", '').replace("""}
namespace gv""", 'namespace u31m1').replace("""undef R11QKA_K1
#undef R11QKA_K2
""", """include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <type_traits>
#include <vector>
#define R11MDUJ_UG __device__ __forceinline__
"""),
    _CU_dec8f_2.replace('F11_D', 'R11MDUJ_UG'),
    """template <int NW, int WPR, int NA, int EM, int XF>
__global__ void __launch_bounds__(NW * 32, 1) ugk(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                 __nv_bfloat16* __restrict__ out, const uint4* __restrict__ esc,
                                                 int ecap, uint32_t T0) {
  constexpr int KU = 4, K = 4096, UPW = KU / WPR, RPC = NW / WPR;
  static_assert(KU % WPR == 0 && NW % WPR == 0, "ug: geometry");
  extern __shared__ __align__(16) float xs[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row = blockIdx.x * RPC + warp / WPR, part = warp % WPR;
  const size_t ustride = (size_t)1024 * 96;
  const int4* wq = wp + (size_t)row * 96 + lane;
  int4 w[UPW][3];
  auto stage_x = [&]() {
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    for (int c = tid; c < K / 8; c += NW * 32) {
      const uint4 v = __ldg(x4 + c);
      reinterpret_cast<float4*>(xs)[2 * c] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                                                         __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
      reinterpret_cast<float4*>(xs)[2 * c + 1] = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xffff0000u),
                                                             __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xffff0000u));
    }
  };
  uint4 xv2 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (XF == 2) {
    static_assert(K / 8 == NW * 32, "XF 2: one x chunk per thread");
    xv2 = __ldg(reinterpret_cast<const uint4*>(x) + tid);
  }
  constexpr int XCH = (K / 8 + NW * 32 - 1) / (NW * 32);
  uint4 xv3[XCH];
  if constexpr (XF == 3) {
#pragma unroll
    for (int j = 0; j < XCH; ++j) {
      const int c = tid + j * NW * 32;
      xv3[j] = c < K / 8 ? __ldg(reinterpret_cast<const uint4*>(x) + c) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if constexpr (XF == 1) stage_x();
#pragma unroll
  for (int b = 0; b < UPW; ++b)
#pragma unroll
    for (int p = 0; p < 3; ++p) w[b][p] = ldw(wq + (size_t)(part * UPW + b) * ustride + p * 32);
  if constexpr (XF == 0) stage_x();
  if constexpr (XF == 2) {
    reinterpret_cast<float4*>(xs)[2 * tid] = make_float4(__uint_as_float(xv2.x << 16), __uint_as_float(xv2.x & 0xffff0000u),
                                                         __uint_as_float(xv2.y << 16), __uint_as_float(xv2.y & 0xffff0000u));
    reinterpret_cast<float4*>(xs)[2 * tid + 1] = make_float4(__uint_as_float(xv2.z << 16), __uint_as_float(xv2.z & 0xffff0000u),
                                                             __uint_as_float(xv2.w << 16), __uint_as_float(xv2.w & 0xffff0000u));
  }
  if constexpr (XF == 3) {
#pragma unroll
    for (int j = 0; j < XCH; ++j) {
      const int c = tid + j * NW * 32;
      if (c < K / 8) {
        const uint4 q = xv3[j];
        reinterpret_cast<float4*>(xs)[2 * c] = make_float4(__uint_as_float(q.x << 16), __uint_as_float(q.x & 0xffff0000u),
                                                           __uint_as_float(q.y << 16), __uint_as_float(q.y & 0xffff0000u));
        reinterpret_cast<float4*>(xs)[2 * c + 1] = make_float4(__uint_as_float(q.z << 16), __uint_as_float(q.z & 0xffff0000u),
                                                               __uint_as_float(q.w << 16), __uint_as_float(q.w & 0xffff0000u));
      }
    }
  }
  uint4 e = make_uint4(0xffffffffu, 0u, 0u, 0u);
  if constexpr (EM == 0) { if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane); }
  if constexpr (EM == 1) { if (lane == 0) asm volatile("prefetch.global.L2 [%0];" :: "l"(esc + (size_t)row * ecap)); }
  __syncthreads();
  const uint32_t xbase = (uint32_t)__cvta_generic_to_shared(xs);
  const uint32_t xb = xbase + (uint32_t)(lane * 16);
  float acc[NA];
""",
    _CU_part_6,
    """#pragma unroll
  for (int b = 0; b < UPW; ++b) {
    const int u = part * UPW + b;
    const uint32_t xu = xb + (uint32_t)(u * 1024 * 4);
    const uint32_t L0[4] = {(uint32_t)w[b][0].x, (uint32_t)w[b][0].y, (uint32_t)w[b][0].z, (uint32_t)w[b][0].w};
    const uint32_t L1[4] = {(uint32_t)w[b][1].x, (uint32_t)w[b][1].y, (uint32_t)w[b][1].z, (uint32_t)w[b][1].w};
    const uint32_t Cw[4] = {(uint32_t)w[b][2].x, (uint32_t)w[b][2].y, (uint32_t)w[b][2].z, (uint32_t)w[b][2].w};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float f[8];
      dec8f(L0[g], L1[g], Cw[g], T0, f);
      const float4 xa = lds4(xu + (uint32_t)(g * 1024)), xc = lds4(xu + (uint32_t)(g * 1024 + 512));
      acc[0 % NA] = fmaf(f[0], xa.x, acc[0 % NA]); acc[1 % NA] = fmaf(f[1], xa.y, acc[1 % NA]);
      acc[2 % NA] = fmaf(f[2], xa.z, acc[2 % NA]); acc[3 % NA] = fmaf(f[3], xa.w, acc[3 % NA]);
      acc[4 % NA] = fmaf(f[4], xc.x, acc[4 % NA]); acc[5 % NA] = fmaf(f[5], xc.y, acc[5 % NA]);
      acc[6 % NA] = fmaf(f[6], xc.z, acc[6 % NA]); acc[7 % NA] = fmaf(f[7], xc.w, acc[7 % NA]);
    }
  }
#pragma unroll
  for (int i = 1; i < NA; ++i) acc[0] += acc[i];
  float accs = acc[0];
  if constexpr (EM == 1) { if (lane < ecap) e = __ldg(esc + (size_t)row * ecap + lane); }
  if (e.x != 0xffffffffu && (int)(e.x >> 10) / UPW == part) {
    const float xv = ldsf(xbase + e.x * 4u);
    accs = fmaf(__uint_as_float(e.y << 16), xv, accs);
    accs = fmaf(-__uint_as_float(e.z << 16), xv, accs);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) accs += __shfl_xor_sync(0xffffffffu, accs, o);
  if constexpr (WPR == 1) {
    if (lane == 0) out[row] = __float2bfloat16_rn(accs);
  } else {
    float* red = xs + K;
    if (lane == 0) red[warp] = accs;
    __syncthreads();
    if (tid < RPC) {
      float v = 0.f;
#pragma unroll
      for (int q = 0; q < WPR; ++q) v += red[tid * WPR + q];
      out[blockIdx.x * RPC + tid] = __float2bfloat16_rn(v);
    }
  }
}

template <int NW, int WPR, int NA, int EM, int XF>
int ug_launch_t(const int4* wp, const __nv_bfloat16* x, __nv_bfloat16* out, const uint4* esc, int ecap, uint32_t T0,
                int m, cudaStream_t st) {
  constexpr int RPC = NW / WPR, SMEM = 4096 * 4 + NW * 4;
  if (m != 1) return 905;
  auto kern = ugk<NW, WPR, NA, EM, XF>;
  static bool attr = false;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return 3;
    attr = true;
  }
  kern<<<1024 / RPC, NW * 32, SMEM, st>>>(wp, x, out, esc, ecap, T0);
  return cudaGetLastError() == cudaSuccess ? 0 : 4;
}
}

}

void u31m1_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  TORCH_CHECK(W.is_cuda() && W.is_contiguous(), "u31m1: W");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "u31m1: x");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0, "u31m1: x alignment");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int m = (int)x.size(0);
  if (variant >= 3000 && variant < 4000) {
    TORCH_CHECK(W.scalar_type() == at::kByte && x.size(1) == 4096 && out.is_cuda() &&
                    out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(0) == m && out.size(1) == 1024,
                "u31m1 ug: unpooler 1024-row slice");
    TORCH_CHECK(p.size() >= 3 && p[0] > 0 && (p[0] % 16) == 0 && p[1] >= 1 && p[1] <= 32 &&
                    p[0] + 1024 * p[1] * 16 <= W.numel(), "u31m1 ug: params");
    const uint8_t* base = W.data_ptr<uint8_t>();
    const uint32_t T0 = (uint32_t)((unsigned long long)p[2] & 0xffffffffull);
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    cudaStream_t s = st;
    int rc = 990;
    switch ((int)variant) {
      case 3001: rc = u31m1::ug::ug_launch_t<16, 2, 4, 1, 2>(reinterpret_cast<const int4*>(base), xp, op, reinterpret_cast<const uint4*>(base + p[0]), (int)p[1], T0, m, s); break;
      case 3003: rc = u31m1::ug::ug_launch_t<16, 2, 2, 0, 2>(reinterpret_cast<const int4*>(base), xp, op, reinterpret_cast<const uint4*>(base + p[0]), (int)p[1], T0, m, s); break;
      default: rc = 990;
    }
    TORCH_CHECK(rc == 0, "u31m1 ug: variant ", variant, " rc ", rc);
    return;
  }
  TORCH_CHECK(false, "u31m1: variant ", variant, " not in this build");
}
""",
])
_U31M1_HOST = ""
# ---- lane t16cp (core sha256 0e0730918888b05b, probe sha256 c4bafac8928bb1b7)
T16CP_VARIANTS = {1615: ('pooler', 4096, (1, 1, 8, 16, 1)), 1625: ('unpooler', 8192, (1, 2, 4, 16, 1))}

def T16CP_PACK(w, layer, n, variant):
    if variant not in T16CP_VARIANTS:
        raise ValueError("t16cp: unknown variant %d" % variant)
    lay, nn, geo = T16CP_VARIANTS[variant]
    if layer != lay or n != nn:
        raise ValueError("t16cp: variant %d is %s n %d" % (variant, lay, nn))
    W = w[layer][:n].contiguous()
    K = W.shape[1]
    assert W.dtype == torch.bfloat16 and K == R12RSD_K[layer]
    rt, wr, wk, ku, s = geo
    pk = R12RSD_pack_format(W, 1, True)
    sp = None if pk is None else R12RSD_stream(pk, rt, wr, wk, ku, s, False)
    if sp is None:
        raise RuntimeError("t16cp: 12-bit pack does not fit variant %d" % variant)
    wp, esc = sp["wp"], sp["esc"].contiguous()
    off = (wp.numel() + 15) // 16 * 16
    buf = torch.zeros(off + esc.numel() * 4, dtype=torch.uint8, device=W.device)
    buf[:wp.numel()] = wp
    buf[off:] = esc.view(torch.uint8).view(-1)
    return buf, [sp["fmt"], off, int(sp["t01"]), int(sp["u01"]), n, K, wr, wk, ku, s, variant]
_T16CP_SRC = "".join([
    _CU_t16cp,
    _CU_v18s_mma,
    _CU_v18s_dec,
    """template <int XV>
""",
    _CU_t16cp_dec_x,
    """T16CP_SM3D void t16cp_v_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

""",
    _CU_v18s_never,
    _CU_v18s_order_point,
    _CU_Sm3Fmt,
    """template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };

template <int FMT, int XV>
T16CP_SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
""",
    _CU_A_5,
    _CU_u_2,
    _CU_rs_patch_ubrx16_2,
    """template <int NR>
T16CP_SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    _CU_Emit_3,
    _CU_DIAG_6,
    _CU_v18s_gemv,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_min_8,
    _CU_R9CP,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_dst,
    _CU_r12mdc_sm_rank.replace('r12mdc_sm', 'v18s').replace("""outp);
    if """, """outp);
    uint32_t t16cp_xsm = 0;
    if constexpr ((XV & 2) && !NOX && !RO) {
      static_assert(RED == 0, "XV & 2 uses s_bar: RED 0 only");
      const uint32_t xstr = (uint32_t)(2 * K + 16);
      t16cp_xsm = v18s_smem_u32(smem) + ((uint32_t)(NW * RT * MT * 512 + 127) & ~127u);
      if (tid == 0) {
        v18s_mbar_init(bar, 1);
        v18s_fence_init();
        v18s_mbar_expect(bar, (uint32_t)(m * 2 * K));
        for (int t = 0; t < m; ++t) t16cp_v_bulk(t16cp_xsm + (uint32_t)t * xstr, x + (size_t)t * K, (uint32_t)(2 * K), bar);
      }
      __syncthreads();
    }
    if """).replace('s) load(s, s);', """q) t16cp_stage(q, q);
    }""").replace('ST', 'R9CP').replace('; s ', '; q ').replace(' s ', ' q ').replace("""
    for""", """
      for"""),
    """#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_w_2.replace('r12mdc_sm_order_point', 'v18s_order_point'),
    _CU_part_11,
    _CU_min_9,
    _CU_src,
    _CU_v18s_decode,
    _CU_useq_4,
    _CU_min_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A_6,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_10,
    _CU_tok_11,
    _CU_tok_12,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_14,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn_5,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_15,
    _CU_DIAG_6,
    _CU_v18s_launch_t,
    _CU_r12mdc.replace('r12mdc_', 'dd_cap2_b_cps').replace('R12MDC_SM', 'T16CP_CPSS').replace("""namespace r12mdc { namespace sm {


""", """#define T16CP_CPSSD __device__ __forceinline__
"""),
    _CU_dd_cap2_b_cpssm_mma.replace('R12RSB_CPSSD', 'T16CP_CPSSD'),
    _CU_dd_cap2_b_cpssm_dec.replace('R12RSB_CPSSD', 'T16CP_CPSSD'),
    _CU_r12rsb_c_bulk_2.replace('r12rsb', 't16cp').replace('R12RSB', 'T16CP'),
    _CU_dd_cap2_b_cpssm_never,
    _CU_dd_cap2_b_cpssm_order_point.replace('R12RSB', 'T16CP'),
    _CU_CpsSmFmt,
    """T16CP_CPSSD void dd_cap2_b_cpssm_decode(const int4 (&w)[CpsSmFmt<FMT>::NL], uint32_t (&A)[CpsSmFmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 0 || FMT == 2) {
""",
    _CU_A_4,
    """template <int NR>
T16CP_CPSSD void dd_cap2_b_cpssm_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    """template <class Emit>
""",
    _CU_dd_cap2_b_cpssm_reduce.replace('R12RSB_CPSSD', 'T16CP_CPSSD'),
    _CU_DIAG,
    _CU_dd_cap2_b_cpssm_gemv.replace('r12rsb', 't16cp').replace(', (XV & 32) ? 2 : 0', ''),
    _CU_dd_cap2_b_cpssm_fence_init.replace('r12rsb', 't16cp'),
    _CU_r12rsb_c_bulk.replace('r12rsb', 't16cp'),
    _CU_dd_cap2_b_cpssm_smem_u32,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
""",
    _CU_min_7,
    """#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_w.replace('r12rsb_xu', 't16cp_xu'),
    _CU_min_2.replace('r12rsb', 't16cp').replace("""            uint32_t b[MT][8];
""", '').replace(' && !HILO && !NOMMA && !NOX', '').replace('(XV & 16) && ', ''),
    _CU_dd_cap2_b_cpssm_smem_u32_2,
    _CU_part_11,
    _CU_b_2.replace('r12rsb', 't16cp'),
    _CU_useq_4.replace("""          if constexpr ((XV & 2) && !NOX) {
            if (si == 0) v18s_wait_bar(bar);
""", '').replace('v18s_patch', 'dd_cap2_b_cpssm_patch'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A,
    _CU_fold,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB,
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_2,
    _CU_tok_3,
    _CU_tok_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_2,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_3,
    _CU_dd_cap2_b_cpssm_smem_optin,
    _CU_DIAG,
    _CU_dd_cap2_b_cpssm_launch_t.replace("""




""", """


"""),
    """typedef int (*t16cp_launch_fn)(int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, int, int64_t, int64_t,
                              int64_t, int);

}

""",
    _CU_t16cp_run,
])
_T16CP_HOST = ""
# ---- lane f11b (core sha256 63f70769284ed199, probe sha256 899d510337e3fff8)


F11B_NIB_DD = (0, 8, 16, 24, 4, 12, 20, 28)

F11B_SIGN_DD = (7, 15, 23, 31, 11, 19, 27, 3)

F11B_SIGN_OLD = (3, 19, 7, 23, 11, 27, 15, 31)

F11B_ESC_CAP = 32

F11B_PL_CAP = 192

F11B_GEO = (1, 2, 16, 8, 1)

F11B_VARIANTS = {1: 1, 18: 1, 40: 4, 41: 4, 42: 4, 43: 4, 44: 4, 45: 4, 48: 4, 50: 5, 58: 5, 320: 1, 340: 4, 341: 4}

F11B_COMPACT = (45,)

F11B_STATS = {}

def _f11b_units(w):
    """BF16 [n, k] -> int64 [n/16, k/64, 32 lanes, 32 values] of 16-bit patterns in A-fragment order (v18s_units)."""
    n, k = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return v.reshape(n // 16, k // 64, 32, 32)

def _f11b_i32(v):
    v = v & 0xFFFFFFFF
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _f11b_s64(v):
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v

def _f11b_hist(W):
    e = (W.contiguous().view(torch.int16).to(torch.int64) >> 7) & 255
    return torch.bincount(e.flatten(), minlength=256).cpu().tolist()

def _f11b_scaled(W, j):
    """W * 2^j as bf16, exact (raises otherwise)."""
    wf = W.float()
    ws = (wf * (2.0 ** j)).to(torch.bfloat16)
    if not bool(torch.isfinite(ws.float()).all()) or not torch.equal(ws.float() * (2.0 ** -j), wf):
        raise RuntimeError("f11b: 2^%d prepare scale is not exact" % j)
    return ws

def _f11b_window(h, fmt):
    """fmt 5: best 16-binade window [E0, E0+15], j puts E0 at 0 mod 16. fmt 4: best 8-binade window [E0, E0+7]
    (the F11 window), j puts E0 at 4 mod 16 (16-binade window [E0'-4, E0'+11], base pair (E0'-4)/2 = 0 mod 8)."""
    wid = 16 if fmt == 5 else 8
    best, E0 = -1, 1
    for e0 in range(1, 255 - wid):
        s = sum(h[e0:e0 + wid])
        if s > best:
            best, E0 = s, e0
    j = (16 - E0 % 16) % 16 if fmt == 5 else (4 - E0 % 16) % 16
    E0p = E0 + j
    lo = E0p if fmt == 5 else E0p - 4
    if lo < 16 or lo + 15 > 250:
        raise RuntimeError("f11b: window out of range")
    return j, lo // 2

def _f11b_codes(v, base, dfill):
    """v [r, c, 32, 32] scaled bits -> (lo uint8 [r, c, 32, 32], codes int64 [r, c, 32, 4], d, inwin, esc tuple)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = (v & 255).to(torch.uint8)
    sign = (v >> 15) & 1
    eh = (v >> 8) & 127
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.full_like(d, dfill))
    nib = torch.tensor(F11B_NIB_DD, device=dev, dtype=torch.int64)
    pos = torch.tensor(F11B_SIGN_DD, device=dev, dtype=torch.int64)
    code = ((d.view(r, c, 32, 4, 8) << nib) + (sign.view(r, c, 32, 4, 8) << pos)).sum(-1)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ (base + dfill)
    return lo, code, d, inwin, (er, ec, el, ev, xor7)

def _f11b_old_codes(v):
    """the live r12rsd old-table 12-bit codes (R12RSD_c12_bytes, dd False)."""
    r, c = v.shape[:2]
    dev = v.device
    lo = (v & 255).to(torch.uint8)
    sign = (v >> 15) & 1
    eh = (v >> 8) & 127
    hist = torch.bincount(eh.flatten(), minlength=128).cpu()
    base = int(torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
    d = eh - base
    inwin = (d >= 0) & (d < 8)
    d = torch.where(inwin, d, torch.zeros_like(d))
    nib = (torch.arange(8, device=dev) * 4).long()
    pos = torch.tensor(F11B_SIGN_OLD, device=dev, dtype=torch.int64)
    code = ((d.view(r, c, 32, 4, 8) << nib) + (sign.view(r, c, 32, 4, 8) << pos)).sum(-1)
    er, ec, el, ev = (~inwin).nonzero().unbind(1)
    xor7 = eh[er, ec, el, ev] ^ base
    return lo, code, base, (er, ec, el, ev, xor7)

def _f11b_decode_dd(lo, code, base):
    """op-exact emulation of f11b_dec_al: (code & 0x87878787) | T0 high bytes, PRMT 0x5140 / 0x7362."""
    r, c = lo.shape[:2]
    nib = torch.tensor(F11B_NIB_DD, device=lo.device, dtype=torch.int64)
    pos = torch.tensor(F11B_SIGN_DD, device=lo.device, dtype=torch.int64)
    d = (code[..., None] >> nib) & 7
    sg = (code[..., None] >> pos) & 1
    hb = (sg << 7) | (d | base)
    return (hb.reshape(r, c, 32, 32) << 8) | lo.to(torch.int64)

def _f11b_xyz(code):
    c0, c1, c2, c3 = code.unbind(-1)
    m = 0xBBBBBBBB
    X = (c0 & m) | ((c3 << 2) & 0x44444444)
    Y = (c1 & m) | ((c3 << 1) & 0x44444444)
    Z = (c2 & m) | ((c3 >> 1) & 0x44444444)
    return X & 0xFFFFFFFF, Y & 0xFFFFFFFF, Z & 0xFFFFFFFF

def _f11b_rotl(v, s):
    return ((v << s) | (v >> (32 - s))) & 0xFFFFFFFF

def _f11b_rebuild(X, Y, Z, e):
    """op-exact emulation of f11b_rebuild (e = plane word, bit set = flip: b2 = NOT b1 XOR flip)."""
    M = 0xFFFFFFFF
    c0 = (X & 0xBBBBBBBB) | ((((~(X << 1)) & M) ^ e) & 0x44444444)
    c1 = (Y & 0xBBBBBBBB) | ((((~(Y << 1)) & M) ^ _f11b_rotl(e, 1)) & 0x44444444)
    c2 = (Z & 0xBBBBBBBB) | ((((~(Z << 1)) & M) ^ _f11b_rotl(e, 2)) & 0x44444444)
    c3 = ((X >> 2) & 0x11111111) | ((Y >> 1) & 0x22222222) | ((Z << 1) & 0x88888888) | \
        ((((~Y) & M) ^ _f11b_rotl(e, 3)) & 0x44444444)
    return torch.stack([c0, c1, c2, c3 & 0xFFFFFFFF], -1)

def _f11b_plane_bit(dev):
    """[4 steps, 8 values] -> plane bit b of the weight's b2 (code word q, bit p = NIB_DD[i] + 2, b = (p - q) mod 32)."""
    p = torch.tensor(F11B_NIB_DD, device=dev, dtype=torch.int64) + 2
    q = torch.arange(4, device=dev, dtype=torch.int64)[:, None]
    return (p[None, :] - q) % 32

def _f11b_stream(data, G, gx, nw, wr, wk, ku, rt):
    R, C, B = data.shape
    dev = data.device
    si = torch.arange(ku, device=dev).view(ku, 1, 1)
    gw = torch.arange(G, device=dev).view(1, G, 1)
    j = torch.arange(rt, device=dev).view(1, 1, rt)
    cta, warp = gw // nw, gw % nw
    by, bx = cta // gx, cta % gx
    wri, wki = warp % wr, warp // wr
    tile = (bx * wr + wri) * rt + j
    chunk = (by * wk + wki) * ku + si
    idx = (tile * C + chunk).reshape(-1)
    return data.view(R * C, B)[idx].contiguous().view(-1)

def _f11b_warp_of(er, ec, gx, nw, wr, wk, ku, rt):
    bx_e, rem = er // (wr * rt), er % (wr * rt)
    wr_e, j_e = rem // rt, rem % rt
    by_e, rem2 = ec // (wk * ku), ec % (wk * ku)
    wk_e, s_e = rem2 // ku, rem2 % ku
    return (by_e * gx + bx_e) * nw + wk_e * wr + wr_e, s_e * rt + j_e

def _f11b_esc_lists(esc, G, gx, nw, wr, wk, ku, rt, dev):
    out = torch.full((G, F11B_ESC_CAP), -1, dtype=torch.int32, device=dev)
    er, ec, el, ev, x7 = esc
    if er.numel() == 0:
        return out, 0
    g_e, seq = _f11b_warp_of(er, ec, gx, nw, wr, wk, ku, rt)
    counts = torch.bincount(g_e, minlength=G)
    mx = int(counts.max())
    if mx > F11B_ESC_CAP:
        raise RuntimeError("f11b: %d escapes in one warp (cap %d)" % (mx, F11B_ESC_CAP))
    order = torch.argsort(g_e * (1 << 14) + seq)
    g_s, seq_s = g_e[order], seq[order]
    rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
    reg = ev[order] // 2
    entry = seq_s << 18 | el[order] << 13 | reg << 8 | (ev[order] % 2) << 7 | x7[order]
    out[g_s, rank] = _f11b_i32(entry)
    return out, mx

def _f11b_apply_esc(val, esc):
    er, ec, el, ev, x7 = esc
    val = val.clone()
    val[er, ec, el, ev] ^= (x7 << 8)
    return val

def F11B_PACK(w, layer, n, variant):
    """-> (uint8 [stream | pad | escape lists int32 [G, 32] | (fmt 4) plane entries u16 [G, 192]],
           [fmt, esc_off, t01, u01, N, K, WR, WK, KU, S, variant])"""
    if variant not in F11B_VARIANTS:
        raise ValueError("f11b: unknown variant %d" % variant)
    fmt = F11B_VARIANTS[variant]
    if layer != "pooler" or n != 4096:
        raise ValueError("f11b: pooler n 4096 only")
    W = w[layer][:n].contiguous()
    K = W.shape[1]
    assert W.dtype == torch.bfloat16 and K == 8192
    rt, wr, wk, ku, s = F11B_GEO
    dev = W.device
    gx, nw = n // (wr * rt * 16), wr * wk
    G = gx * s * nw
    t01, j, base = 0, 0, 0
    plane = None
    if fmt == 1:
        v = _f11b_units(W)
        lo, code, base, esc = _f11b_old_codes(v)
        r, c = v.shape[:2]
        cb = _f11b_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
        data = torch.stack([lo[..., :16], lo[..., 16:], cb], dim=2).reshape(r, c, 1536).contiguous()
        # exactness: old-table decode
        nib = (torch.arange(8, device=dev) * 4).long()
        pos = torch.tensor(F11B_SIGN_OLD, device=dev, dtype=torch.int64)
        d = (code[..., None] >> nib) & 7
        sg = (code[..., None] >> pos) & 1
        val = ((sg << 15) | ((base + d) << 8)).reshape(r, c, 32, 32) | lo.to(torch.int64)
        val = _f11b_apply_esc(val, esc)
        if not torch.equal(val, v):
            raise RuntimeError("f11b: fmt 1 pack not exact")
        t0 = base | (base + 1) << 8 | (base + 2) << 16 | (base + 3) << 24
        t1 = (base + 4) | (base + 5) << 8 | (base + 6) << 16 | (base + 7) << 24
        t01 = _f11b_s64(t0 | t1 << 32)
    else:
        j, base = _f11b_window(_f11b_hist(W), fmt)
        v = _f11b_units(_f11b_scaled(W, j))
        r, c = v.shape[:2]
        lo, code, d, inwin, esc = _f11b_codes(v, base, 0 if fmt == 5 else 4)
        if fmt == 5:
            cb = _f11b_i32(code).contiguous().view(torch.uint8).view(r, c, 32, 16)
            data = torch.stack([lo[..., :16], lo[..., 16:], cb], dim=2).reshape(r, c, 1536).contiguous()
            val = _f11b_apply_esc(_f11b_decode_dd(lo, code, base), esc)
        else:
            X, Y, Z = _f11b_xyz(code)
            # plane: flips = in-window weights outside the dense pairs base+2..5 (d in 0, 1, 6, 7: b2 != NOT b1)
            b2z = (inwin & ((d < 2) | (d > 5))).view(r, c, 32, 4, 8)
            pb = _f11b_plane_bit(dev)
            ew = (b2z.long() << pb).sum((-1, -2)) & 0xFFFFFFFF          # [r, c, 32] plane words
            cr = _f11b_rebuild(X, Y, Z, ew)
            val = _f11b_apply_esc(_f11b_decode_dd(lo, cr, base), esc)
            xyz = torch.stack([X, Y, Z], dim=2)                          # [r, c, 3, 32]
            xb = _f11b_i32(xyz).contiguous().view(torch.uint8).view(r, c, 384)
            data = torch.cat([lo[..., :16].reshape(r, c, 512), lo[..., 16:].reshape(r, c, 512), xb], dim=2).contiguous()
            # plane entries per warp
            pr, pcol, pl, pv = b2z.view(r, c, 32, 32).nonzero().unbind(1)
            g_p, seq_p = _f11b_warp_of(pr, pcol, gx, nw, wr, wk, ku, rt)
            bitp = pb.view(-1)[pv]
            ent = seq_p << 10 | pl << 5 | bitp
            cnt = torch.bincount(g_p, minlength=G)
            pmax = int(cnt.max())
            if pmax > F11B_PL_CAP:
                raise RuntimeError("f11b: %d plane escapes in one warp (cap %d)" % (pmax, F11B_PL_CAP))
            compact = variant in F11B_COMPACT
            order = torch.argsort(g_p * (1 << 16) + ent)
            g_s = g_p[order]
            rank = torch.arange(len(g_s), device=dev) - torch.searchsorted(g_s, g_s)
            plane = torch.full((G, F11B_PL_CAP), 0xFFFF, dtype=torch.int64, device=dev)
            plane[g_s, rank] = ent[order]
            # kernel scatter emulation: lane l loads u32 words l and 32 + l of the warp block (2 entries each)
            if compact:                                  # 128 in the list, the rest as tagged pairs in the esc tail
                over = plane[:, 128:].contiguous()
                plane = plane[:, :128].contiguous()
            pe = plane.view(G, plane.shape[1] // 2, 2)
            emu = torch.zeros(G, ku * 32, dtype=torch.int64, device=dev)
            allp = torch.cat([plane, over], 1) if compact else plane
            ee = allp.reshape(-1)
            valid = ee != 0xFFFF
            gg = torch.arange(G, device=dev).repeat_interleave(allp.shape[1])[valid]
            ee = ee[valid]
            emu.view(-1).index_add_(0, gg * (ku * 32) + (ee >> 10) * 32 + ((ee >> 5) & 31), torch.ones_like(ee) << (ee & 31))
            # OR == ADD here because entries are unique; the scatter must rebuild every plane word (warp order)
            ew_s = _f11b_stream(ew.contiguous(), G, gx, nw, wr, wk, ku, rt).view(ku, G, 32).permute(1, 0, 2)
            if not torch.equal(emu.view(G, ku, 32), ew_s):
                raise RuntimeError("f11b: plane scatter emulation mismatch")
            words = (pe[..., 0] | (pe[..., 1] << 16)).to(torch.int64)
            plane = _f11b_i32(words).contiguous()
            pn = int(b2z.sum())
        if not torch.equal(val, v):
            raise RuntimeError("f11b: fmt %d pack not exact" % fmt)
        t01 = _f11b_s64((base * 0x01010101) | (int(torch.tensor([2.0 ** -j], dtype=torch.float32).view(torch.int32)) << 32))
    wp = _f11b_stream(data, G, gx, nw, wr, wk, ku, rt)
    escl, emax = _f11b_esc_lists(esc, G, gx, nw, wr, wk, ku, rt, dev)
    if fmt == 4 and variant in F11B_COMPACT:
        # tagged pairs (0xF << 28 | ea << 14 | eb, 0x3FFF = none) in the escape-list tail; escapes must leave room
        ov = torch.where(over == 0xFFFF, torch.full_like(over, 0x3FFF), over)      # [G, 64]
        pw = (0xF << 28) | (ov[:, 0::2] << 14) | ov[:, 1::2]                         # [G, 32] (all-none = 0xFFFFFFFF)
        nov = ((over != 0xFFFF).sum(1) + 1) // 2
        nes = (escl != -1).sum(1)
        if int((nov + nes).max()) > F11B_ESC_CAP:
            raise RuntimeError("f11b: escape list + plane overflow do not fit (%d)" % int((nov + nes).max()))
        slot = torch.arange(F11B_ESC_CAP, device=dev)[None, :]
        k = slot - (F11B_ESC_CAP - nov[:, None])                                     # tail slots 32 - nov .. 31
        put = k >= 0
        tagged = torch.gather(pw, 1, k.clamp(min=0))
        escl = torch.where(put, _f11b_i32(tagged), escl)
    off = (wp.numel() + 15) // 16 * 16
    tail = escl.view(torch.uint8).view(-1)
    if plane is not None:
        tail = torch.cat([tail, plane.view(torch.uint8).view(-1)])
    buf = torch.zeros(off + tail.numel(), dtype=torch.uint8, device=dev)
    buf[:wp.numel()] = wp
    buf[off:] = tail
    nesc = int(esc[0].numel())
    F11B_STATS[variant] = dict(fmt=fmt, j=j, base=base, n_esc=nesc, max_esc=emax, bytes=int(buf.numel()),
                               bpw=8.0 * buf.numel() / (n * K),
                               plane_n=pn if fmt == 4 else 0, plane_max=pmax if fmt == 4 else 0)
    return buf, [fmt, off, int(t01), 0, n, K, wr, wk, ku, s, variant]
_F11B_SRC = "".join([
    _CU_t16cp.replace('T16CP', 'F11B').replace('t16cp', 'f11b'),
    _CU_v18s_mma.replace('T16CP_SM3D', 'F11B_SM3D'),
    _CU_v18s_dec.replace('T16CP_SM3D', 'F11B_SM3D'),
    """template <int XV>
""",
    _CU_t16cp_dec_x.replace('t16cp_dec_x', 'f11b_dec_x').replace('T16CP_SM3D', 'F11B_SM3D'),
    """F11B_SM3D void f11b_v_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

""",
    _CU_v18s_never,
    _CU_v18s_order_point.replace('T16CP', 'F11B'),
    _CU_Sm3Fmt,
    """template <> struct Sm3Fmt<3> { static constexpr int NL = 6, NA = 2; };
template <> struct Sm3Fmt<4> { static constexpr int NL = 3, NA = 1; };
template <> struct Sm3Fmt<5> { static constexpr int NL = 3, NA = 1; };

F11B_SM3D uint32_t f11b_rotl(uint32_t v, int r) {
  uint32_t d;
  asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(v), "r"(r));
  return d;
}

F11B_SM3D uint32_t f11b_ldc(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

F11B_SM3D void f11b_dec_al(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rot;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rot) : "r"(C));
  const uint32_t lh = (C & 0x87878787u) | T0;
  const uint32_t hh = (rot & 0x87878787u) | T0;
  a[0] = v18s_prmt(L0, lh, 0x5140u);
  a[1] = v18s_prmt(L0, lh, 0x7362u);
  a[2] = v18s_prmt(L1, hh, 0x5140u);
  a[3] = v18s_prmt(L1, hh, 0x7362u);
}

F11B_SM3D void f11b_rebuild(uint32_t X, uint32_t Y, uint32_t Z, uint32_t e, uint32_t& c0, uint32_t& c1, uint32_t& c2,
                            uint32_t& c3) {
  c0 = (X & 0xBBBBBBBBu) | ((~(X << 1) ^ e) & 0x44444444u);
  c1 = (Y & 0xBBBBBBBBu) | ((~(Y << 1) ^ f11b_rotl(e, 1)) & 0x44444444u);
  c2 = (Z & 0xBBBBBBBBu) | ((~(Z << 1) ^ f11b_rotl(e, 2)) & 0x44444444u);
  c3 = ((X >> 2) & 0x11111111u) | ((Y >> 1) & 0x22222222u) | ((Z << 1) & 0x88888888u) | ((~Y ^ f11b_rotl(e, 3)) & 0x44444444u);
}

template <int FMT, int XV>
F11B_SM3D void v18s_decode(const int4 (&w)[Sm3Fmt<FMT>::NL], uint32_t (&A)[Sm3Fmt<FMT>::NA * 16], uint32_t T0, uint32_t T1,
                   uint32_t U0, uint32_t U1) {
  if constexpr (FMT == 4 || FMT == 5) {
    uint32_t c0, c1, c2, c3;
    if constexpr (FMT == 4) {
      f11b_rebuild((uint32_t)w[2].x, (uint32_t)w[2].y, (uint32_t)w[2].z, (uint32_t)w[2].w, c0, c1, c2, c3);
    } else {
      c0 = (uint32_t)w[2].x; c1 = (uint32_t)w[2].y; c2 = (uint32_t)w[2].z; c3 = (uint32_t)w[2].w;
    }
    f11b_dec_al((uint32_t)w[0].x, (uint32_t)w[0].y, c0, T0, A + 0);
    f11b_dec_al((uint32_t)w[0].z, (uint32_t)w[0].w, c1, T0, A + 4);
    f11b_dec_al((uint32_t)w[1].x, (uint32_t)w[1].y, c2, T0, A + 8);
    f11b_dec_al((uint32_t)w[1].z, (uint32_t)w[1].w, c3, T0, A + 12);
  } else if constexpr (FMT == 0 || FMT == 2) {
""",
    _CU_A_5,
    _CU_u_2.replace('t16cp', 'f11b'),
    _CU_rs_patch_ubrx16_2.replace('T16CP_SM3D', 'F11B_SM3D'),
    """template <int NR>
F11B_SM3D void v18s_patch(uint32_t (&A)[NR], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
""",
    _CU_part_7,
    _CU_Emit_3.replace('T16CP_SM3D', 'F11B_SM3D'),
    _CU_DIAG_6,
    _CU_v18s_gemv.replace(' NL * 32);', ' BLKI) + 256 + lane;').replace('G * (RT * ', """G * BLKI;
    const uint32_t* f11b_cq0 = reinterpret_cast<const uint32_t*>(wp + (size_t)gw * """).replace('gw * (RT * NL * 32) + ', 'gw * BLKI + ').replace(""";

    }""", """;
    if constexpr (F11 && !RO && !NOPLANE) {
      const uint32_t* pl = esc + (size_t)G * 32 + (size_t)gw * (F11C ? 64 : 96);
      f11b_pl0 = v18s_lde(pl + lane);
      f11b_pl1 = v18s_lde(pl + 32 + lane);
      if constexpr (!F11C) f11b_pl2 = v18s_lde(pl + 64 + lane);
    }

    }""").replace("""0xFFFFFFFFu;
    if""", """0xFFFFFFFFu;
    uint32_t f11b_pl0 = 0xFFFFFFFFu, f11b_pl1 = 0xFFFFFFFFu, f11b_pl2 = 0xFFFFFFFFu;
    if""").replace('2;', '2 || FMT == 3;').replace(' >=', ' ==').replace(""" FMT == 3;
  constexpr bool HILO""", """ FMT == 3 || FMT == 4 || FMT == 5;
  constexpr bool F11 = FMT == 4, ALIGNED = FMT == 4 || FMT == 5;
  constexpr bool NOPLANE = (XV & 1024) != 0, NOWALK = (XV & 2048) != 0, LATEOR = (XV & 4096) != 0;
  constexpr bool F11H = (XV & 8192) != 0, F11A = (XV & 16384) != 0;
  constexpr bool F11C = (XV & 32768) != 0;
  constexpr int BLKI = F11 ? 88 : RT * Sm3Fmt<FMT>::NL * 32;
  static_assert(!F11 || (RT == 1 && !(XV & 4) && !(XV & 8) && !(XV & 2)), "F11-B: RT 1, plain stream only");
  constexpr bool HILO"""),
    """#pragma unroll
      if constexpr (F11) {
        w[slot][0][0] = v18s_ldw(wq + (size_t)s * sstride);
        w[slot][0][1] = v18s_ldw(wq + (size_t)s * sstride + 32);
        const uint32_t* cq = F11H ? f11b_cq0 + (size_t)s * sstride * 4
                                  : reinterpret_cast<const uint32_t*>(wq - lane + (size_t)s * sstride + 64) + lane;
        w[slot][0][2].x = (int)f11b_ldc(cq);
        w[slot][0][2].y = (int)f11b_ldc(cq + 32);
        w[slot][0][2].z = (int)f11b_ldc(cq + 64);
        w[slot][0][2].w = 0;
      } else
      for (int j = 0; j < RT; ++j)
""",
    _CU_min_8,
    _CU_R9CP.replace('t16cp', 'f11b'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_dst.replace('t16cp_ring', 'f11b_ring'),
    """#pragma unroll
      for (int q = 0; q < R9CP; ++q) f11b_stage(q, q);
    }
    if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
    uint32_t f11b_xsm = 0;
    if constexpr ((XV & 2) && !NOX && !RO) {
      static_assert(RED == 0, "XV & 2 uses s_bar: RED 0 only");
      const uint32_t xstr = (uint32_t)(2 * K + 16);
      f11b_xsm = v18s_smem_u32(smem) + ((uint32_t)(NW * RT * MT * 512 + 127) & ~127u);
      if (tid == 0) {
        v18s_mbar_init(bar, 1);
        v18s_fence_init();
        v18s_mbar_expect(bar, (uint32_t)(m * 2 * K));
        for (int t = 0; t < m; ++t) f11b_v_bulk(f11b_xsm + (uint32_t)t * xstr, x + (size_t)t * K, (uint32_t)(2 * K), bar);
      }
      __syncthreads();
    }
    if constexpr (OPT & 1) {
    if constexpr (PUSH) {
      rank = v18s_rank();
      if (rank == 0 && tid == 0) {
        const uint32_t parts = RED == 2 ? (uint32_t)((S - 1) * NW) : (uint32_t)((S - 1) * WR);
        v18s_mbar_init(bar, 1);
        v18s_mbar_expect(bar, parts * RT * TV * 128u);
        v18s_fence_init();
      }
      v18s_cl_arrive();
    }

    if constexpr (C12 && !RO) my_e = v18s_lde(esc + (size_t)gw * 32 + lane);

    }

    uint32_t f11b_tab = 0, f11b_tabl = 0;
    if constexpr (F11 && !RO && !NOPLANE) {
      f11b_tab = v18s_smem_u32(smem) + (uint32_t)(NW * RT * MT * 512) + (uint32_t)warp * (uint32_t)(KU * 128);
      if constexpr (F11H) f11b_tabl = f11b_tab + (uint32_t)lane * 4u;
      for (int u = 0; u < KU; ++u)
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(f11b_tab + (uint32_t)(u * 32 + lane) * 4u), "r"(F11A ? 0xFFFFFFFFu : 0u) : "memory");
      __syncwarp();
      auto f11b_or = [&](uint32_t e) {
        if (e != 0xFFFFu) {
          if constexpr (F11A)
            asm volatile("red.shared.and.b32 [%0], %1;" :: "r"(f11b_tab + (((e >> 10) * 32u + ((e >> 5) & 31u)) << 2)),
                         "r"(~(1u << (e & 31u))) : "memory");
          else
            asm volatile("red.shared.or.b32 [%0], %1;" :: "r"(f11b_tab + (((e >> 10) * 32u + ((e >> 5) & 31u)) << 2)),
                         "r"(1u << (e & 31u)) : "memory");
        }
      };
      if constexpr (!LATEOR) {
        f11b_or(f11b_pl0 & 0xFFFFu);
        f11b_or(f11b_pl0 >> 16);
        f11b_or(f11b_pl1 & 0xFFFFu);
        f11b_or(f11b_pl1 >> 16);
        if constexpr (F11C) {
          if ((my_e >> 28) == 0xFu) {
            const uint32_t ea = (my_e >> 14) & 0x3FFFu, eb = my_e & 0x3FFFu;
            f11b_or(ea == 0x3FFFu ? 0xFFFFu : ea);
            f11b_or(eb == 0x3FFFu ? 0xFFFFu : eb);
          }
        } else {
          f11b_or(f11b_pl2 & 0xFFFFu);
          f11b_or(f11b_pl2 >> 16);
        }
        __syncwarp();
      }
    }

    float acc[NA][RT][MT][4];
#pragma unroll
    for (int h = 0; h < NA; ++h)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_fold_4,
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int l = 0; l < NL; ++l)
              fold ^= (uint32_t)(w[s][j][l].x ^ w[s][j][l].y ^ w[s][j][l].z ^ w[s][j][l].w);
          if (si + ST < KU) load(s, si + ST);
          if constexpr (!(OPT & 4)) v18s_order_point(m, outp);
        } else {
          if constexpr (F11) {
            uint32_t bpe;
            if constexpr (NOPLANE) {
              bpe = (uint32_t)m >> 30;
            } else {
              asm volatile("ld.shared.u32 %0, [%1];" : "=r"(bpe)
                           : "r"(F11H ? f11b_tabl + (uint32_t)si * 128u : f11b_tab + (uint32_t)(si * 32 + lane) * 4u) : "memory");
              if constexpr (F11A) bpe = ~bpe;
            }
            w[s][0][2].w = (int)bpe;
          }
          uint32_t b[MT][8];
""",
    _CU_part_11,
    _CU_min_9,
    _CU_src.replace('t16cp_ring', 'f11b_ring'),
    _CU_v18s_decode.replace('C12', 'C12 && !NOWALK').replace('t16cp_stage', 'f11b_stage'),
    _CU_useq_4,
    _CU_min_4.replace('t16cp_xsm', 'f11b_xsm'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
#pragma unroll
            for (int n = 0; n < MT; ++n)
""",
    _CU_NOMMA,
    _CU_A_6,
    """#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int n = 0; n < MT; ++n)
""",
    _CU_RB.replace("""RB;
      if""", """RB;
      const float f11b_sc = ALIGNED ? __uint_as_float(T1) : 1.f;
      if"""),
    """#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int n = 0; n < MT; ++n)
""",
    _CU_tok_10.replace(', r[', ', ALIGNED ? r[j][n][c] * f11b_sc : r['),
    _CU_tok_11.replace(', vv', ', ALIGNED ? vv[c] * f11b_sc : vv'),
    _CU_tok_12.replace(' vv', ' ALIGNED ? vv[c] * f11b_sc : vv'),
    """#pragma unroll
          for (int j = 0; j < RT; ++j)
""",
    _CU_part_14,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_tn_5,
    """#pragma unroll
              for (int j = 0; j < RT; ++j)
""",
    _CU_part_15,
    _CU_DIAG_6,
    _CU_v18s_launch_t.replace("""




""", """

""").replace(""": 0;
    """, """: 0);
    """).replace('= WK', """= (FMT == 4 && !(XV & 1024)) ? (size_t)NW * RT * MT * 512 + (size_t)NW * KU * 128
                                                   : (WK"""),
    """constexpr int TBF_NW = 32, TBF_G = 4096, TBF_KU = 8, TBF_K = 8192, TBF_N = 4096;

template <int FMT, int TBD, int LATE = 0>
__global__ void __launch_bounds__(1024) tbf_v18s(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    const uint32_t* __restrict__ esc, int m, uint32_t T0, uint32_t T1, uint32_t zero) {
  constexpr bool F11 = FMT == 4;
  static_assert(FMT == 1 || FMT == 4, "tbf: fmt 1 or 4");
  constexpr int S0 = TBF_KU - TBD, NDYN = 16 * TBD;
  constexpr int BLK = F11 ? 88 : 96;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int s_cnt[2];
  __shared__ __align__(8) uint64_t s_pbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % 2, wk = warp / 2;
  const int gw = blockIdx.x * TBF_NW + warp;
  const int c0 = wk * TBF_KU;
  float4* part = reinterpret_cast<float4*>(smem);
  uint32_t my_e = v18s_lde(esc + (size_t)gw * 32 + lane);
  uint32_t pl0 = 0xFFFFFFFFu, pl1 = 0xFFFFFFFFu, pl2 = 0xFFFFFFFFu;
  if constexpr (F11) {
    const uint32_t* pl = esc + (size_t)TBF_G * 32 + (size_t)gw * 96;
    pl0 = v18s_lde(pl + lane);
    pl1 = v18s_lde(pl + 32 + lane);
    pl2 = v18s_lde(pl + 64 + lane);
  }
  int4 w[3];
  auto ldunit = [&](const int4* blk) {
    if constexpr (F11) {
      w[0] = v18s_ldw(blk);
      w[1] = v18s_ldw(blk + 32);
      const uint32_t* cq = reinterpret_cast<const uint32_t*>(blk - lane + 64) + lane;
      w[2].x = (int)f11b_ldc(cq);
      w[2].y = (int)f11b_ldc(cq + 32);
      w[2].z = (int)f11b_ldc(cq + 64);
      w[2].w = 0;
    } else {
#pragma unroll
      for (int l = 0; l < 3; ++l) w[l] = v18s_ldw(blk + l * 32);
    }
  };
  const int4* wq = wp + (size_t)gw * BLK + lane;
  const size_t sstride = (size_t)TBF_G * BLK;
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  ldunit(wq);
  const uint32_t tab0 = v18s_smem_u32(smem) + (uint32_t)(TBF_NW * 32 * 16);
  const uint32_t pbar = v18s_smem_u32(&s_pbar);
  auto scatter = [&]() {
    const uint32_t tab = tab0 + (uint32_t)warp * (uint32_t)(TBF_KU * 128);
#pragma unroll
    for (int u = 0; u < TBF_KU; ++u)
      asm volatile("st.shared.u32 [%0], %1;" :: "r"(tab + (uint32_t)(u * 32 + lane) * 4u), "r"(0u) : "memory");
    __syncwarp();
    auto orq = [&](uint32_t e) {
      if (e != 0xFFFFu)
        asm volatile("red.shared.or.b32 [%0], %1;" :: "r"(tab + (((e >> 10) * 32u + ((e >> 5) & 31u)) << 2)),
                     "r"(1u << (e & 31u)) : "memory");
    };
    orq(pl0 & 0xFFFFu);
    orq(pl0 >> 16);
    orq(pl1 & 0xFFFFu);
    orq(pl1 >> 16);
    orq(pl2 & 0xFFFFu);
    orq(pl2 >> 16);
  };
  if constexpr (F11 && !LATE) scatter();
  if constexpr (F11 && LATE) { if (tid == 0) v18s_mbar_init(pbar, TBF_NW); }
  if (tid < 2) s_cnt[tid] = 0;
  __syncthreads();
  if constexpr (F11 && LATE) {
    scatter();
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(pbar) : "memory");
  }
  bool pready = !(F11 && LATE);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
  int qn = NDYN;
  uint32_t e_q = 0xFFFFFFFFu;
  const int xrow = min(lane >> 2, m - 1) * TBF_K;
  auto claim = [&](uint32_t dep) -> int {
    int q = 0;
    if (lane == 0) q = atomicAdd(&s_cnt[wr], 1 + (int)(dep & zero));
    return q;
  };
  auto issue_pool = [&](int q) {
    const int gq = blockIdx.x * TBF_NW + (q % 16) * 2 + wr, sq = S0 + q / 16;
    ldunit(wp + ((size_t)sq * TBF_G + gq) * BLK + lane);
    e_q = v18s_lde(esc + (size_t)gq * 32 + lane);
  };
  auto plane = [&](int owner_warp, int unit) -> uint32_t {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v)
                 : "r"(tab0 + (uint32_t)owner_warp * (uint32_t)(TBF_KU * 128) + (uint32_t)(unit * 32 + lane) * 4u)
                 : "memory");
    return v;
  };

#pragma unroll 1
  for (int si = 0; si < S0; ++si) {
    if constexpr (F11) w[2].w = (int)plane(warp, si);
    uint32_t b[8];
    {
      const __nv_bfloat16* xp = x0 + xrow + si * 64;
      uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
      b[0] = u.x; b[1] = u.y; b[2] = u.z; b[3] = u.w; b[4] = v.x; b[5] = v.y; b[6] = v.z; b[7] = v.w;
    }
    int qc = 0;
    if (si == S0 - 1) qc = claim((uint32_t)w[0].x);
    uint32_t A[16];
    v18s_decode<FMT, 134217728>(w, A, T0, T1, 0u, 0u);
    if (si + 1 < S0) {
      ldunit(wq + (size_t)(si + 1) * sstride);
    } else {
      qn = __shfl_sync(0xffffffffu, qc, 0);
      if (qn < NDYN) issue_pool(qn);
    }
    if ((nxt >> 18) == (uint32_t)si) {
      do {
        rs_patch_ubrx16(A, nxt, (uint32_t)lane);
        ++ep;
        nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
      } while ((nxt >> 18) == (uint32_t)si);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) v18s_mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
  }

#pragma unroll 1
  while (qn < NDYN) {
    const int qcur = qn;
    const uint32_t e_cur = e_q;
    const int wkc = qcur % 16, sc = S0 + qcur / 16;
    if constexpr (F11 && LATE) {
      if (!pready) { while (!v18s_mbar_try(pbar)) {} pready = true; }
    }
    if constexpr (F11) w[2].w = (int)plane(wkc * 2 + wr, sc);
    uint32_t b[8];
    {
      const __nv_bfloat16* xp = x + (size_t)(wkc * TBF_KU + sc) * 64 + (lane & 3) * 16 + xrow;
      uint4 u = v18s_ldx(xp), v = v18s_ldx(xp + 8);
      b[0] = u.x; b[1] = u.y; b[2] = u.z; b[3] = u.w; b[4] = v.x; b[5] = v.y; b[6] = v.z; b[7] = v.w;
    }
    const int qc = claim((uint32_t)w[0].x);
    uint32_t A[16];
    v18s_decode<FMT, 134217728>(w, A, T0, T1, 0u, 0u);
    qn = __shfl_sync(0xffffffffu, qc, 0);
    if (qn < NDYN) issue_pool(qn);
    uint32_t mt = __ballot_sync(0xffffffffu, (e_cur >> 18) == (uint32_t)sc);
    while (mt) {
      const int bpos = __ffs(mt) - 1;
      mt &= mt - 1;
      rs_patch_ubrx16(A, __shfl_sync(0xffffffffu, e_cur, bpos), (uint32_t)lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) v18s_mma(acc, A + 4 * q, b[2 * q], b[2 * q + 1]);
  }

  part[warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  const int row0 = blockIdx.x * 32;
  const float sc_out = F11 ? __uint_as_float(T1) : 1.f;
  __syncthreads();
  if (tid < 64) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < 16; ++p) v18s_add4(v, part[(size_t)p * 64 + tid]);
    const int ln = tid & 31, tile = tid >> 5;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if (tok < m) v18s_store(out + (size_t)tok * TBF_N + row, F11 ? vv[c] * sc_out : vv[c]);
    }
  }
}

template <int FMT, int TBD, int LATE = 0>
static int tbf_launch_t(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int WR, int WK, int KU,
                        int S, int64_t t01, int64_t u01, int64_t stream, int query) {
  auto kern = tbf_v18s<FMT, TBD, LATE>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if (N != TBF_N || K != TBF_K || WR != 2 || WK != 16 || KU != TBF_KU || S != 1 || m < 1 || m > 8) return -12;
  const size_t sm = (size_t)TBF_NW * 32 * 16 + (FMT == 4 ? (size_t)TBF_NW * TBF_KU * 128 : 0);
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); attr = true; }
  kern<<<TBF_G / TBF_NW, 1024, sm, (cudaStream_t)stream>>>(
      reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), m,
      (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), 0u);
  return cudaGetLastError() == cudaSuccess ? 0 : 7;
}

typedef int (*f11b_launch_fn)(int64_t, int64_t, int64_t, int64_t, int, int, int, int, int, int, int, int64_t, int64_t,
                              int64_t, int);
}

""",
    _CU_t16cp_run.replace('t16cp', 'f11b').replace('tw', 'want').replace('nullptr', '4').replace('])', '], " does not match variant ", variant)').replace('variant ", variant, " has no instance for', 'pack').replace("""? c12 : want;
  TORCH_CHECK(fn != 4""", '== want').replace('f11b::f11b_launch_fn fn = ', 'TORCH_CHECK(').replace('4,16,1,2,134217728>; want ', """4,16,1,6,134258688>; want = 4; break;
    case 341: fn = &f11b::tbf_launch_t<4, 2, 1>; want """).replace('8192,4096,2,4,16', '8').replace('0,0,256,16,8', '0,0,1024,0,4096,8192,2,16,8').replace('1,2,1,2,0,0,1024', '1,2,1,1,1,0,0,1024').replace('&f11b::dd_cap2_b_cpssm_launch_t<1,2,1,1', '&f11b::v18s_launch_t<4,1,1').replace('1625: c12', '45: fn').replace('16,1,2,134217728', '1,6,134225920').replace('8192,1,', '8192,2,16,').replace('256,16', '1024,0').replace('1,2,0', '1,1,1,0').replace('dd_cap2_b_cpssm_launch_t<1,2', 'v18s_launch_t<4').replace('1615: c12', '43: fn').replace("""= 4;
  """, """= 1;
  """).replace(' 4,', """ nullptr;
  int""").replace('c12', 'fn'),
])
_F11B_HOST = ""
_r8os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import threading as _r8th
R8_EXT = globals()["R8_EXT"] if "R8_EXT" in globals() else {}
_R8R_BUILD_ERR = {}
def _r8r_build(ns):
    nsu = ns.upper()
    try:
        src, host = globals()["_%s_SRC" % nsu], globals()["_%s_HOST" % nsu]
        R8_EXT[ns] = _r8_load_inline(name="r8_%s_" % ns + hashlib.sha256(src.encode()).hexdigest()[:12],
            cpp_sources="void %s_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, "
                        "std::vector<int64_t> p);\n" % ns + host,
            cuda_sources=src, functions=["%s_run" % ns],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"] + list(globals().get("%s_CFLAGS" % nsu, [])),
            extra_cflags=["-O3", "-std=c++20"], extra_ldflags=list(globals().get("%s_LDFLAGS" % nsu, [])), verbose=False)
    except Exception as e:
        _R8R_BUILD_ERR[ns] = "%s: %s" % (type(e).__name__, str(e)[-300:])
_R3RZ_SRC = """// Lane ROUTER (r1103), namespace r3rz: router x [m, 8192] bf16 @ W [256, 8192]^T, W FP32 as the exact BF16 hi + lo pair
// (FP32 accumulation, FP32 out [m, 256]).
// rzk<NT8, NACC, RW>: m <= 8 * NT8. Split-K: 128 CTAs = 16 / RW row groups (16 RW rows) x 8 RW k-slices, 8 compute
// warps x 128 k (4 blocks of 32 k) + 1 helper warp (waits for the zeroing). Every W fragment (16 x 16 B per lane, mma.sync
// m16n8k16 A fragments of hi and lo, the r11rtm ms pack) and x (NT8 x 16 B per block) is loaded to registers at entry.
// NACC independent accumulator chains per n-tile (short dependent mma chains after the last landing), then each warp
// stores its partial [token][row] to smem, one barrier, and all 256 compute threads sum the 8 warp partials of one
// (token, row) each and add it with a coalesced red.global.add.f32 into the output, zeroed by 4 extra zeroer CTAs that stream nothing (a release fence in a CTA with its loads in flight waits ~2 us);
// per row group arrival / zeroed counters, monotonic, never reset: epoch = arrivals / S.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace r3rz {

__device__ __forceinline__ uint4 ldg_na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void stg4(float* p, float a, float b, float c, float d) {
  asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ void red1(float* p, float a) {
  asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(a) : "memory");
}
__device__ __forceinline__ uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ int ld_acq(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

struct Args {
  const uint8_t* Wp;            // [16 rt][256 blocks of 32 k][2 steps][2 hi/lo][32 lanes][16 B]
  const uint16_t* x;            // [m][8192] bf16
  float* out;                   // [m][256] fp32
  int* ctr;                     // 3 x (arrivals[16], zeroed epochs[16]) for RW 1 / 2 / 4 (monotonic)
  unsigned long long* dbg;      // optional per-CTA stamps [grid][8]
  int m, flags;                 // flags: 0
};

template <int NT8, int NACC, int RW>
__global__ void __launch_bounds__(288, 1) rzk(const Args a) {
  // RW row tiles of 16 rows per CTA: 16 / RW row groups x S = 8 RW k-slices of 1024 / RW k; warp = (row tile wr,
  // k-part wk of 128 k); every warp runs the same 16 rows x 128 k (4 blocks of 32 k) body.
  constexpr int S = 8 * RW, KP = 8 / RW, NW = 256, TOK = 8 * NT8, RS = 20;   // RS: padded stride of 16 partials
  __shared__ __align__(16) float part[8][TOK * RS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int bid = blockIdx.x, s = bid % S, rg = bid / S;
  unsigned long long* dbg = a.dbg ? a.dbg + (size_t)bid * 8 : nullptr;
  if (dbg && tid == 0) dbg[0] = gtime();
  int* ctr = a.ctr + 32 * (RW == 4 ? 2 : RW - 1);       // per-RW counters: arrivals[16], zeroed epochs[16]
  if (bid >= 128) {                                     // zeroer CTA z (no stream): out[:, 64 z, +64) = 0, publish
    const int z = bid - 128;
    for (int i = tid; i < a.m * 16; i += 288)
      stg4(a.out + (size_t)(i >> 4) * 256 + 64 * z + 4 * (i & 15), 0.f, 0.f, 0.f, 0.f);
    __syncthreads();
    if (tid < 4 / RW)                                   // the row groups inside these 64 rows
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(ctr + 16 + z * (4 / RW) + tid) : "memory");
    if (dbg && tid == 0) dbg[7] = gtime();
    return;
  }
  if (tid >= NW) {                                      // helper warp: epoch, wait for this launch's zeroing
    if (tid == NW) {
      const int epoch = atomicAdd(ctr + rg, 1) / S;
      if (dbg) dbg[6] = gtime();
      int v, guard = 0;
      do {
        v = ld_acq(ctr + 16 + rg);
        if (++guard > (1 << 24)) asm volatile("trap;");
      } while (v <= epoch);
      if (dbg) dbg[5] = gtime();
    }
    __syncwarp();
    asm volatile("bar.arrive 3, 288;" ::: "memory");
    return;
  }
  const int wr = warp / KP, wk = warp % KP, rt = rg * RW + wr;
  const int kb0 = s * (32 / RW) + wk * 4;               // first 32-k block of this warp
  const uint8_t* wp = a.Wp + (size_t)(rt * 256 + kb0) * 2048 + (size_t)lane * 16;
  const uint16_t* xp = a.x + (size_t)g * 8192 + (size_t)kb0 * 32 + 8 * t;
  uint4 A[16], B[4][NT8];
#pragma unroll
  for (int b = 0; b < 4; ++b) {
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt)
      B[b][nt] = (8 * nt + g < a.m) ? ldg_x(xp + (size_t)(8 * nt) * 8192 + b * 32) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int q = 0; q < 4; ++q) A[4 * b + q] = ldg_na(wp + (size_t)(4 * b + q) * 512);
  }
  if (dbg && tid == 0) dbg[1] = gtime();
  float c[NACC][NT8][4];
#pragma unroll
  for (int i = 0; i < NACC; ++i)
#pragma unroll
    for (int nt = 0; nt < NT8; ++nt)
#pragma unroll
      for (int q = 0; q < 4; ++q) c[i][nt][q] = 0.f;
#pragma unroll
  for (int b = 0; b < 4; ++b)
#pragma unroll
    for (int sg = 0; sg < 2; ++sg)
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int nt = 0; nt < NT8; ++nt) {
          const uint4& xb = B[b][nt];
          mma16816(c[(4 * b + 2 * sg + p) % NACC][nt], A[4 * b + 2 * sg + p], sg ? xb.z : xb.x, sg ? xb.w : xb.y);
        }
  if (dbg && tid == 0) dbg[2] = gtime();
  // c[.][nt][q]: row g + 8 (q >> 1), token 8 nt + 2t + (q & 1)
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float v = c[0][nt][q];
#pragma unroll
      for (int i = 1; i < NACC; ++i) v += c[i][nt][q];
      part[warp][(8 * nt + 2 * t + (q & 1)) * RS + g + 8 * (q >> 1)] = v;
    }
  asm volatile("bar.sync 3, 288;" ::: "memory");       // all partials stored AND this launch's zeroing published
  constexpr int RR = 16 * RW, NO = TOK * RR;
#pragma unroll
  for (int j = 0; j < (NO + NW - 1) / NW; ++j) {
    const int o = tid + j * NW;                         // (token o / RR, row o % RR of the CTA)
    if (o < NO) {
      const int tok = o / RR, row = o % RR, w0 = (row >> 4) * KP;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < KP; ++w) v += part[w0 + w][tok * RS + (row & 15)];
      if (tok < a.m) red1(a.out + (size_t)tok * 256 + rg * RR + row, v);
    }
  }
  if (dbg && tid == 0) dbg[3] = gtime();
}

// p: [0] counters byte offset in W (64-aligned), [1] dbg ptr (0), [2] flags
template <int NT8, int NACC, int RW>
int launch(const uint8_t* W, const void* x, float* out, int m, const long long* p, cudaStream_t st) {
  constexpr int GRID = 132, NT = 288;      // 128 compute + 4 zeroer CTAs
  if (m < 1 || m > 8 * NT8) return 901;
  if ((reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(W) & 255)) return 903;
  if (p[0] <= 0 || (p[0] & 63)) return 905;
  auto kern = rzk<NT8, NACC, RW>;
  static int ready = 0;
  if (!ready) {
    int dev = 0, sms = 0, per = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, NT, 0);
    if (e != cudaSuccess) return 1100 + (int)e;
    if (per * sms < GRID) return 1200;                  // every CTA co-resident (the zero wait needs k-slice 0)
    ready = 1;
  }
  Args args{W, reinterpret_cast<const uint16_t*>(x), out, reinterpret_cast<int*>(const_cast<uint8_t*>(W) + p[0]),
            reinterpret_cast<unsigned long long*>(p[1]), m, (int)p[2]};
  kern<<<GRID, NT, 0, st>>>(args);
  return (int)cudaGetLastError();
}

}  // namespace r3rz

void r3rz_run(int64_t variant, torch::Tensor W, torch::Tensor x, torch::Tensor out, std::vector<int64_t> p) {
  const int m = (int)x.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const uint8_t* w = reinterpret_cast<const uint8_t*>(W.data_ptr());
  const void* xp = x.data_ptr();
  float* o = out.data_ptr<float>();
  TORCH_CHECK(p.size() >= 3, "r3rz: params [ctr offset, dbg, flags]");
  const long long* pp = reinterpret_cast<const long long*>(p.data());
  int rc = 999;
  switch (variant) {   // variant = 100 * RW + 10 * NT8 + NACC
    case 214: rc = r3rz::launch<1, 4, 2>(w, xp, o, m, pp, st); break;
    default: break;
  }
  TORCH_CHECK(rc == 0, "r3rz: variant ", variant, " rc ", rc);
}
"""
_R3RZ_HOST = ""
R3RZ_V = {100 * rw + 10 * nt + na for rw in (1, 2, 4) for nt, nas in ((1, (1, 2, 4)), (2, (1, 2, 4)), (3, (1, 2)), (4, (1, 2))) for na in nas}
def R3RZ_PACK(w, layer, n, variant):
    """Lane ROUTER r1103 rz (fan-in-8 register-direct mma.sync, all-thread reduce): router m <= 8 * NT8. Exact BF16 hi + lo
    of the FP32 router in r11rtm's ms fragment order, + 256 B of zeroed counters (monotonic, never reset)."""
    Wr = w["router"]
    if layer != "router" or n != 256 or tuple(Wr.shape) != (256, 8192) or Wr.dtype != torch.float32:
        raise ValueError("r3rz: router fp32 [256, 8192] only")
    if variant not in R3RZ_V:
        raise ValueError("r3rz: unknown variant %d" % variant)
    if torch.cuda.get_device_properties(Wr.device).multi_processor_count < 132:
        raise ValueError("r3rz: needs 132 co-resident CTAs")
    hi = Wr.to(torch.bfloat16)
    lo = (Wr.float() - hi.float()).to(torch.bfloat16)
    def frag(M):
        return M.contiguous().view(16, 2, 8, 256, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()
    def unfrag(F):
        return F.view(16, 256, 2, 8, 4, 2, 2, 2).permute(0, 6, 3, 1, 4, 2, 5, 7).contiguous().view(256, 8192)
    fh, fl = frag(hi), frag(lo)
    if not (torch.equal(unfrag(fh), hi) and torch.equal(unfrag(fl), lo)):
        raise ValueError("r3rz: pack round trip failed")
    f = torch.stack([fh, fl], 3).contiguous().view(-1).view(torch.uint8)
    off = (f.numel() + 255) // 256 * 256
    buf = torch.zeros(off + 1024, dtype=torch.uint8, device=Wr.device)
    buf[: f.numel()].copy_(f)
    return buf, [off, 0, 0]
# ---- M128 lane BX: BF16 exchange partials for the m128 split-K kernels (readable .replace() templates over the
# int08m3 _U30ML_SRC / _U30SB_SRC). OKCM8_BX bit 0: the in-pair DSMEM push (short warpgroup -> owner, 32 -> 16 KB);
# bit 1: the mode-2 (qkv) global reduce-scatter partials (24 -> 12 KB published / loaded per owner); bit 2: the
# mode-5 (pooler) short-warpgroup ws partials (32 -> 16 KB). Partials are rounded once to BF16 (2 per 32-bit word,
# low half = even element); the receiver adds them into its FP32 accumulator; the output is rounded once at the end.
# OKCM8_BX 0 (default) compiles the original code paths unchanged.
BX_MACRO = """#ifndef OKCM8_BX
#define OKCM8_BX 0
#endif
"""
BX_HELPERS = """__device__ __forceinline__ void st_async_u4(uint32_t raddr, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "r"(a), "r"(b), "r"(c), "r"(d), "r"(rbar) : "memory");
}
__device__ __forceinline__ float bx_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bx_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint32_t bx_pk(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void st_gl_u2(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ float4 ld_cg_bf4(const void* p) {
  uint32_t a, b;
  asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];" : "=r"(a), "=r"(b) : "l"(p) : "memory");
  return make_float4(bx_lo(a), bx_hi(a), bx_lo(b), bx_hi(b));
}
"""
PUSH_OLD = """#pragma unroll
    for (int j = 0; j < C::NJ; ++j)
      st_async_v4(rb + (uint32_t)((j * 128 + t128) * 16), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3], rm);
"""
PUSH_NEW = """    if constexpr ((OKCM8_BX & 1) != 0) {
#pragma unroll
      for (int jp = 0; jp < C::NJ / 2; ++jp)
        st_async_u4(rb + (uint32_t)((jp * 128 + t128) * 16), bx_pk(acc[8 * jp], acc[8 * jp + 1]),
                    bx_pk(acc[8 * jp + 2], acc[8 * jp + 3]), bx_pk(acc[8 * jp + 4], acc[8 * jp + 5]),
                    bx_pk(acc[8 * jp + 6], acc[8 * jp + 7]), rm);
    } else {
""" + PUSH_OLD + """    }
"""
RECV_OLD = """#pragma unroll
    for (int j = 0; j < C::NJ; ++j) {
      const float4 q = ld_sh_v4(recv + (uint32_t)((j * 128 + t128) * 16));
      acc[4 * j] += q.x; acc[4 * j + 1] += q.y; acc[4 * j + 2] += q.z; acc[4 * j + 3] += q.w;
    }
"""
RECV_NEW = """    if constexpr ((OKCM8_BX & 1) != 0) {
#pragma unroll
      for (int jp = 0; jp < C::NJ / 2; ++jp) {
        const uint4 q = ld_sh_u4(recv + (uint32_t)((jp * 128 + t128) * 16));
        acc[8 * jp] += bx_lo(q.x); acc[8 * jp + 1] += bx_hi(q.x); acc[8 * jp + 2] += bx_lo(q.y); acc[8 * jp + 3] += bx_hi(q.y);
        acc[8 * jp + 4] += bx_lo(q.z); acc[8 * jp + 5] += bx_hi(q.z); acc[8 * jp + 6] += bx_lo(q.w); acc[8 * jp + 7] += bx_hi(q.w);
      }
    } else {
""" + RECV_OLD + """    }
"""
EXPECT_OLD = "    mbar_expect_tx_p(rbar, (uint32_t)C::RECV, l0);\n"
EXPECT_NEW = "    mbar_expect_tx_p(rbar, (uint32_t)((OKCM8_BX & 1) ? C::RECV / 2 : C::RECV), l0);\n"
RSPUB_OLD = """#pragma unroll
      for (int j = 0; j < C::NJ; ++j)
        if (j < JLO || j >= JHI) st_gl_f4(wsw + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
"""
RSPUB_NEW = """      if constexpr ((OKCM8_BX & 2) != 0) {
        uint2* wsw2 = reinterpret_cast<uint2*>(a.ws) + (size_t)((tile * 2 + h) * 4 + Q) * C::NJ * 128 + t128;
#pragma unroll
        for (int j = 0; j < C::NJ; ++j)
          if (j < JLO || j >= JHI) st_gl_u2(wsw2 + j * 128, bx_pk(acc[4 * j], acc[4 * j + 1]), bx_pk(acc[4 * j + 2], acc[4 * j + 3]));
      } else {
""" + RSPUB_OLD + """      }
"""
RSLD_OLD = """        for (int jj = 0; jj < JN; ++jj) v[i][jj] = ld_cg_f4(wsr + (size_t)(q2 * C::NJ + JLO + jj) * 128);
"""
RSLD_NEW = """        for (int jj = 0; jj < JN; ++jj)
          v[i][jj] = (OKCM8_BX & 2) ? ld_cg_bf4(reinterpret_cast<const uint2*>(a.ws) + (size_t)((tile * 2 + h) * 4) * C::NJ * 128 + t128 +
                                                (size_t)(q2 * C::NJ + JLO + jj) * 128)
                                    : ld_cg_f4(wsr + (size_t)(q2 * C::NJ + JLO + jj) * 128);
"""
M5PUB_OLD = """      float4* dst = a.ws + (size_t)(((rt * 2 + p) * 2 + h) * C::NJ) * 128 + t128;
#pragma unroll
      for (int j = 0; j < C::NJ; ++j) st_gl_f4(dst + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
"""
M5PUB_NEW = """      float4* dst = a.ws + (size_t)(((rt * 2 + p) * 2 + h) * C::NJ) * 128 + t128;
      if constexpr ((OKCM8_BX & 4) != 0) {
        uint2* dst2 = reinterpret_cast<uint2*>(a.ws) + (size_t)(((rt * 2 + p) * 2 + h) * C::NJ) * 128 + t128;
#pragma unroll
        for (int j = 0; j < C::NJ; ++j) st_gl_u2(dst2 + j * 128, bx_pk(acc[4 * j], acc[4 * j + 1]), bx_pk(acc[4 * j + 2], acc[4 * j + 3]));
      } else {
#pragma unroll
      for (int j = 0; j < C::NJ; ++j) st_gl_f4(dst + j * 128, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      }
"""
M5LD_OLD = """        for (int jj = 0; jj < JH; ++jj) { v0[jj] = ld_cg_f4(w0 + jj * 128); v1[jj] = ld_cg_f4(w1 + jj * 128); }
"""
M5LD_NEW = """        for (int jj = 0; jj < JH; ++jj) {
          if constexpr ((OKCM8_BX & 4) != 0) {
            const uint2* w0b = reinterpret_cast<const uint2*>(a.ws) + (size_t)((((rt * 2 + 0) * 2 + h) * C::NJ + JLO) * 128) + t128;
            const uint2* w1b = reinterpret_cast<const uint2*>(a.ws) + (size_t)((((rt * 2 + 1) * 2 + h) * C::NJ + JLO) * 128) + t128;
            v0[jj] = ld_cg_bf4(w0b + jj * 128); v1[jj] = ld_cg_bf4(w1b + jj * 128);
          } else {
            v0[jj] = ld_cg_f4(w0 + jj * 128); v1[jj] = ld_cg_f4(w1 + jj * 128);
          }
        }
"""


def _rep(s, old, new, cnt):
    c = s.count(old)
    assert c == cnt, ("BX anchor", old[:60], c, cnt)
    return s.replace(old, new)


def bx_common(s, npush):
    s = _rep(s, "#ifndef OKCM8_ST\n", BX_MACRO + "#ifndef OKCM8_ST\n", 1)
    s = _rep(s, "__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {", BX_HELPERS + "__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {", 1)
    s = _rep(s, PUSH_OLD, PUSH_NEW, npush)
    s = _rep(s, RECV_OLD, RECV_NEW, npush)
    s = _rep(s, EXPECT_OLD, EXPECT_NEW, npush)
    return s


def bx_u30ml(s):
    s = bx_common(s, 2)
    s = _rep(s, RSPUB_OLD, RSPUB_NEW, 2)
    s = _rep(s, RSLD_OLD, RSLD_NEW, 2)
    s = _rep(s, M5PUB_OLD, M5PUB_NEW, 1)
    s = _rep(s, M5LD_OLD, M5LD_NEW, 1)
    return s


def bx_u30sb(s):
    return bx_common(s, 1)

# ---- M128 BX lanes: same sources with the BF16-exchange templates applied, renamed namespaces, same packers
_U30MLBX_SRC = bx_u30ml(_U30ML_SRC).replace("u30ml", "u30mlbx")
_U30MLBX_HOST = ""
U30MLBX_CFLAGS = ["-DOKCM8_BX=7"]
U30MLBX_PACK = U30ML_PACK
_U30SBBX_SRC = bx_u30sb(_U30SB_SRC).replace("u30sb", "u30sbbx")
_U30SBBX_HOST = ""
U30SBBX_CFLAGS = ["-DOKCM8_BX=1"]
U30SBBX_PACK = U30SB_PACK
_R8R_BF16X = ("u30mlbx", "u30sbbx")    # BF16 exchange partials: verified at the task tolerance
# ---- M128 lane QKBX: BF16 exchange partials for the live qkv m129..256 kernel u30qk kqa / kqa2, EG 0 path only
# (readable .replace() templates on _U30QK_SRC; U30QK_BX 0 = original code). The send-half partial (72 columns x
# 64 tokens, FP32 in registers) is published to the L2 workspace as BF16 pairs (9 x uint2 per thread = 9 KB per CTA
# instead of 18 KB); the partner's producer bulk-copies 9 KB into its rx buffer; the consumer adds the BF16 values
# into its FP32 accumulator, the output is rounded once. U30QK_BX bit 0 = BF16 partials; bit 1 = DIRECT reader (the
# producer only arrives on rxbar after its flag acquire, the consumer loads the partner's slot from L2 with ld.cg).
QK_MACRO = """#ifndef U30QK_BX
#define U30QK_BX 0
#endif
"""
QK_HELPERS = """__device__ __forceinline__ uint32_t qbx_pk(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void qbx_st_u2(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(p), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ uint2 qbx_ld_sh_u2(uint32_t addr) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(addr) : "memory");
  return v;
}
"""
QK_PUB_OLD = """        float4* dst = a.ws + ((size_t)pid * 2 + (kh ^ 1)) * HV;
#pragma unroll
        for (int q = 0; q < 9; q++) st_gl_v4f(dst + q * 128 + ci, accs[4 * q], accs[4 * q + 1], accs[4 * q + 2], accs[4 * q + 3]);
        if (dbg != nullptr && ci == 0) dbg[4] = gtime();
      }
      if (i == FD"""
QK_PUB_NEW = """        if constexpr ((U30QK_BX & 1) != 0) {
          // the BF16 conversion is plain arithmetic on the wgmma accumulators: tie accs to an asm volatile so it
          // cannot be hoisted above wg_wait<1>() (the last dual-phase group may still be in flight there)
#pragma unroll
          for (int j = 0; j < 36; j++) fence_reg(accs[j]);
          uint2* dst2 = reinterpret_cast<uint2*>(a.ws) + ((size_t)pid * 2 + (kh ^ 1)) * HV;
#pragma unroll
          for (int q = 0; q < 9; q++)
            qbx_st_u2(dst2 + q * 128 + ci, qbx_pk(accs[4 * q], accs[4 * q + 1]), qbx_pk(accs[4 * q + 2], accs[4 * q + 3]));
        } else {
        float4* dst = a.ws + ((size_t)pid * 2 + (kh ^ 1)) * HV;
#pragma unroll
        for (int q = 0; q < 9; q++) st_gl_v4f(dst + q * 128 + ci, accs[4 * q], accs[4 * q + 1], accs[4 * q + 2], accs[4 * q + 3]);
        }
        if (dbg != nullptr && ci == 0) dbg[4] = gtime();
      }
      if (i == FD"""
QK_RX_OLD = """        mbar_expect_tx(rxbar, 18432u);
        bulk_g2s<0>(rxs, a.ws + ((size_t)pid * 2 + kh) * HV, 18432u, rxbar, pol);"""
QK_RX_NEW = """        if constexpr ((U30QK_BX & 2) != 0) {
          mbar_arrive(rxbar);
        } else if constexpr ((U30QK_BX & 1) != 0) {
          mbar_expect_tx(rxbar, 9216u);
          bulk_g2s<0>(rxs, reinterpret_cast<const uint2*>(a.ws) + ((size_t)pid * 2 + kh) * HV, 9216u, rxbar, pol);
        } else {
        mbar_expect_tx(rxbar, 18432u);
        bulk_g2s<0>(rxs, a.ws + ((size_t)pid * 2 + kh) * HV, 18432u, rxbar, pol);
        }"""
QK_ADD_OLD = """    add_rx_smem<36, 9, 0>(acck, rxs, ci);"""
QK_ADD_NEW = """    if constexpr ((U30QK_BX & 2) != 0) {
      const size_t sl = ((size_t)pid * 2 + kh) * HV;
#pragma unroll
      for (int q = 0; q < 9; q++) {
        float4 v;
        if constexpr ((U30QK_BX & 1) != 0) {
          uint32_t u0, u1;
          asm volatile("ld.global.cg.v2.b32 {%0, %1}, [%2];" : "=r"(u0), "=r"(u1) : "l"(reinterpret_cast<const uint2*>(a.ws) + sl + q * 128 + ci) : "memory");
          v = make_float4(__uint_as_float(u0 << 16), __uint_as_float(u0 & 0xffff0000u), __uint_as_float(u1 << 16), __uint_as_float(u1 & 0xffff0000u));
        } else {
          v = ld_cg_v4(a.ws + sl + q * 128 + ci);
        }
        acck[4 * q] += v.x; acck[4 * q + 1] += v.y; acck[4 * q + 2] += v.z; acck[4 * q + 3] += v.w;
      }
    } else if constexpr ((U30QK_BX & 1) != 0) {
#pragma unroll
      for (int q = 0; q < 9; q++) {
        const uint2 v = qbx_ld_sh_u2(rxs + (q * 128 + ci) * 8);
        acck[4 * q] += __uint_as_float(v.x << 16); acck[4 * q + 1] += __uint_as_float(v.x & 0xffff0000u);
        acck[4 * q + 2] += __uint_as_float(v.y << 16); acck[4 * q + 3] += __uint_as_float(v.y & 0xffff0000u);
      }
    } else {
    add_rx_smem<36, 9, 0>(acck, rxs, ci);
    }"""


def _qrep(s, old, new, cnt):
    c = s.count(old)
    assert c == cnt, ("QKBX anchor", old[:60], c, cnt)
    return s.replace(old, new)


def qkbx_u30qk(s):
    s = _qrep(s, "namespace u30qk {\n", "namespace u30qk {\n" + QK_MACRO, 1)
    s = _qrep(s, "__device__ __forceinline__ float4 ld_cg_v4(const void* p) {", QK_HELPERS + "__device__ __forceinline__ float4 ld_cg_v4(const void* p) {", 1)
    s = _qrep(s, QK_PUB_OLD, QK_PUB_NEW, 2)
    s = _qrep(s, QK_RX_OLD, QK_RX_NEW, 2)
    s = _qrep(s, QK_ADD_OLD, QK_ADD_NEW, 2)
    s = _qrep(s, "  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16",
              "  TORCH_CHECK(U30QK_BX == 0 || (variant != 4308 && variant != 4306), \"u30qk BX: EG 0 variants only\");\n"
              "  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16", 1)
    return s

# ---- M128 QKBX lane: u30qk with BF16 L2 exchange partials (EG 0 variant 4405 only)
_U30QKBX_SRC = qkbx_u30qk(_U30QK_SRC).replace("u30qk", "u30qkbx")
_U30QKBX_HOST = ""
U30QKBX_CFLAGS = ["-DU30QK_BX=1"]


def U30QKBX_PACK(w, layer, n, variant):
    if variant != 4405:
        raise ValueError("u30qkbx: variant 4405 (EG 0) only")
    return U30QK_PACK(w, layer, n, variant)


_R8R_BF16X = _R8R_BF16X + ("u30qkbx",)
_r8r_th = [_r8th.Thread(target=_r8r_build, args=(ns,)) for ns in ['r3rz', 'r8lt', 'r10qk7', 'r10ro', 'r11qka', 'r11rtm', 'r11rto', 'r12qkb', 'r12rsb', 'r12mdc', 'r14sma', 'r14kxl', 'u30qk', 'u32o', 'u30rs', 'u30ml', 'u30sb', 'ttm9', 'u30un', 'u31m1', 't16cp', 'f11b', 'u30mlbx', 'u30sbbx', 'u30qkbx']]
for _t in _r8r_th:
    _t.start()
for _t in _r8r_th:
    _t.join()
for _ns, _e in _R8R_BUILD_ERR.items():
    print("R8ROUTE build-fallback %s %s" % (_ns, _e), flush=True)
def _r8r_gen(runs):
    """(layer, m_lo, m_hi, namespace, variant) runs -> {(layer, m): (namespace, variant)}."""
    return {(layer, m): (ns, v) for layer, lo, hi, ns, v in runs for m in range(lo, hi + 1)}
_R8R_GENS = [_r8r_gen(g) for g in [
    [('o', 2, 8, 'r14sma', 242), ('o', 16, 16, 'r12mdc', 2401), ('o', 120, 128, 'r10ro', 115),
     ('o', 256, 256, 'r8lt', 5), ('pooler', 24, 32, 'r12rsb', 2833), ('qkv_gate', 1, 1, 'r12qkb', 2022),
     ('qkv_gate', 8, 8, 'r11qka', 858), ('qkv_gate', 16, 16, 'r14kxl', 615), ('qkv_gate', 17, 32, 'r10qk7', 50),
     ('qkv_gate', 256, 256, 'r8lt', 0), ('router', 1, 1, 'r11rto', 143), ('router', 2, 8, 'r11rtm', 100),
     ('unpooler', 256, 256, 'r8lt', 4)],
    [('qkv_gate', 129, 256, 'u30qk', 4405)],  # HARVEST H2: release step d/FD retune
    [('o', 17, 32, 'u32o', 101)],
    [('router', 225, 256, 'u30rs', 519)],
    [('o', 1, 1, 'r14sma', 242)],
    [('pooler', 113, 128, 'u30ml', 5), ('qkv_gate', 113, 128, 'u30ml', 2)],
    [('unpooler', 113, 128, 'u30sb', 128)],
    [('pooler', 176, 192, 'ttm9', 1), ('pooler', 216, 256, 'ttm9', 1)],
    [('unpooler', 8, 8, 'u30un', 936)],
    [('unpooler', 1, 1, 'u31m1', 3001)],
    [('pooler', 16, 16, 't16cp', 1615), ('unpooler', 16, 16, 't16cp', 1625)],
    [('o', 9, 15, 'r12mdc', 2401)],
    [('pooler', 2, 8, 'f11b', 45)],
    [('router', 17, 32, 'r11rtm', 85)],  # HARVEST H1: fi::rtk FI 1 (judge 50604b53)
    [('router', 16, 16, 'r11rtm', 85)],  # HARVEST H1b (pod -0.06..-0.13)
    [('router', 2, 8, 'r3rz', 214)],
    [('qkv_gate', 113, 128, 'u30mlbx', 2)],  # M128 BX 7: BF16 pair + reduce-scatter partials (judge 6b645f13)
    [('unpooler', 113, 128, 'u30sbbx', 128)],  # M128 BX 1: BF16 pair partials (judge 6b645f13)
    [('qkv_gate', 129, 256, 'u30qkbx', 4405)],  # M128 QKBX: BF16 L2 pair partials (judge c35631df)
    [('pooler', 128, 128, 'u30mlbx', 5)],  # Pooler BX candidate: check route activation and correctness.
]]
_R8R_ROUTES = {k: v for g in _R8R_GENS for k, v in sorted(g.items())}  # every route verified


def _r8r_items():
    """Route generations in integration order, each sorted: older routes are packed and verified first (exactly their
    order before the newer generation existed); a newer route for the same (layer, m) wins only if it verifies."""
    return [kv for g in _R8R_GENS for kv in sorted(g.items())]
_R8R_LANES = ['r3rz', 'r8lt', 'r10qk7', 'r10ro', 'r11qka', 'r11rtm', 'r11rto', 'r12qkb', 'r12rsb', 'r12mdc', 'r14sma', 'r14kxl', 'u30qk', 'u32o', 'u30rs', 'u30ml', 'u30sb', 'ttm9', 'u30un', 'u31m1', 't16cp', 'f11b', 'u30mlbx', 'u30sbbx', 'u30qkbx']
_R8R_RUN = {_ns: getattr(R8_EXT[_ns], _ns + '_run') for _ns in _R8R_LANES if _ns in R8_EXT}
_R8R_PACK = {_ns: globals()[_ns.upper() + '_PACK'] for _ns in _R8R_LANES if _ns in R8_EXT}
def _r8r_n(layer, m):
    return 1024 if (layer == "unpooler" and m <= 8) else _R8R_LAYERS[layer][0]
_R8R_LAYERS = {'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192), 'unpooler': (8192, 4096), 'router': (256, 8192)}
_r8r_base_prepare = prepare
_r8r_base_kernel_fn = kernel_fn
def prepare(weights):
    state = _r8r_base_prepare(weights)
    w = {k: v.contiguous() for k, v in weights.items()}
    packs, routes, bad = {}, {}, set()
    for (layer, m), (ns, variant) in _r8r_items():
        key = (ns, layer, _r8r_n(layer, m), variant)
        if key in packs or key in bad:
            continue
        try:
            Wp, params = _R8R_PACK[ns](w, layer, key[2], variant)
            packs[key] = (Wp, [int(v) for v in params])
        except Exception as e:
            bad.add(key)
            print("R8ROUTE pack-fallback %s %s v%d: %s" % (ns, layer, variant, type(e).__name__), flush=True)
    gen = torch.Generator(device="cuda").manual_seed(4242)
    for (layer, m), (ns, variant) in _r8r_items():
        n = _r8r_n(layer, m)
        key = (ns, layer, n, variant)
        if key not in packs:
            continue
        K = _R8R_LAYERS[layer][1]
        x = torch.randn((m, K), generator=gen, device="cuda").to(torch.bfloat16)
        if ns in _R8R_BF16X:                       # two probe rows (one nonzero entry, a power of two)
            x[0].zero_(); x[0, 77] = 32.0; x[m - 1].zero_(); x[m - 1, K - 5] = -8.0
        out = torch.empty((m, n), device="cuda", dtype=torch.float32 if layer == "router" else torch.bfloat16)
        Wp, params = packs[key]
        try:
            _R8R_RUN[ns](variant, Wp, x, out, params)
            torch.cuda.synchronize()
            ref = x.double() @ w[layer][:n].double().T
            err = float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            ok = bool(torch.isfinite(out).all()) and err <= (1e-5 if layer == "router" else 1e-2 if ns in _R8R_BF16X else 2e-3)
            if ok and ns in _R8R_BF16X:
                pr = (out[[0, m - 1]].double() - ref[[0, m - 1]]).norm(dim=1) / ref[[0, m - 1]].norm(dim=1).clamp(min=1e-30)
                ok = float(pr.max()) <= 1e-3
        except Exception as e:
            ok, err = False, float("nan")
            print("R8ROUTE launch-fallback %s %s m%d v%d: %s" % (ns, layer, m, variant, type(e).__name__), flush=True)
        if ok:
            routes[(layer, m)] = (ns, variant)
        else:
            print("R8ROUTE verify-fallback %s %s m%d v%d err %.2e" % (ns, layer, m, variant, err), flush=True)
    state["r8"] = packs
    state["r8routes"] = routes
    torch.cuda.synchronize()
    return state
def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, m = cfg["layer"], x.shape[0]
    r = state.get("r8routes", _R8R_ROUTES).get((layer, m))
    if r is not None and x.is_contiguous():
        ns, variant = r
        n = cfg["n"]
        Wp, params = state["r8"][(ns, layer, n, variant)]
        out = torch.empty((m, n), device=x.device, dtype=torch.float32 if layer == "router" else torch.bfloat16)
        _R8R_RUN[ns](variant, Wp, x, out, params)
        return out
    return _r8r_base_kernel_fn(data, state)

def _r14f_i32(t):
    return torch.where(t>=2**31,t-2**32,t).int()
def _r14f_pack(w):
    if tuple(w.shape)!=(4096,8192) or w.dtype!=torch.bfloat16: return None
    N,K=w.shape
    bits=w.contiguous().view(torch.int16).int()&65535
    hi=(bits>>8)&127
    hist=torch.bincount(hi.flatten(),minlength=128).cpu()
    base=int(torch.stack([hist[b:b+8].sum() for b in range(121)]).argmax())
    good=(hi>=base)&(hi<base+8)
    d=torch.where(good,hi-base,0)
    sg=bits>>15
    lo=bits&255
    d5,s5,l5=(t.view(N,8,4,2,32,4).permute(1,0,4,2,3,5).reshape(8,N,32,4,8).long() for t in (d,sg,lo))
    L0=(l5[...,:4]<<torch.arange(0,32,8,device=w.device)).sum(-1)
    L1=(l5[...,4:]<<torch.arange(0,32,8,device=w.device)).sum(-1)
    nib=torch.tensor([0,8,16,24,4,12,20,28],device=w.device)
    sp=torch.tensor([7,15,23,31,11,19,27,3],device=w.device)
    C=((d5<<nib)|(s5<<sp)).sum(-1)
    dround=(C[...,None]>>nib)&7
    sround=(C[...,None]>>sp)&1
    loround=torch.cat([((L0[...,None]>>torch.arange(0,32,8,device=w.device))&255),((L1[...,None]>>torch.arange(0,32,8,device=w.device))&255)],-1)
    restored=(sround<<15)|((dround+base)<<8)|loround
    restored=restored.reshape(8,N,32,4,2,4).permute(1,0,3,4,2,5).reshape(N,K)
    r,k=(~good).nonzero(as_tuple=True)
    restored[r,k]=bits[r,k].long()
    if not torch.equal(restored,bits.long()): return None
    cnt=torch.bincount(r,minlength=N)
    ecap=int(cnt.max())+1
    if ecap>32:return None
    tab=torch.zeros((N,ecap,4),device=w.device,dtype=torch.int64)
    tab[:,:,0]=0xffffffff
    st=cnt.cumsum(0)-cnt
    slots=torch.arange(len(r),device=w.device)-st[r]
    tab[r,slots,0]=k
    tab[r,slots,1]=bits[r,k].long()
    tab[r,slots,2]=(bits[r,k]&0x80ff).long()|(base<<8)
    stream=_r14f_i32(torch.stack([L0,L1,C],dim=2)).contiguous().view(torch.uint8).reshape(-1)
    esc=_r14f_i32(tab).view(torch.uint8).view(-1)
    return torch.cat([stream,esc]).contiguous(),[stream.numel(),ecap,base*0x01010101]
_r14f_prepare_base=prepare
_r14f_kernel_base=kernel_fn
def prepare(weights):
    state=_r14f_prepare_base(weights)
    state['r14f_pooler']=_r14f_pack(weights['pooler'])
    return state
def kernel_fn(data,state):
    cfg=data['config']
    if True and cfg['layer']=='pooler' and cfg['m']==1 and tuple(data['x'].shape)==(1,8192) and data['x'].dtype==torch.bfloat16 and data['x'].is_contiguous() and state.get('r14f_pooler') is not None:
        wp,p=state['r14f_pooler']
        out=torch.empty((1,4096),device=data['x'].device,dtype=torch.bfloat16)
        _r14f_ext.r14fresh_run(10,wp,data['x'],out,p)
        return out
    return _r14f_kernel_base(data,state)


# ====================================================================== CODEC lane (u1030): F11-R pooler m1
# Exact sub-12-bit weights for pooler m1: raw low byte + 3 code bits (sign, exponent pair delta) in rotation-tiled
# code words, 8-binade window aligned by an exact power-of-2 scale (output * 2^-j), ~1.35% escapes restored exactly
# from a per-row CSR (cp.async to smem after the x barrier, applied in-loop at unit 4). 11.44 bits/w vs 12.01.


def _c11_pack(w):
    """pooler W [4096, 8192] bf16 -> (F11-R packed uint8 tensor, params) or None (fallback to the base route).
    F11-R: 8-binade exponent window aligned to e = 0 mod 8 by the exact scale 2^j (out * 2^-j in the kernel); per
    weight raw low byte + (sign, c1, c2) code bits in 3 rotation-tiled code words per 32 weights; escapes (outside the
    window) decode to c0 = 2^(E0'-127) and are corrected from a per-row 16-B aligned CSR of (true' << 16 | k)."""
    if tuple(w.shape) != (4096, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda:
        return None
    N, K, U = 4096, 8192, 8
    dev = w.device
    bits = w.contiguous().view(torch.int16).int() & 0xFFFF
    e = (bits >> 7) & 0xFF
    hist = torch.bincount(e.flatten(), minlength=256).cpu()
    E0 = 1 + int(torch.stack([hist[b:b + 8].sum() for b in range(1, 248)]).argmax())
    j = (8 - E0 % 8) % 8
    E0p = E0 + j
    if E0p > 240:
        return None
    inwin = (e >= E0) & (e <= E0 + 7)
    sb = torch.where(inwin, bits + (j << 7), torch.zeros_like(bits))
    low = sb & 0xFF
    c = torch.where(inwin, ((sb >> 7) & 0xFF) - E0p, torch.zeros_like(sb))
    s = (sb >> 15) & 1
    c1, c2 = (c >> 1) & 1, (c >> 2) & 1
    r, k = (~inwin).nonzero(as_tuple=True)
    tv = w[r, k].float() * (2.0 ** j)
    tb = tv.to(torch.bfloat16)
    if r.numel() and (not bool(torch.isfinite(tv).all()) or not torch.equal(tb.float(), tv)):
        return None
    tbits = tb.view(torch.int16).int() & 0xFFFF
    cnt = torch.bincount(r, minlength=N)
    if r.numel() and int(cnt.max()) > 160:
        return None
    # k = u*1024 + g*256 + h*128 + lane*4 + jj  ->  [N, U, g, h, lane, jj]
    sh = (N, U, 4, 2, 32, 4)
    lo6 = low.view(sh).long()
    L = (lo6 << torch.arange(0, 32, 8, device=dev)).sum(-1)                  # [N, U, g, h, lane]
    lowp = L.permute(1, 0, 3, 4, 2).contiguous()                              # [U, N, h, lane, g]
    s6, a6, b6 = (t.view(sh).permute(0, 1, 4, 2, 3, 5).reshape(N, U, 32, 8, 4).long() for t in (s, c1, c2))
    XYZ = torch.zeros((3, N, U, 32), dtype=torch.long, device=dev)
    for b in range(4):
        pl = {0: ((0, 8 * b + 10), (0, 8 * b + 3), (0, 8 * b + 4)), 1: ((0, 8 * b + 13), (0, 8 * b + 6), (0, 8 * b + 7)),
              2: ((1, 8 * b + 9), (1, 8 * b + 2), (1, 8 * b + 3)), 3: ((1, 8 * b + 12), (1, 8 * b + 5), (1, 8 * b + 6)),
              4: ((2, 8 * b + 9), (2, 8 * b + 2), (2, 8 * b + 3)), 5: ((2, 8 * b + 12), (2, 8 * b + 5), (2, 8 * b + 6)),
              6: ((2, 8 * b + 7), (2, 8 * b), (0, 8 * b + 1)), 7: ((1, 8 * b + 7), (1, 8 * b), (0, 8 * b))}
        for i in range(8):
            for (wd, pos), f in zip(pl[i], (s6, a6, b6)):
                XYZ[wd] |= f[..., i, b] << (pos % 32)
    # exactness: rebuild every high byte with the kernel's 17-op H formulas, interleave, compare all 33.5 M weights
    M32 = 0xFFFFFFFF
    T0 = (E0p >> 1) * 0x01010101
    X, Y, Z = XYZ[0], XYZ[1], XYZ[2]
    rr = lambda v, n: ((v >> n) | (v << (32 - n))) & M32
    H = [(rr(X, 3) & 0x83838383) | T0, (rr(X, 6) & 0x83838383) | T0, (rr(Y, 2) & 0x83838383) | T0,
         (rr(Y, 5) & 0x83838383) | T0, (rr(Z, 2) & 0x83838383) | T0, (rr(Z, 5) & 0x83838383) | T0,
         (Z & 0x81818181) | (X & 0x02020202) | T0, (Y & 0x81818181) | (rr(X, 31) & 0x02020202) | T0]
    Hs = torch.stack(H, -1).view(N, U, 32, 4, 2)                              # [N, U, lane, g, h]
    hb = (Hs[..., None] >> torch.arange(0, 32, 8, device=dev)) & 0xFF        # [N, U, lane, g, h, jj]
    dec = (hb << 8) | lo6.permute(0, 1, 4, 2, 3, 5)
    want = torch.where(inwin, sb, torch.full_like(sb, (E0p >> 1) << 8)).view(sh).permute(0, 1, 4, 2, 3, 5).long()
    if not torch.equal(dec, want):
        return None
    # stream: per (unit u, row pair rp) block of 704 words: 4 low planes, codeA (X0 Y0 Z0 X1), codeB (Y1 Z1)
    blk = torch.zeros((U, N // 2, 704), dtype=torch.long, device=dev)
    blk[:, :, 0:128] = lowp[:, 0::2, 0].reshape(U, N // 2, 128)
    blk[:, :, 128:256] = lowp[:, 0::2, 1].reshape(U, N // 2, 128)
    blk[:, :, 256:384] = lowp[:, 1::2, 0].reshape(U, N // 2, 128)
    blk[:, :, 384:512] = lowp[:, 1::2, 1].reshape(U, N // 2, 128)
    cA = XYZ.permute(2, 1, 3, 0)                                              # [U, N, lane, 3]
    blk[:, :, 512:640] = torch.stack([cA[:, 0::2, :, 0], cA[:, 0::2, :, 1], cA[:, 0::2, :, 2], cA[:, 1::2, :, 0]],
                                     -1).reshape(U, N // 2, 128)
    blk[:, :, 640:704] = torch.stack([cA[:, 1::2, :, 1], cA[:, 1::2, :, 2]], -1).reshape(U, N // 2, 64)
    # escapes: per row bank-spread order (capacity-aware greedy, CPU): each 32-entry round reads distinct x banks first
    pad = (cnt + 3) // 4 * 4
    start = torch.cumsum(pad, 0) - pad
    total = int(pad.sum())
    ent = torch.zeros(max(total, 4), dtype=torch.long, device=dev)
    if r.numel():
        import numpy as np
        rc, kc, tc = r.cpu().numpy(), k.cpu().numpy(), tbits.cpu().numpy()
        cn, st = cnt.cpu().numpy(), start.cpu().numpy()
        fr = np.zeros(N + 1, dtype=np.int64)
        fr[1:] = np.cumsum(cn)
        out = np.zeros(max(total, 4), dtype=np.int64)
        for n in range(N):
            a, z = fr[n], fr[n + 1]
            ks, ts = kc[a:z], tc[a:z]
            m = z - a
            R = (m + 31) // 32
            cap = [32] * (R - 1) + [m - 32 * (R - 1)]
            bk = ks % 32
            rounds = [[] for _ in range(R)]
            for b in sorted(range(32), key=lambda b: -int((bk == b).sum())):
                cntr = [0] * R
                for i in np.nonzero(bk == b)[0]:
                    rr_ = min((x for x in range(R) if cap[x] > 0), key=lambda x: (cntr[x], -cap[x]))
                    rounds[rr_].append(i)
                    cntr[rr_] += 1
                    cap[rr_] -= 1
            o = np.array([i for q in rounds for i in q], dtype=np.int64)
            out[st[n]:st[n] + m] = (ts[o].astype(np.int64) << 16) | ks[o].astype(np.int64)
        ent = torch.from_numpy(out).to(dev)
        # exactness of the escape path: every entry restores its weight (through the descriptor, as the kernel reads)
        idx = torch.arange(total, device=dev)
        row_of = torch.repeat_interleave(torch.arange(N, device=dev), pad)
        valid = (idx - start[row_of]) < cnt[row_of]
        e_k = ent[:total][valid] & 0x1FFF
        e_v = (ent[:total][valid] >> 16) & 0xFFFF
        rec = torch.where(inwin, sb, torch.zeros_like(sb)).long()
        rec[row_of[valid], e_k] = e_v
        recf = (rec.int() << 16).view(torch.float32) * (2.0 ** -j)
        if int(valid.sum()) != r.numel() or not torch.equal(recf, w.float()):
            return None
    desc = (start // 4) | (cnt.long() << 24)
    i32 = lambda v: torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)
    data = torch.cat([i32(blk).view(torch.uint8).reshape(-1), i32(desc).view(torch.uint8).reshape(-1),
                      i32(ent).view(torch.uint8).reshape(-1)]).contiguous()
    import struct
    fb = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    return data, [U * (N // 2) * 704 * 4, 0, T0, fb(2.0 ** -j), fb(2.0 ** (E0p - 127)), N]

_c11_prepare_base = prepare
_c11_kernel_base = kernel_fn


def prepare(weights):
    state = _c11_prepare_base(weights)
    st = None
    if _c11_ext is not None:
        try:
            st = _c11_pack(weights["pooler"])
            if st is not None:  # one FP64-checked launch; any failure keeps the base route
                g = torch.Generator(device="cuda").manual_seed(4343)
                x = torch.randn((1, 8192), generator=g, device="cuda").to(torch.bfloat16)
                o = torch.empty((1, 4096), device="cuda", dtype=torch.bfloat16)
                _c11_ext.c11p_run(0, st[0], x, o, st[1])
                torch.cuda.synchronize()
                ref = x.double() @ weights["pooler"].double().T
                err = float((o.double() - ref).norm() / ref.norm().clamp(min=1e-30))
                if not (bool(torch.isfinite(o).all()) and err <= 2e-3):
                    print("C11 verify-fallback err %.2e" % err, flush=True)
                    st = None
            else:
                print("C11 pack-fallback", flush=True)
        except Exception as e:
            print("C11 pack-fallback %s" % type(e).__name__, flush=True)
            st = None
    state["c11_pooler"] = st
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    if cfg["layer"] == "pooler" and cfg["m"] == 1 and tuple(x.shape) == (1, 8192) and x.dtype == torch.bfloat16 \
            and x.is_contiguous() and state.get("c11_pooler") is not None:
        wp, p = state["c11_pooler"]
        out = torch.empty((1, 4096), device=x.device, dtype=torch.bfloat16)
        _c11_ext.c11p_run(0, wp, x, out, p)
        return out
    return _c11_kernel_base(data, state)


# ====================================================================== CM-POOL lane (u1030): pooler m1 JIT tail pool
# CODEC's F11-R pooler m1 kernel (c11p::pk<1,5,7,2,4>: 128 CTAs x 16 warps, warp = one row pair x 8 units of 1024 k,
# unit u + 1 issued when unit u lands, x staged FP32 in shared memory) with TAIL-B's in-CTA just-in-time tail pool
# (cmpp::pkp<5,2,4,T,O>): units 0 .. 7 - T of every warp run the live code; the last T units of the 16 warps of a CTA
# are handed out by a shared-memory counter, claimed only by a warp whose current unit has just landed (the atomic's
# operand depends on that unit's word), issued where the live loop issues its next unit, accumulated in fresh FP32
# registers, warp-reduced and stored to the owner's (unit, row) slot; after one CTA barrier each owner adds its slots in
# fixed order (deterministic, independent of which warp ran a pool unit). Same pack as CODEC (state['c11_pooler']);
# any build / launch / verify failure keeps the CODEC route. Escapes stay with the owner (applied at units 2 / 4).


_CMPP_VARIANT = 122
_cmpp_prepare_base = prepare
_cmpp_kernel_base = kernel_fn


def prepare(weights):
    state = _cmpp_prepare_base(weights)
    ok = False
    st = state.get("c11_pooler")
    if _cmpp_ext is not None and st is not None:
        try:
            g = torch.Generator(device="cuda").manual_seed(4545)
            x = torch.randn((1, 8192), generator=g, device="cuda").to(torch.bfloat16)
            o1 = torch.empty((1, 4096), device="cuda", dtype=torch.bfloat16)
            o2 = torch.empty((1, 4096), device="cuda", dtype=torch.bfloat16)
            _cmpp_ext.cmpp_run(_CMPP_VARIANT, st[0], x, o1, st[1])
            _cmpp_ext.cmpp_run(_CMPP_VARIANT, st[0], x, o2, st[1])
            torch.cuda.synchronize()
            ref = x.double() @ weights["pooler"].double().T
            err = float((o1.double() - ref).norm() / ref.norm().clamp(min=1e-30))
            ok = bool(torch.isfinite(o1).all()) and err <= 2e-3 and bool(torch.equal(o1, o2))
            if not ok:
                print("CMPP verify-fallback err %.2e" % err, flush=True)
        except Exception as e:
            print("CMPP launch-fallback %s" % type(e).__name__, flush=True)
            ok = False
    state["cmpp_ok"] = ok
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["x"]
    if cfg["layer"] == "pooler" and cfg["m"] == 1 and tuple(x.shape) == (1, 8192) and x.dtype == torch.bfloat16 \
            and x.is_contiguous() and state.get("cmpp_ok"):
        wp, p = state["c11_pooler"]
        out = torch.empty((1, 4096), device=x.device, dtype=torch.bfloat16)
        _cmpp_ext.cmpp_run(_CMPP_VARIANT, wp, x, out, p)
        return out
    return _cmpp_kernel_base(data, state)
for _t in _pb_ths:
    _t.join()
if isinstance(_PB_BUILD['_ext'], BaseException):
    raise _PB_BUILD['_ext']
_ext = _PB_BUILD['_ext']
if isinstance(_PB_BUILD['_r14f_ext'], BaseException):
    raise _PB_BUILD['_r14f_ext']
_r14f_ext = _PB_BUILD['_r14f_ext']
if isinstance(_PB_BUILD['_c11_ext'], Exception):
    _c11_e = _PB_BUILD['_c11_ext']
    _c11_ext = None
    print("C11 build-fallback %s" % type(_c11_e).__name__, flush=True)
elif isinstance(_PB_BUILD['_c11_ext'], BaseException):
    raise _PB_BUILD['_c11_ext']
else:
    _c11_ext = _PB_BUILD['_c11_ext']
if isinstance(_PB_BUILD['_cmpp_ext'], Exception):
    _cmpp_e = _PB_BUILD['_cmpp_ext']
    _cmpp_ext = None
    print("CMPP build-fallback %s" % type(_cmpp_e).__name__, flush=True)
elif isinstance(_PB_BUILD['_cmpp_ext'], BaseException):
    raise _PB_BUILD['_cmpp_ext']
else:
    _cmpp_ext = _PB_BUILD['_cmpp_ext']
