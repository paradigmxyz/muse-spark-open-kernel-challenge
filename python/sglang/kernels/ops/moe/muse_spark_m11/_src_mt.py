# SPDX-License-Identifier: Apache-2.0
# Copyright the SGLang contributors.
# M11 code/scale decoding and fragment mapping: gauravjain14/muse-okc-submissions
# @30a2bcf (Apache-2.0). The shared-operand pipeline follows the SM90 grouped
# scheduler pattern in DeepGEMM. No new expert weight layout is constructed.
"""Full-chunk expert groups, bounded scratch, BF16 shared operands / FP32 sums."""


def source(tile, stages):
    """Generate ordinary explicit PTX operand lists for the supported N widths."""
    assert tile in (128, 256) and stages in (1, 2)
    mma = ["template<int N> DEVI void m16_mma(float(&d)[N/8][4],u64 a,u64 b);\n"]
    for n in range(8, tile + 1, 8):
        count = n // 2
        registers = ',"\n "'.join(",".join(f"%{j}" for j in range(i, min(i+16, count)))
                                     for i in range(0, count, 16))
        outputs = ",\n".join(",".join(f'"+f"(d[{j//4}][{j%4}])' for j in range(i, min(i+8, count)))
                              for i in range(0, count, 8))
        mma.append(f'''template<> DEVI void m16_mma<{n}>(float(&d)[{n//8}][4],u64 a,u64 b){{
 asm volatile("{{ .reg .pred p; setp.ne.b32 p,1,0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
 "{{{registers}}}, %{count}, %{count+1}, p,1,1,0,0; }}"
 :{outputs}:"l"(a),"l"(b));
}}
''')
    dispatch = "\n".join(f"case {n}:m16_item<{n},{stages},Phase>(p,f,rb,s);break;" for n in range(8, tile+1, 8))
    return _assemble(mma, tile, stages, dispatch)


def _assemble(mma, tile, stages, dispatch):
    return "".join(mma) + BODY + f'''
template<int Phase> DEVI void m16_phase(M16Params p,int begin,int end,unsigned char *s){{
 constexpr int NRB=Phase==1?64:32;
 for(int task=blockIdx.x;task<(end-begin)*NRB;task+=gridDim.x){{
  const int4 f=p.tiles[begin+task/NRB];
  const int rb=task%NRB;
  switch((f.z+7)&~7){{{dispatch}}}
 }}
}}
extern "C" __global__ void m16_plan(M16Params p){{m16_plan_body<{tile}>(p);}}
extern "C" __global__ void __launch_bounds__(384,1) m16_main(M16Params p){{
 extern __shared__ __align__(1024) unsigned char s[];
 for(int wave=0;wave<p.waves[0];++wave){{
  const int begin=p.waves[wave+1],end=p.waves[wave+2];
  m16_gather(p,begin,end);
  m16_grid(p);
  m16_phase<1>(p,begin,end,s);
  m16_grid(p);
  m16_phase<2>(p,begin,end,s);
  m16_grid(p);
  m16_finish(p,wave,s);
  m16_grid(p);
 }}
}}
'''


BODY = r'''
struct M16Params{
 const u16 *x;const int *ids;const float *tw;
 const unsigned char *w13,*w2;const float *gs13,*gs2,*nw;
 u16 *buf,*inter,*out;float *acc;
 int *counts,*bucket,*slot,*route_wave,*waves,*bar;int4 *tiles;
 int M,count,start,pmax,cap;
};

extern "C" __global__ void m16_bucket(M16Params p){
 const int r=blockIdx.x*blockDim.x+threadIdx.x;
 if(r>=p.pmax)return;
 p.route_wave[r]=-1;
 const int e=p.ids[r]-p.start;
 if(e>=0&&e<p.count){
  const int pos=atomicAdd(p.counts+e,1);
  p.bucket[(size_t)e*p.pmax+pos]=r;
 }
}

template<int T> DEVI void m16_plan_body(M16Params p){
 if(threadIdx.x)return;
 int wave=0,used=0,nt=0;
 p.waves[1]=0;
 for(int e=0;e<p.count;++e){
  int first=0;
  const int count=p.counts[e];
  while(first<count){
    
   const int rest=count-first;
   if(used&&used+((rest+7)&~7)>p.cap){p.waves[++wave+1]=nt;used=0;}
   const int n=min(rest,p.cap-used);
   for(int row=0;row<n;++row){
    const int route=p.bucket[(size_t)e*p.pmax+first+row];
    p.slot[route]=used+row;p.route_wave[route]=wave;
   }
   for(int row=0;row<n;row+=T)
    p.tiles[nt++]=make_int4(e,first+row,min(T,n-row),used+row);
   used+=(n+7)&~7;first+=n;
  }
 }
 p.waves[0]=nt?wave+1:0;
 p.waves[wave+2]=nt;
}

DEVI int m16_xoff(int row,int k,int cap){
 const int tg=(k&63)>>4,jj=(k>>2)&3,r=k&3;
 const int q=16*jj+2*tg+(r&1)+((r>>1)<<3);
 return ((k>>6)*cap+row)*64+(((q>>3)^(row&7))*8)+(q&7);
}

DEVI void m16_grid(M16Params p){
 __syncthreads();
  
 __threadfence();
 __syncthreads();
 if(threadIdx.x==0){
  const int phase=ld_acquire(p.bar+1);
  if(atomicAdd(p.bar,1)==(int)gridDim.x-1){
   atomicExch(p.bar,0);
   __threadfence();
   atomicExch(p.bar+1,phase+1);
  }else while(ld_acquire(p.bar+1)==phase){}
 }
 __syncthreads();
  
 asm volatile("fence.proxy.async.global;":::"memory");
}

DEVI void m16_gather(M16Params p,int begin,int end){
 for(int task=begin+blockIdx.x;task<end;task+=gridDim.x){
  const int4 f=p.tiles[task];
  const int padded=(f.z+7)&~7;
  for(int i=threadIdx.x;i<padded*2048;i+=384){
   const int row=i/2048,k=(i%2048)*2;
   const int route=row<f.z?p.bucket[(size_t)f.x*p.pmax+f.y+row]:0;
   const u32 v=row<f.z?*reinterpret_cast<const u32*>(p.x+(size_t)(route/8)*4096+k):0u;
   const int offset=m16_xoff(f.w+row,k,p.cap);
   *reinterpret_cast<u32*>(p.buf+offset)=v;
   if(row>=f.z)*reinterpret_cast<u32*>(p.inter+offset)=0u;
  }
 }
}

 
 
DEVI void m16_decode(M16Params p,int4 f,int rb,int st,int phase,unsigned char *s){
 const int pub=threadIdx.x-256,rw=pub>>5,lane=pub&31;
 const int parent=rb>>1,physical=(rb&1)*4+rw;
 const int nrb=phase==1?32:16;
 const unsigned char *base=(phase==1?p.w13:p.w2)+((size_t)(f.x*16+st/2)*nrb+parent)*MOE_LBLK;
 const unsigned char *sc=base+32768+physical*(MOE_S8V?512:384)+lane*(MOE_S8V?8:12);
 u32 scales[8];
 if constexpr(MOE_S8V)
  s8o_bf(*reinterpret_cast<const uint2*>(sc),*reinterpret_cast<const uint2*>(sc+256),scales);
 else s6o_bf(*reinterpret_cast<const u32*>(sc),*reinterpret_cast<const u32*>(sc+4),*reinterpret_cast<const u32*>(sc+8),scales);
#pragma unroll
 for(int ck=0;ck<2;++ck)
#pragma unroll
 for(int a=0;a<2;++a){
  const int kk=(st&1)*2+ck;
  const uint4 q=*reinterpret_cast<const uint4*>(base+physical*4096+a*2048+kk*512+lane*16);
  const u32 words[4]={q.x,q.y,q.z,q.w};
#pragma unroll
  for(int jj=0;jj<4;++jj){
   u32 v[4];dequant_o(words[jj],scales[a*4+kk],v[0],v[1],v[2],v[3]);
#pragma unroll
   for(int j=0;j<4;++j){
    const int row=rw*32+a*16+(lane>>2)+8*(j&1);
    const int col=16*jj+2*(lane&3)+8*(j>>1);
    const int off=(ck*128+row)*128+((col/8)^(row&7))*16+(col%8)*2;
    *reinterpret_cast<u32*>(s+off)=v[j];
   }
  }
 }
}

template<int N,int NS,int Phase> DEVI void m16_item(M16Params p,int4 f,int rb,unsigned char *s){
 constexpr int STRIDE=32768+N*256;
 constexpr int BARS=NS*STRIDE>N*132*4?NS*STRIDE:N*132*4;
 const int tid=threadIdx.x;
 const u32 bars=smem_addr(s+BARS);
 if(tid==0){
#pragma unroll
  for(int j=0;j<NS;++j){mbar_init(bars+j*16,1);mbar_init(bars+j*16+8,256);}
  asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
 }
 __syncthreads();
 if(tid>=256){
  for(int st=0;st<32;++st){
   const int slot=st%NS,parity=(st/NS)&1;
   if(tid==256)mbar_wait(bars+slot*16+8,parity^1);
   asm volatile("bar.sync 3,128;":::"memory");
   unsigned char *dst=s+slot*STRIDE;
   m16_decode(p,f,rb,st,Phase,dst);
   asm volatile("fence.proxy.async.shared::cta;":::"memory");
   asm volatile("bar.sync 3,128;":::"memory");
   if(tid==256){
    const u32 full=bars+slot*16;
    mbar_arrive_tx(full,N*256);
#pragma unroll
    for(int ck=0;ck<2;++ck){
     const u16 *src=(Phase==1?p.buf:p.inter)+((size_t)(st*2+ck)*p.cap+f.w)*64;
     bulk_g2s(smem_addr(dst+32768+ck*N*128),src,N*128,full,policy_evict_first());
    }
   }
  }
 }else{
  const int wg=tid/128,lane=tid&31,warp=(tid%128)/32;
  float acc[N/8][4]={};
  for(int st=0;st<32;++st){
   const int slot=st%NS;
   mbar_wait(bars+slot*16,(st/NS)&1);
   const u32 base=smem_addr(s+slot*STRIDE);
   wg_fence();
#pragma unroll
   for(int ck=0;ck<2;++ck)
#pragma unroll
   for(int jj=0;jj<4;++jj){
    const u64 da=wg_desc(base+(ck*128+wg*64)*128)+2*jj;
    const u64 db=wg_desc(base+32768+ck*N*128)+2*jj;
    m16_mma<N>(acc,da,db);
   }
   wg_commit();wg_wait<0>();
    
#pragma unroll
   for(auto &r:acc)
#pragma unroll
   for(auto &v:r)asm volatile("":"+f"(v)::"memory");
   mbar_arrive(bars+slot*16+8);
  }
   
  asm volatile("bar.sync 2,256;":::"memory");
  float *out=reinterpret_cast<float*>(s);
#pragma unroll
  for(int n=0;n<N/8;++n)
#pragma unroll
  for(int j=0;j<4;++j){
   const int row=wg*64+warp*16+(lane>>2)+8*(j>>1);
   const int token=n*8+2*(lane&3)+(j&1);
   out[token*132+row]=acc[n][j]*64.f;
  }
 }
 __syncthreads();
 const float *out=reinterpret_cast<const float*>(s);
 if constexpr(Phase==1){
  for(int i=tid;i<f.z*64;i+=384){
   const int row=i/64,j=i%64,r=16*(j/8)+(j&7);
   const u16 v=mrl_silu_mul(out[row*132+r],out[row*132+r+8],256.f,p.gs13[f.x]);
   p.inter[m16_xoff(f.w+row,rb*64+j,p.cap)]=v;
  }
 }else{
  const float gs=p.gs2[f.x]*256.f;
  for(int i=tid;i<f.z*128;i+=384){
   const int row=i/128,j=i%128;
   p.buf[(size_t)(f.w+row)*4096+rb*128+j]=f2bf(out[row*132+j]*gs);
  }
 }
 __syncthreads();
  
  
 if(tid==0){
#pragma unroll
  for(int j=0;j<NS;++j){
   asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(bars+j*16):"memory");
   asm volatile("mbarrier.inval.shared::cta.b64 [%0];"::"r"(bars+j*16+8):"memory");
  }
 }
 __syncthreads();
}

DEVI void m16_finish(M16Params p,int wave,unsigned char *s){
 const int tid=threadIdx.x,lane=tid&31;
 float *red=reinterpret_cast<float*>(s);
 if(tid<256)for(int t=blockIdx.x;t<p.M;t+=gridDim.x){
  float result[16];
#pragma unroll
  for(int j=0;j<16;++j)result[j]=p.acc[(size_t)t*4096+tid+256*j];
#pragma unroll 1
  for(int sl=0;sl<8;++sl){
   const int route=t*8+sl;
   if(p.route_wave[route]!=wave)continue;
   float v[16],sq=0.f;
#pragma unroll
   for(int j=0;j<16;++j){
    const int k=tid+256*j;
    v[j]=u2f((u32)p.buf[(size_t)p.slot[route]*4096+k]<<16)*p.nw[k];
    sq+=v[j]*v[j];
   }
#pragma unroll
   for(int d=16;d;d>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,d);
   if(lane==0)red[tid>>5]=sq;
   asm volatile("bar.sync 2,256;":::"memory");
   float sum=0.f;
#pragma unroll
   for(int j=0;j<8;++j)sum+=red[j];
   const float scale=rsqrtf(sum*(1.f/4096.f)+1e-8f)*p.tw[route];
#pragma unroll
   for(int j=0;j<16;++j)result[j]+=scale*v[j];
   asm volatile("bar.sync 2,256;":::"memory");
  }
#pragma unroll
  for(int j=0;j<16;++j){
   const size_t i=(size_t)t*4096+tid+256*j;
   if(wave+1==p.waves[0])p.out[i]=f2bf(result[j]);
   else p.acc[i]=result[j];
  }
 }
 __syncthreads();
}
'''
