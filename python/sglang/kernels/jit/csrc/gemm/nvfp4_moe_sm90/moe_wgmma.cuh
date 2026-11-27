#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include "layout.cuh"
namespace sglang{
namespace device::nvfp4_moe_wgmma{
using namespace device::nvfp4_moe_sm90;
NM_DEVICE void sts_bf16(uint32_t addr,__nv_bfloat16 v){
	asm volatile("st.shared.b16 [%0], %1;"::"r"(addr),"h"(__bfloat16_as_ushort(v)));
}
NM_DEVICE float silu_mul(__nv_bfloat16 gate,__nv_bfloat16 up){
	const float x=__bfloat162float(gate);
	return x/(1.0f+expf(-x))*__bfloat162float(up);
}
struct GemmParams{
	const uint8_t*codes;
	const uint8_t*scales;
	const int32_t*expert_offsets;
	const int32_t*expert_counts;
	const int32_t*row_map;
	const uint16_t*global_scale;
	const uint64_t*borrowed_codes;
	const uint64_t*borrowed_scales;
	const uint16_t*borrowed_global_scale;
	bf16_t*out;
	int n_experts;
	int n_local;
	int k;
	int m_tiles;
	int out_stride;
	uint32_t sixteen;
	uint32_t code_mul;
	const uint64_t*out_peers;
	int rows_per_peer;
	int route_tag;
	const int32_t*borrowed_tag;
	const uint64_t*pull;
	int32_t*pull_done;
	const uint64_t*row_peers;
	const int32_t*routes;
	bf16_t*rows;
	int32_t*row_ready;
	int32_t*h_ready;
	int top_k;
	int shard_rows;
};
constexpr int64_t kPullChunkBytes=64<<10;
NM_DEVICE int pull_chunks(const GemmParams&p,int64_t w13_code_bytes,int half,int c,int*w,int*b,int64_t*off){
	const int nb=p.n_experts-p.n_local;
	int n=0;
	for(int i=2*half;i<2*half+2;++i){
		const int64_t code_bytes=i<2?w13_code_bytes:w13_code_bytes/2;
		const int64_t bytes=i%2==0?code_bytes:code_bytes/8;
		const int per=static_cast<int>((bytes+kPullChunkBytes-1)/kPullChunkBytes);
		for(int j=0;j<nb;++j){
			if(p.pull[i*nb+j]==0)continue;
			if(c>=n&&c<n+per)*w=i,*b=j,*off=(c-n)*kPullChunkBytes;
			n+=per;
		}
	}
	return n;
}
NM_DEVICE void pull_borrowed(const GemmParams&p,int64_t w13_code_bytes,int t,int*s_chunk){
	const int nb=p.n_experts-p.n_local;
	for(int half=0;half<2;++half){
		int w=0,b=0;
		int64_t off=0;
		const int total=pull_chunks(p,w13_code_bytes,half,-1,&w,&b,&off);
		while(true){
			if(t==0)*s_chunk=atomicAdd(&p.pull_done[1+half],1);
			named_bar_sync(3,96);
			const int c=*s_chunk;
			named_bar_sync(3,96);
			if(c>=total)break;
			pull_chunks(p,w13_code_bytes,half,c,&w,&b,&off);
			const int64_t code_bytes=w<2?w13_code_bytes:w13_code_bytes/2;
			const int64_t bytes=min(kPullChunkBytes,(w%2==0?code_bytes:code_bytes/8)-off);
			const uint4*from=reinterpret_cast<const uint4*>(p.pull[w*nb+b]+off);
			uint4*to=reinterpret_cast<uint4*>(p.pull[(4+w)*nb+b]+off);
			const int n_vec=static_cast<int>(bytes/16);
			int v=t;
			for(;v+3*96<n_vec;v+=4*96){
				const uint4 x0=from[v],x1=from[v+96],x2=from[v+192],x3=from[v+288];
				to[v]=x0;
				to[v+96]=x1;
				to[v+192]=x2;
				to[v+288]=x3;
			}
			for(;v<n_vec;v+=96)to[v]=from[v];
			if(half==0){
				asm volatile("fence.proxy.async.global;":::"memory");
				named_bar_sync(3,96);
				if(t==0)asm volatile("red.release.gpu.global.add.s32 [%0], 1;"::"l"(p.pull_done):"memory");
			}
		}
	}
}
constexpr int kPullClaimRows=4;
template<int BN>NM_DEVICE void pull_rows(const GemmParams&p,int n_rows,int lane){
	static_assert(BN%kPullClaimRows==0,"a claim must not straddle token blocks");
	const int row_vecs=p.k/8;
	int32_t*claimed=p.row_ready+n_rows/BN;
	while(true){
		int first=0;
		if(lane==0)first=atomicAdd(claimed,kPullClaimRows);
		first=__shfl_sync(0xffffffffu,first,0);
		if(first>=n_rows)break;
		const uint4*src_j=nullptr;
		if(lane<kPullClaimRows){
			const int r=p.routes[first+lane];
			if(r>=0){
				const int token=r/p.top_k;
				src_j=reinterpret_cast<const uint4*>(p.row_peers[token/p.shard_rows])+static_cast<int64_t>(token)*row_vecs;
			}
		}
#pragma unroll 1
		for(int j=0;j<kPullClaimRows;++j){
			const uint4*src=reinterpret_cast<const uint4*>(__shfl_sync(0xffffffffu,reinterpret_cast<uint64_t>(src_j),j));
			uint4*dst=reinterpret_cast<uint4*>(p.rows)+static_cast<int64_t>(first+j)*row_vecs;
			int v=lane;
			if(src==nullptr){
				for(;v<row_vecs;v+=32)dst[v]=make_uint4(0,0,0,0);
				continue;
			}
			for(;v+3*32<row_vecs;v+=4*32){
				const uint4 x0=__ldcg(src+v),x1=__ldcg(src+v+32),x2=__ldcg(src+v+64),x3=__ldcg(src+v+96);
				dst[v]=x0;
				dst[v+32]=x1;
				dst[v+64]=x2;
				dst[v+96]=x3;
			}
			for(;v<row_vecs;v+=32)dst[v]=__ldcg(src+v);
		}
		asm volatile("fence.proxy.async.global;":::"memory");
		__syncwarp();
		if(lane==0){
			asm volatile("red.release.gpu.global.add.s32 [%0], %1;"::"l"(p.row_ready+first/BN),"r"(kPullClaimRows):"memory");
		}
	}
}
NM_DEVICE bf16_t*owner_row(const GemmParams&p,int r){
	return reinterpret_cast<bf16_t*>(p.out_peers[r/p.rows_per_peer])+int64_t{r%p.rows_per_peer}*p.out_stride;
}
NM_DEVICE int32_t*owner_tag(const GemmParams&p,int r){
	bf16_t*buffer=reinterpret_cast<bf16_t*>(p.out_peers[r/p.rows_per_peer]);
	return reinterpret_cast<int32_t*>(buffer+int64_t{p.rows_per_peer}*p.out_stride)+r%p.rows_per_peer;
}
constexpr int kEpiRowBytes=128*2+16;
static_assert(kGroupRows==4*kChunkK,"GEMM2 waits for 2 * GEMM1 m-tiles = k_stages stores per token block");
NM_DEVICE void red_release_add(int32_t*ptr,int v){
	asm volatile("fence.proxy.async.global;\nred.release.gpu.global.add.s32 [%0], %1;"::"l"(ptr),"r"(v):"memory");
}
constexpr int kTailRows=64;
static __device__ int g_tile_queue[2][2];
template<int BN>struct Config{
	static constexpr int kActStageBytes=BN*kChunkK*2;
	static constexpr int kStageBytes=kActStageBytes+kGroupChunkBytes+kGroupChunkScaleBytes;
	static constexpr int kEpiBytes=BN*kEpiRowBytes;
};
template<int BN,int STAGES>constexpr int smem_bytes(int n_experts){
	return 1024+STAGES*Config<BN>::kStageBytes+2*Config<BN>::kEpiBytes+(2*STAGES+6)*8+2*4+3*(n_experts+1)*4;
}
template<int BN,int STAGES,bool kGateUp,bool kScatter=false,bool kHalfTiles=false,bool kPull=false,bool kPullRows=false,int CL=1>__global__ void __launch_bounds__(384,1)
		nvfp4_moe_wgmma_kernel(const __grid_constant__ CUtensorMap tmap_act,const GemmParams p){
	using C=Config<BN>;
	extern __shared__ __align__(1024)uint8_t smem_raw[];
	uint8_t*smem=reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw)+1023)&~uintptr_t(1023));
	uint8_t*smem_act=smem;
	uint8_t*smem_code=smem_act+STAGES*C::kActStageBytes;
	uint8_t*smem_scale=smem_code+STAGES*kGroupChunkBytes;
	uint8_t*smem_epi=smem_scale+STAGES*kGroupChunkScaleBytes;
	uint64_t*bars=reinterpret_cast<uint64_t*>(smem_epi+2*C::kEpiBytes);
	int*s_tile=reinterpret_cast<int*>(bars+2*STAGES+6);
	int*s_offsets=s_tile+2;
	constexpr bool kQueue=BN==128;
	constexpr bool kPdl=BN==128;
	int*s_counts=s_offsets+p.n_experts+1;
	int*s_tile_start=s_counts+p.n_experts+1;
	const int tid=threadIdx.x;
	const int wg=tid/128;
	const int n_experts=p.n_experts;
	const int k_stages=p.k/kChunkK;
	for(int i=tid;i<=n_experts;i+=blockDim.x)s_offsets[i]=p.expert_offsets[i];
	for(int i=tid;i<n_experts;i+=blockDim.x)s_counts[i]=p.expert_counts[i];
	const uint32_t cta_rank=CL>1?cluster_ctarank():0;
	if(tid==0){
		for(int s=0;s<STAGES;++s){
			mbar_init(smem_u32(&bars[s]),1);
			mbar_init(smem_u32(&bars[STAGES+s]),8*CL);
		}
		for(int i=0;i<2;++i){
			mbar_init(smem_u32(&bars[2*STAGES+i]),1);
			mbar_init(smem_u32(&bars[2*STAGES+2+i]),CL);
			mbar_init(smem_u32(&bars[2*STAGES+4+i]),8);
		}
		fence_barrier_init();
	}
	__syncthreads();
	if constexpr(CL>1)cluster_sync();
	if(tid==0){
		int acc=0;
		for(int e=0;e<n_experts;++e){
			s_tile_start[e]=acc;
			acc+=(s_offsets[e+1]-s_offsets[e])/BN*(p.m_tiles/CL);
		}
		s_tile_start[n_experts]=acc;
	}
	__syncthreads();
	const int total_tiles=s_tile_start[n_experts];
	if(kPdl&&kGateUp&&p.h_ready!=nullptr)asm volatile("griddepcontrol.launch_dependents;":::"memory");
	auto take=[&](int k){
		mbar_wait_acquire_cluster(smem_u32(&bars[2*STAGES+k%2]),(k/2)&1);
		return*reinterpret_cast<volatile int*>(&s_tile[k%2]);
	};
	auto give_back=[&](int k){
		if constexpr(CL>1){
			mbar_arrive_release_cta(smem_u32(&bars[2*STAGES+2+k%2]),0);
		}else{
			mbar_arrive(smem_u32(&bars[2*STAGES+2+k%2]));
		}
	};
	if(wg==0){
		reg_dealloc<40>();
		const int64_t w13_code_bytes=static_cast<int64_t>(p.m_tiles)*k_stages*kGroupChunkBytes;
		if constexpr(kPull||kPullRows){
			if(tid>=32){
				if constexpr(kPullRows)pull_rows<BN>(p,s_offsets[n_experts],tid%32);
				if constexpr(kPull)pull_borrowed(p,w13_code_bytes,tid-32,s_counts+n_experts);
				return;
			}
		}
		if(tid==0){
			int stage=0,phase=0,e=0,taken=0,fetched=0,rel0=-1,rel1=-1;
			bool pulled=!kPull,gdc=false;
			const bool pdl1=kPdl&&kGateUp&&p.h_ready!=nullptr;
			auto fetch=[&](){
				int*queue=g_tile_queue[kGateUp];
				if(fetched>=2)mbar_wait_acquire_cluster(smem_u32(&bars[2*STAGES+2+fetched%2]),(fetched/2-1)&1);
				const int t=atomicAdd(queue,1);
				for(int r=0;r<CL;++r){
					if constexpr(CL>1){
						st_cluster(smem_u32(&s_tile[fetched%2]),r,t);
						mbar_arrive_release_cta(smem_u32(&bars[2*STAGES+fetched%2]),r);
					}else{
						s_tile[fetched%2]=t;
						mbar_arrive(smem_u32(&bars[2*STAGES+fetched%2]));
					}
				}
				if(t>=total_tiles&&atomicAdd(queue+1,1)==static_cast<int>(gridDim.x)/CL-1){
					atomicExch(queue,0);
					atomicExch(queue+1,0);
				}
				++fetched;
			};
			if(kQueue&&cta_rank==0)fetch();
			for(int tile=blockIdx.x/CL;;tile+=gridDim.x/CL){
				if constexpr(kQueue){
					tile=take(taken);
					if(tile>=total_tiles)break;
					if(taken>0){
						mbar_wait(smem_u32(&bars[2*STAGES+4+(taken-1)%2]),((taken-1)/2)&1);
						give_back(taken-1);
						if(pdl1&&rel1>=0)red_release_add(p.h_ready+rel1,2);
					}
					++taken;
					if(cta_rank==0)fetch();
				}else if(tile>=total_tiles){
					break;
				}
				while(s_tile_start[e+1]<=tile)++e;
				if(e>=p.n_local&&!pulled){
					int w=0,b=0;
					int64_t off=0;
					const int total=pull_chunks(p,w13_code_bytes,0,-1,&w,&b,&off);
					while(ld_acquire(p.pull_done)<total)__nanosleep(256);
					asm volatile("fence.proxy.async.global;":::"memory");
					pulled=true;
				}
				const int local=tile-s_tile_start[e];
				const int n_blocks=(s_offsets[e+1]-s_offsets[e])/BN;
				const int mt=local/n_blocks*CL+cta_rank;
				const int row0=s_offsets[e]+(local%n_blocks)*BN;
				rel1=rel0;
				rel0=row0/BN;
				const int64_t chunk0=static_cast<int64_t>(mt)*k_stages;
				const uint8_t*codes=e<p.n_local?p.codes+static_cast<int64_t>(e)*p.m_tiles*k_stages*kGroupChunkBytes:reinterpret_cast<const uint8_t*>(p.borrowed_codes[e-p.n_local]);
				const uint8_t*scales=e<p.n_local?p.scales+static_cast<int64_t>(e)*p.m_tiles*k_stages*kGroupChunkScaleBytes:reinterpret_cast<const uint8_t*>(p.borrowed_scales[e-p.n_local]);
				codes+=chunk0*kGroupChunkBytes;
				scales+=chunk0*kGroupChunkScaleBytes;
				if constexpr(kPullRows){
					const long long t0=clock64();
					while(ld_acquire(p.row_ready+row0/BN)<BN){
						__nanosleep(64);
						if(clock64()-t0>(1ll<<34))__trap();
					}
					asm volatile("fence.proxy.async.global;":::"memory");
				}
				if(kPdl&&!kGateUp&&p.h_ready!=nullptr){
					if(e>=p.n_local&&!gdc){
						asm volatile("griddepcontrol.wait;":::"memory");
						gdc=true;
					}
					const long long t0=clock64();
					while(ld_acquire(p.h_ready+row0/BN)<k_stages){
						__nanosleep(64);
						if(clock64()-t0>(1ll<<34))__trap();
					}
					asm volatile("fence.proxy.async.global;":::"memory");
				}
				for(int kb=0;kb<k_stages;++kb){
					mbar_wait(smem_u32(&bars[STAGES+stage]),phase^1);
					const uint32_t full=smem_u32(&bars[stage]);
					mbar_expect_tx(full,C::kStageBytes);
					if constexpr(CL>1){
						tma_load_2d_multicast(smem_u32(smem_act+stage*C::kActStageBytes+cta_rank*(BN/CL)*128),&tmap_act,full,kb*kChunkK,row0+cta_rank*(BN/CL),(1u<<CL)-1);
					}else{
						tma_load_2d(smem_u32(smem_act+stage*C::kActStageBytes),&tmap_act,full,kb*kChunkK,row0);
					}
					bulk_load(smem_u32(smem_code+stage*kGroupChunkBytes),codes+kb*kGroupChunkBytes,kGroupChunkBytes,full);
					bulk_load(smem_u32(smem_scale+stage*kGroupChunkScaleBytes),scales+kb*kGroupChunkScaleBytes,kGroupChunkScaleBytes,full);
					if(++stage==STAGES){
						stage=0;
						phase^=1;
					}
				}
			}
			if(kPdl&&!kGateUp&&p.h_ready!=nullptr&&!gdc)asm volatile("griddepcontrol.wait;":::"memory");
			if(pdl1&&taken>0){
				mbar_wait(smem_u32(&bars[2*STAGES+4+(taken-1)%2]),((taken-1)/2)&1);
				if(rel1>=0)red_release_add(p.h_ready+rel1,2);
				mbar_wait(smem_u32(&bars[2*STAGES+4+taken%2]),(taken/2)&1);
				red_release_add(p.h_ready+rel0,2);
			}
			for(int i=0;CL>1&&i<STAGES;++i,phase^=stage==STAGES-1,stage=(stage+1)%STAGES){
				mbar_wait(smem_u32(&bars[STAGES+stage]),phase^1);
			}
		}
		return;
	}
	reg_alloc<232>();
	const int cw=wg-1;
	const int ltid=tid-128*wg;
	const int warp=ltid/32,lane=ltid%32;
	const int code_off=(8*cw+warp)*kUnitBytes+lane*16;
	const int scale_off=(8*cw+warp)*kUnitScaleBytes+(lane/4)*8;
	const uint64_t desc_act0=make_desc_b(smem_u32(smem_act));
	int stage=0,phase=0,e=0;
	uint32_t frag[2][2][16];
	auto release=[&](int st){
		if(lane<CL)CL>1?mbar_arrive_cta(smem_u32(&bars[STAGES+st]),lane):mbar_arrive(smem_u32(&bars[STAGES+st]));
	};
	for(int it=0;;++it){
		const int tile=kQueue?take(it):static_cast<int>(blockIdx.x/CL+it*(gridDim.x/CL));
		if(kQueue){
			__syncwarp();
			if(lane==0)mbar_arrive(smem_u32(&bars[2*STAGES+4+it%2]));
		}
		if(tile>=total_tiles)break;
		while(s_tile_start[e+1]<=tile)++e;
		const int local=tile-s_tile_start[e];
		const int n_blocks=(s_offsets[e+1]-s_offsets[e])/BN;
		const int mt=local/n_blocks*CL+cta_rank;
		const int block=local%n_blocks;
		const int row0=s_offsets[e]+block*BN;
		const int n_rows=min(BN,s_counts[e]-block*BN);
		auto load_decode=[&](int st,uint32_t(*dst)[16]){
			const uint32_t cbase=smem_u32(smem_code)+st*kGroupChunkBytes+code_off;
			const uint32_t sbase=smem_u32(smem_scale)+st*kGroupChunkScaleBytes+scale_off;
	#pragma unroll
			for(int j=0;j<2;++j){
				const uint4 q=lds_u32x4(cbase+j*4*kUnitBytes);
				const uint2 sb=lds_u32x2(sbase+j*4*kUnitScaleBytes);
				const uint32_t words[4]={q.x,q.y,q.z,q.w};
	#pragma unroll
				for(int s=0;s<4;++s){
					decode_fragment(words[s],decode_scales(sb,s,p.sixteen),p.code_mul,&dst[j][4*s]);
				}
			}
		};
		auto epilogue=[&]<int N>(float(&acc)[2][N/2]){
			const uint16_t gs_bits=e<p.n_local?p.global_scale[e]:p.borrowed_global_scale[e-p.n_local];
			const __nv_bfloat162 gs=__bfloat162bfloat162(__ushort_as_bfloat16(gs_bits));
			const uint32_t epi=smem_u32(smem_epi)+cw*C::kEpiBytes;
			const int tok_lane=2*(lane%4);
			named_bar_sync(1+cw,128);
		#pragma unroll
			for(int j=0;j<2;++j){
				const int f=kGateUp?32*j+8*warp+lane/4:64*j+16*warp+lane/4;
		#pragma unroll
				for(int b=0;b<N/8;++b){
					const __nv_bfloat162 lo=__hmul2(__floats2bfloat162_rn(acc[j][4*b+0],acc[j][4*b+1]),gs);
					const __nv_bfloat162 hi=__hmul2(__floats2bfloat162_rn(acc[j][4*b+2],acc[j][4*b+3]),gs);
					const uint32_t at=epi+(8*b+tok_lane)*kEpiRowBytes+f*2;
					if constexpr(kGateUp){
						sts_bf16(at,__float2bfloat16(silu_mul(lo.x,hi.x)));
						sts_bf16(at+kEpiRowBytes,__float2bfloat16(silu_mul(lo.y,hi.y)));
					}else{
						sts_bf16(at,lo.x);
						sts_bf16(at+kEpiRowBytes,lo.y);
						sts_bf16(at+16,hi.x);
						sts_bf16(at+kEpiRowBytes+16,hi.y);
					}
				}
			}
			named_bar_sync(1+cw,128);
			if constexpr(kGateUp){
				const int feat0=128*mt+64*cw;
				for(int i=ltid;i<N*8;i+=128){
					const int row=i/8,chunk=i%8;
					*reinterpret_cast<uint4*>(p.out+static_cast<int64_t>(row0+row)*p.out_stride+feat0+chunk*8)=lds_u32x4(epi+row*kEpiRowBytes+chunk*16);
				}
			}else{
				const int feat0=256*mt+128*cw;
				const int tag=e<p.n_local?p.route_tag:(kScatter?p.borrowed_tag[e-p.n_local]:0);
				const int chunk=ltid%16;
				int out_row[N/8];
				bf16_t*dst[N/8];
		#pragma unroll
				for(int k=0;k<N/8;++k){
					const int row=ltid/16+8*k;
					out_row[k]=row>=n_rows?-1:p.row_map!=nullptr?p.row_map[row0+row]:row0+row;
				}
		#pragma unroll
				for(int k=0;k<N/8;++k){
					const int r=max(out_row[k],0);
					dst[k]=kScatter?owner_row(p,r):p.out+static_cast<int64_t>(r)*p.out_stride;
				}
		#pragma unroll
				for(int k=0;k<N/8;++k){
					if(out_row[k]<0)continue;
					if(kScatter&&chunk==0&&mt==0&&cw==0)*owner_tag(p,out_row[k])=tag;
					*reinterpret_cast<uint4*>(dst[k]+feat0+chunk*8)=lds_u32x4(epi+(ltid/16+8*k)*kEpiRowBytes+chunk*16);
				}
			}
		};
		auto run_tile=[&]<int N>(){
			float acc[2][N/2]={};
			auto keep=[]<typename T,int M>(T(&regs)[2][M]){
	#pragma unroll
				for(int j=0;j<2;++j)
	#pragma unroll
					for(int i=0;i<M;++i)reg_fence(regs[j][i]);
			};
			auto issue=[&](int st,uint32_t(*src)[16]){
				const uint64_t desc_stage=desc_act0+static_cast<uint64_t>(st*(C::kActStageBytes>>4));
				keep(acc);
				wgmma_fence();
	#pragma unroll
				for(int s=0;s<4;++s){
					const uint64_t desc=desc_stage+2*s;
	#pragma unroll
					for(int j=0;j<2;++j)wgmma_rs<N>(acc[j],&src[j][4*s],desc);
				}
				wgmma_commit();
				keep(acc);
			};
			int prev_stage=0;
			for(int kb=0;kb<k_stages;kb+=2){
	#pragma unroll
				for(int h=0;h<2;++h){
					mbar_wait(smem_u32(&bars[stage]),phase);
					load_decode(stage,frag[h]);
					issue(stage,frag[h]);
					wgmma_wait<1>();
					keep(frag[h^1]);
					if(kb+h>0)release(prev_stage);
					prev_stage=stage;
					if(++stage==STAGES){
						stage=0;
						phase^=1;
					}
				}
			}
			wgmma_wait<0>();
			keep(frag[0]);
			keep(frag[1]);
			release(prev_stage);
			epilogue.template operator()<N>(acc);
		};
		auto run_tail=[&]<int NT>(){
			float acc[2][NT/2]={};
			uint32_t a[2][16];
			const uint32_t row_off=(8*(lane/16)+lane%8)*128,par=(lane/8)%2,swz=lane%8;
			for(int kb=0;kb<k_stages;++kb){
				mbar_wait(smem_u32(&bars[stage]),phase);
				load_decode(stage,a);
				const uint32_t tile_b=smem_u32(smem_act)+stage*C::kActStageBytes+row_off;
	#pragma unroll
				for(int s=0;s<4;++s){
	#pragma unroll
					for(int g=0;g<NT/16;++g){
						uint32_t b[4];
						ldsm_x4(tile_b+g*16*128+(((2*s+par)^swz)<<4),b);
	#pragma unroll
						for(int j=0;j<2;++j){
							mma_16816(&acc[j][8*g],&a[j][4*s],b[0],b[1]);
							mma_16816(&acc[j][8*g+4],&a[j][4*s],b[2],b[3]);
						}
					}
				}
				release(stage);
				if(++stage==STAGES){
					stage=0;
					phase^=1;
				}
			}
			epilogue.template operator()<NT>(acc);
		};
		if constexpr(BN==128){
			const int rows=__shfl_sync(0xffffffffu,n_rows,0);
			if(rows<=kTailRows){
				const int groups=(rows+15)/16;
				if(groups==1)run_tail.template operator()<16>();
				else if(groups==2)run_tail.template operator()<32>();
				else if(groups==3)run_tail.template operator()<48>();
				else run_tail.template operator()<64>();
				continue;
			}
		}
		if constexpr(kHalfTiles){
			if(n_rows<=BN/2){
				run_tile.template operator()<BN/2>();
				continue;
			}
		}
		run_tile.template operator()<BN>();
	}
}
__global__ void count_routes_kernel(const int32_t*__restrict__ topk_ids,int n_routes,int local_start,int n_experts,int32_t*__restrict__ counts){
	extern __shared__ int hist[];
	for(int i=threadIdx.x;i<n_experts;i+=blockDim.x)hist[i]=0;
	__syncthreads();
	for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n_routes;i+=gridDim.x*blockDim.x){
		const int e=topk_ids[i]-local_start;
		if(e>=0&&e<n_experts)atomicAdd(&hist[e],1);
	}
	__syncthreads();
	for(int i=threadIdx.x;i<n_experts;i+=blockDim.x)
		if(hist[i]!=0)atomicAdd(&counts[i],hist[i]);
}
__global__ void scan_routes_kernel(const int32_t*__restrict__ counts,int n_experts,int block_n,int32_t*__restrict__ offsets,int32_t*__restrict__ cursor){
	if(threadIdx.x==0){
		int acc=0;
		for(int e=0;e<n_experts;++e){
			offsets[e]=acc;
			cursor[e]=acc;
			acc+=(counts[e]+block_n-1)/block_n*block_n;
		}
		offsets[n_experts]=acc;
	}
}
__global__ void zero_padding_kernel(const int32_t*__restrict__ counts,const int32_t*__restrict__ offsets,int n_experts,int block_n,int row_vecs,uint4*__restrict__ x_sorted){
	const int lane=threadIdx.x%32;
	const int warps=gridDim.x*blockDim.x/32;
	for(int w=(blockIdx.x*blockDim.x+threadIdx.x)/32;w<n_experts*block_n;w+=warps){
		const int e=w/block_n;
		const int row=offsets[e]+counts[e]+w%block_n;
		if(row>=offsets[e+1])continue;
		uint4*dst=x_sorted+static_cast<int64_t>(row)*row_vecs;
		for(int v=lane;v<row_vecs;v+=32)dst[v]=make_uint4(0,0,0,0);
	}
}
__global__ void scatter_gather_kernel(const int32_t*__restrict__ topk_ids,int n_routes,int top_k,int local_start,int n_experts,int32_t*__restrict__ cursor,int32_t*__restrict__ sorted_routes,const uint4*__restrict__ x,int row_vecs,uint4*__restrict__ x_sorted){
	if(row_vecs==0){
		for(int r=blockIdx.x*blockDim.x+threadIdx.x;r<n_routes;r+=gridDim.x*blockDim.x){
			const int e=topk_ids[r]-local_start;
			if(e>=0&&e<n_experts)sorted_routes[atomicAdd(&cursor[e],1)]=r;
		}
		return;
	}
	const int lane=threadIdx.x%32;
	const int warps=gridDim.x*blockDim.x/32;
	for(int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;r<n_routes;r+=warps){
		const int e=topk_ids[r]-local_start;
		if(e<0||e>=n_experts)continue;
		int pos=0;
		if(lane==0){
			pos=atomicAdd(&cursor[e],1);
			sorted_routes[pos]=r;
		}
		pos=__shfl_sync(0xffffffffu,pos,0);
		const uint4*src=x+static_cast<int64_t>(r/top_k)*row_vecs;
		uint4*dst=x_sorted+static_cast<int64_t>(pos)*row_vecs;
		for(int v=lane;v<row_vecs;v+=32)dst[v]=src[v];
	}
}
constexpr int kListMaxRoutes=8192;
__global__ void __launch_bounds__(1024)list_routes_kernel(const int32_t*__restrict__ topk_ids,int n_routes,int local_start,int n_experts,int block_n,int32_t*__restrict__ counts,int32_t*__restrict__ offsets,int32_t*__restrict__ sorted_routes){
	extern __shared__ int s_list[];
	int*hist=s_list;
	int*cursor=hist+n_experts;
	for(int i=threadIdx.x;i<n_experts;i+=blockDim.x)hist[i]=0;
	__syncthreads();
	for(int i=threadIdx.x;i<n_routes;i+=blockDim.x){
		const int e=topk_ids[i]-local_start;
		if(e>=0&&e<n_experts)atomicAdd(&hist[e],1);
	}
	__syncthreads();
	if(threadIdx.x==0){
		int acc=0;
		for(int e=0;e<n_experts;++e){
			cursor[e]=offsets[e]=acc;
			counts[e]=hist[e];
			acc+=(hist[e]+block_n-1)/block_n*block_n;
		}
		offsets[n_experts]=acc;
	}
	__syncthreads();
	for(int i=threadIdx.x;i<n_routes;i+=blockDim.x){
		const int e=topk_ids[i]-local_start;
		if(e>=0&&e<n_experts)sorted_routes[atomicAdd(&cursor[e],1)]=i;
	}
	for(int w=threadIdx.x;w<n_experts*block_n;w+=blockDim.x){
		const int e=w/block_n,row=offsets[e]+hist[e]+w%block_n;
		if(row<offsets[e+1])sorted_routes[row]=-1;
	}
}
__global__ void gather_rows_kernel(const int32_t*__restrict__ sorted_routes,const int32_t*__restrict__ offsets,int n_experts,int top_k,const uint4*__restrict__ x,int row_vecs,uint4*__restrict__ x_sorted){
	const int lane=threadIdx.x%32;
	const int warps=gridDim.x*blockDim.x/32;
	const int n_rows=offsets[n_experts];
	for(int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;row<n_rows;row+=warps){
		const int r=sorted_routes[row];
		uint4*dst=x_sorted+static_cast<int64_t>(row)*row_vecs;
		if(r<0){
			for(int v=lane;v<row_vecs;v+=32)dst[v]=make_uint4(0,0,0,0);
		}else{
			const uint4*src=x+static_cast<int64_t>(r/top_k)*row_vecs;
			for(int v=lane;v<row_vecs;v+=32)dst[v]=src[v];
		}
	}
}
__global__ void route_window_kernel(const int32_t*__restrict__ offsets,const int32_t*__restrict__ counts,int n_experts,int block_n,int w0,int w1,int32_t*__restrict__ sorted_routes,int32_t*__restrict__ offsets_w,int32_t*__restrict__ counts_w){
	for(int e=threadIdx.x;e<=n_experts;e+=blockDim.x){
		const int lo=min(max(offsets[e],w0),w1);
		offsets_w[e]=lo-w0;
		if(e<n_experts)counts_w[e]=min(max(offsets[e]+counts[e],lo),min(max(offsets[e+1],w0),w1))-lo;
	}
	for(int i=threadIdx.x;i<n_experts*block_n;i+=blockDim.x){
		const int e=i/block_n,row=offsets[e]+counts[e]+i%block_n;
		if(row<offsets[e+1]&&row>=w0&&row<w1)sorted_routes[row]=-1;
	}
}
}
using tvm::ffi::TensorView;
inline void nvfp4_moe_wgmma_sort(const TensorView topk_ids,const TensorView x,int64_t local_start,int64_t block_n,const TensorView counts,const TensorView offsets,const TensorView cursor,const TensorView sorted_routes,const TensorView x_sorted,int64_t num_sms){
	using namespace host;
	using namespace device::nvfp4_moe_wgmma;
	const int n_routes=static_cast<int>(topk_ids.numel());
	const int top_k=static_cast<int>(topk_ids.size(1));
	const int n_experts=static_cast<int>(counts.size(0));
	const int k=static_cast<int>(x.size(1));
	RuntimeCheck(k%8==0&&x.stride(0)==k&&x_sorted.stride(0)==k,"rows must be contiguous, K % 8 == 0");
	const DLDevice device=topk_ids.device();
	const int gather_blocks=static_cast<int>(std::clamp<int64_t>((n_routes+7)/8,1,num_sms*8));
	const bool gather=x_sorted.size(0)>0;
	const int32_t*ids=static_cast<const int32_t*>(topk_ids.data_ptr());
	int32_t*counts_ptr=static_cast<int32_t*>(counts.data_ptr());
	int32_t*offsets_ptr=static_cast<int32_t*>(offsets.data_ptr());
	int32_t*routes=static_cast<int32_t*>(sorted_routes.data_ptr());
	uint4*rows=static_cast<uint4*>(x_sorted.data_ptr());
	if(n_routes<=kListMaxRoutes){
		LaunchKernel(dim3(1),dim3(1024),device,2*n_experts*sizeof(int))(list_routes_kernel,ids,n_routes,static_cast<int>(local_start),n_experts,static_cast<int>(block_n),counts_ptr,offsets_ptr,routes);
		if(!gather)return;
		LaunchKernel(dim3(gather_blocks),dim3(256),device)(gather_rows_kernel,routes,offsets_ptr,n_experts,top_k,static_cast<const uint4*>(x.data_ptr()),k/8,rows);
		return;
	}
	const cudaStream_t stream=LaunchKernel::resolve_device(device);
	RuntimeDeviceCheck(cudaMemsetAsync(counts.data_ptr(),0,n_experts*sizeof(int32_t),stream));
	const int count_blocks=static_cast<int>(std::clamp<int64_t>((n_routes+1023)/1024,1,num_sms));
	LaunchKernel(dim3(count_blocks),dim3(1024),device,n_experts*sizeof(int))(count_routes_kernel,ids,n_routes,static_cast<int>(local_start),n_experts,counts_ptr);
	LaunchKernel(dim3(1),dim3(32),device)(scan_routes_kernel,counts_ptr,n_experts,static_cast<int>(block_n),offsets_ptr,static_cast<int32_t*>(cursor.data_ptr()));
	if(gather){
		LaunchKernel(dim3(std::min<int64_t>(num_sms,(n_experts*block_n+7)/8)),dim3(256),device)(zero_padding_kernel,counts_ptr,offsets_ptr,n_experts,static_cast<int>(block_n),k/8,rows);
	}
	LaunchKernel(dim3(gather_blocks),dim3(256),device)(scatter_gather_kernel,ids,n_routes,top_k,static_cast<int>(local_start),n_experts,static_cast<int32_t*>(cursor.data_ptr()),routes,static_cast<const uint4*>(x.data_ptr()),gather?k/8:0,rows);
}
inline void nvfp4_moe_wgmma_window(const TensorView offsets,const TensorView counts,int64_t block_n,int64_t w0,const TensorView sorted_routes,const TensorView offsets_w,const TensorView counts_w,int64_t top_k,const TensorView x,const TensorView x_win,int64_t num_sms){
	using namespace host;
	using namespace device::nvfp4_moe_wgmma;
	const int n_experts=static_cast<int>(counts.size(0)),rows=static_cast<int>(x_win.size(0));
	const int k=static_cast<int>(x.size(1));
	RuntimeCheck(k%8==0&&x.stride(0)==k&&x_win.stride(0)==k,"rows must be contiguous, K % 8 == 0");
	const DLDevice device=x.device();
	int32_t*routes=static_cast<int32_t*>(sorted_routes.data_ptr());
	LaunchKernel(dim3(1),dim3(1024),device)(route_window_kernel,static_cast<const int32_t*>(offsets.data_ptr()),static_cast<const int32_t*>(counts.data_ptr()),n_experts,static_cast<int>(block_n),static_cast<int>(w0),static_cast<int>(w0)+rows,routes,static_cast<int32_t*>(offsets_w.data_ptr()),static_cast<int32_t*>(counts_w.data_ptr()));
	if(x.size(0)==0)return;
	LaunchKernel(dim3(static_cast<int>(std::clamp<int64_t>((rows+7)/8,1,num_sms*8))),dim3(256),device)(gather_rows_kernel,routes+w0,static_cast<const int32_t*>(offsets_w.data_ptr()),n_experts,static_cast<int>(top_k),static_cast<const uint4*>(x.data_ptr()),k/8,static_cast<uint4*>(x_win.data_ptr()));
}
template<int BN,int STAGES,bool kGateUp,bool kHalfTiles,int CL=1>void nvfp4_moe_wgmma_gemm(const TensorView act,const TensorView codes,const TensorView scales,const TensorView global_scale,const TensorView offsets,
		const TensorView counts,const TensorView sorted_routes,const TensorView out,const TensorView borrowed_codes,const TensorView borrowed_scales,const TensorView borrowed_global_scale,int64_t num_sms,const TensorView out_peers,
		int64_t rows_per_peer,int64_t route_tag,const TensorView borrowed_tags,const TensorView pull,const TensorView pull_done,const TensorView row_peers,const TensorView row_ready,int64_t top_k,int64_t shard_rows){
	using namespace host;
	using namespace device::nvfp4_moe_wgmma;
	const bool scatter=out_peers.size(0)>0,pulls=pull_done.numel()>0,pulls_rows=row_peers.numel()>0;
	RuntimeCheck(!scatter||(!kGateUp&&BN>=64),"nvfp4_moe_wgmma: only GEMM2 with block_n >= 64 scatters");
	RuntimeCheck(!pulls||(kGateUp&&BN>=64),"nvfp4_moe_wgmma: only GEMM1 with block_n >= 64 pulls");
	RuntimeCheck(!pulls_rows||(kGateUp&&BN>=64&&is_type<int64_t>(row_peers.dtype())&&is_type<int32_t>(row_ready.dtype())&&top_k>0&&shard_rows>0&&row_ready.numel()>=act.size(0)/BN+1),"nvfp4_moe_wgmma row pull: GEMM1 with block_n >= 64, int64 peers, int32 [rows / block_n + 1] counters");
	RuntimeCheck(!pulls||(pull.numel()==8*borrowed_codes.numel()&&pull.is_contiguous()&&is_type<int64_t>(pull.dtype())&&pull_done.numel()>=3&&is_type<int32_t>(pull_done.dtype())),"nvfp4_moe_wgmma pull: int64 [8, borrowed] table, int32 [3] counters");
	RuntimeCheck(!scatter||borrowed_codes.numel()==0||(borrowed_tags.numel()==borrowed_codes.numel()&&is_type<int32_t>(borrowed_tags.dtype())),"nvfp4_moe_wgmma scatter: one int32 home-rank tag per borrowed expert");
	const int n_local=static_cast<int>(codes.size(0));
	const int n_borrowed=static_cast<int>(borrowed_codes.size(0));
	const int n_experts=n_local+n_borrowed;
	const int n=static_cast<int>(codes.size(1));
	const int k=static_cast<int>(act.size(1));
	RuntimeCheck(codes.dtype().bits==8&&scales.dtype().bits==8&&global_scale.dtype().bits==16,"nvfp4_moe_wgmma needs NVFP4 codes, E4M3 block scales and bf16 global scales");
	RuntimeCheck(codes.is_contiguous()&&scales.is_contiguous(),"nvfp4_moe_wgmma needs contiguous weights");
	RuntimeCheck(k%128==0&&codes.size(2)*2==k&&scales.size(2)*16==k,"bad K for nvfp4_moe_wgmma");
	RuntimeCheck(n%kGroupRows==0&&scales.size(1)==n&&scales.size(0)==n_local,"bad N for nvfp4_moe_wgmma");
	RuntimeCheck(is_type<int64_t>(borrowed_codes.dtype())&&is_type<int64_t>(borrowed_scales.dtype())&&borrowed_scales.size(0)==n_borrowed&&borrowed_global_scale.size(0)==n_borrowed&&borrowed_global_scale.dtype().bits==16,"borrowed_codes / borrowed_scales must be int64 addresses and borrowed_global_scale bf16, one per borrowed expert");
	RuntimeCheck(offsets.size(0)==n_experts+1&&counts.size(0)==n_experts,"expert_offsets must have n_experts + 1 entries, expert_counts n_experts");
	GemmParams p;
	p.codes=static_cast<const uint8_t*>(codes.data_ptr());
	p.scales=static_cast<const uint8_t*>(scales.data_ptr());
	p.expert_offsets=static_cast<const int32_t*>(offsets.data_ptr());
	p.expert_counts=static_cast<const int32_t*>(counts.data_ptr());
	p.row_map=kGateUp?nullptr:static_cast<const int32_t*>(sorted_routes.data_ptr());
	p.global_scale=static_cast<const uint16_t*>(global_scale.data_ptr());
	p.borrowed_codes=static_cast<const uint64_t*>(borrowed_codes.data_ptr());
	p.borrowed_scales=static_cast<const uint64_t*>(borrowed_scales.data_ptr());
	p.borrowed_global_scale=static_cast<const uint16_t*>(borrowed_global_scale.data_ptr());
	p.out=static_cast<bf16_t*>(out.data_ptr());
	p.n_experts=n_experts;
	p.n_local=n_local;
	p.k=k;
	p.m_tiles=n/kGroupRows;
	p.out_stride=static_cast<int>(out.stride(0));
	p.out_peers=scatter?static_cast<const uint64_t*>(out_peers.data_ptr()):nullptr;
	p.rows_per_peer=static_cast<int>(rows_per_peer);
	p.route_tag=static_cast<int>(route_tag);
	p.borrowed_tag=scatter&&borrowed_codes.numel()>0?static_cast<const int32_t*>(borrowed_tags.data_ptr()):nullptr;
	p.pull=pulls?static_cast<const uint64_t*>(pull.data_ptr()):nullptr;
	p.pull_done=pulls?static_cast<int32_t*>(pull_done.data_ptr()):nullptr;
	p.row_peers=pulls_rows?static_cast<const uint64_t*>(row_peers.data_ptr()):nullptr;
	p.routes=pulls_rows?static_cast<const int32_t*>(sorted_routes.data_ptr()):nullptr;
	p.rows=static_cast<bf16_t*>(act.data_ptr());
	p.row_ready=pulls_rows?static_cast<int32_t*>(row_ready.data_ptr()):nullptr;
	const int64_t nb1=act.size(0)/BN+1;
	p.h_ready=BN==128&&row_ready.numel()==2*nb1?static_cast<int32_t*>(row_ready.data_ptr())+nb1:nullptr;
	p.top_k=static_cast<int>(top_k);
	p.shard_rows=static_cast<int>(shard_rows);
	p.sixteen=16;
	p.code_mul=0x1084;
	static_assert(CL==1||(BN>=64&&!kHalfTiles),"clusters: full tiles of 64+ rows");
	RuntimeCheck(p.m_tiles%CL==0,"nvfp4_moe_wgmma: m-tiles per cluster");
	const CUtensorMap tmap_act=nvfp4_moe_sm90::make_act_map(act.data_ptr(),act.size(0),k,BN/CL);
	const int smem=smem_bytes<BN,STAGES>(n_experts);
	auto kernel=nvfp4_moe_wgmma_kernel<BN,STAGES,kGateUp,false,kHalfTiles,false,false,CL>;
	if constexpr(!kGateUp&&BN>=64){
		if(p.out_peers!=nullptr)kernel=nvfp4_moe_wgmma_kernel<BN,STAGES,false,true,false,false,false,CL>;
	}
	if constexpr(kGateUp&&BN>=64){
		if(p.pull!=nullptr)kernel=nvfp4_moe_wgmma_kernel<BN,STAGES,true,false,kHalfTiles,true,false,CL>;
		if(p.row_peers!=nullptr){
			kernel=p.pull!=nullptr?nvfp4_moe_wgmma_kernel<BN,STAGES,true,false,kHalfTiles,true,true,CL>:nvfp4_moe_wgmma_kernel<BN,STAGES,true,false,kHalfTiles,false,true,CL>;
		}
	}
	int max_smem=0;
	RuntimeDeviceCheck(cudaDeviceGetAttribute(&max_smem,cudaDevAttrMaxSharedMemoryPerBlockOptin,act.device().device_id));
	RuntimeCheck(smem<=max_smem,"nvfp4_moe_wgmma: too many experts for the shared memory");
	RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,max_smem));
	LaunchKernel(dim3(num_sms/CL*CL),dim3(384),act.device(),smem)
			.config({.use_pdl=!kGateUp&&p.h_ready!=nullptr&&p.out_peers!=nullptr,.cluster_dim=CL>1?std::optional<dim3>(dim3(CL,1,1)):std::nullopt})(kernel,tmap_act,p);
}
}
