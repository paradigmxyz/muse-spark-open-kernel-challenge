#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include "layout.cuh"
namespace sglang{
namespace device::dvkx{
using namespace device::nvfp4_moe_sm90;
constexpr int kMaxExperts=64;
constexpr int kTableSlots=32;
constexpr int kMaxBorrowed=8;
constexpr int kMaxPeers=8;
constexpr int kMaxIdRoutes=32768;
constexpr int kMaxNB=4;
constexpr int kHotRows=128;
constexpr int kKindHot64=5,kKindHot128=6;
constexpr int kKindHot48=8,kKindHot80=9,kKindHot96=10,kKindHot112=11;
constexpr int kMaxEntries=512;
constexpr int kMaxPullItems=256;
constexpr int kConsumerWarps=16;
constexpr int kConsumerThreads=32*kConsumerWarps;
constexpr int kProducerThreads=128;
constexpr int kBlockThreads=kProducerThreads+kConsumerThreads;
constexpr int kBlockWarps=kBlockThreads/32;
constexpr int kProducerRegs=32;
constexpr int kConsumerRegs=112;
constexpr int kBRowBytes=128;
constexpr int kColdCPS=2;
constexpr int kColdBChunkBytes=8*kMaxNB*kBRowBytes;
constexpr int kStages=8;
constexpr int kColdCodes=kColdCPS*kColdBChunkBytes;
constexpr int kHotCodes=kHotRows*kBRowBytes;
constexpr int kScalesOff=kColdCodes+kColdCPS*kGroupChunkBytes;
constexpr int kStageBytes=kScalesOff+kColdCPS*kGroupChunkScaleBytes;
static_assert(kHotCodes+kGroupChunkBytes<=kScalesOff&&kStageBytes%1024==0,"stage layout");
constexpr int kCtrTile=0,kCtrExit=1,kCtrDone=2,kCtrPull=kCtrDone+kMaxEntries;
constexpr int kNumCounters=kCtrPull+2*kMaxBorrowed;
constexpr int kSmemLimit=232448;
constexpr int kPinfoWords=32;
constexpr int kRowTabBytes=kProducerThreads*8*4;
constexpr int kFixedBytes=16*kStages+4*kStages+16*kMaxEntries+8*4*kMaxExperts+2*2*kMaxExperts+4*2*kMaxExperts+4*8+4*kConsumerWarps+8*kMaxPeers+4*kMaxExperts+4*kPinfoWords+8*kStages+kRowTabBytes+16*2;
constexpr int kSmemBytes=1024+kStages*kStageBytes+kFixedBytes;
static_assert(kSmemBytes<=kSmemLimit,"shared memory");
constexpr int kScanCnt=4*kMaxIdRoutes,kScanList=kScanCnt+4*kBlockWarps*kMaxExperts;
static_assert(kScanList+2*kMaxIdRoutes<=kStages*kStageBytes&&kScanList%16==0,"prologue scratch");
struct DvkxParams{
	const uint8_t*w13_codes;
	const uint8_t*w13_scales;
	const uint16_t*w13_gs;
	const uint8_t*w2_codes;
	const uint8_t*w2_scales;
	const uint16_t*w2_gs;
	const uint64_t*b_w13_codes;
	const uint64_t*b_w13_scales;
	const uint16_t*b_w13_gs;
	const uint64_t*b_w2_codes;
	const uint64_t*b_w2_scales;
	const uint16_t*b_w2_gs;
	const int32_t*owner_tags;
	const uint64_t*pull;
	int64_t pull_chunk;
	int pull_n[4];
	const uint64_t*out_peers;
	int num_peers;
	int rows_per_peer;
	int route_tag;
	const int32_t*topk_ids;
	const bf16_t*x;
	bf16_t*h;
	bf16_t*out;
	int16_t*routes;
	int32_t*counters;
	int num_tokens;
	int top_k;
	int num_own;
	int num_borrowed;
	int num_experts;
	int hidden;
	int inter;
	int32_t*activity;
	uint32_t mul_codes;
	uint32_t sixteen;
	const int64_t*slot_ptrs;
	const uint16_t*slot_gs;
};
NM_DEVICE void mbar_arrive_elect(uint32_t bar){
	asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\t@p mbarrier.arrive.shared::cta.b64 _, [%0];\n\t}"::"r"(bar):"memory");
}
NM_DEVICE void mbar_arrive_after_elect(uint32_t bar,uint32_t scratch,uint32_t dep){
	asm volatile("{\n\t.reg .pred p;\n\telect.sync _|p, 0xffffffff;\n\t@p st.shared.b32 [%1], %2;\n\t""@p mbarrier.arrive.shared::cta.b64 _, [%0];\n\t}"::"r"(bar),"r"(scratch),"r"(dep):"memory");
}
NM_DEVICE void cp_async_16(uint32_t dst,const void*src,uint32_t src_bytes){
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(dst),"l"(src),"r"(src_bytes):"memory");
}
NM_DEVICE void cp_async_arrive_noinc(uint32_t bar){
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"::"r"(bar):"memory");
}
NM_DEVICE void fence_proxy_async_smem(){
	asm volatile("fence.proxy.async.shared::cta;":::"memory");
}
NM_DEVICE void fence_proxy_async_global(){
	asm volatile("fence.proxy.async.global;":::"memory");
}
NM_DEVICE void bulk_store(void*dst,uint32_t src,uint32_t bytes){
	asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"::"l"(dst),"r"(src),"r"(bytes):"memory");
	asm volatile("cp.async.bulk.commit_group;":::"memory");
}
NM_DEVICE void bulk_wait_read(){
	asm volatile("cp.async.bulk.wait_group.read %0;"::"n"(1):"memory");
}
NM_DEVICE void bulk_wait_all(){
	asm volatile("cp.async.bulk.wait_group 0;":::"memory");
}
NM_DEVICE void prefetch_tensormap(const void*map){
	asm volatile("prefetch.tensormap [%0];"::"l"(map):"memory");
}
NM_DEVICE uint64_t evict_normal_policy(){
	uint64_t policy;
	asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(policy));
	return policy;
}
NM_DEVICE void red_release_gpu_add(int*ptr,int v){
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;"::"l"(ptr),"r"(v):"memory");
}
NM_DEVICE int route_at(const DvkxParams&p,int slot){
	return int(__ldcg(p.routes+slot));
}
NM_DEVICE int ld_route_if(bool pred,const int16_t*ptr){
	int v;
	asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\tmov.b32 %0, 0;\n\t@q ld.global.cg.u16 %0, [%1];\n\t}":"=r"(v):"l"(ptr),"r"(int(pred)):"memory");
	return v;
}
NM_DEVICE void stg_b16_if(bool pred,void*ptr,__nv_bfloat16 v){
	asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q st.global.b16 [%0], %1;\n\t}"::"l"(ptr),"h"(*reinterpret_cast<const uint16_t*>(&v)),"r"(int(pred)):"memory");
}
NM_DEVICE void stg_b32_if(bool pred,void*ptr,int v){
	asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q st.global.b32 [%0], %1;\n\t}"::"l"(ptr),"r"(v),"r"(int(pred)):"memory");
}
NM_DEVICE void stsm_x4_trans(uint32_t addr,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
	asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"::"r"(addr),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");
}
NM_DEVICE void stg_b128_if(bool pred,void*ptr,uint4 v){
	asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %5, 0;\n\t@q st.global.v4.b32 [%0], {%1, %2, %3, %4};\n\t}"::"l"(ptr),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w),"r"(int(pred)):"memory");
}
NM_DEVICE uint32_t bf2_bits(__nv_bfloat162 v){
	return*reinterpret_cast<const uint32_t*>(&v);
}
NM_DEVICE uint64_t shfl_u64(uint64_t v,int src){
	const uint32_t lo=__shfl_sync(0xffffffffu,uint32_t(v),src);
	const uint32_t hi=__shfl_sync(0xffffffffu,uint32_t(v>>32),src);
	return uint64_t(hi)<<32|lo;
}
struct Smem{
	uint8_t*ring;
	uint64_t*bars;
	int*meta;
	uint4*entry;
	uint64_t*wptr;
	uint16_t*gs;
	int*count;
	int*offset;
	int*misc;
	uint32_t*scratch;
	int*claim;
	uint64_t*peers;
	int*tag;
	int*pinfo;
	uint64_t*pbar;
	uint32_t*rowtab;
	uint4*trec;
	NM_DEVICE explicit Smem(uint8_t*base){
		ring=base;
		bars=reinterpret_cast<uint64_t*>(base+kStages*kStageBytes);
		meta=reinterpret_cast<int*>(bars+2*kStages);
		entry=reinterpret_cast<uint4*>(meta+kStages);
		wptr=reinterpret_cast<uint64_t*>(entry+kMaxEntries);
		gs=reinterpret_cast<uint16_t*>(wptr+4*kMaxExperts);
		count=reinterpret_cast<int*>(gs+2*kMaxExperts);
		offset=count+kMaxExperts;
		misc=offset+kMaxExperts;
		scratch=reinterpret_cast<uint32_t*>(misc+8);
		claim=misc+2;
		peers=reinterpret_cast<uint64_t*>(scratch+kConsumerWarps);
		tag=reinterpret_cast<int*>(peers+kMaxPeers);
		pinfo=tag+kMaxExperts;
		pbar=reinterpret_cast<uint64_t*>(pinfo+kPinfoWords);
		rowtab=reinterpret_cast<uint32_t*>(pbar+kStages);
		trec=reinterpret_cast<uint4*>(rowtab+kProducerThreads*8);
	}
};
constexpr uint32_t kOffBars=kStages*kStageBytes;
constexpr uint32_t kOffScratch=kOffBars+16*kStages+4*kStages+16*kMaxEntries+8*4*kMaxExperts+2*2*kMaxExperts+4*2*kMaxExperts+4*8;
constexpr uint32_t kOffPbar=kOffScratch+4*kConsumerWarps+8*kMaxPeers+4*kMaxExperts+4*kPinfoWords;
constexpr uint32_t kOffTrec=kOffPbar+8*kStages+kRowTabBytes;
static_assert((kOffScratch+4*kConsumerWarps)%8==0&&kOffPbar%8==0&&(kOffPbar+8*kStages)%16==0,"peers / pull barrier / row table alignment");
struct Tile{
	int gemm2,entry,mt,e,kind,n,first,h_row0,passes;
};
NM_DEVICE Tile decode_tile(int t,int num_entries,int m1,int m2,const uint4*s_entry){
	Tile ti;
	const int split=m1*num_entries;
	ti.gemm2=t>=split;
	const int m=ti.gemm2?m2:m1;
	const int tt=ti.gemm2?t-split:t;
	const int q=tt/m;
	const uint4 eq=s_entry[q];
	const int base=q-int(eq.y&0xFFFF);
	const int passes=int(eq.y>>16);
	const int off=tt-m*base;
	const int mt=passes==1?off:off/passes;
	ti.entry=base+off-mt*passes;
	const uint4 en=s_entry[ti.entry];
	ti.mt=mt;
	ti.e=int(en.x&0xFF);
	ti.kind=int((en.x>>8)&0xFF);
	ti.n=int(en.x>>16);
	ti.first=int(en.z);
	ti.h_row0=int(en.w);
	ti.passes=passes;
	return ti;
}
NM_DEVICE int64_t tensor_bytes(const DvkxParams&p,int t){
	const int64_t c13=int64_t(p.inter)*p.hidden,c2=int64_t(p.hidden)*p.inter/2;
	return t==0?c13:t==1?c13/8:t==2?c2:c2/8;
}
struct PullItem{
	const uint8_t*src;
	uint8_t*dst;
	int64_t bytes;
	int ctr;
};
NM_DEVICE PullItem pull_item(const DvkxParams&p,const int*pinfo,int t){
	const int U=pinfo[1],n13=pinfo[2],n2=pinfo[3];
	int half=0,k=t;
	if(t>=U*n13){
		half=1;
		k=t-U*n13;
	}
	const int per=half?n2:n13;
	const int u=k/per;
	k-=u*per;
	int tensor=2*half;
	if(k>=pinfo[4+tensor]){
		k-=pinfo[4+tensor];
		++tensor;
	}
	const int s=pinfo[16+u];
	const int S=p.num_borrowed;
	const int64_t off=int64_t(k)*p.pull_chunk;
	PullItem it;
	const int64_t left=tensor_bytes(p,tensor)-off;
	it.bytes=left<p.pull_chunk?left:p.pull_chunk;
	it.src=reinterpret_cast<const uint8_t*>(p.pull[tensor*S+s])+off;
	it.dst=reinterpret_cast<uint8_t*>(p.pull[(4+tensor)*S+s])+off;
	it.ctr=kCtrPull+2*s+half;
	return it;
}
NM_DEVICE int rem_kind(int rem){
	return rem<=48?kKindHot48:rem<=64?kKindHot64:rem<=80?kKindHot80:rem<=96?kKindHot96:rem<=112?kKindHot112:kKindHot128;
}
NM_DEVICE bool hot_wide(int kind){
	return kind==kKindHot128||kind>=kKindHot80;
}
NM_DEVICE void build_entries(const DvkxParams&p,const Smem&sm,uint8_t*smem,int tid){
	const int warp=tid/32,lane=tid%32;
	const int*s_ids=reinterpret_cast<const int*>(smem);
	int*s_wcnt=reinterpret_cast<int*>(smem+kScanCnt);
	int16_t*s_list=reinterpret_cast<int16_t*>(smem+kScanList);
	const int num_routes=p.num_tokens*p.top_k;
	const int num_experts=p.num_experts;
	{
		const uint32_t dst0=smem_u32(smem);
		const char*src0=reinterpret_cast<const char*>(p.topk_ids);
		const int pieces=(num_routes+3)/4;
		for(int i=tid;i<pieces;i+=kBlockThreads){
			const int left=4*(num_routes-4*i);
			cp_async_16(dst0+16*i,src0+16*i,left>=16?16u:uint32_t(left));
		}
		asm volatile("cp.async.commit_group;":::"memory");
	}
	for(int i=tid;i<kBlockWarps*kMaxExperts;i+=kBlockThreads)s_wcnt[i]=0;
	if(tid<num_experts){
		if(tid<p.num_own&&p.slot_ptrs!=nullptr){
#pragma unroll
			for(int t=0;t<4;++t)sm.wptr[t*kMaxExperts+tid]=uint64_t(p.slot_ptrs[t*kTableSlots+tid]);
			sm.gs[tid]=p.slot_gs[tid];
			sm.gs[kMaxExperts+tid]=p.slot_gs[kTableSlots+tid];
			sm.tag[tid]=p.route_tag;
		}else if(tid<p.num_own){
			const int64_t c13=int64_t(p.inter)*p.hidden,c2=int64_t(p.hidden)*p.inter/2;
			sm.wptr[0*kMaxExperts+tid]=reinterpret_cast<uint64_t>(p.w13_codes+tid*c13);
			sm.wptr[1*kMaxExperts+tid]=reinterpret_cast<uint64_t>(p.w13_scales+tid*(c13/8));
			sm.wptr[2*kMaxExperts+tid]=reinterpret_cast<uint64_t>(p.w2_codes+tid*c2);
			sm.wptr[3*kMaxExperts+tid]=reinterpret_cast<uint64_t>(p.w2_scales+tid*(c2/8));
			sm.gs[tid]=p.w13_gs[tid];
			sm.gs[kMaxExperts+tid]=p.w2_gs[tid];
			sm.tag[tid]=p.route_tag;
		}else{
			const int s=tid-p.num_own;
			sm.wptr[0*kMaxExperts+tid]=p.b_w13_codes[s];
			sm.wptr[1*kMaxExperts+tid]=p.b_w13_scales[s];
			sm.wptr[2*kMaxExperts+tid]=p.b_w2_codes[s];
			sm.wptr[3*kMaxExperts+tid]=p.b_w2_scales[s];
			sm.gs[tid]=p.b_w13_gs[s];
			sm.gs[kMaxExperts+tid]=p.b_w2_gs[s];
			sm.tag[tid]=p.owner_tags!=nullptr?p.owner_tags[s]:p.route_tag;
		}
	}
	if(p.out_peers!=nullptr&&tid>=64&&tid<64+p.num_peers)sm.peers[tid-64]=p.out_peers[tid-64];
	if(tid==96){
		int U=0,mask=0;
		if(p.pull!=nullptr)
			for(int s=0;s<p.num_borrowed;++s)
				if(p.pull[s]!=0){
					sm.pinfo[16+U++]=s;
					mask|=1<<s;
				}
		int n[4];
		for(int t=0;t<4;++t){
			n[t]=p.pull_n[t];
			sm.pinfo[4+t]=n[t];
		}
		sm.pinfo[1]=U;
		sm.pinfo[2]=n[0]+n[1];
		sm.pinfo[3]=n[2]+n[3];
		sm.pinfo[0]=U*(n[0]+n[1]+n[2]+n[3]);
		sm.pinfo[8]=mask;
	}
	asm volatile("cp.async.wait_group 0;":::"memory");
	__syncthreads();
	const int chunks=(num_routes+31)/32;
	const int per_warp=(chunks+kBlockWarps-1)/kBlockWarps;
	const int c_begin=warp*per_warp,c_end=min(chunks,c_begin+per_warp);
	int*my_cnt=s_wcnt+warp*kMaxExperts;
	const uint32_t lt=(1u<<lane)-1;
	int*s_pk=const_cast<int*>(s_ids);
	for(int c=c_begin;c<c_end;++c){
		const int r=32*c+lane;
		const int id=r<num_routes?s_ids[r]:-1;
		const int e=(id>=0&&id<num_experts)?id:-1;
		const uint32_t peers=__match_any_sync(0xffffffffu,e);
		const int before=e>=0?my_cnt[e]:0;
		__syncwarp();
		if(e>=0&&(peers&lt)==0)my_cnt[e]=before+__popc(peers);
		if(r<num_routes)s_pk[r]=e<0?-1:(e|(before+__popc(peers&lt))<<8);
		__syncwarp();
	}
	__syncthreads();
	if(warp==0){
		const int halves=num_experts>32?2:1;
		int run=0;
#pragma unroll
		for(int hh=0;hh<2;++hh){
			if(hh>=halves)continue;
			const int e=lane+32*hh;
			int total=0;
			for(int w=0;w<kBlockWarps;++w){
				const int v=s_wcnt[w*kMaxExperts+e];
				s_wcnt[w*kMaxExperts+e]=total;
				total+=v;
			}
			const int count=e<num_experts?total:0;
			int incl=count;
#pragma unroll
			for(int d=1;d<32;d*=2){
				const int v=__shfl_up_sync(0xffffffffu,incl,d);
				if(lane>=d)incl+=v;
			}
			sm.count[e]=count;
			sm.offset[e]=run+incl-count;
			run+=__shfl_sync(0xffffffffu,incl,31);
		}
		if(lane==0)sm.misc[1]=run;
	}
	if(tid<64){
		named_bar_sync(2,64);
		const int n=num_experts>32?64:32;
		if(tid<n){
			const int e=tid,count=sm.count[e],own=p.num_own;
			const uint32_t key=uint32_t(e>=own)<<24|uint32_t(65535-count)<<8|uint32_t(e);
			int ebase=0,hbase=0,total=0;
#pragma unroll 8
			for(int k=0;k<n;++k){
				const int ck=sm.count[k];
				const int nek=(ck+kHotRows-1)/kHotRows;
				const int before=int(uint32_t(k>=own)<<24|uint32_t(65535-ck)<<8|uint32_t(k))<int(key);
				ebase+=before*nek;
				hbase+=before*((ck+7)/8);
				total+=nek;
			}
			const int q=count/kHotRows,ne=q+(count%kHotRows!=0);
			if(ne>0){
				const int offset=sm.offset[e],h0=8*hbase;
				const uint32_t y=uint32_t(ne)<<16;
				int en=ebase;
				for(int i=0;i<q;++i,++en)
					sm.entry[en]=make_uint4(uint32_t(e|kKindHot128<<8|kHotRows<<16),y|uint32_t(en-ebase),uint32_t(offset+kHotRows*i),uint32_t(h0+kHotRows*i));
				const int r0=kHotRows*q,rem=count-r0;
				if(rem!=0){
					const int kind=rem<=32?(rem+7)/8:rem_kind(rem);
					sm.entry[en]=make_uint4(uint32_t(e|kind<<8|rem<<16),y|uint32_t(en-ebase),uint32_t(offset+r0),uint32_t(h0+r0));
				}
			}
			if(e==0)sm.misc[0]=total;
		}
	}
	__syncthreads();
	for(int c=c_begin;c<c_end;++c){
		const int r=32*c+lane;
		const int pk=r<num_routes?s_pk[r]:-1;
		if(pk>=0)s_list[sm.offset[pk&0xFF]+my_cnt[pk&0xFF]+(pk>>8)]=int16_t(r);
	}
	__syncthreads();
	const int vecs=(sm.misc[1]+7)/8;
	for(int i=tid;i<vecs;i+=kBlockThreads)
		reinterpret_cast<uint4*>(p.routes)[i]=reinterpret_cast<const uint4*>(s_list)[i];
	fence_proxy_async_smem();
	__syncthreads();
}
NM_DEVICE void pull_copy(const DvkxParams&p,const Smem&sm,int t){
	const PullItem it=pull_item(p,sm.pinfo,t);
	uint32_t pphase=uint32_t(sm.misc[6]);
	const uint32_t ring=smem_u32(sm.ring),pbar=smem_u32(sm.pbar);
	const int n=int((it.bytes+kStageBytes-1)/kStageBytes);
	int issued=0;
	auto piece_bytes=[&](int i){
		const int64_t left=it.bytes-int64_t(i)*kStageBytes;
		return uint32_t(left<kStageBytes?left:kStageBytes);
	};
	auto issue=[&](){
		const int slot=issued%kStages;
		const uint32_t nb=piece_bytes(issued);
		mbar_expect_tx(pbar+8*slot,nb);
		bulk_load(ring+slot*kStageBytes,it.src+int64_t(issued)*kStageBytes,nb,pbar+8*slot);
		++issued;
	};
	while(issued<n&&issued<kStages-1)issue();
	for(int j=0;j<n;++j){
		const int slot=j%kStages;
		mbar_wait(pbar+8*slot,(pphase>>slot)&1u);
		pphase^=1u<<slot;
		bulk_store(it.dst+int64_t(j)*kStageBytes,ring+slot*kStageBytes,piece_bytes(j));
		if(issued<n){
			bulk_wait_read();
			issue();
		}
	}
	sm.misc[6]=int(pphase);
	bulk_wait_all();
	fence_proxy_async_global();
	__threadfence();
	red_release_gpu_add(p.counters+it.ctr,1);
}
template<bool kPull>NM_DEVICE void produce(const DvkxParams&p,const CUtensorMap*tmap_h,const Smem&sm,int pwarp,int lane,int total_items,int num_entries,int m1,int m2,int claim0){
	const uint64_t pol_first=evict_first_policy();
	const uint64_t pol_normal=evict_normal_policy();
	const int row_q=lane&7,row_sub=lane>>3;
	const uint32_t dst_cold=pwarp*4*kBRowBytes+row_sub*kBRowBytes+((row_q^(4*(pwarp&1)+row_sub))<<4);
	const int hsub=lane>>1,half=lane&1;
	const uint32_t hswz=uint32_t(hsub&6),hbit=uint32_t((half^hsub)&1);
	const uint32_t ring=smem_u32(sm.ring);
	const uint32_t bars=smem_u32(sm.bars);
	int stage=0;
	uint32_t phase=0;
	int seq=0;
	auto stream=[&]<bool kHot,int G>(const Tile&ti,int t){
		constexpr int cps=kHot?1:kColdCPS;
		constexpr uint32_t code_bytes=cps*kGroupChunkBytes,scale_bytes=cps*kGroupChunkScaleBytes;
		constexpr uint32_t code_dst=kHot?kHotCodes:kColdCodes;
		constexpr bool tma_h=kHot&&G==2;
		const bool gemm2=G==0?ti.gemm2!=0:G==2;
		const int K=gemm2?p.inter:p.hidden;
		const int s1=K/(kChunkK*cps);
		const char*rows[2];
		uint32_t bytes[2],drow[2];
		int nrow=0;
		const char*src_base=reinterpret_cast<const char*>(gemm2?p.h:p.x);
		if constexpr(tma_h){
			nrow=0;
		}else if constexpr(kHot){
			const int quarter=hot_wide(ti.kind)?kHotRows/4:kHotRows/8;
			nrow=quarter/16;
#pragma unroll
			for(int i=0;i<2;++i){
				const int j=quarter*pwarp+16*i+hsub;
				const bool valid=i<nrow&&j<ti.n;
				const int row=!valid?0:gemm2?ti.h_row0+j:route_at(p,ti.first+j)/p.top_k;
				rows[i]=src_base+int64_t(row)*(2*K)+half*16;
				bytes[i]=valid?16u:0u;
				drow[i]=uint32_t(j)*kBRowBytes;
			}
		}else{
#pragma unroll
			for(int i=0;i<2;++i){
				const int j=4*(pwarp+4*i)+row_sub;
				const bool valid=gemm2?j<8*ti.kind:j<ti.n;
				const int row=!valid?0:gemm2?ti.h_row0+j:route_at(p,ti.first+j)/p.top_k;
				rows[i]=src_base+int64_t(row)*(2*K)+row_q*16;
				bytes[i]=valid?16u:0u;
				drow[i]=0;
			}
			nrow=(2*ti.kind-pwarp+3)/4;
		}
		const uint8_t*codes=nullptr;
		const uint8_t*scales=nullptr;
		uint64_t pol=0;
		if(pwarp==0){
			const int64_t chunk=int64_t(ti.mt)*(K/kChunkK);
			codes=reinterpret_cast<const uint8_t*>(sm.wptr[(gemm2?2:0)*kMaxExperts+ti.e])+chunk*kGroupChunkBytes;
			scales=reinterpret_cast<const uint8_t*>(sm.wptr[(gemm2?3:1)*kMaxExperts+ti.e])+chunk*kGroupChunkScaleBytes;
			pol=ti.passes==1?pol_first:pol_normal;
		}
		const uint32_t tx_h=tma_h?(hot_wide(ti.kind)?kHotRows:kHotRows/2)*kBRowBytes:0u;
		auto weights=[&](int si){
			if(pwarp==0&&lane==0){
				const uint32_t full=bars+8*stage;
				sm.meta[stage]=t;
				mbar_expect_tx(full,code_bytes+scale_bytes+tx_h);
				bulk_load_once(ring+stage*kStageBytes+code_dst,codes,code_bytes,full,pol);
				bulk_load_once(ring+stage*kStageBytes+kScalesOff,scales,scale_bytes,full,pol);
			}
			codes+=code_bytes;
			scales+=scale_bytes;
		};
		int kel=0;
		auto act=[&](int st){
			const uint32_t dst=ring+st*kStageBytes;
			if constexpr(tma_h){
				if(pwarp==0&&lane==0){
					const uint32_t full=bars+8*st;
					tma_load_2d(dst,tmap_h,full,kel,ti.h_row0);
					if(hot_wide(ti.kind))tma_load_2d(dst+64*kBRowBytes,tmap_h,full,kel,ti.h_row0+64);
				}
				kel+=kChunkK;
			}else if constexpr(kHot){
#pragma unroll
				for(int i=0;i<2;++i)
					if(i<nrow){
#pragma unroll
						for(int pp=0;pp<4;++pp)
							cp_async_16(dst+drow[i]+((((2u*pp)^hswz)|hbit)<<4),rows[i]+32*pp,bytes[i]);
						rows[i]+=kBRowBytes;
					}
			}else{
				if(nrow>0){
#pragma unroll
					for(int c=0;c<kColdCPS;++c)
						cp_async_16(dst+dst_cold+c*kColdBChunkBytes,rows[0]+c*kBRowBytes,bytes[0]);
					rows[0]+=kColdCPS*kBRowBytes;
				}
				if(nrow>1){
#pragma unroll
					for(int c=0;c<kColdCPS;++c)
						cp_async_16(dst+dst_cold+16*kBRowBytes+c*kColdBChunkBytes,rows[1]+c*kBRowBytes,bytes[1]);
					rows[1]+=kColdCPS*kBRowBytes;
				}
			}
			cp_async_arrive_noinc(bars+8*st);
		};
		if(pwarp==0&&lane==0)
			sm.trec[seq&1]=make_uint4(uint32_t(ti.e|ti.kind<<8|ti.n<<16),uint32_t(ti.entry|ti.mt<<16|ti.gemm2<<24),uint32_t(ti.first),uint32_t(ti.h_row0));
		int s=0;
		if(gemm2){
			const int pre=min(kStages,s1),st0=stage;
			for(int i=0;i<pre;++i){
				mbar_wait(bars+8*(kStages+stage),phase^1);
				weights(i);
				if(++stage==kStages){
					stage=0;
					phase^=1;
				}
			}
			const int*flag=p.counters+kCtrDone+ti.entry;
			while(ld_acquire(flag)<m1*kConsumerWarps)__nanosleep(128);
			if constexpr(tma_h){
				if(pwarp==0&&lane==0){
					fence_proxy_async_global();
					fence_proxy_async_smem();
				}
			}
			for(int i=0,st=st0;i<pre;++i,st=st+1==kStages?0:st+1)act(st);
			s=pre;
		}
		for(;s<s1;++s){
			mbar_wait(bars+8*(kStages+stage),phase^1);
			weights(s);
			act(stage);
			if(++stage==kStages){
				stage=0;
				phase^=1;
			}
		}
	};
	int next=claim0;
	int k=0;
	int t;
	for(;;++k){
		if(pwarp==0&&lane==0)sm.claim[k&1]=next;
		named_bar_sync(1,kProducerThreads);
		t=sm.claim[k&1];
		if(t>=sm.pinfo[0]||t>=total_items)break;
		if(pwarp==0&&lane==0){
			next=atomicAdd(p.counters+kCtrTile,1);
			if constexpr(kPull)pull_copy(p,sm,t);
		}
	}
	while(t<total_items){
		if(pwarp==0&&lane==0)next=atomicAdd(p.counters+kCtrTile,1);
		const int tt=t-sm.pinfo[0];
		const Tile ti=decode_tile(tt,num_entries,m1,m2,sm.entry);
		if(kPull&&pwarp==0&&lane==0&&ti.e>=p.num_own&&((sm.pinfo[8]>>(ti.e-p.num_own))&1)){
			const int*ctr=p.counters+kCtrPull+2*(ti.e-p.num_own)+(ti.gemm2?1:0);
			const int target=sm.pinfo[ti.gemm2?3:2];
			while(ld_acquire(ctr)<target)__nanosleep(256);
			fence_proxy_async_global();
		}
		if(ti.kind>kMaxNB){
			if(ti.gemm2)
				stream.template operator()<true,2>(ti,tt);
			else
				stream.template operator()<true,1>(ti,tt);
		}else{
			stream.template operator()<false,0>(ti,tt);
		}
		++seq;
		++k;
		if(pwarp==0&&lane==0)sm.claim[k&1]=next;
		named_bar_sync(1,kProducerThreads);
		t=sm.claim[k&1];
	}
	mbar_wait(bars+8*(kStages+stage),phase^1);
	if(pwarp==0&&lane==0){
		sm.meta[stage]=-1;
		mbar_arrive(bars+8*stage);
	}
	cp_async_arrive_noinc(bars+8*stage);
	if(pwarp==0){
		int last=0;
		if(lane==0){
			__threadfence();
			last=atomicAdd(p.counters+kCtrExit,1)==int(gridDim.x)-1;
		}
		if(__shfl_sync(0xffffffffu,last,0)){
			__threadfence();
			for(int u=lane;u<sm.pinfo[1];u+=32){
				const int s=sm.pinfo[16+u];
				while(ld_acquire(p.counters+kCtrPull+2*s)<sm.pinfo[2]||ld_acquire(p.counters+kCtrPull+2*s+1)<sm.pinfo[3])
					__nanosleep(256);
			}
			__syncwarp();
			for(int i=lane;i<num_entries;i+=32)p.counters[kCtrDone+i]=0;
			for(int i=lane;i<2*kMaxBorrowed;i+=32)p.counters[kCtrPull+i]=0;
			if(lane==0){
				p.counters[kCtrTile]=0;
				p.counters[kCtrExit]=0;
			}
		}
	}
}
template<int NB,int CPS>NM_DEVICE uint32_t mma_stage(float*acc,uint32_t b_st,uint32_t code_st,uint32_t scale_st,uint32_t boff0,uint32_t boff1,uint32_t sixteen,uint32_t mul){
	uint32_t dep=0;
#pragma unroll
	for(int c=0;c<CPS;++c){
		uint32_t b[NB][4][2];
		const uint32_t act=b_st+c*kColdBChunkBytes;
#pragma unroll
		for(int nb=0;nb<NB;++nb){
			ldsm_x4(act+nb*8*kBRowBytes+boff0,b[nb][0]);
			ldsm_x4(act+nb*8*kBRowBytes+boff1,b[nb][2]);
			dep^=b[nb][0][0]^b[nb][2][0];
		}
		const uint4 q=lds_u32x4(code_st+c*kGroupChunkBytes);
		const uint2 sb=lds_u32x2(scale_st+c*kGroupChunkScaleBytes);
		const uint32_t qs[4]={q.x,q.y,q.z,q.w};
		dep^=q.x^sb.x;
#pragma unroll
		for(int j=0;j<4;++j){
			uint32_t a[4];
			decode_fragment(qs[j],decode_scales(sb,j,sixteen),mul,a);
#pragma unroll
			for(int nb=0;nb<NB;++nb)mma_16816(&acc[4*nb],a,b[nb][j][0],b[nb][j][1]);
		}
	}
	return dep;
}
struct ConsumerCtx{
	uint32_t base;
	uint32_t code_off,scale_off;
	uint32_t boff0,boff1;
	int lane,cwarp;
};
template<uint32_t kScratch,typename Params>NM_DEVICE void publish_gemm1(const Params&p,const ConsumerCtx&cx,int entry){
	__threadfence_block();
	__syncwarp();
	if(cx.lane==0){
		const uint32_t tile_ctr=cx.base+kScratch+4;
		int old;
		asm volatile("atom.release.cta.shared::cta.add.s32 %0, [%1], 1;":"=r"(old):"r"(tile_ctr):"memory");
		if(old==kConsumerWarps-1){
			asm volatile("fence.acq_rel.gpu;":::"memory");
			asm volatile("st.shared.b32 [%0], 0;"::"r"(tile_ctr):"memory");
			asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;"::"l"(p.counters+kCtrDone+entry),"r"(kConsumerWarps):"memory");
		}
	}
}
NM_DEVICE __nv_bfloat162 gs_pair(const Smem&sm,int which,int e){
	const uint16_t bits=sm.gs[which*kMaxExperts+e];
	const __nv_bfloat16 v=*reinterpret_cast<const __nv_bfloat16*>(&bits);
	return __halves2bfloat162(v,v);
}
template<bool kScatter>NM_DEVICE bf16_t*out_row(const DvkxParams&p,const Smem&sm,int w){
	if constexpr(kScatter)
		return reinterpret_cast<bf16_t*>(sm.peers[w>>24])+int64_t(w&0xFFFFFF)*p.hidden;
	else
		return p.out+int64_t(w)*p.hidden;
}
NM_DEVICE int32_t*tag_ptr(const DvkxParams&p,const Smem&sm,int w){
	return reinterpret_cast<int32_t*>(reinterpret_cast<bf16_t*>(sm.peers[w>>24])+int64_t(p.rows_per_peer)*p.hidden)+(w&0xFFFFFF);
}
NM_DEVICE uint64_t desc_from_lo(uint32_t lo){
	uint64_t d;
	asm("mov.b64 %0, {%1, %2};":"=l"(d):"r"(lo),"r"(uint32_t((1024>>4)|(1u<<30))));
	return d;
}
template<bool kScatter>NM_DEVICE int route_word(const DvkxParams&p,int r){
	if constexpr(kScatter){
		const int owner=r/p.rows_per_peer;
		return owner<<24|(r-owner*p.rows_per_peer);
	}else{
		return r;
	}
}
template<int kWords,bool kScatter>NM_DEVICE void route_rows(const DvkxParams&p,const Smem&sm,const ConsumerCtx&cx,const Tile&ti,const int*rv,uint64_t*base){
	int rw[kWords];
#pragma unroll
	for(int k=0;k<kWords;++k)rw[k]=route_word<kScatter>(p,rv[k]);
#pragma unroll
	for(int k=0;k<kWords;++k)base[k]=reinterpret_cast<uint64_t>(out_row<kScatter>(p,sm,rw[k]));
	if constexpr(kScatter){
		if(ti.mt==0&&cx.cwarp==0){
			const int tag=sm.tag[ti.e];
#pragma unroll
			for(int k=0;k<kWords;++k)stg_b32_if(32*k+cx.lane<ti.n,tag_ptr(p,sm,rw[k]),tag);
		}
	}
}
NM_DEVICE Tile tile_of(const ConsumerCtx&cx,int seq){
	const uint4 r=lds_u32x4(cx.base+kOffTrec+16u*uint32_t(seq&1));
	Tile ti;
	ti.e=int(r.x&0xFF);
	ti.kind=int((r.x>>8)&0xFF);
	ti.n=int(r.x>>16);
	ti.entry=int(r.y&0xFFFF);
	ti.mt=int((r.y>>16)&0xFF);
	ti.gemm2=int(r.y>>24);
	ti.first=int(r.z);
	ti.h_row0=int(r.w);
	ti.passes=0;
	return ti;
}
template<int NB8,bool kGateUp,bool kScatter>NM_DEVICE void epilogue(const DvkxParams&p,const Smem&sm,const ConsumerCtx&cx,const Tile&ti,const float*acc,int n_store,const int*rv){
	const int g=cx.lane/4,t2=2*(cx.lane%4);
	const __nv_bfloat162 gs=gs_pair(sm,kGateUp?0:1,ti.e);
	if constexpr(kGateUp){
		const int feat=ti.mt*(kGroupRows/2)+8*cx.cwarp+g;
		bf16_t*dst=p.h+int64_t(ti.h_row0+t2)*p.inter+feat;
#pragma unroll
		for(int b=0;b<NB8;++b){
			const __nv_bfloat162 lo=scale_pair(acc+4*b,gs),hi=scale_pair(acc+4*b+2,gs);
			const float x0=__bfloat162float(lo.x),x1=__bfloat162float(lo.y);
			stg_b16_if(8*b+t2<n_store,dst+int64_t(8*b)*p.inter,silu_mul(x0,hi.x));
			stg_b16_if(8*b+t2+1<n_store,dst+int64_t(8*b+1)*p.inter,silu_mul(x1,hi.y));
		}
		publish_gemm1<kOffScratch>(p,cx,ti.entry);
	}else{
		const int row=ti.mt*kGroupRows+kSlabRows*cx.cwarp+g;
		constexpr int kWords=(8*NB8+31)/32;
		uint64_t base[kWords];
		route_rows<kWords,kScatter>(p,sm,cx,ti,rv,base);
#pragma unroll
		for(int b=0;b<NB8;++b){
			const __nv_bfloat162 lo=scale_pair(acc+4*b,gs),hi=scale_pair(acc+4*b+2,gs);
			const int tok=8*b+t2;
			bf16_t*d0=reinterpret_cast<bf16_t*>(shfl_u64(base[b/4],8*(b%4)+t2))+row;
			bf16_t*d1=reinterpret_cast<bf16_t*>(shfl_u64(base[b/4],8*(b%4)+t2+1))+row;
			stg_b16_if(tok<ti.n,d0,lo.x);
			stg_b16_if(tok<ti.n,d0+8,hi.x);
			stg_b16_if(tok+1<ti.n,d1,lo.y);
			stg_b16_if(tok+1<ti.n,d1+8,hi.y);
		}
	}
}
template<int NB8,bool kGateUp,bool kScatter>NM_DEVICE void epilogue_staged(const DvkxParams&p,const Smem&sm,const ConsumerCtx&cx,const Tile&ti,const float*acc,const int*rv,uint32_t stg,uint32_t rel_bar){
	const int lane=cx.lane;
	const uint32_t ul=uint32_t(lane);
	const __nv_bfloat162 gs=gs_pair(sm,kGateUp?0:1,ti.e);
	if constexpr(kGateUp){
		constexpr int kRounds=(NB8+3)/4;
		const uint32_t par=uint32_t(cx.cwarp&1);
		const int bar=2+(cx.cwarp>>1);
		const uint32_t wrow=stg+16u*(ul^(4u*par));
		const uint32_t tt=16u*par+(ul>>1),hh=ul&1;
		const uint32_t rrow=stg-par*kUnitBytes+hh*kUnitBytes+16u*(tt^(4u*hh));
		const int feat=ti.mt*(kGroupRows/2)+8*((cx.cwarp&~1)+int(hh));
		bf16_t*dst=p.h+int64_t(ti.h_row0+int(tt))*p.inter+feat;
#pragma unroll
		for(int j=0;j<kRounds;++j){
			uint32_t r[4];
#pragma unroll
			for(int i=0;i<4;++i){
				const int b=4*j+i;
				if(b<NB8){
					const __nv_bfloat162 lo=scale_pair(acc+4*b,gs),hi=scale_pair(acc+4*b+2,gs);
					const float x0=__bfloat162float(lo.x),x1=__bfloat162float(lo.y);
					r[i]=bf2_bits(__halves2bfloat162(silu_mul(x0,hi.x),silu_mul(x1,hi.y)));
				}else{
					r[i]=0;
				}
			}
			if(j>0)named_bar_sync(bar,64);
			stsm_x4_trans(wrow,r[0],r[1],r[2],r[3]);
			named_bar_sync(bar,64);
			const uint4 v=lds_u32x4(rrow);
			stg_b128_if(32*j+int(tt)<ti.n,dst+int64_t(32*j)*p.inter,v);
		}
		named_bar_sync(bar,64);
		fence_proxy_async_smem();
		mbar_arrive_elect(rel_bar);
		publish_gemm1<kOffScratch>(p,cx,ti.entry);
	}else{
		static_assert(NB8%2==0,"hot widths are multiples of 16");
		constexpr int kWords=(8*NB8+31)/32,kRounds=NB8/2;
		uint64_t base[kWords];
		route_rows<kWords,kScatter>(p,sm,cx,ti,rv,base);
		const uint32_t wrow=stg+32u*(8u*(ul>>4)+(ul&7))+16u*(((ul>>3)^(ul>>2))&1);
		const uint32_t rrow=stg+32u*(ul>>1)+16u*((ul^(ul>>3))&1);
		const int row0=ti.mt*kGroupRows+kSlabRows*cx.cwarp+8*(lane&1);
#pragma unroll
		for(int j=0;j<kRounds;++j){
			const int b0=2*j,b1=2*j+1;
			const __nv_bfloat162 lo0=scale_pair(acc+4*b0,gs),hi0=scale_pair(acc+4*b0+2,gs);
			const __nv_bfloat162 lo1=scale_pair(acc+4*b1,gs),hi1=scale_pair(acc+4*b1+2,gs);
			bf16_t*d=reinterpret_cast<bf16_t*>(shfl_u64(base[j/2],16*(j&1)+(lane>>1)))+row0;
			if(j>0)__syncwarp();
			stsm_x4_trans(wrow,bf2_bits(lo0),bf2_bits(hi0),bf2_bits(lo1),bf2_bits(hi1));
			__syncwarp();
			const uint4 v=lds_u32x4(rrow);
			stg_b128_if(16*j+(lane>>1)<ti.n,d,v);
		}
		fence_proxy_async_smem();
		mbar_arrive_elect(rel_bar);
	}
}
template<int NB,bool kGateUp,bool kScatter>NM_DEVICE void consume_cold(const DvkxParams&p,const Smem&sm,const ConsumerCtx&cx,int&stage,uint32_t&phase,const int*rv,int seq){
	float acc[4*NB];
#pragma unroll
	for(int i=0;i<4*NB;++i)acc[i]=0.f;
	const int stages=(kGateUp?p.hidden:p.inter)/(kChunkK*kColdCPS);
	auto one=[&](int st){
		mbar_wait(cx.base+kOffBars+8*st,phase);
		const uint32_t sb=cx.base+st*kStageBytes;
		const uint32_t dep=mma_stage<NB,kColdCPS>(acc,sb,sb+kColdCodes+cx.code_off,sb+kScalesOff+cx.scale_off,cx.boff0,cx.boff1,p.sixteen,p.mul_codes);
		__syncwarp();
		mbar_arrive_after_elect(cx.base+kOffBars+8*(kStages+st),cx.base+kOffScratch,dep);
	};
	static_assert(kStages%2==0,"stage pairs");
	for(int s=0;s<stages;s+=2){
		one(stage);
		one(stage+1);
		stage+=2;
		if(stage==kStages){
			stage=0;
			phase^=1;
		}
	}
	const Tile ti=tile_of(cx,seq);
	epilogue<NB,kGateUp,kScatter>(p,sm,cx,ti,acc,8*NB,rv);
}
template<bool kScatter>NM_DEVICE void consume_cold_wg(const DvkxParams&p,const Smem&sm,const ConsumerCtx&cx,int nb,bool gemm2,uint32_t&phase,const int*rv,int seq){
	float acc[16];
#pragma unroll
	for(int i=0;i<16;++i)acc[i]=0.f;
	const int stages=(gemm2?p.inter:p.hidden)/(kChunkK*kColdCPS);
	const uint32_t dbase=((cx.base&0x3FFFF)>>4)|(1u<<16);
	auto release=[&](int st){
		mbar_arrive_elect(cx.base+kOffBars+8*(kStages+st));
	};
	uint32_t fr[16];
	for(int s0=0;s0<stages;s0+=kStages){
#pragma unroll
		for(int st=0;st<kStages;++st){
			mbar_wait(cx.base+kOffBars+8*st,phase);
			fence_proxy_async_smem();
			const uint32_t sb=cx.base+st*kStageBytes;
#pragma unroll
			for(int c=0;c<kColdCPS;++c){
				const uint4 q=lds_u32x4(sb+kColdCodes+cx.code_off+c*kGroupChunkBytes);
				const uint2 sc=lds_u32x2(sb+kScalesOff+cx.scale_off+c*kGroupChunkScaleBytes);
				const uint32_t qs[4]={q.x,q.y,q.z,q.w};
#pragma unroll
				for(int j=0;j<4;++j)decode_fragment(qs[j],decode_scales(sc,j,p.sixteen),p.mul_codes,&fr[4*j]);
				const uint32_t off=uint32_t(st*kStageBytes+c*kColdBChunkBytes)>>4;
				keep_regs<16>(acc);
				wgmma_fence();
#pragma unroll
				for(int j=0;j<4;++j)
					wgmma_rs<32>(acc,&fr[4*j],desc_from_lo(dbase+off+2*j));
				wgmma_commit();
				keep_regs<16>(acc);
				wgmma_wait<0>();
				keep_regs<16>(fr);
			}
			release(st);
		}
		phase^=1;
	}
	keep_regs<16>(acc);
	const Tile ti=tile_of(cx,seq);
	if(gemm2)
		epilogue<4,false,kScatter>(p,sm,cx,ti,acc,8*nb,rv);
	else
		epilogue<4,true,kScatter>(p,sm,cx,ti,acc,8*nb,rv);
}
template<int N,bool kScatter>NM_DEVICE void consume_hot(const DvkxParams&p,const Smem&sm,const ConsumerCtx&cx,bool gemm2,int&stage,uint32_t&phase,const int*rv,int seq){
	float acc[N/2];
#pragma unroll
	for(int i=0;i<N/2;++i)acc[i]=0.f;
	const int stages=(gemm2?p.inter:p.hidden)/kChunkK;
	const uint64_t desc0=make_desc_b(cx.base);
	auto load_decode=[&](int st,uint32_t*a){
		const uint32_t sb=cx.base+st*kStageBytes;
		const uint4 q=lds_u32x4(sb+kHotCodes+cx.code_off);
		const uint2 sc=lds_u32x2(sb+kScalesOff+cx.scale_off);
		const uint32_t words[4]={q.x,q.y,q.z,q.w};
#pragma unroll
		for(int s=0;s<4;++s)decode_fragment(words[s],decode_scales(sc,s,p.sixteen),p.mul_codes,a+4*s);
	};
	auto issue=[&](int st,const uint32_t*a){
		const uint64_t desc=desc0+uint64_t((st*kStageBytes)>>4);
		keep_regs<N/2>(acc);
		wgmma_fence();
#pragma unroll
		for(int s=0;s<4;++s)wgmma_rs<N>(acc,a+4*s,desc+2*s);
		wgmma_commit();
		keep_regs<N/2>(acc);
	};
	auto release=[&](int st){
		mbar_arrive_elect(cx.base+kOffBars+8*(kStages+st));
	};
	uint32_t a[16];
	auto step=[&](int st,bool rel,bool first){
		mbar_wait(cx.base+kOffBars+8*st,phase);
		fence_proxy_async_smem();
		load_decode(st,a);
		issue(st,a);
		wgmma_wait<0>();
		keep_regs<16>(a);
		if(rel)release(st);
	};
	auto advance=[&](){
		stage+=2;
		if(stage==kStages){
			stage=0;
			phase^=1;
		}
	};
	for(int s=0;s<stages-2;s+=2){
		step(stage,true,s==0);
		step(stage+1,true,false);
		advance();
	}
	step(stage,true,false);
	step(stage+1,false,false);
	keep_regs<N/2>(acc);
	advance();
	const Tile ti=tile_of(cx,seq);
	const uint32_t stg=cx.base+(kStages-1)*kStageBytes+kHotCodes+cx.cwarp*kUnitBytes;
	const uint32_t rel=cx.base+kOffBars+8*(2*kStages-1);
	if(gemm2){
		epilogue_staged<N/8,false,kScatter>(p,sm,cx,ti,acc,rv,stg,rel);
	}else{
		epilogue_staged<N/8,true,kScatter>(p,sm,cx,ti,acc,rv,stg,rel);
	}
}
template<bool kScatter>NM_DEVICE void consume(const DvkxParams&p,const Smem&sm,int lane,int cwarp){
	ConsumerCtx cx;
	cx.lane=lane;
	cx.cwarp=cwarp;
	cx.base=smem_u32(sm.ring);
	cx.code_off=cwarp*kUnitBytes+lane*16;
	cx.scale_off=cwarp*kUnitScaleBytes+(lane/4)*8;
	cx.boff0=(lane&7)*kBRowBytes+(((lane>>3)^(lane&7))<<4);
	cx.boff1=(lane&7)*kBRowBytes+(((4+(lane>>3))^(lane&7))<<4);
	int stage=0;
	uint32_t phase=0;
	for(int seq=0;;++seq){
		mbar_wait(smem_u32(&sm.bars[stage]),phase);
		const int t=sm.meta[stage];
		if(t<0)break;
		const Tile ti=tile_of(cx,seq);
		const int kind=ti.kind;
		const bool gemm2=ti.gemm2;
		int rv[kHotRows/32]={0,0,0,0};
#pragma unroll
		for(int k=0;k<kHotRows/32;++k){
			const int col=32*k+lane;
			rv[k]=ld_route_if(gemm2&&col<ti.n,p.routes+ti.first+col);
		}
		if(kind==kKindHot128){
			consume_hot<128,kScatter>(p,sm,cx,gemm2,stage,phase,rv,seq);
		}else if(kind==kKindHot64){
			consume_hot<64,kScatter>(p,sm,cx,gemm2,stage,phase,rv,seq);
		}else if(kind==kKindHot80){
			consume_hot<80,kScatter>(p,sm,cx,gemm2,stage,phase,rv,seq);
		}else if(kind==kKindHot96){
			consume_hot<96,kScatter>(p,sm,cx,gemm2,stage,phase,rv,seq);
		}else if(kind==kKindHot112){
			consume_hot<112,kScatter>(p,sm,cx,gemm2,stage,phase,rv,seq);
		}else if(kind==kKindHot48){
			consume_hot<48,kScatter>(p,sm,cx,gemm2,stage,phase,rv,seq);
		}else if(kind>=3){
			consume_cold_wg<kScatter>(p,sm,cx,kind,gemm2,phase,rv,seq);
		}else if(gemm2){
			switch(kind){
				case 1:
					consume_cold<1,false,kScatter>(p,sm,cx,stage,phase,rv,seq);
					break;
				case 2:
					consume_cold<2,false,kScatter>(p,sm,cx,stage,phase,rv,seq);
					break;
			}
		}else{
			switch(kind){
				case 1:
					consume_cold<1,true,kScatter>(p,sm,cx,stage,phase,rv,seq);
					break;
				case 2:
					consume_cold<2,true,kScatter>(p,sm,cx,stage,phase,rv,seq);
					break;
			}
		}
	}
}
template<bool kScatter,bool kPull>__global__ void __launch_bounds__(kBlockThreads,1)
		dvkx_kernel(const __grid_constant__ CUtensorMap tmap_x,const __grid_constant__ CUtensorMap tmap_h,const DvkxParams p){
	extern __shared__ __align__(1024)uint8_t smem_raw[];
	uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);
	const Smem sm(smem);
	const int tid=threadIdx.x;
	const int warp=tid/32,lane=tid%32;
	if(tid==0){
		for(int s=0;s<kStages;++s){
			mbar_init(smem_u32(&sm.bars[s]),1+kProducerThreads);
			mbar_init(smem_u32(&sm.bars[kStages+s]),kConsumerWarps);
			mbar_init(smem_u32(&sm.pbar[s]),1);
		}
		sm.scratch[1]=0;
		sm.misc[6]=0;
		fence_barrier_init();
		prefetch_tensormap(&tmap_h);
	}
	asm volatile("griddepcontrol.wait;":::"memory");
	asm volatile("griddepcontrol.launch_dependents;":::"memory");
	int claim0=0;
	if(tid==0)claim0=atomicAdd(p.counters+kCtrTile,1);
	build_entries(p,sm,smem,tid);
	const int num_entries=sm.misc[0];
	const int num_pull=sm.pinfo[0];
	const int m1=2*p.inter/kGroupRows,m2=p.hidden/kGroupRows;
	const int total_items=num_pull+(m1+m2)*num_entries;
	if(warp<kProducerThreads/32){
		reg_dealloc<kProducerRegs>();
		produce<kPull>(p,&tmap_h,sm,warp,lane,total_items,num_entries,m1,m2,claim0);
	}else{
		reg_alloc<kConsumerRegs>();
		consume<kScatter>(p,sm,lane,warp-kProducerThreads/32);
	}
}
constexpr int kMaxLocalExperts=32;
constexpr int kMaxRoutes=4096;
constexpr int kRouteChunks=kMaxRoutes/32;
constexpr int kDvkMaxEntries=kMaxLocalExperts+kMaxRoutes/8;
constexpr int kStreamMaxTokens=64;
constexpr int kUnitK=256;
constexpr int kStreamCPS=kUnitK/kChunkK;
constexpr int kCtrSplit=kCtrDone+kDvkMaxEntries;
constexpr int kDvkNumCounters=kCtrSplit+(kMaxLocalExperts+kStreamMaxTokens)*48;
constexpr int kPartialRow=1024;
constexpr int kSkCodeBytes=kStreamCPS*kGroupChunkBytes;
constexpr int kSkScaleBytes=kStreamCPS*kGroupChunkScaleBytes;
constexpr int kSkBBytes=kStreamCPS*kColdBChunkBytes;
constexpr int kSkStageBytes=kSkCodeBytes+kSkScaleBytes+kSkBBytes;
constexpr int kSkFixedBytes=8*kDvkMaxEntries+2*kMaxRoutes+4*(2*kMaxLocalExperts+8)+4*kConsumerWarps+8*4*kTableSlots+2*2*kTableSlots;
constexpr int kSkStages=std::min(16/kStreamCPS,(kSmemLimit-1024-kSkFixedBytes)/(kSkStageBytes+20));
constexpr int kSkSmemBytes=1024+kSkStages*(kSkStageBytes+20)+kSkFixedBytes;
static_assert(kSkSmemBytes<=kSmemLimit,"shared memory");
static_assert(kSkStages*kSkStageBytes>=2*kRouteChunks*kMaxLocalExperts+4*16*kMaxLocalExperts,"scratch");
struct DvkParams{
	const uint8_t*w13_codes;
	const uint8_t*w13_scales;
	const uint16_t*w13_gs;
	const uint8_t*w2_codes;
	const uint8_t*w2_scales;
	const uint16_t*w2_gs;
	const int32_t*topk_ids;
	const bf16_t*x;
	bf16_t*h;
	bf16_t*out;
	int32_t*counters;
	int32_t*activity;
	int num_tokens;
	int top_k;
	int num_experts;
	int hidden;
	int inter;
	int max_nb;
	float4*partials;
	uint32_t mul_codes;
	uint32_t sixteen;
	const int64_t*slot_ptrs;
	const uint16_t*slot_gs;
};
NM_DEVICE void mbar_arrive_after(uint32_t bar,uint32_t scratch,uint32_t dep){
	asm volatile("st.shared.b32 [%1], %2;\n\tmbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(bar),"r"(scratch),"r"(dep):"memory");
}
struct DvkSmem{
	uint8_t*b;
	uint8_t*codes;
	uint8_t*scales;
	uint64_t*bars;
	int*meta;
	uint2*entry;
	int16_t*routes;
	int*count;
	int*offset;
	int*misc;
	uint32_t*scratch;
	int*claim;
	int64_t*slot_ptrs;
	uint16_t*slot_gs;
	NM_DEVICE explicit DvkSmem(uint8_t*base){
		b=base;
		codes=b+kSkStages*kSkBBytes;
		scales=codes+kSkStages*kSkCodeBytes;
		bars=reinterpret_cast<uint64_t*>(scales+kSkStages*kSkScaleBytes);
		meta=reinterpret_cast<int*>(bars+2*kSkStages);
		entry=reinterpret_cast<uint2*>(meta+kSkStages);
		routes=reinterpret_cast<int16_t*>(entry+kDvkMaxEntries);
		count=reinterpret_cast<int*>(routes+kMaxRoutes);
		offset=count+kMaxLocalExperts;
		misc=offset+kMaxLocalExperts;
		scratch=reinterpret_cast<uint32_t*>(misc+8);
		claim=misc+2;
		slot_ptrs=reinterpret_cast<int64_t*>(scratch+kConsumerWarps);
		slot_gs=reinterpret_cast<uint16_t*>(slot_ptrs+4*kTableSlots);
	}
};
struct DvkTile{
	int gemm2,entry,mt,e,nb,n,first,h_row0,passes;
};
NM_DEVICE DvkTile make_tile(int gemm2,int entry,int mt,int passes,const uint2*s_entry){
	const uint2 en=s_entry[entry];
	return DvkTile{gemm2,entry,mt,int(en.x&63),int((en.x>>20)&7),int((en.x>>23)&63),int(en.y&0xFFFF),int(en.y>>16),passes};
}
struct Item{
	int gemm2,b,units,ctas,per;
	NM_DEVICE int start(int v)const{
		return int(uint32_t(units)*uint32_t(v)/uint32_t(ctas));
	}
	NM_DEVICE int owner(int u)const{
		return int((uint32_t(u+1)*uint32_t(ctas)-1u)/uint32_t(units));
	}
};
NM_DEVICE Item stream_item(const DvkParams&p,int t,int num_entries,int m1,int m2){
	const int units1=num_entries*m1*(p.hidden/kUnitK),ctas1=min(int(gridDim.x),units1);
	const bool g2=t>=ctas1;
	const int units=g2?num_entries*m2*(p.inter/kUnitK):units1;
	return Item{g2,g2?t-ctas1:t,units,g2?min(int(gridDim.x),units):ctas1,(g2?p.inter:p.hidden)/kUnitK};
}
template<bool kTable>NM_DEVICE void dvk_build_entries(const DvkParams&p,const DvkSmem&sm,uint8_t*smem,int tid){
	const int warp=tid/32,lane=tid%32;
	if constexpr(kTable){
		for(int i=tid;i<4*kTableSlots;i+=kBlockThreads)sm.slot_ptrs[i]=p.slot_ptrs[i];
		for(int i=tid;i<2*kTableSlots;i+=kBlockThreads)sm.slot_gs[i]=p.slot_gs[i];
	}
	uint16_t*s_cc=reinterpret_cast<uint16_t*>(smem);
	int*s_seg=reinterpret_cast<int*>(smem+2*kRouteChunks*kMaxLocalExperts);
	for(int i=tid;i<kRouteChunks*kMaxLocalExperts/2;i+=kBlockThreads)
		reinterpret_cast<uint32_t*>(s_cc)[i]=0;
	__syncthreads();
	const int num_routes=p.num_tokens*p.top_k;
	constexpr int kRouteIters=(kRouteChunks+kBlockWarps-1)/kBlockWarps;
	int packed[kRouteIters];
#pragma unroll
	for(int i=0;i<kRouteIters;++i){
		const int c=warp+kBlockWarps*i,r=32*c+lane;
		int e=(c<kRouteChunks&&r<num_routes)?p.topk_ids[r]:-1;
		e=(e>=0&&e<p.num_experts)?e:-1;
		const uint32_t peers=__match_any_sync(0xffffffffu,e);
		const int rank=__popc(peers&((1u<<lane)-1));
		if(e>=0&&rank==0)s_cc[c*kMaxLocalExperts+e]=uint16_t(__popc(peers));
		packed[i]=e<0?-1:(e|rank<<8);
	}
	__syncthreads();
	if(tid<16*kMaxLocalExperts){
		const int e=tid%kMaxLocalExperts,sg=tid/kMaxLocalExperts;
		int sum=0;
#pragma unroll
		for(int c=8*sg;c<8*sg+8;++c)sum+=s_cc[c*kMaxLocalExperts+e];
		s_seg[sg*kMaxLocalExperts+e]=sum;
	}
	__syncthreads();
	if(tid<16*kMaxLocalExperts){
		const int e=tid%kMaxLocalExperts,sg=tid/kMaxLocalExperts;
		int run=0;
		for(int k=0;k<sg;++k)run+=s_seg[k*kMaxLocalExperts+e];
#pragma unroll
		for(int c=8*sg;c<8*sg+8;++c){
			const int v=s_cc[c*kMaxLocalExperts+e];
			s_cc[c*kMaxLocalExperts+e]=uint16_t(run);
			run+=v;
		}
		if(sg==15)sm.count[e]=run;
	}
	__syncthreads();
	if(warp==0){
		const int count=lane<p.num_experts?sm.count[lane]:0;
		if(p.activity!=nullptr&&blockIdx.x==0&&count>0){
			p.activity[lane]+=1;
			p.activity[p.num_experts+lane]+=count;
		}
		int incl=count;
#pragma unroll
		for(int d=1;d<32;d*=2){
			const int v=__shfl_up_sync(0xffffffffu,incl,d);
			if(lane>=d)incl+=v;
		}
		const int offset=incl-count;
		sm.offset[lane]=offset;
		const int nbt=(count+7)/8;
		const int passes=(nbt+p.max_nb-1)/p.max_nb;
		int ebase=passes,hbase=nbt;
#pragma unroll
		for(int d=1;d<32;d*=2){
			const int ve=__shfl_up_sync(0xffffffffu,ebase,d),vh=__shfl_up_sync(0xffffffffu,hbase,d);
			if(lane>=d){
				ebase+=ve;
				hbase+=vh;
			}
		}
		ebase-=passes;
		hbase-=nbt;
		if(passes>0){
			const int base_nb=nbt/passes,extra=nbt-base_nb*passes;
			int first=0;
			for(int pp=0;pp<passes;++pp){
				const int nb=base_nb+(pp<extra?1:0);
				const int n=min(8*nb,count-first);
				sm.entry[ebase+pp]=make_uint2(uint32_t(lane|pp<<6|passes<<13|nb<<20|n<<23),uint32_t((offset+first)|(8*hbase+first)<<16));
				first+=8*nb;
			}
		}
		const int total=__reduce_add_sync(0xffffffffu,passes);
		if(lane==0)sm.misc[0]=total;
	}
	__syncthreads();
#pragma unroll
	for(int i=0;i<kRouteIters;++i)
		if(packed[i]>=0){
			const int c=warp+kBlockWarps*i,e=packed[i]&0xFF;
			sm.routes[sm.offset[e]+s_cc[c*kMaxLocalExperts+e]+(packed[i]>>8)]=int16_t(32*c+lane);
		}
	__syncthreads();
}
template<bool kTable>NM_DEVICE void dvk_produce(const DvkParams&p,const DvkSmem&sm,int pwarp,int lane,int total_tiles,int num_entries,int m1,int m2,int claim0){
	constexpr int S=kSkStages;
	const uint64_t pol_first=evict_first_policy();
	const uint64_t pol_normal=evict_normal_policy();
	const int row_q=lane&7,row_sub=lane>>3;
	const uint32_t dst_lane=pwarp*4*kBRowBytes+row_sub*kBRowBytes+((row_q^(4*(pwarp&1)+row_sub))<<4);
	const uint32_t bars=smem_u32(sm.bars);
	int stage=0;
	uint32_t phase=0;
	auto stream=[&](const DvkTile&ti,int s0,int s1,int t){
		const int K=ti.gemm2?p.inter:p.hidden;
		const char*rows[2];
		uint32_t bytes[2];
#pragma unroll
		for(int i=0;i<2;++i){
			const int j=4*(pwarp+4*i)+row_sub;
			const bool valid=ti.gemm2?j<8*ti.nb:j<ti.n;
			const int row=!valid?0:ti.gemm2?ti.h_row0+j:sm.routes[ti.first+j]/p.top_k;
			rows[i]=reinterpret_cast<const char*>(ti.gemm2?p.h:p.x)+int64_t(row)*(2*K)+row_q*16+s0*kStreamCPS*kBRowBytes;
			bytes[i]=valid?16u:0u;
		}
		const int groups=(2*ti.nb-pwarp+3)/4;
		const uint8_t*codes=nullptr;
		const uint8_t*scales=nullptr;
		int64_t chunk=0;
		uint64_t pol=0;
		if(pwarp==0){
			if constexpr(kTable){
				chunk=int64_t(ti.mt)*(K/kChunkK)+s0*kStreamCPS;
			}else{
				const int64_t unit=(ti.gemm2?int64_t(ti.e)*m2*(p.inter/kChunkK):int64_t(ti.e)*m1*(p.hidden/kChunkK))+int64_t(ti.mt)*(K/kChunkK)+s0*kStreamCPS;
				codes=(ti.gemm2?p.w2_codes:p.w13_codes)+unit*kGroupChunkBytes;
				scales=(ti.gemm2?p.w2_scales:p.w13_scales)+unit*kGroupChunkScaleBytes;
			}
			pol=ti.passes==1?pol_first:pol_normal;
		}
		auto weights=[&](){
			mbar_wait(bars+8*(S+stage),phase^1);
			if(pwarp==0&&lane==0){
				const uint32_t full=bars+8*stage;
				sm.meta[stage]=t;
				if constexpr(kTable){
					const int64_t*slot=sm.slot_ptrs+(ti.gemm2?2:0)*kTableSlots+ti.e;
					codes=reinterpret_cast<const uint8_t*>(slot[0])+chunk*kGroupChunkBytes;
					scales=reinterpret_cast<const uint8_t*>(slot[kTableSlots])+chunk*kGroupChunkScaleBytes;
				}
				mbar_expect_tx(full,kSkCodeBytes+kSkScaleBytes);
				bulk_load_once(smem_u32(sm.codes+stage*kSkCodeBytes),codes,kSkCodeBytes,full,pol);
				bulk_load_once(smem_u32(sm.scales+stage*kSkScaleBytes),scales,kSkScaleBytes,full,pol);
			}
			if constexpr(kTable){
				chunk+=kStreamCPS;
			}else{
				codes+=kSkCodeBytes;
				scales+=kSkScaleBytes;
			}
		};
		auto act=[&](int st){
			const uint32_t dst=smem_u32(sm.b+st*kSkBBytes)+dst_lane;
			if(groups>0){
#pragma unroll
				for(int c=0;c<kStreamCPS;++c)
					cp_async_16(dst+c*kColdBChunkBytes,rows[0]+c*kBRowBytes,bytes[0]);
				rows[0]+=kStreamCPS*kBRowBytes;
			}
			if(groups>1){
#pragma unroll
				for(int c=0;c<kStreamCPS;++c)
					cp_async_16(dst+16*kBRowBytes+c*kColdBChunkBytes,rows[1]+c*kBRowBytes,bytes[1]);
				rows[1]+=kStreamCPS*kBRowBytes;
			}
			cp_async_arrive_noinc(bars+8*st);
		};
		int s=s0;
		if(ti.gemm2){
			const int pre=min(S,s1-s0),st0=stage;
			for(int i=0;i<pre;++i){
				weights();
				if(++stage==S){
					stage=0;
					phase^=1;
				}
			}
			const int*flag=p.counters+kCtrDone+ti.entry;
			while(ld_acquire(flag)<m1*kConsumerWarps)__nanosleep(128);
			for(int i=0,st=st0;i<pre;++i,st=st+1==S?0:st+1)act(st);
			s+=pre;
		}
		for(;s<s1;++s){
			weights();
			act(stage);
			if(++stage==S){
				stage=0;
				phase^=1;
			}
		}
	};
	int next=claim0;
	for(int k=0;;++k){
		if(pwarp==0&&lane==0)sm.claim[k&1]=next;
		named_bar_sync(1,kProducerThreads);
		const int t=sm.claim[k&1];
		if(t>=total_tiles)break;
		if(pwarp==0&&lane==0)next=atomicAdd(p.counters+kCtrTile,1);
		const Item it=stream_item(p,t,num_entries,m1,m2);
		const int m=it.gemm2?m2:m1;
		for(int u=it.start(it.b),ue=it.start(it.b+1);u<ue;){
			const int tile=u/it.per,end=min(ue,(tile+1)*it.per);
			const DvkTile ti=make_tile(it.gemm2,tile/m,tile%m,(sm.entry[tile/m].x>>13)&0x7F,sm.entry);
			stream(ti,u-tile*it.per,end-tile*it.per,t);
			u=end;
		}
	}
	mbar_wait(bars+8*(S+stage),phase^1);
	if(pwarp==0&&lane==0){
		sm.meta[stage]=-1;
		mbar_arrive(bars+8*stage);
	}
	cp_async_arrive_noinc(bars+8*stage);
	if(pwarp==0){
		int last=0;
		if(lane==0){
			__threadfence();
			last=atomicAdd(p.counters+kCtrExit,1)==int(gridDim.x)-1;
		}
		if(__shfl_sync(0xffffffffu,last,0)){
			__threadfence();
			for(int i=lane;i<num_entries;i+=32)p.counters[kCtrDone+i]=0;
			if(lane==0){
				p.counters[kCtrTile]=0;
				p.counters[kCtrExit]=0;
			}
		}
	}
}
template<bool kGateUp,bool kTable>NM_DEVICE void dvk_consume_tile(const DvkParams&p,const DvkSmem&sm,const ConsumerCtx&cx,int u,const Item&it,int num_entries,int m1,int m2,int&stage,uint32_t&phase){
	constexpr int S=kSkStages;
	constexpr uint32_t kCodes=S*kSkBBytes,kScales=kCodes+S*kSkCodeBytes;
	constexpr uint32_t kBars=kScales+S*kSkScaleBytes;
	constexpr uint32_t kScratch=kBars+16*S+4*S+8*kDvkMaxEntries+2*kMaxRoutes+4*(2*kMaxLocalExperts+8);
	float acc[4];
#pragma unroll
	for(int i=0;i<4;++i)acc[i]=0.f;
	const int stages=min(it.start(it.b+1),(u/it.per+1)*it.per)-u;
	auto one=[&](int st){
		mbar_wait(cx.base+kBars+8*st,phase);
		const uint32_t dep=mma_stage<1,kStreamCPS>(acc,cx.base+st*kSkBBytes,cx.base+kCodes+st*kSkCodeBytes+cx.code_off,cx.base+kScales+st*kSkScaleBytes+cx.scale_off,cx.boff0,cx.boff1,p.sixteen,p.mul_codes);
		__syncwarp();
		if(cx.lane==0)mbar_arrive_after(cx.base+kBars+8*(S+st),cx.base+kScratch,dep);
	};
	for(int s=0;s<stages;++s){
		one(stage);
		if(++stage==S){
			stage=0;
			phase^=1;
		}
	}
	const int m=it.gemm2?m2:m1,tile=u/it.per,tf=it.owner(tile*it.per),tl=it.owner((tile+1)*it.per-1);
	const DvkTile ti=make_tile(it.gemm2,tile/m,tile%m,1,sm.entry);
	if(tf!=tl){
		const int ctid=cx.cwarp*32+cx.lane;
		float4*part=p.partials+it.gemm2*2*gridDim.x*kConsumerThreads+ctid;
		part[(2*it.b+(tile!=it.start(it.b)/it.per))*kConsumerThreads]=make_float4(acc[0],acc[1],acc[2],acc[3]);
		__threadfence();
		named_bar_sync(2,kConsumerThreads);
		if(ctid==0){
			int*ctr=p.counters+kCtrSplit+(it.gemm2?num_entries*m1:0)+tile;
			const bool last=atomicAdd(ctr,1)==tl-tf;
			if(last)*ctr=0;
			sm.misc[4]=last;
		}
		named_bar_sync(2,kConsumerThreads);
		if(!sm.misc[4])return;
		__threadfence();
#pragma unroll
		for(int i=0;i<4;++i)acc[i]=0.f;
		for(int b=tf;b<=tl;++b){
			const float4 v=__ldcg(&part[(2*b+(tile!=it.start(b)/it.per))*kConsumerThreads]);
			acc[0]+=v.x;
			acc[1]+=v.y;
			acc[2]+=v.z;
			acc[3]+=v.w;
		}
	}
	const int g=cx.lane/4,t2=2*(cx.lane%4);
	const uint16_t gs_bits=kTable?sm.slot_gs[(kGateUp?0:1)*kTableSlots+ti.e]:(kGateUp?p.w13_gs:p.w2_gs)[ti.e];
	const __nv_bfloat162 gs=__bfloat162bfloat162(__ushort_as_bfloat16(gs_bits));
	if(kGateUp){
		const int feat=ti.mt*(kGroupRows/2)+8*cx.cwarp+g;
		bf16_t*dst=p.h+int64_t(ti.h_row0+t2)*p.inter+feat;
		const __nv_bfloat162 lo=scale_pair(acc,gs),hi=scale_pair(acc+2,gs);
		const float x0=__bfloat162float(lo.x),x1=__bfloat162float(lo.y);
		dst[0]=silu_mul(x0,hi.x);
		dst[int64_t(1)*p.inter]=silu_mul(x1,hi.y);
		publish_gemm1<kScratch>(p,cx,ti.entry);
	}else{
		const int row=ti.mt*kGroupRows+kSlabRows*cx.cwarp+g;
		const __nv_bfloat162 lo=scale_pair(acc,gs),hi=scale_pair(acc+2,gs);
		if(t2<ti.n){
			bf16_t*dst=p.out+int64_t(sm.routes[ti.first+t2])*p.hidden+row;
			dst[0]=lo.x;
			dst[8]=hi.x;
		}
		if(t2+1<ti.n){
			bf16_t*dst=p.out+int64_t(sm.routes[ti.first+t2+1])*p.hidden+row;
			dst[0]=lo.y;
			dst[8]=hi.y;
		}
	}
}
template<bool kTable>NM_DEVICE void dvk_consume(const DvkParams&p,const DvkSmem&sm,int lane,int cwarp,int num_entries,int m1,int m2){
	ConsumerCtx cx;
	cx.lane=lane;
	cx.cwarp=cwarp;
	cx.base=smem_u32(sm.b);
	cx.code_off=cwarp*kUnitBytes+lane*16;
	cx.scale_off=cwarp*kUnitScaleBytes+(lane/4)*8;
	cx.boff0=(lane&7)*kBRowBytes+(((lane>>3)^(lane&7))<<4);
	cx.boff1=(lane&7)*kBRowBytes+(((4+(lane>>3))^(lane&7))<<4);
	int stage=0;
	uint32_t phase=0;
	for(;;){
		mbar_wait(smem_u32(&sm.bars[stage]),phase);
		const int t=sm.meta[stage];
		if(t<0)break;
		const Item it=stream_item(p,t,num_entries,m1,m2);
		for(int u=it.start(it.b),ue=it.start(it.b+1);u<ue;u=min(ue,(u/it.per+1)*it.per)){
			if(it.gemm2)
				dvk_consume_tile<false,kTable>(p,sm,cx,u,it,num_entries,m1,m2,stage,phase);
			else
				dvk_consume_tile<true,kTable>(p,sm,cx,u,it,num_entries,m1,m2,stage,phase);
		}
	}
}
template<bool kTable>__global__ void __launch_bounds__(kBlockThreads,1)dvk_sk_kernel(const DvkParams p){
	constexpr int S=kSkStages;
	extern __shared__ __align__(1024)uint8_t smem_raw[];
	uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);
	const DvkSmem sm(smem);
	const int tid=threadIdx.x;
	const int warp=tid/32,lane=tid%32;
	if(tid==0){
		for(int s=0;s<S;++s){
			mbar_init(smem_u32(&sm.bars[s]),1+kProducerThreads);
			mbar_init(smem_u32(&sm.bars[S+s]),kConsumerWarps);
		}
		sm.scratch[1]=0;
		fence_barrier_init();
	}
	PDLWaitPrimary<true>();
	PDLTriggerSecondary<true>();
	int claim0=0;
	if(tid==0)claim0=atomicAdd(p.counters+kCtrTile,1);
	dvk_build_entries<kTable>(p,sm,smem,tid);
	const int num_entries=sm.misc[0];
	const int m1=2*p.inter/kGroupRows,m2=p.hidden/kGroupRows;
	const int total_tiles=stream_item(p,0x7FFFFFFF,num_entries,m1,m2).ctas+min(int(gridDim.x),num_entries*m1*(p.hidden/kUnitK));
	if(warp<kProducerThreads/32){
		reg_dealloc<kProducerRegs>();
		dvk_produce<kTable>(p,sm,warp,lane,total_tiles,num_entries,m1,m2,claim0);
	}else{
		reg_alloc<kConsumerRegs>();
		dvk_consume<kTable>(p,sm,lane,warp-kProducerThreads/32,num_entries,m1,m2);
	}
}
}
namespace host::dvkx{
using namespace device::dvkx;
using nvfp4_moe_sm90::ptr;
using nvfp4_moe_sm90::TV;
template<typename T>const T*opt_ptr(TV t){
	return t.numel()>0?static_cast<const T*>(t.data_ptr()):nullptr;
}
template<typename Kernel,typename...Args>void launch(Kernel kernel,int smem,int64_t num_sms,DLDevice device,const Args&...args){
	RuntimeDeviceCheck(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
	LaunchKernel(dim3(num_sms),dim3(kBlockThreads),device,smem).enable_pdl(true)(kernel,args...);
}
inline void dvkx_moe(TV x,TV topk_ids,TV w13,TV w13_scale,TV w13_gs,TV w2,TV w2_scale,TV w2_gs,TV b_w13_codes,TV b_w13_scales,TV b_w13_gs,TV b_w2_codes,TV b_w2_scales,TV b_w2_gs,TV owner_tags,TV pull,TV out_peers,TV h,TV routes,TV counters,TV out,TV slot_ptrs,TV slot_gs,int64_t rows_per_peer,int64_t route_tag,int64_t num_sms){
	const int num_tokens=int(x.size(0)),hidden=int(x.size(1));
	const int num_own=int(w13.size(0)),num_borrowed=int(b_w13_codes.numel());
	const int num_experts=num_own+num_borrowed,inter=int(w13.size(1))/2;
	const int top_k=int(topk_ids.size(1)),num_routes=num_tokens*top_k;
	const bool scatter=out_peers.numel()>0,pulls=pull.numel()>0;
	const bool stream_k=num_tokens<=kStreamMaxTokens&&num_borrowed==0&&!scatter;
	RuntimeCheck(is_type<bf16_t>(x.dtype()),"dvkx: x must be bf16");
	RuntimeCheck(w13.size(2)*2==hidden&&w2.size(0)==num_own&&w2.size(1)==hidden&&w2.size(2)*2==inter&&w13_scale.size(0)==num_own&&w13_scale.size(1)==2*inter&&w13_scale.size(2)*16==hidden&&w2_scale.size(0)==num_own&&w2_scale.size(1)==hidden&&w2_scale.size(2)*16==inter,"dvkx: bad expert shapes");
	RuntimeCheck(w13.dtype().bits==8&&w13_scale.dtype().bits==8&&w13_gs.dtype().bits==16&&w2.dtype().bits==8&&w2_scale.dtype().bits==8&&w2_gs.dtype().bits==16&&w13.is_contiguous()&&w13_scale.is_contiguous()&&w2.is_contiguous()&&w2_scale.is_contiguous(),"dvkx: bad expert tensors");
	RuntimeCheck(num_own>=1&&num_own<=32&&num_borrowed<=kMaxBorrowed&&num_routes<=kMaxIdRoutes,"dvkx: 1..32 own experts, <= 8 borrowed slots, <= 32768 routes");
	RuntimeCheck(topk_ids.size(0)==num_tokens&&h.size(1)==inter&&h.size(0)>=num_routes+7*num_experts&&counters.numel()>=(stream_k?kDvkNumCounters:kNumCounters),"dvkx: bad topk_ids, h or counters");
	const bool table=slot_ptrs.numel()>0;
	auto common=[&](auto&p){
		p.w13_codes=ptr<uint8_t>(w13);
		p.w13_scales=ptr<uint8_t>(w13_scale);
		p.w13_gs=ptr<uint16_t>(w13_gs);
		p.w2_codes=ptr<uint8_t>(w2);
		p.w2_scales=ptr<uint8_t>(w2_scale);
		p.w2_gs=ptr<uint16_t>(w2_gs);
		p.topk_ids=ptr<int32_t>(topk_ids);
		p.x=ptr<bf16_t>(x);
		p.h=ptr<bf16_t>(h);
		p.counters=ptr<int32_t>(counters);
		p.activity=nullptr;
		p.num_tokens=num_tokens;
		p.top_k=top_k;
		p.num_experts=num_experts;
		p.hidden=hidden;
		p.inter=inter;
		p.mul_codes=0x1084u;
		p.sixteen=16u;
		p.slot_ptrs=table?ptr<int64_t>(slot_ptrs):nullptr;
		p.slot_gs=table?ptr<uint16_t>(slot_gs):nullptr;
	};
	if(stream_k){
		RuntimeCheck(hidden%kUnitK==0&&inter%kUnitK==0&&(2*inter)%kGroupRows==0&&hidden%kGroupRows==0&&num_routes+7*num_own<=kPartialRow&&h.size(0)*inter*2>=int64_t{kPartialRow}*inter*2+2*2*num_sms*kConsumerThreads*16&&int64_t{kMaxLocalExperts+kStreamMaxTokens}*(2*inter/kGroupRows)*(hidden/kUnitK)*num_sms<(int64_t{1}<<31)&&
										 (num_own+(num_routes+7)/8)*((2*inter+hidden)/kGroupRows)<=kDvkNumCounters-kCtrSplit,"dvkx: stream-K: dims must be multiples of 256, h or counters too small");
		DvkParams p;
		common(p);
		p.out=ptr<bf16_t>(out);
		p.max_nb=1;
		p.partials=reinterpret_cast<float4*>(p.h+int64_t(kPartialRow)*inter);
		launch(table?dvk_sk_kernel<true>:dvk_sk_kernel<false>,kSkSmemBytes,num_sms,x.device(),p);
		return;
	}
	RuntimeCheck(hidden%(2*kStages*kChunkK*kColdCPS)==0&&inter%(2*kStages*kChunkK*kColdCPS)==0,"dvkx: hidden and inter must be multiples of 2048");
	RuntimeCheck(b_w13_scales.numel()==num_borrowed&&b_w2_codes.numel()==num_borrowed&&b_w2_scales.numel()==num_borrowed&&b_w13_gs.numel()==num_borrowed&&b_w2_gs.numel()==num_borrowed&&(num_borrowed==0||(b_w13_codes.dtype().bits==64&&b_w13_gs.dtype().bits==16))&&(owner_tags.numel()==0||
										(owner_tags.numel()==num_borrowed&&is_type<int32_t>(owner_tags.dtype())))&&(!pulls||(pull.numel()==8*num_borrowed&&pull.dtype().bits==64&&pull.is_contiguous())),"dvkx: bad borrowed tables, owner_tags or pull");
	static_assert(kMaxExperts+kMaxIdRoutes/kHotRows<=kMaxEntries,"dvkx: entries");
	RuntimeCheck(routes.numel()>=(num_routes+7)/8*8&&(!scatter||(out_peers.numel()<=kMaxPeers&&rows_per_peer>=1&&rows_per_peer<(1<<24)&&int64_t(rows_per_peer)*out_peers.numel()>=num_routes)),"dvkx: bad routes or out_peers");
	RuntimeCheck(reinterpret_cast<uintptr_t>(topk_ids.data_ptr())%16==0&&reinterpret_cast<uintptr_t>(x.data_ptr())%16==0&&int64_t(num_tokens)*hidden*2<(int64_t{1}<<32)&&int64_t(h.size(0))*inter*2<(int64_t{1}<<32),"dvkx: misaligned or too large x, h or topk_ids");
	DvkxParams p;
	common(p);
	p.b_w13_codes=opt_ptr<uint64_t>(b_w13_codes);
	p.b_w13_scales=opt_ptr<uint64_t>(b_w13_scales);
	p.b_w13_gs=opt_ptr<uint16_t>(b_w13_gs);
	p.b_w2_codes=opt_ptr<uint64_t>(b_w2_codes);
	p.b_w2_scales=opt_ptr<uint64_t>(b_w2_scales);
	p.b_w2_gs=opt_ptr<uint16_t>(b_w2_gs);
	p.owner_tags=opt_ptr<int32_t>(owner_tags);
	p.pull=pulls?ptr<uint64_t>(pull):nullptr;
	p.pull_chunk=4<<20;
	const int64_t c13=int64_t(inter)*hidden,c2=c13/2,tb[4]={c13,c13/8,c2,c2/8};
	for(int t=0;t<4;++t)p.pull_n[t]=int((tb[t]+p.pull_chunk-1)/p.pull_chunk);
	RuntimeCheck((p.pull_n[0]+p.pull_n[1]+p.pull_n[2]+p.pull_n[3])*num_borrowed<=kMaxPullItems,"dvkx: <= 256 pull items");
	p.out_peers=scatter?ptr<uint64_t>(out_peers):nullptr;
	p.num_peers=scatter?int(out_peers.numel()):0;
	p.rows_per_peer=int(rows_per_peer);
	p.route_tag=int(route_tag);
	p.out=scatter?nullptr:ptr<bf16_t>(out);
	p.routes=ptr<int16_t>(routes);
	p.num_own=num_own;
	p.num_borrowed=num_borrowed;
	const CUtensorMap tmap_x{},tmap_h=nvfp4_moe_sm90::make_act_map(h.data_ptr(),h.size(0),inter,64);
	const auto kernel=scatter?(pulls?dvkx_kernel<true,true>:dvkx_kernel<true,false>)
											:pulls?dvkx_kernel<false,true>:dvkx_kernel<false,false>;
	launch(kernel,kSmemBytes,num_sms,x.device(),tmap_x,tmap_h,p);
}
}
namespace device::dvk{
constexpr int kMaxLocalExperts=32;
constexpr int kMaxRoutes=4096;
constexpr int kMaxRanks=32;
constexpr int kMaxExperts=kMaxRanks*kMaxLocalExperts;
constexpr int kPlanThreads=512;
constexpr int kPlanWarps=kPlanThreads/32;
constexpr int kRoutesPerThread=kMaxRoutes/kPlanThreads;
constexpr int kChunksPerWarp=kMaxRanks/kPlanWarps;
struct PlanParams{
	const int32_t*topk_ids;
	int32_t*state;
	const int64_t*tables;
	const uint16_t*gs;
	int32_t*slot_ids;
	int64_t*slot_ptrs;
	uint16_t*slot_gs;
	int num_routes,num_ranks,n_local,n_rep,rank,w_cost,pass_routes,max_moves;
};
__global__ void __launch_bounds__(kPlanThreads,1)plan_kernel(const PlanParams p){
	__shared__ int s_count[kMaxExperts];
	__shared__ uint32_t s_info[kMaxExperts];
	__shared__ int8_t s_slot[kMaxExperts];
	__shared__ uint16_t s_gs[2*kMaxLocalExperts+2*kMaxExperts];
	__shared__ int64_t s_tab[16];
	__shared__ int s_load[kMaxRanks],s_nslots[kMaxRanks],s_base[kMaxRanks];
	__shared__ uint32_t s_active[kMaxRanks],s_home[kMaxRanks],s_in[kMaxRanks];
	__shared__ int s_total;
	const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
	const int num_global=p.num_ranks*p.n_local;
	for(int e=tid;e<kMaxExperts;e+=kPlanThreads)s_count[e]=0;
	int hold[kChunksPerWarp],rslot[kChunksPerWarp];
#pragma unroll
	for(int c=0;c<kChunksPerWarp;++c){
		const int w=warp+c*kPlanWarps;
		const bool valid=w<p.num_ranks&&lane<p.n_local;
		hold[c]=valid?p.state[w*p.n_local+lane]:-1;
		rslot[c]=valid?p.state[num_global+w*p.n_local+lane]:0;
	}
	if(tid<16)s_tab[tid]=p.tables[tid];
	for(int i=tid;i<2*p.n_local;i+=kPlanThreads)s_gs[i]=p.gs[i];
	for(int i=tid;i<2*p.n_rep;i+=kPlanThreads)s_gs[2*kMaxLocalExperts+i]=p.gs[2*p.n_local+i];
	PDLWaitPrimary<true>();
	PDLTriggerSecondary<true>();
	int ids[kRoutesPerThread];
#pragma unroll
	for(int i=0;i<kRoutesPerThread;++i){
		const int r=tid+i*kPlanThreads;
		const uint32_t e=r<p.num_routes?static_cast<uint32_t>(p.topk_ids[r]):~0u;
		ids[i]=e<static_cast<uint32_t>(num_global)?static_cast<int>(e):-1;
	}
	__syncthreads();
#pragma unroll
	for(int i=0;i<kRoutesPerThread;++i)
		if(ids[i]>=0)atomicAdd(&s_count[ids[i]],1);
	__syncthreads();
#pragma unroll
	for(int c=0;c<kChunksPerWarp;++c){
		const int w=warp+c*kPlanWarps;
		if(w>=p.num_ranks)break;
		const int e=w*p.n_local+lane;
		const int count=lane<p.n_local?s_count[e]:0;
		const int cost=count>0?p.w_cost*((count+p.pass_routes-1)/p.pass_routes)+count:0;
		if(lane<p.n_local)s_info[e]=static_cast<uint32_t>(cost)<<5|(hold[c]>=0&&hold[c]<p.num_ranks?hold[c]:w);
		if(count>0)atomicAdd(p.state+2*num_global+e,1);
		const uint32_t active=__ballot_sync(~0u,count>0);
		const int load=__reduce_add_sync(~0u,cost);
		if(lane==0){
			s_load[w]=load;
			s_nslots[w]=__popc(active);
			s_active[w]=active;
		}
	}
	__syncthreads();
	if(warp==0){
		const bool is_rank=lane<p.num_ranks;
		int load=is_rank?s_load[lane]:0,nslots=is_rank?s_nslots[lane]:0;
		uint32_t home=is_rank?s_active[lane]:0u;
		uint32_t to_me=0;
		for(int m=0;m<p.max_moves;++m){
			const uint32_t top=__reduce_max_sync(~0u,is_rank?static_cast<uint32_t>(load)<<5|(31-lane):0u);
			const int r=31-static_cast<int>(top&31),load_r=static_cast<int>(top>>5);
			const uint32_t home_r=__shfl_sync(~0u,home,r);
			const uint32_t info=lane<p.n_local?s_info[r*p.n_local+lane]:0u;
			const int h=static_cast<int>(info&31),cost=static_cast<int>(info>>5);
			const int load_h=__shfl_sync(~0u,load,h),nslots_h=__shfl_sync(~0u,nslots,h);
			const bool cand=(home_r>>lane&1)&&h!=r&&nslots_h<kMaxLocalExperts&&load_h+cost<load_r;
			const uint32_t key=cand?static_cast<uint32_t>(max(load_r-cost,load_h+cost))<<5|lane:~0u;
			const uint32_t best=__reduce_min_sync(~0u,key);
			if(best==~0u)break;
			const int jb=static_cast<int>(best&31);
			const uint32_t info_b=__shfl_sync(~0u,info,jb);
			const int hb=static_cast<int>(info_b&31),cost_b=static_cast<int>(info_b>>5);
			if(lane==r){
				load-=cost_b;
				--nslots;
				home&=~(1u<<jb);
				if(hb==p.rank)to_me|=1u<<jb;
			}
			if(lane==hb){
				load+=cost_b;
				++nslots;
			}
		}
		const int own=__popc(__shfl_sync(~0u,home,p.rank));
		const int n_in=__popc(to_me);
		int incl=n_in;
#pragma unroll
		for(int d=1;d<32;d*=2){
			const int v=__shfl_up_sync(~0u,incl,d);
			if(lane>=d)incl+=v;
		}
		if(is_rank){
			s_home[lane]=home;
			s_in[lane]=to_me;
			s_base[lane]=lane==p.rank?0:own+incl-n_in;
		}
		if(lane==31)s_total=own+incl;
	}
	__syncthreads();
	const int total=s_total;
#pragma unroll
	for(int c=0;c<kChunksPerWarp;++c){
		const int w=warp+c*kPlanWarps;
		if(w>=p.num_ranks)break;
		const int e=w*p.n_local+lane;
		const uint32_t bit=1u<<lane;
		const bool own=w==p.rank;
		const uint32_t mine=own?s_home[w]:s_in[w];
		int slot=-1;
		if(mine&bit){
			slot=s_base[w]+__popc(mine&(bit-1));
			const int idx=own?lane:rslot[c];
			const int64_t*tab=s_tab+(own?0:8);
#pragma unroll
			for(int t=0;t<4;++t)
				p.slot_ptrs[t*kMaxLocalExperts+slot]=tab[t]+idx*tab[4+t];
			const uint16_t*gs=own?s_gs:s_gs+2*kMaxLocalExperts;
			const int row=own?p.n_local:p.n_rep;
			p.slot_gs[slot]=gs[idx];
			p.slot_gs[kMaxLocalExperts+slot]=gs[row+idx];
		}
		if(lane<p.n_local)s_slot[e]=static_cast<int8_t>(slot);
	}
	if(tid>=total&&tid<kMaxLocalExperts){
#pragma unroll
		for(int t=0;t<4;++t)p.slot_ptrs[t*kMaxLocalExperts+tid]=0;
		p.slot_gs[tid]=0;
		p.slot_gs[kMaxLocalExperts+tid]=0;
	}
	__syncthreads();
#pragma unroll
	for(int i=0;i<kRoutesPerThread;++i){
		const int r=tid+i*kPlanThreads;
		if(r<p.num_routes)p.slot_ids[r]=ids[i]>=0?s_slot[ids[i]]:-1;
	}
}
}
namespace host::dvk{
using nvfp4_moe_sm90::ptr,nvfp4_moe_sm90::TV;
inline void ep_replica_plan(TV topk_ids,TV state,TV tables,TV gs,TV plan,TV slot_ptrs,TV slot_gs,int64_t rank,int64_t n_local){
	using namespace device::dvk;
	const int num_routes=static_cast<int>(topk_ids.numel()),num_global=static_cast<int>(state.size(1));
	const int n_rep=static_cast<int>(gs.numel()/2-n_local);
	RuntimeCheck(n_local>=1&&n_local<=kMaxLocalExperts&&num_global%n_local==0&&num_global/n_local<=kMaxRanks&&rank>=0&&rank<num_global/n_local&&n_rep>=0&&n_rep<=kMaxExperts,"ep_replica_plan: up to 32 ranks of up to 32 experts");
	RuntimeCheck(num_routes<=kMaxRoutes,"ep_replica_plan: at most ",kMaxRoutes," routes");
	const PlanParams p{
			.topk_ids=ptr<int32_t>(topk_ids),.state=ptr<int32_t>(state),.tables=ptr<int64_t>(tables),.gs=ptr<uint16_t>(gs),.slot_ids=ptr<int32_t>(plan),.slot_ptrs=ptr<int64_t>(slot_ptrs),
			.slot_gs=ptr<uint16_t>(slot_gs),.num_routes=num_routes,.num_ranks=num_global/static_cast<int>(n_local),.n_local=static_cast<int>(n_local),.n_rep=n_rep,.rank=static_cast<int>(rank),.w_cost=64,.pass_routes=topk_ids.size(0)<=64?8:32,.max_moves=kMaxLocalExperts,
	};
	LaunchKernel(dim3(1),dim3(kPlanThreads),topk_ids.device()).enable_pdl(true)(plan_kernel,p);
}
}
}
