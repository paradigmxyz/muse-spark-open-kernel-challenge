// SPDX-License-Identifier: Apache-2.0
// Experimental stored-byte loader. No runtime integration or GPU proof.
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#define MUSE_NM_HD __host__ __device__ __forceinline__
#else
#define MUSE_NM_HD inline
#endif
namespace muse_native_marlin {
struct alignas(16) U32x4 { uint32_t x,y,z,w; };
static_assert(sizeof(U32x4)==16,"Marlin int4 is16B");
template<int N> MUSE_NM_HD constexpr uint64_t expert_bytes() {
  static_assert(N==4096||N==8192,"only W2/W13,H=I4096,group16");
  return uint64_t(N/128)*64*4608;
}
MUSE_NM_HD uint32_t read_u32(const uint8_t* p) {
#if defined(__CUDA_ARCH__)
  return *reinterpret_cast<const uint32_t*>(p);
#else
  return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
#endif
}
// Exact frozen BIT_POSITIONS, four5-bit shift positions per nibble lane.
MUSE_NM_HD constexpr uint32_t code_positions(int lane) {
  switch(lane) {
    case 0:return 6u|(7u<<5)|(8u<<10)|(15u<<15);
    case 1:return 22u|(23u<<5)|(24u<<10)|(31u<<15);
    case 2:return 28u|(29u<<5)|(30u<<10)|(5u<<15);
    case 3:return 12u|(13u<<5)|(14u<<10)|(21u<<15);
    case 4:return 2u|(3u<<5)|(4u<<10)|(11u<<15);
    case 5:return 18u|(19u<<5)|(20u<<10)|(27u<<15);
    case 6:return 0u|(1u<<5)|(26u<<10)|(9u<<15);
    default:return 16u|(17u<<5)|(10u<<10)|(25u<<15);
  }
}
MUSE_NM_HD uint32_t code_nibble(uint32_t packed,int lane) {
  const uint32_t p=code_positions(lane);
  return ((packed>>(p&31))&1)|(((packed>>((p>>5)&31))&1)<<1)
       |(((packed>>((p>>10)&31))&1)<<2)|(((packed>>((p>>15)&31))&1)<<3);
}
struct CodeAddress { uint64_t byte_offset; int gate_half; };
// Expert-relative Marlin uint32 word. W13 row+8 source is offset+128*4.
template<int N> MUSE_NM_HD CodeAddress code_address(uint32_t word,int expert) {
  static_assert(N==4096||N==8192,"unsupported projection");
  const uint32_t group=word/(2*N),rem=word%(2*N);
  const uint32_t row=(rem/128)*64+(rem%4)*16+rem/16%8;
  const uint32_t col=group*16+(rem%16/4)*2;
  const uint32_t within=N==8192?row%4096:row%128;
  const uint32_t ntile=N==8192?within/64:row/128;
  const uint32_t d1=N==8192?within%64/32:within/64;
  const uint32_t d2=N==8192?within%32/8:within%64/16;
  const uint32_t w=d1*512+d2*128+(within%8)*16+(col%8/2)*4+col%64/16;
  const uint64_t tile=(uint64_t(expert)*(N/128)+ntile)*64+col/64;
  return {tile*4608+w*4,int(row/4096)};
}
template<int N> MUSE_NM_HD uint32_t load_b_word(const uint8_t* native,int expert,uint32_t word) {
  const CodeAddress loc=code_address<N>(word,expert);
  const uint32_t a=read_u32(native+loc.byte_offset);
  const uint32_t b=N==8192?read_u32(native+loc.byte_offset+512):a;
  uint32_t result=0;
#if defined(__CUDACC__)
#pragma unroll
#endif
  for(int p=0;p<8;++p) {
    const int row8=p%4/2;
    const int lane=(N==8192?loc.gate_half*4:row8*4)+(p%2)*2+p/4;
    result|=code_nibble(N==8192&&row8?b:a,lane)<<(4*p);
  }
  return result;
}
// Original B int4 index BEFORE B_expert_off; caller passes expert separately.
template<int N> MUSE_NM_HD U32x4 load_b_vec(const uint8_t* native,int expert,uint32_t vec) {
  return {load_b_word<N>(native,expert,vec*4),load_b_word<N>(native,expert,vec*4+1),
          load_b_word<N>(native,expert,vec*4+2),load_b_word<N>(native,expert,vec*4+3)};
}
template<int N> MUSE_NM_HD uint64_t sf_address(uint32_t byte,int expert) {
  static_assert(N==4096||N==8192,"unsupported projection");
  const uint32_t group=byte/N,p=byte%N;
  const uint32_t t=p/4*4+p%2*2+p/2%2;
  const uint32_t row=t/64*64+(t%8)*8+t%64/8;
  const uint32_t within=N==8192?row%4096:row%128;
  const uint32_t ntile=N==8192?within/64:row/128;
  const uint32_t d1=N==8192?within%64/32:within/64;
  const uint32_t d2=N==8192?within%32/8:within%64/16;
  const uint32_t d3=N==8192?row/4096:within%16/8;
  const uint32_t offset=d1*256+d2*64+(within%8)*8+(group%4)*2+d3;
  const uint64_t tile=(uint64_t(expert)*(N/128)+ntile)*64+group/4;
  return tile*4608+4096+offset;
}
// All processed bytes preserved; no inverseSF/FP8/BF16/GS arithmetic.
template<int N> MUSE_NM_HD uint32_t load_sf_word(const uint8_t* native,int expert,uint32_t byte) {
  return uint32_t(native[sf_address<N>(byte,expert)])
    |(uint32_t(native[sf_address<N>(byte+1,expert)])<<8)
    |(uint32_t(native[sf_address<N>(byte+2,expert)])<<16)
    |(uint32_t(native[sf_address<N>(byte+3,expert)])<<24);
}
template<int N> MUSE_NM_HD U32x4 load_sf_vec(const uint8_t* native,int expert,uint32_t vec) {
  return {load_sf_word<N>(native,expert,vec*16),load_sf_word<N>(native,expert,vec*16+4),
          load_sf_word<N>(native,expert,vec*16+8),load_sf_word<N>(native,expert,vec*16+12)};
}
// Synchronous generic stores into ORIGINAL Marlin shared int4 slots.
// No cp.async group/commit/wait. Caller owns stage/barrier safety.
template<int N> MUSE_NM_HD void fetch_b_to_shared(void* aligned_dst,const uint8_t* native,
                                                int expert,uint32_t relative_vec,bool pred=true) {
  if(pred)*reinterpret_cast<U32x4*>(aligned_dst)=load_b_vec<N>(native,expert,relative_vec);
}
template<int N> MUSE_NM_HD void fetch_sf_to_shared(void* aligned_dst,const uint8_t* native,
                                                 int expert,uint32_t relative_vec,bool pred=true) {
  if(pred)*reinterpret_cast<U32x4*>(aligned_dst)=load_sf_vec<N>(native,expert,relative_vec);
}
} // namespace muse_native_marlin
#undef MUSE_NM_HD
