// Experiment adapted from selected projection router; retain FP32 layer activations.
// Adapted scheduling/dataflow from SGLang PR47683, commit87eb1eb9756efdf0a03414b5764125adf736a0b9.
// Upstream license retained at library-review/sglang-tiny-pr47683/LICENSE.
// Standalone PyTorch launcher, PDLdisabled; onlylane0 writes each warp's shared partial.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
template<int MT>
__global__ __launch_bounds__(512,1) void kernel(const float* x,const float* w,float* out,int m){
 int lane=threadIdx.x,wl=lane%32,warp=lane/32,row=blockIdx.x*2;
 int mb=min(int(blockIdx.y)*MT,m-MT);
 float4 weights[2][4];float4 activations[MT][4];
 #pragma unroll
 for(int r=0;r<2;r++){
  #pragma unroll
  for(int u=0;u<4;u++)weights[r][u]=__ldg(reinterpret_cast<const float4*>(w+(row+r)*8192)+lane+u*512);
 }
 #pragma unroll
 for(int t=0;t<MT;t++){
  #pragma unroll
  for(int u=0;u<4;u++)activations[t][u]=__ldg(reinterpret_cast<const float4*>(x+(mb+t)*8192)+lane+u*512);
 }
 __shared__ float sums[16][MT*2];
 #pragma unroll
 for(int o=0;o<MT*2;o++){
  float acc=0;
  #pragma unroll
  for(int u=0;u<4;u++){
   float4 xv=activations[o/2][u];float4 wv=weights[o%2][u];
   acc=fmaf(xv.x,wv.x,acc);
   acc=fmaf(xv.y,wv.y,acc);
   acc=fmaf(xv.z,wv.z,acc);
   acc=fmaf(xv.w,wv.w,acc);
  }
  #pragma unroll
  for(int d=16;d;d/=2)acc+=__shfl_down_sync(0xffffffff,acc,d);
  if(wl==0)sums[warp][o]=acc;
 }
 __syncthreads();
 if(lane<MT*2){
  float acc=sums[0][lane];
  #pragma unroll
  for(int i=1;i<16;i++)acc+=sums[i][lane];
  out[(mb+lane/2)*256+row+lane%2]=acc;
 }
}
void run(at::Tensor x,at::Tensor w,at::Tensor out){
 TORCH_CHECK(x.size(1)==8192 && w.size(0)==256 && w.scalar_type()==at::kFloat && out.scalar_type()==at::kFloat);
 TORCH_CHECK((x.size(0)==1 || x.size(0)==8) && x.scalar_type()==at::kFloat && x.is_contiguous() && w.is_contiguous());
 auto st=c10::cuda::getCurrentCUDAStream();
 if(x.size(0)==1) kernel<1><<<128,512,0,st>>>(x.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),1);
 else kernel<2><<<dim3(128,4),512,0,st>>>(x.data_ptr<float>(),w.data_ptr<float>(),out.data_ptr<float>(),8);
 TORCH_CHECK(cudaGetLastError()==cudaSuccess);
}
