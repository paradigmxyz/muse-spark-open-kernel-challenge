



namespace ar2 {
constexpr int H = 4096, WMAX = 8;


DEV int4 ld_poll(const void* p) {
  int4 v;
  asm volatile("ld.relaxed.sys.global.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

DEV bool arrived(int4 v) {
  const uint32_t w[4] = {(uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if ((w[i] & 0xffffu) == 0 || (w[i] >> 16) == 0) return false;
  return true;
}

__global__ void __launch_bounds__(256) sum_kernel(uint8_t* plane, int* ph, int* cnt, int W, int M, uint32_t half,
                                                  __nv_bfloat16* out) {
  mf::pdl_wait();
  const int p = *ph & 1;
  uint8_t* base = plane + (size_t)p * half;
  const int nvec = M * (H / 8);
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nvec; v += gridDim.x * blockDim.x) {
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int4 xs[WMAX];
#pragma unroll
    for (int r = 0; r < WMAX; ++r)
      if (r < W) xs[r] = ld_poll(base + ((size_t)r * M * H + (size_t)v * 8) * 2);
#pragma unroll
    for (int r = 0; r < WMAX; ++r) {
      if (r >= W) break;
      int4* src = reinterpret_cast<int4*>(base + ((size_t)r * M * H + (size_t)v * 8) * 2);
      int4 x = xs[r];
      while (!arrived(x)) x = ld_poll(src);
      const uint32_t w[4] = {(uint32_t)x.x, (uint32_t)x.y, (uint32_t)x.z, (uint32_t)x.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(mf::asb(w[i]));
        acc[2 * i] += f.x;
        acc[2 * i + 1] += f.y;
      }
      *src = make_int4(0, 0, 0, 0);
    }
    uint4 o;
    o.x = mf::pack_bf16(acc[0], acc[1]);
    o.y = mf::pack_bf16(acc[2], acc[3]);
    o.z = mf::pack_bf16(acc[4], acc[5]);
    o.w = mf::pack_bf16(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(out + (size_t)v * 8) = o;
  }
  mf::pdl_trigger();
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(cnt, 1) == (int)gridDim.x - 1) {
      *cnt = 0;
      *ph = p ^ 1;
      __threadfence();
    }
  }
}
}

void ar2_sum(torch::Tensor plane, torch::Tensor ph, torch::Tensor cnt, int64_t W, int64_t M, int64_t half,
             torch::Tensor out) {
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() >= M * ar2::H, "ar2: out");
  TORCH_CHECK((uint64_t)2 * half <= (uint64_t)plane.numel() && (uint64_t)W * M * ar2::H * 2 <= (uint64_t)half,
              "ar2: plane too small");
  TORCH_CHECK(W >= 1 && W <= ar2::WMAX, "ar2: world size");
  if (M == 0) return;
  const int nvec = (int)(M * (ar2::H / 8));
  const int blocks = std::max(1, std::min(132, (nvec + 255) / 256));
  mfh::launch(ar2::sum_kernel, dim3(blocks), dim3(256), 0, true, plane.data_ptr<uint8_t>(), ph.data_ptr<int>(),
              cnt.data_ptr<int>(), (int)W, (int)M, (uint32_t)half, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("ar2_sum", &ar2_sum); }
