









namespace spx {

DEV unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

constexpr int WMAX = 8;
constexpr unsigned long long TIMEOUT_NS = 20000000000ull;

struct Peers {
  int* p[WMAX];
};

__global__ void signal_k(Peers peers, int n, int rank, const int* epoch, int value) {
  const int v = epoch ? *(volatile const int*)epoch : value;
  if ((int)threadIdx.x < n)
    asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(peers.p[threadIdx.x] + rank), "r"(v) : "memory");
}

__global__ void wait_k(const int* flags, int n, const int* epoch, int* err) {
  const int e = *(volatile const int*)epoch;
  if ((int)threadIdx.x >= n) return;
  const unsigned long long t0 = gtime();
  for (;;) {
    if (mf::ld_acquire_sys(flags + threadIdx.x) >= e) break;
    if (gtime() - t0 > TIMEOUT_NS || *(volatile int*)err) {
      atomicExch(err, 1);
      break;
    }
    __nanosleep(64);
  }
}

__global__ void bump_k(int* epoch) { *epoch += 1; }


__global__ void __launch_bounds__(128) scatter_k(const uint4* src, int r0, int n, const long long* off, long long rpo,
                                                 long long ld, __nv_bfloat16* base) {
  const int t = r0 + blockIdx.x;
  if (t >= n) return;
  const long long ow = t / rpo;
  uint4* dst = reinterpret_cast<uint4*>(base + __ldg(off + ow) + (t - ow * rpo) * ld);
  dst[threadIdx.x] = __ldcg(src + (size_t)t * 128 + threadIdx.x);
}

}

namespace {

spx::Peers peers_of(const std::vector<int64_t>& ptrs) {
  TORCH_CHECK(ptrs.size() <= (size_t)spx::WMAX, "spx: at most 8 peers");
  spx::Peers s{};
  for (size_t i = 0; i < ptrs.size(); ++i) s.p[i] = reinterpret_cast<int*>(ptrs[i]);
  return s;
}

template <typename F>
F driver_fn(const char* name) {
  void* p = nullptr;
  cudaDriverEntryPointQueryResult q;
  MF_CHECK(cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q));
  TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "spx: no driver entry ", name);
  return reinterpret_cast<F>(p);
}

}


void spx_signal(std::vector<int64_t> ptrs, int64_t rank, c10::optional<torch::Tensor> epoch, int64_t value) {
  const int* e = epoch.has_value() ? epoch->data_ptr<int>() : nullptr;
  mfh::launch(spx::signal_k, dim3(1), dim3(32), 0, false, peers_of(ptrs), (int)ptrs.size(), (int)rank, e, (int)value);
}

void spx_wait(torch::Tensor flags, int64_t n, torch::Tensor epoch, torch::Tensor err) {
  TORCH_CHECK(n >= 1 && n <= spx::WMAX && flags.numel() >= n, "spx_wait: flags");
  mfh::launch(spx::wait_k, dim3(1), dim3(32), 0, false, (const int*)flags.data_ptr<int>(), (int)n,
              (const int*)epoch.data_ptr<int>(), err.data_ptr<int>());
}

void spx_bump(torch::Tensor epoch) { mfh::launch(spx::bump_k, dim3(1), dim3(1), 0, false, epoch.data_ptr<int>()); }

void spx_wait_value(int64_t addr, int64_t value) {
  static auto fn = driver_fn<PFN_cuStreamWaitValue32_v11070>("cuStreamWaitValue32");
  const CUresult r = fn((CUstream)mfh::stream(), (CUdeviceptr)addr, (cuuint32_t)value, CU_STREAM_WAIT_VALUE_EQ);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuStreamWaitValue32: ", (int)r);
}

void spx_write_value(int64_t addr, int64_t value) {
  static auto fn = driver_fn<PFN_cuStreamWriteValue32_v11070>("cuStreamWriteValue32");
  const CUresult r = fn((CUstream)mfh::stream(), (CUdeviceptr)addr, (cuuint32_t)value, CU_STREAM_WRITE_VALUE_DEFAULT);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuStreamWriteValue32: ", (int)r);
}

void spx_copy2d(int64_t dst, int64_t dpitch, int64_t src, int64_t spitch, int64_t width, int64_t height) {
  MF_CHECK(cudaMemcpy2DAsync(reinterpret_cast<void*>(dst), dpitch, reinterpret_cast<const void*>(src), spitch, width,
                             height, cudaMemcpyDeviceToDevice, mfh::stream()));
}

void spx_scatter(torch::Tensor src, int64_t r0, int64_t n, torch::Tensor off, int64_t rpo, int64_t ld,
                 torch::Tensor base) {
  TORCH_CHECK(src.scalar_type() == at::kBFloat16 && src.is_contiguous() && src.size(1) == 1024, "spx_scatter: src");
  TORCH_CHECK(off.scalar_type() == at::kLong && rpo >= 1 && ld % 8 == 0, "spx_scatter: table");
  if (n <= r0) return;
  mfh::launch(spx::scatter_k, dim3((unsigned)(n - r0)), dim3(128), 0, false, (const uint4*)src.data_ptr(), (int)r0,
              (int)n, (const long long*)off.data_ptr<int64_t>(), (long long)rpo, (long long)ld,
              reinterpret_cast<__nv_bfloat16*>(base.data_ptr()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("signal", &spx_signal);
  m.def("wait", &spx_wait);
  m.def("bump", &spx_bump);
  m.def("wait_value", &spx_wait_value);
  m.def("write_value", &spx_write_value);
  m.def("copy2d", &spx_copy2d);
  m.def("scatter", &spx_scatter);
}
