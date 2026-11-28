// DFlashLookup.propose's torch ops (srt/speculative/dflash_lookup.py) in one launch.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

namespace dfl {
constexpr int AGREE = 5, U = 8;

// One CTA per batch row b. q_out set: shadow mode (q and the copy out, rows stay).
__global__ void __launch_bounds__(1024) lookup_kernel(
    int* hist, int64_t* tokens, const int64_t* rows, const int64_t* curs, int64_t* q_out, int* copy_out, int64_t R,
    int W, int B, int n, bool rewrite) {
  __shared__ int s_top[4], s_diff;
  const int tid = threadIdx.x, T = blockDim.x;
  const int64_t b = blockIdx.x, row = rows[b] < 0 ? rows[b] + R : rows[b], c64 = curs[b];
  // torch's index range (negative: from the end); where torch raises, the row is skipped
  if (row < 0 || row >= R || c64 < n - 1 - W || c64 > W - B) return;
  int* h = hist + row * W;
  const int cur = (int)c64, lo = n - 1, nh = n - n / 2, last = (int)tokens[b * B];
  if (tid < B) h[cur + tid + (cur + tid < 0 ? W : 0)] = (int)tokens[b * B + tid];
  if (!tid) s_top[0] = s_top[1] = s_top[2] = s_top[3] = -1, s_diff = 0;
  __syncthreads();
  // Ends e in [n - 1, cur), most recent first, U loads in flight; f / g: this thread's first two full / half matches
  int f1 = -1, f2 = -1, g1 = -1, g2 = -1;
  for (int e = cur - 1 - tid; e >= lo && f2 < 0; e -= U * T) {
    int x[U];
#pragma unroll
    for (int k = 0; k < U; ++k) x[k] = e - k * T >= lo ? h[e - k * T] : ~last;
#pragma unroll
    for (int k = 0; k < U; ++k) {
      if (x[k] != last) continue;
      const int ek = e - k * T;
      int j = 1;
      while (j < n && h[ek - j] == h[cur - j]) ++j;
      if (j < nh) continue;
      if (g1 < 0) g1 = ek; else if (g2 < 0) g2 = ek;
      if (j < n) continue;
      if (f1 < 0) f1 = ek; else if (f2 < 0) f2 = ek;
    }
  }
  if (f1 >= 0) atomicMax(s_top, f1);
  if (g1 >= 0) atomicMax(s_top + 2, g1);
  __syncthreads();
  // The second largest is some thread's best below the largest
  f1 = f1 < s_top[0] ? f1 : f2, g1 = g1 < s_top[2] ? g1 : g2;
  if (f1 >= 0) atomicMax(s_top + 1, f1);
  if (g1 >= 0) atomicMax(s_top + 3, g1);
  __syncthreads();
  const bool whole = s_top[0] >= 0, m = tid < B - 1;
  const int q1 = s_top[whole ? 0 : 2], q2 = s_top[whole ? 1 : 3];
  // Continuations, unrolled with period cur - q: every read is in [0, cur]
  const int c1 = m ? h[q1 + 1 + tid % max(cur - q1, 1)] : 0, c2 = m ? h[q2 + 1 + tid % max(cur - q2, 1)] : 0;
  if (tid < AGREE && c1 != c2) s_diff = 1;
  __syncthreads();
  const bool use = q2 >= 0 ? !s_diff : whole;
  if (q_out) {
    if (m) copy_out[b * (B - 1) + tid] = c1;
    if (!tid) q_out[b] = use ? q1 : -1;
  } else if (rewrite && use && m) {
    tokens[b * B + 1 + tid] = c1, h[cur + 1 + tid] = c1;
  }
}
}  // namespace dfl

// hist int32 [R, W], tokens int64 [bs, B], rows / cur int64 [bs] (data_ptr<T> checks the types); shadow mode:
// out = q int64 [bs], -1 on entry, and copy int32 [bs, B - 1].
void lookup(int64_t threads, torch::Tensor hist, torch::Tensor tokens, torch::Tensor rows, torch::Tensor cur,
            int64_t n, bool rewrite, std::vector<torch::Tensor> out) {
  const int64_t bs = tokens.size(0), B = tokens.size(1), R = hist.size(0), W = hist.size(1);
  const auto ok = [&](const torch::Tensor& t, int64_t numel) {
    return t.device() == hist.device() && t.is_contiguous() && t.numel() == numel;
  };
  const bool shadow = out.size() == 2 && ok(out[0], bs) && ok(out[1], bs * (B - 1));
  const bool args = hist.is_cuda() && ok(hist, R * W) && ok(tokens, bs * B) && ok(rows, bs) && ok(cur, bs);
  TORCH_CHECK(args && (shadow || out.empty()) && n >= 1 && n <= W && W < (1 << 30) && B >= 1 && B <= threads,
              "bad dflash lookup arguments");
  if (!bs) return;
  dfl::lookup_kernel<<<bs, threads, 0, (cudaStream_t)at::cuda::getCurrentCUDAStream()>>>(
      hist.data_ptr<int>(), tokens.data_ptr<int64_t>(), rows.data_ptr<int64_t>(), cur.data_ptr<int64_t>(),
      shadow ? out[0].data_ptr<int64_t>() : nullptr, shadow ? out[1].data_ptr<int>() : nullptr, R, (int)W, (int)B,
      (int)n, rewrite);
  C10_CUDA_CHECK(cudaGetLastError());
}
