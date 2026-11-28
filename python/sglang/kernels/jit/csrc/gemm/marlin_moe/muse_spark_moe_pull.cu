// --moe-expert-replica-pull: a forward's own copies on top of its replica table, pulled from peer-mapped homes.
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>

namespace okcp {
// muse_spark_moe_native.cu's table: copy slot NLOCAL + i reads pool row rt[RT_POOL + i]
constexpr int NLOCAL = 32, MAXS = 64, NBIN = 256, KMAX = 64, CMAX = 8, RT_ITEM = 8, RT_EXP = RT_ITEM + NBIN;
constexpr int RT_NC = RT_EXP + KMAX, RT_RANK = RT_NC + KMAX, RT_SLOT = RT_RANK + KMAX * CMAX;
constexpr int RT_POOL = RT_SLOT + KMAX * CMAX, RT_INTS = RT_POOL + MAXS - NLOCAL, NHEAD = 8;

// Per matrix (w13, w2): each rank's weights and global scales, pool, expert / pool row bytes, slot scales out; pull
// cost and least gain in pairs, first pull row.
struct PullArgs {
  long long p[2][2][8], pool[2], bytes[2], stride[2], gs[2];
  int me, nr, slots, cost, margin, rows;
};

// Expert i's entry and (below K) item i in range: the placement reads nothing else
__host__ __device__ inline bool entry_ok(const int* rt, int i, int me, int nr) {
  const int K = rt[0], it = rt[RT_ITEM + i], e = rt[RT_EXP + i % KMAX], nc = rt[RT_NC + i % KMAX];
  bool ok = K >= 0 && K <= KMAX && rt[1] == NLOCAL && rt[2] == me && rt[3] == nr && rt[5] == nr * NLOCAL &&
            (it == -1 || (i < nr * NLOCAL && it >= 0 && it < K && rt[RT_EXP + it] == i));
  if (i < K) ok &= e >= 0 && e < nr * NLOCAL && rt[RT_ITEM + e] == i && nc >= 1 && nc <= CMAX;
  for (int c = 0; ok && i < K && c < nc; ++c) {
    const int r = rt[RT_RANK + i * CMAX + c], s = rt[RT_SLOT + i * CMAX + c];
    ok = r >= 0 && r < nr && (c ? s >= NLOCAL && s < MAXS : r == e / NLOCAL && s == e % NLOCAL);
  }
  return ok;
}

// expert_replicas.split_reference of rt's items: rank loads (from base: every active expert at home) and cuts
__host__ __device__ inline void split_eval(const int* rt, const int* tot, const int* base, int* load, int* cut) {
  const int K = rt[0], alpha = rt[4];
  unsigned long long done = 0;
  for (int r = 0; r < rt[3]; ++r) load[r] = base[r];
  for (int j = 0; j < K; ++j)
    if (const int n = tot[rt[RT_EXP + j]]) load[rt[RT_EXP + j] / NLOCAL] -= n + alpha;
  for (int t = 0; t < K; ++t) {
    int j = -1, n = -1;
    for (int i = 0; i < K; ++i) {  // most pairs first, ties to the lower item
      const int v = tot[rt[RT_EXP + i]];
      if (!(done >> i & 1) && v > n) j = i, n = v;
    }
    done |= 1ull << j;
    const int nc = rt[RT_NC + j], *rk = rt + RT_RANK + j * CMAX;
    int idx[CMAX], L[CMAX], sum, m = 1;
    for (int i = 0; i < nc; ++i) {
      int k = i;
      for (; k > 0 && L[k - 1] > load[rk[i]]; --k) L[k] = L[k - 1], idx[k] = idx[k - 1];
      L[k] = load[rk[i]], idx[k] = i;
      if (cut) cut[j * CMAX + i] = 0;
    }
    if (!n) continue;
    sum = L[0];
    for (int c = 2; c <= nc && (sum + L[c - 1] + n + c * alpha) / c - alpha - L[c - 1] >= 1; ++c)
      sum += L[c - 1], m = c;
    const int S = sum + n + m * alpha, W = S / m, rem = S - W * m;
    for (int i = 0; i < m; ++i) {
      if (cut) cut[j * CMAX + idx[i]] = W - alpha - L[i] + (i < rem);
      load[rk[idx[i]]] = W + (i < rem);
    }
  }
}

// Copies of the busiest rank's top 4 shares to the least loaded free rank while max(load + cost per pull) drops by
// margin (reference: kernels/pull_lane); rank r's k-th is slot NLOCAL + used[r] + k, this rank's on pool row rows + k.
__host__ __device__ inline void place_greedy(int* rt, const int* tot, const int* base, const int* used,
                                             const PullArgs& pa, int* cut) {
  int pulls[8] = {}, load[8], eff[8];
  for (bool ok = true; ok;) {
    split_eval(rt, tot, base, load, cut);
    int b = 0, ce[4] = {}, cs[4] = {};
    for (int r = 0; r < pa.nr; ++r)
      if ((eff[r] = load[r] + pa.cost * pulls[r]) > eff[b]) b = r;
    auto offer = [&](int e, int s) {  // top 4 shares, ties to the lower expert
      int k = 4;
      for (; k > 0 && (s > cs[k - 1] || (s == cs[k - 1] && e < ce[k - 1])); --k)
        if (k < 4) cs[k] = cs[k - 1], ce[k] = ce[k - 1];
      if (k < 4) cs[k] = s, ce[k] = e;
    };
    for (int e = b * NLOCAL; e < (b + 1) * NLOCAL; ++e)
      if (rt[RT_ITEM + e] < 0 && tot[e] > 0) offer(e, tot[e]);
    for (int j = 0; j < rt[0]; ++j)
      for (int i = 0; i < rt[RT_NC + j]; ++i)
        if (rt[RT_RANK + j * CMAX + i] == b && cut[j * CMAX + i] > 0) offer(rt[RT_EXP + j], cut[j * CMAX + i]);
    ok = false;
    for (int q = 0; q < 4 && cs[q] && !ok; ++q) {
      const int e = ce[q], K = rt[0];
      int j = rt[RT_ITEM + e], nc = j < 0 ? 1 : rt[RT_NC + j], t = -1, top = 0;
      if (nc >= CMAX || (j < 0 && K >= KMAX)) continue;
      for (int r = 0; r < pa.nr; ++r) {  // least loaded rank with a free slot and no copy
        bool have = r == e / NLOCAL;
        for (int i = 1; i < nc; ++i) have |= rt[RT_RANK + j * CMAX + i] == r;
        if (!have && pulls[r] < pa.slots && used[r] + pulls[r] < MAXS - NLOCAL && (t < 0 || eff[r] < eff[t])) t = r;
      }
      if (t < 0) continue;
      const bool fresh = j < 0;
      if (fresh) j = K, rt[0] = K + 1, rt[RT_ITEM + e] = j, rt[RT_EXP + j] = e;
      if (fresh) rt[RT_RANK + j * CMAX] = e / NLOCAL, rt[RT_SLOT + j * CMAX] = e % NLOCAL;
      int* cp = rt + RT_RANK + j * CMAX + nc;  // the copy's RT_RANK entry; its RT_SLOT one is KMAX * CMAX on
      cp[0] = t, cp[KMAX * CMAX] = NLOCAL + used[t] + pulls[t]++, rt[RT_NC + j] = nc + 1;
      split_eval(rt, tot, base, load, nullptr);
      for (int r = 0; r < pa.nr; ++r) top = top > load[r] + pa.cost * pulls[r] ? top : load[r] + pa.cost * pulls[r];
      if ((ok = top + pa.margin <= eff[b])) break;
      --pulls[t], cp[0] = cp[KMAX * CMAX] = 0, rt[RT_NC + j] = fresh ? 0 : nc;
      if (fresh) rt[0] = K, rt[RT_ITEM + e] = -1, rt[RT_EXP + j] = rt[RT_RANK + j * CMAX] = rt[RT_SLOT + j * CMAX] = 0;
    }
  }
  for (int k = 0; k < pa.slots && used[pa.me] + k < MAXS - NLOCAL; ++k) rt[RT_POOL + used[pa.me] + k] = pa.rows + k;
}

// One CTA: rt = base (as is if out of range) plus this forward's copies; slot scales: the layer's
__global__ void __launch_bounds__(1024) place_kernel(const int* ids, int P, const int* base_rt, int* rt,
                                                     const PullArgs pa) {
  __shared__ int s_rt[RT_INTS], s_tot[NBIN], s_base[8], s_used[8], s_cut[KMAX * CMAX], s_bad;
  const int tid = threadIdx.x;
  for (int i = tid; i < RT_INTS; i += 1024) s_rt[i] = base_rt[i];
  if (tid < NBIN) s_tot[tid] = 0;
  if (tid < 8) s_base[tid] = s_used[tid] = 0;
  if (tid == 0) s_bad = 0;
  __syncthreads();
  for (int i = tid; i < P; i += 8192) {  // 8 loads in flight
    int x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = i + k * 1024 < P ? ids[i + k * 1024] : -1;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (x[k] >= 0 && x[k] < pa.nr * NLOCAL) atomicAdd(s_tot + x[k], 1);
  }
  if (tid < NBIN && !entry_ok(s_rt, tid, pa.me, pa.nr)) s_bad = 1;
  __syncthreads();
  if (!s_bad && tid < s_rt[0])
    for (int i = 1; i < s_rt[RT_NC + tid]; ++i)
      atomicMax(s_used + s_rt[RT_RANK + tid * CMAX + i], s_rt[RT_SLOT + tid * CMAX + i] - NLOCAL + 1);
  if (tid < pa.nr * NLOCAL && s_tot[tid]) atomicAdd(s_base + tid / NLOCAL, s_tot[tid] + s_rt[4]);
  __syncthreads();
  if (tid == 0 && !s_bad) place_greedy(s_rt, s_tot, s_base, s_used, pa, s_cut);
  if (tid < 2 * MAXS)
    ((uint16_t*)pa.gs[tid / MAXS])[tid % MAXS] = ((const uint16_t*)pa.p[tid / MAXS][1][pa.me])[tid % MAXS];
  __syncthreads();
  for (int i = tid; i < RT_INTS; i += 1024) rt[i] = s_rt[i];
}

// blockIdx.y = k: the copy on pool row rows + k and its slot scales, from its home
__global__ void __launch_bounds__(512) pull_kernel(const int* rt, const PullArgs pa) {
  const int row = pa.rows + blockIdx.y, tid = threadIdx.x;
  int e = -1, s = 0;
  for (int j = 0; j < rt[0] && j < KMAX; ++j)
    for (int i = 1; i < rt[RT_NC + j] && i < CMAX; ++i) {
      const int x = rt[RT_SLOT + j * CMAX + i] - NLOCAL;
      if (rt[RT_RANK + j * CMAX + i] == pa.me && x >= 0 && x < MAXS - NLOCAL && rt[RT_POOL + x] == row)
        e = rt[RT_EXP + j], s = NLOCAL + x;
    }
  const int h = e / NLOCAL, l = e % NLOCAL;
  if (e < 0 || h >= pa.nr || h == pa.me) return;
  for (int w = 0; w < 2; ++w) {
    if (blockIdx.x == 0 && tid == 0) ((uint16_t*)pa.gs[w])[s] = ((const uint16_t*)pa.p[w][1][h])[l];
    // 4 warp-contiguous loads in flight per thread (expert bytes are multiples of 32 KB)
    const uint4* src = (const uint4*)(pa.p[w][0][h] + l * pa.bytes[w]);
    uint4* dst = (uint4*)(pa.pool[w] + row * pa.stride[w]);
    for (long long i = blockIdx.x * 2048ll + tid; i < pa.bytes[w] / 16; i += gridDim.x * 2048ll) {
      const uint4 a = src[i], b = src[i + 512], c = src[i + 1024], d = src[i + 1536];
      dst[i] = a, dst[i + 512] = b, dst[i + 1024] = c, dst[i + 1536] = d;
    }
  }
}
}  // namespace okcp

// Before moe_forward, on its stream. cfg: me, ranks, slots, cost, margin, rows, expert bytes (w13, w2), PullArgs.p.
void moe_pull(torch::Tensor ids, torch::Tensor base, torch::Tensor rt, torch::Tensor gs, torch::Tensor p13,
              torch::Tensor p2, std::vector<int64_t> cfg) {
  using namespace okcp;
  const int64_t P = ids.numel();
  TORCH_CHECK(cfg.size() == NHEAD + 32 && ids.is_contiguous() && P > 0 && P < (1 << 30) && base.numel() == RT_INTS &&
                  rt.numel() == RT_INTS && gs.numel() == 2 * MAXS && p13.scalar_type() == at::kByte &&
                  p2.scalar_type() == at::kByte && p13.is_contiguous() && p2.is_contiguous() &&
                  p13.size(0) == p2.size(0), "bad expert pull tensors");
  PullArgs pa = {{}, {(long long)p13.data_ptr(), (long long)p2.data_ptr()}, {cfg[6], cfg[7]}, {p13.size(1), p2.size(1)},
                 {(long long)gs.data_ptr(), (long long)gs.data_ptr() + 2 * MAXS}, (int)cfg[0], (int)cfg[1],
                 (int)cfg[2], (int)cfg[3], (int)cfg[4], (int)cfg[5]};
  TORCH_CHECK(pa.nr >= 1 && pa.nr <= 8 && pa.me >= 0 && pa.me < pa.nr && pa.slots >= 1 && pa.slots <= 4 &&
                  pa.rows >= 0 && pa.rows + pa.slots <= p13.size(0), "bad expert pull config");
  for (int i = 0; i < 32; ++i) {
    TORCH_CHECK(i % 8 >= pa.nr || cfg[NHEAD + i], "bad expert pull peers");
    pa.p[i / 16][i / 8 % 2][i % 8] = cfg[NHEAD + i];
  }
  for (int w = 0; w < 2; ++w)
    TORCH_CHECK(pa.bytes[w] > 0 && pa.bytes[w] % 32768 == 0 && pa.bytes[w] <= pa.stride[w], "bad expert pull bytes");
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  place_kernel<<<1, 1024, 0, st>>>(ids.data_ptr<int>(), (int)P, base.data_ptr<int>(), rt.data_ptr<int>(), pa);
  pull_kernel<<<dim3(32, (unsigned)pa.slots), 512, 0, st>>>(rt.data_ptr<int>(), pa);
  C10_CUDA_CHECK(cudaGetLastError());
}
