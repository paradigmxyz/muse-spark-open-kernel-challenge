"""Expert stealing across the TP ranks for the W4A16 MoE prefill path (SGLANG_MUSE_SPARK_W4A16_MOE_STEAL=0 turns it off).

Placement stays stock: rank r holds experts 32 r .. 32 r + 31 and keeps its whole bank. Per MoE layer call with
the prefill path's M (MIN_T <= M <= CHUNK), every rank computes the same plan from the router ids it already has (every rank
routes every token): up to K steps, each moves one expert of the busiest rank (the owner) to a lightly loaded rank
(the thief, at most S per thief). The thief pulls that expert's bank from the owner, runs the unchanged prefill kernels on its routes, pushes
the y rows and their route map into the owner's landing zone and posts a flag. The owner computes the rest, waits for
its flags with a time limit and then runs its unchanged combine over its own rows and the landed ones. A late flag or
another plan digest makes the owner compute the stolen experts itself (fallback); it never raises.

Order: every step below runs on the current stream, the stream the layer's all-reduce runs on. The thief's push and
post are therefore ordered before its all-reduce of the same layer, and no thief can write the landing zone of layer
n + 1 before the owner has read layer n's rows (the owner reads them before its all-reduce of layer n, which the
thief has to complete before it gets to layer n + 1). run() asserts it stayed on one stream.

attach(model) after the load keeps the model; boot() runs at the first MoE call that could steal (the banks are built by
then; every TP rank gets there in the same call, eagerly: BCG warms each bucket up before it captures): each rank
exports its banks, landing zone, route-map zone and flags as CUDA IPC handles, the TP ranks exchange them on the TP
CPU group and open each other's; any failure on any rank leaves stealing off on all of them.
"""
import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_w4a16_moe_prefill as moe_prefill

logger = logging.getLogger(__name__)

ON = envs.SGLANG_MUSE_SPARK_W4A16_MOE_STEAL.get()
LROWS = 32768  # landing zone rows (25 % of a 16K chunk's routes)
K = 8  # steps per layer
S = 2  # stolen experts per thief (its steal bank's slots)
PUSH_Q10 = 170  # row push per route, 1/1024 route (369 GB/s)
PULL = 556  # 27.5 MB bank pull in routes (369 GB/s)
LIMIT_NS = 20000 * 1000  # owner's wait before it falls back
SPINS = 1 << 40
_ROWB = 8192  # bytes of one y row (4096 bf16)
_NR, _PER = 8, 32

_DECL = r"""
#include <torch/extension.h>
#include <vector>
std::vector<int64_t> steal_export(torch::Tensor t);
int64_t steal_open(std::vector<int64_t> meta);
void steal_count(torch::Tensor ids, torch::Tensor cnt);
void steal_plan(torch::Tensor cnt, int64_t rank, int64_t K, int64_t push_q10, int64_t pull, int64_t land_rows,
    torch::Tensor plan, torch::Tensor lut, torch::Tensor st);
void steal_map(torch::Tensor ids, torch::Tensor lut, torch::Tensor a, torch::Tensor b);
void steal_fill(torch::Tensor lt, torch::Tensor plan, torch::Tensor b12, torch::Tensor b13, torch::Tensor g1, torch::Tensor g2);
void steal_push(torch::Tensor tab, torch::Tensor plan, torch::Tensor cnt, torch::Tensor img, torch::Tensor inv, int64_t zs);
void steal_post(torch::Tensor tab, torch::Tensor st, torch::Tensor plan);
void steal_wait(torch::Tensor flags, torch::Tensor st, torch::Tensor plan, int64_t limit_ns, int64_t spins, torch::Tensor lut_fb);
void steal_join(torch::Tensor plan, torch::Tensor st, torch::Tensor zone, int64_t zs, torch::Tensor inv,
    torch::Tensor inv_fb, int64_t r1, int64_t r2);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <cstring>
#include <vector>

#define ROWB 8192
static_assert(sizeof(cudaIpcMemHandle_t) == 64, "IPC handle size");
static inline cudaStream_t cur() { return at::cuda::getCurrentCUDAStream(); }
static inline int grid_for(long long n16) { return (int)(n16 / 4096 + 1 < 1024 ? n16 / 4096 + 1 : 1024); }

std::vector<int64_t> steal_export(torch::Tensor t) {  // IPC handle (64 B) of t's allocation, then t's offset in it
  size_t size = 0;
  void* base = c10::cuda::CUDACachingAllocator::getBaseAllocation(t.data_ptr(), &size);
  cudaIpcMemHandle_t h;
  const cudaError_t rc = cudaIpcGetMemHandle(&h, base);
  TORCH_CHECK(rc == cudaSuccess, "steal_export: ", cudaGetErrorString(rc));
  std::vector<int64_t> v(9);
  std::memcpy(v.data(), &h, 64);
  v[8] = (int64_t)((char*)t.data_ptr() - (char*)base);
  return v;
}

int64_t steal_open(std::vector<int64_t> meta) {  // -> the allocation's address here (the caller adds meta[8])
  TORCH_CHECK(meta.size() == 9, "steal_open: 9 ints");
  cudaIpcMemHandle_t h;
  std::memcpy(&h, meta.data(), 64);
  void* p = nullptr;
  const cudaError_t rc = cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess);
  TORCH_CHECK(rc == cudaSuccess, "steal_open: ", cudaGetErrorString(rc));
  return (int64_t)p;
}

// st int32 [8]: [0] layer sequence number, [1] 1 = this layer falls back, [2] fallbacks so far, [3] last wait us,
// [4] longest wait us, [5] layers with a step. Bumped on the device once per layer call (by plan_kernel): a replayed
// graph never repeats a number, and ranks run layers in lockstep (the all-reduce), so a thief's number is its owner's.

__global__ void __launch_bounds__(1024) count_kernel(const int* __restrict__ ids, int n, int* __restrict__ cnt) {
  __shared__ int h[256];
  const int tid = threadIdx.x, i = blockIdx.x * 1024 + tid;
  if (tid < 256) h[tid] = 0;
  __syncthreads();
  if (i < n) atomicAdd(&h[ids[i] & 255], 1);
  __syncthreads();
  if (tid < 256 && h[tid]) atomicAdd(&cnt[tid], h[tid]);
}
void steal_count(torch::Tensor ids, torch::Tensor cnt) {  // cnt int32 [256] zeroed -> routes per global expert
  const int n = (int)ids.numel();
  if (n) count_kernel<<<(n + 1023) / 1024, 1024, 0, cur()>>>(ids.data_ptr<int>(), n, cnt.data_ptr<int>());
}

// Same counts, same integer code: one plan on every rank. Time = routes. Up to 8 steps: busiest rank v gives one
// expert to the least loaded rank f with < 2 stolen (f pays routes * (1024 + push_q10) / 1024 + pull), the expert
// leaving max(v, f) lowest; its 64-row blocks fit v's landing zone and f's image. A step not lowering v ends it.
// plan [40]: steps, digest, slot 0 step (-1 none), own bits, 4 + 4k: owner, thief, expert, landing row; [36] slot 1
// step. lut [512]: [g] own bank slot (255 none), [256 + g] steal slot (0, 1; slot 0's rows first) or 255.
__device__ __forceinline__ int mine(const int* plan, int s) { return plan[s ? 36 : 2]; }
__global__ void __launch_bounds__(256) plan_kernel(const int* __restrict__ cnt, int rank, int K, int push_q10, int pull,
    int land_rows, int* __restrict__ plan, int* __restrict__ lut, int* __restrict__ st) {
  __shared__ int c[256], t0[8];
  __shared__ unsigned gone_r;
  const int g = threadIdx.x;
  c[g] = cnt[g];
  lut[256 + g] = 255;
  if (g < 40) plan[g] = -1;
  if (g == 0) { st[0] += 1; st[1] = 0; }  // the tick: this layer's sequence number, no fallback yet
  __syncthreads();
  if (g < 8) {
    int s = 0;
    for (int j = 0; j < 32; j++) s += c[g * 32 + j];
    t0[g] = s;
  }
  __syncthreads();
  if (g == 0) {  // the greedy steps: integers from shared memory on one thread (every rank runs the same code)
    int t[8], held[8], used[8], trows[8];
    unsigned gone[8];
    for (int r = 0; r < 8; r++) { t[r] = t0[r]; held[r] = 0; used[r] = 0; trows[r] = 0; gone[r] = 0u; }
    int steps = 0, my[2] = {-1, -1}, owns = 0;
    for (int k = 0; k < K && k < 8; k++) {
      int v = 0, f = -1;
      for (int r = 1; r < 8; r++) if (t[r] > t[v]) v = r;
      for (int r = 0; r < 8; r++) if (r != v && held[r] < 2 && (f < 0 || t[r] < t[f])) f = r;
      if (f < 0) break;
      int best = -1;
      long long bn = 0;
      for (int j = 0; j < 32; j++) {
        const int cj = c[v * 32 + j];
        if (!cj || ((gone[v] >> j) & 1u) || used[v] + (cj + 63) / 64 * 64 > land_rows ||
            trows[f] + (cj + 63) / 64 * 64 > land_rows) continue;
        const long long a = t[v] - cj, b = t[f] + (((long long)cj * (1024 + push_q10)) >> 10) + pull;
        const long long nw = a > b ? a : b;
        if (best < 0 || nw < bn) { best = j; bn = nw; }
      }
      if (best < 0 || bn >= t[v]) break;
      const int cb = c[v * 32 + best], e = v * 32 + best;
      plan[4 + 4 * k] = v; plan[5 + 4 * k] = f; plan[6 + 4 * k] = e; plan[7 + 4 * k] = used[v];
      t[v] -= cb;
      t[f] += (int)(((long long)cb * (1024 + push_q10)) >> 10) + pull;
      if (f == rank) { my[held[f]] = k; lut[256 + e] = held[f]; }
      gone[v] |= 1u << best; held[f]++; used[v] += (cb + 63) / 64 * 64; trows[f] += (cb + 63) / 64 * 64;
      if (v == rank) owns |= 1 << k;
      steps++;
    }
    unsigned h = 2166136261u;
    for (int q = 0; q < 256; q++) h = (h ^ (unsigned)c[q]) * 16777619u;
    for (int q = 4; q < 4 + 4 * steps; q++) h = (h ^ (unsigned)plan[q]) * 16777619u;
    plan[0] = steps; plan[1] = (int)(h & 0x7fffffffu); plan[2] = my[0]; plan[3] = owns; plan[36] = my[1];
    gone_r = gone[rank];
  }
  __syncthreads();
  lut[g] = (g >> 5) == rank && !((gone_r >> (g & 31)) & 1u) ? (g & 31) : 255;
}
void steal_plan(torch::Tensor cnt, int64_t rank, int64_t K, int64_t push_q10, int64_t pull, int64_t land_rows,
    torch::Tensor plan, torch::Tensor lut, torch::Tensor st) {
  TORCH_CHECK(cnt.numel() == 256 && plan.numel() == 40 && lut.numel() == 512 && st.numel() == 8 && rank >= 0 &&
              rank < 8, "steal_plan: shapes");
  plan_kernel<<<1, 256, 0, cur()>>>(cnt.data_ptr<int>(), (int)rank, (int)K, (int)push_q10, (int)pull, (int)land_rows,
      plan.data_ptr<int>(), lut.data_ptr<int>(), st.data_ptr<int>());
}

// a[i] = lut[ids[i]], b[i] = lut[256 + ids[i]] (b with another size than ids: no b, lut may have 256 entries)
__global__ void map_kernel(const int* __restrict__ ids, const int* __restrict__ lut, int* __restrict__ a, int* __restrict__ b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int g = ids[i] & 255;
  a[i] = lut[g];
  if (b) b[i] = lut[256 + g];
}
void steal_map(torch::Tensor ids, torch::Tensor lut, torch::Tensor a, torch::Tensor b) {
  const int n = (int)ids.numel();
  if (n) map_kernel<<<(n + 255) / 256, 256, 0, cur()>>>(ids.data_ptr<int>(), lut.data_ptr<int>(), a.data_ptr<int>(),
      b.numel() == n ? b.data_ptr<int>() : nullptr, n);
}

__device__ __forceinline__ void copy16(uint4* __restrict__ d, const uint4* __restrict__ s, long long n16) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) d[i] = s[i];
}

// The thief: each stolen expert's bank slices and scales (lt: int64 [8][4] w12, w13, w13 scale, w2 scale per rank)
// into its steal bank slot (n12, n13: bytes per slot).
__global__ void fill_kernel(const long long* __restrict__ lt, const int* __restrict__ plan, uint4* b12, uint4* b13,
                            float* g1, float* g2, long long n12, long long n13) {
  for (int s = 0; s < 2; s++) {
    const int k = mine(plan, s);
    if (k < 0) continue;
    const int o = plan[4 + 4 * k], e = plan[6 + 4 * k] & 31;
    copy16(b12 + s * (n12 / 16), (const uint4*)(lt[4 * o] + e * n12), n12 / 16);
    copy16(b13 + s * (n13 / 16), (const uint4*)(lt[4 * o + 1] + e * n13), n13 / 16);
    if (blockIdx.x == 0 && threadIdx.x == 0) {  // x 2^62 as moe_prefill.run does (exact, a power of 2)
      g1[s] = ((const float*)lt[4 * o + 2])[e] * 4611686018427387904.0f;
      g2[s] = ((const float*)lt[4 * o + 3])[e] * 4611686018427387904.0f;
    }
  }
}
void steal_fill(torch::Tensor lt, torch::Tensor plan, torch::Tensor b12, torch::Tensor b13, torch::Tensor g1, torch::Tensor g2) {
  const long long n12 = b12.numel() * b12.element_size() / 2, n13 = b13.numel() * b13.element_size() / 2;
  TORCH_CHECK(n12 % 16 == 0 && n13 % 16 == 0 && lt.numel() == 32, "steal_fill: shapes");
  fill_kernel<<<grid_for(n12 / 16), 256, 0, cur()>>>((const long long*)lt.data_ptr<int64_t>(), plan.data_ptr<int>(),
      (uint4*)b12.data_ptr(), (uint4*)b13.data_ptr(), g1.data_ptr<float>(), g2.data_ptr<float>(), n12, n13);
}

// The thief, per slot: its y rows (64-row blocks, slot 1's after rows0) to the owner's landing row, its route map
// (landing rows, -1 = other) to the owner's zone k. tab: int64 [8][3] = landing zone, route-map zones, flags.
__global__ void push_kernel(const long long* __restrict__ tab, const int* __restrict__ plan, const int* __restrict__ cnt,
                            const uint4* __restrict__ img, const int* __restrict__ inv, int n, long long zs) {
  const int k0 = mine(plan, 0);
  if (k0 < 0) return;
  const int rows0 = (cnt[plan[6 + 4 * k0]] + 63) / 64 * 64;
  for (int s = 0; s < 2; s++) {
    const int k = mine(plan, s);
    if (k < 0) continue;
    const int o = plan[4 + 4 * k], e = plan[6 + 4 * k], l0 = plan[7 + 4 * k], lo = s ? rows0 : 0, hi = s ? 1 << 30 : rows0;
    const long long rows = (cnt[e] + 63) / 64 * 64;
    copy16((uint4*)(tab[3 * o] + (long long)l0 * ROWB), img + (long long)lo * (ROWB / 16), rows * (ROWB / 16));
    int* z = (int*)tab[3 * o + 1] + k * zs;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
      z[i] = inv[i] >= lo && inv[i] < hi ? inv[i] - lo + l0 : -1;
  }
}
void steal_push(torch::Tensor tab, torch::Tensor plan, torch::Tensor cnt, torch::Tensor img, torch::Tensor inv, int64_t zs) {
  TORCH_CHECK(inv.numel() <= zs, "steal_push: route map larger than the zone");
  push_kernel<<<512, 256, 0, cur()>>>((const long long*)tab.data_ptr<int64_t>(), plan.data_ptr<int>(), cnt.data_ptr<int>(),
      (const uint4*)img.data_ptr(), inv.data_ptr<int>(), (int)inv.numel(), (long long)zs);
}

// The thief, after the push grid completed (its peer stores performed): digest into the owner's flag k, a
// system fence, then the sequence number by system atomic exchange.
__global__ void post_kernel(const long long* __restrict__ tab, const int* st, const int* plan) {
  for (int s = 0; s < 2; s++) {
    const int k = mine(plan, s);
    if (k < 0) continue;
    int* flag = (int*)tab[3 * plan[4 + 4 * k] + 2] + 2 * k;
    ((volatile int*)flag)[1] = plan[1];
    __threadfence_system();
    atomicExch_system(flag, st[0]);
    __threadfence_system();
  }
}
void steal_post(torch::Tensor tab, torch::Tensor st, torch::Tensor plan) {
  post_kernel<<<1, 1, 0, cur()>>>((const long long*)tab.data_ptr<int64_t>(), st.data_ptr<int>(), plan.data_ptr<int>());
}

__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

// The owner: wait until the flag of every step it owns holds this layer's number and its own plan digest. Past
// limit_ns (or `spins` reads), or on another digest, it gives up for this layer: st[1] = 1 and lut_fb maps its stolen
// experts back to their slots in its own bank, so the fallback launch computes them. Otherwise lut_fb is all 255 and
// that launch has no rows. Never raises, never reads late rows.
__global__ void wait_kernel(const volatile int* flags, int* st, const int* plan, long long limit_ns, long long spins, int* lut_fb) {
  const int own = plan[3], seq = st[0];
  const unsigned long long t0 = now_ns();
  // breaker: after 8 fallbacks in a row the owner stops waiting (a flag that is already there still counts); every
  // 64th layer of the run waits in full again. Owner-local, and it only picks landed rows or its own fallback rows.
  const bool brk = st[6] >= 8 && (st[6] & 63);
  int late = 0;
  for (int k = 0; k < 8 && !late; k++) {
    if (!(own >> k & 1)) continue;
    for (long long i = 0; flags[2 * k] != seq; i++)
      if (brk || i >= spins || ((i & 63) == 63 && now_ns() - t0 > (unsigned long long)limit_ns)) { late = 1; break; }
    if (!late && flags[2 * k + 1] != plan[1]) late = 1;
  }
  __threadfence_system();  // acquire: rows and maps pushed before the flags are visible to the kernels after this one
  const int us = (int)((now_ns() - t0) / 1000);
  st[1] = late; st[2] += late; st[3] = us; st[5] += plan[0] > 0;
  if (us > st[4]) st[4] = us;
  if (own) st[6] = late ? st[6] + 1 : 0;
  for (int g = 0; g < 256; g++) lut_fb[g] = 255;
  if (late)
    for (int k = 0; k < 8; k++)
      if (own >> k & 1) { const int e = plan[4 + 4 * k + 2]; lut_fb[e] = e & 31; }
}
void steal_wait(torch::Tensor flags, torch::Tensor st, torch::Tensor plan, int64_t limit_ns, int64_t spins, torch::Tensor lut_fb) {
  TORCH_CHECK(flags.numel() >= 16 && st.numel() >= 8 && plan.numel() >= 40 && lut_fb.numel() >= 256, "steal_wait: shapes");
  wait_kernel<<<1, 1, 0, cur()>>>((const volatile int*)flags.data_ptr<int>(), st.data_ptr<int>(), plan.data_ptr<int>(),
      (long long)limit_ns, (long long)spins, lut_fb.data_ptr<int>());
}

// The owner, after the wait and the fallback launch: on a fallback its fallback rows (combine rows r1 + row) take
// the stolen routes; otherwise the zones' maps patch the route map to the landed rows, read in place (combine rows
// r2 + landing row). A rank that owns no step returns at once.
__global__ void join_kernel(const int* __restrict__ plan, const int* __restrict__ st, const int* __restrict__ zone,
    long long zs, int* __restrict__ inv, const int* __restrict__ inv_fb, int n, int r1, int r2) {
  const int own = plan[3];
  if (!own) return;
  const int stride = gridDim.x * blockDim.x, i0 = blockIdx.x * blockDim.x + threadIdx.x;
  if (st[1]) {
    for (int i = i0; i < n; i += stride) if (inv_fb[i] >= 0) inv[i] = r1 + inv_fb[i];
    return;
  }
  for (int k = 0; k < 8; k++) {
    if (!(own >> k & 1)) continue;
    for (int i = i0; i < n; i += stride) { const int z = zone[k * zs + i]; if (z >= 0) inv[i] = r2 + z; }
  }
}
void steal_join(torch::Tensor plan, torch::Tensor st, torch::Tensor zone, int64_t zs, torch::Tensor inv,
    torch::Tensor inv_fb, int64_t r1, int64_t r2) {
  join_kernel<<<512, 256, 0, cur()>>>(plan.data_ptr<int>(), st.data_ptr<int>(), zone.data_ptr<int>(), (long long)zs,
      inv.data_ptr<int>(), inv_fb.data_ptr<int>(), (int)inv.numel(), (int)r1, (int)r2);
}
"""

_EXT, _OPEN, _G, _MODEL = None, {}, None, None
_WHY = "no eligible MoE call"  # why _G is None, for live()
_FNS = ["steal_export", "steal_open", "steal_count", "steal_plan", "steal_map", "steal_fill", "steal_push",
        "steal_post", "steal_wait", "steal_join"]


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        _EXT = load_inline("muse_spark_w4a16_moe_steal", cpp_sources=_DECL, cuda_sources=_CUDA, functions=_FNS, extra_cuda_cflags=["-O3"])
    return _EXT


def _export(t):
    assert t.is_cuda and t.is_contiguous()
    return list(_ext().steal_export(t))


def _open(meta):
    key = tuple(meta[:8])
    if key not in _OPEN:  # one open per allocation and process
        _OPEN[key] = _ext().steal_open(list(meta))
    return _OPEN[key] + meta[8]


class _Rank:
    """This rank's steal state: device tables of the ranks' addresses and the buffers peers write."""

    def __init__(self, rank, dev, w12, w13, slots):
        i32 = dict(dtype=torch.int32, device=dev)
        self.rank, self.zs = rank, moe_prefill.CHUNK * 8
        self.st = torch.zeros(8, **i32)
        self.flags = torch.zeros(16, **i32)  # [2k] sequence number, [2k + 1] digest of step k's thief
        self.land = torch.empty(LROWS * _ROWB, dtype=torch.uint8, device=dev)
        self.zone = torch.full((K * self.zs,), -1, **i32)
        self.b12 = torch.empty(S * (w12.numel() // slots), dtype=w12.dtype, device=dev)  # the S-slot steal bank
        self.b13 = torch.empty(S * (w13.numel() // slots), dtype=w13.dtype, device=dev)
        self.g1 = torch.zeros(_PER, dtype=torch.float32, device=dev)
        self.g2 = torch.zeros(_PER, dtype=torch.float32, device=dev)
        self.cnt = torch.zeros(256, **i32)
        self.plan = torch.zeros(40, **i32)
        self.lut = torch.zeros(512, **i32)
        self.lut_fb = torch.zeros(256, **i32)
        self.sc = torch.zeros(96, **i32)
        self.one = torch.empty(0, dtype=torch.float32, device=dev)


def attach(model):
    """After the load (no collective here: the MoE banks are built after it)."""
    global _MODEL
    if ON:
        _MODEL = model


def boot(model):
    """On every TP rank: exchange IPC handles, open the peers'; stealing is on only if every rank managed (fail
    closed). Collective on the TP CPU group."""
    global _G, _WHY
    import torch.distributed as dist

    from sglang.srt.distributed import get_tp_group

    grp = get_tp_group()
    rank, world = grp.rank_in_group, grp.world_size
    layers = [m for m in model.modules() if isinstance(getattr(m, "_w4a16_moe", None), dict)]
    mine, err = None, None
    try:
        assert world == _NR, f"tp {world}"
        assert layers and all(m._w4a16_moe.get("prefill") and m._w4a16_moe.get("lo") == _PER * rank for m in layers), "prefill path / placement"
        for m in layers:
            w = m._w4a16_moe["w"]
            s = w[2].numel()  # bank slots: 32 when served (a test may hold fewer: experts 32 r .. 32 r + s - 1)
            assert w[2].dtype == torch.float32 and w[5].dtype == torch.float32 and 0 < s <= _PER and w[5].numel() == s, "scales"
            assert w[12].numel() % s == 0 and w[13].numel() % s == 0, "bank shape"
        w = layers[0]._w4a16_moe["w"]
        d = w[12].device.index  # the first cross-GPU read is in a serving forward: ask the driver here
        assert all(torch.cuda.can_device_access_peer(d, j) for j in range(torch.cuda.device_count()) if j != d), "no peer access"
        g = _Rank(rank, w[12].device, w[12], w[13], w[2].numel())
        mine = [[_export(g.land), _export(g.zone), _export(g.flags)]]
        mine += [[_export(m._w4a16_moe["w"][j]) for j in (12, 13, 2, 5)] for m in layers]
    except Exception as e:  # noqa: BLE001 - any failure leaves stealing off on every rank
        err = repr(e)
    allm = [None] * world
    dist.all_gather_object(allm, mine, group=grp.cpu_group)
    try:
        assert err is None and all(a is not None and len(a) == len(mine) for a in allm), err or "a peer failed"
        tab = [[_open(a[0][j]) if r != rank else t.data_ptr() for j, t in enumerate((g.land, g.zone, g.flags))]
               for r, a in enumerate(allm)]
        lt = [[[_open(allm[r][1 + li][j]) if r != rank else m._w4a16_moe["w"][(12, 13, 2, 5)[j]].data_ptr() for j in range(4)]
               for r in range(world)] for li, m in enumerate(layers)]
        g.tab = torch.tensor(tab, dtype=torch.int64, device=g.st.device)
        g.lt = torch.tensor(lt, dtype=torch.int64, device=g.st.device)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    oks = [None] * world
    dist.all_gather_object(oks, err is None, group=grp.cpu_group)
    if not all(oks):
        _WHY = (rank, err, oks)
        logger.warning("SGLANG_MUSE_SPARK_W4A16_MOE_STEAL: off (rank %d: %s; ranks ok %s)", rank, err, oks)
        return
    for li, m in enumerate(layers):
        m._w4a16_moe["steal_li"] = li
    _G = g
    logger.info("SGLANG_MUSE_SPARK_W4A16_MOE_STEAL: on, %d MoE layers, landing zone %d rows", len(layers), LROWS)


def eligible(st, m):
    global _MODEL, _WHY
    if not (moe_prefill.MIN_T <= m <= moe_prefill.CHUNK):
        return False
    if _MODEL is not None:  # first such call on every rank: boot once, eagerly (under capture: stays off)
        model, _MODEL = _MODEL, None
        if not torch.cuda.is_current_stream_capturing():
            boot(model)
        else:
            _WHY = "the first eligible MoE call was under graph capture"
    return _G is not None and "steal_li" in st


def live():
    """This rank's state in one line for the post-capture boot log (boot's own line is far up the log)."""
    if not ON:
        return "off (env)"
    if _G is None:
        return "off (%s)" % ("rank %d: %s; ranks ok %s" % _WHY if isinstance(_WHY, tuple) else _WHY)
    return "on, landing zone %d rows, stats %s" % (LROWS, stats())


def stats():
    """[seq, fell back this layer, fallbacks, last wait us, longest wait us, layers with a step, fallbacks in a row] (syncs)."""
    return _G.st.tolist() if _G is not None else None


def run(st, x, ids, tw):
    """moe_prefill.run for one chunk with stealing: x bf16 [M, 4096], ids int32 [M, 8] global expert ids, tw fp32 [M, 8]."""
    g, E, X = _G, _ext(), moe_prefill._ext()
    s0 = torch.cuda.current_stream()
    dev, M = x.device, x.shape[0]
    n = M * 8
    sh = moe_prefill._SH[dev.index]
    w = st["w"]
    if moe_prefill._COMBINE is None:
        moe_prefill._COMBINE = moe_prefill._combine_kernel()
    i32 = dict(dtype=torch.int32, device=dev)
    r0 = moe_prefill._rows(n)
    lr = min(LROWS, r0)  # landing rows of the plan, and the cap on a thief's image rows (imgx / interx)
    g.cnt.zero_()
    E.steal_count(ids, g.cnt)
    E.steal_plan(g.cnt, g.rank, K, PUSH_Q10, PULL, lr, g.plan, g.lut, g.st)  # and the tick
    ids_o, ids_s = torch.empty(n, **i32), torch.empty(n, **i32)
    E.steal_map(ids, g.lut, ids_o, ids_s)
    # combine rows: [0, r0) own (img), [r0, r0 + LROWS) landed (read in place from g.land), [r0 + LROWS, ..) fallback
    # (inter, dead after step 2). Step 1's thief rows: the top of img (step 2 writes img after the push, same stream)
    img = torch.empty(r0 * _ROWB, dtype=torch.uint8, device=dev)
    inter = torch.empty(max(r0, 2 * lr) * _ROWB, dtype=torch.uint8, device=dev)
    imgx, interx = img[: lr * _ROWB], inter[: lr * _ROWB]
    rtx, nrtx = torch.empty(3 * (LROWS // 64), **i32), torch.empty(1, **i32)

    def launch(ids_, inv, rt, nrt, out, mid, b12, b13, g1, g2):  # moe_prefill.run's align / gather / GEMM / GEMM
        X.moe_align2(ids_, inv, rt, nrt, g.sc.zero_())
        X.moe_gather(x, g.one, inv, out, 64, 0.0, 0)
        X.moe_gemm2(b12, out, g1, rt, nrt, mid, sh["mt13"], sh["grid"], 1, sh["wg"], 5)
        X.moe_gemm2(b13, mid, g2, rt, nrt, out, sh["mt2"], sh["grid"], 0, sh["wg"], 5)

    # 1. steal work first (no rows on a rank that steals nothing): pull, compute, push, post
    E.steal_fill(g.lt[st["steal_li"]], g.plan, g.b12, g.b13, g.g1, g.g2)
    inv_s = torch.empty(n, **i32)
    launch(ids_s, inv_s, rtx, nrtx, imgx, interx, g.b12, g.b13, g.g1, g.g2)
    E.steal_push(g.tab, g.plan, g.cnt, imgx, inv_s, g.zs)
    E.steal_post(g.tab, g.st, g.plan)
    # 2. own experts, the stolen ones masked
    g1, g2 = st["prefill"]["g1"], st["prefill"]["g2"]
    torch.mul(w[2], 2.0**62, out=g1)
    torch.mul(w[5], 2.0**62, out=g2)
    inv, own = torch.empty(n, **i32), (w[12], w[13])
    launch(ids_o, inv, torch.empty(3 * (r0 // 64), **i32), torch.empty(1, **i32), img[: r0 * _ROWB], inter, *own, g1, g2)
    # 3. wait for the thieves; fallback launch (no rows unless the wait gave up); landed rows and route maps in
    E.steal_wait(g.flags, g.st, g.plan, LIMIT_NS, SPINS, g.lut_fb)
    ids_f, inv_f = torch.empty(n, **i32), torch.empty(n, **i32)
    E.steal_map(ids, g.lut_fb, ids_f, g.one)
    launch(ids_f, inv_f, rtx, nrtx, interx, inter[lr * _ROWB : 2 * lr * _ROWB], *own, g1, g2)
    E.steal_join(g.plan, g.st, g.zone, g.zs, inv, inv_f, r0 + LROWS, r0)
    out = torch.empty((M, moe_prefill._D), dtype=torch.bfloat16, device=dev)
    moe_prefill._COMBINE[(M,)](img.view(torch.bfloat16), g.land.view(torch.bfloat16), inter.view(torch.bfloat16), r0,
                               r0 + LROWS, inv, tw, w[7], out, 1e-8, D=moe_prefill._D, TOPK=8, num_warps=8)
    # push, post and the landing reads stay on the stream of this layer's all-reduce
    assert torch.cuda.current_stream() == s0, "SGLANG_MUSE_SPARK_W4A16_MOE_STEAL: the steal path must stay on the layer's stream"
    return out
