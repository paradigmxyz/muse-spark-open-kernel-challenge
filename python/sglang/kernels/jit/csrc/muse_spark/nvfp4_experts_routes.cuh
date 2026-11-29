// Route-row layout: a row per local route, whole tokens per launch.
#pragma once

#include "nvfp4_experts.cuh"

namespace sglang {

namespace {

// A token never straddles launches: the next opens a new launch at this many rows (<= MAXM a launch).
constexpr int LAUNCH_FILL_ROWS = MAXM - (TOPK - 1);
// Tokens (threads) a block; arbitrary.
constexpr int CHUNK_TOKENS = 256;

// A call's route-row layout (one int32 scratch).
struct RouteTable {
  int* row_ids;        // [launches * MAXM] global expert id, -1 if unused
  float* row_weights;  // [launches * MAXM]
  int* row_token;      // [launches * MAXM]
  int* token_rows;     // [tokens * TOPK] launch rows of a token's local routes (slot order), then -1
  int* token_launch;   // [tokens]
  int* launch_tokens;  // [launches + 1] first token; num_tokens past the last
  int* launch_counts;  // [launches * NEXP] rows of each local expert
  int* expert_first;   // [launches * NEXP] expert's first row less its earlier-launch routes
  int* chunk_expert;   // [chunks * NEXP] routes per expert in the chunk, then before it
  int* chunk_start;    // [chunks] local routes in earlier chunks
  int num_launches, num_chunks;

  static int64_t launches(int64_t num_tokens) {
    return (num_tokens * TOPK + LAUNCH_FILL_ROWS - 1) / LAUNCH_FILL_ROWS;  // enough if every slot is local
  }
  static int64_t chunks(int64_t num_tokens) {
    return (num_tokens + CHUNK_TOKENS - 1) / CHUNK_TOKENS;
  }
  static int64_t ints(int64_t num_tokens) {
    const int64_t n = launches(num_tokens);
    return 3 * n * MAXM + num_tokens * (TOPK + 1) + (n + 1) + 2 * n * NEXP + chunks(num_tokens) * (NEXP + 1);
  }
  RouteTable(int* base, int64_t num_tokens)
      : num_launches(static_cast<int>(launches(num_tokens))), num_chunks(static_cast<int>(chunks(num_tokens))) {
    const int64_t rows = static_cast<int64_t>(num_launches) * MAXM;
    row_ids = base;
    row_weights = reinterpret_cast<float*>(row_ids + rows);
    row_token = row_ids + 2 * rows;
    token_rows = row_token + rows;
    token_launch = token_rows + num_tokens * TOPK;
    launch_tokens = token_launch + num_tokens;
    launch_counts = launch_tokens + num_launches + 1;
    expert_first = launch_counts + num_launches * NEXP;
    chunk_expert = expert_first + num_launches * NEXP;
    chunk_start = chunk_expert + num_chunks * NEXP;
  }
};

// Five kernels: token t (routes from start[t], (token, slot) order) is in launch start[t] / LAUNCH_FILL_ROWS; a route's
// row there = its expert's first row + its routes in earlier tokens there (stable sort). A token's ids are distinct.

// 1/5 (block per chunk), chunk-local: token starts (token_launch), expert ranks (token_rows), chunk_expert; row_ids -1.
__global__ void __launch_bounds__(CHUNK_TOKENS)
    route_counts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  __shared__ unsigned routed[CHUNK_TOKENS / 32][NEXP];  // per warp and expert: lanes whose token routes to it
  __shared__ int warp_routes[CHUNK_TOKENS / 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = blockIdx.x * CHUNK_TOKENS + tid;
  const int num_rows = table.num_launches * MAXM;
  for (int r = t; r < num_rows; r += gridDim.x * CHUNK_TOKENS)
    table.row_ids[r] = -1;
  int local[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    local[k] = t < num_tokens ? ids[(size_t)t * TOPK + k] - local_start : -1;
  unsigned mine = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    if ((unsigned)local[k] < (unsigned)NEXP) mine |= 1u << local[k];
  for (int e = 0; e < NEXP; e++) {
    const unsigned lanes = __ballot_sync(0xffffffffu, (mine >> e & 1u) != 0);
    if (lane == e) routed[warp][e] = lanes;
  }
  const int routes = __popc(mine);
  int start = routes;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, start, d);
    if (lane >= d) start += v;
  }
  if (lane == 31) warp_routes[warp] = start;
  start -= routes;
  __syncthreads();
  for (int w = 0; w < warp; w++)
    start += warp_routes[w];
  if (warp == 0) {
    int total = 0;
    for (int w = 0; w < CHUNK_TOKENS / 32; w++)
      total += __popc(routed[w][lane]);
    table.chunk_expert[blockIdx.x * NEXP + lane] = total;
  }
  if (t >= num_tokens) return;
  table.token_launch[t] = start;
  int slot = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if ((unsigned)local[k] < (unsigned)NEXP) {
      int earlier = __popc(routed[warp][local[k]] & ((1u << lane) - 1u));
      for (int w = 0; w < warp; w++)
        earlier += __popc(routed[w][local[k]]);
      table.token_rows[(size_t)t * TOPK + slot++] = earlier;
    }
  }
  for (; slot < TOPK; slot++)
    table.token_rows[(size_t)t * TOPK + slot] = -1;
}

// 2/5 (one warp, lane e): chunk_expert, chunk_start := earlier chunks' routes; clears launches.
__global__ void route_chunks_kernel(int num_tokens, RouteTable table) {
  const int e = threadIdx.x;
  constexpr int GROUP = 8;  // chunks loaded together
  int before = 0, start = 0;
  for (int c0 = 0; c0 < table.num_chunks; c0 += GROUP) {
    int own[GROUP];
#pragma unroll
    for (int u = 0; u < GROUP; u++)
      own[u] = c0 + u < table.num_chunks ? table.chunk_expert[(c0 + u) * NEXP + e] : 0;
#pragma unroll
    for (int u = 0; u < GROUP; u++) {
      if (c0 + u < table.num_chunks) {
        table.chunk_expert[(c0 + u) * NEXP + e] = before;
        if (e == 0) table.chunk_start[c0 + u] = start;
        int routes = own[u];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1)
          routes += __shfl_xor_sync(0xffffffffu, routes, d);
        start += routes;
        before += own[u];
      }
    }
  }
  for (int l = 0; l <= table.num_launches; l++) {
    if (e == 0) table.launch_tokens[l] = num_tokens;
    if (l < table.num_launches) table.launch_counts[l * NEXP + e] = 0;
  }
}

// 3/5 (block per chunk): token launches, launch first tokens; token_rows call-wide; chunk routes into launch_counts.
static_assert(CHUNK_TOKENS * TOPK < LAUNCH_FILL_ROWS, "a chunk spans at most two launches");
__global__ void __launch_bounds__(CHUNK_TOKENS)
    route_starts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  __shared__ unsigned routed[CHUNK_TOKENS / 32][NEXP];
  __shared__ unsigned early[CHUNK_TOKENS / 32];  // per warp: the lanes whose token is in the chunk's first launch
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int chunk = blockIdx.x, t = chunk * CHUNK_TOKENS + tid;
  int local[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    local[k] = t < num_tokens ? ids[(size_t)t * TOPK + k] - local_start : -1;
  unsigned mine = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    if ((unsigned)local[k] < (unsigned)NEXP) mine |= 1u << local[k];
  for (int e = 0; e < NEXP; e++) {
    const unsigned lanes = __ballot_sync(0xffffffffu, (mine >> e & 1u) != 0);
    if (lane == e) routed[warp][e] = lanes;
  }
  const int chunk_start = table.chunk_start[chunk];
  const int first_launch = chunk_start / LAUNCH_FILL_ROWS;
  int launch = first_launch;
  if (t < num_tokens) {
    const int start = chunk_start + table.token_launch[t];
    launch = start / LAUNCH_FILL_ROWS;
    table.token_launch[t] = launch;
    // The token before a launch's first starts below it with <= TOPK routes.
    if (start - launch * LAUNCH_FILL_ROWS < TOPK) atomicMin(table.launch_tokens + launch, t);
    int slot = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++)
      if ((unsigned)local[k] < (unsigned)NEXP)
        table.token_rows[(size_t)t * TOPK + slot++] += table.chunk_expert[chunk * NEXP + local[k]];
  }
  const unsigned lanes = __ballot_sync(0xffffffffu, launch == first_launch);
  if (lane == 0) early[warp] = lanes;
  __syncthreads();
  if (warp == 0) {
    int in_first = 0, in_chunk = 0;
    for (int w = 0; w < CHUNK_TOKENS / 32; w++) {
      in_first += __popc(routed[w][lane] & early[w]);
      in_chunk += __popc(routed[w][lane]);
    }
    if (in_first > 0) atomicAdd(table.launch_counts + first_launch * NEXP + lane, in_first);
    if (in_chunk > in_first) atomicAdd(table.launch_counts + (first_launch + 1) * NEXP + lane, in_chunk - in_first);
  }
}

// 4/5 (one warp, lane e): expert_first.
__global__ void route_experts_kernel(RouteTable table) {
  const int e = threadIdx.x;
  int before = 0;
  for (int l = 0; l < table.num_launches; l++) {
    const int count = table.launch_counts[l * NEXP + e];
    int first = count;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, first, d);
      if (e >= d) first += v;
    }
    table.expert_first[l * NEXP + e] = first - count - before;
    before += count;
  }
}

// 5/5 (any grid): the rows and token_rows.
__global__ void route_rows_kernel(
    const int* __restrict__ ids, const float* __restrict__ weights, int num_tokens, int local_start, RouteTable table) {
  const int stride = gridDim.x * blockDim.x;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < num_tokens; t += stride) {
    const int launch = table.token_launch[t];
    int slot = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      const int id = ids[(size_t)t * TOPK + k];
      if ((unsigned)(id - local_start) < (unsigned)NEXP) {
        int* entry = table.token_rows + (size_t)t * TOPK + slot++;
        const int row = table.expert_first[launch * NEXP + id - local_start] + *entry;
        *entry = row;
        const size_t at = (size_t)launch * MAXM + row;
        table.row_ids[at] = id;
        table.row_weights[at] = weights[(size_t)t * TOPK + k];
        table.row_token[at] = t;
      }
    }
  }
}

}  // namespace

}  // namespace sglang
