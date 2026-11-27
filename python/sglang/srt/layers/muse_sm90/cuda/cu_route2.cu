// Counting sort of local top-k pairs; launched stream-ordered after top-k (pdl=False).
// Contiguous int32 buffers; ls_ptr[0] is the first of 32 contiguous local experts.
// Launch: grid=(1,1,1), block=(1024,1,1), 0 <= P <= 1024*RR, RMAX > 0.
// total = sum_e ceil(count_e/RMAX) <= CMAX <= 1024.
// local[P]: local expert 0..31 or -1; sorted[P]: stable expert-grouped pairs,
// with a -1 tail starting at estart[32].
// chunks[CMAX,4]: (expert, start, end, expert_rows), descending chunk size,
// ties broken by original chunk index; only the first total entries are valid.
// meta[2+2*CMAX]: total, work_cursor=0, CMAX zeroed completion counters,
// then largest/smallest interleaved launch order in the first total entries.
__device__ __forceinline__ int warp_scan(int v, const int lane) {  // inclusive
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += n;
  }
  return v;
}
#ifndef RR
#define RR 2  // rounds of 1024 pairs: P <= 1024 RR (cu_route compiles RR 4 for 2,049-4,096 pairs)
#endif
#if CU_ROUTE3
#define cu_route2_k cu_route3_k
#endif
extern "C" __global__ void __launch_bounds__(1024) cu_route2_k(
    const int* __restrict__ ids,
    const int* __restrict__ ls_ptr,
    int P,
    int RMAX,
    int CMAX,
    int* __restrict__ local,
    int* __restrict__ sorted,
    int* __restrict__ chunks,
    int* __restrict__ meta,
    int ILV) {
#if CU_ROUTE3
  extern __shared__ int route3_dyn[];
  int (*gcnt)[33] = reinterpret_cast<int (*)[33]>(route3_dyn);
  unsigned short* er = reinterpret_cast<unsigned short*>(route3_dyn + 32 * RR * 33);
#else
  __shared__ int gcnt[32 * RR][33];
#endif
  __shared__ int ecnt[33], estart[33], nck[32], coff[33], ckey[1024], cown[1024];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
#pragma unroll
  for (int r = 0; r < RR; r++)
    gcnt[r * 32 + w][lane] = 0;
  asm volatile("griddepcontrol.wait;" ::: "memory");  // orders global reads after shared zeroing if PDL is enabled
  __syncthreads();
  const int ls = ls_ptr[0];

#if CU_ROUTE3

#else
  int lid[RR], rank[RR];
#endif
#pragma unroll
  for (int r = 0; r < RR; r++) {
    const int p = r * 1024 + t;
#ifdef CU_PLACE
    const int id = p < P ? ids[p] : -1, g = (unsigned)id < 256u ? ls_ptr[1 + id] - ls : -1;
#else
    const int g = p < P ? ids[p] - ls : -1;
#endif
    const int e = (p < P && g >= 0 && g < 32) ? g : 32;

#if CU_ROUTE3
    if (p < P) local[p] = e < 32 ? e : -1;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int rk = __popc(m & ((1u << lane) - 1u));
    if (p < P) er[p] = (unsigned short)(e | (rk << 8));
    if (e < 32 && rk == 0) gcnt[r * 32 + w][e] = __popc(m);
#else
    lid[r] = e;
    if (p < P) local[p] = e < 32 ? e : -1;
    const unsigned m = __match_any_sync(0xffffffffu, e);
    rank[r] = __popc(m & ((1u << lane) - 1u));
    if (e < 32 && rank[r] == 0) gcnt[r * 32 + w][e] = __popc(m);
#endif
  }
  __syncthreads();
  {  // bucket b = w (0..31): exclusive prefix over the groups, and its count (bucket 32 is non-local)
    const int b = w;
#if RR == 2
    const int v0 = gcnt[lane][b], v1 = gcnt[32 + lane][b];
    const int s0 = warp_scan(v0, lane), s1 = warp_scan(v1, lane);
    const int t0 = __shfl_sync(0xffffffffu, s0, 31);
    gcnt[lane][b] = s0 - v0;
    gcnt[32 + lane][b] = t0 + s1 - v1;
    if (lane == 31) ecnt[b] = t0 + s1;
#else  // RR >= 4 (over 2,048 pairs): prefix over 32 * RR groups, one warp scan per 32
    int run = 0;
#pragma unroll
    for (int k = 0; k < RR; k++) {
      const int v = gcnt[32 * k + lane][b], sk = warp_scan(v, lane);
      gcnt[32 * k + lane][b] = run + sk - v;
      run += __shfl_sync(0xffffffffu, sk, 31);
    }
    if (lane == 31) ecnt[b] = run;
#endif
  }
  __syncthreads();
  if (w == 0) {  // lane e: expert e's start, chunk count and first chunk; the non-local pairs after the local ones
    const int c = ecnt[lane], sc = warp_scan(c, lane);
    const int n = (c + RMAX - 1) / RMAX, sn = warp_scan(n, lane);
    estart[lane] = sc - c;
    nck[lane] = n;
    coff[lane] = sn - n;
    if (lane == 31) {
      estart[32] = sc;
      coff[32] = sn;
    }
    for (int j = 0; j < n; j++)
      cown[sn - n + j] = lane;
#if CU_PLACE > 1  // the table's second slot load: weight reads
    if (n) const_cast<int*>(ls_ptr)[1 + 256 + 32 + lane] += n;
#endif
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < RR; r++) {
    const int p = r * 1024 + t;

#if CU_ROUTE3
    if (p < P) {
      const int v = er[p], e = v & 255;
      if (e < 32) sorted[estart[e] + gcnt[r * 32 + w][e] + (v >> 8)] = p;
    }
#else
    if (p < P && lid[r] < 32) sorted[estart[lid[r]] + gcnt[r * 32 + w][lid[r]] + rank[r]] = p;
#endif
  }
  for (int i = estart[32] + t; i < P; i += 1024)
    sorted[i] = -1;
  const int total = coff[32];
  if (t < CMAX) {
    int key = (2 * RMAX + 2) * CMAX + t;
    if (t < total) {
      const int e = cown[t], jj = t - coff[e], n = nck[e], re = ecnt[e];
#ifdef CU_FILL  // fill-first: n - 1 chunks of RMAX rows, then the remainder (never more padded MMA columns)
      const int size = min(RMAX, re - jj * RMAX);
#else
      const int size = ((jj + 1) * re) / n - (jj * re) / n;
#endif
      key = (RMAX + 1 - size) * CMAX + t;
    }
    ckey[t] = key;
    meta[2 + t] = 0;
  }
  __syncthreads();
  if (t < total) {
    const int k = ckey[t];
    int rnk = 0;
#pragma unroll 8
    for (int u = 0; u < total; u++)
      rnk += ckey[u] < k;
    const int e = cown[t], jj = t - coff[e], n = nck[e], rr = ecnt[e], ss = estart[e];
    chunks[4 * rnk + 0] = e;
#ifdef CU_FILL
    chunks[4 * rnk + 1] = ss + jj * RMAX;
    chunks[4 * rnk + 2] = ss + min((jj + 1) * RMAX, rr);
#else
    chunks[4 * rnk + 1] = ss + (jj * rr) / n;
    chunks[4 * rnk + 2] = ss + ((jj + 1) * rr) / n;
#endif
    chunks[4 * rnk + 3] = rr;
    const int pos = ILV ? (rnk < (total + 1) / 2 ? 2 * rnk : 2 * (total - 1 - rnk) + 1) : rnk;
    meta[2 + CMAX + pos] = rnk;
  }
  if (t == 0) {
    meta[0] = total;
    meta[1] = 0;
  }
}
