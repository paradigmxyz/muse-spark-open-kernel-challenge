// Grouped NVFP4 (W4A16) MoE GEMMs on SM90 wgmma over the weights the Marlin path already holds, in Marlin's layout
// or (kJobMajor) after the in-place job-major re-pack (nvfp4_moe_job_major.cuh). Rows are addressed by position p in
// a block-aligned route table (route_table_gather_kernel below, or moe_align_block_size's with its inactive-block
// count): block p / kBM holds routes of one expert e, then padding ids >= num_valid.
//   G[p, n] = bf16(bf16(sum_k A[p, k] * W_e[n, k]) * gs_e),
//   GEMM1 (kOutByRoute = false, W = gate | up): C[p, n] = bf16(silu(G[p, n]) * G[p, N/2 + n]), n < N/2;
//   GEMM2 (kOutByRoute = true): C[sorted_ids[p], n] = G[p, n].
// The rounding points are the Marlin path's (bf16 weights, fp32 accumulation, bf16(acc) * global scale, then
// silu_and_mul); only the fp32 summation order over K differs, and no route's result depends on its position.
// Persistent CTAs: a producer thread streams the activations (2-D TMA) and the weight codes and scales (bulk copies)
// through a shared-memory ring; two consumer warpgroups decode the codes in registers into the wgmma A operand, with
// the block's routes as the shared-memory B operand (N = the smallest item size that holds them).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

#include "nvfp4_moe_job_major.cuh"

namespace sglang {

namespace nvfp4_moe_wgmma {

using namespace nvfp4_moe_job_major;  // layout, decode, PTX helpers

constexpr int kConsumerWarps = 8;              // warpgroups 0 and 1
constexpr int kProducerWarp = kConsumerWarps;  // first warp of warpgroup 2; its other three warps exit at once
constexpr int kThreads = 3 * 128;
constexpr int kProducerRegs = 56;  // setmaxnreg budgets: 128 x 56 + 256 x 224 = 384 x 168, the launch allocation
constexpr int kConsumerRegs = 224;
constexpr int kBK = 256;                 // k per ring stage
constexpr int kBoxes = kBK / 64;         // 64-k activation boxes (128 B swizzled rows) per stage
constexpr int kRows = kBK / 16;          // Marlin 16-k rows per stage
constexpr int kTilesPerItem = 4;         // Marlin 64-column tiles per work item
constexpr int kBN = 64 * kTilesPerItem;  // output columns per work item
constexpr int kTileBytes = 512;          // one Marlin tile row: 64 columns x 16 k of 4-bit codes
constexpr int kGroupBlocks = 8;          // L2 rasterization: route blocks that sweep the columns together

// Item sizes (wgmma N) per block size, ascending up to the block, and k16 rows per wgmma commit group. ptxas
// pipelines the wgmmas of a kernel (and keeps its registers unspilled) only while the accumulators and A buffers
// of all its item sizes stay small (about sum(N + 19 * rows per group) <= 500), else C7512 serializes them all.
template <int... kNs>
struct Sizes {};
template <int kBM>
struct ItemSizes;
template <>
struct ItemSizes<32> {
  using type = Sizes<16, 32>;
};
template <>
struct ItemSizes<64> {
  using type = Sizes<16, 32, 48, 64>;
};
template <>
struct ItemSizes<128> {
  using type = Sizes<48, 80, 128>;
};
constexpr int rows_per_group(int bm) {
  return bm == 128 ? 1 : 2;
}

struct Params {
  const uint8_t* __restrict__ w;           // [experts, k/16, n/64 tiles x 512 B] Marlin codes
  const uint8_t* __restrict__ s;           // [experts, k/16, n] processed scale bytes
  const uint16_t* __restrict__ gs;         // [experts] processed bf16 global scale
  const int32_t* __restrict__ sorted_ids;  // route id per position (ids >= num_valid are block padding)
  const int32_t* __restrict__ expert_ids;  // per block: local expert (-1 in the inactive blocks, which come first)
  const int32_t* __restrict__ num_post;    // [0] = padded route count of the table, [1] = inactive blocks
  bf16_t* __restrict__ c;                  // output rows: h by position (GEMM1) or y by route id (GEMM2)
  int num_valid;                           // number of routes (tokens * top_k)
  int n, k;
  int max_blocks;                          // blocks covered by the position-ordered buffers
};

template <int kBM>
struct Layout {
  static constexpr int kBoxBytes = kBM * 128;  // one activation box: [kBM][64 bf16], swizzled
  static constexpr int kActBytes = kBoxes * kBoxBytes;
  // Marlin layout: codes [kRows][4 tiles][512 B], scales [kRows][4 tiles][64 B]; job-major: [4 tiles][kRows][...]
  static constexpr int kWBytes = kRows * kTilesPerItem * kTileBytes;
  static constexpr int kSBytes = kRows * kBN;
  static constexpr int kStageBytes = kActBytes + kWBytes + kSBytes;
  static constexpr int kStages = (208 * 1024) / kStageBytes;  // 4 / 3 / 2 stages for 32 / 64 / 128-route blocks
  static constexpr int kBarOff = kStages * kStageBytes;       // full[kStages], empty[kStages]
  static constexpr int kBytes = kBarOff + 2 * kStages * 8;
  static constexpr int kAlloc = kBytes + 1024;  // slack to align the dynamic base to the 1024 B swizzle atom
  static_assert(kStageBytes % 1024 == 0 && kStages >= 2, "stages must keep the activation boxes 1024 B aligned");
  static_assert(kAlloc <= 227 * 1024, "shared memory budget");
};

// One tensor map per activation box height (32, 64, .. kBM rows).
template <int kBM>
struct ActMaps {
  CUtensorMap m[kBM / 32];
};

// ---- PTX helpers

// mbarrier.arrive under a predicate, without a branch: a branch between two pipelined wgmma groups makes ptxas
// serialize them (C7513).
SGL_DEVICE void mbar_arrive_if(uint64_t* bar, int cond) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.ne.b32 p, %1, 0;\n\t"
      "@p mbarrier.arrive.shared.b64 _, [%0];\n\t}\n" ::"r"(smem_u32(bar)),
      "r"(cond)
      : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(kPending) : "memory");
}

// Pin a register here: its definition is ordered before this point (a non-wgmma instruction that defines a wgmma
// input after the fence serializes the pipeline), and it stays live and unmoved across asynchronous wgmmas, which
// read A and write D in the background.
SGL_DEVICE void fence_operand(uint32_t& r) {
  asm volatile("" : "+r"(r)::"memory");
}

SGL_DEVICE void fence_operand(uint64_t& r) {
  asm volatile("" : "+l"(r)::"memory");
}

SGL_DEVICE void fence_operand(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}

// Shared-memory matrix descriptor, K-major operand with 128 B swizzle: 8-row x 128 B atoms, 1024 B apart.
SGL_DEVICE uint64_t make_desc_sw128(uint32_t smem_addr) {
  uint64_t desc = (smem_addr & 0x3FFFF) >> 4;  // start address
  desc |= uint64_t{1} << 16;                   // leading byte offset (unused for swizzled K-major)
  desc |= uint64_t{1024 >> 4} << 32;           // stride byte offset: next 8 rows
  desc |= uint64_t{1} << 62;                   // 128 B swizzle
  return desc;
}

// D[64 x N] += A[64 x 16] (registers, bf16) * B[16 x N] (shared memory, bf16, K-major), fp32 accumulate; d holds
// N / 2 accumulators. Operands: %0 .. the accumulators (WG_D8: eight of them), then the 4 A registers and B.
#define WG_D8(i)                                                                                                   \
  "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]),      \
      "+f"(d[i + 7])
// Placeholders %a0 .. %a9 of one decade (WG_10: %0 .. %9).
#define WG_R1(a) "%" #a "0, %" #a "1, %" #a "2, %" #a "3, %" #a "4, %" #a "5, %" #a "6, %" #a "7, %" #a "8, %" #a "9"
#define WG_RS(n, regs, a_and_b, ...)                                                            \
  template <>                                                                                   \
  SGL_DEVICE void wgmma_rs<n>(float* d, const uint32_t (&a)[4], uint64_t desc) {                \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #n "k16.f32.bf16.bf16 {" regs "}, " a_and_b \
                 ", 1, 1, 1, 0;\n"                                                               \
                 : __VA_ARGS__                                                                  \
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));                      \
  }
template <int N>
SGL_DEVICE void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc);
#define WG_10 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9"
#define WG_16 "%0, %1, %2, %3, %4, %5, %6, %7"
WG_RS(16, WG_16, "{%8, %9, %10, %11}, %12", WG_D8(0))
WG_RS(32, WG_10 ", %10, %11, %12, %13, %14, %15", "{%16, %17, %18, %19}, %20", WG_D8(0), WG_D8(8))
WG_RS(48, WG_10 ", " WG_R1(1) ", %20, %21, %22, %23", "{%24, %25, %26, %27}, %28", WG_D8(0), WG_D8(8), WG_D8(16))
WG_RS(64, WG_10 ", " WG_R1(1) ", " WG_R1(2) ", %30, %31", "{%32, %33, %34, %35}, %36", WG_D8(0), WG_D8(8), WG_D8(16),
      WG_D8(24))
WG_RS(80, WG_10 ", " WG_R1(1) ", " WG_R1(2) ", " WG_R1(3), "{%40, %41, %42, %43}, %44", WG_D8(0), WG_D8(8), WG_D8(16),
      WG_D8(24), WG_D8(32))
WG_RS(128, WG_10 ", " WG_R1(1) ", " WG_R1(2) ", " WG_R1(3) ", " WG_R1(4) ", " WG_R1(5) ", %60, %61, %62, %63",
      "{%64, %65, %66, %67}, %68", WG_D8(0), WG_D8(8), WG_D8(16), WG_D8(24), WG_D8(32), WG_D8(40), WG_D8(48), WG_D8(56))

// ---- NVFP4 Marlin decode

// One Marlin word -> d_i = bf16x2 {nibble i, nibble i + 4}, each E2M1 * 2^-126 placed as sign<<15 | (e1 e0 m)<<6:
// bit-identical to Marlin's dequant<bf16x2, kFE2M1f, true> on (q << 8) and q.
SGL_DEVICE void decode_fp4_word(uint32_t q, uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
  constexpr uint32_t kSign = 0x80008000u, kMag = 0x01C001C0u;
  d0 = ((q << 12) & kSign) | ((q << 6) & kMag);
  d1 = ((q << 8) & kSign) | ((q << 2) & kMag);
  d2 = ((q << 4) & kSign) | ((q >> 2) & kMag);
  d3 = (q & kSign) | ((q >> 6) & kMag);
}

// bf16x2 of bf16(silu(gate) * up) per half (silu_mul: silu_and_mul's arithmetic, bit for bit).
SGL_DEVICE uint32_t silu_mul2(uint32_t gate, uint32_t up) {
  const bf16x2_t g = *reinterpret_cast<bf16x2_t*>(&gate), u = *reinterpret_cast<bf16x2_t*>(&up);
  float h[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) h[i] = silu_mul(i ? __high2float(g) : __low2float(g), i ? __high2float(u) : __low2float(u));
  const bf16x2_t r = __floats2bfloat162_rn(h[0], h[1]);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// A fragment of one 16-column group from its code word (either layout): rows (n, n + 8) = this lane's columns,
// a = (row n, k lo), (row n+8, k lo), (row n, k hi), (row n+8, k hi), times the broadcast scales s_n = {s[n],
// s[n]} and s_n8 = {s[n+8], s[n+8]}. Every product is exact, as in Marlin's scale() (__hmul2).
template <bool kJobMajor>
SGL_DEVICE void decode_fragment(uint32_t q, uint32_t s_n, uint32_t s_n8, uint32_t (&a)[4]) {
  if constexpr (kJobMajor) {
    decode_word(q, a[0], a[1], a[2], a[3]);
  } else {
    decode_fp4_word(q, a[0], a[2], a[1], a[3]);
  }
  a[0] = hmul2_u32(a[0], s_n);
  a[1] = hmul2_u32(a[1], s_n8);
  a[2] = hmul2_u32(a[2], s_n);
  a[3] = hmul2_u32(a[3], s_n8);
}

// A lane's two code words of one k16 row (its fragments of the warp's two column groups).
SGL_DEVICE void load_codes(uint32_t addr, uint32_t (&q)[2]) {
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(q[0]), "=r"(q[1]) : "r"(addr));
}

SGL_DEVICE uint32_t load_word(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

// Shared-memory strides of one stage's codes / scales: Marlin rows hold all 4 tiles of a k16 row; job-major
// copies hold all the stage's k16 rows of a tile.
template <bool kJobMajor>
struct StageStrides {
  static constexpr int kWRow = kJobMajor ? kTileBytes : kTilesPerItem * kTileBytes;
  static constexpr int kWTile = kJobMajor ? kRows * kTileBytes : kTileBytes;
  static constexpr int kSRow = kJobMajor ? 64 : kBN;
  static constexpr int kSTile = kJobMajor ? kRows * 64 : 64;
};

// ---- scheduling

// Work item -> (active block, column chunk). Groups of kGroupBlocks blocks sweep all column chunks together; the
// block order rotates by one per chunk, so a CTA (every gridDim-th item) visits every block position of a group
// and not only the blocks of one size (an expert's last block is its small one).
SGL_DEVICE void map_item(int item, int n_active, int n_chunks, int& block, int& chunk) {
  const int per_group = kGroupBlocks * n_chunks;
  const int group = item / per_group;
  const int r = item - group * per_group;
  const int group_size = min(kGroupBlocks, n_active - group * kGroupBlocks);
  chunk = r / group_size;
  block = group * kGroupBlocks + (r - chunk * group_size + chunk) % group_size;
}

// Routes of a block: an expert's routes fill its blocks from the front (padding ids are >= num_valid), so the
// count is the first position that is not a route.
template <int kBM>
SGL_DEVICE int block_routes(const Params& p, int block) {
  const int32_t* ids = p.sorted_ids + block * kBM;
  int lo = 1, hi = kBM;  // an active block has a route at position 0
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (__ldg(ids + mid) < p.num_valid) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

// ---- roles

template <int kBM, bool kJobMajor>
SGL_DEVICE void producer(
    const Params& p,
    const ActMaps<kBM>* maps,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int first,
    int n_active,
    int n_chunks,
    int n_items,
    int k_stages,
    int passes) {
  using L = Layout<kBM>;
  const int k16_rows = p.k / 16;
  const int64_t w_row_bytes = static_cast<int64_t>(p.n) * 8;  // n/64 tiles x 512 B per 16-k row
  // Job-major: one piece per tile (the stage's kRows rows), the item's tiles k16_rows rows apart. Marlin: one
  // piece per k16 row (its 4 tiles).
  constexpr int kPieces = kJobMajor ? kTilesPerItem : kRows;
  constexpr int kWPiece = L::kWBytes / kPieces, kSPiece = L::kSBytes / kPieces;
  const int64_t w_step = kJobMajor ? static_cast<int64_t>(k16_rows) * kTileBytes : w_row_bytes;
  const int64_t s_step = kJobMajor ? static_cast<int64_t>(k16_rows) * 64 : static_cast<int64_t>(p.n);
  int stage = 0;
  uint32_t phase = 0;
  for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
    int block, chunk;
    map_item(item, n_active, n_chunks, block, chunk);
    block += first;
    const int expert = __ldg(p.expert_ids + block);
    const int boxes32 = (block_routes<kBM>(p, block) + 31) >> 5;  // the block's activation rows in 32-row steps
    const CUtensorMap* act_map = &maps->m[boxes32 - 1];
    // Stages of the item: every pass (GEMM1: gate columns, then up columns) walks K once over its 4 tiles.
    const uint8_t* w_src = nullptr;
    const uint8_t* s_src = nullptr;
    for (int ks = 0; ks < passes * k_stages; ++ks) {
      if (ks % k_stages == 0) {
        const int w_chunk = chunk + (ks / k_stages) * n_chunks;
        const int64_t jm_row = row_index(expert, p.n / 64, k16_rows, w_chunk * kTilesPerItem, 0);
        w_src = kJobMajor ? p.w + jm_row * kTileBytes : p.w + expert * (k16_rows * w_row_bytes) + w_chunk * (kBN * 8);
        s_src = kJobMajor ? p.s + jm_row * 64 : p.s + expert * (static_cast<int64_t>(k16_rows) * p.n) + w_chunk * kBN;
      }
      mbar_wait(&empty[stage], phase ^ 1);
      uint8_t* st = smem + stage * L::kStageBytes;
      mbar_arrive_expect_tx(&full[stage], kBoxes * boxes32 * (32 * 128) + L::kWBytes + L::kSBytes);
      // Rolled loops: the producer is one thread with a small register budget.
#pragma unroll 1
      for (int b = 0; b < kBoxes; ++b)
        tma_load_2d(st + b * L::kBoxBytes, act_map, (ks % k_stages * kBoxes + b) * 64, block * kBM, &full[stage]);
      const uint8_t* w = w_src;
      const uint8_t* s = s_src;
#pragma unroll 1
      for (int t = 0; t < kPieces; ++t) {
        bulk_copy(st + L::kActBytes + t * kWPiece, w, kWPiece, &full[stage]);
        bulk_copy(st + L::kActBytes + L::kWBytes + t * kSPiece, s, kSPiece, &full[stage]);
        w += w_step;
        s += s_step;
      }
      // Job-major pieces continue in place at the next stage; the Marlin loop walked the stage's rows.
      w_src = kJobMajor ? w_src + kWPiece : w;
      s_src = kJobMajor ? s_src + kSPiece : s;
      if (++stage == L::kStages) {
        stage = 0;
        phase ^= 1;
      }
    }
  }
}

// One work item with wgmma N = kN routes: GEMM2 one pass, GEMM1 two (gate, up). acc / frag: the consumer's
// accumulators [column group][kBM / 2] and A operands [buffer][k16 row][column group][register] of two
// consecutive commit groups. A warp owns two 16-column groups of a tile; a lane's code word is its 16 x 16 A fragment
// (Marlin layout: word lane*4 + j of a tile row = columns 16j + lane/4 and +8 at k = 2(lane%4) + {0, 1, 8, 9}; lane
// l's 8 scale bytes at 8*(l/4), bytes {0,2} / {1,3} / {4,6} / {5,7} = the (n, n+8) pairs of column groups 0..3).
template <int kN, int kBM, bool kOutByRoute, bool kJobMajor>
SGL_DEVICE void consume_item(
    const Params& p,
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    int& stage,
    uint32_t& phase,
    int block,
    int chunk,
    int k_stages,
    int warp,
    int lane,
    float (&acc)[2][kBM / 2],
    uint32_t (&frag)[2][rows_per_group(kBM)][2][4]) {
  using L = Layout<kBM>;
  using S = StageStrides<kJobMajor>;
  constexpr int kAcc = kN / 2;  // fp32 accumulators per thread for one m64 x kN product
  constexpr int kR = rows_per_group(kBM);
  static_assert(kRows % (2 * kR) == 0, "an even number of commit groups per stage: the A buffers alternate");
  const int tile = warp >> 1;     // this warp's Marlin tile within the item
  const int j0 = 2 * (warp & 1);  // its two column groups: j0 (first wgmma) and j0 + 1 (second)
  const uint32_t smem0 = smem_u32(smem);
  const uint32_t w_off = L::kActBytes + tile * S::kWTile + lane * 16 + j0 * 4;
  const uint32_t s_off = L::kActBytes + L::kWBytes + tile * S::kSTile + (lane >> 2) * 8 + j0 * 2;
  const int g = lane >> 2, t4 = lane & 3, odd = g & 1;
  const int expert = __ldg(p.expert_ids + block);
  const uint32_t gs_bits = __ldg(p.gs + expert);
  const bf16x2_t gs2 = __bfloat162bfloat162(*reinterpret_cast<const bf16_t*>(&gs_bits));
  const uint32_t gs_u = *reinterpret_cast<const uint32_t*>(&gs2);
  // GEMM1 keeps the gate values between its passes in registers when they fit, else in C (read back from L2).
  constexpr bool kGateRegs = !kOutByRoute && kN <= 64;
  uint32_t gate[2][kGateRegs ? kN / 4 : 1];

#pragma unroll
  for (int pass = 0; pass < (kOutByRoute ? 1 : 2); ++pass) {
    // Accumulators start at zero and every wgmma accumulates (scale-d = 1).
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int x = 0; x < kAcc; ++x) acc[m][x] = 0.f;
    int last = -1;
    for (int ks = 0; ks < k_stages; ++ks) {
      mbar_wait(&full[stage], phase);
      const uint32_t st = smem0 + stage * L::kStageBytes;
      // A commit group's code words are loaded one group ahead (the stage's first group right here): the load
      // latency passes under the previous group's wgmmas, and the compiler can decode the next group before it
      // waits for them. Scale words go in batches of 4 k16 rows: the 4 lanes of a column group would all prepare
      // the same pair, so lane t4 loads and prepares row 4m + t4 and row r takes its words from lane r & 3.
      uint32_t q[kR][2], sw[4];
#pragma unroll
      for (int rr = 0; rr < kR; ++rr) load_codes(st + w_off + rr * S::kWRow, q[rr]);
      uint32_t sq = load_word(st + s_off + t4 * S::kSRow);
#pragma unroll
      for (int gi = 0; gi < kRows / kR; ++gi) {
        const int buf = gi & 1;
        uint64_t desc[kR];
#pragma unroll
        for (int rr = 0; rr < kR; ++rr) {
          const int r = gi * kR + rr;
          if (r % 4 == 0) {  // broadcast pairs {s[n], s[n]}, {s[n+8], s[n+8]} of the warp's two column groups
            uint32_t sp[2];
            decode_scales(sq, sp[0], sp[1]);
#pragma unroll
            for (int x = 0; x < 4; ++x) sw[x] = __byte_perm(sp[x >> 1], 0, x & 1 ? 0x3232 : 0x1010);
          }
          uint32_t sr[4];
#pragma unroll
          for (int x = 0; x < 4; ++x) sr[x] = __shfl_sync(0xffffffffu, sw[x], (lane & ~3) | (r & 3));
          decode_fragment<kJobMajor>(q[rr][0], sr[0], sr[1], frag[buf][rr][0]);
          decode_fragment<kJobMajor>(q[rr][1], sr[2], sr[3], frag[buf][rr][1]);
          desc[rr] = make_desc_sw128(st + (r / 4) * L::kBoxBytes + (r % 4) * 32);
        }
        if (gi + 1 < kRows / kR) {
#pragma unroll
          for (int rr = 0; rr < kR; ++rr) {
            const int r = (gi + 1) * kR + rr;
            load_codes(st + w_off + r * S::kWRow, q[rr]);
            if (r % 4 == 0) sq = load_word(st + s_off + (r + t4) * S::kSRow);
          }
        }
#pragma unroll
        for (int rr = 0; rr < kR; ++rr) {
#pragma unroll
          for (int x = 0; x < 8; ++x) fence_operand(frag[buf][rr][x >> 2][x & 3]);
          fence_operand(desc[rr]);
        }
        wgmma_fence();
#pragma unroll
        for (int rr = 0; rr < kR; ++rr) {
          wgmma_rs<kN>(acc[0], frag[buf][rr][0], desc[rr]);
          wgmma_rs<kN>(acc[1], frag[buf][rr][1], desc[rr]);
        }
        wgmma_commit();
        wgmma_wait<1>();  // the previous group is done: its A registers are free
#pragma unroll
        for (int rr = 0; rr < kR; ++rr)
#pragma unroll
          for (int x = 0; x < 8; ++x) fence_operand(frag[buf ^ 1][rr][x >> 2][x & 3]);
        // After the stage's first group every wgmma that read the previous stage is done (only the group just
        // committed may be pending): the producer refills that stage while this one runs.
        if (gi == 0) mbar_arrive_if(&empty[last], (lane == 0) & (ks > 0));
      }
      last = stage;
      if (++stage == L::kStages) {
        stage = 0;
        phase ^= 1;
      }
    }
    // Route id of each position this thread stores (position block * kBM + 8i + 2*t4 + odd), loaded under the last
    // wgmma group.
    int row_id[kN / 8];
#pragma unroll
    for (int i = 0; i < kN / 8; ++i) row_id[i] = __ldg(p.sorted_ids + block * kBM + 8 * i + 2 * t4 + odd);
    wgmma_wait<0>();
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int x = 0; x < kAcc; ++x) fence_operand(acc[m][x]);
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[last]);

    // Epilogue, Marlin's write(): bf16(acc), then * bf16 global scale (both round to nearest even). The
    // accumulator holds (column n / n+8, positions 2*t4 / 2*t4+1) per 8-position block; one shuffle with the
    // neighbouring column pairs it so each thread stores two adjacent columns of one position. GEMM1 keeps the
    // gate values (pass 0) and stores bf16(silu(gate) * up) (pass 1).
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int col = chunk * kBN + tile * 64 + 16 * (j0 + m) + g - odd;
#pragma unroll
      for (int i = 0; i < kN / 8; ++i) {
        const bf16x2_t lo_b = __floats2bfloat162_rn(acc[m][4 * i + 0], acc[m][4 * i + 1]);
        const bf16x2_t hi_b = __floats2bfloat162_rn(acc[m][4 * i + 2], acc[m][4 * i + 3]);
        const uint32_t lo = hmul2_u32(*reinterpret_cast<const uint32_t*>(&lo_b), gs_u);  // column n
        const uint32_t hi = hmul2_u32(*reinterpret_cast<const uint32_t*>(&hi_b), gs_u);  // column n + 8
        const uint32_t lo_x = __shfl_xor_sync(0xffffffffu, lo, 4);
        const uint32_t hi_x = __shfl_xor_sync(0xffffffffu, hi, 4);
        const uint32_t out_lo = odd ? __byte_perm(lo_x, lo, 0x7632) : __byte_perm(lo, lo_x, 0x5410);
        const uint32_t out_hi = odd ? __byte_perm(hi_x, hi, 0x7632) : __byte_perm(hi, hi_x, 0x5410);
        const int id = row_id[i];
        if constexpr (kGateRegs) {
          if (pass == 0) {
            gate[m][2 * i] = out_lo;
            gate[m][2 * i + 1] = out_hi;
            continue;
          }
        }
        if (id < p.num_valid) {
          const int64_t row = kOutByRoute ? id : static_cast<int64_t>(block) * kBM + 8 * i + 2 * t4 + odd;
          uint32_t* dst = reinterpret_cast<uint32_t*>(p.c + row * (kOutByRoute ? p.n : p.n / 2) + col);
          if constexpr (kGateRegs) {
            dst[0] = silu_mul2(gate[m][2 * i], out_lo);
            dst[4] = silu_mul2(gate[m][2 * i + 1], out_hi);
          } else {
            dst[0] = pass ? silu_mul2(dst[0], out_lo) : out_lo;
            dst[4] = pass ? silu_mul2(dst[4], out_hi) : out_hi;
          }
        }
      }
    }
  }
}

// Runs the item at the smallest size of the list that holds the block's routes (the last size is the block).
template <int kBM, bool kOutByRoute, bool kJobMajor, int kN, int... kRest, typename... Args>
SGL_DEVICE void consume_by_size(Sizes<kN, kRest...>, int routes, Args&&... args) {
  if constexpr (sizeof...(kRest) > 0) {
    if (routes > kN) {
      consume_by_size<kBM, kOutByRoute, kJobMajor>(Sizes<kRest...>{}, routes, args...);
      return;
    }
  }
  consume_item<kN, kBM, kOutByRoute, kJobMajor>(args...);
}

// Three warpgroups: registers are handed out per warpgroup, so the producer warpgroup gives most of its share to
// the two consumer warpgroups (setmaxnreg), which hold 2 x kBM/2 fp32 accumulators and the A buffers.
template <int kBM, bool kOutByRoute, bool kJobMajor>
__global__ void __launch_bounds__(kThreads, 1)
    nvfp4_marlin_moe_wgmma_kernel(const __grid_constant__ Params p, const __grid_constant__ ActMaps<kBM> maps) {
  using L = Layout<kBM>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t{1023});
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::kBarOff);
  uint64_t* empty = full + L::kStages;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  if (threadIdx.x == 0) {
#pragma unroll
    for (int s = 0; s < L::kStages; ++s) {
      mbar_init(&full[s], 1);  // the producer's expect_tx arrival; the bytes complete the phase
      mbar_init(&empty[s], kConsumerWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int first = __ldg(p.num_post + 1);  // the blocks of other ranks' routes come first
  const int n_active = max(min(__ldg(p.num_post) / kBM, p.max_blocks) - first, 0);
  constexpr int kPasses = kOutByRoute ? 1 : 2;  // GEMM1: gate columns, then up columns
  const int n_chunks = p.n / (kPasses * kBN);
  const int n_items = n_active * n_chunks;
  const int k_stages = p.k / kBK;
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(kProducerRegs));
    if (warp == kProducerWarp && lane == 0) {
      producer<kBM, kJobMajor>(p, &maps, smem, full, empty, first, n_active, n_chunks, n_items, k_stages, kPasses);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(kConsumerRegs));
    float acc[2][kBM / 2];
    uint32_t frag[2][rows_per_group(kBM)][2][4];
#pragma unroll
    for (int x = 0; x < 16 * rows_per_group(kBM); ++x) frag[x & 1][x >> 4][(x >> 1) & 1][(x >> 2) & 3] = 0;
    int stage = 0;
    uint32_t phase = 0;
    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
      int block, chunk;
      map_item(item, n_active, n_chunks, block, chunk);
      block += first;
      consume_by_size<kBM, kOutByRoute, kJobMajor>(typename ItemSizes<kBM>::type{}, block_routes<kBM>(p, block), p,
                                                   smem, full, empty, stage, phase, block, chunk, k_stages, warp, lane,
                                                   acc, frag);
    }
  }
}

// ---- route table and GEMM1 input

// The table of the routes with ids in [0, n_exp) as moe_align_block_size lays out their blocks (experts in order, an
// expert's routes in route order, padded with id num_routes; num_post = [padded routes, 0]: no blocks for other ranks'
// routes) and A[p] = X[sorted_ids[p] / top_k]. Every CTA counts all routes (no CTA waits for another), then places
// its slice's routes and copies their rows, and writes the padding and expert_ids of experts blockIdx.x + i*gridDim.x.
constexpr int kTableWarps = 16;

__global__ void __launch_bounds__(kTableWarps * 32) route_table_gather_kernel(
    const int32_t* __restrict__ ids,
    const int4* __restrict__ x,
    int4* __restrict__ a,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_post,
    int64_t row_vecs,
    int num_routes,
    int top_k,
    int block_m,
    int n_exp) {
  // Routes per expert: row 0 before this CTA's slice, row 1 after it, row 2 + w in warp w's part of it.
  extern __shared__ int cnt[];
  __shared__ int total;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int slice = (num_routes + gridDim.x - 1) / gridDim.x, part = (slice + kTableWarps - 1) / kTableWarps;
  const int r0 = blockIdx.x * slice, r1 = min(r0 + slice, num_routes);
  for (int i = threadIdx.x; i < (kTableWarps + 2) * n_exp; i += blockDim.x)
    cnt[i] = 0;
  __syncthreads();
  const auto count = [&](int r, int e) {
    if (static_cast<unsigned>(e) < n_exp)
      atomicAdd(&cnt[(r < r0 ? 0 : r >= r1 ? 1 : 2 + (r - r0) / part) * n_exp + e], 1);
  };
  // 16 B loads, 4 in flight per thread (ids is 16 B aligned when it comes from an allocation), then the tail.
  const int n4 = reinterpret_cast<uintptr_t>(ids) % 16 ? 0 : num_routes / 4;
  for (int i0 = threadIdx.x; i0 < n4; i0 += 4 * blockDim.x) {
    int4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (i0 + j * blockDim.x < n4) v[j] = __ldg(reinterpret_cast<const int4*>(ids) + i0 + j * blockDim.x);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = 4 * (i0 + j * blockDim.x);
      if (r < 4 * n4) {
        count(r, v[j].x);
        count(r + 1, v[j].y);
        count(r + 2, v[j].z);
        count(r + 3, v[j].w);
      }
    }
  }
  for (int r = 4 * n4 + threadIdx.x; r < num_routes; r += blockDim.x)
    count(r, __ldg(ids + r));
  __syncthreads();
  // Expert e starts after the padded routes of experts < e; row 0 becomes that start, row 1 the expert's routes,
  // row 2 + w the position of warp w's first route of e.
  if (warp == 0) {
    int base = 0;
    for (int e = lane; e - lane < n_exp; e += 32) {
      int n = 0;
      for (int row = 0; e < n_exp && row < kTableWarps + 2; ++row)
        n += cnt[row * n_exp + e];
      const int padded = (n + block_m - 1) / block_m * block_m;
      int end = padded;
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(~0u, end, d);
        if (lane >= d) end += v;
      }
      if (e < n_exp) {
        int pos = base + end - padded + cnt[e];
        for (int w = 2; w < kTableWarps + 2; ++w) {
          const int c = cnt[w * n_exp + e];
          cnt[w * n_exp + e] = pos;
          pos += c;
        }
        cnt[e] = base + end - padded;
        cnt[n_exp + e] = n;
      }
      base += __shfl_sync(~0u, end, 31);
    }
    if (lane == 0) total = base;
  }
  __syncthreads();
  for (int e = blockIdx.x; e < n_exp; e += gridDim.x) {
    const int start = cnt[e], end = start + (cnt[n_exp + e] + block_m - 1) / block_m * block_m;
    for (int i = start + cnt[n_exp + e] + threadIdx.x; i < end; i += blockDim.x)
      sorted_ids[i] = num_routes;
    for (int b = start / block_m + threadIdx.x; b < end / block_m; b += blockDim.x)
      expert_ids[b] = e;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    num_post[0] = total;
    num_post[1] = 0;
  }
  // The warp's routes in route order (equal experts ranked by lane), then their rows: a warp per row, 16 B per lane.
  int* next = cnt + (2 + warp) * n_exp;
  const int q1 = min(r0 + (warp + 1) * part, r1);
  for (int q = r0 + warp * part; q < q1; q += 32) {
    const int r = q + lane, e = r < q1 ? __ldg(ids + r) : -1;
    const bool mine = static_cast<unsigned>(e) < n_exp;
    const unsigned same = __match_any_sync(~0u, mine ? e : -1), below = same & ((1u << lane) - 1);
    const int pos = mine ? next[e] + __popc(below) : 0;
    __syncwarp();
    if (mine && below == 0) next[e] += __popc(same);
    __syncwarp();
    if (mine) sorted_ids[pos] = r;
    for (unsigned todo = __ballot_sync(~0u, mine); todo != 0; todo &= todo - 1) {
      const int src = __ffs(todo) - 1;
      const int4* from = x + __shfl_sync(~0u, r, src) / top_k * row_vecs;
      int4* to = a + __shfl_sync(~0u, pos, src) * row_vecs;
      for (int v = lane; v < row_vecs; v += 16 * 32) {  // 16 loads in flight: a whole 8 KB row
        int4 buf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (v + 32 * j < row_vecs) buf[j] = __ldg(from + v + 32 * j);
#pragma unroll
        for (int j = 0; j < 16; ++j)
          if (v + 32 * j < row_vecs) to[v + 32 * j] = buf[j];
      }
    }
  }
}

// ---- host

// 2-D tensor map over a [rows, k] bf16 tensor: one box = 64 bf16 of k x box_rows rows, 128 B swizzle.
inline CUtensorMap make_tile_map(const void* base, int64_t rows, int64_t k, int box_rows) {
  return make_tensor_map_2d(
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, base, k, rows, 2 * k, 64, box_rows, CU_TENSOR_MAP_SWIZZLE_128B);
}

template <int kBM, bool kOutByRoute, bool kJobMajor = false>
struct Nvfp4MarlinMoeWgmma {
  static_assert(kBM == 32 || kBM == 64 || kBM == 128, "route block must be 32, 64 or 128");
  using L = Layout<kBM>;
  static constexpr auto kernel = nvfp4_marlin_moe_wgmma_kernel<kBM, kOutByRoute, kJobMajor>;

  // a [positions, k] bf16 in table order; c [positions, n / 2] (GEMM1: h by position) or [num_valid, n] (GEMM2: y
  // by route id) bf16; w [experts, k/16, 2n] int32 codes, s [experts, k/16, n] one-byte processed scales (both
  // job-major when kJobMajor); gs [experts] bf16; sorted_ids / expert_ids / num_post: a route table for kBM
  // (num_post = [padded routes, inactive blocks]).
  static void run(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView c,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView s,
      const tvm::ffi::TensorView gs,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post,
      int64_t num_valid) {
    using namespace host;

    auto pos_ = SymbolicSize{"positions"};
    auto rows_ = SymbolicSize{"c_rows"};
    auto cols_ = SymbolicSize{"c_cols"};
    auto k_ = SymbolicSize{"k"};
    auto n_ = SymbolicSize{"n"};
    auto e_ = SymbolicSize{"experts"};
    auto k16_ = SymbolicSize{"k16"};
    auto n2_ = SymbolicSize{"n_words"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({pos_, k_}).with_dtype<bf16_t>().with_device(device).verify(a);
    TensorMatcher({rows_, cols_}).with_dtype<bf16_t>().with_device(device).verify(c);
    TensorMatcher({e_, k16_, n2_}).with_dtype<int32_t>().with_device(device).verify(w);
    TensorMatcher({e_, k16_, n_}).with_device(device).verify(s);
    TensorMatcher({e_}).with_dtype<bf16_t>().with_device(device).verify(gs);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_post);

    const int64_t positions = pos_.unwrap(), c_rows = rows_.unwrap();
    const int64_t k = k_.unwrap(), n = n_.unwrap();
    RuntimeCheck(s.dtype().bits == 8, "scales must be one byte each (processed E4M3)");
    RuntimeCheck(k % kBK == 0 && k16_.unwrap() == k / 16, "k must be a multiple of 256 and match the weights");
    constexpr int kPasses = kOutByRoute ? 1 : 2;
    RuntimeCheck(n % (kPasses * kBN) == 0 && n2_.unwrap() == 2 * n, "n must be whole work items and match the weights");
    RuntimeCheck(num_valid > 0 && num_valid < (int64_t{1} << 31), "num_valid out of range");
    RuntimeCheck(c_rows == (kOutByRoute ? num_valid : positions) && cols_.unwrap() * kPasses == n, "c shape");
    RuntimeCheck(num_post.size(0) >= 2, "num_post must be [padded routes, inactive blocks]");
    const int64_t max_blocks =
        std::min<int64_t>({expert_ids.size(0), sorted_ids.size(0) / kBM, positions / kBM});
    if (max_blocks == 0) return;

    const auto params = Params{
        .w = static_cast<const uint8_t*>(w.data_ptr()),
        .s = static_cast<const uint8_t*>(s.data_ptr()),
        .gs = static_cast<const uint16_t*>(gs.data_ptr()),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .num_post = static_cast<const int32_t*>(num_post.data_ptr()),
        .c = static_cast<bf16_t*>(c.data_ptr()),
        .num_valid = static_cast<int>(num_valid),
        .n = static_cast<int>(n),
        .k = static_cast<int>(k),
        .max_blocks = static_cast<int>(max_blocks),
    };
    ActMaps<kBM> maps;
    for (int j = 0; j < kBM / 32; ++j) maps.m[j] = make_tile_map(a.data_ptr(), positions, k, 32 * (j + 1));

    const DLDevice dl_device = device.unwrap();
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::kAlloc));
    LaunchKernel(dim3(sms), dim3(kThreads), dl_device, L::kAlloc)(kernel, params, maps);
  }
};

// route_table_gather_kernel's table = [sorted_ids (positions), expert_ids (positions / block_m), num_post (2)] of
// the routes in topk_ids [tokens, top_k] whose ids are in [0, experts), and a = their rows of x.
struct RouteTableGather {
  static void run(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView table,
      int64_t experts,
      int64_t block_m) {
    using namespace host;
    auto tokens_ = SymbolicSize{"tokens"};
    auto top_k_ = SymbolicSize{"top_k"};
    auto k_ = SymbolicSize{"k"};
    auto pos_ = SymbolicSize{"positions"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({tokens_, top_k_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({tokens_, k_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({pos_, k_}).with_dtype<bf16_t>().with_device(device).verify(a);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(table);
    const int64_t routes = tokens_.unwrap() * top_k_.unwrap(), positions = pos_.unwrap();
    int32_t* const sorted_ids = static_cast<int32_t*>(table.data_ptr());
    RuntimeCheck(experts >= 1 && experts <= 2048 && block_m >= 1, "bad experts / block_m");
    RuntimeCheck(  // an expert pads at most block_m - 1 routes
        positions >= routes + experts * (block_m - 1) && positions < (int64_t{1} << 31) &&
            table.size(0) == positions + positions / block_m + 2,
        "route table buffers too small");
    RuntimeCheck(
        k_.unwrap() % 8 == 0 &&
            (reinterpret_cast<uintptr_t>(x.data_ptr()) | reinterpret_cast<uintptr_t>(a.data_ptr())) % 16 == 0,
        "rows must be 16 B aligned");
    const DLDevice dl_device = device.unwrap();
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
    const int smem = (kTableWarps + 2) * static_cast<int>(experts) * 4;
    if (smem > 48 * 1024) {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(route_table_gather_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    }
    LaunchKernel(dim3(std::clamp<int64_t>((routes + 31) / 32, 1, sms)), dim3(kTableWarps * 32), dl_device, smem)(
        route_table_gather_kernel,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        static_cast<const int4*>(x.data_ptr()),
        static_cast<int4*>(a.data_ptr()),
        sorted_ids,
        sorted_ids + positions,
        sorted_ids + positions + positions / block_m,
        k_.unwrap() / 8,
        static_cast<int>(routes),
        static_cast<int>(top_k_.unwrap()),
        static_cast<int>(block_m),
        static_cast<int>(experts));
  }
};

}  // namespace nvfp4_moe_wgmma

}  // namespace sglang
