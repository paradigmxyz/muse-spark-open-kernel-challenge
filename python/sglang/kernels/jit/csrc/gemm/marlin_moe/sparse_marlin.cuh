// Sparse routed projections with the stock Marlin weight and scale layout.
// The K stripes and FP32 merge tree correspond to the stock launch geometry.
#pragma once
#include <cuda.h>
#include <cudaTypedefs.h>
#include <climits>
#include <cstdint>
// Included after marlin_template.h, which defines the stock dequantizers.
#include <sgl_kernel/utils.cuh>

namespace sglang::sparse_marlin {
using namespace device::marlin;

using device::marlin_moe::decode_nvfp4_scales;
using device::marlin_moe::decode_nvfp4_word;

struct Projection {
  const bf16_t* input;
  const uint4* weights;
  const uint2* scales;
  const bf16_t* global_scales;
  bf16_t* output;
  const int* sorted;
  const int* experts;
  const int* counts;
  int routes, fanout, width, k, tile_m, tile_n, grid;
};

// A pair of tensor maps moves a 64-by-128 Marlin weight panel and its block scales.
struct TensorMaps {
  CUtensorMap weights;
  CUtensorMap scales;
};
struct alignas(128) WeightStage {
  uint4 weights[4][64];
  uint2 scales[4][16];
  alignas(16) bf16_t input[2][8][64];
};
constexpr int stages = 3;
struct alignas(128) Transfer {
  WeightStage values[stages];
  uint64_t full[stages];
  uint64_t empty[stages];
  // Nonfinal K stripes are infrequent. A lane owns exactly one cell per
  // accumulator here, so crossing a native split needs no block rendezvous.
  float carry[2][2][4][128];
};

__device__ __forceinline__ uint32_t shared_address(const void* address) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(address));
}
// Mark this action as a single issuer within a converged producer warp.
__device__ __forceinline__ bool elected_lane() {
  uint32_t leader;
  asm volatile("{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }" : "=r"(leader));
  return leader != 0;
}
__device__ __forceinline__ void init_bar(uint64_t* address, int arrivals) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::
               "r"(shared_address(address)), "r"(arrivals) : "memory");
}
__device__ __forceinline__ void invalidate_bar(uint64_t* address) {
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(shared_address(address)) : "memory");
}
__device__ __forceinline__ void expect_bytes(uint64_t* address, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::
               "r"(shared_address(address)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void free_stage(uint64_t* address) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::
               "r"(shared_address(address)) : "memory");
}
__device__ __forceinline__ void await_stage(uint64_t* address, int phase) {
  asm volatile("{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 "
               "p, [%0], %1; @!p bra.uni WAIT; }" ::
               "r"(shared_address(address)), "r"(phase) : "memory");
}
__device__ __forceinline__ void publish_bars() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void copy_panel(void* dest, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];" ::
               "r"(shared_address(dest)), "l"(map), "r"(x), "r"(y), "r"(shared_address(bar)) : "memory");
}

__device__ __forceinline__ void copy_input(void* dest, const void* source, bool live) {
  const int bytes = live ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
               "r"(shared_address(dest)), "l"(source), "r"(bytes) : "memory");
}
__device__ __forceinline__ void input_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(shared_address(bar)) : "memory");
}
// Every consumer lane orders its shared reads before the producer may
// reuse this stage with an asynchronous tensor copy.
__device__ __forceinline__ void finish_shared_reads() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void matrix_input(const bf16_t* row, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(shared_address(row)) : "memory");
}
template <int Groups>
__device__ __forceinline__ void produce(
    const Projection& p, const TensorMaps& maps, Transfer& pipe, int expert,
    int base, int ktiles, int stripe_len, int n_shift, int origin, const int (&routes)[Groups]) {
  const int lane = threadIdx.x % 32;
  const bool leader = elected_lane();
  int row[Groups][2];
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int r = __shfl_sync(0xffffffff, routes[g], 4 * (half * 4 + lane / 8));
      row[g][half] = unsigned(r) < unsigned(p.routes) ? r / p.fanout : -1;
    }
  }
  int sequence = origin;
  for (int stop = ktiles; stop > 0;) {
    const int stripe = (base + stop - 1) / stripe_len;
    const int start = max(0, stripe * stripe_len - base);
    for (int it = start; it < stop; ++it, ++sequence) {
      const int slot = sequence % stages;
      const int parity = (sequence / stages) & 1;
      if (leader && sequence >= stages) await_stage(&pipe.empty[slot], parity ^ 1);
      __syncwarp();
      uint64_t* full = &pipe.full[slot];
      if (leader) {
        expect_bytes(full, sizeof(pipe.values[slot].weights) + sizeof(pipe.values[slot].scales));
        const int n0 = blockIdx.x * 128 + n_shift, y = expert * (p.k / 16) + 4 * it;
        copy_panel(pipe.values[slot].weights, &maps.weights, n0, y, full);
        copy_panel(pipe.values[slot].scales, &maps.scales, n0 / 8, y, full);
      }
#pragma unroll
      for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int r = row[g][half], off = (lane % 8) * 8;
          const bf16_t* source = p.input + int64_t(max(r, 0)) * p.k + it * 64 + off;
          const int local_row = half * 4 + lane / 8;
          const int destination = off ^ (local_row * 8);
          copy_input(&pipe.values[slot].input[g][local_row][destination], source, r >= 0);
        }
      }
      input_arrive(full);
    }
    stop = start;
  }
}

__device__ __forceinline__ void product(float (&out)[4], uint32_t w0, uint32_t w1, uint32_t w2,
                                        uint32_t w3, uint32_t x0, uint32_t x1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
               : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(x0), "r"(x1));
}

// Compile Marlin with its normal flags. Match the independent stock activation
// module's fast-math instruction sequence only at the BF16 activation boundary.
__device__ __forceinline__ bf16_t gate_product(bf16_t gate, bf16_t up) {
  float result;
  const float x = __bfloat162float(gate), u = __bfloat162float(up);
  asm("{ .reg .f32 t; mul.ftz.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
      "add.ftz.f32 t, t, 0f3F800000; div.approx.ftz.f32 t, %1, t; "
      "mul.ftz.f32 %0, %2, t; }" : "=f"(result) : "f"(x), "f"(u));
  return __float2bfloat16_rn(result);
}

enum class OutputMode { kProjection, kSaveGate, kActivate };
template <int Cohorts, int Groups, OutputMode Mode>
__device__ __forceinline__ void project_octets(
    const Projection& p, int expert, int block, const int (&routes)[Groups], int stripe_len,
    const TensorMaps& maps, Transfer& pipe, __nv_bfloat162* gates, int& origin) {
  static_assert(Cohorts == 2);
  const int n_shift = Mode == OutputMode::kActivate ? p.width / 2 : 0;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  // Each eight-lane group owns two rows of the MMA output fragment.
  // Exchange these rows between paired warps so each 64-bit weight load
  // uses both halves of the sixteen-byte Marlin words across a bank wave.
  const int panel = warp / 2, side = (warp % 2) ^ ((lane >> 3) & 1);
  const int n0 = blockIdx.x * 128 + (panel * 2 + side) * 32 + n_shift;
  const int ktiles = p.k / (32 * Cohorts);
  const int tile = block * (p.width / p.tile_n) + (blockIdx.x * 128 + n_shift) / p.tile_n;
  const int base = tile * ktiles;
  if (warp == 4) {
    produce(p, maps, pipe, expert, base, ktiles, stripe_len, n_shift, origin, routes);
  } else {
    int sequence = origin;
    for (int stop = ktiles; stop > 0;) {
      const int stripe = (base + stop - 1) / stripe_len;
      const int start = max(0, stripe * stripe_len - base);
      float partial[2][Groups][2][4] = {};
      for (int it = start; it < stop; ++it, ++sequence) {
        const int slot = sequence % stages;
        await_stage(&pipe.full[slot], (sequence / stages) & 1);
        uint32_t activations[Groups][2][4];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
          const int row = lane % 8, segment = lane / 8;
          const bf16_t* x = pipe.values[slot].input[g][row];
          matrix_input(x + 8 * (row ^ segment), activations[g][0]);
          matrix_input(x + 8 * (row ^ (segment + 4)), activations[g][1]);
        }
#pragma unroll
        for (int phase = 0; phase < 4; ++phase) {
          // Marlin packs four 16-output words per lane. Each warp owns two.
          const uint2 packed = reinterpret_cast<const uint2*>(
              &pipe.values[slot].weights[phase][panel * 32 + lane])[side];
          const auto* scale_pair = &pipe.values[slot].scales[phase][panel * 8 + lane / 4];
          const uint32_t scale_codes = reinterpret_cast<const uint32_t*>(scale_pair)[side];
          __nv_bfloat162 scales[2];
          decode_nvfp4_scales(scale_codes, reinterpret_cast<uint32_t*>(scales));
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const uint32_t q = j == 0 ? packed.x : packed.y;
            __nv_bfloat162 b[4];
            decode_nvfp4_word(q, reinterpret_cast<uint32_t*>(b), reinterpret_cast<uint32_t*>(b + 2));
            const auto lo = __low2bfloat162(scales[j]), hi = __high2bfloat162(scales[j]);
            b[0] = __hmul2(b[0], lo);
            b[1] = __hmul2(b[1], lo);
            b[2] = __hmul2(b[2], hi);
            b[3] = __hmul2(b[3], hi);
            const auto* v = reinterpret_cast<const uint32_t*>(b);
#pragma unroll
            for (int g = 0; g < Groups; ++g)
              product(partial[phase % 2][g][j], v[0], v[2], v[1], v[3],
                      activations[g][phase / 2][2 * (phase % 2)],
                      activations[g][phase / 2][2 * (phase % 2) + 1]);
          }
        }
        finish_shared_reads();
        __syncwarp();
        if (lane == 0) free_stage(&pipe.empty[slot]);
      }
      auto native_sum = [&](int g, int j, int f) {
        const float value = __fadd_rn(partial[0][g][j][f], partial[1][g][j][f]);
        return stop == ktiles ? value : __fadd_rn(value, pipe.carry[g][j][f][threadIdx.x]);
      };
      if (start != 0) {
#pragma unroll
        for (int g = 0; g < Groups; ++g)
#pragma unroll
          for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f)
              pipe.carry[g][j][f][threadIdx.x] = native_sum(g, j, f);
      } else {
        const bf16_t scale = p.global_scales[expert];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
          for (int row = 0; row < 2; ++row) {
            const int dest = __shfl_sync(0xffffffff, routes[g], 4 * (2 * (lane % 4) + row));
            if (unsigned(dest) < unsigned(p.routes)) {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int col = n0 + 16 * j + lane / 4;
                const bf16_t lo = __hmul(__float2bfloat16_rn(native_sum(g, j, row)), scale);
                const bf16_t hi = __hmul(__float2bfloat16_rn(native_sum(g, j, row + 2)), scale);
                if constexpr (Mode == OutputMode::kProjection) {
                  bf16_t* out = p.output + int64_t(dest) * p.width + col;
                  out[0] = lo;
                  out[8] = hi;
                } else if constexpr (Mode == OutputMode::kSaveGate) {
                  gates[((g * 2 + j) * 2 + row) * 128 + threadIdx.x] = __halves2bfloat162(lo, hi);
                } else {
                  bf16_t* out = p.output + int64_t(dest) * (p.width / 2) + col - n_shift;
                  const auto pair = gates[((g * 2 + j) * 2 + row) * 128 + threadIdx.x];
                  out[0] = gate_product(__low2bfloat16(pair), lo);
                  out[8] = gate_product(__high2bfloat16(pair), hi);
                }
              }
            }
          }
        }
      }
      stop = start;
    }
  }

  // The next projection continues the same ring. All lanes take the same
  // live-group branches. Keep the initial empty-stage shortcut exclusive to
  // the first pass, including projections with fewer K tiles than stages.
  origin += ktiles;
  if (origin >= 2 * stages) origin = 2 * stages + origin % (2 * stages);
}

template <int Cohorts, int Groups, bool FuseGate>
__device__ __forceinline__ void write_group(
    const Projection& p, int expert, int block, const int (&route)[Groups], int stripe,
    const TensorMaps& maps, Transfer& pipe, __nv_bfloat162* gates, int& origin) {
  if constexpr (FuseGate) {
    project_octets<Cohorts, Groups, OutputMode::kSaveGate>(p, expert, block, route, stripe, maps, pipe, gates, origin);
    project_octets<Cohorts, Groups, OutputMode::kActivate>(p, expert, block, route, stripe, maps, pipe, gates, origin);
  } else {
    project_octets<Cohorts, Groups, OutputMode::kProjection>(p, expert, block, route, stripe, maps, pipe, gates, origin);
  }
}

// The native split-K planner numbers live physical blocks densely. All
// projection schedules use this same warp-local view of the alignment table.
struct ActiveRouteBlocks {
  int padded, first_active, active = 0, my_first = 0, my_stop = 0;
  unsigned my_mask = 0;
  __device__ __forceinline__ explicit ActiveRouteBlocks(const Projection& p) {
    padded = p.counts[0] / p.tile_m;
    // Each warp records one ballot per 32 physical blocks. The active blocks
    // are a contiguous suffix for Muse's aligner. The same order can also be
    // reconstructed for a caller which supplies interspersed inactive blocks.
    const int lane = threadIdx.x % 32;
    first_active = padded;
    for (int base = 0; base < padded; base += 32) {
      const int i = base + lane;
      const unsigned mask = __ballot_sync(0xffffffff, i < padded && p.experts[i] != -1);
      const int count = __popc(mask);
      if (mask && first_active == padded) first_active = base + __ffs(mask) - 1;
      if (lane == base / 32) {
        my_mask = mask;
        my_first = active;
        my_stop = active + count;
      }
      active += count;
    }
  }
  __device__ __forceinline__ int physical_block(int logical) const {
    const int lane = threadIdx.x % 32;
    if (first_active + active == padded) return first_active + logical;
    const unsigned owners = __ballot_sync(0xffffffff, my_first <= logical && logical < my_stop);
    const int word_lane = __ffs(owners) - 1;
    const unsigned bits = __shfl_sync(0xffffffff, my_mask, word_lane);
    const int ordinal = logical - __shfl_sync(0xffffffff, my_first, word_lane);
    const int previous = __popc(bits & ((1u << lane) - 1u));
    const bool selected = ((bits >> lane) & 1u) && previous == ordinal;
    return 32 * word_lane + __ffs(__ballot_sync(0xffffffff, selected)) - 1;
  }
  template <typename Visitor>
  __device__ __forceinline__ void for_each_pair(const Projection& p, Visitor visitor) const {
    const int lane = threadIdx.x % 32;
    int first = blockIdx.y;
    for (int octet = 0; octet < p.tile_m / 8; octet += 2) {
      int block = first;
      for (; block < active; block += gridDim.y) {
        const int physical = physical_block(block);
        const int* slots = p.sorted + physical * p.tile_m + octet * 8 + lane / 4;
        const int pair[2] = {slots[0], (octet + 1) * 8 < p.tile_m ? slots[8] : p.routes};
        const bool first_live = __any_sync(0xffffffff, unsigned(pair[0]) < unsigned(p.routes));
        const bool second_live = __any_sync(0xffffffff, unsigned(pair[1]) < unsigned(p.routes));
        if (first_live && second_live) {
          visitor(pair, p.experts[physical], block);
        } else if (first_live || second_live) {
          const int single[1] = {first_live ? pair[0] : pair[1]};
          visitor(single, p.experts[physical], block);
        }
      }
      first = block - active;
    }
  }
};

template <int Cohorts, bool FuseGate = false>
__global__ void projection(Projection p, const __grid_constant__ TensorMaps maps) {
  static_assert(Cohorts == 2);
  __shared__ Transfer pipe;
  __shared__ __nv_bfloat162 gates[FuseGate ? 2 * 2 * 2 * 128 : 1];
  const ActiveRouteBlocks table(p);
  if (!table.active) return;
  if (threadIdx.x == 0) {
    for (int i = 0; i < stages; ++i) {
      init_bar(&pipe.full[i], 33);
      init_bar(&pipe.empty[i], 4);
    }
    publish_bars();
  }
  __syncthreads();
  int origin = 0;
  // Reproduce the original grid's split-K geometry, independently of physical occupancy.
  const int length = 1 + (table.active * (p.width / p.tile_n) * (p.k / (32 * Cohorts)) - 1) / p.grid;
  table.for_each_pair(p, [&](const auto& routes, int expert, int block) {
    constexpr int Groups = sizeof(routes) / sizeof(routes[0]);
    write_group<Cohorts, Groups, FuseGate>(p, expert, block, routes, length, maps, pipe, gates, origin);
  });
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < stages; ++i) {
      invalidate_bar(&pipe.full[i]);
      invalidate_bar(&pipe.empty[i]);
    }
  }
}

// Tensor-map encoding reads shape metadata on the host. A captured launch
// holds its descriptors by value and keeps using the caller's canonical buffers.
inline PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  using Encode = PFN_cuTensorMapEncodeTiled_v12000;
  static const Encode encode = []() -> Encode {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status) != cudaSuccess ||
        status != cudaDriverEntryPointSuccess) return nullptr;
    return reinterpret_cast<Encode>(fn);
  }();
  return encode;
}
inline bool encode_maps(TensorMaps& maps, const Projection& p, int64_t local_experts) {
  const auto encode = tensor_map_encoder();
  if (!encode || local_experts > INT_MAX / (p.k / 16)) return false;
  const cuuint64_t height = local_experts * (p.k / 16);
  auto tile = [&](CUtensorMap& map, const void* ptr, cuuint64_t pitch, cuuint32_t cols) {
    const cuuint64_t dims[] = {pitch, height}, strides[] = {8 * pitch};
    const cuuint32_t box[] = {cols, 4}, element[] = {1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, const_cast<void*>(ptr), dims, strides,
                  box, element, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  return tile(maps.weights, p.weights, p.width, 128) && tile(maps.scales, p.scales, p.width / 8, 16);
}

namespace paired_gate {
struct TensorMaps {
  CUtensorMap weights;
  CUtensorMap scales;
  CUtensorMap paired_weights;
  CUtensorMap paired_scales;
};
struct alignas(1024) WeightStage {
  uint4 weights[8][64];
  alignas(1024) uint2 scales[8][16];
  alignas(16) bf16_t input[2][2][8][64];
  int separate_inputs;
};
constexpr int stages = 2;
struct alignas(1024) Transfer {
  WeightStage values[stages];
  uint64_t full[stages];
  uint64_t empty[stages];
  // Nonfinal K stripes are infrequent. A lane owns exactly one cell per
  // accumulator here, so crossing a native split needs no block rendezvous.
  float carry[2][2][4][256];

};

// Marlin visits native split-K stripes from high to low. Inside each stripe
// it evaluates K in ascending order. The two halves may have different splits.
struct StripeWalk {
  int stop, begin, current, length;
  __device__ StripeWalk(int base, int tiles, int stripe)
      : stop(tiles), begin(max(0, ((base + tiles - 1) / stripe) * stripe - base)),
        current(begin), length(stripe) {}
  __device__ __forceinline__ void next() {
    if (++current == stop) {
      stop = begin;
      begin = max(0, begin - length);
      current = begin;
    }
  }
};

// Pack two separated N panels into neighboring shared rows in a single tensor copy.
__device__ __forceinline__ void copy_pair_panel(void* dest, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2, %3, %4}], [%5];" ::
               "r"(shared_address(dest)), "l"(map), "r"(x), "r"(0), "r"(y), "r"(shared_address(bar)) : "memory");
}
template <bool Linear, int Groups>
__device__ __forceinline__ void produce(
    const Projection& p, const TensorMaps& maps, Transfer& pipe, int expert,
    int gate_base, int up_base, int ktiles, int stripe_len, unsigned origin, const int (&routes)[Groups]) {
  const int lane = threadIdx.x % 32;
  const bool leader = elected_lane();
  StripeWalk gate(gate_base, ktiles, stripe_len), up(up_base, ktiles, stripe_len);
  int row[Groups][2];
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = __shfl_sync(0xffffffff, routes[g], 4 * (h * 4 + lane / 8));
      row[g][h] = unsigned(r) < unsigned(p.routes) ? r / p.fanout : -1;
    }
  }
  for (int step = 0; step < ktiles; ++step) {
    const unsigned sequence = origin + step, slot = sequence % stages, parity = (sequence / stages) & 1;
    if (leader) await_stage(&pipe.empty[slot], parity ^ 1);
    __syncwarp();
    auto& stage = pipe.values[slot];
    const bool same = Linear || gate.current == up.current;
    if (leader) {
      if constexpr (!Linear) stage.separate_inputs = !same;
      expect_bytes(&pipe.full[slot], sizeof(stage.weights) + sizeof(stage.scales));
      if (same) {
        const int x = blockIdx.x * 128;
        const int y = expert * (p.k / 16) + 4 * (Linear ? step : gate.current);
        copy_pair_panel(stage.weights, &maps.paired_weights, x, y, &pipe.full[slot]);
        copy_pair_panel(stage.scales, &maps.paired_scales, x / 8, y, &pipe.full[slot]);
      } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int it = h ? up.current : gate.current;
        const int x = blockIdx.x * 128 + h * (p.width / 2);
        const int y = expert * (p.k / 16) + 4 * it;
        copy_panel(stage.weights[4*h], &maps.weights, x, y, &pipe.full[slot]);
        copy_panel(stage.scales[4*h], &maps.scales, x / 8, y, &pipe.full[slot]);
      }
      }
    }
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
      if (plane == 0 || !same) {
        const int it = Linear ? step : (plane ? up.current : gate.current);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = row[g][h], off = (lane % 8) * 8, local_row = h * 4 + lane / 8;
            const auto* source = p.input + int64_t(max(r, 0)) * p.k + it * 64 + off;
            copy_input(&stage.input[plane][g][local_row][off ^ (local_row * 8)], source, r >= 0);
          }
        }
      }
    }
    input_arrive(&pipe.full[slot]);
    if constexpr (!Linear) { gate.next(); up.next(); }
  }
}

template <int Cohorts, int Groups, OutputMode Mode, bool Linear>
__device__ __forceinline__ void project_octets(
    const Projection& p, int expert, int block, const int (&routes)[Groups], int stripe_len,
    const TensorMaps& maps, Transfer& pipe, unsigned& origin) {
  static_assert(Cohorts == 2 && Mode == OutputMode::kActivate);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int local_warp = warp, panel = local_warp / 2, side = (local_warp % 2) ^ ((lane >> 3) & 1);
  const int n0 = blockIdx.x * 128 + (panel * 2 + side) * 32;
  const int ktiles = p.k / 64;
  const int gate_tile = block * (p.width / p.tile_n) + (blockIdx.x * 128) / p.tile_n;
  const int up_tile = block * (p.width / p.tile_n) + (blockIdx.x * 128 + p.width / 2) / p.tile_n;
  if (warp == 4) {
    produce<Linear>(p, maps, pipe, expert, gate_tile * ktiles, up_tile * ktiles, ktiles, stripe_len, origin, routes);
  } else {
    StripeWalk walks[2] = {{gate_tile * ktiles, ktiles, stripe_len}, {up_tile * ktiles, ktiles, stripe_len}};
    const int lower_count[2] = {walks[0].begin, walks[1].begin};
    float partial[2][2][Groups][2][4] = {};
    auto consume = [&](int step) {
      const unsigned sequence = origin + step, slot = sequence % stages;
      await_stage(&pipe.full[slot], (sequence / stages) & 1);
      const auto& stage = pipe.values[slot];
      uint32_t main_x[Groups][2][4];
      auto load_input = [&](int plane, uint32_t (&xreg)[Groups][2][4]) {
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
          const int row = lane % 8, segment = lane / 8;
          const bf16_t* x = stage.input[plane][g][row];
          matrix_input(x + 8 * (row ^ segment), xreg[g][0]);
          matrix_input(x + 8 * (row ^ (segment + 4)), xreg[g][1]);
        }
      };
      load_input(0, main_x);
      // Four lanes share one native scale. Each decodes a different word, then broadcasts both BF16 pairs.
      uint32_t distributed[2][2];
#pragma unroll
      for (int slot = 0; slot < 2; ++slot) {
        // Interleave half and K phase so all 32 lanes use different shared banks.
        const int tag = slot * 4 + (lane % 4);
        const int half = (tag / 2) % 2, phase = (tag % 2) * 2 + tag / 4;
        const int stripe = !Linear && stage.separate_inputs ? 4 * half + phase : 2 * phase + half;
        // The 3D tensor copy swizzles 16-byte groups over eight 128-byte rows.
        // The two 2D copies used for unequal K stripes retain their native layout.
        const int logical_word = 2 * (panel * 8 + lane / 4) + side;
        const int word_index = logical_word ^ (Linear || !stage.separate_inputs ? stripe * 4 : 0);
        const uint32_t word = reinterpret_cast<const uint32_t*>(stage.scales[stripe])[word_index];
        decode_nvfp4_scales(word, distributed[slot]);
      }
      auto multiply = [&](int half, int phase, const uint32_t (&activations)[Groups][2][4]) {
        // Marlin packs four 16-output words per lane. Each warp owns two.
        const int stripe_row = !Linear && stage.separate_inputs ? 4 * half + phase : 2 * phase + half;
        const uint2 packed = reinterpret_cast<const uint2*>(
            &stage.weights[stripe_row][panel * 32 + lane])[side];
        const int tag = (phase % 2) * 4 + half * 2 + phase / 2;
        const int from = (lane & -4) + tag % 4;
        __nv_bfloat162 scales[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) reinterpret_cast<uint32_t*>(scales)[i] = __shfl_sync(0xffffffff, distributed[tag / 4][i], from);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t q = j == 0 ? packed.x : packed.y;
          __nv_bfloat162 b[4];
          decode_nvfp4_word(q, reinterpret_cast<uint32_t*>(b), reinterpret_cast<uint32_t*>(b + 2));
          const auto lo = __low2bfloat162(scales[j]), hi = __high2bfloat162(scales[j]);
          b[0] = __hmul2(b[0], lo);
          b[1] = __hmul2(b[1], lo);
          b[2] = __hmul2(b[2], hi);
          b[3] = __hmul2(b[3], hi);
          const auto* v = reinterpret_cast<const uint32_t*>(b);
#pragma unroll
          for (int g = 0; g < Groups; ++g)
            product(partial[half][phase % 2][g][j], v[0], v[2], v[1], v[3], activations[g][phase / 2][2 * (phase % 2)], activations[g][phase / 2][2 * (phase % 2) + 1]);
        }
      };
      if constexpr (Linear) {
        // Both projections use this input fragment. Interleave independent
        // branches within a K phase, retaining successive updates to each sum.
#pragma unroll
        for (int phase = 0; phase < 4; ++phase) {
#pragma unroll
          for (int half = 0; half < 2; ++half) multiply(half, phase, main_x);
        }
      } else {
#pragma unroll
        for (int phase = 0; phase < 4; ++phase) multiply(0, phase, main_x);
        uint32_t second_x[Groups][2][4];
        if (stage.separate_inputs) {
          load_input(1, second_x);
        } else {
#pragma unroll
          for (int g = 0; g < Groups; ++g)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
              for (int j = 0; j < 4; ++j) second_x[g][i][j] = main_x[g][i][j];
        }
#pragma unroll
        for (int phase = 0; phase < 4; ++phase) multiply(1, phase, second_x);
      }
      finish_shared_reads();
      __syncwarp();
      if (lane == 0) free_stage(&pipe.empty[slot]);
    };
    auto finish_stripe = [&](int half, bool first) {
#pragma unroll
      for (int g = 0; g < Groups; ++g)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int f = 0; f < 4; ++f) {
            const float sum = __fadd_rn(partial[half][0][g][j][f], partial[half][1][g][j][f]);
            auto& carry = pipe.carry[g][j][f][half * 128 + threadIdx.x];
            carry = first ? sum : __fadd_rn(sum, carry);
            partial[half][0][g][j][f] = partial[half][1][g][j][f] = 0;
          }
    };
    if constexpr (Linear) {
      // Each half has at most one internal native split. Sort the two
      // boundaries once so all steady iterations execute an uninterrupted K loop.
      const int left = lower_count[0] ? lower_count[0] : ktiles;
      const int right = lower_count[1] ? lower_count[1] : ktiles;
      int step = 0;
#pragma unroll 1
      for (int part = 0; part < 3 && step < ktiles; ++part) {
        const int stop = part == 0 ? min(left, right) : part == 1 ? max(left, right) : ktiles;
        if (stop <= step) continue;
        for (; step < stop; ++step) consume(step);
#pragma unroll
        for (int half = 0; half < 2; ++half)
          if (step == lower_count[half]) finish_stripe(half, true);
      }
    } else {
      for (int step = 0; step < ktiles; ++step) {
        consume(step);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          auto& walk = walks[half];
          if (walk.current + 1 == walk.stop && walk.begin > 0) finish_stripe(half, walk.stop == ktiles);
          walk.next();
        }
      }
    }
    // Every original split has completed. A lane can reuse its own carry cells
    // for its BF16 output after its last reads of those cells.
    const bf16_t scale = p.global_scales[expert];
#pragma unroll
    for (int g = 0; g < Groups; ++g)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int row = 0; row < 2; ++row) {
          const int dest = __shfl_sync(0xffffffff, routes[g], 4 * (2 * (lane % 4) + row));
          if (unsigned(dest) < unsigned(p.routes)) {
            __nv_bfloat162 value[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              auto fold = [&](int f) {
                const float sum = __fadd_rn(partial[half][0][g][j][f], partial[half][1][g][j][f]);
                if (!lower_count[half]) return __hmul(__float2bfloat16_rn(sum),scale);
                const float carry = pipe.carry[g][j][f][half * 128 + threadIdx.x];
                const float total = Linear ? __fadd_rn(carry,sum) : __fadd_rn(sum,carry);
                return __hmul(__float2bfloat16_rn(total),scale);
              };
              value[half] = __halves2bfloat162(fold(row),fold(row+2));
            }
            auto* out = p.output + int64_t(dest)*(p.width/2)+n0+16*j+lane/4;
            out[0] = gate_product(__low2bfloat16(value[0]), __low2bfloat16(value[1]));
            out[8] = gate_product(__high2bfloat16(value[0]), __high2bfloat16(value[1]));
          }
        }
  }
  origin = (origin + ktiles) % (2 * stages);
}

template <int Cohorts>
__global__ void projection(Projection p, const __grid_constant__ TensorMaps maps) {
  static_assert(Cohorts == 2);
  __shared__ Transfer pipe;
  const ActiveRouteBlocks table(p);
  if (!table.active) return;
  if (threadIdx.x == 0) {
    for (int i = 0; i < stages; ++i) {
      init_bar(&pipe.full[i], 33);
      init_bar(&pipe.empty[i], 4);
    }
    publish_bars();
  }
  __syncthreads();
  unsigned origin = 0;
  const int length = 1 + (table.active * (p.width / p.tile_n) * (p.k / (32 * Cohorts)) - 1) / p.grid;
  table.for_each_pair(p, [&](const auto& routes, int expert, int block) {
    constexpr int Groups = sizeof(routes) / sizeof(routes[0]);
    if (length >= p.k / 64) {
      project_octets<Cohorts, Groups, OutputMode::kActivate, true>(p, expert, block, routes, length, maps, pipe, origin);
    } else {
      project_octets<Cohorts, Groups, OutputMode::kActivate, false>(p, expert, block, routes, length, maps, pipe, origin);
    }
  });
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 0; i < stages; ++i) {
      invalidate_bar(&pipe.full[i]);
      invalidate_bar(&pipe.empty[i]);
    }
  }
}

inline bool encode_maps(TensorMaps& maps, const sparse_marlin::TensorMaps& base, const Projection& p, int experts) {
  maps.weights = base.weights;
  maps.scales = base.scales;
  const auto encode = tensor_map_encoder();
  if (!encode) return false;
  const cuuint64_t height = static_cast<cuuint64_t>(experts) * (p.k / 16);
  auto tile = [&](CUtensorMap& map, const void* ptr, cuuint64_t pitch, cuuint32_t columns) {
    const cuuint64_t dims[] = {pitch / 2, 2, height};
    const cuuint64_t strides[] = {4 * pitch, 8 * pitch};
    const cuuint32_t box[] = {columns, 2, 4}, elements[] = {1, 1, 1};
    return encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, const_cast<void*>(ptr), dims, strides, box,
                  elements, CU_TENSOR_MAP_INTERLEAVE_NONE, columns == 16 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                  CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  };
  return tile(maps.paired_weights, p.weights, p.width, 128) && tile(maps.paired_scales, p.scales, p.width / 8, 16);
}
}  // namespace paired_gate

}  // namespace sglang::sparse_marlin
