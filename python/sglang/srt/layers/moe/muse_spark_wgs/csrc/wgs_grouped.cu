// Large-prefill grouped projections. Uses the Apache-2.0 WGS pipeline and
// its per-row epilogues; see the attribution in __init__.py.
// clang-format off

namespace muse_wgs {

// Gather 64 routed token rows into the tensor-core B operand, including the
// bank's K permutation. Four BF16 pairs make one aligned 16-byte store.
__global__ void grouped_gather(const int* tokens, const int* total, const uint32_t* x, uint4* dst) {
  constexpr int vectors_per_tile = 64 * 4096 / 8;
  const int end = *total * vectors_per_tile;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < end; i += gridDim.x * blockDim.x) {
    const int tile = i / vectors_per_tile;
    const int stage = (i >> 11) & 15;
    const int group = (i >> 3) & 31;
    const int row = tile * 64 + ((i >> 8) & 7) * 8 + (i & 7);
    const int pair = 8 * ((group >> 1) & 3) + 2 * (group >> 3) + (group & 1);
    const uint32_t* src = x + static_cast<size_t>(tokens[row]) * 2048 + stage * 128 + pair;
    dst[i] = make_uint4(src[0], src[32], src[64], src[96]);
  }
}

// In a regrouped cooperative launch every job is a full 64 rows. This
// specializes wgs_cta_of to that case, including the last short launch.
__device__ __forceinline__ int grouped_stage_owner(int tiles, int tile, int unit, int units, int grid, int stage) {
  constexpr int packet_tiles = MMAX / FT_T;
  const int first = tile / packet_tiles * packet_tiles;
  const int jobs = min(packet_tiles, tiles - first);
  constexpr int gate_up_cost = WGS_CA[7], down_cost = WGS_CB[7];
  const int cost = units == 32 ? gate_up_cost : down_cost;
  const int epilogue = units == 32 ? WGS_UNIT_COST_A : WGS_UNIT_COST_B;
  const int unit_cost = 16 * cost + epilogue;
  const int endpoint = ((tile - first) * units + unit) * unit_cost + epilogue + (stage + 1) * cost;
  // Largest CTA c with floor(total_cost * c / grid) < endpoint.
  return (endpoint * grid - 1) / (jobs * units * unit_cost);
}

__device__ __forceinline__ int grouped_piece_start(unsigned cuts, unsigned remaining) {
  if (remaining == cuts) return 0;
  if (remaining == (cuts & ~1u)) return 31 - __clz(remaining);
  return __ffs(remaining) - 1;
}

__device__ __forceinline__ int grouped_piece_end(unsigned cuts, int start) {
  return __ffs((cuts | (1u << 16)) & ~((2u << start) - 1u)) - 1;
}

template <bool PB>
__global__ void __launch_bounds__(NTL, 1) grouped_projection(Params p, const int* owners, const int* total, float* partials, int sms) {
  // One CTA owns the full K reduction of a 64-token x 256-channel tile.
  // Both phases use normal stream ordering. CTAs never wait on one another.
  constexpr int units = PB ? 16 : 32;
  const int tiles = *total;
  const int work = tiles * units;
  if (static_cast<int>(blockIdx.x) >= work) return;
  const int tid = threadIdx.x;
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  for (int i = tid; i < (WGS_PRMT_SCALES ? 0 : 256); i += NTL) {
    const int ex = (i >> 3) & 15, mt = i & 7;
    unsigned b = 0xffff;
    if (ex != 15 || mt != 7) {
      float v = ex == 0 ? mt * 0x1p-9f : (1.f + mt * 0.125f) * __int_as_float((ex + 120) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(i & 128 ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    S.jC[0] = FT_T;
  }
  int seq = 0;
  for (int task = blockIdx.x; task < work; task += gridDim.x) {
    const int tile = task / units, unit = task % units;
    const int expert = owners[tile];
    // Determine the old CTA boundaries once per output tile. Stage zero
    // starts the first piece. Compute all pieces on this CTA without atomics.
    if (tid < 32) {
      const int stage = tid & 15;
      const int owner = grouped_stage_owner(tiles, tile, unit, units, sms, stage);
      const int prev = __shfl_up_sync(0xffffffffu, owner, 1);
      const unsigned mask = __ballot_sync(0xffffffffu, tid < 16 && (tid == 0 || owner != prev));
      if (tid == 0) S.wgr[0] = mask;
    }
    if (tid == 0) {
      S.jE[0] = expert;
      S.jS[0] = S.jrow[0] = tile * FT_T;
    }
    __syncthreads();
    const unsigned cuts = S.wgr[0];
    for (unsigned remaining = cuts; remaining;) {
      // The cooperative merge sums the first and last partials first, then
      // the middle partials in stage order. Producers stream those same
      // intervals, while shared-ring generations continue monotonically.
      const bool first_piece = remaining == cuts;
      const int k0 = grouped_piece_start(cuts, remaining);
      const int k1 = grouped_piece_end(cuts, k0);
      remaining &= ~(1u << k0);
      if (tid < NT) {
        WgsPend pending{};
        wgs_seg<PB, WGS_NT, true>(p, S, ring, unit, k0, k1, -1, seq, pending,
                                  partials + static_cast<size_t>(blockIdx.x) * FT_T * 256, first_piece, remaining == 0);
      } else if (tid == NT || tid == NT + 32) {
        const bool weight = tid == NT;
        const unsigned char* bank = PB ? p.wBs : p.wAs;
        const unsigned char* src = weight
            ? bank + static_cast<size_t>(expert * units + unit) * 16 * WGS_STG
            : reinterpret_cast<const unsigned char*>((PB ? p.xB : p.xA) + static_cast<size_t>(tile) * FT_T * HD);
        const int bytes = weight ? WGS_STG : WGS_XS;
        const int pitch = weight ? WEIGHT_SLOT_BYTES : WGS_XS;
        unsigned char* base = weight ? ring : ring + WGS_NS * WEIGHT_SLOT_BYTES;
        const int full = weight ? BW_F : BX_F, empty = weight ? BW_E : BX_E;
        static_assert(WGS_NS == WGS_NX, "paired rings");
#pragma unroll 1
        for (int k = k0; k < k1; ++k, ++seq) {
          const int slot = seq % WGS_NS;
          if (seq >= WGS_NS) mbar_wait(S.bars + empty + slot, ((seq / WGS_NS) & 1u) ^ 1u);
          const uint32_t bar = smem_u32(S.bars + full + slot);
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(smem_u32(base + slot * pitch)), "l"(src + k * bytes), "r"(bytes), "r"(bar) : "memory");
        }
      }
    }
    // Finish this tile's epilogue reads of S before replacing its row base.
    __syncthreads();
  }
}

}  // namespace muse_wgs

// workspace is first a BF16 gather destination and later the FP32 down
// output. The intervening gate/up launch consumes every live gathered row.
void wgs_grouped_forward(std::vector<torch::Tensor> w, torch::Tensor owners, torch::Tensor tokens, torch::Tensor x,
                         torch::Tensor workspace, torch::Tensor intermediate, torch::Tensor partials, int64_t tiles, int64_t sms) {
  using namespace muse_wgs;
  TORCH_CHECK(w.size() == 5 && x.dim() == 2 && x.size(1) == HD && x.is_contiguous(), "grouped input shape");
  TORCH_CHECK(x.size(0) > 0 && tiles > 0 && tiles <= 24576 / FT_T,
              "grouped tile capacity");
  TORCH_CHECK(owners.numel() == tiles + 1 && tokens.numel() == tiles * FT_T && workspace.numel() == tiles * FT_T * HD
              && intermediate.sizes() == workspace.sizes() && sms > 0 && sms < WGS_SLOTS && partials.numel() == sms * 4 * FT_T * 256, "grouped workspace shape");
  Params p{};
  p.wAs = w[0].data_ptr<uint8_t>(); p.gsA = w[1].data_ptr<float>();
  p.wBs = w[2].data_ptr<uint8_t>(); p.gsB = w[3].data_ptr<float>();
  p.normw = reinterpret_cast<const __nv_bfloat16*>(w[4].data_ptr<at::BFloat16>());
  p.ybuf = workspace.data_ptr<float>();
  p.xA = reinterpret_cast<__nv_bfloat16*>(p.ybuf);
  p.xB = reinterpret_cast<__nv_bfloat16*>(intermediate.data_ptr<at::BFloat16>());
  const int* map = owners.data_ptr<int>(), *total = map + tiles;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const size_t smem = wgs_smem_bytes();
  static const bool configured = [smem]() {
    auto first = cudaFuncSetAttribute(grouped_projection<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    auto second = cudaFuncSetAttribute(grouped_projection<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    TORCH_CHECK(first == cudaSuccess && second == cudaSuccess, "grouped projection shared memory configuration");
    return true;
  }();
  (void)configured;
  grouped_gather<<<sms * 8, 256, 0, stream>>>(tokens.data_ptr<int>(), total,
      reinterpret_cast<const uint32_t*>(x.data_ptr<at::BFloat16>()), reinterpret_cast<uint4*>(p.xA));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  grouped_projection<false><<<sms * 4, NTL, smem, stream>>>(p, map, total, partials.data_ptr<float>(), static_cast<int>(sms));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  grouped_projection<true><<<sms * 4, NTL, smem, stream>>>(p, map, total, partials.data_ptr<float>(), static_cast<int>(sms));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
