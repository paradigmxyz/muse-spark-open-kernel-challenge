// Each stored uint2 holds four group-of-16 scales for one K16/N4 sector.
template <class Ctx>
struct alignas(128) MusePromptScaleStages {
  alignas(128) uint2 scales[Ctx::kNumStages][4][64];
};

template <class Ctx>
CUDA_INLINE MusePromptScaleStages<Ctx>& muse_prompt_scales(Ctx& ctx) {
  auto* end = reinterpret_cast<char*>(&ctx.smem) + ((sizeof(typename Ctx::SharedStorage) + 127) & ~size_t(127));
  return *reinterpret_cast<MusePromptScaleStages<Ctx>*>(end);
}

CUDA_INLINE uint32_t muse_scale_bits(uint32_t byte) {
  return byte ? (byte << 4) + (120u << 7) : 0;
}

// Execute behind the original activation and weight TMA requests. Humming's
// non-async scale path accounts for one release arrival per loader thread.
template <bool Advance, class Ctx, class Loader>
CUDA_INLINE void muse_load_scales(Ctx& ctx, Loader& loader, uint32_t stage) {
  static_assert(Ctx::kNumMathThreads == 256 && Ctx::kNumLoadThreads == 128 && Ctx::kWarpIters == 4);
  static_assert(Ctx::N_WARPS == 8 && Ctx::M_WARPS == 1 && Ctx::K_WARPS == 1 && Ctx::kMultiCastSize == 1);
  static_assert(!Ctx::kUseTmaBS && !Ctx::kUseCpAsync && Ctx::kUseTmaA && Ctx::kUseTmaB);
  constexpr uint32_t row_stride = Ctx::ProblemShape::N / 4;
  const auto* packed = reinterpret_cast<const uint32_t*>(loader.gmem_ptr);
  auto* dst = reinterpret_cast<uint2*>(&muse_prompt_scales(ctx).scales[stage]);
  PRAGMA_UNROLL
  for (uint32_t j = 0; j < 2; ++j) {
    uint32_t id = ctx.load_thread_id() + 128 * j;
    uint32_t w = packed[(id / 64) * row_stride + id % 64];
    dst[id] = make_uint2(muse_scale_bits(w & 255) | (muse_scale_bits((w >> 8) & 255) << 16),
                         muse_scale_bits((w >> 16) & 255) | (muse_scale_bits(w >> 24) << 16));
  }
  if constexpr (Advance) loader.advance();
}

template <class Ctx, class Arith>
struct MusePromptMma : Mma<Ctx, Arith> {
  using Mma<Ctx, Arith>::Mma;
  uint2 scales[2];
  using Base = Mma<Ctx, Arith>;
  using Op = typename Ctx::MmaOpClass;
  using Storage = typename Ctx::SharedStorage;

  CUDA_INLINE void run(uint32_t stage, uint32_t iteration) {
    static_assert(Base::kWarpIters == 4 && !Base::kUsePackedKLayout && Base::kPackedKFactor == 1 &&
                  Base::kRegsBKDim == 1 && Base::final_regs_c_index() == 0 && Base::kSwizzleBytes == 128);
    uint32_t address = cast_smem_ptr_to_uint(&this->ctx.smem) + offsetof(Storage, stages) +
        stage * sizeof(typename Storage::StageStorage) + iteration * 2 * sizeof(int4) + this->smem_offset;
    uint64_t desc = make_wgmma_smem_desc<128>(address);
    wgmma_fence();
    PRAGMA_UNROLL
    for (uint32_t j = 0; j < 2; ++j)
      Op::fma(desc, this->regs_b[iteration % 2][j][0], this->regs_c[0][j][0], true);
    if (iteration % 2) {
      wgmma_commit();
      wgmma_wait<0>();
      // Keep both K16 register-source fragments readable until the group drains.
      PRAGMA_UNROLL
      for (uint32_t b = 0; b < 2; ++b) {
        auto* values = reinterpret_cast<uint32_t*>(&this->regs_b[b]);
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < 8; ++i) warpgroup_fence_operand(values[i]);
      }
    }
  }

  CUDA_INLINE void transform_b(uint32_t buffer, uint32_t) {
    static_assert(sizeof(this->regs_b[0]) == 2 * sizeof(uint4));
    auto* dst = reinterpret_cast<uint32_t*>(&this->regs_b[buffer]);
    uint4 zero{};
    PRAGMA_UNROLL
    for (uint32_t j = 0; j < 2; ++j) {
      dequant<typename Ctx::ElementB, typename Ctx::ElementA>(
          this->regs_qb[buffer], dst + j * 4, j, reinterpret_cast<uint32_t*>(&zero));
      uint32_t pair = j ? scales[buffer].y : scales[buffer].x;
      uint32_t even = __byte_perm(pair, pair, 0x1010);
      uint32_t odd = __byte_perm(pair, pair, 0x3232);
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < 4; ++i) {
        uint32_t temp, value = dst[j * 4 + i];
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(temp) : "r"(value), "r"(0x7d807d80u));
        asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(value) : "r"(temp), "r"(i % 2 ? odd : even));
        dst[j * 4 + i] = value;
      }
    }
  }
};

template <class Ctx, class MMA, class Epilogue>
struct MusePromptReader : S2RMemoryPipeline<Ctx, MMA, Epilogue> {
  using Base = S2RMemoryPipeline<Ctx, MMA, Epilogue>;
  using Base::Base;
  template <bool First = false>
  CUDA_INLINE void load_stage_iter(uint32_t stage, uint32_t iter) {
    uint32_t ring = (stage + iter / 4) % Ctx::kNumStages;
    uint32_t k = iter % 4;
    this->loader_b.load(this->ctx.smem.stages[ring].b, this->mma.template regs_qb_as_ptr<>(k % 2), k);
    uint32_t warp = this->ctx.n_warp_id();
    uint32_t index = (this->ctx.lane_id() / 4) * 2 + warp % 2 + (warp / 2) * 16;
    this->mma.scales[k % 2] = muse_prompt_scales(this->ctx).scales[ring][k][index];
  }
};
