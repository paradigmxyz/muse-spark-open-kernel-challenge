#ifdef MUSE_OVERLAP_CONTEXT
using MuseOverlapCtx = MUSE_OVERLAP_CONTEXT;
#else
using MuseOverlapCtx = KernelContext<MmaOpClass, Shape<0, HUMMING_SHAPE_N, HUMMING_SHAPE_K>,
    Shape<MUSE_OVERLAP_M, 128, 256>, Shape<MUSE_OVERLAP_M, 32, 64>, Shape<0, 0, 0>,
    BFloat16, Float4E2M1, BFloat16, Float8E4M3, LayerConfig, ComputeConfig, TuningConfig>;
#endif

// Humming 0.1.12's BF16 grouped geometry has two independent output bands
// per warpgroup and four K16 slices per shared stage. Consecutive operations
// on the same FP32 accumulators retain their HGMMA program order.
struct MuseOverlapMma : WGMMA<MuseOverlapCtx, MainloopArithmetic<MuseOverlapCtx>> {
  using Base = WGMMA<MuseOverlapCtx, MainloopArithmetic<MuseOverlapCtx>>;
  using Base::Base;
  static_assert(kWarpIters == 4 && !kUsePackedKLayout && kPackedKFactor == 1 &&
                kRegsBKDim == 1 && final_regs_c_index() == 0 && kSwizzleBytes == 128);
  static_assert(sizeof(regs_b[0]) == 8 * sizeof(uint32_t));
  CUDA_INLINE void run(uint32_t stage, uint32_t iteration) {
    // The last two iterations retain the vendor's ordering at shared-stage release.
    if (iteration >= 2) {
      Base::run(stage, iteration);
      return;
    }
    const uint32_t address = cast_smem_ptr_to_uint(&ctx.smem) + offsetof(SharedStorage, stages)
        + stage * sizeof(typename SharedStorage::StageStorage) + iteration * 2 * sizeof(int4) + smem_offset;
    auto desc = make_wgmma_smem_desc<kSwizzleBytes>(address);
    wgmma_fence();
    PRAGMA_UNROLL
    for (int j = 0; j < 2; ++j)
      MmaOpClass::fma(desc, regs_b[iteration][j][0], regs_c[0][j][0], true);
    if (iteration == 1) {
      wgmma_commit();
      wgmma_wait<0>();
      // Keep both register-source fragments alive through the async group's
      // completion, including the first fragment's four-word halves.
      PRAGMA_UNROLL
      for (uint32_t b = 0; b < 2; ++b) {
        auto* values = reinterpret_cast<uint32_t*>(&regs_b[b]);
        PRAGMA_UNROLL
        for (uint32_t i = 0; i < 8; ++i) warpgroup_fence_operand(values[i]);
      }
    }
  }
};
template <> struct MmaSelector<MmaType::WGMMA, MuseOverlapCtx, MainloopArithmetic<MuseOverlapCtx>> {
  using Type = MuseOverlapMma;
};
