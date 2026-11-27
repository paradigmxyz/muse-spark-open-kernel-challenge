// Appended to Humming's generated, uninstantiated grouped WGMMA translation unit.
// The scheduler, mainloop, dequantization and BF16 shared epilogue are the vendor's.
#ifdef MUSE_GATE_PROMPT
constexpr uint32_t kMuseGateK = 64;
#else
constexpr uint32_t kMuseGateK = 128;
#endif
using MuseGateCtx = KernelContext<
    MmaOpClass, Shape<0, HUMMING_SHAPE_N, HUMMING_SHAPE_K>, Shape<MUSE_GATE_M, 256, kMuseGateK>,
    Shape<MUSE_GATE_M, 32, 64>, Shape<0, 0, 0>, FloatingPointType<16, 8, 7>,
    FloatingPointType<4, 2, 1>, FloatingPointType<16, 8, 7>, FloatingPointType<8, 4, 3>,
    LayerConfig, ComputeConfig, TuningConfig>;

static_assert(MuseGateCtx::kNumWriteSplits == 1 && !MuseGateCtx::kUseStreamK && !MuseGateCtx::kUseTmaC);
static_assert(MuseGateCtx::kMultiCastSize == 1 && MuseGateCtx::kWeightScaleGroupSize == 16);
static_assert(MuseGateCtx::kIsGroupedContiguousGemm && MuseGateCtx::kUseTmaB && MuseGateCtx::kUseTmaBS);

template <bool Weight>
struct MusePackedGateLoader {
  MuseGateCtx& ctx;
  const void* map;
  uint32_t col, row;
  CUDA_INLINE MusePackedGateLoader(MuseGateCtx& ctx) : ctx(ctx), map(Weight ? ctx.params.b : ctx.params.bs) {}

  CUDA_INLINE void seek(uint32_t expert, uint32_t n_tile, uint32_t k_tile) {
    col = n_tile * (Weight ? 16 : 8);
    row = expert * (HUMMING_SHAPE_K / 16) + k_tile * (kMuseGateK / 16);
  }

  template <bool Advance = true>
  CUDA_INLINE void load(int4* dest, void* bar) {
    if (ctx.load_thread_id() == 0) {
      const auto dst = cast_smem_ptr_to_uint(dest);
      const auto mbar = cast_smem_ptr_to_uint(bar);
      // Physical gate/up halves are distinct planes. The TMA box packs two
      // matching 128-channel bands consecutively in each native 256-wide row.
      asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes "
                   "[%0], [%1, {0, %2, 0, %3}], [%4];"
                   :: "r"(dst), "l"(map), "r"(col), "r"(row), "r"(mbar) : "memory");
    }
    if constexpr (Advance) row += kMuseGateK / 16;
  }
};

template <> class G2SMemoryLoaderB<MuseGateCtx> : public MusePackedGateLoader<true> {
 public: using MusePackedGateLoader<true>::MusePackedGateLoader;
};
template <> class G2SMemoryLoaderBS<MuseGateCtx> : public MusePackedGateLoader<false> {
 public: using MusePackedGateLoader<false>::MusePackedGateLoader;
};

template <> class EpilogueGmemWriter<MuseGateCtx, EpilogueArithmetic<MuseGateCtx>> {
  MuseGateCtx& ctx;
  int4* output;
  uint32_t start, live, band;
  float scale;

  CUDA_INLINE int4 fragment(uint32_t row, uint32_t col) {
    const uint32_t base = offsetof(SharedStorageType, reduce) / 128;
    return ctx.smem.reduce[row * 8 + (col ^ ((row + base) % 8))];
  }

  CUDA_INLINE static float scaled(__nv_bfloat16 value, float scale) {
    float product;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(__bfloat162float(value)), "f"(scale));
    return __bfloat162float(__float2bfloat16_rn(product));
  }

 public:
  CUDA_INLINE EpilogueGmemWriter(MuseGateCtx& ctx, EpilogueArithmetic<MuseGateCtx>&)
      : ctx(ctx), output(reinterpret_cast<int4*>(const_cast<void*>(ctx.params.c))) {}

  CUDA_INLINE void seek(uint32_t, uint32_t n_tile, uint32_t expert_end, uint32_t row_start) {
    start = row_start;
    live = min(static_cast<uint32_t>(MUSE_GATE_M), expert_end - start);
    band = n_tile * 16;
    const auto* scales = static_cast<const __nv_bfloat16*>(ctx.params.bs2);
#ifdef MUSE_GATE_PROMPT
    scale = __bfloat162float(scales[ctx.params.expert_ids_ptr[start]]);
#else
    // The grouped ABI has no indexed top-k. Its scalar parameter carries the packed-key shift.
    scale = __bfloat162float(scales[(uint32_t(ctx.params.expert_ids_ptr[start]) >> ctx.params.top_k) - 1]);
#endif
  }

  CUDA_INLINE void write(uint32_t, uint32_t, uint32_t) {
    constexpr uint32_t pitch = HUMMING_SHAPE_N / 2 / 8;
    for (uint32_t i = threadIdx.x; i < MUSE_GATE_M * 16; i += MuseGateCtx::kNumMathThreads) {
      const uint32_t s = i / 8, col = i % 8, row = s % MUSE_GATE_M;
      if (row >= live) continue;
      auto gate = fragment(s, col);
      auto up = fragment(s + 2 * MUSE_GATE_M, col);
      auto* g = reinterpret_cast<__nv_bfloat16*>(&gate);
      auto* u = reinterpret_cast<__nv_bfloat16*>(&up);
      PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        const float x = scaled(g[j], scale), y = scaled(u[j], scale);
        g[j] = __float2bfloat16_rn((x / (1.0f + expf(-x))) * y);
      }
      output[static_cast<uint64_t>(start + row) * pitch + band + s / MUSE_GATE_M * 8 + col] = gate;
    }
  }
};
