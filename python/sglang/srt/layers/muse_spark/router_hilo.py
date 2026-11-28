"""FP32-accurate MoE router logits on SM90 from a bf16 hi/lo split of the weight.

The router weight ``W`` ([n_experts, hidden], FP32) is stored as two bf16
matrices, ``hi = bf16(W)`` and ``lo = bf16(W - hi)``, packed as one
``[2, n, k]`` tensor. ``x @ hi.T + x @ lo.T`` with bf16 activations and FP32
accumulation carries ~16 mantissa bits of every weight, more than a TF32 GEMM.

The kernel computes both products in one wgmma: each CTA loads a 64-row tile
of ``x`` and a 64-row tile of the packed weight (32 ``hi`` rows followed by the
same 32 ``lo`` rows) with TMA, so accumulator columns 0..31 hold the ``hi``
products and 32..63 the ``lo`` products; the epilogue adds the two halves.

Grid: one CTA per (32 output columns, 64 input rows, K split). Block: warps
0..3 form the wgmma consumer warpgroup, warp 4 is the TMA producer feeding a
4-stage shared-memory ring. With more than one K split, each CTA writes its
partial tile to a workspace and the last CTA to finish (per-tile counter) sums
the partials in split order, so the result is deterministic.

``build`` packs the weight; ``fwd`` launches the kernel, or falls back to two
``torch.mm`` calls for shapes the kernel does not cover.
"""

import ctypes as C, functools, struct, torch
from .muse_spark_fp4_moe_stream_kernel import _Cuda

_CUDA_SRC = r"""
typedef unsigned long long u64;
typedef unsigned int u32;

#if __CUDA_ARCH__ >= 900
// Programmatic dependent launch: wait for the previous kernel's writes / let
// the next kernel start its prologue.
#define PDL_WAIT asm volatile("griddepcontrol.wait;\n\tfence.proxy.async.global;":::"memory");
#define PDL_LAUNCH_DEPENDENTS asm volatile("griddepcontrol.launch_dependents;":::"memory");
#else
#define PDL_WAIT
#define PDL_LAUNCH_DEPENDENTS
#endif

// The four accumulator registers d[k..k+3] as wgmma in/out operands.
#define ACC4(k) "+f"(d[k]), "+f"(d[k + 1]), "+f"(d[k + 2]), "+f"(d[k + 3])

// Compiler fence: keep the wgmma accumulators in registers across waits.
#define PIN_ACCUMULATORS                                \
  _Pragma("unroll") for (int q = 0; q < 32; ++q)        \
      asm volatile("" : "+f"(d[q])::"memory");

// 2D TMA load of one box into shared memory, completing on mbarrier `bar`.
#define TMA_LOAD_2D(dst, tmap, x, y, bar)                                                          \
  asm volatile(                                                                                    \
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1,{%2,%3}],[%4];" \
      ::"r"(dst), "l"(tmap), "r"(x), "r"(y), "r"(bar) : "memory")

// Named barrier 1 over the 128 consumer threads (the producer warp has exited).
#define CONSUMER_BARRIER asm volatile("bar.sync 1, 128;":::"memory")

struct __align__(64) RouterParams {
  // TMA descriptors: x [m, k] bf16 (box 64 x 64), packed weight [2n, k] bf16 (box 64 x 32).
  u64 tmap_x[16], tmap_w[16];
  // out: [m, n] FP32 logits. workspace (split-K only): 64 int tile counters, then FP32 partial tiles.
  float *out, *workspace;
  // k_blocks = k / 64, m_tiles = ceil(m / 64), splits = K splits per output tile.
  int m, n, k_blocks, m_tiles, splits;
};

// wgmma shared-memory descriptor: 128-byte swizzle, LBO 16 B, SBO 1024 B.
__device__ __forceinline__ u64 smem_desc(u32 a) {
  return ((u64)((a & 0x3FFFF) >> 4)) | 0x4000004000010000ULL;
}

__device__ __forceinline__ void mbar_wait(u32 b, int parity) {
  asm volatile(
      "{.reg .pred q;W:mbarrier.try_wait.parity.shared::cta.b64 q,[%0],%1;@!q bra W;}" ::"r"(b), "r"(parity)
      : "memory");
}

extern "C" __global__ void __launch_bounds__(160, 1) router_hilo_gemm(const __grid_constant__ RouterParams params) {
  extern __shared__ __align__(1024) char smem[];
  // Layout: full barriers (4 x 8 B) | empty barriers (4 x 8 B) | ... | ring of 4 x 16 KB stages.
  u32 full_bar = ((u32)__cvta_generic_to_shared(smem) + 1023u) & ~1023u, empty_bar = full_bar + 32,
      ring = full_bar + 1024;
  // CTA index = (split * m_tiles + m_tile) * n_tiles + n_tile; 32-column output
  // tiles, 64-row input tiles, k_steps 64-wide K blocks per split.
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x, n_tiles = params.n >> 5,
      n_tile = cta % n_tiles, m_tile = (cta / n_tiles) % params.m_tiles, split = cta / (n_tiles * params.m_tiles),
      k_steps = params.k_blocks / params.splits, k_begin = split * k_steps, n_prefetch = min(4, k_steps);

  // Stage s: x tile (8 KB), then 32 hi rows (4 KB), then the matching 32 lo rows (4 KB).
  auto issue_stage = [&](int s, int kb) {
    u32 stage = ring + s * 16384, bar = full_bar + 8 * s;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],16384;" ::"r"(bar) : "memory");
    TMA_LOAD_2D(stage, (u64 *)params.tmap_x, kb * 64, m_tile * 64, bar);
    TMA_LOAD_2D(stage + 8192, (u64 *)params.tmap_w, kb * 64, n_tile * 32, bar);
    TMA_LOAD_2D(stage + 12288, (u64 *)params.tmap_w, kb * 64, params.n + n_tile * 32, bar);
  };

  PDL_WAIT
  if (!tid) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(full_bar + 8 * s));
      asm volatile("mbarrier.init.shared::cta.b64 [%0],4;" ::"r"(empty_bar + 8 * s));
    }
    asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
#pragma unroll 1
    for (int s = 0; s < n_prefetch; ++s) issue_stage(s, k_begin + s);
  }
  __syncthreads();

  // Producer warp: refill each stage once all 4 consumer warps released it.
  if (warp == 4) {
    if (!lane) {
#pragma unroll 1
      for (int i = 4, s = 0, phase = 0; i < k_steps; ++i) {
        mbar_wait(empty_bar + 8 * s, phase);
        issue_stage(s, k_begin + i);
        if (++s == 4) {
          s = 0;
          phase ^= 1;
        }
      }
    }
    return;
  }

  // Consumer warpgroup: 64 x 64 x 64 per stage as four m64n64k16 wgmma.
  float d[32]{};
  int s = 0, phase = 0, prev_s = 0;
#pragma unroll 1
  for (int i = 0; i < k_steps; ++i) {
    mbar_wait(full_bar + 8 * s, phase);
    u32 x_smem = ring + s * 16384, w_smem = x_smem + 8192;
    asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile(
          "{.reg .pred p;setp.ne.b32 p,1,0;wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
          "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},%32,%33,p,1,1,0,0;}"
          : ACC4(0), ACC4(4), ACC4(8), ACC4(12), ACC4(16), ACC4(20), ACC4(24), ACC4(28)
          : "l"(smem_desc(x_smem + 32 * j)), "l"(smem_desc(w_smem + 32 * j)));
    asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
    // Keep one wgmma group in flight; the stage read by the previous one is now free.
    asm volatile("wgmma.wait_group.sync.aligned 1;":::"memory");
    PIN_ACCUMULATORS
    if (i) {
      __syncwarp();
      if (!lane) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(empty_bar + 8 * prev_s) : "memory");
    }
    prev_s = s;
    if (++s == 4) {
      s = 0;
      phase ^= 1;
    }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
  PIN_ACCUMULATORS

  // wgmma m64n64 fragment: d[4j + 0/1] is row `local_row`, d[4j + 2/3] row
  // `local_row + 8`, columns 8j + local_col; d[q + 16] is the matching lo column.
  int local_row = 16 * warp + (lane >> 2), local_col = 2 * (lane & 3), row = m_tile * 64 + local_row;
  if (params.splits == 1) {
    float *o = params.out + row * params.n + n_tile * 32 + local_col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float *q = d + 4 * j;
      if (row < params.m) ((float2 *)o)[4 * j] = float2{q[0] + q[16], q[1] + q[17]};
      if (row + 8 < params.m) ((float2 *)(o + 8 * params.n))[4 * j] = float2{q[2] + q[18], q[3] + q[19]};
    }
    CONSUMER_BARRIER;
    PDL_LAUNCH_DEPENDENTS
    return;
  }

  // Split-K: write this split's 64 x 32 partial tile.
  int tile = m_tile * n_tiles + n_tile, num_tiles = params.m_tiles * n_tiles;
  float *partial = params.workspace + 64 + (split * num_tiles + tile) * 2048 + local_row * 32 + local_col;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float *q = d + 4 * j;
    ((float2 *)partial)[4 * j] = float2{q[0] + q[16], q[1] + q[17]};
    ((float2 *)(partial + 256))[4 * j] = float2{q[2] + q[18], q[3] + q[19]};
  }
  __threadfence();
  CONSUMER_BARRIER;
  // The last CTA of this tile resets the counter and reduces all partials.
  if (!tid) {
    int *counters = (int *)params.workspace;
    int last = (atomicAdd(counters + tile, 1) == params.splits - 1);
    if (last) *(volatile int *)(counters + tile) = 0;
    *(volatile int *)smem = last;
  }
  CONSUMER_BARRIER;
  if (*(volatile int *)smem) {
    float2 a[4]{}, b[4]{};
    float *tile_base = params.workspace + 64 + tile * 2048 + local_row * 32 + local_col;
#pragma unroll 1
    for (int q = 0; q < params.splits; ++q) {
      float *qp = tile_base + q * num_tiles * 2048;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 va, vb;
        asm volatile("ld.global.cg.v2.f32 {%0,%1},[%2];" : "=f"(va.x), "=f"(va.y) : "l"(qp + 8 * j));
        asm volatile("ld.global.cg.v2.f32 {%0,%1},[%2];" : "=f"(vb.x), "=f"(vb.y) : "l"(qp + 256 + 8 * j));
        a[j].x += va.x;
        a[j].y += va.y;
        b[j].x += vb.x;
        b[j].y += vb.y;
      }
    }
    float *o = params.out + row * params.n + n_tile * 32 + local_col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (row < params.m) ((float2 *)o)[4 * j] = a[j];
      if (row + 8 < params.m) ((float2 *)(o + 8 * params.n))[4 * j] = b[j];
    }
    CONSUMER_BARRIER;
    PDL_LAUNCH_DEPENDENTS
  }
}
"""

_Q16 = C.c_uint64 * 16
_F32 = torch.float32
_BF16 = torch.bfloat16
_SMEM_BYTES = 66560
_MODULES = {}
_WORKSPACES = {}
_is_capturing = torch.cuda.is_current_stream_capturing
# RouterParams: tmap_x, tmap_w, out, workspace, m, n, k_blocks, m_tiles, splits.
_PACK_PARAMS = struct.Struct("<128s128s2Q5i").pack_into


_sm90 = functools.lru_cache(1)(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0))


def _get_module(device_index):
    """Compile (once per device) and cache the kernel, its launcher and a params buffer."""
    if (entry := _MODULES.get(device_index)) is None:
        with torch.cuda.device(device_index):
            mod = _Cuda(_CUDA_SRC)
            kernel = mod.func("router_hilo_gemm", _SMEM_BYTES)
        params = (C.c_uint64 * 40)()  # RouterParams: 292 field bytes, padded to 320 by __align__(64)
        argv = (C.c_void_p * 1)(C.addressof(params))
        entry = _MODULES[device_index] = (mod, mod.launch_pdl, kernel, params, argv, C.addressof(argv))
    return entry


def _get_workspace(dev, n=256):
    """Zeroed split-K workspace: 64 tile counters + partial tiles (at least 2M floats)."""
    numel, device_index = max(1 << 21, 64 + (n << 10)), dev.index
    if (ws := _WORKSPACES.get(device_index)) is None or ws.numel() < numel:
        ws = _WORKSPACES[device_index] = torch.zeros((numel,), dtype=_F32, device=dev)
    return ws


def _encode_tensor_map(ptr, rows, cols, box_rows):
    """CUtensorMap for a row-major bf16 [rows, cols] matrix, box 64 cols x box_rows, 128B swizzle."""
    from cuda.bindings import driver as d

    u64, u32 = d.cuuint64_t, d.cuuint32_t
    err, tmap = d.cuTensorMapEncodeTiled(d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, u32(2), ptr,
        [u64(cols), u64(rows)], [u64(cols * 2)], [u32(64), u32(box_rows)], [u32(1), u32(1)],
        d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    assert not int(err), err
    return bytes(_Q16(*map(int, tmap.opaque)))


# Activation descriptors are cached by (pointer, rows, cols, box): CUDA-graph
# replays and the persistent buffers reuse the same few addresses.
_cached_tensor_map = functools.lru_cache(4096)(_encode_tensor_map)


def build(w):
    """Pack an FP32 router weight [n, k] for ``fwd``; None if the kernel does not apply.

    Returns (packed [2, n, k] bf16, weight tensor map, n, k, k_blocks, device,
    per-m_tiles launch configs). The configs are indexed by m_tiles = 1..4
    (m <= 256) and hold (splits, workspace floats needed, grid size, early launch).
    """
    n, k = w.shape
    if not (_sm90() and w.is_cuda and n > 31 and not n & 31 and k > 255 and not k & 63):
        return None
    packed = w.new_empty((2, n, k), dtype=_BF16)
    packed[0].copy_(w)  # hi = bf16(w)
    packed[1].copy_(w - packed[0].float())  # lo = bf16(w - hi)
    dev = w.get_device()
    if not _is_capturing():
        _get_module(dev)
        _get_workspace(w.device, n)
    k_blocks, n_tiles = k >> 6, n >> 5
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    cfgs = [None]
    for m_tiles in (1, 2, 3, 4):
        # Limit a one-tile router to 32 CTAs (256 experts): a full-machine grid
        # stalls the pre-expert GEMM on the other stream.
        splits = (4, 8, 4, 4)[m_tiles - 1]
        while splits > 1 and (k_blocks % splits or k_blocks < 4 * splits):
            splits >>= 1
        if m_tiles * n_tiles > 64:  # only 64 tile counters in the workspace
            splits = 1
        need = 64 + (splits * m_tiles * n_tiles << 11) if splits > 1 else 0
        grid = n_tiles * m_tiles * splits
        # A grid on most SMs skips the programmatic early launch: CTAs resident before the input is ready
        # would keep the pre-expert GEMM forked beside the router from starting.
        cfgs.append((splits, need, grid, 2 * grid <= sms))
    return packed, _encode_tensor_map(packed.data_ptr(), 2 * n, k, 32), n, k, k_blocks, dev, tuple(cfgs)


def fwd(x, wp):
    """FP32 logits ``x @ (hi + lo).T`` for bf16 x [m, k] and the output of ``build``."""
    packed, w_tmap, n, wk, k_blocks, dev, cfgs = wp
    if (x.ndim == 2 and 1 <= (m := x.shape[0]) <= 256 and (k := x.shape[1]) == wk and x.dtype is _BF16
        and x.get_device() == dev):
        m_tiles = (m + 63) >> 6
        splits, need, grid, early = cfgs[m_tiles]
        entry = _MODULES.get(dev)
        ws = _WORKSPACES.get(dev) if splits > 1 else None
        ready = entry is not None and (splits == 1 or (ws is not None and ws.numel() >= need))
        # While capturing a CUDA graph nothing may be compiled or allocated, so
        # the kernel is used only if it is ready; x must be 16-byte aligned for TMA.
        if (ready or not _is_capturing()) and not (
            x_ptr := (x if x.is_contiguous() else (x := x.contiguous())).data_ptr()) & 15:
            if entry is None:
                entry = _get_module(dev)
            if splits > 1 and (ws is None or ws.numel() < need):
                ws = _get_workspace(x.device, n)
            mod, launcher, kernel, params, _argv, argv_addr = entry
            out = x.new_empty((m, n), dtype=_F32)
            _PACK_PARAMS(params, 0, _cached_tensor_map(x_ptr, m, k, 64), w_tmap, out.data_ptr(),
                ws.data_ptr() if splits > 1 else 0, m, n, k_blocks, m_tiles, splits)
            (launcher if early else mod.launch_fn)(kernel, grid, 160, _SMEM_BYTES, argv_addr)
            return out
    if x.dtype is not _BF16:
        x = x.to(_BF16)
    a = torch.mm(x, packed[0].t(), out_dtype=_F32)
    a += torch.mm(x, packed[1].t(), out_dtype=_F32)
    return a
