# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
# licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# From keell0renz's prefill kernel (commit 8e30e1b, Apache-2.0). Changed: only the routed-expert path is kept, the route
# kernel reads a per-layer table, and kernels and host wrappers the routed experts never launch are left out.
"""Routed experts on one NVFP4 weight layout for every token count, on Hopper.

One layer's experts are repacked once into blocks that the fused kernel dequantizes in registers as the wgmma
A-operand; Marlin's layout is not kept. Python computes the plan's buffers; each launch below is one stream step, so a
CUDA graph can capture all of it. Intermediates stay FP32: stock rounds them to BF16, so outputs differ from stock's by
about 4e-3 relative on random inputs, with the same routes.
"""

from __future__ import annotations

import hashlib

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

from sglang.kernels.jit.utils import KERNEL_PATH

D_EXPERT = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
# Each (n-tile, k-stage) weight block holds KS * 128 code bytes + KS * 8 scale bytes.
KS, WBLK = 64, 4608
MIN_TILE_ROWS = 32  # smallest token tile; the plan's tile-count bound divides by this
MOE_TILE_SLACK = 64  # extra tile slots in the plan buffer, beyond the bound
MAX_PADDED_ROWS_PER_EXPERT = 256  # per-expert row allowance in the padded row buffer
FINE_MIN_T = 512  # from this token count, remainder tiles round to 32 rows
MOE_ORDER = 1
MOE_FINE_ORDER_SHIFT = (
    8  # bit 8 of the plan order and fused flags: fine remainder tiles
)
MOE_SMEM_SM90 = 227 * 1024  # dynamic shared memory of the fused kernel


@triton.jit
def _combine_kernel(
    y_ptr, rrow_ptr, lid_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, H: tl.constexpr
):
    offs = tl.arange(0, H)
    t = tl.program_id(0)
    pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)  # BF16 weight, applied as 1 + w
    acc = tl.zeros([H], dtype=tl.float32)
    # literal 8 (TOP_K): Triton does not capture plain-int module globals
    for k in tl.static_range(8):
        lid = tl.load(lid_ptr + t * 8 + k)
        if lid >= 0:
            row = tl.load(rrow_ptr + t * 8 + k)
            y = tl.load(y_ptr + row.to(tl.int64) * H + offs).to(tl.float32) * (
                tl.load(gs_ptr + lid) * pw
            )
            rr = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)
            acc += y * (rr * tl.load(w_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offs, acc.to(tl.bfloat16))


def _codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


# Nibble slot i (the old layout's 4i..4i+3) -> bit positions of (m0, m1, m2, sign) in the 32-bit word
# (see convert8 in _CUDA_SRC).
_CODE_POS = {
    3: (6, 7, 8, 15),
    7: (22, 23, 24, 31),
    2: (2, 3, 4, 11),
    6: (18, 19, 20, 27),
    1: (28, 29, 30, 5),
    5: (12, 13, 14, 21),
    0: (0, 1, 26, 9),
    4: (16, 17, 10, 25),
}  # dequant layout


def _repack(w, sf, gated):
    """w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, KS, WBLK]."""
    E, N, _ = w.shape
    n_tiles = N // 128
    dev = w.device
    if gated:
        nt = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(
            lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8
        ).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    # The output outlives this call and the temporaries below are several times its size. Returning the
    # cached blocks first keeps it out of a block a temporary used, which could then never be released.
    torch.cuda.empty_cache()
    out = torch.empty((E, n_tiles, KS, WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor(
        [3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev
    )  # (half, hk, b) order below
    pos = torch.tensor(
        [_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev
    )  # [8, 4]
    for e in range(E):
        c = _codes(w[e][perm]).to(torch.int32)  # [N, 4096]
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b]
        c = c.view(n_tiles, 2, 4, 2, 8, KS, 4, 2, 4, 2)
        # -> [nt, ks, wg, w, g, t, j, half, hk, b]
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(
            n_tiles, KS, 2, 4, 8, 4, 4, 8
        )
        # Nibble index for (half, hk, b): i = 3 - (half + 2*hk) + 4*b; flattened order (half, hk, b):
        # (0,0,0)->3 (0,0,1)->7 (0,1,0)->1 (0,1,1)->5 (1,0,0)->2 (1,0,1)->6 (1,1,0)->0 (1,1,1)->4
        # Bit layout read by convert8 (rotate + mask per register): code bit b of the code in nibble slot i goes to
        # bit _CODE_POS[i][b] (b: m0, m1, m2, sign).
        cb = (
            c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)
        ) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(
            torch.uint8
        )
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, KS, 4096)
        s = sf_u8[e][perm].view(
            n_tiles, 2, 4, 2, 8, KS, 4
        )  # rows [nt, wg, w, half, g]; cols [ks, j]
        s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(
            n_tiles, KS, 512
        )  # [nt, ks, wg, w, g, j, half]
        out[e, :, :, 4096:] = s
    return out


def _build(fast_scales: bool):
    cap = torch.cuda.get_device_capability()
    arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] == 9 else "")
    src = ("" if fast_scales else "#define MOE_FAST_SCALE 0\n") + _CUDA_SRC + GLUE
    name = "okc_moe_" + hashlib.sha1((src + CPP + arch).encode()).hexdigest()[:16]
    return load_inline(
        name,
        cpp_sources=CPP,
        cuda_sources=src,
        functions=["moe_route", "moe_gather_plan", "moe_init", "moe_fused"],
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-std=c++20",
            "--use_fast_math",
        ],
    )


_MODULES = {}


def load_kernels(fast_scales: bool):
    """The extension, built once per process and per scale decode; load_inline's file lock serializes the ranks."""
    mod = _MODULES.get(fast_scales)
    if mod is None:
        mod = _build(fast_scales)
        mod.moe_init(MOE_SMEM_SM90)
        _MODULES[fast_scales] = mod
    return mod


def scales_are_normal(*scales: torch.Tensor) -> bool:
    """The fast block-scale decode is exact only for E4M3 bytes 0x08..0x7E: no zero, subnormal, negative or NaN
    scale."""
    for s in scales:
        b = s.view(torch.uint8)
        if not bool(((b >= 0x08) & (b <= 0x7E)).all()):
            return False
    return True


def make_bank(*, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, fast_scales: bool) -> dict:
    """One layer's local experts, from [E, N, 2048] packed codes, [E, N, 256] block scales and [E] global scales."""
    w13r, w2r = _repack(w13, w13_sf, True), _repack(w2, w2_sf, False)
    w13_gs, w2_gs = w13_gs.float().contiguous(), w2_gs.float().contiguous()
    # "movable": the tensors whose first dimension is the expert; a placement moves their slices together.
    return {
        "mod": load_kernels(fast_scales),
        "fast": fast_scales,
        "w13r": w13r,
        "w2r": w2r,
        "w13_gs": w13_gs,
        "w2_gs": w2_gs,
        "movable": (w13r, w2r, w13_gs, w2_gs),
    }


def make_layer_state(*, router, router_bias, pre_norm, post_norm) -> dict:
    """One layer's constants. The norm weights stay as loaded, BF16, applied as 1 + w."""
    device = router.device
    router = router.float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return {
        # [512, 8192]: one GEMM gives both halves of the logits; moe_route adds them.
        "router_hilo": torch.cat([hi, lo], 0).contiguous(),
        "router_bias": router_bias.float().contiguous(),
        "pre_norm": pre_norm.contiguous(),
        "post_norm": post_norm.contiguous(),
        "ones32": torch.ones(LOCAL_EXPERTS, dtype=torch.float32, device=device),
        "none_i": torch.empty((0,), dtype=torch.int32, device=device),
        "none_f": torch.empty((0,), dtype=torch.float32, device=device),
        "none_b": torch.empty((0,), dtype=torch.bfloat16, device=device),
        "none_l": torch.empty((0,), dtype=torch.int64, device=device),
        # The kernel reads the table instead; only its signature still takes a start.
        "local_start": torch.zeros((1,), dtype=torch.int32, device=device),
        "nsm": torch.cuda.get_device_properties(device).multi_processor_count,
    }


def max_tiles(num_tokens: int) -> int:
    """Upper bound on the plan's tile count (min-size tiles + slack)."""
    return num_tokens * TOP_K // MIN_TILE_ROWS + MOE_TILE_SLACK


def work_buffer(num_tokens: int, device) -> torch.Tensor:
    """Zeroed int32 [per-expert counts: LOCAL_EXPERTS | work counter: 1 | tile done: max_tiles]."""
    return torch.zeros(
        (LOCAL_EXPERTS + 1 + max_tiles(num_tokens),), dtype=torch.int32, device=device
    )


def route(*, st: dict, bank: dict, expert_map, logits, work):
    """Top-8 and weights from [T, 512] FP32 logits (hi | lo), and this GPU's routes; expert_map is id -> slot or -1."""
    num_tokens = logits.shape[0]
    device = logits.device
    ids = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    weights = torch.empty((num_tokens, TOP_K), dtype=torch.float32, device=device)
    lid = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    pos = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    bank["mod"].moe_route(
        logits,
        st["router_bias"],
        st["local_start"],
        ids,
        weights,
        lid,
        pos,
        work[:LOCAL_EXPERTS],
        st["none_i"],
        st["none_i"],
        expert_map,
    )
    return ids, weights, lid, pos


def experts_forward(*, st: dict, bank: dict, pooled, weights, lid, pos, work):
    """This GPU's un-reduced MoE output [T, 4096] from the pooler's output [T, 4096]."""
    num_tokens = pooled.shape[0]
    device = pooled.device
    mod = bank["mod"]
    rows_max = num_tokens * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
    tiles_max = max_tiles(num_tokens)
    offsets = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=device)
    rows = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=device)
    tiles = torch.empty((tiles_max, 4), dtype=torch.int32, device=device)
    ntiles = torch.empty((1,), dtype=torch.int32, device=device)
    fine = 1 if num_tokens >= FINE_MIN_T else 0
    xt = torch.empty((rows_max, D_EXPERT), dtype=torch.bfloat16, device=device)
    rrow = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device=device)
    mod.moe_gather_plan(
        pooled,
        st["pre_norm"],
        lid,
        pos,
        work[:LOCAL_EXPERTS],
        xt,
        rrow,
        offsets,
        tiles,
        ntiles,
        rows,
        MOE_ORDER | (fine << MOE_FINE_ORDER_SHIFT),
        st["none_i"],
        st["none_i"],
    )
    inter = torch.empty((rows_max, D_EXPERT), dtype=torch.bfloat16, device=device)
    y = torch.empty((rows_max, D_EXPERT), dtype=torch.bfloat16, device=device)
    counters = work[LOCAL_EXPERTS:]
    mod.moe_fused(
        bank["w13r"],
        bank["w2r"],
        xt,
        inter,
        y,
        tiles,
        ntiles,
        bank["w13_gs"],
        bank["w2_gs"],
        st["nsm"],
        MOE_SMEM_SM90,
        counters[0:1],
        counters[1 : 1 + tiles_max],
        st["none_l"],
        fine << MOE_FINE_ORDER_SHIFT,
        st["none_i"],
        st["none_i"],
        rrow,
        lid,
        st["none_f"],
        st["post_norm"],
        st["none_b"],
    )
    out = torch.empty((num_tokens, D_EXPERT), dtype=torch.bfloat16, device=device)
    _combine_kernel[(num_tokens,)](
        y,
        rrow,
        lid,
        weights,
        st["ones32"],
        st["post_norm"],
        out,
        H=D_EXPERT,
        num_warps=8,
    )
    return out


CPP = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_moe_route(const float* logits, const float* bias, const int* lstart, int* ids, float* w, int* lid, int* pos,
    int* cnt,
                 int T, cudaStream_t st, int* tok_left, int* cq, const int* emap);
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt,
    int* rrow,
                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
                       int* row_tok, int* cq, int* qtail);
void k_moe_init(int smem);
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles,
    const int* ntiles,
                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg,
                     int flags,
                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
                 const int* lid, const float* topw, const void* pw, void* out, int T);
static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }

void moe_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor lstart, torch::Tensor ids, torch::Tensor w,
               torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt, torch::Tensor tok_left, torch::Tensor cq,
                   torch::Tensor emap) {
  k_moe_route(logits.data_ptr<float>(), bias.data_ptr<float>(), lstart.data_ptr<int>(), ids.data_ptr<int>(),
      w.data_ptr<float>(),
              lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(), (int)logits.size(0), cur(),
              tok_left.numel() ? tok_left.data_ptr<int>() : nullptr, cq.numel() ? cq.data_ptr<int>() : nullptr,
              emap.numel() ? emap.data_ptr<int>() : nullptr);
}
void moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
                     torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles,
                         torch::Tensor ntiles,
                     torch::Tensor rows, int64_t order, torch::Tensor cit, torch::Tensor tok) {
  // CIT (cit.numel() > 0): queue tail = cit[numel - 3]; tok = [tok_left (T) | cq (T) | row_tok]
  const bool on = cit.numel() > 0;
  const int T = (int)p.size(0);
  int* tk = on ? tok.data_ptr<int>() : nullptr;
  k_moe_gather_plan(p.data_ptr(), gw.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(),
      xt.data_ptr(),
                    rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(),
                        rows.data_ptr<int>(),
                    (int)order, T, cur(), on ? tk + 2 * T : nullptr, on ? tk + T : nullptr,
                    on ? cit.data_ptr<int>() + (cit.numel() - 3) : nullptr);
}
void moe_init(int64_t smem) { k_moe_init((int)smem); }
void moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y,
    torch::Tensor tiles,
               torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem,
                   torch::Tensor counter,
               torch::Tensor done, torch::Tensor dbg, int64_t flags, torch::Tensor cit, torch::Tensor tok,
                   torch::Tensor rrow,
               torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {
  // CIT (cit.numel() > 0): cit = [max tiles GEMM2 counters | head, tail, error, pad]; tok = [tok_left (T) | cq (T) |
  // row_tok]
  const bool on = cit.numel() > 0;
  const int T = (int)rrow.size(0);
  int* c = on ? cit.data_ptr<int>() : nullptr;
  int* tk = on ? tok.data_ptr<int>() : nullptr;
  k_moe_fused(w13.data_ptr(), w2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
              ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem,
                  counter.data_ptr<int>(),
              done.data_ptr<int>(), dbg.numel() ? dbg.data_ptr() : nullptr, (int)flags, cur(),
              c, on ? c + (cit.numel() - 4) : nullptr, tk, on ? tk + T : nullptr, on ? tk + 2 * T : nullptr,
              rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(),
                  on ? out.data_ptr() : nullptr, T);
}
"""


GLUE = r"""
#include <cuda_runtime.h>
using namespace okc_moe;

template <typename... KArgs, typename... Args>
static inline void okc_launch(void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, ((KArgs)args)...);
}
void k_moe_route(const float* logits, const float* bias, const int* lstart, int* ids, float* w, int* lid, int* pos,
    int* cnt,
                 int T, cudaStream_t st, int* tok_left, int* cq, const int* emap) {
  okc_launch(moe_route_kernel, dim3((T + ROUTE_WARPS - 1) / ROUTE_WARPS), dim3(ROUTE_WARPS * 32), 0, st, logits, bias,
      lstart, ids, w, lid, pos, cnt, T,
             tok_left, cq, emap);
}
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt,
    int* rrow,
                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st,
                       int* row_tok, int* cq, int* qtail) {
  okc_launch(moe_gather_kernel<true>, dim3(T + 32 * MOE_PADFILL_PARTS), dim3(256), 0, st,
      (const __nv_bfloat16*)p, (const __nv_bfloat16*)gw, lid, pos, (const int*)nullptr, counts, (uint8_t*)xt, rrow, T,
             offsets, (int4*)tiles, ntiles, rows, order, row_tok, cq, qtail);
}
static Args make_args(const void* wrep, const void* xt, const int* tiles, const int* ntiles, const float* gscale,
    void* out,
                      int NT, int smem, int* counter) {
  Args a;
  a.wrep = (const uint8_t*)wrep; a.xt = (const uint8_t*)xt; a.tiles = (const int4*)tiles; a.ntiles = ntiles;
  a.gscale = gscale; a.out = (uint8_t*)out; a.NT = NT; a.smem_bytes = smem; a.counter = counter; a.flags = 0;
      a.mul16 = 16u; a.mul64 = 64u;
  return a;
}
void k_moe_fused(const void* w13, const void* w2, const void* xt, void* inter, void* y, const int* tiles,
    const int* ntiles,
                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, void* dbg,
                     int flags,
                 cudaStream_t st, int* cit, int* qctl, int* tok_left, int* cq, const int* row_tok, const int* rrow,
                 const int* lid, const float* topw, const void* pw, void* out, int T) {
  FusedArgs fa;
  fa.cit = cit; fa.qctl = qctl; fa.tok_left = tok_left; fa.cq = cq; fa.row_tok = row_tok; fa.rrow = rrow; fa.lid = lid;
  fa.topw = topw; fa.pw = (const __nv_bfloat16*)pw; fa.out = (__nv_bfloat16*)out; fa.T = T;
  fa.dbg = (unsigned long long*)dbg;
  fa.flags = flags;
  fa.g1 = make_args(w13, xt, tiles, ntiles, gs13, inter, 64, smem, counter);
  fa.g2 = make_args(w2, inter, tiles, ntiles, gs2, y, 32, smem, counter);
  fa.g1.flags = flags;
  fa.g2.flags = flags;
  fa.done = done;
  if ((fa.flags >> 8) & 1)  // bit 8: fine remainder tiles (the plan used the same flag)
    okc_launch(moe_fused_persistent<1>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
  else
    okc_launch(moe_fused_persistent<0>, dim3((unsigned)nctas), dim3(MOE_FUSED_THREADS), (size_t)smem, st, fa);
}
void k_moe_init(int smem) {
  cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
}
"""


_CUDA_SRC = (KERNEL_PATH / "csrc" / "muse_spark" / "okc_moe.cuh").read_text(
    encoding="utf-8"
)
