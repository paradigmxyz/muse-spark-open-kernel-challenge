"""NVFP4 MoE for MuseSpark1x on SM90 over i4's "wc" blocks (8- or 6-bit scales), repacked at load; i4's decode
kernel and a persistent kernel, no host syncs. Marlin's operand, FP32 accumulation, rounding, SwiGLU and finalize;
only FP32 summation orders differ."""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Optional, Tuple

import torch

_DIR = Path(__file__).resolve().parents[2] / "jit" / "csrc" / "gemm" / "marlin_moe"
_DECL = (
    "void moe_init(); std::vector<torch::Tensor> moe_forward(torch::Tensor x, torch::Tensor topk_ids, "
    "torch::Tensor expert_map, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor w2, torch::Tensor w2_gs, "
    "bool s6, int64_t num_sms, torch::Tensor rt, torch::Tensor stats, torch::Tensor p13, torch::Tensor p2, "
    "std::vector<int64_t> ready, std::vector<int64_t> peers, int64_t opairs); "
    "int64_t moe_repack(torch::Tensor codes, torch::Tensor sf, torch::Tensor out, bool gated, bool s6);"
)
_PULL_DECL = (
    "void moe_pull(torch::Tensor ids, torch::Tensor base, torch::Tensor rt, torch::Tensor gs, torch::Tensor p13, "
    "torch::Tensor p2, std::vector<int64_t> cfg);"
)
NUM_LOCAL_EXPERTS = 32
HIDDEN = INTER = 4096
# i4's decode kernel configs cover 2 .. DECODE_LIMIT tokens: MW words of 32 token bits, MW <= 32 (a 1024-token config
# has at most 160 tiles, within the 256 per-tile counters each launch clears).
DECODE_LIMIT = 1024
# Per scale format: (largest M, (NT, NS, MW, dynamic smem bytes)) of i4's kernels (RW 8, KS2 1). MW 32's routing
# tables leave room for two weight stages only.
_DECODE_CFGS = {
    True: ((32, (4, 4, 1, 232448)), (64, (4, 4, 2, 232448)), (128, (8, 3, 4, 228352)), (256, (8, 3, 8, 232448)),
           (512, (8, 3, 16, 228352)), (1024, (8, 2, 32, 176128))),
    False: ((32, (4, 3, 1, 182272)), (64, (4, 3, 2, 182272)), (128, (8, 3, 4, 231424)), (256, (8, 2, 8, 164864)),
            (512, (8, 3, 16, 231424)), (1024, (8, 2, 32, 178176))),
}
# GEMM2 k-split partials per pair: the RW 8 configs split a tile's k in KSX = 4 parts.
_DECODE_K_SPLITS = 4
# Decode workspace: counters (two self-clearing halves + parity word) and per-CTA scratch.
_DECODE_CTR_INTS = 65536 + 16384 + 64
_DECODE_SCRATCH_BYTES_PER_CTA = 64 * 1040
_DECODE_CPP = r"""
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
extern "C" int i4n_init();
extern "C" int i4n_launch(int nt, int ns, int mw, int smem, int grid, cudaStream_t stream, const void* x,
                          const int* ids, const float* topk_w, int M, int local_start, const unsigned char* wc13,
                          const unsigned char* wc2, const float* gs13, const float* gs2, const float* nw1, void* inter,
                          void* xs, float* ypart, void* yh, void* out, int* ctr, void* scratch);
void decode_init() { C10_CUDA_CHECK((cudaError_t)i4n_init()); }
void decode(torch::Tensor x, torch::Tensor ids, torch::Tensor topk_w, int64_t local_start, torch::Tensor wc13,
            torch::Tensor wc2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw1, torch::Tensor inter,
            torch::Tensor xs, torch::Tensor ypart, torch::Tensor yh, torch::Tensor out, torch::Tensor ctr,
            torch::Tensor scratch, int64_t nt, int64_t ns, int64_t mw, int64_t smem, int64_t grid) {
  const int64_t M = x.size(0);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == 4096 &&
              ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.numel() == M * 8 &&
              topk_w.scalar_type() == at::kFloat && topk_w.is_contiguous() && topk_w.numel() == M * 8 &&
              gs13.scalar_type() == at::kFloat && gs2.scalar_type() == at::kFloat && gs13.numel() >= 32 &&
              gs2.numel() >= 32 && nw1.scalar_type() == at::kFloat && nw1.numel() == 4096 && wc13.is_contiguous() &&
              wc2.is_contiguous() && out.is_contiguous() && out.numel() == M * 4096, "bad i4 decode arguments");
  C10_CUDA_CHECK((cudaError_t)i4n_launch(
      (int)nt, (int)ns, (int)mw, (int)smem, (int)grid, at::cuda::getCurrentCUDAStream(), x.data_ptr(),
      ids.data_ptr<int>(), topk_w.data_ptr<float>(), (int)M, (int)local_start, wc13.data_ptr<uint8_t>(),
      wc2.data_ptr<uint8_t>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), nw1.data_ptr<float>(), inter.data_ptr(),
      xs.data_ptr(), ypart.data_ptr<float>(), yh.data_ptr(), out.data_ptr(), ctr.data_ptr<int>(), scratch.data_ptr()));
}
"""
_DECODE_CU = r"""
#include <cuda_runtime.h>
#include "muse_spark_i4_decode.cuh"
#ifdef I4N_S6
#define I4N_CFGS(X) X(4, 4, 1) X(4, 4, 2) X(8, 3, 4) X(8, 3, 8) X(8, 3, 16) X(8, 2, 32)
#else
#define I4N_CFGS(X) X(4, 3, 1) X(4, 3, 2) X(8, 3, 4) X(8, 2, 8) X(8, 3, 16) X(8, 2, 32)
#endif
#define I4N_INST(NT, NS, MW) INST(8, NT, 1, NS, MW)
I4N_CFGS(I4N_INST)
typedef void (*i4n_kernel_t)(Params);
static i4n_kernel_t i4n_pick(int nt, int ns, int mw) {
#define I4N_PICK(NT, NS, MW) if (nt == NT && ns == NS && mw == MW) return moe_8_##NT##_1_##NS##_##MW;
  I4N_CFGS(I4N_PICK)
  return nullptr;
}
extern "C" int i4n_init() {
#define I4N_SMEM(NT, NS, MW) \
  if (cudaError_t e = cudaFuncSetAttribute(moe_8_##NT##_1_##NS##_##MW, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448)) return e;
  I4N_CFGS(I4N_SMEM)
  return 0;
}
// The wc blocks stand in for every other weight copy Params names (none is read).
extern "C" int i4n_launch(int nt, int ns, int mw, int smem, int grid, cudaStream_t stream, const void* x,
                          const int* ids, const float* topk_w, int M, int local_start, const unsigned char* wc13,
                          const unsigned char* wc2, const float* gs13, const float* gs2, const float* nw1, void* inter,
                          void* xs, float* ypart, void* yh, void* out, int* ctr, void* scratch) {
  const i4n_kernel_t k = i4n_pick(nt, ns, mw);
  if (!k) return (int)cudaErrorInvalidValue;
  const u32 *w13 = reinterpret_cast<const u32*>(wc13), *w2 = reinterpret_cast<const u32*>(wc2);
  Params p = {static_cast<const u16*>(x), ids, topk_w, M, local_start, w13, wc13, gs13, w2, wc2, gs2, nw1,
              static_cast<u16*>(inter), ypart, static_cast<u16*>(out), ctr, 8 * M, static_cast<u16*>(xs), nullptr,
              nullptr, static_cast<u16*>(yh), wc13, wc2, wc13, wc2, w13, static_cast<const u32*>(scratch), wc13, wc2};
  k<<<grid, 384, smem, stream>>>(p);
  return (int)cudaGetLastError();
}
"""


def is_supported(*, hidden_size: int, intermediate_size: int, num_local_experts: int, top_k: int,
                 dtype: torch.dtype, device_capability: Optional[Tuple[int, int]]) -> bool:
    return (device_capability is not None and device_capability[0] == 9 and dtype == torch.bfloat16
            and hidden_size == HIDDEN and intermediate_size == INTER and num_local_experts == NUM_LOCAL_EXPERTS
            and top_k == 8)


@functools.cache
def _ext():
    from torch.utils.cpp_extension import load_inline

    # --use_fast_math as silu_and_mul's JIT build, so the fused SwiGLU rounds the same way.
    ext = load_inline(
        name="muse_spark_moe_native_wc", cpp_sources=_DECL,
        cuda_sources=(_DIR / "muse_spark_moe_native.cu").read_text(), functions=["moe_init", "moe_forward", "moe_repack"],
        extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "--use_fast_math", "-std=c++20"],
        extra_include_paths=[str(_DIR)])
    ext.moe_init()
    return ext


@functools.cache
def _pull_ext():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name="muse_spark_moe_pull", cpp_sources=_PULL_DECL, cuda_sources=(_DIR / "muse_spark_moe_pull.cu").read_text(),
        functions=["moe_pull"], extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-std=c++20"])


@functools.cache
def _decode_ext(s6: bool):
    from torch.utils.cpp_extension import load_inline

    # No fast math (NVRTC's defaults, as i4 was verified).
    ext = load_inline(
        name=f"muse_spark_i4_decode_{'s6' if s6 else 's8'}", cpp_sources=_DECODE_CPP, cuda_sources=_DECODE_CU,
        functions=["decode_init", "decode"],
        extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-std=c++20"] + (["-DI4N_S6"] if s6 else []),
        extra_include_paths=[str(_DIR)])
    ext.decode_init()
    return ext


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.cache
def _decode_workspace(device_index: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Counters and per-CTA scratch, shared by every layer."""
    dev = torch.device("cuda", device_index)
    ctr = torch.zeros(_DECODE_CTR_INTS, dtype=torch.int32, device=dev)
    scratch = torch.empty(_num_sms(device_index) * _DECODE_SCRATCH_BYTES_PER_CTA, dtype=torch.uint8, device=dev)
    return ctr, scratch


def expert_bytes(rows: int, *, s6: bool) -> int:
    """Bytes of one expert matrix of ``rows`` x 4096 in wc blocks."""
    return 16 * (rows // 256) * (32768 + (3072 if s6 else 4096))


def scales_fit_6bit(scales: torch.Tensor) -> bool:
    """Whether i4's 6-bit fields hold every E4M3 scale: 0x40..0x7F, or zero / subnormal (zeroed as Marlin)."""
    b = scales.view(torch.uint8)
    return bool((((b >= 0x40) & (b < 0x80)) | (b < 0x08)).all())


def repack_(codes: torch.Tensor, scales: torch.Tensor, *, gated: bool, s6: bool) -> torch.Tensor:
    """[E, N, 2048] E2M1 + [E, N, 256] E4M3 -> wc blocks [E, 16, N/256, 32768 + 3072 | 4096] uint8. ``gated``: rows
    [0, N/2) gate, [N/2, N) up."""
    num_experts, n, _ = codes.shape
    out = torch.empty((num_experts, 16, n // 256, 32768 + (3072 if s6 else 4096)), dtype=torch.uint8,
                      device=codes.device)
    ext = _ext()
    for e in range(num_experts):
        bad = ext.moe_repack(codes[e].contiguous(), scales[e].contiguous().view(torch.uint8), out[e], gated, s6)
        if bad:
            raise ValueError(f"NVFP4 expert {e}: a negative or NaN E4M3 block scale (flags {bad})")
    return out


def expert_outputs(hidden_states: torch.Tensor, topk_ids: torch.Tensor, expert_map: Optional[torch.Tensor], *,
                   w13: torch.Tensor, w13_global_scale: torch.Tensor, w2: torch.Tensor,
                   w2_global_scale: torch.Tensor, s6: bool, replicas: Optional[Tuple[torch.Tensor, ...]] = None,
                   ready: Tuple[int, ...] = (), peers: Tuple[int, ...] = (), opairs: int = 0,
                   pull: Optional[tuple] = None) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Marlin's contract: BF16 [tokens, top_k, hidden] (non-local rows unwritten), int32 local ids (-1: other ranks').
    ``expert_map`` None: local ``topk_ids``. ``replicas`` (table, stats, pool w13, pool w2): global ``topk_ids``, local
    ids are slots. ``ready``: (CUDA event handle, first, end token) triples, each range read once its event fired.
    ``opairs``: route row p goes to row p % opairs at device pointer ``peers[p // opairs]``, none returned."""
    num_tokens, top_k = topk_ids.shape
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    none = ids.new_empty((0,))
    if pull is not None:
        table, scales, config = pull
        _pull_ext().moe_pull(ids, replicas[0], table, scales, replicas[2], replicas[3], config)
        replicas, w13_global_scale, w2_global_scale = (table, *replicas[1:]), scales[0], scales[1]
    out, local_ids = _ext().moe_forward(x, ids, none if expert_map is None else expert_map, w13, w13_global_scale, w2,
                                        w2_global_scale, s6, _num_sms(x.device.index), *(replicas or (none,) * 4),
                                        list(ready), list(peers), opairs)
    return None if opairs else out.view(num_tokens, top_k, -1), local_ids.view(num_tokens, top_k)


def decode_outputs(hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, *,
                   local_start: int, w13: torch.Tensor, w2: torch.Tensor, w13_scale: torch.Tensor,
                   w2_scale: torch.Tensor, norm_weight: torch.Tensor, s6: bool,
                   out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """BF16 [tokens, hidden]: sum over this rank's routes of weight x rms_norm(norm_weight x expert output), eps 1e-8;
    local ``topk_ids`` from ``local_start``; FP32 BF16-rounded scales; 2 <= tokens <= DECODE_LIMIT."""
    num_tokens = hidden_states.shape[0]
    nt, ns, mw, smem = next(cfg for bound, cfg in _DECODE_CFGS[s6] if num_tokens <= bound)
    pairs, rows = 8 * num_tokens, 8 * nt
    dev = hidden_states.device
    tiles = NUM_LOCAL_EXPERTS + math.ceil(pairs / rows)
    inter = torch.empty(tiles * 16 * rows * 264, dtype=torch.bfloat16, device=dev)
    xs = torch.empty_like(inter)
    ypart = torch.empty((_DECODE_K_SPLITS, pairs, HIDDEN), dtype=torch.float32, device=dev)
    yh = torch.empty((pairs, HIDDEN), dtype=torch.bfloat16, device=dev)
    if out is None:
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    ctr, scratch = _decode_workspace(dev.index)
    _decode_ext(s6).decode(hidden_states.contiguous(), topk_ids.to(torch.int32).contiguous(),
                           topk_weights.to(torch.float32).contiguous(), local_start, w13, w2, w13_scale, w2_scale,
                           norm_weight, inter, xs, ypart, yh, out, ctr, scratch, nt, ns, mw, smem,
                           _num_sms(dev.index))
    return out


def _zero_experts(hidden_size: int, intermediate_size: int, s6: bool):
    dev = torch.device("cuda", torch.cuda.current_device())
    n13, n2 = expert_bytes(2 * intermediate_size, s6=s6), expert_bytes(hidden_size, s6=s6)
    return (torch.zeros((NUM_LOCAL_EXPERTS, n13), dtype=torch.uint8, device=dev),
            torch.zeros((NUM_LOCAL_EXPERTS, n2), dtype=torch.uint8, device=dev))


def warmup(*, hidden_size: int, intermediate_size: int) -> None:
    """Builds the fused kernel and runs each scale format on zero weights."""
    dev = torch.device("cuda", torch.cuda.current_device())
    gs = torch.zeros((NUM_LOCAL_EXPERTS,), dtype=torch.bfloat16, device=dev)
    for s6 in (True, False):
        w13, w2 = _zero_experts(hidden_size, intermediate_size, s6)
        topk_ids = torch.full((1, 8), -1, dtype=torch.int32, device=dev)
        topk_ids[:, 0] = 0
        expert_outputs(torch.zeros((1, hidden_size), dtype=torch.bfloat16, device=dev), topk_ids, None,
                       w13=w13, w13_global_scale=gs, w2=w2, w2_global_scale=gs, s6=s6)
        del w13, w2


def warmup_decode(*, hidden_size: int, intermediate_size: int) -> None:
    """Builds both decode extensions and runs every config on zero weights."""
    dev = torch.device("cuda", torch.cuda.current_device())
    scale = torch.zeros((NUM_LOCAL_EXPERTS,), dtype=torch.float32, device=dev)
    norm = torch.ones((hidden_size,), dtype=torch.float32, device=dev)
    for s6 in (True, False):
        w13, w2 = _zero_experts(hidden_size, intermediate_size, s6)
        for num_tokens in (8, 64, 128, 256, 512, 1024):
            ids = torch.full((num_tokens, 8), -1, dtype=torch.int32, device=dev)
            ids[:, 0] = 0
            decode_outputs(torch.zeros((num_tokens, hidden_size), dtype=torch.bfloat16, device=dev), ids,
                           torch.ones((num_tokens, 8), dtype=torch.float32, device=dev), local_start=0, w13=w13,
                           w2=w2, w13_scale=scale, w2_scale=scale, norm_weight=norm, s6=s6)
        del w13, w2
