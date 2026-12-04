"""Fused NVFP4 experts for eligible sm_90a local shards.

Use 32 of 256 experts, top-8 routing, 4096-wide BF16 activations, and exact
scale decoding in layers 1 through 60. Unsupported banks retain stock Marlin.
Decode, legacy prefill, and wide prefill mirror stock Marlin epilogues.
Each rounds the FP32 sum to BF16, applies the BF16 global scale, and rounds
to BF16 again. FP32 sums and products can differ in operation order.
"""

# Copyright 2026 alygg77. Licensed under the Apache License, Version 2.0.
# Adapted from https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a.
# Portions Copyright vjeux, https://github.com/vjeux/okc-2026, commit f35a41e.
# These portions are licensed under the Apache License, Version 2.0.

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.muse_spark_moe_pack import (
    _kperm_rows,
    _scales_prmt_exact,
    _wgs_copy,
)

logger = logging.getLogger(__name__)
CAPACITY = 384
PREFILL_MIN_ROWS = 512
PREFILL_ROWS = 8192
LEGACY_PREFILL_ROWS = 1536
WIDE_MIN_ROUTES_PER_EXPERT = 64
WIDE_TILE_ROWS = 256
EMAX = CAPACITY * 8
WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)
DECODE = "main"
LEGACY_PREFILL = "prefill"
WIDE_PREFILL = "wide"
VARIANTS = {
    "main": (
        "-DOKC_NW=16",
        "-DOKC_FAST1=0",
        "-DOKC_EPI4=0",
        "-DOKC_WGS=1",
        "-DOKC_K=2",
    ),
}
CPP = """
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor>, std::vector<torch::Tensor>,
             torch::Tensor,
             torch::Tensor, torch::Tensor, torch::Tensor,
             int64_t, int64_t, int64_t, bool);
int64_t capture_id();
void arch_probe(torch::Tensor);
"""
PROBE = """
int64_t capture_id() {
  cudaStreamCaptureStatus status;
  unsigned long long id = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(
      at::cuda::getCurrentCUDAStream(), &status, &id));
  return status == cudaStreamCaptureStatusActive ? (int64_t)id : 0;
}

__global__ void muse_probe(int* out, int cooperative) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  *out = cooperative;
#else
  *out = 0;
#endif
}
void arch_probe(torch::Tensor out) {
  int device = 0, cooperative = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &cooperative, cudaDevAttrCooperativeLaunch, device));
  muse_probe<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(
      (int*)out.data_ptr(), cooperative);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


@lru_cache(maxsize=4)
def _module(name="main"):
    from torch.utils.cpp_extension import load_inline

    path = Path(__file__).with_name("muse_spark_moe_port.cu")
    return load_inline(
        name="muse_nvfp4_experts_" + name,
        cpp_sources=CPP,
        cuda_sources=path.read_text() + PROBE,
        functions=["okc_run", "arch_probe", "capture_id"],
        extra_cflags=["-std=c++20"],
        extra_cuda_cflags=[
            "-std=c++20",
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-DOKC_NS=3",
            "-DOKC_NSF=3",
            "-DOKC_PRMTSC=1",
            "-DOKC_DQ7=1",
            *VARIANTS["main"],
            f"-DOKC_PREFILL={('main', 'prefill', 'wide').index(name)}",
        ],
        no_implicit_headers=True,
    )


# SGLang serializes graph replay on its forward stream, as its shared graph pool
# requires. Captured banks share one entry; eager streams keep separate entries.
_CAPTURE_SCRATCH = {}
_STREAM_SCRATCH = {}


def _make_scratch(device):
    integer = torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=device)
    floating = torch.empty(
        EMAX + EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=device
    )
    floating[:EMAX].zero_()
    floating[EMAX + EMAX * 4096 :].zero_()
    return [
        integer,
        floating,
        torch.empty((EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=device),
    ]


@dataclass
class ExpertBank:
    weights: list
    local_start: int
    grid: int
    norm: torch.Tensor | None = None
    cooperative: bool = True

    def workspace(self, device, module):
        if module.capture_id():
            return _CAPTURE_SCRATCH[str(device)]
        stream = torch.cuda.current_stream(device).cuda_stream
        key = (str(device), stream)
        if key not in _STREAM_SCRATCH:
            _STREAM_SCRATCH[key] = _make_scratch(device)
        return _STREAM_SCRATCH[key]

    def forward(self, x, scores, ids, local_start):
        if local_start != self.local_start:
            message = "Expert bank used with another rank's offset"
            raise ValueError(message)
        ids = ids.to(torch.int32).contiguous()
        if ids.data_ptr() & 15:
            ids = ids.clone()
        scores = scores.to(torch.float32).contiguous()
        output = torch.empty_like(x)
        weights = list(self.weights)
        weights[7] = self.norm
        module = _module(DECODE)
        if x.shape[0] > PREFILL_MIN_ROWS:
            for start in range(0, x.shape[0], PREFILL_ROWS):
                stop = min(start + PREFILL_ROWS, x.shape[0])
                rows = stop - start
                if rows * 8 // WIDE_TILE_ROWS < WIDE_MIN_ROUTES_PER_EXPERT:
                    name = LEGACY_PREFILL if rows > PREFILL_MIN_ROWS else DECODE
                    module = _module(name)
                    scratch = self.workspace(x.device, module)
                    chunk = LEGACY_PREFILL_ROWS if name == LEGACY_PREFILL else CAPACITY
                    for offset in range(start, stop, chunk):
                        end = min(offset + chunk, stop)
                        module.okc_run(
                            weights,
                            scratch,
                            x[offset:end],
                            ids[offset:end],
                            scores[offset:end],
                            output[offset:end],
                            local_start,
                            32,
                            self.grid,
                            self.cooperative,
                        )
                    continue
                module = _module(WIDE_PREFILL)
                capacity = rows * 8 + 32 * 32
                tiles = (rows * 8 + WIDE_TILE_ROWS - 1) // WIDE_TILE_ROWS + 32
                prefill_scratch = [
                    torch.empty(
                        112 + capacity + rows * 8 + tiles * 4,
                        dtype=torch.int32,
                        device=x.device,
                    ),
                    torch.empty(
                        2 * capacity * 4096, dtype=torch.bfloat16, device=x.device
                    ),
                ]
                module.okc_run(
                    weights,
                    prefill_scratch,
                    x[start:stop],
                    ids[start:stop],
                    scores[start:stop],
                    output[start:stop],
                    local_start,
                    32,
                    self.grid,
                    self.cooperative,
                )
                del prefill_scratch
            return output
        scratch = self.workspace(x.device, module)
        for start in range(0, x.shape[0], CAPACITY):
            stop = min(start + CAPACITY, x.shape[0])
            module.okc_run(
                weights,
                scratch,
                x[start:stop],
                ids[start:stop],
                scores[start:stop],
                output[start:stop],
                local_start,
                32,
                self.grid,
                self.cooperative,
            )
        return output


def _decline(layer, reason):
    logger.info(
        "Muse public experts offset=%s: %s; use Marlin",
        getattr(layer, "local_expert_offset", "unknown"),
        reason,
    )
    return None


def prepare_bank(layer):
    if not (
        envs.SGLANG_MUSE_MOE_PORT.get() == "1"
        and envs.SGLANG_MUSE_MOE_PREFILL.get() != "stock"
        and 1 <= layer.port_layer_idx <= 60
    ):
        return None
    if not (
        layer._sm_major == 9
        and layer.hidden_size == layer.intermediate_size_per_partition == 4096
        and layer.num_local_experts == 32
        and layer.global_num_experts == 256
        and layer.top_k == 8
        and layer.params_dtype == torch.bfloat16
        and layer.quant_config.group_size == 16
        and layer.local_expert_offset in range(0, 256, 32)
    ):
        return _decline(layer, "unsupported device or bank shape")
    w13, w2 = layer.gate_up_proj, layer.down_proj
    s13, s2 = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    gs13, gs2 = layer.gate_up_proj_weight_scale_2, layer.down_proj_weight_scale_2
    if not (
        w13.dtype == w2.dtype == torch.uint8
        and tuple(w13.shape) == (32, 8192, 2048)
        and tuple(w2.shape) == (32, 4096, 2048)
        and s13.dtype == s2.dtype == torch.float8_e4m3fn
        and tuple(s13.shape) == (32, 8192, 256)
        and tuple(s2.shape) == (32, 4096, 256)
        and gs13.dtype == gs2.dtype == torch.float32
    ):
        return _decline(layer, "unexpected weight or scale layout")
    if not _scales_prmt_exact(s13, s2):
        return _decline(layer, "scale decode ineligible")
    if gs13.shape == (32, 2):
        # Marlin carries one global scale per expert. As stock does, use the gate
        # column for gate and up; the post-expert norm cancels the constant up gain.
        gs13 = gs13[:, 0]
    if gs13.numel() != 32 or gs2.numel() != 32:
        return _decline(layer, "unexpected global scale count")
    # Stock multiplies the BF16 scale by 2^119, so a scale near 512 overflows there.
    if not bool(
        (torch.isfinite(gs13) & (gs13 > 0) & (gs13 <= 256)).all()
        & (torch.isfinite(gs2) & (gs2 > 0) & (gs2 <= 256)).all()
    ):
        return _decline(layer, "global scale outside the supported range")
    grid = torch.cuda.get_device_properties(w13.device).multi_processor_count
    if grid > 132:
        return _decline(layer, "more than 132 multiprocessors")
    try:
        probe = torch.zeros(1, dtype=torch.int32, device=w13.device)
        for name in (DECODE, LEGACY_PREFILL, WIDE_PREFILL):
            _module(name).arch_probe(probe)
            if not bool(probe.item()):
                return _decline(layer, "architecture probe failed")
    except RuntimeError:
        logger.exception("Muse public expert build failed; use Marlin")
        return None
    # Freed originals from earlier banks must not be split by the allocations below.
    torch.cuda.empty_cache()
    if str(w13.device) not in _CAPTURE_SCRATCH:
        _CAPTURE_SCRATCH[str(w13.device)] = _make_scratch(w13.device)
    rb, g = torch.arange(512, device=w13.device), torch.arange(8, device=w13.device)
    rows_a = torch.stack((8 * rb[:, None] + g, 4096 + 8 * rb[:, None] + g), 1).reshape(
        -1
    )
    rows_b = torch.arange(4096, device=w13.device)
    wgs_a, wgs_b = (
        _pack_bank(w13, s13, _kperm_rows(rows_a)),
        _pack_bank(w2, s2, rows_b),
    )
    dummy = torch.empty(0, dtype=torch.uint8, device=w13.device)
    weights = [
        dummy,
        dummy,
        gs13.contiguous(),
        dummy,
        dummy,
        gs2.reshape(32).contiguous(),
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        wgs_a,
        wgs_b,
    ]
    bank = ExpertBank(weights, layer.local_expert_offset, grid)
    # Commit the layout only after compilation, eligibility, and every repack succeeds.
    for name, value in (
        ("gate_up_proj", wgs_a),
        ("down_proj", wgs_b),
        ("gate_up_proj_weight_scale", dummy),
        ("down_proj_weight_scale", dummy),
    ):
        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    logger.info(
        "Muse public experts offset=%d: eligible, packed bytes=%d",
        layer.local_expert_offset,
        sum(t.numel() * t.element_size() for t in (wgs_a, wgs_b)),
    )
    return bank


def _pack_bank(codes, scales, rows):
    def pack(expert):
        return _wgs_copy(codes[expert], scales[expert], rows)

    first = pack(0)
    output = torch.empty((32, first.numel()), dtype=torch.uint8, device=codes.device)
    output[0].copy_(first)
    for expert in range(1, 32):
        output[expert].copy_(pack(expert))
    return output
