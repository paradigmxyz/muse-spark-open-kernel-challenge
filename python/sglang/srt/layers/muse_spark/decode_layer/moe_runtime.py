# SPDX-License-Identifier: Apache-2.0
"""Decode-layer NVFP4 MoE for Muse Spark: one WGS-layout copy of the experts, run by the
persistent W4A16 kernel at every batch size: the tuned decode/verify build up to 384 tokens per launch and a
large-batch build of the same kernel (3072 tokens per launch) above. Stock Marlin can still be rebuilt from the
same bytes (SGLANG_MUSE_DECODE_LAYER_MAX_TOKENS) but is no longer on the default path.

Kernel lineage: vjeux/okc-2026 -> alygg77/okc-muse-spark-kernels -> keell0renz (Apache-2.0).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import math
import os
import types
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark.decode_layer import moe_layout as layout

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_HIDDEN = 4096  # expert hidden and intermediate size the kernel is compiled for
_MAX_LOCAL_EXPERTS = 32  # the kernel routes with a 32-bit expert mask
_TOKENS_PER_LAUNCH = 384  # tokens per launch of the decode build
_LARGE_TOKENS = 3072  # tokens per launch of the large-batch build (its scratch: ~0.65 GiB per device, shared by all layers)
_LARGE_MIN = 384  # a chunk of more tokens than this runs on a large-batch build
_MID_TOKENS = 1536  # tokens per launch of the 64-row-job large-batch build, used for chunks of up to _WIDE_MIN tokens (scratch ~0.34 GiB)
_WIDE_MIN = 1536  # a chunk of more tokens than this runs on the 3072-token build with 96-row jobs
_BASE_DEFS = (
    "-DOKC_NS=3", "-DOKC_FNST=4", "-DOKC_NSF=3", "-DOKC_NW=16", "-DOKC_FAST1=0",
    "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_TINY=0", "-DOKC_SPLIT=0", "-DOKC_DQ7=1",
)
_CPP_DECL = """#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_scratch_sizes(int64_t grid);
"""
_UNPACK_DECL = """#include <torch/extension.h>
void wgs_unpack(torch::Tensor blob, torch::Tensor row_inv, torch::Tensor k_inv, torch::Tensor codes,
                torch::Tensor scales, int64_t sc6);
"""

_modules: dict = {}
_scratch: dict = {}
_constants: dict = {}
_disabled_reason: Optional[str] = None
_checked = False
_prepared = 0


def _read(name: str) -> str:
    with open(os.path.join(_HERE, name)) as f:
        return f.read()


def _load_kernel(*, sc6: bool, fin4: bool, eps: float, tokens: int = _TOKENS_PER_LAUNCH):
    key = (sc6, fin4, eps, tokens)
    if key not in _modules:
        from torch.utils.cpp_extension import load_inline

        defs = list(_BASE_DEFS) + ["-DOKC_PRMTSC=1", f"-DOKC_POST_EPS={eps!r}f", f"-DOKC_MMAX={tokens}"]
        defs += ["-DOKC_SC6W=1"] if sc6 else []
        defs += ["-DOKC_WIDE=1"] if tokens > _MID_TOKENS else []
        defs += ["-DOKC_B4FIN=1"] if fin4 else []
        eps_tag = hashlib.md5(repr(eps).encode()).hexdigest()[:8]
        tag = f"dlmoe_{'sc6' if sc6 else 'raw'}_{'b4' if fin4 else 'main'}_{eps_tag}" + (f"_t{tokens}" if tokens != _TOKENS_PER_LAUNCH else "")
        _modules[key] = load_inline(
            name=tag,
            cpp_sources=_CPP_DECL,
            cuda_sources=_read("moe_w4a16.cu"),
            functions=["okc_run", "okc_set_pdl", "okc_scratch_sizes"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", *defs],
            verbose=False,
        )
        _modules[key].okc_set_pdl(0)
    return _modules[key]


def _load_unpack():
    if "unpack" not in _modules:
        from torch.utils.cpp_extension import load_inline

        _modules["unpack"] = load_inline(
            name="dlmoe_unpack",
            cpp_sources=_UNPACK_DECL,
            cuda_sources=_read("moe_unpack.cu"),
            functions=["wgs_unpack"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _modules["unpack"]


def _scratch_for(device: torch.device, tokens: int, sc6: bool, eps: float):
    # One scratch per device and build (each build has its own flag layout): layers run in order on one stream and the kernel
    # leaves it zeroed. Sizes come from the build itself.
    key = (device, tokens)
    if key not in _scratch:
        sizes = _load_kernel(sc6=sc6, fin4=False, eps=eps, tokens=tokens).okc_scratch_sizes(_device_constants(device)["num_sms"])
        _scratch[key] = [torch.zeros(n, dtype=dt, device=device) for n, dt in zip(sizes, (torch.int32, torch.float32, torch.bfloat16))]
    return _scratch[key]


def _device_constants(device: torch.device):
    if device not in _constants:
        lut = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8).view(torch.float8_e4m3fn).float()
        lut = (lut * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        rows_a = layout.kperm_rows(layout.gate_up_rows(_HIDDEN, device))
        rows_b = torch.arange(_HIDDEN, device=device)
        _constants[device] = {
            "lut": (lut | (lut << 16)).to(torch.int32).contiguous(),
            "rows_a": rows_a,
            "rows_b": rows_b,
            "row_inv_a": _inverse(rows_a),
            "row_inv_b": _inverse(rows_b),
            "k_inv": _inverse(layout.kperm_src().to(device)),
            "num_sms": torch.cuda.get_device_properties(device).multi_processor_count,
        }
    return _constants[device]


def _inverse(perm: torch.Tensor) -> torch.Tensor:
    inv = torch.empty_like(perm, dtype=torch.int32)
    inv[perm] = torch.arange(perm.numel(), dtype=torch.int32, device=perm.device)
    return inv


class DecodeMoeState:
    """Per-layer kernel weights. Immutable after construction."""

    def __init__(self, *, blob_a, blob_b, gs13, gs2, norm_weight, sc6, eps, num_local, local_start, max_tokens):
        self.blob_a, self.blob_b = blob_a, blob_b
        self.gs13, self.gs2 = gs13, gs2
        self.norm_weight = norm_weight
        self.sc6, self.eps = sc6, eps
        self.num_local, self.local_start = num_local, local_start
        self.max_tokens = max_tokens


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def supported_layer(experts) -> Optional[str]:
    """None when this layer can use the decode kernel, else why not."""
    if _disabled_reason is not None:
        return _disabled_reason
    if not envs.SGLANG_MUSE_DECODE_LAYER_MOE.get():
        return "disabled by SGLANG_MUSE_DECODE_LAYER_MOE=0"
    if not _is_sm90():
        return "needs an sm90 device"
    if experts.params_dtype != torch.bfloat16:
        return "needs BF16 activations"
    if experts.hidden_size != _HIDDEN or experts.intermediate_size_per_partition != _HIDDEN:
        return f"kernel is compiled for hidden = intermediate = {_HIDDEN}"
    if not 1 <= experts.num_local_experts <= _MAX_LOCAL_EXPERTS:
        return "needs at most 32 local experts"
    if experts.top_k != 8:
        return "needs top-8 routing"
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if not isinstance(experts.post_expert_norm, MuseSpark1xRMSNormWithInputScale):
        return "kernel implements the weight-first post-expert norm only"
    return None


def _effective_norm_weight(experts) -> torch.Tensor:
    # The kernel forms 1 + w in FP32; storing bf16(effective) - 1 keeps stock's BF16 rounding of the effective weight.
    norm = experts.post_expert_norm
    eff = norm._get_effective_weight()
    if eff is None:
        eff = torch.ones(experts.hidden_size, dtype=torch.bfloat16, device=experts.gate_up_proj.device)
    eff = eff.detach().to(torch.bfloat16)
    return (eff.float() - 1.0).to(torch.bfloat16).contiguous()


def prepare_layer(experts) -> bool:
    """Pack one layer's native FP4 experts into the kernel layout and free the native copy.

    Called from the quantization hook before the stock Marlin repack. Returns False (leaving the
    layer untouched) when the layer or checkpoint is not supported.
    """
    reason = supported_layer(experts)
    if reason is None:
        w13, w2 = experts.gate_up_proj.data, experts.down_proj.data
        s13, s2 = experts.gate_up_proj_weight_scale.data, experts.down_proj_weight_scale.data
        s13b, s2b = s13.view(torch.uint8), s2.view(torch.uint8)
        if tuple(w13.shape[1:]) != (2 * _HIDDEN, _HIDDEN // 2) or tuple(w2.shape[1:]) != (_HIDDEN, _HIDDEN // 2):
            reason = "unexpected expert weight shapes"
        elif not layout.prmt_ok(s13b, s2b):
            reason = "block scales outside the PRMT decode range"
    if reason is not None:
        logger.info("Muse decode-layer MoE: layer stays on stock Marlin (%s)", reason)
        return False
    sc6 = bool(envs.SGLANG_MUSE_DECODE_LAYER_SC6.get()) and layout.sc6_ok(s13b, s2b)
    device = w13.device
    consts = _device_constants(device)
    n = w13.shape[0]
    blob_a = torch.empty(n, (2 * _HIDDEN // 256) * 16 * 4 * (8192 + (768 if sc6 else 1024)), dtype=torch.uint8, device=device)
    blob_b = torch.empty(n, (_HIDDEN // 256) * 16 * 4 * (8192 + (768 if sc6 else 1024)), dtype=torch.uint8, device=device)
    for e in range(n):
        blob_a[e] = layout.pack_wgs(w13[e], s13b[e], consts["rows_a"], sc6)
        blob_b[e] = layout.pack_wgs(w2[e], s2b[e], consts["rows_b"], sc6)
    # Stock Marlin keeps one global scale per expert (the gate column) rounded to BF16.
    g13 = experts.gate_up_proj_weight_scale_2.data
    g13 = g13[:, 0] if g13.dim() == 2 else g13
    state = DecodeMoeState(
        blob_a=blob_a.view(-1),
        blob_b=blob_b.view(-1),
        gs13=g13.to(torch.bfloat16).float().contiguous(),
        gs2=experts.down_proj_weight_scale_2.data.to(torch.bfloat16).float().contiguous(),
        norm_weight=_effective_norm_weight(experts),
        sc6=sc6,
        eps=float(getattr(experts.post_expert_norm, "eps", 1e-8)),
        num_local=n,
        local_start=experts.local_expert_offset,
        max_tokens=int(envs.SGLANG_MUSE_DECODE_LAYER_MAX_TOKENS.get()),
    )
    # Raw global scales stay (tiny) so Marlin can be rebuilt; the big native tensors go.
    state.raw_scale_2 = (g13.clone(), experts.down_proj_weight_scale_2.data.clone())
    for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale"):
        del experts._parameters[name]
    # The loader runs this hook inside stage_module_for_post_load, which keeps the original Parameters alive until the hook returns, so
    # dropping our references does not free them. Release the native storage here, before the allocator cache is emptied below.
    for native in (w13, w2, s13, s2):
        storage = native.untyped_storage()
        if native.storage_offset() == 0 and storage.nbytes() == native.numel() * native.element_size():  # never a view of a larger buffer
            storage.resize_(0)
    del w13, w2, s13, s2, s13b, s2b
    experts._decode_moe = state
    _load_kernel(sc6=sc6, fin4=False, eps=state.eps)
    _load_kernel(sc6=sc6, fin4=True, eps=state.eps)
    for tokens in (_TOKENS_PER_LAUNCH, _MID_TOKENS, _LARGE_TOKENS):  # scratch at load time, never inside a graph capture
        _scratch_for(device, tokens, sc6, state.eps)
    _load_unpack()
    if not _checked:
        _self_check(experts)
    # The native storage is free now. Every layer is converted while the later layers still hold theirs, so a freed native segment that stays
    # cached is split by the next layer's blobs (560 and 280 MiB do not fit 512 and 256) and then cannot be returned: ~230 MiB per layer lost.
    torch.cuda.empty_cache()
    global _prepared
    _prepared += 1
    if _prepared % 20 == 1:
        stats = torch.cuda.memory_stats()
        logger.info(
            "Muse decode-layer MoE: %d layers packed (sc6=%s); allocator allocated=%.2f GB, reserved=%.2f GB, inactive_split=%.2f GB",
            _prepared, sc6, stats["allocated_bytes.all.current"] / (1 << 30), stats["reserved_bytes.all.current"] / (1 << 30),
            stats["inactive_split_bytes.all.current"] / (1 << 30),
        )
    return True


def launch_plan(tokens: int):
    """[(first, end, build tokens)]: chunks of up to _LARGE_TOKENS tokens on the wide-job build while more than _WIDE_MIN remain, up to _MID_TOKENS on the other large build while more than _LARGE_MIN remain,
    the rest (and every small batch) on the decode build in launches of up to 384."""
    plan, m0 = [], 0
    while m0 < tokens:
        n = tokens - m0
        build = _LARGE_TOKENS if n > _WIDE_MIN else (_MID_TOKENS if n > _LARGE_MIN else _TOKENS_PER_LAUNCH)
        n = min(n, build)
        plan.append((m0, m0 + n, build))
        m0 += n
    return plan


def _launch(state: DecodeMoeState, x, topk_ids, topk_w, out):
    consts = _device_constants(x.device)
    # Slots the WGS build never reads still need valid pointers.
    w = [state.blob_a, state.blob_a, state.gs13, state.blob_b, state.blob_b, state.gs2, consts["lut"], state.norm_weight,
         state.blob_a, state.blob_b, state.blob_a, state.blob_b, state.blob_a, state.blob_b]
    for m0, m1, tokens in launch_plan(x.shape[0]):
        ids = topk_ids[m0:m1]
        fin4 = tokens == _TOKENS_PER_LAUNCH and 16 < m1 - m0 <= 32  # the B4FIN build is tuned for 17..32 tokens
        build = _load_kernel(sc6=state.sc6, fin4=fin4, eps=state.eps, tokens=tokens)
        scratch = _scratch_for(x.device, tokens, state.sc6, state.eps)
        build.okc_run(w, scratch, x[m0:m1], ids, topk_w[m0:m1], out[m0:m1], state.local_start, state.num_local, consts["num_sms"])


def run_decode_kernel(experts, hidden_states, topk_scores, topk_ids) -> torch.Tensor:
    """Routed experts + post-expert norm + weighted sum for this rank's local experts: [T, 4096] BF16."""
    state = experts._decode_moe
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_scores.to(torch.float32).contiguous()
    out = torch.empty((x.shape[0], _HIDDEN), dtype=torch.bfloat16, device=x.device)
    _launch(state, x, ids, weights, out)
    return out


def uses_decode_kernel(experts, num_tokens: int) -> bool:
    state = experts._decode_moe
    return state is not None and 0 < num_tokens <= state.max_tokens


@contextlib.contextmanager
def marlin_weights(experts):
    """Rebuild stock Marlin tensors from the kernel layout for the duration of the block."""
    state = experts._decode_moe
    if state is None:
        yield
        return
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    mod = _load_unpack()
    device, consts, n = state.blob_a.device, _device_constants(state.blob_a.device), state.num_local
    codes13 = torch.empty(n, 2 * _HIDDEN, _HIDDEN // 2, dtype=torch.uint8, device=device)
    scales13 = torch.empty(n, 2 * _HIDDEN, _HIDDEN // 16, dtype=torch.uint8, device=device)
    codes2 = torch.empty(n, _HIDDEN, _HIDDEN // 2, dtype=torch.uint8, device=device)
    scales2 = torch.empty(n, _HIDDEN, _HIDDEN // 16, dtype=torch.uint8, device=device)
    mod.wgs_unpack(state.blob_a, consts["row_inv_a"], consts["k_inv"], codes13, scales13, int(state.sc6))
    mod.wgs_unpack(state.blob_b, consts["row_inv_b"], consts["k_inv"], codes2, scales2, int(state.sc6))
    g13, g2 = state.raw_scale_2
    tmp = types.SimpleNamespace(
        quant_config=experts.quant_config,
        moe_runner_config=experts.moe_runner_config,
        intermediate_size_per_partition=experts.intermediate_size_per_partition,
        params_dtype=experts.params_dtype,
        w13_weight=torch.nn.Parameter(codes13, requires_grad=False),
        w2_weight=torch.nn.Parameter(codes2, requires_grad=False),
        w13_weight_scale=torch.nn.Parameter(scales13.view(torch.float8_e4m3fn), requires_grad=False),
        w2_weight_scale=torch.nn.Parameter(scales2.view(torch.float8_e4m3fn), requires_grad=False),
        w13_weight_scale_2=torch.nn.Parameter(g13[:, 0].contiguous() if g13.dim() == 2 else g13, requires_grad=False),
        w2_weight_scale_2=torch.nn.Parameter(g2, requires_grad=False),
    )
    prepare_moe_nvfp4_layer_for_marlin(tmp)
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "w13_weight_scale_2", "w2_weight_scale_2")
    for name in names:
        setattr(experts, name, getattr(tmp, name))
    del codes13, scales13, codes2, scales2
    try:
        yield
    finally:
        for name in names:
            del experts._parameters[name]
        del tmp


def disable(reason: str) -> None:
    global _disabled_reason
    _disabled_reason = reason
    logger.warning("Muse decode-layer MoE disabled: %s", reason)


def _reference_output(experts, x, topk_scores, topk_ids):
    """Stock Marlin path on rebuilt Marlin weights."""
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum

    experts.set_post_expert_norm(experts.post_expert_norm)
    with marlin_weights(experts):
        outputs, local_ids = experts._marlin_expert_outputs(x, topk_scores, topk_ids)
        return fused_post_expert_norm_weighted_sum(
            outputs,
            topk_scores,
            norm_weight=experts._post_expert_norm_weight,
            eps=experts._post_expert_norm_eps,
            weight_first=experts._post_expert_norm_weight_first,
            slot_expert_ids=local_ids,
        )


def _restore_marlin(experts) -> None:
    """Give a prepared layer its stock Marlin weights back for good."""
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "w13_weight_scale_2", "w2_weight_scale_2")
    with marlin_weights(experts):
        kept = {n: getattr(experts, n) for n in names}
    for n, v in kept.items():
        setattr(experts, n, v)
    experts._decode_moe = None


@torch.no_grad()
def _self_check(experts) -> None:
    """Compare the kernel with stock Marlin once, on the first prepared layer, with random routed input."""
    global _checked
    _checked = True
    device = experts._decode_moe.blob_a.device
    gen = torch.Generator(device=device).manual_seed(20261111)
    worst = 0.0
    for tokens in (8, 24, 48, 1200, 2100):  # tiny, the 17..32 build, the main build, both large-batch builds (2100: the wide-job one) plus a decode-build remainder
        x = (torch.randn(tokens, _HIDDEN, device=device, generator=gen) * 0.5).to(torch.bfloat16)
        scores = torch.rand(tokens, experts.global_num_experts, device=device, generator=gen)
        # Pull half of the tokens' routes toward this rank's experts so the check does real work.
        start = experts.local_expert_offset
        scores[: tokens // 2, start : start + experts.num_local_experts] += 1.0
        ids = scores.topk(experts.top_k, dim=-1).indices.to(torch.int32)
        weights = torch.softmax(torch.randn(tokens, experts.top_k, device=device, generator=gen), -1)
        ref = _reference_output(experts, x, weights, ids).float()
        got = run_decode_kernel(experts, x, weights, ids).float()
        torch.cuda.synchronize()
        error = ((got - ref).norm() / ref.norm().clamp_min(1e-12)).item()
        worst = max(worst, error) if math.isfinite(error) else float("inf")
    logger.info("Muse decode-layer MoE self-check vs stock Marlin: worst rel-L2 %.3e", worst)
    if not worst < float(envs.SGLANG_MUSE_DECODE_LAYER_CHECK_TOL.get()):
        _restore_marlin(experts)
        disable(f"self-check rel-L2 {worst:.3e} against stock Marlin")
