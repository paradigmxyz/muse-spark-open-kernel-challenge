"""NVFP4 routed experts of Muse Spark on Hopper: a persistent wgmma kernel in place of Marlin's expert weights.

Marlin repacks each layer's checkpoint-format experts into its own layout and frees the originals. This module
repacks the same bytes (bit and byte permutations only, never requantized) into the layout of
``muse_spark_nvfp4_wgs.cu`` instead, so one copy of the layer's experts stays resident and that kernel serves every
batch size, decode and prefill. A layer that cannot use the kernel keeps Marlin; nothing is lost.

Weight layout of one expert, gate/up (8192 rows) or down (4096 rows), both 4096 wide in K::

    [256-row unit][K stage (16 of 256)][warpgroup q (4, rows 64q..64q+63)][9216 B]
    9216 B = 8192 B codes [group (4)][warp (4)][lane (32)][4 words]   one word = 8 E2M1 codes of one mma k16 step
           +  1024 B scales [group][warp][g][j][h]                    raw E4M3 bytes, one per 16 K

Inside every 256-K stage the K order is permuted (``_kperm_src``) so that one scale block lines up with one lane's
columns, and gate/up rows are interleaved in groups of 8 and permuted so that phase A's output column order equals
phase B's K order. Gate and up share one NVFP4 global scale in the kernel (the gate's, as Marlin does); the
post-expert RMSNorm that follows cancels the constant gain.

The layout and the packers derive from the public Muse Spark Open Kernel Challenge kernels by vjeux
(https://github.com/vjeux/okc-2026, commit f35a41e) and alygg77 (https://github.com/alygg77/okc-muse-spark-kernels),
both Apache License 2.0; notices retained in muse_spark_nvfp4_wgs.cu.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
import tempfile
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

# "0" keeps Marlin for every layer.
ENV_ENABLE = "SGLANG_MUSE_NVFP4_WGS"
# Compile cache; the default is torch's extension directory.
ENV_BUILD_DIR = "SGLANG_MUSE_NVFP4_WGS_BUILD_DIR"
KERNEL_SOURCE = Path(__file__).with_name("muse_spark_nvfp4_wgs.cu")

# The experts are square: expert hidden size == intermediate size.
HIDDEN = 4096
# K elements per E4M3 block scale.
GROUP_SIZE = 16
# Routes per token, fixed in the kernel.
TOP_K = 8
# The kernel keeps one lane per local expert.
MAX_LOCAL_EXPERTS = 32
# The kernel's RMSNorm epsilon (a literal in the .cu).
POST_NORM_EPS = 1e-8
# Weight rows per unit, and K per stage.
UNIT_ROWS = 256
STAGE_K = 256
# One unit: 16 stages x 4 warpgroups x (8192 B codes + 1024 B scales).
UNIT_BYTES = (HIDDEN // STAGE_K) * 4 * 9216
# Rows packed at a time bounds the integer temporaries (a multiple of UNIT_ROWS).
PACK_CHUNK_ROWS = 1024
# A single launch, and a chunked launch (more tokens than one kernel launch takes).
SELF_TEST_TOKENS = (8, 400)
# Relative L2 against an fp32 reference; the kernel measures about 2e-3.
SELF_TEST_TOLERANCE = 1e-2
# Local experts the self test routes to.
SELF_TEST_EXPERTS = 4
E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Positive normal E4M3 bytes: the kernel's PRMT scale decode is exact only there.
SCALE_BYTE_MIN = 0x08
SCALE_BYTE_MAX = 0x7E

_CPP_DECLARATIONS = """
#include <vector>
void wgs_moe_init();
std::vector<int64_t> wgs_moe_scratch_numel();
void wgs_moe_run(torch::Tensor gate_up, torch::Tensor down, torch::Tensor gate_up_global_scale,
                 torch::Tensor down_global_scale, torch::Tensor post_norm_weight, torch::Tensor scratch_int,
                 torch::Tensor scratch_float, torch::Tensor scratch_bf16, torch::Tensor x, torch::Tensor topk_ids,
                 torch::Tensor topk_weights, torch::Tensor out, int64_t expert_start, int64_t num_local_experts,
                 int64_t grid);
"""

NATIVE_NAMES = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)


# ------------------------------------------------------------------------------------------- compiling
def _enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "1") != "0" and torch.cuda.is_available()


def _device_supported() -> bool:
    return torch.cuda.get_device_capability() == (9, 0)


def _build_directory() -> str:
    """The compile cache: an explicit override, else torch's extension root; a temp directory when that is read-only."""
    from torch.utils.cpp_extension import get_default_build_root

    candidates = [
        os.environ.get(ENV_BUILD_DIR)
        or os.environ.get("TORCH_EXTENSIONS_DIR")
        or get_default_build_root()
    ]
    candidates.append(
        os.path.join(tempfile.gettempdir(), f"sglang_muse_nvfp4_wgs_{os.getuid()}")
    )
    for directory in candidates:
        try:
            os.makedirs(directory, exist_ok=True)
            with tempfile.TemporaryFile(dir=directory):
                pass
            return directory
        except OSError:
            continue
    raise OSError(f"no writable build directory among {candidates}")


def _compile(device_index: int):
    """Build and load the extension. torch's build lock makes concurrent ranks share one compile."""
    from torch.utils.cpp_extension import load_inline

    source = KERNEL_SOURCE.read_text(encoding="utf-8")
    name = "muse_spark_nvfp4_wgs_" + hashlib.sha256(source.encode()).hexdigest()[:12]
    build_directory = os.path.join(_build_directory(), name)
    os.makedirs(build_directory, exist_ok=True)
    # A worker thread starts on device 0; keep its CUDA context on ours.
    with torch.cuda.device(device_index):
        return load_inline(
            name=name,
            cpp_sources=_CPP_DECLARATIONS,
            cuda_sources=source,
            functions=["wgs_moe_init", "wgs_moe_scratch_numel", "wgs_moe_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            build_directory=build_directory,
            verbose=False,
        )


_build_future: concurrent.futures.Future | None = None


def start_background_build() -> None:
    """Begin compiling while the checkpoint loads, so the build costs no startup time when loading is the longer."""
    global _build_future
    if _build_future is not None or not _enabled() or not _device_supported():
        return
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="muse-wgs-build"
    )
    _build_future = executor.submit(_compile, torch.cuda.current_device())
    executor.shutdown(wait=False)


# ------------------------------------------------------------------------------------------- packing
def _stored_pos():
    """(register, upper half, code bit) -> bit of the packed word that holds it; a permutation of 0..31."""
    position = {}
    for register in range(4):
        for upper in range(2):
            output_bit = {
                0: 6 + 16 * upper,
                1: 7 + 16 * upper,
                2: 8 + 16 * upper,
                3: 15 + 16 * upper,
            }
            for bit, out in output_bit.items():
                # register r reads source bit (out + shift) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                shift = (0, 28, 22, 18 if bit == 2 else 26)[register]
                position[(register, upper, bit)] = (out + shift) % 32
    assert sorted(position.values()) == list(range(32))
    return position


_POSITION = _stored_pos()


def _kperm_source() -> torch.Tensor:
    """Stage position p -> K column inside the 256-K stage: k = 16 (4 t + j) + 4 lg + i for p = 16 s + c with
    k16 step s = 4 lg + j and fragment column c of lane t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)."""
    p = torch.arange(STAGE_K)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(STAGE_K))
    return k


def _kperm_rows(device) -> torch.Tensor:
    """Gate/up row order for the kernel: gate and up rows interleaved in groups of 8, each half permuted so phase
    A's output column order equals phase B's permuted K order."""
    half = HIDDEN
    groups = torch.arange(half // 8, device=device)
    lane = torch.arange(8, device=device)
    rows = torch.stack(
        (
            8 * groups[:, None] + lane[None, :],
            half + 8 * groups[:, None] + lane[None, :],
        ),
        1,
    ).reshape(-1)
    view = rows.view(-1, 2, 8)
    gate, up = view[:, 0, :].reshape(-1), view[:, 1, :].reshape(-1)
    p = torch.arange(gate.numel(), device=device)
    column = (p >> 8) * STAGE_K + _kperm_source().to(device)[p & (STAGE_K - 1)]
    return torch.stack(
        (
            gate.index_select(0, column).view(-1, 8),
            up.index_select(0, column).view(-1, 8),
        ),
        1,
    ).reshape(-1)


def _pack_units(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """Pack the given weight rows (a multiple of UNIT_ROWS of them) of one expert into the kernel layout.

    codes: uint8 [rows_total, K/2] with the low nibble first; scales: [rows_total, K/16] E4M3; rows: row indices in
    kernel order. Returns uint8 [len(rows) / 256 * 16 * 4 * 9216].
    """
    count = rows.numel()
    units = count // UNIT_ROWS
    picked = codes.index_select(0, rows)
    nibbles = torch.stack((picked & 0xF, picked >> 4), -1).reshape(
        count, HIDDEN // STAGE_K, STAGE_K
    )
    nibbles = nibbles.index_select(2, _kperm_source().to(codes.device)).reshape(
        count, HIDDEN
    )
    # axes: rb, h, g, w, c, s, q, t, e -> rb, w, c, g, t, s, h, q, e
    n = nibbles.view(count // 16, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for register, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for upper in range(2):
            code = n[..., h, q, upper]
            for bit in range(4):
                word |= ((code >> bit) & 1) << _POSITION[(register, upper, bit)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    # axes rb16, w8, c8, g, t, s -> rb16, k16 step (w8, c8, s), lane (g, t)
    w = word.view(count // 16, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(count // 16, 256, 32)
    # axes unit, q, warp, stage, group, j, lane -> unit, stage, q, group, warp, lane, j
    w = w.view(units, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    code_bytes = w.view(torch.uint8).view(units, 16, 4, 8192)
    # scales [count, K/16]; axes unit, q, warp, h, g, stage, t, j -> unit, stage, q, warp, g, t, j, h
    s = scales.view(torch.uint8).index_select(0, rows)
    s = s.view(units, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(units, 16, 4, 1024)
    return torch.cat([code_bytes, s], dim=3).contiguous().view(-1)


def _pack_expert(codes, scales, rows, out: torch.Tensor) -> None:
    """Pack one expert chunk by chunk straight into ``out`` (uint8, one expert's slice)."""
    for start in range(0, rows.numel(), PACK_CHUNK_ROWS):
        chunk = rows[start : start + PACK_CHUNK_ROWS]
        first = start // UNIT_ROWS * UNIT_BYTES
        out[first : first + chunk.numel() // UNIT_ROWS * UNIT_BYTES] = _pack_units(
            codes, scales, chunk
        )


def scales_decode_exactly(*scale_tensors: torch.Tensor) -> bool:
    """True when every block-scale byte is a positive normal E4M3 value, which the kernel's PRMT decode needs."""
    for scales in scale_tensors:
        raw = scales.view(torch.uint8)
        if int(raw.min()) < SCALE_BYTE_MIN or int(raw.max()) > SCALE_BYTE_MAX:
            return False
    return True


# ------------------------------------------------------------------------------------------- per-node state
class _Node:
    """Process-wide state: the extension, the shared scratch, and the one-time decision."""

    extension = None
    scratch: list[torch.Tensor] | None = None
    max_launch_tokens = 0
    grid = 0
    # None until the first layer has passed (or failed) the self test.
    usable: bool | None = None
    layers_adopted = 0
    layers_kept_marlin = 0


def _load_extension():
    if _build_future is None:
        raise RuntimeError("the background build was never started")
    extension = _build_future.result()
    extension.wgs_moe_init()
    return extension


def _allocate_scratch(extension, device) -> None:
    int_numel, float_numel, bf16_numel, max_tokens = extension.wgs_moe_scratch_numel()
    _Node.scratch = [
        torch.zeros(int_numel, dtype=torch.int32, device=device),
        torch.zeros(float_numel, dtype=torch.float32, device=device),
        torch.zeros(bf16_numel, dtype=torch.bfloat16, device=device),
    ]
    _Node.max_launch_tokens = max_tokens
    _Node.grid = torch.cuda.get_device_properties(device).multi_processor_count


def _unsupported_reason(layer) -> str | None:
    """Why this layer must keep Marlin, or None. Everything here is known before any weight is touched."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if layer.num_local_experts > MAX_LOCAL_EXPERTS or layer.hidden_size != HIDDEN:
        return f"{layer.num_local_experts} local experts of hidden size {layer.hidden_size}"
    if (
        layer.intermediate_size_per_partition != HIDDEN
        or layer.top_k != TOP_K
        or getattr(layer, "expert_tp", False)
    ):
        return "expert shape or expert tensor parallelism"
    norm = getattr(layer, "post_expert_norm", None)
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or norm.weight is None:
        return "no weight-first post-expert norm"
    if (
        norm.eps != POST_NORM_EPS
        or norm.gain_center != 1.0
        or not norm.zero_centered_gamma
    ):
        return f"post-expert norm eps {norm.eps} gain center {norm.gain_center}"
    if layer.params_dtype != torch.bfloat16:
        return f"activation dtype {layer.params_dtype}"
    return None


def _build_layer_weights(layer):
    """Repack one layer's natural tensors. Returns (gate_up, down) uint8 [experts, bytes per expert]."""
    natural = {name: getattr(layer, name).data for name in NATIVE_NAMES}
    gate_up_codes, down_codes = natural["gate_up_proj"], natural["down_proj"]
    experts, device = gate_up_codes.shape[0], gate_up_codes.device
    gate_up = torch.empty(
        (experts, 2 * HIDDEN // UNIT_ROWS * UNIT_BYTES),
        dtype=torch.uint8,
        device=device,
    )
    down = torch.empty(
        (experts, HIDDEN // UNIT_ROWS * UNIT_BYTES), dtype=torch.uint8, device=device
    )
    gate_up_rows = _kperm_rows(device)
    down_rows = torch.arange(HIDDEN, device=device)
    for expert in range(experts):
        _pack_expert(
            gate_up_codes[expert],
            natural["gate_up_proj_weight_scale"][expert],
            gate_up_rows,
            gate_up[expert],
        )
        _pack_expert(
            down_codes[expert],
            natural["down_proj_weight_scale"][expert],
            down_rows,
            down[expert],
        )
    return gate_up, down


# ------------------------------------------------------------------------------------------- the launch
def _run(layer, hidden_states, topk_ids, topk_scores) -> torch.Tensor:
    tokens = hidden_states.shape[0]
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the kernel loads topk_ids 16 B at a time
        ids = ids.clone()
    weights = topk_scores.to(torch.float32).contiguous()
    out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
    scratch_int, scratch_float, scratch_bf16 = _Node.scratch
    step = _Node.max_launch_tokens
    for start in range(0, tokens, step):
        stop = min(tokens, start + step)
        _Node.extension.wgs_moe_run(
            layer.wgs_gate_up,
            layer.wgs_down,
            layer.wgs_gate_up_global_scale,
            layer.wgs_down_global_scale,
            layer.wgs_post_norm_weight,
            scratch_int,
            scratch_float,
            scratch_bf16,
            x[start:stop],
            ids[start:stop],
            weights[start:stop],
            out[start:stop],
            layer.local_expert_offset,
            layer.num_local_experts,
            _Node.grid,
        )
    return out


def uses_kernel(layer) -> bool:
    return getattr(layer, "wgs_ready", False)


def forward(layer, hidden_states, topk_scores, topk_ids, post_expert_norm):
    """The routed experts for one batch of already pre-normed activations, or None if this batch must use Marlin.

    The decision depends on shapes and dtypes only, never on tensor values, so it is the same at capture and replay.
    """
    if not uses_kernel(layer):
        return None
    supported = (
        hidden_states.dim() == 2
        and hidden_states.shape[1] == HIDDEN
        and hidden_states.dtype == torch.bfloat16
        and topk_ids.shape[1] == TOP_K
        and post_expert_norm is getattr(layer, "post_expert_norm", None)
    )
    if not supported:
        if hasattr(layer, "w13_weight"):
            return None
        raise RuntimeError(
            f"Muse NVFP4 experts hold only the Hopper kernel layout and cannot serve activations of shape "
            f"{tuple(hidden_states.shape)} dtype {hidden_states.dtype} with ids {tuple(topk_ids.shape)}"
        )
    if hidden_states.shape[0] == 0:
        return hidden_states.new_zeros((0, HIDDEN))
    return _run(layer, hidden_states, topk_ids, topk_scores)


# ------------------------------------------------------------------------------------------- self test
def _dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """(rows, K/2) uint8 codes and (rows, K/16) E4M3 scales -> fp32 (rows, K), before any global scale."""
    nibbles = torch.stack((codes & 0xF, codes >> 4), -1).reshape(codes.shape[0], -1)
    table = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=codes.device)
    magnitude = table[(nibbles & 7).long()]
    values = torch.where((nibbles & 8) != 0, -magnitude, magnitude)
    return values * scales.view(torch.float8_e4m3fn).float().repeat_interleave(
        GROUP_SIZE, dim=1
    )


def _matmul_rows(x: torch.Tensor, codes, scales) -> torch.Tensor:
    """x [T, K] fp32 times the dequantized weight [rows, K] transposed, a chunk of rows at a time."""
    pieces = [
        x
        @ _dequantize(
            codes[start : start + PACK_CHUNK_ROWS],
            scales[start : start + PACK_CHUNK_ROWS],
        ).T
        for start in range(0, codes.shape[0], PACK_CHUNK_ROWS)
    ]
    return torch.cat(pieces, dim=1)


def _reference(layer, hidden, ids, route_weights, norm_weight) -> torch.Tensor:
    """fp32 ground truth from the natural tensors: SwiGLU experts, post-expert RMSNorm (weight first), weighted sum."""
    natural = {name: getattr(layer, name).data for name in NATIVE_NAMES}
    out = torch.zeros(
        hidden.shape[0], HIDDEN, dtype=torch.float32, device=hidden.device
    )
    local = ids.long() - layer.local_expert_offset
    for expert in range(layer.num_local_experts):
        tokens, slots = (local == expert).nonzero(as_tuple=True)
        if tokens.numel() == 0:
            continue
        x = hidden[tokens].float()
        gate = _matmul_rows(
            x,
            natural["gate_up_proj"][expert][:HIDDEN],
            natural["gate_up_proj_weight_scale"][expert][:HIDDEN],
        )
        up = _matmul_rows(
            x,
            natural["gate_up_proj"][expert][HIDDEN:],
            natural["gate_up_proj_weight_scale"][expert][HIDDEN:],
        )
        gate_scale, up_scale = natural["gate_up_proj_weight_scale_2"][expert]
        activated = torch.nn.functional.silu(gate * gate_scale) * (up * up_scale)
        y = _matmul_rows(
            activated,
            natural["down_proj"][expert],
            natural["down_proj_weight_scale"][expert],
        )
        y = y * natural["down_proj_weight_scale_2"][expert] * norm_weight.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(
            0, tokens, y * route_weights[tokens, slots].float().unsqueeze(-1)
        )
    return out


@torch.no_grad()
def _self_test(layer) -> float:
    """Worst relative L2 of the kernel against the fp32 reference on routes that hit local and non-local experts.

    A final launch whose routes are all non-local must be exactly zero; its largest absolute output joins the maximum.
    """
    device = layer.wgs_gate_up.device
    generator = torch.Generator(device=device).manual_seed(0)
    worst = 0.0
    for tokens in SELF_TEST_TOKENS:
        hidden = torch.randn(tokens, HIDDEN, generator=generator, device=device).to(
            torch.bfloat16
        )
        route_weights = torch.softmax(
            torch.randn(tokens, TOP_K, generator=generator, device=device), dim=-1
        )
        slot = torch.arange(TOP_K, device=device)
        token = torch.arange(tokens, device=device)[:, None]
        local_slots = (token + slot) % SELF_TEST_EXPERTS
        outside = (
            layer.local_expert_offset + layer.num_local_experts + slot
        ) % layer.global_num_experts
        ids = torch.where(
            slot < SELF_TEST_EXPERTS, layer.local_expert_offset + local_slots, outside
        ).to(torch.int32)
        result = _run(layer, hidden, ids, route_weights)
        truth = _reference(
            layer, hidden, ids, route_weights, layer.wgs_post_norm_weight.float() + 1.0
        )
        torch.cuda.synchronize()
        worst = max(
            worst,
            float((result.float() - truth).norm() / truth.norm().clamp_min(1e-30)),
        )
    # A launch in which no route is local to this rank (common at small batch on an expert-parallel rank) is all zeros.
    none_local = (
        layer.local_expert_offset + layer.num_local_experts + slot
    ) % layer.global_num_experts
    ids = none_local.expand(SELF_TEST_TOKENS[0], TOP_K).contiguous().to(torch.int32)
    hidden = torch.randn(
        SELF_TEST_TOKENS[0], HIDDEN, generator=generator, device=device
    ).to(torch.bfloat16)
    route_weights = torch.softmax(
        torch.randn(SELF_TEST_TOKENS[0], TOP_K, generator=generator, device=device),
        dim=-1,
    )
    empty = _run(layer, hidden, ids, route_weights)
    torch.cuda.synchronize()
    return max(worst, float(empty.float().abs().max()))


# ------------------------------------------------------------------------------------------- adoption at load
def adopt_layer(layer) -> bool:
    """Build the kernel layout from the layer's natural tensors, drop them, and report whether the kernel serves it.

    Call before Marlin's repack would free the natural tensors. On False the natural tensors are untouched and the
    caller proceeds with Marlin. The first layer on a node also decides, by a self test against an fp32 reference,
    whether any layer uses the kernel.
    """
    if uses_kernel(layer):
        return True
    sequence = _Node.layers_adopted + _Node.layers_kept_marlin
    if (
        _Node.usable is False
        or not _enabled()
        or not _device_supported()
        or _build_future is None
    ):
        return _keep_marlin(sequence, "kernel disabled or unavailable on this node")
    reason = _unsupported_reason(layer)
    if reason is not None:
        return _keep_marlin(sequence, reason)
    try:
        if _Node.extension is None:
            _Node.extension = _load_extension()
            _allocate_scratch(_Node.extension, layer.gate_up_proj.device)
        if not scales_decode_exactly(
            layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
        ):
            return _keep_marlin(
                sequence, "block-scale bytes outside the exact decode range"
            )
        gate_up, down = _build_layer_weights(layer)
    except Exception as error:
        # Compile, load and out-of-memory failures must never cost the node its model.
        _Node.usable = False if _Node.extension is None else _Node.usable
        logger.warning(
            "Muse NVFP4 experts: kernel unavailable (%s: %s); keeping Marlin",
            type(error).__name__,
            error,
        )
        return _keep_marlin(sequence, "kernel build failed")
    natural_scale_2 = layer.gate_up_proj_weight_scale_2.data
    norm = layer.post_expert_norm
    layer.register_buffer("wgs_gate_up", gate_up, persistent=False)
    layer.register_buffer("wgs_down", down, persistent=False)
    layer.register_buffer(
        "wgs_gate_up_global_scale", natural_scale_2[:, 0].contiguous(), persistent=False
    )
    layer.register_buffer(
        "wgs_down_global_scale",
        layer.down_proj_weight_scale_2.data.contiguous(),
        persistent=False,
    )
    layer.register_buffer(
        "wgs_post_norm_weight",
        norm.weight.data.to(torch.bfloat16).contiguous(),
        persistent=False,
    )
    if _Node.usable is None:
        error = _self_test_error(layer)
        if error is not None:
            for name in (
                "wgs_gate_up",
                "wgs_down",
                "wgs_gate_up_global_scale",
                "wgs_down_global_scale",
                "wgs_post_norm_weight",
            ):
                delattr(layer, name)
            _Node.usable = False
            logger.warning(
                "Muse NVFP4 experts: kernel self test failed (%s); keeping Marlin on this node",
                error,
            )
            return _keep_marlin(sequence, "self test failed")
        _Node.usable = True
    for name in NATIVE_NAMES:
        delattr(layer, name)
    layer.wgs_ready = True
    _Node.layers_adopted += 1
    logger.info(
        "Muse NVFP4 experts #%d: Hopper wgmma kernel (%.2f GB resident)",
        sequence,
        (gate_up.numel() + down.numel()) / 1e9,
    )
    return True


def _self_test_error(layer) -> str | None:
    try:
        worst = _self_test(layer)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    if not worst <= SELF_TEST_TOLERANCE:
        return f"relative L2 {worst:.3e} exceeds {SELF_TEST_TOLERANCE:.0e}"
    logger.info("Muse NVFP4 experts: kernel self test passed (relative L2 %.2e)", worst)
    return None


def _keep_marlin(sequence: int, reason: str) -> bool:
    _Node.layers_kept_marlin += 1
    logger.info("Muse NVFP4 experts #%d: Marlin (%s)", sequence, reason)
    return False
