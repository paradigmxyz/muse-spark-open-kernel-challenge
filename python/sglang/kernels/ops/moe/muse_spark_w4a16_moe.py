"""Fused NVFP4 W4A16 routed experts for Muse Spark on Hopper (SM90).

The experts run in one persistent kernel (muse_spark_w4a16_moe.cuh) per call: routing, gate/up GEMM,
SwiGLU, down GEMM, the post-expert RMSNorm (weight first) and the top-k weighted sum. The weights stay NVFP4:
``repack_experts`` reorders the E2M1 codes into MMA-fragment order and permutes the E4M3 block scales, a
lossless rearrangement of the checkpoint bytes with the same size, which replaces the Marlin copy. Values are
dequantized to BF16 in registers and every MMA accumulates in FP32, as in Marlin.

Batches above ``MAX_FUSED_TOKENS`` (prefill) run the kernel in slices of that size, so every call is
CUDA-graph capturable. Where the host may synchronize, ``experts_by_route`` instead runs them one local route
per row, grouped by expert, which streams each expert's weights about once rather than once per slice. There,
an expert with enough routes runs as two cuBLAS GEMMs on its weights dequantized to BF16 instead: an E2M1 value
times its E4M3 block scale is exact in BF16, and the global scales are applied in FP32 after each GEMM.
"""

from __future__ import annotations

import ctypes
import functools
import pathlib
import threading
from typing import NamedTuple

import torch

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
NUM_LOCAL_EXPERTS = 32
POST_NORM_EPS = 1e-8
# Largest batch of one kernel call; larger batches run in slices of this size. Measured on H200:
# 256-token slices beat one 512-token call.
MAX_FUSED_TOKENS = 256
# Rows of one route each per kernel call of the route-sorted path (experts_by_route); measured on H200,
# 512 beats 256 and 128 from 512 to 16384 tokens.
ROUTES_PER_CALL = 512
# Largest batch that runs in token slices where the host may synchronize; larger ones run route-sorted.
# Measured on H200 with EP8 routing: route-sorted is 6% slower at 1024 tokens and 1.5x faster at 2048.
MAX_TOKENS_SLICED = 1024
# Routes from which an expert of the route-sorted path runs as cuBLAS GEMMs on BF16-dequantized weights: writing
# and reading back its BF16 weights is a fixed cost that the GEMMs' higher throughput repays. Measured on H100 with
# EP8 routing at 4K-16K tokens: even with evenly loaded experts, 1.05-1.3x faster with a few popular ones.
MIN_EXPERT_ROUTES_DEQUANTIZED = 768
# Most rows of one dequantized expert per GEMM, bounding the gate/up output's memory.
MAX_ROWS_PER_GEMM = 4096

_SMEM_MAX = 232448
_NS_MAX = 4
_GATHER_MIN = 4
_PAR_OFF = 65536
_CTR_WORDS = _PAR_OFF + 16384 + 64
# (largest M, (row warps, 8-token groups per tile, down k split)) per batch-size bucket
_BUCKETS = (
    (1, (2, 1, 1)),
    (8, (4, 1, 1)),
    (16, (4, 2, 1)),
    (32, (8, 4, 1)),
    (64, (8, 4, 1)),
    (512, (8, 8, 1)),
)
# Bit positions of (sign, m2, m1, m0) of each code in a packed word, per A register (o) and half (h).
_CODE_BITS = (
    ((15, 8, 7, 6), (31, 24, 23, 22)),
    ((11, 4, 3, 2), (27, 20, 19, 18)),
    ((5, 30, 29, 28), (21, 14, 13, 12)),
    ((9, 26, 1, 0), (25, 10, 17, 16)),
)


def supported(
    *, hidden_size: int, intermediate_size: int, num_local_experts: int, top_k: int
) -> bool:
    """Whether this kernel covers the expert shapes on the current device."""
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and (hidden_size, intermediate_size, num_local_experts, top_k)
        == (HIDDEN, INTERMEDIATE, NUM_LOCAL_EXPERTS, TOP_K)
    )


# ===== launch configuration =====


def _token_groups_per_warp_capacity(m: int) -> int:
    return 1 if m <= 32 else (2 if m <= 64 else (4 if m <= 128 else (8 if m <= 256 else 16)))


def _uses_wgmma(rw: int, nt: int) -> bool:
    return rw == 8 and nt >= 4


def _stage_bytes(rw: int, nt: int) -> int:
    kw = 8 // rw
    rgs = 2 * rw
    weight_bytes, scale_bytes = rgs * 2048 * kw, rgs * 256 * kw
    act_bytes = 8 * nt * (256 * kw * 2 + 16)
    if _uses_wgmma(rw, nt):
        return (weight_bytes + scale_bytes + max(act_bytes, 8 * nt * 512) + 1023) // 1024 * 1024
    return (weight_bytes + scale_bytes + act_bytes + 127) // 128 * 128


def _epilogue_copy_bytes(rw: int, nt: int, mw: int) -> int:
    # Room past the ring for the asynchronous epilogue's early slot release (one-k-warp configs).
    if rw != 8:
        return 0
    if nt == 4:
        return 16384 if mw == 1 else (15360 if mw == 2 else (13312 if mw <= 4 else 0))
    if nt == 8:
        return 13312 if mw <= 8 else 0
    return 0


def _smem_bytes(rw: int, nt: int, ns: int, mw: int) -> int:
    kw = 8 // rw
    max_pairs = mw * 32 * 8
    max_tiles = 32 + max_pairs // (8 * nt)
    route = (32 * mw * 8 + max_tiles * 16 + max_pairs * 3 + 127) // 128 * 128
    red = (kw - 1) * rw * 1024 * nt
    post_norm = 16384 if nt == 1 else 0
    split_epilogue = 2 * ((2 * 8 * 132 * 4 + 48 + 127) // 128 * 128) if (rw, nt, mw) == (4, 1, 1) else 0
    head = (1024 + route + (2 * red + 127) // 128 * 128 + 1023) // 1024 * 1024
    return head + ns * _stage_bytes(rw, nt) + post_norm + split_epilogue + _epilogue_copy_bytes(rw, nt, mw)


class _Config(NamedTuple):
    rw: int
    nt: int
    ks2: int
    ns: int
    mw: int

    @property
    def name(self) -> str:
        return f"moe_{self.rw}_{self.nt}_{self.ks2}_{self.ns}_{self.mw}"

    @property
    def smem(self) -> int:
        return _smem_bytes(self.rw, self.nt, self.ns, self.mw)


@functools.lru_cache(maxsize=None)
def _config(m: int) -> _Config:
    for bound, (rw, nt, ks2) in _BUCKETS:
        if m <= bound:
            break
    mw = _token_groups_per_warp_capacity(m)
    ns = _NS_MAX
    while ns > 2 and _smem_bytes(rw, nt, ns, mw) > _SMEM_MAX:
        ns -= 1
    return _Config(rw, nt, ks2, ns, mw)


def _all_configs() -> list[_Config]:
    return sorted({_config(m) for m in (1, 8, 16, 32, 33, 64, 65, 128, 129, 256, 257, 512)})


# ===== NVRTC module =====


class _Params(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
        ("M", ctypes.c_int), ("local_start", ctypes.c_int),
        ("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p),
        ("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
        ("inter", ctypes.c_void_p), ("ypart", ctypes.c_void_p), ("out", ctypes.c_void_p),
        ("ctr", ctypes.c_void_p), ("pmax", ctypes.c_int), ("xs", ctypes.c_void_p),
        ("ssq", ctypes.c_void_p), ("tmap", ctypes.c_void_p), ("yh", ctypes.c_void_p),
        ("wc13", ctypes.c_void_p), ("wc2", ctypes.c_void_p),
        ("wc13h", ctypes.c_void_p), ("wc2h", ctypes.c_void_p),
        ("w13h", ctypes.c_void_p), ("w2h", ctypes.c_void_p),
        ("wb13", ctypes.c_void_p), ("wb2", ctypes.c_void_p),
    ]  # fmt: skip


class _Module:
    """The kernel source compiled by NVRTC for this device, launched on torch's current stream."""

    def __init__(self, fast_scales: bool):
        from cuda.bindings import driver, nvrtc

        self._driver = driver
        src = (pathlib.Path(__file__).with_suffix(".cuh")).read_text()
        if fast_scales:
            src = "#define MOE_FAST_SCALES\n" + src
        src += "".join(f"INST({c.rw}, {c.nt}, {c.ks2}, {c.ns}, {c.mw})\n" for c in _all_configs())
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"muse_spark_w4a16_moe.cu", 0, [], [])
        self._check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, "nvrtcGetCUBINSize")
        cubin = b" " * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._check(err, "nvrtcGetCUBIN")
        nvrtc.nvrtcDestroyProgram(prog)
        err, self._module = driver.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        self._funcs = {}
        for cfg in _all_configs():
            err, fn = driver.cuModuleGetFunction(self._module, cfg.name.encode())
            self._check(err, f"cuModuleGetFunction({cfg.name})")
            (err,) = driver.cuFuncSetAttribute(
                fn, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, cfg.smem
            )
            self._check(err, "cuFuncSetAttribute")
            self._funcs[cfg] = fn
        names = ("moe_sum_routes", "moe_dequant_bf16", "moe_swiglu_scaled", "moe_norm_sum_routes")
        self._sum_routes, self._dequant, self._swiglu, self._norm_sum = (self._function(n) for n in names)

    def _function(self, name: str):
        err, fn = self._driver.cuModuleGetFunction(self._module, name.encode())
        self._check(err, f"cuModuleGetFunction({name})")
        return fn

    @staticmethod
    def _check(err, what: str) -> None:
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")

    def _launch(self, fn, grid, block: int, smem: int, argv, what: str) -> None:
        gx, gy = grid if isinstance(grid, tuple) else (grid, 1)
        stream = self._driver.CUstream(torch.cuda.current_stream().cuda_stream)
        (err,) = self._driver.cuLaunchKernel(fn, gx, gy, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
        self._check(err, f"launch {what}")

    def _launch_args(self, fn, grid, block: int, args, what: str) -> None:
        values = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_int(a) for a in args]
        argv = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        self._launch(fn, grid, block, 0, argv, what)

    def launch(self, cfg: _Config, grid: int, params: _Params) -> None:
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        self._launch(self._funcs[cfg], grid, 384, cfg.smem, argv, cfg.name)

    def sum_routes(self, per_route: torch.Tensor, row_of_route: torch.Tensor, out: torch.Tensor) -> None:
        self._launch_args(self._sum_routes, out.shape[0], 256, (per_route, row_of_route, out), "moe_sum_routes")

    def dequant(self, codes: torch.Tensor, scales: torch.Tensor, out: torch.Tensor, *, gate_up: bool) -> None:
        """One expert's repacked codes and scales -> BF16 ``out`` [rows, 4096] in checkpoint row order, unscaled."""
        row_groups = out.shape[0] // 16
        assert row_groups & (row_groups - 1) == 0, "the kernel indexes row groups by shifts"
        self._launch_args(
            self._dequant, row_groups * 8, 256, (codes, scales, out, row_groups.bit_length() - 1, int(gate_up)),
            "moe_dequant_bf16",
        )  # fmt: skip

    def swiglu_scaled(self, h: torch.Tensor, global_scale: torch.Tensor, inter: torch.Tensor) -> None:
        self._launch_args(self._swiglu, (h.shape[0], 2), 256, (h, global_scale, inter), "moe_swiglu_scaled")

    def norm_sum_routes(self, y, row_of_route, topk_weights, row_scales, norm_weight, out, num_finished: int) -> None:
        self._launch_args(
            self._norm_sum, out.shape[0], 256,
            (y, row_of_route, topk_weights, row_scales, norm_weight, out, num_finished), "moe_norm_sum_routes",
        )  # fmt: skip


_lock = threading.Lock()


@functools.lru_cache(maxsize=None)
def _module(device_index: int, fast_scales: bool) -> _Module:
    with _lock, torch.cuda.device(device_index):
        return _Module(fast_scales)


class _Workspace(NamedTuple):
    """Per-device scratch shared by every layer: calls on one stream never overlap."""

    counters: torch.Tensor  # int32; the kernel leaves them reset at the end of every call
    split_partials: torch.Tensor  # fp32 [2, 256, HIDDEN], self-cleaning (bs 2-16 down k-split pieces)
    epilogue_scratch: torch.Tensor  # int32, per-CTA staging of the one-k-warp configs' epilogue
    unused: torch.Tensor  # passed for the pointer fields of layouts this build does not read


@functools.lru_cache(maxsize=None)
def _workspace(device_index: int) -> _Workspace:
    dev = torch.device("cuda", device_index)
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    return _Workspace(
        counters=torch.zeros(_CTR_WORDS, dtype=torch.int32, device=dev),
        split_partials=torch.zeros(2 * 256 * HIDDEN, dtype=torch.float32, device=dev),
        epilogue_scratch=torch.empty(sms * 64 * 1040 // 4, dtype=torch.int32, device=dev),
        unused=torch.zeros(16, dtype=torch.uint8, device=dev),
    )


# ===== weights =====


class W4A16Experts(NamedTuple):
    """One layer's local experts in the kernel's layout."""

    w13_codes: torch.Tensor  # int32 [E, 8192 * 512]: gate/up rows interleaved in groups of 8
    w13_scales: torch.Tensor  # uint8 [E, 8192 * 256]: E4M3 block scales
    w13_global_scale: torch.Tensor  # fp32 [E]
    w2_codes: torch.Tensor  # int32 [E, 4096 * 512]
    w2_scales: torch.Tensor  # uint8 [E, 4096 * 256]
    w2_global_scale: torch.Tensor  # fp32 [E]
    fast_scales: bool  # every block scale is zero or a positive normal E4M3 value


def _gate_up_rows(device) -> torch.Tensor:
    """Row order of the repacked w13: group j is gate rows 8j..8j+7, then up rows 8j..8j+7."""
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, INTERMEDIATE + 8 * j + (r - 8)).flatten()


def _repack(packed: torch.Tensor, scales: torch.Tensor, rows=None) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [R, 2048] packed E2M1, fp8 [R, 256] scales -> (int32 [R * 512] words, uint8 [R * 256] scales)."""
    num_rows = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(num_rows, 4096)
    sb = scales.view(torch.uint8)
    # A zero block scale makes its 16 values zero whatever their codes: store zero codes.
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    # rows: rg, rowhalf, g; k: kc, kk, tig, jj, pairsel, h
    c = codes.view(num_rows // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
    c = c.reshape(-1, 8).to(torch.int64)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        sign, m2, m1, m0 = _CODE_BITS[v // 2][v % 2]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sign
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    words = q.view(torch.int32).view(-1, 2)[:, 0].contiguous()
    # scales: rg, rowhalf, g; block: kc, kk, tig -> kc, rg, g, tig, kk, rowhalf
    s = sb.reshape(num_rows // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
    return words, s


def _fast_scales(*scales: torch.Tensor) -> bool:
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool((((b >= 0x08) & (b <= 0x7E)) | (b == 0)).all()):
            return False
    return True


def prepare_device(device: torch.device, fast_scales: bool) -> None:
    """Compile the kernel, zero the shared counters and allocate the dequantized-expert buffers before any
    CUDA-graph capture."""
    _module(device.index, fast_scales)
    _workspace(device.index)
    _bf16_weights(device.index)


@torch.no_grad()
def repack_experts(
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> W4A16Experts:
    """Checkpoint NVFP4 tensors of the local experts -> the kernel's layout.

    w13 uint8 [E, 2 * I, H / 2] (gate rows then up rows, low nibble first), w13_scale fp8 [E, 2 * I, H / 16],
    w2 uint8 [E, H, I / 2], w2_scale fp8 [E, H, I / 16], global scales fp32 [E] (W = e2m1 * scale * global).
    """
    num_experts = w13.shape[0]
    dev = w13.device
    rows13 = _gate_up_rows(dev)
    w13_codes = torch.empty((num_experts, 8192 * 512), dtype=torch.int32, device=dev)
    w13_scales = torch.empty((num_experts, 8192 * 256), dtype=torch.uint8, device=dev)
    w2_codes = torch.empty((num_experts, 4096 * 512), dtype=torch.int32, device=dev)
    w2_scales = torch.empty((num_experts, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(num_experts):
        w13_codes[e], w13_scales[e] = _repack(w13[e], w13_scale[e], rows13)
        w2_codes[e], w2_scales[e] = _repack(w2[e], w2_scale[e])
    return W4A16Experts(
        w13_codes=w13_codes,
        w13_scales=w13_scales,
        w13_global_scale=w13_global_scale.float().contiguous(),
        w2_codes=w2_codes,
        w2_scales=w2_scales,
        w2_global_scale=w2_global_scale.float().contiguous(),
        fast_scales=_fast_scales(w13_scales, w2_scales),
    )


# ===== fused path =====


def _fused_call(x, topk_ids, topk_weights, experts: W4A16Experts, norm_weight, local_start: int, out=None):
    m = x.shape[0]
    dev = x.device
    cfg = _config(m)
    module = _module(dev.index, experts.fast_scales)
    ws = _workspace(dev.index)
    pairs = m * TOP_K
    tile_tokens = 8 * cfg.nt
    row_pitch = 256 * (8 // cfg.rw) * 2 + 16
    max_tiles = NUM_LOCAL_EXPERTS + (pairs + tile_tokens - 1) // tile_tokens
    inter = torch.empty(
        max_tiles * (16 // (8 // cfg.rw)) * tile_tokens * row_pitch // 2, dtype=torch.bfloat16, device=dev
    )
    gathered = torch.empty_like(inter) if cfg.nt >= _GATHER_MIN else inter
    if cfg.rw == 4 and cfg.mw == 1:
        split_partials = ws.split_partials
    else:
        split_partials = torch.empty(
            (max(cfg.ks2, 8 if cfg.rw == 8 else 4), pairs, HIDDEN), dtype=torch.float32, device=dev
        )
    if out is None:
        out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev)
    sum_squares = torch.empty(pairs * 64, dtype=torch.float32, device=dev)
    y_bf16 = torch.empty((pairs, HIDDEN), dtype=torch.bfloat16, device=dev)
    unused = ws.unused.data_ptr()
    params = _Params(
        x.data_ptr(), topk_ids.data_ptr(), topk_weights.data_ptr(), m, local_start,
        experts.w13_codes.data_ptr(), experts.w13_scales.data_ptr(), experts.w13_global_scale.data_ptr(),
        experts.w2_codes.data_ptr(), experts.w2_scales.data_ptr(), experts.w2_global_scale.data_ptr(),
        norm_weight.data_ptr(),
        inter.data_ptr(), split_partials.data_ptr(), out.data_ptr(), ws.counters.data_ptr(), pairs,
        gathered.data_ptr(), sum_squares.data_ptr(), unused, y_bf16.data_ptr(),
        unused, unused, unused, unused, unused,
        ws.epilogue_scratch.data_ptr() if cfg.rw == 8 else unused,
        unused, unused,
    )  # fmt: skip
    module.launch(cfg, torch.cuda.get_device_properties(dev).multi_processor_count, params)
    return out


def experts_fused(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    experts: W4A16Experts,
    norm_weight: torch.Tensor,
    local_start: int,
) -> torch.Tensor:
    """BF16 [M, H] = sum over local routes of topk_weight * RMSNorm(norm_weight * expert(x)).

    x BF16 [M, H]; topk_ids int32 [M, 8] global expert ids; topk_weights fp32 [M, 8]; norm_weight fp32 [H],
    the post-expert norm's effective weight. CUDA-graph capturable.
    """
    x = x.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    m = x.shape[0]
    if m == 0:
        return x.new_zeros((0, HIDDEN))
    if m <= MAX_FUSED_TOKENS:
        return _fused_call(x, topk_ids, topk_weights, experts, norm_weight, local_start)
    return torch.cat(
        [
            _fused_call(x[a : a + MAX_FUSED_TOKENS], topk_ids[a : a + MAX_FUSED_TOKENS],
                        topk_weights[a : a + MAX_FUSED_TOKENS], experts, norm_weight, local_start)
            for a in range(0, m, MAX_FUSED_TOKENS)
        ]
    )  # fmt: skip


@torch.no_grad()
def experts_by_route(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    experts: W4A16Experts,
    norm_weight: torch.Tensor,
    local_start: int,
    out: torch.Tensor,
) -> None:
    """``experts_fused`` for large batches, written into ``out``.

    Each kernel call takes ``ROUTES_PER_CALL`` rows of one local route each, grouped by expert, so it streams the
    weights of the few experts those rows use; a slice of tokens would route to nearly every local expert and
    stream all of their weights again. Experts with at least ``MIN_EXPERT_ROUTES_DEQUANTIZED`` routes run as
    cuBLAS GEMMs on BF16-dequantized weights instead. The route counts size the calls on the host, so this
    synchronizes and is not CUDA-graph capturable.
    """
    m = x.shape[0]
    if m == 0:
        return
    dev = x.device
    module = _module(dev.index, experts.fast_scales)
    local = topk_ids.flatten().to(torch.int32) - local_start
    routes = ((local >= 0) & (local < NUM_LOCAL_EXPERTS)).nonzero().squeeze(1)  # token * TOP_K + slot
    counts = torch.bincount(local[routes], minlength=NUM_LOCAL_EXPERTS)
    dequantized = counts >= max(MIN_EXPERT_ROUTES_DEQUANTIZED, 1)
    # Rows grouped by expert, the fused kernel's experts first.
    expert_of_route = local[routes]
    routes = routes[torch.argsort(expert_of_route + NUM_LOCAL_EXPERTS * dequantized[expert_of_route], stable=True)]
    expert_of_route = local[routes]
    counts, dequantized = counts.tolist(), dequantized.tolist()
    num_routes = routes.numel()
    num_fused = sum(c for c, d in zip(counts, dequantized) if not d)
    row_of_route = torch.full((m * TOP_K,), -1, dtype=torch.int32, device=dev)
    row_of_route[routes] = torch.arange(num_routes, dtype=torch.int32, device=dev)
    rows = x.contiguous().index_select(0, routes // TOP_K)
    per_route = torch.empty((num_routes, HIDDEN), dtype=torch.bfloat16, device=dev)
    if num_fused:
        fused = routes[:num_fused]
        # Slot 0 carries the route; -1 is outside every GPU's expert range, so the other slots are skipped.
        ids = torch.full((num_fused, TOP_K), -1, dtype=torch.int32, device=dev)
        ids[:, 0] = expert_of_route[:num_fused] + local_start
        weights = torch.zeros((num_fused, TOP_K), dtype=torch.float32, device=dev)
        weights[:, 0] = topk_weights.flatten()[fused].float()
        for a in range(0, num_fused, ROUTES_PER_CALL):
            b = min(a + ROUTES_PER_CALL, num_fused)
            _fused_call(rows[a:b], ids[a:b], weights[a:b], experts, norm_weight, local_start, out=per_route[a:b])
    if num_fused == num_routes:
        module.sum_routes(per_route, row_of_route, out)
        return
    _dequantized_experts(module, rows, per_route, num_fused, counts, dequantized, experts)
    module.norm_sum_routes(
        per_route,
        row_of_route,
        topk_weights.float().contiguous(),
        experts.w2_global_scale.index_select(0, expert_of_route.long()),
        norm_weight,
        out,
        num_fused,
    )


@functools.lru_cache(maxsize=None)
def _bf16_weights(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One expert's dequantized gate/up and down weights, reused by every layer."""
    dev = torch.device("cuda", device_index)
    return (
        torch.empty((2 * INTERMEDIATE, HIDDEN), dtype=torch.bfloat16, device=dev),
        torch.empty((HIDDEN, INTERMEDIATE), dtype=torch.bfloat16, device=dev),
    )


def _dequantized_experts(module, rows, y, first_row, counts, dequantized, experts: W4A16Experts) -> None:
    """``y[r]`` = the down projection of ``rows[r]`` before its global scale and the post-expert norm, for the
    rows from ``first_row`` on: those of the ``dequantized`` experts, in expert order."""
    w13, w2 = _bf16_weights(rows.device.index)
    a = first_row
    for e in range(NUM_LOCAL_EXPERTS):
        if not dequantized[e]:
            continue
        module.dequant(experts.w13_codes[e], experts.w13_scales[e], w13, gate_up=True)
        module.dequant(experts.w2_codes[e], experts.w2_scales[e], w2, gate_up=False)
        for s in range(a, a + counts[e], MAX_ROWS_PER_GEMM):
            n = min(MAX_ROWS_PER_GEMM, a + counts[e] - s)
            inter = torch.empty((n, INTERMEDIATE), dtype=torch.bfloat16, device=rows.device)
            module.swiglu_scaled(torch.mm(rows[s : s + n], w13.t()), experts.w13_global_scale[e : e + 1], inter)
            torch.mm(inter, w2.t(), out=y[s : s + n])
        a += counts[e]
