"""Muse Spark NVFP4 routed experts on Hopper from one shared weight bank (W4A16).

With ``--moe-runner-backend marlin`` on an sm_90 CUDA device, each Muse Spark MoE layer's native
checkpoint tensors are repacked losslessly at load into one bank (the size of Marlin's repack:
864 MiB for 32 local experts) that replaces Marlin's. Two JIT-built kernel families read it:

- decode / verify batches (``decode_max_tokens``, 224 tokens for the 256-expert model): the fused
  persistent kernels of ``kernels/jit/csrc/muse_spark/bank_decode.cu``, r3g up to 32 tokens and r2l above,
  post-expert norm and routing-weighted sum included;
- larger (prefill / extend) batches: the r3p wgmma grouped GEMM of ``bank_prefill.cu``, then the
  Triton post-expert norm and weighted sum that the Marlin path uses.

Numerics follow the Marlin path: one global gate/up scale per expert (column 0 of
``gate_up_proj_weight_scale_2``, rounded to BF16 as Marlin stores it; the post-expert norm cancels
the up half's gain), BF16 gate/up, SiLU-mul and down outputs, FP32 norm statistics and weighted
sum. The GEMM epilogues round where Marlin does: bf16(bf16(acc) * scale), with the BF16 down
scale.

Any layer or device the kernels do not cover (other GPUs, ROCm, other shapes or norms),
a failed build, warm-up or repack keeps the stock Marlin path. So does a process whose kernels
do not reproduce Marlin on the checkpoint: the first layer on each device is prepared both ways
and both paths run the same inputs before either copy is dropped.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import math
import threading
import time
from pathlib import Path
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)

# Shapes compiled into the kernels.
N_LOCAL = 32
HIDDEN = 4096
INTER = 4096
TOP_K = 8
GROUP = 16
POST_NORM_EPS = 1e-8
# The kernels' MMA leaves weights scaled by 2^-26; the global scales carry the inverse.
SCALE_SHIFT = 2.0**26
# Token limits of the routing tables in bank_decode.cu.
R2L_MAX_TOKENS = 512
R3G_MAX_TOKENS = 32
# Decode kernels while an expert gets at most this many routed tokens on average
# (tokens * top_k / experts): the measured crossover to r3p on H200 (224 tokens, 256 experts).
DECODE_MAX_ROUTES_PER_EXPERT = 7
# Kernel configurations, by position in bank_decode.cu's R2L_CONFIGS / R3G_CONFIGS.
R2L_FULL_K_DOWN, R2L_SPLIT_K_DOWN = 0, 1
R3G_ONE_TILE, R3G_TWO_TILES = 0, 1
# Measured on H200: r3g with one 8-token tile per pass up to 16 tokens, two up to 32; r2l with
# K-split down tasks (twice as many, for parallelism) up to 192 tokens.
R3G_ONE_TILE_MAX_TOKENS = 16
R2L_SPLIT_K_MAX_TOKENS = 192
# r3p: below this many tokens each group kernel chains GEMM1 -> GEMM2 in its own stream (no
# join between the GEMMs); measured on H200.
R3P_CHAIN_MAX_TOKENS = 8192
R3P_GROUPS = 6  # group kernels per GEMM (NGROUPS in bank_prefill.cu)
# Prefill scratch (two BF16 rows of 8 KiB per route: 2 GiB at 16384 tokens) sized by the schedule's
# chunk / prefill token budget within these bounds; longer calls run in chunks of the capacity.
DEFAULT_PREFILL_CAPACITY = 16384  # no published schedule (unit tests)
MIN_PREFILL_CAPACITY = 1024
MAX_PREFILL_CAPACITY = 32768

# Load-time check against stock on the first layer of a device: token counts served by r3g, r2l
# and the prefill GEMM, routed over all experts, through the layer's Marlin forward and through
# the bank. Both round at the same points and differ by summation order: at most 7e-4 measured
# on generated weights (99 % of the output elements are equal). Arbitrary limit, 30 times that.
STOCK_CHECK_TOKENS = (8, 96, 320)
STOCK_CHECK_MAX_REL = 2e-2

# Hopper only. Tests on other GPUs add their capability here to run the mma.sync emulation build.
SUPPORTED_CAPABILITIES = {(9, 0)}

_CSRC = Path(__file__).resolve().parents[3] / "kernels/jit/csrc/muse_spark"

_DECODE_CPP = """
int64_t r2l_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor A1, torch::Tensor S1,
                    torch::Tensor g1, torch::Tensor A2, torch::Tensor S2, torch::Tensor g2, torch::Tensor normw,
                    int64_t local_start, torch::Tensor out, int64_t config, torch::Tensor ctl);
int64_t r3g_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor A1, torch::Tensor S1,
                    torch::Tensor g1, torch::Tensor A2, torch::Tensor S2, torch::Tensor g2, torch::Tensor normw,
                    int64_t local_start, torch::Tensor out, int64_t config, torch::Tensor ctl);
"""

_PREFILL_CPP = """
void r3p_forward(at::Tensor xm, at::Tensor lids, at::Tensor A1, at::Tensor S1, at::Tensor g1, at::Tensor A2,
                 at::Tensor S2, at::Tensor g2, at::Tensor ws, at::Tensor rpos, at::Tensor rowroute, at::Tensor Xg,
                 at::Tensor Ig, at::Tensor out, at::Tensor tasks1, at::Tensor tasks2, int64_t grid, bool chained);
"""


# ===== JIT build =====


def _wgmma_wrappers(widths: tuple[int, ...] = (16, 32, 48, 64, 80, 96, 112, 128)) -> str:
    """wgmma.m64nNk16 (A from registers) wrappers for every N class r3p instantiates."""
    parts = []
    for n in widths:
        nr = n // 2
        regs = ",".join("%" + str(i) for i in range(nr))
        outs = ", ".join('"+f"(d[' + str(i) + "])" for i in range(nr))
        parts.append(
            "template <> DEVI void wgmma_rs<" + str(n) + ">(float* d, const uint32_t* a, "
            "uint64_t desc, int scale_d) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %' + str(nr + 5) + ', 0;\\n"\n'
            '    "wgmma.mma_async.sync.aligned.m64n' + str(n) + "k16.f32.bf16.bf16 {"
            + regs + "}, {%" + str(nr) + ",%" + str(nr + 1) + ",%" + str(nr + 2) + ",%"
            + str(nr + 3) + "}, %" + str(nr + 4) + ', p, 1, 1, 0;\\n}\\n"\n'
            "    : " + outs + "\n"
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));\n}\n'
        )
    return "".join(parts)


def _compile(kind: str, capability: tuple[int, int]):
    from sglang.srt.layers.muse_spark.muse_spark_jit import load_inline_once

    major, minor = capability
    if kind == "decode":
        src = (_CSRC / "bank_decode.cu").read_text(encoding="utf-8")
        cpp, functions = _DECODE_CPP, ["r2l_forward", "r3g_forward"]
        cc = f"{major}{minor}"
        flags = ["-O3", "-lineinfo"]
    else:
        src = (_CSRC / "bank_prefill.cu").read_text(encoding="utf-8")
        src = src.replace("//@@WGMMA_WRAPPERS@@", _wgmma_wrappers())
        cpp, functions = _PREFILL_CPP, ["r3p_forward"]
        sm90 = capability == (9, 0)
        cc = f"{major}{minor}" + ("a" if sm90 else "")
        flags = ["-O3", f"-DR3P_SM90={int(sm90)}"]
    flags.append(f"-DMUSE_MARLIN_ROUNDING={int(config().marlin_rounding)}")
    # An explicit arch keeps torch from adding TORCH_CUDA_ARCH_LIST targets.
    flags.append(f"-gencode=arch=compute_{cc},code=sm_{cc}")
    digest = hashlib.sha1((src + cpp + " ".join(flags)).encode()).hexdigest()[:12]
    return load_inline_once(
        name=f"muse_bank_{kind}_{digest}",
        cpp_sources=[cpp],
        cuda_sources=[src],
        functions=functions,
        extra_cuda_cflags=flags,
        verbose=False,
    )


_BUILD_LOCK = threading.Lock()
_BUILDS: dict[str, concurrent.futures.Future] = {}


def start_build(capability: tuple[int, int]) -> None:
    """Compile the extensions in the background (overlaps checkpoint loading)."""
    with _BUILD_LOCK:
        if _BUILDS:
            return
        kinds = ["decode", "prefill"] if config().prefill else ["decode"]
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=len(kinds), thread_name_prefix="muse-bank-jit"
        )
        for kind in kinds:
            _BUILDS[kind] = pool.submit(_compile, kind, capability)
        pool.shutdown(wait=False)


def _ext(kind: str):
    return _BUILDS[kind].result()


# ===== Bank packing (lossless) =====

# Where dq4() expects each bit: (target BF16 bit, nibble 0 = low / 1 = high, code bit).
_TARGET = (
    (6, 0, 0), (7, 0, 1), (8, 0, 2), (15, 0, 3),
    (22, 1, 0), (23, 1, 1), (24, 1, 2), (31, 1, 3),
)  # fmt: skip
_D_IDENTITY = {6, 7, 15, 22, 23, 31}


def _src_bit(j: int, b: int) -> int:
    """Bit of the packed word that dq4() moves to BF16 bit b of pair j."""
    if j < 3:
        return (b - (10, 14, 20)[j]) % 32
    return b if b in _D_IDENTITY else (b - 24) % 32


def _pack_word(b: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 4] (one 32-bit word's bytes) -> int32 [...] in dq4()'s bit layout."""
    b = b.to(torch.int32)
    out = torch.zeros(b.shape[:-1], dtype=torch.int32, device=b.device)
    for j in range(4):
        for bit, nib, k in _TARGET:
            code_bit = (b[..., j] >> (4 * nib + k)) & 1
            out |= code_bit << _src_bit(j, bit)
    return out


def _pack_weights(rows: torch.Tensor, gated: bool) -> torch.Tensor:
    """uint8 [R, 2048] of one expert -> int32 [GW, chunk 32, v 4, lane 32, 4 words]."""
    if gated:  # rows tile*4096 + gw*16 + h*8 + g, tile 0 = gate, 1 = up
        t = rows.view(2, 256, 2, 8, 32, 4, 16).permute(1, 4, 0, 2, 3, 5, 6)
    else:  # rows gw*32 + tile*16 + h*8 + g
        t = rows.view(128, 2, 2, 8, 32, 4, 16).permute(0, 4, 1, 2, 3, 5, 6)
    t = t.contiguous().view(*t.shape[:-1], 4, 4)
    return _pack_word(t).contiguous()


def _recode_scales(sf: torch.Tensor) -> torch.Tensor:
    """float8_e4m3fn -> uint8 E5M3 code (bias 10, no sign): 2^(E-10) * (1 + m/8)."""
    v = sf.float()
    if bool((v < 0).any()):
        raise ValueError("negative block scales are not supported by the bank kernels")
    m, ex = torch.frexp(v)
    code = ((ex.to(torch.int32) - 1 + 10) << 3) | ((m * 2 - 1) * 8).round().to(
        torch.int32
    )
    code = torch.where(v == 0, torch.zeros_like(code), code)
    back = torch.where(
        code == 0,
        torch.zeros_like(v),
        torch.ldexp(1 + (code & 7).float() / 8, (code >> 3) - 10),
    )
    if not torch.equal(back, v):
        raise ValueError("block scales do not re-encode losslessly")
    return code.to(torch.uint8)


def _pack_scales(code: torch.Tensor, gated: bool) -> torch.Tensor:
    """uint8 codes [R, 256] of one expert -> uint8 [GW, chunk 32, lane 32, 8 bytes]."""
    if gated:
        t = code.view(2, 256, 2, 8, 32, 4, 2).permute(1, 4, 3, 5, 0, 2, 6)
    else:
        t = code.view(128, 2, 2, 8, 32, 4, 2).permute(0, 4, 3, 5, 1, 2, 6)
    return t.contiguous()


def _zero_unscaled_blocks(rows: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Zero the codes of zero-scale blocks: the kernels' scale decode never yields 0."""
    zero = sf.float() == 0
    if not bool(zero.any()):
        return rows
    return torch.where(
        zero.repeat_interleave(8, dim=-1), torch.zeros_like(rows), rows
    )


def build_bank(
    *,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
    norm_weight: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """The stream bank from native tensors: w13 u8 [32, 8192, 2048] (gate rows, then up),
    e4m3 scales, FP32 global scales [32] (or [32, 2]: gate column used), w2 likewise."""
    packers = {
        "A1": lambda e: _pack_weights(_zero_unscaled_blocks(w13[e], w13_sf[e]), True),
        "S1": lambda e: _pack_scales(_recode_scales(w13_sf[e]), True),
        "A2": lambda e: _pack_weights(_zero_unscaled_blocks(w2[e], w2_sf[e]), False),
        "S2": lambda e: _pack_scales(_recode_scales(w2_sf[e]), False),
    }
    # Filled expert by expert: the packing temporaries stay at one expert's size.
    bank = {}
    for e in range(N_LOCAL):
        for key, pack in packers.items():
            packed = pack(e)
            if e == 0:
                bank[key] = packed.new_empty((N_LOCAL, *packed.shape))
            bank[key][e].copy_(packed)
    # Marlin stores the global scales in BF16; the down scale's rounding cancels in the
    # post-expert norm, the gate scale's does not (it scales the SiLU input).
    gate_gs = (w13_gs[:, 0] if w13_gs.dim() == 2 else w13_gs).float()
    gate_gs = gate_gs.to(torch.bfloat16).float()
    down_gs = w2_gs.reshape(N_LOCAL).float()
    if config().marlin_rounding:
        down_gs = down_gs.to(torch.bfloat16).float()
    return {
        **bank,
        "g1": (gate_gs * SCALE_SHIFT).contiguous(),
        "g2": (down_gs * SCALE_SHIFT).contiguous(),
        "normw": norm_weight.to(torch.bfloat16).float().contiguous(),
    }


# ===== Per-device state: control buffers, prefill scratch, resolved plan =====


def _prefill_capacity() -> int:
    from sglang.srt import runtime_context as ctx

    try:
        schedule = ctx.get_schedule()
        sizes = (schedule.chunked_prefill_size, schedule.max_prefill_tokens)
    except ValueError:  # no published schedule (unit tests)
        return DEFAULT_PREFILL_CAPACITY
    capacity = max((int(s) for s in sizes if s is not None and s > 0), default=0)
    return max(MIN_PREFILL_CAPACITY, min(capacity or DEFAULT_PREFILL_CAPACITY, MAX_PREFILL_CAPACITY))


class _DeviceState:
    """Shared by every layer on the device: layers run one after another on one stream,
    and every kernel chain resets its counters before it returns."""

    def __init__(self, device: torch.device, *, capacity: int, prefill: bool, decode_max_tokens: int):
        i32 = torch.int32
        self.r2l_ctl = torch.zeros(4 + 1024 + 16 * 1024, dtype=i32, device=device)
        self.r3g_ctl = torch.zeros(8 + 256, dtype=i32, device=device)
        self.r3p_ctl = torch.zeros(128, dtype=i32, device=device)
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.r3g_ok = {R3G_ONE_TILE: False, R3G_TWO_TILES: False}
        # Without the prefill GEMM every batch runs the decode kernels (in 512-token chunks).
        self.capacity = capacity if prefill else 0
        self.decode_max_tokens = decode_max_tokens
        self.rows = self.rpos = self.rowroute = self.tasks1 = self.tasks2 = None
        if self.capacity:
            routes = TOP_K * self.capacity
            tiles = N_LOCAL + (routes + 15) // 16
            # [GEMM1 input | GEMM2 input], plus a separate route output when chained.
            self.rows = torch.empty(
                (2 * routes, HIDDEN), dtype=torch.bfloat16, device=device
            )
            self.rpos = torch.empty(routes, dtype=i32, device=device)
            self.rowroute = torch.empty(routes, dtype=i32, device=device)
            self.tasks1 = torch.empty((R3P_GROUPS * 32 * tiles, 4), dtype=i32, device=device)
            self.tasks2 = torch.empty((R3P_GROUPS * 16 * tiles, 4), dtype=i32, device=device)

    def drop_prefill(self) -> None:
        """Larger batches run the decode kernels from now on; frees the prefill scratch."""
        self.capacity = 0
        self.rows = self.rpos = self.rowroute = self.tasks1 = self.tasks2 = None


_STATES: dict[int, _DeviceState] = {}


def _state(device: torch.device) -> _DeviceState:
    return _STATES[device.index]


# ===== Forward =====


def _decode(x, ids, tw, bank, local_start: int, state: _DeviceState) -> torch.Tensor:
    tokens = x.shape[0]
    if tokens > R2L_MAX_TOKENS:
        return torch.cat(
            [
                _decode(x[i : i + R2L_MAX_TOKENS], ids[i : i + R2L_MAX_TOKENS],
                        tw[i : i + R2L_MAX_TOKENS], bank, local_start, state)
                for i in range(0, tokens, R2L_MAX_TOKENS)
            ]
        )  # fmt: skip
    out = torch.empty_like(x)
    weights = (bank["A1"], bank["S1"], bank["g1"], bank["A2"], bank["S2"], bank["g2"])
    if tokens <= R3G_MAX_TOKENS:
        r3g = R3G_ONE_TILE if tokens <= R3G_ONE_TILE_MAX_TOKENS else R3G_TWO_TILES
        if state.r3g_ok[r3g]:
            grid = _ext("decode").r3g_forward(
                x, ids, tw, *weights, bank["normw"], local_start, out, r3g, state.r3g_ctl
            )
            if grid > 0:
                return out
    r2l = R2L_SPLIT_K_DOWN if tokens <= R2L_SPLIT_K_MAX_TOKENS else R2L_FULL_K_DOWN
    grid = _ext("decode").r2l_forward(
        x, ids, tw, *weights, bank["normw"], local_start, out, r2l, state.r2l_ctl
    )
    if grid <= 0:
        raise RuntimeError(f"r2l config {r2l} does not fit on this device")
    return out


def _prefill_routes(x, lids, bank, state: _DeviceState) -> torch.Tensor:
    """BF16 [T * 8, 4096] route outputs; rows of remote routes are left unwritten."""
    tokens = x.shape[0]
    routes = TOP_K * tokens
    chained = tokens < R3P_CHAIN_MAX_TOKENS and 3 * tokens <= 2 * state.capacity
    gemm1_in = state.rows[:routes]
    gemm2_in = state.rows[routes : 2 * routes]
    out = state.rows[2 * routes : 3 * routes] if chained else gemm1_in
    _ext("prefill").r3p_forward(
        x, lids.reshape(-1), bank["A1"], bank["S1"], bank["g1"], bank["A2"],
        bank["S2"], bank["g2"], state.r3p_ctl, state.rpos[:routes],
        state.rowroute[:routes], gemm1_in, gemm2_in, out, state.tasks1,
        state.tasks2, state.sms, chained,
    )  # fmt: skip
    return out


def _prefill(x, ids, tw, bank, local_start: int, state: _DeviceState) -> torch.Tensor:
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
        fused_post_expert_norm_weighted_sum,
    )

    tokens = x.shape[0]
    if tokens > state.capacity:
        step = state.capacity
        return torch.cat(
            [
                _prefill(x[i : i + step], ids[i : i + step], tw[i : i + step], bank,
                         local_start, state)
                for i in range(0, tokens, step)
            ]
        )  # fmt: skip
    lids = ids - local_start
    routes = _prefill_routes(x, lids, bank, state)
    slot_ids = torch.where((lids >= 0) & (lids < N_LOCAL), lids, -1)
    return fused_post_expert_norm_weighted_sum(
        routes.view(tokens, TOP_K, HIDDEN),
        tw,
        norm_weight=bank["normw"],
        eps=POST_NORM_EPS,
        weight_first=True,
        slot_expert_ids=slot_ids,
    )


class BankConfig:
    """Switches read once from the environment."""

    def __init__(self):
        self.enabled = envs.SGLANG_ENABLE_MUSE_SPARK_BANK_MOE.get()
        # The GEMM epilogues round where Marlin does: bf16(bf16(acc) * scale).
        self.marlin_rounding = True
        # Cleared when the r3p build fails: larger batches then run the decode kernels.
        self.prefill = True


_CONFIG: Optional[BankConfig] = None


def config() -> BankConfig:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = BankConfig()
    return _CONFIG


def forward(
    *,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    bank: dict[str, torch.Tensor],
    local_start: int,
) -> torch.Tensor:
    """out[t] = sum over local routes of w * rmsnorm(normw * expert(x[t])), BF16 [T, 4096].

    hidden_states: pre-expert-normed BF16 [T, 4096]; topk_ids: global expert ids [T, 8].
    """
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    return _run(x, ids, tw, bank, local_start, _state(x.device))


def _run(x, ids, tw, bank, local_start: int, state: _DeviceState) -> torch.Tensor:
    if x.shape[0] <= state.decode_max_tokens or not state.capacity:
        return _decode(x, ids, tw, bank, local_start, state)
    return _prefill(x, ids, tw, bank, local_start, state)


# ===== Load-time check against stock =====


def _stock_differences(layer, bank) -> list[float]:
    """Relative L2 difference between the bank kernels and the layer's Marlin forward per
    STOCK_CHECK_TOKENS entry; the layer must hold Marlin's repack of the bank's tensors."""
    device = bank["A1"].device
    state = _STATES[device.index]
    experts, local_start = layer.global_num_experts, layer.local_expert_offset
    gen = torch.Generator(device=device).manual_seed(0)
    differences = []
    for tokens in STOCK_CHECK_TOKENS:
        x = torch.randn((tokens, HIDDEN), generator=gen, device=device).bfloat16()
        scores = torch.rand((tokens, experts), generator=gen, device=device)
        tw, ids = scores.topk(TOP_K, dim=-1)
        # Rotate the most routed rank's experts onto this rank's.
        busiest = torch.bincount((ids // N_LOCAL).flatten()).argmax()
        ids = ((ids - N_LOCAL * busiest + local_start) % experts).to(torch.int32).contiguous()
        tw = (tw / tw.sum(dim=-1, keepdim=True)).contiguous()
        want = layer._forward_marlin(x, tw, ids, layer.post_expert_norm).float()
        got = _run(x, ids, tw, bank, local_start, state).float()
        differences.append(float((got - want).norm() / want.norm().clamp(min=1e-30)))
    torch.cuda.synchronize(device)
    return differences


def _within_limit(differences: list[float]) -> bool:
    return all(math.isfinite(d) and d <= STOCK_CHECK_MAX_REL for d in differences)


def _matches_stock(layer, bank) -> bool:
    """Run the stock check of the bank's device and keep the decision for the process."""
    device = bank["A1"].device
    state = _STATES[device.index]
    r3p_note = ""
    try:
        differences = _stock_differences(layer, bank)
        if state.capacity and _within_limit(differences[:-1]) and not _within_limit(differences[-1:]):
            # Only the prefill GEMM differs: larger batches run the decode kernels.
            r3p_note = f"; r3p differed by {differences[-1]:.2e} and is off"
            state.drop_prefill()
            differences = _stock_differences(layer, bank)
        passed = _within_limit(differences)
        report = (
            f"relative difference to Marlin at {STOCK_CHECK_TOKENS} tokens: "
            f"{', '.join(f'{d:.2e}' for d in differences)} (limit {STOCK_CHECK_MAX_REL:.0e}){r3p_note}"
        )
    except Exception as error:  # noqa: BLE001 - a check that cannot run keeps Marlin
        passed, report = False, f"the check against Marlin raised {repr(error)[:300]}"
    if not passed:
        config().enabled = False
        del _STATES[device.index]
        _log_once(logging.ERROR, "Muse bank MoE off, using Marlin: %s", report)
        _set_status(f"Marlin ({report})")
        return False
    _STOCK_CHECKED.add(device.index)
    kernels = (
        f"bank kernels, decode <= {state.decode_max_tokens} tokens, r3g one / two tiles "
        f"{state.r3g_ok[R3G_ONE_TILE]} / {state.r3g_ok[R3G_TWO_TILES]}, prefill "
        f"{f'r3p in calls of {state.capacity} tokens' if state.capacity else 'r2l'}"
    )
    logger.info("Muse bank MoE on: %s; %s", kernels, report)
    _set_status(f"{kernels}; {report}")
    return True


_STATUS: Optional[str] = None
_STATUS_LOGS_LEFT = 2
_LAST_FORWARD_S = 0.0
# Startup runs its warm-up and graph-capture forwards back to back; the first request follows the
# pool allocations. Arbitrary; any pause between those phases is longer.
_STATUS_REPEAT_PAUSE_S = 30.0


def _set_status(text: str) -> None:
    """Keep the first decision of this process for log_status."""
    global _STATUS
    if _STATUS is None:
        _STATUS = text


def log_status() -> None:
    """Which path serves the NVFP4 experts and why: at the first expert forward of the process,
    and once more at the first forward after a pause, so the line also sits beside the first request."""
    global _STATUS_LOGS_LEFT, _LAST_FORWARD_S
    if _STATUS_LOGS_LEFT == 0 or _STATUS is None:
        return
    now = time.monotonic()
    if _STATUS_LOGS_LEFT == 2 or now - _LAST_FORWARD_S >= _STATUS_REPEAT_PAUSE_S:
        _STATUS_LOGS_LEFT -= 1
        logger.info("Muse bank MoE status: %s", _STATUS)
    _LAST_FORWARD_S = now


# ===== Load-time integration =====


def unsupported_reason(layer) -> Optional[str]:
    """Why ``layer`` (MuseSpark1xFp4Experts on the Marlin backend) cannot use the bank."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if not config().enabled:
        return "off: SGLANG_ENABLE_MUSE_SPARK_BANK_MOE, or an earlier build / warm-up / stock-check failure"
    if not is_cuda():
        return "not a CUDA device"
    capability = torch.cuda.get_device_capability(layer.gate_up_proj.device)
    if capability not in SUPPORTED_CAPABILITIES:
        return f"compute capability {capability}"
    shapes = (
        layer.num_local_experts,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.top_k,
        layer.quant_config.group_size,
    )
    if shapes != (N_LOCAL, HIDDEN, INTER, TOP_K, GROUP):
        return f"(local experts, hidden, intermediate, top-k, group) = {shapes}"
    norm = layer.post_expert_norm
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or norm.eps != POST_NORM_EPS:
        return "the kernels fuse only the weight-first post-expert norm with eps 1e-8"
    for name, (shape, dtype) in _NATIVE_LAYOUT.items():
        tensor = layer._parameters.get(name)
        if tensor is None or tuple(tensor.shape) != shape or tensor.dtype != dtype:
            return f"{name} is not the packed NVFP4 checkpoint layout {shape}"
    return None


def _decode_max_tokens(layer) -> int:
    """Largest batch for the decode kernels (see DECODE_MAX_ROUTES_PER_EXPERT)."""
    tokens = DECODE_MAX_ROUTES_PER_EXPERT * layer.global_num_experts // layer.top_k
    return min(tokens, R2L_MAX_TOKENS)


# Checkpoint layout the packers read: E2M1 nibbles (gate rows, then up rows) and one
# E4M3 scale per GROUP input columns.
_NATIVE_LAYOUT = {
    "gate_up_proj": ((N_LOCAL, 2 * INTER, HIDDEN // 2), torch.uint8),
    "down_proj": ((N_LOCAL, HIDDEN, INTER // 2), torch.uint8),
    "gate_up_proj_weight_scale": ((N_LOCAL, 2 * INTER, HIDDEN // GROUP), torch.float8_e4m3fn),
    "down_proj_weight_scale": ((N_LOCAL, HIDDEN, INTER // GROUP), torch.float8_e4m3fn),
}
_NATIVE_PARAMS = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)
# Marlin's repack of them (ModelOptNvFp4FusedMoEMethod's names).
_MARLIN_PARAMS = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
)
# Devices whose kernels reproduced Marlin on the first layer loaded there.
_STOCK_CHECKED: set[int] = set()
_LOGGED: set[str] = set()


def _log_once(level: int, message: str, *args) -> None:
    if message not in _LOGGED:
        _LOGGED.add(message)
        logger.log(level, message, *args)


def attach_bank(layer, *, prepare_marlin) -> bool:
    """Serve ``layer`` from the bank (True), or from Marlin after ``prepare_marlin(layer)``
    (False). The first layer on a device runs both paths on the same inputs, so the kernels
    serve a process only where they reproduce stock on the checkpoint's own weights."""
    bank = _prepare_bank(layer)
    if bank is None:
        prepare_marlin(layer)
        return False
    if bank["A1"].device.index in _STOCK_CHECKED:
        for name in _NATIVE_PARAMS:
            del layer._parameters[name]
        layer.bank = bank
        return True
    prepare_marlin(layer)
    matches = _matches_stock(layer, bank)
    if matches:
        for name in _MARLIN_PARAMS:
            del layer._parameters[name]
        layer.bank = bank
    del bank
    # Give the dropped copy (Marlin's, or the bank) back before the KV pool is sized.
    torch.cuda.empty_cache()
    return matches


def _prepare_bank(layer) -> Optional[dict[str, torch.Tensor]]:
    """The layer's bank from its native tensors (left in place), None where it stays on
    Marlin. The first bank on a device also warms the kernels up."""
    reason = unsupported_reason(layer)
    if reason is not None:
        _log_once(logging.INFO, "Muse bank MoE off (%s); using Marlin.", reason)
        _set_status(f"Marlin ({reason})")
        return None
    device = layer.gate_up_proj.device
    start_build(torch.cuda.get_device_capability(device))
    try:
        _ext("decode")
    except Exception as error:  # noqa: BLE001 - any build failure keeps stock Marlin
        _log_once(logging.ERROR, "Muse bank MoE build failed, using Marlin: %s", repr(error))
        _set_status(f"Marlin (build failed: {repr(error)[:300]})")
        return None
    if config().prefill:
        try:
            _ext("prefill")
        except Exception as error:  # noqa: BLE001 - prefill then runs the decode kernels
            config().prefill = False
            _log_once(logging.ERROR, "Muse bank MoE prefill build failed, using r2l: %s", repr(error))
    norm_weight = layer.post_expert_norm._get_effective_weight()
    if norm_weight is None:
        norm_weight = torch.ones(HIDDEN, dtype=torch.bfloat16, device=device)
    try:
        bank = build_bank(
            w13=layer.gate_up_proj.data,
            w13_sf=layer.gate_up_proj_weight_scale.data,
            w13_gs=layer.gate_up_proj_weight_scale_2.data,
            w2=layer.down_proj.data,
            w2_sf=layer.down_proj_weight_scale.data,
            w2_gs=layer.down_proj_weight_scale_2.data,
            norm_weight=norm_weight,
        )
    except ValueError as error:
        _log_once(logging.WARNING, "Muse bank MoE: %s; this layer uses Marlin.", error)
        _set_status(f"Marlin for a layer ({error})")
        return None
    if device.index not in _STATES:
        state = _DeviceState(
            device,
            capacity=_prefill_capacity(),
            prefill=config().prefill,
            decode_max_tokens=_decode_max_tokens(layer),
        )
        try:
            _warm_up(bank, state, device)
        except RuntimeError as error:
            config().enabled = False
            _log_once(logging.ERROR, "Muse bank MoE warm-up failed, using Marlin: %s", repr(error))
            _set_status(f"Marlin (warm-up failed: {repr(error)[:300]})")
            return None
        _STATES[device.index] = state
    return bank


def _warm_up(bank, state: _DeviceState, device: torch.device) -> None:
    """First launches outside graph capture: kernel attributes, occupancy, driver entry
    points and r3p's side streams; r3g configs that do not fit leave their batches to r2l."""
    gen = torch.Generator(device=device).manual_seed(0)

    def inputs(tokens):
        x = torch.randn((tokens, HIDDEN), generator=gen, device=device).bfloat16()
        ids = torch.randint(0, 64, (tokens, TOP_K), generator=gen, device=device)
        tw = torch.full((tokens, TOP_K), 1.0 / TOP_K, device=device)
        return x, ids.to(torch.int32), tw

    weights = (bank["A1"], bank["S1"], bank["g1"], bank["A2"], bank["S2"], bank["g2"])
    ext = _ext("decode")
    for r3g, tokens in ((R3G_ONE_TILE, 8), (R3G_TWO_TILES, 32)):
        x, ids, tw = inputs(tokens)
        out = torch.empty_like(x)
        grid = ext.r3g_forward(x, ids, tw, *weights, bank["normw"], 0, out, r3g, state.r3g_ctl)
        state.r3g_ok[r3g] = grid > 0
    for r2l, tokens in ((R2L_SPLIT_K_DOWN, 64), (R2L_FULL_K_DOWN, 256)):
        x, ids, tw = inputs(tokens)
        out = torch.empty_like(x)
        if ext.r2l_forward(x, ids, tw, *weights, bank["normw"], 0, out, r2l, state.r2l_ctl) <= 0:
            raise RuntimeError(f"r2l config {r2l} does not fit on this device")
    if state.capacity:
        # Both stage plans (chained and joined) and every group kernel.
        for tokens in (300, min(state.capacity, R3P_CHAIN_MAX_TOKENS)):
            x, ids, tw = inputs(tokens)
            _prefill_routes(x, ids, bank, state)
    torch.cuda.synchronize(device)


__all__ = ["attach_bank", "build_bank", "config", "forward", "log_status", "start_build"]
