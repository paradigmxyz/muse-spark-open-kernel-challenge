"""Fused gated decode / verify attention (public alygg77 / vjeux kernel), ported for SGLang by team paldee.

Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
Submitted by alygg77 under the Apache License 2.0 with this notice retained
(https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a, kernels/muse_attention_decode.py, Copyright 2026 alygg77).
The launch plan below (`plan`) is that file's `_plan` / `_launch` logic, with the per-call torch scratch allocation replaced
by one static workspace; the CUDA source is csrc/muse_spark/attention_decode_sm90.cuh (device code unchanged).

What one call does (everything between the QKV and output projections of a Muse Spark attention layer):
RMSNorm of q and k (+ interleaved RoPE on sliding layers), FP8 E4M3 cache write of the new k / v, attention of the q_len
(1 or 8) new tokens over the paged FP8 cache (sliding window 2048 or full), rmsnorm(attn) * sigmoid(gate), BF16 out.

Capture / graph rules (the reasons for the structure of this file):
* The workspace is allocated and zeroed ONCE in ``prepare`` (outside capture); a zeroing inside a capture would be recorded
  and never run, leaving garbage counters. The kernel leaves the workspace zero after every call, so one workspace serves
  all layers on one stream. ``workspace_clean`` checks it from the host (eager only).
* The plan depends on shapes only (batch, q_len, window, page-table width, page size, SM count): nothing is read from device
  data, nothing syncs. The first launch of each q_len does the one-time ``cudaFuncSetAttribute`` / occupancy queries, so
  ``prepare`` (self test) must run both q_lens before any capture.
* ``out`` is a fresh ``torch.empty`` per call (legal inside capture, comes from the graph's private pool).
* The cooperative variants' grid-barrier spins give up after 100 ms (csrc/muse_spark/attention_decode_sm90.cuh) instead of trapping. The
  workspace tail holds three health words (``fault_counters``: events, OR of the site codes = sticky fault flag, and a poison
  scalar that is 1.0 until a fault and NaN after it). The workspace counters are dirty after a fault: with the guard on
  (``set_guard``, SGLANG_MUSE_SPARK_SM90_ATTN_GUARD) every output is multiplied by the poison scalar (one tiny launch per layer), so every
  later launch of every plan returns NaN until ``reset_faults``; without it only the cooperative finalize of the faulting launch
  writes NaN (and the fault words record it).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HEAD_DIM = 64
Q_HEADS_PER_PAIR = 16
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
MAX_REQUEST_PAIRS = 4096
TILE_KEYS = 64
LOG2E = 1.4426950408889634
COOP_BIT = 1
PDL_BIT = 16  # never set here: the kernel is launched without programmatic dependent launch
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22
RMS_EPS = 1e-5  # hard-coded in the kernel (q / k norm and the output norm); the caller must check the model's eps
WORKSPACE_ROWS = 1 << 16  # 16 MiB acc + 0.25 MiB l + 0.25 MiB counters; a plan that needs more runs the stock path
ROPE_FREQS = HEAD_DIM // 2
ATT_HL = WORKSPACE_ROWS - 16  # first health word in `cnt` (the .cuh's ATT_HL = 65520; counters live below index 30100)
POISON_ONE = 0x3F800000  # float 1.0 bit pattern of the poison scalar
FAULT_SITES = {1: "per-request cooperative barrier", 2: "flat grid barrier"}

@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_attention_sm90",
        cuda_files=["muse_spark/attention_decode_sm90.cuh"],
        cuda_wrappers=[("run", "MuseSparkAttentionSm90::run")],
    )


def build_module() -> None:
    """Compile and load the kernel (cached across the TP ranks by load_jit's file lock)."""
    _jit_module()


class Plan(NamedTuple):
    n_splits: int
    flat: int
    cs: int
    ncl: int
    nc: int
    tma: int


def _splits(tiles: int, quota: int) -> int:
    return max(1, min(tiles, quota))


def _copies(n: int, cap: int) -> int:
    return max(1, min(n, cap))


def _headroom(target: int) -> int:
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _base_plan(B: int, pairs: int, L: int, window: int, max_pages: int, P: int, sms: int) -> dict:
    """Public `_plan`: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all requests; clusters of `cs` CTAs
    reduce through DSMEM (`ncl` clusters per request); `nc` workspace copies."""
    target = 2 * sms
    if not window and 1 < B <= MAX_BATCH:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        if L == 8:
            n = _splits(tiles, _headroom(target) // reqs)
            return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 8))
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4), coop=0)
    if L == 1 and reqs < 24:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    if L == 8 and reqs < 16:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if L == 8 and reqs >= 16:
        n = _splits(tiles, (target if reqs >= 24 else sms) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
    if reqs >= 24:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
    cs = 16
    limit = 2 * sms if L == 1 else sms
    if L == 8 and target == sms:
        limit = (sms * 15) // 16
    while cs > 4 and reqs * cs > limit:
        cs //= 2
    ncl = 1
    while cs * ncl > tiles and cs > 4:
        cs //= 2
    if cs * ncl > tiles or cs < 4:
        n = _splits(tiles, target // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_copies(n, 4))
    return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_copies(ncl, 4))


def plan(B: int, L: int, window: int, max_pages: int, P: int, sms: int, kv_heads: int = 2) -> Plan:
    """Launch plan of the public `_launch` for one shape (host arithmetic only; the public file's per-shape overrides are not used)."""
    pairs = kv_heads // 2
    p = _base_plan(B, pairs, L, window, max_pages, P, sms)
    n_splits, flat, cs, ncl, nc = p["n_splits"], p["flat"], p["cs"], p["ncl"], p["nc"]
    if flat:
        coop = int(p.get("coop", int(L == 8 and n_splits * pairs <= 2 * sms)))
    else:
        coop = int(p.get("coop", 0 if (cs > 1 or n_splits < 64) else int(n_splits * B * pairs <= 2 * sms)))
    tma = int(p.get("tma", 0)) | (coop << COOP_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    return Plan(n_splits, flat, cs, ncl, nc, tma)


def supported(B: int, L: int, P: int, hq: int = 16, hkv: int = 2, head_dim: int = HEAD_DIM) -> bool:
    return (
        head_dim == HEAD_DIM
        and hq == 8 * hkv
        and hkv % 2 == 0
        and L in SUPPORTED_Q_LENS
        and 1 <= B <= MAX_BATCH
        and P > 0
        and (P & (P - 1)) == 0
        and B * (hkv // 2) <= MAX_REQUEST_PAIRS
    )


# ----------------------------------------------------------------------------- per-device state


class State(NamedTuple):
    acc: torch.Tensor  # fp32 [rows * 64]
    l: torch.Tensor  # fp32 [rows]
    cnt: torch.Tensor  # int32 [rows]
    poison: torch.Tensor  # fp32 0-dim view of cnt[ATT_HL + 2]: 1.0, NaN after a fault (the guard multiplies every output by it)
    ones: torch.Tensor  # fp32 [1]: the k / v cache scales (SGLang leaves them None = 1)
    sms: int
    freqs: Dict[float, torch.Tensor]  # rope theta -> fp32 [32] inverse frequencies (theta 0 -> zeros)


_states: Dict[torch.device, State] = {}


def _inv_freq(theta: float, device: torch.device) -> torch.Tensor:
    if theta:
        t = 1.0 / (theta ** (torch.arange(0, 2 * ROPE_FREQS, 2, device=device).float() / (2 * ROPE_FREQS)))
    else:
        t = torch.zeros(ROPE_FREQS, device=device)
    return t.float().contiguous()


def prepare(device: torch.device, thetas=(0.0, 500000.0)) -> State:
    """Allocate the zeroed workspace and the per-theta frequency tables. Must run outside CUDA-graph capture."""
    st = _states.get(device)
    if st is None:
        cnt = torch.zeros(WORKSPACE_ROWS, dtype=torch.int32, device=device)
        cnt[ATT_HL + 2] = POISON_ONE
        st = State(
            torch.zeros(WORKSPACE_ROWS * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(WORKSPACE_ROWS, dtype=torch.float32, device=device),
            cnt,
            cnt[ATT_HL + 2 : ATT_HL + 3].view(torch.float32).reshape(()),
            torch.ones(1, dtype=torch.float32, device=device),
            torch.cuda.get_device_properties(device).multi_processor_count,
            {},
        )
        _states[device] = st
    for theta in thetas:
        if float(theta) not in st.freqs:
            st.freqs[float(theta)] = _inv_freq(float(theta), device)
    return st


def state(device: torch.device) -> Optional[State]:
    return _states.get(device)


def workspace_clean(device: torch.device) -> bool:
    """True if the per-request counters and the split accumulators are zero (the kernel leaves them zero). The cooperative
    grid barriers above MAX_REQUEST_PAIRS alternate epochs and keep the last epoch's count by design, so they are not checked.
    One host sync: eager only."""
    st = _states[device]
    return not bool(st.cnt[:MAX_REQUEST_PAIRS].any()) and not bool(st.acc.any()) and not bool(st.l.any())


_guard = False


def set_guard(on: bool) -> None:
    """SGLANG_MUSE_SPARK_SM90_ATTN_GUARD: multiply every output by the device poison scalar (see the module docstring)."""
    global _guard
    _guard = bool(on)


def fault_counters(device: torch.device) -> Optional[torch.Tensor]:
    """int32 view [events, OR of the site codes]; a non-zero second value is the kernel's sticky fault flag. None before prepare."""
    st = _states.get(device)
    return None if st is None else st.cnt[ATT_HL : ATT_HL + 2]


def reset_faults(device: torch.device) -> None:
    """Re-zero the whole workspace and restore the poison scalar after a (forced) timeout left the counters dirty. Synchronizes;
    tests and the load-time fault test only."""
    st = _states.get(device)
    if st is None:
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    st.acc.zero_()
    st.l.zero_()
    st.cnt.zero_()
    st.cnt[ATT_HL + 2] = POISON_ONE
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def workspace_rows(B: int, L: int, nc: int, kv_heads: int = 2) -> int:
    return B * (kv_heads // 2) * nc * L * Q_HEADS_PER_PAIR


def run(
    qkv: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    batch: int,
    q_len: int,
    window: int,
    rope_theta: float,
    scale: float,
    page_size: int = 1,
    hq: int = 16,
    hkv: int = 2,
    inject: int = 0,
) -> Optional[torch.Tensor]:
    """One launch. Returns BF16 [batch * q_len, hq * 64], or None when the shape needs more workspace than ``prepare`` made
    (the caller then runs the stock path).

    qkv BF16 [batch * q_len, (2 hq + 2 hkv) * 64] contiguous; seq_lens int32 [batch] (cached tokens, the block starts there);
    cache_loc int64 [batch * q_len]; k_cache / v_cache uint8 [rows, hkv * 64] contiguous (FP8 E4M3 bytes); page_table int32
    [batch, max_pages] contiguous. `scale` is softmax scale including the q scale factor (SGLang's ``layer.scaling``): the kernel
    normalizes q and applies the factor in the logits, exactly as FA3 receives it. `inject` = 1 is the debug fault injection (CTA 0 skips
    its arrival at the cooperative barrier: a forced timeout; only plans with a cooperative finalize wait); 0 in serving."""
    st = _states[qkv.device]
    pl = plan(batch, q_len, window, page_table.shape[1], page_size, st.sms, hkv)
    if workspace_rows(batch, q_len, pl.nc, hkv) > WORKSPACE_ROWS:
        return None
    out = torch.empty((batch * q_len, hq * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
    _jit_module().run(
        qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, st.ones, st.ones,
        st.freqs[float(rope_theta)], out, st.acc, st.l, st.cnt,
        batch, q_len, hq, hkv, page_size, window, 1 if rope_theta else 0,
        pl.n_splits, pl.flat, pl.nc, scale * LOG2E, pl.cs, pl.ncl, pl.tma, int(inject),
    )  # fmt: skip
    if _guard:
        out.mul_(st.poison)  # x * 1.0 is exact; NaN after a fault, whatever plan the launch used (the counters are dirty)
    return out
