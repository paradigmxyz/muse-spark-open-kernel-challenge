"""Muse Spark fused decode/verify attention (CUDA JIT, sm_90a / Hopper)."""
from __future__ import annotations
import sys
import threading
import time
from typing import Optional
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
HEAD_DIM = 64
Q_HEADS_PER_PAIR = 16
SUPPORTED_Q_LENS = (1, 8)
MAX_BATCH = 512
MAX_REQUEST_PAIRS = 4096
TILE_KEYS = 64
WORKSPACE_MIN_ROWS = 1 << 15
WS_ROW = 72
LOG2E = 1.4426950408889634
COOP_BIT = 1
PDL_BIT = 16
PLAN_HEADROOM_NUM = 21
PLAN_HEADROOM_DEN = 22
INDEX_LIMIT = 1 << 31
@cache_once
def _module():
    return load_jit(
        "muse_spark_decode_attn",
        cuda_files=["muse_spark/muse_spark_decode_attn.cuh"],
        cuda_wrappers=[("run", "run")],
    )
_HB_T0 = time.monotonic()
_HB_ON = [False]
def _heartbeat() -> None:
    # Periodic full-hook digest to stderr: startup_log's INFO cap drops
    # post-ready logs, stderr survives (crash tracebacks proved it). Daemon
    # thread => visible during the bench window even for graph-baked hooks.
    while True:
        try:
            time.sleep(60.0)
            from importlib import import_module
            parts = [diag()]
            for mod, fn in (
                ("sglang.kernels.ops.gemm.muse_spark_proj_gemm", "muse_proj_diag"),
                ("sglang.kernels.ops.gemm.muse_spark_router", "muse_router_diag"),
                ("sglang.kernels.ops.moe.muse_spark_moe_w4a16", "muse_moe_diag"),
            ):
                try:
                    parts.append(getattr(import_module(mod), fn)())
                except Exception:
                    parts.append(fn.replace("muse_", "").replace("_diag", "") + " ?")
            sys.stderr.write(
                f"[muse-hb t={time.monotonic() - _HB_T0:.0f}s] "
                + " | ".join(parts) + "\n"
            )
            sys.stderr.flush()
        except Exception:
            return
def _start_heartbeat() -> None:
    if not _HB_ON[0]:
        _HB_ON[0] = True
        threading.Thread(target=_heartbeat, daemon=True, name="muse-hb").start()
def ensure_ready() -> None:
    _start_heartbeat()
    if not _is_hopper():
        return
    _module()
    # D-pin: materialize the startup workspace now so the first real launch of
    # any captured shape never grows it. Bound: _launch asks for
    # B*pairs*nc*L*16 rows; full-attn B<=32 L<=8 plans are flat (nc=1, B>=2) or
    # B==1 with nc<=8, i.e. <=4096*pairs <= WORKSPACE_MIN_ROWS for <=16 KV
    # heads per TP. WORKSPACE_MIN_ROWS is also the floor _workspace already
    # takes (n = max(n_rows, WORKSPACE_MIN_ROWS)); anything bigger grows, and
    # _ws_keepalive makes a post-capture grow graph-safe by construction.
    _workspace(WORKSPACE_MIN_ROWS, torch.cuda.current_device())
def _is_hopper() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0)
_sms_cache: dict = {}
_inv_freq_cache: dict = {}
_ws_cache: dict = {}
_ws_keepalive: list = []  # holds every evicted ws tuple: captured graphs bake
# the old buffers' pointers, so replacement must never let them be freed.
def _num_sms(device):
    key = str(device)
    if key not in _sms_cache:
        _sms_cache[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _sms_cache[key]
def _splits(tiles, quota):
    return max(1, min(tiles, quota))
def _copies(n, cap):
    return max(1, min(n, cap))
def _headroom(target):
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN
def _inv_freq(theta, device, n_pairs=HEAD_DIM // 2):
    key = (float(theta), str(device), n_pairs)
    t = _inv_freq_cache.get(key)
    if t is None:
        if theta:
            t = 1.0 / (
                theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs))
            )
        else:
            t = torch.zeros(n_pairs, device=device)
        t = t.float().contiguous()
        _inv_freq_cache[key] = t
    return t
def _workspace(n_rows, device):
    key = str(device)
    ws = _ws_cache.get(key)
    if ws is None or ws[0].numel() < n_rows * WS_ROW:
        n = max(n_rows, WORKSPACE_MIN_ROWS)
        new = (
            torch.zeros(n * WS_ROW, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        if ws is not None:
            _ws_keepalive.append(ws)
        ws = new
        _ws_cache[key] = ws
    return ws
def _plan(B, pairs, L, window, max_pages, P, device):
    sms = _num_sms(device)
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
def _supported(cfg) -> bool:
    P = cfg["page_size"]
    return (
        cfg["head_dim"] == HEAD_DIM
        and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
        and cfg["num_kv_heads"] % 2 == 0
        and cfg["q_len"] in SUPPORTED_Q_LENS
        and cfg["batch"] <= MAX_BATCH
        and P > 0
        and (P & (P - 1)) == 0
        and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= MAX_REQUEST_PAIRS
    )
def _fits(data) -> bool:
    cfg = data["config"]
    out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
    return (
        data["qkv"].numel() < INDEX_LIMIT
        and data["page_table"].numel() < INDEX_LIMIT
        and out_elems < INDEX_LIMIT
    )
def _launch(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    device = qkv.device
    pairs = hkv // 2
    window = cfg["window"]
    page_table = data["page_table"]
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    plan = _plan(B, pairs, L, window, page_table.shape[1], P, device)
    n_splits, flat, cs, ncl, nc = (
        plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
    )
    if flat:
        coop = int(plan.get("coop", int(L == 8 and n_splits * pairs <= 2 * _num_sms(device))))
    else:
        coop = int(
            plan.get(
                "coop",
                0 if (cs > 1 or n_splits < 64)
                else int(n_splits * B * pairs <= 2 * _num_sms(device)),
            )
        )
    tma = int(plan.get("tma", 0)) | (coop << COOP_BIT)
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _workspace(B * pairs * nc * L * Q_HEADS_PER_PAIR, device)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    _module().run(
        qkv,
        data["seq_lens"],
        data["cache_loc"],
        data["k_cache"],
        data["v_cache"],
        page_table,
        data["k_scale"],
        data["v_scale"],
        _inv_freq(cfg["rope_theta"], device),
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        B,
        L,
        hq,
        hkv,
        P,
        window,
        1 if cfg["rope_theta"] else 0,
        n_splits,
        flat,
        nc,
        scale_log2,
        None,
        cs,
        ncl,
        tma,
    )
    # Kernel-side, `out` is raw bytes (B/L/q-heads arrive as scalars); as a TORCH
    # tensor it must be token-major 2D [B*L, hq*d] to match the residual stream and
    # qkv layout the o_proj / fused-boundary consumers expect. A 3D (B, L, ·) return
    # broadcast-corrupts decode (L=1: silent (B,B,H) residual) and hard-fails verify
    # capture (L=8: "size of tensor a (256) must match b (8) at dimension 1").
    return out.view(B * L, -1)
def kernel_fn(data) -> Optional[torch.Tensor]:
    if not _is_hopper():
        return None
    if not _supported(data["config"]) or not _fits(data):
        return None
    return _launch(data)
# Startup digest: fired/fallback counters + first bail reasons, printed once by
# the model hook so a judge log shows whether the kernels actually engaged.
_DIAG = {"fired": 0, "fb": 0, "why": {}, "shapes": {}, "bh": {}, "obs": "", "ksrc": ""}
_UNIT: dict = {}
def _unit_scale(device) -> torch.Tensor:
    t = _UNIT.get(str(device))
    if t is None:
        t = _UNIT[str(device)] = torch.ones((), dtype=torch.float32, device=device)
    return t
def record_outcome(fired: bool, reason: str, B: int, L: int, window: int) -> None:
    d = _DIAG
    if fired:
        d["fired"] += 1
        # Fired-call histogram per batch size: bounded buckets (B<=64 exact,
        # one "hi" bucket above); a pure dict increment, no host syncs.
        b = B if B <= 64 else "hi"
        d["bh"][b] = d["bh"].get(b, 0) + 1
    else:
        d["fb"] += 1
        d["why"][reason] = d["why"].get(reason, 0) + 1
    key = f"B{B}L{L}" + ("S" if window else "F")
    d["shapes"][key] = d["shapes"].get(key, 0) + 1
def note_obs(ksrc: str, obs: str) -> None:
    if not _DIAG["ksrc"]:
        _DIAG["ksrc"] = ksrc
    if not _DIAG["obs"]:
        _DIAG["obs"] = obs
def diag() -> str:
    w = ",".join(f"{k}:{v}" for k, v in sorted(_DIAG["why"].items()))
    s = ",".join(f"{k}:{v}" for k, v in sorted(_DIAG["shapes"].items()))
    h = ",".join(
        f"{k}x{v}"
        for k, v in sorted(_DIAG["bh"].items(), key=lambda kv: (kv[0] == "hi", kv[0]))
    )
    return (
        f"attn fired={_DIAG['fired']} fb={_DIAG['fb']} why[{w}] shp[{s}]"
        f" Bhist[{h}] ksrc={_DIAG['ksrc']} {_DIAG['obs']}"
    )
def diag_total() -> int:
    # Cumulative attention outcomes (fired + fallbacks); the model hook uses this to
    # delay the one-shot digest past the empty first prefill call.
    return _DIAG["fired"] + _DIAG["fb"]
