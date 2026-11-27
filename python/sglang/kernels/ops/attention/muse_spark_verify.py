# Derived from muse_attention_decode.py (https://github.com/vjeux/okc-2026 @ f35a41ee1c13e316dabbf772830d47b23b453393,
# author: vjeux), licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modified: verify blocks only, integration with SGLang. Redistributed under the same license.
"""Muse Spark verify-block attention as one Hopper kernel.

One launch does the work of the stock path's QK norm, RoPE, FP8 KV store write, attention, output norm and gate: a full softmax over
every key of the FP8 KV cache, with E4M3 queries multiplied through wgmma in tiles of 64 keys. Fusing them is the point: nothing is
copied between stages, and the block is a single launch in the CUDA graph.

Grid. A launch is n_splits CTAs per (request, KV pair), each taking a share of that pair's keys, or, flat, per KV pair with equal
shares of all requests' keys (several requests with no sliding window). Results reduce into a workspace of fp32 accumulators, and
the last CTA to finish normalizes the rows; the cooperative finalize has every CTA normalize a slice instead, which needs every CTA
resident at once, so launch() switches it off when the grid is too big for that.

Variants are the same code at compile time (MODE in kernel.cuh): one tile per CTA when the shares are that small, and a specialized
key walk for one request filling the page table. Which one runs follows from the shape; see launch() and _plan.

Q and K round as stock's FusedQKNorm does (bf16 after the norm and after rope) before FP8, so the K-cache bytes match
stock's; queries are FP8 as in stock's FA3, so a block is about 8% off an FP32 reference. Only the shapes in _supported run here, and only on Hopper.
The caller, srt/layers/muse_spark_verify_attn.py, stays on the stock path for everything else.
"""
import torch

HEAD_DIM = 64            # head_dim of the supported layout

Q_HEADS_PER_PAIR = 16    # query heads per KV-head pair (the kernel's unit of work)

Q_LEN = 8  # the verify block

MAX_BATCH = 512
MAX_FLAT_BATCH = 64  # = kernel MAXSEG; a flat CTA touches at most B requests, so B <= 64 cannot drop keys

MAX_REQUEST_PAIRS = 4096  # batch * (num_kv_heads // 2)

TILE_KEYS = 64            # keys per pipeline tile

INDEX_LIMIT = 1 << 31     # 32-bit indexing bound checked by unsupported_reason

WORKSPACE_MAX_ROWS = MAX_REQUEST_PAIRS * Q_LEN * Q_HEADS_PER_PAIR  # 524,288 rows (132 MiB)

LOG2E = 1.4426950408889634  # log2(e), to full double precision

COOP_BIT = 1   # bit 1: cooperative finalize

PLAN_HEADROOM_NUM = 21

PLAN_HEADROOM_DEN = 22


def _cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


_TUNED = {
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
}


def rope_inv_freq(theta, device, n_pairs=HEAD_DIM // 2):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair."""

    def make():
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
        else:
            t = torch.zeros(n_pairs, device=device)
        return t.float().contiguous()

    return _cached(_INV_FREQ, (float(theta), str(device), n_pairs), make)


def reserve_workspace(n_rows, device):
    """Persistent max-shape FP32/INT32 accumulators (allocated once in prepare; never reallocated/freed)."""
    key = str(device)
    ws = _WS.get(key)
    if ws is None:
        if n_rows > WORKSPACE_MAX_ROWS:
            raise ValueError(f"Workspace request {n_rows} exceeds WORKSPACE_MAX_ROWS {WORKSPACE_MAX_ROWS}")
        n = WORKSPACE_MAX_ROWS
        ws = (torch.zeros(n * HEAD_DIM, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.float32, device=device),
              torch.zeros(n, dtype=torch.int32, device=device))
        _WS[key] = ws
    elif ws[0].numel() < n_rows * HEAD_DIM:
        raise ValueError(f"Workspace request {n_rows} exceeds allocated rows {ws[0].numel() // HEAD_DIM}")
    return ws


def _num_sms(device):
    return _cached(_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def _splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _headroom(target):
    """The per-request grids run slightly below the CTA target."""
    return (target * PLAN_HEADROOM_NUM) // PLAN_HEADROOM_DEN


def _plan(B, pairs, window, max_pages, P, device):
    """Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all requests; nc workspace copies."""
    sms = _num_sms(device)
    target = 2 * sms
    if not window and 1 < B <= MAX_FLAT_BATCH:  # flat keeps at most MAXSEG=64 requests per CTA in the kernel
        # Full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair.
        return dict(n_splits=max(1, target // pairs), flat=1, nc=1)
    keys_max = min(window + Q_LEN - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + TILE_KEYS - 1) // TILE_KEYS)
    reqs = B * pairs
    if not window:
        # One long request: plain split-KV over 2 CTAs per SM.
        n = _splits(tiles, _headroom(target) // reqs)
        return dict(n_splits=n, flat=0, nc=_copies(n, 8))
    # Sliding window: split-KV and the cooperative finalize, with about one CTA per SM at 16 to 23 requests.
    n = _splits(tiles, (sms if 16 <= reqs < 24 else target) // reqs)
    return dict(n_splits=n, flat=0, nc=1, coop=1)


def _launch_plan(B, pairs, window, max_pages, P, device):
    """(n_splits, flat, nc, coop) for a shape."""
    plan = dict(_plan(B, pairs, window, max_pages, P, device), **_TUNED.get((B, Q_LEN, bool(window), pairs), {}))
    n_splits, flat = plan["n_splits"], plan["flat"]
    sms = _num_sms(device)
    if "coop" in plan:
        coop = plan["coop"]
    elif flat:
        coop = int(n_splits * pairs <= 2 * sms)
    else:
        coop = 0 if n_splits < 64 else int(n_splits * B * pairs <= 2 * sms)
    return n_splits, flat, plan["nc"], coop


def _supported(cfg):
    P = cfg["page_size"]
    hkv = cfg["num_kv_heads"]
    return (cfg["head_dim"] == HEAD_DIM and cfg["num_q_heads"] == 8 * hkv
            and hkv >= 2 and (hkv & (hkv - 1)) == 0
            and cfg["q_len"] == Q_LEN and 0 < cfg["batch"] <= MAX_BATCH
            and P > 0 and (P & (P - 1)) == 0
            and cfg["batch"] * (hkv // 2) <= MAX_REQUEST_PAIRS)


def _pointer_stride_issue(data, out=None, inv_freq=None, ws=None, dbg=None):
    """Host-side audit of every pointer and stride D1 receives (pure CPU metadata, graph-safe).
    Returns None if every pointer/stride satisfies Hopper 16B/8B/4B alignment, else a diagnostic string."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = data["qkv"]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    page_table, seq_lens, cache_loc = data["page_table"], data["seq_lens"], data["cache_loc"]
    k_scale, v_scale = data["k_scale"], data["v_scale"]

    # 1. qkv: bf16, 16B base ptr, ld_qkv == (2*hq + 2*hkv)*d (% 8 bf16 == 16B), exact contiguous strides
    exp_ld = (2 * hq + 2 * hkv) * d
    if qkv.dtype != torch.bfloat16 or (qkv.data_ptr() & 15) != 0:
        return f"qkv ptr={qkv.data_ptr():#x} (mod16={qkv.data_ptr() & 15}) or dtype={qkv.dtype}"
    if qkv.ndim not in (2, 3) or qkv.shape[-1] != exp_ld or (exp_ld & 7) != 0 or qkv.stride(-1) != 1:
        return f"qkv shape={tuple(qkv.shape)} stride={qkv.stride()} exp_ld={exp_ld}"
    if qkv.ndim == 3:
        if qkv.shape[0] != B or qkv.shape[1] != L:
            return f"qkv 3D shape={tuple(qkv.shape)} != ({B},{L},{exp_ld})"
        if (L > 1 and qkv.stride(1) != exp_ld) or (B > 1 and qkv.stride(0) != L * exp_ld):
            return f"qkv 3D stride={qkv.stride()} != ({L * exp_ld},{exp_ld},1)"
    elif qkv.shape[0] != B * L or (B * L > 1 and qkv.stride(0) != exp_ld):
        return f"qkv 2D shape={tuple(qkv.shape)} stride={qkv.stride()}"

    # 2. k_cache & v_cache: 1B FP8, 16B base ptr, 4D (pages, P, hkv, d), row_bytes = hkv*d (% 16 == 0, pow2)
    row_bytes = hkv * d
    if (row_bytes & 15) != 0 or (row_bytes & (row_bytes - 1)) != 0:
        return f"row_bytes={row_bytes} not power-of-2 >= 16B"
    for nm, kc in (("k_cache", k_cache), ("v_cache", v_cache)):
        if kc.element_size() != 1 or (kc.data_ptr() & 15) != 0:
            return f"{nm} ptr={kc.data_ptr():#x} (mod16={kc.data_ptr() & 15}) elem_B={kc.element_size()}"
        if kc.ndim != 4 or kc.shape[1] != P or kc.shape[2] != hkv or kc.shape[3] != d:
            return f"{nm} shape={tuple(kc.shape)} != (*,{P},{hkv},{d})"
        if (kc.stride(3) != 1 or kc.stride(2) != d
                or (P > 1 and kc.stride(1) != row_bytes)
                or (kc.shape[0] > 1 and kc.stride(0) != P * row_bytes)):
            return f"{nm} stride={kc.stride()} != ({P * row_bytes},{row_bytes},{d},1)"

    # 3. page_table: int32, 16B base ptr (cp.async.bulk TMAPG_ON), 2D (B, max_pages), exact strides
    if (page_table.dtype != torch.int32 or (page_table.data_ptr() & 15) != 0
            or page_table.ndim != 2 or page_table.shape[0] != B or page_table.shape[1] < 1):
        return f"page_table ptr={page_table.data_ptr():#x} (mod16={page_table.data_ptr() & 15}) shape={tuple(page_table.shape)}"
    max_pages = page_table.shape[1]
    if page_table.stride(1) != 1 or (B > 1 and page_table.stride(0) != max_pages):
        return f"page_table stride={page_table.stride()} != ({max_pages},1)"

    # 4. cache_loc (int64, 8B ptr, stride 1) & seq_lens (int32, 4B ptr, stride 1) & k_scale/v_scale (fp32, 4B ptr)
    if (cache_loc.dtype != torch.int64 or (cache_loc.data_ptr() & 7) != 0
            or cache_loc.ndim != 1 or cache_loc.numel() < B * L
            or (cache_loc.numel() > 1 and cache_loc.stride(0) != 1)):
        return f"cache_loc ptr={cache_loc.data_ptr():#x} (mod8={cache_loc.data_ptr() & 7}) stride={cache_loc.stride()}"
    if (seq_lens.dtype != torch.int32 or (seq_lens.data_ptr() & 3) != 0
            or seq_lens.ndim != 1 or seq_lens.numel() < B
            or (seq_lens.numel() > 1 and seq_lens.stride(0) != 1)):
        return f"seq_lens ptr={seq_lens.data_ptr():#x} (mod4={seq_lens.data_ptr() & 3}) stride={seq_lens.stride()}"
    for nm, sc in (("k_scale", k_scale), ("v_scale", v_scale)):
        if sc.dtype != torch.float32 or sc.numel() < 1 or (sc.data_ptr() & 3) != 0:
            return f"{nm} ptr={sc.data_ptr():#x} (mod4={sc.data_ptr() & 3}) dtype={sc.dtype}"

    # 5. Internal/output buffers when provided: inv_freq (16B), out (16B + 16B row stride), ws (16B/4B/4B), dbg (8B)
    if inv_freq is not None:
        if (inv_freq.dtype != torch.float32 or (inv_freq.data_ptr() & 15) != 0
                or inv_freq.ndim != 1 or inv_freq.numel() < 32 or inv_freq.stride(0) != 1):
            return f"inv_freq ptr={inv_freq.data_ptr():#x} (mod16={inv_freq.data_ptr() & 15}) stride={inv_freq.stride()}"
    if out is not None:
        out_ld = hq * d
        if (out.dtype != torch.bfloat16 or (out.data_ptr() & 15) != 0 or (out_ld & 7) != 0
                or out.ndim != 3 or out.shape != (B, L, out_ld) or out.stride(2) != 1
                or (L > 1 and out.stride(1) != out_ld) or (B > 1 and out.stride(0) != L * out_ld)):
            return f"out ptr={out.data_ptr():#x} shape={tuple(out.shape)} stride={out.stride()}"
    if ws is not None:
        ws_acc, ws_l, ws_cnt = ws
        if (ws_acc.dtype != torch.float32 or (ws_acc.data_ptr() & 15) != 0
                or ws_acc.ndim != 1 or ws_acc.stride(0) != 1):
            return f"ws_acc ptr={ws_acc.data_ptr():#x} (mod16={ws_acc.data_ptr() & 15})"
        if ws_l.dtype != torch.float32 or (ws_l.data_ptr() & 3) != 0 or ws_l.ndim != 1 or ws_l.stride(0) != 1:
            return f"ws_l ptr={ws_l.data_ptr():#x} (mod4={ws_l.data_ptr() & 3})"
        if (ws_cnt.dtype != torch.int32 or (ws_cnt.data_ptr() & 3) != 0
                or ws_cnt.ndim != 1 or ws_cnt.stride(0) != 1 or ws_cnt.numel() < 65536):
            return f"ws_cnt ptr={ws_cnt.data_ptr():#x} numel={ws_cnt.numel()}"
    if dbg is not None:
        if dbg.dtype != torch.int64 or (dbg.data_ptr() & 7) != 0 or not dbg.is_contiguous():
            return f"dbg ptr={dbg.data_ptr():#x} (mod8={dbg.data_ptr() & 7})"
    return None


_MOD = None

_INV_FREQ, _WS, _NUM_SMS = {}, {}, {}


def supported_gpu():
    """The kernels need wgmma and Hopper's shared memory: every other GPU stays on stock."""
    return torch.cuda.is_available() and tuple(torch.cuda.get_device_capability()) == (9, 0)


def load_module():
    """Build the kernel, or load it from the JIT cache. Once per process."""
    global _MOD
    if _MOD is None:
        _MOD = _build()
    return _MOD


def check_error():
    """The last CUDA error, after a sync."""
    return int(_MOD["check_error"]())


def _stage_flags():
    return ["-DBASE_ST1F=5", "-DBASE_ST8F=4"]


def _build():
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "muse_spark_verify_attention",
        cuda_files=["attention/muse_spark_verify_attention/entry.cuh"],
        cuda_wrappers=[
            ("run", "sglang::muse_spark_verify_attention_dispatch"),
            ("check_error", "sglang::muse_spark_verify_attention_check_error"),
        ],
        extra_cuda_cflags=_stage_flags(),
    )


def muse_spark_verify_attention(data):
    """Launch one verify block: _plan sizes the grid, and the cooperative finalize follows its rule."""
    cfg = data["config"]
    B, L, P, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv, page_table = data["qkv"], data["page_table"]
    device = qkv.device
    pairs = hkv // 2
    n_splits, flat, nc, coop = _launch_plan(B, pairs, window, page_table.shape[1], P, device)
    out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
    ws_acc, ws_l, ws_cnt = reserve_workspace(B * pairs * nc * L * Q_HEADS_PER_PAIR, device)
    inv_f = rope_inv_freq(cfg["rope_theta"], device)
    _MOD["run"](
        qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
        data["k_scale"], data["v_scale"], inv_f, out, ws_acc, ws_l, ws_cnt, B, hq, hkv, P, page_table.shape[1], window,
        1 if cfg["rope_theta"] else 0, n_splits, flat, nc, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E,
        coop, qkv.shape[-1], int(data["k_cache"].numel() < 2**32 and data["v_cache"].numel() < 2**32),
        torch.cuda.current_stream().cuda_stream,
    )
    return out


def unsupported_reason(data):
    cfg = data["config"]
    if not _supported(cfg):
        return f"shape {cfg}"
    qkv = data["qkv"]
    why = _pointer_stride_issue(data, inv_freq=rope_inv_freq(cfg["rope_theta"], qkv.device), ws=_WS.get(str(qkv.device)))
    if why:
        return why
    if qkv.numel() >= INDEX_LIMIT or data["page_table"].numel() >= INDEX_LIMIT:
        return "index limit"
    return None
