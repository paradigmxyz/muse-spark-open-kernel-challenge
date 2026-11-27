"""Byte-checked BF16 to E4M3FN scatter into physical NHD cache rows."""

import torch

ACTIVE = False
VARIANT = None
STATUS = {
    "fp8kv_active": False,
    "fp8kv_variant": None,
    "fp8kv_check": "unprepared",
    "fp8kv_calls": 0,
}
_prepared = False
# Row width (heads * head_dim) exercised by prepare(); dispatch is limited to it.
VALIDATED_WIDTH = 128
_device = None
_lut = None

# Keep prepare and the CPU vote usable even if a rank cannot load Triton.
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _store_kernel(
        K,
        V,
        LOC,
        DK,
        DV,
        LUT,
        sk,
        sv,
        slots,
        WIDTH: tl.constexpr,
        BLOCK: tl.constexpr,
        USE_LUT: tl.constexpr,
    ):
        token = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        # Broadcast the row slot so every mask term is a [BLOCK] vector.
        slot = tl.load(LOC + token).to(tl.int64) + tl.zeros([BLOCK], dtype=tl.int64)
        k = tl.load(K + token * sk + col, col < WIDTH, other=0)
        v = tl.load(V + token * sv + col, col < WIDTH, other=0)
        if USE_LUT:
            kb = tl.load(LUT + k.to(tl.uint16, bitcast=True).to(tl.int32))
            vb = tl.load(LUT + v.to(tl.uint16, bitcast=True).to(tl.int32))
        else:
            kb = k.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
            vb = v.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        offset = slot * WIDTH + col
        valid = (slot >= 0) & (slot < slots) & (col < WIDTH)
        tl.store(DK + offset, kb, valid)
        tl.store(DV + offset, vb, valid)

except Exception as exc:  # noqa: BLE001 - any probe failure disables this path
    _kernel_error = f"{type(exc).__name__}: {exc}"
else:
    _kernel_error = None


def _launch(k, v, loc, dk, dv, lut):
    # dk and dv are contiguous [slots, width] byte views.
    width = dk.shape[1]
    _store_kernel[(k.shape[0],)](
        k,
        v,
        loc,
        dk,
        dv,
        dk if lut is None else lut,
        k.stride(0),
        v.stride(0),
        dk.shape[0],
        width,
        triton.next_power_of_2(width),
        lut is not None,
    )


def _cast_matches(patterns, table, lut):
    k = patterns.view(-1, 128)
    v = k.flip((0,))
    expected = table.view_as(k)
    loc = torch.arange(k.shape[0], device=k.device)
    dk = expected.bitwise_not()
    dv = expected.flip((0,)).bitwise_not()
    _launch(k, v, loc, dk, dv, lut)
    return torch.equal(dk, expected) and torch.equal(dv, expected.flip((0,)))


def _scatter_matches(device, lut):
    # Different outer strides and nonzero storage offsets exercise fused-QKV views.
    k = (
        torch.arange(5 * 144, device=device)
        .reshape(5, 144)
        .sub(300)
        .bfloat16()[:, 3:131]
    )
    v = (
        torch.arange(5 * 160, device=device)
        .reshape(5, 160)
        .sub(413)
        .bfloat16()[:, 9:137]
    )
    for slots, start in [([6, 2, 7, 1, 4], 0), ([6, 0, 7, 0, 4], 1)]:
        loc = torch.tensor(slots, dtype=torch.int32, device=device)
        dk = torch.full((9, 128), 0x55, dtype=torch.uint8, device=device)
        dv = torch.full_like(dk, 0xAA)
        ref_k, ref_v = dk.clone(), dv.clone()
        ref_k[loc] = k.to(torch.float8_e4m3fn).view(torch.uint8)
        ref_v[loc] = v.to(torch.float8_e4m3fn).view(torch.uint8)
        _launch(k, v, loc, dk, dv, lut)
        if not (
            torch.equal(dk[start:], ref_k[start:])
            and torch.equal(dv[start:], ref_v[start:])
        ):
            return False
    return True


def _check_device(device):
    if _kernel_error is not None:
        raise RuntimeError(_kernel_error)
    patterns = (
        torch.arange(65536, device=device, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    table = patterns.to(torch.float8_e4m3fn).view(torch.uint8)
    lut = None
    if not _cast_matches(patterns, table, lut):
        lut = table
        if not _cast_matches(patterns, table, lut):
            raise RuntimeError("LUT cast byte mismatch")
    if not _scatter_matches(patterns.device, lut):
        raise RuntimeError("scatter byte mismatch")
    return patterns.device, lut


def prepare(device) -> bool:
    """Probe once at load time. All TP ranks vote, including locally failed ranks."""
    global ACTIVE, VARIANT, _device, _lut, _prepared
    if _prepared:
        return ACTIVE
    candidate = None
    try:
        if torch.device(device).type != "cuda":
            raise ValueError("expected a CUDA device")
        candidate = _check_device(device)
        reason = "ok"
    except Exception as exc:  # noqa: BLE001 - any probe failure disables this path
        reason = f"local check: {type(exc).__name__}: {exc}"

    try:
        from sglang.srt.distributed import get_tp_group

        vote = torch.tensor(
            [int(candidate is not None)], dtype=torch.int32, device="cpu"
        )
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group
        )
        if vote.item() and candidate is not None:
            _device, _lut = candidate
            VARIANT = "native" if _lut is None else "lut"
            ACTIVE = True
        elif candidate is not None:
            reason = "TP peer failed check"
    except Exception as exc:  # noqa: BLE001 - any probe failure disables this path
        reason = f"TP vote: {type(exc).__name__}: {exc}"
    STATUS.update(fp8kv_active=ACTIVE, fp8kv_variant=VARIANT, fp8kv_check=reason)
    _prepared = True
    return ACTIVE


def try_store(pool, layer_idx, loc, cache_k, cache_v) -> bool:
    if not ACTIVE:
        return False
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    if (
        pool.dtype != torch.float8_e4m3fn
        or pool.store_dtype != torch.uint8
        or pool.use_hnd
        or pool.kv_cache_layout != "nhd"
        or type(pool)._store_kv_layer is not MHATokenToKVPool._store_kv_layer
        or not (0 <= layer_idx < len(pool.k_buffer) and layer_idx < len(pool.v_buffer))
        or cache_k.dtype != torch.bfloat16
        or cache_v.dtype != torch.bfloat16
        or not cache_k.is_cuda
        or not (cache_k.device == cache_v.device == loc.device == _device)
        or cache_k.ndim != 3
        or cache_k.shape != cache_v.shape
        or loc.ndim != 1
        or not loc.is_contiguous()
        or loc.dtype not in (torch.int32, torch.int64)
        or not loc.numel()
        or cache_k.shape[0] != loc.numel()
        or cache_k.is_neg()
        or cache_v.is_neg()
        or loc.is_neg()
    ):
        return False
    _, heads, dim = cache_k.shape
    width = heads * dim
    if not (
        width == VALIDATED_WIDTH
        and cache_k.stride()[1:] == cache_v.stride()[1:] == (dim, 1)
    ):
        return False
    dk, dv = pool.k_buffer[layer_idx], pool.v_buffer[layer_idx]
    if (
        dk.ndim != 3
        or dk.shape != dv.shape
        or dk.shape[1:] != (heads, dim)
        # Post-capture KV sizing can shrink pool.size below the reserved rows.
        or dk.shape[0] < pool.size + pool.page_size
        or not (
            dk.device == dv.device == _device and dk.dtype == dv.dtype == torch.uint8
        )
        or not (dk.is_contiguous() and dv.is_contiguous())
        or dk.is_neg()
        or dv.is_neg()
    ):
        return False
    try:
        _launch(cache_k, cache_v, loc, dk.view(-1, width), dv.view(-1, width), _lut)
    except Exception:  # noqa: BLE001 - optional launch must fail closed
        # A launch-time failure (e.g. an unsupported specialization) falls back
        # to the original writer. Never synchronize a stream to check completion.
        return False
    STATUS["fp8kv_calls"] += 1
    return True
