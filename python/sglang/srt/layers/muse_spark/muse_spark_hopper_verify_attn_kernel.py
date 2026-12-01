"""Fused gated attention for Muse Spark Open's DFLASH target-verify blocks on Hopper (SM90) over SGLang's paged
FP8 KV cache: QK RMSNorm (+ RoPE), the FP8 store of the block's new keys / values, attention and the output
RMSNorm * sigmoid(gate) in one CUDA launch per layer call.

PORTED CODE. The CUDA kernel (verify_attn.cu) is alygg77/okc-muse-spark-kernels kernels/muse_attention_decode.py
@ eb617264ed2144768b5e0676b57eaa721f49ed32, itself vjeux/okc-2026 @ f35a41e.
Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
Copyright 2026 alygg77, submitted under the Apache License 2.0 with this notice retained.
The NOTICE of alygg77/okc-muse-spark-kernels is reproduced in verify_attn.cu.

MODIFIED by kenryu42 (Nov 2026): queries and new keys are rounded to BF16 where SGLang's FusedQKNorm rounds them (the
cache bytes match stock's); the normalised output is rounded to BF16 (FA3's output grid) before the gate; sliding
layers read SGLang's fp32 cos_sin_cache; every launch choice is planned from max_context_len, so an eager call and a
CUDA-graph replay launch the same instance; comments, dead preprocessor branches and unreachable functions removed
(identical SASS); the L = 1 and the thread-block-cluster / PDL launch paths, which this module never takes, removed;
the softmax is FA3's (hopper/softmax.h): the running row max is updated on every key tile, P is
exp2(s * c - (m * c - 8)) rounded to e4m3 (FA3's Max_offset for an FP8 P), the denominator is the fp32 sum of the
unrounded P per row (not a ones column of V in the FP8 tensor-core accumulator; the PV wgmma is n64), the output is
O * (1 / l * v_scale), and the scale is FA3's float(float(scale) * log2(e)).
"""

import torch

AG_FLAGS = [
    "-O3",
    "-gencode=arch=compute_90a,code=sm_90a",
    "--expt-relaxed-constexpr",
    "-Xcompiler",
    "-fvisibility=hidden",
]
AG_HEAD_DIM = 64
AG_QPP = 16
AG_TILE = 64
AG_MAX_B = 512
AG_WS_MIN = 1 << 15
AG_COOP_BIT = 1
AG_HR_NUM = 21
AG_HR_DEN = 22
_AG = {"mod": None}
_AG_WS = {}
_AG_SMS = {}
_AG_NOROPE = {}


def hopper_verify_attn_module():
    if _AG["mod"] is None:
        from sglang.kernels.jit.utils import KERNEL_PATH
        from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

        src = KERNEL_PATH / "csrc" / "muse_spark_hopper"
        _AG["mod"] = load_extension_with_recovery(
            name="muse_spark_hopper_verify_attn",
            sources=[str(src / "verify_attn.cu"), str(src / "verify_attn.cpp")],
            extra_cuda_cflags=AG_FLAGS,
        )
    return _AG["mod"]


def _ag_sms(device):
    key = str(device)
    if key not in _AG_SMS:
        _AG_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _AG_SMS[key]


def _ag_capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001 (no CUDA: never capturing)
        return False


def _ag_workspace(n_rows, device):
    key = str(device)
    ws = _AG_WS.get(key)
    if ws is None or ws[0].numel() < n_rows * AG_HEAD_DIM:
        if ws is not None and _ag_capturing():
            raise RuntimeError(
                f"Muse Spark Hopper verify attention: workspace growth to {n_rows} rows inside CUDA-graph capture"
            )
        n = max(n_rows, AG_WS_MIN)
        ws = (
            torch.zeros(n * AG_HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        _AG_WS[key] = ws
    return ws


def _ag_norope(device):
    key = str(device)
    if key not in _AG_NOROPE:
        _AG_NOROPE[key] = torch.zeros(64, dtype=torch.float32, device=device)
    return _AG_NOROPE[key]


def _ag_splits(tiles, quota):
    return max(1, min(tiles, quota))


def _ag_copies(n, cap):
    return max(1, min(n, cap))


def _ag_headroom(target):
    return (target * AG_HR_NUM) // AG_HR_DEN


def hopper_verify_attn_plan(B, pairs, window, plan_pages, P, sms):
    target = 2 * sms
    if not window and 1 < B <= AG_MAX_B:
        return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
    keys_max = min(window + 7, plan_pages * P) if window else plan_pages * P
    tiles = max(1, (keys_max + AG_TILE - 1) // AG_TILE)
    reqs = B * pairs
    if not window:
        n = _ag_splits(tiles, _ag_headroom(target) // reqs)
        return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_ag_copies(n, 8))
    n = _ag_splits(tiles, (sms if 16 <= reqs < 24 else target) // reqs)
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)


def hopper_verify_attn_run(
    qkv,
    seq_lens,
    cache_loc,
    k_cache,
    v_cache,
    k_scale,
    v_scale,
    page_table,
    plan_pages,
    batch,
    L,
    hq,
    hkv,
    page,
    window,
    cos_sin,
    scale_log2,
):
    pairs = hkv // 2
    assert (
        hq == 8 * hkv
        and hkv % 2 == 0
        and L == 8
        and 1 <= batch <= AG_MAX_B
        and batch * pairs <= 4096
    )
    assert page > 0 and page & (page - 1) == 0 and plan_pages >= page_table.shape[1]
    assert (
        qkv.dtype == torch.bfloat16
        and qkv.is_contiguous()
        and qkv.shape[0] == batch * L
    )
    assert (
        seq_lens.dtype == torch.int32
        and cache_loc.dtype == torch.int64
        and page_table.dtype == torch.int32
    )
    assert k_scale.dtype == torch.float32 and v_scale.dtype == torch.float32
    dev = qkv.device
    sms = _ag_sms(dev)
    plan = hopper_verify_attn_plan(batch, pairs, window, plan_pages, page, sms)
    n_splits, flat, cs, ncl, nc = (
        plan["n_splits"],
        plan["flat"],
        plan["cs"],
        plan["ncl"],
        plan["nc"],
    )
    if flat:
        coop = int(plan.get("coop", int(L == 8 and n_splits * pairs <= 2 * sms)))
    else:
        coop = int(
            plan.get(
                "coop",
                0
                if (cs > 1 or n_splits < 64)
                else int(n_splits * batch * pairs <= 2 * sms),
            )
        )
    tma = coop << AG_COOP_BIT
    if flat or cs <= 1:
        cs, ncl = 0, 1
    ws_acc, ws_l, ws_cnt = _ag_workspace(batch * pairs * nc * L * AG_QPP, dev)
    rope = cos_sin is not None
    if rope:
        assert (
            cos_sin.dtype == torch.float32
            and cos_sin.is_contiguous()
            and cos_sin.shape[-1] == 64
        )
    out = torch.empty((batch * L, hq * AG_HEAD_DIM), dtype=torch.bfloat16, device=dev)
    hopper_verify_attn_module().run(
        qkv,
        seq_lens,
        cache_loc,
        k_cache,
        v_cache,
        page_table,
        k_scale.reshape(1),
        v_scale.reshape(1),
        cos_sin if rope else _ag_norope(dev),
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        batch,
        L,
        hq,
        hkv,
        page,
        window,
        1 if rope else 0,
        n_splits,
        flat,
        nc,
        scale_log2,
        None,
        cs,
        ncl,
        tma,
        int(plan_pages),
    )
    return out
