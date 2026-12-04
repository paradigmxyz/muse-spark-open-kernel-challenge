"""Own-layout NVFP4 MoE experts for Muse Spark (Marlin backend, EP): the kernel round's m44 kernels in serving.

OFF by default; MUSE_FAST_OWNMOE=1 turns it on (A/B against the baseline with a serve check).

At load, right after SGLang's Marlin repack, each expert layer's Marlin buffers are converted IN PLACE (same bytes,
lossless, one expert at a time through a 16 MB scratch) to our layout: weights = fp4h words, scales = raw E4M3 in
the fp4x 'sx' order (converted bytes were checked bit-identical on GPU to m44's own repack from the raw checkpoint
tensors, and the conversion round-trips exactly; kernel-round DIAG check m54). Every token count then runs on our
kernels, never on Marlin:
  * <= 32 tokens (decode, verify c1/c4): fp4h (m44 picks), 8-token blocks
  * 33 .. DG_MIN-1 tokens (verify c16/c32, short prefill): fp4v (m44 picks, 32-token blocks)
  * >= DG_MIN tokens (prefill chunks, no CUDA graph): per-expert exact BF16 dequant (code * E4M3 scale) + FP32-out
    GEMMs, global scales in FP32.
m54 (us, ours vs Marlin, same routing): T1 69/81, T8 97/112, T32 177/210, T128 209/290, T256 322/475,
T512 394/686, T2048 1541/1799, T16384 10440 (dequant path; fp4v 12210) / 13500.
Self-check at load per layer: stock Marlin on fixed synthetic routings (T = 8, 64, 256 and a DG_MIN-sized one) BEFORE
conversion, ours after, local routes only, rel L2 < 1e-2 and finite; on failure the layer is converted back
(bit-exact) and stays on Marlin. A runtime exception outside capture converts the layer back as well.
Activations go through the MMAs as FP16 (BF16 -> FP16 exact in range), FP32 accumulation; SiLU*up in FP16 (fp4h/fp4v)
or FP32 (dequant path), i.e. at least stock's BF16 precision.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("MUSE_FAST_OWNMOE", "1") == "1"
DG_MIN = 12288
TOL = 1e-2
_exts = {}
_failed = {"compile": False}


def _get_exts():
    if _exts or _failed["compile"]:
        return _exts if _exts else None
    from torch.utils.cpp_extension import load_inline

    from sglang.srt.layers.muse_fast import ownmoe_src as S

    try:
        for key, cu, cpp, fns in (("A", S.FP4H_CUDA, S.FP4H_CPP, ["fp4h_moe"]), ("B", S.FP4V_CUDA, S.FP4V_CPP, ["fp4v_moe"]),
                                  ("C", S.CONV_CUDA, S.CONV_CPP, ["own_convert", "own_dequant"])):
            _exts[key] = load_inline(name="muse_own_v1_" + key, cpp_sources=cpp, cuda_sources=cu, functions=fns,
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    except Exception as ex:  # noqa: BLE001
        logger.warning("muse own moe: compile failed, staying on Marlin: %s", ex)
        _exts.clear()
        _failed["compile"] = True
        return None
    return _exts


def _fp4h_pick(t):
    # (W, UN, GY) for GEMM1 and GEMM2, NT = 1, FP16, no prefetch; m44's tuned picks (bs 1 / 8 / 16-32)
    if t <= 4:
        return (4, 4, 4, 4, 4, 4)
    if t <= 8:
        return (4, 4, 16, 4, 4, 16)
    return (2, 8, 16, 2, 8, 16)


def _fp4v_pick(t):
    return (32, 4, 2, 3, 1 if t <= 128 else 2)  # (BN, W, CK, ST, GY divisor), m44 picks at 128 / 256


def _dims(layer):
    w13, w2 = layer.w13_weight, layer.w2_weight
    e, ks1, n1x2 = w13.shape
    _, ks2, n2x2 = w2.shape
    return e, n1x2 // 2, ks1 * 16, n2x2 // 2, ks2 * 16  # E, N1 (= 2I), K1 (= H), N2 (= H), K2 (= I)


def _shape_ok(layer):
    try:
        e, n1, k1, n2, k2 = _dims(layer)
        s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
        return (layer.w13_weight.dtype == torch.int32 and layer.w2_weight.dtype == torch.int32
                and layer.w13_weight.is_contiguous() and layer.w2_weight.is_contiguous()
                and s13.is_contiguous() and s2.is_contiguous() and s13.element_size() == 1 and s2.element_size() == 1
                and s13.numel() == e * n1 * k1 // 16 and s2.numel() == e * n2 * k2 // 16
                and n1 == 2 * k2 and k1 == n2 and k1 % 256 == 0 and k2 % 256 == 0 and n1 % 64 == 0
                and layer.w13_weight_scale_2.numel() == e and layer.w2_weight_scale_2.numel() == e
                and layer.w13_weight.is_cuda and getattr(layer, "use_marlin", False)
                and layer.num_local_experts == e and layer.top_k == 8)
    except Exception:  # noqa: BLE001
        return False


def _convert(layer, direction):
    x = _get_exts()["C"]
    e, n1, k1, n2, k2 = _dims(layer)
    dev = layer.w13_weight.device
    sw = torch.empty(n1 * k1 // 8, dtype=torch.int32, device=dev)
    ss = torch.empty(n1 * k1 // 16, dtype=torch.uint8, device=dev)
    r = [x.own_convert(layer.w13_weight.data.view(e, -1), layer.w13_weight_scale.data.view(torch.uint8).view(e, -1),
                       sw, ss, n1, k1, 1, direction),
         x.own_convert(layer.w2_weight.data.view(e, -1), layer.w2_weight_scale.data.view(torch.uint8).view(e, -1),
                       sw, ss, n2, k2, 0, direction)]
    torch.cuda.synchronize(dev)
    if any(r):
        raise RuntimeError(f"own_convert codes {r}")


def _local_ids(layer, topk_ids):
    emap = layer._expert_map
    ids = topk_ids.to(torch.int64)
    if emap is None:
        return ids.to(torch.int32).contiguous()
    return emap[ids].to(torch.int32).contiguous()


def _outputs(layer, hidden_states, topk_ids):
    """-> (expert outputs [T, topk, H] bf16 (non-local slots unwritten), local ids [T, topk] int32)."""
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    c = layer._muse_own
    ex = _exts
    x = hidden_states.contiguous()
    t = x.shape[0]
    topk = topk_ids.shape[1]
    numel = t * topk
    e_cnt, n1, k1, n2, k2 = c["dims"]
    inter_n = n1 // 2
    lids = _local_ids(layer, topk_ids)
    align_e = layer.global_num_experts if layer._expert_map is not None else e_cnt
    y = torch.empty((numel, n2), dtype=torch.bfloat16, device=x.device)
    if t >= DG_MIN and not torch.cuda.is_current_stream_capturing():
        _dequant_path(layer, c, x, lids, y, topk)
        return y.view(t, topk, n2), lids
    x16 = x.to(torch.float16)
    inter = torch.empty((numel, inter_n), dtype=torch.float16, device=x.device)
    if t <= 32:
        w1, u1, g1, w2, u2, g2 = _fp4h_pick(t)
        sorted_ids, eids, npad = moe_align_block_size(lids, 8, align_e)
        a = ex["A"].fp4h_moe(layer.w13_weight, layer.w13_weight_scale, c["gs13"], x16, topk, c["z16"], sorted_ids, eids,
                             npad, numel, inter, inter_n, n1 // 16, 0, w1, u1, g1, 1, 1, 0)
        b = ex["A"].fp4h_moe(layer.w2_weight, layer.w2_weight_scale, c["gs2"], inter, 1, c["z16"], sorted_ids, eids,
                             npad, numel, y, n2, n2 // 16, 1, w2, u2, g2, 1, 1, 0)
    else:
        bn, wn, ck, st, gyf = _fp4v_pick(t)
        sorted_ids, eids, npad = moe_align_block_size(lids, bn, align_e)
        maxb = (numel + e_cnt * (bn - 1) + bn - 1) // bn
        gy = max(1, maxb // gyf)
        a = ex["B"].fp4v_moe(layer.w13_weight, layer.w13_weight_scale, c["gs13"], x16, topk, sorted_ids, eids, npad,
                             numel, inter, inter_n, n1 // 16, 0, bn, wn, ck, st, gy)
        b = ex["B"].fp4v_moe(layer.w2_weight, layer.w2_weight_scale, c["gs2"], inter, 1, sorted_ids, eids, npad,
                             numel, y, n2, n2 // 16, 1, bn, wn, ck, st, gy)
    if a or b:
        raise RuntimeError(f"own moe launch codes {a} {b}")
    return y.view(t, topk, n2), lids


def _dequant_path(layer, c, x, lids, y, topk):
    e_cnt, n1, k1, n2, k2 = c["dims"]
    inter_n = n1 // 2
    dq = _exts["C"].own_dequant
    flat = lids.view(-1)
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat[flat >= 0].long(), minlength=e_cnt).tolist()
    pos = flat.numel() - sum(counts)
    w13b = torch.empty((n1, k1), dtype=torch.bfloat16, device=x.device)
    w2b = torch.empty((n2, k2), dtype=torch.bfloat16, device=x.device)
    for e in range(e_cnt):
        cnt = counts[e]
        if cnt == 0:
            continue
        if dq(layer.w13_weight, layer.w13_weight_scale, e, w13b, 1) or dq(layer.w2_weight, layer.w2_weight_scale, e, w2b, 0):
            raise RuntimeError("own_dequant failed")
        for p0 in range(0, cnt, 4096):
            rows = order[pos + p0: pos + min(cnt, p0 + 4096)]
            h = torch.mm(x[rows // topk], w13b.t(), out_dtype=torch.float32) * c["gs13f"][e]
            act = (torch.nn.functional.silu(h[:, :inter_n]) * h[:, inter_n:]).to(torch.bfloat16)
            y[rows] = (torch.mm(act, w2b.t(), out_dtype=torch.float32) * c["gs2f"][e]).to(torch.bfloat16)
        pos += cnt


def _synthetic(layer, t, gen):
    """Deterministic routing: 4 of every token's 8 distinct routes on this rank's experts, 4 elsewhere."""
    e_cnt, n1, k1, n2, k2 = _dims(layer)
    g_e = layer.global_num_experts
    start = layer.local_expert_offset if layer._expert_map is not None else 0
    loc = torch.argsort(torch.rand((t, e_cnt), generator=gen), dim=1)[:, :4] + start
    r = torch.rand((t, g_e), generator=gen)
    if g_e > e_cnt:
        r[:, start:start + e_cnt] = 2.0  # never pick a local expert twice
        other = torch.argsort(r, dim=1)[:, :4]
    else:
        other = torch.argsort(torch.rand((t, e_cnt), generator=gen), dim=1)[:, 4:8] + start
    ids = torch.cat([loc, other], 1).to(torch.int32)
    x = torch.randn((t, k1), generator=gen) * 0.5
    scores = torch.rand((t, 8), generator=gen)
    dev = layer.w13_weight.device
    return x.to(torch.bfloat16).to(dev), (scores / scores.sum(-1, keepdim=True)).to(dev), ids.to(dev)


def convert_layer(layer) -> bool:
    """Called once per expert layer right after SGLang's Marlin repack. Returns True if the layer now runs on our
    kernels (weights converted in place), False if it stays on Marlin (weights untouched / restored bit-exactly)."""
    layer._muse_own = None
    if not ENABLED or not _shape_ok(layer):
        return False
    if _get_exts() is None:
        return False
    gen = torch.Generator().manual_seed(4242 + int(getattr(layer, "local_expert_offset", 0)))
    sizes = (8, 64, 256, DG_MIN)
    try:
        cases, refs = [], []
        for t in sizes:
            x, sc, ids = _synthetic(layer, t, gen)
            out, lids = layer._marlin_expert_outputs(x, sc, ids)
            m = (lids >= 0).reshape(t, -1, 1)
            refs.append(torch.where(m, out.float(), 0.0))
            cases.append((x, ids, m))
        e_cnt, n1, k1, n2, k2 = _dims(layer)
        dev = layer.w13_weight.device
        c = {"dims": (e_cnt, n1, k1, n2, k2),
             "gs13": (layer.w13_weight_scale_2.float().reshape(-1) * 2.0 ** -119).contiguous(),
             "gs2": (layer.w2_weight_scale_2.float().reshape(-1) * 2.0 ** -119).contiguous(),
             "z16": torch.zeros(max(k1, k2), dtype=torch.float16, device=dev)}
        c["gs13f"], c["gs2f"] = c["gs13"].tolist(), c["gs2"].tolist()
    except Exception as ex:  # noqa: BLE001  (nothing converted yet)
        logger.warning("muse own moe: setup failed (%s); layer stays on Marlin", ex)
        torch.cuda.empty_cache()
        return False
    # A failure inside the conversion itself (launch error mid-way) leaves a mixed layout: fail loudly, never serve it.
    _convert(layer, 0)
    layer._muse_own = c
    worst, ok = 0.0, True
    try:
        for (x, ids, m), ref in zip(cases, refs):
            out, _ = _outputs(layer, x, ids)
            o = torch.where(m, out.float(), 0.0)
            err = float((o - ref).norm() / ref.norm().clamp(min=1e-30))
            worst = max(worst, err)
            ok = ok and bool(torch.isfinite(o).all()) and err < TOL
    except Exception as ex:  # noqa: BLE001
        logger.warning("muse own moe: self-check raised %s", ex)
        ok = False
    del cases, refs
    torch.cuda.empty_cache()  # the synthetic Marlin/own runs must not shrink the KV pool SGLang sizes after load
    if not ok:
        layer._muse_own = None
        _convert(layer, 1)
        logger.warning("muse own moe: self-check failed (worst rel err %.2e); layer restored to Marlin", worst)
        return False
    logger.info("muse own moe: layer converted, self-check worst rel err %.2e", worst)
    return True


def expert_outputs(layer, hidden_states, topk_ids):
    """Forward for a converted layer. On an exception outside capture the layer is restored to Marlin and None is
    returned (caller then runs Marlin)."""
    try:
        return _outputs(layer, hidden_states, topk_ids)
    except Exception as ex:  # noqa: BLE001
        if torch.cuda.is_current_stream_capturing():
            raise
        logger.warning("muse own moe: runtime failure (%s); restoring Marlin for this layer", ex)
        layer._muse_own = None
        _convert(layer, 1)
        return None
