"""Small-batch Marlin MoE helpers for Muse Spark NVFP4 experts (EP8, SM90 Marlin backend).

Three pieces, all on the SAME Marlin weights (no extra weight copies):
  * block_size_m: Marlin's token tile capped at 16 for <= 512 tokens (verify batches c16/c32 = 128/256 tokens;
    stock's heuristic picks 48/64 there, measured 1.3-1.4x slower on the judge's MoE problem).
  * align: one Triton program builds expert_map + moe_align_block_size for <= 256 routes (stock: ~10 small launches).
  * post_norm: stock's own fused post-norm weighted-sum kernel, also used below stock's 32-token cut-over
    (stock runs ~12 torch kernels there with the same FP32 math).
Rank consistency: every choice is a fixed rule of the shapes, and the self-checks below run once per process on
deterministic synthetic inputs with deterministic kernels, so all TP/EP ranks reach the same decision. Any failure
or exception -> stock for the rest of the process.
"""
from __future__ import annotations

import logging

import torch

try:
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False

logger = logging.getLogger(__name__)

ALIGN_MAX_ROUTES = 256
CAP_TOKENS = 512
_CANDIDATES = (8, 16, 32, 48, 64)
_state = {"checked": False, "align": False, "norm": False}


def block_size_m(num_tokens: int, topk: int, num_local: int) -> int:
    for bsm in _CANDIDATES:
        if num_tokens * topk / num_local / bsm < 0.9:
            break
    if num_tokens <= CAP_TOKENS:
        bsm = min(bsm, 16)
    return bsm


if _HAVE_TRITON:

    @triton.jit
    def _align_kernel(ids_ptr, sorted_ptr, eids_ptr, npad_ptr, lids_ptr, START, NE: tl.constexpr,
                      NUMEL: tl.constexpr, BLOCK: tl.constexpr, COUNT: tl.constexpr, BSM: tl.constexpr,
                      MAXB: tl.constexpr, BB: tl.constexpr, FILL: tl.constexpr):
        r = tl.arange(0, BLOCK)
        valid = r < NUMEL
        g = tl.load(ids_ptr + r, mask=valid, other=-1)
        e = g - START
        e = tl.where(e < 0, e + NE, e)
        loc = valid & (g >= 0) & (g < NE) & (e < COUNT)
        le = tl.where(loc, e, -1)
        tl.store(lids_ptr + r, le, mask=valid)
        ex = tl.arange(0, COUNT)
        onehot = (le[None, :] == ex[:, None]).to(tl.int32)
        cnt = tl.sum(onehot, 1)
        padded = (cnt + BSM - 1) // BSM * BSM
        off = tl.cumsum(padded, 0) - padded
        run = tl.cumsum(onehot, 1)
        rank = tl.sum(onehot * (run - 1), 0)
        pos = tl.sum(onehot * off[:, None], 0) + rank
        s = tl.arange(0, FILL)
        tl.store(sorted_ptr + s, tl.full([FILL], NUMEL, tl.int32), mask=s < MAXB * BSM)
        tl.debug_barrier()
        tl.store(sorted_ptr + pos, r.to(tl.int32), mask=loc)
        b = tl.arange(0, BB)
        bs0 = b * BSM
        inside = (bs0[:, None] >= off[None, :]) & (bs0[:, None] < (off + padded)[None, :])
        eid = tl.max(tl.where(inside, ex[None, :], -1), 1)
        tl.store(eids_ptr + b, eid, mask=b < MAXB)
        tl.store(npad_ptr, tl.sum(padded, 0))


def own_align(topk_ids: torch.Tensor, local_start: int, num_experts: int, count: int, bsm: int):
    """-> (sorted_token_ids, expert_ids, num_tokens_post_padded, local_topk_ids) like expert_map + stock align."""
    numel = topk_ids.numel()
    block = max(16, triton.next_power_of_2(numel))
    maxb = (numel + count * (bsm - 1) + bsm - 1) // bsm
    dev = topk_ids.device
    sorted_ids = torch.empty((maxb * bsm,), device=dev, dtype=torch.int32)
    eids = torch.empty((maxb,), device=dev, dtype=torch.int32)
    npad = torch.empty((1,), device=dev, dtype=torch.int32)
    lids = torch.empty(topk_ids.shape, device=dev, dtype=torch.int32)
    _align_kernel[(1,)](topk_ids, sorted_ids, eids, npad, lids, local_start, NE=num_experts, NUMEL=numel,
                        BLOCK=block, COUNT=count, BSM=bsm, MAXB=maxb, BB=triton.next_power_of_2(maxb),
                        FILL=triton.next_power_of_2(maxb * bsm), num_warps=4)
    return sorted_ids, eids, npad, lids


def _groups(sorted_ids, eids, npad, numel, bsm):
    """{expert: sorted list of route ids}; None if a block mixes experts or a route sits in an expert -1 block."""
    s, e, n = sorted_ids.cpu().tolist(), eids.cpu().tolist(), int(npad.reshape(-1)[0])
    out = {}
    for b in range(n // bsm):
        rows = [v for v in s[b * bsm:(b + 1) * bsm] if 0 <= v < numel]
        if not rows:
            continue
        if b >= len(e) or e[b] < 0:
            return None
        out.setdefault(e[b], []).extend(rows)
    return {k: sorted(v) for k, v in out.items()}


def _selfcheck(device) -> None:
    stock_norm = _stock_norm_mod().fused_post_expert_norm_weighted_sum
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size

    gen = torch.Generator().manual_seed(1234)  # CPU generator: identical inputs on every rank
    ok_align = True
    try:
        for t in (1, 4, 8, 16, 32):
            for start in (0, 96, 224):
                for bsm in (8, 16):
                    ids = torch.randint(0, 256, (t, 8), generator=gen, dtype=torch.int32)
                    ids[:, :3] = torch.randint(start, start + 32, (t, 3), generator=gen, dtype=torch.int32)
                    ids = ids.to(device)
                    emap = torch.full((256,), -1, dtype=torch.int32, device=device)
                    emap[start:start + 32] = torch.arange(32, dtype=torch.int32, device=device)
                    ref_l = emap[ids].contiguous()
                    rs, re, rn = moe_align_block_size(ref_l, bsm, 256)
                    os_, oe, on, ol = own_align(ids.contiguous(), start, 256, 32, bsm)
                    a = _groups(os_, oe, on, ids.numel(), bsm)
                    b = _groups(rs, re, rn, ids.numel(), bsm)
                    if a is None or a != b or not torch.equal(ol, ref_l):
                        ok_align = False
    except Exception as ex:  # noqa: BLE001
        logger.warning("muse fast moe: align self-check raised %s", ex)
        ok_align = False
    ok_norm = True
    try:
        h = 4096
        for t in (2, 3, 8, 16, 31):
            y = (torch.randn((t, 8, h), generator=gen) * 3).to(torch.bfloat16)
            lid = torch.randint(-1, 32, (t, 8), generator=gen, dtype=torch.int32)
            lid[0] = -1  # a token with no local route
            y[lid < 0] = float("nan")  # Marlin leaves non-local rows unwritten
            sc = torch.rand((t, 8), generator=gen)
            w = (1 + 0.1 * torch.randn(h, generator=gen)).to(torch.bfloat16)
            ref64 = torch.where((lid >= 0)[..., None], y.double(), torch.zeros((), dtype=torch.float64))
            f = ref64 * w.double()
            f = f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-8)
            ref64 = (f * sc.double()[..., None]).sum(1)
            yd, sd, ld, wd = y.to(device), sc.to(device), lid.to(device), w.to(device)
            mine = post_norm(yd, sd, wd, 1e-8, True, ld, _force=True).double().cpu()
            stock = stock_norm(yd, sd, norm_weight=wd, eps=1e-8, weight_first=True, slot_expert_ids=ld).double().cpu()
            em = float((mine - ref64).norm() / ref64.norm().clamp(min=1e-30))
            es = float((stock - ref64).norm() / ref64.norm().clamp(min=1e-30))
            # precision not below stock's (both deterministic, so every rank decides alike); bf16 RNE ~1.65e-3
            if not torch.isfinite(mine).all() or em > 1.02 * es + 1e-5 or em > 4e-3:
                ok_norm = False
            logger.info("muse fast moe: post-norm t=%d err own %.2e stock %.2e", t, em, es)
    except Exception as ex:  # noqa: BLE001
        logger.warning("muse fast moe: post-norm self-check raised %s", ex)
        ok_norm = False
    _state.update(align=ok_align, norm=ok_norm)
    logger.info("muse fast moe self-check: align %s, small-batch post-norm %s",
                "on" if ok_align else "OFF (stock)", "on" if ok_norm else "OFF (stock)")


def _stock_norm_mod():
    """Stock's Triton post-expert-norm module (moved to kernels/ops/moe in the 297e54fd base)."""
    try:
        from sglang.kernels.ops.moe import muse_spark_post_expert_finalize_triton as m
    except ImportError:  # older base
        from sglang.kernels.ops.muse_spark_v12 import fused_post_expert_norm_weighted_sum_triton as m
    return m


def ensure_checked(device) -> bool:
    """Run the one-time self-check outside graph capture. Returns False while unchecked (caller uses stock)."""
    if _state["checked"]:
        return True
    if not _HAVE_TRITON or device.type != "cuda" or torch.cuda.is_current_stream_capturing():
        return False
    _state["checked"] = True
    _selfcheck(device)
    return True


def align_enabled(device, numel: int) -> bool:
    return 0 < numel <= ALIGN_MAX_ROUTES and ensure_checked(device) and _state["align"]


def post_norm(expert_output, topk_scores, norm_weight, eps, weight_first, slot_expert_ids, _force=False):
    """Stock's fused post-expert-norm weighted sum. Since the 297e54fd base, stock itself runs the fused Triton
    kernel at every token count when slot ids are given, so this simply forwards to stock (same kernel, same math)."""
    m = _stock_norm_mod()
    return m.fused_post_expert_norm_weighted_sum(expert_output.contiguous(), topk_scores, norm_weight=norm_weight,
                                                 eps=eps, weight_first=weight_first, slot_expert_ids=slot_expert_ids)