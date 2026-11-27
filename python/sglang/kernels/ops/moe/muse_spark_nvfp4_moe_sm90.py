"""SM90 NVFP4 and BF16 fused MoE decode/prefill kernel launchers for Muse Spark."""

from __future__ import annotations

import functools

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.jit.utils.nvrtc import NvrtcKernel, load_nvrtc_kernel
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_core_count

# fmt: off
_SOURCE, _PREFILL_SOURCE, _ARCH = "muse_spark/nvfp4_moe_sm90.cuh", "muse_spark/nvfp4_moe_sm90_prefill.cuh", "sm_90a"
_GEMM_TUNED_CONFIGS, _SMALL_M_DOWN_CONFIGS = {(8192, 4096): (6, 4, 2), (4096, 4096): (5, 3, 3)}, ((8, (6, 4, 2)), (32, (4, 2, 3)))
_SMALL_BATCH_TOKENS, _SMALL_BATCH_CHUNK, _SMALL_BATCH_THREADS, _SMALL_BATCH_SMEM, _SMALL_BATCH_ITEMS = (17, 40), 16, 160, 128 + 2 * 26880, (64, 32)
_CODE_BIT_POSITIONS = ((6, 7, 8, 15, 22, 23, 24, 31), (2, 3, 4, 11, 18, 19, 20, 27), (28, 29, 30, 5, 12, 13, 14, 21), (0, 1, 26, 9, 16, 17, 10, 25))
PREFILL_MIN_TOKENS, MAX_TOKENS_PER_PASS, _RK, _MEM_OK = 2304, 16384, ("count", "table", "scatter", "gather", "finalize"), {}
class Nvfp4MoeSm90Weights(msgspec.Struct, frozen=True):
    gate_up: torch.Tensor
    gate_up_scale: torch.Tensor
    gate_up_global_scale: torch.Tensor
    down: torch.Tensor
    down_scale: torch.Tensor
    down_global_scale: torch.Tensor
    norm_weight: torch.Tensor
class _PrefillKernels(msgspec.Struct, frozen=True):
    count: NvrtcKernel
    table: NvrtcKernel
    scatter: NvrtcKernel
    gather: NvrtcKernel
    finalize: NvrtcKernel
    gemms: tuple[NvrtcKernel, NvrtcKernel]
    gemm_grid: int
    gemm_smem: int
    num_sms: int
def _ctg(t, dt): return t.contiguous() if t.dtype == dt else t.to(dt).contiguous()
def nvfp4_moe_sm90_supported(*, hidden_size, intermediate_size, num_local_experts, top_k, group_size, params_dtype):
    return ((hidden_size, top_k, group_size, params_dtype) == (4096, 8, 16, torch.bfloat16) and 1 <= num_local_experts <= 32
            and (2 * intermediate_size, hidden_size) in _GEMM_TUNED_CONFIGS and (hidden_size, intermediate_size) in _GEMM_TUNED_CONFIGS)
def nvfp4_moe_sm90_scales_supported(weight, scale):
    b = scale.view(torch.uint8)
    m, nz = b & 0x7F, ((weight.unflatten(-1, (-1, 8)) & 0x77) != 0).any(-1)
    return not bool(((((b & 0x80) != 0) & (m != 0)) | (m == 0x7F) | ((m == 0) & nz)).any())
def _load(src, name, defs, smem=0): return load_nvrtc_kernel(src, name, defines=defs, arch=_ARCH, max_dynamic_smem=smem)
def _gemm_defines(gemm, stages, prefetch, min_blocks):
    return tuple((f"MOE_SM90_{k}", v) for k, v in zip(("GEMM", "STAGES", "PREFETCH", "MIN_BLOCKS"), (gemm, stages, prefetch, min_blocks)))
@cache_once
def _load_kernels(intermediate_size):
    gu_c = _GEMM_TUNED_CONFIGS[(2 * intermediate_size, 4096)]
    def gm(gid, c):
        sm = c[0] * ((-(-(8192 + 8 * (2 - gid) * 576) // 1024)) * 1024) + 1024
        return _load(_SOURCE, "nvfp4_moe_sm90_gemm", _gemm_defines(gid, *c), sm), sm
    rt, sm = _gemm_defines(0, *gu_c), (_load_small_batch_kernels() if envs.SGLANG_ENABLE_MUSE_SPARK_SM90_SMALL_BATCH_MOE.get() else None)
    gu, dn = gm(0, gu_c), gm(1, _GEMM_TUNED_CONFIGS[(4096, intermediate_size)])
    return _load(_SOURCE, "nvfp4_moe_sm90_route", rt), _load(_SOURCE, "nvfp4_moe_sm90_finalize", rt), gu, dn, tuple((t, gm(1, c)) for t, c in _SMALL_M_DOWN_CONFIGS), sm
def _load_small_batch_kernels():
    src, sm, sms = "muse_spark/nvfp4_moe_sm90_small_batch.cuh", _SMALL_BATCH_SMEM, get_device_core_count(torch.cuda.current_device())
    gs = [((k := _load(src, "nvfp4_moe_sm90_small_batch_gemm", (("MOE_SM90_SMALL_GEMM", g),), sm), sm), sms * k.max_active_blocks_per_sm(_SMALL_BATCH_THREADS, sm)) for g in (0, 1)]
    return (_load(src, "nvfp4_moe_sm90_route", ()), *gs)
@cache_once
def _load_finalize_ar(intermediate_size=4096):
    d = _gemm_defines(0, *_GEMM_TUNED_CONFIGS[(2 * intermediate_size, 4096)])
    return _load(_SOURCE, "nvfp4_moe_sm90_finalize_ar", d), _load(_SOURCE, "nvfp4_moe_sm90_finalize_ar_2shot", d)
def load_nvfp4_moe_sm90_kernels(*, intermediate_size):
    _load_kernels(intermediate_size)
    _load_finalize_ar(intermediate_size)
def _repack_matrix_(packed, scale, rows=None):
    s = packed if rows is None else packed[rows]
    tl, ks = s.shape[0] // 16, s.shape[1] // 32
    cd = torch.stack((s & 15, s >> 4), -1).view(tl, 2, 8, ks, 4, 4, 4)
    wd = cd.new_zeros((tl, ks, 8, 4, 4), dtype=torch.int64)
    for h in range(2):
        for i in range(4):
            p, c = _CODE_BIT_POSITIONS[h + 2 * (i // 2)], cd[:, h, :, :, :, :, i].permute(0, 2, 1, 3, 4).long()
            for b in range(4): wd |= ((c >> b) & 1) << p[4 * (i % 2) + b]
    packed.view(-1).copy_(wd.to(torch.int32).view(tl, ks, 32, 4).transpose(0, 1).contiguous().view(-1).view(torch.uint8))
    sb = (scale if rows is None else scale[rows]).view(torch.uint8).view(tl, 2, 8, ks, 4).permute(3, 0, 2, 4, 1).contiguous()
    scale.view(torch.uint8).view(-1).copy_(sb.view(-1))
def repack_nvfp4_moe_sm90_weights(*, gate_up, gate_up_scale, down, down_scale):
    b = torch.arange(gate_up.shape[1] // 2, device=gate_up.device).view(-1, 8)
    r = torch.stack((b, gate_up.shape[1] // 2 + b), 1).flatten()
    for e in range(gate_up.shape[0]):
        _repack_matrix_(gate_up[e], gate_up_scale[e], r)
        _repack_matrix_(down[e], down_scale[e])
def nvfp4_moe_sm90_global_scale(weight_scale_2): return (weight_scale_2.float() * 2.0**16).to(torch.bfloat16).float().contiguous()
def _ar2_on(): return getattr(envs, "SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_FINALIZE_AR_2SHOT", envs.SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_FINALIZE_AR).get()
def init_sm90_ar_ws(ws):
    if torch.cuda.get_device_capability(ws.device)[0] != 9: return ws
    m1, c = min(63, ws.controller_count - 1, ws.max_tokens), ws.communicator
    if ws.world_size > 8 or m1 <= 0: return None
    pws, pmc = getattr(c, "_pull_workspace", None), int(ws.multicast_ptr or 0)
    ok2 = _ar2_on() and ws.hidden_dim == 4096 and getattr(c, "pull_enabled", False) and pws is not None and pmc and c.config.num_pull_blocks >= 1
    m2 = min(512, c.max_pull_size // 8192) if ok2 else 0
    ws.sm90_max_1shot, ws.sm90_max_2shot = m1, (m2 if m2 >= 64 else 0)
    ws.max_tokens, pm = max(m1, ws.sm90_max_2shot), pmc + 2 * ws.world_size * ws.slot_bytes
    sem_off = c.max_pull_size + c.config.num_pull_blocks * 128
    p4 = (pws.data_ptr(), pm, pws.data_ptr() + sem_off, pm + sem_off) if ws.sm90_max_2shot else (0, 0, 0, 0)
    hdr = [*(p.data_ptr() for p in ws.peers), *(0,) * (8 - ws.world_size), pmc, ws.slot_bytes, ws.rank, ws.world_size, ws.controller_count, *p4]
    ws.sm90_ptrs = torch.tensor(hdr, dtype=torch.uint64, device=ws.device)
    ws.sm90_2shot_state = torch.zeros(34, dtype=torch.uint32, device=ws.device) if ws.sm90_max_2shot else None
    if ws.multicast: ws.uses_one_shot_push = lambda n: (0 < n <= m1) if c.override_algo is None else c.uses_one_shot_push(n * ws.hidden_dim * 2)
    orig = ws.can_fuse
    def can_fuse(tp, n):
        if 0 < n <= m1: return orig(tp, n)
        if not (ws.sm90_max_2shot and _ar2_on() and 64 <= n <= ws.sm90_max_2shot and n % ws.world_size == 0): return False
        if torch.compiler.is_compiling() or c is not tp.ca_comm or c.disabled or c.override_algo is not None: return False
        v = pws.view(torch.bfloat16)[: n * 4096].view(n, 4096)
        return not tp._can_use_flashinfer_allreduce(v) and tp._resolve_outplace_all_reduce_method(v) == "ca"
    ws.can_fuse = can_fuse
    return ws
def nvfp4_moe_sm90_finalize_ar(y, ssq, ids, tw, nw, ls, nl, ws, out=None, idim=4096):
    n, y, ids, tw, lsc = ids.shape[0], _ctg(y, torch.bfloat16).view(-1, 4096), _ctg(ids, torch.int32), _ctg(tw, torch.float32), (ls << 16) | nl
    if n > getattr(ws, "sm90_max_1shot", 63) and getattr(ws, "sm90_2shot_state", None) is not None:
        po = ws.communicator._pull_workspace.view(torch.bfloat16)[: n * 4096].view(n, 4096)
        _load_finalize_ar(idim)[1].launch(grid=(32, 1, 1), block=(256, 1, 1), args=(y, ssq, ids, tw, nw, n, lsc, ws.sm90_ptrs, ws.sm90_2shot_state), pdl=True)
        return (po if out is None else out) if out is None or out.data_ptr() == po.data_ptr() else out.copy_(po)
    out = y.new_empty((n, 4096)) if out is None else out
    _load_finalize_ar(idim)[0].launch(grid=(n + 1, 1, 1), block=(512, 1, 1), args=(y, ssq, ids, tw, nw, out, lsc, ws.sm90_ptrs, ws.counter), pdl=True)
    return out
def nvfp4_moe_sm90_forward(hidden_states, *, topk_ids, topk_weights, weights, local_expert_offset, num_local_experts,
    pre_norm_weight=None, pre_norm_eps=0.0, expert_hits=None, out=None, ar_workspace=None):
    if not (n := hidden_states.shape[0]): return out[:0] if out is not None else hidden_states.new_empty((0, 4096))
    idim = weights.down.shape[-1] * 2
    rt, fin, gu, dn, sm_dn, sb = _load_kernels(idim)
    dn, ch, (lo, hi) = next((g for t, g in sm_dn if n <= t), dn), 64, _SMALL_BATCH_TOKENS
    if sb is not None and lo <= n <= hi: (rt, (gu, gu_c), (dn, dn_c)), ch = sb, _SMALL_BATCH_CHUNK
    x, ids = hidden_states.contiguous(), _ctg(topk_ids, torch.int32)
    assert ids.shape == (n, 8)
    tw, np = _ctg(topk_weights, torch.float32), ids.numel()
    mc = num_local_experts + (np + ch - 1) // ch
    pl, cks, nc, cnt = (ids.new_empty(s) for s in ((np + 1,), (mc, 4), (1,), (mc + 8,)))
    it, y, xp, ssq = x.new_empty((np, idim), dtype=torch.bfloat16), x.new_empty((np, 4096), dtype=torch.bfloat16), torch.empty_like(x), tw.new_empty((np, 32))
    if out is None and ar_workspace is None: out = x.new_empty((n, 4096), dtype=torch.bfloat16)
    rt.launch(grid=(n + 1, 1, 1), block=(1024, 1, 1),
        args=(ids, np, local_expert_offset, None, num_local_experts, pl, cks, nc, cnt, cnt.shape[0], x, xp, pre_norm_weight, float(pre_norm_eps), expert_hits))
    w, gr, blk, ex = weights, (mc * 32, mc * 32), 256, ((), ())
    if ch == _SMALL_BATCH_CHUNK:
        i0, i1 = _SMALL_BATCH_ITEMS
        gr, blk, ex = (min(gu_c, mc * i0), min(dn_c, mc * i1)), _SMALL_BATCH_THREADS, ((cnt, 0), (cnt[mc + 1 :], i0))
    for (k, sm), g0, e, ops, s, d in ((gu, gr[0], ex[0], (w.gate_up, w.gate_up_scale, w.gate_up_global_scale), xp, it), (dn, gr[1], ex[1], (w.down, w.down_scale, w.down_global_scale), it, y)):
        k.launch(grid=(g0, 1, 1), block=(blk, 1, 1), smem=sm, args=ops + (s, pl, cks, nc, d, cnt[1:], ssq, w.norm_weight) + e, pdl=True)
    if ar_workspace is not None: return nvfp4_moe_sm90_finalize_ar(y, ssq, ids, tw, w.norm_weight, local_expert_offset, num_local_experts, ar_workspace, out, idim)
    fin.launch(grid=(n, 8, 1), block=(64, 1, 1), args=(y, ssq, ids, tw, w.norm_weight, out, local_expert_offset, None, num_local_experts), pdl=True)
    return out
def _load_prefill_kernels(dev, n): return _load_prefill_variant(dev, epilogue_warps=n >= envs.SGLANG_MUSE_SPARK_SM90_PREFILL_MOE_EPILOGUE_WARPS_MIN_TOKENS.get())
@cache_once
def _load_prefill_variant(dev, *, epilogue_warps, bf16=False):
    sm = 4 * 49152 + 33792 if bf16 else (4 * 37888 + 66560 if epilogue_warps else 5 * 37888 + 33792)
    defs = (("MOE_PREFILL_EPILOGUE_WARPS", int(epilogue_warps)), *((("MOE_PREFILL_BF16", 1),) if bf16 else ()))
    ld = lambda nm, g=0, s=0: _load(_PREFILL_SOURCE, f"nvfp4_moe_sm90_prefill_{nm}", (("MOE_PREFILL_GEMM", g),) + defs, s)
    gms, sms = (ld("gemm", 0, sm), ld("gemm", 1, sm)), get_device_core_count(dev)
    assert (cl := gms[0].max_active_clusters(grid=sms, threads=384, smem=sm)) >= 1
    b = _load_prefill_variant(dev, epilogue_warps=False) if bf16 else None
    kw = {**{n: getattr(b, n) for n in _RK}, "gather": ld("gather")} if bf16 else {n: ld(n) for n in _RK}
    return _PrefillKernels(**kw, gemms=gms, gemm_grid=2 * cl, gemm_smem=sm, num_sms=sms)
def load_nvfp4_moe_sm90_prefill_kernels():
    for ew in (False, True): _load_prefill_variant(torch.cuda.current_device(), epilogue_warps=ew)
def load_bf16_moe_sm90_prefill_kernels(): _load_prefill_variant(torch.cuda.current_device(), epilogue_warps=False, bf16=True)
@functools.lru_cache(maxsize=512)
def _tmap(ptr, gd, gs, bd, l2p):
    from cuda.bindings import driver as d
    u64, u32, l2 = d.cuuint64_t, d.cuuint32_t, d.CUtensorMapL2promotion
    err, tm = d.cuTensorMapEncodeTiled(d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, len(gd), ptr, [u64(x) for x in gd], [u64(x) for x in gs], [u32(x) for x in bd],
        [u32(1)] * len(gd), d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
        l2.CU_TENSOR_MAP_L2_PROMOTION_L2_256B if l2p else l2.CU_TENSOR_MAP_L2_PROMOTION_NONE, d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    assert int(err) == 0, err
    return tm
def _wmap(w, gu):
    e, r, k = w.shape
    return _tmap(w.data_ptr(), (k, 8, 2, r // 16, e), tuple(k * 2 * n for n in (1, *((r // 2, 8) if gu else (8, 16)), r)), (64, 8, 2, 8, 1), True)
def _max_pass_tokens(nl, hs):
    if nl > 32 or not hs.is_cuda: return MAX_TOKENS_PER_PASS if nl > 32 else 32768
    if (ok := _MEM_OK.get(d := hs.device.index or 0)) is None: _MEM_OK[d] = ok = torch.cuda.mem_get_info(d)[0] + torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d) >= (6 << 30)
    return 32768 if ok else MAX_TOKENS_PER_PASS
def nvfp4_moe_sm90_prefill_forward(hidden_states, *, topk_ids, topk_weights, weights, local_expert_offset, num_local_experts, expert_hits=None):
    hs, pk = hidden_states, (weights, local_expert_offset, num_local_experts, expert_hits)
    n, mt = hs.shape[0], _max_pass_tokens(num_local_experts, hs)
    if n <= mt: return _prefill_pass(hs, topk_ids, topk_weights, pk)
    out = hs.new_empty((n, 4096), dtype=torch.bfloat16)
    for i in range(0, n, mt): _prefill_pass(hs[i : i + mt], topk_ids[i : i + mt], topk_weights[i : i + mt], pk, out[i : i + mt])
    return out
def _prefill_pass(hs, topk_ids, topk_weights, pk, out=None):
    w, ls, nl, expert_hits = pk
    if not (n := hs.shape[0]):
        return hs.new_empty((0, 4096))
    bf16, dev = w.gate_up.dtype == torch.bfloat16, hs.device.index
    kernels = _load_prefill_variant(dev, epilogue_warps=False, bf16=True) if bf16 else _load_prefill_kernels(dev, n)
    x, ids, tw = hs.contiguous(), _ctg(topk_ids, torch.int32), _ctg(topk_weights, torch.float32)
    assert ids.shape == (n, 8)
    blk, np = (1024, 1, 1), ids.numel()
    nb = -(-np // (per := -(-np // (max(1, min(kernels.num_sms, (np + 4095) // 4096)) * 1024)) * 1024))
    cnts, offs, cks, num_chunks, inv = (ids.new_empty(s) for s in ((nb, 32), (nb, 32), (nl + -(-np // 256), 4), (2,), (np,)))
    kernels.count.launch(grid=(nb, 1, 1), block=blk, args=(ids, np, per, ls, nl, cnts))
    kernels.table.launch(grid=(1, 1, 1), block=blk, args=(nb, nl, cnts, offs, cks, num_chunks, expert_hits))
    kernels.scatter.launch(grid=(nb, 1, 1), block=blk, args=(ids, np, per, ls, nl, offs, inv))
    del cnts, offs
    xl = x.new_empty((np, 4096), dtype=torch.bfloat16)
    kernels.gather.launch(grid=(min(n, 4 * kernels.num_sms), 1, 1), block=(512, 1, 1), args=(x, ids, inv, n, ls, nl, xl))
    del x
    it, xm_fn = torch.empty_like(xl), lambda t, r, lp: _tmap(t.data_ptr(), (4096, t.shape[0]), (4096 * t.element_size(),), (64, r), lp)
    for g, wt, s, d in ((0, (w.gate_up, w.gate_up_scale, w.gate_up_global_scale), xl, it), (1, (w.down, w.down_scale, w.down_global_scale), it, xl)):
        ms = (*(xm_fn(s, r, True) for r in (8, 16, 32, 64, 96, 128)), xm_fn(d, 256 >> g, False), *((_wmap(wt[0], g == 0),) if bf16 else ()))
        kernels.gemms[g].launch(grid=(kernels.gemm_grid, 1, 1), block=(384, 1, 1), smem=kernels.gemm_smem, args=wt + (cks, num_chunks, d, *ms))
    del it, cks, num_chunks
    out = xl.new_empty((n, 4096), dtype=torch.bfloat16) if out is None else out
    kernels.finalize.launch(grid=(-(-n // 4), 1, 1), block=(256, 1, 1), args=(xl, inv, ids, tw, w.norm_weight, out, ls, nl, n))
    return out
