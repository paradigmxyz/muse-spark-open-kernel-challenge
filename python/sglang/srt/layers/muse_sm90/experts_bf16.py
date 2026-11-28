"""SM90 BF16 experts on checkpoint storage for verify and prefill token ranges."""
from __future__ import annotations
import logging

import torch
import triton
import triton.language as tl

from sglang.srt.layers.muse_sm90.experts_decode import LOCAL_EXPERTS, _cu_function, _cu_params, _route_fn, cu_config, cu_route
from sglang.kernels.jit.utils.nvrtc import TMap, TMapArray, launch, nvrtc_supported
from sglang.srt.environ import envs
from sglang.srt.layers.muse_sm90.common import stock_path

logger = logging.getLogger(__name__)
BF_ROUTE_T = 4096  # cu_route sorts up to 32,768 pairs: longer inputs run in slices


H = 4096  # hidden (K of W13, N of W2)


I = 4096  # intermediate per expert


TOP_K = 8


BF_SK = 128  # K per stage


@triton.jit
def _bf_pack(x_ptr, sorted_ptr, local_ptr, xs_ptr, P, K: tl.constexpr):
    """Row i of xs = the token row of sorted pair i (natural K order), chunk-major; non-local pairs skipped."""
    i = tl.program_id(0)
    p = tl.load(sorted_ptr + i)
    if p >= 0:
        c = tl.arange(0, K)
        v = tl.load(x_ptr + (p // 8) * K + c)
        tl.store(xs_ptr + ((c // 64) * P + i) * 64 + c % 64, v)


def bf_config(M: int) -> dict:
    """moe_cuda's BF16 geometry (WFMT 1): wider chunks for more tokens, fewer weight re-reads."""
    nmax = 64 if M <= 256 else 128 if M <= 1024 else 256
    nbs = tuple(n for n in sorted({1, 2, 4, 8, nmax // 8}) if n <= nmax // 8)
    return cu_config(1, nmax, BF_SK if M <= 256 else 64, nbs, 2, 1, 0, 1)


def muse_bf16_enabled(experts: torch.nn.Module) -> bool:
    """The BF16 arm of moe_cuda.cu: its shapes (K = 4096 is hard-coded), BF16 weights, no expert TP, SM90, and not switched off."""
    if stock_path("bf16_experts") or not nvrtc_supported():
        return False
    w13, w2 = experts.gate_up_proj, experts.down_proj
    if w13.device.type != "cuda":
        return False
    return (not getattr(experts, "expert_tp", False) and experts.top_k == TOP_K
            and w13.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16 and w13.is_contiguous()
            and w2.is_contiguous() and w13.shape[0] == w2.shape[0] == experts.num_local_experts == LOCAL_EXPERTS
            and tuple(w13.shape[1:]) == (2 * I, H) and tuple(w2.shape[1:]) == (H, I)
            and experts.expert_hidden_size == H and experts.intermediate_size == I)


def muse_bf16_prepare(experts: torch.nn.Module) -> None:
    """Build tensor maps over existing weights and warm kernels before graph capture."""
    object.__setattr__(experts, "muse_bf16", None)
    if not muse_bf16_enabled(experts):
        return
    w13, w2 = experts.gate_up_proj.data, experts.down_proj.data
    E, dev = w13.shape[0], w13.device
    max_tokens = envs.SGLANG_MUSE_SPARK_BF16_EXPERTS_MAX_TOKENS.get()
    state = {"max_tokens": max_tokens, "m13": TMap(w13, (64, 8, 2, 4, 1), dims=(H, 8, 2, I // 8, E),
                         strides=(2 * H, 2 * I * H, 2 * 8 * H, 2 * 2 * I * H)),
             "m2": TMap(w2, (64, 64, 1), dims=(I, H, E), strides=(2 * I, 2 * H * I)),
             "ls": torch.tensor([experts.local_expert_offset], dtype=torch.int32, device=dev),
             "nsm": torch.cuda.get_device_properties(dev).multi_processor_count, "weights": (w13, w2)}
    for t in (1, 64, 512, max_tokens):  # compile before any capture: the kernel, the pack, the route
        _cu_function(bf_config(t))
    for p in (4096, 8192, 16384, 24576, 32768) if max_tokens > 256 else ():
        _route_fn(p)
    x = torch.zeros((8, H), dtype=torch.bfloat16, device=dev)
    ids = torch.full((8, TOP_K), -1, dtype=torch.int32, device=dev)
    ids[:, 0] = experts.local_expert_offset
    object.__setattr__(experts, "muse_bf16", state)
    muse_bf16_expert_outputs(state, x, ids)
    torch.cuda.synchronize(dev)
    logger.info("Muse BF16 experts: moe_cuda.cu BF16 up to %d tokens (%d local experts)", max_tokens, E)


BF_PAIR_CAP = 32768  # xs / inter rows per launch window of sorted local pairs (a 4,096-token slice's 32,768 pairs)


def _bf_window_outputs(st: dict, x: torch.Tensor, topk_ids: torch.Tensor, out: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-route all T*8 pairs once; one launch per BF_PAIR_CAP local pairs.
    cu_route2's fill-first chunks preserve each row's result; no host sync or repeated 4096-row slicing."""
    T, dev = x.shape[0], x.device
    P, cap = T * TOP_K, BF_PAIR_CAP
    cfg = bf_config(T)
    nmax = cfg["nmax"]
    x = x.to(torch.bfloat16).contiguous()
    g = topk_ids.reshape(-1).long() - st["ls"].long()
    local = torch.where((g >= 0) & (g < LOCAL_EXPERTS), g, -1)
    key = torch.where(local >= 0, local, LOCAL_EXPERTS)
    cnt = torch.zeros(LOCAL_EXPERTS + 1, dtype=torch.long, device=dev).index_add_(0, key, torch.ones_like(key))[:LOCAL_EXPERTS]
    sorted_pairs = torch.where(torch.arange(P, device=dev) < cnt.sum(), torch.sort(key, stable=True).indices, -1).int()
    nw, nj = -(-P // cap), cap // nmax
    w0 = torch.arange(nw, device=dev)[:, None] * cap
    end = cnt.cumsum(0)
    a = torch.maximum(end - cnt, w0)  # [window, expert]: the expert's sorted rows inside the window
    c = (torch.minimum(end, w0 + cap) - a).clamp(min=0)
    size = (c[..., None] - torch.arange(nj, device=dev) * nmax).clamp(0, nmax).view(nw, -1)
    valid = size > 0
    cmax = triton.next_power_of_2(nj + LOCAL_EXPERTS)
    rank = torch.sort(torch.where(valid, (nmax + 1 - size) * cmax + valid.cumsum(1) - 1, 1 << 40), dim=1).indices[:, :cmax]
    e = rank // nj
    rs = a.gather(1, e) - w0 + rank % nj * nmax
    chunks = torch.stack((e, rs, rs + size.gather(1, rank), c.gather(1, e)), 2).int()
    total = valid.sum(1, keepdim=True)
    r = torch.arange(cmax, device=dev)
    pos = torch.where(r < (total + 1) // 2, 2 * r, 2 * (total - 1 - r) + 1)
    meta = torch.zeros((nw, 3 + 2 * cmax), dtype=torch.int32, device=dev)
    meta.scatter_(1, torch.where(r < total, 2 + cmax + pos, 2 + 2 * cmax), r.int().expand(nw, -1).contiguous())
    meta[:, 0] = total[:, 0]
    xs = torch.empty((cap * H,), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((cap * I,), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev) if out is None else out.view(P, H)
    lid = local.view(T, TOP_K).int()
    fn = _cu_function(cfg)
    maps = [TMapArray([TMap(b, (64, 8 * k, cfg["sk"] // 64), dims=(64, cap, 64), strides=(128, cap * 128))
                       for k in range(1, nmax // 8 + 1)]) for b in (xs, inter)]
    for w in range(nw):
        sp = sorted_pairs[w * cap:]
        _bf_pack[(min(cap, P - w * cap),)](x, sp, lid, xs, cap, K=H, num_warps=4)
        prm = _cu_params(nmax // 8, *maps, (0, 0, 0, 0, chunks[w], meta[w], sp, 0, inter, y, 0), 0.0, 0, cap, cmax,
                         (st["m13"], st["m2"]))
        launch(fn, (cfg["cps"] * st["nsm"],), (128 * (1 + cfg["nwg"]),), cfg["smem"], [prm])
    return y.view(T, TOP_K, H), lid


def muse_bf16_expert_outputs(
    st: dict, x: torch.Tensor, topk_ids: torch.Tensor, out: torch.Tensor | None = None, M: int = 0, ws=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot expert outputs [T, 8, H] BF16 (non-local slots unwritten) and local ids [T, 8] (-1 off this GPU)."""
    T = x.shape[0]
    if T > BF_ROUTE_T:
        if not stock_path("bf16route"):
            return _bf_window_outputs(st, x, topk_ids, out)
        y = torch.empty((T, TOP_K, H), dtype=torch.bfloat16, device=x.device)
        ids = [muse_bf16_expert_outputs(st, x[s:s + BF_ROUTE_T], topk_ids[s:s + BF_ROUTE_T], y[s:s + BF_ROUTE_T])[1]
               for s in range(0, T, BF_ROUTE_T)]
        return y, torch.cat(ids)
    x = x.to(torch.bfloat16).contiguous()
    P = T * TOP_K
    cfg = bf_config(M or T)  # M: the unsliced call's rows
    local, sorted_pairs, chunks, meta = cu_route(topk_ids, st["ls"], cfg["nmax"])
    e = lambda: torch.empty((P * H,), dtype=torch.bfloat16, device=x.device)  # I == H
    xs, inter, y = [b[:P * H] for b in ws] if ws else (e(), e(), e() if out is None else out)
    y = y.view(P, H)
    _bf_pack[(P,)](x, sorted_pairs, local, xs, P, K=H, num_warps=4)
    fn = _cu_function(cfg)
    rdy = torch.zeros(chunks.shape[0] * 4 // (cfg["nwg"] * cfg["tpw"]), dtype=torch.int32, device=x.device) if cfg["pipe"] else 0
    kch = cfg["sk"] // 64

    def maps(buf):  # chunk-major [64][P][64] viewed as 3-D (64 columns, P rows, 64 chunks)
        return TMapArray([TMap(buf, (64, 8 * k, kch), dims=(64, P, 64), strides=(128, P * 128))
                          for k in range(1, cfg["nmax"] // 8 + 1)])
    prm = _cu_params(cfg["nmax"] // 8, maps(xs), maps(inter), (0, 0, 0, 0, chunks, meta, sorted_pairs, 0, inter, y, rdy),
                     0.0, 0, P, chunks.shape[0], (st["m13"], st["m2"]))
    launch(fn, (cfg["cps"] * st["nsm"],), (128 * (1 + cfg["nwg"]),), cfg["smem"], [prm])
    return y.view(T, TOP_K, H), local
