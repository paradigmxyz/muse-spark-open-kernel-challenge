"""Online expert placement for the Muse Spark SM90 MoE under expert parallelism.

EP gives rank r the experts [r * E/w, (r + 1) * E/w) of every layer. Routed load is skewed and stable per layer, so
the busiest rank sets the time of every MoE collective. This module
  1. counts, on the device, routed (token, expert) pairs per layer in every prefill forward;
  2. after SGLANG_MUSE_SPARK_EPLB_TOKENS routed prefill tokens (a warm-up window long enough for stable per-layer load
     statistics), on the same scheduler step on every rank: all-reduces the counts, solves a balanced placement per
     layer (greedy longest-first into w ranks x E/w slots), exchanges the expert weights between ranks once (NCCL
     all-to-all of whole expert slots, per layer) and installs a logical->physical id table per layer;
  3. remaps the router's top-k ids through that table before the experts (one gather; identity until the rebalance).
The weights are the checkpoint's, moved between ranks; each (token, expert) is computed exactly as before, by whichever
rank now holds the expert. The placement is learned from the server's own traffic, like upstream EPLB.
"""

from __future__ import annotations

import logging
import time

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_E = 256
_LAYERS = {}  # layer_idx -> MuseSpark1xMoE
_ST = {"table": None, "pref": None, "seen": 0, "done": False}
_KEXT = []
_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// out[i] = table[ids[i]]; while *active != 0 (prefill calls only) also counts the logical id. One kernel per layer, so
// after the one-time rebalance (active cleared on the device) a step pays only this gather.
template <typename T>
__global__ void remap_count_kernel(const T* __restrict__ ids, T* __restrict__ out, const int* __restrict__ table,
                                   float* __restrict__ counts, const int* __restrict__ active, int n, int do_count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int e = (int)ids[i];
  out[i] = (T)table[e];
  if (do_count && *active) atomicAdd(counts + e, 1.f);
}
void remap_count(torch::Tensor ids, torch::Tensor out, torch::Tensor table, torch::Tensor counts, torch::Tensor active, int64_t do_count) {
  const int n = (int)ids.numel();
  if (!n) return;
  auto st = at::cuda::getCurrentCUDAStream();
  const int b = 256, g = (n + b - 1) / b;
  if (ids.scalar_type() == torch::kInt32)
    remap_count_kernel<int><<<g, b, 0, st>>>(ids.data_ptr<int>(), out.data_ptr<int>(), table.data_ptr<int>(), counts.data_ptr<float>(), active.data_ptr<int>(), n, (int)do_count);
  else
    remap_count_kernel<int64_t><<<g, b, 0, st>>>(ids.data_ptr<int64_t>(), out.data_ptr<int64_t>(), table.data_ptr<int>(), counts.data_ptr<float>(), active.data_ptr<int>(), n, (int)do_count);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("remap_count", torch::wrap_pybind_function(remap_count), "remap_count");
}
"""


def enabled() -> bool:
    return envs.SGLANG_MUSE_SPARK_EPLB_TOKENS.get() > 0


def _kext():
    if not _KEXT:
        from torch.utils.cpp_extension import load_inline

        _KEXT.append(load_inline("muse_eplb_remap", cpp_sources="",
                                 cuda_sources=_SRC, extra_cuda_cflags=["-O3"], verbose=False))
    return _KEXT[0]


def register(moe) -> None:
    """Called once per MoE layer at construction (layer order); the device buffers are made here, never under capture."""
    if enabled() and torch.cuda.is_available():
        _LAYERS[moe.layer_idx] = moe
        _bufs(torch.device("cuda", torch.cuda.current_device()), n=64)
        _kext()


def _bufs(dev, n: int = 64):
    if _ST["table"] is None:
        _ST["table"] = torch.arange(_E, dtype=torch.int32, device=dev).repeat(n, 1).contiguous()
        _ST["pref"] = torch.zeros((n, _E), dtype=torch.float32, device=dev)
        _ST["active"] = torch.ones(1, dtype=torch.int32, device=dev)  # prefill counting on until the rebalance
    return _ST


def remap(layer: int, topk_ids: torch.Tensor) -> torch.Tensor:
    """Count this forward's routes (logical ids, prefill only), then return the physical ids. Graph-safe."""
    st = _bufs(topk_ids.device)
    topk_ids = topk_ids.contiguous()
    out = torch.empty_like(topk_ids)
    _kext().remap_count(topk_ids, out, st["table"][layer], st["pref"][layer], st["active"], 1 if topk_ids.shape[0] > 256 else 0)
    return out


def note_prefill_tokens(n: int) -> None:
    """Host-side count of prefill tokens (identical on every rank: all ranks run the same batches)."""
    if not _ST["done"]:
        _ST["seen"] += int(n)


def maybe_rebalance() -> None:
    """Call between forwards on every rank (eager). Rebalances once, when enough prefill tokens were seen."""
    if _ST["done"] or _ST["seen"] < envs.SGLANG_MUSE_SPARK_EPLB_TOKENS.get() or _ST["table"] is None:
        return
    _ST["done"] = True
    try:
        _rebalance()
        _ST["active"].zero_()  # graphed prefill forwards stop counting; every step now pays only the remap gather
    except Exception:
        logger.exception("Expert placement rebalance failed; keeping the stock placement")
        _ST["table"].copy_(torch.arange(_E, dtype=torch.int32, device=_ST["table"].device).repeat(_ST["table"].shape[0], 1))


def _solve(load, w: int, slots: int):
    """Greedy longest-first: experts by load, each to the least-loaded rank with a free slot."""
    place = [0] * _E
    rl = [0.0] * w
    cnt = [0] * w
    for e in sorted(range(_E), key=lambda e: -load[e]):
        r = min((r for r in range(w) if cnt[r] < slots), key=lambda r: rl[r])
        place[e] = r
        rl[r] += load[e]
        cnt[r] += 1
    return place


@torch.no_grad()
def _rebalance() -> None:
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    w, me = tp.world_size, tp.rank_in_group
    if w < 2 or _E % w:
        return
    slots = _E // w
    t0 = time.time()
    torch.cuda.synchronize()
    pref = _ST["pref"].clone()
    dist.all_reduce(pref, group=tp.device_group)  # SP: each rank counted its token shard
    pref = pref.cpu()
    moved = 0
    before = after = 0.0
    for layer, moe in sorted(_LAYERS.items()):
        layer_moe = getattr(getattr(moe, "experts", None), "w4a16_moe", None)
        if layer_moe is None or layer_moe.nl != slots:
            continue  # BF16 expert layers and the Marlin fallback keep the stock placement
        p = pref[layer]
        if p.sum() <= 0:
            continue
        load = (p / p.sum()).tolist()
        cur = _ST["table"][layer].cpu().tolist()  # logical -> physical (identity before the first rebalance)
        place = _solve(load, w, slots)  # logical -> rank
        # physical slot assignment: keep experts that stay on their rank in their current slot when possible
        new_phys = [-1] * _E
        free = {r: set(range(slots)) for r in range(w)}
        for e in range(_E):
            r0, s0 = divmod(cur[e], slots)
            if place[e] == r0:
                new_phys[e] = cur[e]
                free[r0].discard(s0)
        for e in range(_E):
            if new_phys[e] < 0:
                r = place[e]
                s = min(free[r])
                free[r].discard(s)
                new_phys[e] = r * slots + s
        rl0 = [0.0] * w
        rl1 = [0.0] * w
        for e in range(_E):
            rl0[cur[e] // slots] += load[e]
            rl1[new_phys[e] // slots] += load[e]
        before += max(rl0) / (sum(rl0) / w)
        after += max(rl1) / (sum(rl1) / w)
        inv_cur = {cur[e]: e for e in range(_E)}  # physical -> logical, current
        _exchange_layer(layer_moe, tp, me, w, slots, inv_cur, new_phys)
        moved += sum(1 for e in range(_E) if new_phys[e] != cur[e])
        _ST["table"][layer].copy_(torch.tensor(new_phys, dtype=torch.int32))
    torch.cuda.synchronize()
    n = max(1, len(_LAYERS) - 2)
    logger.info("Expert placement rebalanced after %d prefill tokens: %d expert moves, busiest/mean rank load %.3f -> %.3f, %.1f s",
                _ST["seen"], moved, before / n, after / n, time.time() - t0)


def _exchange_layer(layer_moe, tp, me, w, slots, inv_cur, new_phys) -> None:
    """Move whole expert slots (w13, s13, w2, s2, gs13, gs2) so that physical slot me*slots+s holds logical expert e
    with new_phys[e] == me*slots+s. One all-to-all per tensor; rank-local moves are copies."""
    import torch.distributed as dist

    phys_to_new_logical = {p: e for e, p in enumerate(new_phys)}
    # what I send: my current slots whose logical expert moves to another rank; what I receive: my new slots' sources
    send = {r: [] for r in range(w)}  # dst rank -> [my slot]
    recv = {r: [] for r in range(w)}  # src rank -> [my slot]
    local = []  # (dst slot, src slot) inside this rank
    for s in range(slots):
        e = inv_cur[me * slots + s]
        dst = new_phys[e] // slots
        if dst != me:
            send[dst].append(s)
    for s in range(slots):
        e = phys_to_new_logical[me * slots + s]
        cur_p = [p for p, ee in inv_cur.items() if ee == e][0]
        src, src_s = divmod(cur_p, slots)
        if src == me:
            if src_s != s:
                local.append((s, src_s))
        else:
            recv[src].append(s)
    # deterministic order on both sides: by logical expert id
    for r in range(w):
        send[r].sort(key=lambda s: inv_cur[me * slots + s])
        recv[r].sort(key=lambda s: phys_to_new_logical[me * slots + s])
    for name in ("w13", "s13", "w2", "s2", "gs13", "gs2"):
        t = getattr(layer_moe, name)
        old = t.clone()
        out_rows = [s for r in range(w) for s in recv[r]]
        in_rows = [s for r in range(w) for s in send[r]]
        sbuf = old[in_rows].contiguous() if in_rows else old[:0].contiguous()
        rbuf = torch.empty((len(out_rows),) + tuple(old.shape[1:]), dtype=old.dtype, device=old.device)
        dist.all_to_all_single(rbuf.view(-1) if rbuf.numel() else rbuf, sbuf.view(-1) if sbuf.numel() else sbuf,
                               output_split_sizes=[len(recv[r]) * old[0].numel() for r in range(w)],
                               input_split_sizes=[len(send[r]) * old[0].numel() for r in range(w)],
                               group=tp.device_group)
        for i, s in enumerate(out_rows):
            t[s].copy_(rbuf[i])
        for dst_s, src_s in local:
            t[dst_s].copy_(old[src_s])
        del old, sbuf, rbuf


__all__ = ["enabled", "maybe_rebalance", "note_prefill_tokens", "register", "remap"]
