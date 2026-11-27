from __future__ import annotations

import concurrent.futures
import functools
import logging
import time

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe import muse_spark_chord

logger = logging.getLogger(__name__)

MMAX = 768
POST_NORM_EPS = 1e-8
CHORD_TOKENS = 1025
_HD, _SMS = 4096, 132
_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_PIECES = 16 * 4 * 9216
_BUILDS = ((32, 0), (128, 1), (384, 2), (MMAX, 3))
_STATE = {}


@cache_once
def _module(kind: int):
    flags = [f"-DMUSE_WGS_K={min(kind, 2)}"] + ([f"-DMUSE_WGS_MMAX={MMAX}"] if kind == 3 else [])
    return load_jit(
        "muse_spark_wgs_moe",
        f"k{kind}",
        cuda_files=["muse_spark_wgs/wgs_moe.cuh"],
        cuda_wrappers=[("run", "wgs_moe_run")],
        extra_cuda_cflags=["-O3"] + flags,
    )


def _scratch(device, tokens: int):
    emax = tokens * 8
    jmax = 32 + emax // 64 + 8
    flags = 4864 + _SMS * emax // 2 if tokens > 384 else 4096
    zeros = lambda n, dtype: torch.zeros(n, dtype=dtype, device=device)  # noqa: E731
    return (zeros(8 + 1024 + emax + flags, torch.int32),
            zeros(emax + emax * _HD + _FIXF, torch.float32),
            zeros(2 * (emax + 8 * jmax) * _HD, torch.bfloat16))


@cache_once
def _xcode():
    return load_jit(
        "muse_spark_wgs_xcode",
        cuda_files=["muse_spark_wgs/wgs_moe.cuh"],
        cuda_wrappers=[("pack", "wgs_pack")],
        extra_cuda_cflags=["-O3", "-DMUSE_WGS_XCODE"],
    )


def warmup() -> None:
    if "warm" in _STATE:
        return
    builds = [functools.partial(_module, kind) for _, kind in _BUILDS] + [_xcode]
    with concurrent.futures.ThreadPoolExecutor(len(builds)) as pool:
        for future in [pool.submit(build) for build in builds]:
            future.result()
    muse_spark_chord.warmup()
    _STATE["warm"] = True


def _try_warmup() -> bool:
    if "build_ok" not in _STATE:
        try:
            warmup()
            _STATE["build_ok"] = True
        except Exception as e:
            logger.warning("WGS MoE build failed; keeping the Marlin path: %s", e)
            _STATE["build_ok"] = False
    return _STATE["build_ok"]


def normal_scale_codes(layer) -> bool:
    for scale in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        codes = scale.view(torch.uint8)
        if bool(((codes < 0x08) | (codes > 0x7E)).any()):
            return False
    return True


def supported(layer, *, post_norm_weight_first: bool, post_norm_eps: float) -> bool:
    w13 = layer.gate_up_proj_weight_scale
    if not (
        post_norm_weight_first
        and post_norm_eps == POST_NORM_EPS
        and layer.moe_runner_config.is_gated
        and muse_spark_chord.is_supported(w13.device)
        and layer.num_local_experts == 32
        and layer.top_k == 8
        and layer.hidden_size == _HD
        and layer.intermediate_size_per_partition == _HD
    ):
        return False
    if not normal_scale_codes(layer):
        return False
    return _try_warmup()


def _shared(device):
    st = _STATE.get(device)
    if st is None:
        st = _STATE[device] = {
            "scratch": _scratch(device, 384),
            "scratch_wide": _scratch(device, MMAX),
            "chord": muse_spark_chord.wgs_ready(device),
            "none": torch.empty(0, dtype=torch.int32, device=device),
        }
    return st


@torch.no_grad()
def prepare(layer) -> None:
    device = layer.gate_up_proj.device
    warmup()
    _shared(device)
    xcode = _xcode()
    wa = torch.empty(32 * 32 * _PIECES, dtype=torch.uint8, device=device)
    wb = torch.empty(32 * 16 * _PIECES, dtype=torch.uint8, device=device)
    xcode.pack(layer.gate_up_proj.contiguous(), layer.gate_up_proj_weight_scale.view(torch.uint8).contiguous(), wa, 1)
    xcode.pack(layer.down_proj.contiguous(), layer.down_proj_weight_scale.view(torch.uint8).contiguous(), wb, 0)
    gs13 = layer.gate_up_proj_weight_scale_2
    gs13 = (gs13[:, 0] if gs13.dim() == 2 else gs13).float()
    gs2 = layer.down_proj_weight_scale_2.float()
    bf16 = lambda t: t.to(torch.bfloat16).float().contiguous()  # noqa: E731
    layer.wgs_bank = (wa, wb, bf16(gs13), bf16(gs2))
    layer.wgs_balance = layer.wgs_peer_banks = layer.wgs_place = None
    layer.chord_global_scales = ((gs13 * 256.0).contiguous(), (gs2 * 256.0).contiguous())


def _sums(parts) -> list:
    return [int(w.view(torch.int64).sum()) for w in parts]


class _Unfinished(RuntimeError):
    pass


def _finish(seconds: float) -> None:
    done = torch.cuda.Event()
    done.record()
    deadline = time.monotonic() + seconds
    while not done.query():
        if time.monotonic() > deadline:
            raise _Unfinished("a test pull did not finish in %.0f s" % seconds)
        time.sleep(0.001)


def _check_peers(device, uuids) -> None:
    visible = {str(torch.cuda.get_device_properties(i).uuid): i for i in range(torch.cuda.device_count())}
    for r, uuid in enumerate(uuids):
        index = visible.get(uuid)
        if index is None:
            raise RuntimeError("rank %d's GPU is not visible here" % r)
        if index != device.index and not torch.cuda.can_device_access_peer(device, index):
            raise RuntimeError("no peer access to rank %d's GPU" % r)


@torch.no_grad()
def share(layers, group) -> str:
    from sglang.kernels.ops.communication.all_reduce import IPCManager
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    tic, rank, world, count = time.perf_counter(), layers[0].local_expert_offset // 32, group.world_size, len(layers)

    def agree(why, payload=None):
        got = [None] * world
        torch.distributed.all_gather_object(got, (rank, why, payload), group=group.cpu_group)
        bad = ["rank %d: %s" % (r, w) for r, w, _ in got if w]
        if sorted(r for r, _, _ in got) != list(range(world)):
            bad.append("EP ranks are not 0..%d" % (world - 1))
        return (bad[0] if bad else None), {r: p for r, _, p in got}

    _, ready = agree(None, [x.wgs_bank is not None for x in layers])
    layers = [x for i, x in enumerate(layers) if all(len(m) == count and m[i] for m in ready.values())]
    why = payload = ipc = None
    running = False
    try:
        if not layers:
            raise RuntimeError("no layer has WGS copies on every rank")
        device = layers[0].wgs_bank[0].device
        if device.index != torch.cuda.current_device():
            raise RuntimeError("the WGS copies are not on this rank's current device")
        if muse_spark_chord._wgs_module(1) is None:
            raise RuntimeError("the replica GEMM did not build")
        if not _shared(device)["chord"]:
            raise RuntimeError("Chord does not run on the WGS copies")
        banks = [b for x in layers for b in x.wgs_bank[:2]]
        if is_vmm_pointer(banks[0].data_ptr()):
            raise RuntimeError("the WGS copies are VMM memory (expandable segments); CUDA IPC needs cudaMalloc memory")
        wa, wb = layers[0].wgs_bank[:2]
        slot = torch.empty((wa.numel() + wb.numel()) // 32, dtype=torch.uint8, device=device)
        ipc = IPCManager()
        handles = [(list(h), int(offset)) for h, offset in ipc.batch_get_handles([b.data_ptr() for b in banks])]
        sums = [_sums(w[: w.numel() // 32] for w in layers[i].wgs_bank[:2]) for i in (0, -1)]
        payload = (str(torch.cuda.get_device_properties(device).uuid), handles,
                   [torch.stack(x.chord_global_scales).cpu() for x in layers], sums)
    except Exception as e:
        why = repr(e)
    why, got = agree(why, payload)
    if why is None:
        try:
            _check_peers(device, [got[r][0] for r in range(world)])
            with torch.cuda.device(device):
                ptrs = [[b.data_ptr() for b in banks] if r == rank else list(ipc.batch_open_handles(got[r][1]))
                        for r in range(world)]
            tables = []
            for i, x in enumerate(layers):
                replica = torch.zeros(2, 33, dtype=torch.float32, device=device)
                replica[:, :32] = torch.stack(x.chord_global_scales)
                peers = [p[2 * i: 2 * i + 2] for p in ptrs]
                scales = torch.cat([got[r][2][i] for r in range(world)], 1).to(device)
                tables.append((torch.tensor(peers, dtype=torch.int64, device=device), scales, replica, slot))
            for peer in (r for r in range(world) if r != rank):
                for j, i in enumerate((0, len(layers) - 1)):
                    plan = torch.tensor([32 * peer, rank, 0, 1] + [-1, 0, 0, 0] * (muse_spark_chord.BALANCE_MOVES - 1),
                                        dtype=torch.int32, device=device)
                    slot.zero_()
                    muse_spark_chord.pull(plan, tables[i][0], slot, rank, wa, wb)
                    _finish(60.0)
                    if _sums((slot[: wa.numel() // 32], slot[wa.numel() // 32:])) != got[peer][3][j]:
                        raise RuntimeError("a test pull from rank %d read wrong bytes" % peer)
        except Exception as e:
            why, running = repr(e), isinstance(e, _Unfinished)
        why, _ = agree(why)
    if why is None:
        for x, table in zip(layers, tables):
            x.wgs_balance, x.wgs_peer_banks = table, ipc
        status = "on in %d of %d layers" % (len(layers), count)
    else:
        status = "off (%s)" % why
        try:
            if running:
                _STATE.setdefault("unclosed", []).append(ipc)
            elif ipc is not None:
                ipc.destroy()
        except Exception as e:
            status += "; closing the IPC handles failed: %r" % (e,)
    status += ", set-up %.0f ms" % ((time.perf_counter() - tic) * 1e3)
    (logger.info if why is None else logger.warning)("MoE EP balancing %s", status)
    _STATE["balance"] = status
    return status


def chord_takes(layer, tokens: int) -> bool:
    bank = getattr(layer, "wgs_bank", None)
    return bank is not None and tokens >= CHORD_TOKENS and _shared(bank[0].device)["chord"]


REBALANCE_SWAPS = 4


@triton.jit
def _copy_words(SRC, DST, WORDS, B: tl.constexpr):
    j = tl.program_id(1)
    src = tl.load(SRC + j).to(tl.pointer_type(tl.int64))
    dst = tl.load(DST + j).to(tl.pointer_type(tl.int64))
    n = tl.load(WORDS + j)
    for i in range(tl.program_id(0) * B, n, tl.num_programs(0) * B):
        offs = i + tl.arange(0, B)
        tl.store(dst + offs, tl.load(src + offs, offs < n), offs < n)


def _swaps(counts: torch.Tensor, place: torch.Tensor, ranks: int, threshold: int) -> torch.Tensor:
    place = place.clone()
    layers, experts = place.shape
    local = experts // ranks
    rows = torch.arange(layers)
    for _ in range(REBALANCE_SWAPS):
        load = counts.gather(1, place).view(layers, ranks, local)
        total = load.sum(2)
        hi, lo = total.argmax(1), total.argmin(1)
        high, low = total[rows, hi][:, None, None], total[rows, lo][:, None, None]
        d = load[rows, hi][:, :, None] - load[rows, lo][:, None, :]
        gain = (high - torch.maximum(high - d, low + d)).view(layers, -1)
        k = gain.argmax(1)
        go = ((gain[rows, k] >= threshold) & (hi != lo)).nonzero().flatten()
        a, b = hi[go] * local + k[go] // local, lo[go] * local + k[go] % local
        place[go, a], place[go, b] = place[go, b], place[go, a]
    return place


class Rebalancer:
    def __init__(self, layers, group, interval: int, min_skew: float = 1.0):
        self.layers, self.group, self.interval, self.min_skew = list(layers), group, interval, min_skew
        world = group.world_size
        self.rank = self.layers[0].local_expert_offset // 32
        device = self.layers[0].wgs_bank[0].device
        experts = 32 * world
        assert experts <= 256, "the kernel's hit mask holds 256 expert ids"
        n = len(self.layers)
        self.remap = torch.arange(experts, dtype=torch.int32, device=device).repeat(n, 1)
        self.hits = torch.zeros(n, experts, dtype=torch.int32, device=device)
        for i, x in enumerate(self.layers):
            x.wgs_place = (self.remap[i], self.hits[i])
        self.place = torch.arange(experts).repeat(n, 1)
        self.counts = torch.zeros(n, experts, dtype=torch.int64)
        self.calls = self.forwards = self.moved = self.idle = self.held = 0
        local = torch.stack([torch.stack([x.wgs_bank[2], x.wgs_bank[3], *x.chord_global_scales]) for x in self.layers])
        got = [None] * world
        torch.distributed.all_gather_object(got, (self.rank, local.cpu()), group=group.cpu_group)
        got = dict(got)
        self.scales = torch.cat([got[r] for r in range(world)], 2).to(device)
        self.addrs = [x.wgs_balance[0].tolist() for x in self.layers]
        self.bytes = (self.layers[0].wgs_bank[0].numel() // 32, self.layers[0].wgs_bank[1].numel() // 32)
        self.staging = torch.empty(REBALANCE_SWAPS, sum(self.bytes), dtype=torch.uint8, device=device)
        self.flag = torch.zeros(1, dtype=torch.int32, device=device)
        logger.info("MoE EP rebalancing every %d forwards in %d layers, min skew %g", interval, n, min_skew)

    def _copy(self, jobs, at: int, n: int) -> None:
        if n:
            _copy_words[(64, n)](jobs[0, at: at + n], jobs[1, at: at + n], jobs[2, at: at + n], 4096, num_warps=8)

    def _barrier(self) -> None:
        torch.distributed.all_reduce(self.flag, group=self.group.device_group)

    @torch.no_grad()
    def step(self) -> None:
        if self.interval <= 0:
            return
        if any(x.wgs_place is None for x in self.layers):
            self.interval = 0
            return
        self.forwards += 1
        if self.forwards % self.interval:
            return
        tic = time.perf_counter()
        hits = self.hits.to(torch.int64)
        self.hits.zero_()
        torch.distributed.all_reduce(hits, group=self.group.device_group)
        self.counts = self.counts // 2 + hits.cpu()
        self.calls = self.calls // 2 + self.interval * self.group.world_size
        new = _swaps(self.counts, self.place, self.group.world_size, max(1, self.calls // 16))
        if self.min_skew > 1:
            load = self.counts.gather(1, self.place).view(len(self.layers), self.group.world_size, -1).sum(2)
            even = load.max(1).values.double() <= self.min_skew * load.double().mean(1)
            self.held += int((even & (new != self.place).any(1)).sum())
            new[even] = self.place[even]
        if torch.equal(new, self.place):
            self.idle += 1
            return
        layers = int((new != self.place).any(1).sum())
        moved = self._move(new)
        loads = [self.counts.gather(1, p).view(len(self.layers), self.group.world_size, -1).sum(2) for p in (self.place, new)]
        self.place = new
        self.moved += moved
        logger.info("MoE EP rebalance: %d experts in (%d layers), %d in all; slowest-rank hits / mean %.3f -> %.3f; %.1f ms; since the last: %d rounds without moves, %d layer moves held by min skew",
                    moved, layers, self.moved, *(float(x.max(1).values.sum() / x.float().mean(1).sum().clamp(min=1)) for x in loads),
                    (time.perf_counter() - tic) * 1e3, self.idle, self.held)
        self.idle = self.held = 0

    def _transfers(self, new: torch.Tensor) -> list:
        lo, (b13, b2), plan = self.rank * 32, self.bytes, []
        stage0, step = self.staging.data_ptr(), self.staging.stride(0)
        for i, (n, o) in enumerate(zip(new.tolist(), self.place.tolist())):
            if n == o:
                continue
            x, where = self.layers[i], {e: s for s, e in enumerate(o)}
            pulls, puts = [], []
            for k, q in enumerate(q for q in range(lo, lo + 32) if n[q] != o[q]):
                owner, slot = divmod(where[n[q]], 32)
                stage = stage0 + k * step
                pulls += [(self.addrs[i][owner][0] + slot * b13, stage, b13 // 8),
                          (self.addrs[i][owner][1] + slot * b2, stage + b13, b2 // 8)]
                puts += [(stage, x.wgs_bank[0].data_ptr() + (q - lo) * b13, b13 // 8),
                         (stage + b13, x.wgs_bank[1].data_ptr() + (q - lo) * b2, b2 // 8)]
            plan.append((i, pulls, puts))
        return plan

    def _upload(self, t: torch.Tensor) -> torch.Tensor:
        return t.pin_memory().to(self.flag.device, non_blocking=True)

    def _set_tables(self, new: torch.Tensor, changed: list) -> None:
        lo = self.rank * 32
        slots = torch.arange(new.shape[1]).expand_as(new).contiguous()
        tables = self._upload(torch.stack([torch.empty_like(new).scatter_(1, new, slots), new]).to(torch.int32))
        self.remap.copy_(tables[0])
        scales = self.scales.gather(2, tables[1].long()[:, None, :].expand(-1, 4, -1))
        for i in changed:
            x, own = self.layers[i], scales[i, :, lo: lo + 32]
            for dst, src in zip((*x.wgs_bank[2:4], *x.chord_global_scales), own):
                dst.copy_(src)
            if x.wgs_balance is not None:
                x.wgs_balance[1].copy_(scales[i, 2:])
                x.wgs_balance[2][:, :32].copy_(own[2:])

    def _move(self, new: torch.Tensor) -> int:
        plan = self._transfers(new)
        jobs = [j for _, pulls, puts in plan for j in pulls + puts]
        table = self._upload(torch.tensor(jobs, dtype=torch.int64).view(-1, 3).t().contiguous()) if jobs else None
        at = 0
        for _, pulls, puts in plan:
            self._copy(table, at, len(pulls))
            self._barrier()
            self._copy(table, at + len(pulls), len(puts))
            at += len(pulls) + len(puts)
        self._set_tables(new, [i for i, _, _ in plan])
        self._barrier()
        return sum(len(puts) // 2 for _, _, puts in plan)


def experts(layer, hidden_states, topk_scores, topk_ids):
    norm = layer._post_expert_norm_weight
    assert (
        norm is not None
        and layer._post_expert_norm_weight_first
        and layer._post_expert_norm_eps == POST_NORM_EPS
        and topk_ids.shape[1] == 8
        and hidden_states.dtype == torch.bfloat16
    ), "WGS experts need a weight-first post-expert norm (eps 1e-8), top-8 and BF16"
    st = _shared(hidden_states.device)
    x = hidden_states.contiguous()
    weights = topk_scores.to(torch.float32).contiguous()
    peer_input = getattr(layer, "wgs_peer_input_now", None)
    t = x.shape[0] if peer_input is None else peer_input[2]
    wa, wb, gsa, gsb = layer.wgs_bank
    place = getattr(layer, "wgs_place", None)
    if t >= CHORD_TOKENS and st["chord"]:
        return muse_spark_chord.muse_spark_chord_experts_wgs(
            hidden_states=x,
            topk_ids=(topk_ids if place is None else place[0][topk_ids]).contiguous(),
            topk_weights=weights,
            w13=wa,
            w13_global_scale=layer.chord_global_scales[0],
            w2=wb,
            w2_global_scale=layer.chord_global_scales[1],
            norm_weight=norm,
            norm_eps=layer._post_expert_norm_eps,
            local_expert_offset=layer.local_expert_offset,
            balance=getattr(layer, "wgs_balance_now", None),
            peer_input=peer_input,
            peer_output=getattr(layer, "wgs_peer_output_now", None),
        )
    assert peer_input is None and getattr(layer, "wgs_peer_output_now", None) is None, "needs Chord (chord_takes)"
    ids = topk_ids.to(torch.int32).contiguous()
    remap, hits = place if place is not None else (st["none"], st["none"])
    out = torch.empty((t, _HD), dtype=torch.bfloat16, device=x.device)
    step = -(-t // -(-t // MMAX)) if t else 0
    rows = getattr(layer, "wgs_rows_now", None)
    rows = rows.view(1) if rows is not None and rows.dtype == torch.int32 and step == t else st["none"]
    for t0 in range(0, t, step or 1):
        t1 = min(t, t0 + step)
        kind = next(k for m, k in _BUILDS if t1 - t0 <= m)
        _module(kind).run(
            x[t0:t1], ids[t0:t1], weights[t0:t1], out[t0:t1], wa, wb, gsa, gsb, norm,
            *st["scratch_wide" if kind == 3 else "scratch"], layer.local_expert_offset, 32, _SMS, remap, hits, rows,
        )
    return out


__all__ = ["CHORD_TOKENS", "MMAX", "POST_NORM_EPS", "Rebalancer", "experts", "normal_scale_codes", "prepare", "supported", "warmup"]
