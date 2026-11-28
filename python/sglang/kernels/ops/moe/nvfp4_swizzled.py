# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""Host side of the SM90 NVFP4 MoE engine (nvfp4_swizzled.cuh). At load it repacks Marlin-format expert weights into
WGMMA fragment order (the same E2M1 codes and E4M3 scales); between forwards it can exchange whole experts between
ranks, planned from counted routes; per forward it runs route, W13, W2 and the weighted finalize. Numerics: the Marlin
path's BF16 operands and roundings, FP32 sums in another order. Layers outside supported_layout(), other MoE backends
and GPUs other than SM90 keep the Marlin path."""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist
import triton as tr
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.moe.nvfp4_mma import mma_include_path


@cache_once
def _native(engine, *exports):
    name = f"nvfp4_{engine}"
    return load_jit(
        name,
        cuda_files=[f"gemm/{name}.cuh"],
        extra_include_paths=[mma_include_path()],
        cuda_wrappers=[
            (entry, f"sglang::{name}::Engine::{entry}") for entry in exports
        ],
    )


_SINGLE_PASS_TILE = 128
_MAX_TILE = 160
_WINDOWS, ROUTE_CLOSED = 4, 2**31 - 1


def tile_for_load(routes_per_expert):
    """Token rows of the wide engine's expert tiles (32, 64, 128 or 160)."""
    tile = 32
    while (
        3 if tile == 32 else 2 if tile == 64 else 1
    ) * tile**2 < _SINGLE_PASS_TILE * routes_per_expert:
        tile *= 2
    return min(tile, _MAX_TILE)


_WEIGHT_NAMES = ("w13_weight", "w13_weight_scale", "w13_weight_scale_2")
_WEIGHT_NAMES += tuple(name.replace("w13", "w2") for name in _WEIGHT_NAMES)


def whole_world():
    """The engine's collectives run on the default group: only when it is the tensor-parallel
    group (a launch-time fact, equal on every rank); otherwise every rank keeps the default homes."""
    from sglang.srt.runtime_context import get_parallel

    return (
        dist.is_available()
        and dist.is_initialized()
        and (get_parallel().tp_group.world_size == dist.get_world_size())
    )


def prepare_layer(layer):
    """Repacks the experts in place."""
    if not supported_scales(
        layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    ):
        raise ValueError("Scale range cannot use the compact representation")
    e_local, g_total = layer.gate_up_proj.shape[0], layer.global_num_experts
    device = layer.gate_up_proj.device
    aligned = False
    if whole_world():
        flag = dist.get_world_size() * e_local == g_total
        flag &= layer.local_expert_offset == dist.get_rank() * e_local
        flag = torch.tensor([int(flag)], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        aligned = bool(flag.item())
        if aligned and not getattr(prepare_layer, "warm", False):
            x = torch.zeros(dist.get_world_size(), dtype=torch.long, device=device)
            dist.all_to_all_single(torch.empty_like(x), x)
            prepare_layer.warm = True
    torch.cuda.empty_cache()
    for native, alias in (("gate_up_proj", "w13"), ("down_proj", "w2")):
        weight = getattr(layer, native + "_weight_scale_2").detach()
        assert weight.shape == (e_local, 2)[: 1 + (alias == "w13")]
        code, scale = pack_weight(
            getattr(layer, native),
            getattr(layer, native + "_weight_scale"),
            alias == "w13",
        )
        gs = weight.clone()
        for suffix, value in (("", code), ("_scale", scale), ("_scale_2", gs)):
            param = torch.nn.Parameter(value, requires_grad=False)
            layer.register_parameter(alias + "_weight" + suffix, param)
        for suffix in ("", "_weight_scale", "_weight_scale_2"):
            old = getattr(layer, native + suffix, None)
            delattr(layer, native + suffix)
            if old is not None and old.is_cuda:
                old.untyped_storage().resize_(0)
        del code, scale, gs, old, weight
        torch.cuda.empty_cache()
    history = torch.zeros(
        _WINDOWS * g_total if aligned else 0, dtype=torch.int64, device=device
    )
    layer.register_buffer("route_history", history, persistent=False)
    if aligned:
        ids = torch.arange(g_total, dtype=torch.int32, device=device)
        layer.register_buffer("logical_to_phys", ids, persistent=False)
    layer._nvfp4_swizzled = True
    layer._nvfp4_num_local = e_local
    assert layer.w13_weight_scale_2.ndim == 2 and layer.w2_weight_scale_2.ndim == 1


def plan_exchanges(counts, routes, nranks):
    """Whole-expert exchanges from the count windows counts[w, slot]: the rank most overloaded in any window trades
    the expert pair that most lowers the summed squared rank loads (ties: rank, then slot), at most nranks times."""
    tile = tile_for_load(routes / counts.shape[1])
    w = -(-(counts * routes) // (np.maximum(counts.sum(1, keepdims=True), 1) * tile))
    s = np.arange(counts.shape[1]).reshape(nranks, -1)
    for _ in range(nranks):
        v = w[:, s]
        load = v.sum(-1)
        excess = nranks * load - load.sum(1, keepdims=True)
        for a in np.argsort(-excess.max(0), kind="stable"):
            d = v[:, a, :, None, None] - v[:, None]
            gap = (load[:, a, None] - load)[:, None, :, None]
            gain = (d * (gap - d)).sum(0)
            i, b, j = np.unravel_index(gain.argmax(), gain.shape)
            if gain[i, b, j] > 0:
                s[a, i], s[b, j] = s[b, j], s[a, i]
                break
        else:
            break
    return s.ravel().tolist()


def exchanges_exact(routes, n, nranks):
    """Whether plan_exchanges_batched equals plan_exchanges: its values are integers of size at most
    2 * windows * local * w**2 (w = ceil(routes / tile), a slot's most tiles), which float64 and int32 hold exactly."""
    w = -(-routes // tile_for_load(routes / n))
    return 2 * _WINDOWS * (n // nranks) * w * w < 2**31


def plan_exchanges_batched(counts, routes, nranks):
    """plan_exchanges for counts[layer, w, slot] on counts' device: every rank's best exchange at once (d + d.T)."""
    L, W, n = counts.shape
    local, tile = n // nranks, tile_for_load(routes / n)
    w = (
        -(-(counts * routes) // (counts.sum(-1, keepdim=True).clamp_min(1) * tile))
    ).double()
    s = torch.arange(n, device=counts.device).repeat(L, 1)
    for _ in range(nranks):
        v = w.gather(2, s[:, None].expand(-1, W, -1)).view(L, W, nranks, local)
        load = v.sum(-1)
        order = (
            (load.sum(-1, keepdim=True) - nranks * load).amin(1).argsort(stable=True)
        )
        m = (v.view(L, W, n).mT @ (load[..., None] - v).view(L, W, n)).int()
        d = m.diagonal(0, 1, 2)[..., None] - m
        gain, at = (d + d.mT).view(L, nranks, local * n).max(-1)
        ok = gain.gather(1, order) > 0
        a = order.gather(1, ok.byte().argmax(-1, keepdim=True))
        at = at.gather(1, a)
        pq = torch.cat(
            [
                p := a * local + at // n,
                torch.where(ok.any(-1, keepdim=True), at % n, p),
            ],
            1,
        )
        s.scatter_(1, pq, s.gather(1, pq.flip(1)))
    return s.tolist()


@torch.no_grad()
def place_experts(layers, chunk_tokens=None):
    """Exchanges home experts between ranks for `layers`: plan_exchanges on the counted routes at one prefill chunk
    of `chunk_tokens` tokens, or back to the default homes (expert e on rank e // local) when None."""
    if not layers:
        return 0
    maps = torch.cat([layer.logical_to_phys.long() for layer in layers])
    a = 0
    if chunk_tokens:
        seen = torch.cat([layer.route_history for layer in layers])
        dist.broadcast(seen, src=0)
        maps, a = torch.cat([seen, maps]), len(seen)
    host, c, srcs = maps.cpu().numpy(), 0, None
    shape = {(x._nvfp4_num_local, x.top_k, x.logical_to_phys.numel()) for x in layers}
    if chunk_tokens and len(shape) == 1:
        ((local, k, n),) = shape
        if exchanges_exact(chunk_tokens * k, n, n // local):
            srcs = plan_exchanges_batched(
                seen.view(-1, _WINDOWS, n), chunk_tokens * k, n // local
            )
    plans, idx = [], []
    for i, layer in enumerate(layers):
        local, n = layer._nvfp4_num_local, layer.logical_to_phys.numel()
        if srcs:
            src = srcs[i]
        elif chunk_tokens:
            counts = host[c : c + _WINDOWS * n].reshape(_WINDOWS, n)
            src = plan_exchanges(counts, chunk_tokens * layer.top_k, n // local)
        else:
            src = host[a : a + n].tolist()
        c, a = c + _WINDOWS * n, a + n
        me, ranks = layer.local_expert_offset // local, range(n // local)
        owner = [(s // local, src[s] // local) for s in range(n)]
        moved = [s for s in range(n) if src[s] != s]
        go = [[src[s] % local for s in moved if owner[s] == (r, me)] for r in ranks]
        come = [[s % local for s in moved if owner[s] == (me, r)] for r in ranks]
        plans.append((bool(moved), [*map(len, go)], [*map(len, come)], n))
        idx += sum(go, []) + sum(come, []) + src
    parts = torch.tensor(idx, device=layers[0].logical_to_phys.device).split(
        [sum(g) + sum(c) + n for _, g, c, n in plans]
    )
    got = 0
    for layer, (moved, go, come, n), part in zip(layers, plans, parts):
        if not moved:
            continue
        out, into, perm = part.split([sum(go), sum(come), n])
        got += len(into)
        fields = [getattr(layer, name) for name in _WEIGHT_NAMES]
        fields = [w.view(len(w), -1).view(torch.uint8) for w in fields]
        width = [w.shape[1] for w in fields]
        send = fields[0].new_empty(len(out), sum(width))
        for w, cols in zip(fields, send.split(width, 1)):
            torch.index_select(w, 0, out, out=cols)
        new = send.new_empty(len(into), sum(width))
        dist.all_to_all_single(new, send, come, go)
        for w, cols in zip(fields, new.split(width, 1)):
            w[into] = cols
        ids = layer.logical_to_phys
        ids.copy_(perm.argsort().int()[ids.long()])
    return got


@tr.jit
def _feature(m):
    """The intermediate feature in W13 output column m: W2's operand order (pair 4c + t of a 64-wide block holds
    pair 8t + c), so W13 writes what W2 reads with no reordering."""
    return m // 64 * 64 + m % 64 // 2 % 4 * 16 + m % 64 // 8 * 2 + m % 2


@tr.jit
def _pack(W, S, Shift, C, Q, N: tl.constexpr, K: tl.constexpr, GATE: tl.constexpr):
    """One int32 word per (expert, 64-row tile, 64-K block, lane, k16): the eight E2M1 codes of a WGMMA A fragment,
    bit-permuted so the PTX decode needs only masks and shifts. K is permuted inside each 64-K block (operand
    pair 4c + t holds K pair 8t + c; the engine stores activations the same way), so lane t's four words share block t."""
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    k16 = idx % 4
    lane = idx // 4 % 128
    kt = idx // 512 % (K // 64)
    nt = idx // (512 * (K // 64)) % (N // 64)
    e = (idx // (512 * (K // 64) * (N // 64))).to(tl.int64)
    r = nt * 64 + lane // 32 * 16 + lane % 32 // 4
    k = kt * 64 + lane % 4 * 16 + k16 * 4
    masks: tl.constexpr = (
        (0x00000040, 0x00000080, 0x00001101, 0x00008000),
        (0x00400000, 0x00800000, 0x11010000, 0x80000000),
        (0x00001001, 0x00002002, 0x00000400, 0x00202202),
        (0x10010000, 0x20222202, 0x04000000, 0x22222222),
        (0x00004404, 0x00000008, 0x00000010, 0x00000800),
        (0x44040000, 0x00080000, 0x00100000, 0x08000000),
    )
    word = tl.full((256,), 0, tl.uint32)
    for half in tl.static_range(2):
        for kh in tl.static_range(2):
            rr = r + half * 8
            if GATE:
                rr = _feature(rr // 16 * 8 + rr % 8) + (rr % 16 // 8) * (N // 2)
            packed = tl.load(W + (e * N + rr) * (K // 2) + (k + kh * 2) // 2)
            packed = packed.to(tl.uint32)
            raw_scale = tl.load(S + (e * N + rr) * (K // 16) + kt * 4 + lane % 4)
            packed = tl.where(raw_scale == 0, 0, packed)
            for nibble in tl.static_range(2):
                code = (packed >> (nibble * 4)) & 15
                if half == 1 and kh == 1:
                    word ^= (code & 7) << (12 + 16 * nibble)
                    word ^= ((code >> 3) & 1) << (21 - 16 * nibble)
                else:
                    for bit in tl.static_range(4):
                        mask = masks[half * 4 + kh * 2 + nibble][bit]
                        word ^= ((code >> bit) & 1) * mask
    tl.store(C + idx, word)
    if GATE:
        sr = _feature(r // 16 * 8 + r % 8)
        sr2 = sr + N // 2
    else:
        sr, sr2 = r, r + 8
    row = tl.where(k16 % 2 == 0, sr, sr2)
    first = S + (e * N + row) * (K // 16) + kt * 4 + k16 // 2 * 2
    bias = 8 * tl.load(Shift + e) - 64
    raw_first = tl.load(first).to(tl.int32)
    raw_second = tl.load(first + 1).to(tl.int32)
    ca = tl.where(raw_first == 0, 0, raw_first + bias)
    cb = tl.where(raw_second == 0, 0, raw_second + bias)
    si = (idx // 512) * 128 + (lane // 4) * 4 + k16
    scales = (ca << 4) | (cb << 10) | tl.load(Shift + e)
    tl.store(Q + si, scales.to(tl.uint16), lane % 4 == 0)


def scale_shift(scale):
    """Per expert: the exponent shift k (multiple of 8) that brings every nonzero E4M3 scale
    into the 6-bit compact range, and whether such a k exists."""
    b = scale.view(torch.uint8).reshape(scale.shape[0], -1)
    nz = b > 0
    lo = torch.where(nz, b, 255).amin(1).int()
    hi = torch.where(nz, b, 0).amax(1).int()
    k = ((64 - lo).clamp_min(0) + 7) // 8
    k = torch.where(nz.any(1), k, 0)
    valid = (b < 127).all(1) & ((~nz) | (b >= 8)).all(1) & (hi + 8 * k <= 127)
    return k, valid


def supported_layout(layer):
    """Whether the native engine takes the layer's shapes: Engine::route needs local x ranks
    <= 256 experts, Engine::finalize a hidden size <= 16384; at most 16 ranks."""
    local, total = layer.gate_up_proj.shape[0], layer.global_num_experts
    ranks = max(1, total // local)
    return ranks <= 16 and ranks * local <= 256 and layer.hidden_size <= 16384


def supported_scales(*scales):
    return all(
        scale.dtype == torch.float8_e4m3fn and bool(scale_shift(scale)[1].all())
        for scale in scales
    )


def pack_weight(weight, scale, gate=False):
    e, n, k2 = weight.shape
    k = 2 * k2
    c = weight.new_zeros((e, n // 64, k // 64, 512), dtype=torch.int32)
    s = weight.new_zeros((e, n // 64, k // 64, 128), dtype=torch.int16)
    shift = scale_shift(scale)[0].contiguous()
    grid = (e * (n // 64) * (k // 64) * 512 // 256,)
    source = (weight.contiguous(), scale.view(torch.uint8).contiguous(), shift)
    _pack[grid](*source, c, s, n, k, gate)
    return c, s


_SEEN = {}


def route_seen(device):
    """The count cursor of `device`: [real extend rows already counted, rows a window, the call's first counted row,
    rows to count]; window 0 or every window full: closed."""
    if device not in _SEEN:
        _SEEN[device] = torch.zeros(4, dtype=torch.int32, device=device)
    return _SEEN[device]


def _real_rows():
    """The forward context's bound on the MoE input's real rows (int32 on the GPU; captured graphs keep the static buffer their
    replay refills), or None. A scattered-input layout's bound counts one rank's dispatch shard, not the
    replicated or gathered rows this engine runs on: no bound there (every rank alike)."""
    from sglang.srt.layers.moe.utils import is_moe_input_scattered_across_dp_ranks
    from sglang.srt.model_executor import forward_context as fc

    if is_moe_input_scattered_across_dp_ranks():
        return None
    bound = (
        fc.has_forward_context() and fc.get_forward_context().moe_num_token_non_padded
    )
    bound = bound() if bound else None
    return bound if bound is not None and bound.numel() == 1 and bound.is_cuda else None


_WAVE_STEPS = 2


def return_context(layer, x, ids, plane, comm, weight):
    tp = comm.world_size
    rows, top = ids.shape
    arrival = getattr(layer, "_arrival", None)
    # Each quarter-stripe must contain whole kRouteChunk groups.
    if (
        not arrival
        or tp > 8
        or tp <= 1
        or rows % (4 * tp)
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
        or weight.shape[1] != x.shape[1]
        or layer._nvfp4_num_local > 32
        or layer._nvfp4_num_local * tp != layer.global_num_experts
        or rows * top < 8192
        or tile_for_load(rows * top / layer.global_num_experts) != 160
        or rows // (4 * tp) * top % 4096
        or arrival[1] != rows // tp
    ):
        return None
    slots = comm.return_panels(rows // 4, x.shape[1])
    if slots is not None:
        return slots, comm, plane._feed_stream, weight


def run_experts(layer, x, scores, ids, out=None, return_ctx=None):
    """Runs the wide engine on the layer's home experts. layer._arrival = (d, S, wait):
    x (aligned) holds S rows a rank, source d - w's land after wait(w): W13 in waves."""
    arrival = getattr(layer, "_arrival", None)
    local, total = layer._nvfp4_num_local, layer.global_num_experts
    start = layer.local_expert_offset
    norm, eps = layer._post_expert_norm_weight, layer._post_expert_norm_eps
    t, q = ids.shape
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    if return_ctx is None:
        res = torch.empty_like(x) if out is None else out
        if (res.shape, res.dtype, res.device) != (
            x.shape,
            x.dtype,
            x.device,
        ) or not res.is_contiguous():
            raise ValueError("Output mismatch")
        if not t:
            return res
        out = res if res.data_ptr() % 16 == 0 else torch.empty_like(x)
    exports = (
        "route",
        "project",
        "finalize",
        "feed",
        "stripe_plan",
        "stripe_fin",
        "stripe_project",
    )
    mod = _native("swizzled", *exports)
    nranks = max(1, total // local)
    load = t * q / (local * nranks)
    c13, s13, g13, c2, s2, g2 = (getattr(layer, name) for name in _WEIGHT_NAMES)
    e, inter, tile = c13.shape[0], c13.shape[1] * 32, tile_for_load(load)
    # At one route per expert, the smallest tile limits padding.
    if load <= 1:
        tile = 8
    rows = tr.cdiv(t * q, tile) * tile + min(e, t * q) * (tile - 1)
    rows = tr.cdiv(rows, tile) * tile

    def alloc(*shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=x.device)

    ids = ids.to(torch.int32).contiguous()
    scores = scores.float().contiguous()
    gathered = alloc(rows, x.shape[1], dtype=torch.bfloat16)
    mid = alloc(rows, inter, dtype=torch.bfloat16)
    schedule, counts = alloc(3 * e + 2), alloc(e)
    routes, reverse = alloc(e, t * q), alloc(t * q)
    waved = bool(arrival) and t * q >= 8192 and tile >= 128 and e <= 32 and nranks <= 8
    chunks = tr.cdiv(t * q, 4096)
    plan = alloc(256 + 256 * chunks + waved * (256 * chunks + 8 * (2 * e + 1)))
    ready = alloc(rows // tile)
    real = _real_rows() if layer.route_history.numel() else None
    history = layer.route_history if real is not None else layer.route_history[:0]
    route = (ids, routes, counts, schedule, reverse, plan, x, gathered)
    real, seen = (counts[:0],) * 2 if real is None else (real, route_seen(x.device))
    if arrival and not waved:
        for w in range(1, nranks):
            arrival[2](w)
    arrive = (arrival[0], arrival[1], _WAVE_STEPS) if waved else (-1, 0, 1)
    if return_ctx is not None:
        arrive = (arrive[0], arrive[1], -arrive[2])
    mod.route(*route, start, local, nranks, tile, history, real, seen, ready, *arrive)
    if return_ctx is not None:
        piece = t // (4 * nranks)
        bands = alloc(4, 2 * e + 1 + rows // tile)
        mod.stripe_plan(routes, counts, schedule, bands, piece * q, tile)
    if waved:
        waves = plan[-8 * (2 * e + 1) :].view(8, -1)
        for w in range(tr.cdiv(nranks, _WAVE_STEPS)):
            for step in range(
                max(1, w * _WAVE_STEPS), min(nranks, (w + 1) * _WAVE_STEPS)
            ):
                arrival[2](step)
            mod.feed(
                ids,
                routes,
                counts,
                schedule,
                reverse,
                plan,
                x,
                gathered,
                tile,
                w,
                ready,
            )
            mod.project(
                gathered,
                c13,
                s13,
                g13,
                schedule,
                counts,
                mid,
                tile,
                True,
                ready,
                waves[w],
            )
    else:
        mod.project(
            gathered,
            c13,
            s13,
            g13,
            schedule,
            counts,
            mid,
            tile,
            True,
            ready,
            counts[:0],
        )
    if return_ctx is not None:
        from sglang.srt.layers.communication.muse_spark_gemm_ag import bf16_projection

        slots, comm, side, weight = return_ctx
        main = torch.cuda.current_stream(x.device)
        reduced = x.new_empty((t // nranks, x.shape[1]))
        projected = x.new_empty((t // nranks, weight.shape[0]))
        events = []
        for i, b in enumerate(bands):
            mod.stripe_project(
                mid,
                c2,
                s2,
                g2,
                schedule,
                counts,
                gathered,
                tile,
                False,
                ready,
                b,
                comm.config.num_mc_blocks if i else 0,
            )
            if i >= len(slots):
                main.wait_event(events[i - len(slots)])
            buf_out = slots[i % len(slots)]
            mod.stripe_fin(gathered, scores, reverse, norm, buf_out, eps, i, piece)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                comm.reduce_return_panel(reduced.narrow(0, i * piece, piece), buf_out)
                events.append(side.record_event())
        for i, ev in enumerate(events):
            main.wait_event(ev)
            bf16_projection(
                reduced.narrow(0, i * piece, piece),
                weight,
                out=projected.narrow(0, i * piece, piece),
            )
        return projected
    mod.project(
        mid, c2, s2, g2, schedule, counts, gathered, tile, False, ready, counts[:0]
    )
    mod.finalize(gathered, scores, reverse, norm, out, eps)
    if out is not res:
        res.copy_(out)
    return res
