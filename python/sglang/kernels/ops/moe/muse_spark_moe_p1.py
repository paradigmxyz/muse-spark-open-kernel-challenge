from __future__ import annotations
import logging
from typing import Optional
import torch
from sglang.kernels.jit.utils import cache_once, get_activation_cuda_cflags, load_jit
_W0 = []
_CHECKED = []
_TRIP = {}
_SAFE = {}
NUM_EXPERTS = 32
BLOCK_TOKENS = 128
@cache_once
def _jit_module():
    return load_jit(
        "muse_spark_moe_p1",
        cuda_files=["muse_spark/moe_p1_wgmma.cuh"],
        cuda_wrappers=[("run", "sglang::muse_moe_p1::MuseMoeP1::run")],
        extra_cuda_cflags=["-O3", *get_activation_cuda_cflags()],
    )
def is_supported(layer) -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability(layer.w13_weight.device) == (9, 0)
        and layer.num_local_experts == NUM_EXPERTS
        and layer.hidden_size % 128 == 0
        and layer.intermediate_size_per_partition % 128 == 0
        and layer.top_k <= 16
    )
def expert_outputs(layer, x: torch.Tensor, topk_ids: torch.Tensor, out: Optional[torch.Tensor] = None,
                   compact: bool = False, ctas: int = 0):
    from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts
    num_tokens, top_k = topk_ids.shape
    ids = topk_ids.to(torch.int32)
    local_start = layer.local_expert_offset
    if layer._expert_map is not None:
        ids = _map_topk_ids_to_local_experts(ids, layer._expert_map)
        local_start = 0
    ids = ids.contiguous()
    slots = num_tokens * top_k
    rows = slots + NUM_EXPERTS * BLOCK_TOKENS
    dev = x.device
    ws = torch.empty(2 * NUM_EXPERTS + 1 + NUM_EXPERTS * slots + 4 + 2 * NUM_EXPERTS + 1, dtype=torch.int32, device=dev)
    y = torch.empty(rows, layer.hidden_size, dtype=torch.bfloat16, device=dev)
    inter = torch.empty(rows, layer.intermediate_size_per_partition, dtype=torch.bfloat16, device=dev)
    slot_rows = torch.empty(slots, dtype=torch.int32, device=dev)
    if num_tokens >= 768 and not _CHECKED and not torch.cuda.is_current_stream_capturing():
        _CHECKED.append(1)
        _w1_check(layer, x, topk_ids)
    f = _SAFE.get(dev)
    if f is None:
        f = _SAFE[dev] = torch.zeros(2, dtype=torch.int32, device=dev)
        _TRIP[dev] = [0, torch.zeros(1, dtype=torch.int32, pin_memory=True), None, False]
    f[0].copy_(f[1])
    b = (ctas | (1 << 30)) if (_W0 and ctas >= 0) else ctas
    _jit_module().run(
        x.contiguous(), ids, layer.w13_weight, layer.w13_weight_scale, layer.prefill_gs13,
        layer.w2_weight, layer.w2_weight_scale, layer.prefill_gs2, ws, y, inter, y, slot_rows, f, local_start, b,
    )
    if not torch.cuda.is_current_stream_capturing():
        _trip_poll(f, dev)
    if compact:
        return y, slot_rows.view(num_tokens, top_k)
    full = out if out is not None else torch.empty(slots, layer.hidden_size, dtype=torch.bfloat16, device=dev)
    full = full.view(slots, layer.hidden_size)
    full.zero_()
    live = slot_rows >= 0
    full[live] = y[slot_rows[live].long()]
    local = torch.where(slot_rows.view(num_tokens, top_k) >= 0, ids - local_start, torch.full_like(ids, -1))
    return full.view(num_tokens, top_k, layer.hidden_size), local
def _w1_check(layer, x, ids) -> None:
    sets, note = [ids], ""
    try:
        from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts as lmap
        n, m, d = len(x), layer._expert_map, x.device
        g = torch.arange(layer.global_num_experts, device=d).int()
        g = lmap(g[None], m)[0] if m is not None else g - layer.local_expert_offset
        e = torch.argsort(torch.where(g < 0, 99, g))
        i, lo = torch.arange(n, device=d)[:, None], torch.tensor([n, 20, 50, 100] + [n] * 4, device=d)
        a, b = e[[0, 1, 3, 5, 7, 8, 9, 10]], e[[0, 2, 4, 6, 7, 8, 9, 10]]
        sets.append(torch.where(i < lo, a, b)[:, : layer.top_k].int())
    except Exception:  # noqa: BLE001
        note = ", batch only"
    def check(bit):
        ok, ref = True, None
        for s in sets:
            c1, r1 = expert_outputs(layer, x, s, compact=True, ctas=bit)
            c0, r0 = expert_outputs(layer, x, s, compact=True, ctas=1 << 30)
            ok &= _same(c1, r1, c0, r0)
            ref = ref or (s, c0, r0)
        f = _SAFE[x.device]
        ok &= not int(f[1])
        s, c0, r0 = ref
        for force in (1 << 29, 1 << 28):
            c2, r2 = expert_outputs(layer, x, s, compact=True, ctas=bit | force)
            ok &= bool(f[1]) and _same(c2, r2, c0, r0)
            f.zero_()
        return ok
    try:
        ok = check(0)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning("P1 depth-2 check", exc_info=True)
        _SAFE[x.device].zero_()
        ok = False
    if not ok:
        _W0.append(1)
    from sglang.srt.layers.muse_spark import muse_spark_xray
    muse_spark_xray.record("p1-w1", f"on + bounded waits + lean decode (bitwise vs depth 1{note})" if ok else "OFF: depth-1 loop")
    muse_spark_xray.record("p1-trips", "0 at boot check (host polls every 256 eager calls)")
def _same(c1, r1, c0, r0) -> bool:
    v = r1 >= 0
    return torch.equal(v, r0 >= 0) and torch.equal(c1[r1[v].long()], c0[r0[v].long()])
def refresh_xray() -> None:
    from sglang.srt.layers.muse_spark import muse_spark_xray
    try:
        n = sum(bool(t[3]) or bool(int(_SAFE[d][1])) for d, t in _TRIP.items())
        muse_spark_xray.record("p1-trips", f"{n} of {len(_TRIP)} devices on depth 1")
    except Exception as e:  # noqa: BLE001
        muse_spark_xray.record("p1-trips", f"read error {type(e).__name__}")
def _trip_poll(f, dev) -> None:
    s = _TRIP[dev]
    if s[3]:
        return
    s[0] += 1
    if s[2] is not None:
        if s[2].query():
            s[2] = None
            if s[1].numpy()[0]:
                s[3] = True
                logging.getLogger(__name__).warning("Muse P1 depth 2 timed out on %s: depth 1 from now |end", dev)
                from sglang.srt.layers.muse_spark import muse_spark_xray
                muse_spark_xray.record("p1-trips", f"tripped on {dev} after {s[0]} eager calls: depth 1 from now")
    elif s[0] % 256 == 0:
        s[1].copy_(f[1:], non_blocking=True)
        s[2] = torch.cuda.Event()
        s[2].record()
