import logging
from typing import Callable, List, Optional, Sequence, Tuple
import torch
from sglang.srt.layers.muse_spark_opt import sp_prefill as sp
logger = logging.getLogger(__name__)
ENABLED = False
MIN_TOKENS = 8192
BLOCKS = 2
class Handle:
    def __init__(self, result: torch.Tensor, event=None) -> None:
        self._result = result
        self._event = event
    def wait(self) -> torch.Tensor:
        if self._event is not None:
            torch.cuda.current_stream().wait_event(self._event)
        return self._result
class SyncComm:
    def gather(self, shards: sp.Shards, shard: torch.Tensor) -> Handle:
        return Handle(shards.gather(shard))
    def reduce_scatter(self, shards: sp.Shards, partial: torch.Tensor) -> Handle:
        return Handle(shards.reduce_scatter(partial))
class CommStream(SyncComm):
    def __init__(self) -> None:
        self._stream = torch.cuda.Stream(priority=-1)
    def gather(self, shards: sp.Shards, shard: torch.Tensor) -> Handle:
        shard = shard.contiguous()
        out = shard.new_empty((shards.padded, *shard.shape[1:]))
        return self._launch(lambda: shards.group.all_gather_into_tensor(out, shard), (shard, out), out[: shards.tokens])
    def reduce_scatter(self, shards: sp.Shards, partial: torch.Tensor) -> Handle:
        partial = shards.pad(partial).contiguous() if partial.shape[0] == shards.tokens else partial.contiguous()
        out = partial.new_empty((shards.rows, *partial.shape[1:]))
        return self._launch(lambda: shards.group.reduce_scatter_tensor(out, partial), (partial, out), out)
    def _launch(self, op: Callable[[], None], tensors: Sequence[torch.Tensor], result: torch.Tensor) -> Handle:
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
        self._stream.wait_event(ready)
        with torch.cuda.stream(self._stream):
            op()
            done = torch.cuda.Event()
            done.record(self._stream)
        for tensor in tensors:
            tensor.record_stream(self._stream)
        return Handle(result, done)
class Blocks:
    def __init__(self, *, group, tokens: int, count: int) -> None:
        edges = [tokens * i // count for i in range(count + 1)]
        self.ranges = list(zip(edges[:-1], edges[1:]))
        self.shards = [sp.Shards(group=group, tokens=end - start) for start, end in self.ranges]
    def __len__(self) -> int:
        return len(self.ranges)
    def rows(self, x: torch.Tensor, block: int) -> torch.Tensor:
        start, end = self.ranges[block]
        return x[start:end]
    def gather(self, comm: "SyncComm", shards_by_block: Sequence[torch.Tensor]) -> torch.Tensor:
        handles = [comm.gather(s, x) for s, x in zip(self.shards, shards_by_block)]
        return torch.cat([handle.wait() for handle in handles])
def _moe_blocks(layer, streams, scattered, *, blocks: Blocks, comm: SyncComm, gemm, split_router, capture):
    moe = layer.mlp
    sent = []
    for b, shards in enumerate(blocks.shards):
        ffn_input, streams[b], router_input = sp.attention_boundary(layer, streams[b], scattered[b].wait(), split_router)
        expert_input, scores, ids = sp.moe_prepare(
            moe, ffn_input=ffn_input, router_input=router_input, gemm=gemm, split_router=split_router
        )
        routing = comm.gather(shards, sp.pack_routing(scores, ids))
        sent.append((comm.gather(shards, expert_input), routing, scores.dtype, ids.dtype))
    reduced, ids_by_block = [], []
    for b, (expert_input, routing, scores_dtype, ids_dtype) in enumerate(sent):
        scores_full, ids_full = sp.unpack_routing(
            routing.wait(), top_k=moe.top_k, scores_dtype=scores_dtype, ids_dtype=ids_dtype
        )
        output = sp.moe_experts(moe, full_input=expert_input.wait(), scores_full=scores_full, ids_full=ids_full)
        reduced.append(comm.reduce_scatter(blocks.shards[b], output))
        ids_by_block.append(ids_full)
    capture(moe.layer_idx, ids_by_block)
    return lambda b: sp.moe_finish(moe, reduced[b].wait(), gemm)
def _dense_blocks(layer, streams, scattered, *, blocks: Blocks, comm: SyncComm, split_router):
    reduced = []
    for b, shards in enumerate(blocks.shards):
        ffn_input, streams[b], _ = sp.attention_boundary(layer, streams[b], scattered[b].wait(), split_router)
        full_input = comm.gather(shards, ffn_input).wait()
        reduced.append(comm.reduce_scatter(shards, sp.dense_partial(layer.mlp, full_input=full_input, shards=shards)))
    return lambda b: reduced[b].wait()
def layer_forward(
    layer,
    *,
    positions,
    streams: List[torch.Tensor],
    pending: List[Handle],
    forward_batch,
    blocks: Blocks,
    comm: SyncComm,
    gemm: Callable,
    split_router: Callable[[int], bool],
    capture: Callable[[int, List[torch.Tensor]], None],
) -> Optional[List[Handle]]:
    attn = layer.self_attn
    qkv = torch.cat([attn.qkv_proj(handle.wait())[0] for handle in pending])
    gated = attn.gated_attention(positions, qkv, forward_batch)
    scattered = [
        comm.reduce_scatter(shards, sp.o_proj_partial(attn, blocks.rows(gated, b), shards))
        for b, shards in enumerate(blocks.shards)
    ]
    if layer.is_moe_layer:
        finish = _moe_blocks(
            layer, streams, scattered, blocks=blocks, comm=comm, gemm=gemm, split_router=split_router, capture=capture
        )
    else:
        finish = _dense_blocks(layer, streams, scattered, blocks=blocks, comm=comm, split_router=split_router)
    gathered = []
    for b, shards in enumerate(blocks.shards):
        streams[b], next_attn_input = sp.ffn_boundary(layer, streams[b], finish(b))
        if next_attn_input is not None:
            gathered.append(comm.gather(shards, next_attn_input))
    return gathered or None
def forward(
    *,
    layers,
    norm,
    hidden_states,
    positions,
    forward_batch,
    residual_dtype: torch.dtype,
    operator_dtype: torch.dtype,
    layers_to_capture: Sequence[int],
    group,
    comm: SyncComm,
    gemm: Callable,
    split_router: Callable[[int], bool],
    capture: Callable[[int, List[torch.Tensor]], None],
    count: int = BLOCKS,
):
    blocks = Blocks(group=group, tokens=hidden_states.shape[0], count=count)
    streams = [
        shards.take(blocks.rows(hidden_states, b)).to(residual_dtype) for b, shards in enumerate(blocks.shards)
    ]
    pending = [
        comm.gather(shards, layers[0].self_attn_input_norm(streams[b])) for b, shards in enumerate(blocks.shards)
    ]
    aux_hidden_states: List[torch.Tensor] = []
    for layer_idx, layer in enumerate(layers):
        pending = layer_forward(
            layer,
            positions=positions,
            streams=streams,
            pending=pending,
            forward_batch=forward_batch,
            blocks=blocks,
            comm=comm,
            gemm=gemm,
            split_router=split_router,
            capture=capture,
        )
        if layer_idx in layers_to_capture:
            aux_hidden_states.append(blocks.gather(comm, [s.to(operator_dtype) for s in streams]))
    hidden_states = blocks.gather(comm, [norm(s.to(operator_dtype)).to(operator_dtype) for s in streams])
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states
def self_test(group, device, comm: Optional[SyncComm], build_error: Optional[Exception] = None) -> None:
    from sglang.srt.layers.muse_spark_opt import component
    rank = group.rank_in_group
    def prepare():
        if build_error is not None or comm is None:
            raise build_error or RuntimeError("no side-stream communicator")
        cases = []
        for b, shards in enumerate(Blocks(group=group, tokens=4099, count=BLOCKS).shards):
            base = torch.arange(shards.tokens * 8, dtype=torch.float32, device=device).view(shards.tokens, 8) + b
            want = shards.pad(base)[rank * shards.rows : (rank + 1) * shards.rows] * (group.world_size * (group.world_size + 1) // 2)
            cases.append((b, shards, base, shards.take(base), base * (rank + 1), torch.ones(256, 256, device=device), want))
        return cases
    def collectives(cases):
        results = []
        for _, shards, _, local, partial, busy, _ in cases:
            gather = comm.gather(shards, local)
            scatter = comm.reduce_scatter(shards, partial)
            busy = busy @ busy
            results.append((gather.wait(), scatter.wait(), busy))
        return results
    def compare(cases, results):
        problems = []
        for (b, _, base, _, _, _, want), (gathered, scattered, busy) in zip(cases, results):
            if not torch.equal(gathered, base):
                problems.append(f"async gather differs from the input at block {b}")
            if not torch.equal(scattered, want):
                problems.append(f"async reduce-scatter differs from the sum at block {b}")
            if not torch.isfinite(busy).all():
                problems.append("compute next to the collectives failed")
        if problems:
            raise AssertionError("; ".join(problems))
    component.run_phases(prepare=prepare, collectives=collectives, compare=compare)
