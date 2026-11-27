import logging
from typing import Callable, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F
logger = logging.getLogger(__name__)
ENABLED = False
MIN_TOKENS = 2048
TAG = "muse_spark_opt sp_prefill"
class Shards:
    def __init__(self, *, group, tokens: int) -> None:
        self.group = group
        self.world = group.world_size
        self.rank = group.rank_in_group
        self.tokens = tokens
        self.rows = -(-tokens // self.world)
        self.padded = self.rows * self.world
    def pad(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded == self.tokens:
            return x
        return F.pad(x, (0, 0) * (x.dim() - 1) + (0, self.padded - self.tokens))
    def take(self, x: torch.Tensor) -> torch.Tensor:
        if self.padded != self.tokens:
            x = torch.cat([x, x[-1:].expand(self.padded - self.tokens, *x.shape[1:])])
        return x[self.rank * self.rows : (self.rank + 1) * self.rows].contiguous()
    def gather(self, shard: torch.Tensor) -> torch.Tensor:
        out = shard.new_empty((self.padded, *shard.shape[1:]))
        self.group.all_gather_into_tensor(out, shard.contiguous())
        return out[: self.tokens]
    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        if partial.shape[0] == self.tokens:
            partial = self.pad(partial)
        out = partial.new_empty((self.rows, *partial.shape[1:]))
        self.group.reduce_scatter_tensor(out, partial.contiguous())
        return out
def attention_partial(attn, *, positions, qkv, forward_batch, shards: Shards) -> torch.Tensor:
    gated = attn.gated_attention(positions, qkv, forward_batch)
    return o_proj_partial(attn, gated, shards)
def o_proj_partial(attn, gated: torch.Tensor, shards: Shards) -> torch.Tensor:
    partial, _ = attn.o_proj(shards.pad(gated), skip_all_reduce=True)
    return partial
def dense_partial(mlp, *, full_input: torch.Tensor, shards: Shards) -> torch.Tensor:
    gate_up, _ = mlp.gate_up_proj(full_input)
    gate, up = gate_up.chunk(2, dim=-1)
    partial, _ = mlp.down_proj(shards.pad(F.silu(gate) * up), skip_all_reduce=True)
    return partial
def _router_logits(moe, *, ffn_input, router_input, split_router: Callable[[int], bool]) -> torch.Tensor:
    from sglang.srt.layers.muse_spark_opt import router
    use_split2 = (
        moe.router_in_fp32
        and split_router(ffn_input.shape[0])
        and moe.gate.weight.dtype == torch.float32
        and ffn_input.dtype in (torch.bfloat16, torch.float16)
    )
    if not use_split2 and router_input is None:
        router_input = ffn_input.float() if moe.router_in_fp32 else ffn_input
    return router.router_logits(moe.gate, ffn_input, router_input, use_split2)
def pack_routing(scores: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    return torch.cat([scores.to(torch.float32), ids.to(torch.int32).view(torch.float32)], dim=1)
def unpack_routing(full: torch.Tensor, *, top_k: int, scores_dtype, ids_dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    scores_full = full[:, :top_k].to(scores_dtype).contiguous()
    ids_full = full[:, top_k:].contiguous().view(torch.int32).to(ids_dtype)
    return scores_full, ids_full
def moe_prepare(
    moe, *, ffn_input, router_input, gemm: Callable, split_router: Callable[[int], bool]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if moe.pre_expert_proj is None:
        expert_input = ffn_input
    else:
        expert_input = gemm(ffn_input, moe.pre_expert_proj.weight, None)
    logits = _router_logits(moe, ffn_input=ffn_input, router_input=router_input, split_router=split_router)
    scores, ids, _ = moe._routing_op()(None, logits, moe.top_k, True, want_packed=True)
    if moe.pre_expert_norm is not None:
        expert_input = moe.pre_expert_norm(expert_input)
    return expert_input, scores, ids
def moe_experts(moe, *, full_input, scores_full, ids_full) -> torch.Tensor:
    experts = moe.experts
    if moe.nvfp4_checkpoint:
        return experts(
            full_input, scores_full, ids_full, experts.post_expert_norm, pre_expert_norm=None, packed_topk_ids=None
        )
    return experts(full_input, scores_full, ids_full, experts.post_expert_norm, packed_topk_ids=None)
def moe_finish(moe, output: torch.Tensor, gemm: Callable) -> torch.Tensor:
    if moe.post_expert_proj is None:
        return output
    return gemm(output, moe.post_expert_proj.weight, None)
def attention_boundary(layer, stream, attn_output, split_router: Callable[[int], bool]):
    router_dtype = layer._router_dtype
    if router_dtype is not None and split_router(attn_output.shape[0]):
        router_dtype = None
    return layer._fused_attn_boundary(stream, attn_output, branch_dtype=layer.operator_dtype, router_dtype=router_dtype)
def ffn_boundary(layer, stream, ffn_output) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if layer._fused_ffn_boundary is None:
        return layer.post_feedforward_residual_gate(stream, layer.post_feedforward_layernorm(ffn_output)), None
    next_attn_input, stream, _ = layer._fused_ffn_boundary(stream, ffn_output, branch_dtype=layer.operator_dtype)
    return stream, next_attn_input
def layer_forward(
    layer,
    *,
    positions,
    stream,
    attn_input,
    forward_batch,
    shards: Shards,
    gemm: Callable,
    split_router: Callable[[int], bool],
    capture: Callable[[int, List[torch.Tensor]], None],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    qkv, _ = layer.self_attn.qkv_proj(shards.gather(attn_input))
    partial = attention_partial(layer.self_attn, positions=positions, qkv=qkv, forward_batch=forward_batch, shards=shards)
    ffn_input, stream, router_input = attention_boundary(layer, stream, shards.reduce_scatter(partial), split_router)
    if layer.is_moe_layer:
        moe = layer.mlp
        expert_input, scores, ids = moe_prepare(
            moe, ffn_input=ffn_input, router_input=router_input, gemm=gemm, split_router=split_router
        )
        full_input = shards.gather(expert_input)
        scores_full, ids_full = unpack_routing(
            shards.gather(pack_routing(scores, ids)), top_k=scores.shape[1], scores_dtype=scores.dtype, ids_dtype=ids.dtype
        )
        capture(moe.layer_idx, [ids_full])
        output = moe_experts(moe, full_input=full_input, scores_full=scores_full, ids_full=ids_full)
        ffn_output = moe_finish(moe, shards.reduce_scatter(output), gemm)
    else:
        partial = dense_partial(layer.mlp, full_input=shards.gather(ffn_input), shards=shards)
        ffn_output = shards.reduce_scatter(partial)
    return ffn_boundary(layer, stream, ffn_output)
def unsupported_reason(*, layers: Sequence, world: int, attn_tp_size: int, supported_experts: Tuple[type, ...]) -> Optional[str]:
    if world <= 1:
        return "tp size is 1"
    if attn_tp_size != world:
        return "attention tp differs from tp"
    for layer in layers:
        if not layer.is_moe_layer:
            continue
        moe = layer.mlp
        if moe.moe_tp_size != 1 or moe.ep_size != world:
            return "the experts are not pure expert parallel"
        if not isinstance(moe.experts, supported_experts):
            return f"experts of type {type(moe.experts).__name__}"
        if moe.nvfp4_checkpoint and not moe.experts.use_marlin:
            return "nvfp4 experts without the marlin path"
    return None
def _self_test(group, device) -> None:
    from sglang.srt.layers.muse_spark_opt import component
    world, rank = group.world_size, group.rank_in_group
    def prepare():
        cases = []
        for tokens in sorted({MIN_TOKENS + 1, 2049, 4096}):
            shards = Shards(group=group, tokens=tokens)
            base = torch.arange(tokens * 4, dtype=torch.float32, device=device).view(tokens, 4)
            shard = shards.take(base)
            summed = shards.pad(base * (rank + 1)).contiguous()
            want = shards.pad(base)[rank * shards.rows : (rank + 1) * shards.rows] * (world * (world + 1) // 2)
            cases.append((shards, base, shard, shard.new_empty((shards.padded, 4)), summed, summed.new_empty((shards.rows, 4)), want))
        return cases
    def collectives(cases):
        for _, _, shard, gathered, summed, scattered, _ in cases:
            group.all_gather_into_tensor(gathered, shard)
            group.reduce_scatter_tensor(scattered, summed)
    def compare(cases, _):
        problems = []
        for shards, base, _, gathered, _, scattered, want in cases:
            if not torch.equal(gathered[: shards.tokens], base):
                problems.append(f"gather(take(x)) differs from x at {shards.tokens} tokens")
            if not torch.equal(scattered, want):
                problems.append(f"reduce_scatter differs from the sum at {shards.tokens} tokens")
        if problems:
            raise AssertionError("; ".join(problems))
    component.run_phases(prepare=prepare, collectives=collectives, compare=compare)
class SpPrefill:
    def __init__(
        self, *, group, gemm: Callable, split_router: Callable[[int], bool], capturer: Callable, extend_mode, comm=None
    ) -> None:
        self._group = group
        self._gemm = gemm
        self._split_router = split_router
        self._capturer = capturer
        self._extend_mode = extend_mode
        self._comm = comm
        self._seen_tokens = set()
    def runs(self, *, forward_mode, tokens: int) -> bool:
        return forward_mode == self._extend_mode and tokens >= MIN_TOKENS
    def _capture(self, layer_id: int, topk_ids: List[torch.Tensor]) -> None:
        capturer = self._capturer()
        if capturer is not None:
            capturer.capture(layer_id=layer_id, topk_indices=torch.cat(topk_ids))
    def _log_once(self, tokens: int, overlap: bool) -> None:
        if tokens not in self._seen_tokens and len(self._seen_tokens) < 24:
            self._seen_tokens.add(tokens)
            logger.info("%s forward: tokens=%d overlap=%s", TAG, tokens, "on" if overlap else "off")
    def forward(
        self,
        *,
        layers,
        norm,
        hidden_states,
        positions,
        forward_batch,
        residual_dtype: torch.dtype,
        operator_dtype: torch.dtype,
        layers_to_capture: Sequence[int],
    ):
        from sglang.srt.layers.muse_spark_opt import sp_overlap
        tokens = hidden_states.shape[0]
        overlap = self._comm is not None and sp_overlap.ENABLED and tokens >= sp_overlap.MIN_TOKENS
        self._log_once(tokens, overlap)
        if overlap:
            return sp_overlap.forward(
                layers=layers,
                norm=norm,
                hidden_states=hidden_states,
                positions=positions,
                forward_batch=forward_batch,
                residual_dtype=residual_dtype,
                operator_dtype=operator_dtype,
                layers_to_capture=layers_to_capture,
                group=self._group,
                comm=self._comm,
                gemm=self._gemm,
                split_router=self._split_router,
                capture=self._capture,
            )
        shards = Shards(group=self._group, tokens=tokens)
        stream = shards.take(hidden_states).to(residual_dtype)
        attn_input = layers[0].self_attn_input_norm(stream)
        aux_hidden_states: List[torch.Tensor] = []
        for layer_idx, layer in enumerate(layers):
            stream, attn_input = layer_forward(
                layer,
                positions=positions,
                stream=stream,
                attn_input=attn_input,
                forward_batch=forward_batch,
                shards=shards,
                gemm=self._gemm,
                split_router=self._split_router,
                capture=self._capture,
            )
            if layer_idx in layers_to_capture:
                aux_hidden_states.append(shards.gather(stream.to(operator_dtype)))
        hidden_states = shards.gather(norm(stream.to(operator_dtype)).to(operator_dtype))
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states
def build(
    *,
    layers: Sequence,
    gemm: Callable,
    split_router: Callable[[int], bool],
    capturer: Callable,
    supported_experts: Tuple[type, ...],
    attn_tp_size: int,
    group=None,
    extend_mode=None,
    device=None,
    make_comm: Optional[Callable] = None,
    log: Callable[[str], None] = logger.info,
) -> Optional[SpPrefill]:
    if not ENABLED:
        log(f"{TAG}: off (switched off in code)")
        return None
    if group is None:
        from sglang.srt.distributed import get_tp_group
        group = get_tp_group()
    reason = unsupported_reason(
        layers=layers, world=group.world_size, attn_tp_size=attn_tp_size, supported_experts=supported_experts
    )
    if reason is not None:
        log(f"{TAG}: off ({reason})")
        return None
    if extend_mode is None:
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        extend_mode = ForwardMode.EXTEND
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    failure = None
    try:
        _self_test(group, device)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    from sglang.srt.layers.muse_spark_opt import component
    if not component._all_ranks_agree(failure is None):
        log(f"{TAG}: off (self-test failed{': ' + failure if failure else ' on another rank'})")
        return None
    comm, overlap = _build_overlap(group, device, make_comm)
    log(f"{TAG}: on (min_tokens={MIN_TOKENS}, tp={group.world_size}, {overlap})")
    return SpPrefill(
        group=group, gemm=gemm, split_router=split_router, capturer=capturer, extend_mode=extend_mode, comm=comm
    )
def _build_overlap(group, device, make_comm: Optional[Callable]):
    from sglang.srt.layers.muse_spark_opt import component, sp_overlap
    if not sp_overlap.ENABLED:
        return None, "overlap=off"
    failure, comm, build_error = None, None, None
    try:
        comm = (make_comm or sp_overlap.CommStream)()
    except Exception as error:
        build_error = error
    try:
        sp_overlap.self_test(group, device, comm, build_error=build_error)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
    if not component._all_ranks_agree(failure is None):
        return None, f"overlap=off (self-test failed{': ' + failure if failure else ' on another rank'})"
    return comm, f"overlap=on min_tokens={sp_overlap.MIN_TOKENS} blocks={sp_overlap.BLOCKS}"
