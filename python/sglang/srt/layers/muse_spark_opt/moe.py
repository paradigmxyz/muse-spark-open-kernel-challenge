from sglang.srt.layers.muse_spark_opt import decode, layout, prefill
CROSSOVER_TOKENS = 384
def _stock(layer, **kwargs) -> None:
    pass
def fused_experts(layer, *, hidden_states, topk_scores, topk_ids):
    num_tokens = hidden_states.shape[0]
    if num_tokens == 0 and layout.weights_of(layer) is not None:
        return hidden_states.new_empty((0, layout.WIDTH))
    component = decode.COMPONENT if num_tokens <= CROSSOVER_TOKENS else prefill.COMPONENT
    return component.call(
        _stock,
        layer,
        hidden_states=hidden_states,
        topk_scores=topk_scores,
        topk_ids=topk_ids,
    )
