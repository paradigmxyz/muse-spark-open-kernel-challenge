import torch
from sglang.srt.layers.muse_spark_opt import layout
from sglang.srt.layers.muse_spark_opt.component import (
    Component,
    check_close,
    run_in_cuda_graph,
)
ENABLED = False
_SELF_TEST_TOKENS = (1, 16, 512)
_GRAPH_TOKENS = 16
_TOLERANCE = 3e-2
def _stock(layer, **kwargs):
    return type(layer)._marlin_expert_outputs(layer, **kwargs)
def _build():
    return _stock
def routed_inputs(layer, num_tokens: int, local_bias: float = 1.5) -> dict:
    device = layer.w13_weight.device
    scores = torch.randn(num_tokens, layer.global_num_experts, dtype=torch.float32, device=device)
    first = layer.local_expert_offset
    scores[:, first : first + layer.num_local_experts] += local_bias
    topk_ids = scores.topk(layer.top_k, dim=-1).indices.to(torch.int32)
    return dict(
        hidden_states=torch.randn(
            num_tokens, layer.hidden_size, dtype=torch.bfloat16, device=device
        ),
        topk_scores=torch.rand(num_tokens, layer.top_k, dtype=torch.float32, device=device).softmax(-1),
        topk_ids=topk_ids,
    )
def stock_experts(layer, inputs: dict) -> torch.Tensor:
    return layer._forward_marlin(
        inputs["hidden_states"],
        inputs["topk_scores"],
        inputs["topk_ids"],
        layer.post_expert_norm,
    )
def _check_outputs(got, want, *, what: str) -> None:
    (got_outputs, got_ids), (want_outputs, want_ids) = got, want
    if not torch.equal(got_ids, want_ids):
        raise AssertionError(f"{what}: local expert ids differ")
    local = want_ids >= 0
    check_close(got_outputs[local], want_outputs[local], tol=_TOLERANCE, what=what)
def _self_test(run, *, layer, **_) -> None:
    for num_tokens in _SELF_TEST_TOKENS:
        inputs = routed_inputs(layer, num_tokens)
        want = _stock(layer, **inputs)
        what = f"experts M={num_tokens}"
        _check_outputs(run(layer, **inputs), want, what=what)
        if num_tokens == _GRAPH_TOKENS:
            got = run_in_cuda_graph(lambda: run(layer, **inputs))
            _check_outputs(got, want, what=what + " in a CUDA graph")
COMPONENT = Component(
    name="experts", enabled=ENABLED, build=_build, self_test=_self_test
)
def expert_outputs(layer, *, hidden_states, topk_scores, topk_ids):
    if layout.weights_of(layer) is not None:
        raise RuntimeError(
            "this MoE layer holds only the block-major copy of its experts and its fused kernel declined the call"
        )
    return COMPONENT.call(
        type(layer)._marlin_expert_outputs,
        layer,
        hidden_states=hidden_states,
        topk_scores=topk_scores,
        topk_ids=topk_ids,
    )
