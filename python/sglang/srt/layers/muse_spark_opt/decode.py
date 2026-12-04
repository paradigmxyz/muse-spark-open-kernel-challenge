import logging
import torch
from sglang.srt.layers import zero_copy_context
from sglang.srt.layers.muse_spark_opt import experts, layout
from sglang.srt.layers.muse_spark_opt.component import (
    Component,
    check_close,
    run_in_cuda_graph,
)
logger = logging.getLogger(__name__)
ENABLED = True
_SELF_TEST_TOKENS = (1, 4, 8, 12, 16, 32, 64, 96, 128, 256, 300, 384, 512)
_SELF_TEST_LARGE = (600, 753, 800)
MCAP = 512
_GRAPH_TOKENS = (1, 2, 4, 12, 20, 28) + tuple(8 * bs for bs in range(1, 33))
_TOLERANCE = 3e-2
class _Runner:
    def __init__(self) -> None:
        self._moe = None
    def __call__(self, layer, *, hidden_states, topk_scores, topk_ids):
        weights = layout.weights_of(layer)
        if weights is None:
            return None
        moe = self._shared(weights, hidden_states.device)
        moe.w13, moe.w2, moe.gs13, moe.gs2, moe.normw = (
            weights.w13,
            weights.w2,
            weights.gs13,
            weights.gs2,
            weights.normw,
        )
        return moe.forward(
            hidden_states,
            topk_ids,
            topk_scores,
            ls=layer.local_expert_offset,
            out=zero_copy_context.get_moe_output_spec(
                torch.Size((hidden_states.shape[0], layout.WIDTH)), torch.bfloat16, hidden_states.device
            ),
        )
    def _shared(self, weights, device):
        if self._moe is None:
            from sglang.srt.layers.muse_spark_opt import decode_moe
            self._moe = decode_moe.DecodeMoe(
                weights.w13, weights.w2, weights.gs13, weights.gs2, weights.w1p, device, mcap=MCAP
            )
        return self._moe
    def workspace_bytes(self) -> int:
        moe = self._moe
        if moe is None:
            return 0
        tensors = (moe.xg, moe.ig, moe.z, moe.ss, moe.err, moe.sync)
        return sum(t.numel() * t.element_size() for t in tensors)
    def release(self) -> None:
        self._moe = None
_runner = None
def _build():
    global _runner
    from sglang.srt.layers.muse_spark_opt import decode_moe
    decode_moe._module(False, MCAP, True, True, True)
    decode_moe._module(True, MCAP, True, True, True)
    _runner = _Runner()
    return _runner
def workspace_bytes() -> int:
    return _runner.workspace_bytes() if _runner is not None else 0
def release_workspaces() -> None:
    if _runner is not None:
        _runner.release()
def _tokens():
    return _SELF_TEST_TOKENS + (_SELF_TEST_LARGE if MCAP > 512 else ())
def _self_test(run, *, layer, weights, **_) -> None:
    if weights is None:
        raise AssertionError("the probe layer cannot use the decode kernel")
    cases = [
        (inputs, experts.stock_experts(layer, inputs))
        for inputs in (experts.routed_inputs(layer, m) for m in _tokens())
    ]
    layout.set_weights(layer, weights)
    try:
        for (inputs, want), num_tokens in zip(cases, _tokens()):
            check_close(
                run(layer, **inputs), want, tol=_TOLERANCE, what=f"decode experts M={num_tokens}"
            )
        for num_tokens in _GRAPH_TOKENS:
            inputs = experts.routed_inputs(layer, num_tokens)
            eager = run(layer, **inputs)
            got = run_in_cuda_graph(lambda: run(layer, **inputs))
            check_close(got, eager, tol=1e-3, what=f"decode experts T={num_tokens} in a CUDA graph")
    finally:
        layout.set_weights(layer, None)
COMPONENT = Component(
    name="decode_experts", enabled=ENABLED, build=_build, self_test=_self_test
)
