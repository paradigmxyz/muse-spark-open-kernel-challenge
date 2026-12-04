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
MAX_TOKENS = 8192
LAZY_WORKSPACES = False
MIN_ROWS = 1024
MID_TOKENS = 512
_SELF_TEST_TOKENS = (64, 128, 300, 384, 512, 753, 1024, 3012, 8192, 16384)
_GRAPH_TOKENS = (512, 1024)
_TOLERANCE = 3e-2
class _Runner:
    def __init__(self, ext) -> None:
        self._ext = ext
        self._moe = None
        self.max_rows = MAX_TOKENS
    def __call__(self, layer, *, hidden_states, topk_scores, topk_ids):
        weights = layout.weights_of(layer)
        if weights is None:
            return None
        moe = self._shared(weights, hidden_states.device)
        moe.w13b, moe.w2b, moe.gs13, moe.gs2, moe.w1p = (
            weights.w13,
            weights.w2,
            weights.gs13,
            weights.gs2,
            weights.w1p,
        )
        rows = hidden_states.shape[0]
        if rows == 0:
            return hidden_states.new_empty((0, layout.WIDTH))
        step = -(-rows // -(-rows // self.max_rows))
        out = zero_copy_context.get_moe_output_spec(torch.Size((rows, layout.WIDTH)), torch.bfloat16, hidden_states.device)
        if out is not None:
            for i in range(0, rows, step):
                moe.forward(hidden_states[i : i + step], topk_ids[i : i + step], topk_scores[i : i + step], ls=layer.local_expert_offset, out=out[i : i + step])
            return out
        outputs = [
            moe.forward(hidden_states[i : i + step], topk_ids[i : i + step], topk_scores[i : i + step], ls=layer.local_expert_offset)
            for i in range(0, rows, step)
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    def _shared(self, weights, device):
        if self._moe is None:
            from sglang.srt.layers.muse_spark_opt import prefill_moe
            self.max_rows = MAX_TOKENS
            while self._moe is None:
                try:
                    self._moe = prefill_moe.C1Moe(
                        self._ext, weights.w13, weights.w2, weights.gs13, weights.gs2, weights.w1p, self.max_rows, device
                    )
                except torch.cuda.OutOfMemoryError:
                    if self.max_rows // 2 < MIN_ROWS:
                        raise
                    self.max_rows //= 2
                    torch.cuda.empty_cache()
                    logger.warning("muse_spark_opt prefill experts: out of memory for the workspaces, trying %d rows per call", self.max_rows)
            self._moe.mid_m = min(MID_TOKENS, self._moe.mid_m)
            logger.info(
                "muse_spark_opt prefill workspaces: %.2f GiB for %d rows per call, mid-size path up to %d rows", self.workspace_bytes() / 2**30, self.max_rows, self._moe.mid_m
            )
        return self._moe
    def mid_path_self_test(self):
        return self._moe.self_test()
    def workspace_bytes(self) -> int:
        moe = self._moe
        if moe is None:
            return 0
        tensors = (moe.slot_e, moe.slot_r, moe.pair_slot, moe.part, moe.img_a, moe.img_b, moe.meta)
        return sum(t.numel() * t.element_size() for t in tensors)
    def release(self) -> None:
        self._moe = None
_runner = None
def _build():
    global _runner
    from sglang.srt.layers.muse_spark_opt import prefill_moe
    ext, seconds = prefill_moe.c1_build(base="muse_spark_prefill_moe")
    logger.info("muse_spark_opt prefill experts: built in %.0fs", seconds)
    _runner = _Runner(ext)
    return _runner
def workspace_bytes() -> int:
    return _runner.workspace_bytes() if _runner is not None else 0
def release_workspaces() -> None:
    if _runner is not None:
        _runner.release()
def _self_test(run, *, layer, weights, **_) -> None:
    if weights is None:
        raise AssertionError("the probe layer cannot use the prefill kernel")
    cases = [
        (inputs, experts.stock_experts(layer, inputs))
        for inputs in (experts.routed_inputs(layer, m) for m in _SELF_TEST_TOKENS)
    ]
    layout.set_weights(layer, weights)
    try:
        for (inputs, want), num_tokens in zip(cases, _SELF_TEST_TOKENS):
            what = f"prefill experts M={num_tokens}"
            check_close(run(layer, **inputs), want, tol=_TOLERANCE, what=what)
            if num_tokens in _GRAPH_TOKENS:
                got = run_in_cuda_graph(lambda: run(layer, **inputs))
                check_close(got, want, tol=_TOLERANCE, what=what + " in a CUDA graph")
        ok, worst = run.mid_path_self_test()
        if not ok:
            raise AssertionError(f"prefill mid path differs from the large-M path (worst relative difference {worst:.2e}) or reported an error")
    finally:
        layout.set_weights(layer, None)
COMPONENT = Component(
    name="prefill_experts", enabled=ENABLED, build=_build, self_test=_self_test
)
