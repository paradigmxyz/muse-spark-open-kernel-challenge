"""Entry points for the stock-file edits. Until model_constructed() activates the package, every hook gives the
stock answer; what can differ between ranks is agreed by all of them at the same point, outside any capture.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any, List, Optional

import torch

from . import config as config_mod
from . import eplace, jit, moe, r3, sp, sp_fused

logger = logging.getLogger(__name__)

# The checkpoint's expert tensors the bank replaces
EXPERT_TENSORS = (
    "gate_up_proj",
    "gate_up_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj",
    "down_proj_weight_scale",
    "down_proj_weight_scale_2",
)
# draft_fc: a padded all-reduce gathers up to this output size, an all-gather above; DRAFT_FC_ROW_SPLIT_MIN+ rows split
DRAFT_FC_ALL_REDUCE_BYTES = 4 << 20
DRAFT_FC_ROW_SPLIT_MIN = 1536
# The status line's period (_tick)
STATUS_STEPS = 2000
STATUS_SECONDS = 600.0


class _State:
    def __init__(self) -> None:
        self.config: Optional[config_mod.Config] = None
        self.active = False  # a supported model was built (model_constructed)
        self.loaded = False  # model_loaded ran
        self.kernels: Optional[bool] = None  # the experts' kernels built on every rank
        self.verify_kernels: Optional[bool] = None  # attn_vj built on every rank
        self.sp_prefill = False  # stock's LayerNorm SP turned on for prefill
        # layernorm_sp.sp_num_tokens and get_forward, bound when SP turns on
        self.sp_tokens: Any = None
        self.forward: Any = None
        self.sp_pipe: Any = None  # sp_pipe.py, once its layout is on
        # the decoder layers the verify path may take, and verify.py
        self.verify_layers: Any = None
        self.verify: Any = None
        # for the status line: the decoder layers, why each part is off ("" while on)
        self.layers: List[Any] = []
        self.sp_off = "not loaded"
        self.sp_note = ""  # (the SP prefill's variant)
        self.verify_off = "not loaded"
        self.import_error = ""
        self.draft_fc = "none"
        self.rank0 = False
        self.steps = 0
        self.next_status = 0.0


STATE = _State()  # per process: a worker builds one target model on one GPU
_UNSET = object()


def get_config() -> config_mod.Config:
    if STATE.config is None:
        STATE.config = config_mod.from_env()
    return STATE.config


def _sm90() -> bool:
    return (
        torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
    )


def _rank0() -> bool:
    import torch.distributed as dist

    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _tp_group() -> Any:
    from sglang.srt.distributed import get_tp_group

    return get_tp_group()


def _setting(bag: str, name: str) -> Any:
    """A field of SGLang's runtime context, or _UNSET where this process has none."""
    from sglang.srt import runtime_context

    try:
        return getattr(getattr(runtime_context, f"get_{bag}")(), name)
    except (AttributeError, RuntimeError, ValueError):
        return _UNSET


def _spec_supported() -> bool:
    """No speculative decoding, or DFLASH (stock's LayerNorm SP rule for Muse)."""
    algo = _setting("spec", "speculative_algorithm")
    return algo is None or (algo is not _UNSET and str(algo).upper() == "DFLASH")


def _expert_classes() -> tuple:
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
        MuseSpark1xBf16Experts,
    )
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    return MuseSpark1xFp4Experts, MuseSpark1xBf16Experts


def _nvfp4_experts(experts: Any) -> bool:
    """NVFP4 experts on stock's sm90 (Marlin) path, of the kernels' shapes."""
    return (
        isinstance(experts, _expert_classes()[0])
        and experts.use_marlin
        and experts.hidden_size == r3.WIDTH
        and experts.intermediate_size_per_partition == r3.WIDTH
        and experts.params_dtype == torch.bfloat16
        and 0 < experts.num_local_experts <= r3.MAX_LOCAL_EXPERTS
    )


def _moe_experts(layers: Any) -> List[Any]:
    return [layer.mlp.experts for layer in layers if layer.is_moe_layer]


def model_constructed(model: Any) -> None:
    """End of MuseSpark1xModel.__init__: activates the package for a supported model and starts the kernel build."""
    if STATE.active or not get_config().enabled or not _sm90() or not _spec_supported():
        return
    bf16 = _expert_classes()[1]
    experts = _moe_experts(model.layers)
    if any(_nvfp4_experts(e) for e in experts) and all(
        _nvfp4_experts(e) or type(e) is bf16 for e in experts
    ):
        STATE.active = True
        jit.start()


def kernels_ready() -> bool:
    """Whether the kernels built on every rank, agreed at model_loaded or the first process_weights_after_loading."""
    if not STATE.active:
        return False
    if STATE.kernels is None:
        ok = jit.join() is not None
        if not ok:
            logger.warning(
                "Muse Spark Hopper kernels did not build, using stock's experts: %s",
                jit.error_text() or "the build did not start",
            )
        STATE.kernels = jit.agree(ok)
    return STATE.kernels


def model_loaded(model: Any) -> None:
    """End of MuseSparkTextForCausalLM.post_load_weights, once on every rank: agrees on the kernels and the bank, then
    turns on the SP prefill and the verify layers."""
    if not STATE.active or STATE.loaded:
        return
    STATE.loaded, STATE.rank0 = True, _rank0()
    STATE.layers = list(model.model.language_model.layers)
    kernels = kernels_ready()
    experts = [e for e in _moe_experts(STATE.layers) if _nvfp4_experts(e)]
    STATE.sp_off = _sp_prefill_off(model) if kernels else "kernels off"
    STATE.verify_off = "" if get_config().verify_layer else "switch off"
    if not kernels:
        STATE.verify_off = "kernels off"
    # (agreed: each rank checks its own experts)
    wanted = not STATE.sp_off or not STATE.verify_off
    if wanted and not jit.agree(all(use_expert_bank(e) for e in experts)):
        STATE.sp_off = STATE.sp_off or "bank not on every rank"
        STATE.verify_off = STATE.verify_off or "bank not on every rank"
    if not STATE.sp_off:
        _enable_sp_prefill()
    if kernels and get_config().verify_layer:  # (the same on every rank)
        _verify_ready()
    eplace.setup()
    _status()


def _bind_verify() -> str:
    """Imports verify.py: "" when it loaded, else why the verify layers stay stock."""
    try:
        from . import verify
    # (agreed in _verify_ready)
    except Exception as e:  # noqa: BLE001
        if isinstance(e, ModuleNotFoundError) and e.name == f"{__package__}.verify":
            return "not in this build"
        STATE.import_error = f"{type(e).__name__}: {e}"[:80]
        logger.warning(
            "Muse Spark Hopper verify layers off: verify.py did not import: %s", e
        )
        return "import error"
    STATE.verify = verify
    return ""


def _verify_ready() -> None:
    """Imports verify.py, joins attn_vj's build; agreed: the verify layers and attention run on all ranks or none."""
    off = STATE.verify_off or _bind_verify()
    wanted = not off and get_config().verify_attention
    built = wanted and jit.join(verify=True) is not None
    if wanted and not built:
        logger.warning(
            "Muse Spark Hopper verify attention (attn_vj) did not build, verify layers use stock's attention: %s",
            jit.error_text(verify=True) or "the build did not start",
        )
    ok, built = jit.agree_all([not off, built])
    STATE.verify_kernels = None if off else built
    STATE.verify_off = off or ("" if ok else "off on another rank")
    if ok:
        STATE.verify_layers = STATE.layers


def use_expert_bank(experts: Any) -> bool:
    """MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading: whether the layer's experts go into the bank (per
    rank; model_loaded agrees before any collective depends on it)."""
    if not kernels_ready() or not _nvfp4_experts(experts):
        return False
    t = [getattr(experts, name, None) for name in EXPERT_TENSORS]
    return all(v is not None for v in t) and r3.supported(t[0], t[1], t[3], t[4])


def build_expert_bank(experts: Any) -> None:
    """Repacks the experts' checkpoint tensors into the bank, losslessly (the caller then frees them)."""
    t = {name: getattr(experts, name) for name in EXPERT_TENSORS}
    bank = r3.pack_bank(
        t["gate_up_proj"],
        t["gate_up_proj_weight_scale"],
        t["gate_up_proj_weight_scale_2"],
        t["down_proj"],
        t["down_proj_weight_scale"],
        t["down_proj_weight_scale_2"],
    )
    bank["moe_v3"] = None
    if get_config().moe_v3:
        bank["moe_v3"] = moe.layer_args(
            experts.num_local_experts,
            experts.local_expert_offset,
            experts.post_expert_norm,
        )
    if bank["moe_v3"] is not None:
        moe.workspace(
            t["gate_up_proj"].device
        )  # (once, before KV sizing and any capture)
    experts.hopper_bank = bank


def small_batch_moe(
    bank: Any,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    post_expert_norm: Any,
    pre_expert_norm: Any = None,
) -> Optional[torch.Tensor]:
    """MuseSpark1xFp4Experts._forward_hopper_bank: the experts and finalize on moe_v3 if it takes the call; None: R3."""
    eplace.count(bank, topk_ids)
    if not moe.usable(bank, hidden_states, topk_ids, post_expert_norm):
        return None
    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    return moe.expert_outputs(jit.module(), bank, hidden_states, topk_scores, topk_ids)


def grouped_gemm_experts(
    bank: Any,
    hidden_states: torch.Tensor,
    local_topk_ids: torch.Tensor,
    pre_expert_norm: Any = None,
) -> torch.Tensor:
    """MuseSpark1xFp4Experts._forward_hopper_bank on R3: the experts' outputs in the Marlin path's slots."""
    norm = (
        None
        if pre_expert_norm is None
        else r3.fused_norm(pre_expert_norm, hidden_states)
    )
    if pre_expert_norm is not None and norm is None:
        hidden_states = pre_expert_norm(hidden_states)
    return r3.expert_outputs(jit.module(), bank, hidden_states, local_topk_ids, norm)


def _sp_prefill_off(model: Any) -> str:
    """Why the SP prefill stays off, or "": stock's LayerNorm SP rules for Muse, with the bank for the all-to-all."""
    if not get_config().sp_prefill:
        return "switch off"
    from sglang.srt.layers import layernorm_sp

    if layernorm_sp.layernorm_sp_enabled():
        return "the launch's own SP"  # (with stock's dispatcher)
    get = functools.partial(_setting, "parallel")
    dp = get("attn_dp_enabled")
    blocks = [
        layer.mlp for layer in model.model.language_model.layers if layer.is_moe_layer
    ]
    ok = (
        (get("tp_size"), get("moe_ep_size")) in ((4, 4), (8, 8))
        and dp is not _UNSET
        and not dp
        and get("moe_tp_size") == 1
        and get("pp_size") == 1
        and _spec_supported()
        and bool(blocks)
        and not any(b.moe_tp_size != 1 or b.use_megamoe for b in blocks)
    )
    return "" if ok else "unsupported launch"


def _enable_sp_prefill() -> None:
    """Turns on stock's LayerNorm SP for prefill with sp_experts(): after loading, not by --enable-layernorm-sp,
    whose validator would select Blackwell's dispatcher."""
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
        DedupedCudaGraphRegistry,
    )
    from sglang.srt.runtime_context import get_forward

    # (NCCL's collectives unless Config.sp_fused: sp_fused.py)
    fused, STATE.sp_note = sp_fused.options(get_config(), STATE.layers, _tp_group)
    layernorm_sp.enable_after_model_init(**fused)
    # NCCL's kernels in the captured prefill graphs do not always update into an equal-signature executable.
    DedupedCudaGraphRegistry.private_exec_on_update_failure = True
    STATE.sp_tokens, STATE.forward = layernorm_sp.sp_num_tokens, get_forward
    STATE.sp_prefill = True
    if get_config().sp_pipe:  # (sp_pipe.py, where the build has it: alike on every rank)
        try:
            from . import sp_pipe
        except ModuleNotFoundError:
            STATE.sp_note += ", two micro-batches off (not in this build)"
        else:
            on, note = sp_pipe.enable(layernorm_sp, STATE.layers, _tp_group, get_forward)
            STATE.sp_pipe, STATE.sp_note = sp_pipe if on else None, STATE.sp_note + note


def sp_prefill_enabled() -> bool:
    return STATE.sp_prefill


def sp_pipe_layer(*args: Any) -> Optional[tuple]:
    """MuseSpark1xDecoderLayer.forward, first: an SP prefill layer as sp_pipe.py's two micro-batches, or None."""
    return None if STATE.sp_pipe is None else STATE.sp_pipe.forward(*args)


def sp_experts(
    block: Any,
    expert_input: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
) -> Optional[torch.Tensor]:
    """MuseSpark1xMoE._forward_sp_experts, after the pre-expert norm: sp.experts under the SP prefill; None: stock's."""
    if not STATE.sp_prefill:
        return None
    stage1 = None if STATE.sp_pipe is None else STATE.sp_pipe.PIPE.stage1
    if stage1 is not None:  # (sp_pipe.py's stage 1 gathers them itself)
        stage1.append((expert_input, topk_scores, topk_ids))
        return expert_input
    experts = block.experts
    return sp.experts(
        lambda x, s, i: experts(x, s, i, experts.post_expert_norm),
        expert_input,
        topk_scores,
        topk_ids,
        _tp_group(),
    )


def router_rows(rows: int) -> int:
    """The token count stock's router-precision choice (_use_split_bf16_router) sees: under the SP prefill T, not
    this rank's ceil(T / n) rows, so routing matches the TP path (fixed at capture in the prefill graphs)."""
    if not STATE.sp_prefill:
        return rows
    return STATE.sp_tokens() if getattr(STATE.forward(), "sp_active", False) else rows


def draft_fc_override(draft_model: Any) -> Any:
    """MuseSparkTextForCausalLM.get_dflash_fc_override: draft_fc for a BF16 nn.Linear fc without bias, else None."""
    fc = getattr(draft_model, "fc", None)
    w = getattr(fc, "weight", None)
    if not STATE.active:
        return None
    if not get_config().draft_fc:
        STATE.draft_fc = "off (switch off)"
    elif (
        getattr(draft_model, "quantizable", True)
        or w is None
        or getattr(fc, "bias", None) is not None
        or w.dtype != torch.bfloat16
        or w.dim() != 2
    ):
        STATE.draft_fc = "off (not a BF16 Linear)"
    else:
        STATE.draft_fc = "on"
    _status()
    return functools.partial(draft_fc, fc) if STATE.draft_fc == "on" else None


def draft_fc(fc: Any, target_hidden: torch.Tensor) -> Optional[torch.Tensor]:
    """The DFLASH drafter's replicated fc split across the TP group of draft_tp_context, or None for its own."""
    _tick()
    x, w = target_hidden, fc.weight
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.shape[1] != w.shape[1]
        or not x.shape[0]
    ):
        return None
    group = _tp_group()
    if group.world_size <= 1 or w.shape[0] % group.world_size:
        return None
    return _split_linear(x, w, group)


def _split_linear(x: torch.Tensor, w: torch.Tensor, group: Any) -> torch.Tensor:
    """x (the same on every rank) @ w.T on every rank, each computing 1 / n: the replicated GEMM's precision (cuBLAS
    may pick another algorithm for the slices). The choice depends on T only."""
    n, r = group.world_size, group.rank_in_group
    tokens, cols = x.shape[0], w.shape[0] // n
    if tokens >= DRAFT_FC_ROW_SPLIT_MIN:
        return sp.row_split_linear(x, w, group)
    local = torch.nn.functional.linear(x, w[r * cols : (r + 1) * cols])
    if tokens * w.shape[0] * x.element_size() <= DRAFT_FC_ALL_REDUCE_BYTES:
        # (exact: each element is one rank's value plus zeros)
        return group.all_reduce(
            torch.nn.functional.pad(local, (r * cols, (n - 1 - r) * cols))
        )
    full = torch.empty((n * tokens, cols), dtype=local.dtype, device=local.device)
    group.all_gather_into_tensor(full, local)
    return full.view(n, tokens, cols).transpose(0, 1).reshape(tokens, n * cols)


def _launch_limits() -> Optional[tuple]:
    """verify.launch_limits from SGLang's in-effect settings, or None if they cannot be read."""
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

        return STATE.verify.launch_limits(get_spec(), get_schedule(), get_exec().graph)
    # (agreed in prepare_model: the path stays off)
    except Exception:  # noqa: BLE001
        return None


def _capturing() -> bool:
    try:
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    except RuntimeError:  # (a CUDA-less torch)
        return False


def verify_layer(
    layer: Any,
    positions: torch.Tensor,
    stream: torch.Tensor,
    attn_input: torch.Tensor,
    forward_batch: Any,
) -> Optional[tuple]:
    """MuseSpark1xDecoderLayer.forward, first: a verify step's layer on verify.py's path, or None for stock's."""
    if STATE.verify_layers is None:
        return None
    verify = STATE.verify
    if not verify.STATE.prepared:
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not mode.is_target_verify() or _capturing():
            return None
        verify.prepare_model(
            STATE.verify_layers,
            jit.module(verify=True) if STATE.verify_kernels else None,
            _launch_limits(),
            jit.agree_all,
        )
        _status()
    if not verify.STATE.layers:
        return None
    block = verify.eligible(layer, forward_batch, attn_input, stream)
    if not block:
        return None
    return verify.forward(layer, positions, stream, attn_input, forward_batch, block)


def _kernels_status() -> str:
    """The kernels for the status line."""
    if STATE.kernels:
        return f"on ({jit.seconds():.0f} s)"
    if STATE.kernels is None or not jit.started():
        return "off (not started)"
    if jit.error_text():
        return "off (failed here)"
    return "off (failed on a rank)"


def _attn_build_status() -> str:
    """attn_vj's build for the status line."""
    if not get_config().verify_attention:
        return "off (switch off)"
    if STATE.verify_kernels:
        return f"built ({jit.seconds(verify=True):.0f} s)"
    if STATE.verify_kernels is None or not jit.started(verify=True):
        return "not built"
    if jit.error_text(verify=True):
        return "build failed here"
    return "build failed on a rank"


def _counts(reasons: dict) -> str:
    """The three most frequent reasons with their counts."""
    top = sorted(reasons.items(), key=lambda kv: -kv[1])[:3]
    return ", ".join(f"{k} {c}" for k, c in top)


def _verify_status() -> str:
    """The verify layers for the status line."""
    verify = STATE.verify
    if STATE.verify_layers is None or verify is None:
        return f"verify off ({STATE.verify_off or 'off'}); attn_vj off"
    if not verify.STATE.prepared:
        return f"verify on (no verify step yet); attn_vj {_attn_build_status()}"
    n, v = len(STATE.verify_layers), verify.STATE
    text = f"verify {v.layers}/{n} layers"
    if v.off:
        text += f" ({v.off})"
    elif v.layers < n:
        text += f" (declined: {_counts(v.declined)})"
    text += f"; attn_vj {v.attn_layers}/{v.layers} layers"
    if not v.attn_layers:
        off = "switch off" if not get_config().verify_attention else v.attn_off
        text += f" ({off or 'declined'})"
    declined = verify.attn_vj.DECLINED
    if declined:
        text += f" (stock calls: {_counts(declined)})"
    return text


def status_line() -> str:
    """The package's state in one line: each part, and why it is off."""
    banks = [
        getattr(e, "hopper_bank", None)
        for e in _moe_experts(STATE.layers)
        if _nvfp4_experts(e)
    ]
    on = [b for b in banks if b is not None]
    v3 = sum(1 for b in on if b.get("moe_v3") is not None)
    text = (
        f"Muse Spark Hopper status: kernels {_kernels_status()}; bank {len(on)}/{len(banks)} layers, moe_v3 {v3}; "
        f"SP prefill {'on' + STATE.sp_note if STATE.sp_prefill else f'off ({STATE.sp_off})'}; draft fc {STATE.draft_fc}"
    )
    if get_config().verify_layer:
        text += f"; {_verify_status()}"
        if STATE.import_error:
            text += f"; verify.py import error: {STATE.import_error}"
    return text


def _status() -> None:
    """Rank 0 logs the status line (outside any capture)."""
    STATE.steps, STATE.next_status = 0, time.monotonic() + STATUS_SECONDS
    if STATE.rank0 and not _capturing():
        logger.info("%s", status_line())


def _tick() -> None:
    """A step seen on the host (the drafter's fc): logs the status line when due."""
    if STATE.rank0:
        STATE.steps += 1
        if STATE.steps >= STATUS_STEPS or time.monotonic() >= STATE.next_status:
            _status()
