"""Sequence-parallel prefill for Muse Spark on Hopper."""

import logging

import torch
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_flags, get_forward, get_parallel
from sglang.srt.utils import get_device_capability, is_cuda

logger = logging.getLogger(__name__)
_enabled = False
_min_tokens = 1024
SP_AG_MIN_CAPTURE_ROWS = 16384
SP_AG_QKV_MIN_CAPTURE_ROWS = 4096
_ag_pipeline = False
_o_proj_pipeline = False
_moe_ag_pipeline = False
_probe_attempt = 0
# None means there is no pending post-capture startup report.
_ag_pipeline_status = None
_o_proj_pipeline_status = None


def initialize() -> bool:
    """Initialize Hopper sequence-parallel prefill after TP setup."""
    global _enabled, _min_tokens, _ag_pipeline, _ag_pipeline_status
    global _o_proj_pipeline, _o_proj_pipeline_status, _moe_ag_pipeline
    global _probe_attempt
    p, moe = get_parallel(), get_exec().moe
    _enabled = bool(
        envs.SGLANG_ENABLE_MUSE_SPARK_SM90_SP_PREFILL.get()
        and is_cuda()
        and get_device_capability()[0] == 9
        and (p.tp_size, p.moe_ep_size) == (8, 8)
        and p.attn_dp_size == p.attn_cp_size == p.pp_size == 1
        and moe.moe_runner_backend in ("auto", "marlin")
        and moe.moe_a2a_backend == "none"
    )
    _min_tokens = max(8, envs.SGLANG_MUSE_SPARK_SP_PREFILL_MIN_TOKENS.get())
    qkv_requested = envs.SGLANG_ENABLE_MUSE_SPARK_SP_AG_PIPELINE_QKV.get()
    moe_requested = envs.SGLANG_ENABLE_MUSE_SPARK_SP_AG_PIPELINE_MOE.get()
    failure = "SP ineligible"
    probe = None
    if _enabled and (qkv_requested or moe_requested):
        try:
            from sglang.srt.layers.muse_spark.sp_ag_probe import probe

            failure = ""
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    # Agree across ranks before launching the collective probe.
    qkv_ready = _pipeline_vote(qkv_requested and not failure)
    moe_ready = _pipeline_vote(moe_requested and not failure)
    ready = qkv_ready or moe_ready
    if ready:
        _probe_attempt += 1
        try:
            probe(get_parallel().tp_group, _probe_attempt)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    passed = _pipeline_vote(ready and not failure)
    _ag_pipeline = qkv_ready and passed
    _moe_ag_pipeline = moe_ready and passed
    qkv_status = failure or ("passed" if _ag_pipeline else "another rank rejected")
    _ag_pipeline_status = qkv_status if qkv_requested else "disabled by environment"
    _o_proj_pipeline, _o_proj_pipeline_status = _adopt_o_proj_pipeline(
        envs.SGLANG_ENABLE_MUSE_SPARK_SP_AG_PIPELINE_OPROJ.get()
    )
    if get_parallel().tp_group.rank_in_group == 0:
        _log_pipeline_status(
            "QKV all-gather",
            _ag_pipeline,
            _ag_pipeline_status,
            rows=SP_AG_QKV_MIN_CAPTURE_ROWS,
        )
        _log_pipeline_status(
            "O-projection reduce-scatter", _o_proj_pipeline, _o_proj_pipeline_status
        )
        logger.info(
            "Muse SP MoE all-gather pipeline %s for 16K prefill graph capture",
            "enabled" if _moe_ag_pipeline else "disabled",
        )
    if _enabled:
        logger.info("Muse Hopper SP prefill enabled for M >= %s", _min_tokens)
    return _enabled


def _adopt_o_proj_pipeline(requested: bool):
    global _probe_attempt
    failure = "disabled by environment" if not requested else "SP ineligible"
    probe = None
    if _enabled and requested:
        try:
            from sglang.srt.layers.muse_spark.sp_ag_probe import probe

            failure = ""
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    # Vote before and after probing so local failures cannot strand peers.
    ready = _pipeline_vote(not failure)
    if ready:
        _probe_attempt += 1
        try:
            probe(get_parallel().tp_group, _probe_attempt, "o_proj")
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    adopted = _pipeline_vote(ready and not failure)
    return adopted, failure or ("passed" if adopted else "another rank rejected")


def _log_pipeline_status(
    name, adopted, status, capture_num_tokens=None, rows=SP_AG_MIN_CAPTURE_ROWS
):
    if capture_num_tokens is None:
        if adopted:
            logger.info(
                "Muse SP %s pipeline active for captured rows >= %s",
                name,
                rows,
            )
        else:
            logger.info("Muse SP %s pipeline disabled: %s", name, status)
    elif adopted:
        minimum = max(rows, _min_tokens)
        logger.info(
            "Muse SP %s pipeline active after prefill capture: "
            "eligible buckets=%s, captured rows >= %s",
            name,
            sum(rows >= minimum for rows in set(capture_num_tokens)),
            minimum,
        )
    else:
        logger.info(
            "Muse SP %s pipeline disabled after prefill capture: %s", name, status
        )


def log_ag_pipeline_status(capture_num_tokens) -> None:
    """Log eligible pipeline buckets after prefill graph capture."""
    global _ag_pipeline_status, _o_proj_pipeline_status
    if _ag_pipeline_status is None or get_parallel().tp_group.rank_in_group != 0:
        return
    _log_pipeline_status(
        "QKV all-gather",
        _ag_pipeline,
        _ag_pipeline_status,
        capture_num_tokens,
        rows=SP_AG_QKV_MIN_CAPTURE_ROWS,
    )
    _log_pipeline_status(
        "O-projection reduce-scatter",
        _o_proj_pipeline,
        _o_proj_pipeline_status,
        tuple(
            rows for rows in capture_num_tokens if rows % get_parallel().tp_size == 0
        ),
    )
    _ag_pipeline_status = _o_proj_pipeline_status = None


def _pipeline_vote(local_ok: bool) -> bool:
    import torch.distributed as dist

    vote = torch.tensor([int(local_ok)], dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    return bool(vote.item())


def enabled() -> bool:
    return _enabled


def use_sp(num_tokens: int) -> bool:
    return num_tokens >= _min_tokens


def use_ag_pipeline(num_tokens: int) -> bool:
    """Return whether to use the fused QKV all-gather for this forward."""
    return (
        _ag_pipeline
        and _enabled
        and get_forward().sp_active
        and num_tokens >= max(SP_AG_QKV_MIN_CAPTURE_ROWS, _min_tokens)
    )


def use_o_proj_pipeline(num_tokens: int) -> bool:
    """Return whether to use fused output projection in prefill capture or warmup."""
    return (
        _o_proj_pipeline
        and _enabled
        and get_forward().sp_active
        and get_flags().dp.capturing_prefill_graph
        and num_tokens >= max(SP_AG_MIN_CAPTURE_ROWS, _min_tokens)
        and num_tokens % get_parallel().tp_size == 0
    )


def config_rows(num_tokens: int) -> int:
    """Return the unsharded row count for router precision dispatch."""
    if _enabled and get_forward().sp_active:
        from sglang.srt.layers.layernorm_sp import sp_num_tokens

        return sp_num_tokens()
    return num_tokens


def reduce_rows(full: torch.Tensor) -> torch.Tensor:
    """Sum rank-local contributions and scatter contiguous token shards."""
    group = get_parallel().tp_group
    rows = -(-full.shape[0] // group.world_size)
    padded = rows * group.world_size
    if padded != full.shape[0]:
        full = torch.nn.functional.pad(full, (0, 0, 0, padded - full.shape[0]))
    out = full.new_empty((rows, *full.shape[1:]))
    group.reduce_scatter_tensor(out, full.contiguous())
    return out


def forward_experts(moe, pooled, scores, ids) -> torch.Tensor:
    """Run experts on gathered inputs and reduce-scatter their output."""
    from sglang.srt.layers.layernorm_sp import sp_exit_gather, sp_num_tokens

    m, k = sp_num_tokens(), ids.shape[1]
    # Gather IDs and the FP32 score bit patterns in the same int32 tensor.
    packed = torch.cat((ids.to(torch.int32), scores.view(torch.int32)), dim=1)
    packed = sp_exit_gather(packed, num_tokens=m)
    ids = packed[:, :k].contiguous()
    scores = packed[:, k:].contiguous().view(torch.float32)
    # Normalize on the shard to avoid repeating the norm on every rank.
    if moe.pre_expert_norm is not None:
        pooled = moe.pre_expert_norm(pooled)
    experts = moe.experts
    # The overlapped expert path requires unpadded, route-block-aligned shards.
    if (
        _moe_ag_pipeline
        and m == SP_AG_MIN_CAPTURE_ROWS
        and pooled.shape == (2048, 4096)
        and pooled.dtype == torch.bfloat16
        and get_flags().dp.capturing_prefill_graph
        and getattr(experts, "nvfp4_moe_sm90", None) is not None
        and experts.use_marlin
    ):
        from sglang.srt.layers.muse_spark.sp_ag_pipeline import start_moe_gather

        pooled, sp_gather = start_moe_gather(pooled, get_parallel().tp_group)
        output = experts(
            pooled, scores, ids, experts.post_expert_norm, sp_gather=sp_gather
        )
    else:
        pooled = sp_exit_gather(pooled, num_tokens=m)
        output = experts(pooled, scores, ids, experts.post_expert_norm)
    return reduce_rows(output)
