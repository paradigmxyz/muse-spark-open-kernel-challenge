from __future__ import annotations

import itertools
import json
import logging
import sys
from copy import copy

import torch

from sglang.kernels.ops.communication.muse_spark_all_gather import (
    _jit_module as _all_gather_jit_module,
)
from sglang.kernels.ops.communication.muse_spark_all_gather import (
    all_gather,
    gemm_ag_supported,
)
from sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual import (
    all_gather_norm_residual,
    all_gather_norm_residual_feasible,
    all_gather_norm_residual_preflight,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import rms_norm
from sglang.kernels.ops.moe import (
    muse_spark_post_expert_finalize_triton as triton_finalize,
)
from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.muse_spark_gemm_ag import (
    PreparationError,
    agree_all_ranks,
    agree_all_ranks_flags,
    agree_preparation_config,
    gemm_local,
    preparation_step,
)
from sglang.srt.layers.muse_spark.muse_spark_marlin_calibration import (
    _activation_dtype,
    _synthetic_inputs,
    exact_active_parity,
)

logger = logging.getLogger(__name__)

HOPPER_PRIMARY_TOKEN_COUNTS = frozenset((1, 2, 4, 8, 16, 32, 64, 128, 256))
HOPPER_VERIFY_TOKEN_COUNTS = (1, 2, 4) + tuple(range(8, 257, 8))
TWO_SHOT_GATE_SEED = 31415
UNPOOL_GATHER_GATE_SEED = 16180
_triton_finalize_pdl_prepared_devices: set[torch.device] = set()
MARLIN_PDL_TOKEN_COUNTS = (8, 32, 128, 256)
_marlin_pdl_graph_checked_devices: set[torch.device] = set()


def hopper_gate_trials(m: int) -> int:
    return 2 if m in HOPPER_PRIMARY_TOKEN_COUNTS else 1


@torch.no_grad()
def prepare_triton_finalize_pdl(moe, comm) -> bool:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Muse Hopper preparation must precede CUDA graph capture")
    device = torch.device(comm.device)
    if (
        device.type != "cuda"
        or not envs.SGLANG_ENABLE_MUSE_SPARK_TRITON_FINALIZE_PDL.get()
    ):
        return False
    # An eager launch rejection is rank-local until this preflight votes.
    if device in _triton_finalize_pdl_prepared_devices:
        return device in triton_finalize._pdl_verified_devices
    try:
        with preparation_step(comm.group, "Triton finalize PDL preflight"):
            experts = moe.experts
            if experts._post_expert_norm_weight is None:
                experts.set_post_expert_norm(experts.post_expert_norm)
            rows, scores, ids = _two_shot_random_inputs(
                32, experts.top_k, moe.expert_hidden_size, comm.rank, 0
            )
            rows, scores, ids = rows.to(device), scores.to(device), ids.to(device)
            available = triton_finalize._use_triton_pdl(rows)
            outputs = []
            flag = envs.SGLANG_ENABLE_MUSE_SPARK_TRITON_FINALIZE_PDL
            for enabled in (False, True) if available else (False,):
                error = None
                with flag.override(enabled):
                    try:
                        outputs.append(
                            fused_post_expert_norm_weighted_sum(
                                rows,
                                scores,
                                norm_weight=experts._post_expert_norm_weight,
                                eps=experts._post_expert_norm_eps,
                                weight_first=experts._post_expert_norm_weight_first,
                                slot_expert_ids=ids,
                            )
                        )
                    except Exception as exc:
                        error = exc
                # EnvField.override restores only after a normal context exit.
                if error is not None:
                    raise error
            equal = (
                available
                and device not in triton_finalize._pdl_unsupported_devices
                and _bits_equal(outputs[0], outputs[1])
            )
    except PreparationError:
        valid = False
    else:
        valid = agree_all_ranks(equal, comm.group)
    if valid:
        triton_finalize._pdl_verified_devices.add(device)
    else:
        triton_finalize._pdl_verified_devices.discard(device)
        triton_finalize._pdl_unsupported_devices.add(device)
        logger.warning(
            "Muse Triton finalize PDL preflight rejected on %s; "
            "retaining non-PDL finalize",
            device,
        )
    _triton_finalize_pdl_prepared_devices.add(device)
    return valid


def _marlin_pdl_distributions(experts) -> tuple[int, ...]:
    skew_ok = (
        experts.top_k == 8
        and experts.global_num_experts == 8 * experts.num_local_experts
    )
    return (0, 1, 2, 3) if skew_ok else (0, 1, 2)


def _marlin_pdl_outputs(experts, hidden, scores, ids, enabled: bool):
    previous = experts._marlin_pdl
    experts._marlin_pdl = enabled
    try:
        return experts._marlin_expert_outputs(hidden, scores, ids)[0].clone()
    finally:
        experts._marlin_pdl = previous


def _marlin_pdl_graph_equal(experts, hidden, scores, ids, reference) -> bool:
    graph = torch.cuda.CUDAGraph()
    previous = experts._marlin_pdl
    experts._marlin_pdl = True
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            experts._marlin_expert_outputs(hidden, scores, ids)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph):
            output = experts._marlin_expert_outputs(hidden, scores, ids)[0]
    finally:
        experts._marlin_pdl = previous
    graph.replay()
    torch.cuda.synchronize()
    active = _marlin_active(experts, ids)
    return exact_active_parity(reference, output, active)


def _marlin_active(experts, ids):
    return (ids >= experts.local_expert_offset) & (
        ids < experts.local_expert_offset + experts.num_local_experts
    )


@torch.no_grad()
def prepare_marlin_pdl(moe, comm) -> bool:
    """Admit PDL Marlin launches only on raw-bit parity with this layer's weights."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Muse Hopper preparation must precede CUDA graph capture")
    experts = moe.experts
    experts._marlin_pdl = False
    device = torch.device(comm.device)
    if (
        device.type != "cuda"
        or not envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_PDL.get()
        or not getattr(experts, "use_marlin", False)
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        return False
    equal = False
    try:
        with preparation_step(comm.group, "Marlin PDL preflight"):
            dtype = _activation_dtype(experts)
            equal = True
            graph_case = None
            for m in MARLIN_PDL_TOKEN_COUNTS:
                for distribution in _marlin_pdl_distributions(experts):
                    hidden, scores, ids = _synthetic_inputs(
                        experts, m, distribution, device, dtype
                    )
                    reference = _marlin_pdl_outputs(experts, hidden, scores, ids, False)
                    candidate = _marlin_pdl_outputs(experts, hidden, scores, ids, True)
                    active = _marlin_active(experts, ids)
                    equal = exact_active_parity(reference, candidate, active) and equal
                    if graph_case is None:
                        graph_case = (hidden, scores, ids, reference)
            if equal and device not in _marlin_pdl_graph_checked_devices:
                equal = _marlin_pdl_graph_equal(experts, *graph_case)
    except PreparationError:
        valid = False
    else:
        valid = agree_all_ranks(equal, comm.group)
    if valid:
        _marlin_pdl_graph_checked_devices.add(device)
    else:
        logger.warning(
            "Muse layer %s Marlin PDL preflight rejected; retaining stock launches",
            getattr(moe, "layer_idx", "?"),
        )
    experts._marlin_pdl = valid
    return valid


@torch.no_grad()
def prepare_hopper_moe(moe, comm) -> None:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Muse Hopper preparation must precede CUDA graph capture")
    with preparation_step(comm.group, "MoE preparation preflight"):
        linears = (moe.pre_expert_proj, moe.post_expert_proj)
        norm = moe.pre_expert_norm
        weight = norm._get_effective_weight() if norm is not None else None
        config = (
            tuple(
                (tuple(linear.weight.shape), linear.weight.dtype)
                if linear is not None
                else None
                for linear in linears
            ),
            norm is not None,
            (tuple(weight.shape), weight.dtype) if weight is not None else None,
            norm.eps if norm is not None else None,
            moe.expert_hidden_size,
            envs.SGLANG_ENABLE_MUSE_SPARK_TRITON_FINALIZE_PDL.get(),
        )
        moe._optimized_pre_norm_shapes = set()
    agree_preparation_config(comm.group, "MoE preparation", config)
    # Hopper keeps the stock replicated projection; gemm_ag_supported rejects sm_90.

    if norm is not None:
        if weight is not None and weight.dtype != torch.bfloat16:
            logger.warning(
                "Muse pre-expert norm has %s weight; retaining the stock norm",
                weight.dtype,
            )
        else:
            with preparation_step(comm.group, "pre-expert norm"):
                generator = torch.Generator(device=comm.device).manual_seed(2718)
                results = []
                for m in HOPPER_VERIFY_TOKEN_COUNTS:
                    valid = True
                    for _ in range(hopper_gate_trials(m)):
                        x = torch.randn(
                            (m, moe.expert_hidden_size),
                            device=comm.device,
                            dtype=torch.bfloat16,
                            generator=generator,
                        )
                        expected = norm(x)
                        actual = rms_norm(x, weight, norm.eps)
                        equal = _bits_equal(expected, actual)
                        valid = equal and valid
                    results.append(valid)
            for m, valid in zip(
                HOPPER_VERIFY_TOKEN_COUNTS, agree_all_ranks_flags(results, comm.group)
            ):
                if valid:
                    moe._optimized_pre_norm_shapes.add(m)
            shapes = sorted(moe._optimized_pre_norm_shapes)
            # Rank 0 logs the first layer and any layer that differs from it.
            first = getattr(comm, "_muse_logged_pre_norm_shapes", None)
            if comm.rank == 0 and shapes != first:
                if first is None:
                    comm._muse_logged_pre_norm_shapes = shapes
                logger.info(
                    "Muse layer %d pre-expert norm bitwise-validated M=%s; "
                    "other shapes retain the stock norm",
                    moe.layer_idx,
                    shapes,
                )
    prepare_triton_finalize_pdl(moe, comm)
    prepare_marlin_pdl(moe, comm)
    # The measured H200 table matched heuristic_block_size, so calibration is opt-in.
    if envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_CALIBRATION.get():
        moe.experts.calibrate_marlin_block_sizes()


def _two_shot_gate_inputs(m: int, topk: int, hidden: int, rank: int):
    gen = torch.Generator().manual_seed(TWO_SHOT_GATE_SEED + 7919 * m + rank)
    signs = torch.randint(0, 2, (m, topk, hidden), generator=gen) * 2 - 1
    masked = torch.randn((m, topk, hidden), generator=gen) * 64
    order = torch.argsort(torch.rand((m, topk), generator=gen), dim=1)
    counts = torch.randint(1, 3, (m, 1), generator=gen)
    valid = torch.zeros((m, topk), dtype=torch.bool)
    valid.scatter_(1, order, torch.arange(topk).expand(m, topk) < counts)
    rows = torch.where(valid.unsqueeze(-1), signs.float(), masked)
    weights = torch.randn((m, topk), generator=gen).to(torch.bfloat16).float()
    ids = torch.where(valid, torch.randint(0, 64, (m, topk), generator=gen), -1)
    return rows.to(torch.bfloat16), weights, ids.to(torch.int32)


def _two_shot_random_inputs(m: int, topk: int, hidden: int, rank: int, trial: int):
    gen = torch.Generator().manual_seed(
        TWO_SHOT_GATE_SEED + 104729 * trial + 7919 * m + rank
    )
    rows = torch.randn((m, topk, hidden), generator=gen).to(torch.bfloat16)
    weights = torch.rand((m, topk), generator=gen)
    local = torch.rand((m, topk), generator=gen) < 0.25
    ids = torch.where(local, torch.randint(0, 64, (m, topk), generator=gen), -1)
    return rows, weights, ids.to(torch.int32)


def _stock_all_reduce_plan(comm, partial: torch.Tensor) -> list:
    # Eager execution of graph-selected algorithms does not prove replay parity.
    from sglang.kernels.ops.communication.all_reduce import (
        custom_all_reduce,
        get_all_reduce_module,
    )

    nbytes = partial.numel() * partial.element_size()
    if comm.disabled or nbytes % 16 or not partial.is_contiguous():
        return []
    if comm.override_algo is not None:
        if nbytes > comm.max_size:
            return []
        variants = {(comm.override_algo, False)}
    else:
        variants = set()
        for graph in {False, bool(comm._is_graph_mode_supported)}:
            config = comm._pick_config(nbytes, graph)
            if config is None:
                return []
            variants.add((config.algo, bool(config.use_multicast)))
    plan = []
    if partial.is_cuda:
        get_all_reduce_module(partial.dtype, comm.world_size)
    for algo, multicast in sorted(variants, key=lambda v: (v[0].name, v[1])):
        name = algo.name.lower() + ("_mc" if multicast else "")
        prepared = partial.clone()

        def run(algo=algo, multicast=multicast, prepared=prepared):
            return custom_all_reduce(comm.obj, prepared, algo, use_multicast=multicast)

        plan.append((name, run))
    return plan


@torch.no_grad()
def prepare_finalize_two_shot(experts, workspace, comm) -> bool:
    return _prepare_finalize_push(experts, workspace, comm, one_shot=False)


@torch.no_grad()
def prepare_finalize_one_shot(experts, workspace, comm) -> bool:
    return _prepare_finalize_push(experts, workspace, comm, one_shot=True)


def _finalize_graph_matches(comm, partial, plan, candidate, actual) -> bool:
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=comm.device)
    torch.cuda.synchronize(comm.device)
    with comm.capture():
        with torch.cuda.graph(graph, stream=stream):
            expected = [run().clone() for _, run in plan]
            expected.append(comm.custom_all_reduce(partial).clone())
            candidate()
    valid = True
    for _ in range(2):
        graph.replay()
        with preparation_step(comm.group, "finalize graph replay comparison"):
            torch.cuda.synchronize(comm.device)
            valid &= all(_bits_equal(out, actual) for out in expected)
    return valid


def _prepare_finalize_push(experts, workspace, comm, *, one_shot: bool) -> bool:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Muse Hopper preparation must precede CUDA graph capture")
    kind = "one_shot" if one_shot else "two_shot"
    label = kind.replace("_", "-")
    shapes_attr = f"{kind}_validated_shapes"
    complete_attr = f"{kind}_gate_complete"
    with preparation_step(comm.group, f"{label} finalize preflight"):
        capacity = getattr(workspace, f"{kind}_capacity")
        previous = (
            getattr(workspace, shapes_attr)
            if getattr(workspace, complete_attr)
            else None
        )
        setattr(workspace, shapes_attr, frozenset())
        if not one_shot:
            workspace.two_shot_max_tokens = 0
        if (
            getattr(experts, "_post_expert_norm_weight", None) is None
            and getattr(experts, "post_expert_norm", None) is not None
            and hasattr(experts, "set_post_expert_norm")
        ):
            experts.set_post_expert_norm(experts.post_expert_norm)
        op = getattr(experts, "_fused_finalize_op", None)
        norm_weight = getattr(experts, "_post_expert_norm_weight", None)
        # Hopper unicast push regressed effed957 against stock NVLS, so fusion
        # there is admitted only on a multicast workspace.
        transport_ok = not getattr(
            workspace, "one_shot_gate_required", False
        ) or getattr(workspace, "multicast", False)
        eligible = tuple(
            m
            for m in (range(1, 17) if one_shot else HOPPER_VERIFY_TOKEN_COUNTS)
            if transport_ok
            and m <= capacity
            and workspace.one_shot_candidate(m) == one_shot
            and (previous is None or m in previous)
        )
        ready = op is not None and norm_weight is not None and bool(eligible)
        norm_eps = experts._post_expert_norm_eps if ready else None
        weight_first = experts._post_expert_norm_weight_first if ready else None
        config = (
            ready,
            eligible,
            norm_eps,
            weight_first,
            (tuple(norm_weight.shape), norm_weight.dtype)
            if norm_weight is not None
            else None,
            workspace.hidden_dim,
            op.topk if op is not None else None,
        )
    agree_preparation_config(comm.group, f"{label} finalize", config)
    if not ready:
        setattr(workspace, complete_attr, True)
        return False
    rank, hidden, device = workspace.rank, workspace.hidden_dim, comm.device
    topk = op.topk
    accepted = set()
    for m in eligible:
        candidate_workspace = copy(workspace)
        if not one_shot:
            candidate_workspace.two_shot_max_tokens = m
        setattr(candidate_workspace, shapes_attr, frozenset({m}))
        valid = True
        for trial in range(3):
            with preparation_step(comm.group, f"{label} finalize M={m} local/JIT"):
                if trial == 0:
                    rows, weights, ids = _two_shot_gate_inputs(m, topk, hidden, rank)
                else:
                    rows, weights, ids = _two_shot_random_inputs(
                        m, topk, hidden, rank, trial
                    )
                rows = rows.to(device).reshape(m * topk, hidden)
                weights, ids = weights.to(device), ids.to(device)
                partial = fused_post_expert_norm_weighted_sum(
                    rows.view(m, topk, hidden),
                    weights,
                    norm_weight=norm_weight,
                    eps=norm_eps,
                    weight_first=weight_first,
                    slot_expert_ids=ids,
                )
                actual = torch.empty_like(partial)
                op.forward_cute_dsl(
                    rows,
                    weights,
                    None,
                    norm_weight,
                    actual,
                    ar_workspace=candidate_workspace,
                    slot_expert_ids=ids,
                    compile_only=True,
                )
                plan = _stock_all_reduce_plan(comm, partial)
                if partial.is_cuda:
                    torch.cuda.synchronize(partial.device)
            agree_preparation_config(
                comm.group,
                f"{label} finalize M={m} AR plan",
                tuple(name for name, _ in plan),
            )
            if not plan:
                logger.warning("Muse %s M=%d has no stock custom AR plan", label, m)
                valid = False
                break
            stock = [(name, run()) for name, run in plan]

            def candidate():
                op.forward_cute_dsl(
                    rows,
                    weights,
                    None,
                    norm_weight,
                    actual,
                    ar_workspace=candidate_workspace,
                    slot_expert_ids=ids,
                )

            candidate()
            with preparation_step(comm.group, f"{label} finalize M={m} comparison"):
                stock_equal = {name: _bits_equal(out, actual) for name, out in stock}
                equal = all(stock_equal.values())
                if rank == 0:
                    diff = max(
                        (actual.float() - out.float()).abs().max().item()
                        for _, out in stock
                    )
                    record = {
                        "event": f"muse_finalize_{kind}_gate",
                        "m": m,
                        "trial": trial,
                        "equal": equal,
                        "stock_ar_equal": stock_equal,
                        "max_abs_diff": diff,
                    }
                    print(json.dumps(record), file=sys.stderr, flush=True)
            if rows.is_cuda:
                equal = (
                    _finalize_graph_matches(comm, partial, plan, candidate, actual)
                    and equal
                )
            valid = agree_all_ranks(equal, comm.group) and valid
        if valid:
            accepted.add(m)
        else:
            logger.warning(
                "Muse %s finalize M=%d rejected; retaining stock Triton finalize and TP AR",
                label,
                m,
            )
    setattr(workspace, shapes_attr, frozenset(accepted))
    if not one_shot:
        workspace.two_shot_max_tokens = max(accepted, default=0)
    setattr(workspace, complete_attr, True)
    return bool(accepted)


def _bits_equal(expected: torch.Tensor, actual: torch.Tensor) -> bool:
    return (
        expected.shape == actual.shape
        and expected.dtype == actual.dtype
        and expected.device == actual.device
        and torch.equal(
            expected.contiguous().view(torch.uint8),
            actual.contiguous().view(torch.uint8),
        )
    )


@torch.no_grad()
def prepare_hopper_unpool_gather(moes, comm, hidden_size: int) -> list[int]:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Muse Hopper preparation must precede CUDA graph capture")
    with preparation_step(comm.group, "unpool gather preflight"):
        accepted = comm._muse_unpool_gather_shapes = set()
        enabled = envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_UNPOOL_GATHER.get()
        moes = [
            moe
            for moe in moes
            if getattr(moe, "unpool_gather_boundary", None) is not None
            and getattr(moe, "post_expert_proj", None) is not None
            and moe.post_expert_proj.weight.dtype == torch.bfloat16
            and moe.unpool_gather_boundary.jit_selected()
        ]
        config = (
            enabled,
            hidden_size,
            HOPPER_VERIFY_TOKEN_COUNTS,
            tuple(tuple(moe.post_expert_proj.weight.shape) for moe in moes),
        )
    agree_preparation_config(comm.group, "unpool gather", config)
    if not enabled or not moes:
        return []
    enabled = []
    for m in HOPPER_VERIFY_TOKEN_COUNTS:
        with preparation_step(comm.group, f"unpool gather M={m} eligibility"):
            feasible = all_gather_norm_residual_feasible(comm, m, hidden_size)
            generator = torch.Generator(device=comm.device).manual_seed(
                UNPOOL_GATHER_GATE_SEED + m
            )
        if not agree_all_ranks(feasible, comm.group):
            continue
        valid = True
        for moe, _ in itertools.product(moes, range(hopper_gate_trials(m))):
            with preparation_step(comm.group, f"unpool gather M={m} local/JIT"):
                weight = moe.post_expert_proj.weight
                boundary = moe.unpool_gather_boundary
                x = torch.randn(
                    (m, weight.shape[1]),
                    generator=generator,
                    device=comm.device,
                    dtype=weight.dtype,
                )
                reachable = gemm_ag_supported(comm, x, weight)
                if reachable:
                    stream = torch.randn(
                        (m, hidden_size),
                        generator=generator,
                        device=comm.device,
                        dtype=torch.float32,
                    )
                    local = gemm_local(comm, x, weight).contiguous()
                    branch = torch.empty(
                        (m, weight.shape[0]), dtype=weight.dtype, device=comm.device
                    )
                    output = torch.empty(
                        (m, hidden_size), dtype=torch.bfloat16, device=comm.device
                    )
                    new_stream = torch.empty_like(stream)
                    kwargs = boundary.jit_kernel_kwargs()
                    _all_gather_jit_module(weight.shape[0], comm.world_size)
                    all_gather_norm_residual_preflight(comm, m, hidden_size, **kwargs)
                    if local.is_cuda:
                        torch.cuda.synchronize(local.device)
            if not agree_all_ranks(reachable, comm.group):
                valid = False
                break
            all_gather(comm, local, branch)
            actual, actual_stream = all_gather_norm_residual(
                comm, local, stream, output=output, new_stream=new_stream, **kwargs
            )
            with preparation_step(comm.group, f"unpool gather M={m} comparison"):
                expected, expected_stream, _ = boundary(
                    stream, branch, branch_dtype=torch.bfloat16
                )
                equal = _bits_equal(expected, actual) and _bits_equal(
                    expected_stream, actual_stream
                )
            valid = agree_all_ranks(equal, comm.group) and valid
        if valid:
            accepted.add((hidden_size, m))
            enabled.append(m)
        else:
            logger.warning(
                "Hopper unpool gather M=%d rejected on rank %d; retaining stock",
                m,
                comm.rank,
            )
    if comm.rank == 0:
        record = {
            "event": "muse_hopper_unpool_gather_gate",
            "hidden_size": hidden_size,
            "layers": len(moes),
            "validated_m": enabled,
        }
        print(json.dumps(record), file=sys.stderr, flush=True)
    return enabled
