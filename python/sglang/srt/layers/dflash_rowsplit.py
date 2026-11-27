"""Row-parallel dense projection with a construction-time cost policy."""

import math
import time
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Calibration:
    """Cost priors for SM90; transport is sampled at startup across ranks.

    Scale compute credit by the local SM count. Unsupported devices or
    unusable samples retain replicated projection. The margin reserves
    extra measured transport cost; the priors are not hardware limits.
    """

    # Units: saved GEMM FLOPs, received ring bytes, ring steps,
    # materialized bytes and launch overhead. Not universal rates.
    compute_flops_s: float = 700e12
    gather_bytes_s: float = 250e9
    step_latency_s: float = 41e-6
    copy_bytes_s: float = 1e12
    launch_s: float = 50e-6
    margin: float = 1.25

    def valid(self):
        return all(
            math.isfinite(v) and v > 0
            for v in (
                self.compute_flops_s,
                self.gather_bytes_s,
                self.step_latency_s,
                self.copy_bytes_s,
                self.launch_s,
            )
        ) and (math.isfinite(self.margin) and self.margin >= 1)


DEFAULT_CALIBRATION = Calibration()
# Last consensuated sample. None keeps every consumer replicated.
MEASURED_CALIBRATION = None
_REFERENCE_SMS = 132


def _rate_sample(sample):
    """Four finite positive rates: gather, step, copy, launch."""
    return (
        isinstance(sample, tuple)
        and len(sample) == 4
        and all(
            isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in sample
        )
    )


def projection_admits_rows(owner, base_projection):
    """Whether this draft's own fc is a per-row map.

    The flag covers the function the class actually runs. Replacing
    ``project_target_hidden`` drops an ancestor's declaration: that
    subclass admits the split only by setting the flag on its own body.
    A subclass that keeps the function keeps the declaration. With no
    declaration, only the base function qualifies. Shape and cost are
    checked by the caller after this gate.
    """
    cls = type(owner)
    current = getattr(cls, "project_target_hidden", None)
    if current is base_projection:
        for ancestor in cls.mro():
            if "fc_admits_row_split" in ancestor.__dict__:
                return ancestor.__dict__["fc_admits_row_split"] is True
        return True
    defining = None
    for ancestor in cls.mro():
        if ancestor.__dict__.get("project_target_hidden", None) is current:
            defining = ancestor
            break
    if defining is None:
        return False
    for ancestor in cls.mro():
        if "fc_admits_row_split" in ancestor.__dict__:
            return ancestor.__dict__["fc_admits_row_split"] is True
        if ancestor is defining:
            return False
    return False


def devices_agree(records):
    """True when every rank reported the same supported device tuple."""
    if not records or any(record is None or len(record) < 5 for record in records):
        return False
    heads = [record[:5] for record in records]
    head = heads[0]
    return (
        len(set(heads)) == 1
        and head[4] is True
        and type(head[2]) is int
        and head[2] > 0
    )


def consensus_rates(samples):
    """Slowest bandwidth and highest latency. None if any sample is unusable."""
    if not samples or any(not _rate_sample(sample) for sample in samples):
        return None
    return (
        min(sample[0] for sample in samples),
        max(sample[1] for sample in samples),
        min(sample[2] for sample in samples),
        max(sample[3] for sample in samples),
    )


# Byte counts of the startup probe. Not a sequence length.
_PROBE_LARGE_BYTES = 4 * 1024 * 1024
_PROBE_SMALL_BYTES = 64 * 1024
_PROBE_ITERS = 3


def _positive_spread(samples):
    if len(samples) != _PROBE_ITERS or min(samples) <= 0:
        return None
    if not all(math.isfinite(value) for value in samples):
        return None
    if max(samples) > min(samples) * 4:
        return None
    return max(samples)


def prepare_transport(group):
    """Allocate and validate all probe storage before the readiness consensus.

    The in-place group operation is the same transport used by all_gather,
    with its output allocated here rather than inside each timed call.
    No collective runs here. Local CUDA work is drained before reporting
    readiness so allocation and initialization errors can veto every rank.
    """
    world = group.world_size
    gather = getattr(group, "all_gather_into_tensor", None)
    if type(world) is not int or world < 2 or not callable(gather):
        raise ValueError("unsupported probe group")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.cuda.current_device()
    sizes = (_PROBE_SMALL_BYTES // 4, _PROBE_LARGE_BYTES // 4)
    if min(sizes) <= 0 or _PROBE_ITERS <= 0:
        raise ValueError("invalid probe sizes")
    small, large = (torch.empty(n, dtype=torch.float32, device=device) for n in sizes)
    mirror = torch.empty_like(large)
    one = torch.empty(1, dtype=torch.float32, device=device)
    outputs = tuple(
        torch.empty(n * world, dtype=torch.float32, device=device) for n in sizes
    )
    for tensor, n in zip(
        (small, large, *outputs), (*sizes, *(n * world for n in sizes))
    ):
        if tensor.numel() != n or not tensor.is_contiguous():
            raise ValueError("invalid probe buffer")
    mirror.copy_(large)
    one.fill_(0)
    torch.cuda.synchronize()
    return small, large, mirror, one, outputs, gather


def measure_transport(all_gather, prepared=None):
    """Sample copy, launch and collective payload on this rank.

    Storage was prepared before the Gloo readiness agreement.
    Both gathers use fixed shapes and a fixed iteration count, including
    the warmup, so every rank that enters issues the same collectives.
    Interpretation happens after those calls. No device name is read.
    Returns None when the sample is not stable enough to trust.
    """
    if prepared is None:
        return None
    small, large, mirror, one, outputs, gather = prepared
    small_n, large_n = small.numel(), large.numel()

    def all_gather(tensor, dim):
        output = outputs[0] if tensor is small else outputs[1]
        gather(output, tensor)
        return output

    def paced(op):
        op()
        times = []
        result = None
        for _ in range(_PROBE_ITERS):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = op()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - started)
        return _positive_spread(times), result

    small_s, small_out = paced(lambda: all_gather(small, dim=0))
    large_s, large_out = paced(lambda: all_gather(large, dim=0))
    copy_s, _ = paced(lambda: mirror.copy_(large))
    launch_s, _ = paced(lambda: one.fill_(0))
    if None in (small_s, large_s, copy_s, launch_s, small_out, large_out):
        return None
    if large_out.shape[0] % large_n or small_out.shape[0] % small_n:
        return None
    world = large_out.shape[0] // large_n
    if world < 2 or small_out.shape[0] // small_n != world or large_s <= small_s:
        return None
    moved = (world - 1) * (_PROBE_LARGE_BYTES - _PROBE_SMALL_BYTES)
    gather_bytes_s = moved / (large_s - small_s)
    fixed = small_s - (world - 1) * _PROBE_SMALL_BYTES / gather_bytes_s
    if fixed <= 0 or not math.isfinite(gather_bytes_s):
        return None
    sample = (
        gather_bytes_s,
        fixed / (world - 1),
        _PROBE_LARGE_BYTES / copy_s,
        launch_s,
    )
    if not _rate_sample(sample):
        return None
    return sample


def _calibration_for_device(major, sms, rates):
    """Scale the compute prior. Refuse the plan when ``rates`` is unusable.

    ``rates`` is the consensuated gather bytes/s, step seconds, copy bytes/s
    and launch seconds. None, or a non-positive sample, keeps the replicated
    projection, including when the startup sample did not agree across ranks.
    Compute capability other than 9, or an SM count that is not a positive
    int, also refuses. The reference SM count only scales the 700 TFLOP/s
    compute prior. No product name is read.
    """
    if major != 9 or type(sms) is not int or sms <= 0 or not _rate_sample(rates):
        return None
    return replace(
        DEFAULT_CALIBRATION,
        compute_flops_s=700e12 * (sms / _REFERENCE_SMS),
        gather_bytes_s=rates[0],
        step_latency_s=rates[1],
        copy_bytes_s=rates[2],
        launch_s=rates[3],
    )


def shape_cost(m, k, h, world, element_bytes, calibration=DEFAULT_CALIBRATION):
    """Compare avoided GEMM FLOPs with ring transport and copy costs.

    The critical rank computes ceil(M/world) rows, including padding. Charge
    all received output bytes, a materialization of the full gathered output,
    and a padded input block when needed. RMSNorm savings are not credited.
    No token-count threshold or divisibility requirement is used.
    """
    if (
        min(m, k, h, element_bytes) <= 0
        or world < 2
        or calibration is None
        or not calibration.valid()
    ):
        return dict(rows=0, saved_s=0.0, overhead_s=math.inf, scratch_bytes=0)
    rows = (m + world - 1) // world
    saved_flops = 2 * (m - rows) * k * h
    received = rows * (world - 1) * h * element_bytes
    output = rows * world * h * element_bytes
    padding_copy = rows * k * element_bytes if m % world else 0
    overhead = (
        (world - 1) * calibration.step_latency_s
        + received / calibration.gather_bytes_s
        + (output + padding_copy) / calibration.copy_bytes_s
        + calibration.launch_s
    )
    return dict(
        rows=rows,
        saved_s=saved_flops / calibration.compute_flops_s,
        overhead_s=overhead * calibration.margin,
        scratch_bytes=output + rows * (k + 3 * h) * element_bytes,
    )


def project_rows(x, project, *, world, rank, all_gather):
    """Reassemble normalized rows from replicated inputs and model weights.

    Admission is group-uniform at the caller. Collective errors propagate without retries.
    Changing GEMM M can change bits: numerical approval is a separate gate.
    """
    if world < 2 or all_gather is None:
        return project(x)
    if not 0 <= rank < world or x.ndim != 2:
        raise ValueError("invalid row-parallel projection layout")
    m = x.shape[0]
    if m == 0:
        return project(x)
    rows = (m + world - 1) // world
    start = min(rank * rows, m)
    local = x[start : min(start + rows, m)]
    if local.shape[0] != rows:
        local = F.pad(local, (0, 0, 0, rows - local.shape[0]))
    normalized = project(local).contiguous()
    return all_gather(normalized, dim=0)[:m]


@dataclass(frozen=True)
class RowPlan:
    world: int
    memory_bytes: int
    available: bool
    calibration: object = DEFAULT_CALIBRATION


def validate_capacity(records):
    """Every rank derives the same fallback, including unsupported ranks."""
    disabled = RowPlan(len(records), 0, False)
    if not records or any(record is None for record in records):
        return disabled
    capacities = [record[:4] for record in records]
    policies = [record[5] for record in records]
    if (
        len(set(capacities)) != 1
        or any(policy != policies[0] for policy in policies)
        or not all(record[4] for record in records)
        or policies[0] is None
        or not policies[0].valid()
    ):
        return disabled
    return RowPlan(len(records), capacities[0][3], True, policies[0])


def build_plan(group):
    """Optional optimization: unsupported groups always retain stock.

    One CPU consensus on supported gloo groups includes local CUDA failures;
    no rank skips that consensus because of its local device capability.
    A local exception still enters the gathers when the CPU group exists,
    carrying an unusable record or sample. Transport is measured only after
    every rank reported the same supported device, and a probe exception is
    an unusable sample, not a return that leaves the others blocked.
    If any sample is unusable, every rank keeps the replicated projection.

    ``all_gather_object`` runs here, before forward and capture. Every rank
    must construct this module in the same order.
    """
    global MEASURED_CALIBRATION
    MEASURED_CALIBRATION = None
    world = getattr(group, "world_size", 1)
    disabled = RowPlan(world, 0, False)
    cpu_group = getattr(group, "cpu_group", None)
    gate_error = False
    initialized = False
    backend = None
    try:
        initialized = bool(torch.distributed.is_initialized())
        if world >= 2 and initialized and cpu_group is not None:
            backend = torch.distributed.get_backend(cpu_group)
    except Exception:
        gate_error = True
    if world < 2 or cpu_group is None:
        return disabled
    if not gate_error and (not initialized or backend != "gloo"):
        return disabled
    record = (0, 0, 0, 0, False, None)
    if not gate_error:
        try:
            device_group = getattr(group, "device_group", None)
            if (
                device_group is not None
                and torch.distributed.get_backend(device_group) == "nccl"
                and callable(getattr(group, "all_gather", None))
                and torch.cuda.is_available()
            ):
                props = torch.cuda.get_device_properties(torch.cuda.current_device())
                sms = props.multi_processor_count
                record = (
                    props.major,
                    props.minor,
                    sms,
                    props.total_memory,
                    props.major == 9 and type(sms) is int and sms > 0,
                    None,
                )
        except Exception:
            record = (0, 0, 0, 0, False, None)
    try:
        records = [None] * world
        torch.distributed.all_gather_object(records, record, group=cpu_group)
        agree = len(records) == world and devices_agree(records)
        if agree:
            prepared = None
            try:
                prepared = prepare_transport(group)
            except Exception:
                pass
            ready = [None] * world
            torch.distributed.all_gather_object(
                ready, prepared is not None, group=cpu_group
            )
            if len(ready) != world or not all(value is True for value in ready):
                return disabled
            try:
                sample = measure_transport(group.all_gather, prepared)
            except Exception:
                sample = None
            samples = [None] * world
            torch.distributed.all_gather_object(samples, sample, group=cpu_group)
            if len(samples) != world:
                return disabled
            calibration = _calibration_for_device(
                records[0][0], records[0][2], consensus_rates(samples)
            )
            if calibration is None:
                return disabled
            MEASURED_CALIBRATION = calibration
            return RowPlan(world, records[0][3], True, calibration)
        return disabled
    except Exception:
        return disabled


def admit(plan, m, k, h, dtype):
    """Use only replicated metadata and the immutable construction consensus."""
    if not plan.available or dtype != torch.bfloat16:
        return False
    estimate = shape_cost(m, k, h, plan.world, 2, plan.calibration)
    return (
        estimate["saved_s"] > estimate["overhead_s"]
        and estimate["scratch_bytes"] <= plan.memory_bytes // 16
    )
