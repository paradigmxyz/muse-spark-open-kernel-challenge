"""Hopper (SM90) serving path for Muse Spark Open at TP8: the capability gate, the decision log, and the
column split of the replicated projections.

  AG    the replicated BF16 pooler (m <= 256), unpooler (m <= 64) and DFlash context fc (m <= 256) run through stock's
        gemm_ag: each rank's contiguous N / 8 row block, then the multicast all-gather. hopper_ag_reserve sizes the push
        slots before capture; hopper_ag_check and hopper_draft_setup gate the gather bit for bit and the numerics against FP64.
  AR    a tuning row in distributed/device_communicators/configs/custom_all_reduce_v2.py.
  SPf   with SP on, the SP exit runs the DFlash context projection on each rank's rows and gathers only
        its output (hopper_sp_exit); hopper_dflash_project passes that projected input through.
Each component runs only where hopper_unsupported() and its own conditions hold (else
stock's code runs); there, setup raises on failure. hopper_report logs every decision (rank 0).
"""

import logging
import time

import torch

HOPPER_AG_MAX_ROWS = {(4096, 8192): 256, (8192, 4096): 64, (8192, 40960): 256}
HOPPER_AG_WORLD = 8
_SYS = {"reserved": None, "fc_live": False, "features": {}, "why": None, "spf": None}
_log = logging.getLogger(__name__)


def _rank0():
    import torch.distributed as dist

    return not dist.is_initialized() or dist.get_rank() == 0


def _tp_comm():
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    return tp.ca_comm if tp.world_size > 1 else None


# TP, EP, MoE-TP, PP, attention TP the components are built for
HOPPER_LAYOUT = (8, 8, 1, 1, 8)


def hopper_layout():
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    return p.tp_size, p.moe_ep_size, p.moe_tp_size, p.pp_size, p.attn_tp_size


def hopper_unsupported():
    if _SYS["why"] is None:
        if not torch.cuda.is_available() or torch.version.hip:
            _SYS["why"] = "no CUDA device"
        elif torch.cuda.get_device_capability() != (9, 0):
            _SYS["why"] = "SM%d%d, not SM90" % torch.cuda.get_device_capability()
        elif hopper_layout() != HOPPER_LAYOUT:
            _SYS["why"] = (
                f"TP / EP / MoE-TP / PP / attention TP {hopper_layout()}, not {HOPPER_LAYOUT}"
            )
        else:
            _SYS["why"] = ""
    return _SYS["why"]


def hopper_enabled(name, why):
    _SYS["features"].setdefault(name, set()).add(why)
    return not why


def _onoff(whys):
    if whys == {""}:
        return "ON"
    return (
        ("PARTIAL" if "" in whys else "OFF")
        + " ("
        + ", ".join(sorted(whys - {""}))
        + ")"
    )


def hopper_report():
    if _rank0():
        _log.info(
            "Muse Spark Hopper path: %s",
            "; ".join(f"{k} {_onoff(v)}" for k, v in sorted(_SYS["features"].items())),
        )


def hopper_verify_rows():
    from sglang.srt.runtime_context import get_exec, get_schedule, get_spec

    reqs = (
        get_schedule().max_running_requests
        or get_exec().graph.cuda_graph_config.decode.max_bs
        or 1
    )
    return tuple(
        (get_spec().speculative_num_draft_tokens or 1) * b for b in range(1, reqs + 1)
    )


def hopper_ag_capable(device=None):
    return _SYS["reserved"] is not None or torch.cuda.get_device_capability(device) == (
        10,
        3,
    )


def hopper_ag_fits(world, m, n, k):
    return (
        _SYS["reserved"] is not None
        and world == HOPPER_AG_WORLD
        and m <= HOPPER_AG_MAX_ROWS.get((n, k), 0)
    )


def hopper_ag_bytes():
    return max(cap * n * 2 for (n, _), cap in HOPPER_AG_MAX_ROWS.items())


def hopper_ag_reserve(tp_size):
    if "AG" in _SYS["features"]:
        return
    why = hopper_unsupported()
    comm = None if why else _tp_comm()
    if not why:
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
            CustomAllReduceV2,
        )

        if (
            not isinstance(comm, CustomAllReduceV2)
            or comm.disabled
            or comm.world_size != tp_size
        ):
            why = "no live custom all-reduce on the TP group"
    if not why:
        import torch.distributed as dist

        seen = [None] * comm.world_size
        dist.all_gather_object(
            seen,
            (
                bool(comm.has_multicast),
                int(comm.max_push_size),
                int(comm.config.num_push_blocks),
            ),
            group=comm.group,
        )
        if len(set(seen)) != 1:
            raise RuntimeError(
                f"Muse Spark Hopper AG: TP ranks disagree on (multicast, push bytes, push blocks): {seen}"
            )
        if not comm.has_multicast or comm.config.num_push_blocks < 2:
            why = f"no multicast all-gather (multicast {comm.has_multicast}, push blocks {comm.config.num_push_blocks})"
    if not hopper_enabled("AG", why):
        return
    need = hopper_ag_bytes()
    comm.reserve_push_capacity(need)
    if comm.max_push_size < need:
        raise RuntimeError(
            f"Muse Spark Hopper AG: push slots {comm.max_push_size} B < {need} B (a forced push size?)"
        )
    _SYS["reserved"] = int(comm.max_push_size)


def _err(out, ref):
    d = out.double() - ref
    rows = d.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)
    return float(d.norm() / ref.norm().clamp_min(1e-30)), float(rows.max())


def _ag_case(comm, w, m, what):
    from sglang.kernels.ops.communication.muse_spark_all_gather import (
        all_gather,
        gemm_ag_supported,
    )
    from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag

    n, k = w.shape
    dev = w.device
    g = torch.Generator(device=dev)
    g.manual_seed(5100 + m)
    x = torch.randn((m, k), generator=g, device=dev, dtype=torch.float32).to(
        torch.bfloat16
    )
    if not gemm_ag_supported(comm, x, w):
        raise RuntimeError(
            f"Muse Spark Hopper AG: gemm_ag_supported declines {what} m {m} (push {comm.max_push_size} B)"
        )
    nl = n // comm.world_size
    pat = (
        (torch.arange(m * n, device=dev, dtype=torch.int64) % 251)
        .view(m, n)
        .to(torch.bfloat16)
    )
    got = torch.empty_like(pat)
    all_gather(comm, pat[:, comm.rank * nl : (comm.rank + 1) * nl], got)
    if not torch.equal(got, pat):
        bad = int((got != pat).sum())
        raise RuntimeError(
            f"Muse Spark Hopper AG: multicast all-gather corrupts {bad} of {m * n} values ({what} m {m})"
        )
    out = gemm_ag(comm, x, w)
    ref = x.double() @ w.double().T
    eo, es = _err(out, ref), _err(torch.nn.functional.linear(x, w), ref)
    if not (eo[0] <= 1.5 * es[0] + 1e-9 and eo[1] <= 2.0 * es[1] + 1e-9):
        raise RuntimeError(
            f"Muse Spark Hopper AG: {what} m {m} split error {eo} vs replicated {es} (bar 1.5x / 2x)"
        )
    return eo[0] / max(es[0], 1e-30)


def hopper_ag_check(model):
    if _SYS["reserved"] is None:
        return
    moe = next(
        (
            mod
            for mod in model.modules()
            if getattr(mod, "pre_expert_proj", None) is not None
            and getattr(mod, "post_expert_proj", None) is not None
        ),
        None,
    )
    if moe is None:
        raise RuntimeError(
            "Muse Spark Hopper AG: no MoE block with a pooler / unpooler in the model"
        )
    comm = _tp_comm()
    t0 = time.time()
    worst, cases = 0.0, 0
    with torch.inference_mode():
        for what, w in (
            ("pooler", moe.pre_expert_proj.weight),
            ("unpooler", moe.post_expert_proj.weight),
        ):
            cap = HOPPER_AG_MAX_ROWS.get(tuple(w.shape))
            if cap is None:
                raise RuntimeError(
                    f"Muse Spark Hopper AG: {what} weight {tuple(w.shape)} is not a Muse Spark Open shape"
                )
            for m in hopper_verify_rows():
                if m <= cap:
                    worst = max(worst, _ag_case(comm, w, m, what))
                    cases += 1
    torch.cuda.synchronize()
    if _rank0():
        _log.info(
            "Muse Spark Hopper AG: SM90 TP%d push %d B/slot, pooler m<=%d unpooler m<=%d fc m<=%d, %d gate cases ok "
            "(gather exact, worst error %.2fx replicated), %.1f s",
            comm.world_size,
            _SYS["reserved"],
            HOPPER_AG_MAX_ROWS[(4096, 8192)],
            HOPPER_AG_MAX_ROWS[(8192, 4096)],
            HOPPER_AG_MAX_ROWS[(8192, 40960)],
            cases,
            worst,
            time.time() - t0,
        )


def _fc_ok(dm):
    from sglang.srt.models.dflash import DFlashDraftModel

    fc = getattr(dm, "fc", None)
    return (
        type(dm).project_target_hidden is DFlashDraftModel.project_target_hidden
        and not getattr(dm, "quantizable", False)
        and isinstance(fc, torch.nn.Linear)
        and fc.bias is None
        and fc.weight.dtype == torch.bfloat16
        and tuple(fc.weight.shape) in HOPPER_AG_MAX_ROWS
    )


def hopper_dflash_project(dm, target_hidden):
    if _SYS["spf"] is dm and target_hidden.shape[-1] == dm.fc.out_features:
        return target_hidden  # SPf: hopper_sp_exit projected it on the SP shards
    if _SYS["reserved"] is not None and target_hidden.dim() == 2:
        from sglang.kernels.ops.communication.muse_spark_all_gather import (
            gemm_ag_supported,
        )
        from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag

        comm = _tp_comm()
        if (
            target_hidden.dtype == torch.bfloat16
            and _fc_ok(dm)
            and gemm_ag_supported(comm, target_hidden, dm.fc.weight)
        ):
            if not _SYS["fc_live"]:
                raise RuntimeError(
                    "Muse Spark Hopper AG: the DFlash fc ran before hopper_draft_setup checked it"
                )
            return dm.hidden_norm(gemm_ag(comm, target_hidden, dm.fc.weight))
    return dm.project_target_hidden(target_hidden)


def hopper_sp_drafter():
    return _SYS["spf"]


def hopper_draft_setup(worker):
    from sglang.srt.speculative.spec_utils import draft_tp_context

    dm = worker.draft_model
    ag = _SYS["reserved"] is not None
    with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
        if ag:
            if not _fc_ok(dm):
                fc = getattr(dm, "fc", None)
                raise RuntimeError(
                    f"Muse Spark Hopper AG: unexpected drafter projection ({type(dm).__name__}, fc "
                    f"{type(fc).__name__} {tuple(getattr(fc, 'weight', torch.empty(0)).shape)})"
                )
            comm = _tp_comm()
            t0 = time.time()
            ms = [
                m
                for m in hopper_verify_rows()
                if m <= HOPPER_AG_MAX_ROWS[tuple(dm.fc.weight.shape)]
            ]
            worst = max(_ag_case(comm, dm.fc.weight, m, "fc") for m in ms)
            _SYS["fc_live"] = True
            if _rank0():
                _log.info(
                    "Muse Spark Hopper AG fc: %d gate cases ok (gather exact, worst error %.2fx replicated), %.1f s",
                    len(ms),
                    worst,
                    time.time() - t0,
                )
    from sglang.srt.layers.muse_spark.muse_spark_hopper_sp import hopper_sp_gate

    if hopper_sp_gate() and _fc_ok(dm):
        # SPf: the SP exit projects the DFlash context on each rank's rows
        _SYS["spf"] = dm
        if _rank0():
            _log.info(
                "Muse Spark Hopper SP: DFlash context projection on the SP shards"
            )
