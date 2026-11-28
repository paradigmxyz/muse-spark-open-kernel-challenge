# Static EPLB replicas for the Muse Spark NVFP4 Marlin experts.
#
# Why: under the tp8/ep8 deploy
# (``--tp-size 8 --ep-size 8`` with no ``--moe-a2a-backend``) the MoE runs as
# naive masked EP -- every rank routes every token, masks the experts it does
# not own to -1, and the eight partial results are summed by one all-reduce
# per MoE layer. Router skew therefore turns the single hottest rank into the
# straggler in front of each of the 28 MoE all-reduces per decode step.
# Replicating experts statically lets the dispatcher spread a hot expert's
# tokens over two ranks without touching the math: a replica carries the
# bit-exact checkpoint weights, and the physical replica chosen for a
# (token, expert) pair is a pure function of the token row and a *fixed*
# table, so all ranks always compute the same pick. There is no online
# rebalancing, no communication and no RNG in the pick, hence no way to
# desync the ranks.
#
# This mirrors the existing EPLB machinery rather than reinventing it: the
# replica pick is the same rank-invariant ``replicas[row_index % num_valid]``
# rule as ``expert_location_dispatch._topk_ids_logical_to_physical_dynamic``
# under ``rank_invariant=True``, and the table is the static form of
# ``ExpertLocationMetadata.physical_to_logical_map``. Deliberately NOT used:
# the global expert-location metadata, ``enable_eplb``, the distribution
# recorder and ``EPLBManager`` -- those are the runtime-rebalance path, and
# the Muse FP4 experts do not read the global metadata anyway (they own
# their ``_expert_map`` masking in ``muse_spark_fp4_moe.py``).
#
# Failure policy: any problem (env kill switch, malformed table,
# incompatible shapes, import error) returns ``None`` and the callers keep
# the exact unpatched behaviour. Crash-safety beats speed here.
#
# Knobs (all optional; the defaults are the recommended configuration):
#   SGLANG_MUSE_STATIC_EPLB=0            kill switch -> unpatched behaviour
#   SGLANG_MUSE_STATIC_EPLB_REDUNDANT=N  number of redundant physical slots
#                                        (default 16; (256+N) must be
#                                        divisible by ep_size)
#   SGLANG_MUSE_STATIC_EPLB_JSON=path    static table file (or inline JSON):
#                                        {"num_redundant_experts": N,
#                                         "physical_to_logical_map": [..]}
#                                        rows may be given per layer but all
#                                        rows must be identical.
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

try:
    from sglang.srt.environ import envs
except ImportError:  # standalone CPU harness without the sglang package on sys.path
    envs = None


def _cfg(flag: str, default):
    """Read a registered env knob; when this module is exec'd standalone
    (CPU test harness without the sglang package), emulate the registered
    field's os.environ semantics with the registered default."""
    if envs is not None:
        return getattr(envs, flag).get()
    raw = os.environ.get(flag)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "y", "on")
    if isinstance(default, int):
        return int(raw)  # ValueError propagates to the caller's guard
    return raw

logger = logging.getLogger(__name__)

# Master flag for the whole patch. Set to False to compile the feature out
# without reverting the code (equivalent to SGLANG_MUSE_STATIC_EPLB=0).
STATIC_EPLB_ENABLED = True

# Redundant physical expert slots added on top of the 256 logical experts.
# 16 keeps each rank at 34 of 272 slots (+6.25% MoE weights) -- the analysis's
# memory-safe rung; 32 (36/rank, +12.5%) is the next rung once the weight
# loader logs confirm the KV pool still fits under --mem-fraction-static.
DEFAULT_NUM_REDUNDANT = 16

# Upper bound on how many physical slots one logical expert may own; keeps
# the dispatch gather buffer narrow and catches pathological JSON tables.
MAX_REPLICAS_PER_LOGICAL = 8

# (num_experts, num_local_experts) -> layout | None. Memoised so the module
# construction and the weight loader always observe the very same table.
_LAYOUT_CACHE: Dict[Tuple[int, int], Optional["StaticEplbLayout"]] = {}


@dataclass(frozen=True)
class StaticEplbLayout:
    ep_size: int
    num_logical: int
    num_redundant: int
    physical_to_logical: Tuple[int, ...]

    @property
    def num_physical(self) -> int:
        return self.num_logical + self.num_redundant

    @property
    def num_local_physical(self) -> int:
        return (self.num_logical + self.num_redundant) // self.ep_size

    def physical_row(self, ep_rank: int) -> List[int]:
        """Logical expert ids owned by ``ep_rank``'s contiguous physical shard."""
        local = self.num_local_physical
        return list(self.physical_to_logical[ep_rank * local : (ep_rank + 1) * local])

    def replica_maps(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """(num_logical, R) physical ids + (num_logical,) valid counts, int32 CPU.

        Replica lists are sorted by physical id so the pick is a pure
        function of the token row with no ordering ambiguity.
        """
        per_logical: List[List[int]] = [[] for _ in range(self.num_logical)]
        for physical, logical in enumerate(self.physical_to_logical):
            per_logical[logical].append(physical)
        width = max(len(slots) for slots in per_logical)
        replica_map = torch.full((self.num_logical, width), -1, dtype=torch.int32)
        num_valid = torch.zeros(self.num_logical, dtype=torch.int32)
        for logical, slots in enumerate(per_logical):
            replica_map[logical, : len(slots)] = torch.tensor(slots, dtype=torch.int32)
            num_valid[logical] = len(slots)
        return replica_map, num_valid


def _default_physical_to_logical(
    num_logical: int, ep_size: int, num_redundant: int
) -> List[int]:
    """Deterministic no-data table: home shards + evenly spread replicas.

    Slots ``[r*local, r*local+base_local)`` hold the rank's home shard
    (logical ``r*base_local ...``), exactly like the unpatched contiguous
    layout, so the base placement is unchanged. The remaining
    ``num_redundant`` slots replicate ``num_redundant`` distinct logical
    experts spread uniformly over the index space, each placed on a rank
    other than its home rank (the whole point is to move load off the home
    rank) and balanced so every rank receives the same number of replicas.
    """
    base_local = num_logical // ep_size
    num_local = (num_logical + num_redundant) // ep_size
    replicas_per_rank = num_redundant // ep_size
    table: List[Optional[int]] = [None] * (num_logical + num_redundant)
    for rank in range(ep_size):
        for k in range(base_local):
            table[rank * num_local + k] = rank * base_local + k
    # Evenly spread candidate logicals (distinct when num_logical is a
    # multiple of num_redundant, which this model's layout provides).
    candidates = [(j * num_logical) // num_redundant for j in range(num_redundant)]
    counts = [0] * ep_size
    for j, logical in enumerate(candidates):
        home = logical // base_local
        placed = False
        for offset in range(1, ep_size):
            rank = (home + offset + j) % ep_size
            if rank == home:
                continue  # (offset + j) % ep_size == 0 would land on home
            if counts[rank] < replicas_per_rank:
                table[rank * num_local + base_local + counts[rank]] = logical
                counts[rank] += 1
                placed = True
                break
        if not placed:
            raise ValueError(
                f"static EPLB: could not place replica of expert {logical} "
                f"off its home rank {home}"
            )
    if any(count != replicas_per_rank for count in counts):
        raise ValueError(f"static EPLB: unbalanced replica placement {counts}")
    if any(slot is None for slot in table):
        raise ValueError("static EPLB: holes left in the physical table")
    return [int(slot) for slot in table]


def _validate_table(
    table: List[int], num_logical: int, ep_size: int, num_redundant: int
) -> Tuple[int, ...]:
    if len(table) != num_logical + num_redundant:
        raise ValueError(
            f"static EPLB: table has {len(table)} slots, expected "
            f"{num_logical + num_redundant}"
        )
    if any(
        (not isinstance(v, int)) or isinstance(v, bool) or not 0 <= v < num_logical
        for v in table
    ):
        raise ValueError("static EPLB: table contains out-of-range logical ids")
    counts = [0] * num_logical
    for logical in table:
        counts[logical] += 1
    if min(counts) < 1:
        missing = [i for i, c in enumerate(counts) if c == 0][:8]
        raise ValueError(
            f"static EPLB: logical experts without any physical slot: {missing}"
        )
    if max(counts) > MAX_REPLICAS_PER_LOGICAL:
        raise ValueError(
            f"static EPLB: a logical expert owns more than "
            f"{MAX_REPLICAS_PER_LOGICAL} physical slots"
        )
    return tuple(table)


def _table_from_json(payload: str, num_logical: int, ep_size: int) -> Tuple[int, ...]:
    payload_str = payload.strip()
    if payload_str.startswith("{"):
        data = json.loads(payload_str)
    else:
        data = json.loads(Path(payload_str).read_text())
    raw = data["physical_to_logical_map"]
    if raw and isinstance(raw[0], list):
        rows = raw
        if any(row != rows[0] for row in rows):
            raise ValueError("static EPLB: per-layer rows must be identical (v0)")
        raw = rows[0]
    raw_count = data.get("num_redundant_experts")
    num_redundant = (
        int(raw_count) if raw_count is not None else len(raw) - num_logical
    )
    if num_redundant <= 0 or (num_logical + num_redundant) % ep_size != 0:
        raise ValueError(f"static EPLB: bad num_redundant_experts={num_redundant}")
    return _validate_table(list(raw), num_logical, ep_size, int(num_redundant))


def _build_layout(num_experts: int, num_local_experts: int) -> Optional[StaticEplbLayout]:
    if not STATIC_EPLB_ENABLED:
        return None
    if not _cfg("SGLANG_MUSE_STATIC_EPLB", True):
        logger.info("static EPLB disabled via SGLANG_MUSE_STATIC_EPLB=0")
        return None
    ep_size = num_experts // num_local_experts
    if ep_size <= 1 or num_experts % ep_size != 0:
        return None
    try:
        num_redundant = _cfg("SGLANG_MUSE_STATIC_EPLB_REDUNDANT", DEFAULT_NUM_REDUNDANT)
    except ValueError:
        logger.warning("static EPLB: bad SGLANG_MUSE_STATIC_EPLB_REDUNDANT; off")
        return None
    payload = _cfg("SGLANG_MUSE_STATIC_EPLB_JSON", "")
    try:
        if payload:
            table = _table_from_json(payload, num_experts, ep_size)
            num_redundant = len(table) - num_experts
        else:
            if num_redundant <= 0 or num_redundant > num_experts:
                logger.warning("static EPLB: num_redundant=%d out of range; off", num_redundant)
                return None
            if (num_experts + num_redundant) % ep_size != 0:
                logger.warning(
                    "static EPLB: num_experts+num_redundant=%d not divisible by "
                    "ep_size=%d; off",
                    num_experts + num_redundant,
                    ep_size,
                )
                return None
            table = _validate_table(
                _default_physical_to_logical(num_experts, ep_size, num_redundant),
                num_experts,
                ep_size,
                num_redundant,
            )
    except Exception:
        logger.exception("static EPLB: table rejected; falling back to unpatched layout")
        return None
    layout = StaticEplbLayout(
        ep_size=ep_size,
        num_logical=num_experts,
        num_redundant=len(table) - num_experts,
        physical_to_logical=table,
    )
    logger.info(
        "static EPLB: %d logical experts + %d replicas over ep_size=%d "
        "(%d physical slots per rank; replica pick is rank-invariant)",
        num_experts,
        layout.num_redundant,
        ep_size,
        layout.num_local_physical,
    )
    return layout


def get_static_eplb_layout(
    num_experts: int, num_local_experts: int
) -> Optional[StaticEplbLayout]:
    """Return the process-wide static replica layout, or None for unpatched.

    Memoised on (num_experts, num_local_experts): the expert module and the
    weight loader always receive the identical table, and every rank builds
    it from the same deterministic source, so the ranks cannot diverge.
    """
    key = (num_experts, num_local_experts)
    if key not in _LAYOUT_CACHE:
        try:
            _LAYOUT_CACHE[key] = _build_layout(*key)
        except Exception:
            logger.exception("static EPLB: layout build failed; unpatched behaviour")
            _LAYOUT_CACHE[key] = None
    return _LAYOUT_CACHE[key]


__all__ = [
    "STATIC_EPLB_ENABLED",
    "DEFAULT_NUM_REDUNDANT",
    "StaticEplbLayout",
    "get_static_eplb_layout",
]
