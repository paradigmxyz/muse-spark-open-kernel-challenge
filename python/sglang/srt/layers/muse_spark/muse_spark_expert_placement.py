"""Static expert placement for the Muse Spark routed experts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

ENV_NAME = "SGLANG_MUSE_EXPERT_PLACEMENT"
SHIPPED_NAME = "muse_spark_expert_placement.json"
SCHEMA = 1
REPLICAS_PER_RANK = 1


class PlacementError(RuntimeError):
    """A requested placement table that cannot be used, or ranks that disagree."""


class PlacementTable:
    """A validated table: non-identity layers and replicated layers only."""

    def __init__(
        self,
        *,
        path: str,
        sha256: str,
        num_experts: int,
        ep_size: int,
        layers: Dict[int, List[int]],
        model: str = "",
        source: str = "",
        replicas: Optional[Dict[int, List[Tuple[int, int]]]] = None,
    ) -> None:
        self.path = path
        self.sha256 = sha256
        self.num_experts = num_experts
        self.ep_size = ep_size
        self.layers = layers
        self.model = model
        self.source = source
        self.replicas = replicas or {}


_cache: dict = {
    "resolved": False,
    "path": None,
    "origin": None,
    "table": None,
    "checked": None,
    "off": False,
    "placed": set(),
    "refused": set(),
    "warned": False,
    "replicated": set(),
    "replicas_refused": set(),
    "replicas_warned": False,
}


def _env_path() -> str:
    try:
        from sglang.srt.environ import envs

        return envs.SGLANG_MUSE_EXPERT_PLACEMENT.get() or ""
    except Exception:
        return os.environ.get(ENV_NAME, "")


def _locate():
    raw = _env_path()
    if raw:
        return raw, ENV_NAME
    shipped = os.path.join(os.path.dirname(os.path.abspath(__file__)), SHIPPED_NAME)
    return (shipped, "shipped file") if os.path.isfile(shipped) else (None, None)


def table_path() -> Optional[str]:
    """The file a table would come from, or None."""
    return _locate()[0]


def _layer_key(key) -> int:
    try:
        layer_idx = int(key)
    except (TypeError, ValueError):
        raise ValueError(f"layer key {key!r} is not an integer") from None
    if layer_idx < 0 or str(layer_idx) != str(key).strip():
        raise ValueError(f"layer key {key!r} is not a non-negative integer")
    return layer_idx


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_replicas(
    raw, layers: Dict[int, List[int]], num_experts: int, ep_size: int
) -> Dict[int, List[Tuple[int, int]]]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("replicas is not an object")
    per_rank = num_experts // ep_size
    want = REPLICAS_PER_RANK * ep_size
    out: Dict[int, List[Tuple[int, int]]] = {}
    for key, value in raw.items():
        layer_idx = _layer_key(key)
        if layer_idx in out:
            raise ValueError(f"replicas: layer {layer_idx} is listed twice")
        if not isinstance(value, list) or len(value) != want:
            raise ValueError(
                f"replicas: layer {layer_idx}: expected {want} [expert, rank] pairs "
                f"({REPLICAS_PER_RANK} a rank)"
            )
        phys_to_logical = layers.get(layer_idx, list(range(num_experts)))
        primary = {e: p // per_rank for p, e in enumerate(phys_to_logical)}
        pairs = []
        for pair in value:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(_is_int(v) for v in pair)
            ):
                raise ValueError(
                    f"replicas: layer {layer_idx}: {pair!r} is not an [expert, rank] pair of integers"
                )
            expert, rank = pair
            if not 0 <= expert < num_experts or not 0 <= rank < ep_size:
                raise ValueError(f"replicas: layer {layer_idx}: {pair!r} is out of range")
            if primary[expert] == rank:
                raise ValueError(
                    f"replicas: layer {layer_idx}: expert {expert} has its primary slot on rank {rank}"
                )
            pairs.append((expert, rank))
        if len({e for e, _ in pairs}) != len(pairs):
            raise ValueError(f"replicas: layer {layer_idx}: an expert is replicated twice")
        counts = [0] * ep_size
        for _, rank in pairs:
            counts[rank] += 1
        if any(c != REPLICAS_PER_RANK for c in counts):
            raise ValueError(
                f"replicas: layer {layer_idx}: replicas per rank {counts}, expected "
                f"{REPLICAS_PER_RANK} on every rank"
            )
        out[layer_idx] = sorted(pairs, key=lambda pr: (pr[1], pr[0]))
    return out


def parse_table(data: bytes, path: str) -> PlacementTable:
    """Parse and validate the file bytes; raises ValueError on any problem."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"not valid JSON: {exc}") from None
    if not isinstance(doc, dict):
        raise ValueError("the top level is not an object")
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"schema is {doc.get('schema')!r}, expected {SCHEMA}")
    num_experts, ep_size = doc.get("num_experts"), doc.get("ep_size")
    for key, value in (("num_experts", num_experts), ("ep_size", ep_size)):
        if not _is_int(value) or value <= 0:
            raise ValueError(f"{key} is {value!r}, expected a positive integer")
    if num_experts % ep_size:
        raise ValueError(f"num_experts {num_experts} is not a multiple of ep_size {ep_size}")
    raw_layers = doc.get("layers")
    if not isinstance(raw_layers, dict):
        raise ValueError("layers is not an object")
    identity = list(range(num_experts))
    layers: Dict[int, List[int]] = {}
    seen = set()
    for key, value in raw_layers.items():
        layer_idx = _layer_key(key)
        if layer_idx in seen:
            raise ValueError(f"layer {layer_idx} is listed twice")
        seen.add(layer_idx)
        if not isinstance(value, list) or len(value) != num_experts:
            raise ValueError(f"layer {layer_idx}: expected a list of {num_experts} ints")
        if any(not _is_int(v) for v in value):
            raise ValueError(f"layer {layer_idx}: entries must be integers")
        if sorted(value) != identity:
            raise ValueError(f"layer {layer_idx}: not a permutation of range({num_experts})")
        if value != identity:
            layers[layer_idx] = list(value)
    replicas = _parse_replicas(doc.get("replicas"), layers, num_experts, ep_size)
    return PlacementTable(
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        num_experts=num_experts,
        ep_size=ep_size,
        layers=layers,
        model=str(doc.get("model", "")),
        source=str(doc.get("source", "")),
        replicas=replicas,
    )


def _resolve() -> Optional[PlacementTable]:
    if _cache["resolved"]:
        return _cache["table"]
    path, origin = _locate()
    table = None
    if path is not None:
        try:
            with open(path, "rb") as f:
                data = f.read()
            table = parse_table(data, path)
        except (OSError, ValueError) as exc:
            raise PlacementError(
                f"Muse expert placement table {path} (from the {origin}) is unusable: "
                f"{exc}. Fix the file, or unset {ENV_NAME} and remove any "
                f"{SHIPPED_NAME} next to {os.path.abspath(__file__)} to serve "
                "without a table."
            ) from None
    _cache.update(resolved=True, path=path, origin=origin, table=table)
    return table


def requested() -> bool:
    """Whether a table was asked for (env var set, or a shipped file present)."""
    _resolve()
    return _cache["path"] is not None


def strict() -> bool:
    """Whether the table was named by the env var (strict) rather than shipped."""
    _resolve()
    return _cache["origin"] == ENV_NAME


def _not_for_this_deployment(message: str, *args) -> None:
    if strict():
        raise PlacementError(message % args)
    if not _cache["warned"]:
        _cache["warned"] = True
        logger.info(message + "; the shipped table is not used for it", *args)


def _shape_ok(table: PlacementTable, layer_idx: int, num_experts: int, ep_size: int) -> bool:
    shape = (num_experts, ep_size)
    if _cache["checked"] is None:
        if (table.num_experts, table.ep_size) != shape:
            _not_for_this_deployment(
                "Muse expert placement table %s (from the %s) is for num_experts=%d, "
                "ep_size=%d, but the model has num_experts=%d, ep_size=%d",
                table.path, _cache["origin"], table.num_experts, table.ep_size,
                num_experts, ep_size,
            )
            _cache["off"] = True
            return False
        _cache["checked"] = shape
        logger.info(
            "Muse expert placement table: %s (from the %s, sha256 %s, source %r), "
            "%d non-identity layers, %d replicated layers",
            table.path,
            _cache["origin"],
            table.sha256,
            table.source,
            len(table.layers),
            len(table.replicas),
        )
    elif _cache["checked"] != shape:
        _not_for_this_deployment(
            "Muse expert placement: layer %d has num_experts=%d, ep_size=%d, unlike "
            "the first MoE layer %s; one table cannot place both",
            layer_idx, num_experts, ep_size, _cache["checked"],
        )
        return False
    return True


def load_placement(
    layer_idx: int,
    num_experts: int,
    ep_size: int,
    unsupported: Optional[str] = None,
) -> Optional[List[int]]:
    """``phys_to_logical`` of one MoE layer, or None for the identity."""
    table = _resolve()
    if table is None or _cache["off"]:
        return None
    if not _shape_ok(table, layer_idx, num_experts, ep_size):
        return None
    phys_to_logical = table.layers.get(int(layer_idx))
    if phys_to_logical is None and int(layer_idx) in _cache["replicated"]:
        phys_to_logical = list(range(num_experts))
    if phys_to_logical is None:
        return None
    if unsupported:
        _cache["refused"].add(int(layer_idx))
        if not _cache["warned"]:
            _cache["warned"] = True
            (logger.warning if strict() else logger.info)(
                "Muse expert placement table %s is not applied to layer %d: %s. "
                "Every such layer keeps the identity placement",
                table.path,
                layer_idx,
                unsupported,
            )
        return None
    _cache["placed"].add(int(layer_idx))
    return list(phys_to_logical)


def replicas_listed(layer_idx: int) -> bool:
    """Whether the requested table lists replicas for this layer (reads the file once)."""
    table = _resolve()
    return table is not None and not _cache["off"] and int(layer_idx) in table.replicas


def load_replicas(
    layer_idx: int,
    num_experts: int,
    ep_size: int,
    unsupported: Optional[str] = None,
) -> Optional[List[Tuple[int, int]]]:
    """``[(logical expert, rank), ...]`` of one layer's replicas, or None."""
    table = _resolve()
    if table is None or _cache["off"] or not table.replicas:
        return None
    if not _shape_ok(table, layer_idx, num_experts, ep_size):
        return None
    pairs = table.replicas.get(int(layer_idx))
    if pairs is None:
        return None
    if unsupported:
        replicas_unusable(layer_idx, unsupported, allocated=False)
        return None
    _cache["replicated"].add(int(layer_idx))
    return list(pairs)


def replicas_unusable(layer_idx: int, reason: str, allocated: bool = True) -> None:
    """A layer's replicas cannot be served."""
    table = _resolve()
    if allocated and strict():
        raise PlacementError(
            f"Muse expert replicas of {table.path} cannot be served on layer "
            f"{layer_idx}: {reason}"
        )
    _cache["replicas_refused"].add(int(layer_idx))
    if not _cache["replicas_warned"]:
        _cache["replicas_warned"] = True
        (logger.warning if strict() else logger.info)(
            "Muse expert replicas of %s are not served on layer %d: %s. Every such "
            "layer keeps its placement without replicas",
            table.path,
            layer_idx,
            reason,
        )


def in_effect() -> bool:
    """Whether this process applies the table to at least one layer."""
    return _resolve() is not None and not _cache["off"] and bool(
        _cache["placed"] or _cache["replicated"]
    )


def check_needed(any_placed: bool) -> bool:
    """Whether the model compares placement digests across ranks after loading."""
    if _resolve() is None:
        return False
    if strict():
        return True
    return not _cache["off"] and bool(any_placed)


def table_info() -> Optional[dict]:
    """``{"path", "sha256"}`` of the table in effect (some layer placed), or None."""
    table = _resolve()
    if not in_effect():
        return None
    return {"path": table.path, "sha256": table.sha256}


def table_layers() -> List[int]:
    """Layer indices the table places (non-identity rows), or [] without a table."""
    table = _resolve()
    return sorted(table.layers) if table is not None else []


def table_replica_layers() -> List[int]:
    """Layer indices the table gives replicas, or [] without a table."""
    table = _resolve()
    return sorted(table.replicas) if table is not None else []


def refused_layers() -> List[int]:
    """Table layers whose experts could not take the table (see load_placement)."""
    return sorted(_cache["refused"])


def refused_replica_layers() -> List[int]:
    """Table layers whose replicas are not served (see load_replicas)."""
    return sorted(_cache["replicas_refused"])


def _canonical_replicas(replicas: Mapping[int, object]) -> dict:
    return json.loads(json.dumps({str(k): v for k, v in sorted(replicas.items())}))


def digest(
    placements: Mapping[int, Sequence[int]],
    replicas: Optional[Mapping[int, object]] = None,
) -> str:
    """sha256 of what this rank holds: the table file (or none), each placed row,
    and, when any, each replicated layer's replicas (the model passes the pairs
    and whether this rank serves them)."""
    info = table_info()
    doc = {
        "table": info["sha256"] if info else None,
        "layers": {str(k): list(v) for k, v in sorted(placements.items())},
    }
    if replicas:
        doc["replicas"] = _canonical_replicas(replicas)
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def replica_digest(replicas: Mapping[int, object]) -> str:
    """sha256 of the replicas a model serves, by layer: the replica table digest of the logs."""
    doc = _canonical_replicas(replicas)
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def check_ranks_agree(
    group,
    placements: Mapping[int, Sequence[int]],
    replicas: Optional[Mapping[int, object]] = None,
) -> str:
    """Raise PlacementError on every rank unless all ranks of ``group`` agree."""
    mine = digest(placements, replicas)
    world = int(getattr(group, "world_size", 1) or 1) if group is not None else 1
    if world <= 1:
        return mine
    info = table_info()
    summary = (
        f"digest {mine[:16]}, table {info['sha256'][:12] if info else 'none'}, "
        f"{len(placements)} placed layers, {len(replicas or {})} replicated layers"
    )
    gathered = group.all_gather_object((mine, summary))
    if any(item[0] != mine for item in gathered):
        raise PlacementError(
            "Muse expert placement differs across the TP ranks, which would drop "
            "some experts and count others twice: "
            + "; ".join(f"rank {i}: {item[1]}" for i, item in enumerate(gathered))
        )
    return mine


def local_logical_ids(
    phys_to_logical: Sequence[int], ep_rank: int, num_local_experts: int
) -> List[int]:
    """Logical experts held by local slots ``0 .. num_local_experts - 1`` of a rank."""
    start = ep_rank * num_local_experts
    return list(phys_to_logical[start : start + num_local_experts])


def local_replica_ids(replicas: Optional[Sequence], ep_rank: int) -> List[int]:
    """Logical experts held by a rank's replica slots, in slot order."""
    return [int(e) for e, rank in (replicas or ()) if int(rank) == int(ep_rank)]


def local_slot_logical_ids(
    phys_to_logical: Sequence[int],
    ep_rank: int,
    num_local_experts: int,
    replicas: Optional[Sequence] = None,
) -> List[int]:
    """Logical experts of every local slot of a rank: its primaries, then its replicas."""
    return local_logical_ids(
        phys_to_logical, ep_rank, num_local_experts
    ) + local_replica_ids(replicas, ep_rank)


def replica_edges(
    phys_to_logical: Sequence[int],
    replicas: Sequence,
    num_experts: int,
    ep_size: int,
) -> Dict[str, List[int]]:
    """The replicated experts of a layer as edges between two ranks, in replica slot order."""
    per_rank = num_experts // ep_size
    phys_of = {int(e): p for p, e in enumerate(phys_to_logical)}
    out = {"logical": [], "primary_phys": [], "primary_rank": [], "replica_rank": [],
           "replica_phys": []}
    slot = [0] * ep_size
    for expert, rank in sorted(replicas, key=lambda pr: (int(pr[1]), int(pr[0]))):
        expert, rank = int(expert), int(rank)
        k = REPLICAS_PER_RANK * rank + slot[rank]
        slot[rank] += 1
        p = phys_of[expert]
        out["logical"].append(expert)
        out["primary_phys"].append(p)
        out["primary_rank"].append(p // per_rank)
        out["replica_rank"].append(rank)
        out["replica_phys"].append(num_experts + k)
    return out


def prefill_expert_map(
    replicas: Sequence, ep_rank: int, num_experts: int, ep_size: int
) -> List[int]:
    """This rank's local slot of every physical id, primaries and replicas (-1 elsewhere)."""
    per_rank = num_experts // ep_size
    out = [-1] * (num_experts + REPLICAS_PER_RANK * ep_size)
    for j in range(per_rank):
        out[ep_rank * per_rank + j] = j
    for j in range(REPLICAS_PER_RANK):
        out[num_experts + REPLICAS_PER_RANK * ep_rank + j] = per_rank + j
    if len(local_replica_ids(replicas, ep_rank)) != REPLICAS_PER_RANK:
        raise PlacementError(f"rank {ep_rank} does not hold {REPLICAS_PER_RANK} replicas")
    return out


def copy_expert_rows(param, loaded_weight, rows: Sequence[int]) -> None:
    """``param[j] = loaded_weight[rows[j]]`` for every local slot ``j``."""
    if param.shape[0] != len(rows) or tuple(param.shape[1:]) != tuple(
        loaded_weight.shape[1:]
    ):
        raise RuntimeError(
            f"Expert placement shape mismatch: parameter={tuple(param.shape)}, "
            f"checkpoint={tuple(loaded_weight.shape)}, local rows={len(rows)}"
        )
    data = param.data
    for j, row in enumerate(rows):
        data[j].copy_(loaded_weight[row])


def reset_for_tests() -> None:
    """Forget the cached table (tests only)."""
    _cache.update(
        resolved=False,
        path=None,
        origin=None,
        table=None,
        checked=None,
        off=False,
        placed=set(),
        refused=set(),
        warned=False,
        replicated=set(),
        replicas_refused=set(),
        replicas_warned=False,
    )


__all__ = [
    "ENV_NAME",
    "REPLICAS_PER_RANK",
    "SHIPPED_NAME",
    "PlacementError",
    "PlacementTable",
    "check_needed",
    "check_ranks_agree",
    "copy_expert_rows",
    "digest",
    "in_effect",
    "load_placement",
    "load_replicas",
    "local_logical_ids",
    "local_replica_ids",
    "local_slot_logical_ids",
    "parse_table",
    "prefill_expert_map",
    "refused_layers",
    "refused_replica_layers",
    "replica_digest",
    "replica_edges",
    "replicas_listed",
    "replicas_unusable",
    "requested",
    "strict",
    "table_info",
    "table_layers",
    "table_path",
    "table_replica_layers",
]
