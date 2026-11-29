"""Per-pass expert loads for the placement search of expert load balancing.

All ranks wait for the busiest one in a pass, so the search
(``sglang.kernels.ops.moe.expert_placement``) needs the routing of recent
passes of every batch-size class, not summed loads. Every rank sees all
tokens' routing, so the windows agree without a collective.
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# passes kept per batch-size class (rows in [2**(c-1), 2**c)), as a ring
SAMPLES_PER_CLASS = 32
# one decode pass in this many is recorded (they are many and alike)
DECODE_STRIDE = 16
# factor on a class's weight per search: without new passes it halves in about
# seven searches
_DECAY = 0.9
# the heaviest pass is scaled to this in the search, which needs the totals of
# a pass below 2**22 (their squares fit 64 bits)
_MAX_PASS_LOAD = 1 << 21


class ExpertLoadWindow:
    def __init__(
        self,
        layer_ids: List[int],
        num_experts: int,
        top_k: int,
        pass_cost: Callable[[int], Tuple[int, int, int, int]],
        device: torch.device,
    ):
        """``pass_cost(rows)`` gives ``(rows_a, cost_a, rows_b, cost_b)`` of a
        pass with that many rows: an expert with r routed rows costs
        ``ceil(r / rows_a) * cost_a + ceil(r / rows_b) * cost_b``."""
        self.layer_ids = list(layer_ids)
        self.num_experts = num_experts
        self.top_k = top_k
        # Created here, outside any graph capture, so that it is filled.
        self._one = torch.ones(1, dtype=torch.int32, device=device)
        self._layer_index = {layer_id: i for i, layer_id in enumerate(self.layer_ids)}
        self._pass_cost = pass_cost
        # class -> routed rows per expert of its passes [samples, layers, experts]
        self._routes: Dict[int, torch.Tensor] = {}
        self._rows: Dict[int, List[int]] = {}  # rows of the pass in every slot
        self._recorded: Dict[int, int] = {}  # passes written to the class so far
        self._weight: Dict[int, float] = {}  # passes the class stands for
        # Decode graphs: the routed ids of every layer, read after a replay.
        self._captured_ids: Dict[int, Dict[int, torch.Tensor]] = {}
        # Prefill passes and passes outside a graph: routed rows per expert
        # [layers, experts], keyed by (rows, prefill, captured).
        self._counts: Dict[Tuple[int, bool, bool], torch.Tensor] = {}
        self._counted: Dict[Tuple[int, bool, bool], set] = {}
        self._live_key: Optional[Tuple[int, bool, bool]] = None
        self._decode_passes = 0

    def observe(self, layer_id: int, topk_ids: torch.Tensor, prefill: bool) -> None:
        """Take the routed expert ids ``[rows, top_k]`` of all tokens of a layer.

        A decode graph only keeps a reference (its ids stay readable after every
        replay); elsewhere the rows per expert are counted here.
        """
        index = self._layer_index.get(layer_id)
        if index is None:
            return
        rows = topk_ids.shape[0]
        if torch.cuda.is_current_stream_capturing() and not prefill:
            self._captured_ids.setdefault(rows, {})[index] = topk_ids
            return
        counts = self.counts_row(layer_id, rows, prefill, topk_ids.device)
        # out of place: the ids belong to the model
        ids = topk_ids.reshape(-1).long().clamp(0, self.num_experts - 1)
        counts.scatter_add_(0, ids, self._one.expand_as(ids))

    def counts_row(
        self, layer_id: int, rows: int, prefill: bool, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Zeroed counters of a layer for a caller that counts the routes itself, or None."""
        index = self._layer_index.get(layer_id)
        capturing = torch.cuda.is_current_stream_capturing()
        if index is None or (capturing and not prefill):
            return None
        key = (rows, prefill, capturing)
        counts = self._counts.get(key)
        if counts is None:
            counts = torch.zeros(
                (len(self.layer_ids), self.num_experts),
                dtype=torch.int32,
                device=device,
            )
            self._counts[key] = counts
            self._counted[key] = set()
        if not capturing:
            if self._live_key != key:
                self._live_key = key
                self._counted[key] = set()
        counts[index].zero_()
        self._counted[key].add(index)
        return counts[index]

    def finish_pass(self, rows: int, prefill: bool, replayed: bool) -> None:
        """Called after every forward pass of the model that owns the window."""
        live_key, self._live_key = self._live_key, None
        if not prefill:
            self._decode_passes += 1
            if self._decode_passes % DECODE_STRIDE:
                return
        num_layers = len(self.layer_ids)
        routes = None
        if replayed and not prefill:
            keys = [r for r in self._captured_ids if r >= rows]
            ids_of_layer = self._captured_ids[min(keys)] if keys else {}
            if len(ids_of_layer) != num_layers:
                return
            # a copy, so the ids can be clamped in place (every routed id is valid)
            ids = torch.stack([ids_of_layer[i] for i in range(num_layers)])
            pass_rows = ids.shape[1]
            ids = ids.reshape(num_layers, -1).long().clamp_(0, self.num_experts - 1)
        else:
            if replayed:
                keys = [k for k in self._counts if k[1] and k[2] and k[0] >= rows]
                key = min(keys) if keys else None
            else:
                key = live_key
            if key is None or len(self._counted.get(key, ())) != num_layers:
                return
            routes = self._counts[key]
            pass_rows = key[0]
        cls = pass_rows.bit_length()
        if cls not in self._routes:
            device = routes.device if routes is not None else ids.device
            self._routes[cls] = torch.zeros(
                (SAMPLES_PER_CLASS, num_layers, self.num_experts),
                dtype=torch.int32,
                device=device,
            )
            self._rows[cls] = [0] * SAMPLES_PER_CLASS
            self._recorded[cls] = 0
            self._weight[cls] = 0.0
            logger.info(
                "Expert load window: first pass with %d rows (%s, %s)",
                pass_rows,
                "prefill" if prefill else "decode",
                "graph replay" if replayed else "live",
            )
        slot = self._recorded[cls] % SAMPLES_PER_CLASS
        if routes is not None:
            self._routes[cls][slot].copy_(routes)
        else:
            target = self._routes[cls][slot]
            target.zero_()
            target.scatter_add_(1, ids, self._one.view(1, 1).expand_as(ids))
        self._rows[cls][slot] = pass_rows
        self._recorded[cls] += 1
        self._weight[cls] += 1.0 if prefill else float(DECODE_STRIDE)

    def decay(self) -> None:
        """Let the mix of classes follow the load: old passes count for less."""
        for cls in self._weight:
            self._weight[cls] *= _DECAY

    def loads(self) -> Optional[torch.Tensor]:
        """Loads of the recorded passes for the placement search.

        ``[layers, passes, experts]`` int32 in ``pass_cost``'s unit, every pass
        scaled by the number of passes it stands for.
        """
        parts = []
        for cls, routes in self._routes.items():
            filled = min(self._recorded[cls], SAMPLES_PER_CLASS)
            if filled == 0 or self._weight[cls] <= 0.0:
                continue
            pass_rows = self._rows[cls][:filled]
            costs = torch.tensor(
                [self._pass_cost(rows) for rows in pass_rows], device=routes.device
            )
            rows_a, cost_a, rows_b, cost_b = (
                costs[:, i].view(-1, 1, 1) for i in range(4)
            )
            routes = routes[:filled]
            # Every layer of a pass routes each row to top_k experts; a slot that
            # does not add up was read from a buffer its pass did not write.
            expected = torch.tensor(pass_rows, device=routes.device) * self.top_k
            valid = (routes.sum(2) == expected.view(-1, 1)).all(1)
            if not bool(valid.all()):
                logger.warning(
                    "Expert load window: %d of %d passes with %s rows do not add up",
                    int((~valid).sum()),
                    filled,
                    sorted(set(pass_rows)),
                )
                keep = torch.nonzero(valid).flatten()
                if keep.numel() == 0:
                    continue
                routes = routes[keep]
                rows_a, cost_a, rows_b, cost_b = (
                    c[keep] for c in (rows_a, cost_a, rows_b, cost_b)
                )
                filled = int(keep.numel())
            load = (routes + rows_a - 1) // rows_a * cost_a
            load = load + (routes + rows_b - 1) // rows_b * cost_b
            parts.append(load.double() * (self._weight[cls] / filled))
        if not parts:
            return None
        load = torch.cat(parts)  # [passes, layers, experts]
        heaviest = float(load.sum(2).max())
        if heaviest <= 0.0:
            return None
        load = torch.round(load * (_MAX_PASS_LOAD / heaviest)).to(torch.int32)
        return load.permute(1, 0, 2).contiguous()


_window: Optional[ExpertLoadWindow] = None


def get_expert_load_window() -> Optional[ExpertLoadWindow]:
    return _window


def set_expert_load_window(window: Optional[ExpertLoadWindow]) -> None:
    global _window
    _window = window
