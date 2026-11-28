"""Per node, the lowest cached position with draft K/V (prefill skips draft
context below prompt_len - window); matches are cut at the first read row not
covered. A split gives the head a new id and the tail keeps its own, so marks are
also kept per child slot and per split head; an unresolved node is stale."""

import sys

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

_UNKNOWN = sys.maxsize
_MIN_COLLECT_SIZE = 1 << 14


class DraftContextMarks:
    def __init__(self, tree_core, page_size: int, *, window: int) -> None:
        self._tree_core = tree_core
        self._window = window
        self._page_size = page_size
        self._marks: dict[int, int] = {}
        self._slots: dict[tuple, int] = {}
        self._collect_at = _MIN_COLLECT_SIZE

    def insert_start(self, req) -> int:
        return max(0, len(req.origin_input_ids) - self._window)

    def valid_prefix_len(self, key, match, req) -> int:
        matched = match.device_prefix_len + match.host_hit_length
        start = self.insert_start(req)
        if matched <= start:
            return matched
        path = self._tree_core.collect_path_info([match.best_match_node])[0]
        cut = max(path[-1].path_end if path else 0, start)
        for info, mark in zip(path, self._resolve(key, path)):
            first_read = max(info.path_start, start)
            if first_read < min(info.path_end, matched) and mark > first_read:
                cut = first_read
                break
        if cut >= matched:
            return matched
        return cut // self._page_size * self._page_size

    def record_insert(self, key, result, *, start: int) -> None:
        path = self._tree_core.collect_path_info([result.last_device_node])[0]
        adopted = result.adopted_ranges.get(ComponentType.FULL, ())
        self._resolve(key, path, adopted=adopted, start=start)
        if len(self._marks) > self._collect_at:
            self._drop_dead_nodes()

    def _resolve(self, key, path, *, adopted=(), start: int = 0) -> list[int]:
        marks = []
        for info in path:
            slot = (
                info.parent_id,
                key.cache_salt,
                key.child_key_at(info.path_start, self._page_size),
            )
            mark = self._marks.get(info.node_id)
            if any(lo < info.path_end and info.path_start < hi for lo, hi in adopted):
                # A host-only node keeps its old host copy, so keep the older mark too.
                mark = start if mark is None else max(mark, start)
            elif mark is None:
                # A split head took its original's slot; its tail is its only
                # child without a slot of its own.
                mark = self._slots.get(slot)
                if mark is None:
                    mark = self._slots.get((info.parent_id, None), _UNKNOWN)
                self._slots[(info.node_id, None)] = mark
            self._marks[info.node_id] = mark
            self._slots[slot] = mark
            marks.append(mark)
        return marks

    def _drop_dead_nodes(self) -> None:
        live = set()
        for node_id in self._marks:
            try:
                self._tree_core.collect_path_info([node_id])
                live.add(node_id)
            except KeyError:
                pass
        # Slot parents are resolved nodes or a root, which is never marked.
        self._slots = {
            slot: mark
            for slot, mark in self._slots.items()
            if slot[0] in live or slot[0] not in self._marks
        }
        self._marks = {node_id: self._marks[node_id] for node_id in live}
        self._collect_at = 2 * len(live) + _MIN_COLLECT_SIZE
