import logging
from typing import Callable, List, Optional, Tuple
import torch
logger = logging.getLogger(__name__)
ENABLED = True
FLUSH_STEPS = 512
BUCKET_EDGES = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)
TAG = "[accept-hist]"
SAMPLING_TAG = "[sampling]"
_MAX_ROWS = 4096
def bucket_of(bs: int) -> int:
    for index, edge in enumerate(BUCKET_EDGES):
        if bs <= edge:
            return index
    return len(BUCKET_EDGES) - 1
def sampling_line(sampling_info, *, verify: str) -> str:
    if sampling_info is None:
        return f"{SAMPLING_TAG} no sampling info verify={verify}"
    fields = (sampling_info.temperatures, sampling_info.top_ps, sampling_info.top_ks, sampling_info.min_ps)
    low_high = [(f"{float(v.min()):g}", f"{float(v.max()):g}") for v in fields]
    t, p, k, m = (low if low == high else f"{low}..{high}" for low, high in low_high)
    return f"{SAMPLING_TAG} bs={fields[0].numel()} greedy={sampling_info.is_all_greedy} temperature={t} top_p={p} top_k={k} min_p={m} verify={verify}"
def format_line(counters: List[List[List[int]]], *, steps: int) -> str:
    parts = []
    for edge, per_source in zip(BUCKET_EDGES, counters):
        if not any(per_source[0][1:]) and not any(per_source[1][1:]):
            continue
        parts.append(f"b{edge}=" + ";".join("/".join(str(v) for v in source[1:]) for source in per_source))
    return f"{TAG} steps={steps} " + " ".join(parts)
class AcceptHistogram:
    def __init__(
        self, *, device, block_size: int, flush_steps: int = FLUSH_STEPS, emit: Callable[[str], None] = logger.info
    ) -> None:
        self._block_size = block_size
        self._width = block_size + 1
        self._flush_steps = flush_steps
        self._emit = emit
        self._counters = torch.zeros((len(BUCKET_EDGES), 2, self._width), dtype=torch.int32, device=device)
        self._ones = torch.ones(_MAX_ROWS, dtype=torch.int32, device=device)
        on_gpu = torch.device(device).type == "cuda"
        self._host = torch.zeros_like(self._counters, device="cpu")
        self._event = None
        if on_gpu:
            self._host = self._host.pin_memory()
            self._event = torch.cuda.Event()
        self._steps = 0
        self._pending_steps: Optional[int] = None
    def observe(self, *, bs: int, num_accept_tokens: torch.Tensor, lookup_rows: Optional[torch.Tensor] = None) -> None:
        if bs == 0 or bs > _MAX_ROWS:
            return
        index = num_accept_tokens.to(torch.int64).clamp(0, self._block_size)
        if lookup_rows is not None:
            index = index + lookup_rows.to(torch.int64) * self._width
        self._counters[bucket_of(bs)].view(-1).index_add_(0, index, self._ones[:bs])
        self._steps += 1
        self._poll()
        if self._steps >= self._flush_steps and self._pending_steps is None:
            self._request_flush()
    def _request_flush(self) -> None:
        self._host.copy_(self._counters, non_blocking=self._event is not None)
        if self._event is not None:
            self._event.record()
        self._counters.zero_()
        self._pending_steps, self._steps = self._steps, 0
    def _poll(self) -> None:
        if self._pending_steps is None or (self._event is not None and not self._event.query()):
            return
        self._emit(format_line(self._host.tolist(), steps=self._pending_steps))
        self._pending_steps = None
def parse_line(line: str) -> Optional[Tuple[int, dict]]:
    start = line.find(TAG)
    if start < 0:
        return None
    fields = line[start + len(TAG) :].split()
    steps = int(fields[0].split("=")[1])
    buckets = {}
    for field in fields[1:]:
        name, _, values = field.partition("=")
        dflash, lookup = values.split(";")
        buckets[int(name[1:])] = (
            [int(v) for v in dflash.split("/")],
            [int(v) for v in lookup.split("/")],
        )
    return steps, buckets
