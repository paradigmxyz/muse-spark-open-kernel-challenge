"""DFLASH spec-v2 overlap scheduling data structures."""

import contextlib
import logging
import threading
from dataclasses import dataclass, field
from typing import List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import page_aligned_decode_alloc_lens
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.utils.common import is_pin_memory_available

logger = logging.getLogger(__name__)

_OVERLAP_PLAN_STREAMS: dict[str, torch.cuda.Stream] = {}
_PREPARE_LENGTH_BUFFER_RING_SIZE = 4
_PREPARE_LENGTH_BUFFER_LOCK = threading.Lock()
# These private ownership APIs are absent in some supported PyTorch versions.
_PREPARE_LENGTH_BUFFER_OWNERSHIP_AVAILABLE = all(
    callable(getattr(torch._C, name, None))
    for name in ("_storage_id", "_storage_Use_Count")
)
if not _PREPARE_LENGTH_BUFFER_OWNERSHIP_AVAILABLE:
    logger.warning(
        "DFLASH prepare scratch ring disabled: private PyTorch APIs "
        "torch._C._storage_id and torch._C._storage_Use_Count are not both "
        "callable; using private buffers."
    )


@dataclass
class _PrepareLengthBufferSlot:
    tensor: torch.Tensor
    completion: Optional[torch.cuda.Event] = None
    pending: bool = False

    def available(self) -> bool:
        # Count StorageImpl owners, not Python tensor references: detached/data
        # aliases need not retain the tensor from which they were derived.
        storage_id = torch._C._storage_id(self.tensor)
        return (
            not self.pending
            and torch._C._storage_Use_Count(storage_id) == 1
            and (self.completion is None or self.completion.query())
        )


@dataclass
class _PrepareLengthBufferRing:
    slots: list[Optional[_PrepareLengthBufferSlot]] = field(
        default_factory=lambda: [None] * _PREPARE_LENGTH_BUFFER_RING_SIZE
    )
    next_slot: int = 0


_PREPARE_LENGTH_BUFFER_RINGS: dict[
    tuple[torch.device, Optional[torch.cuda.Stream], str, torch.dtype, bool],
    _PrepareLengthBufferRing,
] = {}


def _borrow_prepare_length_buffer(
    bs: int,
    device: torch.device,
    stream: Optional[torch.cuda.Stream],
    name: str,
    dtype: torch.dtype,
    buffer_device: torch.device,
    pin_memory: bool,
) -> tuple[torch.Tensor, Optional[_PrepareLengthBufferSlot]]:
    if not _PREPARE_LENGTH_BUFFER_OWNERSHIP_AVAILABLE:
        return (
            torch.empty(
                (max(bs, 32),),
                dtype=dtype,
                device=buffer_device,
                pin_memory=pin_memory,
            ),
            None,
        )
    # Retain the stream itself; a recycled stream handle must not inherit a ring.
    key = (device, stream, name, dtype, pin_memory)
    with _PREPARE_LENGTH_BUFFER_LOCK:
        ring = _PREPARE_LENGTH_BUFFER_RINGS.get(key)
        if ring is None:
            ring = _PrepareLengthBufferRing()
            _PREPARE_LENGTH_BUFFER_RINGS[key] = ring
        for offset in range(_PREPARE_LENGTH_BUFFER_RING_SIZE):
            index = (ring.next_slot + offset) % _PREPARE_LENGTH_BUFFER_RING_SIZE
            slot = ring.slots[index]
            if slot is not None and not slot.available():
                continue
            if slot is None or slot.tensor.numel() < bs:
                capacity = max(bs, 32, 0 if slot is None else slot.tensor.numel() * 2)
                slot = _PrepareLengthBufferSlot(
                    torch.empty(
                        (capacity,),
                        dtype=dtype,
                        device=buffer_device,
                        pin_memory=pin_memory,
                    )
                )
                ring.slots[index] = slot
            ring.next_slot = (index + 1) % _PREPARE_LENGTH_BUFFER_RING_SIZE
            # A distinct TensorImpl makes every borrower visible to the storage
            # ownership count, including views that escape into ScheduleBatch.
            return slot.tensor.detach(), slot

    return (
        torch.empty(
            (max(bs, 32),),
            dtype=dtype,
            device=buffer_device,
            pin_memory=pin_memory,
        ),
        None,
    )


def _get_overlap_plan_stream(
    device: torch.device | str,
) -> tuple[Optional[torch.cuda.Stream], contextlib.AbstractContextManager]:
    """Return an optional plan stream/context for overlap scheduling prep kernels."""
    if not envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get():
        return None, contextlib.nullcontext()

    device_str = str(device)
    stream = _OVERLAP_PLAN_STREAMS.get(device_str)
    if stream is None:
        stream = torch.get_device_module(device_str).Stream()
        _OVERLAP_PLAN_STREAMS[device_str] = stream
    return stream, torch.get_device_module(device_str).stream(stream)


@dataclass
class DFlashDraftInputV2(SpecInput):
    """Draft-side state carried across overlap iterations (spec-v2)."""

    # Legacy Eagle-shaped fields; DFLASH relays via FutureMap so these are unused.
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    bonus_tokens: torch.Tensor
    new_seq_lens: torch.Tensor
    hidden_states: torch.Tensor
    max_top_k: int = 1
    uniform_top_k_value: Optional[int] = None
    nxt_kv_lens_cpu: Optional[torch.Tensor] = None
    nxt_kv_lens_sum: Optional[int] = None
    _prepare_batch_seq_lens_cpu_buf: Optional[torch.Tensor] = None
    _prepare_cur_kv_lens_cpu_buf: Optional[torch.Tensor] = None
    _prepare_nxt_kv_lens_cpu_buf: Optional[torch.Tensor] = None
    _prepare_cur_kv_lens_gpu_buf: Optional[torch.Tensor] = None
    _prepare_nxt_kv_lens_gpu_buf: Optional[torch.Tensor] = None
    _prepare_length_buffer_slots: tuple[_PrepareLengthBufferSlot, ...] = field(
        default=(), init=False, repr=False
    )
    _prepare_length_buffer_stream: Optional[torch.cuda.Stream] = field(
        default=None, init=False, repr=False
    )
    _prepare_capture_length_buffers: Optional[dict] = field(
        default=None, init=False, repr=False
    )

    # Filled by scheduler after dispatch.
    future_indices: Optional[torch.Tensor] = None

    verify_token_budget: Optional[int] = None

    def __post_init__(self):
        super().__init__(spec_input_type=SpecInputType.DFLASH_DRAFT)
        # Spec v2 draft state itself does not change token accounting.
        self.num_tokens_per_req = 1
        self.num_tokens_for_logprob_per_req = 1

    def _ensure_prepare_length_buffers(
        self,
        bs: int,
        device: torch.device | str,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        device = torch.device(device)
        is_cuda = device.type == "cuda"
        device_ctx = torch.cuda.device(device) if is_cuda else contextlib.nullcontext()
        with device_ctx:
            if is_cuda:
                device = torch.device("cuda", torch.cuda.current_device())
                stream = stream if stream is not None else torch.cuda.current_stream()
            elif device.type == "cpu":
                device = torch.device("cpu")
                stream = None
            stream_ctx = (
                torch.cuda.stream(stream) if is_cuda else contextlib.nullcontext()
            )
            with stream_ctx:
                capturing = is_cuda and torch.cuda.is_current_stream_capturing()
                pin_memory = is_pin_memory_available(device)
                cpu = torch.device("cpu")
                specs = (
                    ("_prepare_batch_seq_lens_cpu_buf", torch.int64, cpu, False),
                    ("_prepare_cur_kv_lens_cpu_buf", torch.int32, cpu, pin_memory),
                    ("_prepare_nxt_kv_lens_cpu_buf", torch.int32, cpu, pin_memory),
                    ("_prepare_cur_kv_lens_gpu_buf", torch.int32, device, False),
                    ("_prepare_nxt_kv_lens_gpu_buf", torch.int32, device, False),
                )
                self._prepare_length_buffer_slots = ()
                self._prepare_length_buffer_stream = None if capturing else stream
                if capturing:
                    if self._prepare_capture_length_buffers is None:
                        self._prepare_capture_length_buffers = {}
                    history = self._prepare_capture_length_buffers.setdefault(
                        (device, stream, pin_memory), []
                    )
                    buffers = history[-1] if history else None
                    if buffers is None or buffers[0].numel() < bs:
                        current = 0 if buffers is None else buffers[0].numel()
                        capacity = max(bs, 32, current * 2)
                        buffers = tuple(
                            torch.empty(
                                (capacity,),
                                dtype=dtype,
                                device=buffer_device,
                                pin_memory=pinned,
                            )
                            for _, dtype, buffer_device, pinned in specs
                        )
                        # Earlier captures can still reference an older capacity.
                        history.append(buffers)
                    for (name, _, _, _), buf in zip(specs, buffers):
                        setattr(self, name, buf)
                else:
                    slots = []
                    for name, dtype, buffer_device, pinned in specs:
                        buf, slot = _borrow_prepare_length_buffer(
                            bs, device, stream, name, dtype, buffer_device, pinned
                        )
                        setattr(self, name, buf)
                        if slot is not None:
                            slots.append(slot)
                    self._prepare_length_buffer_slots = tuple(slots)

    def _record_prepare_length_buffer_completion(self) -> None:
        if (
            self._prepare_length_buffer_stream is None
            or not self._prepare_length_buffer_slots
        ):
            return
        completion = torch.cuda.Event()
        completion.record(self._prepare_length_buffer_stream)
        for slot in self._prepare_length_buffer_slots:
            slot.completion = completion
            slot.pending = False

    @classmethod
    def create_idle_input(cls, device: torch.device) -> "DFlashDraftInputV2":
        return cls(
            topk_p=torch.empty((0, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((0, 0), device=device, dtype=torch.int64),
            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=device, dtype=torch.int64),
            hidden_states=torch.empty((0, 0), device=device, dtype=torch.float16),
        )

    def prepare_for_decode(self, batch: ScheduleBatch):
        """Allocate headroom in the shared req_to_token pool for the next DFLASH step.

        DFLASH spec-v2 uses overlap scheduling's "over-allocation" approach: we reserve
        future KV slots ahead of time so the worker can gather `out_cache_loc` directly
        from `req_to_token` without allocator backup/restore. CPU metadata intentionally
        lags by one iteration; keep it separate from the reserved upper bound that backs
        the overallocated mapping.
        """
        device = torch.device(batch.device)
        device_ctx = (
            torch.cuda.device(device)
            if device.type == "cuda"
            else contextlib.nullcontext()
        )
        with device_ctx:
            if device.type == "cuda":
                device = torch.device("cuda", torch.cuda.current_device())
            plan_stream, plan_stream_ctx = _get_overlap_plan_stream(device)
            caller_stream = (
                torch.get_device_module(device).current_stream()
                if plan_stream is not None
                else None
            )

        bs = batch.batch_size()
        if bs == 0:
            return

        batch.maybe_evict_swa()

        self._ensure_prepare_length_buffers(bs, device, stream=plan_stream)
        assert self._prepare_batch_seq_lens_cpu_buf is not None
        assert self._prepare_cur_kv_lens_cpu_buf is not None
        assert self._prepare_nxt_kv_lens_cpu_buf is not None
        assert self._prepare_cur_kv_lens_gpu_buf is not None
        assert self._prepare_nxt_kv_lens_gpu_buf is not None
        batch_seq_lens_cpu_t = self._prepare_batch_seq_lens_cpu_buf[:bs]
        cur_kv_lens_cpu_t = self._prepare_cur_kv_lens_cpu_buf[:bs]
        nxt_kv_lens_cpu_t = self._prepare_nxt_kv_lens_cpu_buf[:bs]

        # For DFLASH, each decode step needs a fixed-size verify block.
        block_size = int(get_spec().speculative_num_draft_tokens)
        if block_size <= 0:
            raise ValueError(
                f"DFLASH invalid speculative_num_draft_tokens={block_size}."
            )
        reserve = 2 * block_size
        page_size = batch.token_to_kv_pool_allocator.page_size

        cur_kv_lens, nxt_kv_lens, num_needed_tokens = page_aligned_decode_alloc_lens(
            batch.reqs,
            reserve=reserve,
            page_size=page_size,
        )

        max_top_k = 1
        uniform_top_k_value = None
        uniform_top_k = True
        nxt_kv_lens_sum = 0
        committed_seq_lens_sum = 0
        for i, (req, cur, nxt) in enumerate(zip(batch.reqs, cur_kv_lens, nxt_kv_lens)):
            committed_len = int(req.kv.kv_committed_len)
            committed_seq_lens_sum += committed_len
            top_k = int(req.sampling_params.top_k)

            batch_seq_lens_cpu_t[i] = committed_len
            cur_kv_lens_cpu_t[i] = cur
            nxt_kv_lens_cpu_t[i] = nxt

            nxt_kv_lens_sum += nxt
            if top_k > max_top_k:
                max_top_k = top_k
            if i == 0:
                uniform_top_k_value = top_k
            elif uniform_top_k and top_k != uniform_top_k_value:
                uniform_top_k = False

        self.max_top_k = max(max_top_k, 1)
        self.uniform_top_k_value = uniform_top_k_value if uniform_top_k else None

        with plan_stream_ctx:
            if plan_stream is not None and caller_stream is not None:
                # `batch.seq_lens`, `batch.req_pool_indices`, and related tensors may
                # have just been rebuilt on the scheduler stream by filter/merge ops.
                # The plan stream must wait for those writes before reading them.
                plan_stream.wait_stream(caller_stream)

            cur_kv_lens = self._prepare_cur_kv_lens_gpu_buf[:bs]
            nxt_kv_lens = self._prepare_nxt_kv_lens_gpu_buf[:bs]
            if self._prepare_length_buffer_stream is not None:
                for slot in self._prepare_length_buffer_slots:
                    slot.pending = True
            try:
                cur_kv_lens.copy_(cur_kv_lens_cpu_t, non_blocking=True)
                nxt_kv_lens.copy_(nxt_kv_lens_cpu_t, non_blocking=True)

                alloc_for_spec_decode(
                    batch.tree_cache,
                    batch.req_to_token_pool,
                    reqs=batch.reqs,
                    req_pool_indices=batch.req_pool_indices,
                    cur_kv_lens=cur_kv_lens,
                    cur_kv_lens_cpu=cur_kv_lens_cpu_t,
                    nxt_kv_lens=nxt_kv_lens,
                    nxt_kv_lens_cpu=nxt_kv_lens_cpu_t,
                    num_needed_tokens=num_needed_tokens,
                    batch=batch,
                )
            finally:
                # Stream ordering does not stop CPU writes racing pinned H2D DMA,
                # including copies already queued when KV allocation raises.
                self._record_prepare_length_buffer_completion()
        if caller_stream is not None:
            # Enqueue the dependency on the caller's stream, not inside the
            # plan-stream context, so forward work cannot observe partially
            # prepared req_to_token / KV allocation state.
            caller_stream.wait_stream(plan_stream)
        for req in batch.reqs:
            req.decode_batch_idx += 1
        # Seed committed; overlap's resolve overwrites it with the published value.
        batch.seq_lens_cpu = batch_seq_lens_cpu_t
        batch.seq_lens_sum = committed_seq_lens_sum
        self.nxt_kv_lens_cpu = nxt_kv_lens_cpu_t
        self.nxt_kv_lens_sum = nxt_kv_lens_sum

    def filter_batch(
        self,
        new_indices: torch.Tensor,
        new_indices_cpu: Optional[List[int]] = None,
    ):
        if self.nxt_kv_lens_cpu is not None:
            if new_indices_cpu is not None:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices_cpu]
            else:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices.cpu()]
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())

        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return

        self.topk_p = self.topk_p[new_indices]
        self.topk_index = self.topk_index[new_indices]
        self.bonus_tokens = self.bonus_tokens[new_indices]
        self.new_seq_lens = self.new_seq_lens[new_indices]
        self.hidden_states = self.hidden_states[new_indices]

    def merge_batch(self, spec_info: "DFlashDraftInputV2"):
        if self.nxt_kv_lens_cpu is not None:
            assert spec_info.nxt_kv_lens_cpu is not None
            self.nxt_kv_lens_cpu = torch.cat(
                [self.nxt_kv_lens_cpu, spec_info.nxt_kv_lens_cpu]
            )
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())
        elif spec_info.nxt_kv_lens_cpu is not None:
            self.nxt_kv_lens_cpu = spec_info.nxt_kv_lens_cpu
            self.nxt_kv_lens_sum = spec_info.nxt_kv_lens_sum

        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = torch.cat(
                [self.future_indices, spec_info.future_indices]
            )
            return

        self.topk_p = torch.cat([self.topk_p, spec_info.topk_p], dim=0)
        self.topk_index = torch.cat([self.topk_index, spec_info.topk_index], dim=0)
        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], dim=0
        )
        self.new_seq_lens = torch.cat(
            [self.new_seq_lens, spec_info.new_seq_lens], dim=0
        )
        self.hidden_states = torch.cat(
            [self.hidden_states, spec_info.hidden_states], dim=0
        )
