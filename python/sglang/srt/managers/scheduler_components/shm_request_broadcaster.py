from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel
if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.shm_broadcast import MessageQueue
logger = logging.getLogger(__name__)
_MAX_CHUNK_BYTES = 1 << 22
_MAX_CHUNKS = 6
@dataclass
class ShmRequestBroadcaster:
    mq: MessageQueue
    is_writer: bool
    @staticmethod
    def maybe_create() -> Optional[ShmRequestBroadcaster]:
        from sglang.srt.distributed.device_communicators.shm_broadcast import (
            MessageQueue,
        )
        from sglang.srt.distributed.parallel_state import in_the_same_node_as
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        if not envs.SGLANG_USE_SHM_REQUEST_BROADCAST.get():
            return None
        if ElasticEPStateManager.instance() is not None:
            return None
        parallel = get_parallel()
        if parallel.attn_dp_enabled or parallel.attn_cp_size > 1:
            return None
        if parallel.pp_size > 1 or parallel.tp_size <= 1:
            return None
        tp_group = parallel.tp_group
        if not all(in_the_same_node_as(tp_group.cpu_group, source_rank=0)):
            return None
        mq = MessageQueue.create_from_process_group(
            tp_group.cpu_group, _MAX_CHUNK_BYTES, _MAX_CHUNKS
        )
        logger.info(
            "TP request broadcast uses the shared-memory ring "
            "(world_size=%d, writer_rank=%s, chunk_bytes=%d, chunks=%d); "
            "per-step gloo broadcast_pyobj is bypassed",
            parallel.tp_size,
            tp_group.ranks[0],
            _MAX_CHUNK_BYTES,
            _MAX_CHUNKS,
        )
        return ShmRequestBroadcaster(mq=mq, is_writer=tp_group.rank == 0)
    def broadcast(self, recv_reqs: Optional[List]) -> List:
        if self.is_writer:
            self.mq.enqueue(recv_reqs if recv_reqs is not None else [])
            return recv_reqs
        return self.mq.dequeue()
