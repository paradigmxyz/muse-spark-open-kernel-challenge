"""Graph-aware single-device execution lane.

One persistent activation lease per device; resident weights are immutable. Host locks serialize enqueue;
completion-event dependencies order *GPU* consumers across different streams.
No tensor or prepared weight state is attached to an expert layer.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import threading

from ._policy import HIDDEN, TOPK, LOCAL, WAVE, wave_ranges

ROOT = Path(__file__).resolve().parent
SHMEM = 227 * 1024
_POOLS = {}
_POOL_LOCK = threading.Lock()
_CURRENT = ContextVar("muse_native_prefill_lane",default=None)


@lru_cache(maxsize=1)
def _build():
    from torch.utils.cpp_extension import load_inline
    from sglang.kernels.jit.utils import get_activation_cuda_cflags
    cuda = "#define MOE_FAST_SCALE 0\n#define MOE_MARLIN_OPERANDS 1\n" + (ROOT/"native_moe.cu").read_text()
    cpp = (ROOT/"bindings.cpp").read_text()
    flags = ["-O3","-std=c++20","-gencode=arch=compute_90a,code=sm_90a",
             *get_activation_cuda_cflags()]
    name = "muse_native_prefill_draft_"+hashlib.sha256((cpp+cuda+repr(flags)).encode()).hexdigest()[:16]
    os.environ.setdefault("MAX_JOBS","2")
    return load_inline(name,cpp_sources=cpp,cuda_sources=cuda,
                       functions=["moe_gather_plan","moe_fused","moe_init"],
                       extra_cuda_cflags=flags,verbose=False)


class _Lane:
    def __init__(self, device):
        self.device = device
        self.lock = threading.RLock()
        self.ready = False
        self.event_recorded = False
        self._notice_mask = 0
        self._notices = []

    def _note_binding(self, x, packed):
        if self._notice_mask == 3:
            return
        try:
            import torch
            capturing = torch.cuda.is_current_stream_capturing()
            bit = 2 if capturing else 1
            if not self._notice_mask & bit:
                self._notice_mask |= bit
                self._notices.append((len(x), str(x.dtype), str(packed.dtype), capturing))
        except Exception:
            self._notice_mask = 3
            self._notices = []

    def _drain_notices(self):
        if not self._notices:
            return
        try:
            with self.lock:
                notices, self._notices = self._notices, []
            import logging
            for notice in notices:
                logging.getLogger(__name__).info(
                    "Muse native binding returned Mwave=%d dtype=%s packed=%s capture=%s",
                    *notice)
        except Exception:
            self._notice_mask = 3
            self._notices = []

    def prepare(self):
        import torch
        if self.ready:
            return
        self.module = _build()
        maxrows = WAVE*TOPK+LOCAL*32
        maxtiles = WAVE*TOPK//32+64
        def empty(shape,dtype):
            return torch.empty(shape,dtype=dtype,device=self.device)
        self.xt = empty((maxrows,HIDDEN),torch.bfloat16)
        self.mid = torch.empty_like(self.xt)
        # G2 writes only after every G1 reader of the tile finishes.
        self.y = self.xt
        self.lid = empty((WAVE,TOPK),torch.int32)
        self.pos,self.rrow = torch.empty_like(self.lid),torch.empty_like(self.lid)
        self.counts = empty(LOCAL,torch.int32)
        self.offsets,self.rows = torch.empty_like(self.counts),torch.empty_like(self.counts)
        self.tiles = empty((maxtiles,4),torch.int32)
        self.ntiles = empty(1,torch.int32)
        self.counters = empty(maxtiles+1,torch.int32)
        self.zero_norm = torch.zeros(HIDDEN,dtype=torch.bfloat16,device=self.device)
        self.empty_i = empty(0,torch.int32)
        self.empty_f = empty(0,torch.float32)
        self.empty_b = empty(0,torch.bfloat16)
        self.empty_dbg = empty(0,torch.int64)
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.completion = torch.cuda.Event()
        self.module.moe_init(SHMEM)
        self.ready = True

    def wait(self, stream):
        if self.event_recorded:
            stream.wait_event(self.completion)

    def record(self, stream):
        self.completion.record(stream)
        self.event_recorded = True

    def project(self, x, ids, local_start, w13, w2, gs13, gs2):
        import triton
        from ._route import bucket
        n = len(x)
        lid,pos,rrow = self.lid[:n],self.pos[:n],self.rrow[:n]
        self.counts.zero_()
        bucket[(triton.cdiv(n*TOPK,256),)](
            ids,lid,pos,self.counts,n*TOPK,local_start,256,
            COUNTERS=self.counters, NUM_COUNTERS=self.counters.numel(),
            IDS_ROW_STRIDE=ids.stride(0))
        self.module.moe_gather_plan(
            x,self.zero_norm,lid,pos,self.counts,self.xt,rrow,self.offsets,
            self.tiles,self.ntiles,self.rows,1|(1<<8),self.empty_i,self.empty_i)
        self.module.moe_fused(
            w13,w2,self.xt,self.mid,self.y,self.tiles,self.ntiles,
            gs13,gs2,self.sms,SHMEM,self.counters[:1],self.counters[1:],
            self.empty_dbg,1<<8,self.empty_i,self.empty_i,rrow,lid,self.empty_f,
            self.zero_norm,self.empty_b)
        self._note_binding(x, w13)


        return self.y,rrow,lid


def _pool(device):
    key = device.index
    with _POOL_LOCK:
        if key not in _POOLS:
            _POOLS[key] = _Lane(device)
        return _POOLS[key]


@contextmanager
def graph_session(stream, *, prepare):
    """Prepare outside capture; protect every capture/replay logical lane."""
    import torch
    current = _CURRENT.get()
    if current is not None:
        if current.device != stream.device or current.owner_stream != stream.cuda_stream:
            raise RuntimeError("Nested native lease changed execution stream/device")
        yield
        return
    lane = _pool(stream.device)


    try:
        with lane.lock, torch.cuda.device(lane.device), torch.cuda.stream(stream):
            if prepare:
                lane.prepare()
            if not lane.ready:
                raise RuntimeError("Native prefill graph lane was not prepared before capture")
            lane.wait(stream)
            token = _CURRENT.set(lane)
            lane.owner_stream = stream.cuda_stream
            try:
                yield
            finally:
                _CURRENT.reset(token)
                lane.record(stream)
    finally:
        lane._drain_notices()



def _forward(lane,layer,x,scores,ids,norm,eps,weight_first,finalizer):
    import torch
    if getattr(layer,"_native_weight_storage_ready",False):
        w13,w2 = layer.native_w13_packed,layer.native_w2_packed
    else:

        return None

    gs13 = layer.native_w13_weight_scale_2_fp32
    gs2 = layer.native_w2_weight_scale_2_fp32
    output = torch.empty_like(x)
    for begin,end in wave_ranges(len(x)):
        rows,rrow,lid = lane.project(
            x[begin:end], ids[begin:end], layer.local_expert_offset, w13, w2, gs13, gs2
        )
        finalizer(rows,scores[begin:end],norm_weight=norm,eps=eps,
                  weight_first=weight_first,slot_expert_ids=lid,
                  row_map=rrow,out=output[begin:end])
        del rows,rrow,lid
    return output


def run(layer,x,scores,ids,norm,eps,weight_first,finalizer):
    import torch
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    lane = _CURRENT.get()
    if lane is not None:
        if lane.device != x.device or not lane.ready:
            raise RuntimeError("Native graph context/device contract violated")
        return _forward(lane,layer,x,scores,ids,norm,eps,weight_first,finalizer)


    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        stream = torch.cuda.current_stream(x.device)
        lane = _pool(x.device)
        if not lane.lock.acquire(blocking=False):
            return None
        try:
            lane.prepare()
            lane.wait(stream)
            try:
                return _forward(lane,layer,x,scores,ids,norm,eps,weight_first,finalizer)
            finally:
                lane.record(stream)
        finally:
            lane.lock.release()
            lane._drain_notices()
