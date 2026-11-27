from __future__ import annotations
import logging
from typing import Optional
import torch
import torch.distributed
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
logger = logging.getLogger(__name__)
MAX_TOKENS = 16384
MAX_N = 8192
_SLOTS = 2
_SMALL_BLOCK_VECS = 1 << 20
_CFG_SMALL = (132, 256)
_CFG_LARGE = (264, 256)
@cache_once
def _jit_module(world_size: int) -> "object":
    args = make_cpp_args(world_size)
    return load_jit(
        "muse_spark_prefill_push_gather",
        *args,
        cuda_files=["muse_spark/prefill_push_gather.cuh"],
        cuda_wrappers=[
            ("run", f"MuseSparkPrefillPushGather<{args}>::run"),
            ("run_join", f"MuseSparkPrefillPushGather<{args}>::run_join"),
            ("ce_publish", f"MuseSparkPrefillPushGather<{args}>::ce_publish"),
            ("ce_wait", f"MuseSparkPrefillPushGather<{args}>::ce_wait"),
        ],
        extra_cuda_cflags=["-O3"],
    )
class _PrefillPushArena:
    def __init__(self, world_size: int, rank: int, slot_bytes: int, raw8: "object",
                 dsts: torch.Tensor, flags: torch.Tensor, state: torch.Tensor):
        self.world_size = world_size
        self.rank = rank
        self.slot_bytes = slot_bytes
        self.raw8 = raw8
        self.dsts = dsts
        self.dst_ints = [int(x) for x in dsts.tolist()]
        self.flags = flags
        self.state = state
        self.module = _jit_module(world_size)
_ARENA: Optional[_PrefillPushArena] = None
_INIT_TRIED = False
_ENGAGED_LOGGED = False
def _try_alloc(group_name: str, device: torch.device, slot_bytes: int) -> torch.Tensor:
    from torch._C._distributed_c10d import _SymmetricMemory
    if torch.__version__ < "2.11.0":
        import torch.distributed._symmetric_memory as torch_symm_mem
        torch_symm_mem.enable_symm_mem_for_group(group_name)
    total = _SLOTS * slot_bytes + 256
    return _SymmetricMemory.empty_strided_p2p(
        (total,), (1,), torch.uint8, device, group_name
    )
def init_prefill_push_gather() -> None:
    global _ARENA, _INIT_TRIED, _ENGAGED_LOGGED
    if _INIT_TRIED:
        return
    _INIT_TRIED = True
    try:
        from sglang.srt.distributed import get_parallel
        parallel = get_parallel()
        world = parallel.tp_size
        if world not in (4, 8) or not torch.cuda.is_available():
            return
        rank = parallel.tp_group.rank_in_group
        device = torch.device("cuda", torch.cuda.current_device())
        group_name = parallel.tp_group.device_group.group_name
        slot_bytes = MAX_TOKENS * MAX_N * 2
        try:
            raw8 = _try_alloc(group_name, device, slot_bytes)
            ok = torch.ones(1, dtype=torch.int32, device=device)
        except Exception as e:
            logger.info("prefill push-gather arena unavailable: %s", e)
            ok = torch.zeros(1, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            ok, op=torch.distributed.ReduceOp.MIN, group=parallel.tp_group.device_group
        )
        if not bool(ok.item()):
            return
        from torch._C._distributed_c10d import _SymmetricMemory
        try:
            symm = _SymmetricMemory.rendezvous(
                raw8[: _SLOTS * slot_bytes].view(torch.bfloat16)
            )
            bases = symm.buffer_ptrs
            dsts = torch.tensor(bases, dtype=torch.int64, device=device)
            flags = torch.tensor(
                [bases[p] + _SLOTS * slot_bytes for p in range(world)],
                dtype=torch.int64,
                device=device,
            )
            ok2 = torch.ones(1, dtype=torch.int32, device=device)
        except Exception as e:
            logger.info("prefill push-gather rendezvous failed: %s", e)
            ok2 = torch.zeros(1, dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            ok2, op=torch.distributed.ReduceOp.MIN,
            group=parallel.tp_group.device_group,
        )
        if not bool(ok2.item()):
            return
        # state: cumulative cells 0/1, then per-sender wait-state at 2 + slot*W + j.
        raw8[_SLOTS * slot_bytes : _SLOTS * slot_bytes + 256].view(torch.int64).zero_()
        state = torch.zeros(2 + 2 * world, dtype=torch.int64, device=device)
        torch.distributed.barrier(group=parallel.tp_group.device_group)
        _ARENA = _PrefillPushArena(
            world_size=world, rank=rank, slot_bytes=slot_bytes, raw8=raw8,
            dsts=dsts, flags=flags, state=state,
        )
        if not _ENGAGED_LOGGED:
            _ENGAGED_LOGGED = True
            logger.info(
                "prefill push-gather engaged: world=%d slots=%d slot_bytes=%d",
                world, _SLOTS, slot_bytes,
            )
    except Exception as e:
        logger.warning("prefill push-gather init failed (%s); using the NCCL gather", e)
        _ARENA = None
def prefill_push_gather(
    local: torch.Tensor, n: int, site: int
) -> Optional[torch.Tensor]:
    arena = _ARENA
    if arena is None or local.dtype != torch.bfloat16:
        return None
    m_chunk, _k = local.shape
    world = arena.world_size
    m_pad = m_chunk * world
    if m_chunk < 1 or (m_chunk * n) % 8 != 0 or m_pad * n * 2 > arena.slot_bytes:
        return None
    slot = site % _SLOTS
    grid, block = (
        _CFG_LARGE if m_chunk * n > _SMALL_BLOCK_VECS * 8 else _CFG_SMALL
    )
    arena.module.run(
        local.contiguous(), arena.dsts, arena.flags, arena.state,
        slot, grid, block, arena.rank * m_chunk * n * 2,
        arena.rank, arena.slot_bytes,
    )
    base = slot * arena.slot_bytes
    return (
        arena.raw8[base : base + m_pad * n * 2]
        .view(torch.bfloat16)
        .view(m_pad, n)
    )
def prefill_push_gather_join(
    local_both: torch.Tensor, site: int
) -> Optional[torch.Tensor]:
    arena = _ARENA
    if (
        arena is None
        or local_both.dtype != torch.float32
        or not local_both.is_contiguous()
    ):
        return None
    m_chunk, two_e = local_both.shape
    if two_e % 2 != 0:
        return None
    e = two_e // 2
    n = two_e  # bf16 cols of the pushed view: 2 per fp32 expert col
    world = arena.world_size
    m_pad = m_chunk * world
    if (
        m_chunk < 1
        or e % 4 != 0
        or (m_chunk * n) % 8 != 0
        or m_pad * n * 2 > arena.slot_bytes
    ):
        return None
    slot = site % _SLOTS
    grid, block = (
        _CFG_LARGE if m_chunk * n > _SMALL_BLOCK_VECS * 8 else _CFG_SMALL
    )
    arena.module.run_join(
        local_both, arena.dsts, arena.flags, arena.state,
        slot, grid, block, arena.rank * m_chunk * n * 2,
        arena.rank, arena.slot_bytes,
    )
    base = slot * arena.slot_bytes
    return (
        arena.raw8[base : base + m_pad * n * 2]
        .view(torch.bfloat16)
        .view(m_pad, n)
    )
_CE_MEMS: Optional[object] = None
_LAZYSELF_LOGGED = False
_CE_MEMS_TRIED = False
_CE_STREAM: Optional[torch.cuda.Stream] = None
_CE_KIND: Optional[int] = None
def _ce_mems():
    global _CE_MEMS, _CE_MEMS_TRIED
    if _CE_MEMS_TRIED:
        return _CE_MEMS
    _CE_MEMS_TRIED = True
    try:
        import ctypes
        import ctypes.util
        import glob as _glob
        import os as _os
        cands = []
        root = _os.path.dirname(_os.path.dirname(torch.__file__))
        for _pat in (
            "nvidia/cuda_runtime/lib/libcudart.so*",
            "nvidia/cuda_runtime/lib/libcudart*.so*",
        ):
            cands += _glob.glob(_os.path.join(root, _pat))
        cands += [
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/lib/x86_64-linux-gnu/libcudart.so",
        ]
        _c = ctypes.util.find_library("cudart")
        if _c:
            cands.append(_c)
        for _p in cands:
            try:
                lib = ctypes.CDLL(_p)
                break
            except OSError:
                continue
        else:
            raise RuntimeError(f"libcudart not found; tried {cands}")
        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cudaMemcpyAsync.restype = ctypes.c_int
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        _CE_MEMS = lib
    except Exception as e:  # noqa: BLE001 - any miss parks the route
        logger.info("copy-engine memcpys unavailable (%s); the SM push stays", e)
        _CE_MEMS = None
    return _CE_MEMS
class PrefillPushSplitPending:
    __slots__ = ("shard", "m_chunk", "n", "slot", "grid", "world", "rank")
    def __init__(self, shard, m_chunk, n, slot, grid, world, rank):
        self.shard = shard
        self.m_chunk = m_chunk
        self.n = n
        self.slot = slot
        self.grid = grid
        self.world = world
        self.rank = rank
    def _view(self):
        arena = _ARENA
        base = self.slot * arena.slot_bytes
        m_pad = self.m_chunk * arena.world_size
        return (
            arena.raw8[base : base + m_pad * self.n * 2]
            .view(torch.bfloat16)
            .view(m_pad, self.n)
        )
    def remote_blocks(self):
        arena = _ARENA
        torch.cuda.current_stream().wait_stream(_CE_STREAM)
        arena.module.ce_wait(
            arena.flags, arena.state, self.slot, self.grid, arena.rank
        )
        view = self._view()
        r = arena.rank
        mc = self.m_chunk
        return view[: r * mc], view[(r + 1) * mc :]
    def arrival(self):
        """(sender, rows) per peer block in staggered arrival order (sender
        (r-k)%W at step k), gated on that sender's per-copy flag; folds the
        call's remaining state (own per-sender cell, cumulative) and joins
        the CE stream."""
        arena = _ARENA
        view = self._view()
        mc = self.m_chunk
        r, w = arena.rank, arena.world_size
        cell = 2 + self.slot * w
        for k in range(1, w):
            j = (r - k) % w
            arena.module.ce_wait(arena.flags, arena.state, cell + j, self.grid, r)
            yield j, view[j * mc:(j + 1) * mc]
        arena.module.ce_wait(arena.flags, arena.state, cell + r, self.grid, r)
        arena.module.ce_wait(arena.flags, arena.state, self.slot, self.grid, r)
        torch.cuda.current_stream().wait_stream(_CE_STREAM)
    def gather(self):
        """Join + cumulative wait, fold the per-sender state this call
        advanced (else the next per-block wait would pass early), then the
        lazily-self-written gathered view."""
        self.remote_blocks()
        arena = _ARENA
        cell = 2 + self.slot * arena.world_size
        for j in range(arena.world_size):
            arena.module.ce_wait(arena.flags, arena.state, cell + j, self.grid, arena.rank)
        view = self._view()
        r = arena.rank
        mc = self.m_chunk
        view[r * mc : (r + 1) * mc].copy_(self.shard)
        return view
def prefill_push_gather_ce(
    local: torch.Tensor, n: int, site: int
) -> Optional[PrefillPushSplitPending]:
    arena = _ARENA
    lib = _ce_mems()
    if arena is None or lib is None or local.dtype != torch.bfloat16:
        return None
    m_chunk, _k = local.shape
    world = arena.world_size
    m_pad = m_chunk * world
    if m_chunk < 1 or (m_chunk * n) % 8 != 0 or m_pad * n * 2 > arena.slot_bytes:
        return None
    slot = site % _SLOTS
    grid, _block = (
        _CFG_LARGE if m_chunk * n > _SMALL_BLOCK_VECS * 8 else _CFG_SMALL
    )
    global _CE_STREAM
    if _CE_STREAM is None:
        _CE_STREAM = torch.cuda.Stream()
    shard = local.contiguous()
    nbytes = m_chunk * n * 2
    base_off = arena.rank * nbytes
    cur = torch.cuda.current_stream()
    with torch.cuda.stream(_CE_STREAM):
        _CE_STREAM.wait_stream(cur)
        dsts = arena.dst_ints
        kind = 4
        for i in range(world):
            p = (arena.rank + i) % world
            if p == arena.rank:
                global _LAZYSELF_LOGGED
                if not _LAZYSELF_LOGGED:
                    _LAZYSELF_LOGGED = True
                    logger.info(
                        "ce_lazyself engaged: own-rank self-copy skipped on "
                        "the CE push (gather() writes it lazily)"
                    )
                continue
            rc = lib.cudaMemcpyAsync(
                dsts[p] + slot * arena.slot_bytes + base_off,
                shard.data_ptr(), nbytes, kind, _CE_STREAM.cuda_stream,
            )
            if rc != 0:
                raise RuntimeError(
                    f"CE push memcpy to rank {p} failed: rc={rc} "
                    f"{lib.cudaGetErrorString(rc).decode()}"
                )
            # Per-copy publish (after this copy): the consumer runs each block as it lands.
            arena.module.ce_publish(arena.flags, slot, grid, p, arena.rank)
        # ce_lazyself skips the own copy, but the own cells still advance by grid.
        arena.module.ce_publish(arena.flags, slot, grid, arena.rank, arena.rank)
    return PrefillPushSplitPending(shard, m_chunk, n, slot, grid, world, arena.rank)
