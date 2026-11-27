import logging

import torch

from sglang.srt.layers.muse_spark.hopper import SP_ROWS_BLOCK_ROWS, SP_ROWS_STORE_CTAS
from sglang.srt.layers.muse_spark.hopper.cuda_ext import built, pg_ext
from sglang.srt.layers.muse_spark.hopper.sp import hopper_sp

try:
    from cuda.bindings import driver as cu
    from cuda.bindings import runtime as rt
except ImportError:
    cu = rt = None

logger = logging.getLogger(__name__)
# Copy-engine all-gather crossed over between 1024 and 2048 rows per shard.
AG_MIN_ROWS = 2048
_PG_RANK_CAP = 1 << 3


class RowBlocks:
    def __init__(self, W, R, K, dtype, device, block, group=1):
        self.shape, self.dtype = (W * R, K), dtype
        self.device, self.block, self.group = device, block, group


class _Buffers:
    def __init__(self, buf, group_name, world, rows, hidden):
        from torch.distributed import _symmetric_memory as symm_mem

        n, self.buf = world * rows * hidden, buf
        h = self.hdl = symm_mem.rendezvous(buf, group_name)
        self.rank, self.world = h.rank, h.world_size
        if self.world != world:
            raise RuntimeError(f"symm-mem world {self.world} != TP world {world}")
        self.rows, self.hidden, self.ep = rows, hidden, 0
        self.pr = None
        self.rows_keep = self.rows_half = None
        b16 = torch.bfloat16
        self.g, self.o, self.f = [
            [h.get_buffer(p, (s,), dt, o) for p in range(world)]
            for s, dt, o in ((n, b16, 0), (n, b16, n), (world, torch.int32, n))
        ]
        self.stream = torch.cuda.Stream(priority=-1)
        self.bstream = torch.cuda.Stream(priority=-1)
        self.mc = int(getattr(h, "multicast_ptr", 0) or 0) if rt else 0

    def barrier(self, s=None):
        if s is None:
            self.hdl.barrier(channel=0)
        else:
            with torch.cuda.stream(s):
                self.hdl.barrier(channel=0)


def _buffers(tp_group, hidden, device):
    sp = hopper_sp()
    if sp.ce is not None or sp.ce_failed:
        return sp.ce
    if torch.cuda.is_current_stream_capturing():
        return None
    from torch.distributed import _symmetric_memory as symm_mem

    from sglang.srt.layers.muse_spark.hopper.ext_coll import agree, agreed

    world = tp_group.world_size
    rows = (sp.max_tokens + world - 1) // world
    nb = 4 * world * (rows * hidden + 1)
    buf = agreed(lambda: symm_mem.empty(nb, dtype=torch.uint8, device=device))
    gn = tp_group.device_group.group_name
    st = sp.ce = (
        None if buf is None else agreed(lambda: _Buffers(buf, gn, world, rows, hidden))
    )
    if st is None:
        logger.warning("SP copy-engine collectives unavailable; using fused/NCCL path.")
        sp.ce_failed = True
    elif not (agree(st.mc) and built()) or not agreed(lambda: _mc_copy_ok(st)):
        st.mc = 0
    if st and cu and all(agreed(lambda: _flags_ok(st, i)) for i in range(3)):
        st.ep = 1
    # pg_plan has a 3-bit rank field; larger groups keep the routed-token cut.
    if st and st.mc and world <= _PG_RANK_CAP:
        st.pr = agreed(lambda: _probe(st, tp_group, device))
    return st


def _probe(st, tp_group, device):
    from sglang.srt.layers.muse_spark.hopper.cuda_ext import fmha_ext
    from sglang.srt.layers.muse_spark.hopper.ext_coll import mc_alloc

    a = mc_alloc(tp_group.device_group.group_name, device, 16, dtype=torch.int64)
    if a:
        st.acc = a[0].new_zeros(2)
        fmha_ext().busy(st.acc)
        a[0].zero_()
        torch.cuda.synchronize()
        return a[0], int(a[1].multicast_ptr)


def speeds(reset=False):
    st = hopper_sp().ce
    pr = None if st is None else st.pr
    if pr and reset:
        st.acc.zero_()
    return pr and pr[0]


def _mc_copy(st, at, src):
    if st.rank == 0:
        pg_ext().rows_mc(src, st.mc + at * 2, SP_ROWS_STORE_CTAS)
        return
    s = torch.cuda.current_stream().cuda_stream
    k = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    (err,) = rt.cudaMemcpyAsync(st.mc + at * 2, src.data_ptr(), src.numel() * 2, k, s)
    if err != rt.cudaError_t.cudaSuccess:
        raise RuntimeError(f"multicast copy: {err}")


def _mc_copy_ok(st):
    dev, b16 = st.buf.device, torch.bfloat16
    _mc_copy(st, st.rank * 8, torch.full((8,), st.rank, dtype=b16, device=dev))
    st.barrier()
    want = torch.arange(st.world, dtype=b16, device=dev).repeat_interleave(8)
    return torch.equal(st.g[st.rank][: 8 * st.world], want) or None


def mem(op, stream, f, i, v):
    (err,) = op(stream.cuda_stream, f.data_ptr() + 4 * i, v & 0xFFFFFFFF, 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"stream memory op: {err}")


def _flags_ok(st, phase):
    s, f = torch.cuda.current_stream(), st.f[st.rank]
    if phase == 0:
        f.zero_()
    ok = phase < 2 or f.tolist() == [1] * st.world
    for p in range(st.world):
        if phase == 1:
            mem(cu.cuStreamWriteValue32, s, st.f[p], st.rank, 1)
        elif phase and ok:
            mem(cu.cuStreamWaitValue32, s, f, p, 1)
    torch.cuda.synchronize()
    return ok or None


def _order(me, W):
    return [(me + s) % W for s in range(1, W)]


def _eligible(st, rows, width, dtype):
    ok = st is not None and rows <= st.rows and width <= st.hidden
    return ok and dtype == torch.bfloat16


def rows_gather(rows, width, dtype, make_block, side_stream=None):
    """Multicast blocks as the current stream produces them.

    Readers can consume the first three quarters after the early barrier.
    """
    state = hopper_sp().ce
    if state is None or not _eligible(state, rows, width, dtype) or not state.mc:
        return None
    if state.rows_keep is not None:
        join_rows_gather()
    current = torch.cuda.current_stream()
    copy_stream, barrier_stream = state.stream, state.bstream
    copy_stream.wait_stream(current)
    blocks = []
    block_count = max(1, rows // SP_ROWS_BLOCK_ROWS)
    early_blocks = block_count - (block_count + 3) // 4
    for block in range(block_count):
        start = rows * block // block_count
        end = rows * (block + 1) // block_count
        blocks.append(make_block(start, end).contiguous())
        copy_stream.wait_stream(current)
        with torch.cuda.stream(copy_stream):
            _mc_copy(state, (state.rank * rows + start) * width, blocks[-1])
        if side_stream is not None and block == 0 and block_count > 1:
            side_stream.wait_stream(current)
        if block + 1 == early_blocks:
            barrier_stream.wait_stream(copy_stream)
            with torch.cuda.stream(barrier_stream):
                state.hdl.barrier(channel=2)
            state.rows_half = (rows, end)
    # rank 0 drains rows_mc: its first gather beside its last store slows that store ~2x
    if state.rank == 0:
        current.wait_stream(copy_stream)
    with torch.cuda.stream(copy_stream):
        state.barrier()
    state.rows_keep = blocks
    return state.g[state.rank][: state.world * rows * width].view(
        state.world * rows, width
    )


# scores (fp32) and ids (int32) go rank-major into two regions at the buffer's end, 4 B an
# element; the call also multicasts this rank's fmha7 busy time (st.acc) for speeds().
def topk_gather(scores, ids):
    st, (S, n) = hopper_sp().ce, scores.shape
    W, me, m = st.world, st.rank, S * n * 2
    room, out = W * st.rows * n * 4, []
    at = st.g[me].numel() * 2 - 2 * room
    for x in (scores, ids):
        pg_ext().rows_mc(x.contiguous(), st.mc + at + me * m * 2, SP_ROWS_STORE_CTAS)
        out.append(st.g[me][at // 2 : at // 2 + W * m].view(x.dtype).view(W * S, n))
        at += room
    if st.pr:
        pg_ext().rows_mc(st.acc, st.pr[1] + me * 16, 1)
    st.hdl.barrier(channel=1)
    return tuple(out)


def rows_half():
    st = hopper_sp().ce
    h = st and st.rows_half
    if h is None:
        return 1, 0
    st.rows_half = None
    torch.cuda.current_stream().wait_stream(st.bstream)
    return h


def join_rows_gather():
    st = hopper_sp().ce
    if st is not None and st.rows_keep is not None:
        rows_half()
        torch.cuda.current_stream().wait_stream(st.stream)
        st.rows_keep = None


def ag_matmul(tp_group, x_shard, weight):
    """Multiply arriving shards on the current stream while the copy stream pushes the local shard."""
    rows, in_cols = x_shard.shape
    out_cols = weight.shape[0]
    if rows < AG_MIN_ROWS:
        return None
    state = _buffers(tp_group, max(in_cols, out_cols), x_shard.device)
    if (
        not _eligible(state, rows, in_cols, x_shard.dtype)
        or weight.dtype != torch.bfloat16
    ):
        return None
    world, rank, weight_t = state.world, state.rank, weight.t()
    current = torch.cuda.current_stream()
    copy_stream, barrier_stream = state.stream, state.bstream
    copy_stream.wait_stream(current)
    barrier_stream.wait_stream(current)
    x_shard = x_shard.contiguous()
    output = torch.empty(
        (world * rows, out_cols),
        dtype=x_shard.dtype,
        device=x_shard.device,
    )
    torch.mm(x_shard, weight_t, out=output[rank * rows : (rank + 1) * rows])
    epoch = state.ep and not torch.cuda.is_current_stream_capturing() and state.ep + 1
    state.ep = epoch or state.ep
    for step, peer in enumerate(_order(rank, world), 1):
        with torch.cuda.stream(copy_stream):
            state.g[peer][rank * rows * in_cols : (rank + 1) * rows * in_cols].copy_(
                x_shard.view(-1)
            )
            if epoch:
                mem(cu.cuStreamWriteValue32, copy_stream, state.f[peer], rank, epoch)
        source = (rank - step) % world
        if epoch:
            mem(cu.cuStreamWaitValue32, barrier_stream, state.f[rank], source, epoch)
        else:
            barrier_stream.wait_stream(copy_stream)
            state.barrier(barrier_stream)
        current.wait_stream(barrier_stream)
        gathered = state.g[rank][
            source * rows * in_cols : (source + 1) * rows * in_cols
        ].view(rows, in_cols)
        torch.mm(gathered, weight_t, out=output[source * rows : (source + 1) * rows])
    return output


def matmul_rs(tp_group, x, weight, out=None):
    """Multiply each peer's row block, send its partial, then sum the partials received here."""
    rows, in_cols = x.shape
    world, out_cols = tp_group.world_size, weight.shape[0]
    rows_per_rank = rows // world
    state = (
        None if rows % world else _buffers(tp_group, max(in_cols, out_cols), x.device)
    )
    if (
        not _eligible(state, rows_per_rank, out_cols, x.dtype)
        or weight.dtype != torch.bfloat16
    ):
        return None
    rank, weight_t = state.rank, weight.t()
    current, copy_stream = torch.cuda.current_stream(), state.stream
    copy_stream.wait_stream(current)
    if isinstance(x, RowBlocks):
        get_rows = x.block
    else:
        get_rows = x.contiguous().view(world, rows_per_rank, in_cols).__getitem__
    partials = []
    for peer in _order(rank, world):
        partials.append(torch.mm(get_rows(peer), weight_t))
        copy_stream.wait_stream(current)
        with torch.cuda.stream(copy_stream):
            state.o[peer][
                rank * rows_per_rank * out_cols : (rank + 1) * rows_per_rank * out_cols
            ].copy_(partials[-1].view(-1))
    torch.mm(
        get_rows(rank),
        weight_t,
        out=state.o[rank][
            rank * rows_per_rank * out_cols : (rank + 1) * rows_per_rank * out_cols
        ].view(rows_per_rank, out_cols),
    )
    copy_stream.wait_stream(current)
    state.barrier(copy_stream)
    current.wait_stream(copy_stream)
    gathered = state.o[rank][: world * rows_per_rank * out_cols].view(
        world, rows_per_rank, out_cols
    )
    return gathered.sum(0) if out is None else torch.sum(gathered, 0, out=out)
