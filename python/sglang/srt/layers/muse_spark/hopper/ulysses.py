import logging

import torch
import triton
import triton.language as tl

from sglang.srt.layers.muse_spark.hopper import sp_tp_ce
from sglang.srt.layers.muse_spark.hopper.sp import hopper_sp


def copy2d(st, stream, dst, src):
    rt, (n, w) = st.rt, dst.shape
    a = dst.data_ptr(), dst.stride(0) * 2, src.data_ptr(), src.stride(0) * 2, w * 2, n
    k, ok = rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice, rt.cudaError_t.cudaSuccess
    err = rt.cudaMemcpy2DAsync(*a, k, stream.cuda_stream)[0]
    if err != ok:
        raise RuntimeError(f"cudaMemcpy2DAsync failed: {err}")


@triton.jit(do_not_specialize=["n"])
def _rows_copy(src, dst, n, ss, ds, Q: tl.constexpr, BQ: tl.constexpr):
    r = tl.program_id(0) * 4 + tl.arange(0, 4)[:, None]
    c = tl.arange(0, BQ)[None, :]
    m = (r < n) & (c < Q)
    tl.store(dst + r * ds + c, tl.load(src + r * ss + c, mask=m), mask=m)


def self_copy(dst, src):
    """Rows of src into the row-strided dst on SMs: ~3 us an 8 MiB block on H200 vs the copy engine's ~11 us."""
    n, q = src.shape
    grid = (triton.cdiv(n, 4),)
    _rows_copy[grid](
        src, dst, n, src.stride(0), dst.stride(0), q, triton.next_power_of_2(q)
    )


class _State:
    def __init__(self, hdl, buf, rows, q, h):
        from cuda.bindings import runtime

        self.hdl, self.rank, W = hdl, hdl.rank, hdl.world_size
        self.rt, self.world, self.rows, self.q = runtime, W, rows, q
        get, bf, n = hdl.get_buffer, buf.dtype, W * rows * q
        self.o_in = [get(p, (n,), bf, 0) for p in range(W)]
        self.w_in = [
            [get(p, (h, q), bf, n + b * q * h) for b in (0, 1)] for p in range(W)
        ]
        self.f = [get(p, (W,), torch.int32, n // 2 + q * h) for p in range(W)]
        self.f[self.rank].zero_()
        torch.cuda.synchronize()
        self.ep, self.ready = 0, [None, None]
        self.full = buf.new_empty((2, h, W * q))
        self.order = [(self.rank + s) % W for s in range(1, W + 1)]
        copy2d(
            self,
            torch.cuda.current_stream(),
            self.shard(self.order[0], 2),
            self.full[0][:2, :q],
        )
        self.min_rows = triton.cdiv(q * h, h - q) if h > q else rows + 1
        self.xstream, self.pstream = torch.cuda.Stream(priority=-1), torch.cuda.Stream()
        self.consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self.next_buf = self.next_slot = 0
        self.staged, self.pending = None, {}

    def shard(self, p, s):
        q, me = self.q, self.rank
        return self.o_in[p][: s * self.world * q].view(s, -1)[:, me * q : (me + 1) * q]


def state(attn, device):
    sp = hopper_sp()
    if sp.ulysses is not None or torch.cuda.is_current_stream_capturing():
        return sp.ulysses or None
    from torch.distributed import _symmetric_memory as symm_mem

    from sglang.srt.layers.muse_spark.hopper.ext_coll import agreed
    from sglang.srt.runtime_context import get_parallel

    g, q, h = get_parallel().tp_group, attn.q_size, attn.hidden_size
    rows = triton.cdiv(sp.max_tokens, g.world_size)
    n = g.world_size * rows * q + 2 * q * h + 2 * g.world_size
    buf = agreed(lambda: symm_mem.empty(n, dtype=torch.bfloat16, device=device))
    hdl = buf is not None and agreed(
        lambda: symm_mem.rendezvous(buf, g.device_group.group_name)
    )
    st = sp.ulysses = hdl and agreed(lambda: _State(hdl, buf, rows, q, h)) or False
    logging.getLogger(__name__).info(
        "Ulysses SP attention output: %s",
        st and f"shards of {st.min_rows} to {rows} rows",
    )
    return st or None


def out(st, x, rows, layer_id, y):
    """Exchange heads for row shards and apply the gathered output projection.

    Stage the next layer's weights while sending the current activations.
    """
    current, copy_stream, weight_stream, shard_width = (
        torch.cuda.current_stream(),
        st.xstream,
        st.pstream,
        st.q,
    )

    def stage(layer):
        slot = st.next_slot
        st.next_slot ^= 1
        with torch.cuda.stream(weight_stream):
            st.w_in[st.rank][slot].copy_(hopper_sp().layers[layer].o_proj.weight)
        st.staged = (layer, slot, weight_stream.record_event())

    def barrier_and_pull():
        if st.staged:
            copy_stream.wait_event(st.staged[2])
        with torch.cuda.stream(copy_stream):
            st.hdl.barrier(channel=0)
        published = copy_stream.record_event()
        (layer, slot, _), buffer = st.staged, st.next_buf
        st.staged, st.next_buf = None, buffer ^ 1
        weight_stream.wait_event(published)
        weight_stream.wait_event(st.consumed[buffer])
        for peer in st.order:
            copy2d(
                st,
                weight_stream,
                st.full[buffer][:, peer * shard_width : (peer + 1) * shard_width],
                st.w_in[peer][slot],
            )
        st.pending[layer], st.ready[buffer] = (
            buffer,
            weight_stream.record_event(),
        )
        return published

    if (buffer := st.pending.pop(layer_id, None)) is None:
        st.pending, st.staged = {}, None
        stage(layer_id)
        barrier_and_pull()
        buffer = st.pending.pop(layer_id)
    layer_ids = sorted(hopper_sp().layers)
    stage(next((i for i in layer_ids if i > layer_id), layer_ids[0]))
    shards, is_tensor = [], isinstance(x, torch.Tensor)
    driver = getattr(hopper_sp().ce, "ep", 0) and sp_tp_ce.cu
    st.ep += 1
    order, block_count = st.order, 1 if is_tensor else x.group
    if block_count > 1:
        group_count = triton.cdiv(st.world, block_count)
        order = sorted(
            order[:-1],
            key=lambda rank: (
                (rank // block_count - st.rank // block_count - 1) % group_count
            ),
        )
        order.append(st.rank)
    for rank in order:
        shards.append(
            x[rank * rows : (rank + 1) * rows] if is_tensor else x.block(rank)
        )
        if rank == st.rank:
            self_copy(st.shard(rank, rows), shards[-1])
            continue
        copy_stream.wait_stream(current)
        copy2d(st, copy_stream, st.shard(rank, rows), shards[-1])
        if driver and rank != st.rank:
            sp_tp_ce.mem(
                driver.cuStreamWriteValue32, copy_stream, st.f[rank], st.rank, st.ep
            )
    for peer in range(st.world if driver else 0):
        if peer != st.rank:
            sp_tp_ce.mem(
                driver.cuStreamWaitValue32, copy_stream, st.f[st.rank], peer, st.ep
            )
    if driver:
        current.wait_stream(copy_stream)
        current.wait_event(st.ready[buffer])
        barrier_and_pull()
    else:
        current.wait_event(barrier_and_pull())
    torch.mm(
        st.o_in[st.rank][: rows * st.world * shard_width].view(rows, -1),
        st.full[buffer].t(),
        out=y,
    )
    st.consumed[buffer].record()
