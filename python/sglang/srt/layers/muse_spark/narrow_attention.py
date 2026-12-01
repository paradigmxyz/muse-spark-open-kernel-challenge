import itertools
import numpy as np
import torch as t

c = t.cuda
import torch.distributed as dist


def vote(comm, xval):
    out = [None] * comm.world_size
    dist.all_gather_object(out, xval, group=comm.group)
    return out


def calibrate(ar):
    n = 1 << 20
    rng = np.random.default_rng(144019)
    raw = rng.integers(0, 65536, (8, n), dtype=np.uint16) & 0x807F
    raw |= rng.integers(97, 136, (8, n), dtype=np.uint16) << 7
    v = (raw.astype(np.uint32) << 16).view(np.float32)
    data = (
        t.from_numpy(raw[ar.comm.rank].view(np.int16))
        .to(ar.comm.device)
        .view(t.bfloat16)
        .repeat(8)
    )
    out = ar.output_tensor[: data.nbytes].view(t.bfloat16)
    out.copy_(data)
    ar.reduce(out)
    ref = out.view(t.int16).cpu().numpy().view(np.uint16).reshape(8, n)

    def bf16(x):
        bits = x.view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

    ids = np.flatnonzero(ref[0] != bf16(np.cumsum(v, axis=0)[-1]))
    p = np.array([p for p in itertools.permutations(range(8)) if p[0] < p[1]])
    for j in range(0, len(ids), 32):
        c = ids[j : j + 32]
        acc = np.cumsum(v[p[:, :, None], c], axis=1)[:, -1]
        p = p[np.all(bf16(acc) == ref[0, c], axis=1)]
        if len(p) <= 1:
            break
    order = None
    if len(p) == 1:
        seq = p[0].tolist()
        acc = np.cumsum(v[seq], axis=0)[-1]
        if np.all(ref == bf16(acc)):
            order = seq
    return order


from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.layers.communication.muse_spark_sliced_projection import _gather_module
from cuda.bindings import driver as cu
from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _module():
    return load_jit(
        "narrow",
        cuda_files=["distributed/narrow_attention.cuh"],
        cuda_wrappers=[("lt", "NarrowLt::run")],
        extra_ldflags=["-lcublasLt"],
    )


def _ck(r):
    assert not int(r[0])
    return r[1:]


def _sig(g):
    nodes, n = _ck(cu.cuGraphGetNodes(cu.CUgraph(g.raw_cuda_graph()), 3))
    if n > 2:
        return None
    ps = []
    for node in nodes[:n]:
        (k,) = _ck(cu.cuGraphNodeGetType(node))
        if int(k) == 0:
            ps.append(_ck(cu.cuGraphKernelNodeGetParams(node))[0])
        elif int(k) != 2:
            return None
    if len(ps) != 1:
        return None
    p = ps[0]
    (name,) = _ck(cu.cuFuncGetName(p.func))
    return (name, p.blockDimX, p.blockDimY, p.blockDimZ, p.sharedMemBytes)


class NarrowAttention:
    @classmethod
    def create(cls, ep, layers, group):
        from sglang.srt.environ import envs
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedLinearMethod,
            get_bf16_gemm_backend,
        )

        comm = ep.comm
        h = ep.hidden
        k = layers[0].self_attn.q_size
        ps = [layer.self_attn.o_proj for layer in layers[:-1]]
        backend = get_bf16_gemm_backend().value
        ok = (
            envs.SGLANG_ENABLE_MUSE_SPARK_NARROW_ATTN.get()
            and bool(ps)
            and comm.world_size == 8
            and ep.large.reduce_sums
            and comm.pull_enabled
            and 0 < comm.config.num_pull_blocks <= 132
            and group.pynccl_comm is not None
            and group.pynccl_comm.available
            and backend in ("auto", "torch")
            and 16 * h * k < c.mem_get_info()[0] // 2
            and h == 8 * k
            and ep.large.output_tensor.nbytes >= 1 << 24
            and all(
                hasattr(p, "weight")
                and type(p.quant_method) is UnquantizedLinearMethod
                and p.bias is None
                and p.input_is_parallel
                and tuple(p.weight.shape) == (h, k)
                and p.weight.is_cuda
                and p.weight.is_contiguous()
                and p.weight.dtype == t.bfloat16
                for p in ps
            )
        )
        b = t.backends.cuda
        a = b.matmul
        f = "allow_bf16_reduced_precision_reduction"
        spec = (
            bool(ok),
            h,
            k,
            ep.max_rows,
            len(ps),
            backend,
            comm.config.num_pull_blocks,
            getattr(a, f),
            getattr(a, f + "_split_k", True),
            str(b.preferred_blas_library()),
        )
        votes = vote(comm, spec)
        if not ok or any(c != spec for c in votes):
            return None
        try:
            order = calibrate(ep.large)
        except BaseException:
            order = None
        votes = vote(comm, order)
        if order is None or any(c != order for c in votes):
            return None
        try:
            _module()
            _gather_module(h, True)
        except BaseException:
            ok = False
        if not all(vote(comm, ok)):
            return None
        obj = None
        plans = {}
        sigs = {}
        try:
            obj = cls(ep, layers, k, order, group)
            plans, sigs = obj._plans()
            c.synchronize()
        except BaseException:
            plans = {}
            sigs = {}
        votes = vote(comm, sigs)
        if obj is None:
            return None
        obj.plans = {
            m: a for m, a in plans.items() if all(c.get(m) == sigs[m] for c in votes)
        }
        return obj if obj.plans else None

    def __init__(self, ep, layers, k, order, group):
        self.ep = ep
        self.k = k
        self.comm = group.pynccl_comm
        self.attn = [layer.self_attn for layer in layers[:-1]]
        self.n = ep.max_rows // 8 * 8
        self.w = t.empty((8, ep.hidden, k), dtype=t.bfloat16, device=ep.comm.device)
        self.order = tuple(order)
        self.recv = t.zeros(
            8 * ep.max_owned * k, dtype=t.bfloat16, device=ep.comm.device
        )
        self.ws = ep.aux.view(t.uint8)
        self.side = c.Stream()
        self.blas = c.current_blas_handle()
        for a in self.attn:
            a._narrow_ready = c.Event(external=True)

    def _plans(self):
        ep = self.ep
        module = _module()
        handle = self.blas
        w = self.attn[0].o_proj.weight
        wt = w.t()
        side = c.Stream()
        side.wait_stream(c.current_stream())
        pool = c.graph_pool_handle()
        sigs = {}
        plans = {}
        anchor = []

        def sig(fn):
            g = c.CUDAGraph(keep_graph=True)
            g.capture_begin(pool=pool)
            try:
                fn()
            finally:
                g.capture_end()
            if not anchor:
                anchor.append(g)
            return _sig(g)

        with t.inference_mode(), c.stream(side):
            x = self.recv[: self.n * self.k].view(-1, self.k)
            y = (
                ep.large.output_tensor[: self.n * ep.hidden * 2]
                .view(w.dtype)
                .view(self.n, -1)
            )
            t.mm(x, wt, out=y)
            for m in range(1, self.n + 1):
                if (
                    m * ep.hidden * 2 <= ep.comm.max_size
                    or m < self.w.shape[0] * self.k
                ):
                    continue
                full = x[:m]
                out = y[:m]
                _, count, _ = ep.rows(m)
                local = (
                    self.recv[: 8 * count * self.k]
                    .view(count, 8, self.k)
                    .permute(1, 0, 2)
                )
                target = y[: 8 * count].view(8, count, -1)
                algo = t.empty(64, dtype=t.uint8, device="cpu")
                if not module.lt(full, w, out, self.ws, handle, algo, True):
                    continue
                stock = sig(lambda: t.mm(full, wt, out=out))
                if not stock:
                    continue
                small = sig(
                    lambda: module.lt(
                        local, self.w, target, self.ws, handle, algo, False
                    )
                )
                if small != stock:
                    continue
                plans[m] = algo
                sigs[m] = stock
        c.synchronize()
        return plans, sigs

    @eager_on_graph
    def fetch(self, w, ready):
        self.side.wait_stream(c.current_stream())
        with c.stream(self.side), self.comm.change_state(enable=True):
            self.comm.all_gather(self.w.view(-1), w.view(-1))
            ready.record()

    def project(self, xval, ready):
        ready.wait()
        ep = self.ep
        h = ep.hidden
        first, count, chunk = ep.rows(xval.shape[0])
        src = (
            ep.large.output_tensor[: 8 * chunk * self.k * 2]
            .view(xval.dtype)
            .view(8 * chunk, self.k)
        )
        src[: xval.shape[0]].copy_(xval)
        src[xval.shape[0] :].zero_()
        recv = self.recv[: 8 * count * self.k].view(count, 8, self.k)
        table = (ep.large.addresses[0, 1:].view(t.int64) + first * self.k * 2).view(
            t.uint64
        )
        _gather_module(h, True).run(ep.comm.obj, table, recv.view(count, -1))
        recv = recv.permute(1, 0, 2)
        parts = (
            ep.large.output_tensor[: 8 * count * h * 2]
            .view(xval.dtype)
            .view(8, count, h)
        )
        algo = self.plans[xval.shape[0]]
        handle = self.blas
        try:
            ok = _module().lt(
                recv[:, :count], self.w, parts, self.ws, handle, algo, False
            )
        except BaseException:
            ok = False
        if not ok:
            parts = t.empty_like(parts)
            x = t.zeros_like(xval)
            wide = (
                ep.large.output_tensor[: xval.shape[0] * h * 2]
                .view(xval.dtype)
                .view(xval.shape[0], h)
            )
            for peer in range(8):
                x[first : first + count].copy_(recv[peer, :count])
                t.mm(x, self.w[peer].t(), out=wide)
                parts[peer].copy_(wide[first : first + count])
        out = ep.aux[:count]
        _sum[(triton.cdiv(out.numel(), 1024),)](
            parts, out, self.order, out.numel(), 1024, enable_fp_fusion=False
        )
        return out


import triton
import triton.language as tl


@triton.jit
def _sum(P, Y, O: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    acc = tl.load(P + O[0] * N + i, mask, 0).to(tl.float32)
    for peer in tl.static_range(1, 8):
        xval = tl.load(P + O[peer] * N + i, mask, 0).to(tl.float32)
        acc = tl.inline_asm_elementwise(
            "add.rn.f32 $0,$1,$2;",
            constraints="=f,f,f",
            args=[acc, xval],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    tl.store(Y + i, acc, mask)
