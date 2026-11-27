# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exact reduce-scatter (ERS) for Muse Spark's sequence-parallel prefill on Hopper TP8.

Sequence-parallel prefill (prefill_sp2.py) replaces each all-reduce of a
[M, H] partial sum by a reduce-scatter that leaves each rank its M / 8 rows.
To keep stock's bits, the reduce-scatter here sums each 8-element vector in
the same order as stock's all-reduce: at load time every rank replays stock's
all-reduce on random inputs, recovers the summation order of each vector, and
keeps the size only when a check pass reproduces stock's result exactly; sizes
that fail keep stock's all-reduce. At run time the partials are pushed to
their owners through symmetric memory and summed in that order.

Fallback: every load-time step is agreed by all TP ranks (``agree``). If any rank
fails to allocate or connect, no rank uses ERS; a size that fails to learn or check
on any rank is dropped on every rank. Every reduce-scatter ERS does not take (those
sizes, calls outside CUDA graph capture, SGLANG_MUSE_SPARK_HOPPER_ERS=0) runs stock's
all-reduce and keeps this rank's rows: the same bits, slower.

Also here: o_proj in row blocks whose pushes overlap the next block (``run_row``),
and the all-to-all form of it on o_proj replicas (A2AO); the MoE combine writing
rows straight into their owners' slots (DIRECT); the qkv all-gather + GEMM
without staging copies (``ag_mm``).
"""

from __future__ import annotations

import ctypes
import logging
import time
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

W = 8
ITEM = 4096
ITEM2 = 1024
PUSH_GX = 32

_SRC = r"""
typedef unsigned long long u64;
struct PushP { const uint4* src; uint4* dst[8]; long long n; int rank; };
extern "C" __global__ void __launch_bounds__(512) ers_push(PushP p) {
  const int d = (p.rank + 1 + blockIdx.y) & 7;
  const uint4* s = p.src + (long long)d * p.n;
  uint4* t = p.dst[d] + (long long)p.rank * p.n;
  const long long st = (long long)gridDim.x * blockDim.x;
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * st < p.n; i += 4 * st) {
    uint4 a = s[i], b = s[i + st], c = s[i + 2 * st], e = s[i + 3 * st];
    t[i] = a; t[i + st] = b; t[i + 2 * st] = c; t[i + 3 * st] = e;
  }
  for (; i < p.n; i += st) t[i] = s[i];
  __threadfence_system();
}
"""


class _PushP(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("dst", ctypes.c_void_p * 8), ("n", ctypes.c_longlong), ("rank", ctypes.c_int)]


class _SumP(ctypes.Structure):
    _fields_ = [("slot", ctypes.c_void_p * 8), ("out", ctypes.c_void_p), ("items", ctypes.c_void_p),
                ("n_items", ctypes.c_int)]


class _SumDP(ctypes.Structure):
    _fields_ = [("slot", ctypes.c_void_p * 8), ("out", ctypes.c_void_p), ("items", ctypes.c_void_p),
                ("flags", ctypes.c_void_p), ("n_items", ctypes.c_int), ("rsh", ctypes.c_int)]


_SUM2_SRC = r"""
typedef unsigned long long u64;
struct SumP { const uint4* slot[8]; uint4* out; const int4* items; int n_items; };
struct SumDP { const uint4* slot[8]; uint4* out; const int4* items; const u64* flags; int n_items; int rsh; };
__device__ __forceinline__ unsigned add2(unsigned a, unsigned b) {
  unsigned d;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void ld8(uint4 (&x)[8], const uint4* const (&s)[8], int v) {
  asm volatile("{\n\t"
               "ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%32];\n\t"
               "ld.global.cg.v4.u32 {%4, %5, %6, %7}, [%33];\n\t"
               "ld.global.cg.v4.u32 {%8, %9, %10, %11}, [%34];\n\t"
               "ld.global.cg.v4.u32 {%12, %13, %14, %15}, [%35];\n\t"
               "ld.global.cg.v4.u32 {%16, %17, %18, %19}, [%36];\n\t"
               "ld.global.cg.v4.u32 {%20, %21, %22, %23}, [%37];\n\t"
               "ld.global.cg.v4.u32 {%24, %25, %26, %27}, [%38];\n\t"
               "ld.global.cg.v4.u32 {%28, %29, %30, %31}, [%39];\n\t}"
               : "=r"(x[0].x), "=r"(x[0].y), "=r"(x[0].z), "=r"(x[0].w), "=r"(x[1].x), "=r"(x[1].y), "=r"(x[1].z),
                 "=r"(x[1].w), "=r"(x[2].x), "=r"(x[2].y), "=r"(x[2].z), "=r"(x[2].w), "=r"(x[3].x), "=r"(x[3].y),
                 "=r"(x[3].z), "=r"(x[3].w), "=r"(x[4].x), "=r"(x[4].y), "=r"(x[4].z), "=r"(x[4].w), "=r"(x[5].x),
                 "=r"(x[5].y), "=r"(x[5].z), "=r"(x[5].w), "=r"(x[6].x), "=r"(x[6].y), "=r"(x[6].z), "=r"(x[6].w),
                 "=r"(x[7].x), "=r"(x[7].y), "=r"(x[7].z), "=r"(x[7].w)
               : "l"(s[0] + v), "l"(s[1] + v), "l"(s[2] + v), "l"(s[3] + v), "l"(s[4] + v), "l"(s[5] + v),
                 "l"(s[6] + v), "l"(s[7] + v));
}
__device__ __forceinline__ void ld8m(uint4 (&x)[8], const uint4* const (&s)[8], int v, unsigned m) {
  asm volatile("{\n\t.reg .pred q0, q1, q2, q3, q4, q5, q6, q7;\n\t.reg .b32 t;\n\t"
               "and.b32 t, %40, 1;\n\tsetp.ne.b32 q0, t, 0;\n\tand.b32 t, %40, 2;\n\tsetp.ne.b32 q1, t, 0;\n\t"
               "and.b32 t, %40, 4;\n\tsetp.ne.b32 q2, t, 0;\n\tand.b32 t, %40, 8;\n\tsetp.ne.b32 q3, t, 0;\n\t"
               "and.b32 t, %40, 16;\n\tsetp.ne.b32 q4, t, 0;\n\tand.b32 t, %40, 32;\n\tsetp.ne.b32 q5, t, 0;\n\t"
               "and.b32 t, %40, 64;\n\tsetp.ne.b32 q6, t, 0;\n\tand.b32 t, %40, 128;\n\tsetp.ne.b32 q7, t, 0;\n\t"
               "@q0 ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%32];\n\t"
               "@q1 ld.global.cg.v4.u32 {%4, %5, %6, %7}, [%33];\n\t"
               "@q2 ld.global.cg.v4.u32 {%8, %9, %10, %11}, [%34];\n\t"
               "@q3 ld.global.cg.v4.u32 {%12, %13, %14, %15}, [%35];\n\t"
               "@q4 ld.global.cg.v4.u32 {%16, %17, %18, %19}, [%36];\n\t"
               "@q5 ld.global.cg.v4.u32 {%20, %21, %22, %23}, [%37];\n\t"
               "@q6 ld.global.cg.v4.u32 {%24, %25, %26, %27}, [%38];\n\t"
               "@q7 ld.global.cg.v4.u32 {%28, %29, %30, %31}, [%39];\n\t}"
               : "+r"(x[0].x), "+r"(x[0].y), "+r"(x[0].z), "+r"(x[0].w), "+r"(x[1].x), "+r"(x[1].y), "+r"(x[1].z),
                 "+r"(x[1].w), "+r"(x[2].x), "+r"(x[2].y), "+r"(x[2].z), "+r"(x[2].w), "+r"(x[3].x), "+r"(x[3].y),
                 "+r"(x[3].z), "+r"(x[3].w), "+r"(x[4].x), "+r"(x[4].y), "+r"(x[4].z), "+r"(x[4].w), "+r"(x[5].x),
                 "+r"(x[5].y), "+r"(x[5].z), "+r"(x[5].w), "+r"(x[6].x), "+r"(x[6].y), "+r"(x[6].z), "+r"(x[6].w),
                 "+r"(x[7].x), "+r"(x[7].y), "+r"(x[7].z), "+r"(x[7].w)
               : "l"(s[0] + v), "l"(s[1] + v), "l"(s[2] + v), "l"(s[3] + v), "l"(s[4] + v), "l"(s[5] + v),
                 "l"(s[6] + v), "l"(s[7] + v), "r"(m));
}
__device__ __forceinline__ uint4 chain(const uint4 (&x)[8]) {
  uint4 a = x[0];
#pragma unroll
  for (int k = 1; k < 8; k++) {
    a.x = add2(a.x, x[k].x); a.y = add2(a.y, x[k].y); a.z = add2(a.z, x[k].z); a.w = add2(a.w, x[k].w);
  }
  return a;
}
__device__ __forceinline__ void stage(const uint4* const* slot, const uint4** sl) {
  if (threadIdx.x == 0) {
    sl[0] = slot[0]; sl[1] = slot[1]; sl[2] = slot[2]; sl[3] = slot[3];
    sl[4] = slot[4]; sl[5] = slot[5]; sl[6] = slot[6]; sl[7] = slot[7];
  }
}
extern "C" __global__ void __launch_bounds__(256, 4) ers_sum2(SumP p) {
  __shared__ const uint4* sl[8];
  stage(p.slot, sl);
  __syncthreads();
  for (int it = blockIdx.x; it < p.n_items; it += gridDim.x) {
    const int4 w = p.items[it];
    const int o = w.z & 7, step = (w.z & 8) ? 7 : 1;
    const uint4* s[8];
#pragma unroll
    for (int k = 0; k < 8; k++) s[k] = sl[(o + (k + 1) * step) & 7];
    for (int v = w.x + threadIdx.x; v < w.x + w.y; v += blockDim.x) {
      uint4 x[8];
      ld8(x, s, v);
      p.out[v] = chain(x);
    }
  }
}
extern "C" __global__ void __launch_bounds__(256, 4) ers_sumd2(SumDP p) {
  __shared__ const uint4* sl[8];
  __shared__ unsigned fm[16];
  stage(p.slot, sl);
  for (int it = blockIdx.x; it < p.n_items; it += gridDim.x) {
    const int4 w = p.items[it];
    const int o = w.z & 7, step = (w.z & 8) ? 7 : 1;
    const int r0 = w.x >> p.rsh;
    __syncthreads();
    if (threadIdx.x < 16) {
      const int r = r0 + (int)threadIdx.x;
      unsigned mk = 0u;
      if (r <= ((w.x + w.y - 1) >> p.rsh)) {
        const u64 f = p.flags[r];
#pragma unroll
        for (int k = 0; k < 8; k++) mk |= ((f >> (8 * ((o + (k + 1) * step) & 7))) & 0xFFull) ? (1u << k) : 0u;
      }
      fm[threadIdx.x] = mk;
    }
    __syncthreads();
    const uint4* s[8];
#pragma unroll
    for (int k = 0; k < 8; k++) s[k] = sl[(o + (k + 1) * step) & 7];
    for (int v = w.x + threadIdx.x; v < w.x + w.y; v += blockDim.x) {
      uint4 x[8];
#pragma unroll
      for (int k = 0; k < 8; k++) x[k] = make_uint4(0u, 0u, 0u, 0u);
      ld8m(x, s, v, fm[(v >> p.rsh) - r0]);
      p.out[v] = chain(x);
    }
  }
}
"""


def order(c: int) -> List[int]:
    """Candidate c: the ring rotation ending at rank c % 8, ascending (c < 8) or descending."""
    o, step = c & 7, 7 if c & 8 else 1
    return [(o + (k + 1) * step) & 7 for k in range(8)]


def decode(slots: List[torch.Tensor], rows: torch.Tensor, valid: torch.Tensor) -> None:
    """valid[c, v] &= candidate c's BF16 chain sum equals rows on all of vector v."""
    for c in range(16):
        o = order(c)
        acc = slots[o[0]].clone()
        for j in o[1:]:
            acc += slots[j]
        valid[c] &= (acc.view(torch.int16) == rows.view(torch.int16)).view(-1, 8).all(1)


def work_items(valid: torch.Tensor, item: int = ITEM) -> Tuple[Optional[torch.Tensor], str]:
    """[K, 4] int32 work items (first vector, vectors <= item, candidate, 0), or None if a vector has no unique candidate."""
    cnt = valid.sum(0)
    bad = int((cnt != 1).sum())
    if bad:
        return None, f"{bad} of {cnt.numel()} vectors without a unique order"
    cand = valid.to(torch.int8).argmax(0).to(torch.int32)
    cuts = (torch.nonzero(cand[1:] != cand[:-1]).flatten() + 1).tolist()
    starts, ends = [0] + cuts, cuts + [cand.numel()]
    vals = cand[torch.tensor(starts, device=cand.device)].tolist()
    items = [(x, min(item, b - x), c, 0) for a, b, c in zip(starts, ends, vals) for x in range(a, b, item)]
    hist = torch.bincount(cand, minlength=16).tolist()
    return torch.tensor(items, dtype=torch.int32, device=cand.device), f"{len(starts)} runs, orders {hist}"


def agree(tp, ok: bool) -> bool:
    """True when every TP rank is ok: a CPU all-reduce that every rank joins at the same point, ok or not."""
    t = torch.tensor([int(ok)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=tp.cpu_group)
    return bool(t.item())


class ERS:
    def __init__(self, tp, sizes: List[int], hs: Tuple[int, ...] = (8192, 4096, 1024)):
        import torch.distributed._symmetric_memory as sm
        from cuda.bindings import driver as cu

        from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as nv

        self.tp, self.rank, self.cu, self.nv, self.sm = tp, tp.rank_in_group, cu, nv, sm
        assert tp.world_size == W
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.mem = {h: sm.empty(max(sizes) * h, dtype=torch.bfloat16, device=self.dev) for h in hs}
        self.bufs = {}
        mod = nv.load_module(nv.compile_cubin(_SRC, "muse_ers"))
        self.f_push = nv.check(cu.cuModuleGetFunction(mod, b"ers_push"))
        self.f_sum2, self.f_sumd2 = self._build_sum2()
        self.items: Dict[Tuple[int, int], torch.Tensor] = {}
        self.row_ok, self.side, self.a2a_ok = set(), None, set()
        self.flg, self.peers = None, None

    def connect(self) -> None:
        for h, t in self.mem.items():
            hd = self.sm.rendezvous(t, self.tp.device_group.group_name)
            off = t.data_ptr() - hd.buffer_ptrs[self.rank]
            self.bufs[h] = (t, hd, [p + off for p in hd.buffer_ptrs])

    def _launch(self, f, gx, gy, block, prm) -> None:
        self.nv.launch(f, (gx, gy), block, torch.cuda.current_stream(self.dev).cuda_stream, (prm,))

    def push(self, full: torch.Tensor) -> None:
        t, hd, ptrs = self.bufs[full.shape[1]]
        n = full.numel() // W // 8
        self._launch(self.f_push, PUSH_GX, W - 1, 512, _PushP(full.data_ptr(), (ctypes.c_void_p * 8)(*ptrs), n, self.rank))
        hd.barrier(channel=0)

    def slots(self, full: torch.Tensor) -> List[torch.Tensor]:
        t, _, _ = self.bufs[full.shape[1]]
        n = full.numel() // W
        own = full.view(-1)[self.rank * n:(self.rank + 1) * n]
        return [own if s == self.rank else t[s * n:(s + 1) * n] for s in range(W)]

    def _build_sum2(self):
        """The sum kernels (ers_sum2, ers_sumd2): each work item sums one run of vectors in its learned order."""
        mod = self.nv.load_module(self.nv.compile_cubin(_SUM2_SRC, "muse_ers_sum2"))
        return tuple(self.nv.check(self.cu.cuModuleGetFunction(mod, n)) for n in (b"ers_sum2", b"ers_sumd2"))

    def sum(self, full: torch.Tensor, out: torch.Tensor, items: torch.Tensor, slots=None) -> None:
        ptrs = [x.data_ptr() for x in (slots or self.slots(full))]
        prm = _SumP((ctypes.c_void_p * 8)(*ptrs), out.data_ptr(), items.data_ptr(), items.shape[0])
        self._launch(self.f_sum2, items.shape[0], 1, 256, prm)

    def learn(self, M: int, h: int, probes: int = 4, checks: int = 2) -> str:
        """'' when ERS takes [M, h] (order learned and checked on every rank), else why not."""
        tp, n, why, items = self.tp, M * h // W, "", None
        try:
            part = torch.empty(M * h, dtype=torch.bfloat16, device=self.dev)
            buf = torch.empty_like(part)
            out = torch.empty(n, dtype=torch.bfloat16, device=self.dev)
            valid = torch.ones(16, n // 8, dtype=torch.bool, device=self.dev)
            gen = torch.Generator(device=self.dev).manual_seed(1000003 * M + h + 7919 * self.rank)
            g = torch.cuda.CUDAGraph()
        except Exception as e:  # noqa: BLE001
            why = f"buffers {e!r}"
        if not agree(tp, not why):
            return why or "another rank failed"
        with tp.graph_capture() as ctx:
            try:
                with torch.cuda.graph(g, stream=ctx.stream):
                    res = tp.all_reduce(buf.view(M, h))
                rows = res.view(-1)[self.rank * n:(self.rank + 1) * n]
            except Exception as e:  # noqa: BLE001
                why = f"capture {e!r}"
        if not agree(tp, not why):
            return why or "another rank failed"
        for i in range(probes + checks):
            if not why:
                try:
                    part.normal_(generator=gen)
                    buf.copy_(part)
                except Exception as e:  # noqa: BLE001
                    why = f"probe {e!r}"
            g.replay()
            self.push(part.view(M, h))
            if why:
                continue
            try:
                if i < probes:
                    decode(self.slots(part.view(M, h)), rows, valid)
                    continue
                if items is None:
                    items, note = work_items(valid, ITEM2)
                    if items is None:
                        why = note
                        continue
                self.sum(part.view(M, h), out, items)
                if not torch.equal(out.view(torch.int16), rows.view(torch.int16)):
                    why = f"check: {int((out.view(torch.int16) != rows.view(torch.int16)).sum())} differ"
            except Exception as e:  # noqa: BLE001
                why = f"learn {e!r}"
        torch.cuda.synchronize(self.dev)
        del g
        if agree(tp, not why):
            self.items[(M, h)] = items
            return ""
        return why or "another rank failed"

    def learn_all(self, sizes: List[int], hs: Tuple[int, ...] = (8192, 4096)) -> None:
        tic, fails, notes = time.perf_counter(), {}, {}
        for h in hs:
            for M in sizes:
                why = self.learn(M, h)
                if why:
                    fails.setdefault(h, []).append(M)
                    notes[(M, h)] = why
        took = time.perf_counter() - tic
        summ = "; ".join(f"H {h}: ERS at {sum(1 for (m, x) in self.items if x == h)} sizes, stock all-reduce kept at "
                         f"{fails.get(h, []) or 'none'}" for h in hs)
        logger.info("Muse Spark Hopper ERS: exact reduce-scatter learned in %.1f s on %d sizes %d-%d (%s)%s", took,
                    len(sizes), min(sizes), max(sizes), summ,
                    "; first failures " + str(list(notes.items())[:3]) if notes else "")

    def run(self, local: torch.Tensor, full: torch.Tensor) -> bool:
        pyn = self.tp.pynccl_comm
        if not torch.cuda.is_current_stream_capturing() or pyn is None or pyn.disabled:
            return False
        items = self.items.get((full.shape[0], full.shape[1]))
        if (items is None or not local.is_contiguous() or not full.is_contiguous()
                or (local.data_ptr() | full.data_ptr()) % 16):
            return False  # the push / sum kernels read 16-byte vectors of contiguous rows
        self.push(full)
        self.sum(full, local, items)
        return True

    def learn_row(self, linear, sizes: List[int]) -> None:
        """Row blocks at load, after learn_all, on every rank: the sizes where o_proj's GEMM may run in row blocks."""
        from types import SimpleNamespace

        h, k = linear.weight.shape
        a2a = k == 1024 and k in self.bufs
        ok, why = [0] * len(sizes) * (1 + a2a), ""
        try:
            assert linear.weight.dtype == torch.bfloat16, linear.weight.dtype
            from sglang.srt.layers import muse_spark_hopper as _hopper

            self.side = _hopper.fork_stream(self.dev)
            gen = torch.Generator(device=self.dev).manual_seed(20261026)
            w = torch.empty_strided((h, k), linear.weight.stride(), dtype=torch.bfloat16, device=self.dev)
            w.copy_(torch.randn((h, k), generator=gen, device=self.dev, dtype=torch.float32) * 0.02)
            probe = SimpleNamespace(weight=w)
            x = torch.randn((max(sizes), k), generator=gen, device=self.dev, dtype=torch.float32).to(torch.bfloat16)
            for i, M in enumerate(sizes):
                m = M // W
                full = linear.quant_method.apply(probe, x[:M], None).view(torch.int16)
                ok[i] = int((M, h) in self.items and all(torch.equal(linear.quant_method.apply(
                    probe, x[d * m:(d + 1) * m], None).view(torch.int16), full[d * m:(d + 1) * m]) for d in range(W)))
                if a2a and ok[i]:
                    xs, tb, n, r = self.slots(x[:M]), self.bufs[h][0], m * h, self.rank
                    for s in range(W):
                        xs[s].copy_(xs[r])
                        torch.mm(xs[s].view(m, k), w.t(), out=tb[s * n:(s + 1) * n].view(m, h))
                    ok[len(sizes) + i] = int(all(torch.equal(tb[s * n:(s + 1) * n].view(torch.int16),
                                                             full[r * m:(r + 1) * m].view(-1)) for s in range(W)))
        except Exception as e:  # noqa: BLE001
            ok, why = [0] * len(ok), f"; {e!r}"
        t = torch.tensor(ok, dtype=torch.int32, device="cpu")
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=self.tp.cpu_group)
        self.row_ok = {M for M, f in zip(sizes, t.tolist()) if f}
        self.a2a_ok = {M for M, f in zip(sizes, t.tolist()[len(sizes):]) if f}
        logger.info("Muse Spark Hopper ERS: o_proj GEMM + push overlap at %d of %d sizes; plain ERS at %s%s",
                    len(self.row_ok), len(sizes), sorted(set(sizes) - self.row_ok) or "none", why)

    def run_row(self, linear, x: torch.Tensor) -> Optional[torch.Tensor]:
        """o_proj in row blocks under capture: this rank's rows of the sum over ranks of x W^T, or None (the plain path)."""
        pyn = self.tp.pynccl_comm
        M, h = x.shape[0], linear.weight.shape[0]
        items = self.items.get((M, h))
        if (items is None or M not in self.row_ok or not torch.cuda.is_current_stream_capturing() or pyn is None
                or pyn.disabled or not x.is_contiguous()):
            return None
        t, hd, ptrs = self.bufs[h]
        m, main, blocks = M // W, torch.cuda.current_stream(self.dev), []
        n, wr = m * h, getattr(linear, "_a2ao", None)
        a2a = wr is not None and M in self.a2a_ok
        if a2a:
            xs, ptk, nk = self.slots(x), self.bufs[x.shape[1]][2], m * x.shape[1]
            self.side.wait_stream(main)
            for j in range(1, W):
                d = (self.rank + j) % W
                self.nv.check(self.cu.cuMemcpyDtoDAsync(ptk[d] + self.rank * nk * 2, x[d * m:].data_ptr(), nk * 2,
                                                        self.side.cuda_stream))
            blocks.append(torch.mm(xs[self.rank].view(m, -1), wr[self.rank].t(),
                                   out=t[self.rank * n:(self.rank + 1) * n].view(m, h)))
        for j in range(1, W + 1) if not a2a else ():
            d = (self.rank + j) % W
            blocks.append(linear.quant_method.apply(linear, x[d * m:(d + 1) * m], None))
            if d != self.rank:
                self.side.wait_stream(main)
                self.nv.check(self.cu.cuMemcpyDtoDAsync(ptrs[d] + self.rank * n * 2, blocks[-1].data_ptr(), n * 2,
                                                        self.side.cuda_stream))
        main.wait_stream(self.side)
        hd.barrier(channel=0)
        for s in range(W) if a2a else ():
            if s != self.rank:
                torch.mm(xs[s].view(m, -1), wr[s].t(), out=t[s * n:(s + 1) * n].view(m, h))
        local = x.new_empty(m, h)
        self.sum(None, local, items,
                 [blocks[-1] if s == self.rank else t[s * n:(s + 1) * n] for s in range(W)])
        return local

    def setup_direct(self, sizes: List[int]) -> None:
        """The direct MoE combine at load (create(), after learn_all, on every rank): symmetric flags and peer slots."""
        why, flg = "", None
        try:
            from sglang.srt.layers.muse_spark_hopper.kernels import moe_prefill

            moe_prefill.build_direct()
            flg = self.sm.empty(max(sizes) // W * 8, dtype=torch.uint8, device=self.dev)
            slots = self.bufs[4096][2]
        except Exception as e:  # noqa: BLE001
            why = f"init {e!r}"
        if agree(self.tp, not why):
            try:
                hd = self.sm.rendezvous(flg, self.tp.device_group.group_name)
                off = flg.data_ptr() - hd.buffer_ptrs[self.rank]
                peers = torch.tensor(slots + [p + off for p in hd.buffer_ptrs], dtype=torch.int64, device=self.dev)
            except Exception as e:  # noqa: BLE001
                why = f"connect {e!r}"
            if agree(self.tp, not why):
                self.flg, self.flg_hd, self.peers = flg, hd, peers
                logger.info("Muse Spark Hopper ERS: DIRECT on (the MoE combine writes routed rows into their owners' "
                            "slots; %d flag bytes per rank)", flg.numel())
                return
        logger.warning("Muse Spark Hopper ERS: DIRECT not taken (%s); plain ERS at the moe site",
                       why or "another rank failed")

    def direct_ok(self, M: int) -> bool:
        """DIRECT takes the [M, 4096] moe site in this capture (run()'s conditions, decided before the engine runs)."""
        pyn = self.tp.pynccl_comm
        return (self.peers is not None and torch.cuda.is_current_stream_capturing() and pyn is not None
                and not pyn.disabled and (M, 4096) in self.items)

    def direct_out(self, T: int) -> torch.Tensor:
        """Where the prefill engine writes its output under the direct combine: the [T, 4096] symmetric buffer."""
        return self.mem[4096][:T * 4096].view(T, 4096)

    def run_direct(self, local: torch.Tensor, out: torch.Tensor) -> None:
        """After the engine wrote its rows into the owners' slots: wait for all ranks, then sum this rank's rows."""
        M, h = out.shape
        t, hd, _ = self.bufs[h]
        n, m, items = M * h // W, M // W, self.items[(M, h)]
        hd.barrier(channel=0)
        prm = _SumDP((ctypes.c_void_p * 8)(*[t[s * n:(s + 1) * n].data_ptr() for s in range(W)]), local.data_ptr(),
                     items.data_ptr(), self.flg.data_ptr(), items.shape[0],
                     (h // 8).bit_length() - 1)
        self._launch(self.f_sumd2, items.shape[0], 1, 256, prm)

    def ag_view(self, shape) -> Optional[torch.Tensor]:
        """Slot 0 of the [*, 8192] buffer as these [m, 8192] rows, or None."""
        ok = (self.side is not None and len(shape) == 2 and shape[1] == 8192 and 8192 in self.bufs
              and shape[0] * 8192 <= self.mem[8192].numel())
        return self.mem[8192][:shape[0] * 8192].view(shape[0], 8192) if ok else None

    def ag_mm(self, x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
        """torch's pipelined all-gather + mm (order, streams, aten mm calls) without its two copies."""
        m, k = x.shape
        a, (_, hd, ptrs), r, main = self.ag_view(x.shape), self.bufs[k], self.rank, torch.cuda.current_stream(self.dev)
        inplace = x.data_ptr() == a.data_ptr()
        hd.barrier(channel=0)
        if not inplace:
            a.copy_(x)
        hd.barrier(channel=1)
        self.side.wait_stream(main)
        full, out = x.new_empty(W * m, k), x.new_empty(W * m, wt.shape[1])
        torch.mm(a, wt, out=out[r * m:(r + 1) * m])
        for step in range(1, W):
            s, st = (step + r) % W, main if step % 2 == 0 else self.side
            with torch.cuda.stream(st):
                self.nv.check(self.cu.cuMemcpyDtoDAsync(full[s * m:].data_ptr(), ptrs[s], m * k * 2, st.cuda_stream))
                torch.mm(full[s * m:(s + 1) * m], wt, out=out[s * m:(s + 1) * m])
        main.wait_stream(self.side)
        hd.barrier(channel=0)
        return out


def create(tp, sizes: List[int]) -> Optional[ERS]:
    """The TP group's ERS, or None on every rank (stock all-reduce)."""
    inst, why = None, ""
    try:
        inst = ERS(tp, sizes)
    except Exception as e:  # noqa: BLE001
        why = f"init {e!r}"
    if agree(tp, not why):
        try:
            inst.connect()
        except Exception as e:  # noqa: BLE001
            why = f"connect {e!r}"
        if agree(tp, not why):
            inst.learn_all(sizes)
            if inst.items:
                inst.setup_direct(sizes)
            return inst if inst.items else None
    logger.warning("Muse Spark Hopper ERS: not taken (%s); stock all-reduce everywhere", why or "another rank failed")
    return None


_PULL_SRC = r"""
// One warp per row t of the [T, 4096] BF16 MoE input: if this rank's experts take row t (lrank has a local
// route) and another rank owns it, copy it from the owner's symmetric buffer into dst.
struct PullP { const uint4* src[8]; uint4* dst; const int* lrank; int m; int rank; int T; };
extern "C" __global__ void __launch_bounds__(256) ers_pull(PullP p) {
  const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (i >= p.T) return;
  const int t = (i + (p.rank + 1) * p.m) % p.T;
  if (t / p.m == p.rank) return;
  const int lr = lane < 8 ? p.lrank[t * 8 + lane] : -1;
  if (__ballot_sync(0xffffffffu, lr >= 0) == 0u) return;
  const uint4* s = p.src[t / p.m] + (long long)t * 512;
  uint4* d = p.dst + (long long)t * 512;
  uint4 v[16];
#pragma unroll
  for (int k = 0; k < 16; k++) v[k] = __ldcv(s + lane + 32 * k);
#pragma unroll
  for (int k = 0; k < 16; k++) d[lane + 32 * k] = v[k];
}
"""


class _PullP(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p * 8), ("dst", ctypes.c_void_p), ("lrank", ctypes.c_void_p),
                ("m", ctypes.c_int), ("rank", ctypes.c_int), ("T", ctypes.c_int)]


class Pull:
    """Routed-row pull for SP prefill's MoE input.

    Instead of all-gathering every rank's [m, 4096] rows, each rank stages its own
    rows in a symmetric buffer and, once the prefill MoE engine has routed the
    tokens, copies from the other ranks only the rows its local experts take
    (moe_prefill.run's pre-gather hook). The engine reads no other row, so the
    output is the same as with the all-gather.
    """

    def __init__(self, tp, rows: int, width: int = 4096):
        import torch.distributed._symmetric_memory as sm

        from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as nv

        assert tp.world_size == W and width == 4096
        self.tp, self.rank, self.nv, self.sm = tp, tp.rank_in_group, nv, sm
        self.rows, self.width = rows, width
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.buf = sm.empty(rows * width, dtype=torch.bfloat16, device=self.dev)
        from cuda.bindings import driver as cu

        self.f = nv.check(cu.cuModuleGetFunction(nv.load_module(nv.compile_cubin(_PULL_SRC, "muse_pull")), b"ers_pull"))
        self.cur = None

    def connect(self) -> None:
        self.hd = self.sm.rendezvous(self.buf, self.tp.device_group.group_name)
        off = self.buf.data_ptr() - self.hd.buffer_ptrs[self.rank]
        self.ptrs = [p + off for p in self.hd.buffer_ptrs]

    def own(self, m: int) -> torch.Tensor:
        """This rank's [m, 4096] rows of the staged input (the SP pooler writes them in place)."""
        return self.buf[self.rank * m * self.width:(self.rank + 1) * m * self.width].view(m, self.width)

    def stage(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows into its buffer, then a barrier; the [W m, 4096] view the engine takes as its input."""
        m = x.shape[0]
        view = self.buf[:W * m * self.width].view(W * m, self.width)
        if x.data_ptr() != self.own(m).data_ptr():
            view[self.rank * m:(self.rank + 1) * m].copy_(x)
        self.hd.barrier(channel=0)
        self.cur = (view, m)
        return view

    def pull(self, p: torch.Tensor, lrank: torch.Tensor) -> None:
        """The pre-gather hook: the other ranks' rows that ``lrank`` routes here, into ``p`` (stage()'s view)."""
        view, m = self.cur
        self.cur = None
        if p.data_ptr() != view.data_ptr() or p.shape != view.shape:
            raise RuntimeError("Muse Spark Hopper routed-row pull: the engine's input is not the staged buffer")
        T = p.shape[0]
        prm = _PullP((ctypes.c_void_p * 8)(*self.ptrs), p.data_ptr(), lrank.data_ptr(), m, self.rank, T)
        self.nv.launch(self.f, (T + 7) // 8, 256, torch.cuda.current_stream(self.dev).cuda_stream, (prm,))


def create_pull(tp, rows: int) -> Optional[Pull]:
    """The TP group's Pull, or None on every rank (all-gather); decided by all ranks together as in create()."""
    inst, why = None, ""
    try:
        inst = Pull(tp, rows)
    except Exception as e:  # noqa: BLE001
        why = f"init {e!r}"
    if agree(tp, not why):
        try:
            inst.connect()
        except Exception as e:  # noqa: BLE001
            why = f"connect {e!r}"
        if agree(tp, not why):
            logger.info("Muse Spark Hopper: routed-row pull on (%d rows x 4096 per rank)", rows)
            return inst
    logger.info("Muse Spark Hopper: routed-row pull not used (%s); all-gather", why or "another rank failed")
    return None


_pull: Optional[Pull] = None


def set_pull(inst: Optional[Pull]) -> None:
    global _pull
    _pull = inst


def pull_instance() -> Optional[Pull]:
    return _pull


# The TP group's ERS instance (set by prefill_sp2.setup_ers), or None: stock all-reduce.
_instance: Optional[ERS] = None


def set_instance(inst: Optional[ERS]) -> None:
    global _instance
    _instance = inst


def instance() -> Optional[ERS]:
    return _instance
