"""Per-width CUDA graph runner for DFlash draft context-KV materialization."""

from __future__ import annotations

import logging

import torch

from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative.spec_utils import draft_tp_context
from sglang.srt.utils import is_cuda

from sglang.srt.model_executor.runner_utils.pool import (  # isort: skip
    get_or_create_global_graph_memory_pool,
)
from sglang.srt.speculative.dflash_tree_verify import (  # isort: skip
    ragged_verify_graph_width,
    tree_verify_max_nodes,
)

logger = logging.getLogger(__name__)
_sig = lambda bufs: tuple((b.data_ptr(), tuple(b.shape)) for b in bufs)


# fmt: off
def _tp_all_ok(ok):
    tg = getattr(get_parallel(), "tp_group", None)
    if (cg := getattr(tg, "cpu_group", None) if getattr(tg, "world_size", 1) > 1 else None) is None: return bool(ok)
    torch.distributed.all_reduce(t := torch.tensor([int(bool(ok))], dtype=torch.int32), op=torch.distributed.ReduceOp.MIN, group=cg)
    return bool(t[0])
class DFlashContextKVGraphRunner:
    def __init__(self, *, write, batch_sizes, block_size, hidden_width, dtype, device, max_rope_pos=None, widths=None):
        s = self
        s.widths = tuple(sorted({int(w) for w in (widths or (block_size,))}))
        s._write, s.block_size, s.batch_sizes = write, s.widths[-1], sorted({int(b) for b in batch_sizes})
        m, t, z = s.batch_sizes[-1], s.batch_sizes[-1] * s.block_size, lambda *sh, dt=torch.int64: torch.zeros(sh, dtype=dt, device=device)
        with torch.inference_mode(False):
            s._h, s._p, s._l, s._n = z(t, hidden_width, dt=dtype), z(t), z(t), z(m, dt=torch.int32)
        s._graphs, s._f, s._s, s._m = {}, None, (), (None if max_rope_pos is None else int(max_rope_pos))
    def padded_batch_size(self, bs):
        return next((g for g in self.batch_sizes if g >= bs), 0)
    def _run(self, bs, w=None):
        n = bs * (w := self.block_size if w is None else w)
        self._write(self._h[:n], self._p[:n], self._l[:n].view(bs, w), self._n[:bs])
    def capture(self, stream, captured_buffers):
        s, pool = self, get_or_create_global_graph_memory_pool(torch.cuda)
        s._run(s.batch_sizes[-1], s.block_size)
        torch.cuda.synchronize()
        s._f, s._s = captured_buffers, _sig(captured_buffers())
        for w in s.widths:
            for bs in reversed(s.batch_sizes):
                with torch.cuda.stream(stream):
                    s._run(bs, w)
                stream.synchronize()
                with torch.cuda.graph(g := torch.cuda.CUDAGraph(), pool=pool, stream=stream):
                    s._run(bs, w)
                s._graphs[bs if w == s.block_size else (w, bs)] = g
        torch.cuda.synchronize()
    def replay(self, *, target_hidden, positions, cache_loc_2d, commit_lens, max_position_bound=None):
        s = self
        bs, h, cw = int(commit_lens.shape[0]), int(self._h.shape[1]), (int(cache_loc_2d.shape[1]) if cache_loc_2d.ndim == 2 else 0)
        gbs, m, w = s.padded_batch_size(bs), s._m, next((x for x in s.widths if x >= cw), 0)
        gk = gbs if w == s.block_size else (w, gbs)
        if gk not in s._graphs and gbs in s._graphs:
            w, gk = s.block_size, gbs
        if (bs <= 0 or gk not in s._graphs or (m is not None and max_position_bound is not None and max_position_bound >= m)
                or (s._f is not None and _sig(s._f()) != s._s) or (target_hidden.ndim, cache_loc_2d.ndim, int(cache_loc_2d.shape[0])) != (2, 2, bs)
                or not (1 <= cw <= w) or (tuple(target_hidden.shape), positions.numel()) != ((bs * cw, h), bs * cw)):
            return False
        s._h[: bs * w].view(bs, w, h)[:, :cw].copy_(target_hidden.view(bs, cw, h))
        for dst, src in ((s._p[: bs * w].view(bs, w), positions.reshape(bs, cw)), (s._l[: bs * w].view(bs, w), cache_loc_2d)):
            dst[:, :cw].copy_(src)
            if cw < w:
                dst[:, cw:].zero_()
        s._n[:bs].copy_(commit_lens)
        if gbs > bs:
            s._n[bs:gbs].zero_()
        s._graphs[gk].replay()
        return True
def capture_worker_context_kv_graphs(w):
    hp, dm, bl = w._fused_kv_helper, w.draft_model, [b for b in get_exec().graph.cuda_graph_config.decode.bs if b > 0]
    if not (envs.SGLANG_ENABLE_DFLASH_CONTEXT_KV_CUDA_GRAPH.get() and is_cuda() and bl and w.lilicorr is None and not dm.quantizable):
        return None
    w0, dt, run = int(w.block_size), dm.fc.weight.dtype, None
    bsz = max(w0, tree_verify_max_nodes(w0), ragged_verify_graph_width(w0))
    widths, mc = tuple(sorted({w0, *(x for x in (16, bsz) if w0 < x <= bsz)})), int(w.target_worker.model_runner.model_config.context_len) + bsz
    def step(fn):
        ok = False
        try:
            with draft_tp_context(w.draft_parallel_layout), torch.inference_mode(False), torch.no_grad():
                ok = fn()
        except Exception as e:
            logger.warning("DFLASH ctx KV graph failed: %s", e)
        return _tp_all_ok(bool(ok))
    def init():
        nonlocal run
        if not (w._use_fused_kv_materialize and hp is not None):
            return False
        hp._ensure_rope_cache(mc)
        assert (rl := int(hp.rotary_emb.cos_sin_cache.shape[0])) > mc
        hp._ensure_workspace(max(max(bl) * bsz, 4096), dt)
        run = DFlashContextKVGraphRunner(write=w._write_context_kv, batch_sizes=bl, block_size=bsz, hidden_width=dm.fc.in_features, dtype=dt, device=w.device, max_rope_pos=rl, widths=widths)
        return True
    def cap():
        if torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0):
            from sglang.kernels.ops.gemm.hopper_bf16_splitk import init_hopper_bf16_splitk  # isort: skip
            init_hopper_bf16_splitk(torch.device(w.device))
        with graph_capture() as ctx:
            run.capture(stream=ctx.stream, captured_buffers=hp.workspace_buffers)
        return True
    return run if step(init) and step(cap) else None
# fmt: on
