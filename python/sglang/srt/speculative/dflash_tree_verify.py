"""DFlash tree and ragged speculative verification builders and acceptance kernels."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_spec

logger = logging.getLogger(__name__)

# fmt: off
_MAX_EDGE_LOGPROB, _MIN_EDGE_LOGPROB, _TREE_MASS_CUTOFF = -1.0e-3, -1.0e20, -4.8
def can_use_draft_tree(worker):
    mr = worker.target_worker.model_runner
    return 2 < worker.block_size <= 16 and not worker._need_mamba_verify_commit and not get_parallel().attn_dp_enabled and getattr(mr, "lora_manager", None) is None and not mr.kv_index_translator.is_translating
def can_use_ragged_verify(worker):
    return envs.SGLANG_ENABLE_DFLASH_RAGGED_VERIFY.get() and not getattr(worker, "_is_domino", False) and can_use_draft_tree(worker) and bool(getattr(getattr(worker.target_worker.model_runner, "attn_backend", None), "supports_ragged_verify_graph", False))
def _tree_cfg(block_size):
    if not envs.SGLANG_ENABLE_DFLASH_TREE_VERIFY.get() or block_size <= 2: return 0, block_size
    return envs.SGLANG_DFLASH_TREE_VERIFY_MAX_BATCH_SIZE.get(), (16 if envs.SGLANG_DFLASH_TREE_VERIFY_MAX_NODES.get() >= 16 else block_size)
def tree_verify_num_nodes(bs, block_size=8):
    mbs, w = _tree_cfg(block_size)
    return w if 1 <= bs <= mbs else 0
def tree_verify_max_nodes(block_size=8):
    mbs, w = _tree_cfg(block_size)
    return w if mbs >= 1 else block_size
def ragged_verify_max_tokens(block_size=8):
    return max(block_size, min(16, envs.SGLANG_DFLASH_RAGGED_MAX_TOKENS.get())) if envs.SGLANG_ENABLE_DFLASH_RAGGED_VERIFY.get() and block_size > 2 else block_size
def ragged_verify_graph_width(block_size=8):
    w = ragged_verify_max_tokens(block_size)
    return ((w + 7) // 8) * 8 if w > block_size else w
def swap_verify_runtime(model_runner, state):
    sv = model_runner.attn_backend, model_runner.decode_cuda_graph_runner
    model_runner.attn_backend, model_runner.decode_cuda_graph_runner = state
    return sv
@triton.jit
def _draft_tree_kernel(edge, cids, dt_p, si_p, pl_p, ti_p, st_p, mcut, st_s, NS: tl.constexpr, K: tl.constexpr, N: tl.constexpr, LL: tl.constexpr, NSL: tl.constexpr, ND: tl.constexpr, MIN_K: tl.constexpr, HS: tl.constexpr):
    b, slot, node = tl.program_id(0), tl.arange(0, NSL), tl.arange(0, ND)
    rk = slot % K
    edge += b * NS * K * K
    sc = tl.load(edge + rk, mask=slot < K, other=-float("inf"))
    if HS:
        gi, g0 = tl.argmax(sc, 0, tie_break_left=True), tl.max(sc, 0)
        gsum, gmin, mcnt = g0, g0, tl.zeros((), tl.int32)
        tl.store(st_p + b * st_s + 3, g0)
        for d in tl.static_range(1, NS):
            gr = tl.load(edge + (d * K + gi) * K + rk, mask=slot < K, other=-float("inf"))
            gi, gl = tl.argmax(gr, 0, tie_break_left=True), tl.max(gr, 0)
            gsum, gmin = gsum + gl, tl.minimum(gmin, gl)
            tl.store(st_p + b * st_s + 3 + d, gl)
    cd, bits = tl.full((NSL,), 1, tl.int32), tl.where(node == 0, 1, 0)
    for i in tl.static_range(N - 1):
        best, mass = tl.argmax(sc, 0, tie_break_left=True), tl.max(sc, 0)
        if HS:
            mcnt += (mass >= mcut).to(tl.int32)
        d, r = tl.sum(tl.where(slot == best, cd, 0), 0), best % K
        tl.store(dt_p + b * (N - 1) + i, tl.load(cids + (b * NS + d - 1) * K + r))
        tl.store(si_p + b * (N - 1) + i, best)
        tl.store(pl_p + b * LL + i + 1, best)
        bits = tl.where(node == i + 1, (d << 16) | tl.sum(tl.where(node == best // K, bits & 0xFFFF, 0), 0) | (2 << i), bits)
        own = slot // K == i + 1
        sc = tl.where(own, mass + tl.load(edge + (d * K + r) * K + rk, mask=own & (d < NS), other=-float("inf")), tl.where(slot == best, -float("inf"), sc))
        cd = tl.where(own, d + 1, cd)
    tl.store(ti_p + b * N + node, bits, mask=node < N)
    if HS:
        tl.store(st_p + b * st_s, tl.minimum(tl.maximum(1 + mcnt, MIN_K), N).to(tl.float32))
        tl.store(st_p + b * st_s + 1, gsum)
        tl.store(st_p + b * st_s + 2, gmin)
def _alloc_tree_buffers(*, max_bs: int, num_nodes: int, num_steps: int, top_k: int, device):
    dt, d = torch.zeros((max_bs, num_nodes - 1), dtype=torch.int64, device=device), torch.arange(num_nodes, dtype=torch.int32, device=device)
    pl = torch.zeros((max_bs, top_k * max(num_steps - 1, (num_nodes + top_k - 2) // top_k) + 1), dtype=torch.int64, device=device)
    return dt, torch.zeros_like(dt), pl, ((d << 16) | ((2 << d) - 1)).repeat(max_bs, 1)
def _run_tree(cids, scores, n: int, bufs, step_stat=None, mass_cut=_TREE_MASS_CUTOFF, min_k: int = 2) -> None:
    bs, ns, tk, hs = *cids.shape, step_stat is not None
    edge = torch.log_softmax(scores.float(), dim=-1).nan_to_num(_MIN_EDGE_LOGPROB, _MAX_EDGE_LOGPROB, _MAX_EDGE_LOGPROB).clamp_max(_MAX_EDGE_LOGPROB)
    if edge.is_cuda:
        p2 = triton.next_power_of_2
        _draft_tree_kernel[(bs,)](edge, cids.contiguous(), *bufs, step_stat if hs else edge, float(mass_cut), int(step_stat.stride(0)) if hs else 1, ns, tk, n, bufs[2].shape[1], p2(n * tk), p2(n), int(min_k), hs)
        return
    dt, si, pl, ti = bufs
    for b in range(bs):
        sc, cd, bits, mcnt = torch.full((n * tk,), -float("inf")), [1] * (n * tk), [1] + [0] * (n - 1), 0
        sc[:tk] = edge[b, 0, 0]
        for i in range(n - 1):
            best = int(sc.argmax())
            mass, d, r = float(sc[best]), cd[best], best % tk
            mcnt += int(mass >= mass_cut)
            dt[b, i], si[b, i], pl[b, i + 1], sc[best] = cids[b, d - 1, r], best, best, -float("inf")
            bits[i + 1] = (d << 16) | (bits[best // tk] & 0xFFFF) | (2 << i)
            if d < ns:
                sc[(i + 1) * tk : (i + 2) * tk] = mass + edge[b, d, r]
            cd[(i + 1) * tk : (i + 2) * tk] = [d + 1] * tk
        ti[b, :n] = torch.tensor(bits, dtype=torch.int32)
        if hs:
            gi, gls = 0, []
            for d in range(ns):
                row = edge[b, d, 0 if d == 0 else gi]
                gi = int(row.argmax())
                gls.append(float(row[gi]))
            step_stat[b, :3] = step_stat.new_tensor([float(max(min_k, min(n, 1 + mcnt))), sum(gls), min(gls)])
            if step_stat.shape[1] >= 3 + ns:
                step_stat[b, 3 : 3 + ns] = step_stat.new_tensor(gls)
def build_draft_tree(*, candidate_ids, scores, num_nodes: int):
    bs, ns, tk = candidate_ids.shape
    bufs = _alloc_tree_buffers(max_bs=bs, num_nodes=num_nodes, num_steps=ns, top_k=tk, device=candidate_ids.device)
    _run_tree(candidate_ids, scores, num_nodes, bufs)
    return bufs
class DFlashTreeBuilder:
    def __init__(self, *, max_bs: int, num_steps: int, top_k: int, device, block_size=8, num_nodes=None):
        s = self
        s.block_size, s.num_steps, s.top_k, s.max_bs, s._fixed_nodes = block_size, num_steps, top_k, max_bs, num_nodes
        s.min_k = max(1, min(block_size, envs.SGLANG_DFLASH_RAGGED_MIN_TOKENS.get()))
        ws = sorted({num_nodes} if num_nodes is not None else ({n for b in range(1, max_bs + 1) if (n := tree_verify_num_nodes(b, block_size)) > 0} or {block_size}))
        with torch.inference_mode(False):
            s._buffers = {n: _alloc_tree_buffers(max_bs=max_bs, num_nodes=n, num_steps=max(num_steps, n - 1), top_k=top_k, device=device) for n in ws}
            s.step_stat = torch.zeros((max_bs, 3 + max(num_steps, 1)), dtype=torch.float32, device=device)
        s.num_nodes = num_nodes or (block_size if block_size in ws else ws[0])
        s.draft_tokens, s.selected_index, s.parent_list, s.tree_attention_info = s._buffers[s.num_nodes]
    def buffers(self, num_nodes: int):
        return self._buffers[num_nodes]
    def __call__(self, *, candidate_ids, scores) -> None:
        bs, n = candidate_ids.shape[0], (self._fixed_nodes or tree_verify_num_nodes(candidate_ids.shape[0], self.block_size))
        if bs <= self.max_bs and (bufs := self._buffers.get(n)) is not None:
            _run_tree(candidate_ids, scores, n, bufs, self.step_stat, _TREE_MASS_CUTOFF, self.min_k)
def accept_tree_greedy(*, candidates, links, target_predict, num_steps=None, valid_mask=None):
    bs, nn, dev = *target_predict.shape, target_predict.device
    cols, vm = (nn if num_steps is None else num_steps + 1), (links[3] if valid_mask is None and len(links) > 3 else valid_mask)
    cd, nt, ns = candidates.view(bs, nn), links[1], links[2]
    out, cl, bon = torch.zeros((bs, cols), dtype=torch.int64, device=dev), torch.empty((bs,), dtype=torch.int32, device=dev), torch.empty((bs,), dtype=torch.int64, device=dev)
    path = torch.arange(cols, dtype=torch.int64, device=dev).repeat(bs, 1)
    for b in range(bs):
        cur = cnt = 0
        for _ in range(min(cols - 1, nn - 1)):
            pr, ch = int(target_predict[b, cur]), int(nt[b, cur])
            while ch != -1 and not ((vm is None or int(vm[b, ch]) != 0) and int(cd[b, ch]) == pr):
                ch = int(ns[b, ch])
            if ch == -1:
                break
            out[b, cnt], cnt = pr, cnt + 1
            path[b, cnt] = cur = ch
        out[b, cnt] = bon[b] = int(target_predict[b, cur])
        cl[b] = cnt + 1
    return out, cl, bon, path
@triton.jit
def _accept_ragged_tree_kernel(cand_p, tp_p, es_p, vl_p, pl_p, ti_p, acc_p, cl_p, bon_p, out_p, nsl_p, path_p, S: tl.constexpr, TS: tl.constexpr, HT: tl.constexpr = 1):
    b, j, k = tl.program_id(0), tl.arange(0, 16), tl.arange(0, 16)
    nb, sb = tl.load(vl_p + b).to(tl.int32), tl.load(es_p + b).to(tl.int64)
    jm = j < nb
    cd = tl.load(cand_p + b * S + j, mask=jm, other=-2).to(tl.int64)
    if HT:
        am = (tl.load(ti_p + b * TS + j, mask=jm, other=0) & 0xFFFF) & ((1 << j) - 1)
        par = tl.max(tl.where(((am[:, None] >> k[None, :]) & 1) != 0, k[None, :], -1), axis=1)
    else: par = j - 1
    toks, nodes, cur, cnt = tl.zeros((16,), tl.int64), j.to(tl.int64), tl.zeros((), tl.int32), tl.zeros((), tl.int32)
    walk = cur == 0
    for _ in tl.static_range(S - 1):
        pred = tl.load(tp_p + sb + cur).to(tl.int64)
        hit = tl.min(tl.where(jm & (j > 0) & (par == cur) & (cd == pred), j, 16), axis=0)
        walk = walk & (hit < 16)
        toks = tl.where(walk & (j == cnt), pred, toks)
        cnt += walk.to(tl.int32)
        nodes, cur = tl.where(walk & (j == cnt), hit.to(tl.int64), nodes), tl.where(walk, hit, cur)
    last = tl.load(tp_p + sb + cur).to(tl.int64)
    tl.store(out_p + b * S + j, tl.where(j == cnt, last, toks), mask=j < S)
    if HT: tl.store(path_p + b * S + j, nodes, mask=j < S)
    tl.store(acc_p + b, cnt)
    tl.store(cl_p + b, cnt + 1)
    tl.store(bon_p + b, last)
    tl.store(nsl_p + b, tl.load(pl_p + b).to(tl.int64) + cnt + 1)
def accept_ragged_greedy(*, candidates, compact_predict, extend_start_loc, verify_lens, prefix_lens, tree_info=None):
    bs, s, dev, ht = *candidates.shape, candidates.device, tree_info is not None
    em = lambda *sh, dt=torch.int64: torch.empty(sh, dtype=dt, device=dev)
    if bs <= 0:
        zi, ez = em(0, dt=torch.int32), em(0, s)
        return (zi, zi, zi.long(), ez, zi.long(), ez) if ht else (zi, zi, zi.long(), ez, zi.long())
    acc, bon, out = em(bs, dt=torch.int32), em(bs), em(bs, s)
    cl, nsl, path = torch.empty_like(acc), torch.empty_like(bon), (torch.empty_like(out) if ht else out)
    _accept_ragged_tree_kernel[(bs,)](candidates.contiguous(), compact_predict.reshape(-1).contiguous(), extend_start_loc, verify_lens, prefix_lens, tree_info.contiguous() if ht else acc, acc, cl, bon, out, nsl, path, s, tree_info.shape[1] if ht else 1, ht)
    return (acc, cl, bon, out, nsl, path) if ht else (acc, cl, bon, out, nsl)
class _RaggedAlgoProxy:
    def __init__(self, base): self._base = base
    def supports_ragged_verify(self): return True
    def __getattr__(self, name): return getattr(self._base, name)
    def __eq__(self, other): return self._base == (other._base if isinstance(other, _RaggedAlgoProxy) else other)
    def __hash__(self): return hash(self._base)
def capture_ragged_verify_runtime(*, model_runner, block_size, max_tokens):
    mr = model_runner
    class _RaggedRunner(mr._decode_cuda_graph_runner_cls()):
        def _build_ragged_verify_token_buckets(s):
            mx, fine = s.max_bs * s.captured_req_width, (8, *range(16, 44, 4), *range(48, 320, 16), 320, 384, 512)
            return sorted({*(t for t in fine if t <= mx), *(b * s.captured_req_width for b in s.capture_bs)})
        def load_batch(s, fb, pp_proxy_tensors=None):
            super().load_batch(fb, pp_proxy_tensors=pp_proxy_tensors)
            rl, buf = getattr(getattr(fb, "spec_info", None), "ragged_verify_layout", None), s.buffers.num_token_non_padded
            if rl is not None and buf is not None and not s.require_mlp_tp_gather: buf.copy_(rl.qo_indptr_device[rl.bs].view_as(buf))
        def _capture_one_stream(s, stream_idx=None):
            bs0, s._ow = s.capture_bs, s.captured_req_width
            s.capture_bs, s.captured_req_width = s.capture_num_tokens, 1
            try: super()._capture_one_stream(stream_idx)
            finally: s.capture_bs, s.captured_req_width = bs0, s._ow
        def get_spec_info(s, num_tokens):
            w, s.captured_req_width = s.captured_req_width, getattr(s, "_ow", s.captured_req_width)
            try: return super().get_spec_info(num_tokens)
            finally: s.captured_req_width = w
    ew, res = max(max_tokens, block_size + 1), None
    try:
        with get_spec().override(speculative_num_draft_tokens=ew, speculative_num_steps=ew - 1, speculative_eagle_topk=1), envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            sw = mr.init_new_workspace
            try: ab = mr._get_attention_backend(init_new_workspace=True)
            finally: mr.init_new_workspace = sw
            sv, oa = swap_verify_runtime(mr, (ab, None)), mr.spec_algorithm
            mr.spec_algorithm = _RaggedAlgoProxy(oa)
            try: gr = _RaggedRunner(mr, attn_backend=ab, speculative_num_steps=max_tokens - 1, speculative_num_draft_tokens=max_tokens)
            finally:
                mr.spec_algorithm = oa
                swap_verify_runtime(mr, sv)
        if torch.cuda.is_available():
            zi, d = torch.ones((1,), dtype=torch.int32, device=mr.device), torch.arange(16, dtype=torch.int32, device=mr.device)
            ti = ((d << 16) | ((2 << d) - 1))[None, :]
            for s in dict.fromkeys((block_size, max_tokens)):
                z = torch.zeros((1, s), dtype=torch.int64, device=mr.device)
                for t in (None, ti): accept_ragged_greedy(candidates=z, compact_predict=z.view(-1), extend_start_loc=zi * 0, verify_lens=zi, prefix_lens=zi, tree_info=t)
        res = ab, gr
    except Exception as e: logger.warning("DFLASH ragged verify graph failed: %s", e)
    from sglang.srt.speculative.dflash_context_kv_graph import _tp_all_ok  # isort: skip
    return res if _tp_all_ok(res is not None) else None
# fmt: on
