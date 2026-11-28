import logging
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.utils import print_info_once
from sglang.srt.utils.cuda_vmm_utils import all_ranks_ok
logger = logging.getLogger(__name__)
TREE_LANES = 128
@triton.jit
def _tree_masks(parent, prefix, bits, depth, positions, b, live, R: tl.constexpr):
	rows = tl.arange(0, R)
	par = tl.load(parent + b * (R - 1) + rows - 1, mask=live & (rows >= 1), other=0).to(tl.int32)
	par = tl.where(live, par, tl.maximum(rows - 1, 0))
	vb = tl.where(rows == 0, 1, 0)
	vd = tl.zeros([R], tl.int32)
	for r in tl.static_range(1, R):
		pr = tl.sum(tl.where(rows == r, par, 0), axis=0)
		vb = tl.where(rows == r, tl.sum(tl.where(rows == pr, vb, 0), axis=0) | (1 << r), vb)
		vd = tl.where(rows == r, tl.sum(tl.where(rows == pr, vd, 0), axis=0) + 1, vd)
	tl.store(bits + b * R + rows, vb.to(tl.uint8))
	tl.store(depth + b * R + rows, vd.to(tl.int8))
	pre = tl.load(prefix + b, mask=live, other=0)
	tl.store(positions + b * R + rows, pre + vd.to(pre.dtype), mask=live)
@triton.jit(do_not_specialize=["r2t_stride", "hist_stride", "hist_width"])
def _tree_accept_kernel(cand, parent, pred, slots, r2t, r2t_stride, req_rows, prefix, acc_out, crow_out, bonus_out, out_tok, com_out,
						nsl_out, dids, dout, hist, hist_stride, hist_width, R: tl.constexpr, HAS_HIST: tl.constexpr):
	b = tl.program_id(0)
	r = tl.arange(0, R)
	tok = tl.load(cand + b * R + r)
	par = tl.load(parent + b * (R - 1) + r - 1, mask=r >= 1, other=-1)
	tp = tl.load(pred + b * R + r)
	cur = tl.zeros([], tl.int32)
	acc = tl.zeros([], tl.int32)
	path = tl.zeros([R], tl.int32)
	want = tl.sum(tl.where(r == 0, tp, 0), axis=0)
	for d in tl.static_range(1, R):
		hit = (par == cur) & (tok == want)
		found = tl.max(hit.to(tl.int32), axis=0)
		cur = tl.where(found == 1, tl.min(tl.where(hit, r, R), axis=0), cur)
		acc += found
		path = tl.where(r == d, cur, path)
		want = tl.sum(tl.where(r == cur, tp, 0), axis=0)
	on = (path[:, None] == r[None, :]) & (r[:, None] <= acc)
	onp = tl.max(on.to(tl.int32), axis=0)
	pos = tl.where(onp == 1, tl.sum(tl.where(on, r[:, None], 0), axis=0), acc + tl.cumsum(1 - onp, axis=0))
	sel = pos[None, :] == r[:, None]
	crow = tl.sum(tl.where(sel, r[None, :], 0), axis=1)
	sl = tl.load(slots + b * R + r)
	di = tl.load(dids + b * R + r)
	tl.debug_barrier()
	ndi = tl.sum(tl.where(sel, di[None, :], 0), axis=1)
	nsl = tl.sum(tl.where(sel, sl[None, :], 0), axis=1)
	out = tl.sum(tl.where(pos[None, :] == r[:, None] + 1, tok[None, :], 0), axis=1)
	out = tl.where(r == acc, want, out)
	tl.store(acc_out + b, acc.to(tl.int64))
	tl.store(crow_out + b * R + r, crow.to(tl.int64))
	tl.store(bonus_out + b, want)
	tl.store(out_tok + b * R + r, out)
	tl.store(com_out + b, acc + 1)
	pre = tl.load(prefix + b)
	tl.store(nsl_out + b, pre + (acc + 1).to(pre.dtype))
	tl.store(slots + b * R + r, nsl)
	row = tl.load(req_rows + b).to(tl.int64)
	tl.store(r2t + row * r2t_stride + pre.to(tl.int64) + r, nsl.to(r2t.dtype.element_ty))
	tl.store(dout + b * R + r, ndi)
	if HAS_HIST:
		col = pre.to(tl.int64) + 1 + r
		tl.store(hist + row * hist_stride + col, out.to(tl.int32), mask=(r < R - 1) & (col < hist_width))
def tree_accept_fused(*, candidates, tree_parent, target_predict, verify_slots, req_to_token, req_pool_indices, prefix_lens, draft_ids, draft_ids_out, hist=None):
	bs, R = candidates.shape
	acc, bonus, com = (torch.empty(bs, dtype=t, device=candidates.device) for t in (torch.long, target_predict.dtype, torch.int32))
	crow, out = (torch.empty(bs, R, dtype=torch.long, device=candidates.device) for _ in range(2))
	nsl = torch.empty_like(prefix_lens)
	h = req_to_token if hist is None else hist
	_tree_accept_kernel[(bs,)](candidates, tree_parent, target_predict.contiguous(), verify_slots, req_to_token, req_to_token.stride(0), req_pool_indices, prefix_lens, acc, crow, bonus, out, com, nsl, draft_ids, draft_ids_out, h, h.stride(0), h.shape[1], R=R, HAS_HIST=hist is not None)
	return acc, com, bonus, out, nsl, crow
@triton.jit
def _online_cell(slot, k, pk, res, ik):
	sc = tl.where(k < 2, pk, res)
	sc = tl.where(sc != sc, 0.0, sc)
	bq = tl.minimum(tl.maximum((sc * 10.0).to(tl.int32), 0), 9)
	return ((slot * 4 + k) * 10 + bq) * 3 + tl.minimum(ik, 2), k * 10 + bq
@triton.jit
def _lattice_tables(cand, scores, block, bstride, LP, SU, b, N: tl.constexpr, K: tl.constexpr):
	c = tl.arange(0, K)
	for s in tl.static_range(N):
		x = tl.load(scores + ((b * N + s) * K + c[:, None]) * K + c[None, :])
		e = tl.exp(x - tl.max(x, axis=1)[:, None])
		pr = e / tl.sum(e, axis=1)[:, None]
		i1 = tl.argmax(pr, axis=1)
		pr2 = tl.where(c[None, :] == i1[:, None], -1.0, pr)
		i2 = tl.argmax(pr2, axis=1)
		o = ((b * N + s) * K + c) * 2
		tl.store(LP + o, libdevice.rint(tl.max(pr, axis=1) * 10000.0).to(tl.float64) / 10000.0)
		tl.store(LP + o + 1, libdevice.rint(tl.max(pr2, axis=1) * 10000.0).to(tl.float64) / 10000.0)
		free = (c[None, :] != i1[:, None]) & (c[None, :] != i2[:, None])
		a3 = tl.min(tl.where(free, c[None, :], K), axis=1)
		tl.store(SU + o * 2, i1)
		tl.store(SU + o * 2 + 1, i2)
		tl.store(SU + o * 2 + 2, a3)
		tl.store(SU + o * 2 + 3, tl.min(tl.where(free & (c[None, :] != a3[:, None]), c[None, :], K), axis=1))
	tl.debug_barrier()
	w = tl.zeros([], tl.int32)
	walk = tl.full([], 1, tl.int32)
	for s in tl.static_range(N):
		w = tl.load(SU + ((b * N + s) * K + w) * 4)
		walk = walk & (tl.load(cand + (b * N + s) * K + w) == tl.load(block + b * bstride + s)).to(tl.int32)
	return walk
@triton.jit(do_not_specialize=["bstride"])
def _online_count_kernel(cand, scores, block, bstride, flag, out_tok, acc, onl, LP, SU,
						 N: tl.constexpr, K: tl.constexpr, R: tl.constexpr, BUILT: tl.constexpr):
	b = tl.program_id(0)
	if BUILT:
		alive = tl.load(flag + b)
	else:
		alive = _lattice_tables(cand, scores, block, bstride, LP, SU, b, N, K)
	a = tl.load(acc + b).to(tl.int32)
	one = tl.full([], 1, tl.int64)
	p = tl.zeros([], tl.int32)
	for s in tl.static_range(N):
		alive = alive & (s <= a).to(tl.int32)
		tr = tl.load(out_tok + b * R + s)
		o = ((b * N + s) * K + p) * 2
		p0 = tl.load(LP + o)
		p1 = tl.load(LP + o + 1)
		res = 1.0 - p0 - p1
		for k in tl.static_range(4):
			c = tl.load(SU + o * 2 + k)
			cell, par = _online_cell(s, k, p0 if k == 0 else p1, res, c)
			hit = (tl.load(cand + (b * N + s) * K + c) == tr).to(tl.int64)
			tl.atomic_add(onl + cell, hit, mask=alive == 1, sem="relaxed")
			tl.atomic_add(onl + 840 + cell, one, mask=alive == 1, sem="relaxed")
			tl.atomic_add(onl + 1680 + par, hit, mask=alive == 1, sem="relaxed")
			tl.atomic_add(onl + 1720 + par, one, mask=alive == 1, sem="relaxed")
		cols = tl.arange(0, K)
		nxt = tl.min(tl.where(tl.load(cand + (b * N + s) * K + cols) == tr, cols, K), axis=0)
		alive = alive & (nxt < K).to(tl.int32)
		p = tl.where(nxt < K, nxt, 0)
def online_counts(device):
	return torch.zeros(1760, dtype=torch.int64, device=device)
def update_online_counts(*, counts, candidate_ids, scores, block, flag, out_tokens, accept_len, work, built):
	bs, n, k = candidate_ids.shape
	_online_count_kernel[(bs,)](candidate_ids, scores, block, block.stride(0), flag, out_tokens, accept_len, counts, work[0], work[1], N=n, K=k, R=out_tokens.shape[1], BUILT=built)
@triton.jit(do_not_specialize=["bstride", "bs"])
def _lattice_tree_kernel(cand, scores, block, bstride, LP, SU, LC, LV, LROW, out_par, onl, oflag, prefix, bits, depth, positions, bs,
						 N: tl.constexpr, K: tl.constexpr, L: tl.constexpr):
	b = tl.program_id(0)
	if b >= bs:
		_tree_masks(out_par, prefix, bits, depth, positions, b, b < bs, N + 1)
		return
	walk = _lattice_tables(cand, scores, block, bstride, LP, SU, b, N, K)
	tl.store(oflag + b, walk)
	lanes = tl.arange(0, L)
	main = lanes < N
	kp = (lanes - N) // 28
	r = (lanes - N) % 28
	jj = tl.zeros([L], tl.int32)
	for j in tl.static_range(1, N):
		jj = tl.where(r >= j * 7 - (j * (j - 1)) // 2, j, jj)
	slot = tl.where(main, lanes, jj + r - (jj * 7 - (jj * (jj - 1)) // 2))
	valid = kp < 3
	fork = ~main & (slot == jj)
	kk = tl.where(fork, kp + 1, 0)
	pl = tl.where(fork, jj - 1, lanes - 1)
	lp = tl.zeros([L], tl.int32)
	lc = tl.zeros([L], tl.int32)
	for s in tl.static_range(N):
		at = valid & (slot == s)
		p = tl.load(LC + b * L + pl, mask=at & (pl >= 0), other=0)
		lp = tl.where(at, p, lp)
		lc = tl.where(at, tl.load(SU + ((b * N + s) * K + p) * 4 + kk, mask=at, other=0), lc)
		tl.debug_barrier()
		tl.store(LC + b * L + lanes, lc, mask=at)
		tl.debug_barrier()
	ob = ((b * N + slot) * K + lp) * 2
	P0 = tl.load(LP + ob, mask=valid, other=0.0)
	P1 = tl.load(LP + ob + 1, mask=valid, other=0.0)
	res = 1.0 - P0 - P1
	pk = tl.where(kk == 0, P0, P1)
	cell, par = _online_cell(slot, kk, pk, res, lc)
	one = tl.full([L], 1.0, tl.float64)
	q0 = tl.where(kk < 2, tl.where(pk != pk, 0.0, pk), tl.where(res != res, 0.0, res) / 14.0)
	q0 = tl.minimum(tl.maximum(q0, one / 10000.0), one - one / 10000.0)
	hp = tl.load(onl + 1680 + par, mask=valid, other=0).to(tl.float64)
	qp = (hp + 4.0 * q0) / (tl.load(onl + 1720 + par, mask=valid, other=0).to(tl.float64) + 4.0)
	h = tl.load(onl + cell, mask=valid, other=0).to(tl.float64)
	q = (h + 4.0 * qp) / (tl.load(onl + 840 + cell, mask=valid, other=0).to(tl.float64) + 4.0)
	v = tl.zeros([L], tl.float64)
	for s in tl.static_range(N):
		at = valid & (slot == s)
		v = tl.where(at, tl.load(LV + b * L + pl, mask=at & (pl >= 0), other=1.0) * q, v)
		tl.debug_barrier()
		tl.store(LV + b * L + lanes, v, mask=at)
		tl.debug_barrier()
	dep = slot + 1
	vv = tl.where(valid, v, -1.0)
	vi, vj = vv[:, None], vv[None, :]
	di, dj = dep[:, None], dep[None, :]
	before = (vj > vi) | ((vj == vi) & ((dj < di) | ((dj == di) & (lanes[None, :] < lanes[:, None]))))
	sel = (tl.sum(before.to(tl.int32), axis=1) < N) & valid
	keep = tl.sum(tl.where(main & sel, 1, 0), axis=0)
	row = tl.where(main, lanes + 1, keep + tl.cumsum(tl.where(main, 0, sel.to(tl.int32)), axis=0))
	tl.store(LROW + b * L + lanes, row)
	tl.debug_barrier()
	par = tl.load(LROW + b * L + pl, mask=pl >= 0, other=0)
	m = sel & (walk == 1)
	tl.store(block + b * bstride + row - 1, tl.load(cand + (b * N + slot) * K + lc, mask=valid, other=0), mask=m)
	tl.store(out_par + b * N + row - 1, par.to(tl.int64), mask=m)
	tl.store(out_par + b * N + lanes, lanes.to(tl.int64), mask=main & (walk == 0))
	tl.debug_barrier()
	_tree_masks(out_par, prefix, bits, depth, positions, b, b < bs, N + 1)
def build_lattice_tree(*, candidate_ids, scores, block, counts, flag, work, prefix_lens, bits, depth):
	bs, n, k = candidate_ids.shape
	parent = torch.empty(bs, n, dtype=torch.long, device=block.device)
	positions = torch.empty(bs, n + 1, dtype=prefix_lens.dtype, device=block.device)
	_lattice_tree_kernel[(bits.shape[0],)](candidate_ids, scores, block, block.stride(0), *work, parent, counts, flag, prefix_lens, bits, depth, positions, bs, N=n, K=k, L=TREE_LANES, num_warps=8, enable_fp_fusion=False)
	return parent, positions.reshape(-1)
def tree_work(rows, n, k, device):
	f = lambda *s, dt=torch.int32: torch.empty(*s, dtype=dt, device=device)
	return (f(rows, n, k, 2, dt=torch.float64), f(rows, n, k, 4), f(rows, TREE_LANES), f(rows, TREE_LANES, dt=torch.float64), f(rows, TREE_LANES))
def tree_init(w):
	w._tree = w._tree_online_args = None
	w._tree_masks_dirty = False
	cap = w.selector is not None and not w.use_compact_draft_cache
	cap = cap and (int(w.block_size), int(w.selector.top_k)) == (8, 16)
	ok = cap and _reads_masks(w)
	if ok:
		try: _prepare(w)
		except Exception as err:
			logger.warning("DFLASH lattice tree: kernels did not build (%s)", err)
			ok = False
	if cap and get_parallel().tp_group.world_size > 1: ok = all_ranks_ok(get_parallel().tp_group.cpu_group, ok)
	w._tree_attention_ok = ok
	if cap: logger.info("DFLASH lattice tree: %s", "on" if ok else "off")
def _prepare(w):
	from sglang.kernels.ops.attention.muse_spark_verify_attention import tree_masks
	n, k = int(w.block_size) - 1, int(w.selector.top_k)
	z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=w.device)
	w._tree_online_counts = online_counts(w.device)
	w._tree_online_flag = z(128, dt=torch.int32)
	w._tree_work = tree_work(128, n, k, w.device)
	w._tree_masks = tree_masks(w.device)
	w._tree_chain_masks = [t.clone() for t in w._tree_masks]
	lattice = dict(candidate_ids=z(1, n, k), scores=z(1, n, k, k, dt=torch.float32), block=z(1, n + 1)[:, 1:], counts=online_counts(w.device), flag=w._tree_online_flag[:1], work=w._tree_work)
	build_lattice_tree(**lattice, prefix_lens=z(1), bits=z(2, n + 1, dt=torch.uint8), depth=z(2, n + 1, dt=torch.int8))
	for hist in (None, z(1, 2 * n + 2, dt=torch.int32)):
		tree_accept_fused(candidates=z(1, n + 1), tree_parent=z(1, n), target_predict=z(1, n + 1), verify_slots=z(1, n + 1), req_to_token=z(1, 2 * n + 2, dt=torch.int32), req_pool_indices=z(1), prefix_lens=z(1), draft_ids=z(1, n + 1), draft_ids_out=z(1, n + 1), hist=hist)
	for built in (True, False):
		for dt in (torch.int64, torch.int32):
			update_online_counts(**lattice, out_tokens=z(1, n + 1), accept_len=z(1, dt=dt), built=built)
def _reads_masks(w):
	from sglang.kernels.ops.attention.muse_spark_verify_attention import available
	from sglang.srt.models.muse_spark import MuseSpark1xAttention
	r = w.target_worker.model_runner
	layers = [m for m in r.model.modules() if isinstance(m, MuseSpark1xAttention)]
	w._tree_windows = sorted({max(m.attn.sliding_window_size, 0) for m in layers})
	w._tree_sms = torch.cuda.get_device_properties(w.device).multi_processor_count
	return (bool(layers) and all(m._verify_attention for m in layers) and r.kv_cache_dtype == torch.float8_e4m3fn and r.page_size == 1 and not get_parallel().attn_dp_enabled and not get_exec().overlap.enable_two_batch_overlap and available() is not None)
def tree_reset(w):
	if w._tree_masks_dirty:
		for m, c in zip(w._tree_masks, w._tree_chain_masks): m.copy_(c)
		w._tree_masks_dirty = False
def tree_accept(w, tree_parent, candidates, target_predict, prefix_lens, slots, pools, draft_ids):
	target_predict = target_predict.view(candidates.shape[0], int(w.block_size))
	w._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
	ids = torch.empty_like(draft_ids)
	return *tree_accept_fused(candidates=candidates, tree_parent=tree_parent, target_predict=target_predict, verify_slots=slots, req_to_token=w.model_runner.req_to_token_pool.req_to_token, req_pool_indices=pools, prefix_lens=prefix_lens, draft_ids=draft_ids, draft_ids_out=ids, hist=None if w._request_lookup is None else w._request_lookup.hist), ids
def tree_shape_ok(w, bs, seq_lens_cpu):
	from sglang.kernels.ops.attention.muse_spark_verify_attention import plan_verify_attention
	from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
	if seq_lens_cpu is None: return False
	width, sizes = int(seq_lens_cpu[:bs].max()) + int(w.block_size), [bs]
	g = w.target_worker.model_runner.decode_cuda_graph_runner
	if isinstance(g, DecodeCudaGraphRunner) and bs <= g.max_bs: sizes.append(next(s for s in g.capture_bs if s >= bs))
	return all(plan_verify_attention(s, width, w._tree_sms, x) is not None for s in sizes for x in w._tree_windows)
def tree_counts(w, out_tokens, accept_len):
	if w._tree_online_args is not None:
		update_online_counts(**w._tree_online_args, out_tokens=out_tokens, accept_len=accept_len)
def tree_maybe(w, batch, draft_input, draft_tokens, prefix_lens, can_graph, greedy):
	bs, ds = draft_tokens.shape[0], w._draft_sampler
	lattice = getattr(w, "_lattice", None) if ds is None or not can_graph else getattr(ds, "lattice", None)
	if not (w._tree_attention_ok and greedy and not batch.has_grammar and not batch.return_logprob and w._selector_sample is None and lattice is not None and bs <= w._tree_online_flag.shape[0]): return None
	inputs = dict(candidate_ids=lattice[0][:bs], scores=lattice[1][:bs].float(), block=draft_tokens[:, 1:], counts=w._tree_online_counts, flag=w._tree_online_flag, work=w._tree_work)
	built = tree_shape_ok(w, bs, batch.seq_lens_cpu if batch.seq_lens_cpu is not None else draft_input.nxt_kv_lens_cpu)
	w._tree_online_args = dict(inputs, built=built)
	if not built: return None
	t = build_lattice_tree(**inputs, prefix_lens=prefix_lens, bits=w._tree_masks[0], depth=w._tree_masks[1])
	print_info_once("DFLASH lattice tree: first tree verify")
	w._tree_masks_dirty = True
	return t
