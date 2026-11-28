import copy
import numpy as np
import torch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.spec_utils import SIMULATE_ACC_LEN


def verify(w, batch, draft_input, drafted, on_publish):
	from sglang.srt.managers.scheduler import GenerationBatchResult

	lk, bs, blk = w._request_lookup, len(batch.reqs), int(w.block_size)
	prev = w.__dict__.get("_next_block_prev")
	if prev is None:
		be = w.model_runner.attn_backend
		on = isinstance(be, FlashAttentionBackend) and not (be.use_mla or be.fa_skip_kv_cache)
		on = on and not (
			w._need_mamba_verify_commit or w.use_compact_draft_cache or w.lilicorr is not None or get_parallel().attn_dp_enabled or SIMULATE_ACC_LEN > 0
		)
		prev = w._next_block_prev = np.full(lk.key.shape[0], -1) if on else False
	if prev is False or batch.is_extend_in_batch:
		return None
	slots = np.array([r.kv.req_pool_idx for r in batch.reqs])
	committed = np.array([r.kv.kv_committed_len for r in batch.reqs])
	whole = np.isin(committed - prev[slots], (blk, 2 * blk))
	prev[slots] = committed
	notes, flags = lk.notes, lk.rings[lk.ct % 3]
	lk.ct += 1
	flags[:bs].copy_(lk.next_ok[:bs], non_blocking=True)
	lk.notes = notes[-1:] + [(slots, flags)]
	room = getattr(w.target_worker.model_runner.decode_cuda_graph_runner, "max_bs", 0) - bs
	if len(notes) < 2 or room <= 0 or not w._can_skip_verify_logits(batch, batch.sampling_info):
		return None
	s, f = notes[0]
	n = min(int(np.count_nonzero(whole & np.isin(slots, s[f[: len(s)].numpy() != 0]))), room)
	if not n:
		return None
	tokens, _, loc_2d, _ = drafted
	pre = batch.seq_lens
	served = lk.next_ok[:bs]
	rows = torch.argsort(served, descending=True, stable=True)[:n]
	pools = torch.cat([batch.req_pool_indices, batch.req_pool_indices[rows]])
	pre2 = torch.cat([pre, pre[rows] + blk])
	if batch.seq_lens_cpu is not None:
		host = batch.seq_lens_cpu + blk
	elif draft_input.nxt_kv_lens_cpu is not None:
		host = draft_input.nxt_kv_lens_cpu
	else:
		host = torch.tensor([r.kv.kv_allocated_len for r in batch.reqs], dtype=torch.int32)
	host = torch.cat([host, (host.max() + blk).expand(n)])
	tokens2 = torch.cat([tokens, lk.next_block[rows]])
	pos = (pre2.unsqueeze(1) + w._block_pos_offsets).to(torch.int64)
	loc2 = torch.cat([loc_2d, w.model_runner.req_to_token_pool.req_to_token[pools[bs:].long().unsqueeze(1), pos[bs:]].to(loc_2d.dtype)])
	plan = w.target_worker.model_runner.kv_index_translator.plan(
		req_pool_indices=pools, seq_lens=pre2, seq_lens_cpu=host, write_virtual=loc2.view(-1), read_extent=blk
	)
	vin = DFlashVerifyInput(
		draft_token=tokens2.view(-1),
		positions=pos.view(-1),
		draft_token_num=blk,
		custom_mask=None,
		capture_hidden_mode=CaptureHiddenMode.FULL,
		kv_loc_plan=plan,
	)
	eb = copy.copy(batch)
	eb.req_pool_indices, eb.seq_lens, eb.out_cache_loc, eb.seq_lens_cpu, eb.seq_lens_sum = pools, pre2, loc2.view(-1), host, int(host.sum())
	fb, _ = vin.prepare_for_verify(eb, w.target_worker)
	batch.out_cache_loc, batch.input_ids, batch.spec_info, batch.forward_mode = eb.out_cache_loc, tokens.view(-1), vin, eb.forward_mode
	out = w.target_worker.forward_batch_generation(batch=None, forward_batch=fb, is_verify=True, skip_attn_backend_init=True)
	lo, lp, predict = out.logits_output, w._target_logits_processor, None
	if lp is not None and lp.is_deferred_shard(lo.next_token_logits):
		predict, lo.next_token_logits = lp.deferred_argmax(lo.next_token_logits), None
	acc, commit, bonus, toks, _ = w._accept_block(
		candidates=tokens2,
		next_token_logits=lo.next_token_logits,
		sampling_info=batch.sampling_info,
		draft_input=draft_input,
		prefix_lens=pre2,
		bs=bs + n,
		target_predict=predict,
	)
	lk.record_outcome(commit[:bs], toks[:bs], bs)
	chained = (served[rows] != 0) & (acc[rows] == blk - 1) & (bonus[rows] == tokens2[bs:, 0])
	commit2 = torch.where(chained, commit[bs:], 0)
	req_commit = commit[:bs].index_add(0, rows, commit2)
	req_bonus = bonus[:bs].clone()
	req_bonus[rows] = torch.where(chained, bonus[bs:], bonus[rows])
	req_out = toks.new_zeros((bs, 2 * blk))
	req_out[:, :blk] = toks[:bs]
	req_out[rows, blk:] = toks[bs:]
	new_seq_lens = pre + req_commit.to(pre.dtype)
	if on_publish is not None:
		on_publish(new_seq_lens)
	loc = w._draft_write_ids(plan)
	h = lo.hidden_states
	w._append_target_hidden_to_draft_kv_by_loc(
		target_hidden=h.reshape(-1, h.shape[-1]),
		cache_loc=loc,
		cache_loc_2d=loc.view(loc2.shape),
		positions=pos.view(-1),
		commit_lens=torch.cat([commit[:bs], commit2]),
	)
	lo.hidden_states = None
	return GenerationBatchResult(
		logits_output=lo,
		next_token_ids=req_out.view(-1),
		accept_lens=req_commit,
		can_run_cuda_graph=out.can_run_cuda_graph,
		next_draft_input=w._make_next_draft_input_decode(bonus_tokens=req_bonus, new_seq_lens=new_seq_lens),
		speculative_num_draft_tokens=blk,
		speculative_output_stride=2 * blk,
		new_seq_lens=new_seq_lens,
		extra_keep_alive_refs=[fb],
		routed_experts_output=out.routed_experts_output,
		indexer_topk_output=out.indexer_topk_output,
	)
