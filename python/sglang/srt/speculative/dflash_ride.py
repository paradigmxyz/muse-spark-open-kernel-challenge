from __future__ import annotations

import copy
import functools
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.attention.muse_spark_prefill_attention import (
 MIN_TOKENS as CONTIGUOUS_KV_MIN_TOKENS,
)

if TYPE_CHECKING:
 from sglang.srt.managers.schedule_batch import ScheduleBatch
 from sglang.srt.model_executor.forward_batch_info import ForwardBatch

_FA3_TILE_ROWS = 192
_TILE_MARGIN = 2


def riders_in_call(
 seq_lens, *, block: int, q_per_kv: int, kv_heads: int, sms: int, margin: int = _TILE_MARGIN
) -> int:
 tiles = sum(-(-n * q_per_kv // _FA3_TILE_ROWS) for n in seq_lens) * kv_heads
 free = -(-tiles // sms) * sms - tiles - margin
 return max(free // (-(-block * q_per_kv // _FA3_TILE_ROWS) * kv_heads), 0)


@functools.lru_cache(maxsize=None)
def _sm_count(device) -> int:
 return torch.cuda.get_device_properties(device).multi_processor_count


def can_ride(extend: ScheduleBatch, running: ScheduleBatch) -> bool:
 reqs = running.reqs
 return (
  bool(reqs)
  and extend.forward_mode.is_extend()
  and not extend.forward_mode.is_target_verify()
  and extend.extend_num_tokens <= envs.SGLANG_DFLASH_RIDE_MAX_EXTEND_TOKENS.get()
  and not (
   len(extend.reqs) == 1
   and extend.extend_num_tokens >= CONTIGUOUS_KV_MIN_TOKENS
  )
  and extend.chunked_req is None
  and extend.input_embeds is None
  and not extend.is_prefill_only
  and not extend.return_logprob
  and not extend.return_hidden_states
  and not extend.has_grammar
  and not any(
   r.return_routed_experts or r.multimodal_inputs is not None
   for r in extend.reqs
  )
  and not running.return_logprob
  and not running.return_hidden_states
  and not running.has_grammar
  and running.sampling_info.is_all_greedy
  and not any(r.return_routed_experts for r in reqs)
 )


def ride_enabled() -> bool:
 return envs.SGLANG_ENABLE_DFLASH_RIDE_ALONG.get()


def _rows(aux_hidden_states, rows: slice):
 if aux_hidden_states is None or isinstance(aux_hidden_states, torch.Tensor):
  return None if aux_hidden_states is None else aux_hidden_states[rows]
 return [tap[rows] for tap in aux_hidden_states]


def _mergeable(metadata) -> bool:
 return (
  metadata.page_table is not None
  and metadata.local_attn_metadata is None
  and metadata.swa_spec_metadata is None
  and metadata.image_token_ranges is None
  and metadata.encoder_lens_int32 is None
  and metadata.pa_swa_page_table is None
 )


def _cat_tables(tables):
 if any(t is None for t in tables):
  return None
 width = max(t.shape[1] for t in tables)
 return torch.cat([F.pad(t, (0, width - t.shape[1])) for t in tables])


def _join(head, riders, first: int, last: int, *, head_rows: int):
 rows, block = slice(first, last), riders.max_seq_len_q
 own = [] if head is None else [head]
 out = copy.copy(riders if head is None else head)
 cu_q = riders.cu_seqlens_q[first : last + 1] - riders.cu_seqlens_q[first]
 out.cu_seqlens_q = cu_q if head is None else torch.cat([head.cu_seqlens_q, cu_q[1:] + head.cu_seqlens_q[-1]])
 out.cache_seqlens_int32 = torch.cat(
  [p.cache_seqlens_int32 for p in own] + [riders.cache_seqlens_int32[rows]]
 )
 out.cu_seqlens_k = F.pad(
  torch.cumsum(out.cache_seqlens_int32, dim=0, dtype=torch.int32), (1, 0)
 )
 out.max_seq_len_q = max([p.max_seq_len_q for p in own] + [block])
 out.max_seq_len_k = max([p.max_seq_len_k for p in own] + [riders.max_seq_len_k])
 out.page_table = _cat_tables([p.page_table for p in own] + [riders.page_table[rows]])
 swa = riders.swa_page_table
 out.swa_page_table = _cat_tables(
  [p.swa_page_table for p in own] + [None if swa is None else swa[rows]]
 )
 loc = riders.swa_out_cache_loc
 locs = [None if p.swa_out_cache_loc is None else p.swa_out_cache_loc[:head_rows] for p in own]
 locs.append(None if loc is None else loc[first * block : last * block])
 out.swa_out_cache_loc = None if any(x is None for x in locs) else torch.cat(locs)
 return out


class RideRows:
 def __init__(self, forward_batch: ForwardBatch):
  self.forward_batch = forward_batch
  self.num_extend_tokens = 0
  self.metadata = None
  self.logits_output = None
  self.extend_seq_lens = None
  self._calls = None

 def attach(self, extend: ForwardBatch, attn_backend) -> None:
  rider = self.forward_batch
  attn_backend.init_forward_metadata(rider)
  self.metadata = attn_backend.forward_metadata
  self.num_extend_tokens = extend.input_ids.shape[0]
  self.extend_seq_lens = extend.extend_seq_lens_cpu or [self.num_extend_tokens]
  extend.input_ids = torch.cat(
   [extend.input_ids, rider.input_ids.type_as(extend.input_ids)]
  )
  extend.positions = torch.cat(
   [extend.positions, rider.positions.type_as(extend.positions)]
  )
  extend.out_cache_loc = torch.cat([extend.out_cache_loc, rider.out_cache_loc])
  extend._init_num_token_non_padded(
   device=extend.input_ids.device, is_draft_worker=False
  )
  extend.ride = self

 def _plan(self, extend_metadata, layer, device):
  if self._calls is not None and self._calls[0] is extend_metadata:
   return self._calls[1]
  n, riders = self.num_extend_tokens, self.metadata
  count, block = self.forward_batch.batch_size, riders.max_seq_len_q
  if layer.k_scale is not None or not (
   _mergeable(extend_metadata) and _mergeable(riders)
  ):
   calls = [(0, n, extend_metadata, False), (n, n + count * block, riders, True)]
  else:
   inside = min(
    count,
    riders_in_call(
     self.extend_seq_lens,
     block=block,
     q_per_kv=layer.tp_q_head_num // layer.tp_k_head_num,
     kv_heads=layer.tp_k_head_num,
     sms=_sm_count(device) if device.type == "cuda" else 132,
    ),
   )
   head = (
    _join(extend_metadata, riders, 0, inside, head_rows=n)
    if inside
    else extend_metadata
   )
   calls = [(0, n + inside * block, head, False)]
   if inside < count:
    rest = _join(None, riders, inside, count, head_rows=0)
    calls.append((n + inside * block, n + count * block, rest, False))
  self._calls = (extend_metadata, calls)
  return calls

 def attention(self, backend, q, k, v, layer, forward_batch, save_kv_cache):
  out = forward_batch._attn_output
  cache_loc, positions = forward_batch.out_cache_loc, forward_batch.positions
  extend_metadata = backend.forward_metadata
  results, end = [], 0
  forward_batch.ride = None
  try:
   for first, end, metadata, own in self._plan(extend_metadata, layer, q.device):
    batch = self.forward_batch if own else forward_batch
    backend.forward_metadata = metadata
    if not own:
     batch.out_cache_loc = cache_loc[first:end]
     if positions is not None:
      batch.positions = positions[first:end]
    batch._attn_output = None if out is None else out[first:end]
    rows = slice(first, end)
    kv = (None, None) if k is None else (k[rows], v[rows])
    results.append(
     backend.forward_extend(q[rows], *kv, layer, batch, save_kv_cache)
    )
    batch._attn_output = None
  finally:
   forward_batch.ride = self
   forward_batch.out_cache_loc, forward_batch.positions = cache_loc, positions
   forward_batch._attn_output = out
   backend.forward_metadata = extend_metadata
  if out is None:
   return torch.cat([r.reshape(r.shape[0], -1) for r in results])
  rows, first = out[:end], 0
  for r in results:
   dst = rows[first : first + r.shape[0]]
   if r.data_ptr() != dst.data_ptr():
    dst.view(r.shape).copy_(r)
   first += r.shape[0]
  return rows

 def logits(self, logits_processor, hidden_states, lm_head, extend, aux_hidden_states):
  n, m = self.num_extend_tokens, self.forward_batch.input_ids.shape[0]
  self.logits_output = logits_processor(
   None,
   hidden_states[n : n + m],
   lm_head,
   self.forward_batch,
   _rows(aux_hidden_states, slice(n, n + m)),
  )
  return logits_processor(
   None,
   hidden_states[:n],
   lm_head,
   extend,
   _rows(aux_hidden_states, slice(0, n)),
  )
