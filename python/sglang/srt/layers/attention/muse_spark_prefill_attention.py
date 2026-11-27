from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once
from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_resources
from sglang.srt.utils.common import ceil_align

MIN_TOKENS = 8192
_FA3_TILE_ROWS, _FA3_KEY_BLOCK = 192, 160
_SPLIT_FILL_MIN_KEYS = 4096
_SPLIT_FILL_MIN_GAIN = 0.1
_ROW_BYTES = 128
_ROWS_PER_BLOCK = 64
_KV_BUFFER = "muse_spark_prefill_kv"


@triton.jit(do_not_specialize=["n"])
def _gather_rows(
 k_src, v_src, k_dst, v_dst, slots, n, WORDS: tl.constexpr, BLOCK: tl.constexpr
):
 rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
 mask = rows < n
 cols = tl.arange(0, WORDS)[None, :]
 slot = tl.load(slots + rows, mask=mask, other=0).to(tl.int64)
 src = slot[:, None] * WORDS + cols
 dst = rows.to(tl.int64)[:, None] * WORDS + cols
 mask = mask[:, None]
 tl.store(k_dst + dst, tl.load(k_src + src, mask=mask), mask=mask)
 tl.store(v_dst + dst, tl.load(v_src + src, mask=mask), mask=mask)


@cache_once
def _enabled() -> bool:
 return envs.SGLANG_ENABLE_MUSE_SPARK_ATTENTION_KERNELS.get()


@cache_once
def _split_fill_sms() -> int:
 if not (envs.SGLANG_ENABLE_MUSE_SPARK_FA3_SPLIT_FILL.get() and torch.cuda.is_available()):
  return 0
 props = torch.cuda.get_device_properties(torch.cuda.current_device())
 return props.multi_processor_count if props.major == 9 else 0


def _fa3_rounds(tiles: int, key_blocks: int, sms: int, sized_for: int) -> float:
 per_split = -(-11 * tiles * key_blocks // (10 * sized_for))
 splits = -(-key_blocks // per_split)
 return -(-tiles * splits // sms) / splits


def split_fill_sm_margin(
 forward_batch, rows: int, seqs: int, q_heads: int, kv_heads: int
) -> int:
 sms = _split_fill_sms()
 if not sms or forward_batch.forward_mode != ForwardMode.EXTEND:
  return 0
 seq_lens = forward_batch.seq_lens_cpu
 keys = 0 if seq_lens is None else int(seq_lens.max())
 if keys < _SPLIT_FILL_MIN_KEYS:
  return 0
 lens = list(forward_batch.extend_seq_lens_cpu or ())
 riders = seqs - len(lens)
 if riders < 0 or sum(lens) > rows:
  lens, riders = [], seqs
 block = -(-(rows - sum(lens)) // max(riders, 1))
 per_kv = q_heads // kv_heads
 tiles = kv_heads * sum(-(-n * per_kv // _FA3_TILE_ROWS) for n in lens + [block] * riders)
 if not tiles:
  return 0
 blocks = -(-keys // _FA3_KEY_BLOCK)
 fill = _fa3_rounds(tiles, blocks, sms, 2 * sms)
 if fill > (1 - _SPLIT_FILL_MIN_GAIN) * _fa3_rounds(tiles, blocks, sms, sms):
  return 0
 return -sms


def _row_bytes(cache: torch.Tensor) -> int:
 return cache.shape[2] * cache.shape[3] * cache.element_size()


def _supported(forward_batch, k_cache: torch.Tensor, v_cache: torch.Tensor) -> bool:
 return (
  forward_batch.forward_mode == ForwardMode.EXTEND
  and forward_batch.batch_size == 1
  and (forward_batch.extend_num_tokens or 0) >= MIN_TOKENS
  and forward_batch.seq_lens_cpu is not None
  and k_cache.shape[1] == 1
  and _row_bytes(k_cache) == _ROW_BYTES
  and _row_bytes(v_cache) == _ROW_BYTES
  and k_cache.is_contiguous()
  and v_cache.is_contiguous()
  and not torch.cuda.is_current_stream_capturing()
 )


def _gather_contiguous(
 k_cache: torch.Tensor, v_cache: torch.Tensor, slots: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
 rows = slots.shape[0]
 buffers = get_resources().buffers
 kv = buffers.get(_KV_BUFFER)
 if (
  kv is None
  or kv[0].shape[1] < rows
  or kv[0].shape[2:] != k_cache.shape[2:]
  or kv[0].dtype != k_cache.dtype
  or kv[0].device != k_cache.device
 ):
  shape = (1, ceil_align(rows, 16384), *k_cache.shape[2:])
  kv = buffers[_KV_BUFFER] = (k_cache.new_empty(shape), k_cache.new_empty(shape))
 words = [
  t.view(-1, _ROW_BYTES // t.element_size()).view(torch.int64)
  for t in (k_cache, v_cache, *kv)
 ]
 _gather_rows[(triton.cdiv(rows, _ROWS_PER_BLOCK),)](
  *words, slots, rows, WORDS=_ROW_BYTES // 8, BLOCK=_ROWS_PER_BLOCK
 )
 return kv[0][:, :rows], kv[1][:, :rows]


def contiguous_prefill_kv(
 *,
 forward_batch,
 k_cache: torch.Tensor,
 v_cache: torch.Tensor,
 page_table: torch.Tensor,
 plain_fa3: bool,
):
 if not (plain_fa3 and _enabled() and _supported(forward_batch, k_cache, v_cache)):
  return k_cache, v_cache, page_table
 seq_len = int(forward_batch.seq_lens_cpu[0])
 k, v = _gather_contiguous(k_cache, v_cache, page_table[0, :seq_len])
 return k, v, None
