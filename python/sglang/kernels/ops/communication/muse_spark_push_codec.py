from __future__ import annotations

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

_RAW_BLOCK = 1024


@triton.jit
def _put_coded(src, dst, W: tl.constexpr, WPOW: tl.constexpr):
 k = tl.arange(0, WPOW)
 m = k < W
 w = tl.load(src + k, mask=m, other=0)
 lo = w & 0xFFFF
 hi = (w >> 16) & 0xFFFF
 tl.store(dst + 2 * k, lo | ((lo ^ 0xFFFF) << 16), mask=m)
 tl.store(dst + 2 * k + 1, hi | ((hi ^ 0xFFFF) << 16), mask=m)


@triton.jit
def _get_coded(src, dst, W: tl.constexpr, WPOW: tl.constexpr):
 k = tl.arange(0, WPOW)
 m = k < W
 lo = tl.load(src + 2 * k, mask=m, other=0)
 hi = tl.load(src + 2 * k + 1, mask=m, other=0)
 tl.store(dst + k, (lo & 0xFFFF) | (hi << 16), mask=m)


@triton.jit
def _encode_kernel(
 raw, a, b, out,
 WR: tl.constexpr, WA: tl.constexpr, WB: tl.constexpr, WP: tl.constexpr,
 WAPOW: tl.constexpr, WBPOW: tl.constexpr, BLOCK: tl.constexpr,
):
 row = tl.program_id(0).to(tl.int64)
 dst = out + row * WP
 for start in tl.static_range(0, WR, BLOCK):
  col = start + tl.arange(0, BLOCK)
  m = col < WR
  tl.store(dst + col, tl.load(raw + row * WR + col, mask=m), mask=m)
 _put_coded(a + row * WA, dst + WR, WA, WAPOW)
 if WB > 0:
  _put_coded(b + row * WB, dst + WR + 2 * WA, WB, WBPOW)


@triton.jit
def _decode_kernel(
 packed, raw, a, b,
 WR: tl.constexpr, WA: tl.constexpr, WB: tl.constexpr, WP: tl.constexpr,
 WAPOW: tl.constexpr, WBPOW: tl.constexpr, BLOCK: tl.constexpr,
):
 row = tl.program_id(0).to(tl.int64)
 src = packed + row * WP
 for start in tl.static_range(0, WR, BLOCK):
  col = start + tl.arange(0, BLOCK)
  m = col < WR
  tl.store(raw + row * WR + col, tl.load(src + col, mask=m), mask=m)
 _get_coded(src + WR, a + row * WA, WA, WAPOW)
 if WB > 0:
  _get_coded(src + WR + 2 * WA, b + row * WB, WB, WBPOW)


def encode(
 raw: Optional[torch.Tensor], coded: Sequence[torch.Tensor], *, words: int
) -> torch.Tensor:
 a, b = coded[0], coded[1] if len(coded) > 1 else coded[0]
 wr = 0 if raw is None else raw.shape[1]
 wb = coded[1].shape[1] if len(coded) > 1 else 0
 out = a.new_empty((a.shape[0], words))
 _encode_kernel[(a.shape[0],)](
  a if raw is None else raw, a, b, out,
  WR=wr, WA=a.shape[1], WB=wb, WP=words,
  WAPOW=triton.next_power_of_2(a.shape[1]), WBPOW=triton.next_power_of_2(max(wb, 1)),
  BLOCK=_RAW_BLOCK,
 )
 return out


def decode(
 packed: torch.Tensor, *, raw_words: int, coded_words: Sequence[int]
) -> tuple[Optional[torch.Tensor], list[torch.Tensor]]:
 rows = packed.shape[0]
 raw = packed.new_empty((rows, raw_words)) if raw_words else None
 coded = [packed.new_empty((rows, w)) for w in coded_words]
 wb = coded_words[1] if len(coded_words) > 1 else 0
 _decode_kernel[(rows,)](
  packed, packed if raw is None else raw, coded[0], coded[-1],
  WR=raw_words, WA=coded_words[0], WB=wb, WP=packed.shape[1],
  WAPOW=triton.next_power_of_2(coded_words[0]), WBPOW=triton.next_power_of_2(max(wb, 1)),
  BLOCK=_RAW_BLOCK,
 )
 return raw, coded
