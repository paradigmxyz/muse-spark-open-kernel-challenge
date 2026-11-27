# okc: problem=muse_bf16_proj

# Dispatch and admission reasons (M is the token count; Q/O/P/U/R name the five layers).
# The natural ranges below follow kernel tiles, capacity, or measured crossovers.
# Above M 256 the tile routes end (WGMMA N <= 256); the fallback uses the library GEMM.
# Q: M 1 is a single-vector kernel, with one 16 KiB activation row staged once.
# Q1P uses 128 CTAs of 18 output rows, 9 consumer warps and a shared overflow pool.
# Its pool sizes 6912/7168/7680/10240 bound the per-CTA overflow storage; prepare picks
# the smallest that fits the current weights. More than 16 escapes per row falls back.
# Q M 2-4 uses the 18-row n8 MMA kernel; M 5-8 uses 64-row n8 tiles and 3-way split-K.
# That 4/5 crossover is measured; M 9-16/17-32 uses 16/32-token WGMMA tiles.
# Q M 33-64/65-128 uses 64/128-token tiles; M 129-192 keeps the 192-token tile.
# Q M 193-256 uses a 256-token Stream-K tile across the 132 SMs.
# Q1's fallback stages X in shared memory only through K 28672, its capacity limit.
# O: M 1 is a single-vector kernel at N 8192, K 1024; four FP32 accumulator sets
# shorten its dependent MMA chains, with each later weight stage copied separately.
# O M 2-4 uses short-K n8; M 5-8 starts at the measured n8 crossover.
# O M 9-16/17-32/33-64/65-128 uses 16/32/64/128-token tiles.
# O's full-output M 128 variant hardcodes both that token count and output pitch 8192.
# P: M 1 is a single-vector kernel with a compile-time trip count at K 8192.
# P M 1's fork deepens its weight ring to 8 slots: 205,056-207,104 B at OVCAP 896-1152, inside sm_90's 227 KiB.
# P M 2-4 instantiates each M at compile time; M 5-8 starts at the measured n8 crossover.
# P M 9-16/17-32 uses 16/32-token tiles; M 33-64 takes the m 65-128 compressed tail, whose
# fallback is 32-row weight tiles (33-48) and 64-row tiles with 2-way split-K (49-64).
# P M 65-128/129-192/193-255 uses 128/192/partial-256-token tiles.
# P M 256 is the full tile required by the aligned stage-major launch.
# The pooler tail0 path admits every M 9-32: K 8192 makes (nst - 1) % ST == 0.
# U: M <= 8 computes the problem's N 1024 slice; above 8 it computes all N 8192 rows.
# U M 1 uses a single-vector kernel; the M 8 fast path hardcodes a complete n8 tile.
# U M 5-8's fork keeps those tiles and splits each MMA chain over four FP32 accumulator sets.
# U M 9-16/17-32/33-64/65-128 uses 16/32/64/128-token tiles.
# U's M 17-32 B-ls fork (lk) keeps that tile range. Exact finite 2 W shifts its
# exponent-window phase to reduce overflow bytes; sums are halved before BF16 stores.
# O/U M 129-240 rounds the WGMMA token width up to a multiple of 16 (U's M 168-207 off
# those multiples take F.linear); M 241-256 takes the 256-token routes. U's compact
# 8-stage ring fits only through width 160:
# 1024 + 8 * (8192 + 128 * 160) = 230400 B; width 176 exceeds the 227 KiB budget.
# R: M 1 uses exact FP32 weights in a lossless 28-bit form. At M 3-4 the CUDA-core
# path halves its load ring to bound registers; it holds at most 4 token accumulators.
# R M 5-8/9-16/17-32/33-64/65-128 uses 8/16/32/64/128-token tiles on the hi/lo pair.
# R M 8's zeroing specialization covers the complete 8 x 256 output in 512 float4s.
# R M 129-192 uses 4 weight tiles x 2 token tiles x 16 K splits = 128 CTAs.
# R M 193-256 uses 4 weight tiles x 4 token tiles x 8 K splits = 128 CTAs.
# The spinning router grids check that all CTAs fit before their first launch.
# B-ls P8/P16/P32, Q8/O8 and Q32/O32 retain their parent's natural token tiles and crossover.
# B-ls admissions retain the lossless weight checks and fall back when storage or
# decoder checks fail. U1's WB escape density cap 0.5% bounds its serial escape walk.
# Its four shared stages, escape lists and partials must fit sm_90 shared memory.
# Q/U M 65-128 use the same 128-token tail with one register from every pending
# load folded into the slot-release address, ordering release after all those loads.
# Vector/TMA routes require contiguous aligned operands; other layouts take fallback.
"""Muse projection kernels.

Each load_inline module's CUDA source is written out below as plain text, above the function that compiles it; the
builders read these names when prepare runs.
- B37, one translation unit of namespaced parts: _b37_cuda_fragments() returns each part's text, and _b37_sources()
  joins them under the _B37_HEADERS includes, each in its own namespace with _B37_LOCAL_MACROS guards, then the
  bridge definitions from _B37_BINDINGS; cpp declares those bridges. _b37_native_views() compiles it.
- B176, qkv_gate's Stream-K module: _B176_CPP and _B176_CUDA; _b176_streamk_ext() compiles them.
- The pooler and qkv_gate packed transients, _P128_PACKED_TRANSIENT_CPP with _P128_PACKED_TRANSIENT_CUDA and
  _Q128_PACKED_TRANSIENT_CPP with _Q128_PACKED_TRANSIENT_CUDA, and the LM m 128 tails, _LM_CPP % route with
  _LM_SRC[route] for each route in _LM_ROUTES: _p128_packed_transient_ext(), _q128_packed_transient_ext() and
  _lm_ext(route) compile them, one module each.
- Most texts derived from one source share one literal per lineage, with '#if <MACRO> == k' arms on whole lines. Plain
  lines go to every member of a lineage, and an arm's lines to the members it names; the comment above each lineage
  literal numbers its members. A B37 part selects its arm with '#define <MACRO> k' before the literal and '#undef
  <MACRO>' after it; P128, Q128, LM qkv_gate and LM unpooler pass -DC128_ARM=k among their flags. The lineages and
  their macros: _C128_CUDA, C128_ARM (B37's compressed128, P128, Q128, LM qkv_gate, LM unpooler);
  _READER_LINEAGE_CUDA, READER (reader, lk, a167, lq, lo8, lp8); _BASE_LINEAGE_CUDA, BASE (base, rank_add,
  partial256); _ROUTER_LINEAGE_CUDA, ROUTER (d362r, d332r, folded, a169); _C54_LINEAGE_CUDA, C54 (c54aux, d38).
- X10's OVCAP-1024 leaves compile in B37: the reader, lp8, a167 and lk part texts each hold a written-out
  <host>_ovcap1024 right after its 896-B host: that host with the 1024-B overflow in its checks and launch template
  arguments. _B37_BINDINGS ends with their four rows, and _x10_native() returns those four functions under the x10_
  names its callers use.
CuTe DSL (no load_inline): prepare layers compile the jit entry points _c275_ou256_launch, _c317_u256_launch and
_c338_ou_width16_launch with cute.compile; they launch _c275_ou256_kernel, _c317_u256_kernel and
_c338_ou_width16_kernel.
"""

import os

from typing import TypedDict

import torch

import torch.nn.functional as F

class Weights(TypedDict):
  qkv_gate: torch.Tensor
  o: torch.Tensor
  pooler: torch.Tensor
  unpooler: torch.Tensor
  router: torch.Tensor

class Config(TypedDict):
  m: int
  n: int
  k: int
  layer: str

class Inputs(TypedDict):
  x: torch.Tensor
  config: Config

def pack_rows(w, rw):
  n, k = w.shape
  return w.reshape(n // rw, rw, k // 64, 64).permute(0, 2, 1, 3).contiguous()

def pack_rows_sm(w, rw, bc):
  n, k = w.shape
  return w.reshape(n // rw, rw, k // (64 * bc), bc, 64).permute(2, 0, 3, 1, 4).contiguous()

WINDOW = 15

NIB_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)

def choose_ebase(w):
  e = ((w.contiguous().view(torch.int16).to(torch.int32) >> 7) & 0xFF).flatten()
  h = torch.bincount(e, minlength=256).to(torch.int64)
  cs = torch.cat([torch.zeros(1, dtype=torch.int64, device=w.device), h.cumsum(0)])
  cover = cs[WINDOW:WINDOW + 242] - cs[:242]
  return int(torch.argmax(cover).item())

def encode_sk(w, bnb, max_escapes=256):
  n, k = w.shape
  assert n % (16 * bnb) == 0 and k % 32 == 0
  ebase = choose_ebase(w)
  if ebase < 1 or bool(((w.contiguous().view(torch.int16).to(torch.int32) >> 7) & 0xFF).eq(0xFF).any()):
    return None
  dev = w.device
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  nb, kj = n // 16, k // 32
  rb = torch.arange(nb, device=dev).view(nb, 1, 1, 1, 1)
  j = torch.arange(kj, device=dev).view(1, kj, 1, 1, 1)
  lane = torch.arange(32, device=dev).view(1, 1, 32, 1, 1)
  h = torch.arange(2, device=dev).view(1, 1, 1, 2, 1)
  pp = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
  g, t = lane // 4, lane % 4
  reg, sub = pp // 2, pp % 2
  row = 16 * rb + g + 8 * (reg % 2)
  col = 32 * j + 8 * t + 4 * h + 2 * (reg // 2) + sub
  vals = u[row, col]
  sign, e, mant = (vals >> 15) & 1, (vals >> 7) & 0xFF, vals & 0x7F
  code = e - (ebase - 1)
  esc = (code < 1) | (code > WINDOW)
  code = torch.where(esc, torch.zeros_like(code), code)
  sm = ((sign << 7) | mant).to(torch.uint8).contiguous()
  word = sum(code[..., NIB_ORDER[jj]] << (4 * jj) for jj in range(8))
  ex = word.to(torch.int32).contiguous()
  ncta = nb // bnb
  escc = esc.view(ncta, -1)
  counts = escc.sum(1)
  emax = int(counts.max().item()) if escc.numel() else 0
  Ec = max(4, (emax + 3) // 4 * 4)
  if Ec > max_escapes:
    return None
  pos = torch.arange(escc.shape[1], device=dev).expand(ncta, -1)
  valc = vals.view(ncta, -1)
  order = torch.argsort((~escc).to(torch.int8), dim=1, stable=True)[:, :max(emax, 1)]
  pe, ve = torch.gather(pos, 1, order), torch.gather(valc, 1, order)
  take = torch.arange(order.shape[1], device=dev).expand(ncta, -1) < counts[:, None]
  escs = torch.full((ncta, Ec, 2), -1, dtype=torch.int32, device=dev)
  escs[:, :order.shape[1], 0] = torch.where(take, pe, torch.full_like(pe, -1)).to(torch.int32)
  escs[:, :order.shape[1], 1] = torch.where(take, ve, torch.zeros_like(ve)).to(torch.int32)
  enc = {"sm": sm.view(-1), "ex": ex.view(-1), "esc": escs.view(-1), "Ec": Ec, "ebase": ebase, "bnb": bnb,
     "n": n, "k": k}
  if not torch.equal(decode_sk(enc), w.contiguous().view(torch.int16)):
    return None
  if k > 65536 or not bool(((vals.reshape(ncta, -1)[escc] >> 7) & 0xFF).ne(0xFF).all()):
    return None
  rowc = row.expand_as(vals).reshape(ncta, -1) - 16 * bnb * torch.arange(ncta, device=dev)[:, None]
  colc = col.expand_as(vals).reshape(ncta, -1)
  wq = (((vals >> 15) & 1) << 15) | ((ebase - 1) << 7) | mant
  pair = ((vals.to(torch.int64) << 16) | wq).reshape(ncta, -1)
  re_, ce_, pe_ = torch.gather(rowc, 1, order), torch.gather(colc, 1, order), torch.gather(pair, 1, order)
  corr = torch.full((ncta, Ec, 2), -1, dtype=torch.int32, device=dev)
  corr[:, :order.shape[1], 0] = torch.where(take, (re_ << 16) | ce_, torch.full_like(re_, -1)).to(torch.int32)
  corr[:, :order.shape[1], 1] = torch.where(take, pe_, torch.zeros_like(pe_)).to(torch.int32)
  c = corr.view(ncta, Ec, 2).to(torch.int64)
  used = c[..., 0] >= 0
  if int(used.sum().item()) != int(counts.sum().item()):
    return None
  grow = (c[..., 0] >> 16) + 16 * bnb * torch.arange(ncta, device=dev)[:, None]
  gcol = c[..., 0] & 0xFFFF
  wbits = u[grow[used], gcol[used]].to(torch.int64)
  hi, lo = (c[..., 1][used] >> 16) & 0xFFFF, c[..., 1][used] & 0xFFFF
  if not (torch.equal(hi, wbits) and torch.equal(lo, (wbits & 0x807F) | ((ebase - 1) << 7))):
    return None
  enc["corr"] = corr.view(-1)
  return enc

def decode_sk(enc):
  n, k, bnb, ebase = enc["n"], enc["k"], enc["bnb"], enc["ebase"]
  dev = enc["sm"].device
  nb, kj = n // 16, k // 32
  sm = enc["sm"].view(nb, kj, 32, 2, 8).to(torch.int32)
  word = enc["ex"].view(nb, kj, 32, 2).to(torch.int64) & 0xFFFFFFFF
  nib = torch.stack([(word >> (4 * jj)) & 0xF for jj in range(8)], dim=-1)
  code = torch.empty_like(nib)
  code[..., list(NIB_ORDER)] = nib
  bits = ((sm & 0x80) << 8) | ((code.to(torch.int32) + ebase - 1) << 7) | (sm & 0x7F)
  ncta = nb // bnb
  flat = bits.view(ncta, -1)
  escs = enc["esc"].view(ncta, -1, 2)
  valid = escs[..., 0] >= 0
  ci = torch.arange(ncta, device=dev)[:, None].expand_as(valid)
  flat[ci[valid], escs[..., 0][valid].long()] = escs[..., 1][valid]
  bits = flat.view(nb, kj, 32, 2, 8)
  rb = torch.arange(nb, device=dev).view(nb, 1, 1, 1, 1)
  j = torch.arange(kj, device=dev).view(1, kj, 1, 1, 1)
  lane = torch.arange(32, device=dev).view(1, 1, 32, 1, 1)
  h = torch.arange(2, device=dev).view(1, 1, 1, 2, 1)
  pp = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
  g, t = lane // 4, lane % 4
  reg, sub = pp // 2, pp % 2
  row = (16 * rb + g + 8 * (reg % 2)).expand_as(bits)
  col = (32 * j + 8 * t + 4 * h + 2 * (reg // 2) + sub).expand_as(bits)
  out = torch.zeros(n, k, dtype=torch.int32, device=dev)
  out[row.reshape(-1), col.reshape(-1)] = bits.reshape(-1)
  return out.to(torch.int16)

NTOKS = (16, 32, 64, 128, 256)

def _ntok_used(nt, lo, hi):
  return lo <= nt and (nt == 16 or hi > nt // 2)

WG4_CFG = {"pooler": [((1, 48), 32, 4, 4)], "qkv_gate": [((2, 32), 18, 4, 8)],
     "unpooler": [((9, 128), 64, 4, 2), ((224, 256), 64, 8, 1)],
     "o": [((1, 128), 64, 4, 2), ((224, 256), 64, 8, 1)]}

WG5_CFG = {"pooler": ((49, 256), 64, 8, 1, 2), "qkv_gate": ((33, 256), 64, 8, 1, 3)}

SKC_CFG = {"pooler": ((1, 16), 2, 2), "unpooler": ((9, 16), 4, 4)}

HL_SEL = (0, 4, 8, 12, 16, 20, 24, 28)

HL_SIGN = (7, 15, 23, 31, 3, 11, 19, 27)

def encode_hl(w, bnb, max_escapes=256, lut=None):
  n, k = w.shape
  assert n % (16 * bnb) == 0 and k % 32 == 0
  dev = w.device
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  if k > 65536 or bool(((u >> 7) & 0xFF).eq(0xFF).any()):
    return None
  if lut is None:
    hist = torch.bincount(((u >> 8) & 0x7F).flatten(), minlength=128)
    hist[127] = -1
    lut = torch.argsort(hist, descending=True, stable=True)[:8].to(torch.int32)
  else:
    if 127 in lut:
      return None
    lut = torch.tensor(lut, dtype=torch.int32, device=dev)
  code_of = torch.full((128,), -1, dtype=torch.int32, device=dev)
  code_of[lut.long()] = torch.arange(8, dtype=torch.int32, device=dev)
  nb, kj = n // 16, k // 32
  rb = torch.arange(nb, device=dev).view(nb, 1, 1, 1, 1)
  j = torch.arange(kj, device=dev).view(1, kj, 1, 1, 1)
  lane = torch.arange(32, device=dev).view(1, 1, 32, 1, 1)
  h = torch.arange(2, device=dev).view(1, 1, 1, 2, 1)
  pp = torch.arange(8, device=dev).view(1, 1, 1, 1, 8)
  g, t = lane // 4, lane % 4
  reg, sub = pp // 2, pp % 2
  row = 16 * rb + g + 8 * (reg % 2)
  col = 32 * j + 8 * t + 4 * h + 2 * (reg // 2) + sub
  vals = u[row, col]
  sign, ehi, low = (vals >> 15) & 1, (vals >> 8) & 0x7F, vals & 0xFF
  c = code_of[ehi.long()]
  esc = c < 0
  c = torch.where(esc, torch.zeros_like(c), c)
  sm = low.to(torch.uint8).contiguous()
  word = sum((c[..., jj].to(torch.int64) << HL_SEL[jj]) | (sign[..., jj].to(torch.int64) << HL_SIGN[jj]) for jj in range(8))
  ex = word.to(torch.int32).contiguous()
  wq = (sign << 15) | (lut[0] << 8) | low
  wd = ex.to(torch.int64) & 0xFFFFFFFF
  cd = torch.stack([(wd >> HL_SEL[jj]) & 7 for jj in range(8)], dim=-1)
  sd = torch.stack([(wd >> HL_SIGN[jj]) & 1 for jj in range(8)], dim=-1)
  dec = (sd << 15) | (lut.to(torch.int64)[cd] << 8) | sm.to(torch.int64)
  if not torch.equal(dec, torch.where(esc, wq, vals).to(torch.int64)):
    return None
  ncta = nb // bnb
  escc = esc.view(ncta, -1)
  counts = escc.sum(1)
  emax = int(counts.max().item()) if escc.numel() else 0
  Ec = max(4, (emax + 3) // 4 * 4)
  if Ec > max_escapes:
    return None
  order = torch.argsort((~escc).to(torch.int8), dim=1, stable=True)[:, :max(emax, 1)]
  take = torch.arange(order.shape[1], device=dev).expand(ncta, -1) < counts[:, None]
  rowc = row.expand_as(vals).reshape(ncta, -1) - 16 * bnb * torch.arange(ncta, device=dev)[:, None]
  colc = col.expand_as(vals).reshape(ncta, -1)
  pair = ((vals.to(torch.int64) << 16) | wq).reshape(ncta, -1)
  re_, ce_, pe_ = torch.gather(rowc, 1, order), torch.gather(colc, 1, order), torch.gather(pair, 1, order)
  corr = torch.full((ncta, Ec, 2), -1, dtype=torch.int32, device=dev)
  corr[:, :order.shape[1], 0] = torch.where(take, (re_ << 16) | ce_, torch.full_like(re_, -1)).to(torch.int32)
  corr[:, :order.shape[1], 1] = torch.where(take, pe_, torch.zeros_like(pe_)).to(torch.int32)
  cc = corr.to(torch.int64)
  used = cc[..., 0] >= 0
  if int(used.sum().item()) != int(counts.sum().item()):
    return None
  grow = (cc[..., 0] >> 16) + 16 * bnb * torch.arange(ncta, device=dev)[:, None]
  wbits = u[grow[used], (cc[..., 0] & 0xFFFF)[used]].to(torch.int64)
  hi, lo = (cc[..., 1][used] >> 16) & 0xFFFF, cc[..., 1][used] & 0xFFFF
  if not (torch.equal(hi, wbits) and torch.equal(lo, (wbits & 0x80FF) | (int(lut[0]) << 8))):
    return None
  lb = [int(v) for v in lut.tolist()]
  return {"sm": sm.view(-1), "ex": ex.view(-1), "corr": corr.view(-1), "Ec": Ec, "n": n, "k": k, "lut": lb,
      "luta": lb[0] | lb[1] << 8 | lb[2] << 16 | lb[3] << 24, "lutb": lb[4] | lb[5] << 8 | lb[6] << 16 | lb[7] << 24,
      "lutp": hl_pack(lb)}

def hl_table(w):
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  hist = torch.bincount(((u >> 8) & 0x7F).flatten(), minlength=128)
  hist[127] = -1
  return [int(v) for v in torch.argsort(hist, descending=True, stable=True)[:8].tolist()]

def hl_pack(lut):
  a = lut[0] | lut[1] << 8 | lut[2] << 16 | lut[3] << 24
  b = lut[4] | lut[5] << 8 | lut[6] << 16 | lut[7] << 24
  return a | b << 32

def hl_expected(w, lut):
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  intab = torch.zeros(128, dtype=torch.bool, device=w.device)
  intab[torch.tensor(lut, device=w.device)] = True
  return torch.where(intab[((u >> 8) & 0x7F).long()], u, (u & 0x80FF) | (lut[0] << 8))

def encode_rows_hl(w, R, lut, max_escapes=256):
  n, k = w.shape
  assert n % R == 0 and k % 32 == 0 and 4 * R <= 32
  dev = w.device
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  if k > 65536 or bool(((u >> 7) & 0xFF).eq(0xFF).any()) or 127 in lut:
    return None
  lt = torch.tensor(lut, dtype=torch.int32, device=dev)
  code_of = torch.full((128,), -1, dtype=torch.int32, device=dev)
  code_of[lt.long()] = torch.arange(8, dtype=torch.int32, device=dev)
  g_, kj = n // R, k // 32
  b = torch.arange(g_, device=dev).view(g_, 1, 1, 1)
  j = torch.arange(kj, device=dev).view(1, kj, 1, 1)
  lane = torch.arange(4 * R, device=dev).view(1, 1, 4 * R, 1)
  i = torch.arange(8, device=dev).view(1, 1, 1, 8)
  row = R * b + lane // 4
  col = 32 * j + 8 * (lane % 4) + i
  vals = u[row, col]
  sign, ehi, low = (vals >> 15) & 1, (vals >> 8) & 0x7F, vals & 0xFF
  c = code_of[ehi.long()]
  esc = c < 0
  c = torch.where(esc, torch.zeros_like(c), c)
  sm = low.to(torch.uint8).contiguous()
  word = sum((c[..., jj].to(torch.int64) << HL_SEL[jj]) | (sign[..., jj].to(torch.int64) << HL_SIGN[jj]) for jj in range(8))
  ex = word.to(torch.int32).contiguous()
  wq = (sign << 15) | (lut[0] << 8) | low
  wd = ex.to(torch.int64) & 0xFFFFFFFF
  cd = torch.stack([(wd >> HL_SEL[jj]) & 7 for jj in range(8)], dim=-1)
  sd = torch.stack([(wd >> HL_SIGN[jj]) & 1 for jj in range(8)], dim=-1)
  dec = (sd << 15) | (lt.to(torch.int64)[cd] << 8) | sm.to(torch.int64)
  if not torch.equal(dec, torch.where(esc, wq, vals).to(torch.int64)):
    return None
  escc = esc.view(g_, -1)
  counts = escc.sum(1)
  emax = int(counts.max().item()) if escc.numel() else 0
  Ec = max(4, (emax + 3) // 4 * 4)
  if Ec > max_escapes:
    return None
  order = torch.argsort((~escc).to(torch.int8), dim=1, stable=True)[:, :max(emax, 1)]
  take = torch.arange(order.shape[1], device=dev).expand(g_, -1) < counts[:, None]
  rowc = (row.expand_as(vals) - R * b).reshape(g_, -1)
  colc = col.expand_as(vals).reshape(g_, -1)
  pair = ((vals.to(torch.int64) << 16) | wq).reshape(g_, -1)
  re_, ce_, pe_ = torch.gather(rowc, 1, order), torch.gather(colc, 1, order), torch.gather(pair, 1, order)
  corr = torch.full((g_, Ec, 2), -1, dtype=torch.int32, device=dev)
  corr[:, :order.shape[1], 0] = torch.where(take, (re_ << 16) | ce_, torch.full_like(re_, -1)).to(torch.int32)
  corr[:, :order.shape[1], 1] = torch.where(take, pe_, torch.zeros_like(pe_)).to(torch.int32)
  cc = corr.to(torch.int64)
  used = cc[..., 0] >= 0
  if int(used.sum().item()) != int(counts.sum().item()):
    return None
  grow = (cc[..., 0] >> 16) + R * torch.arange(g_, device=dev)[:, None]
  wbits = u[grow[used], (cc[..., 0] & 0xFFFF)[used]].to(torch.int64)
  hi, lo = (cc[..., 1][used] >> 16) & 0xFFFF, cc[..., 1][used] & 0xFFFF
  if not (torch.equal(hi, wbits) and torch.equal(lo, (wbits & 0x80FF) | (lut[0] << 8))):
    return None
  return {"sm": sm.view(-1), "ex": ex.view(-1), "corr": corr.view(-1), "Ec": Ec, "lut": list(lut), "lutp": hl_pack(lut)}

def relayout_hl(enc, bnb, wn, ss=1, nw=16):
  n, k = enc["n"], enc["k"]
  nb, kj = n // 16, k // 32
  rpw, wkn = bnb // wn, nw // wn
  T = kj // wkn
  dev = enc["sm"].device
  u = torch.cat([enc["sm"].view(nb, kj, 512), enc["ex"].view(torch.uint8).view(nb, kj, 256)], dim=2)
  ncta = nb // bnb
  s = torch.arange(T // ss, device=dev).view(T // ss, 1, 1, 1, 1)
  b = torch.arange(ncta, device=dev).view(1, ncta, 1, 1, 1)
  sub = torch.arange(ss, device=dev).view(1, 1, ss, 1, 1)
  w = torch.arange(nw, device=dev).view(1, 1, 1, nw, 1)
  r = torch.arange(rpw, device=dev).view(1, 1, 1, 1, rpw)
  return u[b * bnb + (w % wn) * rpw + r, (w // wn) * T + s * ss + sub].contiguous().view(-1)

def encode_wgc(w, lut=None, tr=128):
  n, k = w.shape
  nh = tr // 64
  assert tr in (64, 128) and n % tr == 0 and k % 64 == 0
  dev = w.device
  lut = hl_table(w) if lut is None else lut
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  if bool(((u >> 7) & 0xFF).eq(0xFF).any()) or 127 in lut:
    return None
  lt = torch.tensor(lut, dtype=torch.int32, device=dev)
  code_of = torch.full((128,), -1, dtype=torch.int32, device=dev)
  code_of[lt.long()] = torch.arange(8, dtype=torch.int32, device=dev)
  nt, nc = n // tr, k // 64
  sh = (nt, nc, nh, 4, 32, 4, 8)

  def ax(i, size):
    v = [1] * 7
    v[i] = size
    return torch.arange(size, device=dev).view(v)
  T, C, H, W4, L, S, J = (ax(i, s) for i, s in enumerate(sh))
  g, t = L // 4, L % 4
  reg, sub = J // 2, J % 2
  row = tr * T + 64 * H + 16 * W4 + g + 8 * (reg % 2)
  col = 64 * C + 16 * S + 2 * t + 8 * (reg // 2) + sub
  vals = u[row.expand(sh), col.expand(sh)]
  sign, ehi, low = (vals >> 15) & 1, (vals >> 8) & 0x7F, vals & 0xFF
  c = code_of[ehi.long()]
  esc = c < 0
  c = torch.where(esc, torch.zeros_like(c), c)
  word = sum((c[..., jj].to(torch.int64) << HL_SEL[jj]) | (sign[..., jj].to(torch.int64) << HL_SIGN[jj])
       for jj in range(8)).to(torch.int32)
  low8 = low.to(torch.uint8).view(nt, nc, nh, 4, 32, 2, 16)
  l0 = low8[..., 0, :]
  l1 = low8[..., 1, :]
  wb = word.contiguous().view(torch.uint8).view(nt, nc, nh, 4, 32, 16)
  blk = torch.stack([l0, l1, wb], dim=4).contiguous()
  wc = blk.view(-1)
  assert wc.numel() == nt * nc * tr * 96
  lb = lut
  return {"wc": wc, "lut": lb, "tr": tr, "luta": lb[0] | lb[1] << 8 | lb[2] << 16 | lb[3] << 24,
      "lutb": lb[4] | lb[5] << 8 | lb[6] << 16 | lb[7] << 24, "nesc": int(esc.sum().item()), "n": n, "k": k}

def wgc_stream(w, tr, S, bc, es, lut=None):
  n, k = w.shape
  nch = k // 64
  wp = None
  if nch % (S * bc):
    lut = hl_table(w) if lut is None else lut
    npad = S * bc - nch % (S * bc)
    fill = torch.full((n, npad * 64), lut[0] << 8, dtype=torch.int32, device=w.device).to(torch.int16).view(torch.bfloat16)
    w = wp = torch.cat([w, fill], dim=1).contiguous()
    k = w.shape[1]
    nch = k // 64
  enc = encode_wgc(w, lut, tr)
  if enc is None:
    return None
  lut = enc["lut"]
  dev = w.device
  nt, cw = n // tr, tr * 96
  nst = nch // (S * bc)
  wcs = enc["wc"].view(nt, S, nst, bc * cw).permute(2, 0, 1, 3)
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  intab = torch.zeros(128, dtype=torch.bool, device=dev)
  intab[torch.tensor(lut, device=dev)] = True
  esc = ~intab[((u >> 8) & 0x7F).long()]
  rows, cols = esc.nonzero(as_tuple=True)
  ch = cols // 64
  q = ch // (nch // S)
  sidx = (ch % (nch // S)) // bc
  kl = cols - (q * (nch // S) + sidx * bc) * 64
  blk = (sidx * nt + rows // tr) * S + q
  order = torch.argsort(blk * 65536 + kl)
  rows, cols, kl, blk = rows[order], cols[order], kl[order], blk[order]
  counts = torch.bincount(blk, minlength=nst * nt * S)
  emax = int(counts.max().item()) if counts.numel() else 0
  if emax > es:
    return None
  start = torch.cumsum(counts, 0) - counts
  rank = torch.arange(blk.numel(), device=dev) - start[blk]
  wb = u[rows, cols]
  wq = (wb & 0x80FF) | (lut[0] << 8)
  slots = torch.full((nst * nt * S, es, 2), -1, dtype=torch.int32, device=dev)
  slots[blk, rank, 0] = (((rows % tr) << 16) | kl).to(torch.int32)
  slots[blk, rank, 1] = ((wb << 16) | wq).to(torch.int32)
  sb = slots.view(torch.uint8).view(nst, nt, S, es * 8)
  stream = torch.cat([wcs.contiguous(), sb], dim=3).contiguous().view(-1)
  e = {"wc": stream, "lut": lut, "luta": enc["luta"], "lutb": enc["lutb"], "emax": emax, "nesc": enc["nesc"]}
  if wp is not None:
    e["wp"] = wp
  return e

def wgc_check(e, w, tr, S, bc, es, ext):
  n, k = w.shape
  nch = k // 64
  lut = e["lut"]
  if not torch.equal(ext.wgc_decode(e["wc"], n, k, tr, S, bc, es, e["luta"], e["lutb"]).to(torch.int32) & 0xFFFF,
           hl_expected(w, lut)):
    return False
  nst, ncta, cw = nch // (S * bc), n // tr * S, tr * 96
  sl = e["wc"].view(nst, ncta, bc * cw + es * 8)[:, :, bc * cw:].contiguous().view(torch.int32).view(nst, ncta, es, 2)
  a, v = sl[..., 0].to(torch.int64), sl[..., 1].to(torch.int64) & 0xFFFFFFFF
  used = a >= 0
  if bool((used[..., 1:] & ~used[..., :-1]).any()) or not bool(((a[used] & 0xFFFF) < bc * 64).all())             or not bool(((a[used] >> 16) < tr).all()):
    return False
  s_i = torch.arange(nst, device=w.device).view(nst, 1, 1).expand_as(a)
  b_i = torch.arange(ncta, device=w.device).view(1, ncta, 1).expand_as(a)
  rows = (b_i // S) * tr + (a >> 16)
  cols = ((b_i % S) * (nch // S) + s_i * bc) * 64 + (a & 0xFFFF)
  u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  intab = torch.zeros(128, dtype=torch.bool, device=w.device)
  intab[torch.tensor(lut, device=w.device)] = True
  esc = ~intab[((u >> 8) & 0x7F).long()]
  if int(used.sum().item()) != int(esc.sum().item()):
    return False
  r_, c_ = rows[used], cols[used]
  if not bool(esc[r_, c_].all()) or torch.unique(r_ * k + c_).numel() != r_.numel():
    return False
  wb = u[r_, c_].to(torch.int64)
  return torch.equal(v[used] >> 16, wb) and torch.equal(v[used] & 0xFFFF, (wb & 0x80FF) | (lut[0] << 8))

_wgc70_mode = 0xFFFFFFFF

_wgc70_old_sel = (0, 4, 8, 12, 16, 20, 24, 28)

_wgc70_old_sign = (7, 15, 23, 31, 3, 11, 19, 27)

_wgc70_byte_sel = (0, 8, 16, 24, 4, 12, 20, 28)

_wgc70_byte_sign = (7, 15, 23, 31, 11, 19, 27, 3)

def _wgc70_encode_word(word, codes):
  result = 0
  for old, sign, new, new_sign in zip(_wgc70_old_sel, _wgc70_old_sign, _wgc70_byte_sel, _wgc70_byte_sign):
    result = result | (codes[(word >> old) & 7] << new) | (((word >> sign) & 1) << new_sign)
  return result

def _wgc70_repack(packed, bc=4, tr=64, es=16):
  import torch

  lut = list(packed["lut"])
  base = min(lut)
  if sorted(lut) != list(range(base, base + 8)):
    return packed
  payload_bytes = bc * tr * 96
  records = packed["wc"].view(torch.uint8).reshape(-1, payload_bytes + es * 8)
  copied = records.clone()
  payload = copied[:, :payload_bytes].view(-1, bc, tr // 16, 1536)
  words = payload[..., 1024:].contiguous().view(torch.int32)
  codes = torch.tensor([value - base for value in lut], dtype=torch.int64, device=words.device)
  recoded = _wgc70_encode_word(words.to(torch.int64) & 0xFFFFFFFF, codes).to(torch.int32)
  payload[..., 1024:] = recoded.view(torch.uint8)
  result = dict(packed)
  result["wc"] = copied.reshape(-1)
  result["luta"] = base * 0x01010101
  result["lutb"] = _wgc70_mode
  return result

def relayout_q(e1, e2, nb, kj, nw=16):
  T = kj // nw
  dev = e1["sm"].device
  main = torch.cat([e1["sm"].view(nb, kj, 512), e1["ex"].view(torch.uint8).view(nb, kj, 256)], dim=2)
  extra = torch.cat([e2["sm"].view(nb, kj, 64), e2["ex"].view(torch.uint8).view(nb, kj, 32)], dim=2)
  u = torch.cat([main, extra], dim=2)
  t = torch.arange(T, device=dev).view(T, 1, 1)
  b = torch.arange(nb, device=dev).view(1, nb, 1)
  w = torch.arange(nw, device=dev).view(1, 1, nw)
  return u[b, w * T + t].contiguous().view(-1)

SKR_CFG = {"unpooler": ((1, 8), 1024, 8)}

SKQ_CFG = {"qkv_gate": ((1, 8), 5)}

SKB_CFG = {"pooler": [((1, 8), 2, 1)]}

SKB_RING = (4, 6, 1)

WGC_CFG = {"o": ((2, 16), 1, 4, 64, 16), "unpooler": ((9, 32), 1, 4, 64, 16), "pooler": ((9, 32), 2, 4, 64, 16), "qkv_gate": ((9, 32), 3, 4, 64, 16)}

RR_CFG = ((16, (16, 32, 1)), (32, (32, 32, 1)), (64, (64, 32, 1)), (128, (64, 16, 1)), (192, (128, 16, 2)),
     (256, (64, 8, 2)))

def _wgc_reader_ext():
  return _b37_native_views()['reader']

def _folded_ext():
  return _b37_native_views()['folded']

def _ext():
  return _b37_native_views()['base']

THIN_CFG = {"router": (4, 2, 8, 16), "unpooler": (1, 8, 2, 16), "qkv_gate": (1, 18, 1, 8)}

def pack_qkv_raw128(packed):
  words = packed.view(torch.int16).view(-1, 64, 8, 8)
  rows = torch.arange(64, device=packed.device)[:, None]
  order = torch.arange(8, device=packed.device)[None, :] ^ (rows & 7)
  return words[:, rows, order, :].contiguous().view(torch.bfloat16).reshape(-1)

def pack_router_bulk(hi, lo, bc):
  n, k = hi.shape
  planes = [plane.reshape(n // 64, 64, k // (64 * bc), bc, 64).permute(0, 2, 3, 1, 4)
       for plane in (hi, lo)]
  paired = torch.stack(planes, dim=2).contiguous()
  for plane, original in enumerate((hi, lo)):
    recovered = paired[:, :, plane].permute(0, 3, 1, 2, 4).contiguous().reshape(n, k)
    if not torch.equal(recovered.view(torch.int16), original.view(torch.int16)):
      raise RuntimeError("Router plane packing did not preserve BF16 bits")
  raw = pack_qkv_raw128(paired.reshape(-1))
  if not torch.equal(pack_qkv_raw128(raw).view(torch.int16), paired.reshape(-1).view(torch.int16)):
    raise RuntimeError("Router raw-copy swizzle did not preserve BF16 bits")
  return raw

def pack_router_folded(hi, lo, ext):
  n, k = hi.shape
  if n <= 0 or n % 32 or 128 % (n // 32):
    return None
  splits = 128 // (n // 32)
  if k <= 0 or k % (128 * splits):
    return None
  planes = [plane.reshape(n // 32, 32, k // 64, 64).permute(0, 2, 1, 3)
       for plane in (hi, lo)]
  packed = torch.cat(planes, dim=2).contiguous().reshape(-1)
  recovered = ext.router_folded_audit(packed).reshape(n // 32, k // 64, 64, 64)
  for plane, original in enumerate((hi, lo)):
    decoded = recovered[:, :, plane * 32:(plane + 1) * 32].permute(0, 2, 1, 3).contiguous().reshape(n, k)
    if not torch.equal(decoded.view(torch.int16), original.view(torch.int16)):
      return None
  return packed

def _wg5_partial256_ext():
  return _b37_native_views()['partial256']

def prepare(weights):
  weights = {
    name: (w.clone(memory_format=torch.contiguous_format)
       if w.data_ptr() % 16 != 0 or w.storage_offset() * w.element_size() % 16 != 0
       else w)
    for name, w in weights.items()
  }
  ext = _ext()
  state = {"ext": ext, "folded_ext": _folded_ext(), "wgc_ext": _wgc_reader_ext(), "w": {}}
  state["wg5_partial256_ext"] = _wg5_partial256_ext()
  for name, w in weights.items():
    state["w"][name] = w.contiguous()
  router = state["w"]["router"]
  hi = router.to(torch.bfloat16)
  lo = (router - hi.float()).to(torch.bfloat16)
  state["router_folded"] = pack_router_folded(hi, lo, state["folded_ext"])
  state["folded_cnt"] = torch.zeros(4, dtype=torch.int32, device=hi.device)
  state["router_hi_t"] = hi.t().contiguous()
  state["router_lo_t"] = lo.t().contiguous()
  rn, rk = router.shape
  state["router_rr"] = (torch.cat([pack_rows(hi, 64).view(-1), pack_rows(lo, 64).view(-1)])
             if rn > 0 and rk > 0 and rn % 64 == 0 and rk % 64 == 0 else None)
  state["router_bulk"] = {bc: pack_router_bulk(hi, lo, bc) for bc in (1, 2)
              if rn > 0 and rk > 0 and rn % 64 == 0 and rk % (64 * bc) == 0}
  state["rr_cnt"] = torch.zeros(4, dtype=torch.int32, device="cuda")
  state["router_swapped"] = (torch.cat([pack_rows(hi, 16).view(-1), pack_rows(lo, 16).view(-1)])
               if rn > 0 and rk > 0 and rn % 16 == 0 and rk % 64 == 0 else None)
  state["swapped_cnt"] = torch.zeros(4, dtype=torch.int32, device="cuda")
  state["wg4"] = {
    (name, cfg[1], cfg[3]): (pack_rows_sm(weights[name], cfg[1], cfg[3]).view(-1)
      if weights[name].shape[0] > 0 and weights[name].shape[1] > 0
      and weights[name].shape[0] % cfg[1] == 0
      and weights[name].shape[1] % (64 * cfg[3]) == 0 else None)
    for name, cfgs in WG4_CFG.items() for cfg in cfgs}
  state["wg5"] = {
    name: (pack_rows(weights[name], cfg[1]).view(-1)
      if weights[name].shape[0] > 0 and weights[name].shape[1] > 0
      and weights[name].shape[0] % cfg[1] == 0 and weights[name].shape[1] % 64 == 0 else None)
    for name, cfg in WG5_CFG.items()}
  state["wg5_raw128"] = None
  if state["wg5"]["qkv_gate"] is not None:
    state["wg5_raw128"] = pack_qkv_raw128(state["wg5"]["qkv_gate"])
    if not torch.equal(pack_qkv_raw128(state["wg5_raw128"]).view(torch.int16),
             state["wg5"]["qkv_gate"].view(torch.int16)):
      raise RuntimeError("QKV raw-copy packing did not preserve BF16 bits")
  ws5 = 1
  for name, (_, rw, _, _, sp) in WG5_CFG.items():
    if state["wg5"][name] is not None:
      ws5 = max(ws5, weights[name].shape[0] // rw * sp * 32 * 128 * 4)
  for name, (mr, sp, _, tr, _) in WGC_CFG.items():
    n, k = weights[name].shape
    if n > 0 and k > 0 and n % tr == 0 and k % 64 == 0:
      ntok = max(nt for nt in NTOKS if _ntok_used(nt, *mr))
      if name == "o" and 0 < ((k + 255) // 256) * 4 <= 20:
        ntok = max(ntok, 32)
      ws5 = max(ws5, n * sp * (ntok // 8) * 128 * 4 // 64)
  state["wg5_ws"] = torch.zeros(ws5, dtype=torch.float32, device="cuda")
  def native_ok(bits, w, ebase):
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    code = ((u >> 7) & 0xFF) - (ebase - 1)
    esc = (code < 1) | (code > WINDOW)
    return torch.equal(bits.to(torch.int32) & 0xFFFF, torch.where(esc, (u & 0x807F) | ((ebase - 1) << 7), u))
  state["skb"] = {}
  for name, (_, bnb, wn) in [(nm_, c) for nm_, cs in SKB_CFG.items() for c in cs]:
    w = weights[name].contiguous()
    n, k = w.shape
    e = (encode_hl(w, bnb) if n > 0 and k > 0 and n % (16 * bnb) == 0
      and k % (32 * (16 // wn) * SKB_RING[0]) == 0 else None)
    ok = False
    if e is not None:
      ws = relayout_hl(e, bnb, wn, SKB_RING[2])
      u = w.view(torch.int16).to(torch.int32) & 0xFFFF
      intab = torch.zeros(128, dtype=torch.bool, device=w.device)
      intab[torch.tensor(e["lut"], device=w.device)] = True
      want = torch.where(intab[((u >> 8) & 0x7F).long()], u, (u & 0x80FF) | (e["lut"][0] << 8))
      ok = torch.equal(ext.skb_decode(ws, n, k, bnb, wn, e["luta"], e["lutb"]).to(torch.int32) & 0xFFFF, want)
    state["skb"][(name, bnb, wn)] = (e, ws) if ok else None
  state["skc"] = {}
  for name, cfg in SKC_CFG.items():
    w = weights[name].contiguous()
    n, k = w.shape
    e = encode_sk(w, cfg[1]) if n > 0 and k > 0 and n % (16 * cfg[1]) == 0 and k % 32 == 0 else None
    ok = e is not None and native_ok(ext.skc_decode(e["sm"], e["ex"], w.shape[0], w.shape[1], e["ebase"]), w, e["ebase"])
    state["skc"][name] = e if ok else None
  state["wgc"] = {}
  for name, (_, sp, bc, tr, es) in WGC_CFG.items():
    w = weights[name].contiguous()
    n, k = w.shape
    e = wgc_stream(w, tr, sp, bc, es) if n > 0 and k > 0 and n % tr == 0 and k % 64 == 0 else None
    wp = e.pop("wp", w) if e is not None else w
    state["wgc"][name] = e if e is not None and wgc_check(e, wp, tr, sp, bc, es, state["wgc_ext"]) else None
    if name == "qkv_gate" and state["wgc"][name] is not None:
      state["wgc"][name] = _wgc70_repack(state["wgc"][name], bc, tr, es)
  state["skr"] = {}
  for name, (_, rows, _) in SKR_CFG.items():
    w = weights[name][:rows].contiguous()
    ok = rows > 0 and w.shape[0] == rows and rows % 8 == 0 and w.shape[1] == 4096
    e = encode_rows_hl(w, 8, hl_table(w)) if ok else None
    ok = e is not None and torch.equal(
      ext.skr_decode_rows(e["sm"], e["ex"], rows, w.shape[1], e["lutp"], 8).to(torch.int32) & 0xFFFF, hl_expected(w, e["lut"]))
    state["skr"][name] = e if ok else None
  state["skq"] = {}
  for name in SKQ_CFG:
    w = weights[name].contiguous()
    n, k = w.shape
    nm = 16 * (n // 18)
    lut = hl_table(w) if n > 0 and k > 0 else None
    e1 = encode_hl(w[:nm].contiguous(), 1, lut=lut) if lut is not None and n % 18 == 0 and k % 512 == 0 else None
    e2 = encode_rows_hl(w[nm:].contiguous(), 2, lut) if e1 is not None else None
    bits = lambda t: t.to(torch.int32) & 0xFFFF
    ok = (e2 is not None
       and torch.equal(bits(ext.skq_decode_main(e1["sm"], e1["ex"], nm, k, e1["lutp"])), hl_expected(w[:nm], lut))
       and torch.equal(bits(ext.skq_decode_rows(e2["sm"], e2["ex"], n - nm, k, e1["lutp"], 2)), hl_expected(w[nm:], lut)))
    state["skq"][name] = (e1, e2) if ok else None
    state.setdefault("skbq", {})[name] = None
    if ok and k % (32 * 16 * 8) == 0:
      ws = relayout_q(e1, e2, nm // 16, k // 32)
      luta, lutb = hl_pack(lut) & 0xFFFFFFFF, hl_pack(lut) >> 32
      if torch.equal(ext.skbq_decode(ws, n, k, luta, lutb).to(torch.int32) & 0xFFFF, hl_expected(w, lut)):
        state["skbq"][name] = (ws, e1, e2, luta, lutb)
  torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  w = state["w"][layer]
  if layer != "router" and (x.ndim != 2 or x.shape[0] < 1 or n <= 0 or n > w.shape[0]
               or x.shape[1] <= 0 or x.shape[1] != w.shape[1]):
    return F.linear(x, w[:n])
  m = x.shape[0]
  if not x.is_contiguous() or x.storage_offset() % 8 != 0:
    if layer == "router":
      acc = torch.mm(x, state["router_hi_t"][:, :n], out_dtype=torch.float32)
      acc += torch.mm(x, state["router_lo_t"][:, :n], out_dtype=torch.float32)
      return acc
    return F.linear(x, state["w"][layer][:n])
  ext = state["ext"]
  router_native = (layer == "router" and m >= 1 and n > 0 and x.shape[1] > 0
          and n == state["w"]["router"].shape[0]
          and x.shape[1] == state["w"]["router"].shape[1] and x.is_contiguous()
          and x.storage_offset() % 8 == 0)
  thin = THIN_CFG.get(layer)
  if (thin is not None and m <= thin[0] and n % thin[1] == 0
      and (layer == "router" or x.shape[1] % 256 == 0)
      and (layer != "router" or (router_native and n % 2 == 0 and x.shape[1] % 128 == 0
        and state["w"]["router"].storage_offset() % 4 == 0
        and state["w"]["router"].data_ptr() % 16 == 0))):
    _, r, db, nw = thin
    if layer == "router" and m > 2:
      db = 4
    return ext.thin_gemv(state["w"][layer], x, n, r, db, nw)
  packed128 = state["compressed128"].get(layer)
  if packed128 is not None and 65 <= m <= 128 and n == w.shape[0]:
    packed, split = packed128
    return state["compressed128_ext"].wgt6_gemm(
      packed["wc"], x, n, packed["luta"], packed["lutb"], split, 16, 8, 8)
  wc = WGC_CFG.get(layer)
  if wc is not None and wc[0][0] <= m <= wc[0][1] and n == state["w"][layer].shape[0] and state["wgc"][layer] is not None:
    e = state["wgc"][layer]
    _, sp, bc, tr, es = wc
    return state["wgc_ext"].wgc_gemm(e["wc"], x, state["wg5_ws"], n, e["luta"], e["lutb"], sp, bc, tr, es)
  for (lo_m, hi_m), rw, _, bc in WG4_CFG.get(layer, ()):
    if (lo_m <= m <= hi_m and n == state["w"][layer].shape[0]
        and state["wg4"][(layer, rw, bc)] is not None):
      if not (rw == 64 and bc == 2 and m <= 32):  # this entry's m <= 32 is superseded by the B-ls / HL12 leaves
        return ext.wg4_gemm(state["wg4"][(layer, rw, bc)], x, n, rw, 1, 0, bc)
  if (router_native and 5 <= m <= 64 and state["router_folded"] is not None
      and n % 32 == 0 and 128 % (n // 32) == 0):
    splits = 128 // (n // 32)
    if x.shape[1] > 0 and x.shape[1] % (128 * splits) == 0:
      return state["folded_ext"].router_folded(state["router_folded"], x, state["folded_cnt"], n, 2, 4)
  if router_native and m <= RR_CFG[-1][0] and n % 64 == 0:
    ntok, s, bc = next(c for hi_m, c in RR_CFG if m <= hi_m)
    if (x.shape[1] % (64 * s * bc) == 0
        and (n // 64) * ((m + ntok - 1) // ntok) * s == 128):
      if 65 <= m <= 256 and state["router_bulk"].get(bc) is not None:
        return ext.rred_bulk_gemm(state["router_bulk"][bc], x, state["rr_cnt"], n, 2, ntok, s, bc)
  w5 = WG5_CFG.get(layer)
  if (w5 is not None and w5[0][0] <= m <= w5[0][1] and n == state["w"][layer].shape[0]
      and state["wg5"][layer] is not None):
    _, rw, _, bc, sp = w5
    if layer == "pooler" and 65 <= m <= 128 and x.shape[1] % 256 == 0:
      bc = 2
    if (193 <= m <= 256 and rw == 64 and bc == 1
        and ((layer == "qkv_gate" and sp == 3) or (layer == "pooler" and sp == 2))):
      return state["wg5_partial256_ext"].wg5_gemm(state["wg5"][layer], x, state["wg5_ws"], n, rw, sp, bc)
    return ext.wg5_gemm(state["wg5"][layer], x, state["wg5_ws"], n, rw, sp, bc)
  if layer == "router":
    acc = torch.mm(x, state["router_hi_t"][:, :n], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"][:, :n], out_dtype=torch.float32)
    return acc
  return F.linear(x, state["w"][layer][:n])

def _d22_components_ext():
  return _b37_native_views()['d22']

def corr_lanes(corr, ncta, ec, nl=32):
  c = corr.view(ncta, ec, 2)
  valid = c[..., 0] >= 0
  idx = valid.nonzero()
  dev = corr.device
  if idx.shape[0] == 0:
    out = torch.full((ncta, 1, nl, 2), -1, dtype=torch.int32, device=dev)
    out[..., 1] = 0
    return out.view(-1), 1
  ents = c[idx[:, 0], idx[:, 1]]
  lanes = ((ents[:, 0] >> 16) % nl).long()
  key = idx[:, 0] * nl + lanes
  order = torch.argsort(key, stable=True)
  key_s = key[order]
  counts = torch.bincount(key_s, minlength=ncta * nl)
  starts = torch.cumsum(counts, 0) - counts
  rank = torch.arange(key_s.shape[0], device=dev) - starts[key_s]
  r = max(1, int(counts.max().item()))
  out = torch.full((ncta, r, nl, 2), -1, dtype=torch.int32, device=dev)
  out[..., 1] = 0
  out[idx[order, 0], rank, lanes[order]] = ents[order]
  if int((out[..., 0] >= 0).sum().item()) != idx.shape[0]:
    return None, 0
  return out.view(-1), r

def _d22_reorder_valid(original, packed, ncta, ec, rounds, rows, k):
  if (packed is None or rounds < 1 or packed.numel() != ncta * rounds * 32 * 2
      or packed.dtype != torch.int32 or not packed.is_contiguous()):
    return False
  old = original.view(ncta, ec, 2)
  new = packed.view(ncta, rounds, 32, 2)
  old_used, new_used = old[..., 0] >= 0, new[..., 0] >= 0
  unused = new[~new_used]
  if not bool(((unused[:, 0] == -1) & (unused[:, 1] == 0)).all()):
    return False
  old_at, new_at = old_used.nonzero(), new_used.nonzero()
  if old_at.shape[0] != new_at.shape[0]:
    return False
  old_entries, new_entries = old[old_used], new[new_used]
  if new_entries.shape[0] == 0:
    return True
  old_row, new_row = old_entries[:, 0] >> 16, new_entries[:, 0] >> 16
  old_k, new_k = old_entries[:, 0] & 65535, new_entries[:, 0] & 65535
  if not bool(((old_row < rows) & (new_row < rows) & (old_k < k) & (new_k < k)).all()):
    return False
  if not torch.equal(new_row.to(torch.int64) % 32, new_at[:, 2]):
    return False
  old_key = (old_at[:, 0] * rows + old_row.to(torch.int64)) * k + old_k
  new_key = (new_at[:, 0] * rows + new_row.to(torch.int64)) * k + new_k
  old_order, new_order = torch.argsort(old_key), torch.argsort(new_key)
  ordered_old_key = old_key[old_order]
  if bool((ordered_old_key[1:] == ordered_old_key[:-1]).any()):
    return False
  return (torch.equal(ordered_old_key, new_key[new_order])
      and torch.equal(old_entries[old_order], new_entries[new_order]))

def _d22_qkv_corrections(e1, e2, n, k):
  nbm = n // 18
  c2 = e2["corr"].view(nbm, e2["Ec"], 2).clone()
  c2[..., 0] = torch.where(c2[..., 0] >= 0, c2[..., 0] + (16 << 16), c2[..., 0])
  merged = torch.cat([e1["corr"].view(nbm, e1["Ec"], 2), c2], dim=1).contiguous()
  cl, rr = corr_lanes(merged, nbm, e1["Ec"] + e2["Ec"])
  if not _d22_reorder_valid(merged, cl, nbm, e1["Ec"] + e2["Ec"], rr, 18, k):
    return None
  return cl, rr

def _escape_conditioned(w, lut=None, ebase=None):
  assert (lut is None) != (ebase is None)
  norm2 = torch.zeros(w.shape[1], dtype=torch.float64, device=w.device)
  error2 = torch.zeros_like(norm2)
  domain_ok = torch.ones((), dtype=torch.bool, device=w.device)
  if lut is not None:
    present = torch.zeros(128, dtype=torch.bool, device=w.device)
    present[torch.tensor(lut, dtype=torch.long, device=w.device)] = True
  for start in range(0, w.shape[0], 256):
    rows = w[start:start + 256].contiguous()
    bits = rows.view(torch.int16).to(torch.int32) & 0xFFFF
    exponent = (bits >> 7) & 255
    if lut is not None:
      escaped = ~present[((bits >> 8) & 127).long()]
      replacement = (bits & 0x80FF) | (int(lut[0]) << 8)
    else:
      code = exponent - (int(ebase) - 1)
      escaped = (code < 1) | (code > WINDOW)
      replacement = (bits & 0x807F) | ((int(ebase) - 1) << 7)
    replacement_exponent = (replacement >> 7) & 255
    original_ok = ((exponent >= 1) & (exponent <= 247)) | ((bits & 0x7FFF) == 0)
    replacement_ok = (replacement_exponent >= 1) & (replacement_exponent <= 247)
    domain_ok &= (~escaped | (original_ok & replacement_ok)).all()
    original_abs = rows.to(torch.float64).abs()
    replacement_abs = replacement.to(torch.int16).view(torch.bfloat16).to(torch.float64).abs()
    bound = original_abs * (1.0 / 64.0) + (original_abs + replacement_abs) * (2.0 ** -22)
    norm2 += original_abs.square().sum(dim=0)
    error2 += torch.where(escaped, bound.square(), torch.zeros_like(bound)).sum(dim=0)
  return bool(domain_ok & (error2 <= norm2 * (2.0 ** -28)).all())

_D167_OLD_SEL = (0, 4, 8, 12, 16, 20, 24, 28)

_D167_OLD_SIGN = (7, 15, 23, 31, 3, 11, 19, 27)

_D167_BYTE_SEL = (0, 8, 16, 24, 4, 12, 20, 28)

_D167_BYTE_SIGN = (7, 15, 23, 31, 11, 19, 27, 3)

def _d167_encode_word(word, codes):
  result = 0
  for old, sign, new, new_sign in zip(_D167_OLD_SEL, _D167_OLD_SIGN, _D167_BYTE_SEL, _D167_BYTE_SIGN):
    result = result | (codes[(word >> old) & 7] << new) | (((word >> sign) & 1) << new_sign)
  return result

def _d167_repack_skbq(ws, lut):
  lut = list(lut)
  base = min(lut)
  if sorted(lut) != list(range(base, base + 8)):
    return None
  units = ws.view(torch.uint8).view(-1, 864)
  copied = units.clone()
  codes = torch.tensor([value - base for value in lut], dtype=torch.int64, device=ws.device)
  for first, last in ((512, 768), (832, 864)):
    words = units[:, first:last].contiguous().view(torch.int32)
    recoded = _d167_encode_word(words.to(torch.int64) & 0xFFFFFFFF, codes).to(torch.int32)
    copied[:, first:last] = recoded.view(torch.uint8)
  return copied.reshape(-1), base * 0x01010101, 0xFFFFFFFF

_b26_prepare_before_d22 = prepare

_b26_kernel_before_d22 = kernel_fn

def prepare(weights):
  state = _b26_prepare_before_d22(weights)
  ext = _d22_components_ext()
  additions = {"ext": ext, "skq": None, "skbq": None, "skbq_byte_index": None, "o": None, "qkv_safe": {}}
  state["d22_components"] = additions

  w = state["w"]["qkv_gate"]
  n, k = w.shape
  condition_cache = {}

  def qkv_conditioned(family, pair):
    for item in pair:
      key = tuple(item["lut"])
      if key not in condition_cache:
        condition_cache[key] = _escape_conditioned(w, lut=item["lut"])
    safe = all(condition_cache[tuple(item["lut"])] for item in pair)
    additions["qkv_safe"][family] = safe
    return safe

  if n > 0 and n % 18 == 0 and k == 8192:
    pair = state["skq"].get("qkv_gate")
    if pair is not None and qkv_conditioned("skq", pair):
      e1, e2 = pair
      nm = 16 * (n // 18)
      bits = lambda t: t.to(torch.int32) & 65535
      ok = (torch.equal(bits(ext.skq_decode_main(e1["sm"], e1["ex"], nm, k, e1["lutp"])),
               hl_expected(w[:nm], e1["lut"]))
         and torch.equal(bits(ext.skq_decode_rows(e2["sm"], e2["ex"], n - nm, k, e1["lutp"], 2)),
                 hl_expected(w[nm:], e1["lut"])))
      if ok:
        additions["skq"] = _d22_qkv_corrections(e1, e2, n, k)
  if n > 0 and n % 18 == 0 and 0 < k <= 65536 and k % 4096 == 0:
    entry = state.get("skbq", {}).get("qkv_gate")
    if entry is not None and qkv_conditioned("skbq", entry[1:3]):
      ws, e1, e2, luta, lutb = entry
      decoded = ext.skbq_decode(ws, n, k, luta, lutb).to(torch.int32) & 65535
      if torch.equal(decoded, hl_expected(w, e1["lut"])):
        additions["skbq"] = _d22_qkv_corrections(e1, e2, n, k)
        if additions["skbq"] is not None:
          additions["skbq_byte_index"] = _d167_repack_skbq(ws, e1["lut"])

  w = state["w"]["o"]
  n, k = w.shape
  if n > 0 and n % 64 == 0 and 0 < k <= 65536 and k % 512 == 0:
    e = encode_hl(w, 4)
    if e is not None:
      ws = relayout_hl(e, 4, 4, 1)
      decoded = state["ext"].skb_decode(ws, n, k, 4, 4, e["luta"], e["lutb"]).to(torch.int32) & 65535
      if torch.equal(decoded, hl_expected(w, e["lut"])):
        cl, rr = corr_lanes(e["corr"], n // 64, e["Ec"])
        if _d22_reorder_valid(e["corr"], cl, n // 64, e["Ec"], rr, 64, k):
          additions["o"] = (e, ws, cl, rr)
  torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  layer, n = config["layer"], config["n"]
  if layer not in ("qkv_gate", "o") or x.ndim != 2:
    return _b26_kernel_before_d22(data, state)
  m, k = x.shape
  w = state["w"][layer]
  if layer == "qkv_gate" and 1 <= m <= 8 and n == w.shape[0] and k != w.shape[1]:
    return torch.nn.functional.linear(x, w[:n])
  thin = THIN_CFG.get(layer)
  native = (x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.device == w.device
       and x.is_contiguous() and x.storage_offset() % 8 == 0
       and n > 0 and n == w.shape[0] and k == w.shape[1]
       and (thin is None or m > thin[0] or n % thin[1] == 0))
  if not native:
    return _b26_kernel_before_d22(data, state)
  additions = state["d22_components"]
  ext = additions["ext"]
  if layer == "qkv_gate" and 1 <= m <= 8:
    entry = state.get("skbq", {}).get(layer)
    if m <= 4 and entry is not None:
      if n % 18 != 0 or not (0 < k <= 65536 and k % 4096 == 0):
        return torch.nn.functional.linear(x, w[:n])
      corr = additions["skbq"]
      if (0 < k <= 65536 and k % 4096 == 0 and corr is not None
          and additions["qkv_safe"].get("skbq", False)):
        ws, e1, e2, luta, lutb = entry
        cl, rr = corr
        byte_entry = additions["skbq_byte_index"]
        if byte_entry is not None:
          ws, luta, lutb = byte_entry
        return ext.skbq_gemm(ws, e1["corr"], e2["corr"], x, n, e1["Ec"], e2["Ec"], luta, lutb, cl, rr)
      return _b26_kernel_before_d22(data, state)
  if (layer == "o" and m == 1 and n % 64 == 0 and 0 < k <= 1280
      and k % 64 == 0 and x.is_cuda and x.data_ptr() % 16 == 0):
    short_entry = state["wgc"].get("o")
    if short_entry is not None:
      return state["wgc_ext"].wgc_gemm(
        short_entry["wc"], x, state["wg5_ws"], n,
        short_entry["luta"], short_entry["lutb"], 1, 4, 64, 16)
  return _b26_kernel_before_d22(data, state)

def _d38_components_ext():
  return _b37_native_views()['d38']

_b28_prepare_before_d38 = prepare

_b28_kernel_before_d38 = kernel_fn

def prepare(weights):
  state = _b28_prepare_before_d38(weights)
  ext = _d38_components_ext()
  additions = {"ext": ext, "skr": None, "skb": None}
  state["d38_components"] = additions

  w = state["w"]["unpooler"]
  e = state["skr"].get("unpooler")
  if (e is not None and w.dtype == torch.bfloat16
      and w.shape[0] >= 1024 and w.shape[1] == 4096):
    decoded = ext.skr_decode_rows(e["sm"], e["ex"], 1024, 4096, e["lutp"], 8)
    if torch.equal(decoded.to(torch.int32) & 65535, hl_expected(w[:1024], e["lut"])):
      cl, rounds = corr_lanes(e["corr"], 1024 // 8, e["Ec"])
      if (1 <= rounds <= 16 and _d22_reorder_valid(
          e["corr"], cl, 1024 // 8, e["Ec"], rounds, 8, 4096)):
        additions["skr"] = (cl, rounds)

  w = state["w"]["pooler"]
  n, k = w.shape
  entry = state["skb"].get(("pooler", 2, 1))
  if (entry is not None and w.dtype == torch.bfloat16 and n > 0 and n % 32 == 0
      and 0 < k <= 65536 and k % 2048 == 0):
    e, ws = entry
    decoded = ext.skb_decode(ws, n, k, 2, 1, e["luta"], e["lutb"])
    if torch.equal(decoded.to(torch.int32) & 65535, hl_expected(w, e["lut"])):
      cl, rounds = corr_lanes(e["corr"], n // 32, e["Ec"])
      if (1 <= rounds <= 16 and _d22_reorder_valid(
          e["corr"], cl, n // 32, e["Ec"], rounds, 32, k)):
        additions["skb"] = (cl, rounds)
  torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  layer, n = config["layer"], config["n"]
  if layer not in ("unpooler", "pooler") or x.ndim != 2:
    return _b28_kernel_before_d38(data, state)
  m, k = x.shape
  if not 1 <= m <= 8:
    return _b28_kernel_before_d38(data, state)
  w = state["w"][layer]
  selected_rows = ((layer == "unpooler" and n == 1024 and w.shape[0] >= 1024)
          or (layer == "pooler" and n == w.shape[0]))
  if selected_rows and k != w.shape[1]:
    return torch.nn.functional.linear(x, w[:n])
  native = (x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.device == w.device
       and x.is_contiguous() and x.storage_offset() % 8 == 0
       and k == w.shape[1])
  if not native:
    return _b28_kernel_before_d38(data, state)
  additions = state["d38_components"]
  ext = additions["ext"]
  if layer == "unpooler" and n == 1024 and w.shape[0] >= 1024 and k == 4096:
    corr = additions["skr"]
    e = state["skr"].get(layer)
    if corr is not None and e is not None:
      cl, rounds = corr
      return ext.skr_gemm(e["sm"], e["ex"], cl, x, n, rounds, e["lutp"], 8)
  # bf16-366: this skb route is wrong at m 1 (bf16-362), so pooler m 1 falls through to the parent routes
  if (layer == "pooler" and m >= 2 and n > 0 and n == w.shape[0] and n % 32 == 0
      and 0 < k <= 65536 and k % 2048 == 0):
    corr = additions["skb"]
    entry = state["skb"].get((layer, 2, 1))
    if corr is not None and entry is not None:
      e, ws = entry
      cl, rounds = corr
      return ext.skb_gemm(ws, cl, x, n, rounds, e["luta"], e["lutb"], 2, 1)
  return _b28_kernel_before_d38(data, state)

def _wg5_rank_add_ext():
  return _b37_native_views()['rank_add']

_b30_geometry_prepare_before_rank_add = prepare

_b30_geometry_kernel_before_rank_add = kernel_fn

def prepare(weights):
  state = _b30_geometry_prepare_before_rank_add(weights)
  state["wg5_rank_add_ext"] = _wg5_rank_add_ext()
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  layer = config["layer"]
  if layer != "pooler" or x.ndim != 2:
    return _b30_geometry_kernel_before_rank_add(data, state)
  m, k = x.shape
  nt128 = 65 <= m <= 128
  if not (nt128 or (layer == "pooler" and 193 <= m <= 256 and k >= 896)):
    return _b30_geometry_kernel_before_rank_add(data, state)
  n = config["n"]
  w = state["w"][layer]
  packed = state["wg5"].get(layer)
  if (packed is not None and x.is_cuda and w.is_cuda
      and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
      and x.device == w.device and x.is_contiguous() and x.storage_offset() % 8 == 0
      and n > 0 and n == w.shape[0] and n % 64 == 0
      and k > 0 and k == w.shape[1] and k % 64 == 0):
    ext = state["wg5_rank_add_ext"]
    if nt128:
      compressed = state["compressed128"].get(layer)
      if compressed is not None:
        payload, split = compressed
        return state["compressed128_ext"].wgt6_gemm(
          payload["wc"], x, n, payload["luta"], payload["lutb"], split, 16, 8, 8)
      if k % 256 == 0:
        return ext.wg5_gemm(packed, x, state["wg5_ws"], n, 64, 2, 2)
    else:
      return ext.wg5_gemm(packed, x, state["wg5_ws"], n, 64, 2, 1)
  return _b30_geometry_kernel_before_rank_add(data, state)

_B37_HEADERS = (
  '<torch/extension.h>',
  '<ATen/cuda/CUDAContext.h>',
  '<cuda_bf16.h>',
  '<cstdint>',
  '<cuda.h>',
  '<cudaTypedefs.h>',
  '<c10/cuda/CUDAGuard.h>',
  '<vector>',
  '<c10/cuda/CUDAGuard.h>',
  '<vector>',
)

_B37_LOCAL_MACROS = (
  'C',
  'CASE',
  'RR_CASE',
  'SKB2_CASE',
  'SKB_CASE',
  'SKC_CASE',
  'SKQ_CASE',
  'SKR_CASE',
  'T',
  'WG4_CASE',
  'WG5_CASE',
  'WGC_CASE',
  'WGC_STEP',
)

_B37_BINDINGS = (
  (
    'base',
    'thin_gemv',
    'b37_base_thin_gemv',
    'torch::Tensor',
    'torch::Tensor w, torch::Tensor x, int64_t N, int64_t R, int64_t db, int64_t nw',
    'w, x, N, R, db, nw',
  ),
  (
    'base',
    'wg4_gemm',
    'b37_base_wg4_gemm',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, int64_t N, int64_t RW, int64_t planes, int64_t want_st,
                       int64_t bc""",
    'wp, x, N, RW, planes, want_st, bc',
  ),
  (
    'base',
    'rred_bulk_gemm',
    'b37_base_rred_bulk_gemm',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor cnt, int64_t N, int64_t planes, int64_t ntok, int64_t S, int64_t bc""",
    'wp, x, cnt, N, planes, ntok, S, bc',
  ),
  (
    'base',
    'wg5_gemm',
    'b37_base_wg5_gemm',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t RW, int64_t S, int64_t bc""",
    'wp, x, ws, N, RW, S, bc',
  ),
  (
    'base',
    'skc_decode',
    'b37_base_skc_decode',
    'torch::Tensor',
    'torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase',
    'sm, ex, N, K, ebase',
  ),
  (
    'base',
    'skq_decode_main',
    'b37_base_skq_decode_main',
    'torch::Tensor',
    'torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase',
    'sm, ex, N, K, ebase',
  ),
  (
    'base',
    'skq_decode_rows',
    'b37_base_skq_decode_rows',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R""",
    'sm, ex, N, K, ebase, R',
  ),
  (
    'base',
    'skr_decode_rows',
    'b37_base_skr_decode_rows',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R""",
    'sm, ex, N, K, ebase, R',
  ),
  (
    'base',
    'skb_decode',
    'b37_base_skb_decode',
    'torch::Tensor',
    r"""torch::Tensor ws, int64_t N, int64_t K, int64_t BNb, int64_t WN, int64_t luta, int64_t lutb""",
    'ws, N, K, BNb, WN, luta, lutb',
  ),
  (
    'base',
    'skbq_decode',
    'b37_base_skbq_decode',
    'torch::Tensor',
    'torch::Tensor ws, int64_t N, int64_t K, int64_t luta, int64_t lutb',
    'ws, N, K, luta, lutb',
  ),
  (
    'folded',
    'router_folded',
    'b37_folded_router_folded',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor cnt, int64_t N, int64_t BC, int64_t ST""",
    'wp, x, cnt, N, BC, ST',
  ),
  ('folded', 'router_folded_audit', 'b37_folded_router_folded_audit', 'torch::Tensor', 'torch::Tensor wp', 'wp'),
  (
    'reader',
    'wgc_gemm',
    'b37_reader_wgc_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t lutb,
                       int64_t S, int64_t bc, int64_t TR, int64_t es""",
    'wc, x, ws, N, luta, lutb, S, bc, TR, es',
  ),
  (
    'reader',
    'wgc_decode',
    'b37_reader_wgc_decode',
    'torch::Tensor',
    r"""torch::Tensor wc, int64_t N, int64_t K, int64_t TR, int64_t S, int64_t bc, int64_t es,
                          int64_t luta, int64_t lutb""",
    'wc, N, K, TR, S, bc, es, luta, lutb',
  ),
  (
    'partial256',
    'wg5_gemm',
    'b37_partial256_wg5_gemm',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t RW, int64_t S, int64_t bc""",
    'wp, x, ws, N, RW, S, bc',
  ),
  (
    'd22',
    'skq_decode_main',
    'b37_d22_skq_decode_main',
    'torch::Tensor',
    'torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase',
    'sm, ex, N, K, ebase',
  ),
  (
    'd22',
    'skq_decode_rows',
    'b37_d22_skq_decode_rows',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R""",
    'sm, ex, N, K, ebase, R',
  ),
  (
    'd22',
    'skbq_gemm',
    'b37_d22_skbq_gemm',
    'torch::Tensor',
    r"""torch::Tensor ws, torch::Tensor esc, torch::Tensor escx, torch::Tensor x, int64_t N, int64_t Ec,
                        int64_t Ecx, int64_t luta, int64_t lutb, torch::Tensor corr, int64_t R""",
    'ws, esc, escx, x, N, Ec, Ecx, luta, lutb, corr, R',
  ),
  (
    'd22',
    'skbq_decode',
    'b37_d22_skbq_decode',
    'torch::Tensor',
    'torch::Tensor ws, int64_t N, int64_t K, int64_t luta, int64_t lutb',
    'ws, N, K, luta, lutb',
  ),
  (
    'd38',
    'skr_decode_rows',
    'b37_d38_skr_decode_rows',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R""",
    'sm, ex, N, K, ebase, R',
  ),
  (
    'd38',
    'skb_decode',
    'b37_d38_skb_decode',
    'torch::Tensor',
    r"""torch::Tensor ws, int64_t N, int64_t K, int64_t BNb, int64_t WN, int64_t luta, int64_t lutb""",
    'ws, N, K, BNb, WN, luta, lutb',
  ),
  (
    'rank_add',
    'wg5_gemm',
    'b37_rank_add_wg5_gemm',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t RW, int64_t S, int64_t bc""",
    'wp, x, ws, N, RW, S, bc',
  ),
  (
    'c54aux',
    'skr_gemm',
    'b37_c54aux_skr_gemm',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t ebase, int64_t DK""",
    'sm, ex, esc, x, N, Ec, ebase, DK',
  ),
  (
    'c54aux',
    'skr_decode_rows',
    'b37_c54aux_skr_decode_rows',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R""",
    'sm, ex, N, K, ebase, R',
  ),
  (
    'c54aux',
    'skb_gemm',
    'b37_c54aux_skb_gemm',
    'torch::Tensor',
    r"""torch::Tensor ws, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t luta, int64_t lutb, int64_t BNb, int64_t WN""",
    'ws, esc, x, N, Ec, luta, lutb, BNb, WN',
  ),
  (
    'c54aux',
    'skb_decode',
    'b37_c54aux_skb_decode',
    'torch::Tensor',
    r"""torch::Tensor ws, int64_t N, int64_t K, int64_t BNb, int64_t WN, int64_t luta, int64_t lutb""",
    'ws, N, K, BNb, WN, luta, lutb',
  ),
  (
    'b72',
    'b72_router_tile_gemm',
    'b37_b72_b72_router_tile_gemm',
    'torch::Tensor',
    'torch::Tensor wp, torch::Tensor x, torch::Tensor cnt',
    'wp, x, cnt',
  ),
  (
    'compressed128',
    'wgt6_gemm',
    'b37_compressed128_wgt6_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S, int64_t es, int64_t xst, int64_t wst""",
    'wc, x, N, luta, lutb, S, es, xst, wst',
  ),
  (
    'reader',
    'wgc_s3_balanced_gemm',
    'b37_reader_wgc_s3_balanced_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t lutb""",
    'wc, x, ws, N, luta, lutb',
  ),
  (
    'a169',
    'r8_independent_zero',
    'b37_a169_r8_independent_zero',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor cnt, int64_t N, int64_t BC, int64_t ST""",
    'wp, x, cnt, N, BC, ST',
  ),
  (
    'a169',
    'r8_independent_zero_configure',
    'b37_a169_r8_independent_zero_configure',
    'std::vector<int64_t>',
    'torch::Tensor wp',
    'wp',
  ),
  (
    'c54aux',
    'g022_skb_gemm',
    'b37_c54aux_g022_skb_gemm',
    'torch::Tensor',
    r"""torch::Tensor ws, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t luta, int64_t lutb, int64_t BNb, int64_t WN""",
    'ws, esc, x, N, Ec, luta, lutb, BNb, WN',
  ),
  (
    'c54aux',
    'd321r_router_exact_fp32_28bit_gemm',
    'b37_c54aux_d321r_router_exact_fp32_28bit_gemm',
    'torch::Tensor',
    r"""torch::Tensor weights, torch::Tensor x, std::vector<int64_t> masks, int64_t base_word""",
    'weights, x, masks, base_word',
  ),
  (
    'd332r',
    'd332r_router_mid_sharded_epoch',
    'b37_d332r_router_mid_sharded_epoch',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor cnt, int64_t N, int64_t BC, int64_t ST""",
    'wp, x, cnt, N, BC, ST',
  ),
  (
    'd362r',
    'd173_router_tma_sum',
    'b37_d362r_d173_router_tma_sum',
    'torch::Tensor',
    r"""torch::Tensor wp, torch::Tensor x, torch::Tensor cnt, int64_t N, int64_t BC, int64_t ST""",
    'wp, x, cnt, N, BC, ST',
  ),
  (
    'c54aux',
    'fbls_gemm',
    'b37_c54aux_fbls_gemm',
    'torch::Tensor',
    r"""torch::Tensor wsb, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t base4, int64_t nbase4, int64_t ovcap""",
    'wsb, esc, x, N, Ec, base4, nbase4, ovcap',
  ),
  (
    'c54aux',
    'z1wb_gemm',
    'b37_c54aux_z1wb_gemm',
    'torch::Tensor',
    r"""torch::Tensor slab, torch::Tensor entry, int64_t eb, int64_t wpb, torch::Tensor x, int64_t n""",
    'slab, entry, eb, wpb, x, n',
  ),
  (
    'reader',
    'wgc_bls16_gemm',
    'b37_reader_wgc_bls16_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4, int64_t ovcap""",
    'wc, x, ws, N, luta, nbase4, ovcap',
  ),
  (
    'c54aux',
    'li_q1p_gemm',
    'b37_c54aux_li_q1p_gemm',
    'torch::Tensor',
    r"""torch::Tensor wsb, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t base4, int64_t nbase4, int64_t ovcap""",
    'wsb, esc, x, N, Ec, base4, nbase4, ovcap',
  ),
  (
    'reader',
    'li_o1s_gemm',
    'b37_reader_li_o1s_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t N, int64_t luta, int64_t lutb""",
    'wc, x, footers, N, luta, lutb',
  ),
  (
    'c54aux',
    'li_u1s_gemm',
    'b37_c54aux_li_u1s_gemm',
    'torch::Tensor',
    r"""torch::Tensor slab, torch::Tensor entry, int64_t eb, int64_t wpb, torch::Tensor x, int64_t n""",
    'slab, entry, eb, wpb, x, n',
  ),
  (
    'c54aux',
    'li_p1r8_gemm',
    'b37_c54aux_li_p1r8_gemm',
    'torch::Tensor',
    r"""torch::Tensor wsb, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t base4, int64_t nbase4, int64_t ovcap""",
    'wsb, esc, x, N, Ec, base4, nbase4, ovcap',
  ),
  (
    'a167',
    'll_gemm',
    'b37_a167_ll_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t luta, int64_t nbase4""",
    'wc, x, footers, luta, nbase4',
  ),
  (
    'c54aux',
    'lu_u8_gemm',
    'b37_c54aux_lu_u8_gemm',
    'torch::Tensor',
    r"""torch::Tensor sm, torch::Tensor ex, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t ebase""",
    'sm, ex, esc, x, N, Ec, ebase',
  ),
  (
    'lk',
    'lk_ub_gemm',
    'b37_lk_lk_ub_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4, int64_t ovcap""",
    'wc, x, ws, N, luta, nbase4, ovcap',
  ),
  (
    'lk',
    'lk_qb_gemm',
    'b37_lk_lk_qb_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4, int64_t ovcap""",
    'wc, x, ws, N, luta, nbase4, ovcap',
  ),
  (
    'lk',
    'lk_ob_gemm',
    'b37_lk_lk_ob_gemm',
    'torch::Tensor',
    'torch::Tensor wc, torch::Tensor x, int64_t N, int64_t la, int64_t nbase4',
    'wc, x, N, la, nbase4',
  ),
  (
    'reader',
    'lj_o4_gemm',
    'b37_reader_lj_o4_gemm',
    'torch::Tensor',
    'torch::Tensor wc, torch::Tensor x, int64_t N, int64_t la, int64_t lb',
    'wc, x, N, la, lb',
  ),
  (
    'lq',
    'lq_gemm',
    'b37_lq_lq_gemm',
    'torch::Tensor',
    'torch::Tensor wc, torch::Tensor x, int64_t luta, int64_t nbase4',
    'wc, x, luta, nbase4',
  ),
  (
    'lo8',
    'lo8_gemm',
    'b37_lo8_lo8_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t luta, int64_t nbase4""",
    'wc, x, footers, luta, nbase4',
  ),
  (
    'lp8',
    'lp8_gemm',
    'b37_lp8_lp8_gemm',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4""",
    'wc, x, ws, N, luta, nbase4',
  ),
  (
    'reader',
    'wgc_bls16_gemm_ovcap1024',
    'b37_reader_wgc_bls16_gemm_ovcap1024',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4, int64_t ovcap""",
    'wc, x, ws, N, luta, nbase4, ovcap',
  ),
  (
    'lp8',
    'lp8_gemm_ovcap1024',
    'b37_lp8_lp8_gemm_ovcap1024',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4""",
    'wc, x, ws, N, luta, nbase4',
  ),
  (
    'a167',
    'll_gemm_ovcap1024',
    'b37_a167_ll_gemm_ovcap1024',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t luta, int64_t nbase4""",
    'wc, x, footers, luta, nbase4',
  ),
  (
    'lk',
    'lk_qb_gemm_ovcap1024',
    'b37_lk_lk_qb_gemm_ovcap1024',
    'torch::Tensor',
    r"""torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4, int64_t ovcap""",
    'wc, x, ws, N, luta, nbase4, ovcap',
  ),
)

# The base lineage: the base part (arm 0), rank_add (1) and partial256 (2); d22, which shares little with them, is its
# own literal. Plain lines go to every member; each '#if BASE == k' block holds whole lines for the members it names.
# Each part defines BASE at its own place in B37's translation unit; resolving the arms for k gives part k's text byte
# for byte.
_BASE_LINEAGE_CUDA = r"""#if BASE == 0

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace thin {

__device__ __forceinline__ void ldg_if(uint4& v, const void* p, bool pred) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n}"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"((int)pred));
}
__device__ __forceinline__ void ldx_if(uint4& v, const void* p, bool pred) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n}"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"((int)pred));
}
__device__ __forceinline__ void ldx2_if(uint2& v, const void* p, bool pred) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %3, 0;\n@q ld.global.nc.v2.u32 {%0,%1}, [%2];\n}"
               : "+r"(v.x), "+r"(v.y) : "l"(p), "r"((int)pred));
}
__device__ __forceinline__ float lo_bf(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_bf(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// F32W: weights fp32 (4 per 16 B, x 4 bf16 = 8 B per token), else bf16 (8 per 16 B, x 16 B per token).
template <int R, int MT, bool F32W, int DB, int NW>
__global__ void __launch_bounds__(NW * 32, 1) thin_kernel(const uint8_t* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                        void* out, int N, int K, int M) {
  constexpr int EPL = F32W ? 4 : 8;
  constexpr int BK = 32 * EPL;
  constexpr int ES = F32W ? 4 : 2;
  constexpr int SL = DB + 1;  // ring slots
  __shared__ float red[NW][R * MT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row0 = blockIdx.x * R;
  const int nkb = K / BK;
  const int kb0 = warp * nkb / NW;
  const int nb = (warp + 1) * nkb / NW - kb0;
  const uint8_t* wbase = W + ((size_t)row0 * K + (size_t)kb0 * BK + lane * EPL) * ES;
  const __nv_bfloat16* xbase = x + (size_t)kb0 * BK + lane * EPL;
  uint4 wr[SL][R];
  uint4 xr4[SL][MT];
  uint2 xr2[SL][MT];
  float acc[R][MT];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[r][t] = 0.f;
  auto issue = [&](int slot, int b, bool pred) {
#pragma unroll
    for (int r = 0; r < R; ++r) ldg_if(wr[slot][r], wbase + ((size_t)r * K + (size_t)b * BK) * ES, pred);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      const bool pt = pred && t < M;
      if constexpr (F32W) ldx2_if(xr2[slot][t], xbase + (size_t)t * K + b * BK, pt);
      else ldx_if(xr4[slot][t], xbase + (size_t)t * K + b * BK, pt);
    }
  };
#pragma unroll
  for (int s = 0; s < SL; ++s) {
#pragma unroll
    for (int r = 0; r < R; ++r) wr[s][r] = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < MT; ++t) { xr4[s][t] = make_uint4(0, 0, 0, 0); xr2[s][t] = make_uint2(0, 0); }
  }
#pragma unroll
  for (int s = 0; s < DB; ++s) issue(s, s, s < nb);
  auto consume = [&](int slot) {
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float xv[EPL];
      if constexpr (F32W) {
        xv[0] = lo_bf(xr2[slot][t].x); xv[1] = hi_bf(xr2[slot][t].x);
        xv[2] = lo_bf(xr2[slot][t].y); xv[3] = hi_bf(xr2[slot][t].y);
      } else {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(&xr4[slot][t]);
#pragma unroll
        for (int i = 0; i < 4; ++i) { xv[2 * i] = lo_bf(u[i]); xv[2 * i + 1] = hi_bf(u[i]); }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(&wr[slot][r]);
        float a = acc[r][t];
        if constexpr (F32W) {
#pragma unroll
          for (int i = 0; i < 4; ++i) a = fmaf(__uint_as_float(u[i]), xv[i], a);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) { a = fmaf(lo_bf(u[i]), xv[2 * i], a); a = fmaf(hi_bf(u[i]), xv[2 * i + 1], a); }
        }
        acc[r][t] = a;
      }
    }
  };
  int base = 0;
  for (; base + SL <= nb; base += SL) {
#pragma unroll
    for (int s = 0; s < SL; ++s) {
      const int b = base + s;
      issue((s + DB) % SL, b + DB, b + DB < nb);
      consume(s);
    }
  }
#pragma unroll
  for (int s = 0; s < SL; ++s)
    if (base + s < nb) consume(s);
  // lanes, then warps
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][r * MT + t] = v;
    }
  __syncthreads();
  for (int i = threadIdx.x; i < R * MT; i += NW * 32) {
    const int r = i / MT, t = i % MT;
    if (t < M) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) v += red[w][i];
      if constexpr (F32W) reinterpret_cast<float*>(out)[(size_t)t * N + row0 + r] = v;
      else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)t * N + row0 + r] = __float2bfloat16_rn(v);
    }
  }
}

}  // namespace thin

torch::Tensor thin_gemv(torch::Tensor w, torch::Tensor x, int64_t N, int64_t R, int64_t db, int64_t nw) {
  const int M = x.size(0), K = x.size(1);
  const bool f32 = w.dtype() == torch::kFloat32;
  auto out = torch::empty({M, N}, x.options().dtype(f32 ? torch::kFloat32 : torch::kBFloat16));
  int mt = 1;
  while (mt < M) mt *= 2;
  TORCH_CHECK(mt <= 4 && N % R == 0);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(w.data_ptr());
  const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
#define T(r, m_, f, d, n) if (R == r && mt == m_ && f32 == f && db == d && nw == n) { \
    thin::thin_kernel<r, m_, f, d, n><<<N / r, n * 32, 0, st>>>(wp, xp, out.data_ptr(), N, K, M); \
    TORCH_CHECK(cudaGetLastError() == cudaSuccess); return out; }
  T(2, 1, true, 8, 16) T(2, 2, true, 8, 16) T(2, 4, true, 4, 16) T(8, 1, false, 2, 16) T(18, 1, false, 1, 8)
#undef T
  TORCH_CHECK(false, "no thin variant R ", R, " mt ", mt, " f32 ", f32, " db ", db, " nw ", nw);
  return out;
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

namespace wg4 {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}

__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3, %4}], [%5], %6;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
      : "memory");
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }


__device__ __forceinline__ void wg4_wgmma_ss_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg4_wgmma_ss_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg4_wgmma_ss_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg4_wgmma_ss_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg4_wgmma_ss_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ uint32_t bf2_bits(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

struct Params {
  void* out;   // [M, N] bf16 or fp32
  int M, N, K;
  int plane_rows;
  int xbox_bytes;  // bytes one x box writes: min(M, NTOK) rows x 128 (rows past M stay stale, never stored)
};

constexpr int kChunkK = 64;

template <int NTOK>
__device__ __forceinline__ void wgmma_ss(float* acc, uint64_t da, uint64_t db) {
  if constexpr (NTOK == 16) wg4_wgmma_ss_n16(acc, da, db);
  if constexpr (NTOK == 32) wg4_wgmma_ss_n32(acc, da, db);
  if constexpr (NTOK == 64) wg4_wgmma_ss_n64(acc, da, db);
  if constexpr (NTOK == 128) wg4_wgmma_ss_n128(acc, da, db);
  if constexpr (NTOK == 256) wg4_wgmma_ss_n256(acc, da, db);
}


template <int NTOK, int RW, int PL, int ST, int BC, bool OUT_F32, bool FUSED>
__global__ void __launch_bounds__(FUSED ? 128 : 160, 1) wg4_kernel(const __grid_constant__ CUtensorMap wmap,
                                                    const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int kWBytes = BC * RW * 128;
  constexpr int kWBox = (kWBytes + 1023) / 1024 * 1024;
  constexpr int kWSlot = PL * kWBox;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  constexpr int PS = 64 + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nch = p.K / kChunkK;
  const int nst = nch / BC;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copies first: the stream is bandwidth-bound from its first request on
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      if (nst > 0) {
        const int c = 0;

        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                      pol_w);  // stage-major packing (pack_rows_sm)
        // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
        tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
      }
    }
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      if constexpr (!FUSED) mbar_init(smem_u32(bars + ST + i), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  uint64_t pol_w, pol_x;
  if constexpr (FUSED) {
    static_assert(ST > 1);

    if (threadIdx.x == 0) {
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 1; c < ST && c < nst; ++c) {  // stage 0 went out at entry
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                      pol_w);  // stage-major packing (pack_rows_sm)
        // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
        tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
      }
    }
  } else {
    if (warp == 4) {
      if (lane == 0) {
        uint64_t pol_w, pol_x;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
        for (int c = 1; c < nst; ++c) {  // stage 0 went out at entry
          const int slot = c % ST;
          if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
          const uint32_t full = smem_u32(bars + slot);
          mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
          uint8_t* sb = stages + slot * kStage;
#pragma unroll
          for (int pl = 0; pl < PL; ++pl)
            tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                        pol_w);  // stage-major packing (pack_rows_sm)
          // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
          tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
        }
      }
      return;
    }
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int c = 0; c < nst; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * p.xbox_bytes;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          wgmma_ss<NTOK>(acc, desc_sw128(sb + pl * kWBox + i * RW * 128 + k * 32), desc_sw128(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if constexpr (FUSED) {
      // Each warp retires group c-1 before the shared stage is reused.
      const int next = c + ST - 1;
      if (c > 0 && next < nst) {
        // Every consumer warp acknowledges the retired stage before its refill.
        asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
      }
      if (threadIdx.x == 0 && c > 0 && next < nst) {
        const int c = next;
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                      pol_w);  // stage-major packing (pack_rows_sm)
        // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
        tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
      }
    } else {
      if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
    }
  }
  wgmma_wait<0>();

  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int M = p.M;
  const int rbase = tile * RW;
  if constexpr (OUT_F32) {
    float* P = reinterpret_cast<float*>(stages);
    const int r0 = (warp & 3) * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < NTOK / 8; ++j) {
      const int tok = 8 * j + 2 * (lane & 3);
      P[tok * PS + r0] = acc[4 * j + 0];
      P[(tok + 1) * PS + r0] = acc[4 * j + 1];
      P[tok * PS + r0 + 8] = acc[4 * j + 2];
      P[(tok + 1) * PS + r0 + 8] = acc[4 * j + 3];
    }
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    for (int i = threadIdx.x; i < M * RW; i += 128) {
      const int tk = i / RW, r = i - tk * RW;
      reinterpret_cast<float*>(p.out)[(size_t)tk * p.N + rbase + r] = P[tk * PS + r];
    }
  } else {

    constexpr int QS = 64 + 8;
    __nv_bfloat16* Q = reinterpret_cast<__nv_bfloat16*>(stages);
    const uint32_t qa = smem_u32(Q) + (uint32_t)(((lane & 7) + 8 * (lane >> 4)) * QS + 16 * (warp & 3) + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
    for (int j = 0; j < NTOK / 8; j += 2)
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                   "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])), "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                   "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7]))
                   : "memory");
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    if constexpr (RW % 8 == 0) {
      if constexpr (RW == 64 && PL == 1 && ((NTOK == 256 && FUSED) || (NTOK == 128 && !FUSED))) {

        const unsigned first_token = threadIdx.x >> 3;
        const unsigned row_group = (threadIdx.x & 7) * 8;
        uint32_t read_addr = smem_u32(Q) + (first_token * QS + row_group) * 2;
        uint64_t write_addr = reinterpret_cast<uint64_t>(out)
            + ((uint64_t)first_token * (unsigned)p.N + (unsigned)rbase + row_group) * 2;
        const uint64_t write_step = (uint64_t)(unsigned)p.N * 32;
#pragma unroll 4
        for (unsigned tk = first_token; tk < (unsigned)M; tk += 16) {
          uint4 value;
          asm volatile("ld.shared::cta.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                       : "r"(read_addr) : "memory");
          *reinterpret_cast<uint4*>(write_addr) = value;
          read_addr += 16 * QS * 2;
          write_addr += write_step;
        }
      } else {
      constexpr int V = RW / 8;  // 16-byte stores of 8 rows
#pragma unroll 4
      for (int i = threadIdx.x; i < M * V; i += 128) {
        const int tk = i / V, g = i - tk * V;
        *reinterpret_cast<uint4*>(out + (size_t)tk * p.N + rbase + g * 8) = *reinterpret_cast<const uint4*>(Q + tk * QS + g * 8);
      }
      }
    } else {
      constexpr int V = RW / 2;  // RW even: 4-byte stores of 2 rows
#pragma unroll 4
      for (int i = threadIdx.x; i < M * V; i += 128) {
        const int tk = i / V, g = i - tk * V;
        *reinterpret_cast<uint32_t*>(out + (size_t)tk * p.N + rbase + g * 2) = *reinterpret_cast<const uint32_t*>(Q + tk * QS + g * 2);
      }
    }
  }
}


// C444: pure scalar descriptor encoding for the private O128 leaf.
template <int NTOK, int RW, int PL, int ST, int BC, bool OUT_F32, bool FUSED>
__device__ __forceinline__ uint64_t c444_o128_desc_sw128(uint32_t saddr) {
  if constexpr (NTOK == 128 && RW == 64 && PL == 1 && ST == 4 && BC == 2 && !OUT_F32 && !FUSED) {
    uint64_t descriptor;
    asm("{ .reg .b32 lo, hi;\n"
        "and.b32 lo, %1, 0x3ffff;\n"
        "shr.u32 lo, lo, 4;\n"
        "or.b32 lo, lo, 0x10000;\n"
        "mov.b32 hi, 0x40000040;\n"
        "mov.b64 %0, {lo, hi};\n}"
        : "=l"(descriptor) : "r"(saddr));
    return descriptor;
  } else {
    return desc_sw128(saddr);
  }
}

template <int NTOK, int RW, int PL, int ST, int BC, bool OUT_F32, bool FUSED>
__global__ void __launch_bounds__(FUSED ? 128 : 160, 1) wg4_o128_full_output_kernel(const __grid_constant__ CUtensorMap wmap,
                                                    const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int kWBytes = BC * RW * 128;
  constexpr int kWBox = (kWBytes + 1023) / 1024 * 1024;
  constexpr int kWSlot = PL * kWBox;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  constexpr int PS = 64 + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nch = p.K / kChunkK;
  const int nst = nch / BC;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copies first: the stream is bandwidth-bound from its first request on
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      if (nst > 0) {
        const int c = 0;

        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                      pol_w);  // stage-major packing (pack_rows_sm)
        // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
        tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
      }
    }
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      if constexpr (!FUSED) mbar_init(smem_u32(bars + ST + i), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  uint64_t pol_w, pol_x;
  if constexpr (FUSED) {
    static_assert(ST > 1);

    if (threadIdx.x == 0) {
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 1; c < ST && c < nst; ++c) {  // stage 0 went out at entry
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                      pol_w);  // stage-major packing (pack_rows_sm)
        // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
        tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
      }
    }
  } else {
    if (warp == 4) {
      if (lane == 0) {
        uint64_t pol_w, pol_x;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
        for (int c = 1; c < nst; ++c) {  // stage 0 went out at entry
          const int slot = c % ST;
          if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
          const uint32_t full = smem_u32(bars + slot);
          mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
          uint8_t* sb = stages + slot * kStage;
#pragma unroll
          for (int pl = 0; pl < PL; ++pl)
            tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                        pol_w);  // stage-major packing (pack_rows_sm)
          // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
          tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
        }
      }
      return;
    }
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int c = 0; c < nst; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * p.xbox_bytes;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          wgmma_ss<NTOK>(acc, c444_o128_desc_sw128<NTOK, RW, PL, ST, BC, OUT_F32, FUSED>(sb + pl * kWBox + i * RW * 128 + k * 32), c444_o128_desc_sw128<NTOK, RW, PL, ST, BC, OUT_F32, FUSED>(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if constexpr (FUSED) {
      // Each warp retires group c-1 before the shared stage is reused.
      const int next = c + ST - 1;
      if (c > 0 && next < nst) {
        // Every consumer warp acknowledges the retired stage before its refill.
        asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
      }
      if (threadIdx.x == 0 && c > 0 && next < nst) {
        const int c = next;
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBox), &wmap, 0, (c * (int)gridDim.x + tile) * BC * RW + pl * p.plane_rows, full,
                      pol_w);  // stage-major packing (pack_rows_sm)
        // all BC chunks of x in one box: [chunk][xrows][64], chunk i at i * xrows * 128
        tma_load_3d(smem_u32(sb + kWSlot), &xmap, 0, 0, c * BC, full, pol_x);
      }
    } else {
      if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
    }
  }
  wgmma_wait<0>();

  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int M = 128;
  const int rbase = tile * RW;
  if constexpr (OUT_F32) {
    float* P = reinterpret_cast<float*>(stages);
    const int r0 = (warp & 3) * 16 + (lane >> 2);
#pragma unroll
    for (int j = 0; j < NTOK / 8; ++j) {
      const int tok = 8 * j + 2 * (lane & 3);
      P[tok * PS + r0] = acc[4 * j + 0];
      P[(tok + 1) * PS + r0] = acc[4 * j + 1];
      P[tok * PS + r0 + 8] = acc[4 * j + 2];
      P[(tok + 1) * PS + r0 + 8] = acc[4 * j + 3];
    }
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    for (int i = threadIdx.x; i < M * RW; i += 128) {
      const int tk = i / RW, r = i - tk * RW;
      reinterpret_cast<float*>(p.out)[(size_t)tk * p.N + rbase + r] = P[tk * PS + r];
    }
  } else {


    constexpr int QS = 64 + 8;
    __nv_bfloat16* Q = reinterpret_cast<__nv_bfloat16*>(stages);
    const uint32_t qa = smem_u32(Q) + (uint32_t)(((lane & 7) + 8 * (lane >> 4)) * QS + 16 * (warp & 3) + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
    for (int j = 0; j < NTOK / 8; j += 2)
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                   "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])), "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                   "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7]))
                   : "memory");
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    if constexpr (RW % 8 == 0) {
      if constexpr (RW == 64 && PL == 1 && ((NTOK == 256 && FUSED) || (NTOK == 128 && !FUSED))) {

        const unsigned first_token = threadIdx.x >> 3;
        const unsigned row_group = (threadIdx.x & 7) * 8;
        uint32_t read_addr = smem_u32(Q) + (first_token * QS + row_group) * 2;
        uint64_t write_addr = reinterpret_cast<uint64_t>(out)
            + ((uint64_t)first_token * 8192u + (unsigned)rbase + row_group) * 2;
        const uint64_t write_step = (uint64_t)8192u * 32;
#pragma unroll 4
        for (unsigned tk = first_token; tk < (unsigned)M; tk += 16) {
          uint4 value;
          asm volatile("ld.shared::cta.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                       : "r"(read_addr) : "memory");
          *reinterpret_cast<uint4*>(write_addr) = value;
          read_addr += 16 * QS * 2;
          write_addr += write_step;
        }
      } else {
      constexpr int V = RW / 8;  // 16-byte stores of 8 rows
#pragma unroll 4
      for (int i = threadIdx.x; i < M * V; i += 128) {
        const int tk = i / V, g = i - tk * V;
        *reinterpret_cast<uint4*>(out + (size_t)tk * p.N + rbase + g * 8) = *reinterpret_cast<const uint4*>(Q + tk * QS + g * 8);
      }
      }
    } else {
      constexpr int V = RW / 2;  // RW even: 4-byte stores of 2 rows
#pragma unroll 4
      for (int i = threadIdx.x; i < M * V; i += 128) {
        const int tk = i / V, g = i - tk * V;
        *reinterpret_cast<uint32_t*>(out + (size_t)tk * p.N + rbase + g * 2) = *reinterpret_cast<const uint32_t*>(Q + tk * QS + g * 2);
      }
    }
  }
}

template <int NTOK, int RW, int PL, int ST, int BC, bool OUT_F32>
static void launch4_o128_full_output(const CUtensorMap& wmap, const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr bool FUSED = NTOK == 256;
  auto kern = wg4_o128_full_output_kernel<NTOK, RW, PL, ST, BC, OUT_F32, FUSED>;
  constexpr int kWSlot = PL * ((BC * RW * 128 + 1023) / 1024 * 1024);
  constexpr int kStage = kWSlot + BC * NTOK * 128;
  // + 8 KB: the last stage's 64-row A reads may run past its own RW rows.
  const int smem = 2048 + std::max(ST * kStage + 8192, NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  kern<<<grid, FUSED ? 128 : 160, smem, stream>>>(wmap, xmap, p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "wg4 launch");
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode4() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_map4(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode4()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

template <int NTOK, int RW, int PL, int ST, int BC, bool OUT_F32>
static void launch4(const CUtensorMap& wmap, const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr bool FUSED = NTOK == 256;
  auto kern = wg4_kernel<NTOK, RW, PL, ST, BC, OUT_F32, FUSED>;
  constexpr int kWSlot = PL * ((BC * RW * 128 + 1023) / 1024 * 1024);
  constexpr int kStage = kWSlot + BC * NTOK * 128;
  // + 8 KB: the last stage's 64-row A reads may run past its own RW rows.
  const int smem = 2048 + std::max(ST * kStage + 8192, NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  kern<<<grid, FUSED ? 128 : 160, smem, stream>>>(wmap, xmap, p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "wg4 launch");
}

}  // namespace wg4

// wp: packed W [planes][N/RW][K/64][RW][64] bf16 (pack_rows); x [M, K]; out [M, N].
torch::Tensor wg4_gemm(torch::Tensor wp, torch::Tensor x, int64_t N, int64_t RW, int64_t planes, int64_t want_st,
                       int64_t bc) {
  using namespace wg4;
  const int M = x.size(0);
  const int K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= 256 && K % 64 == 0 && N % RW == 0);
  const bool out_f32 = planes == 2;
  auto out = torch::empty({M, N}, x.options().dtype(out_f32 ? torch::kFloat32 : torch::kBFloat16));
  int ntok = 16;
  while (ntok < M) ntok *= 2;
  wg4::Params p;
  p.out = out.data_ptr();
  p.M = M;
  p.N = N;
  p.K = K;
  const int64_t rows_per_plane = (int64_t)N * (K / 64);
  p.plane_rows = planes == 2 ? (int)rows_per_plane : 0;
  const int xrows = M < ntok ? M : ntok;  // no out-of-bounds rows in the x box: TMA zero fill is slow
  p.xbox_bytes = xrows * 128;
  const CUtensorMap wmap = make_map4(wp.data_ptr(), rows_per_plane * planes, 64, RW * bc);
  CUtensorMap xmap;  // 3D view [K / 64 chunks][M rows][64]: one box per stage covers its bc chunks
  {
    const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)(K / 64)};
    const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
    const cuuint32_t box[3] = {64, (cuuint32_t)xrows, (cuuint32_t)bc};
    const cuuint32_t estr[3] = {1, 1, 1};
    CUresult r = get_encode4()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d x) failed ", (int)r);
  }
  const int grid = N / RW;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define WG4_CASE(nt, rw, pl, stg, b) \
  if (ntok == nt && RW == rw && planes == pl && bc == b && (want_st == 0 || want_st == stg)) { \
    launch4<nt, rw, pl, stg, b, pl == 2>(wmap, xmap, p, grid, st); return out; }
  if (M == 128 && N == 8192 && RW == 64 && planes == 1 && bc == 2 &&
      (want_st == 0 || want_st == 4)) {
    launch4_o128_full_output<128, 64, 1, 4, 2, false>(wmap, xmap, p, grid, st);
    return out;
  }
  WG4_CASE(16, 18, 1, 4, 8) WG4_CASE(16, 32, 1, 4, 4) WG4_CASE(16, 64, 1, 4, 2) WG4_CASE(32, 18, 1, 4, 8) WG4_CASE(32, 32, 1, 4, 4) WG4_CASE(32, 64, 1, 4, 2) WG4_CASE(64, 32, 1, 4, 4) WG4_CASE(64, 64, 1, 4, 2) WG4_CASE(128, 64, 1, 4, 2) WG4_CASE(256, 64, 1, 5, 1)
  TORCH_CHECK(false, "no wg4 variant: ntok ", ntok, " RW ", RW, " planes ", planes);
  return out;
}

#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

namespace wg5 {


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ uint32_t bf2_bits(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

#if BASE == 1 || BASE == 2
__device__ __forceinline__ uint32_t bf2_add_rn(uint32_t a, uint32_t b) {
  uint32_t result;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
  return result;
}

#endif
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
#if BASE == 0
__device__ __forceinline__ void cluster_arrive_release() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
#endif
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait_acquire() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
#if BASE == 0

__device__ __forceinline__ void wg5_wgmma_ss_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg5_wgmma_ss_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg5_wgmma_ss_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
#elif BASE == 1 || BASE == 2
__device__ __forceinline__ uint32_t map_rank(uint32_t saddr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
#endif
#if BASE == 0 || BASE == 1
}

__device__ __forceinline__ void wg5_wgmma_ss_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
#endif
#if BASE == 0
}

__device__ __forceinline__ void wg5_wgmma_ss_n192(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(1));
#endif
}

__device__ __forceinline__ void wg5_wgmma_ss_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}

struct Params {
  void* out;   // [M, N] bf16 or fp32
  int M, N, K;
  float4* ws;      // [tiles][S][NTOK / 8][128] partial fragments
  int xbox_bytes;  // bytes one x box writes: min(M, NTOK) rows x 128 (rows past M stay stale, never stored)
};

constexpr int kChunkK = 64;

template <int NTOK>
__device__ __forceinline__ void wgmma_ss(float* acc, uint64_t da, uint64_t db) {
#if BASE == 0
  if constexpr (NTOK == 16) wg5_wgmma_ss_n16(acc, da, db);
  if constexpr (NTOK == 32) wg5_wgmma_ss_n32(acc, da, db);
  if constexpr (NTOK == 64) wg5_wgmma_ss_n64(acc, da, db);
#endif
#if BASE == 0 || BASE == 1
  if constexpr (NTOK == 128) wg5_wgmma_ss_n128(acc, da, db);
#endif
#if BASE == 0
  if constexpr (NTOK == 192) wg5_wgmma_ss_n192(acc, da, db);
#endif
  if constexpr (NTOK == 256) wg5_wgmma_ss_n256(acc, da, db);
}

#if BASE == 0
template <int NTOK, int RW, int S, int Q>
__device__ __forceinline__ void wg5_tail(float* acc, float4* wst, float* P, const Params& p, int tile) {
#elif BASE == 1
template <int NTOK, int RW, int S, int Q>
__device__ __forceinline__ void wg5_tail(float* acc, float4* wst, float* P, const Params& p, int tile,
                                         uint32_t recv_u, uint32_t recv_bar) {
#elif BASE == 2
template <int NTOK, int RW, int S, int Q>
__device__ __forceinline__ void wg5_tail(float* acc, float4* wst, float* P, const Params& p, int tile,
                                         uint32_t recv_u, uint32_t recv_bar,
                                         const CUtensorMap& omap0, const CUtensorMap& omap1) {
#endif
  constexpr int NJ = NTOK / 8;
  constexpr int JB = Q * NJ / S, JE = (Q + 1) * NJ / S;
#if BASE == 1 || BASE == 2
  constexpr int G = (NJ + S - 1) / S;  // receive slab groups per source
#endif
#if BASE == 1
  static_assert((NTOK == 128 || NTOK == 256) && RW == 64 && S == 2, "fixed B36 regular rank-add tails");
#elif BASE == 2
  static_assert(NTOK == 256 && RW == 64 && (S == 2 || S == 3), "fixed BF16 partial geometry");
#endif
#if BASE == 1 || BASE == 2
  // A peer's owned groups go straight into the owner's receive slab, counted by its receive barrier (no L2 round trip).
  cluster_wait_acquire();  // pairs the arrive at entry: every rank's receive barrier is initialised
#endif
#pragma unroll
#if BASE == 0
  for (int j = 0; j < NJ; ++j)
    if (j < JB || j >= JE)
      __stcg(wst + (Q * NJ + j) * 128, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  cluster_arrive_release();
  cluster_wait_acquire();
  float4 v[S - 1][JE - JB];
#elif BASE == 1 || BASE == 2
  for (int j = 0; j < NJ; ++j)
    if (j < JB || j >= JE) {
      int s = 0;  // the rank owning group j
#endif
#pragma unroll
#if BASE == 0
  for (int s = 0; s < S; ++s)
    if (s != Q)
#pragma unroll
      for (int j = JB; j < JE; ++j) v[s < Q ? s : s - 1][j - JB] = __ldcg(wst + (s * NJ + j) * 128);
#elif BASE == 1 || BASE == 2
      for (int t = 1; t < S; ++t)
        if (j >= t * NJ / S) s = t;
      const uint32_t slot = Q < s ? Q : Q - 1;
      const uint32_t dst = map_rank(recv_u + (uint32_t)(((slot * G + (j - s * NJ / S)) * 128 + threadIdx.x) * 8),
                                    (uint32_t)s);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                   ::"r"(dst), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])), "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])),
                   "r"(map_rank(recv_bar, (uint32_t)s)) : "memory");
    }
  {
    uint32_t done;
    do {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                   : "=r"(done) : "r"(recv_bar) : "memory");
    } while (!done);
  }
  uint2 v[S - 1][JE - JB];
#pragma unroll
  for (int s = 0; s < S - 1; ++s)
#pragma unroll
    for (int j = JB; j < JE; ++j)
      asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v[s][j - JB].x), "=r"(v[s][j - JB].y)
                   : "r"(recv_u + (uint32_t)(((s * G + (j - JB)) * 128 + threadIdx.x) * 8)));
#endif
#if BASE == 1
  // The caller completed wait0 before any owner value is rounded; peer packets already hold their BF16 values.
  uint2 sums[JE - JB];
#elif BASE == 2
  if constexpr (S == 3) {
#endif
#if BASE == 1 || BASE == 2
#pragma unroll
#endif
#if BASE == 1
  for (int j = JB; j < JE; ++j)
    sums[j - JB] = make_uint2(bf2_bits(acc[4 * j], acc[4 * j + 1]),
                              bf2_bits(acc[4 * j + 2], acc[4 * j + 3]));
#elif BASE == 2
    for (int j = JB; j < JE; ++j) {
      const uint2 peer = make_uint2(
          bf2_add_rn(v[0][j - JB].x, v[1][j - JB].x),
          bf2_add_rn(v[0][j - JB].y, v[1][j - JB].y));
      acc[4 * j] += __uint_as_float(peer.x << 16);
      acc[4 * j + 1] += __uint_as_float(peer.x & 0xffff0000u);
      acc[4 * j + 2] += __uint_as_float(peer.y << 16);
      acc[4 * j + 3] += __uint_as_float(peer.y & 0xffff0000u);
    }
  } else {
#endif
#pragma unroll
  for (int s = 0; s < S - 1; ++s)
#pragma unroll
    for (int j = JB; j < JE; ++j) {
#if BASE == 0
      acc[4 * j] += v[s][j - JB].x;
      acc[4 * j + 1] += v[s][j - JB].y;
      acc[4 * j + 2] += v[s][j - JB].z;
      acc[4 * j + 3] += v[s][j - JB].w;
#elif BASE == 1
      sums[j - JB].x = bf2_add_rn(sums[j - JB].x, v[s][j - JB].x);
      sums[j - JB].y = bf2_add_rn(sums[j - JB].y, v[s][j - JB].y);
#elif BASE == 2
      acc[4 * j] += __uint_as_float(v[s][j - JB].x << 16);
      acc[4 * j + 1] += __uint_as_float(v[s][j - JB].x & 0xffff0000u);
      acc[4 * j + 2] += __uint_as_float(v[s][j - JB].y << 16);
      acc[4 * j + 3] += __uint_as_float(v[s][j - JB].y & 0xffff0000u);
#endif
    }
#if BASE == 2
  }

  if constexpr (S == 3) {
  // S = 3: completed BF16 pairs are stored as they are, only to swizzled destinations.
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t qb = smem_u32(P);
  const uint32_t token = (lane & 7) + 8 * (lane >> 4);
  const uint32_t group = 2 * (warp & 3) + ((lane >> 3) & 1);
  const uint32_t qa = qb + token * 128 + 16 * (group ^ (token & 7));
#pragma unroll
  for (int j = JB; j + 1 < JE; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(qa + (uint32_t)(8 * j * 128)), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                 "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])), "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                 "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7]))
                 : "memory");
  if constexpr (JE > JB && (JE - JB) % 2 == 1) {
    constexpr int j = JE - 1;
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 ::"r"(qa + (uint32_t)(8 * j * 128)), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                 "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3]))
                 : "memory");
  }
  // Each writer publishes before the all-128 output join.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  if (threadIdx.x == 0) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(Q == 0 ? &omap0 : &omap1), "r"(tile * RW), "r"(JB * 8),
                    "r"(qb + JB * 1024) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    // Keep the source slab alive through its reads; kernel completion orders the output.
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  } else {
#endif
#if BASE == 0 || BASE == 2
  // FP32 fragments convert once to BF16 token-major shared rows; each cluster rank owns a disjoint token range.
#elif BASE == 1
  // Packed rank sums keep the stmatrix pair order; each cluster rank owns a disjoint token range.
#endif
  constexpr int QS = 64 + 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __nv_bfloat16* qt = reinterpret_cast<__nv_bfloat16*>(P);
  const uint32_t qa = smem_u32(qt) + (uint32_t)(((lane & 7) + 8 * (lane >> 4)) * QS +
                                            16 * (warp & 3) + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
#if BASE == 0 || BASE == 2
  for (int j = JB; j + 1 < JE; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                 "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])), "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                 "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7]))
                 : "memory");
#elif BASE == 1
  for (int j = JB; j + 1 < JE; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(sums[j - JB].x),
                 "r"(sums[j - JB].y), "r"(sums[j + 1 - JB].x),
                 "r"(sums[j + 1 - JB].y)
                 : "memory");
#endif
  if constexpr (JE > JB && (JE - JB) % 2 == 1) {
    constexpr int j = JE - 1;
#if BASE == 0 || BASE == 2
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                 "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3]))
                 : "memory");
#elif BASE == 1
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(sums[j - JB].x),
                 "r"(sums[j - JB].y)
                 : "memory");
#endif
  }
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int tb = JB * 8;
  const int te = min(p.M, JE * 8);
  const int rbase = tile * RW;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
  if constexpr (RW % 8 == 0) {
    constexpr int V = RW / 8;
#pragma unroll 4
    for (int i = threadIdx.x; i < (te - tb) * V; i += 128) {
      const int tk = tb + i / V, g = i % V;
      *reinterpret_cast<uint4*>(out + (size_t)tk * p.N + rbase + g * 8) =
          *reinterpret_cast<const uint4*>(qt + tk * QS + g * 8);
    }
  } else {
    constexpr int V = RW / 2;
#pragma unroll 4
    for (int i = threadIdx.x; i < (te - tb) * V; i += 128) {
      const int tk = tb + i / V, g = i % V;
      *reinterpret_cast<uint32_t*>(out + (size_t)tk * p.N + rbase + g * 2) =
          *reinterpret_cast<const uint32_t*>(qt + tk * QS + g * 2);
    }
  }
#if BASE == 0 || BASE == 1
}

#endif
#if BASE == 1

// Pooler m193-256 split end: the last kSplitL chunks run as two n128 passes, peer half first, so its send overlaps.
constexpr int kSplitL = 2;

template <int NTOK, int BC>
__device__ __forceinline__ void wg5_load_x(uint8_t* sx, const CUtensorMap* xmap, int kc, int q, uint32_t full,
                                           uint64_t pol) {
  if constexpr (NTOK == 256) {
    static_assert(BC == 1, "F37 x halves");
    tma_load_2d(smem_u32(sx), xmap, kc * kChunkK, 128 * q, full, pol);
    tma_load_2d(smem_u32(sx + 16384), xmap, kc * kChunkK, 128 - 128 * q, full, pol);
  } else {
#pragma unroll
    for (int i = 0; i < BC; ++i)
      tma_load_2d(smem_u32(sx + i * NTOK * 128), xmap, (kc + i) * kChunkK, 0, full, pol);
  }
}

template <int NTOK, int RW, int ST, int S>
__device__ __forceinline__ void wg5_split_end(float* acc, uint8_t* stages, uint64_t* bars, int nst, int q, float* P,
                                              const Params& p, int tile, uint32_t recv_u, uint32_t recv_bar) {
  static_assert(NTOK == 256 && RW == 64 && S == 2 && ST > kSplitL, "fixed pooler m256 split end");
  constexpr int kWSlot = RW * 128;
  constexpr int kStage = kWSlot + NTOK * 128;
  constexpr int NH = NTOK / 16;  // 8-token groups per token half
#pragma unroll
  for (int i = 0; i < kSplitL; ++i) {
    const int c = nst - kSplitL + i;
    mbar_wait(smem_u32(bars + c % ST), (c / ST) & 1);
  }
  // The transition fence precedes the n256-to-n128 change; no wait sits between the n128 groups.
  wgmma_fence();
#pragma unroll
  for (int i = 0; i < kSplitL; ++i) {
    const uint32_t sb = smem_u32(stages + ((nst - kSplitL + i) % ST) * kStage);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      wg5_wgmma_ss_n128(acc + 64, desc_sw128(sb + k * 32), desc_sw128(sb + kWSlot + 16384 + k * 32));
  }
  wgmma_commit();
#pragma unroll
  for (int i = 0; i < kSplitL; ++i) {
    const uint32_t sb = smem_u32(stages + ((nst - kSplitL + i) % ST) * kStage);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      wg5_wgmma_ss_n128(acc, desc_sw128(sb + k * 32), desc_sw128(sb + kWSlot + k * 32));
  }
  wgmma_commit();
  wgmma_wait<1>();  // the peer half is final; the owned half is still in the tensor pipe
  cluster_wait_acquire();  // pairs the arrive at entry: the peer's receive barrier is initialised
  const uint32_t peer = (uint32_t)(1 - q);
  const uint32_t peer_bar = map_rank(recv_bar, peer);
#pragma unroll
  for (int j = 0; j < NH; ++j)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                 ::"r"(map_rank(recv_u + (uint32_t)((j * 128 + threadIdx.x) * 8), peer)),
                 "r"(bf2_bits(acc[64 + 4 * j], acc[65 + 4 * j])), "r"(bf2_bits(acc[66 + 4 * j], acc[67 + 4 * j])),
                 "r"(peer_bar) : "memory");
  wgmma_wait<0>();
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  {
    uint32_t done;
    do {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                   : "=r"(done) : "r"(recv_bar) : "memory");
    } while (!done);
  }
  uint2 v[NH];
#pragma unroll
  for (int j = 0; j < NH; ++j)
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v[j].x), "=r"(v[j].y)
                 : "r"(recv_u + (uint32_t)((j * 128 + threadIdx.x) * 8)));
  // Same rounding and pair order as the rank-add tail: owner BF16 plus the peer's BF16 packet.
  uint2 sums[NH];
#pragma unroll
  for (int j = 0; j < NH; ++j) {
    sums[j].x = bf2_add_rn(bf2_bits(acc[4 * j], acc[4 * j + 1]), v[j].x);
    sums[j].y = bf2_add_rn(bf2_bits(acc[4 * j + 2], acc[4 * j + 3]), v[j].y);
  }
  constexpr int QS = 64 + 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __nv_bfloat16* qt = reinterpret_cast<__nv_bfloat16*>(P);
  const uint32_t qa = smem_u32(qt) + (uint32_t)(((lane & 7) + 8 * (lane >> 4)) * QS +
                                            16 * (warp & 3) + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
  for (int j = 0; j + 1 < NH; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(sums[j].x), "r"(sums[j].y), "r"(sums[j + 1].x),
                 "r"(sums[j + 1].y)
                 : "memory");
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int t0 = 128 * q;  // the owned half's first token
  const int te = min(p.M - t0, 128);
  const int rbase = tile * RW;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
  const unsigned first_token = threadIdx.x >> 3;
  const unsigned row_group = (threadIdx.x & 7) * 8;
  uint32_t read_addr = smem_u32(qt) + (first_token * QS + row_group) * 2;
  uint64_t write_addr = reinterpret_cast<uint64_t>(out)
      + (((uint64_t)(unsigned)t0 + first_token) * (unsigned)p.N
         + (unsigned)rbase + row_group) * 2;
  const uint64_t write_step = (uint64_t)(unsigned)p.N * 32;
#pragma unroll 4
  for (unsigned tk = first_token; tk < (unsigned)te; tk += 16) {
    uint4 value;
    asm volatile("ld.shared::cta.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "r"(read_addr) : "memory");
    *reinterpret_cast<uint4*>(write_addr) = value;
    read_addr += 16 * QS * 2;
    write_addr += write_step;
#endif
#if BASE == 1 || BASE == 2
  }
}

#endif
// A cluster of S CTAs owns RW <= 64 rows; CTA q of the cluster runs the k chunks [q nch / S, (q + 1) nch / S).
#if BASE == 0 || BASE == 1
template <int NTOK, int RW, int ST, int BC, int S, bool FUSED>
__global__ void __launch_bounds__(FUSED ? 128 : 160, 1) wg5_kernel(const __grid_constant__ CUtensorMap wmap,
                                                    const __grid_constant__ CUtensorMap xmap, const Params p) {
#endif
#if BASE == 1
  static_assert((NTOK == 128 && RW == 64 && ST == 4 && BC == 2 && S == 2 && !FUSED)
             || (NTOK == 256 && RW == 64 && ST == 5 && BC == 1 && S == 2 && FUSED),
                "fixed B36 regular rank-add kernels");
#elif BASE == 2
template <int NTOK, int RW, int ST, int BC, int S, bool FUSED>
__global__ void __launch_bounds__(FUSED ? 128 : 160, 1) wg5_kernel(const __grid_constant__ CUtensorMap wmap,
                                                    const __grid_constant__ CUtensorMap xmap, const Params p,
                                                    const __grid_constant__ CUtensorMap omap0,
                                                    const __grid_constant__ CUtensorMap omap1) {
#endif
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;                            // 8-token groups of the accumulator
  constexpr int kWBytes = BC * RW * 128;                  // BC consecutive k chunks: one TMA box
  constexpr int kWSlot = (kWBytes + 1023) / 1024 * 1024;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  const int q = (int)cluster_rank();
  const int nch = p.K / kChunkK;
  const int c0 = q * nch / S;                  // uneven K split when S does not divide K / 64 (BC = 1 then)
  const int nst = ((q + 1) * nch / S - c0) / BC;
  if (threadIdx.x == (FUSED ? 0 : 128)) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copies first: the stream is bandwidth-bound from its first request on
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      if (nst > 0) {
        const int c = 0;

        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#if BASE == 0 || BASE == 2
        tma_load_2d(smem_u32(sb), &wmap, 0, (tile * nch + c0 + c * BC) * RW, full, pol_w);
  #pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap,
                      (c0 + c * BC + i) * kChunkK, 0, full, pol_x);
#elif BASE == 1
        tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
        wg5_load_x<NTOK, BC>(sb + kWSlot, &xmap, c0 + c * BC, q, full, pol_x);
#endif
      }
    }
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      if constexpr (!FUSED) mbar_init(smem_u32(bars + ST + i), 4);
    }
#if BASE == 1
    // this rank's receive barrier: its owned groups from its S - 1 peers
    mbar_init(smem_u32(bars + 2 * ST), 1);
    mbar_expect_tx(smem_u32(bars + 2 * ST), (uint32_t)((S - 1) * ((q + 1) * NJ / S - q * NJ / S) * 128 * 8));
#elif BASE == 2
      // Each warp receives only the corresponding warp's packets from both peers.
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        mbar_init(smem_u32(bars + 2 * ST + w), 1);
        mbar_expect_tx(smem_u32(bars + 2 * ST + w), (uint32_t)((S - 1) * ((q + 1) * NJ / S - q * NJ / S) * 32 * 8));
      }
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
#if BASE == 1 || BASE == 2
  cluster_arrive_relaxed();  // paired with the wait before the first remote store
#endif
  uint64_t pol_w, pol_x;
  if constexpr (FUSED) {
    if (threadIdx.x == 0) {
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 1; c < ST && c < nst; ++c) {  // stage 0 went out at entry
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#if BASE == 0 || BASE == 2
        tma_load_2d(smem_u32(sb), &wmap, 0, (tile * nch + c0 + c * BC) * RW, full, pol_w);
  #pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap,
                      (c0 + c * BC + i) * kChunkK, 0, full, pol_x);
#elif BASE == 1
        tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
        wg5_load_x<NTOK, BC>(sb + kWSlot, &xmap, c0 + c * BC, q, full, pol_x);
#endif
      }
    }
  } else {
    if (warp == 4) {
      if (lane == 0) {
        uint64_t pol_w, pol_x;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
        for (int c = 1; c < nst; ++c) {  // stage 0 went out at entry
          const int slot = c % ST;
          if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
          const uint32_t full = smem_u32(bars + slot);
          mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
          uint8_t* sb = stages + slot * kStage;
#if BASE == 0 || BASE == 2
          tma_load_2d(smem_u32(sb), &wmap, 0, (tile * nch + c0 + c * BC) * RW, full, pol_w);
#elif BASE == 1
          tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
#endif
  #pragma unroll
          for (int i = 0; i < BC; ++i)
            tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * kChunkK, 0, full, pol_x);
        }
      }
#if BASE == 0
      // barrier.cluster waits for every thread of the cluster, so the producer warp takes part before exiting
#elif BASE == 1 || BASE == 2
      // barrier.cluster: the producer warp arrived at entry and waits before exiting
#endif
      __syncwarp();
#if BASE == 0
      cluster_arrive_relaxed();
#endif
      cluster_wait_acquire();
      return;
    }
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
#if BASE == 0 || BASE == 2
  for (int c = 0; c < nst; ++c) {
#elif BASE == 1
  const int nmain = NTOK == 256 ? nst - kSplitL : nst;  // the split end runs the last kSplitL chunks
  for (int c = 0; c < nmain; ++c) {
#endif
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * kXBox;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wgmma_ss<NTOK>(acc, desc_sw128(sb + i * RW * 128 + k * 32), desc_sw128(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if constexpr (FUSED) {
      // Each warp retires group c-1 before the shared stage is reused.
      const int next = c + ST - 1;
      if (c > 0 && next < nst) {
        // Every consumer warp acknowledges the retired stage before its refill.
        asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
      }
      if (threadIdx.x == 0 && c > 0 && next < nst) {
        const int c = next;
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#if BASE == 0 || BASE == 2
        tma_load_2d(smem_u32(sb), &wmap, 0, (tile * nch + c0 + c * BC) * RW, full, pol_w);
  #pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap,
                      (c0 + c * BC + i) * kChunkK, 0, full, pol_x);
#elif BASE == 1
        tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
        wg5_load_x<NTOK, BC>(sb + kWSlot, &xmap, c0 + c * BC, q, full, pol_x);
#endif
      }
    } else {
      if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
    }
  }
#if BASE == 0 || BASE == 2
  wgmma_wait<0>();
#endif
#if BASE == 2
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
#endif
  // Exchange through L2: rank Q owns token groups [Q NJ / S, (Q + 1) NJ / S), a template range so no load is predicated.
  float4* wst = p.ws + (size_t)tile * S * NJ * 128 + threadIdx.x;
  float* P = reinterpret_cast<float*>(stages);
#if BASE == 0
  if (q == 0) wg5_tail<NTOK, RW, S, 0>(acc, wst, P, p, tile);
#elif BASE == 2
  // the receive slab overlays the ring's tail pad (never read with RW = 64) and the space after it
  const uint32_t recv_u = smem_u32(stages + ST * kStage), recv_bar = smem_u32(bars + 2 * ST + warp);
  if (q == 0) wg5_tail<NTOK, RW, S, 0>(acc, wst, P, p, tile, recv_u, recv_bar, omap0, omap1);
#endif
#if BASE == 0 || BASE == 2
  else if constexpr (S > 1) {
#endif
#if BASE == 0
    if (q == 1) wg5_tail<NTOK, RW, S, 1>(acc, wst, P, p, tile);
#elif BASE == 2
    if (q == 1) wg5_tail<NTOK, RW, S, 1>(acc, wst, P, p, tile, recv_u, recv_bar, omap0, omap1);
#endif
#if BASE == 0 || BASE == 2
    else if constexpr (S > 2) {
#endif
#if BASE == 0
      if (q == 2) wg5_tail<NTOK, RW, S, 2>(acc, wst, P, p, tile);
      else if constexpr (S > 3) wg5_tail<NTOK, RW, S, 3>(acc, wst, P, p, tile);
#elif BASE == 1
  const uint32_t recv_u = smem_u32(stages + ST * kStage + 8192), recv_bar = smem_u32(bars + 2 * ST);
  if constexpr (NTOK == 256) {
    wg5_split_end<NTOK, RW, ST, S>(acc, stages, bars, nst, q, P, p, tile, recv_u, recv_bar);
  } else {
    wgmma_wait<0>();
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    if (q == 0) wg5_tail<NTOK, RW, S, 0>(acc, wst, P, p, tile, recv_u, recv_bar);
    else if constexpr (S > 1) {
      if (q == 1) wg5_tail<NTOK, RW, S, 1>(acc, wst, P, p, tile, recv_u, recv_bar);
      else if constexpr (S > 2) {
        if (q == 2) wg5_tail<NTOK, RW, S, 2>(acc, wst, P, p, tile, recv_u, recv_bar);
        else if constexpr (S > 3) wg5_tail<NTOK, RW, S, 3>(acc, wst, P, p, tile, recv_u, recv_bar);
      }
    }
  }
}

// C447: scalar field encoding only; original P256 MMA calls and addresses remain.
template <int NTOK, int RW, int ST, int BC, int S, bool FUSED>
__device__ __forceinline__ uint64_t c447_p256_desc_sw128(uint32_t saddr) {
  if constexpr (NTOK == 256 && RW == 64 && ST == 5 && BC == 1 && S == 2 && FUSED) {
    uint64_t descriptor;
    asm("{ .reg .b32 lo, hi;\n"
        "and.b32 lo, %1, 0x3ffff;\n"
        "shr.u32 lo, lo, 4;\n"
        "or.b32 lo, lo, 0x10000;\n"
        "mov.b32 hi, 0x40000040;\n"
        "mov.b64 %0, {lo, hi};\n}"
        : "=l"(descriptor) : "r"(saddr));
    return descriptor;
  } else {
    return desc_sw128(saddr);
  }
}

template <int NTOK, int RW, int ST, int S>
__device__ __forceinline__ void c438_wg5_split_end_unsigned(float* acc, uint8_t* stages, uint64_t* bars, int nst, int q, float* P,
                                              const Params& p, int tile, uint32_t recv_u, uint32_t recv_bar) {
  static_assert(NTOK == 256 && RW == 64 && S == 2 && ST > kSplitL, "fixed pooler m256 split end");
  constexpr int kWSlot = RW * 128;
  constexpr int kStage = kWSlot + NTOK * 128;
  constexpr int NH = NTOK / 16;  // 8-token groups per token half
#pragma unroll
  for (int i = 0; i < kSplitL; ++i) {
    const unsigned c = static_cast<unsigned>(nst - kSplitL + i);
    mbar_wait(smem_u32(bars + c % ST), (c / ST) & 1);
  }
  // The transition fence precedes the n256-to-n128 change; no wait sits between the n128 groups.
  wgmma_fence();
#pragma unroll
  for (int i = 0; i < kSplitL; ++i) {
    const uint32_t sb = smem_u32(stages + (static_cast<unsigned>(nst - kSplitL + i) % ST) * kStage);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      wg5_wgmma_ss_n128(acc + 64, c447_p256_desc_sw128<NTOK, RW, ST, 1, S, true>(sb + k * 32), c447_p256_desc_sw128<NTOK, RW, ST, 1, S, true>(sb + kWSlot + 16384 + k * 32));
  }
  wgmma_commit();
#pragma unroll
  for (int i = 0; i < kSplitL; ++i) {
    const uint32_t sb = smem_u32(stages + (static_cast<unsigned>(nst - kSplitL + i) % ST) * kStage);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      wg5_wgmma_ss_n128(acc, c447_p256_desc_sw128<NTOK, RW, ST, 1, S, true>(sb + k * 32), c447_p256_desc_sw128<NTOK, RW, ST, 1, S, true>(sb + kWSlot + k * 32));
  }
  wgmma_commit();
  wgmma_wait<1>();  // the peer half is final; the owned half is still in the tensor pipe
  cluster_wait_acquire();  // pairs the arrive at entry: the peer's receive barrier is initialised
  const uint32_t peer = (uint32_t)(1 - q);
  const uint32_t peer_bar = map_rank(recv_bar, peer);
#pragma unroll
  for (int j = 0; j < NH; ++j)
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                 ::"r"(map_rank(recv_u + (uint32_t)((j * 128 + threadIdx.x) * 8), peer)),
                 "r"(bf2_bits(acc[64 + 4 * j], acc[65 + 4 * j])), "r"(bf2_bits(acc[66 + 4 * j], acc[67 + 4 * j])),
                 "r"(peer_bar) : "memory");
  wgmma_wait<0>();
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  {
    uint32_t done;
    do {
      asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                   : "=r"(done) : "r"(recv_bar) : "memory");
    } while (!done);
  }
  uint2 v[NH];
#pragma unroll
  for (int j = 0; j < NH; ++j)
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v[j].x), "=r"(v[j].y)
                 : "r"(recv_u + (uint32_t)((j * 128 + threadIdx.x) * 8)));
  // Same rounding and pair order as the rank-add tail: owner BF16 plus the peer's BF16 packet.
  uint2 sums[NH];
#pragma unroll
  for (int j = 0; j < NH; ++j) {
    sums[j].x = bf2_add_rn(bf2_bits(acc[4 * j], acc[4 * j + 1]), v[j].x);
    sums[j].y = bf2_add_rn(bf2_bits(acc[4 * j + 2], acc[4 * j + 3]), v[j].y);
  }
  constexpr int QS = 64 + 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __nv_bfloat16* qt = reinterpret_cast<__nv_bfloat16*>(P);
  const uint32_t qa = smem_u32(qt) + (uint32_t)(((lane & 7) + 8 * (lane >> 4)) * QS +
                                            16 * (warp & 3) + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
  for (int j = 0; j + 1 < NH; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(sums[j].x), "r"(sums[j].y), "r"(sums[j + 1].x),
                 "r"(sums[j + 1].y)
                 : "memory");
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int t0 = 128 * q;  // the owned half's first token
  const int te = min(p.M - t0, 128);
  const int rbase = tile * RW;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
  const unsigned first_token = threadIdx.x >> 3;
  const unsigned row_group = (threadIdx.x & 7) * 8;
  uint32_t read_addr = smem_u32(qt) + (first_token * QS + row_group) * 2;
  uint64_t write_addr = reinterpret_cast<uint64_t>(out)
      + (((uint64_t)(unsigned)t0 + first_token) * (unsigned)p.N
         + (unsigned)rbase + row_group) * 2;
  const uint64_t write_step = (uint64_t)(unsigned)p.N * 32;
#pragma unroll 4
  for (unsigned tk = first_token; tk < (unsigned)te; tk += 16) {
    uint4 value;
    asm volatile("ld.shared::cta.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "r"(read_addr) : "memory");
    *reinterpret_cast<uint4*>(write_addr) = value;
    read_addr += 16 * QS * 2;
    write_addr += write_step;
  }
}

template <int NTOK, int RW, int ST, int BC, int S, bool FUSED>
__global__ void __launch_bounds__(FUSED ? 128 : 160, 1) c411_wg5_kernel_aligned(const __grid_constant__ CUtensorMap wmap,
                                                    const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert((NTOK == 128 && RW == 64 && ST == 4 && BC == 2 && S == 2 && !FUSED)
             || (NTOK == 256 && RW == 64 && ST == 5 && BC == 1 && S == 2 && FUSED),
                "fixed B36 regular rank-add kernels");
  extern __shared__ __align__(1024) uint8_t c411_smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;                            // 8-token groups of the accumulator
  constexpr int kWBytes = BC * RW * 128;                  // BC consecutive k chunks: one TMA box
  constexpr int kWSlot = (kWBytes + 1023) / 1024 * 1024;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  uint8_t* smem = c411_smem_raw;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  const int q = (int)cluster_rank();
  const int nch = p.K / kChunkK;
  const int c0 = q * nch / S;                  // uneven K split when S does not divide K / 64 (BC = 1 then)
  const int nst = ((q + 1) * nch / S - c0) / BC;
  if (threadIdx.x == (FUSED ? 0 : 128)) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copies first: the stream is bandwidth-bound from its first request on
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      if (nst > 0) {
        const int c = 0;

        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
        tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
        wg5_load_x<NTOK, BC>(sb + kWSlot, &xmap, c0 + c * BC, q, full, pol_x);
      }
    }
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      if constexpr (!FUSED) mbar_init(smem_u32(bars + ST + i), 4);
    }
    // this rank's receive barrier: its owned groups from its S - 1 peers
    mbar_init(smem_u32(bars + 2 * ST), 1);
    mbar_expect_tx(smem_u32(bars + 2 * ST), (uint32_t)((S - 1) * ((q + 1) * NJ / S - q * NJ / S) * 128 * 8));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_arrive_relaxed();  // paired with the wait before the first remote store
  uint64_t pol_w, pol_x;
  if constexpr (FUSED) {
    if (threadIdx.x == 0) {
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 1; c < ST && c < nst; ++c) {  // stage 0 went out at entry
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
        tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
        wg5_load_x<NTOK, BC>(sb + kWSlot, &xmap, c0 + c * BC, q, full, pol_x);
      }
    }
  } else {
    if (warp == 4) {
      if (lane == 0) {
        uint64_t pol_w, pol_x;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
        for (int c = 1; c < nst; ++c) {  // stage 0 went out at entry
          const int slot = c % ST;
          if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
          const uint32_t full = smem_u32(bars + slot);
          mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
          uint8_t* sb = stages + slot * kStage;
          tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
  #pragma unroll
          for (int i = 0; i < BC; ++i)
            tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * kChunkK, 0, full, pol_x);
        }
      }
      // barrier.cluster: the producer warp arrived at entry and waits before exiting
      __syncwarp();
      cluster_wait_acquire();
      return;
    }
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const int nmain = NTOK == 256 ? nst - kSplitL : nst;  // the split end runs the last kSplitL chunks
  for (int c = 0; c < nmain; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * kXBox;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wgmma_ss<NTOK>(acc, c447_p256_desc_sw128<NTOK, RW, ST, BC, S, FUSED>(sb + i * RW * 128 + k * 32), c447_p256_desc_sw128<NTOK, RW, ST, BC, S, FUSED>(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if constexpr (FUSED) {
      // Each warp retires group c-1 before the shared stage is reused.
      const int next = c + ST - 1;
      if (c > 0 && next < nst) {
        // Every consumer warp acknowledges the retired stage before its refill.
        asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
      }
      if (threadIdx.x == 0 && c > 0 && next < nst) {
        const int c = next;
        const int slot = c % ST;
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
        tma_load_2d(smem_u32(sb), &wmap, 0, (FUSED ? ((c0 + c * BC) * (p.N / RW) + tile) * RW : (tile * nch + c0 + c * BC) * RW), full, pol_w);
        wg5_load_x<NTOK, BC>(sb + kWSlot, &xmap, c0 + c * BC, q, full, pol_x);
      }
    } else {
      if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
    }
  }
  // Exchange through L2: rank Q owns token groups [Q NJ / S, (Q + 1) NJ / S), a template range so no load is predicated.
  float4* wst = p.ws + (size_t)tile * S * NJ * 128 + threadIdx.x;
  float* P = reinterpret_cast<float*>(stages);
  const uint32_t recv_u = smem_u32(stages + ST * kStage + 8192), recv_bar = smem_u32(bars + 2 * ST);
  if constexpr (NTOK == 256) {
    c438_wg5_split_end_unsigned<NTOK, RW, ST, S>(acc, stages, bars, nst, q, P, p, tile, recv_u, recv_bar);
  } else {
    wgmma_wait<0>();
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    if (q == 0) wg5_tail<NTOK, RW, S, 0>(acc, wst, P, p, tile, recv_u, recv_bar);
    else if constexpr (S > 1) {
      if (q == 1) wg5_tail<NTOK, RW, S, 1>(acc, wst, P, p, tile, recv_u, recv_bar);
      else if constexpr (S > 2) {
        if (q == 2) wg5_tail<NTOK, RW, S, 2>(acc, wst, P, p, tile, recv_u, recv_bar);
        else if constexpr (S > 3) wg5_tail<NTOK, RW, S, 3>(acc, wst, P, p, tile, recv_u, recv_bar);
      }
#elif BASE == 2
      if (q == 2) wg5_tail<NTOK, RW, S, 2>(acc, wst, P, p, tile, recv_u, recv_bar, omap0, omap1);
      else if constexpr (S > 3) wg5_tail<NTOK, RW, S, 3>(acc, wst, P, p, tile, recv_u, recv_bar, omap0, omap1);
#endif
    }
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode5() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_map5(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode5()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

template <int NTOK, int RW, int ST, int BC, int S>
static void launch5(const CUtensorMap& wmap, const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr bool FUSED = NTOK > 128;
  auto kern = wg5_kernel<NTOK, RW, ST, BC, S, FUSED>;
  constexpr int kWSlot = (BC * RW * 128 + 1023) / 1024 * 1024;
  constexpr int kStage = kWSlot + BC * NTOK * 128;
  // + 8 KB: the last stage's 64-row A reads may run past its own RW rows.
#if BASE == 0
  const int smem = 2048 + std::max(ST * kStage + 8192, NTOK * 68 * 4);
#elif BASE == 1
  const int smem = 2048 + std::max(ST * kStage + 8192, NTOK * 68 * 4)
                  + (S - 1) * ((NTOK / 8 + S - 1) / S) * 128 * 8;  // + receive slab
#elif BASE == 2
  const int smem = 2048 + std::max(ST * kStage + std::max(8192, (S - 1) * ((NTOK / 8 + S - 1) / S) * 128 * 8),
                                 NTOK * 68 * 4);  // receive slab over the tail pad
#endif
#if BASE == 1 || BASE == 2
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(FUSED ? 128 : 160);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
#endif
#if BASE == 1
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, wmap, xmap, p) == cudaSuccess, "wg5 launch");
}

template <int NTOK, int RW, int ST, int BC, int S>
static void c411_launch5_aligned(const CUtensorMap& wmap, const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr bool FUSED = NTOK > 128;
  auto kern = c411_wg5_kernel_aligned<NTOK, RW, ST, BC, S, FUSED>;
  constexpr int kWSlot = (BC * RW * 128 + 1023) / 1024 * 1024;
  constexpr int kStage = kWSlot + BC * NTOK * 128;
  // + 8 KB: the last stage's 64-row A reads may run past its own RW rows.
  const int smem = 2048 + std::max(ST * kStage + 8192, NTOK * 68 * 4)
                  + (S - 1) * ((NTOK / 8 + S - 1) / S) * 128 * 8;  // + receive slab
#endif
#if BASE == 0 || BASE == 1
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
#elif BASE == 2
  CUtensorMap omap0{}, omap1{};
  if constexpr (S == 3) {
    omap0 = make_map5(p.out, p.M, p.N, 80);
    omap1 = make_map5(p.out, p.M, p.N, 88);
#endif
  }
#if BASE == 0 || BASE == 1
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(FUSED ? 128 : 160);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, wmap, xmap, p) == cudaSuccess, "wg5 launch");
#elif BASE == 2
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, wmap, xmap, p, omap0, omap1) == cudaSuccess, "wg5 launch");
#endif
}

}  // namespace wg5

// wp: packed W [N/RW][K/64][RW][64] bf16 (pack_rows); x [M, K]; ws fp32 workspace; out [M, N] bf16.
torch::Tensor wg5_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t RW, int64_t S, int64_t bc) {
  using namespace wg5;
  const int M = x.size(0);
  const int K = x.size(1);
  int ntok = 16;
  while (ntok < M) ntok *= 2;
  if (M > 128 && M <= 192) ntok = 192;  // a 192-token tile instead of padding to 256
  TORCH_CHECK(M >= 1 && M <= 256 && K % 64 == 0 && N % RW == 0 && (bc == 1 || (K / 64) % (S * bc) == 0), "wg5 shape");
  TORCH_CHECK(ws.numel() >= (int64_t)(N / RW) * S * (ntok / 8) * 128 * 4, "wg5 workspace");
  auto out = torch::empty({M, N}, x.options());
  wg5::Params p;
  p.out = out.data_ptr();
  p.M = M;
  p.N = N;
  p.K = K;
  p.ws = reinterpret_cast<float4*>(ws.data_ptr());
#if BASE == 0 || BASE == 2
  const int xrows = M < ntok ? M : ntok;
  p.xbox_bytes = xrows * 128;
#elif BASE == 1
  // at m193-256 each stage takes x as two 128-row boxes (rows past M are zero-filled, never stored)
  const int xrows = ntok == 256 ? 128 : (M < ntok ? M : ntok);
  p.xbox_bytes = ntok == 256 ? 2 * 128 * 128 : xrows * 128;
  TORCH_CHECK(ntok != 256 || (K / 64) / S >= 5 + wg5::kSplitL, "wg5 split end needs ", 5 + wg5::kSplitL, " stages");
#endif
  const CUtensorMap wmap = make_map5(wp.data_ptr(), (int64_t)N * (K / 64), 64, RW * bc);
  const CUtensorMap xmap = make_map5(x.data_ptr(), M, K, xrows);
  const int grid = N / RW * S;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#if BASE == 1
  if (M == 256 && K >= 896 && ntok == 256 && RW == 64 && S == 2 && bc == 1) {
    c411_launch5_aligned<256, 64, 5, 1, 2>(wmap, xmap, p, grid, st);
    return out;
  }
#endif
#define WG5_CASE(nt, rw, stg, b, s_) \
  if (ntok == nt && RW == rw && bc == b && S == s_) { launch5<nt, rw, stg, b, s_>(wmap, xmap, p, grid, st); return out; }
#if BASE == 0
  WG5_CASE(64, 64, 8, 1, 2) WG5_CASE(64, 64, 8, 1, 3) WG5_CASE(128, 64, 4, 2, 2) WG5_CASE(128, 64, 8, 1, 2) WG5_CASE(128, 64, 8, 1, 3) WG5_CASE(192, 64, 6, 1, 2) WG5_CASE(192, 64, 6, 1, 3) WG5_CASE(256, 64, 5, 1, 2) WG5_CASE(256, 64, 5, 1, 3)
#undef WG5_CASE
#elif BASE == 1
  WG5_CASE(128, 64, 4, 2, 2) WG5_CASE(256, 64, 5, 1, 2)
#undef WG5_CASE
#elif BASE == 2
  WG5_CASE(256, 64, 5, 1, 3) WG5_CASE(256, 64, 5, 1, 2)
#undef WG5_CASE
#endif
  TORCH_CHECK(false, "no wg5 variant: ntok ", ntok, " RW ", RW, " S ", S, " bc ", bc);
#if BASE == 0 || BASE == 2
  return out;
}
#endif
#if BASE == 0

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace skc {


__device__ __forceinline__ uint32_t dec_pair(uint32_t a, uint32_t c, uint32_t EB7) {
  return (a & 0x007F007Fu) | ((a << 8) & 0x80008000u) | (c * 128u + EB7);
}
__device__ __forceinline__ uint4 dec8(uint32_t m0, uint32_t m1, uint32_t e, uint32_t EB7) {
  uint4 a;
  a.x = dec_pair(__byte_perm(m0, 0, 0x7170), e & 0x000F000Fu, EB7);
  a.y = dec_pair(__byte_perm(m0, 0, 0x7372), (e >> 4) & 0x000F000Fu, EB7);
  a.z = dec_pair(__byte_perm(m1, 0, 0x7170), (e >> 8) & 0x000F000Fu, EB7);
  a.w = dec_pair(__byte_perm(m1, 0, 0x7372), (e >> 12) & 0x000F000Fu, EB7);
  return a;
}


__global__ void sk_decode_kernel(const uint4* sm, const uint2* ex, uint32_t eb7, int K32, int total, int K, uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = idx & 31, u = idx >> 5, j = u % K32, rb = u / K32;
  const int g = lane >> 2, t = lane & 3;
  const uint4 s = sm[idx];
  const uint2 e = ex[idx];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8(s.z, s.w, e.y, eb7) : dec8(s.x, s.y, e.x, eb7);
    const int r = 16 * rb + g, k = 32 * j + 8 * t + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r + 8 * (q & 1)) * K + k + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

}  // namespace skc

torch::Tensor skc_decode(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / 16 * (K / 32) * 32);
  const uint32_t eb7 = ((uint32_t)(ebase - 1) << 7) | ((uint32_t)(ebase - 1) << 23);
  skc::sk_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(sm.data_ptr()), reinterpret_cast<const uint2*>(ex.data_ptr()), eb7, (int)(K / 32), total,
      (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skc_decode");
  return out;
}


namespace skq {


// hl12 decode: low bytes l0 / l1, word w (PRMT selector nibbles, signs in their top bits), table T -> bf16 pairs.
__device__ __forceinline__ uint4 dec8(uint32_t l0, uint32_t l1, uint32_t w, uint2 T) {
  const uint32_t h0 = __byte_perm(T.x, T.y, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(T.x, T.y, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


__global__ void sk_decode_kernel(const uint4* sm, const uint2* ex, uint2 eb7, int K32, int total, int K, uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = idx & 31, u = idx >> 5, j = u % K32, rb = u / K32;
  const int g = lane >> 2, t = lane & 3;
  const uint4 s = sm[idx];
  const uint2 e = ex[idx];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8(s.z, s.w, e.y, eb7) : dec8(s.x, s.y, e.x, eb7);
    const int r = 16 * rb + g, k = 32 * j + 8 * t + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r + 8 * (q & 1)) * K + k + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

// prepare-time proof for encode_rows_hl arrays [N/R][K/32][4 R lanes]: lane (g, t) holds row R b + g, k = 32 j + 8 t + 0..7
__global__ void rows_decode_kernel(const uint2* sm, const uint32_t* ex, uint2 eb7, int K32, int L, int total, int K,
                                   uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int l = idx % L, u = idx / L, j = u % K32, b = u / K32;
  const int row = (L / 4) * b + (l >> 2), k = 32 * j + 8 * (l & 3);
  const uint2 s = sm[idx];
  const uint4 d = dec8(s.x, s.y, ex[idx], eb7);
  const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    out[(size_t)row * K + k + 2 * q] = (uint16_t)(v[q] & 0xFFFFu);
    out[(size_t)row * K + k + 2 * q + 1] = (uint16_t)(v[q] >> 16);
  }
}

}  // namespace skq

torch::Tensor skq_decode_main(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / 16 * (K / 32) * 32);
  const uint2 eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  skq::sk_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(sm.data_ptr()), reinterpret_cast<const uint2*>(ex.data_ptr()), eb7, (int)(K / 32), total,
      (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skq_decode_main");
  return out;
}

torch::Tensor skq_decode_rows(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / R * (K / 32) * 4 * R);
  const uint2 eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  skq::rows_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint2*>(sm.data_ptr()), reinterpret_cast<const uint32_t*>(ex.data_ptr()), eb7, (int)(K / 32),
      (int)(4 * R), total, (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skq_decode_rows");
  return out;
}


namespace skr {


// hl12 decode: low bytes l0 / l1, word w (PRMT selector nibbles, signs in their top bits), table T -> bf16 pairs.
__device__ __forceinline__ uint4 dec8(uint32_t l0, uint32_t l1, uint32_t w, uint2 T) {
  const uint32_t h0 = __byte_perm(T.x, T.y, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(T.x, T.y, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


// prepare-time proof for encode_rows_hl arrays [N/R][K/32][4 R lanes]: lane (g, t) holds row R b + g, k = 32 j + 8 t + 0..7
__global__ void rows_decode_kernel(const uint2* sm, const uint32_t* ex, uint2 eb7, int K32, int L, int total, int K,
                                   uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int l = idx % L, u = idx / L, j = u % K32, b = u / K32;
  const int row = (L / 4) * b + (l >> 2), k = 32 * j + 8 * (l & 3);
  const uint2 s = sm[idx];
  const uint4 d = dec8(s.x, s.y, ex[idx], eb7);
  const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    out[(size_t)row * K + k + 2 * q] = (uint16_t)(v[q] & 0xFFFFu);
    out[(size_t)row * K + k + 2 * q + 1] = (uint16_t)(v[q] >> 16);
  }
}

}  // namespace skr

torch::Tensor skr_decode_rows(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / R * (K / 32) * 4 * R);
  const uint2 eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  skr::rows_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint2*>(sm.data_ptr()), reinterpret_cast<const uint32_t*>(ex.data_ptr()), eb7, (int)(K / 32),
      (int)(4 * R), total, (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skr_decode_rows");
  return out;
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace skb {

constexpr int kCW = 16;               // consumer warps
constexpr int kUnit = 768;            // one warp's fragment data per k32 step and row block
constexpr int kSS = 1;           // k32 steps per stage

// 8 weights: low bytes l0 / l1, word w (PRMT selector nibbles, signs in their top bits) -> bf16 pairs.
__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  const uint32_t h0 = __byte_perm(luta, lutb, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(luta, lutb, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


// prepare-time proof: the BF16 bits dec8h hands the MMAs for every weight of a relayout_hl stream, into out [N, K].
__global__ void skb_decode_kernel(const uint8_t* ws, uint32_t luta, uint32_t lutb, int BNb, int WN, int RPW, int T,
                                  int ncta, long long total, int K, uint16_t* out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = (int)(idx & 31);
  const long long unit = idx >> 5;
  const int per = kSS * kCW * RPW;  // units of one CTA in one stage
  const long long stg = unit / ((long long)ncta * per);
  const int rem = (int)(unit % ((long long)ncta * per));
  const int b = rem / per, rem2 = rem % per;
  const int t = (int)stg * kSS + rem2 / (kCW * RPW), w = (rem2 / RPW) % kCW, r = rem2 % RPW;
  const int rb = b * BNb + (w % WN) * RPW + r, j = (w / WN) * T + t;
  const uint8_t* base = ws + unit * kUnit;
  const uint4 s = *reinterpret_cast<const uint4*>(base + lane * 16);
  const uint2 e = *reinterpret_cast<const uint2*>(base + 512 + lane * 8);
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8h(s.z, s.w, e.y, luta, lutb) : dec8h(s.x, s.y, e.x, luta, lutb);
    const int r0 = 16 * rb + g, k0 = 32 * j + 8 * tq + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};  // (r0, k0) (r0 + 8, k0) (r0, k0 + 2) (r0 + 8, k0 + 2), pairs along k
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r0 + 8 * (q & 1)) * K + k0 + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

}  // namespace skb


torch::Tensor skb_decode(torch::Tensor ws, int64_t N, int64_t K, int64_t BNb, int64_t WN, int64_t luta, int64_t lutb) {
  auto out = torch::empty({N, K}, ws.options().dtype(torch::kInt16));
  const int RPW = (int)(BNb / WN);
  const int T = (int)(K / 32 / (skb::kCW / WN));
  const long long total = (long long)(N / (16 * BNb)) * T * skb::kCW * RPW * 32;
  skb::skb_decode_kernel<<<(unsigned)((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(ws.data_ptr()), (uint32_t)luta, (uint32_t)lutb, (int)BNb, (int)WN, RPW, T,
      (int)(N / (16 * BNb)), total, (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skb_decode");
  return out;
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace skbq {

constexpr int kCW = 16;
constexpr int kUnit = 864;

// hl12 decode (as skb::dec8h)
__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  const uint32_t h0 = __byte_perm(luta, lutb, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(luta, lutb, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


__global__ void skbq_decode_kernel(const uint8_t* ws, uint32_t luta, uint32_t lutb, int T, int NBM, long long total, int K,
                                   uint16_t* out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = (int)(idx & 31);
  const long long unit = idx >> 5;
  const int t = (int)(unit / ((long long)NBM * kCW)), rem = (int)(unit % ((long long)NBM * kCW));
  const int b = rem / kCW, w = rem % kCW;
  const int j = w * T + t;
  const uint8_t* base = ws + unit * kUnit;
  const uint4 s = *reinterpret_cast<const uint4*>(base + lane * 16);
  const uint2 e = *reinterpret_cast<const uint2*>(base + 512 + lane * 8);
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8h(s.z, s.w, e.y, luta, lutb) : dec8h(s.x, s.y, e.x, luta, lutb);
    const int r0 = 16 * b + g, k0 = 32 * j + 8 * tq + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r0 + 8 * (q & 1)) * K + k0 + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
  if (lane < 8) {
    const uint2 sx = *reinterpret_cast<const uint2*>(base + 768 + lane * 8);
    const uint32_t cx = *reinterpret_cast<const uint32_t*>(base + 832 + lane * 4);
    const uint4 d = dec8h(sx.x, sx.y, cx, luta, lutb);
    const int row = 16 * NBM + 2 * b + (lane >> 2), k0 = 32 * j + 8 * (lane & 3);
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      out[(size_t)row * K + k0 + 2 * q] = (uint16_t)(v[q] & 0xFFFFu);
      out[(size_t)row * K + k0 + 2 * q + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

}  // namespace skbq


torch::Tensor skbq_decode(torch::Tensor ws, int64_t N, int64_t K, int64_t luta, int64_t lutb) {
  auto out = torch::empty({N, K}, ws.options().dtype(torch::kInt16));
  const int NBM = (int)(N / 18);
  const int T = (int)(K / 32 / skbq::kCW);
  const long long total = (long long)T * NBM * skbq::kCW * 32;
  skbq::skbq_decode_kernel<<<(unsigned)((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(ws.data_ptr()), (uint32_t)luta, (uint32_t)lutb, T, NBM, total, (int)K,
      reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skbq_decode");
#endif
#if BASE == 0 || BASE == 1
  return out;
}

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>


#endif
#if BASE == 0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

namespace rrbulk {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void rr_wgmma_ss_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}

struct Params {
  const void* packed_w;
  float* out;     // [M, N] fp32, zeroed in-kernel
  unsigned* cnt;  // grid arrival counter (monotonic; one launch adds 128)
  int M, N, K;
  int plane_rows;  // packed-W row offset of plane 1
  int xbox_bytes;  // bytes one x box writes (min(M, NTOK) rows x 128)
  int S, T;        // k splits, token tiles; (N / 64) * T * S = 128
  int nchs;        // 64-wide k chunks per split
  int w_first;     // W loads evict_first (no other CTA re-reads them: T == 1)
};

constexpr int kRW = 64;

template <int NTOK>
__device__ __forceinline__ void wgmma_ss(float* acc, uint64_t da, uint64_t db) {
  if constexpr (NTOK == 16) rr_wgmma_ss_n16(acc, da, db);
  if constexpr (NTOK == 32) rr_wgmma_ss_n32(acc, da, db);
  if constexpr (NTOK == 64) rr_wgmma_ss_n64(acc, da, db);
  if constexpr (NTOK == 128) rr_wgmma_ss_n128(acc, da, db);
  if constexpr (NTOK == 256) rr_wgmma_ss_n256(acc, da, db);
}

// warps 0-3: consumer warpgroup; warp 4: TMA producer; warp 5: zero + grid arrival + wait.
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) rrbulk_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int kWBytes = BC * kRW * 128;
  constexpr int kWSlot = PL * kWBytes;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  constexpr int PS = kRW + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[ST], empty[ST], zdone
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bid = blockIdx.x;
  const int ks = bid % p.S;
  const int tt = (bid / p.S) % p.T;
  const int tile = bid / (p.S * p.T);
  const int nch = p.K / 64;
  const int c0 = ks * p.nchs;
  const int nst = p.nchs / BC;
  const uint32_t zdone = smem_u32(bars + 2 * ST);
  if (threadIdx.x == 128) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), 4);
    }
    mbar_init(zdone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {
    // Its own warp: a release by the producer thread would also wait for that thread's in-flight TMA loads.
    const int total4 = p.M * p.N / 4;
    const int per = (total4 + gridDim.x - 1) / gridDim.x;
    const int beg = bid * per, end = min(total4, beg + per);
    float4* o4 = reinterpret_cast<float4*>(p.out);
    for (int i = beg + lane; i < end; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      unsigned old;
      asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt) : "memory");
      const unsigned target = (old / gridDim.x + 1) * gridDim.x;
      unsigned seen;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(p.cnt) : "memory");
      } while ((int)(seen - target) < 0);
      mbar_arrive(zdone);
    }
    return;
  }
  if (warp == 4) {
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 0; c < nst; ++c) {
        const int slot = c % ST;
        if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
        // Static weights already have the same SW128 byte permutation as TMA.
        const uint64_t src = reinterpret_cast<uint64_t>(p.packed_w) +
            (size_t)(tile * nch + c0 + c * BC) * kRW * 128 * PL;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                     " [%0], [%1], %2, [%3], %4;"
                     ::"r"(smem_u32(sb)), "l"(src), "n"(kWSlot), "r"(full), "l"(pol_w) : "memory");
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * 64, tt * NTOK, full, pol_x);
      }
    }
    return;
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int c = 0; c < nst; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * kXBox;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          wgmma_ss<NTOK>(acc, desc_sw128(sb + pl * kWBytes + i * kRW * 128 + k * 32), desc_sw128(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
  }
  wgmma_wait<0>();
  // P[tok][row] in the (dead) ring, then 16-byte reds of 4 consecutive rows
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  float* P = reinterpret_cast<float*>(stages);
  const int r0 = (warp & 3) * 16 + (lane >> 2);
#pragma unroll
  for (int j = 0; j < NTOK / 8; ++j) {
    const int tok = 8 * j + 2 * (lane & 3);
    P[tok * PS + r0] = acc[4 * j + 0];
    P[(tok + 1) * PS + r0] = acc[4 * j + 1];
    P[tok * PS + r0 + 8] = acc[4 * j + 2];
    P[(tok + 1) * PS + r0 + 8] = acc[4 * j + 3];
  }
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int t0 = tt * NTOK;
  const int ntok = min(NTOK, p.M - t0);
  mbar_wait(zdone, 0);
  float* obase = p.out + (size_t)t0 * p.N + tile * kRW;
  for (int i = threadIdx.x; i < ntok * (kRW / 4); i += 128) {
    const int tk = i / (kRW / 4), r = (i - tk * (kRW / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(P + tk * PS + r);
    atomicAdd(reinterpret_cast<float4*>(obase + (size_t)tk * p.N + r), v);
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode_rr() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_map_rr(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode_rr()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

template <int NTOK, int PL, int ST, int BC>
static void launch_rr(const CUtensorMap& wmap, const CUtensorMap& xmap, const Params& p, cudaStream_t stream) {
  auto kern = rrbulk_kernel<NTOK, PL, ST, BC>;
  constexpr int kStage = PL * BC * kRW * 128 + BC * NTOK * 128;
  const int smem = 2048 + std::max(ST * kStage, NTOK * (kRW + 4) * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    int active = 0, device = 0;
    cudaDeviceProp prop;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kern, 192, smem) == cudaSuccess);
    TORCH_CHECK(active * prop.multiProcessorCount >= 128, "counter requires 128 co-resident CTAs");
    configured = true;
  }
  kern<<<128, 192, smem, stream>>>(wmap, xmap, p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "rred launch");
}

}  // namespace rrbulk

// wp: SW128 BF16 [N/64][K/(64*BC)][plane][BC][64][64]; (N / 64) * ceil(M / ntok) * S must be 128.
torch::Tensor rred_bulk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor cnt, int64_t N, int64_t planes, int64_t ntok,
                        int64_t S, int64_t bc) {
  using namespace rrbulk;
  const int M = x.size(0);
  const int K = x.size(1);
  const int T = (M + ntok - 1) / ntok;
  TORCH_CHECK(M >= 1 && K % (64 * S * bc) == 0 && N % 64 == 0 && (N / 64) * T * S == 128, "rred shape");
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  rrbulk::Params p;
  p.packed_w = wp.data_ptr();
  p.out = out.data_ptr<float>();
  p.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr());
  p.M = M;
  p.N = N;
  p.K = K;
  const int64_t rows_per_plane = (int64_t)N * (K / 64);
  p.plane_rows = (int)rows_per_plane;
  const int xrows = M < ntok ? M : (int)ntok;  // no out-of-bounds rows in the x box unless M % ntok != 0
  p.xbox_bytes = xrows * 128;
  p.S = (int)S;
  p.T = T;
  p.nchs = K / 64 / (int)S;
  p.w_first = T == 1;
  const CUtensorMap wmap = make_map_rr(wp.data_ptr(), rows_per_plane * planes, 64, 64 * bc * planes);
  const CUtensorMap xmap = make_map_rr(x.data_ptr(), M, K, xrows);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define RR_CASE(nt, pl, stg, b) \
  if (ntok == nt && planes == pl && bc == b) { launch_rr<nt, pl, stg, b>(wmap, xmap, p, st); return out; }
  RR_CASE(64, 2, 8, 1) RR_CASE(64, 2, 4, 2) RR_CASE(128, 2, 3, 2)
#undef RR_CASE
  TORCH_CHECK(false, "no rred variant: ntok ", ntok, " planes ", planes, " bc ", bc);
  return out;
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>


#endif
"""

_B37_BASE_CUDA = "#define BASE 0\n" + _BASE_LINEAGE_CUDA + "#undef BASE\n"

# The router lineage: d362r (arm 0), d332r (1), folded (2) and a169 (3). Plain lines go to every member; each
# '#if ROUTER == k' block holds whole lines for the members it names. Each part defines ROUTER at its own place in
# B37's translation unit; resolving the arms for k gives part k's text byte for byte.
_ROUTER_LINEAGE_CUDA = r"""#if ROUTER == 3

#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>
#if ROUTER == 3
#include <c10/cuda/CUDAGuard.h>
#include <vector>
#endif

#if ROUTER == 0
// The small (m 5-8) and large (m 65-128) folded schedules in one module.
#elif ROUTER == 1
// Folded mid-m router math and tail on a stage-major raw W stream.
#elif ROUTER == 3
// D229: n8 consumer MMA; retain NT16 storage, stage-major W and all transport.
#endif

#if ROUTER == 0
namespace folded_tma_composition {
#elif ROUTER == 1
namespace router_mid_stage_major_w {
#elif ROUTER == 2
namespace folded {
#elif ROUTER == 3
namespace router_independent_zero {
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
#if ROUTER == 1 || ROUTER == 3
__device__ __forceinline__ void load_w_bulk(uint32_t dst, const uint8_t* src,
                                                uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
#endif
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }


#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
__device__ __forceinline__ void wgmma_ss_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(1));
}

#endif
#if ROUTER == 0

__device__ __forceinline__ void wgmma_ss_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
#elif ROUTER == 1 || ROUTER == 2
__device__ __forceinline__ void wgmma_ss_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
#endif
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
}

#endif
#if ROUTER == 2
__device__ __forceinline__ void wgmma_ss_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
#elif ROUTER == 3
__device__ __forceinline__ void wgmma_ss_n8(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(da), "l"(db), "r"(1));
#endif
#if ROUTER == 2 || ROUTER == 3
}

#endif

struct Params {
#if ROUTER == 1 || ROUTER == 3
  const uint8_t* ws;  // [stage][physical CTA][16384 SW128 bytes]
#endif
  float* out;     // [M, N] fp32, zeroed in-kernel
#if ROUTER == 0 || ROUTER == 2
  unsigned* cnt;  // grid arrival counter (monotonic; one launch adds 128)
#elif ROUTER == 1
  unsigned* cnt;  // 128 private CTA epochs; each owner adds 128 per launch
  unsigned* zc;   // zeroing-CTA done counter (one launch adds 128, so it wraps with cnt)
#elif ROUTER == 3
  unsigned* cnt;  // private 256-credit epoch: 128 compute + 128 zero credits
#endif
  int M, N, K;
  int plane_rows;  // packed-W row offset of plane 1
  int xbox_bytes;  // bytes one x box writes (min(M, NTOK) rows x 128)
  int S, T;        // k splits, token tiles; (N / 32) * T * S = 128
  int nchs;        // 64-wide k chunks per split
  int w_first;     // W loads evict_first (no other CTA re-reads them: T == 1)
};

constexpr int kRW = 64;

template <int NTOK>
__device__ __forceinline__ void wgmma_ss(float* acc, uint64_t da, uint64_t db) {
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
if constexpr (NTOK == 16) wgmma_ss_n16(acc, da, db);
#endif
#if ROUTER == 0
if constexpr (NTOK == 128) wgmma_ss_n128(acc, da, db);
#elif ROUTER == 1 || ROUTER == 2
if constexpr (NTOK == 32) wgmma_ss_n32(acc, da, db);
#endif
#if ROUTER == 2
if constexpr (NTOK == 64) wgmma_ss_n64(acc, da, db);
#elif ROUTER == 3
if constexpr (NTOK == 16) wgmma_ss_n8(acc, da, db);
#endif
}

#if ROUTER == 0 || ROUTER == 2 || ROUTER == 3
// warps 0-3: consumer warpgroup; warp 4: TMA producer; warp 5: zero + grid arrival + wait.
#endif
#if ROUTER == 0
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) folded_tma_composition_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap,
                                                     const __grid_constant__ CUtensorMap omap, const Params p) {
  extern __shared__ __align__(1024) uint8_t d362r_smem_raw[];
#elif ROUTER == 1
// warps 0-3: consumer warpgroup; warp 4: TMA producer; warp 5: private epoch + zero wait.
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) router_mid_stage_major_w_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
#elif ROUTER == 2
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) folded_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap, const Params p) {
#elif ROUTER == 3
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) router_independent_zero_kernel(const __grid_constant__ CUtensorMap xmap,
                                                     const __grid_constant__ CUtensorMap omap, const Params p) {
#endif
#if ROUTER == 2 || ROUTER == 3
  extern __shared__ uint8_t smem_raw[];
#endif
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
  constexpr int NACC = NTOK / 2;
#elif ROUTER == 3
  constexpr int kComputeTokens = 8;  // NTOK remains the original storage width.
  constexpr int NACC = kComputeTokens / 2;
#endif
  constexpr int kWBytes = BC * kRW * 128;
  constexpr int kWSlot = PL * kWBytes;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
#if ROUTER == 0
  uint8_t* smem = d362r_smem_raw;
#elif ROUTER == 1 || ROUTER == 2 || ROUTER == 3
  constexpr int PS = kRW + 4;
#endif
#if ROUTER == 1
  uint8_t* smem = smem_raw;
#elif ROUTER == 2 || ROUTER == 3
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
#endif
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[ST], empty[ST], zdone
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bid = blockIdx.x;
#if ROUTER == 0 || ROUTER == 2
  const int shift_s = __ffs(p.S) - 1;
  const int shift_t = __ffs(p.T) - 1;
#endif
#if ROUTER == 0
  const int ks = NTOK == 128 ? bid >> (7 - shift_s) : bid & (p.S - 1);
#elif ROUTER == 2
  const int ks = bid & (p.S - 1);
#endif
#if ROUTER == 0 || ROUTER == 2
  const int tt = (bid >> shift_s) & (p.T - 1);
#endif
#if ROUTER == 0
  const int tile = NTOK == 128 ? bid & ((128 >> shift_s) - 1) : bid >> (shift_s + shift_t);
#elif ROUTER == 2
  const int tile = bid >> (shift_s + shift_t);
#endif
#if ROUTER == 0 || ROUTER == 2
  const int nch = p.K / 64;
  const int c0 = ks * p.nchs;
  const int nst = p.nchs / BC;
#endif
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
  const uint32_t zdone = smem_u32(bars + 2 * ST);
#endif
#if ROUTER == 1
  if (bid == 128) {  // the zeroing CTA: no loads, so its release is not held by any in-flight copy
#elif ROUTER == 3
  if (bid == 128) {

    const int total4 = p.M * p.N / 4;
#endif
#if ROUTER == 1 || ROUTER == 3
    float4* o4 = reinterpret_cast<float4*>(p.out);
#endif
#if ROUTER == 1
    for (int i = threadIdx.x; i < p.M * p.N / 4; i += blockDim.x) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#elif ROUTER == 3
    for (int i = threadIdx.x; i < total4; i += 192)
      o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
#if ROUTER == 1 || ROUTER == 3
    __syncthreads();
#endif
#if ROUTER == 1
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 128;" ::"l"(p.zc) : "memory");
#elif ROUTER == 3
    if (threadIdx.x == 0)
      asm volatile("red.release.gpu.global.add.u32 [%0], 128;" :: "l"(p.cnt + 128) : "memory");
#endif
#if ROUTER == 1 || ROUTER == 3
    return;
  }
#endif
#if ROUTER == 3
  const uint32_t zdone = smem_u32(bars + 2 * ST);
#endif
  if (threadIdx.x == 128) {
#if ROUTER == 0 || ROUTER == 2
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
#endif
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
#if ROUTER == 0
  if constexpr (NTOK == 128) {
  if (threadIdx.x == 0) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), 4);
    }
    mbar_init(zdone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  } else {
#endif
  if (threadIdx.x == 0) {
    if constexpr (BC == 2 && ST == 4) {
      const uint32_t full0 = smem_u32(bars);
      mbar_init(full0, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      mbar_expect_tx(full0, PL * kWBytes + BC * p.xbox_bytes);
#if ROUTER == 0 || ROUTER == 2
#pragma unroll
      for (int pl = 0; pl < PL; ++pl)
        tma_load_2d(smem_u32(stages + pl * kWBytes), &wmap, 0, (tile * nch + c0) * kRW + pl * p.plane_rows, full0, pol_w);
#elif ROUTER == 1 || ROUTER == 3
      load_w_bulk(smem_u32(stages), p.ws + (size_t)bid * kWSlot,
                  kWSlot, full0, pol_w);
#endif
      for (int i = 0; i < ST; ++i) {
        if (i != 0) mbar_init(smem_u32(bars + i), 1);
        mbar_init(smem_u32(bars + ST + i), 4);
      }
    } else {
      for (int i = 0; i < ST; ++i) {
        mbar_init(smem_u32(bars + i), 1);
        mbar_init(smem_u32(bars + ST + i), 4);
      }
    }
    mbar_init(zdone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if ROUTER == 0
  }
#elif ROUTER == 1 || ROUTER == 3
  const int shift_s = __ffs(p.S) - 1;
  const int shift_t = __ffs(p.T) - 1;
#endif
#if ROUTER == 1
  const int ks = bid & (p.S - 1);
#elif ROUTER == 3
  const int ks = NTOK == 128 ? bid >> (7 - shift_s) : bid & (p.S - 1);
#endif
#if ROUTER == 1 || ROUTER == 3
  const int tt = (bid >> shift_s) & (p.T - 1);
#endif
#if ROUTER == 1
  const int tile = bid >> (shift_s + shift_t);
#elif ROUTER == 3
  const int tile = NTOK == 128 ? bid & ((128 >> shift_s) - 1) : bid >> (shift_s + shift_t);
  const int nch = p.K / 64;
#endif
#if ROUTER == 1 || ROUTER == 3
  const int c0 = ks * p.nchs;
#endif
#if ROUTER == 1
  const int nst = NTOK == 32
      ? static_cast<int>(static_cast<unsigned>(p.nchs) / BC)
      : p.nchs / BC;
#elif ROUTER == 3
  const int nst = p.nchs / BC;
#endif
  __syncthreads();
  if (warp == 5) {
#if ROUTER == 0 || ROUTER == 2
    // Its own warp: a release by the producer thread would also wait for that thread's in-flight TMA loads.
    const int total4 = p.M * p.N / 4;
    const int per = (total4 + 128u - 1) / 128u;
    const int beg = bid * per, end = min(total4, beg + per);
    float4* o4 = reinterpret_cast<float4*>(p.out);
    for (int i = beg + lane; i < end; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
#if ROUTER == 0
    // Publish every zero writer to the asynchronous output proxy.
    asm volatile("fence.proxy.async.global;" ::: "memory");
#elif ROUTER == 3

#endif
#if ROUTER == 0 || ROUTER == 2 || ROUTER == 3
    __syncwarp();
#endif
#if ROUTER == 0 || ROUTER == 2
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // the producer's first copies go out after these zero stores
#elif ROUTER == 1
    // Advance this CTA's private epoch, then acquire the independent zero CTA's release.
#elif ROUTER == 3
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // retain the producer/auxiliary rendezvous
#endif
    if (lane == 0) {
      unsigned old;
#if ROUTER == 0 || ROUTER == 2
      asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p.cnt) : "memory");
      const unsigned target = (old / 128u + 1) * 128u;
#elif ROUTER == 1 || ROUTER == 3
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(old) : "l"(p.cnt + bid) : "memory");
#endif
#if ROUTER == 1
      const unsigned epoch_next = old + 128u;
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p.cnt + bid), "r"(epoch_next) : "memory");
      const unsigned target = (old & ~127u) + 128u;
#elif ROUTER == 3
      const unsigned target = old + 128u;
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p.cnt + bid), "r"(target) : "memory");
#endif
      unsigned seen;
      do {
#if ROUTER == 0 || ROUTER == 2
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(p.cnt) : "memory");
#elif ROUTER == 1
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(p.zc) : "memory");
#elif ROUTER == 3
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(p.cnt + 128) : "memory");
#endif
      } while ((int)(seen - target) < 0);
      mbar_arrive(zdone);
    }
    return;
  }
#if ROUTER == 0
  if constexpr (NTOK == 128) {
#endif
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 3
  if (warp == 4) {
#endif
#if ROUTER == 0
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // after the aux warp's zero stores
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 0; c < nst; ++c) {
        const int slot = c % ST;
        if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          tma_load_2d(smem_u32(sb + pl * kWBytes), &wmap, 0, (tile * nch + c0 + c * BC) * kRW + pl * p.plane_rows, full, pol_w);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * 64, tt * NTOK, full, pol_x);
      }
    }
    return;
  }
  } else {
#endif
#if ROUTER == 0 || ROUTER == 2
  if (warp == 4) {
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // after the aux warp's zero stores
#elif ROUTER == 3
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // retain the original count64 rendezvous
#endif
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 0; c < nst; ++c) {
        const int slot = c % ST;
        if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
        const uint32_t full = smem_u32(bars + slot);
        uint8_t* sb = stages + slot * kStage;
        if constexpr (BC == 2 && ST == 4) {
          if (c != 0) {
            mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
#if ROUTER == 0 || ROUTER == 2
#pragma unroll
            for (int pl = 0; pl < PL; ++pl)
              tma_load_2d(smem_u32(sb + pl * kWBytes), &wmap, 0, (tile * nch + c0 + c * BC) * kRW + pl * p.plane_rows, full, pol_w);
#elif ROUTER == 1 || ROUTER == 3
            load_w_bulk(smem_u32(sb), p.ws + ((size_t)c * 128 + bid) * kWSlot,
                        kWSlot, full, pol_w);
#endif
          }
        } else {
          mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
#if ROUTER == 0 || ROUTER == 2
#pragma unroll
          for (int pl = 0; pl < PL; ++pl)
            tma_load_2d(smem_u32(sb + pl * kWBytes), &wmap, 0, (tile * nch + c0 + c * BC) * kRW + pl * p.plane_rows, full, pol_w);
#elif ROUTER == 1 || ROUTER == 3
          load_w_bulk(smem_u32(sb), p.ws + ((size_t)c * 128 + bid) * kWSlot,
                      kWSlot, full, pol_w);
#endif
        }
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * 64, tt * NTOK, full, pol_x);
      }
    }
    return;
#if ROUTER == 0
  }
#endif
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int c = 0; c < nst; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * kXBox;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          wgmma_ss<NTOK>(acc, desc_sw128(sb + pl * kWBytes + i * kRW * 128 + k * 32), desc_sw128(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
  }
  wgmma_wait<0>();
#if ROUTER == 0
  // The lossless 8hi/8lo row order keeps each pair in one thread; both consumer joins bracket the retired-ring overlay.
#elif ROUTER == 1 || ROUTER == 2
  // P[tok][row] in the (dead) ring, then 16-byte reds of 4 consecutive rows
#elif ROUTER == 3
  // E118: the lossless 8hi/8lo row order keeps each pair in one thread.
  // Both original consumer joins remain around the retired-ring overlay.
#endif
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
#if ROUTER == 0 || ROUTER == 3
  const uint32_t P = smem_u32(stages);
  const int r = 8 * (warp & 3) + (lane >> 2);
#elif ROUTER == 1 || ROUTER == 2
  float* P = reinterpret_cast<float*>(stages);
  const int r0 = (warp & 3) * 16 + (lane >> 2);
#endif
#pragma unroll
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
  for (int j = 0; j < NTOK / 8; ++j) {
#elif ROUTER == 3
  for (int j = 0; j < kComputeTokens / 8; ++j) {
#endif
    const int tok = 8 * j + 2 * (lane & 3);
#if ROUTER == 0 || ROUTER == 3
    const float v0 = acc[4 * j] + acc[4 * j + 2];
    const float v1 = acc[4 * j + 1] + acc[4 * j + 3];
    const uint32_t a0 = P + (uint32_t)(tok * 32 + (r ^ (4 * (tok & 7)))) * 4;
    const uint32_t a1 = P + (uint32_t)((tok + 1) * 32 + (r ^ (4 * ((tok + 1) & 7)))) * 4;
    asm volatile("st.shared.f32 [%0], %2;\n"
                 "st.shared.f32 [%1], %3;"
                 :: "r"(a0), "r"(a1), "f"(v0), "f"(v1) : "memory");
#elif ROUTER == 1 || ROUTER == 2
    P[tok * PS + r0] = acc[4 * j + 0];
    P[(tok + 1) * PS + r0] = acc[4 * j + 1];
    P[tok * PS + r0 + 8] = acc[4 * j + 2];
    P[(tok + 1) * PS + r0 + 8] = acc[4 * j + 3];
#endif
  }
#if ROUTER == 0 || ROUTER == 3
  // Every writer publishes its generic shared stores to the async output path.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
#if ROUTER == 1 || ROUTER == 2
  const int t0 = tt * NTOK;
  const int ntok = min(NTOK, p.M - t0);
#endif
  mbar_wait(zdone, 0);
#if ROUTER == 0 || ROUTER == 3
  if (threadIdx.x == 0) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group"
                 " [%0, {%1, %2}], [%3];"
                 :: "l"(&omap), "r"(tile * 32), "r"(0), "r"(P) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    // Destination additions must complete before this CTA returns, not just reads.
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#elif ROUTER == 1 || ROUTER == 2
  // A rows 0..31 hold hi, rows 32..63 hold lo. Sum in FP32 before the K-split add.
  constexpr int ROWS = 32;
  float* obase = p.out + (size_t)t0 * p.N + tile * ROWS;
#endif
#if ROUTER == 1
  if constexpr (NTOK == 16 || NTOK == 32) {
    const int r = 4 * (threadIdx.x & 7);
#pragma unroll
    for (int q = 0; q < NTOK / 16; ++q) {
      const int tk = (threadIdx.x >> 3) + 16 * q;
      if (tk < ntok) {
        const float4 hi = *reinterpret_cast<const float4*>(P + tk * PS + r);
        const float4 lo = *reinterpret_cast<const float4*>(P + tk * PS + r + ROWS);
        const float4 v = make_float4(hi.x + lo.x, hi.y + lo.y, hi.z + lo.z, hi.w + lo.w);
        atomicAdd(reinterpret_cast<float4*>(obase + (size_t)tk * p.N + r), v);
#elif ROUTER == 3
  }
}
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) router_zero512_kernel(const __grid_constant__ CUtensorMap xmap,
                                                     const __grid_constant__ CUtensorMap omap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int kComputeTokens = 8;  // NTOK remains the original storage width.
  constexpr int NACC = kComputeTokens / 2;
  constexpr int kWBytes = BC * kRW * 128;
  constexpr int kWSlot = PL * kWBytes;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  constexpr int PS = kRW + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[ST], empty[ST], zdone
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bid = blockIdx.x;
  if (bid == 128) {

    constexpr int total4 = 512;
    float4* o4 = reinterpret_cast<float4*>(p.out);
    for (int i = threadIdx.x; i < total4; i += 192)
      o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0)
      asm volatile("red.release.gpu.global.add.u32 [%0], 128;" :: "l"(p.cnt + 128) : "memory");
    return;
  }
  const uint32_t zdone = smem_u32(bars + 2 * ST);
  if (threadIdx.x == 128) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
  if (threadIdx.x == 0) {
    if constexpr (BC == 2 && ST == 4) {
      const uint32_t full0 = smem_u32(bars);
      mbar_init(full0, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      mbar_expect_tx(full0, PL * kWBytes + BC * p.xbox_bytes);
      load_w_bulk(smem_u32(stages), p.ws + (size_t)bid * kWSlot,
                  kWSlot, full0, pol_w);
      for (int i = 0; i < ST; ++i) {
        if (i != 0) mbar_init(smem_u32(bars + i), 1);
        mbar_init(smem_u32(bars + ST + i), 4);
      }
    } else {
      for (int i = 0; i < ST; ++i) {
        mbar_init(smem_u32(bars + i), 1);
        mbar_init(smem_u32(bars + ST + i), 4);
#endif
#if ROUTER == 1 || ROUTER == 3
      }
    }
#endif
#if ROUTER == 1
  } else {
    for (int i = threadIdx.x; i < ntok * (ROWS / 4); i += 128) {
      const int tk = i / (ROWS / 4), r = (i - tk * (ROWS / 4)) * 4;
      const float4 hi = *reinterpret_cast<const float4*>(P + tk * PS + r);
      const float4 lo = *reinterpret_cast<const float4*>(P + tk * PS + r + ROWS);
      const float4 v = make_float4(hi.x + lo.x, hi.y + lo.y, hi.z + lo.z, hi.w + lo.w);
      atomicAdd(reinterpret_cast<float4*>(obase + (size_t)tk * p.N + r), v);
#elif ROUTER == 3
    mbar_init(zdone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int shift_s = __ffs(p.S) - 1;
  const int shift_t = __ffs(p.T) - 1;
  const int ks = NTOK == 128 ? bid >> (7 - shift_s) : bid & (p.S - 1);
  const int tt = (bid >> shift_s) & (p.T - 1);
  const int tile = NTOK == 128 ? bid & ((128 >> shift_s) - 1) : bid >> (shift_s + shift_t);
  const int nch = p.K / 64;
  const int c0 = ks * p.nchs;
  const int nst = p.nchs / BC;
  __syncthreads();
  if (warp == 5) {

    __syncwarp();
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // retain the producer/auxiliary rendezvous
    if (lane == 0) {
      unsigned old;
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(old) : "l"(p.cnt + bid) : "memory");
      const unsigned target = old + 128u;
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p.cnt + bid), "r"(target) : "memory");
      unsigned seen;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(p.cnt + 128) : "memory");
      } while ((int)(seen - target) < 0);
      mbar_arrive(zdone);
#endif
#if ROUTER == 1 || ROUTER == 3
    }
#elif ROUTER == 2
  for (int i = threadIdx.x; i < ntok * (ROWS / 4); i += 128) {
    const int tk = i / (ROWS / 4), r = (i - tk * (ROWS / 4)) * 4;
    const float4 hi = *reinterpret_cast<const float4*>(P + tk * PS + r);
    const float4 lo = *reinterpret_cast<const float4*>(P + tk * PS + r + ROWS);
    const float4 v = make_float4(hi.x + lo.x, hi.y + lo.y, hi.z + lo.z, hi.w + lo.w);
    atomicAdd(reinterpret_cast<float4*>(obase + (size_t)tk * p.N + r), v);
#endif
#if ROUTER == 3
    return;
  }
  if (warp == 4) {
    asm volatile("barrier.cta.sync 2, 64;" ::: "memory");  // retain the original count64 rendezvous
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 0; c < nst; ++c) {
        const int slot = c % ST;
        if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
        const uint32_t full = smem_u32(bars + slot);
        uint8_t* sb = stages + slot * kStage;
        if constexpr (BC == 2 && ST == 4) {
          if (c != 0) {
            mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
            load_w_bulk(smem_u32(sb), p.ws + ((size_t)c * 128 + bid) * kWSlot,
                        kWSlot, full, pol_w);
          }
        } else {
          mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
          load_w_bulk(smem_u32(sb), p.ws + ((size_t)c * 128 + bid) * kWSlot,
                      kWSlot, full, pol_w);
        }
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * 64, tt * NTOK, full, pol_x);
      }
    }
    return;
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int c = 0; c < nst; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * kXBox;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          wgmma_ss<NTOK>(acc, desc_sw128(sb + pl * kWBytes + i * kRW * 128 + k * 32), desc_sw128(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if (c > 0 && lane == 0) mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
  }
  wgmma_wait<0>();
  // E118: the lossless 8hi/8lo row order keeps each pair in one thread.
  // Both original consumer joins remain around the retired-ring overlay.
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const uint32_t P = smem_u32(stages);
  const int r = 8 * (warp & 3) + (lane >> 2);
#pragma unroll
  for (int j = 0; j < kComputeTokens / 8; ++j) {
    const int tok = 8 * j + 2 * (lane & 3);
    const float v0 = acc[4 * j] + acc[4 * j + 2];
    const float v1 = acc[4 * j + 1] + acc[4 * j + 3];
    const uint32_t a0 = P + (uint32_t)(tok * 32 + (r ^ (4 * (tok & 7)))) * 4;
    const uint32_t a1 = P + (uint32_t)((tok + 1) * 32 + (r ^ (4 * ((tok + 1) & 7)))) * 4;
    asm volatile("st.shared.f32 [%0], %2;\n"
                 "st.shared.f32 [%1], %3;"
                 :: "r"(a0), "r"(a1), "f"(v0), "f"(v1) : "memory");
  }
  // Every writer publishes its generic shared stores to the async output path.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  mbar_wait(zdone, 0);
  if (threadIdx.x == 0) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group"
                 " [%0, {%1, %2}], [%3];"
                 :: "l"(&omap), "r"(tile * 32), "r"(0), "r"(P) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    // Destination additions must complete before this CTA returns, not just reads.
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode_rr() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_map_rr(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode_rr()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}


#if ROUTER == 0
// Output tensor map: each call binds its fresh FP32 output.
#elif ROUTER == 3
// Experiment-private D178 output map; each call binds its fresh FP32 output.
#endif
#if ROUTER == 0 || ROUTER == 3
static CUtensorMap make_output_map(const void* ptr, int M, int N) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)N * 4};
  const cuuint32_t box[2] = {32, (cuuint32_t)M};
  const cuuint32_t estr[2] = {1, 1};
  const CUresult result = get_encode_rr()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
      const_cast<void*>(ptr), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS, "D173 output tensor map ", (int)result);
  return map;
}


#endif
#if ROUTER == 0
template <int NTOK, int ST, int BC>
static void launch(const CUtensorMap& wm, const CUtensorMap& xm, const CUtensorMap& om, const Params& p, cudaStream_t stream) {
  auto kern = folded_tma_composition_kernel<NTOK, 1, ST, BC>;
#elif ROUTER == 1
template <int NTOK, int ST, int BC>
static void launch(const CUtensorMap& xm, const Params& p, cudaStream_t stream) {
  auto kern = router_mid_stage_major_w_kernel<NTOK, 1, ST, BC>;
#elif ROUTER == 2
template <int NTOK, int ST, int BC>
static void launch(const CUtensorMap& wm, const CUtensorMap& xm, const Params& p, cudaStream_t stream) {
  auto kern = folded_kernel<NTOK, 1, ST, BC>;
#elif ROUTER == 3
constexpr int kThreads = 192;
constexpr int kDynamicSmem = 2048 + 4 * 2 * (64 + 16) * 128;


static std::vector<int64_t> configure() {
  auto kern = router_independent_zero_kernel<16, 1, 4, 2>;
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kDynamicSmem) == cudaSuccess);
  int active = 0, device = 0;
  cudaDeviceProp prop;
  TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess &&
              cudaGetDeviceProperties(&prop, device) == cudaSuccess);
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kern,
              kThreads, kDynamicSmem) == cudaSuccess);
  auto private_kern = router_zero512_kernel<16, 1, 4, 2>;
  TORCH_CHECK(cudaFuncSetAttribute(private_kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  kDynamicSmem) == cudaSuccess);
  int private_active = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&private_active, private_kern,
              kThreads, kDynamicSmem) == cudaSuccess);
  active = active < private_active ? active : private_active;
  return {active * prop.multiProcessorCount, active, prop.multiProcessorCount};
}

template <int NTOK, int ST, int BC>
static void launch(const CUtensorMap& xm, const CUtensorMap& om, const Params& p, cudaStream_t stream) {
  auto kern = p.M * p.N == 2048 ? router_zero512_kernel<NTOK, 1, ST, BC> : router_independent_zero_kernel<NTOK, 1, ST, BC>;
#endif
  constexpr int stage = BC * (64 + NTOK) * 128;
  constexpr int smem = 2048 + ST * stage;
  static_assert(smem <= 227 * 1024, "folded shared-memory capacity");
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    int active = 0, device = 0;
    cudaDeviceProp prop;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kern, 192, smem) == cudaSuccess);
#endif
#if ROUTER == 0 || ROUTER == 2
    TORCH_CHECK(active * prop.multiProcessorCount >= 128, "folded counter requires 128 co-resident CTAs");
#elif ROUTER == 1
    TORCH_CHECK(active * prop.multiProcessorCount >= 129, "folded counter requires 129 co-resident CTAs");
#endif
#if ROUTER == 0 || ROUTER == 1 || ROUTER == 2
    configured = true;
  }
#endif
#if ROUTER == 0
  kern<<<128, 192, smem, stream>>>(wm, xm, om, p);
#elif ROUTER == 1
  kern<<<129, 192, smem, stream>>>(xm, p);  // CTA 128 zeroes the output
#elif ROUTER == 2
  kern<<<128, 192, smem, stream>>>(wm, xm, p);
#elif ROUTER == 3
  kern<<<129, 192, smem, stream>>>(xm, om, p);
#endif
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "folded launch");
}
#if ROUTER == 0
}  // namespace folded_tma_composition
#elif ROUTER == 1
}  // namespace router_mid_stage_major_w
#elif ROUTER == 2
}  // namespace folded
#elif ROUTER == 3
}  // namespace router_independent_zero
#endif

#if ROUTER == 0
// Packed [N/32][K/64][four groups][hi then lo][8 rows][k 0..63].
torch::Tensor d173_router_tma_sum(torch::Tensor wp, torch::Tensor x, torch::Tensor cnt,
                            int64_t N, int64_t BC, int64_t ST) {
  using namespace folded_tma_composition;
#elif ROUTER == 1
// Packed [stage][N tile][K split][two chunks][hi32 then lo32][k 0..63], per-box SW128.
torch::Tensor d332r_router_mid_sharded_epoch(torch::Tensor wp, torch::Tensor x, torch::Tensor cnt,
                            int64_t N, int64_t BC, int64_t ST) {
  using namespace router_mid_stage_major_w;
#elif ROUTER == 2
// Packed [N/32][K/64][hi rows 0..31 then lo rows 0..31][k 0..63].
torch::Tensor router_folded(torch::Tensor wp, torch::Tensor x, torch::Tensor cnt,
                            int64_t N, int64_t BC, int64_t ST) {
  using namespace folded;
#elif ROUTER == 3

std::vector<int64_t> r8_independent_zero_configure(torch::Tensor wp) {
  const c10::cuda::CUDAGuard device_guard(wp.device());
  return router_independent_zero::configure();
}

// E118 packed [N/32][K/64][four groups][hi then lo][8 rows][k 0..63].
torch::Tensor r8_independent_zero(torch::Tensor wp, torch::Tensor x, torch::Tensor cnt,
                            int64_t N, int64_t BC, int64_t ST) {
  using namespace router_independent_zero;
#endif
  const int M = x.size(0), K = x.size(1);
#if ROUTER == 0
  TORCH_CHECK(((M >= 5 && M <= 8) || (M >= 65 && M <= 128)) && N > 0 && N % 32 == 0 && 128 % (N / 32) == 0,
              "folded row/token shape");
  const int ntok = M <= 8 ? 16 : 128;
#elif ROUTER == 1
  TORCH_CHECK(M >= 9 && M <= 32 && N > 0 && N % 32 == 0 && 128 % (N / 32) == 0,
              "folded row/token shape");
  const int ntok = M <= 16 ? 16 : 32;
#elif ROUTER == 2
  TORCH_CHECK(M >= 1 && M <= 64 && N > 0 && N % 32 == 0 && 128 % (N / 32) == 0,
              "folded row/token shape");
  const int ntok = M <= 16 ? 16 : M <= 32 ? 32 : 64;
#elif ROUTER == 3
  TORCH_CHECK((M >= 5 && M <= 8) && N > 0 && N % 32 == 0 && 128 % (N / 32) == 0,
              "folded row/token shape");
  const int ntok = 16;
#endif
  const int S = 128 / (N / 32);
#if ROUTER == 0 || ROUTER == 3
  TORCH_CHECK(K > 0 && K % (128 * S) == 0 && wp.numel() == 2 * N * K, "folded K/packed shape");
#elif ROUTER == 1 || ROUTER == 2
  TORCH_CHECK(K > 0 && K % (64 * S * BC) == 0 && wp.numel() == 2 * N * K, "folded K/packed shape");
#endif
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  Params p;
#if ROUTER == 1 || ROUTER == 3
  p.ws = reinterpret_cast<const uint8_t*>(wp.data_ptr());
#endif
  p.out = out.data_ptr<float>();
#if ROUTER == 1
  TORCH_CHECK(cnt.numel() >= 129 && cnt.scalar_type() == torch::kInt32, "router private epochs");
#endif
  p.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr());
#if ROUTER == 1
  p.zc = reinterpret_cast<unsigned*>(cnt.data_ptr()) + 128;
#endif
  p.M = M; p.N = N; p.K = K;
  p.plane_rows = 0;
  p.xbox_bytes = M * 128;
  p.S = S; p.T = 1; p.nchs = K / 64 / S; p.w_first = 1;
#if ROUTER == 0 || ROUTER == 2
  const CUtensorMap wm = make_map_rr(wp.data_ptr(), (N / 32) * (K / 64) * 64, 64, 64 * BC);
#endif
  const CUtensorMap xm = make_map_rr(x.data_ptr(), M, K, M);
#if ROUTER == 0 || ROUTER == 3
  const CUtensorMap om = make_output_map(out.data_ptr(), M, N);
#endif
  const auto stream = at::cuda::getCurrentCUDAStream();
#if ROUTER == 0
#define CASE(n,b,s) if (ntok == n && BC == b && ST == s) { launch<n,s,b>(wm,xm,om,p,stream); return out; }
CASE(16,2,4) CASE(128,1,8)
#undef CASE
#elif ROUTER == 1
#define CASE(n,b,s) if (ntok == n && BC == b && ST == s) { launch<n,s,b>(xm,p,stream); return out; }
CASE(16,2,4) CASE(32,2,4)
#undef CASE
#elif ROUTER == 2
#define CASE(n,b,s) if (ntok == n && BC == b && ST == s) { launch<n,s,b>(wm,xm,p,stream); return out; }
CASE(16,1,8) CASE(16,2,4) CASE(16,4,2) CASE(32,1,8) CASE(32,2,4) CASE(32,4,2) CASE(64,1,8) CASE(64,2,4) CASE(64,4,2)
#undef CASE
#elif ROUTER == 3
#define CASE(n,b,s) if (ntok == n && BC == b && ST == s) { launch<n,s,b>(xm,om,p,stream); return out; }
CASE(16,2,4)
#undef CASE
#endif
  TORCH_CHECK(false, "folded configuration");
}
#if ROUTER == 2 || ROUTER == 3

#endif
#if ROUTER == 2
namespace folded {

__device__ __forceinline__ uint4 load_fragment(uint32_t sb, int warp, int lane, int step) {
  const uint32_t a = sb + (16 * warp + (lane >> 2)) * 128 + step * 32 + (lane & 3) * 4;
  const uint32_t a0 = a ^ ((a >> 3) & 0x70u);
  const uint32_t b = a + 1024;
  const uint32_t a1 = b ^ ((b >> 3) & 0x70u);
  const uint32_t c = a + 16;
  const uint32_t a2 = c ^ ((c >> 3) & 0x70u);
  const uint32_t d = a + 1040;
  const uint32_t a3 = d ^ ((d >> 3) & 0x70u);
  uint4 v;
  asm volatile("ld.shared.u32 %0, [%4];\nld.shared.u32 %1, [%5];\n"
               "ld.shared.u32 %2, [%6];\nld.shared.u32 %3, [%7];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3) : "memory");
  return v;
}

__global__ void audit_fragments_kernel(const __grid_constant__ CUtensorMap wm, uint16_t* out) {
  extern __shared__ uint8_t raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~uintptr_t(1023));
  const uint32_t full = smem_u32(smem);
  const uint32_t sb = smem_u32(smem + 1024);
  if (threadIdx.x == 0) {
    mbar_init(full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    mbar_expect_tx(full, 8192);
    tma_load_2d(sb, &wm, 0, blockIdx.x * 64, full, policy);
  }
  mbar_wait(full, 0);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = 16 * warp + (lane >> 2);
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const uint4 a = load_fragment(sb, warp, lane, step);
    const uint32_t words[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
    for (int reg = 0; reg < 4; ++reg) {
      const int r = row + 8 * (reg & 1);
      const int k = step * 16 + 2 * (lane & 3) + 8 * (reg >> 1);
      *reinterpret_cast<uint32_t*>(out + (size_t)blockIdx.x * 4096 + r * 64 + k) = words[reg];
    }
  }
}
}  // namespace folded

torch::Tensor router_folded_audit(torch::Tensor wp) {
  TORCH_CHECK(wp.numel() % 4096 == 0, "fragment audit packed size");
  auto out = torch::empty_like(wp);
  auto wm = folded::make_map_rr(wp.data_ptr(), wp.numel() / 64, 64, 64);
  folded::audit_fragments_kernel<<<wp.numel() / 4096, 128, 10240, at::cuda::getCurrentCUDAStream()>>>(
      wm, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fragment audit launch");
  return out;
}
#endif
"""

_B37_FOLDED_CUDA = "#define ROUTER 2\n" + _ROUTER_LINEAGE_CUDA + "#undef ROUTER\n"

# The reader lineage: the reader part (arm 0) and the parts written from it, lk (1), a167 (2), lq (3), lo8 (4) and lp8
# (5). Plain lines go to every member; each '#if READER == k' block holds whole lines for the members it names. Each
# part defines READER at its own place in B37's translation unit; resolving the arms for k gives part k's text byte
# for byte.
_READER_LINEAGE_CUDA = r"""#if READER == 0 || READER == 1 || READER == 2

#endif
#if READER == 0 || READER == 1
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

#endif
#if READER == 0
namespace wgc_direct_arrivals {
#elif READER == 1
namespace lkw {
constexpr int kBls16Fixed = 128 + 16 * 1408;
#elif READER == 2 || READER == 3 || READER == 4 || READER == 5
using namespace b37_reader::wgc_direct_arrivals;
#endif

#if READER == 0 || READER == 1 || READER == 2 || READER == 3 || READER == 4

#endif
#if READER == 0 || READER == 1
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t bf2_bits(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ uint32_t map_rank(uint32_t saddr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
#elif READER == 5
template <int S, int H, int Q>
__device__ __forceinline__ void qp_bls_tail(float* acc, const Params& p, uint8_t* stages,
                                                uint32_t st_u, uint32_t cd_u, uint64_t* bars,
                                                int tile, int lane, int lt, uint32_t wr_u) {
  __syncwarp();
  constexpr int ST = 5, BC = 4, CW = 64 * 96, kXBox = 8 * 128;
  constexpr int kStage = (BC * kXBox + BC * CW + 16 * 8 + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(2 * 128 * 2 * 4 <= CW && 8 * PS * 4 <= BC * CW,
                "D261 live-part scratch");
#pragma unroll
  for (int part = 0; part < 2; ++part)
    if (part != H) {
      const uint32_t a = wr_u + (uint32_t)(128 + (4 * H + (lt >> 5)) * 1408 + (part * 32 + (lt & 31)) * 8);
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};"
                   ::"r"(a), "f"(acc[2 * part]), "f"(acc[2 * part + 1]) : "memory");
    }
  float v[2] = {0.f, 0.f};
  if constexpr (H < 2) {
    v[0] = acc[2 * H];
    v[1] = acc[2 * H + 1];
  }
  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kNWG * 128 + 96) : "memory");
  if constexpr (H >= 2) {
    return;
  } else {
#pragma unroll
    for (int src = 0; src < 3; ++src) {
      const int source = src < H ? src : src + 1;
      const uint32_t a = wr_u + (uint32_t)(128 + (4 * source + (lt >> 5)) * 1408 + (H * 32 + (lt & 31)) * 8);
      float w0, w1;
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w0), "=f"(w1) : "r"(a));
      v[0] += w0;
      v[1] += w1;
    }
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w) : "r"(cd_u + (uint32_t)lt * 16));
    v[0] += H ? c.z : c.x;
    v[1] += H ? c.w : c.y;
    // Rank1 keeps its seed, then rank0 and (for S3) rank2 in the original order.
    const uint32_t recv_u = cd_u + 8 * 256;
    if constexpr (Q != 1) {
      const uint32_t dst = map_rank(recv_u + (uint32_t)(((H * (S - 1) + (Q < 1 ? Q : Q - 1)) * 128 + lt) * 8), 1);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + H), 1);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                   ::"r"(dst), "f"(v[0]), "f"(v[1]), "r"(rb) : "memory");
      return;
    } else {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + H)) : "memory");
      } while (!done);
#pragma unroll
      for (int src = 0; src < S - 1; ++src) {
        const uint32_t a = recv_u + (uint32_t)(((H * (S - 1) + src) * 128 + lt) * 8);
        float w0, w1;
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w0), "=f"(w1) : "r"(a));
        v[0] += w0;
        v[1] += w1;
      }
      const bool odd = ((lane >> 2) & 1) != 0;
      const int tk = 2 * (lane & 3) + (odd ? 1 : 0);
      const int rr = (lt >> 5) * 16 + (lane >> 2) + 8 * H - (odd ? 1 : 0);
      const float peer = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      if (tk < p.M) {
        const uint32_t pair = odd ? bf2_bits(peer, v[1]) : bf2_bits(v[0], peer);
        *reinterpret_cast<uint32_t*>(reinterpret_cast<__nv_bfloat16*>(p.out)
            + (size_t)tk * p.N + tile * 64 + rr) = pair;
      }
    }
  }
#endif
#if READER == 0 || READER == 1 || READER == 5
}

#endif
#if READER == 0 || READER == 1

__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  const uint32_t h0 = __byte_perm(luta, lutb, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(luta, lutb, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


__device__ __forceinline__ void wgmma_rs_n16(float* d, const uint4& a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}

__device__ __forceinline__ void wgmma_rs_n32(float* d, const uint4& a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}

constexpr int kNWG = 4;  // consumer warpgroups
constexpr int kNCW = 2;

struct Params {
  void* out;  // [M, N] bf16
  int M, N, K;
  const uint8_t* wc;
  float4* ws;
  uint32_t luta, lutb;
  int xbox_bytes;     // min(M, NTOK) rows x 128
  int nchp;
};

template <int NTOK>
__device__ __forceinline__ void wgmma_rs(float* acc, const uint4& a, uint64_t db) {
  if constexpr (NTOK == 16) wgmma_rs_n16(acc, a, db);
  if constexpr (NTOK == 32) wgmma_rs_n32(acc, a, db);
}


// r0 (p even) or r0 + 8 (p odd).
template <int NJ>
__device__ __forceinline__ constexpr int pidx(int p, int i) {
  return NJ >= 4 ? 4 * (p + 4 * (i / 4)) + (i % 4) : 4 * (p >> 1) + 2 * (p & 1) + i;
}


__device__ __forceinline__ void ld_chunk(uint32_t a, uint4& l0, uint4& l1, uint4& wd) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w) : "r"(a));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w) : "r"(a + 512));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wd.x), "=r"(wd.y), "=r"(wd.z), "=r"(wd.w) : "r"(a + 1024));
}
template <bool ByteIndex>
__device__ __forceinline__ uint4 decode67(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  if constexpr (!ByteIndex) return dec8h(l0, l1, w, luta, lutb);
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & 0x87878787u) + luta;
  const uint32_t h1 = (r & 0x87878787u) + luta;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}

template <bool ByteIndex = false>
__device__ __forceinline__ void dec_chunk(uint4* A, const uint4& l0, const uint4& l1, const uint4& wd, uint32_t la, uint32_t lb) {
  A[0] = decode67<ByteIndex>(l0.x, l0.y, wd.x, la, lb);
  A[1] = decode67<ByteIndex>(l0.z, l0.w, wd.y, la, lb);
  A[2] = decode67<ByteIndex>(l1.x, l1.y, wd.z, la, lb);
  A[3] = decode67<ByteIndex>(l1.z, l1.w, wd.w, la, lb);
}


template <int NJ, int S>
__device__ constexpr int wgc_owner(int j) {
  int ow = 0;
  for (int r = 1; r < S; ++r)
    if (r * NJ / S <= j) ow = r;
  return ow;
}


#endif
#if READER == 1
template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void lk_ub_tail(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(128 + (4 * H + (lt >> 5)) * 1408 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 2);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i)
        packet[i] = bf2_bits(acc[pidx<NJ>(pp, 2 * i)], acc[pidx<NJ>(pp, 2 * i + 1)]);
      if constexpr (PF == 4)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(packet[0]), "r"(packet[1]) : "memory");
      else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(packet[0]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;  // the source warpgroup, in F86's order
    const uint32_t a = wr_u + (uint32_t)(128 + (4 * sw + (lt >> 5)) * 1408 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 2);
    float w[PF];
    uint32_t packet[PF / 2];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
    else
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF / 2; ++i) {
      w[2 * i] = __uint_as_float(packet[i] << 16);
      w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) v[i] += w[i];
  }
  constexpr int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    constexpr int ow = wgc_owner<NJ, S>(j);
    constexpr int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if constexpr (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 2), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) packet[i] = bf2_bits(v[2 * i], v[2 * i + 1]);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "r"(packet[0]), "r"(packet[1]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
                     ::"r"(dst), "r"(packet[0]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 2);
      float w[PF];
      uint32_t packet[PF / 2];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
      else
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) {
        w[2 * i] = __uint_as_float(packet[i] << 16);
        w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
      }
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


#pragma unroll
  for (int i = 0; i < PF; ++i) v[i] *= 0.5f;
  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void lk_ub_tail_q(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                           uint64_t* bars, int tile, int lane, int lt, int q, uint32_t wr_u, float* pjb) {
#elif READER == 5
template <int S, int H, int Q>
__device__ __forceinline__ void qp_bls_tail_q(float* acc, const Params& p, uint8_t* stages,
                                                  uint32_t st_u, uint32_t cd_u, uint64_t* bars,
                                                  int tile, int lane, int lt, int q, uint32_t wr_u) {
#endif
#if READER == 1 || READER == 5
  if constexpr (Q + 1 < S) {
    if (q != Q) {
#endif
#if READER == 1
      lk_ub_tail_q<NTOK, ST, BC, S, TR, ES, H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
#elif READER == 5
      qp_bls_tail_q<S, H, Q + 1>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u);
#endif
#if READER == 1 || READER == 5
      return;
    }
  }
#endif
#if READER == 1
  lk_ub_tail<NTOK, ST, BC, S, TR, ES, H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb);
}
__device__ __forceinline__ uint4 bls16_dec8(uint32_t l0, uint32_t l1, uint32_t w, uint32_t m, uint32_t b) {
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & m) + b, h1 = (r & m) + b;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}
__device__ __forceinline__ void bls16_load(uint32_t sb, uint32_t fh, uint32_t fl, uint32_t fo, int lane, uint32_t leq,
                                           uint32_t llt, uint4& l0, uint4& l1, uint2& pq, uint32_t& rw, uint32_t& ow,
                                           uint32_t& wide) {
  uint2 h;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h.x), "=r"(h.y) : "r"(sb + fh));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w) : "r"(sb + fl));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w) : "r"(sb + fl + 512));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(pq.x), "=r"(pq.y) : "r"(sb + fl + 1024 - lane * 8));
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rw) : "r"(sb + fl + 1280 - lane * 12));
  wide = h.x & leq;
  const uint32_t oa = sb + fo + h.y + 4u * (uint32_t)__popc(h.x & llt);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %1, 0;\n@q ld.shared.u32 %0, [%2];\n}" : "+r"(ow) : "r"(wide), "r"(oa));
}
__device__ __forceinline__ void bls16_dec(uint4* A, const uint4& l0, const uint4& l1, const uint2& pq, uint32_t rw,
                                          uint32_t ow, uint32_t wide, uint32_t la, uint32_t lb) {
  const uint32_t w3 = wide ? ow : (pq.y >> 1) + (pq.x >> 2) + (rw << 1);
  const uint32_t m = wide ? 0x87878787u : 0x83838383u, b = wide ? la : lb;
  A[0] = bls16_dec8(l0.x, l0.y, pq.x, m, b);
  A[1] = bls16_dec8(l0.z, l0.w, pq.y, m, b);
  A[2] = bls16_dec8(l1.x, l1.y, rw, m, b);
  A[3] = bls16_dec8(l1.z, l1.w, w3, m, b);
#elif READER == 5
  qp_bls_tail<S, H, Q>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u);
#endif
#if READER == 1 || READER == 5
}

#endif
#if READER == 1
// one B-ls stage: the shared part on the stage barrier, then warpgroup i's warp-chunks and x box on barrier bw + 8 i
template <int BC, int kXBox, int kW>
__device__ __forceinline__ void lk_pc_issue(uint32_t sb, const uint8_t* src, uint32_t full, uint32_t bw, uint32_t xbytes,
                                            const CUtensorMap* xmap, int xc, uint64_t pw, uint64_t px) {
  constexpr int kWC = 4 * 1408;
  mbar_expect_tx(full, 128 + kW - kBls16Fixed);
  bulk_load(sb + BC * kXBox, src, 128, full, pw);
  bulk_load(sb + BC * kXBox + kBls16Fixed, src + kBls16Fixed, kW - kBls16Fixed, full, pw);
#pragma unroll
  for (int i = 0; i < BC; ++i) {
    mbar_expect_tx(bw + 8 * i, kWC + xbytes);
    bulk_load(sb + BC * kXBox + 128 + i * kWC, src + 128 + i * kWC, kWC, bw + 8 * i, pw);
    tma_load_2d(sb + i * kXBox, xmap, xc + i * 64, 0, bw + 8 * i, px);
  }
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lk_ub_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
#elif READER == 2
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) ll_q8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
#elif READER == 3
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP, int DEPTH>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lq_q8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
#endif
#if READER == 2 || READER == 3
  static_assert(NTOK == 8 && ST == 5 && BC == 4 && S == 3 && TR == 64 && ES == 16,
                "D261 fixed Q5-8 NT8 S3 tuple");
#elif READER == 5
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lp8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(NTOK == 8 && ST == 5 && BC == 4 && (S == 2 || S == 3) && TR == 64 && ES == 16,
                "A166 fixed Q/P5-8 NT8 tuple");
#endif
#if READER == 1 || READER == 2 || READER == 3 || READER == 5
  extern __shared__ uint8_t smem_raw[];
#endif
#if READER == 1 || READER == 5
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
#endif
#if READER == 1
  constexpr int NCW = ByteIndex && (S == 1 || S == 2) ? 3 : kNCW;
#endif
#if READER == 1 || READER == 5
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = kBls16Fixed + OVCAP + ES * 8;  // one B-ls stage of the weight stream
#endif
#if READER == 1
  static_assert(NTOK == 32 && BC == 4 && S == 1 && TR == 64 && ByteIndex && OVCAP % 128 == 0, "bf16-149");
  static_assert(kW - kBls16Fixed == OVCAP + ES * 8 && 2 * ST + 3 + 4 * ST <= 128, "lk_uc barriers");
  constexpr int LKW = 2 * ST + 3;  // warpgroup chunk barriers: bars + LKW + 4 * slot + h
#elif READER == 5
  static_assert(S == 2 && ByteIndex && OVCAP % 128 == 0, "S11 P8");
#endif
#if READER == 1 || READER == 5
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
#endif
#if READER == 5
  constexpr bool paced = ST == 5 && BC == 4 && TR == 64 && ES == 16 && ByteIndex && (NTOK == 8 && S == 2);
#endif
#if READER == 1 || READER == 5
  unsigned long long refill_t0;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
#endif
#if READER == 1
      for (int i = 0; i < BC; ++i) mbar_init(smem_u32(bars + LKW + i), 1);
#endif
#if READER == 1 || READER == 5
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
#endif
#if READER == 1
      uint64_t px0;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));
      lk_pc_issue<BC, kXBox, kW>(smem_u32(stages), p.wc + (size_t)blockIdx.x * kW, smem_u32(bars), smem_u32(bars + LKW),
                                 p.xbox_bytes, &xmap, 0, pw0, px0);
#elif READER == 5
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
#endif
#if READER == 1 || READER == 5
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
#endif
#if READER == 1
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
#elif READER == 5
  if constexpr ((S == 2 || S == 3) && BC == 4 && TR == 64 && ES == 16 && NTOK == 8) {
#endif
#if READER == 1 || READER == 5
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
#endif
#if READER == 1
      if (i > 0) {
        mbar_init(smem_u32(bars + i), 1);
        for (int h = 0; h < BC; ++h) mbar_init(smem_u32(bars + LKW + 4 * i + h), 1);
      }
      mbar_init(smem_u32(bars + ST + i), (PW + NCW) * 32);  // all consumer and correction threads
#elif READER == 5
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + 3) * 32);  // all consumer and correction threads
#endif
#if READER == 1 || READER == 5
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

#endif
#if READER == 1
      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
#elif READER == 5
      const int nown = q == 1 ? 2 : 0;
#endif
#if READER == 1 || READER == 5
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
#endif
#if READER == 1
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / ((((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) ? 2 : 1)) : "memory");
#elif READER == 5
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * 2 * 4) : "memory");
#endif
#if READER == 1 || READER == 5
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
#endif
#if READER == 1
    if constexpr (NTOK == 16 || NTOK == 32)
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(refill_t0));
#elif READER == 5
    if constexpr (paced) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(refill_t0));
#endif
#if READER == 1 || READER == 5
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
#endif
#if READER == 1
      if (s > 0)  // stage 0 went out first
        lk_pc_issue<BC, kXBox, kW>(sb, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, full,
                                   smem_u32(bars + LKW + 4 * s), p.xbox_bytes, &xmap, (c0 + s * BC) * 64, pol_w, pol_x);
#elif READER == 5
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
#endif
#if READER == 1 || READER == 5
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
#endif
#if READER == 1
        if constexpr (NTOK == 16 || NTOK == 32) {
          // the 16- and 32-token leaves (pooler m 9-32), where bf16-107 (P16) and bf16-132 (P32) measured savings:
          // a CTA ahead of the 4.6 TB/s aggregate refill rate waits and leaves the DRAM to the others; initial
          // issues unchanged
#elif READER == 5
        if constexpr (paced) {
          // Aggregate packed W bytes: preserve initial issues and bound refill bursts by the measured stream rate.
#endif
#if READER == 1 || READER == 5
          const unsigned long long period = (unsigned long long)gridDim.x * kW / 4600ull;
          unsigned long long now;
#endif
#if READER == 1
          do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          } while (now < refill_t0 + (unsigned long long)(s - 1) * period);
#elif READER == 5
          do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); }
          while (now < refill_t0 + (unsigned long long)(s - 1) * period);
#endif
#if READER == 1 || READER == 5
        }
        const uint32_t full = smem_u32(bars + slot);
#endif
#if READER == 5
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
#endif
#if READER == 1 || READER == 5
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
#endif
#if READER == 1
        lk_pc_issue<BC, kXBox, kW>(sb, wsrc + (size_t)s * gridDim.x * kW, full, smem_u32(bars + LKW + 4 * slot),
                                   p.xbox_bytes, &xmap, (c0 + s * BC) * 64, pol_w, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + NCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (NCW == 3 ? cw == 0 : ((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      if constexpr (NCW == 3) asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      if constexpr (NCW == 3) {
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        for (int i = 0; i < BC; ++i) mbar_wait(smem_u32(bars + LKW + 4 * slot + i), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * kXBox + kW - ES * 8;
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      } else {
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        for (int i = 0; i < BC; ++i) mbar_wait(smem_u32(bars + LKW + 4 * slot + i), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * kXBox + kW - ES * 8 + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#elif READER == 5
// Start the larger weight transfer before issuing the activation boxes.
        bulk_load(sb + BC * kXBox, wsrc + (size_t)s * gridDim.x * kW, kW, full, pol_w);
#endif
#if READER == 1 || READER == 5
#pragma unroll
#endif
#if READER == 1
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  constexpr int nk = 16;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  uint2 pq;
  uint32_t rw, ow = 0, wide, leq, llt;
  const int wch = 4 * h + (warp & 3);  // this warp's B-ls warp-chunk
  const uint32_t fh = (uint32_t)(BC * kXBox + wch * 8), fo = (uint32_t)(BC * kXBox + kBls16Fixed);
  const uint32_t fl = (uint32_t)(BC * kXBox + 128 + wch * 1408 + lane * 16);
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
  mbar_wait(smem_u32(bars), 0);
  mbar_wait(smem_u32(bars + LKW + h), 0);
  bls16_load(st_u, fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide);
  bls16_dec(A0, l0, l1, pq, rw, ow, wide, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        mbar_wait(smem_u32(bars + LKW + 4 * next_slot + h), next_phase); \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
#pragma unroll
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  uint32_t tail0_offset;
  asm volatile("mov.u32 %0, 0;" : "=r"(tail0_offset));
  const uint32_t wr_u = st_u + tail0_offset + (uint32_t)(BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) {
    if (h == 0) lk_ub_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) lk_ub_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) lk_ub_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else lk_ub_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  } else {
    if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode_c() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}
static CUtensorMap make_xmap(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode_c()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
static void lk_launch_ub(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = lk_ub_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex, OVCAP>;
  constexpr int kStage = (BC * NTOK * 128 + kBls16Fixed + OVCAP + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int NCW = kNCW>
__device__ __forceinline__ void lk_qb_tail4(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb, int Q) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(128 + (4 * H + (lt >> 5)) * 1408 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 2);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i)
        packet[i] = bf2_bits(acc[pidx<NJ>(pp, 2 * i)], acc[pidx<NJ>(pp, 2 * i + 1)]);
      if constexpr (PF == 4)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(packet[0]), "r"(packet[1]) : "memory");
      else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(packet[0]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");

  uint32_t peer_sum[PF / 2];
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;
    const uint32_t a = wr_u + (uint32_t)(128 + (4 * sw + (lt >> 5)) * 1408 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 2);
    uint32_t packet[PF / 2];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
    else
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF / 2; ++i) {
      if (src == 0) peer_sum[i] = packet[i];
      else asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(peer_sum[i]) : "r"(peer_sum[i]), "r"(packet[i]));
    }
  }
#pragma unroll
  for (int i = 0; i < PF / 2; ++i) {
    v[2 * i] += __uint_as_float(peer_sum[i] << 16);
    v[2 * i + 1] += __uint_as_float(peer_sum[i] & 0xffff0000u);
  }
  const int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    const int ow = wgc_owner<NJ, S>(j);
    const int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 2), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) packet[i] = bf2_bits(v[2 * i], v[2 * i + 1]);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "r"(packet[0]), "r"(packet[1]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
                     ::"r"(dst), "r"(packet[0]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 2);
      float w[PF];
      uint32_t packet[PF / 2];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
      else
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) {
        w[2 * i] = __uint_as_float(packet[i] << 16);
        w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
      }
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lk_qb_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(S == 3 && BC == 4 && ST == 5 && TR == 64 && ES == 16, "G004 S3 tuple");
  extern __shared__ __align__(1024) uint8_t lk_qb_smem[];
#endif
#if READER == 1 || READER == 2 || READER == 3
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
#endif
#if READER == 1
  constexpr int kW = kBls16Fixed + OVCAP + ES * 8;  // one stage of the weight stream
#elif READER == 2 || READER == 3
  constexpr int kW = kBls16Fixed + OVCAP + ES * 8;  // a B-ls stage
  static_assert(ByteIndex && OVCAP % 128 == 0, "lane l Q8");  // one stage of the weight stream
#endif
#if READER == 1 || READER == 2 || READER == 3
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
#endif
#if READER == 1
  uint8_t* smem = lk_qb_smem;
#elif READER == 2 || READER == 3
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
#endif
#if READER == 1 || READER == 2 || READER == 3
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  // Each physical rank keeps a BC-padded record range, but its real K range is balanced.
  const int nch = p.K / 64;
  const int rank_chunks = nch / S, extra = nch % S;
#endif
#if READER == 1 || READER == 2
  const int c0 = q * rank_chunks + min(q, extra);
  const int nck = rank_chunks + (q < extra ? 1 : 0);
#elif READER == 3
  // lq: rank 1 (the summing rank) takes one chunk from rank 0 (_lq_counts)
  const int n0 = rank_chunks + (0 < extra ? 1 : 0) - 1, n1 = rank_chunks + (1 < extra ? 1 : 0) + 1;
  const int c0 = q == 0 ? 0 : q == 1 ? n0 : n0 + n1;
  const int nck = q == 0 ? n0 : q == 1 ? n1 : rank_chunks + (q < extra ? 1 : 0);
#endif
#if READER == 1 || READER == 2 || READER == 3
  const int nst = (nck + BC - 1) / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + 3) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

#endif
#if READER == 1
      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
#elif READER == 2 || READER == 3
      const int nown = q == 1 ? 2 : 0;
#endif
#if READER == 1 || READER == 2 || READER == 3
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
#endif
#if READER == 1
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / (NTOK == 16 || NTOK == 32 ? 2 : 1)) : "memory");
#elif READER == 2 || READER == 3
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * 2 * 4) : "memory");
#endif
#if READER == 1 || READER == 2 || READER == 3
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
#endif
#if READER == 1
    for (int s = 0; s < (nst < 3 ? nst : 3); ++s) {
#elif READER == 2
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
#elif READER == 3
    for (int s = 0; s < (nst < DEPTH ? nst : DEPTH); ++s) {
#endif
#if READER == 1 || READER == 2 || READER == 3
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      const int live = min(BC, nck - s * BC);
      if (s > 0) {  // stage 0 is full: admission gives every warpgroup at least one real chunk
        mbar_expect_tx(full, live * p.xbox_bytes + (live == BC ? kW : 128 + live * 5632 + OVCAP + ES * 8));
        const uint8_t* src = p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW;
        if (live == BC) {
          bulk_load(sb + BC * kXBox, src, kW, full, pol_w);
        } else {
          bulk_load(sb + BC * kXBox, src, 128 + live * 5632, full, pol_w);
          // Keep escapes outside all four writer-owned reduction chunks.
          bulk_load(sb + BC * kXBox + kBls16Fixed, src + kBls16Fixed, OVCAP + ES * 8, full, pol_w);
        }
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        if (i < live) tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
#endif
#if READER == 1
      int slot = 3, phase = 0;
      mbar_wait(smem_u32(bars), 0);
      for (int s = 3; s < nst; ++s) {
        if (s >= ST) mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
#elif READER == 3
      if constexpr (DEPTH < ST) {  // lq: the rest of the entry ring once stage 0 has landed
        mbar_wait(smem_u32(bars), 0);
        for (int s = DEPTH; s < (nst < ST ? nst : ST); ++s) {
          const uint32_t full = smem_u32(bars + s), sb = st_u + (uint32_t)(s * kStage);
          const int live = min(BC, nck - s * BC);
          mbar_expect_tx(full, live * p.xbox_bytes + (live == BC ? kW : 128 + live * 5632 + OVCAP + ES * 8));
          const uint8_t* src = wsrc + (size_t)s * gridDim.x * kW;
          if (live == BC) {
            bulk_load(sb + BC * kXBox, src, kW, full, pol_w);
          } else {
            bulk_load(sb + BC * kXBox, src, 128 + live * 5632, full, pol_w);
            bulk_load(sb + BC * kXBox + kBls16Fixed, src + kBls16Fixed, OVCAP + ES * 8, full, pol_w);
          }
#pragma unroll
          for (int i = 0; i < BC; ++i)
            if (i < live) tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        }
      }
#endif
#if READER == 2 || READER == 3
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
#endif
#if READER == 1 || READER == 2 || READER == 3
        const uint32_t full = smem_u32(bars + slot);
        const int live = min(BC, nck - s * BC);
        mbar_expect_tx(full, live * p.xbox_bytes + (live == BC ? kW : 128 + live * 5632 + OVCAP + ES * 8));
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        const uint8_t* src = wsrc + (size_t)s * gridDim.x * kW;
        if (live == BC) {
          bulk_load(sb + BC * kXBox, src, kW, full, pol_w);
        } else {
          bulk_load(sb + BC * kXBox, src, 128 + live * 5632, full, pol_w);
          // The fixed escape slab cannot alias an inactive warpgroup's early scratch writes.
          bulk_load(sb + BC * kXBox + kBls16Fixed, src + kBls16Fixed, OVCAP + ES * 8, full, pol_w);
        }
#pragma unroll
        for (int i = 0; i < BC; ++i)
          if (i < live) tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
#elif READER == 5
        for (int i = 0; i < BC; ++i)
          tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
#endif
#if READER == 1 || READER == 2 || READER == 3 || READER == 5
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + 3) {
#endif
#if READER == 1
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


#elif READER == 2 || READER == 3 || READER == 5
      const int cw = warp - PW - 1;  // row % 3 owns each Cd row
#endif
#if READER == 1 || READER == 2 || READER == 3 || READER == 5
      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (cw == 0) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * kXBox + kW - ES * 8;
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      __syncwarp();
#endif
#if READER == 1
      // Cd is complete: arrive on the consumers' reduction barrier
#endif
#if READER == 1 || READER == 5
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 96) : "memory");
#elif READER == 2 || READER == 3
      asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 96) : "memory");
#endif
#if READER == 1 || READER == 2 || READER == 3
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
#endif
#if READER == 1

#endif
#if READER == 1 || READER == 2 || READER == 3
  const int nk = (nck + CS - 1 - hc) / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  uint2 pq;
  uint32_t rw, ow = 0, wide, leq, llt;
  const int wch = 4 * h + (warp & 3);
  const uint32_t fh = BC * kXBox + wch * 8, fo = BC * kXBox + kBls16Fixed, fl = BC * kXBox + 128 + wch * 1408 + lane * 16;
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
  mbar_wait(smem_u32(bars), 0);
  bls16_load(st_u, fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide);
  bls16_dec(A0, l0, l1, pq, rw, ow, wide, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#endif
#if READER == 1
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
#elif READER == 2 || READER == 3
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
#endif
#if READER == 1 || READER == 2 || READER == 3
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#endif
#if READER == 1
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
#elif READER == 2 || READER == 3
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
#endif
#if READER == 1 || READER == 2 || READER == 3
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();
#endif
#if READER == 2 || READER == 3
  asm volatile("bar.sync 3, %0;" ::"n"(kNWG * 128) : "memory");  // every consumer warpgroup is done with the ring
#endif
#if READER == 1 || READER == 2 || READER == 3

#endif
#if READER == 2 || READER == 3
  if (h == 0) wgc_qkv_nt8_tail_q<0, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
  else if (h == 1) wgc_qkv_nt8_tail_q<1, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
  else if (h == 2) wgc_qkv_nt8_tail_q<2, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
  else wgc_qkv_nt8_tail_q<3, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
}
#endif
#if READER == 1 || READER == 2 || READER == 3

#endif
#if READER == 1
  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (NTOK == 16 || NTOK == 32) {
    if (h == 0) lk_qb_tail4<NTOK, ST, BC, S, TR, ES, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
    else if (h == 1) lk_qb_tail4<NTOK, ST, BC, S, TR, ES, 1, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
    else if (h == 2) lk_qb_tail4<NTOK, ST, BC, S, TR, ES, 2, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
    else lk_qb_tail4<NTOK, ST, BC, S, TR, ES, 3, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
  } else {
  if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
static void lk_launch_qb(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = lk_qb_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex, OVCAP>;
  constexpr int kStage = (BC * (NTOK * 128 + 0) + kBls16Fixed + OVCAP + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
#elif READER == 2
template <int OVCAP>
static void ll_launch_q8(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
#elif READER == 3
template <int OVCAP>
static void lq_launch_q8(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
#endif
#if READER == 2 || READER == 3
  constexpr int NTOK = 8, ST = 5, BC = 4, S = 3, TR = 64, ES = 16;
#endif
#if READER == 2
  auto kern = ll_q8_kernel<NTOK, ST, BC, S, TR, ES, true, OVCAP>;
#elif READER == 3
  auto kern = lq_q8_kernel<NTOK, ST, BC, S, TR, ES, true, OVCAP, 3>;
#endif
#if READER == 2 || READER == 3
  constexpr int kStage = (BC * NTOK * 128 + kBls16Fixed + OVCAP + ES * 8 + 1023) / 1024 * 1024;
  const int smem = 2048 + std::max(ST * kStage + NTOK * 256 + (S - 1) * 2048,
                                 NTOK * 68 * 4);
#endif
#if READER == 1 || READER == 2 || READER == 3
  static bool configured = false;
  if (!configured) {
#endif
#if READER == 1
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
#elif READER == 2 || READER == 3
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "A167 original shared memory attribute ", smem);
#endif
#if READER == 1 || READER == 2 || READER == 3
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
#endif
#if READER == 1
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}
#endif
#if READER == 0 || READER == 1
template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_tail(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(H * CW + (lt >> 5) * 1536 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 4);
      if constexpr (PF == 4)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(acc[pidx<NJ>(pp, 0)]), "f"(acc[pidx<NJ>(pp, 1)]),
                     "f"(acc[pidx<NJ>(pp, 2)]), "f"(acc[pidx<NJ>(pp, 3)]) : "memory");
      else
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(a), "f"(acc[pidx<NJ>(pp, 0)]), "f"(acc[pidx<NJ>(pp, 1)]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;  // the source warpgroup, in F86's order
    const uint32_t a = wr_u + (uint32_t)(sw * CW + (lt >> 5) * 1536 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 4);
    float w[PF];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]) : "r"(a));
    else
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w[0]), "=f"(w[1]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF; ++i) v[i] += w[i];
  }
  constexpr int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    constexpr int ow = wgc_owner<NJ, S>(j);
    constexpr int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if constexpr (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 4), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     ::"r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "f"(v[0]), "f"(v[1]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 4);
      float w[PF];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]) : "r"(a));
      else
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w[0]), "=f"(w[1]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
#elif READER == 2 || READER == 3
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "A167 launch");
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 3
}
#endif
#if READER == 0 || READER == 2

#endif
#if READER == 0 || READER == 1
template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_tail_q(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                           uint64_t* bars, int tile, int lane, int lt, int q, uint32_t wr_u, float* pjb) {
  if constexpr (Q + 1 < S) {
    if (q != Q) {
      wgc_tail_q<NTOK, ST, BC, S, TR, ES, H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      return;
    }
  }
  wgc_tail<NTOK, ST, BC, S, TR, ES, H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb);
}
#endif
#if READER == 0


template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_s3_g111_tail(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(H * CW + (lt >> 5) * 1536 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 2);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i)
        packet[i] = bf2_bits(acc[pidx<NJ>(pp, 2 * i)], acc[pidx<NJ>(pp, 2 * i + 1)]);
      if constexpr (PF == 4)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(packet[0]), "r"(packet[1]) : "memory");
      else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(packet[0]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");

  uint32_t peer_sum[PF / 2];
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;
    const uint32_t a = wr_u + (uint32_t)(sw * CW + (lt >> 5) * 1536 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 2);
    uint32_t packet[PF / 2];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
    else
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF / 2; ++i) {
      if (src == 0) peer_sum[i] = packet[i];
      else asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(peer_sum[i]) : "r"(peer_sum[i]), "r"(packet[i]));
    }
  }
#pragma unroll
  for (int i = 0; i < PF / 2; ++i) {
    v[2 * i] += __uint_as_float(peer_sum[i] << 16);
    v[2 * i + 1] += __uint_as_float(peer_sum[i] & 0xffff0000u);
  }
  constexpr int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    constexpr int ow = wgc_owner<NJ, S>(j);
    constexpr int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if constexpr (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 2), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) packet[i] = bf2_bits(v[2 * i], v[2 * i + 1]);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "r"(packet[0]), "r"(packet[1]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
                     ::"r"(dst), "r"(packet[0]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 2);
      float w[PF];
      uint32_t packet[PF / 2];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
      else
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) {
        w[2 * i] = __uint_as_float(packet[i] << 16);
        w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
      }
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_s3_g111_tail_q(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                           uint64_t* bars, int tile, int lane, int lt, int q, uint32_t wr_u, float* pjb) {
  if constexpr (Q + 1 < S) {
    if (q != Q) {
      wgc_s3_g111_tail_q<NTOK, ST, BC, S, TR, ES, H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      return;
    }
  }
  wgc_s3_g111_tail<NTOK, ST, BC, S, TR, ES, H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb);
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc_s3_balanced_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(S == 3 && BC == 4 && ST == 5 && TR == 64 && ES == 16, "G004 S3 tuple");
  extern __shared__ __align__(1024) uint8_t f216_wgc_s3_balanced_kernel_smem[];
#elif READER == 2
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) ll_o8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p,
    const uint8_t* correction_footers) {
#elif READER == 4
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int DEPTH>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lo8_o8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p,
    const uint8_t* correction_footers) {
#endif
#if READER == 2 || READER == 4
  static_assert(NTOK == 8 && ST == 5 && BC == 4 && S == 1 && TR == 64 && ES == 16,
                "D128 fixed NT8 short-stream tuple");
  extern __shared__ __align__(1024) uint8_t f216_a173_o8_split_readiness_kernel_smem[];
#endif
#if READER == 0 || READER == 2 || READER == 4
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
#endif
#if READER == 2 || READER == 4
  constexpr int kRec = 1024 + 16 * 1408;  // a B-ls record
  static_assert(ByteIndex, "lane l O8");
#endif
#if READER == 0 || READER == 2 || READER == 4
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
#endif
#if READER == 0
  uint8_t* smem = f216_wgc_s3_balanced_kernel_smem;
#elif READER == 2 || READER == 4
  uint8_t* smem = f216_a173_o8_split_readiness_kernel_smem;
#endif
#if READER == 0 || READER == 2 || READER == 4
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
#endif
#if READER == 0
      mbar_init(smem_u32(bars), 1);
#elif READER == 2 || READER == 4
      if constexpr (ByteIndex) {
      for (int c = 0; c < BC; ++c) mbar_init(smem_u32(bars + 16 + c), 1);
#endif
#if READER == 0 || READER == 2 || READER == 4
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
#endif
#if READER == 0
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  // Each physical rank keeps a BC-padded record range, but its real K range is balanced.
  const int nch = p.K / 64;
  const int rank_chunks = nch / S, extra = nch % S;
  const int c0 = q * rank_chunks + min(q, extra);
  const int nck = rank_chunks + (q < extra ? 1 : 0);
  const int nst = (nck + BC - 1) / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + 3) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / (NTOK == 16 || NTOK == 32 ? 2 : 1)) : "memory");
#elif READER == 2 || READER == 4
      for (int c = 0; c < BC; ++c) {
        const int wb = 4 * 1408;
        mbar_expect_tx(smem_u32(bars + 16 + c), wb);
        bulk_load(smem_u32(stages) + BC * kXBox + c * CW, p.wc + (size_t)blockIdx.x * kRec + 1024 + c * wb, wb,
                  smem_u32(bars + 16 + c), pw0);
#endif
#if READER == 0 || READER == 2 || READER == 4
      }
#endif
#if READER == 0
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      const int live = min(BC, nck - s * BC);
      if (s > 0) {  // stage 0 is full: admission gives every warpgroup at least one real chunk
        mbar_expect_tx(full, live * (p.xbox_bytes + CW) + ES * 8);
        const uint8_t* src = p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW;
        if (live == BC) {
          bulk_load(sb + BC * kXBox, src, kW, full, pol_w);
        } else {
          bulk_load(sb + BC * kXBox, src, live * CW, full, pol_w);
          // Keep escapes outside all four writer-owned reduction chunks.
          bulk_load(sb + BC * (kXBox + CW), src + BC * CW, ES * 8, full, pol_w);
        }
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        if (i < live) tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
        const uint32_t full = smem_u32(bars + slot);
        const int live = min(BC, nck - s * BC);
        mbar_expect_tx(full, live * (p.xbox_bytes + CW) + ES * 8);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        const uint8_t* src = wsrc + (size_t)s * gridDim.x * kW;
        if (live == BC) {
          bulk_load(sb + BC * kXBox, src, kW, full, pol_w);
        } else {
          bulk_load(sb + BC * kXBox, src, live * CW, full, pol_w);
          // The fixed escape slab cannot alias an inactive warpgroup's early scratch writes.
          bulk_load(sb + BC * (kXBox + CW), src + BC * CW, ES * 8, full, pol_w);
        }
#pragma unroll
        for (int i = 0; i < BC; ++i)
          if (i < live) tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + 3) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (cw == 0) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * (kXBox + CW);
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 96) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;

  const int nk = (nck + CS - 1 - hc) / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (NTOK == 16 || NTOK == 32) {
    if (h == 0) wgc_s3_g111_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_s3_g111_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_s3_g111_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_s3_g111_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  } else {
  if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
}


template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_e277_p32_tail(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(H * CW + (lt >> 5) * 1536 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 2);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i)
        packet[i] = bf2_bits(acc[pidx<NJ>(pp, 2 * i)], acc[pidx<NJ>(pp, 2 * i + 1)]);
      if constexpr (PF == 4)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(packet[0]), "r"(packet[1]) : "memory");
      else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(packet[0]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;  // the source warpgroup, in F86's order
    const uint32_t a = wr_u + (uint32_t)(sw * CW + (lt >> 5) * 1536 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 2);
    float w[PF];
    uint32_t packet[PF / 2];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
    else
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF / 2; ++i) {
      w[2 * i] = __uint_as_float(packet[i] << 16);
      w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) v[i] += w[i];
  }
  constexpr int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    constexpr int ow = wgc_owner<NJ, S>(j);
    constexpr int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if constexpr (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 2), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) packet[i] = bf2_bits(v[2 * i], v[2 * i + 1]);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "r"(packet[0]), "r"(packet[1]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
                     ::"r"(dst), "r"(packet[0]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 2);
      float w[PF];
      uint32_t packet[PF / 2];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
      else
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) {
        w[2 * i] = __uint_as_float(packet[i] << 16);
        w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
      }
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_e277_p32_tail_q(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                           uint64_t* bars, int tile, int lane, int lt, int q, uint32_t wr_u, float* pjb) {
  if constexpr (Q + 1 < S) {
    if (q != Q) {
      wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      return;
    }
  }
  wgc_e277_p32_tail<NTOK, ST, BC, S, TR, ES, H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb);
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc70_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int NCW = ByteIndex && (S == 1 || S == 2) ? 3 : kNCW;
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  constexpr bool paced = ST == 5 && BC == 4 && TR == 64 && ES == 16 && ByteIndex && (NTOK == 32 && S == 1);
  unsigned long long refill_t0;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
#elif READER == 2 || READER == 4
      } else {
      mbar_init(smem_u32(bars), 2);
#endif
#if READER == 0 || READER == 2 || READER == 4
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
#endif
#if READER == 0
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
#elif READER == 2 || READER == 4
      mbar_expect_tx(smem_u32(bars), kW);
#endif
#if READER == 0 || READER == 2 || READER == 4
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
#endif
#if READER == 0
      if constexpr (S == 1) {
        uint64_t px0;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(stages) + i * kXBox, &xmap, i * 64, 0, smem_u32(bars), px0);
#endif
#if READER == 0 || READER == 2 || READER == 4
      }
#endif
#if READER == 0
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + NCW) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / ((((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) ? 2 : 1)) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    if constexpr (paced) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(refill_t0));
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        if (S > 1 || s > 0)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
        if constexpr (paced) {
          // Aggregate packed W bytes: preserve initial issues and bound refill bursts by the measured stream rate.
          const unsigned long long period = (unsigned long long)gridDim.x * kW / 4600ull;
          unsigned long long now;
          do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); }
          while (now < refill_t0 + (unsigned long long)(s - 1) * period);
        }
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
// Start the larger weight transfer before issuing the activation boxes.
        bulk_load(sb + BC * kXBox, wsrc + (size_t)s * gridDim.x * kW, kW, full, pol_w);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + NCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (NCW == 3 ? cw == 0 : ((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      if constexpr (NCW == 3) asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      if constexpr (NCW == 3) {
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * (kXBox + CW);
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      } else {
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * (kXBox + CW) + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  const int nk = nck / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) {
    if (h == 0) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  } else {
    if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc70_u16p_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int NCW = ByteIndex && (S == 1 || S == 2) ? 3 : kNCW;
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  constexpr bool paced = ST == 5 && BC == 4 && TR == 64 && ES == 16 && ByteIndex && (NTOK == 16 && S == 1);
  unsigned long long refill_t0;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
      if constexpr (S == 1) {
        uint64_t px0;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(stages) + i * kXBox, &xmap, i * 64, 0, smem_u32(bars), px0);
      }
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + NCW) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / ((((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) ? 2 : 1)) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    if constexpr (paced) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(refill_t0));
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        if (S > 1 || s > 0)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
        if constexpr (paced) {
          // Aggregate packed W bytes: preserve initial issues and bound refill bursts by the measured stream rate.
          const unsigned long long period = (unsigned long long)gridDim.x * kW / 4600ull;
          unsigned long long now;
          do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); }
          while (now < refill_t0 + (unsigned long long)(s - 1) * period);
        }
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
// Start the larger weight transfer before issuing the activation boxes.
        bulk_load(sb + BC * kXBox, wsrc + (size_t)s * gridDim.x * kW, kW, full, pol_w);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + NCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (NCW == 3 ? cw == 0 : ((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      if constexpr (NCW == 3) asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      if constexpr (NCW == 3) {
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * (kXBox + CW);
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      } else {
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * (kXBox + CW) + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  const int nk = nck / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) {
    if (h == 0) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  } else {
    if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc70_mid_pu_tail0_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int NCW = ByteIndex && (S == 1 || S == 2) ? 3 : kNCW;
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  unsigned long long refill_t0;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
      if constexpr (S == 1) {
        uint64_t px0;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(stages) + i * kXBox, &xmap, i * 64, 0, smem_u32(bars), px0);
      }
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + NCW) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / ((((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) ? 2 : 1)) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    if constexpr (NTOK == 16 || NTOK == 32)
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(refill_t0));
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        if (S > 1 || s > 0)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
        if constexpr (NTOK == 16 || NTOK == 32) {
          // the 16- and 32-token leaves (pooler m 9-32), where bf16-107 (P16) and bf16-132 (P32) measured savings:
          // a CTA ahead of the 4.6 TB/s aggregate refill rate waits and leaves the DRAM to the others; initial
          // issues unchanged
          const unsigned long long period = (unsigned long long)gridDim.x * kW / 4600ull;
          unsigned long long now;
          do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          } while (now < refill_t0 + (unsigned long long)(s - 1) * period);
        }
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
// Start the larger weight transfer before issuing the activation boxes.
        bulk_load(sb + BC * kXBox, wsrc + (size_t)s * gridDim.x * kW, kW, full, pol_w);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + NCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (NCW == 3 ? cw == 0 : ((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      if constexpr (NCW == 3) asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      if constexpr (NCW == 3) {
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * (kXBox + CW);
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      } else {
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * (kXBox + CW) + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  const int nk = nck / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  uint32_t tail0_offset;
  asm volatile("mov.u32 %0, 0;" : "=r"(tail0_offset));
  const uint32_t wr_u = st_u + tail0_offset + (uint32_t)(BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) {
    if (h == 0) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_e277_p32_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  } else {
    if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
}


template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc_short_nt16_restore_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(NTOK == 16 && ST == 5 && BC == 4 && S == 1 && TR == 64 && ES == 16 && !ByteIndex,
                "D199 fixed NT16 short-stream tuple");
#elif READER == 1
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lk_ob_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(NTOK == 32 && ST == 5 && BC == 4 && S == 1 && TR == 64 && ES == 16,
                "D203 fixed NT32 short-stream tuple");
#endif
#if READER == 0 || READER == 1
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
#endif
#if READER == 0
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp >= PW + 1 && warp <= PW + kNCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * (kXBox + CW) + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 32 * kNCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  const int nk = nck / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
}


__device__ __forceinline__ void wgc_short_nt8_mma(float* d, const uint4& a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}

// D128: two live float2 parts, with the original four-way sum order.
template <int H, int NCW = kNCW>
__device__ __forceinline__ void wgc_short_nt8_tail(float* acc, const Params& p, uint8_t* stages,
                                                  uint32_t st_u, uint32_t cd_u, int tile, int lane, int lt) {
  __syncwarp();
  constexpr int BC = 4, CW = 64 * 96, kXBox = 8 * 128;
  constexpr int kStage = (BC * kXBox + BC * CW + 16 * 8 + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(2 * 128 * 2 * 4 <= CW && 8 * PS * 4 <= BC * CW, "D136 source-owned scratch");
  const uint32_t red_u = st_u + (uint32_t)(BC * kXBox);
#pragma unroll
  for (int part = 0; part < 2; ++part)
    if (part != H) {
      const uint32_t a = red_u + (uint32_t)(H * CW + (lt >> 5) * 1536 + (part * 32 + (lt & 31)) * 2 * 4);
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};"
                   ::"r"(a), "f"(acc[2 * part]), "f"(acc[2 * part + 1]) : "memory");
    }
  float v[2] = {0.f, 0.f};
  if constexpr (H < 2) {
    v[0] = acc[2 * H];
    v[1] = acc[2 * H + 1];
  }
  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128) : "memory");
  if constexpr (H >= 2) {

    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    return;
  } else {
#pragma unroll
    for (int src = 0; src < 3; ++src) {
      const int source = src < H ? src : src + 1;
      const uint32_t a = red_u + (uint32_t)(source * CW + (lt >> 5) * 1536 + (H * 32 + (lt & 31)) * 2 * 4);
      float w0, w1;
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w0), "=f"(w1) : "r"(a));
      v[0] += w0;
      v[1] += w1;
    }
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w) : "r"(cd_u + (uint32_t)lt * 16));
    v[0] += H ? c.z : c.x;
    v[1] += H ? c.w : c.y;
    const int r0 = (lt >> 5) * 16 + (lane >> 2), tl = 2 * (lane & 3);
    const int rr = r0 + 8 * H;
    float* P = reinterpret_cast<float*>(stages + kStage + BC * kXBox);
    P[tl * PS + rr] = v[0];
    P[(tl + 1) * PS + rr] = v[1];
    asm volatile("barrier.sync 4, 256;" ::: "memory");
    if constexpr (H == 1) return;
    if (lt < 64) {
      const int tk = lt / 8, g = lt % 8;
      if (tk < p.M) {
        const float4 a = *reinterpret_cast<const float4*>(P + tk * PS + g * 8);
        const float4 b = *reinterpret_cast<const float4*>(P + tk * PS + g * 8 + 4);
        uint4 o;
        o.x = bf2_bits(a.x, a.y);
        o.y = bf2_bits(a.z, a.w);
        o.z = bf2_bits(b.x, b.y);
        o.w = bf2_bits(b.z, b.w);
        *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * 64 + g * 8) = o;
      }
    }
  }
}

template <int NTOK, int ST, int BC, int S, int TR, int ES>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc_short_nt8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(NTOK == 8 && ST == 5 && BC == 4 && S == 1 && TR == 64 && ES == 16,
                "D128 fixed NT8 short-stream tuple");
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
#endif
#if READER == 0 || READER == 2 || READER == 4
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int nck = (q + 1) * nch / S - c0;  // a multiple of BC (host check)
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
#endif
#if READER == 0
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
#elif READER == 2 || READER == 4
      if constexpr (ByteIndex) {
      if (i > 0)  // E278: W chunk barriers 16 + 4 s + c
        for (int c = 0; c < BC; ++c) mbar_init(smem_u32(bars + 16 + i * BC + c), 1);
      } else {
      if (i > 0) mbar_init(smem_u32(bars + i), 2);
      }
      mbar_init(smem_u32(bars + ST + i), 1);
#endif
#if READER == 0 || READER == 2 || READER == 4
    }
#endif
#if READER == 2 || READER == 4
    mbar_init(smem_u32(bars + 2 * ST + 3), 1);
#endif
#if READER == 0 || READER == 2 || READER == 4
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
#endif
#if READER == 2 || READER == 4
    const uint32_t corr_u = st0 + ST * kStage + NTOK * 256;
    const uint32_t corr_bar = smem_u32(bars + 2 * ST + 3);
    const uint32_t footer_bytes = nst * ES * 8;
    mbar_expect_tx(corr_bar, footer_bytes);
    bulk_load(corr_u, correction_footers + (size_t)blockIdx.x * footer_bytes, footer_bytes, corr_bar, pol_w);
#endif
#if READER == 0 || READER == 2
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
#endif
#if READER == 0
      const uint32_t full = smem_u32(bars + s);
#elif READER == 4
    for (int s = 0; s < (nst < DEPTH ? nst : DEPTH); ++s) {
#endif
#if READER == 2 || READER == 4
      if constexpr (ByteIndex) {
      const uint32_t xready = smem_u32(bars + ST + s);
#endif
#if READER == 0 || READER == 2
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
#endif
#if READER == 0
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp >= PW + 1 && warp <= PW + kNCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * (kXBox + CW) + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      __syncwarp();
      asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * kNCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  const int nk = nck / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  }

  wgmma_wait<0>();


  if (h == 0) wgc_short_nt8_tail<0>(acc, p, stages, st_u, cd_u, tile, lane, lt);
  else if (h == 1) wgc_short_nt8_tail<1>(acc, p, stages, st_u, cd_u, tile, lane, lt);
  else if (h == 2) wgc_short_nt8_tail<2>(acc, p, stages, st_u, cd_u, tile, lane, lt);
  else wgc_short_nt8_tail<3>(acc, p, stages, st_u, cd_u, tile, lane, lt);
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode_c() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_xmap(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode_c()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
static void launchc_s3_balanced(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = wgc_s3_balanced_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
static void launchc_mid_p_tail0(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = wgc70_mid_pu_tail0_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
static void launchc_u16p(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = wgc70_u16p_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
static void launchc(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = wgc70_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}

template <int NTOK, int ST, int BC, int S, int TR, int ES>
static void launchc_mode(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  if constexpr (NTOK == 16 && ST == 5 && BC == 4 && S == 1 && TR == 64 && ES == 16) {
    if (p.M >= 9 && p.N == 8192 && p.K == 4096 && p.nchp == 64 && grid == 128 && p.lutb == 0xffffffffu) {
      launchc_u16p<NTOK, ST, BC, S, TR, ES, true>(xmap, p, grid, stream);  // bf16-164: unpooler m 9-16
      return;
    }
  }
  if constexpr ((NTOK == 16 || NTOK == 32) && ST == 5 && BC == 4 &&
                S == 2 && TR == 64 && ES == 16) {
    if (p.N == 4096 && p.K == 8192 && p.nchp == 128 && grid == 128 && p.lutb == 0xffffffffu) {
      launchc_mid_p_tail0<NTOK, ST, BC, S, TR, ES, true>(xmap, p, grid, stream);
      return;
    }
  }
  if constexpr ((S == 1 || S == 2 || S == 3) && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    if (p.lutb == 0xffffffffu) {
      launchc<NTOK, ST, BC, S, TR, ES, true>(xmap, p, grid, stream);
      return;
    }
  }
  launchc<NTOK, ST, BC, S, TR, ES, false>(xmap, p, grid, stream);
}


// D261: retain the NT16 live-token owner and ordered FP32 reductions at NT8.
template <int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_qkv_nt8_tail(float* acc, const Params& p, uint8_t* stages,
                                                uint32_t st_u, uint32_t cd_u, uint64_t* bars,
                                                int tile, int lane, int lt) {
  constexpr int ST = 5, BC = 4, CW = 64 * 96, kXBox = 8 * 128;
  constexpr int kStage = (BC * kXBox + BC * CW + 16 * 8 + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(6 * 128 * 2 * 4 <= BC * CW && 8 * PS * 4 <= BC * CW,
                "D261 live-part scratch");
  const uint32_t red_u = st_u + (uint32_t)(BC * kXBox);
#pragma unroll
  for (int part = 0; part < 2; ++part)
    if (part != H) {
      const uint32_t a = red_u + (uint32_t)(((part * 3 + (H < part ? H : H - 1)) * 128 + lt) * 8);
      asm volatile("st.shared.v2.f32 [%0], {%1, %2};"
                   ::"r"(a), "f"(acc[2 * part]), "f"(acc[2 * part + 1]) : "memory");
    }
  float v[2] = {0.f, 0.f};
  if constexpr (H < 2) {
    v[0] = acc[2 * H];
    v[1] = acc[2 * H + 1];
  }
  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128) : "memory");
  if constexpr (H >= 2) {
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    return;
  } else {
#pragma unroll
    for (int src = 0; src < 3; ++src) {
      const uint32_t a = red_u + (uint32_t)(((H * 3 + src) * 128 + lt) * 8);
      float w0, w1;
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w0), "=f"(w1) : "r"(a));
      v[0] += w0;
      v[1] += w1;
    }
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w) : "r"(cd_u + (uint32_t)lt * 16));
    v[0] += H ? c.z : c.x;
    v[1] += H ? c.w : c.y;
    // NT16's live j0 owner is rank1. Retain its seed and rank0-then-rank2 additions.
    const uint32_t recv_u = cd_u + 8 * 256;
    if constexpr (Q != 1) {
      const uint32_t dst = map_rank(recv_u + (uint32_t)(((H * 2 + (Q < 1 ? Q : Q - 1)) * 128 + lt) * 8), 1);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + H), 1);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                   ::"r"(dst), "f"(v[0]), "f"(v[1]), "r"(rb) : "memory");
      return;
    } else {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + H)) : "memory");
      } while (!done);
#pragma unroll
      for (int src = 0; src < 2; ++src) {
        const uint32_t a = recv_u + (uint32_t)(((H * 2 + src) * 128 + lt) * 8);
        float w0, w1;
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w0), "=f"(w1) : "r"(a));
        v[0] += w0;
        v[1] += w1;
      }
      const int r0 = (lt >> 5) * 16 + (lane >> 2), tl = 2 * (lane & 3);
      const int rr = r0 + 8 * H;
      float* P = reinterpret_cast<float*>(stages + kStage + BC * kXBox);
      P[tl * PS + rr] = v[0];
      P[(tl + 1) * PS + rr] = v[1];
      asm volatile("barrier.sync 4, 256;" ::: "memory");
      if constexpr (H == 1) return;
      if (lt < 64) {
        const int tk = lt / 8, g = lt % 8;
        if (tk < p.M) {
          const float4 a = *reinterpret_cast<const float4*>(P + tk * PS + g * 8);
          const float4 b = *reinterpret_cast<const float4*>(P + tk * PS + g * 8 + 4);
          uint4 o;
          o.x = bf2_bits(a.x, a.y);
          o.y = bf2_bits(a.z, a.w);
          o.z = bf2_bits(b.x, b.y);
          o.w = bf2_bits(b.z, b.w);
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * 64 + g * 8) = o;
        }
      }
    }
  }
}

template <int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_qkv_nt8_tail_q(float* acc, const Params& p, uint8_t* stages,
                                                  uint32_t st_u, uint32_t cd_u, uint64_t* bars,
                                                  int tile, int lane, int lt, int q) {
  if constexpr (Q + 1 < 3) {
    if (q != Q) {
      wgc_qkv_nt8_tail_q<H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
      return;
    }
  }
  wgc_qkv_nt8_tail<H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt);
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc_qkv_nt8_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(NTOK == 8 && ST == 5 && BC == 4 && S == 3 && TR == 64 && ES == 16,
                "D261 fixed Q5-8 NT8 S3 tuple");
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && NTOK == 8) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + kNCW) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = q == 1 ? 2 : 0;
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * 2 * 4) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
// Start the larger weight transfer before issuing the activation boxes.
        bulk_load(sb + BC * kXBox, wsrc + (size_t)s * gridDim.x * kW, kW, full, pol_w);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + kNCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * (kXBox + CW) + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      __syncwarp();
      asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * kNCW) : "memory");
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  const int nk = nck / CS;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  mbar_wait(smem_u32(bars), 0);
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();
  asm volatile("bar.sync 3, %0;" ::"n"(kNWG * 128) : "memory");  // every consumer warpgroup is done with the ring

  if (h == 0) wgc_qkv_nt8_tail_q<0, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
  else if (h == 1) wgc_qkv_nt8_tail_q<1, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
  else if (h == 2) wgc_qkv_nt8_tail_q<2, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
  else wgc_qkv_nt8_tail_q<3, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q);
}

template <bool ByteIndex>
static void launchc_qkv_nt8(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr int NTOK = 8, ST = 5, BC = 4, S = 3, TR = 64, ES = 16;
  auto kern = wgc_qkv_nt8_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}

static void launchc_short_nt16_restore(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr int NTOK = 16, ST = 5, BC = 4, S = 1, TR = 64, ES = 16;
  auto kern = wgc_short_nt16_restore_kernel<NTOK, ST, BC, S, TR, ES, false>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}


static void launchc_short_nt8(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr int NTOK = 8, ST = 5, BC = 4, S = 1, TR = 64, ES = 16;
  auto kern = wgc_short_nt8_kernel<NTOK, ST, BC, S, TR, ES>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
}

}  // namespace wgc_direct_arrivals


torch::Tensor wgc_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t lutb,
                       int64_t S, int64_t bc, int64_t TR, int64_t es) {
  using namespace wgc_direct_arrivals;
  const int M = x.size(0);
  const int K = x.size(1);
  int ntok = 16;
  while (ntok < M) ntok *= 2;
  if (M > 128 && M <= 192) ntok = 192;

  const int64_t blk = (int64_t)(N / TR) * S * (bc * TR * 96 + es * 8);
  const int nchp = (int)(wc.numel() / blk) * (int)(S * bc);
  TORCH_CHECK(M >= 1 && M <= 256 && K % 64 == 0 && N % TR == 0 && TR == 64 && bc % wgc_direct_arrivals::kNWG == 0, "wgc_direct_arrivals shape");
  TORCH_CHECK(wc.numel() % blk == 0 && nchp >= K / 64 && nchp - K / 64 < S * bc, "wgc_direct_arrivals stream size");
  TORCH_CHECK(ws.numel() >= (int64_t)N * S * (ntok / 8) * 128 * 4 / 64, "wgc_direct_arrivals workspace");
  auto out = torch::empty({M, N}, x.options());
  wgc_direct_arrivals::Params p;
  p.out = out.data_ptr();
  p.M = M;
  p.N = N;
  p.K = K;
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.ws = reinterpret_cast<float4*>(ws.data_ptr());
  p.luta = (uint32_t)luta;
  p.lutb = (uint32_t)lutb;
  const int xrows = M < ntok ? M : ntok;
  p.xbox_bytes = xrows * 128;
  p.nchp = nchp;
  const CUtensorMap xmap = make_xmap(x.data_ptr(), M, K, xrows);
  const int grid = N / TR * S;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // D261: exact F67 Q5-8 domain/configuration; existing pack admissions remain upstream.
  if (M >= 5 && M <= 8 && ntok == 16 && bc == 4 && S == 3 && TR == 64 && es == 16) {
    if (p.lutb == 0xffffffffu) launchc_qkv_nt8<true>(xmap, p, grid, st);
    else launchc_qkv_nt8<false>(xmap, p, grid, st);
    return out;
  }
  if (M >= 1 && M <= 8 && ntok == 16 && bc == 4 && S == 1 && TR == 64 && es == 16 && p.nchp > 0 && p.nchp <= 20) {
    launchc_short_nt8(xmap, p, grid, st);
    return out;
  }
  if (M >= 9 && M <= 16 && ntok == 16 && bc == 4 && S == 1 && TR == 64 && es == 16 && p.nchp > 0 && p.nchp <= 20 && p.lutb != 0xffffffffu) {
    launchc_short_nt16_restore(xmap, p, grid, st);
    return out;
  }
#define WGC_CASE(nt, stg, b, s_, tr, e_) \
  if (ntok == nt && bc == b && S == s_ && TR == tr && es == e_) { launchc_mode<nt, stg, b, s_, tr, e_>(xmap, p, grid, st); return out; }
  WGC_CASE(16, 5, 4, 1, 64, 16) WGC_CASE(16, 5, 4, 2, 64, 16) WGC_CASE(16, 5, 4, 3, 64, 16) WGC_CASE(32, 5, 4, 1, 64, 16) WGC_CASE(32, 5, 4, 2, 64, 16) WGC_CASE(32, 5, 4, 3, 64, 16)
#undef WGC_CASE
  TORCH_CHECK(false, "no wgc_direct_arrivals variant: ntok ", ntok, " S ", S, " bc ", bc, " TR ", TR, " ES ", es);
  return out;
}


torch::Tensor wgc_s3_balanced_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N,
                                    int64_t luta, int64_t lutb) {
  using namespace wgc_direct_arrivals;
  constexpr int S = 3, BC = 4, TR = 64, ES = 16, ST = 5;
#elif READER == 3
// wc: lq's B-ls records (108 CTAs x 11 stages, ll's layout); x [M, 8192] bf16, M 5-8; out [M, 2304]
torch::Tensor lq_gemm(torch::Tensor wc, torch::Tensor x, int64_t luta, int64_t nbase4) {
#endif
#if READER == 0 || READER == 3
  const int M = x.size(0), K = x.size(1);
#endif
#if READER == 0
  TORCH_CHECK(M >= 9 && M <= 32 && K >= S * BC * 64 && K % 64 == 0 && N > 0 && N % TR == 0,
              "G004 balanced S3 shape");
  const int ntok = M <= 16 ? 16 : 32;
  const int nchp = (K / 64 + S * BC - 1) / (S * BC) * (S * BC);
  const int64_t bytes = (int64_t)(N / TR) * S * (nchp / (S * BC)) * (BC * TR * 96 + ES * 8);
  TORCH_CHECK(wc.numel() == bytes, "G004 balanced S3 stream size");
  TORCH_CHECK(ws.numel() >= (int64_t)N * S * (ntok / 8) * 128 * 4 / TR, "G004 workspace");
  auto out = torch::empty({M, N}, x.options());
#elif READER == 3
  TORCH_CHECK(M >= 5 && M <= 8 && K == 8192 && wc.numel() == 108 * 11 * (kBls16Fixed + 896 + 128), "lane l lq");
  auto out = torch::empty({M, 2304}, x.options());
#endif
#if READER == 0 || READER == 3
  Params p;
  p.out = out.data_ptr();
#endif
#if READER == 0
  p.M = M; p.N = (int)N; p.K = K;
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.ws = reinterpret_cast<float4*>(ws.data_ptr());
  p.luta = (uint32_t)luta; p.lutb = (uint32_t)lutb;
  p.xbox_bytes = M * 128;
  p.nchp = nchp;
  const CUtensorMap xmap = make_xmap(x.data_ptr(), M, K, M);
  const int grid = (int)(N / TR) * S;
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (ntok == 16) {
    if (p.lutb == 0xffffffffu) launchc_s3_balanced<16, ST, BC, S, TR, ES, true>(xmap, p, grid, stream);
    else launchc_s3_balanced<16, ST, BC, S, TR, ES, false>(xmap, p, grid, stream);
  } else {
    if (p.lutb == 0xffffffffu) launchc_s3_balanced<32, ST, BC, S, TR, ES, true>(xmap, p, grid, stream);
    else launchc_s3_balanced<32, ST, BC, S, TR, ES, false>(xmap, p, grid, stream);
  }
  return out;
}


namespace wgc_direct_arrivals {

__global__ void wgc_decode_kernel(const uint8_t* wc, uint32_t la, uint32_t lb, int N, int K, int TR, int S, int BC, int ES,
                                  uint16_t* out) {
  const int NH = TR / 64, nch = K / 64, ncta = N / TR * S, nst = nch / (S * BC);
  const long long total = (long long)nst * ncta * BC * NH * 128;
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = (int)(idx & 31);
  long long r_ = idx >> 5;
  const int wsl = (int)(r_ % (NH * 4));
  r_ /= NH * 4;
  const int i = (int)(r_ % BC);
  r_ /= BC;
  const int b = (int)(r_ % ncta);
  const int s = (int)(r_ / ncta);
  const size_t kW = (size_t)BC * TR * 96 + ES * 8;
  const uint8_t* base = wc + ((size_t)s * ncta + b) * kW + (size_t)i * TR * 96 + wsl * 1536 + lane * 16;
  const uint4 l0 = *reinterpret_cast<const uint4*>(base);
  const uint4 l1 = *reinterpret_cast<const uint4*>(base + 512);
  const uint4 wd = *reinterpret_cast<const uint4*>(base + 1024);
  uint4 A[4];
  dec_chunk(A, l0, l1, wd, la, lb);
  const int tile = b / S, q = b % S;
  const int chunk = q * (nch / S) + s * BC + i;
  const int hh = wsl >> 2, w4 = wsl & 3, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const uint32_t rg[4] = {A[st].x, A[st].y, A[st].z, A[st].w};
#pragma unroll
    for (int reg = 0; reg < 4; ++reg)
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int row = tile * TR + 64 * hh + 16 * w4 + g + 8 * (reg % 2);
        const int col = 64 * chunk + 16 * st + 2 * t + 8 * (reg / 2) + sub;
        out[(size_t)row * K + col] = (uint16_t)(rg[reg] >> (16 * sub));
      }
  }
}
}  // namespace wgc_direct_arrivals

torch::Tensor wgc_decode(torch::Tensor wc, int64_t N, int64_t K, int64_t TR, int64_t S, int64_t bc, int64_t es,
                         int64_t luta, int64_t lutb) {
  auto out = torch::empty({N, K}, torch::dtype(torch::kInt16).device(wc.device()));
  const long long total = (K / 64) / (S * bc) * (N / TR * S) * bc * (TR / 64) * 128;
  wgc_direct_arrivals::wgc_decode_kernel<<<(unsigned)((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(wc.data_ptr()), (uint32_t)luta, (uint32_t)lutb, (int)N, (int)K, (int)TR, (int)S,
      (int)bc, (int)es, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "wgc_direct_arrivals decode launch");
  return out;
}


namespace wgc_direct_arrivals {

template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void h_b300_tail(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb) {
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && 12 * 128 * PF * 4 <= BC * CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = st_u + (uint32_t)(BC * kXBox + ((pp * 3 + (H < pp ? H : H - 1)) * 128 + lt) * PF * 4);
      if constexpr (PF == 4)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(acc[pidx<NJ>(pp, 0)]), "f"(acc[pidx<NJ>(pp, 1)]),
                     "f"(acc[pidx<NJ>(pp, 2)]), "f"(acc[pidx<NJ>(pp, 3)]) : "memory");
      else
        asm volatile("st.shared.v2.f32 [%0], {%1, %2};" ::"r"(a), "f"(acc[pidx<NJ>(pp, 0)]), "f"(acc[pidx<NJ>(pp, 1)]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128) : "memory");
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;  // the source warpgroup, in F86's order
    const uint32_t a = st_u + (uint32_t)(BC * kXBox + ((H * 3 + src) * 128 + lt) * PF * 4);
    float w[PF];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]) : "r"(a));
    else
      asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w[0]), "=f"(w[1]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF; ++i) v[i] += w[i];
  }
  constexpr int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    constexpr int ow = wgc_owner<NJ, S>(j);
    constexpr int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if constexpr (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 4), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     ::"r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "f"(v[0]), "f"(v[1]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 4);
      float w[PF];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]) : "r"(a));
      else
        asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];" : "=f"(w[0]), "=f"(w[1]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void h_b300_tail_q(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                           uint64_t* bars, int tile, int lane, int lt, int q, uint32_t wr_u, float* pjb) {
  if constexpr (Q + 1 < S) {
    if (q != Q) {
      h_b300_tail_q<NTOK, ST, BC, S, TR, ES, H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      return;
    }
  }
  h_b300_tail<NTOK, ST, BC, S, TR, ES, H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb);
}


}

namespace wgc_direct_arrivals {
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) lj_o4_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  static_assert(NTOK == 16 && ST == 5 && BC == 4 && S == 1 && TR == 64 && ES == 16,
                "D199 fixed NT16 short-stream tuple");
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;  // one stage of the weight stream
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
#elif READER == 1
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024 + 1024;
  constexpr int kRec = 1152 + 4 * 5632;
#endif
#if READER == 0 || READER == 1
  constexpr int PS = 64 + 4;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      for (int c = 0; c < BC; ++c) mbar_init(smem_u32(bars + 16 + c), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      for (int c = 0; c < BC; ++c) {  // stage 0's W chunks
#endif
#if READER == 0
        mbar_expect_tx(smem_u32(bars + 16 + c), CW);
        bulk_load(smem_u32(stages) + BC * kXBox + c * CW, p.wc + (size_t)blockIdx.x * kW + c * CW, CW,
                  smem_u32(bars + 16 + c), pw0);
#elif READER == 1
        mbar_expect_tx(smem_u32(bars + 16 + c), 5632);
        bulk_load(smem_u32(stages) + BC * kXBox + c * CW, p.wc + (size_t)blockIdx.x * kRec + 1152 + c * 5632, 5632,
                  smem_u32(bars + 16 + c), pw0);
#endif
#if READER == 0 || READER == 1
      }
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = BC; i < BC * ST; ++i) mbar_init(smem_u32(bars + 16 + i), 1);
    for (int i = 0; i < ST; ++i) mbar_init(smem_u32(bars + 40 + i), 1);
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
#endif
#if READER == 0
      mbar_expect_tx(smem_u32(bars + 40 + s), BC * p.xbox_bytes + ES * 8);
      bulk_load(st0 + (uint32_t)(s * kStage) + BC * (kXBox + CW),
                p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW + BC * CW, ES * 8, smem_u32(bars + 40 + s), pol_w);
#elif READER == 1
      mbar_expect_tx(smem_u32(bars + 40 + s), BC * p.xbox_bytes + 1152);
      bulk_load(st0 + (uint32_t)(s * kStage) + BC * (kXBox + CW),
                p.wc + ((size_t)s * gridDim.x + blockIdx.x) * kRec, 1152, smem_u32(bars + 40 + s), pol_w);
#endif
#if READER == 0 || READER == 1
    }
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
#endif
#if READER == 0 || READER == 1 || READER == 4
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
#endif
#if READER == 2 || READER == 4
      mbar_expect_tx(xready, BC * p.xbox_bytes + 1024);
      const uint8_t* src = p.wc + (size_t)(s * gridDim.x + blockIdx.x) * kRec;
      bulk_load(sb + BC * (kXBox + CW), src, 1024, xready, pol_w);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
#pragma unroll
      for (int c = 0; c < BC; ++c) {
        if (s > 0) {
#endif
#if READER == 0
          mbar_expect_tx(smem_u32(bars + 16 + s * BC + c), CW);
          bulk_load(sb + BC * kXBox + c * CW, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW + c * CW, CW,
                    smem_u32(bars + 16 + s * BC + c), pol_w);
#elif READER == 1
          mbar_expect_tx(smem_u32(bars + 16 + s * BC + c), 5632);
          bulk_load(sb + BC * kXBox + c * CW, p.wc + ((size_t)s * gridDim.x + blockIdx.x) * kRec + 1152 + c * 5632, 5632,
                    smem_u32(bars + 16 + s * BC + c), pol_w);
#elif READER == 2 || READER == 4
          const int wb = 4 * 1408;
          mbar_expect_tx(smem_u32(bars + 16 + s * BC + c), wb);
          bulk_load(sb + BC * kXBox + c * CW, src + 1024 + c * wb, wb,
                    smem_u32(bars + 16 + s * BC + c), pol_w);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
        }
#endif
#if READER == 0 || READER == 1
        tma_load_2d(sb + c * kXBox, &xmap, (c0 + s * BC + c) * 64, 0, smem_u32(bars + 40 + s), pol_x);
#elif READER == 2 || READER == 4
        tma_load_2d(sb + c * kXBox, &xmap, (c0 + s * BC + c) * 64, 0, xready, pol_x);
      }
      } else {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t xready = smem_u32(bars + ST + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
      mbar_expect_tx(xready, BC * p.xbox_bytes);
#pragma unroll
      for (int i = 0; i < BC; ++i)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, xready, pol_x);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
      }
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
#endif
#if READER == 2 || READER == 4
  const uint32_t corr_u = cd_u + NTOK * 256;
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
#endif
#if READER == 0 || READER == 1
    if (warp >= PW + 1 && warp <= PW + 3) {
      const int cw = warp - PW - 1;
#elif READER == 2 || READER == 4
    if constexpr (ByteIndex) {
#endif
#if READER == 0 || READER == 1 || READER == 2

#endif
#if READER == 0 || READER == 1
      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


#elif READER == 4
      if constexpr (DEPTH < 4) {  // the rest of the ring once stage 0's weight chunks have landed
        if (warp == PW + 3 && lane == 0) {
          uint64_t pol_w, pol_x;
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
#pragma unroll
          for (int c = 0; c < BC; ++c) mbar_wait(smem_u32(bars + 16 + c), 0);
          for (int s = DEPTH; s < (nst < ST ? nst : ST); ++s) {
            const uint32_t xready = smem_u32(bars + ST + s);
            const uint32_t sb = st_u + (uint32_t)(s * kStage);
            mbar_expect_tx(xready, BC * p.xbox_bytes + 1024);
            const uint8_t* src = p.wc + (size_t)(s * gridDim.x + blockIdx.x) * kRec;
            bulk_load(sb + BC * (kXBox + CW), src, 1024, xready, pol_w);
#pragma unroll
            for (int c = 0; c < BC; ++c) {
              const int wb = 4 * 1408;
              mbar_expect_tx(smem_u32(bars + 16 + s * BC + c), wb);
              bulk_load(sb + BC * kXBox + c * CW, src + 1024 + c * wb, wb, smem_u32(bars + 16 + s * BC + c), pol_w);
              tma_load_2d(sb + c * kXBox, &xmap, (c0 + s * BC + c) * 64, 0, xready, pol_x);
            }
          }
        }
      }
#endif
#if READER == 2 || READER == 4
    } else {
    if (warp == PW + 3 && lane == 0) {
      // Relay completed X to the original full acquire; no main-consumer wait is added.
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + s), 0);
        mbar_arrive(smem_u32(bars + s));
      }
    }
    }
    if (warp >= PW && warp <= PW + 2) {
      const int cw = warp - PW;
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (cw == 0) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
#endif
#if READER == 2 || READER == 4
      mbar_wait(smem_u32(bars + 2 * ST + 3), 0);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
      int slot = 0, phase = 0;
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
#endif
#if READER == 0 || READER == 1
        mbar_wait(smem_u32(bars + 40 + s), 0);
#endif
#if READER == 0
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * (kXBox + CW);
#elif READER == 1
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * (kXBox + CW) + 1024;
#elif READER == 2 || READER == 4
        mbar_wait(smem_u32(bars + ST + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = corr_u + (uint32_t)(s * ES * 8);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      __syncwarp();
#endif
#if READER == 0 || READER == 1
      // Cd is complete: arrive on the consumers' reduction barrier
#endif
#if READER == 0
      asm volatile("barrier.cta.arrive 10, %0;" ::"n"(kNWG * 128 + 96) : "memory");
#elif READER == 1
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 96) : "memory");
#elif READER == 2 || READER == 4
      asm volatile("barrier.cta.sync 10, %0;" ::"n"(kNWG * 128 + 96) : "memory");
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
#endif
#if READER == 0 || READER == 1 || READER == 4
  constexpr int nk = 4;
#elif READER == 2
  const int nk = nck / CS;
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
#endif
#if READER == 1 || READER == 2 || READER == 4
  uint2 pq;
  uint32_t rw, ow = 0, wide, leq, llt;
  const int wch = 4 * h + (warp & 3);
  const uint32_t fh = BC * (kXBox + CW) + wch * 8, fo = BC * (kXBox + CW) + 128, fl = BC * kXBox + h * CW + (warp & 3) * 1408 + lane * 16;
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
#endif
#if READER == 2 || READER == 4
  if constexpr (ByteIndex) {
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
  mbar_wait(smem_u32(bars + 16 + hc), 0);
#endif
#if READER == 0 || READER == 1
  mbar_wait(smem_u32(bars + 40), 0);
#endif
#if READER == 0
  ld_chunk(st_u + (uint32_t)(hc * CW) + woff, l0, l1, wd);
  dec_chunk<ByteIndex>(A0, l0, l1, wd, la, lb);
#elif READER == 2 || READER == 4
  mbar_wait(smem_u32(bars + ST), 0);
  } else {
  mbar_wait(smem_u32(bars), 0);
  }
#endif
#if READER == 1 || READER == 2 || READER == 4
  bls16_load(st_u, fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide);
  bls16_dec(A0, l0, l1, pq, rw, ow, wide, la, lb);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0;
#endif
#if READER == 0
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + 16 + kn * BC + hc), 0); \
        mbar_wait(smem_u32(bars + 40 + kn), 0); \
        ld_chunk(st_u + (uint32_t)(next_slot * kStage + hc * CW) + woff, l0, l1, wd); \
        wgmma_wait<1>(); \
        dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      slot = next_slot; phase = next_phase; \
    }
#elif READER == 1
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + 16 + kn * BC + hc), 0); \
        mbar_wait(smem_u32(bars + 40 + kn), 0); \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      slot = next_slot; phase = next_phase; \
    }
#elif READER == 4
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        if constexpr (ByteIndex) { \
        mbar_wait(smem_u32(bars + 16 + kn * BC + hc), 0); \
        mbar_wait(smem_u32(bars + ST + kn), 0); \
        } else { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        } \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      slot = next_slot; phase = next_phase; \
    }
#endif
#if READER == 0 || READER == 1 || READER == 4
#pragma unroll
#elif READER == 2
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        if constexpr (ByteIndex) { \
        mbar_wait(smem_u32(bars + 16 + kn * BC + hc), 0); \
        mbar_wait(smem_u32(bars + ST + kn), 0); \
        } else { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        } \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      slot = next_slot; phase = next_phase; \
    }
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  }

  wgmma_wait<0>();
#endif
#if READER == 0
  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128) : "memory");
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4


#endif
#if READER == 0
  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
#elif READER == 1
  static_assert(nk < ST, "lk_ob tail scratch: ring slot nk lies past the nk stages");
  const uint32_t wr_u = st_u + (uint32_t)((nst % ST) * kStage + BC * kXBox);  // the dead slot nst == nk (bf16-297)
#endif
#if READER == 0 || READER == 1
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
#endif
#if READER == 0
  if (h == 0) h_b300_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 1) h_b300_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 2) h_b300_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else h_b300_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
#elif READER == 1
  if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, 3>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
#elif READER == 2 || READER == 4
  if (h == 0) wgc_short_nt8_tail<0, 3>(acc, p, stages, st_u, cd_u, tile, lane, lt);
  else if (h == 1) wgc_short_nt8_tail<1, 3>(acc, p, stages, st_u, cd_u, tile, lane, lt);
  else if (h == 2) wgc_short_nt8_tail<2, 3>(acc, p, stages, st_u, cd_u, tile, lane, lt);
  else wgc_short_nt8_tail<3, 3>(acc, p, stages, st_u, cd_u, tile, lane, lt);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
}
#endif
#if READER == 0
static void lj_o4_launch(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr int NTOK = 16, ST = 5, BC = 4, S = 1, TR = 64, ES = 16;
  auto kern = lj_o4_kernel<NTOK, ST, BC, S, TR, ES, true>;
#elif READER == 2 || READER == 4

#endif
#if READER == 2
template <bool ByteIndex>
static void ll_launch_o8(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream,
    const uint8_t* correction_footers) {
#elif READER == 4
template <bool ByteIndex>
static void lo8_launch_o8(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream,
    const uint8_t* correction_footers) {
#endif
#if READER == 2 || READER == 4
  constexpr int NTOK = 8, ST = 5, BC = 4, S = 1, TR = 64, ES = 16;
#endif
#if READER == 2
  auto kern = ll_o8_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex>;
#elif READER == 4
  auto kern = lo8_o8_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex, 3>;
#endif
#if READER == 0 || READER == 2 || READER == 4
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024;
#elif READER == 1
static void lk_launch_ob(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr int NTOK = 32, ST = 5, BC = 4, S = 1, TR = 64, ES = 16;
  auto kern = lk_ob_kernel<NTOK, ST, BC, S, TR, ES, true>;
  constexpr int kStage = (BC * (NTOK * 128 + TR * 96) + ES * 8 + 1023) / 1024 * 1024 + 1024;
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4

#endif
#if READER == 0 || READER == 1
  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
#elif READER == 2 || READER == 4
  const int base_smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
  const int smem = base_smem + (p.nchp / BC) * ES * 8;
  const int max_smem = base_smem + ST * ES * 8;
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
  static bool configured = false;
  if (!configured) {
#endif
#if READER == 0 || READER == 1
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
#elif READER == 2 || READER == 4
    TORCH_CHECK(max_smem <= 227 * 1024, "wgc_direct_arrivals smem ", max_smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem) == cudaSuccess, "smem ", max_smem);
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
#endif
#if READER == 0 || READER == 1
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
#elif READER == 2 || READER == 4
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p, correction_footers) == cudaSuccess, "wgc_direct_arrivals launch");
#endif
#if READER == 0 || READER == 1 || READER == 2 || READER == 4
}
#endif
#if READER == 0
}  // namespace wgc_direct_arrivals
torch::Tensor lj_o4_gemm(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t la, int64_t lb) {
  using namespace wgc_direct_arrivals;
  TORCH_CHECK(x.dim() == 2);
#elif READER == 4
torch::Tensor lo8_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t luta, int64_t nbase4) {
#endif
#if READER == 0 || READER == 4
  const int M = x.size(0), K = x.size(1);
#endif
#if READER == 0
  TORCH_CHECK(x.is_cuda() && wc.is_cuda() && x.device() == wc.device());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && wc.scalar_type() == torch::kUInt8);
  TORCH_CHECK(x.is_contiguous() && wc.is_contiguous() && M >= 9 && M <= 16);
  TORCH_CHECK((uintptr_t)x.data_ptr() % 16 == 0 && (uintptr_t)wc.data_ptr() % 16 == 0);
  TORCH_CHECK(N > 0 && N % 64 == 0 && K == 1024);
  TORCH_CHECK(wc.numel() == (int64_t)((K + 255) / 256) * (N / 64) * 24704);
  auto out = torch::empty({M, N}, x.options());
  Params p = {};
  p.out = out.data_ptr(); p.M = M; p.N = N; p.K = K;
  p.wc = wc.data_ptr<uint8_t>(); p.luta = (uint32_t)la; p.lutb = (uint32_t)lb;
  p.xbox_bytes = M * 128; p.nchp = ((K + 255) / 256) * 4;
  CUtensorMap xm = make_xmap(x.data_ptr(), M, K, M);
  TORCH_CHECK(p.lutb == 0xffffffffu);
  lj_o4_launch(xm, p, N / 64, at::cuda::getCurrentCUDAStream());
#elif READER == 2
// K 8192: qkv on ll_q8_kernel (no footers); K 1024: o on ll_o8_kernel
torch::Tensor ll_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t luta, int64_t nbase4) {
  const int M = x.size(0), K = x.size(1), q8 = K == 8192;
  TORCH_CHECK(M >= 5 && M <= 8 && (q8 ? wc.numel() == 108 * 11 * (kBls16Fixed + 896 + 128) : K == 1024
              && wc.numel() == 512 * (1024 + 16 * 1408) && footers.numel() == 512 * 128), "lane l");
  auto out = torch::empty({M, q8 ? 2304 : 8192}, x.options());
#elif READER == 4
  TORCH_CHECK(M >= 5 && M <= 8 && K == 1024 && wc.numel() == 512 * (1024 + 16 * 1408) && footers.numel() == 512 * 128,
              "lane l lo8");
  auto out = torch::empty({M, 8192}, x.options());
#endif
#if READER == 2 || READER == 4
  Params p;
  p.out = out.data_ptr();
#endif
#if READER == 2
  p.M = M; p.N = q8 ? 2304 : 8192; p.K = K;
#elif READER == 3
  p.M = M; p.N = 2304; p.K = K;
#elif READER == 4
  p.M = M; p.N = 8192; p.K = K;
#endif
#if READER == 2 || READER == 3 || READER == 4
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.ws = nullptr;
  p.luta = (uint32_t)luta; p.lutb = (uint32_t)nbase4;
#endif
#if READER == 2
  p.xbox_bytes = M * 128; p.nchp = q8 ? 132 : 16;
#elif READER == 3
  p.xbox_bytes = M * 128; p.nchp = 132;
#elif READER == 4
  p.xbox_bytes = M * 128; p.nchp = 16;
#endif
#if READER == 2 || READER == 3 || READER == 4
  const CUtensorMap xm = make_xmap(x.data_ptr(), M, K, M);
#endif
#if READER == 2
  if (q8) ll_launch_q8<896>(xm, p, 108, at::cuda::getCurrentCUDAStream());
  else ll_launch_o8<true>(xm, p, 128, at::cuda::getCurrentCUDAStream(), reinterpret_cast<const uint8_t*>(footers.data_ptr()));
#elif READER == 3
  lq_launch_q8<896>(xm, p, 108, at::cuda::getCurrentCUDAStream());
#elif READER == 4
  lo8_launch_o8<true>(xm, p, 128, at::cuda::getCurrentCUDAStream(), reinterpret_cast<const uint8_t*>(footers.data_ptr()));
#endif
#if READER == 0 || READER == 2 || READER == 3 || READER == 4
  return out;
}
#endif
#if READER == 0 || READER == 2

#endif
#if READER == 0

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>

namespace d305_o1_shared_x_ldmatrix_x4 {

constexpr int kMainWarps = 16;
constexpr int kNCW = 2;
constexpr int kThreads = (kMainWarps + kNCW) * 32;
constexpr int NTOK = 8, NH = 1, NJ = 1, BC = 4, ES = 16, nst = 4;
constexpr int kChunkBytes = 6144, kRecordBytes = 24704;
constexpr int kCdOffset = 128, kCdBytes = NTOK * 256;
constexpr int kFooterOffset = kCdOffset + kCdBytes;
constexpr int kFooterBytes = nst * ES * 8;
constexpr int kXOffset = kFooterOffset + kFooterBytes;
constexpr int kXBytes = 1024 * 2;
constexpr int kWBarOffset = 8;
constexpr int kWOffset = kXOffset + kXBytes;
constexpr int kWBytes = nst * kRecordBytes;
constexpr int kMainXOffset = kWOffset + kWBytes;
constexpr int kMainXBytes = kXBytes;
constexpr int kSharedBytes = kMainXOffset + kMainXBytes;
static_assert(kThreads == 576 && kWOffset == 4736 && kMainXOffset == 103552
              && kSharedBytes == 105600,
              "fixed O1 projection geometry");
static_assert(kWBarOffset + nst * 8 <= kCdOffset && kWOffset % 128 == 0
              && kRecordBytes % 128 == 0 && kMainXOffset % 128 == 0,
              "disjoint aligned barriers and records");


}  // namespace d305_o1_shared_x_ldmatrix_x4


#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>

namespace d312o_o1_warp_mma_byte_index {

constexpr int kMainWarps = 16;
constexpr int kNCW = 2;
constexpr int kThreads = (kMainWarps + kNCW) * 32;
constexpr int NTOK = 8, NH = 1, NJ = 1, BC = 4, ES = 16, nst = 4;
constexpr int kChunkBytes = 6144, kRecordBytes = 24704;
constexpr int kCdOffset = 128, kCdBytes = NTOK * 256;
constexpr int kFooterOffset = kCdOffset + kCdBytes;
constexpr int kFooterBytes = nst * ES * 8;
constexpr int kXOffset = kFooterOffset + kFooterBytes;
constexpr int kXBytes = 1024 * 2;
constexpr int kWBarOffset = 8;
constexpr int kWOffset = kXOffset + kXBytes;
constexpr int kWBytes = nst * kRecordBytes;
constexpr int kMainXOffset = kWOffset + kWBytes;
constexpr int kMainXBytes = kXBytes;
constexpr int kSharedBytes = kMainXOffset + kMainXBytes;
static_assert(kThreads == 576 && kWOffset == 4736 && kMainXOffset == 103552
              && kSharedBytes == 105600,
              "fixed O1 projection geometry");
static_assert(kWBarOffset + nst * 8 <= kCdOffset && kWOffset % 128 == 0
              && kRecordBytes % 128 == 0 && kMainXOffset % 128 == 0,
              "disjoint aligned barriers and records");


}  // namespace d312o_o1_warp_mma_byte_index


#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cstdint>

namespace d316o_o1_row_group_landing {

constexpr int kMainWarps = 16;
constexpr int kNCW = 2;
constexpr int kThreads = (kMainWarps + kNCW) * 32;
constexpr int NTOK = 8, NH = 1, NJ = 1, BC = 4, ES = 16, nst = 4;
constexpr int kChunkBytes = 6144, kRecordBytes = 24704;
constexpr int kCdOffset = 256, kCdBytes = NTOK * 256;
constexpr int kFooterOffset = kCdOffset + kCdBytes;
constexpr int kFooterBytes = nst * ES * 8;
constexpr int kXOffset = kFooterOffset + kFooterBytes;
constexpr int kXBytes = 1024 * 2;
constexpr int kWBarOffset = 8;
constexpr int kWOffset = kXOffset + kXBytes;
constexpr int kWBytes = nst * kRecordBytes;
constexpr int kMainXOffset = kWOffset + kWBytes;
constexpr int kMainXBytes = kXBytes;
constexpr int kSharedBytes = kMainXOffset + kMainXBytes;
static_assert(kThreads == 576 && kWOffset == 4864 && kMainXOffset == 103680
              && kSharedBytes == 105728,
              "fixed O1 projection geometry");
static_assert(kWBarOffset + 2 * 4 * 8 <= kCdOffset && kWOffset % 128 == 0
              && kRecordBytes % 128 == 0 && kMainXOffset % 128 == 0,
              "disjoint aligned barriers and records");


}  // namespace d316o_o1_row_group_landing


namespace wgc_direct_arrivals {

// B-ls stage: 16 x (wide mask, overflow offset); 16 warp-chunks (4 chunk + warp) x (l0, l1, P Q, R) 1408 B;
// OVCAP of wide lanes' fourth words; ES escape slots.
constexpr int kBls16Fixed = 128 + 16 * 1408;
__device__ __forceinline__ uint4 bls16_dec8(uint32_t l0, uint32_t l1, uint32_t w, uint32_t m, uint32_t b) {
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & m) + b, h1 = (r & m) + b;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}
// a wide lane's overflow address needs the header: it loads last
__device__ __forceinline__ void bls16_load(uint32_t sb, uint32_t fh, uint32_t fl, uint32_t fo, int lane, uint32_t leq,
                                           uint32_t llt, uint4& l0, uint4& l1, uint2& pq, uint32_t& rw, uint32_t& ow,
                                           uint32_t& wide) {
  uint2 h;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(h.x), "=r"(h.y) : "r"(sb + fh));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w) : "r"(sb + fl));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w) : "r"(sb + fl + 512));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(pq.x), "=r"(pq.y) : "r"(sb + fl + 1024 - lane * 8));
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rw) : "r"(sb + fl + 1280 - lane * 12));
  wide = h.x & leq;
  const uint32_t oa = sb + fo + h.y + 4u * (uint32_t)__popc(h.x & llt);
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %1, 0;\n@q ld.shared.u32 %0, [%2];\n}" : "+r"(ow) : "r"(wide), "r"(oa));
}
// a narrow lane's fourth word: its other words' spare bits (_fbls_hole_fill)
__device__ __forceinline__ void bls16_dec(uint4* A, const uint4& l0, const uint4& l1, const uint2& pq, uint32_t rw,
                                          uint32_t ow, uint32_t wide, uint32_t la, uint32_t lb) {
  const uint32_t w3 = wide ? ow : (pq.y >> 1) + (pq.x >> 2) + (rw << 1);
  const uint32_t m = wide ? 0x87878787u : 0x83838383u, b = wide ? la : lb;
  A[0] = bls16_dec8(l0.x, l0.y, pq.x, m, b);
  A[1] = bls16_dec8(l0.z, l0.w, pq.y, m, b);
  A[2] = bls16_dec8(l1.x, l1.y, rw, m, b);
  A[3] = bls16_dec8(l1.z, l1.w, w3, m, b);
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_bls16_tail(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(128 + (4 * H + (lt >> 5)) * 1408 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 2);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i)
        packet[i] = bf2_bits(acc[pidx<NJ>(pp, 2 * i)], acc[pidx<NJ>(pp, 2 * i + 1)]);
      if constexpr (PF == 4)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(packet[0]), "r"(packet[1]) : "memory");
      else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(packet[0]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;  // the source warpgroup, in F86's order
    const uint32_t a = wr_u + (uint32_t)(128 + (4 * sw + (lt >> 5)) * 1408 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 2);
    float w[PF];
    uint32_t packet[PF / 2];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
    else
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF / 2; ++i) {
      w[2 * i] = __uint_as_float(packet[i] << 16);
      w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) v[i] += w[i];
  }
  constexpr int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    constexpr int ow = wgc_owner<NJ, S>(j);
    constexpr int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if constexpr (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 2), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) packet[i] = bf2_bits(v[2 * i], v[2 * i + 1]);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "r"(packet[0]), "r"(packet[1]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
                     ::"r"(dst), "r"(packet[0]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 2);
      float w[PF];
      uint32_t packet[PF / 2];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
      else
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) {
        w[2 * i] = __uint_as_float(packet[i] << 16);
        w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
      }
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int Q, int NCW = kNCW>
__device__ __forceinline__ void wgc_bls16_tail_q(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                           uint64_t* bars, int tile, int lane, int lt, int q, uint32_t wr_u, float* pjb) {
  if constexpr (Q + 1 < S) {
    if (q != Q) {
      wgc_bls16_tail_q<NTOK, ST, BC, S, TR, ES, H, Q + 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      return;
    }
  }
  wgc_bls16_tail<NTOK, ST, BC, S, TR, ES, H, Q, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb);
}

template <int NTOK, int ST, int BC, int S, int TR, int ES, int H, int NCW = kNCW>
__device__ __forceinline__ void wgc_bls16_tail4(float* acc, const Params& p, uint8_t* stages, uint32_t st_u, uint32_t cd_u,
                                         uint64_t* bars, int tile, int lane, int lt, uint32_t wr_u, float* pjb, int Q) {
  __syncwarp();
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;
  constexpr int CW = TR * 96;
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  constexpr int PF = NACC / 4;
  static_assert(3 * 128 * PF * 4 <= CW && NJ * 8 * PS * 4 <= BC * CW && ST >= 2, "wgc_direct_arrivals tail scratch");


#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      const uint32_t a = wr_u + (uint32_t)(128 + (4 * H + (lt >> 5)) * 1408 + (((pp < H ? pp : pp - 1)) * 32 + (lt & 31)) * PF * 2);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i)
        packet[i] = bf2_bits(acc[pidx<NJ>(pp, 2 * i)], acc[pidx<NJ>(pp, 2 * i + 1)]);
      if constexpr (PF == 4)
        asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(a), "r"(packet[0]), "r"(packet[1]) : "memory");
      else
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(packet[0]) : "memory");
    }
  float v[PF];
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp == H) {
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] = acc[pidx<NJ>(pp, i)];
    }

  asm volatile("barrier.sync 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
#pragma unroll
  for (int src = 0; src < 3; ++src) {
    const int sw = src < H ? src : src + 1;  // the source warpgroup, in F86's order
    const uint32_t a = wr_u + (uint32_t)(128 + (4 * sw + (lt >> 5)) * 1408 + ((H < sw ? H : H - 1) * 32 + (lt & 31)) * PF * 2);
    float w[PF];
    uint32_t packet[PF / 2];
    if constexpr (PF == 4)
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
    else
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
    for (int i = 0; i < PF / 2; ++i) {
      w[2 * i] = __uint_as_float(packet[i] << 16);
      w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) v[i] += w[i];
  }
  const int j = NJ >= 4 ? H : (H >> 1);
  {  // this part's escape corrections: Cd[j][lt] = rows r0 / r0 + 8 x tokens t / t + 1
    float4 c;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(c.x), "=f"(c.y), "=f"(c.z), "=f"(c.w)
                 : "r"(cd_u + (uint32_t)((j * 128 + lt) * 16)));
    if constexpr (PF == 4) {
      v[0] += c.x;
      v[1] += c.y;
      v[2] += c.z;
      v[3] += c.w;
    } else {
      v[0] += (H & 1) ? c.z : c.x;
      v[1] += (H & 1) ? c.w : c.y;
    }
  }
  if constexpr (S > 1) {


    const int ow = wgc_owner<NJ, S>(j);
    const int pos = NJ >= 4 ? H - ow * NJ / S : H - 2 * (ow * NJ / S);
    const uint32_t recv_u = cd_u + (uint32_t)(NTOK * 256);
    if (ow != Q) {

      const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * (S - 1) + (Q < ow ? Q : Q - 1)) * 128 + lt) * PF * 2), (uint32_t)ow);
      const uint32_t rb = map_rank(smem_u32(bars + 2 * ST + 1 + pos), (uint32_t)ow);
      uint32_t packet[PF / 2];
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) packet[i] = bf2_bits(v[2 * i], v[2 * i + 1]);
      if constexpr (PF == 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];"
                     ::"r"(dst), "r"(packet[0]), "r"(packet[1]), "r"(rb) : "memory");
      else
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];"
                     ::"r"(dst), "r"(packet[0]), "r"(rb) : "memory");
      return;
    }
    {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bars + 2 * ST + 1 + pos)) : "memory");
      } while (!done);
    }
#pragma unroll
    for (int src = 0; src < S - 1; ++src) {
      const uint32_t a = recv_u + (uint32_t)(((pos * (S - 1) + src) * 128 + lt) * PF * 2);
      float w[PF];
      uint32_t packet[PF / 2];
      if constexpr (PF == 4)
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(packet[0]), "=r"(packet[1]) : "r"(a));
      else
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(packet[0]) : "r"(a));
#pragma unroll
      for (int i = 0; i < PF / 2; ++i) {
        w[2 * i] = __uint_as_float(packet[i] << 16);
        w[2 * i + 1] = __uint_as_float(packet[i] & 0xffff0000u);
      }
#pragma unroll
      for (int i = 0; i < PF; ++i) v[i] += w[i];
    }
  }


  const int w4 = lt >> 5;
  const bool odd = ((lane >> 2) & 1) != 0;
  const int tk = 8 * j + 2 * (lane & 3) + (odd ? 1 : 0);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)tk * p.N + tile * TR;
  if constexpr (PF == 4) {
    const int rr = w4 * 16 + (lane >> 2) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const float s1 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
    if (tk < p.M) {
      *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
      *reinterpret_cast<uint32_t*>(ob + rr + 8) = odd ? bf2_bits(s1, v[3]) : bf2_bits(v[2], s1);
    }
  } else {
    const int rr = w4 * 16 + (lane >> 2) + 8 * (H & 1) - (odd ? 1 : 0);
    const float s0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (tk < p.M) *reinterpret_cast<uint32_t*>(ob + rr) = odd ? bf2_bits(s0, v[1]) : bf2_bits(v[0], s0);
  }
}
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
__global__ void __launch_bounds__(kNWG * 128 + 128, 1) wgc70_bls16_kernel(const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int NJ = NTOK / 8;
  constexpr int NH = TR / 64;  // warpgroups splitting the rows
  constexpr int CW = TR * 96;
  static_assert(TR == 64, "wgc_direct_arrivals: 64-row tiles");
  constexpr int NCW = ByteIndex && (S == 1 || S == 2) ? 3 : kNCW;
  constexpr int PW = 4 * kNWG;  // the producer warpgroup's first warp
  constexpr int CS = kNWG;      // chunk stride of a warpgroup
  constexpr int CPW = BC / CS; // chunks of a warpgroup per stage
  static_assert(CPW >= 1 && CPW * CS == BC && ES <= 32 && ES % 2 == 0, "wgc_direct_arrivals config");
  constexpr int kXBox = NTOK * 128;
  constexpr int kW = kBls16Fixed + OVCAP + ES * 8;  // one B-ls stage of the weight stream
  static_assert((NTOK == 16 || NTOK == 32) && BC == 4 && S == 2 && TR == 64 && ByteIndex && OVCAP % 128 == 0, "bf16-149");
  constexpr int kStage = (BC * kXBox + kW + 1023) / 1024 * 1024;
  constexpr int PS = 64 + 4;
  unsigned long long refill_t0;
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  if (threadIdx.x == PW * 32) {
    {
      mbar_init(smem_u32(bars), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pw0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw0));
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes + kW);
      bulk_load(smem_u32(stages) + BC * kXBox, p.wc + (size_t)blockIdx.x * kW, kW, smem_u32(bars), pw0);
      if constexpr (S == 1) {
        uint64_t px0;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px0));
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(stages) + i * kXBox, &xmap, i * 64, 0, smem_u32(bars), px0);
      }
    }
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int padded_nck = (q + 1) * nch / S - c0;
  int nck = padded_nck;
  if constexpr (S == 3 && BC == 4 && TR == 64 && ES == 16 && (NTOK == 16 || NTOK == 32)) {
    const int real_nck = min(padded_nck, max(0, p.K / 64 - c0));
    // Keep a partially real BC stage and its existing zero-filled X boxes.
    // An all-padding rank retains the original path, whose startup consumes a stage.
    if (real_nck > 0) nck = (real_nck + BC - 1) / BC * BC;
  }
  const int nst = nck / BC;
  if (threadIdx.x == PW * 32) asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");


  if (threadIdx.x == PW * 32) {
    for (int i = 0; i < ST; ++i) {
      if (i > 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), (PW + NCW) * 32);  // all consumer and correction threads
    }
    mbar_init(smem_u32(bars + 2 * ST), 1);    // corrections added
    if constexpr (S > 1) {

      const int nown = (NJ >= 4 ? 1 : 2) * ((q + 1) * NJ / S - q * NJ / S);
      for (int i = 0; i < 2; ++i) {
        mbar_init(smem_u32(bars + 2 * ST + 1 + i), 1);
        if (i < nown)
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + 2 * ST + 1 + i)),
                       "r"((S - 1) * 128 * NACC / ((((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) ? 2 : 1)) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint32_t st0 = smem_u32(stages);
    if constexpr (NTOK == 16 || NTOK == 32)
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(refill_t0));
    for (int s = 0; s < (nst < ST ? nst : ST); ++s) {
      const uint32_t full = smem_u32(bars + s);
      const uint32_t sb = st0 + (uint32_t)(s * kStage);
      if (s > 0) {  // stage 0's expect and weight copy went out first
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        bulk_load(sb + BC * kXBox, p.wc + (size_t)blockIdx.x * kW + (size_t)s * gridDim.x * kW, kW, full, pol_w);
      }
#pragma unroll
      for (int i = 0; i < BC; ++i)
        if (S > 1 || s > 0)
        tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
    }
  }
  __syncthreads();

  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  const uint32_t st_u = smem_u32(stages);
  const uint32_t cd_u = st_u + (uint32_t)(ST * kStage);  // Cd: [NH][NJ][128] float4, the consumers' fragment order
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");  // the whole producer warpgroup
    if (warp == PW && lane == 0) {
      uint64_t pol_w, pol_x;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));

      const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
      int slot = 0, phase = 1;
      for (int s = nst < ST ? nst : ST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + ST + slot), phase ^ 1);
        if constexpr (NTOK == 16 || NTOK == 32) {
          // the 16- and 32-token leaves (pooler m 9-32), where bf16-107 (P16) and bf16-132 (P32) measured savings:
          // a CTA ahead of the 4.6 TB/s aggregate refill rate waits and leaves the DRAM to the others; initial
          // issues unchanged
          const unsigned long long period = (unsigned long long)gridDim.x * kW / 4600ull;
          unsigned long long now;
          do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          } while (now < refill_t0 + (unsigned long long)(s - 1) * period);
        }
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, BC * p.xbox_bytes + kW);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
// Start the larger weight transfer before issuing the activation boxes.
        bulk_load(sb + BC * kXBox, wsrc + (size_t)s * gridDim.x * kW, kW, full, pol_w);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(sb + i * kXBox, &xmap, (c0 + s * BC + i) * 64, 0, full, pol_x);
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
    } else if (warp >= PW + 1 && warp <= PW + NCW) {
      const int cw = warp - PW - 1;

      // last) give w x - w' x (x[tok][k] from the stage's x box, both products exact in fp32), added into Cd. These warps
      // hold each stage like a consumer warp; each walks the escapes of its own 16-row blocks (whose Cd entries no


      for (int i = lane; i < NH * NJ * 128; i += 32)
        if (NCW == 3 ? cw == 0 : ((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
      __syncwarp();
      if constexpr (NCW == 3) asm volatile("barrier.cta.sync 7, 96;" ::: "memory");
      const int mt = min(p.M, NTOK);
      int slot = 0, phase = 0;
      if constexpr (NCW == 3) {
      const uint32_t lx = (uint32_t)((lane & 7) << 4), lt0 = (uint32_t)(lane * 128);
      const uint32_t to = (uint32_t)(((lane >> 3) * 128 + ((lane & 7) >> 1)) * 16 + (lane & 1) * 4);
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage), fb = sb + BC * kXBox + kW - ES * 8;
        int ax = -1;
        if (lane < ES) asm volatile("ld.shared.s32 %0, [%1];" : "=r"(ax) : "r"(fb + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, ax >= 0 && ((ax >> 14) & 3) == cw);
        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          int f0x, f0y, f1x, f1y;
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f0x), "=r"(f0y) : "r"(fb + e0 * 8));
          asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(f1x), "=r"(f1y) : "r"(fb + e1 * 8));
          const uint32_t xo0 = sb + (uint32_t)((f0x & 127) + ((f0x >> 7) & 3) * kXBox) + lt0;
          const uint32_t xo1 = sb + (uint32_t)((f1x & 127) + ((f1x >> 7) & 3) * kXBox) + lt0;
          const float wv0 = __uint_as_float((uint32_t)f0y & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)f0y << 16);
          const float wv1 = __uint_as_float((uint32_t)f1y & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)f1y << 16);
          const uint32_t cb0 = cd_u + (uint32_t)(f0x >> 16) + to, cb1 = cd_u + (uint32_t)(f1x >> 16) + to;
          if (lane < mt) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r) : "r"(xo0 ^ lx));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r) : "r"(xo1 ^ lx));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            float cv0, cv1;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0) : "memory");
            if (cb0 == cb1) {
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + (c0 + c1)) : "memory");
            } else {
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1), "f"(cv1 + c1) : "memory");
            }
          }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      } else {
      for (int s = 0; s < nst; ++s) {
        mbar_wait(smem_u32(bars + slot), phase);
        const uint32_t sb = st_u + (uint32_t)(slot * kStage);
        int2 a = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(sb + BC * kXBox + kW - ES * 8 + lane * 8));
        unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes

        while (em) {
          const int e0 = __ffs(em) - 1;
          em &= em - 1;
          const bool two = em != 0;  // warp-uniform
          const int e1 = two ? __ffs(em) - 1 : e0;
          if (two) em &= em - 1;
          const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
          int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
          if (!two) {
            ax1 = ax0;
            ay1 = 0;
          }
          const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
          const uint32_t xb0 = sb + (uint32_t)((kl0 >> 6) * kXBox), xb1 = sb + (uint32_t)((kl1 >> 6) * kXBox);
          const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
          const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
          const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
          const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
          const bool same = r0e == r1e;
          for (int tok = lane; tok < mt; tok += 32) {
            uint16_t x0r, x1r;
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                         : "r"(xb0 + (uint32_t)(tok * 128 + ((((kk0 >> 3) ^ (tok & 7)) << 4) | ((kk0 & 7) << 1)))));
            asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                         : "r"(xb1 + (uint32_t)(tok * 128 + ((((kk1 >> 3) ^ (tok & 7)) << 4) | ((kk1 & 7) << 1)))));
            const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
            const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
            const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
            if (same) {
              float cv;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
            } else {
              float cv0, cv1;
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
              asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
              asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
            }
          }
        }

        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        mbar_arrive(smem_u32(bars + ST + slot));
        if (++slot == ST) { slot = 0; phase ^= 1; }
      }
      }
      __syncwarp();
      // Cd is complete: arrive on the consumers' reduction barrier
      asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kNWG * 128 + 32 * NCW) : "memory");
#endif
#if READER == 0 || READER == 5
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  const int lt = threadIdx.x & 127;
  const uint32_t la = p.luta, lb = p.lutb;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(BC * kXBox + (NH == 2 ? warp : (warp & 3)) * 1536 + lane * 16);
  const int hc = h;
  constexpr int nk = 16;
  uint4 A0[4], A1[4];
  uint4 l0, l1, wd;
  uint2 pq;
  uint32_t rw, ow = 0, wide, leq, llt;
  const int wch = 4 * h + (warp & 3);  // this warp's B-ls warp-chunk
  const uint32_t fh = (uint32_t)(BC * kXBox + wch * 8), fo = (uint32_t)(BC * kXBox + kBls16Fixed);
  const uint32_t fl = (uint32_t)(BC * kXBox + 128 + wch * 1408 + lane * 16);
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
  mbar_wait(smem_u32(bars), 0);
  bls16_load(st_u, fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide);
  bls16_dec(A0, l0, l1, pq, rw, ow, wide, la, lb);

  if constexpr (CPW == 1) {

    int slot = 0, phase = 0, previous_slot = ST - 1;
#endif
#if READER == 0
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
#elif READER == 5
#define WGC_STEP(k, ACUR, ANXT) \
    { \
      const uint32_t xa = st_u + (uint32_t)(slot * kStage + hc * kXBox); \
      wgmma_fence(); \
      const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
      wgmma_commit(); \
      int next_slot = slot + 1, next_phase = phase; \
      if (next_slot == ST) { next_slot = 0; next_phase ^= 1; } \
      const int kn = (k) + 1; \
      if (kn < nk) { \
        mbar_wait(smem_u32(bars + next_slot), next_phase); \
        bls16_load(st_u + (uint32_t)(next_slot * kStage), fh, fl, fo, lane, leq, llt, l0, l1, pq, rw, ow, wide); \
        wgmma_wait<1>(); \
        bls16_dec(ANXT, l0, l1, pq, rw, ow, wide, la, lb); \
      } else { \
        wgmma_wait<1>(); \
      } \
      if ((k) >= 1) { \
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
        __syncwarp(); \
        mbar_arrive(smem_u32(bars + ST + previous_slot)); \
      } \
      previous_slot = slot; slot = next_slot; phase = next_phase; \
    }
#endif
#if READER == 0 || READER == 5
#pragma unroll
    for (int k = 0; k < nk; k += 2) {
      WGC_STEP(k, A0, A1)
      if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
    }
#undef WGC_STEP
  } else {
#endif
#if READER == 0
#define WGC_STEP(k, ACUR, ANXT)                                                                                 \
  {                                                                                                             \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC;                                              \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox);                                     \
    wgmma_fence();                                                                                              \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgmma_rs<NTOK>(acc, ACUR[s_], (db | ((uint64_t)s_ * 2)));   \
    wgmma_commit();                                                                                             \
    const int kn = (k) + 1;                                                                                     \
    if (kn < nk) {                                                                                              \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC;                                          \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1);                                  \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd);                             \
      wgmma_wait<1>();                                                                                          \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb);                                                                      \
    } else {                                                                                                    \
      wgmma_wait<1>();                                                                                          \
    }                                                                                                           \
                    \
    if ((k) >= 1 && (k) % CPW == 0) {                                                                           \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                              \
      __syncwarp();                                                                                             \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST));                      \
    }                                                                                                           \
  }
#elif READER == 5
#define WGC_STEP(k, ACUR, ANXT) \
  { \
    const int cg = (k) * CS + hc, cs = cg / BC, ci = cg - cs * BC; \
    const uint32_t xa = st_u + (uint32_t)((cs % ST) * kStage + ci * kXBox); \
    wgmma_fence(); \
    const uint64_t db = desc_sw128(xa); \
      _Pragma("unroll") for (int s_ = 0; s_ < 4; ++s_) wgc_short_nt8_mma(acc, ACUR[s_], (db | ((uint64_t)s_ * 2))); \
    wgmma_commit(); \
    const int kn = (k) + 1; \
    if (kn < nk) { \
      const int cgn = kn * CS + hc, ns = cgn / BC, ni = cgn - ns * BC; \
      if (kn % CPW == 0) mbar_wait(smem_u32(bars + (ns % ST)), (ns / ST) & 1); \
      ld_chunk(st_u + (uint32_t)((ns % ST) * kStage + ni * CW) + woff, l0, l1, wd); \
      wgmma_wait<1>(); \
      dec_chunk<ByteIndex>(ANXT, l0, l1, wd, la, lb); \
    } else { \
      wgmma_wait<1>(); \
    } \
 \
    if ((k) >= 1 && (k) % CPW == 0) { \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); \
      __syncwarp(); \
      mbar_arrive(smem_u32(bars + ST + ((((k) - 1) * CS + hc) / BC) % ST)); \
    } \
  }
#endif
#if READER == 0 || READER == 5
  for (int k = 0; k < nk; k += 2) {
    WGC_STEP(k, A0, A1)
    if (k + 1 < nk) WGC_STEP(k + 1, A1, A0)
  }
#undef WGC_STEP
  }

  wgmma_wait<0>();
#endif
#if READER == 5
  const uint32_t wr_u = st_u + (uint32_t)(((nst - 1) % ST) * kStage + BC * kXBox);
#endif
#if READER == 0 || READER == 5

#endif
#if READER == 0

  uint32_t tail0_offset;
  asm volatile("mov.u32 %0, 0;" : "=r"(tail0_offset));
  const uint32_t wr_u = st_u + tail0_offset + (uint32_t)(BC * kXBox);
  float* pjb = reinterpret_cast<float*>(stages + ((nst + ST - 2) % ST) * kStage + BC * kXBox);
  static_assert(NH == 1 && (NTOK == 16 || NTOK == 32), "wgc_direct_arrivals tail: 64-row tiles, NTOK 16 / 32");
  if constexpr (((NTOK == 32 && S <= 2) || (NTOK == 16 && S == 2)) && ByteIndex) {
    if constexpr (NTOK == 32) {  // one tail copy per warpgroup (bf16-306)
      if (h == 0) wgc_bls16_tail4<NTOK, ST, BC, S, TR, ES, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
      else if (h == 1) wgc_bls16_tail4<NTOK, ST, BC, S, TR, ES, 1, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
      else if (h == 2) wgc_bls16_tail4<NTOK, ST, BC, S, TR, ES, 2, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
      else wgc_bls16_tail4<NTOK, ST, BC, S, TR, ES, 3, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, wr_u, pjb, q);
    } else {
      if (h == 0) wgc_bls16_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      else if (h == 1) wgc_bls16_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      else if (h == 2) wgc_bls16_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
      else wgc_bls16_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    }
  } else {
    if (h == 0) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 0, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 1) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 1, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else if (h == 2) wgc_tail_q<NTOK, ST, BC, S, TR, ES, 2, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
    else wgc_tail_q<NTOK, ST, BC, S, TR, ES, 3, 0, NCW>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u, pjb);
  }
#elif READER == 5
  if (h == 0) qp_bls_tail_q<S, 0, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u);
  else if (h == 1) qp_bls_tail_q<S, 1, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u);
  else if (h == 2) qp_bls_tail_q<S, 2, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u);
  else qp_bls_tail_q<S, 3, 0>(acc, p, stages, st_u, cd_u, bars, tile, lane, lt, q, wr_u);
#endif
#if READER == 0 || READER == 5
}

#endif
#if READER == 0
template <int NTOK, int ST, int BC, int S, int TR, int ES, bool ByteIndex, int OVCAP>
static void launchc_bls16(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  auto kern = wgc70_bls16_kernel<NTOK, ST, BC, S, TR, ES, ByteIndex, OVCAP>;
#elif READER == 5
template <int S, int OVCAP>
static void lp8_launch(const CUtensorMap& xmap, const Params& p, int grid, cudaStream_t stream) {
  constexpr int NTOK = 8, ST = 5, BC = 4, TR = 64, ES = 16;
  auto kern = lp8_kernel<NTOK, ST, BC, S, TR, ES, true, OVCAP>;
#endif
#if READER == 0 || READER == 5
  constexpr int kStage = (BC * NTOK * 128 + kBls16Fixed + OVCAP + ES * 8 + 1023) / 1024 * 1024;
#endif
#if READER == 0

  const int smem = 1024 + 1024 + std::max(ST * kStage + (TR / 64) * NTOK * 256 + (S - 1) * ((NTOK / 8 + S - 1) / S) * 2048,
                                          (TR / 64) * NTOK * 68 * 4);
#elif READER == 5
  const int smem = 1024 + 1024 + std::max(ST * kStage + NTOK * 256 + (S - 1) * 2048,
                                       NTOK * 68 * 4);
#endif
#if READER == 0 || READER == 5
  static bool configured = false;
  if (!configured) {
#endif
#if READER == 0
    TORCH_CHECK(smem <= 227 * 1024, "wgc_direct_arrivals smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
#elif READER == 5
    TORCH_CHECK(smem <= 227 * 1024, "A168 shared memory ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "A168 shared memory attribute ", smem);
#endif
#if READER == 0 || READER == 5
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
#endif
#if READER == 0
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "wgc_direct_arrivals launch");
#elif READER == 5
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, p) == cudaSuccess, "A168 launch");
#endif
#if READER == 0 || READER == 5
}
#endif
#if READER == 0
}  // namespace wgc_direct_arrivals

// bf16-149: pooler m 9-16 on B-ls stages (luta / nbase4: the HL12 / narrow window base)
torch::Tensor wgc_bls16_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4,
                             int64_t ovcap) {
  using namespace wgc_direct_arrivals;
#elif READER == 1
}  // namespace lkw
torch::Tensor lk_ub_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4,
                             int64_t ovcap) {
  using namespace lkw;
#endif
#if READER == 0 || READER == 1
  const int M = x.size(0);
  const int K = x.size(1);
#endif
#if READER == 0
  TORCH_CHECK(M >= 9 && M <= 32 && N == 4096 && K == 8192, "bls16 shape");
  TORCH_CHECK(wc.numel() == (int64_t)(N / 64) * 2 * 16 * (kBls16Fixed + ovcap + 16 * 8), "bls16 stream size");
#elif READER == 1
  TORCH_CHECK(M >= 17 && M <= 32 && N == 8192 && K == 4096, "bls16 shape");
  TORCH_CHECK(wc.numel() == (int64_t)(N / 64) * 16 * (kBls16Fixed + ovcap + 16 * 8), "bls16 stream size");
#endif
#if READER == 0 || READER == 1
  TORCH_CHECK(ws.numel() >= (int64_t)N * 2 * 2 * 128 * 4 / 64, "bls16 workspace");
  auto out = torch::empty({M, N}, x.options());
#elif READER == 2
// ll_gemm at a 1024-B stage overflow, for held-out weights whose B-ls stages need 897-1024 B
torch::Tensor ll_gemm_ovcap1024(torch::Tensor wc, torch::Tensor x, torch::Tensor footers, int64_t luta, int64_t nbase4) {
  const int M = x.size(0), K = x.size(1), q8 = K == 8192;
  TORCH_CHECK(M >= 5 && M <= 8 && (q8 ? wc.numel() == 108 * 11 * (kBls16Fixed + 1024 + 128) : K == 1024
              && wc.numel() == 512 * (1024 + 16 * 1408) && footers.numel() == 512 * 128), "lane l");
  auto out = torch::empty({M, q8 ? 2304 : 8192}, x.options());
#endif
#if READER == 0 || READER == 1 || READER == 2
  Params p;
  p.out = out.data_ptr();
#endif
#if READER == 0 || READER == 1
  p.M = M; p.N = N; p.K = K;
#elif READER == 2
  p.M = M; p.N = q8 ? 2304 : 8192; p.K = K;
#endif
#if READER == 0 || READER == 1 || READER == 2
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
#endif
#if READER == 0 || READER == 1
  p.ws = reinterpret_cast<float4*>(ws.data_ptr());
#elif READER == 2
  p.ws = nullptr;
#endif
#if READER == 0 || READER == 1 || READER == 2
  p.luta = (uint32_t)luta; p.lutb = (uint32_t)nbase4;
#endif
#if READER == 0 || READER == 1
  p.xbox_bytes = M * 128; p.nchp = K / 64;
  const CUtensorMap xmap = make_xmap(x.data_ptr(), M, K, M);
#endif
#if READER == 0
  const int grid = N / 64 * 2;
#elif READER == 1
  const int grid = N / 64;
#endif
#if READER == 0 || READER == 1
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(ovcap == 896, "bls16 ovcap ", ovcap);
#endif
#if READER == 0
  if (M <= 16)
    launchc_bls16<16, 5, 4, 2, 64, 16, true, 896>(xmap, p, grid, st);
  else  // S11: the 32-token tile, as the HL12 leaf takes m 17-32
    launchc_bls16<32, 5, 4, 2, 64, 16, true, 896>(xmap, p, grid, st);
#elif READER == 1
  lk_launch_ub<32, 5, 4, 1, 64, 16, true, 896>(xmap, p, grid, st);
#elif READER == 2
  p.xbox_bytes = M * 128; p.nchp = q8 ? 132 : 16;
  const CUtensorMap xm = make_xmap(x.data_ptr(), M, K, M);
  if (q8) ll_launch_q8<1024>(xm, p, 108, at::cuda::getCurrentCUDAStream());
  else ll_launch_o8<true>(xm, p, 128, at::cuda::getCurrentCUDAStream(), reinterpret_cast<const uint8_t*>(footers.data_ptr()));
#endif
#if READER == 1 || READER == 2
  return out;
}
#endif
#if READER == 1
torch::Tensor lk_qb_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N,
                                    int64_t luta, int64_t nbase4, int64_t ovcap) {
  using namespace lkw;
  constexpr int S = 3, BC = 4, TR = 64, ES = 16, ST = 5;
#elif READER == 5
torch::Tensor lp8_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4) {
#endif
#if READER == 1 || READER == 5
  const int M = x.size(0), K = x.size(1);
#endif
#if READER == 1
  TORCH_CHECK(M >= 17 && M <= 32 && ovcap == 896 && K >= S * BC * 64 && K % 64 == 0 && N > 0 && N % TR == 0,
              "G004 balanced S3 shape");
  const int ntok = M <= 16 ? 16 : 32;
  const int nchp = (K / 64 + S * BC - 1) / (S * BC) * (S * BC);
  const int64_t bytes = (int64_t)(N / TR) * S * (nchp / (S * BC)) * (kBls16Fixed + 896 + ES * 8);
  TORCH_CHECK(wc.numel() == bytes, "G004 balanced S3 stream size");
  TORCH_CHECK(ws.numel() >= (int64_t)N * S * (ntok / 8) * 128 * 4 / TR, "G004 workspace");
#elif READER == 5
  TORCH_CHECK(M >= 5 && M <= 8 && N == 4096 && K == 8192 && wc.numel() == 64 * 2 * 16 * (kBls16Fixed + 896 + 128),
              "lane l lp8");
#endif
#if READER == 1 || READER == 5
  auto out = torch::empty({M, N}, x.options());
  Params p;
  p.out = out.data_ptr();
  p.M = M; p.N = (int)N; p.K = K;
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.ws = reinterpret_cast<float4*>(ws.data_ptr());
  p.luta = (uint32_t)luta; p.lutb = (uint32_t)nbase4;
#endif
#if READER == 1
  p.xbox_bytes = M * 128;
  p.nchp = nchp;
#elif READER == 5
  p.xbox_bytes = M * 128; p.nchp = K / 64;
#endif
#if READER == 1 || READER == 5
  const CUtensorMap xmap = make_xmap(x.data_ptr(), M, K, M);
#endif
#if READER == 1
  const int grid = (int)(N / TR) * S;
  const auto stream = at::cuda::getCurrentCUDAStream();
  lk_launch_qb<32, ST, BC, S, TR, ES, true, 896>(xmap, p, grid, stream);
#elif READER == 5
  lp8_launch<2, 896>(xmap, p, 128, at::cuda::getCurrentCUDAStream());
#endif
#if READER == 0 || READER == 1 || READER == 5
  return out;
}

#endif
#if READER == 0
// wgc_bls16_gemm at a 1024-B stage overflow, for held-out weights whose B-ls stages need 897-1024 B
torch::Tensor wgc_bls16_gemm_ovcap1024(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4,
                             int64_t ovcap) {
  using namespace wgc_direct_arrivals;
  const int M = x.size(0);
  const int K = x.size(1);
  TORCH_CHECK(M >= 9 && M <= 32 && N == 4096 && K == 8192, "bls16 shape");
  TORCH_CHECK(wc.numel() == (int64_t)(N / 64) * 2 * 16 * (kBls16Fixed + ovcap + 16 * 8), "bls16 stream size");
  TORCH_CHECK(ws.numel() >= (int64_t)N * 2 * 2 * 128 * 4 / 64, "bls16 workspace");
#elif READER == 1
// lk_qb_gemm at a 1024-B stage overflow, for held-out weights whose B-ls stages need 897-1024 B
torch::Tensor lk_qb_gemm_ovcap1024(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N,
                                    int64_t luta, int64_t nbase4, int64_t ovcap) {
  using namespace lkw;
  constexpr int S = 3, BC = 4, TR = 64, ES = 16, ST = 5;
#elif READER == 5
// lp8_gemm at a 1024-B stage overflow, for held-out weights whose B-ls stages need 897-1024 B
torch::Tensor lp8_gemm_ovcap1024(torch::Tensor wc, torch::Tensor x, torch::Tensor ws, int64_t N, int64_t luta, int64_t nbase4) {
#endif
#if READER == 1 || READER == 5
  const int M = x.size(0), K = x.size(1);
#endif
#if READER == 1
  TORCH_CHECK(M >= 17 && M <= 32 && ovcap == 1024 && K >= S * BC * 64 && K % 64 == 0 && N > 0 && N % TR == 0,
              "G004 balanced S3 shape");
  const int ntok = M <= 16 ? 16 : 32;
  const int nchp = (K / 64 + S * BC - 1) / (S * BC) * (S * BC);
  const int64_t bytes = (int64_t)(N / TR) * S * (nchp / (S * BC)) * (kBls16Fixed + 1024 + ES * 8);
  TORCH_CHECK(wc.numel() == bytes, "G004 balanced S3 stream size");
  TORCH_CHECK(ws.numel() >= (int64_t)N * S * (ntok / 8) * 128 * 4 / TR, "G004 workspace");
#elif READER == 5
  TORCH_CHECK(M >= 5 && M <= 8 && N == 4096 && K == 8192 && wc.numel() == 64 * 2 * 16 * (kBls16Fixed + 1024 + 128),
              "lane l lp8");
#endif
#if READER == 0 || READER == 1 || READER == 5
  auto out = torch::empty({M, N}, x.options());
  Params p;
  p.out = out.data_ptr();
#endif
#if READER == 0
  p.M = M; p.N = N; p.K = K;
#elif READER == 1 || READER == 5
  p.M = M; p.N = (int)N; p.K = K;
#endif
#if READER == 0 || READER == 1 || READER == 5
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.ws = reinterpret_cast<float4*>(ws.data_ptr());
  p.luta = (uint32_t)luta; p.lutb = (uint32_t)nbase4;
#endif
#if READER == 0 || READER == 5
  p.xbox_bytes = M * 128; p.nchp = K / 64;
#elif READER == 1
  p.xbox_bytes = M * 128;
  p.nchp = nchp;
#endif
#if READER == 0 || READER == 1 || READER == 5
  const CUtensorMap xmap = make_xmap(x.data_ptr(), M, K, M);
#endif
#if READER == 0
  const int grid = N / 64 * 2;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(ovcap == 1024, "bls16 ovcap ", ovcap);
  if (M <= 16)
    launchc_bls16<16, 5, 4, 2, 64, 16, true, 1024>(xmap, p, grid, st);
  else  // S11: the 32-token tile, as the HL12 leaf takes m 17-32
    launchc_bls16<32, 5, 4, 2, 64, 16, true, 1024>(xmap, p, grid, st);
#elif READER == 1
  const int grid = (int)(N / TR) * S;
  const auto stream = at::cuda::getCurrentCUDAStream();
  lk_launch_qb<32, ST, BC, S, TR, ES, true, 1024>(xmap, p, grid, stream);
#elif READER == 5
  lp8_launch<2, 1024>(xmap, p, 128, at::cuda::getCurrentCUDAStream());
#endif
#if READER == 0 || READER == 1 || READER == 5
  return out;
}
#endif
#if READER == 0
namespace li_o1s {

constexpr int kMainWarps = 16;
constexpr int kNCW = 2;
constexpr int kThreads = (kMainWarps + kNCW) * 32;
constexpr int kTiles = 128;
constexpr int NTOK = 8, NH = 1, NJ = 1, BC = 4, ES = 16, nst = 4;
constexpr int kChunkBytes = 6144, kRecordBytes = 24704;
constexpr int kTailGroupBytes = (nst - 1) * kChunkBytes;
constexpr int kCdOffset = 256, kCdBytes = NTOK * 256;
constexpr int kFooterOffset = kCdOffset + kCdBytes;
constexpr int kFooterBytes = nst * ES * 8;
constexpr int kXOffset = kFooterOffset + kFooterBytes;
constexpr int kXBytes = 1024 * 2;
constexpr int kWBarOffset = 8;
constexpr int kWOffset = kXOffset + kXBytes;
constexpr int kWBytes = nst * kRecordBytes;
constexpr int kMainXOffset = kWOffset + kWBytes;
constexpr int kMainXBytes = kXBytes;
constexpr int kSharedBytes = kMainXOffset + kMainXBytes;
static_assert(kThreads == 576 && kWOffset == 4864 && kMainXOffset == 103680
              && kSharedBytes == 105728,
              "fixed O1 projection geometry");
static_assert(kWBarOffset + nst * 4 * 8 <= kCdOffset && kWOffset % 128 == 0
              && kRecordBytes % 128 == 0 && kMainXOffset % 128 == 0,
              "disjoint aligned barriers and records");

struct Params {
  void* out;
  int M, N, K;
  const uint8_t* wc;
  const uint8_t* footers;
  const uint8_t* x;
  uint32_t luta, lutb;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
// 8 weights: low bytes l0 (weights 0-3) / l1 (4-7), word w -> bf16 pairs (0, 1) (2, 3) (4, 5) (6, 7)
__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & 0x87878787u) + luta;
  const uint32_t h1 = (r & 0x87878787u) + luta;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}

// Same W vector coordinates, read from the acquired original shared record.
__device__ __forceinline__ uint4 load_w128(uint32_t address) {
  uint4 value;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "r"(address) : "memory");
  return value;
}
__device__ __forceinline__ uint32_t load_x32(uint32_t address) {
  uint32_t value;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
  return value;
}
// XOR within each 32-word row; the transform is its own inverse.
__device__ __forceinline__ uint32_t main_x_word(uint32_t j) {
  return j ^ (((j >> 5) & 3u) << 2);
}
// Providers 8*m+g supply row g for matrix m. Destination lane 4*g+t
// receives the original B pair at H+(m>>1), with packed half m&1.
template <int H>
__device__ __forceinline__ uint4 load_x4(uint32_t stage_u, int lane) {
  const uint32_t provider_owner = (uint32_t)((lane & 7) >> 1);
  const uint32_t provider_h = (uint32_t)((lane >> 4) & 1);
  const uint32_t provider_half = (uint32_t)((lane >> 3) & 1);
  const uint32_t j = provider_owner * 32 + 8 * (H + provider_h) + 4 * provider_half;
  const uint32_t address = stage_u + 4 * main_x_word(j);
  uint4 value;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "r"(address) : "memory");
  return value;
}


// Same Cd fragment address as the retained correction walk, at live token zero.
__device__ __forceinline__ uint32_t cd_address(uint32_t cd_u, int row) {
  return cd_u + (uint32_t)((((row >> 4) * 32 + (row & 7) * 4) * 16) + ((row >> 3) & 1) * 8);
}

// Exact original two-owner selection, paired correction arithmetic and Cd RMW.
// The only copied-walk address change is the supplied independent barrier address.
__device__ __forceinline__ void correct(const Params& p, int cw, int lane,
    uint32_t cd_u, uint32_t corr_u, uint32_t cx_u, uint32_t bar_u) {
  for (int i = lane; i < NH * NJ * 128; i += 32)
    if (((i & 127) >> 5) % kNCW == cw) asm volatile("st.shared.v4.f32 [%0], {%1, %1, %1, %1};" ::"r"(cd_u + (uint32_t)i * 16), "f"(0.f) : "memory");
  __syncwarp();
  const int mt = min(p.M, NTOK);
  mbar_wait(bar_u, 0);
  for (int s = 0; s < nst; ++s) {
    int2 a = make_int2(-1, 0);
    if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(a.x), "=r"(a.y) : "r"(corr_u + (s * ES + lane) * 8));
    unsigned em = __ballot_sync(0xffffffffu, a.x >= 0 && ((((a.x >> 16) & 63) >> 4) % kNCW) == cw);  // its blocks' escapes
    // two escapes at a time: independent loads, one read-modify-write of Cd when both are in the same row
    while (em) {
      const int e0 = __ffs(em) - 1;
      em &= em - 1;
      const bool two = em != 0;  // warp-uniform
      const int e1 = two ? __ffs(em) - 1 : e0;
      if (two) em &= em - 1;
      const int ax0 = __shfl_sync(0xffffffffu, a.x, e0), ay0 = __shfl_sync(0xffffffffu, a.y, e0);
      int ax1 = __shfl_sync(0xffffffffu, a.x, e1), ay1 = __shfl_sync(0xffffffffu, a.y, e1);
      if (!two) {  // a lone last escape: the second is a copy of it with no correction
        ax1 = ax0;
        ay1 = 0;
      }
      const int kl0 = ax0 & 0xFFFF, kk0 = kl0 & 63, r0e = ax0 >> 16, kl1 = ax1 & 0xFFFF, kk1 = kl1 & 63, r1e = ax1 >> 16;
      const uint32_t xb0 = cx_u + (uint32_t)((s * BC * 64 + kl0) * 2), xb1 = cx_u + (uint32_t)((s * BC * 64 + kl1) * 2);
      const float wv0 = __uint_as_float((uint32_t)ay0 & 0xFFFF0000u), wq0 = __uint_as_float((uint32_t)ay0 << 16);
      const float wv1 = __uint_as_float((uint32_t)ay1 & 0xFFFF0000u), wq1 = __uint_as_float((uint32_t)ay1 << 16);
      const uint32_t cb0 = cd_u + (uint32_t)((((r0e >> 6) * NJ) * 128 + ((r0e & 63) >> 4) * 32 + (r0e & 7) * 4) * 16 + ((r0e >> 3) & 1) * 8);
      const uint32_t cb1 = cd_u + (uint32_t)((((r1e >> 6) * NJ) * 128 + ((r1e & 63) >> 4) * 32 + (r1e & 7) * 4) * 16 + ((r1e >> 3) & 1) * 8);
      const bool same = r0e == r1e;
      for (int tok = lane; tok < mt; tok += 32) {
        uint16_t x0r, x1r;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x0r)
                     : "r"(xb0 + (uint32_t)(tok * p.K * 2)));
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(x1r)
                     : "r"(xb1 + (uint32_t)(tok * p.K * 2)));
        const float xv0 = __uint_as_float((uint32_t)x0r << 16), xv1 = __uint_as_float((uint32_t)x1r << 16);
        const float c0 = fmaf(wv0, xv0, -(wq0 * xv0)), c1 = two ? fmaf(wv1, xv1, -(wq1 * xv1)) : 0.f;
        const uint32_t to = (uint32_t)(((tok >> 3) * 128 + ((tok & 7) >> 1)) * 16 + (tok & 1) * 4);
        if (same) {
          float cv;
          asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv) : "r"(cb0 + to) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv + (c0 + c1)) : "memory");
        } else {
          float cv0, cv1;
          asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv0) : "r"(cb0 + to) : "memory");
          asm volatile("ld.shared.f32 %0, [%1];" : "=f"(cv1) : "r"(cb1 + to) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb0 + to), "f"(cv0 + c0) : "memory");
          asm volatile("st.shared.f32 [%0], %1;" ::"r"(cb1 + to), "f"(cv1 + c1) : "memory");
        }
      }
    }
  }
  __syncwarp();
}

// Packed A rows g/g+8 and B column g use the existing dec8h/X coordinates.
// Only diagonal C[g,g] and C[g+8,g] are selected after the FP32 MMA chain.
template <bool Stream>
__device__ __forceinline__ void mma_step(uint32_t low0, uint32_t low1, uint32_t selectors,
    const Params& p, uint32_t x0, uint32_t x1, float& a0, float& a1, float& a2, float& a3,
    uint32_t& cs0, uint32_t& cs1) {
  if constexpr (Stream) {
    cs0 ^= x0;
    cs1 ^= x1;
  } else {
    const uint4 w = dec8h(low0, low1, selectors, p.luta, p.lutb);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                 : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(x0), "r"(x1));
  }
}

template <bool Stream>
__global__ void __launch_bounds__(kThreads, 1) kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t li_o1s_smem[];
  const uint32_t base_u = smem_u32(li_o1s_smem);
  const uint32_t cd_u = base_u + kCdOffset;
  const uint32_t corr_u = base_u + kFooterOffset;
  const uint32_t cx_u = base_u + kXOffset;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x;

  // Keep the four original W0 pieces before the unchanged footer/X copies.
  // Each later group request contains W1-W3 payloads; group3 ends with all three suffixes.
  if (threadIdx.x == kMainWarps * 32) {
    mbar_init(base_u, 1);
    #pragma unroll
    for (int b = 0; b < nst * 4; ++b)
      mbar_init(base_u + kWBarOffset + b * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t wb = base_u + kWBarOffset + g * 8;
      const uint32_t bytes = kChunkBytes + (g == 3 ? 128 : 0);
      mbar_expect_tx(wb, bytes);
      bulk_load(base_u + kWOffset + g * kChunkBytes,
                p.wc + (size_t)tile * kRecordBytes + g * kChunkBytes, bytes, wb, pol_w);
    }
    mbar_expect_tx(base_u, kFooterBytes + kXBytes);
    bulk_load(corr_u, p.footers + (size_t)tile * kFooterBytes, kFooterBytes, base_u, pol_w);
    bulk_load(cx_u, p.x, kXBytes, base_u, pol_x);
    #pragma unroll
    for (int s = 1; s < nst; ++s)
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t wb = base_u + kWBarOffset + (s * 4 + g) * 8;
        mbar_expect_tx(wb, kChunkBytes);
        bulk_load(base_u + kWOffset + kRecordBytes + g * kTailGroupBytes + (s - 1) * kChunkBytes,
                  p.wc + (size_t)kTiles * kRecordBytes + (size_t)tile * (nst - 1) * kRecordBytes
                       + g * kTailGroupBytes + (s - 1) * kChunkBytes, kChunkBytes, wb, pol_w);
      }
  }
  __syncthreads();

  if (warp >= kMainWarps) {
    const int cw = warp - kMainWarps;
    correct(p, cw, lane, cd_u, corr_u, cx_u, base_u);
    if constexpr (Stream) {
      // One extra read per lane makes every live Cd row observable in the stream.
      const int row = cw * 16 + (lane & 15) + (lane >> 4) * 32;
      uint32_t bits;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(bits) : "r"(cd_address(cd_u, row)) : "memory");
      const uint32_t checksum = __reduce_add_sync(0xffffffffu, bits);
      if (lane == 0) reinterpret_cast<uint32_t*>(p.out)[(size_t)tile * 18 + warp] = checksum;
    }
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kThreads) : "memory");
    return;
  }

  // Keep the original dense copy for correction. Main threads acquire its
  // existing footer/X barrier, then publish one packed word each into the
  // separate software layout. Correction warps do not join barrier 9.
  mbar_wait(base_u, 0);
  const uint32_t mx_u = base_u + kMainXOffset;
  const uint32_t j = (uint32_t)threadIdx.x;
  const uint32_t x_word = load_x32(cx_u + j * 4);
  asm volatile("st.shared.u32 [%0], %1;"
               ::"r"(mx_u + main_x_word(j) * 4), "r"(x_word) : "memory");
  asm volatile("barrier.cta.sync 9, %0;" ::"n"(kMainWarps * 32) : "memory");

  // Four original K owners share one warp. Its four physical rows use the
  // original A fragments and X32 operands; the useful C outputs are diagonal.
  const int owner = lane >> 3;
  const int row_group = (lane >> 2) & 1;
  const int kt = lane & 3;
  const int old_warp = warp >> 2;
  const int old_g = 2 * (warp & 3) + row_group;
  const int old_lane = old_g * 4 + kt;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
  float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
  float u0 = 0.f, u1 = 0.f, u2 = 0.f, u3 = 0.f;
  uint32_t cs0 = 0, cs1 = 0, cs2 = 0, cs3 = 0;
  #pragma unroll 4
  for (int s = 0; s < nst; ++s) {
    mbar_wait(base_u + kWBarOffset + (s * 4 + old_warp) * 8, 0);
    const uint32_t w = base_u + kWOffset
                     + (s == 0 ? old_warp * kChunkBytes
                               : kRecordBytes + old_warp * kTailGroupBytes + (s - 1) * kChunkBytes)
                     + owner * 1536 + old_lane * 16;
    const uint4 low0 = load_w128(w);
    const uint4 low1 = load_w128(w + 512);
    const uint4 selectors = load_w128(w + 1024);
    if constexpr (Stream) {
      cs0 ^= low0.x ^ low1.x ^ selectors.x;
      cs1 ^= low0.y ^ low1.y ^ selectors.y;
      cs2 ^= low0.z ^ low1.z ^ selectors.z;
      cs3 ^= low0.w ^ low1.w ^ selectors.w;
    }
    const uint32_t x_stage_u = mx_u + (uint32_t)s * 512;
    const uint4 x01 = load_x4<0>(x_stage_u, lane);
    mma_step<Stream>(low0.x, low0.y, selectors.x, p, x01.x, x01.y, a0, a1, a2, a3, cs0, cs1);
    mma_step<Stream>(low0.z, low0.w, selectors.y, p, x01.z, x01.w, q0, q1, q2, q3, cs0, cs1);
    const uint4 x23 = load_x4<2>(x_stage_u, lane);
    mma_step<Stream>(low1.x, low1.y, selectors.z, p, x23.x, x23.y, r0, r1, r2, r3, cs0, cs1);
    mma_step<Stream>(low1.z, low1.w, selectors.w, p, x23.z, x23.w, u0, u1, u2, u3, cs0, cs1);
  }
  a0 = (a0 + q0) + (r0 + u0), a1 = (a1 + q1) + (r1 + u1), a2 = (a2 + q2) + (r2 + u2), a3 = (a3 + q3) + (r3 + u3);
  if constexpr (Stream) {
    const uint32_t checksum = __reduce_add_sync(0xffffffffu, cs0 ^ cs1 ^ cs2 ^ cs3);
    if (lane == 0) reinterpret_cast<uint32_t*>(p.out)[(size_t)tile * 18 + warp] = checksum;
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kThreads) : "memory");
  } else {
    // For g=lane/4, diagonal C is in lane j(g)=4*g+g/2. Even g uses
    // C0/C2, odd g uses C1/C3. All lanes execute the six peer shuffles.
    const int g = lane >> 2;
    const float d0 = (g & 1) ? a1 : a0;
    const float d1 = (g & 1) ? a3 : a2;
    const int peer0 = row_group * 4;
    const int peer1 = row_group * 4 + 9;
    const int peer2 = row_group * 4 + 18;
    const int peer3 = row_group * 4 + 27;
    // Preserve the original FP32 owner association: lower 0+1+2+3,
    // upper 1+0+2+3. The MMA dot association differs from scalar FMA.
    float v0 = d0, v1 = d1;
    v0 = __fadd_rn(v0, __shfl_sync(0xffffffffu, d0, peer1));
    v0 = __fadd_rn(v0, __shfl_sync(0xffffffffu, d0, peer2));
    v0 = __fadd_rn(v0, __shfl_sync(0xffffffffu, d0, peer3));
    v1 = __fadd_rn(v1, __shfl_sync(0xffffffffu, d1, peer0));
    v1 = __fadd_rn(v1, __shfl_sync(0xffffffffu, d1, peer2));
    v1 = __fadd_rn(v1, __shfl_sync(0xffffffffu, d1, peer3));
    asm volatile("barrier.cta.sync 10, %0;" ::"n"(kThreads) : "memory");
    const int row0 = old_warp * 16 + old_g;
    auto* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    if (lane == peer0 || lane == peer1) {
      const int row = lane == peer0 ? row0 : row0 + 8;
      float c;
      asm volatile("ld.shared.f32 %0, [%1];" : "=f"(c) : "r"(cd_address(cd_u, row)) : "memory");
      out[(size_t)tile * 64 + row] = __float2bfloat16_rn(__fadd_rn(lane == peer0 ? v0 : v1, c));
    }
  }
}

}  // namespace li_o1s

torch::Tensor li_o1s_gemm(torch::Tensor wc, torch::Tensor x, torch::Tensor footers,
    int64_t N, int64_t luta, int64_t lutb) {
  using namespace li_o1s;
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto out = torch::empty({1,N}, x.options());
  Params p;
  p.out = out.data_ptr(); p.M = 1; p.N = 8192; p.K = 1024;
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.footers = reinterpret_cast<const uint8_t*>(footers.data_ptr());
  p.x = reinterpret_cast<const uint8_t*>(x.data_ptr());
  p.luta = (uint32_t)luta; p.lutb = (uint32_t)lutb;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const cudaError_t attr = cudaFuncSetAttribute(kernel<false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
  TORCH_CHECK(attr == cudaSuccess, "O1 row-group bound shared-memory opt-in");
  kernel<false><<<kTiles, kThreads, kSharedBytes, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "O1 row-group bound launch");
#elif READER == 1
torch::Tensor lk_ob_gemm(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t la, int64_t nbase4) {
  using namespace lkw;
  TORCH_CHECK(x.dim() == 2);
  const int M = x.size(0), K = x.size(1);
  TORCH_CHECK(x.is_cuda() && wc.is_cuda() && x.device() == wc.device());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && wc.scalar_type() == torch::kUInt8);
  TORCH_CHECK(x.is_contiguous() && wc.is_contiguous() && M >= 17 && M <= 32);
  TORCH_CHECK((uintptr_t)x.data_ptr() % 16 == 0 && (uintptr_t)wc.data_ptr() % 16 == 0);
  TORCH_CHECK(N > 0 && N % 64 == 0 && K == 1024);
  TORCH_CHECK(wc.numel() == (int64_t)((K + 255) / 256) * (N / 64) * (1152 + 4 * 5632));
  auto out = torch::empty({M, N}, x.options());
  Params p = {};
  p.out = out.data_ptr(); p.M = M; p.N = N; p.K = K;
  p.wc = wc.data_ptr<uint8_t>(); p.luta = (uint32_t)la; p.lutb = (uint32_t)nbase4;
  p.xbox_bytes = M * 128; p.nchp = ((K + 255) / 256) * 4;
  CUtensorMap xm = make_xmap(x.data_ptr(), M, K, M);
  TORCH_CHECK(p.lutb != 0xffffffffu && p.nchp == 16);  // nst == nk == 4 < ST: slot 4 stays dead
  lk_launch_ob(xm, p, N / 64, at::cuda::getCurrentCUDAStream());
#endif
#if READER == 0 || READER == 1
  return out;
}
#endif
#if READER == 0


#endif
"""

_B37_READER_CUDA = "#define READER 0\n" + _READER_LINEAGE_CUDA + "#undef READER\n"

_B37_PARTIAL256_CUDA = "#define BASE 2\n" + _BASE_LINEAGE_CUDA + "#undef BASE\n"

_B37_D22_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace skbq {

constexpr int kCW = 16;
constexpr int kCT = kCW * 32;
constexpr int kThreads = kCT + 64;
constexpr int kCB = 4;
constexpr int kUnit = 864;
constexpr int kStage = kCW * kUnit;   // one k32 step of every warp
constexpr int kDKX = 8;               // x ring depth (steps)
constexpr int kST = 6;                // shared-memory stages

__device__ __forceinline__ void ldx_if(uint4& v, const void* p, bool pred) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n}"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"((int)pred));
}
__device__ __forceinline__ int2 ld_int2(const void* p) {
  int2 v;
  asm volatile("ld.global.nc.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
// hl12 decode (as skb::dec8h)
__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  const uint32_t h0 = __byte_perm(luta, lutb, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(luta, lutb, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}

__device__ __forceinline__ void epi_sync() { asm volatile("barrier.cta.sync 2, %0;" ::"n"(kCT + 32) : "memory"); }

struct Params {
  const uint8_t* ws;
  const int2* esc;
  const int2* escx;
  int Ec, Ecx;
  uint32_t luta, lutb; // hl12 table
  const __nv_bfloat16* x;  // [M, K]
  void* out;           // [M, N] bf16
  int M, N, K, T, NBM;
  const int2* corr;
  int R;
};

template <int NT8>
__global__ void __launch_bounds__(kThreads, 1) skbq_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[kST], empty[kST]
  uint8_t* ring = smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int T = p.T;
  if (threadIdx.x == 0) {
    {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      const int s = 0;

        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + b) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol) : "memory");
      
    }
    for (int i = 0; i < kST; ++i) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCW * 32));  // every lane arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == kCW) {

    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = 1; s < T; ++s) {  // stage 0 went out at entry
        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + b) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol) : "memory");
      }
    }
    return;
  }
  const int M = p.M;

  if (warp == kCW + 1) {

    float cs[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) cs[t] = 0.f;
    const int2* cp = p.corr + (size_t)b * p.R * 32 + lane;
    for (int s0 = 0; s0 < p.R; s0 += kCB) {
      int2 en[kCB];
#pragma unroll
      for (int j = 0; j < kCB; ++j) en[j] = s0 + j < p.R ? ld_int2(cp + (s0 + j) * 32) : make_int2(-1, 0);
      uint32_t xb[kCB][8];
#pragma unroll
      for (int j = 0; j < kCB; ++j)
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xb[j][t] = 0;
          if (en[j].x >= 0 && t < M) xb[j][t] = ld_u16(p.x + (size_t)t * p.K + (en[j].x & 0xFFFF));
        }
#pragma unroll
      for (int j = 0; j < kCB; ++j) {
        if (en[j].x < 0) continue;
        const float wv = __uint_as_float((uint32_t)en[j].y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)en[j].y << 16);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const float xv = __uint_as_float(xb[j][t] << 16);
          cs[t] += fmaf(wv, xv, -(wq * xv));  // both products exact in fp32
        }
      }
    }
    float* C = reinterpret_cast<float*>(ring + kST * kStage) + kCW * M * (20 + 2);
#pragma unroll
    for (int t = 0; t < 8; ++t)
      if (t < M && lane < 18) C[t * 18 + lane] = cs[t];
    epi_sync();
    return;
  }
  const int jw0 = warp * T;

  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + jw0 * 32) + (lane & 3);
  }
  uint4 xr[kDKX][NT8];
#pragma unroll
  for (int d = 0; d < kDKX; ++d)
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      xr[d][q] = make_uint4(0, 0, 0, 0);
      ldx_if(xr[d][q], xp[q] + d * 4, d < T);
    }
  float accm[NT8][4], accx[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) accm[q][i] = accx[q][i] = 0.f;
  const uint32_t wo = (uint32_t)(warp * kUnit);
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int slot = t % kST;
      mbar_wait(full_u + 8 * slot, (t / kST) & 1);
      const uint32_t at = ring_u + slot * kStage + wo;
      uint4 sm;
      uint2 ex, sx;
      uint32_t cx;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(sm.x), "=r"(sm.y), "=r"(sm.z), "=r"(sm.w) : "r"(at + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(ex.x), "=r"(ex.y) : "r"(at + 512 + lane * 8));
      // the extra rows ride in rows 0-1 of a second fragment (lanes 0-7); lanes 8-31 repeat them, never stored
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sx.x), "=r"(sx.y) : "r"(at + 768 + (lane & 7) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cx) : "r"(at + 832 + (lane & 7) * 4));
      const uint4 a0 = dec8h(sm.x, sm.y, ex.x, p.luta, p.lutb);
      const uint4 a1 = dec8h(sm.z, sm.w, ex.y, p.luta, p.lutb);
      const uint4 dx = dec8h(sx.x, sx.y, cx, p.luta, p.lutb);

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      const uint4 x0 = make_uint4(dx.x, 0u, dx.y, 0u), x1 = make_uint4(dx.z, 0u, dx.w, 0u);
#pragma unroll
      for (int q = 0; q < NT8; ++q) {
        mma_bf16(accm[q], a0, xr[d][q].x, xr[d][q].y);
        mma_bf16(accm[q], a1, xr[d][q].z, xr[d][q].w);
        mma_bf16(accx[q], x0, xr[d][q].x, xr[d][q].y);
        mma_bf16(accx[q], x1, xr[d][q].z, xr[d][q].w);
      }
      const int nx = t + kDKX;
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx_if(xr[d][q], xp[q] + nx * 4, nx < T);
    }

  }

  constexpr int PS = 20;
  float* P = reinterpret_cast<float*>(ring + kST * kStage);
  float* PX = P + kCW * M * PS;
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) {
        P[(warp * M + tok) * PS + gq] = accm[q][0];
        P[(warp * M + tok) * PS + gq + 8] = accm[q][2];
        if (gq < 2) PX[(warp * M + tok) * 2 + gq] = accx[q][0];
      }
      if (tok + 1 < M) {
        P[(warp * M + tok + 1) * PS + gq] = accm[q][1];
        P[(warp * M + tok + 1) * PS + gq + 8] = accm[q][3];
        if (gq < 2) PX[(warp * M + tok + 1) * 2 + gq] = accx[q][1];
      }
    }
  }
  epi_sync();
  const float* C = PX + kCW * M * 2;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);

  for (int c = threadIdx.x; c < M * 9; c += kCT) {
    const int tok = c / 9, pr = c - tok * 9;
    const float* src = pr < 8 ? P + tok * PS + 2 * pr : PX + tok * 2;
    const int stride = pr < 8 ? M * PS : M * 2;
    const int cr = pr < 8 ? 2 * pr : 16;
    float v0 = C[tok * 18 + cr], v1 = C[tok * 18 + cr + 1];
#pragma unroll
    for (int w = 0; w < kCW; ++w) {
      v0 += src[w * stride];
      v1 += src[w * stride + 1];
    }
    const int row = pr < 8 ? b * 16 + 2 * pr : 16 * p.NBM + 2 * b;
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + row) = __floats2bfloat162_rn(v0, v1);
  }
}


template <int NT8>
__global__ void __launch_bounds__(kThreads, 1) skbq_quarter_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[4][kST], empty[4][kST]
  uint8_t* ring = smem + 512;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + 4 * kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int T = p.T;
  constexpr int kQuarter = kStage / 4;
  const int quarter = warp >> 2;
  if (threadIdx.x == 0) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * h * kST));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint32_t full0 = full_u + 8 * h * kST;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full0), "n"(kQuarter) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + h * kQuarter), "l"(p.ws + (size_t)b * kStage + h * kQuarter), "n"(kQuarter),
                     "r"(full0), "l"(pol) : "memory");
    }
    for (int i = 0; i < 4 * kST; ++i) {
      if (i % kST != 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCT / 4));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == kCW) {

    if (lane < 4) {
      const int h = lane;
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = 1; s < T; ++s) {
        const int slot = s % kST;
        const uint32_t full = full_u + 8 * (h * kST + slot);
        const uint32_t empty = empty_u + 8 * (h * kST + slot);
        if (s >= kST) mbar_wait(empty, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full), "n"(kQuarter) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage + h * kQuarter),
                       "l"(p.ws + ((size_t)s * gridDim.x + b) * kStage + h * kQuarter), "n"(kQuarter),
                       "r"(full), "l"(pol) : "memory");
      }
    }
    return;
  }
  const int M = p.M;

  if (warp == kCW + 1) {

    float cs[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) cs[t] = 0.f;
    const int2* cp = p.corr + (size_t)b * p.R * 32 + lane;
    for (int s0 = 0; s0 < p.R; s0 += kCB) {
      int2 en[kCB];
#pragma unroll
      for (int j = 0; j < kCB; ++j) en[j] = s0 + j < p.R ? ld_int2(cp + (s0 + j) * 32) : make_int2(-1, 0);
      uint32_t xb[kCB][8];
#pragma unroll
      for (int j = 0; j < kCB; ++j)
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xb[j][t] = 0;
          if (en[j].x >= 0 && t < M) xb[j][t] = ld_u16(p.x + (size_t)t * p.K + (en[j].x & 0xFFFF));
        }
#pragma unroll
      for (int j = 0; j < kCB; ++j) {
        if (en[j].x < 0) continue;
        const float wv = __uint_as_float((uint32_t)en[j].y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)en[j].y << 16);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const float xv = __uint_as_float(xb[j][t] << 16);
          cs[t] += fmaf(wv, xv, -(wq * xv));  // both products exact in fp32
        }
      }
    }
    float* C = reinterpret_cast<float*>(ring + kST * kStage) + kCW * M * (20 + 2);
#pragma unroll
    for (int t = 0; t < 8; ++t)
      if (t < M && lane < 18) C[t * 18 + lane] = cs[t];
    epi_sync();
    return;
  }
  const int jw0 = warp * T;

  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + jw0 * 32) + (lane & 3);
  }
  uint4 xr[kDKX][NT8];
#pragma unroll
  for (int d = 0; d < kDKX; ++d)
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      xr[d][q] = make_uint4(0, 0, 0, 0);
      ldx_if(xr[d][q], xp[q] + d * 4, d < T);
    }
  float accm[NT8][4], accx[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) accm[q][i] = accx[q][i] = 0.f;
  const uint32_t wo = (uint32_t)(warp * kUnit);
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int slot = t % kST;
      mbar_wait(full_u + 8 * (quarter * kST + slot), (t / kST) & 1);
      const uint32_t at = ring_u + slot * kStage + wo;
      uint4 sm;
      uint2 ex, sx;
      uint32_t cx;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(sm.x), "=r"(sm.y), "=r"(sm.z), "=r"(sm.w) : "r"(at + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(ex.x), "=r"(ex.y) : "r"(at + 512 + lane * 8));
      // the extra rows ride in rows 0-1 of a second fragment (lanes 0-7); lanes 8-31 repeat them, never stored
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sx.x), "=r"(sx.y) : "r"(at + 768 + (lane & 7) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cx) : "r"(at + 832 + (lane & 7) * 4));
      const uint4 a0 = dec8h(sm.x, sm.y, ex.x, p.luta, p.lutb);
      const uint4 a1 = dec8h(sm.z, sm.w, ex.y, p.luta, p.lutb);
      const uint4 dx = dec8h(sx.x, sx.y, cx, p.luta, p.lutb);

      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (t + kST < T) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * (quarter * kST + slot)) : "memory");
      const uint4 x0 = make_uint4(dx.x, 0u, dx.y, 0u), x1 = make_uint4(dx.z, 0u, dx.w, 0u);
#pragma unroll
      for (int q = 0; q < NT8; ++q) {
        mma_bf16(accm[q], a0, xr[d][q].x, xr[d][q].y);
        mma_bf16(accm[q], a1, xr[d][q].z, xr[d][q].w);
        mma_bf16(accx[q], x0, xr[d][q].x, xr[d][q].y);
        mma_bf16(accx[q], x1, xr[d][q].z, xr[d][q].w);
      }
      const int nx = t + kDKX;
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx_if(xr[d][q], xp[q] + nx * 4, nx < T);
    }

  }

  constexpr int PS = 20;
  float* P = reinterpret_cast<float*>(ring + kST * kStage);
  float* PX = P + kCW * M * PS;
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) {
        P[(warp * M + tok) * PS + gq] = accm[q][0];
        P[(warp * M + tok) * PS + gq + 8] = accm[q][2];
        if (gq < 2) PX[(warp * M + tok) * 2 + gq] = accx[q][0];
      }
      if (tok + 1 < M) {
        P[(warp * M + tok + 1) * PS + gq] = accm[q][1];
        P[(warp * M + tok + 1) * PS + gq + 8] = accm[q][3];
        if (gq < 2) PX[(warp * M + tok + 1) * 2 + gq] = accx[q][1];
      }
    }
  }
  epi_sync();
  const float* C = PX + kCW * M * 2;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);

  for (int c = threadIdx.x; c < M * 9; c += kCT) {
    const int tok = c / 9, pr = c - tok * 9;
    const float* src = pr < 8 ? P + tok * PS + 2 * pr : PX + tok * 2;
    const int stride = pr < 8 ? M * PS : M * 2;
    const int cr = pr < 8 ? 2 * pr : 16;
    float v0 = C[tok * 18 + cr], v1 = C[tok * 18 + cr + 1];
#pragma unroll
    for (int w = 0; w < kCW; ++w) {
      v0 += src[w * stride];
      v1 += src[w * stride + 1];
    }
    const int row = pr < 8 ? b * 16 + 2 * pr : 16 * p.NBM + 2 * b;
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + row) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int NT8>
static void launch(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = skbq_kernel<NT8>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skbq smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skbq launch");
}


template <int NT8>
static void launch_quarter(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = skbq_quarter_kernel<NT8>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skbq smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skbq launch");
}


template <bool ByteIndex>
__device__ __forceinline__ uint4 decode167(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  if constexpr (!ByteIndex) return dec8h(l0, l1, w, luta, lutb);
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & 0x87878787u) + luta;
  const uint32_t h1 = (r & 0x87878787u) + luta;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}

template <int NT8, bool XS = false>  // F132: XS (M == 1) takes x through one bulk copy into shared memory
__global__ void __launch_bounds__(XS ? kThreads + 64 : kThreads, 1) skbq_byte_index_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[4][kST], empty[4][kST]
  uint8_t* ring = smem + 512;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + 4 * kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int T = p.T;
  if constexpr (XS) __builtin_assume(p.T > 0 && p.T <= 128 && (p.T % 8) == 0);
  constexpr int kQuarter = kStage / 4;
  constexpr int kQb = XS ? 3072 : kQuarter, kSb = 4 * kQb;
  const uint8_t* wsrc = XS ? p.ws + (size_t)T * p.NBM * kStage : p.ws;
  const int quarter = warp >> 2;
  // F132: x [M][K] bf16 after the partials and corrections (128 B aligned), on its own barrier after empty[4][kST]
  const uint32_t xbar_u = smem_u32(bars + 8 * kST);
  const uint32_t xs_u = ring_u + (uint32_t)(kST * kStage + (kCW * (XS ? 1 : p.M) * (20 + 2) * 4 + (XS ? 1 : p.M) * 18 * 4 + 127) / 128 * 128);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * h * kST));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint32_t full0 = full_u + 8 * h * kST;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full0), "n"(kQb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + h * kQuarter), "l"(wsrc + (size_t)b * kSb + h * kQb), "n"(kQb),
                     "r"(full0), "l"(pol) : "memory");
    }
    if constexpr (XS) {  // F132: then x
      uint64_t pol_x;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(xbar_u));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(xbar_u + 8));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(xbar_u), "r"((XS ? 1 : p.M) * p.K * 2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(xs_u), "l"(p.x), "r"((XS ? 1 : p.M) * p.K * 2), "r"(xbar_u), "l"(pol_x) : "memory");
    }
    for (int i = 0; i < 4 * kST; ++i) {
      if (i % kST != 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCT / 4));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == kCW) {

    if (lane < 4) {
      const int h = lane;
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      for (int s = 1; s < T; ++s) {
        const int slot = s % kST;
        const uint32_t full = full_u + 8 * (h * kST + slot);
        const uint32_t empty = empty_u + 8 * (h * kST + slot);
        if (s >= kST) mbar_wait(empty, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full), "n"(kQb) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage + h * kQuarter),
                       "l"(wsrc + ((size_t)s * gridDim.x + b) * kSb + h * kQb), "n"(kQb),
                       "r"(full), "l"(pol) : "memory");
        if (XS && h == 0 && s + 1 == kST) {  // G105: then this CTA's extra rows
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(xbar_u + 8), "r"(T * 1536) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                       ::"r"(xs_u + (XS ? 1 : p.M) * p.K * 2), "l"(wsrc + (size_t)T * p.NBM * kSb + (size_t)b * T * 1536), "r"(T * 1536),
                         "r"(xbar_u + 8), "l"(pol) : "memory");
        }
      }
    }
    return;
  }
  const int M = (XS ? 1 : p.M);

  if (warp == kCW + 1) {

    float cs[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) cs[t] = 0.f;
    const int2* cp = p.corr + (size_t)b * p.R * 32 + lane;
    if constexpr (XS) mbar_wait(xbar_u, 0);
    for (int s0 = 0; s0 < p.R; s0 += kCB) {
      int2 en[kCB];
#pragma unroll
      for (int j = 0; j < kCB; ++j) en[j] = s0 + j < p.R ? ld_int2(cp + (s0 + j) * 32) : make_int2(-1, 0);
      uint32_t xb[kCB][8];
#pragma unroll
      for (int j = 0; j < kCB; ++j)
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xb[j][t] = 0;
          if (en[j].x >= 0 && t < M) {
            if constexpr (XS) {  // F132: the escapes' x from shared memory
              uint16_t v;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xs_u + (uint32_t)((t * p.K + (en[j].x & 0xFFFF)) * 2)));
              xb[j][t] = v;
            } else {
              xb[j][t] = ld_u16(p.x + (size_t)t * p.K + (en[j].x & 0xFFFF));
            }
          }
        }
#pragma unroll
      for (int j = 0; j < kCB; ++j) {
        if (en[j].x < 0) continue;
        const float wv = __uint_as_float((uint32_t)en[j].y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)en[j].y << 16);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const float xv = __uint_as_float(xb[j][t] << 16);
          cs[t] += fmaf(wv, xv, -(wq * xv));  // both products exact in fp32
        }
      }
    }
    float* C = reinterpret_cast<float*>(ring + kST * kStage) + kCW * M * (20 + 2);
#pragma unroll
    for (int t = 0; t < 8; ++t)
      if (t < M && lane < 18) C[t * 18 + lane] = cs[t];
    asm volatile("barrier.cta.sync 2, %0;" ::"n"(XS ? kCT + 96 : kCT + 32) : "memory");
    return;
  }
  if (XS && warp > kCW + 1) {
    const int e = warp - kCW - 2, g = lane >> 2;
    const uint8_t* xq = ring + (xs_u - ring_u) + (8 * e + g) * T * 64 + (lane & 3) * 16;
    const uint8_t* uq = ring + (xs_u - ring_u) + M * p.K * 2 + (8 * e + (lane >> 3)) * 96 + (lane & 7) * 8;
    float acc[4] = {};
    mbar_wait(xbar_u, 0);
    mbar_wait(xbar_u + 8, 0);
    for (int t = 0; t < T; ++t) {
      const uint4 xv = *reinterpret_cast<const uint4*>(xq + t * 64);
      const uint8_t* u = uq + t * 1536;
      const uint2 s0 = *reinterpret_cast<const uint2*>(u), s1 = *reinterpret_cast<const uint2*>(u + 384);
      const uint32_t c0 = *reinterpret_cast<const uint32_t*>(u + 64 - (lane & 7) * 4);
      const uint32_t c1 = *reinterpret_cast<const uint32_t*>(u + 448 - (lane & 7) * 4);
      const uint4 d = decode167<true>(s0.x, s0.y, c0, p.luta, p.lutb), f = decode167<true>(s1.x, s1.y, c1, p.luta, p.lutb);
      mma_bf16(acc, make_uint4(d.x, f.x, d.y, f.y), xv.x, xv.y);
      mma_bf16(acc, make_uint4(d.z, f.z, d.w, f.w), xv.z, xv.w);
    }
    float* px = reinterpret_cast<float*>(ring + kST * kStage) + kCW * 20 + 16 * e;
    if ((lane & 3) == g >> 2) px[g] = g & 2 ? acc[1] : acc[0];
    if ((lane & 3) == 2 + (g >> 2)) px[8 + g] = g & 2 ? acc[3] : acc[2];
    asm volatile("barrier.cta.sync 2, %0;" ::"n"(XS ? kCT + 96 : kCT + 32) : "memory");
    return;
  }
  const int jw0 = warp * T;

  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + jw0 * 32) + (lane & 3);
  }
  uint4 xr[kDKX][NT8];
#pragma unroll
  for (int d = 0; d < kDKX; ++d)
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      xr[d][q] = make_uint4(0, 0, 0, 0);
      if constexpr (!XS) ldx_if(xr[d][q], xp[q] + d * 4, d < T);
    }
  if constexpr (XS) mbar_wait(xbar_u, 0);
  float accm[NT8][4], accx[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) accm[q][i] = accx[q][i] = 0.f;
  const uint32_t wo = (uint32_t)(XS ? (warp >> 2) * kQuarter + (warp & 3) * 768 : warp * kUnit);
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int slot = t % kST;
      if constexpr (XS)  // F132: this step's x (16 B per lane; lanes 4 apart read the same 16 B)
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(xr[d][0].x), "=r"(xr[d][0].y), "=r"(xr[d][0].z), "=r"(xr[d][0].w)
                     : "r"(xs_u + (uint32_t)((jw0 + t) * 64 + (lane & 3) * 16)));
      mbar_wait(full_u + 8 * (quarter * kST + slot), (t / kST) & 1);
      const uint32_t at = ring_u + slot * kStage + wo;
      uint4 sm;
      uint2 ex, sx;
      uint32_t cx;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(sm.x), "=r"(sm.y), "=r"(sm.z), "=r"(sm.w) : "r"(at + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(ex.x), "=r"(ex.y) : "r"(at + 512 + lane * 8));
      if (!XS) {
      // the extra rows ride in rows 0-1 of a second fragment (lanes 0-7); lanes 8-31 repeat them, never stored
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sx.x), "=r"(sx.y) : "r"(at + 768 + (lane & 7) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cx) : "r"(at + 832 + (lane & 7) * 4));
      }
      const uint4 a0 = decode167<true>(sm.x, sm.y, ex.x, p.luta, p.lutb);
      const uint4 a1 = decode167<true>(sm.z, sm.w, ex.y, p.luta, p.lutb);
      const uint4 dx = decode167<true>(sx.x, sx.y, cx, p.luta, p.lutb);

      if constexpr (XS) {
        if (t + kST < T) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
        }
      } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      }
      if (t + kST < T) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * (quarter * kST + slot)) : "memory");
      const uint4 x0 = make_uint4(dx.x, 0u, dx.y, 0u), x1 = make_uint4(dx.z, 0u, dx.w, 0u);
#pragma unroll
      for (int q = 0; q < NT8; ++q) {
        mma_bf16(accm[q], a0, xr[d][q].x, xr[d][q].y);
        mma_bf16(accm[q], a1, xr[d][q].z, xr[d][q].w);
        if (!XS) mma_bf16(accx[q], x0, xr[d][q].x, xr[d][q].y);
        if (!XS) mma_bf16(accx[q], x1, xr[d][q].z, xr[d][q].w);
      }
      const int nx = t + kDKX;
      if constexpr (!XS) {
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx_if(xr[d][q], xp[q] + nx * 4, nx < T);
      }
    }

  }

  constexpr int PS = 20;
  float* P = reinterpret_cast<float*>(ring + kST * kStage);
  float* PX = P + kCW * M * PS;
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) {
        P[(warp * M + tok) * PS + gq] = accm[q][0];
        P[(warp * M + tok) * PS + gq + 8] = accm[q][2];
        if (!XS && gq < 2) PX[(warp * M + tok) * 2 + gq] = accx[q][0];
      }
      if (tok + 1 < M) {
        P[(warp * M + tok + 1) * PS + gq] = accm[q][1];
        P[(warp * M + tok + 1) * PS + gq + 8] = accm[q][3];
        if (!XS && gq < 2) PX[(warp * M + tok + 1) * 2 + gq] = accx[q][1];
      }
    }
  }
  asm volatile("barrier.cta.sync 2, %0;" ::"n"(XS ? kCT + 96 : kCT + 32) : "memory");
  const float* C = PX + kCW * M * 2;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);

  for (int c = threadIdx.x; c < M * 9; c += kCT) {
    const int tok = c / 9, pr = c - tok * 9;
    const float* src = pr < 8 ? P + tok * PS + 2 * pr : PX + tok * 2;
    const int stride = pr < 8 ? M * PS : M * 2;
    const int cr = pr < 8 ? 2 * pr : 16;
    float v0 = C[tok * 18 + cr], v1 = C[tok * 18 + cr + 1];
#pragma unroll
    for (int w = 0; w < kCW; ++w) {
      v0 += src[w * stride];
      v1 += src[w * stride + 1];
    }
    const int row = pr < 8 ? b * 16 + 2 * pr : 16 * p.NBM + 2 * b;
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + row) = __floats2bfloat162_rn(v0, v1);
  }
}
template <int NT8, bool XS, int StaticT>  // F132: XS (M == 1) takes x through one bulk copy into shared memory
__global__ void __launch_bounds__(XS ? kThreads + 64 : kThreads, 1) skbq_byte_index_static_t_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[4][kST], empty[4][kST]
  uint8_t* ring = smem + 512;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + 4 * kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  constexpr int T = StaticT;
  static_assert(XS && NT8 == 1 && StaticT >= 8 && StaticT <= 56 && StaticT % 8 == 0);
  if constexpr (XS) __builtin_assume(p.T > 0 && p.T <= 128 && (p.T % 8) == 0);
  constexpr int kQuarter = kStage / 4;
  constexpr int kQb = XS ? 3072 : kQuarter, kSb = 4 * kQb;
  const uint8_t* wsrc = XS ? p.ws + (size_t)T * p.NBM * kStage : p.ws;
  const int quarter = warp >> 2;
  // F132: x [M][K] bf16 after the partials and corrections (128 B aligned), on its own barrier after empty[4][kST]
  const uint32_t xbar_u = smem_u32(bars + 8 * kST);
  const uint32_t xs_u = ring_u + (uint32_t)(kST * kStage + (kCW * (XS ? 1 : p.M) * (20 + 2) * 4 + (XS ? 1 : p.M) * 18 * 4 + 127) / 128 * 128);
  if (threadIdx.x == 0) {
#pragma unroll
    for (int h = 0; h < 4; ++h)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * h * kST));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint32_t full0 = full_u + 8 * h * kST;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full0), "n"(kQb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + h * kQuarter), "l"(wsrc + (size_t)b * kSb + h * kQb), "n"(kQb),
                     "r"(full0), "l"(pol) : "memory");
    }
    if constexpr (XS) {  // F132: then x
      uint64_t pol_x;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(xbar_u));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(xbar_u + 8));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(xbar_u), "r"((XS ? 1 : p.M) * (512 * StaticT) * 2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(xs_u), "l"(p.x), "r"((XS ? 1 : p.M) * (512 * StaticT) * 2), "r"(xbar_u), "l"(pol_x) : "memory");
    }
    for (int i = 0; i < 4 * kST; ++i) {
      if (i % kST != 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCT / 4));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == kCW) {

    if (lane < 4) {
      const int h = lane;
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wptr = wsrc + (size_t)b * kSb + h * kQb;
      const size_t wstride = (size_t)gridDim.x * kSb;
#pragma unroll 15
      for (int s = 1; s < T; ++s) {
        const int slot = s % kST;
        const uint32_t full = full_u + 8 * (h * kST + slot);
        const uint32_t empty = empty_u + 8 * (h * kST + slot);
        if (s >= kST) mbar_wait(empty, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full), "n"(kQb) : "memory");
        wptr += wstride;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage + h * kQuarter),
                       "l"(wptr), "n"(kQb),
                       "r"(full), "l"(pol) : "memory");
        if (XS && h == 0 && s + 1 == kST) {  // G105: then this CTA's extra rows
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(xbar_u + 8), "r"(T * 1536) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                       ::"r"(xs_u + (XS ? 1 : p.M) * (512 * StaticT) * 2), "l"(wsrc + (size_t)T * p.NBM * kSb + (size_t)b * T * 1536), "r"(T * 1536),
                         "r"(xbar_u + 8), "l"(pol) : "memory");
        }
      }
    }
    return;
  }
  const int M = (XS ? 1 : p.M);

  if (warp == kCW + 1) {

    float cs[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) cs[t] = 0.f;
    const int2* cp = p.corr + (size_t)b * p.R * 32 + lane;
    if constexpr (XS) mbar_wait(xbar_u, 0);
    for (int s0 = 0; s0 < p.R; s0 += kCB) {
      int2 en[kCB];
#pragma unroll
      for (int j = 0; j < kCB; ++j) en[j] = s0 + j < p.R ? ld_int2(cp + (s0 + j) * 32) : make_int2(-1, 0);
      uint32_t xb[kCB][8];
#pragma unroll
      for (int j = 0; j < kCB; ++j)
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          xb[j][t] = 0;
          if (en[j].x >= 0 && t < M) {
            if constexpr (XS) {  // F132: the escapes' x from shared memory
              uint16_t v;
              asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(xs_u + (uint32_t)((t * (512 * StaticT) + (en[j].x & 0xFFFF)) * 2)));
              xb[j][t] = v;
            } else {
              xb[j][t] = ld_u16(p.x + (size_t)t * (512 * StaticT) + (en[j].x & 0xFFFF));
            }
          }
        }
#pragma unroll
      for (int j = 0; j < kCB; ++j) {
        if (en[j].x < 0) continue;
        const float wv = __uint_as_float((uint32_t)en[j].y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)en[j].y << 16);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          const float xv = __uint_as_float(xb[j][t] << 16);
          cs[t] += fmaf(wv, xv, -(wq * xv));  // both products exact in fp32
        }
      }
    }
    float* C = reinterpret_cast<float*>(ring + kST * kStage) + kCW * M * (20 + 2);
#pragma unroll
    for (int t = 0; t < 8; ++t)
      if (t < M && lane < 18) C[t * 18 + lane] = cs[t];
    asm volatile("barrier.cta.sync 2, %0;" ::"n"(XS ? kCT + 96 : kCT + 32) : "memory");
    return;
  }
  if (XS && warp > kCW + 1) {
    const int e = warp - kCW - 2, g = lane >> 2;
    const uint8_t* xq = ring + (xs_u - ring_u) + (8 * e + g) * T * 64 + (lane & 3) * 16;
    const uint8_t* uq = ring + (xs_u - ring_u) + M * (512 * StaticT) * 2 + (8 * e + (lane >> 3)) * 96 + (lane & 7) * 8;
    float acc[4] = {};
    mbar_wait(xbar_u, 0);
    mbar_wait(xbar_u + 8, 0);
    for (int t = 0; t < T; ++t) {
      const uint4 xv = *reinterpret_cast<const uint4*>(xq + t * 64);
      const uint8_t* u = uq + t * 1536;
      const uint2 s0 = *reinterpret_cast<const uint2*>(u), s1 = *reinterpret_cast<const uint2*>(u + 384);
      const uint32_t c0 = *reinterpret_cast<const uint32_t*>(u + 64 - (lane & 7) * 4);
      const uint32_t c1 = *reinterpret_cast<const uint32_t*>(u + 448 - (lane & 7) * 4);
      const uint4 d = decode167<true>(s0.x, s0.y, c0, p.luta, p.lutb), f = decode167<true>(s1.x, s1.y, c1, p.luta, p.lutb);
      mma_bf16(acc, make_uint4(d.x, f.x, d.y, f.y), xv.x, xv.y);
      mma_bf16(acc, make_uint4(d.z, f.z, d.w, f.w), xv.z, xv.w);
    }
    float* px = reinterpret_cast<float*>(ring + kST * kStage) + kCW * 20 + 16 * e;
    if ((lane & 3) == g >> 2) px[g] = g & 2 ? acc[1] : acc[0];
    if ((lane & 3) == 2 + (g >> 2)) px[8 + g] = g & 2 ? acc[3] : acc[2];
    asm volatile("barrier.cta.sync 2, %0;" ::"n"(XS ? kCT + 96 : kCT + 32) : "memory");
    return;
  }
  const int jw0 = warp * T;

  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * (512 * StaticT) + jw0 * 32) + (lane & 3);
  }
  uint4 xr[kDKX][NT8];
#pragma unroll
  for (int d = 0; d < kDKX; ++d)
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      xr[d][q] = make_uint4(0, 0, 0, 0);
      if constexpr (!XS) ldx_if(xr[d][q], xp[q] + d * 4, d < T);
    }
  if constexpr (XS) mbar_wait(xbar_u, 0);
  float accm[NT8][4], accx[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) accm[q][i] = accx[q][i] = 0.f;
  const uint32_t wo = (uint32_t)(XS ? (warp >> 2) * kQuarter + (warp & 3) * 768 : warp * kUnit);
#pragma unroll 2
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int slot = t % kST;
      if constexpr (XS)  // F132: this step's x (16 B per lane; lanes 4 apart read the same 16 B)
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(xr[d][0].x), "=r"(xr[d][0].y), "=r"(xr[d][0].z), "=r"(xr[d][0].w)
                     : "r"(xs_u + (uint32_t)((jw0 + t) * 64 + (lane & 3) * 16)));
      mbar_wait(full_u + 8 * (quarter * kST + slot), (t / kST) & 1);
      const uint32_t at = ring_u + slot * kStage + wo;
      uint4 sm;
      uint2 ex, sx;
      uint32_t cx;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(sm.x), "=r"(sm.y), "=r"(sm.z), "=r"(sm.w) : "r"(at + lane * 16));
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(ex.x), "=r"(ex.y) : "r"(at + 512 + lane * 8));
      if (!XS) {
      // the extra rows ride in rows 0-1 of a second fragment (lanes 0-7); lanes 8-31 repeat them, never stored
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(sx.x), "=r"(sx.y) : "r"(at + 768 + (lane & 7) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cx) : "r"(at + 832 + (lane & 7) * 4));
      }
      const uint4 a0 = decode167<true>(sm.x, sm.y, ex.x, p.luta, p.lutb);
      const uint4 a1 = decode167<true>(sm.z, sm.w, ex.y, p.luta, p.lutb);
      const uint4 dx = decode167<true>(sx.x, sx.y, cx, p.luta, p.lutb);

      if constexpr (XS) {
        if (t + kST < T) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
        }
      } else {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      }
      if (t + kST < T) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * (quarter * kST + slot)) : "memory");
      const uint4 x0 = make_uint4(dx.x, 0u, dx.y, 0u), x1 = make_uint4(dx.z, 0u, dx.w, 0u);
#pragma unroll
      for (int q = 0; q < NT8; ++q) {
        mma_bf16(accm[q], a0, xr[d][q].x, xr[d][q].y);
        mma_bf16(accm[q], a1, xr[d][q].z, xr[d][q].w);
        if (!XS) mma_bf16(accx[q], x0, xr[d][q].x, xr[d][q].y);
        if (!XS) mma_bf16(accx[q], x1, xr[d][q].z, xr[d][q].w);
      }
      const int nx = t + kDKX;
      if constexpr (!XS) {
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx_if(xr[d][q], xp[q] + nx * 4, nx < T);
      }
    }

  }

  constexpr int PS = 20;
  float* P = reinterpret_cast<float*>(ring + kST * kStage);
  float* PX = P + kCW * M * PS;
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) {
        P[(warp * M + tok) * PS + gq] = accm[q][0];
        P[(warp * M + tok) * PS + gq + 8] = accm[q][2];
        if (!XS && gq < 2) PX[(warp * M + tok) * 2 + gq] = accx[q][0];
      }
      if (tok + 1 < M) {
        P[(warp * M + tok + 1) * PS + gq] = accm[q][1];
        P[(warp * M + tok + 1) * PS + gq + 8] = accm[q][3];
        if (!XS && gq < 2) PX[(warp * M + tok + 1) * 2 + gq] = accx[q][1];
      }
    }
  }
  asm volatile("barrier.cta.sync 2, %0;" ::"n"(XS ? kCT + 96 : kCT + 32) : "memory");
  const float* C = PX + kCW * M * 2;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);

  if (threadIdx.x < 9) {
    const int c = threadIdx.x, tok = 0, pr = c;
    const float* src = pr < 8 ? P + tok * PS + 2 * pr : PX + tok * 2;
    const int stride = pr < 8 ? M * PS : M * 2;
    const int cr = pr < 8 ? 2 * pr : 16;
    float v0 = C[tok * 18 + cr], v1 = C[tok * 18 + cr + 1];
#pragma unroll
    for (int w = 0; w < kCW; ++w) {
      v0 += src[w * stride];
      v1 += src[w * stride + 1];
    }
    const int row = pr < 8 ? b * 16 + 2 * pr : 16 * p.NBM + 2 * b;
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + row) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int NT8, bool XS = false>
static void launch_byte_index(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = skbq_byte_index_kernel<NT8, XS>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skbq smem ", smem);
    configured = smem;
  }
  kern<<<grid, XS ? kThreads + 64 : kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skbq launch");
}


template <int NT8, bool XS, int StaticT>
static void launch_byte_index_static_t(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = skbq_byte_index_static_t_kernel<NT8, XS, StaticT>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skbq smem ", smem);
    configured = smem;
  }
  kern<<<grid, XS ? kThreads + 64 : kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skbq launch");
}


__global__ void skbq_decode_kernel(const uint8_t* ws, uint32_t luta, uint32_t lutb, int T, int NBM, long long total, int K,
                                   uint16_t* out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = (int)(idx & 31);
  const long long unit = idx >> 5;
  const int t = (int)(unit / ((long long)NBM * kCW)), rem = (int)(unit % ((long long)NBM * kCW));
  const int b = rem / kCW, w = rem % kCW;
  const int j = w * T + t;
  const uint8_t* base = ws + unit * kUnit;
  const uint4 s = *reinterpret_cast<const uint4*>(base + lane * 16);
  const uint2 e = *reinterpret_cast<const uint2*>(base + 512 + lane * 8);
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8h(s.z, s.w, e.y, luta, lutb) : dec8h(s.x, s.y, e.x, luta, lutb);
    const int r0 = 16 * b + g, k0 = 32 * j + 8 * tq + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r0 + 8 * (q & 1)) * K + k0 + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
  if (lane < 8) {
    const uint2 sx = *reinterpret_cast<const uint2*>(base + 768 + lane * 8);
    const uint32_t cx = *reinterpret_cast<const uint32_t*>(base + 832 + lane * 4);
    const uint4 d = dec8h(sx.x, sx.y, cx, luta, lutb);
    const int row = 16 * NBM + 2 * b + (lane >> 2), k0 = 32 * j + 8 * (lane & 3);
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      out[(size_t)row * K + k0 + 2 * q] = (uint16_t)(v[q] & 0xFFFFu);
      out[(size_t)row * K + k0 + 2 * q + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

}  // namespace skbq


torch::Tensor skbq_gemm(torch::Tensor ws, torch::Tensor esc, torch::Tensor escx, torch::Tensor x, int64_t N, int64_t Ec,
                        int64_t Ecx, int64_t luta, int64_t lutb, torch::Tensor corr, int64_t R) {
  using namespace skbq;
  const int M = x.size(0);
  const int K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= 8 && N % 18 == 0 && K > 0 && K % (32 * kCW * kDKX) == 0 && K <= 65536, "skbq shape");
  const int NBM = (int)(N / 18);
  auto out = torch::empty({M, N}, x.options());
  skbq::Params p;
  p.ws = reinterpret_cast<const uint8_t*>(ws.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.escx = reinterpret_cast<const int2*>(escx.data_ptr());
  p.Ec = (int)Ec;
  p.Ecx = (int)Ecx;
  p.luta = (uint32_t)luta;
  p.lutb = (uint32_t)lutb;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.T = K / 32 / kCW;
  p.NBM = NBM;
  p.corr = reinterpret_cast<const int2*>(corr.data_ptr());
  p.R = (int)R;
  const int smem = 256 + kST * kStage + kCW * M * (20 + 2) * 4 + M * 18 * 4;
  if (M <= 4) {
    if ((uint32_t)lutb == 0xffffffffu)
      // F218b: H200 allows at most 227 KiB of dynamic shared memory per block.
      if (M == 1 && 512 + kST * kStage
          + (kCW * M * (20 + 2) * 4 + M * 18 * 4 + 127) / 128 * 128
          + M * K * 2 + K * 3 <= 227 * 1024)
        {
          if (K == 8192)
            launch_byte_index_static_t<1, true, 16>(p, NBM, 512 + kST * kStage + (kCW * M * (20 + 2) * 4 + M * 18 * 4 + 127) / 128 * 128 + M * K * 2 + K * 3,
                                   at::cuda::getCurrentCUDAStream());
          else
            launch_byte_index<1, true>(p, NBM, 512 + kST * kStage + (kCW * M * (20 + 2) * 4 + M * 18 * 4 + 127) / 128 * 128 + M * K * 2 + K * 3,
                                   at::cuda::getCurrentCUDAStream());
        }
      else launch_byte_index<1>(p, NBM, smem + 256, at::cuda::getCurrentCUDAStream());
    else launch_quarter<1>(p, NBM, smem + 256, at::cuda::getCurrentCUDAStream());
  } else launch<1>(p, NBM, smem, at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor skbq_decode(torch::Tensor ws, int64_t N, int64_t K, int64_t luta, int64_t lutb) {
  auto out = torch::empty({N, K}, ws.options().dtype(torch::kInt16));
  const int NBM = (int)(N / 18);
  const int T = (int)(K / 32 / skbq::kCW);
  const long long total = (long long)T * NBM * skbq::kCW * 32;
  skbq::skbq_decode_kernel<<<(unsigned)((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(ws.data_ptr()), (uint32_t)luta, (uint32_t)lutb, T, NBM, total, (int)K,
      reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skbq_decode");
  return out;
}


namespace skq {


// hl12 decode: low bytes l0 / l1, word w (PRMT selector nibbles, signs in their top bits), table T -> bf16 pairs.
__device__ __forceinline__ uint4 dec8(uint32_t l0, uint32_t l1, uint32_t w, uint2 T) {
  const uint32_t h0 = __byte_perm(T.x, T.y, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(T.x, T.y, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


__global__ void sk_decode_kernel(const uint4* sm, const uint2* ex, uint2 eb7, int K32, int total, int K, uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = idx & 31, u = idx >> 5, j = u % K32, rb = u / K32;
  const int g = lane >> 2, t = lane & 3;
  const uint4 s = sm[idx];
  const uint2 e = ex[idx];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8(s.z, s.w, e.y, eb7) : dec8(s.x, s.y, e.x, eb7);
    const int r = 16 * rb + g, k = 32 * j + 8 * t + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r + 8 * (q & 1)) * K + k + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

// prepare-time proof for encode_rows_hl arrays [N/R][K/32][4 R lanes]: lane (g, t) holds row R b + g, k = 32 j + 8 t + 0..7
__global__ void rows_decode_kernel(const uint2* sm, const uint32_t* ex, uint2 eb7, int K32, int L, int total, int K,
                                   uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int l = idx % L, u = idx / L, j = u % K32, b = u / K32;
  const int row = (L / 4) * b + (l >> 2), k = 32 * j + 8 * (l & 3);
  const uint2 s = sm[idx];
  const uint4 d = dec8(s.x, s.y, ex[idx], eb7);
  const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    out[(size_t)row * K + k + 2 * q] = (uint16_t)(v[q] & 0xFFFFu);
    out[(size_t)row * K + k + 2 * q + 1] = (uint16_t)(v[q] >> 16);
  }
}

}  // namespace skq

torch::Tensor skq_decode_main(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / 16 * (K / 32) * 32);
  const uint2 eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  skq::sk_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(sm.data_ptr()), reinterpret_cast<const uint2*>(ex.data_ptr()), eb7, (int)(K / 32), total,
      (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skq_decode_main");
  return out;
}

torch::Tensor skq_decode_rows(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / R * (K / 32) * 4 * R);
  const uint2 eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  skq::rows_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint2*>(sm.data_ptr()), reinterpret_cast<const uint32_t*>(ex.data_ptr()), eb7, (int)(K / 32),
      (int)(4 * R), total, (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skq_decode_rows");
  return out;
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>


"""

# The c54aux lineage: the c54aux part (arm 0) and d38 (1). Plain lines go to both members; each '#if C54 == k' block
# holds whole lines for the member it names. Each part defines C54 at its own place in B37's translation unit;
# resolving the arms for k gives part k's text byte for byte.
_C54_LINEAGE_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

#if C54 == 0
namespace thin {
#endif

#if C54 == 0
__device__ __forceinline__ float lo_bf(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi_bf(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
#elif C54 == 1
namespace skr {
#endif


#if C54 == 0
}  // namespace thin


namespace skr {
// U8 token-row x staging: lane c's bf16-117 (MEX == 8)

constexpr int kWarps = 16;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ void ldg8(uint2& v, const void* p) {
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
}
__device__ __forceinline__ void ldg4(uint32_t& v, const void* p) {
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
}
__device__ __forceinline__ void ldx16(uint4& v, const void* p) {
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ int2 ld_int2(const void* p) {
  int2 v;
  asm volatile("ld.global.nc.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void sts16(uint32_t a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 lds16(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
#endif
// hl12 decode: low bytes l0 / l1, word w (PRMT selector nibbles, signs in their top bits), table T -> bf16 pairs.
__device__ __forceinline__ uint4 dec8(uint32_t l0, uint32_t l1, uint32_t w, uint2 T) {
  const uint32_t h0 = __byte_perm(T.x, T.y, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(T.x, T.y, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}

#if C54 == 0
struct Params {
  const uint2* sm;     // encode_rows_hl(w, 8): [N/8][K/32][32] 8 bytes per lane
  const uint32_t* ex;  // [N/8][K/32][32] code word per lane
  const int2* esc;     // [N/8][Ec] corrections (row << 16 | k, w bits << 16 | w' bits), -1 unused
  int Ec;
  uint2 eb7;           // hl12 table
  const __nv_bfloat16* x;  // [M, K]
  void* out;           // [M, N] bf16
  int M, N, K, K32;
};

template <int NT8, int DK, int T, int MEX = 0>
__global__ void __launch_bounds__(kThreads, 1) skr_kernel(const Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int M = MEX == 0 ? p.M : MEX;
  // escape corrections: this thread owns slot `warp` of row `lane`'s list (corr_lanes(), esc = [CTA][Ec = R][32])
  const int2 pen = warp < p.Ec && lane < 8 ? ld_int2(p.esc + ((size_t)b * p.Ec + warp) * 32 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  auto load_xc = [&]() {
    if (pen.x >= 0) {
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * p.K + (pen.x & 0xFFFF));
    }
  };
  const uint2* smp = p.sm + ((size_t)b * p.K32 + warp * T) * 32 + lane;
  const uint32_t* exp_ = p.ex + ((size_t)b * p.K32 + warp * T) * 32 + lane;
  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + warp * T * 32) + (lane & 3);
  }
  uint2 smr[DK];
  uint32_t exr[DK];
  uint4 xr[DK][NT8];
  // CTA b walks its K steps from b % T on: the CTAs read different x lines at any moment
  static_assert((T & (T - 1)) == 0, "rotation needs T a power of two");
  const int rot = (int)blockIdx.x & (T - 1);
  auto load = [&](int t, int s) {
    const int tt = (t + rot) & (T - 1);
    ldg8(smr[s], smp + tt * 32);
    ldg4(exr[s], exp_ + tt * 32);
    if constexpr (MEX == 8) {  // token row t, the warp's 512 B of it: four full lines per request
      ldx16(xr[s][0], reinterpret_cast<const uint4*>(p.x + (size_t)t * p.K + warp * T * 32) + lane);
    } else {
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx16(xr[s][q], xp[q] + tt * 4);
    }
  };
#pragma unroll
  for (int t = 0; t < DK; ++t)
    if (t < T) load(t, t);
  if constexpr (MEX == 8) {  // through per-warp shared memory (rows 576 B apart) into the fragment order
    const uint32_t xs = (uint32_t)__cvta_generic_to_shared(smem + kWarps * 8 * 8 * 4) + (uint32_t)(warp * 8 * 576);
#pragma unroll
    for (int t = 0; t < 8; ++t) sts16(xs + t * 576 + 16 * lane, xr[t][0]);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < 8; ++t) xr[t][0] = lds16(xs + (lane >> 2) * 576 + 64 * ((t + rot) & 7) + 16 * (lane & 3));
  }
  float acc[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int s = t % DK;
    const uint4 d = dec8(smr[s].x, smr[s].y, exr[s], p.eb7);
    const uint4 a0 = make_uint4(d.x, 0u, d.y, 0u), a1 = make_uint4(d.z, 0u, d.w, 0u);
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      mma_bf16(acc[q], a0, xr[s][q].x, xr[s][q].y);
      mma_bf16(acc[q], a1, xr[s][q].z, xr[s][q].w);
    }
    if (t + DK < T) load(t + DK, s);
    if (t == (T > 2 ? 2 : T - 1)) load_xc();
  }
  // partials [warp][token][8 rows] fp32
  float* P = reinterpret_cast<float*>(smem);
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) P[(warp * M + tok) * 8 + gq] = acc[q][0];
      if (tok + 1 < M) P[(warp * M + tok + 1) * 8 + gq] = acc[q][1];
    }
  }
  // escapes (w' = +-0 in the MMA): this lane adds w x into its own warp's partial for (token, row lane)
  __syncwarp();
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)pen.y << 16);
    float* Pr = P + warp * M * 8 + (pen.x >> 16);
#pragma unroll
    for (int t = 0; t < NT8 * 8; ++t)
      if (t < M) {
        const float xv = __uint_as_float(pxb[t] << 16);
        Pr[t * 8] += fmaf(wv, xv, -(wq * xv));
      }
  }
  __syncthreads();
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
#pragma unroll 1
  for (int c = threadIdx.x; c < M * 4; c += kThreads) {
    const int tok = c >> 2, pr = c & 3;
    const float* src = P + tok * 8 + 2 * pr;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      v0 += src[w * M * 8];
      v1 += src[w * M * 8 + 1];
    }
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + b * 8 + 2 * pr) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int NT8, int DK, int T, int MEX = 0>
static void launch(const Params& p, int grid, int smem, cudaStream_t stream) {
  static_assert(MEX == 0 || (NT8 == 1 && MEX == 8), "skr full tile domain");
  auto kern = skr_kernel<NT8, DK, T, MEX>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skr launch");
}


template <int NT8, int DK, int T, int MEX = 0>
__global__ void __launch_bounds__(kThreads, 1) d341u_skr_kernel(const Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int M = MEX == 0 ? p.M : MEX;
  // escape corrections: this thread owns slot `warp` of row `lane`'s list (corr_lanes(), esc = [CTA][Ec = R][32])
  const int2 pen = warp < p.Ec && lane < 8 ? ld_int2(p.esc + ((size_t)b * p.Ec + warp) * 32 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  auto load_xc = [&]() {
    if (pen.x >= 0) {
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * p.K + (pen.x & 0xFFFF));
    }
  };
  const uint32_t wbase = ((uint32_t)b * (uint32_t)p.K32 + (uint32_t)warp * (uint32_t)T) * 32u + (uint32_t)lane;
  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + warp * T * 32) + (lane & 3);
  }
  uint2 smr[DK];
  uint32_t exr[DK];
  uint4 xr[DK][NT8];
  // CTA b walks its K steps from b % T on: the CTAs read different x lines at any moment
  static_assert((T & (T - 1)) == 0, "rotation needs T a power of two");
  const int rot = (int)blockIdx.x & (T - 1);
  auto load = [&](int t, int s) {
    const int tt = (t + rot) & (T - 1);
    const uint32_t wi = wbase + (uint32_t)tt * 32u;
    ldg8(smr[s], p.sm + (size_t)wi);
    ldg4(exr[s], p.ex + (size_t)wi);
    if constexpr (MEX == 8) {  // token row t, the warp's 512 B of it: four full lines per request
      ldx16(xr[s][0], reinterpret_cast<const uint4*>(p.x + (size_t)t * p.K + warp * T * 32) + lane);
    } else {
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx16(xr[s][q], xp[q] + tt * 4);
    }
  };
#pragma unroll
  for (int t = 0; t < DK; ++t)
    if (t < T) load(t, t);
  if constexpr (MEX == 8) {  // through per-warp shared memory (rows 576 B apart) into the fragment order
    const uint32_t xs = (uint32_t)__cvta_generic_to_shared(smem + kWarps * 8 * 8 * 4) + (uint32_t)(warp * 8 * 576);
#pragma unroll
    for (int t = 0; t < 8; ++t) sts16(xs + t * 576 + 16 * lane, xr[t][0]);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < 8; ++t) xr[t][0] = lds16(xs + (lane >> 2) * 576 + 64 * ((t + rot) & 7) + 16 * (lane & 3));
  }
  float acc[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int s = t % DK;
    const uint4 d = dec8(smr[s].x, smr[s].y, exr[s], p.eb7);
    const uint4 a0 = make_uint4(d.x, 0u, d.y, 0u), a1 = make_uint4(d.z, 0u, d.w, 0u);
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      mma_bf16(acc[q], a0, xr[s][q].x, xr[s][q].y);
      mma_bf16(acc[q], a1, xr[s][q].z, xr[s][q].w);
    }
    if (t + DK < T) load(t + DK, s);
    if (t == (T > 2 ? 2 : T - 1)) load_xc();
  }
  // partials [warp][token][8 rows] fp32
  float* P = reinterpret_cast<float*>(smem);
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) P[(warp * M + tok) * 8 + gq] = acc[q][0];
      if (tok + 1 < M) P[(warp * M + tok + 1) * 8 + gq] = acc[q][1];
    }
  }
  // escapes (w' = +-0 in the MMA): this lane adds w x into its own warp's partial for (token, row lane)
  __syncwarp();
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)pen.y << 16);
    float* Pr = P + warp * M * 8 + (pen.x >> 16);
#pragma unroll
    for (int t = 0; t < NT8 * 8; ++t)
      if (t < M) {
        const float xv = __uint_as_float(pxb[t] << 16);
        Pr[t * 8] += fmaf(wv, xv, -(wq * xv));
      }
  }
  __syncthreads();
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
#pragma unroll 1
  for (int c = threadIdx.x; c < M * 4; c += kThreads) {
    const int tok = c >> 2, pr = c & 3;
    const float* src = P + tok * 8 + 2 * pr;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      v0 += src[w * M * 8];
      v1 += src[w * M * 8 + 1];
    }
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + b * 8 + 2 * pr) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int NT8, int DK, int T, int MEX = 0>
static void d341u_launch(const Params& p, int grid, int smem, cudaStream_t stream) {
  static_assert(MEX == 0 || (NT8 == 1 && MEX == 8), "skr full tile domain");
  auto kern = d341u_skr_kernel<NT8, DK, T, MEX>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skr launch");
}
#endif

// prepare-time proof for encode_rows_hl arrays [N/R][K/32][4 R lanes]: lane (g, t) holds row R b + g, k = 32 j + 8 t + 0..7
__global__ void rows_decode_kernel(const uint2* sm, const uint32_t* ex, uint2 eb7, int K32, int L, int total, int K,
                                   uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int l = idx % L, u = idx / L, j = u % K32, b = u / K32;
  const int row = (L / 4) * b + (l >> 2), k = 32 * j + 8 * (l & 3);
  const uint2 s = sm[idx];
  const uint4 d = dec8(s.x, s.y, ex[idx], eb7);
  const uint32_t v[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    out[(size_t)row * K + k + 2 * q] = (uint16_t)(v[q] & 0xFFFFu);
    out[(size_t)row * K + k + 2 * q + 1] = (uint16_t)(v[q] >> 16);
  }
}

#if C54 == 0
template <int NT8, int DK, int T>
static void launch_full_tile(const Params& p, int grid, int smem, cudaStream_t stream) {
  if constexpr (NT8 == 1) {
    if (p.M == 8) {
      launch<NT8, DK, T, 8>(p, grid, smem, stream);
      return;
    }
  }
  launch<NT8, DK, T, 0>(p, grid, smem, stream);
}


template <int NT8, int DK, int T, int MEX = 0>
__global__ void __launch_bounds__(kThreads, 1) lu_skr_kernel(const Params p) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x;
  const int M = MEX == 0 ? p.M : MEX;
  // escape corrections: this thread owns slot `warp` of row `lane`'s list (corr_lanes(), esc = [CTA][Ec = R][32])
  const int2 pen = warp < p.Ec && lane < 8 ? ld_int2(p.esc + ((size_t)b * p.Ec + warp) * 32 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  auto load_xc = [&]() {
    if (pen.x >= 0) {
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * p.K + (pen.x & 0xFFFF));
    }
  };
  const uint2* smp = p.sm + ((size_t)b * p.K32 + warp * T) * 32 + lane;
  const uint32_t* exp_ = p.ex + ((size_t)b * p.K32 + warp * T) * 32 + lane;
  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + warp * T * 32) + (lane & 3);
  }
  uint2 smr[DK];
  uint32_t exr[DK];
  uint4 xr[DK][NT8];
  // CTA b walks its K steps from b % T on: the CTAs read different x lines at any moment
  static_assert((T & (T - 1)) == 0, "rotation needs T a power of two");
  const int rot = (int)blockIdx.x & (T - 1);
  auto load = [&](int t, int s) {
    const int tt = (t + rot) & (T - 1);
    ldg8(smr[s], smp + tt * 32);
    ldg4(exr[s], exp_ + tt * 32);
    if constexpr (MEX == 8) {  // token row t, the warp's 512 B of it: four full lines per request
      ldx16(xr[s][0], reinterpret_cast<const uint4*>(p.x + (size_t)t * p.K + warp * T * 32) + lane);
    } else {
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx16(xr[s][q], xp[q] + tt * 4);
    }
  };
#pragma unroll
  for (int t = 0; t < DK; ++t)
    if (t < T) load(t, t);
  if constexpr (MEX == 8) {  // through per-warp shared memory (rows 576 B apart) into the fragment order
    const uint32_t xs = (uint32_t)__cvta_generic_to_shared(smem + kWarps * 8 * 8 * 4) + (uint32_t)(warp * 8 * 576);
#pragma unroll
    for (int t = 0; t < 8; ++t) sts16(xs + t * 576 + 16 * lane, xr[t][0]);
    __syncwarp();
#pragma unroll
    for (int t = 0; t < 8; ++t) xr[t][0] = lds16(xs + (lane >> 2) * 576 + 64 * ((t + rot) & 7) + 16 * (lane & 3));
  }
  float acc[NT8][4];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;
  constexpr int NS = 4;  // lu: accumulator sets
  float accs[NS][NT8][4];
#pragma unroll
  for (int j = 0; j < NS; ++j)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int i = 0; i < 4; ++i) accs[j][q][i] = 0.f;
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const int s = t % DK;
    const uint4 d = dec8(smr[s].x, smr[s].y, exr[s], p.eb7);
    const uint4 a0 = make_uint4(d.x, 0u, d.y, 0u), a1 = make_uint4(d.z, 0u, d.w, 0u);
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      mma_bf16(accs[(2 * t) % NS][q], a0, xr[s][q].x, xr[s][q].y);
      mma_bf16(accs[(2 * t + 1) % NS][q], a1, xr[s][q].z, xr[s][q].w);
    }
    if (t + DK < T) load(t + DK, s);
    if (t == (T > 2 ? 2 : T - 1)) load_xc();
  }
#pragma unroll
  for (int w = NS / 2; w >= 1; w /= 2)  // the sets' pairwise tree
#pragma unroll
    for (int j = 0; j < w; ++j)
#pragma unroll
      for (int q = 0; q < NT8; ++q)
#pragma unroll
        for (int i = 0; i < 4; ++i) accs[j][q][i] += accs[j + w][q][i];
#pragma unroll
  for (int q = 0; q < NT8; ++q)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[q][i] = accs[0][q][i];
  // partials [warp][token][8 rows] fp32
  float* P = reinterpret_cast<float*>(smem);
  {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      const int tok = q * 8 + 2 * tq;
      if (tok < M) P[(warp * M + tok) * 8 + gq] = acc[q][0];
      if (tok + 1 < M) P[(warp * M + tok + 1) * 8 + gq] = acc[q][1];
    }
  }
  // escapes (w' = +-0 in the MMA): this lane adds w x into its own warp's partial for (token, row lane)
  __syncwarp();
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)pen.y << 16);
    float* Pr = P + warp * M * 8 + (pen.x >> 16);
#pragma unroll
    for (int t = 0; t < NT8 * 8; ++t)
      if (t < M) {
        const float xv = __uint_as_float(pxb[t] << 16);
        Pr[t * 8] += fmaf(wv, xv, -(wq * xv));
      }
  }
  __syncthreads();
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
#pragma unroll 1
  for (int c = threadIdx.x; c < M * 4; c += kThreads) {
    const int tok = c >> 2, pr = c & 3;
    const float* src = P + tok * 8 + 2 * pr;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      v0 += src[w * M * 8];
      v1 += src[w * M * 8 + 1];
    }
    *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * p.N + b * 8 + 2 * pr) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int MEX>
static void lu_launch(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = lu_skr_kernel<1, 8, 8, MEX>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "lane l lu launch");
}
#endif
}  // namespace skr

torch::Tensor skr_decode_rows(torch::Tensor sm, torch::Tensor ex, int64_t N, int64_t K, int64_t ebase, int64_t R) {
  auto out = torch::empty({N, K}, sm.options().dtype(torch::kInt16));
  const int total = (int)(N / R * (K / 32) * 4 * R);
  const uint2 eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  skr::rows_decode_kernel<<<(total + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint2*>(sm.data_ptr()), reinterpret_cast<const uint32_t*>(ex.data_ptr()), eb7, (int)(K / 32),
      (int)(4 * R), total, (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skr_decode_rows");
#if C54 == 0
  return out;
}

// sm / ex / esc: encode_rows_hl(w, 8) arrays; x [M, K] bf16 (M <= 8 NT8); out [M, N].
torch::Tensor skr_gemm(torch::Tensor sm, torch::Tensor ex, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec,
                       int64_t ebase, int64_t DK) {
  using namespace skr;
  const int M = x.size(0);
  const int K = x.size(1);
  const int nt8 = (M + 7) / 8;
  TORCH_CHECK(M >= 1 && M <= 32 && K % (32 * kWarps) == 0 && N % 8 == 0 && K <= 65536, "skr shape");
  TORCH_CHECK(Ec <= kWarps, "skr: slab-owned corrections need R <= 16");
  const int T = K / 32 / kWarps;
  auto out = torch::empty({M, N}, x.options());
  skr::Params p;
  p.sm = reinterpret_cast<const uint2*>(sm.data_ptr());
  p.ex = reinterpret_cast<const uint32_t*>(ex.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.K32 = K / 32;
  const int smem = kWarps * M * 8 * 4 + (M == 8 ? kWarps * 8 * 576 : 0);  // M == 8 stages x per warp
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (M == 1 && N == 1024 && K == 4096 && DK == 8) {
    d341u_launch<1, 8, 8, 0>(p, (int)(N / 8), smem, st);
    return out;
  }
#define SKR_CASE(nt, dk, t_) \
  if (nt8 == nt && DK == dk && T == t_) { launch_full_tile<nt, dk, t_>(p, (int)(N / 8), smem, st); return out; }
  SKR_CASE(1, 8, 8)
#undef SKR_CASE
  TORCH_CHECK(false, "no skr variant: nt8 ", nt8, " dk ", DK, " T ", T);
#endif
  return out;
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace skb {

constexpr int kCW = 16;               // consumer warps
#if C54 == 0
constexpr int kCT = kCW * 32;         // consumer threads
constexpr int kThreads = kCT + 32;    // + one producer warp
#endif
constexpr int kUnit = 768;            // one warp's fragment data per k32 step and row block
#if C54 == 0
constexpr int kDKX = 4;         // x ring depth (k32 steps)
constexpr int kST = 6;           // shared-memory stages
#endif
constexpr int kSS = 1;           // k32 steps per stage

#if C54 == 0
__device__ __forceinline__ void ldx_if(uint4& v, const void* p, bool pred) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n}"
               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"((int)pred));
}
__device__ __forceinline__ int2 ld_int2(const void* p) {
  int2 v;
  asm volatile("ld.global.nc.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ld_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
#endif
// 8 weights: low bytes l0 / l1, word w (PRMT selector nibbles, signs in their top bits) -> bf16 pairs.
__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
  const uint32_t h0 = __byte_perm(luta, lutb, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(luta, lutb, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}
#if C54 == 0
// F124: 8 weights of a byte-index (D167) recoded word: (w & 0x87878787) + base4 gives sign | exponent byte
__device__ __forceinline__ uint4 dec8bi(uint32_t l0, uint32_t l1, uint32_t w, uint32_t base4) {
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & 0x87878787u) + base4, h1 = (r & 0x87878787u) + base4;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
// consumer warps only (the producer warp has returned)
__device__ __forceinline__ void consumers_sync() { asm volatile("barrier.cta.sync 1, %0;" ::"n"(kCT) : "memory"); }
#endif

#if C54 == 0
struct Params {
  const uint8_t* ws;   // relayout_hl(): per CTA [T][kCW][RPW][kUnit]
  const int2* esc;     // [ncta][Ec] corrections (row_local << 16 | k, w bits << 16 | w' bits), -1 unused
  int Ec;
  uint32_t luta, lutb; // hl12 table (E values 0-3, 4-7)
  const __nv_bfloat16* x;  // [M, K]
  void* out;           // [M, N] bf16
  int M, N, K;
  int BNb, WN, WK, T;  // row blocks per CTA, warps along rows x along K, k32 steps per warp
};

template <int NT8, int RPW, int WKT, int MEX = 0>
__global__ void __launch_bounds__(kThreads, 1) skb_kernel(const Params p) {
  static_assert(MEX == 0 || (NT8 == 1 && MEX >= 2 && MEX <= 8), "skb multi-token M domain");
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kStage = kSS * kCW * RPW * kUnit;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[kST], empty[kST]
  uint8_t* ring = smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int T = p.T;
  const int nst = T / kSS;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copy first: the stream is bandwidth-bound from its first request on
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      const int s = 0;

        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + blockIdx.x) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      
    }
    for (int i = 0; i < kST; ++i) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCW * 32));  // every lane arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == kCW) {
    // producer: one bulk copy per stage; the consumers observe every copy through its full barrier
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));

      for (int s = 1; s < nst; ++s) {  // stage 0 went out at entry
        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + blockIdx.x) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      }
    }
    return;
  }
  const int WN = MEX == 0 ? p.WN : kCW / WKT;
  const int wn = warp % WN;
  const int wk = warp / WN;
  const int jw0 = wk * T;
  const int M = MEX == 0 ? p.M : MEX;
  // escape corrections: this thread owns slot `warp` of row `lane`'s list (corr_lanes()); its x after kDKX steps.
  const int2 pen = warp < p.Ec ? ld_int2(p.esc + ((size_t)blockIdx.x * p.Ec + warp) * 32 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  const uint4* xp[NT8];
#pragma unroll
  for (int q = 0; q < NT8; ++q) {
    int tok = q * 8 + (lane >> 2);
    tok = tok < M ? tok : M - 1;  // padding columns repeat a real token, never stored
    xp[q] = reinterpret_cast<const uint4*>(p.x + (size_t)tok * p.K + jw0 * 32) + (lane & 3);
  }
  uint4 xr[kDKX][NT8];
#pragma unroll
  for (int d = 0; d < kDKX; ++d)
#pragma unroll
    for (int q = 0; q < NT8; ++q) {
      xr[d][q] = make_uint4(0, 0, 0, 0);
      ldx_if(xr[d][q], xp[q] + d * 4, d < T);
    }
  float acc[RPW][NT8][4];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][q][e] = 0.f;
  const uint32_t wbase = ring_u + (uint32_t)(warp * RPW * kUnit);
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int s = t / kSS, sub = t - s * kSS, slot = s % kST;
      if (sub == 0) mbar_wait(full_u + 8 * slot, (s / kST) & 1);
      const uint32_t at = wbase + (uint32_t)(slot * kStage + sub * kCW * RPW * kUnit);
      uint4 smr[RPW];
      uint2 exr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(smr[r].x), "=r"(smr[r].y), "=r"(smr[r].z), "=r"(smr[r].w)
                     : "r"(at + r * kUnit + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(exr[r].x), "=r"(exr[r].y) : "r"(at + r * kUnit + 512 + lane * 8));
      }
      uint4 a0[RPW], a1[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        if constexpr (NT8 == 1 && MEX == 0) {  // F124: m = 1 streams byte-index words (p.luta = base4)
          a0[r] = dec8bi(smr[r].x, smr[r].y, exr[r].x, p.luta);
          a1[r] = dec8bi(smr[r].z, smr[r].w, exr[r].y, p.luta);
        } else {
          a0[r] = dec8h(smr[r].x, smr[r].y, exr[r].x, p.luta, p.lutb);
          a1[r] = dec8h(smr[r].z, smr[r].w, exr[r].y, p.luta, p.lutb);
        }
      }
      // the next bulk copy (async proxy) overwrites this slot: order this warp's ld.shared (generic proxy) before it
      if (sub == kSS - 1) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int q = 0; q < NT8; ++q) {
          mma_bf16(acc[r][q], a0[r], xr[d][q].x, xr[d][q].y);
          mma_bf16(acc[r][q], a1[r], xr[d][q].z, xr[d][q].w);
        }
      const int nx = t + kDKX;
#pragma unroll
      for (int q = 0; q < NT8; ++q) ldx_if(xr[d][q], xp[q] + nx * 4, nx < T);
    }
    if (base == (T > 3 * kDKX ? 2 * kDKX : 0) && pen.x >= 0) {  // after step 3 kDKX - 1: x is in L2
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * p.K + (pen.x & 0xFFFF));
    }
  }
  // partials [wk][token][n] fp32 after the ring (rows padded by 4 floats)
  float* P = reinterpret_cast<float*>(ring + kST * kStage);
  const int BN = MEX == 0 ? p.BNb * 16 : 16 * RPW * WN;
  const int PS = BN + 4;
  {
    const int gq = lane >> 2;
    const int tq = lane & 3;
    float* Pw = P + wk * M * PS;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const int n0 = (wn * RPW + r) * 16 + gq;
#pragma unroll
      for (int q = 0; q < NT8; ++q) {
        const int tok = q * 8 + 2 * tq;
        if (tok < M) {
          Pw[tok * PS + n0] = acc[r][q][0];
          Pw[tok * PS + n0 + 8] = acc[r][q][2];
        }
        if (tok + 1 < M) {
          Pw[(tok + 1) * PS + n0] = acc[r][q][1];
          Pw[(tok + 1) * PS + n0 + 8] = acc[r][q][3];
        }
      }
    }
  }
  // escapes (w' = +-0 in the MMA): this lane adds w x into its own slab's word for (token, row lane)
  __syncwarp();
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u), wq = __uint_as_float((uint32_t)pen.y << 16);
    float* Pr = P + wk * M * PS + (pen.x >> 16);
#pragma unroll
    for (int t = 0; t < NT8 * 8; ++t)
      if (t < M) {
        const float xv = __uint_as_float(pxb[t] << 16);
        Pr[t * PS] += fmaf(wv, xv, -(wq * xv));
      }
  }
  consumers_sync();
  const int C4 = M * BN / 4;
  for (int c = threadIdx.x; c < C4; c += kCT) {
    const int e = c * 4;
    const int tok = e / BN;
    const int nl = e - tok * BN;
    float4 v = *reinterpret_cast<const float4*>(P + tok * PS + nl);
#pragma unroll
    for (int w = 1; w < WKT; ++w) {
      const float4 u = *reinterpret_cast<const float4*>(P + (w * M + tok) * PS + nl);
      v.x += u.x;
      v.y += u.y;
      v.z += u.z;
      v.w += u.w;
    }
    const size_t o = (size_t)tok * p.N + (size_t)blockIdx.x * BN + nl;
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&lo);
    u.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.out) + o) = u;
  }
}

template <int NT8, int RPW, int WKT, int MEX = 0>
static void launch(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = skb_kernel<NT8, RPW, WKT, MEX>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skb smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skb launch");
}

template <int NT8, int RPW, int WKT>
static void launch_by_m(const Params& p, int grid, int smem, cudaStream_t stream) {
  if constexpr (NT8 == 1) {
    switch (p.M) {
#define SKB_M_CASE(m) case m: launch<NT8, RPW, WKT, m>(p, grid, smem, stream); return;
      SKB_M_CASE(2) SKB_M_CASE(3) SKB_M_CASE(4)
      SKB_M_CASE(5) SKB_M_CASE(6) SKB_M_CASE(7) SKB_M_CASE(8)
#undef SKB_M_CASE
    }
  }
  launch<NT8, RPW, WKT, 0>(p, grid, smem, stream);
}
#endif

// prepare-time proof: the BF16 bits dec8h hands the MMAs for every weight of a relayout_hl stream, into out [N, K].
__global__ void skb_decode_kernel(const uint8_t* ws, uint32_t luta, uint32_t lutb, int BNb, int WN, int RPW, int T,
                                  int ncta, long long total, int K, uint16_t* out) {
  const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int lane = (int)(idx & 31);
  const long long unit = idx >> 5;
  const int per = kSS * kCW * RPW;  // units of one CTA in one stage
  const long long stg = unit / ((long long)ncta * per);
  const int rem = (int)(unit % ((long long)ncta * per));
  const int b = rem / per, rem2 = rem % per;
  const int t = (int)stg * kSS + rem2 / (kCW * RPW), w = (rem2 / RPW) % kCW, r = rem2 % RPW;
  const int rb = b * BNb + (w % WN) * RPW + r, j = (w / WN) * T + t;
  const uint8_t* base = ws + unit * kUnit;
  const uint4 s = *reinterpret_cast<const uint4*>(base + lane * 16);
  const uint2 e = *reinterpret_cast<const uint2*>(base + 512 + lane * 8);
  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 d = h ? dec8h(s.z, s.w, e.y, luta, lutb) : dec8h(s.x, s.y, e.x, luta, lutb);
    const int r0 = 16 * rb + g, k0 = 32 * j + 8 * tq + 4 * h;
    const uint32_t v[4] = {d.x, d.y, d.z, d.w};  // (r0, k0) (r0 + 8, k0) (r0, k0 + 2) (r0 + 8, k0 + 2), pairs along k
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const size_t o = (size_t)(r0 + 8 * (q & 1)) * K + k0 + 2 * (q >> 1);
      out[o] = (uint16_t)(v[q] & 0xFFFFu);
      out[o + 1] = (uint16_t)(v[q] >> 16);
    }
  }
}

}  // namespace skb

#if C54 == 0
// ws: relayout_hl() of an encode_hl array; esc: its corrections; x [M, K] bf16 (M <= 16).
torch::Tensor skb_gemm(torch::Tensor ws, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t luta,
                       int64_t lutb, int64_t BNb, int64_t WN) {
  using namespace skb;
  const int M = x.size(0);
  const int K = x.size(1);
  const int nt8 = (M + 7) / 8;
  const int RPW = (int)(BNb / WN);
  const int WK = kCW / (int)WN;
  TORCH_CHECK(M >= 1 && M <= 16 && K > 0 && K % (32 * WK) == 0 && N % (16 * BNb) == 0 && BNb % WN == 0 && kCW % WN == 0 &&
              K <= 65536, "skb shape");
  const int T = K / 32 / WK;
  TORCH_CHECK(T % kSS == 0 && T % kDKX == 0, "skb: T ", T);
  TORCH_CHECK(WN == 1 && Ec <= kCW && BNb * 16 <= 32, "skb: slab-owned corrections need WN 1, R <= 16, 32 rows");
  auto out = torch::empty({M, N}, x.options());
  skb::Params p;
  p.ws = reinterpret_cast<const uint8_t*>(ws.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.luta = (uint32_t)luta;
  p.lutb = (uint32_t)lutb;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.BNb = (int)BNb;
  p.WN = (int)WN;
  p.WK = WK;
  p.T = T;
  const int kStage = kSS * kCW * RPW * kUnit;
  const int smem = 256 + kST * kStage + WK * M * ((int)BNb * 16 + 4) * 4;
  TORCH_CHECK(smem <= 227 * 1024, "skb smem ", smem);
  const int grid = (int)(N / (16 * BNb));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define SKB_CASE(nt, rp, wk) \
  if (nt8 == nt && RPW == rp && WK == wk) { launch_by_m<nt, rp, wk>(p, grid, smem, st); return out; }
  SKB_CASE(1, 2, 16)
#undef SKB_CASE
  TORCH_CHECK(false, "no skb variant: nt8 ", nt8, " rpw ", RPW, " wk ", WK);
  return out;
}
#endif

torch::Tensor skb_decode(torch::Tensor ws, int64_t N, int64_t K, int64_t BNb, int64_t WN, int64_t luta, int64_t lutb) {
  auto out = torch::empty({N, K}, ws.options().dtype(torch::kInt16));
  const int RPW = (int)(BNb / WN);
  const int T = (int)(K / 32 / (skb::kCW / WN));
  const long long total = (long long)(N / (16 * BNb)) * T * skb::kCW * RPW * 32;
  skb::skb_decode_kernel<<<(unsigned)((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(ws.data_ptr()), (uint32_t)luta, (uint32_t)lutb, (int)BNb, (int)WN, RPW, T,
      (int)(N / (16 * BNb)), total, (int)K, reinterpret_cast<uint16_t*>(out.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skb_decode");
  return out;
}
#if C54 == 0

namespace skb {
template <int NT8, int RPW, int WKT, int MEX = 0>
__global__ void __launch_bounds__(kThreads, 1) g022_kernel(const Params p) {
  static_assert(MEX == 0 || (NT8 == 1 && MEX >= 2 && MEX <= 8), "skb multi-token M domain");
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kStage = kSS * kCW * RPW * kUnit;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[kST], empty[kST]
  uint8_t* ring = smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int T = p.T;
  const int nst = T / kSS;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copy first: the stream is bandwidth-bound from its first request on
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      const int s = 0;

        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + blockIdx.x) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 128));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 128), "r"(p.K * 2) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + kST * kStage), "l"(p.x), "r"(p.K * 2),
                       "r"(full_u + 128), "l"(pol_x)
                     : "memory");
      
    }
    for (int i = 0; i < kST; ++i) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCW * 32));  // every lane arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == kCW) {
    // producer: one bulk copy per stage; the consumers observe every copy through its full barrier
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));

      for (int s = 1; s < nst; ++s) {  // stage 0 went out at entry
        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + blockIdx.x) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      }
    }
    return;
  }
  constexpr int M = 1;
  const int2 pen = (lane >> 1) < p.Ec ? ld_int2(p.esc + ((size_t)blockIdx.x * 16 + warp) * p.Ec * 2 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  mbar_wait(full_u + 128, 0);
  float acc[RPW][NT8][4];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][q][e] = 0.f;
  const uint32_t wbase = ring_u + (uint32_t)(warp * RPW * kUnit);
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int s = t / kSS, sub = t - s * kSS, slot = s % kST;
      uint4 xr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(xr[r].x), "=r"(xr[r].y), "=r"(xr[r].z), "=r"(xr[r].w)
          : "r"(ring_u + kST * kStage + ((8 * r + (lane >> 2)) * T + (t ^ ((lane >> 2) & 1))) * 64 + (lane & 3) * 16));
      if (sub == 0) mbar_wait(full_u + 8 * slot, (s / kST) & 1);
      const uint32_t at = wbase + (uint32_t)(slot * kStage + sub * kCW * RPW * kUnit);
      uint4 smr[RPW];
      uint2 exr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(smr[r].x), "=r"(smr[r].y), "=r"(smr[r].z), "=r"(smr[r].w)
                     : "r"(at + r * kUnit + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(exr[r].x), "=r"(exr[r].y) : "r"(at + r * kUnit + 512 + lane * 8));
      }
      uint4 a0[RPW], a1[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        if constexpr (NT8 == 1 && MEX == 0) {  // F124: m = 1 streams byte-index words (p.luta = base4)
          a0[r] = dec8bi(smr[r].x, smr[r].y, exr[r].x, p.luta);
          a1[r] = dec8bi(smr[r].z, smr[r].w, exr[r].y, p.luta);
        } else {
          a0[r] = dec8h(smr[r].x, smr[r].y, exr[r].x, p.luta, p.lutb);
          a1[r] = dec8h(smr[r].z, smr[r].w, exr[r].y, p.luta, p.lutb);
        }
      }
      // the next bulk copy (async proxy) overwrites this slot: order this warp's ld.shared (generic proxy) before it
      if (sub == kSS - 1 && s + kST < nst) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int q = 0; q < NT8; ++q) {
          mma_bf16(acc[r][q], a0[r], xr[r].x, xr[r].y);
          mma_bf16(acc[r][q], a1[r], xr[r].z, xr[r].w);
        }
    }
    if (base == (T > 3 * kDKX ? 2 * kDKX : 0) && pen.x >= 0) {  // after step 3 kDKX - 1: x is in L2
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * p.K + (pen.x & 0xFFFF));
    }
  }
  const int g = lane >> 2;
  float cv = 0.f;
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u);
    const float wq = __uint_as_float((uint32_t)pen.y << 16);
    const float xv = __uint_as_float(pxb[0] << 16);
    cv = fmaf(wv, xv, -(wq * xv));
  }
  const float c00 = __shfl_sync(0xffffffffu, cv, 2 * g);
  const float c01 = __shfl_sync(0xffffffffu, cv, 2 * g + 1);
  const float c10 = __shfl_sync(0xffffffffu, cv, 2 * g + 16);
  const float c11 = __shfl_sync(0xffffffffu, cv, 2 * g + 17);
  float v0 = ((g & 1) ? acc[0][0][1] : acc[0][0][0]) + c00;
  float v1 = ((g & 1) ? acc[0][0][3] : acc[0][0][2]) + c01;
  v0 += ((g & 1) ? acc[1][0][1] : acc[1][0][0]) + c10;
  v1 += ((g & 1) ? acc[1][0][3] : acc[1][0][2]) + c11;
  v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 9);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 18);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
  if (lane == 0) {
    const __nv_bfloat162 y = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)blockIdx.x * 32 + 2 * warp) = y;
  }
}

template <int NT8, int RPW, int WKT, int MEX = 0>
__global__ void __launch_bounds__(kThreads, 1) g022_static_t16_kernel(const Params p) {
  static_assert(MEX == 0 || (NT8 == 1 && MEX >= 2 && MEX <= 8), "skb multi-token M domain");
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int kStage = kSS * kCW * RPW * kUnit;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[kST], empty[kST]
  uint8_t* ring = smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int T = 16;
  const int nst = T / kSS;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copy first: the stream is bandwidth-bound from its first request on
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w; (void)pol_x; (void)pol;
      const int s = 0;

        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(p.ws + ((size_t)s * gridDim.x + blockIdx.x) * kStage), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 128));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 128), "r"(8192 * 2) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + kST * kStage), "l"(p.x), "r"(8192 * 2),
                       "r"(full_u + 128), "l"(pol_x)
                     : "memory");
      
    }
    for (int i = 0; i < kST; ++i) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCW * 32));  // every lane arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int issuer_warp = __shfl_sync(0xffffffffu, warp, 0);
  if (issuer_warp == kCW) {
    // All producer lanes elect one issuer before the unchanged serial body.
    uint32_t elected;
    asm volatile("{ .reg .pred ep; elect.sync _|ep, 0xffffffff; selp.b32 %0, 1, 0, ep; }" : "=r"(elected));
    if (elected) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));

      const uint8_t* wptr = p.ws + (size_t)blockIdx.x * kStage;
      const size_t wstride = (size_t)gridDim.x * kStage;
#pragma unroll 15
      for (int s = 1; s < nst; ++s) {  // stage 0 went out at entry
        const int slot = s % kST;
        if (s >= kST) mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        wptr += wstride;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(wptr), "n"(kStage),
                       "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      }
    }
    return;
  }
  constexpr int M = 1;
  const int2 pen = (lane >> 1) < p.Ec ? ld_int2(p.esc + ((size_t)blockIdx.x * 16 + warp) * (uint32_t)p.Ec * 2 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  mbar_wait(full_u + 128, 0);
  float acc[RPW][NT8][4];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][q][e] = 0.f;
  const uint32_t wbase = ring_u + (uint32_t)(warp * RPW * kUnit);
#pragma unroll 4
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int s = t / kSS, sub = t - s * kSS, slot = s % kST;
      uint4 xr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(xr[r].x), "=r"(xr[r].y), "=r"(xr[r].z), "=r"(xr[r].w)
          : "r"(ring_u + kST * kStage + ((8 * r + (lane >> 2)) * T + (t ^ ((lane >> 2) & 1))) * 64 + (lane & 3) * 16));
      if (sub == 0) mbar_wait(full_u + 8 * slot, (s / kST) & 1);
      const uint32_t at = wbase + (uint32_t)(slot * kStage + sub * kCW * RPW * kUnit);
      uint4 smr[RPW];
      uint2 exr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(smr[r].x), "=r"(smr[r].y), "=r"(smr[r].z), "=r"(smr[r].w)
                     : "r"(at + r * kUnit + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(exr[r].x), "=r"(exr[r].y) : "r"(at + r * kUnit + 512 + lane * 8));
      }
      uint4 a0[RPW], a1[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        if constexpr (NT8 == 1 && MEX == 0) {  // F124: m = 1 streams byte-index words (p.luta = base4)
          a0[r] = dec8bi(smr[r].x, smr[r].y, exr[r].x, p.luta);
          a1[r] = dec8bi(smr[r].z, smr[r].w, exr[r].y, p.luta);
        } else {
          a0[r] = dec8h(smr[r].x, smr[r].y, exr[r].x, p.luta, p.lutb);
          a1[r] = dec8h(smr[r].z, smr[r].w, exr[r].y, p.luta, p.lutb);
        }
      }
      // the next bulk copy (async proxy) overwrites this slot: order this warp's ld.shared (generic proxy) before it
      if (sub == kSS - 1 && s + kST < nst) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int q = 0; q < NT8; ++q) {
          mma_bf16(acc[r][q], a0[r], xr[r].x, xr[r].y);
          mma_bf16(acc[r][q], a1[r], xr[r].z, xr[r].w);
        }
    }
    if (base == (T > 3 * kDKX ? 2 * kDKX : 0) && pen.x >= 0) {  // after step 3 kDKX - 1: x is in L2
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * 8192 + (pen.x & 0xFFFF));
    }
  }
  const int g = lane >> 2;
  float cv = 0.f;
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u);
    const float wq = __uint_as_float((uint32_t)pen.y << 16);
    const float xv = __uint_as_float(pxb[0] << 16);
    cv = fmaf(wv, xv, -(wq * xv));
  }
  const float c00 = __shfl_sync(0xffffffffu, cv, 2 * g);
  const float c01 = __shfl_sync(0xffffffffu, cv, 2 * g + 1);
  const float c10 = __shfl_sync(0xffffffffu, cv, 2 * g + 16);
  const float c11 = __shfl_sync(0xffffffffu, cv, 2 * g + 17);
  float v0 = ((g & 1) ? acc[0][0][1] : acc[0][0][0]) + c00;
  float v1 = ((g & 1) ? acc[0][0][3] : acc[0][0][2]) + c01;
  v0 += ((g & 1) ? acc[1][0][1] : acc[1][0][0]) + c10;
  v1 += ((g & 1) ? acc[1][0][3] : acc[1][0][2]) + c11;
  v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 9);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 18);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
  if (lane == 0) {
    const __nv_bfloat162 y = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)blockIdx.x * 32 + 2 * warp) = y;
  }
}

template <int NT8, int RPW, int WKT, int MEX = 0>
static void launch_g022(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = g022_kernel<NT8, RPW, WKT, MEX>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skb smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skb launch");
}

template <int NT8, int RPW, int WKT, int MEX = 0>
static void launch_g022_static_t16(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = g022_static_t16_kernel<NT8, RPW, WKT, MEX>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "skb smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "skb launch");
}

}
torch::Tensor g022_skb_gemm(torch::Tensor ws, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t luta,
                       int64_t lutb, int64_t BNb, int64_t WN) {
  using namespace skb;
  const int M = x.size(0);
  const int K = x.size(1);
  const int nt8 = (M + 7) / 8;
  const int RPW = (int)(BNb / WN);
  const int WK = kCW / (int)WN;
  TORCH_CHECK(M == 1 && RPW == 2 && WK == 16 && BNb == 2 && K > 0 && K % (32 * WK) == 0 && N % (16 * BNb) == 0 && BNb % WN == 0 && kCW % WN == 0 &&
              K <= 40960, "skb shape");
  const int T = K / 32 / WK;
  TORCH_CHECK(T % kSS == 0 && T % kDKX == 0, "skb: T ", T);
  TORCH_CHECK(WN == 1 && Ec <= kCW && BNb * 16 <= 32, "skb: slab-owned corrections need WN 1, R <= 16, 32 rows");
  auto out = torch::empty({M, N}, x.options());
  skb::Params p;
  p.ws = reinterpret_cast<const uint8_t*>(ws.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.luta = (uint32_t)luta;
  p.lutb = (uint32_t)lutb;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.BNb = (int)BNb;
  p.WN = (int)WN;
  p.WK = WK;
  p.T = T;
  const int kStage = kSS * kCW * RPW * kUnit;
  const int smem = 256 + kST * kStage + K * 2;
  TORCH_CHECK(smem <= 227 * 1024, "skb smem ", smem);
  const int grid = (int)(N / (16 * BNb));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (K == 8192)
    launch_g022_static_t16<1, 2, 16, 0>(p, grid, smem, st);
  else
    launch_g022<1, 2, 16, 0>(p, grid, smem, st);
  return out;
}


namespace d321r {
struct Format {
  uint16_t masks[256];
  uint32_t base;
};
static_assert(sizeof(Format) == 516, "D321R grid-private format");

__device__ __forceinline__ uint4 load_w128(const void* address) {
  uint4 value;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(address));
  return value;
}
__device__ __forceinline__ uint2 load_w64(const void* address) {
  uint2 value;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
      : "=r"(value.x), "=r"(value.y) : "l"(address));
  return value;
}
__device__ __forceinline__ uint2 load_x64(const void* address) {
  uint2 value;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
      : "=r"(value.x), "=r"(value.y) : "l"(address));
  return value;
}
__device__ __forceinline__ float pair(uint32_t low, uint32_t high, uint32_t x, float a) {
  a = fmaf(__uint_as_float(__byte_perm(low, high, 0x5410)), thin::lo_bf(x), a);
  return fmaf(__uint_as_float(__byte_perm(low, high, 0x7632)), thin::hi_bf(x), a);
}


__device__ __forceinline__ float eight(uint4 low, uint32_t m0, uint32_t m1,
    uint32_t code, uint32_t base, uint2 x0, uint2 x1, float a) {
  uint32_t bytes = (code & 0x87878787u) + base;
  uint32_t high = __byte_perm(m0, bytes, 0x5140);
  a = pair(low.x, high, x0.x, a);
  high = __byte_perm(m0, bytes, 0x7362);
  a = pair(low.y, high, x0.y, a);
  const uint32_t rotated = __funnelshift_r(code, code, 4);
  bytes = (rotated & 0x87878787u) + base;
  high = __byte_perm(m1, bytes, 0x5140);
  a = pair(low.z, high, x1.x, a);
  high = __byte_perm(m1, bytes, 0x7362);
  return pair(low.w, high, x1.y, a);
}

__global__ __launch_bounds__(512, 1) void router_exact_fp32_28bit_kernel(
    const uint8_t* __restrict__ weights, const __nv_bfloat16* __restrict__ x,
    float* __restrict__ output, const __grid_constant__ Format format) {
  __shared__ float red[16][1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t group = static_cast<size_t>(blockIdx.x) * 16 + warp;
  const uint8_t* slot = weights + group * 2048;
  const __nv_bfloat16* xbase = x + warp * 512 + lane * 4;
  uint2 xr[4];
  uint4 wr[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) xr[s] = load_x64(xbase + s * 128);
#pragma unroll
  for (int s = 0; s < 3; ++s) wr[s] = load_w128(slot + s * 512 + lane * 16);
  const bool compressed = (format.masks[blockIdx.x] >> warp) & 1u;
  if (compressed) {
    const uint2 tail = load_w64(slot + 1536 + lane * 8);
    wr[3].x = tail.x;
    wr[3].y = tail.y;
  } else {
    wr[3] = load_w128(slot + 1536 + lane * 16);
  }
  float acc = 0.f;
  if (compressed) {
    acc = eight(wr[0], wr[2].x, wr[2].y, wr[3].x, format.base, xr[0], xr[1], acc);
    acc = eight(wr[1], wr[2].z, wr[2].w, wr[3].y, format.base, xr[2], xr[3], acc);
  } else {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      acc = fmaf(__uint_as_float(wr[s].x), thin::lo_bf(xr[s].x), acc);
      acc = fmaf(__uint_as_float(wr[s].y), thin::hi_bf(xr[s].x), acc);
      acc = fmaf(__uint_as_float(wr[s].z), thin::lo_bf(xr[s].y), acc);
      acc = fmaf(__uint_as_float(wr[s].w), thin::hi_bf(xr[s].y), acc);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    acc += __shfl_xor_sync(0xffffffffu, acc, offset);
  if (lane == 0) red[warp][0] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float value = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) value += red[w][0];
    output[blockIdx.x] = value;
  }
}
}  // namespace d321r

torch::Tensor d321r_router_exact_fp32_28bit_gemm(torch::Tensor weights,
    torch::Tensor x, std::vector<int64_t> masks, int64_t base_word) {
  TORCH_CHECK(weights.is_cuda() && x.is_cuda() && weights.device() == x.device(),
              "D321R CUDA device");
  TORCH_CHECK(weights.scalar_type() == torch::kInt32 && weights.is_contiguous()
              && weights.numel() == 2097152
              && reinterpret_cast<uintptr_t>(weights.data_ptr()) % 16 == 0,
              "D321R fixed packed slots");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous()
              && x.dim() == 2 && x.size(0) == 1 && x.size(1) == 8192
              && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "D321R original BF16 X");
  TORCH_CHECK(masks.size() == 256 && base_word >= 0
              && (base_word & 255) <= 120
              && static_cast<uint64_t>(base_word) ==
                 static_cast<uint64_t>(base_word & 255) * 0x01010101u,
              "D321R immutable format");
  d321r::Format format;
  for (int row = 0; row < 256; ++row) {
    TORCH_CHECK(masks[row] >= 0 && masks[row] <= 65535, "D321R row mask");
    format.masks[row] = static_cast<uint16_t>(masks[row]);
  }
  format.base = static_cast<uint32_t>(base_word);
  const c10::cuda::CUDAGuard guard(weights.device());
  auto out = torch::empty({1, 256}, x.options().dtype(torch::kFloat32));
  d321r::router_exact_fp32_28bit_kernel<<<256, 512, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(weights.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), format);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "D321R exact FP32 projection");
  return out;
}

namespace skb {
__device__ __forceinline__ uint4 fb_dec8(uint32_t l0, uint32_t l1, uint32_t w, uint32_t m, uint32_t b) {
  const uint32_t r = __funnelshift_r(w, w, 4);
  const uint32_t h0 = (w & m) + b, h1 = (r & m) + b;
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}
constexpr int kFbHdr = 128;     // 16 warps x (widemask, overflow byte offset)
constexpr int kFbFixed = 1408;  // per warp: 2 x 512 B low bytes, 256 B (P, Q), 128 B R

template <int OVCAP>
__global__ void __launch_bounds__(kThreads, 1) fbls_kernel(const Params p) {
  constexpr int NT8 = 1, RPW = 2;
  extern __shared__ __align__(128) uint8_t fb_smem[];
  constexpr int kStage = kFbHdr + kCW * kFbFixed + OVCAP;
  static_assert(kStage % 128 == 0, "B-ls stage alignment");
  uint64_t* bars = reinterpret_cast<uint64_t*>(fb_smem);  // full[kST], empty[kST]
  uint8_t* ring = fb_smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int T = 16;
  const int nst = T / kSS;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copy first: the stream is bandwidth-bound from its first request on
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u), "n"(kStage) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u), "l"(p.ws + (size_t)blockIdx.x * kStage), "n"(kStage), "r"(full_u), "l"(pol)
                   : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 128));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 128), "r"(8192 * 2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + kST * kStage), "l"(p.x), "r"(8192 * 2), "r"(full_u + 128), "l"(pol_x)
                   : "memory");
    }
    for (int i = 0; i < kST; ++i) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCW * 32));  // every lane arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int issuer_warp = __shfl_sync(0xffffffffu, warp, 0);
  if (issuer_warp == kCW) {
    uint32_t elected;
    asm volatile("{ .reg .pred ep; elect.sync _|ep, 0xffffffff; selp.b32 %0, 1, 0, ep; }" : "=r"(elected));
    if (elected) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wptr = p.ws + (size_t)blockIdx.x * kStage;
      const size_t wstride = (size_t)gridDim.x * kStage;
      // z1_v6j's refill pacing (bf16-95; rate bf16-107): refill s waits for entry + (s - 1) periods of every CTA's
      // stage bytes at 5.0 TB/s, so a CTA ahead of the aggregate DRAM rate leaves the DRAM to the others
      const unsigned long long pace = (unsigned long long)gridDim.x * kStage * 10ull / 50000ull;  // 5.0 TB/s
      unsigned long long t0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#pragma unroll 15
      for (int s = 1; s < nst; ++s) {  // stage 0 went out at entry
        const int slot = s % kST;
        if (s >= kST) {
          mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
          unsigned long long now;
          do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          } while (now < t0 + (unsigned long long)(s - 1) * pace);
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        wptr += wstride;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(wptr), "n"(kStage), "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      }
    }
    return;
  }
  constexpr int M = 1;
  const int2 pen = (lane >> 1) < p.Ec ? ld_int2(p.esc + ((size_t)blockIdx.x * 16 + warp) * (uint32_t)p.Ec * 2 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  uint32_t leq, llt;
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
  mbar_wait(full_u + 128, 0);
  float acc[RPW][NT8][4];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][q][e] = 0.f;
  const uint32_t hdr_u = ring_u + (uint32_t)(warp * 8);
  const uint32_t fix_u = ring_u + (uint32_t)(kFbHdr + warp * kFbFixed);
  const uint32_t ov_u = ring_u + (uint32_t)(kFbHdr + kCW * kFbFixed);
#pragma unroll 4
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int s = t / kSS, sub = t - s * kSS, slot = s % kST;
      uint4 xr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(xr[r].x), "=r"(xr[r].y), "=r"(xr[r].z), "=r"(xr[r].w)
          : "r"(ring_u + kST * kStage + ((8 * r + (lane >> 2)) * T + (t ^ ((lane >> 2) & 1))) * 64 + (lane & 3) * 16));
      if (sub == 0) mbar_wait(full_u + 8 * slot, (s / kST) & 1);
      uint4 a0[RPW], a1[RPW];
      {
        const uint32_t so = (uint32_t)(slot * kStage);
        uint2 hdr, pq;
        uint4 l0, l1;
        uint32_t rw;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(hdr.x), "=r"(hdr.y) : "r"(hdr_u + so));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w)
                     : "r"(fix_u + so + lane * 16));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w)
                     : "r"(fix_u + so + 512 + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(pq.x), "=r"(pq.y) : "r"(fix_u + so + 1024 + lane * 8));
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rw) : "r"(fix_u + so + 1280 + lane * 4));
        // word 3: rebuilt from the narrow words' spare bits, or the wide lane's overflow word
        uint32_t w3 = (pq.y >> 1) + (pq.x >> 2) + (rw << 1);
        uint32_t m, b;
        const uint32_t oa = ov_u + so + hdr.y + 4u * (uint32_t)__popc(hdr.x & llt);
        asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %3, 0;\n@q ld.shared.u32 %0, [%4];\n"
                     "selp.b32 %1, %5, %6, q;\nselp.b32 %2, %7, %8, q;\n}"
                     : "+r"(w3), "=r"(m), "=r"(b)
                     : "r"(hdr.x & leq), "r"(oa), "n"(0x87878787u), "n"(0x83838383u), "r"(p.luta), "r"(p.lutb));
        a0[0] = fb_dec8(l0.x, l0.y, pq.x, m, b);
        a1[0] = fb_dec8(l0.z, l0.w, pq.y, m, b);
        a0[1] = fb_dec8(l1.x, l1.y, rw, m, b);
        a1[1] = fb_dec8(l1.z, l1.w, w3, m, b);
      }
      // the next bulk copy (async proxy) overwrites this slot: order this warp's ld.shared (generic proxy) before it
      if (sub == kSS - 1 && s + kST < nst) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int q = 0; q < NT8; ++q) {
          mma_bf16(acc[r][q], a0[r], xr[r].x, xr[r].y);
          mma_bf16(acc[r][q], a1[r], xr[r].z, xr[r].w);
        }
    }
    if (base == (T > 3 * kDKX ? 2 * kDKX : 0) && pen.x >= 0) {  // after step 3 kDKX - 1: x is in L2
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * 8192 + (pen.x & 0xFFFF));
    }
  }
  const int g = lane >> 2;
  float cv = 0.f;
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u);
    const float wq = __uint_as_float((uint32_t)pen.y << 16);
    const float xv = __uint_as_float(pxb[0] << 16);
    cv = fmaf(wv, xv, -(wq * xv));
  }
  const float c00 = __shfl_sync(0xffffffffu, cv, 2 * g);
  const float c01 = __shfl_sync(0xffffffffu, cv, 2 * g + 1);
  const float c10 = __shfl_sync(0xffffffffu, cv, 2 * g + 16);
  const float c11 = __shfl_sync(0xffffffffu, cv, 2 * g + 17);
  float v0 = ((g & 1) ? acc[0][0][1] : acc[0][0][0]) + c00;
  float v1 = ((g & 1) ? acc[0][0][3] : acc[0][0][2]) + c01;
  v0 += ((g & 1) ? acc[1][0][1] : acc[1][0][0]) + c10;
  v1 += ((g & 1) ? acc[1][0][3] : acc[1][0][2]) + c11;
  v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 9);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 18);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
  if (lane == 0) {
    const __nv_bfloat162 y = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)blockIdx.x * 32 + 2 * warp) = y;
  }
}

template <int OVCAP>
static void launch_fbls(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = fbls_kernel<OVCAP>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "fbls smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fbls launch");
}
}  // namespace skb

// wsb: B-ls stages [T][N / 32][stage]; esc / Ec: G022's P1 corrections; base4 / nbase4: wide / narrow window bases
torch::Tensor fbls_gemm(torch::Tensor wsb, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t base4,
                        int64_t nbase4, int64_t ovcap) {
  using namespace skb;
  const int M = x.size(0);
  const int K = x.size(1);
  TORCH_CHECK(M == 1 && K == 8192 && N % 32 == 0 && Ec <= kCW, "fbls shape");
  auto out = torch::empty({M, N}, x.options());
  skb::Params p;
  p.ws = reinterpret_cast<const uint8_t*>(wsb.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.luta = (uint32_t)base4;
  p.lutb = (uint32_t)nbase4;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.BNb = 2;
  p.WN = 1;
  p.WK = 16;
  p.T = 16;
  const int kStage = kFbHdr + kCW * kFbFixed + (int)ovcap;
  const int smem = 256 + kST * kStage + K * 2;
  TORCH_CHECK(wsb.numel() == (int64_t)16 * (N / 32) * kStage, "fbls stream size");
  const int grid = (int)(N / 32);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // overflow capacities in 128-byte steps; a larger need takes G022 (bf16-76's all-wide B-ls read slower than G022)
  if (ovcap == 896) launch_fbls<896>(p, grid, smem, st);
  else if (ovcap == 1024) launch_fbls<1024>(p, grid, smem, st);
  else if (ovcap == 1152) launch_fbls<1152>(p, grid, smem, st);
  else TORCH_CHECK(false, "fbls: no variant for ovcap ", ovcap);
  return out;
}

// z1 kernel WB (F1): out = x . W^T for m <= 8 with W as the MMA's B operand: 8 rows per CTA, Format A slab.
// Each of 16 warps copies its own K / 16 columns' weights and x per stage at entry: no cross-warp wait before MMAs.
// Escapes: W x - v_dec x by two FMAs from exact (W, v_dec) BF16 pairs (z1_v6o's EX 1, bf16-114).
// Partials summed in smem. lane f's port (bf16-91): one token compiled in (kM).
namespace z1wb {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_wait_n(int n) {  // n pending groups allowed (0..7; unrolled callers pass a constant)
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {  // a1 = a3 = 0 (tokens 8..15)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void named_bar(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

constexpr int NW = 16;
constexpr int WSB = 768;   // weight bytes per warp per stage: L [32 lanes][16 B], C [32 lanes][8 B]
constexpr int XR = 160;    // x row bytes per stage in smem: 128 + 32 (conflict-free 8-B A-fragment loads)
constexpr int XS = 8 * XR; // x bytes per warp per stage (8 token rows)
constexpr int kM = 1;      // tokens (the port's one-token build)

struct Params {
  const uint8_t* slab;     // [ctas][NS][NW][WSB]
  const uint8_t* entry;    // [ctas][eb]: u32 [4] (bw4, n_esc), then NW warp parts of wpb bytes
  const __nv_bfloat16* x;  // [kM][K]
  __nv_bfloat16* out;      // [kM][n]
  int K, n, eb, wpb;
};

template <int NS>
__global__ void __launch_bounds__(NW * 32, 1) k_wb(const Params P) {
  extern __shared__ __align__(1024) uint8_t z1wb_smem[];
  uint8_t* smem = z1wb_smem;
  constexpr int WS = WSB + XS;  // bytes per warp per stage
  const uint32_t warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0), lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, t = lane & 3u;
  const int cta = blockIdx.x;
  const uint8_t* ent = P.entry + (size_t)cta * P.eb;
  const uint32_t bw4 = *reinterpret_cast<const uint32_t*>(ent);  // first: a load after the copies queues behind them
  const uint32_t wb = smem_u32(smem) + warp * NS * WS;
  const uint32_t ep = smem_u32(smem) + NW * NS * WS + warp * P.wpb;
  float* red = reinterpret_cast<float*>(smem + NW * NS * WS + NW * P.wpb);  // [NW][8 tokens][8 rows]
  const int kw = P.K / NW;                                                // columns per warp
  const uint8_t* ws = P.slab + ((size_t)cta * NS * NW + warp) * WSB;
#pragma unroll
  for (int s = 0; s < NS; ++s) {  // group s: stage s's weights and x columns (+ the warp's escapes in group 0)
    const uint32_t sb = wb + s * WS;
    const uint8_t* src = ws + (size_t)s * NW * WSB;
    cp16(sb + lane * 16, src + lane * 16);
    if (lane < 16) cp16(sb + 512 + lane * 16, src + 512 + lane * 16);
    for (int i = (int)lane; i < kM * 8; i += 32) {  // m rows x 8 chunks of 16 B
      const int r = i >> 3, cc = i & 7;
      cp16(sb + WSB + r * XR + cc * 16, P.x + (size_t)r * P.K + warp * kw + s * 64 + cc * 8);
    }
    if (s == 0)
      for (int c = (int)lane; c < P.wpb / 16; c += 32) cp16(ep + 16 * c, ent + 16 + warp * P.wpb + 16 * c);
    cp_commit();
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};  // (token g, rows 2t / 2t + 1); [2], [3] = tokens 8.., unused
  uint32_t epos = ep;
  uint2 en = make_uint2(0, 0);
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    cp_wait_n(NS - 1 - s);  // stage s has landed (this lane's chunks) ...
    __syncwarp();           // ... and every lane's
    if (s == 0) en = lds64(epos);
    const uint32_t sb = wb + s * WS;
    const uint4 L = lds128(sb + lane * 16);
    const uint2 Cw = lds64(sb + 512 + lane * 8);
    uint2 xa[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) xa[f] = lds64(sb + WSB + g * XR + 32 * f + 8 * t);  // rows >= m: stale, unused
    const uint32_t Lw[4] = {L.x, L.y, L.z, L.w}, Cs[2] = {Cw.x, Cw.y};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint32_t C = Cs[p];
      const uint32_t he = ((C << 4) & 0x80808080u) + (C & 0x07070707u) + bw4;  // tile 2p: sign << 7 | slot
      const uint32_t ho = (C & 0x80808080u) + ((C >> 4) & 0x07070707u) + bw4;  // tile 2p + 1
      mma16816(acc, xa[2 * p].x, xa[2 * p].y, prmt(Lw[2 * p], he, 0x5140), prmt(Lw[2 * p], he, 0x7362));
      mma16816(acc, xa[2 * p + 1].x, xa[2 * p + 1].y, prmt(Lw[2 * p + 1], ho, 0x5140), prmt(Lw[2 * p + 1], ho, 0x7362));
    }
    // this stage's escapes (warp-uniform, rare): W x[g][column] - v_dec x[g][column] by two FMAs, both products exact
    // in FP32, into the lanes holding the row (t = row / 2); en.y = W | v_dec << 16 as BF16 bits (z1_v6o's EX 1)
    while ((en.x >> 26) == (uint32_t)s) {
      const uint32_t row = (en.x >> 16) & 255u, kc = en.x & 127u;
      const float d = (row >> 1) == t ? __uint_as_float(en.y << 16) : 0.f;
      const float dv = (row >> 1) == t ? -__uint_as_float(en.y & 0xFFFF0000u) : 0.f;
      const float xv = __uint_as_float(lds_u16(sb + WSB + g * XR + 2 * kc) << 16);
      acc[0] = __fmaf_rn((row & 1u) ? 0.f : d, xv, __fmaf_rn((row & 1u) ? 0.f : dv, xv, acc[0]));
      acc[1] = __fmaf_rn((row & 1u) ? d : 0.f, xv, __fmaf_rn((row & 1u) ? dv : 0.f, xv, acc[1]));
      epos += 8;
      en = lds64(epos);
    }
  }
  if ((int)g < kM) {
    red[(warp * 8 + g) * 8 + 2 * t] = acc[0];
    red[(warp * 8 + g) * 8 + 2 * t + 1] = acc[1];
  }
  named_bar(1, NW * 32);
  if ((int)threadIdx.x < 8 * kM) {
    const int tok = threadIdx.x >> 3, row = threadIdx.x & 7;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) v += red[(w * 8 + tok) * 8 + row];
    P.out[(size_t)tok * P.n + cta * 8 + row] = __float2bfloat16_rn(v);
  }
}

template <int NS>
static void launch_wb(const Params& P, int ctas, cudaStream_t st) {
  const int smem = NW * NS * (WSB + XS) + NW * P.wpb + NW * 64 * 4;
  TORCH_CHECK(smem <= 232448, "z1wb: shared memory over the limit");
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(k_wb<NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "z1wb: cudaFuncSetAttribute failed");
    configured = smem;
  }
  k_wb<NS><<<ctas, NW * 32, smem, st>>>(P);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "z1wb: launch failed");
}

}  // namespace z1wb

// slab / entry / eb / wpb: _z1wb_encode of the unpooler's rows 0-1023; x [1][4096], 16-B aligned (cp.async source)
torch::Tensor z1wb_gemm(torch::Tensor slab, torch::Tensor entry, int64_t eb, int64_t wpb, torch::Tensor x, int64_t n) {
  const int64_t K = x.dim() == 2 ? x.size(1) : 0;
  TORCH_CHECK(x.dim() == 2 && x.size(0) == z1wb::kM && K == 4096 && n % 8 == 0 && x.is_contiguous() &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && eb % 16 == 0 && wpb % 16 == 0 &&
                  eb == 16 + 16 * wpb && slab.numel() == (n / 8) * 4 * z1wb::NW * z1wb::WSB &&
                  entry.numel() == (n / 8) * eb,
              "z1wb: shape / layout");
  auto out = torch::empty({x.size(0), n}, x.options());
  z1wb::Params P;
  P.slab = reinterpret_cast<const uint8_t*>(slab.data_ptr());
  P.entry = reinterpret_cast<const uint8_t*>(entry.data_ptr());
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.K = (int)K;
  P.n = (int)n;
  P.eb = (int)eb;
  P.wpb = (int)wpb;
  z1wb::launch_wb<4>(P, (int)(n / 8), at::cuda::getCurrentCUDAStream());
  return out;
}
namespace skb {
template <int OVCAP>
__global__ void __launch_bounds__((9 * 32 + 32), 1) li_q1p_kernel(const Params p) {
  constexpr int NT8 = 1, RPW = 2;
  extern __shared__ __align__(128) uint8_t li_q1p_smem[];
  constexpr int kStage = kFbHdr + 9 * kFbFixed;
  static_assert(kStage % 128 == 0, "B-ls stage alignment");
  uint64_t* bars = reinterpret_cast<uint64_t*>(li_q1p_smem);  // full[kST], empty[kST]
  uint8_t* ring = li_q1p_smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + kST), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int T = 16;
  const int nst = T / kSS;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copy first: the stream is bandwidth-bound from its first request on
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u), "n"(kStage) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u), "l"(p.ws + (size_t)blockIdx.x * kStage), "n"(kStage), "r"(full_u), "l"(pol)
                   : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 128));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 128), "r"(8192 * 2 + OVCAP) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + kST * kStage), "l"(p.x), "r"(8192 * 2), "r"(full_u + 128), "l"(pol_x)
                   : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + kST * kStage + 8192 * 2), "l"(p.ws + (size_t)gridDim.x * 16 * kStage + (size_t)blockIdx.x * OVCAP),
                   "n"(OVCAP), "r"(full_u + 128), "l"(pol) : "memory");
    }
    for (int i = 1; i < kST; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    {  // lane i Q1PE: the ring's other first stages from here too
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#pragma unroll
      for (int i = 1; i < kST; ++i) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * i), "n"(kStage) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + i * kStage), "l"(p.ws + ((size_t)i * gridDim.x + blockIdx.x) * kStage), "n"(kStage),
                     "r"(full_u + 8 * i), "l"(pol) : "memory");
      }
    }
    for (int i = 0; i < kST; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(9 * 32));  // every lane arrives
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int issuer_warp = __shfl_sync(0xffffffffu, warp, 0);
  if (issuer_warp == 9) {
    uint32_t elected;
    asm volatile("{ .reg .pred ep; elect.sync _|ep, 0xffffffff; selp.b32 %0, 1, 0, ep; }" : "=r"(elected));
    if (elected) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wptr = p.ws + ((size_t)(kST - 1) * gridDim.x + blockIdx.x) * kStage;
      const size_t wstride = (size_t)gridDim.x * kStage;
      // z1_v6j's refill pacing (bf16-95; rate bf16-107): refill s waits for entry + (s - 1) periods of every CTA's
      // stage bytes at 5.0 TB/s, so a CTA ahead of the aggregate DRAM rate leaves the DRAM to the others
      const unsigned long long pace = (unsigned long long)gridDim.x * kStage * 10ull / 50000ull;  // 5.0 TB/s
      unsigned long long t0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#pragma unroll 15
      for (int s = kST; s < nst; ++s) {  // stages 0 .. kST - 1 went out at entry
        const int slot = s % kST;
        if (s >= kST) {
          mbar_wait(empty_u + 8 * slot, ((s / kST) - 1) & 1);
          unsigned long long now;
          do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          } while (now < t0 + (unsigned long long)(s - 1) * pace);
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        wptr += wstride;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(wptr), "n"(kStage), "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      }
    }
    return;
  }
  constexpr int M = 1;
  const int2 pen = (lane >> 1) < p.Ec ? ld_int2(p.esc + ((size_t)blockIdx.x * 9 + warp) * (uint32_t)p.Ec * 2 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  uint32_t leq, llt;
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
  mbar_wait(full_u + 128, 0);
  float acc[RPW][NT8][4];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][q][e] = 0.f;
  const uint32_t hdr_u = ring_u + (uint32_t)(warp * 8);
  const uint32_t fix_u = ring_u + (uint32_t)(kFbHdr + warp * kFbFixed);
  const uint32_t ov_u = ring_u + (uint32_t)(kST * kStage + 8192 * 2);
#pragma unroll 4
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int s = t / kSS, sub = t - s * kSS, slot = s % kST;
      uint4 xr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(xr[r].x), "=r"(xr[r].y), "=r"(xr[r].z), "=r"(xr[r].w)
          : "r"(ring_u + kST * kStage + ((8 * r + (lane >> 2)) * T + (t ^ ((lane >> 2) & 1))) * 64 + (lane & 3) * 16));
      if (sub == 0) mbar_wait(full_u + 8 * slot, (s / kST) & 1);
      uint4 a0[RPW], a1[RPW];
      {
        const uint32_t so = (uint32_t)(slot * kStage);
        uint2 hdr, pq;
        uint4 l0, l1;
        uint32_t rw;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(hdr.x), "=r"(hdr.y) : "r"(hdr_u + so));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w)
                     : "r"(fix_u + so + lane * 16));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w)
                     : "r"(fix_u + so + 512 + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(pq.x), "=r"(pq.y) : "r"(fix_u + so + 1024 + lane * 8));
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rw) : "r"(fix_u + so + 1280 + lane * 4));
        // word 3: rebuilt from the narrow words' spare bits, or the wide lane's overflow word
        uint32_t w3 = (pq.y >> 1) + (pq.x >> 2) + (rw << 1);
        uint32_t m, b;
        const uint32_t oa = ov_u + hdr.y + 4u * (uint32_t)__popc(hdr.x & llt);
        asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %3, 0;\n@q ld.shared.u32 %0, [%4];\n"
                     "selp.b32 %1, %5, %6, q;\nselp.b32 %2, %7, %8, q;\n}"
                     : "+r"(w3), "=r"(m), "=r"(b)
                     : "r"(hdr.x & leq), "r"(oa), "n"(0x87878787u), "n"(0x83838383u), "r"(p.luta), "r"(p.lutb));
        a0[0] = fb_dec8(l0.x, l0.y, pq.x, m, b);
        a1[0] = fb_dec8(l0.z, l0.w, pq.y, m, b);
        a0[1] = fb_dec8(l1.x, l1.y, rw, m, b);
        a1[1] = fb_dec8(l1.z, l1.w, w3, m, b);
      }
      // the next bulk copy (async proxy) overwrites this slot: order this warp's ld.shared (generic proxy) before it
      if (sub == kSS - 1 && s + kST < nst) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int q = 0; q < NT8; ++q) {
          mma_bf16(acc[r][q], a0[r], xr[r].x, xr[r].y);
          mma_bf16(acc[r][q], a1[r], xr[r].z, xr[r].w);
        }
    }
    if (base == (T > 3 * kDKX ? 2 * kDKX : 0) && pen.x >= 0) {  // after step 3 kDKX - 1: x is in L2
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * 8192 + (pen.x & 0xFFFF));
    }
  }
  const int g = lane >> 2;
  float cv = 0.f;
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u);
    const float wq = __uint_as_float((uint32_t)pen.y << 16);
    const float xv = __uint_as_float(pxb[0] << 16);
    cv = fmaf(wv, xv, -(wq * xv));
  }
  const float c00 = __shfl_sync(0xffffffffu, cv, 2 * g);
  const float c01 = __shfl_sync(0xffffffffu, cv, 2 * g + 1);
  const float c10 = __shfl_sync(0xffffffffu, cv, 2 * g + 16);
  const float c11 = __shfl_sync(0xffffffffu, cv, 2 * g + 17);
  float v0 = ((g & 1) ? acc[0][0][1] : acc[0][0][0]) + c00;
  float v1 = ((g & 1) ? acc[0][0][3] : acc[0][0][2]) + c01;
  v0 += ((g & 1) ? acc[1][0][1] : acc[1][0][0]) + c10;
  v1 += ((g & 1) ? acc[1][0][3] : acc[1][0][2]) + c11;
  v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 9);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 18);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
  if (lane == 0) {
    const __nv_bfloat162 y = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)blockIdx.x * 18 + 2 * warp) = y;
  }
}

template <int OVCAP>
static void launch_li_q1p(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = li_q1p_kernel<OVCAP>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "fbls smem ", smem);
    configured = smem;
  }
  kern<<<grid, (9 * 32 + 32), smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fbls launch");
}
}  // namespace skb

// wsb: B-ls stages [T][N / 32][stage]; esc / Ec: G022's P1 corrections; base4 / nbase4: wide / narrow window bases
torch::Tensor li_q1p_gemm(torch::Tensor wsb, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t base4,
                        int64_t nbase4, int64_t ovcap) {
  using namespace skb;
  const int M = x.size(0);
  const int K = x.size(1);
  TORCH_CHECK(M == 1 && K == 8192 && N == 2304 && Ec <= 16, "fbls shape");
  auto out = torch::empty({M, N}, x.options());
  skb::Params p;
  p.ws = reinterpret_cast<const uint8_t*>(wsb.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.luta = (uint32_t)base4;
  p.lutb = (uint32_t)nbase4;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.BNb = 2;
  p.WN = 1;
  p.WK = 16;
  p.T = 16;
  const int kStage = kFbHdr + 9 * kFbFixed;
  const int smem = 256 + kST * kStage + K * 2 + (int)ovcap;
  TORCH_CHECK(wsb.numel() == (int64_t)(N / 18) * (16 * kStage + ovcap), "fbls stream size");
  const int grid = (int)(N / 18);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // overflow capacities in 128-byte steps; a larger need takes G022 (bf16-76's all-wide B-ls read slower than G022)
  if (ovcap == 6912) launch_li_q1p<6912>(p, grid, smem, st);
  else if (ovcap == 7168) launch_li_q1p<7168>(p, grid, smem, st);
  else if (ovcap == 7680) launch_li_q1p<7680>(p, grid, smem, st);
  else if (ovcap == 10240) launch_li_q1p<10240>(p, grid, smem, st);
  else TORCH_CHECK(false, "fbls: no variant for ovcap ", ovcap);
  return out;
}

// z1 kernel WB (F1): out = x . W^T for m <= 8 with W as the MMA's B operand: 8 rows per CTA, Format A slab.
// Each of 16 warps copies its own K / 16 columns' weights and x per stage at entry: no cross-warp wait before MMAs.
// Escapes: W x - v_dec x by two FMAs from exact (W, v_dec) BF16 pairs (z1_v6o's EX 1, bf16-114).
// Partials summed in smem. lane f's port (bf16-91): one token compiled in (kM).
namespace li_u1s {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void cp_wait_n(int n) {  // n pending groups allowed (0..7; unrolled callers pass a constant)
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {  // a1 = a3 = 0 (tokens 8..15)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void named_bar(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }

constexpr int NW = 16;
constexpr int WSB = 768;   // weight bytes per warp per stage: L [32 lanes][16 B], C [32 lanes][8 B]
constexpr int XR = 160;    // x row bytes per stage in smem: 128 + 32 (conflict-free 8-B A-fragment loads)
constexpr int XS = 8 * XR; // x bytes per warp per stage (8 token rows)
constexpr int kM = 1;      // tokens (the port's one-token build)

struct Params {
  const uint8_t* slab;     // [ctas][NS][NW][WSB]
  const uint8_t* entry;    // [ctas][eb]: u32 [4] (bw4, n_esc), then NW warp parts of wpb bytes
  const __nv_bfloat16* x;  // [kM][K]
  __nv_bfloat16* out;      // [kM][n]
  int K, n, eb, wpb;
};

template <int NS>
__global__ void __launch_bounds__(NW * 32, 1) li_u1s_kernel(const Params P) {
  extern __shared__ __align__(1024) uint8_t li_u1s_smem[];
  uint8_t* smem = li_u1s_smem;
  constexpr int WS = WSB + XS;  // bytes per warp per stage
  const uint32_t warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0), lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, t = lane & 3u;
  const int cta = blockIdx.x;
  const uint8_t* ent = P.entry + (size_t)cta * P.eb;
  const uint32_t bw4 = *reinterpret_cast<const uint32_t*>(ent);  // first: a load after the copies queues behind them
  const uint32_t wb = smem_u32(smem) + warp * NS * WS;
  const uint32_t ep = smem_u32(smem) + NW * NS * WS + warp * P.wpb;
  float* red = reinterpret_cast<float*>(smem + NW * NS * WS + NW * P.wpb);  // [NW][8 tokens][8 rows]
  const int kw = P.K / NW;                                                // columns per warp
  const uint8_t* ws = P.slab + ((size_t)cta * NS * NW + warp) * WSB;
#pragma unroll
  for (int s = 0; s < NS; ++s) {  // group s: stage s's weights and x columns (+ the warp's escapes in group 0)
    const uint32_t sb = wb + s * WS;
    const uint8_t* src = ws + (size_t)s * NW * WSB;
    cp16(sb + lane * 16, src + lane * 16);
    if (lane < 16) cp16(sb + 512 + lane * 16, src + 512 + lane * 16);
    for (int i = (int)lane; i < kM * 8; i += 32) {  // m rows x 8 chunks of 16 B
      const int r = i >> 3, cc = i & 7;
      cp16(sb + WSB + r * XR + cc * 16, P.x + (size_t)r * P.K + warp * kw + s * 64 + cc * 8);
    }
    if (s == 0)
      for (int c = (int)lane; c < P.wpb / 16; c += 32) cp16(ep + 16 * c, ent + 16 + warp * P.wpb + 16 * c);
    cp_commit();
  }
  float acc[4] = {0.f, 0.f, 0.f, 0.f};  // (token g, rows 2t / 2t + 1); [2], [3] = tokens 8.., unused
  uint32_t epos = ep;
  uint2 en = make_uint2(0, 0);
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    cp_wait_n(NS - 1 - s);  // stage s has landed (this lane's chunks) ...
    __syncwarp();           // ... and every lane's
    if (s == 0) en = lds64(epos);
    const uint32_t sb = wb + s * WS;
    const uint4 L = lds128(sb + lane * 16);
    const uint2 Cw = lds64(sb + 512 + lane * 8);
    uint2 xa[4];
#pragma unroll
    for (int f = 0; f < 4; ++f) xa[f] = lds64(sb + WSB + g * XR + 32 * f + 8 * t);  // rows >= m: stale, unused
    const uint32_t Lw[4] = {L.x, L.y, L.z, L.w}, Cs[2] = {Cw.x, Cw.y};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const uint32_t C = Cs[p];
      const uint32_t he = ((C << 4) & 0x80808080u) + (C & 0x07070707u) + bw4;  // tile 2p: sign << 7 | slot
      const uint32_t ho = (C & 0x80808080u) + ((C >> 4) & 0x07070707u) + bw4;  // tile 2p + 1
      mma16816(acc, xa[2 * p].x, xa[2 * p].y, prmt(Lw[2 * p], he, 0x5140), prmt(Lw[2 * p], he, 0x7362));
      mma16816(acc, xa[2 * p + 1].x, xa[2 * p + 1].y, prmt(Lw[2 * p + 1], ho, 0x5140), prmt(Lw[2 * p + 1], ho, 0x7362));
    }
    // this stage's escapes (warp-uniform, rare): W x[g][column] - v_dec x[g][column] by two FMAs, both products exact
    // in FP32, into the lanes holding the row (t = row / 2); en.y = W | v_dec << 16 as BF16 bits (z1_v6o's EX 1)
    while ((en.x >> 26) == (uint32_t)s) {
      const uint32_t row = (en.x >> 16) & 255u, kc = en.x & 127u;
      const float d = (row >> 1) == t ? __uint_as_float(en.y << 16) : 0.f;
      const float dv = (row >> 1) == t ? -__uint_as_float(en.y & 0xFFFF0000u) : 0.f;
      const float xv = __uint_as_float(lds_u16(sb + WSB + g * XR + 2 * kc) << 16);
      acc[0] = __fmaf_rn((row & 1u) ? 0.f : d, xv, __fmaf_rn((row & 1u) ? 0.f : dv, xv, acc[0]));
      acc[1] = __fmaf_rn((row & 1u) ? d : 0.f, xv, __fmaf_rn((row & 1u) ? dv : 0.f, xv, acc[1]));
      epos += 8;
      en = lds64(epos);
    }
  }
  if ((int)g < kM) {
    red[(warp * 8 + g) * 8 + 2 * t] = acc[0];
    red[(warp * 8 + g) * 8 + 2 * t + 1] = acc[1];
  }
  named_bar(1, NW * 32);
  if ((int)threadIdx.x < 8 * kM) {
    const int tok = threadIdx.x >> 3, row = threadIdx.x & 7;
    float v[16];  // red[(w * 8 + tok) * 8 + row] is red[w * 64 + threadIdx.x] at one token
#pragma unroll
    for (int w = 0; w < 16; ++w) v[w] = red[w * 64 + (int)threadIdx.x];
#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] += v[w + 8];
#pragma unroll
    for (int w = 0; w < 4; ++w) v[w] += v[w + 4];
    v[0] = (v[0] + v[2]) + (v[1] + v[3]);
    P.out[(size_t)tok * P.n + cta * 8 + row] = __float2bfloat16_rn(v[0]);
  }
}

template <int NS>
static void launch_wb(const Params& P, int ctas, cudaStream_t st) {
  const int smem = NW * NS * (WSB + XS) + NW * P.wpb + NW * 64 * 4;
  TORCH_CHECK(smem <= 232448, "li_u1s: shared memory over the limit");
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(li_u1s_kernel<NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "li_u1s: cudaFuncSetAttribute failed");
    configured = smem;
  }
  li_u1s_kernel<NS><<<ctas, NW * 32, smem, st>>>(P);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "li_u1s: launch failed");
}

}  // namespace li_u1s

// slab / entry / eb / wpb: _li_u1s_encode of the unpooler's rows 0-1023; x [1][4096], 16-B aligned (cp.async source)
torch::Tensor li_u1s_gemm(torch::Tensor slab, torch::Tensor entry, int64_t eb, int64_t wpb, torch::Tensor x, int64_t n) {
  const int64_t K = x.dim() == 2 ? x.size(1) : 0;
  TORCH_CHECK(x.dim() == 2 && x.size(0) == li_u1s::kM && K == 4096 && n % 8 == 0 && x.is_contiguous() &&
                  (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && eb % 16 == 0 && wpb % 16 == 0 &&
                  eb == 16 + 16 * wpb && slab.numel() == (n / 8) * 4 * li_u1s::NW * li_u1s::WSB &&
                  entry.numel() == (n / 8) * eb,
              "li_u1s: shape / layout");
  auto out = torch::empty({x.size(0), n}, x.options());
  li_u1s::Params P;
  P.slab = reinterpret_cast<const uint8_t*>(slab.data_ptr());
  P.entry = reinterpret_cast<const uint8_t*>(entry.data_ptr());
  P.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  P.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  P.K = (int)K;
  P.n = (int)n;
  P.eb = (int)eb;
  P.wpb = (int)wpb;
  li_u1s::launch_wb<4>(P, (int)(n / 8), at::cuda::getCurrentCUDAStream());
  return out;
}
namespace skb {
template <int OVCAP>
__global__ void __launch_bounds__(kThreads, 1) li_p1r8_kernel(const Params p) {
  constexpr int NT8 = 1, RPW = 2;
  extern __shared__ __align__(128) uint8_t li_p1r8_smem[];
  constexpr int kStage = kFbHdr + kCW * kFbFixed + OVCAP;
  static_assert(kStage % 128 == 0, "B-ls stage alignment");
  uint64_t* bars = reinterpret_cast<uint64_t*>(li_p1r8_smem);  // full[8], empty[8]
  uint8_t* ring = li_p1r8_smem + 256;
  const uint32_t full_u = smem_u32(bars), empty_u = smem_u32(bars + 8), ring_u = smem_u32(ring);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  constexpr int T = 16;
  const int nst = T / kSS;
  if (threadIdx.x == 0) {
    {  // stage 0's barrier and copy first: the stream is bandwidth-bound from its first request on
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint64_t pol_w, pol_x, pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      (void)pol_w;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u), "n"(kStage) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u), "l"(p.ws + (size_t)blockIdx.x * kStage), "n"(kStage), "r"(full_u), "l"(pol)
                   : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 128));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 128), "r"(8192 * 2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(ring_u + 8 * kStage), "l"(p.x), "r"(8192 * 2), "r"(full_u + 128), "l"(pol_x)
                   : "memory");
    }
    for (int i = 0; i < 8; ++i) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(full_u + 8 * i));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_u + 8 * i), "n"(kCW * 32));  // every lane arrives
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int issuer_warp = __shfl_sync(0xffffffffu, warp, 0);
  if (issuer_warp == kCW) {
    uint32_t elected;
    asm volatile("{ .reg .pred ep; elect.sync _|ep, 0xffffffff; selp.b32 %0, 1, 0, ep; }" : "=r"(elected));
    if (elected) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      const uint8_t* wptr = p.ws + (size_t)blockIdx.x * kStage;
      const size_t wstride = (size_t)gridDim.x * kStage;
      // z1_v6j's refill pacing (bf16-95; rate bf16-107): refill s waits for entry + (s - 1) periods of every CTA's
      // stage bytes at 5.0 TB/s, so a CTA ahead of the aggregate DRAM rate leaves the DRAM to the others
      const unsigned long long pace = (unsigned long long)gridDim.x * kStage * 10ull / 50000ull;  // 5.0 TB/s
      unsigned long long t0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
#pragma unroll 15
      for (int s = 1; s < nst; ++s) {  // stage 0 went out at entry
        const int slot = s % 8;
        if (s >= 8) {
          mbar_wait(empty_u + 8 * slot, ((s / 8) - 1) & 1);
          unsigned long long now;
          do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
          } while (now < t0 + (unsigned long long)(s - 1) * pace);
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(full_u + 8 * slot), "n"(kStage) : "memory");
        wptr += wstride;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     ::"r"(ring_u + slot * kStage), "l"(wptr), "n"(kStage), "r"(full_u + 8 * slot), "l"(pol)
                     : "memory");
      }
    }
    return;
  }
  constexpr int M = 1;
  const int2 pen = (lane >> 1) < p.Ec ? ld_int2(p.esc + ((size_t)blockIdx.x * 16 + warp) * (uint32_t)p.Ec * 2 + lane) : make_int2(-1, 0);
  uint32_t pxb[NT8 * 8];
#pragma unroll
  for (int t = 0; t < NT8 * 8; ++t) pxb[t] = 0;
  uint32_t leq, llt;
  asm("mov.u32 %0, %%lanemask_eq;" : "=r"(leq));
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(llt));
  mbar_wait(full_u + 128, 0);
  float acc[RPW][NT8][4];
#pragma unroll
  for (int r = 0; r < RPW; ++r)
#pragma unroll
    for (int q = 0; q < NT8; ++q)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[r][q][e] = 0.f;
  const uint32_t hdr_u = ring_u + (uint32_t)(warp * 8);
  const uint32_t fix_u = ring_u + (uint32_t)(kFbHdr + warp * kFbFixed);
  const uint32_t ov_u = ring_u + (uint32_t)(kFbHdr + kCW * kFbFixed);
#pragma unroll 4
  for (int base = 0; base < T; base += kDKX) {
#pragma unroll
    for (int d = 0; d < kDKX; ++d) {
      const int t = base + d;
      const int s = t / kSS, sub = t - s * kSS, slot = s % 8;
      uint4 xr[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(xr[r].x), "=r"(xr[r].y), "=r"(xr[r].z), "=r"(xr[r].w)
          : "r"(ring_u + 8 * kStage + ((8 * r + (lane >> 2)) * T + (t ^ ((lane >> 2) & 1))) * 64 + (lane & 3) * 16));
      if (sub == 0) mbar_wait(full_u + 8 * slot, (s / 8) & 1);
      uint4 a0[RPW], a1[RPW];
      {
        const uint32_t so = (uint32_t)(slot * kStage);
        uint2 hdr, pq;
        uint4 l0, l1;
        uint32_t rw;
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(hdr.x), "=r"(hdr.y) : "r"(hdr_u + so));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w)
                     : "r"(fix_u + so + lane * 16));
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w)
                     : "r"(fix_u + so + 512 + lane * 16));
        asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(pq.x), "=r"(pq.y) : "r"(fix_u + so + 1024 + lane * 8));
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(rw) : "r"(fix_u + so + 1280 + lane * 4));
        // word 3: rebuilt from the narrow words' spare bits, or the wide lane's overflow word
        uint32_t w3 = (pq.y >> 1) + (pq.x >> 2) + (rw << 1);
        uint32_t m, b;
        const uint32_t oa = ov_u + so + hdr.y + 4u * (uint32_t)__popc(hdr.x & llt);
        asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %3, 0;\n@q ld.shared.u32 %0, [%4];\n"
                     "selp.b32 %1, %5, %6, q;\nselp.b32 %2, %7, %8, q;\n}"
                     : "+r"(w3), "=r"(m), "=r"(b)
                     : "r"(hdr.x & leq), "r"(oa), "n"(0x87878787u), "n"(0x83838383u), "r"(p.luta), "r"(p.lutb));
        a0[0] = fb_dec8(l0.x, l0.y, pq.x, m, b);
        a1[0] = fb_dec8(l0.z, l0.w, pq.y, m, b);
        a0[1] = fb_dec8(l1.x, l1.y, rw, m, b);
        a1[1] = fb_dec8(l1.z, l1.w, w3, m, b);
      }
      // the next bulk copy (async proxy) overwrites this slot: order this warp's ld.shared (generic proxy) before it
      if (sub == kSS - 1 && s + 8 < nst) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_u + 8 * slot) : "memory");  // every lane
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int q = 0; q < NT8; ++q) {
          mma_bf16(acc[r][q], a0[r], xr[r].x, xr[r].y);
          mma_bf16(acc[r][q], a1[r], xr[r].z, xr[r].w);
        }
    }
    if (base == (T > 3 * kDKX ? 2 * kDKX : 0) && pen.x >= 0) {  // after step 3 kDKX - 1: x is in L2
#pragma unroll
      for (int t = 0; t < NT8 * 8; ++t)
        if (t < M) pxb[t] = ld_u16(p.x + (size_t)t * 8192 + (pen.x & 0xFFFF));
    }
  }
  const int g = lane >> 2;
  float cv = 0.f;
  if (pen.x >= 0) {
    const float wv = __uint_as_float((uint32_t)pen.y & 0xFFFF0000u);
    const float wq = __uint_as_float((uint32_t)pen.y << 16);
    const float xv = __uint_as_float(pxb[0] << 16);
    cv = fmaf(wv, xv, -(wq * xv));
  }
  const float c00 = __shfl_sync(0xffffffffu, cv, 2 * g);
  const float c01 = __shfl_sync(0xffffffffu, cv, 2 * g + 1);
  const float c10 = __shfl_sync(0xffffffffu, cv, 2 * g + 16);
  const float c11 = __shfl_sync(0xffffffffu, cv, 2 * g + 17);
  float v0 = ((g & 1) ? acc[0][0][1] : acc[0][0][0]) + c00;
  float v1 = ((g & 1) ? acc[0][0][3] : acc[0][0][2]) + c01;
  v0 += ((g & 1) ? acc[1][0][1] : acc[1][0][0]) + c10;
  v1 += ((g & 1) ? acc[1][0][3] : acc[1][0][2]) + c11;
  v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 9);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 9);
  v0 += __shfl_xor_sync(0xffffffffu, v0, 18);
  v1 += __shfl_xor_sync(0xffffffffu, v1, 18);
  if (lane == 0) {
    const __nv_bfloat162 y = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(p.out) + (size_t)blockIdx.x * 32 + 2 * warp) = y;
  }
}

template <int OVCAP>
static void launch_li_p1r8(const Params& p, int grid, int smem, cudaStream_t stream) {
  auto kern = li_p1r8_kernel<OVCAP>;
  static int configured = 0;
  if (configured < smem) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "fbls smem ", smem);
    configured = smem;
  }
  kern<<<grid, kThreads, smem, stream>>>(p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "fbls launch");
}
}  // namespace skb

// wsb: B-ls stages [T][N / 32][stage]; esc / Ec: G022's P1 corrections; base4 / nbase4: wide / narrow window bases
torch::Tensor li_p1r8_gemm(torch::Tensor wsb, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec, int64_t base4,
                        int64_t nbase4, int64_t ovcap) {
  using namespace skb;
  const int M = x.size(0);
  const int K = x.size(1);
  TORCH_CHECK(M == 1 && K == 8192 && N % 32 == 0 && Ec <= kCW, "fbls shape");
  auto out = torch::empty({M, N}, x.options());
  skb::Params p;
  p.ws = reinterpret_cast<const uint8_t*>(wsb.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.luta = (uint32_t)base4;
  p.lutb = (uint32_t)nbase4;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M;
  p.N = (int)N;
  p.K = K;
  p.BNb = 2;
  p.WN = 1;
  p.WK = 16;
  p.T = 16;
  const int kStage = kFbHdr + kCW * kFbFixed + (int)ovcap;
  const int smem = 256 + 8 * kStage + K * 2;
  TORCH_CHECK(wsb.numel() == (int64_t)16 * (N / 32) * kStage, "fbls stream size");
  const int grid = (int)(N / 32);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // overflow capacities in 128-byte steps; a larger need takes G022 (bf16-76's all-wide B-ls read slower than G022)
  if (ovcap == 896) launch_li_p1r8<896>(p, grid, smem, st);
  else if (ovcap == 1024) launch_li_p1r8<1024>(p, grid, smem, st);
  else if (ovcap == 1152) launch_li_p1r8<1152>(p, grid, smem, st);
  else TORCH_CHECK(false, "fbls: no variant for ovcap ", ovcap);
  return out;
}

// sm / ex / esc: skr's encode_rows_hl(w, 8) arrays and corrections; x [M, 4096] bf16, M 5-8; out [M, 1024]
torch::Tensor lu_u8_gemm(torch::Tensor sm, torch::Tensor ex, torch::Tensor esc, torch::Tensor x, int64_t N, int64_t Ec,
                         int64_t ebase) {
  using namespace skr;
  const int M = x.size(0), K = x.size(1);
  TORCH_CHECK(M >= 5 && M <= 8 && K == 4096 && N == 1024 && Ec >= 1 && Ec <= kWarps, "lane l lu shape");
  auto out = torch::empty({M, N}, x.options());
  skr::Params p;
  p.sm = reinterpret_cast<const uint2*>(sm.data_ptr());
  p.ex = reinterpret_cast<const uint32_t*>(ex.data_ptr());
  p.esc = reinterpret_cast<const int2*>(esc.data_ptr());
  p.Ec = (int)Ec;
  p.eb7 = make_uint2((uint32_t)ebase, (uint32_t)((uint64_t)ebase >> 32));  // packed hl12 table
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.out = out.data_ptr();
  p.M = M; p.N = (int)N; p.K = K; p.K32 = K / 32;
  const int smem = kWarps * M * 8 * 4 + (M == 8 ? kWarps * 8 * 576 : 0);  // as skr_gemm: M 8 stages x per warp
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (M == 8) lu_launch<8>(p, (int)(N / 8), smem, st);
  else lu_launch<0>(p, (int)(N / 8), smem, st);
  return out;
}
#endif
"""

_B37_D38_CUDA = "#define C54 1\n" + _C54_LINEAGE_CUDA + "#undef C54\n"

_B37_RANK_ADD_CUDA = "#define BASE 1\n" + _BASE_LINEAGE_CUDA + "#undef BASE\n"

_B37_C54AUX_CUDA = "#define C54 0\n" + _C54_LINEAGE_CUDA + "#undef C54\n"

_B37_B72_CUDA = r"""

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

namespace b72_router_tile {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void rr_wgmma_ss_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void rr_wgmma_ss_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}

struct Params {
  const void* packed_w;
  float* out;     // [M, N] fp32, zeroed in-kernel
  unsigned* cnt;  // 16 tile counters at q*32; one completed launch adds 8
  int M, N, K;
  int plane_rows;  // packed-W row offset of plane 1
  int xbox_bytes;  // bytes one x box writes (min(M, NTOK) rows x 128)
  int S, T;        // k splits, token tiles; (N / 64) * T * S = 128
  int nchs;        // 64-wide k chunks per split
  int w_first;     // W loads evict_first (no other CTA re-reads them: T == 1)
};

constexpr int kRW = 64;

template <int NTOK>
__device__ __forceinline__ void wgmma_ss(float* acc, uint64_t da, uint64_t db) {
  if constexpr (NTOK == 16) rr_wgmma_ss_n16(acc, da, db);
  if constexpr (NTOK == 32) rr_wgmma_ss_n32(acc, da, db);
  if constexpr (NTOK == 64) rr_wgmma_ss_n64(acc, da, db);
  if constexpr (NTOK == 128) rr_wgmma_ss_n128(acc, da, db);
  if constexpr (NTOK == 256) rr_wgmma_ss_n256(acc, da, db);
}

// C439: scalar 32-bit field construction; original separate MMA calls remain.
template <int NTOK, int PL, int ST, int BC>
__device__ __forceinline__ uint64_t c439_desc_sw128(uint32_t saddr) {
  if constexpr (NTOK == 64 && PL == 2 && ST == 4 && BC == 2) {
    uint64_t descriptor;
    asm("{ .reg .b32 lo, hi;\n"
        "and.b32 lo, %1, 0x3ffff;\n"
        "shr.u32 lo, lo, 4;\n"
        "or.b32 lo, lo, 0x10000;\n"
        "mov.b32 hi, 0x40000040;\n"
        "mov.b64 %0, {lo, hi};\n}"
        : "=l"(descriptor) : "r"(saddr));
    return descriptor;
  } else {
    return desc_sw128(saddr);
  }
}

// warps 0-3: consumer warpgroup; warp 4: TMA producer; warp 5: zero + grid arrival + wait.
template <int NTOK, int PL, int ST, int BC>
__global__ void __launch_bounds__(192, 1) rrbulk_tile_kernel(const __grid_constant__ CUtensorMap wmap,
                                                     const __grid_constant__ CUtensorMap xmap, const Params p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  constexpr int NACC = NTOK / 2;
  constexpr int kWBytes = BC * kRW * 128;
  constexpr int kWSlot = PL * kWBytes;
  constexpr int kXBox = NTOK * 128;
  constexpr int kStage = kWSlot + BC * kXBox;
  constexpr int PS = kRW + 4;
  uint8_t* smem = smem_raw;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);  // full[ST], empty[ST], zdone
  uint8_t* stages = smem + 1024;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bid = blockIdx.x;
  const int tile = bid % 4;
  const int tt = (bid / 4) % 4;
  const int ks = bid / 16;
  const int nch = p.K / 64;
  const int c0 = ks * p.nchs;
  const int nst = p.nchs / BC;
  const uint32_t zdone = smem_u32(bars + 2 * ST);
  if (threadIdx.x == 128) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
  }
  if (threadIdx.x == 0) {
    // The host requires K divisible by 1024, hence nst >= 1.
    const uint32_t full0 = smem_u32(bars);
    mbar_init(full0, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(full0, PL * kWBytes + BC * p.xbox_bytes);
    uint64_t pol_w, pol_x;
    if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    const uint64_t src0 = reinterpret_cast<uint64_t>(p.packed_w) +
        (size_t)(tile * nch + c0) * kRW * 128 * PL;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1], %2, [%3], %4;"
                 ::"r"(smem_u32(stages)), "l"(src0), "n"(kWSlot), "r"(full0), "l"(pol_w) : "memory");
#pragma unroll
    for (int i = 0; i < BC; ++i)
      tma_load_2d(smem_u32(stages + kWSlot + i * kXBox), &xmap, (c0 + i) * 64, tt * NTOK, full0, pol_x);
    for (int i = 0; i < ST; ++i) {
      if (i != 0) mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + ST + i), 4);
    }
    mbar_init(zdone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 5) {
    // Its own warp: a producer-thread release would wait for its in-flight TMA loads; contributors zero only their tile.
    unsigned* counter = p.cnt + (tile * p.T + tt) * 32;
    const int total4 = min(NTOK, p.M - tt * NTOK) * (kRW / 4);
    const int per = (total4 + 7) >> 3;
    const int beg = ks * per, end = min(total4, beg + per);
    float4* o4 = reinterpret_cast<float4*>(p.out + (size_t)(tt * NTOK) * p.N + tile * kRW);
    for (int i = beg + lane; i < end; i += 32)
      o4[(static_cast<unsigned>(i) / (kRW / 4)) * (p.N / 4) + static_cast<unsigned>(i) % (kRW / 4)] = make_float4(0.f, 0.f, 0.f, 0.f);
    __syncwarp();
    if (lane == 0) {
      unsigned old;
      asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(counter) : "memory");
      const unsigned target = (old & ~(static_cast<unsigned>(p.S) - 1u)) + p.S;
      unsigned seen;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(counter) : "memory");
      } while ((int)(seen - target) < 0);
      mbar_arrive(zdone);
    }
    return;
  }
  if (warp == 4) {
    if (lane == 0) {
      uint64_t pol_w, pol_x;
      if (p.w_first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_w));
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      for (int c = 1; c < nst; ++c) {
        const int slot = c % ST;
        if (c >= ST) mbar_wait(smem_u32(bars + ST + slot), ((c / ST) - 1) & 1);
        const uint32_t full = smem_u32(bars + slot);
        mbar_expect_tx(full, PL * kWBytes + BC * p.xbox_bytes);
        uint8_t* sb = stages + slot * kStage;
        // Static weights already have the same SW128 byte permutation as TMA.
        const uint64_t src = reinterpret_cast<uint64_t>(p.packed_w) +
            (size_t)(tile * nch + c0 + c * BC) * kRW * 128 * PL;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                     " [%0], [%1], %2, [%3], %4;"
                     ::"r"(smem_u32(sb)), "l"(src), "n"(kWSlot), "r"(full), "l"(pol_w) : "memory");
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(smem_u32(sb + kWSlot + i * kXBox), &xmap, (c0 + c * BC + i) * 64, tt * NTOK, full, pol_x);
      }
    }
    return;
  }
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  for (int c = 0; c < nst; ++c) {
    const int slot = c % ST;
    mbar_wait(smem_u32(bars + slot), (c / ST) & 1);
    const uint32_t sb = smem_u32(stages + slot * kStage);
    wgmma_fence();
#pragma unroll
    for (int i = 0; i < BC; ++i) {
      const uint32_t xa = sb + kWSlot + i * kXBox;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int pl = 0; pl < PL; ++pl)
          wgmma_ss<NTOK>(acc, c439_desc_sw128<NTOK, PL, ST, BC>(sb + pl * kWBytes + i * kRW * 128 + k * 32), c439_desc_sw128<NTOK, PL, ST, BC>(xa + k * 32));
    }
    wgmma_commit();
    wgmma_wait<1>();
    if (c > 0 && lane == 0) {
      if constexpr (NTOK == 64 && PL == 2 && ST == 4 && BC == 2) {
        mbar_arrive(smem_u32(bars + ST + (static_cast<unsigned>(c) - 1u) % ST));
      } else {
        mbar_arrive(smem_u32(bars + ST + (c - 1) % ST));
      }
    }
  }
  wgmma_wait<0>();
  // P[tok][row] in the (dead) ring, then 16-byte reds of 4 consecutive rows
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  float* P = reinterpret_cast<float*>(stages);
  const int r0 = (warp & 3) * 16 + (lane >> 2);
#pragma unroll
  for (int j = 0; j < NTOK / 8; ++j) {
    const int tok = 8 * j + 2 * (lane & 3);
    P[tok * PS + r0] = acc[4 * j + 0];
    P[(tok + 1) * PS + r0] = acc[4 * j + 1];
    P[tok * PS + r0 + 8] = acc[4 * j + 2];
    P[(tok + 1) * PS + r0 + 8] = acc[4 * j + 3];
  }
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  const int t0 = tt * NTOK;
  const int ntok = min(NTOK, p.M - t0);
  mbar_wait(zdone, 0);
  float* obase = p.out + (size_t)t0 * p.N + tile * kRW;
  for (int i = threadIdx.x; i < ntok * (kRW / 4); i += 128) {
    const int tk = i / (kRW / 4), r = (i - tk * (kRW / 4)) * 4;
    const float4 v = *reinterpret_cast<const float4*>(P + tk * PS + r);
    atomicAdd(reinterpret_cast<float4*>(obase + (size_t)tk * p.N + r), v);
  }
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode_rr() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_map_rr(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode_rr()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

static void launch_tile(const CUtensorMap& wmap, const CUtensorMap& xmap,
                          const Params& p, cudaStream_t stream) {
  auto kern = rrbulk_tile_kernel<64, 2, 4, 2>;
  constexpr int smem = 198656;
  static bool configured = false;
  if (!configured) {
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                "tile smem ", smem);
    int active = 0, device = 0;
    cudaDeviceProp prop;
    TORCH_CHECK(cudaGetDevice(&device) == cudaSuccess && cudaGetDeviceProperties(&prop, device) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kern, 192, smem) == cudaSuccess);
    TORCH_CHECK(active * prop.multiProcessorCount >= 128, "counter requires 128 co-resident CTAs");
    configured = true;
  }
  kern<<<128, 192, smem, stream>>>(wmap, xmap, p);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "tile launch");
}

}  // namespace b72_router_tile

torch::Tensor b72_router_tile_gemm(torch::Tensor wp, torch::Tensor x,
                                    torch::Tensor cnt) {
  using namespace b72_router_tile;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2 && x.is_contiguous(),
              "tile X");
  const int64_t M64 = x.size(0), K64 = x.size(1);
  TORCH_CHECK(M64 >= 193 && M64 <= 256 && K64 > 0 && K64 % 1024 == 0 && K64 <= 0x1ffffc00LL,
              "tile shape");
  TORCH_CHECK(wp.is_cuda() && wp.device() == x.device() && wp.scalar_type() == torch::kBFloat16
              && wp.is_contiguous() && wp.dim() == 1 && wp.numel() == 2 * 256 * K64, "tile W");
  TORCH_CHECK(cnt.is_cuda() && cnt.device() == x.device() && cnt.scalar_type() == torch::kInt32
              && cnt.is_contiguous() && cnt.dim() == 1 && cnt.numel() == 16 * 32, "tile counters");
  for (const auto& t : {wp, x, cnt})
    TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0
                && (t.storage_offset() * t.element_size()) % 16 == 0, "tile alignment");
  const int M = (int)M64, K = (int)K64, N = 256;
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  Params p;
  p.packed_w = wp.data_ptr(); p.out = out.data_ptr<float>();
  p.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr());
  p.M = M; p.N = N; p.K = K;
  const int64_t rows_per_plane = (int64_t)N * (K / 64);
  p.plane_rows = (int)rows_per_plane;
  p.xbox_bytes = 64 * 128; p.S = 8; p.T = 4; p.nchs = K / 64 / 8; p.w_first = 0;
  const CUtensorMap wmap = make_map_rr(wp.data_ptr(), rows_per_plane * 2, 64, 64 * 2 * 2);
  const CUtensorMap xmap = make_map_rr(x.data_ptr(), M, K, 64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_tile(wmap, xmap, p, stream);
  return out;
}
"""

# The compressed128 lineage, one text for five members: B37's compressed128 part (arm 0), P128 (1), Q128 (2) and the
# LM m 128 tails of qkv_gate (3) and unpooler (4). Plain lines go to all five; each '#if C128_ARM == k' block holds
# whole lines for the members it names. The B37 part defines C128_ARM at its own place in B37's translation unit, and
# each module passes -DC128_ARM=k. Resolving the arms for k gives member k's text byte for byte.
_C128_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>

#if C128_ARM == 0
namespace tail {
#elif C128_ARM == 1
namespace p128_packed_transient_impl {
#elif C128_ARM == 2
namespace q128_packed_transient_impl {
#elif C128_ARM == 3
namespace lm_qkv_gate {
#elif C128_ARM == 4
namespace lm_unpooler {
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t bf2_bits(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ uint32_t map_rank(uint32_t saddr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
}


__device__ __forceinline__ uint4 dec8h(uint32_t l0, uint32_t l1, uint32_t w, uint32_t luta, uint32_t lutb) {
#if C128_ARM == 0 || C128_ARM == 4
  const uint32_t h0 = __byte_perm(luta, lutb, w & 0x7777u) | (w & 0x80808080u);
  const uint32_t h1 = __byte_perm(luta, lutb, (w >> 16) & 0x7777u) | ((w << 4) & 0x80808080u);
#elif C128_ARM == 1 || C128_ARM == 2 || C128_ARM == 3

  uint32_t rotated, h0, h1;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(w));
  h0 = (w & 0x87878787u) * lutb + luta;  // bf16-324: the code plus the table base (lutb == 1: an IMAD)
  h1 = (rotated & 0x87878787u) * lutb + luta;
#endif
  uint4 a;
  a.x = __byte_perm(l0, h0, 0x5140);
  a.y = __byte_perm(l0, h0, 0x7362);
  a.z = __byte_perm(l1, h1, 0x5140);
  a.w = __byte_perm(l1, h1, 0x7362);
  return a;
}


__device__ __forceinline__ void wgmma_rs_n128(float* d, const uint4& a, uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(desc), "r"(1));
}


#if C128_ARM == 0 || C128_ARM == 4
constexpr int NTOK = 128, TR = 64, NACC = NTOK / 2, CW = TR * 96, kXBox = NTOK * 128;
#elif C128_ARM == 1 || C128_ARM == 2 || C128_ARM == 3
constexpr int NTOK = 128, TR = 64, NACC = NTOK / 2, NJ = NTOK / 8, CW = TR * 96, kXBox = NTOK * 128;
#endif

struct Params {
  void* out;  // [M, N] bf16
  int M, N, K;
  const uint8_t* wc;
  uint32_t luta, lutb;
  int xbox_bytes;     // min(M, NTOK) rows x 128
  int nchp;           // k chunks of the stream (K / 64 padded to a multiple of S BC)
#if C128_ARM == 1 || C128_ARM == 2 || C128_ARM == 3
  long long* tr;
#endif
};


__device__ __forceinline__ void ld_chunk(uint32_t a, uint4& l0, uint4& l1, uint4& wd) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l0.x), "=r"(l0.y), "=r"(l0.z), "=r"(l0.w) : "r"(a));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(l1.x), "=r"(l1.y), "=r"(l1.z), "=r"(l1.w) : "r"(a + 512));
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(wd.x), "=r"(wd.y), "=r"(wd.z), "=r"(wd.w) : "r"(a + 1024));
}


template <int P>
__device__ __forceinline__ void patch_pair(uint4& A0, uint4& A1, int2 e, int hc, int w4, int lane) {
  const uint32_t tag = ((uint32_t)w4 << 20) | ((uint32_t)hc << 6) | ((uint32_t)P << 5);
  unsigned em = __ballot_sync(0xffffffffu, ((uint32_t)e.x & 0x8030FFE0u) == tag);
  while (em) {
    const int i = __ffs(em) - 1;
    em &= em - 1;
    const int ax = __shfl_sync(0xffffffffu, e.x, i), ay = __shfl_sync(0xffffffffu, e.y, i);
    const int r = (ax >> 16) & 15, kk = ax & 15;
    if (lane == (r & 7) * 4 + ((kk & 7) >> 1)) {
      const int reg = (r >> 3) + 2 * (kk >> 3);
      const uint32_t selector = (kk & 1) ? 0x7610u : 0x3276u;
      if ((ax & 16) == 0) {
        if (reg == 0) A0.x = __byte_perm(A0.x, (uint32_t)ay, selector);
        if (reg == 1) A0.y = __byte_perm(A0.y, (uint32_t)ay, selector);
        if (reg == 2) A0.z = __byte_perm(A0.z, (uint32_t)ay, selector);
        if (reg == 3) A0.w = __byte_perm(A0.w, (uint32_t)ay, selector);
      } else {
        if (reg == 0) A1.x = __byte_perm(A1.x, (uint32_t)ay, selector);
        if (reg == 1) A1.y = __byte_perm(A1.y, (uint32_t)ay, selector);
        if (reg == 2) A1.z = __byte_perm(A1.z, (uint32_t)ay, selector);
        if (reg == 3) A1.w = __byte_perm(A1.w, (uint32_t)ay, selector);
      }
    }
  }
}

template <int P>
__device__ __forceinline__ void patch_pair_key(uint4& A0, uint4& A1, int2 e, uint32_t key, int lane) {
  unsigned em = __ballot_sync(0xffffffffu, key == ((uint32_t)P << 5));
  while (em) {
    const int i = __ffs(em) - 1;
    em &= em - 1;
    const int ax = __shfl_sync(0xffffffffu, e.x, i), ay = __shfl_sync(0xffffffffu, e.y, i);
    const int r = (ax >> 16) & 15, kk = ax & 15;
    if (lane == (r & 7) * 4 + ((kk & 7) >> 1)) {
      const int reg = (r >> 3) + 2 * (kk >> 3);
      const uint32_t selector = (kk & 1) ? 0x7610u : 0x3276u;
      if ((ax & 16) == 0) {
        if (reg == 0) A0.x = __byte_perm(A0.x, (uint32_t)ay, selector);
        if (reg == 1) A0.y = __byte_perm(A0.y, (uint32_t)ay, selector);
        if (reg == 2) A0.z = __byte_perm(A0.z, (uint32_t)ay, selector);
        if (reg == 3) A0.w = __byte_perm(A0.w, (uint32_t)ay, selector);
      } else {
        if (reg == 0) A1.x = __byte_perm(A1.x, (uint32_t)ay, selector);
        if (reg == 1) A1.y = __byte_perm(A1.y, (uint32_t)ay, selector);
        if (reg == 2) A1.z = __byte_perm(A1.z, (uint32_t)ay, selector);
        if (reg == 3) A1.w = __byte_perm(A1.w, (uint32_t)ay, selector);
      }
    }
  }
}

constexpr int kNWG5 = 4;
__device__ __forceinline__ void bf2_add(float* v, const uint4& w) {
  v[0] += __uint_as_float(w.x << 16);
  v[1] += __uint_as_float(w.x & 0xffff0000u);
  v[2] += __uint_as_float(w.y << 16);
  v[3] += __uint_as_float(w.y & 0xffff0000u);
  v[4] += __uint_as_float(w.z << 16);
  v[5] += __uint_as_float(w.z & 0xffff0000u);
  v[6] += __uint_as_float(w.w << 16);
  v[7] += __uint_as_float(w.w & 0xffff0000u);
}
__device__ __forceinline__ uint32_t bf2_add_rn(uint32_t a, uint32_t b) {
  uint32_t result;
  asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
  return result;
}

template <int S, int H, int Q>
__device__ __forceinline__ void wgt5_tail(float* acc, const Params& p, const CUtensorMap& ymap, uint32_t xr_u, uint8_t* wr, uint32_t recv_u,
                                          uint32_t recv_bar, int tile, int lane, int lt) {
  constexpr int PS = 64 + 4;


  const uint32_t red_u = xr_u + (uint32_t)(H * kXBox);
#pragma unroll
  for (int pp = 0; pp < 4; ++pp)
    if (pp != H) {
      constexpr int dummy = 0;
      (void)dummy;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int j = 4 * pp + 2 * i;
        asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(red_u + (uint32_t)(((pp * 2 + i) * 128 + lt) * 16)),
                     "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])), "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])),
                     "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])), "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7])) : "memory");
      }
    }
  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kNWG5 * 128) : "memory");
  float v[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    constexpr int jb = 4 * H;
    v[4 * i] = acc[4 * (jb + i)];
    v[4 * i + 1] = acc[4 * (jb + i) + 1];
    v[4 * i + 2] = acc[4 * (jb + i) + 2];
    v[4 * i + 3] = acc[4 * (jb + i) + 3];
  }
  uint4 packed_v[2];
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
  if constexpr (S == 2) {
#elif C128_ARM == 2 || C128_ARM == 3
  if constexpr (S == 3) {
#endif

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint4 part[4];
#pragma unroll
      for (int src = 0; src < 4; ++src) {
        if (src == H) {
          part[src] = make_uint4(bf2_bits(v[8 * i], v[8 * i + 1]),
                                 bf2_bits(v[8 * i + 2], v[8 * i + 3]),
                                 bf2_bits(v[8 * i + 4], v[8 * i + 5]),
                                 bf2_bits(v[8 * i + 6], v[8 * i + 7]));
        } else {
          asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(part[src].x), "=r"(part[src].y), "=r"(part[src].z), "=r"(part[src].w)
                       : "r"(xr_u + (uint32_t)(src * kXBox + ((H * 2 + i) * 128 + lt) * 16)));
        }
      }
      packed_v[i].x = bf2_add_rn(bf2_add_rn(part[0].x, part[1].x), bf2_add_rn(part[2].x, part[3].x));
      packed_v[i].y = bf2_add_rn(bf2_add_rn(part[0].y, part[1].y), bf2_add_rn(part[2].y, part[3].y));
      packed_v[i].z = bf2_add_rn(bf2_add_rn(part[0].z, part[1].z), bf2_add_rn(part[2].z, part[3].z));
      packed_v[i].w = bf2_add_rn(bf2_add_rn(part[0].w, part[1].w), bf2_add_rn(part[2].w, part[3].w));
    }
  } else {
#pragma unroll
  for (int src = 0; src < 3; ++src)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint4 w;
      asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                   : "r"(xr_u + (uint32_t)((src < H ? src : src + 1) * kXBox + ((H * 2 + i) * 128 + lt) * 16)));
      bf2_add(v + 8 * i, w);
    }
  }
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
  if constexpr (S == 2) {
#elif C128_ARM == 2 || C128_ARM == 3
  if constexpr (S == 3) {
#endif
    constexpr int owner = H >> 1;
    constexpr int pos = H & 1;
    if constexpr (owner != Q) {
#if C128_ARM == 2 || C128_ARM == 3
      constexpr int peer = Q < owner ? Q : Q - 1;
#endif
      const uint32_t rb = map_rank(recv_bar + 8 * pos, (uint32_t)owner);
#pragma unroll
      for (int i = 0; i < 2; ++i) {

#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        const uint32_t dst = map_rank(recv_u + (uint32_t)(((pos * 4 + i) * 128 + lt) * 16), (uint32_t)owner);
#elif C128_ARM == 2 || C128_ARM == 3
        const uint32_t dst = map_rank(recv_u + (uint32_t)((((pos * (S - 1) + peer) * 4 + i) * 128 + lt) * 16), (uint32_t)owner);
#endif
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     ::"r"(dst), "r"(packed_v[i].x), "r"(packed_v[i].y), "r"(packed_v[i].z), "r"(packed_v[i].w), "r"(rb) : "memory");
      }
      return;
    } else {
      uint32_t done;
      do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(recv_bar + 8 * pos) : "memory");
      } while (!done);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
#if C128_ARM == 2 || C128_ARM == 3


#endif
        uint4 w;
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                     : "r"(recv_u + (uint32_t)(((pos * 4 + i) * 128 + lt) * 16)));
#elif C128_ARM == 2 || C128_ARM == 3
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                     : "r"(recv_u + (uint32_t)((((pos * (S - 1)) * 4 + i) * 128 + lt) * 16)));
        packed_v[i].x = Q == 0 ? bf2_add_rn(packed_v[i].x, w.x) : bf2_add_rn(w.x, packed_v[i].x);
        packed_v[i].y = Q == 0 ? bf2_add_rn(packed_v[i].y, w.y) : bf2_add_rn(w.y, packed_v[i].y);
        packed_v[i].z = Q == 0 ? bf2_add_rn(packed_v[i].z, w.z) : bf2_add_rn(w.z, packed_v[i].z);
        packed_v[i].w = Q == 0 ? bf2_add_rn(packed_v[i].w, w.w) : bf2_add_rn(w.w, packed_v[i].w);
        asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                     : "r"(recv_u + (uint32_t)((((pos * (S - 1) + 1) * 4 + i) * 128 + lt) * 16)));
#endif
        packed_v[i].x = bf2_add_rn(packed_v[i].x, w.x);
        packed_v[i].y = bf2_add_rn(packed_v[i].y, w.y);
        packed_v[i].z = bf2_add_rn(packed_v[i].z, w.z);
        packed_v[i].w = bf2_add_rn(packed_v[i].w, w.w);
      }
    }
  }
  if constexpr (S == 1) {

    const uint32_t out_u = smem_u32(wr);
    const uint32_t part_u = out_u + H * 4096;
    const int w4 = lt >> 5;
    const int row = (lane & 7) + 8 * (lane >> 4);
    const int col = 16 * w4 + 8 * ((lane >> 3) & 1);
    const uint32_t qa = part_u + (uint32_t)((row * 128 + col * 2) ^ ((row & 7) * 16));
#pragma unroll
    for (int j = 0; j < 4; j += 2)
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   ::"r"(qa + (uint32_t)(8 * j * 128)), "r"(bf2_bits(v[4 * j], v[4 * j + 1])),
                   "r"(bf2_bits(v[4 * j + 2], v[4 * j + 3])), "r"(bf2_bits(v[4 * j + 4], v[4 * j + 5])),
                   "r"(bf2_bits(v[4 * j + 6], v[4 * j + 7])) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("barrier.cta.sync 3, 512;" ::: "memory");
    if constexpr (H == 0) {
      if (lt == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     ::"l"(&ymap), "r"(tile * TR), "r"(0), "r"(out_u) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      }
    }
  } else {


  constexpr int QS = 64 + 8;
  __nv_bfloat16* qt = reinterpret_cast<__nv_bfloat16*>(wr + H * (32 * PS * 4));
  const int w4 = lt >> 5;
  const uint32_t qa = smem_u32(qt) + (uint32_t)(((lane & 7) + 8 * (lane >> 4)) * QS +
                                            16 * w4 + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
  for (int j = 0; j < 4; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(qa + (uint32_t)(8 * j * QS * 2)), "r"(packed_v[j / 2].x),
                 "r"(packed_v[j / 2].y), "r"(packed_v[j / 2].z),
                 "r"(packed_v[j / 2].w)
                 : "memory");
  asm volatile("bar.sync %0, 128;" ::"n"(4 + H) : "memory");
  uint64_t out_addr = (uint64_t)p.out + 2 * ((uint64_t)(32 * H + (lt >> 3)) * p.N + tile * TR + (lt & 7) * 8);
  const uint64_t out_stride = (uint64_t)p.N * 32;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    const int idx = lt + 128 * u, tl = idx >> 3, g8 = idx & 7;
    const int tk = 32 * H + tl;
    if (tk < p.M) {
      const uint4 o = *reinterpret_cast<const uint4*>(qt + tl * QS + g8 * 8);
      *reinterpret_cast<uint4*>(out_addr) = o;
    }
    out_addr += out_stride;
  }
  }
}


#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 2
// bf16-166: an address term that is 0 at run time but depends on every load of the W slot being released, so the
// slot's empty-barrier arrive cannot issue before they land (dynamic smem size >> 31 is a zero ptxas cannot fold)
#elif C128_ARM == 3 || C128_ARM == 4
// bf16-166 / bf16-186: an address term that is 0 at run time but depends on every load of the W slot being
// released, so the slot's empty-barrier arrive cannot issue before they land. One register of each load instruction
// is enough (a load sets one scoreboard for all its registers); dynamic smem size >> 31 is a zero ptxas cannot fold
#endif
__device__ __forceinline__ uint32_t b166_fold(const uint4& l0, const uint4& l1, const uint4& wd, const int2& e) {
  uint32_t z;
  asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(z));
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 2
  return (l0.x ^ l0.y ^ l0.z ^ l0.w ^ l1.x ^ l1.y ^ l1.z ^ l1.w ^ wd.x ^ wd.y ^ wd.z ^ wd.w ^ (uint32_t)e.x
          ^ (uint32_t)e.y) & (z >> 31);
#elif C128_ARM == 3 || C128_ARM == 4
  return (l0.x ^ l1.x ^ wd.x ^ (uint32_t)e.x) & (z >> 31);
#endif
}

#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 2
template <int XST, int WST, int S, int ES>
__global__ void __launch_bounds__(kNWG5 * 128 + 128, 1) tail_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap ymap, const Params p) {
#elif C128_ARM == 3 || C128_ARM == 4
template <int XST, int WST, int S, int ES>
__global__ void __launch_bounds__(kNWG5 * 128 + 128, 1) lm_tail_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap ymap, const Params p) {
#endif
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  constexpr int BC = 1;
  constexpr int PW = 4 * kNWG5;
  constexpr int kW = BC * CW + ES * 8;
  constexpr int kWS = (kW + 127) / 128 * 128;
  constexpr int kXS = kXBox;
  static_assert(XST * kXS >= 96 * 1024 && WST * kWS >= 4 * 32 * 68 * 4, "wgt6 tail scratch");

  static_assert(XST % 4 == 0 && WST % 4 == 0, "wgt6: same owner per ring slot");
  uint8_t* smem = smem_raw;
  constexpr int kXE = XST, kWF = 2 * XST, kWE = kWF + WST, kRecv = kWE + WST;
  static_assert((kRecv + 2) * 8 <= 1024, "barrier area");
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* xr = smem + 1024;
  uint8_t* wr = xr + XST * kXS;
  const uint32_t xr_u = smem_u32(xr), wr_u = smem_u32(wr);
  const uint32_t recv_u = wr_u + (uint32_t)(WST * kWS);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x / S;
  int q = 0;
  if constexpr (S > 1) q = (int)cluster_rank();
  const int nch = p.nchp;
  const int c0 = q * nch / S;
  const int nck = (q + 1) * nch / S - c0;
  const int nst = nck / BC;
  const uint8_t* wsrc = p.wc + (size_t)blockIdx.x * kW;
  if (threadIdx.x == PW * 32) {
    mbar_init(smem_u32(bars + kWF), 1);
    mbar_init(smem_u32(bars + kWE), 128);
    mbar_init(smem_u32(bars), 1);
    mbar_init(smem_u32(bars + kXE), 128);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol_w, pol_x;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    if (nst > 0) {
      mbar_expect_tx(smem_u32(bars + kWF), kW);
      bulk_load(wr_u, wsrc, kW, smem_u32(bars + kWF), pol_w);
      mbar_expect_tx(smem_u32(bars), BC * p.xbox_bytes);
      tma_load_2d(xr_u, &xmap, c0 * 64, 0, smem_u32(bars), pol_x);
    }
    for (int i = 1; i < WST; ++i) {
      mbar_init(smem_u32(bars + kWF + i), 1);
      mbar_init(smem_u32(bars + kWE + i), 128);  // the stage's owner warpgroup
    }
    for (int i = 1; i < XST; ++i) {
      mbar_init(smem_u32(bars + i), 1);
      mbar_init(smem_u32(bars + kXE + i), 128);
    }
    if constexpr (S > 1) {
#if C128_ARM == 0 || C128_ARM == 4
      for (int i = 0; i < 2; ++i) {  // the two owned parts, one peer push of 128 threads x 16 floats each
#elif C128_ARM == 1
      for (int i = 0; i < 2; ++i) {  // two owned parts, one peer push of 128 threads x eight packed BF16 words each
#elif C128_ARM == 2 || C128_ARM == 3
      for (int i = 0; i < 2; ++i) {  // two owned parts; each of the two peers pushes 128 threads x 32 bytes
#endif
        mbar_init(smem_u32(bars + kRecv + i), 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bars + kRecv + i)),
                     "r"((S - 1) * 128 * 32) : "memory");
      }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 1; s < (nst < WST ? nst : WST); ++s) {
      mbar_expect_tx(smem_u32(bars + kWF + s), kW);
      bulk_load(wr_u + (uint32_t)(s * kWS), wsrc + (size_t)s * gridDim.x * kW, kW, smem_u32(bars + kWF + s), pol_w);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
      if (s < XST) {
#elif C128_ARM == 2 || C128_ARM == 3
      if (WST <= XST || s < XST) {
#endif
        mbar_expect_tx(smem_u32(bars + s), BC * p.xbox_bytes);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(xr_u + (uint32_t)(s * kXS + i * kXBox), &xmap, (c0 + s * BC + i) * 64, 0, smem_u32(bars + s), pol_x);
      }
    }
    for (int s = WST; s < (nst < XST ? nst : XST); ++s) {
      mbar_expect_tx(smem_u32(bars + s), BC * p.xbox_bytes);
#pragma unroll
      for (int i = 0; i < BC; ++i)
        tma_load_2d(xr_u + (uint32_t)(s * kXS + i * kXBox), &xmap, (c0 + s * BC + i) * 64, 0, smem_u32(bars + s), pol_x);
    }
  }
  __syncthreads();
  if constexpr (S > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
  if (warp >= PW) {
#if C128_ARM == 0 || C128_ARM == 4
    // launched at 96 registers (640 threads): the producer frees 128 x 64, the consumers take 512 x 16 (incs draw on decs).
#elif C128_ARM == 1 || C128_ARM == 2 || C128_ARM == 3


#endif
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
    if (lane == 0 && warp == PW) {
      uint64_t pol_w;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
      int slot = 0, phase = 1;
      for (int s = WST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + kWE + slot), phase ^ 1);
        mbar_expect_tx(smem_u32(bars + kWF + slot), kW);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        bulk_load(wr_u + (uint32_t)(slot * kWS), wsrc + (size_t)s * gridDim.x * kW, kW, smem_u32(bars + kWF + slot), pol_w);
#elif C128_ARM == 2 || C128_ARM == 3
        bulk_load(wr_u + (uint32_t)(slot * kWS), wsrc + (size_t)(uint32_t)s * gridDim.x * kW, kW, smem_u32(bars + kWF + slot), pol_w);
#endif
        if (++slot == WST) { slot = 0; phase ^= 1; }
      }
    } else if (lane == 0 && warp == PW + 1) {
      uint64_t pol_x;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
      int slot = 0, phase = 1;
      for (int s = XST; s < nst; ++s) {
        mbar_wait(smem_u32(bars + kXE + slot), phase ^ 1);
        mbar_expect_tx(smem_u32(bars + slot), BC * p.xbox_bytes);
#pragma unroll
        for (int i = 0; i < BC; ++i)
          tma_load_2d(xr_u + (uint32_t)(slot * kXS + i * kXBox), &xmap, (c0 + s * BC + i) * 64, 0, smem_u32(bars + slot), pol_x);
        if (++slot == XST) { slot = 0; phase ^= 1; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  const int h = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0);
  constexpr int hc = 0;
  const int lt = threadIdx.x & 127;
  const int w4 = warp & 3;
#if C128_ARM == 0 || C128_ARM == 4
  const uint32_t la = p.luta, lb = p.lutb;
#elif C128_ARM == 1 || C128_ARM == 2 || C128_ARM == 3
  // bf16-324: base = aligned_base + d, with 2^(2d) the BF16 scale the host passes; lb is 1 (the sign bit of the scale is 0)
  const uint32_t la = p.luta + (uint32_t)(((int)((p.lutb >> 7) & 0xffu) - 127) / 2) * 0x01010101u, lb = (p.lutb >> 31) + 1u;
#endif
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;
  const uint32_t woff = (uint32_t)(hc * CW + w4 * 1536 + lane * 16);

  uint4 A[4];
  uint4 l0, l1, wd;
  if constexpr (S == 1 && XST == 8 && WST == 8) {

    const uint32_t warp_tag = __shfl_sync(0xffffffffu, (uint32_t)w4 << 20, 0);

    const uint32_t packed0 = __shfl_sync(0xffffffffu, wr_u + (uint32_t)(h * kWS) + woff, lane);
    const uint32_t escape0 = __shfl_sync(0xffffffffu, wr_u + (uint32_t)(h * kWS + BC * CW + lane * 8), lane);
    const uint32_t bar0 = __shfl_sync(0xffffffffu, smem_u32(bars + h), 0);
    const uint32_t wf0 = bar0 + kWF * 8, we0 = bar0 + kWE * 8;
    const uint32_t xf0 = bar0, xe0 = bar0 + kXE * 8;
    const uint64_t raw_db0 = desc_sw128(xr_u + (uint32_t)(h * kXS + hc * kXBox));
    const uint64_t raw_db1 = desc_sw128(xr_u + (uint32_t)((h + 4) * kXS + hc * kXBox));
    const uint64_t db0 = (raw_db0 & 0xffffffff00000000ull) | __shfl_sync(0xffffffffu, (uint32_t)raw_db0, 0);
    const uint64_t db1 = (raw_db1 & 0xffffffff00000000ull) | __shfl_sync(0xffffffffu, (uint32_t)raw_db1, 0);
    uint32_t phase = 0;
    int k = h;
    for (; k + 4 < nst; k += 8) {
      {
        mbar_wait(wf0, phase);
        ld_chunk(packed0, l0, l1, wd);
        int2 e = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(escape0));
        __syncwarp();
        mbar_arrive(we0 + b166_fold(l0, l1, wd, e));

        const uint32_t key = ((uint32_t)e.x & 0x8030FFE0u) ^ warp_tag;
        A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
        A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
        patch_pair_key<0>(A[0], A[1], e, key, lane);
        mbar_wait(xf0, phase);
        wgmma_fence();
        wgmma_rs_n128(acc, A[0], db0);
        wgmma_rs_n128(acc, A[1], db0 | (uint64_t)2);
        wgmma_commit();

        A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
        A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
        patch_pair_key<1>(A[2], A[3], e, key, lane);
        wgmma_fence();
        wgmma_rs_n128(acc, A[2], db0 | (uint64_t)4);
        wgmma_rs_n128(acc, A[3], db0 | (uint64_t)6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncwarp();
        mbar_arrive(xe0);
      }
      {
        mbar_wait(wf0 + 4 * 8, phase);
        ld_chunk(packed0 + 4 * kWS, l0, l1, wd);
        int2 e = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(escape0 + 4 * kWS));
        __syncwarp();
        mbar_arrive(we0 + 4 * 8 + b166_fold(l0, l1, wd, e));

        const uint32_t key = ((uint32_t)e.x & 0x8030FFE0u) ^ warp_tag;
        A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
        A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
        patch_pair_key<0>(A[0], A[1], e, key, lane);
        mbar_wait(xf0 + 4 * 8, phase);
        wgmma_fence();
        wgmma_rs_n128(acc, A[0], db1);
        wgmma_rs_n128(acc, A[1], db1 | (uint64_t)2);
        wgmma_commit();

        A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
        A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
        patch_pair_key<1>(A[2], A[3], e, key, lane);
        wgmma_fence();
        wgmma_rs_n128(acc, A[2], db1 | (uint64_t)4);
        wgmma_rs_n128(acc, A[3], db1 | (uint64_t)6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncwarp();
        mbar_arrive(xe0 + 4 * 8);
      }
      phase ^= 1;
    }
    if (k < nst) {
      mbar_wait(wf0, phase);
      ld_chunk(packed0, l0, l1, wd);
      int2 e = make_int2(-1, 0);
      if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(escape0));
      __syncwarp();
      mbar_arrive(we0 + b166_fold(l0, l1, wd, e));

      const uint32_t key = ((uint32_t)e.x & 0x8030FFE0u) ^ warp_tag;
      A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
      A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
      patch_pair_key<0>(A[0], A[1], e, key, lane);
      mbar_wait(xf0, phase);
      wgmma_fence();
      wgmma_rs_n128(acc, A[0], db0);
      wgmma_rs_n128(acc, A[1], db0 | (uint64_t)2);
      wgmma_commit();

      A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
      A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
      patch_pair_key<1>(A[2], A[3], e, key, lane);
      wgmma_fence();
      wgmma_rs_n128(acc, A[2], db0 | (uint64_t)4);
      wgmma_rs_n128(acc, A[3], db0 | (uint64_t)6);
      wgmma_commit();
      wgmma_wait<0>();
      __syncwarp();
      mbar_arrive(xe0);
    }
  } else if constexpr (XST == 8 && WST == 8) {

#if C128_ARM == 2 || C128_ARM == 3
    const uint32_t warp_tag = __shfl_sync(0xffffffffu, (uint32_t)w4 << 20, 0);

#endif
    const uint32_t packed0 = __shfl_sync(0xffffffffu, wr_u + (uint32_t)(h * kWS) + woff, lane);
    const uint32_t escape0 = __shfl_sync(0xffffffffu, wr_u + (uint32_t)(h * kWS + BC * CW + lane * 8), lane);
    const uint32_t bar0 = __shfl_sync(0xffffffffu, smem_u32(bars + h), 0);
    const uint32_t wf0 = bar0 + kWF * 8, we0 = bar0 + kWE * 8;
    const uint32_t xf0 = bar0, xe0 = bar0 + kXE * 8;
    const uint64_t raw_db0 = desc_sw128(xr_u + (uint32_t)(h * kXS + hc * kXBox));
    const uint64_t raw_db1 = desc_sw128(xr_u + (uint32_t)((h + 4) * kXS + hc * kXBox));
    const uint64_t db0 = (raw_db0 & 0xffffffff00000000ull) | __shfl_sync(0xffffffffu, (uint32_t)raw_db0, 0);
    const uint64_t db1 = (raw_db1 & 0xffffffff00000000ull) | __shfl_sync(0xffffffffu, (uint32_t)raw_db1, 0);
    uint32_t phase = 0;
    int k = h;
    for (; k + 4 < nst; k += 8) {
      {
        mbar_wait(wf0, phase);
        ld_chunk(packed0, l0, l1, wd);
        int2 e = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(escape0));
        __syncwarp();
        mbar_arrive(we0 + b166_fold(l0, l1, wd, e));

#if C128_ARM == 2 || C128_ARM == 3
        const uint32_t key = ((uint32_t)e.x & 0x8030FFE0u) ^ warp_tag;
#endif
        A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
        A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        patch_pair<0>(A[0], A[1], e, hc, w4, lane);
#elif C128_ARM == 2 || C128_ARM == 3
        patch_pair_key<0>(A[0], A[1], e, key, lane);
#endif
        mbar_wait(xf0, phase);
        wgmma_fence();
        wgmma_rs_n128(acc, A[0], db0);
        wgmma_rs_n128(acc, A[1], db0 | (uint64_t)2);
        wgmma_commit();

        A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
        A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        patch_pair<1>(A[2], A[3], e, hc, w4, lane);
#elif C128_ARM == 2 || C128_ARM == 3
        patch_pair_key<1>(A[2], A[3], e, key, lane);
#endif
        wgmma_fence();
        wgmma_rs_n128(acc, A[2], db0 | (uint64_t)4);
        wgmma_rs_n128(acc, A[3], db0 | (uint64_t)6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncwarp();
        mbar_arrive(xe0);
      }
      {
        mbar_wait(wf0 + 4 * 8, phase);
        ld_chunk(packed0 + 4 * kWS, l0, l1, wd);
        int2 e = make_int2(-1, 0);
        if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(escape0 + 4 * kWS));
        __syncwarp();
        mbar_arrive(we0 + 4 * 8 + b166_fold(l0, l1, wd, e));

#if C128_ARM == 2 || C128_ARM == 3
        const uint32_t key = ((uint32_t)e.x & 0x8030FFE0u) ^ warp_tag;
#endif
        A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
        A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        patch_pair<0>(A[0], A[1], e, hc, w4, lane);
#elif C128_ARM == 2 || C128_ARM == 3
        patch_pair_key<0>(A[0], A[1], e, key, lane);
#endif
        mbar_wait(xf0 + 4 * 8, phase);
        wgmma_fence();
        wgmma_rs_n128(acc, A[0], db1);
        wgmma_rs_n128(acc, A[1], db1 | (uint64_t)2);
        wgmma_commit();

        A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
        A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
        patch_pair<1>(A[2], A[3], e, hc, w4, lane);
#elif C128_ARM == 2 || C128_ARM == 3
        patch_pair_key<1>(A[2], A[3], e, key, lane);
#endif
        wgmma_fence();
        wgmma_rs_n128(acc, A[2], db1 | (uint64_t)4);
        wgmma_rs_n128(acc, A[3], db1 | (uint64_t)6);
        wgmma_commit();
        wgmma_wait<0>();
        __syncwarp();
        mbar_arrive(xe0 + 4 * 8);
      }
      phase ^= 1;
    }
    if (k < nst) {
      mbar_wait(wf0, phase);
      ld_chunk(packed0, l0, l1, wd);
      int2 e = make_int2(-1, 0);
      if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(escape0));
      __syncwarp();
      mbar_arrive(we0 + b166_fold(l0, l1, wd, e));

#if C128_ARM == 2 || C128_ARM == 3
      const uint32_t key = ((uint32_t)e.x & 0x8030FFE0u) ^ warp_tag;
#endif
      A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
      A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
      patch_pair<0>(A[0], A[1], e, hc, w4, lane);
#elif C128_ARM == 2 || C128_ARM == 3
      patch_pair_key<0>(A[0], A[1], e, key, lane);
#endif
      mbar_wait(xf0, phase);
      wgmma_fence();
      wgmma_rs_n128(acc, A[0], db0);
      wgmma_rs_n128(acc, A[1], db0 | (uint64_t)2);
      wgmma_commit();

      A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
      A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
      patch_pair<1>(A[2], A[3], e, hc, w4, lane);
#elif C128_ARM == 2 || C128_ARM == 3
      patch_pair_key<1>(A[2], A[3], e, key, lane);
#endif
      wgmma_fence();
      wgmma_rs_n128(acc, A[2], db0 | (uint64_t)4);
      wgmma_rs_n128(acc, A[3], db0 | (uint64_t)6);
      wgmma_commit();
      wgmma_wait<0>();
      __syncwarp();
      mbar_arrive(xe0);
    }
  } else {
    for (int k = h; k < nst; k += 4) {
      const uint32_t ku = (uint32_t)k;
      const int wsl = ku % WST, xsl = ku % XST;
      mbar_wait(smem_u32(bars + kWF + wsl), (ku / WST) & 1);
      const uint32_t wb = wr_u + (uint32_t)(wsl * kWS);
      ld_chunk(wb + woff, l0, l1, wd);
      int2 e = make_int2(-1, 0);
      if (lane < ES) asm volatile("ld.shared.v2.s32 {%0, %1}, [%2];" : "=r"(e.x), "=r"(e.y) : "r"(wb + BC * CW + lane * 8));
      __syncwarp();
      mbar_arrive(smem_u32(bars + kWE + wsl) + b166_fold(l0, l1, wd, e));

      A[0] = dec8h(l0.x, l0.y, wd.x, la, lb);
      A[1] = dec8h(l0.z, l0.w, wd.y, la, lb);
      patch_pair<0>(A[0], A[1], e, hc, w4, lane);
      mbar_wait(smem_u32(bars + xsl), (ku / XST) & 1);
      const uint64_t db = desc_sw128(xr_u + (uint32_t)(xsl * kXS + hc * kXBox));
      wgmma_fence();
      wgmma_rs_n128(acc, A[0], db);
      wgmma_rs_n128(acc, A[1], db | (uint64_t)2);
      wgmma_commit();

      A[2] = dec8h(l1.x, l1.y, wd.z, la, lb);
      A[3] = dec8h(l1.z, l1.w, wd.w, la, lb);
      patch_pair<1>(A[2], A[3], e, hc, w4, lane);
      wgmma_fence();
      wgmma_rs_n128(acc, A[2], db | (uint64_t)4);
      wgmma_rs_n128(acc, A[3], db | (uint64_t)6);
      wgmma_commit();
      wgmma_wait<0>();
      __syncwarp();
      mbar_arrive(smem_u32(bars + kXE + xsl));
    }
  }
  asm volatile("barrier.cta.sync %0, 128;" ::"r"(8 + h) : "memory");  // join warpgroup h before wgt5_tail overwrites X slot h (bf16-298)
  if (h == 0) {
    if (S == 1 || q == 0) wgt5_tail<S, 0, 0>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
    else wgt5_tail<S, 0, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#elif C128_ARM == 2 || C128_ARM == 3
    else if (q == 1) wgt5_tail<S, 0, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
    else if constexpr (S > 2) wgt5_tail<S, 0, 2>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#endif
  } else if (h == 1) {
    if (S == 1 || q == 0) wgt5_tail<S, 1, 0>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
    else wgt5_tail<S, 1, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#elif C128_ARM == 2 || C128_ARM == 3
    else if (q == 1) wgt5_tail<S, 1, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
    else if constexpr (S > 2) wgt5_tail<S, 1, 2>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#endif
  } else if (h == 2) {
    if (S == 1 || q == 0) wgt5_tail<S, 2, 0>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
    else wgt5_tail<S, 2, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#elif C128_ARM == 2 || C128_ARM == 3
    else if (q == 1) wgt5_tail<S, 2, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
    else if constexpr (S > 2) wgt5_tail<S, 2, 2>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#endif
  } else {
    if (S == 1 || q == 0) wgt5_tail<S, 3, 0>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 4
    else wgt5_tail<S, 3, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#elif C128_ARM == 2 || C128_ARM == 3
    else if (q == 1) wgt5_tail<S, 3, 1>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
    else if constexpr (S > 2) wgt5_tail<S, 3, 2>(acc, p, ymap, xr_u, wr, recv_u, smem_u32(bars + kRecv), tile, lane, lt);
#endif
  }
}

template <int XST, int WST, int S, int ES>
static void launch6(const CUtensorMap& xmap, const CUtensorMap& ymap, const Params& p, int grid, cudaStream_t stream) {
#if C128_ARM == 0 || C128_ARM == 1 || C128_ARM == 2
  auto kern = tail_kernel<XST, WST, S, ES>;
#elif C128_ARM == 3 || C128_ARM == 4
  auto kern = lm_tail_kernel<XST, WST, S, ES>;
#endif
  constexpr int kW = CW + ES * 8;
  constexpr int kWS = (kW + 127) / 128 * 128;
  const int smem = 1024 + 1024 + XST * kXBox + WST * kWS + (S - 1) * 2 * 128 * 64;
  static bool configured = false;
  if (!configured) {
    cudaFuncAttributes attrs = {};
    TORCH_CHECK(cudaFuncGetAttributes(&attrs, kern) == cudaSuccess, "wgt6 attributes");
    TORCH_CHECK(attrs.numRegs == 96, "wgt6 requires a 96-register launch pool; got ", attrs.numRegs);
    TORCH_CHECK(smem <= 227 * 1024, "wgt6 smem ", smem);
    TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem ", smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(kNWG5 * 128 + 128);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = S;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  cfg.attrs = a;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, kern, xmap, ymap, p) == cudaSuccess, "wgt6 launch");
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* ptr = nullptr;
    TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &ptr, cudaEnableDefault, &q) == cudaSuccess && ptr);
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static CUtensorMap make_xmap(const void* ptr, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

#if C128_ARM == 0
}  // namespace tail
#elif C128_ARM == 1
}  // namespace p128_packed_transient_impl
#elif C128_ARM == 2
}  // namespace q128_packed_transient_impl
#elif C128_ARM == 3
}  // namespace lm_qkv_gate
#elif C128_ARM == 4
}  // namespace lm_unpooler
#endif

#if C128_ARM == 0
torch::Tensor wgt6_gemm(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S, int64_t es,
                        int64_t xst, int64_t wst) {
  using namespace tail;
#elif C128_ARM == 1
torch::Tensor wgt6_p128_packed_transient(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S, int64_t es,
                        int64_t xst, int64_t wst) {
  using namespace p128_packed_transient_impl;
#elif C128_ARM == 2
torch::Tensor wgt6_q128_packed_transient(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S, int64_t es,
                        int64_t xst, int64_t wst) {
  using namespace q128_packed_transient_impl;
#elif C128_ARM == 3
torch::Tensor lm_qkv_gate_gemm(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S, int64_t es,
                        int64_t xst, int64_t wst) {
  using namespace lm_qkv_gate;
#elif C128_ARM == 4
torch::Tensor lm_unpooler_gemm(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S, int64_t es,
                        int64_t xst, int64_t wst) {
  using namespace lm_unpooler;
#endif
  const int M = x.size(0);
  const int K = x.size(1);
  const int64_t blk = (int64_t)(N / TR) * S * (TR * 96 + es * 8);
  const int nchp = (int)(wc.numel() / blk) * (int)S;
  TORCH_CHECK(M >= 1 && M <= NTOK && K % 64 == 0 && N % TR == 0, "wgt6 shape");
  TORCH_CHECK(wc.numel() % blk == 0 && nchp >= K / 64 && nchp - K / 64 < S, "wgt6 stream size");
  TORCH_CHECK(x.is_contiguous() && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "wgt6 x");
  auto out = torch::empty({M, N}, x.options());
  Params p;
  p.out = out.data_ptr();
  p.M = M;
  p.N = N;
  p.K = K;
  p.wc = reinterpret_cast<const uint8_t*>(wc.data_ptr());
  p.luta = (uint32_t)luta;
  p.lutb = (uint32_t)lutb;
  const int xrows = M < NTOK ? M : NTOK;
  p.xbox_bytes = xrows * 128;
  p.nchp = nchp;
#if C128_ARM == 1 || C128_ARM == 2 || C128_ARM == 3
  p.tr = nullptr;
#endif
  const CUtensorMap xmap = make_xmap(x.data_ptr(), M, K, xrows);
  const CUtensorMap ymap = make_xmap(out.data_ptr(), M, N, 128);
  const int grid = N / TR * S;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#define W6(XS_, WS_, S_) if (S == S_ && es == 16 && xst == XS_ && wst == WS_) { launch6<XS_, WS_, S_, 16>(xmap, ymap, p, grid, st); return out; }
#if C128_ARM == 0
  W6(8, 8, 2) W6(8, 12, 2) W6(8, 8, 1) W6(8, 12, 1)
#undef W6
#elif C128_ARM == 1
  W6(8, 8, 2)
#undef W6
#elif C128_ARM == 2 || C128_ARM == 3
  W6(8, 8, 3)
#undef W6
#elif C128_ARM == 4
  W6(8, 8, 1)
#undef W6
#endif
  TORCH_CHECK(false, "no wgt6 variant: S ", S, " xst ", xst, " wst ", wst);
  return out;
}
"""

_B37_COMPRESSED128_CUDA = "#define C128_ARM 0\n" + _C128_CUDA + "#undef C128_ARM\n"

_B37_A167_CUDA = "#define READER 2\n" + _READER_LINEAGE_CUDA + "#undef READER\n"

_B37_A169_CUDA = "#define ROUTER 3\n" + _ROUTER_LINEAGE_CUDA + "#undef ROUTER\n"

_B37_D332R_CUDA = "#define ROUTER 1\n" + _ROUTER_LINEAGE_CUDA + "#undef ROUTER\n"

_B37_D362R_CUDA = "#define ROUTER 0\n" + _ROUTER_LINEAGE_CUDA + "#undef ROUTER\n"

_B37_LK_CUDA = "#define READER 1\n" + _READER_LINEAGE_CUDA + "#undef READER\n"

_B37_LQ_CUDA = "#define READER 3\n" + _READER_LINEAGE_CUDA + "#undef READER\n"

_B37_LO8_CUDA = "#define READER 4\n" + _READER_LINEAGE_CUDA + "#undef READER\n"

_B37_LP8_CUDA = "#define READER 5\n" + _READER_LINEAGE_CUDA + "#undef READER\n"


def _b37_cuda_fragments():
  """B37's parts, one namespace each: (key, final CUDA text)."""
  return (
    ('base', _B37_BASE_CUDA),
    ('folded', _B37_FOLDED_CUDA),
    ('reader', _B37_READER_CUDA),
    ('partial256', _B37_PARTIAL256_CUDA),
    ('d22', _B37_D22_CUDA),
    ('d38', _B37_D38_CUDA),
    ('rank_add', _B37_RANK_ADD_CUDA),
    ('c54aux', _B37_C54AUX_CUDA),
    ('b72', _B37_B72_CUDA),
    ('compressed128', _B37_COMPRESSED128_CUDA),
    ('a167', _B37_A167_CUDA),
    ('a169', _B37_A169_CUDA),
    ('d332r', _B37_D332R_CUDA),
    ('d362r', _B37_D362R_CUDA),
    ('lk', _B37_LK_CUDA),
    ('lq', _B37_LQ_CUDA),
    ('lo8', _B37_LO8_CUDA),
    ('lp8', _B37_LP8_CUDA),
  )

_B37_MODULE = None

_B37_NATIVE_VIEWS = None

_B37_CUDA_FLAGS = ("-O3", "--expt-relaxed-constexpr", "-lineinfo", "-Xptxas=-v")

class _B37NativeView:

  __slots__ = ("_owner", "_methods")

  def __init__(self, owner, methods):
    from types import MappingProxyType
    object.__setattr__(self, "_owner", owner)
    object.__setattr__(self, "_methods", MappingProxyType(dict(methods)))

  def __setattr__(self, name, value):
    raise AttributeError("native module views are immutable")

  def __delattr__(self, name):
    raise AttributeError("native module views are immutable")

  def __getattr__(self, name):
    try:
      return self._methods[name]
    except KeyError:
      raise AttributeError(name) from None

  def __dir__(self):
    return sorted(set(type(self).__dict__) | set(self._methods))

  @property
  def __file__(self):
    return self._owner.__file__

  def __copy__(self):
    return self

  def __deepcopy__(self, memo):
    memo[id(self)] = self
    return self

def _b37_sources():
  import re
  headers = "".join("#include " + header + "\n" for header in _B37_HEADERS)
  preamble = headers + "\n"
  for macro in _B37_LOCAL_MACROS:
    preamble += "#ifdef " + macro + "\n#error B37 requires an undefined " + macro + "\n#endif\n"
  pieces = [preamble]
  for key, cuda in _b37_cuda_fragments():
    body = re.sub(r"^[ \t]*#include[ \t]+[<\"][^>\"\n]+[>\"][ \t]*(?:\r?\n|$)", "\n", cuda, flags=re.M)
    pieces.append("\nnamespace b37_" + key + " {\n" + body + "\n}\n")
    for macro in _B37_LOCAL_MACROS:
      pieces.append("#undef " + macro + "\n")
    for macro in _B37_LOCAL_MACROS:
      pieces.append("#ifdef " + macro + "\n#error B37 macro boundary: " + macro + "\n#endif\n")
  declarations, definitions = [], []
  for key, old_name, bridge, result, parameters, arguments in _B37_BINDINGS:
    signature = result + " " + bridge + "(" + parameters + ")"
    declarations.append(signature + ";\n")
    definitions.append(signature + " { return b37_" + key + "::" + old_name + "(" + arguments + "); }\n")
  pieces.append("\n" + "".join(definitions))
  return "#include <torch/extension.h>\n\n" + "".join(declarations), "".join(pieces)

def _b37_native_views():
  global _B37_MODULE, _B37_NATIVE_VIEWS
  if _B37_NATIVE_VIEWS is None:
    import hashlib
    import json
    from types import MappingProxyType
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    cpp, cuda = _b37_sources()
    bridges = [row[2] for row in _B37_BINDINGS]
    recipe = dict(cpp=cpp, cuda=cuda, bindings=_B37_BINDINGS,
           functions=bridges, cuda_flags=_B37_CUDA_FLAGS,
           cflags=(), ldflags=(), arch=os.environ["TORCH_CUDA_ARCH_LIST"],
           with_cuda=True)
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    owner = load_inline(
      name="muse_bf16_proj_b37_single_" + key,
      cpp_sources=cpp, cuda_sources=cuda, functions=bridges,
      extra_cuda_cflags=list(_B37_CUDA_FLAGS), with_cuda=True, verbose=False)
    views = {}
    for key, _ in _b37_cuda_fragments():
      methods = {old: getattr(owner, bridge)
           for part, old, bridge, _, _, _ in _B37_BINDINGS if part == key}
      views[key] = _B37NativeView(owner, methods)
    _B37_MODULE = owner
    _B37_NATIVE_VIEWS = MappingProxyType(views)
  return _B37_NATIVE_VIEWS

def _c54_thin_row1_weight_eligible(w):
  return (w.is_cuda and w.dtype == torch.float32 and w.dim() == 2
      and w.is_contiguous() and w.storage_offset() % 4 == 0
      and w.data_ptr() % 16 == 0
      and 0 < w.shape[0] <= 2147483647 and w.shape[0] % 2 == 0
      and 0 < w.shape[1] <= 2147483647 and w.shape[1] % 128 == 0)

_c54_prepare_before_aux = prepare

_c54_kernel_before_aux = kernel_fn

def prepare(weights):
  state = _c54_prepare_before_aux(weights)
  state["thin_row1_enabled"] = _c54_thin_row1_weight_eligible(state["w"]["router"])
  additions = state["d38_components"]
  state["c54_aux"] = None
  if state["thin_row1_enabled"] or additions["skr"] is not None or additions["skb"] is not None:
    owner = _c54_aux_ext()
    names = ("skr_gemm", "skr_decode_rows", "skb_gemm", "skb_decode")
    aux = _B37NativeView(owner, {name: getattr(owner, name) for name in names})
    state["c54_aux"] = aux
    if additions["skr"] is not None:
      e = state["skr"]["unpooler"]
      w = state["w"]["unpooler"][:1024]
      decoded = aux.skr_decode_rows(e["sm"], e["ex"], 1024, w.shape[1], e["lutp"], 8)
      if not torch.equal(decoded.to(torch.int32) & 65535, hl_expected(w, e["lut"])):
        additions["skr"] = None
    if additions["skb"] is not None:
      e, ws = state["skb"][("pooler", 2, 1)]
      w = state["w"]["pooler"]
      decoded = aux.skb_decode(ws, w.shape[0], w.shape[1], 2, 1, e["luta"], e["lutb"])
      if not torch.equal(decoded.to(torch.int32) & 65535, hl_expected(w, e["lut"])):
        additions["skb"] = None
    additions["ext"] = aux
  torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  w = state["w"][layer]
  thin = THIN_CFG.get(layer)
  if layer != "router" and (
    x.ndim != 2 or x.shape[0] < 1 or n <= 0 or n > w.shape[0]
    or x.shape[1] != w.shape[1]
    or not x.is_contiguous() or x.storage_offset() % 8 != 0
    or (thin is not None and x.shape[0] <= thin[0] and n % thin[1] != 0)
  ):
    return F.linear(x, w[:n])
  return _c54_kernel_before_aux(data, state)

_compressed128_prepare_base = prepare

def prepare(weights):
  state = _compressed128_prepare_base(weights)
  state["compressed128"] = {}
  for name, split in {'pooler': 2, 'unpooler': 1}.items():
    weight = state["w"][name]
    n, k = weight.shape
    if n > 0 and n % 64 == 0 and k > 0 and k % 64 == 0:
      packed = wgc_stream(weight, 64, split, 1, 16)
      if (packed is not None
          and wgc_check(packed, packed.get("wp", weight), 64, split, 1, 16, state["wgc_ext"])):
        packed.pop("wp", None)
        state["compressed128"][name] = (packed, split)
  state["compressed128_ext"] = _compressed128_ext() if state["compressed128"] else None
  return state

_B72_OWNER = None

_B72_VIEW = None

_b72_prepare_parent = prepare

_b72_kernel_parent = kernel_fn

def prepare(weights):
  state = _b72_prepare_parent(weights)
  state["b72_tile"] = None
  w = state["w"]["router"]
  packed = state["router_bulk"].get(2)
  if (w.is_cuda and w.dtype == torch.float32 and w.ndim == 2 and w.shape[0] == 256
      and 0 < w.shape[1] <= 0x1ffffc00 and w.shape[1] % 1024 == 0 and packed is not None):
    ext = _b72_ext()
    state["b72_tile"] = {"ext": ext,
      "counters": torch.zeros(16 * 32, dtype=torch.int32, device=w.device)}
    torch.cuda.synchronize(w.device)
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  entry = state.get("b72_tile")
  if config["layer"] == "router" and entry is not None and isinstance(x, torch.Tensor) and x.ndim == 2:
    m, k = x.shape
    w = state["w"]["router"]
    packed, counters, ext = state["router_bulk"].get(2), entry["counters"], entry["ext"]
    if (193 <= m <= 256 and config["n"] == 256 and tuple(w.shape) == (256, k)
        and 0 < k <= 0x1ffffc00 and k % 1024 == 0
        and x.is_cuda and x.dtype == torch.bfloat16 and x.device == w.device
        and x.is_contiguous() and x.data_ptr() % 16 == 0 and (x.storage_offset() * x.element_size()) % 16 == 0
        and isinstance(packed, torch.Tensor) and packed.is_cuda and packed.device == x.device
        and packed.dtype == torch.bfloat16 and packed.is_contiguous() and packed.ndim == 1
        and packed.numel() == 2 * 256 * k and packed.data_ptr() % 16 == 0
        and (packed.storage_offset() * packed.element_size()) % 16 == 0
        and isinstance(counters, torch.Tensor) and counters.is_cuda and counters.device == x.device
        and counters.dtype == torch.int32 and counters.is_contiguous() and tuple(counters.shape) == (16 * 32,)
        and counters.data_ptr() % 16 == 0 and (counters.storage_offset() * counters.element_size()) % 16 == 0
        and isinstance(ext, _B37NativeView) and _B72_OWNER is not None and ext._owner is _B72_OWNER
        and ext._methods.get("router_tile_gemm") is _B72_OWNER.b72_router_tile_gemm):
      return ext.router_tile_gemm(packed, x, counters)
  return _b72_kernel_parent(data, state)

_prepare_d163_before_d173_router_tma_sum = prepare

def prepare(weights):
  state = _prepare_d163_before_d173_router_tma_sum(weights)
  state["d173_router_tma_sum"] = None
  if state["router_folded"] is not None:
    n, k = state["w"]["router"].shape
    packed = (state["router_folded"].view(n // 32, k // 64, 2, 4, 8, 64)
         .permute(0, 1, 3, 2, 4, 5).contiguous().view(-1))
    state["d173_router_tma_sum"] = {"packed": packed}
    torch.cuda.synchronize(packed.device)
  return state

def _c54_aux_ext():
  return _b37_native_views()["c54aux"]

def _b72_ext():
  global _B72_OWNER, _B72_VIEW
  if _B72_VIEW is None:
    _B72_OWNER = _b37_native_views()["b72"]
    _B72_VIEW = _B37NativeView(_B72_OWNER, {"router_tile_gemm": _B72_OWNER.b72_router_tile_gemm})
  return _B72_VIEW

def _compressed128_ext():
  return _b37_native_views()["compressed128"]

_prepare_d194_before_d207 = prepare

def prepare(weights):
  state = _prepare_d194_before_d207(weights)
  state["d207_router_stage_major_w"] = None
  original = state.get("d173_router_tma_sum")
  if original is not None:
    n, k = state["w"]["router"].shape
    splits = 128 // (n // 32)
    nst = k // (128 * splits)
    stream = (original["packed"].view(n // 32, splits, nst, 2, 64, 64)
         .permute(2, 0, 1, 3, 4, 5).contiguous().view(-1))
    stream = pack_qkv_raw128(stream)
    state["d207_router_stage_major_w"] = {"packed": stream}
    torch.cuda.synchronize(stream.device)
  return state

_prepare_d194_before_d209 = prepare

def prepare(weights):
  state = _prepare_d194_before_d209(weights)
  state["d209_router_mid_stage_major_w"] = None
  original = state.get("router_folded")
  if original is not None:
    n, k = state["w"]["router"].shape
    splits = 128 // (n // 32)
    nst = k // (128 * splits)
    stream = (original.view(n // 32, splits, nst, 2, 64, 64)
         .permute(2, 0, 1, 3, 4, 5).contiguous().view(-1))
    stream = pack_qkv_raw128(stream)
    state["d209_router_mid_stage_major_w"] = {"packed": stream}
    state["b259_cnt"] = torch.zeros(64, dtype=torch.int32, device=stream.device)
    torch.cuda.synchronize(stream.device)
  return state

_B176_CPP = r"""#include <torch/extension.h>
#include <vector>
#include <pybind11/stl.h>
std::vector<int64_t> streamk_configure(int64_t device);
torch::Tensor streamk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor counter, const std::vector<int64_t>& tasks, int64_t N);
"""

_B176_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace b176_streamk {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                            uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar), "l"(pol)
      : "memory");
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

__device__ __forceinline__ uint32_t bf2_bits(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void wg5_wgmma_ss_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(1));
}

__device__ __forceinline__ void wg5_wgmma_ss_n256(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(da), "l"(db), "r"(1));
}


struct Params {
  __nv_bfloat16* out;
  unsigned* counter;
  int M, N, K, chunks;
  int xbox_bytes;
  uint32_t tasks[132];
};

__device__ __forceinline__ void issue_stage(uint32_t stage, uint32_t full,
    const CUtensorMap* wmap, const CUtensorMap* xmap, int wrow, int xcol,
    int xbox_bytes, uint64_t pol_w, uint64_t pol_x) {
  mbar_expect_tx(full, 8192 + xbox_bytes);
  tma_load_2d(stage, wmap, 0, wrow, full, pol_w);
  tma_load_2d(stage + 8192, xmap, xcol, 0, full, pol_x);
}

__device__ __forceinline__ void publish_segment(
    const float* acc, uint8_t* dead_stage, const CUtensorMap& omap, int tile) {

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t qb = smem_u32(dead_stage);
  const uint32_t token = (lane & 7) + 8 * (lane >> 4);
  const uint32_t group = 2 * (warp & 3) + ((lane >> 3) & 1);
  const uint32_t qa = qb + token * 128 + 16 * (group ^ (token & 7));
#pragma unroll
  for (int j = 0; j < 32; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(qa + (uint32_t)(8 * j * 128)),
                    "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                    "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                    "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7])) : "memory");

  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  if (threadIdx.x == 0) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(&omap), "r"(tile * 64), "r"(0), "r"(qb) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");

    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

__device__ __forceinline__ void publish_terminal_segment(
    const float* acc, uint8_t* retired_stage, const CUtensorMap& omap, int tile) {

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t qb = smem_u32(retired_stage);
  const uint32_t token = (lane & 7) + 8 * (lane >> 4);
  const uint32_t group = 2 * (warp & 3) + ((lane >> 3) & 1);
  const uint32_t qa = qb + token * 128 + 16 * (group ^ (token & 7));
#pragma unroll
  for (int j = 0; j < 16; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(qa + (uint32_t)(8 * j * 128)),
                    "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                    "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                    "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7])) : "memory");

  wgmma_wait<0>();
#pragma unroll
  for (int j = 16; j < 32; j += 2)
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(qa + (uint32_t)(8 * j * 128)),
                    "r"(bf2_bits(acc[4 * j], acc[4 * j + 1])),
                    "r"(bf2_bits(acc[4 * j + 2], acc[4 * j + 3])),
                    "r"(bf2_bits(acc[4 * j + 4], acc[4 * j + 5])),
                    "r"(bf2_bits(acc[4 * j + 6], acc[4 * j + 7])) : "memory");

  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
  if (threadIdx.x == 0) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(&omap), "r"(tile * 64), "r"(0), "r"(qb) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");

    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}

__global__ void __launch_bounds__(160, 1) streamk132_kernel(
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
    const __grid_constant__ CUtensorMap omap) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem);
  uint8_t* stages = smem + 1024;
  constexpr int ST = 5, STAGE = 40960;

  const uint32_t task = p.tasks[blockIdx.x];
  const int length = (task >> 20) & 127u;  // admitted domain: 5..83
  int consumer_tile = (task >> 14) & 63u;
  int consumer_k = static_cast<int>(task & 0x3fffu) - consumer_tile * p.chunks;
  int producer_wrow = (task & 0x3fffu) << 6;
  int producer_xcol = consumer_k * 64;

  const uint32_t zdone = smem_u32(bars + ST);
  uint64_t pol_w = 0, pol_x = 0;
  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&wmap)) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&xmap)) : "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
    mbar_init(smem_u32(bars), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    issue_stage(smem_u32(stages), smem_u32(bars), &wmap, &xmap,
                producer_wrow, producer_xcol, p.xbox_bytes, pol_w, pol_x);
    producer_wrow += 64;
    producer_xcol += 64;
    if (producer_xcol == p.K) producer_xcol = 0;
#pragma unroll
    for (int slot = 1; slot < ST; ++slot) mbar_init(smem_u32(bars + slot), 1);
    mbar_init(zdone, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();


  if (__shfl_sync(0xffffffffu, threadIdx.x >> 5, 0) == 4) {
    const int lane = threadIdx.x - 128;
    const int64_t zero_vectors = (int64_t)p.M * p.N / 8;
    for (int64_t base = (int64_t)blockIdx.x * 128; base < zero_vectors; base += 132 * 128) {
#pragma unroll
      for (int quarter = 0; quarter < 4; ++quarter) {
        const int64_t i = base + lane + 32 * quarter;
        if (i < zero_vectors)
          reinterpret_cast<uint4*>(p.out)[i] = make_uint4(0, 0, 0, 0);
      }
    }

    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      unsigned old;
      const unsigned credit = blockIdx.x < 124 ? 2u : 1u;
      asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;"
                   : "=r"(old) : "l"(p.counter), "r"(credit) : "memory");
      const unsigned target = (old & ~255u) + 256u;
      unsigned seen;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                     : "=r"(seen) : "l"(p.counter) : "memory");
      } while ((int32_t)(seen - target) < 0);
      mbar_arrive(zdone);
    }
    return;
  }

  if (threadIdx.x == 0) {
#pragma unroll
    for (int slot = 1; slot < ST; ++slot) {
      issue_stage(smem_u32(stages + slot * STAGE), smem_u32(bars + slot),
                  &wmap, &xmap, producer_wrow, producer_xcol, p.xbox_bytes, pol_w, pol_x);
      producer_wrow += 64;
      producer_xcol += 64;
      if (producer_xcol == p.K) producer_xcol = 0;
    }
  }

  int slot = 0;
  unsigned phase = 0;
  bool first_segment = true;
  int c = 0;
  while (c < length) {
    float acc[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) acc[i] = 0.f;
    int segment_end = c + (p.chunks - consumer_k);
    if (segment_end > length) segment_end = length;
    const bool terminal_segment = segment_end == length;
    const int normal_end = segment_end - int(terminal_segment);
    for (; c < normal_end; ++c) {
      mbar_wait(smem_u32(bars + slot), phase);
      const uint32_t sb = smem_u32(stages + slot * STAGE);
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wg5_wgmma_ss_n256(acc, desc_sw128(sb + k * 32), desc_sw128(sb + 8192 + k * 32));
      wgmma_commit();
      wgmma_wait<1>();


      if (c > 0 && c + 4 < length) {
        asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
        if (threadIdx.x == 0) {
          const int retired_slot = slot == 0 ? 4 : slot - 1;
          issue_stage(smem_u32(stages + retired_slot * STAGE), smem_u32(bars + retired_slot),
                      &wmap, &xmap, producer_wrow, producer_xcol, p.xbox_bytes, pol_w, pol_x);
          producer_wrow += 64;
          producer_xcol += 64;
          if (producer_xcol == p.K) producer_xcol = 0;
        }
      }
      ++consumer_k;

      if (++slot == ST) { slot = 0; phase ^= 1u; }
    }
    if (terminal_segment) {

      mbar_wait(smem_u32(bars + slot), phase);
      const uint32_t sb = smem_u32(stages + slot * STAGE);
      wgmma_fence();
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wg5_wgmma_ss_n128(acc, desc_sw128(sb + k * 32),
                         desc_sw128(sb + 8192 + k * 32));
      wgmma_commit();
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wg5_wgmma_ss_n128(acc + 64, desc_sw128(sb + k * 32),
                         desc_sw128(sb + 8192 + 16384 + k * 32));
      wgmma_commit();
      wgmma_wait<1>();
      if (first_segment && threadIdx.x == 0) mbar_wait(zdone, 0);
      asm volatile("barrier.cta.sync 1, 128;" ::: "memory");

      const int previous_slot = slot == 0 ? 4 : slot - 1;
      publish_terminal_segment(acc, stages + previous_slot * STAGE, omap, consumer_tile);
      return;
    }

    wgmma_wait<0>();
    if (first_segment && threadIdx.x == 0) mbar_wait(zdone, 0);
    asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
    const int dead_slot = (slot + 4) % ST;
    publish_segment(acc, stages + dead_slot * STAGE, omap, consumer_tile);
    first_segment = false;
    if (c < length) {
      ++consumer_tile;
      consumer_k = 0;
    }
  }
}


static std::mutex configuration_mutex;
static std::map<int, std::vector<int64_t>> configurations;
constexpr int kDynamicBytes = 215040;

static void cuda_ok(cudaError_t result, const char* operation) {
  TORCH_CHECK(result == cudaSuccess, operation, ": ", cudaGetErrorString(result));
}

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    cudaDriverEntryPointQueryResult status;
    void* pointer = nullptr;
    cuda_ok(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &pointer, cudaEnableDefault, &status), "tensor map entry point");
    TORCH_CHECK(status == cudaDriverEntryPointSuccess && pointer, "tensor map entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(pointer);
  }();
  return fn;
}

static CUtensorMap make_map(const void* pointer, int64_t rows, int64_t cols, int box_rows) {
  CUtensorMap map;
  const cuuint64_t dimensions[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  const cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  const cuuint32_t element_strides[2] = {1, 1};
  const CUresult result = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2,
      const_cast<void*>(pointer), dimensions, strides, box, element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(result == CUDA_SUCCESS, "B176 tensor map encoding: ", (int)result);
  return map;
}

static bool weight_domain(int64_t N, int64_t K) {
  return N > 0 && K > 0 && N % 64 == 0 && K % 64 == 0 &&
         N / 64 >= 32 && N / 64 <= 42 && K / 64 <= 256 &&
         (N / 64) * (K / 64) >= 660;
}

}  // namespace b176_streamk

std::vector<int64_t> streamk_configure(int64_t device) {
  using namespace b176_streamk;
  TORCH_CHECK(device >= 0 && device <= 127, "B176 device index");
  c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(device));
  std::lock_guard<std::mutex> lock(configuration_mutex);
  auto cached = configurations.find((int)device);
  if (cached != configurations.end()) return cached->second;
  cudaStreamCaptureStatus capture;
  cuda_ok(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &capture), "B176 capture query");
  TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "B176 configuration must precede capture");
  int cooperative = 0, sms = 0, max_shared = 0;
  cuda_ok(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, (int)device), "B176 cooperative support");
  cuda_ok(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, (int)device), "B176 SM count");
  cuda_ok(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, (int)device), "B176 shared capacity");
  cudaFuncAttributes attrs = {};
  cuda_ok(cudaFuncGetAttributes(&attrs, streamk132_kernel), "B176 function attributes");
  int blocks = 0;
  if (cooperative && sms > 0 && attrs.maxThreadsPerBlock >= 160 &&
      (int64_t)max_shared >= (int64_t)kDynamicBytes + attrs.sharedSizeBytes) {
    cuda_ok(cudaFuncSetAttribute(streamk132_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynamicBytes), "B176 dynamic shared configuration");
    cuda_ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, streamk132_kernel, 160, kDynamicBytes), "B176 own-function occupancy");
  }
  const int64_t capacity = (int64_t)blocks * sms;
  if (cooperative && capacity >= 132) (void)get_encode();
  std::vector<int64_t> result = {cooperative != 0 && capacity >= 132, device,
      cooperative, sms, blocks, capacity, attrs.numRegs, (int64_t)attrs.localSizeBytes,
      (int64_t)attrs.sharedSizeBytes, kDynamicBytes};
  configurations.emplace((int)device, result);
  return result;
}

torch::Tensor streamk_gemm(torch::Tensor wp, torch::Tensor x, torch::Tensor counter, const std::vector<int64_t>& tasks, int64_t N) {
  using namespace b176_streamk;
  TORCH_CHECK(x.is_cuda() && wp.is_cuda() && counter.is_cuda(), "B176 CUDA tensors required");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && wp.scalar_type() == torch::kBFloat16 &&
              counter.scalar_type() == torch::kInt32, "B176 tensor dtypes");
  TORCH_CHECK(x.dim() == 2 && wp.dim() == 1 && counter.dim() == 1, "B176 tensor ranks");
  TORCH_CHECK(x.device() == wp.device() && x.device() == counter.device(), "B176 tensor devices");
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(M >= 193 && M <= 256 && weight_domain(N, K), "B176 shape domain");
  TORCH_CHECK(x.is_contiguous() && wp.is_contiguous() && counter.is_contiguous(), "B176 contiguous tensors");
  TORCH_CHECK(x.storage_offset() % 8 == 0 && wp.storage_offset() % 8 == 0 &&
      (uintptr_t)x.data_ptr() % 16 == 0 && (uintptr_t)wp.data_ptr() % 16 == 0 &&
      (uintptr_t)counter.data_ptr() % 4 == 0, "B176 tensor alignment");
  TORCH_CHECK(wp.numel() == N * K && counter.numel() == 1, "B176 tensor extents");
  c10::cuda::CUDAGuard device_guard(x.device());
  {
    std::lock_guard<std::mutex> lock(configuration_mutex);
    auto configured = configurations.find(x.get_device());
    TORCH_CHECK(configured != configurations.end() && configured->second[0] == 1,
                "B176 own-function cooperative configuration missing or unsupported");
  }
  auto out = torch::empty({M, N}, x.options());
  TORCH_CHECK((uintptr_t)out.data_ptr() % 16 == 0, "B176 output alignment");
  Params p = {reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
              reinterpret_cast<unsigned*>(counter.data_ptr()), (int)M, (int)N, (int)K,
              (int)(K / 64), (int)M * 128,
              {}};
  for (int i = 0; i < 132; ++i) p.tasks[i] = static_cast<uint32_t>(tasks[i]);
  const CUtensorMap wmap = make_map(wp.data_ptr(), N * (K / 64), 64, 64);
  const CUtensorMap xmap = make_map(x.data_ptr(), M, K, (int)M);
  const CUtensorMap omap = make_map(out.data_ptr(), M, N, (int)M);
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(132);
  config.blockDim = dim3(160);
  config.dynamicSmemBytes = kDynamicBytes;
  config.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attribute = {};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  cuda_ok(cudaLaunchKernelEx(&config, streamk132_kernel, wmap, xmap, p, omap), "B176 cooperative launch");
  return out;
}
"""

_B176_VIEW = None

_B176_FUNCTIONS = ("streamk_configure", "streamk_gemm")

_B176_CUDA_FLAGS = ("-O3", "--expt-relaxed-constexpr", "-lineinfo", "-Xptxas=-v")

def _b176_streamk_ext():
  global _B176_VIEW
  if _B176_VIEW is None:
    import hashlib
    import json
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    recipe = dict(cpp=_B176_CPP, cuda=_B176_CUDA, functions=_B176_FUNCTIONS,
           cuda_flags=_B176_CUDA_FLAGS, cflags=(), ldflags=(),
           arch=os.environ["TORCH_CUDA_ARCH_LIST"], with_cuda=True)
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    owner = load_inline(name="muse_bf16_proj_b176_streamk_" + key,
      cpp_sources=_B176_CPP, cuda_sources=_B176_CUDA, functions=list(_B176_FUNCTIONS),
      extra_cuda_cflags=list(_B176_CUDA_FLAGS), with_cuda=True, verbose=False)
    view = _B37NativeView(owner, {name: getattr(owner, name) for name in _B176_FUNCTIONS})
    _B176_VIEW = view
  return _B176_VIEW

def _b176_weight_domain(w, packed):
  if not (isinstance(w, torch.Tensor) and isinstance(packed, torch.Tensor)
      and w.is_cuda and packed.is_cuda and w.device == packed.device
      and w.dtype == torch.bfloat16 and packed.dtype == torch.bfloat16
      and w.dim() == 2 and packed.dim() == 1 and w.is_contiguous() and packed.is_contiguous()
      and w.storage_offset() % 8 == 0 and packed.storage_offset() % 8 == 0
      and w.data_ptr() % 16 == 0 and packed.data_ptr() % 16 == 0):
    return False
  n, k = w.shape
  return (n > 0 and k > 0 and n % 64 == 0 and k % 64 == 0
      and 32 <= n // 64 <= 42 and k // 64 <= 256
      and (n // 64) * (k // 64) >= 660 and packed.numel() == n * k)

def _b176_boundaries(tiles, chunks):
  total = tiles * chunks
  baseline = [i * total // 132 for i in range(133)]
  anchors = [i for i, cut in enumerate(baseline) if cut % chunks == 0]
  boundaries = baseline[:]
  for left, right in zip(anchors, anchors[1:]):
    begin, end = baseline[left], baseline[right]
    ctas = right - left
    span_tiles = (end - begin) // chunks
    weighted_span = end - begin + 4 * (span_tiles - 1)
    for offset in range(1, ctas):
      weighted_cut = offset * weighted_span // ctas
      tile, within = divmod(weighted_cut, chunks + 4)
      proposal = begin + tile * chunks + min(within, chunks)
      boundaries[left + offset] = max(
        boundaries[left + offset - 1] + 5,
        min(proposal, end - 5 * (ctas - offset)),
      )
  return boundaries

def _b176_tasks(tiles, chunks):
  cuts = _b176_boundaries(tiles, chunks)
  group_count, divisor = tiles, 132
  while divisor:
    group_count, divisor = divisor, group_count % divisor
  phase_count = 132 // group_count
  tasks = []
  for physical in range(132):
    logical = (physical % group_count) * phase_count + physical // group_count
    begin, end = cuts[logical], cuts[logical + 1]
    tile, k_start = divmod(begin, chunks)
    tasks.append(begin | (tile << 14) | ((end - begin) << 20))
  return tasks

_b176_prepare_before_streamk = prepare

_b176_kernel_before_streamk = kernel_fn

def prepare(weights):
  state = _b176_prepare_before_streamk(weights)
  state["qkv_streamk128"] = None
  w = state["w"].get("qkv_gate")
  packed = state.get("wg5", {}).get("qkv_gate")
  if _b176_weight_domain(w, packed):
    view = _b176_streamk_ext()
    configuration = tuple(view.streamk_configure(w.device.index))
    assert len(configuration) == 10 and configuration[1] == w.device.index
    entry = dict(ext=view, configuration=configuration, counter=None, tasks=None)
    if configuration[0] == 1:
      entry["counter"] = torch.zeros(1, dtype=torch.int32, device=w.device)
      records = _b176_tasks(w.shape[0] // 64, w.shape[1] // 64)
      entry["tasks"] = tuple(records)
      torch.cuda.synchronize(w.device)
    state["qkv_streamk128"] = entry
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  if config["layer"] != "qkv_gate" or not isinstance(x, torch.Tensor) or x.dim() != 2:
    return _b176_kernel_before_streamk(data, state)
  w = state["w"].get("qkv_gate")
  packed = state.get("wg5", {}).get("qkv_gate")
  if not (_b176_weight_domain(w, packed) and 193 <= x.shape[0] <= 256
      and config["n"] == w.shape[0] and x.shape[1] == w.shape[1]
      and x.is_cuda and x.dtype == torch.bfloat16 and x.device == w.device
      and x.is_contiguous() and x.storage_offset() % 8 == 0 and x.data_ptr() % 16 == 0):
    return _b176_kernel_before_streamk(data, state)
  entry = state.get("qkv_streamk128")
  if entry is None or entry["configuration"][0] != 1 or entry["configuration"][1] != x.device.index:
    return _b176_kernel_before_streamk(data, state)
  counter = entry["counter"]
  if not (isinstance(counter, torch.Tensor) and counter.is_cuda and counter.device == x.device
      and counter.dtype == torch.int32 and counter.dim() == 1 and counter.numel() == 1
      and counter.is_contiguous() and counter.data_ptr() % 4 == 0):
    return _b176_kernel_before_streamk(data, state)
  return entry["ext"].streamk_gemm(packed, x, counter, entry["tasks"], config["n"])

_f67_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  if layer == "qkv_gate" and x.ndim == 2 and 5 <= x.shape[0] <= 8:
    w = state["w"][layer]
    e = state["wgc"].get(layer)
    if (e is not None and n == w.shape[0] and x.shape[1] == w.shape[1] and x.is_contiguous()
        and x.storage_offset() % 8 == 0):
      _, sp, bc, tr, es = WGC_CFG[layer]
      return state["wgc_ext"].wgc_gemm(e["wc"], x, state["wg5_ws"], n, e["luta"], e["lutb"], sp, bc, tr, es)
  return _f67_parent_kernel(data, state)

_f68_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  if x.ndim == 2 and x.is_contiguous() and x.storage_offset() % 8 == 0:
    m, k = x.shape
    w = state["w"][layer]
    if layer == "pooler" and 193 <= m <= 255:
      packed = state["wg5"].get(layer)
      if (packed is not None and n == w.shape[0] and n % 64 == 0 and k == w.shape[1] and k % 64 == 0
          and state.get("wg5_partial256_ext") is not None):
        return state["wg5_partial256_ext"].wg5_gemm(packed, x, state["wg5_ws"], n, 64, 2, 1)
  return _f68_parent_kernel(data, state)

_f86_parent_prepare = prepare

_f86_parent_kernel = kernel_fn

def prepare(weights):
  state = _f86_parent_prepare(weights)
  state["wgc_bi"] = {}
  for layer in ("pooler", "unpooler"):
    e = state["wgc"].get(layer)
    cfg = WGC_CFG.get(layer)
    if e is None or cfg is None:
      continue
    _, sp, bc, tr, es = cfg
    r = _wgc70_repack(e, bc, tr, es)
    if r is not e and r.get("lutb") == _wgc70_mode:
      state["wgc_bi"][layer] = r
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  e = state.get("wgc_bi", {}).get(layer)
  if e is not None and x.ndim == 2 and 9 <= x.shape[0] <= 32:
    w = state["w"][layer]
    if n == w.shape[0] and x.shape[1] == w.shape[1] and x.is_contiguous() and x.storage_offset() % 8 == 0:
      _, sp, bc, tr, es = WGC_CFG[layer]
      return state["wgc_ext"].wgc_gemm(e["wc"], x, state["wg5_ws"], n, e["luta"], e["lutb"], sp, bc, tr, es)
  return _f86_parent_kernel(data, state)

try:
  import cutlass as _c275_cutlass
  import cutlass.cute as _c275_cute
  from cutlass.cute import runtime as _c275_runtime
  from cutlass import (
    BFloat16 as _C275BF16, Float32 as _C275F32, Int32 as _C275I32,
    Int64 as _C275I64, Uint32 as _C275U32, Uint64 as _C275U64,
    GridConstant as _C275GridConstant,
  )
  from cutlass.cute.nvgpu import warpgroup as _c275_wg
  from cutlass.experimental.cuda import (
    TensorMap as _C275TensorMap,
    TensorMapSwizzle as _C275MapSwizzle,
    TensorMapL2Promotion as _C275MapPromotion,
    create_tensor_map_tiled as _c275_make_map,
  )
  from cutlass.memory import SmemAllocator as _C275SmemAllocator
  from cutlass.cutlass_dsl import dsl_user_op as _c275_user_op
  from cutlass._mlir.dialects import llvm as _c275_llvm
  from cutlass._mlir.extras import types as _c275_T
  from cuda.bindings import driver as _c275_driver
  _C275_OK = True
except Exception:
  _C275_OK = False

if _C275_OK:


  @_c275_user_op
  def _c275_cache_policy(last: _c275_cutlass.Constexpr, *, loc=None, ip=None):
    kind = "last" if last else "first"
    value = _c275_llvm.inline_asm(
      _c275_T.i64(), [],
      "createpolicy.fractional.L2::evict_" + kind + ".b64 $0, 1.0;",
      "=l", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return _C275I64(value)


  @_c275_user_op
  def _c275_wait(bar: _c275_cute.Pointer, phase: _C275I32, *, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [_C275I32(bar.toint()).ir_value(), _C275I32(phase).ir_value()],
      "{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }",
      "r,r,~{memory}", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_tma_w(dst: _c275_cute.Pointer, desc: _C275TensorMap,
         row: _C275I32, bar: _c275_cute.Pointer, policy: _C275I64,
         *, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [_C275I32(dst.toint()).ir_value(), desc.get_ptr().toint().ir_value(),
         _C275I32(row).ir_value(), _C275I32(bar.toint()).ir_value(), policy.ir_value()],
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1, {0, $2}], [$3], $4;",
      "r,l,r,r,l,~{memory}", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_tma_x(dst: _c275_cute.Pointer, desc: _C275TensorMap,
         chunk: _C275I32, bar: _c275_cute.Pointer, policy: _C275I64,
         *, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [_C275I32(dst.toint()).ir_value(), desc.get_ptr().toint().ir_value(),
         _C275I32(chunk).ir_value(), _C275I32(bar.toint()).ir_value(), policy.ir_value()],
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1, {0, 0, $2}], [$3], $4;",
      "r,l,r,r,l,~{memory}", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_join(*, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [], "barrier.cta.sync 1, 128;", "~{memory}",
      has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_stsm(addr: _C275I32, a0: _C275F32, a1: _C275F32,
         a2: _C275F32, a3: _C275F32, a4: _C275F32, a5: _C275F32,
         a6: _C275F32, a7: _C275F32, *, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [addr.ir_value(), a0.ir_value(), a1.ir_value(), a2.ir_value(),
         a3.ir_value(), a4.ir_value(), a5.ir_value(), a6.ir_value(), a7.ir_value()],
      "{ .reg .b32 b<4>; cvt.rn.bf16x2.f32 b0, $2, $1; cvt.rn.bf16x2.f32 b1, $4, $3; "
      "cvt.rn.bf16x2.f32 b2, $6, $5; cvt.rn.bf16x2.f32 b3, $8, $7; "
      "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [$0], {b0,b1,b2,b3}; }",
      "r,f,f,f,f,f,f,f,f,~{memory}", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_output_vector(src: _C275I32, dst: _C275I64, *, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [src.ir_value(), dst.ir_value()],
      "{ .reg .b32 v<4>; ld.shared::cta.v4.u32 {v0,v1,v2,v3}, [$0]; "
      "st.global.v4.u32 [$1], {v0,v1,v2,v3}; }",
      "r,l,~{memory}", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_retirement_join(*, loc=None, ip=None):
    _c275_llvm.inline_asm(
      None, [], "barrier.cta.sync 2, 128;", "~{memory}",
      has_side_effects=True, is_align_stack=False,
      asm_dialect=_c275_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c275_user_op
  def _c275_desc_sw128(ptr: _c275_cute.Pointer, *, loc=None, ip=None):
    address = _C275I32(ptr.toint(loc=loc, ip=ip))
    start = _C275I64((address & 0x3FFFF) >> 4)
    return start | _C275I64((1 << 16) | (64 << 32) | (1 << 62))


  @_c275_user_op
  def _c275_mma_f32(acc: _c275_cute.Tensor, desc_a: _C275I64,
           desc_b: _C275I64, n: _c275_cutlass.Constexpr,
           *, loc=None, ip=None):
    count = n // 2
    flat = _c275_cute.make_tensor(
      acc.iterator, _c275_cute.make_layout(count, loc=loc, ip=ip), loc=loc, ip=ip)
    inputs = [flat.__getitem__(i, loc=loc, ip=ip).ir_value(loc=loc, ip=ip)
         for i in range(count)]
    inputs.extend([desc_a.ir_value(loc=loc, ip=ip), desc_b.ir_value(loc=loc, ip=ip)])
    outputs = ", ".join("$" + str(i) for i in range(count))
    constraints = ",".join(["=f"] * count + [str(i) for i in range(count)] + ["l", "l"])
    assembly = (
      "wgmma.mma_async.sync.aligned.m64n" + str(n) + "k16.f32.bf16.bf16 {"
      + outputs + "}, $" + str(2 * count) + ", $" + str(2 * count + 1)
      + ", 1, 1, 1, 0, 0;"
    )
    result = _c275_llvm.inline_asm(
      _c275_llvm.StructType.get_literal([_C275F32.mlir_type] * count),
      inputs, assembly, constraints, has_side_effects=True,
      is_align_stack=False, asm_dialect=_c275_llvm.AsmDialect.AD_ATT,
      loc=loc, ip=ip,
    )
    for i in range(count):
      value = _c275_llvm.extractvalue(_C275F32.mlir_type, result, [i], loc=loc, ip=ip)
      flat.__setitem__(i, _C275F32(value), loc=loc, ip=ip)


  @_c275_cute.kernel
  def _c275_ou256_kernel(wmap: _C275GridConstant[_C275TensorMap],
             xmap: _C275GridConstant[_C275TensorMap],
             out: _c275_cute.Pointer, M: _C275I32,
             N: _C275I32, K: _C275I32):
    tid, _, _ = _c275_cute.arch.thread_idx()
    tile, _, _ = _c275_cute.arch.block_idx()
    warp = tid // 32
    lane = tid % 32
    grid = N // 64
    nst = K // 64
    tx_bytes = 8192 + M * 128
    allocator = _C275SmemAllocator()
    smem = allocator.allocate(215040, byte_alignment=1024)
    bars = _c275_cute.recast_ptr(smem, dtype=_C275U64)
    stages = smem + 1024
    if tid == 0:
      _c275_cute.arch.mbarrier_init(bars, 1)
      _c275_cute.arch.mbarrier_init_fence()
      stage0_w_policy = _c275_cache_policy(False)
      stage0_x_policy = _c275_cache_policy(True)
      _c275_cute.arch.mbarrier_arrive_and_expect_tx(bars, tx_bytes)
      _c275_tma_w(stages, wmap, tile * 64, bars, stage0_w_policy)
      _c275_tma_x(stages + 8192, xmap, 0, bars, stage0_x_policy)
      for i in _c275_cutlass.range_constexpr(1, 5):
        _c275_cute.arch.mbarrier_init(bars + i, 1)
      _c275_cute.arch.mbarrier_init_fence()
    _c275_cute.arch.sync_threads()

    pol_w = _C275I64(0)
    pol_x = _C275I64(0)
    if tid == 0:
      pol_w = _c275_cache_policy(False)
      pol_x = _c275_cache_policy(True)
      prime_end = _C275I32(5)
      if nst < 5:
        prime_end = nst
      for c in _c275_cutlass.range(1, prime_end, unroll=1):
        full = bars + c
        sb = stages + c * 40960
        _c275_cute.arch.mbarrier_arrive_and_expect_tx(full, tx_bytes)
        _c275_tma_w(sb, wmap, (c * grid + tile) * 64, full, pol_w)
        _c275_tma_x(sb + 8192, xmap, c, full, pol_x)

    op = _c275_wg.MmaF16BF16Op(
      _C275BF16, _C275F32, (64, 256, 16),
      _c275_wg.OperandSource.SMEM,
      _c275_wg.OperandMajorMode.K, _c275_wg.OperandMajorMode.K,
    )
    mma = _c275_cute.make_tiled_mma(op)
    thr_mma = mma.get_slice(0)
    c_partition = thr_mma.partition_C(_c275_cute.make_identity_tensor((64, 256)))
    acc = _c275_cute.make_rmem_tensor(c_partition.shape, _C275F32)
    acc.fill(0.0)
    consume_slot = _C275I32(0)
    consume_phase = _C275I32(0)
    for c in _c275_cutlass.range(nst - 1, unroll=1):
      slot = consume_slot
      _c275_wait(bars + slot, consume_phase)
      sb = stages + slot * 40960
      _c275_wg.fence()
      for k in _c275_cutlass.range_constexpr(4):
        _c275_mma_f32(acc, _c275_desc_sw128(sb + 32 * k),
               _c275_desc_sw128(sb + 8192 + 32 * k), 256)
      _c275_wg.commit_group()
      _c275_wg.wait_group(1)
      next_stage = c + 4
      if c > 0 and next_stage < nst:
        _c275_retirement_join()
      if tid == 0 and c > 0 and next_stage < nst:
        refill_slot = next_stage % 5
        full = bars + refill_slot
        refill = stages + refill_slot * 40960
        _c275_cute.arch.mbarrier_arrive_and_expect_tx(full, tx_bytes)
        _c275_tma_w(refill, wmap, (next_stage * grid + tile) * 64, full, pol_w)
        _c275_tma_x(refill + 8192, xmap, next_stage, full, pol_x)
      consume_slot = consume_slot + 1
      if consume_slot == 5:
        consume_slot = _C275I32(0)
        consume_phase = consume_phase ^ 1

    last = nst - 1
    slot = last % 5
    _c275_wait(bars + slot, (last // 5) & 1)
    sb = stages + slot * 40960
    tail_op = _c275_wg.MmaF16BF16Op(
      _C275BF16, _C275F32, (64, 128, 16),
      _c275_wg.OperandSource.SMEM,
      _c275_wg.OperandMajorMode.K, _c275_wg.OperandMajorMode.K,
    )
    tail_mma = _c275_cute.make_tiled_mma(tail_op)
    tail_thr = tail_mma.get_slice(0)
    tail_partition = tail_thr.partition_C(_c275_cute.make_identity_tensor((64, 128)))
    tail_layout = _c275_cute.make_layout(tail_partition.shape)
    low_acc = _c275_cute.make_tensor(acc.iterator, tail_layout)
    high_acc = _c275_cute.make_tensor(acc.iterator + 64, tail_layout)
    _c275_wg.fence()
    for k in _c275_cutlass.range_constexpr(4):
      _c275_mma_f32(low_acc, _c275_desc_sw128(sb + 32 * k),
             _c275_desc_sw128(sb + 8192 + 32 * k), 128)
    _c275_wg.commit_group()
    for k in _c275_cutlass.range_constexpr(4):
      _c275_mma_f32(high_acc, _c275_desc_sw128(sb + 32 * k),
             _c275_desc_sw128(sb + 24576 + 32 * k), 128)
    _c275_wg.commit_group()
    _c275_wg.wait_group(1)
    _c275_join()
    flat_acc = _c275_cute.make_tensor(acc.iterator, _c275_cute.make_layout(128))
    qaddr = _C275I32((stages + ((last + 1) % 5) * 40960).toint())
    qa = qaddr + (((lane & 7) + 8 * (lane >> 4)) * 72 + 16 * warp + 8 * ((lane >> 3) & 1)) * 2
    for j in _c275_cutlass.range_constexpr(0, 16, 2):
      _c275_stsm(qa + 8 * j * 72 * 2,
            flat_acc[4*j], flat_acc[4*j+1], flat_acc[4*j+2], flat_acc[4*j+3],
            flat_acc[4*j+4], flat_acc[4*j+5], flat_acc[4*j+6], flat_acc[4*j+7])
    _c275_join()
    first_token = tid >> 3
    row_group = (tid & 7) * 8
    read_addr = qaddr + (first_token * 72 + row_group) * 2
    write_addr = _C275I64(out.toint()) + (_C275I64(first_token) * N + tile * 64 + row_group) * 2
    write_step = _C275I64(N) * 32
    for tk in _c275_cutlass.range(first_token, 128, 16, unroll=4):
      _c275_output_vector(read_addr, write_addr)
      read_addr += 16 * 72 * 2
      write_addr += write_step
    _c275_wg.wait_group(0)
    for j in _c275_cutlass.range_constexpr(16, 32, 2):
      _c275_stsm(qa + 8 * j * 72 * 2,
            flat_acc[4*j], flat_acc[4*j+1], flat_acc[4*j+2], flat_acc[4*j+3],
            flat_acc[4*j+4], flat_acc[4*j+5], flat_acc[4*j+6], flat_acc[4*j+7])
    _c275_join()
    high_token = first_token + 128
    read_addr = qaddr + (high_token * 72 + row_group) * 2
    write_addr = _C275I64(out.toint()) + (_C275I64(high_token) * N + tile * 64 + row_group) * 2
    for tk in _c275_cutlass.range(high_token, M, 16, unroll=4):
      _c275_output_vector(read_addr, write_addr)
      read_addr += 16 * 72 * 2
      write_addr += write_step


  @_c275_cute.jit
  def _c275_ou256_launch(wp: _c275_cute.Pointer, xp: _c275_cute.Pointer,
             yp: _c275_cute.Pointer, M: _C275I32, N: _C275I32,
             K: _C275I32, stream: _c275_driver.CUstream):
    wmap = _c275_make_map(
      global_address=wp.toint(), dtype=_C275BF16,
      global_dims=(64, N * (K // 64)), global_strides=(8,),
      box_dims=(64, 64), swizzle=_C275MapSwizzle.s128b,
      l2_promotion=_C275MapPromotion.l2_256b,
    )
    xmap = _c275_make_map(
      global_address=xp.toint(), dtype=_C275BF16,
      global_dims=(64, M, K // 64), global_strides=(K // 8, 8),
      box_dims=(64, M, 1), swizzle=_C275MapSwizzle.s128b,
      l2_promotion=_C275MapPromotion.l2_256b,
    )
    _c275_ou256_kernel(wmap, xmap, yp, M, N, K).launch(
      grid=(N // 64, 1, 1), block=(128, 1, 1), smem=215040, stream=stream,
    )


  _c275_parent_prepare = prepare
  _c275_parent_kernel = kernel_fn


  def prepare(weights):
    state = _c275_parent_prepare(weights)
    eligible = []
    for layer in ("o", "unpooler"):
      w = state["w"].get(layer)
      if (w is not None and w.ndim == 2 and int(w.shape[0]) > 0
          and int(w.shape[0]) % 64 == 0 and int(w.shape[1]) > 0
          and int(w.shape[1]) % 64 == 0 and (layer, 64, 1) in state["wg4"]):
        eligible.append((layer, int(w.shape[0]), int(w.shape[1])))
    if eligible:
      ptr = _c275_runtime.nullptr(_C275BF16, _c275_cutlass.AddressSpace.gmem, assumed_align=16)
      options = "--gpu-arch=sm_90a"
      state["c275_ou256"] = _c275_cute.compile(
        _c275_ou256_launch, ptr, ptr, ptr, _C275I32(256),
        _C275I32(eligible[0][1]), _C275I32(eligible[0][2]),
        _c275_driver.CUstream(0), options=options,
      )
    return state


  def kernel_fn(data, state):
    config = data["config"]
    layer = config["layer"]
    x = data["x"]
    n = int(config["n"])
    if (x.ndim == 2 and layer == "o" and 129 <= int(x.shape[0]) <= 256
        and "c275_ou256" in state):
      w = state["w"][layer]
      wp = state["wg4"].get((layer, 64, 1))
      m, k = int(x.shape[0]), int(x.shape[1])
      if (wp is not None and n == int(w.shape[0]) and n > 0 and n % 64 == 0
          and k == int(w.shape[1]) and k > 0 and k % 64 == 0
          and x.is_contiguous() and x.storage_offset() % 8 == 0):
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        make_ptr = _c275_runtime.make_ptr
        space = _c275_cutlass.AddressSpace.gmem
        state["c275_ou256"](
          make_ptr(_C275BF16, wp.data_ptr(), space, assumed_align=16),
          make_ptr(_C275BF16, x.data_ptr(), space, assumed_align=16),
          make_ptr(_C275BF16, y.data_ptr(), space, assumed_align=16),
          _C275I32(m), _C275I32(n), _C275I32(k),
          _c275_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        return y
    return _c275_parent_kernel(data, state)

_d229_parent_prepare = prepare

def prepare(weights):
  state = _d229_parent_prepare(weights)
  original = state.get("d207_router_stage_major_w")
  state["d229_router_n8_padded_stage"] = None
  if original is not None:
    state["d229_router_n8_padded_stage"] = {"packed": original["packed"]}
  return state

_P128_PACKED_TRANSIENT_CPP = r"""torch::Tensor wgt6_p128_packed_transient(torch::Tensor wc, torch::Tensor x, int64_t N,
    int64_t luta, int64_t lutb, int64_t S, int64_t es, int64_t xst, int64_t wst);
"""

_P128_PACKED_TRANSIENT_CUDA = _C128_CUDA  # arm 1 of _C128_CUDA, selected by its builder's -DC128_ARM=1

_P128_PACKED_TRANSIENT_EXT = None

_E232_P128_PREPARED = None

_E232_P128_NATIVE_MODULE = None

def _p128_packed_transient_ext():
  global _P128_PACKED_TRANSIENT_EXT
  if _P128_PACKED_TRANSIENT_EXT is None:
    import hashlib
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    flags = list(_B37_CUDA_FLAGS) + ["-DC128_ARM=1"]  # P128's arm of _C128_CUDA
    key = hashlib.sha256((_P128_PACKED_TRANSIENT_CPP
      + _P128_PACKED_TRANSIENT_CUDA + repr(flags)).encode()).hexdigest()
    _P128_PACKED_TRANSIENT_EXT = load_inline(
      name="muse_bf16_proj_e232_p128_packed_transient_" + key[:12],
      cpp_sources=_P128_PACKED_TRANSIENT_CPP,
      cuda_sources=_P128_PACKED_TRANSIENT_CUDA,
      functions=["wgt6_p128_packed_transient"], extra_cuda_cflags=flags,
      with_cuda=True, verbose=False)
  return _P128_PACKED_TRANSIENT_EXT

class _E232P128PackedTransientAdapter:
  def __init__(self, original, native, packed, aligned_base, scale_bits):
    self.original = original
    self.native = native
    self.packed = packed
    self.aligned_base = aligned_base
    self.scale_bits = scale_bits

  def wgt6_gemm(self, wc, x, n, luta, lutb, split, es, xst, wst):
    if split == 2 and es == 16 and xst == 8 and wst == 8:
      return self.native.wgt6_p128_packed_transient(
        self.packed["wc"], x, n, self.aligned_base * 0x01010101,
        self.scale_bits, split, es, xst, wst)
    return self.original.wgt6_gemm(wc, x, n, luta, lutb, split, es, xst, wst)

_e232_parent_prepare = prepare

def prepare(weights):
  global _E232_P128_PREPARED, _E232_P128_NATIVE_MODULE
  state = _e232_parent_prepare(weights)
  state["p128_packed_transient"] = None
  _E232_P128_PREPARED = None
  _E232_P128_NATIVE_MODULE = None
  entry = state["compressed128"].get("pooler")
  if entry is not None:
    packed, split = entry
    lut = list(packed["lut"])
    base = min(lut)
    if split == 2 and base >= 1 and sorted(lut) == list(range(base, base + 8)):
      recoded = _wgc70_repack(packed, 1, 64, 16)
      aligned_base = max(8, base & ~7)
      scale_half = (127 + 2 * (base - aligned_base)) << 7
      scale_bits = scale_half | (scale_half << 16)
      native = _p128_packed_transient_ext()
      state["compressed128_ext"] = _E232P128PackedTransientAdapter(
        state["compressed128_ext"], native, recoded, aligned_base, scale_bits)
      receipt = {
        "base": base, "aligned_base": aligned_base, "scale_bits": scale_bits,
        "native_owner": "_P128_PACKED_TRANSIENT_EXT",
        "entry": "wgt6_p128_packed_transient", "module": native.__name__,
      }
      state["p128_packed_transient"] = receipt
      _E232_P128_PREPARED = receipt
      _E232_P128_NATIVE_MODULE = native.__file__
  return state

_g004_parent_prepare = prepare

_g004_parent_kernel = kernel_fn

def prepare(weights):
  state = _g004_parent_prepare(weights)
  state["g004_balanced"] = None
  w = state["w"]["qkv_gate"].contiguous()
  n, k = w.shape
  if n <= 0 or n % 64 or k < 12 * 64 or k % 64:
    return state
  chunks = k // 64
  counts = [chunks // 3 + (q < chunks % 3) for q in range(3)]
  padded = ((max(counts) + 3) // 4) * 4
  lut = hl_table(w)
  physical = torch.full((n, 3 * padded * 64), lut[0] << 8,
             dtype=torch.int16, device=w.device).view(torch.bfloat16)
  real_parts = []
  begin = 0
  for q, count in enumerate(counts):
    part = physical[:, q * padded * 64:(q * padded + count) * 64]
    part.copy_(w[:, begin * 64:(begin + count) * 64])
    real_parts.append(part)
    begin += count
  if not torch.equal(torch.cat(real_parts, dim=1).view(torch.int16), w.view(torch.int16)):
    raise RuntimeError("G004 chunk permutation did not preserve BF16 weight bits")
  packed = wgc_stream(physical, 64, 3, 4, 16, lut=lut)
  if packed is not None and wgc_check(packed, physical, 64, 3, 4, 16, state["wgc_ext"]):
    state["g004_balanced"] = _wgc70_repack(packed, 4, 64, 16)
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  packed = state.get("g004_balanced")
  if cfg["layer"] == "qkv_gate" and packed is not None and x.ndim == 2 and 9 <= x.shape[0] <= 32:
    w = state["w"]["qkv_gate"]
    if (cfg["n"] == w.shape[0] and x.shape[1] == w.shape[1]
        and x.is_contiguous() and x.storage_offset() % 8 == 0):
      return state["wgc_ext"].wgc_s3_balanced_gemm(
        packed["wc"], x, state["wg5_ws"], cfg["n"], packed["luta"], packed["lutb"])
  return _g004_parent_kernel(data, state)

_f124_parent_prepare = prepare

_f124_parent_kernel = kernel_fn

def _f124_recode(ws, lut):
  lut = list(lut)
  base = min(lut)
  if sorted(lut) != list(range(base, base + 8)) or base + 7 > 127:
    return None
  units = ws.view(torch.uint8).view(-1, 768)
  words = units[:, 512:768].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  codes = torch.tensor([value - base for value in lut], dtype=torch.int64, device=ws.device)
  new = _d167_encode_word(words, codes)
  table = torch.tensor(lut, dtype=torch.int64, device=ws.device)
  for j in range(8):
    old_hi = (((words >> _D167_OLD_SIGN[j]) & 1) << 7) | table[(words >> _D167_OLD_SEL[j]) & 7]
    new_hi = (((new >> _D167_BYTE_SIGN[j]) & 1) << 7) | (base + ((new >> _D167_BYTE_SEL[j]) & 7))
    if not torch.equal(old_hi, new_hi):
      return None
  out = units.clone()
  out[:, 512:768] = torch.where(new >= 2 ** 31, new - 2 ** 32, new).to(torch.int32).contiguous().view(torch.uint8).view(-1, 256)
  if not torch.equal(out[:, :512], units[:, :512]):
    return None
  return out.reshape(-1), base * 0x01010101

def prepare(weights):
  state = _f124_parent_prepare(weights)
  state["f124_p1"] = None
  add = state.get("d38_components")
  entry = state.get("skb", {}).get(("pooler", 2, 1))
  if add is not None and add.get("skb") is not None and entry is not None:
    e, ws = entry
    state["f124_p1"] = _f124_recode(ws, e["lut"])
    torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  r = state.get("f124_p1")
  if r is not None and config["layer"] == "pooler" and x.ndim == 2 and x.shape[0] == 1:
    w = state["w"]["pooler"]
    n, k = config["n"], x.shape[1]
    add = state["d38_components"]
    if (n == w.shape[0] and k == w.shape[1] and n % 32 == 0 and 0 < k <= 65536 and k % 2048 == 0
        and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.device == w.device
        and x.is_contiguous() and x.storage_offset() % 8 == 0 and add.get("skb") is not None):
      cl, rounds = add["skb"]
      return add["ext"].skb_gemm(r[0], cl, x, n, rounds, r[1], 0xFFFFFFFF, 2, 1)
  return _f124_parent_kernel(data, state)

_Q128_PACKED_TRANSIENT_CPP = 'torch::Tensor wgt6_q128_packed_transient(torch::Tensor wc, torch::Tensor x, int64_t N,\n    int64_t luta, int64_t lutb, int64_t S, int64_t es, int64_t xst, int64_t wst);\n'

_Q128_PACKED_TRANSIENT_CUDA = _C128_CUDA  # arm 2 of _C128_CUDA, selected by its builder's -DC128_ARM=2

_LM_SRC = {'qkv_gate': _C128_CUDA, 'unpooler': _C128_CUDA}  # arms qkv_gate 3 / unpooler 4 of _C128_CUDA

_Q128_PACKED_TRANSIENT_EXT = None

_E239_Q128_PREPARED = None

_E239_Q128_NATIVE_MODULE = None

def _q128_packed_transient_ext():
  global _Q128_PACKED_TRANSIENT_EXT
  if _Q128_PACKED_TRANSIENT_EXT is None:
    import hashlib
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    flags = list(_B37_CUDA_FLAGS) + ["-DC128_ARM=2"]  # Q128's arm of _C128_CUDA
    key = hashlib.sha256((_Q128_PACKED_TRANSIENT_CPP
      + _Q128_PACKED_TRANSIENT_CUDA + repr(flags)).encode()).hexdigest()
    _Q128_PACKED_TRANSIENT_EXT = load_inline(
      name="muse_bf16_proj_e239_q128_packed_transient_" + key[:12],
      cpp_sources=_Q128_PACKED_TRANSIENT_CPP,
      cuda_sources=_Q128_PACKED_TRANSIENT_CUDA,
      functions=["wgt6_q128_packed_transient"], extra_cuda_cflags=flags,
      with_cuda=True, verbose=False)
  return _Q128_PACKED_TRANSIENT_EXT

_e239_parent_prepare = prepare

_e239_parent_kernel_fn = kernel_fn

def prepare(weights):
  global _E239_Q128_PREPARED, _E239_Q128_NATIVE_MODULE
  state = _e239_parent_prepare(weights)
  state["q128_packed_transient"] = None
  _E239_Q128_PREPARED = None
  _E239_Q128_NATIVE_MODULE = None
  weight = state["w"]["qkv_gate"]
  n, k = weight.shape
  if n > 0 and n % 64 == 0 and k > 0 and k % 64 == 0:
    packed = wgc_stream(weight, 64, 3, 1, 16)
    if packed is not None:
      packed.pop("wp", None)
      lut = list(packed["lut"])
      base = min(lut)
      if base >= 1 and sorted(lut) == list(range(base, base + 8)):
        recoded = _wgc70_repack(packed, 1, 64, 16)
        aligned_base = max(8, base & ~7)
        scale_half = (127 + 2 * (base - aligned_base)) << 7
        scale_bits = scale_half | (scale_half << 16)
        native = _q128_packed_transient_ext()
        state["q128_packed_transient"] = {
          "native": native, "packed": recoded,
          "aligned_base": aligned_base, "scale_bits": scale_bits,
        }
        receipt = {
          "base": base, "aligned_base": aligned_base, "scale_bits": scale_bits,
          "N": n, "K": k, "padded_k64_chunks": ((k // 64 + 2) // 3) * 3,
          "split": 3, "grid": 3 * (n // 64), "threads": 640,
          "dynamic_shared_bytes": 216064, "initial_register_requirement": 96,
          "native_owner": "_Q128_PACKED_TRANSIENT_EXT",
          "entry": "wgt6_q128_packed_transient", "module": native.__name__,
        }
        _E239_Q128_PREPARED = receipt
        _E239_Q128_NATIVE_MODULE = native.__file__
  return state

def kernel_fn(data, state):
  x, config = data["x"], data["config"]
  if config["layer"] == "qkv_gate" and x.ndim == 2:
    m, k = x.shape
    if 65 <= m <= 128:
      n = config["n"]
      w = state["w"]["qkv_gate"]
      entry = state.get("q128_packed_transient")
      if (entry is not None and state["wg5"].get("qkv_gate") is not None
          and x.is_cuda and w.is_cuda
          and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
          and x.device == w.device and x.is_contiguous() and x.storage_offset() % 8 == 0
          and n > 0 and n == w.shape[0] and n % 64 == 0
          and k > 0 and k == w.shape[1] and k % 64 == 0):
        return entry["native"].wgt6_q128_packed_transient(
          entry["packed"]["wc"], x, n, entry["aligned_base"] * 0x01010101,
          entry["scale_bits"], 3, 16, 8, 8)
  return _e239_parent_kernel_fn(data, state)

_d300_parent_prepare = prepare

def prepare(weights):
  state = _d300_parent_prepare(weights)
  state["d300_o1_footers"] = None
  e = state["wgc"].get("o")
  n, k = state["w"]["o"].shape
  if e is not None and n > 0 and n % 64 == 0 and 0 < k <= 1280 and k % 64 == 0:
    records = e["wc"].view(-1, n // 64, 24704)
    state["d300_o1_footers"] = records[:, :, 24576:].permute(1, 0, 2).contiguous().view(-1)
  return state

_a167_parent_prepare = prepare

def prepare(weights):
  state = _a167_parent_prepare(weights)
  state["a167_ext"] = _b37_native_views()["a167"]
  state["a167_balanced"] = None
  meta = {"selected": False, "format": "balanced contiguous S3 real K64 ranges / original HL12",
      "reason": "original admission or shape unavailable", "inverse_pass": False, "pack_check_pass": False}
  state["a167_metadata"] = meta
  original = state["wgc"].get("qkv_gate")
  cfg = WGC_CFG.get("qkv_gate")
  w = state["w"]["qkv_gate"].contiguous()
  n, k = w.shape
  if (original is None or cfg is None or tuple(cfg[1:]) != (3, 4, 64, 16)
      or n <= 0 or n % 64 or k < 12 * 64 or k % 64):
    return state
  chunks = k // 64
  counts = [chunks // 3 + (q < chunks % 3) for q in range(3)]
  padded = (max(counts) + 3) // 4 * 4
  lut = list(original["lut"])
  physical = torch.full((n, 3 * padded * 64), lut[0] << 8, dtype=torch.int32,
             device=w.device).to(torch.int16).view(torch.bfloat16)
  begin = 0
  parts = []
  for q, count in enumerate(counts):
    part = physical[:, q * padded * 64:(q * padded + count) * 64]
    part.copy_(w[:, begin * 64:(begin + count) * 64])
    parts.append(part)
    begin += count
  inverse = torch.equal(torch.cat(parts, dim=1).view(torch.int16), w.view(torch.int16))
  meta.update({"rank_chunks": counts, "padded_chunks_per_rank": padded, "inverse_pass": bool(inverse)})
  if not inverse:
    meta["reason"] = "inverse BF16 chunk permutation failed"
    return state
  packed = wgc_stream(physical, 64, 3, 4, 16, lut=lut)
  if packed is None:
    meta["reason"] = "existing ES16 lossless admission failed on balanced stages"
    return state
  if not wgc_check(packed, physical, 64, 3, 4, 16, state["wgc_ext"]):
    meta["reason"] = "existing stream inverse check failed"
    return state
  packed = _wgc70_repack(packed, 4, 64, 16)
  state["a167_balanced"] = packed
  meta.update({"selected": True, "reason": "lossless balanced stream admitted", "pack_check_pass": True,
        "packed_bytes": packed["wc"].numel(), "escape_max": packed["emax"],
        "escape_count": packed["nesc"], "byte_index": packed["lutb"] == 0xffffffff})
  return state

_A169_PREPARED = None

class _A169RouterAdapter:
  def __init__(self, native, counter):
    self.native = native
    self.counter = counter

  def d229_router_n8_padded_stage(self, wp, x, cnt, n, bc, st):
    return self.native.r8_independent_zero(wp, x, self.counter, n, bc, st)

_a169_parent_prepare = prepare

def prepare(weights):
  global _A169_PREPARED
  state = _a169_parent_prepare(weights)
  state["a169_router_independent_zero"] = None
  _A169_PREPARED = None
  entry = state.get("d229_router_n8_padded_stage")
  if entry is not None:
    native = _b37_native_views()["a169"]
    capacity, active, sms = native.r8_independent_zero_configure(entry["packed"])
    selected = capacity >= 129
    n, k = state["w"]["router"].shape
    metadata = {
      "selected": selected, "capacity": capacity,
      "blocks_per_sm": active, "multiprocessors": sms,
      "m_scope": [5, 8], "n": n, "k": k,
      "compute_ctas": 128, "zero_ctas": 1, "launch_ctas": 129,
      "period": 256, "compute_credit": 1, "zero_credit": 128,
      "threads": 192, "stages": 4, "chunks_per_stage": 2,
      "dynamic_shared_bytes": 83968,
      "native_owner": "_B37_MODULE", "host_entry": "r8_independent_zero",
      "fallback": "exact parent if capacity is below129; unchanged parent eligibility",
    }
    _A169_PREPARED = metadata
    if selected:
      counter = torch.zeros(1, dtype=torch.int32, device=entry["packed"].device)
      entry["ext"] = _A169RouterAdapter(native, counter)
      state["a169_router_independent_zero"] = {"cnt": counter, "metadata": metadata}
      torch.cuda.synchronize(entry["packed"].device)
  return state

if _C275_OK:
  _c317_cutlass = _c275_cutlass
  _c317_cute = _c275_cute
  _c317_runtime = _c275_runtime
  _C317BF16 = _C275BF16
  _C317F32 = _C275F32
  _C317I32 = _C275I32
  _C317I64 = _C275I64
  _C317U32 = _C275U32
  _C317U64 = _C275U64
  _C317GridConstant = _C275GridConstant
  _c317_wg = _c275_wg
  _C317TensorMap = _C275TensorMap
  _C317MapSwizzle = _C275MapSwizzle
  _C317MapPromotion = _C275MapPromotion
  _c317_make_map = _c275_make_map
  _C317SmemAllocator = _C275SmemAllocator
  _c317_user_op = _c275_user_op
  _c317_llvm = _c275_llvm
  _c317_T = _c275_T
  _c317_driver = _c275_driver
  _c317_cache_policy = _c275_cache_policy
  _c317_wait = _c275_wait
  _c317_tma_w = _c275_tma_w
  _c317_join = _c275_join
  _c317_stsm = _c275_stsm
  _c317_output_vector = _c275_output_vector
  _c317_retirement_join = _c275_retirement_join
  _c317_desc_sw128 = _c275_desc_sw128
  _c317_mma_f32 = _c275_mma_f32


  @_c317_user_op
  def _c317_tma_x(dst: _c317_cute.Pointer, desc: _C317TensorMap,
         token_start: _C317I32, chunk: _C317I32,
         bar: _c317_cute.Pointer, policy: _C317I64,
         *, loc=None, ip=None):
    _c317_llvm.inline_asm(
      None, [_C317I32(dst.toint()).ir_value(), desc.get_ptr().toint().ir_value(),
         _C317I32(token_start).ir_value(), _C317I32(chunk).ir_value(),
         _C317I32(bar.toint()).ir_value(), policy.ir_value()],
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1, {0, $2, $3}], [$4], $5;",
      "r,l,r,r,r,l,~{memory}", has_side_effects=True, is_align_stack=False,
      asm_dialect=_c317_llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


  @_c317_cute.kernel
  def _c317_u256_kernel(wmap: _C317GridConstant[_C317TensorMap],
             xmap: _C317GridConstant[_C317TensorMap],
             out: _c317_cute.Pointer, M: _C317I32,
             N: _C317I32, K: _C317I32):
    tid, _, _ = _c317_cute.arch.thread_idx()
    tile, _, _ = _c317_cute.arch.block_idx()
    warp = tid // 32
    lane = tid % 32
    feature_base = (tile // 2) * 128
    token_base = (tile % 2) * 128
    nst = K // 64
    tx_bytes = 32768
    allocator = _C317SmemAllocator()
    smem = allocator.allocate(198656, byte_alignment=1024)
    bars = _c317_cute.recast_ptr(smem, dtype=_C317U64)
    stages = smem + 1024
    if tid == 0:
      _c317_cute.arch.mbarrier_init(bars, 1)
      _c317_cute.arch.mbarrier_init_fence()
      stage0_w_policy = _c317_cache_policy(False)
      stage0_x_policy = _c317_cache_policy(True)
      if nst > 0:
        _c317_cute.arch.mbarrier_arrive_and_expect_tx(bars, tx_bytes)
        _c317_tma_w(stages, wmap, feature_base, bars, stage0_w_policy)
        _c317_tma_x(stages + 16384, xmap, token_base, 0, bars, stage0_x_policy)
      for i in _c317_cutlass.range_constexpr(1, 6):
        _c317_cute.arch.mbarrier_init(bars + i, 1)
      _c317_cute.arch.mbarrier_init_fence()
    _c317_cute.arch.sync_threads()

    pol_w = _C317I64(0)
    pol_x = _C317I64(0)
    if tid == 0:
      pol_w = _c317_cache_policy(False)
      pol_x = _c317_cache_policy(True)
      prime_end = _C317I32(6)
      if nst < 6:
        prime_end = nst
      for c in _c317_cutlass.range(1, prime_end, unroll=1):
        full = bars + c
        sb = stages + c * 32768
        _c317_cute.arch.mbarrier_arrive_and_expect_tx(full, tx_bytes)
        _c317_tma_w(sb, wmap, c * N + feature_base, full, pol_w)
        _c317_tma_x(sb + 16384, xmap, token_base, c, full, pol_x)

    op = _c317_wg.MmaF16BF16Op(
      _C317BF16, _C317F32, (64, 128, 16),
      _c317_wg.OperandSource.SMEM,
      _c317_wg.OperandMajorMode.K, _c317_wg.OperandMajorMode.K,
    )
    mma = _c317_cute.make_tiled_mma(op)
    thr_mma = mma.get_slice(0)
    c_partition = thr_mma.partition_C(_c317_cute.make_identity_tensor((64, 128)))
    acc0 = _c317_cute.make_rmem_tensor(c_partition.shape, _C317F32)
    acc1 = _c317_cute.make_rmem_tensor(c_partition.shape, _C317F32)
    acc0.fill(0.0)
    acc1.fill(0.0)
    consume_slot = _C317I32(0)
    consume_phase = _C317I32(0)
    for c in _c317_cutlass.range(nst - 1, unroll=1):
      slot = consume_slot
      _c317_wait(bars + slot, consume_phase)
      sb = stages + slot * 32768
      _c317_wg.fence()
      for k in _c317_cutlass.range_constexpr(4):
        xdesc = _c317_desc_sw128(sb + 16384 + 32 * k)
        _c317_mma_f32(acc0, _c317_desc_sw128(sb + 32 * k), xdesc, 128)
        _c317_mma_f32(acc1, _c317_desc_sw128(sb + 8192 + 32 * k), xdesc, 128)
      _c317_wg.commit_group()
      _c317_wg.wait_group(1)
      next_stage = c + 5
      if c > 0 and next_stage < nst:
        _c317_retirement_join()
      if tid == 0 and c > 0 and next_stage < nst:
        refill_slot = next_stage % 6
        full = bars + refill_slot
        refill = stages + refill_slot * 32768
        _c317_cute.arch.mbarrier_arrive_and_expect_tx(full, tx_bytes)
        _c317_tma_w(refill, wmap, next_stage * N + feature_base, full, pol_w)
        _c317_tma_x(refill + 16384, xmap, token_base, next_stage, full, pol_x)
      consume_slot = consume_slot + 1
      if consume_slot == 6:
        consume_slot = _C317I32(0)
        consume_phase = consume_phase ^ 1

    last = nst - 1
    slot = last % 6
    _c317_wait(bars + slot, (last // 6) & 1)
    sb = stages + slot * 32768
    _c317_wg.fence()
    for k in _c317_cutlass.range_constexpr(4):
      _c317_mma_f32(acc0, _c317_desc_sw128(sb + 32 * k),
             _c317_desc_sw128(sb + 16384 + 32 * k), 128)
    _c317_wg.commit_group()
    for k in _c317_cutlass.range_constexpr(4):
      _c317_mma_f32(acc1, _c317_desc_sw128(sb + 8192 + 32 * k),
             _c317_desc_sw128(sb + 16384 + 32 * k), 128)
    _c317_wg.commit_group()
    _c317_wg.wait_group(1)
    _c317_join()
    flat0 = _c317_cute.make_tensor(acc0.iterator, _c317_cute.make_layout(64))
    flat1 = _c317_cute.make_tensor(acc1.iterator, _c317_cute.make_layout(64))
    qaddr0 = _C317I32((stages + ((last + 1) % 6) * 32768).toint())
    qaddr1 = _C317I32((stages + ((last + 2) % 6) * 32768).toint())
    qa0 = qaddr0 + (((lane & 7) + 8 * (lane >> 4)) * 72 + 16 * warp + 8 * ((lane >> 3) & 1)) * 2
    for j in _c317_cutlass.range_constexpr(0, 16, 2):
      _c317_stsm(qa0 + 8 * j * 72 * 2,
            flat0[4*j], flat0[4*j+1], flat0[4*j+2], flat0[4*j+3],
            flat0[4*j+4], flat0[4*j+5], flat0[4*j+6], flat0[4*j+7])
    _c317_join()
    first_token = tid >> 3
    row_group = (tid & 7) * 8
    token_end = _C317I32(128)
    if M - token_base < 128:
      token_end = M - token_base
    read_addr = qaddr0 + (first_token * 72 + row_group) * 2
    write_addr = _C317I64(out.toint()) + (
      _C317I64(token_base + first_token) * N + feature_base + row_group) * 2
    write_step = _C317I64(N) * 32
    for tk in _c317_cutlass.range(first_token, token_end, 16, unroll=4):
      _c317_output_vector(read_addr, write_addr)
      read_addr += 16 * 72 * 2
      write_addr += write_step
    _c317_wg.wait_group(0)
    qa1 = qaddr1 + (((lane & 7) + 8 * (lane >> 4)) * 72 + 16 * warp + 8 * ((lane >> 3) & 1)) * 2
    for j in _c317_cutlass.range_constexpr(0, 16, 2):
      _c317_stsm(qa1 + 8 * j * 72 * 2,
            flat1[4*j], flat1[4*j+1], flat1[4*j+2], flat1[4*j+3],
            flat1[4*j+4], flat1[4*j+5], flat1[4*j+6], flat1[4*j+7])
    _c317_join()
    read_addr = qaddr1 + (first_token * 72 + row_group) * 2
    write_addr = _C317I64(out.toint()) + (
      _C317I64(token_base + first_token) * N + feature_base + 64 + row_group) * 2
    for tk in _c317_cutlass.range(first_token, token_end, 16, unroll=4):
      if feature_base + 64 < N:
        _c317_output_vector(read_addr, write_addr)
      read_addr += 16 * 72 * 2
      write_addr += write_step


  @_c317_cute.jit
  def _c317_u256_launch(wp: _c317_cute.Pointer, xp: _c317_cute.Pointer,
             yp: _c317_cute.Pointer, M: _C317I32, N: _C317I32,
             K: _C317I32, stream: _c317_driver.CUstream):
    wmap = _c317_make_map(
      global_address=wp.toint(), dtype=_C317BF16,
      global_dims=(64, N * (K // 64)), global_strides=(8,),
      box_dims=(64, 128), swizzle=_C317MapSwizzle.s128b,
      l2_promotion=_C317MapPromotion.l2_256b,
    )
    xmap = _c317_make_map(
      global_address=xp.toint(), dtype=_C317BF16,
      global_dims=(64, M, K // 64), global_strides=(K // 8, 8),
      box_dims=(64, 128, 1), swizzle=_C317MapSwizzle.s128b,
      l2_promotion=_C317MapPromotion.l2_256b,
    )
    _c317_u256_kernel(wmap, xmap, yp, M, N, K).launch(
      grid=(2 * ((N + 127) // 128), 1, 1), block=(128, 1, 1),
      smem=198656, stream=stream,
    )


  _c317_parent_prepare = prepare
  _c317_parent_kernel = kernel_fn


  def prepare(weights):
    state = _c317_parent_prepare(weights)
    w = state["w"].get("unpooler")
    if (w is not None and w.ndim == 2 and int(w.shape[0]) > 0
        and int(w.shape[0]) % 64 == 0 and int(w.shape[1]) > 0
        and int(w.shape[1]) % 64 == 0 and ("unpooler", 64, 1) in state["wg4"]):
      ptr = _c317_runtime.nullptr(_C317BF16, _c317_cutlass.AddressSpace.gmem, assumed_align=16)
      options = "--gpu-arch=sm_90a"
      state["c317_u256"] = _c317_cute.compile(
        _c317_u256_launch, ptr, ptr, ptr, _C317I32(256),
        _C317I32(int(w.shape[0])), _C317I32(int(w.shape[1])),
        _c317_driver.CUstream(0), options=options,
      )
    return state


  def kernel_fn(data, state):
    config = data["config"]
    layer = config["layer"]
    x = data["x"]
    n = int(config["n"])
    if (x.ndim == 2 and layer == "unpooler" and 129 <= int(x.shape[0]) <= 256
        and "c317_u256" in state):
      w = state["w"][layer]
      wp = state["wg4"].get((layer, 64, 1))
      m, k = int(x.shape[0]), int(x.shape[1])
      if (wp is not None and n == int(w.shape[0]) and n > 0 and n % 64 == 0
          and k == int(w.shape[1]) and k > 0 and k % 64 == 0
          and x.is_contiguous() and x.storage_offset() % 8 == 0):
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        make_ptr = _c317_runtime.make_ptr
        space = _c317_cutlass.AddressSpace.gmem
        state["c317_u256"](
          make_ptr(_C317BF16, wp.data_ptr(), space, assumed_align=16),
          make_ptr(_C317BF16, x.data_ptr(), space, assumed_align=16),
          make_ptr(_C317BF16, y.data_ptr(), space, assumed_align=16),
          _C317I32(m), _C317I32(n), _C317I32(k),
          _c317_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        return y
    return _c317_parent_kernel(data, state)

_a173_parent_prepare = prepare

def prepare(weights):
  state = _a173_parent_prepare(weights)
  state["a173_o8_footers"] = None
  e = state["wgc"].get("o")
  n, k = state["w"]["o"].shape
  if e is not None and n > 0 and n % 64 == 0 and 0 < k <= 1280 and k % 64 == 0:
    records = e["wc"].view(-1, n // 64, 24704)
    state["a173_o8_footers"] = records[:, :, 24576:].permute(1, 0, 2).contiguous().view(-1)
  return state

_g105_parent_prepare = prepare

def prepare(weights):
  state = _g105_parent_prepare(weights)
  add = state["d22_components"]
  if add["skbq_byte_index"] is not None:
    ws, luta, lutb = add["skbq_byte_index"]
    n, k = state["w"]["qkv_gate"].shape
    units = ws.view(k // 512, n // 18, 16, 864)
    main, extra = units[..., :768].contiguous(), units[..., 768:].transpose(0, 1).contiguous()
    assert torch.equal(torch.cat([main, extra.transpose(0, 1)], 3), units)
    add["skbq_byte_index"] = (torch.cat([ws, main.view(-1), extra.view(-1)]), luta, lutb)
  return state

_g107_parent_prepare = prepare

def prepare(weights):
  state = _g107_parent_prepare(weights)
  packed = state.get("g004_balanced")
  if packed is not None:
    rec = packed["wc"].view(torch.uint8).view(-1, 24704)
    f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
    fx = f[..., 0]
    r, kl = (fx >> 16) & 63, fx & 0xFFFF
    x = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
    f[..., 0] = torch.where(fx >= 0, x | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
    rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
  return state

def _g022_repack(ws, esc, Ec, N, K):
  T, B = K // 512, N // 32
  s = ws.view(torch.int32).view(T, B, 16, 2, 192).clone()
  s[:, :, 1::2] = s[torch.arange(T, device=ws.device) ^ 1, :, 1::2]
  w = torch.arange(16, device=ws.device).view(16, 1, 1)
  u = torch.arange(2, device=ws.device).view(1, 2, 1)
  l = torch.arange(32, device=ws.device).view(1, 1, 32)
  wk, rb, lane = 8 * u + l // 4, w // 8, 4 * ((2 * w) % 8) + l % 4
  shift = (((w // 4) & 1) * 16).unsqueeze(-1)
  parts = []
  for begin, width in ((0, 4), (128, 2)):
    v = s[..., begin:begin + 32 * width].view(T, B, 16, 2, 32, width)
    a = v[:, :, wk, rb, lane].to(torch.int64)
    b = v[:, :, wk, rb, lane + 4].to(torch.int64)
    if width == 4:
      z = ((a >> shift) & 65535) | (((b >> shift) & 65535) << 16)
    else:
      a, b = a & 0xffffffff, b & 0xffffffff
      a = ((a >> shift) | (a << (32 - shift))) & 0x0008fff7
      b = ((b >> shift) | (b << (32 - shift))) & 0x0008fff7
      z = a | (b << 16) | (b >> 16)
    parts.append(z.to(torch.int32).reshape(T, B, 16, 2, 32 * width))
  out = torch.cat(parts, dim=-1).contiguous().view(torch.uint8).reshape(-1)
  corr = esc.view(B, Ec, 16, 2, 2).permute(0, 2, 1, 3, 4).contiguous().view(-1)
  return out, corr

_g025_prepare = prepare

def prepare(weights):
  state = _g025_prepare(weights)
  state["g022_p1"] = None
  r = state.get("f124_p1")
  if r is not None:
    esc, rounds = state["d38_components"]["skb"]
    n, k = state["w"]["pooler"].shape
    ws, corr = _g022_repack(r[0], esc, rounds, n, k)
    state["g022_p1"] = (ws, corr, rounds, r[1])
  return state

_g025_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  r = state.get("g022_p1")
  if r is not None and cfg["layer"] == "pooler" and x.ndim == 2 and x.shape[0] == 1:
    w, n = state["w"]["pooler"], cfg["n"]
    k = x.shape[1]
    if (n == w.shape[0] and k == w.shape[1] and n % 32 == 0 and 0 < k <= 40960 and k % 2048 == 0
        and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.device == w.device
        and x.is_contiguous() and x.storage_offset() % 8 == 0):
      ws, esc, rounds, base4 = r
      return _b37_native_views()["c54aux"].g022_skb_gemm(ws, esc, x, n, rounds, base4, 0xffffffff, 2, 1)
  return _g025_kernel(data, state)

_g109_parent_prepare = prepare

def prepare(weights):
  state = _g109_parent_prepare(weights)
  for packed in state.get("wgc_bi", {}).values():
    rec = packed["wc"].view(torch.uint8).view(-1, 24704)
    f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
    fx = f[..., 0]
    r, kl = (fx >> 16) & 63, fx & 0xFFFF
    x = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
    f[..., 0] = torch.where(fx >= 0, x | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
    rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
  return state

_a180_parent_prepare = prepare

def prepare(weights):
  state = _a180_parent_prepare(weights)
  packed = state.get("a167_balanced")
  if packed is not None:
    rec = packed["wc"].view(torch.uint8).view(-1, 24704)
    f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
    fx = f[..., 0]
    r, kl = (fx >> 16) & 63, fx & 0xFFFF
    x = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
    f[..., 0] = torch.where(fx >= 0, x | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
    rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
  return state

if _C275_OK:
  @_c275_cute.kernel
  def _c338_ou_width16_kernel(wmap: _C275GridConstant[_C275TensorMap],
             xmap: _C275GridConstant[_C275TensorMap],
             out: _c275_cute.Pointer, M: _C275I32,
             N: _C275I32, K: _C275I32, T: _c275_cutlass.Constexpr,
             SLOT: _c275_cutlass.Constexpr, ST: _c275_cutlass.Constexpr,
             SMEM: _c275_cutlass.Constexpr):
    tid, _, _ = _c275_cute.arch.thread_idx()
    tile, _, _ = _c275_cute.arch.block_idx()
    warp = tid // 32
    lane = tid % 32
    grid = N // 64
    nst = K // 64
    tx_bytes = 8192 + M * 128
    allocator = _C275SmemAllocator()
    smem = allocator.allocate(SMEM, byte_alignment=1024)
    bars = _c275_cute.recast_ptr(smem, dtype=_C275U64)
    stages = smem + 1024
    if tid == 0:
      _c275_cute.arch.mbarrier_init(bars, 1)
      _c275_cute.arch.mbarrier_init_fence()
      stage0_w_policy = _c275_cache_policy(False)
      stage0_x_policy = _c275_cache_policy(True)
      if nst > 0:
        _c275_cute.arch.mbarrier_arrive_and_expect_tx(bars, tx_bytes)
        _c275_tma_w(stages, wmap, tile * 64, bars, stage0_w_policy)
        _c275_tma_x(stages + 8192, xmap, 0, bars, stage0_x_policy)
      for i in _c275_cutlass.range_constexpr(1, ST):
        _c275_cute.arch.mbarrier_init(bars + i, 1)
      _c275_cute.arch.mbarrier_init_fence()
    _c275_cute.arch.sync_threads()

    pol_w = _C275I64(0)
    pol_x = _C275I64(0)
    if tid == 0:
      pol_w = _c275_cache_policy(False)
      pol_x = _c275_cache_policy(True)
      prime_end = _C275I32(ST)
      if nst < ST:
        prime_end = nst
      for c in _c275_cutlass.range(1, prime_end, unroll=1):
        full = bars + c
        sb = stages + c * SLOT
        _c275_cute.arch.mbarrier_arrive_and_expect_tx(full, tx_bytes)
        _c275_tma_w(sb, wmap, (c * grid + tile) * 64, full, pol_w)
        _c275_tma_x(sb + 8192, xmap, c, full, pol_x)

    op = _c275_wg.MmaF16BF16Op(
      _C275BF16, _C275F32, (64, T, 16),
      _c275_wg.OperandSource.SMEM,
      _c275_wg.OperandMajorMode.K, _c275_wg.OperandMajorMode.K,
    )
    mma = _c275_cute.make_tiled_mma(op)
    thr_mma = mma.get_slice(0)
    c_partition = thr_mma.partition_C(_c275_cute.make_identity_tensor((64, T)))
    acc = _c275_cute.make_rmem_tensor(c_partition.shape, _C275F32)
    acc.fill(0.0)
    for c in _c275_cutlass.range(nst, unroll=1):
      slot = c % ST
      _c275_wait(bars + slot, (c // ST) & 1)
      sb = stages + slot * SLOT
      _c275_wg.fence()
      for k in _c275_cutlass.range_constexpr(4):
        _c275_mma_f32(acc, _c275_desc_sw128(sb + 32 * k),
               _c275_desc_sw128(sb + 8192 + 32 * k), T)
      _c275_wg.commit_group()
      _c275_wg.wait_group(1)
      next_stage = c + (ST - 1)
      if c > 0 and next_stage < nst:
        _c275_retirement_join()
      if tid == 0 and c > 0 and next_stage < nst:
        refill_slot = next_stage % ST
        full = bars + refill_slot
        refill = stages + refill_slot * SLOT
        _c275_cute.arch.mbarrier_arrive_and_expect_tx(full, tx_bytes)
        _c275_tma_w(refill, wmap, (next_stage * grid + tile) * 64, full, pol_w)
        _c275_tma_x(refill + 8192, xmap, next_stage, full, pol_x)

    last = nst - 1
    _c275_wg.wait_group(0)
    _c275_join()
    flat_acc = _c275_cute.make_tensor(acc.iterator, _c275_cute.make_layout(T // 2))
    qaddr = _C275I32((stages + ((last + 1) % ST) * SLOT).toint())
    qa = qaddr + (((lane & 7) + 8 * (lane >> 4)) * 72 + 16 * warp + 8 * ((lane >> 3) & 1)) * 2
    for j in _c275_cutlass.range_constexpr(0, 16, 2):
      _c275_stsm(qa + 8 * j * 72 * 2,
            flat_acc[4*j], flat_acc[4*j+1], flat_acc[4*j+2], flat_acc[4*j+3],
            flat_acc[4*j+4], flat_acc[4*j+5], flat_acc[4*j+6], flat_acc[4*j+7])
    _c275_join()
    first_token = tid >> 3
    row_group = (tid & 7) * 8
    read_addr = qaddr + (first_token * 72 + row_group) * 2
    write_addr = _C275I64(out.toint()) + (_C275I64(first_token) * N + tile * 64 + row_group) * 2
    write_step = _C275I64(N) * 32
    for tk in _c275_cutlass.range(first_token, 128, 16, unroll=4):
      _c275_output_vector(read_addr, write_addr)
      read_addr += 16 * 72 * 2
      write_addr += write_step
    for j in _c275_cutlass.range_constexpr(16, T // 8, 2):
      _c275_stsm(qa + 8 * j * 72 * 2,
            flat_acc[4*j], flat_acc[4*j+1], flat_acc[4*j+2], flat_acc[4*j+3],
            flat_acc[4*j+4], flat_acc[4*j+5], flat_acc[4*j+6], flat_acc[4*j+7])
    _c275_join()
    high_token = first_token + 128
    read_addr = qaddr + (high_token * 72 + row_group) * 2
    write_addr = _C275I64(out.toint()) + (_C275I64(high_token) * N + tile * 64 + row_group) * 2
    for tk in _c275_cutlass.range(high_token, M, 16, unroll=4):
      _c275_output_vector(read_addr, write_addr)
      read_addr += 16 * 72 * 2
      write_addr += write_step

  @_c275_cute.jit
  def _c338_ou_width16_launch(wp: _c275_cute.Pointer, xp: _c275_cute.Pointer,
             yp: _c275_cute.Pointer, M: _C275I32, N: _C275I32,
             K: _C275I32, T: _c275_cutlass.Constexpr, SLOT: _c275_cutlass.Constexpr,
             ST: _c275_cutlass.Constexpr, SMEM: _c275_cutlass.Constexpr,
             stream: _c275_driver.CUstream):
    wmap = _c275_make_map(
      global_address=wp.toint(), dtype=_C275BF16,
      global_dims=(64, N * (K // 64)), global_strides=(8,),
      box_dims=(64, 64), swizzle=_C275MapSwizzle.s128b,
      l2_promotion=_C275MapPromotion.l2_256b,
    )
    xmap = _c275_make_map(
      global_address=xp.toint(), dtype=_C275BF16,
      global_dims=(64, M, K // 64), global_strides=(K // 8, 8),
      box_dims=(64, M, 1), swizzle=_C275MapSwizzle.s128b,
      l2_promotion=_C275MapPromotion.l2_256b,
    )
    _c338_ou_width16_kernel(wmap, xmap, yp, M, N, K, T, SLOT, ST, SMEM).launch(
      grid=(N // 64, 1, 1), block=(128, 1, 1), smem=SMEM, stream=stream,
    )

  _c338_parent_prepare = prepare
  _c338_parent_kernel = kernel_fn

  def prepare(weights):
    state = _c338_parent_prepare(weights)
    eligible = []
    for layer in ("o", "unpooler"):
      w = state["w"].get(layer)
      if (w is not None and w.ndim == 2 and int(w.shape[0]) > 0
          and int(w.shape[0]) % 64 == 0 and int(w.shape[1]) > 0
          and int(w.shape[1]) % 64 == 0 and (layer, 64, 1) in state["wg4"]):
        eligible.append((layer, int(w.shape[0]), int(w.shape[1])))
    if eligible:
      ptr = _c275_runtime.nullptr(_C275BF16, _c275_cutlass.AddressSpace.gmem, assumed_align=16)
      options = "--gpu-arch=sm_90a"
      state["c338_ou_width16"] = {}
      for width, compact in ((144, False), (160, False), (176, False),
                 (192, False), (208, False), (224, False), (240, False),
                 (144, True), (160, True)):
        slot_bytes = 8192 + 128 * width if compact else 40960
        stages = 8 if compact else 5
        shared = 1024 + stages * slot_bytes if compact else 215040
        state["c338_ou_width16"][(width, compact)] = _c275_cute.compile(
          _c338_ou_width16_launch, ptr, ptr, ptr, _C275I32(width),
          _C275I32(eligible[0][1]), _C275I32(eligible[0][2]), width, slot_bytes, stages, shared,
          _c275_driver.CUstream(0), options=options,
        )
    return state

  def kernel_fn(data, state):
    config = data["config"]
    layer = config["layer"]
    x = data["x"]
    n = int(config["n"])
    if (x.ndim == 2 and layer in ("o", "unpooler") and 129 <= int(x.shape[0]) <= 240
        and "c338_ou_width16" in state):
      w = state["w"][layer]
      wp = state["wg4"].get((layer, 64, 1))
      m, k = int(x.shape[0]), int(x.shape[1])
      if (wp is not None and n == int(w.shape[0]) and n > 0 and n % 64 == 0
          and k == int(w.shape[1]) and k > 0 and k % 64 == 0
          and x.is_contiguous() and x.storage_offset() % 8 == 0):
        y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        make_ptr = _c275_runtime.make_ptr
        space = _c275_cutlass.AddressSpace.gmem
        state["c338_ou_width16"][(16 * ((m + 15) // 16), layer == "unpooler" and m <= 160)](
          make_ptr(_C275BF16, wp.data_ptr(), space, assumed_align=16),
          make_ptr(_C275BF16, x.data_ptr(), space, assumed_align=16),
          make_ptr(_C275BF16, y.data_ptr(), space, assumed_align=16),
          _C275I32(m), _C275I32(n), _C275I32(k),
          _c275_driver.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
        )
        return y
    return _c338_parent_kernel(data, state)

_H_O_MODES = {16: 3, 32: 3}

_h_o_parent_prepare, _h_o_parent_kernel = prepare, kernel_fn

def prepare(weights):
  state = _h_o_parent_prepare(weights)
  state["h_o_mid_packets"] = {}
  state["h_o_mid_byte"] = None
  e, w = state.get("wgc", {}).get("o"), state["w"].get("o")
  if e is None or w is None or w.ndim != 2 or w.dtype != torch.bfloat16 or not w.is_cuda:
    return state
  n, k = w.shape
  wc = e["wc"]
  if (n <= 0 or n % 64 or not 0 < k <= 1280 or k % 64 or int(e["lutb"]) == 0xffffffff
      or wc.dtype != torch.uint8 or wc.device != w.device or not wc.is_contiguous()
      or wc.data_ptr() % 16 or wc.numel() != ((k + 255) // 256) * (n // 64) * 24704):
    return state
  state["h_o_mid_packets"][0] = wc
  for ncw in sorted(set(_H_O_MODES.values()) - {0}):
    packed = wc.clone()
    rec = packed.view(-1, 24704)
    f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
    fx = f[..., 0]
    r, kl = (fx >> 16) & 63, fx & 65535
    owner = (r >> 4) % 2 if ncw == 2 else r % 3
    cd = ((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8
    code = (cd << 16) | (owner << 14) | ((kl >> 6) << 7) | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1)
    f[..., 0] = torch.where(fx >= 0, code, fx)
    rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
    state["h_o_mid_packets"][ncw] = packed
  byte = _wgc70_repack({**e, "wc": state["h_o_mid_packets"][3]}, 4, 64, 16)
  if int(byte["lutb"]) == 0xffffffff:
    state["h_o_mid_byte"] = byte
  return state

_f178p_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  if cfg["layer"] == "router" and x.ndim == 2 and 5 <= x.shape[0] <= 8:
    extra, own = state.get("d229_router_n8_padded_stage"), state.get("a169_router_independent_zero")
    if extra is not None and own is not None and isinstance(extra.get("ext"), _A169RouterAdapter):
      n = cfg["n"]
      if (n > 0 and x.shape[1] > 0 and n == state["w"]["router"].shape[0]
          and x.shape[1] == state["w"]["router"].shape[1]
          and x.is_contiguous() and x.storage_offset() % 8 == 0
          and state["router_folded"] is not None
          and n % 32 == 0 and 128 % (n // 32) == 0 and x.shape[1] % (128 * (128 // (n // 32))) == 0):
        return extra["ext"].native.r8_independent_zero(extra["packed"], x, own["cnt"], n, 2, 4)
  return _f178p_parent_kernel(data, state)

def _f178q_copy(v, memo):
  if isinstance(v, torch.Tensor):
    if id(v) not in memo:
      memo[id(v)] = v.clone()
    return memo[id(v)]
  if isinstance(v, dict):
    return {k: _f178q_copy(x, memo) for k, x in v.items()}
  if isinstance(v, list):
    return [_f178q_copy(x, memo) for x in v]
  if isinstance(v, tuple):
    items = [_f178q_copy(x, memo) for x in v]
    return type(v)(*items) if hasattr(v, "_fields") else tuple(items)
  return v

class _F178qState(dict):
  def __deepcopy__(self, memo):
    return _F178qState({k: _f178q_copy(v, memo) for k, v in self.items()})

_f178q_parent_prepare = prepare

def prepare(weights):
  return _F178qState(_f178q_parent_prepare(weights))

_f184_parent_prepare = prepare

def prepare(weights):
  import concurrent.futures
  builders = (_b37_native_views, _b176_streamk_ext, _p128_packed_transient_ext, _q128_packed_transient_ext)
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(builders)) as pool:
    for future in [pool.submit(build) for build in builders]:
      future.result()
  return _f184_parent_prepare(weights)

_a185_parent_prepare = prepare

def prepare(weights):
  state = _a185_parent_prepare(weights)
  state["a185_pooler"] = None
  original = state["wgc"].get("pooler")
  config = WGC_CFG.get("pooler")
  if original is not None and config is not None and tuple(config[1:]) == (2, 4, 64, 16):
    packed = dict(original)
    packed["wc"] = original["wc"].clone()
    packed = _wgc70_repack(packed, 4, 64, 16)
    rec = packed["wc"].view(torch.uint8).view(-1, 24704)
    f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
    fx = f[..., 0]
    r, kl = (fx >> 16) & 63, fx & 0xFFFF
    x = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
    f[..., 0] = torch.where(fx >= 0, x | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
    rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
    state["a185_pooler"] = packed
  return state

_a187_parent_prepare = prepare

def prepare(weights):
  state = _a187_parent_prepare(weights)
  state["a187_o8"] = None
  footers = state.get("a173_o8_footers")
  if footers is not None:
    state["a187_o8"] = _wgc70_repack(state["wgc"]["o"], 4, 64, 16)
    f = footers.view(torch.int32).view(-1, 16, 2).long()
    fx = f[..., 0]
    r, kl = (fx >> 16) & 63, fx & 0xFFFF
    x = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
    f[..., 0] = torch.where(fx >= 0, x | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
    state["a173_o8_footers"] = f.to(torch.int32).view(torch.uint8).view(-1)
  return state

_d312o_parent_prepare = prepare

def prepare(weights):
  state = _d312o_parent_prepare(weights)
  state["d312o_o1"] = None
  e = state["wgc"].get("o")
  if e is not None and tuple(state["w"]["o"].shape) == (8192, 1024):
    recoded = _wgc70_repack(e, 4, 64, 16)
    if recoded is not e and recoded["lutb"] == _wgc70_mode:
      state["d312o_o1"] = recoded
  return state

def _d386o_pack_from_d312(wc):
  records = wc.view(4, 128, 24704)
  payload = records[:, :, :24576].view(4, 128, 4, 4, 1536)
  packed = torch.empty_like(wc)
  first = packed[:3162112].view(128, 24704)
  first[:, :24576].view(128, 4, 4, 1536).copy_(payload[0].permute(0, 2, 1, 3))
  first[:, 24576:].copy_(records[0, :, 24576:])
  tail = packed[3162112:].view(128, 74112)
  tail[:, :73728].view(128, 4, 3, 4, 1536).copy_(payload[1:].permute(1, 3, 0, 2, 4))
  tail[:, 73728:].view(128, 3, 128).copy_(records[1:, :, 24576:].permute(1, 0, 2))
  return packed

_d316o_parent_prepare = prepare

def prepare(weights):
  state = _d316o_parent_prepare(weights)
  state["d316o_o1"] = None
  e = state.get("d312o_o1")
  if e is not None and state.get("d300_o1_footers") is not None:
    wc = e["wc"]
    packed = _d386o_pack_from_d312(wc)
    private = dict(e)
    private["wc"] = packed
    state["d316o_o1"] = private
  return state

def _d321r_select_interval(minima, maxima):
  bounds = [(lo, hi) for lows, highs in zip(minima, maxima)
       for lo, hi in zip(lows, highs)]
  best_base, best_count = 0, -1
  for base in range(121):
    count = sum(base <= lo and hi <= base + 7 for lo, hi in bounds)
    if count > best_count:
      best_base, best_count = base, count
  return best_base

def _d321r_pack(original):
  raw = original.contiguous()
  high7 = ((raw.view(torch.int32) >> 24) & 127).reshape(256, 16, 512)
  minima = high7.amin(dim=2).cpu().tolist()
  maxima = high7.amax(dim=2).cpu().tolist()
  base = _d321r_select_interval(minima, maxima)
  admitted = [[base <= lo and hi <= base + 7 for lo, hi in zip(lows, highs)]
        for lows, highs in zip(minima, maxima)]
  masks = tuple(sum(int(flag) << warp for warp, flag in enumerate(row)) for row in admitted)
  eligible = torch.tensor(admitted, dtype=torch.bool, device=raw.device).reshape(4096, 1)
  words = (raw.view(torch.int32).to(torch.int64) & 0xffffffff)
  words = words.reshape(256, 16, 4, 32, 4).permute(0, 1, 3, 2, 4).reshape(4096, 32, 16)
  low_pairs = (words[..., 0::2] & 0xffff) | ((words[..., 1::2] & 0xffff) << 16)
  middle = (words >> 16) & 255
  middle_words = sum(middle[..., byte::4] << (8 * byte) for byte in range(4))
  selectors = torch.zeros((4096, 32, 2), dtype=torch.int64, device=raw.device)
  for index, (code_shift, sign_shift) in enumerate(zip(
      (0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3))):
    value = words[..., index::8]
    selectors |= ((((value >> 24) & 127) - base) & 7) << code_shift
    selectors |= ((value >> 31) & 1) << sign_shift
  prefix = torch.cat((low_pairs[..., :4].reshape(4096, 128),
            low_pairs[..., 4:].reshape(4096, 128),
            middle_words.reshape(4096, 128),
            selectors.reshape(4096, 64)), dim=1).to(torch.int32)
  packed = raw.view(torch.int32).reshape(4096, 512).clone()
  packed[:, :448] = torch.where(eligible, prefix, packed[:, :448])
  return {"packed": packed, "masks": masks, "base_word": base * 0x01010101}

_d321r_parent_prepare = prepare

_d321r_parent_kernel = kernel_fn

def prepare(weights):
  state = _d321r_parent_prepare(weights)
  state["d321r"] = None
  state["d321r_ext"] = None
  w = state["w"]["router"]
  if state["thin_row1_enabled"] and tuple(w.shape) == (256, 8192):
    state["d321r"] = _d321r_pack(w)
    state["d321r_ext"] = _c54_aux_ext()
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  if cfg["layer"] == "router" and cfg["n"] == 256:
    e = state.get("d321r")
    w = state["w"]["router"]
    if (e is not None and x.ndim == 2 and tuple(x.shape) == (1, 8192)
        and x.is_cuda and x.dtype == torch.bfloat16 and x.device == w.device
        and x.is_contiguous() and x.storage_offset() % 8 == 0
        and x.data_ptr() % 16 == 0):
      return state["d321r_ext"].d321r_router_exact_fp32_28bit_gemm(
        e["packed"], x, e["masks"], e["base_word"])
  return _d321r_parent_kernel(data, state)

_h030p, _h030k = prepare, kernel_fn

def prepare(weights):
  s = _h030p(weights)
  w, (n, k) = s["wg5"].get("pooler"), s["w"]["pooler"].shape
  s["h030"] = None if w is None else w.view(n // 64, k // 64, 4096).transpose(0, 1).contiguous().view(-1)
  return s

def kernel_fn(data, state):
  x, c, w = data["x"], data["config"], state["w"]["pooler"]
  if (c["layer"] == "pooler" and state.get("h030") is not None and x.ndim == 2 and x.shape[0] == 256 and x.shape[1] >= 896
      and x.dtype == w.dtype == torch.bfloat16 and x.device == w.device and x.is_contiguous()
      and x.storage_offset() % 8 == 0 and c["n"] == w.shape[0] and x.shape[1] == w.shape[1]):
    return state["wg5_rank_add_ext"].wg5_gemm(state["h030"], x, state["wg5_ws"], c["n"], 64, 2, 1)
  return _h030k(data, state)

_d332r_parent_prepare = prepare

_d332r_parent_kernel = kernel_fn

def prepare(weights):
  state = _d332r_parent_prepare(weights)
  state["d332r_router_mid_sharded_epoch"] = None
  extra = state.get("d209_router_mid_stage_major_w")
  if extra is not None:
    state["d332r_router_mid_sharded_epoch"] = {
      "epochs": torch.zeros(129, dtype=torch.int32, device=extra["packed"].device),
      "ext": _b37_native_views()["d332r"],
    }
    torch.cuda.synchronize(extra["packed"].device)
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  m = x.shape[0]
  extra = state.get("d209_router_mid_stage_major_w")
  own = state.get("d332r_router_mid_sharded_epoch")
  if (layer == "router" and extra is not None and own is not None and 9 <= m <= 32
      and n > 0 and x.shape[1] > 0
      and n == state["w"]["router"].shape[0]
      and x.shape[1] == state["w"]["router"].shape[1]
      and x.is_contiguous() and x.storage_offset() % 8 == 0
      and state["router_folded"] is not None
      and n % 32 == 0 and 128 % (n // 32) == 0):
    splits = 128 // (n // 32)
    if x.shape[1] % (128 * splits) == 0:
      return own["ext"].d332r_router_mid_sharded_epoch(
        extra["packed"], x, own["epochs"], n, 2, 4)
  return _d332r_parent_kernel(data, state)

_a212_prepare = prepare

def prepare(weights):
  state = _a212_prepare(weights)
  own = state.get("a169_router_independent_zero")
  if own is not None:
    own["cnt"] = torch.zeros(129, dtype=torch.int32, device=own["cnt"].device)
    state["d229_router_n8_padded_stage"]["ext"].counter = own["cnt"]
  return state

_d362r_parent_prepare = prepare

_d362r_parent_kernel = kernel_fn

def prepare(weights):
  state = _d362r_parent_prepare(weights)
  state["d362r_router128_shared_alignment"] = (
    _b37_native_views()["d362r"] if state.get("d173_router_tma_sum") is not None else None)
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  layer, n = cfg["layer"], cfg["n"]
  m = x.shape[0]
  extra = state.get("d173_router_tma_sum")
  owner = state.get("d362r_router128_shared_alignment")
  if (layer == "router" and extra is not None and owner is not None and 65 <= m <= 128
      and n > 0 and x.shape[1] > 0
      and n == state["w"]["router"].shape[0]
      and x.shape[1] == state["w"]["router"].shape[1]
      and x.is_contiguous() and x.storage_offset() % 8 == 0
      and state["router_folded"] is not None
      and n % 32 == 0 and 128 % (n // 32) == 0):
    splits = 128 // (n // 32)
    if x.shape[1] % (128 * splits) == 0:
      return owner.d173_router_tma_sum(
        extra["packed"], x, state["folded_cnt"], n, 1, 8)
  return _d362r_parent_kernel(data, state)

_FBLS_OVCAPS = (896, 1024, 1152)

def _fbls_hole_fill(n0, n1, n2, n3):
  """Spare bits (4k + 2) of n0, n1, n2 such that ((n1 >> 1) + (n0 >> 2) + (n2 << 1)) mod 2^32 has n3's info bits."""
  p, q, r = n0.clone(), n1.clone(), n2.clone()
  carry = torch.zeros_like(p)

  def bit(v, i):
    return (v >> i) & 1 if 0 <= i <= 31 else torch.zeros_like(v)

  for j in range(32):
    a, b, c = bit(p, j + 2), bit(q, j + 1), bit(r, j - 1)
    want = bit(n3, j)
    if j % 4 == 0:
      a = (want ^ b ^ c ^ carry) & 1
      p = p | (a << (j + 2))
    elif j % 4 == 1:
      b = (want ^ a ^ c ^ carry) & 1
      q = q | (b << (j + 1))
    elif j % 4 == 3:
      c = (want ^ a ^ b ^ carry) & 1
      r = r | (c << (j - 1))
    carry = (a + b + c + carry) >> 1
  return p, q, r

def _fbls_stages(ws, n, base):
  """G022's P1 stream [T][N / 32][16 warps][2 units][768 B] -> (B-ls stages, ovcap, narrow base4) or None."""
  T, B, L = 16, n // 32, 32
  u = ws.view(torch.uint8).view(T, B, 16, 2, 768)
  nib = u[..., 512:].contiguous().view(torch.int32).view(T, B, 16, 2, L, 2).to(torch.int64) & 0xFFFFFFFF
  w = torch.stack([nib[:, :, :, 0, :, 0], nib[:, :, :, 0, :, 1], nib[:, :, :, 1, :, 0], nib[:, :, :, 1, :, 1]], -1)
  idx = torch.stack([(w >> s) & 7 for s in _D167_BYTE_SEL], -1)
  sg = torch.stack([(w >> s) & 1 for s in _D167_BYTE_SIGN], -1)
  fits = [((idx >= d) & (idx < d + 4)).all(-1).all(-1) for d in range(5)]
  d = max(range(len(fits)), key=lambda i: int(fits[i].sum()))
  narrow = fits[d]
  nidx = (idx - d).clamp(0, 3)
  nw = torch.zeros_like(w)
  for j in range(8):
    nw |= (nidx[..., j] << _D167_BYTE_SEL[j]) | (sg[..., j] << _D167_BYTE_SIGN[j])
  p, q, r = _fbls_hole_fill(nw[..., 0], nw[..., 1], nw[..., 2], nw[..., 3])
  p, q, r = torch.where(narrow, p, w[..., 0]), torch.where(narrow, q, w[..., 1]), torch.where(narrow, r, w[..., 2])
  wide = ~narrow
  mask = (wide.to(torch.int64) << torch.arange(L, device=ws.device)).sum(-1)
  nwide = wide.sum(-1)
  off = 4 * (torch.cumsum(nwide, -1) - nwide)
  need = int((4 * nwide.sum(-1)).max())
  ovcap = next((c for c in _FBLS_OVCAPS if c >= need), None)
  if ovcap is None:
    return None
  i32 = lambda v: torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).contiguous().view(torch.uint8)
  stage = 128 + 16 * 1408 + ovcap
  out = torch.zeros(T, B, stage, dtype=torch.uint8, device=ws.device)
  out[..., :128] = i32(torch.stack([mask, off], -1)).view(T, B, 128)
  fx = torch.zeros(T, B, 16, 1408, dtype=torch.uint8, device=ws.device)
  fx[..., 0:512] = u[:, :, :, 0, :512]
  fx[..., 512:1024] = u[:, :, :, 1, :512]
  fx[..., 1024:1280] = i32(torch.stack([p, q], -1)).view(T, B, 16, 256)
  fx[..., 1280:1408] = i32(r).view(T, B, 16, 128)
  out[..., 128:128 + 16 * 1408] = fx.view(T, B, 16 * 1408)
  rank = (off // 4).unsqueeze(-1) + torch.cumsum(wide.to(torch.int64), -1) - wide.to(torch.int64)
  cap = ovcap // 4
  ov = torch.zeros(T * B, cap + 1, dtype=torch.int64, device=ws.device)
  ov.scatter_(1, torch.where(wide, rank, cap).view(T * B, -1), torch.where(wide, w[..., 3], 0).view(T * B, -1))
  out[..., 128 + 16 * 1408:] = i32(ov[:, :cap]).view(T, B, ovcap)
  return out.reshape(-1), ovcap, (base + d) * 0x01010101

_fbls_parent_prepare = prepare

def prepare(weights):
  state = _fbls_parent_prepare(weights)
  state["fbls_p1"] = None
  r = state.get("g022_p1")
  w = state["w"]["pooler"]
  if r is not None and w.ndim == 2 and w.shape[1] == 8192 and w.shape[0] % 32 == 0 and bool(torch.isfinite(w).all()):
    ws, esc, rounds, base4 = r
    n, base = w.shape[0], base4 & 0xFF
    b = _fbls_stages(ws, n, base) if base4 == base * 0x01010101 and base <= 120 else None
    if b is not None:
      ext = _b37_native_views()["c54aux"]
      eye = torch.eye(8192, dtype=torch.bfloat16, device=w.device)
      got = torch.cat([ext.fbls_gemm(b[0], esc, eye[j:j + 1], n, 0, base4, b[2], b[1]) for j in range(8192)])
      want = torch.cat([ext.g022_skb_gemm(ws, esc, eye[j:j + 1], n, 0, base4, 0xffffffff, 2, 1) for j in range(8192)])
      if torch.equal(got.view(torch.int16), want.view(torch.int16)):
        state["fbls_p1"] = (b[0], b[1], b[2])
      del eye, got, want
    torch.cuda.synchronize(w.device)
  return state

_fbls_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  b = state.get("fbls_p1")
  if b is not None and cfg["layer"] == "pooler" and x.ndim == 2 and x.shape[0] == 1:
    w, n = state["w"]["pooler"], cfg["n"]
    if (n == w.shape[0] and x.shape[1] == w.shape[1] == 8192 and n % 32 == 0 and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16 and x.device == w.device and x.is_contiguous() and x.storage_offset() % 8 == 0):
      _, esc, rounds, base4 = state["g022_p1"]
      return _b37_native_views()["c54aux"].fbls_gemm(b[0], esc, x, n, rounds, base4, b[2], b[1])
  return _fbls_parent_kernel(data, state)

def _z1wb_i32(v):
  v = v.to(torch.int64) & 0xFFFFFFFF
  return (v - ((v >> 31) << 32)).to(torch.int32)

def _z1wb_index(n, K, device):
  """[C, S, 16 warps, 4 tiles, 32 lanes, 4 elements] -> (row, k)."""
  C, KW = n // 8, K // 16
  S = KW // 64

  def a(m, d):
    return torch.arange(m, device=device).view([m if i == d else 1 for i in range(7)])

  c, s, w, f, g, t, e = a(C, 0), a(S, 1), a(16, 2), a(4, 3), a(8, 4), a(4, 5), a(4, 6)
  row = (8 * c + g).expand(C, S, 16, 4, 8, 4, 4).reshape(C, S, 16, 4, 32, 4)
  k = (KW * w + 64 * s + 16 * f + 4 * t + e).expand(C, S, 16, 4, 8, 4, 4).reshape(C, S, 16, 4, 32, 4)
  return row, k

def _z1wb_encode(W):
  """z1's encode_wb: Format A (low byte + sign / 3-bit slot nibble against each CTA's 8-slot window), each warp's
    escapes as (stage << 26 | row << 16 | column, W | v_dec << 16 as BF16 bits: z1_v6o's exact pair); None if the
    codec check fails. `exact` checks that every pair carries W's own bits; `gap` is the largest exponent gap."""
  dev = W.device
  n, K = W.shape
  assert n % 8 == 0 and K % 1024 == 0
  C, S = n // 8, K // 1024
  u = W.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
  row, k = _z1wb_index(n, K, dev)
  ub = u.reshape(-1)[row * K + k]
  slot = (ub >> 8) & 0x7F
  hist = torch.zeros(C, 128, dtype=torch.int64, device=dev)
  hist.scatter_add_(1, slot.reshape(C, -1), torch.ones_like(slot.reshape(C, -1)))
  cs = torch.cat([torch.zeros(C, 1, dtype=torch.int64, device=dev), hist.cumsum(1)], 1)
  bw = (cs[:, 8:129] - cs[:, 0:121]).argmax(1)
  bwv = bw.view(C, 1, 1, 1, 1, 1)
  d = slot - bwv
  esc = (d < 0) | (d > 7)
  nib = torch.where(esc, torch.zeros_like(d), ((ub >> 15) << 3) | d)
  vdec = ((((nib >> 3) << 7) | ((nib & 7) + bwv)) << 8) | (ub & 0xFF)
  if not bool(((~esc) <= (vdec == ub)).all()):
    return None

  def f32(b):
    return (b.to(torch.int32) << 16).view(torch.float32)

  pair = ub | ((vdec & 0xFFFF) << 16)
  wv, dv = f32(ub)[esc].double(), f32(vdec & 0xFFFF)[esc].double()
  exact = bool(((pair & 0xFFFF) == ub)[esc].all())
  nzw = wv != 0
  gap = int((torch.frexp(dv[nzw])[1] - torch.frexp(wv[nzw])[1]).max()) if bool(nzw.any()) else 0
  lb = ub & 0xFF
  L = lb[..., 0] | (lb[..., 1] << 8) | (lb[..., 2] << 16) | (lb[..., 3] << 24)
  nb = nib[:, :, :, 0::2] | (nib[:, :, :, 1::2] << 4)
  Cw = nb[..., 0] | (nb[..., 1] << 8) | (nb[..., 2] << 16) | (nb[..., 3] << 24)
  Lp = _z1wb_i32(L).permute(0, 1, 2, 4, 3).contiguous()
  Cp = _z1wb_i32(Cw).permute(0, 1, 2, 4, 3).contiguous()
  slab = torch.cat([Lp.reshape(C, S, 16, 128), Cp.reshape(C, S, 16, 64)], -1).contiguous()
  slab = slab.view(torch.uint8).reshape(-1)
  nz = esc.nonzero()
  nesc = int(nz.shape[0])
  cw = torch.zeros(C, 16, dtype=torch.int64, device=dev)
  if nesc:
    cw.index_put_((nz[:, 0], nz[:, 2]), torch.ones(nesc, dtype=torch.int64, device=dev), accumulate=True)
  ecw = int(cw.max()) + 1 if nesc else 1
  wpb = ((8 * ecw + 15) // 16) * 16
  parts = torch.zeros(C, 16, wpb // 8, 2, dtype=torch.int32, device=dev)
  parts[..., 0] = _z1wb_i32(torch.full_like(parts[..., 0], 63 << 26, dtype=torch.int64))
  if nesc:
    order = torch.argsort((nz[:, 0] * 16 + nz[:, 2]) * 64 + nz[:, 1], stable=True)
    nz = nz[order]
    ix = tuple(nz[:, i] for i in range(nz.shape[1]))
    wk = nz[:, 0] * 16 + nz[:, 2]
    cnt = torch.bincount(wk, minlength=C * 16)
    start = torch.zeros(C * 16, dtype=torch.int64, device=dev)
    start[1:] = torch.cumsum(cnt, 0)[:-1]
    pos = torch.arange(nesc, device=dev) - start[wk]
    kc = k[ix] - (K // 16) * nz[:, 2] - 64 * nz[:, 1]
    parts[nz[:, 0], nz[:, 2], pos, 0] = _z1wb_i32((nz[:, 1] << 26) | ((row[ix] - 8 * nz[:, 0]) << 16) | kc)
    parts[nz[:, 0], nz[:, 2], pos, 1] = _z1wb_i32(pair[ix])
  hdr = torch.zeros(C, 4, dtype=torch.int32, device=dev)
  hdr[:, 0] = _z1wb_i32(bw.to(torch.int64) * 0x01010101)
  hdr[:, 1] = torch.bincount(nz[:, 0], minlength=C).to(torch.int32) if nesc else 0
  ent = torch.cat([hdr, parts.reshape(C, -1)], 1).contiguous()
  return dict(slab=slab, entry=ent.view(torch.uint8).reshape(-1), eb=ent.shape[1] * 4, wpb=wpb, nesc=nesc,
        exact=exact, gap=gap)

_z1wb_parent_prepare = prepare

def prepare(weights):
  state = _z1wb_parent_prepare(weights)
  state["z1wb_u1x"] = None
  w = state["w"]["unpooler"]
  if (w.ndim == 2 and w.dtype == torch.bfloat16 and w.shape[0] >= 1024 and w.shape[1] == 4096
      and bool(torch.isfinite(w[:1024]).all())):
    w1 = w[:1024].contiguous()
    enc = _z1wb_encode(w1)
    if (enc is not None and enc["exact"] and enc["nesc"] <= 0.005 * w1.numel()
        and 16 * 4 * 2048 + 16 * enc["wpb"] + 16 * 64 * 4 <= 232448):
      ext = _b37_native_views()["c54aux"]
      eye = torch.eye(4096, dtype=torch.bfloat16, device=w.device)
      got = torch.cat([ext.z1wb_gemm(enc["slab"], enc["entry"], enc["eb"], enc["wpb"], eye[j:j + 1], 1024)
              for j in range(4096)])
      if torch.equal(got.float(), w1.t().float()):
        state["z1wb_u1x"] = (enc["slab"], enc["entry"], enc["eb"], enc["wpb"])
      del eye, got
    del w1, enc
    torch.cuda.synchronize(w.device)
  return state

_z1wb_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  z = state.get("z1wb_u1x")
  if (z is not None and cfg["layer"] == "unpooler" and x.ndim == 2 and x.shape[0] == 1 and cfg["n"] == 1024
      and x.shape[1] == 4096 and x.dtype == torch.bfloat16 and x.device == z[0].device and x.is_contiguous()
      and x.data_ptr() % 16 == 0):
    return _b37_native_views()["c54aux"].z1wb_gemm(z[0], z[1], z[2], z[3], x, 1024)
  return _z1wb_parent_kernel(data, state)

def _bls16_stages(wc, base):
  """The leaf's records -> (B-ls records, narrow base4) or None: _fbls_stages on their G022 form (per warp two
    units: 512 low bytes, words 0-1 / 2-3), escape slots appended. OVCAP 896 only."""
  rec = wc.view(torch.uint8).view(2048, 24704)
  pay = rec[:, :24576].view(2048, 16, 1536)
  wd = pay[..., 1024:].reshape(2048, 16, 32, 16)
  g = torch.cat([pay[..., :512], wd[..., :8].reshape(2048, 16, 256), pay[..., 512:1024],
         wd[..., 8:].reshape(2048, 16, 256)], -1)
  b = _fbls_stages(g.reshape(-1), 4096, base)
  if b is None or b[1] != 896:
    return None
  return torch.cat([b[0].view(2048, -1), rec[:, 24576:]], 1).reshape(-1), b[2]

_bls16_parent_prepare = prepare

def prepare(weights):
  state = _bls16_parent_prepare(weights)
  state["bls16_p16"] = None
  e = state.get("wgc_bi", {}).get("pooler")
  w = state["w"]["pooler"]
  if (e is not None and tuple(w.shape) == (4096, 8192) and e["wc"].numel() == 2048 * 24704
      and bool(torch.isfinite(w).all())):
    base4 = int(e["luta"])
    base = base4 & 0xFF
    b = _bls16_stages(e["wc"], base) if base4 == base * 0x01010101 and base <= 120 else None
    if b is not None:
      ext, ws = state["wgc_ext"], state["wg5_ws"]
      eye = torch.eye(8192, dtype=torch.bfloat16, device=w.device)
      got = torch.cat([ext.wgc_bls16_gemm(b[0], eye[j:j + 16], ws, 4096, base4, b[1], 896)
              for j in range(0, 8192, 16)])
      want = torch.cat([ext.wgc_gemm(e["wc"], eye[j:j + 16], ws, 4096, base4, e["lutb"], 2, 4, 64, 16)
               for j in range(0, 8192, 16)])
      if torch.equal(got.view(torch.int16), want.view(torch.int16)):
        state["bls16_p16"] = b
    torch.cuda.synchronize(w.device)
  return state

_bls16_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  b = state.get("bls16_p16")
  if (b is not None and cfg["layer"] == "pooler" and x.ndim == 2 and 9 <= x.shape[0] <= 16 and cfg["n"] == 4096
      and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.device == b[0].device and x.is_contiguous()
      and x.storage_offset() % 8 == 0):
    return state["wgc_ext"].wgc_bls16_gemm(b[0], x, state["wg5_ws"], 4096, state["wgc_bi"]["pooler"]["luta"],
                       b[1], 896)
  return _bls16_parent_kernel(data, state)

_s11_parent_prepare, _s11_parent_kernel = prepare, kernel_fn

def _s11_probe(new, old, m, dev):
  eye = torch.eye(8192, dtype=torch.bfloat16, device=dev)
  got = torch.cat([new(eye[j:j + m]) for j in range(0, 8192, m)])
  return torch.equal(got.view(torch.int16), torch.cat([old(eye[j:j + m]) for j in range(0, 8192, m)]).view(torch.int16))

def _w_probe(fork, w, k, m, dev):
  """One-hot admission probe against W itself: the fork's outputs on I[j:j+m] are W's columns j..j+m-1, each exact
  or within 2^-20 max|W| (an escape's FP32 correction may round there, as lk's test allows)."""
  eye = torch.eye(k, dtype=torch.bfloat16, device=dev)
  got = torch.cat([fork(eye[j:j + m]) for j in range(0, k, m)]).float()
  return bool(((got - w.t().float()).abs() <= 2.0 ** -20 * float(w.float().abs().max())).all())

def prepare(weights):
  state = _s11_parent_prepare(weights)
  state["bls32_p32"] = state["bls8_p8"] = None
  b, e, a = state.get("bls16_p16"), state.get("wgc_bi", {}).get("pooler"), state.get("a185_pooler")
  if b is not None and e is not None:
    g, ws, l4 = state["wgc_ext"], state["wg5_ws"], int(e["luta"])
    if _s11_probe(lambda x: g.wgc_bls16_gemm(b[0], x, ws, 4096, l4, b[1], 896),
           lambda x: g.wgc_gemm(e["wc"], x, ws, 4096, l4, e["lutb"], 2, 4, 64, 16), 32, b[0].device):
      state["bls32_p32"] = b
    l4 = int(a["luta"]) if a is not None else 0
    b8 = (_bls16_stages(a["wc"], l4 & 0xFF) if a is not None and l4 == (l4 & 0xFF) * 0x01010101
       and (l4 & 0xFF) <= 120 else None)
    if b8 is not None and b8[1] == b[1]:
      state["bls8_p8"] = b8  # P8's B-ls stages; lp8 checks its own kernel on them against W
    torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  m = x.shape[0] if x.ndim == 2 else 0
  b = state.get("bls32_p32") if 17 <= m <= 32 else None
  if (b is not None and cfg["layer"] == "pooler" and cfg["n"] == 4096 and x.shape[1] == 8192
      and x.dtype == torch.bfloat16 and x.device == b[0].device and x.is_contiguous()
      and x.storage_offset() % 8 == 0):
    return state["wgc_ext"].wgc_bls16_gemm(b[0], x, state["wg5_ws"], 4096, state["wgc_bi"]["pooler"]["luta"],
                       b[1], 896)
  return _s11_parent_kernel(data, state)

_LI_POOLS_Q = (6912, 7168, 7680, 10240)

def _li_q1p_encode(W):
  T = torch
  dv, a = W.device, lambda n, d: T.arange(n, device=W.device).view([n if i == d else 1 for i in range(6)])
  bits = W.view(T.int16).to(T.int64) & 0xFFFF
  H, nz = (bits >> 8) & 127, (bits & 0x7FFF) != 0
  hist = T.bincount(H[nz], minlength=128)
  base = max(range(121), key=lambda b0: int(hist[b0:b0 + 8].sum()))
  idx = H - base
  esc = (idx < 0) | (idx > 7)
  idx = T.where(esc, 0, idx)
  t, c, w, ln, j, e = a(16, 0), a(128, 1), a(9, 2), a(32, 3), a(4, 4), a(8, 5)
  g, r, h = ln >> 2, j >> 1, j & 1
  row = (18 * c + 2 * w + (e >> 1) % 2).expand(16, 128, 9, 32, 4, 8)
  col = (512 * (8 * r + g) + 32 * (t ^ (g & 1)) + 8 * (ln & 3) + 4 * h + (e & 1) + 2 * (e >> 2)).expand(row.shape)
  I, B = idx[row, col], bits[row, col]
  sel, sg = T.tensor(_D167_BYTE_SEL, device=dv), T.tensor(_D167_BYTE_SIGN, device=dv)
  words = ((I << sel) | (((B >> 15) & 1) << sg)).sum(-1)
  lo = ((B & 255) << (8 * (e % 4)).view(-1)).view(16, 128, 9, 32, 4, 2, 4).sum(-1)
  er, ek = esc.nonzero(as_tuple=True)
  key = (er // 18 * 9 + er % 18 // 2) * 2 + er % 2
  cnt = T.bincount(key, minlength=128 * 18)
  Ec = max(1, int(cnt.max()))
  if Ec > 16:
    return None
  o = T.argsort(key, stable=True)
  ks = key[o]
  lane = 2 * (T.arange(ks.numel(), device=dv) - (T.cumsum(cnt, 0) - cnt)[ks]) + ks % 2
  escl = T.full((128 * 9, 2 * Ec, 2), -1, dtype=T.int64, device=dv)
  escl[..., 1] = 0
  escl[ks // 2, lane, 0] = ek[o]
  escl[ks // 2, lane, 1] = ((bits[er, ek] << 16) | (bits[er, ek] & 0x80FF) | (base << 8))[o]
  i32 = lambda v: T.where(v >= 2 ** 31, v - 2 ** 32, v).to(T.int32).contiguous()
  wi = T.stack([(words >> s) & 7 for s in _D167_BYTE_SEL], -1)
  fits = [((wi >= d) & (wi < d + 4)).all(-1).all(-1) for d in range(5)]
  d = max(range(5), key=lambda i: int(fits[i].sum()))
  nw = sum((((wi[..., q] - d).clamp(0, 3) << _D167_BYTE_SEL[q]) | (((words >> _D167_BYTE_SIGN[q]) & 1)
      << _D167_BYTE_SIGN[q])) for q in range(8))
  pqr = _fbls_hole_fill(nw[..., 0], nw[..., 1], nw[..., 2], nw[..., 3])
  nar = fits[d]
  pqr = [T.where(nar, v, words[..., i]) for i, v in enumerate(pqr)]
  wide = ~nar
  cum = wide.sum(-1).permute(1, 0, 2).reshape(128, 144)
  off = 4 * (T.cumsum(cum, -1) - cum).view(128, 16, 9).permute(1, 0, 2)
  pool = next((v for v in _LI_POOLS_Q if v >= int(4 * cum.sum(-1).max())), None)
  if pool is None:
    return None
  out = T.zeros(16, 128, 12800, dtype=T.uint8, device=dv)
  hdr = T.stack([(wide.to(T.int64) << T.arange(32, device=dv)).sum(-1), off], -1)
  out[..., :72] = i32(hdr).view(T.uint8).view(16, 128, 72)
  out[..., 128:] = T.cat([i32(v).view(T.uint8).view(16, 128, 9, -1) for v in (lo[..., 0:2, :].reshape(
    16, 128, 9, 32, 4), lo[..., 2:4, :].reshape(16, 128, 9, 32, 4), T.stack(pqr[:2], -1), pqr[2])], -1).view(16, 128, -1)
  rank = (off // 4).unsqueeze(-1) + T.cumsum(wide.to(T.int64), -1) - wide.to(T.int64)
  ov = T.zeros(128, pool // 4 + 1, dtype=T.int64, device=dv)
  ov.scatter_(1, T.where(wide, rank, pool // 4).permute(1, 0, 2, 3).reshape(128, -1),
        T.where(wide, words[..., 3], 0).permute(1, 0, 2, 3).reshape(128, -1))
  stream = T.cat([out.view(-1), i32(ov[:, :-1]).view(T.uint8).view(-1)])
  return stream, i32(escl).view(-1), Ec, base * 0x01010101, (base + d) * 0x01010101, pool

_li_parent_prepare, _li_parent_kernel = prepare, kernel_fn

def prepare(weights):
  state = _li_parent_prepare(weights)
  state["li_q1p"] = None
  f, w = _b37_native_views()["c54aux"], state["w"]["qkv_gate"]
  eye = torch.eye(8192, dtype=torch.bfloat16, device=w.device)
  hot = lambda fn: torch.cat([fn(eye[j:j + 1]) for j in range(8192)]).view(torch.int16)
  if tuple(w.shape) == (2304, 8192) and w.dtype == torch.bfloat16 and bool(torch.isfinite(w).all()):
    q = _li_q1p_encode(w.contiguous())
    if q is not None and torch.equal(hot(lambda e: f.li_q1p_gemm(q[0], q[1], e, 2304, *q[2:])),
                    w.t().contiguous().view(torch.int16)):
      state["li_q1p"] = q
  del eye
  torch.cuda.synchronize(w.device)
  return state

def kernel_fn(data, state):
  x, cfg, nv = data["x"], data["config"], _b37_native_views()
  if x.ndim == 2 and x.shape[0] == 1 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0:
    layer, nk = cfg["layer"], (cfg["n"], x.shape[1])
    q, e, w = state.get("li_q1p"), state.get("d316o_o1"), state["w"]
    z = state.get("z1wb_u1x")
    b = state.get("fbls_p1")
    if (layer == "pooler" and b is not None and nk == (4096, 8192) and w["pooler"].dtype == torch.bfloat16
        and tuple(w["pooler"].shape) == (4096, 8192) and x.device == w["pooler"].device):
      _, esc, rounds, base4 = state["g022_p1"]
      return nv["c54aux"].li_p1r8_gemm(b[0], esc, x, 4096, rounds, base4, b[2], b[1])
    p = state.get("wgc_bi", {}).get("pooler")
    if (layer == "pooler" and b is None and state.get("g022_p1") is None and state.get("f124_p1") is None
        and p is not None and nk == (4096, 8192) and x.device == p["wc"].device):
      # the whole P1 chain refused: the pooler's wgc route on its byte-index stream (no base skb route here)
      _, sp, bc, tr, es = WGC_CFG["pooler"]
      return state["wgc_ext"].wgc_gemm(p["wc"], x, state["wg5_ws"], 4096, p["luta"], p["lutb"], sp, bc, tr, es)
    if layer == "unpooler" and z is not None and nk == (1024, 4096) and x.device == z[0].device:
      return nv["c54aux"].li_u1s_gemm(z[0], z[1], z[2], z[3], x, 1024)
    if layer == "qkv_gate" and q is not None and nk == (2304, 8192) and x.device == q[0].device:
      return nv["c54aux"].li_q1p_gemm(q[0], q[1], x, 2304, *q[2:])
    if (layer == "o" and e is not None and nk == (8192, 1024) and w["o"].dtype == torch.bfloat16
        and tuple(w["o"].shape) == (8192, 1024) and x.device == w["o"].device
        and (THIN_CFG.get("o") is None or 1 > THIN_CFG["o"][0] or 8192 % THIN_CFG["o"][1] == 0)):
      return nv["reader"].li_o1s_gemm(e["wc"], x, state["d300_o1_footers"], 8192, e["luta"], e["lutb"])
  return _li_parent_kernel(data, state)

def _ll_stages(rec, n, base4):
  """HL12 records [16 n][24,704 B] -> (B-ls stages [16 n][header, 16 warp-chunks, 896 B of overflow words], narrow
    base4) or None, through _fbls_stages on G022's per-warp units (low bytes, then code words)."""
  if base4 != (base4 & 0xFF) * 0x01010101 or (base4 & 0xFF) > 120:
    return None
  pay = rec[:, :24576].reshape(-1, 16, 1536)
  wd = pay[..., 1024:].reshape(-1, 16, 32, 16)
  g = torch.cat([pay[..., :512], wd[..., :8].reshape(-1, 16, 256), pay[..., 512:1024], wd[..., 8:].reshape(-1, 16, 256)], -1)
  b = _fbls_stages(g.reshape(-1), n * 32, base4 & 0xFF)
  return None if b is None or b[1] != 896 else (b[0].view(16 * n, -1), b[2])

def _ll_probe(fork, hl12, k, dev):
  """One-hot m = 8 probes over every K column: the fork's outputs bitwise equal to the ll leaf's."""
  eye = torch.eye(k, dtype=torch.bfloat16, device=dev)
  return torch.equal(*(torch.cat([f(eye[j:j + 8]) for j in range(0, k, 8)]).view(torch.int16) for f in (fork, hl12)))

_ll_parent_prepare = prepare

def prepare(weights):
  state = _ll_parent_prepare(weights)
  state["ll"] = {}
  ext, ws, f = state.get("a167_ext"), state.get("wg5_ws"), state.get("a173_o8_footers")
  q, w = state.get("a167_balanced"), state["w"]["qkv_gate"]
  if (ext is not None and q is not None and tuple(w.shape) == (2304, 8192) and q["lutb"] == 0xffffffff
      and q["wc"].numel() * q["wc"].element_size() == 1188 * 24704 and bool(torch.isfinite(w).all())):
    rec, la = q["wc"].view(torch.uint8).view(1188, 24704), int(q["luta"])
    b = _ll_stages(torch.cat([rec, rec[:12]]), 75, la)
    if b is not None:
      wc = torch.cat([b[0][:1188], rec[:, 24576:]], 1).reshape(-1)
      if _w_probe(lambda x: ext.ll_gemm(wc, x, wc, la, b[1]), w, 8192, 8, w.device):
        state["ll"]["qkv_gate"] = (wc, wc, la, b[1], 8192, 2304)
    torch.cuda.synchronize(w.device)
  o, w = state.get("a187_o8"), state["w"]["o"]
  if (ext is not None and o is not None and f is not None and tuple(w.shape) == (8192, 1024)
      and o["lutb"] == 0xffffffff and o["wc"].numel() * o["wc"].element_size() == 512 * 24704
      and f.numel() == 512 * 128 and bool(torch.isfinite(w).all())):
    la = int(o["luta"])
    b = _ll_stages(o["wc"].view(torch.uint8).view(512, 24704), 32, la)
    if b is not None:
      wc = torch.cat([b[0][:, :128], b[0][:, 22656:], b[0][:, 128:22656]], 1).reshape(-1)
      if _w_probe(lambda x: ext.ll_gemm(wc, x, f, la, b[1]), w, 1024, 8, w.device):
        state["ll"]["o"] = (wc, f, la, b[1], 1024, 8192)
    torch.cuda.synchronize(w.device)
  return state

_ll_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  r = state.get("ll", {}).get(cfg["layer"])
  if (r is not None and x.ndim == 2 and 5 <= x.shape[0] <= 8 and x.shape[1] == r[4] and cfg["n"] == r[5]
      and x.dtype == torch.bfloat16 and x.device == r[0].device and x.is_contiguous() and x.data_ptr() % 16 == 0):
    return state["a167_ext"].ll_gemm(r[0], x, r[1], r[2], r[3])
  return _ll_parent_kernel(data, state)

_LM_ROUTES = ("qkv_gate", "unpooler")

_LM_CPP = ("torch::Tensor lm_%s_gemm(torch::Tensor wc, torch::Tensor x, int64_t N, int64_t luta, int64_t lutb, int64_t S,"
     " int64_t es, int64_t xst, int64_t wst);\n")

_LM_EXT = {}

def _lm_ext(route):
  if route not in _LM_EXT:
    import hashlib
    from torch.utils.cpp_extension import load_inline
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    flags, cpp = list(_B37_CUDA_FLAGS) + ["-DC128_ARM=%d" % {"qkv_gate": 3, "unpooler": 4}[route]], _LM_CPP % route
    key = hashlib.sha256((cpp + _LM_SRC[route] + repr(flags)).encode()).hexdigest()
    _LM_EXT[route] = load_inline(name="lm_" + route + "_" + key[:12], cpp_sources=cpp,
                  cuda_sources=_LM_SRC[route], functions=["lm_" + route + "_gemm"],
                  extra_cuda_cflags=flags, with_cuda=True, verbose=False)
  return _LM_EXT[route]

def _lm_args(layer, x, n, state):
  """F289u's own admission of its m = 128 tail on this call, as that tail's arguments, or None."""
  w = state["w"][layer]
  m, k = x.shape
  if not (65 <= m <= 128 and x.is_cuda and w.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
      and x.device == w.device and x.is_contiguous() and x.storage_offset() % 8 == 0
      and n > 0 and n == w.shape[0] and n % 64 == 0 and k > 0 and k == w.shape[1] and k % 64 == 0):
    return None
  if layer == "qkv_gate":
    e = state.get("q128_packed_transient")
    if e is None or state["wg5"].get("qkv_gate") is None:
      return None
    return e["packed"]["wc"], x, n, e["aligned_base"] * 0x01010101, e["scale_bits"], 3, 16, 8, 8
  c = state["compressed128"].get(layer)
  if c is None or c[1] != 1:
    return None
  return c[0]["wc"], x, n, c[0]["luta"], c[0]["lutb"], 1, 16, 8, 8

_lm_parent_prepare = prepare

def prepare(weights):
  import concurrent.futures
  state = _lm_parent_prepare(weights)
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(_LM_ROUTES)) as pool:
    exts = dict(zip(_LM_ROUTES, pool.map(_lm_ext, _LM_ROUTES)))
  state["lm"] = {}
  for r in _LM_ROUTES:
    w = state["w"][r]
    g = torch.Generator(device=w.device).manual_seed(192)
    x = torch.randn(128, w.shape[1], generator=g, device=w.device, dtype=torch.float32).to(torch.bfloat16)
    if _lm_args(r, x, w.shape[0], state) is not None:
      got = getattr(exts[r], "lm_" + r + "_gemm")(*_lm_args(r, x, w.shape[0], state))
      want = _lm_parent_kernel({"x": x, "config": {"layer": r, "n": w.shape[0]}}, state)
      if torch.equal(got.view(torch.int16), want.view(torch.int16)):
        state["lm"][r] = exts[r]
    torch.cuda.synchronize(w.device)
  return state

_lm_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  e = state.get("lm", {}).get(cfg["layer"])
  if e is not None and x.ndim == 2 and 65 <= x.shape[0] <= 128:
    a = _lm_args(cfg["layer"], x, cfg["n"], state)
    if a is not None:
      return getattr(e, "lm_" + cfg["layer"] + "_gemm")(*a)
  return _lm_parent_kernel(data, state)

_lj_parent_prepare = prepare

def prepare(weights):
  state = _lj_parent_prepare(weights)
  state["lj"] = {"u2": None}
  e, w = state.get("wgc_bi", {}).get("unpooler"), state["w"]["unpooler"]
  if (e is not None and tuple(w.shape) == (8192, 4096) and w.dtype == torch.bfloat16 and e["wc"].numel() == 2048 * 24704
      and bool(torch.isfinite(w).all())):
    w2 = (w.float() * 2.0).to(torch.bfloat16)
    ok = bool(torch.isfinite(w2).all()) and torch.equal((w2.float() * 0.5).to(torch.bfloat16).view(torch.int16),
                             w.view(torch.int16))
    e2 = wgc_stream(w2, 64, 1, 4, 16) if ok else None
    if e2 is not None:
      e2 = e2 if wgc_check(e2, e2.pop("wp", w2), 64, 1, 4, 16, state["wgc_ext"]) else None
    r2 = _wgc70_repack(e2, 4, 64, 16) if e2 is not None else None
    b = None
    if r2 is not None and r2.get("lutb") == _wgc70_mode and r2["wc"].numel() == 2048 * 24704:
      rec = r2["wc"].view(torch.uint8).view(-1, 24704)
      f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
      fx = f[..., 0]
      r, kl = (fx >> 16) & 63, fx & 0xFFFF
      xs = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
      f[..., 0] = torch.where(fx >= 0, xs | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
      rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
      base4 = int(r2["luta"])
      base = base4 & 0xFF
      b = _bls16_stages(r2["wc"], base) if base4 == base * 0x01010101 and base <= 120 else None
    if b is not None and ok:
      state["lj"]["u2"] = (b[0], b[1], base4)  # U32's stream: lk checks its own kernel on it against W
    torch.cuda.synchronize(w.device)
  return state

def _lu_probe(fork, native, k, m, dev):
  """One-hot probes over every K column at m tokens: the fork's outputs bitwise equal to the native's."""
  eye = torch.eye(k, dtype=torch.bfloat16, device=dev)
  starts = list(range(0, k - m, m)) + [k - m]
  return torch.equal(*(torch.cat([f(eye[j:j + m]) for j in starts]).view(torch.int16) for f in (fork, native)))

_lu_parent_prepare = prepare

def prepare(weights):
  state = _lu_parent_prepare(weights)
  state["lu"] = None
  e, d38, w = state["skr"].get("unpooler"), state.get("d38_components"), state["w"]["unpooler"]
  corr = d38.get("skr") if d38 is not None else None
  if (e is not None and corr is not None and w.dtype == torch.bfloat16 and w.ndim == 2 and w.shape[0] >= 1024
      and w.shape[1] == 4096 and bool(torch.isfinite(w[:1024]).all())):
    cl, rounds = corr
    nv = _b37_native_views()["c54aux"]
    fork = lambda x: nv.lu_u8_gemm(e["sm"], e["ex"], cl, x, 1024, rounds, e["lutp"])
    native = lambda x: d38["ext"].skr_gemm(e["sm"], e["ex"], cl, x, 1024, rounds, e["lutp"], 8)
    if all(_lu_probe(fork, native, 4096, m, w.device) for m in (8, 5)):
      state["lu"] = (e["sm"], e["ex"], cl, rounds, e["lutp"])
    torch.cuda.synchronize(w.device)
  return state

_lu_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  u = state.get("lu")
  if (u is not None and cfg["layer"] == "unpooler" and cfg["n"] == 1024 and x.ndim == 2 and 5 <= x.shape[0] <= 8
      and x.shape[1] == 4096 and x.dtype == torch.bfloat16 and x.device == u[0].device and x.is_contiguous()
      and x.storage_offset() % 8 == 0):
    return _b37_native_views()["c54aux"].lu_u8_gemm(u[0], u[1], u[2], x, 1024, u[3], u[4])
  return _lu_parent_kernel(data, state)

_lk_parent_prepare = prepare

_lk_parent_kernel = kernel_fn

def _lk_probe(f, k, dev):
  eye = torch.eye(k, dtype=torch.bfloat16, device=dev)
  return torch.cat([f(eye[j:j + 32]) for j in range(0, k, 32)])

def prepare(weights):
  state = _lk_parent_prepare(weights)
  lk = state["lk"] = {"ext": _b37_native_views()["lk"], "unpooler": None, "qkv_gate": None, "o": None}
  ext, ws, x16 = lk["ext"], state["wg5_ws"], lambda t: t.view(torch.int16)
  u, w = state["lj"]["u2"], state["w"]["unpooler"]
  if u is not None:
    la = u[2]
    got = _lk_probe(lambda x: ext.lk_ub_gemm(u[0], x, ws, 8192, la, u[1], 896), 4096, w.device)
    wt = w.t().contiguous()
    eh = (x16((w.float() * 2.0).to(torch.bfloat16).t().contiguous()).to(torch.int32) >> 8) & 0x7F
    near = (got.float() - wt.float()).abs() <= 2.0 ** -20 * float(w.float().abs().max())
    if bool(((x16(got) == x16(wt)) | (((eh < (la & 0xFF)) | (eh >= (la & 0xFF) + 8)) & near)).all()):
      lk["unpooler"] = u
  for name, key, recs, n, k, cond in (("qkv_gate", "g004_balanced", 1188, 75, 8192, True),
                    ("o", "h_o_mid_byte", 512, 32, 1024, _H_O_MODES.get(32) == 3)):
    g = state.get(key)
    if g is None or not cond or int(g["lutb"]) != 0xffffffff or g["wc"].numel() * g["wc"].element_size() != recs * 24704:
      continue
    rec, la = g["wc"].view(torch.uint8).view(recs, 24704), int(g["luta"])
    b = _ll_stages(torch.cat([rec, rec[:16 * n - recs]]), n, la)
    if b is None:
      continue
    s, esc = b[0][:recs], rec[:, 24576:]
    if name == "o":
      wc = torch.cat([s[:, :128], s[:, 22656:], esc, s[:, 128:22656]], 1).reshape(-1)
      f, h = (lambda x: ext.lk_ob_gemm(wc, x, 8192, la, b[1])), None
    else:
      wc = torch.cat([s, esc], 1).reshape(-1)
      f, h = (lambda x: ext.lk_qb_gemm(wc, x, ws, 2304, la, b[1], 896)), (lambda x: state["wgc_ext"].wgc_s3_balanced_gemm(
        g["wc"], x, ws, 2304, la, g["lutb"]))
    if (_w_probe(f, state["w"]["o"], k, 32, rec.device) if name == "o"
        else torch.equal(x16(_lk_probe(f, k, rec.device)), x16(_lk_probe(h, k, rec.device)))):
      lk[name] = (wc, b[1], la)
  torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, cfg, lk = data["x"], data["config"], state.get("lk")
  r = lk.get(cfg["layer"]) if lk is not None else None
  if (r is not None and x.ndim == 2 and 17 <= x.shape[0] <= 32 and x.dtype == torch.bfloat16 and x.device == r[0].device
      and x.is_contiguous() and x.data_ptr() % 16 == 0
      and (cfg["n"], x.shape[1]) == {"unpooler": (8192, 4096), "qkv_gate": (2304, 8192), "o": (8192, 1024)}[cfg["layer"]]):
    e, ws = lk["ext"], state["wg5_ws"]
    if cfg["layer"] == "o":
      return e.lk_ob_gemm(r[0], x, 8192, r[2], r[1])
    return (e.lk_ub_gemm if cfg["layer"] == "unpooler" else e.lk_qb_gemm)(r[0], x, ws, cfg["n"], r[2], r[1], 896)
  return _lk_parent_kernel(data, state)

_lj_o4_parent_prepare = prepare

_lj_o4_parent_kernel = kernel_fn

def prepare(weights):
  state = _lj_o4_parent_prepare(weights)
  b, w, ext = state.get("h_o_mid_byte"), state["w"]["o"], state["wgc_ext"]
  state.setdefault("lj", {})["o4"] = None
  if b is not None and _H_O_MODES.get(16) == 3 and tuple(w.shape) == (8192, 1024) and int(b["lutb"]) == 0xffffffff:
    eye, ok = torch.eye(1024, dtype=torch.bfloat16, device=w.device), True
    tol = 2.0 ** -20 * float(w.float().abs().max())
    for m in (16, 9):
      for j in list(range(0, 1025 - m, m)) + [1024 - m]:
        got = ext.lj_o4_gemm(b["wc"], eye[j:j + m], 8192, b["luta"], b["lutb"]).float()
        ok = ok and bool(((got - w[:, j:j + m].t().float()).abs() <= tol).all())
    if ok:
      state["lj"]["o4"] = b
    torch.cuda.synchronize()
  return state

def kernel_fn(data, state):
  x, cfg, b = data["x"], data["config"], state.get("lj", {}).get("o4")
  if (b is not None and cfg["layer"] == "o" and cfg["n"] == 8192 and x.ndim == 2 and 9 <= x.shape[0] <= 16 and x.shape[1] == 1024
      and x.dtype == torch.bfloat16 and x.device == b["wc"].device and x.is_contiguous() and x.data_ptr() % 16 == 0):
    return state["wgc_ext"].lj_o4_gemm(b["wc"], x, 8192, b["luta"], b["lutb"])
  return _lj_o4_parent_kernel(data, state)

def _lq_records(state):
  original, cfg, w = state["wgc"].get("qkv_gate"), WGC_CFG.get("qkv_gate"), state["w"]["qkv_gate"].contiguous()
  if original is None or cfg is None or tuple(cfg[1:]) != (3, 4, 64, 16) or tuple(w.shape) != (2304, 8192):
    return None
  lut = list(original["lut"])
  physical = torch.full((2304, 132 * 64), lut[0] << 8, dtype=torch.int32,
             device=w.device).to(torch.int16).view(torch.bfloat16)
  for q, (b, c) in enumerate(((0, 42), (42, 44), (86, 42))):
    physical[:, q * 2816:(q * 44 + c) * 64].copy_(w[:, b * 64:(b + c) * 64])
  packed = wgc_stream(physical, 64, 3, 4, 16, lut=lut)
  if packed is None or not wgc_check(packed, physical, 64, 3, 4, 16, state["wgc_ext"]):
    return None
  packed = _wgc70_repack(packed, 4, 64, 16)
  if packed["lutb"] != 0xffffffff or packed["wc"].numel() * packed["wc"].element_size() != 1188 * 24704:
    return None
  rec, la = packed["wc"].view(torch.uint8).view(1188, 24704), int(packed["luta"])
  f = rec[:, 24576:].contiguous().view(torch.int32).view(-1, 16, 2).long()
  fx = f[..., 0]
  r, kl = (fx >> 16) & 63, fx & 0xFFFF
  x = ((((r >> 4) * 32 + (r & 7) * 4) * 16 + ((r >> 3) & 1) * 8) << 16) | ((r % 3) << 14) | ((kl >> 6) << 7)
  f[..., 0] = torch.where(fx >= 0, x | (((kl & 63) >> 3) << 4) | ((kl & 7) << 1), -1)
  rec[:, 24576:] = f.to(torch.int32).view(-1, 32).view(torch.uint8)
  b = _ll_stages(torch.cat([rec, rec[:12]]), 75, la)
  return None if b is None else (torch.cat([b[0][:1188], rec[:, 24576:]], 1).reshape(-1), la, b[1])

_lq_parent_prepare = prepare

def prepare(weights):
  state = _lq_parent_prepare(weights)
  state["lq"] = None
  ll, ext = state.get("ll", {}).get("qkv_gate"), state.get("a167_ext")
  if ll is not None and ext is not None:
    r = _lq_records(state)
    if r is not None:
      nv = _b37_native_views()["lq"]
      if _ll_probe(lambda x: nv.lq_gemm(r[0], x, r[1], r[2]), lambda x: ext.ll_gemm(ll[0], x, ll[1], ll[2], ll[3]),
            8192, ll[0].device):
        state["lq"] = r
    torch.cuda.synchronize(ll[0].device)
  return state

_lq_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  r = state.get("lq")
  if (r is not None and cfg["layer"] == "qkv_gate" and cfg["n"] == 2304 and x.ndim == 2 and 5 <= x.shape[0] <= 8
      and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.device == r[0].device and x.is_contiguous()
      and x.data_ptr() % 16 == 0):
    return _b37_native_views()["lq"].lq_gemm(r[0], x, r[1], r[2])
  return _lq_parent_kernel(data, state)

_lo8_parent_prepare = prepare

def prepare(weights):
  state = _lo8_parent_prepare(weights)
  state["lo8"] = None
  o, ext = state.get("ll", {}).get("o"), state.get("a167_ext")
  if o is not None and ext is not None:
    nv = _b37_native_views()["lo8"]
    if _ll_probe(lambda x: nv.lo8_gemm(o[0], x, o[1], o[2], o[3]), lambda x: ext.ll_gemm(o[0], x, o[1], o[2], o[3]),
          1024, o[0].device):
      state["lo8"] = o
    torch.cuda.synchronize(o[0].device)
  return state

_lo8_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  r = state.get("lo8")
  if (r is not None and cfg["layer"] == "o" and cfg["n"] == 8192 and x.ndim == 2 and 5 <= x.shape[0] <= 8
      and x.shape[1] == 1024 and x.dtype == torch.bfloat16 and x.device == r[0].device and x.is_contiguous()
      and x.data_ptr() % 16 == 0):
    return _b37_native_views()["lo8"].lo8_gemm(r[0], x, r[1], r[2], r[3])
  return _lo8_parent_kernel(data, state)

_lp8_parent_prepare = prepare

def prepare(weights):
  state = _lp8_parent_prepare(weights)
  state["lp8"] = None
  b, a = state.get("bls8_p8"), state.get("a185_pooler")
  if b is not None and a is not None:
    nv, ws, la = _b37_native_views()["lp8"], state["wg5_ws"], int(a["luta"])
    if _w_probe(lambda x: nv.lp8_gemm(b[0], x, ws, 4096, la, b[1]), state["w"]["pooler"], 8192, 8, b[0].device):
      state["lp8"] = (b[0], la, b[1])
    torch.cuda.synchronize(b[0].device)
  return state

_lp8_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  r = state.get("lp8")
  if (r is not None and cfg["layer"] == "pooler" and cfg["n"] == 4096 and x.ndim == 2 and 5 <= x.shape[0] <= 8
      and x.shape[1] == 8192 and x.dtype == torch.bfloat16 and x.device == r[0].device and x.is_contiguous()
      and x.storage_offset() % 8 == 0):
    return _b37_native_views()["lp8"].lp8_gemm(r[0], x, state["wg5_ws"], 4096, r[1], r[2])
  return _lp8_parent_kernel(data, state)

# ---- lane k (bf16-312 coverage): unpooler m 168-207 off the multiples of 16 on SGLang's own call ----
# The CuTe c338 route (o / unpooler m 129-240) runs every m at width 16 ceil(m / 16), so its time is flat inside a
# 16-row block while cuBLAS's grows with m. Off the multiples of 16 in m 168-207 it reads at parity with SGLang on the
# unpooler (per-m geometric mean over three weight seeds x two input distributions x0.996-1.015) and below it on some
# draws (weights 9001, normal inputs: x0.968-0.982; 40-rep sweep 20261102T225409Z-75a8). These 38 shapes take
# SGLang's own call instead: F.linear on the prepared contiguous weight, the base route's fallback.
_b312_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  if cfg["layer"] == "unpooler" and x.ndim == 2 and 168 <= x.shape[0] <= 207 and x.shape[0] % 16:
    w = state["w"]["unpooler"]
    if cfg["n"] == w.shape[0]:
      return F.linear(x, w)
  return _b312_parent_kernel(data, state)

# ---- lane k (bf16-312 nearby ratios): pooler m 33-64 on the m 65-128 compressed tail ----
# The pooler's compressed routes stop at m 32 (B-ls) and resume at m 65 (the packed m 128 tail), so m 33-64 ran the
# plain BF16 wg4 / wg5 kernels (19.4-20.7 us) at 0.70-0.73 of the m 32 speedup (40-rep sweeps
# 20261103T000125Z-b75a / 000132Z-cde9). The tail's host check admits 1 <= M <= 128; its x box and output store clip
# at M. At m 65 it takes 17.7-18.0 us. Same guards as the m 65-128 admission.
_b315_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg = data["x"], data["config"]
  if cfg["layer"] == "pooler" and x.ndim == 2 and 33 <= x.shape[0] <= 64:
    m, k = x.shape
    n, w = cfg["n"], state["w"]["pooler"]
    compressed = state["compressed128"].get("pooler")
    if (compressed is not None and state["wg5"].get("pooler") is not None and x.is_cuda and w.is_cuda
        and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
        and x.device == w.device and x.is_contiguous() and x.storage_offset() % 8 == 0
        and n > 0 and n == w.shape[0] and n % 64 == 0
        and k > 0 and k == w.shape[1] and k % 64 == 0):
      payload, split = compressed
      return state["compressed128_ext"].wgt6_gemm(
        payload["wc"], x, n, payload["luta"], payload["lutb"], split, 16, 8, 8)
  return _b315_parent_kernel(data, state)

# ---- lane k (bf16-318, held-out weights): B-ls leaves at a 1024-B stage overflow when 896 B does not fit ----
# A B-ls stage keeps its wide lanes' fourth words in an overflow area, and the m 5-32 leaves are compiled for 896 B.
# Over 300 weight seeds the pooler's S11 records need 900-952 B in some stage on 5% of them and the qkv_gate records
# 900-912 B on 2% (mean ~720 B, never near 1024), so prepare refuses P16 / P32 / P8 or Q8 / Q32 there and those cases
# run their HL12 parents. For such weights only, prepare re-packs the refused family at 1024 B and admits the
# OVCAP 1024 instances of the same leaves (B37's <host>_ovcap1024 hosts) by their 896-B one-hot probes. Each leaf's
# stage stride rounds to the same 1024-B multiple at either capacity, so shared memory does not change. Weights whose
# stages fit 896 B re-pack nothing.


def _x10_native():
  """The OVCAP-1024 leaves, compiled in the same B37 parts as their 896-B hosts, under the x10_ names used below."""
  from types import SimpleNamespace
  v = _b37_native_views()
  return SimpleNamespace(x10_wgc_bls16_gemm=v["reader"].wgc_bls16_gemm_ovcap1024, x10_lp8_gemm=v["lp8"].lp8_gemm_ovcap1024,
                         x10_ll_gemm=v["a167"].ll_gemm_ovcap1024, x10_lk_qb_gemm=v["lk"].lk_qb_gemm_ovcap1024)

def _x10_stages(rec, n, base, cap):
  """HL12 records [16 n][24,704 B] -> (B-ls stages, narrow base4, capacity in cap) or None (_ll_stages)."""
  pay = rec[:, :24576].reshape(-1, 16, 1536)
  wd = pay[..., 1024:].reshape(-1, 16, 32, 16)
  g = torch.cat([pay[..., :512], wd[..., :8].reshape(-1, 16, 256), pay[..., 512:1024], wd[..., 8:].reshape(-1, 16, 256)], -1)
  b = _fbls_stages(g.reshape(-1), n * 32, base)
  return None if b is None or b[1] not in cap else (b[0].view(16 * n, -1), b[2], b[1])

def _x10_lp8(cap):
  """P8's leaf for a stage capacity: 896 B is B37's lp8_gemm, 1024 B its lp8_gemm_ovcap1024."""
  return _x10_native().x10_lp8_gemm if cap == 1024 else _b37_native_views()["lp8"].lp8_gemm

_x10_parent_prepare = prepare

def prepare(weights):
  state = _x10_parent_prepare(weights)
  state["x10"] = None
  x10, ws, x16 = {}, state.get("wg5_ws"), lambda t: t.view(torch.int16)
  e, wp = state.get("wgc_bi", {}).get("pooler"), state["w"]["pooler"]
  b = None
  if (state.get("bls16_p16") is None and e is not None and tuple(wp.shape) == (4096, 8192)
      and e["wc"].numel() == 2048 * 24704 and bool(torch.isfinite(wp).all())):
    l4 = int(e["luta"])
    if l4 == (l4 & 0xFF) * 0x01010101 and (l4 & 0xFF) <= 120:
      rec = e["wc"].view(torch.uint8).view(2048, 24704)
      b = _x10_stages(rec, 128, l4 & 0xFF, (1024,))
      if b is not None:
        b = (torch.cat([b[0], rec[:, 24576:]], 1).reshape(-1), b[1])
        nv, g = _x10_native(), state["wgc_ext"]
        for m, key in ((16, "p16"), (32, "p32")):
          if _s11_probe(lambda x: nv.x10_wgc_bls16_gemm(b[0], x, ws, 4096, l4, b[1], 1024),
                        lambda x: g.wgc_gemm(e["wc"], x, ws, 4096, l4, e["lutb"], 2, 4, 64, 16), m, wp.device):
            x10[key] = (b[0], l4, b[1])
  a = state.get("a185_pooler")
  if "p16" in x10 and state.get("lp8") is None and a is not None:
    l4 = int(a["luta"])
    if l4 == (l4 & 0xFF) * 0x01010101 and (l4 & 0xFF) <= 120:
      rec = a["wc"].view(torch.uint8).view(2048, 24704)
      b8 = _x10_stages(rec, 128, l4 & 0xFF, (896, 1024))
      if b8 is not None and b8[1] == b[1]:
        wc = torch.cat([b8[0], rec[:, 24576:]], 1).reshape(-1)
        f = _x10_lp8(b8[2])
        if _w_probe(lambda x: f(wc, x, ws, 4096, l4, b8[1]), wp, 8192, 8, wp.device):
          x10["p8"] = (wc, l4, b8[1], b8[2])
  q, ext, wq = state.get("a167_balanced"), state.get("a167_ext"), state["w"]["qkv_gate"]
  if (state.get("ll", {}).get("qkv_gate") is None and ext is not None and q is not None
      and tuple(wq.shape) == (2304, 8192) and q["lutb"] == 0xffffffff
      and q["wc"].numel() * q["wc"].element_size() == 1188 * 24704 and bool(torch.isfinite(wq).all())):
    rec, la = q["wc"].view(torch.uint8).view(1188, 24704), int(q["luta"])
    if la == (la & 0xFF) * 0x01010101 and (la & 0xFF) <= 120:
      s = _x10_stages(torch.cat([rec, rec[:12]]), 75, la & 0xFF, (1024,))
      if s is not None:
        wc, nv = torch.cat([s[0][:1188], rec[:, 24576:]], 1).reshape(-1), _x10_native()
        if _w_probe(lambda x: nv.x10_ll_gemm(wc, x, wc, la, s[1]), wq, 8192, 8, wq.device):
          x10["q8"] = (wc, la, s[1])
  gq = state.get("g004_balanced")
  if (state.get("lk", {}).get("qkv_gate") is None and gq is not None and int(gq["lutb"]) == 0xffffffff
      and gq["wc"].numel() * gq["wc"].element_size() == 1188 * 24704):
    rec, la = gq["wc"].view(torch.uint8).view(1188, 24704), int(gq["luta"])
    if la == (la & 0xFF) * 0x01010101 and (la & 0xFF) <= 120:
      s = _x10_stages(torch.cat([rec, rec[:12]]), 75, la & 0xFF, (1024,))
      if s is not None:
        wc, nv = torch.cat([s[0][:1188], rec[:, 24576:]], 1).reshape(-1), _x10_native()
        f = lambda x: nv.x10_lk_qb_gemm(wc, x, ws, 2304, la, s[1], 1024)
        h = lambda x: state["wgc_ext"].wgc_s3_balanced_gemm(gq["wc"], x, ws, 2304, la, gq["lutb"])
        if torch.equal(x16(_lk_probe(f, 8192, wq.device)), x16(_lk_probe(h, 8192, wq.device))):
          x10["q32"] = (wc, la, s[1])
  if x10:
    state["x10"] = x10
    torch.cuda.synchronize()
  return state

_x10_parent_kernel = kernel_fn

def kernel_fn(data, state):
  x, cfg, r = data["x"], data["config"], state.get("x10")
  if r is not None and x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous():
    m, k, ws = x.shape[0], x.shape[1], state["wg5_ws"]
    if cfg["layer"] == "pooler" and cfg["n"] == 4096 and k == 8192 and x.storage_offset() % 8 == 0:
      e = r.get("p8") if 5 <= m <= 8 else r.get("p16") if 9 <= m <= 16 else r.get("p32") if 17 <= m <= 32 else None
      if e is not None and x.device == e[0].device:
        if m <= 8:
          return _x10_lp8(e[3])(e[0], x, ws, 4096, e[1], e[2])
        return _x10_native().x10_wgc_bls16_gemm(e[0], x, ws, 4096, e[1], e[2], 1024)
    if cfg["layer"] == "qkv_gate" and cfg["n"] == 2304 and k == 8192 and x.data_ptr() % 16 == 0:
      e = r.get("q8") if 5 <= m <= 8 else r.get("q32") if 17 <= m <= 32 else None
      if e is not None and x.device == e[0].device:
        if m <= 8:
          return _x10_native().x10_ll_gemm(e[0], x, e[0], e[1], e[2])
        return _x10_native().x10_lk_qb_gemm(e[0], x, ws, 2304, e[1], e[2], 1024)
  return _x10_parent_kernel(data, state)
