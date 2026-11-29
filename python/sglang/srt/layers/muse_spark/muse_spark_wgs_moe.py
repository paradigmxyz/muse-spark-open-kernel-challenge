"""Muse Spark NVFP4 routed experts on one persistent RS-wgmma kernel (SM90, EP), replacing Marlin's weight copy.

Kernel: derived from vjeux/okc-2026 and alygg77/okc-muse-spark-kernels (Apache-2.0, notices in the .cuh source).
"""
from __future__ import annotations
import functools
import hashlib
import logging
from pathlib import Path
from typing import Optional
import torch
logger = logging.getLogger(__name__)
SRC_FILE = (Path(__file__).resolve().parents[3] / "kernels" / "jit" / "csrc" / "moe" / "muse_spark_wgs_moe.cuh")
HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
# Capacities of the two kernel builds (their scratch sizes and the kernels' traps), not workload shapes.
# CHUNK_TOKENS: rows per MAIN-build launch (MMAX in the .cuh; its scratch holds EMAX routes). Larger calls run PF.
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)
CONVERT_ROWS = 2048
# PF_EMAX is a build constant: one PF build, the same at every load. A call with more local routes is cut by
# pf_plan into more launches; that changes how rows group into launches (and so the order FP32 partial sums
# are added), never which products are computed.
# PF_TOKENS / PF_EMAX: rows / local routes one PF launch holds (pos and ent tables, ybuf, x rows; the kernels trap
# above). pf_plan costs a row max(PF_ROUTE_COST * routes, PF_TOKEN_COST) and cuts ranges of cost <= PF_LIMIT, so
# each range fits both (the guard below). PF_ONE_M: the most rows whose routes always fit one launch.
PF_TOKENS = 16384
PF_EMAX = 24576
PF_JMAX = 64 + PF_EMAX // 128 + 8
PF_XROWS = PF_EMAX + 8 * PF_JMAX
PF_DEFINES = ("-DMSM_PF=1", f"-DMSM_PF_TOKENS={PF_TOKENS}", "-DMSM_PF2=1", f"-DMSM_PF_EMAX={PF_EMAX}")
PF_TOKEN_COST, PF_ROUTE_COST, PF_SLACK = 5120, 4096, 65536
PF_LIMIT = PF_TOKEN_COST * PF_TOKENS
PF_STEP = (PF_LIMIT - PF_SLACK) // (PF_ROUTE_COST * TOP_K)
PF_ONE_M = min(PF_TOKENS, PF_EMAX // TOP_K)
if PF_LIMIT // PF_ROUTE_COST > PF_EMAX or PF_ROUTE_COST * TOP_K > PF_SLACK or PF_STEP * PF_ROUTE_COST * TOP_K > PF_LIMIT - PF_SLACK or PF_TOKEN_COST > PF_ROUTE_COST * TOP_K:
 raise RuntimeError("muse_spark_wgs_moe: PF plan constants break the caps (tokens <= PF_TOKENS, routes <= EMAX)")
CPP_SRC_PF = r"""
#include <torch/extension.h>
void wgs_moe_run_pf(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                torch::Tensor tw, torch::Tensor out, torch::Tensor plan, int64_t k, int64_t lo, int64_t nloc,
                int64_t grid);
void wgs_moe_set_pdl(int64_t on);
void wgs_skew(torch::Tensor gids, torch::Tensor oa, torch::Tensor ptr, torch::Tensor wk, torch::Tensor ps, torch::Tensor lids,
              std::vector<torch::Tensor> ring, int64_t me, int64_t li, int64_t nl, int64_t grid);
"""
SK_NSLOT, SK_NB, SK_MIN, SK_NL = 32, 64, 3072, 64
SK_WK, SK_PST = 64 * 256 + 1 + 256 + 8 + 128 * 64, 2 + 64 + 64 * 256 + 512
if SK_MIN <= CHUNK_TOKENS:
 raise RuntimeError("SKEW-STEAL: SK_MIN must exceed CHUNK_TOKENS")
PER13, PER2 = 2 * HIDDEN * (HIDDEN // 2 + HIDDEN // 16), HIDDEN * (HIDDEN // 2 + HIDDEN // 16)
MAIN_DEFINES = ("-DMSM_NW=16", "-DMSM_FAST1=0", "-DMSM_EPI4=0", "-DMSM_WGS=1", "-DMSM_PRMTSC=1", "-DMSM_DQ7=1", "-DMSM_NS=3", "-DMSM_NSF=3")
CPP_SRC = r"""
#include <torch/extension.h>
void wgs_moe_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void wgs_moe_set_pdl(int64_t on);
"""
def _stored_pos():
 pos = {}
 for reg in range(4):
  for up in range(2):
   outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
   for b, o in outb.items():
    d = (0, 28, 22, 18 if b == 2 else 26)[reg]
    pos[(reg, up, b)] = (o + d) % 32
 assert sorted(pos.values()) == list(range(32))
 return pos
_POS = _stored_pos()
def _scatter_code_bits(word, code, reg, up):
 for b in range(4):
  word |= ((code >> b) & 1) << _POS[(reg, up, b)]
 return word
def _pack_codes_nat(codes, rows):
 c = codes.index_select(0, rows)
 nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
 nb = c.shape[0] // 16
 n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
 n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
 word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
 for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
  for up in range(2):
   word = _scatter_code_bits(word, n[..., h, q, up], reg, up)
 word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
 return word.contiguous().view(-1)
@functools.lru_cache(maxsize=None)
def _kperm_src_cpu():
 p = torch.arange(256)
 s, c = p >> 4, p & 15
 lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
 k = 16 * (4 * t + j) + 4 * lg + i
 assert sorted(k.tolist()) == list(range(256))
 return k
def _kperm_codes(codes):
 rows, k = codes.shape[0], codes.shape[1] * 2
 nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(rows, k // 256, 256)
 nib = nib.index_select(2, _kperm_src_cpu().to(codes.device)).reshape(rows, k // 2, 2)
 return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
def _kperm_rows(rows_a):
 r = rows_a.view(-1, 2, 8)
 gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
 p = torch.arange(gate.numel(), device=rows_a.device)
 cm = (p >> 8) * 256 + _kperm_src_cpu().to(rows_a.device)[p & 255]
 return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)
def _wgs_copy(codes, sf, rows):
 wn = _pack_codes_nat(_kperm_codes(codes), rows)
 r = rows.numel()
 nb, nub = r // 16, r // 256
 w = wn.view(nb, 8, 8, 8, 4, 4)
 w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
 w = w.view(nub, 4, 4, 16, 4, 4, 32)
 w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
 cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
 s = sf.view(torch.uint8).index_select(0, rows)
 s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
 s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
 return torch.cat([cb, s], dim=3).contiguous().view(-1)
def gate_up_rows(inter: int, device=None) -> torch.Tensor:
 rb = torch.arange(inter // 8, device=device)
 g = torch.arange(8, device=device)
 rows_a = torch.stack((8 * rb[:, None] + g[None, :], inter + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
 return _kperm_rows(rows_a)
def zero_blocks_to_prmt(codes: torch.Tensor, sf: torch.Tensor):
 b = sf.view(torch.uint8)
 zero = (b == 0x00) | (b == 0x80)
 n = int(zero.sum())
 if n == 0:
  return codes, sf, 0
 rows = codes.shape[0]
 c = codes.view(rows, -1, 8).masked_fill(zero.unsqueeze(-1), 0).view(rows, -1)
 b2 = b.masked_fill(zero, 0x08)
 return c, b2.view(torch.float8_e4m3fn), n
def bad_scale_bytes(sf: torch.Tensor) -> int:
 b = sf.view(torch.uint8)
 return int(((b < 0x08) | (b > 0x7E)).sum())
def pack_expert(codes, sf, rows, chunk_rows=CONVERT_ROWS, out=None):
 total = rows.numel()
 assert total % 256 == 0 and chunk_rows % 256 == 0
 per_row = codes.shape[1] + sf.shape[1]
 if out is None:
  out = torch.empty(total * per_row, dtype=torch.uint8, device=codes.device)
 zeros = 0
 for r0 in range(0, total, chunk_rows):
  sel = rows[r0 : r0 + chunk_rows]
  c = codes.index_select(0, sel)
  s = sf.view(torch.uint8).index_select(0, sel).view(torch.float8_e4m3fn)
  c, s, nz = zero_blocks_to_prmt(c, s)
  zeros += nz
  bad = bad_scale_bytes(s)
  if bad:
   raise RuntimeError(
    f"muse_spark_wgs_moe: {bad} NVFP4 block-scale bytes outside 0x08..0x7E (subnormal, NaN or "
    "negative E4M3). The kernel's PRMT scale decode is exact only for positive normal scales, so this "
    "layer cannot run on it. Launch with the stock Marlin path (--moe-runner-backend marlin without "
    "this module) for this checkpoint."
   )
  ar = torch.arange(sel.numel(), device=codes.device)
  out[r0 * per_row : (r0 + sel.numel()) * per_row] = _wgs_copy(c, s, ar)
 return out, zeros
def eligible(layer) -> Optional[str]:
 cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
 checks = (
  (getattr(layer, "use_marlin", False), "not the Marlin backend"),
  (cap == (9, 0), f"device capability {cap} is not SM90"),
  (getattr(layer, "_expert_map", None) is not None, "no expert parallelism (no expert map)"),
  (layer.num_local_experts == LOCAL_EXPERTS, f"{layer.num_local_experts} local experts, not 32"),
  (layer.hidden_size == HIDDEN, f"expert hidden {layer.hidden_size}, not {HIDDEN}"),
  (layer.intermediate_size_per_partition == HIDDEN, "moe intermediate is not 4096"),
  (layer.top_k == TOP_K, f"top-{layer.top_k}, not top-8"),
 )
 for ok, why in checks:
  if not ok:
   return why
 return None
_SCRATCH: dict = {}
_GRID: dict = {}
def _scratch(device: torch.device):
 key = device.index if device.index is not None else torch.cuda.current_device()
 if key not in _SCRATCH:
  _SCRATCH[key] = [
   torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=device),
   torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=device),
   torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=device),
  ]
  _GRID[key] = torch.cuda.get_device_properties(device).multi_processor_count
 return _SCRATCH[key], _GRID[key]
_SCRATCH_PF: dict = {}
_PF_ONE: dict = {}
def _scratch_pf(device: torch.device):
 key = device.index if device.index is not None else torch.cuda.current_device()
 if key not in _SCRATCH_PF:
  grid = _scratch(device)[1]
  _SCRATCH_PF[key] = [
   torch.zeros(8 + 1024 + PF_EMAX, dtype=torch.int32, device=device),
   torch.zeros(PF_EMAX + PF_EMAX * HIDDEN // 2 + PF_JMAX * 32, dtype=torch.float32, device=device),
   torch.zeros(2 * PF_XROWS * HIDDEN, dtype=torch.bfloat16, device=device),
   torch.zeros(grid * (PF_TOKENS * TOP_K + PF_EMAX), dtype=torch.int16, device=device),
  ]
  one = torch.zeros((PF_ONE_M + 1, 2), dtype=torch.int32, device=device)
  one[:, 1] = torch.arange(PF_ONE_M + 1, device=device)
  _PF_ONE[key] = one
 return _SCRATCH_PF[key], _scratch(device)[1], _PF_ONE[key]
_RECLAIM = {"layers": 0, "stranded_max": 0}
def _release_previous_natives(dev: torch.device) -> None:
 if dev.type != "cuda":
  return
 torch.cuda.empty_cache()
 _RECLAIM["layers"] += 1
 stranded = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
 _RECLAIM["stranded_max"] = max(_RECLAIM["stranded_max"], stranded)
def _eps_define(eps: float) -> str:
 return f"-DMSM_POST_EPS={float(eps).hex()}f"
@functools.lru_cache(maxsize=None)
def _ext(eps: float, pf: bool = False, sw: tuple = ()):
 from sglang.srt.layers.muse_spark.muse_spark_ext_loader import load_inline_safe
 src = SRC_FILE.read_text()
 flags = [
  "-O3",
  "-gencode=arch=compute_90a,code=sm_90a",
  *(tuple(d.replace("-DMSM_NW=16", "-DMSM_NW=8") for d in MAIN_DEFINES) if pf else MAIN_DEFINES),
  _eps_define(eps),
  "-DMSM_NW_ONE=0.f",
  *(PF_DEFINES if pf else ()),
  *sw,
 ]
 cpp = CPP_SRC_PF if pf else CPP_SRC
 tag = hashlib.sha256(repr((src, cpp, flags)).encode()).hexdigest()[:20]
 ext = load_inline_safe(
  name=f"muse_spark_wgs_moe_{tag}",
  cpp_sources=cpp,
  cuda_sources=src,
  functions=["wgs_moe_run_pf", "wgs_skew", "wgs_moe_set_pdl"] if pf else ["wgs_moe_run", "wgs_moe_set_pdl"],
  extra_cuda_cflags=flags,
  verbose=False,
 )
 ext.wgs_moe_set_pdl(1)
 return ext
def _norm_eps(layer) -> Optional[float]:
 norm = getattr(layer, "post_expert_norm", None)
 eps = getattr(norm, "eps", None)
 return None if eps is None else float(eps)
@torch.no_grad()
def prepare_layer(layer) -> None:
 w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
 s13, s2 = layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
 g13, g2 = layer.gate_up_proj_weight_scale_2.data, layer.down_proj_weight_scale_2.data
 n, inter, hidden = w13.shape[0], w13.shape[1] // 2, w13.shape[2] * 2
 if (n, inter, hidden) != (LOCAL_EXPERTS, HIDDEN, HIDDEN) or tuple(w2.shape) != (n, HIDDEN, HIDDEN // 2):
  raise RuntimeError(f"muse_spark_wgs_moe: unexpected expert shapes {tuple(w13.shape)} / {tuple(w2.shape)}")
 for s, w in ((s13, w13), (s2, w2)):
  if s.dtype != torch.float8_e4m3fn or s.shape[-1] * 8 != w.shape[-1]:
   raise RuntimeError("muse_spark_wgs_moe: needs one FP8 E4M3 scale per 16 NVFP4 weights")
 dev = w13.device
 gate_gs = g13[:, 0] if g13.dim() == 2 else g13
 gs13 = gate_gs.to(torch.bfloat16).float().contiguous()
 gs2 = g2.reshape(-1).to(torch.bfloat16).float().contiguous()
 rows_a = gate_up_rows(HIDDEN, dev)
 rows_b = torch.arange(HIDDEN, device=dev)
 per13 = 2 * HIDDEN * (HIDDEN // 2 + HIDDEN // 16)
 per2 = HIDDEN * (HIDDEN // 2 + HIDDEN // 16)
 _release_previous_natives(dev)
 out13 = torch.empty(n * per13, dtype=torch.uint8, device=dev)
 out2 = torch.empty(n * per2, dtype=torch.uint8, device=dev)
 zeros = 0
 for e in range(n):
  _, z1 = pack_expert(w13[e], s13[e], rows_a, out=out13[e * per13 : (e + 1) * per13])
  _, z2 = pack_expert(w2[e], s2[e], rows_b, out=out2[e * per2 : (e + 1) * per2])
  zeros += z1 + z2
 for name in (
  "gate_up_proj",
  "down_proj",
  "gate_up_proj_weight_scale",
  "down_proj_weight_scale",
  "gate_up_proj_weight_scale_2",
  "down_proj_weight_scale_2",
 ):
  if name in layer._parameters:
   del layer._parameters[name]
 layer.register_buffer("wgs_w13", out13, persistent=False)
 layer.register_buffer("wgs_w2", out2, persistent=False)
 layer.register_buffer("wgs_gs13", gs13, persistent=False)
 layer.register_buffer("wgs_gs2", gs2, persistent=False)
 layer.register_buffer("wgs_placeholder", torch.zeros(16, dtype=torch.uint8, device=dev), persistent=False)
 _scratch(dev)
 _scratch_pf(dev)
 if _skew_on():
  _skew_setup(layer)
 eps = _norm_eps(layer)
 if eps is not None:
  _ext(eps)
  _ext(eps, True)
  _log_pf_ready()
 if zeros:
  logger.info("muse_spark_wgs_moe: %d all-zero NVFP4 blocks rewritten for the PRMT decode (lossless)", zeros)
 global _PREPARED_LAYERS
 _PREPARED_LAYERS += 1
 _log_once()
_PREPARED_LAYERS = 0
_SKEW: dict = {"refs": [], "ag": False, "nl": 0}
def _skew_on() -> bool:
 from sglang.srt.environ import envs
 return envs.SGLANG_MUSE_SKEW_STEAL.get()
def steals(layer, m: int) -> bool:
 return _SKEW["ag"] and SK_MIN <= m <= 65535 and getattr(layer, "skew_ptr", None) is not None
def _skew_setup(layer) -> None:
 import torch.distributed as dist
 from torch.multiprocessing.reductions import reduce_tensor
 from sglang.srt.runtime_context import get_parallel
 g = get_parallel().tp_group
 if g.world_size != 8 or layer._expert_map.numel() != 8 * LOCAL_EXPERTS:
  raise RuntimeError(
   f"SKEW-STEAL needs EP8 x 32 experts (tp {g.world_size}, {layer._expert_map.numel()} experts); "
   "launch with SGLANG_MUSE_SKEW_STEAL=0 for this topology"
  )
 ts = (layer.wgs_w13, layer.wgs_w2, layer.wgs_gs13, layer.wgs_gs2)
 dev, got = layer.wgs_w13.device.index, [None] * 8
 dist.all_gather_object(got, ([reduce_tensor(t) for t in ts], layer._expert_map.cpu(), dev), group=g.cpu_group)
 me, own, ptr = g.rank_in_group, torch.full((8 * LOCAL_EXPERTS,), -1, dtype=torch.int16), []
 if len({x[2] for x in got}) != 8:
  raise RuntimeError(f"SKEW-STEAL needs the 8 ranks on 8 distinct visible GPUs, got {[x[2] for x in got]}")
 for r, (red, emap, pd) in enumerate(got):
  peer = ts if r == me else [_skew_open(fn, a, dev, pd) for fn, a in red]
  _SKEW["refs"].append(peer)
  ptr.append([t.data_ptr() for t in peer])
  hit = emap >= 0
  if (own[hit] >= 0).any():
   raise RuntimeError(f"SKEW-STEAL: rank {r}'s expert map overlaps another rank's")
  own[hit] = (r * LOCAL_EXPERTS + emap[hit]).to(torch.int16)
 if (own < 0).any():
  raise RuntimeError("SKEW-STEAL: the 8 expert maps do not cover every expert once")
 dev, li = layer.wgs_w13.device, _SKEW["nl"]
 if li >= SK_NL:
  raise RuntimeError(f"SKEW-STEAL: more than {SK_NL} WGS MoE layers; set SGLANG_MUSE_SKEW_STEAL=0")
 layer.register_buffer("skew_ptr", torch.tensor(ptr, dtype=torch.int64, device=dev), persistent=False)
 _SKEW["me"], _SKEW["nl"], layer.skew_li = me, li + 1, li
 _skew_scratch(dev)[3][li].copy_(own)
def _skew_open(fn, a, dev: int, pd: int):
 """Open a peer tensor in this GPU's context. torch opens it with cudaIpcMemLazyEnablePeerAccess, as stock's custom
    all-reduce does; no cudaDeviceEnablePeerAccess, which would make a context on the peer (+524 MiB each, MEASURED)."""
 if not torch.cuda.can_device_access_peer(dev, pd):
  raise RuntimeError(f"SKEW-STEAL: no peer access {dev}->{pd}; set SGLANG_MUSE_SKEW_STEAL=0")
 a = list(a)
 if a[6] != pd:
  raise RuntimeError(f"SKEW-STEAL: IPC rebuild device {a[6]!r} != {pd}")
 a[6] = dev
 return fn(*a)
def _skew_scratch(dev: torch.device):
 """Per GPU, allocated at load (inside load_model, so the KV pool is sized after it and pays for it): the arena
    the first prefill chunk, the fitted copies; nothing outlives the process) and the 64 layers' expert owners."""
 key = dev.index if dev.index is not None else torch.cuda.current_device()
 if key not in _SKEW:
  u8, i32 = dict(dtype=torch.uint8, device=dev), dict(dtype=torch.int32, device=dev)
  _SKEW[key] = (
   [torch.empty(SK_NSLOT * PER13, **u8), torch.empty(SK_NSLOT * PER2, **u8),
    torch.zeros(32 + SK_NSLOT, dtype=torch.float32, device=dev),
    torch.zeros(32 + SK_NSLOT, dtype=torch.float32, device=dev)],
   torch.zeros(SK_WK, **i32), torch.zeros(SK_PST, **i32),
   torch.zeros(SK_NL, 256, dtype=torch.int16, device=dev),
  )
  logger.info("SKEW-STEAL ready: rank %d arena slots=%d MiB=%.1f", _rank(), SK_NSLOT, SK_NSLOT * (PER13 + PER2) / 2**20)
 return _SKEW[key]
def skew_reset() -> None:
 for k, v in _SKEW.items():
  if isinstance(k, int):
   v[2].zero_()
 torch.cuda.synchronize()
def _rank() -> int:
 import torch.distributed as dist
 return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
@functools.lru_cache(maxsize=None)
def log_engaged(eps: float) -> None:
 logger.info(
  "MOE-LARGE-M-PORT engaged: rank %d use_wgs_moe=True post_expert_norm=weight-first eps=%r layers_prepared=%d",
  _rank(),
  eps,
  _PREPARED_LAYERS,
 )
 logger.info("WGS-MEM-RECLAIM: rank %d releases=%d stranded_max_MiB=%.1f", _rank(), _RECLAIM["layers"], _RECLAIM["stranded_max"] / 2**20)
@functools.lru_cache(maxsize=None)
def _log_pf_ready() -> None:
 logger.info(
  "MOE-LARGE-M-PF ready: rank %d pf_tokens=%d route_cap=%d (prefill M > %d runs the PF build) PF-MOE-2X",
  _rank(),
  PF_TOKENS,
  PF_EMAX,
  CHUNK_TOKENS,
 )
_PF_ENGAGED = False
def _log_pf_engaged(m: int, launches: int) -> None:
 global _PF_ENGAGED
 if _PF_ENGAGED:
  return
 _PF_ENGAGED = True
 logger.info(
  "MOE-LARGE-M-PF engaged: rank %d pf_tokens=%d route_cap=%d first_m=%d launches=%d",
  _rank(),
  PF_TOKENS,
  PF_EMAX,
  m,
  launches,
 )
@functools.lru_cache(maxsize=None)
def _log_staged() -> None:
 logger.info("MEMCPY-T128-MOE staged wgs output: rank %d", _rank())
@functools.lru_cache(maxsize=None)
def _log_once() -> None:
 logger.info(
  "Muse NVFP4 experts on the persistent RS-wgmma kernel (MOE-LARGE-M-PORT, %s); Marlin copy not built",
  hashlib.sha256(SRC_FILE.read_bytes()).hexdigest()[:16],
 )
def forward(
 layer,
 hidden_states: torch.Tensor,
 topk_scores: torch.Tensor,
 local_topk_ids: torch.Tensor,
 norm_weight: torch.Tensor,
 eps: float,
 out: Optional[torch.Tensor] = None,
 gids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
 x = hidden_states.contiguous()
 m = x.shape[0]
 if out is None:
  out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=x.device)
 else:
  if (tuple(out.shape) != (m, HIDDEN) or out.dtype != torch.bfloat16 or not out.is_contiguous() or out.data_ptr() % 16):
   raise ValueError(
    f"muse_spark_wgs_moe: out must be a contiguous 16 B-aligned {(m, HIDDEN)} bfloat16 tensor, got "
    f"{tuple(out.shape)} {out.dtype} contiguous={out.is_contiguous()} ptr%16={out.data_ptr() % 16}"
   )
  _log_staged()
 if m == 0:
  return out
 if x.dtype != torch.bfloat16 or norm_weight.dtype != torch.bfloat16 or local_topk_ids.shape[1] != TOP_K:
  raise RuntimeError("muse_spark_wgs_moe: needs BF16 activations / norm weight and top-8 ids")
 ids = local_topk_ids.to(torch.int32).contiguous()
 if ids.data_ptr() & 15:
  ids = ids.clone()
 tw = topk_scores.to(torch.float32).contiguous()
 ph = layer.wgs_placeholder
 w = [ph, ph, layer.wgs_gs13, ph, ph, layer.wgs_gs2, ph, norm_weight.contiguous(), ph, ph, ph, ph, layer.wgs_w13, layer.wgs_w2]
 if m > CHUNK_TOKENS:
  return _run_pf(w, x, ids, tw, out, float(eps), None if gids is None else (layer, gids))
 return _run_main(w, x, ids, tw, out, float(eps))
def _run_main(w, x, ids, tw, out, eps: float) -> torch.Tensor:
 scratch, grid = _scratch(x.device)
 ext = _ext(eps)
 m = x.shape[0]
 for m0 in range(0, m, CHUNK_TOKENS):
  m1 = min(m, m0 + CHUNK_TOKENS)
  ext.wgs_moe_run(w, scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], 0, LOCAL_EXPERTS, grid)
 return out
def pf_launches(m: int) -> int:
 return -(-m // PF_STEP)
def pf_plan(ids: torch.Tensor, nloc: int = LOCAL_EXPERTS):
 """Device plan for the PF build (torch ops, no host sync); the launch count depends on M only (pf_launches)."""
 m = ids.shape[0]
 n = pf_launches(m)
 loc = ((ids >= 0) & (ids < nloc)).sum(dim=1, dtype=torch.int64)
 cinc = torch.cumsum(torch.clamp(loc * PF_ROUTE_COST, min=PF_TOKEN_COST), 0)
 ct = cinc[-1]
 n_used = torch.div(ct + (PF_LIMIT - PF_SLACK - 1), PF_LIMIT - PF_SLACK, rounding_mode="floor")
 if m <= PF_TOKENS:
  n_used = torch.where(loc.sum() <= PF_EMAX, torch.ones_like(n_used), n_used)
 targets = torch.div(torch.arange(n + 1, dtype=torch.int64, device=ids.device) * ct, n_used, rounding_mode="floor")
 plan = torch.searchsorted(cinc, targets, right=True).clamp_(max=m)
 return plan.to(torch.int32), n
def _run_pf(w, x, ids, tw, out, eps: float, sk=None) -> torch.Tensor:
 scratch, grid, one = _scratch_pf(x.device)
 ext = _ext(eps, True)
 m = x.shape[0]
 nloc = LOCAL_EXPERTS
 if sk is not None:
  ring, wk, ps, oa = _skew_scratch(x.device)
  ids = torch.empty_like(sk[1])
  ext.wgs_skew(sk[1], oa, sk[0].skew_ptr, wk, ps, ids, ring, _SKEW["me"], sk[0].skew_li, _SKEW["nl"], grid)
  w = list(w)
  w[2], w[5], w[8], w[9] = ring[2], ring[3], ring[0], ring[1]
  nloc += SK_NSLOT
 # m <= PF_ONE_M without SKEW: the call holds <= PF_EMAX routes, so pf_plan's one non-empty range is [0, m] for any
 # routing and its other ranges are launches that return before any read or write. Row m of the load-time table is
 # that plan: same kernels, rows and plan values, no planner ops, no empty launches. With SKEW the ids are the
 # rewritten 64-wide local ids, so pf_plan(ids, nloc) plans them.
 plan, n = (one[m], 1) if sk is None and m <= PF_ONE_M else pf_plan(ids, nloc)
 _log_pf_engaged(int(x.shape[0]), n)
 for k in range(n):
  ext.wgs_moe_run_pf(w, scratch, x, ids, tw, out, plan, k, 0, nloc, grid)
 return out
