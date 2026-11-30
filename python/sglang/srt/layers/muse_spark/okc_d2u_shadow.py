import logging
import os
from functools import cache
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline
from sglang.srt import okc_flags
K = 4
ALPHA = 32
MIN_TOKENS = 12288
NAMES = ("w13_weight", "w2_weight", "w13_weight_scale_2", "w2_weight_scale_2")
_disabled = False
_warned = False
_arenas = {}
_leases = []
logger = logging.getLogger(__name__)
_CPP = r"""
#include <torch/extension.h>
torch::Tensor ipc_empty(std::vector<int64_t> shape, int64_t device, bool fp32);
std::vector<uint8_t> ipc_export(torch::Tensor bank);
int64_t ipc_open(std::vector<uint8_t> bytes, int64_t device);
void ipc_close(int64_t ptr, int64_t device);
bool is_capturing(int64_t device);
void stable_hist(torch::Tensor ids, torch::Tensor local_pos, torch::Tensor blocks, torch::Tensor counts);
void assign(torch::Tensor cnt, torch::Tensor a, torch::Tensor b, torch::Tensor slots,
 int64_t rank, int64_t alpha, int64_t cap);
void pull(torch::Tensor peers, torch::Tensor slots, torch::Tensor w13,
 torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, int64_t ctas);
"""
@cache
def extension():
 return load_inline(
  "okc_d2u_shadow_ipc_v4",
  cpp_sources=_CPP,
  cuda_sources=Path(__file__).with_suffix(".cu").read_text(),
  functions=["ipc_empty", "ipc_export", "ipc_open", "ipc_close", "is_capturing", "stable_hist", "assign", "pull"],
  extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
  extra_cflags=["-O3", "-std=c++20"],
  )
def enabled():
 return not _disabled and okc_flags.get("OKC_D2U_SHADOW") == "1"
def _disable(reason):
 global _disabled, _warned
 _disabled = True
 if not _warned:
  logger.warning("E9 shadow disabled; using E8: %s", reason)
  _warned = True
def bank_empty(shape, device, dtype):
 if enabled():
  try:
   return extension().ipc_empty(list(shape), device.index, dtype == torch.float32)
  except Exception as exc:
   _disable(str(exc))
 return torch.empty(shape, device=device, dtype=dtype)
def _exchange(value, group):
 out = []
 with torch.inference_mode(False):
  for src in torch.distributed.get_process_group_ranks(group):
   box = [value if torch.distributed.get_rank() == src else None]
   torch.distributed.broadcast_object_list(box, src=src, group=group, device="cpu")
   out.append(box[0])
 return out
def _arena(device):
 key = device.index
 if key not in _arenas:
  _arenas[key] = dict(
   w13=torch.empty((K, 64, 64, 4608), device=device, dtype=torch.uint8),
   w2=torch.empty((K, 32, 64, 4608), device=device, dtype=torch.uint8),
   gs13=torch.empty(K, device=device, dtype=torch.float32),
   gs2=torch.empty(K, device=device, dtype=torch.float32),
   stream=torch.cuda.Stream(device=device),
   released=torch.cuda.Event(),
   used=False,
   )
 return _arenas[key]
def prepare(layer, state, group=None):
 try:
  return _prepare(layer, state, group)
 except Exception as exc:
  _disable(str(exc))
  return None
def _prepare(layer, state, group):
 if group is None:
  from sglang.srt.distributed import get_tp_group
  group = get_tp_group()
 if group.world_size != 8:
  _disable("TP world size must be 8")
  return None
 device = layer.w13_weight.device
 banks = [getattr(layer, name) for name in NAMES]
 handles, reason = None, None
 try:
  if not enabled():
   raise ValueError("shadow unavailable or disabled locally")
  rank = group.rank_in_group
  expected = torch.full((256,), -1, dtype=torch.int32)
  expected[32 * rank : 32 * rank + 32] = torch.arange(32, dtype=torch.int32)
  if not state["direct_finalize"] or not torch.equal(state["expert_map"].cpu(), expected):
   raise ValueError("requires canonical EP8 map and direct finalize")
  if state["order"] not in (0, 1, 2) or state["mod"].workspace_layout_version() != 1:
   raise ValueError("unrecognized gather workspace layout")
  shapes = [(32, 64, 64, 4608), (32, 32, 64, 4608), (32,), (32,)]
  for i, (bank, shape) in enumerate(zip(banks, shapes)):
   dtype = torch.uint8 if i < 2 else torch.float32
   if (
    tuple(bank.shape) != shape
    or bank.dtype != dtype
    or bank.device != device
    or not bank.is_contiguous()
    ):
    raise ValueError("unexpected bank layout")
  torch.cuda.synchronize(device)
  handles = [extension().ipc_export(bank) for bank in banks]
 except Exception as exc:
  reason = str(exc)
 exports = _exchange((reason, handles), group.cpu_group)
 if any(item[0] is not None for item in exports):
  _disable(str([item[0] for item in exports if item[0] is not None]))
  return None
 opened = []
 result, reason = None, None
 try:
  mod = extension()
  pointers = []
  for peer, (_, hs) in enumerate(exports):
   ptrs = []
   for bank, handle in zip(banks, hs):
    ptr = bank.data_ptr() if peer == rank else mod.ipc_open(handle, device.index)
    if peer != rank:
     opened.append(ptr)
    ptrs.append(ptr)
   pointers.append(ptrs)
  ctas = int(os.environ.get("OKC_D2U_SHADOW_CTAS", "32"))
  if not (4 <= ctas <= 128 and ctas % 4 == 0):
   raise ValueError("SHADOW_CTAS must be a multiple of 4 in [4,128]")
  min_tokens = int(os.environ.get("OKC_D2U_SHADOW_MIN_TOKENS", str(MIN_TOKENS)))
  if min_tokens < 1024:
   raise ValueError("SHADOW_MIN_TOKENS must be >=1024")
  result = dict(rank=rank, mod=mod, peers=torch.tensor(pointers, device=device, dtype=torch.int64),
   arena=_arena(device), ctas=ctas, min_tokens=min_tokens)
 except Exception as exc:
  reason = str(exc)
 votes = _exchange(reason, group.cpu_group)
 if any(item is not None for item in votes):
  for ptr in opened:
   try:
    extension().ipc_close(ptr, device.index)
   except Exception:
    pass
  _disable(str([item for item in votes if item is not None]))
  return None
 _leases.append((banks, opened))
 return result
