from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
 from tvm_ffi.module import Module

HIDDEN = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
# The largest call of the decode kernel: the last config's pair table (MW 40) holds 40 x 32 tokens; larger calls
# take the S6 prefill kernel. A table limit, not a measured crossover.
MAX_TOKENS = 1280
SPARE_SMS = 8
_CONFIGS: Tuple[Tuple[int, Tuple[int, int, int]], ...] = (
 (32, (4, 4, 1)),
 (64, (4, 4, 2)),
 (128, (8, 3, 4)),
 (256, (8, 3, 8)),
 (512, (8, 3, 16)),
 (768, (8, 3, 24)),
 (1024, (8, 3, 32)),
 (MAX_TOKENS, (8, 3, 40)),
)
wide_copies = False
_CTR_INTS = 65536 + 16384 + 64
_scratch: Dict[torch.device, Tuple[torch.Tensor, ...]] = {}


@cache_once
def _jit_module() -> Module:
 if torch.cuda.get_device_capability()[0] != 9:
  raise RuntimeError("muse_spark_moe_s6 requires SM90 (Hopper)")
 return load_jit(
  "muse_spark_moe_s6",
  cuda_files=["muse_spark/muse_spark_moe_s6.cuh"],
  cuda_wrappers=[
   (f"run_{max_tokens}", f"MuseSparkMoeS6<{', '.join(map(str, cfg))}>::run")
   for max_tokens, cfg in _CONFIGS
  ],
 )


@cache_once
def _runners() -> Tuple[Tuple[int, Callable], ...]:
 module = _jit_module()
 return tuple(
  (max_tokens, getattr(module, f"run_{max_tokens}")) for max_tokens, _ in _CONFIGS
 )


def _stage_scratch_bytes() -> int:
 need = 0
 for max_tokens, (nt, _, _) in _CONFIGS:
  tile_tokens = 8 * nt
  tiles = LOCAL_EXPERTS + (max_tokens * TOP_K + tile_tokens - 1) // tile_tokens
  need = max(need, tiles * 16 * tile_tokens * (256 * 2 + 16))
 return need


def make_scratch(device: torch.device) -> Tuple[torch.Tensor, ...]:
 scratch = _scratch.get(device)
 if scratch is None:
  sms = torch.cuda.get_device_properties(device).multi_processor_count
  pairs = MAX_TOKENS * TOP_K
  stage_elems = _stage_scratch_bytes() // 2

  def zeros(n: int, dtype: torch.dtype) -> torch.Tensor:
   return torch.zeros(n, dtype=dtype, device=device)

  scratch = (
   zeros(stage_elems, torch.bfloat16),
   zeros(stage_elems, torch.bfloat16),
   zeros(pairs * HIDDEN, torch.float32),
   zeros(pairs * HIDDEN, torch.bfloat16),
   zeros(_CTR_INTS, torch.int32),
   zeros(sms * 64 * 1040 // 4, torch.int32),
   zeros(sms * 40 * 256 * 3 + 16, torch.uint8),
   zeros(0, torch.int32),
   zeros(0, torch.uint8),
   sms - SPARE_SMS,
  )
  _scratch[device] = scratch
 return scratch


def warm(device: torch.device) -> None:
 _runners()
 make_scratch(device)


def release(device: torch.device) -> None:
 _scratch.pop(device, None)


def scratch_bytes(device: torch.device) -> int:
 return sum(t.nbytes for t in _scratch.get(device, ())[:-1])


def moe_forward(
 x: torch.Tensor,
 topk_ids: torch.Tensor,
 topk_weights: torch.Tensor,
 out: torch.Tensor,
 w13: torch.Tensor,
 w2: torch.Tensor,
 gs13: torch.Tensor,
 gs2: torch.Tensor,
 norm_weight: torch.Tensor,
 local_start: int,
 copies: Tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
 num_tokens = x.shape[0]
 *buffers, grid = make_scratch(x.device)
 if copies is not None and (num_tokens <= _CONFIGS[0][0] or wide_copies and num_tokens > 512):
  buffers[-2:] = copies
 for max_tokens, run in _runners():
  if num_tokens <= max_tokens:
   run(
    x,
    topk_ids,
    topk_weights,
    out,
    w13,
    w2,
    gs13,
    gs2,
    norm_weight,
    *buffers,
    local_start,
    grid,
   )
   return out
 raise ValueError(f"muse_spark_moe_s6: {num_tokens} tokens > {MAX_TOKENS}")
