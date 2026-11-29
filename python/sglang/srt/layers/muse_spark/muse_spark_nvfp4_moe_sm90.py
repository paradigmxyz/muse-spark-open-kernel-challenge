"""NVFP4 W4A16 expert kernels for Muse Spark on sm_90a (H100 / H200), in place of
MuseSpark1xFp4Experts._forward_marlin. When every TP rank could build, the Marlin repack is skipped and the natives
are freed (one copy of the experts, 864 MiB a layer like Marlin's).
Numerics follow stock's Marlin path: one global scale per expert (the gate column of
gate_up_proj_weight_scale_2: the post-expert RMSNorm cancels the up rows' 1/r gain, see muse_spark_fp4_moe.py),
BF16 x 2^119 at load, applied to the BF16-rounded FP32 accumulator by a BF16 multiply; BF16 activations,
FP32 accumulate, the weight-first post-expert norm (set_norm), the weighted sum over each token's local slots.
"""

import logging

import torch

from sglang.srt.distributed import all_tp_ranks
from sglang.srt.layers.muse_spark import muse_spark_moe_share
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    nvfp4_marlin_process_global_scale,
)

# fmt: off

_LOGGED = {"shape": False, "exact": 0}
_LOG = logging.getLogger(__name__)

# the post-norm epsilon baked into the kernels: the "+ 1e-8f" in moe_final and the down epilogues
KERNEL_EPS = 1e-8

def _kernels():
  """(decode, prefill) kernel modules, imported on first use: importing them needs CUDA."""
  from sglang.srt.layers.muse_spark import (
      muse_spark_nvfp4_moe_sm90_decode,
      muse_spark_nvfp4_moe_sm90_prefill,
  )

  return muse_spark_nvfp4_moe_sm90_decode, muse_spark_nvfp4_moe_sm90_prefill

def build(layer) -> bool:
  """Pack this layer's local experts into the kernels' layout (call while the native HF parameters
    exist). True = the kernels took the layer."""
  dec, pf = _kernels()
  n, kd = dec.N_LOCAL, dec.KD
  shape = {
    "num_local_experts": layer.num_local_experts, "hidden_size": layer.hidden_size,
    "intermediate_size_per_partition": layer.intermediate_size_per_partition,
    "top_k": layer.top_k, "params_dtype": layer.params_dtype,
  }
  # the shape the kernels are compiled for; they read and write BF16 activations only
  want = {
    "num_local_experts": n, "hidden_size": kd,
    "intermediate_size_per_partition": kd, "top_k": dec.TOP_K,
    "params_dtype": torch.bfloat16,
  }
  if (shape != want or tuple(layer.gate_up_proj.shape) != (n, 2 * kd, kd // 2) or tuple(layer.down_proj.shape) != (n, kd, kd // 2)):
    if not _LOGGED["shape"]:  # never read past the packed experts
      _LOG.warning(
        f"muse_spark_nvfp4_moe_sm90: MoE layer outside the kernels' shape ({shape}, "
        f"gate_up {tuple(layer.gate_up_proj.shape)}, down {tuple(layer.down_proj.shape)}; "
        f"they need {want}): stock Marlin for every such layer"
      )
      _LOGGED["shape"] = True
    return False
  weights = {
    "w13": layer.gate_up_proj.data,  # gate rows then up rows
    "w13_sf": layer.gate_up_proj_weight_scale.data,  # float8_e4m3fn [n, 2I, H/16]
    # Marlin's global scales by stock's own preprocessing (prepare_moe_nvfp4_layer_for_marlin;
    # gate / up: the gate column); prepare() widens them to FP32.
    "w13_gs": nvfp4_marlin_process_global_scale(
      layer.gate_up_proj_weight_scale_2.data[:, 0].to(layer.params_dtype)
    ),
    "w2": layer.down_proj.data,
    "w2_sf": layer.down_proj_weight_scale.data,  # float8_e4m3fn [n, H, I/16]
    "w2_gs": nvfp4_marlin_process_global_scale(
      layer.down_proj_weight_scale_2.data.to(layer.params_dtype)
    ),
    "post_norm_w": torch.zeros(
      layer.hidden_size, dtype=torch.bfloat16, device=layer.gate_up_proj.device
    ),
  }
  st = pf.prepare(weights)
  dec.init_state(st)
  if not st["fast"]:
    # exponent-0 scale bytes: this layer's prefill decodes scales with the exact PTX cvt
    _LOGGED["exact"] += 1
    _LOG.warning(
      f"muse_spark_nvfp4_moe_sm90: MoE layer {_LOGGED['exact']} with exponent-0 scale bytes "
      "uses the exact scale decode at prefill"
    )
  st["local"] = (int(layer.local_expert_offset), int(layer.num_local_experts))
  layer._sm90_moe = st
  return True

def set_norm(layer, post_expert_norm) -> None:
  """The post-expert RMSNorm (set after load): the kernels bake in eps 1e-8 and the weight-first form;
    any other is refused (enable() keeps Marlin)."""
  st = layer._sm90_moe
  if (
    st is not None
    and post_expert_norm is not None
    and st.get("norm_id") != id(post_expert_norm)
  ):
    layer.set_post_expert_norm(post_expert_norm)
    if not layer._post_expert_norm_weight_first:
      raise ValueError(
        "muse_spark_nvfp4_moe_sm90 runs the weight-first post-expert norm "
        "(MuseSpark1xRMSNormWithInputScale); this module is the standard form"
      )
    if layer._post_expert_norm_eps != KERNEL_EPS:
      raise ValueError(
        f"muse_spark_nvfp4_moe_sm90 runs the post-expert norm at eps {KERNEL_EPS}; "
        f"this module has eps {layer._post_expert_norm_eps}"
      )
    # the BF16 weight stock's fused finalize reads
    st["nw1"] = layer._post_expert_norm_weight.contiguous()
    st["norm_id"] = id(post_expert_norm)

# a TP vote failed: this and every later layer stay on stock Marlin, on every rank
_off = False

def enable(layer) -> bool:
  """Take this layer if every TP rank can: build(), set_norm() and, on the first layer, warmup().
    A rank where one raises votes no (a warning, not a failed load): all ranks then keep stock Marlin
    for this layer and every later one."""
  global _off
  if _off:
    return False
  try:
    ok = build(layer)
    if ok:
      set_norm(layer, layer.post_expert_norm)
      warmup(layer)
  except Exception as exc:  # noqa: BLE001 - this rank votes no
    ok = False
    _LOG.warning("muse_spark_nvfp4_moe_sm90 is unusable on this rank: %r", exc)
  if not all_tp_ranks(ok, "muse_spark_nvfp4_moe_sm90"):
    _off = True
    layer._sm90_moe = None
    # what the failed attempt left cached goes back to Marlin's repack and the KV pool
    torch.cuda.empty_cache()
  else:
    muse_spark_moe_share.register(layer._sm90_moe)
  return not _off

def pre_norm_local(layer, hidden_states, pre_expert_norm):
  """SP prefill: forward()'s pre-expert norm on this rank's own rows, before the gather (stock's order
    in _forward_sp_experts). Row by row, so each row gets the bits forward() would give it, once.
    None: forward() runs the norm (no kernel state, no weight, rows not BF16, or no rows)."""
  if pre_expert_norm is None or getattr(layer, "_sm90_moe", None) is None:
    return None
  w = layer._pre_norm_weight(pre_expert_norm)
  if (w is None or hidden_states.dtype != torch.bfloat16 or hidden_states.shape[0] == 0):
    return None
  from sgl_kernel import rmsnorm

  # forward() sees the gathered rows contiguous: the same call on contiguous rows
  return rmsnorm(hidden_states.contiguous(), w, pre_expert_norm.eps)

def pull_shard(layer, hidden_states, pre_expert_norm, num_tokens: int):
  """SP prefill, when forward() will run the share on num_tokens rows (keep the two in step): publish()
    writes pre_norm_local's rows for the pull and the model skips their all-gather. None: gather as before."""
  share, S = muse_spark_moe_share, muse_spark_moe_share._S
  if not (share.PULL and S and _warmed and not _off and share.live() and share.T_MIN <= num_tokens <= S["tmax"]):
    return None
  w = None if pre_expert_norm is None or getattr(layer, "_sm90_moe", None) is None else layer._pre_norm_weight(pre_expert_norm)
  if w is None or hidden_states.dtype != torch.bfloat16 or hidden_states.shape[0] == 0:
    return None
  return share.publish(hidden_states, w, pre_expert_norm.eps)

def forward(layer, hidden_states, topk_scores, topk_ids, pre_expert_norm=None) -> torch.Tensor:
  """[T, H] BF16: the local experts' post-norm weighted sum, as _marlin_expert_outputs + the fused
    finalize."""
  st = layer._sm90_moe
  lo = st["local"][0]
  t = topk_ids.shape[0]  # routes are gathered; hidden_states may be pull_shard()'s rows
  if t == 0:  # an empty batch: Marlin's copy no longer exists to take it
    return hidden_states.new_zeros((0, hidden_states.shape[1]))
  if pre_expert_norm is not None:
    w = layer._pre_norm_weight(pre_expert_norm)
    if (w is not None and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()):
      # sgl_kernel exists only in GPU builds
      from sgl_kernel import rmsnorm

      # FP32 math, one rounding (F.rms_norm rounds twice)
      hidden_states = rmsnorm(hidden_states, w, pre_expert_norm.eps)
    else:
      hidden_states = pre_expert_norm(hidden_states)
  hidden_states, ids, weights = (
    hidden_states.contiguous(), topk_ids.to(torch.int32).contiguous(),
    topk_scores.to(torch.float32).contiguous(),
  )
  dec, pf = _kernels()
  if t >= pf.LARGE_MIN:
    share = muse_spark_moe_share
    if share.ON and _warmed and not _off and share.live():
      if share._S is None:
        share.setup(pf, st)  # once, at the first such call after load (in the boot): every rank is at it
      if t >= share.T_MIN:
        return share.forward(pf, st, hidden_states, ids, weights, lo)
    return pf.experts(hidden_states, pf.route_prep(ids, weights, lo, st), st)
  return dec.kernel_fn(hidden_states, ids, weights, lo, st)

# warmup(layer) runs once, on the first MoE layer: forward() at the first T of every kernel set, so no kernel
# compiles later, then empty_cache() (graph capture can't reuse the general pool's cached blocks). T above the
# server's largest prefill batch is skipped, so the dummies stay within SGLang's activation headroom.
_warmed = False

def _warm_cap() -> int:
  """Stock's own activation-reserve rule: chunked_prefill_size if > 0, else max_prefill_tokens;
    2048 (stock's floor) if unknown."""
  # imported on use, as stock's layers do (dp_attention.py): it pulls in server_args
  from sglang.srt.runtime_context import get_schedule

  try:
    s = get_schedule()
    return (int(s.chunked_prefill_size) if s.chunked_prefill_size and s.chunked_prefill_size > 0 else int(s.max_prefill_tokens))
  except ValueError as exc:
    _LOG.warning(
      "muse_spark_nvfp4_moe_sm90 warmup: server prefill size unknown (%r); using 2048",
      exc,
    )
    return 2048

def warmup(layer) -> None:
  global _warmed
  st = layer._sm90_moe
  if (_warmed or st is None or "nw1" not in st or torch.cuda.is_current_stream_capturing()):
    return  # never inside a CUDA graph capture: retry on the next uncaptured call
  g = torch.Generator(device=st["nw1"].device).manual_seed(0)
  cap = _warm_cap()
  dec, pf = _kernels()
  k = dec.TOP_K
  for t in (t for t in dec.WARM_T + (pf.LARGE_MIN, pf.N48_MIN, pf.A2P_MIN_PAIRS // k) if t <= cap):
    ids = torch.argsort(torch.rand(t, layer.global_num_experts, device=st["nw1"].device, generator=g), dim=1)[:, :k].to(torch.int32)
    w = torch.softmax(torch.rand(t, k, device=st["nw1"].device, generator=g), dim=1)
    forward(layer, torch.zeros(t, layer.hidden_size, dtype=torch.bfloat16, device=st["nw1"].device), w, ids)
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  _warmed = True
