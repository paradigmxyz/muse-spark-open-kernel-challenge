# NOTICE: the kernels and their attribution are in okc_prefill_attn.cuh (Apache-2.0).
# FP8 prefill attention for the full (global) layers of an EXTEND pass with one request: SGLang has
# already stored the new keys/values in the FP8 cache and cast the query to FP8; this replaces only the
# flash_attn_with_kvcache call (kv_pack -> attn_fwd -> attn_comb, all on torch's current stream).
import ctypes
import functools
import logging
import math
import struct
import threading
import time
from pathlib import Path
import torch
logger = logging.getLogger(__name__)
_LOCK = threading.RLock()
_MODULES = {}
_FALLBACKS = set()
NS, CW = 8, 3
QB = 8 * CW
SMEM = NS * 18432 + 16 * NS + 64 + 1024 + 4096
MAX_Q = 32768
MAX_KV = 131072
MAX_REQUESTS = 8
MIN_KV = 4096
MIN_Q = 256
def _checked(result):
 error, *values = result
 if int(error):
  raise RuntimeError(f"OKC prefill attention CUDA error: {error}")
 return values[0] if len(values) == 1 else values
@functools.lru_cache(maxsize=1)
def _compile():
 from cuda.bindings import nvrtc
 source = Path(__file__).with_suffix(".cuh").read_text()
 started = time.monotonic()
 program = _checked(nvrtc.nvrtcCreateProgram(source.encode(), b"okc_prefill_attn.cu", 0, [], []))
 try:
  options = [b"--gpu-architecture=sm_90a", b"--std=c++17", b"-default-device"]
  (error,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
  if int(error):
   size = _checked(nvrtc.nvrtcGetProgramLogSize(program))
   log = b" " * size
   _checked(nvrtc.nvrtcGetProgramLog(program, log))
   raise RuntimeError("OKC prefill attention NVRTC: " + log.decode(errors="replace"))
  size = _checked(nvrtc.nvrtcGetCUBINSize(program))
  cubin = b" " * size
  _checked(nvrtc.nvrtcGetCUBIN(program, cubin))
 finally:
  _checked(nvrtc.nvrtcDestroyProgram(program))
 elapsed = time.monotonic() - started
 logger.info("OKC prefill attention NVRTC=%.3fs cubin=%dB", elapsed, size)
 if elapsed >= 60:
  raise RuntimeError("OKC prefill attention compile exceeds 60s")
 return cubin, elapsed
class _Module:
 def __init__(self, device):
  from cuda.bindings import driver
  self.driver = driver
  self.cubin, self.compile_seconds = _compile()
  self.handle = _checked(driver.cuModuleLoadData(self.cubin))
  self.functions = {
   name: _checked(driver.cuModuleGetFunction(self.handle, name.encode()))
   for name in ("kv_pack", "attn_fwd", "attn_comb")
   }
  _checked(driver.cuFuncSetAttribute(
   self.functions["attn_fwd"],
   driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SMEM))
  self.sms = torch.cuda.get_device_properties(device).multi_processor_count
  nqb = (MAX_Q + QB - 1) // QB
  tiles = (MAX_KV + 127) // 128
  self.kp = torch.empty((2, tiles, 8192), dtype=torch.uint8, device=device)
  self.vp = torch.empty_like(self.kp)
  self.ctab = torch.empty((nqb + 1,), dtype=torch.int32, device=device)
  self.sktab = torch.empty((self.sms + 1 + 6 * nqb,), dtype=torch.int32, device=device)
  self.pslot = torch.empty((self.sms * 2 * CW * 128 * 34,), dtype=torch.float32, device=device)
  self.workspace_bytes = sum(
   t.numel() * t.element_size() for t in (self.kp, self.vp, self.ctab, self.sktab, self.pslot))
 def launch(self, name, grid, threads, shared, args, pdl):
  d = self.driver
  raw = ctypes.create_string_buffer(len(args) + 64)
  address = (ctypes.addressof(raw) + 63) // 64 * 64
  ctypes.memmove(address, args, len(args))
  argv = (ctypes.c_void_p * 1)(address)
  stream = d.CUstream(torch.cuda.current_stream().cuda_stream)
  if not pdl:
   _checked(d.cuLaunchKernel(self.functions[name], grid, 1, 1, threads, 1, 1, shared, stream,
    ctypes.addressof(argv), 0))
   return
  cfg = d.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = threads, 1, 1
  cfg.sharedMemBytes = shared
  cfg.hStream = stream
  attr = d.CUlaunchAttribute()
  attr.id = d.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
  attr.value.programmaticStreamSerializationAllowed = 1
  cfg.attrs, cfg.numAttrs = [attr], 1
  _checked(d.cuLaunchKernelEx(cfg, self.functions[name], ctypes.addressof(argv), 0))
def prepare(device=None):
 device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
 with _LOCK, torch.cuda.device(device):
  if device.index not in _MODULES:
   if torch.cuda.is_current_stream_capturing():
    raise RuntimeError("OKC prefill attention must be prepared before CUDA graph capture")
   _MODULES[device.index] = _Module(device)
  return _MODULES[device.index]
def attention(module, q8, key, value, table, prefix, length, scale, out):
 nta = (prefix + length + 127) // 128
 nqb = (length + QB - 1) // QB
 grid = module.sms
 args = struct.pack(
  "=10Q7if",
  q8.data_ptr(), key.data_ptr(), value.data_ptr(), table.data_ptr(),
  module.kp.data_ptr(), module.vp.data_ptr(), module.ctab.data_ptr(), out.data_ptr(),
  module.pslot.data_ptr(), module.sktab.data_ptr(),
  1, length, prefix, nta, nqb, table.stride(0), grid, scale * math.log2(math.e),
  )
 module.launch("kv_pack", 1 + 2 * nta, 256, 0, args, False)
 module.launch("attn_fwd", grid, 128 * (1 + CW), SMEM, args, True)
 module.launch("attn_comb", 2 * nqb * CW, 128, 0, args, True)
 return out
def _fallback(reason, *detail):
 if reason not in _FALLBACKS:
  _FALLBACKS.add(reason)
  logger.info("OKC prefill attention FA3 fallback (%s) %s", reason, detail)
 return None
def try_forward(backend, q, layer, forward_batch, key_cache, value_cache, page_table, causal, out):
 from sglang.srt.layers.cp.utils import is_cp_active
 from sglang.srt.model_executor.forward_batch_info import ForwardMode
 metadata = backend.forward_metadata
 if (
  forward_batch.forward_mode != ForwardMode.EXTEND
  or backend.is_draft_runner
  or backend.fa_impl_ver != 3
  or backend.page_size != 1
  or backend.use_mla
  or backend.kv_cache_dtype != torch.float8_e4m3fn
  or backend.kv_cache_is_mxfp8
  or backend.fa_skip_kv_cache
  or backend.kv_index_translator.is_translating
  or getattr(backend, "_kv_shard_pool", None) is not None
  or is_cp_active(forward_batch)
  or forward_batch.dcp_kv_mask is not None
  or forward_batch.encoder_lens is not None
  or metadata.swa_spec_metadata is not None
  or getattr(metadata, "image_token_ranges", None) is not None
  ):
  return _fallback("mode or backend", str(forward_batch.forward_mode))
 if (
  not causal
  or layer.is_cross_attention
  or layer.logit_cap != 0
  or (layer.sliding_window_size is not None and layer.sliding_window_size >= 0)
  or (layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim, layer.v_head_dim) != (16, 2, 64, 64)
  or layer.k_scale is not None
  or layer.v_scale is not None
  ):
  return _fallback("layer")
 bs = forward_batch.batch_size
 prefixes = forward_batch.extend_prefix_lens_cpu
 lengths = forward_batch.extend_seq_lens_cpu
 if not 1 <= bs <= MAX_REQUESTS:
  return _fallback("request count", bs)
 if prefixes is None or lengths is None or len(prefixes) != bs or len(lengths) != bs:
  return _fallback("host lengths")
 prefixes, lengths = [int(x) for x in prefixes], [int(x) for x in lengths]
 tokens = sum(lengths)
 seq_lens = forward_batch.seq_lens_cpu
 if (
  not all(MIN_Q <= n <= MAX_Q for n in lengths)
  or not all(0 <= p and MIN_KV <= p + n <= MAX_KV for p, n in zip(prefixes, lengths))
  or (seq_lens is not None and [int(x) for x in seq_lens[:bs]] != [p + n for p, n in zip(prefixes, lengths)])
  or torch.is_grad_enabled()
  or torch.cuda.is_current_stream_capturing()
  or torch.cuda.get_device_capability(q.device) != (9, 0)
  or q.dtype != torch.float8_e4m3fn
  or q.numel() != tokens * 1024
  or page_table is None
  or page_table.dtype != torch.int32
  or page_table.ndim != 2
  or page_table.shape[0] != bs
  or page_table.shape[1] < max(p + n for p, n in zip(prefixes, lengths))
  or page_table.stride(1) != 1
  or key_cache.dtype != torch.float8_e4m3fn
  or value_cache.dtype != key_cache.dtype
  or key_cache.shape[1:] != (1, 2, 64)
  or value_cache.shape != key_cache.shape
  or not key_cache.is_contiguous()
  or not value_cache.is_contiguous()
  or (out is not None and (out.dtype != torch.bfloat16 or out.shape != (tokens, 16, 64)
  or not out.is_contiguous()))
  ):
  return _fallback("shape", bs, prefixes, lengths)
 q = q.contiguous().view(tokens, 16, 64)
 if out is None:
  out = torch.empty((tokens, 16, 64), dtype=torch.bfloat16, device=q.device)
 module = prepare(q.device)
 start = 0
 for b, (prefix, length) in enumerate(zip(prefixes, lengths)):
  attention(module, q[start:start + length], key_cache, value_cache, page_table[b:b + 1], prefix, length,
   layer.scaling, out[start:start + length])
  start += length
 return out
