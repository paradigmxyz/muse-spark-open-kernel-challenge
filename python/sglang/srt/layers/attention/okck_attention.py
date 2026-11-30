# NOTICE: WGMMA code and attribution are in okck_source.py (Apache-2.0).
import contextlib
import ctypes
import functools
import logging
import math
import os
import struct
import threading
import time
import torch
logger = logging.getLogger(__name__)
_MODULES = {}
_LOCK = threading.RLock()
_FALLBACKS = set()
_DEBUG = os.environ.get("OKC_ATTN_OKCK_DEBUG") == "1"
NATIVE_FAST = {
 (False, 1): frozenset(range(2,33)),
 (False, 8): frozenset(range(1,33)),
 (True, 8): frozenset(range(1,33)),
 }
def debug_enabled():
 return _DEBUG and not torch.cuda.is_current_stream_capturing()
@contextlib.contextmanager
def debug_stage(name):
 enabled = debug_enabled() if _DEBUG else False
 if enabled:
  print(f"OKCK DEBUG BEGIN {name}", flush=True)
 try:
  yield
  if enabled:
   torch.cuda.synchronize()
   print(f"OKCK DEBUG PASS {name}", flush=True)
 except Exception as error:
  if enabled:
   raise RuntimeError(f"OKCK DEBUG FAULT in {name}") from error
  raise
def debug_finite(name, value):
 if _DEBUG and debug_enabled():
  with debug_stage(name):
   if not bool(torch.isfinite(value.float()).all()):
    raise AssertionError(f"nonfinite {name}")
def _checked(result):
 error, *values = result
 if int(error):
  raise RuntimeError(f"OKCK CUDA error: {error}")
 return values[0] if len(values) == 1 else values
@functools.lru_cache(maxsize=1)
def _compile():
 from cuda.bindings import nvrtc
 from sglang.srt.layers.attention.okck_source import SOURCE
 started = time.monotonic()
 program = _checked(nvrtc.nvrtcCreateProgram(SOURCE.encode(), b"okck.cu", 0, [], []))
 try:
  options = [b"--gpu-architecture=sm_90a", b"--std=c++17", b"-default-device"]
  if _DEBUG:
   options.append(b"--generate-line-info")
  (error,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
  size = _checked(nvrtc.nvrtcGetProgramLogSize(program))
  log = b" " * size
  _checked(nvrtc.nvrtcGetProgramLog(program, log))
  if int(error):
   raise RuntimeError("OKCK NVRTC: " + log.decode(errors="replace"))
  size = _checked(nvrtc.nvrtcGetCUBINSize(program))
  cubin = b" " * size
  _checked(nvrtc.nvrtcGetCUBIN(program, cubin))
 finally:
  _checked(nvrtc.nvrtcDestroyProgram(program))
 elapsed = time.monotonic() - started
 rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "unknown"))
 if torch.distributed.is_initialized():
  rank = torch.distributed.get_rank()
 logger.info("OKCK rank=%s pid=%d NVRTC=%.3fs cubin=%dB", rank, os.getpid(), elapsed, size)
 if elapsed >= 60:
  raise RuntimeError("OKCK compile exceeds 60s")
 return cubin, elapsed
class _Module:
 def __init__(self, device):
  from cuda.bindings import driver
  self.driver = driver
  self.ones = torch.ones((), dtype=torch.float32, device=device)
  self.cubin, self.compile_seconds = _compile()
  self.handle = _checked(driver.cuModuleLoadData(self.cubin))
  properties = torch.cuda.get_device_properties(device)
  self.sms = properties.multi_processor_count
  self.shared_limit = properties.shared_memory_per_block_optin
  self.functions = {}
  specifications = dict(FUNCTIONS, xe_b1s_8c6=120000)
  for name, shared in specifications.items():
   function = _checked(driver.cuModuleGetFunction(self.handle, name.encode()))
   if shared:
    _checked(driver.cuFuncSetAttribute(
     function,
     driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
     shared,
     ))
    static = _checked(driver.cuFuncGetAttribute(
     driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
    dynamic = _checked(driver.cuFuncGetAttribute(
     driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, function))
    if static + shared > self.shared_limit or dynamic < shared:
     raise RuntimeError(f"OKCK {name} shared memory: {static}+{shared}, "
      f"dynamic limit={dynamic}, device limit={self.shared_limit}")
   self.functions[name] = function
  function=self.functions['attn_xd_b1f']
  coop=_checked(driver.cuDeviceGetAttribute(
   driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,driver.CUdevice(device.index)))
  resident=_checked(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(function,512,XD_SMEM))
  self.b1_coop=bool(coop and resident and 128<=self.sms<=256)
  self.b1_counter=torch.zeros(2048,dtype=torch.int32,device=device)
  function = self.functions['xe_b1s_8c6']
  _checked(driver.cuFuncSetAttribute(function,
   driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1))
  error, count = driver.cuOccupancyMaxActiveClusters(function, self.cluster_config((6, 1)))
  self.xe_clusters = int(count) if int(error) == 0 else 0
 def cluster_config(self, grid):
  cfg = self.driver.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid[0], grid[1], 1
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 384, 1, 1
  cfg.sharedMemBytes = 120000
  cfg.hStream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
  cfg.attrs, cfg.numAttrs = [], 0
  return cfg
 def launch(self, name, grid, threads, shared, args):
  raw = ctypes.create_string_buffer(len(args) + 64)
  address = (ctypes.addressof(raw) + 63) // 64 * 64
  ctypes.memmove(address, args, len(args))
  argv = (ctypes.c_void_p * 1)(address)
  stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
  stage = f"fused attention ({name})"
  with debug_stage(f"{stage} grid={grid} threads={threads} shared={shared}"):
   if name=='attn_xd_b1f':
    _checked(self.driver.cuLaunchCooperativeKernel(self.functions[name],grid[0],grid[1],1,
     threads,1,1,shared,stream,ctypes.addressof(argv)))
    return
   if name == 'xe_b1s_8c6':
    _checked(self.driver.cuLaunchKernelEx(self.cluster_config(grid), self.functions[name], ctypes.addressof(argv), 0))
    return
   _checked(self.driver.cuLaunchKernel(
    self.functions[name], grid[0], grid[1], 1, threads, 1, 1,
    shared, stream, ctypes.addressof(argv), 0,
    ))
def prepare(device=None):
 device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
 with _LOCK, torch.cuda.device(device):
  if device.index not in _MODULES:
   if torch.cuda.is_current_stream_capturing():
    raise RuntimeError("OKCK must be prepared before CUDA graph capture")
   _MODULES[device.index] = _Module(device)
  return _MODULES[device.index]
def _fallback(reason, b, length):
 key = (reason, b, length)
 if key not in _FALLBACKS:
  _FALLBACKS.add(key)
  logger.info("OKCK FA3 fallback B=%s q_len=%s: %s", b, length, reason)
 return None
def try_forward(owner, qkv, positions, batch, *, force=False, candidate=True):
 if batch.batch_size==1 and getattr(owner,"_okc_attn_b1_fa3",False):
  return _fallback("B1 FA3 override",1,None)
 from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
 from sglang.srt.layers.cp.utils import is_cp_active
 from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
 from sglang.srt.model_executor.forward_context import get_attn_backend
 mode = batch.forward_mode
 if not (mode.is_decode() or mode.is_target_verify()):
  return None
 backend = get_attn_backend()
 b = batch.batch_size
 if not isinstance(backend, FlashAttentionBackend) or backend.fa_impl_ver != 3:
  return _fallback("backend", b, None)
 meta = backend.forward_metadata
 length = 1 if mode.is_decode() else meta.max_seq_len_q
 if (
  backend.is_draft_runner
  or backend.page_size != 1
  or backend.use_mla
  or backend.kv_cache_is_mxfp8
  or backend.kv_cache_dtype != torch.float8_e4m3fn
  or backend.kv_cache_dtype_str == "auto"
  or backend.fa_skip_kv_cache
  or backend.topk > 1
  or backend.local_attn_builder is not None
  or backend.is_prefill_aware_swa
  or getattr(backend, "_kv_shard_pool", None) is not None
  or backend.kv_index_translator.is_translating
  or is_cp_active(batch)
  or batch.dcp_kv_mask is not None
  or batch.encoder_lens is not None
  or meta.swa_spec_metadata is not None
  or getattr(batch.spec_info, "ragged_verify_layout", None) is not None
  or getattr(meta, "image_token_ranges", None) is not None
  ):
  return _fallback("attention configuration", b, length)
 layer = owner.attn
 sliding = layer.sliding_window_size is not None and layer.sliding_window_size >= 0
 if (
  not 1 <= b <= 32
  or length not in (1, 8)
  or (mode.is_target_verify() and length != 8)
  or qkv.shape != (b * length, 2304)
  or qkv.dtype != torch.bfloat16
  or not qkv.is_cuda
  or not qkv.is_contiguous()
  or torch.is_grad_enabled()
  or torch.compiler.is_compiling()
  or torch.cuda.get_device_capability(qkv.device) != (9, 0)
  or (owner.num_heads,owner.num_kv_heads,owner.head_dim,owner.norm_eps) != (16,2,64,1e-5)
  or not owner.use_o_norm
  or not owner.use_o_gate
  or owner._fused_qk_norm is None
  or bool(owner.rotary_emb is not None) != sliding
  or (sliding and layer.sliding_window_size != 2047)
  or layer.is_cross_attention
  or layer.logit_cap != 0
  ):
  return _fallback("shape or model", b, length)
 native_approved = b in NATIVE_FAST.get((sliding, length), ())
 if not native_approved:
  return _fallback("lean build policy", b, length)
 table = meta.swa_page_table if sliding and backend.use_sliding_window_kv_pool else meta.page_table
 lengths = meta.cache_seqlens_int32
 if (
  table is None or table.ndim != 2 or table.shape[0] != b
  or table.stride(1) != 1 or table.dtype != torch.int32
  or ((not sliding or b>1) and table.data_ptr() % 16 != 0)
  or lengths.shape != (b,) or lengths.dtype != torch.int32
  or not lengths.is_contiguous() or positions.dtype != torch.int64
  or positions.shape != (b * length,) or not positions.is_contiguous()
  ):
  return _fallback("metadata layout", b, length)
 pool = backend.token_to_kv_pool
 loc = batch.out_cache_loc
 if hasattr(pool, "layers_mapping"):
  if not hasattr(pool, "full_kv_pool") or not hasattr(pool, "swa_kv_pool"):
   return _fallback("pool mapping", b, length)
  _, swa = pool.layers_mapping[layer.layer_id]
  pool = pool.swa_kv_pool if swa else pool.full_kv_pool
  if swa:
   loc = meta.swa_out_cache_loc
 if (
  not isinstance(pool, MHATokenToKVPool)
  or pool.is_quantized_kv_cache
  or (pool.requires_physical_write_loc and not batch.out_cache_loc_is_physical)
  or loc is None or loc.dtype != torch.int64 or loc.shape != (b * length,)
  or not loc.is_contiguous()
  ):
  return _fallback("cache writer", b, length)
 kscale, vscale = layer.k_scale, layer.v_scale
 if (kscale is None) != (vscale is None):
  return _fallback("incomplete scales", b, length)
 for value in (kscale, vscale):
  if value is not None and not (
   isinstance(value, torch.Tensor) and value.numel() == 1
   and value.dtype == torch.float32 and value.device == qkv.device
   and value.is_contiguous()
   ):
   return _fallback("non-scalar scales", b, length)
 key, value = backend.get_paged_mha_kv_cache(layer)
 if (
  key.dtype != torch.float8_e4m3fn or value.dtype != key.dtype
  or key.shape[1:] != (1, 2, 64) or value.shape != key.shape
  or not key.is_contiguous() or not value.is_contiguous()
  or key.data_ptr() % 16 != 0 or value.data_ptr() % 16 != 0
  or table.device != qkv.device or lengths.device != qkv.device
  or loc.device != qkv.device
  ):
  return _fallback("cache layout", b, length)
 rope = owner.rotary_emb
 if rope is not None and (rope.cos_sin_cache.dtype != torch.float32
  or rope.cos_sin_cache.stride() != (64, 1)):
  return _fallback('RoPE cache layout', b, length)
 xe = sliding and b==1
 if xe and prepare(qkv.device).xe_clusters < 16:
  return _fallback('XE cluster occupancy', b, length)
 if not sliding and b==1 and (not owner._okc_k2_attn or kscale is not None):
  return _fallback('B1 fused KV policy',b,length)
 if not sliding and b==1 and not prepare(qkv.device).b1_coop:
  return _fallback('B1 cooperative residency',b,length)
 if sliding and b>1 and (not owner._okc_k2_attn or kscale is not None):
  return _fallback('sliding fused KV policy',b,length)
 fused=length==8 and ((not sliding and (b<=4 or b==8)) or (sliding and b>1)) and owner._okc_k2_attn and kscale is None
 if fused:
  pass
 elif owner._okc_k2_attn and kscale is None:
  with debug_stage('stock fused norm/RoPE/cache store'):
   owner._fused_qk_norm._forward_triton(
    qkv, positions if rope is not None else None,
    rope.cos_sin_cache if rope is not None else None,
    kv_store=(key.view(-1,128),value.view(-1,128),loc), stock_fp8_store=True)
 else:
  with debug_stage("port norm/RoPE"):
   _, k = owner._fused_qk_norm(
    qkv, positions if rope is not None else None,
    rope.cos_sin_cache if rope is not None else None,
    )
  v = qkv[:, 1152:1280].view(-1, 2, 64)
  with debug_stage("port KV scale/FP8-convert/store_cache"):
   backend.token_to_kv_pool.set_kv_buffer(
    layer, KVWriteLoc.for_layer(batch, layer, swa_loc=meta.swa_out_cache_loc),
    k.view(-1, 2, 64), v, kscale, vscale,
    )
 if xe:
  return xe_attention(prepare(qkv.device), qkv, positions, loc, key, value,
   table, lengths, rope.cos_sin_cache, layer.scaling, kscale, vscale)
 if not sliding or b>1:
  result = full_attention(prepare(qkv.device), qkv, positions, loc, key, value,
   table, lengths, length, layer.scaling, kscale, vscale, fused=fused,
   sliding=sliding,cos=rope.cos_sin_cache if sliding else None)
  debug_finite('fused full output', result)
  return result
 return None
XD_SMEM = 1024 + 2*5*16384 + 4*4*2304 + 2*8*80*4 + 2048 + 257*8 + 256*4 + 64*4 + 512*4
FUNCTIONS = {'attn_xd_v8f':XD_SMEM,'attn_xd_d1f':XD_SMEM,'attn_xd_b1f':XD_SMEM,'attn_xd_s8':XD_SMEM,'attn_xd_f24':XD_SMEM}
def full_attention(module, qkv, positions, loc, key, value, table, lengths, length, scale, kscale, vscale, *, fused=False,sliding=False,cos=None):
 batch=lengths.numel()
 grid=max(1,min(module.sms,(batch*(table.shape[1]+1)+255)//256))
 b1=batch==1 and length==8 and not sliding
 small=not sliding and length==8 and (2<=batch<=4 or batch==8)
 if b1:grid=module.sms
 if sliding:grid=batch*max(1,min(8 if batch<16 else 6,module.sms//batch))
 output=torch.empty((batch*length,1024),dtype=torch.bfloat16,device=qkv.device)
 workspace=torch.empty(grid*128*(34 if b1 or sliding else 132),dtype=torch.float32,device=qkv.device)
 counter=module.b1_counter if b1 or sliding or small else torch.zeros(2048,dtype=torch.int32,device=qkv.device)
 args=b''.join(struct.pack('=Q',tensor.data_ptr()) for tensor in (
  qkv,loc,lengths,key,value,module.ones if kscale is None else kscale,
  module.ones if vscale is None else vscale,table,output,workspace,counter))
 span=(batch-1)*table.stride(0)+table.shape[1]
 args+=struct.pack('=6q',batch,table.stride(0),2,qkv.stride(0),grid,span)
 args+=struct.pack('=fiiiQdqQq',scale*math.log2(math.e),32768,16,key.numel()//128,
  cos.data_ptr() if sliding else workspace.data_ptr(),1.0/grid,0xffffffff//(grid+1),
  positions.data_ptr() if sliding else workspace.data_ptr(),-3 if sliding and fused else -2 if b1 and fused else -4 if fused else -1 if vscale is None and not b1 and not sliding else 0)
 assert len(args)==192
 name='attn_xd_s8' if sliding else 'attn_xd_b1f' if b1 else 'attn_xd_f24' if small else 'attn_xd_d1f' if length==1 else 'attn_xd_v8f'
 module.launch(name,(grid,1),512,XD_SMEM,args)
 return output
def xe_attention(module, qkv, positions, loc, key, value, table, lengths, cos, scale, kscale, vscale):
 output = torch.empty((8, 1024), dtype=torch.bfloat16, device=qkv.device)
 args = b''.join(struct.pack('=Q', t.data_ptr()) for t in (table, lengths, key, value))
 args += struct.pack('=qii', 0, 0, 0)
 args += b''.join(struct.pack('=Q', t.data_ptr()) for t in (
  qkv, cos, output, module.ones if kscale is None else kscale,
  module.ones if vscale is None else vscale, loc, key, value))
 args += struct.pack('=qiiffQ', key.numel()//128, 2048, 2304,
  scale*math.log2(math.e), scale*8, positions.data_ptr())
 assert len(args) == 144
 module.launch('xe_b1s_8c6', (6,16), 384, 120000, args)
 return output
