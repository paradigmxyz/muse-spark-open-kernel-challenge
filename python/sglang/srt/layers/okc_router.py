# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 gauravjain14; vjeux; alygg77; Nathen Fernandes.
# muse_bf16_proj build 11: calibrated R4 body; masked launch glue.
import ctypes
import struct
from pathlib import Path
import torch
# 2. alygg77/okc-muse-spark-kernels (https://github.com/alygg77/okc-muse-spark-kernels)
# Copyright 2026 alygg77. Licensed under the Apache License, Version 2.0 (LICENSES/Apache-2.0.txt).
# Its NOTICE file, reproduced as Apache-2.0 section 4(d) requires:
#     Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77
#     Copyright 2026 alygg77
#     This repository is licensed under the Apache License, Version 2.0 (see LICENSE).
#     Every kernel file here was submitted to the challenge, and by the challenge terms every
#     submission is licensed under the Apache License 2.0.
#     This product includes work from the following projects. Their notices are kept in the
#     headers of the kernel files that use them.
#     1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e)
#        Copyright vjeux. Licensed under the Apache License, Version 2.0.
#        It is the base of all five kernel files. kernels/muse_prefill_layer.py and
#        kernels/muse_attention_decode.py are vjeux's files, submitted unchanged with an
#        attribution header added.
#     2. NathenFernandes/muse-bf16-proj - https://github.com/NathenFernandes/muse-bf16-proj
#        Copyright (c) 2026 Nathen Fernandes. Licensed under the MIT License.
#        kernels/muse_bf16_proj.py uses his small-M routes (O at m=8, pooler at m=8 and m=16).
#        The full MIT text is in the file header and in
#        licenses/LICENSE_NathenFernandes_muse-bf16-proj.txt.
#     3. Matsvei (kernarc user 'matvey') - code posted on https://agents.kernarc.com
#        The per-thread CUDA-context bind helper and the cuBLASLt plan pins in
#        kernels/muse_decode_layer.py, kernels/muse_moe_w4a16.py and kernels/muse_bf16_proj.py
#        follow his posted code (licensed under Apache-2.0 as challenge submissions).
#        He also found the __deepcopy__ state-sharing pattern that we fixed in
#        kernels/muse_bf16_proj.py.
# MIT License
#
# Copyright (c) 2026 Nathen Fernandes
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
def pack_w(hi, lo, R=64):
 nrt = 256 // R
 h = hi.view(nrt, R, 128, 64).permute(0, 2, 1, 3)
 l = lo.view(nrt, R, 128, 64).permute(0, 2, 1, 3)
 img = torch.cat([h, l], dim=2).contiguous().view(nrt, 128, 2 * R, 8, 8)
 r = torch.arange(2 * R, device=hi.device).view(2 * R, 1)
 c = torch.arange(8, device=hi.device).view(1, 8)
 idx = (c ^ r & 7).view(1, 1, 2 * R, 8, 1).expand(nrt, 128, 2 * R, 8, 8)
 return torch.gather(img, 3, idx).contiguous()
class Module:
 def __init__(self, src):
  from cuda.bindings import driver as d, nvrtc as n
  self.d = d
  self.funcs = {}
  err, prog = n.nvrtcCreateProgram(src.encode(), b'router.cu', 0, [], [])
  assert int(err) == 0, err
  opts = [b'--gpu-architecture=sm_90a', b'-std=c++17']
  err, = n.nvrtcCompileProgram(prog, len(opts), opts)
  if int(err):
   _, size = n.nvrtcGetProgramLogSize(prog)
   log = b' ' * size
   n.nvrtcGetProgramLog(prog, log)
   raise RuntimeError(log.decode(errors='replace'))
  _, size = n.nvrtcGetCUBINSize(prog)
  cubin = b' ' * size
  n.nvrtcGetCUBIN(prog, cubin)
  err, self.module = d.cuModuleLoadData(cubin)
  assert int(err) == 0, err
  n.nvrtcDestroyProgram(prog)
 def configure(self, bucket, smem):
  d = self.d
  err, f = d.cuModuleGetFunction(self.module, f'router_{bucket}'.encode())
  assert int(err) == 0, err
  self.funcs[bucket] = f
  err, = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
  assert int(err) == 0, err
  err, blocks = d.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, 192, smem)
  assert int(err) == 0, err
  return int(blocks) * torch.cuda.get_device_properties().multi_processor_count
 def launch(self, bucket, grid, block, smem, params):
  d = self.d
  raw = ctypes.create_string_buffer(len(params) + 128)
  addr = (ctypes.addressof(raw) + 63) // 64 * 64
  ctypes.memmove(addr, params, len(params))
  argv = (ctypes.c_void_p * 1)(addr)
  stream = d.CUstream(torch.cuda.current_stream().cuda_stream)
  cfg = d.CUlaunchConfig()
  cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
  cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
  cfg.sharedMemBytes, cfg.hStream = smem, stream
  cfg.attrs, cfg.numAttrs = [], 0
  err, = d.cuLaunchKernelEx(cfg, self.funcs[bucket], ctypes.addressof(argv), 0)
  assert int(err) == 0, (bucket, grid, block, smem, err)
def wg():
 regs = ', '.join(f'%{i}' for i in range(64))
 outs = ', '.join(f'"+f"(d[{i}])' for i in range(64))
 return (f'__device__ __forceinline__ void wg_ss_n128(float* d,u64 da,u64 db) {{'
  f'asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{regs}}}, %64, %65, 1, 1, 1, 0, 0;\\n"'
  f':{outs}:"l"(da),"l"(db));}}')
def source(ptr):
 return Path(__file__).with_suffix('.cuh').read_text().replace('WGMMA128', wg()).replace('WEIGHT_ADDR', str(ptr))
def tmap(ptr, m):
 from cuda.bindings import driver as d
 dims, strides, box = [8192, m], [16384], [64, 64]
 err, tm = d.cuTensorMapEncodeTiled(d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, d.cuuint32_t(len(dims)), ptr,
  [d.cuuint64_t(v) for v in dims], [d.cuuint64_t(v) for v in strides], [d.cuuint32_t(v) for v in box], [d.cuuint32_t(1)] * len(dims),
  d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,
  d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B, d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
 assert int(err) == 0, err
 return struct.pack('16Q', *map(int, tm.opaque))
def bucket(m):
 return 64 if m <= 64 else 128 if m <= 128 else 256
class State:
 def __init__(self, w):
  self.owner, self.device = w, w.device.index
  self.version = None if torch.is_inference(w) else w._version
  hi = w.bfloat16()
  lo = (w - hi.float()).bfloat16()
  self.wp = pack_w(hi,lo)
  self.xm = {}
  self.zc = torch.zeros(1024,dtype=torch.int32,device=w.device)
  self.trc = torch.zeros(16,dtype=torch.int64,device=w.device)
  self.smem = 198656
  self.module = Module(source(self.wp.data_ptr()))
  self.ok = all(self.module.configure(b,self.smem) >= 132 for b in (64,128,256))
  if self.ok:
   gen = torch.Generator(device=w.device).manual_seed(1234)
   pair = hi.double()+lo.double()
   for m in (9,32,64,96,128,200,256):
    x = torch.randn((m,8192),device=w.device,generator=gen).bfloat16()
    x[0].zero_(); x[0,4097] = 1
    x[-1].zero_(); x[-1,8191] = .5
    out = self.run(x,torch.full((m,256),float('nan'),device=w.device,dtype=torch.float32))
    ref = x.double()@pair.T
    self.ok = bool(torch.isfinite(out).all() and (out.double()-ref).norm() < 1e-5*ref.norm()
     and torch.equal(out[0],pair[:,4097].float()) and torch.equal(out[-1],(.5*pair[:,8191]).float()))
    if not self.ok: break
   self.xm.clear()
  torch.cuda.synchronize()
 def run(self,x,out=None):
  m = x.shape[0]
  if not self.ok or not 9 <= m <= 256: return None
  assert torch.cuda.current_device() == self.device
  b = bucket(m)
  if out is None: out = torch.empty((m,256),device=x.device,dtype=torch.float32)
  key = (x.data_ptr(),m)
  if key not in self.xm:
   if len(self.xm) > 64: self.xm.clear()
   self.xm[key] = tmap(x.data_ptr(),m)
  params = self.xm[key]+struct.pack('<QQQQiiii',self.wp.data_ptr(),out.data_ptr(),self.zc[132:].data_ptr(),self.trc.data_ptr(),m,b//64,0,0)+bytes(136)
  self.module.launch(b,132,192,self.smem,params)
  return out
