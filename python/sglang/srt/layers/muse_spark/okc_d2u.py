# Portions Copyright vjeux, https://github.com/vjeux/okc-2026
# (commit f35a41e, muse_prefill_layer.py), Apache License 2.0.
from functools import cache
from pathlib import Path
import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
from sglang.srt import okc_flags
from sglang.srt.layers.muse_spark.okc_d2u_finalize import finalize_expert_rows
from sglang.srt.layers.muse_spark import okc_d2u_shadow as shadow
KS = 64
WBLK = 4608
_CPP = r"""
#include <torch/extension.h>
void routes(torch::Tensor ids, torch::Tensor emap, torch::Tensor lid,
 torch::Tensor pos, torch::Tensor cnt);
void gather(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt,
 torch::Tensor xt, torch::Tensor rr, torch::Tensor offsets, torch::Tensor tiles,
 torch::Tensor nt, torch::Tensor rows, int64_t order, torch::Tensor counters);
void fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter,
 torch::Tensor y, torch::Tensor tiles, torch::Tensor nt, torch::Tensor gs13,
 torch::Tensor gs2, torch::Tensor ctr, torch::Tensor done, int64_t sms);
void gather_b(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt,
 torch::Tensor xt, torch::Tensor rr, torch::Tensor offsets, torch::Tensor tiles,
 torch::Tensor nt, torch::Tensor rows, int64_t order, torch::Tensor slots, int64_t sms);
void fused_b(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter,
 torch::Tensor y, torch::Tensor tiles, torch::Tensor nt, torch::Tensor gs13,
 torch::Tensor gs2, torch::Tensor ctr, torch::Tensor done, int64_t sms);
int64_t workspace_layout_version();
void silu_lut_init();
"""
_CUDA_BRIDGE = r"""int d2u_gather(const void* x, const int* lid, const int* pos, const int* cnt,
 void* xt, int* rr, int* offsets, int* tiles, int* nt, int* rows,
 int T, int order, int* counters, int ncounters, uintptr_t stream) {
 using namespace okc_moe;
 moe_gather_kernel<<<T+32*MOE_PADFILL_PARTS,256,0,(cudaStream_t)stream>>>(
  (const __nv_bfloat16*)x, lid, pos, cnt, (uint8_t*)xt,
  rr, T, offsets, (int4*)tiles, nt, rows, order,
  counters, ncounters);
 return cudaGetLastError();
}
template <bool SKIP_EMPTY = false>
int d2u_fused(const void* w13, const void* w2, const void* xt, void* inter,
 void* y, const int* tiles, const int* nt, const float* gs13, const float* gs2,
 int* ctr, int* done, int sms, uintptr_t stream) {
 using namespace okc_moe;
 FusedArgs fa = {};
 fa.g1 = {(const uint8_t*)w13, (const uint8_t*)xt, (const int4*)tiles,
   nt, gs13, (uint8_t*)inter, 64, ctr, 16u, 64u};
 fa.g2 = {(const uint8_t*)w2, (const uint8_t*)inter, (const int4*)tiles,
   nt, gs2, (uint8_t*)y, 32, ctr, 16u, 64u};
 fa.done=done;
 cudaFuncSetAttribute(moe_fused_persistent<SKIP_EMPTY>,
  cudaFuncAttributeMaxDynamicSharedMemorySize,227*1024);
 moe_fused_persistent<SKIP_EMPTY><<<sms,MOE_FUSED_THREADS,227*1024,(cudaStream_t)stream>>>(fa);
 return cudaGetLastError();
}

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
void routes(torch::Tensor ids, torch::Tensor emap, torch::Tensor lid,
 torch::Tensor pos, torch::Tensor cnt) {
 TORCH_CHECK(ids.scalar_type() == torch::kInt32 || ids.scalar_type() == torch::kInt64);
 TORCH_CHECK(ids.numel() <= 1024);
 auto stream = c10::cuda::getCurrentCUDAStream().stream();
 if (ids.scalar_type() == torch::kInt64)
  okc_moe::moe_routes_init_kernel<int64_t><<<1,256,0,stream>>>(
   ids.data_ptr<int64_t>(), emap.data_ptr<int>(), lid.data_ptr<int>(),
   pos.data_ptr<int>(), cnt.data_ptr<int>(), (int)ids.numel());
 else
  okc_moe::moe_routes_init_kernel<int><<<1,256,0,stream>>>(
   ids.data_ptr<int>(), emap.data_ptr<int>(), lid.data_ptr<int>(),
   pos.data_ptr<int>(), cnt.data_ptr<int>(), (int)ids.numel());
 auto err = cudaGetLastError();
 TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
void silu_lut_init() {
 okc_moe::okc_silu_lut_init<<<256,256,0,c10::cuda::getCurrentCUDAStream().stream()>>>();
 auto err = cudaGetLastError();
 TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
int64_t workspace_layout_version() {
 // Version 1: fine=false, 32/64/128/256 widths, split 129..192 remainder.
 // The Python 63-row/expert capacity proof requires this exact layout.
 return MOE_SPLIT_REM == 1 ? 1 : 0;
}
void gather(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt,
 torch::Tensor xt, torch::Tensor rr, torch::Tensor offsets, torch::Tensor tiles,
 torch::Tensor nt, torch::Tensor rows, int64_t order, torch::Tensor counters) {
 int err = d2u_gather(x.data_ptr(),lid.data_ptr<int>(),pos.data_ptr<int>(),cnt.data_ptr<int>(),
  xt.data_ptr(),rr.data_ptr<int>(),offsets.data_ptr<int>(),tiles.data_ptr<int>(),
  nt.data_ptr<int>(),rows.data_ptr<int>(),(int)x.size(0),(int)order,
  counters.numel() ? counters.data_ptr<int>() : nullptr, (int)counters.numel(),
  (uintptr_t)c10::cuda::getCurrentCUDAStream().stream());
 TORCH_CHECK(err == 0, cudaGetErrorString((cudaError_t)err));
}
void fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter,
 torch::Tensor y, torch::Tensor tiles, torch::Tensor nt, torch::Tensor gs13,
 torch::Tensor gs2, torch::Tensor ctr, torch::Tensor done, int64_t sms) {
 int err = d2u_fused<false>(w13.data_ptr(),w2.data_ptr(),xt.data_ptr(),inter.data_ptr(),y.data_ptr(),
  tiles.data_ptr<int>(),nt.data_ptr<int>(),gs13.data_ptr<float>(),gs2.data_ptr<float>(),
  ctr.data_ptr<int>(),done.data_ptr<int>(),(int)sms,
  (uintptr_t)c10::cuda::getCurrentCUDAStream().stream());
 TORCH_CHECK(err == 0, cudaGetErrorString((cudaError_t)err));
}
void gather_b(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt,
 torch::Tensor xt, torch::Tensor rr, torch::Tensor offsets, torch::Tensor tiles,
 torch::Tensor nt, torch::Tensor rows, int64_t order, torch::Tensor slots, int64_t sms) {
 using namespace okc_moe;
 moe_shadow_gather_kernel<<<2*sms,256,0,c10::cuda::getCurrentCUDAStream().stream()>>>(
  (const __nv_bfloat16*)x.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(),
  (uint8_t*)xt.data_ptr(), rr.data_ptr<int>(), x.size(0), offsets.data_ptr<int>(),
  (int4*)tiles.data_ptr<int>(), nt.data_ptr<int>(), rows.data_ptr<int>(), order, slots.data_ptr<int>());
 auto err = cudaGetLastError();
 TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
void fused_b(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter,
 torch::Tensor y, torch::Tensor tiles, torch::Tensor nt, torch::Tensor gs13,
 torch::Tensor gs2, torch::Tensor ctr, torch::Tensor done, int64_t sms) {
 int err = d2u_fused<true>(w13.data_ptr(),w2.data_ptr(),xt.data_ptr(),inter.data_ptr(),y.data_ptr(),
  tiles.data_ptr<int>(),nt.data_ptr<int>(),gs13.data_ptr<float>(),gs2.data_ptr<float>(),
  ctr.data_ptr<int>(),done.data_ptr<int>(),(int)sms,
  (uintptr_t)c10::cuda::getCurrentCUDAStream().stream());
 TORCH_CHECK(err == 0, cudaGetErrorString((cudaError_t)err));
}
"""
def _codes(packed):
 lo = packed & 15
 hi = packed >> 4
 return torch.stack((lo, hi), dim=-1).flatten(-2)
_CODE_POS = {
 3: (6, 7, 8, 15),
 7: (22, 23, 24, 31),
 2: (2, 3, 4, 11),
 6: (18, 19, 20, 27),
 1: (28, 29, 30, 5),
 5: (12, 13, 14, 21),
 0: (0, 1, 26, 9),
 4: (16, 17, 10, 25),
 }
def _repack(w, sf, gated):
 E, N, _ = w.shape
 n_tiles = N // 128
 dev = w.device
 if gated:
  nt = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
  q = torch.arange(8, device=dev).view(1, 8, 1)
  lr = torch.arange(16, device=dev).view(1, 1, 16)
  perm = torch.where(
   lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8
   ).reshape(-1)
 else:
  perm = torch.arange(N, device=dev)
 torch.cuda.empty_cache()
 out = shadow.bank_empty((E, n_tiles, KS, WBLK), dev, torch.uint8)
 sf_u8 = sf.view(torch.uint8)
 shifts = torch.tensor(
  [3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev
  )
 pos = torch.tensor(
  [_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev
  )
 for e in range(E):
  c = _codes(w[e][perm]).to(torch.int32)
  c = c.view(n_tiles, 2, 4, 2, 8, KS, 4, 2, 4, 2)
  c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(
   n_tiles, KS, 2, 4, 8, 4, 4, 8
   )
  cb = (
   c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)
   ) & 1
  words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
  wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(
   torch.uint8
   )
  out[e, :, :, :4096] = wbytes.reshape(n_tiles, KS, 4096)
  s = sf_u8[e][perm].view(
   n_tiles, 2, 4, 2, 8, KS, 4
   )
  s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(
   n_tiles, KS, 512
   )
  out[e, :, :, 4096:] = s
 return out
@cache
def extension():
 mod = load_inline(
  "okc_d2u_stock_boundaries_workspace_v3_shadow",
  cpp_sources=_CPP,
  cuda_sources=Path(__file__).with_suffix(".cuh").read_text() + _CUDA_BRIDGE,
  functions=["routes", "gather", "fused", "gather_b", "fused_b", "workspace_layout_version",
  "silu_lut_init"],
  extra_cuda_cflags=[
  "-O3",
  "-std=c++20",
  "--threads=1",
  "-gencode=arch=compute_90a,code=sm_90a",
  ],
  extra_cflags=["-O3", "-std=c++20"],
  )
 mod.silu_lut_init()
 return mod
def can_prepare_layer(layer):
 return (
  layer.hidden_size == 4096
  and layer.intermediate_size_per_partition == 4096
  and layer.num_local_experts == 32
  and layer.global_num_experts == 256
  and layer.top_k == 8
  and layer.params_dtype == torch.bfloat16
  and int(okc_flags.get("OKC_D2U_KORDER")) in (0, 1, 2)
  and layer.gate_up_proj.is_cuda
  and torch.cuda.get_device_capability(layer.gate_up_proj.device)[0] == 9
  )
def prepare_bank(layer):
 order = int(okc_flags.get("OKC_D2U_KORDER"))
 if order not in (0, 1, 2):
  raise ValueError("D2U requires KORDER 0, 1, or 2; select Marlin before repack")
 w13 = _repack(layer.gate_up_proj, layer.gate_up_proj_weight_scale, True)
 w2 = _repack(layer.down_proj, layer.down_proj_weight_scale, False)
 g13 = layer.gate_up_proj_weight_scale_2
 if g13.ndim == 2:
  g13 = g13[:, 0]
 gs13 = g13.to(torch.bfloat16).float().contiguous()
 gs2 = layer.down_proj_weight_scale_2.to(torch.bfloat16).float().contiguous()
 if shadow.enabled():
  ipc13 = shadow.bank_empty(gs13.shape, w13.device, torch.float32)
  ipc2 = shadow.bank_empty(gs2.shape, w13.device, torch.float32)
  ipc13.copy_(gs13)
  ipc2.copy_(gs2)
  gs13, gs2 = ipc13, ipc2
 for name, tensor in (
  ("w13_weight", w13),
  ("w2_weight", w2),
  ("w13_weight_scale_2", gs13),
  ("w2_weight_scale_2", gs2),
  ):
  layer.register_buffer(name, tensor, persistent=False)
 emap = layer._expert_map
 if emap is None:
  emap = torch.arange(256, dtype=torch.int32, device=w13.device)
 mod = extension()
 layer._okc_d2u = dict(
  mod=mod,
  expert_map=emap,
  nsm=torch.cuda.get_device_properties(w13.device).multi_processor_count,
  order=order,
  direct_finalize=okc_flags.get("OKC_D2U_DIRECT_FINALIZE") == "1",
  fuse_init=okc_flags.get("OKC_D2U_FUSE_INIT") == "1",
  tight_workspace=(
  okc_flags.get("OKC_D2U_TIGHT_WORKSPACE") == "1"
  and mod.workspace_layout_version() == 1
  ),
  )
 if okc_flags.get("OKC_D2U_SHADOW") == "1":
  layer._okc_d2u["shadow"] = shadow.prepare(layer, layer._okc_d2u)
 if okc_flags.get("OKC_MOE_OKCK") == "1":
  from . import okc_moe_public
  layer._okc_d2u["public_fast_sf"] = all(bool(((v.view(torch.uint8)>=8)&(v.view(torch.uint8)<=0x7e)).all())
   for v in (layer.gate_up_proj_weight_scale,layer.down_proj_weight_scale))
  okc_moe_public.prepare(layer)
 for name in (
  "gate_up_proj",
  "down_proj",
  "gate_up_proj_weight_scale",
  "down_proj_weight_scale",
  "gate_up_proj_weight_scale_2",
  "down_proj_weight_scale_2",
  ):
  delattr(layer, name)
@triton.jit
def _routes(ids, emap, lid, pos, count, ROUTES: tl.constexpr, BLOCK: tl.constexpr):
 i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
 gid = tl.load(ids + i, i < ROUTES, -1).to(tl.int32)
 local = tl.load(emap + gid, (i < ROUTES) & (gid >= 0), -1)
 rank = tl.atomic_add(count + local, 1, (i < ROUTES) & (local >= 0), sem="relaxed")
 tl.store(lid + i, local, i < ROUTES)
 tl.store(pos + i, rank, i < ROUTES)
@triton.jit
def _stable_routes(ids, emap, local_pos, prefix, hist, lid, pos, count,
 ROUTES: tl.constexpr, BLOCK: tl.constexpr):
 block = tl.program_id(0)
 i = block * BLOCK + tl.arange(0, BLOCK)
 gid = tl.load(ids + i, i < ROUTES, -1).to(tl.int32)
 valid = (i < ROUTES) & (gid >= 0) & (gid < 256)
 local = tl.load(emap + gid, valid, -1)
 offset = tl.load(prefix + block * 256 + gid, valid, 0)
 rank = tl.load(local_pos + i, i < ROUTES, -1)
 tl.store(lid + i, local, i < ROUTES)
 tl.store(pos + i, rank + offset, i < ROUTES)
 if block == 0:
  e = tl.arange(0, 256)
  slot = tl.load(emap + e)
  n = tl.load(hist + e)
  tl.store(count + slot, n, slot >= 0)
@triton.jit
def _slots(y, rows, out, ROUTES: tl.constexpr, BLOCK: tl.constexpr):
 route = tl.program_id(0)
 d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
 row = tl.load(rows + route)
 value = tl.load(y + row * 4096 + d, row >= 0, 0)
 tl.store(out + route * 4096 + d, value)
def workspace_capacity(tokens, order, tight=False):
 if tokens == 0:
  return 0, 0
 routes = tokens * 8
 if tight and order in (0, 1, 2):
  rows = min(routes + 32 * 63, routes * 32)
  tiles = min(routes, routes // 256 + 64, rows // 32)
  return rows, tiles
 return routes + 32 * 256, routes // 32 + 64
def _expert_outputs(layer, x, ids, return_rows):
 t = x.shape[0]
 if t == 0:
  if return_rows:
   return x.new_empty((0, 4096)), ids.to(torch.int32), ids.to(torch.int32)
  return x.new_empty((0, 8, 4096)), ids.to(torch.int32)
 state = layer._okc_d2u
 dev = x.device
 lid = torch.empty((t, 8), device=dev, dtype=torch.int32)
 pos = torch.empty_like(lid)
 mod = state["mod"]
 fuse_init = state.get("fuse_init", False) and t <= 128
 count = torch.empty(32, device=dev, dtype=torch.int32)
 if fuse_init:
  mod.routes(ids.contiguous(), state["expert_map"], lid, pos, count)
 else:
  count.zero_()
  _routes[(triton.cdiv(t * 8, 256),)](
   ids.contiguous(), state["expert_map"], lid, pos, count, ROUTES=t * 8, BLOCK=256
   )
 maxrows, maxtiles = workspace_capacity(
  t, state["order"], state.get("tight_workspace", False)
  )
 xt = torch.empty((maxrows, 4096), device=dev, dtype=torch.bfloat16)
 inter = torch.empty_like(xt)
 y = torch.empty_like(xt)
 offsets = torch.empty(32, device=dev, dtype=torch.int32)
 rows = torch.empty_like(offsets)
 tiles = torch.empty((maxtiles, 4), device=dev, dtype=torch.int32)
 nt = torch.empty(1, device=dev, dtype=torch.int32)
 rrow = torch.empty_like(lid)
 counters = torch.empty(1 + maxtiles, device=dev, dtype=torch.int32)
 if not fuse_init:
  counters.zero_()
 mod.gather(
  x.contiguous(),
  lid,
  pos,
  count,
  xt,
  rrow,
  offsets,
  tiles,
  nt,
  rows,
  state["order"],
  counters if fuse_init else counters[:0],
  )
 mod.fused(
  layer.w13_weight,
  layer.w2_weight,
  xt,
  inter,
  y,
  tiles,
  nt,
  layer.w13_weight_scale_2,
  layer.w2_weight_scale_2,
  counters[:1],
  counters[1:],
  state["nsm"],
  )
 if return_rows:
  return y, rrow, lid
 out = torch.empty((t, 8, 4096), device=dev, dtype=x.dtype)
 _slots[(t * 8, 4)](y, rrow, out, ROUTES=t * 8, BLOCK=1024)
 return out, lid
def raw_slots(layer, x, ids):
 return _expert_outputs(layer, x, ids, return_rows=False)
def raw_rows(layer, x, ids):
 return _expert_outputs(layer, x, ids, return_rows=True)
def _pass(layer, x, ids, emap, w13, w2, gs13, gs2, xt, inter, y, maxtiles, routing, shadow_slots=None):
 state = layer._okc_d2u
 t, dev = x.shape[0], x.device
 lid = torch.empty((t, 8), device=dev, dtype=torch.int32)
 pos = torch.empty_like(lid)
 count = torch.zeros(32, device=dev, dtype=torch.int32)
 grid = (triton.cdiv(t * 8, 256),)
 _stable_routes[grid](ids, emap, *routing, lid, pos, count, ROUTES=t * 8, BLOCK=256)
 offsets = torch.empty(32, device=dev, dtype=torch.int32)
 rows = torch.empty_like(offsets)
 tiles = torch.empty((maxtiles, 4), device=dev, dtype=torch.int32)
 nt = torch.empty(1, device=dev, dtype=torch.int32)
 rrow = torch.empty_like(lid) if shadow_slots is None else torch.full_like(lid, -1)
 counters = torch.zeros(1 + maxtiles, device=dev, dtype=torch.int32)
 mod = state["mod"]
 args = (x, lid, pos, count, xt, rrow, offsets, tiles, nt, rows, state["order"])
 if shadow_slots is None:
  mod.gather(*args, counters[:0])
 else:
  mod.gather_b(*args, shadow_slots, state["nsm"])
 fused = mod.fused if shadow_slots is None else mod.fused_b
 fused(w13, w2, xt, inter, y, tiles, nt, gs13, gs2, counters[:1], counters[1:], state["nsm"])
 return rrow, lid
def workspace_capacity_rows(rows, order):
 if rows == 0:
  return 32, 1
 return rows + 32 * 63, rows // 32 + 64
def _shadow_output(layer, x, ids, scores, norm_weight, eps, weight_first):
 state = layer._okc_d2u
 rep = state["shadow"]
 t, dev = x.shape[0], x.device
 x, ids = x.contiguous(), ids.contiguous()
 cnt = torch.zeros(256, device=dev, dtype=torch.int32)
 local_pos = torch.empty_like(ids, dtype=torch.int32)
 prefix = torch.empty((triton.cdiv(t * 8, 256), 256), device=dev, dtype=torch.int32)
 rep["mod"].stable_hist(ids, local_pos, prefix, cnt)
 routing = (local_pos, prefix, cnt)
 emap_a = torch.empty(256, device=dev, dtype=torch.int32)
 emap_b = torch.empty_like(emap_a)
 slots = torch.empty((shadow.K, 2), device=dev, dtype=torch.int32)
 rep["mod"].assign(cnt, emap_a, emap_b, slots, rep["rank"], shadow.ALPHA, t)
 arena = rep["arena"]
 current = torch.cuda.current_stream(dev)
 side = arena["stream"]
 capturing = rep["mod"].is_capturing(dev.index)
 side.wait_stream(current)
 if not capturing and arena["used"]:
  side.wait_event(arena["released"])
 with torch.cuda.stream(side):
  rep["mod"].pull(rep["peers"], slots, arena["w13"], arena["w2"],
   arena["gs13"], arena["gs2"], rep["ctas"])
 maxrows, maxtiles = workspace_capacity(t, state["order"], state.get("tight_workspace", False))
 rows_b, tiles_b = workspace_capacity_rows(t, state["order"])
 xt = torch.empty((maxrows, 4096), device=dev, dtype=torch.bfloat16)
 inter = torch.empty_like(xt)
 y_a = torch.empty_like(xt)
 rrow_a, lid_a = _pass(layer, x, ids, emap_a, layer.w13_weight, layer.w2_weight,
  layer.w13_weight_scale_2, layer.w2_weight_scale_2,
  xt, inter, y_a, maxtiles, routing)
 current.wait_stream(side)
 y_b = torch.empty((rows_b, 4096), device=dev, dtype=torch.bfloat16)
 xt_b, inter_b = xt[:rows_b], inter[:rows_b]
 rrow_b, lid_b = _pass(layer, x, ids, emap_b, arena["w13"], arena["w2"],
  arena["gs13"], arena["gs2"], xt_b, inter_b, y_b, tiles_b, routing, slots)
 if not capturing:
  arena["released"].record(current)
  arena["used"] = True
 del xt, inter, xt_b, inter_b
 in_a, in_b = lid_a >= 0, lid_b >= 0
 rrow = torch.where(in_a, rrow_a, torch.where(in_b, rrow_b + maxrows, -1))
 lid = torch.where(in_a | in_b, 0, -1).to(torch.int32)
 out = finalize_expert_rows(y_a, rrow, lid, scores, norm_weight=norm_weight, eps=eps,
  weight_first=weight_first, round_product=False, expert_rows_b=y_b)
 return out
def direct_output(layer, x, ids, scores, norm_weight, eps, weight_first):
 rep = layer._okc_d2u.get("shadow")
 if (
  rep is not None
  and x.shape[0] >= rep.get("min_tokens", shadow.MIN_TOKENS)
  and shadow.enabled()
  ):
  return _shadow_output(layer, x, ids, scores, norm_weight, eps, weight_first)
 y, rrow, lid = raw_rows(layer, x, ids)
 return finalize_expert_rows(
  y,
  rrow,
  lid,
  scores,
  norm_weight=norm_weight,
  eps=eps,
  weight_first=weight_first,
  round_product=False,
  )
