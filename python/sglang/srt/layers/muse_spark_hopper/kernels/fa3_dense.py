# Copyright 2026 KarLex AI, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FA3 extend over a dense copy of the page-size-1 FP8 KV cache.

For long prefill extends on full-attention layers, one gather kernel copies each
sequence's K / V rows into a dense [B, max_pages, Hkv, D] buffer and FA3 runs
without a page table, so its K / V loads are contiguous. FA3 computes the same
result from the same values, so the output bits do not change.
"""

import ctypes

import torch
from cuda.bindings import driver as _cu

from sglang.srt.layers.muse_spark_hopper.kernels import nvrtc as _nv

_SRC = r"""
struct GP { const unsigned char* kc; const unsigned char* vc; const int* pt; const int* seqlens; unsigned char* kd;
            unsigned char* vd; long long pt_stride; int max_pages; int row_bytes; };
extern "C" __global__ void __launch_bounds__(256) fa3d_gather(const GP p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int b = blockIdx.y, k0 = blockIdx.x * 64;
  const int sk = p.seqlens[b];
  const int zend = min(p.max_pages, (sk + 159) / 160 * 160);
  const int chunks = p.row_bytes >> 4;
  for (int i = threadIdx.x; i < 64 * chunks; i += 256) {
    const int key = k0 + i / chunks, c = i % chunks;
    if (key >= zend) continue;
    uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = kv;
    if (key < sk) {
      const long long slot = p.pt[(long long)b * p.pt_stride + key];
      kv = reinterpret_cast<const uint4*>(p.kc + slot * p.row_bytes)[c];
      vv = reinterpret_cast<const uint4*>(p.vc + slot * p.row_bytes)[c];
    }
    const long long dst = ((long long)b * p.max_pages + key) * p.row_bytes;
    reinterpret_cast<uint4*>(p.kd + dst)[c] = kv;
    reinterpret_cast<uint4*>(p.vd + dst)[c] = vv;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
"""


class _GP(ctypes.Structure):
    _fields_ = [("kc", ctypes.c_void_p), ("vc", ctypes.c_void_p), ("pt", ctypes.c_void_p),
                ("seqlens", ctypes.c_void_p), ("kd", ctypes.c_void_p), ("vd", ctypes.c_void_p),
                ("pt_stride", ctypes.c_longlong), ("max_pages", ctypes.c_int), ("row_bytes", ctypes.c_int)]


_FN = None
name = "fa3_dense"


def build():
    global _FN
    if _FN is None:
        _FN = _nv.check(_cu.cuModuleGetFunction(_nv.load_module(_nv.compile_cubin(_SRC, "fa3_dense")),
                                                b"fa3d_gather"))
    return _FN


def precompile(device) -> None:
    build()


def usable(k_cache, page_table, num_tokens):
    """Long extends on full layers with a page-size-1 FP8 cache, outside CUDA graph capture.

    From 2,048 query tokens the copy (one pass over the context) costs less than what the
    contiguous loads save across the extend's query tiles; shorter extends keep the paged call."""
    return (num_tokens >= 2048 and page_table is not None and k_cache.element_size() == 1
            and (k_cache.dim() == 3 or k_cache.shape[1] == 1) and k_cache.is_contiguous()
            and not torch.cuda.is_current_stream_capturing())


def extend(fa, q, k_cache, v_cache, page_table, cache_seqlens, **kwargs):
    """fa(q=q, k_cache=..., v_cache=..., page_table=..., cache_seqlens=..., **kwargs) through a dense
    [B, max_pages, Hkv, D] copy of K / V and no page table."""
    hkv, d = k_cache.shape[-2], k_cache.shape[-1]
    b, max_pages = page_table.shape
    kd = torch.empty((b, max_pages, hkv, d), dtype=k_cache.dtype, device=k_cache.device)
    vd = torch.empty_like(kd)
    gp = _GP(k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), cache_seqlens.data_ptr(), kd.data_ptr(),
             vd.data_ptr(), page_table.stride(0), max_pages, hkv * d)
    _nv.launch(build(), ((max_pages + 63) // 64, b), 256, torch.cuda.current_stream(k_cache.device).cuda_stream, (gp,),
               pdl=True)
    kwargs.pop("scheduler_metadata", None)
    return fa(q=q, k_cache=kd, v_cache=vd, cache_seqlens=cache_seqlens, **kwargs)
