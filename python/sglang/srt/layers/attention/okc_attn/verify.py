"""okc_attn: sliding-window verify-step attention (8 query tokens per request) over the FP8 KV cache, replacing FA3 for Muse Spark.

try_verify() returns the attention output [tokens, heads * 64] (bf16), or None when anything is outside the supported
envelope (the caller then runs stock FA3 unchanged). OKC_ATTN=0 disables it.
"""
from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_DIR = os.path.dirname(os.path.abspath(__file__))
_LOG2E = 1.4426950408889634
_QL = 8
_HD = 64
_state: dict = {"lib": {}, "failed": set(), "cc": {}}


def _enabled() -> bool:
    return os.environ.get("OKC_ATTN", "1") != "0"


# Hardware limits behind the thresholds below (H100 / H200: 132 SMs, 227 KB shared memory per SM, non-portable clusters up to 16).
_MAX_CLUSTER_UNITS = 16  # batch * kv heads: 16 clusters x 16 CTAs = 256 CTAs, at most two per SM on 132 SMs (one wave)
_WS_MAX_UNITS = 8  # 8 clusters x 16 CTAs = 128 CTAs <= 132 SMs: each CTA owns an SM, so the extra producer warp is free
_CLUSTER_CTAS = 16  # largest non-portable cluster; 16 CTAs x 136 keys cover window + 8 for windows up to 2168
_MAX_SLIDING_WINDOW = 2168


def _plan_cluster(batch: int, nkv: int, window: int) -> Optional[int]:
    """clslide (sliding layers): the cluster size, or None when outside its envelope."""
    ok = 0 <= window <= _MAX_SLIDING_WINDOW and batch * nkv <= _MAX_CLUSTER_UNITS
    return _CLUSTER_CTAS if ok else None


# variant -> (source file, nvcc defines, plan(batch, nkv, window) -> cluster size, None = outside its envelope)
_VARIANTS = {
    "clslide_ws": ("clslide.cu", ["-DCL_WS=1"], _plan_cluster),
    "clslide": ("clslide.cu", ["-DCL_WS=0"], _plan_cluster),
}


def _variant(is_swa: bool, batch: int, nkv: int) -> Optional[str]:
    """Kernel for this layer type and shape; None means stock FA3 (every full-attention layer)."""
    if not is_swa:
        return None
    units = batch * nkv
    return "clslide_ws" if units <= _WS_MAX_UNITS else "clslide"


def _find_nvcc() -> Optional[str]:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and os.path.exists(os.path.join(root, "bin", "nvcc")):
            return os.path.join(root, "bin", "nvcc")
    return shutil.which("nvcc")


def build(variant: str) -> Optional[str]:
    """Compile the variant's .cu to a cached shared object (JIT from source) and return its path; None if there is no nvcc."""
    nvcc = _find_nvcc()
    if nvcc is None:
        return None
    fname, defines, _ = _VARIANTS[variant]
    path = os.path.join(_DIR, fname)
    src = open(path, "rb").read()
    tag = hashlib.sha1(src + " ".join(defines).encode() + b"sm90a-v1").hexdigest()[:16]
    cache = os.path.join(tempfile.gettempdir(), "okc_attn_cache")
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"okc_attn_{variant}_{tag}.so")
    if os.path.exists(so):
        return so
    tmp = f"{so}.{os.getpid()}.tmp"  # one writer wins via rename; TP ranks may race
    cmd = [nvcc, "-O3", "-std=c++17", "-gencode=arch=compute_90a,code=sm_90a", "--shared", "-Xcompiler", "-fPIC",
           *defines, "-o", tmp, path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        logger.warning("okc_attn build failed: %s", (r.stderr or r.stdout)[-800:])
        return None
    os.replace(tmp, so)
    return so


def _lib(v):
    if v not in _state["lib"] and v not in _state["failed"]:
        try:
            so = build(v)
            if so is None:
                raise RuntimeError("no nvcc or build failure")
            lib = ctypes.CDLL(so)
            f = lib.okc_verify_launch
            f.restype = ctypes.c_int
            f.argtypes = [ctypes.c_int64] * 14 + [ctypes.c_double, ctypes.c_void_p]
            _state["lib"][v] = f
        except Exception as e:  # noqa: BLE001
            logger.warning("okc_attn disabled: %s", e)
            _state["failed"].add(v)
    return _state["lib"].get(v)


def _sm90(device) -> bool:
    key = str(device)
    if key not in _state["cc"]:
        _state["cc"][key] = torch.cuda.get_device_capability(device) == (9, 0)
    return _state["cc"][key]


def try_verify(backend, q, layer, forward_batch, metadata) -> Optional[torch.Tensor]:
    is_swa = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    if not _enabled() or not q.is_cuda or q.dtype != torch.bfloat16 or not _sm90(q.device):
        return None
    hq, hkv, hd = layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim
    if (hd != _HD or layer.v_head_dim != _HD or hkv < 1 or hq != 8 * hkv or backend.page_size != 1 or backend.topk > 1
            or layer.k_scale is not None or layer.v_scale is not None or layer.logit_cap != 0 or layer.is_cross_attention
            or metadata.swa_spec_metadata is not None or metadata.max_seq_len_q != _QL
            or backend.local_attn_builder is not None or backend.kv_cache_dtype != torch.float8_e4m3fn):
        return None
    pt = metadata.page_table
    if is_swa and backend.use_sliding_window_kv_pool:
        pt = metadata.swa_page_table
    lens = metadata.cache_seqlens_int32
    if pt is None or lens is None or pt.dtype != torch.int32 or pt.stride(1) != 1 or lens.dtype != torch.int32 \
            or not lens.is_contiguous():
        return None
    batch = lens.shape[0]
    q = q.view(-1, hq, hd)
    if q.shape[0] != batch * _QL or q.stride(2) != 1 or q.stride(1) != _HD:
        return None
    kc, vc = backend.get_paged_mha_kv_cache(layer)
    if (kc.dtype != torch.float8_e4m3fn or vc.dtype != torch.float8_e4m3fn or kc.stride(2) != _HD or vc.stride(2) != _HD
            or kc.stride(3) != 1 or vc.stride(3) != 1 or kc.stride(0) != vc.stride(0)):
        return None
    window = int(layer.sliding_window_size) if is_swa else -1
    vname = _variant(is_swa, batch, hkv)
    if vname is None or vname in _state["failed"]:
        return None
    var = _VARIANTS.get(vname)
    ns = var[2](batch, hkv, window) if var else None
    lib = _lib(vname) if ns is not None else None
    if lib is None:
        return None
    out = torch.empty((batch * _QL, hq * hd), dtype=torch.bfloat16, device=q.device)
    rc = lib(q.data_ptr(), q.stride(0), kc.data_ptr(), vc.data_ptr(), kc.stride(0), pt.data_ptr(), pt.stride(0),
             lens.data_ptr(), out.data_ptr(), 0, batch, hkv, ns, window,
             float(layer.scaling) * _LOG2E, torch.cuda.current_stream().cuda_stream)
    if rc != 0:  # e.g. a cluster launch the device cannot place: drop this variant, FA3 serves from now on
        logger.warning("okc_attn %s launch failed (cuda error %s), disabled", vname, rc)
        _state["failed"].add(vname)
        return None
    return out
