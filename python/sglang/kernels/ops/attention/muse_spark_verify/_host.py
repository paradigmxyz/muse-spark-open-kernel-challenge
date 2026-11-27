# Ported from gauravjain14/muse-okc-submissions (https://github.com/gauravjain14/muse-okc-submissions), commit 30a2bcf,
# muse_attention_decode/10_b1_latency_trims_stack/build.py. Copyright the okc-kernels authors, licensed under the
# Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). This file is the host side of its XD
# modules and sliding XE with SGLang precision.
"""Fused gated attention for Muse Spark q_len-8 target verify on SM90 (16 query / 2 KV heads of 64, FP8 KV cache)."""

import ctypes
import math
import struct

import torch

from sglang.kernels.ops.attention.muse_spark_verify._src_xe import SOURCE as XE_SRC


def _nvrtc_cubin(src, name, opts):
    from cuda.bindings import driver, nvrtc

    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), name, 0, [], [])
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if int(err) != 0:
        raise RuntimeError(f"NVRTC ({name.decode()}) failed:\n" + log.decode(errors="replace"))
    _, n = nvrtc.nvrtcGetCUBINSize(prog)
    cub = b" " * n
    nvrtc.nvrtcGetCUBIN(prog, cub)
    err, mod = driver.cuModuleLoadData(cub)
    if int(err) != 0:
        raise RuntimeError(f"cuModuleLoadData ({name.decode()}) {err}")
    return driver, mod


def fa3_scale_log2(cfg):
    """FA3's softmax_scale_log2: float(float(softmax_scale) * M_LOG2E) (mainloop_fwd_sm90_tma_gmma_ws.hpp:632),"""
    scale = struct.unpack("f", struct.pack("f", cfg["sm_scale"] * cfg["qk_scale_factor"]))[0]
    return struct.unpack("f", struct.pack("f", scale * math.log2(math.e)))[0]



class _XeMod:
    def __init__(self, defs):
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"-std=c++17", b"-default-device"]
        opts += [b"-D" + x.encode() for x in defs]
        self.opts = opts
        self.d, self.m = _nvrtc_cubin(XE_SRC, b"xe_b1s.cu", opts)
        self.f = {}

    def refit(self, name, block, smem):
        """V6: the module keeps local memory: rungs j / p of the same source (muse_spark_nvrtc.ladder)."""
        from sglang.kernels.ops import muse_spark_nvrtc as nv

        try:
            self.m, notes = nv.ladder(XE_SRC, b"xe_b1s.cu", self.opts, name, block, smem, _ATT_LOCAL_MAX, self.m)
        except Exception as e:
            self.rung = str(e)[:300]
            return False
        self.rung, self.f = ", ".join(notes), {}
        return True

    def func(self, name, smem):
        f = self.f.get(name)
        if f is None:
            d = self.d
            err, f = d.cuModuleGetFunction(self.m, name.encode())
            if int(err) != 0:
                raise RuntimeError(f"XE cuModuleGetFunction {name} {err}")
            if name.startswith("xe_b1s_8c6"):
                (err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1)
            if smem:
                (err,) = d.cuFuncSetAttribute(f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                if int(err) != 0:
                    raise RuntimeError(f"XE cuFuncSetAttribute {name} {err}")
            self.f[name] = f
        return f

    def _cfg(self, grid, block, smem, stream=None):
        cfg = self.d.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid[0], grid[1], grid[2] if len(grid) > 2 else 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        if stream is not None:
            cfg.hStream = stream
        cfg.attrs = []
        cfg.numAttrs = 0
        return cfg

    def resources_ok(self, name, block, smem, clusters):
        """No local memory (spills), and ``clusters`` 6-CTA clusters co-resident at this block / smem."""
        d = self.d
        f = self.func(name, smem)
        err_l, local = d.cuFuncGetAttribute(d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        err_r, regs = d.cuFuncGetAttribute(d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
        err_c, n = d.cuOccupancyMaxActiveClusters(f, self._cfg((6, 1), block, smem))
        if any(int(e) != 0 for e in (err_l, err_r, err_c)):
            return False, "attribute query failed"
        info = f"{int(regs)}r {int(local)}B(sf {0 if not local else '?'}) cl{int(n)}"
        return int(local) <= _ATT_LOCAL_MAX and int(n) >= clusters, info

    def launch(self, name, grid, block, smem, args):
        f = self.func(name, smem)
        raw = ctypes.create_string_buffer(len(args) + 128)
        addr = (ctypes.addressof(raw) + 63) // 64 * 64
        ctypes.memmove(addr, args, len(args))
        argv = (ctypes.c_void_p * 1)(addr)
        stream = self.d.CUstream(torch.cuda.current_stream().cuda_stream)
        (err,) = self.d.cuLaunchKernelEx(self._cfg(grid, block, smem, stream), f, ctypes.addressof(argv), 0)
        if int(err) != 0:
            raise RuntimeError(f"XE launch {name} {err}")


_XE_SMEM = 120000

_ATT_LOCAL_MAX = 0
_XE_MODULE = None
_XE_STATE = {"tried": False, "info": ""}
_XE_ROPE_VARIANTS = (1, 2, 3, 4, 0)


def _xe_plan(L, B=1):
    """16 independent 6-CTA clusters per request; requests use separate grid.z planes."""
    assert L == 8
    return "xe_b1s_8c6", (6, 16, B), 384


def _xe_ok(data):
    """Metadata only: startup-qualified batches, q_len 8, aligned physical KV rows and interleaved RoPE."""
    if _XE_MODULE is None:
        return False
    cfg = data["config"]
    if not (cfg["batch"] in getattr(_XE_MODULE, "batches", {1}) and cfg["q_len"] == 8 and cfg["window"] == 2048 and cfg["rope_theta"]):
        return False
    if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and cfg["page_size"] == 1):
        return False
    qkv, pos, cs = data["qkv"], data.get("positions"), data.get("cos_sin_cache")
    if qkv.shape[-1] != 2304 or not qkv.is_contiguous() or any(t.stride()[-2:] != (64, 1) or t.stride(0) < 128 or t.stride(0) >= 2**31 or t.stride(0) % 16
                                              for t in (data["k_cache"], data["v_cache"])):
        return False
    if pos is None or pos.dtype != torch.int64 or not pos.is_contiguous() or pos.numel() != cfg["batch"] * 8:
        return False
    return (cs is not None and cs.dtype == torch.float32 and cs.dim() == 2 and cs.shape[1] == 64
            and cs.is_contiguous() and cs.device == qkv.device)


def _xe_args(data, out):
    cfg = data["config"]
    kc, vc = data["k_cache"], data["v_cache"]
    args = b"".join(struct.pack("Q", t.data_ptr()) for t in (data["page_table"], data["seq_lens"], kc, vc))
    args += struct.pack("qii", data["page_table"].stride(0), kc.stride(0), vc.stride(0))
    args += b"".join(struct.pack("Q", t.data_ptr()) for t in (
        data["qkv"], data["cos_sin_cache"], out, data["k_scale"], data["v_scale"], data["cache_loc"], kc, vc))
    args += struct.pack("qiiff", kc.numel() // 128, cfg["window"], data["qkv"].shape[-1], fa3_scale_log2(cfg),
                        cfg["qk_scale_factor"])
    args += struct.pack("QQ", data["seq_lens"].element_size() // 4, data["positions"].data_ptr())
    return args


def _xe_kernel_fn(data, module=None):
    B, L = data["config"]["batch"], data["config"]["q_len"]
    out = torch.empty((B, L, 1024), dtype=torch.bfloat16, device=data["qkv"].device)
    name, grid, block = _xe_plan(L, B)
    mod = module or _XE_MODULE
    mod.launch(getattr(mod, "kernel", name), grid, block, _XE_SMEM, _xe_args(data, out))
    return out


def _xe_rope_probe(mod, dev):
    """Bit comparison of the kernel's RMSNorm -> BF16 -> RoPE -> BF16 steps (xe_rope_probe, same module) with the"""
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm

    g = torch.Generator(device=dev).manual_seed(5353)
    T = 4096
    m = torch.randint(128, 256, (T, 2304), device=dev, generator=g, dtype=torch.int64).float() / 128.0
    sign = torch.randint(0, 2, (T, 2304), device=dev, generator=g, dtype=torch.int64).float() * 2 - 1
    qkv = (m * sign).to(torch.bfloat16).contiguous()
    pos = torch.randint(0, 65536, (T,), device=dev, generator=g, dtype=torch.int64)
    cs = (torch.rand((65536, 64), device=dev, generator=g, dtype=torch.float32) * 2 - 1).contiguous()
    q_ref, k_ref = FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-5)(qkv, pos, cs)
    q = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
    k = torch.empty((T, 128), dtype=torch.bfloat16, device=dev)
    args = struct.pack("QQQQQii", qkv.data_ptr(), pos.data_ptr(), cs.data_ptr(), q.data_ptr(), k.data_ptr(), T, 2304)
    mod.launch("xe_rope_probe", ((T * 18 + 7) // 8, 1), 256, 0, args)
    torch.cuda.synchronize(dev)
    return int((q.view(torch.int16) != q_ref.contiguous().view(torch.int16)).sum()
               + (k.view(torch.int16) != k_ref.contiguous().view(torch.int16)).sum())


def _rel_l2(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _xe_selftest(mod, cfg, dev):
    from sglang.kernels.ops.attention.muse_spark_verify._xe_qualify import qualify

    return qualify(mod, cfg, dev)


def init_xe(cfg):
    """Compile XE once, pick the RoPE variant that matches the stock kernel bit for bit, check resources (no"""
    global _XE_MODULE
    if _XE_STATE["tried"]:
        return _XE_MODULE is not None
    _XE_STATE["tried"] = True
    dev = torch.device("cuda", torch.cuda.current_device())
    notes = []
    try:
        for v in _XE_ROPE_VARIANTS:
            mod = _XeMod([f"XE_ROPE={v}"])
            bad = _xe_rope_probe(mod, dev)
            notes.append(f"rope variant {v}: {bad} differing values")
            if bad:
                continue
            import copy

            chosen, resources = None, []
            for name in ("xe_b1s_8c6", "xe_b1s_8c6_u"):
                trial = copy.copy(mod)
                trial.f = {}
                try:
                    ok, info = trial.resources_ok(name, 384, _XE_SMEM, 16)
                    if not ok and trial.refit(name, 384, _XE_SMEM):
                        bad = _xe_rope_probe(trial, dev)
                        ok, info = trial.resources_ok(name, 384, _XE_SMEM, 16)
                        ok = ok and not bad
                        notes.append(f"rungs {trial.rung}; rope {bad}; {info}")
                    elif not ok:
                        notes.append(f"rungs {trial.rung}")
                    resources.append(name.rsplit('_', 1)[-1] + " " +
                                     (trial.rung.split(": ", 1)[-1][:140] if getattr(trial, "rung", "") else info))
                    if ok and chosen is None:
                        trial.kernel = name
                        chosen = trial
                except Exception as e:
                    resources.append(f"{name.rsplit('_', 1)[-1]} {type(e).__name__}")
            notes.extend(resources)
            _XE_STATE["summary"] = "; ".join(resources)
            if chosen is None:
                break
            mod = chosen
            mod.selection = "; ".join(resources)
            ok, ex, es, kv = _xe_selftest(mod, cfg, dev)
            notes.append(f"self-test rel L2 vs stock {ex:.2e} (stock vs stock {es:.2e}), K/V byte diffs {kv}")
            if ok:
                _XE_MODULE = mod
                notes.append(getattr(mod, "qualification", ""))
            _XE_STATE["summary"] += "; " + getattr(mod, "qualification", "")
            break
    except Exception as e:
        notes.append(f"error: {e}")
        _XE_STATE["summary"] = str(e)[:80] + "; " + _XE_STATE.get("summary", "")
    torch.cuda.empty_cache()
    _XE_STATE["info"] = "; ".join(notes)
    return _XE_MODULE is not None



# Full attention uses the ordinary backend in this build.
_XD_MOD = None
_XD_ERR = ["not installed (byte budget)"]


def init(device=None):
    return None


def kernel_fn(data):
    return _xe_kernel_fn(data) if _xe_ok(data) else None
