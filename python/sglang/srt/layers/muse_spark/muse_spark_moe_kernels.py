"""CUDA kernels for Muse Spark's routed experts on SM90 (Marlin backend, NVFP4 weights, BF16 activations).

The weights stay NVFP4. They are repacked once at load, and the kernels are compiled in-process with NVRTC through
cuda-python. One weight copy serves two engines, chosen by the number of tokens M in the call:

  WGMMA  M <= 2048: a persistent queue of (expert, 64-token pass, tile group) items, register-sourced WGMMA for passes with
         many tokens and mma.sync for the rest, muse_spark_moe_wgmma.py.
  wide   larger calls, which are prefill chunks: one CTA per SM, a producer warpgroup staging up to 256 token rows and the
         weight words of 8 tiles into an mbarrier ring, consumers running WGMMA m64n256. An expert's weights are read once
         per 256 tokens instead of once per 64, which is what limits a large call.

L8 is the packed weight layout (POS below). prepare() reorders the 4-bit codes of each (row, K-chunk) so an MMA lane loads 16
contiguous bytes, and re-encodes each block's E4M3 scale as an 8-bit code that expands to its BF16 multiplier with one integer
multiply-add. Only normal-scale block values are representable: a block with a zero or subnormal scale becomes a zero block,
which is what Marlin's BF16 multiply gives. prepare() can fold a negative scale into the sign of the block's codes, but
prepare_from_layer keeps any layer with a negative nonzero block scale on Marlin, so serving never relies on that fold.
Global scales follow Marlin's BF16 conversion and 2^119 encoding; block weights use the compensating 2^-119 encoding.
Nothing is stored dequantised. See prepare() for the immutable, device-bound lifecycle contract.
"""

import ctypes
import logging

import numpy as np
import torch
from cuda.bindings import driver as cu
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_moe_wgmma as _wgmma
from sglang.srt.layers.muse_spark.muse_spark_moe_common_source import (
    CUDA_BF16_AND_SYNC_HELPERS,
    CUDA_MMA_AND_MEMORY_HELPERS,
    CUDA_PDL_AND_ACTINFO_HELPERS,
    CUDA_SILU_AND_SCALE_HELPERS,
)

logger = logging.getLogger(__name__)

H = 4096
I = 4096
MAX_TOKENS = 16384  # largest kernel call; a larger batch runs in pieces


# POS[p][h] = bit positions of (sign, e1, e0, m) of the code of pair p, half h, in the 32-bit L8 word.
POS = (((15, 8, 7, 6), (31, 24, 23, 22)),
       ((5, 30, 29, 28), (21, 14, 13, 12)),
       ((2, 27, 26, 25), (18, 11, 10, 9)),
       ((1, 0, 4, 3), (17, 16, 20, 19)))


def _scale_lut(device):
    lut = np.zeros(128, dtype=np.uint8)
    for b in range(128):
        if b >= 8:
            lut[b] = b + 16
        else:
            lut[b] = 0  # Marlin's subnormal E4M3 scale decode underflows the weight product
    return torch.from_numpy(lut).to(device)


def _unpack_codes(w):
    lo = w & 15
    hi = w >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _repack(w, sf, kind, lut):
    """w uint8 [E, R, K/2], sf uint8 view of e4m3 [E, R, K/16].
    Returns words int32 [E, T, 64, 32, 4] and scale bytes uint8 [E, T, 8, 32, 16]."""
    E, R, K2 = w.shape
    K = K2 * 2
    dev = w.device
    codes = _unpack_codes(w).view(E, R, K // 16, 16)
    mag = sf & 0x7F
    neg = (sf >> 7) != 0
    codes = torch.where((mag < 8).unsqueeze(-1), torch.zeros_like(codes), codes)
    codes = codes ^ (neg.unsqueeze(-1).to(torch.uint8) * 8)
    codes = codes.view(E, R, K)
    smap = lut[mag.long()]                                 # [E, R, K/16]
    if kind == "w13":
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
        rowA = tau                                         # [T, 8]
        rowB = tau + R // 2
    else:
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
        rowA = tau
        rowB = tau + 8
    CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)   # [E,T,g,kc,t,s,hi,u]
    CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
    word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
    for p in range(4):
        src = CA if p % 2 == 0 else CB
        hi = p // 2
        for h in range(2):
            c = src[..., hi, h].to(torch.int32)
            for b, pos in zip((3, 2, 1, 0), POS[p][h]):
                word |= ((c >> b) & 1) << pos
    out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()    # [E,T,kc,g,t,s]
    SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)    # [E,T,g,kc,t]
    SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
    sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 8, 8, 4, 2)   # [E,T,g,grp,c,t,rowsel]
    out_s = sc.permute(0, 1, 3, 2, 5, 4, 6).contiguous()   # [E,T,grp,g,t,c,rowsel]
    return out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 8, 32, 16)


def _check_weights(w):
    E = w["w13"].shape[0]
    want = {"w13": ((E, 2 * I, H // 2), torch.uint8), "w13_sf": ((E, 2 * I, H // 16), torch.float8_e4m3fn),
            "w13_gs": ((E,), torch.float32), "w2": ((E, H, I // 2), torch.uint8),
            "w2_sf": ((E, H, I // 16), torch.float8_e4m3fn), "w2_gs": ((E,), torch.float32)}
    dev = w["w13"].device
    for k, (shape, dt) in want.items():
        t = w[k]
        if tuple(t.shape) != shape or t.dtype != dt or not t.is_cuda:
            raise ValueError(f"muse_spark_moe: weights[{k!r}] must be a CUDA {dt} tensor of shape {shape}, got {tuple(t.shape)} {t.dtype}")
        if t.device != dev:
            raise ValueError(f"muse_spark_moe: weights[{k!r}] is on {t.device}, expected every weight tensor on {dev}")
    if not 1 <= E <= 256:
        raise ValueError(f"muse_spark_moe: expected 1..256 experts, got {E}")
    # the repacking below is only defined for finite scales: E4M3 has no infinity, its NaN has magnitude bits 0x7f
    for k in ("w13_sf", "w2_sf"):
        if bool(((w[k].view(torch.uint8) & 0x7F) == 0x7F).any()):
            raise ValueError(f"muse_spark_moe: weights[{k!r}] contains a NaN block scale")
    for k in ("w13_gs", "w2_gs"):
        if not bool(torch.isfinite(w[k]).all()):
            raise ValueError(f"muse_spark_moe: weights[{k!r}] contains a non-finite global scale")


def prepare(weights):
    """Create immutable, device-bound serving state, consuming native weights.

    The owner drops the native parameters after success. State tensors are held in a plain dict: Module.to()/state_dict()
    do not move or export them. Prepare on the final device and keep the state alive through CUDA graph replay. Online
    updates or repacking require a fresh model and graph capture; no extra weight copy is retained. Returns None when this
    device cannot run the engines, which keeps the Marlin path.
    """
    _check_weights(weights)
    dev = weights["w13"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    lut = _scale_lut(dev)
    n_e = weights["w13"].shape[0]
    # Resolved once at load time, never during graph capture or replay.
    st = {"pdl": _pdl_capable(didx), "sms": torch.cuda.get_device_properties(dev).multi_processor_count}
    for name, kind in (("w13", "w13"), ("w2", "w2")):
        ws, ss_ = [], []
        for e0 in range(0, n_e, 8):
            sl = slice(e0, min(e0 + 8, n_e))
            a, b = _repack(weights[name][sl], weights[name + "_sf"][sl].view(torch.uint8), kind, lut)
            ws.append(a)
            ss_.append(b)
        st[name + "_w"] = torch.cat(ws).contiguous()
        st[name + "_s"] = torch.cat(ss_).contiguous()
        # Marlin rounds the checkpoint scale to BF16, then encodes it by 2^119.
        # Widen only for the route metadata ABI; all values stay BF16.
        st[name + "_gs"] = (weights[name + "_gs"].to(torch.bfloat16) * (2.0 ** 119)).float().contiguous()
        del ws, ss_
    if not _wgmma.attach(st):
        return None
    _wide_module(didx)
    torch.cuda.synchronize()
    return st


def bind_norm(st, eff_weight):
    """Attach the post-expert norm's effective BF16 weight (what the fused finalize multiplies by)."""
    if tuple(eff_weight.shape) != (H,) or eff_weight.dtype != torch.bfloat16:
        raise ValueError("muse_spark_moe: post-expert norm weight must be bfloat16 [4096]")
    st["nw"] = eff_weight.contiguous()


def _pdl_capable(didx):
    """Configuration metadata only; no kernel probe, result test or capture detection."""
    major, _ = torch.cuda.get_device_capability(didx)
    required = ("CUlaunchConfig", "CUlaunchAttribute", "CUlaunchAttributeID", "cuLaunchKernelEx")
    if major < 9 or not all(hasattr(cu, name) for name in required):
        return False
    if not hasattr(cu.CUlaunchAttributeID, "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION"):
        return False
    err, version = cu.cuDriverGetVersion()
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuDriverGetVersion failed: {err}")
    return version >= 12030


def _launch(fn, grid, block, smem, stream_ptr, args, pdl=False):
    """Launch a cuda-python CUfunction on the caller's stream; route always uses the plain path."""
    vals, types = [], []
    for a in args:
        if isinstance(a, np.integer):
            vals.append(int(a)); types.append(ctypes.c_int)
        else:
            vals.append(int(a)); types.append(ctypes.c_void_p)
    if pdl:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(stream_ptr)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        err, = cu.cuLaunchKernelEx(cfg, fn, (tuple(vals), tuple(types)), 0)
    else:
        err, = cu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, smem, cu.CUstream(stream_ptr),
                                 (tuple(vals), tuple(types)), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA kernel launch failed: {err}")


def _check_inputs(data, st):
    cfg = data["config"]
    x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    if x.dim() != 2 or x.shape[1] != H or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError(f"muse_spark_moe: hidden_states must be a CUDA bfloat16 [M, {H}] tensor")
    M = x.shape[0]
    if tuple(ids.shape) != (M, 8) or ids.dtype != torch.int32:
        raise ValueError("muse_spark_moe: topk_ids must be int32 [M, 8] (top_k = 8)")
    if tuple(tw.shape) != (M, 8) or tw.dtype != torch.float32:
        raise ValueError("muse_spark_moe: topk_weights must be float32 [M, 8]")
    dev = st["w13_w"].device
    if x.device != dev or ids.device != dev or tw.device != dev:
        raise ValueError(f"muse_spark_moe: hidden_states, topk_ids and topk_weights must be on the weights' device {dev}, "
                         f"got {x.device}, {ids.device}, {tw.device}")
    if M > MAX_TOKENS:
        raise ValueError(f"muse_spark_moe: batch size {M} exceeds the supported maximum of {MAX_TOKENS} tokens")
    if cfg.get("top_k", 8) != 8 or cfg.get("d_hidden", H) != H or cfg.get("d_expert", I) != I:
        raise ValueError("muse_spark_moe: only top_k = 8, d_hidden = d_expert = 4096 are supported")
    ls, lc = int(cfg["local_start"]), int(cfg["local_count"])
    n_exp = st["w13_gs"].shape[0]
    if ls != st.get("local_start", 0) or not 0 <= ls <= 256 - lc or not 0 < lc <= min(256, n_exp):
        raise ValueError(f"muse_spark_moe: local experts [{ls}, {ls + lc}) do not match the {n_exp} prepared experts "
                         f"starting at global id {st.get('local_start', 0)} (at most 256 experts)")
    return M, lc, ls


def kernel_fn(data, st):
    M, lc, ls = _check_inputs(data, st)
    x, ids, tw = data["hidden_states"].contiguous(), data["topk_ids"].contiguous(), data["topk_weights"].contiguous()
    if M == 0:
        return torch.zeros((0, H), dtype=torch.bfloat16, device=x.device)
    if M <= _wgmma.MAX_TOKENS:
        return _wgmma.forward(x, ids, tw, st, lc, _launch)   # reads local_start from the device copy set at prepare
    return _wide_forward(x, ids, tw, st, lc, ls)


# ---------------------------------------------------------------------------------------------
# SGLang glue (MuseSpark1xFp4Experts, Marlin backend)
_EPS = 1e-8


def expert_id_map(expert_map, device):
    """Global-to-local id table for one index launch; its extra last slot keeps the -1 drop sentinel at -1 (a negative index wraps)."""
    if expert_map is None:
        return None
    return torch.cat((expert_map, expert_map.new_full((1,), -1))).to(device)


def contiguous_local_start(expert_map, local_count):
    """First global id of this rank's experts when they form one contiguous run in global order (the standard EP split),
    else None. The kernels then take global ids as they are: an id outside [start, start + local_count), including the
    -1 drop sentinel, belongs to another rank, so no id-map launch is needed."""
    if expert_map is None:
        return 0
    m = expert_map.detach().to("cpu", torch.int64)
    local = (m >= 0).nonzero().flatten()
    if local.numel() != local_count or local_count == 0:
        return None
    start = int(local[0])
    if int(local[-1]) != start + local_count - 1:
        return None
    if not torch.equal(m[start:start + local_count], torch.arange(local_count, dtype=torch.int64)):
        return None
    return start


def prepare_from_layer(layer):
    """Repack one layer's native checkpoint-format NVFP4 experts for the kernel; None keeps the Marlin path."""
    if not envs.SGLANG_MUSE_SPARK_MOE_KERNELS.get() or not torch.cuda.is_available():
        return None
    w13 = getattr(layer, "gate_up_proj", None)
    if w13 is None or not w13.is_cuda or torch.cuda.get_device_capability(w13.device)[0] != 9:
        return None
    if not layer.moe_runner_config.is_gated or (layer.hidden_size, layer.intermediate_size_per_partition) != (H, I):
        return None
    if layer.params_dtype != torch.bfloat16:
        return None
    for top_k in (getattr(layer, "top_k", None), getattr(layer.moe_runner_config, "top_k", None)):
        if top_k is not None and top_k != 8:
            return None
    # The parent binds the real module before loading. Defaults are not evidence
    # of eligibility: unknown norm metadata must keep the Marlin representation.
    norm = getattr(layer, "post_expert_norm", None)
    if norm is None:
        norm = getattr(layer, "_post_expert_norm", None)
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or getattr(norm, "eps", None) != _EPS:
        return None
    # Marlin does not fold negative block-scale signs as this repack does.
    # Decide at load time, before preparation/deletion, outside graph capture.
    for scale in (layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale):
        scale_bytes = scale.data.view(torch.uint8)
        # Sign bit plus nonzero magnitude; E4M3 -0 (0x80) stays eligible.
        if bool((scale_bytes > 0x80).any()):
            return None
    gs13 = layer.gate_up_proj_weight_scale_2
    # Match Marlin's gate-column collapse, including its existing approximation.
    try:
        st = prepare({
            "w13": w13.data, "w13_sf": layer.gate_up_proj_weight_scale.data,
            "w13_gs": (gs13[:, 0] if gs13.dim() == 2 else gs13).data.float().contiguous(),
            "w2": layer.down_proj.data, "w2_sf": layer.down_proj_weight_scale.data,
            "w2_gs": layer.down_proj_weight_scale_2.data.float().contiguous()})
    except (RuntimeError, ValueError) as err:
        # The native weights are untouched until the caller takes the state, so Marlin can still prepare them.
        logger.warning("Muse Spark MoE kernels unavailable, keeping the Marlin path: %s", err)
        return None
    if st is not None:
        st["local_count"] = int(layer.num_local_experts)
        expert_map = getattr(layer, "_expert_map", None)
        start = contiguous_local_start(expert_map, st["local_count"])
        # Contiguous experts: the kernels subtract the device local_start from global ids. Any other placement keeps
        # the table (one index launch per call).
        st["local_start"] = 0 if start is None else start
        st["id_map"] = expert_id_map(expert_map, w13.device) if start is None else None
        st["wgmma"]["ls"].fill_(st["local_start"])
        logger.info("Muse Spark MoE kernels prepared: %d local experts, %s", st["local_count"],
                    "id table" if start is None else f"global ids from {start}")
    return st


def forward_experts(st, hidden_states, topk_scores, local_topk_ids, norm_weight, norm_eps, weight_first):
    """Routed experts + post-expert RMSNorm + weighted sum, as the Marlin path followed by its fused finalize.
    local_topk_ids: int32 [M, 8]; ids in [st["local_start"], st["local_start"] + local_count) are this rank's experts,
    anything else (another rank's expert, or -1) is dropped. With contiguous experts these are the router's global ids;
    otherwise they come through st["id_map"] and local_start is 0."""
    if norm_eps != _EPS or not weight_first:
        raise ValueError("muse_spark_moe: kernel implements the weight-first post-expert norm with eps 1e-8")
    if st.get("nw") is not norm_weight:
        bind_norm(st, norm_weight)
    x = hidden_states.contiguous()
    tw = topk_scores.to(torch.float32).contiguous()
    M = x.shape[0]
    cfg = {"local_start": st.get("local_start", 0), "local_count": st["local_count"]}
    if M <= MAX_TOKENS:
        return kernel_fn({"hidden_states": x, "topk_ids": local_topk_ids, "topk_weights": tw, "config": cfg}, st)
    # Every piece keeps at least 32 tokens, so it uses the FMA variance form that one call of the whole batch would use
    # (see muse_spark_moe_wgmma_source): no short last piece.
    cuts = list(range(MAX_TOKENS, M, MAX_TOKENS))
    if 0 < M % MAX_TOKENS < 32:
        cuts[-1] -= 32
    bounds = [0, *cuts, M]
    outs = [kernel_fn({"hidden_states": x[a:b], "topk_ids": local_topk_ids[a:b], "topk_weights": tw[a:b], "config": cfg}, st)
            for a, b in zip(bounds, bounds[1:])]
    return torch.cat(outs)


_WIDE_CUDA_SRC = (
    r'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256
''' +
    CUDA_MMA_AND_MEMORY_HELPERS +
    CUDA_BF16_AND_SYNC_HELPERS +
    r'''// meta layout (int32): header [0]=n_act, [1]=wk1 work-queue counter, [2]=wk2 work-queue counter, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, unused[LC_MAX] @ META_DONE,
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so the previous combine completes before any next-call reset. Combine waits before every
// predecessor-produced read.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// The L8 weights hold K = 64*kc + 16*t + 4*s + 2*hi + u in canonical fragment slot 16*s + 8*hi + 2*t + u, so the
// WGMMA B operand (x, inter) is stored with the same order inside each 64-wide K chunk: element k goes to l8_col(k).
__device__ __forceinline__ int l8_col(int k) {
  return (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 1) & 1) << 3) | (((k >> 4) & 3) << 1) | (k & 1);
}
// x -> xp in that order (pair j of a chunk reads pair rotr5(j, 2)), with one 16-byte store per thread: output pairs
// 4a..4a+3 of a chunk are input pairs a, a+8, a+16, a+24.
extern "C" __global__ void __launch_bounds__(256)
xperm4_kernel(const u32* __restrict__ x, uint4* __restrict__ xp, int n4) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n4) {
    const u32* src = x + ((i >> 3) << 5) + (i & 7);
    uint4 v;
    v.x = __ldg(src); v.y = __ldg(src + 8); v.z = __ldg(src + 16); v.w = __ldg(src + 24);
    xp[i] = v;
  }
}

''' +
    CUDA_PDL_AND_ACTINFO_HELPERS +
    r'''
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u
''' +
    CUDA_SILU_AND_SCALE_HELPERS +
    r'''
__device__ __forceinline__ u32 p_smem(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void p_cp16(u32 d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(s) : "memory"); }
__device__ __forceinline__ void p_mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void p_mbar_wait(u32 a, u32 par) {
  asm volatile("{\n.reg .pred P1;\nPWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra PDONE;\nbra PWAIT;\nPDONE:\n}" :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void p_mbar_arrive(u32 a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void p_cp_arrive(u32 a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void p_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint4 p_lds(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ u64 p_desc(u32 a) { return (u64)((a & 0x3FFFFu) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
__device__ __forceinline__ void p_decode(u32 W, u32 sa, u32 sb, u32* a) {
  a[0] = hmul2(W & MSK_ALL, sa);
  a[1] = hmul2(__funnelshift_l(W, W, 10) & MSK_ALL, sb);
  a[2] = hmul2(__funnelshift_l(W, W, 13) & MSK_ALL, sa);
  a[3] = hmul2(((W & 0x001B001Bu) * 0x4108u) & MSK_ALL, sb);
}
%WGMMA%
struct PMeta { int e, j, cnt, base, tok0, tn; float sc; };
struct PCtx {
  const uint4* W; const uint4* S; const char* bsrc; char* outp; const int* row_tok;
  const ActInfo* s_info; const int* s_pref; int* queue; int* work_item; int local_start, n_act, total; u32 sbase, bars;
};
// Post-expert norm and weighted sum per token. The per-tile sums of squares are recomputed from the stored BF16 y in the
// epilogue's operation order (tile = this thread's 16 columns), and the cross-warp sum is taken as ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7)).
__device__ __forceinline__ float cy_tile_ss(const uint4 a, const uint4 b, const float* wv) {
  const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float yv[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) { yv[2 * i] = bf2f(yr[i] & 0xffffu); yv[2 * i + 1] = bf2f(yr[i] >> 16); }
  // GEMM2 epilogue partial of this tile: f0_g = y[16 tid + g] (1 + w), f1_g = y[16 tid + 8 + g] (1 + w), g = 0..7,
  // reduced by the epilogue's xor-4/8/16 shuffle tree.
  float pg[8];
#pragma unroll
  for (int g = 0; g < 8; g += 2) {
    const float f0 = __fmul_rn(yv[g], wv[g]), f1 = __fmul_rn(yv[8 + g], wv[8 + g]);
    const float h0 = __fmul_rn(yv[g + 1], wv[g + 1]), h1 = __fmul_rn(yv[9 + g], wv[9 + g]);
    pg[g] = __fadd_rn(__fmaf_rn(f0, f0, __fmul_rn(h0, h0)), __fmaf_rn(f1, f1, __fmul_rn(h1, h1)));
    pg[g + 1] = 0.f;
  }
#pragma unroll
  for (int g = 0; g < 8; g += 2) pg[g] = __fadd_rn(pg[g], pg[g + 1]);
  return __fadd_rn(__fadd_rn(pg[0], pg[2]), __fadd_rn(pg[4], pg[6]));
}
extern "C" __global__ void __launch_bounds__(256)
combine_y_kernel(const u16* __restrict__ y, const int* __restrict__ meta, const float* __restrict__ tw,
                 const u16* __restrict__ nw, u16* __restrict__ out) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  __shared__ float warp_ss[8][8];
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();
  int r[8];
  {
    const uint4 pa = pdl_load_u4((const uint4*)(pos + t * 8)), pb = pdl_load_u4((const uint4*)(pos + t * 8) + 1);
    r[0] = (int)pa.x; r[1] = (int)pa.y; r[2] = (int)pa.z; r[3] = (int)pa.w;
    r[4] = (int)pb.x; r[5] = (int)pb.y; r[6] = (int)pb.z; r[7] = (int)pb.w;
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (r[s] >= 0) {   // CTA-uniform
      const uint4* yp = (const uint4*)(y + (long long)r[s] * 4096 + tid * 16);
      float sum = cy_tile_ss(__ldg(yp), __ldg(yp + 1), wv);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d));
      if (lane == 0) warp_ss[s][warp] = sum;
    }
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (r[s] >= 0) {
      const float* w8 = warp_ss[s];
      const float ss_r = __fadd_rn(__fadd_rn(__fadd_rn(w8[0], w8[4]), __fadd_rn(w8[2], w8[6])),
                                   __fadd_rn(__fadd_rn(w8[1], w8[5]), __fadd_rn(w8[3], w8[7])));
      const float variance_eps = __fmaf_rn(ss_r, 1.f / 4096.f, 1e-8f);
      const float inv_rms = rsqrtf(variance_eps);
      const uint4* yp = (const uint4*)(y + (long long)r[s] * 4096 + tid * 16);
      const uint4 a = __ldg(yp), b = __ldg(yp + 1);
      const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float weighted_y0 = __fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]);
        const float weighted_y1 = __fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]);
        const float normalized0 = __fmul_rn(weighted_y0, inv_rms);
        const float normalized1 = __fmul_rn(weighted_y1, inv_rms);
        acc[2 * i] = __fmaf_rn(normalized0, slot_w[s], acc[2 * i]);
        acc[2 * i + 1] = __fmaf_rn(normalized1, slot_w[s], acc[2 * i + 1]);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
// Wide engine. Item = (expert, 256-token tile, 8 weight tiles of 16 rows). One CTA per SM; a producer warpgroup stages up to
// 256 B rows and the 8 tiles' L8 words per 64-wide K chunk into a WNS-stage mbarrier ring; each consumer warp owns one 16-row
// tile and each consumer warpgroup one m64nTN accumulator (TN <= 256). The epilogue runs in 128-token slices; GEMM1's 64 inter
// columns of an item are one L8 chunk shared by both warpgroups, staged CTA-wide. wk1 = GEMM1, wk2 = GEMM2.
#define WNS 4
#define WSTG 36864
__device__ __forceinline__ void w_bar() { asm volatile("bar.sync 4, 256;" ::: "memory"); }
template <int MODE>
__device__ __forceinline__ PMeta w_meta(const PCtx& c, int item) {
  constexpr int NJ = (MODE == 1 ? 512 : 256) / 8;
  PMeta m;
  const int tt = item / NJ;
  m.j = item - tt * NJ;
  int lo = 0, hi = c.n_act - 1;
  while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (c.s_pref[mid] <= tt) lo = mid; else hi = mid - 1; }
  m.cnt = c.s_info[lo].cnt; m.base = c.s_info[lo].base; m.e = c.local_start + c.s_info[lo].e;
  m.tok0 = (tt - c.s_pref[lo]) * 256;
  const int r = m.cnt - m.tok0;
  m.tn = r > 192 ? 256 : (r > 128 ? 192 : (r > 96 ? 128 : (r > 64 ? 96 : (r > 48 ? 64 : (r > 32 ? 48 : (r > 16 ? 32 : (r > 8 ? 16 : 8)))))));
  m.sc = MODE == 1 ? c.s_info[lo].sc1 : c.s_info[lo].sc2;
  return m;
}
template <int MODE>
__device__ __forceinline__ void w_producer(const PCtx& c) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int p = threadIdx.x - 256, lane = p & 31, pw = p >> 5, q = p & 7, r0 = p >> 3;
  const u32 full0 = c.bars, empty0 = c.bars + WNS * 8, wready = c.bars + WNS * 16, wempty = wready + 8;
  u32 wph = 0, stage = 0, phase = 0;
  for (;;) {
    p_mbar_wait(wempty, wph ^ 1);
    if (p == 0) *c.work_item = atomicAdd(c.queue, 1);
    p_bar(3);
    const int item = *c.work_item;
    p_bar(3);
    if (p == 0) p_mbar_arrive(wready);
    if (item >= c.total) break;
    wph ^= 1;
    const PMeta m = w_meta<MODE>(c, item);
    u32 boff[16];
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      int idx = m.tok0 + r0 + 16 * u;
      idx = idx < m.cnt ? idx : m.cnt - 1;
      const long long row = MODE == 1 ? (long long)c.row_tok[m.base + idx] : (long long)(m.base + idx);
      boff[u] = (u32)(row * 8192 + q * 16);
    }
    const char* wsrc = (const char*)(c.W + ((unsigned long long)m.e * NTILES + m.j * 8 + pw) * (64 * 32) + lane);
    const u32 bdst = (u32)(r0 * 128 + ((q ^ (r0 & 7)) << 4)), wdst = (u32)(32768 + pw * 512 + lane * 16);
    for (int kc = 0; kc < 64; ++kc) {
      p_mbar_wait(empty0 + stage * 8, phase ^ 1);
      const u32 st = c.sbase + stage * WSTG;
#pragma unroll
      for (int u = 0; u < 16; ++u) if (r0 + 16 * u < m.tn) p_cp16(st + bdst + u * 2048, c.bsrc + boff[u] + kc * 128);
#pragma unroll
      for (int u = 0; u < 2; ++u) p_cp16(st + wdst + u * 2048, wsrc + u * (4 * 64 * 32 * 16) + kc * 512);
      p_cp_arrive(full0 + stage * 8);
      if (++stage == WNS) { stage = 0; phase ^= 1; }
    }
  }
}
template <int MODE, int TN>
__device__ __forceinline__ void w_consume(const PCtx& c, const PMeta& m, u32& stage, u32& phase, char* sm) {
  constexpr int NA = TN / 2;
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, w4 = warp & 3;
  const int g = lane >> 2, t = lane & 3;
  const u32 full0 = c.bars, empty0 = c.bars + WNS * 8;
  const int lt = 4 * wg + w4, wt = m.j * 8 + lt;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  const uint4* sp = c.S + ((unsigned long long)m.e * NTILES + wt) * 256 + lane;
  uint4 sv = ldg_stream(sp), sn = sv;
  u32 af[2][4];
  const u32 rw = 32768 + lt * 512 + lane * 16;
  u32 prev = 0;
  for (int kc = 0; kc < 64; ++kc) {
    const int c8 = kc & 7;
    if (c8 == 0 && kc < 56) sn = ldg_stream(sp + (kc / 8 + 1) * 32);
    p_mbar_wait(full0 + stage * 8, phase);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const u32 stg = c.sbase + stage * WSTG;
    const uint4 W = p_lds(stg + rw);
    const u32 q = (c8 & 4) ? ((c8 & 2) ? sv.w : sv.z) : ((c8 & 2) ? sv.y : sv.x);
    const u32 sela = (c8 & 1) ? 0x4242u : 0x4040u, selb = (c8 & 1) ? 0x4343u : 0x4141u;
    const u32 xa = prmt(q, 0u, sela) * 16u + 0x76007600u, xb = prmt(q, 0u, selb) * 16u + 0x76007600u;
    const u32 w[4] = {W.x, W.y, W.z, W.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      p_decode(w[s], xa, xb, af[s & 1]);
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      p_wgmma<TN>(acc, af[s & 1], p_desc(stg + s * 32));
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (s == 0 && kc > 0 && lane == 0) p_mbar_arrive(empty0 + prev * 8);
    }
    prev = stage;
    if (++stage == WNS) { stage = 0; phase ^= 1; }
    if (c8 == 7) sv = sn;
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  if (lane == 0) p_mbar_arrive(empty0 + prev * 8);
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
  char* st0 = sm + (c.sbase - p_smem(sm)) + WNS * WSTG;
  constexpr int NE = TN < 128 ? TN : 128;
  if (MODE == 1) {
    u16* inter = (u16*)c.outp;
    const int col = l8_col(8 * lt + g);   // this lane's inter column inside the item's 64-column chunk, in L8 K order
    const u32 cu_ = (u32)(col >> 3), cb = (u32)(col & 7) * 2u;
    const int ct = tid & 255;
#pragma unroll
    for (int nb = 0; nb < TN; nb += 128) {
#pragma unroll
      for (int jj = 0; jj < NE / 8; ++jj) {
        if (8 * (jj + nb / 8) >= TN) break;   // TN 192: the second slice holds 64 tokens
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
          const int rl = 8 * jj + 2 * t + qq, ai = 4 * (jj + nb / 8);
          // Marlin GEMM1 epilogue as in pk1: BF16(BF16(acc) * BF16 global scale), SwiGLU, BF16
          const float gt = bf2f(scale_result(acc[ai + qq], m.sc)), up = bf2f(scale_result(acc[ai + 2 + qq], m.sc));
          *(u16*)(st0 + rl * 128 + ((cu_ ^ (u32)(rl & 7)) << 4) + cb) = (u16)f2bf(swiglu(gt, up));
        }
      }
      w_bar();
#pragma unroll
      for (int i = 0; i < (NE * 8 + 255) / 256; ++i) {
        const int v = ct + 256 * i, row = v >> 3, cc = v & 7;
        if (row < NE && m.tok0 + nb + row < m.cnt) {
          const uint4 d = *(const uint4*)(st0 + row * 128 + ((cc ^ (row & 7)) << 4));
          *(uint4*)(inter + (long long)(m.base + m.tok0 + nb + row) * 4096 + 64 * m.j + cc * 8) = d;
        }
      }
      w_bar();
    }
  } else {
    u16* y = (u16*)c.outp;
    char* sa = st0 + wg * 16384;
    const int c0 = 2 * w4, ptid = tid & 127;
#pragma unroll
    for (int nb = 0; nb < TN; nb += 128) {
#pragma unroll
      for (int jj = 0; jj < NE / 8; ++jj) {
        if (8 * (jj + nb / 8) >= TN) break;
#pragma unroll
        for (int qq = 0; qq < 2; ++qq) {
          const int rl = 8 * jj + 2 * t + qq, ai = 4 * (jj + nb / 8);
          const u32 yb0 = scale_result(acc[ai + qq], m.sc), yb1 = scale_result(acc[ai + 2 + qq], m.sc);
          *(u16*)(sa + rl * 128 + ((c0 ^ (rl & 7)) << 4) + g * 2) = (u16)yb0;
          *(u16*)(sa + rl * 128 + (((c0 + 1) ^ (rl & 7)) << 4) + g * 2) = (u16)yb1;
        }
      }
      p_bar(1 + wg);
#pragma unroll
      for (int i = 0; i < (NE + 15) / 16; ++i) {
        const int v = ptid + 128 * i, row = v >> 3, cc = v & 7;
        if (row < NE && m.tok0 + nb + row < m.cnt) {
          const int gcol = 16 * (m.j * 8 + 4 * wg + (cc >> 1)) + (cc & 1) * 8;
          const uint4 d = *(const uint4*)(sa + row * 128 + ((cc ^ (row & 7)) << 4));
          *(uint4*)(y + (long long)(m.base + m.tok0 + nb + row) * 4096 + gcol) = d;
        }
      }
      p_bar(1 + wg);
    }
  }
}
template <int MODE>
__device__ __forceinline__ void w_run(const uint4* W, const uint4* S, const char* bsrc, char* outp, int* meta, int local_start, int M) {
  constexpr int NJ = (MODE == 1 ? 512 : 256) / 8;
  extern __shared__ __align__(1024) char smem_w[];
  __shared__ int s_wsum[12], s_item;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const u32 sbase = (p_smem(smem_w) + 1023u) & ~1023u;
  char* tail = smem_w + (sbase - p_smem(smem_w)) + WNS * WSTG + 2 * 16384;
  ActInfo* s_info = (ActInfo*)tail;
  int* s_pref = (int*)(s_info + (LC_MAX + 1));
  const u32 bars = (p_smem(s_pref + (LC_MAX + 8)) + 7u) & ~7u;
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  const int n_act = meta[0];
  if (tid == 0) {
    for (int s = 0; s < WNS; ++s) { p_mbar_init(bars + s * 8, 128); p_mbar_init(bars + WNS * 8 + s * 8, 8); }
    p_mbar_init(bars + WNS * 16, 1);
    p_mbar_init(bars + WNS * 16 + 8, 8);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  {  // prefix of 256-token tiles over the active experts (sorted by count, as route left them)
    int cc = 0;
    if (tid < n_act) { s_info[tid] = ginfo[tid]; cc = (ginfo[tid].cnt + 255) >> 8; }
    int v = cc;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int u = __shfl_up_sync(0xffffffffu, v, d); if (lane >= d) v += u; }
    if (lane == 31) s_wsum[warp] = v;
    __syncthreads();
    int off = 0;
    for (int w = 0; w < warp; ++w) off += s_wsum[w];
    if (tid < n_act) s_pref[tid] = off + v - cc;
    if (tid == 0) { int tot = 0; for (int w = 0; w < 12; ++w) tot += s_wsum[w]; s_pref[n_act] = tot; }
    __syncthreads();
  }
  PCtx c;
  c.W = W; c.S = S; c.bsrc = bsrc; c.outp = outp; c.row_tok = meta + META_POS + M * 8;
  c.s_info = s_info; c.s_pref = s_pref; c.queue = meta + (MODE == 1 ? 1 : 2); c.work_item = &s_item;
  c.local_start = local_start; c.n_act = n_act; c.total = s_pref[n_act] * NJ; c.sbase = sbase; c.bars = bars;
  if (tid >= 256) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    w_producer<MODE>(c);
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const u32 wready = bars + WNS * 16, wempty = wready + 8;
    u32 wph = 0, stage = 0, phase = 0;
    for (;;) {
      p_mbar_wait(wready, wph);
      const int item = *c.work_item;
      if (item >= c.total) break;
      __syncwarp();
      if (lane == 0) p_mbar_arrive(wempty);
      wph ^= 1;
      const PMeta m = w_meta<MODE>(c, item);
      if (m.tn == 256) w_consume<MODE, 256>(c, m, stage, phase, smem_w);
      else if (m.tn == 192) w_consume<MODE, 192>(c, m, stage, phase, smem_w);
      else if (m.tn == 128) w_consume<MODE, 128>(c, m, stage, phase, smem_w);
      else if (m.tn == 96) w_consume<MODE, 96>(c, m, stage, phase, smem_w);
      else if (m.tn == 64) w_consume<MODE, 64>(c, m, stage, phase, smem_w);
      else if (m.tn == 48) w_consume<MODE, 48>(c, m, stage, phase, smem_w);
      else if (m.tn == 32) w_consume<MODE, 32>(c, m, stage, phase, smem_w);
      else if (m.tn == 16) w_consume<MODE, 16>(c, m, stage, phase, smem_w);
      else w_consume<MODE, 8>(c, m, stage, phase, smem_w);
    }
  }
}
extern "C" __global__ void __launch_bounds__(384, 1)
wk1(const uint4* W, const uint4* S, const char* xp, char* inter, int* meta, int local_start, int M) {
  w_run<1>(W, S, xp, inter, meta, local_start, M);
}
extern "C" __global__ void __launch_bounds__(384, 1)
wk2(const uint4* W, const uint4* S, const char* inter, char* y, int* meta, int local_start, int M) {
  w_run<2>(W, S, inter, y, meta, local_start, M);
}

// Parallel route: meta holds the experts sorted by count, then index, their BF16 global scales and the row of each routed pair.
// prb1: per-chunk histogram and ranks; prb2: one CTA sorts, scans and writes the expert table; prb3: scatters rows.
// Row order inside an expert comes from atomics, but every row is computed alone and
// combine sums each token's slots in slot order, so outputs do not depend on it.
extern "C" __global__ void __launch_bounds__(1024)
prb1(const int* __restrict__ ids, int P, int local_start, int local_count, int* __restrict__ cnt, int* __restrict__ rk,
     int chunk) {
  __shared__ int s_h[LC_MAX], s_off[LC_MAX];
  const int tid = threadIdx.x;
  if (tid < LC_MAX) s_h[tid] = 0;
  __syncthreads();
  const int i0 = blockIdx.x * chunk, i1 = min(P, i0 + chunk);
  for (int i = i0 + tid; i < i1; i += blockDim.x) {
    const int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_h[e], 1);
    rk[i] = r;
  }
  __syncthreads();
  if (tid < local_count) s_off[tid] = s_h[tid] ? atomicAdd(&cnt[tid], s_h[tid]) : 0;
  __syncthreads();
  for (int i = i0 + tid; i < i1; i += blockDim.x) {
    const int r = rk[i];
    if (r >= 0) rk[i] = r + s_off[ids[i] - local_start];
  }
}
extern "C" __global__ void __launch_bounds__(256)
prb2(const int* __restrict__ cnt, int local_start, int local_count, int* __restrict__ meta, int* __restrict__ ebase,
     const float* __restrict__ gs1, const float* __restrict__ gs2) {
  __shared__ int s_cnt[LC_MAX], s_ac[LC_MAX], s_ae[LC_MAX], s_wsum[8], s_nact;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  s_cnt[tid] = tid < local_count ? cnt[tid] : 0; s_ac[tid] = 0; s_ae[tid] = 0;
  if (tid == 0) s_nact = 0;
  __syncthreads();
  const int mc = s_cnt[tid];
  if (mc > 0) {
    int a = 0;
    for (int f = 0; f < local_count; ++f) { const int cf = s_cnt[f]; a += (cf > mc) || (cf == mc && f < tid); }
    s_ac[a] = mc; s_ae[a] = tid;
    atomicAdd(&s_nact, 1);
  }
  __syncthreads();
  const int c = s_ac[tid];
  int vr = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int tr = __shfl_up_sync(0xffffffffu, vr, d);
    if (lane >= d) vr += tr;
  }
  if (lane == 31) s_wsum[wid] = vr;
  __syncthreads();
  int xr = vr - c;
  for (int w = 0; w < wid; ++w) xr += s_wsum[w];
  const int n = s_nact;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < n) {
    ActInfo ai;
    ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = 0;
    ai.sc1 = (gs1[local_start + ai.e]) * 0x1p-111f; ai.sc2 = (gs2[local_start + ai.e]) * 0x1p-111f;
    ai.pad0 = 0; ai.pad1 = 0;
    info[tid] = ai;
    ebase[ai.e] = xr;
    if (n == LC_MAX && tid == LC_MAX - 1) {
      ActInfo sent;
      sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = 0; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
      info[LC_MAX] = sent;
    }
  } else if (tid == n) {
    ActInfo ai;
    ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = 0; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
    info[n] = ai;
  }
  if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
}
extern "C" __global__ void __launch_bounds__(256)
prb3(const int* __restrict__ ids, const int* __restrict__ rk, const int* __restrict__ ebase, int P, int local_start,
     int* __restrict__ meta) {
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
    const int r = rk[i];
    int p = -1;
    if (r >= 0) { p = ebase[ids[i] - local_start] + r; row_tok[p] = i >> 3; }
    pos[i] = p;
  }
}
'''
)


WIDE_SMEM = 1024 + 4 * 36864 + 2 * 16384 + 257 * 32 + 264 * 4 + 4 * 16 + 64
_WIDE_MODULES = {}


def _wgmma_asm():
    """The m64nTN WGMMA wrappers: the inline-assembly operand list depends on TN."""
    out, ns = [], (8, 16, 32, 48, 64, 96, 128, 192, 256)
    for n in ns:
        r = n // 2
        outs, cons = ",".join("%%%d" % i for i in range(r)), ", ".join('"+f"(d[%d])' % i for i in range(r))
        out.append('__device__ __forceinline__ void p_wgmma%d(float* d, const u32* a, u64 desc) {\n'
                   '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
                   '    "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%%%d,%%%d,%%%d,%%%d}, %%%d, p, 1, 1, 0;\\n}\\n"\n'
                   '    : %s : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));\n}' % (n, n, outs, r, r + 1, r + 2, r + 3, r + 4, cons))
    out.append("template <int TN> __device__ __forceinline__ void p_wgmma(float* d, const u32* a, u64 desc) {\n" + "".join(
        "  %sif constexpr (TN == %d) p_wgmma%d(d, a, desc);\n" % ("else " if i else "", n, n) for i, n in enumerate(ns)) + "}")
    return "\n".join(out)


def _wide_module(index):
    mod = _WIDE_MODULES.get(index)
    if mod is None:
        cubin = _wgmma._nvrtc_cubin(_WIDE_CUDA_SRC.replace("%WGMMA%", _wgmma_asm()))
        with torch.cuda.device(index):
            handle = _wgmma._chk(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
            funcs = {}
            for name in ("xperm4_kernel", "prb1", "prb2", "prb3", "wk1", "wk2", "combine_y_kernel"):
                fn = _wgmma._chk(cu.cuModuleGetFunction(handle, name.encode()), "cuModuleGetFunction")
                if name in ("wk1", "wk2"):
                    err, = cu.cuFuncSetAttribute(fn, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, WIDE_SMEM)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f"muse_spark_moe: cuFuncSetAttribute failed: {err}")
                funcs[name] = fn
        mod = _WIDE_MODULES[index] = dict(module=handle, funcs=funcs)
    return mod


def _wide_forward(x, ids, tw, st, lc, ls=0):
    """ls: first global id of the local experts. prb1 and prb3 subtract it from the ids; prb2, wk1 and wk2 index the
    rank-local global scales and weights, so they take 0."""
    dev = x.device
    index = dev.index if dev.index is not None else torch.cuda.current_device()
    funcs = _wide_module(index)["funcs"]
    m = x.shape[0]
    p = m * 8
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * p, dtype=torch.int32, device=dev)
    inter = torch.empty((p, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
    xp = torch.empty_like(x)
    cnt = torch.zeros(256, dtype=torch.int32, device=dev)
    rk = torch.empty(p, dtype=torch.int32, device=dev)
    ebase = torch.empty(256, dtype=torch.int32, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    sms = st["sms"]
    with torch.cuda.device(dev):
        _launch(funcs["xperm4_kernel"], (m * 512 + 255) // 256, 256, 0, stream, (x.data_ptr(), xp.data_ptr(), i32(m * 512)))
        _launch(funcs["prb1"], (p + 4095) // 4096, 1024, 0, stream,
                (ids.data_ptr(), i32(p), i32(ls), i32(lc), cnt.data_ptr(), rk.data_ptr(), i32(4096)))
        _launch(funcs["prb2"], 1, 256, 0, stream,
                (cnt.data_ptr(), i32(0), i32(lc), meta.data_ptr(), ebase.data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr()))
        _launch(funcs["prb3"], 256, 256, 0, stream,
                (ids.data_ptr(), rk.data_ptr(), ebase.data_ptr(), i32(p), i32(ls), meta.data_ptr()))
        _launch(funcs["wk1"], sms, 384, WIDE_SMEM, stream,
                (st["w13_w"].data_ptr(), st["w13_s"].data_ptr(), xp.data_ptr(), inter.data_ptr(), meta.data_ptr(), i32(0), i32(m)))
        _launch(funcs["wk2"], sms, 384, WIDE_SMEM, stream,
                (st["w2_w"].data_ptr(), st["w2_s"].data_ptr(), inter.data_ptr(), y.data_ptr(), meta.data_ptr(), i32(0), i32(m)))
        _launch(funcs["combine_y_kernel"], m, 256, 0, stream,
                (y.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr()), pdl=st["pdl"])
    return out
