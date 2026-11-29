# Changes (T054): separate JIT kernels, rename the all-phase adapter, configure bounded scratch.
# Changes (T049 review): attach/capture contracts and atomic stock fallback before repack.
# Changes (T050): trim freed native allocations before the next weight repack.
# Changes (T049): stock Marlin precision steps, bounded repack and fixed scratch.
# Changes (T047): descriptive Python names and kernel design notes; native tokens unchanged.
# Changes (T045): v0.5.23 integration; metadata eligibility without environment switches.
# Copyright 2026 atabak-eghbal. Licensed under the Apache License 2.0.
# Changes: retain the serving fused pipeline; remove unused board launchers and disabled experiments.
# Serving changes: normalized-input gather; top-k route adapter from build_moe_pf.py; effective-weight Triton combine;
# one lossless NVFP4 expert layout, source-hashed JIT cache, process-shared persistent scratch, and SGLang weight hook.
# Original public kernel source (serving modifications are listed above):
# https://github.com/keell0renz/muse-open-kernel-challenge (kernels/muse_prefill_layer.py, commit 8e30e1b),
# licensed under the Apache License 2.0 (upstream attribution lines kept below; NOTICE in kernels/public/licenses/).
# pf_n72: stack_s5_snap1.py + ZhimaoL/sglang okc/x-n72-naw b0a2c3433b okc_patch/_cuda_src_fmha.py N72 (PV and the softmax row sum as one m64n72k32 on an N-group-major V^T stage layout; gather_kp writes that layout; Apache-2.0), the commit's 23 code hunks applied verbatim.
# + ZhimaoL/sglang okc/cand12pre okc_patch/_cuda_src_fmha.py (prefill attention fmha7, Apache-2.0) on vjeux/okc-2026 muse_prefill_layer.py as published by alygg77/okc-muse-spark-kernels (Apache-2.0).
# + okc prefill patches (harness/make_pf.py): fmt=512, bnd1=128,false, ltpin, ltsweep
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.

"""Grouped NVFP4 experts for decode, verification and chunked prefill.

Weights are repacked losslessly once. Each call gathers the routed tokens,
runs a persistent gate/up/SwiGLU/down pipeline, then applies the effective
post-expert norm and routing weights. Block scales follow stock Marlin's byte conversion and BF16 arithmetic. All layers share scratch; each call creates fresh counters.
Selected on Hopper for a contiguous block of 32 local NVFP4 experts,
width 4096 and eight routes per token. Unsupported layouts retain
Marlin through attach().
"""

import math
import logging

import torch

from sglang.kernels.ops.moe.muse_spark_hopper import _build, _combine_kernel
from sglang.srt.environ import envs

from sglang.srt.layers.quantization.marlin_utils_fp4 import nvfp4_marlin_process_global_scale

logger = logging.getLogger(__name__)

D_EXPERT = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
KS, WBLK = 64, 4608
_CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
             1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}
MOE_FINE_ORDER_SHIFT = 8
MIN_TILE_ROWS = 32
MOE_TILE_SLACK = 64
MAX_PADDED_ROWS_PER_EXPERT = 256
FINE_MIN_T = 512
MOE_SMEM_SM90 = 227 * 1024


# Packing helpers and plan/launch logic copied from the public source.
def _fast_scales_ok(weights):
    # The fast block-scale decode is exact only for positive normal E4M3
    # scales (bytes 0x08..0x7E: no zero, subnormal, negative or NaN
    # encodings); otherwise the extension is built with the exact decode.
    return all(bool(((weights[k].view(torch.uint8) >= 0x08) & (weights[k].view(torch.uint8) <= 0x7E)).all())
               for k in ("w13_sf", "w2_sf"))

def _codes(packed):
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    lo = packed & 15
    hi = packed >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)

def _repack(w, sf, gated):
    """w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, KS, WBLK]."""
    E, N, _ = w.shape
    n_tiles = N // 128
    dev = w.device
    if gated:
        nt = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, n_tiles, KS, WBLK), dtype=torch.uint8, device=dev)
    sf_u8 = sf.view(torch.uint8)
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)  # (half, hk, b) order below
    pos = torch.tensor([_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):
        for tile in range(n_tiles):
            tile_perm = perm[tile * 128:(tile + 1) * 128]
            c = _codes(w[e][tile_perm]).to(torch.int32)  # [N, 4096]
            # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b]
            c = c.view(1, 2, 4, 2, 8, KS, 4, 2, 4, 2)
            # -> [nt, ks, wg, w, g, t, j, half, hk, b]
            c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(1, KS, 2, 4, 8, 4, 4, 8)
            # Nibble index for (half, hk, b): i = 3 - (half + 2*hk) + 4*b; flattened order (half, hk, b):
            # (0,0,0)->3 (0,0,1)->7 (0,1,0)->1 (0,1,1)->5 (1,0,0)->2 (1,0,1)->6 (1,1,0)->0 (1,1,1)->4
            # Bit layout read by convert8 (rotate + mask per register): code bit b of the code in nibble slot i goes to
            # bit _CODE_POS[i][b] (b: m0, m1, m2, sign).
            cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
            words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
            wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
            out[e, tile:tile + 1, :, :4096] = wbytes.reshape(1, KS, 4096)
            s = sf_u8[e][tile_perm].view(1, 2, 4, 2, 8, KS, 4)  # rows [nt, wg, w, half, g]; cols [ks, j]
            s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(1, KS, 512)  # [nt, ks, wg, w, g, j, half]
            out[e, tile:tile + 1, :, 4096:] = s
    return out

def _max_tiles(T):
    """Upper bound on the plan's tile count for T tokens (min-size tiles + slack)."""
    return T * TOP_K // MIN_TILE_ROWS + MOE_TILE_SLACK

def _moe_forward(st, p, lid, pos, cnt, T):
    """Gather routed rows, run the fused expert pipeline, and return BF16 route outputs."""
    dev = p.device
    mod = st["mod"]
    maxrows = T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
    maxtiles = _max_tiles(T)
    offsets = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    rows = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    # Large token sets benefit from finer remainder tiles. Plan and launch must agree.
    fine = 1 if (FINE_MIN_T and T >= FINE_MIN_T) else 0
    order = 1 | (fine << MOE_FINE_ORDER_SHIFT)
    xt = _workspace(dev, T)["xt"][:maxrows]
    rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    mod.moe_gather_plan(p, st["g_pre_expert_norm"], lid, pos, cnt, xt, rrow,
                        offsets, tiles, ntiles, rows, order, st["no_zero"], st["no_zero"])
    inter = _workspace(dev, T)["inter"][:maxrows]
    y = _workspace(dev, T)["y"][:maxrows]
    # Fresh work counter and per-tile completion counters on every call/replay.
    zb = torch.zeros((1 + maxtiles,), dtype=torch.int32, device=dev)
    mod.moe_fused(st["w13r"], st["w2r"], xt, inter, y, tiles, ntiles, st["w13_gs"], st["w2_gs"],
                  st["nsm"], st["smem"], zb[0:1], zb[1:1 + maxtiles], st["moe_dbg"],
                  st["moe_flags"] | (fine << MOE_FINE_ORDER_SHIFT), st["no_zero"], st["no_zero"],
                  rrow, lid, st["no_zero_f"], st["g_post_expert_norm"], st["no_zero_b"])
    return dict(y=y, rrow=rrow, xt=xt, inter=inter, tiles=tiles, ntiles=ntiles, offsets=offsets)


# ---- serving runtime (atabak-eghbal) ----
_WORKSPACES = {}
DEFAULT_MAX_TOKENS = 16384


def _workspace(dev, T):
    """One fixed-capacity scratch per device, reserved before graph capture.

    Sequential layers reuse it; fresh counters and gathers overwrite all live
    input-derived data on every call. Larger forwards are processed in chunks
    by forward(), so captured pointers never move and generations cannot grow.
    """
    key = str(dev)
    if key not in _WORKSPACES:
        maxrows = T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
        workspace = {"T": T}
        for name in ("xt", "inter", "y"):
            workspace[name] = torch.empty((maxrows, D_EXPERT), dtype=torch.bfloat16, device=dev)
        _WORKSPACES[key] = workspace
    workspace = _WORKSPACES[key]
    if T > workspace["T"]:
        raise ValueError("expert call exceeds reserved scratch; use forward chunking")
    return workspace

def _server_max_tokens():
    from sglang.srt.runtime_context import get_exec, get_spec, max_prefill_buffer_tokens

    # Resolve configuration at weight loading; forward only uses the reservation.
    budget_mib = envs.SGLANG_MUSE_SPARK_HOPPER_MOE_SCRATCH_MIB.get()
    if not 0 < budget_mib <= 960:
        raise ValueError("Hopper MoE scratch must be positive and at most 960 MiB")
    capacity = (budget_mib * 1024 * 1024 // (3 * D_EXPERT * 2)
                - LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT) // TOP_K
    if capacity < 1:
        raise ValueError("Hopper MoE scratch cannot hold padded expert rows")
    prefill = max_prefill_buffer_tokens()
    decode_bs = get_exec().graph.cuda_graph_config.decode.max_bs or 0
    verify_width = get_spec().speculative_num_draft_tokens or 1
    requested = max(int(prefill or DEFAULT_MAX_TOKENS), int(decode_bs) * int(verify_width), 1)
    return min(requested, capacity)

def _contiguous_local_start(layer):
    """Inspect weight-loading metadata only; return None for every noncontiguous/reordered expert map."""
    if int(layer.num_local_experts) != LOCAL_EXPERTS:
        return None
    total = int(layer.global_num_experts)
    mapping = layer._expert_map
    if mapping is None:
        return 0 if total == LOCAL_EXPERTS else None
    if mapping.ndim != 1 or mapping.numel() != total:
        return None
    # Maps are small, immutable config data; this load-time host copy is never in a graph/forward.
    values = mapping.detach().cpu().tolist()
    local = [i for i, e in enumerate(values) if e >= 0]
    if len(local) != LOCAL_EXPERTS:
        return None
    lo = local[0]
    expected = [-1] * total
    expected[lo:lo + LOCAL_EXPERTS] = range(LOCAL_EXPERTS)
    return lo if values == expected else None

def supported(w13, w2, s13, s2, num_local):
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability(w13.device) == (9, 0)):
        return False
    return (num_local == LOCAL_EXPERTS and w13.dtype == w2.dtype == torch.uint8
            and tuple(w13.shape) == (LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT // 2)
            and tuple(w2.shape) == (LOCAL_EXPERTS, D_EXPERT, D_EXPERT // 2)
            and tuple(s13.shape) == (LOCAL_EXPERTS, 2 * D_EXPERT, D_EXPERT // 16)
            and tuple(s2.shape) == (LOCAL_EXPERTS, D_EXPERT, D_EXPERT // 16)
            and s13.dtype in (torch.uint8, torch.float8_e4m3fn)
            and s2.dtype in (torch.uint8, torch.float8_e4m3fn))

class HopperExperts:
    """This rank's single NVFP4 layout, packed once at load; all layers share the scratch above."""

    def __init__(self, w13, s13, g13, w2, s2, g2, lo):
        dev = w13.device
        self.lo = int(lo)
        scales = {"w13_sf": s13, "w2_sf": s2}
        with torch.cuda.device(dev):
            mod = _build(_fast_scales_ok(scales))
            props = torch.cuda.get_device_properties(dev)
            smem = MOE_SMEM_SM90
            mod.moe_init(smem)
            st = {"mod": mod, "smem": smem, "nsm": props.multi_processor_count, "moe_flags": 0}
            st["w13r"] = _repack(w13, s13, True)
            st["w2r"] = _repack(w2, s2, False)
            st["w13_gs"] = nvfp4_marlin_process_global_scale(g13.to(torch.bfloat16)).float().contiguous()
            st["w2_gs"] = nvfp4_marlin_process_global_scale(g2.to(torch.bfloat16)).float().contiguous()
            st["g_pre_expert_norm"] = torch.zeros(D_EXPERT, dtype=torch.bfloat16, device=dev)  # NONORM
            st["no_zero"] = torch.empty(0, dtype=torch.int32, device=dev)
            st["no_zero_f"] = torch.empty(0, dtype=torch.float32, device=dev)
            st["no_zero_b"] = torch.empty(0, dtype=torch.bfloat16, device=dev)
            st["moe_dbg"] = torch.empty(0, dtype=torch.int64, device=dev)
            _workspace(dev, _server_max_tokens())
        self.state = st

    def forward(self, x_normed, topk_ids, topk_weights, norm_w_eff, eps, weight_first):
        """Bound scratch by the configured ceiling, including on larger eager forwards."""
        capacity = _WORKSPACES[str(x_normed.device)]["T"]
        T = x_normed.shape[0]
        if torch.cuda.is_current_stream_capturing():
            _validate_capture_inputs(x_normed, topk_ids, topk_weights, norm_w_eff)
        if T <= capacity:
            return self._forward_chunk(x_normed, topk_ids, topk_weights, norm_w_eff, eps, weight_first)
        out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=x_normed.device)
        for start in range(0, T, capacity):
            end = min(start + capacity, T)
            out[start:end].copy_(self._forward_chunk(
                x_normed[start:end], topk_ids[start:end], topk_weights[start:end],
                norm_w_eff, eps, weight_first))
        return out

    def _forward_chunk(self, x_normed, topk_ids, topk_weights, norm_w_eff, eps, weight_first):
        """BF16 [T,4096], global int32 [T,8] ids, FP32 [T,8] weights -> BF16 [T,4096]."""
        T = x_normed.shape[0]
        x = x_normed.contiguous()
        dev = x.device
        out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        if T == 0:
            return out
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
        pos = torch.empty_like(lid)
        cnt = torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
        # Per-call shallow state: post-norm weight belongs to this layer, never to shared scratch.
        st = dict(self.state, g_post_expert_norm=norm_w_eff.contiguous())
        st["mod"].pfm_route(ids, self.lo, lid, pos, cnt)
        ex = _moe_forward(st, x, lid, pos, cnt, T)
        _combine_kernel[(T,)](ex["y"], ex["rrow"], lid, tw, st["g_post_expert_norm"], out,
                               H=D_EXPERT, eps=eps, WEIGHT_FIRST=weight_first, num_warps=8, num_stages=2)
        return out

_MARLIN_FALLBACK_LOGGED = False


def _keep_marlin(reason):
    global _MARLIN_FALLBACK_LOGGED
    if not _MARLIN_FALLBACK_LOGGED:
        logger.warning("Hopper experts unavailable (%s); keeping stock Marlin", reason)
        _MARLIN_FALLBACK_LOGGED = True
    return False


def _attach_contract(layer):
    """Prove fixed model dimensions before discarding the native layout.

    Muse's projection/norm preserves BF16 [T,H], and its fixed top-k router
    emits [T,K] ids/weights. Only T varies; forward chunks every T, including 0.
    The same contracts are checked on real tensors while capturing each graph.
    """
    if (not layer.use_marlin or layer.params_dtype != torch.bfloat16
            or layer.hidden_size != D_EXPERT or layer.intermediate_size_per_partition != D_EXPERT
            or layer.top_k != TOP_K or not 0 < layer.global_num_experts < (1 << 31)
            or layer.post_expert_norm is None):
        return False
    tensors = [getattr(layer, name) for name in _NATIVE]
    device = tensors[0].device
    if any(t.device != device or not t.is_contiguous() for t in tensors):
        return False
    g13, g2 = layer.gate_up_proj_weight_scale_2, layer.down_proj_weight_scale_2
    if (tuple(g13.shape) not in ((LOCAL_EXPERTS,), (LOCAL_EXPERTS, 2))
            or tuple(g2.shape) != (LOCAL_EXPERTS,) or g13.device != device or g2.device != device):
        return False
    layer.set_post_expert_norm(layer.post_expert_norm)
    norm = layer._post_expert_norm_weight
    return (norm is not None and tuple(norm.shape) == (D_EXPERT,)
            and norm.dtype == torch.bfloat16 and norm.device == device
            and math.isfinite(layer._post_expert_norm_eps) and layer._post_expert_norm_eps >= 0)


def _validate_capture_inputs(x, ids, weights, norm):
    """Reject unsupported graph signatures during capture, never on eager traffic."""
    if (x.ndim != 2 or x.shape[1] != D_EXPERT or x.dtype != torch.bfloat16
            or tuple(ids.shape) != (x.shape[0], TOP_K) or tuple(weights.shape) != (x.shape[0], TOP_K)
            or ids.device != x.device or weights.device != x.device or norm.device != x.device
            or tuple(norm.shape) != (D_EXPERT,) or norm.dtype != torch.bfloat16
            or ids.dtype not in (torch.int32, torch.int64)
            or weights.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("unsupported Hopper expert graph signature; use stock Marlin configuration")


_NATIVE = ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale")

def attach(layer):
    """Attach before Marlin repacking; unsupported configurations retain stock Marlin and native tensors."""
    if layer._hopper_experts is not None:
        return True
    try:
        if not _attach_contract(layer):
            return _keep_marlin("fixed shape/norm contract")
        lo = _contiguous_local_start(layer)
        if lo is None:
            return _keep_marlin("noncontiguous expert map")
        w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
        s13, s2 = layer.gate_up_proj_weight_scale.data, layer.down_proj_weight_scale.data
        if not supported(w13, w2, s13, s2, int(layer.num_local_experts)):
            return _keep_marlin("unsupported expert weights/device")
        g13, g2 = layer.gate_up_proj_weight_scale_2.data, layer.down_proj_weight_scale_2.data
        if g13.dim() == 2 and g13.shape[1] >= 2:
            g13 = g13[:, 0]  # Marlin's gate-column collapse of the shared W13 global scale
        # Release the PREVIOUS layer's now-dead native allocations before repacking.
        # Otherwise a 288 MiB packed W2 can split a cached 512 MiB native W13,
        # pinning the unused 224 MiB for the lifetime of the model. The current
        # layer's native storage is still held by post-load staging here.
        with torch.cuda.device(w13.device):
            torch.cuda.empty_cache()
        ex = HopperExperts(w13, s13.view(torch.float8_e4m3fn), g13.reshape(-1),
                            w2, s2.view(torch.float8_e4m3fn), g2.reshape(-1), lo)
    except Exception as exc:
        return _keep_marlin(f"{type(exc).__name__}: {exc}")
    # Release the native expert payload only after compilation, repacking and workspace allocation succeed.
    object.__setattr__(layer, "_hopper_experts", ex)
    for name, key in (("gate_up_proj", "w13r"), ("down_proj", "w2r")):
        param = getattr(layer, name)
        param.data = ex.state[key]
        ex.state[key] = param
    for name in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
        param = getattr(layer, name)
        param.data = torch.empty(0, dtype=param.dtype, device=param.device)
    return True
