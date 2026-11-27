# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 alygg77; portions Copyright vjeux
# Adapted from https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a, kernels/muse_decode_layer.py): the
# kernel's host interface and the lossless WGS repack. Modified for SGLang: Marlin weight intake and freeing, EP
# offsets, the hand-off of long chunks to the prefill kernel, the all-reduce staging and the Marlin fallback.
# The upstream NOTICE file's attribution notices are quoted in kernels/jit/csrc/muse_spark/sm90_moe.cu.
"""Muse Spark routed experts on Hopper with one persistent NVFP4 W4A16 kernel (kernels/jit/csrc/muse_spark/sm90_moe.cu).

Replaces the Marlin path of ``MuseSpark1xFp4Experts`` on SM90: the kernel runs the routing prologue, GEMM1 +
SwiGLU, GEMM2, the post-expert norm and the weighted sum in one launch. The expert weights are repacked
losslessly (same FP4 codes and FP8 block scales, reordered) into the kernel's layout after loading, and replace
Marlin's copy, so the experts take the same memory as the Marlin path.

The kernel and the repack are derived from alygg77/okc-muse-spark-kernels (Apache License 2.0).
Disable with SGLANG_ENABLE_MUSE_SPARK_SM90_MOE=0.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

from sglang.kernels.ops.moe import muse_spark_sm90_moe as moe_op
from sglang.srt.environ import envs
from sglang.srt.layers.muse_spark import muse_spark_sm90_moe_prefill
from sglang.srt.layers.muse_spark.muse_spark_sm90_jit import (
    build_kernels,
    toolchain_missing,
)
from sglang.srt.utils.common import is_cuda

logger = logging.getLogger(__name__)

_HIDDEN = 4096  # expert input/output width (the pooled width)
_INTER = 4096  # expert intermediate size
_LOCAL_EXPERTS = 32
_TOP_K = 8
_MMAX = 384  # tokens per launch (the kernel's MMAX)
_MIN_M = 8  # shorter batches are padded to this many rows
_SCRATCH = ((4104, torch.int32), (17832320, torch.float32), (46661632, torch.bfloat16))
_POST_NORM_EPS = 1e-8
# Chunks from this many tokens run muse_spark_sm90_moe_prefill (None: off; set at the first try_prepare)
_prefill_min = None


_build_failed = False


def enabled() -> bool:
    """NVIDIA SM90 only (a ROCm device that reports capability (9, 0) stays on Marlin), unless disabled with
    SGLANG_ENABLE_MUSE_SPARK_SM90_MOE=0 or the kernel failed to build. The kernel ends with a grid barrier over one CTA
    per SM, so it needs every SM: PD-multiplexing's green-context SM partitions and an MPS thread limit keep Marlin."""
    from sglang.srt.runtime_context import get_disagg

    if (
        _build_failed
        or not envs.SGLANG_ENABLE_MUSE_SPARK_SM90_MOE.get()
        or not is_cuda()
        or get_disagg().enable_pdmux
        or float(os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "100")) < 100
    ):
        return False
    return torch.cuda.get_device_capability() == (9, 0)


def _build() -> bool:
    """Both kernel builds, before any weight is repacked. Without the JIT toolchain warn once; every layer then
    keeps Marlin. A compile error raises."""
    global _build_failed
    missing = toolchain_missing()
    if missing:
        _build_failed = True
        logger.warning(
            "Muse Spark SM90 MoE: cannot build the kernel (%s), keeping Marlin", missing
        )
        return False
    build_kernels()
    moe_op.load(False)
    moe_op.load(True)
    return True


@functools.lru_cache(maxsize=None)
def _shared(device: torch.device):
    """Per-device state shared by every layer: the scratch (the kernel leaves it zeroed between launches) and the SM
    count."""
    scratch = [torch.zeros(n, dtype=dt, device=device) for n, dt in _SCRATCH]
    nsm = torch.cuda.get_device_properties(device).multi_processor_count
    return scratch, nsm


# ---------------------------------------------------------------------------------------------------------------
# Lossless repack of one expert's NVFP4 codes and FP8 block scales into the kernel's WGS layout.


def _stored_pos():
    pos = {}
    for r in range(4):
        for up in range(2):
            outb = {
                0: 6 + 16 * up,
                1: 7 + 16 * up,
                2: 8 + 16 * up,
                3: 15 + 16 * up,
            }  # code bit -> output bit
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[
                    r
                ]  # the kernel's in-register FP4 decode
                pos[(r, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _kperm_src():
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + j) + 4 * lg + i


def _kperm_codes(codes):
    rows, k = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(rows, k // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(rows, k // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rows_a):
    r = rows_a.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    p = torch.arange(gate.numel(), device=rows_a.device)
    cm = (p >> 8) * 256 + _kperm_src().to(rows_a.device)[p & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def _pack_codes_nat(codes, rows):
    c = codes.index_select(0, rows)
    nrows = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(nrows, -1)
    n = nib.view(nrows // 16, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(
        torch.int64
    )  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wgs_copy(codes, sf, rows):
    """[256-row unit][stage (16)][warpgroup (4)][8 KB codes + 1 KB scales]."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    nrows = rows.numel()
    nb, nub = nrows // 16, nrows // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _wgs_bytes(nrows: int) -> int:
    """Bytes of one expert's WGS copy: [256-row unit][16 stages][4 warpgroups][8 KB codes + 1 KB scales]."""
    return nrows // 256 * 16 * 4 * (8192 + 1024)


def _scales_exact(*scales) -> bool:
    """The kernel decodes FP8 scales with a byte permute that is exact for positive normal E4M3 bytes only."""
    for sf in scales:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------


class MuseSpark1xSm90ExpertWeights:
    """One layer's local experts in the kernel's layout."""

    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs):
        dev = w13.device
        rb = torch.arange(_INTER // 8, device=dev)
        g = torch.arange(8, device=dev)
        rows_a = torch.stack(
            (8 * rb[:, None] + g[None, :], _INTER + 8 * rb[:, None] + g[None, :]), 1
        ).reshape(-1)
        rows_a = _kperm_rows(rows_a)
        rows_b = torch.arange(_HIDDEN, device=dev)
        n = w13.shape[0]
        # The repack's temporaries are large. Allocate the kept copies first,
        # from an empty cache, so they never share an allocator segment with a temporary: otherwise the freed
        # temporaries and native weights stay reserved.
        torch.cuda.empty_cache()
        self.w13 = torch.empty(
            n * _wgs_bytes(rows_a.numel()), dtype=torch.uint8, device=dev
        )
        self.w2 = torch.empty(
            n * _wgs_bytes(rows_b.numel()), dtype=torch.uint8, device=dev
        )
        for dst, src, sf, rows in (
            (self.w13, w13, w13_sf, rows_a),
            (self.w2, w2, w2_sf, rows_b),
        ):
            for e, part in enumerate(dst.view(n, -1)):
                part.copy_(_wgs_copy(src[e].view(torch.uint8), sf[e], rows))
        self.gs13 = w13_gs.float().contiguous()
        self.gs2 = w2_gs.float().contiguous()
        self.post_w = None  # (effective weight, kernel table), see forward()
        self.lmap = None  # int32 [experts]: expert id -> local slot, -1 elsewhere
        self.cnt = None  # muse_spark_place: rows per expert id

    def forward(self, x, topk_ids, topk_weights, post_norm_weight, stage_ar=False):
        """x: [T, 4096] BF16, already pre-expert normed. Returns the post-expert-normed, weighted sum over this
        rank's experts, [T, 4096] BF16 (before the all-reduce), as fused_post_expert_norm_weighted_sum does.
        stage_ar: the caller all-reduces the result next; write it into the TP all-reduce's own buffer when that
        all-reduce takes the multicast path, which then skips its two staging copies."""
        if _prefill_min is not None and x.shape[0] >= _prefill_min:
            # long chunks: the persistent prefill kernel on the same WGS copy (on by default; SGLANG_ENABLE_MUSE_SPARK_SM90_MOE_PREFILL=0 turns it off)
            return muse_spark_sm90_moe_prefill.forward(
                self, x, topk_ids, topk_weights, post_norm_weight
            )
        return self._forward_tokens(x, topk_ids, topk_weights, post_norm_weight, stage_ar)

    def _forward_tokens(self, x, topk_ids, topk_weights, post_norm_weight, stage_ar=False):
        """Up to _MMAX tokens per launch. Every launch reads the weights of every local expert its tokens route
        to, so this suits decode and short chunks."""
        scratch, nsm = _shared(x.device)
        t = x.shape[0]
        # The kernel takes global expert ids and maps them with lmap (ids of other ranks' experts are skipped):
        # SGLang's routing already gives int32 ids and FP32 weights.
        lids = topk_ids.to(torch.int32).contiguous()
        wts = topk_weights.to(torch.float32).contiguous()
        x = x.contiguous()
        # Every launch gets at least _MIN_M rows (padding rows route nowhere: id -1).
        rem = t % _MMAX
        pad = _MIN_M - rem if 0 < rem < _MIN_M else 0
        if pad:
            x = torch.cat([x, x.new_zeros(pad, x.shape[1])])
            lids = torch.cat([lids, lids.new_full((pad, lids.shape[1]), -1)])
            wts = torch.cat([wts, wts.new_zeros(pad, wts.shape[1])])
        out = _staged_out(x) if stage_ar and not pad else None
        if out is None:
            out = torch.empty_like(x)
        w = [self.gs13, self.gs2, post_norm_weight, self.w13, self.w2]
        for m0 in range(0, x.shape[0], _MMAX):
            m1 = min(x.shape[0], m0 + _MMAX)
            # (a launch with no local pair writes zeros and returns at once)
            moe_op.run(
                16 < m1 - m0 <= 32,
                w,
                scratch,
                x[m0:m1],
                lids[m0:m1],
                wts[m0:m1],
                out[m0:m1],
                self.lmap,
                _LOCAL_EXPERTS,
                nsm,
            )
        return out[:t]


@functools.lru_cache(maxsize=1)
def stage_ar_enabled() -> bool:
    """NVIDIA SM90 only, the one configuration where staging into the custom all-reduce's multicast buffer has been
    verified; other GPUs keep the staging copies. Off when GroupCoordinator.all_reduce may prefer another backend to the
    custom all-reduce that owns the staging buffer (torch.compile, mscclpp, NCCL symmetric memory, FlashInfer).
    --enable-torch-symm-mem and --enable-nccl-nvls stay on: their backends only get what the custom all-reduce
    declines (the coordinator tries it first), and pull_input_buffer stages only sizes it takes."""
    if not is_cuda() or torch.cuda.get_device_capability() != (9, 0):
        return False
    from sglang.srt.runtime_context import get_exec

    comm = get_exec().comm
    other = (
        get_exec().graph.enable_torch_compile
        or comm.enable_mscclpp
        or comm.enable_symm_mem
        or comm.flashinfer_allreduce_fusion_backend is not None
    )
    return envs.SGLANG_ENABLE_MUSE_SPARK_STAGED_ALL_REDUCE.get() and not other


def _staged_out(x):
    """The TP all-reduce's buffer for a [T, H] BF16 result, when that all-reduce takes the multicast path."""
    if not stage_ar_enabled():
        return None
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.runtime_context import get_parallel

    comm = get_parallel().tp_group.ca_comm
    if not isinstance(comm, CustomAllReduceV2):
        return None
    return comm.pull_input_buffer(tuple(x.shape), x.dtype)


_NATIVE = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)
_counts = {"sm90": 0, "marlin": 0}


def refuse_reload(name, *args, **kwargs):
    """A reload of repacked experts. load_weights calls this for the loaded names, which try_prepare dropped (as
    the Marlin path drops them); it is also the weight_loader of the registered repacked parameters."""
    where = f" ({name})" if isinstance(name, str) else ""
    raise RuntimeError(
        f"Muse SM90 MoE{where}: expert weights are repacked after loading "
        "and cannot be reloaded (restart the server, or set SGLANG_ENABLE_MUSE_SPARK_SM90_MOE=0 to keep Marlin)"
    )


@torch.no_grad()
def try_prepare(layer) -> bool:
    """Called instead of the Marlin repack. Returns True when the layer now runs on the kernel (the loaded expert
    tensors are freed; the repacked ones are registered as w13/w2_weight_sm90 and w13/w2_weight_scale_2_sm90),
    False to keep Marlin."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if not enabled():
        return False
    # The kernels apply the weight-first post-expert norm with gain 1 + w and eps 1e-8; checked before the loaded
    # experts are freed, so another norm keeps Marlin.
    norm = getattr(layer, "post_expert_norm", None)
    ok = (
        isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        and norm.weight is not None
        and norm.zero_centered_gamma
        and norm.gain_center == 1.0
        and float(norm.eps) == _POST_NORM_EPS
    )
    ok = (
        ok
        and layer.num_local_experts == _LOCAL_EXPERTS
        and layer.hidden_size == _HIDDEN
        and layer.intermediate_size_per_partition == _INTER
        and layer.top_k == _TOP_K
        and layer.moe_runner_config.is_gated
    )
    if ok:
        gs2d = layer.gate_up_proj_weight_scale_2
        ok = _scales_exact(
            layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
        )
    if not ok:
        _counts["marlin"] += 1
        logger.info(
            "Muse Spark SM90 MoE: layer keeps Marlin (norm, shape or block-scale bytes unsupported); %s",
            _counts,
        )
        return False
    if not _build():
        return False
    # Marlin uses one global scale per expert for w1 and w3: the gate column. The post-expert norm cancels the
    # resulting constant gain, as on the Marlin path.
    w13_gs = gs2d[:, 0] if gs2d.dim() == 2 else gs2d
    layer._sm90_experts = MuseSpark1xSm90ExpertWeights(
        layer.gate_up_proj.data,
        layer.gate_up_proj_weight_scale.data,
        w13_gs,
        layer.down_proj.data,
        layer.down_proj_weight_scale.data,
        layer.down_proj_weight_scale_2.data,
    )
    # As the Marlin path does (MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin): drop the loaded names
    # so the originals are freed, and register the repacked layout under its own names (same storage, no copy).
    for name in _NATIVE:
        del layer._parameters[name]
    moe = layer._sm90_experts
    n = layer.num_local_experts
    em = layer._expert_map  # global -> local, -1 elsewhere (None at EP1)
    em = torch.arange(n, dtype=torch.int32) if em is None else em
    moe.lmap = em.to(moe.w13.device).contiguous()
    for name, t in (
        ("w13_weight_sm90", moe.w13.view(n, -1)),
        ("w2_weight_sm90", moe.w2.view(n, -1)),
        ("w13_weight_scale_2_sm90", moe.gs13),
        ("w2_weight_scale_2_sm90", moe.gs2),
    ):
        param = torch.nn.Parameter(t, requires_grad=False)
        param.weight_loader = refuse_reload
        layer.register_parameter(name, param)
    torch.cuda.empty_cache()  # return the freed native experts and repack temporaries to the device
    _counts["sm90"] += 1
    if _counts["sm90"] == 1:
        _prepare_prefill(moe.w13.device)
    return True


def prefill_min_tokens() -> int | None:
    """Smallest chunk the prefill kernel runs, or None while it is off."""
    return _prefill_min


def _prepare_prefill(device: torch.device) -> None:
    """The persistent prefill kernel for chunks of >= min_tokens() tokens, built with its scratch before CUDA graph
    capture. _build() has found the toolchain by now, so a compile error raises, as for the decode kernel."""
    global _prefill_min
    if not muse_spark_sm90_moe_prefill.enabled():
        return
    muse_spark_sm90_moe_prefill.prepare(device)
    _prefill_min = muse_spark_sm90_moe_prefill.min_tokens()
    logger.info(
        "Muse Spark SM90 MoE: prefill kernel on for chunks of >= %d tokens; pre-expert norm folded into its gather",
        _prefill_min,
    )


def forward(
    layer,
    hidden_states,
    topk_scores,
    topk_ids,
    post_expert_norm,
    pre_expert_norm,
    stage_ar=False,
):
    """stage_ar: the caller all-reduces the result next, so it may go straight into the all-reduce buffer.
    post_expert_norm is the layer's own, which try_prepare checked."""
    if hidden_states.shape[0] == 0:
        return hidden_states.new_zeros((0, layer.hidden_size))
    cnt = layer._sm90_experts.cnt
    if cnt is not None:  # start-up calibration (muse_spark_place), before any graph: count the logical ids
        cnt += torch.bincount(topk_ids.flatten().long() + 1, minlength=cnt.numel() + 1)[1:]
    # The kernels read the gain as given: the norm's BF16 effective weight bf16(1 + w) (set_post_expert_norm). Keyed on the
    # effective weight, as the _pre_norm_weight cache is, so a recomputed weight is picked up.
    eff = post_expert_norm._get_effective_weight()
    cached = layer._sm90_experts.post_w
    if cached is None or cached[0] is not eff:
        cached = (eff, eff.detach().to(torch.bfloat16).contiguous())
        layer._sm90_experts.post_w = cached
    if (
        pre_expert_norm is not None
        and _prefill_min is not None
        and hidden_states.shape[0] >= _prefill_min
    ):
        pn_w = _prenorm_weight(pre_expert_norm, hidden_states)
        if pn_w is not None:
            # the prefill kernel's gather applies the pre-expert RMSNorm itself, bit-identical to F.rms_norm
            return muse_spark_sm90_moe_prefill.forward(
                layer._sm90_experts,
                hidden_states,
                topk_ids,
                topk_scores,
                cached[1],
                pre_norm_weight=pn_w,
                pre_norm_eps=pre_expert_norm.eps,
            )
    if pre_expert_norm is not None:
        hidden_states = pre_expert_norm(hidden_states)
    return layer._sm90_experts.forward(
        hidden_states,
        topk_ids,
        topk_scores,
        cached[1],
        stage_ar,
    )


def _prenorm_weight(norm, x):
    """The norm's effective weight if the fold can replace it, else None. The fold reproduces MuseSpark1xRMSNorm.forward's
    CUDA path, torch's vectorized F.rms_norm(x, (4096,), effective weight, eps): only for that exact module (not
    ...WithInputScale), a BF16 [4096] weight, and BF16 CUDA input that is contiguous and 16-byte aligned (torch takes
    its vectorized kernel only for aligned rows). Metadata reads only, no sync; _get_effective_weight() is called once."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    if type(norm) is not MuseSpark1xRMSNorm or not (
        x.dtype == torch.bfloat16
        and x.is_cuda
        and x.shape[-1] == 4096
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and float(norm.eps) > 0
    ):
        return None
    w = norm._get_effective_weight()
    return (
        w if w is not None and w.dtype == torch.bfloat16 and w.numel() == 4096 else None
    )
