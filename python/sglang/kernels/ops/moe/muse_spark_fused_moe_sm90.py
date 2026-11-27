"""Muse Spark's NVFP4 routed experts on SM90 (W4A16) as one fused persistent kernel.

The Marlin path runs align, GEMM1, silu_and_mul,
GEMM2 and fused_post_expert_norm_weighted_sum as separate launches.
The kernel in muse_spark_fused_moe_sm90.cu does all of it in one cooperative launch
with one CTA per SM: each CTA groups this rank's (token, slot) pairs by local expert,
CTAs then take work items from a global counter, W13 items first (an item is a run of
128-wide K stages of 256 weight rows of one expert, for up to TW of its tokens),
and finally the combine CTAs apply the post-expert RMSNorm and routing weights.
Depending on CK, a token's combine uses one CTA or splits its output across CTAs.
It serves hidden and expert intermediate size 4096, top-k 8, NVFP4 block size 16,
at most 32 local experts per rank, and batches of 1 to CHUNK_TOKENS tokens (decode).
At these batch sizes the time is the weight read:
one launch keeps it going from routing to the combine,
and a W2 item waits only for the W13 tiles of its own K chunk.
The arithmetic is the Marlin path's: weights dequantized exactly to BF16,
BF16 x BF16 products accumulated in FP32 on tensor cores,
both GEMM outputs rounded to BF16, silu(gate) * up as silu_and_mul computes it,
and the norm and weighted sum in FP32 in slot order as
fused_post_expert_norm_weighted_sum computes them.
Like the Marlin path, it applies the gate's global scale to the up rows too.
Batches of more than CHUNK_TOKENS tokens (prefill) go to muse_spark_moe_gluon_sm90,
which reads the same packed weights with the same arithmetic.

The weights are repacked once from the checkpoint layout into contiguous blocks of
128 rows by 64 K (code words, and separately the E4M3 block scales);
the packed size is NVFP4's.
A weight stage of the kernel (256 rows by 128 K, 18 KB) is 4 TMA bulk copies of such
blocks into a shared-memory ring.
Each 32-bit word of codes holds the 8 E2M1 codes an MMA lane needs from a K group of 32,
placed so that a few integer ops give four BF16x2 registers worth e2m1 * 2^-126;
one BF16x2 multiply by the block scale (converted exactly to BF16 times 2^112) makes the
exact weight times 2^-14.
"""

from __future__ import annotations

import ctypes
import functools
import os

import torch

HIDDEN = 4096  # the kernel's hidden and expert intermediate size
TOP_K = 8  # routed experts per token
# local experts per rank that the workspaces and the Gluon path's routing (its COUNT)
# are sized for
MAX_LOCAL_EXPERTS = 32
GROUP_SIZE = 16  # K elements per E4M3 block scale
CHUNK_TOKENS = (
    256  # most tokens this kernel takes; larger batches go to muse_spark_moe_gluon_sm90
)
# bytes of a weight stage, 256 rows by 128 K:
# 16384 of code words and 2048 of scale pairs (WSTAGE in the .cu)
_WSTAGE = 18432
# threads per CTA: 8 consumer warps, then the weight-load, token-load and fixup warps
# (NTHR in the .cu)
_NTHR = 352
_QD = 8  # work-queue entries per CTA (QD in the .cu)
_CK_MAX = 16  # most CTAs per token in the combine

# Launch configurations by token count, for H200 with 32 local experts per rank:
# TW most tokens per group, DB token ring stages,
# C1 / C2 K chunks per W13 / W2 item, CT and TAIL how the last W2 tiles are cut,
# PFS weight stages prefetched into L2 per CTA during routing,
# CK CTAs per token in the combine, N1 W13 items per CTA before C1 is split further.
_SMALL = dict(TW=32, DB=4, C1=32, C2=16, CT=2, TAIL=8)
_LARGE = dict(TW=56, DB=6, C1=32, C2=16, CT=2, TAIL=8)
_TUNED = {
    8: dict(_SMALL, DB=12, C2=8, TAIL=0, PFS=8, CK=8, N1=1),
    16: dict(_SMALL, DB=12, PFS=8, TAIL=16, CT=4),
    32: dict(_SMALL, DB=12, TAIL=16, CT=4, CK=1),
    128: dict(_LARGE, DB=8, TAIL=16, CT=4),
    256: dict(_LARGE, TAIL=16, CT=4),
}


def _config(num_tokens: int) -> dict:
    return _TUNED.get(num_tokens) or (_SMALL if num_tokens <= 64 else _LARGE)


def is_supported(
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_local_experts: int,
    group_size: int,
) -> bool:
    from sglang.srt.environ import envs

    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_FUSED_MOE_SM90.get()
        and torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (9, 0)
        and hidden_size == HIDDEN
        and intermediate_size == HIDDEN
        and top_k == TOP_K
        and 0 < num_local_experts <= MAX_LOCAL_EXPERTS
        and group_size == GROUP_SIZE
    )


# ---------------------------------------------------------------------------
# Weight repacking
# ---------------------------------------------------------------------------

# Bit i (0 mantissa, 1-2 exponent, 3 sign) of code j of a word goes to word bit
# _DQ_POS[j][i].
# dqf() in the .cu source decodes codes (0, 1), (2, 3), (4, 5), (6, 7) as BF16x2 pairs
# from the word, the word shifted left by 3, and the word rotated left by 6
# (masked, then spread by one multiply).
_DQ_POS = (
    (6, 7, 8, 15),
    (22, 23, 24, 31),
    (3, 4, 5, 12),
    (19, 20, 21, 28),
    (0, 1, 2, 9),
    (16, 17, 18, 25),
    (29, 30, 26, 27),
    (13, 14, 10, 11),
)


def _positive_scales(
    codes: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernels read a block scale's magnitude only:
    a block with a zero scale gets zero codes,
    and a negative scale moves into the codes' sign bits."""
    rows = codes.shape[0]
    s = scales.view(torch.float8_e4m3fn).float()
    blocks = codes.view(rows, -1, GROUP_SIZE // 2)
    blocks = torch.where((s == 0).unsqueeze(-1), 0, blocks)
    blocks = torch.where((s < 0).unsqueeze(-1), blocks ^ 0x88, blocks)
    return blocks.reshape(rows, -1), scales.view(torch.uint8) & 0x7F


def _interleave8(w: torch.Tensor) -> torch.Tensor:
    """W13 rows, gate rows then up rows -> per 16 rows,
    8 gate rows then the same 8 up rows."""
    gate, up = w.chunk(2)
    return torch.stack(
        (gate.reshape(-1, 8, *w.shape[1:]), up.reshape(-1, 8, *w.shape[1:])), 1
    ).reshape(w.shape)


def _code_words(codes: torch.Tensor) -> torch.Tensor:
    """Codes uint8 [rows, K / 2] (k = 2 i in the low nibble) -> int32 [rows, K / 8]:
    per K chunk of 64, word 2 c + G holds the codes
    k = 32 G + 16 h + 8 s + 2 c + p as code 4 h + 2 s + p,
    which lane c of a quad needs for K group G.
    """
    rows = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), -1).view(
        rows, -1, 2, 2, 2, 4, 2
    )  # chunk, G, h, s, c, p
    nib = nib.permute(0, 1, 5, 2, 3, 4, 6).reshape(rows, -1, 8)
    word = torch.zeros(nib.shape[:-1], dtype=torch.int64, device=codes.device)
    for j, pos in enumerate(_DQ_POS):
        code = nib[..., j].to(torch.int64)
        for i, bit in enumerate(pos):
            word |= ((code >> i) & 1) << bit
    return torch.where(word >= 1 << 31, word - (1 << 32), word).to(torch.int32)


def packed_shapes(num_experts: int, gemm1: bool) -> tuple[tuple, tuple]:
    """Code words int32 [E, rows / 128, 64, 128, 8] and scale pairs int16
    [E, rows / 128, 64, 128, 2]: contiguous blocks of 128 rows by 64 K."""
    tiles = (2 * HIDDEN if gemm1 else HIDDEN) // 128
    return (num_experts, tiles, HIDDEN // 64, 128, 8), (
        num_experts,
        tiles,
        HIDDEN // 64,
        128,
        2,
    )


def repack_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
    gemm1: bool,
    out: tuple[torch.Tensor, torch.Tensor],
) -> None:
    """Checkpoint NVFP4 experts (packed E2M1 uint8 [E, rows, 2048],
    E4M3 scales [E, rows, 256]) -> out, as packed_shapes() (W13 rows interleaved by
    _interleave8).
    The scale pair of a row and K group of 32 is its two E4M3 scales,
    the first in the low byte.
    The same bytes as the checkpoint, rearranged.
    """
    n, rows = weight.shape[0], weight.shape[1]
    assert weight.shape[2] == HIDDEN // 2 and scale.shape == (
        n,
        rows,
        HIDDEN // GROUP_SIZE,
    )
    assert rows == (2 * HIDDEN if gemm1 else HIDDEN)
    words, pairs = out
    assert (
        (words.shape, pairs.shape) == packed_shapes(n, gemm1)
        and words.dtype == torch.int32
        and pairs.dtype == torch.int16
    )
    for e in range(n):
        codes, sf = _positive_scales(weight[e], scale[e])
        if gemm1:
            codes, sf = _interleave8(codes), _interleave8(sf)
        words[e] = (
            _code_words(codes).view(rows // 128, 128, HIDDEN // 64, 8).transpose(1, 2)
        )
        pairs[e] = (
            sf.contiguous()
            .view(torch.int16)
            .view(rows // 128, 128, HIDDEN // 64, 2)
            .transpose(1, 2)
        )


# ---------------------------------------------------------------------------
# Compilation and launch
# ---------------------------------------------------------------------------


class _Params(ctypes.Structure):
    _fields_ = (
        [
            (name, ctypes.c_void_p)
            for name in (
                "w13p",
                "w2p",
                "w13s",
                "w2s",
                "gs13",
                "gs2",
                "x",
                "ids",
                "tw",
                "nw",
                "inter",
                "y",
                "ws",
                "wscnt",
                "flags",
                "sync",
                "out",
                "dbg",
                "y2",
                "tcnt",
                "wsf",
            )
        ]
        + [
            (name, ctypes.c_int)
            for name in (
                "bs",
                "lstart",
                "lcount",
                "twmax",
                "dw",
                "db",
                "maxg",
                "ntcap",
                "c1",
                "c2",
                "ct",
                "tail",
                "ck",
                "pfs",
                "nif",
                "n1",
                "nq",
            )
        ]
        + [("eps", ctypes.c_float), ("wfirst", ctypes.c_int)]
    )


def _compile(arch: str, ntmax: int) -> bytes:
    """NVRTC straight to a cubin; the source includes no headers.
    ntmax is the most 8-token tiles per group:
    fewer leave the stage loops more registers."""
    from torch.cuda._utils import _get_nvrtc_library

    with open(
        os.path.join(os.path.dirname(__file__), "muse_spark_fused_moe_sm90.cu")
    ) as f:
        src = f"#define NTMAX {ntmax}\n" + f.read()
    lib = _get_nvrtc_library()
    prog = ctypes.c_void_p()
    if lib.nvrtcCreateProgram(
        ctypes.byref(prog), src.encode(), b"muse_spark_fused_moe_sm90.cu", 0, None, None
    ):
        raise RuntimeError("nvrtcCreateProgram failed")
    # --use_fast_math as SGLang's JIT kernels use (silu_and_mul included).
    opts = [
        f"--gpu-architecture=sm_{arch}".encode(),
        b"-std=c++17",
        b"-default-device",
        b"--use_fast_math",
        b"--maxrregcount=200",
    ]
    try:
        if lib.nvrtcCompileProgram(
            prog, len(opts), (ctypes.c_char_p * len(opts))(*opts)
        ):
            size = ctypes.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC failed:\n{log.value.decode()}")
        size = ctypes.c_size_t()
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        cubin = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetCUBIN(prog, cubin)
        return cubin.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _smem_bytes(bs: int, tw: int, dw: int, db: int, maxg: int) -> int:
    """Dynamic shared memory of the kernel's layout()."""
    o = 0
    for size, align in (
        (128, 8), (128, 8), (128, 8), (128, 8), (_QD * 8, 8), (_QD * 8, 8), (_QD * 8, 8), (_QD * 16, 16), (128, 16),
        (1024, 16), (1024, 16), (1024, 16), (1024, 16),
        (maxg * 4, 16), (maxg * 4, 16), (maxg * 4, 16), (maxg * 4, 16), (maxg * 4, 16), (maxg * 4, 16),
        (bs * 16, 16), (bs * 16, 16), (bs * 16, 16), (dw * _WSTAGE, 128), (db * tw * 256, 1024),
    ):  # fmt: skip
        o = (o + align - 1) // align * align + size
    return o + 1024  # slack for the dynamic base alignment


def _caps(bs: int, tw: int, lcount: int) -> tuple[int, int]:
    """Most groups, and most 8-token tiles over all groups
    (the padded slots are 8 per tile)."""
    npairs = bs * TOP_K
    maxg = min(lcount, npairs) + npairs // tw + 1
    return maxg, bs + maxg


class _Device:
    """Per-device kernels and the workspace every layer shares:
    the launches run in stream order, and each leaves the zeroed buffers zeroed."""

    def __init__(self, device: torch.device):
        from torch.cuda._utils import _cuda_load_module

        self.device = device
        props = torch.cuda.get_device_properties(device)
        self.smax = props.shared_memory_per_block_optin
        self.nsm = props.multi_processor_count
        self.kernels = {}
        with torch.cuda.device(device):
            for ntmax in sorted(
                {c["TW"] // 8 for c in (_SMALL, _LARGE, *_TUNED.values())}
            ):
                k = _cuda_load_module(
                    _compile(f"{props.major}{props.minor}", ntmax), ["moe_kernel"]
                )["moe_kernel"]
                k.set_shared_memory_config(self.smax)
                self.kernels[ntmax] = k
        maxg, ntcap = _caps(
            CHUNK_TOKENS, 16, MAX_LOCAL_EXPERTS
        )  # groups are at least 16 tokens wide
        npairs = CHUNK_TOKENS * TOP_K
        # W13 tiles are split over K,
        # with partial sums in ws and wsf indexed by token tile,
        # only when a launch has fewer W13 tiles
        # (32 per group) than N1 per CTA (make_items),
        # so fewer than N1 * CTAs / 32 groups of at most TW / 8 token tiles each.
        configs = (_SMALL, _LARGE, *_TUNED.values())
        n1 = max(c.get("N1", 2) for c in configs)
        split_tiles = (
            (n1 * self.nsm + 31) // 32 * ((max(c["TW"] for c in configs) + 7) // 8)
        )
        z = functools.partial(torch.zeros, device=device)
        self.maxg, self.ntcap = maxg, ntcap
        self.ws = z(
            split_tiles * 32 * 2048, dtype=torch.float32
        )  # partial sums of split W13 tiles
        self.wsf = z(
            split_tiles * 64 * 2048 + 128, dtype=torch.float32
        )  # partial sums of W13 tiles split in two for groups of at most 2 tokens
        self.wscnt = z(
            maxg * 32, dtype=torch.int32
        )  # stages added per split W13 tile, [group][32 row tiles]
        # Call epochs: [group][32 row tiles] marks stored intermediate rows.
        # The following [group][32 row tiles][2] marks stored wsf partial sums
        # for the FFG path, before warp 9 applies silu(gate) * up.
        self.flags = z(maxg * 32 * 8, dtype=torch.int32)
        self.y = z(
            (npairs, HIDDEN), dtype=torch.float32
        )  # FP32 expert outputs of even calls
        self.y2 = z((npairs, HIDDEN), dtype=torch.float32)  # and of odd calls
        self.tcnt = z(
            2 * (npairs // 8 + 1), dtype=torch.int32
        )  # W2 stages done per token, [token][call parity]
        self.sync = z(
            128, dtype=torch.int32
        )  # grid barrier, call generation, work counter, last calls' sizes
        # silu(gate) * up in BF16, [64 K chunks of 64][ntcap * 8 padded slots][64],
        # 16-byte chunks swizzled by slot
        self.inter = torch.empty(
            (32 * ntcap * 8 * 128,), dtype=torch.bfloat16, device=device
        )
        self.launch = (
            torch.cuda._utils._get_gpu_runtime_library().cuLaunchCooperativeKernel
        )

    @functools.lru_cache(maxsize=None)
    def plan(self, bs: int, lcount: int) -> tuple:
        """Kernel, shared memory and the launch's int fields for bs tokens."""
        cfg = _config(bs)
        for gw, db in (
            (cfg["TW"], cfg["DB"]),
            (64, cfg["DB"]),
            (32, cfg["DB"]),
            (16, cfg["DB"]),
            (cfg["TW"], min(cfg["DB"], 4)),
            (16, min(cfg["DB"], 4)),
        ):
            # narrower groups, then a shallower token ring, if the rings do not fit
            tw = min(gw, cfg["TW"])
            maxg, ntcap = _caps(bs, tw, lcount)
            dw = 16
            while dw > 2 and _smem_bytes(bs, tw, dw, db, maxg) > self.smax:
                dw -= 1
            smem = _smem_bytes(bs, tw, dw, db, maxg)
            if dw >= 4 and smem <= self.smax:
                break
        if smem > self.smax:
            raise RuntimeError(
                f"muse_spark_fused_moe_sm90: {bs} tokens do not fit in shared memory"
            )
        assert maxg <= self.maxg and ntcap <= self.ntcap
        ck = cfg.get("CK")
        if ck is None:
            ck = _CK_MAX
            while ck >= 4 and bs * ck > self.nsm:
                ck //= 2
            ck = ck if ck >= 4 else 1
        # weight stages per CTA prefetched during routing:
        # about 2 us of DRAM bandwidth per SM
        pfs = cfg.get("PFS", 3)
        ints = (
            tw,
            dw,
            db,
            maxg,
            ntcap,
            cfg["C1"],
            cfg["C2"],
            cfg["CT"],
            cfg["TAIL"],
            ck,
            pfs,
            min(cfg.get("NIF", 0), dw - 1),
            cfg.get("N1", 2),
            min(cfg.get("NQ", 0), _QD - 1),
        )
        return self.kernels[cfg["TW"] // 8], smem, ints


@functools.lru_cache(maxsize=None)
def _device_state(index: int) -> _Device:
    return _Device(torch.device("cuda", index))


def _device(device: torch.device) -> _Device:
    return _device_state(
        device.index if device.index is not None else torch.cuda.current_device()
    )


_GLUON_READY = set()


def _gluon_ready(layer: "MuseSparkFusedMoESm90") -> None:
    """Compiles the Gluon path's kernels on the first layer of each device,
    at load time rather than in a served batch."""
    index = layer.w13[0].device.index
    if index in _GLUON_READY:
        return
    from sglang.kernels.ops.moe import muse_spark_moe_gluon_sm90 as gluon_moe

    with torch.cuda.device(index):
        gluon_moe.warm_up(
            layer.w13,
            layer.w2,
            layer.gs13,
            layer.gs2,
            layer.local_expert_offset,
            layer.num_local_experts,
        )
    _GLUON_READY.add(index)


class MuseSparkFusedMoESm90:
    """One layer's local experts in the kernel's layout, and its forward."""

    def __init__(
        self,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
        local_expert_offset: int,
    ):
        """w13: gate rows then up rows.
        w13_global_scale [E] (one per expert, as Marlin) and w2_global_scale [E]
        are applied in FP32."""
        self.num_local_experts = w13.shape[0]
        self.local_expert_offset = local_expert_offset
        # Both outputs are allocated before the repack's temporaries so that neither
        # lands in a block those leave cached
        # (the caller frees the checkpoint tensors and empties the cache afterwards).
        self.w13 = tuple(
            torch.empty(shape, dtype=dtype, device=w13.device)
            for shape, dtype in zip(
                packed_shapes(self.num_local_experts, True), (torch.int32, torch.int16)
            )
        )
        self.w2 = tuple(
            torch.empty(shape, dtype=dtype, device=w2.device)
            for shape, dtype in zip(
                packed_shapes(self.num_local_experts, False), (torch.int32, torch.int16)
            )
        )
        repack_experts(w13, w13_scale, True, self.w13)
        repack_experts(w2, w2_scale, False, self.w2)
        self.gs13 = w13_global_scale.float().contiguous()
        self.gs2 = w2_global_scale.float().contiguous()
        assert self.gs13.shape == self.gs2.shape == (self.num_local_experts,)
        _device(
            w13.device
        )  # compile and allocate at load time, not during CUDA graph capture
        _gluon_ready(self)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        weight_first: bool,
    ) -> torch.Tensor:
        """out[t] = sum over t's slots k with a local expert of
        rms_norm(expert(x[t])) * topk_weights[t, k], in BF16; global expert ids."""
        x = hidden_states.contiguous()
        num_tokens = x.shape[0]
        out = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device=x.device)
        if num_tokens == 0:
            return out
        assert (
            x.dtype == torch.bfloat16
            and x.shape[1] == HIDDEN
            and topk_ids.shape == (num_tokens, TOP_K)
        )
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        nw = norm_weight.to(torch.bfloat16).contiguous()
        if num_tokens > CHUNK_TOKENS:
            from sglang.kernels.ops.moe import muse_spark_moe_gluon_sm90 as gluon_moe

            gluon_moe.experts(
                x,
                ids,
                tw,
                nw,
                eps,
                weight_first,
                self.w13,
                self.w2,
                self.gs13,
                self.gs2,
                self.local_expert_offset,
                self.num_local_experts,
                out,
            )
            return out
        d = _device(x.device)
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        kernel, smem, ints = d.plan(num_tokens, self.num_local_experts)
        p = _Params(
            self.w13[0].data_ptr(), self.w2[0].data_ptr(), self.w13[1].data_ptr(), self.w2[1].data_ptr(), self.gs13.data_ptr(), self.gs2.data_ptr(),
            x.data_ptr(), ids.data_ptr(), tw.data_ptr(), nw.data_ptr(),
            d.inter.data_ptr(), d.y.data_ptr(), d.ws.data_ptr(), d.wscnt.data_ptr(), d.flags.data_ptr(), d.sync.data_ptr(),
            out.data_ptr(), None, d.y2.data_ptr(), d.tcnt.data_ptr(), d.wsf.data_ptr(),
            num_tokens, self.local_expert_offset, self.num_local_experts, *ints, float(eps), int(weight_first),
        )  # fmt: skip
        args = (ctypes.c_void_p * 1)(ctypes.addressof(p))
        res = d.launch(
            kernel.func,
            ctypes.c_uint(d.nsm),
            ctypes.c_uint(1),
            ctypes.c_uint(1),
            ctypes.c_uint(_NTHR),
            ctypes.c_uint(1),
            ctypes.c_uint(1),
            ctypes.c_uint(smem),
            stream,
            args,
        )
        if res != 0:
            raise RuntimeError(f"cuLaunchCooperativeKernel failed: {res}")
        return out
