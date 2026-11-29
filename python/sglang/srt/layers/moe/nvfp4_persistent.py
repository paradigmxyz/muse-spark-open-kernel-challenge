# SPDX-License-Identifier: Apache-2.0
# Adapted from gauravjain14/muse-okc-submissions, commit 30a2bcf (Apache-2.0).
"""Hopper NVFP4 experts with BF16 operands, FP32 sums and per-call scratch.

Marlin uses its regular repack unless supports() matches and the post-expert
RMSNorm is weight-first with eps=1e-8. The smallest fitting class fuses both
GEMMs, SwiGLU, the norm and the top-k sum in one launch. Decode classes handle
1 to 256 tokens, prefill classes 257 to 1,792. Larger batches run in chunks.
"""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

NORM_EPS = 1e-8
# Each decode token has a consumer thread to build the route table.
_MAX_TOKENS = 256


class _Cuda:
    """Launch NVRTC kernels on PyTorch's current stream via the CUDA driver."""

    def __init__(self, src):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
        self._check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        arch = (
            f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode()
        )
        opts = [arch, b"-std=c++17"]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, "nvrtcGetCUBINSize")
        cubin = b" " * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._check(err, "nvrtcGetCUBIN")
        (err,) = nvrtc.nvrtcDestroyProgram(prog)
        self._check(err, "nvrtcDestroyProgram")
        err, self.module = driver.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        self.funcs = {}

    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")

    def func(self, name, smem=0):
        if name not in self.funcs:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.module, name.encode())
            self._check(err, f"cuModuleGetFunction({name})")
            if smem > 48 * 1024:
                (err,) = d.cuFuncSetAttribute(
                    f,
                    d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem,
                )
                self._check(err, "cuFuncSetAttribute")
            self.funcs[name] = f
        return self.funcs[name]

    def launch(self, name, grid, block, smem, params):
        f = self.func(name, smem)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        (err,) = self.driver.cuLaunchKernel(
            f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0
        )
        self._check(err, f"launch {name}")


class _ParamsC(ctypes.Structure):
    # Match CUDA Params, including reserved pointers. Only M, local_start and pmax are ints.
    _fields_ = [
        (
            name,
            ctypes.c_int if name in ("M", "local_start", "pmax") else ctypes.c_void_p,
        )
        for name in (
            "x",
            "ids",
            "topk_w",
            "M",
            "local_start",
            "w13",
            "s13",
            "gs13",
            "w2",
            "s2",
            "gs2",
            "nw1",
            "inter",
            "ypart",
            "out",
            "ctr",
            "pmax",
            "xs",
            "ssq",
            "tmap",
            "yh",
            "wc13",
            "wc2",
            "wc13h",
            "wc2h",
            "w13h",
            "w2h",
            "wb13",
            "wb2",
        )
    ]


def supports(layer):
    """SM90 BF16 fragments need 4096-wide hidden and intermediate rows and one
    scale per 16 weights. Routing assumes 32 local experts and eight slots per token.
    """
    weight = layer.w13_weight
    return (
        layer.params_dtype == torch.bfloat16
        and layer.num_local_experts == 32
        and layer.hidden_size == 4096
        and layer.intermediate_size_per_partition == 4096
        and layer.top_k == 8
        and layer.quant_config.group_size == 16
        and weight.is_cuda
        and torch.cuda.get_device_capability(weight.device) == (9, 0)
    )


@triton.jit
def _repack_all(
    packed,
    scales,
    words_out,
    scales_out,
    ROWS: tl.constexpr,
    EXPERTS: tl.constexpr,
    GATED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack E2M1 fragments and rebias their scales without changing the weights."""
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = index < EXPERTS * ROWS * 512
    expert = index // (ROWS * 512)
    q = index % (ROWS * 512)
    jj = q % 4
    tig = q // 4 % 4
    g = q // 16 % 8
    kk = q // 128 % 4
    rg = q // 512 % (ROWS // 16)
    kc = q // (ROWS * 32)
    # unpack_e2m1 extracts pair 2 with rotl(word, 13) & M_BF. Pair 4 uses
    # bits 3, 1, 0 and 4 of each half-word for multiplication by 0x1084.
    sign: tl.constexpr = (15, 31, 2, 18, 5, 21, 3, 19)
    bit2: tl.constexpr = (8, 24, 27, 11, 30, 14, 1, 17)
    bit1: tl.constexpr = (7, 23, 26, 10, 29, 13, 0, 16)
    bit0: tl.constexpr = (6, 22, 25, 9, 28, 12, 4, 20)
    word = tl.full((BLOCK,), 0, tl.uint32)
    for v in tl.static_range(8):
        rowhalf = v // 2 % 2
        if GATED:
            row = rg * 8 + g + rowhalf * (ROWS // 2)
        else:
            row = rg * 16 + g + rowhalf * 8
        k = kc * 256 + kk * 64 + tig * 16 + jj * 4 + v // 4 * 2 + v % 2
        byte = tl.load(packed + (expert * ROWS + row) * 2048 + k // 2, live, 0).to(
            tl.uint32
        )
        code = (byte >> (4 * (v % 2))) & 15
        sf = tl.load(scales + (expert * ROWS + row) * 256 + k // 16, live, 0)
        # Fold the scale sign into the code. A zero scale needs zero magnitude.
        code = tl.where(sf == 0, 0, code)
        code = tl.where((sf & 127) == 0, code & 8, code)
        code ^= (sf.to(tl.uint32) >> 4) & 8
        word |= ((code >> 3) & 1) << sign[v]
        word |= ((code >> 2) & 1) << bit2[v]
        word |= ((code >> 1) & 1) << bit1[v]
        word |= (code & 1) << bit0[v]
    tl.store(words_out + index, word.to(tl.int32), live)

    # Scale order [expert, k-chunk, row-group, row, k-subgroup, k-step, half].
    slive = index < EXPERTS * ROWS * 256
    se = index // (ROWS * 256)
    sq = index % (ROWS * 256)
    rh = sq % 2
    skk = sq // 2 % 4
    st = sq // 8 % 4
    sg = sq // 32 % 8
    srg = sq // 256 % (ROWS // 16)
    skc = sq // (ROWS * 16)
    if GATED:
        sr = srg * 8 + sg + rh * (ROWS // 2)
    else:
        sr = srg * 16 + sg + rh * 8
    sb = tl.load(scales + (se * ROWS + sr) * 256 + skc * 16 + skk * 4 + st, slive, 0)
    # For finite nonzero scales, 0x7000 + 16 * encoded represents |scale| * 2^118
    # in BF16, with E4M3 subnormals normalized.
    m = sb.to(tl.uint32) & 127
    small = tl.where(
        m <= 1,
        96,
        tl.where(
            m == 2,
            104,
            tl.where(
                m == 3,
                108,
                tl.where(
                    m == 4, 112, tl.where(m == 5, 114, tl.where(m == 6, 116, 118))
                ),
            ),
        ),
    )
    encoded = tl.where(m < 8, small, m + 112)
    tl.store(scales_out + index, encoded.to(tl.uint8), slive)


_WIDE_CONFIG = ("moe_wide_2048", 2048, 8, 12, 64, 232448)
_WIDE_CUTOFF = 1792
_WIDE_MAX_CHUNK = 16384
_WIDE_SMEM = 204800


class _PfParams(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_void_p)
        for name in (
            "x",
            "ids",
            "tw",
            "w13",
            "w2",
            "s13",
            "s2",
            "g13",
            "g2",
            "nw",
            "xt",
            "inter",
            "y",
            "out",
            "pos",
            "cnt",
            "off",
            "nt",
            "counter",
            "done",
            "tiles",
        )
    ] + [
        ("M", ctypes.c_int),
        ("start", ctypes.c_int),
        ("gtab", ctypes.c_void_p),
        ("hist", ctypes.c_void_p),
        ("plan", ctypes.c_void_p),
        ("nb", ctypes.c_int),
        ("lend", ctypes.c_int),
        ("lbank", ctypes.c_void_p),
    ]


# Identical top-8 IDs give all EP ranks one integer plan. The heaviest rank
# lends 256-route tiles to the lightest after its copy charge. Borrowers copy
# NVFP4 weights via load-time IPC mappings. Each route enters one FP32 rank
# sum per row, rounded once to BF16 before reduction.

# Match nvfp4_wide_prefill_lend_helpers.cuh. Borrowed slots follow the rank's
# own 32 slots. The plan counts int32s, the copy grid counts CTAs, and PfBank strides
# count bytes per expert. Global scales follow the PF_NB weight slots.
_SLOTS = 64
_PLAN_INTS = 3648
_COPY_BLOCKS = 8 * 4
_COPY_STREAM = "moe_wide_lend_copy"
_EXPERT_NAMES = (
    "w13_weight",
    "w13_weight_scale",
    "w2_weight",
    "w2_weight_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
)
_EXPERT_BYTES = (16777216, 2097152, 8388608, 1048576, 4, 4)
_BANK = 8 * 28311552 + 64


def _lends(layer, group):
    """Eight TP peers need identical routes and 32 consecutive, unsplit experts each.
    IPC copies need fixed strides on one device and stable storage and placement.
    Deterministic inference preserves the grouping of sums.
    """
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel, get_resources

    dev = layer.w13_weight.device
    par, exe = get_parallel(), get_exec()
    tensors = [getattr(layer, n) for n in _EXPERT_NAMES]
    return bool(
        group.world_size == 8
        and par.moe_ep_size == 8
        and par.moe_tp_size == 1
        and get_moe_a2a_backend().is_none()
        and layer.local_expert_offset == group.rank_in_group * 32
        and not exe.deterministic.enable_deterministic_inference
        and not exe.features.enable_memory_saver
        and get_resources().expert_location_metadata is None
        and all(
            t.is_cuda and t.device == dev and t.is_contiguous() and t.shape[0] == 32
            for t in tensors
        )
        and tuple(t.stride(0) * t.element_size() for t in tensors) == _EXPERT_BYTES
    )


def _map_expert_peers(layer):
    """Map six pointers per expert after repacking. All ranks in the CPU group
    must agree on same-node peer access and successful IPC opens.
    """
    import torch.distributed as dist
    from sglang.srt.distributed.parallel_state import in_the_same_node_as
    from sglang.srt.runtime_context import get_buffer, get_parallel, get_stream

    state = layer._persistent_nvfp4
    state["peers"] = None
    if not dist.is_initialized():
        return
    try:
        group = get_parallel().tp_group
    except Exception:
        return  # Model-parallel groups must exist on all ranks before collectives.

    def agree(value):  # All peers receive the same list in rank order.
        out = [None] * group.world_size
        dist.all_gather_object(out, value, group=group.cpu_group)
        return out

    dev = layer.w13_weight.device
    try:
        good = _lends(layer, group)
    except Exception:
        # Vote no rather than raise, so every rank still reaches agree().
        good = False
    seen = agree((good, dev.index))
    good = all(g for g, _ in seen) and all(
        d == dev.index or torch.cuda.can_device_access_peer(dev.index, d)
        for _, d in seen
    )
    if not all(agree(good)) or not all(
        in_the_same_node_as(group.cpu_group, source_rank=0)
    ):
        return
    from sglang.kernels.ops.communication.all_reduce import IPCManager

    ipc = get_buffer("moe_wide_lend_ipc", IPCManager)
    ptrs = [getattr(layer, n).data_ptr() for n in _EXPERT_NAMES]
    try:
        local = [(list(h), int(off)) for h, off in ipc.batch_get_handles(ptrs)]
    except Exception:
        # Vote None rather than raise, so every rank still reaches agree().
        local = None
    remote = agree(local)
    if any(h is None for h in remote):
        return
    me = group.rank_in_group
    try:
        banks = [
            ptrs if r == me else list(ipc.batch_open_handles(h))
            for r, h in enumerate(remote)
        ]
    except Exception:
        # Vote no rather than raise, so every rank still reaches agree().
        banks = None
    if not all(agree(banks is not None)):
        return
    table = [
        banks[e // 32][i] + (e % 32) * _EXPERT_BYTES[i]
        for e in range(256)
        for i in range(6)
    ]
    gtab = torch.tensor(table, dtype=torch.int64).view(256, 6).to(dev)
    torch.cuda.synchronize(dev)
    get_stream(_COPY_STREAM)  # Create the stream before graph capture.
    state["peers"] = (gtab, tuple(ptrs))


def _run_wide_prefill(mod, layer, x, ids, topk_weights, out, nw_ptr, ctas):
    """For aligned expert groups, use up to 16,384 tokens per chunk and
    8 to 256 activation rows by 128 weight rows per tile.
    """
    if layer.local_expert_offset not in range(0, 256, 32):
        # The plan groups IDs 0..255 by 32. The 2,048-token class maps other
        # groups relative to the local offset.
        ctr = torch.zeros(
            (-(-x.shape[0] // _WIDE_CONFIG[1]), 16384),
            dtype=torch.int32,
            device=x.device,
        )
        weights = (
            layer.w13_weight.data_ptr(),
            layer.w13_weight_scale.data_ptr(),
            layer.w13_weight_scale_2.data_ptr(),
            layer.w2_weight.data_ptr(),
            layer.w2_weight_scale.data_ptr(),
            layer.w2_weight_scale_2.data_ptr(),
            nw_ptr,
        )
        _launch(mod, _WIDE_CONFIG, layer, x, ids, topk_weights, out, ctr, weights, ctas)
        return
    # Each slot has tile-padded rows. Down outputs reuse gathered inputs after
    # gate/up, with SwiGLU rows in the other half. Each chunk zeros slot counts
    # and each tile list's length, item and done counters for own and borrowed work.
    from sglang.srt.runtime_context import get_stream

    dev = x.device
    total = x.shape[0]
    launches = -(-total // _WIDE_MAX_CHUNK)
    even, extra = divmod(total, launches)
    cap = even + (extra > 0)
    mapped = layer._persistent_nvfp4.get("peers")
    lend = mapped is not None and mapped[1] == tuple(
        getattr(layer, n).data_ptr() for n in _EXPERT_NAMES
    )
    row_b = (cap * 8 + 2048) * 8192
    blocks = -(-cap // 256)
    lists = cap // 32 + 32
    small = (_SLOTS + blocks * 256 + _PLAN_INTS) * 4
    work = torch.empty(
        2 * row_b + cap * 32 + small + 2 * lists * 16, dtype=torch.uint8, device=dev
    )
    xt_ptr = work.data_ptr()
    pos_ptr = xt_ptr + 2 * row_b
    off_ptr = pos_ptr + cap * 32
    hist_ptr = off_ptr + _SLOTS * 4
    plan_ptr = hist_ptr + blocks * 1024
    tiles_ptr = plan_ptr + _PLAN_INTS * 4
    bank = torch.empty(_BANK, dtype=torch.uint8, device=dev) if lend else None
    zstride = _SLOTS + 4 + 2 * lists
    zeros = torch.zeros((launches, zstride), dtype=torch.int32, device=dev)
    x_row = x.shape[1] * 2
    start = 0
    for i in range(launches):
        rows = even + (i < extra)
        nb = -(-rows // 256)
        second = rows // 32 + 32
        zb = zeros.data_ptr() + i * zstride * 4
        own, lent = (
            _PfParams(
                x.data_ptr() + start * x_row,
                ids.data_ptr() + start * 32,
                topk_weights.data_ptr() + start * 32,
                layer.w13_weight.data_ptr(),
                layer.w2_weight.data_ptr(),
                layer.w13_weight_scale.data_ptr(),
                layer.w2_weight_scale.data_ptr(),
                layer.w13_weight_scale_2.data_ptr(),
                layer.w2_weight_scale_2.data_ptr(),
                nw_ptr,
                xt_ptr,
                xt_ptr + row_b,
                xt_ptr,
                out.data_ptr() + start * x_row,
                pos_ptr,
                zb,
                off_ptr,
                zb + (_SLOTS + k) * 4,
                zb + (_SLOTS + 2 + k) * 4,
                zb + (_SLOTS + 4 + k * second) * 4,
                tiles_ptr + k * second * 16,
                rows,
                layer.local_expert_offset,
                mapped[0].data_ptr() if lend else 0,
                hist_ptr,
                plan_ptr,
                nb,
                int(lend),
                bank.data_ptr() if lend else 0,
            )
            for k in (0, 1)
        )
        mod.launch("pf_bcount", nb, 256, 0, own)
        mod.launch("pf_lend", 1, 256, 0, own)
        main = torch.cuda.current_stream()
        if lend:
            side = get_stream(_COPY_STREAM)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                mod.launch("pf_lcopy", _COPY_BLOCKS, 768, 0, own)
        mod.launch("pf_route2", nb, 256, 0, own)
        mod.launch("pf_gather", rows + _SLOTS, 256, 0, own)
        if lend:
            # Borrowed tiles need both the peer copy and the gathered rows.
            side.wait_stream(main)
            with torch.cuda.stream(side):
                mod.launch("pf_experts", ctas, 384, _WIDE_SMEM, lent)
        mod.launch("pf_experts", ctas, 384, _WIDE_SMEM, own)
        if lend:
            main.wait_stream(side)
        mod.launch("pf_combine", rows, 256, 0, own)
        start += rows


@lru_cache(maxsize=None)
def _module(device_index):
    # CUDA modules belong to their device context.
    with torch.cuda.device(device_index):
        # Prefill shares the first header's decoder, barriers, copies and WGMMA.
        # Epilogue threads copy initial rows because same-CTA shared-to-shared
        # bulk copies are undefined. Warm-up slots release after their reads.
        # Proxy fences order shared accesses before async refills.
        source = Path(__file__).with_name("nvfp4_persistent_experts.cuh").read_text()
        source += (
            Path(__file__).with_name("nvfp4_persistent_experts_tail.cuh").read_text()
        )
        source += (
            Path(__file__).with_name("nvfp4_wide_prefill_lend_helpers.cuh").read_text()
        )
        mod = _Cuda(source)
        for name, _, _, _, _, smem in (*_CONFIGS, *_PREFILL_CONFIGS, _WIDE_CONFIG):
            mod.func(name, smem)
        for name in (
            "pf_bcount",
            "pf_lend",
            "pf_lcopy",
            "pf_route2",
            "pf_gather",
            "pf_combine",
        ):
            mod.func(name)
        mod.func("pf_experts", _WIDE_SMEM)
        return mod


# Through 1,024 tokens, 64-row prefill tiles keep pair_tok and lid in shared
# memory. The 96-row class uses per-CTA global scratch. Columns match _CONFIGS.
_PREFILL_CONFIGS = (
    ("moe_repair_512", 512, 8, 8, 16, 232448),
    ("moe_repair_1024", 1024, 8, 8, 32, 232448),
)

# (kernel, token limit, RW, NT, MW, shared bytes). Tiles hold 32*RW weight
# rows and 8*NT token rows. Each expert mask has MW 32-bit words. Routing,
# reductions, epilogue staging and full eight-bit scales leave fewer ring
# stages for larger tiles.
_CONFIGS = (
    ("moe_medium", 32, 8, 4, 1, 232448),
    ("moe_large", 128, 8, 8, 4, 231424),
    ("moe_xlarge", _MAX_TOKENS, 8, 8, 8, 232448),
)


@torch.no_grad()
def prepare(layer):
    """Losslessly repack codes and block scales under Marlin's parameter names.
    The repack replaces the serialized weights. Only model and device state persist.
    """
    dev = layer.w13_weight.device
    for prefix, gated in (("w13", True), ("w2", False)):
        raw = getattr(layer, prefix + "_weight").data
        scales = getattr(layer, prefix + "_weight_scale").data
        count, n, _ = raw.shape
        packed = torch.empty((count, n * 512), dtype=torch.int32, device=dev)
        sf = torch.empty((count, n * 256), dtype=torch.uint8, device=dev)
        _repack_all[(triton.cdiv(packed.numel(), 256),)](
            raw,
            scales.view(torch.uint8),
            packed,
            sf,
            n,
            count,
            gated,
            256,
        )
        setattr(
            layer, prefix + "_weight", torch.nn.Parameter(packed, requires_grad=False)
        )
        setattr(
            layer, prefix + "_weight_scale", torch.nn.Parameter(sf, requires_grad=False)
        )
    scale13 = layer.w13_weight_scale_2.data
    if scale13.ndim == 2:
        scale13 = scale13[:, 0]
    # Marlin uses the FP32 gate scale for gate/up and applies the post-expert
    # norm after down. Both global scales stay FP32.
    layer.w13_weight_scale_2 = torch.nn.Parameter(
        scale13.float().contiguous(), requires_grad=False
    )
    layer.w2_weight_scale_2 = torch.nn.Parameter(
        layer.w2_weight_scale_2.data.float().contiguous(), requires_grad=False
    )
    layer._persistent_nvfp4 = {
        "module": _module(dev.index),
        "sms": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    _map_expert_peers(layer)


def _scratch(m, config, dev, sms):
    """Allocate uninitialized (inter, xs, ypart, ssq, yh, epilogue) for m tokens."""
    _, _, _, nt, _, _ = config
    pmax = m * 8
    tile_tokens = 8 * nt
    tiles = 32 + (pmax + tile_tokens - 1) // tile_tokens
    # The RW=8 layout reserves 16 K steps per tile. XP pads each 256-value BF16 row
    # by 16 bytes to 528. Split-K accumulates into one FP32 slice.
    inter = torch.empty(
        tiles * 16 * tile_tokens * 528 // 2,
        dtype=torch.bfloat16,
        device=dev,
    )
    xs = torch.empty_like(inter)
    ypart = torch.empty((1, pmax, 4096), dtype=torch.float32, device=dev)
    ssq = torch.empty(pmax * 64, dtype=torch.float32, device=dev)
    yh = torch.empty((pmax, 4096), dtype=torch.bfloat16, device=dev)
    epilogue = torch.empty(sms * 64 * 1040 // 4, dtype=torch.int32, device=dev)
    return inter, xs, ypart, ssq, yh, epilogue


def _launch(
    module,
    config,
    layer,
    x,
    ids,
    topk_weights,
    out,
    ctr,
    weights,
    sms,
    params=_ParamsC,
    route=(),
):
    """Balance the rows of x across launches within config's token limit. Write to out.

    config uses the _CONFIGS columns. x, ids and topk_weights have contiguous
    BF16, int32 and FP32 rows, respectively. ctr supplies 16,384 zeroed ints per
    launch. weights supplies layer pointers in CUDA Params order. For an extended
    struct, params is its type and route supplies its trailing fields.
    """
    kernel, most, _, _, _, smem = config
    launches = -(-x.shape[0] // most)
    even, extra = divmod(x.shape[0], launches)
    x_row, id_row, w_row = (
        t.shape[1] * t.element_size() for t in (x, ids, topk_weights)
    )
    scratch = {}
    start = 0
    for i in range(launches):
        count = even + (i < extra)
        if count not in scratch:
            # Same-stream launches can reuse scratch of the same size.
            scratch[count] = _scratch(count, config, x.device, sms)
        inter, xs, ypart, ssq, yh, epilogue = scratch[count]
        p = params(
            x.data_ptr() + start * x_row,
            ids.data_ptr() + start * id_row,
            topk_weights.data_ptr() + start * w_row,
            count,
            layer.local_expert_offset,
            *weights,
            inter.data_ptr(),
            ypart.data_ptr(),
            out.data_ptr() + start * x_row,
            ctr.data_ptr() + i * 16384 * 4,
            count * 8,
            xs.data_ptr(),
            ssq.data_ptr(),
            0,
            yh.data_ptr(),
            0,
            0,
            0,
            0,
            0,
            epilogue.data_ptr(),
            0,
            0,
            *route,
        )
        module.launch(kernel, sms, 384, smem, p)
        start += count


def run(layer, x, ids, topk_weights):
    """Return this rank's BF16 partial for the top-k IDs and weights of each row of x.

    Each assigned route, including borrowed work, runs with BF16 activations.
    The weight-first post-expert RMSNorm precedes the FP32 weighted sum.
    """
    state = layer._persistent_nvfp4
    source = layer._post_expert_norm_weight
    if (
        x.dtype != torch.bfloat16
        or source is None
        or not layer._post_expert_norm_weight_first
        or layer._post_expert_norm_eps != NORM_EPS
    ):
        raise ValueError(
            "The persistent NVFP4 expert kernel fuses a weight-first post-expert "
            f"RMSNorm (eps={NORM_EPS}) over BF16 activations; this call does not "
            "match the layer its weights were prepared for."
        )
    if state.get("norm_source") is not source:
        # The kernel reads an FP32 copy of the layer's BF16 norm weight.
        state["norm_source"] = source
        state["norm_weight"] = source.float().contiguous()
    norm_weight = state["norm_weight"]
    m = x.shape[0]
    if m == 0:
        return torch.empty_like(x)
    x = x.contiguous()
    ids = ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.float().contiguous()
    if m == 1:
        # Pad the two-token minimum with an unrouted row.
        x = torch.cat((x, torch.zeros_like(x)))
        ids = torch.cat((ids, torch.full_like(ids, -1)))
        topk_weights = torch.cat((topk_weights, torch.zeros_like(topk_weights)))
    dev = x.device
    count = x.shape[0]
    out = torch.empty_like(x)
    # Budget a zeroed row of 16,384 counters per 256 tokens for fused launches.
    # Per-call allocation isolates concurrent streams and CUDA graphs.
    ctr = (
        None
        if count > _WIDE_CUTOFF
        else torch.zeros(
            (triton.cdiv(count, _MAX_TOKENS), 16384), dtype=torch.int32, device=dev
        )
    )
    weights = (
        layer.w13_weight.data_ptr(),
        layer.w13_weight_scale.data_ptr(),
        layer.w13_weight_scale_2.data_ptr(),
        layer.w2_weight.data_ptr(),
        layer.w2_weight_scale.data_ptr(),
        layer.w2_weight_scale_2.data_ptr(),
        norm_weight.data_ptr(),
    )
    if count > _MAX_TOKENS:
        ctas = max(1, state["sms"] - 2) if count <= 4096 else state["sms"]
        if count > _WIDE_CUTOFF:
            _run_wide_prefill(
                state["module"],
                layer,
                x,
                ids,
                topk_weights,
                out,
                norm_weight.data_ptr(),
                ctas,
            )
        else:
            config = next(c for c in (*_PREFILL_CONFIGS, _WIDE_CONFIG) if count <= c[1])
            _launch(
                state["module"],
                config,
                layer,
                x,
                ids,
                topk_weights,
                out,
                ctr,
                weights,
                ctas,
            )
    else:
        config = next(c for c in _CONFIGS if count <= c[1])
        _launch(
            state["module"],
            config,
            layer,
            x,
            ids,
            topk_weights,
            out,
            ctr,
            weights,
            state["sms"],
        )
    return out[:m]
