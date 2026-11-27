"""SM90 routed experts for Muse Spark's NVFP4 checkpoint: W4A16 MoE with the post-expert norm fused.

Replaces the Marlin W4A16 path of ``MuseSpark1xFp4Experts`` on Hopper under expert
parallelism (32 local experts of width 4096). Per call: a prep kernel stages each
token's activations once per local route, GEMM1 (gate/up) streams every active
expert's NVFP4 rows through a TMA-bulk shared-memory ring, dequantizes them in
registers (exact BF16 products of the E2M1 codes and E4M3 block scales) and runs
BF16 MMAs with FP32 accumulation; its epilogue applies the global scale and
SiLU(gate) * up. GEMM2 does the same over the down projection and accumulates
each route's sum of squares; a combine kernel writes
``sum_k w_k * rmsnorm(norm_weight * y_k)`` in BF16. Precision follows SGLang's
Marlin path: BF16 activations and intermediate, FP32 accumulation, the gate
column of the per-expert global scale for gate and up (the post-expert norm
cancels the constant gain), SiLU with the fast-math exp of SGLang's activation
kernels.

The weights are repacked once at load, losslessly, into the kernels' fragment
order (codes and scales stay NVFP4 / E4M3) and replace the checkpoint tensors (no
Marlin copy). Layers whose block scales are outside the fast dequantization's
range (negative, subnormal or NaN E4M3) keep SGLang's Marlin path.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_HIDDEN = 4096
_INTERMEDIATE = 4096
_LOCAL_EXPERTS = 32
_TOP_K = 8
# (WM, WK, STEPS) of the packed layout: 8 m-tiles of 16 rows per tile, no K split,
# 4 sub-steps of 64 k per stage.
_WM, _WK, _STEPS = 8, 1, 4

_EXT = None
_CPP_DECL = """
torch::Tensor moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                          torch::Tensor w13q, torch::Tensor gs13,
                          torch::Tensor w2q, torch::Tensor gs2,
                          torch::Tensor normw1, int64_t nt, int64_t lstart, double eps,
                          c10::optional<torch::Tensor> pre_norm_w, double pre_eps,
                          c10::optional<torch::Tensor> out_opt);
std::vector<torch::Tensor> moe_forward_balanced_begin(torch::Tensor x, torch::Tensor keep, torch::Tensor w13q,
                                                      torch::Tensor gs13, torch::Tensor w2q, torch::Tensor gs2,
                                                      torch::Tensor normw1, int64_t nt, int64_t lstart,
                                                      c10::optional<torch::Tensor> pre_norm_w, double pre_eps,
                                                      c10::optional<torch::Tensor> y_buf,
                                                      c10::optional<torch::Tensor> ssq_buf,
                                                      c10::optional<torch::Tensor> push_ptrs);
torch::Tensor moe_forward_balanced_end(torch::Tensor x, torch::Tensor imp, torch::Tensor loc, torch::Tensor tw,
                                       torch::Tensor w13s, torch::Tensor gs13s, torch::Tensor w2s, torch::Tensor gs2s,
                                       torch::Tensor normw1, std::vector<torch::Tensor> bufs, int64_t nt, double eps,
                                       c10::optional<torch::Tensor> pre_norm_w, double pre_eps, bool combine,
                                       c10::optional<torch::Tensor> push_ptrs);
torch::Tensor moe_pull_combine_rows(torch::Tensor ids, torch::Tensor plan, torch::Tensor tw, torch::Tensor normw1,
                                    torch::Tensor peer_ptrs, int64_t rank, double eps, bool pushed);
torch::Tensor ep_balance_plan(torch::Tensor ids, int64_t min_routes, int64_t S);
std::vector<torch::Tensor> ep_balance_remap(torch::Tensor ids, torch::Tensor plan, int64_t rank);
void ep_balance_copy(torch::Tensor plan, torch::Tensor peer_ptrs, int64_t rank, int64_t S, int64_t b13, int64_t b2,
                     torch::Tensor w13s, torch::Tensor w2s, torch::Tensor gs13s, torch::Tensor gs2s, int64_t blocks);
"""
_FUNCTIONS = [
    "moe_forward",
    "moe_forward_balanced_begin",
    "moe_forward_balanced_end",
    "moe_pull_combine_rows",
    "ep_balance_plan",
    "ep_balance_remap",
    "ep_balance_copy",
]


def load_kernels():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        src = os.path.join(os.path.dirname(__file__), "csrc", "w4a16_moe_sm90.cu")
        with open(src) as f:
            cuda_src = f.read()
        _EXT = load_inline(
            name="muse_spark_w4a16_moe_sm90",
            cpp_sources=_CPP_DECL,
            cuda_sources=cuda_src,
            functions=_FUNCTIONS,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False,
        )
    return _EXT


def scales_supported(scales: torch.Tensor) -> bool:
    """E4M3 block scales the register dequantization handles: positive normals."""
    b = scales.view(torch.uint8)
    e = (b >> 3) & 0xF
    return bool(((b & 0x80) == 0).all() and (e >= 1).all() and (b != 0x7F).all())


def layer_supported(
    *,
    capability: Optional[tuple[int, int]],
    num_local_experts: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
) -> bool:
    """Expert-parallel layers of Muse Spark's shape on SM90 (the kernels are built for sm_90a)."""
    if os.environ.get("SGLANG_MUSE_SM90_W4A16_MOE", "1") == "0":
        return False
    if capability is None or tuple(capability) != (9, 0):
        return False
    return (
        num_local_experts == _LOCAL_EXPERTS
        and num_experts > num_local_experts
        and hidden_size == _HIDDEN
        and intermediate_size == _INTERMEDIATE
        and top_k == _TOP_K
    )


# Lossless repack of NVFP4 codes / scales into per-lane MMA fragment order.


def _place_bits(c: torch.Tensor) -> torch.Tensor:
    """c: int64 [..., 8] codes (register r = rb + 2 kh, half h at 2 r + h) -> int32 words."""
    src = (
        (6, 7, 8, 15, 22, 23, 24, 31),
        (28, 29, 30, 5, 12, 13, 14, 21),
        (25, 26, 27, 2, 9, 10, 11, 18),
        (3, 4, 0, 1, 19, 20, 16, 17),
    )
    w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    for r in range(4):
        for h in range(2):
            code = c[..., 2 * r + h]
            for b in range(4):
                w |= ((code >> b) & 1) << src[r][4 * h + b]
    w = torch.where(w >= 2**31, w - 2**32, w)
    return w.to(torch.int32)


def _place_scales(b: torch.Tensor) -> torch.Tensor:
    """b: int64 [..., 2 (rb), 2 (h)] scale bytes -> int32 word (rotated form, read with and_or in the kernels)."""
    b00, b01, b10, b11 = b[..., 0, 0], b[..., 0, 1], b[..., 1, 0], b[..., 1, 1]
    w = (b00 << 4) | (b01 << 20) | ((b10 & 0xF) << 28) | (b10 >> 4) | (b11 << 12)
    w = torch.where(w >= 2**31, w - 2**32, w)
    return w.to(torch.int32)


def _pack_expert(codes: torch.Tensor, sf: torch.Tensor, row_order: torch.Tensor) -> torch.Tensor:
    """codes uint8 [N, K/2], sf e4m3 [N, K/16] of one expert -> uint8 stream
    [tile][stage][sub-step][codes (8 warps x 32 lanes x 16 B) | scales (8 warps x 8 g x 8 B)]."""
    WM, WK, STEPS = _WM, _WK, _STEPS
    N = codes.shape[0]
    K = codes.shape[1] * 2
    TT = N // (WM * 16)
    NSTG = K // (64 * WK * STEPS)
    cb = codes[row_order]
    c = torch.stack(((cb & 0xF), (cb >> 4)), dim=-1).reshape(N, K).to(torch.int64)
    # logical k = 64 chunk(2u + t1, kw) + 32 t0 + 16 h + 8 v + 4 p + 2 j + kh, sub-step 2u + v
    c = c.view(TT, WM, 2, 8, NSTG, STEPS // 2, 2, WK, 2, 2, 2, 2, 2, 2)
    c = c.permute(0, 4, 5, 10, 7, 1, 3, 6, 8, 11, 12, 13, 2, 9)
    c = c.reshape(TT, NSTG, STEPS, 8 * 32 * 4, 8)
    words = _place_bits(c).contiguous().view(torch.uint8).view(TT, NSTG, STEPS, -1)
    sc = sf[row_order].view(torch.uint8).to(torch.int64).view(TT, WM, 2, 8, NSTG, STEPS // 2, 2, WK, 2, 2)
    sc = sc.permute(0, 4, 5, 6, 7, 1, 3, 8, 2, 9)
    swords = _place_scales(sc).contiguous().view(torch.uint8).view(TT, NSTG, STEPS, -1)
    return torch.cat((words, swords), dim=-1).contiguous().reshape(-1)


def _kperm4(col: int, ksc: int = 256, wkc: int = 1) -> int:
    """Logical column -> position in a GEMM whose stages are ksc wide with wkc K-split warps."""
    sw = ksc // 64
    C, l = col >> 6, col & 63
    s_, c = C // sw, C % sw
    stl, kw = c // wkc, c % wkc
    u, t1 = stl >> 1, stl & 1
    t0, h, v, p, jq, kh = l >> 5, (l >> 4) & 1, (l >> 3) & 1, (l >> 2) & 1, (l >> 1) & 1, l & 1
    cp = s_ * sw + (2 * u + v) * wkc + kw
    return 64 * cp + 16 * (2 * p + jq) + 8 * kh + 2 * (2 * t1 + t0) + h


def _row_order_w13() -> torch.Tensor:
    """Each m-tile holds 8 gate rows then the 8 matching up rows; row g of m-tile mt in tile T holds
    channel kperm4^-1(T * 64 + mt * 8 + g), the order GEMM2's 256-wide stages read the intermediate in."""
    inv = [0] * _INTERMEDIATE
    for c in range(_INTERMEDIATE):
        inv[_kperm4(c)] = c
    ch = torch.tensor(inv)
    rows = []
    for j0 in range(0, _INTERMEDIATE, 8):
        rows.append(ch[j0 : j0 + 8])
        rows.append(_INTERMEDIATE + ch[j0 : j0 + 8])
    return torch.cat(rows)


@torch.no_grad()
def pack_experts(
    w13: torch.Tensor, w13_sf: torch.Tensor, w2: torch.Tensor, w2_sf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack [E, 2I, H/2] / [E, H, I/2] NVFP4 codes with their E4M3 scales, one expert at a time."""
    dev = w13.device
    E = w13.shape[0]
    # Codes and scales repack to the same bytes. One output block, allocated before any
    # temporary, so it can take the previous layer's freed checkpoint block whole.
    n13 = w13[0].numel() + w13_sf[0].numel()
    n2 = w2[0].numel() + w2_sf[0].numel()
    flat = torch.empty(E * (n13 + n2), dtype=torch.uint8, device=dev)
    out13 = flat[: E * n13].view(E, n13)
    out2 = flat[E * n13 :].view(E, n2)
    ro13 = _row_order_w13().to(dev)
    ro2 = torch.arange(_HIDDEN, device=dev)
    p13 = _pack_expert(w13[0], w13_sf[0], ro13)
    p2 = _pack_expert(w2[0], w2_sf[0], ro2)
    assert p13.numel() == n13 and p2.numel() == n2
    out13[0].copy_(p13.reshape(-1))
    out2[0].copy_(p2.reshape(-1))
    del p13, p2
    for e in range(1, E):
        out13[e].copy_(_pack_expert(w13[e], w13_sf[e], ro13))
        out2[e].copy_(_pack_expert(w2[e], w2_sf[e], ro2))
    return out13, out2


def _chunk_config(num_tokens: int) -> int:
    """Token-chunk width per expert work item (H200 sweep): 16-token GEMM1 chunks with 8-token
    GEMM2 chunks up to 32 tokens, 32-token chunks up to 160, 64 up to 4096, then 128 (about 5%
    faster than 64 at 8192 and 16384 tokens), and from 12288 tokens 256-token items with one
    dequant per two 128-token wgmma halves (about 7% faster at 16384)."""
    if num_tokens <= 32:
        return 168
    if num_tokens <= 160:
        return 32
    if num_tokens <= 4096:
        return 64
    if num_tokens < 12288:
        return 128
    return 256


def moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13q: torch.Tensor,
    gs13: torch.Tensor,
    w2q: torch.Tensor,
    gs2: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    local_start: int,
    chunk_config: Optional[int] = None,
    pre_norm_weight: Optional[torch.Tensor] = None,
    pre_norm_eps: float = 0.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x is the pooled MoE input; with ``pre_norm_weight`` (BF16 [4096]) the prep kernel applies the
    pre-expert RMSNorm ``bf16(w * x * rsqrt(mean(x^2) + eps))`` itself, as ``F.rms_norm`` computes it.
    ``out`` (BF16 [M, 4096], contiguous) receives the result instead of a new tensor."""
    ext = load_kernels()
    nt = _chunk_config(x.shape[0]) if chunk_config is None else chunk_config
    return ext.moe_forward(
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        w13q,
        gs13,
        w2q,
        gs2,
        norm_weight,
        nt,
        local_start,
        eps,
        pre_norm_weight,
        pre_norm_eps,
        out,
    )


# Expert-parallel load balancing (prefill). Under EP the rank with the most routed rows sets the layer's time.
# Batches of at least BALANCE_MIN_TOKENS tokens move whole experts from the most to the least loaded ranks (every
# rank derives the same plan from the shared top-k ids; csrc/w4a16_moe_sm90.cu): the receiver reads the moved
# expert's packed weights from its owner over NVLink into a scratch slot shared by all layers.
BALANCE_MIN_TOKENS = 8192  # 8xH200 microbenchmark: +17% at 8192 and +14% at 16384 tokens, -2.5% at 4096
_BALANCE_SLOTS = 8  # experts a rank may import per layer
_BALANCE_MIN_ROUTES = 64  # experts with fewer routed rows are not worth their weight copy
_BALANCE_COPY_BLOCKS = 4  # copy CTAs (1024 threads each) per imported expert: the SMs its GEMM1 loses meanwhile
_EP_WORLD = 8
# Row-sharded balanced calls: GEMM2 writes each route's row to the rank that sums it (8xH200: the combine's 0.4 ms of
# NVLink reads per layer of a 16K chunk forward moves under the GEMMs).
_ROUTE_PUSH = True
_IPC_OPENED: dict = {}  # peer allocation handle -> base address mapped in this process
_IPC_HANDLE_BYTES = 64


class _PullPlane:
    """This rank's route outputs (y, ssq) in symmetric memory, and every rank's addresses of them: with them a
    row-sharded balanced call sums each token's routes straight from the ranks that computed them."""

    def __init__(self, group_name, max_tokens: int, device: torch.device):
        import torch.distributed._symmetric_memory as symm_mem

        self.max_tokens = max_tokens
        self.y = symm_mem.empty((max_tokens * 8, 4096), dtype=torch.bfloat16, device=device)
        self.ssq = symm_mem.empty((max_tokens * 8,), dtype=torch.float32, device=device)
        self.y_handle = symm_mem.rendezvous(self.y, group_name)
        self.ssq_handle = symm_mem.rendezvous(self.ssq, group_name)
        # [y x 8 | ssq x 8]
        self.ptrs = torch.tensor(
            [int(a) for a in self.y_handle.buffer_ptrs] + [int(a) for a in self.ssq_handle.buffer_ptrs],
            dtype=torch.int64,
        )


class ExpertBalance:
    """One layer's view of every EP rank's packed experts (CUDA IPC), for the balanced prefill path."""

    _scratch: dict = {}
    _side_streams: dict = {}
    _pull: Optional[_PullPlane] = None  # shared by the layers (one MoE runs at a time)
    _pull_setup_done = False

    def __init__(self, layer, ep_rank: int, peers: list):
        self.rank = ep_rank
        ptrs = peers  # device addresses per rank: (w13, w2, gs13, gs2)
        # [w13 x 8 | w2 x 8 | gs13 x 8 | gs2 x 8]
        self.peer_ptrs = torch.tensor([ptrs[r][k] for k in range(4) for r in range(_EP_WORLD)], dtype=torch.int64)
        self.b13 = layer.sm90_w13.stride(0)
        self.b2 = layer.sm90_w2.stride(0)
        dev = layer.sm90_w13.device
        key = (dev.index, self.b13, self.b2)
        if key not in ExpertBalance._scratch:
            ExpertBalance._scratch[key] = (
                torch.empty((_BALANCE_SLOTS, self.b13), dtype=torch.uint8, device=dev),
                torch.empty((_BALANCE_SLOTS, self.b2), dtype=torch.uint8, device=dev),
                torch.zeros(_LOCAL_EXPERTS, dtype=torch.float32, device=dev),
                torch.zeros(_LOCAL_EXPERTS, dtype=torch.float32, device=dev),
            )
        self.w13s, self.w2s, self.gs13s, self.gs2s = ExpertBalance._scratch[key]
        self._side_stream(dev)  # created before any CUDA graph capture

    @staticmethod
    def _side_stream(device) -> torch.cuda.Stream:
        stream = ExpertBalance._side_streams.get(device.index)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            ExpertBalance._side_streams[device.index] = stream
        return stream

    def forward(self, x, topk_ids, topk_weights, w13q, gs13, w2q, gs2, norm_weight, eps, local_start,
                pre_norm_weight=None, pre_norm_eps=0.0, scatter_rows: bool = False) -> torch.Tensor:
        """The rank's partial expert sum ``[M, 4096]``, or with ``scatter_rows`` (a row-sharded batch whose
        partials the caller would reduce-scatter) and the pull plane, the reduced rows of this rank
        ``[M / 8, 4096]``: every rank takes the same branch."""
        ext = load_kernels()
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        tw = topk_weights.to(torch.float32).contiguous()
        nt = _chunk_config(x.shape[0])
        plan = ext.ep_balance_plan(ids, _BALANCE_MIN_ROUTES, _BALANCE_SLOTS)
        keep, imp, loc = ext.ep_balance_remap(ids, plan, self.rank)
        main = torch.cuda.current_stream()
        side = self._side_stream(x.device)
        # The scratch is shared by the layers: the previous layer's imported GEMMs precede this point on main.
        side.wait_stream(main)
        with torch.cuda.stream(side):
            ext.ep_balance_copy(plan, self.peer_ptrs, self.rank, _BALANCE_SLOTS, self.b13, self.b2,
                                self.w13s, self.w2s, self.gs13s, self.gs2s, _BALANCE_COPY_BLOCKS)
        pull = ExpertBalance._pull if scatter_rows else None
        m = x.shape[0]
        if pull is not None and (m % _EP_WORLD != 0 or m > pull.max_tokens):
            pull = None
        if pull is None:
            bufs = ext.moe_forward_balanced_begin(x, keep, w13q, gs13, w2q, gs2, norm_weight, nt, local_start,
                                                  pre_norm_weight, pre_norm_eps, None, None, None)
            main.wait_stream(side)
            return ext.moe_forward_balanced_end(x, imp, loc, tw, self.w13s, self.gs13s, self.w2s, self.gs2s,
                                                norm_weight, bufs, nt, eps, pre_norm_weight, pre_norm_eps, True, None)
        # Route outputs go to the peer-visible buffers (with the push: each to the rank that sums it); no per-rank
        # combine and no reduce-scatter. The collectives after a combine keep every peer's next writes behind it.
        push = pull.ptrs if _ROUTE_PUSH else None
        bufs = ext.moe_forward_balanced_begin(x, keep, w13q, gs13, w2q, gs2, norm_weight, nt, local_start,
                                              pre_norm_weight, pre_norm_eps, pull.y[: m * 8], pull.ssq[: m * 8], push)
        main.wait_stream(side)
        ext.moe_forward_balanced_end(x, imp, loc, tw, self.w13s, self.gs13s, self.w2s, self.gs2s,
                                     norm_weight, bufs, nt, eps, pre_norm_weight, pre_norm_eps, False, push)
        pull.y_handle.barrier(channel=0)  # every rank's routes are written
        return ext.moe_pull_combine_rows(ids, plan, tw, norm_weight, pull.ptrs, self.rank, eps, push is not None)


def setup_pull_combine(group, max_tokens: int) -> bool:
    """Collective over ``group`` (the TP = EP GroupCoordinator): put every rank's route outputs in symmetric memory
    for the cross-rank pull combine of row-sharded balanced calls. All ranks or none."""
    import torch.distributed as dist

    if ExpertBalance._pull_setup_done:
        return ExpertBalance._pull is not None
    ExpertBalance._pull_setup_done = True
    plane = None
    try:
        if group.world_size == _EP_WORLD and max_tokens >= BALANCE_MIN_TOKENS:
            device = torch.device("cuda", torch.cuda.current_device())
            plane = _PullPlane(group.device_group.group_name, max_tokens, device)
    except Exception as exc:  # any failure keeps every rank on the reduce-scatter path
        logger.warning("Muse SM90 pull combine unavailable: %s", exc)
        plane = None
    flags = [None] * group.world_size
    dist.all_gather_object(flags, plane is not None, group=group.cpu_group)
    if all(flags):
        ExpertBalance._pull = plane
        logger.info("Muse SM90 experts: cross-rank pull combine for row-sharded prefill (%d tokens max)", max_tokens)
    return ExpertBalance._pull is not None


def setup_expert_balance(layer, group, ready: bool = True) -> Optional[ExpertBalance]:
    """Map every EP rank's packed experts of ``layer`` (collective over ``group``, the TP = EP group).

    Every rank calls it for every layer, ``ready`` False where the layer kept Marlin's layout. Returns None, on every
    rank alike, unless all ranks are ready and map their peers: then the layer keeps the unbalanced path.
    """
    import ctypes

    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        CudaRTLibrary,
        cudaIpcMemHandle_t,
    )

    world = dist.get_world_size(group)
    ep_rank = int(layer.local_expert_offset) // _LOCAL_EXPERTS
    own = (layer.sm90_w13, layer.sm90_w2, layer.sm90_gs13, layer.sm90_gs2) if ready else ()
    ok = (
        ready
        and world == _EP_WORLD
        and layer.num_local_experts == _LOCAL_EXPERTS
        and all(t.is_contiguous() for t in own)
        and layer.sm90_w13.stride(0) % 16 == 0
        and layer.sm90_w2.stride(0) % 16 == 0
    )
    handles = None
    try:
        if ok:
            # (IPC handle of the allocation, byte offset of the tensor in it) per tensor
            handles = []
            for t in own:
                info = t.untyped_storage()._share_cuda_()
                raw = bytes(info[1])
                # PyTorch's shareable handle: version byte, type byte ('c': a cudaMalloc segment), cudaIpcMemHandle.
                if len(raw) != 2 + _IPC_HANDLE_BYTES or raw[1:2] != b"c":
                    raise RuntimeError("expert weights are not in a cudaMalloc segment")
                handles.append((raw[2:], int(info[3]) + t.storage_offset() * t.element_size()))
    except Exception as exc:
        logger.warning("Muse SM90 expert balancing unavailable: %s", exc)
        handles = None
    gathered = [None] * world
    dist.all_gather_object(gathered, (ep_rank, handles), group=group)
    peers = [None] * _EP_WORLD
    try:
        lib = CudaRTLibrary()
        for r, h in gathered:
            if h is None:
                raise RuntimeError("a rank cannot share its experts")
            if r == ep_rank:
                peers[r] = [t.data_ptr() for t in own]
                continue
            addrs = []
            for handle_bytes, offset in h:
                base = _IPC_OPENED.get(handle_bytes)
                if base is None:
                    handle = cudaIpcMemHandle_t()
                    n = min(len(handle_bytes), ctypes.sizeof(handle))
                    ctypes.memmove(ctypes.addressof(handle), handle_bytes, n)
                    # Opened in this process's context on its own device: the peer GPU needs no context here.
                    # An allocation is opened once per process (several tensors and layers can share one).
                    base = lib.cudaIpcOpenMemHandle(handle).value
                    _IPC_OPENED[handle_bytes] = base
                addrs.append(base + offset)
            peers[r] = addrs
        ok = ok and all(p is not None for p in peers)
    except Exception as exc:  # any failure keeps every rank on the unbalanced path
        logger.warning("Muse SM90 expert balancing unavailable: %s", exc)
        ok = False
    flags = [None] * world
    dist.all_gather_object(flags, bool(ok), group=group)
    if not all(flags):
        return None
    return ExpertBalance(layer, ep_rank, peers)


__all__ = [
    "layer_supported",
    "scales_supported",
    "pack_experts",
    "load_kernels",
    "moe_forward",
    "BALANCE_MIN_TOKENS",
    "ExpertBalance",
    "setup_expert_balance",
    "setup_pull_combine",
]
