"""Grouped NVFP4 routed experts for Muse Spark on Hopper: weight repack at load and the per-call forward.

The kernels are specialized to one EP rank holding 32 local experts with top-8 routing and hidden = intermediate = 4096
(Muse Spark Open: 256 experts at EP8). Any other configuration keeps the Marlin path; see grouped_moe_supported. The checkpoint's NVFP4 tensors (E2M1 codes, FP8 E4M3 block scales of 16, FP32
global scale per expert) are repacked once into the kernels' tile layout and replace the checkpoint tensors, so the
rank keeps a single copy of its experts. The forward matches MuseSpark1xFp4Experts._forward_marlin:
pre-expert RMSNorm, gate/up GEMM, silu(gate) * up, down GEMM, post-expert RMSNorm (weight first) per route, and
the routing-weighted sum, with zeros for tokens that have no local route.

Kernels: keell0renz/muse-open-kernel-challenge (Apache-2.0), see grouped_moe_kernels.cuh.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Tuple

import os

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
KS = 64  # k-stages of 64 elements (K = 4096)
WBLK = 4608  # bytes per (128-row tile, k-stage): 4096 code bytes + 512 scale bytes
MIN_TILE_ROWS = 32
TILE_SLACK = 64
MAX_PADDED_ROWS_PER_EXPERT = 256
FINE_MIN_T = 512  # from this token count, remainder tiles round to 32 rows
ORDER = 1  # tile order of the plan
SMEM = 227 * 1024
CTL_HEADER = 98  # counts | offsets | rows | ntiles | work counter (see grouped_moe.cuh)
ROUTE_BLOCK = 128  # RT_TOK in grouped_moe.cuh
_SINGLE_PASS_ROUTE = os.environ.get("SGLANG_MUSE_ROUTE_SINGLE_PASS", "1") != "0"

# Nibble slot i -> bit positions of (m0, m1, m2, sign) in the 32-bit word the kernel's convert8 reads.
_CODE_POS = {3: (6, 7, 8, 15), 7: (22, 23, 24, 31), 2: (2, 3, 4, 11), 6: (18, 19, 20, 27),
             1: (28, 29, 30, 5), 5: (12, 13, 14, 21), 0: (0, 1, 26, 9), 4: (16, 17, 10, 25)}


@cache_once
def _jit_module(fast_scales: bool) -> Module:
    mod = load_jit(
        "muse_spark_grouped_moe",
        str(int(fast_scales)),
        cuda_files=["muse_spark/grouped_moe.cuh"],
        cuda_wrappers=[("forward", "MuseSparkGroupedMoe::forward"), ("set_smem", "MuseSparkGroupedMoe::set_smem")],
        extra_cuda_cflags=["--use_fast_math"] + ([] if fast_scales else ["-DMOE_FAST_SCALE=0"]),
    )
    mod.set_smem(SMEM)
    return mod


def grouped_moe_supported(
    num_experts: int, num_local_experts: int, local_expert_offset: int, top_k: int, hidden: int, intermediate: int
) -> bool:
    """Whether this layer matches the kernels' compile-time specialization; callers fall back to Marlin otherwise.

    The local expert count comes from the model config (experts / EP size) and must equal the kernels' 32, with
    experts split evenly across EP ranks so that global id - local_expert_offset indexes this rank's experts.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    return (
        num_local_experts == LOCAL_EXPERTS
        and num_experts % num_local_experts == 0
        and local_expert_offset % num_local_experts == 0
        and 0 <= local_expert_offset < num_experts
        and top_k == TOP_K
        and hidden == HIDDEN
        and intermediate == HIDDEN
    )


def fast_scales_ok(*scales: torch.Tensor) -> bool:
    """The fast block-scale decode is exact only for positive normal E4M3 scales (bytes 0x08..0x7E)."""
    return all(bool(((s.view(torch.uint8) >= 0x08) & (s.view(torch.uint8) <= 0x7E)).all()) for s in scales)


def expert_fast_scales_ok(*scales: torch.Tensor) -> list:
    """``fast_scales_ok`` per expert: scales are ``[E, ...]``; returns E bools."""
    ok = None
    for s in scales:
        u8 = s.view(torch.uint8)
        e_ok = ((u8 >= 0x08) & (u8 <= 0x7E)).flatten(1).all(1)
        ok = e_ok if ok is None else ok & e_ok
    return [bool(v) for v in ok.tolist()]


def _codes(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] -> uint8 codes [..., K] (element 2i = low nibble)."""
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def repack(w: torch.Tensor, sf: torch.Tensor, gated: bool) -> torch.Tensor:
    """w: uint8 [E, N, 2048]; sf: e4m3 [E, N, 256] -> uint8 [E, N/128, KS, WBLK]. Bit and byte permutations only.

    gated: N = 2 * 4096 rows of [gate; up]; each 128-row tile holds 64 gate rows and the matching 64 up rows.
    """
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
    shifts = torch.tensor([3, 7, 1, 5, 2, 6, 0, 4], dtype=torch.int32, device=dev)
    pos = torch.tensor([_CODE_POS[int(i)] for i in shifts.tolist()], dtype=torch.int64, device=dev)  # [8, 4]
    for e in range(E):  # one expert at a time keeps the int64 temporaries small
        c = _codes(w[e][perm]).to(torch.int32)  # [N, 4096]
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b] -> [nt, ks, wg, w, g, t, j, half, hk, b]
        c = c.view(n_tiles, 2, 4, 2, 8, KS, 4, 2, 4, 2)
        c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(n_tiles, KS, 2, 4, 8, 4, 4, 8)
        cb = (c.to(torch.int64).unsqueeze(-1) >> torch.arange(4, device=dev)) & 1  # [..., 8, 4]
        words = (cb << pos).sum((-1, -2)) & 0xFFFFFFFF
        wbytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], dim=-1).to(torch.uint8)
        out[e, :, :, :4096] = wbytes.reshape(n_tiles, KS, 4096)
        s = sf_u8[e][perm].view(n_tiles, 2, 4, 2, 8, KS, 4)  # rows [nt, wg, w, half, g]; cols [ks, j]
        out[e, :, :, 4096:] = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, KS, 512)
    return out


def norm_weight_for_kernel(effective: torch.Tensor) -> torch.Tensor:
    """The kernels apply a norm weight as 1 + w in FP32. Stock applies the BF16 effective weight (w + gain center,
    rounded to BF16). Returning bf16(effective) - 1 makes the kernel's 1 + w equal stock's weight exactly: for
    |w| < 1 the difference is a multiple of 2^-7 or finer and representable in BF16."""
    return (effective.to(torch.bfloat16).float() - 1.0).to(torch.bfloat16).contiguous()


def _max_tiles(T: int) -> int:
    return T * TOP_K // MIN_TILE_ROWS + TILE_SLACK


def grouped_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13r: torch.Tensor,
    w2r: torch.Tensor,
    gs13: torch.Tensor,
    gs2: torch.Tensor,
    pre_w: torch.Tensor,
    post_w: torch.Tensor,
    local_start: int,
    fast_scales: bool = True,
    out: torch.Tensor | None = None,
    route_owners: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [T, 4096] bf16 (before the pre-expert norm); topk_ids [T, 8] global ids; topk_weights [T, 8].
    Returns this rank's expert output [T, 4096] bf16. No host synchronization (CUDA-graph capturable).

    out: optional contiguous [T, 4096] bf16 destination (returned). route_owners: optional contiguous uint8 [T] that
    receives, per token, bit r set iff one of its routes has global id // 32 == r. Rows of the output whose token has
    no local route are exactly +0.0, so with 256 experts split evenly over 8 EP ranks bit r clear means rank r's row
    for that token is +0.0."""
    T = x.shape[0]
    dev = x.device
    if out is None:
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    if T == 0:
        return out
    if route_owners is None:
        route_owners = torch.empty((T,), dtype=torch.uint8, device=dev)
    mt = _max_tiles(T)
    rows = T * TOP_K + LOCAL_EXPERTS * MAX_PADDED_ROWS_PER_EXPERT
    # One routing block: the rank kernel writes the counts and zeroes the rest of ictl itself.
    single = 1 if T <= ROUTE_BLOCK and _SINGLE_PASS_ROUTE else 0
    ictl = (torch.empty if single else torch.zeros)(
        (CTL_HEADER + mt,), dtype=torch.int32, device=dev
    )
    tiles = torch.empty((mt, 4), dtype=torch.int32, device=dev)
    lid = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    pos = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    rrow = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    xt = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
    y = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=dev)
    fine = 1 if T >= FINE_MIN_T else 0
    rscr = torch.empty((2 * 32 * ((T + 127) // 128),), dtype=torch.int32, device=dev)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    _jit_module(fast_scales).forward(
        x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_weights.to(torch.float32).contiguous(),
        w13r, w2r, gs13, gs2, pre_w, post_w, lid, pos, ictl, rscr, tiles, xt, inter, y, rrow, out, route_owners,
        int(local_start), ORDER | (fine << 8), (fine << 8) | (single << 9), nsm, SMEM,
    )
    return out
