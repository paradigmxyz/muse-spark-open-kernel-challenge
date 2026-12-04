"""Dense large-batch path for Marlin-layout NVFP4 routed experts.

The W4A16 Marlin MoE kernel multiplies at most 64 rows per pass over an expert's
weights, which is the right shape for decode. In a long prefill forward an expert
can receive thousands of rows, and a dense BF16 GEMM over them is about twice as
fast per row. This module runs those experts densely:

1. ``make_block_plan`` sorts the local routes by expert and cuts the rows of every
   expert with enough of them into blocks. The number of blocks is static, so the
   whole path is CUDA-graph capturable; which expert and which rows a block holds
   are tensors, and every kernel returns at once for a block that holds nothing.
2. Per block, ``_dequant_kernel`` expands that expert's 4-bit weights from the
   Marlin layout into one reusable BF16 scratch (skipped when the scratch already
   holds the expert), ``_block_gemm_kernel`` runs the two GEMMs over the block's
   live rows, and two small kernels apply SwiGLU and the post-expert norm with a
   weighted scatter-add into an FP32 accumulator.
3. Routes the blocks do not cover (experts with few rows, anything past the
   static capacity) go through the Marlin kernel on routing tables derived from
   the same sort, and ``_combine_kernel`` adds both parts per token.

Numerics: nothing here is narrower than the Marlin kernel. The weights are exact:
an E2M1 code times its E4M3 block scale has at most six significant bits, so the
BF16 scratch holds every NVFP4 weight value exactly (``_dequant_kernel`` multiplies
in FP32 and the low half of the product is zero). The GEMMs accumulate BF16
products in FP32 on the tensor cores, as the Marlin kernel does, and results are
rounded where the Marlin path rounds them: each GEMM output to BF16, its product
with the BF16 global scale to BF16, SwiGLU to BF16, and the FP32 weighted sum of
the normalized expert outputs to BF16 once.

What differs from the Marlin path is the order of FP32 operations (the sums
inside the GEMMs, the order a token's experts are added, ``x * sigmoid(x)`` for
``x / (1 + exp(-x))``) and two places where this path keeps bits the Marlin kernel
drops. Marlin holds weights and GEMM sums scaled by 2**-119, so a GEMM output
below 2**-7 in magnitude is a BF16 subnormal there and a normal BF16 here. And
Marlin's bit-field decode of a block scale is right for normal E4M3 values only:
a subnormal scale (below 2**-6) decodes to about zero there, where the lookup
table here holds its value.

Marlin layout (``gptq_marlin_repack`` with 4-bit codes, ``marlin_permute_scales``
and ``nvfp4_marlin_process_scales``), for an expert with K inputs and N outputs:

* codes: int32 ``[K/16, N*2]``, tiles of 16 k by 64 n, eight codes per word. For
  tile-local ``(kk, nn)`` the word is ``((nn%16)%8*4 + (kk%8)//2)*4 + nn//16`` and
  the nibble is ``(kk%2)*4 + ((nn%16)//8)*2 + kk//8``.
* scales: one byte per (16 k, n) at ``[K/16, N]``, position
  ``q = (p//4)*4 + (0, 2, 1, 3)[p%4]`` with ``p = 8*(nn%8) + nn//8`` inside each 64 n.
  The byte is bits 14..7 of ``half(scale * 128)``.
* global scale: ``bf16(scale) * 2**119`` for BF16 activations.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

# Rows per dense block: the static extent of one GEMM launch. A launch runs only
# the row tiles its block holds, so the value trades launches against buffers.
DENSE_BLOCK_ROWS = 2048
# An expert goes dense once its rows repay expanding its weights (about 40 us for
# a 4096-wide expert, one Marlin pass over roughly this many rows).
DENSE_MIN_EXPERT_ROWS = 256
# The static block count covers this many local routes per token plus partial
# blocks. Under expert parallelism the mean is top_k / ep_size routes
# per token and a rank holding popular experts sees about twice that; routes past
# the capacity stay on Marlin. Unused blocks cost a few empty launches.
DENSE_ROUTES_PER_TOKEN = 2.0
# Below this many tokens too few experts reach DENSE_MIN_EXPERT_ROWS for the
# block plan to pay for itself.
DENSE_MIN_TOKENS = 2048
# (rows, columns, k) per program of the block GEMM, warps and pipeline stages.
GEMM_TILE = (128, 256, 64, 8, 3)

# Rows per Marlin pass for the routes left to it: its largest block, since a
# left-over group is either short (one pass) or an overflow of many rows.
MARLIN_TAIL_BLOCK_M = 64
# Output columns per program of the dequant kernel, and its warps.
DEQ_BLK, DEQ_WARPS = 1024, 4
_MARLIN_BF16_GLOBAL_SCALE_EXPONENT = 119
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

# Shared by every layer on a device: one forward uses them for one layer at a time.
_LUTS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def dense_block_count(num_tokens: int, num_local: int) -> int:
    """Static number of dense blocks for a forward, 0 when the path does not apply."""
    if num_tokens < DENSE_MIN_TOKENS:
        return 0
    full = math.ceil(DENSE_ROUTES_PER_TOKEN * num_tokens / DENSE_BLOCK_ROWS)
    # One partial block per dense expert; few experts can be dense in a short forward.
    return full + min(num_local, max(4, num_tokens // 512))


def _luts(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(signed E2M1 value by 4-bit code, value of a processed Marlin scale byte)."""
    if device not in _LUTS:
        magnitudes = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32)
        byte = torch.arange(256)
        exponent, mantissa = byte >> 3, (byte & 7).float()
        scale = torch.where(
            exponent > 0,
            (1 + mantissa / 8) * torch.exp2(exponent.float() - 22),
            mantissa / 8 * 2.0**-21,
        )
        _LUTS[device] = (
            torch.cat([magnitudes, -magnitudes]).to(device),
            scale.float().to(device),
        )
    return _LUTS[device]


def _scratch(device: torch.device, shape13: tuple, shape2: tuple):
    key = (device, shape13, shape2)
    if key not in _SCRATCH:
        _SCRATCH[key] = (
            torch.zeros(shape13, dtype=torch.bfloat16, device=device),
            torch.zeros(shape2, dtype=torch.bfloat16, device=device),
        )
    return _SCRATCH[key]


def _pow2_divisor(n: int, limit: int) -> int:
    block = 1
    while block * 2 <= limit and n % (block * 2) == 0:
        block *= 2
    return block


def make_block_plan(
    local_ids: torch.Tensor, block: int, num_blocks: int, min_rows: int, num_local: int
):
    """Assign local routes to dense blocks with static shapes and no host sync.

    ``local_ids`` is ``[T, K]`` with this rank's experts as ``0..num_local-1`` and
    anything else for routes computed elsewhere. Expert e with c_e >= ``min_rows``
    routes gets ``ceil(c_e / block)`` blocks, the last one partial, in expert
    order, until ``num_blocks`` are used. Every local route is then in exactly
    one dense block or in ``tail``.

    Returns ``block_expert`` int64 ``[num_blocks]`` (-1 for an unused block),
    ``block_rows`` int64 ``[num_blocks]`` (live rows, which come first),
    ``row_token`` int64 ``[num_blocks, block]`` (-1 for padding), ``row_route``
    int64 ``[num_blocks, block]`` (flat route index, valid where the token is),
    ``tail`` bool ``[T, K]``, and the sort itself as ``(order, start, counts,
    covered)``: route indices sorted by expert, and per expert the first sorted
    row, the route count and how many of its routes the blocks cover.
    """
    num_tokens, top_k = local_ids.shape
    routes, device = num_tokens * top_k, local_ids.device
    flat = local_ids.reshape(-1)
    # One-byte keys make the stable sort a single radix pass; routes computed
    # elsewhere sort last under the key ``num_local``.
    keys = torch.where(
        (flat >= 0) & (flat < num_local), flat, torch.full_like(flat, num_local)
    ).to(torch.uint8)
    sorted_keys, order = torch.sort(keys, stable=True)
    bounds = torch.arange(num_local + 2, dtype=torch.uint8, device=device)
    start_ext = torch.searchsorted(sorted_keys, bounds)
    counts_ext = start_ext[1:] - start_ext[:-1]
    start_ext = start_ext[:-1]
    counts, start = counts_ext[:num_local], start_ext[:num_local]
    flat = keys.long()
    wanted = torch.div(counts + (block - 1), block, rounding_mode="floor")
    wanted = torch.where(counts >= min_rows, wanted, torch.zeros_like(wanted))
    last = torch.cumsum(wanted, 0)
    first = last - wanted
    index = torch.arange(num_blocks, device=device)
    block_expert = torch.searchsorted(last, index, right=True)
    used = block_expert < num_local
    expert = block_expert.clamp(max=num_local - 1)
    rows = (start[expert] + (index - first[expert]) * block)[:, None]
    rows = rows + torch.arange(block, device=device)[None, :]
    valid = used[:, None] & (rows < (start[expert] + counts[expert])[:, None])
    row_route = order[rows.clamp(max=routes - 1)]
    row_token = torch.where(
        valid,
        torch.div(row_route, top_k, rounding_mode="floor"),
        torch.full_like(row_route, -1),
    )
    granted = torch.minimum((num_blocks - first).clamp(min=0), wanted)
    covered = torch.minimum(counts, granted * block)
    covered_ext = torch.cat([covered, counts_ext[-1:]])
    rank = torch.empty(routes, dtype=torch.int64, device=device)
    rank.scatter_(0, order, torch.arange(routes, device=device))
    tail = (flat < num_local) & (rank - start_ext[flat] >= covered_ext[flat])
    block_expert = torch.where(used, block_expert, torch.full_like(block_expert, -1))
    sort = (order, start, counts, covered)
    block_rows = valid.sum(1)
    tail = tail.view(num_tokens, top_k)
    return block_expert, block_rows, row_token, row_route, tail, sort


def make_tail_tables(sort, routes: int, block_m: int):
    """Marlin routing tables for the routes the dense blocks left.

    Same contract as ``moe_align_block_size``: route ids grouped by expert, each
    group padded to ``block_m`` with the sentinel ``routes``, one expert id per
    block, and ``[padded_count, 0]``. The capacity is static; the count is data.
    """
    order, start, counts, covered = sort
    num_local, device = counts.shape[0], counts.device
    left = counts - covered
    padded = torch.div(left + (block_m - 1), block_m, rounding_mode="floor") * block_m
    last = torch.cumsum(padded, 0)
    first = last - padded
    capacity = (routes + num_local * (block_m - 1) + block_m - 1) // block_m * block_m
    index = torch.arange(capacity, device=device)
    expert = torch.searchsorted(last, index, right=True)
    active = expert < num_local
    expert = expert.clamp(max=num_local - 1)
    offset = index - first[expert]
    row = (start[expert] + covered[expert] + offset).clamp(max=routes - 1)
    sorted_ids = torch.where(
        active & (offset < left[expert]), order[row], torch.full_like(row, routes)
    )
    block_expert = torch.where(active, expert, torch.full_like(expert, -1))
    block_expert = block_expert.view(-1, block_m)[:, 0]
    padded_count = torch.stack([last[-1], torch.zeros_like(last[-1])])
    return (
        sorted_ids.to(torch.int32),
        block_expert.to(torch.int32).contiguous(),
        padded_count.to(torch.int32),
    )


@triton.jit
def _dequant_kernel(
    w_ptr,
    s_ptr,
    expert_ptr,
    held_ptr,
    code_lut_ptr,
    scale_lut_ptr,
    out_ptr,
    KT,
    N: tl.constexpr,
    BLK: tl.constexpr,
):
    """One expert's Marlin-layout codes and scales to BF16 ``[K, N]`` (K-major).

    A program expands the four k rows that share packed words: for word row
    ``c0`` of k tile ``kt`` these are ``kk = b*8 + c0*2 + a`` for a, b in {0, 1}.
    """
    e = tl.load(expert_ptr)
    held = tl.load(held_ptr)
    if e != held and e >= 0:
        pid = tl.program_id(0).to(tl.int64)
        kt = pid // 4
        c0 = pid % 4
        w_base = e * KT * (N * 2) + kt * (N * 2)
        s_base = e * KT * N + kt * N
        for c in tl.static_range(N // BLK):
            n = c * BLK + tl.arange(0, BLK)
            nt = n // 64
            nn = n % 64
            nl = nn % 16
            word = tl.load(w_ptr + w_base + nt * 128 + ((nl % 8) * 4 + c0) * 4 + nn // 16)
            p = 8 * (nn % 8) + nn // 8
            r = p % 4
            q = (p // 4) * 4 + tl.where((r == 1) | (r == 2), 3 - r, r)
            s_byte = tl.load(s_ptr + s_base + nt * 64 + q)
            scale = tl.load(scale_lut_ptr + s_byte.to(tl.int32))
            high_n = (nl // 8).to(tl.int32)
            for a in tl.static_range(2):
                for b in tl.static_range(2):
                    code = (word >> (4 * (a * 4 + high_n * 2 + b))) & 15
                    value = tl.load(code_lut_ptr + code) * scale
                    # The product is exact in BF16: its bits are the FP32 high half.
                    bits = (value.to(tl.int32, bitcast=True) >> 16).to(tl.int16)
                    k = kt * 16 + b * 8 + c0 * 2 + a
                    tl.store(out_ptr + k * N + n, bits)


@triton.jit
def _block_gemm_kernel(
    a_ptr,
    row_ptr,
    rows_ptr,
    b_ptr,
    c_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GATHER: tl.constexpr,
):
    """``c[m] = a[row(m)] @ b`` over a block's live rows; other programs return.

    ``b`` is ``[K, N]``. With ``GATHER`` row m of the block is row ``row_ptr[m]``
    of ``a``; otherwise it is row m. The live rows come first, so an unused block
    costs a launch and a partial block costs its rows.
    """
    rows = tl.load(rows_ptr)
    m0 = tl.program_id(0) * BM
    if m0 < rows:
        om = m0 + tl.arange(0, BM)
        live = om < rows
        on = tl.program_id(1) * BN + tl.arange(0, BN)
        ok = tl.arange(0, BK)
        if GATHER:
            src = tl.load(row_ptr + om, mask=live, other=0)
        else:
            src = om.to(tl.int64)
        a_ptrs = a_ptr + src[:, None] * K + ok[None, :]
        b_ptrs = b_ptr + ok[:, None] * N + on[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for _ in range(0, K // BK):
            a = tl.load(a_ptrs, mask=live[:, None], other=0.0)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK
            b_ptrs += BK * N
        c_ptrs = c_ptr + om[:, None].to(tl.int64) * N + on[None, :]
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=live[:, None])


@triton.jit
def _swiglu_kernel(
    h_ptr, scale_ptr, expert_ptr, rows_ptr, out_ptr, D: tl.constexpr, BLK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    e = tl.load(expert_ptr)
    if row < tl.load(rows_ptr):
        s = tl.load(scale_ptr + e)
        offs = tl.program_id(1) * BLK + tl.arange(0, BLK)
        gate = tl.load(h_ptr + row * 2 * D + offs).to(tl.float32) * s
        gate = gate.to(tl.bfloat16).to(tl.float32)
        up = tl.load(h_ptr + row * 2 * D + D + offs).to(tl.float32) * s
        up = up.to(tl.bfloat16).to(tl.float32)
        out = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
        tl.store(out_ptr + row * D + offs, out)


@triton.jit
def _norm_scatter_kernel(
    y_ptr,
    token_ptr,
    weight_ptr,
    norm_w_ptr,
    scale_ptr,
    expert_ptr,
    acc_ptr,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """acc[token] += weight * rms_norm(bf16(y * scale) * norm_w), one row per program."""
    i = tl.program_id(0).to(tl.int64)
    t = tl.load(token_ptr + i)
    e = tl.load(expert_ptr)
    if t >= 0 and e >= 0:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        v = tl.load(y_ptr + i * H + offs, mask=mask, other=0.0).to(tl.float32)
        v = (v * tl.load(scale_ptr + e)).to(tl.bfloat16).to(tl.float32)
        v = v * tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        gain = tl.load(weight_ptr + i) / tl.sqrt(tl.sum(v * v, axis=0) / H + eps)
        acc = tl.load(acc_ptr + t * H + offs, mask=mask, other=0.0)
        tl.store(acc_ptr + t * H + offs, acc + v * gain, mask=mask)


@triton.jit
def _tail_swiglu_kernel(
    h_ptr,
    ids_ptr,
    count_ptr,
    out_ptr,
    ROUTES,
    D: tl.constexpr,
    BLK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """SwiGLU over the rows a Marlin routing table lists, one table block per program."""
    first = tl.program_id(0) * BLOCK_M
    if first < tl.load(count_ptr):
        for i in range(BLOCK_M):
            row = tl.load(ids_ptr + first + i).to(tl.int64)
            if row < ROUTES:
                for c in tl.static_range(D // BLK):
                    offs = c * BLK + tl.arange(0, BLK)
                    gate = tl.load(h_ptr + row * 2 * D + offs).to(tl.float32)
                    up = tl.load(h_ptr + row * 2 * D + D + offs).to(tl.float32)
                    out = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
                    tl.store(out_ptr + row * D + offs, out)


@triton.jit
def _combine_kernel(
    acc_ptr,
    y_ptr,
    tail_ptr,
    weight_ptr,
    norm_w_ptr,
    out_ptr,
    eps,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """out[t] = acc[t] + sum over t's tail slots of weight * rms_norm(y * norm_w)."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.load(acc_ptr + t * H + offs, mask=mask, other=0.0)
    norm_w = tl.load(norm_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    for slot in tl.static_range(TOPK):
        route = t * TOPK + slot
        live = mask & (tl.load(tail_ptr + route) != 0)
        v = tl.load(y_ptr + route * H + offs, mask=live, other=0.0).to(tl.float32)
        v = v * norm_w
        gain = tl.load(weight_ptr + route) / tl.sqrt(tl.sum(v * v, axis=0) / H + eps)
        acc += v * gain
    tl.store(out_ptr + t * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


class DenseNvfp4Experts:
    """Dense blocks over one layer's Marlin-layout NVFP4 experts.

    Holds references to the layer's packed weights; the BF16 scratch
    (``2 * (K * 2I + I * H)`` bytes) and the lookup tables are shared per device.
    """

    def __init__(
        self,
        w13: torch.Tensor,
        w13_scale: torch.Tensor,
        w13_global_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        w2_global_scale: torch.Tensor,
    ) -> None:
        device = w13.device
        self.num_local = w13.shape[0]
        self.size_k = w13.shape[1] * 16
        self.gemm1_n = w13_scale.shape[2]
        self.inter = w2.shape[1] * 16
        self.size_h = w2_scale.shape[2]
        self.w13, self.w13_scale = w13, w13_scale.view(torch.uint8)
        self.w2, self.w2_scale = w2, w2_scale.view(torch.uint8)
        # As the Marlin kernel takes them, for the routes that stay on it.
        self.marlin13 = (w13, w13_scale, w13_global_scale)
        self.marlin2 = (w2, w2_scale, w2_global_scale)
        undo = 2.0**-_MARLIN_BF16_GLOBAL_SCALE_EXPONENT
        self.scale13 = (w13_global_scale.double() * undo).float().contiguous()
        self.scale2 = (w2_global_scale.double() * undo).float().contiguous()
        self.code_lut, self.scale_lut = _luts(device)
        self.scr13, self.scr2 = _scratch(
            device, (self.size_k, self.gemm1_n), (self.inter, self.size_h)
        )
        self.never = torch.full((1,), -2, dtype=torch.int64, device=device)

    def refresh_scales(self) -> None:
        """Re-derive the per-expert scales in place after experts changed slots."""
        undo = 2.0**-_MARLIN_BF16_GLOBAL_SCALE_EXPONENT
        self.scale13.copy_((self.marlin13[2].double() * undo).float())
        self.scale2.copy_((self.marlin2[2].double() * undo).float())

    @staticmethod
    def supports(layer) -> bool:
        """Shapes and dtypes the kernels above are written for."""
        w13 = getattr(layer, "w13_weight", None)
        w13_scale = getattr(layer, "w13_weight_scale", None)
        w2_scale = getattr(layer, "w2_weight_scale", None)
        if w13 is None or w13_scale is None or w2_scale is None or not w13.is_cuda:
            return False
        if w13.dtype != torch.int32 or w13_scale.dtype != torch.float8_e4m3fn:
            return False
        if layer.w13_weight_scale_2.dtype != torch.bfloat16:
            return False
        gemm1_n, size_h = w13_scale.shape[2], w2_scale.shape[2]
        return (
            w13.shape[0] < 255  # the plan sorts one-byte expert keys
            and w13.shape[2] == gemm1_n * 2
            and gemm1_n == 2 * layer.w2_weight.shape[1] * 16
            and gemm1_n % 128 == 0
            and size_h % 64 == 0
        )

    def _dequant(self, expert: torch.Tensor, held: torch.Tensor) -> None:
        for w, s, out, n in (
            (self.w13, self.w13_scale, self.scr13, self.gemm1_n),
            (self.w2, self.w2_scale, self.scr2, self.size_h),
        ):
            _dequant_kernel[(w.shape[1] * 4,)](
                w,
                s,
                expert,
                held,
                self.code_lut,
                self.scale_lut,
                out.view(torch.int16),
                w.shape[1],
                N=n,
                BLK=_pow2_divisor(n, DEQ_BLK),
                num_warps=DEQ_WARPS,
            )

    def warm_up(self, top_k: int) -> None:
        """Compile the kernels outside any graph capture (all launches are no-ops)."""
        device = self.w13.device
        off = torch.full((1,), -1, dtype=torch.int64, device=device)
        self._dequant(off, self.never)
        x = torch.zeros((1, self.size_k), dtype=torch.bfloat16, device=device)
        ids = torch.full((1, top_k), -1, dtype=torch.int32, device=device)
        weights = torch.zeros((1, top_k), dtype=torch.float32, device=device)
        norm_w = torch.ones(self.size_h, dtype=torch.bfloat16, device=device)
        self.forward(x, ids, weights, norm_w, 1e-8, num_blocks=1)

    def _marlin_tail(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        sort,
        routes: int,
        top_k: int,
        block_m: int,
    ) -> torch.Tensor:
        """Unnormalized expert outputs ``[routes, H]`` of the routes left to Marlin.

        Only the listed rows are written. The tables come from the plan's sort, so
        nothing here scans all routes: with no route left this costs two launches
        that return at once.
        """
        from sgl_kernel.scalar_type import scalar_types

        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace

        device = x.device
        sorted_ids, block_expert, padded_count = make_tail_tables(sort, routes, block_m)
        workspace = marlin_make_workspace(device, max_blocks_per_sm=4)
        # The second GEMM's output reuses the first one's buffer, as in the Marlin path.
        width = max(self.gemm1_n, self.size_h)
        buffer = torch.empty((routes * width,), dtype=x.dtype, device=device)
        h = buffer[: routes * self.gemm1_n].view(routes, self.gemm1_n)
        y = buffer[: routes * self.size_h].view(routes, self.size_h)
        mid = torch.empty((routes, self.inter), dtype=x.dtype, device=device)
        common = dict(
            moe_block_size=block_m,
            mul_topk_weights=False,
            is_ep=True,
            b_q_type=scalar_types.float4_e2m1f,
            is_k_full=True,
            use_atomic_add=False,
            use_fp32_reduce=True,
            is_zp_float=False,
        )
        weights = topk_weights.view(-1, top_k)
        tables = (workspace, sorted_ids, block_expert, padded_count, weights)
        w, scale, global_scale = self.marlin13
        moe_wna16_marlin_gemm(
            x, h, w, None, scale, global_scale, None, None, None, *tables,
            top_k=top_k, size_m=x.shape[0], size_n=self.gemm1_n, size_k=self.size_k,
            **common,
        )  # fmt: skip
        blk = _pow2_divisor(self.inter, 1024)
        _tail_swiglu_kernel[(sorted_ids.shape[0] // block_m,)](
            h, sorted_ids, padded_count, mid, routes,
            D=self.inter, BLK=blk, BLOCK_M=block_m, num_warps=4,
        )  # fmt: skip
        w, scale, global_scale = self.marlin2
        moe_wna16_marlin_gemm(
            mid, y, w, None, scale, global_scale, None, None, None, *tables,
            top_k=1, size_m=routes, size_n=self.size_h, size_k=self.inter,
            **common,
        )  # fmt: skip
        return y

    def forward(
        self,
        x: torch.Tensor,
        local_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        num_blocks: int,
        block: int = DENSE_BLOCK_ROWS,
        min_rows: int = DENSE_MIN_EXPERT_ROWS,
        marlin_block_m: int = MARLIN_TAIL_BLOCK_M,
    ) -> torch.Tensor:
        """Weighted sum of this rank's normalized expert outputs, ``[T, H]``.

        ``local_ids`` is ``[T, K]`` with local experts as ``0..E-1`` and anything
        else for routes computed elsewhere. Dense blocks take what the plan gives
        them; the Marlin kernel takes the rest.
        """
        num_tokens, top_k = local_ids.shape
        device = x.device
        block_expert, block_rows, row_token, row_route, tail, sort = make_block_plan(
            local_ids, block, num_blocks, min_rows, self.num_local
        )
        held = torch.cat([self.never, block_expert[:-1]])
        topk_weights = topk_weights.reshape(-1).float().contiguous()
        row_weight = topk_weights[row_route]
        acc = torch.zeros((num_tokens, self.size_h), dtype=torch.float32, device=device)
        h = torch.empty((block, self.gemm1_n), dtype=x.dtype, device=device)
        mid = torch.empty((block, self.inter), dtype=x.dtype, device=device)
        y = torch.empty((block, self.size_h), dtype=x.dtype, device=device)
        swiglu_blk = _pow2_divisor(self.inter, 1024)
        block_h = triton.next_power_of_2(self.size_h)
        bm, bn, bk, warps, stages = GEMM_TILE
        m_tiles = triton.cdiv(block, bm)
        bn1, bn2 = _pow2_divisor(self.gemm1_n, bn), _pow2_divisor(self.size_h, bn)
        bk1, bk2 = _pow2_divisor(self.size_k, bk), _pow2_divisor(self.inter, bk)
        for j in range(num_blocks):
            expert, rows = block_expert[j : j + 1], block_rows[j : j + 1]
            self._dequant(expert, held[j : j + 1])
            _block_gemm_kernel[(m_tiles, self.gemm1_n // bn1)](
                x, row_token[j], rows, self.scr13, h,
                N=self.gemm1_n, K=self.size_k, BM=bm, BN=bn1, BK=bk1, GATHER=True,
                num_warps=warps, num_stages=stages,
            )  # fmt: skip
            _swiglu_kernel[(block, self.inter // swiglu_blk)](
                h, self.scale13, expert, rows, mid,
                D=self.inter, BLK=swiglu_blk, num_warps=4,
            )  # fmt: skip
            _block_gemm_kernel[(m_tiles, self.size_h // bn2)](
                mid, row_token[j], rows, self.scr2, y,
                N=self.size_h, K=self.inter, BM=bm, BN=bn2, BK=bk2, GATHER=False,
                num_warps=warps, num_stages=stages,
            )  # fmt: skip
            _norm_scatter_kernel[(block,)](
                y,
                row_token[j],
                row_weight[j],
                norm_weight,
                self.scale2,
                expert,
                acc,
                eps,
                H=self.size_h,
                BLOCK_H=block_h,
                num_warps=8 if block_h >= 4096 else 4,
            )
        routes = num_tokens * top_k
        y = self._marlin_tail(x, topk_weights, sort, routes, top_k, marlin_block_m)
        out = torch.empty((num_tokens, self.size_h), dtype=x.dtype, device=device)
        _combine_kernel[(num_tokens,)](
            acc,
            y,
            tail.to(torch.int8),
            topk_weights,
            norm_weight,
            out,
            eps,
            TOPK=top_k,
            H=self.size_h,
            BLOCK_H=block_h,
            num_warps=8 if block_h >= 4096 else 4,
        )
        return out


def build_dense_experts(layer) -> Optional[DenseNvfp4Experts]:
    """The dense path for a prepared Marlin NVFP4 MoE layer, or None if unsupported."""
    if not DenseNvfp4Experts.supports(layer):
        return None
    dense = DenseNvfp4Experts(
        layer.w13_weight.data,
        layer.w13_weight_scale.data,
        layer.w13_weight_scale_2.data,
        layer.w2_weight.data,
        layer.w2_weight_scale.data,
        layer.w2_weight_scale_2.data,
    )
    dense.warm_up(layer.top_k)
    return dense


__all__ = [
    "DENSE_MIN_TOKENS",
    "DenseNvfp4Experts",
    "build_dense_experts",
    "dense_block_count",
    "make_block_plan",
]
