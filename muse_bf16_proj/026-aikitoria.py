# okc: problem=muse_bf16_proj
# Native source below: a "// name" line opens each part, a section label of this one file, not a file to open.
"""Dense projections for Muse Spark Open (H200, sm_90a): one kernel per call, picked per (layer, m).

Which m a kernel of this file runs (_ROUTE, then _NEARBY through _bucket and _NEARBY_MIN_TOKENS), n as the layer's:

  layer      this file's kernels               general path
  qkv_gate   1..16, 19..32, 112..128           17, 18, 33..111, 129..256
  o          1..8, 16..32, 113..128, 240..256  9..15, 33..112, 129..239
  pooler     1..32, 48..64, 112..128           33..47, 65..111, 129..256
  unpooler   1..32, 48..64, 113..128           33..47, 65..112, 129..256
  router     1..256                            none

m above 256, any other n and a non-contiguous x also take the general path, which ends in cuBLAS as SGLang does: pinned
cuBLASLt algorithms for qkv / pooler / unpooler m = 256, cuBLAS on a K-major unpooler copy for m 33..255, F.linear
otherwise, SGLang's hi + lo mm pair for the router. Those m run at cuBLAS speed. A wide tile kernel zero-fills the x rows
past m, and more than 16 zero rows lose to cuBLAS, so each wide bucket starts up to 16 below its tile (_bucket), and the
speed steps at that edge: pooler is cuBLAS at m 111 and this file's kernel at m 112.

"packed12" below is the lossless 12-bit weight format: sign, a 3-bit exponent offset and the low byte, with escape
corrections from the original bits for the weights outside the offset's window (the _packed12_ packers). Other terms:
split-K, a K range per CTA or warp with the partial sums combined at the end; mma / wgmma, the tensor-core multiply of one
warp / one 128-thread warpgroup; TMA ring, a shared-memory ring of stages refilled by tensor-map copies; a bucket, the m
that one kernel's tile serves.

Kernels (operating models in their headers):
- m = 1: packed12 GEMV (o, pooler, the unpooler's 1024-row slice), the form with its escape work inline (qkv), FP32 GEMV
  router on the FP32 router weights as given.
- m 2..16: small-m GEMV, register-direct on packed12 units (qkv m 8; o m 2..8, 16; pooler m 2..16; unpooler m 8..16);
  RouterBurst (router m 8, 16).
- m 2..32: skinny GEMM, a TMA ring on packed12 weights (qkv m 2..7, 9..16, 19..31; o and pooler m 17..32; unpooler m 2..7,
  17..31), separate-ring skinny GEMM (qkv / unpooler m 32), cluster-split router (router m 2..7, 9..15, 17..32).
- m 33..256: split-K qkv GEMM (qkv m 112..128), o projection (o m 113..128, 240..256), packed12 wgmma GEMM (pooler m 112..128,
  unpooler m 113..128, and a 64-token tile for pooler / unpooler m 48..64), reduce-add router (router m 33..256).
A dropped route (see the self-check at the end) falls to its bucket's route if it has one, else to the general path.
"""

# Accuracy and determinism of this file.
#
# Allowed by a published rule or an organizer answer, quoted:
# - Router weights as a BF16 hi + lo pair with FP32 accumulation ("its FP32 weights can run as a BF16 hi + lo pair with
#   FP32 accumulation at any batch size, as SGLang does above 8 tokens"), at every m but 1: RouterBurst, cluster-split and
#   reduce-add routers, general path. hi + lo matches the FP32 weight to about 16 significant bits. m = 1 uses the FP32
#   weights (the general path's hi + lo pair if the self-check drops that route).
# - Split-K partial sums rounded to BF16 before they are combined ("Partial sums (split-K, split-KV) can be held in BF16 or
#   FP16 before they're combined"): split-K qkv GEMM (qkv m 112..128), packed12 wgmma GEMM with its cluster split (pooler
#   m 48..64 and 112..128), separate-ring skinny GEMM K warps (qkv / unpooler m 32). Worst whole-output error measured
#   2.9e-3 against the 1e-2 bound, worst row 3.0e-3 against 5e-2: 10 calls each of the generator's normal and outliers
#   inputs at qkv m 32, 112, 120, 127, 128, pooler m 48, 64, 112, 120, 128 and unpooler m 32, every probe row exact. Their
#   partials are FP32 values rounded to BF16 and added back in FP32. An x row with a single nonzero entry is exact when that
#   entry is a power of two (short of the far-below-window escape below); another value keeps a partial's rounding on an
#   escaped weight. Every other reduction of this file's kernels is FP32; on the general path the library picks (the pins
#   run split-K 1).
# - Weights repacked losslessly ("You can repack the weights and compress them losslessly"): packed12 planes, units, tiles
#   and pages, with escapes corrected from the original bits and rows permuted for escape balance on qkv; pre-swizzled o
#   tiles; RouterBurst's planes and the tiled image of router hi + lo; K-major copies on the general path. Several layouts
#   by shape: "... may prepare keep several lossless layouts of the same weights at once, each used for different shapes
#   (e.g. one for small batches, one for large)?", the third question of a message answered in #muse-open-kernel-challenge
#   on Slack, Nov 4: "Yes, yes, and yes for the kernels challenges". A weight set a layout cannot hold drops that route.
# - Run-to-run differences from merge order, answered in #muse-open-kernel-challenge on Slack, Nov 3: "run-to-run
#   nondeterminism as fine as long as calls are within the tolerances". The reduce-add router (m 33..256) adds its partial
#   tiles into out with atomic FP32 adds in arrival order, so an output can differ between runs by FP32 add rounding, and
#   near-tied logits can then pick a different expert. This file's other kernels sum in a fixed order.
#
# Our reading, stated by no rule or answer:
# - FP32 accumulation in each kernel's own order: K warps and ranks sum separately, K is permuted inside a unit, hi and lo
#   accumulate apart, escape corrections are summed apart from the main sum. The rules name no order; the sums stay FP32.
# - An escape more than 16 binades (powers of two, the BF16 exponent's steps) outside the packed12 window: the table holds
#   its exact bits, but the GEMV and skinny GEMM correction, w_true - w_decoded in FP32, rounds by half an FP32 ulp of the
#   larger of the two. Above the window that is an ordinary FP32 rounding of the weight. Below it the error is about 2^-24
#   of w_decoded, and a weight about 25 binades or more below the window contributes nothing here: the difference rounds to
#   exactly -w_decoded, where a direct FP32 sum with a small partial would have kept it. We read that as FP32 accumulation
#   rounding, not as a changed weight. The small-m GEMV and packed12 wgmma GEMM do not form this difference, and split-K
#   qkv and the o projection have no escapes.
#
# Failure paths, none of which returns a wrong output: every wait but the reduce-add clear is unbounded, so a protocol bug
# hangs the stream until the caller's timeout. The reduce-add clear traps after 2 s if a CTA is not resident. A launch error
# is reported; any other failed CUDA setup call aborts the process (OKC_CUDA_CHECK).

from typing import TypedDict

import torch

# Extension building.
import concurrent.futures as _extension_futures

from torch.utils.cpp_extension import load_inline as _extension_load_inline

_extension_SM90A = "-gencode=arch=compute_90a,code=sm_90a"
# Host symbols of CUDA translation units stay private to their .so: an extern template's function-local static is
# STB_GNU_UNIQUE otherwise, one copy for every extension in the process, and a second module that builds the same
# launcher skips its once-only setup. Host-only flag: device code is unaffected.
_extension_HIDDEN = "-Xcompiler=-fvisibility=hidden"
# load_inline keywords of a translation unit that includes no torch header (raw-pointer entry points)
_extension_TORCH_FREE = {"no_implicit_headers": True, "with_pytorch_error_handling": False}
# load_inline keywords of a host-only cuBLASLt binding (g++, linked against cuBLASLt)
_extension_CUBLASLT = {
    "extra_cflags": ["-O3", "-std=c++20"],
    "extra_ldflags": ["-lcublasLt"],
    "with_cuda": True,
    **_extension_TORCH_FREE,
}


def _extension_build(name, cpp, cuda=None, functions=None, nvcc=("-O3", _extension_SM90A), **kw):
    """One extension. `cpp` holds the declarations / bindings (g++), `cuda` the device code (nvcc with `nvcc` flags,
    which decide the generated code and so stay the caller's choice); any other load_inline keyword passes through.
    """
    if cuda:
        kw["cuda_sources"] = cuda
        kw["extra_cuda_cflags"] = [*nvcc, _extension_HIDDEN]

    # The g++ binding TUs include the same shared headers (inline launchers with function-local statics), so they are
    # hidden too; pybind11's module entry point is explicitly exported and stays visible.
    kw["extra_cflags"] = [*kw.get("extra_cflags", ()), "-fvisibility=hidden"]

    return _extension_load_inline(name=name, cpp_sources=cpp, functions=functions, verbose=False, **kw)


def _extension_build_all(problem, jobs):
    """{key: build callable taking the extension name} -> {key: module}, all built concurrently (each nvcc / g++ is
    its own process, so threads overlap them); called once at import, so no extension compiles later. The extension of
    `key` is named f"{problem}_{key}"."""
    with _extension_futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {key: pool.submit(job, f"{problem}_{key}") for key, job in jobs.items()}
        return {key: future.result() for key, future in futures.items()}


def _layer_router_hilo(router):
    """fp32 router [E, H] -> BF16 (hi, lo), hi + lo = router to about 16 significant bits, the split SGLang uses above
    8 tokens (a GEMM on both halves with fp32 accumulation gives the logits to that precision)."""
    exact = router.float()
    hi = exact.to(torch.bfloat16)
    lo = (exact - hi.float()).to(torch.bfloat16)
    return hi, lo


# packed12: lossless 12-bit packing of BF16 weights for the dense kernels.
#
# The format: a BF16 weight keeps its sign and low byte (the exponent's lowest bit and
# the mantissa). Its other 7 exponent bits become a 3-bit offset into the matrix's best
# window of 8 values, the one that covers the most weights; sign + offset is a 4-bit
# code. A weight outside the window is an "escape": it decodes to a wrong value with
# the exponent clamped into the window (a packer may store offset 0 instead), and
# every kernel corrects it from a side table its packer builds. _packed12_fields is the
# field split and window search of every 12-bit packer. The side table holds the weight
# exactly; _packed12_correctable says what a kernel's FP32 correction does with it.
#
# Skinny GEMM layout (gemm/skinny_gemm_combined_ring.cuh and its separate-ring form):
# mma.m16n8k16 B-fragment tile-units (8 rows x 64 k: 512 B low bytes, lane-major, then
# 256 B of 4-bit codes), stage-major per launch geometry, and a per-CTA escape table
# int2 [table_rows] (entry 0 = (count, row-map offset); entries ((row_local << 16) | k,
# the original BF16 bits); the kernel forms the correction w - decode(w) itself).
# The steps are _skinny_gemm_compress, _skinny_gemm_table and _skinny_gemm_stream.

_packed12_WINDOW = 8  # exponents per window (3-bit offsets)
_packed12_EXPONENT_VALUES = 128  # distinct values of BF16 exponent bits 7..1
# skinny GEMM and GEMV packers: a matrix with more than 1 / 200 escapes is not packed (the caller falls back); the small-m
# GEMV and packed12 wgmma GEMM packers refuse at their own escape capacity instead
_packed12_MAX_ESCAPE_DENOMINATOR = 200
_packed12_BASE4_REPLICATE = 0x01010101  # the window base replicated into 4 bytes (the kernels' byte-wise add)


def _packed12_fields(w):
    """BF16 w (any shape) -> (bits, sign, low, base, offset, code, is_escape): the int32 bits (0..0xFFFF), sign bit, low byte,
    the matrix's window base (the first _packed12_WINDOW-wide window of exponent bits 7..1 covering the most weights, so the
    fewest become escapes), the exponent's offset into the window (clamped to 0..7 for escapes), the 4-bit code
    (sign << 3) | offset, and the escape mask (exponent outside the window)."""
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    high_byte = bits >> 8
    exponent_bits = high_byte & 0x7F
    sign = high_byte >> 7
    hist = torch.bincount(exponent_bits.flatten(), minlength=_packed12_EXPONENT_VALUES)
    base = int(hist.unfold(0, _packed12_WINDOW, 1).sum(1).argmax())
    offset = (exponent_bits - base).clamp(0, _packed12_WINDOW - 1)
    return (
        bits,
        sign,
        bits & 0xFF,
        base,
        offset,
        (sign << 3) | offset,
        (exponent_bits < base) | (exponent_bits > base + _packed12_WINDOW - 1),
    )


def _packed12_decoded(sign, low, base, offset):
    """The FP32 value a 12-bit weight decodes to (an escape's is wrong: the kernels correct it)."""
    return ((((sign << 7) | (base + offset)) << 8) | low).to(torch.int16).view(torch.bfloat16).float()


def _packed12_correctable(decoded, exact):
    """Whether the kernels' FP32 correction exact - decoded can stand for these escapes. The difference is exact while the
    exponents are at most 16 apart. Further apart it rounds by half an FP32 ulp of the larger of the two, a limit of the
    difference's own ulp that no second table entry gets past. Above the window it still sums back to the weight. Below the
    window it may not: about 25 binades down the difference is exactly -decoded and the weight contributes nothing. Anything
    else that does not sum back (a NaN weight) refuses the packing."""
    return bool((((decoded + (exact - decoded)) == exact) | (exact.abs() < decoded.abs())).all())


def _skinny_gemm_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)  # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def _skinny_gemm_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] + escapes (row, k, original
    BF16 bits). None if W has too many escapes or one _packed12_correctable refuses."""
    n, k = w.shape
    tile_units = _skinny_gemm_tileunits(w)
    bits, sign, low, base, offset, code, is_escape = _packed12_fields(tile_units)
    if int(is_escape.sum()) > n * k // _packed12_MAX_ESCAPE_DENOMINATOR:
        return None
    tiles, units = n // 8, k // 64
    code_bytes = code.to(torch.uint8)
    first_half = code_bytes[..., 0:4] | (code_bytes[..., 4:8] << 4)
    second_half = code_bytes[..., 8:12] | (code_bytes[..., 12:16] << 4)
    codes = torch.cat([first_half, second_half], dim=-1)  # [tiles, units, 32, 8]
    packed = torch.cat(
        [low.to(torch.uint8).reshape(tiles, units, 512), codes.reshape(tiles, units, 256)], dim=-1
    ).contiguous()
    idx = is_escape.nonzero()  # [E, 4]: tile, unit, lane, value
    decoded = _packed12_decoded(sign[is_escape], low[is_escape], base, offset[is_escape])
    if not _packed12_correctable(decoded, tile_units[is_escape].float()):
        return None
    lane, value = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (value >> 2) + 8 * ((value >> 1) & 1) + 2 * (lane & 3) + (value & 1)
    return {
        "packed": packed,
        "base_bytes": base * _packed12_BASE4_REPLICATE,
        "rows": rows,
        "cols": cols,
        "escape_bits": bits[is_escape],
    }


def _skinny_gemm_stream(tile_unit_bytes, n_rows, rows_per_cta, n_tiles, row_warps, k_warps, units_per_warp):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_rows rows."""
    dev = tile_unit_bytes.device
    units = tile_unit_bytes.shape[1]
    units_per_stage = k_warps * units_per_warp
    index_range = lambda v: torch.arange(v, device=dev)
    stage = index_range(units // units_per_stage).view(-1, 1, 1, 1, 1)
    cta = index_range(n_rows // rows_per_cta).view(1, -1, 1, 1, 1)
    warp = index_range(row_warps * k_warps).view(1, 1, -1, 1, 1)
    warp_unit = index_range(units_per_warp).view(1, 1, 1, -1, 1)
    tile_in_warp = index_range(n_tiles).view(1, 1, 1, 1, -1)
    tile = cta * (rows_per_cta // 8) + (warp // k_warps) * n_tiles + tile_in_warp
    unit = stage * units_per_stage + (warp % k_warps) * units_per_warp + warp_unit
    return tile_unit_bytes[tile, unit].contiguous()


def _skinny_gemm_balance_perm(w, n_rows, rows_per_cta):
    """Row order for skinny GEMM blocks of rows_per_cta rows over the first n_rows rows of w: rows sorted by escape count
    and snake-dealt, so every block holds ~the same number of escapes (the escape warps' work sets the CTA tail).
    perm[p] = original row."""
    row_escapes = _packed12_fields(w[:n_rows])[-1].sum(1)
    # 4-row groups are dealt (keeps 4-column output groups contiguous: vector stores in the epilogue)
    group_rows = 4
    group_escapes = row_escapes.view(n_rows // group_rows, group_rows).sum(1)
    order = torch.argsort(group_escapes, descending=True, stable=True)
    groups_per_block = rows_per_cta // group_rows  # groups per block
    n_blocks = n_rows // rows_per_cta
    i = torch.arange(n_rows // group_rows, device=w.device)
    deal_round, pos = i // n_blocks, i % n_blocks
    block = torch.where(deal_round % 2 == 0, pos, n_blocks - 1 - pos)
    group_order = torch.empty(n_rows // group_rows, dtype=torch.long, device=w.device)
    group_order[block * groups_per_block + deal_round] = order
    return (
        group_order.view(-1, 1) * group_rows + torch.arange(group_rows, device=w.device).view(1, group_rows)
    ).reshape(-1)


def _skinny_gemm_table_add_perm(table, table_rows, perm, rows_per_cta):
    """Append each CTA's row map (rows_per_cta int32 output columns) after its escapes; entry 0 .y = the map's int2 offset."""
    n_ctas = table.shape[0]
    rows_with_map = table_rows + rows_per_cta // 2
    rows_with_map += rows_with_map % 2
    out = torch.zeros(n_ctas, rows_with_map, 2, dtype=torch.int32, device=table.device)
    out[:, :table_rows] = table
    out[:, table_rows : table_rows + rows_per_cta // 2] = perm.to(torch.int32).view(
        n_ctas, rows_per_cta // 2, 2
    )
    out[:, 0, 1] = table_rows
    return out.contiguous(), rows_with_map


def _skinny_gemm_table(compressed, n_rows, rows_per_cta):
    """Per-CTA escape table int2 [n_ctas][table_rows]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped
    weight's original BF16 bits), per CTA in k order (the kernel walks K once)."""
    dev = compressed["rows"].device
    rows, cols, escape_bits = compressed["rows"], compressed["cols"], compressed["escape_bits"]
    keep = rows < n_rows
    rows, cols, escape_bits = rows[keep], cols[keep], escape_bits[keep]
    n_ctas = n_rows // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=n_ctas)
    table_rows = int(counts.max().item()) + 1 if rows.numel() else 1
    table_rows += table_rows % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, escape_bits = cta[order], rows[order], cols[order], escape_bits[order]
    start = torch.zeros(n_ctas + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    table = torch.zeros(n_ctas, table_rows, 2, dtype=torch.int32, device=dev)
    table[:, 0, 0] = counts.to(torch.int32)
    table[cta, slot, 0] = (((rows % rows_per_cta) << 16) | cols).to(torch.int32)
    table[cta, slot, 1] = escape_bits.to(torch.int32)
    return table.contiguous(), table_rows


def _skinny_gemm_pack(w, n_rows, rows_per_cta, n_tiles, row_warps, k_warps, units_per_warp, balance):
    """The skinny GEMM / separate-ring skinny GEMM weights of the first n_rows rows of w for one launch geometry
    (rows_per_cta rows per CTA, n_tiles tiles per warp, row_warps warp rows, k_warps K-split warps, units_per_warp units per
    warp; balance: rows permuted for escape balance, the table carries the row map): {"weights": stage-major stream,
    "table": escape table, "table_rows", "base_bytes"}, or None if w does not compress."""
    perm = compressed = None
    if balance:
        perm = _skinny_gemm_balance_perm(w, n_rows, rows_per_cta)
        compressed = _skinny_gemm_compress(w[:n_rows][perm].contiguous())
        if compressed is None:
            perm = None
    if perm is None:
        compressed = _skinny_gemm_compress(w.contiguous())
    if compressed is None:
        return None
    table, table_rows = _skinny_gemm_table(compressed, n_rows, rows_per_cta)
    if perm is not None:
        table, table_rows = _skinny_gemm_table_add_perm(table, table_rows, perm, rows_per_cta)
    return {
        "weights": _skinny_gemm_stream(
            compressed["packed"], n_rows, rows_per_cta, n_tiles, row_warps, k_warps, units_per_warp
        ),
        "table": table,
        "table_rows": int(table_rows),
        "base_bytes": int(compressed["base_bytes"]),
    }

# The weight packing of gemm/packed12_wgmma_gemm.cuh, on the field split of _packed12_fields.
#
# Lossless 12-bit stage pages (64 rows x 128 k per page: low bytes in RS-wgmma A-fragment
# order, then 4-bit codes = sign + offset into the matrix's 8-exponent window) plus
# per-CTA escape tables (the layout the kernel's TABLE_* constants describe).
# _packed12_wgmma_pack returns None beyond the escape capacity (GATHER_MAX per CTA,
# ROUNDS_MAX per row): the caller keeps its fallback. split = the Config's SPLIT (K
# ranges per row tile).

_packed12_wgmma_ROWS = 64
_packed12_wgmma_STAGE_K = 128
_packed12_wgmma_PAGE_BYTES = _packed12_wgmma_ROWS * _packed12_wgmma_STAGE_K * 3 // 2
_packed12_wgmma_GATHER_MAX = 96
_packed12_wgmma_ROUNDS_MAX = 8
_packed12_wgmma_TABLE_GATHER = 0
_packed12_wgmma_TABLE_ROUNDS = _packed12_wgmma_GATHER_MAX + 4
_packed12_wgmma_TABLE_WARPGROUP1 = _packed12_wgmma_TABLE_ROUNDS + 4
_packed12_wgmma_TABLE_FIX = _packed12_wgmma_TABLE_ROUNDS + 8
_packed12_wgmma_TABLE_MINUS_DECODED = (
    _packed12_wgmma_TABLE_FIX + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX
)
_packed12_wgmma_TABLE_TRUE = (
    _packed12_wgmma_TABLE_MINUS_DECODED + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX
)
_packed12_wgmma_TABLE_WORDS = (
    _packed12_wgmma_TABLE_TRUE + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX + 3
) & ~3


def _packed12_wgmma_pack(w, split=1):
    """w: BF16 [N, K] (CUDA) -> {"weights": stage pages, "tables": escape tables, "base_bytes"} or None (escape capacity)."""
    n, k = w.shape
    assert n % _packed12_wgmma_ROWS == 0 and k % _packed12_wgmma_STAGE_K == 0
    row_tiles, stages = n // _packed12_wgmma_ROWS, k // _packed12_wgmma_STAGE_K
    _, sign, low, base, offset, code, is_escape = _packed12_fields(w)

    def view(t):  # [row_tiles, w, gh, g, s, h, kl, kh, tt, p]
        return t.view(row_tiles, 4, 2, 8, stages, 2, 4, 2, 4, 2)

    # [stage, row_tiles, h, w, g, tt, kl, kh, gh, p]
    low_bytes = view(low.to(torch.uint8)).permute(4, 0, 5, 1, 3, 8, 6, 7, 2, 9)
    # [stage, row_tiles, h, q, t, 16]
    low_bytes = low_bytes.reshape(stages, row_tiles, 2, 128, 2, 16).permute(0, 1, 2, 4, 3, 5)
    # [stage, row_tiles, h, w, g, tt, kl, gh, p, kh]
    codes = view(code.to(torch.uint8)).permute(4, 0, 5, 1, 3, 8, 6, 2, 9, 7)
    codes = codes.reshape(stages, row_tiles, 2, 128, 16, 2)
    codes = (codes[..., 0] | (codes[..., 1] << 4)).unsqueeze(3)  # [stage, row_tiles, h, 1, t, 16]
    pages = torch.cat([low_bytes, codes], dim=3).contiguous().view(-1)
    assert pages.numel() == stages * row_tiles * _packed12_wgmma_PAGE_BYTES
    tables = _packed12_wgmma_escape_tables(w, sign, low, base, offset, is_escape, row_tiles, stages, split)
    if tables is None:
        return None
    return {"weights": pages, "tables": tables, "base_bytes": base * _packed12_BASE4_REPLICATE}


def _packed12_wgmma_escape_tables(w, sign, low, base, offset, is_escape, row_tiles, stages, split):
    """Per-CTA escape tables, int32 [CTAS * TABLE_WORDS], or None beyond capacity."""
    dev = w.device
    row, k = is_escape.nonzero(as_tuple=True)
    exact = w[row, k].float()
    decoded = _packed12_decoded(sign[row, k], low[row, k], base, offset[row, k])
    tile, row_local = row // _packed12_wgmma_ROWS, row % _packed12_wgmma_ROWS
    stage, k_in_stage = k // _packed12_wgmma_STAGE_K, k % _packed12_wgmma_STAGE_K
    begins = torch.tensor([r * stages // split for r in range(split + 1)], device=dev)
    rank = torch.bucketize(stage, begins[1:], right=True)
    local = stage - begins[rank]
    cta = tile * split + rank
    ctas = row_tiles * split
    table = torch.zeros((ctas, _packed12_wgmma_TABLE_WORDS), dtype=torch.int64, device=dev)
    table[:, _packed12_wgmma_TABLE_GATHER : _packed12_wgmma_TABLE_GATHER + _packed12_wgmma_GATHER_MAX + 4] = (
        0xFFFFFFFF
    )
    table[
        :,
        _packed12_wgmma_TABLE_FIX : _packed12_wgmma_TABLE_FIX
        + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX,
    ] = 0xFFFFFFFF
    if row.numel():
        # gather columns: per CTA warpgroup 0's stages (even local) first, then warpgroup 1's, each in (stage, k) order
        order = torch.argsort(
            cta * (1 << 21) + (local % 2) * (1 << 20) + local * _packed12_wgmma_STAGE_K + k_in_stage
        )
        sorted_cta = cta[order]
        counts = torch.bincount(sorted_cta, minlength=ctas)
        if int(counts.max()) > _packed12_wgmma_GATHER_MAX:
            return None
        start = torch.cumsum(counts, 0) - counts
        column = torch.empty_like(order)
        column[order] = torch.arange(order.numel(), device=dev) - start[sorted_cta]
        table[cta, _packed12_wgmma_TABLE_GATHER + column] = (local << 8) | k_in_stage
        table[:, _packed12_wgmma_TABLE_WARPGROUP1] = torch.bincount(cta[local % 2 == 0], minlength=ctas)
        # corrections: per (CTA, row) up to ROUNDS_MAX entries
        key = cta * _packed12_wgmma_ROWS + row_local
        order = torch.argsort(key * 1024 + column)
        sorted_key = key[order]
        counts = torch.bincount(sorted_key, minlength=ctas * _packed12_wgmma_ROWS)
        if int(counts.max()) > _packed12_wgmma_ROUNDS_MAX:
            return None
        start = torch.cumsum(counts, 0) - counts
        correction_round = torch.empty_like(order)
        correction_round[order] = torch.arange(order.numel(), device=dev) - start[sorted_key]
        table[cta, _packed12_wgmma_TABLE_FIX + row_local * _packed12_wgmma_ROUNDS_MAX + correction_round] = (
            column
        )
        table[
            cta,
            _packed12_wgmma_TABLE_MINUS_DECODED + row_local * _packed12_wgmma_ROUNDS_MAX + correction_round,
        ] = (-decoded).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        table[cta, _packed12_wgmma_TABLE_TRUE + row_local * _packed12_wgmma_ROUNDS_MAX + correction_round] = (
            exact.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        )
        rounds = counts.view(ctas, 4, 16).amax(dim=2)
        table[:, _packed12_wgmma_TABLE_ROUNDS : _packed12_wgmma_TABLE_ROUNDS + 4] = rounds
    return table.to(torch.int32).view(-1).contiguous()  # wraps entries >= 2^31 to the same bits

# Host side of the pinned cuBLASLt GEMMs (gemm/cublaslt_pinned.h, through its binding).
#
# out [m, n] = x [m, k] . W^T with W [n, k] BF16 and FP32 accumulation; layout bit 0
# = row-major formulation, bit 1 = the kernel reads the K-major copy W^T [k, n].
# An algorithm is its 8 cublasLtMatmulAlgo_t words; a pick is used
# only after it passed _cublaslt_valid, a coarse test against torch.mm, else the caller keeps torch.mm.


def _cublaslt_kmajor(st, key, w):
    """st[key] = W^T [k, n] contiguous (made once): the operand of the layouts with bit 1."""
    if key not in st:
        st[key] = w.t().contiguous()
    return st[key]


def _cublaslt_run(
    extension,
    layout,
    words,
    x,
    w,
    out,
):
    """out = x . W^T on algorithm `words` (w: W [n, k], or W^T [k, n] when layout & 2; FP32 out when out is FP32) on the
    current stream. Returns the cuBLAS status (0: launched).
    """
    return extension.cublaslt_run(
        layout,
        x.shape[0],
        out.shape[1],
        x.shape[1],
        out.dtype == torch.float32,
        words,
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        0,
        0,
        torch.cuda.current_stream().cuda_stream,
    )


def _cublaslt_valid(
    extension,
    layout,
    words,
    w,
    operand,
    m,
    f32,
    generator,
):
    """True when algorithm `words` on operand (w, or its K-major copy) launches and lands near torch.mm on a synthetic
    x [m, k] drawn from generator: max |out - ref| <= 2e-2 max |ref| + 1e-3. That catches a wrong layout or kernel, not a
    precision loss."""
    x = torch.randn((m, w.shape[1]), generator=generator, device=w.device, dtype=torch.float32).to(
        torch.bfloat16
    )
    out = torch.empty((m, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=w.device)
    if _cublaslt_run(
        extension,
        layout,
        words,
        x,
        operand,
        out,
    ):
        return False
    ref = torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    return float((out.float() - ref.float()).abs().max()) <= 2e-2 * float(ref.float().abs().max()) + 1e-3


def _cublaslt_pick(
    extension,
    layout,
    m,
    w,
    operand,
    f32,
    algo_id,
    algo_config,
    generator,
):
    """The validated algorithm for x [m, k] . W^T (w: W [n, k]; operand: the one layout `layout` reads), or None:
    the algorithm built from algorithm id `algo_id` and its 8 config values `algo_config` (tile, split-K, reduction,
    swizzle, custom, stages, inner, cluster)."""
    n, k = w.shape
    try:
        algo = None
        if algo is None:
            row = extension.cublaslt_config(layout, m, n, k, f32, algo_id, algo_config, 0)
            if not row:
                return None
            algo = row[:8]
        return algo if _cublaslt_valid(extension, layout, algo, w, operand, m, f32, generator) else None
    # cuBLASLt without this algorithm / configuration; any other error here also ends as None
    except Exception:
        return None


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor  # bfloat16 [8192, 1024]
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor  # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


# Extensions, all compiled at import, concurrently. Entry points take raw pointers (int64) and the CUDA stream and
# return a cudaError_t code (-1: an unsupported instance or shape).
_CORE_TYPES_H = r'''// core/types.h
// Integer aliases for host and device code, standalone: no project or
// third-party includes.

#include <cstdint>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

using f32 = float;

static_assert(sizeof(u64) == 8 && sizeof(i64) == 8 && sizeof(u32) == 4 && sizeof(u16) == 2);

'''
_CUBLASLT_SOURCE = (
    r'''#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>
#include <cublasLt.h>
#include <cuda_runtime.h>
'''
    + _CORE_TYPES_H
    + r'''// gemm/cublaslt_pinned.h
// cuBLASLt with an explicitly chosen algorithm for the dense BF16 GEMMs:
// out [m][n] (row-major, BF16 or FP32) = x [m][k] (BF16) . W^T, FP32 compute and
// accumulation. Host code only, no torch: raw device pointers, the caller's
// stream, algorithms as their 8 raw words.
//
// Operating model: the library kernel (nvjet) is a function of (descriptors, algorithm words) alone, so a pin made
// once (prepare time) gives the same kernel, grid and cluster on every call: no heuristic query runs per call.
// Descriptors are cheap (host structs) and are built per call by Run's callers; under a CUDA graph capture only the
// matmul is recorded.
//
// Layout (bit 0 = formulation, bit 1 = which copy of the weight):
//   bit 0 = 0: column-major D^T [n, m] = op(A) [n, k] . x^T [k, m]; A is the weight (op T on W [n][k] as given, op N on
//              the K-major copy Wt [k][n]), B is x (k x m, ld k)
//   bit 0 = 1: row-major (CUBLASLT_ORDER_ROW) D [m, n] = x [m, k] . op(B) [k, n]; A is x, B the weight (op T on W, op N
//              on Wt)
// The operation descriptor carries only TRANSA / TRANSB (FAST_ACCUM 0 and the default epilogue are the library's
// defaults); the preference of a heuristic query only MAX_WORKSPACE_BYTES.
//
// Where an algorithm comes from:
//   CheckAlgorithm       8 raw words (valid on the cuBLAS build they came from; words are build-specific)
//   AlgorithmFromConfig  algorithm id + the 8 CUBLASLT_ALGO_CONFIG_* fields (portable across builds), then CheckAlgorithm
// CheckAlgorithm requires an FP32 accumulator, no TF32 input rounding and acceptance by cublasLtMatmulAlgoCheck for these
// descriptors within a workspace limit.
// Precision: BF16 storage and FP32 compute are fixed by the descriptors; a pinned algorithm with split-K > 1 must use
// the FP32 (compute type) reduction to keep FP32 partial sums (the caller's pin decides).

namespace okc::cublaslt
{
	constexpr i32 ROW = 1;           // layout bit 0: row-major formulation
	constexpr i32 K_MAJOR = 2;       // layout bit 1: the weight operand is the K-major copy Wt [k][n]
	constexpr i32 CONFIG_FIELDS = 9; // CUBLASLT_ALGO_CONFIG_ID, then attributes 1..8 (7 and 8 are 16-bit fields)

	// One handle per module (internal linkage on purpose: never shared with another extension of the process).
	static inline cublasLtHandle_t Handle()
	{
		static cublasLtHandle_t handle = nullptr;
		if (handle == nullptr)
		{
			cublasLtCreate(&handle);
		}
		return handle;
	}

	class Descriptors
	{
	public:
		Descriptors(i32 layout, i64 tokens, i64 output_rows, i64 k, bool f32_out)
			: _layout(layout)
			, _out_type(f32_out ? CUDA_R_32F : CUDA_R_16BF)
		{
			const bool row_major = (layout & ROW) != 0, k_major = (layout & K_MAJOR) != 0;
			_ok = cublasLtMatmulDescCreate(&_operation, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
			if (!_ok)
			{
				_operation = nullptr;
				return;
			}

			// the weight operand is transposed only when it is W [n][k] as given
			const cublasOperation_t transpose_a = !row_major && !k_major ? CUBLAS_OP_T : CUBLAS_OP_N;
			const cublasOperation_t transpose_b = row_major && !k_major ? CUBLAS_OP_T : CUBLAS_OP_N;
			Check(cublasLtMatmulDescSetAttribute(_operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose_a, sizeof(transpose_a)));
			Check(cublasLtMatmulDescSetAttribute(_operation, CUBLASLT_MATMUL_DESC_TRANSB, &transpose_b, sizeof(transpose_b)));
			if (row_major)
			{
				Check(cublasLtMatrixLayoutCreate(&_a_layout, CUDA_R_16BF, tokens, k, k));
				Check(k_major ? cublasLtMatrixLayoutCreate(&_b_layout, CUDA_R_16BF, k, output_rows, output_rows)
							  : cublasLtMatrixLayoutCreate(&_b_layout, CUDA_R_16BF, output_rows, k, k));
				Check(cublasLtMatrixLayoutCreate(&_c_layout, _out_type, tokens, output_rows, output_rows));
				const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
				for (cublasLtMatrixLayout_t matrix_layout : { _a_layout, _b_layout, _c_layout })
				{
					Check(cublasLtMatrixLayoutSetAttribute(matrix_layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
				}
			}
			else
			{
				Check(k_major ? cublasLtMatrixLayoutCreate(&_a_layout, CUDA_R_16BF, output_rows, k, output_rows)
							  : cublasLtMatrixLayoutCreate(&_a_layout, CUDA_R_16BF, k, output_rows, k));
				Check(cublasLtMatrixLayoutCreate(&_b_layout, CUDA_R_16BF, k, tokens, k));
				Check(cublasLtMatrixLayoutCreate(&_c_layout, _out_type, output_rows, tokens, output_rows));
			}
		}

		~Descriptors()
		{
			if (_c_layout != nullptr)
			{
				cublasLtMatrixLayoutDestroy(_c_layout);
			}

			if (_b_layout != nullptr)
			{
				cublasLtMatrixLayoutDestroy(_b_layout);
			}

			if (_a_layout != nullptr)
			{
				cublasLtMatrixLayoutDestroy(_a_layout);
			}

			if (_operation != nullptr)
			{
				cublasLtMatmulDescDestroy(_operation);
			}
		}

		Descriptors(const Descriptors&) = delete;
		Descriptors& operator=(const Descriptors&) = delete;

		bool Ok() const { return _ok && Handle() != nullptr; }
		i32 Layout() const { return _layout; }
		cudaDataType_t OutType() const { return _out_type; }
		cublasLtMatmulDesc_t Operation() const { return _operation; }
		cublasLtMatrixLayout_t ALayout() const { return _a_layout; }
		cublasLtMatrixLayout_t BLayout() const { return _b_layout; }
		cublasLtMatrixLayout_t CLayout() const { return _c_layout; }

	private:
		void Check(cublasStatus_t status) { _ok = _ok && status == CUBLAS_STATUS_SUCCESS; }

		i32 _layout;
		cudaDataType_t _out_type;
		bool _ok = false;
		cublasLtMatmulDesc_t _operation = nullptr;
		cublasLtMatrixLayout_t _a_layout = nullptr;
		cublasLtMatrixLayout_t _b_layout = nullptr;
		cublasLtMatrixLayout_t _c_layout = nullptr;
	};

	// The 8 raw words of an algorithm (cublasLtMatmulAlgo_t is 8 x u64), as signed int64 for Python.
	static inline void ToWords(const cublasLtMatmulAlgo_t& algorithm, i64* words)
	{
		for (i32 i = 0; i < 8; ++i)
		{
			words[i] = static_cast<i64>(algorithm.data[i]);
		}
	}

	static inline cublasLtMatmulAlgo_t FromWords(const i64* words)
	{
		cublasLtMatmulAlgo_t algorithm{};
		for (i32 i = 0; i < 8; ++i)
		{
			algorithm.data[i] = static_cast<u64>(words[i]);
		}
		return algorithm;
	}

	// FP32 accumulator, no TF32 inputs, and cublasLtMatmulAlgoCheck accepts the algorithm for these descriptors with at
	// most workspace_max bytes of workspace (*workspace = what it needs).
	static inline bool CheckAlgorithm(const Descriptors& descriptors, const cublasLtMatmulAlgo_t& algorithm, u64 workspace_max, u64* workspace)
	{
		u64 flags = 0;
		u64 written = 0;
		if (!descriptors.Ok()
			|| cublasLtMatmulAlgoCapGetAttribute(&algorithm, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags), &written)
				!= CUBLAS_STATUS_SUCCESS
			|| (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F
			|| (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) != 0)
		{
			return false;
		}

		cublasLtMatmulHeuristicResult_t result{};
		if (cublasLtMatmulAlgoCheck(Handle(), descriptors.Operation(), descriptors.ALayout(), descriptors.BLayout(), descriptors.CLayout(), descriptors.CLayout(), &algorithm, &result)
				!= CUBLAS_STATUS_SUCCESS
			|| result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > workspace_max)
		{
			return false;
		}

		*workspace = result.workspaceSize;
		return true;
	}

	// Algorithm `id` with config[0..7] = CUBLASLT_ALGO_CONFIG_* attributes 1..8 (a field the algorithm does not expose
	// may fail to set only when its requested value is the default 0), then CheckAlgorithm.
	static inline bool AlgorithmFromConfig(
		const Descriptors& descriptors, i32 algorithm_id, const i64* config, u64 workspace_max, cublasLtMatmulAlgo_t* algorithm, u64* workspace)
	{
		if (!descriptors.Ok())
		{
			return false;
		}

		const cudaDataType_t out_type = descriptors.OutType();
		if (cublasLtMatmulAlgoInit(Handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, out_type, out_type, algorithm_id, algorithm)
			!= CUBLAS_STATUS_SUCCESS)
		{
			return false;
		}

		for (i32 attribute = 1; attribute < CONFIG_FIELDS; ++attribute)
		{
			const cublasLtMatmulAlgoConfigAttributes_t attribute_id = static_cast<cublasLtMatmulAlgoConfigAttributes_t>(attribute);
			const i64 value = config[attribute - 1];
			cublasStatus_t status;
			if (attribute >= 7)
			{
				const u16 narrow = static_cast<u16>(value);
				status = cublasLtMatmulAlgoConfigSetAttribute(algorithm, attribute_id, &narrow, sizeof(narrow));
			}
			else
			{
				const u32 wide = static_cast<u32>(value);
				status = cublasLtMatmulAlgoConfigSetAttribute(algorithm, attribute_id, &wide, sizeof(wide));
			}

			if (status != CUBLAS_STATUS_SUCCESS && value != 0)
			{
				return false;
			}
		}

		return CheckAlgorithm(descriptors, *algorithm, workspace_max, workspace);
	}

	// Enqueues out = x . W^T; weight is W [n][k] or Wt [k][n] according to the layout's bit 1. The workspace must hold
	// what the check or the heuristic's entry reported for this algorithm (null / 0 when it needs none).
	static inline cublasStatus_t Run(const Descriptors& descriptors, const cublasLtMatmulAlgo_t& algorithm, const void* x, const void* weight,
		void* out, void* workspace, u64 workspace_bytes, cudaStream_t stream)
	{
		if (!descriptors.Ok())
		{
			return CUBLAS_STATUS_NOT_INITIALIZED;
		}

		const f32 alpha = 1.f, beta = 0.f;
		const bool row_major = (descriptors.Layout() & ROW) != 0;
		return cublasLtMatmul(Handle(), descriptors.Operation(), &alpha, row_major ? x : weight, descriptors.ALayout(), row_major ? weight : x, descriptors.BLayout(), &beta, out,
			descriptors.CLayout(), out, descriptors.CLayout(), &algorithm, workspace, workspace_bytes, stream);
	}
}

// gemm/cublaslt_pinned_binding.cpp
// Torch-free Python entry points over gemm/cublaslt_pinned.h, for an extension
// built from C++ sources only (g++, no torch headers, linked with -lcublasLt).
// Device pointers and the stream are ints; an algorithm is its 8 raw words
// as a list of signed int64.
//   cublaslt_config(layout, m, n, k, f32, id, config[8], workspace_max) -> [8 words, workspace bytes], or [] if the
//       algorithm id + CONFIG fields are not available / do not pass the checks (cublaslt_pinned.h AlgorithmFromConfig)
//   cublaslt_run(layout, m, n, k, f32, words[8], x, w, out, workspace, workspace_bytes, stream) -> cublasStatus_t (0 = ok)

std::vector<int64_t> cublaslt_config(int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, int64_t algorithm_id,
	const std::vector<int64_t>& config, int64_t workspace_max)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	cublasLtMatmulAlgo_t algorithm{};
	u64 workspace = 0;
	if (!okc::cublaslt::AlgorithmFromConfig(descriptors, static_cast<i32>(algorithm_id), config.data(), static_cast<u64>(workspace_max), &algorithm, &workspace))
	{
		return {};
	}

	std::vector<int64_t> row(9);
	okc::cublaslt::ToWords(algorithm, row.data());
	row[8] = static_cast<int64_t>(workspace);
	return row;
}

int64_t cublaslt_run(int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, const std::vector<int64_t>& words, int64_t x, int64_t weights,
	int64_t out, int64_t workspace, int64_t workspace_bytes, int64_t stream)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	return static_cast<int64_t>(okc::cublaslt::Run(descriptors, okc::cublaslt::FromWords(words.data()), reinterpret_cast<const void*>(x),
		reinterpret_cast<const void*>(weights), reinterpret_cast<void*>(out), reinterpret_cast<void*>(workspace),
		static_cast<u64>(workspace_bytes), reinterpret_cast<cudaStream_t>(stream)));
}

'''
)

_CORE_CONVERT_CUH = r'''// core/convert.cuh
// Register-only conversions and bit manipulation, sm_90a. Plain asm (ptxas schedules, merges or drops it like ordinary
// arithmetic).

namespace okc::ptx
{
	// {lo, hi} -> one register, lo in the low half (round to nearest).
	__device__ __forceinline__ u32 PackBf16(f32 lo, f32 hi)
	{
		u32 packed;
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
		return packed;
	}

	// prmt with two sources.
	__device__ __forceinline__ u32 Permute(u32 a, u32 b, u32 selector)
	{
		u32 result;
		asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(selector));
		return result;
	}

	// Three-input logic op, truth table LUT over (a, b, c) = (0xF0, 0xCC, 0xAA).
	template<u32 LUT>
	__device__ __forceinline__ u32 Lop3(u32 a, u32 b, u32 c)
	{
		u32 result;
		asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(result) : "r"(a), "r"(b), "r"(c), "n"(LUT));
		return result;
	}

	template<u32 SHIFT>
	__device__ __forceinline__ u32 RotateRight(u32 x)
	{
		u32 result;
		asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(result) : "r"(x), "n"(SHIFT));
		return result;
	}
}

'''
_CORE_COPY_CUH = r'''// core/copy.cuh
// Asynchronous copies and L2 cache hints, sm_90a. Shared addresses are u32; completion of the mbarrier forms is
// counted in bytes on the barrier.
// cp.async carries the memory clobber unless named Unfenced (no clobber: ptxas may move ordinary loads / stores across
// the copy).

namespace okc::ptx
{
	// cp.async: src_bytes < 16 zero-fills the rest of the 16 bytes (0: no global read).
	__device__ __forceinline__ void CpAsync16(u32 dst, const void* src, u32 src_bytes)
	{
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
	}

	__device__ __forceinline__ void CpAsyncCommit()
	{
		asm volatile("cp.async.commit_group;" ::: "memory");
	}

	// Waits until at most PENDING of this thread's committed groups are still in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void CpAsyncWait()
	{
		asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
	}

	// Bulk copies (contiguous, 16-byte aligned, size a multiple of 16).
	__device__ __forceinline__ void BulkLoad(u32 dst, const void* src, u32 bytes, u32 barrier)
	{
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src),
			"r"(bytes), "r"(barrier)
			: "memory");
	}

	__device__ __forceinline__ void BulkLoadHint(u32 dst, const void* src, u32 bytes, u32 barrier, u64 policy)
	{
		asm volatile(
			"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
			"l"(src), "r"(bytes), "r"(barrier), "l"(policy)
			: "memory");
	}

	// This CTA's shared memory -> a peer CTA's shared memory (dst and barrier from MapShared).
	__device__ __forceinline__ void BulkToPeer(u32 cluster_dst, u32 src, u32 bytes, u32 cluster_barrier)
	{
		asm volatile(
			"cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(cluster_dst),
			"r"(src), "r"(bytes), "r"(cluster_barrier)
			: "memory");
	}

	// shared -> global, tracked per thread with bulk groups.

	__device__ __forceinline__ void BulkCommit()
	{
		asm volatile("cp.async.bulk.commit_group;" ::: "memory");
	}

	// Waits until at most PENDING bulk groups still read their shared source (the source may be reused).
	template<i32 PENDING>
	__device__ __forceinline__ void BulkWaitRead()
	{
		asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(PENDING) : "memory");
	}

	// TMA tensor copies; coordinates innermost first, map is a __grid_constant__ CUtensorMap.
	__device__ __forceinline__ void TmaLoad2d(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1)
	{
		asm volatile(
			"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(barrier)
			: "memory");
	}

	__device__ __forceinline__ void TmaLoad2dHint(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, u64 policy)
	{
		asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
					 "%3}], [%4], %5;" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(barrier), "l"(policy)
			: "memory");
	}

	__device__ __forceinline__ void TmaLoad3d(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, i32 coord2)
	{
		asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], "
					 "[%2];" ::"r"(dst),
			"l"(map), "r"(barrier), "r"(coord0), "r"(coord1), "r"(coord2)
			: "memory");
	}

	__device__ __forceinline__ void TmaLoad3dHint(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, i32 coord2, u64 policy)
	{
		asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
					 "%3, %4}], [%5], %6;" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(coord2), "r"(barrier), "l"(policy)
			: "memory");
	}

	__device__ __forceinline__ void PrefetchTensorMapFenced(const CUtensorMap* map)
	{
		asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
	}

	// L2 cache policies for the *Hint forms. Volatile: ptxas keeps one per call site (Pure: it may CSE / hoist).
	__device__ __forceinline__ u64 EvictFirstPolicy()
	{
		u64 policy;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	__device__ __forceinline__ u64 EvictLastPolicy()
	{
		u64 policy;
		asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	// Remote shared-memory stores that complete bytes on the receiving CTA's mbarrier (both addresses from MapShared).

	__device__ __forceinline__ void StAsync(u32 cluster_dst, uint2 value, u32 cluster_barrier)
	{
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(cluster_dst),
			"r"(value.x), "r"(value.y), "r"(cluster_barrier)
			: "memory");
	}

	__device__ __forceinline__ void StAsync(u32 cluster_dst, float4 value, u32 cluster_barrier)
	{
		asm volatile(
			"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(cluster_dst),
			"f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w), "r"(cluster_barrier)
			: "memory");
	}
}

'''
_CORE_SMEM_CUH = r'''// core/smem.cuh
// Shared memory and barrier primitives, sm_90a.
// Addresses are 32-bit shared-window addresses (SharedAddress).
// Cluster addresses come from MapShared.
// Memory wrappers here are asm volatile with a memory clobber; Unfenced means no clobber.

namespace okc::ptx
{
	__device__ __forceinline__ u32 SharedAddress(const void* ptr)
	{
		return static_cast<u32>(__cvta_generic_to_shared(ptr));
	}

	// Named barriers: id 0..15 (0 is __syncthreads), thread count a multiple of 32.
	// The template forms put the id and / or the count into the instruction as immediates.
	__device__ __forceinline__ void NamedBarrierSync(u32 id, u32 threads)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	template<u32 ID, u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync()
	{
		asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(THREADS) : "memory");
	}

	// Cluster identity and address mapping.
	__device__ __forceinline__ u32 ClusterRank()
	{
		u32 rank;
		asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
		return rank;
	}

	__device__ __forceinline__ u32 MapShared(u32 address, u32 rank)
	{
		u32 mapped;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(address), "r"(rank));
		return mapped;
	}

	// Cluster barrier halves and the combined forms.
	__device__ __forceinline__ void ClusterArriveRelaxed()
	{
		asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void ClusterWait()
	{
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void ClusterWaitAcquire()
	{
		asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	}

	// Local shared memory through asm: keeps the access in program order (volatile) where a plain C++ access
	// would be scheduled freely.

	__device__ __forceinline__ uint2 LoadSharedV2Unfenced(u32 address)
	{
		uint2 value;
		asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(value.x), "=r"(value.y) : "r"(address));
		return value;
	}

	__device__ __forceinline__ uint4 LoadSharedV4Unfenced(u32 address)
	{
		uint4 value;
		asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
			: "r"(address));
		return value;
	}
}

'''
_CORE_MBARRIER_CUH = r'''// core/mbarrier.cuh
// mbarrier primitives, sm_90a: init, arrivals, try_wait probes and the wait loops built from them. Barrier arguments are
// shared-window addresses (u32).
//
// Wait forms (not interchangeable: ptxas schedules each differently, so a kernel's code depends on the form it uses):
//   MbarWait                     unbounded, the whole retry loop inside one asm block (branch in PTX, no C++ loop)
//   MbarWaitCluster              the same with acquire.cluster semantics
//   MbarTryWait*                 one probe returning bool; callers write their own loop, bounded or not
//   MbarWaitSuspend              unbounded C++ loop over the suspend-hinted probe (warps off the critical path)
//   MbarWaitSpin                 unbounded C++ loop over the plain probe (consumers on the critical path)
// The *Cluster forms use acquire.cluster semantics (data written by another CTA of the cluster).

namespace okc::ptx
{
	__device__ __forceinline__ void MbarInit(u32 barrier, u32 count)
	{
		asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(barrier), "r"(count) : "memory");
	}

	// Makes barrier initializations visible to the async proxy and to the other CTAs of the cluster.
	__device__ __forceinline__ void FenceMbarrierInit()
	{
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}

	__device__ __forceinline__ void MbarArrive(u32 barrier)
	{
		asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(barrier) : "memory");
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u32 barrier, u32 bytes)
	{
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
	}

	__device__ __forceinline__ bool MbarTryWait(u32 barrier, u32 parity)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity)
			: "memory");
		return done != 0;
	}

	// suspend_ns: time hint; the warp sleeps in hardware (frees issue slots) until the phase completes or the hint
	// expires.
	__device__ __forceinline__ bool MbarTryWaitSuspend(u32 barrier, u32 parity, u32 suspend_ns)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity), "r"(suspend_ns)
			: "memory");
		return done != 0;
	}

	// Unbounded: the retry branch lives inside the asm block. Only for hand-offs whose producer always arrives.
	__device__ __forceinline__ void MbarWait(u32 barrier, u32 parity)
	{
		asm volatile(
			"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}" ::"r"(barrier),
			"r"(parity)
			: "memory");
	}

	__device__ __forceinline__ void MbarWaitCluster(u32 barrier, u32 parity)
	{
		asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
					 "@!p bra WAIT_%=;\n}" ::"r"(barrier),
			"r"(parity)
			: "memory");
	}

	__device__ __forceinline__ void MbarWaitSuspend(u32 barrier, u32 parity, u32 suspend_ns)
	{
		while (!MbarTryWaitSuspend(barrier, parity, suspend_ns))
		{
		}
	}

	// Unbounded C++ loop over the plain probe (no suspend hint): for consumers on the critical path that must see a
	// completed phase at once.
	__device__ __forceinline__ void MbarWaitSpin(u32 barrier, u32 parity)
	{
		while (!MbarTryWait(barrier, parity))
		{
		}
	}
}

'''
_CORE_MEMORY_CUH = r'''// core/memory.cuh
// Global-memory loads / stores with explicit cache or ordering semantics, and other single instructions on memory order,
// launch order and special registers, sm_90a.
// The .s32 / .u32 / .b32 spellings of one access are the same instruction; overloads pick the type.

namespace okc::ptx
{
	// Non-coherent (read-only path) loads, volatile: kept in program order relative to each other.
	__device__ __forceinline__ uint4 LoadNcNoAllocateUnfenced(const void* address)
	{
		uint4 value;
		asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
			: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
			: "l"(address));
		return value;
	}

	__device__ __forceinline__ uint4 LoadNcUnfenced(const uint4* address)
	{
		uint4 value;
		asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
			: "l"(address));
		return value;
	}

	__device__ __forceinline__ u32 LoadNcUnfenced(const u32* address)
	{
		u32 value;
		asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(value) : "l"(address));
		return value;
	}

	// GPU-scope acquire loads.
	__device__ __forceinline__ i32 LoadAcquire(const i32* address)
	{
		i32 value;
		asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ u32 LoadAcquire(const u32* address)
	{
		u32 value;
		asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// GPU-scope relaxed loads / stores (atomic, no ordering).
	__device__ __forceinline__ i32 LoadRelaxed(const i32* address)
	{
		i32 value;
		asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ u32 LoadRelaxed(const u32* address)
	{
		u32 value;
		asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// Reductions (no return value).

	__device__ __forceinline__ void RedAddRelease(u32* address, u32 value)
	{
		asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
	}

	template<i32 VALUE>
	__device__ __forceinline__ void RedAddRelease(i32* address)
	{
		asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(address), "n"(VALUE) : "memory");
	}

	__device__ __forceinline__ void RedAddRelaxed(f32* address, float4 value)
	{
		asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(address), "f"(value.x), "f"(value.y),
			"f"(value.z), "f"(value.w)
			: "memory");
	}

	// Fences.

	// Orders generic-proxy shared accesses before later async-proxy (TMA / bulk / wgmma) accesses.
	__device__ __forceinline__ void FenceProxyAsync()
	{
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	}

	__device__ __forceinline__ void PdlLaunchDependents()
	{
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}

	// Special registers.
	__device__ __forceinline__ u64 GlobalTimer()
	{
		u64 time;
		asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
		return time;
	}

	__device__ __forceinline__ u32 Clock()
	{
		u32 clock;
		asm volatile("mov.u32 %0, %%clock;" : "=r"(clock));
		return clock;
	}
}

'''
_CORE_MMA_CUH = r'''// core/mma.cuh
// Warp-level matrix primitives, sm_90a.
// mma.sync (m16n8k16) updates FP32 accumulators in place and is register-only: plain asm (ptxas schedules it freely).

namespace okc::ptx
{
	__device__ __forceinline__ void LdMatrixX4(u32* fragments, u32 address)
	{
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
			: "=r"(fragments[0]), "=r"(fragments[1]), "=r"(fragments[2]), "=r"(fragments[3])
			: "r"(address)
			: "memory");
	}

	__device__ __forceinline__ void StMatrixX2Trans(u32 address, u32 r0, u32 r1)
	{
		asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(address), "r"(r0), "r"(r1) : "memory");
	}

	// D (4 x f32) += A (4 x bf16x2, row) * B (2 x bf16x2, col).
	__device__ __forceinline__ void MmaBf16(f32* acc, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
	{
		asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
	}
}

'''
_CORE_FATAL_H = r'''// core/fatal.h
// Host fatal-error macros: they abort the process.
// OKC_FATAL prints its arguments as source text (error paths only, a formatter isn't worth its code).

#include <cstdio>
#include <cstdlib>

#define OKC_FATAL(...)                                                                                                 \
	do                                                                                                                 \
	{                                                                                                                  \
		std::fprintf(stderr, "fatal: %s at %s:%d\n", #__VA_ARGS__, __FILE__, __LINE__);                                 \
		std::abort();                                                                                                  \
	} while (0)

#define OKC_CUDA_CHECK(call)                                                                                           \
	do                                                                                                                 \
	{                                                                                                                  \
		const cudaError_t okc_status_ = (call);                                                                        \
		if (okc_status_ != cudaSuccess)                                                                                \
		{                                                                                                              \
			std::fprintf(stderr, "fatal: %s: %s at %s:%d\n", #call, cudaGetErrorString(okc_status_), __FILE__, __LINE__); \
			std::abort();                                                                                              \
		}                                                                                                              \
	} while (0)

'''
_CORE_TENSOR_MAP_H = r'''// core/tensor_map.h
// Host-side TMA descriptor (CUtensorMap) encoding without linking libcuda: the driver entry point is resolved once
// through the runtime. Maps go to kernels by value as __grid_constant__ parameters; a map over a captured static
// buffer stays valid across CUDA graph replays.

namespace okc
{
	// Row-major BF16, 128B swizzle, L2 256B promotion. dims / box are innermost-first; strides are the byte strides of
	// dims 1..rank-1; element strides are all 1.
	inline CUtensorMap EncodeBf16Tiled(
		const void* base, u32 rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box)
	{
		static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
		if (encode == nullptr)
		{
			cudaDriverEntryPointQueryResult query{};
			void* entry = nullptr;
			OKC_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &entry, cudaEnableDefault, &query));
			encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
		}

		CUtensorMap map{};
		const cuuint32_t element_strides[3] = { 1, 1, 1 };
		const CUresult result = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(base), dims, strides, box,
			element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
			CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		if (result != CUDA_SUCCESS)
		{
			OKC_FATAL("cuTensorMapEncodeTiled (rank {}) failed: {}", rank, static_cast<i32>(result));
		}
		return map;
	}

	// Row-major [rows][k] BF16 as 2-D {k, rows}: box {64 (128 B), box_rows}.
	inline CUtensorMap EncodeBf16Sw128(const void* base, u64 rows, u64 k_size, u32 box_rows)
	{
		const cuuint64_t dims[2] = { k_size, rows };
		const cuuint64_t strides[1] = { k_size * 2 };
		const cuuint32_t box[2] = { 64, box_rows };
		return EncodeBf16Tiled(base, 2, dims, strides, box);
	}

	// The same matrix as 3-D {64 k in a unit, rows, k / 64 units}: one box brings `units` consecutive 64-k units of
	// box_rows rows, each [box_rows x 128 B] with the 128B swizzle (16-byte chunk c of row r lands at chunk c ^ (r & 7)).
	inline CUtensorMap EncodeBf16Sw128Units(const void* base, u64 rows, u64 k_size, u32 box_rows, u32 units)
	{
		const cuuint64_t dims[3] = { 64, rows, k_size / 64 };
		const cuuint64_t strides[2] = { k_size * 2, 128 };
		const cuuint32_t box[3] = { 64, box_rows, units };
		return EncodeBf16Tiled(base, 3, dims, strides, box);
	}
}

'''
_GEMM_PACKED12_MMA_COMMON_CUH = r'''// gemm/packed12_mma_common.cuh
// Pieces shared by the TMA-ring skinny GEMMs on 12-bit weights ("packed12":
// gemm/skinny_gemm_combined_ring.cuh, one ring of combined x + weight stages; its
// separate-ring form, weight and x rings with their own producers). Other 12-bit
// kernels may use EscapeDelta. The GEMMs compute
// out[m][n] = x[m][k] . W[n][k]^T for m <= 32 with swapped operands ("swap-AB"): the
// x tile is the MMA A operand (16 tokens x 16 k, ldmatrix from the TMA-loaded,
// 128B-swizzled tile) and the weights are the B operand (8 rows x 16 k), decoded
// from a lossless 12-bit stream built by the host's _skinny_gemm_compress and _skinny_gemm_stream.
//
// 12-bit weight format (one "tile unit" = 8 rows x 64 k = 768 B, lane-major so one lane holds its B fragments):
//   bytes 0..511:   the low byte of each weight, 16 per lane (lane l: k-steps 0..3, 4 weights each)
//   bytes 512..767: one 4-bit code per weight, 8 bytes per lane: code = sign << 3 | exponent offset (0..7) from a
//                   per-tensor base exponent; low nibble of byte b -> weight b, high nibble -> weight b + 4
// Weights whose exponent falls outside [base, base + 7] ("escapes") are stored with
// the clamped exponent (sign and low byte exact); a per-CTA escape table lists them in
// k order as (row_local << 16 | k, original BF16 bits) and dedicated escape warps add
// x * (w_true - w_decoded) in FP32. The difference of two BF16 values with the same
// sign and low byte is exact in FP32 while their exponents are at most 16 apart. Further
// apart the table still holds the exact bits but the difference rounds, by half an FP32
// ulp of the larger of the two: a weight about 25 binades (powers of two) or more below
// the window then contributes nothing (_packed12_correctable).
//
// The ring waits are C++ loops: MbarWaitSpin for the consumers, MbarWaitSuspend for the producers / escape warps (a
// separate-ring instance with SPIN_PRODUCERS spins its producers too).

namespace okc::packed12_mma
{
	constexpr i32 TILE_UNIT_BYTES = 768;     // 8 rows x 64 k at 12 bits
	constexpr i32 CODE_OFFSET = 512;         // codes follow the 512 low bytes of a tile unit
	// try_wait suspend hint, 10 ms: the warp sleeps in hardware instead of polling. A cap on one sleep, not a delay: the
	// barrier's completion wakes it
	constexpr u32 SLEEP_HINT_NS = 0x989680u;

	// 8 weights -> 4 BF16x2 B-fragment registers (w0,w1) (w2,w3) (w4,w5) (w6,w7). low0 / low1 hold the low bytes of
	// weights 0..3 / 4..7, codes the eight 4-bit codes. The high byte is built in place: the 3 offset bits go to the
	// low bits of the byte, the sign to bit 7, and one add of exponent_base_bytes (the base exponent replicated in all 4 bytes)
	// completes the exponent; two PRMTs per pair then interleave low and high bytes. 12 ALU ops for 8 weights as written.
	__device__ __forceinline__ void Decode8(u32 low0, u32 low1, u32 codes, u32 exponent_base_bytes, u32* fragments)
	{
		const u32 high0 = ptx::Lop3<0xD8>(codes & 0x07070707u, codes << 4, 0x80808080u) + exponent_base_bytes;
		const u32 high1 = ptx::Lop3<0xD8>((codes >> 4) & 0x07070707u, codes, 0x80808080u) + exponent_base_bytes;
		fragments[0] = ptx::Permute(low0, high0, 0x5140);
		fragments[1] = ptx::Permute(low0, high0, 0x7362);
		fragments[2] = ptx::Permute(low1, high1, 0x5140);
		fragments[3] = ptx::Permute(low1, high1, 0x7362);
	}

	// w_true - w_decoded for an escaped weight, from its original BF16 bits: the decode kept sign and low byte and
	// clamped the exponent to exponent_base (below the window) or exponent_base + 7 (above it). The difference may round:
	// see the format above.
	__device__ __forceinline__ f32 EscapeDelta(u32 bits, u32 exponent_base)
	{
		const u32 high = (bits >> 8) & 0xFFu, exponent = high & 0x7Fu;
		const u32 decoded_high = (high & 0x80u) | (exponent < exponent_base ? exponent_base : exponent_base + 7u);
		return __uint_as_float(bits << 16) - __uint_as_float(((decoded_high << 8) | (bits & 0xFFu)) << 16);
	}

	// One 64-k unit of a consumer warp in the order the ring relies on: every shared load first (weights of N_TILES tiles, then
	// the caller's ldmatrix of the x fragments), then the decode, then 4 x TOKEN_TILES x N_TILES mma.m16n8k16.
	template<i32 N_TILES>
	__device__ __forceinline__ void LoadUnitWeights(uint4 (&low)[N_TILES], uint2 (&codes)[N_TILES], u32 weight_tile, i32 lane)
	{
#pragma unroll
		for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
		{
			low[n_tile] = ptx::LoadSharedV4Unfenced(weight_tile + n_tile * TILE_UNIT_BYTES + lane * 16);
			codes[n_tile] = ptx::LoadSharedV2Unfenced(weight_tile + n_tile * TILE_UNIT_BYTES + CODE_OFFSET + lane * 8);
		}
	}

	template<i32 N_TILES>
	__device__ __forceinline__ void DecodeUnit(u32 (&weight_fragments)[N_TILES][8], const uint4 (&low)[N_TILES], const uint2 (&codes)[N_TILES], u32 exponent_base_bytes)
	{
#pragma unroll
		for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
		{
			Decode8(low[n_tile].x, low[n_tile].y, codes[n_tile].x, exponent_base_bytes, &weight_fragments[n_tile][0]);
			Decode8(low[n_tile].z, low[n_tile].w, codes[n_tile].y, exponent_base_bytes, &weight_fragments[n_tile][4]);
		}
	}

	// Independent accumulator sets per k step keep the MMA dependency chains short.
	template<i32 ACCUMULATORS, i32 TOKEN_TILES, i32 N_TILES>
	__device__ __forceinline__ void MultiplyUnit(
		f32 (&acc)[ACCUMULATORS][TOKEN_TILES][N_TILES][4], const u32 (&x_fragments)[4][TOKEN_TILES][4], const u32 (&weight_fragments)[N_TILES][8], i32 unit_in_warp)
	{
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
				{
					ptx::MmaBf16(acc[(unit_in_warp * 4 + j) % ACCUMULATORS][token_tile][n_tile], x_fragments[j][token_tile][0], x_fragments[j][token_tile][1], x_fragments[j][token_tile][2], x_fragments[j][token_tile][3],
						weight_fragments[n_tile][2 * j], weight_fragments[n_tile][2 * j + 1]);
				}
			}
		}
	}

	// Bulk / TMA loads with the config's L2 hints (the policies are 0 and unused without L2_HINTS).
	template<class KernelConfig>
	__device__ __forceinline__ void BulkLoadL2(u32 destination, const void* source, u32 bytes, u32 bar, u64 policy)
	{
		if constexpr (KernelConfig::L2_HINTS)
		{
			ptx::BulkLoadHint(destination, source, bytes, bar, policy);
		}
		else
		{
			ptx::BulkLoad(destination, source, bytes, bar);
		}
	}

	template<class KernelConfig>
	__device__ __forceinline__ void TmaLoadL2(u32 destination, const CUtensorMap* map, u32 bar, i32 unit, u64 policy)
	{
		if constexpr (KernelConfig::L2_HINTS)
		{
			ptx::TmaLoad3dHint(destination, map, bar, 0, 0, unit, policy);
		}
		else
		{
			ptx::TmaLoad3d(destination, map, bar, 0, 0, unit);
		}
	}

	// Hand a ring slot back: the slot's shared loads must complete before the async-proxy refill the arrive allows.
	__device__ __forceinline__ void ReleaseSlot(u32 empty_bar, i32 lane)
	{
		ptx::FenceProxyAsync();
		__syncwarp();
		if (lane == 0)
		{
			ptx::MbarArrive(empty_bar);
		}
	}

	// Partial sums of one consumer warp to shared memory, [k warp][token][ROW_PITCH] with
	// rows fastest: each lane holds rows 2 row_pair, 2 row_pair + 1 of tokens lane_token
	// and lane_token + 8 per (token tile, n tile), stored as two float2. ROW_PITCH = 8
	// (mod 32) makes the 64-bit stores conflict free; the final pass reads float4 per
	// 4 rows.
	template<i32 TOKEN_TILES, i32 N_TILES, i32 ACCUMULATORS, i32 TOKENS, i32 ROW_PITCH
		, bool BF16_PARTIALS = false
		>
	__device__ __forceinline__ void StorePartials(
		f32* partials, const f32 (&acc)[ACCUMULATORS][TOKEN_TILES][N_TILES][4], i32 row_warp, i32 k_warp, i32 lane_token, i32 row_pair)
	{
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
#pragma unroll
			for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
			{
				const i32 row = (row_warp * N_TILES + n_tile) * 8 + 2 * row_pair;
				const i32 token = token_tile * 16 + lane_token;
				f32* destination = partials + (k_warp * TOKENS + token) * ROW_PITCH + row;
				f32 partial_sums[4];
#pragma unroll
				for (i32 element = 0; element < 4; ++element)
				{
					partial_sums[element] = acc[0][token_tile][n_tile][element];
#pragma unroll
					for (i32 accumulator_set = 1; accumulator_set < ACCUMULATORS; ++accumulator_set)
					{
						partial_sums[element] += acc[accumulator_set][token_tile][n_tile][element];
					}
				}

				if constexpr (BF16_PARTIALS)
				{
					// rounded to BF16 before they are combined: half the bytes, same pitch in 16-bit elements
					u16* halves = reinterpret_cast<u16*>(partials) + (k_warp * TOKENS + token) * ROW_PITCH + row;
					*reinterpret_cast<u32*>(halves) = ptx::PackBf16(partial_sums[0], partial_sums[1]);
					*reinterpret_cast<u32*>(halves + 8 * ROW_PITCH) = ptx::PackBf16(partial_sums[2], partial_sums[3]);
				}
				else
				{
					*reinterpret_cast<float2*>(destination) = make_float2(partial_sums[0], partial_sums[1]);
					*reinterpret_cast<float2*>(destination + 8 * ROW_PITCH) = make_float2(partial_sums[2], partial_sums[3]);
				}
			}
		}
	}

	// One escape warp's serial pass over a stage it owns: adds corrections[lane][row] += (w_true - w_dec) * x[lane][k]
	// for the table entries with k in [k_begin, k_end) (lane = token < m), advancing `entry` past them. x_byte(k_local)
	// is the stage's swizzled byte offset of token `lane`'s x[k_begin + k_local] (the ring layouts differ).
	template<i32 CORRECTION_PITCH, class XByteOffset>
	__device__ __forceinline__ void AddStageEscapes(const int2* table, i32 count, i32& entry, i32 k_begin, i32 k_end, i32 lane,
		i32 tokens, u32 exponent_base, f32* corrections, const u8* x_stage, const XByteOffset& x_byte)
	{
		while (entry <= count)
		{
			const int2 escape = table[entry];
			const i32 k_index = escape.x & 0xFFFF;
			if (k_index >= k_end)
			{
				break;
			}

			if (lane < tokens && k_index >= k_begin)
			{
				const __nv_bfloat16 x_value = *reinterpret_cast<const __nv_bfloat16*>(x_stage + x_byte(k_index - k_begin));
				corrections[lane * CORRECTION_PITCH + (escape.x >> 16)] +=
					EscapeDelta(static_cast<u32>(escape.y), exponent_base) * __bfloat162float(x_value);
			}
			++entry;
		}
	}

	// Output rows row..row + 3 of `token`: the ESCAPE_WARPS correction copies ([c][token][CORRECTION_PITCH]) and the K_WARPS partials
	// ([w][token][ROW_PITCH], StorePartials) summed in that order.
	template<i32 ESCAPE_WARPS, i32 K_WARPS, i32 CORRECTION_FLOATS, i32 CORRECTION_PITCH, i32 TOKENS, i32 ROW_PITCH
		, bool BF16_PARTIALS = false
		>
	__device__ __forceinline__ float4 SumRows4(const f32* corrections, const f32* partials, i32 token, i32 row)
	{
		float4 row_sums = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (i32 escape_warp = 0; escape_warp < ESCAPE_WARPS; ++escape_warp)
		{
			row_sums.x += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row];
			row_sums.y += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row + 1];
			row_sums.z += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row + 2];
			row_sums.w += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row + 3];
		}

#pragma unroll
		for (i32 k_warp = 0; k_warp < K_WARPS; ++k_warp)
		{
			if constexpr (BF16_PARTIALS)
			{
				// a BF16 is the high half of the FP32 of the same value
				const uint2 partial =
					*reinterpret_cast<const uint2*>(reinterpret_cast<const u16*>(partials) + (k_warp * TOKENS + token) * ROW_PITCH + row);
				row_sums.x += __uint_as_float(partial.x << 16);
				row_sums.y += __uint_as_float(partial.x & 0xFFFF0000u);
				row_sums.z += __uint_as_float(partial.y << 16);
				row_sums.w += __uint_as_float(partial.y & 0xFFFF0000u);
			}
			else
			{
				const float4 partial = *reinterpret_cast<const float4*>(partials + (k_warp * TOKENS + token) * ROW_PITCH + row);
				row_sums.x += partial.x;
				row_sums.y += partial.y;
				row_sums.z += partial.z;
				row_sums.w += partial.w;
			}
		}
		return row_sums;
	}

	// Four FP32 sums -> four BF16 (round to nearest) in one 8-byte store.
	__device__ __forceinline__ void StoreBf16x4(__nv_bfloat16* destination, const float4& row_sums)
	{
		__nv_bfloat162 low_pair = __floats2bfloat162_rn(row_sums.x, row_sums.y), high_pair = __floats2bfloat162_rn(row_sums.z, row_sums.w);
		uint2 packed;
		packed.x = *reinterpret_cast<u32*>(&low_pair);
		packed.y = *reinterpret_cast<u32*>(&high_pair);
		*reinterpret_cast<uint2*>(destination) = packed;
	}
}

'''
_CORE_TRACE_HANDLE_CUH = r'''// core/trace_handle.cuh
// The kernels' and launchers' trace parameters: empty types, nothing is recorded and no code reads them.

namespace okc
{
	template<i32 LANES>
	struct TraceHandle
	{
		static constexpr u32 num_lanes = static_cast<u32>(LANES);
	};

	struct TraceNone
	{
	};

	template<i32 LANES>
	using TraceRef = TraceNone;
}

#define OKC_TRACE_REF() okc::TraceNone{}

'''
_PACKED12_GEMV_CUH = r'''// packed12_gemv.cuh
// m = 1 GEMV on CUDA cores over lossless 12-bit planar BF16 weights (o, pooler and the
// unpooler's 1024-row slice): out[1, N] BF16 = x[1, K] @ W^T.
//
// Weight format (row-major planes, packed once in prepare()):
//   low   [N][K]   u8: the low byte of every BF16 weight (low 7 mantissa bits + the exponent's lowest bit)
//   codes [N][K/2] u8: a 4-bit code per weight, sign << 3 | exponent offset (0..7) from the layer's base exponent;
//                  byte j of each 4-byte group g holds the codes of elements 8g + j (low nibble) and 8g + j + 4 (high
//                  nibble), so one 32-bit word decodes 8 consecutive weights with two adds and four byte permutes
//   exponent_base_bytes          the base exponent's high byte replicated into the 4 bytes of a word
// Weights whose exponent falls outside the 8-value window are stored with the exponent clamped into it (sign and low
// byte exact) and are corrected per CTA from an escape table (int2 {row_local << 16 | k, original BF16 bits} per entry,
// entry 0 = the count), by one extra escape warp that forms w_true - w_decoded itself; that FP32 difference can round
// for a weight far outside the window (packed12_mma_common.cuh).
//
// Operating model:
//   grid:     N / ROWS CTAs of COMPUTE_THREADS + 32 threads: COMPUTE_WARPS compute warps + 1 escape warp. These are
//             thousands of tiny CTAs (512..4096), all resident at once, so the whole weight stream is in
//             flight immediately and there is no pipeline: time = one DRAM round trip + bytes / bandwidth
//   compute:  thread t owns k = 16 * COMPUTE_THREADS * j + 16 t .. +15 for j < K_SLICES (K_SLICES = K / (16 COMPUTE_THREADS)):
//             per row and j one 16-byte load of low bytes and one 8-byte load of codes, plus 2 x 16 bytes of x. Every
//             load of the thread is written before the first decode / FMA, then 16 FMAs per (row, j) in k order, a
//             5-step warp butterfly, and the warp sums into shared memory. In the SASS all loads precede the first FMA
//             at K_SLICES = 1 (o, pooler); at K_SLICES = 2 (<2, 128, 4096>) ptxas sinks those of j = 1 into the FMA chain
//   escapes:  the escape warp walks its CTA's table 32 entries per step and accumulates x[k] * (w_true - w_decoded)
//             per row, reduced by a butterfly into shared memory (slot COMPUTE_WARPS)
//   reduce:   one __syncthreads, then thread r < ROWS adds the warp sums in warp order and the escape terms last
//             (fixed order: deterministic, bitwise reproducible) and stores the BF16 result
// Invariants: K % (16 COMPUTE_THREADS) == 0; the escape warp is warp COMPUTE_WARPS and must
// reach the same __syncthreads as the compute warps; the decode of an escaped weight must stay exactly the value the
// table's correction assumes (exponent clamped into the window, sign and low byte kept: packed12_mma::EscapeDelta).

namespace okc::proj::packed12_gemv
{
	template<i32 LANES>
	struct Params
	{
		const u8* low;   // [N][K] low bytes
		const u8* codes; // [N][K/2] 4-bit codes
		const __nv_bfloat16* x;
		const int2* table; // per CTA: table_rows entries; entry 0 = count
		i32 table_rows;
		__nv_bfloat16* out;
		u32 exponent_base_bytes;
		okc::TraceHandle<LANES> trace; // one lane per warp: COMPUTE_WARPS + 1
	};

	// High bytes of 4 weights from 4 codes (one per byte): (offset + base) | sign << 7.
	__device__ __forceinline__ u32 HighBytes(u32 codes, u32 exponent_base_bytes)
	{
		return ((codes & 0x07070707u) + exponent_base_bytes) | ((codes << 4) & 0x80808080u);
	}

	// 8 weights as 4 BF16 pairs from 8 low bytes (2 words) and one code word.
	__device__ __forceinline__ void Decode8(u32 low0, u32 low1, u32 codes, u32 exponent_base_bytes, u32 (&pairs)[4])
	{
		const u32 high0 = HighBytes(codes & 0x0F0F0F0Fu, exponent_base_bytes);
		const u32 high1 = HighBytes((codes >> 4) & 0x0F0F0F0Fu, exponent_base_bytes);
		pairs[0] = __byte_perm(low0, high0, 0x5140);
		pairs[1] = __byte_perm(low0, high0, 0x7362);
		pairs[2] = __byte_perm(low1, high1, 0x5140);
		pairs[3] = __byte_perm(low1, high1, 0x7362);
	}

	// Every load of thread `thread`, per row and k slice j: nothing depends on them until the first decode, so they are
	// written first and land together.
	template<i32 ROWS, i32 K_SLICES>
	struct ThreadLoads
	{
		uint4 low[ROWS][K_SLICES];
		uint2 codes[ROWS][K_SLICES];
		uint4 x_words[K_SLICES][2];
	};

	template<i32 ROWS, i32 COMPUTE_THREADS, i32 K, i32 K_SLICES>
	__device__ __forceinline__ void IssueThreadLoads(
		ThreadLoads<ROWS, K_SLICES>& loads, const u8* low, const u8* codes, const __nv_bfloat16* x, i32 row0, i32 thread)
	{
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
#pragma unroll
			for (i32 j = 0; j < K_SLICES; ++j)
			{
				const u64 weight_index = static_cast<u64>(row0 + row) * K + static_cast<u64>(j) * 16 * COMPUTE_THREADS + 16 * thread;
				loads.low[row][j] = __ldg(reinterpret_cast<const uint4*>(low + weight_index));
				loads.codes[row][j] = __ldg(reinterpret_cast<const uint2*>(codes + weight_index / 2));
			}
		}

#pragma unroll
		for (i32 j = 0; j < K_SLICES; ++j)
		{
			const __nv_bfloat16* source = x + j * 16 * COMPUTE_THREADS + 16 * thread;
			loads.x_words[j][0] = __ldg(reinterpret_cast<const uint4*>(source));
			loads.x_words[j][1] = __ldg(reinterpret_cast<const uint4*>(source + 8));
		}
	}

	// accumulators[r] = this thread's share of row r: per 8-weight group one decode and its 8 FMAs (k ascending).
	template<i32 ROWS, i32 K_SLICES>
	__device__ __forceinline__ void MultiplyThreadRows(f32 (&accumulators)[ROWS], const ThreadLoads<ROWS, K_SLICES>& loads, u32 exponent_base_bytes)
	{
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
			accumulators[row] = 0.f;
		}

#pragma unroll
		for (i32 j = 0; j < K_SLICES; ++j)
		{
			// BF16 -> FP32 is a shift (low half) or a mask (high half): exact, no conversion instruction
			f32 x_values[16];
#pragma unroll
			for (i32 x_half = 0; x_half < 2; ++x_half)
			{
				const u32* words = reinterpret_cast<const u32*>(&loads.x_words[j][x_half]);
#pragma unroll
				for (i32 word_index = 0; word_index < 4; ++word_index)
				{
					x_values[8 * x_half + 2 * word_index] = __uint_as_float(words[word_index] << 16);
					x_values[8 * x_half + 2 * word_index + 1] = __uint_as_float(words[word_index] & 0xFFFF0000u);
				}
			}

#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				f32 row_sum = accumulators[row];
#pragma unroll
				for (i32 weight_group = 0; weight_group < 2; ++weight_group)
				{
					u32 pairs[4];
					Decode8(weight_group == 0 ? loads.low[row][j].x : loads.low[row][j].z, weight_group == 0 ? loads.low[row][j].y : loads.low[row][j].w,
						weight_group == 0 ? loads.codes[row][j].x : loads.codes[row][j].y, exponent_base_bytes, pairs);
#pragma unroll
					for (i32 pair_index = 0; pair_index < 4; ++pair_index)
					{
						row_sum = fmaf(__uint_as_float(pairs[pair_index] << 16), x_values[8 * weight_group + 2 * pair_index], row_sum);
						row_sum = fmaf(__uint_as_float(pairs[pair_index] & 0xFFFF0000u), x_values[8 * weight_group + 2 * pair_index + 1], row_sum);
					}
				}
				accumulators[row] = row_sum;
			}
		}
	}

	template<i32 ROWS, i32 COMPUTE_THREADS, i32 K>
	__global__ __launch_bounds__(COMPUTE_THREADS + 32) void Packed12GemvKernel(const Params<COMPUTE_THREADS / 32 + 1> params)
	{
		constexpr i32 K_SLICES = K / (16 * COMPUTE_THREADS);
		constexpr i32 COMPUTE_WARPS = COMPUTE_THREADS / 32;
		constexpr i32 SLOTS = COMPUTE_WARPS + 1;
		static_assert(K_SLICES >= 1 && K % (16 * COMPUTE_THREADS) == 0, "K must be a multiple of 16 * COMPUTE_THREADS");
		const i32 thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
		const i32 row0 = blockIdx.x * ROWS;
		__shared__ f32 sums[ROWS][SLOTS];

		if (warp == COMPUTE_WARPS)
		{
			// {row_local << 16 | k, original BF16 bits}: lane i reads entries i, 32 + i, ...; the first 32
			// entries (and the count in entry 0) are loaded before the count is known, so the common case
			// (< 32 escapes per CTA) costs a single dependent load
			const int2* table = params.table + static_cast<u64>(blockIdx.x) * params.table_rows;
			int2 first_entry = make_int2(0, 0);
			if (lane < params.table_rows)
			{
				first_entry = __ldg(&table[lane]);
			}

			const i32 count = __shfl_sync(0xFFFFFFFFu, first_entry.x, 0);
			f32 correction[ROWS];
#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				correction[row] = 0.f;
			}

			for (i32 step = 0; step <= count; step += 32)
			{
				const i32 i = step + lane;
				int2 entry = first_entry;
				if (step > 0)
				{
					entry = i <= count ? __ldg(&table[i]) : make_int2(0, 0);
				}

				if (i >= 1 && i <= count)
				{
					const f32 term = __bfloat162float(params.x[entry.x & 0xFFFF])
						* packed12_mma::EscapeDelta(static_cast<u32>(entry.y), params.exponent_base_bytes & 0xFFu);
					const i32 entry_row = entry.x >> 16;
#pragma unroll
					for (i32 row = 0; row < ROWS; ++row)
					{
						correction[row] += entry_row == row ? term : 0.f;
					}
				}
			}

#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
#pragma unroll
				for (i32 offset = 16; offset > 0; offset >>= 1)
				{
					correction[row] += __shfl_xor_sync(0xFFFFFFFFu, correction[row], offset);
				}

				if (lane == 0)
				{
					sums[row][COMPUTE_WARPS] = correction[row];
				}
			}

			__syncthreads();
			return;
		}

		ThreadLoads<ROWS, K_SLICES> loads;
		IssueThreadLoads<ROWS, COMPUTE_THREADS, K, K_SLICES>(loads, params.low, params.codes, params.x, row0, thread);

		f32 accumulators[ROWS];
		MultiplyThreadRows<ROWS, K_SLICES>(accumulators, loads, params.exponent_base_bytes);

#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
			f32 row_sum = accumulators[row];
#pragma unroll
			for (i32 offset = 16; offset > 0; offset >>= 1)
			{
				row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, offset);
			}

			if (lane == 0)
			{
				sums[row][warp] = row_sum;
			}
		}

		__syncthreads();

		if (thread < ROWS)
		{
			f32 row_sum = 0.f;
#pragma unroll
			for (i32 warp_slot = 0; warp_slot <= COMPUTE_WARPS; ++warp_slot)
			{
				row_sum += sums[thread][warp_slot];
			}

			params.out[row0 + thread] = __float2bfloat16_rn(row_sum);
		}
	}

	template<i32 ROWS, i32 COMPUTE_THREADS, i32 K>
	void Launch(const Params<COMPUTE_THREADS / 32 + 1>& params, i32 rows, cudaStream_t stream)
	{
		Packed12GemvKernel<ROWS, COMPUTE_THREADS, K><<<rows / ROWS, COMPUTE_THREADS + 32, 0, stream>>>(params);
	}
}

'''
_CORE_LAUNCH_H = r'''// core/launch.h
// Host-side kernel launches through cudaLaunchKernelEx, plus the once-per-kernel function attributes. One place for the
// launch attributes, so every kernel launches the same way.
//   okc::Launch(Kernel, okc::LaunchSpec{ grid, block, smem, stream, true }, args...);
//   okc::Launch<Kernel>(okc::LaunchSpec{ ... }, args...);   // also sets the kernel's function attributes

namespace okc
{
	struct LaunchSpec
	{
		dim3 grid;
		dim3 block;
		u64 smem = 0;
		cudaStream_t stream = nullptr;
		bool pdl = false;           // cudaLaunchAttributeProgrammaticStreamSerialization: the kernel orders itself with
									// griddepcontrol.wait
		dim3 cluster = { 1, 1, 1 }; // CTAs per cluster (attribute only when more than 1; a u32 is a cluster along x)
	};

	// The arguments convert to the kernel's parameter types (e.g. non-const buffers into const pointer parameters).
	template<class... Params, class... Args>
	cudaError_t Launch(void (*kernel)(Params...), const LaunchSpec& spec, Args... args)
	{
		cudaLaunchConfig_t config = {};
		config.gridDim = spec.grid;
		config.blockDim = spec.block;
		config.dynamicSmemBytes = spec.smem;
		config.stream = spec.stream;
		cudaLaunchAttribute attributes[3];
		u32 count = 0;
		if (spec.pdl)
		{
			attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
			attributes[count].val.programmaticStreamSerializationAllowed = 1;
			++count;
		}

		if (spec.cluster.x * spec.cluster.y * spec.cluster.z > 1)
		{
			attributes[count].id = cudaLaunchAttributeClusterDimension;
			attributes[count].val.clusterDim.x = spec.cluster.x;
			attributes[count].val.clusterDim.y = spec.cluster.y;
			attributes[count].val.clusterDim.z = spec.cluster.z;
			++count;
		}

		config.attrs = attributes;
		config.numAttrs = count;
		return cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
	}

	// cudaFuncAttributeMaxDynamicSharedMemorySize, set only when a launch needs more than any earlier one of this
	// kernel (one host thread launches; the setting is per device and one device is used). 48 KB is the limit without
	// the attribute.
	// Internal linkage on purpose: an extern template's function-local static is STB_GNU_UNIQUE, i.e. one copy for
	// every extension .so in the process, so a second module building the same kernel would skip its attribute call
	// and fail its launch with "invalid argument".
	template<auto KERNEL>
	static void ReserveDynamicSmem(u64 bytes)
	{
		static u64 reserved = 48 * 1024;
		if (bytes > reserved)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<i32>(bytes)));
			reserved = bytes;
		}
	}

	// cudaFuncAttributeNonPortableClusterSizeAllowed, set once (clusters of more than 8 CTAs; same linkage rule).
	template<auto KERNEL>
	static void AllowNonPortableCluster()
	{
		static bool allowed = false;
		if (!allowed)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
			allowed = true;
		}
	}

	template<auto KERNEL, class... Args>
	cudaError_t Launch(const LaunchSpec& spec, Args... args)
	{
		ReserveDynamicSmem<KERNEL>(spec.smem);
		if (spec.cluster.x * spec.cluster.y * spec.cluster.z > 8)
		{
			AllowNonPortableCluster<KERNEL>();
		}
		return Launch(KERNEL, spec, args...);
	}
}

'''
_GEMM_SKINNY_GEMM_COMBINED_RING_CUH = r'''// gemm/skinny_gemm_combined_ring.cuh
// Skinny GEMM for m <= 32 with ONE ring of combined stages: out[m][n] = x[m][k] . W^T
// on 12-bit weights (packed12_mma_common.cuh).
//
// An n8 tile is the 8 output rows of one mma.m16n8k16.
// Operating model (Config below holds every constant; the problem's instances set them):
//   grid:      n / R CTAs, one per row block of R = ROW_WARPS * N_TILES * 8 rows, each over the WHOLE of K; 1 CTA per
//              SM (__launch_bounds__ min 1, ~70-220 KB shared memory)
//   warps:     CONSUMERS = ROW_WARPS * K_WARPS MMA warps (warp w: row warp w / K_WARPS owns N_TILES n8 tiles, k warp
//              w % K_WARPS owns UNITS_PER_WARP of the stage's 64-k units), then 1 producer warp, then ESCAPE_WARPS
//              escape warps (min(STAGES, 4))
//   stage:     UNITS = K_WARPS * UNITS_PER_WARP 64-k units: the x tile [UNITS][rows x 128 B] (3-D TMA, 128B swizzle;
//              rows = TOKEN_ROWS, or exactly m when TOKEN_ROWS = 8: the packed small-m layout moves no zero rows)
//              followed by this CTA's weights for those units [CONSUMERS][UNITS_PER_WARP][N_TILES][tile] (one bulk
//              copy); weights are stored stage-major ([stage][row block][...]) so at any moment the whole grid streams
//              one contiguous region of HBM. L2_HINTS (an instance's choice, off by default): weights and escape tables
//              evict_first (read once per call), x evict_last (every CTA re-reads it); slower on the pooler at m 32, which
//              leaves them off
//   pipeline:  STAGES-deep ring; thread 0 issues the first stage(s) (weights first: their latency is the kernel's ramp)
//              and the escape table before initializing the remaining barriers; the producer's lane 0 refills slot s
//              when its empty barrier (CONSUMERS arrivals + the stage's escape warp, or all ESCAPE_WARPS: escapes)
//              completes. Consumers wait on full by busy poll, producer and escape warps with a suspend hint
//   math:      per unit, every shared load first (weights of all n tiles, x fragments of all 4 k steps), then the
//              12-bit decode, then N_TILES x TOKEN_TILES x 4 mma.m16n8k16 into ACCUMULATORS
//              independent accumulator sets (k step j uses set (unit * 4 + j) % ACCUMULATORS: short MMA chains)
//   release:   fence.proxy.async.shared::cta, then lane 0 arrives (ptxas schedules the arrive before the last MMAs, so
//              without the fence it could precede outstanding ldmatrix / LDS reads of the slot; the fence waits for the
//              thread's shared loads while the MMAs stay in flight); right after the shared loads when
//              UNITS_PER_WARP = 1, else after the stage's units
//   escapes:   escape warp e owns the ring positions s with s % ESCAPE_WARPS == e and adds corr[t][row] += delta * x
//              for their table entries in table (k) order, lane t = token, in its own copy (no atomics). Two forms,
//              same sums:
//              OWNER_ESCAPES (one token tile): the owner is the only escape warp on its stages'
//              empty barriers. Before its stage lands it skips the other warps' entries (one ballot per 32) and
//              fetches its own (a 32-entry window) with their x offsets; once the stage lands it copies their x values
//              to registers (lane = entry x token, up to 4 shared loads), releases the slot, and only then adds them.
//              Its waits stay unaliased because it first waits for the slot's previous stage's release (it saw its
//              previous own stage land: ESCAPE_WARPS <= STAGES).
//              Otherwise (two token tiles) every escape warp waits for every stage (the producer never refills a slot
//              before each has seen it, so no parity wait aliases); the owner adds its entries serially before its
//              release, the others skip them serially, so every refill waits on the serial work
//   epilogue:  consumers wait for the escape warps, reduce their K_WARPS partials through the free ring (named
//              barrier 1 over the consumers, twice), then every consumer thread sums 4 rows x 1 token of partials +
//              escape corrections and stores 4 outputs; a nonzero table header y means the rows were permuted for
//              escape balance and the table carries the output row map
// Invariants: m <= TOKEN_ROWS (non-packed: rows m..TOKEN_ROWS - 1 of the x box are TMA zero fill; packed: the
// ldmatrix rows >= m read other data, which only reaches output rows >= m, never stored);
// slots 1024-aligned for the 128B swizzle; ESCAPE_WARPS <= STAGES; the reduction buffer reuses the ring only after every
// stage is consumed and the escape warps are done reading x. M, N, K stay runtime arguments (the stage count is
// K / (UNITS * 64) at run time).

namespace okc::skinny_gemm
{
	// What an instance leaves at its default. An instance derives from this and sets TOKEN_ROWS (x rows per unit in shared
	// memory: 8 = packed, m rows; 16 or 32), N_TILES (n8 weight tiles per consumer warp), ROW_WARPS, K_WARPS,
	// UNITS_PER_WARP, STAGES and ACCUMULATORS; the kernel takes it as Config<Instance>.
	struct ConfigDefaults
	{
		using Out = __nv_bfloat16;              // __nv_bfloat16 or f32
		static constexpr bool L2_HINTS = false; // weights / tables evict_first, x evict_last
	};

	template<class Instance>
	struct Config : Instance
	{
		using Instance::ACCUMULATORS;
		using Instance::K_WARPS;
		using Instance::N_TILES;
		using Instance::ROW_WARPS;
		using Instance::STAGES;
		using Instance::TOKEN_ROWS;
		using Instance::UNITS_PER_WARP;
		static constexpr i32 TOKEN_TILES = (TOKEN_ROWS + 15) / 16; // 16-token MMA tiles
		static constexpr bool PACKED_X = TOKEN_ROWS < 16;
		static constexpr i32 CONSUMERS = ROW_WARPS * K_WARPS;
		static constexpr i32 CONSUMER_THREADS = CONSUMERS * 32;
		static constexpr i32 ROWS = ROW_WARPS * N_TILES * 8; // R: rows per CTA
		static constexpr i32 UNITS = K_WARPS * UNITS_PER_WARP;
		static constexpr i32 TILE_BYTES = packed12_mma::TILE_UNIT_BYTES; // 8 rows x 64 k
		static constexpr i32 WEIGHT_BYTES = CONSUMERS * UNITS_PER_WARP * N_TILES * TILE_BYTES;
		static constexpr i32 X_UNIT_BYTES = TOKEN_ROWS * 128;
		static constexpr i32 X_BYTES = UNITS * X_UNIT_BYTES;
		static constexpr i32 SLOT_BYTES = (X_BYTES + WEIGHT_BYTES
			+ 1023) & ~1023;
		static constexpr i32 TOKENS = 16 * TOKEN_TILES;
		static constexpr i32 ROW_PITCH = ROWS + ((40 - (ROWS % 32)) % 32); // ROW_PITCH: >= R, = 8 (mod 32)
		static constexpr i32 CORRECTION_PITCH = ROWS + 1;                        // odd: conflict-free per-token updates
		static constexpr i32 CORRECTION_FLOATS = (TOKENS * CORRECTION_PITCH + 3) & ~3;
		static constexpr i32 ESCAPE_WARPS = STAGES >= 4 ? 4 : STAGES;
		// escape warps: only a stage's owner on its empty barrier at one 16-token tile (faster on qkv at m 16), else all of
		// them on every stage (at two tiles the owner-only form is slower on o at m 32; see escapes above)
		static constexpr bool OWNER_ESCAPES = TOKEN_TILES == 1;
		static constexpr i32 PRODUCER_WARP = CONSUMERS;
		static constexpr i32 FIRST_ESCAPE_WARP = CONSUMERS + 1;
		static constexpr i32 WARPS = CONSUMERS + 1 + ESCAPE_WARPS
			;
		static constexpr i32 THREADS = WARPS * 32;
		static constexpr i32 TRACE_LANES = WARPS;
		static_assert(ESCAPE_WARPS <= STAGES, "escape warps need ESCAPE_WARPS <= STAGES");
		static_assert(TOKEN_ROWS == 8 || TOKEN_ROWS == 16 || TOKEN_ROWS == 32, "x rows: packed (8) or the MMA tokens");

		static u64 SharedBytes(i32 table_rows)
		{
			return 1024 + static_cast<u64>(STAGES) * SLOT_BYTES + 16 * STAGES + 32
				+ static_cast<u64>(ESCAPE_WARPS) * CORRECTION_FLOATS * 4
				+ static_cast<u64>(table_rows) * 8;
		}
	};

	template<class KernelConfig>
	__global__ __launch_bounds__(KernelConfig::THREADS, 1) void SkinnyGemmCombinedRingKernel(const __grid_constant__ CUtensorMap x_map,
		const u8* __restrict__ weights, typename KernelConfig::Out* __restrict__ out, const int2* __restrict__ escape_table, i32 table_rows,
		u32 exponent_base_bytes, i32 tokens, i32 output_rows, i32 k,
		okc::TraceHandle<KernelConfig::TRACE_LANES> trace)
	{
		constexpr i32 TOKEN_TILES = KernelConfig::TOKEN_TILES, N_TILES = KernelConfig::N_TILES, ACCUMULATORS = KernelConfig::ACCUMULATORS, STAGES = KernelConfig::STAGES;
		constexpr i32 UNITS_PER_WARP = KernelConfig::UNITS_PER_WARP, UNITS = KernelConfig::UNITS, CONSUMERS = KernelConfig::CONSUMERS;
		constexpr i32 ROWS = KernelConfig::ROWS, ROW_PITCH = KernelConfig::ROW_PITCH, CORRECTION_PITCH = KernelConfig::CORRECTION_PITCH, CORRECTION_FLOATS = KernelConfig::CORRECTION_FLOATS, TOKENS = KernelConfig::TOKENS;
		constexpr i32 ESCAPE_WARPS = KernelConfig::ESCAPE_WARPS, SLOT_BYTES = KernelConfig::SLOT_BYTES, WEIGHT_BYTES = KernelConfig::WEIGHT_BYTES;
		constexpr i32 X_BYTES = KernelConfig::X_BYTES, TOKEN_ROWS = KernelConfig::TOKEN_ROWS, TILE_BYTES = KernelConfig::TILE_BYTES;
		constexpr i32 PROLOGUE_STAGES =
			1;
		extern __shared__ __align__(1024) u8 smem_raw[];
		const u32 smem_raw_address = ptx::SharedAddress(smem_raw);
		const u32 ring = (smem_raw_address + 1023u) & ~1023u; // 128B swizzle needs 1024-aligned slots
		u8* ring_generic = smem_raw + (ring - smem_raw_address);
		const u32 bars = ring + STAGES * SLOT_BYTES;
		const u32 full_bar0 = bars, empty_bar0 = bars + 8 * STAGES, table_bar = bars + 16 * STAGES;
		const u32 escape_done_bar = table_bar + 8;
		f32* corrections =
			reinterpret_cast<f32*>(ring_generic + STAGES * SLOT_BYTES + 16 * STAGES + 32); // [ESCAPE_WARPS][TOKENS][CORRECTION_PITCH]
		// [table_rows]: header + escapes
		int2* table = reinterpret_cast<int2*>(corrections + ESCAPE_WARPS * CORRECTION_FLOATS
		);
		f32* partials = reinterpret_cast<f32*>(ring_generic);                              // reuses the drained ring

		const i32 thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
		const i32 cta = static_cast<i32>(blockIdx.x);
		const i32 x_rows = KernelConfig::PACKED_X ? tokens : TOKEN_ROWS; // x rows per 64-k unit in a slot
		const u32 x_unit_bytes = static_cast<u32>(x_rows) * 128u;
		const u32 stage_bytes = UNITS * x_unit_bytes + WEIGHT_BYTES
			;
		const i32 stages = k / (UNITS * 64);
		const i32 ring_stages = stages
			;
		// one copy per stage: the CTA's weights
		constexpr i32 WEIGHT_COPY_BYTES = WEIGHT_BYTES
			;
		const u8* weight_source = weights + static_cast<u64>(cta) * WEIGHT_COPY_BYTES;
		const u64 weight_stride = static_cast<u64>(gridDim.x) * WEIGHT_COPY_BYTES;

		if (thread == 0)
		{
			// stage 0 first of all: the first bytes' latency is the ramp of the whole kernel. A weight copy needs only
			// its own barrier; the tensor-map prefetch goes out before it so the x box follows right behind.
			const u64 policy_first = KernelConfig::L2_HINTS ? ptx::EvictFirstPolicy() : 0,
					  policy_last = KernelConfig::L2_HINTS ? ptx::EvictLastPolicy() : 0;
			ptx::PrefetchTensorMapFenced(&x_map);
#pragma unroll 1
			for (i32 i = 0; i < PROLOGUE_STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + 8 * i, 1);
			}

			ptx::FenceMbarrierInit();
#pragma unroll 1
			for (i32 ring_stage = 0; ring_stage < PROLOGUE_STAGES; ++ring_stage)
			{
				ptx::MbarArriveExpectTx(full_bar0 + 8 * ring_stage, stage_bytes);
				packed12_mma::BulkLoadL2<KernelConfig>(ring + ring_stage * SLOT_BYTES + X_BYTES, weight_source + static_cast<u64>(ring_stage) * weight_stride, WEIGHT_COPY_BYTES,
					full_bar0 + 8 * ring_stage, policy_first);
			}

			const auto issue_table = [&]
			{
				ptx::MbarInit(table_bar, 1);
				ptx::FenceMbarrierInit();
				ptx::MbarArriveExpectTx(table_bar, table_rows * 8);
				packed12_mma::BulkLoadL2<KernelConfig>(ptx::SharedAddress(table), escape_table + static_cast<u64>(cta) * table_rows, table_rows * 8,
					table_bar, policy_first);
				ptx::MbarInit(escape_done_bar, 32 * ESCAPE_WARPS);
			};
			// the remaining barriers
			const auto init_ring = [&]
			{
#pragma unroll 1
				for (i32 i = 0; i < STAGES; ++i)
				{
					if (i >= PROLOGUE_STAGES)
					{
						ptx::MbarInit(full_bar0 + 8 * i, 1);
					}
					ptx::MbarInit(empty_bar0 + 8 * i, CONSUMERS + (KernelConfig::OWNER_ESCAPES ? 1 : ESCAPE_WARPS));
				}
				ptx::FenceMbarrierInit();
			};
#pragma unroll 1
			for (i32 ring_stage = 0; ring_stage < PROLOGUE_STAGES; ++ring_stage)
			{
				packed12_mma::TmaLoadL2<KernelConfig>(ring + ring_stage * SLOT_BYTES, &x_map, full_bar0 + 8 * ring_stage, ring_stage * UNITS, policy_last);
			}

			{
				issue_table();
				init_ring();
			}
		}
		__syncthreads();
		if (warp == KernelConfig::PRODUCER_WARP)
		{
			if (lane == 0)
			{
				const u64 policy_first = KernelConfig::L2_HINTS ? ptx::EvictFirstPolicy() : 0,
						  policy_last = KernelConfig::L2_HINTS ? ptx::EvictLastPolicy() : 0;
				for (i32 ring_stage = PROLOGUE_STAGES; ring_stage < ring_stages; ++ring_stage)
				{
					const i32 slot = ring_stage % STAGES;
					if (ring_stage >= STAGES)
					{
						ptx::MbarWaitSuspend(empty_bar0 + 8 * slot, ((ring_stage / STAGES) - 1) & 1, packed12_mma::SLEEP_HINT_NS);
					}

					const u32 slot_address = ring + slot * SLOT_BYTES;
					i32 stage = ring_stage;

					ptx::MbarArriveExpectTx(full_bar0 + 8 * slot, stage_bytes);
					packed12_mma::BulkLoadL2<KernelConfig>(slot_address + X_BYTES, weight_source + static_cast<u64>(stage) * weight_stride, WEIGHT_COPY_BYTES,
						full_bar0 + 8 * slot, policy_first);
					packed12_mma::TmaLoadL2<KernelConfig>(slot_address, &x_map, full_bar0 + 8 * slot, stage * UNITS, policy_last);
				}
			}
			__syncwarp();
			return;
		}

		if (warp >= KernelConfig::FIRST_ESCAPE_WARP)
		{
			const i32 escape_warp = warp - KernelConfig::FIRST_ESCAPE_WARP;
			f32* my_corrections = corrections + escape_warp * CORRECTION_FLOATS;
			for (i32 i = lane; i < TOKENS * CORRECTION_PITCH; i += 32)
			{
				my_corrections[i] = 0.f;
			}

			ptx::MbarWaitSuspend(table_bar, 0, packed12_mma::SLEEP_HINT_NS);
			__syncwarp(); // the zeroed copy before any lane's updates
			const i32 count = table[0].x;
			constexpr i32 STAGE_K = UNITS * 64;
			const u32 exponent_base = exponent_base_bytes & 0xFFu;
			if constexpr (KernelConfig::OWNER_ESCAPES)
			{
				// x gather: lane = (entry load_entry, token) with m padded to a power of two (load_entries entries per
				// shared load); a chunk is GATHER_LOADS loads per lane (at most 32 entries: one table window)
				constexpr i32 GATHER_LOADS = 4;
				const i32 tokens_pow2 = 1 << (32 - __clz(tokens - 1)), load_entries = 32 / tokens_pow2;
				const i32 chunk_max = tokens_pow2 >= GATHER_LOADS ? GATHER_LOADS * load_entries : 32;
				const i32 token = lane & (tokens_pow2 - 1), load_entry = lane / tokens_pow2;
				i32 entry = 1; // first table entry not below the current stage (the table is in k order)
				for (i32 ring_stage = escape_warp; ring_stage < ring_stages; ring_stage += ESCAPE_WARPS)
				{
					i32 stage = ring_stage;
					const i32 k_begin = stage * STAGE_K, k_end =
						k_begin + STAGE_K;
					const i32 slot = ring_stage % STAGES;
					// before the stage lands: skip the other warps' entries (32 per ballot)
					u32 below_mask;
					do
					{
						const i32 index = entry + lane;
						below_mask = __ballot_sync(0xFFFFFFFFu, index <= count && (table[index].x & 0xFFFF) < k_begin);
						entry += __popc(below_mask);
					} while (below_mask == 0xFFFFFFFFu);

					const u8* x_stage = ring_generic + slot * SLOT_BYTES;
					for (bool landed = false;;)
					{
						// a chunk: the window (32 entries from `entry`, the first n of them in this stage), this lane's x
						// offsets, once the stage has landed its x values to registers (GATHER_LOADS shared loads), the slot
						// released after the last chunk, then the updates in table (k) order with lane = token
						const int2 window = entry + lane <= count ? table[entry + lane] : make_int2(0, 0);
						const i32 stage_entries = __popc(__ballot_sync(0xFFFFFFFFu, entry + lane <= count && (window.x & 0xFFFF) < k_end));
						const i32 chunk = stage_entries < chunk_max ? stage_entries : chunk_max;
						i32 offsets[GATHER_LOADS];
#pragma unroll
						for (i32 load_round = 0; load_round < GATHER_LOADS; ++load_round)
						{
							const i32 k_local = (__shfl_sync(0xFFFFFFFFu, window.x, load_round * load_entries + load_entry) & 0xFFFF) - k_begin;
							const i32 unit = k_local >> 6, column = k_local & 63;
							offsets[load_round] = unit * static_cast<i32>(x_unit_bytes) + token * 128
								+ (((column >> 3) ^ ((unit * x_rows + token) & 7)) << 4) + (column & 7) * 2;
						}

						if (!landed)
						{
							// the slot's previous stage must have been released before this stage's full parity can
							// be waited on (only a stage's owner gates its refill); this stage's release needs this
							// warp, so the empty barrier can't be a phase ahead
							if (ring_stage >= STAGES)
							{
								ptx::MbarWaitSuspend(empty_bar0 + 8 * slot, ((ring_stage / STAGES) - 1) & 1, packed12_mma::SLEEP_HINT_NS);
							}
							ptx::MbarWaitSuspend(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1, packed12_mma::SLEEP_HINT_NS);
							landed = true;
						}

						f32 values[GATHER_LOADS];
#pragma unroll
						for (i32 load_round = 0; load_round < GATHER_LOADS; ++load_round)
						{
							values[load_round] = load_round * load_entries + load_entry < chunk && token < tokens
								? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x_stage + offsets[load_round]))
								: 0.f;
						}

						const bool last = stage_entries <= chunk_max && stage_entries < 32;
						if (last)
						{
							packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
						}

#pragma unroll 1
						for (i32 j = 0; j < chunk; ++j)
						{
							const i32 row_and_k = __shfl_sync(0xFFFFFFFFu, window.x, j);
							const i32 bits = __shfl_sync(0xFFFFFFFFu, window.y, j);
							// the load round j / load_entries is uniform: select it before the shuffle
							f32 value = values[0];
#pragma unroll
							for (i32 load_round = 1; load_round < GATHER_LOADS; ++load_round)
							{
								value = j >= load_round * load_entries ? values[load_round] : value;
							}
							value = __shfl_sync(0xFFFFFFFFu, value, (j & (load_entries - 1)) * tokens_pow2 + lane);
							if (lane < tokens)
							{
								my_corrections[lane * CORRECTION_PITCH + (row_and_k >> 16)] += packed12_mma::EscapeDelta(static_cast<u32>(bits), exponent_base) * value;
							}
						}

						entry += chunk;
						if (last)
						{
							break;
						}
					}
				}
			}
			else
			{
				// every escape warp waits for every stage; the owner (s % ESCAPE_WARPS) adds its entries
				// serially before its release, the others skip them
				i32 entry = 1;
				for (i32 ring_stage = 0; ring_stage < ring_stages; ++ring_stage)
				{
					const i32 k_begin = ring_stage * STAGE_K, k_end = k_begin + STAGE_K;
					const i32 slot = ring_stage % STAGES;
					ptx::MbarWaitSuspend(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1, packed12_mma::SLEEP_HINT_NS);
					if ((ring_stage % ESCAPE_WARPS) != escape_warp)
					{
						// another warp's stage: skip its entries (the table is in k order) and hand the slot back
						while (entry <= count && (table[entry].x & 0xFFFF) < k_end)
						{
							++entry;
						}

						__syncwarp();
						if (lane == 0)
						{
							ptx::MbarArrive(empty_bar0 + 8 * slot);
						}

						continue;
					}

					packed12_mma::AddStageEscapes<CORRECTION_PITCH>(table, count, entry, k_begin, k_end, lane, tokens, exponent_base, my_corrections,
						ring_generic + slot * SLOT_BYTES,
						[&](i32 k_local)
						{
							const i32 unit = k_local >> 6, column = k_local & 63;
							return unit * x_unit_bytes + lane * 128 + (((column >> 3) ^ ((unit * x_rows + lane) & 7)) << 4)
								+ (column & 7) * 2;
						});

					packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
				}
			}

			ptx::MbarArrive(escape_done_bar);
			__syncwarp();
			return;
		}

		// consumers
		const i32 row_warp = warp / KernelConfig::K_WARPS, k_warp = warp % KernelConfig::K_WARPS;
		const i32 lane_token = lane >> 2, row_pair = lane & 3;
		const i32 octet = lane >> 3;
		const i32 k_half = octet >> 1;
		// ldmatrix x4 row addresses: lanes 0-7 / 8-15 / 16-23 / 24-31 address the 8x8 matrices (tokens 0-7, k 0-7),
		// (tokens 8-15, k 0-7), (tokens 0-7, k 8-15), (tokens 8-15, k 8-15) of the 16 x 16 A tile (packed x: tokens
		// 8-15 repeat 0-7)
		i32 token_row[TOKEN_TILES];
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
			token_row[token_tile] = KernelConfig::PACKED_X ? (lane & 7) : token_tile * 16 + (lane & 7) + 8 * (octet & 1);
		}

		f32 acc[ACCUMULATORS][TOKEN_TILES][N_TILES][4];
#pragma unroll
		for (i32 accumulator_set = 0; accumulator_set < ACCUMULATORS; ++accumulator_set)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
				{
					acc[accumulator_set][token_tile][n_tile][0] = acc[accumulator_set][token_tile][n_tile][1] = acc[accumulator_set][token_tile][n_tile][2] = acc[accumulator_set][token_tile][n_tile][3] = 0.f;
				}
			}
		}

		for (i32 ring_stage = 0; ring_stage < ring_stages; ++ring_stage)
		{
			const i32 slot = ring_stage % STAGES;
			ptx::MbarWaitSpin(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1);
			const u32 slot_address = ring + slot * SLOT_BYTES;
#pragma unroll
			for (i32 warp_unit = 0; warp_unit < UNITS_PER_WARP; ++warp_unit)
			{
				const i32 unit = k_warp * UNITS_PER_WARP + warp_unit;
				const u32 x_tile = slot_address + unit * x_unit_bytes;
				const u32 weight_tile = slot_address + X_BYTES + (warp * UNITS_PER_WARP + warp_unit) * N_TILES * TILE_BYTES;
				// every shared load of the unit first (weights of all tiles, x fragments of all 4 k steps)
				uint4 low[N_TILES];
				uint2 codes[N_TILES];
				u32 weight_fragments[N_TILES][8];
				packed12_mma::LoadUnitWeights<N_TILES>(low, codes, weight_tile, lane);
				u32 x_fragments[4][TOKEN_TILES][4];
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						const u32 x_address =
							x_tile + token_row[token_tile] * 128 + (((2 * j + k_half) ^ ((unit * x_rows + token_row[token_tile]) & 7)) << 4);

						ptx::LdMatrixX4(x_fragments[j][token_tile], x_address);
					}
				}

				if constexpr (UNITS_PER_WARP == 1)
				{
					packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane); // the stage is in registers: release before the math
				}

				packed12_mma::DecodeUnit<N_TILES>(weight_fragments, low, codes, exponent_base_bytes);
				packed12_mma::MultiplyUnit<ACCUMULATORS, TOKEN_TILES, N_TILES>(acc, x_fragments, weight_fragments, warp_unit);
			}

			if constexpr (UNITS_PER_WARP > 1)
			{
				packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
			}
		}
		// epilogue: K warps reduce through the drained ring
		ptx::MbarWaitSpin(escape_done_bar, 0); // escape warps read the ring's x tiles until they are done
		ptx::NamedBarrierSync(1, KernelConfig::CONSUMER_THREADS);
		packed12_mma::StorePartials<TOKEN_TILES, N_TILES, ACCUMULATORS, TOKENS, ROW_PITCH>(partials, acc, row_warp, k_warp, lane_token, row_pair);
		ptx::NamedBarrierSync(1, KernelConfig::CONSUMER_THREADS);

		constexpr i32 ROW_QUADS = ROWS / 4;
#pragma unroll 1
		for (i32 index = thread; index < ROW_QUADS * tokens; index += KernelConfig::CONSUMER_THREADS)
		{
			const i32 token = index / ROW_QUADS, row = (index - token * ROW_QUADS) * 4;
			const float4 row_sums = packed12_mma::SumRows4<ESCAPE_WARPS, KernelConfig::K_WARPS, CORRECTION_FLOATS, CORRECTION_PITCH, TOKENS, ROW_PITCH>(corrections, partials, token, row);

			typename KernelConfig::Out* destination = out + static_cast<u64>(token) * output_rows + cta * ROWS + row;
			// escape-balanced row order: 4-row groups were moved whole, so a group stays contiguous in the output
			if (table[0].y != 0)
			{
				destination = out + static_cast<u64>(token) * output_rows + reinterpret_cast<const i32*>(table + table[0].y)[row];
			}

			{
				packed12_mma::StoreBf16x4(destination, row_sums);
			}
		}
	}

	// x: [m][k] BF16 (m <= TOKEN_ROWS); out: [m][n]; escape_table: [n / R][table_rows]. Returns the launch's status.
	template<class KernelConfig>
	cudaError_t TryLaunch(const u8* weights, const __nv_bfloat16* x, typename KernelConfig::Out* out, const int2* escape_table, i32 table_rows,
		u32 exponent_base_bytes, i32 tokens, i32 output_rows, i32 k, okc::TraceHandle<KernelConfig::TRACE_LANES> trace, cudaStream_t stream
		)
	{
		// x as 3-D 64-k units: the 128B swizzle puts the ldmatrix reads of 8 consecutive token rows in 8 bank groups
		const CUtensorMap x_map = okc::EncodeBf16Sw128Units(
			x, static_cast<u64>(tokens), static_cast<u64>(k), static_cast<u32>(KernelConfig::PACKED_X ? tokens : KernelConfig::TOKEN_ROWS), KernelConfig::UNITS);
		return okc::Launch<SkinnyGemmCombinedRingKernel<KernelConfig>>(
			okc::LaunchSpec{ dim3(output_rows / KernelConfig::ROWS), dim3(KernelConfig::THREADS), KernelConfig::SharedBytes(table_rows), stream
			},
			x_map, weights, out, escape_table, table_rows, exponent_base_bytes, tokens, output_rows, k,
			trace);
	}

	// Whether a launch with this escape table fits the opt-in shared memory (prepare() falls back otherwise).
	template<class KernelConfig>
	bool Fits(i32 table_rows)
	{
		i32 device = 0, optin_bytes = 0;
		cudaFuncAttributes attributes{};
		OKC_CUDA_CHECK(cudaGetDevice(&device));
		OKC_CUDA_CHECK(cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
		OKC_CUDA_CHECK(cudaFuncGetAttributes(&attributes, SkinnyGemmCombinedRingKernel<KernelConfig>));
		return KernelConfig::SharedBytes(table_rows) + attributes.sharedSizeBytes <= static_cast<u64>(optin_bytes);
	}

	// The packing geometry of an instance, the one source for prepare(): rows per CTA, n8 tiles per warp, row warps, K
	// warps, units per warp (_skinny_gemm_stream's rows_per_cta .. units_per_warp).
	template<class KernelConfig>
	std::vector<int64_t> PackingGeometry()
	{
		return { KernelConfig::ROWS, KernelConfig::N_TILES, KernelConfig::ROW_WARPS, KernelConfig::K_WARPS, KernelConfig::UNITS_PER_WARP };
	}
}

'''
_SKINNY_GEMM_INSTANCES_CUH = r'''// skinny_gemm_instances.cuh
// This problem's instances of gemm/skinny_gemm_combined_ring.cuh and the one table
// form its extensions dispatch through. The table of the listed m lives in
// skinny_gemm_and_gemv_binding.cu's module, that of the nearby m in
// nearby_tokens_binding.cu's. A position in a table is the index column of the Python
// _SKINNY_GEMM_INSTANCES / _SKINNY_GEMM_NEARBY_INSTANCES tables; prepare() reads each
// instance's packing geometry from it. Layout, STAGES and ACCUMULATORS of an instance were
// each chosen by timing at the m named above it.

namespace okc::proj::skinny_gemm_instances
{
	struct QkvLayout : skinny_gemm::ConfigDefaults
	{
		static constexpr i32 N_TILES = 3;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS_PER_WARP = 2;
	};

	// qkv m 9..16
	struct QkvTokens16 : QkvLayout
	{
		static constexpr i32 TOKEN_ROWS = 16;
		static constexpr i32 STAGES = 5;
		static constexpr i32 ACCUMULATORS = 2;
	};

	// qkv m 2..7
	struct QkvNearM8 : QkvLayout
	{
		static constexpr i32 TOKEN_ROWS = 8;
		static constexpr i32 STAGES = 6;
		static constexpr i32 ACCUMULATORS = 1;
	};

	// qkv m 19..31
	struct QkvNearM32 : QkvLayout
	{
		static constexpr i32 TOKEN_ROWS = 32;
		static constexpr i32 STAGES = 4;
		static constexpr i32 ACCUMULATORS = 1;
	};

	struct TwoByTwoLayout : skinny_gemm::ConfigDefaults
	{
		static constexpr i32 TOKEN_ROWS = 32;
		static constexpr i32 N_TILES = 2;
		static constexpr i32 ROW_WARPS = 2;
		static constexpr i32 K_WARPS = 2;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 ACCUMULATORS = 1;
	};

	// pooler m 17..32
	struct PoolerTokens32 : TwoByTwoLayout
	{
		static constexpr i32 STAGES = 5;
	};

	// o m 17..32
	struct OProjectionTokens32 : TwoByTwoLayout
	{
		static constexpr i32 STAGES = 3;
	};

	// unpooler m 17..31
	struct UnpoolerNearM32 : skinny_gemm::ConfigDefaults
	{
		static constexpr i32 TOKEN_ROWS = 32;
		static constexpr i32 N_TILES = 4;
		static constexpr i32 ROW_WARPS = 2;
		static constexpr i32 K_WARPS = 2;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 STAGES = 3;
		static constexpr i32 ACCUMULATORS = 1;
	};

	// unpooler m 2..7, rows 0..1023
	struct UnpoolerSliceNearM8 : skinny_gemm::ConfigDefaults
	{
		static constexpr i32 TOKEN_ROWS = 8;
		static constexpr i32 N_TILES = 1;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 8;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 STAGES = 4;
		static constexpr i32 ACCUMULATORS = 2;
	};

	struct InstanceEntry
	{
		void (*launch)(const u8* weights, const __nv_bfloat16* x, __nv_bfloat16* out, const int2* table, i32 table_rows, u32 exponent_base_bytes,
			i32 tokens, i32 output_rows, i32 k, cudaStream_t stream);
		bool (*fits)(i32 table_rows);
		std::vector<int64_t> (*geometry)();
	};

	template<class KernelConfig>
	void LaunchInstance(const u8* weights, const __nv_bfloat16* x, __nv_bfloat16* out, const int2* table, i32 table_rows, u32 exponent_base_bytes,
		i32 tokens, i32 output_rows, i32 k, cudaStream_t stream)
	{
		skinny_gemm::TryLaunch<KernelConfig>(weights, x, out, table, table_rows, exponent_base_bytes, tokens, output_rows, k, {}, stream);
	}

	template<class Instance>
	constexpr InstanceEntry MakeEntry()
	{
		using KernelConfig = skinny_gemm::Config<Instance>;
		return InstanceEntry{ &LaunchInstance<KernelConfig>, &skinny_gemm::Fits<KernelConfig>, &skinny_gemm::PackingGeometry<KernelConfig> };
	}

	// One call of a table's entry point: a launch error stays in cudaGetLastError() for the return value.
	inline int64_t RunEntry(const InstanceEntry& entry, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows,
		int64_t exponent_base_bytes, int64_t tokens, int64_t output_rows, int64_t k, int64_t stream)
	{
		entry.launch(reinterpret_cast<const u8*>(weights), reinterpret_cast<const __nv_bfloat16*>(x),
			reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const int2*>(table), static_cast<i32>(table_rows),
			static_cast<u32>(exponent_base_bytes), static_cast<i32>(tokens), static_cast<i32>(output_rows), static_cast<i32>(k),
			reinterpret_cast<cudaStream_t>(stream));
		return static_cast<int64_t>(cudaGetLastError());
	}
}

'''
_SKINNY_GEMM_GEMV_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + r'''#include <cudaTypedefs.h>
'''
    + _CORE_FATAL_H
    + _CORE_TENSOR_MAP_H
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + _CORE_TRACE_HANDLE_CUH
    + _PACKED12_GEMV_CUH
    + _CORE_LAUNCH_H
    + _GEMM_SKINNY_GEMM_COMBINED_RING_CUH
    + _SKINNY_GEMM_INSTANCES_CUH
    + r'''// skinny_gemm_and_gemv_binding.cu
// Extension "skinny_gemm_gemv": the skinny GEMM swap-AB ring GEMMs (qkv m 16, o / pooler
// m 32 and the nearby m of their buckets) and the m = 1 packed12_gemv_run of o / pooler /
// the unpooler slice. Entry points take raw pointers (int64) and the CUDA stream and
// return a cudaError_t (or -1 for an unsupported shape); the Python side checks the code.

namespace
{
	namespace instances = okc::proj::skinny_gemm_instances;

	// index = the Python _SKINNY_GEMM_INSTANCES table's; any m <= TOKEN_ROWS
	constexpr instances::InstanceEntry INSTANCES[] = {
		instances::MakeEntry<instances::QkvTokens16>(),
		instances::MakeEntry<instances::PoolerTokens32>(),
		instances::MakeEntry<instances::OProjectionTokens32>(),
	};
}

int64_t skinny_gemm_run(int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t exponent_base_bytes, int64_t tokens,
	int64_t output_rows, int64_t k, int64_t stream)
{
	return instances::RunEntry(INSTANCES[index], weights, x, out, table, table_rows, exponent_base_bytes, tokens, output_rows, k, stream);
}

// Whether instance `index` fits an escape table of table_rows entries per CTA.
bool skinny_gemm_fits(int64_t index, int64_t table_rows)
{
	return INSTANCES[index].fits(static_cast<i32>(table_rows));
}

// The packing geometry of instance `index`.
std::vector<int64_t> skinny_gemm_geometry(int64_t index)
{
	return INSTANCES[index].geometry();
}

// m = 1 (packed12_gemv.cuh, 2 rows per CTA): o (64 compute threads, K 1024), pooler
// (512, K 8192) and the unpooler's 1024-row slice (128, K 4096)
int64_t packed12_gemv_run(int64_t low, int64_t codes, int64_t x, int64_t table, int64_t table_rows, int64_t out, int64_t exponent_base_bytes, int64_t output_rows,
	int64_t k, int64_t stream)
{
	namespace packed12_gemv = okc::proj::packed12_gemv;
	const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
	auto run = [&]<i32 COMPUTE_THREADS, i32 K>()
	{
		packed12_gemv::Params<COMPUTE_THREADS / 32 + 1> params{};
		params.low = reinterpret_cast<const u8*>(low);
		params.codes = reinterpret_cast<const u8*>(codes);
		params.x = reinterpret_cast<const __nv_bfloat16*>(x);
		params.table = reinterpret_cast<const int2*>(table);
		params.table_rows = static_cast<i32>(table_rows);
		params.out = reinterpret_cast<__nv_bfloat16*>(out);
		params.exponent_base_bytes = static_cast<u32>(exponent_base_bytes);
		packed12_gemv::Launch<2, COMPUTE_THREADS, K>(params, static_cast<i32>(output_rows), cuda_stream);
	};

	if (k == 1024)
	{
		run.template operator()<64, 1024>();
	}
	else if (k == 8192)
	{
		run.template operator()<512, 8192>();
	}
	else if (k == 4096)
	{
		run.template operator()<128, 4096>();
	}
	else
	{
		return -1;
	}

	return static_cast<int64_t>(cudaGetLastError());
}

'''
)

_SKINNY_GEMM_GEMV_DECLARATIONS = r'''// skinny_gemm_and_gemv_declarations.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdint.h>

#include <vector>

int64_t skinny_gemm_run(int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t base4, int64_t m,
	int64_t n, int64_t k, int64_t stream);
bool skinny_gemm_fits(int64_t index, int64_t table_rows);
std::vector<int64_t> skinny_gemm_geometry(int64_t index);
int64_t packed12_gemv_run(int64_t low, int64_t codes, int64_t x, int64_t table, int64_t table_rows, int64_t out, int64_t base4, int64_t n,
	int64_t k, int64_t stream);

'''

_CORE_WGMMA_CUH = r'''// core/wgmma.cuh
// wgmma group control and shared-memory matrix descriptors, sm_90a. The mma_async wrappers themselves are in
// wgmma_ops.cuh.
//
// Register pins are empty asm statements that bind registers as in/out operands: with the memory clobber (base
// name) they also order against memory operations; volatile keeps them in program order, so ptxas cannot move a
// use of the bound registers across an asynchronous wgmma boundary (fence / commit / wait) or rematerialize them
// elsewhere.

namespace okc::ptx
{
	__device__ __forceinline__ void WgmmaFence()
	{
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void WgmmaCommit()
	{
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
	}

	// Waits until at most PENDING committed wgmma groups of this warpgroup are in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void WgmmaWait()
	{
		asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(PENDING) : "memory");
	}

	enum class Swizzle : u32
	{
		None = 0,
		B128 = 1,
		B64 = 2,
		B32 = 3
	};

	// Shared-memory matrix descriptor: start address, leading / stride byte offsets (bytes, multiples of 16) and the
	// swizzle mode. K-major swizzled tiles ignore the leading byte offset (pass 0, or 16 for an encoded 1).
	template<Swizzle SWIZZLE>
	__device__ __forceinline__ u64 SmemDescriptor(u32 address, u32 leading_bytes, u32 stride_bytes)
	{
		return static_cast<u64>((address & 0x3FFFF) >> 4) | (static_cast<u64>((leading_bytes & 0x3FFFF) >> 4) << 16)
			| (static_cast<u64>((stride_bytes & 0x3FFFF) >> 4) << 32) | (static_cast<u64>(SWIZZLE) << 62);
	}

	__device__ __forceinline__ void PinF32(f32& x)
	{
		asm volatile("" : "+f"(x)::"memory");
	}

	template<i32 COUNT>
	__device__ __forceinline__ void PinF32(f32* x)
	{
#pragma unroll
		for (i32 i = 0; i < COUNT; ++i)
		{
			PinF32(x[i]);
		}
	}

	// Zeros ptxas cannot constant-fold: an accumulator initialized from these stays a register (no specialized
	// first wgmma, no hoisted zeroing).
	__device__ __forceinline__ f32 OpaqueZeroF32()
	{
		f32 x;
		asm volatile("mov.b32 %0, 0;" : "=f"(x));
		return x;
	}
}

'''
_CORE_WGMMA_OPS_CUH = r'''// core/wgmma_ops.cuh
// wgmma.mma_async wrappers, sm_90a: D[64 x N] (+)= A[64 x K] * B[K x N], one wrapper per (family, N). Every
// accumulator element is bound as its own asm operand, so the register allocator keeps the whole tile in registers
// across the asynchronous group.
//
// Families (Rs: A from registers; B always a descriptor):
//   (Ss: A from a shared-memory descriptor)
//   WgmmaBf16Rs<N>          bf16, D += A * B (scale-d immediate 1)
//   WgmmaBf16Ss<N>          bf16, both operands in shared memory, D += A * B
// B operands are K-major unless noted. Accumulator layout: the PTX wgmma fragment order.
// One instantiation per OKC_WGMMA_* line below.

// Operand-string and operand-list tables: OKC_WG_L<n> = "%0, ..., %n-1", OKC_WG_OPS<n>(C, X) = C(X[0]), ...

#define OKC_WG_S0 "%0, %1, %2, %3"
#define OKC_WG_S4 "%4, %5, %6, %7"
#define OKC_WG_S8 "%8, %9, %10, %11"
#define OKC_WG_S12 "%12, %13, %14, %15"
#define OKC_WG_S16 "%16, %17, %18, %19"
#define OKC_WG_S20 "%20, %21, %22, %23"
#define OKC_WG_S24 "%24, %25, %26, %27"
#define OKC_WG_S28 "%28, %29, %30, %31"
#define OKC_WG_S32 "%32, %33, %34, %35"
#define OKC_WG_S36 "%36, %37, %38, %39"
#define OKC_WG_S40 "%40, %41, %42, %43"
#define OKC_WG_S44 "%44, %45, %46, %47"
#define OKC_WG_S48 "%48, %49, %50, %51"
#define OKC_WG_S52 "%52, %53, %54, %55"
#define OKC_WG_S56 "%56, %57, %58, %59"
#define OKC_WG_S60 "%60, %61, %62, %63"
#define OKC_WG_S64 "%64, %65, %66, %67"
#define OKC_WG_S68 "%68, %69, %70, %71"
#define OKC_WG_S72 "%72, %73, %74, %75"
#define OKC_WG_S76 "%76, %77, %78, %79"
#define OKC_WG_S80 "%80, %81, %82, %83"
#define OKC_WG_S84 "%84, %85, %86, %87"
#define OKC_WG_S88 "%88, %89, %90, %91"
#define OKC_WG_S92 "%92, %93, %94, %95"
#define OKC_WG_S96 "%96, %97, %98, %99"
#define OKC_WG_S100 "%100, %101, %102, %103"
#define OKC_WG_S104 "%104, %105, %106, %107"
#define OKC_WG_S108 "%108, %109, %110, %111"
#define OKC_WG_S112 "%112, %113, %114, %115"
#define OKC_WG_S116 "%116, %117, %118, %119"
#define OKC_WG_S120 "%120, %121, %122, %123"
#define OKC_WG_S124 "%124, %125, %126, %127"
#define OKC_WG_O4(C, X, I) C(X[I]), C(X[I + 1]), C(X[I + 2]), C(X[I + 3])
#define OKC_WG_L4 OKC_WG_S0
#define OKC_WG_OPS4(C, X) OKC_WG_O4(C, X, 0)
#define OKC_WG_L8 OKC_WG_L4 ", " OKC_WG_S4
#define OKC_WG_OPS8(C, X) OKC_WG_OPS4(C, X), OKC_WG_O4(C, X, 4)
#define OKC_WG_L12 OKC_WG_L8 ", " OKC_WG_S8
#define OKC_WG_OPS12(C, X) OKC_WG_OPS8(C, X), OKC_WG_O4(C, X, 8)
#define OKC_WG_L16 OKC_WG_L12 ", " OKC_WG_S12
#define OKC_WG_OPS16(C, X) OKC_WG_OPS12(C, X), OKC_WG_O4(C, X, 12)
#define OKC_WG_L20 OKC_WG_L16 ", " OKC_WG_S16
#define OKC_WG_OPS20(C, X) OKC_WG_OPS16(C, X), OKC_WG_O4(C, X, 16)
#define OKC_WG_L24 OKC_WG_L20 ", " OKC_WG_S20
#define OKC_WG_OPS24(C, X) OKC_WG_OPS20(C, X), OKC_WG_O4(C, X, 20)
#define OKC_WG_L28 OKC_WG_L24 ", " OKC_WG_S24
#define OKC_WG_OPS28(C, X) OKC_WG_OPS24(C, X), OKC_WG_O4(C, X, 24)
#define OKC_WG_L32 OKC_WG_L28 ", " OKC_WG_S28
#define OKC_WG_OPS32(C, X) OKC_WG_OPS28(C, X), OKC_WG_O4(C, X, 28)
#define OKC_WG_L36 OKC_WG_L32 ", " OKC_WG_S32
#define OKC_WG_OPS36(C, X) OKC_WG_OPS32(C, X), OKC_WG_O4(C, X, 32)
#define OKC_WG_L64 \
	OKC_WG_L36 ", " OKC_WG_S36 ", " OKC_WG_S40 ", " OKC_WG_S44 ", " OKC_WG_S48 ", " OKC_WG_S52 \
	", " OKC_WG_S56 ", " OKC_WG_S60
#define OKC_WG_OPS64(C, X) OKC_WG_OPS36(C, X), OKC_WG_O4(C, X, 36), OKC_WG_O4(C, X, 40), OKC_WG_O4(C, X, 44), \
	OKC_WG_O4(C, X, 48), OKC_WG_O4(C, X, 52), OKC_WG_O4(C, X, 56), OKC_WG_O4(C, X, 60)
#define OKC_WG_L80 OKC_WG_L64 ", " OKC_WG_S64 ", " OKC_WG_S68 ", " OKC_WG_S72 ", " OKC_WG_S76
#define OKC_WG_OPS80(C, X) OKC_WG_OPS64(C, X), OKC_WG_O4(C, X, 64), OKC_WG_O4(C, X, 68), OKC_WG_O4(C, X, 72), \
	OKC_WG_O4(C, X, 76)
#define OKC_WG_L84 OKC_WG_L80 ", " OKC_WG_S80
#define OKC_WG_OPS84(C, X) OKC_WG_OPS80(C, X), OKC_WG_O4(C, X, 80)
#define OKC_WG_L96 OKC_WG_L84 ", " OKC_WG_S84 ", " OKC_WG_S88 ", " OKC_WG_S92
#define OKC_WG_OPS96(C, X) OKC_WG_OPS84(C, X), OKC_WG_O4(C, X, 84), OKC_WG_O4(C, X, 88), OKC_WG_O4(C, X, 92)
#define OKC_WG_L128 \
	OKC_WG_L96 ", " OKC_WG_S96 ", " OKC_WG_S100 ", " OKC_WG_S104 ", " OKC_WG_S108 ", " OKC_WG_S112 \
	", " OKC_WG_S116 ", " OKC_WG_S120 ", " OKC_WG_S124
#define OKC_WG_OPS128(C, X) OKC_WG_OPS96(C, X), OKC_WG_O4(C, X, 96), OKC_WG_O4(C, X, 100), OKC_WG_O4(C, X, 104), \
	OKC_WG_O4(C, X, 108), OKC_WG_O4(C, X, 112), OKC_WG_O4(C, X, 116), OKC_WG_O4(C, X, 120), \
	OKC_WG_O4(C, X, 124)

namespace okc::ptx
{
	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16Rs(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_BF16_RS(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16Rs<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_RS(64, 32, "{%32, %33, %34, %35}, %36, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(128, 64, "{%64, %65, %66, %67}, %68, 1, 1, 1, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16Ss(f32* acc, u64 desc_a, u64 desc_b);

#define OKC_WGMMA_BF16_SS(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16Ss<N>(f32* acc, u64 desc_a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "l"(desc_a), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_SS(32, 16, "%16, %17, 1, 1, 1, 0, 0")
	OKC_WGMMA_BF16_SS(64, 32, "%32, %33, 1, 1, 1, 0, 0")
	OKC_WGMMA_BF16_SS(128, 64, "%64, %65, 1, 1, 1, 0, 0")
	OKC_WGMMA_BF16_SS(256, 128, "%128, %129, 1, 1, 1, 0, 0")
}

'''
_GEMM_PACKED12_WGMMA_GEMM_CUH = r'''// gemm/packed12_wgmma_gemm.cuh
// packed12 wgmma GEMM: out[TOKENS, N] (BF16) = x[TOKENS, K] (BF16) @ W[N, K]^T with W
// stored as lossless 12-bit codes and decoded straight into the A registers of RS wgmma
// (A in registers, B in shared memory; swap-AB: 64 weight rows = wgmma M, tokens =
// wgmma N).
//
// Operating model (everything is a compile-time constant of Config):
//   grid:     ROW_TILES x SPLIT CTAs (SPLIT 1 or 2), one per SM (288 threads). CTA b owns row tile b / SPLIT (64 rows)
//             and the K range of rank b % SPLIT (clusters of 2 along x when SPLIT = 2): rank r streams stages
//             [r * STAGES / SPLIT, (r + 1) * STAGES / SPLIT) of 128 k each.
//   warps:    0-3 consumer warpgroup 0, 4-7 consumer warpgroup 1, 8 producer warp.
//   ring:     SLOTS slots, each = one 12 KB W page (64 rows x 128 k x 12 bit; one bulk copy by producer lane 0,
//             evict_first) + the x tile [2 k-slices][TOKENS][64 k] BF16 in the 128 B swizzle (one 3-D TMA box,
//             evict_last). full[slot]: count 1. empty[slot]: count 4, one arrive per warp of the consuming warpgroup
//             after its wgmma.wait_group 0.
//   consume:  local stage i goes to warpgroup i & 1, which owns an FP32 accumulator (64 x TOKENS); while one
//             warpgroup's MMAs run, the other waits / loads / decodes. Per stage and thread: 6 conflict-free LDS.128
//             (its 96 B of the page), 8 x Decode8 into 32 A registers, wgmma.fence, 8 x wgmma m64nTOKENSk16 RS,
//             commit, wait 0, release.
//   escapes:  weights whose exponent lies outside the 8-exponent window decode to a wrong value w_dec (sign and low
//             byte exact, exponent clamped). The consuming warpgroup copies, for every escape of its stage, the x column
//             x[:, k] out of the slot into Xg [G][TOKENS] between its wgmma issue and its wait (the MMAs run meanwhile),
//             and after the exchange each consumer adds x[:, k] * w_true - x[:, k] * w_dec (two FP32 FMAs) to its half's
//             sums, one escape per row quad and round. That is exact for a token whose x has one nonzero entry.
//             Under BF16_PARTIALS that entry must be a power of two, since the x * w_dec it removes may have been rounded
//             in the exchange.
//             The CTA's escape tables ride on stage 0's barrier (bulk copy outside the ring). Other places cost
//             more: a per-stage register patch (every hit delays its warpgroup's MMA issue), the same copy in the producer
//             warp (refill delay).
//   epilogue: the two warpgroups exchange token halves through the idle ring (fragment-order float4), each adds its
//             half and its escape corrections.
//             BF16_PARTIALS: the halves are exchanged rounded to BF16, half the bytes.
//             SPLIT 1: BF16 conversion, stmatrix.trans into a swizzled token-major staging tile, 16 B stores (128 B per
//             token row).
//             SPLIT 2: rank r owns token half r; the other warpgroup ships its half, rounded to BF16 under BF16_PARTIALS,
//             with one bulk copy (shared::cta -> shared::cluster) into the peer's receive buffer (one transaction mbarrier
//             per CTA, armed before the cluster arrive); the owner adds it, converts and stores as SPLIT 1 does.
// Invariants:
//   - escape tables, Xg and the receive buffer never alias a ring slot (the ring may be written until the end);
//   - a stage's escape columns are gathered before its warpgroup releases the slot, and Xg is read only after the
//     epilogue's consumer barrier;
//   - the receive mbarrier is initialised and armed (expect_tx = the bytes the peers push) BEFORE this CTA's cluster
//     arrive, and no CTA pushes before its cluster wait (so every peer's barrier exists); an owner leaves only after
//     its receive barrier completed, so no push targets an exited CTA;
//   - slot 0 is refilled only after all of warpgroup 1 passed its one wait on full_bars[0] parity 0 (first_bar): warpgroup 0's
//     release of stage 0 does not prove that, and a refill flips the phase back under a late warp (lost wakeup, deadlock);
//   - the producer issues exactly the rank's stage count; consumers consume all of them before the epilogue reuses
//     the ring (the first named barrier of the epilogue orders the last wgmma reads before any reuse).

namespace okc::packed12_wgmma
{
	constexpr i32 ROWS = 64;
	constexpr i32 STAGE_K = 128;
	constexpr i32 PAGE_BYTES = ROWS * STAGE_K * 3 / 2;
	constexpr i32 CONSUMER_THREADS = 256;
	constexpr i32 THREADS = CONSUMER_THREADS + 32;
	constexpr i32 PRODUCER_WARP = CONSUMER_THREADS / 32;
	// the size of the empty trace parameter: one per warp, 8 consumers then the producer
	constexpr i32 TRACE_LANES = THREADS / 32;
	constexpr i32 SMEM_LIMIT = 232448 - 1024; // this GPU's opt-in shared memory per CTA (227 KB), less 1 KB of margin
	// escape capacity per CTA (Xg columns) and per weight row (correction rounds); prepare() falls back beyond it
	constexpr i32 GATHER_MAX = 96;
	constexpr i32 ROUNDS_MAX = 8;
	// escape table words: gather[GATHER_MAX] (local stage << 8 | k in stage, sorted, 0xFFFFFFFF = none),
	// rounds[4] (correction rounds per 16-row block), fix[64 rows][ROUNDS_MAX] (Xg column or 0xFFFFFFFF),
	// minus_decoded[64 rows][ROUNDS_MAX] (-w_dec, FP32 bits), true[64 rows][ROUNDS_MAX] (w_true, FP32 bits)
	constexpr i32 TABLE_GATHER = 0;
	// gather[GATHER_MAX + 4]: warpgroup 0's entries (even local stages), then warpgroup 1's, then sentinels
	constexpr i32 TABLE_ROUNDS = GATHER_MAX + 4;
	// rounds[4], then the index of warpgroup 1's first gather entry
	constexpr i32 TABLE_WARPGROUP1 = TABLE_ROUNDS + 4;
	constexpr i32 TABLE_FIX = TABLE_ROUNDS + 8;
	constexpr i32 TABLE_MINUS_DECODED = TABLE_FIX + ROWS * ROUNDS_MAX;
	constexpr i32 TABLE_TRUE = TABLE_MINUS_DECODED + ROWS * ROUNDS_MAX;
	constexpr i32 TABLE_WORDS = (TABLE_TRUE + ROWS * ROUNDS_MAX + 3) & ~3;
	constexpr i32 TABLE_BYTES = TABLE_WORDS * 4;

	// What an instance leaves at its default. An instance derives from this and sets TOKENS, N, K and SPLIT (1 or 2); the
	// kernel takes it as Config<Instance>.
	struct ConfigDefaults
	{
		// SLOTS is even: at odd SLOTS the two warpgroups share each slot and a refill's arrive faults (Warp Illegal
		// Instruction, 3 slots in every arrive ordering; none at 2 or 4)
		static constexpr i32 SLOTS = 4;
		static constexpr bool PDL = false; // a programmatic dependent launch
	};

	template<class Instance>
	struct Config : Instance
	{
		using Instance::K;
		using Instance::OUTPUT_ROWS;
		using Instance::SLOTS;
		using Instance::SPLIT;
		using Instance::TOKENS;
		static constexpr i32 ROW_TILES = OUTPUT_ROWS / ROWS;
		static constexpr i32 CTAS = ROW_TILES * SPLIT;
		static constexpr i32 STAGES = K / STAGE_K;
		static constexpr i32 X_BYTES = TOKENS * STAGE_K * 2;
		static constexpr i32 SLOT_BYTES = PAGE_BYTES + X_BYTES;
		static constexpr i32 ACCUMULATORS = TOKENS / 2;
		static constexpr i32 RING_BYTES = SLOTS * SLOT_BYTES;
		// epilogue scratch inside the idle ring: exchange halves (FP32) (+ SPLIT 2: the shipped half) + staging (BF16)
		static constexpr i32 EXCHANGE_BYTES = ACCUMULATORS * 128 * 4;
		static constexpr i32 STAGING_BYTES = TOKENS * ROWS * 2;
		// partial sums rounded to BF16 before they are combined, in the pair split only: it ships the most, and without a
		// ship the extra rounding buys little
		static constexpr bool BF16_PARTIALS = SPLIT == 2;
		static constexpr i32 SHIP_BYTES = BF16_PARTIALS ? EXCHANGE_BYTES / 4 : EXCHANGE_BYTES / 2;
		// outside the ring: receive buffer, escape table, Xg
		static constexpr i32 RECEIVE_BYTES =
			SPLIT == 2 ? SHIP_BYTES :
			0;
		static constexpr i32 RECEIVE_OFFSET = RING_BYTES;
		static constexpr i32 TABLE_OFFSET = RECEIVE_OFFSET + RECEIVE_BYTES;
		static constexpr i32 X_GATHER_OFFSET = TABLE_OFFSET + TABLE_BYTES;
		static constexpr i32 X_GATHER_BYTES = GATHER_MAX * TOKENS * 2;
		static constexpr i32 SMEM_BYTES = X_GATHER_OFFSET + X_GATHER_BYTES + 1024;

		static_assert(OUTPUT_ROWS % ROWS == 0 && K % STAGE_K == 0, "64-row tiles and 128-k stages");
		static_assert(TOKENS % 16 == 0 && TOKENS <= 256, "token count: multiple of 16 (two halves of n8 blocks)");
		static_assert(EXCHANGE_BYTES + (SPLIT == 2 ? EXCHANGE_BYTES / 2 + 1024 : 0) + STAGING_BYTES <= RING_BYTES,
			"epilogue scratch fits the ring");
		static_assert(SMEM_BYTES <= SMEM_LIMIT, "shared memory");
		static_assert(STAGES / SPLIT >= 2, "both warpgroups get stages");
		// odd: a slot's stages alternate between the warpgroups, so one can poll a slot two phases ahead, where the parity
		// wait (current or preceding phase only) passes on the old phase: stale data, then an over-arrival on the refill
		static_assert(SLOTS % 2 == 0, "each slot belongs to one warpgroup");
		static_assert(SPLIT == 1 || SPLIT == 2, "no split or a pair split");
	};

	struct Params
	{
		const u8* weights = nullptr; // [STAGES][ROW_TILES][PAGE_BYTES] stage-major 12-bit pages
		const u32* tables = nullptr; // [CTAS][TABLE_WORDS] escape tables
		const __nv_bfloat16* x = nullptr;
		__nv_bfloat16* out = nullptr;          // [TOKENS][N]
		u32 exponent_base_bytes = 0;                         // exponent window base replicated in 4 bytes
		okc::TraceHandle<TRACE_LANES> trace{}; // an empty type here
	};

	template<class KernelConfig>
	using KernelParams =
		Params
		;

	// Producer lane 0's copies: a W page, then the x box of a stage. The caller has armed the slot's full barrier.
	template<class KernelConfig>
	__device__ __forceinline__ void IssuePage(
		const Params& params, u32 slot_address, u32 full_bar, i32 stage, i32 tile, u64 weight_policy)
	{
		ptx::BulkLoadHint(slot_address, params.weights + (static_cast<u64>(stage) * KernelConfig::ROW_TILES + tile) * PAGE_BYTES, PAGE_BYTES,
			full_bar, weight_policy);
	}

	__device__ __forceinline__ void IssueX(const CUtensorMap* x_map, u32 slot_address, u32 full_bar, i32 stage, u64 x_policy)
	{
		ptx::TmaLoad3dHint(slot_address + PAGE_BYTES, x_map, full_bar, 0, 0, 2 * stage, x_policy);
	}

	// Producer warp, lane 0: refills every slot as soon as its stage is released.
	template<class KernelConfig>
	__device__ __forceinline__ void Produce(const Params& params, const CUtensorMap* x_map, u32 base, u64* full_bars, u64* empty_bars,
		u64* first_bar, i32 stage_begin, i32 count, i32 tile, okc::TraceRef<TRACE_LANES> trace)
	{
		const u64 weight_policy = ptx::EvictFirstPolicy();
		const u64 x_policy = ptx::EvictLastPolicy();
		i32 slot = 0;
		i32 phase = 0;
#pragma unroll 1
		for (i32 i = KernelConfig::SLOTS; i < count; ++i)
		{
			if (i == KernelConfig::SLOTS)
			{
				ptx::MbarWait(ptx::SharedAddress(first_bar), 0); // see Packed12WgmmaGemmKernel, the wait on full_bars[0]
			}
			ptx::MbarWait(ptx::SharedAddress(&empty_bars[slot]), phase);
			const u32 full_bar = ptx::SharedAddress(&full_bars[slot]), slot_address = base + slot * KernelConfig::SLOT_BYTES;
			ptx::MbarArriveExpectTx(full_bar, PAGE_BYTES + KernelConfig::X_BYTES);
			IssuePage<KernelConfig>(params, slot_address, full_bar, stage_begin + i, tile, weight_policy);
			IssueX(x_map, slot_address, full_bar, stage_begin + i, x_policy);
			if (++slot == KernelConfig::SLOTS)
			{
				slot = 0;
				phase ^= 1;
			}
		}
	}

	// Copies the x columns of this stage's escapes out of the slot into Xg (consumer warpgroup, between its wgmma
	// issue and its wait: off the per-stage chain). The CTA's gather list is sorted by local stage; each warpgroup
	// walks it with its own cursor and skips the other warpgroup's stages.
	template<class KernelConfig>
	__device__ __forceinline__ void GatherEscapes(const u8* shared, u32 x_offset, i32 stage, i32 thread, i32& cursor, u32& word)
	{
		const u32* table = reinterpret_cast<const u32*>(shared + KernelConfig::TABLE_OFFSET);
		__nv_bfloat16* x_gather = reinterpret_cast<__nv_bfloat16*>(const_cast<u8*>(shared) + KernelConfig::X_GATHER_OFFSET);
#pragma unroll 1
		while ((word >> 8) == static_cast<u32>(stage))
		{
			// the list is padded with sentinels: the next word is always readable, and fetched before the copy
			const u32 next_word = table[TABLE_GATHER + cursor + 1];
			const i32 k = static_cast<i32>(word & 127u);
			const i32 column = k & 63;
#pragma unroll
			for (i32 token = thread; token < KernelConfig::TOKENS; token += 128)
			{
				const i32 offset = (k >> 6) * (KernelConfig::TOKENS * 128) + token * 128 + (((column >> 3) ^ (token & 7)) << 4) + (column & 7) * 2;
				x_gather[cursor * KernelConfig::TOKENS + token] = *reinterpret_cast<const __nv_bfloat16*>(shared + x_offset + offset);
			}
			++cursor;
			word = next_word;
		}
	}

	// Adds the escape corrections x[:, k] * (w_true - w_dec) to this warp's rows of its token half (v = the kept
	// half after the exchange: v[4 token_block + 2 h + p] = (row 16 w + 8 h + g, token token_base + 8 token_block + 2 t + p)).
	template<class KernelConfig>
	__device__ __forceinline__ void CorrectEscapes(
		f32 (&half_sums)[KernelConfig::ACCUMULATORS / 2], const u8* shared, i32 lane, i32 warp_in_group, i32 token_base)
	{
		constexpr i32 HALF_BLOCKS = KernelConfig::TOKENS / 16;
		const u32* table = reinterpret_cast<const u32*>(shared + KernelConfig::TABLE_OFFSET);
		const __nv_bfloat16* x_gather = reinterpret_cast<const __nv_bfloat16*>(shared + KernelConfig::X_GATHER_OFFSET) + token_base + 2 * (lane & 3);
		const i32 rounds = static_cast<i32>(table[TABLE_ROUNDS + warp_in_group]);
		const i32 row0 = 16 * warp_in_group + (lane >> 2);
		// rolled: prefetching all rounds' table words in a fully unrolled form is slower (larger tail code)
#pragma unroll 1
		for (i32 correction_round = 0; correction_round < rounds; ++correction_round)
		{
#pragma unroll
			for (i32 row_half = 0; row_half < 2; ++row_half)
			{
				const i32 entry = (row0 + 8 * row_half) * ROUNDS_MAX + correction_round;
				const u32 column = table[TABLE_FIX + entry];
				if (column != 0xFFFFFFFFu)
				{
					const f32 minus_decoded = __uint_as_float(table[TABLE_MINUS_DECODED + entry]);
					const f32 true_weight = __uint_as_float(table[TABLE_TRUE + entry]);
					const __nv_bfloat16* x_column = x_gather + column * KernelConfig::TOKENS;
#pragma unroll
					for (i32 token_block = 0; token_block < HALF_BLOCKS; ++token_block)
					{
						const float2 values = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_column + 8 * token_block));
						// first remove x * w_dec, then add x * true_weight: see escapes in the header
						half_sums[4 * token_block + 2 * row_half] = fmaf(true_weight, values.x, fmaf(minus_decoded, values.x, half_sums[4 * token_block + 2 * row_half]));
						half_sums[4 * token_block + 2 * row_half + 1] = fmaf(true_weight, values.y, fmaf(minus_decoded, values.y, half_sums[4 * token_block + 2 * row_half + 1]));
					}
				}
			}
		}
	}

	// This warp's half tile, rounded to BF16, into the staging tile [TOKENS][64 rows] at `staging` (128 B per token, 16 B chunk
	// c of token t at chunk c ^ (t & 7)); v[4 token_block + 2 h + p] is (row 16 warp + 8 h + g, token token0 + 8 token_block + 2 t + p).
	template<i32 HALF_BLOCKS>
	__device__ __forceinline__ void StageHalfTile(const f32* half_sums, u32 staging, i32 chunk, i32 token0)
	{
#pragma unroll
		for (i32 token_block = 0; token_block < HALF_BLOCKS; ++token_block)
		{
			const i32 token = token0 + 8 * token_block;
			ptx::StMatrixX2Trans(staging + token * 128 + ((chunk ^ (token & 7)) << 4), ptx::PackBf16(half_sums[4 * token_block], half_sums[4 * token_block + 1]),
				ptx::PackBf16(half_sums[4 * token_block + 2], half_sums[4 * token_block + 3]));
		}
	}

	// A partial's four floats as the epilogue passes them on
	// (FP32, or under BF16_PARTIALS the BF16 pairs)
	template<class KernelConfig>
	using PartialSlot =
		std::conditional_t<KernelConfig::BF16_PARTIALS, uint2,
		float4
		>
		;

	template<class KernelConfig>
	__device__ __forceinline__ PartialSlot<KernelConfig> PackPartial(f32 value0, f32 value1, f32 value2, f32 value3)
	{
		if constexpr (KernelConfig::BF16_PARTIALS)
		{
			return make_uint2(ptx::PackBf16(value0, value1), ptx::PackBf16(value2, value3));
		}
		else
		{
			return make_float4(value0, value1, value2, value3);
		}
	}

	__device__ __forceinline__ float4 UnpackPartial(const float4& slot)
	{
		return slot;
	}

	// A BF16 is the high half of the FP32 of the same value.
	__device__ __forceinline__ float4 UnpackPartial(const uint2& slot)
	{
		return make_float4(__uint_as_float(slot.x << 16), __uint_as_float(slot.x & 0xFFFF0000u), __uint_as_float(slot.y << 16),
			__uint_as_float(slot.y & 0xFFFF0000u));
	}

	// Epilogue, one code path for both warpgroups (it runs once per CTA from a cold instruction cache: every KB of
	// one-shot SASS costs time, so nothing here is instantiated per warpgroup). Accumulator fragment: acc[4 j + 2 h
	// + p] = (row 16 w + 8 h + g, token 8 j + 2 t + p), g = lane / 4, t = lane % 4. Warpgroup `warpgroup` finishes token
	// half `warpgroup`: it gives the other half to its partner through the idle ring (fragment-order float4), adds the
	// partner's share of its own half (selected into v without runtime array indexing), adds the escape corrections,
	// then stores (SPLIT 1) or reduces across the cluster (SPLIT 2).
	template<class KernelConfig>
	__device__ __forceinline__ void RunEpilogue(f32 (&acc)[KernelConfig::ACCUMULATORS], u8* shared, u32 base, u32 receive_bar, i32 rank, i32 warpgroup, i32 lane,
		i32 warp_in_group, i32 thread, i32 tile, const KernelParams<KernelConfig>& params,
		okc::TraceRef<TRACE_LANES> trace)
	{
		constexpr i32 HALF_ACCUMULATORS = KernelConfig::ACCUMULATORS / 2;
		constexpr i32 HALF_BLOCKS = KernelConfig::TOKENS / 16;
		const bool upper = warpgroup != 0;
		const i32 token_base = warpgroup * (KernelConfig::TOKENS / 2);
		using Slot = PartialSlot<KernelConfig>;
		Slot* exchange = reinterpret_cast<Slot*>(shared);
		ptx::NamedBarrierSync(1, CONSUMER_THREADS);
#pragma unroll
		for (i32 block = 0; block < HALF_ACCUMULATORS / 4; ++block)
		{
			const i32 j = 4 * block;
			// no runtime index into acc: it would go to the stack
			exchange[((warpgroup ^ 1) * (HALF_ACCUMULATORS / 4) + block) * 128 + thread] = upper
				? PackPartial<KernelConfig>(acc[j], acc[j + 1], acc[j + 2], acc[j + 3])
				: PackPartial<KernelConfig>(acc[HALF_ACCUMULATORS + j], acc[HALF_ACCUMULATORS + j + 1], acc[HALF_ACCUMULATORS + j + 2], acc[HALF_ACCUMULATORS + j + 3]);
		}
		// also orders both warpgroups' escape gathers before Xg is read
		ptx::NamedBarrierSync(1, CONSUMER_THREADS);
		f32 half_sums[HALF_ACCUMULATORS];
#pragma unroll
		for (i32 block = 0; block < HALF_ACCUMULATORS / 4; ++block)
		{
			const i32 j = 4 * block;
			const float4 other = UnpackPartial(exchange[(warpgroup * (HALF_ACCUMULATORS / 4) + block) * 128 + thread]);
			half_sums[j] = (upper ? acc[HALF_ACCUMULATORS + j] : acc[j]) + other.x;
			half_sums[j + 1] = (upper ? acc[HALF_ACCUMULATORS + j + 1] : acc[j + 1]) + other.y;
			half_sums[j + 2] = (upper ? acc[HALF_ACCUMULATORS + j + 2] : acc[j + 2]) + other.z;
			half_sums[j + 3] = (upper ? acc[HALF_ACCUMULATORS + j + 3] : acc[j + 3]) + other.w;
		}
		CorrectEscapes<KernelConfig>(half_sums, shared, lane, warp_in_group, token_base);
		if constexpr (KernelConfig::SPLIT == 2)
		{
			// Pair split: rank r owns token half r, i.e. exactly what warpgroup r holds after the exchange. Warpgroup
			// 1 - r ships its half (fragment order, float4 [q][thread]) to the peer, whose owner warpgroup has the same
			// index 1 - r and thread mapping, with one bulk DSMEM copy;
			// warpgroup r adds the peer's half thread for thread and stores full 128 B token rows as SPLIT 1 does.
			if (warpgroup != rank)
			{
				Slot* send = reinterpret_cast<Slot*>(shared + KernelConfig::EXCHANGE_BYTES);
#pragma unroll
				for (i32 block = 0; block < HALF_ACCUMULATORS / 4; ++block)
				{
					send[block * 128 + thread] = PackPartial<KernelConfig>(half_sums[4 * block], half_sums[4 * block + 1], half_sums[4 * block + 2], half_sums[4 * block + 3]);
				}
				ptx::FenceProxyAsync();
				ptx::NamedBarrierSync(2 + warpgroup, 128);
				ptx::ClusterWaitAcquire();
				if (thread == 0)
				{
					ptx::BulkToPeer(ptx::MapShared(base + KernelConfig::RECEIVE_OFFSET, rank ^ 1), base + KernelConfig::EXCHANGE_BYTES, KernelConfig::SHIP_BYTES,
						ptx::MapShared(receive_bar, rank ^ 1));
					ptx::BulkCommit();
					// this CTA stays alive (its owner warpgroup waits for the peer), but the source must be read first
					ptx::BulkWaitRead<0>();
				}
				return;
			}
			ptx::ClusterWaitAcquire();
			ptx::MbarWaitCluster(receive_bar, 0);
			const Slot* received = reinterpret_cast<const Slot*>(shared + KernelConfig::RECEIVE_OFFSET);
#pragma unroll
			for (i32 block = 0; block < HALF_ACCUMULATORS / 4; ++block)
			{
				const float4 other = UnpackPartial(received[block * 128 + thread]);
				half_sums[4 * block] += other.x;
				half_sums[4 * block + 1] += other.y;
				half_sums[4 * block + 2] += other.z;
				half_sums[4 * block + 3] += other.w;
			}
			const u32 staging = base + KernelConfig::EXCHANGE_BYTES + KernelConfig::EXCHANGE_BYTES / 2 + 1024;
			const u8* staging_pointer = shared + KernelConfig::EXCHANGE_BYTES + KernelConfig::EXCHANGE_BYTES / 2 + 1024;
			StageHalfTile<HALF_BLOCKS>(half_sums, staging, 2 * warp_in_group + ((lane >> 3) & 1), lane & 7);
			ptx::NamedBarrierSync(2 + warpgroup, 128);
			const uint4* staged = reinterpret_cast<const uint4*>(staging_pointer);
#pragma unroll
			for (i32 index = thread; index < KernelConfig::TOKENS * 4; index += 128)
			{
				const i32 token = index >> 3;
				const i32 row_chunk = index & 7;
				*reinterpret_cast<uint4*>(params.out + static_cast<u64>(token_base + token) * KernelConfig::OUTPUT_ROWS + tile * ROWS + row_chunk * 8) =
					staged[token * 8 + (row_chunk ^ (token & 7))];
			}
		}
		else
		{
			const u32 staging = base + KernelConfig::EXCHANGE_BYTES;
			StageHalfTile<HALF_BLOCKS>(half_sums, staging, 2 * warp_in_group + ((lane >> 3) & 1), token_base + (lane & 7));
			ptx::NamedBarrierSync(1, CONSUMER_THREADS);
			const uint4* staged = reinterpret_cast<const uint4*>(shared + KernelConfig::EXCHANGE_BYTES);
			{
#pragma unroll
				for (i32 index = warpgroup * 128 + thread; index < KernelConfig::TOKENS * 8; index += CONSUMER_THREADS)
				{
					const i32 token = index >> 3;
					const i32 row_chunk = index & 7;
					*reinterpret_cast<uint4*>(params.out + static_cast<u64>(token) * KernelConfig::OUTPUT_ROWS + tile * ROWS + row_chunk * 8) =
						staged[token * 8 + (row_chunk ^ (token & 7))];
				}
			}
		}
	}

	template<class KernelConfig>
	__global__ void __launch_bounds__(THREADS, 1) Packed12WgmmaGemmKernel(
		const __grid_constant__ CUtensorMap x_map, const KernelParams<KernelConfig> params)
	{
		extern __shared__ __align__(1024) u8 shared_raw[];
		__shared__ __align__(8) u64 full_bars[KernelConfig::SLOTS];
		__shared__ __align__(8) u64 empty_bars[KernelConfig::SLOTS];
		__shared__ __align__(8) u64 receive_bar;
		__shared__ __align__(8) u64 first_bar;
		const u32 raw_address = ptx::SharedAddress(shared_raw);
		const u32 base = (raw_address + 1023u) & ~1023u;
		u8* shared = shared_raw + (base - raw_address);
		const i32 warp = static_cast<i32>(threadIdx.x) >> 5;
		const i32 lane = static_cast<i32>(threadIdx.x) & 31;
		const i32 rank = KernelConfig::SPLIT > 1 ? static_cast<i32>(blockIdx.x) % KernelConfig::SPLIT : 0;
		const i32 tile = static_cast<i32>(blockIdx.x) / KernelConfig::SPLIT;
		const i32 stage_begin = rank * KernelConfig::STAGES / KernelConfig::SPLIT;
		const i32 count = (rank + 1) * KernelConfig::STAGES / KernelConfig::SPLIT - stage_begin;

		if (warp == PRODUCER_WARP)
		{
			if (lane == 0)
			{
				for (i32 slot = 0; slot < KernelConfig::SLOTS; ++slot)
				{
					ptx::MbarInit(ptx::SharedAddress(&full_bars[slot]), 1);
					ptx::MbarInit(ptx::SharedAddress(&empty_bars[slot]), 4);
				}
				ptx::MbarInit(ptx::SharedAddress(&first_bar), 4);
				if constexpr (KernelConfig::SPLIT > 1)
				{
					ptx::MbarInit(ptx::SharedAddress(&receive_bar), 1);
				}
				ptx::FenceMbarrierInit();
				if constexpr (KernelConfig::SPLIT > 1)
				{
					// armed before this CTA's cluster arrive: peers push only after their cluster wait
					ptx::MbarArriveExpectTx(ptx::SharedAddress(&receive_bar), KernelConfig::SHIP_BYTES);
				}

				const u64 weight_policy = ptx::EvictFirstPolicy();
				const u64 x_policy = ptx::EvictLastPolicy();
#pragma unroll 1
				for (i32 i = 0; i < KernelConfig::SLOTS && i < count; ++i)
				{
					const u32 full_bar = ptx::SharedAddress(&full_bars[i]), slot_address = base + i * KernelConfig::SLOT_BYTES;
					{
						// the barrier expects the x box too; stage 0 carries the escape table
						ptx::MbarArriveExpectTx(full_bar, PAGE_BYTES + (i == 0 ? TABLE_BYTES : 0) + KernelConfig::X_BYTES);
						IssuePage<KernelConfig>(params, slot_address, full_bar, stage_begin + i, tile, weight_policy);
					}
					if (i == 0)
					{
						ptx::BulkLoadHint(base + KernelConfig::TABLE_OFFSET, params.tables + static_cast<u64>(blockIdx.x) * TABLE_WORDS,
							TABLE_BYTES, full_bar, weight_policy);
					}
					{
						IssueX(&x_map, slot_address, full_bar, stage_begin + i, x_policy);
					}
				}
			}
		}
		__syncthreads();
		if constexpr (KernelConfig::SPLIT > 1)
		{
			// relaxed: only orders the receive barrier's init / arming (fenced above); waited on before the pushes
			ptx::ClusterArriveRelaxed();
		}

		if (warp == PRODUCER_WARP)
		{
			if (lane == 0)
			{
				Produce<KernelConfig>(params, &x_map, base, full_bars, empty_bars, &first_bar, stage_begin, count, tile, OKC_TRACE_REF());
			}
			return;
		}

		const i32 warpgroup = warp >> 2;
		const i32 warp_in_group = warp & 3;
		const i32 thread = static_cast<i32>(threadIdx.x) & 127;
		const u32 exponent_base_bytes = params.exponent_base_bytes;
		f32 acc[KernelConfig::ACCUMULATORS];
#pragma unroll
		for (i32 j = 0; j < KernelConfig::ACCUMULATORS; ++j)
		{
			acc[j] = 0.0f;
		}
		// stage 0 carries the escape table; warpgroup 1 starts at stage 1, so it polls a slot it does not own: the producer
		// must not refill slot 0 before first_bar says all of it passed, or this one-shot parity 0 wait can miss phase 1
		ptx::MbarWait(ptx::SharedAddress(&full_bars[0]), 0);
		if (warpgroup != 0)
		{
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(ptx::SharedAddress(&first_bar));
			}
		}
		// each warpgroup walks only its own (stage-parity) part of the gather list
		const u32* table = reinterpret_cast<const u32*>(shared + KernelConfig::TABLE_OFFSET);
		i32 cursor = warpgroup == 0 ? 0 : static_cast<i32>(table[TABLE_WARPGROUP1]);
		u32 word = table[TABLE_GATHER + cursor];
		i32 slot = warpgroup;
		i32 phase = 0;
#pragma unroll 1
		for (i32 i = warpgroup; i < count; i += 2)
		{
			ptx::MbarWait(ptx::SharedAddress(&full_bars[slot]), phase);
			{
				const uint4* page = reinterpret_cast<const uint4*>(shared + slot * KernelConfig::SLOT_BYTES) + thread;
				u32 weight_fragments[32];
#pragma unroll
				for (i32 half = 0; half < 2; ++half)
				{
					const uint4 low_bytes0 = page[(3 * half) * 128];
					const uint4 low_bytes1 = page[(3 * half + 1) * 128];
					const uint4 codes = page[(3 * half + 2) * 128];
					// 8 weights of one k16 step -> the A fragment registers a0..a3 of one m64k16 step
					packed12_mma::Decode8(low_bytes0.x, low_bytes0.y, codes.x, exponent_base_bytes, weight_fragments + 16 * half + 0);
					packed12_mma::Decode8(low_bytes0.z, low_bytes0.w, codes.y, exponent_base_bytes, weight_fragments + 16 * half + 4);
					packed12_mma::Decode8(low_bytes1.x, low_bytes1.y, codes.z, exponent_base_bytes, weight_fragments + 16 * half + 8);
					packed12_mma::Decode8(low_bytes1.z, low_bytes1.w, codes.w, exponent_base_bytes, weight_fragments + 16 * half + 12);
				}
				const u32 x_address = base + slot * KernelConfig::SLOT_BYTES + PAGE_BYTES;
				ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
				ptx::WgmmaFence();
#pragma unroll
				for (i32 k_step = 0; k_step < 8; ++k_step)
				{
					ptx::WgmmaBf16Rs<KernelConfig::TOKENS>(acc, weight_fragments + 4 * k_step,
						ptx::SmemDescriptor<ptx::Swizzle::B128>(
							x_address + (k_step >> 2) * (KernelConfig::TOKENS * 128) + (k_step & 3) * 32, 0, 1024));
				}
				ptx::WgmmaCommit();
				GatherEscapes<KernelConfig>(shared, slot * KernelConfig::SLOT_BYTES + PAGE_BYTES, i, thread, cursor, word);
				ptx::WgmmaWait<0>();
				ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(ptx::SharedAddress(&empty_bars[slot]));
			}
			slot += 2;
			if (slot >= KernelConfig::SLOTS)
			{
				slot -= KernelConfig::SLOTS;
				phase ^= 1;
			}
		}

		RunEpilogue<KernelConfig>(acc, shared, base, ptx::SharedAddress(&receive_bar), rank, warpgroup, lane, warp_in_group, thread, tile, params,
			OKC_TRACE_REF());
	}

	// Enqueues one call. params.x must be set; the tensor map is encoded here (host, every call): x [x_rows][K] as 64-k
	// slices, one box = 2 slices = one 128-k stage. x_rows < TOKENS: the box rows past x are TMA zero fill, and out still
	// takes the whole [TOKENS][N] tile.
	template<class KernelConfig>
	static cudaError_t Launch(const KernelParams<KernelConfig>& params, cudaStream_t stream, i32 x_rows = KernelConfig::TOKENS)
	{
		const CUtensorMap x_map = EncodeBf16Sw128Units(params.x, static_cast<u64>(x_rows), KernelConfig::K, KernelConfig::TOKENS, 2);
		return okc::Launch<Packed12WgmmaGemmKernel<KernelConfig>>(
			okc::LaunchSpec{ dim3(KernelConfig::CTAS), dim3(THREADS), KernelConfig::SMEM_BYTES, stream, KernelConfig::PDL, dim3(KernelConfig::SPLIT) }, x_map, params);
	}

	// The instances: m 128 unpooler (64-row tiles, 128 CTAs, no split)
	// and m 128 pooler (cluster-2 K split)
	struct UnpoolerTokens128Instance : ConfigDefaults
	{
		static constexpr i32 TOKENS = 128;
		static constexpr i32 OUTPUT_ROWS = 8192;
		static constexpr i32 K = 4096;
		static constexpr i32 SPLIT = 1;
	};

	struct PoolerTokens128Instance : ConfigDefaults
	{
		static constexpr i32 TOKENS = 128;
		static constexpr i32 OUTPUT_ROWS = 4096;
		static constexpr i32 K = 8192;
		static constexpr i32 SPLIT = 2;
	};

	using UnpoolerTokens128 = Config<UnpoolerTokens128Instance>;
	using PoolerTokens128 = Config<PoolerTokens128Instance>;

	// Raw-pointer entry for the extension boundary: out [TOKENS][N] BF16 = x [x_rows][K] BF16 . W^T with W as the packer's
	// stage pages + escape tables (_packed12_wgmma_pack). Returns the cudaError_t of the launch.
	template<class KernelConfig>
	static i64 Run(i64 weights, i64 tables, i64 x, i64 out, i64 exponent_base_bytes, i64 stream, i32 x_rows = KernelConfig::TOKENS)
	{
		Params params;
		params.weights = reinterpret_cast<const u8*>(weights);
		params.tables = reinterpret_cast<const u32*>(tables);
		params.x = reinterpret_cast<const __nv_bfloat16*>(x);
		params.out = reinterpret_cast<__nv_bfloat16*>(out);
		params.exponent_base_bytes = static_cast<u32>(exponent_base_bytes);
		return static_cast<i64>(Launch<KernelConfig>(params, reinterpret_cast<cudaStream_t>(stream), x_rows));
	}
}

'''
_FLOAT4_ADD_CUH = r'''// float4_add.cuh
namespace okc::proj
{
	// sum += value per component. The addend by value: a reference into shared memory made the compiler keep the
	// operand in a generic address and stop unrolling the reduction loops (fewer instructions, different schedule
	// than intended).
	__device__ __forceinline__ void Add4(float4& sum, const float4 value)
	{
		sum.x += value.x;
		sum.y += value.y;
		sum.z += value.z;
		sum.w += value.w;
	}
}

'''
_WGMMA_GEMV_ROUTER_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + r'''#include <cudaTypedefs.h>
'''
    + _CORE_FATAL_H
    + _CORE_TENSOR_MAP_H
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + _CORE_TRACE_HANDLE_CUH
    + _PACKED12_GEMV_CUH
    + r'''// packed12_gemv_inline_escapes.cuh
// m = 1 GEMV on CUDA cores over lossless 12-bit planar BF16 weights with the escape corrections applied by a compute
// warp instead of a dedicated escape warp (qkv_gate at m = 1): out[1, N] BF16 = x[1, K] @ W^T.
//
// Same weight format, escape table and arithmetic as packed12_gemv.cuh (Packed12GemvKernel; its loads and multiply and
// packed12_mma::EscapeDelta are used here); the only change is who applies the escape corrections. The CTA is
// COMPUTE_THREADS threads.
//
// Operating model:
//   grid:     N / ROWS CTAs of COMPUTE_THREADS threads. Thousands of tiny CTAs, every load issued at entry, no
//             pipeline: time = one DRAM round trip + bytes / bandwidth
//   compute:  thread t owns k = 16 * COMPUTE_THREADS * j + 16 t .. +15 for j < K_SLICES: one 16-byte low-byte load and one
//             8-byte code load per (row, j), 2 x 16 bytes of x per j, all issued before the first decode; 16 FMAs per
//             (row, j) in k order, a 5-step warp butterfly, the warp sums into shared memory
//   escapes:  compute warp 0 also loads its lane's entry of the CTA's table with the weights (one __ldg into
//             registers: lane i holds entry i, entry 0 carries the count). After its warp sums it loads x[k] of its
//             entry (__ldg, an L2 hit), forms x[k] * (w_true - w_decoded) in the lane / step assignment of
//             Packed12GemvKernel's escape warp, butterflies per row and stores the sums into the escape slot of `sums`.
//             All of this precedes the barrier and touches no other warp's data, so nothing is added after it
//   reduce:   one __syncthreads, then thread r < ROWS adds the warp sums in warp order and the escape slot last,
//             exactly as Packed12GemvKernel (bitwise identical results)
//   overflow: a CTA with 32 or more entries (only with unusual weights) walks the rest in 32-entry steps from global
// Invariants: K % (16 COMPUTE_THREADS) == 0; the correction terms must be formed and summed in
// exactly Packed12GemvKernel's order (lane i of step s holds entry 32 s + i); the decode of an escaped weight must stay the
// value the table's correction assumes.
// This form runs at qkv_gate m = 1, the only shape where it beats the escape warp: 2 rows x 512 threads, MIN_BLOCKS 4
// (32 registers, 4 CTAs/SM), escape work in warp 0, x[k] loaded after the warp sums, no order point after the loads. The
// schedule it relies on is every weight and table load and the first x word ahead of the first FMA; an order point, or
// the x[k] loads right after the math or before it, are slower, as are the other placements (a K-sized x copy in shared
// memory per CTA, which comes out of the L1 holding the in-flight weight loads; cp.async for the table or the x gather;
// serial escape work after the barrier).

namespace okc::proj::packed12_gemv_inline_escapes
{
	struct Params
	{
		const u8* low;   // [N][K] low bytes
		const u8* codes; // [N][K/2] 4-bit codes
		const __nv_bfloat16* x;
		const int2* table; // per CTA: table_rows entries {row_local << 16 | k, original BF16 bits}; entry 0 = count
		i32 table_rows;
		__nv_bfloat16* out;
		u32 exponent_base_bytes;
	};

	constexpr i32 ROWS = 2;
	constexpr i32 COMPUTE_THREADS = 512;
	constexpr i32 K = 8192;
	constexpr i32 OUTPUT_ROWS = 2304;
	constexpr i32 MIN_BLOCKS = 4; // launch-bound occupancy target (caps the registers)

	__global__ __launch_bounds__(COMPUTE_THREADS, MIN_BLOCKS) void Packed12GemvInlineEscapesKernel(
		const Params params, okc::TraceHandle<COMPUTE_THREADS / 32> trace)
	{
		constexpr i32 K_SLICES = K / (16 * COMPUTE_THREADS);
		constexpr i32 COMPUTE_WARPS = COMPUTE_THREADS / 32;
		static_assert(K_SLICES >= 1 && K % (16 * COMPUTE_THREADS) == 0, "K must be a multiple of 16 * COMPUTE_THREADS");
		static_assert(K <= 65536, "table entries hold k in 16 bits");
		const i32 thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
		const i32 row0 = blockIdx.x * ROWS;
		__shared__ f32 sums[ROWS][COMPUTE_WARPS + 1];
		const int2* table = params.table + static_cast<u64>(blockIdx.x) * params.table_rows;

		packed12_gemv::ThreadLoads<ROWS, K_SLICES> loads;
		packed12_gemv::IssueThreadLoads<ROWS, COMPUTE_THREADS, K, K_SLICES>(loads, params.low, params.codes, params.x, row0, thread);

		// warp 0, lane i: table entry i (entry 0 = count)
		int2 lane_entry{};
		if (warp == 0 && lane < params.table_rows)
		{
			lane_entry = __ldg(&table[lane]);
		}

		f32 accumulators[ROWS];
		packed12_gemv::MultiplyThreadRows<ROWS, K_SLICES>(accumulators, loads, params.exponent_base_bytes);

#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
			f32 row_sum = accumulators[row];
#pragma unroll
			for (i32 offset = 16; offset > 0; offset >>= 1)
			{
				row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, offset);
			}

			if (lane == 0)
			{
				sums[row][warp] = row_sum;
			}
		}

		if (warp == 0)
		{
			// x[k] of the first-step entry, issued after the warp sums (the table has landed with the weights)
			const i32 count = __shfl_sync(0xFFFFFFFFu, lane_entry.x, 0);
			f32 first_x = 0.f;
			if (lane >= 1 && lane <= count)
			{
				first_x = __bfloat162float(params.x[lane_entry.x & 0xFFFF]);
			}

			// the corrections, formed and summed exactly as Packed12GemvKernel's escape warp does
			f32 correction[ROWS];
#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				correction[row] = 0.f;
			}

			const u32 exponent_base = params.exponent_base_bytes & 0xFFu;
			for (i32 step = 0; step <= count; step += 32)
			{
				const i32 i = step + lane;
				if (i >= 1 && i <= count)
				{
					const int2 entry = step == 0 ? lane_entry : __ldg(&table[i]);
					const f32 x_value = step == 0 ? first_x : __bfloat162float(params.x[entry.x & 0xFFFF]);
					const f32 term = x_value * packed12_mma::EscapeDelta(static_cast<u32>(entry.y), exponent_base);
					const i32 entry_row = entry.x >> 16;
#pragma unroll
					for (i32 row = 0; row < ROWS; ++row)
					{
						correction[row] += entry_row == row ? term : 0.f;
					}
				}
			}

			// all-zero lanes sum to +0 in any order: a CTA without escapes skips the butterfly
			if (count > 0)
			{
#pragma unroll
				for (i32 row = 0; row < ROWS; ++row)
				{
#pragma unroll
					for (i32 offset = 16; offset > 0; offset >>= 1)
					{
						correction[row] += __shfl_xor_sync(0xFFFFFFFFu, correction[row], offset);
					}
				}
			}

			if (lane == 0)
			{
#pragma unroll
				for (i32 row = 0; row < ROWS; ++row)
				{
					sums[row][COMPUTE_WARPS] = correction[row];
				}
			}
		}

		__syncthreads();
		if (thread < ROWS)
		{
			f32 row_sum = 0.f;
#pragma unroll
			for (i32 warp_slot = 0; warp_slot <= COMPUTE_WARPS; ++warp_slot)
			{
				row_sum += sums[thread][warp_slot];
			}

			params.out[row0 + thread] = __float2bfloat16_rn(row_sum);
		}
	}

	inline void Launch(const Params& params, cudaStream_t stream, okc::TraceHandle<COMPUTE_THREADS / 32> trace = {})
	{
		Packed12GemvInlineEscapesKernel<<<OUTPUT_ROWS / ROWS, COMPUTE_THREADS, 0, stream>>>(params, trace);
	}
}

#include <cuda.h>
#include <type_traits>
'''
    + _CORE_LAUNCH_H
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + _GEMM_PACKED12_WGMMA_GEMM_CUH
    + r'''// core/spin.cuh
// Bounded spin-waits (a trap rather than a hung stream), sm_90a.
//
// SpinFail is an out-of-line trap, so a polling loop's code stays a compare and a branch. ptxas lays out the __noinline__
// functions of a module by mangled name, so a kernel's generated code can depend on what else is in its module.

namespace okc::ptx
{
	// Timed bound: one probe first (the common already-ready case reads no timer), then poll until ready() or
	// limit_ns of %globaltimer, then trap.
	template<class Ready>
	__device__ __forceinline__ void SpinUntilTimed(Ready ready, u64 limit_ns)
	{
		if (ready())
		{
			return;
		}

		const u64 start = GlobalTimer();
		while (!ready())
		{
			if (GlobalTimer() - start > limit_ns)
			{
				__trap();
			}
		}
	}

	// The target of OrderPoint's branch. Empty, and __noinline__ so the compiler keeps the branch.
	__device__ __noinline__ void NeverCalled(void* pointer)
	{
		asm volatile("");
	}

	// Ends the basic block, because ptxas cannot prove the branch dead, so loads issued before it stay there instead
	// of being scheduled next to their first use. %clock is a free-running 32-bit counter, so a read of all ones can
	// happen: it calls the empty function above and goes on.
	__device__ __forceinline__ void OrderPoint(void* pointer)
	{
		if (Clock() == 0xFFFFFFFFu)
		{
			NeverCalled(pointer);
		}
	}
}

// router_reduce_add.cuh
// Router for 33 <= m <= 256: out[m, 256] FP32 = x[m, 8192] @ (hi + lo)^T on BF16 hi + lo weights
// with FP32 accumulation: split-K wgmma GEMM whose partial tiles are added into the output with
// FP32 red.add, the output being cleared inside the same kernel.
//
// Operating model (one launch, one CTA per SM, every CTA resident at once):
//   shape:    tile = 64 weight rows (wgmma M) x 64 tokens (wgmma N); 4 row tiles x ntt = ceil(m / 64) token tiles;
//             K = 8192 = 128 blocks of 64, split over S CTAs per tile: CTA sp owns blocks [128 sp / S, 128 (sp+1) / S)
//   grid:     4 x ntt x S CTAs (blockIdx = (sp * ntt + tt) * 4 + rt): m = 128 -> ntt 2, S 12 -> 96 CTAs; m = 256 ->
//             ntt 4, S 8 -> 128 CTAs (S comes from a measured table, capped so the grid fits the 132 SMs)
//   warps:    192 threads = warps 0..3 consumer warpgroup (SS-wgmma m64n64k16, hi then lo tile per k16, one k block
//             = 8 wgmma per commit group), warp 4 producer (lane 0: two 2-D TMA boxes per k block, 128B swizzle: the
//             weights' hi | lo rows as ONE 16 KB box of 128 contiguous 128 B rows of the pre-tiled image, x 8 KB),
//             warp 5 helper (output clear + grid handshake)
//   pipeline: STAGES = 6-deep ring of 24 KB stages with full / empty mbarriers; the consumer keeps one commit group
//             in flight (wait_group 1) and releases stage i - 1 after issuing block i
//   clear:    out is not zeroed by the host. The helper warp reads the grid counter of this launch's token-tile count
//             (a launch adds exactly GENERATION in all, so generation = value / GENERATION: earlier launches' arrivals
//             are complete and this CTA has not counted yet), zeroes its 1/grid share of out, adds its share of
//             GENERATION (release: CTA 0 takes what the grid does not, the others 1), spins (acquire, __nanosleep 128,
//             2 s limit -> trap) until all CTAs counted, then arrives on a CTA mbarrier the consumers wait on before
//             their first add: the only grid-wide handshake, overlapped with the main loop
//   output:   the 64 x 64 FP32 partial goes through shared memory (the idle ring, row pitch 68 floats) to 16 B
//             red.relaxed.gpu.add.v4.f32 per (token, 4 rows). The S CTAs add in arrival order, so an output element can
//             differ between runs by FP32 add rounding, and near-tied logits can then rank differently
// Invariants: grid <= SM count (the in-kernel clear waits for every CTA and the launch sets no cooperative attribute, so
// residency rests on this; the host's _router_reduce_add_splits caps S); grid <= GENERATION; the counter is per instance
// state (each prepared state keeps its own) and must never be reset while a launch may run; it wraps harmlessly, since
// GENERATION divides 2^32 and the wait compares a wrapped difference; the transposed partial reuses the ring only after
// every stage was consumed.

namespace okc::proj::router_reduce_add
{
	constexpr i32 THREADS = 192;
	constexpr i32 WARPS = THREADS / 32;
	constexpr i32 PRODUCER_WARP = 4;
	constexpr i32 HELPER_WARP = 5;
	constexpr i32 TILE_ROWS = 64;   // the wgmma M
	constexpr i32 TILE_TOKENS = 64; // the wgmma N
	constexpr i32 ACC_GROUPS = 4;      // accumulator groups of 8 floats per thread
	constexpr i32 K_BLOCKS = 128;
	constexpr i32 WEIGHT_BYTES = 2 * TILE_ROWS * 128; // hi | lo
	constexpr i32 STAGE_BYTES = WEIGHT_BYTES + TILE_TOKENS * 128;

	constexpr i32 STAGES = 6; // ring depth
	constexpr i32 SMEM_BYTES = 1024 + STAGES * STAGE_BYTES + 8 * (2 * STAGES + 1) + 64;
	constexpr i32 PARTIAL_PITCH = 68; // floats per token row of the transposed partial (bank spread)
	constexpr u64 CLEAR_TIMEOUT_NS = 2000000000ull;
	constexpr u32 GENERATION = 256; // what one launch adds to its counter: a power of two, at least any grid

	// The weights are the pre-tiled [row tile][k block][hi rows | lo rows][64] BF16
	// image (prepare()'s router_tiled, shared with the cluster-split router): hi | lo of a k block is one 16 KB TMA box
	// of 128 contiguous 128 B rows
	__global__ __launch_bounds__(THREADS, 1) void RouterReduceAddKernel(const __grid_constant__ CUtensorMap weight_map,
		const __grid_constant__ CUtensorMap x_map, f32* __restrict__ out, i32 tokens, i32 splits, i32 token_tiles,
		u32* __restrict__ grid_counter, okc::TraceHandle<WARPS> trace)
	{
		extern __shared__ __align__(1024) u8 smem_raw[];
		const u32 smem_raw_address = ptx::SharedAddress(smem_raw);
		const u32 base = (smem_raw_address + 1023u) & ~1023u; // 128B swizzle atoms need 1024 B alignment
		const u32 full_bar0 = base + STAGES * STAGE_BYTES, empty_bar0 = full_bar0 + 8 * STAGES, cleared_bar = empty_bar0 + 8 * STAGES;
		const i32 row_tile = blockIdx.x & 3, token_tile = (blockIdx.x >> 2) % token_tiles, split_index = (blockIdx.x >> 2) / token_tiles;
		const i32 k_block0 = (split_index * K_BLOCKS) / splits, blocks = ((split_index + 1) * K_BLOCKS) / splits - k_block0;
		const i32 thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
		if (thread == 0)
		{
			ptx::PrefetchTensorMapFenced(&weight_map);
			ptx::PrefetchTensorMapFenced(&x_map);
			for (i32 i = 0; i < STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + 8 * i, 1);
				ptx::MbarInit(empty_bar0 + 8 * i, 1);
			}
			ptx::MbarInit(cleared_bar, 1);
			ptx::FenceMbarrierInit();
		}
		__syncthreads();

		if (warp == HELPER_WARP)
		{
			u32 target = 0;
			if (lane == 0)
			{
				target = (ptx::LoadRelaxed(grid_counter) + GENERATION) & ~(GENERATION - 1);
			}

			const i32 out_vectors = tokens * 64; // float4s in out
			const i32 per_cta = (out_vectors + static_cast<i32>(gridDim.x) - 1) / static_cast<i32>(gridDim.x);
			const i32 begin = blockIdx.x * per_cta, end = min(out_vectors, begin + per_cta);
			for (i32 i = begin + lane; i < end; i += 32)
			{
				reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::RedAddRelease(grid_counter, blockIdx.x == 0 ? GENERATION - gridDim.x + 1 : 1u);
				// a clear that never lands within 2 s is a bug (a CTA not resident), not a slow node: trap
				ptx::SpinUntilTimed(
					[&]
					{
						if (static_cast<i32>(ptx::LoadAcquire(grid_counter) - target) >= 0)
						{
							return true;
						}
						__nanosleep(128);
						return false;
					},
					CLEAR_TIMEOUT_NS);
				ptx::MbarArrive(cleared_bar);
			}
			return;
		}

		if (warp == PRODUCER_WARP)
		{
			if (lane == 0)
			{
				for (i32 i = 0; i < blocks; ++i)
				{
					const i32 slot = i % STAGES;
					if (i >= STAGES)
					{
						ptx::MbarWait(empty_bar0 + 8 * slot, ((i / STAGES) - 1) & 1);
					}

					const u32 full_bar = full_bar0 + 8 * slot, slot_address = base + slot * STAGE_BYTES;
					ptx::MbarArriveExpectTx(full_bar, STAGE_BYTES);
					const i32 k_block = k_block0 + i;
					ptx::TmaLoad2d(slot_address, &weight_map, full_bar, 0, (row_tile * K_BLOCKS + k_block) * 2 * TILE_ROWS);
					ptx::TmaLoad2d(slot_address + WEIGHT_BYTES, &x_map, full_bar, k_block * 64, token_tile * TILE_TOKENS);
				}
			}
			return;
		}

		f32 acc[ACC_GROUPS][8];
#pragma unroll
		for (i32 j = 0; j < ACC_GROUPS; ++j)
		{
#pragma unroll
			for (i32 element = 0; element < 8; ++element)
			{
				acc[j][element] = 0.f;
			}
		}

		for (i32 i = 0; i < blocks; ++i)
		{
			const i32 slot = i % STAGES;
			ptx::MbarWait(full_bar0 + 8 * slot, (i / STAGES) & 1);
			ptx::WgmmaFence();
			const u32 weight_address = base + slot * STAGE_BYTES, x_address = weight_address + WEIGHT_BYTES;
#pragma unroll
			for (i32 k_step = 0; k_step < 4; ++k_step)
			{
				ptx::WgmmaBf16Ss<64>(&acc[0][0], ptx::SmemDescriptor<ptx::Swizzle::B128>(weight_address + 32 * k_step, 16, 1024),
					ptx::SmemDescriptor<ptx::Swizzle::B128>(x_address + 32 * k_step, 16, 1024));
				ptx::WgmmaBf16Ss<64>(&acc[0][0], ptx::SmemDescriptor<ptx::Swizzle::B128>(weight_address + TILE_ROWS * 128 + 32 * k_step, 16, 1024),
					ptx::SmemDescriptor<ptx::Swizzle::B128>(x_address + 32 * k_step, 16, 1024));
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<1>();
			if (i > 0 && thread == 0)
			{
				ptx::MbarArrive(empty_bar0 + 8 * ((i - 1) % STAGES)); // block i - 1's wgmmas are retired
			}
		}
		ptx::WgmmaWait<0>();
#pragma unroll
		for (i32 j = 0; j < ACC_GROUPS; ++j)
		{
#pragma unroll
			for (i32 element = 0; element < 8; ++element)
			{
				ptx::PinF32(acc[j][element]);
			}
		}

		// the ring is idle (every stage was waited for): reuse it for the [token][row] transposed partial
		f32* partial = reinterpret_cast<f32*>(smem_raw + (base - smem_raw_address));
		const i32 row_local = (thread >> 5) * 16 + ((thread & 31) >> 2);
#pragma unroll
		for (i32 j = 0; j < ACC_GROUPS; ++j)
		{
#pragma unroll
			for (i32 half = 0; half < 2; ++half)
			{
				const i32 column = j * 16 + half * 8 + (thread & 3) * 2;
				partial[column * PARTIAL_PITCH + row_local] = acc[j][4 * half];
				partial[column * PARTIAL_PITCH + row_local + 8] = acc[j][4 * half + 2];
				partial[(column + 1) * PARTIAL_PITCH + row_local] = acc[j][4 * half + 1];
				partial[(column + 1) * PARTIAL_PITCH + row_local + 8] = acc[j][4 * half + 3];
			}
		}
		ptx::NamedBarrierSync<1, 128>();

		ptx::MbarWait(cleared_bar, 0); // every CTA's slice of out is clear (acquired by the helper warp)

		for (i32 index = thread; index < TILE_TOKENS * 16; index += 128)
		{
			const i32 token_local = index >> 4, row_quad = index & 15;
			const i32 token = token_tile * TILE_TOKENS + token_local;
			if (token < tokens)
			{
				const float4 partial_row = *reinterpret_cast<const float4*>(partial + token_local * PARTIAL_PITCH + row_quad * 4);
				ptx::RedAddRelaxed(out + static_cast<u64>(token) * 256 + row_tile * TILE_ROWS + row_quad * 4, partial_row);
			}
		}
	}

	struct Params
	{
		const void* weights; // [65536][64] BF16 pre-tiled: [row tile 4][k block 128][hi rows 64 | lo rows 64][64]
		const void* x;       // [m][8192] BF16
		f32* out;            // [m][256], cleared by the kernel
		u32* grid_counters;  // counters indexed by the token-tile count (1..4; instance state)
		i32 tokens;
		i32 splits; // S
		okc::TraceHandle<WARPS> trace;
	};

	// A launch error stays in cudaGetLastError() for the caller.
	inline void Launch(const Params& params, cudaStream_t stream)
	{
		const i32 token_tiles = (params.tokens + TILE_TOKENS - 1) / TILE_TOKENS;
		const i32 grid = 4 * token_tiles * params.splits;

		const CUtensorMap weight_map = EncodeBf16Sw128(params.weights, 65536, 64, 2 * TILE_ROWS);
		const CUtensorMap x_map = EncodeBf16Sw128(params.x, static_cast<u64>(params.tokens), 8192, 64);
		okc::Launch<RouterReduceAddKernel>(okc::LaunchSpec{ dim3(grid), dim3(THREADS), SMEM_BYTES, stream }, weight_map, x_map,
			params.out, params.tokens, params.splits, token_tiles, params.grid_counters + token_tiles, params.trace);
	}
}

'''
    + _FLOAT4_ADD_CUH
    + r'''// router_burst.cuh
// RouterBurst: out[m, 256] FP32 = x[m, 8192] @ (hi + lo)^T, the FP32 router weights as a BF16 hi + lo pair (about 16
// significant bits) with FP32 accumulation on the tensor cores (router m = 8 and 16).
//
// Operating model (one launch; every global load of a thread is issued before its first math instruction):
//   shape:    N = 256 rows = 16 row tiles of 16; K = 8192 = 128 units of 64; M = TOKEN_TILES x 8 tokens EXACTLY (swap-AB
//             mma.m16n8k16: 16 weight rows are A, 8 tokens are B). m = 8 -> <TOKEN_TILES 1, GROUP_TILES 1, CLUSTER_SIZE 4>, m = 16 -> <2, 2, 8>
//   grid:     (16 / GROUP_TILES) x CLUSTER_SIZE CTAs of 1024 threads (1 CTA per SM: 32 warps, each one burst of loads), clusters of CLUSTER_SIZE along
//             x: row group blockIdx.x / CLUSTER_SIZE (GROUP_TILES row tiles) x K range of cluster rank r (128 / CLUSTER_SIZE units). Warp w owns
//             (row tile w % GROUP_TILES, unit r * UNITS + w / GROUP_TILES). <1, 1, 4>: 64 CTAs = 16 clusters of 4
//   loads:    per lane first its x B fragments (2 x 16 B per token tile: x[tok][64u + 16q .. +15], q = lane % 4,
//             straight from global: no shared x and no CTA barrier before the math, so a warp starts as soon as its
//             own 10 loads landed), then its 8 x 16 B weights (hi planes 0..3, lo planes 0..3 = the A fragments of
//             the unit's 4 k-steps in prepare()'s _burst_pack layout; K is permuted inside a unit so that lane q's B values
//             of k-step s are x[16q + 4s .. +3])
//   math:     8 mma per token tile, hi and lo into separate accumulators (two chains of 4), summed once
//   reduce:   warp partials -> shared memory -> one __syncthreads -> thread i < SLOTS sums slot i over the CTA's units
//             and st.async's it to owner rank i / OWNED_SLOTS; owners wait on their receive mbarrier (CLUSTER_SIZE x OWNED_SLOTS x 16 bytes),
//             sum over the ranks in rank order and store FP32 out
//   barriers: thread 0 initialises the receive mbarrier + fence.mbarrier_init + expect_tx, then every thread arrives
//             (relaxed) and waits (acquire) on the cluster barrier right away: the wait completes inside the load
//             latency (all CTAs of a cluster start together), and every st.async lands after its owner's expect_tx
// Invariants: owners exit only after their receive barrier completed (every push INTO them landed); no rank reads
// remote shared memory; the weight layout is prepare()'s _burst_pack [unit 128][row tile 16][hi, lo][plane 4][32 lanes].

namespace okc::proj::router_burst
{
	constexpr i32 K = 8192;
	constexpr i32 OUTPUT_ROWS = 256;
	constexpr i32 UNITS = K / 64;
	constexpr i32 ROW_TILES = OUTPUT_ROWS / 16;
	constexpr i32 PLANES = 8;
	constexpr i32 THREADS = 1024;
	constexpr i32 WARPS = THREADS / 32;
	// the size of the empty trace parameter: one per warp
	constexpr i32 TRACE_LANES = WARPS;

	template<i32 TOKEN_TILES, i32 GROUP_TILES, i32 CLUSTER_SIZE>
	struct Shape
	{
		static constexpr i32 TOKENS = TOKEN_TILES * 8;
		static constexpr i32 UNITS_PER_CTA = UNITS / CLUSTER_SIZE;
		static constexpr i32 GRID = ROW_TILES / GROUP_TILES * CLUSTER_SIZE;
		static constexpr i32 SLOTS = GROUP_TILES * TOKEN_TILES * 32; // float4 slots of a CTA's partial tile
		static constexpr i32 OWNED_SLOTS = SLOTS / CLUSTER_SIZE;     // slots each rank reduces and stores

		// every lane holds its x B fragments in registers (2 x 16 B per token tile, loaded first): at TOKEN_TILES 4, 32
		// registers of x would not fit next to the 32 of weights under the 64-register cap of 1024 threads
		static_assert(TOKEN_TILES <= 2, "x fragments in registers");
		static_assert(GROUP_TILES * UNITS_PER_CTA == WARPS, "one (row tile, unit) per warp");
		static_assert(SLOTS % CLUSTER_SIZE == 0 && SLOTS <= THREADS, "owner split");
	};

	template<i32 TOKEN_TILES, i32 GROUP_TILES, i32 CLUSTER_SIZE>
	__global__ __launch_bounds__(THREADS, 1) void RouterBurstKernel(const int4* __restrict__ weights_base,
		const __nv_bfloat16* __restrict__ x, f32* __restrict__ out, okc::TraceHandle<TRACE_LANES> trace)
	{
		using KernelShape = Shape<TOKEN_TILES, GROUP_TILES, CLUSTER_SIZE>;
		__shared__ float4 partial[WARPS][TOKEN_TILES * 32];
		__shared__ float4 received[CLUSTER_SIZE][KernelShape::OWNED_SLOTS];
		__shared__ __align__(8) u64 receive_bar;

		const i32 warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
		const i32 rank = static_cast<i32>(ptx::ClusterRank());
		const i32 row_group = blockIdx.x / CLUSTER_SIZE;
		const i32 row_tile = warp % GROUP_TILES, unit = rank * KernelShape::UNITS_PER_CTA + warp / GROUP_TILES;

		uint4 x_fragments[TOKEN_TILES][2];
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
			const __nv_bfloat16* source = x + (token_tile * 8 + (lane >> 2)) * K + unit * 64 + (lane & 3) * 16;
			x_fragments[token_tile][0] = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source));
			x_fragments[token_tile][1] = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source + 8));
		}
		ptx::OrderPoint(const_cast<__nv_bfloat16*>(x));

		const int4* weights = weights_base + ((unit * ROW_TILES + row_group * GROUP_TILES + row_tile) * PLANES) * 32 + lane;
		uint4 planes[PLANES];
#pragma unroll
		for (i32 l = 0; l < PLANES; ++l)
		{
			planes[l] = ptx::LoadNcNoAllocateUnfenced(weights + l * 32);
		}

		const u32 bar = ptx::SharedAddress(&receive_bar);
		if (threadIdx.x == 0)
		{
			ptx::MbarInit(bar, 1);
			ptx::FenceMbarrierInit();
			ptx::MbarArriveExpectTx(bar, KernelShape::SLOTS * 16);
		}
		ptx::ClusterArriveRelaxed();
		ptx::ClusterWaitAcquire();

		f32 acc[2][TOKEN_TILES][4];
#pragma unroll
		for (i32 accumulator_set = 0; accumulator_set < 2; ++accumulator_set)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
#pragma unroll
				for (i32 element = 0; element < 4; ++element)
				{
					acc[accumulator_set][token_tile][element] = 0.f;
				}
			}
		}

#pragma unroll
		for (i32 k_step = 0; k_step < 4; ++k_step)
		{
			const u32 a_hi[4] = { static_cast<u32>(planes[k_step].x), static_cast<u32>(planes[k_step].y), static_cast<u32>(planes[k_step].z),
				static_cast<u32>(planes[k_step].w) };
			const u32 a_lo[4] = { static_cast<u32>(planes[4 + k_step].x), static_cast<u32>(planes[4 + k_step].y), static_cast<u32>(planes[4 + k_step].z),
				static_cast<u32>(planes[4 + k_step].w) };
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
				// k-step q: words 2q, 2q + 1 of the lane's 16 contiguous x values
				const uint4& x_pair = x_fragments[token_tile][k_step >> 1];
				const u32 b0 = (k_step & 1) == 0 ? x_pair.x : x_pair.z, b1 = (k_step & 1) == 0 ? x_pair.y : x_pair.w;
				ptx::MmaBf16(acc[0][token_tile], a_hi[0], a_hi[1], a_hi[2], a_hi[3], b0, b1);
				ptx::MmaBf16(acc[1][token_tile], a_lo[0], a_lo[1], a_lo[2], a_lo[3], b0, b1);
			}
		}

#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
			float4 value = make_float4(acc[0][token_tile][0], acc[0][token_tile][1], acc[0][token_tile][2], acc[0][token_tile][3]);
			Add4(value, make_float4(acc[1][token_tile][0], acc[1][token_tile][1], acc[1][token_tile][2], acc[1][token_tile][3]));
			partial[warp][token_tile * 32 + lane] = value;
		}
		__syncthreads();

		if (threadIdx.x < KernelShape::SLOTS)
		{
			const i32 i = threadIdx.x;
			const i32 slot_tile = i / (TOKEN_TILES * 32), slot_in_tile = i % (TOKEN_TILES * 32);
			float4 sum = partial[slot_tile][slot_in_tile];
#pragma unroll
			for (i32 cta_unit = 1; cta_unit < KernelShape::UNITS_PER_CTA; ++cta_unit)
			{
				Add4(sum, partial[cta_unit * GROUP_TILES + slot_tile][slot_in_tile]);
			}

			const i32 owner = i / KernelShape::OWNED_SLOTS, local_slot = i % KernelShape::OWNED_SLOTS;
			ptx::StAsync(ptx::MapShared(ptx::SharedAddress(&received[rank][local_slot]), owner), sum, ptx::MapShared(bar, owner));
		}

		if (threadIdx.x < KernelShape::OWNED_SLOTS)
		{
			ptx::MbarWaitCluster(bar, 0);
			float4 sum = received[0][threadIdx.x];
#pragma unroll
			for (i32 source_rank = 1; source_rank < CLUSTER_SIZE; ++source_rank)
			{
				Add4(sum, received[source_rank][threadIdx.x]);
			}

			// slot -> (row tile, token tile, lane) -> mma accumulator: c0 (row, tok) c1 (row, tok + 1) c2 (row + 8, tok)
			const i32 slot = rank * KernelShape::OWNED_SLOTS + threadIdx.x;
			const i32 slot_tile = slot / (TOKEN_TILES * 32), token_tile = (slot / 32) % TOKEN_TILES, slot_lane = slot & 31;
			const i32 row = (row_group * GROUP_TILES + slot_tile) * 16 + (slot_lane >> 2), token = token_tile * 8 + 2 * (slot_lane & 3);
			out[token * OUTPUT_ROWS + row] = sum.x;
			out[(token + 1) * OUTPUT_ROWS + row] = sum.y;
			out[token * OUTPUT_ROWS + row + 8] = sum.z;
			out[(token + 1) * OUTPUT_ROWS + row + 8] = sum.w;
		}
	}

	// grid, block and cluster of one launch; returns the CUDA error of the launch
	template<i32 TOKEN_TILES, i32 GROUP_TILES, i32 CLUSTER_SIZE>
	cudaError_t Launch(
		const int4* weights, const __nv_bfloat16* x, f32* out, cudaStream_t stream, okc::TraceHandle<TRACE_LANES> trace = {})
	{
		static_assert(CLUSTER_SIZE <= 8, "portable cluster sizes only");
		return okc::Launch(RouterBurstKernel<TOKEN_TILES, GROUP_TILES, CLUSTER_SIZE>,
			okc::LaunchSpec{ dim3(Shape<TOKEN_TILES, GROUP_TILES, CLUSTER_SIZE>::GRID), dim3(THREADS), 0, stream, false, dim3(CLUSTER_SIZE) }, weights, x, out, trace);
	}
}

// router_f32_gemv.cuh
// Router GEMV on the FP32 weights as given for m = 1: out[1, 256] FP32 = x[1, 8192] @ W^T.
//
// Operating model:
//   shape:    N = 256 rows, K = 8192, FP32 weights as given (no hi + lo split: one product per weight, so the result
//             is the FP32 dot product in a fixed order); x BF16, output FP32
//   grid:     N / ROWS CTAs of 256 threads (8 warps); ROWS = 1, so 256 CTAs (~2 per SM), all resident at once
//   work:     thread t owns k = 8t + 2048j .. +7 for j < 4 (32 weights per row, two 16-byte loads per j). The source
//             writes every weight load first, but ptxas keeps only j = 0, 1 ahead of the first FMA and sinks the rest
//             into the FMA chain (6 of 12 loads, at 36 registers; no order point): the kernel is two rounds of loads per thread,
//             each one DRAM wait, over 8 MB spread over all SMs, not a pipeline
//   reduce:   per (row, token) a 5-step warp butterfly, the 8 warp sums through shared memory, and thread
//             r * MAX_TOKENS + t adds them in warp order and stores (no atomics, deterministic)
//   barriers: one __syncthreads between the warp sums and the final add
// Invariants: K = 8192 and blockDim = 256 are baked into the k mapping (8 x 256 x 4 = 8192);
// the token loop breaks at the runtime m, so MAX_TOKENS only sizes the registers.

namespace okc::proj::router_f32_gemv
{
	constexpr i32 K = 8192;
	constexpr i32 THREADS = 256;
	constexpr i32 WARPS = THREADS / 32;
	constexpr i32 K_SLICES = 4;                  // j: 2048-wide k slices
	constexpr i32 K_SLICE_STRIDE = K / K_SLICES; // 2048 = 8 weights x 256 threads
	constexpr i32 TRACE_LANES = WARPS;

	struct Params
	{
		const f32* weights; // [N][K] FP32, as given
		const __nv_bfloat16* x;
		f32* out; // [m][N]
		i32 tokens;
		i32 rows;
		okc::TraceHandle<TRACE_LANES> trace;
	};

	constexpr i32 ROWS = 1;
	constexpr i32 MAX_TOKENS = 1;

	__global__ __launch_bounds__(THREADS) void RouterF32GemvKernel(const Params params)
	{
		const i32 thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
		const i32 row0 = blockIdx.x * ROWS;

		// nothing below depends on these loads until the first FMA (ptxas still sinks those of j >= 2 to their first use)
		float4 weights[ROWS][2 * K_SLICES];
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
#pragma unroll
			for (i32 j = 0; j < K_SLICES; ++j)
			{
				const float4* source = reinterpret_cast<const float4*>(
					params.weights + static_cast<u64>(row0 + row) * K + j * K_SLICE_STRIDE + thread * 8);
				weights[row][2 * j] = __ldg(source);
				weights[row][2 * j + 1] = __ldg(source + 1);
			}
		}

		f32 accumulators[ROWS][MAX_TOKENS];
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
#pragma unroll
			for (i32 token = 0; token < MAX_TOKENS; ++token)
			{
				accumulators[row][token] = 0.f;
			}
		}

#pragma unroll
		for (i32 token = 0; token < MAX_TOKENS; ++token)
		{
			if (token >= params.tokens)
			{
				break;
			}

			uint4 x_words[K_SLICES];
#pragma unroll
			for (i32 j = 0; j < K_SLICES; ++j)
			{
				x_words[j] =
					__ldg(reinterpret_cast<const uint4*>(params.x + static_cast<u64>(token) * K + j * K_SLICE_STRIDE + thread * 8));
			}

#pragma unroll
			for (i32 j = 0; j < K_SLICES; ++j)
			{
				const u32 words[4] = { x_words[j].x, x_words[j].y, x_words[j].z, x_words[j].w };
				// BF16 -> FP32 is a 16-bit shift (low half) or a mask (high half): exact, no cvt
				f32 x_values[8];
#pragma unroll
				for (i32 word_index = 0; word_index < 4; ++word_index)
				{
					x_values[2 * word_index] = __uint_as_float(words[word_index] << 16);
					x_values[2 * word_index + 1] = __uint_as_float(words[word_index] & 0xFFFF0000u);
				}

#pragma unroll
				for (i32 row = 0; row < ROWS; ++row)
				{
					const float4 weights0 = weights[row][2 * j], weights1 = weights[row][2 * j + 1];
					f32 row_sum = accumulators[row][token];
					row_sum = fmaf(weights0.x, x_values[0], row_sum);
					row_sum = fmaf(weights0.y, x_values[1], row_sum);
					row_sum = fmaf(weights0.z, x_values[2], row_sum);
					row_sum = fmaf(weights0.w, x_values[3], row_sum);
					row_sum = fmaf(weights1.x, x_values[4], row_sum);
					row_sum = fmaf(weights1.y, x_values[5], row_sum);
					row_sum = fmaf(weights1.z, x_values[6], row_sum);
					row_sum = fmaf(weights1.w, x_values[7], row_sum);
					accumulators[row][token] = row_sum;
				}
			}
		}

		__shared__ f32 warp_sums[ROWS][MAX_TOKENS][WARPS];
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
#pragma unroll
			for (i32 token = 0; token < MAX_TOKENS; ++token)
			{
				f32 row_sum = accumulators[row][token];
#pragma unroll
				for (i32 offset = 16; offset > 0; offset >>= 1)
				{
					row_sum += __shfl_xor_sync(0xFFFFFFFFu, row_sum, offset);
				}

				if (lane == 0)
				{
					warp_sums[row][token][warp] = row_sum;
				}
			}
		}

		__syncthreads();

		if (thread < ROWS * MAX_TOKENS)
		{
			const i32 row = thread / MAX_TOKENS, token = thread % MAX_TOKENS;
			if (token < params.tokens)
			{
				f32 row_sum = 0.f;
#pragma unroll
				for (i32 warp_slot = 0; warp_slot < WARPS; ++warp_slot)
				{
					row_sum += warp_sums[row][token][warp_slot];
				}

				params.out[static_cast<u64>(token) * params.rows + row0 + row] = row_sum;
			}
		}
	}

	inline void Launch(const Params& params, cudaStream_t stream)
	{
		RouterF32GemvKernel<<<params.rows / ROWS, THREADS, 0, stream>>>(params);
	}
}

// packed12_small_m_gemv.cuh
// Register-direct small-m GEMV on lossless 12-bit BF16 weights (m <= 16): out[m, N] = x[m, K] @ W^T.
//
// Operating model (one launch, no shared-memory weight ring unless CP_ASYNC_STAGES > 0):
//   math:     swap-AB mma.m16n8k16: 16 weight rows are the A operand, 8 tokens the B operand (TOKEN_TILES tiles of
//             8 tokens; rows of a tile beyond m read token m - 1 and are discarded at the store). Accumulation FP32.
//   grid:     (N / (ROW_WARPS * 16), K_SPLITS) CTAs of ROW_WARPS * K_WARPS warps. Warp (row_warp, k_warp) of CTA (bx, by) owns
//             row tile bx * ROW_WARPS + row_warp (16 rows) and the UNITS consecutive 64-wide k units starting at
//             (by * K_WARPS + k_warp) * UNITS. Every warp of the grid is one "global warp" gw; the packed weights are
//             stage-major: [unit u of a warp][gw][3 planes][32 lanes] int4, so all warps of the grid read unit u contiguously.
//   weights:  12-bit lossless packing, 3 int4 planes per lane and unit: two planes of low bytes and one of 4-bit
//             codes (sign << 3 | exponent offset). The high byte is rebuilt by one of three decoders (DECODE):
//               HighByteTable  prmt from an 8-entry table of exponents (decoder_low : decoder_high = bytes base .. base + 7), sign or'ed
//               ByteBias       code & 0x87 per byte + base (decoder_low = base in every byte), sign carried in the code byte
//               HalfBias       prmt of the code byte straight into the high byte, then & 0x87FF + base per half
//             Weights outside the 8-exponent window are stored with offset 0 (sign and low byte exact) and fixed
//             after the decode by XORing 7 exponent bits into the right register (escape list: per global warp at
//             most 32 u32 entries seq << 18 | lane << 13 | register << 8 | half << 7 | xor7, sorted by
//             seq = unit; walked with one shfl per entry).
//   pipeline: per warp STAGES units in flight in registers (ld.global.nc.L1::no_allocate, 3 x 16 B per lane and
//             unit). The next unit's loads are issued right after the current unit is decoded, so the loop keeps
//             STAGES units of loads outstanding. With CP_ASYNC_STAGES > 0 the weights instead go through a per-warp
//             cp.async ring in shared memory (CP_ASYNC_STAGES deep) and only x is loaded to registers. ORDER_POINTS puts a
//             branch on %clock after each issue point (ptx::OrderPoint: a read of exactly 0xFFFFFFFF takes it, into an
//             empty function), which ends the basic block so ptxas keeps the loads where they are written instead of
//             sinking them to their first use. X_AT_USE loads
//             the unit's x fragments at use instead of with the weights. ESCAPE_MASK replaces the entry-by-entry escape walk: one
//             warp-uniform bit per unit that holds escapes (one __reduce_or_sync once the list lands); a
//             unit tests its bit and only on a hit ballots the lanes whose entry matches and patches those (the entries
//             patch distinct weights, so the order is irrelevant and the result bitwise identical); no next-entry
//             register / index stays live through the loop.
//   reduce:   the K_WARPS * K_SPLITS partial tiles of a row tile are summed in FP32:
//               SharedMemory     (K_SPLITS 1) every warp stores its float4 fragments to shared memory, one
//                                __syncthreads, then thread t sums slot t over the K warps and stores BF16
//               ClusterToLeader  (cluster 1 x K_SPLITS) only token pairs < ceil(m / 2) are kept ("compact" slots);
//                                rank 0 stores its partials locally, the other ranks push theirs with st.async into
//                                rank 0's shared memory (one transaction mbarrier) and exit; rank 0 waits and sums
//               ClusterToOwners  as above, but the compact slots are split evenly over the ranks: every rank owns
//                                1 / K_SPLITS of the outputs, receives the pushes for them and stores them
//   barriers: cluster barrier arrive (relaxed) after the receive mbarrier is initialised and armed, wait right
//             before the first push, so the arrive/wait latency hides behind the main loop.
// Invariants: the expect_tx byte count must equal the pushed bytes (m-dependent through the
// compact token pairs); scratch never aliases a ring slot (the CP ring and the partial buffers are disjoint);
// K = K_SPLITS * K_WARPS * UNITS * 64; UNITS % STAGES == 0; ESCAPE_MASK needs UNITS <= 32. The cluster
// receive buffers sit after the CP ring, so CP_ASYNC_STAGES > 0 also works with cluster reductions (remote pushes land only
// after every rank's cluster wait, but the local ring is live until the loop ends).

namespace okc::proj::packed12_small_m_gemv
{
	enum class Decode
	{
		HighByteTable,
		ByteBias,
		HalfBias
	};

	enum class Reduce
	{
		SharedMemory,
		ClusterToLeader,
		ClusterToOwners
	};

	constexpr i32 PLANES = 3;       // int4 planes per lane and unit (12-bit format)
	constexpr i32 A_REGISTERS = 16; // A fragment registers per 16-row tile and 64-wide unit (4 k16 steps x 4)
	constexpr i32 ESCAPES_PER_WARP = 32;

	// One k16 step of 8 weights: low bytes of weights 0..3 in low0, 4..7 in low1, their codes in `codes` (low nibble
	// of byte b -> weight b, high nibble -> weight b + 4). Output: 4 BF16 pairs (w0, w1) (w2, w3) (w4, w5) (w6, w7).
	template<Decode DECODE>
	__device__ __forceinline__ void DecodeStep(u32 low0, u32 low1, u32 codes, u32 decoder_low, u32 decoder_high, u32* fragments)
	{
		if constexpr (DECODE == Decode::HighByteTable)
		{
			// the 3-bit offsets select the high byte from the exponent table; the sign bit is or'ed in separately
			const u32 offsets = codes & 0x77777777u;
			const u32 high0 = ptx::Permute(decoder_low, decoder_high, offsets);
			const u32 high1 = ptx::Permute(decoder_low, decoder_high, offsets >> 16);
			fragments[0] = ptx::Permute(low0, high0, 0x5140u) | ((codes << 12) & 0x80008000u);
			fragments[1] = ptx::Permute(low0, high0, 0x7362u) | ((codes << 8) & 0x80008000u);
			fragments[2] = ptx::Permute(low1, high1, 0x5140u) | ((codes << 4) & 0x80008000u);
			fragments[3] = ptx::Permute(low1, high1, 0x7362u) | (codes & 0x80008000u);
		}
		else if constexpr (DECODE == Decode::ByteBias)
		{
			// rotating by 4 brings the high nibbles' sign + offset into the low nibble position of every byte, so
			// one masked add per word rebuilds four high bytes (sign 0x80 survives: offset + base never carries)
			const u32 rotated = ptx::RotateRight<4>(codes);
			const u32 high0 = (codes & 0x87878787u) + decoder_low;
			const u32 high1 = (rotated & 0x87878787u) + decoder_low;
			fragments[0] = ptx::Permute(low0, high0, 0x5140u);
			fragments[1] = ptx::Permute(low0, high0, 0x7362u);
			fragments[2] = ptx::Permute(low1, high1, 0x5140u);
			fragments[3] = ptx::Permute(low1, high1, 0x7362u);
		}
		else
		{
			// the code bytes go straight into the high bytes; the mask keeps sign, offset and the low byte and one
			// 16-bit-lane add of the base per register finishes the exponent
			const u32 rotated = ptx::RotateRight<4>(codes);
			fragments[0] = ptx::Permute(low0, codes, 0x5140u);
			fragments[1] = ptx::Permute(low0, codes, 0x7362u);
			fragments[2] = ptx::Permute(low1, rotated, 0x5140u);
			fragments[3] = ptx::Permute(low1, rotated, 0x7362u);
#pragma unroll
			for (i32 register_index = 0; register_index < 4; ++register_index)
			{
				fragments[register_index] = (fragments[register_index] & 0x87FF87FFu) + decoder_low;
			}
		}
	}

	// A fragments of one 64-wide unit of one row tile: planes 0 and 1 hold the low bytes, plane 2 the codes.
	template<Decode DECODE>
	__device__ __forceinline__ void DecodeUnit(const uint4 (&planes)[PLANES], u32 (&fragments)[A_REGISTERS], u32 decoder_low, u32 decoder_high)
	{
		DecodeStep<DECODE>(planes[0].x, planes[0].y, planes[2].x, decoder_low, decoder_high, fragments + 0);
		DecodeStep<DECODE>(planes[0].z, planes[0].w, planes[2].y, decoder_low, decoder_high, fragments + 4);
		DecodeStep<DECODE>(planes[1].x, planes[1].y, planes[2].z, decoder_low, decoder_high, fragments + 8);
		DecodeStep<DECODE>(planes[1].z, planes[1].w, planes[2].w, decoder_low, decoder_high, fragments + 12);
	}

	// Escape entry: fixes the exponent of one out-of-window weight by XORing 7 bits into its register half.
	__device__ __forceinline__ void PatchEscape(u32 (&fragments)[A_REGISTERS], u32 entry)
	{
		const u32 register_index = (entry >> 8) & 31u;
		const u32 xor_bits = (entry & 0x7Fu) << (8 + ((entry >> 7) & 1u) * 16);
#pragma unroll
		for (i32 fragment_index = 0; fragment_index < A_REGISTERS; ++fragment_index)
		{
			if (register_index == static_cast<u32>(fragment_index))
			{
				fragments[fragment_index] ^= xor_bits;
			}
		}
	}

	__device__ __forceinline__ void Add4(float4& sum, const float4& value)
	{
		sum.x += value.x;
		sum.y += value.y;
		sum.z += value.z;
		sum.w += value.w;
	}

	// Slot slot_index of `count` float4 slots summed over `parts` partial copies (stride `stride`): adjacent threads take
	// adjacent slots, so both the partial loads and the emitted stores stay coalesced.
	template<class Emit>
	__device__ __forceinline__ void SumPartials(
		const float4* source, i32 count, i32 parts, i32 stride, i32 thread, i32 threads, Emit emit)
	{
		for (i32 slot_index = thread; slot_index < count; slot_index += threads)
		{
			float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
			for (i32 part = 0; part < parts; ++part)
			{
				Add4(sum, source[static_cast<u64>(part) * stride + slot_index]);
			}

			emit(slot_index, sum);
		}
	}

	struct Params
	{
		const int4* weights;    // [UNITS][global warp][3][32] int4, stage-major
		const __nv_bfloat16* x; // [m][K]
		__nv_bfloat16* out;     // [m][N]
		const u32* escapes;     // [global warp][32]
		// decoder constants (low / high word of the packing's 64-bit table); kept as an 8-byte aligned pair right
		// after the pointers so one LDC.64 fetches both
		u32 decoder_low;
		u32 decoder_high;
		i32 tokens; // m (the kernel uses Config::FIXED_TOKENS instead when that is non-zero)
	};

	// Config (one struct per instance): TOKEN_TILES, STAGES (units in flight),
	// REDUCE, MAX_THREADS (launch bound), FIXED_TOKENS (0 = runtime m), OUTPUT_ROWS, K, ROW_WARPS, K_WARPS, UNITS (per warp),
	// K_SPLITS (grid y = cluster size), CP_ASYNC_STAGES (0 = register ring), DECODE, X_AT_USE, ORDER_POINTS, ESCAPE_MASK.
	template<class Config>
	struct Shape
	{
		static constexpr i32 WARPS = Config::ROW_WARPS * Config::K_WARPS;
		static constexpr i32 THREADS = WARPS * 32;
		static constexpr i32 ROWS_PER_CTA = Config::ROW_WARPS * 16;
		static constexpr i32 GRID_X = Config::OUTPUT_ROWS / ROWS_PER_CTA;
		static constexpr i32 GLOBAL_WARPS = GRID_X * Config::K_SPLITS * WARPS;
		static constexpr bool CLUSTER = Config::REDUCE != Reduce::SharedMemory;
		static constexpr i32 RING_BYTES = Config::CP_ASYNC_STAGES * WARPS * PLANES * 512;
		static_assert(Config::K == Config::K_SPLITS * Config::K_WARPS * Config::UNITS * 64, "K split");
		static_assert(Config::OUTPUT_ROWS % ROWS_PER_CTA == 0, "row tiles");
		static_assert(Config::UNITS % Config::STAGES == 0 && Config::UNITS >= Config::STAGES, "stages");
		static_assert(THREADS <= Config::MAX_THREADS, "launch bound");
		static_assert(CLUSTER ? Config::K_SPLITS >= 2 : Config::K_SPLITS == 1, "cluster = K split");
		static_assert(!CLUSTER || Config::TOKEN_TILES == 1, "compact slots need one token tile");
		static_assert(Config::K_WARPS > 1, "K_WARPS > 1: the reductions sum K warps");

		// token pairs (B fragment columns 2t, 2t + 1) that hold real tokens: the compact reductions move only these
		static constexpr __host__ __device__ i32 TokenPairs(i32 tokens)
		{
			return (4 * Config::TOKEN_TILES) < ((tokens + 1) >> 1) ? (4 * Config::TOKEN_TILES) : ((tokens + 1) >> 1);
		}

		static constexpr u64 SharedBytes(i32 tokens)
		{
			const u64 slots = static_cast<u64>(TokenPairs(tokens)) * 128;
			if constexpr (Config::REDUCE == Reduce::SharedMemory)
			{
				return RING_BYTES + static_cast<u64>(WARPS) * Config::TOKEN_TILES * 512;
			}
			else if constexpr (Config::REDUCE == Reduce::ClusterToLeader)
			{
				return RING_BYTES + static_cast<u64>(Config::K_SPLITS) * WARPS * slots;
			}
			else
			{
				return RING_BYTES + static_cast<u64>(WARPS) * slots;
			}
		}
	};

	template<class Config>
	__global__ __launch_bounds__(Config::MAX_THREADS) void Packed12SmallMGemvKernel(
		const Params params, const okc::TraceHandle<Shape<Config>::WARPS> trace)
	{
		using KernelShape = Shape<Config>;
		constexpr i32 TOKEN_TILES = Config::TOKEN_TILES, STAGES = Config::STAGES;
		constexpr i32 ROW_WARPS = Config::ROW_WARPS, K_WARPS = Config::K_WARPS, UNITS = Config::UNITS;
		constexpr i32 K_SPLITS = Config::K_SPLITS, CP_ASYNC_STAGES = Config::CP_ASYNC_STAGES, WARPS = KernelShape::WARPS;
		constexpr i32 OUTPUT_ROWS = Config::OUTPUT_ROWS, K = Config::K;
		constexpr Reduce REDUCE = Config::REDUCE;

		const i32 tokens = Config::FIXED_TOKENS ? Config::FIXED_TOKENS : params.tokens;
		extern __shared__ __align__(16) u8 dynamic_smem[];
		__shared__ __align__(8) u64 receive_bar;

		const i32 thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
		const i32 row_warp = warp % ROW_WARPS, k_warp = warp / ROW_WARPS;
		const i32 global_warp = (blockIdx.y * KernelShape::GRID_X + blockIdx.x) * WARPS + warp;
		const i32 unit0 = (blockIdx.y * K_WARPS + k_warp) * UNITS;
		const i32 pairs = KernelShape::TokenPairs(tokens);
		const u32 bar = ptx::SharedAddress(&receive_bar);

		// The receive mbarrier is armed with the full byte count before this CTA arrives on the cluster barrier, and
		// no rank pushes before its cluster wait, so a push can never complete a transaction on an unarmed barrier.
		u32 rank = 0;
		if constexpr (REDUCE == Reduce::ClusterToLeader)
		{
			rank = ptx::ClusterRank();
			if (rank == 0 && thread == 0)
			{
				ptx::MbarInit(bar, 1);
				ptx::FenceMbarrierInit();
			}

			if (rank == 0)
			{
				__syncthreads();
				if (thread == 0)
				{
					const u32 parts = static_cast<u32>((K_SPLITS - 1) * WARPS);
					ptx::MbarArriveExpectTx(bar, parts * pairs * 128u);
				}
			}
			ptx::ClusterArriveRelaxed();
		}
		else if constexpr (REDUCE == Reduce::ClusterToOwners)
		{
			rank = ptx::ClusterRank();
			if (thread == 0)
			{
				ptx::MbarInit(bar, 1);
			}

			__syncthreads();
			if (thread == 0)
			{
				// every rank owns 1 / K_SPLITS of the slots and receives the other ranks' partials of them
				const i32 parts = (K_SPLITS - 1) * WARPS;
				ptx::MbarArriveExpectTx(bar, parts * pairs * 128u / K_SPLITS);
				ptx::FenceMbarrierInit();
			}
			ptx::ClusterArriveRelaxed();
		}

		const u32 lane_escape = ptx::LoadNcUnfenced(params.escapes + static_cast<u64>(global_warp) * ESCAPES_PER_WARP + lane);

		const int4* weight_base = params.weights + static_cast<u64>(global_warp) * (PLANES * 32) + lane;
		const u64 unit_stride = static_cast<u64>(KernelShape::GLOBAL_WARPS) * (PLANES * 32);
		// lane q of a token-row group reads the 16 contiguous x values k = 16 (q & 3) .. +15 of the unit: the weights
		// are packed with the matching k permutation, so the sum over k is unchanged
		const __nv_bfloat16* x_base = params.x + static_cast<u64>(unit0) * 64 + (lane & 3) * 16;

		int4* ring = reinterpret_cast<int4*>(dynamic_smem);
		auto stage_weights = [&](i32 slot, i32 unit)
		{
			if constexpr (CP_ASYNC_STAGES > 0)
			{
				if (unit < UNITS)
				{
#pragma unroll
					for (i32 l = 0; l < PLANES; ++l)
					{
						const u32 destination = ptx::SharedAddress(ring + ((slot * WARPS + warp) * PLANES + l) * 32 + lane);
						ptx::CpAsync16(destination, weight_base + static_cast<u64>(unit) * unit_stride + l * 32, 16);
					}
				}
				ptx::CpAsyncCommit();
			}
		};

#pragma unroll
		for (i32 cp_stage = 0; cp_stage < CP_ASYNC_STAGES; ++cp_stage)
		{
			stage_weights(cp_stage, cp_stage);
		}

		uint4 planes[STAGES][PLANES];
		uint4 x_registers[STAGES][TOKEN_TILES][2];
		auto load_unit = [&](i32 slot, i32 unit)
		{
			if constexpr (CP_ASYNC_STAGES == 0)
			{
#pragma unroll
				for (i32 l = 0; l < PLANES; ++l)
				{
					planes[slot][l] = ptx::LoadNcNoAllocateUnfenced(weight_base + static_cast<u64>(unit) * unit_stride + l * 32);
				}
			}

			if constexpr (!Config::X_AT_USE)
			{
#pragma unroll
				for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
				{
					const __nv_bfloat16* source = x_base + static_cast<u64>(min(token_tile * 8 + (lane >> 2), tokens - 1)) * K + unit * 64;
					x_registers[slot][token_tile][0] = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source));
					x_registers[slot][token_tile][1] = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source + 8));
				}
			}
		};

#pragma unroll
		for (i32 stage = 0; stage < STAGES; ++stage)
		{
			load_unit(stage, stage);
		}

		if constexpr (Config::ORDER_POINTS)
		{
			ptx::OrderPoint(params.out);
		}

		f32 acc[TOKEN_TILES][4];
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
#pragma unroll
			for (i32 element = 0; element < 4; ++element)
			{
				acc[token_tile][element] = 0.f;
			}
		}

		// the warp's escape list is walked in unit order: next_escape is the first entry not yet applied
		// this shfl is the first consumer of a global load (the escape list, issued before the weights): its wait is
		// the first DRAM round trip under the kernel's own weight burst
		u32 next_escape = 0;
		i32 escape_index = 0;
		u32 escape_mask = 0;
		if constexpr (Config::ESCAPE_MASK)
		{
			static_assert(UNITS <= 32, "one mask bit per unit");
			const u32 sequence = lane_escape >> 18;
			escape_mask = __reduce_or_sync(0xFFFFFFFFu, sequence < UNITS ? 1u << sequence : 0u);
		}
		else
		{
			next_escape = __shfl_sync(0xFFFFFFFFu, lane_escape, 0);
		}

#pragma unroll 1
		for (i32 i = 0; i < UNITS; i += STAGES)
		{
#pragma unroll
			for (i32 stage = 0; stage < STAGES; ++stage)
			{
				const i32 unit = i + stage;
				if constexpr (CP_ASYNC_STAGES > 0)
				{
					ptx::CpAsyncWait<CP_ASYNC_STAGES - 1>();
#pragma unroll
					for (i32 l = 0; l < PLANES; ++l)
					{
						planes[stage][l] = ptx::LoadSharedV4Unfenced(
							ptx::SharedAddress(ring + (((unit % CP_ASYNC_STAGES) * WARPS + warp) * PLANES + l) * 32 + lane));
					}
				}

				u32 x_fragments[TOKEN_TILES][8];
				if constexpr (Config::X_AT_USE)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						const __nv_bfloat16* source =
							x_base + static_cast<u64>(min(token_tile * 8 + (lane >> 2), tokens - 1)) * K + unit * 64;
						const uint4 x_low = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source)),
									x_high = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source + 8));
						x_fragments[token_tile][0] = x_low.x;
						x_fragments[token_tile][1] = x_low.y;
						x_fragments[token_tile][2] = x_low.z;
						x_fragments[token_tile][3] = x_low.w;
						x_fragments[token_tile][4] = x_high.x;
						x_fragments[token_tile][5] = x_high.y;
						x_fragments[token_tile][6] = x_high.z;
						x_fragments[token_tile][7] = x_high.w;
					}
				}

				u32 weight_fragments[A_REGISTERS];
				DecodeUnit<Config::DECODE>(planes[stage], weight_fragments, params.decoder_low, params.decoder_high);

				if constexpr (CP_ASYNC_STAGES > 0)
				{
					stage_weights(unit % CP_ASYNC_STAGES, unit + CP_ASYNC_STAGES);
				}

				if constexpr (!Config::X_AT_USE)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						x_fragments[token_tile][0] = x_registers[stage][token_tile][0].x;
						x_fragments[token_tile][1] = x_registers[stage][token_tile][0].y;
						x_fragments[token_tile][2] = x_registers[stage][token_tile][0].z;
						x_fragments[token_tile][3] = x_registers[stage][token_tile][0].w;
						x_fragments[token_tile][4] = x_registers[stage][token_tile][1].x;
						x_fragments[token_tile][5] = x_registers[stage][token_tile][1].y;
						x_fragments[token_tile][6] = x_registers[stage][token_tile][1].z;
						x_fragments[token_tile][7] = x_registers[stage][token_tile][1].w;
					}
				}

				if (unit + STAGES < UNITS)
				{
					load_unit(stage, unit + STAGES);
				}

				if constexpr (Config::ORDER_POINTS)
				{
					ptx::OrderPoint(params.out);
				}

				const u32 sequence = static_cast<u32>(unit);
				if constexpr (Config::ESCAPE_MASK)
				{
					if ((escape_mask >> sequence) & 1u)
					{
						u32 hits = __ballot_sync(0xFFFFFFFFu, (lane_escape >> 18) == sequence);
						while (hits != 0)
						{
							const i32 source_lane = __ffs(hits) - 1;
							hits &= hits - 1;
							const u32 entry = __shfl_sync(0xFFFFFFFFu, lane_escape, source_lane);
							if (lane == static_cast<i32>((entry >> 13) & 31u))
							{
								PatchEscape(weight_fragments, entry);
							}
						}
					}
				}
				else if ((next_escape >> 18) == sequence)
				{
					do
					{
						if (lane == static_cast<i32>((next_escape >> 13) & 31u))
						{
							PatchEscape(weight_fragments, next_escape);
						}

						++escape_index;
						next_escape =
							escape_index < ESCAPES_PER_WARP ? __shfl_sync(0xFFFFFFFFu, lane_escape, escape_index) : 0xFFFFFFFFu;
					} while ((next_escape >> 18) == sequence);
				}

#pragma unroll
				for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
				{
#pragma unroll
					for (i32 k_step = 0; k_step < 4; ++k_step)
					{
						ptx::MmaBf16(acc[token_tile], weight_fragments[4 * k_step], weight_fragments[4 * k_step + 1], weight_fragments[4 * k_step + 2], weight_fragments[4 * k_step + 3], x_fragments[token_tile][2 * k_step], x_fragments[token_tile][2 * k_step + 1]);
					}
				}
			}
		}

		if constexpr (CP_ASYNC_STAGES > 0)
		{
			ptx::CpAsyncWait<0>();
		}

		const i32 row0 = blockIdx.x * KernelShape::ROWS_PER_CTA;
		// full slots: slot_index = (row_tile * TOKEN_TILES + n) * 32 + lane (the mma C fragment layout as is)
		auto emit_full = [&](i32 slot_index, float4 slot_sum)
		{
			const i32 slot_lane = slot_index & 31, rest = slot_index >> 5, token_tile = rest % TOKEN_TILES, row_tile = rest / TOKEN_TILES;
			const f32 values[4] = { slot_sum.x, slot_sum.y, slot_sum.z, slot_sum.w };
#pragma unroll
			for (i32 element = 0; element < 4; ++element)
			{
				const i32 token = token_tile * 8 + 2 * (slot_lane & 3) + (element & 1);
				const i32 row = row0 + row_tile * 16 + (slot_lane >> 2) + 8 * (element >> 1);
				if (token < tokens)
				{
					params.out[static_cast<u64>(token) * OUTPUT_ROWS + row] = __float2bfloat16_rn(values[element]);
				}
			}
		};
		// compact slots (one token tile): slot_index = (tile * pairs + t) * 8 + g, only token pairs t < pairs
		auto emit_compact = [&](i32 slot_index, float4 slot_sum)
		{
			const i32 row_in_group = slot_index & 7, rest = slot_index >> 3, token_pair = rest % pairs, row_tile = rest / pairs;
			const f32 values[4] = { slot_sum.x, slot_sum.y, slot_sum.z, slot_sum.w };
#pragma unroll
			for (i32 element = 0; element < 4; ++element)
			{
				const i32 token = 2 * token_pair + (element & 1);
				const i32 row = row0 + row_tile * 16 + row_in_group + 8 * (element >> 1);
				if (token < tokens)
				{
					params.out[static_cast<u64>(token) * OUTPUT_ROWS + row] = __float2bfloat16_rn(values[element]);
				}
			}
		};

		if constexpr (REDUCE == Reduce::SharedMemory)
		{
			float4* partials = reinterpret_cast<float4*>(dynamic_smem + KernelShape::RING_BYTES);
			constexpr i32 SLOTS = ROW_WARPS * TOKEN_TILES * 32;
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
				partials[(static_cast<u64>(warp) * TOKEN_TILES + token_tile) * 32 + lane] =
					make_float4(acc[token_tile][0], acc[token_tile][1], acc[token_tile][2], acc[token_tile][3]);
			}
			__syncthreads();
			SumPartials(partials, SLOTS, K_WARPS, SLOTS, thread, KernelShape::THREADS, emit_full);
		}
		else if constexpr (REDUCE == Reduce::ClusterToLeader)
		{
			const i32 slots = ROW_WARPS * pairs * 8;
			const i32 token_pair = lane & 3, row_in_group = lane >> 2;
			float4* receive = reinterpret_cast<float4*>(dynamic_smem + KernelShape::RING_BYTES);
			ptx::ClusterWait();
			// rank 0's own partials are plain shared stores; only the other ranks push with st.async
			if (token_pair < pairs)
			{
				const i32 slot_index = (row_warp * pairs + token_pair) * 8 + row_in_group;
				float4* destination = receive + static_cast<u64>(rank * K_WARPS + k_warp) * slots + slot_index;
				const float4 partial = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
				if (rank == 0)
				{
					*destination = partial;
				}
				else
				{
					ptx::StAsync(ptx::MapShared(ptx::SharedAddress(destination), 0), partial, ptx::MapShared(bar, 0));
				}
			}
			if (rank != 0)
			{
				return;
			}

			__syncthreads();
			ptx::MbarWaitCluster(bar, 0);
			SumPartials(receive, slots, K_SPLITS * K_WARPS, slots, thread, KernelShape::THREADS, emit_compact);
		}
		else
		{
			const i32 slots = ROW_WARPS * pairs * 8, owned = slots / K_SPLITS;
			float4* receive = reinterpret_cast<float4*>(dynamic_smem + KernelShape::RING_BYTES);
			const i32 token_pair = lane & 3, row_in_group = lane >> 2;
			ptx::ClusterWait();
			auto push = [&](i32 slot_index, i32 part, float4 partial)
			{
				const i32 owner = slot_index / owned, local_slot = slot_index % owned;
				float4* destination = receive + static_cast<u64>(part) * owned + local_slot;
				if (rank == static_cast<u32>(owner))
				{
					*destination = partial;
				}
				else
				{
					ptx::StAsync(ptx::MapShared(ptx::SharedAddress(destination), owner), partial, ptx::MapShared(bar, owner));
				}
			};
			if (token_pair < pairs)
			{
				push((row_warp * pairs + token_pair) * 8 + row_in_group, rank * K_WARPS + k_warp, make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]));
			}
			__syncthreads();
			ptx::MbarWaitCluster(bar, 0);
			SumPartials(receive, owned, K_SPLITS * K_WARPS, owned, thread, KernelShape::THREADS,
				[&](i32 slot_index, float4 slot_sum)
				{
					emit_compact(rank * owned + slot_index, slot_sum);
				});
		}
	}

	// A launch error stays in cudaGetLastError() for the caller. The routes keep tokens inside 1..TOKEN_TILES * 8.
	template<class Config>
	void Launch(const Params& params, const okc::TraceHandle<Shape<Config>::WARPS>& trace, cudaStream_t stream)
	{
		using KernelShape = Shape<Config>;
		const i32 tokens = Config::FIXED_TOKENS ? Config::FIXED_TOKENS : params.tokens;
		// CLUSTER: the K_SPLITS CTAs of a row tile (grid y) form one cluster; K_SPLITS is 1 otherwise (no attribute)
		okc::Launch<Packed12SmallMGemvKernel<Config>>(okc::LaunchSpec{ dim3(KernelShape::GRID_X, Config::K_SPLITS), dim3(KernelShape::THREADS),
												  KernelShape::SharedBytes(tokens), stream, false, dim3(1, Config::K_SPLITS) },
			params, trace);
	}

	// The launch geometry of an instance, the one source for prepare(): row warps, K warps, units per warp, K splits.
	template<class Config>
	std::vector<int64_t> LaunchGeometry()
	{
		return { Config::ROW_WARPS, Config::K_WARPS, Config::UNITS, Config::K_SPLITS };
	}

	// The instances: the values every instance but a few shares; an instance overrides the rest and sets OUTPUT_ROWS, K,
	// K_WARPS, UNITS and DECODE. Decoder, units in flight, CTA shape and reduction were each chosen by timing at the
	// instance's m.
	struct ConfigDefaults
	{
		static constexpr i32 TOKEN_TILES = 1;
		static constexpr i32 STAGES = 2;
		static constexpr Reduce REDUCE = Reduce::SharedMemory;
		static constexpr i32 MAX_THREADS = 256;
		static constexpr i32 FIXED_TOKENS = 0;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_SPLITS = 1;
		static constexpr i32 CP_ASYNC_STAGES = 0;
		static constexpr bool X_AT_USE = false;
		static constexpr bool ORDER_POINTS = false;
		static constexpr bool ESCAPE_MASK = false;
	};

	// qkv_gate m 8: HalfBias; 144 x 4 CTAs (cluster 1 x 4: the K quarters of a 16-row tile) x 4 K warps of
	// 8 units; each rank stores 1 / 4 of the outputs (ClusterToOwners)
	struct QkvTokens8Config : ConfigDefaults
	{
		static constexpr Reduce REDUCE = Reduce::ClusterToOwners;
		static constexpr i32 FIXED_TOKENS = 8;
		static constexpr i32 OUTPUT_ROWS = 2304;
		static constexpr i32 K = 8192;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS = 8;
		static constexpr i32 K_SPLITS = 4;
		static constexpr Decode DECODE = Decode::HalfBias;
	};

	// o m 2..8: HighByteTable, x at use; 512 CTAs x 8 K warps of 2 units (the o packing, shared with OProjectionTokens16Config)
	struct OProjectionTokens8Config : ConfigDefaults
	{
		static constexpr i32 OUTPUT_ROWS = 8192;
		static constexpr i32 K = 1024;
		static constexpr i32 K_WARPS = 8;
		static constexpr i32 UNITS = 2;
		static constexpr Decode DECODE = Decode::HighByteTable;
		static constexpr bool X_AT_USE = true;
	};

	// o m 16: the o packing, 2 token tiles, 16 fixed tokens, x at use; 512 CTAs x 8 K warps of 2 units
	struct OProjectionTokens16Config : OProjectionTokens8Config
	{
		static constexpr i32 TOKEN_TILES = 2;
		static constexpr i32 FIXED_TOKENS = 16;
	};

	// pooler m 2..8: HalfBias decoder and escape mask; 128 CTAs x 2 row warps x 16 K warps of 8 units, 1 in flight
	struct PoolerTokens8Config : ConfigDefaults
	{
		static constexpr i32 STAGES = 1;
		static constexpr i32 MAX_THREADS = 1024;
		static constexpr i32 OUTPUT_ROWS = 4096;
		static constexpr i32 K = 8192;
		static constexpr i32 ROW_WARPS = 2;
		static constexpr i32 K_WARPS = 16;
		static constexpr i32 UNITS = 8;
		static constexpr Decode DECODE = Decode::HalfBias;
		static constexpr bool X_AT_USE = true;
		static constexpr bool ESCAPE_MASK = true;
	};

	// pooler m 9..16: ByteBias, 2-deep per-warp cp.async weight ring, x 2 units ahead; 256 CTAs x 8 K warps
	// of 16 units
	struct PoolerTokens16Config : ConfigDefaults
	{
		static constexpr i32 TOKEN_TILES = 2;
		static constexpr i32 OUTPUT_ROWS = 4096;
		static constexpr i32 K = 8192;
		static constexpr i32 K_WARPS = 8;
		static constexpr i32 UNITS = 16;
		static constexpr i32 CP_ASYNC_STAGES = 2;
		static constexpr Decode DECODE = Decode::ByteBias;
		static constexpr bool ORDER_POINTS = true;
	};

	// unpooler m 8 (rows 0..1023): HighByteTable; 64 x 2 CTAs (cluster 1 x 2: the K halves of a 16-row tile)
	// x 16 K warps of 2 units; rank 1 pushes its partials to rank 0 (ClusterToLeader)
	struct UnpoolerTokens8Config : ConfigDefaults
	{
		static constexpr Reduce REDUCE = Reduce::ClusterToLeader;
		static constexpr i32 MAX_THREADS = 512;
		static constexpr i32 FIXED_TOKENS = 8;
		static constexpr i32 OUTPUT_ROWS = 1024;
		static constexpr i32 K = 4096;
		static constexpr i32 K_WARPS = 16;
		static constexpr i32 UNITS = 2;
		static constexpr i32 K_SPLITS = 2;
		static constexpr Decode DECODE = Decode::HighByteTable;
	};

	// unpooler m 9..16: ByteBias, 2-deep cp.async weight ring, x 2 units ahead; 256 CTAs x 2 row warps x 4 K
	// warps of 16 units
	struct UnpoolerTokens16Config : ConfigDefaults
	{
		static constexpr i32 TOKEN_TILES = 2;
		static constexpr i32 OUTPUT_ROWS = 8192;
		static constexpr i32 K = 4096;
		static constexpr i32 ROW_WARPS = 2;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS = 16;
		static constexpr i32 CP_ASYNC_STAGES = 2;
		static constexpr Decode DECODE = Decode::ByteBias;
	};
}

// wgmma_gemv_router_binding.cu
// Extension "wgmma_gemv_router": the packed12 wgmma GEMMs at m 112..128, the FP32 GEMV, burst
// and reduce-add routers, the inline-escapes GEMV of qkv at m 1 and the small-m GEMV
// instances (m 2..16). Entry points take raw pointers (int64) and the CUDA stream and
// return a cudaError_t (or -1 for an unsupported shape); the Python side checks the code.

// packed12 wgmma GEMM instances: 0 = unpooler m 128 (no split), 1 = pooler m 128 (cluster K split of 2); x [m][k], m <= 128, out [128][n]
int64_t packed12_wgmma_run(int64_t index, int64_t weights, int64_t tables, int64_t x, int64_t out, int64_t exponent_base_bytes, int64_t tokens, int64_t stream)
{
	namespace packed12_wgmma = okc::packed12_wgmma;
	const i32 tokens_i32 = static_cast<i32>(tokens);
	return index == 0 ? packed12_wgmma::Run<packed12_wgmma::UnpoolerTokens128>(weights, tables, x, out, exponent_base_bytes, stream, tokens_i32)
		: index == 1  ? packed12_wgmma::Run<packed12_wgmma::PoolerTokens128>(weights, tables, x, out, exponent_base_bytes, stream, tokens_i32)
					  : static_cast<int64_t>(cudaErrorInvalidValue);
}

// The K split of packed12 wgmma GEMM instance `index`: what prepare() packs its escape tables for.
int64_t packed12_wgmma_split(int64_t index)
{
	return index == 0 ? okc::packed12_wgmma::UnpoolerTokens128::SPLIT : okc::packed12_wgmma::PoolerTokens128::SPLIT;
}

// router m 8: RouterBurst<TOKEN_TILES 1, GROUP_TILES 1, CLUSTER_SIZE 4>; m 16: <2, 2, 8>
int64_t router_burst_run(int64_t x, int64_t weights, int64_t out, int64_t tokens, int64_t stream)
{
	const int4* weight_data = reinterpret_cast<const int4*>(weights);
	const __nv_bfloat16* x_data = reinterpret_cast<const __nv_bfloat16*>(x);
	f32* out_data = reinterpret_cast<f32*>(out);
	const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

	if (tokens == 8)
	{
		return static_cast<int64_t>(okc::proj::router_burst::Launch<1, 1, 4>(weight_data, x_data, out_data, cuda_stream));
	}

	if (tokens == 16)
	{
		return static_cast<int64_t>(okc::proj::router_burst::Launch<2, 2, 8>(weight_data, x_data, out_data, cuda_stream));
	}

	return -1;
}

// router m 1: FP32 GEMV router on the FP32 weights as given (one row per CTA, 256 CTAs)
int64_t router_f32_gemv_run(int64_t weights, int64_t x, int64_t out, int64_t stream)
{
	const okc::proj::router_f32_gemv::Params params{ reinterpret_cast<const f32*>(weights), reinterpret_cast<const __nv_bfloat16*>(x),
		reinterpret_cast<f32*>(out), 1, 256, {} };
	okc::proj::router_f32_gemv::Launch(params, reinterpret_cast<cudaStream_t>(stream));
	return static_cast<int64_t>(cudaGetLastError());
}

// router m 33..256: reduce-add router on the pre-tiled W, `splits` K splits (grid 4 x ceil(m / 64) x splits
// <= the SM count)
int64_t router_reduce_add_run(int64_t x, int64_t weights, int64_t out, int64_t counters, int64_t tokens, int64_t splits, int64_t stream)
{
	const okc::proj::router_reduce_add::Params params{ reinterpret_cast<const void*>(weights), reinterpret_cast<const void*>(x),
		reinterpret_cast<f32*>(out), reinterpret_cast<u32*>(counters), static_cast<i32>(tokens), static_cast<i32>(splits), {} };
	okc::proj::router_reduce_add::Launch(params, reinterpret_cast<cudaStream_t>(stream));
	return static_cast<int64_t>(cudaGetLastError());
}

// qkv_gate m 1: 12-bit GEMV with its escape work inline, 2 rows x 512 threads per CTA, in warp 0, x[k] after the warp sums
int64_t packed12_gemv_inline_escapes_run(
	int64_t low, int64_t codes, int64_t x, int64_t table, int64_t table_rows, int64_t out, int64_t exponent_base_bytes, int64_t stream)
{
	namespace inline_escapes = okc::proj::packed12_gemv_inline_escapes;
	inline_escapes::Params params{};
	params.low = reinterpret_cast<const u8*>(low);
	params.codes = reinterpret_cast<const u8*>(codes);
	params.x = reinterpret_cast<const __nv_bfloat16*>(x);
	params.table = reinterpret_cast<const int2*>(table);
	params.table_rows = static_cast<i32>(table_rows);
	params.out = reinterpret_cast<__nv_bfloat16*>(out);
	params.exponent_base_bytes = static_cast<u32>(exponent_base_bytes);
	inline_escapes::Launch(params, reinterpret_cast<cudaStream_t>(stream));
	return static_cast<int64_t>(cudaGetLastError());
}

// small-m GEMV instances, index = the Python _SMALL_M_INSTANCES table's: 0 qkv m 8, 1 o m 2..8, 2 o m 16, 3 pooler m 2..8,
// 4 pooler m 9..16, 5 unpooler m 8 (rows 0..1023), 6 unpooler m 9..16. decoder_words = the packing's decoder constant
// (low word decoder_low, high word decoder_high).
int64_t packed12_small_m_gemv_run(
	int64_t index, int64_t weights, int64_t escapes, int64_t x, int64_t out, int64_t decoder_words, int64_t tokens, int64_t stream)
{
	namespace small_m = okc::proj::packed12_small_m_gemv;
	small_m::Params params{};
	params.weights = reinterpret_cast<const int4*>(weights);
	params.escapes = reinterpret_cast<const u32*>(escapes);
	params.x = reinterpret_cast<const __nv_bfloat16*>(x);
	params.out = reinterpret_cast<__nv_bfloat16*>(out);
	params.decoder_low = static_cast<u32>(decoder_words);
	params.decoder_high = static_cast<u32>(static_cast<u64>(decoder_words) >> 32);
	params.tokens = static_cast<i32>(tokens);
	const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

	switch (index)
	{
	case 0:
		small_m::Launch<small_m::QkvTokens8Config>(params, {}, cuda_stream);
		break;
	case 1:
		small_m::Launch<small_m::OProjectionTokens8Config>(params, {}, cuda_stream);
		break;
	case 2:
		small_m::Launch<small_m::OProjectionTokens16Config>(params, {}, cuda_stream);
		break;
	case 3:
		small_m::Launch<small_m::PoolerTokens8Config>(params, {}, cuda_stream);
		break;
	case 4:
		small_m::Launch<small_m::PoolerTokens16Config>(params, {}, cuda_stream);
		break;
	case 5:
		small_m::Launch<small_m::UnpoolerTokens8Config>(params, {}, cuda_stream);
		break;
	case 6:
		small_m::Launch<small_m::UnpoolerTokens16Config>(params, {}, cuda_stream);
		break;
	default:
		return -1;
	}

	return static_cast<int64_t>(cudaGetLastError());
}

// The launch geometry of small-m GEMV instance `index`.
std::vector<int64_t> packed12_small_m_gemv_geometry(int64_t index)
{
	namespace small_m = okc::proj::packed12_small_m_gemv;
	switch (index)
	{
	case 0:
		return small_m::LaunchGeometry<small_m::QkvTokens8Config>();
	case 1:
		return small_m::LaunchGeometry<small_m::OProjectionTokens8Config>();
	case 2:
		return small_m::LaunchGeometry<small_m::OProjectionTokens16Config>();
	case 3:
		return small_m::LaunchGeometry<small_m::PoolerTokens8Config>();
	case 4:
		return small_m::LaunchGeometry<small_m::PoolerTokens16Config>();
	case 5:
		return small_m::LaunchGeometry<small_m::UnpoolerTokens8Config>();
	default:
		return small_m::LaunchGeometry<small_m::UnpoolerTokens16Config>();
	}
}

'''
)

_WGMMA_GEMV_ROUTER_DECLARATIONS = r'''// wgmma_gemv_router_declarations.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdint.h>

#include <vector>

int64_t packed12_wgmma_run(int64_t index, int64_t weights, int64_t tables, int64_t x, int64_t out, int64_t base4, int64_t m, int64_t stream);
int64_t router_burst_run(int64_t x, int64_t w, int64_t out, int64_t m, int64_t stream);
int64_t router_f32_gemv_run(int64_t w, int64_t x, int64_t out, int64_t stream);
int64_t router_reduce_add_run(int64_t x, int64_t w, int64_t out, int64_t counters, int64_t m, int64_t splits, int64_t stream);
int64_t packed12_gemv_inline_escapes_run(
	int64_t low, int64_t codes, int64_t x, int64_t table, int64_t table_rows, int64_t out, int64_t base4, int64_t stream);
int64_t packed12_small_m_gemv_run(
	int64_t index, int64_t weights, int64_t escapes, int64_t x, int64_t out, int64_t t01, int64_t tokens, int64_t stream);
std::vector<int64_t> packed12_small_m_gemv_geometry(int64_t index);
int64_t packed12_wgmma_split(int64_t index);

'''

_RING_GEMMS_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
'''
    + _CORE_TYPES_H
    + r'''#include <cuda.h>
'''
    + _CORE_CONVERT_CUH
    + _CORE_COPY_CUH
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + r'''#include <cudaTypedefs.h>
'''
    + _CORE_TENSOR_MAP_H
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// gemm/qkv_gate_split_k_gemm.cuh
// qkv_gate projection for m <= 128: out[m, 2304] = x[m, 8192] @ W^T as a cluster split-K
// wgmma GEMM with a push reduction (one instance: ROWS 64, ROW_GROUPS 36, TOKENS 128, SPLIT 3,
// STAGES 8, WAIT_DEPTH 2). Pushed partials are BF16 where BF16_PARTIALS is set, else FP32.
//
// Operating model:
//   shape:    W [2304, 8192] BF16 as given (TMA straight from the original weight), x [m, 8192] BF16, out BF16
//   grid:     (ROW_GROUPS * SPLIT, ceil(m / TOKENS)) = (108, 1), clusters of SPLIT = 3 CTAs along x; CTA (group, rank)
//             owns weight rows [64 group, +64) (the wgmma M) x TOKENS tokens (the wgmma N) over the K range
//             [k_block0, k_block0 + k_blocks) of rank, in 64-wide K blocks: rank 0 gets 42 blocks, ranks 1 and 2 get 43
//   threads:  160 = one consumer warpgroup (warps 0-3) + one producer warp (thread 128 issues all copies)
//   ring:     STAGES slots of [64 rows x 64 k] W (8 KB, 2-D TMA box, evict_first) + [TOKENS x 64 k] x (16 KB, 2-D
//             TMA box, evict_last), 128-byte swizzle; full mbarrier per slot (count 1), empty mbarrier per slot
//             (count 4: lane 0 of each consumer warp). Per item: wait full -> 4 x wgmma m64n128k16 (A = W, B = x)
//             -> commit -> wait_group<WAIT_DEPTH> (two groups stay in flight) -> release item i - WAIT_DEPTH
//   reduce:   the 64 x 128 FP32 partial tile is 16 column groups of 8 tokens (one float4 per thread each); group j
//             is owned by rank j % SPLIT. After wait_group<0> and the cluster barrier (every CTA has armed its receive
//             mbarrier with expect_tx of (SPLIT - 1) x owned_slots x PART_BYTES bytes), each CTA pushes the groups it does not own
//             to their owner's receive buffer with st.async, FP32 or (BF16_PARTIALS, the owner's own partial stays FP32)
//             rounded to BF16 at half the bytes (complete_tx on the owner's mbarrier), waits for its own
//             receive mbarrier, adds the SPLIT partials in rank order (deterministic), rounds to BF16, stages the
//             owned groups token-major through stmatrix.trans in ring slot 0 and stores 16-byte rows
//   barriers: CTA barrier after the ring init + prologue, a second one after arming the receive barrier; the cluster
//             barrier is arrived (relaxed) right after that and waited on by the consumers only after their main
//             loop, so no CTA waits for its peers before it has streamed its K range
// Invariants: the receive buffer lies past the ring and the bars, so pushes can land while the
// owner is still in its main loop; the staging tile reuses ring slot 0 only after wait_group<0> (all TMA writes and
// wgmma reads of the ring are complete) and the producer has issued its last copy; the producer warp must
// still take part in the cluster barrier wait before exiting (a CTA's shared memory must stay alive until every peer
// has pushed into it: the peers' pushes come after their own cluster wait, which needs this CTA's arrive, and this
// CTA only exits after its receive barrier completed).

namespace okc::qkv_gate_split_k
{
	constexpr i32 OUTPUT_ROWS = 2304;
	constexpr i32 K = 8192;
	constexpr i32 THREADS = 160;
	constexpr i32 PRODUCER_THREAD = 128;
	constexpr i32 CONSUMER_WARPS = 4;
	constexpr i32 TRACE_LANES = THREADS / 32;
	constexpr i32 ROWS = 64;         // weight rows per CTA (the wgmma M)
	constexpr i32 ROW_GROUPS = OUTPUT_ROWS / ROWS; // 36 row groups
	constexpr i32 TOKENS = 128;      // tokens per CTA (the wgmma N)
	constexpr i32 SPLIT = 3;         // cluster K split
	constexpr i32 STAGES = 8;        // ring slots
	constexpr i32 WAIT_DEPTH = 2;    // wgmma groups left in flight per item
	constexpr i32 K_BLOCKS = K / 64;
	constexpr i32 WEIGHT_BYTES = ROWS * 128;
	constexpr i32 X_BYTES = TOKENS * 128;
	constexpr i32 STAGE_BYTES = WEIGHT_BYTES + X_BYTES;
	constexpr i32 ACCUMULATORS = ROWS * TOKENS / 128; // per thread of the consumer warpgroup (m64n128)
	constexpr i32 TILE_FLOAT4 = ROWS * TOKENS / 4;    // float4 slots of the partial tile
	constexpr i32 COLUMN_GROUPS = TOKENS / 8;         // 8-token groups, one float4 per thread each
	// receive slots per peer: the largest owned share, whole 128-thread groups
	constexpr i32 OWNED_SLOTS_MAX = ((TILE_FLOAT4 / 128 + SPLIT - 1) / SPLIT) * 128;
	constexpr i32 RECEIVE_BAR_OFFSET = STAGES * STAGE_BYTES + STAGES * 16;
	constexpr i32 RECEIVE_OFFSET = RECEIVE_BAR_OFFSET + 16;
	template<bool BF16_PARTIALS>
	constexpr i32 PART_BYTES = BF16_PARTIALS ? 8 : 16; // receive buffer bytes per float4 slot
	template<bool BF16_PARTIALS>
	constexpr i32 SMEM_BYTES = STAGES * STAGE_BYTES + STAGES * 16 + 16 + (SPLIT - 1) * OWNED_SLOTS_MAX * PART_BYTES<BF16_PARTIALS>;
	constexpr i32 STAGING_STRIDE = 72; // BF16 per staged token row: 64 columns + 8 pad

	struct Params
	{
		__nv_bfloat16* out;
		i32 tokens;
		okc::TraceHandle<TRACE_LANES> trace;
	};

	template<bool BF16_PARTIALS>
	__global__ __launch_bounds__(THREADS) void QkvGateSplitKGemmKernel(
		const __grid_constant__ CUtensorMap weight_map, const __grid_constant__ CUtensorMap x_map, const Params params)
	{
		extern __shared__ __align__(1024) u8 smem[];
		const i32 thread = threadIdx.x, lane = thread & 31;
		const i32 rank = blockIdx.x % SPLIT, row_group = blockIdx.x / SPLIT;
		const i32 token0 = blockIdx.y * TOKENS, row0 = row_group * OUTPUT_ROWS / ROW_GROUPS;
		const i32 k_block0 = K_BLOCKS * rank / SPLIT;
		const i32 k_blocks = K_BLOCKS * (rank + 1) / SPLIT - k_block0;
		const i32 owned_slots = ((TILE_FLOAT4 / 128 + SPLIT - 1 - rank) / SPLIT) * 128;
		const u32 base = ptx::SharedAddress(smem);
		const u32 full_bar0 = base + STAGES * STAGE_BYTES;
		const u32 empty_bar0 = full_bar0 + STAGES * 8;
		const u32 receive_bar = base + RECEIVE_BAR_OFFSET;

		const u64 weight_policy = ptx::EvictFirstPolicy();
		const u64 x_policy = ptx::EvictLastPolicy();
		const auto issue_stage = [&](i32 item)
		{
			const i32 slot = item % STAGES;
			ptx::MbarArriveExpectTx(full_bar0 + slot * 8, STAGE_BYTES);
			ptx::TmaLoad2dHint(
				base + slot * STAGE_BYTES, &weight_map, full_bar0 + slot * 8, (k_block0 + item) * 64, row_group * ROWS, weight_policy);
			ptx::TmaLoad2dHint(
				base + slot * STAGE_BYTES + WEIGHT_BYTES, &x_map, full_bar0 + slot * 8, (k_block0 + item) * 64, token0, x_policy);
		};

		if (thread == PRODUCER_THREAD)
		{
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + i * 8, 1);
				ptx::MbarInit(empty_bar0 + i * 8, CONSUMER_WARPS);
			}
			ptx::MbarInit(receive_bar, 1);
			ptx::FenceProxyAsync();
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				issue_stage(i);
			}
		}
		__syncthreads();

		// arm the receive barrier only once its init is visible to the whole CTA, then publish it cluster-wide
		if (thread == PRODUCER_THREAD)
		{
			ptx::MbarArriveExpectTx(receive_bar, (SPLIT - 1) * owned_slots * PART_BYTES<BF16_PARTIALS>);
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		ptx::ClusterArriveRelaxed();

		if (thread >= PRODUCER_THREAD)
		{
			if (thread == PRODUCER_THREAD)
			{
				for (i32 i = STAGES; i < k_blocks; ++i)
				{
					ptx::MbarWaitCluster(empty_bar0 + (i % STAGES) * 8, ((i / STAGES) - 1) & 1);
					issue_stage(i);
				}
			}

			ptx::ClusterWaitAcquire();
			return;
		}

		f32 acc[ACCUMULATORS];
#pragma unroll
		for (i32 j = 0; j < ACCUMULATORS; ++j)
		{
			acc[j] = ptx::OpaqueZeroF32();
		}

#pragma unroll 1
		for (i32 i = 0; i < k_blocks; ++i)
		{
			const i32 slot = i % STAGES;
			ptx::MbarWaitCluster(full_bar0 + slot * 8, (i / STAGES) & 1);
			ptx::PinF32<ACCUMULATORS>(acc);
			ptx::WgmmaFence();
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				// both operands K-major in the 128-byte swizzle (8-row core groups 1024 B apart); +32 B = +16 in K
				const u64 x_descriptor =
					ptx::SmemDescriptor<ptx::Swizzle::B128>(base + slot * STAGE_BYTES + WEIGHT_BYTES + k * 32, 0, 1024);
				const u64 weight_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(base + slot * STAGE_BYTES + k * 32, 0, 1024);
				ptx::WgmmaBf16Ss<TOKENS>(acc, weight_descriptor, x_descriptor);
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<WAIT_DEPTH>();
			ptx::PinF32<ACCUMULATORS>(acc);

			// WAIT_DEPTH groups are still in flight: item i - WAIT_DEPTH is the newest whose smem reads are done
			const i32 done = i - WAIT_DEPTH;
			if (done >= 0 && done + STAGES < k_blocks)
			{
				if (lane == 0)
				{
					ptx::MbarArrive(empty_bar0 + (done % STAGES) * 8);
				}
			}
		}
		// lets a following programmatic dependent launch start; no effect when none follows
		// (none follows in this file)
		ptx::PdlLaunchDependents();

		ptx::WgmmaWait<0>();

		ptx::ClusterWaitAcquire();

		// group j of 8 tokens goes to rank j % SPLIT; a peer's slot index skips the owner itself
#pragma unroll
		for (i32 j = 0; j < COLUMN_GROUPS; ++j)
		{
			const i32 owner = j % SPLIT, local_slot = (j / SPLIT) * 128 + thread, peer_slot = rank - (rank > owner);
			if (owner != rank)
			{
				const u32 remote_address = ptx::MapShared(base + RECEIVE_OFFSET + (peer_slot * OWNED_SLOTS_MAX + local_slot) * PART_BYTES<BF16_PARTIALS>, owner);
				if constexpr (BF16_PARTIALS)
				{
					ptx::StAsync(remote_address,
						make_uint2(ptx::PackBf16(acc[4 * j], acc[4 * j + 1]), ptx::PackBf16(acc[4 * j + 2], acc[4 * j + 3])),
						ptx::MapShared(receive_bar, owner));
				}
				else
				{
					ptx::StAsync(remote_address, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]),
						ptx::MapShared(receive_bar, owner));
				}
			}
		}

		ptx::MbarWaitCluster(receive_bar, 0);

#pragma unroll
		for (i32 j = 0; j < COLUMN_GROUPS; ++j)
		{
			if (j % SPLIT == rank)
			{
				float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
				for (i32 source_rank = 0; source_rank < SPLIT; ++source_rank)
				{
					const u8* received =
						smem + RECEIVE_OFFSET + ((source_rank - (source_rank > rank)) * OWNED_SLOTS_MAX + (j / SPLIT) * 128 + thread) * PART_BYTES<BF16_PARTIALS>;
					float4 peer;
					if constexpr (BF16_PARTIALS)
					{
						// a BF16 is the high half of the FP32 of the same value
						const uint2 bits = *reinterpret_cast<const uint2*>(received);
						peer = make_float4(__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xFFFF0000u),
							__uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xFFFF0000u));
					}
					else
					{
						peer = *reinterpret_cast<const float4*>(received);
					}

					const float4 part = source_rank == rank ? make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]) : peer;
					sum.x += part.x;
					sum.y += part.y;
					sum.z += part.z;
					sum.w += part.w;
				}
				acc[4 * j] = sum.x;
				acc[4 * j + 1] = sum.y;
				acc[4 * j + 2] = sum.z;
				acc[4 * j + 3] = sum.w;
			}
		}

		ptx::NamedBarrierSync<1, 128>();
#pragma unroll
		for (i32 j = 0; j < COLUMN_GROUPS; ++j)
		{
			if (j % SPLIT == rank)
			{
				const __nv_bfloat162 low = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]);
				const __nv_bfloat162 high = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
				const i32 row_base = (thread / 32) * 16 + ((thread % 16) / 8) * 8;
				const i32 token = 8 * j + thread % 8;
				ptx::StMatrixX2Trans(base + 2 * (token * STAGING_STRIDE + row_base), *reinterpret_cast<const u32*>(&low),
					*reinterpret_cast<const u32*>(&high));
			}
		}
		ptx::NamedBarrierSync<1, 128>();

		for (i32 store_index = thread; store_index < (owned_slots / 128) * 64; store_index += 128)
		{
			const i32 token = (rank + (store_index / 64) * SPLIT) * 8 + (store_index / 8) % 8, row = (store_index % 8) * 8;
			if (token0 + token < params.tokens)
			{
				*reinterpret_cast<uint4*>(params.out + (token0 + token) * OUTPUT_ROWS + row0 + row) =
					*reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(smem) + token * STAGING_STRIDE + row);
			}
		}
	}

	// Weights [N][K] and x [tokens][K] as 2-D 64 x rows boxes. Returns the cudaError_t of the launch.
	template<bool BF16_PARTIALS = false>
	static cudaError_t Launch(const __nv_bfloat16* weights, const __nv_bfloat16* x, const Params& params, cudaStream_t stream)
	{
		const CUtensorMap weight_map = EncodeBf16Sw128(weights, OUTPUT_ROWS, K, ROWS);
		const CUtensorMap x_map = EncodeBf16Sw128(x, static_cast<u64>(params.tokens), K, TOKENS);
		const dim3 grid{ static_cast<u32>(ROW_GROUPS * SPLIT), static_cast<u32>((params.tokens + TOKENS - 1) / TOKENS) };
		return okc::Launch<QkvGateSplitKGemmKernel<BF16_PARTIALS>>(
			okc::LaunchSpec{ grid, dim3(THREADS), SMEM_BYTES<BF16_PARTIALS>, stream, false, dim3(SPLIT) }, weight_map, x_map,
			params);
	}

	// Raw-pointer entry for the extension boundary (qkv_gate m 128): out [m][2304] BF16 = x [m][8192] BF16 . W^T with W
	// [2304][8192] BF16 as given (any m, in tiles of 128 tokens; rows >= m are TMA zero fill and never stored). Returns
	// the cudaError_t of the launch.
	template<bool BF16_PARTIALS = false>
	static inline i64 RunTokens128(i64 weights, i64 x, i64 out, i64 tokens, i64 stream)
	{
		const Params params{ reinterpret_cast<__nv_bfloat16*>(out), static_cast<i32>(tokens), {} };
		return static_cast<i64>(Launch<BF16_PARTIALS>(reinterpret_cast<const __nv_bfloat16*>(weights),
			reinterpret_cast<const __nv_bfloat16*>(x), params, reinterpret_cast<cudaStream_t>(stream)));
	}
}

'''
    + _FLOAT4_ADD_CUH
    + r'''// router_cluster_split.cuh
// Router for 2 <= m <= 32 (m = 32, and the nearby m 2..7, 9..15, 17..31; m 8 and 16 if RouterBurst's route was dropped):
// out[m, 256] FP32 = x[m, 8192] @ (hi + lo)^T on BF16 hi + lo weights with FP32 accumulation, as a swap-AB wgmma GEMM
// with the K dimension split over a 16-CTA cluster.
//
// Operating model (one launch; TOKENS 32, SPLIT 16, STAGES 4):
//   shape:    N = 256 = 4 row tiles of 64 (the wgmma M side: weights are the A operand), tokens = the wgmma N side
//             (TOKENS = 32 tokens per CTA, rows beyond m come from TMA out-of-bounds zero fill); K = 8192 = 128 blocks
//             of 64, split over SPLIT ranks: rank r owns blocks [r * 8, r * 8 + 8)
//   grid:     (4 * SPLIT, ceil(m / TOKENS)) = (64, 1) CTAs, cluster SPLIT along x (rank = blockIdx.x % SPLIT, row tile =
//             blockIdx.x / SPLIT); 128 threads = one warpgroup; thread 0 also issues every TMA
//   weights:  prepare() packs hi and lo per (row tile, k block) as two consecutive [64 rows][64 k] tiles of a
//             [65536][64] BF16 matrix, so one 2-D TMA box of 128 rows brings hi | lo; x comes as a [32 tokens][64 k]
//             box of the activations themselves; both boxes 128B-swizzled
//   pipeline: STAGES-deep ring (20 KB per stage: hi 8 KB | lo 8 KB | x 4 KB), one full mbarrier per stage, no empty
//             barriers: the single consumer warpgroup refills stage `prev` after wgmma.wait_group 1 has retired it,
//             so one k block of wgmma (8 x m64n32k16: hi then lo per k16) stays in flight while the next one is issued
//   reduce:   each rank holds a 64 x 32 FP32 partial tile = 512 float4 slots; slot v belongs to owner rank v / 32;
//             every rank st.async's its slots to the owners' receive buffers (own slots: plain shared store), the
//             owners' receive mbarrier counts (SPLIT - 1) x 32 x 16 bytes, then each rank sums its 32 owned slots
//             over the SPLIT ranks in rank order and stores FP32 out (deterministic order)
//   barriers: the receive mbarrier is initialised during setup and published with fence.mbarrier_init + a relaxed
//             cluster arrive; the matching cluster wait (acquire) sits right before the pushes. No final cluster
//             sync: a rank exits after its own receive barrier completed, i.e. after every push INTO it landed, and
//             it never reads remote shared memory
// Invariants: the receive buffer and barrier lie outside the ring; ranks read only their own shared memory; every
// spin is an mbarrier try_wait loop.

namespace okc::proj::router_cluster_split
{
	constexpr i32 K_BLOCKS = 128; // 8192 / 64
	constexpr i32 ROWS = 64;      // weight rows per CTA (wgmma M)
	constexpr i32 THREADS = 128;
	constexpr i32 WARPS = THREADS / 32;
	constexpr i32 OUTPUT_ROWS = 256;
	constexpr i32 TOKENS = 32;    // tokens per CTA (wgmma N: the m64n32k16 wgmma)
	constexpr i32 SPLIT = 16; // cluster size = K split
	constexpr i32 STAGES = 4;
	constexpr i32 RANK_BLOCKS = K_BLOCKS / SPLIT; // k blocks per rank
	constexpr i32 WEIGHT_BYTES = ROWS * 128;      // one of hi / lo
	constexpr i32 X_BYTES = TOKENS * 128;
	constexpr i32 STAGE_BYTES = 2 * WEIGHT_BYTES + X_BYTES; // hi | lo | x
	constexpr i32 SLOTS = ROWS * TOKENS / 4;               // float4 slots of the partial tile
	constexpr i32 OWNED_SLOTS = SLOTS / SPLIT;                 // slots each rank reduces and stores
	// ring, STAGES full mbarriers, 16-aligned receive mbarrier (+16), receive buffer (SLOTS float4)
	constexpr i32 SMEM_BYTES = STAGES * STAGE_BYTES + STAGES * 8 + 48 + ROWS * TOKENS * 4;

	// one stage: weights box (hi | lo rows of this row tile, k block k_block0 + i) + x box (TOKENS tokens of that k block);
	// the coordinate sums keep this association (row part + rank base + i): another association changes how much of the
	// prologue's address math ptxas keeps uniform
	__device__ __forceinline__ void IssueStage(
		const CUtensorMap* weight_map, const CUtensorMap* x_map, u32 destination, u32 bar, i32 row0, i32 k_block0, i32 i, i32 token0)
	{
		ptx::MbarArriveExpectTx(bar, STAGE_BYTES);
		ptx::TmaLoad2d(destination, weight_map, bar, 0, (row0 / ROWS * K_BLOCKS + k_block0 + i) * ROWS * 2);
		ptx::TmaLoad2d(destination + 2 * WEIGHT_BYTES, x_map, bar, (k_block0 + i) * 64, token0);
	}

	__global__ __launch_bounds__(THREADS) void RouterClusterSplitKernel(const __grid_constant__ CUtensorMap weight_map,
		const __grid_constant__ CUtensorMap x_map, f32* out, i32 tokens, okc::TraceHandle<WARPS> trace)
	{
		extern __shared__ __align__(1024) u8 smem[];

		const i32 thread = threadIdx.x;
		const i32 rank = blockIdx.x % SPLIT;
		const i32 row0 = blockIdx.x / SPLIT * ROWS, token0 = blockIdx.y * TOKENS;
		const u32 base = ptx::SharedAddress(smem), full_bar0 = base + STAGES * STAGE_BYTES;
		const u32 receive_bar = (full_bar0 + STAGES * 8 + 15) & ~15u, receive_base = receive_bar + 16;
		const i32 k_block0 = rank * RANK_BLOCKS;

		if (thread == 0)
		{
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + i * 8, 1);
			}
			ptx::FenceProxyAsync();
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				IssueStage(&weight_map, &x_map, base + i * STAGE_BYTES, full_bar0 + i * 8, row0, k_block0, i, token0);
			}

			ptx::MbarInit(receive_bar, 1);
			ptx::FenceProxyAsync();
			ptx::MbarArriveExpectTx(receive_bar, (SPLIT - 1) * OWNED_SLOTS * 16);
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		ptx::ClusterArriveRelaxed();

		f32 acc[TOKENS / 2];
#pragma unroll
		for (i32 j = 0; j < TOKENS / 2; ++j)
		{
			acc[j] = ptx::OpaqueZeroF32();
		}

		i32 previous = 0;
#pragma unroll 1
		for (i32 i = 0; i < RANK_BLOCKS; ++i)
		{
			const i32 stage = i % STAGES;
			ptx::MbarWaitCluster(full_bar0 + stage * 8, (i / STAGES) & 1);
			const u32 weight_address = base + stage * STAGE_BYTES, x_address = weight_address + 2 * WEIGHT_BYTES;
			// the accumulators must not be touched by the compiler while a wgmma group may write them
#pragma unroll
			for (i32 j = 0; j < TOKENS / 2; ++j)
			{
				ptx::PinF32(acc[j]);
			}
			ptx::WgmmaFence();
#pragma unroll
			for (i32 k_step = 0; k_step < 4; ++k_step)
			{
				const u64 x_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(x_address + k_step * 32, 0, 1024),
						  hi_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(weight_address + k_step * 32, 0, 1024);
				const u64 lo_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(weight_address + WEIGHT_BYTES + k_step * 32, 0, 1024);
				ptx::WgmmaBf16Ss<32>(acc, hi_descriptor, x_descriptor);
				ptx::WgmmaBf16Ss<32>(acc, lo_descriptor, x_descriptor);
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<1>();
#pragma unroll
			for (i32 j = 0; j < TOKENS / 2; ++j)
			{
				ptx::PinF32(acc[j]);
			}

			// k block `previous` retired (wait_group 1): its stage takes block previous + STAGES
			if (i > 0 && previous + STAGES < RANK_BLOCKS && thread == 0)
			{
				const i32 next_block = previous + STAGES, next_stage = next_block % STAGES;
				IssueStage(&weight_map, &x_map, base + next_stage * STAGE_BYTES, full_bar0 + next_stage * 8, row0, k_block0, next_block, token0);
			}
			previous = i;
		}
		ptx::WgmmaWait<0>();

		ptx::ClusterWaitAcquire();

#pragma unroll
		for (i32 j = 0; j < TOKENS / 8; ++j)
		{
			const i32 slot = j * THREADS + thread, owner = slot / OWNED_SLOTS, local_slot = slot % OWNED_SLOTS;
			const float4 value = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
			const u32 address = receive_base + (rank * OWNED_SLOTS + local_slot) * 16;
			if (owner == rank)
			{
				*reinterpret_cast<float4*>(smem + (address - base)) = value;
			}
			else
			{
				ptx::StAsync(ptx::MapShared(address, owner), value, ptx::MapShared(receive_bar, owner));
			}
		}

		__syncthreads();

		ptx::MbarWaitCluster(receive_bar, 0);

		for (i32 owned_slot = thread; owned_slot < OWNED_SLOTS; owned_slot += THREADS)
		{
			float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
			for (i32 source_rank = 0; source_rank < SPLIT; ++source_rank)
			{
				Add4(sum, *reinterpret_cast<const float4*>(smem + receive_base - base + (source_rank * OWNED_SLOTS + owned_slot) * 16));
			}

			// slot -> wgmma accumulator position: thread slot % 128 of the warpgroup, register group slot / 128, which
			// gives the weight row within the tile and the token within the CTA's TOKENS
			const i32 slot = rank * OWNED_SLOTS + owned_slot;
			const i32 owner_thread = slot % THREADS, register_group = slot / THREADS, slot_lane = owner_thread & 31, slot_warp = owner_thread >> 5;
			const i32 row_in_tile0 = slot_warp * 16 + (slot_lane >> 2), token_in_cta0 = register_group * 8 + (slot_lane & 3) * 2;
			const f32 values[4] = { sum.x, sum.y, sum.z, sum.w };
#pragma unroll
			for (i32 element = 0; element < 4; ++element)
			{
				const i32 row_in_tile = row_in_tile0 + (element / 2) * 8, token_in_cta = token_in_cta0 + (element & 1);
				const i32 token = token0 + token_in_cta, row = row0 + row_in_tile;
				if (token < tokens)
				{
					out[token * OUTPUT_ROWS + row] = values[element];
				}
			}
		}
	}

	struct Params
	{
		const void* weights; // [65536][64] BF16: per (row tile, k block) hi [64][64] then lo [64][64]
		const void* x;       // [m][8192] BF16
		f32* out;            // [m][256]
		i32 tokens;
		okc::TraceHandle<WARPS> trace;
	};

	// A launch error stays in cudaGetLastError() for the caller.
	inline void Launch(const Params& params, cudaStream_t stream)
	{
		const CUtensorMap weight_map = EncodeBf16Sw128(params.weights, static_cast<u64>(OUTPUT_ROWS) * K_BLOCKS * 2, 64, ROWS * 2);
		const CUtensorMap x_map = EncodeBf16Sw128(params.x, static_cast<u64>(params.tokens), 8192, TOKENS);
		const okc::LaunchSpec spec{ dim3(OUTPUT_ROWS / ROWS * SPLIT, (params.tokens + TOKENS - 1) / TOKENS), dim3(THREADS), SMEM_BYTES, stream, false,
			dim3(SPLIT) };
		okc::Launch<RouterClusterSplitKernel>(spec, weight_map, x_map, params.out, params.tokens, params.trace);
	}
}

#include <cuda.h>
'''
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + r'''// skinny_gemm_separate_rings.cuh
// Skinny GEMM for m = 32 on 12-bit weights with SEPARATE weight and x rings: out[32][N] BF16 = x[32][K] . W^T.
//
// Same math, weight format, escape scheme and epilogue as gemm/skinny_gemm_combined_ring.cuh (see
// gemm/packed12_mma_common.cuh); what differs:
//   * every shape constant is compile-time (tokens, rows, K, stage count), so the stage loops are fixed-trip, `#pragma
//     unroll 1` loops and the epilogue indexes with constants;
//   * the weights and the x tiles live in two rings (WEIGHT_STAGES and X_STAGES slots, each slot 1024-aligned) with one
//     producer warp each (warp CONSUMERS feeds the weights with plain bulk copies, warp CONSUMERS + 1 the x tiles
//     with the 3-D TMA), so an x tile never waits behind a weight copy and vice versa;
//   * the weight empty barrier counts only the consumers; the x empty barrier counts consumers + escape warps (the
//     escape warps read x only);
//   * thread 0 initializes every barrier and fences before the first copy, then issues weight stage 0, x stage 0 and
//     the escape table.
// Operating model:
//   grid:      N / R CTAs (R = ROW_WARPS * N_TILES * 8 rows each, the whole of K), no cluster, 1 CTA per SM
//   warps:     CONSUMERS = ROW_WARPS * K_WARPS MMA warps, W producer, x producer, ESCAPE_WARPS escape warps
//   stage:     UNITS = K_WARPS * UNITS_PER_WARP 64-k units; STAGES = K / (UNITS * 64) stages, stage-major weights
//   per stage: consumers wait W full then x full (busy poll), per unit: shared loads, ldmatrix x4 of the 4 k steps,
//              decode, MMAs; after the stage's units fence.proxy.async.shared::cta, then one lane arrives on both empty
//              barriers (the fence waits for the thread's outstanding ldmatrix / LDS reads of the slots, the MMAs
//              stay in flight)
//   producers: wait with a suspend hint, or by busy poll when SPIN_PRODUCERS (the qkv instance: its producers refill
//              a slot as soon as it is released)
//   epilogue:  wait for the escape warps, K-warp partials rounded to BF16 through the drained weight ring (named barrier 1
//              over the consumers, twice), 4 rows x 1 token per thread: partials + corrections -> 4 BF16, with the table's
//              optional output row map (escape-balanced row order)
// Invariants: TOKENS == 32 (two 16-token tiles; x box rows = TOKENS); K_WARPS * TOKENS * ROW_PITCH * 4 bytes of partials
// fit the weight ring; ESCAPE_WARPS <= X_STAGES; WEIGHT_STAGES, X_STAGES <= STAGES.

namespace okc::proj::skinny_gemm_separate_rings
{
	// An instance sets TOKENS, OUTPUT_ROWS, K, N_TILES, ROW_WARPS, K_WARPS, UNITS_PER_WARP, WEIGHT_STAGES, X_STAGES,
	// ACCUMULATORS, ESCAPE_WARPS and SPIN_PRODUCERS; the kernel takes it as Config<Instance>.
	template<class Instance>
	struct Config : Instance
	{
		using Instance::ESCAPE_WARPS;
		using Instance::K;
		using Instance::K_WARPS;
		using Instance::TOKENS;
		using Instance::OUTPUT_ROWS;
		using Instance::N_TILES;
		using Instance::ROW_WARPS;
		using Instance::UNITS_PER_WARP;
		using Instance::WEIGHT_STAGES;
		using Instance::X_STAGES;

		static constexpr i32 TOKEN_TILES = TOKENS / 16;
		static constexpr i32 CONSUMERS = ROW_WARPS * K_WARPS;
		static constexpr i32 CONSUMER_THREADS = CONSUMERS * 32;
		static constexpr i32 ROWS = ROW_WARPS * N_TILES * 8;
		static constexpr i32 UNITS = K_WARPS * UNITS_PER_WARP;
		static constexpr i32 WEIGHT_BYTES = CONSUMERS * UNITS_PER_WARP * N_TILES * packed12_mma::TILE_UNIT_BYTES;
		static constexpr i32 X_UNIT_BYTES = TOKENS * 128;
		static constexpr i32 X_BYTES = UNITS * X_UNIT_BYTES;
		static constexpr i32 STAGES = K / (UNITS * 64);
		static constexpr i32 ROW_PITCH = ROWS + ((40 - (ROWS % 32)) % 32);
		static constexpr i32 CORRECTION_PITCH = ROWS + 1;
		static constexpr i32 CORRECTION_FLOATS = (TOKENS * CORRECTION_PITCH + 3) & ~3;
		static constexpr i32 CTAS = OUTPUT_ROWS / ROWS;
		static constexpr i32 WEIGHT_PRODUCER_WARP = CONSUMERS;
		static constexpr i32 X_PRODUCER_WARP = CONSUMERS + 1;
		static constexpr i32 FIRST_ESCAPE_WARP = CONSUMERS + 2;
		static constexpr i32 WARPS = CONSUMERS + 2 + ESCAPE_WARPS;
		static constexpr i32 THREADS = WARPS * 32;
		static constexpr i32 TRACE_LANES = WARPS;
		// shared memory map (offsets from the 1024-aligned base)
		static constexpr i32 X_RING_OFFSET = WEIGHT_STAGES * WEIGHT_BYTES;
		static constexpr i32 BARS_OFFSET = X_RING_OFFSET + X_STAGES * X_BYTES;
		static constexpr i32 BAR_COUNT = 2 * WEIGHT_STAGES + 2 * X_STAGES + 2;
		static constexpr i32 CORRECTIONS_OFFSET = BARS_OFFSET + ((BAR_COUNT * 8 + 15) & ~15);
		static constexpr i32 TABLE_OFFSET = CORRECTIONS_OFFSET + ESCAPE_WARPS * CORRECTION_FLOATS * 4;
		static_assert(TOKENS == 32, "two 16-token MMA tiles");
		static_assert(OUTPUT_ROWS % ROWS == 0 && K % (UNITS * 64) == 0, "shape");
		static_assert(WEIGHT_BYTES % 1024 == 0 && X_BYTES % 1024 == 0, "1024-aligned slots (128B swizzle)");
		static_assert(K_WARPS * TOKENS * ROW_PITCH * 4 <= WEIGHT_STAGES * WEIGHT_BYTES, "partials must fit the weight ring");
		static_assert(ESCAPE_WARPS >= 1 && ESCAPE_WARPS <= X_STAGES, "escape warps");
		static_assert(WEIGHT_STAGES <= STAGES && X_STAGES <= STAGES, "ring deeper than the stage count");

		static constexpr u64 SharedBytes(i32 table_rows)
		{
			return 1024 + static_cast<u64>(TABLE_OFFSET) + static_cast<u64>(table_rows) * 8 + 16;
		}
	};

	template<class KernelConfig>
	__device__ __forceinline__ void ProducerWait(u32 bar, u32 parity)
	{
		if constexpr (KernelConfig::SPIN_PRODUCERS)
		{
			ptx::MbarWaitSpin(bar, parity);
		}
		else
		{
			ptx::MbarWaitSuspend(bar, parity, packed12_mma::SLEEP_HINT_NS);
		}
	}

	template<class KernelConfig>
	__global__ __launch_bounds__(KernelConfig::THREADS, 1) void SkinnyGemmSeparateRingsKernel(const __grid_constant__ CUtensorMap x_map,
		const u8* __restrict__ weights, __nv_bfloat16* __restrict__ out, const int2* __restrict__ escape_table, i32 table_rows,
		u32 exponent_base_bytes, okc::TraceHandle<KernelConfig::TRACE_LANES> trace)
	{
		constexpr i32 TOKENS = KernelConfig::TOKENS, OUTPUT_ROWS = KernelConfig::OUTPUT_ROWS, TOKEN_TILES = KernelConfig::TOKEN_TILES, N_TILES = KernelConfig::N_TILES, ACCUMULATORS = KernelConfig::ACCUMULATORS;
		constexpr i32 WEIGHT_STAGES = KernelConfig::WEIGHT_STAGES, X_STAGES = KernelConfig::X_STAGES, STAGES = KernelConfig::STAGES, UNITS = KernelConfig::UNITS;
		constexpr i32 UNITS_PER_WARP = KernelConfig::UNITS_PER_WARP, CONSUMERS = KernelConfig::CONSUMERS, ROWS = KernelConfig::ROWS;
		constexpr i32 ROW_PITCH = KernelConfig::ROW_PITCH, CORRECTION_PITCH = KernelConfig::CORRECTION_PITCH, CORRECTION_FLOATS = KernelConfig::CORRECTION_FLOATS, ESCAPE_WARPS = KernelConfig::ESCAPE_WARPS;
		constexpr i32 WEIGHT_BYTES = KernelConfig::WEIGHT_BYTES, X_BYTES = KernelConfig::X_BYTES, X_UNIT_BYTES = KernelConfig::X_UNIT_BYTES;
		constexpr i32 TILE_BYTES = packed12_mma::TILE_UNIT_BYTES;
		constexpr u64 WEIGHT_STRIDE = static_cast<u64>(KernelConfig::CTAS) * WEIGHT_BYTES; // stage-major: [stage][row block][...]

		extern __shared__ __align__(1024) u8 smem_raw[];
		const u32 smem_raw_address = ptx::SharedAddress(smem_raw);
		const u32 base = (smem_raw_address + 1023u) & ~1023u;
		u8* base_generic = smem_raw + (base - smem_raw_address);
		const u32 weight_ring = base, x_ring = base + KernelConfig::X_RING_OFFSET;
		const u32 bar0 = base + KernelConfig::BARS_OFFSET;
		// barrier i of each group: W full, W empty, x full, x empty, then the table and escapes-done barriers
		const u32 weight_full_bar0 = bar0, weight_empty_bar0 = bar0 + 8u * WEIGHT_STAGES;
		const u32 x_full_bar0 = bar0 + 8u * (2 * WEIGHT_STAGES), x_empty_bar0 = bar0 + 8u * (2 * WEIGHT_STAGES + X_STAGES);
		const u32 table_bar = bar0 + 8u * (2 * WEIGHT_STAGES + 2 * X_STAGES), escape_done_bar = table_bar + 8;
		f32* corrections = reinterpret_cast<f32*>(base_generic + KernelConfig::CORRECTIONS_OFFSET);
		int2* table = reinterpret_cast<int2*>(base_generic + KernelConfig::TABLE_OFFSET);
		f32* partials = reinterpret_cast<f32*>(base_generic); // reuses the drained weight ring

		const i32 thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
		const i32 cta = static_cast<i32>(blockIdx.x);
		const u8* weight_source = weights + static_cast<u64>(cta) * WEIGHT_BYTES;

		if (thread == 0)
		{
			ptx::PrefetchTensorMapFenced(&x_map);
			for (i32 i = 0; i < WEIGHT_STAGES; ++i)
			{
				ptx::MbarInit(weight_full_bar0 + 8u * static_cast<u32>(i), 1);
				ptx::MbarInit(weight_empty_bar0 + 8u * static_cast<u32>(i), CONSUMERS);
			}

			for (i32 i = 0; i < X_STAGES; ++i)
			{
				ptx::MbarInit(x_full_bar0 + 8u * static_cast<u32>(i), 1);
				ptx::MbarInit(x_empty_bar0 + 8u * static_cast<u32>(i), CONSUMERS + ESCAPE_WARPS);
			}
			ptx::MbarInit(table_bar, 1);
			ptx::MbarInit(escape_done_bar, 32 * ESCAPE_WARPS);
			ptx::FenceMbarrierInit();
			// stage 0 (weights, then x) and the escape table go out before anything else
			ptx::MbarArriveExpectTx(weight_full_bar0, WEIGHT_BYTES);
			ptx::BulkLoad(weight_ring, weight_source, WEIGHT_BYTES, weight_full_bar0);
			ptx::MbarArriveExpectTx(x_full_bar0, X_BYTES);
			ptx::TmaLoad3d(x_ring, &x_map, x_full_bar0, 0, 0, 0);
			ptx::MbarArriveExpectTx(table_bar, table_rows * 8);
			ptx::BulkLoad(ptx::SharedAddress(table), escape_table + static_cast<u64>(cta) * table_rows, table_rows * 8, table_bar);
		}
		__syncthreads();

		if (warp == KernelConfig::WEIGHT_PRODUCER_WARP)
		{
			if (lane == 0)
			{
#pragma unroll 1
				for (i32 stage = 1; stage < STAGES; ++stage)
				{
					const i32 slot = stage % WEIGHT_STAGES;
					if (stage >= WEIGHT_STAGES)
					{
						ProducerWait<KernelConfig>(weight_empty_bar0 + 8u * static_cast<u32>(slot), ((stage / WEIGHT_STAGES) - 1) & 1);
					}

					ptx::MbarArriveExpectTx(weight_full_bar0 + 8u * static_cast<u32>(slot), WEIGHT_BYTES);
					ptx::BulkLoad(weight_ring + slot * WEIGHT_BYTES, weight_source + static_cast<u64>(stage) * WEIGHT_STRIDE, WEIGHT_BYTES,
						weight_full_bar0 + 8u * static_cast<u32>(slot));
				}
			}
			__syncwarp();
			return;
		}

		if (warp == KernelConfig::X_PRODUCER_WARP)
		{
			if (lane == 0)
			{
#pragma unroll 1
				for (i32 stage = 1; stage < STAGES; ++stage)
				{
					const i32 slot = stage % X_STAGES;
					if (stage >= X_STAGES)
					{
						ProducerWait<KernelConfig>(x_empty_bar0 + 8u * static_cast<u32>(slot), ((stage / X_STAGES) - 1) & 1);
					}

					ptx::MbarArriveExpectTx(x_full_bar0 + 8u * static_cast<u32>(slot), X_BYTES);
					ptx::TmaLoad3d(x_ring + slot * X_BYTES, &x_map, x_full_bar0 + 8u * static_cast<u32>(slot), 0, 0, stage * UNITS);
				}
			}
			__syncwarp();
			return;
		}

		if (warp >= KernelConfig::FIRST_ESCAPE_WARP && warp < KernelConfig::FIRST_ESCAPE_WARP + ESCAPE_WARPS)
		{
			// escape warps take turns on the stages; each observes and hands back every x stage (x empty counts the
			// escape warps); lane t owns token t, corr[t][row] in its own copy: no atomics
			const i32 escape_warp = warp - KernelConfig::FIRST_ESCAPE_WARP;
			f32* my_corrections = corrections + escape_warp * CORRECTION_FLOATS;
			for (i32 i = lane; i < TOKENS * CORRECTION_PITCH; i += 32)
			{
				my_corrections[i] = 0.f;
			}

			ptx::MbarWaitSuspend(table_bar, 0, packed12_mma::SLEEP_HINT_NS);
			const i32 count = table[0].x;
			constexpr i32 STAGE_K = UNITS * 64;
			const u32 exponent_base = exponent_base_bytes & 0xFFu;
			i32 entry = 1;
#pragma unroll 1
			for (i32 stage = 0; stage < STAGES; ++stage)
			{
				const i32 k_begin = stage * STAGE_K, k_end = k_begin + STAGE_K;
				const i32 slot = stage % X_STAGES;
				ptx::MbarWaitSuspend(x_full_bar0 + 8u * static_cast<u32>(slot), (stage / X_STAGES) & 1, packed12_mma::SLEEP_HINT_NS);
				if ((stage % ESCAPE_WARPS) != escape_warp)
				{
					while (entry <= count && (table[entry].x & 0xFFFF) < k_end)
					{
						++entry;
					}

					__syncwarp();
					if (lane == 0)
					{
						ptx::MbarArrive(x_empty_bar0 + 8u * static_cast<u32>(slot));
					}

					continue;
				}

				packed12_mma::AddStageEscapes<CORRECTION_PITCH>(table, count, entry, k_begin, k_end, lane, TOKENS, exponent_base, my_corrections,
					base_generic + KernelConfig::X_RING_OFFSET + slot * X_BYTES,
					[&](i32 k_local)
					{
						const i32 unit = k_local >> 6, column = k_local & 63;
						return unit * X_UNIT_BYTES + lane * 128 + (((column >> 3) ^ (lane & 7)) << 4) + (column & 7) * 2;
					});

				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(x_empty_bar0 + 8u * static_cast<u32>(slot));
				}
			}

			ptx::MbarArrive(escape_done_bar);
			__syncwarp();
			return;
		}

		// consumers
		const i32 row_warp = warp / KernelConfig::K_WARPS, k_warp = warp % KernelConfig::K_WARPS;
		const i32 lane_token = lane >> 2, row_pair = lane & 3;
		const i32 octet = lane >> 3;
		const i32 k_half = octet >> 1;
		i32 token_row[TOKEN_TILES];
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
			token_row[token_tile] = token_tile * 16 + (lane & 7) + 8 * (octet & 1);
		}

		f32 acc[ACCUMULATORS][TOKEN_TILES][N_TILES][4];
#pragma unroll
		for (i32 accumulator_set = 0; accumulator_set < ACCUMULATORS; ++accumulator_set)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
				{
					acc[accumulator_set][token_tile][n_tile][0] = acc[accumulator_set][token_tile][n_tile][1] = acc[accumulator_set][token_tile][n_tile][2] = acc[accumulator_set][token_tile][n_tile][3] = 0.f;
				}
			}
		}

#pragma unroll 1
		for (i32 stage = 0; stage < STAGES; ++stage)
		{
			const i32 weight_slot = stage % WEIGHT_STAGES, x_slot = stage % X_STAGES;
			const u32 weight_stage = weight_ring + weight_slot * WEIGHT_BYTES + (warp * UNITS_PER_WARP) * N_TILES * TILE_BYTES;
			const u32 x_stage = x_ring + x_slot * X_BYTES;
			ptx::MbarWaitSpin(weight_full_bar0 + 8u * static_cast<u32>(weight_slot), (stage / WEIGHT_STAGES) & 1);
			ptx::MbarWaitSpin(x_full_bar0 + 8u * static_cast<u32>(x_slot), (stage / X_STAGES) & 1);
#pragma unroll
			for (i32 warp_unit = 0; warp_unit < UNITS_PER_WARP; ++warp_unit)
			{
				const i32 unit = k_warp * UNITS_PER_WARP + warp_unit;
				const u32 x_tile = x_stage + unit * X_UNIT_BYTES;
				uint4 low[N_TILES];
				uint2 codes[N_TILES];
				u32 weight_fragments[N_TILES][8];
				u32 x_fragments[4][TOKEN_TILES][4];
				packed12_mma::LoadUnitWeights<N_TILES>(low, codes, weight_stage + warp_unit * N_TILES * TILE_BYTES, lane);
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						ptx::LdMatrixX4(x_fragments[j][token_tile], x_tile + token_row[token_tile] * 128 + (((2 * j + k_half) ^ (token_row[token_tile] & 7)) << 4));
					}
				}

				packed12_mma::DecodeUnit<N_TILES>(weight_fragments, low, codes, exponent_base_bytes);
				packed12_mma::MultiplyUnit<ACCUMULATORS, TOKEN_TILES, N_TILES>(acc, x_fragments, weight_fragments, warp_unit);
			}

			// the slots' shared loads must complete before the async-proxy refills the release allows
			ptx::FenceProxyAsync();
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(weight_empty_bar0 + 8u * static_cast<u32>(weight_slot));
				ptx::MbarArrive(x_empty_bar0 + 8u * static_cast<u32>(x_slot));
			}
		}

		ptx::MbarWaitSpin(escape_done_bar, 0); // escape warps done reading x and writing corrections
		ptx::NamedBarrierSync(1, KernelConfig::CONSUMER_THREADS);
		packed12_mma::StorePartials<TOKEN_TILES, N_TILES, ACCUMULATORS, TOKENS, ROW_PITCH, true>(partials, acc, row_warp, k_warp, lane_token, row_pair);
		ptx::NamedBarrierSync(1, KernelConfig::CONSUMER_THREADS);

		constexpr i32 ROW_QUADS = ROWS / 4;
		const bool permuted = table[0].y != 0;
		const i32* row_map = reinterpret_cast<const i32*>(table + table[0].y);
#pragma unroll 1
		for (i32 index = thread; index < ROW_QUADS * TOKENS; index += KernelConfig::CONSUMER_THREADS)
		{
			const i32 token = index / ROW_QUADS, row = (index - token * ROW_QUADS) * 4;
			const float4 row_sums = packed12_mma::SumRows4<ESCAPE_WARPS, KernelConfig::K_WARPS, CORRECTION_FLOATS, CORRECTION_PITCH, TOKENS, ROW_PITCH, true>(corrections, partials, token, row);

			__nv_bfloat16* destination = out + static_cast<u64>(token) * OUTPUT_ROWS + (permuted ? row_map[row] : cta * ROWS + row);
			packed12_mma::StoreBf16x4(destination, row_sums);
		}
	}

	// Whether a launch with this escape table fits the opt-in shared memory (prepare() keeps the general path otherwise).
	template<class KernelConfig>
	bool Fits(i32 table_rows)
	{
		i32 device = 0, optin_bytes = 0;
		cudaFuncAttributes attributes{};
		OKC_CUDA_CHECK(cudaGetDevice(&device));
		OKC_CUDA_CHECK(cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
		OKC_CUDA_CHECK(cudaFuncGetAttributes(&attributes, SkinnyGemmSeparateRingsKernel<KernelConfig>));
		return KernelConfig::SharedBytes(table_rows) + attributes.sharedSizeBytes <= static_cast<u64>(optin_bytes);
	}

	// A launch error is the return value.
	template<class KernelConfig>
	cudaError_t Launch(const u8* weights, const __nv_bfloat16* x, __nv_bfloat16* out, const int2* escape_table, i32 table_rows,
		u32 exponent_base_bytes, okc::TraceHandle<KernelConfig::TRACE_LANES> trace, cudaStream_t stream)
	{
		const CUtensorMap x_map = EncodeBf16Sw128Units(x, KernelConfig::TOKENS, KernelConfig::K, KernelConfig::TOKENS, KernelConfig::UNITS);
		return okc::Launch<SkinnyGemmSeparateRingsKernel<KernelConfig>>(okc::LaunchSpec{ dim3(KernelConfig::CTAS), dim3(KernelConfig::THREADS), KernelConfig::SharedBytes(table_rows), stream },
			x_map, weights, out, escape_table, table_rows, exponent_base_bytes, trace);
	}

	// The instances. Rings, ESCAPE_WARPS and SPIN_PRODUCERS were each chosen by timing at that layer's m = 32.
	struct UnpoolerM32Instance
	{
		static constexpr i32 TOKENS = 32;
		static constexpr i32 OUTPUT_ROWS = 8192;
		static constexpr i32 K = 4096;
		static constexpr i32 N_TILES = 2;
		static constexpr i32 ROW_WARPS = 4;
		static constexpr i32 K_WARPS = 2;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 WEIGHT_STAGES = 4;
		static constexpr i32 X_STAGES = 4;
		static constexpr i32 ACCUMULATORS = 1;
		static constexpr i32 ESCAPE_WARPS = 3;
		static constexpr bool SPIN_PRODUCERS = false;
	};

	struct QkvM32Instance
	{
		static constexpr i32 TOKENS = 32;
		static constexpr i32 OUTPUT_ROWS = 2304;
		static constexpr i32 K = 8192;
		static constexpr i32 N_TILES = 3;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 WEIGHT_STAGES = 4;
		static constexpr i32 X_STAGES = 4;
		static constexpr i32 ACCUMULATORS = 1;
		static constexpr i32 ESCAPE_WARPS = 4;
		static constexpr bool SPIN_PRODUCERS = true;
	};

	using UnpoolerTokens32 = Config<UnpoolerM32Instance>;
	using QkvTokens32 = Config<QkvM32Instance>;

	// The packing geometry of an instance, the one source for prepare(): rows per CTA, n8 tiles per warp, row warps, K
	// warps, units per warp (_skinny_gemm_stream's rows_per_cta .. units_per_warp).
	template<class KernelConfig>
	std::vector<int64_t> PackingGeometry()
	{
		return { KernelConfig::ROWS, KernelConfig::N_TILES, KernelConfig::ROW_WARPS, KernelConfig::K_WARPS, KernelConfig::UNITS_PER_WARP };
	}
}

// o_projection_wgmma.cuh
// o projection for m = 128 / 256: out[m, 8192] = x[m, 1024] @ W^T on one wgmma warpgroup per CTA, K = 1024 streamed
// through a shared-memory TMA ring. Instances: <TOKENS 128, STAGE_K 128, STAGES 4> and <256, 64, 5, EARLY_INIT_SYNC>.
//
// Operating model:
//   shape:    W [8192 rows, 1024] BF16, x [m, 1024] BF16, out [m, 8192] BF16; N is the weight side (64 rows per CTA,
//             the wgmma M), the tokens are the wgmma N (TOKENS), so a CTA owns 64 output columns x TOKENS tokens and
//             all of K: no split-K, no reduction
//   grid:     (8192 / 64, ceil(m / TOKENS)) = (128, 1) for both instances, one CTA per SM-slot (~196-205 KB of smem),
//             one consumer warpgroup + one producer warpgroup
//   ring:     STAGES slots of [64 weight rows x STAGE_K] + [TOKENS tokens x STAGE_K], each split in 64-wide K slices of R x 128 B
//             with the 128-byte swizzle; weight tiles are pre-swizzled in prepare() and fetched with one plain bulk
//             copy per stage (evict-first), x tiles with a 3-D TMA box {64, tokens, STAGE_K / 64} (evict-last). One full
//             mbarrier per slot (count 1), one empty mbarrier per slot (count 1: thread 0 of the consumer warpgroup)
//   roles:    thread 128 (producer warpgroup, lane 0 of its first warp) initialises the barriers, issues the first
//             STAGES stages, then refills slot i % STAGES after the empty phase of item i - STAGES completes; the other
//             producer-warpgroup threads only join the final store. Consumer warpgroup: wait full -> STAGE_K / 16 wgmma
//             m64nTOKENSk16 (A = weights, B = x) -> commit -> wait_group<1> (the group of item i retires while item
//             i + 1 is issued) -> release item i - 1's slot
//   epilogue: wait_group<0>, named barrier 1 over the consumers, stmatrix.trans of the BF16-rounded accumulators into
//             a token-major [tokens][72] staging tile at the start of the (now idle) ring, CTA barrier, then every
//             thread of the CTA stores 16 B rows (64 columns = 8 x 16 B per token) to out
//   barriers: EARLY_INIT_SYNC puts the CTA barrier between barrier init and the producer's prologue copies (consumers
//             can start waiting while the copies are issued); otherwise one barrier after both
// Invariants: the staging tile overlaps ring slot 0, so it is written only after every
// consumer passed wait_group<0> (named barrier 1) and read only after the CTA barrier; the producer never runs more
// than STAGES items ahead (empty barriers); K = 1024 and N = 8192 are baked into ITEMS and the output stride.

namespace okc::proj::o_projection
{
	constexpr i32 OUTPUT_ROWS = 8192;
	constexpr i32 K = 1024;
	constexpr i32 TRACE_LANES = 8;

	struct Params
	{
		const u8* weights; // pre-swizzled [N / 64][ITEMS][64 rows x STAGE_K] tiles
		__nv_bfloat16* out;
		i32 tokens;
		okc::TraceHandle<TRACE_LANES> trace;
	};

	template<i32 TOKENS_, i32 STAGE_K_, i32 STAGES_>
	struct Config
	{
		static constexpr i32 TOKENS = TOKENS_;
		static constexpr i32 STAGE_K = STAGE_K_;
		static constexpr i32 STAGES = STAGES_;
		static constexpr i32 CONSUMER_THREADS = 128;
		static constexpr i32 THREADS = CONSUMER_THREADS + 128; // + the producer warpgroup
		static constexpr i32 PRODUCER_THREAD = CONSUMER_THREADS;
		static constexpr i32 WEIGHT_BYTES = 64 * STAGE_K * 2;           // weight part of a stage
		static constexpr i32 STAGE_BYTES = (64 + TOKENS) * STAGE_K * 2; // weight + x of one stage
		static constexpr i32 ITEMS = K / STAGE_K;
		static constexpr i32 ACCUMULATORS = TOKENS / 2;
		static constexpr i32 STAGING_STRIDE = 72; // BF16 per staged token row: 64 columns + 8 pad (bank spread)
		static constexpr i32 MAIN_BYTES = STAGES * (STAGE_BYTES + 16);
		static constexpr i32 EPILOGUE_BYTES = TOKENS * STAGING_STRIDE * 2;
		static constexpr i32 SMEM_BYTES = MAIN_BYTES > EPILOGUE_BYTES ? MAIN_BYTES : EPILOGUE_BYTES;
		static constexpr i32 WARPS = THREADS / 32;
		static_assert(WARPS <= TRACE_LANES, "one trace lane per warp");
	};

	template<class KernelConfig>
	__device__ __forceinline__ void IssueStage(i32 item, u32 base, u32 full_bar0, const u8* weights, const CUtensorMap* x_map,
		i32 column_tile, i32 token_tile, u64 weight_policy, u64 x_policy)
	{
		const i32 slot = item % KernelConfig::STAGES;
		ptx::MbarArriveExpectTx(full_bar0 + slot * 8, KernelConfig::STAGE_BYTES);
		const u8* source = weights + (static_cast<i64>(column_tile) * KernelConfig::ITEMS + item) * KernelConfig::WEIGHT_BYTES;
		ptx::BulkLoadHint(base + slot * KernelConfig::STAGE_BYTES, source, KernelConfig::WEIGHT_BYTES, full_bar0 + slot * 8, weight_policy);
		ptx::TmaLoad3dHint(base + slot * KernelConfig::STAGE_BYTES + KernelConfig::WEIGHT_BYTES, x_map, full_bar0 + slot * 8, 0, token_tile * KernelConfig::TOKENS,
			item * (KernelConfig::STAGE_K / 64), x_policy);
	}

	template<i32 TOKENS, i32 STAGE_K, i32 STAGES, bool EARLY_INIT_SYNC>
	__global__ __launch_bounds__(Config<TOKENS, STAGE_K, STAGES>::THREADS) void OProjectionWgmmaKernel(
		const __grid_constant__ CUtensorMap x_map, const Params params)
	{
		using KernelConfig = Config<TOKENS, STAGE_K, STAGES>;
		extern __shared__ __align__(1024) u8 smem[];
		const u32 base = ptx::SharedAddress(smem);
		const u32 full_bar0 = base + STAGES * KernelConfig::STAGE_BYTES;
		const u32 empty_bar0 = full_bar0 + STAGES * 8;
		const i32 thread = threadIdx.x;
		const i32 column_tile = blockIdx.x, token_tile = blockIdx.y;
		const u64 weight_policy = ptx::EvictFirstPolicy(), x_policy = ptx::EvictLastPolicy();

		if (thread == KernelConfig::PRODUCER_THREAD)
		{
#pragma unroll
			for (i32 slot = 0; slot < STAGES; ++slot)
			{
				ptx::MbarInit(full_bar0 + slot * 8, 1);
				ptx::MbarInit(empty_bar0 + slot * 8, 1);
			}
			ptx::FenceMbarrierInit();
		}

		if constexpr (EARLY_INIT_SYNC)
		{
			__syncthreads();
		}

		if (thread == KernelConfig::PRODUCER_THREAD)
		{
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				IssueStage<KernelConfig>(i, base, full_bar0, params.weights, &x_map, column_tile, token_tile, weight_policy, x_policy);
			}
		}

		if constexpr (!EARLY_INIT_SYNC)
		{
			__syncthreads();
		}

		if (thread >= KernelConfig::CONSUMER_THREADS)
		{
			if (thread == KernelConfig::PRODUCER_THREAD)
			{
#pragma unroll 1
				for (i32 i = STAGES; i < KernelConfig::ITEMS; ++i)
				{
					ptx::MbarWait(empty_bar0 + (i % STAGES) * 8, ((i / STAGES) - 1) & 1);
					IssueStage<KernelConfig>(i, base, full_bar0, params.weights, &x_map, column_tile, token_tile, weight_policy, x_policy);
				}
			}
		}
		else
		{
			f32 acc[KernelConfig::ACCUMULATORS];
#pragma unroll
			for (i32 j = 0; j < KernelConfig::ACCUMULATORS; ++j)
			{
				acc[j] = ptx::OpaqueZeroF32();
			}

#pragma unroll 1
			for (i32 i = 0; i < KernelConfig::ITEMS; ++i)
			{
				const i32 slot = i % STAGES;
				ptx::MbarWait(full_bar0 + slot * 8, (i / STAGES) & 1);
				ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
				ptx::WgmmaFence();
#pragma unroll
				for (i32 k_step = 0; k_step < STAGE_K / 16; ++k_step)
				{
					// k_step / 4 picks the 64-wide K slice, k_step % 4 the 16-wide step inside its 128-byte swizzled rows
					const u64 weight_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(
						base + slot * KernelConfig::STAGE_BYTES + (k_step / 4) * 8192 + (k_step % 4) * 32, 0, 1024);
					const u64 x_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(
						base + slot * KernelConfig::STAGE_BYTES + KernelConfig::WEIGHT_BYTES + (k_step / 4) * TOKENS * 128 + (k_step % 4) * 32, 0, 1024);
					ptx::WgmmaBf16Ss<TOKENS>(acc, weight_descriptor, x_descriptor);
				}
				ptx::WgmmaCommit();
				ptx::WgmmaWait<1>();
				ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);

				// the group of item i is still in flight: item i - 1 is the newest retired one
				const i32 done = i - 1;
				if (done >= 0 && done + STAGES < KernelConfig::ITEMS && thread == 0)
				{
					ptx::MbarArrive(empty_bar0 + (done % STAGES) * 8);
				}
			}

			ptx::WgmmaWait<0>();
			ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
			ptx::NamedBarrierSync<1, KernelConfig::CONSUMER_THREADS>();

			// accumulator fragment (row = weight row, column = token) -> staging[token][row]: the transposing
			// stmatrix turns two row-major 8x8 BF16 blocks into token-major rows
#pragma unroll
			for (i32 j = 0; j < TOKENS / 8; ++j)
			{
				const __nv_bfloat162 low = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]);
				const __nv_bfloat162 high = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
				const i32 row_base = (thread / 32) * 16 + ((thread % 16) / 8) * 8;
				const i32 token = 8 * j + (thread % 8);
				ptx::StMatrixX2Trans(base + 2 * (token * KernelConfig::STAGING_STRIDE + row_base), *reinterpret_cast<const u32*>(&low),
					*reinterpret_cast<const u32*>(&high));
			}
		}

		__syncthreads();

		for (i32 store_index = thread; store_index < TOKENS * 8; store_index += KernelConfig::THREADS)
		{
			const i32 token = store_index / 8, row = (store_index % 8) * 8;
			if (token_tile * TOKENS + token < params.tokens)
			{
				*reinterpret_cast<uint4*>(params.out + static_cast<i64>(token_tile * TOKENS + token) * OUTPUT_ROWS + column_tile * 64 + row) =
					*reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(smem) + token * KernelConfig::STAGING_STRIDE + row);
			}
		}
	}

	// x [tokens][1024] BF16 as {64 (k in a slice), tokens, 16 slices}, box {64, TOKENS, STAGE_K / 64}, 128-byte swizzle.
	// A launch error stays in cudaGetLastError() for the caller.
	template<i32 TOKENS, i32 STAGE_K, i32 STAGES, bool EARLY_INIT_SYNC>
	void Launch(const __nv_bfloat16* x, const Params& params, cudaStream_t stream)
	{
		using KernelConfig = Config<TOKENS, STAGE_K, STAGES>;
		const CUtensorMap x_map = EncodeBf16Sw128Units(x, static_cast<u64>(params.tokens), 1024, TOKENS, STAGE_K / 64);
		const dim3 grid{ static_cast<u32>(OUTPUT_ROWS / 64), static_cast<u32>((params.tokens + TOKENS - 1) / TOKENS) };
		okc::Launch<OProjectionWgmmaKernel<TOKENS, STAGE_K, STAGES, EARLY_INIT_SYNC>>(
			okc::LaunchSpec{ grid, dim3(KernelConfig::THREADS), KernelConfig::SMEM_BYTES, stream }, x_map, params);
	}
}

// ring_gemms_binding.cu
// Extension "ring_gemms": the one-kernel TMA-ring GEMMs: o projection (o m 113..128, 240..256),
// split-K qkv GEMM (qkv m 112..128), cluster-split router (router m 2..32) and separate-ring
// skinny GEMM (qkv / unpooler m 32). Their headers have the operating models. Entry
// points take raw pointers (int64) and the CUDA stream and return a cudaError_t code,
// or -1 for an unsupported shape or instance.

// o: m < the tile's tokens runs the same tile (x zero fill, stores clipped to m)
int64_t o_projection_run(int64_t x, int64_t weights, int64_t out, int64_t tokens, int64_t stream)
{
	namespace o_projection = okc::proj::o_projection;
	const o_projection::Params params{ reinterpret_cast<const u8*>(weights), reinterpret_cast<__nv_bfloat16*>(out), static_cast<i32>(tokens), {} };
	const __nv_bfloat16* x_data = reinterpret_cast<const __nv_bfloat16*>(x);
	const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
	if (tokens <= 128)
	{
		// 128 tokens per tile, 128-k stages, a 4-slot ring
		o_projection::Launch<128, 128, 4, false>(x_data, params, cuda_stream);
	}
	else if (tokens <= 256)
	{
		// 256 tokens per tile, 64-k stages, a 5-slot ring, the early barrier-init sync
		o_projection::Launch<256, 64, 5, true>(x_data, params, cuda_stream);
	}
	else
	{
		return -1;
	}

	return static_cast<int64_t>(cudaGetLastError());
}

// qkv_gate m 128, partial sums pushed as BF16
int64_t qkv_gate_split_k_run(int64_t weights, int64_t x, int64_t out, int64_t tokens, int64_t stream)
{
	return okc::qkv_gate_split_k::RunTokens128<true>(weights, x, out, tokens, stream);
}

// router m 2..32: 32 tokens per CTA, K split over a cluster of 16, a 4-slot ring
int64_t router_cluster_split_run(int64_t weights, int64_t x, int64_t out, int64_t tokens, int64_t stream)
{
	const okc::proj::router_cluster_split::Params params{ reinterpret_cast<const void*>(weights), reinterpret_cast<const void*>(x),
		reinterpret_cast<f32*>(out), static_cast<i32>(tokens), {} };
	okc::proj::router_cluster_split::Launch(params, reinterpret_cast<cudaStream_t>(stream));
	return static_cast<int64_t>(cudaGetLastError());
}

// index: 0 unpooler, 1 qkv_gate
int64_t skinny_gemm_separate_rings_run(
	int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t exponent_base_bytes, int64_t stream)
{
	namespace skinny_gemm_separate_rings = okc::proj::skinny_gemm_separate_rings;
	const u8* weight_data = reinterpret_cast<const u8*>(weights);
	const __nv_bfloat16* x_data = reinterpret_cast<const __nv_bfloat16*>(x);
	__nv_bfloat16* out_data = reinterpret_cast<__nv_bfloat16*>(out);
	const int2* table_data = reinterpret_cast<const int2*>(table);
	const cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);

	if (index == 0)
	{
		return static_cast<int64_t>(
			skinny_gemm_separate_rings::Launch<skinny_gemm_separate_rings::UnpoolerTokens32>(weight_data, x_data, out_data, table_data, static_cast<i32>(table_rows), static_cast<u32>(exponent_base_bytes), {}, cuda_stream));
	}

	if (index == 1)
	{
		return static_cast<int64_t>(
			skinny_gemm_separate_rings::Launch<skinny_gemm_separate_rings::QkvTokens32>(weight_data, x_data, out_data, table_data, static_cast<i32>(table_rows), static_cast<u32>(exponent_base_bytes), {}, cuda_stream));
	}

	return -1;
}

// Whether instance `index` fits an escape table of table_rows entries per CTA.
int64_t skinny_gemm_separate_rings_fits(int64_t index, int64_t table_rows)
{
	namespace skinny_gemm_separate_rings = okc::proj::skinny_gemm_separate_rings;
	const i32 table_rows_i32 = static_cast<i32>(table_rows);
	return index == 0 ? skinny_gemm_separate_rings::Fits<skinny_gemm_separate_rings::UnpoolerTokens32>(table_rows_i32) : index == 1 && skinny_gemm_separate_rings::Fits<skinny_gemm_separate_rings::QkvTokens32>(table_rows_i32);
}

// The packing geometry of instance `index`.
std::vector<int64_t> skinny_gemm_separate_rings_geometry(int64_t index)
{
	namespace skinny_gemm_separate_rings = okc::proj::skinny_gemm_separate_rings;
	return index == 0 ? skinny_gemm_separate_rings::PackingGeometry<skinny_gemm_separate_rings::UnpoolerTokens32>() : skinny_gemm_separate_rings::PackingGeometry<skinny_gemm_separate_rings::QkvTokens32>();
}

'''
)

_RING_GEMMS_DECLARATIONS = r'''// ring_gemms_declarations.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdint.h>

#include <vector>

int64_t o_projection_run(int64_t x, int64_t w, int64_t out, int64_t m, int64_t stream);
int64_t qkv_gate_split_k_run(int64_t w, int64_t x, int64_t out, int64_t m, int64_t stream);
int64_t router_cluster_split_run(int64_t w, int64_t x, int64_t out, int64_t m, int64_t stream);
int64_t skinny_gemm_separate_rings_fits(int64_t index, int64_t table_rows);
int64_t skinny_gemm_separate_rings_run(
	int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t base4, int64_t stream);
std::vector<int64_t> skinny_gemm_separate_rings_geometry(int64_t index);

'''

_NEARBY_TOKENS_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>
'''
    + _CORE_TYPES_H
    + r'''#include <cuda.h>
#include <type_traits>
'''
    + _CORE_CONVERT_CUH
    + _CORE_COPY_CUH
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + r'''#include <cudaTypedefs.h>
'''
    + _CORE_TENSOR_MAP_H
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''#include <cuda.h>
'''
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + _CORE_TRACE_HANDLE_CUH
    + _GEMM_PACKED12_WGMMA_GEMM_CUH
    + _GEMM_SKINNY_GEMM_COMBINED_RING_CUH
    + _SKINNY_GEMM_INSTANCES_CUH
    + r'''// nearby_tokens_binding.cu
// Extension "nearby_tokens": the kernels that only the m between the problem's listed
// ones run (qkv m 2..7 and 19..31, unpooler m 2..7 and 17..31 on skinny GEMM, pooler /
// unpooler m 48..64 on packed12 wgmma GEMM). Built as a module of their own so that these kernels do not
// change the generated code of the listed m's kernels. Entry points take raw pointers (int64) and the CUDA
// stream and return a cudaError_t (or -1 for an unknown instance); the Python side checks
// the code.

namespace
{
	namespace instances = okc::proj::skinny_gemm_instances;
	namespace packed12_wgmma = okc::packed12_wgmma;

	struct UnpoolerTokens64Instance : packed12_wgmma::UnpoolerTokens128Instance
	{
		static constexpr i32 TOKENS = 64;
	};

	struct PoolerTokens64Instance : packed12_wgmma::PoolerTokens128Instance
	{
		static constexpr i32 TOKENS = 64;
	};

	using UnpoolerTokens64 = packed12_wgmma::Config<UnpoolerTokens64Instance>;
	using PoolerTokens64 = packed12_wgmma::Config<PoolerTokens64Instance>;

	// index = the Python _SKINNY_GEMM_NEARBY_INSTANCES table's
	constexpr instances::InstanceEntry INSTANCES[] = {
		instances::MakeEntry<instances::QkvNearM8>(),
		instances::MakeEntry<instances::QkvNearM32>(),
		instances::MakeEntry<instances::UnpoolerNearM32>(),
		instances::MakeEntry<instances::UnpoolerSliceNearM8>(),
	};
}

// out [m][n] = x [m][k] . W^T for one instance
int64_t skinny_gemm_nearby_run(int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t exponent_base_bytes,
	int64_t tokens, int64_t output_rows, int64_t k, int64_t stream)
{
	return instances::RunEntry(INSTANCES[index], weights, x, out, table, table_rows, exponent_base_bytes, tokens, output_rows, k, stream);
}

// Whether instance `index` fits an escape table of table_rows entries per CTA.
bool skinny_gemm_nearby_fits(int64_t index, int64_t table_rows)
{
	return INSTANCES[index].fits(static_cast<i32>(table_rows));
}

// The packing geometry of instance `index`.
std::vector<int64_t> skinny_gemm_nearby_geometry(int64_t index)
{
	return INSTANCES[index].geometry();
}

// packed12 wgmma GEMM at 64 tokens: 0 = unpooler (no split), 1 = pooler (cluster K split of 2); x [m][k], m <= 64, out [64][n]
int64_t packed12_wgmma_nearby_run(int64_t index, int64_t weights, int64_t tables, int64_t x, int64_t out, int64_t exponent_base_bytes, int64_t tokens, int64_t stream)
{
	const i32 tokens_i32 = static_cast<i32>(tokens);
	return index == 0 ? packed12_wgmma::Run<UnpoolerTokens64>(weights, tables, x, out, exponent_base_bytes, stream, tokens_i32)
		: index == 1  ? packed12_wgmma::Run<PoolerTokens64>(weights, tables, x, out, exponent_base_bytes, stream, tokens_i32)
					  : static_cast<int64_t>(cudaErrorInvalidValue);
}

'''
)

_NEARBY_TOKENS_DECLARATIONS = r'''// nearby_tokens_declarations.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdint.h>

#include <vector>

int64_t skinny_gemm_nearby_run(int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t base4,
	int64_t m, int64_t n, int64_t k, int64_t stream);
bool skinny_gemm_nearby_fits(int64_t index, int64_t table_rows);
std::vector<int64_t> skinny_gemm_nearby_geometry(int64_t index);
int64_t packed12_wgmma_nearby_run(int64_t index, int64_t weights, int64_t tables, int64_t x, int64_t out, int64_t base4, int64_t m, int64_t stream);

'''

_NVCC = ("-O3", "-std=c++20", _extension_SM90A)
_MODS = _extension_build_all(
    "muse_bf16_proj",
    {
        # cuBLASLt (gemm/cublaslt_pinned_binding.cpp): g++ only, no torch headers
        "cublaslt": lambda name: _extension_build(
            name, _CUBLASLT_SOURCE, None, ["cublaslt_config", "cublaslt_run"], **_extension_CUBLASLT
        ),
        # skinny GEMM (gemm/skinny_gemm_combined_ring.cuh) and packed12_gemv_run (m = 1)
        "skinny_gemm_gemv": lambda name: _extension_build(
            name,
            _SKINNY_GEMM_GEMV_DECLARATIONS,
            _SKINNY_GEMM_GEMV_SOURCE,
            ["skinny_gemm_run", "skinny_gemm_fits", "skinny_gemm_geometry", "packed12_gemv_run"],
            _NVCC,
            **_extension_TORCH_FREE,
        ),
        # the one-kernel rings: o projection (o m 113..128, 240..256), split-K qkv GEMM (qkv m 112..128), cluster-split
        # router (router m 2..32), separate-ring skinny GEMM (qkv / unpooler m = 32)
        "ring_gemms": lambda name: _extension_build(
            name,
            _RING_GEMMS_DECLARATIONS,
            _RING_GEMMS_SOURCE,
            [
                "o_projection_run",
                "qkv_gate_split_k_run",
                "router_cluster_split_run",
                "skinny_gemm_separate_rings_run",
                "skinny_gemm_separate_rings_fits",
                "skinny_gemm_separate_rings_geometry",
            ],
            _NVCC,
            **_extension_TORCH_FREE,
        ),
        # packed12 wgmma GEMM (m 112..128), the FP32 GEMV, burst and reduce-add routers, inline-escapes GEMV (qkv m = 1),
        # small-m GEMV (m 2..16)
        "wgmma_gemv_router": lambda name: _extension_build(
            name,
            _WGMMA_GEMV_ROUTER_DECLARATIONS,
            _WGMMA_GEMV_ROUTER_SOURCE,
            [
                "packed12_wgmma_run",
                "packed12_wgmma_split",
                "router_f32_gemv_run",
                "router_burst_run",
                "router_reduce_add_run",
                "packed12_gemv_inline_escapes_run",
                "packed12_small_m_gemv_run",
                "packed12_small_m_gemv_geometry",
            ],
            _NVCC,
            **_extension_TORCH_FREE,
        ),
        # the kernels only the nearby m run (skinny GEMM, packed12 wgmma GEMM)
        "nearby_tokens": lambda name: _extension_build(
            name,
            _NEARBY_TOKENS_DECLARATIONS,
            _NEARBY_TOKENS_SOURCE,
            [
                "skinny_gemm_nearby_run",
                "skinny_gemm_nearby_fits",
                "skinny_gemm_nearby_geometry",
                "packed12_wgmma_nearby_run",
            ],
            _NVCC,
            **_extension_TORCH_FREE,
        ),
    },
)
_CUBLASLT, _SKINNY_GEMM_GEMV, _RING_GEMMS, _WGMMA_GEMV_ROUTER, _NEARBY_TOKENS = (
    _MODS["cublaslt"],
    _MODS["skinny_gemm_gemv"],
    _MODS["ring_gemms"],
    _MODS["wgmma_gemv_router"],
    _MODS["nearby_tokens"],
)

_UNPOOLER_SLICE_ROWS = 1024  # the unpooler's n at m <= 8 (this GPU's slice of the rows)


_PREPARE_SEED = 1234  # any fixed value: the synthetic x of prepare's checks

# The general path: cuBLASLt pins, K-major cuBLAS, F.linear; the router's hi + lo pair as SGLang computes it.
#
# cuBLASLt algorithms (id 66), chosen by timing on an H200: (layer, m) -> (layout, [tile, splitk, reduction, swizzle,
# custom, stages, inner, cluster]), cuBLASLt's own config values; layout bit 0: row-major formulation, bit 1: K-major weight
# copy (gemm/cublaslt_pinned.h). Dropped in prepare if unavailable or failing _cublaslt_valid. Pooler m = 128 is routed to
# packed12 wgmma GEMM; its pin serves if the weights do not pack or the route fails the self-check.
_CUBLASLT_PINS = {
    ("pooler", 128): (0, [124, 1, 0, 0, 0, 35, 0, 4]),
    ("pooler", 256): (2, [18, 1, 0, 0, 0, 35, 0, 2]),
    ("qkv_gate", 256): (1, [124, 1, 0, 0, 0, 35, 0, 2]),
    ("unpooler", 256): (3, [20, 1, 0, 0, 4, 35, 0, 2]),
}


def _general_prepare(st, weights, hi, lo):
    st["w"] = {name: w for name, w in weights.items() if name != "router"}
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    # K-major copy: cuBLAS picks faster kernels for it
    st["kmajor_unpooler"] = weights["unpooler"].t().contiguous()
    st["cublaslt"] = {}
    generator = torch.Generator(device=weights["o"].device)
    generator.manual_seed(_PREPARE_SEED)
    for (name, m), (layout, algo_config) in _CUBLASLT_PINS.items():
        w = weights[name]
        operand = _cublaslt_kmajor(st, "kmajor_" + name, w) if layout & 2 else w
        words = _cublaslt_pick(_CUBLASLT, layout, m, w, operand, False, 66, algo_config, generator)
        if words is not None:
            st["cublaslt"][name + str(m)] = (layout, words)


def _general(x, layer, n, state):
    m = x.shape[0]
    if layer == "router":
        out = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
        out += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
        return out
    pinned = state["cublaslt"].get(layer + str(m))
    if pinned is not None and n == state["w"][layer].shape[0] and x.is_contiguous():
        layout, words = pinned
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if not _cublaslt_run(
            _CUBLASLT, layout, words, x, state["kmajor_" + layer] if layout & 2 else state["w"][layer], out
        ):
            return out
    if layer == "unpooler" and n == state["kmajor_unpooler"].shape[1] and 32 < m < 256:
        return torch.mm(x, state["kmajor_unpooler"])
    return torch.nn.functional.linear(x, state["w"][layer][:n])


# Weight layouts (each packed once; a packer returns None when the weights do not compress: the route is dropped)
_GEMV_ROWS_PER_CTA = 2  # output rows per packed12_gemv_run CTA (packed12_gemv.cuh ROWS)


def _burst_plane(matrix):
    """BF16 [256, 8192] -> int32 [unit 128][row tile 16][k-step 4][32 lanes][4]: lane l's mma.m16n8k16 A fragment
    {a0, a1, a2, a3} of k-step s of the 64-k unit, rows g / g + 8 (g = l / 4) and k = 16 (l % 4) + 4 s + {0, 1 | 2, 3}:
    K is permuted inside the unit so that a lane's B values of k-step s are x[16 (l % 4) + 4 s .. +3]."""
    bits = matrix.view(torch.int16).to(torch.int32) & 0xFFFF
    dev = matrix.device

    def axis(n, i):
        return torch.arange(n, device=dev).view([n if d == i else 1 for d in range(5)])

    tile, unit, lane, step, element = axis(16, 0), axis(128, 1), axis(32, 2), axis(4, 3), axis(8, 4)
    row = tile * 16 + (lane >> 2) + 8 * ((element >> 1) & 1)
    k = unit * 64 + 16 * (lane & 3) + 4 * step + (element & 1) + 2 * (element >> 2)
    fragments = bits[row, k].view(16, 128, 32, 4, 4, 2)
    return (fragments[..., 0] | (fragments[..., 1] << 16)).permute(1, 0, 3, 2, 4)


def _burst_pack(hi, lo):
    """RouterBurst's layout [unit 128][row tile 16][hi, lo][k-step 4][32 lanes][4] int32."""
    return torch.stack([_burst_plane(hi), _burst_plane(lo)], dim=2).contiguous().view(-1)


def _router_tiled(hi, lo):
    """cluster-split router's and reduce-add router's TMA image [row tile 4][k block 128][hi, lo][64 rows][64 k] BF16."""
    tiles = [t.view(4, 64, 128, 64).permute(0, 2, 1, 3) for t in (hi, lo)]
    return torch.stack(tiles, dim=2).contiguous().view(65536, 64)


def _o_tiled(w):
    """o projection's weight tiles [column tile 128][k slice 16][64 rows][64 k], pre-swizzled (16-byte chunk c of row r at
    c ^ r % 8: the 128-byte TMA swizzle), so a stage is one plain bulk copy."""
    n, k = w.shape
    swizzled_k = (
        torch.arange(64, device=w.device)[None, :] ^ (torch.arange(64, device=w.device)[:, None] & 7) * 8
    )
    tiles = w.view(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3)
    return tiles.gather(-1, swizzled_k.expand(n // 64, k // 64, 64, 64)).contiguous()


def _gemv_pack(w):
    """packed12_gemv_run's row-major 12-bit planes (lossless; escapes corrected from a per-CTA table)."""
    n, k = w.shape
    bits, sign, low, base, offset, code, is_escape = _packed12_fields(w)
    if int(is_escape.sum()) > n * k // _packed12_MAX_ESCAPE_DENOMINATOR:
        return None
    code_bytes = code.to(torch.uint8).view(n, k // 8, 8)
    codes = (code_bytes[:, :, 0:4] | (code_bytes[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
    low_bytes = low.to(torch.uint8).contiguous()
    rows, cols = is_escape.nonzero(as_tuple=True)  # row-major order
    decoded = _packed12_decoded(sign[rows, cols], low[rows, cols], base, offset[rows, cols])
    if not _packed12_correctable(decoded, w[rows, cols].float()):
        return None
    n_ctas = n // _GEMV_ROWS_PER_CTA
    cta = rows // _GEMV_ROWS_PER_CTA
    counts = torch.bincount(cta, minlength=n_ctas)
    table_rows = int(counts.max()) + 1 if rows.numel() else 1
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
    table = torch.zeros(n_ctas, table_rows, 2, dtype=torch.int32, device=w.device)
    table[:, 0, 0] = counts.to(torch.int32)
    table[cta, pos, 0] = (((rows - cta * _GEMV_ROWS_PER_CTA) << 16) | cols).to(torch.int32)
    # the original BF16 weights; the kernel forms the correction
    table[cta, pos, 1] = bits[rows, cols].to(torch.int32)
    return {
        "low_bytes": low_bytes,
        "codes": codes,
        "table": table.contiguous(),
        "table_rows": table_rows,
        "base_bytes": base * _packed12_BASE4_REPLICATE,
    }


# skinny GEMM: (layer, m bucket) -> (instance in skinny_gemm_and_gemv_binding.cu, rows, balanced rows); the instance's
# packing geometry comes from its extension
_SKINNY_GEMM_INSTANCES = {
    ("qkv_gate", 16): (0, 2304, True),
    ("pooler", 32): (1, 4096, False),
    ("o", 32): (2, 8192, False),
}

# the same for the instances of nearby_tokens_binding.cu
_SKINNY_GEMM_NEARBY_INSTANCES = {
    ("qkv_gate", 8): (0, 2304, True),
    ("qkv_gate", 32): (1, 2304, True),
    ("unpooler", 32): (2, 8192, False),
    ("unpooler", 8): (3, _UNPOOLER_SLICE_ROWS, False),
}

# separate-ring skinny GEMM (m = 32): layer -> (instance in ring_gemms_binding.cu, rows, balanced rows)
_SEPARATE_RINGS_INSTANCES = {"unpooler": (0, 8192, False), "qkv_gate": (1, 2304, True)}


# packed12 wgmma GEMM: layer -> instance in wgmma_gemv_router_binding.cu at m 128 and in nearby_tokens_binding.cu at m 64
_WGMMA_INSTANCES = {"unpooler": 0, "pooler": 1}

# reduce-add router: K splits per token-tile count of 64 (grid 4 x token_tiles x S <= 128), chosen by timing
_ROUTER_REDUCE_ADD_SPLITS = {1: 16, 2: 12, 3: 10, 4: 8}


def _router_reduce_add_splits(m, num_sms):
    """K splits for m tokens: the measured table, capped so the grid (4 x token_tiles x S, one CTA per SM, all resident: the
    in-kernel clear waits for every CTA) fits the GPU's SMs."""
    token_tiles = (m + 63) // 64
    return max(1, min(_ROUTER_REDUCE_ADD_SPLITS[token_tiles], num_sms // (4 * token_tiles)))


# small-m GEMV (m <= 16): lossless 12-bit units in A-fragment order, stream-ordered per launch geometry, per-warp escape
# lists (packed12_small_m_gemv.cuh has the format)
_SMALL_M_ESCAPES_PER_WARP = 32

# (layer, m bucket) -> (packed12_small_m_gemv_run index, decoder chosen by timing at that m, weight rows); the launch geometry comes from
# packed12_small_m_gemv_geometry. QkvTokens8Config, OProjectionTokens16Config and UnpoolerTokens8Config are compiled for
# one fixed m: they stay out of _NEARBY.
_SMALL_M_INSTANCES = {
    ("qkv_gate", 8): (0, "half", 2304),
    ("o", 8): (1, "table", 8192),
    ("o", 16): (2, "table", 8192),
    ("pooler", 8): (3, "half", 4096),
    ("pooler", 16): (4, "byte", 4096),
    ("unpooler", 8): (5, "table", _UNPOOLER_SLICE_ROWS),
    ("unpooler", 16): (6, "byte", 8192),
}

# decoder -> code word layout of its 8 weights: (exponent offset shifts, sign bits)
_SMALL_M_CODE_LAYOUT = {
    "table": ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31)),
    "byte": ((0, 8, 16, 24, 4, 12, 20, 28), (7, 15, 23, 31, 11, 19, 27, 3)),
}
_SMALL_M_CODE_LAYOUT["half"] = _SMALL_M_CODE_LAYOUT["byte"]


def _to_i32(v):
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32)


def _small_m_decoder_constant(base, decode):
    """The decoder constant (low word decoder_low, high word decoder_high)."""
    if decode == "byte":
        return base * _packed12_BASE4_REPLICATE
    if decode == "half":
        return base << 8 | base << 24
    table = sum((base + i) << (8 * i) for i in range(8))
    return table - 2**64 if table >= 2**63 else table


def _small_m_pack(w, decode):
    """BF16 w [n, k] -> (units uint8 [n / 16, k / 64, 1536]: two low-byte planes + one code plane per lane, the window
    base, escapes (row tile, unit, lane, value, exponent_xor)); None if the packing does not reproduce w exactly.
    """
    n, k = w.shape
    row_tiles, units = n // 16, k // 64
    bits, sign, low, base, offset, _, is_escape = _packed12_fields(
        w.contiguous()
        .view(row_tiles, 2, 8, units, 4, 4, 2, 2)
        .permute(0, 3, 2, 4, 5, 6, 1, 7)
        .reshape(row_tiles, units, 32, 32)
    )
    offset_shifts, sign_bits = (torch.tensor(t, device=w.device).long() for t in _SMALL_M_CODE_LAYOUT[decode])
    # escapes: offset 0, the exponent_xor fix-up restores the exponent
    stored_offset = torch.where(is_escape, 0, offset)
    code = (
        (stored_offset.view(row_tiles, units, 32, 4, 8).long() << offset_shifts)
        + (sign.view(row_tiles, units, 32, 4, 8).long() << sign_bits)
    ).sum(-1)
    low_bytes = low.to(torch.uint8)
    data = torch.stack(
        [
            low_bytes[..., :16],
            low_bytes[..., 16:],
            _to_i32(code).view(torch.uint8).view(row_tiles, units, 32, 16),
        ],
        dim=2,
    )
    escape_tile, escape_unit, escape_lane, escape_value = is_escape.nonzero().unbind(1)
    exponent_xor = (bits[escape_tile, escape_unit, escape_lane, escape_value] >> 8 & 0x7F) ^ base
    # decode the packing back (offsets, signs, low bytes, escape fix-ups) and require the exact weights
    back = (
        (code[..., None] >> sign_bits & 1) << 15 | (base + (code[..., None] >> offset_shifts & 7)) << 8
    ).view(row_tiles, units, 32, 32)
    back = back.to(torch.int32) | low_bytes.to(torch.int32)
    back[escape_tile, escape_unit, escape_lane, escape_value] ^= (exponent_xor << 8).to(torch.int32)
    if not torch.equal(back, bits):
        return None
    return (
        data.reshape(row_tiles, units, 1536).contiguous(),
        base,
        (escape_tile, escape_unit, escape_lane, escape_value, exponent_xor),
    )


def _small_m_stream(packed, row_warps, k_warps, units_per_warp, k_splits):
    """Stream-ordered weights and per-warp escape lists for one launch geometry (one 16-row tile per warp), or None if
    a list overflows."""
    data, _, (escape_tile, escape_unit, escape_lane, escape_value, exponent_xor) = packed
    row_tiles, units, unit_bytes = data.shape
    if row_tiles % row_warps or units != k_splits * k_warps * units_per_warp:
        return None
    grid_x, warps = row_tiles // row_warps, row_warps * k_warps
    global_warps = grid_x * k_splits * warps
    dev = data.device
    unit_in_warp = torch.arange(units_per_warp, device=dev).view(units_per_warp, 1)
    global_warp = torch.arange(global_warps, device=dev).view(1, global_warps)
    cta, warp = global_warp // warps, global_warp % warps
    block_y, block_x = cta // grid_x, cta % grid_x
    tile = block_x * row_warps + warp % row_warps
    chunk = (block_y * k_warps + warp // row_warps) * units_per_warp + unit_in_warp
    weights = (
        data.view(row_tiles * units, unit_bytes)[(tile * units + chunk).reshape(-1)].contiguous().view(-1)
    )
    escapes = torch.full((global_warps, _SMALL_M_ESCAPES_PER_WARP), -1, dtype=torch.int32, device=dev)
    if escape_tile.numel():
        escape_grid_x, row_warp = escape_tile // row_warps, escape_tile % row_warps
        escape_grid_y, unit_rest = escape_unit // (k_warps * units_per_warp), escape_unit % (
            k_warps * units_per_warp
        )
        escape_warp = (
            (escape_grid_y * grid_x + escape_grid_x) * warps
            + unit_rest // units_per_warp * row_warps
            + row_warp
        )
        seq = unit_rest % units_per_warp
        if int(torch.bincount(escape_warp, minlength=global_warps).max()) > _SMALL_M_ESCAPES_PER_WARP:
            return None
        order = torch.argsort(escape_warp * (1 << 14) + seq)
        sorted_warp, sorted_seq = escape_warp[order], seq[order]
        rank = torch.arange(len(sorted_warp), device=dev) - torch.searchsorted(sorted_warp, sorted_warp)
        entry = (
            (sorted_seq.long() << 18)
            | (escape_lane[order].long() << 13)
            | ((escape_value[order] // 2).long() << 8)
            | ((escape_value[order] % 2).long() << 7)
            | exponent_xor[order].long()
        )
        escapes[sorted_warp, rank] = _to_i32(entry)
    return {"weights": weights, "escapes": escapes}


def _small_m_prepare(weights):
    """One packing per (layer, rows, code layout), one stream per launch geometry (o m 8 and m 16 share theirs)."""
    packs, streams, st = {}, {}, {}
    for key, (index, decode, rows) in _SMALL_M_INSTANCES.items():
        geometry = tuple(_WGMMA_GEMV_ROUTER.packed12_small_m_gemv_geometry(index))
        pack_key = (key[0], rows, _SMALL_M_CODE_LAYOUT[decode])
        if pack_key not in packs:
            packs[pack_key] = _small_m_pack(weights[key[0]][:rows], decode)
        if packs[pack_key] is not None and (pack_key, geometry) not in streams:
            streams[pack_key, geometry] = _small_m_stream(packs[pack_key], *geometry)
        stream = streams.get((pack_key, geometry))
        if stream is not None:
            st[key] = dict(stream, decoder_constant=_small_m_decoder_constant(packs[pack_key][1], decode))
    return st


# Routes: run(x, layer, state) -> out. A route is reached only at the (layer, m) or (layer, m bucket) the tables at the end
# give it. It takes n from its tables, not from the call, and assumes x is a contiguous [m, k] BF16 tensor: kernel_fn sends
# any other n, or a non-contiguous x, to the general path.
def _stream():
    return torch.cuda.current_stream().cuda_stream


def _route_rows(layer, m, state):
    """The n every route of (layer, m) produces."""
    if layer == "router":
        return 256
    return _UNPOOLER_SLICE_ROWS if layer == "unpooler" and m <= 8 else state["w"][layer].shape[0]


def _check(status, what):
    if status != 0:
        raise RuntimeError(f"{what}: launch failed ({status})")


def _bucket(m):
    """The largest m of m's bucket. A tile kernel zero-fills the x rows past m: up to 16 zero rows are free, more lose to
    cuBLAS, so the wide tiles' buckets (64, 128, 256) start there and reduce-add router, which sizes its grid from m, also
    takes 47, 111 and 239."""
    for top in (1, 8, 16, 32, 47, 64, 111, 128, 239, 256):
        if m <= top:
            return top
    return 0


def _run_packed12_gemv(x, layer, st):
    gemv_state = st["packed12_gemv"][layer]
    n, k = gemv_state["low_bytes"].shape
    out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
    _check(
        _SKINNY_GEMM_GEMV.packed12_gemv_run(
            gemv_state["low_bytes"].data_ptr(),
            gemv_state["codes"].data_ptr(),
            x.data_ptr(),
            gemv_state["table"].data_ptr(),
            gemv_state["table_rows"],
            out.data_ptr(),
            gemv_state["base_bytes"],
            n,
            k,
            _stream(),
        ),
        "packed12_gemv_run",
    )
    return out


def _run_packed12_gemv_inline_escapes(x, layer, st):
    gemv_state = st["packed12_gemv"][layer]
    out = torch.empty((1, gemv_state["low_bytes"].shape[0]), dtype=torch.bfloat16, device=x.device)
    _check(
        _WGMMA_GEMV_ROUTER.packed12_gemv_inline_escapes_run(
            gemv_state["low_bytes"].data_ptr(),
            gemv_state["codes"].data_ptr(),
            x.data_ptr(),
            gemv_state["table"].data_ptr(),
            gemv_state["table_rows"],
            out.data_ptr(),
            gemv_state["base_bytes"],
            _stream(),
        ),
        "packed12_gemv_inline_escapes",
    )
    return out


def _run_packed12_small_m_gemv(x, layer, st):
    m = x.shape[0]
    index, _, rows = _SMALL_M_INSTANCES[layer, _bucket(m)]
    packed = st["small_m"][layer, _bucket(m)]
    out = torch.empty((m, rows), dtype=torch.bfloat16, device=x.device)
    _check(
        _WGMMA_GEMV_ROUTER.packed12_small_m_gemv_run(
            index,
            packed["weights"].data_ptr(),
            packed["escapes"].data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            packed["decoder_constant"],
            m,
            _stream(),
        ),
        "small_m_gemv",
    )
    return out


def _launch_skinny_gemm(entry, instances, packs, x, layer):
    """Any m of the bucket (the kernel takes m at run time; the x box rows >= m are TMA zero fill)."""
    m, k = x.shape
    index, rows, _ = instances[layer, _bucket(m)]
    packed = packs[layer, _bucket(m)]
    out = torch.empty((m, rows), dtype=torch.bfloat16, device=x.device)
    _check(
        entry(
            index,
            packed["weights"].data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            packed["table"].data_ptr(),
            packed["table_rows"],
            packed["base_bytes"],
            m,
            rows,
            k,
            _stream(),
        ),
        "skinny_gemm",
    )
    return out


def _run_skinny_gemm(x, layer, st):
    return _launch_skinny_gemm(
        _SKINNY_GEMM_GEMV.skinny_gemm_run, _SKINNY_GEMM_INSTANCES, st["skinny_gemm"], x, layer
    )


def _run_skinny_gemm_nearby(x, layer, st):
    return _launch_skinny_gemm(
        _NEARBY_TOKENS.skinny_gemm_nearby_run,
        _SKINNY_GEMM_NEARBY_INSTANCES,
        st["skinny_gemm_nearby"],
        x,
        layer,
    )


def _run_skinny_gemm_separate_rings(x, layer, st):
    index, rows, _ = _SEPARATE_RINGS_INSTANCES[layer]
    packed = st["skinny_gemm_separate_rings"][layer]
    out = torch.empty((32, rows), dtype=torch.bfloat16, device=x.device)
    _check(
        _RING_GEMMS.skinny_gemm_separate_rings_run(
            index,
            packed["weights"].data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            packed["table"].data_ptr(),
            packed["table_rows"],
            packed["base_bytes"],
            _stream(),
        ),
        "skinny_gemm_separate_rings",
    )
    return out


def _launch_packed12_wgmma(entry, tile_tokens, x, layer, st):
    """Any m of the bucket: the x box rows >= m are TMA zero fill, and the kernel stores its whole tile_tokens tile."""
    m = x.shape[0]
    packed = st["packed12_wgmma"][layer]
    out = torch.empty((tile_tokens, st["w"][layer].shape[0]), dtype=torch.bfloat16, device=x.device)
    _check(
        entry(
            _WGMMA_INSTANCES[layer],
            packed["weights"].data_ptr(),
            packed["tables"].data_ptr(),
            x.data_ptr(),
            out.data_ptr(),
            packed["base_bytes"],
            m,
            _stream(),
        ),
        "packed12_wgmma",
    )
    return out[:m]


def _run_packed12_wgmma(x, layer, st):
    return _launch_packed12_wgmma(_WGMMA_GEMV_ROUTER.packed12_wgmma_run, 128, x, layer, st)


def _run_packed12_wgmma_nearby(x, layer, st):
    return _launch_packed12_wgmma(_NEARBY_TOKENS.packed12_wgmma_nearby_run, 64, x, layer, st)


def _run_qkv_gate_split_k(x, layer, st):
    m = x.shape[0]
    out = torch.empty((m, 2304), dtype=torch.bfloat16, device=x.device)
    _check(
        _RING_GEMMS.qkv_gate_split_k_run(
            st["w"]["qkv_gate"].data_ptr(), x.data_ptr(), out.data_ptr(), m, _stream()
        ),
        "qkv_gate_split_k",
    )
    return out


def _run_o_projection(x, layer, st):
    m = x.shape[0]
    out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
    _check(
        _RING_GEMMS.o_projection_run(x.data_ptr(), st["o_tiled"].data_ptr(), out.data_ptr(), m, _stream()),
        "o_projection",
    )
    return out


def _run_router_f32_gemv(x, layer, st):
    out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
    _check(
        _WGMMA_GEMV_ROUTER.router_f32_gemv_run(
            st["router_f32"].data_ptr(), x.data_ptr(), out.data_ptr(), _stream()
        ),
        "router_f32_gemv",
    )
    return out


def _run_router_burst(x, layer, st):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    _check(
        _WGMMA_GEMV_ROUTER.router_burst_run(
            x.data_ptr(), st["router_burst"].data_ptr(), out.data_ptr(), m, _stream()
        ),
        "burst",
    )
    return out


def _run_router_cluster_split(x, layer, st):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    _check(
        _RING_GEMMS.router_cluster_split_run(
            st["router_tiled"].data_ptr(), x.data_ptr(), out.data_ptr(), m, _stream()
        ),
        "router_cluster_split",
    )
    return out


def _run_router_reduce_add(x, layer, st):
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    _check(
        _WGMMA_GEMV_ROUTER.router_reduce_add_run(
            x.data_ptr(),
            st["router_tiled"].data_ptr(),
            out.data_ptr(),
            st["router_counters"].data_ptr(),
            m,
            _router_reduce_add_splits(m, st["num_sms"]),
            _stream(),
        ),
        "router_reduce_add",
    )
    return out


# Per-(layer, m) dispatch to the fastest measured kernel; qkv / pooler / unpooler m = 256 take the general path (cuBLASLt
# pins).
_ROUTE = {
    ("qkv_gate", 1): _run_packed12_gemv_inline_escapes,
    ("o", 1): _run_packed12_gemv,
    ("pooler", 1): _run_packed12_gemv,
    ("unpooler", 1): _run_packed12_gemv,
    ("router", 1): _run_router_f32_gemv,
    ("qkv_gate", 8): _run_packed12_small_m_gemv,
    ("o", 8): _run_packed12_small_m_gemv,
    ("pooler", 8): _run_packed12_small_m_gemv,
    ("unpooler", 8): _run_packed12_small_m_gemv,
    ("router", 8): _run_router_burst,
    ("qkv_gate", 16): _run_skinny_gemm,
    ("o", 16): _run_packed12_small_m_gemv,
    ("pooler", 16): _run_packed12_small_m_gemv,
    ("unpooler", 16): _run_packed12_small_m_gemv,
    ("router", 16): _run_router_burst,
    ("qkv_gate", 32): _run_skinny_gemm_separate_rings,
    ("o", 32): _run_skinny_gemm,
    ("pooler", 32): _run_skinny_gemm,
    ("unpooler", 32): _run_skinny_gemm_separate_rings,
    ("router", 32): _run_router_cluster_split,
    ("qkv_gate", 128): _run_qkv_gate_split_k,
    ("o", 128): _run_o_projection,
    ("pooler", 128): _run_packed12_wgmma,
    ("unpooler", 128): _run_packed12_wgmma,
    ("router", 128): _run_router_reduce_add,
    ("o", 256): _run_o_projection,
    ("router", 256): _run_router_reduce_add,
}
# (layer, m bucket) -> the route of the bucket's other m (kernels that take m at run time), and of its listed m if that
# route was dropped; everything else -> general
_NEARBY = {
    ("qkv_gate", 16): _run_skinny_gemm,
    ("o", 32): _run_skinny_gemm,
    ("pooler", 32): _run_skinny_gemm,
    ("qkv_gate", 8): _run_skinny_gemm_nearby,
    ("qkv_gate", 32): _run_skinny_gemm_nearby,
    ("unpooler", 8): _run_skinny_gemm_nearby,
    ("unpooler", 32): _run_skinny_gemm_nearby,
    ("o", 8): _run_packed12_small_m_gemv,
    ("pooler", 8): _run_packed12_small_m_gemv,
    ("pooler", 16): _run_packed12_small_m_gemv,
    ("unpooler", 16): _run_packed12_small_m_gemv,
    ("router", 8): _run_router_cluster_split,
    ("router", 16): _run_router_cluster_split,
    ("router", 32): _run_router_cluster_split,
    ("pooler", 64): _run_packed12_wgmma_nearby,
    ("unpooler", 64): _run_packed12_wgmma_nearby,
    ("router", 47): _run_router_reduce_add,
    ("router", 64): _run_router_reduce_add,
    ("router", 111): _run_router_reduce_add,
    ("router", 128): _run_router_reduce_add,
    ("router", 239): _run_router_reduce_add,
    ("router", 256): _run_router_reduce_add,
    ("qkv_gate", 128): _run_qkv_gate_split_k,
    ("o", 128): _run_o_projection,
    ("pooler", 128): _run_packed12_wgmma,
    ("unpooler", 128): _run_packed12_wgmma,
    ("o", 256): _run_o_projection,
}
# (layer, m bucket) -> the smallest m the bucket's kernel takes, where cuBLAS still wins on the bucket's first m
_NEARBY_MIN_TOKENS = {("qkv_gate", 32): 19, ("o", 128): 113, ("unpooler", 128): 113}


def _selfcheck(weights, state):
    """Run every route once at its m (bucket routes at the bucket's m) on seeded random activations (at m > 1, one row of
    them with a single nonzero entry) against an FP64 reference; returns (_ROUTE, _NEARBY) without the routes that do not
    match, report a launch failure or have no packing (a call then takes its bucket's route if one is left, else the general
    path). Guards against weights, a GPU or a library this file was not validated on."""
    generator = torch.Generator(device=weights["o"].device)
    generator.manual_seed(_PREPARE_SEED)
    passed = {}

    def check(layer, m, run):
        w = weights[layer]
        k = w.shape[1]
        n = _UNPOOLER_SLICE_ROWS if (layer == "unpooler" and m <= 8) else w.shape[0]
        x = torch.randn(m, k, device=w.device, generator=generator)
        if m > 1:
            x[m - 1].zero_()
            x[m - 1, (131 * m) % k] = 4.0  # a power of two, at a column that varies with m
        x = x.to(torch.bfloat16)
        ref = x.double() @ w[:n].double().T
        if layer != "router":
            ref = ref.to(torch.bfloat16).double()
        # the whole-output tolerance rejects a broken route, it does not prove the bound; the single-entry row gets the
        # problem's 1e-3, or the router's own tolerance when that is tighter
        tol = 2e-5 if layer == "router" else 5e-3
        row_tol = min(tol, 1e-3)
        try:
            out = run(x, layer, state).double()
            torch.cuda.synchronize()
        except (RuntimeError, KeyError):
            return False
        err = float((out - ref).norm() / (ref.norm() + 1e-30))
        row_err = float((out[m - 1] - ref[m - 1]).norm() / (ref[m - 1].norm() + 1e-30)) if m > 1 else 0.0
        return bool(torch.isfinite(out).all()) and err < tol and row_err < row_tol

    def keep(table):
        for (layer, m), run in table.items():
            if (layer, m, run) not in passed:
                passed[layer, m, run] = check(layer, m, run)
        return {key: run for key, run in table.items() if passed[(*key, run)]}

    return keep(_ROUTE), keep(_NEARBY)


def prepare(weights):
    weights = {name: w.contiguous() for name, w in weights.items()}
    dev = weights["o"].device
    router = weights["router"]
    hi, lo = _layer_router_hilo(router)
    st = {
        "router_f32": router,
        "router_burst": _burst_pack(hi, lo),
        "router_tiled": _router_tiled(hi, lo),
        # index = token tiles 1..4, the rest unused
        "router_counters": torch.zeros(16, dtype=torch.int32, device=dev),
        "num_sms": torch.cuda.get_device_properties(dev).multi_processor_count,
        "o_tiled": _o_tiled(weights["o"]),
    }
    _general_prepare(st, weights, hi, lo)
    gemv_packs = {
        layer: _gemv_pack(weights[layer][: _UNPOOLER_SLICE_ROWS if layer == "unpooler" else None])
        for layer in ("qkv_gate", "o", "pooler", "unpooler")
    }
    st["packed12_gemv"] = {layer: packed for layer, packed in gemv_packs.items() if packed is not None}
    # one packing per (layer, geometry): skinny GEMM qkv m 16 and separate-ring skinny GEMM qkv m 32 share theirs
    packed_by_geometry = {}

    def pack_skinny(layer, geometry_of, entry):
        index, rows, balance = entry
        geometry = (rows, *geometry_of(index), balance)
        if (layer, geometry) not in packed_by_geometry:
            packed_by_geometry[layer, geometry] = _skinny_gemm_pack(weights[layer], *geometry)
        return packed_by_geometry[layer, geometry]

    st["skinny_gemm"] = {
        key: pack_skinny(key[0], _SKINNY_GEMM_GEMV.skinny_gemm_geometry, entry)
        for key, entry in _SKINNY_GEMM_INSTANCES.items()
    }
    st["skinny_gemm_separate_rings"] = {
        layer: pack_skinny(layer, _RING_GEMMS.skinny_gemm_separate_rings_geometry, entry)
        for layer, entry in _SEPARATE_RINGS_INSTANCES.items()
    }

    def fitting(packs, instances, fits):
        """The packings that exist and whose escape tables fit their instance's shared memory."""
        return {
            key: packed
            for key, packed in packs.items()
            if packed is not None and fits(instances[key][0], packed["table_rows"])
        }

    st["skinny_gemm_separate_rings"] = fitting(
        st["skinny_gemm_separate_rings"],
        _SEPARATE_RINGS_INSTANCES,
        _RING_GEMMS.skinny_gemm_separate_rings_fits,
    )
    st["skinny_gemm"] = fitting(st["skinny_gemm"], _SKINNY_GEMM_INSTANCES, _SKINNY_GEMM_GEMV.skinny_gemm_fits)
    st["small_m"] = _small_m_prepare(weights)
    wgmma_packs = {
        layer: _packed12_wgmma_pack(weights[layer], _WGMMA_GEMV_ROUTER.packed12_wgmma_split(index))
        for layer, index in _WGMMA_INSTANCES.items()
    }
    st["packed12_wgmma"] = {layer: packed for layer, packed in wgmma_packs.items() if packed is not None}
    # packed after the listed m's tables, so these allocations do not change where those land in memory (the same kernel
    # reads 1.5-4% apart between allocation placements)
    st["skinny_gemm_nearby"] = {
        key: pack_skinny(key[0], _NEARBY_TOKENS.skinny_gemm_nearby_geometry, entry)
        for key, entry in _SKINNY_GEMM_NEARBY_INSTANCES.items()
    }
    st["skinny_gemm_nearby"] = fitting(
        st["skinny_gemm_nearby"], _SKINNY_GEMM_NEARBY_INSTANCES, _NEARBY_TOKENS.skinny_gemm_nearby_fits
    )
    # the packers' transient blocks go back to the driver: left in torch's cache, they are where a call's x and out land,
    # and at those addresses the same qkv m 16 kernel ran about 3.5% slower
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    st["route"], st["nearby"] = _selfcheck(weights, st)
    return st


def kernel_fn(data, state):
    x = data["x"]
    layer = data["config"]["layer"]
    n = data["config"]["n"]
    m = x.shape[0]
    run = state["route"].get((layer, m))
    if run is None and m >= _NEARBY_MIN_TOKENS.get((layer, _bucket(m)), 0):
        run = state["nearby"].get((layer, _bucket(m)))
    if run is not None and n == _route_rows(layer, m, state) and x.is_contiguous():
        return run(x, layer, state)
    return _general(x, layer, n, state)
##########