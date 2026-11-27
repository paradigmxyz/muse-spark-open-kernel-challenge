# okc: problem=muse_bf16_proj
"""Dense projections of Muse Spark Open (out = x @ W^T): v43_board = v42_board + the router's single-pass split-K.

v43_board (lab_fix1 check e25aaa9cb63e4c17, judge-style interleaved pairs against production): at 1 / 16 / 32 tokens
the router's split-K partials go straight into a zeroed FP32 output with FP32 atomics (the existing kernel's MODE 2;
one memset node in the graph) instead of the self-cleaning scratch + counter + last-CTA pass (MODE 1): 4.38 -> 4.06 /
4.45 -> 4.19 / 4.80 -> 4.48 us (-0.29 / -0.26 / -0.42), checks 0.02-0.03 of the router's 1e-4 bound (the summation
order differs, as MODE 1's atomics already do between runs). 8 tokens (-0.03) and every other m keep MODE 1.

v42_board:
Dense projections of Muse Spark Open (out = x @ W^T): v42_board = v41_board + lab_cfg1's picks.

v42_board (lab_cfg1 check 28a30a1d40104649, judge-style interleaved timing against production):
  - the router at 256 tokens runs the same Triton kernel with BK 128 (ROUTER_BIG_CFG: (BM, BN, BK, split, warps,
    stages) = (64, 64, 128, 8, 4, 4)): 9.31 -> 8.64 us (+7.8%; screen +11.3%), checks 0.034 of the bound;
  - LT_SEED["qkv_gate:128"] gains the broad search's best (0, 66, 104, 35, 1, 0, 0, 0, 0, 2) (13.98 -> 13.70 us,
    +2.1%) as its first seed; prepare()'s guarded search still times it against the other seeds, the heuristics and
    F.linear and keeps the fastest correct one.
  The lab's router m8 "pick" (16, 64, 64, 32, 4, 4) is production's own configuration (a +3.3% control-run draw), so
  nothing changes there. Everything else is v41_board:

v41_board:
Dense projections of Muse Spark Open (out = x @ W^T): v41_board, the projection-board candidate.

v41_board = v36e_comp_c's code unchanged (every line below the docstring is byte-identical; md5 of v36e_comp_c.py
8bfcab91...). It is the strongest standalone projection code we have judge evidence for: seven judge runs of this
exact code (checks e672cdc8dee9469c 1.4084, 3f3aed7c69f74179 1.4148, a5a4fe8cfdcb4bb5 1.4177, 26636ab5afc94db5
1.4043, 60c3d61f0dc74d5f 1.4098, 7107a687900c47ca 1.4208, 63574c0305514955 1.3949; mean ~1.410) against the board's
v36_comp 1.3039 (fb9632bdfa5b4c4b), which predates the lab_comp4 picks (rd + L1 x up to 16 tokens, rdw at 9..32) and
v35c_lt's split-K-1 cuBLASLt pins at 128 / 256. The whole-layer picks made since (v90_pj's o / pooler / unpooler-slice
geometries, v86_o's o rdw at 9..16, PC2_FORCE, v91_fu's fused pooler + router GEMM, router_fuse) were chosen by
in-layer time (PDL overlap with the previous kernel) and lose or tie standalone (lab_comp2 1d28f1dac4af41a1, lab_comp4
fb4c42678a264b31), so they are not taken here; the fused GEMM has no standalone shape. Selection stays guarded in
prepare(): every compressed pick is packed, proven bit-exact on the device, checked for one-wave residency, FP64
random and one-hot checked (PDL on / off), race-tested when it reads x through L1, and kept only if >= 2% faster
than the uncompressed base path on the judge GPU; cuBLASLt pins are timed and FP64-checked against F.linear.

v36e_comp_c (unchanged):
Dense projections of Muse Spark Open (out = x @ W^T): v35c_lt plus lossless 12-bit weights in register-direct
CUDA kernels for 1..32 tokens (pc2, proj-comp4 picks).

v36e_comp_c = v35c_lt + okc_pc2 for the four BF16 layers at m <= 32 (the 1024-row unpooler slice at m <= 8).
A weight is its raw low byte, its sign and a 3-bit exponent-high delta from a per-matrix window (12 bits); anything
outside the window is an escape restored exactly by an XOR from a per-warp list just before the MMA. PC2_PICKS are
lab_comp2's m <= 1 picks and lab_comp4 fb4c42678a264b31's pick lines: up to 16 tokens (qkv; the pooler and the
unpooler slice up to 8) the weights stream straight into each lane's mma.sync A registers, x read in a sector-aligned
K order through L1 (plain loads after the PDL wait); the pooler and the unpooler at 9..32 tokens decode straight into
register-A wgmma (m64n16 / m64n32) with x by TMA shared by 64 rows; o above one token and qkv above 16 stay on the
base path. prepare() packs every pick, proves it bit-exact on the device, checks one-wave residency, runs FP64 random
checks (PDL on and off), a one-hot sweep of every input column and (L1 picks) a PDL race test, and times it against
the base path: a pick is used only if it is >= 2% faster (st["pc2_use"], plain values). Everything else is v35c_lt:

v35c_lt = v35_lt with the cuBLASLt picks restricted to split-K 1 and a single kernel (no splitKreduce launch on
the layer's critical path), searched over four problem layouts (column-major or CUBLASLT_ORDER_ROW, the weight as
given or transposed), with seeds used only on the cuBLASLt version they were measured on, and the library bound
only if already loaded (see the cuBLASLt section at the bottom and lab_lt2.py). Everything else is v33_ns:

Small M (<= 64 tokens), BF16 layers and the router: a swap-AB split-K GEMM.  W rows sit on the
MMA's M side and the tokens (padded to 16) on its N side, so the weight stream drives the kernel.
prepare() re-tiles each weight into [N/BN, K/BK, BN, BK] blocks (a bit-exact copy) so a CTA's K
range is one contiguous stream.  K is split so all SMs stream; split partials are reduced with
fp32 atomics into a scratch buffer, and the last CTA of each output tile (found through a per-tile
counter) reads the sum, writes the output and zeroes the scratch and its counter.  One launch per
call, and the scratch is always left clean for the next one.

Up to 32 tokens the BF16 layers load their tiles with TMA (one bulk copy per tile, mbarrier
pipelined); the router and 33-64 tokens use the same kernel with cp.async loads.

The FP32 router runs as SGLang's BF16 hi + lo split, both halves accumulated in FP32 in the same
kernel (two MMAs per x tile), at every M.  BF16 layers above 64 tokens use cuBLAS (F.linear), as
SGLang does, except the (layer, m) that prepare() found a faster cuBLASLt algorithm for (state["lt"]).
"""

import os
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


_INTERP = os.environ.get("TRITON_INTERPRET") == "1"  # local CPU tests only
NUM_SMS = 132
SKINNY_MAX_M = 64
WS_ROWS = 1024  # scratch rows (tokens) for the split-K reduction


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr,
                 M, N, stride_xm, stride_om,
                 w_tile_stride, w_it_stride, w_row_stride, w2_off,
                 ITERS, SPLIT, N_TILES,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 DUAL: tl.constexpr, MODE: tl.constexpr, MASK_N: tl.constexpr,
                 F32DOT: tl.constexpr):
    # acc[BN, BM] = W[tile rows, K range] @ x[tokens, K range]^T
    # MODE 0: one split, plain store.  MODE 1: split-K through the self-cleaning scratch.
    # MODE 2: split-K with fp32 atomics straight into a zeroed fp32 out.
    # PDL: a dependent kernel launched with programmatic serialization may start now (it waits for
    # this grid's completion before reading our output); a no-op otherwise.
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()  # PDL launch: the previous kernel's output (x) is complete past this point
    pid = tl.program_id(0)
    pid_m = tl.program_id(1)
    tile_n = pid // SPLIT
    s = pid % SPLIT
    it0 = (s * ITERS) // SPLIT
    it1 = ((s + 1) * ITERS) // SPLIT
    rr = tl.arange(0, BN)
    rn = tile_n * BN + rr
    rm = pid_m * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    mask_m = rm < M
    mask_n = rn < N
    w_ptrs = (w_ptr + tile_n * w_tile_stride + it0 * w_it_stride
              + rr[:, None] * w_row_stride + rk[None, :])
    x_ptrs = x_ptr + rm[:, None] * stride_xm + (it0 * BK + rk)[None, :]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(it0, it1):
        if MASK_N:
            w = tl.load(w_ptrs, mask=mask_n[:, None], other=0.0)
        else:
            w = tl.load(w_ptrs)
        xt = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        if DUAL:  # router: BF16 hi and lo halves of the FP32 weight, same x tile
            if MASK_N:
                w2 = tl.load(w_ptrs + w2_off, mask=mask_n[:, None], other=0.0)
            else:
                w2 = tl.load(w_ptrs + w2_off)
        if F32DOT:  # the CPU interpreter's bf16 dot is broken; local tests only
            acc = tl.dot(w.to(tl.float32), tl.trans(xt.to(tl.float32)), acc)
            if DUAL:
                acc = tl.dot(w2.to(tl.float32), tl.trans(xt.to(tl.float32)), acc)
        else:
            acc = tl.dot(w, tl.trans(xt), acc)
            if DUAL:
                acc = tl.dot(w2, tl.trans(xt), acc)
        w_ptrs += w_it_stride
        x_ptrs += BK
    omask = mask_m[None, :] & mask_n[:, None]
    o_ptrs = out_ptr + rm[None, :] * stride_om + rn[:, None]
    if MODE == 0:
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=omask)
    elif MODE == 2:
        tl.atomic_add(o_ptrs, acc, mask=omask, sem="relaxed")
    else:
        ws_ptrs = ws_ptr + rm[None, :] * N + rn[:, None]
        tl.atomic_add(ws_ptrs, acc, mask=omask, sem="relaxed")
        tl.debug_barrier()
        cidx = cnt_ptr + pid_m * N_TILES + tile_n
        prev = tl.atomic_add(cidx, 1, sem="acq_rel")
        if prev == SPLIT - 1:
            tot = tl.load(ws_ptrs, mask=omask, other=0.0, cache_modifier=".cg")
            # The read and the zeroing below land in different thread layouts: every
            # read must be done before any thread zeroes.
            tl.debug_barrier()
            tl.store(ws_ptrs, tl.zeros((BN, BM), dtype=tl.float32), mask=omask)
            tl.store(o_ptrs, tot.to(out_ptr.dtype.element_ty), mask=omask)
            tl.atomic_xchg(cidx, 0, sem="relaxed")


@triton.jit
def _tma_skinny_kernel(w_desc, x_desc, out_ptr, ws_ptr, cnt_ptr, M, N, stride_om, KT, ITERS, SPLIT,
                       N_TILES, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       DUAL: tl.constexpr, MODE: tl.constexpr, F32DOT: tl.constexpr):
    """Swap-AB skinny GEMM on pre-tiled weights ([NT * KT * P * BN, BK] as 2D) with TMA loads."""
    P: tl.constexpr = 2 if DUAL else 1
    tl.extra.cuda.gdc_launch_dependents()  # PDL: as in _gemm_kernel
    tl.extra.cuda.gdc_wait()
    pid = tl.program_id(0)
    tile_n = pid // SPLIT
    s = pid % SPLIT
    it0 = (s * ITERS) // SPLIT
    it1 = ((s + 1) * ITERS) // SPLIT
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for it in range(it0, it1):
        row = ((tile_n * KT + it) * P) * BN
        w = w_desc.load([row, 0])
        xt = x_desc.load([0, it * BK])
        if F32DOT:
            acc = tl.dot(w.to(tl.float32), tl.trans(xt.to(tl.float32)), acc)
        else:
            acc = tl.dot(w, tl.trans(xt), acc)
        if DUAL:
            w2 = w_desc.load([row + BN, 0])
            if F32DOT:
                acc = tl.dot(w2.to(tl.float32), tl.trans(xt.to(tl.float32)), acc)
            else:
                acc = tl.dot(w2, tl.trans(xt), acc)
    rn = tile_n * BN + tl.arange(0, BN)
    rm = tl.arange(0, BM)
    omask = (rm[None, :] < M) & (rn[:, None] < N)
    o_ptrs = out_ptr + rm[None, :] * stride_om + rn[:, None]
    if MODE == 0:
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=omask)
    else:
        ws_ptrs = ws_ptr + rm[None, :] * N + rn[:, None]
        tl.atomic_add(ws_ptrs, acc, mask=omask, sem="relaxed")
        tl.debug_barrier()
        cidx = cnt_ptr + tile_n
        prev = tl.atomic_add(cidx, 1, sem="acq_rel")
        if prev == SPLIT - 1:
            tot = tl.load(ws_ptrs, mask=omask, other=0.0, cache_modifier=".cg")
            tl.debug_barrier()
            tl.store(ws_ptrs, tl.zeros((BN, BM), dtype=tl.float32), mask=omask)
            tl.store(o_ptrs, tot.to(out_ptr.dtype.element_ty), mask=omask)
            tl.atomic_xchg(cidx, 0, sem="relaxed")


def tma_wdesc(pk):
    """2D TMA descriptor over a pre-tiled weight (rows = tiles x P x BN, cols = BK)."""
    rows = pk.buf.numel() // pk.bk
    return TensorDescriptor.from_tensor(pk.buf.view(rows, pk.bk), block_shape=[pk.bn, pk.bk])


def launch_tma_skinny(x, pk, wdesc, out, st, cfg, n=None, pdl=False):
    """cfg = (BM, BN, BK, split, num_warps, num_stages); pk is a pack_tiles() weight."""
    m, k = x.shape
    n = out.shape[1] if n is None else n
    bm, bn, bk, split, nw, ns = cfg
    assert pk.bn == bn and pk.bk == bk and m <= bm
    n_tiles = -(-n // bn)
    xd = TensorDescriptor.from_tensor(x, block_shape=[bm, bk])
    _tma_skinny_kernel[(n_tiles * split,)](
        wdesc, xd, out, st["ws"], st["cnt"], m, n, out.stride(0), k // bk, k // bk, split, n_tiles,
        BM=bm, BN=bn, BK=bk, DUAL=pk.w2_off != 0, MODE=0 if split == 1 else 1, F32DOT=_INTERP,
        num_warps=nw, num_stages=ns, launch_pdl=pdl)
    return out


# --------------------------------------------------------------------------------------
# weight layouts

class Packed:
    """A weight in one buffer, with the strides the kernel walks it by."""

    def __init__(self, buf, n, k, bn, bk, tile_stride, it_stride, row_stride, w2_off, padded):
        self.buf, self.n, self.k, self.bn, self.bk = buf, n, k, bn, bk
        self.tile_stride, self.it_stride, self.row_stride, self.w2_off = tile_stride, it_stride, row_stride, w2_off
        self.padded = padded


def _pdict(pk):
    """A Packed weight as plain state: its buffer a tensor, the rest ints. The judge runs kernel_fn on copies of
    what prepare() returns (the containers' tensors are cloned, other objects are passed as they are), so every
    buffer a kernel reads must be reachable through the containers, never through an object or a closure."""
    return {"buf": pk.buf, "meta": (pk.n, pk.k, pk.bn, pk.bk, pk.tile_stride, pk.it_stride, pk.row_stride,
                                    pk.w2_off, pk.padded)}


def _pk(st, key):
    """The Packed view of st[key] (rebuilt per call from the state's own tensor)."""
    d = st[key]
    return Packed(d["buf"], *d["meta"])


def pack_tiles(w, bn, bk, lo=None):
    """[N, K] (and optional lo) -> [N/BN, K/BK, (2,) BN, BK], rows zero-padded to BN."""
    n, k = w.shape
    assert k % bk == 0
    nt, kt = -(-n // bn), k // bk
    parts = [w] if lo is None else [w, lo]
    tiles = []
    for p in parts:
        if nt * bn != n:
            p = torch.cat([p, p.new_zeros((nt * bn - n, k))])
        tiles.append(p.reshape(nt, bn, kt, bk).permute(0, 2, 1, 3))  # [nt, kt, bn, bk]
    t = torch.stack(tiles, dim=2).contiguous()  # [nt, kt, P, bn, bk]
    np_ = len(parts)
    return Packed(t, n, k, bn, bk, kt * np_ * bn * bk, np_ * bn * bk, bk,
                  bn * bk if lo is not None else 0, True)


def row_major(w, lo=None):
    n, k = w.shape
    if lo is None:
        return Packed(w.contiguous(), n, k, None, None, None, None, k, 0, False)
    return Packed(torch.stack([w, lo]).contiguous(), n, k, None, None, None, None, k, n * k, False)


# --------------------------------------------------------------------------------------
# launch configuration

def _next_pow2(v):
    return 1 << (max(1, v) - 1).bit_length()


def _smem(bm, bn, bk, ns, dual):
    return ns * ((2 if dual else 1) * bn + bm) * bk * 2


def _resident(bm, bn, bk, nw, ns, dual):
    return max(1, min(225 * 1024 // _smem(bm, bn, bk, ns, dual), 64 // nw, 16))


def _pick_split(tiles, iters, max_waves):
    """Split count minimising the busiest SM's iterations, with all CTAs resident."""
    best = None
    for split in range(1, iters + 1):
        n_ctas = tiles * split
        waves = -(-n_ctas // NUM_SMS)
        if waves > max_waves:
            break
        per_sm = waves * -(-iters // split)
        key = (per_sm, n_ctas)
        if best is None or key < best[0]:
            best = (key, split)
    return 1 if best is None else best[1]


def make_cfg(m, n, k, dual, bn, bk, nw, ns, waves=None, bm=None):
    """(BM, BN, BK, SPLIT, num_warps, num_stages)."""
    bm = bm or max(16, _next_pow2(m))
    tiles = -(-n // bn) * -(-m // bm)
    res = _resident(bm, bn, bk, nw, ns, dual)
    split = _pick_split(tiles, k // bk, res if waves is None else min(waves, res))
    return (bm, bn, bk, split, nw, ns)


def launch(x, pw, out, st, cfg, n=None, mode=None, pdl=False):
    m, k = x.shape
    n = out.shape[1] if n is None else n
    bm, bn, bk, split, nw, ns = cfg
    if pw.bn is not None:
        assert pw.bn == bn and pw.bk == bk
        tile_stride, it_stride = pw.tile_stride, pw.it_stride
    else:
        tile_stride, it_stride = bn * pw.row_stride, bk
    n_tiles = -(-n // bn)
    m_tiles = -(-m // bm)
    if mode is None:
        mode = 0 if split == 1 else 1
    if mode == 1 and m > st["ws"].shape[0]:
        raise ValueError("scratch too small")
    _gemm_kernel[(n_tiles * split, m_tiles)](
        x, pw.buf, out, st["ws"], st["cnt"],
        m, n, x.stride(0), out.stride(0),
        tile_stride, it_stride, pw.row_stride, pw.w2_off,
        k // bk, split, n_tiles,
        BM=bm, BN=bn, BK=bk, DUAL=pw.w2_off != 0, MODE=mode,
        MASK_N=(not pw.padded) and n % bn != 0, F32DOT=_INTERP,
        num_warps=nw, num_stages=ns, launch_pdl=pdl)
    return out


# --------------------------------------------------------------------------------------
# dispatch

# Tile shapes prepare() packs: layer -> (BN, BK).
PACK = {"qkv_gate": (64, 128), "o": (64, 128), "pooler": (64, 128), "unpooler": (64, 128),
        "router": (64, 64)}


def skinny_cfg(layer, m, n, k):
    bn, bk = PACK[layer]
    if layer == "router":
        return make_cfg(m, n, k, True, bn, bk, 4, 4)
    return make_cfg(m, n, k, False, bn, bk, 4, 6 if m <= 32 else 4)


TMA_MAX_M = 32


def _tma_ok(x):
    return (x.stride(1) == 1 and (x.stride(0) * x.element_size()) % 16 == 0
            and x.data_ptr() % 16 == 0)


# lab_fix1 e25aaa9cb63e4c17: token counts whose router runs split-K into a zeroed output (MODE 2)
ROUTER_ZERO_M = (1, 16, 32)
# lab_cfg1 28a30a1d40104649: per-m overrides of big_router_cfg (BM, BN, BK, split, num_warps, num_stages)
ROUTER_BIG_CFG = {256: (64, 64, 128, 8, 4, 4)}


def big_router_cfg(m, n, k):
    tiles = -(-m // 64) * -(-n // 64)
    return (64, 64, 64, max(1, min(k // 64, 128 // tiles)), 4, 4)


def _router(x, st):
    m, k = x.shape
    pk = _pk(st, "router_p")
    n = pk.n
    if m <= SKINNY_MAX_M and k == pk.k:
        if m in ROUTER_ZERO_M:  # FP32 atomics straight into a zeroed output (no scratch / counter / last-CTA pass)
            out = torch.zeros((m, n), device=x.device, dtype=torch.float32)
            return launch(x, pk, out, st, skinny_cfg("router", m, n, k), mode=2)
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        return launch(x, pk, out, st, skinny_cfg("router", m, n, k))
    pr = _pk(st, "router_rm")
    cfg = ROUTER_BIG_CFG.get(m) or big_router_cfg(m, n, k)
    if k % cfg[2] != 0:
        acc = torch.mm(x, st["router_hi"].t(), out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo"].t(), out_dtype=torch.float32)
        return acc
    if m <= st["ws"].shape[0]:
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        return launch(x, pr, out, st, cfg)
    out = torch.zeros((m, n), device=x.device, dtype=torch.float32)
    return launch(x, pr, out, st, cfg, mode=2 if cfg[3] > 1 else 0)


def kernel_fn(data, st):
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        y = _pc2_rt_call(x, st)  # the FP32 router GEMV up to 8 tokens where prepare() picked it (st["pc2_rt"])
        return y if y is not None else _router(x, st)
    m, k = x.shape
    pk = _pk(st, layer + "_p")
    # pdl (set by the whole-layer composition): launch with programmatic serialization after a kernel
    # that releases its dependents early; the kernels wait for it before reading x
    pdl = bool(cfg.get("pdl", False))
    if m <= PC2_MAX_M:
        # the compressed register-direct path where prepare() picked it for (layer, m) (st["pc2_use"])
        y = _pc2_call(x, st, layer, n, pdl)
        if y is not None:
            return y
    if m <= SKINNY_MAX_M and k == pk.k:
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        cfg = skinny_cfg(layer, m, n, k)
        if m <= TMA_MAX_M and _tma_ok(x):
            # the TMA descriptor is built per call from the state's buffer (host side; graphs capture it once)
            return launch_tma_skinny(x, pk, tma_wdesc(pk), out, st, cfg, n=n, pdl=pdl)
        return launch(x, pk, out, st, cfg, pdl=pdl)
    lt = st.get("lt")
    if lt:
        # a cuBLASLt algorithm prepare() picked for this exact (layer, m); plain launch (cuBLAS does not take part in
        # PDL; our kernels' griddepcontrol.wait waits for its completion), F.linear if the call is refused
        pick = lt.get(f"{layer}:{m}")
        if pick is not None:
            y = _lt_call(x, st, layer, n, pick)
            if y is not None:
                return y
    return F.linear(x, st[layer][:n])


# --------------------------------------------------------------------------------------
# prepare

def _hi_lo(r):
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    return hi, lo


def prepare(weights):
    _pc2_build_start()  # okc_pc2 builds in a thread while the Triton kernels warm up
    st = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights[name].contiguous()
        st[name] = w
        st[name + "_p"] = _pdict(pack_tiles(w, *PACK[name]))
    hi, lo = _hi_lo(weights["router"].contiguous())
    st["router_hi"], st["router_lo"] = hi, lo
    st["router_p"] = _pdict(pack_tiles(hi, *PACK["router"], lo=lo))
    st["router_rm"] = _pdict(row_major(hi, lo))
    dev = hi.device
    max_n = max(w.shape[0] for w in weights.values())
    st["ws"] = torch.zeros((WS_ROWS, max_n), device=dev, dtype=torch.float32)
    st["cnt"] = torch.zeros((8192,), device=dev, dtype=torch.int32)
    st["lt"] = {}
    _warm(st, weights)
    if dev.type == "cuda":
        _lt_prepare(st)
        _pc2_prepare(st, weights)
        _pc2_prepare_router(st, weights)
    return st


def _warm(st, weights):
    """Compile the kernels for the usual token counts (dummy inputs, results discarded)."""
    dev = st["ws"].device
    for layer, w in weights.items():
        nn, kk = w.shape
        for m in (1, 5, 8, 9, 16, 32, 33, 64, 128, 256):
            n = 1024 if (layer == "unpooler" and m <= 8) else nn
            x = torch.randn((m, kk), device=dev).to(torch.bfloat16)
            for pdl in ((False, True) if layer != "router" else (False,)):  # PDL launches are separate kernels
                kernel_fn({"x": x, "config": {"m": m, "n": n, "k": kk, "layer": layer, "pdl": pdl}}, st)
    if dev.type == "cuda":
        torch.cuda.synchronize()


# ======================================================================================================================
# okc_pc2 CUDA sources: _PC2_CUDA (kernels + torch-free launchers, built by nvcc without torch headers) and the
# torch wrappers _PC2_CPP (in the pc2 section below). The sources are this file's own; see proj-comp2 handoff.
_PC2_CUDA = r"""
// okc_pc2: compressed-weight skinny GEMM for the BF16 projections at m <= 32 tokens (out = x @ W^T, FP32 accumulation).
//
// Weights: 12 bits each, lossless. A BF16 weight is its raw low byte L (exponent bit 0 + mantissa), its sign and the
// 3-bit delta (exponent >> 1) - B2 for exponents in the matrix's window [2 B2, 2 B2 + 15]; any other weight (zero,
// subnormal, inf / nan, out of window) is an escape: the stream holds L = 0, N = 0 (it decodes to pval = 2^(2 B2 - 127))
// and the CTA's escape list holds its exact bits, applied after the main loop as + w x - pval x (two exact products).
//
// Decomposition (prepare() packs per layer): CTA b = (row block b >> log2 S of RB rows, K split b & (S - 1)), K range
// KR = K / S; the S CTAs of a row block form a cluster (S > 1) and reduce their FP32 partials through distributed
// shared memory. Inside a CTA: NC consumer warps, warp w = (kp, rw): row slot rw (RGW row groups of 16 rows), K part kp
// of NKP. The CTA's stream is NCH chunks of CB bytes; chunk c covers K columns [c KCH, (c + 1) KCH) of the CTA's range
// (KCH = NKP KPF 16), all RB rows, as NC warp parts; a warp part is F = RGW KPF mma A fragments (16 rows x 16 k), stored
// per thread as quads (4 fragments = 48 B: 3 x 16 B at stride 512 B, so every LDS.128 of a warp reads 512 contiguous B).
// One producer warp (lane 0) streams the chunks with cp.async.bulk into a RING-slot shared-memory ring (full / empty
// mbarriers); its first RING copies are issued first thing (weights do not depend on x: before any PDL wait).
// Consumers: griddepcontrol.wait, x[:, K range] staged once by cp.async as [octet][token][8 bf16] (ldmatrix B
// fragments), then per chunk: 3 LDS.128 per quad, 12 integer ops per fragment decode, one mma.sync m16n8k16 per
// (fragment, 8-token tile). End: partials to shared memory (aliasing the ring), escape corrections, cluster barrier,
// each rank reduces its share over the cluster's partials and writes BF16 (8-byte stores), cluster barrier (peers'
// shared memory stays alive while read). No global scratch, no counters: nothing to clean between calls.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pc2 {

constexpr int ESC_CAP = 256;                               // escape entries prefetched into shared memory per CTA
constexpr unsigned long long TIMEOUT_NS = 50000000ull;     // every wait gives up after 50 ms (err set, no hang)
enum : int { E_FULL = 1, E_EMPTY = 2 };

struct Args {
  const uint8_t* w;          // the packed stream of this layer / decomposition
  const int2* esc;           // escape entries: x = row in block | col in K range << 16, y = the weight's bf16 bits
  const int* esc_ptr;        // [G + 1] entry offsets per CTA
  const __nv_bfloat16* x;    // [m, K], row stride ldx
  __nv_bfloat16* out;        // [m, N], row stride ldo
  int* err;                  // error word (0 = ok)
  unsigned long long* stamps;  // [G][8] %globaltimer stamps, or nullptr
  long long ldx, ldo, cta_bytes;
  int m, rb, kr, nkp, kpf, nc, nch, ring, first, cb, S, log2S, mode;  // mode 0 full, 1 stream only, 2 compute only
  int x_off, esc_off, bar_off, rows4;
  uint32_t b2x4;             // B2 in each byte
  uint32_t magic_r4;         // ceil(2^32 / rows4)
  float pval;                // the escape placeholder's value, 2^(2 B2 - 127)
  uint32_t wmap[12];         // consumer warp w: row slot | K part << 8
};

__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
  return t;
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_barrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\nfence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
// Wait for the phase of the given parity; gives up (error word set) after TIMEOUT_NS instead of hanging.
__device__ __noinline__ void mbar_wait_slow(uint32_t a, uint32_t parity, int* err, int code) {
  const unsigned long long t0 = gtimer();
  for (int it = 1;; ++it) {
    if (mbar_try(a, parity)) return;
    if ((it & 31) == 0 && gtimer() - t0 > TIMEOUT_NS) {
      atomicCAS(err, 0, code);
      return;
    }
  }
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity, int* err, int code) {
  if (!mbar_try(a, parity)) mbar_wait_slow(a, parity, err, code);
}
// The cluster reduce-scatter's wait: the partials arrive from peer CTAs (st.async complete-tx), so acquire at cluster
// scope; bounded like mbar_wait.
__device__ __forceinline__ bool mbar_try_cluster(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __noinline__ void mbar_wait_cluster(uint32_t a, uint32_t parity, int* err, int code) {
  if (mbar_try_cluster(a, parity)) return;
  const unsigned long long t0 = gtimer();
  for (int it = 1;; ++it) {
    if (mbar_try_cluster(a, parity)) return;
    if ((it & 31) == 0 && gtimer() - t0 > TIMEOUT_NS) {
      atomicCAS(err, 0, code);
      return;
    }
  }
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
// One bulk copy global -> this CTA's shared memory, completing on the mbarrier (16-byte aligned, size % 16 == 0).
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
// 16 bytes global -> shared (L2 only: x is the previous kernel's output, a coherent read after griddepcontrol.wait;
// never .nc); src_bytes 0 writes zeros.
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void ldsm_x4(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 8 weights of one thread's mma A fragment from two low-byte words and one code word (9 integer ops):
// l0 = L(w0..w3), l1 = L(w4..w7); code byte j = s_j << 7 | c_{4+j} << 4 | s_{4+(j+3)%4} << 3 | c_j (c = exponent-high
// delta from B2, s = sign), so (code & 0x87878787) + B2 x 4 are the high bytes of w0..w3 and the same on the word
// rotated right by 4 those of w4..w7 (no carry: delta + B2 <= 127); a[r] = {w_{2r}, w_{2r+1}}.
__device__ __forceinline__ void decode8(uint32_t l0, uint32_t l1, uint32_t nw, uint32_t b2x4, uint32_t (&a)[4]) {
  const uint32_t hlo = (nw & 0x87878787u) + b2x4;
  const uint32_t hhi = (__funnelshift_r(nw, nw, 4) & 0x87878787u) + b2x4;
  a[0] = __byte_perm(l0, hlo, 0x5140);
  a[1] = __byte_perm(l0, hlo, 0x7362);
  a[2] = __byte_perm(l1, hhi, 0x5140);
  a[3] = __byte_perm(l1, hhi, 0x7362);
}
__device__ __forceinline__ int cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return static_cast<int>(r);
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t d;
  asm("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
__device__ __forceinline__ float4 ld_dsmem_f4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ float4 lds_f4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ float bf16_bits_to_f32(uint32_t b) { return __uint_as_float((b & 0xFFFFu) << 16); }

// Shared memory: [ring: RING x CB (the partials alias it at the end)] [x: KR / 8 octets x NTOK x 16 B]
// [escapes: ESC_CAP x 8 B] [escape count, base: 16 B] [full[RING], empty[RING] mbarriers].
template <int NT8, int RGW, bool RAW>
__global__ void __launch_bounds__(352, 1) pc2_kernel(const __grid_constant__ Args a) {
  constexpr int NTOK = 8 * NT8;
  constexpr int L2NT = NT8 == 1 ? 3 : (NT8 == 2 ? 4 : 5);
  constexpr int FB = RAW ? 512 : 384;   // bytes of one warp fragment (32 threads x 16 / 12 B)
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x;
  const uint32_t sbase = su32(smem);
  const uint32_t full0 = sbase + static_cast<uint32_t>(a.bar_off);
  const uint32_t empty0 = full0 + 8u * static_cast<uint32_t>(a.ring);
  pdl_trigger();
  // ---- phase A: the producer starts the weight stream; the consumers wait for x's producer and stage x
  if (warp == a.nc) {
    if (lane == 0) {
      if (a.stamps != nullptr) a.stamps[8 * b] = gtimer();
      const uint8_t* src = a.w + b * a.cta_bytes;
#pragma unroll 1
      for (int i = 0; i < a.ring; ++i) {
        mbar_init(full0 + 8u * i, 1);
        mbar_init(empty0 + 8u * i, static_cast<uint32_t>(a.nc));
      }
      fence_barrier_init();
      if (a.mode != 2) {
        const uint64_t pol = policy_evict_first();
#pragma unroll 1
        for (int i = 0; i < a.first; ++i) {
          mbar_expect_tx(full0 + 8u * i, static_cast<uint32_t>(a.cb));
          bulk_g2s(sbase + static_cast<uint32_t>(i * a.cb), src + i * a.cb, static_cast<uint32_t>(a.cb), full0 + 8u * i,
                   pol);
        }
      } else {
#pragma unroll 1
        for (int i = 0; i < a.first; ++i) mbar_arrive(full0 + 8u * i);
      }
      if (a.stamps != nullptr) a.stamps[8 * b + 1] = gtimer();
    }
  } else {
    pdl_wait();
    // unit u = octet o * NTOK + token n -> shared offset 16 u; tokens >= m are zero (their outputs are never stored)
    const int units = (a.kr >> 3) << L2NT;
    const __nv_bfloat16* xb = a.x + static_cast<size_t>(b & (a.S - 1)) * a.kr;
    const uint32_t xs = sbase + static_cast<uint32_t>(a.x_off);
#pragma unroll 1
    for (int u = tid; u < units; u += a.nc * 32) {
      const int n = u & (NTOK - 1), o = u >> L2NT;
      const bool real = n < a.m;
      cp_async16(xs + 16u * u, real ? xb + n * a.ldx + o * 8 : xb, real ? 16u : 0u);
    }
    cp_async_wait_all();
    if (a.stamps != nullptr && tid == 0) a.stamps[8 * b + 2] = gtimer();
  }
  __syncthreads();  // mbarriers initialized, x staged
  // ---- phase B: stream / consume
  float acc[RGW][NT8][4];
#pragma unroll
  for (int i = 0; i < RGW; ++i)
#pragma unroll
    for (int t = 0; t < NT8; ++t) acc[i][t][0] = acc[i][t][1] = acc[i][t][2] = acc[i][t][3] = 0.f;
  int2* esc_s = reinterpret_cast<int2*>(smem + a.esc_off);
  int* esc_hdr = reinterpret_cast<int*>(smem + a.esc_off + ESC_CAP * 8);
  const uint32_t wm = warp < a.nc ? a.wmap[warp] : 0u;
  const int rw = static_cast<int>(wm & 0xFFu), kp = static_cast<int>(wm >> 8);
  if (warp == a.nc) {
    if (lane == 0) {
      const uint8_t* src = a.w + b * a.cta_bytes;
      const uint64_t pol = policy_evict_first();
      int slot = 0;
      uint32_t ph = 0;
#pragma unroll 1
      for (int c = a.ring; c < a.nch; ++c) {
        // chunk c reuses the slot of chunk c - RING: wait for its release (empty phase (c / RING - 1) & 1)
        mbar_wait(empty0 + 8u * slot, ph, a.err, E_EMPTY);
        if (a.mode != 2) {
          mbar_expect_tx(full0 + 8u * slot, static_cast<uint32_t>(a.cb));
          bulk_g2s(sbase + static_cast<uint32_t>(slot * a.cb), src + c * a.cb, static_cast<uint32_t>(a.cb),
                   full0 + 8u * slot, pol);
        } else {
          mbar_arrive(full0 + 8u * slot);
        }
        if (++slot == a.ring) {
          slot = 0;
          ph ^= 1u;
        }
      }
      if (a.stamps != nullptr) a.stamps[8 * b + 7] = gtimer();
    } else {
      // lanes 1..31: this CTA's escape list into shared memory (needed only after the main loop)
      const int e0 = a.esc_ptr[b], ne = a.esc_ptr[b + 1] - e0;
      if (lane == 1) {
        esc_hdr[0] = ne;
        esc_hdr[1] = e0;
      }
      const int ns = ne < ESC_CAP ? ne : ESC_CAP;
      for (int i = lane - 1; i < ns; i += 31) esc_s[i] = a.esc[e0 + i];
    }
  } else {
    const int F = RGW * a.kpf, nq = F >> 2;
    const uint32_t wpart = static_cast<uint32_t>(warp * F * FB + lane * 16);
    const int ksc = a.nkp * a.kpf;
    // ldmatrix row address of this lane: matrix (lane >> 3) = octet offset, row (lane & 7) = token
    const uint32_t xl = sbase + static_cast<uint32_t>(a.x_off) +
                        16u * static_cast<uint32_t>(((lane >> 3) << L2NT) + (lane & 7));
    int slot = 0;
    uint32_t ph = 0;
#pragma unroll 1
    for (int c = 0; c < a.nch; ++c) {
      mbar_wait(full0 + 8u * slot, ph, a.err, E_FULL);
      if (a.stamps != nullptr && c == 0 && tid == 0) a.stamps[8 * b + 3] = gtimer();
      if (a.mode != 1) {
        const uint32_t base = sbase + static_cast<uint32_t>(slot * a.cb) + wpart;
        const int ks0 = c * ksc + kp * a.kpf;
#pragma unroll 1
        for (int q = 0; q < nq; ++q) {
          constexpr int KQ = 4 / RGW;  // k16 steps per quad
          const int ksq = ks0 + q * KQ;
          uint32_t bf[KQ][NT8][2];
#pragma unroll
          for (int h = 0; h < KQ / 2; ++h)
#pragma unroll
            for (int t = 0; t < NT8; ++t) {
              uint32_t r[4];
              ldsm_x4(xl + 16u * static_cast<uint32_t>(((2 * (ksq + 2 * h)) << L2NT) + 8 * t), r);
              bf[2 * h][t][0] = r[0];
              bf[2 * h][t][1] = r[1];
              bf[2 * h + 1][t][0] = r[2];
              bf[2 * h + 1][t][1] = r[3];
            }
          if constexpr (RAW) {
            const uint32_t qb = base + static_cast<uint32_t>(q * 2048);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const uint4 v = lds128(qb + 512u * u);
              const uint32_t af[4] = {v.x, v.y, v.z, v.w};
              const int jj = RGW == 1 ? u : (u >> 1), ii = RGW == 1 ? 0 : (u & 1);
#pragma unroll
              for (int t = 0; t < NT8; ++t) mma16816(acc[ii][t], af, bf[jj][t][0], bf[jj][t][1]);
            }
          } else {
            const uint32_t qb = base + static_cast<uint32_t>(q * 1536);
            const uint4 v0 = lds128(qb), v1 = lds128(qb + 512u), v2 = lds128(qb + 1024u);
            const uint32_t lw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            const uint32_t nwv[4] = {v2.x, v2.y, v2.z, v2.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              uint32_t af[4];
              decode8(lw[2 * u], lw[2 * u + 1], nwv[u], a.b2x4, af);
              const int jj = RGW == 1 ? u : (u >> 1), ii = RGW == 1 ? 0 : (u & 1);
#pragma unroll
              for (int t = 0; t < NT8; ++t) mma16816(acc[ii][t], af, bf[jj][t][0], bf[jj][t][1]);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8u * slot);
      if (++slot == a.ring) {
        slot = 0;
        ph ^= 1u;
      }
    }
    if (a.stamps != nullptr && tid == 0) a.stamps[8 * b + 4] = gtimer();
  }
  __syncthreads();  // ring consumed (the partials may overwrite it), escape list in shared memory
  // ---- partials [kp][token][RB + 4] FP32 (only tokens < m are written and read)
  float* ps = reinterpret_cast<float*>(smem);
  const int rbp = a.rb + 4;
  if (warp < a.nc) {
    const int g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int i = 0; i < RGW; ++i) {
      const int row = (rw * RGW + i) * 16 + g;
#pragma unroll
      for (int t = 0; t < NT8; ++t) {
        const int n = 8 * t + 2 * tq;
        float* p = ps + static_cast<size_t>(kp * NTOK + n) * rbp + row;
        if (n < a.m) {
          p[0] = acc[i][t][0];
          p[8] = acc[i][t][2];
        }
        if (n + 1 < a.m) {
          p[rbp] = acc[i][t][1];
          p[rbp + 8] = acc[i][t][3];
        }
      }
    }
  }
  __syncthreads();
  if (a.stamps != nullptr && tid == 0) a.stamps[8 * b + 5] = gtimer();
  // ---- escapes (one warp per entry, one lane per token): + w x - pval x, two products exact in FP32
  {
    const int ne = esc_hdr[0], e0 = esc_hdr[1];
    const unsigned char* xsp = smem + a.x_off;
    const int nwarps = static_cast<int>(blockDim.x >> 5);
    if (lane < a.m) {
#pragma unroll 1
      for (int e = warp; e < ne; e += nwarps) {
        const int2 en = e < ESC_CAP ? esc_s[e] : a.esc[e0 + e];
        const int rho = en.x & 0xFFFF, kap = static_cast<int>(static_cast<uint32_t>(en.x) >> 16);
        const float wt = bf16_bits_to_f32(static_cast<uint32_t>(en.y));
        const float xv = __bfloat162float(
            *reinterpret_cast<const __nv_bfloat16*>(xsp + 16 * (((kap >> 3) << L2NT) + lane) + 2 * (kap & 7)));
        atomicAdd(ps + static_cast<size_t>(lane) * rbp + rho, fmaf(wt, xv, -(a.pval * xv)));
      }
    }
  }
  // ---- reduce over the cluster (S CTAs: the row block's K splits) and the K parts; rank r writes units r, r + S, ..
  if (a.S > 1) {
    cluster_arrive();
    cluster_wait();
  } else {
    __syncthreads();
  }
  {
    const int r = a.S > 1 ? cluster_rank() : 0;
    const int U = a.m * a.rows4;
    const int row0 = (b >> a.log2S) * a.rb;
    const uint32_t psb = su32(ps);
#pragma unroll 1
    for (int u = r + a.S * tid; u < U; u += a.S * static_cast<int>(blockDim.x)) {
      const int n = static_cast<int>(__umulhi(static_cast<uint32_t>(u), a.magic_r4));
      const int q4 = u - n * a.rows4;
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
      for (int src_r = 0; src_r < a.S; ++src_r) {
#pragma unroll 1
        for (int k = 0; k < a.nkp; ++k) {
          const uint32_t off = psb + 4u * static_cast<uint32_t>(((k << L2NT) + n) * rbp + 4 * q4);
          const float4 v = a.S > 1 ? ld_dsmem_f4(mapa(off, src_r)) : lds_f4(off);
          s.x += v.x;
          s.y += v.y;
          s.z += v.z;
          s.w += v.w;
        }
      }
      const __nv_bfloat162 lo = __floats2bfloat162_rn(s.x, s.y), hi = __floats2bfloat162_rn(s.z, s.w);
      uint2 pk;
      pk.x = *reinterpret_cast<const uint32_t*>(&lo);
      pk.y = *reinterpret_cast<const uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(a.out + static_cast<size_t>(n) * a.ldo + row0 + 4 * q4) = pk;
    }
  }
  if (a.stamps != nullptr && tid == 0) a.stamps[8 * b + 6] = gtimer();
  if (a.S > 1) {
    cluster_arrive_relaxed();  // keep this CTA's partials alive until every peer has read them
    cluster_wait();
  }
}

// ================================================================================================================
// The register-direct family (rd, rdx, rds, rdw): 12-bit units (rd also their BF16 twin) of 16 rows x 64 K streamed
// per warp. CTA b = (row block b >> log2S of RB rows, K split b & (S - 1)); warp w = (wk = w >> log2WR, wr = w & (WR -
// 1)) owns the 16 rows of row tile wr and KU consecutive units of 64 K columns of the CTA's K range (slice wk). Lane l's
// 16-byte word v of unit u of global warp gw is at uint4 index gw * wstride + u * ustride + 32 v + l (ORDER 0
// grid-step-major: ustride = GW * LINES * 32, wstride = LINES * 32; ORDER 1 warp-contiguous: ustride = LINES * 32,
// wstride = KU * LINES * 32). 12-bit units (LINES 3): lines 0 / 1 = low bytes of k16 steps 0-1 / 2-3, line 2 = the four
// code words (decode8); BF16 twin (LINES 4): line j = step j's four A registers.
// K order inside a unit (KPERM, a property of the pack): mma column 16 j + 8 h + 2 t + e of k16 step j holds logical
// column  0: 16 t + 4 j + 2 h + e (lane (g, t) reads x columns 16 t .. 16 t + 15: two 16-byte loads, each using half of
// four sectors per token);  1 (sector order): 32 (j >> 1) + 8 t + 4 (j & 1) + 2 h + e (loads at 8 t and 32 + 8 t: the
// four lanes of a token read 64 contiguous bytes per load);  2 (natural, the wgmma B tile order): itself.
// Escapes (12-bit): stored with their raw sign and low byte and delta 0; the warp's sorted list (32 entries, one per
// lane register: step << 17 | lane << 12 | register << 8 | half << 7 | xor7) restores the exponent-high bits with an XOR
// just before the MMA (the decoded value is then the exact weight).
// End (rd_epilogue): partials of the WK warps meet in shared memory; S > 1: the cluster's K splits reduce-scatter (red
// 2: each rank owns units r, r + S, ..; the others push them with st.async onto its mbarrier; red 1: pull over DSMEM).
// x is read only after griddepcontrol.wait and never with .nc (it is the previous kernel's output); weights and escape
// lists are requested before the wait.
struct RdArgs {
  const uint4* w;
  const uint32_t* esc;       // [GW][32] escape entries (12-bit), sorted by step, pad 0xFFFFFFFF
  const __nv_bfloat16* x;    // [m, K], row stride ldx
  __nv_bfloat16* out;        // [m, N], row stride ldo
  int* err;
  unsigned long long* stamps;  // [G][8] or nullptr (MODE 3)
  long long ldx, ldo, ustride, wstride;
  int m, log2wr, wk, ku, S, log2S, nw, rb, red, rows4;
  uint32_t b2x4, magic_r4;
  int ps_off, rs_off, bar_off, uown_max;
  int ring_off, xs_off, kperm, pad_;  // rdx / rds weight rings; rds x tiles / rdw x stages; the pack's K order
};

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
// x for one lane, predicated in PTX (no divergence): lanes of tokens >= m issue nothing and keep their old registers
// (those B columns only reach output columns that are never stored). L1: a plain (weak) L1-allocating load, legal after
// griddepcontrol.wait, which makes the predecessor's writes visible (never .nc); else L2 only (.cg).
template <bool L1>
__device__ __forceinline__ void ldx_if(uint4& v, const void* p, bool pred) {
  if constexpr (L1)
    asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
                 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"(static_cast<int>(pred)) : "memory");
  else
    asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
                 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(p), "r"(static_cast<int>(pred)) : "memory");
}
// 16 bytes global -> shared through L1 (.ca) for x tiles shared by a K group (src_bytes 0 writes zeros)
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src, uint32_t src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ unsigned long long gtimer_after(uint32_t dep) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t) : "r"(dep));
  return t;
}
__device__ __forceinline__ void st_async_f4(uint32_t remote, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               ::"r"(remote), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar) : "memory");
}
__device__ __forceinline__ uint32_t u4c(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
__device__ __forceinline__ uint32_t u4x(const uint4& v) { return v.x ^ v.y ^ v.z ^ v.w; }

// One 12-bit unit (lines l0, l1, code words cw) -> the 16 A registers (k16 step j: A[4 j .. 4 j + 3]).
__device__ __forceinline__ void unit_decode(const uint4& l0, const uint4& l1, const uint4& cw, uint32_t b2x4,
                                            uint32_t (&A)[16]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t f[4];
    const uint4& lw = j < 2 ? l0 : l1;
    decode8(u4c(lw, 2 * (j & 1)), u4c(lw, 2 * (j & 1) + 1), u4c(cw, j), b2x4, f);
    A[4 * j] = f[0];
    A[4 * j + 1] = f[1];
    A[4 * j + 2] = f[2];
    A[4 * j + 3] = f[3];
  }
}
// This warp's escapes of step stp (warp-uniform loop; pend / pi carry the list cursor).
__device__ __forceinline__ void esc_apply(uint32_t (&A)[16], uint32_t& pend, int& pi, uint32_t my_esc, uint32_t stp,
                                          int lane) {
  while ((pend >> 17) == stp) {
    const uint32_t sel = static_cast<uint32_t>(lane) == ((pend >> 12) & 31u) ? ((pend >> 8) & 15u) : 16u;
    const uint32_t pat = (pend & 0x7Fu) << (((pend >> 7) & 1u) ? 24 : 8);
#pragma unroll
    for (int r = 0; r < 16; ++r)
      if (sel == static_cast<uint32_t>(r)) A[r] ^= pat;
    ++pi;
    pend = pi < 32 ? __shfl_sync(0xffffffffu, my_esc, pi) : 0xFFFFFFFFu;
  }
}
// The MMAs of one unit: NT8 token tiles x 4 k16 steps; X[t][h] = the lane's two 16-byte x words of token tile t.
template <int NT8>
__device__ __forceinline__ void unit_mma(float (&acc)[NT8][4], const uint32_t (&A)[16], const uint4 (&X)[NT8][2]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t af[4] = {A[4 * j], A[4 * j + 1], A[4 * j + 2], A[4 * j + 3]};
#pragma unroll
    for (int t = 0; t < NT8; ++t)
      mma16816(acc[t], af, u4c(X[t][j >> 1], 2 * (j & 1)), u4c(X[t][j >> 1], 2 * (j & 1) + 1));
  }
}
// red 2: this rank's receive mbarrier (expects the S - 1 peers' partials of its units), then the relaxed cluster
// arrive that the epilogue's wait pairs with (every rank's mbarrier is initialized before any peer pushes).
__device__ __forceinline__ void rd_red_init(const RdArgs& a, int rank, uint32_t bar) {
  if (a.red == 2) {
    if (threadIdx.x == 0) {
      const int U = a.m * a.rows4;
      const int uown = (U - rank + a.S - 1) >> a.log2S;
      mbar_init(bar, 1);
      fence_barrier_init();
      mbar_expect_tx(bar, static_cast<uint32_t>((a.S - 1) * uown * 16));
    }
    cluster_arrive_relaxed();
  }
}
// The family's epilogue: acc (lane (g, t4): rows 16 wr + g (+ 8) of the CTA's RB rows, tokens 8 t + 2 t4 (+ 1)) of K
// part wk -> ps[wk][token][RB + 4] (tokens < m) in sm + ps_off; the in-CTA sum of 4-row units over the WK parts; S > 1
// the cluster reduce-scatter (red 2, the rs area / mbarrier `bar` of the owner) or pull (red 1); 8-byte BF16 stores.
template <int NT8, bool STAMPS>
__device__ __forceinline__ void rd_epilogue(const RdArgs& a, const float (&acc)[NT8][4], unsigned char* sm, int b,
                                            int rank, int wr, int wk, int lane, uint32_t bar) {
  constexpr int NTOK = 8 * NT8;
  const int tid = threadIdx.x;
  float* ps = reinterpret_cast<float*>(sm + a.ps_off);
  const int rbp = a.rb + 4;
  {
    const int g = lane >> 2, t4 = lane & 3;
    const int row = wr * 16 + g;
#pragma unroll
    for (int t = 0; t < NT8; ++t) {
      const int n = 8 * t + 2 * t4;
      float* p = ps + static_cast<size_t>(wk * NTOK + n) * rbp + row;
      if (n < a.m) {
        p[0] = acc[t][0];
        p[8] = acc[t][2];
      }
      if (n + 1 < a.m) {
        p[rbp] = acc[t][1];
        p[rbp + 8] = acc[t][3];
      }
    }
  }
  __syncthreads();
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 5] = gtimer();
  const int U = a.m * a.rows4;
  const int nth = static_cast<int>(blockDim.x);
  const int row0 = (b >> a.log2S) * a.rb;
  float4* rs = reinterpret_cast<float4*>(sm + a.rs_off);
  // in-CTA sum of a 4-row unit uu (token n, rows 4 q4 .. 4 q4 + 3) over the WK parts
  auto unit_sum = [&](int uu, int& n, int& q4) {
    n = static_cast<int>(__umulhi(static_cast<uint32_t>(uu), a.magic_r4));
    q4 = uu - n * a.rows4;
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < a.wk; ++k) {
      const float4 v = lds_f4(su32(ps + static_cast<size_t>(k * NTOK + n) * rbp + 4 * q4));
      s4.x += v.x;
      s4.y += v.y;
      s4.z += v.z;
      s4.w += v.w;
    }
    return s4;
  };
  auto store4 = [&](int n, int q4, float4 s4) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(s4.x, s4.y), hi = __floats2bfloat162_rn(s4.z, s4.w);
    uint2 pk;
    pk.x = *reinterpret_cast<const uint32_t*>(&lo);
    pk.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(a.out + static_cast<size_t>(n) * a.ldo + row0 + 4 * q4) = pk;
  };
  if (a.S == 1) {
#pragma unroll 1
    for (int uu = tid; uu < U; uu += nth) {
      int n, q4;
      const float4 s4 = unit_sum(uu, n, q4);
      store4(n, q4, s4);
    }
  } else if (a.red == 2) {
    // reduce-scatter: unit uu belongs to rank uu & (S - 1), slot uu >> log2S of its receive area rs[src rank][slot]
    cluster_wait();  // every rank's mbarrier is initialized (its arrive came right after the init)
#pragma unroll 1
    for (int uu = tid; uu < U; uu += nth) {
      int n, q4;
      const float4 s4 = unit_sum(uu, n, q4);
      const int own = uu & (a.S - 1), slot = uu >> a.log2S;
      const uint32_t dst = su32(rs + rank * a.uown_max + slot);
      if (own == rank) {
        rs[rank * a.uown_max + slot] = s4;
      } else {
        st_async_f4(mapa(dst, own), s4, mapa(bar, own));
      }
    }
    __syncthreads();                       // this rank's own partials (plain stores) are visible
    mbar_wait_cluster(bar, 0u, a.err, 3);  // the S - 1 peers' partials of this rank's units have landed
#pragma unroll 1
    for (int uu = rank + a.S * tid; uu < U; uu += a.S * nth) {
      const int slot = uu >> a.log2S;
      float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r = 0; r < a.S; ++r) {
        const float4 v = rs[r * a.uown_max + slot];
        s4.x += v.x;
        s4.y += v.y;
        s4.z += v.z;
        s4.w += v.w;
      }
      const int n = static_cast<int>(__umulhi(static_cast<uint32_t>(uu), a.magic_r4));
      store4(n, uu - n * a.rows4, s4);
    }
  } else {
    // pull: every rank's CTA sums in shared memory, then rank r reads units r, r + S, .. from all S ranks (DSMEM)
#pragma unroll 1
    for (int uu = tid; uu < U; uu += nth) {
      int n, q4;
      rs[uu] = unit_sum(uu, n, q4);
    }
    cluster_arrive();
    cluster_wait();
#pragma unroll 1
    for (int uu = rank + a.S * tid; uu < U; uu += a.S * nth) {
      float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r = 0; r < a.S; ++r) {
        const float4 v = ld_dsmem_f4(mapa(su32(rs + uu), r));
        s4.x += v.x;
        s4.y += v.y;
        s4.z += v.z;
        s4.w += v.w;
      }
      const int n = static_cast<int>(__umulhi(static_cast<uint32_t>(uu), a.magic_r4));
      store4(n, uu - n * a.rows4, s4);
    }
    cluster_arrive_relaxed();
    cluster_wait();
  }
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 6] = gtimer();
}

// ---- rd_kernel: weights straight from global memory into each lane's mma A registers (ST units in flight per warp,
// no shared-memory staging, no barriers in the K loop). x per lane, loaded at the top of each unit (XL1: L1-allocating).
// MODE 0 production, 1 stream only (loads consumed by XOR, no decode / mma), 2 compute only (no weight loads), 3
// production with %globaltimer stamps.
constexpr int rd_max_threads(int nt8, int fmt, int st) { return (nt8 == 1 && !(fmt && st == 2)) ? 1024 : 512; }

template <int NT8, int FMT, int ST, int MODE, bool XL1>
__global__ void __launch_bounds__(rd_max_threads(NT8, FMT, ST), 1) rd_kernel(const __grid_constant__ RdArgs a) {
  constexpr int LINES = FMT ? 3 : 4;
  constexpr bool STAMPS = MODE == 3;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x;
  unsigned long long t_entry = 0;
  if constexpr (STAMPS) t_entry = gtimer();
  const int gw = b * a.nw + w;
  const uint4* wp = a.w + gw * a.wstride + lane;
  const uint64_t pol = policy_evict_first();
  // ---- the first ST units of weights, first thing (they do not depend on x: before the PDL wait)
  uint4 R[ST][LINES];
#pragma unroll
  for (int i = 0; i < ST; ++i)
#pragma unroll
    for (int v = 0; v < LINES; ++v)
      R[i][v] = MODE == 2 ? make_uint4(static_cast<uint32_t>(i * 977 + v), static_cast<uint32_t>(lane), static_cast<uint32_t>(gw), 0x3F803F80u)
                          : ldg_w(wp + i * a.ustride + 32 * v, pol);
  if constexpr (STAMPS)
    if (tid == 0) {
      a.stamps[8 * b] = t_entry;
      a.stamps[8 * b + 1] = gtimer();
    }
  uint32_t my_esc = 0xFFFFFFFFu;
  if constexpr (FMT) my_esc = a.esc[gw * 32 + lane];
  const uint32_t bar = su32(smem + a.bar_off);
  const int rank = b & (a.S - 1);
  rd_red_init(a, rank, bar);
  pdl_trigger();
  pdl_wait();
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 2] = gtimer();
  // ---- x: lane (g, t) reads tokens 8 i + g, its two 16-byte words of each unit (K order: see the family comment)
  const int wr = w & ((1 << a.log2wr) - 1), wk = w >> a.log2wr;
  const int g = lane >> 2, t4 = lane & 3;
  const int xo = a.kperm ? 8 * t4 : 16 * t4, xd = a.kperm ? 32 : 8;
  const int kbase = ((rank * a.wk + wk) * a.ku) * 64 + xo;
  const __nv_bfloat16* xp[NT8];
  bool xv[NT8];
#pragma unroll
  for (int i = 0; i < NT8; ++i) {
    const int n = 8 * i + g;
    xv[i] = n < a.m;
    xp[i] = a.x + static_cast<size_t>(xv[i] ? n : 0) * a.ldx + kbase;
  }
  float acc[NT8][4];
#pragma unroll
  for (int i = 0; i < NT8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t sink = 0;
  int pi = 0;
  uint32_t pend = FMT ? __shfl_sync(0xffffffffu, my_esc, 0) : 0xFFFFFFFFu;
  const uint4* wnext = wp + ST * a.ustride;  // the next unit to load (running pointer)
  uint4 X[NT8][2];
#pragma unroll
  for (int t = 0; t < NT8; ++t) X[t][0] = X[t][1] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
  for (int u0 = 0; u0 < a.ku; u0 += ST) {
#pragma unroll
    for (int i = 0; i < ST; ++i) {
      const int u = u0 + i;
      if constexpr (MODE != 1) {
#pragma unroll
        for (int t = 0; t < NT8; ++t) {
          ldx_if<XL1>(X[t][0], xp[t], xv[t]);
          ldx_if<XL1>(X[t][1], xp[t] + xd, xv[t]);
          xp[t] += 64;
        }
      }
      uint32_t A[16];
      if constexpr (MODE == 1) {
#pragma unroll
        for (int v = 0; v < LINES; ++v) sink ^= u4x(R[i][v]);
      } else if constexpr (FMT) {
        unit_decode(R[i][0], R[i][1], R[i][2], a.b2x4, A);
      }
      if constexpr (STAMPS)
        if (u == 0 && tid == 0) a.stamps[8 * b + 3] = gtimer_after(R[0][0].x);
      // 12-bit: the decoded registers are free now, so they take unit u + ST before the MMAs (the BF16 twin reloads
      // after its MMAs, which read the loaded registers directly)
      if (FMT && u + ST < a.ku) {
#pragma unroll
        for (int v = 0; v < LINES; ++v)
          R[i][v] = MODE == 2 ? make_uint4(R[i][v].x ^ static_cast<uint32_t>(u), R[i][v].y, R[i][v].z, R[i][v].w)
                              : ldg_w(wnext + 32 * v, pol);
        wnext += a.ustride;
      }
      if constexpr (MODE != 1) {
        if constexpr (FMT) {
          esc_apply(A, pend, pi, my_esc, static_cast<uint32_t>(u), lane);
          unit_mma<NT8>(acc, A, X);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t af[4] = {R[i][j].x, R[i][j].y, R[i][j].z, R[i][j].w};
#pragma unroll
            for (int t = 0; t < NT8; ++t)
              mma16816(acc[t], af, u4c(X[t][j >> 1], 2 * (j & 1)), u4c(X[t][j >> 1], 2 * (j & 1) + 1));
          }
        }
      }
      if (!FMT && u + ST < a.ku) {
#pragma unroll
        for (int v = 0; v < LINES; ++v)
          R[i][v] = MODE == 2 ? make_uint4(R[i][v].x ^ static_cast<uint32_t>(u), R[i][v].y, R[i][v].z, R[i][v].w)
                              : ldg_w(wnext + 32 * v, pol);
        wnext += a.ustride;
      }
    }
  }
  if constexpr (MODE == 1)
    if (sink == 0x9E3779B9u && a.m < 0) a.err[1] = static_cast<int>(sink);  // keeps the loads alive
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 4] = gtimer();
  rd_epilogue<NT8, STAMPS>(a, acc, smem, b, rank, wr, wk, lane, bar);
}

// ---- rdx_kernel: 12-bit units through a per-warp cp.async ring of RING (compile-time) slots in shared memory (lane l
// copies its own 16-byte words of unit u into slot u % RING at (slot * 3 + v) * 512 + 16 l of the warp's area, one
// commit group per unit; the first RING units are requested before the PDL wait), x per lane in registers XLEAD steps
// ahead (2: two register sets, the next-but-one step's loads issued right after the slot refill; 1: loaded at the top of
// each step, before the weight wait). The loop body is unrolled max(RING, XLEAD) ways, so slots, x register sets and
// wait depths are compile-time constants. Per step: wait for unit u, LDS its three words, decode, refill the slot with
// unit u + RING, take x, request x of step u + XLEAD, escapes, MMAs. Epilogue as rd_kernel. MODE 0 production, 1 stream
// only, 2 compute only (no weight copies), 3 stamps, 4 x only (no weights, decode or mma), 5 stream + x (no decode, mma).
template <int NT8, int RING, int XLEAD, bool XL1, int MODE>
__global__ void __launch_bounds__(256, 2) rdx_kernel(const __grid_constant__ RdArgs a) {
  static_assert((RING == 1 || RING == 2) && (XLEAD == 1 || XLEAD == 2), "rdx: RING and XLEAD are 1 or 2");
  constexpr bool STAMPS = MODE == 3;
  constexpr bool WLD = MODE != 2 && MODE != 4;               // weight copies
  constexpr bool XLD = MODE != 1;                            // x loads
  constexpr bool CMP = MODE == 0 || MODE == 2 || MODE == 3;  // decode and mma
  constexpr int UNR = RING > XLEAD ? RING : XLEAD;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x;
  unsigned long long t_entry = 0;
  if constexpr (STAMPS) t_entry = gtimer();
  const int gw = b * a.nw + w;
  const uint4* wp = a.w + gw * a.wstride + lane;
  const uint32_t ring = su32(smem) + static_cast<uint32_t>(a.ring_off + w * RING * 1536 + lane * 16);
#pragma unroll
  for (int i = 0; i < RING; ++i) {
    if (WLD && i < a.ku) {
#pragma unroll
      for (int v = 0; v < 3; ++v)
        cp_async16(ring + static_cast<uint32_t>((i * 3 + v) * 512), wp + i * a.ustride + 32 * v, 16u);
    }
    cp_commit();
  }
  if constexpr (STAMPS)
    if (tid == 0) {
      a.stamps[8 * b] = t_entry;
      a.stamps[8 * b + 1] = gtimer();
    }
  const uint32_t my_esc = a.esc[gw * 32 + lane];
  const uint32_t bar = su32(smem + a.bar_off);
  const int rank = b & (a.S - 1);
  rd_red_init(a, rank, bar);
  pdl_trigger();
  pdl_wait();
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 2] = gtimer();
  const int wr = w & ((1 << a.log2wr) - 1), wk = w >> a.log2wr;
  const int g = lane >> 2, t4 = lane & 3;
  const int xo = a.kperm ? 8 * t4 : 16 * t4, xd = a.kperm ? 32 : 8;
  const int kbase = ((rank * a.wk + wk) * a.ku) * 64 + xo;
  const __nv_bfloat16* xq[NT8];  // the next x step to request
  bool xv[NT8];
#pragma unroll
  for (int i = 0; i < NT8; ++i) {
    const int n = 8 * i + g;
    xv[i] = n < a.m;
    xq[i] = a.x + static_cast<size_t>(xv[i] ? n : 0) * a.ldx + kbase;
  }
  float acc[NT8][4];
#pragma unroll
  for (int i = 0; i < NT8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  int pi = 0;
  uint32_t pend = __shfl_sync(0xffffffffu, my_esc, 0);
  uint32_t sink = 0;
  uint4 XR[XLEAD][NT8][2];
#pragma unroll
  for (int s = 0; s < XLEAD; ++s)
#pragma unroll
    for (int t = 0; t < NT8; ++t) XR[s][t][0] = XR[s][t][1] = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (XLEAD == 2 && XLD) {
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int t = 0; t < NT8; ++t) {
        const bool p = xv[t] && s < a.ku;
        ldx_if<XL1>(XR[s][t][0], xq[t], p);
        ldx_if<XL1>(XR[s][t][1], xq[t] + xd, p);
        xq[t] += 64;
      }
  }
  const uint4* wnext = wp + RING * a.ustride;
#pragma unroll 1
  for (int u0 = 0; u0 < a.ku; u0 += UNR) {
#pragma unroll
    for (int i = 0; i < UNR; ++i) {
      const int u = u0 + i;
      const int s = RING == 1 ? 0 : i;   // compile-time slot
      const int xs = XLEAD == 1 ? 0 : i;  // compile-time x register set
      if constexpr (XLEAD == 1 && XLD) {
#pragma unroll
        for (int t = 0; t < NT8; ++t) {
          ldx_if<XL1>(XR[0][t][0], xq[t], xv[t]);
          ldx_if<XL1>(XR[0][t][1], xq[t] + xd, xv[t]);
          xq[t] += 64;
        }
      }
      cp_wait<RING - 1>();  // this lane's copies of unit u have landed
      const uint32_t sb = ring + static_cast<uint32_t>(s * 1536);
      uint4 R[3];
#pragma unroll
      for (int v = 0; v < 3; ++v)
        R[v] = WLD ? lds128(sb + static_cast<uint32_t>(v * 512))
                   : make_uint4(static_cast<uint32_t>(u * 977 + v), static_cast<uint32_t>(lane), static_cast<uint32_t>(w), 0x3F803F80u);
      if constexpr (STAMPS)
        if (u == 0 && tid == 0) a.stamps[8 * b + 3] = gtimer_after(R[0].x);
      uint32_t A[16];
      if constexpr (CMP) {
        unit_decode(R[0], R[1], R[2], a.b2x4, A);
      } else {
        sink ^= u4x(R[0]) ^ u4x(R[1]) ^ u4x(R[2]);
      }
      // the slot's words are consumed: refill it with unit u + RING (an empty group keeps the group count uniform)
      if (WLD && u + RING < a.ku) {
#pragma unroll
        for (int v = 0; v < 3; ++v) cp_async16(sb + static_cast<uint32_t>(v * 512), wnext + 32 * v, 16u);
      }
      wnext += a.ustride;
      cp_commit();
      uint4 BX[NT8][2];
#pragma unroll
      for (int t = 0; t < NT8; ++t) {
        BX[t][0] = XR[xs][t][0];
        BX[t][1] = XR[xs][t][1];
      }
      if constexpr (XLEAD == 2 && XLD) {
#pragma unroll
        for (int t = 0; t < NT8; ++t) {
          const bool p = xv[t] && u + 2 < a.ku;
          ldx_if<XL1>(XR[xs][t][0], xq[t], p);
          ldx_if<XL1>(XR[xs][t][1], xq[t] + xd, p);
          xq[t] += 64;
        }
      }
      asm volatile("" ::: "memory");  // order point: the step's requests stay above its MMAs
      if constexpr (CMP) {
        esc_apply(A, pend, pi, my_esc, static_cast<uint32_t>(u), lane);
        unit_mma<NT8>(acc, A, BX);
      } else if constexpr (XLD) {
#pragma unroll
        for (int t = 0; t < NT8; ++t) sink ^= u4x(BX[t][0]) ^ u4x(BX[t][1]);
      }
    }
  }
  cp_wait<0>();
  if constexpr (!CMP)
    if (sink == 0x9E3779B9u && a.m < 0) a.err[1] = static_cast<int>(sink);  // keeps the loads alive
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 4] = gtimer();
  rd_epilogue<NT8, STAMPS>(a, acc, smem, b, rank, wr, wk, lane, bar);
}

// ---- rds_kernel: rdx with one x tile per K group and step in shared memory, shared by the group's WR (2 or 4) row
// warps. Every warp copies 1 / WR of each tile (NTOK tokens x 64 K: 16-byte piece p of token n at n * 128 + ((p ^ 4 (n &
// 1)) << 4), conflict-free for the sector K order, kperm 1) with cp.async (XCA: L1-allocating .ca, else .cg) in the same
// commit group as its weight refill; a named barrier per K group and step publishes the tile (and proves every warp of
// the group is done with the slot the step refills). x is two steps ahead in three slots per group, weights two slots
// per warp; the body is unrolled two ways (weight slot and wait depth compile-time, x slot a rotating index).
template <int NT8, bool XCA, int MODE>
__global__ void __launch_bounds__(256, 2) rds_kernel(const __grid_constant__ RdArgs a) {
  constexpr int NTOK = 8 * NT8;
  constexpr uint32_t XSLOT = NTOK * 128;
  constexpr bool STAMPS = MODE == 3;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x;
  unsigned long long t_entry = 0;
  if constexpr (STAMPS) t_entry = gtimer();
  const int gw = b * a.nw + w;
  const uint4* wp = a.w + gw * a.wstride + lane;
  const uint32_t ring = su32(smem) + static_cast<uint32_t>(a.ring_off + w * 3072 + lane * 16);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (i < a.ku) {
#pragma unroll
      for (int v = 0; v < 3; ++v)
        cp_async16(ring + static_cast<uint32_t>((i * 3 + v) * 512), wp + i * a.ustride + 32 * v, 16u);
    }
    cp_commit();
  }
  if constexpr (STAMPS)
    if (tid == 0) {
      a.stamps[8 * b] = t_entry;
      a.stamps[8 * b + 1] = gtimer();
    }
  const uint32_t my_esc = a.esc[gw * 32 + lane];
  const uint32_t bar = su32(smem + a.bar_off);
  const int rank = b & (a.S - 1);
  rd_red_init(a, rank, bar);
  pdl_trigger();
  pdl_wait();
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 2] = gtimer();
  const int WR = 1 << a.log2wr;
  const int wr = w & (WR - 1), wk = w >> a.log2wr;
  const int g = lane >> 2, t4 = lane & 3;
  const uint32_t xs0 = su32(smem) + static_cast<uint32_t>(a.xs_off) + static_cast<uint32_t>(wk * 3) * XSLOT;
  const __nv_bfloat16* xg = a.x + ((rank * a.wk + wk) * a.ku) * 64;  // the group's first K column
  // this lane's share of a tile: chunks c = 32 (wr + WR i) + lane (token c >> 3, piece c & 7), i < NTOK / (4 WR)
  const int cpl = (NTOK / 4) >> a.log2wr;
  int xsrc[4];
  uint32_t xdst[4], xbytes[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = 32 * (wr + WR * i) + lane;
    const int n = c >> 3, p = c & 7;
    const bool real = i < cpl && n < a.m;  // tokens >= m: zero fill (no global read)
    xsrc[i] = real ? n * static_cast<int>(a.ldx) + 8 * p : 0;
    xbytes[i] = real ? 16u : 0u;
    xdst[i] = static_cast<uint32_t>(n * 128 + ((p ^ ((n & 1) << 2)) << 4));
  }
  auto issue_x = [&](int step, uint32_t slot) {
    const __nv_bfloat16* src = xg + step * 64;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < cpl) {
        if constexpr (XCA)
          cp_async16_ca(slot + xdst[i], src + xsrc[i], xbytes[i]);
        else
          cp_async16(slot + xdst[i], src + xsrc[i], xbytes[i]);
      }
  };
  issue_x(0, xs0);
  cp_commit();
  if (1 < a.ku) issue_x(1, xs0 + XSLOT);
  cp_commit();
  // B fragments of lane (g, t4): token 8 t + g, pieces t4 and 4 + t4
  const uint32_t bo0 = static_cast<uint32_t>(g * 128 + ((t4 ^ ((g & 1) << 2)) << 4));
  const uint32_t bo1 = static_cast<uint32_t>(g * 128 + (((4 + t4) ^ ((g & 1) << 2)) << 4));
  float acc[NT8][4];
#pragma unroll
  for (int i = 0; i < NT8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  int pi = 0;
  uint32_t pend = __shfl_sync(0xffffffffu, my_esc, 0);
  const uint4* wnext = wp + 2 * a.ustride;
  int xr = 0;  // x slot of step u
#pragma unroll 1
  for (int u0 = 0; u0 < a.ku; u0 += 2) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int u = u0 + i;
      cp_wait<1>();                    // this lane's weights of unit u and x share of step u have landed
      bar_named(1 + wk, 32 * WR);      // the group's tile of step u is complete; slot (u + 2) % 3 is free
      const uint32_t sb = ring + static_cast<uint32_t>(i * 1536);
      uint4 R[3];
#pragma unroll
      for (int v = 0; v < 3; ++v) R[v] = lds128(sb + static_cast<uint32_t>(v * 512));
      if constexpr (STAMPS)
        if (u == 0 && tid == 0) a.stamps[8 * b + 3] = gtimer_after(R[0].x);
      uint32_t A[16];
      unit_decode(R[0], R[1], R[2], a.b2x4, A);
      if (u + 2 < a.ku) {
#pragma unroll
        for (int v = 0; v < 3; ++v) cp_async16(sb + static_cast<uint32_t>(v * 512), wnext + 32 * v, 16u);
        issue_x(u + 2, xs0 + static_cast<uint32_t>(xr == 0 ? 2 : xr - 1) * XSLOT);
      }
      wnext += a.ustride;
      cp_commit();
      const uint32_t xb = xs0 + static_cast<uint32_t>(xr) * XSLOT;
      uint4 BX[NT8][2];
#pragma unroll
      for (int t = 0; t < NT8; ++t) {
        BX[t][0] = lds128(xb + 1024u * t + bo0);
        BX[t][1] = lds128(xb + 1024u * t + bo1);
      }
      esc_apply(A, pend, pi, my_esc, static_cast<uint32_t>(u), lane);
      unit_mma<NT8>(acc, A, BX);
      xr = xr == 2 ? 0 : xr + 1;
    }
  }
  cp_wait<0>();
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 4] = gtimer();
  rd_epilogue<NT8, STAMPS>(a, acc, smem, b, rank, wr, wk, lane, bar);
}

// ---- rdw_kernel: 12-bit weights straight into register-A wgmma m64nNTOKk16. CTA = 64 rows x its K range (K / S),
// NWG = blockDim / 128 warpgroups along K (warpgroup wg = K part wk; its warp wq decodes rows 16 wq .. 16 wq + 15 into
// the A fragments, the mma.m16n8k16 layout; the pack's K order is natural, kperm 2). Each lane keeps a WD-deep register
// ring of raw units (the first WD loaded before the PDL wait); x comes by TMA (one elected thread per warpgroup, 128-byte
// swizzle, L2 evict-last, a WD-stage ring of NTOK x 64 tiles per warpgroup on mbarriers; tokens >= m are the tensor
// map's zero fill). Per unit: decode, reload the registers with unit u + WD, escapes, wait for x stage u % WD, 4 wgmma,
// wait for them, warpgroup barrier (every warp is done with the stage), refill the stage with x of unit u + WD.
// Epilogue as rd_kernel (ps[warpgroup]). Shared memory is aligned to 1024 B in the kernel (the host adds 1 KB).
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void tma_x(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], "
      "[%4], %5;\n" ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
// K-major shared-memory matrix descriptor with the 128-byte swizzle (atoms of 8 rows x 128 B, 1024-byte aligned, SBO
// 1024 B; LBO unused); a k16 step inside the 128-byte row adds 32 B to the start address (2 in the encoded field).
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void wg_mma(float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
      "%13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
        "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));
}
__device__ __forceinline__ void wg_mma(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, "
      "p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));
}

template <int NTOK, int WD, int MODE>
__global__ void __launch_bounds__(512, 1) rdw_kernel(const __grid_constant__ RdArgs a, const __grid_constant__ CUtensorMap tm) {
  static_assert((NTOK == 16 || NTOK == 32) && (WD == 2 || WD == 4), "rdw: NTOK 16 / 32, WD 2 / 4");
  constexpr int NT8 = NTOK / 8;
  constexpr uint32_t XST = NTOK * 128;  // bytes of one x stage
  constexpr bool STAMPS = MODE == 3;
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x;
  unsigned long long t_entry = 0;
  if constexpr (STAMPS) t_entry = gtimer();
  const int gw = b * a.nw + w;
  const uint4* wp = a.w + gw * a.wstride + lane;
  const uint64_t pol = policy_evict_first();
  uint4 R[WD][3];
#pragma unroll
  for (int i = 0; i < WD; ++i)
#pragma unroll
    for (int v = 0; v < 3; ++v) R[i][v] = ldg_w(wp + i * a.ustride + 32 * v, pol);  // KU >= WD (host check)
  if constexpr (STAMPS)
    if (tid == 0) {
      a.stamps[8 * b] = t_entry;
      a.stamps[8 * b + 1] = gtimer();
    }
  const uint32_t my_esc = a.esc[gw * 32 + lane];
  const uint32_t raw = su32(smem);
  const uint32_t abase = (raw + 1023u) & ~1023u;
  unsigned char* sm = smem + (abase - raw);
  const uint32_t bar = abase + static_cast<uint32_t>(a.bar_off);  // red barrier (8 B), then full[NWG][WD]
  const int rank = b & (a.S - 1);
  const int wg = w >> 2, wq = w & 3;
  const uint32_t full0 = bar + 8u + 8u * static_cast<uint32_t>(wg * WD);
  const uint32_t st0 = abase + static_cast<uint32_t>(a.xs_off) + static_cast<uint32_t>(wg * WD) * XST;
  const bool lead = (tid & 127) == 0;
  if (lead) {
#pragma unroll
    for (int s = 0; s < WD; ++s) mbar_init(full0 + 8u * s, 1);
    fence_barrier_init();
  }
  rd_red_init(a, rank, bar);
  __syncthreads();  // the stage barriers are initialized before anyone waits on them
  pdl_trigger();
  pdl_wait();
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 2] = gtimer();
  const int kx = ((rank * a.wk + wg) * a.ku) * 64;  // this warpgroup's first K column
  const uint64_t polx = policy_evict_last();
  if (lead) {
#pragma unroll
    for (int s = 0; s < WD; ++s) {
      mbar_expect_tx(full0 + 8u * s, XST);
      tma_x(st0 + s * XST, &tm, kx + 64 * s, 0, full0 + 8u * s, polx);
    }
  }
  float d[NTOK / 2];
#pragma unroll
  for (int i = 0; i < NTOK / 2; ++i) d[i] = 0.f;
  int pi = 0;
  uint32_t pend = __shfl_sync(0xffffffffu, my_esc, 0);
  const uint4* wnext = wp + WD * a.ustride;
  const uint64_t dsc0 = wg_desc(st0);
  uint32_t ph = 0;
#pragma unroll 1
  for (int u0 = 0; u0 < a.ku; u0 += WD) {
#pragma unroll
    for (int i = 0; i < WD; ++i) {
      const int u = u0 + i;
      uint32_t A[16];
      unit_decode(R[i][0], R[i][1], R[i][2], a.b2x4, A);
      if (u + WD < a.ku) {
#pragma unroll
        for (int v = 0; v < 3; ++v) R[i][v] = ldg_w(wnext + 32 * v, pol);
      }
      wnext += a.ustride;
      esc_apply(A, pend, pi, my_esc, static_cast<uint32_t>(u), lane);
      mbar_wait(full0 + 8u * i, ph, a.err, 4);  // x of unit u has landed in stage i
      if constexpr (STAMPS)
        if (u == 0 && tid == 0) a.stamps[8 * b + 3] = gtimer();
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j)
        wg_mma(d, A[4 * j], A[4 * j + 1], A[4 * j + 2], A[4 * j + 3], dsc0 + static_cast<uint64_t>(((i * XST) >> 4) + 2 * j));
      wg_commit();
      wg_wait0();
      bar_named(1 + wg, 128);  // all four warps' wgmma are done with stage i (and their A registers)
      if (lead && u + WD < a.ku) {
        mbar_expect_tx(full0 + 8u * i, XST);
        tma_x(st0 + i * XST, &tm, kx + 64 * (u + WD), 0, full0 + 8u * i, polx);
      }
    }
    ph ^= 1u;
  }
  if constexpr (STAMPS)
    if (tid == 0) a.stamps[8 * b + 4] = gtimer();
  float acc[NT8][4];
#pragma unroll
  for (int t = 0; t < NT8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[t][e] = d[4 * t + e];
  rd_epilogue<NT8, STAMPS>(a, acc, sm, b, rank, wq, wg, lane, bar);
}

// ---- pc2_poke_kernel: the L1 race test's producer. It lets its dependent grid launch at once (PDL trigger first),
// spins spin_ns, then writes x[i] (i < n) = a finite BF16 pattern of (seed, i): the consumer launched behind it with PDL
// is resident and waiting while its input changes, and must read the new values.
__global__ void pc2_poke_kernel(uint16_t* x, long long n, uint32_t seed, unsigned long long spin_ns) {
  pdl_trigger();
  if (spin_ns) {
    const unsigned long long t0 = gtimer();
    while (gtimer() - t0 < spin_ns) {
    }
  }
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    x[i] = static_cast<uint16_t>((h & 0x8000u) | ((126u + ((h >> 7) & 1u)) << 7) | (h & 0x7Fu));
  }
}

// ================================================================================================================
// rt_kernel: the FP32 router GEMV for up to MT <= 8 tokens: out[t][row] = sum_k W[row][k] x[t][k] with the exact FP32
// weights (no hi / lo split) and FP32 FMA accumulation. One CTA per weight row (256 threads): each thread's 16-byte
// weight loads (K / 1024 of them) are issued first thing, before the PDL wait (the whole matrix is in flight at once);
// x (BF16) is read after the wait; per-thread partials -> warp shuffles -> shared memory across the 8 warps (fixed
// order, deterministic) -> FP32 store.
struct RtArgs {
  const float* w;            // [N, K] FP32
  const __nv_bfloat16* x;    // [m, K]
  float* out;                // [m, N]
  long long ldx, ldo;
  int m, k;
};

template <int MT>
__global__ void __launch_bounds__(256) rt_kernel(const __grid_constant__ RtArgs a) {
  constexpr int MAXV = 8;  // K <= 8192
  __shared__ float red[8][MT];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int row = blockIdx.x;
  const int nv = a.k >> 10;  // float4 loads per thread
  const uint4* wr = reinterpret_cast<const uint4*>(a.w + static_cast<size_t>(row) * a.k) + tid;
  const uint64_t pol = policy_evict_first();
  uint4 wv[MAXV];
#pragma unroll
  for (int i = 0; i < MAXV; ++i)
    if (i < nv) wv[i] = ldg_w(wr + 256 * i, pol);
  pdl_trigger();
  pdl_wait();
  float acc[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) acc[t] = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    if (i >= nv) break;
    const int kk = (tid + 256 * i) * 4;
    const float w0 = __uint_as_float(wv[i].x), w1 = __uint_as_float(wv[i].y), w2 = __uint_as_float(wv[i].z),
                w3 = __uint_as_float(wv[i].w);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      if (t < a.m) {
        uint2 xv;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n" : "=r"(xv.x), "=r"(xv.y)
                     : "l"(a.x + static_cast<size_t>(t) * a.ldx + kk) : "memory");
        acc[t] = fmaf(w0, bf16_bits_to_f32(xv.x & 0xFFFFu), acc[t]);
        acc[t] = fmaf(w1, bf16_bits_to_f32(xv.x >> 16), acc[t]);
        acc[t] = fmaf(w2, bf16_bits_to_f32(xv.y & 0xFFFFu), acc[t]);
        acc[t] = fmaf(w3, bf16_bits_to_f32(xv.y >> 16), acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    float v = acc[t];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[warp][t] = v;
  }
  __syncthreads();
  if (tid < MT && tid < a.m) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) v += red[i][tid];
    a.out[static_cast<size_t>(tid) * a.ldo + row] = v;
  }
}

}  // namespace pc2
"""

_PC2_HOST = r"""
// ---- okc_pc2 launchers (torch-free: this translation unit includes only the CUDA runtime, so nvcc compiles it fast;
// the torch-facing wrappers are in _PC2_CPP). One launch per call: cluster dims for S > 1, PDL when asked.
namespace pc2 {

constexpr int SMEM_MAX = 232448;
using Kernel = void (*)(const Args);

inline int nt8_of(int m, int raw) { return raw ? (m <= 8 ? 1 : 4) : (m <= 8 ? 1 : (m <= 16 ? 2 : 4)); }

inline Kernel select(int nt8, int rgw, int raw) {
  if (raw) return nt8 <= 1 ? pc2_kernel<1, 1, true> : pc2_kernel<4, 1, true>;
  if (nt8 <= 1) return rgw == 2 ? pc2_kernel<1, 2, false> : pc2_kernel<1, 1, false>;
  if (nt8 <= 2) return rgw == 2 ? pc2_kernel<2, 2, false> : pc2_kernel<2, 1, false>;
  return rgw == 2 ? pc2_kernel<4, 2, false> : pc2_kernel<4, 1, false>;
}

// cfg: [m, rb, kr, nrgw, nkp, kpf, nc, nch, ring, cb, S, mode, rgw, raw, b2x4, grid]
struct Cfg {
  int m, rb, kr, nrgw, nkp, kpf, nc, nch, ring, cb, S, mode, rgw, raw, grid, nt8, ntok;
  uint32_t b2x4;
  int x_off, esc_off, bar_off, smem;
};

// 0 if the configuration is valid, else a negative code (which check failed).
inline int parse(const long long* c, int nc_, Cfg& g) {
  if (nc_ != 16) return -1;
  g.m = static_cast<int>(c[0]);
  g.rb = static_cast<int>(c[1]);
  g.kr = static_cast<int>(c[2]);
  g.nrgw = static_cast<int>(c[3]);
  g.nkp = static_cast<int>(c[4]);
  g.kpf = static_cast<int>(c[5]);
  g.nc = static_cast<int>(c[6]);
  g.nch = static_cast<int>(c[7]);
  g.ring = static_cast<int>(c[8]);
  g.cb = static_cast<int>(c[9]);
  g.S = static_cast<int>(c[10]);
  g.mode = static_cast<int>(c[11]);
  g.rgw = static_cast<int>(c[12]);
  g.raw = static_cast<int>(c[13]);
  g.b2x4 = static_cast<uint32_t>(c[14] & 0xFFFFFFFFll);
  g.grid = static_cast<int>(c[15]);
  if (g.m < 1 || g.m > 32) return -2;
  if (g.rgw != 1 && g.rgw != 2) return -3;
  if (g.raw && g.rgw != 1) return -4;
  if (g.rb <= 0 || g.rb % 16 != 0 || g.rb / 16 != g.nrgw * g.rgw || g.rb > 65535) return -5;
  if (g.nc != g.nrgw * g.nkp || g.nc < 1 || g.nc > 10) return -6;
  if (g.kpf < 1 || (g.rgw * g.kpf) % 4 != 0) return -7;
  if (g.cb != g.nc * g.rgw * g.kpf * (g.raw ? 512 : 384)) return -8;
  if (g.nch < 1 || g.kr != g.nch * g.nkp * g.kpf * 16 || g.kr >= 65536) return -9;
  if (g.ring < 1 || g.ring > 32) return -10;
  if (g.S < 1 || g.S > 16 || (g.S & (g.S - 1)) != 0 || g.grid < 1 || g.grid % g.S != 0) return -11;
  if (g.mode < 0 || g.mode > 2) return -12;
  g.nt8 = nt8_of(g.m, g.raw);
  g.ntok = 8 * g.nt8;
  g.x_off = ((g.ring * g.cb + 127) / 128) * 128;
  g.esc_off = g.x_off + g.kr * g.ntok * 2;
  g.bar_off = g.esc_off + ESC_CAP * 8 + 16;
  g.smem = g.bar_off + 16 * g.ring;
  if (g.smem > SMEM_MAX) return -13;
  if (static_cast<long long>(g.nkp) * g.ntok * (g.rb + 4) * 4 > static_cast<long long>(g.ring) * g.cb) return -14;
  return 0;
}

inline int configure(Kernel k) {
  static const void* done[16] = {};
  static int nd = 0;
  for (int i = 0; i < nd; ++i)
    if (done[i] == reinterpret_cast<const void*>(k)) return 0;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) != cudaSuccess) {
    (void)cudaGetLastError();
    return -20;
  }
  if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) (void)cudaGetLastError();
  if (nd < 16) done[nd++] = reinterpret_cast<const void*>(k);
  return 0;
}

}  // namespace pc2

// Launch out = x @ W^T (see pc2_kernel). Returns 0 when launched, a negative code for an invalid configuration, or the
// CUDA error code of a refused launch. Nothing is allocated; the host never waits.
int pc2_launch_c(const void* w, const void* esc, const void* esc_ptr, const void* x, void* out, void* err,
                 void* stamps, long long ldx, long long ldo, const long long* cfg, int ncfg, double pval, int pdl,
                 void* stream) {
  pc2::Cfg g;
  const int pr = pc2::parse(cfg, ncfg, g);
  if (pr != 0) return pr;
  pc2::Kernel k = pc2::select(g.nt8, g.rgw, g.raw);
  const int cr = pc2::configure(k);
  if (cr != 0) return cr;
  pc2::Args a{};
  a.w = static_cast<const uint8_t*>(w);
  a.esc = static_cast<const int2*>(esc);
  a.esc_ptr = static_cast<const int*>(esc_ptr);
  a.x = static_cast<const __nv_bfloat16*>(x);
  a.out = static_cast<__nv_bfloat16*>(out);
  a.err = static_cast<int*>(err);
  a.stamps = static_cast<unsigned long long*>(stamps);
  a.ldx = ldx;
  a.ldo = ldo;
  a.cta_bytes = static_cast<long long>(g.nch) * g.cb;
  a.m = g.m;
  a.rb = g.rb;
  a.kr = g.kr;
  a.nkp = g.nkp;
  a.kpf = g.kpf;
  a.nc = g.nc;
  a.nch = g.nch;
  a.ring = g.ring;
  a.first = g.ring < g.nch ? g.ring : g.nch;
  a.cb = g.cb;
  a.S = g.S;
  a.log2S = 0;
  while ((1 << a.log2S) < g.S) ++a.log2S;
  a.mode = g.mode;
  a.x_off = g.x_off;
  a.esc_off = g.esc_off;
  a.bar_off = g.bar_off;
  a.rows4 = g.rb / 4;
  a.b2x4 = g.b2x4;
  a.magic_r4 = static_cast<uint32_t>(((1ull << 32) + static_cast<unsigned long long>(a.rows4) - 1) /
                                     static_cast<unsigned long long>(a.rows4));
  a.pval = static_cast<float>(pval);
  for (int i = 0; i < 12; ++i) a.wmap[i] = i < g.nc ? static_cast<uint32_t>((i % g.nrgw) | ((i / g.nrgw) << 8)) : 0u;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(g.grid));
  lc.blockDim = dim3(static_cast<unsigned>((g.nc + 1) * 32));
  lc.dynamicSmemBytes = static_cast<size_t>(g.smem);
  lc.stream = static_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (g.S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = static_cast<unsigned>(g.S);
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    ++na;
  }
  lc.attrs = na ? attr : nullptr;
  lc.numAttrs = static_cast<unsigned>(na);
  const cudaError_t e = cudaLaunchKernelEx(&lc, k, a);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return static_cast<int>(e);
  }
  return 0;
}

// CTAs of this configuration resident at once (clusters x S for S > 1, blocks per SM x SMs otherwise); negative if the
// configuration is invalid, 0 if it cannot launch.
long long pc2_resident_c(const long long* cfg, int ncfg) {
  pc2::Cfg g;
  const int pr = pc2::parse(cfg, ncfg, g);
  if (pr != 0) return pr;
  pc2::Kernel k = pc2::select(g.nt8, g.rgw, g.raw);
  if (pc2::configure(k) != 0) return 0;
  const int threads = (g.nc + 1) * 32;
  if (g.S <= 1) {
    int nb = 0, dev = 0, sms = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, threads, static_cast<size_t>(g.smem)) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return static_cast<long long>(nb) * sms;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(g.grid));
  lc.blockDim = dim3(static_cast<unsigned>(threads));
  lc.dynamicSmemBytes = static_cast<size_t>(g.smem);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = static_cast<unsigned>(g.S);
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  lc.attrs = attr;
  lc.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, k, &lc) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return static_cast<long long>(n) * g.S;
}

// [registers, local bytes, max threads per block, binary version, shared bytes] of the kernel serving cfg.
int pc2_attr_c(const long long* cfg, int ncfg, long long* out5) {
  pc2::Cfg g;
  const int pr = pc2::parse(cfg, ncfg, g);
  if (pr != 0) return pr;
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, pc2::select(g.nt8, g.rgw, g.raw)) != cudaSuccess) {
    (void)cudaGetLastError();
    return -30;
  }
  out5[0] = fa.numRegs;
  out5[1] = static_cast<long long>(fa.localSizeBytes);
  out5[2] = fa.maxThreadsPerBlock;
  out5[3] = fa.binaryVersion;
  out5[4] = g.smem;
  return 0;
}

// ---- the register-direct family's launchers (rd, rdx, rds, rdw). cfg (16 ints): [fam, m, wr, wk, ku, S, red, fmt,
// st, xlead, xm, mode, order, kperm, b2x4, grid]: fam 0 rd (st units in registers; xm 1: L1-allocating x loads), 1 rdx
// (st = RING weight slots, xlead 1 / 2; xm 0 / 1: .cg / L1-allocating x loads), 2 rds (x tiles in shared memory, kperm
// 1; xm 0 / 1: cp.async .cg / .ca), 3 rdw (wgmma, kperm 2: wr 4, wk = NWG warpgroups, st = WD register and x-stage
// depth); rdx / rds / rdw run 16 token columns up to m 16, else 32. rd_plan is plain C++ (the CPU tests compile it).
namespace pc2 {
// <rd-plan>
struct RdCfg {
  int fam, m, wr, wk, ku, S, red, fmt, st, xlead, xm, mode, order, kperm, grid;
  unsigned int b2x4;
  int nt8, ntok, nw, rb, log2wr, log2S, rows4, uown_max, threads;
  long long ustride, wstride;
  int ps_off, rs_off, bar_off, ring_off, xs_off, smem;
};
inline int ilog2(int v) {
  int l = 0;
  while ((1 << l) < v) ++l;
  return l;
}
inline int al16(int v) { return (v + 15) / 16 * 16; }
// 0 if the configuration is valid (and g filled in), else a negative code (which check failed).
inline int rd_plan(const long long* c, int ncfg, RdCfg& g) {
  if (ncfg != 16) return -1;
  g.fam = static_cast<int>(c[0]);
  g.m = static_cast<int>(c[1]);
  g.wr = static_cast<int>(c[2]);
  g.wk = static_cast<int>(c[3]);
  g.ku = static_cast<int>(c[4]);
  g.S = static_cast<int>(c[5]);
  g.red = static_cast<int>(c[6]);
  g.fmt = static_cast<int>(c[7]);
  g.st = static_cast<int>(c[8]);
  g.xlead = static_cast<int>(c[9]);
  g.xm = static_cast<int>(c[10]);
  g.mode = static_cast<int>(c[11]);
  g.order = static_cast<int>(c[12]);
  g.kperm = static_cast<int>(c[13]);
  g.b2x4 = static_cast<unsigned int>(c[14] & 0xFFFFFFFFll);
  g.grid = static_cast<int>(c[15]);
  if (g.fam < 0 || g.fam > 3) return -20;
  if (g.m < 1 || g.m > 32) return -2;
  if (g.wr < 1 || g.wr > 8 || (g.wr & (g.wr - 1)) != 0) return -3;
  if (g.S < 1 || g.S > 16 || (g.S & (g.S - 1)) != 0 || g.grid < 1 || g.grid % g.S != 0) return -4;
  if ((g.S == 1) != (g.red == 0) || g.red < 0 || g.red > 2) return -5;
  if (g.fmt != 0 && g.fmt != 1) return -6;
  if (g.ku < 1 || g.ku > 32767 || g.wk < 1) return -7;
  if (g.order != 0 && g.order != 1) return -8;
  if (g.kperm < 0 || g.kperm > 2 || (g.kperm == 2) != (g.fam == 3)) return -13;
  if (g.mode < 0 || g.mode > 5) return -12;
  g.nt8 = g.m <= 8 ? (g.fam == 0 ? 1 : 2) : (g.m <= 16 ? 2 : 4);  // rdx / rds / rdw: 16 or 32 token columns
  g.ntok = 8 * g.nt8;
  g.nw = g.wr * g.wk;
  g.threads = 32 * g.nw;
  g.rb = 16 * g.wr;
  g.log2wr = ilog2(g.wr);
  g.log2S = ilog2(g.S);
  g.rows4 = g.rb / 4;
  const int U = g.m * g.rows4;
  g.uown_max = (U + g.S - 1) / g.S;
  if (g.fam == 0) {
    if ((g.st != 1 && g.st != 2) || g.ku % g.st != 0 || g.xm < 0 || g.xm > 1 || (g.xm && !g.fmt)) return -10;
    if (g.threads > ((g.nt8 == 1 && !(g.fmt && g.st == 2)) ? 1024 : 512)) return -9;
  } else {
    if (g.fmt != 1) return -6;
    if (g.fam == 1) {
      if ((g.st != 1 && g.st != 2) || (g.xlead != 1 && g.xlead != 2) || g.nt8 < 2 || (g.xlead == 2 && g.nt8 != 2) ||
          g.ku % (g.st > g.xlead ? g.st : g.xlead) != 0 || g.xm < 0 || g.xm > 1)
        return -10;
      if (g.threads > 256) return -9;
    } else if (g.fam == 2) {
      if (g.kperm != 1 || (g.wr != 2 && g.wr != 4) || g.nt8 < 2 || g.ku % 2 != 0 || g.wk > 15 || g.xm < 0 || g.xm > 1)
        return -10;
      if (g.threads > 256) return -9;
    } else {
      if (g.wr != 4 || g.wk > 4 || (g.st != 2 && g.st != 4) || g.ku % g.st != 0) return -10;
    }
  }
  const long long lines = g.fmt ? 3 : 4;
  const long long gw = static_cast<long long>(g.grid) * g.nw;
  if (g.order == 0) {
    g.ustride = gw * lines * 32;
    g.wstride = lines * 32;
  } else {
    g.ustride = lines * 32;
    g.wstride = static_cast<long long>(g.ku) * lines * 32;
  }
  const int ps_bytes = g.wk * g.ntok * (g.rb + 4) * 4;
  const int rs_bytes = (g.S == 1 ? 0 : (g.red == 2 ? g.S * g.uown_max : U)) * 16;
  if (g.fam == 3) {  // [x stages NWG x WD x NTOK x 128 (1024-aligned)] [ps] [rs] [red barrier, full[NWG][WD]] + 1 KB slack
    g.xs_off = 0;
    g.ring_off = 0;
    g.ps_off = g.wk * g.st * g.ntok * 128;
    g.rs_off = al16(g.ps_off + ps_bytes);
    g.bar_off = al16(g.rs_off + rs_bytes);
    g.smem = g.bar_off + al16(8 + 8 * g.wk * g.st) + 1024;
  } else {  // [ps] [rs] [red barrier 16] [weight rings] [x tiles (rds)]
    g.ps_off = 0;
    g.rs_off = al16(ps_bytes);
    g.bar_off = al16(g.rs_off + rs_bytes);
    if (g.fam == 0) {
      g.ring_off = g.xs_off = 0;
      g.smem = g.bar_off + 16;
    } else {
      g.ring_off = g.bar_off + 16;
      const int rings = g.fam == 1 ? g.nw * g.st * 1536 : g.nw * 3072;
      g.xs_off = (g.ring_off + rings + 127) / 128 * 128;
      g.smem = g.xs_off + (g.fam == 2 ? g.wk * 3 * g.ntok * 128 : 0);
    }
  }
  if (g.smem > 232448) return -11;
  return 0;
}
// </rd-plan>

using RdKernel = void (*)(const RdArgs);
using RdwKernel = void (*)(const RdArgs, const CUtensorMap);

inline RdKernel rd_select(int nt8, int fmt, int st, int mode, int xl1) {
  if (mode == 0) {
    if (xl1) {
      if (!fmt) return nullptr;
      if (nt8 <= 1) return st == 1 ? rd_kernel<1, 1, 1, 0, true> : rd_kernel<1, 1, 2, 0, true>;
      if (nt8 <= 2) return st == 1 ? rd_kernel<2, 1, 1, 0, true> : rd_kernel<2, 1, 2, 0, true>;
      return st == 1 ? rd_kernel<4, 1, 1, 0, true> : rd_kernel<4, 1, 2, 0, true>;
    }
    if (nt8 <= 1) {
      if (fmt) return st == 1 ? rd_kernel<1, 1, 1, 0, false> : rd_kernel<1, 1, 2, 0, false>;
      return st == 1 ? rd_kernel<1, 0, 1, 0, false> : rd_kernel<1, 0, 2, 0, false>;
    }
    if (nt8 <= 2) {
      if (fmt) return st == 1 ? rd_kernel<2, 1, 1, 0, false> : rd_kernel<2, 1, 2, 0, false>;
      return st == 1 ? rd_kernel<2, 0, 1, 0, false> : rd_kernel<2, 0, 2, 0, false>;
    }
    if (fmt) return st == 1 ? rd_kernel<4, 1, 1, 0, false> : rd_kernel<4, 1, 2, 0, false>;
    return st == 1 ? rd_kernel<4, 0, 1, 0, false> : rd_kernel<4, 0, 2, 0, false>;
  }
  return nullptr;
}

template <int MODE>
inline RdKernel rdx_pick(int nt8, int ring, int xlead, int xl1) {
  if (nt8 == 2) {
    if (ring == 2 && xlead == 2) return xl1 ? rdx_kernel<2, 2, 2, true, MODE> : rdx_kernel<2, 2, 2, false, MODE>;
    if (ring == 2 && xlead == 1) return xl1 ? rdx_kernel<2, 2, 1, true, MODE> : rdx_kernel<2, 2, 1, false, MODE>;
    if (ring == 1 && xlead == 1) return xl1 ? rdx_kernel<2, 1, 1, true, MODE> : rdx_kernel<2, 1, 1, false, MODE>;
  } else if (nt8 == 4) {
    if (ring == 1 && xlead == 1) return xl1 ? rdx_kernel<4, 1, 1, true, MODE> : rdx_kernel<4, 1, 1, false, MODE>;
    if (ring == 2 && xlead == 1) return xl1 ? rdx_kernel<4, 2, 1, true, MODE> : rdx_kernel<4, 2, 1, false, MODE>;
  }
  return nullptr;
}
inline RdKernel rdx_select(int nt8, int ring, int xlead, int xl1, int mode) {
  if (mode == 0) return rdx_pick<0>(nt8, ring, xlead, xl1);
  return nullptr;
}
inline RdKernel rds_select(int nt8, int xca, int mode) {
  if (mode == 0) {
    if (nt8 == 2) return xca ? rds_kernel<2, true, 0> : rds_kernel<2, false, 0>;
    if (nt8 == 4) return xca ? rds_kernel<4, true, 0> : rds_kernel<4, false, 0>;
    return nullptr;
  }
  return nullptr;
}
inline RdwKernel rdw_select(int ntok, int wd, int mode) {
  if (mode == 0) {
    if (ntok == 16) return wd == 2 ? rdw_kernel<16, 2, 0> : rdw_kernel<16, 4, 0>;
    return wd == 2 ? rdw_kernel<32, 2, 0> : rdw_kernel<32, 4, 0>;
  }
  return nullptr;
}
// The kernel serving a plan (rdw's cast to RdKernel only for attributes / occupancy, never launched through it).
inline const void* rd_kernel_of(const RdCfg& g) {
  switch (g.fam) {
    case 0: return reinterpret_cast<const void*>(rd_select(g.nt8, g.fmt, g.st, g.mode, g.xm));
    case 1: return reinterpret_cast<const void*>(rdx_select(g.nt8, g.st, g.xlead, g.xm, g.mode));
    case 2: return reinterpret_cast<const void*>(rds_select(g.nt8, g.xm, g.mode));
    default: return reinterpret_cast<const void*>(rdw_select(g.ntok, g.st, g.mode));
  }
}

inline int rd_configure(const void* k) {
  static const void* done[96] = {};
  static int nd = 0;
  for (int i = 0; i < nd; ++i)
    if (done[i] == k) return 0;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX) != cudaSuccess) {
    (void)cudaGetLastError();
    return -20;
  }
  if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) (void)cudaGetLastError();
  if (nd < 96) done[nd++] = k;
  return 0;
}

inline void rd_launch_cfg(const RdCfg& g, cudaLaunchConfig_t& lc, cudaLaunchAttribute* attr, bool pdl, void* stream) {
  lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(g.grid));
  lc.blockDim = dim3(static_cast<unsigned>(g.threads));
  lc.dynamicSmemBytes = static_cast<size_t>(g.smem);
  lc.stream = static_cast<cudaStream_t>(stream);
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  if (g.S > 1) {
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = static_cast<unsigned>(g.S);
    attr[na].val.clusterDim.y = 1;
    attr[na].val.clusterDim.z = 1;
    ++na;
  }
  lc.attrs = na ? attr : nullptr;
  lc.numAttrs = static_cast<unsigned>(na);
}

// rdw's x tensor map: [m tokens][K] BF16 (row stride ldx), boxes of 64 K x NTOK tokens, 128-byte swizzle, tokens >= m
// zero-filled. The encoder comes from the driver through the runtime (no libcuda link).
inline PFN_cuTensorMapEncodeTiled_v12000 tmap_encode_fn() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  static bool tried = false;
  if (!tried) {
    tried = true;
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess && p != nullptr)
      fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    else
      (void)cudaGetLastError();
  }
  return fn;
}
inline int rdw_tmap(CUtensorMap& tmap, const void* x, long long ldx, long long k, int m, int ntok) {
  PFN_cuTensorMapEncodeTiled_v12000 fn = tmap_encode_fn();
  if (fn == nullptr) return -40;
  cuuint64_t dims[2] = {static_cast<cuuint64_t>(k), static_cast<cuuint64_t>(m)};
  cuuint64_t strides[1] = {static_cast<cuuint64_t>(ldx) * 2u};
  cuuint32_t box[2] = {64u, static_cast<cuuint32_t>(ntok)};
  cuuint32_t es[2] = {1u, 1u};
  const CUresult r = fn(&tmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : -41;
}
}  // namespace pc2

int rd_launch_c(const void* w, const void* esc, const void* x, void* out, void* err, void* stamps, long long ldx,
                long long ldo, const long long* cfg, int ncfg, int pdl, void* stream) {
  pc2::RdCfg g;
  const int pr = pc2::rd_plan(cfg, ncfg, g);
  if (pr != 0) return pr;
  const void* k = pc2::rd_kernel_of(g);
  if (k == nullptr) return -14;
  const int cr = pc2::rd_configure(k);
  if (cr != 0) return cr;
  pc2::RdArgs a{};
  a.w = static_cast<const uint4*>(w);
  a.esc = static_cast<const uint32_t*>(esc);
  a.x = static_cast<const __nv_bfloat16*>(x);
  a.out = static_cast<__nv_bfloat16*>(out);
  a.err = static_cast<int*>(err);
  a.stamps = static_cast<unsigned long long*>(stamps);
  a.ldx = ldx;
  a.ldo = ldo;
  a.ustride = g.ustride;
  a.wstride = g.wstride;
  a.m = g.m;
  a.log2wr = g.log2wr;
  a.wk = g.wk;
  a.ku = g.ku;
  a.S = g.S;
  a.log2S = g.log2S;
  a.nw = g.nw;
  a.rb = g.rb;
  a.red = g.red;
  a.rows4 = g.rows4;
  a.b2x4 = g.b2x4;
  a.magic_r4 = static_cast<uint32_t>(((1ull << 32) + static_cast<unsigned long long>(g.rows4) - 1) /
                                     static_cast<unsigned long long>(g.rows4));
  a.ps_off = g.ps_off;
  a.rs_off = g.rs_off;
  a.bar_off = g.bar_off;
  a.uown_max = g.uown_max;
  a.ring_off = g.ring_off;
  a.xs_off = g.xs_off;
  a.kperm = g.kperm;
  cudaLaunchConfig_t lc;
  cudaLaunchAttribute attr[2];
  pc2::rd_launch_cfg(g, lc, attr, pdl != 0, stream);
  cudaError_t e;
  if (g.fam == 3) {
    CUtensorMap tm;
    const int tr = pc2::rdw_tmap(tm, x, ldx, static_cast<long long>(g.S) * g.wk * g.ku * 64, g.m, g.ntok);
    if (tr != 0) return tr;
    e = cudaLaunchKernelEx(&lc, reinterpret_cast<pc2::RdwKernel>(const_cast<void*>(k)), a, tm);
  } else {
    e = cudaLaunchKernelEx(&lc, reinterpret_cast<pc2::RdKernel>(const_cast<void*>(k)), a);
  }
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return static_cast<int>(e);
  }
  return 0;
}

// CTAs of the configuration resident at once (clusters x S for S > 1, blocks per SM x SMs otherwise); negative if the
// configuration is invalid, 0 if it cannot launch.
long long rd_resident_c(const long long* cfg, int ncfg) {
  pc2::RdCfg g;
  const int pr = pc2::rd_plan(cfg, ncfg, g);
  if (pr != 0) return pr;
  const void* k = pc2::rd_kernel_of(g);
  if (k == nullptr) return -14;
  if (pc2::rd_configure(k) != 0) return 0;
  if (g.S <= 1) {
    int nb = 0, dev = 0, sms = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, g.threads, static_cast<size_t>(g.smem)) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return static_cast<long long>(nb) * sms;
  }
  cudaLaunchConfig_t lc;
  cudaLaunchAttribute attr[2];
  pc2::rd_launch_cfg(g, lc, attr, false, nullptr);
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, k, &lc) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return static_cast<long long>(n) * g.S;
}

// [registers, local bytes, max threads per block, binary version, shared bytes] of the kernel serving cfg.
int rd_attr_c(const long long* cfg, int ncfg, long long* out5) {
  pc2::RdCfg g;
  const int pr = pc2::rd_plan(cfg, ncfg, g);
  if (pr != 0) return pr;
  const void* k = pc2::rd_kernel_of(g);
  if (k == nullptr) return -14;
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, k) != cudaSuccess) {
    (void)cudaGetLastError();
    return -30;
  }
  out5[0] = fa.numRegs;
  out5[1] = static_cast<long long>(fa.localSizeBytes);
  out5[2] = fa.maxThreadsPerBlock;
  out5[3] = fa.binaryVersion;
  out5[4] = g.smem;
  return 0;
}

// The plan's derived numbers (tests): [status, nt8, threads, rb, ustride, wstride, ps_off, rs_off, bar_off, ring_off,
// xs_off, smem, uown_max, rows4, log2wr, log2S].
int rd_plan_c(const long long* cfg, int ncfg, long long* out16) {
  pc2::RdCfg g;
  const int pr = pc2::rd_plan(cfg, ncfg, g);
  const long long v[16] = {pr, g.nt8, g.threads, g.rb, g.ustride, g.wstride, g.ps_off, g.rs_off, g.bar_off, g.ring_off,
                           g.xs_off, g.smem, g.uown_max, g.rows4, g.log2wr, g.log2S};
  for (int i = 0; i < 16; ++i) out16[i] = pr == 0 || i == 0 ? v[i] : 0;
  return pr;
}

// The race test's producer (pc2_poke_kernel): grid x 256 threads, PDL-triggering; 0 when launched.
int poke_launch_c(void* x, long long n, unsigned int seed, unsigned long long spin_ns, int grid, void* stream) {
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(grid > 0 ? grid : 1));
  lc.blockDim = dim3(256);
  lc.stream = static_cast<cudaStream_t>(stream);
  const cudaError_t e = cudaLaunchKernelEx(&lc, pc2::pc2_poke_kernel, static_cast<uint16_t*>(x), n, seed, spin_ns);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return static_cast<int>(e);
  }
  return 0;
}

// ---- rt (FP32 router GEMV, m <= 8) launcher: 0 when launched, else a negative configuration code / CUDA error code
int rt_launch_c(const void* w, const void* x, void* out, long long ldx, long long ldo, int m, int n, int k, int pdl,
                void* stream) {
  if (m < 1 || m > 8 || k < 1024 || k > 8192 || k % 1024 != 0 || n < 1) return -1;
  pc2::RtArgs a{};
  a.w = static_cast<const float*>(w);
  a.x = static_cast<const __nv_bfloat16*>(x);
  a.out = static_cast<float*>(out);
  a.ldx = ldx;
  a.ldo = ldo;
  a.m = m;
  a.k = k;
  void (*kern)(const pc2::RtArgs) = m <= 1 ? pc2::rt_kernel<1> : (m <= 2 ? pc2::rt_kernel<2> : (m <= 4 ? pc2::rt_kernel<4> : pc2::rt_kernel<8>));
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(n));
  lc.blockDim = dim3(256);
  lc.dynamicSmemBytes = 0;
  lc.stream = static_cast<cudaStream_t>(stream);
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = pdl ? attr : nullptr;
  lc.numAttrs = pdl ? 1u : 0u;
  const cudaError_t e = cudaLaunchKernelEx(&lc, kern, a);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return static_cast<int>(e);
  }
  return 0;
}
"""
# ======================================================================================================================
# pc2: lossless 12-bit BF16 weights streamed by CUDA skinny GEMMs for 1..32 tokens (okc_pc2; the kernels and their format
# are described in _PC2_CUDA). Clean-room design (2026-10-24, proj-comp2 / comp3 / comp4 work orders).
#
# State (plain containers only, judge-copy safe): st["pc2:<name>"] = {"buf": int32 stream, "esc": int32 escape lists,
# "meta": ints / strings, "launch": ints} (the ring family also "eptr"); st["pc2_use"] = {layer key: ((max m, name or
# None), ...)}; st["pc2_err"] the kernels' error words. Layer keys: qkv_gate, o, pooler, unpooler (8192 rows, m > 8) and
# unpooler_s (the 1024-row slice the unpooler computes up to 8 tokens). Anything not picked runs the v35 path.

PC2_MAX_M = 32
PC2_ESC_CAP = 256
PC2_SMEM_MAX = 232448
PC2_RING_MAX = 16
PC2_ESC_FRAC_MAX = 2e-3    # a matrix with more escapes than this stays uncompressed (correct either way, just slower)
PC2_LAYER_ROWS = {"qkv_gate": ("qkv_gate", None), "o": ("o", None), "pooler": ("pooler", None),
                  "unpooler": ("unpooler", None), "unpooler_s": ("unpooler", 1024)}
# Decompositions: name -> (RB rows per CTA, S K splits = cluster size, RGW row groups per warp, NKP K parts per CTA,
# KPF k16 steps per warp part and row group). Every one is 128 CTAs (qkv q4 / q2: 96) of one wave at 1 CTA / SM.
PC2_DECOMP = {
    "qkv_gate": {"q8": (144, 8, 1, 1, 8), "q4": (96, 4, 1, 1, 8), "q2": (48, 2, 1, 2, 8)},
    "o": {"o1": (64, 1, 1, 2, 8), "o2": (128, 2, 1, 1, 8)},
    "pooler": {"p4": (128, 4, 1, 1, 8), "p2": (64, 2, 1, 2, 8), "p8": (256, 8, 2, 1, 4), "p1": (32, 1, 1, 4, 8)},
    "unpooler_s": {"s2": (16, 2, 1, 8, 4), "s4": (32, 4, 1, 4, 4), "s8": (64, 8, 1, 2, 4)},
    "unpooler": {"u1": (64, 1, 1, 2, 8), "u2": (128, 2, 1, 1, 8), "u4": (256, 4, 2, 1, 4)},
}
_PC2_MODULE = {}
_PC2_CPP = r"""
// okc_pc2 torch-facing wrappers (host compiler); the kernels and their torch-free launchers are in _PC2_CUDA.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <vector>

int pc2_launch_c(const void* w, const void* esc, const void* esc_ptr, const void* x, void* out, void* err,
                 void* stamps, long long ldx, long long ldo, const long long* cfg, int ncfg, double pval, int pdl,
                 void* stream);
long long pc2_resident_c(const long long* cfg, int ncfg);
int pc2_attr_c(const long long* cfg, int ncfg, long long* out5);
int rd_launch_c(const void* w, const void* esc, const void* x, void* out, void* err, void* stamps, long long ldx,
                long long ldo, const long long* cfg, int ncfg, int pdl, void* stream);
long long rd_resident_c(const long long* cfg, int ncfg);
int rd_attr_c(const long long* cfg, int ncfg, long long* out5);
int rd_plan_c(const long long* cfg, int ncfg, long long* out16);
int poke_launch_c(void* x, long long n, unsigned int seed, unsigned long long spin_ns, int grid, void* stream);
int rt_launch_c(const void* w, const void* x, void* out, long long ldx, long long ldo, int m, int n, int k, int pdl,
                void* stream);

// out[:m] = x @ W^T for the packed W; 0 when launched, else a negative configuration code or a CUDA error code (the
// caller then runs the uncompressed path). cfg as pc2_cfg() in Python.
int64_t pc2_run(torch::Tensor w, torch::Tensor esc, torch::Tensor esc_ptr, torch::Tensor x, torch::Tensor out,
                torch::Tensor err, torch::Tensor stamps, std::vector<int64_t> cfg, double pval, bool pdl) {
  TORCH_CHECK(cfg.size() == 16, "okc_pc2: cfg has 16 ints");
  const int64_t m = cfg[0], rb = cfg[1], kr = cfg[2], nch = cfg[7], cb = cfg[9], S = cfg[10], grid = cfg[15];
  TORCH_CHECK(w.is_cuda() && esc.is_cuda() && esc_ptr.is_cuda() && x.is_cuda() && out.is_cuda() && err.is_cuda(),
              "okc_pc2: CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16, "okc_pc2: bf16 x / out");
  TORCH_CHECK(esc.scalar_type() == at::kInt && esc_ptr.scalar_type() == at::kInt && err.scalar_type() == at::kInt,
              "okc_pc2: int32 escapes / pointers / err");
  TORCH_CHECK(w.is_contiguous() && esc.is_contiguous() && esc_ptr.is_contiguous(), "okc_pc2: contiguous pack");
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && x.stride(1) == 1 && out.stride(1) == 1, "okc_pc2: 2-D, unit stride");
  TORCH_CHECK(x.size(0) == m && out.size(0) == m, "okc_pc2: m rows");
  TORCH_CHECK(S >= 1 && x.size(1) == kr * S, "okc_pc2: K");
  TORCH_CHECK(out.size(1) == (grid / S) * rb, "okc_pc2: N");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && x.stride(0) % 8 == 0, "okc_pc2: x alignment");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0 && out.stride(0) % 4 == 0, "okc_pc2: out alignment");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "okc_pc2: stream alignment");
  TORCH_CHECK(w.numel() * w.element_size() >= grid * nch * cb, "okc_pc2: stream size");
  TORCH_CHECK(esc_ptr.numel() >= grid + 1 && esc.dim() == 2 && esc.size(1) == 2, "okc_pc2: escape list");
  TORCH_CHECK(err.numel() >= 1, "okc_pc2: error word");
  TORCH_CHECK(stamps.numel() == 0 || (stamps.is_cuda() && stamps.scalar_type() == at::kLong &&
                                      stamps.numel() >= grid * 8), "okc_pc2: stamps");
  const c10::cuda::CUDAGuard guard(x.device());
  std::vector<long long> c(cfg.begin(), cfg.end());
  return pc2_launch_c(w.data_ptr(), esc.data_ptr(), esc_ptr.data_ptr(), x.data_ptr(), out.data_ptr(), err.data_ptr(),
                      stamps.numel() ? stamps.data_ptr() : nullptr, x.stride(0), out.stride(0), c.data(), 16, pval,
                      pdl ? 1 : 0, static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream()));
}

// CTAs of the configuration that can be resident at once (0: cannot launch; negative: invalid configuration).
int64_t pc2_resident(std::vector<int64_t> cfg) {
  std::vector<long long> c(cfg.begin(), cfg.end());
  return pc2_resident_c(c.data(), static_cast<int>(c.size()));
}

// [status, registers, local bytes, max threads, binary version, shared bytes] of the kernel serving cfg.
std::vector<int64_t> pc2_attr(std::vector<int64_t> cfg) {
  std::vector<long long> c(cfg.begin(), cfg.end());
  long long o[5] = {-1, -1, -1, -1, -1};
  const int st = pc2_attr_c(c.data(), static_cast<int>(c.size()), o);
  return {st, o[0], o[1], o[2], o[3], o[4]};
}

// The register-direct family (rd / rdx / rds / rdw): out[:m] = x @ W^T for the packed units; 0 when launched, else a
// negative configuration code or a CUDA error code. cfg as rdf_cfg() in Python (16 ints: [fam, m, wr, wk, ku, S, red,
// fmt, st, xlead, xm, mode, order, kperm, b2x4, grid]).
int64_t rd_run(torch::Tensor w, torch::Tensor esc, torch::Tensor x, torch::Tensor out, torch::Tensor err,
               torch::Tensor stamps, std::vector<int64_t> cfg, bool pdl) {
  TORCH_CHECK(cfg.size() == 16, "okc_pc2: rd cfg has 16 ints");
  const int64_t m = cfg[1], wr = cfg[2], wk = cfg[3], ku = cfg[4], S = cfg[5], fmt = cfg[7], grid = cfg[15];
  TORCH_CHECK(w.is_cuda() && esc.is_cuda() && x.is_cuda() && out.is_cuda() && err.is_cuda(), "okc_pc2: CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16, "okc_pc2: bf16 x / out");
  TORCH_CHECK(esc.scalar_type() == at::kInt && err.scalar_type() == at::kInt && w.is_contiguous() && esc.is_contiguous(),
              "okc_pc2: int32 contiguous escape list / err, contiguous stream");
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && x.stride(1) == 1 && out.stride(1) == 1, "okc_pc2: 2-D, unit stride");
  TORCH_CHECK(x.size(0) == m && out.size(0) == m, "okc_pc2: m rows");
  TORCH_CHECK(x.size(1) == S * wk * ku * 64, "okc_pc2: K");
  TORCH_CHECK(S >= 1 && out.size(1) == (grid / S) * 16 * wr, "okc_pc2: N");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && x.stride(0) % 8 == 0, "okc_pc2: x alignment");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0 && out.stride(0) % 4 == 0, "okc_pc2: out alignment");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "okc_pc2: stream alignment");
  const int64_t units = grid * wr * wk * ku;
  TORCH_CHECK(w.numel() * w.element_size() >= units * (fmt ? 1536 : 2048), "okc_pc2: stream size");
  TORCH_CHECK(!fmt || esc.numel() >= grid * wr * wk * 32, "okc_pc2: escape lists");
  TORCH_CHECK(err.numel() >= 2, "okc_pc2: error words");
  TORCH_CHECK(stamps.numel() == 0 || (stamps.is_cuda() && stamps.scalar_type() == at::kLong &&
                                      stamps.numel() >= grid * 8), "okc_pc2: stamps");
  const c10::cuda::CUDAGuard guard(x.device());
  std::vector<long long> c(cfg.begin(), cfg.end());
  return rd_launch_c(w.data_ptr(), esc.data_ptr(), x.data_ptr(), out.data_ptr(), err.data_ptr(),
                     stamps.numel() ? stamps.data_ptr() : nullptr, x.stride(0), out.stride(0), c.data(), 16,
                     pdl ? 1 : 0, static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream()));
}

int64_t rd_resident(std::vector<int64_t> cfg) {
  std::vector<long long> c(cfg.begin(), cfg.end());
  return rd_resident_c(c.data(), static_cast<int>(c.size()));
}

std::vector<int64_t> rd_attr(std::vector<int64_t> cfg) {
  std::vector<long long> c(cfg.begin(), cfg.end());
  long long o[5] = {-1, -1, -1, -1, -1};
  const int st = rd_attr_c(c.data(), static_cast<int>(c.size()), o);
  return {st, o[0], o[1], o[2], o[3], o[4]};
}

// The plan's derived numbers (see rd_plan_c): [status, nt8, threads, rb, ustride, wstride, ps_off, rs_off, bar_off,
// ring_off, xs_off, smem, uown_max, rows4, log2wr, log2S].
std::vector<int64_t> rd_plan(std::vector<int64_t> cfg) {
  std::vector<long long> c(cfg.begin(), cfg.end());
  long long o[16];
  rd_plan_c(c.data(), static_cast<int>(c.size()), o);
  return std::vector<int64_t>(o, o + 16);
}

// The L1 race test's producer: x (contiguous bf16) <- a pattern of seed after spin_ns, PDL-triggering; 0 when launched.
int64_t poke_run(torch::Tensor x, int64_t seed, int64_t spin_ns, int64_t grid) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "okc_pc2: poke x");
  const c10::cuda::CUDAGuard guard(x.device());
  return poke_launch_c(x.data_ptr(), x.numel(), static_cast<unsigned int>(seed), static_cast<unsigned long long>(spin_ns),
                       static_cast<int>(grid), static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream()));
}

// FP32 router GEMV (m <= 8): out [m, N] FP32 = x [m, K] bf16 @ W [N, K] FP32 ^T; 0 when launched.
int64_t rt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, bool pdl) {
  TORCH_CHECK(w.is_cuda() && x.is_cuda() && out.is_cuda(), "okc_pc2: CUDA tensors");
  TORCH_CHECK(w.scalar_type() == at::kFloat && x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kFloat,
              "okc_pc2: FP32 w / out, bf16 x");
  TORCH_CHECK(w.dim() == 2 && x.dim() == 2 && out.dim() == 2 && w.is_contiguous() && x.stride(1) == 1 &&
                  out.stride(1) == 1, "okc_pc2: 2-D, contiguous w");
  TORCH_CHECK(x.size(1) == w.size(1) && out.size(0) == x.size(0) && out.size(1) == w.size(0), "okc_pc2: shapes");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0 && x.stride(0) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "okc_pc2: alignment");
  const c10::cuda::CUDAGuard guard(x.device());
  return rt_launch_c(w.data_ptr(), x.data_ptr(), out.data_ptr(), x.stride(0), out.stride(0),
                     static_cast<int>(x.size(0)), static_cast<int>(w.size(0)), static_cast<int>(w.size(1)), pdl ? 1 : 0,
                     static_cast<void*>(c10::cuda::getCurrentCUDAStream().stream()));
}
"""
_PC2_FUNCS = ["pc2_run", "pc2_resident", "pc2_attr", "rd_run", "rd_resident", "rd_attr", "rd_plan", "poke_run", "rt_run"]



def _pc2_module(name="okc_pc2"):
    """The okc_pc2 extension (load_inline, quiet), built once per process; _pc2_build_start() may have started the
    build in a thread (joined here)."""
    th = _PC2_MODULE.get("thread")
    if th is not None:
        import threading

        if th is not threading.current_thread():
            th.join()
            _PC2_MODULE.pop("thread", None)
    if "mod" not in _PC2_MODULE:
        import time
        from torch.utils.cpp_extension import load_inline

        t0 = time.time()
        # no_implicit_headers: the CUDA translation unit includes only the CUDA runtime (no torch headers: a fast
        # nvcc pass); the torch wrappers are the host-compiled _PC2_CPP, built in parallel by ninja
        _PC2_MODULE["mod"] = load_inline(
            name=name, cpp_sources=_PC2_CPP, cuda_sources=_PC2_CUDA + _PC2_HOST, functions=_PC2_FUNCS,
            extra_cflags=["-O2", "-std=c++20"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            no_implicit_headers=True, verbose=False)
        _PC2_MODULE["seconds"] = time.time() - t0
    return _PC2_MODULE["mod"]


def _pc2_build_start(name="okc_pc2"):
    """Start building the extension in a thread (nvcc runs as a subprocess) so it overlaps the rest of prepare()."""
    import threading

    if "mod" in _PC2_MODULE or "thread" in _PC2_MODULE:
        return

    def run():
        try:
            _pc2_module(name)
        except Exception as e:  # noqa: BLE001  retried (and reported) by the caller of _pc2_module()
            _PC2_MODULE["error"] = e

    th = threading.Thread(target=run, name="okc_pc2_build", daemon=True)
    _PC2_MODULE["thread"] = th
    th.start()


def pc2_geom(n, k, dec, raw=False):
    """Derived sizes of a decomposition (dict), with "ok" False if (n, k) do not fit it."""
    rb, S, rgw, nkp, kpf = dec
    nrg = rb // 16
    nrgw = max(1, nrg // rgw)
    nc, F = nrgw * nkp, rgw * kpf
    kr = k // S if S else 0
    kch = nkp * kpf * 16
    nch = kr // kch if kch else 0
    nb = n // rb if rb else 0
    ok = (rb % 16 == 0 and rb > 0 and n % rb == 0 and nrg % rgw == 0 and S in (1, 2, 4, 8, 16) and k % S == 0
          and kch > 0 and kr % kch == 0 and nch >= 1 and F % 4 == 0 and 1 <= nc <= 10 and rgw in (1, 2)
          and (not raw or rgw == 1) and kr < 65536 and rb <= 65535)
    return {"rb": rb, "S": S, "rgw": rgw, "nkp": nkp, "kpf": kpf, "nrg": nrg, "nrgw": nrgw, "nc": nc, "F": F, "kr": kr,
            "kch": kch, "nch": nch, "nb": nb, "G": nb * S, "cb": nc * F * (512 if raw else 384), "raw": bool(raw),
            "n": n, "k": k, "ok": ok}


def _pc2_order(t, g):
    """[n, k] -> [G, NCH, NC, F, 32, 8] in stream order: CTA (row block, K split), chunk, warp (K part, row slot),
    fragment (k16 step, row group), thread (g = lane >> 2, t = lane & 3), slot (k half, row half, pair):
    row = rb RB + (rw RGW + i) 16 + h 8 + g, col = s KR + c KCH + kp KPF 16 + j 16 + kh 8 + 2 t + p."""
    v = t.reshape(g["nb"], g["nrgw"], g["rgw"], 2, 8, g["S"], g["nch"], g["nkp"], g["kpf"], 2, 4, 2)
    v = v.permute(0, 5, 6, 7, 1, 8, 2, 4, 10, 9, 3, 11)
    return v.reshape(g["G"], g["nch"], g["nc"], g["F"], 32, 8)


def _pc2_unorder(v, g):
    """Inverse of _pc2_order."""
    t = v.reshape(g["nb"], g["S"], g["nch"], g["nkp"], g["nrgw"], g["kpf"], g["rgw"], 8, 4, 2, 2, 2)
    t = t.permute(0, 4, 6, 10, 7, 1, 2, 3, 5, 9, 8, 11)
    return t.reshape(g["n"], g["k"])


def _pc2_words12(Lo, So, Co):
    """(l0, l1, code) u32 words (int64) of fragments from per-slot [..., 8] low bytes, signs and deltas: l0 / l1 the low
    bytes of slots 0-3 / 4-7; code byte j = s_j << 7 | c_{4+j} << 4 | s_{4+(j+3)%4} << 3 | c_j (see decode8)."""
    Lo, So, Co = Lo.to(torch.int64), So.to(torch.int64), Co.to(torch.int64)
    l0 = Lo[..., 0] | (Lo[..., 1] << 8) | (Lo[..., 2] << 16) | (Lo[..., 3] << 24)
    l1 = Lo[..., 4] | (Lo[..., 5] << 8) | (Lo[..., 6] << 16) | (Lo[..., 7] << 24)
    nw = torch.zeros_like(l0)
    for j in range(4):
        nw |= ((So[..., j] << (8 * j + 7)) | (Co[..., j] << (8 * j)) | (Co[..., 4 + j] << (8 * j + 4))
               | (So[..., 4 + j] << (8 * ((j + 1) % 4) + 3)))
    return l0, l1, nw


def _pc2_i32(v):
    """int64 values in [0, 2^32) as int32 bit patterns."""
    import torch

    return torch.where(v >= (1 << 31), v - (1 << 32), v).to(torch.int32)


def pc2_bits(w):
    """A BF16 tensor's bit patterns as int32 in [0, 65536)."""
    import torch

    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def pc2_b2(bits):
    """The even-aligned exponent window [2 B2, 2 B2 + 15] covering the most weights."""
    import torch

    e = (bits >> 7) & 0xFF
    h = torch.bincount(e.flatten(), minlength=256).to(torch.int64)
    cs = torch.cat([h.new_zeros(1), torch.cumsum(h, 0)])
    j = torch.arange(121, device=h.device)
    cov = cs[2 * j + 16] - cs[2 * j]
    return int(torch.argmax(cov).item())


def pc2_pack(w, dec, raw=False, b2=None):
    """Pack a BF16 weight [N, K] for decomposition dec (see PC2_DECOMP); lossless. Returns the plain state dict."""
    import torch

    n, k = w.shape
    g = pc2_geom(n, k, dec, raw)
    if not g["ok"]:
        raise ValueError(f"pc2: decomposition {dec} does not fit {n} x {k}")
    bits = pc2_bits(w)
    if b2 is None:
        b2 = pc2_b2(bits)
    e = (bits >> 7) & 0xFF
    inw = (e >= 2 * b2) & (e <= 2 * b2 + 15)
    if raw:
        o = _pc2_order(bits, g).to(torch.int64)
        words = o[..., 0::2] | (o[..., 1::2] << 16)  # [G, NCH, NC, F, 32, 4]: register r = slots 2r, 2r + 1
        buf = _pc2_i32(words.reshape(-1))
        del o, words
    else:
        # ring format: an escape is stored as L = 0, sign 0, delta 0 (it decodes to pval) and corrected after the loop
        zero = torch.zeros_like(bits)
        L = torch.where(inw, bits & 0xFF, zero)
        Sg = torch.where(inw, bits >> 15, zero)
        C = torch.where(inw, ((bits >> 8) & 0x7F) - b2, zero)
        l0, l1, nw = _pc2_words12(_pc2_order(L, g), _pc2_order(Sg, g), _pc2_order(C, g))
        del L, Sg, C, zero
        Q = g["F"] // 4
        sh = (g["G"], g["nch"], g["nc"], Q, 4, 32)
        l0, l1, nw = l0.reshape(sh), l1.reshape(sh), nw.reshape(sh)
        parts = []
        for u in range(4):
            parts += [l0[:, :, :, :, u], l1[:, :, :, :, u]]
        parts += [nw[:, :, :, :, u] for u in range(4)]
        words = torch.stack(parts, dim=-1)  # [G, NCH, NC, Q, 32, 12]
        words = words.reshape(g["G"], g["nch"], g["nc"], Q, 32, 3, 4).permute(0, 1, 2, 3, 5, 4, 6)
        buf = _pc2_i32(words.reshape(-1))
        del l0, l1, nw, words, parts
    # escapes: CTA b = row block * S + K split; entry x = row in block | col in K range << 16, y = bf16 bits
    if raw:
        esc = torch.zeros((0, 2), dtype=torch.int32, device=w.device)
        eptr = torch.zeros((g["G"] + 1,), dtype=torch.int32, device=w.device)
        nesc = 0
    else:
        idx = (~inw).nonzero()
        rows, cols = idx[:, 0], idx[:, 1]
        cta = (rows // g["rb"]) * g["S"] + cols // g["kr"]
        rho, kap = rows % g["rb"], cols % g["kr"]
        order = torch.argsort((cta * g["rb"] + rho) * g["kr"] + kap)
        rows, cols, cta, rho, kap = rows[order], cols[order], cta[order], rho[order], kap[order]
        esc = torch.stack([(rho | (kap << 16)).to(torch.int32), bits[rows, cols].to(torch.int32)], dim=1).contiguous()
        cnt = torch.bincount(cta, minlength=g["G"])
        eptr = torch.cat([cnt.new_zeros(1), torch.cumsum(cnt, 0)]).to(torch.int32)
        nesc = int(esc.shape[0])
    meta = (n, k, g["rb"], g["S"], g["rgw"], g["nkp"], g["kpf"], g["nrgw"], g["nc"], g["nch"], g["cb"], g["kr"], int(b2),
            g["G"], int(raw), nesc)
    return {"buf": buf.contiguous(), "esc": esc, "eptr": eptr.contiguous(), "meta": meta}


def pc2_meta_geom(meta):
    n, k, rb, S, rgw, nkp, kpf = meta[:7]
    return pc2_geom(n, k, (rb, S, rgw, nkp, kpf), bool(meta[14]))


def _pc2_prmt(a, b, sel):
    """PTX prmt.b32 (default mode, selectors without sign replication) on int64 tensors holding u32 values."""
    out = None
    for i in range(4):
        s = (sel >> (4 * i)) & 7
        byte = ((a >> (8 * s)) & 0xFF) if s < 4 else ((b >> (8 * (s - 4))) & 0xFF)
        out = byte << (8 * i) if out is None else out | (byte << (8 * i))
    return out


def pc2_decode8(l0, l1, nw, b2x4):
    """The kernel's decode8 (9 ops) on int64 tensors of u32 words: the 4 bf16x2 registers of each fragment."""
    m32 = 0xFFFFFFFF
    hlo = ((nw & 0x87878787) + b2x4) & m32
    rot = ((nw >> 4) | (nw << 28)) & m32
    hhi = ((rot & 0x87878787) + b2x4) & m32
    return (_pc2_prmt(l0, hlo, 0x5140), _pc2_prmt(l0, hlo, 0x7362), _pc2_prmt(l1, hhi, 0x5140),
            _pc2_prmt(l1, hhi, 0x7362))


def pc2_unpack(pk, with_escapes=True):
    """The weight bits [N, K] (int32) a pack holds, decoded the way the kernel decodes them; the escape entries'
    exact bits restored unless with_escapes is False (then escapes read as the placeholder, as in the stream)."""
    import torch

    meta = pk["meta"]
    g = pc2_meta_geom(meta)
    b2 = meta[12]
    w = pk["buf"].to(torch.int64) & 0xFFFFFFFF
    Q = g["F"] // 4
    if g["raw"]:
        regs = w.reshape(g["G"], g["nch"], g["nc"], g["F"], 32, 4)
    else:
        v = w.reshape(g["G"], g["nch"], g["nc"], Q, 3, 32, 4)
        regs_u = []
        for u in range(4):
            vv = v[:, :, :, :, u // 2]  # u 0, 1 -> v0; 2, 3 -> v1
            l0 = vv[..., 2 * (u % 2)]
            l1 = vv[..., 2 * (u % 2) + 1]
            nw = v[:, :, :, :, 2][..., u]
            regs_u.append(torch.stack(pc2_decode8(l0, l1, nw, b2 * 0x01010101), dim=-1))  # [G, NCH, NC, Q, 32, 4]
        regs = torch.stack(regs_u, dim=4).reshape(g["G"], g["nch"], g["nc"], g["F"], 32, 4)
    slots = torch.stack([regs & 0xFFFF, (regs >> 16) & 0xFFFF], dim=-1).reshape(g["G"], g["nch"], g["nc"], g["F"], 32, 8)
    bits = _pc2_unorder(slots, g).to(torch.int32).contiguous()
    if with_escapes and pk["esc"].shape[0]:
        e = pk["esc"].to(torch.int64)
        eptr = pk["eptr"].to(torch.int64)
        cta = torch.repeat_interleave(torch.arange(g["G"], device=e.device), eptr[1:] - eptr[:-1])
        rho, kap = e[:, 0] & 0xFFFF, (e[:, 0] >> 16) & 0xFFFF
        rows = (cta // g["S"]) * g["rb"] + rho
        cols = (cta % g["S"]) * g["kr"] + kap
        bits[rows, cols] = (e[:, 1] & 0xFFFF).to(torch.int32)
    return bits


def _pc2_nt8(m, raw=False):
    if raw:
        return 1 if m <= 8 else 4
    return 1 if m <= 8 else (2 if m <= 16 else 4)


def _pc2_smem(ring, cb, kr, ntok):
    x_off = (ring * cb + 127) // 128 * 128
    return x_off + kr * ntok * 2 + PC2_ESC_CAP * 8 + 16 + 16 * ring


def pc2_ring(meta, m, cap=PC2_RING_MAX):
    """The deepest ring (<= cap, <= chunks) that fits shared memory with x staged and the partials; 0 if none."""
    g = pc2_meta_geom(meta)
    ntok = 8 * _pc2_nt8(m, g["raw"])
    for r in range(min(cap, g["nch"]), 0, -1):
        if (_pc2_smem(r, g["cb"], g["kr"], ntok) <= PC2_SMEM_MAX
                and g["nkp"] * ntok * (g["rb"] + 4) * 4 <= r * g["cb"]):
            return r
    return 0


def pc2_cfg(meta, m, mode=0, ring=None):
    """The 16-int launch configuration of okc_pc2's pc2_run."""
    n, k, rb, S, rgw, nkp, kpf, nrgw, nc, nch, cb, kr, b2, G, raw, _ = meta
    r = pc2_ring(meta, m) if ring is None else ring
    return [m, rb, kr, nrgw, nkp, kpf, nc, nch, r, cb, S, mode, rgw, raw, b2 * 0x01010101, G]


def pc2_pval(meta):
    return 2.0 ** (2 * meta[12] - 127)


def pc2_launch(mod, x, pk, out, err, pdl=False, mode=0, stamps=None, ring=None):
    """out = x @ W^T through okc_pc2 (x [m, K] bf16, out [m, N] bf16); 0 when launched, else the CUDA error code."""
    m = x.shape[0]
    cfg = pc2_cfg(pk["meta"], m, mode, ring)
    st_t = stamps if stamps is not None else err[:0]
    return int(mod.pc2_run(pk["buf"], pk["esc"], pk["eptr"], x, out, err, st_t, cfg, pc2_pval(pk["meta"]), bool(pdl)))


def _pc2_x_ok(x):
    return (x.dim() == 2 and x.stride(1) == 1 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0
            and x.dtype == torch.bfloat16)


def _pc2_key(layer, n):
    if layer == "unpooler" and n != 8192:
        return "unpooler_s"
    return layer


def _pc2_nk(meta):
    return (meta[1], meta[2]) if meta[0] == "rd" else (meta[0], meta[1])


def _pc2_call(x, st, layer, n, pdl):
    """The compressed path's output for this call, or None (the caller then runs the v35_lt path). Reads only the
    state it is given (the packs are plain tensors in st)."""
    use = st.get("pc2_use")
    if not use:
        return None
    ranges = use.get(_pc2_key(layer, n))
    mod = _PC2_MODULE.get("mod")
    if ranges is None or mod is None:
        return None
    m = x.shape[0]
    pick = None
    for max_m, name in ranges:
        if m <= max_m:
            pick = name
            break
    if pick is None:
        return None
    pk = st.get("pc2:" + pick)
    if pk is None or _pc2_nk(pk["meta"]) != (n, x.shape[1]) or not _pc2_x_ok(x):
        return None
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    if _pc2_run_pk(mod, x, pk, out, st["pc2_err"], pdl=pdl) != 0:
        return None
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The register-direct family (see the family comment in _PC2_CUDA). Every kernel of it reads the rd stream of a pack
# geometry (WR warps across rows, WK warps across K, KU units per warp, S CTAs across K = cluster size, ORDER 0
# grid-step-major / 1 warp-contiguous, KPERM the in-unit K order, the format); the kernel and its launch choices (ST /
# RING, XLEAD, L1 x, RED) are a pick's, not the pack's.
PC2_RD_ESC_PER_WARP = 32


def rd_geom(n, k, geo, fmt=1, kperm=0):
    wr, wk, ku, S = geo[:4]
    order = geo[6] if len(geo) > 6 else 0
    rb = 16 * wr
    nb = n // rb if rb else 0
    nw = wr * wk
    G = nb * S
    ok = (wr in (1, 2, 4, 8) and S in (1, 2, 4, 8, 16) and wk >= 1 and ku >= 1 and n % rb == 0
          and k == S * wk * ku * 64 and nw * 32 <= 1024 and ku < 32768 and order in (0, 1) and kperm in (0, 1, 2))
    return {"wr": wr, "wk": wk, "ku": ku, "S": S, "order": order, "kperm": kperm, "rb": rb, "nb": nb, "nw": nw, "G": G,
            "GW": G * nw, "lines": 3 if fmt else 4, "fmt": int(fmt), "n": n, "k": k, "ok": ok}


def _rd_dims(g):
    """(shape, permutation) taking [n, k] to [nb, S, wk, wr, ku, j, g, t, kh, h, p]: row = rb RB + wr 16 + 8 h + g, col =
    ((s WK + wk) KU + u) 64 + c with, by KPERM, c = 16 t + 4 j + 2 kh + p (0), 32 (j >> 1) + 8 t + 4 (j & 1) + 2 kh + p
    (1: j = 2 jh + jl), 16 j + 8 kh + 2 t + p (2)."""
    nb, wr, S, wk, ku = g["nb"], g["wr"], g["S"], g["wk"], g["ku"]
    if g["kperm"] == 0:
        return (nb, wr, 2, 8, S, wk, ku, 4, 4, 2, 2), (0, 4, 5, 1, 6, 8, 3, 7, 9, 2, 10)
    if g["kperm"] == 1:
        return (nb, wr, 2, 8, S, wk, ku, 2, 4, 2, 2, 2), (0, 4, 5, 1, 6, 7, 9, 3, 8, 10, 2, 11)
    return (nb, wr, 2, 8, S, wk, ku, 4, 2, 4, 2), (0, 4, 5, 1, 6, 7, 3, 9, 8, 2, 10)


def _rd_order(t, g):
    """[n, k] -> [G, NW, KU, 4, 32, 8]: CTA (row block, K split), warp (K slice wk, row tile wr), unit, k16 step j, lane
    (g, t), slot (kh, h, p) = register 2 kh + h, half p (see _rd_dims)."""
    shape, perm = _rd_dims(g)
    return t.reshape(shape).permute(perm).reshape(g["G"], g["nw"], g["ku"], 4, 32, 8)


def _rd_unorder(v, g):
    shape, perm = _rd_dims(g)
    inv = [perm.index(i) for i in range(len(perm))]
    return v.reshape([shape[i] for i in perm]).permute(inv).reshape(g["n"], g["k"])


def _rd_lay(words, g):
    """[GW, KU, LINES, 32, 4] u32 words -> the stream in the geometry's order (flat)."""
    if g["order"] == 0:
        words = words.permute(1, 0, 2, 3, 4)
    return words.reshape(-1)


def _rd_unlay(flat, g):
    L = g["lines"]
    if g["order"] == 0:
        return flat.reshape(g["ku"], g["GW"], L, 32, 4).permute(1, 0, 2, 3, 4)
    return flat.reshape(g["GW"], g["ku"], L, 32, 4)


def rd_pack(w, geo, fmt=1, b2=None, kperm=0):
    """Pack a BF16 weight [N, K] for the rd geometry; lossless. fmt 1: 12-bit with per-warp XOR escape lists (raises
    ValueError if a warp has more than PC2_RD_ESC_PER_WARP escapes); fmt 0: the BF16 twin (raw fragments)."""
    import torch

    n, k = w.shape
    g = rd_geom(n, k, geo, fmt, kperm)
    if not g["ok"]:
        raise ValueError(f"rd: geometry {geo} kperm {kperm} does not fit {n} x {k}")
    bits = pc2_bits(w)
    if b2 is None:
        b2 = pc2_b2(bits) if fmt else 0
    o = _rd_order(bits, g).to(torch.int64)  # [G, NW, KU, 4, 32, 8]
    del bits
    GW, KU = g["GW"], g["ku"]
    nesc, worst = 0, 0
    if not fmt:
        regs = o[..., 0::2] | (o[..., 1::2] << 16)  # [G, NW, KU, 4 (line = step), 32, 4]
        words = regs.reshape(GW, KU, 4, 32, 4)
        esc = torch.zeros((1,), dtype=torch.int32, device=w.device)
    else:
        e = (o >> 7) & 0xFF
        inw = (e >= 2 * b2) & (e <= 2 * b2 + 15)
        L = o & 0xFF
        Sg = o >> 15
        C = torch.where(inw, ((o >> 8) & 0x7F) - b2, torch.zeros_like(o))
        l0, l1, nw = _pc2_words12(L, Sg, C)  # [G, NW, KU, 4, 32]
        line0 = torch.stack([l0[:, :, :, 0], l1[:, :, :, 0], l0[:, :, :, 1], l1[:, :, :, 1]], dim=-1)
        line1 = torch.stack([l0[:, :, :, 2], l1[:, :, :, 2], l0[:, :, :, 3], l1[:, :, :, 3]], dim=-1)
        line2 = torch.stack([nw[:, :, :, 0], nw[:, :, :, 1], nw[:, :, :, 2], nw[:, :, :, 3]], dim=-1)
        words = torch.stack([line0, line1, line2], dim=3).reshape(GW, KU, 3, 32, 4)
        del l0, l1, nw, line0, line1, line2, L, Sg, C
        # escapes: (warp, step u, lane, register 4 j + slot / 2, half slot & 1, xor of exponent-high with B2)
        idx = (~inw).nonzero()
        esc = torch.full((GW, PC2_RD_ESC_PER_WARP), -1, dtype=torch.int64, device=w.device)
        nesc = int(idx.shape[0])
        if nesc:
            bb, ww, uu, jj, ll, ss = idx.unbind(1)
            val = o[bb, ww, uu, jj, ll, ss]
            xor = ((val >> 8) & 0x7F) ^ b2
            ent = (uu << 17) | (ll << 12) | ((4 * jj + (ss >> 1)) << 8) | ((ss & 1) << 7) | xor
            gw = bb * g["nw"] + ww
            key = gw * (1 << 32) + ent
            order = torch.argsort(key)
            gw, ent = gw[order], ent[order]
            cnt = torch.bincount(gw, minlength=GW)
            worst = int(cnt.max())
            if worst > PC2_RD_ESC_PER_WARP:
                raise ValueError(f"rd: a warp has {worst} escapes (> {PC2_RD_ESC_PER_WARP})")
            start = torch.cumsum(cnt, 0) - cnt
            pos = torch.arange(nesc, device=w.device) - start[gw]
            esc[gw, pos] = ent
        esc = _pc2_i32(esc.reshape(-1) & 0xFFFFFFFF)
        del inw, e
    buf = _pc2_i32(_rd_lay(words, g))
    del o, words
    meta = ("rd", n, k, g["wr"], g["wk"], g["ku"], g["S"], g["order"], int(fmt), int(b2), g["G"], nesc, worst, int(kperm))
    return {"buf": buf.contiguous(), "esc": esc.contiguous(), "meta": meta}


def rd_meta_geom(meta):
    _, n, k, wr, wk, ku, S, order, fmt = meta[:9]
    return rd_geom(n, k, (wr, wk, ku, S, 0, 1, order), fmt, meta[13] if len(meta) > 13 else 0)


def rd_unpack(pk):
    """The weight bits [N, K] (int32) an rd pack holds: decoded as the kernel decodes (decode8, then the XOR list)."""
    import torch

    meta = pk["meta"]
    g = rd_meta_geom(meta)
    b2 = meta[9]
    words = _rd_unlay(pk["buf"].to(torch.int64) & 0xFFFFFFFF, g)  # [GW, KU, LINES, 32, 4]
    GW, KU = g["GW"], g["ku"]
    if not g["fmt"]:
        regs = words  # [GW, KU, 4 (step), 32, 4 (register)]
    else:
        frs = []
        for j in range(4):
            lw = words[:, :, 0 if j < 2 else 1]
            frs.append(torch.stack(pc2_decode8(lw[..., 2 * (j & 1)], lw[..., 2 * (j & 1) + 1], words[:, :, 2][..., j],
                                               b2 * 0x01010101), dim=-1))
        regs = torch.stack(frs, dim=2)  # [GW, KU, 4, 32, 4]
        esc = pk["esc"].to(torch.int64) & 0xFFFFFFFF
        esc = esc.reshape(GW, PC2_RD_ESC_PER_WARP)
        valid = esc != 0xFFFFFFFF
        if bool(valid.any()):
            gw = torch.arange(GW, device=esc.device)[:, None].expand_as(esc)[valid]
            ent = esc[valid]
            u, lane = ent >> 17, (ent >> 12) & 31
            reg, half, xor = (ent >> 8) & 15, (ent >> 7) & 1, ent & 0x7F
            j, r = reg >> 2, reg & 3
            regs = regs.clone()
            for hf in (0, 1):  # a register can hold two escapes (one per half): one indexed XOR per half
                sel = half == hf
                regs[gw[sel], u[sel], j[sel], lane[sel], r[sel]] ^= xor[sel] << (8 + 16 * hf)
    slots = torch.stack([regs & 0xFFFF, (regs >> 16) & 0xFFFF], dim=-1)  # [GW, KU, 4, 32, 4, 2]
    slots = slots.reshape(g["G"], g["nw"], KU, 4, 32, 8)
    return _rd_unorder(slots, g).to(torch.int32).contiguous()


PC2_FAM = {"rd": 0, "rdx": 1, "rds": 2, "rdw": 3}


def rdf_cfg(meta, m, fam=0, st=1, xlead=0, xm=0, red=None, mode=0):
    """The 16-int launch configuration of okc_pc2's rd_run (planned and checked by rd_plan in _PC2_HOST)."""
    _, n, k, wr, wk, ku, S, order, fmt, b2, G = meta[:11]
    kperm = meta[13] if len(meta) > 13 else 0
    if red is None:
        red = 0 if S == 1 else 2
    return [int(fam), int(m), wr, wk, ku, S, int(red), fmt, int(st), int(xlead), int(xm), int(mode), order, kperm,
            b2 * 0x01010101, G]


def rd_cfg(meta, m, st=2, red=None, mode=0, xl1=0):
    return rdf_cfg(meta, m, 0, st, 0, xl1, red, mode)


def rd_launch(mod, x, pk, out, err, st=2, red=None, pdl=False, mode=0, stamps=None, xl1=0):
    """out = x @ W^T through rd_kernel; 0 when launched, else the error code."""
    cfg = rd_cfg(pk["meta"], x.shape[0], st, red, mode, xl1)
    st_t = stamps if stamps is not None else err[:0]
    return int(mod.rd_run(pk["buf"], pk["esc"], x, out, err, st_t, cfg, bool(pdl)))


def rdf_launch(mod, x, pk, out, err, pdl=False, mode=0, stamps=None, la=None):
    """out = x @ W^T through the family kernel of pk["launch"] = (fam, st, xlead, xm, red); 0 when launched."""
    fam, st_, xlead, xm, red = pk["launch"] if la is None else la
    cfg = rdf_cfg(pk["meta"], x.shape[0], fam, st_, xlead, xm, red, mode)
    st_t = stamps if stamps is not None else err[:0]
    return int(mod.rd_run(pk["buf"], pk["esc"], x, out, err, st_t, cfg, bool(pdl)))


# rd geometries per layer key: name -> (WR, WK, KU, S, RED, ST, ORDER) (all CTAs co-resident in one wave)
PC2_RD_GEOM = {
    "qkv_gate": {"qa": (1, 4, 8, 4, 2, 2, 0), "qd": (1, 2, 16, 4, 2, 2, 0)},
    "o": {"oa": (4, 8, 2, 1, 0, 1, 0), "ob": (1, 8, 2, 1, 0, 1, 0), "od": (1, 4, 4, 1, 0, 2, 0), "oe": (2, 4, 4, 1, 0, 1, 0)},
    "pooler": {"pa": (2, 16, 8, 1, 0, 1, 0), "pb": (1, 16, 8, 1, 0, 1, 0), "pc": (1, 8, 16, 1, 0, 2, 0),
               "pd": (1, 4, 16, 2, 2, 2, 0)},
    "unpooler_s": {"sa": (1, 8, 2, 4, 2, 2, 0), "sb": (1, 16, 2, 2, 2, 2, 0), "sd": (2, 8, 2, 4, 2, 2, 0),
                   "sc": (1, 16, 4, 1, 0, 2, 0)},
    "unpooler": {"ua": (2, 4, 16, 1, 0, 2, 0), "uc": (1, 4, 16, 1, 0, 2, 0)},
}
# rdx / rds geometries per layer key: name -> (WR, WK, KU, S, ORDER); rds needs WR 2 / 4 (row warps sharing x tiles)
PC2_RDX_GEOM = {
    "qkv_gate": {"xa": (1, 4, 8, 4, 0), "xb": (2, 4, 16, 2, 0), "xc": (2, 2, 16, 4, 0)},
    "o": {"xa": (2, 4, 4, 1, 0), "xb": (1, 4, 4, 1, 0), "xc": (4, 2, 8, 1, 0)},
    "pooler": {"xa": (1, 8, 16, 1, 0), "xb": (2, 4, 16, 2, 0), "xc": (4, 2, 16, 4, 0), "xe": (2, 4, 32, 1, 0)},
    "unpooler": {"xa": (2, 4, 16, 1, 0), "xc": (4, 2, 16, 2, 0), "xd": (1, 4, 16, 1, 0)},
}
# rdw geometries per layer key: name -> (NWG warpgroups along K, KU, S, ORDER); CTA = 64 rows x K / S
PC2_RDW_GEOM = {
    "qkv_gate": {"wa": (2, 16, 4, 0)},
    "o": {"wa": (4, 4, 1, 0), "wb": (2, 8, 1, 0)},
    "pooler": {"wa": (4, 16, 2, 0), "wb": (2, 16, 4, 0)},
    "unpooler": {"wa": (4, 16, 1, 0), "wb": (2, 16, 2, 0)},
}
# Dispatch: layer key -> ((max m, pick), ...). A pick is
#   ("rd", geo, fmt, ST, RED, ORDER[, KPERM, XL1])  rd_kernel on PC2_RD_GEOM[key][geo]
#   ("rdx", geo, RING, XLEAD, XL1, KPERM)           rdx_kernel on PC2_RDX_GEOM[key][geo]
#   ("rds", geo, XCA)                                rds_kernel on PC2_RDX_GEOM[key][geo] (KPERM 1)
#   ("rdw", geo, WD)                                 rdw_kernel on PC2_RDW_GEOM[key][geo] (KPERM 2)
#   ("ring", decomposition) | None (the v35 path) | ("any", pick, pick, ..): the guard keeps the fastest that passes.
# m <= 1: lab_comp2 1d28f1dac4af41a1's picks (proven in v36 / v47); m 2..32: lab_comp4 fb4c42678a264b31's "[lab] pick"
# lines verbatim (rd with the sector K order and L1 x up to 16 tokens, rdw at pooler / unpooler 9..32, o on v35 above 1).
PC2_PICKS = {
    "qkv_gate": ((1, ("rd", "qa", 1, 1, 2, 0)), (8, ("rd", "qa", 1, 1, 2, 0, 1, 1)),
                 (16, ("rd", "qa", 1, 1, 2, 0, 1, 1)), (32, None)),
    "o": ((1, ("rd", "oa", 1, 1, 0, 0)), (8, None), (16, None), (32, None)),
    "pooler": ((1, ("rd", "pa", 1, 1, 0, 0)), (8, ("rd", "pa", 1, 1, 0, 0, 1, 1)), (16, ("rdw", "wa", 2)),
               (32, ("rdw", "wa", 2))),
    "unpooler_s": ((1, ("rd", "sb", 1, 1, 2, 0)), (8, ("rd", "sb", 1, 1, 2, 0, 1, 1))),
    "unpooler": ((16, ("rdw", "wa", 2)), (32, ("rdw", "wa", 2))),
}
PC2_GUARD = True          # prepare() keeps a pick only if it beats the v35 path on this GPU by PC2_GUARD_GAIN
PC2_GUARD_GAIN = 0.02
PC2_REPS = 15
PC2_FLUSH_FLOATS = 64 << 20
PC2_SCORED_M = (1, 8, 16, 32)
PC2_RACE_TRIALS = 8       # the L1 x race test (picks that read x through L1): trials per candidate
PC2_RACE_SPIN_NS = 20000
_PC2_TEST_CPU = False     # local CPU dry runs only (a faked extension); never set in a submission


class _Pc2Gpu:
    """Judge-style timing: one CUDA graph per variant, a 256 MB flush read before every replay, the median of the
    replays, the trivial graph's time subtracted."""

    def __init__(self, dev):
        import statistics

        self._median = statistics.median
        self.flush = torch.empty((PC2_FLUSH_FLOATS,), dtype=torch.float32, device=dev)
        self.flush.zero_()
        self.ev0 = torch.cuda.Event(enable_timing=True)
        self.ev1 = torch.cuda.Event(enable_timing=True)
        self.base = 0.0
        self.base = self.time(self.capture(lambda: self.flush[:1].add_(0)), 21)

    def capture(self, fn):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def time(self, g, reps=PC2_REPS):
        ts = []
        for _ in range(reps):
            self.flush.sum()
            self.ev0.record()
            g.replay()
            self.ev1.record()
            torch.cuda.synchronize()
            ts.append(self.ev0.elapsed_time(self.ev1) * 1000.0)
        return self._median(ts) - self.base

    def close(self):
        self.flush = None


def _pc2_input(m, k, seed, dev, outliers=False):
    """x like the task's generate_input: standard normal, ~1 row in 8 a single power of two, outliers optional."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, k), generator=gen, device=dev)
    if outliers:
        idx = torch.randperm(k, generator=gen, device=dev)[: max(1, k // 100)]
        x[:, idx] *= 30
    probes = torch.rand((m,), generator=gen, device=dev) < 1 / 8
    if m >= 8:
        probes[torch.randint(m, (1,), generator=gen, device=dev)] = True
    cols = torch.randint(k, (m,), generator=gen, device=dev)
    signs = torch.randint(2, (m,), generator=gen, device=dev) * 2 - 1
    powers = torch.randint(3, 8, (m,), generator=gen, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (signs * 2.0 ** powers).float()[:, None])
    return torch.where(probes[:, None], spike, x).to(torch.bfloat16)


def _pc2_errs(out, x, wd):
    """(finite, rel L2, worst row, worst probe row) vs the FP64 reference x @ W^T (the task's checks)."""
    ref = x.double() @ wd.t()
    o = out.double()
    if not bool(torch.isfinite(o).all()):
        return False, float("inf"), float("inf"), float("inf")
    d = o - ref
    rel = float(d.norm() / ref.norm().clamp(min=1e-300))
    rows = ref.norm(dim=-1)
    worst = float((d.norm(dim=-1) / torch.maximum(rows, (0.1 * rows.mean()).clamp(min=1e-12))).max())
    pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
    probe = 0.0
    if len(pr):
        probe = float(((o[pr] - ref[pr]).norm(dim=-1) / ref[pr].norm(dim=-1).clamp(min=1e-30)).max())
    return True, rel, worst, probe


def _pc2_err_frac(e):
    """The largest fraction of a task bound (rel 1e-2, row 5e-2, probe 1e-3) an output uses."""
    fin, rel, worst, probe = e
    return float("inf") if not fin else max(rel / 1e-2, worst / 5e-2, probe / 1e-3)


def _pc2_onehot(run, w, m, dev):
    """Every input column through the kernel as one-hot rows (m per launch): output row i must be column k0 + i of W,
    bit for bit (the exact product with 1.0; the FP64 reference rounds to it). Returns (columns, mismatches)."""
    n, k = w.shape
    bad = 0
    for k0 in range(0, k, m):
        cols = torch.arange(k0, min(k, k0 + m), device=dev)
        mm = len(cols)
        x = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        x[torch.arange(mm, device=dev), cols] = 1.0
        out = run(x)
        ref = w[:, k0:k0 + mm].t()
        a, b = out[:mm].view(torch.int16), ref.contiguous().view(torch.int16)
        same = (a == b) | (torch.isnan(out[:mm]) & torch.isnan(ref))
        bad += int((~same).sum())
    return k, bad


def _pc2_race(mod, run, k, m, dev, trials=None):
    """The L1 x race test (x is the previous kernel's output). Per trial: x <- A, run (x's lines may now sit in the
    L1s), then a producer that spins and then writes x <- B with the consumer launched right behind it under PDL
    (resident and waiting while x changes): its output must equal, bit for bit, the same kernel's output on a fresh B.
    Returns the number of mismatching trials."""
    trials = PC2_RACE_TRIALS if trials is None else trials
    x = torch.empty((m, k), device=dev, dtype=torch.bfloat16)
    xf = torch.empty_like(x)
    bad = 0
    for tr in range(trials):
        sa, sb = 7001 + 2 * tr, 7002 + 2 * tr
        if int(mod.poke_run(xf, sb, 0, 132)) != 0:
            raise RuntimeError("poke refused")
        ref = run(xf)
        mod.poke_run(x, sa, 0, 132)
        run(x)
        mod.poke_run(x, sb, PC2_RACE_SPIN_NS, 132)
        o = run(x, True)
        torch.cuda.synchronize()
        bad += int(not torch.equal(o.view(torch.int16), ref.view(torch.int16)))
    return bad


def _pc2_pick_info(key, pick):
    """(name, pack geometry (WR, WK, KU, S, ORDER, KPERM, fmt), launch (fam, st, xlead, xm, red)) of a family pick."""
    fam = pick[0]
    if fam == "rd":
        _, geo, fmt, st_, red, order = pick[:6]
        kperm, xl1 = (int(pick[6]), int(pick[7])) if len(pick) > 7 else (0, 0)
        g = PC2_RD_GEOM[key][geo]
        pg, la = (g[0], g[1], g[2], g[3], int(order), kperm, int(fmt)), (0, int(st_), 0, xl1, int(red))
    elif fam == "rdx":
        _, geo, ring, xlead, xl1, kperm = pick
        g = PC2_RDX_GEOM[key][geo]
        pg, la = (g[0], g[1], g[2], g[3], g[4], int(kperm), 1), (1, int(ring), int(xlead), int(xl1), None)
    elif fam == "rds":
        _, geo, xca = pick
        g = PC2_RDX_GEOM[key][geo]
        pg, la = (g[0], g[1], g[2], g[3], g[4], 1, 1), (2, 2, 0, int(xca), None)
    elif fam == "rdw":
        _, geo, wd = pick
        g = PC2_RDW_GEOM[key][geo]
        pg, la = (4, g[0], g[1], g[2], g[3], 2, 1), (3, int(wd), 0, 0, None)
    else:
        raise ValueError(f"pc2: unknown pick {pick!r}")
    if la[4] is None:
        la = la[:4] + (0 if pg[3] == 1 else 2,)
    name = f"{key}:{fam}:" + "x".join(str(v) for v in pg) + ":" + "x".join(str(v) for v in la)
    return name, pg, la


def _pc2_pack_geo(pg, w, twin_ok):
    """(pack, note) of the rd stream of pack geometry pg on weight w; a 12-bit pack whose escape lists overflow falls
    back to the BF16 twin when the kernel has one (rd), else (None, why)."""
    wr, wk, ku, S, order, kperm, fmt = pg
    geo = (wr, wk, ku, S, 0, 1, order)
    try:
        return rd_pack(w, geo, fmt=fmt, kperm=kperm), ""
    except ValueError as e:
        if not fmt or not twin_ok:
            return None, str(e)[:80]
        return rd_pack(w, geo, fmt=0, kperm=kperm), f"12-bit refused ({str(e)[:60]}): BF16 twin"


def _pc2_run_pk(mod, x, pk, out, err, pdl=False):
    if pk["meta"][0] == "rd":
        return rdf_launch(mod, x, pk, out, err, pdl=pdl)
    return pc2_launch(mod, x, pk, out, err, pdl=pdl)


def _pc2_unpack_any(pk):
    return rd_unpack(pk) if pk["meta"][0] == "rd" else pc2_unpack(pk)


def _pc2_resident_ok(mod, pk, m):
    meta = pk["meta"]
    if meta[0] == "rd":
        fam, st_, xlead, xm, red = pk["launch"]
        return int(mod.rd_resident(rdf_cfg(meta, m, fam, st_, xlead, xm, red))) >= meta[10]
    return int(mod.pc2_resident(pc2_cfg(meta, m))) >= meta[13]


def _pc2_candidate(mod, st, key, pick, w, wd, ms, max_m, packs):
    """One candidate through the correctness gates: (name, pack, note, why, checks); why "" = passed. Packs are shared by
    candidates of the same geometry (packs: geometry -> (pack, note, unpack ok))."""
    dev = w.device
    n, k = w.shape
    if pick[0] == "ring":
        name = f"{key}:ring:{pick[1]}"
        pk = st.get("pc2:" + name)
        if pk is None:
            pk = pc2_pack(w, PC2_DECOMP[key][pick[1]])
            if pk["meta"][15] > PC2_ESC_FRAC_MAX * w.numel():
                return name, None, "", f"{pk['meta'][15]} escapes", ""
        ok_unpack = bool(torch.equal(_pc2_unpack_any(pk), pc2_bits(w)))
        note = ""
    else:
        name, pg, la = _pc2_pick_info(key, pick)
        pk = st.get("pc2:" + name)
        note = ""
        ok_unpack = True
        if pk is None:
            if pg not in packs:
                base, nt = _pc2_pack_geo(pg, w, la[0] == 0)
                packs[pg] = (base, nt, base is not None and bool(torch.equal(rd_unpack(base), pc2_bits(w))))
            base, note, ok_unpack = packs[pg]
            if base is None:
                return name, None, note, f"not packed ({note})", ""
            if not base["meta"][8] and la[3]:
                la = la[:3] + (0,) + la[4:]  # the BF16 twin reads x L2-only (no L1 twin kernel)
            pk = {"buf": base["buf"], "esc": base["esc"], "meta": base["meta"], "launch": la}
    if not ok_unpack:
        return name, None, note, "unpack mismatch", ""
    if not all(_pc2_resident_ok(mod, pk, m) for m in ms):
        return name, None, note, "not one wave", ""

    def run(x, pdl=False, pk=pk):
        o = torch.empty((x.shape[0], n), device=dev, dtype=torch.bfloat16)
        code = _pc2_run_pk(mod, x, pk, o, st["pc2_err"], pdl=pdl)
        if code != 0:
            raise RuntimeError(f"launch refused ({code})")
        return o
    worst = 0.0
    for m in ms:
        for seed, outl in ((11 + m, False), (12 + m, True)):
            x = _pc2_input(m, k, seed, dev, outliers=outl)
            for pdl in (False, True):
                worst = max(worst, _pc2_err_frac(_pc2_errs(run(x, pdl), x, wd)))
    cols, bad = _pc2_onehot(run, w, 8 if max_m <= 8 else (16 if max_m <= 16 else 32), dev)
    race = -1
    la = pk.get("launch")
    if la is not None and la[3] and la[0] in (0, 1, 2):  # x through L1: the PDL race test
        race = _pc2_race(mod, run, k, max_m, dev)
    torch.cuda.synchronize()
    if int(st["pc2_err"].abs().sum()) != 0:
        why = f"kernel error word {st['pc2_err'].tolist()}"
        st["pc2_err"].zero_()
    elif worst > 0.5 or bad:
        why = f"checks: {worst:.2f} of the bound, one-hot mismatches {bad}"
    elif race > 0:
        why = f"L1 race test: {race} of {PC2_RACE_TRIALS} trials stale"
    else:
        why = ""
    chk = f"checks {worst:.2f} of the bound, one-hot {cols} cols exact" + (
        f", L1 race test 0/{PC2_RACE_TRIALS} stale" if race == 0 else "")
    return name, pk, note, why, chk


def _pc2_prepare(st, weights, picks=None, guard=None):
    """Build st["pc2_use"] and the packs. Every candidate is packed, proven bit-exact on the device, checked for
    one-wave residency, run through FP64 random checks (PDL on and off) and a one-hot sweep of every input column,
    race-tested when it reads x through L1, and (PC2_GUARD) timed against the v35 path; a range keeps its fastest
    passing candidate if that beats the v35 path by PC2_GUARD_GAIN, else stays on v35. Never raises."""
    import time

    t0 = time.time()
    st["pc2_use"] = {}
    picks = PC2_PICKS if picks is None else picks
    guard = PC2_GUARD if guard is None else guard
    dev = st["ws"].device
    if (dev.type != "cuda" and not _PC2_TEST_CPU) or not picks:
        return
    try:
        mod = _pc2_module()
    except Exception as exc:  # noqa: BLE001
        print(f"[pc2] extension unavailable, v35 path everywhere: {exc!r}"[:400], flush=True)
        return
    st["pc2_err"] = torch.zeros((4,), dtype=torch.int32, device=dev)
    env = None
    lines = []
    try:
        env = _Pc2Gpu(dev) if guard else None
        for key, ranges in picks.items():
            layer, rows = PC2_LAYER_ROWS[key]
            w = st[layer] if rows is None else st[layer][:rows].contiguous()
            wd = w.double()
            n, k = w.shape
            packs = {}
            out_ranges = []
            lo = 1
            for max_m, pick in ranges:
                rep = max([m for m in PC2_SCORED_M if lo <= m <= max_m] or [max_m])
                ms = sorted({lo, rep, max_m})
                lo = max_m + 1
                alts = () if pick is None else (tuple(pick[1:]) if pick[0] == "any" else (pick,))
                if not alts:
                    out_ranges.append((max_m, None))
                    continue
                x = _pc2_input(rep, k, 77, dev)
                cfgd = {"m": rep, "n": n, "k": k, "layer": layer}
                tp = None
                best = None  # (time, name, pk)
                for alt in alts:
                    name = repr(alt)
                    try:
                        name, pk, note, why, chk = _pc2_candidate(mod, st, key, alt, w, wd, ms, max_m, packs)
                        if not why and env is not None:
                            hold = []
                            if tp is None:
                                # written as kernel_fn({...}) so the layer builder's rename reaches it (_proj_kernel_fn)
                                gp = env.capture(lambda: hold.append(kernel_fn({"x": x, "config": cfgd}, st)))
                                tp = (env.time(gp) + env.time(gp)) / 2
                                del gp

                            def run1(pk=pk):
                                o = torch.empty((rep, n), device=dev, dtype=torch.bfloat16)
                                hold.append(o)
                                return _pc2_run_pk(mod, x, pk, o, st["pc2_err"])
                            gc = env.capture(run1)
                            tc = (env.time(gc) + env.time(gc)) / 2
                            del gc, hold
                            gain = tp / max(tc, 1e-9) - 1.0
                            lines.append(f"[pc2] {key} m<={max_m} {name} {tc:.2f} us vs v35 {tp:.2f} ({100 * gain:+.1f}%)"
                                         f"{' ' + note if note else ''}; {chk}")
                            if best is None or tc < best[0]:
                                best = (tc, name, pk)
                        elif not why:
                            best = best or (0.0, name, pk)
                        if why:
                            lines.append(f"[pc2] {key} m<={max_m} {name}: out ({why})")
                    except Exception as exc:  # noqa: BLE001
                        lines.append(f"[pc2] {key} m<={max_m} {name}: out (failed: {exc!r})"[:220])
                        try:
                            torch.cuda.synchronize()
                        except Exception:  # noqa: BLE001
                            pass
                chosen = None
                if best is not None and (env is None or tp / max(best[0], 1e-9) - 1.0 >= PC2_GUARD_GAIN):
                    chosen = best[1]
                    st["pc2:" + chosen] = best[2]
                lines.append(f"[pc2] {key} m<={max_m}: " + (f"{chosen}" if chosen else "v35 path") +
                             (f" ({best[0]:.2f} vs {tp:.2f} us)" if best is not None and tp is not None else ""))
                out_ranges.append((max_m, chosen))
            del wd, packs
            if any(nm is not None for _, nm in out_ranges):
                st["pc2_use"][key] = tuple(out_ranges)
        # drop packs no range uses
        used = {nm for rng in st["pc2_use"].values() for _, nm in rng if nm}
        for kk in [kk for kk in st if kk.startswith("pc2:") and kk[4:] not in used]:
            del st[kk]
    except Exception as exc:  # noqa: BLE001
        st["pc2_use"] = {}
        lines.append(f"[pc2] aborted, v35 path everywhere: {exc!r}"[:300])
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if env is not None:
            env.close()
        torch.cuda.empty_cache()
    for line in lines:
        print(line, flush=True)
    print(f"[pc2] {sum(1 for r in st['pc2_use'].values() for _, nm in r if nm)} compressed ranges; build "
          f"{_PC2_MODULE.get('seconds', 0.0):.0f} s, prepare {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# rt: the FP32 router GEMV for up to 8 tokens (rt_kernel: exact FP32 weights, FP32 FMA accumulation, one CTA per row,
# the whole matrix requested before the PDL wait). st["pc2_rt_w"] holds the FP32 weight (a tensor in the state);
# st["pc2_rt"] = ((max m, on), ...) plain values. Above 8 tokens (and wherever it is off) the v35_lt router runs.
PC2_RT_PICKS = ()  # lab_comp2: the FP32 GEMV tied v35_lt at m 1 (+0.3%) and lost at m 8 (+153%): off
PC2_RT_TOL_FRAC = 0.25  # of the router's 1e-4 bound


def _pc2_rt_call(x, st):
    use = st.get("pc2_rt")
    mod = _PC2_MODULE.get("mod")
    if not use or mod is None or "pc2_rt_w" not in st:
        return None
    m = x.shape[0]
    on = False
    for max_m, flag in use:
        if m <= max_m:
            on = flag
            break
    w = st["pc2_rt_w"]
    if (not on or x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != w.shape[1] or x.stride(1) != 1
            or x.stride(0) % 4 or x.data_ptr() % 8):
        return None
    out = torch.empty((m, w.shape[0]), device=x.device, dtype=torch.float32)
    if int(mod.rt_run(w, x, out, False)) != 0:
        return None
    return out


def _pc2_rt_errs(out, x, wd):
    ref = x.double() @ wd.t()
    o = out.double()
    if not bool(torch.isfinite(o).all()):
        return float("inf")
    d = o - ref
    rel = float(d.norm() / ref.norm().clamp(min=1e-300))
    rows = ref.norm(dim=-1)
    worst = float((d.norm(dim=-1) / torch.maximum(rows, (0.1 * rows.mean()).clamp(min=1e-12))).max())
    pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
    probe = 0.0
    if len(pr):
        probe = float(((o[pr] - ref[pr]).norm(dim=-1) / ref[pr].norm(dim=-1).clamp(min=1e-30)).max())
    return max(rel / 1e-4, worst / 5e-4, probe / 1e-3)


def _pc2_prepare_router(st, weights, guard=None):
    """st["pc2_rt"] / st["pc2_rt_w"]: the FP32 router GEMV where it is correct (FP64 checks, PDL on and off) and (guard)
    faster than the v35_lt router on this GPU. Never raises."""
    guard = PC2_GUARD if guard is None else guard
    st["pc2_rt"] = ()
    dev = st["ws"].device
    mod = _PC2_MODULE.get("mod")
    if (dev.type != "cuda" and not _PC2_TEST_CPU) or mod is None or not PC2_RT_PICKS:
        return
    lines = []
    env = None
    try:
        w = weights["router"].contiguous().float()
        wd = w.double()
        n, k = w.shape
        st["pc2_rt_w"] = w
        env = _Pc2Gpu(dev) if guard else None
        res = []
        lo = 1
        for max_m, flag in PC2_RT_PICKS:
            ms = sorted({lo, max_m})
            lo = max_m + 1
            why = "" if flag else "off"
            if flag:
                worst = 0.0
                for m in ms:
                    for seed, outl in ((31 + m, False), (32 + m, True)):
                        x = _pc2_input(m, k, seed, dev, outliers=outl)
                        for pdl in (False, True):
                            o = torch.empty((m, n), device=dev, dtype=torch.float32)
                            if int(mod.rt_run(w, x, o, pdl)) != 0:
                                raise RuntimeError("rt launch refused")
                            worst = max(worst, _pc2_rt_errs(o, x, wd))
                torch.cuda.synchronize()
                if worst > PC2_RT_TOL_FRAC:
                    why = f"checks {worst:.2f} of the bound"
                elif env is not None:
                    x = _pc2_input(max_m, k, 99, dev)
                    o = torch.empty((max_m, n), device=dev, dtype=torch.float32)
                    hold = []
                    gp = env.capture(lambda: hold.append(kernel_fn({"x": x, "config": {"m": max_m, "n": n, "k": k,
                                                                                        "layer": "router"}}, st)))
                    gc = env.capture(lambda: hold.append(mod.rt_run(w, x, o, False)))
                    tp = (env.time(gp) + env.time(gp)) / 2
                    tc = (env.time(gc) + env.time(gc)) / 2
                    del gp, gc, hold
                    lines.append(f"[pc2] router m<={max_m} FP32 GEMV {tc:.2f} us vs v35_lt {tp:.2f} "
                                 f"({100 * (tp / max(tc, 1e-9) - 1):+.1f}%); checks {worst:.3f} of the bound")
                    if tc > tp * (1 - PC2_GUARD_GAIN):
                        why = "not faster"
            if why:
                lines.append(f"[pc2] router m<={max_m}: v35_lt ({why})")
            res.append((max_m, not why))
        st["pc2_rt"] = tuple(res)
        if not any(on for _, on in res):
            st.pop("pc2_rt_w", None)
            st["pc2_rt"] = ()
    except Exception as exc:  # noqa: BLE001
        st["pc2_rt"] = ()
        st.pop("pc2_rt_w", None)
        lines.append(f"[pc2] router GEMV off: {exc!r}"[:200])
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if env is not None:
            env.close()
    for line in lines:
        print(line, flush=True)





# ======================================================================================
# cuBLASLt picks for the BF16 layers at the scored verify shapes (m = 128 / 256): split-K = 1, one kernel only
# (v35c; from lab_lt2's search).
#
# prepare() times, on the judge's own GPU (cold-L2 CUDA graphs, judge-style), F.linear against: the LT_SEED
# configurations (rebuilt with cublasLtMatmulAlgoInit + config attributes; used only when the loaded cuBLASLt
# version equals LT_SEED_VERSION, the version the lab measured them on) and the heuristic's first LT_HEUR results
# for each of the four layouts (a split-K result only as its split-1 rebuild). Every candidate must have split-K 1
# and launch exactly one kernel and no other graph node (lt_nodes: one call captured alone on a private stream),
# so no splitKreduce kernel lands on the layer's critical path. The fastest correct one (FP64 reference, task
# bounds, an outlier input too) is kept if it beats F.linear by LT_MIN_GAIN in 2 interleaved final passes; else
# that shape stays on F.linear.
#
# Layout codes (lay = opa + 2 * row): cW (0) column-major problem on W as given (op T, as F.linear), cWt (1) on a
# contiguous transposed copy state[layer + "_t"] (a lossless BF16 repack, op N), rW (2) / rWt (3) the same with
# CUBLASLT_ORDER_ROW on x, the weight and out. state["lt"] maps "layer:m" to (lay, 8 algorithm words): plain ints,
# rebuilt into a cublasLtMatmulAlgo_t per call; the workspace is state["lt_ws"].
#
# What falls back to F.linear, exactly:
#   - in prepare(): an extension build or load failure (including no already-loaded libcublasLt: the extension
#     only binds the copy torch loaded, RTLD_NOLOAD), a search error (host exception) for a shape, a candidate whose
#     launch is refused, whose capture shows more than one kernel, or whose replayed output fails the checks;
#   - per call: a clean refusal only, i.e. a non-zero cublasLtMatmul status returned before anything is launched
#     (or a missing extension / transposed copy / unaligned or non-contiguous x, checked on the host first).
# Not covered: a C++ exception from the extension propagates; a device fault during a replay is a sticky CUDA error
# that no fallback can repair. prepare() therefore launches, captures and replays every kept pick before using it.
# Other token counts above 64 use F.linear, as v33_ns.

LT_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")
LT_MS = (128, 256)
LT_LAYS = (0, 1, 2, 3)
LT_LAY_NAMES = ("cW", "cWt", "rW", "rWt")
# lab_lt2's '[lab] seed' lines: "layer:m" -> [(lay, id, tile, stages, splitk, red, swz, custom, inner, cluster), ...]
# from lab_lt2 check b0978ed53cb84558 (2026-10-24; split-K 1 only, single-kernel graphs)
LT_SEED_VERSION = 130101  # the cublasLt version these seeds were measured on
LT_SEED = {
    "qkv_gate:128": [(0, 66, 104, 35, 1, 0, 0, 0, 0, 2), (3, 66, 15, 35, 1, 0, 0, 2, 0, 6), (1, 66, 15, 35, 1, 0, 0, 0, 0, 6), (1, 66, 15, 35, 1, 0, 0, 2, 0, 6)],
    "o:128": [(3, 66, 18, 35, 1, 0, 0, 4, 0, 5), (2, 66, 18, 35, 1, 0, 0, 4, 0, 5), (1, 66, 18, 35, 1, 0, 0, 6, 0, 5)],
    "pooler:128": [(1, 66, 15, 35, 1, 0, 0, 6, 0, 5), (1, 66, 15, 35, 1, 0, 0, 4, 0, 5), (3, 66, 15, 35, 1, 0, 0, 6, 0, 5)],
    "unpooler:128": [(3, 66, 18, 35, 1, 0, 0, 6, 0, 5), (1, 66, 18, 35, 1, 0, 0, 4, 0, 2), (1, 66, 18, 35, 1, 0, 0, 3, 0, 5)],
    "qkv_gate:256": [(0, 66, 124, 35, 1, 0, 0, 0, 0, 2), (2, 66, 124, 35, 1, 0, 0, 0, 0, 2), (2, 66, 134, 35, 1, 0, 0, 2, 0, 8)],
    "o:256": [(1, 66, 20, 35, 1, 0, 0, 6, 0, 2), (3, 66, 20, 35, 1, 0, 0, 4, 0, 3), (3, 66, 20, 35, 1, 0, 0, 6, 0, 5)],
    "pooler:256": [(3, 66, 18, 35, 1, 0, 0, 0, 0, 2), (1, 66, 18, 35, 1, 0, 0, 0, 0, 2), (1, 66, 17, 35, 1, 0, 0, 0, 0, 2)],
    "unpooler:256": [(1, 66, 20, 35, 1, 0, 0, 6, 0, 5), (3, 66, 21, 35, 1, 0, 0, 4, 0, 5), (1, 66, 20, 35, 1, 0, 0, 4, 0, 2)],
}
LT_HEUR = 12
LT_REPS = 11
LT_FINAL_REPS = 15
LT_FINAL_TOP = 3
LT_MIN_GAIN = 0.02
LT_WS_BYTES = 32 << 20
LT_MAX_CAND = 200
LT_FLUSH_FLOATS = 64 << 20
LT_RED_FP = 2  # CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE (NONE is always allowed)
LT_TOL = 1e-2
LT_PROBE_TOL = 1e-3
_LT_FUNCS = ["lt_init", "lt_info", "lt_heur", "lt_ids", "lt_caps", "lt_cfg", "lt_algo", "lt_mm", "lt_nodes"]
_LT_MODULE = {}

_LT_SRC = r"""
// okc_lt2: cublasLt for D = X @ W^T in BF16 with FP32 accumulation (CUBLAS_COMPUTE_32F, FP32 scale) and BF16 output.
// The cublasLt entry points are resolved with dlsym from the libcublasLt that torch already loaded (RTLD_NOLOAD
// only: if no loaded copy is found the extension reports it and the caller stays on F.linear; it never loads a
// second library). One cublasLt handle per device, created lazily (a handle holds no tensor). Descriptors and
// layouts are built per call from plain ints; the algorithm arrives as its 8 uint64 words (cublasLtMatmulAlgo_t is
// a POD); the workspace is a tensor the caller passes. lt_mm launches on the current stream, so it captures into
// graphs; it returns cublasLtMatmul's status (a clean refusal is a non-zero status; a device fault is not caught).
// Layout code lay = opa + 2 * row, x [m, k], W [n, k], Wt [k, n] (a transposed copy), out [m, n], all row-major:
//   row 0 (column-major problem, as F.linear): A = W (k x n col-major, op T) or Wt (n x k, op N), B = x (k x m,
//         op N), D = out as n x m column-major;
//   row 1 (CUBLASLT_ORDER_ROW on all three): A = x (m x k, op N), B = W (n x k, op T) or Wt (k x n, op N),
//         D = out (m x n).
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include <link.h>
#include <cstring>
#include <string>
#include <vector>

namespace {
#define LT_FNS(X) X(cublasLtCreate) X(cublasLtGetVersion) X(cublasLtMatmulDescCreate) X(cublasLtMatmulDescDestroy) \
  X(cublasLtMatmulDescSetAttribute) X(cublasLtMatrixLayoutCreate) X(cublasLtMatrixLayoutDestroy) X(cublasLtMatrixLayoutSetAttribute)                    \
  X(cublasLtMatmulPreferenceCreate) X(cublasLtMatmulPreferenceDestroy) X(cublasLtMatmulPreferenceSetAttribute)      \
  X(cublasLtMatmulAlgoGetHeuristic) X(cublasLtMatmulAlgoGetIds) X(cublasLtMatmulAlgoInit) X(cublasLtMatmulAlgoCheck) \
  X(cublasLtMatmulAlgoCapGetAttribute) X(cublasLtMatmulAlgoConfigSetAttribute)                                      \
  X(cublasLtMatmulAlgoConfigGetAttribute) X(cublasLtMatmul)
#define LT_DECL(f) decltype(&::f) p_##f = nullptr;
LT_FNS(LT_DECL)
#undef LT_DECL

int g_state = 0;  // 0 not tried, 1 loaded, -1 failed
std::string g_info;
cublasLtHandle_t g_h[64] = {};

int find_lt(struct dl_phdr_info* info, size_t, void* data) {
  const char* nm = info->dlpi_name;
  if (nm && std::strstr(nm, "libcublasLt.so")) {
    *static_cast<std::string*>(data) = nm;
    return 1;
  }
  return 0;
}

bool lt_load() {
  if (g_state) return g_state > 0;
  g_state = -1;
  std::string path;
  dl_iterate_phdr(find_lt, &path);  // the copy torch loaded, if any
  void* h = nullptr;
  if (!path.empty()) h = dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
  const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
  for (const char* nm : names) {  // already-loaded copies only (RTLD_NOLOAD); never a second library
    if (h) break;
    h = dlopen(nm, RTLD_NOW | RTLD_NOLOAD);
    if (h) path = nm;
  }
  if (!h) {
    const char* e = dlerror();
    g_info = std::string("no loaded libcublasLt found (RTLD_NOLOAD): ") + (e ? e : "?");
    return false;
  }
#define LT_SYM(f)                                                 \
  p_##f = reinterpret_cast<decltype(p_##f)>(dlsym(h, #f));        \
  if (!p_##f) {                                                   \
    g_info = "missing symbol " #f;                                \
    return false;                                                 \
  }
  LT_FNS(LT_SYM)
#undef LT_SYM
  g_info = path;
  g_state = 1;
  return true;
}

cublasLtHandle_t lt_handle() {
  TORCH_CHECK(lt_load(), "okc_lt2: ", g_info);
  int dev = static_cast<int>(c10::cuda::current_device());
  TORCH_CHECK(dev >= 0 && dev < 64, "okc_lt2: device index");
  if (!g_h[dev]) {
    cublasStatus_t st = p_cublasLtCreate(&g_h[dev]);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "okc_lt2: cublasLtCreate status ", static_cast<int>(st));
  }
  return g_h[dev];
}

struct Prob {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
  bool row = false;
  Prob(int64_t m, int64_t n, int64_t k, int64_t lay, int64_t ldw, int64_t ldx, int64_t ldo) {
    const int64_t opa = lay & 1;
    row = (lay >> 1) & 1;
    st = p_cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return;
    cublasOperation_t ta, tb;
    if (!row) {
      ta = opa == 0 ? CUBLAS_OP_T : CUBLAS_OP_N;
      tb = CUBLAS_OP_N;
    } else {
      ta = CUBLAS_OP_N;
      tb = opa == 0 ? CUBLAS_OP_T : CUBLAS_OP_N;
    }
    st = p_cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    if (st != CUBLAS_STATUS_SUCCESS) return;
    st = p_cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    if (st != CUBLAS_STATUS_SUCCESS) return;
    if (!row) {
      if (opa == 0)
        st = p_cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, ldw);
      else
        st = p_cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, n, k, ldw);
      if (st != CUBLAS_STATUS_SUCCESS) return;
      st = p_cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, ldx);
      if (st != CUBLAS_STATUS_SUCCESS) return;
      st = p_cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, ldo);
      return;
    }
    st = p_cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, m, k, ldx);
    if (st != CUBLAS_STATUS_SUCCESS) return;
    if (opa == 0)
      st = p_cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, n, k, ldw);
    else
      st = p_cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, n, ldw);
    if (st != CUBLAS_STATUS_SUCCESS) return;
    st = p_cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, m, n, ldo);
    if (st != CUBLAS_STATUS_SUCCESS) return;
    const int32_t order = CUBLASLT_ORDER_ROW;
    cublasLtMatrixLayout_t ls[3] = {a, b, c};
    for (auto l : ls) {
      st = p_cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
      if (st != CUBLAS_STATUS_SUCCESS) return;
    }
  }
  // the operand pointers in cuBLAS's (A, B) order
  const void* pa(const void* w, const void* x) const { return row ? x : w; }
  const void* pb(const void* w, const void* x) const { return row ? w : x; }
  ~Prob() {
    if (c) p_cublasLtMatrixLayoutDestroy(c);
    if (b) p_cublasLtMatrixLayoutDestroy(b);
    if (a) p_cublasLtMatrixLayoutDestroy(a);
    if (op) p_cublasLtMatmulDescDestroy(op);
  }
};

void words_to_algo(const std::vector<int64_t>& w, cublasLtMatmulAlgo_t* algo) {
  TORCH_CHECK(w.size() == 8, "okc_lt2: an algorithm is 8 words");
  static_assert(sizeof(cublasLtMatmulAlgo_t) == 8 * sizeof(int64_t), "cublasLtMatmulAlgo_t is 8 uint64");
  std::memcpy(algo, w.data(), sizeof(*algo));
}

void algo_to_words(const cublasLtMatmulAlgo_t& algo, int64_t* out) { std::memcpy(out, &algo, sizeof(algo)); }

template <typename T>
int64_t cfg_get(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  T v = 0;
  size_t wr = 0;
  if (p_cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, sizeof(v), &wr) != CUBLAS_STATUS_SUCCESS) return -1;
  return static_cast<int64_t>(v);
}

template <typename T>
cublasStatus_t cfg_set(cublasLtMatmulAlgo_t* algo, cublasLtMatmulAlgoConfigAttributes_t attr, int64_t value) {
  T v = static_cast<T>(value);
  return p_cublasLtMatmulAlgoConfigSetAttribute(algo, attr, &v, sizeof(v));
}

template <typename T>
int64_t cap_get(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoCapAttributes_t attr) {
  T v = 0;
  size_t wr = 0;
  if (p_cublasLtMatmulAlgoCapGetAttribute(&algo, attr, &v, sizeof(v), &wr) != CUBLAS_STATUS_SUCCESS) return -1;
  return static_cast<int64_t>(v);
}

void cap_list(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoCapAttributes_t attr, std::vector<int64_t>& out) {
  size_t need = 0;
  if (p_cublasLtMatmulAlgoCapGetAttribute(&algo, attr, nullptr, 0, &need) != CUBLAS_STATUS_SUCCESS || need == 0) {
    out.push_back(0);
    return;
  }
  std::vector<uint32_t> v(need / sizeof(uint32_t));
  size_t wr = 0;
  if (p_cublasLtMatmulAlgoCapGetAttribute(&algo, attr, v.data(), v.size() * sizeof(uint32_t), &wr) !=
      CUBLAS_STATUS_SUCCESS) {
    out.push_back(0);
    return;
  }
  size_t cnt = wr / sizeof(uint32_t);
  out.push_back(static_cast<int64_t>(cnt));
  for (size_t i = 0; i < cnt; ++i) out.push_back(static_cast<int64_t>(v[i]));
}

void check_into(cublasLtHandle_t h, const Prob& p, const cublasLtMatmulAlgo_t& algo, int64_t* out3) {
  cublasLtMatmulHeuristicResult_t r;
  std::memset(&r, 0, sizeof(r));
  cublasStatus_t st = p_cublasLtMatmulAlgoCheck(h, p.op, p.a, p.b, p.c, p.c, &algo, &r);
  out3[0] = static_cast<int64_t>(st);
  out3[1] = static_cast<int64_t>(r.workspaceSize);
  out3[2] = static_cast<int64_t>(r.wavesCount * 10000.0f);
}
}  // namespace

// [loaded (0 / 1), cublasLt version]
std::vector<int64_t> lt_init() {
  if (!lt_load()) return {0, 0};
  lt_handle();
  return {1, static_cast<int64_t>(p_cublasLtGetVersion())};
}

// the library path (or why loading failed)
std::string lt_info() {
  lt_load();
  return g_info;
}

// Heuristic: [count, 12] int64 rows = algo words 0-7, workspace bytes, waves x 1e4, result state, rank.
torch::Tensor lt_heur(int64_t m, int64_t n, int64_t k, int64_t lay, int64_t req, int64_t ws_bytes, int64_t red_mask) {
  cublasLtHandle_t h = lt_handle();
  auto out = torch::zeros({0, 12}, torch::kInt64);
  Prob p(m, n, k, lay, (lay & 1) == 0 ? k : n, k, n);
  if (p.st != CUBLAS_STATUS_SUCCESS) return out;
  cublasLtMatmulPreference_t pref = nullptr;
  if (p_cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return out;
  uint64_t ws = static_cast<uint64_t>(ws_bytes);
  uint32_t mask = static_cast<uint32_t>(red_mask);
  p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  p_cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
  std::vector<cublasLtMatmulHeuristicResult_t> r(static_cast<size_t>(req));
  int cnt = 0;
  cublasStatus_t st =
      p_cublasLtMatmulAlgoGetHeuristic(h, p.op, p.a, p.b, p.c, p.c, pref, static_cast<int>(req), r.data(), &cnt);
  p_cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS || cnt <= 0) return out;
  out = torch::zeros({cnt, 12}, torch::kInt64);
  int64_t* o = out.data_ptr<int64_t>();
  for (int i = 0; i < cnt; ++i) {
    algo_to_words(r[i].algo, o + 12 * i);
    o[12 * i + 8] = static_cast<int64_t>(r[i].workspaceSize);
    o[12 * i + 9] = static_cast<int64_t>(r[i].wavesCount * 10000.0f);
    o[12 * i + 10] = static_cast<int64_t>(r[i].state);
    o[12 * i + 11] = i;
  }
  return out;
}

// The algorithm ids that can run BF16 x BF16 -> BF16 with FP32 compute and scale.
std::vector<int64_t> lt_ids(int64_t req) {
  cublasLtHandle_t h = lt_handle();
  std::vector<int> ids(static_cast<size_t>(req));
  int cnt = 0;
  cublasStatus_t st = p_cublasLtMatmulAlgoGetIds(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                                 CUDA_R_16BF, CUDA_R_16BF, static_cast<int>(req), ids.data(), &cnt);
  std::vector<int64_t> out;
  if (st != CUBLAS_STATUS_SUCCESS) return out;
  for (int i = 0; i < cnt; ++i) out.push_back(ids[i]);
  return out;
}

// Capabilities of an algo id: [init status, splitk support, reduction mask, swizzling support, custom option max,
// numerical impl flags, min alignment A, B, C, D, n tiles, tiles..., n stages, stages...].
std::vector<int64_t> lt_caps(int64_t algo_id) {
  cublasLtHandle_t h = lt_handle();
  cublasLtMatmulAlgo_t algo;
  std::memset(&algo, 0, sizeof(algo));
  cublasStatus_t st = p_cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                               CUDA_R_16BF, CUDA_R_16BF, static_cast<int>(algo_id), &algo);
  std::vector<int64_t> out{static_cast<int64_t>(st)};
  if (st != CUBLAS_STATUS_SUCCESS) return out;
  out.push_back(cap_get<int32_t>(algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT));
  out.push_back(cap_get<uint32_t>(algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK));
  out.push_back(cap_get<uint32_t>(algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT));
  out.push_back(cap_get<int32_t>(algo, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX));
  out.push_back(cap_get<uint64_t>(algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS));
  out.push_back(cap_get<uint32_t>(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES));
  out.push_back(cap_get<uint32_t>(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES));
  out.push_back(cap_get<uint32_t>(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES));
  out.push_back(cap_get<uint32_t>(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES));
  cap_list(algo, CUBLASLT_ALGO_CAP_TILE_IDS, out);
  cap_list(algo, CUBLASLT_ALGO_CAP_STAGES_IDS, out);
  return out;
}

// The configuration of an algorithm: [id, tile, stages, splitk, reduction, swizzle, custom, inner, cluster]
// (-1 where the attribute cannot be read).
std::vector<int64_t> lt_cfg(std::vector<int64_t> words) {
  lt_handle();
  cublasLtMatmulAlgo_t algo;
  words_to_algo(words, &algo);
  return {cfg_get<int32_t>(algo, CUBLASLT_ALGO_CONFIG_ID),
          cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID),
          cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID),
          cfg_get<int32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
          cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),
          cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
          cfg_get<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
          cfg_get<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID),
          cfg_get<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}

// Build an algorithm and check it for (m, n, k, lay): from algo_id (cublasLtMatmulAlgoInit) when algo_id >= 0,
// else from base (8 words); then each override >= 0 is set, in the order [tile, stages, splitk, reduction, swizzle,
// custom, inner, cluster]. Returns [status, workspace bytes, waves x 1e4, words 0-7]; status is the first failing
// set's (as 1000 + attribute index) or cublasLtMatmulAlgoCheck's.
std::vector<int64_t> lt_algo(int64_t algo_id, std::vector<int64_t> base, std::vector<int64_t> ov, int64_t m, int64_t n,
                             int64_t k, int64_t lay) {
  cublasLtHandle_t h = lt_handle();
  TORCH_CHECK(ov.size() == 8, "okc_lt2: 8 overrides");
  std::vector<int64_t> out(11, 0);
  cublasLtMatmulAlgo_t algo;
  std::memset(&algo, 0, sizeof(algo));
  if (algo_id >= 0) {
    cublasStatus_t st = p_cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                                 CUDA_R_16BF, CUDA_R_16BF, static_cast<int>(algo_id), &algo);
    if (st != CUBLAS_STATUS_SUCCESS) {
      out[0] = static_cast<int64_t>(st);
      return out;
    }
  } else {
    words_to_algo(base, &algo);
  }
  const cublasLtMatmulAlgoConfigAttributes_t attrs[8] = {
      CUBLASLT_ALGO_CONFIG_TILE_ID,          CUBLASLT_ALGO_CONFIG_STAGES_ID,     CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
      CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,  CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
      CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,   CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
  for (int i = 0; i < 8; ++i) {
    if (ov[i] < 0) continue;
    cublasStatus_t st;
    if (i == 2)
      st = cfg_set<int32_t>(&algo, attrs[i], ov[i]);
    else if (i >= 6)
      st = cfg_set<uint16_t>(&algo, attrs[i], ov[i]);
    else
      st = cfg_set<uint32_t>(&algo, attrs[i], ov[i]);
    if (st != CUBLAS_STATUS_SUCCESS) {
      out[0] = 1000 + i;
      return out;
    }
  }
  Prob p(m, n, k, lay, (lay & 1) == 0 ? k : n, k, n);
  if (p.st != CUBLAS_STATUS_SUCCESS) {
    out[0] = 2000 + static_cast<int64_t>(p.st);
    return out;
  }
  check_into(h, p, algo, out.data());
  algo_to_words(algo, out.data() + 3);
  return out;
}

// out = x @ W^T (lay & 1 == 0, w = W [n, k]) or x @ Wt (lay & 1 == 1, w = Wt [k, n]) with the given algorithm and
// layout code, on the current stream; returns the cublasLtMatmul status (0 = launched). Nothing is allocated; the
// host never waits.
int64_t lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, std::vector<int64_t> words,
              int64_t lay) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && out.is_cuda() && ws.is_cuda(), "okc_lt2: CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16,
              "okc_lt2: BF16 x, w, out");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && out.dim() == 2, "okc_lt2: 2-D tensors");
  TORCH_CHECK(x.stride(1) == 1 && w.stride(1) == 1 && out.stride(1) == 1, "okc_lt2: unit inner strides");
  const int64_t m = x.size(0), k = x.size(1), n = out.size(1);
  TORCH_CHECK(out.size(0) == m, "okc_lt2: out rows");
  if ((lay & 1) == 0) {
    TORCH_CHECK(w.size(0) == n && w.size(1) == k, "okc_lt2: W is [n, k]");
  } else {
    TORCH_CHECK(w.size(0) == k && w.size(1) == n, "okc_lt2: Wt is [k, n]");
  }
  c10::cuda::CUDAGuard guard(x.device());
  cublasLtHandle_t h = lt_handle();
  cublasLtMatmulAlgo_t algo;
  words_to_algo(words, &algo);
  Prob p(m, n, k, lay, w.stride(0), x.stride(0), out.stride(0));
  if (p.st != CUBLAS_STATUS_SUCCESS) return 2000 + static_cast<int64_t>(p.st);
  const float alpha = 1.0f, beta = 0.0f;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  cublasStatus_t st = p_cublasLtMatmul(h, p.op, &alpha, p.pa(w.data_ptr(), x.data_ptr()), p.a,
                                       p.pb(w.data_ptr(), x.data_ptr()), p.b, &beta, out.data_ptr(), p.c,
                                       out.data_ptr(), p.c, &algo, ws.data_ptr(),
                                       static_cast<size_t>(ws.numel()) * ws.element_size(), stream);
  return static_cast<int64_t>(st);
}

// What one lt_mm call launches: it is captured alone on a private stream (thread-local capture mode) and the graph's
// nodes are counted. Returns [cublasLtMatmul status, kernel nodes, memset nodes, other nodes, capture error].
// A split-K configuration shows 2 kernels (GEMM + splitKreduce); the picks must show exactly 1 kernel and nothing
// else.
std::vector<int64_t> lt_nodes(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws,
                              std::vector<int64_t> words, int64_t lay) {
  c10::cuda::CUDAGuard guard(x.device());
  std::vector<int64_t> r{-1, 0, 0, 0, 0};
  cudaStream_t s = nullptr;
  if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
    r[4] = 1;
    return r;
  }
  c10::cuda::CUDAStream prev = c10::cuda::getCurrentCUDAStream();
  cudaGraph_t g = nullptr;
  if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
    c10::cuda::setCurrentCUDAStream(c10::cuda::getStreamFromExternal(s, x.device().index()));
    try {
      r[0] = lt_mm(x, w, out, ws, words, lay);
    } catch (...) {
      r[0] = -2;
    }
    c10::cuda::setCurrentCUDAStream(prev);
    if (cudaStreamEndCapture(s, &g) != cudaSuccess) r[4] = 3;
  } else {
    r[4] = 2;
  }
  if (g) {
    size_t cnt = 0;
    cudaGraphGetNodes(g, nullptr, &cnt);
    std::vector<cudaGraphNode_t> nodes(cnt);
    if (cnt) cudaGraphGetNodes(g, nodes.data(), &cnt);
    for (size_t i = 0; i < cnt; ++i) {
      cudaGraphNodeType t;
      cudaGraphNodeGetType(nodes[i], &t);
      if (t == cudaGraphNodeTypeKernel)
        r[1]++;
      else if (t == cudaGraphNodeTypeMemset)
        r[2]++;
      else
        r[3]++;
    }
    cudaGraphDestroy(g);
  }
  cudaGetLastError();  // a failed capture leaves no sticky error, but clear the last one
  cudaStreamDestroy(s);
  return r;
}
"""


def _lt_call(x, st, layer, n, pick):
    """out = x @ W^T through the picked cuBLASLt algorithm, or None when the host-side checks or cuBLASLt refuse it
    cleanly (the caller then uses F.linear). Device faults are not caught (see the section comment)."""
    mod = _LT_MODULE.get("mod")
    if (mod is None or x.dtype != torch.bfloat16 or x.dim() != 2 or x.stride(1) != 1
            or x.data_ptr() % 16 != 0):
        return None
    lay = pick[0]
    w = st[layer] if (lay & 1) == 0 else st.get(layer + "_t")
    if w is None or (w.shape[0] if (lay & 1) == 0 else w.shape[1]) != n:
        return None
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    if mod.lt_mm(x, w, out, st["lt_ws"], list(pick[1:]), lay) != 0:
        return None
    return out


def _lt_extra_includes():
    """Extra include dirs only if no default CUDA include dir has cublasLt.h (on the judge the default has it: lab_mk2
    built <ATen/cuda/CUDAContext.h>, which includes it)."""
    import glob
    import os
    import sys
    from torch.utils.cpp_extension import include_paths

    try:
        default = include_paths(device_type="cuda")
    except TypeError:  # older signature
        default = include_paths(cuda=True)
    if any(os.path.exists(os.path.join(p, "cublasLt.h")) for p in default):
        return []
    found = []
    for base in sys.path:
        for p in sorted(glob.glob(os.path.join(base, "nvidia", "*", "include"))):
            if os.path.exists(os.path.join(p, "cublasLt.h")) and p not in found:
                found.append(p)
    found.sort(key=lambda p: 0 if os.sep + "cublas" + os.sep in p else 1)  # a cublas-only dir first
    return found[:1]


def _lt_module(name="okc_lt35c"):
    """The okc_lt2 extension (C++ only; cublasLt resolved with dlsym from the library torch already loaded,
    RTLD_NOLOAD only)."""
    if "mod" not in _LT_MODULE:
        import time
        from torch.utils.cpp_extension import load_inline

        t0 = time.time()
        torch.nn.functional.linear(torch.zeros((2, 8), device="cuda", dtype=torch.bfloat16),
                                   torch.zeros((8, 8), device="cuda", dtype=torch.bfloat16))  # torch's cuBLAS is up
        mod = load_inline(name=name, cpp_sources=_LT_SRC, functions=_LT_FUNCS, with_cuda=True,
                          extra_cflags=["-O2", "-std=c++20"], extra_ldflags=["-ldl"],
                          extra_include_paths=_lt_extra_includes(), verbose=False)
        _LT_MODULE["init"] = [int(v) for v in mod.lt_init()]
        _LT_MODULE["info"] = str(mod.lt_info())
        if _LT_MODULE["init"][0] != 1:
            raise RuntimeError("okc_lt: cublasLt not loaded: " + _LT_MODULE["info"])
        _LT_MODULE["mod"] = mod
        _LT_MODULE["seconds"] = time.time() - t0
    return _LT_MODULE["mod"]


# ---------------------------------------------------------------------------------------------- lab helpers

def _lt_input(m, k, seed, dev, outliers=False):
    """x like the task's generate_input: standard normal, ~1 row in 8 a single power of two, outliers optional."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, k), generator=gen, device=dev)
    if outliers:
        idx = torch.randperm(k, generator=gen, device=dev)[: max(1, k // 100)]
        x[:, idx] *= 30
    probes = torch.rand((m,), generator=gen, device=dev) < 1 / 8
    if m >= 8:
        probes[torch.randint(m, (1,), generator=gen, device=dev)] = True
    cols = torch.randint(k, (m,), generator=gen, device=dev)
    signs = torch.randint(2, (m,), generator=gen, device=dev) * 2 - 1
    powers = torch.randint(3, 8, (m,), generator=gen, device=dev)
    spike = torch.zeros_like(x).scatter_(1, cols[:, None], (signs * 2.0 ** powers).float()[:, None])
    return torch.where(probes[:, None], spike, x).to(torch.bfloat16)


def _lt_ord(t):
    i = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(i < 0, -(i & 0x7FFF), i)


class _LtRef:
    """FP64 reference and F.linear's output for one input."""

    def __init__(self, x, w, wd):
        self.x = x
        self.ref = x.double() @ wd.t()
        self.ref_n = max(float(self.ref.norm()), 1e-300)
        rows = self.ref.norm(dim=-1)
        self.row_den = torch.maximum(rows, (0.1 * rows.mean()).clamp(min=1e-12))
        self.probes = ((x != 0).sum(-1) == 1).nonzero().flatten()
        self.lin = F.linear(x, w)
        self.lin_rel = self.check(self.lin)[1]

    def check(self, out):
        """(finite, rel, worst row, probe err, max ulp vs F.linear, fraction > 1 ulp)."""
        o = out.double()
        if not bool(torch.isfinite(o).all()):
            return False, float("inf"), float("inf"), float("inf"), 1 << 16, 1.0
        d = o - self.ref
        rel = float(d.norm()) / self.ref_n
        worst = float((d.norm(dim=-1) / self.row_den).max())
        probe = 0.0
        if len(self.probes):
            pr = self.ref[self.probes]
            probe = float(((o[self.probes] - pr).norm(dim=-1) / pr.norm(dim=-1).clamp(min=1e-30)).max())
        u = (_lt_ord(out) - _lt_ord(self.lin)).abs()
        return True, rel, worst, probe, int(u.max()), float((u > 1).double().mean())

    def ok(self, res):
        fin, rel, worst, probe, _, _ = res
        return (fin and rel <= LT_TOL and worst <= 5 * LT_TOL and probe <= LT_PROBE_TOL
                and rel <= 1.25 * self.lin_rel + 2e-4)


class _LtGpu:
    """Judge-style timing: one CUDA graph per variant, a 256 MB flush read before every replay, the median of the
    replays, the trivial graph's time subtracted. capture() runs fn once eagerly first."""

    def __init__(self, dev):
        import statistics

        self._median = statistics.median
        self.flush = torch.empty((LT_FLUSH_FLOATS,), dtype=torch.float32, device=dev)
        self.flush.zero_()
        self.ev0 = torch.cuda.Event(enable_timing=True)
        self.ev1 = torch.cuda.Event(enable_timing=True)
        self.base = 0.0
        self.base = self.time(self.capture(lambda: self.flush[:1].add_(0)), 21)

    def sync(self):
        torch.cuda.synchronize()

    def capture(self, fn):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        return g

    def time(self, g, reps):
        ts = []
        for _ in range(reps):
            self.flush.sum()
            self.ev0.record()
            g.replay()
            self.ev1.record()
            torch.cuda.synchronize()
            ts.append(self.ev0.elapsed_time(self.ev1) * 1000.0)
        return self._median(ts) - self.base

    def close(self):
        self.flush = None


class _LtCand:
    def __init__(self, lay, words, cfg, ws, waves, src):
        self.lay, self.words, self.cfg, self.ws, self.waves, self.src = lay, list(words), list(cfg), ws, waves, src
        self.t = None  # screening us
        self.tf = []  # final passes us
        self.res = None
        self.good = False
        self.err = ""
        self.nodes = None

    @property
    def key(self):
        return (self.lay, tuple(self.words))

    @property
    def tfin(self):
        return sum(self.tf) / len(self.tf) if self.tf else (self.t if self.t is not None else float("inf"))

    def seed(self):
        return (self.lay,) + tuple(int(v) for v in self.cfg)


def _lt_caps(mod, cache, aid):
    """Parsed lt_caps (cached per algo id); None if the id cannot be initialized."""
    if aid in cache:
        return cache[aid]
    v = [int(t) for t in mod.lt_caps(aid)]
    c = None
    if v and v[0] == 0 and len(v) >= 11:
        nt = v[10]
        tiles = v[11:11 + nt]
        ns = v[11 + nt] if len(v) > 11 + nt else 0
        stages = v[12 + nt:12 + nt + ns]
        c = {"splitk": v[1] > 0, "red": v[2], "swz": v[3] > 0, "custom": max(0, v[4]), "flags": v[5],
             "align": v[6:10], "tiles": tiles, "stages": stages}
    cache[aid] = c
    return c


def _lt_numeric_ok(caps):
    """No FP16 accumulator, no Gaussian (3M) implementation, no TF32 input."""
    if caps is None:
        return False
    f = caps["flags"]
    if f <= 0:
        return True
    return not (f & 0x100) and not (f & (1 << 32)) and not (f & 0x40000)


class _LtShape:
    """One (layer, m): inputs, references, the candidate pool and its timing."""

    def __init__(self, env, mod, layer, m, w, wt, wd, ws, seed):
        self.env, self.mod, self.layer, self.m = env, mod, layer, m
        self.n, self.k = w.shape
        self.w, self.wt, self.ws = w, wt, ws
        dev = w.device
        self.x = _lt_input(m, self.k, seed, dev)
        self.xo = _lt_input(m, self.k, seed + 1, dev, outliers=True)
        self.ref = _LtRef(self.x, w, wd)
        self.refo = _LtRef(self.xo, w, wd)
        self.out = torch.empty((m, self.n), device=dev, dtype=torch.bfloat16)
        self.pool = {}
        self.caps = {}
        self.cnt = {"h": 0, "ids": 0, "x": 0, "t": 0, "rp": 0, "num": 0, "wsx": 0, "chk": 0, "mmfail": 0, "bad": 0,
                    "skip": 0, "timed": 0, "idsT": 0, "sk": 0, "multi": 0}
        self.defg = None
        self.t_def = None
        self.tf_def = []

    # -- candidates
    def add(self, lay, words, src, ws, waves):
        key = (lay, tuple(int(v) for v in words))
        if key in self.pool:
            return None
        if ws > self.ws.numel():
            self.cnt["wsx"] += 1
            return None
        cfg = [int(v) for v in self.mod.lt_cfg(list(key[1]))]
        if cfg[3] > 1:  # split-K only as its split-1 rebuild (no splitKreduce kernel)
            self.cnt["sk"] += 1
            return None
        if lay in (1, 3) and self.wt is None:
            return None
        if not _lt_numeric_ok(_lt_caps(self.mod, self.caps, cfg[0])):
            self.cnt["num"] += 1
            return None
        c = _LtCand(lay, key[1], cfg, ws, waves, src)
        self.pool[key] = c
        return c

    def build(self, aid, base, ov, lay, src):
        r = [int(v) for v in self.mod.lt_algo(aid, list(base), list(ov), self.m, self.n, self.k, lay)]
        if r[0] != 0:
            self.cnt["chk"] += 1
            return None
        return self.add(lay, r[3:11], src, r[1], r[2] / 1e4)

    def heur(self, lay, req, mask=LT_RED_FP):
        rows = self.mod.lt_heur(self.m, self.n, self.k, lay, req, self.ws.numel(), mask)
        rows = rows.tolist() if hasattr(rows, "tolist") else rows
        return [r for r in rows if int(r[10]) == 0]

    # -- timing
    def _launch(self, c, x, out):
        w = self.w if (c.lay & 1) == 0 else self.wt
        return int(self.mod.lt_mm(x, w, out, self.ws, c.words, c.lay))

    def time_default(self, reps):
        hold = []
        g = self.env.capture(lambda: hold.append(F.linear(self.x, self.w)))
        t = self.env.time(g, reps)
        del g, hold
        return t

    def time_cand(self, c, reps):
        """Screen c: eager run (status), graph capture, timed replays, graph output checked. False if it failed."""
        env = self.env
        try:
            if self._launch(c, self.x, self.out) != 0:
                c.err = "mm"
                self.cnt["mmfail"] += 1
                return False
            env.sync()
            w = self.w if (c.lay & 1) == 0 else self.wt
            c.nodes = [int(v) for v in self.mod.lt_nodes(self.x, w, self.out, self.ws, c.words, c.lay)]
            if c.nodes[0] != 0 or c.nodes[1] != 1 or c.nodes[2] or c.nodes[3] or c.nodes[4]:
                c.err = "nodes " + "/".join(str(v) for v in c.nodes)
                self.cnt["multi"] += 1
                return False
            stat = []
            g = env.capture(lambda: stat.append(self._launch(c, self.x, self.out)))
            if any(s != 0 for s in stat):
                c.err = "mmg"
                self.cnt["mmfail"] += 1
                return False
            self.out.fill_(float("nan"))
            c.t = env.time(g, reps)
            del g
            c.res = self.ref.check(self.out)
            c.good = self.ref.ok(c.res)
            self.cnt["timed"] += 1
            if not c.good:
                self.cnt["bad"] += 1
            return True
        except RuntimeError as exc:
            c.err = repr(exc)[:120]
            self.cnt["mmfail"] += 1
            env.sync()  # raises (and aborts the lab) if the context is gone
            return False

    def screen(self, deadline, cands=None, reps=LT_REPS):
        """Time every untimed candidate (of cands, else the pool, in order) until the deadline."""
        for c in list(self.pool.values() if cands is None else cands):
            if c.t is not None or c.err:
                continue
            if _lt_now() > deadline or self.cnt["timed"] >= LT_MAX_CAND:
                self.cnt["skip"] += 1
                continue
            self.time_cand(c, reps)

    def ranked(self):
        return sorted((c for c in self.pool.values() if c.good and c.t is not None), key=lambda c: c.t)

    def finals(self, items, reps, passes=2):
        """Re-capture and time F.linear and items in interleaved passes; the outputs are checked again."""
        env = self.env
        self.tf_def = []
        hold = []
        gd = env.capture(lambda: hold.append(F.linear(self.x, self.w)))
        graphs = []
        for c in items:
            c.tf = []
            stat = []
            try:
                g = env.capture(lambda c=c: stat.append(self._launch(c, self.x, self.out)))
            except RuntimeError as exc:
                c.err = repr(exc)[:120]
                env.sync()
                g = None
            graphs.append(g if g is not None and all(s == 0 for s in stat) else None)
        for _ in range(passes):
            self.tf_def.append(env.time(gd, reps))
            for c, g in zip(items, graphs):
                if g is None:
                    continue
                self.out.fill_(float("nan"))
                c.tf.append(env.time(g, reps))
                res = self.ref.check(self.out)
                if not self.ref.ok(res):
                    c.good = False
                    c.res = res
        del gd, graphs, hold
        return sum(self.tf_def) / len(self.tf_def)

    def outlier_ok(self, c):
        o = torch.empty_like(self.out)
        if self._launch(c, self.xo, o) != 0:
            return False, None
        self.env.sync()
        res = self.refo.check(o)
        return self.refo.ok(res), res


def _lt_now():
    import time

    return time.time()


def _lt_pick(env, mod, layer, m, w, wt, wd, ws, use_seeds):
    """(pick or None, log line) for one shape."""
    S = _LtShape(env, mod, layer, m, w, wt, wd, ws, 7000 + m)
    S.time_default(LT_REPS)
    far = _lt_now() + 30.0
    if use_seeds:
        for sd in LT_SEED.get(f"{layer}:{m}", []):
            if len(sd) == 10 and int(sd[4]) == 1 and ((int(sd[0]) & 1) == 0 or wt is not None):
                S.build(int(sd[1]), [], [int(v) for v in sd[2:10]], int(sd[0]), "seed")
    for lay in LT_LAYS:
        if (lay & 1) and wt is None:
            continue
        for i, r in enumerate(S.heur(lay, LT_HEUR)):
            if int(mod.lt_cfg([int(v) for v in r[:8]])[3]) > 1:  # cfg [id, tile, stages, splitk, ...]
                S.build(-1, r[:8], [-1, -1, 1, 0, -1, -1, -1, -1], lay, f"h{i}k1")
            else:
                S.add(lay, r[:8], f"h{i}", int(r[8]), int(r[9]) / 1e4)
    S.screen(far)
    top = S.ranked()[:LT_FINAL_TOP]
    if not top:
        return None, f"[lt] {layer}:{m} F.linear (no correct single-kernel cuBLASLt candidate; timed {S.cnt['timed']})"
    t_def = S.finals(top, LT_FINAL_REPS)
    fin = sorted((c for c in top if c.good and c.tf), key=lambda c: c.tfin)
    best = None
    for c in fin:
        if S.outlier_ok(c)[0]:
            best = c
            break
    if best is None:
        return None, f"[lt] {layer}:{m} F.linear (finalists failed the checks)"
    gain = t_def / best.tfin - 1.0
    line = (f"[lt] {layer}:{m} F.linear {t_def:.2f} us, best {best.tfin:.2f} us ({100 * gain:+.1f}%) {best.src} "
            f"{LT_LAY_NAMES[best.lay]} cfg {best.seed()} ws {best.ws / 2 ** 20:.1f} MiB; timed {S.cnt['timed']}, "
            f"multi-kernel dropped {S.cnt['multi']}")
    if gain < LT_MIN_GAIN:
        return None, line + " -> F.linear"
    return (best.lay,) + tuple(int(v) for v in best.words), line + " -> cuBLASLt"


def _lt_prepare(st):
    """Fill st["lt"] / st["lt_ws"] (and transposed weights for cWt / rWt picks). Host exceptions are caught (that
    shape, or all of them, stays on F.linear)."""
    import time

    t0 = time.time()
    st["lt"] = {}
    try:
        mod = _lt_module("okc_lt35c")
    except Exception as exc:  # noqa: BLE001
        print(f"[lt] extension unavailable, F.linear above 64 tokens: {exc!r}"[:400], flush=True)
        return
    ver = int(_LT_MODULE.get("init", [0, 0])[1])
    use_seeds = ver == LT_SEED_VERSION
    dev = st["ws"].device
    picks = {}
    lines = [f"[lt] cuBLASLt {ver}: seeds " + ("used" if use_seeds else
                                               f"IGNORED (measured on {LT_SEED_VERSION}); heuristic search only")]
    env = None
    try:
        ws = torch.empty((LT_WS_BYTES,), dtype=torch.uint8, device=dev)
        env = _LtGpu(dev)
        for layer in LT_LAYERS:
            w = st[layer]
            wd = w.double()
            wt = w.t().contiguous()
            for m in LT_MS:
                try:
                    pick, line = _lt_pick(env, mod, layer, m, w, wt, wd, ws, use_seeds)
                except Exception as exc:  # noqa: BLE001
                    torch.cuda.synchronize()
                    pick, line = None, f"[lt] {layer}:{m} F.linear (search failed: {exc!r})"[:300]
                lines.append(line)
                if pick is not None:
                    picks[f"{layer}:{m}"] = pick
            if any(k.startswith(layer + ":") and (p[0] & 1) for k, p in picks.items()):
                st[layer + "_t"] = wt
            del wd, wt
        st["lt_ws"] = ws
        st["lt"] = picks
        for key in picks:  # the picked path once, through kernel_fn
            layer, m = key.split(":")
            nn, kk = st[layer].shape
            x = torch.randn((int(m), kk), device=dev).to(torch.bfloat16)
            kernel_fn({"x": x, "config": {"m": int(m), "n": nn, "k": kk, "layer": layer}}, st)
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        st["lt"] = {}
        lines.append(f"[lt] search aborted, F.linear above 64 tokens: {exc!r}"[:400])
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if env is not None:
            env.close()
        torch.cuda.empty_cache()
    for line in lines:
        print(line, flush=True)
    print(f"[lt] {len(st['lt'])} cuBLASLt picks (split-K 1, one kernel); build {_LT_MODULE.get('seconds', 0.0):.0f} s, "
          f"search {time.time() - t0 - _LT_MODULE.get('seconds', 0.0):.0f} s", flush=True)
