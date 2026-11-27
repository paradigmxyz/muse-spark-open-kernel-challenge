# okc: problem=muse_bf16_proj
"""Dense projections (x @ W.T) as one Triton launch per call: swap-AB split-K skinny GEMM (v4).

Design (see NOTES.md beside this file for the reasoning, the H200 bench data and estimates):
- out^T = W @ x^T. The weight tile [BLOCK_N, BLOCK_K] (row-major W, K-contiguous) is the MMA's
  A operand, so the weight rows fill the MMA M dimension (wgmma m64 on H100/H200 when
  BLOCK_N >= 64, mma.sync when BLOCK_N = 16/32), and the tokens (padded to BLOCK_T >= 16) are
  the MMA N dimension. Weights are streamed once from HBM with a num_stages-deep pipeline
  (cp.async, or TMA per plan flag); x chunks come from L2.
- m = 65..256 BF16 layers (new in v4; cuBLAS in v3): the same kernel with BOTH operands by TMA
  (host TensorDescriptors; x over [m, K] with rows >= m zero-filled by the TMA unit), one token
  tile holding all m tokens (BLOCK_T = 128 / 256, so W is streamed exactly once and x is re-read
  from L2 only N / BLOCK_N times), BLOCK_N = 128 (64 for o) and split-K to 126-128 programs (one
  per SM). W is repacked in prepare() into tile-contiguous [N/BN, K/BK, BN, BK] blocks (lossless:
  same BF16 values), so every TMA box is one contiguous 16 KB read.
- K is split over SPLIT_K programs (grid = n_tiles x token_tiles x SPLIT_K, ~108-144 equal
  programs, all resident at once). The split-K reduction runs in the SAME kernel, chosen PER PLAN
  (v4; flags in PLANS):
  * FIXUP 1 ('s', sentinel): programs pid_k < SPLIT_K-1 store their FP32 partial into a workspace
    slot and exit. The reducer, pid_k = SPLIT_K-1 (the last grid z-slice, so it is dispatched
    after its producers), keeps its own partial in registers, loads the other SPLIT_K-1 slots with
    volatile loads until no element still holds the sentinel (a signalling-NaN bit pattern
    arithmetic never produces), sums them in a fixed order, writes the output and writes the
    sentinel back. Workspace slots hold the sentinel between calls. Best for qkv / pooler m <= 32.
  * FIXUP 0 ('c', counter): every program stores its partial, CTA barrier, one acq_rel atomic on
    a per-tile counter; the last arriver sums all partials in split order and resets the counter.
    Best for the router (split 16) and the unpooler slice (split 8) on the H200.
  * FIXUP 2 ('p', parallel; the big tiles): every program stores its partial and arrives on the
    tile counter, waits (bounded poll) until all SPLIT_K arrived, then reduces its own slice of
    the tile's tokens over all partials in fixed split order and stores it; the last departure
    resets the counter. Used only where the whole grid fits one program per SM (resident).
  No memset, no second kernel, no host sync; nothing in the workspace survives a call.
- Router (FP32 weights): prepare() splits W into BF16 hi = bf16(W) and lo = bf16(W - hi) (the
  split SGLang uses above 8 tokens, allowed at any m) and interleaves them in blocks of
  BLOCK_N/2 rows (one [2*256, 8192] BF16 matrix). One dot per K chunk then covers hi and lo rows
  of the same outputs; the epilogue adds the hi and lo halves of the FP32 accumulator (FP32
  accumulation throughout, never TF32, never BF16-only) and writes FP32.
- Small-m GEMV (GEMV_PLANS; router m <= 2, unpooler slice m <= 4): no split-K at all. Each
  program loads its ROWS x K weight block (2 router rows of the ORIGINAL FP32 weights, i.e.
  SGLang's exact FP32 path, or 4 BF16 unpooler rows) and the x rows in one go, then FP32 FMA dot
  products and direct stores. No workspace, no fix-up chain.
- Shapes without a Triton plan (m > 256 and any plan that fails the prepare() self-check) use
  exactly SGLang's path: F.linear (cuBLAS) for BF16, the FP32 F.linear (m <= 8) / hi+lo
  torch.mm pair (m > 8) for the router.
- prepare() compiles every plan, runs it twice at the low / middle / high m it serves on random
  inputs against an FP32 torch reference and disables (falls back for) any plan that errors or
  mismatches ('p' plans first retry with the counter fix-up, 't' plans with cp.async). Nothing
  derived from call inputs is ever cached.
"""
from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


SENTINEL = 0x7FA5C3E1  # fp32 signalling-NaN bit pattern: never produced by arithmetic (canonical NaN is 0x7FFFFFFF)


# --------------------------------------------------------------------------------------
# Kernel
# --------------------------------------------------------------------------------------

@triton.jit(do_not_specialize=["M"])
def _proj_kernel(
    x_ptr,        # bf16 [M, K], row-major
    w_ptr,        # bf16 [N, K], row-major (router: hi/lo interleaved, or the hi plane if HAS_LO)
    wlo_ptr,      # bf16 [N, K] router lo plane (ignored unless HAS_LO)
    out_ptr,      # [M, N_OUT] bf16 (fp32 if OUT_F32)
    part_ptr,     # fp32 workspace: [SPLIT_K, n_tiles, OUT_BN, BLOCK_T]
    cnt_ptr,      # int32 [>= n_tiles], all zero between launches (FIXUP 0 only)
    M,
    N: tl.constexpr,          # weight rows
    N_OUT: tl.constexpr,      # output columns (N, or N // 2 with PAIR)
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    S_P2: tl.constexpr,       # SPLIT_K rounded up to a power of two
    RED_T: tl.constexpr,      # token chunk of the FIXUP 0 reduction (divides BLOCK_T)
    FIXUP: tl.constexpr,      # 1: sentinel slots + fixed reducer, 0: counter + last arriver
    PAIR: tl.constexpr,       # router: rows [0, BLOCK_N/2) of a tile are hi, [BLOCK_N/2, BLOCK_N) lo
    HAS_LO: tl.constexpr,     # router: separate hi (w_ptr) and lo (wlo_ptr) planes, two dots
    OUT_F32: tl.constexpr,
    W_TMA: tl.constexpr,      # weights via host TensorDescriptor (TMA) instead of cp.async pointers
    SENT: tl.constexpr,
    X_TMA: tl.constexpr = False,  # x via a host TensorDescriptor too (block [BLOCK_T, BLOCK_K]; rows >= M zero-filled)
    WS: tl.constexpr = False,     # warp-specialized main loop (Triton's Hopper auto-WS; X_TMA only)
    SPIN_MAX: tl.constexpr = 1,   # FIXUP 2: bound on the arrival poll (never reached when the grid is resident)
    W_TILED: tl.constexpr = False,  # W repacked in prepare() as [N/BN, K/BK, BN, BK] tiles (each chunk contiguous)
):
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_k = tl.program_id(2)

    # This program's K range, in BLOCK_K chunks (balanced to within one chunk).
    N_CHUNKS: tl.constexpr = K // BLOCK_K
    c_lo = (pid_k * N_CHUNKS) // SPLIT_K
    c_hi = ((pid_k + 1) * N_CHUNKS) // SPLIT_K

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_k = tl.arange(0, BLOCK_K)
    t_ok = offs_t < M

    k0 = c_lo * BLOCK_K
    if not X_TMA:
        x_ptrs = x_ptr + offs_t[None, :] * K + (k0 + offs_k)[:, None]   # x^T tile [BLOCK_K, BLOCK_T]

    acc = tl.zeros((BLOCK_N, BLOCK_T), dtype=tl.float32)
    if X_TMA:
        # m = 65..256 BF16 plans: both operands by TMA (x: host descriptor over [M, K], rows >= M
        # zero-filled by the TMA unit), so the token tile needs no masks; W is streamed once.
        for c in tl.range(c_lo, c_hi, warp_specialize=WS):
            if W_TILED:   # tile (pid_n, c) = BLOCK_N contiguous rows of the [*, BLOCK_K] repacked matrix
                w = w_ptr.load([(pid_n * N_CHUNKS + c) * BLOCK_N, 0])
            else:
                w = w_ptr.load([pid_n * BLOCK_N, c * BLOCK_K])
            xk = x_ptr.load([pid_t * BLOCK_T, c * BLOCK_K])
            acc = tl.dot(w, xk.T, acc)
    elif W_TMA:
        # w_ptr / wlo_ptr are host TensorDescriptors with block [BLOCK_N, BLOCK_K] (TMA on sm_90).
        for c in range(c_lo, c_hi):
            xt = tl.load(x_ptrs, mask=t_ok[None, :], other=0.0)
            if W_TILED:
                w = w_ptr.load([(pid_n * N_CHUNKS + c) * BLOCK_N, 0])
            else:
                w = w_ptr.load([pid_n * BLOCK_N, c * BLOCK_K])
            acc = tl.dot(w, xt, acc)
            if HAS_LO:
                wl = wlo_ptr.load([pid_n * BLOCK_N, c * BLOCK_K])
                acc = tl.dot(wl, xt, acc)
            x_ptrs += BLOCK_K
    elif W_TILED:
        # cp.async from the repacked weights: each K chunk of the tile is one contiguous block.
        w_ptrs = w_ptr + (pid_n * N_CHUNKS + c_lo) * (BLOCK_N * BLOCK_K) \
            + tl.arange(0, BLOCK_N)[:, None] * BLOCK_K + offs_k[None, :]
        for _ in range(c_lo, c_hi):
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            xt = tl.load(x_ptrs, mask=t_ok[None, :], other=0.0)
            acc = tl.dot(w, xt, acc)
            w_ptrs += BLOCK_N * BLOCK_K
            x_ptrs += BLOCK_K
    else:
        w_off = offs_n[:, None] * K + (k0 + offs_k)[None, :]
        w_ptrs = w_ptr + w_off
        if HAS_LO:
            wl_ptrs = wlo_ptr + w_off
        for _ in range(c_lo, c_hi):
            w = tl.load(w_ptrs, eviction_policy="evict_first")
            xt = tl.load(x_ptrs, mask=t_ok[None, :], other=0.0)
            acc = tl.dot(w, xt, acc)
            if HAS_LO:
                wl = tl.load(wl_ptrs, eviction_policy="evict_first")
                acc = tl.dot(wl, xt, acc)
                wl_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
            x_ptrs += BLOCK_K

    if PAIR:
        # rows [0, BLOCK_N/2) hold hi @ x^T and rows [BLOCK_N/2, BLOCK_N) lo @ x^T for the same outputs
        OUT_BN: tl.constexpr = BLOCK_N // 2
        acc = tl.sum(tl.reshape(acc, (2, OUT_BN, BLOCK_T)), axis=0)
    else:
        OUT_BN: tl.constexpr = BLOCK_N
    offs_o = pid_n * OUT_BN + tl.arange(0, OUT_BN)

    if SPLIT_K == 1:
        o_ptrs = out_ptr + offs_t[None, :] * N_OUT + offs_o[:, None]
        if OUT_F32:
            tl.store(o_ptrs, acc, mask=t_ok[None, :])
        else:
            tl.store(o_ptrs, acc.to(tl.bfloat16), mask=t_ok[None, :])
    else:
        n_tiles_n = tl.num_programs(0)
        n_tiles = n_tiles_n * tl.num_programs(1)
        tile = pid_t * n_tiles_n + pid_n
        TILE: tl.constexpr = OUT_BN * BLOCK_T
        # Partial tile stored token-major ([BLOCK_T, OUT_BN], rows contiguous), so the token mask
        # is uniform along the contiguous axis and the stores/loads vectorize.
        loc = tl.arange(0, BLOCK_T)[None, :] * OUT_BN + tl.arange(0, OUT_BN)[:, None]
        if FIXUP == 1:
            if pid_k < SPLIT_K - 1:
                tl.store(part_ptr + (pid_k * n_tiles + tile) * TILE + loc, acc, mask=t_ok[None, :])
            else:
                # Fixed reducer. Its producers (pid_k < SPLIT_K-1, same tile) sit in earlier grid
                # z-slices, so they were dispatched first (and every plan's grid is resident at once).
                # Slots s < SPLIT_K-1 (S_P2 = SPLIT_K rounded up to a power of two for tl.arange;
                # the reducer's own slot and the padding are masked off and read as 0.0).
                offs_s = tl.arange(0, S_P2)
                p3 = part_ptr + (offs_s[:, None, None] * n_tiles + tile) * TILE + loc[None, :, :]
                m3 = (offs_s < SPLIT_K - 1)[:, None, None] & t_ok[None, None, :] & (loc >= 0)[None, :, :]
                v = tl.load(p3, mask=m3, other=0.0, volatile=True)
                pending = tl.sum(tl.sum(tl.sum((v.to(tl.int32, bitcast=True) == SENT).to(tl.int32), axis=2), axis=1), axis=0)
                while pending > 0:
                    v = tl.load(p3, mask=m3, other=0.0, volatile=True)
                    pending = tl.sum(tl.sum(tl.sum((v.to(tl.int32, bitcast=True) == SENT).to(tl.int32), axis=2), axis=1), axis=0)
                total = acc + tl.sum(v, axis=0)
                sent = tl.full((S_P2, OUT_BN, BLOCK_T), SENT, tl.int32).to(tl.float32, bitcast=True)
                tl.store(p3, sent, mask=m3)  # restore the sentinel for the next call / replay
                o_ptrs = out_ptr + offs_t[None, :] * N_OUT + offs_o[:, None]
                if OUT_F32:
                    tl.store(o_ptrs, total, mask=t_ok[None, :])
                else:
                    tl.store(o_ptrs, total.to(tl.bfloat16), mask=t_ok[None, :])
        elif FIXUP == 2:
            # Parallel fix-up (big tiles): every program of the tile stores its partial, arrives on
            # the tile counter, waits until all SPLIT_K have arrived (the grid is resident: prepare()
            # only uses this for grids <= one CTA per SM, and the poll is bounded by SPIN_MAX), then
            # reduces its own RED_T-token slices (j = pid_k, pid_k + SPLIT_K, ...) of the tile over
            # all SPLIT_K partials in fixed split order and writes them. The reduction is spread over
            # all SPLIT_K programs instead of one last arriver re-reading SPLIT_K whole tiles.
            tl.store(part_ptr + (pid_k * n_tiles + tile) * TILE + loc, acc, mask=t_ok[None, :])
            tl.debug_barrier()
            tl.atomic_add(cnt_ptr + tile, 1, sem="release", scope="gpu")
            arrived = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
            spins = 0
            while (arrived < SPLIT_K) & (spins < SPIN_MAX):
                arrived = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
                spins += 1
            NSL: tl.constexpr = BLOCK_T // RED_T
            offs_on = pid_n * OUT_BN + tl.arange(0, OUT_BN)
            for j in range(pid_k, NSL, SPLIT_K):
                offs_tl = j * RED_T + tl.arange(0, RED_T)
                offs_tg = pid_t * BLOCK_T + offs_tl
                tm = offs_tg < M
                locr = offs_tl[:, None] * OUT_BN + tl.arange(0, OUT_BN)[None, :]   # [RED_T, OUT_BN], contiguous rows
                total = tl.zeros((RED_T, OUT_BN), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    total += tl.load(part_ptr + (s * n_tiles + tile) * TILE + locr,
                                     mask=tm[:, None], other=0.0, cache_modifier=".cg")
                o_ptrs = out_ptr + offs_tg[:, None] * N_OUT + offs_on[None, :]
                if OUT_F32:
                    tl.store(o_ptrs, total, mask=tm[:, None])
                else:
                    tl.store(o_ptrs, total.to(tl.bfloat16), mask=tm[:, None])
            # Departure: the last of the 2*SPLIT_K increments resets the counter for the next call.
            gone = tl.atomic_add(cnt_ptr + tile, 1, sem="relaxed", scope="gpu")
            if gone == 2 * SPLIT_K - 1:
                tl.atomic_xchg(cnt_ptr + tile, 0)
        else:
            tl.store(part_ptr + (pid_k * n_tiles + tile) * TILE + loc, acc, mask=t_ok[None, :])
            # Every thread's partial store precedes the (single-thread) release below; this is the
            # CUTLASS semaphore pattern: CTA barrier, then a gpu-scope release by one thread.
            tl.debug_barrier()
            prev = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if prev == SPLIT_K - 1:
                # Last arrival for this tile: sum all SPLIT_K partials (its own included, re-read
                # from L2) in fixed split order, in token chunks of RED_T to bound registers.
                for h in tl.static_range(BLOCK_T // RED_T):
                    offs_tl = h * RED_T + tl.arange(0, RED_T)
                    offs_tg = pid_t * BLOCK_T + offs_tl
                    tm = offs_tg < M
                    locr = offs_tl[None, :] * OUT_BN + tl.arange(0, OUT_BN)[:, None]
                    total = tl.zeros((OUT_BN, RED_T), dtype=tl.float32)
                    for s in tl.static_range(SPLIT_K):
                        total += tl.load(part_ptr + (s * n_tiles + tile) * TILE + locr,
                                         mask=tm[None, :], other=0.0, cache_modifier=".cg")
                    o_ptrs = out_ptr + offs_tg[None, :] * N_OUT + offs_o[:, None]
                    if OUT_F32:
                        tl.store(o_ptrs, total, mask=tm[None, :])
                    else:
                        tl.store(o_ptrs, total.to(tl.bfloat16), mask=tm[None, :])
                tl.atomic_xchg(cnt_ptr + tile, 0)  # self-reset for the next call / replay


@triton.jit
def _gemv_row(wf, xt, out_ptr, t, M, offs_r, N_OUT: tl.constexpr, OUT_F32: tl.constexpr):
    p = tl.sum(wf * xt.to(tl.float32)[None, :], axis=1)
    o_ptrs = out_ptr + t * N_OUT + offs_r
    if OUT_F32:
        tl.store(o_ptrs, p, mask=(offs_r < N_OUT) & (t < M))
    else:
        tl.store(o_ptrs, p.to(tl.bfloat16), mask=(offs_r < N_OUT) & (t < M))


@triton.jit(do_not_specialize=["M"])
def _gemv_kernel(
    x_ptr,        # bf16 [M, K], row-major, 1 <= M <= MAX_T
    w_ptr,        # [N, K] row-major: bf16, or the router's original fp32 weights
    out_ptr,      # [M, N_OUT] bf16 (fp32 if OUT_F32)
    M,
    N_OUT: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,       # weight rows per program (whole K in one load: ROWS*K elements)
    MAX_T: tl.constexpr,      # 1, 2, 4 or 8 (>= M)
    OUT_F32: tl.constexpr,
):
    """Small-m GEMV without split-K: each program loads its ROWS x K weight block and every x row
    up front (one load each, all in flight together), then does FP32 FMA dot products, one
    reduction per token, and writes the outputs directly. No workspace, no fix-up."""
    pid = tl.program_id(0)
    offs_r = pid * ROWS + tl.arange(0, ROWS)
    offs_k = tl.arange(0, K)
    w = tl.load(w_ptr + offs_r[:, None] * K + offs_k[None, :], eviction_policy="evict_first")
    # Rows t >= M re-read row M-1 (valid memory, results never stored): unpredicated loads, so the
    # compiler issues all of them up front together with the weight block.
    x0 = tl.load(x_ptr + offs_k)
    if MAX_T > 1:
        x1 = tl.load(x_ptr + tl.minimum(1, M - 1) * K + offs_k)
    if MAX_T > 2:
        x2 = tl.load(x_ptr + tl.minimum(2, M - 1) * K + offs_k)
        x3 = tl.load(x_ptr + tl.minimum(3, M - 1) * K + offs_k)
    if MAX_T > 4:
        x4 = tl.load(x_ptr + tl.minimum(4, M - 1) * K + offs_k)
        x5 = tl.load(x_ptr + tl.minimum(5, M - 1) * K + offs_k)
        x6 = tl.load(x_ptr + tl.minimum(6, M - 1) * K + offs_k)
        x7 = tl.load(x_ptr + tl.minimum(7, M - 1) * K + offs_k)
    wf = w.to(tl.float32)
    _gemv_row(wf, x0, out_ptr, 0, M, offs_r, N_OUT, OUT_F32)
    if MAX_T > 1:
        _gemv_row(wf, x1, out_ptr, 1, M, offs_r, N_OUT, OUT_F32)
    if MAX_T > 2:
        _gemv_row(wf, x2, out_ptr, 2, M, offs_r, N_OUT, OUT_F32)
        _gemv_row(wf, x3, out_ptr, 3, M, offs_r, N_OUT, OUT_F32)
    if MAX_T > 4:
        _gemv_row(wf, x4, out_ptr, 4, M, offs_r, N_OUT, OUT_F32)
        _gemv_row(wf, x5, out_ptr, 5, M, offs_r, N_OUT, OUT_F32)
        _gemv_row(wf, x6, out_ptr, 6, M, offs_r, N_OUT, OUT_F32)
        _gemv_row(wf, x7, out_ptr, 7, M, offs_r, N_OUT, OUT_F32)


# --------------------------------------------------------------------------------------
# Plans: (layer, n, m-bucket) -> (BLOCK_N, BLOCK_T, BLOCK_K, SPLIT_K, num_warps, num_stages[, FLAGS])
# None = SGLang's own path (cuBLAS). All plans divide N and K exactly (checked in prepare()).
# programs = (rows / BLOCK_N) * ceil(m / BLOCK_T) * SPLIT_K, aimed at 108-144 equal programs that
# are all resident at once (smem per program <= ~113 KB where > 132 programs).
# Router plans with BLOCK_N >= 64 use the interleaved hi/lo matrix (512 rows, PAIR): each tile is
# BLOCK_N/2 outputs; BLOCK_N 16/32 use the separate hi and lo planes (HAS_LO, two dots).
# FLAGS (optional string; v4): the split-K fix-up per plan and the operand loads:
#   's' sentinel slots + fixed reducer (FIXUP 1; where its slots fit in SENTINEL_MAX_REGS, else 'c')
#   'c' counter + last arriver (FIXUP 0)
#   'p' parallel: all SPLIT_K programs of a tile wait for each other, then each reduces a slice
#       (FIXUP 2; only for grids of <= one program per SM, else 'c')
#   't' W by TMA (host descriptor); 'x' W and x by TMA; 'w' warp-specialized main loop ('x' only;
#       Triton 3.8's Hopper auto-WS compiles only some tiles: an experiment, unused)
#   'r' W repacked in prepare() (lossless, same BF16 values) as [N/BN, K/BK, BN, BK] tiles, so
#       every K chunk of a tile is one contiguous 16-32 KB block (not BN strided row pieces)
#   no fix-up letter: 's' if SENTINEL_FIXUP else 'c' (the v3 rule).
# H200 bench bd659a6e (v3 prod vs variants, cold L2, graph replays): router m 8-256 counter
# 6.9/6.7/7.9/9.6/11.2 us vs sentinel 9.4/9.6/14.4/13.9/12.3; qkv split 3 x 8 stages 1% better than
# split 4 x 4; pooler TMA = cp.async (+0.6% at m32); unpooler slice m1 GEMV 4 rows 4.45 vs 4.69 us.
# --------------------------------------------------------------------------------------

M_BUCKETS = (16, 32, 64, 128, 256)

PLANS = {
    # qkv_gate [2304, 8192]: 36 row tiles of 64
    ("qkv_gate", 2304, 16): (64, 16, 128, 3, 4, 8, "s"),    # 108 programs x 8 stages (bench qkv_s3: 12.6/13.0/13.4 us m1/8/16)
    ("qkv_gate", 2304, 32): (64, 32, 128, 3, 4, 8, "s"),    # bench qkv_s3 14.1 us
    ("qkv_gate", 2304, 64): (64, 64, 128, 3, 4, 4),         # 108 programs, 128 KB smem (not scored)
    # m 65-256: 18 tiles of 128 rows x all tokens (W streamed once, x by TMA), split 7 = 126 programs
    ("qkv_gate", 2304, 128): (128, 128, 64, 7, 8, 5, "xpr"),
    ("qkv_gate", 2304, 256): (128, 256, 64, 7, 8, 4, "xpr"),
    # o [8192, 1024]: 128 row tiles of 64, no split
    ("o", 8192, 16): (64, 16, 128, 1, 4, 6),                # 128 programs, 128 KB of W each; judge 1.13-1.15x
    ("o", 8192, 32): (64, 32, 128, 1, 4, 6),                # judge 1.12x
    ("o", 8192, 64): (64, 64, 128, 1, 4, 4),
    ("o", 8192, 128): (64, 128, 64, 1, 4, 6, "xr"),          # 128 programs, no split, 16 K chunks each
    ("o", 8192, 256): (64, 256, 64, 1, 4, 4, "xr"),
    # pooler [4096, 8192]: 64 row tiles of 64, split 2
    ("pooler", 4096, 16): (64, 16, 128, 2, 4, 6, "st"),     # 128 programs; bench tma 18.9/19.1/19.4 us m1/8/16
    ("pooler", 4096, 32): (64, 32, 128, 2, 4, 6, "st"),     # bench tma 19.9 us (cp.async 20.0)
    ("pooler", 4096, 64): (64, 64, 128, 2, 4, 4),
    ("pooler", 4096, 128): (128, 128, 64, 4, 8, 5, "xpr"),   # 32 tiles x split 4 = 128 programs
    ("pooler", 4096, 256): (128, 256, 64, 4, 8, 4, "xpr"),
    # unpooler [8192, 4096]: 128 row tiles of 64, no split; the m <= 8 slice [1024, 4096]: split 8
    ("unpooler", 8192, 16): (64, 16, 128, 1, 4, 6),         # 128 programs, 512 KB of W each; judge 1.05x
    ("unpooler", 8192, 32): (64, 32, 128, 1, 4, 6),         # judge 1.02x
    ("unpooler", 8192, 64): (64, 64, 128, 1, 4, 4),
    ("unpooler", 8192, 128): (128, 128, 64, 2, 8, 5, "xpr"), # 64 tiles x split 2 = 128 programs
    ("unpooler", 8192, 256): (128, 256, 64, 2, 8, 4, "xpr"),
    ("unpooler", 1024, 16): (64, 16, 128, 8, 4, 4, "c"),    # 16 tiles x split 8 = 128 programs (m 5-8); the
                                                            # sentinel version judged 7.49 vs SGLang 7.07 us
    # router: hi/lo interleaved [512, 8192] (PAIR), 64-row tiles = 32 outputs, counter fix-up
    ("router", 256, 16): (64, 16, 128, 16, 4, 4, "c"),      # 8 x 16 = 128 programs; bench cnt 6.9/6.7 us m8/16
    ("router", 256, 32): (64, 32, 128, 16, 8, 4, "c"),      # bench cnt 7.9 us
    ("router", 256, 64): (64, 32, 128, 8, 4, 4, "c"),       # 8 x 2 x 8 = 128 programs
    ("router", 256, 128): (64, 64, 128, 8, 8, 4, "c"),      # bench cnt 9.6 us
    ("router", 256, 256): (64, 64, 128, 4, 4, 4, "c"),      # bench cnt 11.2 us
}

# GEMV plans: (layer, n) -> (MAX_M, ROWS, num_warps). 1 <= m <= MAX_M runs _gemv_kernel instead
# of PLANS: n / ROWS programs, each loading its ROWS x K weight block and all m x rows at once,
# FP32 FMA dot products, direct stores (no split-K, no workspace, no fix-up). Above MAX_M the
# x re-reads (n / ROWS programs x m x K x 2 bytes from L2) and the FMA work grow, and PLANS take over.
GEMV_PLANS = {
    ("router", 256): (2, 2, 16),       # 128 programs x 2 rows x 8192 of the ORIGINAL FP32 weights
                                       # (64 KB each): exact FP32, as SGLang's m <= 8 F.linear
    ("unpooler", 1024): (4, 4, 16),    # 256 programs x 4 rows x 4096 BF16 (32 KB each, all loads up
                                       # front; bench ugemv_r4 4.45 us vs 8 rows 4.69); m 5-8 split-K
}

# PLAN_OVERRIDES: {(layer, n, m-bucket): plan or None} merged last; the hook for benchkit variants
# (tools/make_bench.py ...@PLAN_OVERRIDES={...}) to sweep single plans without editing PLANS.
PLAN_OVERRIDES = {
    # v5: per-plan picks from the H200 bench of v4 (check 8206d12d, cold L2, graph replays, 100 reps).
    # m <= 32 'r' (repacked W) where it won: qkv m1/8/16 12.6-12.9 vs 12.9-13.0 us, m32 13.9 vs 14.0;
    # pooler m1/8/16 18.6-18.9 vs 18.7-19.2, m32 19.5 vs 20.0; unpooler m16/32 17.5/17.9 vs 18.3/18.7;
    # router m17-32 7.6 vs 8.2. Kept as v4: o, the unpooler slice, routers m <= 16 and m >= 128.
    ("qkv_gate", 2304, 16): (64, 16, 128, 3, 4, 8, "sr"),
    ("qkv_gate", 2304, 32): (64, 32, 128, 3, 4, 8, "sr"),
    ("pooler", 4096, 16): (64, 16, 128, 2, 4, 6, "str"),
    ("pooler", 4096, 32): (64, 32, 128, 2, 4, 6, "str"),
    ("unpooler", 8192, 16): (64, 16, 128, 1, 4, 6, "r"),
    ("unpooler", 8192, 32): (64, 32, 128, 1, 4, 6, "r"),
    ("router", 256, 32): (64, 32, 128, 16, 8, 4, "cr"),
    # m 65-128: 64-row TMA tiles beat cuBLAS on qkv 17.2 vs 17.9, pooler 23.3 vs 26.1, unpooler
    # 19.5 vs 20.7 us; o is a tie, so it stays cuBLAS.
    ("qkv_gate", 2304, 128): (64, 128, 64, 3, 4, 6, "xpr"),
    ("pooler", 4096, 128): (64, 128, 64, 2, 4, 6, "xpr"),
    ("unpooler", 8192, 128): (64, 128, 64, 1, 4, 6, "xr"),
    ("o", 8192, 128): None,
    # m 129-256: every Triton variant lost to cuBLAS (0.73-0.97x), so SGLang's path.
    ("qkv_gate", 2304, 256): None,
    ("o", 8192, 256): None,
    ("pooler", 4096, 256): None,
    ("unpooler", 8192, 256): None,
}
PLANS.update(PLAN_OVERRIDES)
# GEMV_OVERRIDES: {(layer, n): gemv plan or None} merged last (benchkit hook, like PLAN_OVERRIDES).
GEMV_OVERRIDES = {}
GEMV_PLANS.update(GEMV_OVERRIDES)
# PLAN_KEEP: None, or a predicate over plan keys (layer, n, m-bucket); prepare() turns every other
# plan into None (SGLang's path) so a bench variant only compiles and self-checks what it is timed on.
# GEMV plans are offered to it as (layer, n, 0).
PLAN_KEEP = None

LAYER_SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192),
                "unpooler": (8192, 4096), "router": (256, 8192)}
ROUTER_FP32_MAX_TOKENS = 8   # SGLang's fallback switch point (only used if the router plan is disabled)
UNPOOL_SLICE, SLICED_MAX_TOKENS = 1024, 8   # the unpooler's n is 1024 only up to 8 tokens
SELF_CHECK = True
# SENTINEL_FIXUP: plans without a fix-up flag use the sentinel / fixed-reducer split-K fix-up
# (FIXUP 1) wherever the reducer's (SPLIT_K-1) partial tiles fit in SENTINEL_MAX_REGS fp32
# registers per thread; False = the counter / last-arriver fix-up (FIXUP 0) for 's' and unflagged
# plans ('p' plans keep FIXUP 2).
SENTINEL_FIXUP = True
SENTINEL_MAX_REGS = 64
# W_TMA = True streams the weights of EVERY plan with TMA (as flag 't'); False: per-plan flags.
W_TMA = False
# FIXUP 2 ('p') needs every program of the grid resident at once: plans whose largest grid exceeds
# PAR_CTAS_PER_SM x the SM count fall back to the counter fix-up. The poll is bounded (SPIN_MAX
# iterations, ~0.2 s) so a non-resident grid gives a wrong result (caught by the self-check), not a hang.
PAR_CTAS_PER_SM = 1
SPIN_MAX = 1 << 18
# Global flag edits for bench variants: FLAG_SUB = {"p": "c"} replaces flag letters in every plan.
FLAG_SUB = {}
VERBOSE = True   # False: a short prepare() line (bench variants)
# SMEM_CAP: None on the judge. Local smoke tests on a GPU with less shared memory per block (the
# RTX 4080: ~99 KB) set it to lower num_stages only (tiles, splits and fix-ups unchanged).
SMEM_CAP = None


def _bucket(m: int):
    for b in M_BUCKETS:
        if m <= b:
            return b
    return None


def _flags(plan):
    fl = plan[6] if len(plan) > 6 else ""
    for a, b in FLAG_SUB.items():
        fl = fl.replace(a, b)
    if W_TMA and "t" not in fl and "x" not in fl:
        fl += "t"
    return fl


def _pair(layer, plan):
    return layer == "router" and plan[0] >= 64


def _plan_ok(layer, plan, n, k):
    bn, bt, bk, split, nw, ns = plan[:6]
    rows = 2 * n if _pair(layer, plan) else n
    ok = rows % bn == 0 and k % bk == 0 and (k // bk) >= split
    if "x" in _flags(plan):   # TMA x / W: BF16 layers only, box dims <= 256
        ok = ok and layer != "router" and bt <= 256 and bn <= 256 and bk * 2 >= 16
    return ok


def _fixup(layer, plan):
    bn, bt, bk, split, nw, ns = plan[:6]
    fl = _flags(plan)
    if split == 1:
        return 0
    if "p" in fl:
        return 2
    if "c" in fl or not SENTINEL_FIXUP:
        return 0
    out_bn = bn // 2 if _pair(layer, plan) else bn
    regs = triton.next_power_of_2(split) * out_bn * bt // (32 * nw)  # the reducer's slot tensor
    return 1 if regs <= SENTINEL_MAX_REGS else 0


def _red_t(layer, plan):
    """Token chunk of the reductions. FIXUP 0: keep SPLIT_K partial chunks <= ~128 fp32
    regs/thread. FIXUP 2: slices of <= ~64 regs/thread over all splits, and >= SPLIT_K slices."""
    bn, bt, bk, split, nw, ns = plan[:6]
    out_bn = bn // 2 if _pair(layer, plan) else bn
    red = bt
    if _fixup(layer, plan) == 2:
        while red > 1 and (out_bn * red * split > 64 * 32 * nw or red * split > bt):
            red //= 2
        return red
    while red > 16 and (bn * red // (32 * nw)) * split > 128:
        red //= 2
    return red


def _tiled(layer, plan):
    """True if the plan streams the repacked tile-contiguous weights ('r'; not the HAS_LO router)."""
    return "r" in _flags(plan) and (layer != "router" or _pair(layer, plan))


def _tile_weights(w, bn, bk):
    """[N, K] -> [N/bn * K/bk * bn, bk]: tile (i, c) = rows [(i * K/bk + c) * bn, +bn), contiguous."""
    n, k = w.shape
    return w.reshape(n // bn, bn, k // bk, bk).permute(0, 2, 1, 3).contiguous().reshape(-1, bk)


def _grid(layer, plan, n, m):
    bn, bt = plan[0], plan[1]
    rows = 2 * n if _pair(layer, plan) else n
    return (rows // bn, triton.cdiv(m, bt), plan[3])


def _launch(layer, plan, x, w, wlo, n, k, out_f32, state, w_tma=False):
    bn, bt, bk, split, nw, ns = plan[:6]
    fl = _flags(plan)
    is_pair = _pair(layer, plan)
    rows = 2 * n if is_pair else n
    m = x.shape[0]
    fixup = _fixup(layer, plan)
    x_tma = "x" in fl
    out = torch.empty((m, n), device=x.device, dtype=torch.float32 if out_f32 else torch.bfloat16)
    if x_tma:
        x = _TensorDescriptor(x, [m, k], [k, 1], [bt, bk])
    _proj_kernel[_grid(layer, plan, n, m)](
        x, w, wlo if wlo is not None else w, out, state["ws_sent"] if fixup == 1 else state["ws_cnt"],
        state["cnt"], m,
        N=rows, N_OUT=n, K=k, BLOCK_N=bn, BLOCK_T=bt, BLOCK_K=bk, SPLIT_K=split,
        S_P2=triton.next_power_of_2(split), RED_T=_red_t(layer, plan), FIXUP=fixup, PAIR=is_pair,
        HAS_LO=wlo is not None, OUT_F32=out_f32, W_TMA=w_tma, SENT=SENTINEL,
        X_TMA=x_tma, WS=x_tma and "w" in fl, SPIN_MAX=SPIN_MAX if fixup == 2 else 1,
        W_TILED=_tiled(layer, plan),
        num_warps=nw, num_stages=ns,
    )
    return out


def _launch_gemv(layer, gplan, x, n, k, state):
    _, rows, nw = gplan
    m = x.shape[0]
    out_f32 = layer == "router"
    w = state["router_f32"] if layer == "router" else state["w"][layer]
    out = torch.empty((m, n), device=x.device, dtype=torch.float32 if out_f32 else torch.bfloat16)
    _gemv_kernel[(n // rows,)](
        x, w, out, m, N_OUT=n, K=k, ROWS=rows, MAX_T=triton.next_power_of_2(m), OUT_F32=out_f32,
        num_warps=nw, num_stages=1,
    )
    return out


def _fallback(x, layer, n, state):
    """SGLang's own computation (baseline.py) for shapes without a Triton plan."""
    if layer != "router":
        return F.linear(x, state["w"][layer][:n])
    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router_f32"])
    acc = torch.mm(x, state["router_hi"].t(), out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo"].t(), out_dtype=torch.float32)
    return acc


def _run(x, layer, n, state):
    m, k = x.shape
    gplan = state["gemv"].get((layer, n))
    if gplan is not None and m <= gplan[0]:
        return _launch_gemv(layer, gplan, x, n, k, state)
    key = (layer, n, _bucket(m))
    plan = state["plans"].get(key)
    if plan is None:
        return _fallback(x, layer, n, state)
    desc = state["desc"].get(key)
    if "x" in _flags(plan) and (desc is None or x.data_ptr() % 16 != 0):
        return _fallback(x, layer, n, state)   # TMA needs a 16-byte aligned x (a fresh tensor always is)
    if desc is not None:
        w, wlo = desc
    elif _tiled(layer, plan):
        w, wlo = state["wt"][(layer, n, plan[0], plan[2])], None
    elif layer == "router":
        w, wlo = (state["router_pair"][plan[0]], None) if _pair(layer, plan) else (state["router_hi"], state["router_lo"])
    else:
        w, wlo = state["w"][layer], None
    return _launch(layer, plan, x, w, wlo, n, k, layer == "router", state, desc is not None)


def _plan_m_range(state, layer, n, bucket):
    """(m_lo, m_hi): the token counts the PLANS entry (layer, n, bucket) actually serves (below it
    the previous bucket or the GEMV plan; the unpooler slice n = 1024 only exists up to 8 tokens),
    or None if it serves none."""
    i = M_BUCKETS.index(bucket)
    m_lo = (M_BUCKETS[i - 1] + 1) if i > 0 else 1
    m_hi = bucket
    g = state["gemv"].get((layer, n))
    if g is not None:
        m_lo = max(m_lo, g[0] + 1)
    if layer == "unpooler" and n == UNPOOL_SLICE:
        m_hi = min(m_hi, SLICED_MAX_TOKENS)
    return (m_lo, m_hi) if m_lo <= m_hi else None


def _self_check(state, key, plan):
    """Run a plan twice (the second run also checks the workspace / counters reset) on random
    inputs and compare with an FP32 torch reference. Returns an error string, or None if it passed.
    bucket 0 = the GEMV plan of (layer, n), checked at every token-count bucket it serves."""
    layer, n, bucket = key
    k = LAYER_SHAPES[layer][1]
    dev = state["router_hi"].device
    gen = torch.Generator(device=dev).manual_seed(1234 + bucket)
    if bucket == 0:
        ms = [m for m in (1, 2, 3, 4, 5, 8) if m <= plan[0]]
    else:
        m_lo, m_hi = _plan_m_range(state, layer, n, bucket)
        ms = sorted({m_lo, m_hi, max(m_lo, (m_lo + m_hi) // 2 + 1)})
    try:
        for m in ms:
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            if layer == "router":
                ref = x.float() @ state["router_f32"].t()
                tol = 2e-5
            else:
                ref = x.float() @ state["w"][layer][:n].float().t()
                tol = 6e-3
            for _ in range(2):
                out = _run(x, layer, n, state)
                err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-30))
                if not err <= tol:
                    return f"m={m}: rel err {err:.2e} > {tol:g}"
    except Exception as e:  # noqa: BLE001 - any failure disables the plan
        return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"
    return None


def _pair_matrix(hi, lo, bn):
    """[2N, K]: for each tile of bn rows, bn/2 rows of hi then the same bn/2 rows of lo."""
    n, k = hi.shape
    h = bn // 2
    return torch.stack([hi.view(n // h, h, k), lo.view(n // h, h, k)], dim=1).reshape(2 * n, k).contiguous()


def _reset_workspace(state):
    """ws_sent: every slot holds the sentinel between calls (FIXUP 1); ws_cnt + cnt: partials
    (no state) and zeroed counters (FIXUP 0). Two buffers, so the schemes never see each other's data."""
    state["ws_sent"].view(torch.int32).fill_(SENTINEL)
    state["cnt"].zero_()


def prepare(weights: Weights):
    state = {"w": {name: w.contiguous() for name, w in weights.items() if name != "router"}}
    router = weights["router"].contiguous()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_f32"] = router
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    dev = router.device

    plans = {}
    ws_sent_elems, ws_elems, cnt_elems = 1, 1, 1
    state["router_pair"] = {}
    # (Triton's CPU interpreter runs the programs one at a time: no FIXUP 2 there)
    n_sm = 0 if triton.knobs.runtime.interpret else torch.cuda.get_device_properties(dev).multi_processor_count
    par_off = []
    for key, plan in PLANS.items():
        layer, n, bucket = key
        k = LAYER_SHAPES[layer][1]
        if plan is not None and not _plan_ok(layer, plan, n, k):
            plan = None
        if PLAN_KEEP is not None and not PLAN_KEEP(key):
            plan = None
        if plan is not None and SMEM_CAP:
            per_stage = (plan[0] * plan[2] * (2 if (layer == "router" and plan[0] < 64) else 1) + plan[2] * plan[1]) * 2
            plan = tuple(plan[:5]) + (max(2, min(plan[5], SMEM_CAP // per_stage)),) + tuple(plan[6:])
        if plan is not None and _fixup(layer, plan) == 2:
            g = _grid(layer, plan, n, bucket)
            if g[0] * g[1] * g[2] > PAR_CTAS_PER_SM * n_sm:   # FIXUP 2 needs a resident grid
                plan = tuple(plan[:6]) + (_flags(plan).replace("p", "c"),)
                par_off.append(f"{layer}/{bucket}")
        plans[key] = plan
        if plan is not None:
            bn, bt, bk, split = plan[:4]
            rows = 2 * n if _pair(layer, plan) else n
            out_bn = bn // 2 if _pair(layer, plan) else bn
            t_tiles = triton.cdiv(bucket, bt)
            n_tiles = (rows // bn) * t_tiles
            if split > 1 and _fixup(layer, plan) == 1:
                ws_sent_elems = max(ws_sent_elems, split * n_tiles * out_bn * bt)
            elif split > 1:
                cnt_elems = max(cnt_elems, n_tiles)
                ws_elems = max(ws_elems, split * n_tiles * out_bn * bt)
            if _pair(layer, plan) and bn not in state["router_pair"]:
                state["router_pair"][bn] = _pair_matrix(state["router_hi"], state["router_lo"], bn)
    state["plans"] = plans
    gemv = {}
    for (layer, n), gplan in GEMV_PLANS.items():
        if gplan is None or n % gplan[1] != 0 or not 1 <= gplan[0] <= 8:
            continue
        if PLAN_KEEP is not None and not PLAN_KEEP((layer, n, 0)):
            continue
        gemv[(layer, n)] = gplan
    state["gemv"] = gemv
    state["ws_sent"] = torch.empty(ws_sent_elems, dtype=torch.float32, device=dev)
    state["ws_cnt"] = torch.empty(ws_elems, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(cnt_elems, dtype=torch.int32, device=dev)
    _reset_workspace(state)
    state["wt"] = {}   # repacked tile-contiguous weights ('r' plans), one per (layer, n, BLOCK_N, BLOCK_K)
    for (layer, n, bucket), plan in plans.items():
        if plan is None or not _tiled(layer, plan):
            continue
        tk = (layer, n, plan[0], plan[2])
        if tk not in state["wt"]:
            src_w = state["router_pair"][plan[0]] if layer == "router" else state["w"][layer][:n]
            state["wt"][tk] = _tile_weights(src_w, plan[0], plan[2])
    state["desc"] = {}
    for (layer, n, bucket), plan in plans.items():
        if plan is None or not ("t" in _flags(plan) or "x" in _flags(plan)):
            continue
        blk = [plan[0], plan[2]]
        if _tiled(layer, plan):
            state["desc"][(layer, n, bucket)] = (_TensorDescriptor.from_tensor(state["wt"][(layer, n, plan[0], plan[2])], blk), None)
        elif layer == "router" and _pair(layer, plan):
            state["desc"][(layer, n, bucket)] = (_TensorDescriptor.from_tensor(state["router_pair"][plan[0]], blk), None)
        elif layer == "router":
            state["desc"][(layer, n, bucket)] = (_TensorDescriptor.from_tensor(state["router_hi"], blk),
                                                _TensorDescriptor.from_tensor(state["router_lo"], blk))
        else:
            state["desc"][(layer, n, bucket)] = (_TensorDescriptor.from_tensor(state["w"][layer][:n], blk), None)

    disabled = []
    if SELF_CHECK:
        for (layer, n) in list(gemv):
            err = _self_check(state, (layer, n, 0), gemv[(layer, n)])
            if err is not None:
                gemv.pop((layer, n))
                disabled.append(f"{(layer, n)} gemv: {err}")
    for key in list(plans):  # plans whose whole m range a (working) GEMV plan serves are never launched
        if plans[key] is not None and _plan_m_range(state, *key) is None:
            plans[key] = None
    if SELF_CHECK:
        for key in list(plans):
            if plans[key] is None:
                continue
            err = _self_check(state, key, plans[key])
            fl = _flags(plans[key])
            if err is not None and "x" in fl and _fixup(key[0], plans[key]) == 2:
                disabled.append(f"{key} p -> c: {err}")   # retry the TMA plan with the counter fix-up
                plans[key] = tuple(plans[key][:6]) + (fl.replace("p", "c"),)
                _reset_workspace(state)
                err = _self_check(state, key, plans[key])
            elif err is not None and key in state["desc"] and "x" not in fl:
                disabled.append(f"{key} TMA -> cp.async: {err}")
                state["desc"].pop(key)
                plans[key] = tuple(plans[key][:6]) + (fl.replace("t", ""),)
                _reset_workspace(state)
                err = _self_check(state, key, plans[key])
            if err is not None:
                plans[key] = None
                disabled.append(f"{key}: {err}")
            _reset_workspace(state)  # whatever a failed plan left behind
    live = [(l, p) for (l, n, b), p in plans.items() if p is not None]
    nfix = [sum(1 for l, p in live if p[3] > 1 and _fixup(l, p) == f) for f in (1, 0, 2)]
    n_x = sum(1 for l, p in live if "x" in _flags(p))
    gv = ",".join(f"{l[0]}{n}<={g[0]}" for (l, n), g in sorted(gemv.items()))
    n_r = sum(1 for l, p in live if _tiled(l, p))
    if not VERBOSE:   # bench variants: keep the 16k-char log tail for the results
        print(f"[v4] {len(live)} plans; p->c: {','.join(par_off) or '-'}; off: {'; '.join(disabled) if disabled else 'none'}", flush=True)
        return state
    print(f"[bf16 v4] plans {len(live)}/{len(plans)} (s/c/p {nfix[0]}/{nfix[1]}/{nfix[2]}, tma {len(state['desc'])}, "
          f"x-tma {n_x}, tiled {n_r}, ovr {len(PLAN_OVERRIDES)}) gemv {gv or '-'}; ws {(ws_sent_elems + ws_elems) * 4 / 2**20:.0f} MB; "
          f"p->c: {','.join(par_off) or '-'}; off: {'; '.join(disabled) if disabled else 'none'}", flush=True)
    return state


def kernel_fn(data: Inputs, state) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    if not x.is_contiguous():
        x = x.contiguous()
    if x.shape[0] == 0:
        dt = torch.float32 if cfg["layer"] == "router" else torch.bfloat16
        return torch.empty((0, cfg["n"]), device=x.device, dtype=dt)
    return _run(x, cfg["layer"], cfg["n"], state)
