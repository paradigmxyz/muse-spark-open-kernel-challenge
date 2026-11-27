"""Track B NVFP4 routed experts for Muse Spark on Hopper, in place of Marlin W4A16.

One resident layout: at load, each layer's NVFP4 experts are repacked losslessly into
Track B units (still 4.5 bits per weight) and the loaded copy is freed, so no Marlin copy
is ever built. Every layer shares one workspace sized for a T_MAX-token pass. The CUDA
source is ``muse_spark_trackb.cu``: Track B stage 2.2, one persistent kernel per pass (plan
from topk_ids, GEMM1 + SiLU, GEMM2) with E0's finalize behind it, whose work split is chosen
on the device from the local routes, so -1 ids and padded rows change nothing for the real rows.
Calls above TRACKB_MAX_T tokens run the prefill kernel (``muse_spark_trackb_prefill.cu``):
a grouped wgmma GEMM pair over the same resident units.

Enabled by ``--enable-muse-spark-trackb-moe``; see ``supports`` for the shapes it covers.
Precision matches the Marlin W4A16 path: exact NVFP4 -> BF16 dequant with Marlin's rounding
points, BF16 MMA, FP32 accumulation, BF16 intermediates and output; only the FP32 summation
order differs.
"""

from __future__ import annotations

import functools
import hashlib
import logging
from pathlib import Path
from typing import NamedTuple, Optional

import torch

logger = logging.getLogger(__name__)

T_MAX = 768  # tokens per pass (tb_moe_s22.cu kMaxLocal = 8 * T_MAX local pairs); larger batches are sliced
PAD_T = 8  # smaller calls run padded to this, the padded rows routed nowhere with zero weight
TOP_K = 8
N_EXPERTS = 256
N_LOCAL = 32
D_MODEL = 4096
D_EXPERT = 4096
L2_EVICT_FIRST = True
SCRATCH_BLOCKS = 4096  # 8 KB fp32 K-split partial blocks, 32 MB
UNIT_BYTES = 36864  # tb_moe_s22.cu kUnitBytes: 256 rows x 256 k codes (32 KB) + their E4M3 scales (4 KB)
SYNC_INTS = 16400  # tb_moe_s22.cu kSyncInts: ticket, queues, plan summary, arrival counters, flags
# tb_gemm mode bits M_PDL_FIN | M_STAGES4: one fused launch per pass, the finalize behind it with PDL,
# 4 ring stages at T <= 32 (bit-neutral); s2.2's defaults
MODE = 10
TB_SPLIT = (1, 1)  # GEMM1, GEMM2 work items per SM; the device plan splits K only with fewer GEMM1 tiles than SMs
# Calls above this many tokens take the prefill kernel. Measured on H200 under CUDA graphs: Track B is
# faster up to the 640-token prefill bucket, the prefill kernel from 704. On a bucket edge, a padded call
# and its unpadded eager call always take the same path.
TRACKB_MAX_T = 640

_CUDA_PATH = Path(__file__).with_name("muse_spark_trackb.cu")
_CPP_DECLS = """
void mmx_align(torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor sorted_ids, torch::Tensor expert_ids,
               torch::Tensor ntpp, int64_t local_start, int64_t n_local, int64_t n_experts, int64_t bsm);
void mmx_finalize(torch::Tensor y, torch::Tensor wts, torch::Tensor topk_ids, torch::Tensor w, torch::Tensor out,
                  int64_t T, int64_t D, int64_t local_start, int64_t n_local, double eps);
int64_t tb_setup();
void tb_gemm(int64_t mode, torch::Tensor w1, torch::Tensor gsb1, torch::Tensor w2, torch::Tensor gsb2, torch::Tensor x,
             torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor norm_w, torch::Tensor out,
             torch::Tensor inter, torch::Tensor y, torch::Tensor local_ids, torch::Tensor hdbg, torch::Tensor scratch,
             torch::Tensor sync, torch::Tensor err, torch::Tensor prof, int64_t local_start, int64_t n_local,
             int64_t n_experts, int64_t target1, int64_t target2, int64_t ks1_force, int64_t ks2_force,
             int64_t l2_evict_first, double eps);
"""
_CUDA_FUNCTIONS = ["mmx_align", "mmx_finalize", "tb_setup", "tb_gemm"]

_PF_CUDA_PATH = Path(__file__).with_name("muse_spark_trackb_prefill.cu")
_PF_CPP_DECLS = """int64_t pf_init();
int64_t pf_launch(int64_t stream, int64_t mode, int64_t epi, int64_t b_ptr, int64_t b_rows, int64_t wpack,
                  int64_t tiles, int64_t n_tiles, int64_t gsb, int64_t out, int64_t ldo, int64_t row_map,
                  int64_t stamps, int64_t err, int64_t grid);
int64_t pf_clusters(int64_t mode);
int64_t pf_flush(int64_t stream, int64_t src, int64_t bytes, int64_t sink, int64_t grid);
int64_t pf_count(int64_t stream, int64_t ids, int64_t P, int64_t local_start, int64_t counts);
int64_t pf_plan(int64_t stream, int64_t counts, int64_t cursor, int64_t tiles, int64_t n_tiles, int64_t big, int64_t mask);
int64_t pf_gather(int64_t stream, int64_t ids, int64_t P, int64_t local_start, int64_t cursor, int64_t x, int64_t xs,
                  int64_t slot_of_row);
"""
_PF_CUDA_FUNCTIONS = ['pf_init', 'pf_launch', 'pf_clusters', 'pf_flush', 'pf_count', 'pf_plan', 'pf_gather']
# Per T, (launch mode, full tile rows, last-tile classes): every choice gives the same bits.
PF_CFG = ((8192, (1, 256, 3)), (0, (2, 256, 7)))
# This process's repacks, for log_load_once only.
_LOADED = {"layers": 0, "bank_bytes": 0, "peak_bytes": 0}


class TrackBBank(NamedTuple):
    """One layer's local experts in Track B units."""

    w1: torch.Tensor  # uint8 [N_LOCAL * 32 * 16 * UNIT_BYTES], gate/up rows interleaved by 8
    gsb1: torch.Tensor  # bf16 [N_LOCAL], bf16(gate global scale) * 256
    w2: torch.Tensor  # uint8 [N_LOCAL * 16 * 16 * UNIT_BYTES]
    gsb2: torch.Tensor  # bf16 [N_LOCAL]
    # The process's first bank (the first MoE layer): its forwards publish the error word to the host, once a step.
    watch: bool = False


class _PfState(NamedTuple):
    """The prefill kernel's per-process state, allocated at load; its big buffers are allocated per call."""

    local_start: torch.Tensor  # int32 [1], refilled every call (its kernels take it as a device pointer)
    counts: torch.Tensor  # int32 [N_LOCAL], routes per local expert
    cursor: torch.Tensor  # int32 [N_LOCAL], row offsets, then the gather's cursors
    n_tiles: torch.Tensor  # int32 [1]
    sms: int  # pf_init's SM count, the persistent GEMM grid


class _Workspace(NamedTuple):
    """Shared by every layer; one pass at a time on the stream."""

    local_ids: torch.Tensor  # int32 [T_MAX * TOP_K], -1 for routes this rank does not own
    inter: torch.Tensor  # bf16 [T_MAX * TOP_K, D_EXPERT]
    y: torch.Tensor  # bf16 [T_MAX * TOP_K, D_MODEL]
    scratch: torch.Tensor  # fp32 K-split partials
    sync: torch.Tensor  # int32 [SYNC_INTS], zeroed once and never reset: launch tickets, epochs, counters
    err: torch.Tensor  # int32 [1], sticky: a bounded wait timed out or the plan overflowed
    err_host: torch.Tensor  # int32 [1] pinned host copy of err, refreshed after every watching forward
    pad_x: torch.Tensor  # bf16 [PAD_T, D_MODEL]
    pad_ids: torch.Tensor  # int32 [PAD_T, TOP_K]
    pad_weights: torch.Tensor  # fp32 [PAD_T, TOP_K]
    no_bf16: torch.Tensor
    no_i64: torch.Tensor


def supports(
    *, num_experts: int, num_local_experts: int, hidden_size: int, intermediate_size: int, top_k: int
) -> bool:
    """The kernels are compiled for these shapes and for sm_90a only."""
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and (num_experts, num_local_experts, top_k) == (N_EXPERTS, N_LOCAL, TOP_K)
        and (hidden_size, intermediate_size) == (D_MODEL, D_EXPERT)
    )


def repack_experts(
    *,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
) -> Optional[TrackBBank]:
    """NVFP4 experts (w13 gate rows then up rows, one global scale per expert and matrix)
    to Track B units; None if a block scale is subnormal or NaN, which the kernel cannot decode."""
    _ext()
    # Allocated here, never first inside a graph capture, where it would land in the graph's pool.
    _workspace(w13.device)
    _pf_state(w13.device)
    # Release the previous repack's freed temporaries first: a bank carved out of their cached segments
    # pins those segments, and the KV pool, sized after loading, loses that memory.
    torch.cuda.empty_cache()
    b1, ok1 = _repack_bank(w13, w13_sf, True)
    if not ok1:
        return None
    torch.cuda.empty_cache()
    b2, ok2 = _repack_bank(w2, w2_sf, False)
    if not ok2:
        return None
    bank = TrackBBank(w1=b1, gsb1=_gsb(w13_gs), w2=b2, gsb2=_gsb(w2_gs), watch=_LOADED["layers"] == 0)
    _LOADED["layers"] += 1
    _LOADED["bank_bytes"] += _nbytes(bank)
    _LOADED["peak_bytes"] = torch.cuda.max_memory_allocated(w13.device)
    return bank


def forward(
    bank: TrackBBank,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    local_start: int,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """bf16 [T, D_MODEL]: per local route, rmsnorm(expert(x) * norm_weight) * weight, summed
    per token. topk_ids are global expert ids; -1 and other ranks' ids contribute nothing."""
    ws = _workspace(x.device)
    path = next(fn for max_tokens, fn in _DISPATCH if x.shape[0] <= max_tokens)
    out = path(
        bank,
        x.contiguous(),
        topk_ids.to(torch.int32).contiguous(),
        topk_weights.to(torch.float32).contiguous(),
        local_start=local_start,
        norm_weight=norm_weight.contiguous(),
        eps=eps,
    )
    if bank.watch:
        # Captured into decode and prefill graphs too, so every replayed step refreshes the host copy.
        ws.err_host.copy_(ws.err, non_blocking=True)
    return out


def error_word(device: torch.device) -> int:
    """Nonzero once any Track B wait timed out or a plan overflowed; syncs the device."""
    return int(_workspace(device).err.item())


def check_error_word(device: torch.device) -> None:
    """Raise once a Track B launch has failed. Every later launch aborts early and leaves garbage, and with
    one resident layout there is no Marlin copy to fall back to. Reads the host copy a watching forward
    published in an earlier step, so it never syncs the device; a no-op while capturing."""
    ws = _workspace(device)
    if ws.err.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    err = int(ws.err_host[0])
    if err:
        msg = (
            f"Track B MoE error word {err:#x} (1/2/4/16: a bounded wait timed out, 8: plan overflow or tag "
            "mismatch, 32: gather; from the prefill kernel 1/2: a wait timed out, 4: a tile wider than its "
            "launch's stages): outputs since that step are invalid. Stopping instead of serving them; "
            "relaunch without --enable-muse-spark-trackb-moe to run the Marlin MoE."
        )
        logger.error(msg)
        raise RuntimeError(msg)


@functools.cache
def log_load_once(device: torch.device) -> None:
    """One line per rank, at its first Track B forward: what this rank holds."""
    gb = 2.0**-30
    ws = _nbytes(_workspace(device))
    logger.info(
        "Muse Track B MoE: %d layers, banks %.2f GiB + workspace %.2f GiB resident, load peak %.2f GiB "
        "(allocator max at the last repack), allocated now %.2f GiB | T_MAX=%d PAD_T=%d mode=%d split=%s "
        "TRACKB_MAX_T=%d cuda=%s | prefill kernel=%s",
        _LOADED["layers"], _LOADED["bank_bytes"] * gb, ws * gb, _LOADED["peak_bytes"] * gb,
        torch.cuda.memory_allocated(device) * gb, T_MAX, PAD_T, MODE, TB_SPLIT, TRACKB_MAX_T,
        hashlib.sha1(_cuda_source().encode()).hexdigest()[:12], _pf_source_id(),
    )


def _forward_empty(bank, x, ids, weights, **_) -> torch.Tensor:
    return x.new_zeros((0, D_MODEL))


def _forward_padded(bank, x, ids, weights, **kw) -> torch.Tensor:
    ws = _workspace(x.device)
    n = x.shape[0]
    ws.pad_x[:n].copy_(x)
    ws.pad_ids[:n].copy_(ids)
    ws.pad_ids[n:].fill_(-1)
    ws.pad_weights[:n].copy_(weights)
    ws.pad_weights[n:].zero_()
    out = torch.empty((PAD_T, D_MODEL), dtype=torch.bfloat16, device=x.device)
    _pass(bank, ws, ws.pad_x, ws.pad_ids, ws.pad_weights, out, **kw)
    return out[:n]


def _forward_sliced(bank, x, ids, weights, **kw) -> torch.Tensor:
    ws = _workspace(x.device)
    out = torch.empty((x.shape[0], D_MODEL), dtype=torch.bfloat16, device=x.device)
    for s in range(0, x.shape[0], T_MAX):
        e = min(x.shape[0], s + T_MAX)
        _pass(bank, ws, x[s:e], ids[s:e], weights[s:e], out[s:e], **kw)
    return out


def _forward_prefill(bank, x, ids, weights, *, local_start, norm_weight, eps) -> torch.Tensor:
    """The prefill kernel on the same TrackBBank: count, plan and gather each local route's row into expert
    order, GEMM1 + SiLU, GEMM2 into the routes' slot order, then E0's finalize as Track B's. All on the device
    (graph-safe, no host sync); -1 and other ranks' ids are dead slots. Every output row depends only on its own
    input row (no K split), so padded rows change nothing for the real ones."""
    ws, st, ext = _workspace(x.device), _pf_state(x.device), _pf_ext()
    T = x.shape[0]
    P = T * TOP_K
    mode, big, mask, *swz = _pf_cfg(T)
    mode |= (swz[0] if swz else 1) << 8  # pf_launch: unit-order group size in the mode's high bits
    s = torch.cuda.current_stream().cuda_stream
    i32 = dict(dtype=torch.int32, device=x.device)
    # Per call, so a captured graph keeps the pool addresses its tensor maps were encoded with.
    xs = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=x.device)  # gathered rows, then y by slot
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    slot_of_row = torch.empty(P, **i32)
    tiles = torch.empty((P // 64 + N_LOCAL, 4), **i32)
    st.local_start.fill_(local_start)
    st.counts.zero_()
    _pf_rc(ext.pf_count(s, ids.data_ptr(), P, st.local_start.data_ptr(), st.counts.data_ptr()), "pf_count")
    _pf_rc(ext.pf_plan(s, st.counts.data_ptr(), st.cursor.data_ptr(), tiles.data_ptr(), st.n_tiles.data_ptr(), big,
                       mask), "pf_plan")
    _pf_rc(ext.pf_gather(s, ids.data_ptr(), P, st.local_start.data_ptr(), st.cursor.data_ptr(), x.data_ptr(),
                         xs.data_ptr(), slot_of_row.data_ptr()), "pf_gather")
    # One sticky error word with Track B's, so the watching layer publishes both kernels' failures.
    for epi, src, w, gsb, dst, row_map in ((0, xs, bank.w1, bank.gsb1, inter, 0),
                                           (1, inter, bank.w2, bank.gsb2, xs, slot_of_row.data_ptr())):
        _pf_rc(ext.pf_launch(s, mode, epi, src.data_ptr(), P, w.data_ptr(), tiles.data_ptr(), st.n_tiles.data_ptr(),
                             gsb.data_ptr(), dst.data_ptr(), D_EXPERT, row_map, 0, ws.err.data_ptr(), st.sms),
               f"pf_gemm {epi + 1}")
    out = torch.empty((T, D_MODEL), dtype=torch.bfloat16, device=x.device)
    _ext().mmx_finalize(xs, weights, ids, norm_weight, out, T, D_MODEL, local_start, N_LOCAL, eps)
    return out


# (largest T, path); the first row that covers T wins. Rows are by T because they pick a
# kernel family on the host; the work split inside each kernel follows the local routes.
_DISPATCH = (
    (0, _forward_empty),
    (PAD_T - 1, _forward_padded),
    (TRACKB_MAX_T, _forward_sliced),
    (1 << 62, _forward_prefill),
)


def _pass(bank, ws, x, ids, weights, out, *, local_start, norm_weight, eps) -> None:
    """One pass of at most T_MAX tokens: plan, GEMM1 + SiLU, GEMM2 (one kernel), finalize into out."""
    P = x.shape[0] * TOP_K
    _ext().tb_gemm(
        MODE, bank.w1, bank.gsb1, bank.w2, bank.gsb2, x, ids, weights, norm_weight, out, ws.inter[:P], ws.y[:P],
        ws.local_ids[:P], ws.no_bf16, ws.scratch, ws.sync, ws.err, ws.no_i64, local_start, N_LOCAL, N_EXPERTS,
        TB_SPLIT[0], TB_SPLIT[1], 0, 0, int(L2_EVICT_FIRST), eps,
    )


def _nbytes(fields) -> int:
    return sum(t.numel() * t.element_size() for t in fields if isinstance(t, torch.Tensor))


def _cuda_source() -> str:
    return _CUDA_PATH.read_text()


@functools.cache
def _ext():
    from torch.utils.cpp_extension import load_inline

    src = _cuda_source()
    name = "muse_trackb_" + hashlib.sha1((src + _CPP_DECLS).encode()).hexdigest()[:12]
    # One pinned arch so TORCH_CUDA_ARCH_LIST cannot multiply the compile.
    mod = load_inline(
        name,
        cpp_sources=_CPP_DECLS,
        cuda_sources=src,
        functions=_CUDA_FUNCTIONS,
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )
    # SM count and the dynamic-smem opt-in; must precede any graph capture.
    mod.tb_setup()
    return mod


def _pf_cuda_source() -> str:
    return _PF_CUDA_PATH.read_text()


def _pf_source_id() -> str:
    return hashlib.sha1((_pf_cuda_source() + _PF_CPP_DECLS).encode()).hexdigest()[:12]


def _pf_cfg(T, table=PF_CFG):
    return next(c for t, c in table if T >= t)


def _pf_rc(code: int, what: str) -> None:
    """The prefill launchers return a launch or tensor-map error code on the host; nothing waits on the device."""
    if code:
        raise RuntimeError(f"prefill MoE {what}: error {code}")


@functools.cache
def _pf_ext():
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        "muse_pf_" + _pf_source_id(),
        cpp_sources=_PF_CPP_DECLS,
        cuda_sources=_pf_cuda_source(),
        functions=_PF_CUDA_FUNCTIONS,
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )


@functools.cache
def _pf_state(device: torch.device) -> _PfState:
    # Tensor-map entry point, smem opt-ins and cluster occupancy; must precede any graph capture.
    sms = int(_pf_ext().pf_init())
    if sms <= 0:
        raise RuntimeError(f"prefill MoE pf_init: error {sms}")
    i32 = dict(dtype=torch.int32, device=device)
    return _PfState(
        local_start=torch.zeros(1, **i32),
        counts=torch.zeros(N_LOCAL, **i32),
        cursor=torch.zeros(N_LOCAL, **i32),
        n_tiles=torch.zeros(1, **i32),
        sms=sms,
    )


@functools.cache
def _workspace(device: torch.device) -> _Workspace:
    pmax = TOP_K * T_MAX
    i32 = dict(dtype=torch.int32, device=device)
    bf16 = dict(dtype=torch.bfloat16, device=device)
    return _Workspace(
        local_ids=torch.empty(pmax, **i32),
        inter=torch.empty((pmax, D_EXPERT), **bf16),
        y=torch.empty((pmax, D_MODEL), **bf16),
        scratch=torch.empty(SCRATCH_BLOCKS * 2048, dtype=torch.float32, device=device),
        sync=torch.zeros(SYNC_INTS, **i32),
        err=torch.zeros(1, **i32),
        err_host=torch.zeros(1, dtype=torch.int32, pin_memory=device.type == "cuda"),
        pad_x=torch.zeros((PAD_T, D_MODEL), **bf16),
        pad_ids=torch.full((PAD_T, TOP_K), -1, **i32),
        pad_weights=torch.zeros((PAD_T, TOP_K), dtype=torch.float32, device=device),
        no_bf16=torch.empty(0, **bf16),
        no_i64=torch.empty(0, dtype=torch.int64, device=device),
    )


# ---- Lossless repack into Track B units (Track B's prepare(), verbatim) ----

# Bits 6, 7, 8 (magnitude) and 15 (sign) of each bf16 half: where L14 places a code's bits 0..3.
_XDEC_BITS = (6, 7, 8, 15, 22, 23, 24, 31)


def _xdec_view_sources(pair: int, out_bit: int) -> tuple:
    """Stored-word bits XORed into output bit out_bit of pair's view in both .cu files' dequant_word:
    q, q << 4, rotl(q, 10), (q >> 2) ^ (q << 6)."""
    if pair == 0:
        return (out_bit,)
    if pair == 1:
        return (out_bit - 4,) if out_bit >= 4 else ()
    if pair == 2:
        return ((out_bit - 10) % 32,)
    return tuple(b for b in (out_bit + 2, out_bit - 6) if 0 <= b < 32)


def _xdec_cols() -> tuple:
    """Column i of the GF(2) inverse of the decode map: the stored-word bits that make decoded bit i
    (pair i // 8, _XDEC_BITS[i % 8]) one and every other decoded bit zero."""
    rows = []
    for pair in range(4):
        for out_bit in _XDEC_BITS:
            rows.append(sum(1 << b for b in _xdec_view_sources(pair=pair, out_bit=out_bit)))
    aug = [[rows[i], 1 << i] for i in range(32)]
    for col in range(32):
        piv = next(k for k in range(col, 32) if aug[k][0] >> col & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for k in range(32):
            if k != col and aug[k][0] >> col & 1:
                aug[k] = [aug[k][0] ^ aug[col][0], aug[k][1] ^ aug[col][1]]
    return tuple(sum(1 << j for j in range(32) if aug[j][1] >> i & 1) for i in range(32))


_XDEC_COL = _xdec_cols()


def _repack_expert(w, sf, gate_up):
    """One expert's NVFP4 matrix -> uint8 [R/256, K/256, UNIT_BYTES] Track B units, plus whether every block
    scale suits the kernel's integer scale conversion (normal E4M3; subnormal or NaN -> False).

    w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf float8_e4m3fn [R, K/16]. Value-preserving edits:
    a negative block scale flips its codes' signs; a zero block scale becomes codes 0 with scale byte 0x08.
    gate_up interleaves rows in blocks of 8 (gate 8b..8b+7, then up 8b..8b+7) so one m16 holds both halves.
    Unit = codes in [c][warp][m16][lane][word] order, then scales in [warp][lane][c][m16][row half] order
    (tb_moe.cu compute()); a word holds rows g / g + 8 at k 64c + 16t + 4j + (0..3) as L14's 4 bf16 pairs."""
    R, K = w.shape[0], w.shape[1] * 2
    dev = w.device
    if gate_up:
        half = torch.arange(R // 2, device=dev).view(-1, 8)
        perm = torch.stack((half, half + R // 2), 1).reshape(-1)
        w, sf = w[perm], sf[perm]
    s8 = sf.view(torch.uint8).to(torch.int64)
    codes = torch.stack((w & 15, w >> 4), -1).view(R, K).to(torch.int64)
    codes = codes ^ ((s8 >> 7) << 3).repeat_interleave(16, 1)
    mag = s8 & 0x7F
    zero = mag == 0
    codes = codes.masked_fill(zero.repeat_interleave(16, 1), 0)
    mag = mag.masked_fill(zero, 0x08)
    ok = not bool((((mag >> 3) == 0) | (mag == 0x7F)).any())
    nt, nkc = R // 256, K // 256
    c = codes.view(nt, 8, 2, 2, 8, nkc, 4, 4, 4, 4)  # tile, warp, m16, row half, g | kc, c, t, j, e
    word = torch.zeros((nt, 8, 2, 8, nkc, 4, 4, 4), dtype=torch.int64, device=dev)
    for pair, (h, e0) in enumerate(((0, 0), (1, 0), (0, 2), (1, 2))):
        for hi in (0, 1):
            code = c[:, :, :, h, :, :, :, :, :, e0 + hi]
            for bit in range(4):
                word ^= ((code >> bit) & 1) * _XDEC_COL[pair * 8 + bit + 4 * hi]
    word = word.permute(0, 4, 5, 1, 2, 3, 6, 7).reshape(nt, nkc, -1)  # tile, kc | c, warp, m16, g, t, j
    word = (word - ((word >> 31) << 32)).to(torch.int32).contiguous()
    scales = mag.to(torch.uint8).view(nt, 8, 2, 2, 8, nkc, 4, 4).permute(0, 5, 1, 4, 7, 6, 2, 3)
    return torch.cat((word.view(torch.uint8), scales.reshape(nt, nkc, -1)), -1).contiguous(), ok


def _repack_bank(w, sf, gate_up):
    """[E, R, K/2] + [E, R, K/16] -> flat uint8 [E * R/256 * K/256 * UNIT_BYTES], ok."""
    E, R, K = w.shape[0], w.shape[1], w.shape[2] * 2
    bank = torch.empty((E, R // 256, K // 256, UNIT_BYTES), dtype=torch.uint8, device=w.device)
    ok = True
    for e in range(E):
        bank[e], o = _repack_expert(w[e], sf[e], gate_up)
        ok = ok and o
    return bank.view(-1), ok


def _gsb(gs):
    """Marlin's bf16 global scale (it rounds gs to bf16) times 256, which undoes the units' 2^-8. Exact."""
    return (gs.to(torch.bfloat16).float() * 256.0).to(torch.bfloat16).contiguous()


__all__ = ["TrackBBank", "error_word", "forward", "repack_experts", "supports"]
