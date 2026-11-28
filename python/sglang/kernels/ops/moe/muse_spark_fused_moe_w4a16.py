"""Fused NVFP4 W4A16 routed experts for Muse Spark on SM90 (CUDA JIT).

Replaces the Marlin path of ``MuseSpark1xFp4Experts`` (``_marlin_expert_outputs`` + post-expert finalize) for
4096 / 4096 experts, 32 local experts, top-8:

  out[t] = sum_k  score[t, k] * RMSNorm_w(down_e(SiLU(gate_e(x[t])) * up_e(x[t])))      e = topk_ids[t, k] (local)

Routing, both GEMMs, activation and finalize run in one persistent kernel (``muse_spark/fused_moe_w4a16.cuh``).
Numerics follow Marlin: exact dequant (e2m1 * e4m3 in bf16), fp32 accumulation rounded to bf16 before the bf16 global
scale, SiLU on bf16 gate / up, bf16 expert outputs, fp32 weight-first RMSNorm, slot-ordered weighted sum. Only the
fp32 accumulation order differs; per-pair sums of squares are exact (fp64), so block completion order does not matter.

Weight pack (one copy, written in place over the checkpoint's tensors; ``pack_nvfp4_experts_``):
  codes  [E][K/512][N/16][4 KB]: one contiguous block per (512-k chunk, 16-row tile) = one bulk copy per stage.
         64-k "quads" hold each mma lane's 4 words; the e2m1 bits are permuted (GF(2)-linear, ``_bit_map``) so each
         bf16x2 mma A register is one shift / rotate and one mask (value = code * 2^-126, +-0.5 are bf16 subnormals).
  scales [E][K/512][N/16][512 B]: one byte per 16-k block, bf16 scale = (b << 4) + (230 << 7). A negative
         scale flips the code signs, a zero scale zeroes the codes (both lossless).
  W13 rows interleave gate / up in 16-row tiles.

Dispatch by token count M:
  M <= 119      moe_fused_ep instances (DEC / MID / MID16 / VERA).
  120 .. ~460   moe_verwg (adds 64-token wgmma units for experts with > 32 tokens).
  above         prefill path (``muse_spark/pf_moe_w4a16.cuh``, grouped wgmma over expert-sorted rows), chunks <= ``_PF_MAX``.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

TOP_K = 8
HIDDEN = INTER = 4096  # expert input / intermediate widths compiled into the kernels
NUM_LOCAL = 32  # EMAX in the .cuh
SCALE_Y = 119  # scale bf16 = |e4m3 scale| * 2^SCALE_Y; code bf16 = e2m1 * 2^-126
SCALE_CEXP = 230  # scale bf16 bits = (byte << 4) + (SCALE_CEXP << 7)
SETSZ = 512  # moe_fused_ep counter bank size (ints)
KPRIV_N, KPRIV_P = 4 << 20, 2 << 20  # K-split fp32 partials: shared slots, CTA-private staging (floats)
KSENT_I32 = 0x7FBADBAD  # MID16 K-split sentinel (a NaN bit pattern the GEMM never produces)
SMEM_MAX = 232448  # dynamic + static shared memory per block on SM90

_CSRC = "muse_spark/fused_moe_w4a16.cuh"
_PF_CSRC = "muse_spark/pf_moe_w4a16.cuh"


class _Inst:
    """One compiled instance kern<MT, NT, WR, WK, ST, BPS>: units of 16*MT*WR weight rows x 8*NT tokens, WR x WK
    consumer warps (WK splits K inside a stage), ST ring stages of 512 k, BPS blocks per SM. ``qspl`` = (XK, XQ,
    pieces): XK * grid W2 units run as two K halves, XQ * grid as ``pieces`` K pieces."""

    def __init__(self, name, kern, MT, NT, WR, WK, ST, BPS, qspl=None):
        self.name, self.kern = name, kern
        self.MT, self.NT, self.WR, self.WK, self.ST, self.BPS = MT, NT, WR, WK, ST, BPS
        self.qspl = qspl
        self.ep = kern == "fused_ep"

    @property
    def cpp(self) -> str:
        args = (self.MT, self.NT, self.WR, self.WK, self.ST, self.BPS)
        return "muse_spark_w4a16_host::%s<%s>" % (self.kern, ", ".join(map(str, args)))

    def smem(self, P: int) -> int:
        """dynamic shared memory: ring + staging / split-K buffer + barriers (+ routing tables)"""
        MT, NT, WR, WK, ST = self.MT, self.NT, self.WR, self.WK, self.ST
        TR, TT, KS = 16 * MT * WR, 8 * NT, 512
        stage = TR * KS // 2 + TR * KS // 16 + TT * (KS * 2 + 16)
        if self.ep:
            red, extra = (WR * MT * NT * 4 * 32 // 2 if WK == 1 else 2 * WR * WK * MT * NT * 4 * 32), 4 * 8
        else:
            red, extra = (WR * (WK - 1) * MT * NT * 4 * 32 if WK > 1 else 4), 0
        base = ST * stage + red * 4 + 2 * ST * 8 + extra + (ST + 4) * 4
        route_scratch = 2 * ((P + 15) & ~15) + 2 * ((P + 31) // 32) * NUM_LOCAL + 2 * 32 * NUM_LOCAL
        if route_scratch > stage:  # the routing scratch lives in the last stage slot
            return SMEM_MAX + 1
        tables = 2 * 2 * ((P + 7) & ~7)
        if self.ep and WK == 1 and self.name != "mid16":
            tables = 0  # VERA: routing tables in global memory (gtp)
        s = base + tables + 32
        if not self.ep:
            s += 3 * ((P // 8 + 15) & ~15) + 64  # token readiness order + keys
        return s


DEC = _Inst("dec", "fused_ep", 4, 1, 1, 4, 2, 3, (0.125, 0.125, 4))
MID = _Inst("mid", "fused_ep", 4, 1, 2, 2, 2, 2, (0.375, 0.125, 4))
MID16 = _Inst("mid16", "fused_ep", 2, 2, 4, 1, 2, 2, (0.25, 0.0625, 4))
VERA = _Inst("vera", "fused_ep", 2, 4, 8, 1, 2, 1, (0.5, 0.125, 4))
VERWG = _Inst("verwg", "verwg", 2, 4, 8, 1, 2, 1)
EP_INSTANCES = (DEC, MID, MID16, VERA)
RANGES = ((8, DEC), (16, MID), (40, MID16), (119, VERA))
VERWG_MIN = 120
KSV = 0.625  # moe_verwg: the last KSV * grid normal W2 units run as two K halves

_PF_CHUNK = 4096  # largest prefill-path call with scratch for every pair
_PF_MAX = 12288  # tokens per prefill-path call (larger calls leave fewer partly filled expert tiles)


@cache_once
def _ep_module() -> Module:
    return load_jit(
        "muse_spark_fused_moe_w4a16_ep",
        cuda_files=[_CSRC],
        cuda_wrappers=[(i.name, i.cpp) for i in EP_INSTANCES]
        + [(n, "muse_spark_w4a16_host::" + n) for n in ("encode_tensor_map", "ep_plan")],
    )


@cache_once
def _verwg_module() -> Module:
    # The wgmma instance was tuned with ptxas's highest register-usage level.
    return load_jit("muse_spark_fused_moe_w4a16_verwg", cuda_files=[_CSRC], cuda_wrappers=[(VERWG.name, VERWG.cpp)],
                    extra_cuda_cflags=["-Xptxas=--register-usage-level=7"])


@cache_once
def _pf_module() -> Module:
    return load_jit("muse_spark_pf_moe_w4a16", cuda_files=[_PF_CSRC], cuda_wrappers=[("pf_moe", "muse_spark_pf_host::pf_moe"), ("pf_sum", "muse_spark_pf_host::pf_sum"), ("pf_plan", "muse_spark_pf_host::pf_plan"), ("pf_rms", "muse_spark_pf_host::pf_rms")])


# Weight pack
@functools.lru_cache(maxsize=1)
def _bit_map() -> Dict[Tuple[int, int, int, int], int]:
    """(rh, c, h, b) -> 32-bit mask of the packed-word bits whose XOR is bit b of code (row half rh, k pair c, half h).

    dq8 register R = rh + 2c is M & f_R(q), M = 0x81C081C0 (bf16 bits 6, 7, 8, 15 of both halves), f_R as in the .cuh:
    (q << 2), (q << 6), q ^ (q >> 8), rotr(q, 4). Out bit p of R is the XOR of q bits srcs[R](p); the 32 x 32 GF(2)
    matrix A (desired bits = A q) is invertible, so the packed word is q = A^-1 d (a bijection per word).
    """
    positions = [6, 7, 8, 15, 22, 23, 24, 31]
    srcs = (lambda p: {p - 2}, lambda p: {p - 6}, lambda p: {p} | ({p + 8} if p < 24 else set()), lambda p: {(p + 4) % 32})
    rows, keys = [], []
    for R in range(4):
        for p in positions:
            rows.append(sum(1 << s for s in srcs[R](p)))
            keys.append((R, p))
    n = 32
    aug = [(rows[i], 1 << i) for i in range(n)]  # Gauss-Jordan on [A | I] over GF(2)
    for col in range(n):
        piv = next(i for i in range(col, n) if (aug[i][0] >> col) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for i in range(n):
            if i != col and (aug[i][0] >> col) & 1:
                aug[i] = (aug[i][0] ^ aug[col][0], aug[i][1] ^ aug[col][1])
    out = {}
    for rh in range(2):
        for c in range(2):
            for h in range(2):
                for b in range(4):
                    i = keys.index((rh + 2 * c, 16 * h + (6, 7, 8, 15)[b]))
                    out[(rh, c, h, b)] = sum(1 << j for j in range(n) if (aug[j][1] >> i) & 1)
    return out


def _pack_matrix(w: torch.Tensor, sf: torch.Tensor, KS: int = 512) -> Tuple[torch.Tensor, torch.Tensor]:
    """w uint8 [N, K/2] (two e2m1 codes per byte, low nibble first), sf float8_e4m3fn [N, K/16]
    -> (code words int32 [K/KS][N/16][KS*2], scale bytes uint8 [K/KS][N/16][KS]), same byte sizes as the inputs."""
    N, K = w.shape[0], w.shape[1] * 2
    codes = torch.empty((N, K), dtype=torch.int32, device=w.device)
    wi = w.to(torch.int32)
    codes[:, 0::2] = wi & 15
    codes[:, 1::2] = wi >> 4
    del wi
    sb = sf.view(torch.uint8).to(torch.int32)  # [N, K/16]
    neg = (sb & 0x80) != 0
    sabs = sb & 0x7F
    zero = sabs == 0
    if bool((sabs == 0x7F).any()):
        raise ValueError("NaN NVFP4 block scale")
    cb = codes.view(N, K // 16, 16)
    cb ^= (neg.to(torch.int32) * 8).unsqueeze(-1)  # negative scale -> flip the code signs
    cb.masked_fill_(zero.unsqueeze(-1), 0)  # zero scale -> zero codes
    # scale bytes: bf16(|sf| * 2^SCALE_Y) = (byte << 4) + (SCALE_CEXP << 7), exact for every e4m3 magnitude
    sval = sabs.to(torch.uint8).view(torch.float8_e4m3fn).float() * (2.0**SCALE_Y)
    bits = sval.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    byte = (bits - SCALE_CEXP * 128) >> 4
    byte = torch.where(zero, torch.zeros_like(byte), byte)
    if not bool(((bits & 15) == 0).all()) or int(byte.min()) < 0 or int(byte.max()) > 255:
        raise ValueError("NVFP4 block scale outside the 8-bit pack range")
    # code words: k = kg*128 + qd*64 + t4*16 + j*4 + c*2 + h ; row = mt*16 + rh*8 + g
    t = codes.view(N // 16, 2, 8, K // 128, 2, 4, 4, 2, 2)  # mt rh g kg qd t4 j c h
    t = t.permute(0, 3, 4, 2, 5, 6, 1, 7, 8)  # mt kg qd g t4 j rh c h
    word = torch.zeros(t.shape[:6], dtype=torch.int64, device=w.device)
    for (rh, c, h, b), msk in _bit_map().items():
        word ^= ((t[..., rh, c, h] >> b) & 1).to(torch.int64) * msk
    del t, codes
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    # inside each 64-k quad, lane (g, t4) sits at position (t4 >> 1) * 16 + (g ^ 2 (t4 >> 1)) * 2 + (t4 & 1)
    word = word.view(N // 16, K // 128, 2, 8, 2, 2, 4).permute(0, 1, 2, 4, 3, 5, 6).contiguous()  # mt kg qd s g l2 j
    word[:, :, :, 1] = word[:, :, :, 1][:, :, :, [2, 3, 0, 1, 6, 7, 4, 5]].clone()
    word = word.reshape(N // 16, K // KS, 2 * KS).permute(1, 0, 2).contiguous().view(-1)  # [kc][mt][KS*8 B]
    # scales: [mt][kg][g][t4][qd][rh]  (16-k block index within the 128-k group = qd*4 + t4)
    s = byte.view(N // 16, 2, 8, K // 128, 2, 2, 2).permute(0, 3, 5, 2, 6, 4, 1).contiguous().to(torch.uint8)
    s = s.reshape(N // 16, K // KS, KS).permute(1, 0, 2).contiguous().view(-1)  # [kc][mt][KS B]
    return word, s


@torch.no_grad()
def pack_nvfp4_experts_(w13: torch.Tensor, w13_sf: torch.Tensor, w2: torch.Tensor, w2_sf: torch.Tensor) -> None:
    """Repack the checkpoint's NVFP4 experts in place, one expert at a time (see the module doc).

    w13 uint8 [E, 2I, H/2] (gate rows, then up rows), w13_sf e4m3 [E, 2I, H/16], w2 uint8 [E, H, I/2], w2_sf e4m3 [E, H, I/16]."""
    E, two_i = w13.shape[0], w13.shape[1]
    inter = two_i // 2
    for e in range(E):
        # tile 2c = gate rows 16c.., tile 2c + 1 = up rows 16c..
        gu = lambda t: torch.stack([t[e, :inter].view(inter // 16, 16, -1), t[e, inter:].view(inter // 16, 16, -1)], 1).reshape(two_i, -1)
        words, scales = _pack_matrix(gu(w13), gu(w13_sf))
        w13[e].view(-1).copy_(words.view(torch.uint8))
        w13_sf[e].view(torch.uint8).view(-1).copy_(scales)
        words, scales = _pack_matrix(w2[e], w2_sf[e])
        w2[e].view(-1).copy_(words.view(torch.uint8))
        w2_sf[e].view(torch.uint8).view(-1).copy_(scales)


# Runner
class _Workspace:
    """Counters and K-split buffers shared by every layer on a device (calls are stream-ordered)."""

    def __init__(self, device: torch.device):
        i32 = torch.int32
        self.ctrv = torch.zeros((2 * 96 + 8,), dtype=i32, device=device)  # moe_verwg: 2 banks + gen + read count
        self.ctrg = torch.zeros((2 * SETSZ + 32,), dtype=i32, device=device)  # moe_fused_ep banks + control words
        self.ctrp = torch.zeros((35 + 1056,), dtype=i32, device=device)  # prefill path: tile queue, expert counts, flags
        self.kscr = torch.zeros((KPRIV_N + KPRIV_P,), dtype=torch.float32, device=device)
        self.kflag = torch.zeros((1 << 16,), dtype=i32, device=device)
        self.ksn = torch.full((KPRIV_N + KPRIV_P,), KSENT_I32, dtype=i32, device=device)
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count


_WORKSPACES: Dict[torch.device, _Workspace] = {}


def _workspace(device: torch.device) -> _Workspace:
    if device not in _WORKSPACES:
        _WORKSPACES[device] = _Workspace(device)
    return _WORKSPACES[device]


class FusedMoeW4A16:
    """One layer's fused experts over weights repacked by ``pack_nvfp4_experts_``.

    gs13 / gs2: fp32 global scales (W13: Marlin's gate column); norm_weight: the post-expert norm's effective weight;
    local_start: the rank's first global expert id; rep: EP replica table (``ep_plan``), replicas after the 32 own rows."""

    def __init__(self, w13, w13_sf, w2, w2_sf, gs13, gs2, norm_weight, eps, local_start, rep=None):
        assert w13.shape[0] >= NUM_LOCAL and w13.shape[1] == 2 * INTER and w13.shape[2] * 2 == HIDDEN
        self.w13, self.w13_sf, self.w2, self.w2_sf = w13, w13_sf, w2, w2_sf
        # Marlin multiplies by the bf16-rounded global scale; the kernels apply 2^7 (pack exponent offsets) on top.
        self.gs13 = gs13.to(torch.bfloat16).float().contiguous()
        self.gs2 = gs2.to(torch.bfloat16).float().contiguous()
        self.nw = norm_weight.float().contiguous()
        self.eps = float(eps)
        self.lo = int(local_start)
        self.rep, self.ph, self._pl = rep, torch.arange(NUM_LOCAL, dtype=torch.int32, device=w13.device), None
        self._pb = torch.empty((1024 + NUM_LOCAL,), dtype=torch.int32, device=w13.device)  # plan: remapped ids | rows
        self._bw = torch.zeros((864,), dtype=torch.int32, device=w13.device)  # prefill replica split (pf_bal)
        self.ws = _workspace(w13.device)
        self._tmaps: Dict[int, torch.Tensor] = {}
        self._plans: Dict[int, Tuple[_Inst, int, int]] = {}
        self.tensor_maps(), self.tensor_maps(1)  # host-to-device copies: build outside CUDA graph capture

    # -- kernel plans
    def _mod(self, inst: _Inst):
        return _ep_module() if inst.ep else _verwg_module()

    def _query(self, inst: _Inst, mode: int, smem: int = 0) -> int:
        fn = getattr(self._mod(inst), inst.name)
        t = self.w13
        args = [t] * 17 + ([] if inst.ep else [t] * 3) + [t, t]
        return int(fn(*args, 0, 0, 0, smem, 0.0, mode))

    def _plan(self, M: int) -> Tuple[_Inst, int, int]:
        """(instance, grid, dynamic smem) for M tokens"""
        if M not in self._plans:
            P = M * TOP_K
            inst = next((i for bound, i in RANGES if M <= bound), VERWG)
            smem = inst.smem(P)
            assert smem + self._query(inst, 2) <= SMEM_MAX, (M, inst.name)
            per_sm = self._query(inst, 1, smem)
            assert per_sm >= 1, (M, inst.name)
            grid = self.ws.nsm * min(inst.BPS, per_sm)
            self._plans[M] = (inst, grid, smem)
        return self._plans[M]

    def verwg_max_tokens(self) -> int:
        """largest M whose moe_verwg shared memory fits"""
        if not hasattr(self, "_verwg_max"):
            st = self._query(VERWG, 2)
            m = VERWG_MIN
            while VERWG.smem((m + 8) * TOP_K) + st <= SMEM_MAX:
                m += 8
            self._verwg_max = m
        return self._verwg_max

    def tensor_maps(self, pieces: int = 2) -> torch.Tensor:
        """4 x 128-byte tensor maps (W13 / W2 codes and scales, all rows), boxes of 16 rows x ``pieces`` 1 KB | 128 B pieces."""
        if pieces not in self._tmaps:
            maps, n = [], self.w13.shape[0]
            for t, d, k in ((self.w13, 256, 2), (self.w13_sf, 32, 2), (self.w2, 256, 1), (self.w2_sf, 32, 1)):
                maps.append(torch.empty((128,), dtype=torch.uint8))
                _ep_module().encode_tensor_map(t.data_ptr(), d, 4, k * n * 2048, 4 * d, 16 * d, d, pieces, 16, maps[-1])
            self._tmaps[pieces] = torch.cat(maps).to(self.w13.device)
        return self._tmaps[pieces]

    def plan(self, topk_ids: torch.Tensor) -> None:
        """EP replica plan (identical on every rank) for the next call with these ids, <= 128 tokens."""
        ids = topk_ids.to(torch.int32).contiguous()
        idl, ph = self._pb[: ids.numel()].view(ids.shape), self._pb[1024:]
        _ep_module().ep_plan(ids, self.rep, idl, ph, self.lo // NUM_LOCAL)
        self._pl = ids.data_ptr(), ids.shape, idl, ph

    # -- forward
    def __call__(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, out: Optional[torch.Tensor] = None,
        skip: bool = False,
    ) -> torch.Tensor:
        """x bf16 [M, 4096], topk_ids int [M, 8] global ids, topk_weights fp32 [M, 8]; ``out``: optional bf16 destination.
        ``skip`` (prefill path only): leave rows of tokens without a local expert untouched; (gd, s0, rps): also apply
        the SP pipe's guest plan."""
        M = x.shape[0]
        if out is None:
            out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
        assert out.shape == (M, HIDDEN) and out.dtype == torch.bfloat16 and out.is_contiguous()
        if M == 0:
            return out
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        pl, self._pl, ph = self._pl, None, self.ph
        if pl and pl[:2] == (ids.data_ptr(), ids.shape):
            ids, ph = pl[2:]
        tw = topk_weights.to(torch.float32).contiguous()
        if M < VERWG_MIN or M <= self.verwg_max_tokens():
            assert not skip
            self._launch(x, ids, tw, out, ph)
        else:
            n = -(-M // _PF_MAX)
            step, g = -(-M // n), isinstance(skip, tuple)
            for a in range(0, M, step):
                b = min(M, a + step)  # guest plan: s0 = the call's first token, counted from shard skip[1]
                self._prefill(x[a:b], ids[a:b], tw[a:b], out[a:b], (skip[0], skip[1] * skip[2] + a, skip[2]) if g else skip)
        return out

    def _prefill(self, x, ids, tw, out, skip=False):
        M, dev = x.shape[0], x.device
        P = M * TOP_K
        # Above _PF_CHUNK: scratch for half of the pairs and two passes (the second works only if > half are local).
        passes = (1, 2) if M > _PF_CHUNK and M % 2 == 0 else (0,)
        rows = (P if passes[0] == 0 else P // 2) + NUM_LOCAL * 8 + 16  # expert segments padded to 8 rows, + 16-row overrun
        xb, ib = (torch.empty((rows * 2 * HIDDEN,), dtype=torch.uint8, device=dev) for _ in range(2))
        ppos, tokof = torch.empty((P,), dtype=torch.int32, device=dev), torch.empty((rows,), dtype=torch.int32, device=dev)
        ssqp = torch.empty((rows * 16,), dtype=torch.float32, device=dev)
        gd, s0, rps = skip if isinstance(skip, tuple) else (self._bw, -1, 1)
        # skip=False: every rank sees the call's tokens (TP / gathered SP); from 1024 tokens (measured crossover) replicas
        # take the tail of a hot replicated expert's tokens (pf_bal)
        rep = self.rep if self.rep is not None and not skip and M >= 1024 else self._pb[:0]
        for ps in passes:
            _pf_module().pf_moe(self.tensor_maps(1), self.gs13, self.gs2, self.nw, x, ids, tw, xb, ib, ppos, tokof, ssqp,
                                self.ws.ctrp, out, self.lo, rows, self.ws.nsm, self.eps, ps, bool(skip), gd, s0, rps, self.ph, rep)

    def _launch(self, x, ids, tw, out, ph):
        M = x.shape[0]
        P = M * TOP_K
        inst, grid, smem = self._plan(M)
        ws, dev = self.ws, x.device
        inter = torch.empty((INTER // 512, P, 520), dtype=torch.bfloat16, device=dev)  # [kc][P][512 + 8 pad]
        y = torch.empty((P, HIDDEN), dtype=torch.bfloat16, device=dev)
        ssq = torch.empty((P,), dtype=torch.float64, device=dev)
        gtp = torch.empty((grid * 2 * ((P + 7) // 8 * 8),), dtype=torch.int16, device=dev)
        common = (self.w13, self.w13_sf, self.w2, self.w2_sf, self.gs13, self.gs2, self.nw, x, ids, tw, inter, y, ssq)
        if inst.ep:
            per = inst.WR * inst.MT * inst.NT * 4 * 32  # floats per K-split piece of one unit
            if inst is MID16:
                assert P <= 320
                cap, ks = (1 << 21) // (3 * per), ws.ksn
            else:
                cap, ks = min(KPRIV_N // (3 * per), ws.kflag.numel() // inst.WR), ws.kscr
            fa, fq, pieces = inst.qspl
            xq = min(int(fq * grid), cap, 4095)
            xk = min(int(fa * grid), cap - xq, 4095)
            xk = xk | (xq << 12) | ({2: 1, 4: 2, 8: 3}[pieces] << 28)
            fn = getattr(_ep_module(), inst.name)
            fn(*common, ws.ctrg, out, gtp, ph, ks, ws.kflag, self.lo, xk, grid, smem, self.eps, 0)
        else:
            nhc = P // 64 + NUM_LOCAL // 2 + 1  # max hot chunks
            xg = torch.empty((nhc * 524288,), dtype=torch.uint8, device=dev)  # gathered x of hot chunks
            ih = torch.empty((nhc * 524288,), dtype=torch.uint8, device=dev)  # hot intermediate
            xk = min(int(KSV * grid), KPRIV_N // 8192, ws.kflag.numel() // 8)
            fn = getattr(_verwg_module(), inst.name)
            fn(*common, ws.ctrv, out, gtp, ph, self.tensor_maps(), xg, ih, ws.kscr, ws.kflag, self.lo, xk, grid, smem,
               self.eps, 0)


def compile_fused_moe_w4a16(device: torch.device) -> None:
    """Build (or load the cached) JIT modules and the device's shared workspace (at weight-loading time)."""
    _ep_module()
    _verwg_module()
    _pf_module()
    _workspace(device)


def fused_moe_w4a16_supported(num_local_experts, hidden_size, intermediate_size, top_k) -> bool:
    """SGLANG_MUSE_SPARK_FUSED_MOE=0 keeps SGLang's Marlin path."""
    if os.environ.get("SGLANG_MUSE_SPARK_FUSED_MOE", "1").lower() in ("0", "false"):
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    return (num_local_experts, hidden_size, intermediate_size, top_k) == (NUM_LOCAL, HIDDEN, INTER, TOP_K)


__all__ = ["FusedMoeW4A16", "compile_fused_moe_w4a16", "fused_moe_w4a16_supported", "pack_nvfp4_experts_"]
