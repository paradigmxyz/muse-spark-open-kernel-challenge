# SPDX-License-Identifier: Apache-2.0
"""Single-copy RS-wgmma NVFP4 experts for Muse Spark Open on Hopper.

The persistent weight layout is the decode-layer board's WGS layout: one lossless copy containing native NVFP4
codes and E4M3 block scales. T=8,16,32 use its B4 schedule (early device plan, stream-K RS-wgmma, and fused
column finalizer); T=1 and larger chunks use the same layout through the general WGS schedule.
"""

import logging
import os
from typing import Optional

import torch

from sglang.srt.layers.okc import jit

logger = logging.getLogger(__name__)

K = 4096
TOP_K = 8
MMAX = 384
EMAX = MMAX * TOP_K
JMAX = 32 + EMAX // 64 + 8
WGS_XROWS = EMAX + 8 * JMAX
WGS_FIXF = 2 * 160 * 4 * (8 * 512) + 2 * 160 * 4 + 136 * 16
MF_INTS = 4096
LARGE_PREFILL_MIN_TOKENS = 512
LARGE_PREFILL_MMAX = 1024
LARGE_PREFILL_EMAX = LARGE_PREFILL_MMAX * TOP_K
LARGE_PREFILL_JMAX = 32 + LARGE_PREFILL_EMAX // 64 + 8
LARGE_PREFILL_XROWS = LARGE_PREFILL_EMAX + 8 * LARGE_PREFILL_JMAX
LARGE_PREFILL_WGS_X_SLOTS = 2
LARGE_PREFILL_MF_XRS = 192
LARGE_PREFILL_MF_DA = 512
LARGE_PREFILL_MF_INTS = 6144
assert LARGE_PREFILL_JMAX <= LARGE_PREFILL_MF_XRS
assert LARGE_PREFILL_MF_DA + 2 * LARGE_PREFILL_JMAX * 16 <= LARGE_PREFILL_MF_INTS
# Bigger large-prefill builds, raced against the 1024-token build once per process at startup on a synthetic
# chunk of LARGE_PREFILL_RACE_TOKENS tokens (SGLANG_OKC_MOE_PREFILL_RACE=0: no race, 1024 only). A 1024 slice gives
# each local expert ~32 routes (half a 64-token job) and re-streams every local expert's weights once per slice.
# Shared memory per CTA (Hopper opt-in limit 232448 B): Smem (rounded up to 128 B; ~4.1 KB + 32 B per job slot +
# 5 B per route: eid, ent, pos) + weight ring x 36864 + x ring x 32768:
#   MMAX 1024 (today):        50432 + 3 x 36864 + 2 x 32768 = 226560
#   MMAX 1536 (2 weight slots): 72960 + 2 x 36864 + 2 x 32768 = 212224
#   MMAX 1920 (2 weight slots): 89856 + 2 x 36864 + 2 x 32768 = 229120
# MMAX 2048 needs 234752 with two x slots, and one x slot deadlocks (a stage frees its x slot in the next stage).
# Scratch per (device, stream): MMAX 1024 ~378 MB, 1536 ~555 MB, 1920 ~687 MB (_scratch_bytes).
LARGE_PREFILL_VARIANTS = (1536, 1920)
LARGE_PREFILL_RACE_TOKENS = 16384
LARGE_PREFILL_RACE_REPS = 5
LARGE_PREFILL_RACE_MAX_ERR = 1e-3
LARGE_PREFILL_RACE_MIN_GAIN = 0.02
WGS_JOB_COST_A = (207 * 16 + 160) << 5  # the kernel's largest phase-A cost of one job (wgs_prefix)
POST_EPS = 1e-8

_WGS_DECL = """
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x,
    torch::Tensor ids, torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_attrs();
"""

_BASE_DEFINES = ("OKC_NW=16", "OKC_FAST1=0", "OKC_EPI4=0", "OKC_WGS=1")
_B4_DEFINES = (
    "OKC_B4FIN=1", "OKC_WGSNOSPLITB=1", "OKC_WGSNSOVH=530",
    "OKC_L5F=1", "OKC_L5P=1", "OKC_EPF=1",
)
_LARGE_PREFILL_DEFINES = (
    f"OKC_MMAX={LARGE_PREFILL_MMAX}", f"OKC_WGSNX={LARGE_PREFILL_WGS_X_SLOTS}",
    f"OKC_MF_XRS={LARGE_PREFILL_MF_XRS}", f"OKC_MF_DA={LARGE_PREFILL_MF_DA}",
    f"OKC_MF_INTS={LARGE_PREFILL_MF_INTS}",
)


def _wgs_layout(mmax: int):
    """(EMAX, JMAX, XROWS, MF_XRS, MF_DA, MF_INTS) of a WGS build with OKC_MMAX = mmax (moe_wgs.cu's static_asserts)."""
    emax = mmax * TOP_K
    jmax = 32 + emax // 64 + 8
    mf_xrs = -(-jmax // 32) * 32
    mf_da = 128 + 2 * mf_xrs
    mf_ints = -(-(mf_da + 2 * jmax * 16) // 1024) * 1024
    return emax, jmax, emax + 8 * jmax, mf_xrs, mf_da, mf_ints


def _scratch_bytes(emax: int, xrows: int, mf_ints: int) -> int:
    return 4 * (8 + 1024 + emax + mf_ints) + 4 * (emax + emax * K + WGS_FIXF) + 2 * (emax + 2 * xrows) * K


def _big_prefill_defines(mmax: int):
    _, _, _, mf_xrs, mf_da, mf_ints = _wgs_layout(mmax)
    return (f"OKC_MMAX={mmax}", "OKC_WGSNX=2", "OKC_WGSNS=2", f"OKC_MF_XRS={mf_xrs}", f"OKC_MF_DA={mf_da}",
            f"OKC_MF_INTS={mf_ints}")


def _is_rank0() -> bool:
    try:
        import torch.distributed as dist

        return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def _prmt_scales_exact(*scales: torch.Tensor) -> bool:
    """The board's short PRMT scale decoder is exact for this ordinary positive-E4M3 range."""
    for sf in scales:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


_REG_HJ = ((0, 0), (1, 0), (0, 2), (1, 2))


def _stored_pos():
    pos = {}
    for reg in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for bit, out in outb.items():
                shift = (0, 28, 22, 18 if bit == 2 else 26)[reg]
                pos[(reg, up, bit)] = (out + shift) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _pack_codes_nat(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Native codes to the DQ7 register layout in natural mma K order."""
    c = codes.index_select(0, rows)
    nrows, k2 = c.shape
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(nrows, k2 * 2)
    n = nib.view(nrows // 16, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (half, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., half, q, up]
            for bit in range(4):
                word |= ((code >> bit) & 1) << _POS[(reg, up, bit)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src(device=None):
    p = torch.arange(256, device=device)
    s, c = p >> 4, p & 15
    lg, j = s >> 2, s & 3
    t, i = (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + j) + 4 * lg + i


def _kperm_codes(codes: torch.Tensor) -> torch.Tensor:
    nrows, k2 = codes.shape
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(nrows, k2 * 2 // 256, 256)
    nib = nib.index_select(2, _kperm_src(codes.device)).reshape(nrows, k2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_gate_rows(rows: torch.Tensor) -> torch.Tensor:
    r = rows.view(-1, 2, 8)
    gate, up = r[:, 0].reshape(-1), r[:, 1].reshape(-1)
    p = torch.arange(gate.numel(), device=rows.device)
    col = (p >> 8) * 256 + _kperm_src(rows.device)[p & 255]
    return torch.stack((gate.index_select(0, col).view(-1, 8), up.index_select(0, col).view(-1, 8)), 1).reshape(-1)


def _wgs_one(codes: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """One expert as [256-row unit, 16 K stages, 4 warpgroups, 9216 bytes]."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    nrows = rows.numel()
    nb, nub = nrows // 16, nrows // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous()
    return torch.cat((cb, s.view(nub, 16, 4, 1024)), dim=3).contiguous()


def _interleaved_wgs_view(
    codes: torch.Tensor, sf: torch.Tensor, output_shape: tuple[int, ...]
) -> Optional[torch.Tensor]:
    """Return the shared loader allocation as a packed WGS view, if present.

    The OKC loader places each expert's native codes and block scales next to
    one another in one byte storage.  That lets repacking overwrite one expert
    at a time after its temporary packed value has been produced.  Ordinary
    standalone tensors intentionally fall back to an out-of-place allocation.
    """
    code_bytes = codes[0].numel() * codes.element_size()
    scale_bytes = sf[0].numel() * sf.element_size()
    expert_bytes = code_bytes + scale_bytes
    same_storage = (
        codes.untyped_storage().data_ptr() == sf.untyped_storage().data_ptr()
    )
    layout_ok = (
        same_storage
        and codes.element_size() == 1
        and sf.element_size() == 1
        and codes.storage_offset() == 0
        and sf.storage_offset() == code_bytes
        and codes.stride(0) == expert_bytes
        and sf.stride(0) == expert_bytes
        and codes[0].is_contiguous()
        and sf[0].is_contiguous()
    )
    if not layout_ok:
        return None
    flat = codes.as_strided((codes.shape[0], expert_bytes), (expert_bytes, 1))
    return flat.view(output_shape)


def _wgs_repack(codes: torch.Tensor, sf: torch.Tensor, gated: bool) -> torch.Tensor:
    """Repack experts, in-place for the production interleaved loader storage."""
    experts, nrows, _ = codes.shape
    rb = torch.arange(K // 8, device=codes.device)
    g = torch.arange(8, device=codes.device)
    if gated:
        rows = torch.stack((8 * rb[:, None] + g, K + 8 * rb[:, None] + g), 1).reshape(-1)
        rows = _kperm_gate_rows(rows)
    else:
        rows = torch.arange(nrows, device=codes.device)
    output_shape = (experts, nrows // 256, 16, 4, 9216)
    out = _interleaved_wgs_view(codes, sf, output_shape)
    if out is None:
        out = torch.empty(output_shape, dtype=torch.uint8, device=codes.device)
    for expert in range(experts):
        # Build before overwriting: codes/sf and out share this expert's bytes
        # on the serving load path.  No other expert is copied or retained.
        packed = _wgs_one(codes[expert].view(torch.uint8), sf[expert], rows)
        out[expert].copy_(packed)
        del packed
    return out


_SCRATCH = {}
# str(device) -> the raced large-prefill MMAX (None: the 1024-token build)
_PREFILL_CHOICE = {}


def _scratch(device, large_prefill: bool, mmax: Optional[int] = None):
    # A stream serializes all of its MoE launches, including different layers,
    # so sharing within one stream is safe.  Capture/overlap streams must not
    # alias: two concurrent forwards would otherwise race every flag and data
    # region in this workspace.  A bigger prefill build (mmax) gets its own
    # workspace: its flag and stream-K fixup regions sit at other offsets.
    stream = torch.cuda.current_stream(device)
    key = (str(device), large_prefill, mmax, int(stream.cuda_stream))
    if key not in _SCRATCH:
        emax = LARGE_PREFILL_EMAX if large_prefill else EMAX
        xrows = LARGE_PREFILL_XROWS if large_prefill else WGS_XROWS
        mf_ints = LARGE_PREFILL_MF_INTS if large_prefill else MF_INTS
        if mmax is not None:
            emax, _, xrows, _, _, mf_ints = _wgs_layout(mmax)
        flags = torch.zeros(8 + 1024 + emax + mf_ints, dtype=torch.int32, device=device)
        work = torch.zeros(emax + emax * K + WGS_FIXF, dtype=torch.float32, device=device)
        inter = torch.zeros((emax + 2 * xrows) * K, dtype=torch.bfloat16, device=device)
        _SCRATCH[key] = [flags, work, inter]
    return _SCRATCH[key]


class OkcMoE:
    """One EP rank's experts in a single WGS layout."""

    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, local_start: int, n_experts: int,
                 large_prefill: Optional[bool] = None):
        self.count = int(w13.shape[0])
        self.n_experts = int(n_experts)
        self.local_start = int(local_start)
        expected = (
            ("gate_up_proj", w13, (self.count, 2 * K, K // 2), torch.uint8),
            (
                "gate_up_proj_weight_scale",
                w13_sf,
                (self.count, 2 * K, K // 16),
                torch.float8_e4m3fn,
            ),
            ("gate_up_proj_weight_scale_2", w13_gs, (self.count,), torch.float32),
            ("down_proj", w2, (self.count, K, K // 2), torch.uint8),
            ("down_proj_weight_scale", w2_sf, (self.count, K, K // 16), torch.float8_e4m3fn),
            ("down_proj_weight_scale_2", w2_gs, (self.count,), torch.float32),
        )
        for name, tensor, shape, dtype in expected:
            if (
                tuple(tensor.shape) != shape
                or tensor.dtype != dtype
                or tensor.device != w13.device
            ):
                raise ValueError(
                    f"okc moe: {name} must be {shape} {dtype} on {w13.device}; "
                    f"got {tuple(tensor.shape)} {tensor.dtype} on {tensor.device}. Set SGLANG_OKC_MOE=0"
                )
        if not 0 < self.count <= 32:
            raise ValueError(
                f"okc moe supports at most 32 local experts, got {self.count}; "
                "set SGLANG_OKC_MOE=0"
            )
        if self.local_start < 0 or self.local_start + self.count > self.n_experts:
            raise ValueError(
                f"okc moe invalid local expert range [{self.local_start}, {self.local_start + self.count}) "
                f"for {self.n_experts} global experts"
            )
        device = w13.device
        scale_defs = ("OKC_PRMTSC=1",) if _prmt_scales_exact(w13_sf, w2_sf) else ()
        defs = _BASE_DEFINES + scale_defs
        functions = ["okc_run", "okc_set_pdl", "okc_attrs"]
        if large_prefill is None:
            large_prefill = os.environ.get("SGLANG_OKC_MOE_LARGE_PREFILL", "1") != "0"
        self.large_prefill = bool(large_prefill)
        self.defs = defs
        self.prefill_big = None
        self.prefill_big_mmax = 0
        self.main = jit.build("moe_wgs", "moe_wgs.cu", _WGS_DECL, functions, defines=defs)
        self.b4 = jit.build("moe_wgs_b4", "moe_wgs.cu", _WGS_DECL, functions, defines=defs + _B4_DEFINES)
        self.prefill = None
        if self.large_prefill:
            self.prefill = jit.build(
                "moe_wgs_large_prefill", "moe_wgs.cu", _WGS_DECL, functions,
                defines=defs + _LARGE_PREFILL_DEFINES,
            )
        self.main.okc_set_pdl(0)
        self.b4.okc_set_pdl(0)
        if self.prefill is not None:
            self.prefill.okc_set_pdl(0)
        self.w13 = _wgs_repack(w13, w13_sf, gated=True)
        self.w2 = _wgs_repack(w2, w2_sf, gated=False)
        self.gs13 = w13_gs.float().contiguous()
        self.gs2 = w2_gs.float().contiguous()
        lut = torch.arange(256, dtype=torch.int32, device=device).to(torch.uint8)
        lut = (lut.view(torch.float8_e4m3fn).float() * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32)
        self.lut = (lut | (lut << 16)).contiguous()
        self.w1p: Optional[torch.Tensor] = None
        self.device = device
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count

    @classmethod
    def from_muse_layer(cls, layer) -> "OkcMoE":
        gs = layer.gate_up_proj_weight_scale_2
        if gs.dim() == 2:
            if gs.shape[1] >= 2 and not torch.allclose(gs[:, 0], gs[:, 1]):
                logger.warning("okc moe: gate/up global scales differ; using the gate column, as Marlin does")
            gs = gs[:, 0]
        return cls(layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data, gs.contiguous(),
                   layer.down_proj.data, layer.down_proj_weight_scale.data, layer.down_proj_weight_scale_2.data,
                   local_start=layer.local_expert_offset, n_experts=layer.global_num_experts)

    @torch.no_grad()
    def bind_post_norm(self, post_expert_norm) -> None:
        from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

        if not isinstance(post_expert_norm, MuseSpark1xRMSNormWithInputScale):
            raise ValueError("okc moe implements the weight-first post-expert norm only; set SGLANG_OKC_MOE=0")
        if abs(float(getattr(post_expert_norm, "eps", POST_EPS)) - POST_EPS) > 1e-12:
            raise ValueError("okc moe hardcodes the post-expert norm eps 1e-8; set SGLANG_OKC_MOE=0")
        w = post_expert_norm._get_effective_weight()
        if w is None:
            w = torch.ones(K, device=self.gs13.device)
        self.w1p = w.detach().to(torch.bfloat16).contiguous()
        # Exercise every compiled launch variant before the server captures its
        # first graph: main small/large, B4, and (when enabled) large prefill.
        warm_tokens = (
            (1, 16, 64, LARGE_PREFILL_MIN_TOKENS)
            if self.prefill is not None
            else (1, 16, 64)
        )
        for tokens in warm_tokens:
            x = torch.zeros((tokens, K), dtype=torch.bfloat16, device=self.gs13.device)
            ids = self.local_start + torch.arange(tokens * TOP_K, device=x.device) % self.count
            ids = ids.view(tokens, TOP_K).to(torch.int32)
            tw = torch.full((tokens, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=x.device)
            if tokens >= LARGE_PREFILL_MIN_TOKENS:
                module = self.prefill
            else:
                module = self.b4 if 8 <= tokens <= 32 else self.main
            self._run(x, ids, tw, module)
        if self.prefill is not None:
            self._bind_big_prefill()
        torch.cuda.synchronize(self.gs13.device)

    def _build_big_prefill(self, mmax: int):
        functions = ["okc_run", "okc_set_pdl", "okc_attrs"]
        module = jit.build(f"moe_wgs_prefill{mmax}", "moe_wgs.cu", _WGS_DECL, functions,
                           defines=self.defs + _big_prefill_defines(mmax))
        module.okc_set_pdl(0)
        return module

    def _bind_big_prefill(self) -> None:
        """Race the large-prefill builds once per process (first layer); every layer then uses the winner."""
        key = str(self.device)
        if key not in _PREFILL_CHOICE:
            choice = None
            if os.environ.get("SGLANG_OKC_MOE_PREFILL_RACE", "1") != "0":
                try:
                    choice = self._race_large_prefill()
                except Exception as e:
                    logger.warning("okc moe prefill race failed, keeping the %d-token build: %r", LARGE_PREFILL_MMAX, e)
                    choice = None
                finally:
                    # the race ran on the load stream, which never runs a forward: drop its bigger workspaces
                    for k in [k for k in _SCRATCH if k[2] is not None]:
                        del _SCRATCH[k]
            _PREFILL_CHOICE[key] = choice
        mmax = _PREFILL_CHOICE[key]
        if mmax is None:
            return
        try:
            self.prefill_big = self._build_big_prefill(mmax)
            self.prefill_big_mmax = mmax
        except Exception as e:
            logger.warning("okc moe: %d-token prefill build failed, keeping the %d-token build: %r",
                           mmax, LARGE_PREFILL_MMAX, e)
            self.prefill_big = None
            self.prefill_big_mmax = 0

    def _race_large_prefill(self) -> Optional[int]:
        """Time the 1024-token build and each bigger build on one synthetic chunk; return the winner's MMAX or None.

        Routing is uniform over all global experts (distinct top-8 per token, like the router); only this rank's
        experts count.  A bigger build must match the 1024 build (relative L2 <= 1e-3: same NVFP4 math, only the
        stream-K summation order differs) and beat it by 2% on the median of LARGE_PREFILL_RACE_REPS timed runs.
        """
        dev = self.device
        tokens = LARGE_PREFILL_RACE_TOKENS
        gen = torch.Generator(device=dev)
        gen.manual_seed(0)
        x = torch.randn((tokens, K), generator=gen, device=dev, dtype=torch.bfloat16)
        ids = torch.rand((tokens, self.n_experts), generator=gen, device=dev).topk(TOP_K, dim=1).indices
        ids = ids.to(torch.int32).contiguous()
        tw = torch.softmax(torch.randn((tokens, TOP_K), generator=gen, device=dev), dim=1).contiguous()
        buf = torch.empty_like(x)
        ref = self._run_prefill(x, ids, tw, torch.empty_like(x)).float()
        runs = {LARGE_PREFILL_MMAX: lambda: self._run_prefill(x, ids, tw, buf)}
        notes = {}
        failed = False
        for mmax in LARGE_PREFILL_VARIANTS:
            try:
                emax, _, xrows, _, _, mf_ints = _wgs_layout(mmax)
                if (emax // 64 + 31) * WGS_JOB_COST_A * self.nsm >= 2**32:
                    notes[mmax] = "skip(sm)"
                    continue
                need = _scratch_bytes(emax, xrows, mf_ints)
                if torch.cuda.mem_get_info(dev)[0] < need + (2 << 30):
                    notes[mmax] = "skip(mem)"
                    continue
                module = self._build_big_prefill(mmax)
                out = self._run_big_prefill(x, ids, tw, torch.empty_like(x), module, mmax)
                # okc_run does not check its launch: surface a launch error here, inside this variant's try
                torch.cuda.synchronize(dev)
                out = out.float()
                err = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
                del out
                if not err <= LARGE_PREFILL_RACE_MAX_ERR:
                    notes[mmax] = f"reject(err {err:.1e})"
                    continue
                notes[mmax] = f"err {err:.1e}"
                runs[mmax] = (lambda m, mm: lambda: self._run_big_prefill(x, ids, tw, buf, m, mm))(module, mmax)
            except Exception as e:
                failed = True
                notes[mmax] = f"fail({type(e).__name__})"
                logger.warning("okc moe prefill race: %d-token build failed: %r", mmax, e)
        # interleaved rounds (warmup 2, then the timed reps): clock and L2 drift hit every build alike
        times = {m: [] for m in runs}
        for r in range(2 + LARGE_PREFILL_RACE_REPS):
            for m, fn in runs.items():
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                fn()
                end.record()
                end.synchronize()
                if r >= 2:
                    times[m].append(start.elapsed_time(end))
        torch.cuda.synchronize(dev)
        med = {m: sorted(t)[len(t) // 2] for m, t in times.items()}
        choice = None
        if not failed:
            best = min(med, key=med.get)
            if best != LARGE_PREFILL_MMAX and med[best] <= (1 - LARGE_PREFILL_RACE_MIN_GAIN) * med[LARGE_PREFILL_MMAX]:
                choice = best
        if _is_rank0():
            parts = []
            for m in (LARGE_PREFILL_MMAX,) + LARGE_PREFILL_VARIANTS:
                parts.append(f"{m}=" + (f"{med[m]:.3f}ms" if m in med else "-") + (f"({notes[m]})" if m in notes else ""))
            logger.info("okc moe prefill race: T=%d %s -> %d", tokens, " ".join(parts), choice or LARGE_PREFILL_MMAX)
        return choice

    def _weights(self):
        # The WGS build reads only entries 2, 5, 6, 7, 12, and 13; repeated entries are aliases, not copies.
        return [self.w13, self.w13, self.gs13, self.w2, self.w2, self.gs2, self.lut, self.w1p,
                self.w13, self.w2, self.w13, self.w2, self.w13, self.w2]

    def _run(self, x, ids, weights, module, out=None, mmax=None):
        if out is None:
            out = torch.empty_like(x)
        scratch = _scratch(self.device, self.large_prefill, mmax)
        module.okc_run(
            self._weights(),
            scratch,
            x,
            ids,
            weights,
            out,
            self.local_start,
            self.count,
            self.nsm,
        )
        return out

    def _run_standard(self, x, ids, weights, out=None):
        if out is None:
            out = torch.empty_like(x)
        for start in range(0, x.shape[0], MMAX):
            end = min(start + MMAX, x.shape[0])
            module = self.b4 if 8 <= end - start <= 32 else self.main
            self._run(
                x[start:end],
                ids[start:end],
                weights[start:end],
                module,
                out[start:end],
            )
        return out

    def __call__(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
        if self.w1p is None:
            raise RuntimeError("okc moe: bind_post_norm was not called (post_load_weights)")
        x = x.contiguous()
        if x.shape[0] == 0:
            return x.new_zeros((0, K))
        ids = topk_ids.to(torch.int32).contiguous()
        weights = topk_weights.to(torch.float32).contiguous()
        assert ids.shape == weights.shape and ids.shape[1] == TOP_K
        out = torch.empty_like(x)
        if self.prefill is None or x.shape[0] < LARGE_PREFILL_MIN_TOKENS:
            return self._run_standard(x, ids, weights, out)
        if self.prefill_big is not None and x.shape[0] > LARGE_PREFILL_MMAX:
            return self._run_big_prefill(x, ids, weights, out, self.prefill_big, self.prefill_big_mmax)
        return self._run_prefill(x, ids, weights, out)

    def _run_big_prefill(self, x, ids, weights, out, module, mmax: int):
        # ceil(T / mmax) near-equal slices: every slice fits the build, and for T > 1024 each is > mmax / 2 >= 768
        tokens = x.shape[0]
        n = -(-tokens // mmax)
        for i in range(n):
            start, end = tokens * i // n, tokens * (i + 1) // n
            self._run(x[start:end], ids[start:end], weights[start:end], module, out[start:end], mmax)
        return out

    def _run_prefill(self, x, ids, weights, out):
        for start in range(0, x.shape[0], LARGE_PREFILL_MMAX):
            end = min(start + LARGE_PREFILL_MMAX, x.shape[0])
            if end - start >= LARGE_PREFILL_MIN_TOKENS:
                self._run(
                    x[start:end],
                    ids[start:end],
                    weights[start:end],
                    self.prefill,
                    out[start:end],
                )
            else:
                self._run_standard(x[start:end], ids[start:end], weights[start:end], out[start:end])
        return out
