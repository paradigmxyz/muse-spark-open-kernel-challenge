from __future__ import annotations
from typing import TYPE_CHECKING
import torch
from sglang.kernels.jit.utils import cache_once, load_jit
if TYPE_CHECKING:
    from tvm_ffi.module import Module
FFI_CUH = "muse_c4_moe/muse_c4_moe_ffi.cuh"
HID, TOPK, MCAP = 4096, 8, 512
GX_BYTES = 41_943_040
SSP_W = 256
ERR_WORDS = 64
LOCAL_EXPERTS = 32
DEFS = ["-DMOE_CHECK=0", "-DMOE_WGK=1", "-DMOE_GMAJOR=1", "-DMOE_UNR4=1", "-DMOE_FIN2=1", "-DMOE_DSS=1", "-DMOE_BM=1"]
DYN_MIN_TOKENS = 16
COSTS = (100, 140, 180, 230, 330)
GMIN, FFIN, COOP, PF, OPTS, PDL = 9, 0, 1, 0, 0, 1
def _cost16(anchors):
    pts = (1, 2, 4, 8, 16)
    out = []
    for nt in range(1, 17):
        i = max(j for j in range(5) if pts[j] <= nt)
        if pts[i] == nt:
            out.append(int(anchors[i]))
        else:
            a, b = pts[i], pts[i + 1]
            out.append(int(round(anchors[i] + (anchors[i + 1] - anchors[i]) * (nt - a) / (b - a))))
    return out
def _pack_costs16(anchors):
    c = _cost16(anchors)
    assert all(1 <= v < 32768 for v in c)
    return [sum(c[4 * k + i] << (16 * i) for i in range(4)) for k in range(4)]
@cache_once
def _module(dyn: bool, mcap: int = MCAP, epf: bool = True, nsx: bool = True, unr8: bool = True) -> Module:
    mod = load_jit(
        "c4_muse_moe_" + ("gdy" if dyn else "gdb") + (f"_m{mcap}" if mcap != 512 else "") + ("_epf" if epf else "") + ("_nsx" if nsx else "") + ("_u8" if unr8 else ""),
        cuda_files=[FFI_CUH],
        cuda_wrappers=[("setup", "MuseC4Moe::setup"), ("run", "MuseC4Moe::run"), ("attr", "MuseC4Moe::attr")],
        extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + DEFS + (["-DMOE_DYN=1"] if dyn else []) + (["-DMOE_EPF=1"] if epf else []) + (["-DMOE_NSX=1"] if nsx else []) + (["-DMOE_UNRN=8"] if unr8 else []) + ([f"-DMOE_MCAP={mcap}"] if mcap != 512 else []),
    )
    mod.setup()
    return mod
class DecodeMoe:
    def __init__(self, w13, w2, gs13, gs2, w1p, device, mcap: int = MCAP, epf: bool = True, nsx: bool = True, unr8: bool = True) -> None:
        assert mcap % 512 == 0 and 512 <= mcap <= 1536, mcap
        epf = epf and mcap <= 1024
        self.epf, self.nsx = epf, nsx
        self.mcap = mcap
        self.w13, self.w2 = w13, w2
        self.w13_estride = w13[0].numel() * w13.element_size()
        self.w2_estride = w2[0].numel() * w2.element_size()
        self.gs13, self.gs2 = gs13, gs2
        self.normw = (w1p.float() - 1.0).to(torch.bfloat16).contiguous()
        self.grid = torch.cuda.get_device_properties(device).multi_processor_count
        gx = GX_BYTES * (mcap // 512)
        self.xg = torch.empty((gx,), dtype=torch.uint8, device=device)
        self.ig = torch.empty((gx,), dtype=torch.uint8, device=device)
        self.z = torch.empty((TOPK * mcap, HID), dtype=torch.float32, device=device)
        self.ss = torch.zeros((TOPK * mcap * SSP_W,), dtype=torch.float32, device=device)
        self.err = torch.zeros((ERR_WORDS,), dtype=torch.int32, device=device)
        self.sync = torch.zeros((8,), dtype=torch.int32, device=device)
        self.cw = _pack_costs16(COSTS)
        self.mod_gdb, self.mod_gdy = _module(False, mcap, epf, nsx, unr8), _module(True, mcap, epf, nsx, unr8)
    def forward(self, x, ids, tw, ls: int, out=None):
        m = x.shape[0]
        ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()
        tw = tw if tw.dtype == torch.float32 and tw.is_contiguous() else tw.to(torch.float32).contiguous()
        x = x if x.is_contiguous() else x.contiguous()
        if out is None:
            out = torch.empty((m, HID), dtype=torch.bfloat16, device=x.device)
        step = -(-m // -(-m // self.mcap))
        for c0 in range(0, m, step):
            mc = min(step, m - c0)
            mod = self.mod_gdy if mc >= DYN_MIN_TOKENS else self.mod_gdb
            mod.run(x[c0:c0 + mc], ids[c0:c0 + mc], tw[c0:c0 + mc], out[c0:c0 + mc], self.w13, self.w2, self.gs13,
                         self.gs2, self.normw, self.xg, self.ig, self.z, self.ss, self.err, self.sync, mc, ls,
                         LOCAL_EXPERTS, self.cw[0], self.cw[1], self.cw[2], self.cw[3], GMIN, FFIN, COOP, PF, OPTS,
                         self.grid, PDL, self.w13_estride, self.w2_estride)
        return out
