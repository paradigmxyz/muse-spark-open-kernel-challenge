# okc: problem=muse_decode_layer
# okc-strip: tools/okc_strip.py from x98bs.py (sha256 8adc800d436d)
import os
from typing import TypedDict
import torch
import torch.nn.functional as F
class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor
class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int
class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config
D_MODEL = 8192
D_POOL = 4096
D_EXPERT = 4096
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
QKV_GATE_OUT = (2 * NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
WINDOW = 2048
ROPE_THETA = 500000.0
QK_SCALE_FACTOR = 5.4730064863875
SM_SCALE = 0.125
ROUTER_SCALE = 0.1767766952966369
RESIDUAL_TEMPERATURE = 0.3
RESIDUAL_GATE_EPS = 1e-3
TOP_K = 8
N_EXPERTS = 256
LOCAL_EXPERTS = 32
UNPOOL_SLICE = 1024
UNPOOL_SLICE_MAX_TOKENS = 8
PRE_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8
def _residual_coeffs(gate: torch.Tensor):
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RESIDUAL_GATE_EPS))
    return alpha.contiguous(), beta.contiguous()
G2F = 4
G2F_STRIDE = 32
DIRECT_ROUTE = 1024
ROW_LOOP = 1048576
USE_ROW_LOOP = True
MOE_HOT = HOT = 4096
USE_MOE_HOT = True
MOE_HOT_LPT = True
MOE_HOT_THRESHOLD = 32
MAXSH = 536870912
BDIAG = 1
KHALF = 1048576
SIGNAL = 16777216
MOE2_TIERS_OLD = False
MOE2_KEEP_OLD = False
BD_M1 = 3
BD_MT = 2
K2_B16 = 4
K2_B32 = 4
K2_CNT_OFF = 1 << 19
K2_PART = 1 << 22
USE_VERIFY_CAPS = True
HOT_MIN_M = 65
HOT_T16 = 32
HOT_T32 = 32
_M1 = ((8, 1, 4, 2, 3, 134285056), (8, 1, 4, 2, 4, 134286848))
BDX = 8192
M1_CAP = 4
_M1BD = ((8, 1, 4, 2, 4, 134285056 | BDIAG | BDX | (ROW_LOOP if M1_CAP else 0)), (8, 1, 4, 2, 5, 134286848 | BDIAG | BDX))
BDRES = 67108864
BD_RES = 0
PNORM = 64
MOE54_T1 = True
MOE54_MID = False
MOE54_XSMEM = 0
ATT36_BOUND = False
MOE_MEM12 = 0
DEV_SKIP = ""
MID_DEV_DEFS = ""
TS2_SHORT = 0
class _NoLaunch:
    def __getattr__(self, name):
        return lambda *a, **k: None
def _dsk(name):
    return bool(DEV_SKIP) and name in DEV_SKIP.split(",")
ATT_NOWAIT_BOUND = False
BND32_BOUND = False
PRJ56_SER = False
MOE54_MID2 = False
LPT_25_40 = True
def _bd(c):
    v = c[5]
    return bool(v & BDIAG and v & 1024 and not v & (2 | 8388608))
def _bdm(c):
    v = c[5]
    return bool(v & BDIAG and c[0] == 8 and v & 2 and not v & 4194304)
def _mt(c1, c2):
    return tuple(c[:5] + (c[5] | (BDIAG if BD_MT >> i & 1 else 0),) for i, c in enumerate((c1, c2)))
ROW_CAPS = (0, 8, 10, 12, 13, 15, 16, 16, 17, 17, 18, 19, 19, 19, 20, 21, 21, 22, 22, 22,
            22, 22, 23, 23, 24, 25, 25, 25, 25, 25, 26, 26, 26, 27, 27, 28, 28, 28, 28, 28,
            29, 29, 30, 30, 30, 31, 31)
VERIFY_CAPS16 = (31, 33, 33, 34, 35, 36, 37, 40, 40, 42, 43)
VERIFY_CAPS16_LO = (27, 29, 30)
VERIFY_CAPS32 = (34, 36, 36, 36, 37, 38, 38, 38, 39, 39, 40, 41, 41, 42, 42, 43, 43, 44, 45, 45, 46, 48, 48, 48,
                 48, 50, 50, 50, 50, 53, 53, 53, 56, 58, 58, 58, 58, 59, 59, 59, 59, 59, 60, 61, 61)
def _row_cap(m, lc):
    if M1_CAP and lc == 32 and m == 1:
        return M1_CAP
    if USE_VERIFY_CAPS and lc == 32 and MOE_BT16_MIN <= m <= 64:
        return VERIFY_CAPS16_LO[(m - 41) // 8]
    if USE_VERIFY_CAPS and lc == 32 and 64 < m <= 152:
        return VERIFY_CAPS16[(m - 65) // 8]
    if USE_VERIFY_CAPS and lc == 32 and 152 < m <= 512:
        return VERIFY_CAPS32[(m - 153) // 8]
    if MOE2_LE16_OLD and MOE2_CAP_LE16 is not None and lc == 32 and 8 < m <= 16:
        return MOE2_CAP_LE16
    return ROW_CAPS[m - 1] if lc == 32 and 1 <= m <= len(ROW_CAPS) else 0
def _row_loop(c):
    v = c[5]
    return bool(v & ROW_LOOP and (v & 2 or (v & 1024 and not v & 8388608)) and not v & 4194304)
MOE2_LE16_OLD = True
MOE2_CAP_LE16 = 16
MOE2_LE24_OLD = True
MOE_DR_MAX, MOE_M8, MOE_A24_MAX, MOE_RL_MAX, MOE_BT16_MIN = 7, "x33", 24, 47, 55
DRV, DRV_LO = 0, 5
TIL34, TIL34_MIN = 0, 13
_TIL_SETS = ((0, 0), (1, 0), (0, 1), (0, 2))
MOE2_OVERRIDE = {}
MOE2_ALT = []
def _tiles0(m):
    ov = MOE2_OVERRIDE.get(next((hi for hi in (1, 8, 24, 40, 64, 152, 512) if m <= hi), 512)) if MOE2_OVERRIDE else None
    return ov if ov is not None else _tiles1(m)
def _tiles1(m):
    if m <= 1:
        return tuple((_M1BD[i][:5] + (_M1BD[i][5] | (BDRES if BD_RES >> i & 1 else 0),)) if BD_M1 >> i & 1 else c
                     for i, c in enumerate(_M1))
    if m <= min(MOE_DR_MAX, 8):
        if DRV and m >= DRV_LO:
            return _mt((8, 4, 1, 2, 3, 134287110 | ROW_LOOP | MAXSH), (8, 1, 4, 2, 3, 134286854))
        return _mt((8, 2, 2, 2, 4, 134287110 | ROW_LOOP), (8, 1, 4, 2, 3, 134286854))
    if m <= 8 and MOE_M8 == "moe":
        return _mt((8, 4, 1, 2, 3, 134286086 | ROW_LOOP | MAXSH), (8, 1, 4, 2, 3, 134285830))
    if m <= 16 and MOE2_LE16_OLD:
        if TIL34 and m >= TIL34_MIN:
            g1 = (8, 4, 1, 2, 4, 134286086 | ROW_LOOP) if TIL34 == 1 else (8, 4, 1, 2, 3, 134286086 | ROW_LOOP | MAXSH)
            return _mt(g1, (8, 2, 2, 2, 4, 134285830))
        return _mt((8, 2, 2, 2, 4, 134286086 | ROW_LOOP), (8, 2, 2, 2, 4, 134285830))
    if m <= MOE_A24_MAX and MOE2_LE24_OLD:
        return _mt((8, 4, 1, 2, 4, 134286086 | ROW_LOOP), (8, 1, 4, 2, 3, 134285830))
    if m <= MOE_A24_MAX:
        return _mt((8, 4, 1, 2, 3, 134286086 | ROW_LOOP | MAXSH), (8, 1, 4, 2, 3, 134285830))
    if m <= MOE_RL_MAX:
        return _mt((8, 4, 1, 2, 3, 134286086 | ROW_LOOP | MAXSH), (8, 2, 2, 2, 3, 134285830))
    if m < MOE_BT16_MIN:
        return _mt((8, 4, 1, 2, 3, 134286086 | MAXSH), (8, 2, 2, 2, 3, 134285830))
    if m <= 152:
        return (16, 4, 1, 2, 3, 134292230 | ROW_LOOP), (16, 4, 1, 2, 3, 134294022)
    return (32, 8, 1, 2, 4, 404857606 | ROW_LOOP), (32, 8, 1, 2, 3, 404793862)
WSB = 16
BULK_ALL = 0
BULK_T = BULK_ALL
def _tier(m):
    tm = (1, MOE_DR_MAX, MOE_A24_MAX, MOE_RL_MAX, MOE_BT16_MIN - 1, 152)
    return next((t for t, hi in enumerate(tm) if m <= hi), len(tm))
XB = 67108864
RX = 268435456
CG = 8388608
ACQ_ALL = 0x3e
ACQ_T = ACQ_ALL
OPB_ALL = 0x7c
OPB_T = OPB_ALL
RX_ALL = 0x3fc
RX_T = RX_ALL
CG_ALL = 0
CG_T = CG_ALL
XB_ONLY = 1
def _xbits(m, g, c, a, o, r, d):
    t, v = _tier(m), 0
    if c[5] & 2 and (o, a)[g] >> t & 1:
        v |= XB
    if c[0] == 8 and r >> (2 * t + g) & 1:
        v |= RX
    if g == 1 and c[5] & 2 and c[5] & 4 and d >> t & 1:
        v |= CG
    return v
def _tiles(m):
    t = _tier(m)
    msk = (ACQ_T & ACQ_ALL, OPB_T & OPB_ALL, RX_T & RX_ALL, CG_T & CG_ALL)
    return tuple(c[:5] + (c[5] | (WSB if (BULK_T & BULK_ALL) >> (2 * t + g) & 1 else 0) | _xbits(m, g, c, *msk),)
                 for g, c in enumerate(_tiles0(m)))
K2_B8 = 2
K2_B8_T = (29, 38)
def _k2(m):
    if m < MOE_BT16_MIN:
        return K2_B8 if K2_B8_T[0] <= m <= K2_B8_T[1] else 0
    return K2_B32 if _tiles0(m)[1][0] == 32 else K2_B16
def _undirect(c):
    return c[:5] + (c[5] & ~DIRECT_ROUTE & ~(0 if c[5] & 2 else ROW_LOOP) & ~(BDIAG if _bd(c) else 0),)
def _enum_tile_configs():
    global BD_M1, BD_MT, BD_RES, DRV, TIL34
    saved = (BD_M1, BD_MT, BD_RES, DRV, TIL34)
    out = []
    try:
        for b1, bt, br in ((b1, bt, br) for b1 in (0, 3) for bt in (0, 3) for br in dict.fromkeys((0, saved[2]))):
            for DRV, TIL34 in _TIL_SETS:
                BD_M1, BD_MT, BD_RES = b1, bt, br
                for m in range(1, 513):
                    out += list(_tiles0(m))
    finally:
        BD_M1, BD_MT, BD_RES, DRV, TIL34 = saved
    out = list(dict.fromkeys(out))
    out += [_undirect(c) for c in out if c[5] & DIRECT_ROUTE]
    verify = [c for c in out if c[0] >= 16]
    out += [c[:5] + (c[5] | HOT,) for c in verify]
    k2 = [c[:5] + (c[5] | KHALF,) for c in verify if not (c[5] & 4096) and c[5] & 2048 and c[5] & 2 and c[5] & G2F]
    out += k2 + [c[:5] + (c[5] | HOT,) for c in k2]
    return list(dict.fromkeys(out))
TILE_CONFIGS = list(dict.fromkeys(_enum_tile_configs() + MOE2_ALT))
_WS_CFGS = {(g, c) for m in range(1, 513) for g, c in enumerate(_tiles0(m)) if BULK_ALL >> (2 * _tier(m) + g) & 1}
TILE_CONFIGS += [c[:5] + (c[5] | WSB,) for c in dict.fromkeys(TILE_CONFIGS)
                 if any(c[:5] + (c[5] & ~x,) == b for _, b in _WS_CFGS for x in (HOT, HOT | KHALF))]
def _xstrip(c):
    c = _undirect(c) if c[5] & DIRECT_ROUTE and not _bd(c) else c
    return c[:5] + (c[5] & ~(HOT | KHALF | WSB | BDIAG),)
_XB_BASE = {}
_til_saved = (DRV, TIL34)
for DRV, TIL34 in _TIL_SETS:
    for _m in range(2, 513):
        for _g, _c in enumerate(_tiles0(_m)):
            _XB_BASE.setdefault(_xstrip(_c), set()).add(_xbits(_m, _g, _c, ACQ_ALL, OPB_ALL, RX_ALL, CG_ALL))
DRV, TIL34 = _til_saved
def _xsets(c):
    b = _XB_BASE.get(_xstrip(c), {0})
    if XB_ONLY:
        return sorted(b)
    v = x = 0
    for y in b:
        v |= y
    out = []
    while True:
        x = (x - 1) & v
        out.append(x)
        if not x:
            return out
TILE_CONFIGS = list(dict.fromkeys(c[:5] + (c[5] | x,) for c in TILE_CONFIGS for x in _xsets(c)))
NPART = 1048576
NPART_MODE = 3
NPART_MAXM = 64
NPART_CT, NPART_T = 8, 64
_NPART_CFGS = frozenset(c[:5] + (c[5] | NPART,) for m in range(1, NPART_MAXM + 1) for c in (
    _tiles(m)[1], _undirect(_tiles(m)[1])) if c[0] == 8 and c[5] & 2048 and (c[5] & 2 or c[5] & 1024))
TILE_CONFIGS += sorted(_NPART_CFGS)
_OLD_G1_CONFIGS = [
    (8, 1, 4, 2, 3, 134219520),
    (8, 2, 2, 2, 4, 134287110),
    (8, 2, 2, 2, 4, 134286086),
    (8, 2, 2, 2, 4, 134286086 | 524288),
    (8, 4, 1, 2, 4, 134286086),
    (8, 4, 1, 2, 4, 142674688),
    (16, 4, 1, 2, 3, 134292230),
    (16, 4, 1, 2, 3, 134292230 | 524288),
    (16, 4, 1, 2, 3, 134292231),
    (32, 8, 1, 2, 4, 404857606),
    (32, 8, 1, 2, 4, 404857607),
]
_OLD_G2_CONFIGS = [
    (8, 1, 4, 2, 4, 134286848),
    (8, 2, 2, 2, 4, 134286854),
    (8, 2, 2, 2, 4, 134285830),
    (8, 2, 2, 2, 4, 134285830 | 524288),
    (8, 2, 2, 2, 4, 142674432),
    (16, 4, 1, 2, 3, 134294022),
    (16, 4, 1, 2, 3, 134294022 | 524288),
    (16, 4, 1, 2, 3, 134294023),
    (32, 8, 1, 2, 3, 404793862),
    (32, 8, 1, 2, 3, 404793863),
]
_OLD_G1_CONFIGS += [c[:5] + (c[5] | ROW_LOOP,) for c in _OLD_G1_CONFIGS if c[0] == 8 and c[5] & 2 and not c[5] & 524288]
_OLD_G1_CONFIGS += [c[:5]+(c[5]|MOE_HOT,) for c in list(_OLD_G1_CONFIGS)
               if c[0] in (16,32) and not c[5] & (1|524288)]
_OLD_G2_CONFIGS += [c[:5]+(c[5]|MOE_HOT,) for c in list(_OLD_G2_CONFIGS)
               if c[0] in (16,32) and not c[5] & (1|524288)]
def _moe_tiles_old(m: int, small_smem: bool = False):
    if m <= 1:
        return (8, 1, 4, 2, 3, 134219520), (8, 1, 4, 2, 4, 134286848)
    if m <= 8:
        return (8, 2, 2, 2, 4, 134287110), (8, 2, 2, 2, 4, 134286854)
    if m <= 16:
        return (8, 2, 2, 2, 4, 134286086), (8, 2, 2, 2, 4, 134285830)
    if m <= 40:
        return (8, 4, 1, 2, 4, 134286086), (8, 2, 2, 2, 4, 134285830)
    if m <= 64:
        return (8, 4, 1, 2, 4, 142674688), (8, 2, 2, 2, 4, 142674432)
    if m <= 192:
        return (16, 4, 1, 2, 3, 134292230), (16, 4, 1, 2, 3, 134294022)
    g1_st = 3 if small_smem else 4
    return (32, 8, 1, 2, g1_st, 404857606), (32, 8, 1, 2, 3, 404793862)
G1_CONFIGS = list(dict.fromkeys(TILE_CONFIGS + (_OLD_G1_CONFIGS if MOE2_KEEP_OLD else [])))
G2_CONFIGS = list(dict.fromkeys(TILE_CONFIGS + (_OLD_G2_CONFIGS if MOE2_KEEP_OLD else [])))
_C1 = _tiles(1)[0]
if MOE54_T1 and _bd(_C1) and _C1[5] & BDX:
    G1_CONFIGS.append(_C1[:5] + (_C1[5] | PNORM,))
def _moe_tiles(m: int, small_smem: bool = False):
    if MOE2_TIERS_OLD:
        return _moe_tiles_old(m, small_smem)
    c1, c2 = _tiles(m)
    if small_smem and c1[0] == 32 and c1[4] != 3:
        c1 = c1[:4] + (3,) + c1[5:]
    return c1, c2
def _hot_t(m):
    if m < HOT_MIN_M or m <= 64:
        return 0
    return HOT_T32 if _tiles0(m)[0][0] == 32 else HOT_T16
RR_MODE, RR_MODE_T1, RR_REL, RR_NORM, RR_DIAG = 0, None, 0, 0, 0
MOE2_TRIG0_MAXM = 128
MOE2_TRIG0_BUILD = 128
POSTNORM_EARLY_MAXT = 128
def _g2_fwd_cfg(m):
    c1, c2 = _moe_tiles(m)
    bt, p = c1[0], m * TOP_K
    maxb = min(p, (p + min(LOCAL_EXPERTS, p) * (bt - 1)) // bt)
    if c1[5] & DIRECT_ROUTE:
        maxb = min(maxb, LOCAL_EXPERTS)
    if _hot_t(m) and maxb <= 1024:
        c1, c2 = (c[:5] + (c[5] | MOE_HOT,) for c in (c1, c2))
    if c1[5] & G2F and c2[5] & 2 and not MOE2_TIERS_OLD and _k2(m):
        return c2[:5] + (c2[5] | KHALF,)
    if NPART_MODE == 3 and m <= NPART_MAXM and not c2[5] & SIGNAL and (
            c2[:5] + (c2[5] | NPART,) in _NPART_CFGS):
        return c2[:5] + (c2[5] | NPART,)
    return c2
_G2_TRIG0 = frozenset(
    [c[:5] + (c[5] | 256,) for m in range(1, 33) for b in (_tiles(m)[1],) for u in (b, _undirect(b))
     for c in (u, u[:5] + (u[5] | NPART,)) if c == u or c in _NPART_CFGS] +
    [c[:5] + (c[5] | 256,) for m in range(33, MOE2_TRIG0_BUILD + 1) for c in (_g2_fwd_cfg(m),)])
G2_CONFIGS += sorted(c for c in _G2_TRIG0 if c not in G2_CONFIGS)
def _lpt(m):
    return m >= MOE_BT16_MIN or (LPT_25_40 and MOE_A24_MAX < m <= MOE_RL_MAX)
def _proj_cfg(layer: str, m: int, n: int):
    bm = 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else 32))
    if layer == "router":
        if m <= 32:
            return (32, 2, 1, 2, 16, 3) if bm == 32 else (bm, 1, 1, 4, 8, 3)
        elif m <= 64:
            return (32, 2, 1, 2, 8, 3)
        elif m <= 128:
            return (32, 2, 1, 2, 4, 3)
        else:
            return (32, 2, 1, 2, 2, 3)
    if layer == "o":
        if bm == 1:
            return (1, 1, 1, 4, 1, 3)
        if bm == 8:
            return (8, 1, 2, 4, 1, 3)
        if bm == 32:
            return (32, 2, 2, 2, 1, 3)
        return (32, 2, 1, 2, 1, 3)
    if layer == "unpooler" and n == 1024:
        if bm == 1:
            return (1, 1, 1, 4, 3, 3)
        return (8, 1, 2, 4, 1, 3)
    if layer == "unpooler":
        if bm == 32:
            return (32, 2, 2, 2, 1, 3)
        return (bm, 2, 1, 2, 1, 3)
    if layer == "qkv_gate":
        if bm == 1:
            return (1, 1, 2, 4, 3, 3)
        if bm == 8:
            return (8, 1, 1, 4, 1, 3)
        if bm == 16:
            return (16, 1, 1, 4, 2, 3)
        if bm == 32:
            return (32, 2, 2, 2, 3, 3)
        return (32, 2, 2, 2, 2, 3)
    if layer == "pooler":
        if bm == 32:
            return (32, 2, 2, 2, 2, 3)
        if bm == 16:
            return (16, 2, 1, 2, 2, 3)
        return (bm, 1, 1, 4, 1, 3)
    return (32, 2, 2, 2, 1, 3)
FUSED_B1 = True
B1_FULL_WAVES = 1
LEAN_COMBINE = True
ATT_COMBINE3_TRIG = 1
STAGE3_ALL = False
ATT_PLAN_V10 = True
ATT_V10_FUSED_B1 = False
ATT_DEV_UNIFORM = 268435456
_V10_WS_TILES = 16
_V10_WS_NC4, _V10_WS_NC4_TILES = True, 32
_V10_SWAB, _V10_SWAB_TILES, _V10_SWAB_TILES_FULL = True, 8, 24
_V10_SWAB_B1_FULL = False
_V10_TILE_GROUPS = True
_V10_TG_VERIFY, _V10_TG_VERIFY_TILES = True, 16
_V10_ST_DEC2 = (8, 24)
_V10_STREAM, _V10_SK_D = True, 5
_V10_ONEWAVE_COMBINE = True
_V10_HEAD_SPLIT = True
_V10_CLUSTER_DEC, _V10_CLD_WORK = True, (2, 4)
_V10_ST2_VERIFY, _V10_ST2_TILES = True, 4
_V10_CYCLIC = False
_V10_NC4MERGE = True
_V10_HEAD_SPLIT_DEC = True
_V10_HS_CLUSTER = True
_O76_TILES = ((188, 3907),)
_O76_FR = 8
_O76_CY = True
_O76_ARCH = (9, 0)
ATT_FR_B = (8, 64)
ATT_FR_COPIES = 4
ATT_FR_CY = True
ATT_FR_LEAD = 8
_O75_TILES = ((876, 3907),)
_O75_FR = 8
_O75_CY = True
_V8ST = (600, 875)
_V8ST_SPLITS = 128
_V8ST_FR = 8
SCH21_T = (9, 32)
SCH21_TRIG = 2
SCH21_LEAD = 2
SCH21_L1 = True
SCH21_T_F = (9, 32)
SCH21_LEAD_F = 3
ATT_VT = True
ATT_VT_TRIG = 0
_O75_ARCH = (9, 0)
X8_BOUNDARY = 3
X1_BND_PREFETCH = True
X1_FFN_WIDE = True
X1_FFN_WIDE_MAX_T = 32
BND_CLUSTER = 8
FFN_CLUSTER = 8
BND21_FINISH = True
BND21_FAULT = 0
FFN_ROW_T = (9, 32)
FFN_ROW_FORM = "blk"
GW_O_WPRE_FR = True
GW_O_WPRE_T = (9, 16)
ATT_BND_1_8 = "bc"
ATT_BND_9_16 = "blk"
ATT_BND_17_32 = "blk"
ATT_CY_PRE = 1
ATT_CY_MASK = 3
ATT_CY_LS = 3
ATT_SPEC = False
ATT_PRE_WAIT = True
BND_WIDE_MAX_T = 0
BND_VERIFY_ATT = 110
BND_VERIFY_FFN_CL = 0
X1_BND_WIDE = True
X9_FUSE_COMBINE = False
ROUTER_FIRST = True
ROUTER_FIRST_FLAGS = 33
ROUTER_PREALL = False
ROUTER_FP32_T = 8
RUL14_PLANES = 3
RUL14_FORM = "planes"
RUL14_DEV = 0
ROUTER_SPLIT_ACC = False
MERGE_RP = True
GWR_RP_T = (104, 119)
GWR_SW = 5
GWR3_RP_T = (104, 128)
GWR3_CFG = 1
BND_ATT_TRIG_T = (0, 0)
MERGE_RP_MIN_T = 104
LT_PLAN = {
    "rp320": (1, 0, 66, 403, 35, -1, 1, 0, 0, 1, -1, 1),
    "qkv_gate256": (1, -1, 66, 124, 35, 2, 1, 0, 0, 0, 0, 1),
    "unpooler256": (2, -1, 66, 20, 35, 2, 1, 0, 0, 4, 0, 1),
    "rp128": (1, 0, 66, 124, 35, 5, 1, 0, 0, 0, 0, 2),
    "rp256": (1, 0, 66, 183, 35, 2, 1, 0, 0, 2, 0, 16),
    "h0": (0, 0, -1, 0, 0, -1, 0, 0, 0, 0, -1, 1),
}
LT_RANGES = {
    "rp": [(120, 128, ("rp128",), (128,)), (240, 256, ("rp256",), (256,)), (304, 320, ("lin", "rp320"), (304, 312, 320))],
    "qkv_gate": [(193, 200, ("lin", "h0"), (193, 196, 200)), (240, 256, ("qkv_gate256",), (256,))],
    "unpooler": [(240, 256, ("unpooler256",), (256,))],
}
LT_AUTOTUNE_REPS = 15
LT_BAR = 0.97
RP_EPI = 3
MOE_TIER_T = {"main": (104, 384)}
MOE_MAIN_MAX_T = 384
MOE_MAIN_PDL_T = ((1, 8), (17, 384))
MOE_TINY_T = (2, 4)
MOE_TINY2_T = (0, 0)
MOE_MID_T = (5, 20)
MOE_MID_EARLY = True
MOE54_BOUND = False
MOE_MAIN_SLIDING_T = (0, 0)
MOE_MAIN_FULL_T = (0, 0)
RTE20 = True
RP_ALIGN = False
QKV_GV = True
QKV_GV_MAX_T = 16
QKV_GV_CFG = {1: (1, 4), 8: (2, 6), 16: (2, 6), 32: (2, 6)}
QKV_GVX = True
QKV_GVX_CFG = {1: 4, 8: 4, 16: 4}
QKV_GVX_SKIP_FULL_B = (2, 3)
SL_O = False
SL_UNPOOL = True
SL_CFG = {"o": (2, 4, True), "unpooler": (1, 8, True)}
GV_PF_POOLER = 0
GV_PF_UNPOOLER = 0
GV_WPRE = True
PRJ34_QKV_CL_T = (66, 128)
PRJ34_QKV_CL_SKEW = 0
PRJ34_O_EP_T = (65, 128)
def _prj34_check():
    for name, lo, hi in (("PRJ34_QKV_CL_T", 65, 128), ("PRJ34_O_EP_T", 65, 128)):
        r = globals()[name]
        assert r == (0, 0) or lo <= r[0] <= r[1] <= hi, f"{name} = {r}: (0, 0) or {lo} <= lo <= hi <= {hi}"
    assert PRJ34_QKV_CL_SKEW in (0, 2)
TS_LAYERS = ("pooler", "unpooler", "qkv_gate")
TS_CFG = {
    "pooler": [(9, 16, (4, 2, 2, 2, 4)), (17, 32, (0, 4, 1, 4, 2))],
    "unpooler": [(9, 16, (5, 4, 2, 2, 2)), (17, 32, (1, 4, 2, 2, 2))],
    "qkv_gate": [(9, 16, (3, 3, 1, 4, 2)), (17, 32, (2, 3, 1, 8, 1))],
}
TS_LOW = ("qkv_gate",)
TS2_QKV_T = ((1, 8, 203), (9, 16, 204), (17, 32, 40),)
TS2_QKV_SD_OFF = (0, 0)
TS2_POOL_T = (17, 32)
TS2_POOL_LO = (1, 4, 213)
TS2_UNP = (9, 16, 202)
TS2_QKV_XM = {0: 8, 43: 16, 40: 32, 66: 8, 203: 8, 204: 16}
TS_WPRE = True
TS_RAMP_MAXT = 16
GW_ON = True
GW_CFG = {
    "qkv_gate": [(17, 32, (2, 6, 3, 2, 0)), (33, 64, (1, 8, 3, 2, 0)), (65, 128, (2, 4, 3, 2, 0))],
    "o": [(9, 32, (2, 6, 1, 0, 0)), (33, 64, (2, 6, 1, 0, 0)), (65, 128, (2, 4, 1, 0, 0))],
    "unpooler": [(33, 64, (2, 6, 1, 0, 0)), (65, 128, (2, 4, 1, 0, 0))],
}
GW_UNPOOL = True
GW_UNPOOL_WPRE = True
W12RS_UNPOOL_T = (65, 128)
W12S_VAR = 2048
W12S_O_T = (17, 32)
W12RS_PDL = True
_W12RS_ARCH = (9, 0)
W12Q_QKV = ((17, 32, 7, 6), (65, 128, 7, 5))
_W12Q_INST = {(7, 5, 128), (7, 6, 32)}
FFN_GW_PDL = False
FFN_GW_SPREAD = True
BND_STAGE = 3
BND_BLK_PDL = True
BND_BLK_FIT = False
BND_BLK_PDL_MAXT = 128
GW_CARVEOUT_T32 = True
TS_CARVEOUT_T = (0, 0)
GW_WPRE = False
GW_VERIFY = ("qkv_gate", "o")
GW_VERIFY_PDL = ("qkv_gate",)
ATT_SPREAD = True
GW_VERIFY_PREWAIT = True
GW_VERIFY_SPREAD = True
X8_PRENORM = True
X8_POSTNORM = True
X8_COMBINE = True
X1_PF_O = True
X1_PF_ROUTER = False
X1_PF_SLIDING_ONLY = True
X8_QKV_COMBINE = False
X8_O = True
X8_ROUTE = True
GLUE_DIAG_PARTS = "cqew"
GLUE_DIAG = False
GLUE_PROBE = False
GVX_CARVEOUT = True
GLUE_DEBUG_NOTRAP = False
X1_ROUTER_STAGES = 4
PROJ_MAX_T = int(os.environ.get("OKC_PROJ_MAX_T", "32"))
OVERLAP_POOLER_ROUTER = os.environ.get("OKC_OVERLAP_PR", "1") == "1"
CUDA_SRC = r"""#ifdef GLUE_PROBE
__device__ unsigned long long g_cta_rec[4][2048][4];
__device__ __forceinline__ void cta_rec(int k, int f) {
  const unsigned c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (c >= 2048) return;
  unsigned long long v;
  if (f == 0) {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    v = s;
  } else {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  }
  g_cta_rec[k][c][f] = v;
}
__device__ __forceinline__ void cta_rec_max(int k, int f) {
  const unsigned c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  if (c >= 2048) return;
  unsigned long long v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
  atomicMax(&g_cta_rec[k][c][f], v);
}
#define CTA_REC(k, f) cta_rec(k, f)
#define CTA_REC_MAX(k, f) cta_rec_max(k, f)
#else
#define CTA_REC(k, f)
#define CTA_REC_MAX(k, f)
#endif
// ==== ATTN ====
#ifndef ATT_HINT1G
#define ATT_HINT1G 0
#endif
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <torch/types.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
namespace attn_ns {
constexpr int HD = 64;
constexpr int T = 64;
constexpr int ROWB = 128;
constexpr int TILE_BYTES = T * ROWB;
constexpr int SMEM_ALIGN = 1024;
constexpr float RMS_EPS = 1e-5f;
__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
constexpr float LOG2E = 1.4426950408889634f;
constexpr float P_OFFSET = 8.f;
#ifndef OKC_LZ
#define OKC_LZ (OKC_PRO_O66 ? 0 : 3)
#endif
#ifndef OKC_LZ_OFF
#define OKC_LZ_OFF 0
#endif
constexpr float LZ_OFFSET = OKC_LZ_OFF, LZ_BOUND = 8.75f - OKC_LZ_OFF;
constexpr float LZ2_BOUND = 8.5f - OKC_LZ_OFF;
#ifndef OKC_WS4_F
#define OKC_WS4_F 1
#endif
#ifndef OKC_WS4_OFF
#define OKC_WS4_OFF 6
#endif
constexpr float WS4_OFF = OKC_WS4_OFF, WS4_BOUND = 8.5f - OKC_WS4_OFF;
#ifndef OKC_WS_HOLDK
#define OKC_WS_HOLDK 1
#endif
#ifndef OKC_WS_EXACT
#define OKC_WS_EXACT 0
#endif
constexpr float WS_P_OFFSET = OKC_WS_EXACT ? 8.f : 6.f, WS_RESC = OKC_WS_EXACT ? 0.f : 2.75f;
#ifndef OKC_CY_TBL
#define OKC_CY_TBL 0
#endif
#ifndef OKC_CY_PRE
#define OKC_CY_PRE 1
#endif
#ifndef OKC_CY_MASK
#define OKC_CY_MASK 3
#endif
#ifndef OKC_CY_LS
#define OKC_CY_LS 3
#endif
constexpr int DBG_STRIDE = 40;
#ifdef OKC_F16PART
#error "OKC_F16PART is replaced by OKC_F16R"
#endif
#ifndef OKC_F16R
#define OKC_F16R 2
#endif
#ifndef OKC_PV_FP32
#define OKC_PV_FP32 0
#endif
constexpr bool PVF = OKC_PV_FP32;
#ifndef OKC_HEAD_ORD
#define OKC_HEAD_ORD 3
#endif
#ifndef OKC_IDX_EARLY
#define OKC_IDX_EARLY 1
#endif
#ifndef OKC_HD2
#define OKC_HD2 1
#endif
#ifndef OKC_DEV_BITS
#define OKC_DEV_BITS 1
#endif
#ifndef OKC_SG_PARAM
#define OKC_SG_PARAM 0
#endif
#ifndef OKC_CM_PRE
#define OKC_CM_PRE 1
#endif
#ifndef OKC_WS_ZF
#define OKC_WS_ZF 1
#endif
#ifndef OKC_SEQ_LATE
#define OKC_SEQ_LATE 0
#endif
#ifndef OKC_NP_RCP
#define OKC_NP_RCP 1
#endif
#ifndef OKC_WS_RCP
#define OKC_WS_RCP 0
#endif
#ifndef OKC_WS_IDX2
#define OKC_WS_IDX2 0
#endif
#ifndef OKC_NC4MERGE
#define OKC_NC4MERGE 1
#endif
template <bool H>
using part_tt = std::conditional_t<H, __half, float>;
__device__ __forceinline__ void st_part4(__half* dst, float4 v, float il) {
  const __half2 a = __floats2half2_rn(v.x * il, v.y * il), b = __floats2half2_rn(v.z * il, v.w * il);
  *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}
__device__ __forceinline__ void st_part4(float* dst, float4 v, float) {
#if OKC_ABL_NOPART
  if (v.x == 0x1p-120f) *reinterpret_cast<float4*>(dst) = v;
#else
  *reinterpret_cast<float4*>(dst) = v;
#endif
}
__device__ __forceinline__ float4 ld_part4(const __half* src) {
  const uint2 r = __ldcg(reinterpret_cast<const uint2*>(src));
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 ld_part4(const float* src) { return __ldcg(reinterpret_cast<const float4*>(src)); }
template <bool H>
__device__ __forceinline__ float part_il(float l) { return H && l > 0.f ? 1.f / l : 0.f; }
#if defined(OKC_TL) || defined(OKC_PHASES)
#define DBG_OF(p) ((p).dbg)
#else
#define DBG_OF(p) (static_cast<unsigned long long*>(nullptr))
#endif
struct Params {
  unsigned long long* dbg;
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const __nv_bfloat16* qkv;
  int B, Hq, Hkv, page_size, max_pages, window, nsplit, rope;
  float sm_scale;
  int variant;
  unsigned rnp;
  int qkv_stride;
  const int64_t* positions;
  const int64_t* cache_loc;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  void* part_o;
  float* part_ml;
  int* cnt;
  __nv_bfloat16* out;
  float* fr_o;
  float* fr_l;
  unsigned* fr_cnt;
  unsigned* fr_mask;
  int fr_nc;
  int fr_last;
  int kv_rows;
  int lead;
};
static_assert(offsetof(Params, B) == 0x30 && offsetof(Params, qkv_stride) == 0x5c && offsetof(Params, k_scale) == 0x70,
              "ATT-21: the start chain's line (from c[0x0][0x210]) and the scalars' line");
template <bool H>
__device__ __forceinline__ part_tt<H>* pto(const Params& p) { return static_cast<part_tt<H>*>(p.part_o); }
struct CParams {
  const void* part_o;
  const float* part_ml;
  const __nv_bfloat16* qkv;
  const float* v_scale;
  __nv_bfloat16* out;
  int rows, L, Hq, Hkv, np;
  unsigned long long* dbg;
  const __nv_bfloat16* gate;
  int trig;
};
struct DbgRow {
  const Params& p;
  __device__ __forceinline__ explicit operator bool() const { return DBG_OF(p) != nullptr; }
  __device__ __forceinline__ unsigned long long& operator[](int k) const {
    unsigned x, y, z;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(x));
    asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(y));
    asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(z));
    return p.dbg[DBG_STRIDE * ((static_cast<size_t>(z) * gridDim.y + y) * gridDim.x + x) + k];
  }
};
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef OKC_TL
__device__ __forceinline__ unsigned long long gtimer_after(unsigned x) {
  unsigned long long t;
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %1, 0x7fc00001;\n @q mov.u64 %0, %%globaltimer;\n"
               " @!q mov.u64 %0, 1;\n}" : "=l"(t) : "r"(x));
  return t;
}
#endif
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
constexpr float FR_LIM = 80.f;
constexpr int FR_MAXSPLIT = 256;
__device__ __forceinline__ void red_add(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_add4(float* a, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
#else
  red_add(a, v.x);
  red_add(a + 1, v.y);
  red_add(a + 2, v.z);
  red_add(a + 3, v.w);
#endif
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ unsigned ld_relaxed_u(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_at_least(const int* p, int target) {
  if (ld_acquire(p) >= target) return;
  for (uint32_t n = 0; ld_relaxed(p) < target; ++n) {
    if (n > (1u << 24)) __trap();
    __nanosleep(64);
  }
  ld_acquire(p);
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async16s(uint32_t s, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4sz(uint32_t s, const void* gmem, uint32_t src_size) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(s), "l"(gmem), "r"(src_size));
}
__device__ __forceinline__ const uint8_t* row_ptr(const uint8_t* base, int idx, int rowstride) {
  const uint8_t* r;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(r) : "r"(idx), "r"(rowstride), "l"(base));
  return r;
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem)
               : "memory");
}
__device__ __forceinline__ void cp_async16_if(void* smem, const void* gmem, bool c) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16;\n}\n"
               ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem))), "l"(gmem), "r"(static_cast<int>(c)));
}
__device__ __forceinline__ int ld4_now(const int* g) {
  int r;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(g));
  return r;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#ifdef OKC_NOCVT
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#if OKC_NOCVT == 1
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[1]), "r"(a[0]), "r"(a[3]), "r"(a[2]), "r"(b1), "r"(b0));
#endif
#else
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x3), "f"(x2));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ uint32_t f16x2_e4m3x2(uint32_t x) {
  uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(static_cast<uint16_t>(x)));
  return d;
}
__device__ __forceinline__ uint32_t f16x2_f32(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t movm_t(uint32_t x) {
  uint32_t d;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void ldsm_x4_trans(const void* smem, uint32_t (&r)[4]) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(const void* smem, uint32_t (&r)[4]) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void stsm_x4(void* smem, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
               ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void ldsm_x4_trans_s(uint32_t a, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void stsm_x4_s(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
               ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void transpose4(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t (&o)[4]) {
  const uint32_t t0 = prmt(a, b, 0x5140), t1 = prmt(c, d, 0x5140);
  const uint32_t t2 = prmt(a, b, 0x7362), t3 = prmt(c, d, 0x7362);
  o[0] = prmt(t0, t1, 0x5410);
  o[1] = prmt(t0, t1, 0x7632);
  o[2] = prmt(t2, t3, 0x5410);
  o[3] = prmt(t2, t3, 0x7632);
}
template <bool SW128>
__device__ __forceinline__ int toff(int r, int ch) {
  return r * ROWB + ((ch ^ (SW128 ? (r & 7) : ((r & 6) ^ ((r & 1) << 2)))) << 4);
}
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OKC_WGMMA 1
#else
#define OKC_WGMMA 0
#endif
__device__ __forceinline__ void fence_proxy_async() {
#if OKC_WGMMA
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}
__device__ __forceinline__ void bulk_s2g(void* gmem, uint32_t s, uint32_t bytes) {
#if OKC_WGMMA
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(gmem), "r"(s), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void bulk_commit_wait_read() {
#if OKC_WGMMA
  asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_fence() {
#if OKC_WGMMA
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_commit() {
#if OKC_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait0() {
#if OKC_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}
__device__ __forceinline__ void wg_wait1() {
#if OKC_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_init(uint32_t a, int count) {
#if OKC_WGMMA
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n}" ::"r"(a), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ bool elect_one() {
  uint32_t r = 0;
#if OKC_WGMMA
  asm volatile("{\n.reg .b32 x;\n.reg .pred p;\nelect.sync x|p, 0xffffffff;\nselp.u32 %0, 1, 0, p;\n}" : "=r"(r));
#endif
  return r != 0;
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
#if OKC_WGMMA
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}" ::"r"(a) : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive_tx(uint32_t a, uint32_t bytes) {
#if OKC_WGMMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
#if OKC_WGMMA
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void cluster_wait() {
#if OKC_WGMMA
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
#if OKC_WGMMA
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t cluster_map(uint32_t a, uint32_t rank) {
  uint32_t r = a;
#if OKC_WGMMA
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
#endif
  return r;
}
__device__ __forceinline__ void st_async_f2(uint32_t a, float x, float y, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(a), "f"(x),
               "f"(y), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void st_async_f4(uint32_t a, float4 v, uint32_t bar) {
#if OKC_WGMMA
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(a),
               "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void cp_async_arrive(uint32_t a) {
#if OKC_WGMMA
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
#endif
}
template <int N>
__device__ __forceinline__ void setmaxnreg_dec() {
#if OKC_WGMMA
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N));
#endif
}
template <int N>
__device__ __forceinline__ void setmaxnreg_inc() {
#if OKC_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N));
#endif
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo, uint32_t layout) {
  return static_cast<uint64_t>((saddr >> 4) & 0x3fff) | (static_cast<uint64_t>((lbo >> 4) & 0x3fff) << 16) |
         (static_cast<uint64_t>((sbo >> 4) & 0x3fff) << 32) | (static_cast<uint64_t>(layout) << 62);
}
__device__ __forceinline__ void wgmma_e4m3_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n72(float (&d)[36], const uint32_t (&a)[4], uint64_t b) {
#if OKC_WGMMA
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, 1, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n72z(float (&d)[36], const uint32_t (&a)[4], uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,"
      "%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
      "{%36,%37,%38,%39}, %40, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_f16_n64_ss(uint32_t (&d)[16], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_f16_n128_ss(uint32_t (&d)[32], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
        "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
        "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
        "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ __half2 lz_h(uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ uint32_t lz_u(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
#ifndef OKC_F16_GUARD
#define OKC_F16_GUARD 1
#endif
constexpr float F16_MCAP = 8000.f;
__device__ __forceinline__ float f16_mo(float mo, bool& bigl) {
  if (!OKC_F16_GUARD) return mo;
  bigl = bigl || mo > F16_MCAP;
  return fminf(mo, F16_MCAP);
}
__device__ __forceinline__ uint32_t f16_cap(uint32_t c) { return lz_u(__hmin2(lz_h(c), __float2half2_rn(1150.f))); }
__device__ __forceinline__ void wgmma_e4m3_n64_ss(float (&d)[32], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%32, %33, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n128_ss(float (&d)[64], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, %65, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n32_ss(float (&d)[16], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
      "%16, %17, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
__device__ __forceinline__ void wgmma_e4m3_n8_ss(float (&d)[4], uint64_t a, uint64_t b, int scale_d) {
#if OKC_WGMMA
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(a), "l"(b), "r"(scale_d));
#endif
}
template <int N>
__device__ __forceinline__ void reg_fence(float (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(x[i])::"memory");
}
template <int N>
__device__ __forceinline__ void reg_fence(uint32_t (&x)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(x[i])::"memory");
}
__device__ __forceinline__ void pv_fold(float (&wo)[36], float (&wt)[36]) {
  reg_fence(wt);
#pragma unroll
  for (int i = 0; i < 36; ++i) wo[i] += wt[i];
  reg_fence(wo);
}
__device__ __forceinline__ float bf16lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
#ifndef OKC_PRO_ILP
#define OKC_PRO_ILP 1
#endif
#ifndef OKC_VT_HALF
#define OKC_VT_HALF 1
#endif
#ifndef OKC_PRO_O66
#define OKC_PRO_O66 0
#endif
#ifndef OKC_PRO_O67
#define OKC_PRO_O67 0
#endif
#ifndef OKC_CY_STAGES
#define OKC_CY_STAGES 3
#endif
#ifndef OKC_VT_HOIST
#define OKC_VT_HOIST 1
#endif
#ifndef OKC_ROPE_CW
#define OKC_ROPE_CW 1
#endif
__device__ __forceinline__ void rope_sincos(float x, float* s, float* c) {
#if OKC_ROPE_CW
  const float k = rintf(x * 0.159154943091895336f);
  float r = fmaf(-k, 6.28318548202514648f, x);
  r = fmaf(-k, -1.7484555314695172e-7f, r);
  __sincosf(r, s, c);
#else
  sincosf(x, s, c);
#endif
}
#ifndef OKC_PRO_O68
#define OKC_PRO_O68 0
#endif
#ifndef OKC_PRO_O69
#define OKC_PRO_O69 1
#endif
constexpr int VAR_SCALED = 1 << 30;
static_assert(!OKC_PRO_O68, "O68 reads variant bit 30, which the layer uses for SCH-10's padding");
template <bool VOL = false>
__device__ __forceinline__ void bf16_round2(float (&x)[16], int i) {
  uint32_t w;
  if (VOL)
    asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(x[i + 1]), "f"(x[i]));
  else
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w) : "f"(x[i + 1]), "f"(x[i]));
  x[i] = bf16lo(w);
  x[i + 1] = bf16hi(w);
}
template <bool SEL = false, bool RL = true, bool SC = true>
__device__ __forceinline__ uint4 prologue_unit(const uint4 (&xr)[2], bool norm, bool rope, float s, const float2* cs8,
                                             bool ropel = true) {
  float x[16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    x[8 * i + 0] = bf16lo(xr[i].x); x[8 * i + 1] = bf16hi(xr[i].x);
    x[8 * i + 2] = bf16lo(xr[i].y); x[8 * i + 3] = bf16hi(xr[i].y);
    x[8 * i + 4] = bf16lo(xr[i].z); x[8 * i + 5] = bf16hi(xr[i].z);
    x[8 * i + 6] = bf16lo(xr[i].w); x[8 * i + 7] = bf16hi(xr[i].w);
  }
#if OKC_ABL_NOPROL
  uint4 w0;
  w0.x = e4m3x4(x[0], x[1], x[2], x[3]);
  w0.y = e4m3x4(x[4], x[5], x[6], x[7]);
  w0.z = e4m3x4(x[8], x[9], x[10], x[11]);
  w0.w = e4m3x4(x[12], x[13], x[14], x[15]);
  return w0;
#endif
  float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 16; ++i) ss[i & 3] = fmaf(x[i], x[i], ss[i & 3]);
  float sq = (ss[0] + ss[1]) + (ss[2] + ss[3]);
  sq += __shfl_xor_sync(0xffffffffu, sq, 1);
  sq += __shfl_xor_sync(0xffffffffu, sq, 2);
#if OKC_PRO_O66
  if (SEL || norm) {
    float rn;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(sq * (1.f / 64.f) + RMS_EPS));
    if (SEL) rn = norm ? rn : 1.f;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      x[i] *= rn;
      x[i + 1] *= rn;
      bf16_round2(x, i);
    }
  }
  if (RL && (SEL ? !OKC_PRO_O67 || ropel : rope)) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 a = cs8[i];
      const float e = x[2 * i], o = x[2 * i + 1];
      const float re = e * a.x - o * a.y, ro = e * a.y + o * a.x;
      x[2 * i] = !SEL || rope ? re : e;
      x[2 * i + 1] = !SEL || rope ? ro : o;
      bf16_round2(x, 2 * i);
    }
  }
  if (SC && (!OKC_PRO_O67 || s != 1.f)) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      x[i] *= s;
      x[i + 1] *= s;
      bf16_round2<OKC_PRO_O67>(x, i);
    }
  }
  uint4 w;
  w.x = e4m3x4(x[0], x[1], x[2], x[3]);
  w.y = e4m3x4(x[4], x[5], x[6], x[7]);
  w.z = e4m3x4(x[8], x[9], x[10], x[11]);
  w.w = e4m3x4(x[12], x[13], x[14], x[15]);
  return w;
#else
  if (SEL) {
    if (RL) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 a = cs8[i];
        const float e = x[2 * i], o = x[2 * i + 1];
        const float re = e * a.x - o * a.y, ro = e * a.y + o * a.x;
        x[2 * i] = rope ? re : e;
        x[2 * i + 1] = rope ? ro : o;
      }
    }
    float rn;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(sq * (1.f / 64.f) + RMS_EPS));
    s = norm ? s * rn : s;
  } else {
    if (RL && rope) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float2 a = cs8[i];
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * a.x - o * a.y;
        x[2 * i + 1] = e * a.y + o * a.x;
      }
    }
    if (norm) {
      float rn;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(sq * (1.f / 64.f) + RMS_EPS));
      s *= rn;
    }
  }
  uint4 w;
  w.x = e4m3x4(x[0] * s, x[1] * s, x[2] * s, x[3] * s);
  w.y = e4m3x4(x[4] * s, x[5] * s, x[6] * s, x[7] * s);
  w.z = e4m3x4(x[8] * s, x[9] * s, x[10] * s, x[11] * s);
  w.w = e4m3x4(x[12] * s, x[13] * s, x[14] * s, x[15] * s);
  return w;
#endif
}
template <bool SEL = false, bool RL = true>
__device__ __forceinline__ uint4 prologue_unit_l(bool rl, bool sc, const uint4 (&xr)[2], bool norm, bool rope, float s,
                                               const float2* cs8) {
  if (!OKC_PRO_O68) return prologue_unit<SEL, RL>(xr, norm, rope, s, cs8);
  if (RL && rl) return sc ? prologue_unit<SEL, true, true>(xr, norm, rope, s, cs8)
                    : prologue_unit<SEL, true, false>(xr, norm, rope, s, cs8);
  return sc ? prologue_unit<SEL, false, true>(xr, norm, rope, s, cs8)
            : prologue_unit<SEL, false, false>(xr, norm, rope, s, cs8);
}
__device__ __forceinline__ void load_row64(const __nv_bfloat16* src, float (&x)[64]) {
  const uint4* s = reinterpret_cast<const uint4*>(src);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint4 w = __ldg(s + i);
    x[8 * i + 0] = bf16lo(w.x); x[8 * i + 1] = bf16hi(w.x);
    x[8 * i + 2] = bf16lo(w.y); x[8 * i + 3] = bf16hi(w.y);
    x[8 * i + 4] = bf16lo(w.z); x[8 * i + 5] = bf16hi(w.z);
    x[8 * i + 6] = bf16lo(w.w); x[8 * i + 7] = bf16hi(w.w);
  }
}
template <int L, int STAGES, int TG = 1, int ST = 1, bool KH1 = false>
struct MainCfg {
  static constexpr int R = 8 * L;
  static constexpr int NW = (L == 1 ? (KH1 ? 2 : 4) : 8) * TG;
  static constexpr int NTH = 32 * NW;
  static constexpr int WN = L == 1 ? 4 : 8;
  static constexpr int RPT = T * TG * ST * 8 / NTH;
  static constexpr int STAGE_BYTES = 2 * TILE_BYTES * TG * ST;
  static constexpr int VT_STEP = 9 * 256;
  static constexpr int VT_BUF = 2 * 2 * ST * VT_STEP;
  static constexpr int VT_OFF = STAGES * STAGE_BYTES;
  static constexpr int XS_TOK = 16 * HD * 2 + 4 * HD * 2;
  static constexpr int XS_OFF = VT_OFF;
  static constexpr int VT_SPAN = L == 1 ? 0 : (2 * TG * VT_BUF > L * XS_TOK ? 2 * TG * VT_BUF : L * XS_TOK);
  static constexpr int Q_OFF = VT_OFF + VT_SPAN;
  static constexpr int NEWK_OFF = Q_OFF + 2 * R * HD;
  static constexpr int NEWV_OFF = NEWK_OFF + L * ROWB;
  static constexpr int CS_OFF = NEWV_OFF + L * ROWB;
  static constexpr int XBAR_OFF = CS_OFF + L * 32 * 8;
  static constexpr int SMEM = XBAR_OFF + (L == 1 ? 0 : 16);
};
__device__ __forceinline__ int vt_off(int hl, int ks, int l, int q) {
  return ((hl * 2 + ks) * 32 + l) * 64 + ((q ^ ((l >> 1) & 3)) << 4);
}
template <int L, int NTH, bool PH>
__device__ __forceinline__ void merge_rows(const Params& p, int b, int kvp, int split, float* red) {
  constexpr int ROWS = 16 * L;
  const int tid = threadIdx.x, ns = p.nsplit;
  const int nmine = split < ROWS ? (ROWS - 1 - split) / ns + 1 : 0;
  if (nmine == 0) return;
  const int rp = min(nmine, NTH / 16), tpr = (NTH / rp) & ~15, G = tpr >> 4;
  const int rloc = tid / tpr, grp = (tid % tpr) >> 4, dp = tid & 15;
  const int Hq = p.Hq, W = p.qkv_stride > 0 ? p.qkv_stride : (2 * Hq + 2 * p.Hkv) * HD;
  const size_t stride = static_cast<size_t>(L) * Hq;
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
  const float vs = __ldg(p.v_scale);
  for (int pass = 0; pass * rp < nmine; ++pass) {
    const int k = pass * rp + rloc;
    const bool ok = rloc < rp && k < nmine;
    const int rr = split + k * ns, j = rr >> 4, hq = kvp * 16 + (rr & 15);
    const size_t first = (static_cast<size_t>(b) * ns * L + j) * Hq + hq;
    uint2 graw = make_uint2(0, 0);
    float M = -INFINITY, Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (ok) {
      if (grp == 0)
        graw = __ldcg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b * L + j) * W +
                                                     (Hq + 2 * p.Hkv) * HD + hq * HD + dp * 4));
#pragma unroll 8
      for (int s = grp; s < ns; s += G) M = fmaxf(M, __ldcg(ml + first + s * stride).x);
      if (M != -INFINITY) {
#pragma unroll 8
        for (int s = grp; s < ns; s += G) {
          const size_t pi = first + s * stride;
          const float2 v2 = __ldcg(ml + pi);
          const float4 v = ld_part4(static_cast<const part_tt<PH>*>(p.part_o) + pi * HD + 4 * dp);
          const float w = ex2(v2.x - M);
          const float wv = PH ? w * v2.y : w;
          acc[0] = fmaf(v.x, wv, acc[0]);
          acc[1] = fmaf(v.y, wv, acc[1]);
          acc[2] = fmaf(v.z, wv, acc[2]);
          acc[3] = fmaf(v.w, wv, acc[3]);
          Ls = fmaf(v2.y, w, Ls);
        }
      }
    }
    if (rloc < rp) {
      float* rd = red + (rloc * G + grp) * 66;
      if (dp == 0) {
        rd[0] = M;
        rd[1] = Ls;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) rd[2 + dp * 4 + i] = acc[i];
    }
    __syncthreads();
    float y[4] = {0.f, 0.f, 0.f, 0.f}, ss = 0.f;
    if (rloc < rp && grp == 0) {
      const float* rd = red + rloc * G * 66;
      float mf = -INFINITY;
      for (int q = 0; q < G; ++q) mf = fmaxf(mf, rd[q * 66]);
      float lf = 0.f, af[4] = {0.f, 0.f, 0.f, 0.f};
      for (int q = 0; q < G; ++q) {
        const float mq = rd[q * 66];
        const float w = mq == -INFINITY ? 0.f : ex2(mq - mf);
        lf += rd[q * 66 + 1] * w;
#pragma unroll
        for (int i = 0; i < 4; ++i) af[i] += rd[q * 66 + 2 + dp * 4 + i] * w;
      }
      const float sc = vs / lf;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        y[i] = bf16_round(af[i] * sc);
        ss = fmaf(y[i], y[i], ss);
      }
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    if (ok && grp == 0) {
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * (1.f / (1.f + __expf(-gt[i]))));
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b * L + j) * Hq * HD + hq * HD + dp * 4) =
          *reinterpret_cast<const uint2*>(ob);
    }
    __syncthreads();
  }
}
__device__ __forceinline__ void fr_wait(const unsigned* p, unsigned base, unsigned target) {
  for (uint32_t n = 0;; ++n) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    if (v >= target || v < base) return;
    if (n > (1u << 24)) __trap();
    __nanosleep(32);
  }
}
constexpr int FR_MAXNC = 8;
template <int NTH, int L, int RH>
__device__ __forceinline__ void fr_rows(const Params& p, int gid, int b, int first, int step, int hq0, uint2 graw,
                                        unsigned long long* tl = nullptr) {
  constexpr int RG = RH * L;
  const int tid = threadIdx.x, rl = tid >> 4, dp = tid & 15, nc = p.fr_nc, Hq = p.Hq, np = p.nsplit;
  const int W = p.qkv_stride > 0 ? p.qkv_stride : (2 * Hq + 2 * p.Hkv) * HD;
  const int nrows = first < RG ? (RG - 1 - first) / step + 1 : 0;
  const size_t cs = static_cast<size_t>(gridDim.y) * gridDim.z * RG;
  const float vs = __ldg(p.v_scale);
#ifdef OKC_TL
  if (tl && tid == 0) tl[30] = gtimer();
#endif
  for (int k0 = 0; k0 < nrows; k0 += NTH / 16) {
    const int k = k0 + rl;
    const bool act = k < nrows;
    const int lr = act ? first + k * step : first, j = lr / RH, hq = hq0 + lr % RH;
    if (k0 > 0 && act)
      graw = __ldcg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b * L + j) * W + (Hq + 2 * p.Hkv) * HD +
                                                   hq * HD + dp * 4));
    float* const o = p.fr_o + (static_cast<size_t>(gid) * RG + lr) * HD + 4 * dp;
    float* const l = p.fr_l + static_cast<size_t>(gid) * RG + lr;
    uint4* const mask = reinterpret_cast<uint4*>(p.fr_mask + (static_cast<size_t>(gid) * RG + lr) * 8);
    uint4 mk[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (act) {
      mk[0] = __ldcg(mask);
      mk[1] = __ldcg(mask + 1);
    }
    float4 v[FR_MAXNC];
    float lv[FR_MAXNC];
#pragma unroll
    for (int c = 0; c < FR_MAXNC; ++c) {
      v[c] = make_float4(0.f, 0.f, 0.f, 0.f);
      lv[c] = 0.f;
      if (act && c < nc) {
        v[c] = __ldcg(reinterpret_cast<const float4*>(o + c * cs * HD));
        lv[c] = __ldcg(l + c * cs);
      }
    }
#ifdef OKC_TL
    if (tl && k0 == 0 && tid == 0) {
      unsigned long long t_;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
      tl[31] = t_;
    }
#endif
    float4 acc = v[0];
    float ls = lv[0];
#pragma unroll
    for (int c = 1; c < FR_MAXNC; ++c) {
      acc.x += v[c].x;
      acc.y += v[c].y;
      acc.z += v[c].z;
      acc.w += v[c].w;
      ls += lv[c];
    }
#ifdef OKC_TL
    if (tl && k0 == 0 && tid == 0) tl[23] = gtimer_after(__float_as_uint(ls + acc.x));
#endif
    const unsigned mw[8] = {mk[0].x, mk[0].y, mk[0].z, mk[0].w, mk[1].x, mk[1].y, mk[1].z, mk[1].w};
    if ((mw[0] | mw[1] | mw[2] | mw[3] | mw[4] | mw[5] | mw[6] | mw[7]) != 0) {
      const float2* const ml = reinterpret_cast<const float2*>(p.part_ml);
      auto slot = [&](int sp) { return ((static_cast<size_t>(b) * np + sp) * L + j) * Hq + hq; };
      float M = ls > 0.f ? 0.f : -INFINITY;
      for (int w = 0; w < 8; ++w)
        for (unsigned bits = mw[w]; bits; bits &= bits - 1) M = fmaxf(M, __ldcg(ml + slot(w * 32 + __ffs(bits) - 1)).x);
      const float a0 = ls > 0.f ? ex2(-M) : 0.f;
      acc = make_float4(acc.x * a0, acc.y * a0, acc.z * a0, acc.w * a0);
      ls *= a0;
      for (int w = 0; w < 8; ++w)
        for (unsigned bits = mw[w]; bits; bits &= bits - 1) {
          const size_t pi = slot(w * 32 + __ffs(bits) - 1);
          const float2 m2 = __ldcg(ml + pi);
          const float4 x = ld_part4(static_cast<const float*>(p.part_o) + pi * HD + 4 * dp);
          const float a = ex2(m2.x - M);
          acc = make_float4(fmaf(x.x, a, acc.x), fmaf(x.y, a, acc.y), fmaf(x.z, a, acc.z), fmaf(x.w, a, acc.w));
          ls = fmaf(m2.y, a, ls);
        }
      if (dp == 0) {
        mask[0] = make_uint4(0, 0, 0, 0);
        mask[1] = make_uint4(0, 0, 0, 0);
      }
    }
    if (act) {
#pragma unroll
      for (int c = 0; c < FR_MAXNC; ++c) {
        if (c < nc) {
          *reinterpret_cast<float4*>(o + c * cs * HD) = make_float4(0.f, 0.f, 0.f, 0.f);
          if (dp == 0) l[c * cs] = 0.f;
        }
      }
    }
#ifdef OKC_TL
    if (tl && k0 == 0 && tid == 0) {
      unsigned long long t_;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
      tl[34] = t_;
    }
#endif
    const float scale = vs / ls;
    const float y[4] = {bf16_round(acc.x * scale), bf16_round(acc.y * scale), bf16_round(acc.z * scale),
                        bf16_round(acc.w * scale)};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = fmaf(y[i], y[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
    __nv_bfloat16 ob[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * rcp_approx(1.f + ex2(gt[i] * -LOG2E)));
    if (act)
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b * L + j) * Hq * HD + hq * HD + dp * 4) =
          *reinterpret_cast<const uint2*>(ob);
  }
}
#ifndef OKC_FR_ROW1
#define OKC_FR_ROW1 1
#endif
struct FrRow {
  float4 acc;
  float ls;
};
__device__ __noinline__ FrRow fr_side(const float2* ml, const float* po, uint4* mask, size_t s0, size_t ss, uint4 mk0,
                                      uint4 mk1, float4 acc, float ls, int dp) {
  const unsigned mw[8] = {mk0.x, mk0.y, mk0.z, mk0.w, mk1.x, mk1.y, mk1.z, mk1.w};
  float M = ls > 0.f ? 0.f : -INFINITY;
  for (int w = 0; w < 8; ++w)
    for (unsigned bits = mw[w]; bits; bits &= bits - 1) M = fmaxf(M, __ldcg(ml + s0 + (w * 32 + __ffs(bits) - 1) * ss).x);
  const float a0 = ls > 0.f ? ex2(-M) : 0.f;
  acc = make_float4(acc.x * a0, acc.y * a0, acc.z * a0, acc.w * a0);
  ls *= a0;
  for (int w = 0; w < 8; ++w)
    for (unsigned bits = mw[w]; bits; bits &= bits - 1) {
      const size_t pi = s0 + (w * 32 + __ffs(bits) - 1) * ss;
      const float2 m2 = __ldcg(ml + pi);
      const float4 x = ld_part4(po + pi * HD + 4 * dp);
      const float a = ex2(m2.x - M);
      acc = make_float4(fmaf(x.x, a, acc.x), fmaf(x.y, a, acc.y), fmaf(x.z, a, acc.z), fmaf(x.w, a, acc.w));
      ls = fmaf(m2.y, a, ls);
    }
  if (dp == 0) {
    mask[0] = make_uint4(0, 0, 0, 0);
    mask[1] = make_uint4(0, 0, 0, 0);
  }
  return {acc, ls};
}
template <int L, int RH, int NC>
__device__ __forceinline__ void fr_row1(const Params& p, int gid, int b, int lr, int hq0, uint2 graw,
                                        unsigned long long* tl = nullptr) {
  constexpr int RG = RH * L;
  const int dp = threadIdx.x;
  if (dp >= 16) return;
  const int Hq = p.Hq, j = lr / RH, hq = hq0 + lr % RH;
  const size_t cs = static_cast<size_t>(gridDim.y) * gridDim.z * RG;
  const float vs = __ldg(p.v_scale);
#ifdef OKC_TL
  if (tl && dp == 0) tl[30] = gtimer();
#endif
  float* const o = p.fr_o + (static_cast<size_t>(gid) * RG + lr) * HD + 4 * dp;
  float* const l = p.fr_l + static_cast<size_t>(gid) * RG + lr;
  uint4* const mask = reinterpret_cast<uint4*>(p.fr_mask + (static_cast<size_t>(gid) * RG + lr) * 8);
  const uint4 mk0 = __ldcg(mask), mk1 = __ldcg(mask + 1);
  float4 v[NC];
  float lv[NC];
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    v[c] = __ldcg(reinterpret_cast<const float4*>(o + c * cs * HD));
    lv[c] = __ldcg(l + c * cs);
  }
#ifdef OKC_TL
  if (tl && dp == 0) {
    unsigned long long t_;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
    tl[31] = t_;
  }
#endif
  float4 acc = v[0];
  float ls = lv[0];
#pragma unroll
  for (int c = 1; c < NC; ++c) {
    acc.x += v[c].x;
    acc.y += v[c].y;
    acc.z += v[c].z;
    acc.w += v[c].w;
    ls += lv[c];
  }
#ifdef OKC_TL
  if (tl && dp == 0) tl[23] = gtimer_after(__float_as_uint(ls + acc.x));
#endif
  if ((mk0.x | mk0.y | mk0.z | mk0.w | mk1.x | mk1.y | mk1.z | mk1.w) != 0) {
    const FrRow r = fr_side(reinterpret_cast<const float2*>(p.part_ml), static_cast<const float*>(p.part_o), mask,
                            (static_cast<size_t>(b) * p.nsplit * L + j) * Hq + hq, static_cast<size_t>(L) * Hq, mk0,
                            mk1, acc, ls, dp);
    acc = r.acc;
    ls = r.ls;
  }
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    *reinterpret_cast<float4*>(o + c * cs * HD) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (dp == 0) l[c * cs] = 0.f;
  }
#ifdef OKC_TL
  if (tl && dp == 0) {
    unsigned long long t_;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)::"memory");
    tl[34] = t_;
  }
#endif
  const float scale = vs / ls;
  const float y[4] = {bf16_round(acc.x * scale), bf16_round(acc.y * scale), bf16_round(acc.z * scale),
                      bf16_round(acc.w * scale)};
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) ss = fmaf(y[i], y[i], ss);
  ss += __shfl_xor_sync(0xffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffu, ss, 8);
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
  __nv_bfloat16 ob[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * rcp_approx(1.f + ex2(gt[i] * -LOG2E)));
  *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b * L + j) * Hq * HD + hq * HD + dp * 4) =
      *reinterpret_cast<const uint2*>(ob);
}
constexpr int CL_ROW = 272;
constexpr int CL_RECV = 8192;
constexpr int CL_SMEM = CL_RECV + 16;
template <int NW, int RW>
__device__ __forceinline__ void cluster_gate_preload(const Params& p, int b, int kvp, int ro, int split,
                                                     uint2 (&gp)[2]) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31,
            W = p.qkv_stride > 0 ? p.qkv_stride : (2 * p.Hq + 2 * p.Hkv) * HD;
#pragma unroll
  for (int ps = 0; ps < 2; ++ps) {
    const int rr = split + (w + ps * NW) * p.nsplit;
    gp[ps] = make_uint2(0, 0);
    if (lane < 16 && rr < RW)
      gp[ps] = __ldcg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b) * W + (p.Hq + 2 * p.Hkv) * HD +
                                                     (kvp * 16 + ro + rr) * HD) + lane);
  }
}
template <int NW, int RW, class W>
__device__ __forceinline__ void cluster_merge(const Params& p, int b, int kvp, int ro, int split, const float* recv,
                                              uint32_t bar, W waited, float vs, const uint2 (&gp)[2]) {
  static_assert(2 * NW >= RW, "at most two rows a warp");
  const int ns = p.nsplit, w = threadIdx.x >> 5, lane = threadIdx.x & 31, dq = lane & 15, hf = lane >> 4;
#pragma unroll 1
  for (int k = w, ps = 0; split + k * ns < RW; k += NW, ++ps) {
    const int rr = split + k * ns;
    float2 ml[8];
    float4 v[8];
    float M = -INFINITY;
#if OKC_CM_PRE
    int rm = (k * ns + hf) * (CL_ROW / 4), rv = rm + 4 + 4 * dq, nsh = ns - hf;
    size_t oo = static_cast<size_t>(b) * p.Hq * HD + (kvp * 16 + ro + rr) * HD + dq * 4;
    float sg[4];
    {
      const uint2 graw = ps == 0 ? gp[0] : gp[1];
      const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
#pragma unroll
      for (int e = 0; e < 4; ++e) sg[e] = rcp_approx(1.f + ex2(gt[e] * -LOG2E));
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ml[i] = make_float2(-INFINITY, 0.f);
      v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (ps == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        asm volatile("" : "+f"(ml[i].x), "+f"(ml[i].y), "+f"(v[i].x), "+f"(v[i].y), "+f"(v[i].z), "+f"(v[i].w));
      asm volatile("" : "+r"(rm), "+r"(rv), "+r"(nsh), "+l"(oo), "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
      mbar_wait(bar, 0);
      waited();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (2 * i < nsh) {
        ml[i] = *reinterpret_cast<const float2*>(recv + rm + 2 * i * (CL_ROW / 4));
        v[i] = *reinterpret_cast<const float4*>(recv + rv + 2 * i * (CL_ROW / 4));
      }
      M = fmaxf(M, ml[i].x);
    }
#else
    const float* ra = recv + k * ns * (CL_ROW / 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int s = hf + 2 * i;
      ml[i] = make_float2(-INFINITY, 0.f);
      v[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (s < ns) {
        ml[i] = *reinterpret_cast<const float2*>(ra + s * (CL_ROW / 4));
        v[i] = *reinterpret_cast<const float4*>(ra + s * (CL_ROW / 4) + 4 + 4 * dq);
      }
      M = fmaxf(M, ml[i].x);
    }
#endif
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, 16));
    const float Mc = fmaxf(M, -1e30f);
    float Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float wt = ex2(ml[i].x - Mc);
      acc[0] = fmaf(v[i].x, wt, acc[0]);
      acc[1] = fmaf(v[i].y, wt, acc[1]);
      acc[2] = fmaf(v[i].z, wt, acc[2]);
      acc[3] = fmaf(v[i].w, wt, acc[3]);
      Ls = fmaf(ml[i].y, wt, Ls);
    }
    Ls += __shfl_xor_sync(0xffffffffu, Ls, 16);
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 16);
    const float sc = vs * rcp_approx(Ls);
    float y[4], ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      y[e] = bf16_round(acc[e] * sc);
      ss = fmaf(y[e], y[e], ss);
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    if (hf == 0) {
#if OKC_CM_PRE
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) ob[e] = __float2bfloat16_rn(y[e] * r * sg[e]);
      *reinterpret_cast<uint2*>(p.out + oo) = *reinterpret_cast<const uint2*>(ob);
#else
      const uint2 graw = ps == 0 ? gp[0] : gp[1];
      const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
      __nv_bfloat16 ob[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) ob[e] = __float2bfloat16_rn(y[e] * r * rcp_approx(1.f + ex2(gt[e] * -LOG2E)));
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(b) * p.Hq * HD + (kvp * 16 + ro + rr) * HD + dq * 4) =
          *reinterpret_cast<const uint2*>(ob);
#endif
    }
  }
}
#if defined(OKC_TL) && !defined(OKC_PHASES)
#define TL_STAMP(k, cond)                          \
  do {                                             \
    if (dbg && (cond)) {                           \
      dbg[k] = clock64();                          \
      if ((k) == 15) dbg[29] = gtimer();   \
    }                                              \
  } while (0)
#define TL_TILES(t, n)                                     \
  do {                                                     \
    if (dbg && tid == 0 && (t) > 0) {                      \
      if ((t) == 1) dbg[12] = gtimer();                    \
      if ((t) == 2) dbg[4] = gtimer();         \
      if ((t) == 3) dbg[14] = gtimer();                    \
      if ((t) == (n) - 1) dbg[13] = gtimer();              \
    }                                                      \
  } while (0)
#else
#define TL_TILES(t, n) \
  do {                 \
  } while (0)
#define TL_STAMP(k, cond) \
  do {                    \
  } while (0)
#endif
#ifndef OKC_HS_HALF
#define OKC_HS_HALF 1
#endif
#ifndef OKC_CM_ARMLATE
#define OKC_CM_ARMLATE 0
#endif
#ifndef OKC_CM_ARMLATE_T
#define OKC_CM_ARMLATE_T 1
#endif
#ifndef OKC_SPEC
#define OKC_SPEC 0
#endif
template <int L, bool PS1, int TG, bool MINI, int ST, bool FRM>
constexpr bool main_ph() {
  return OKC_F16R && L != 1 && !FRM && (OKC_F16R == 1 ? TG == 2 : PS1 && (ST == 1 || MINI));
}
static int part_half_now = -1;
template <int L, int STAGES, bool PS1, int TG, int MAXR = 255, bool MINI = false, bool HS = false, bool SA = false,
          bool CLM = false, int ST = 1, bool CY = false, bool PIL = false, bool FRM = false>
__global__ void __launch_bounds__(MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH, TG == 1 && ST == 1 ? 2 : 1)
    __maxnreg__((MAXR)) attn_main(const Params p) {
  using C = MainCfg<L, STAGES, TG, ST, HS && L == 1>;
  constexpr bool PH = main_ph<L, PS1, TG, MINI, ST, FRM>();
  static_assert(ST == 1 || (L != 1 && TG == 1 && !HS), "two-tile steps: verify, one tile group, no head split");
  static_assert(!HS || (L != 1 ? TG == 1 && !MINI : TG == 2 && !SA),
                "head split: verify (one tile group, no mini-step) or decode (tile groups, no SA)");
  static_assert(!SA || L == 1, "swapped operands: decode");
  static_assert(!CLM || (L == 1 && TG == 2 && !SA), "cluster merge: decode tile groups");
  static_assert(!CY || (PS1 && !MINI && !HS && !CLM && ST == 1), "cyclic splits: page 1, no mini-step / HS / CLM");
  constexpr int R = C::R, WN = C::WN, NTH = C::NTH, RPT = C::RPT;
  constexpr bool SW = true;
  constexpr bool WG = L != 1 && OKC_WGMMA;
#ifndef OKC_DG_DECODE
#define OKC_DG_DECODE 0
#endif
  constexpr bool DG = TG > 1 && (L == 1 ? OKC_DG_DECODE && (!HS || CLM) : WG);
#ifndef OKC_DG_PP
#define OKC_DG_PP 1
#endif
  constexpr bool PP = DG && (L != 1 || OKC_DG_PP == 2) && TG == 2 && OKC_DG_PP;
#ifndef OKC_O9_ORDER
#define OKC_O9_ORDER 1
#endif
  constexpr int O9O = OKC_O9_ORDER >= 0 ? OKC_O9_ORDER : CY ? 1 : 0;
  constexpr bool RLK = !(OKC_PRO_O69 && (CY || FRM));
  constexpr int TS = DG || L != 1 ? T * ST : T * TG;
  constexpr int VOFF = ST * TILE_BYTES;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) &
                                           (SMEM_ALIGN - 1))) & (SMEM_ALIGN - 1));
  uint8_t* vt = sm + C::VT_OFF;
  uint8_t* q_s = sm + C::Q_OFF;
  uint8_t* newk = sm + C::NEWK_OFF;
  uint8_t* newv = sm + C::NEWV_OFF;
  float2* cs = reinterpret_cast<float2*>(sm + C::CS_OFF);
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, c = lane & 3;
  const int grp = TG > 1 ? warp >> (L == 1 ? (HS ? 1 : 2) : 3) : 0;
  const int split = blockIdx.x, b = blockIdx.y, kvp = HS ? blockIdx.z >> 1 : blockIdx.z;
  const int wsel = HS && L != 1 ? warp >> 2 : 0;
  const int hl = HS ? static_cast<int>(blockIdx.z & 1)
                    : L == 1 ? (TG > 1 ? (warp >> 1) & 1 : warp >> 1) : (TG > 1 ? (warp >> 2) & 1 : warp >> 2);
  const int sub = L == 1 ? warp & 1 : 0;
  const int mt = L == 1 ? 0 : warp & 3;
  const bool early = (p.variant & 1024) && (p.variant & 536870912);
#ifdef GLUE_PROBE
  struct CtaEnd {
    __device__ ~CtaEnd() {
      if (threadIdx.x == 0) CTA_REC(0, 3);
    }
  } cta_end;
  if (tid == 0) {
    CTA_REC(0, 0);
    CTA_REC(0, 1);
  }
#endif
  if ((p.variant & 1024) && !early) pdl_wait();
  if (tid == 0 && !early) CTA_REC(0, 2);
  if (!FRM && !early && !p.lead) pdl_trigger();
  const int zc = HS ? static_cast<int>(blockIdx.z) : kvp;
  unsigned long long* dbg = DBG_OF(p) ? p.dbg + DBG_STRIDE * ((static_cast<size_t>(zc) * gridDim.y + b) * gridDim.x + split) : nullptr;
  auto stamp = [&](int k) {
    if (dbg && tid == 0) {
      dbg[k] = clock64();
#ifdef OKC_TL
      if (k >= 2 && k <= 6) dbg[22 + k] = gtimer();
#endif
    }
  };
#ifdef OKC_PHASES
  auto pstamp = [&](int t, int nt, int k) {
    if (dbg && (tid & 127) == 0 && tid < 256 && t == nt / 2) dbg[10 + 10 * (tid >> 7) + k] = clock64();
  };
#else
  auto pstamp = [](int, int, int) {};
#endif
  if (dbg && tid == 0) dbg[7] = gtimer();
  stamp(0);
  constexpr bool SPC = OKC_SPEC && PS1 && HS && !CY && !FRM && L == 1;
  constexpr int SPTPR = 4, SPR = RPT * SPTPR / 8, SPS = NTH / SPTPR;
#if OKC_SG_PARAM
  const int sg = SPC && OKC_SPEC != 3 ? p.sg_g : -1;
#else
  const int sg = SPC && OKC_SPEC != 3 && p.variant < 0 ? p.max_pages - L : -1;
#endif
  uint8_t* const gsm = sm + (STAGES - 1) * C::STAGE_BYTES;
  int seq_top = 0, gi[SPC ? SPR : 1];
  if constexpr (SPC) {
    seq_top = ld4_now(p.seq_lens + b);
    if (sg >= 0) {
#if OKC_SG_PARAM
      const int* gpt = p.page_table + p.sg_lo + split * p.sg_st + (tid >> 2);
#else
      const int glo = p.window ? max(0, sg + 1 - p.window) : 0;
      const int* gpt = p.page_table + static_cast<size_t>(b) * p.max_pages + glo + split * (((p.variant >> 20) & 255) * T) + (tid >> 2);
      const int* gend = p.page_table + static_cast<size_t>(b + 1) * p.max_pages - 1;
#endif
#pragma unroll
      for (int i = 0; i < SPR; ++i) {
        const int* e = gpt + SPS * i;
#if !OKC_SG_PARAM
        if (e > gend) e = gend;
#endif
        if constexpr (OKC_SPEC == 1 || OKC_SPEC == 4) gi[i] = ld4_now(e);
        if constexpr (OKC_SPEC == 2) {
          if ((tid & 3) == 0) cp_async4(gsm + 4 * ((tid >> 2) + SPS * i), e);
        }
      }
      if constexpr (OKC_SPEC == 2) cp_commit();
    }
  }
  const int Hq = p.Hq, Hkv = p.Hkv, W = p.qkv_stride > 0 ? p.qkv_stride : (2 * Hq + 2 * Hkv) * HD;
  const int np = p.nsplit;
  constexpr int CL_OFF = (C::SMEM + 127) / 128 * 128;
  const uint32_t recv = static_cast<uint32_t>(__cvta_generic_to_shared(sm + CL_OFF));
  constexpr int RW = HS ? 8 : 16;
  uint2 gpre[2];
  auto cl_arm = [&]() {
    if constexpr (CLM) {
      if (tid == 0) {
        mbar_init(recv + CL_RECV, 1);
        mbar_arrive_tx(recv + CL_RECV, !HS ? ((15 - split) / np + 1) * np * 264
                                           : split < RW ? ((RW - 1 - split) / np + 1) * np * 264 : 0);
        fence_mbar_init_cluster();
      }
      cluster_arrive_relaxed();
      cluster_gate_preload<C::NW, RW>(p, b, kvp, HS ? hl * 8 : 0, split, gpre);
    }
  };
  constexpr int PU = (HS ? 40 : 80) * L, UPT = (PU + NTH - 1) / NTH;
  constexpr bool XTMA = L != 1 && OKC_WGMMA;
  const uint32_t xs = static_cast<uint32_t>(__cvta_generic_to_shared(sm + C::XS_OFF));
  const uint32_t xbar = static_cast<uint32_t>(__cvta_generic_to_shared(sm + C::XBAR_OFF));
  uint4 xr[UPT][2];
  int64_t cloc[UPT];
  auto load_rows = [&]() {
#pragma unroll
    for (int k = 0; k < UPT; ++k) {
      const int u = tid + k * NTH, r = u >> 2;
      const bool pq = r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L;
      const int pj = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
      const int ph = HS ? (pq ? 8 * hl + (r & 7) : hl) : pq ? r & 15 : r & 1;
      if (u < PU && !XTMA) {
        const uint4* src = reinterpret_cast<const uint4*>(
            p.qkv + static_cast<size_t>(b * L + pj) * W +
            (pq ? (kvp * 16 + ph) * HD : (pk ? Hq : Hq + Hkv) * HD + (kvp * 2 + ph) * HD)) + 2 * (u & 3);
        xr[k][0] = __ldcg(src);
        xr[k][1] = __ldcg(src + 1);
      }
    }
  };
  if (!early) load_rows();
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = tid + k * NTH, r = u >> 2;
    const bool pq = r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L;
    const int pj = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    cloc[k] = 0;
    if (u < PU && !pq) cloc[k] = __ldg(p.cache_loc + b * L + pj);
  }
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float ifr = RLK && p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
#if OKC_SEQ_LATE
  int seq = SPC ? seq_top : p.seq_lens[b];
  asm volatile("mov.b32 %0, %0;" : "+r"(seq));
#else
  const int seq = SPC ? seq_top : p.seq_lens[b];
#endif
  bool sp_fast = false;
  if constexpr (SPC && OKC_SPEC == 4) {
    if (seq == sg) {
      sp_fast = true;
      const int gch = OKC_HS_HALF ? hl * 4 + (tid & 3) : tid & 7;
      const uint8_t* gk = p.k_cache + kvp * ROWB + gch * 16;
      const uint8_t* gv = p.v_cache + kvp * ROWB + gch * 16;
#if OKC_SG_PARAM
      const int gp0 = p.sg_lo + split * p.sg_st + (tid >> 2);
#else
      const int gp0 = max(0, sg + 1 - p.window) + split * (((p.variant >> 20) & 255) * T) + (tid >> 2);
#endif
#pragma unroll
      for (int i = 0; i < SPR; ++i) {
        const int r = (tid >> 2) + SPS * i;
        const int off = TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, gch) : toff<SW>(r, gch);
        const bool c = gp0 + SPS * i < seq;
        cp_async16_if(sm + off, row_ptr(gk, gi[i], p.Hkv * HD), c);
        cp_async16_if(sm + VOFF + off, row_ptr(gv, gi[i], p.Hkv * HD), c);
      }
      cp_commit();
    }
  }
  auto stage_rows = [&]() {
  if (XTMA && warp == 0) {
    if (lane == 0) {
      mbar_init(xbar, 1);
      fence_proxy_async();
      mbar_arrive_tx(xbar, L * C::XS_TOK);
    }
    __syncwarp();
    if (lane < L) {
      const __nv_bfloat16* row = p.qkv + static_cast<size_t>(b * L + lane) * W;
      const uint32_t d = xs + lane * C::XS_TOK;
      if (Hq == 16 && Hkv == 2) {
        bulk_g2s(d, row, C::XS_TOK, xbar);
      } else {
        bulk_g2s(d, row + kvp * 16 * HD, 16 * HD * 2, xbar);
        bulk_g2s(d + 16 * HD * 2, row + (Hq + kvp * 2) * HD, 2 * HD * 2, xbar);
        bulk_g2s(d + 18 * HD * 2, row + (Hq + Hkv + kvp * 2) * HD, 2 * HD * 2, xbar);
      }
    }
  }
  };
  if (!early) stage_rows();
  auto late_wait = [&](bool rows) {
    if (early) {
      __syncthreads();
      pdl_wait();
      if (tid == 0) CTA_REC(0, 2);
      if (!FRM && !p.lead) pdl_trigger();
      if (rows) {
        load_rows();
        stage_rows();
        if (XTMA) __syncthreads();
      }
    }
  };
  int sidx[CY ? STAGES + 1 : 1][RPT];
  constexpr bool CYD = CY && TG == 1 && (OKC_CY_LS & (L == 1 ? 1 : 2)) &&
                       ((OKC_CY_PRE >= 0 && OKC_CY_PRE < STAGES - 1) || OKC_CY_MASK != 0);
  const int cypre = !CYD ? STAGES - 1
                         : OKC_CY_MASK && (split & OKC_CY_MASK) ? 0
                         : OKC_CY_PRE >= 0 && OKC_CY_PRE < STAGES - 1 ? OKC_CY_PRE : STAGES - 1;
  if constexpr (CY) {
    constexpr int GN = DG ? NTH / TG : NTH;
    const int gt = DG ? tid % GN : tid, gch = gt & 7, grb = gt >> 3;
    const int* ptb = p.page_table + static_cast<size_t>(b) * p.max_pages;
#pragma unroll
    for (int t = 0; t <= STAGES; ++t)
#pragma unroll
      for (int i = 0; i < RPT; ++i)
        sidx[t][i] = __ldg(ptb + min((split + p.nsplit * (DG ? TG * t + grp : t)) * TS + grb + (GN / 8) * i,
                                     p.max_pages - 1));
    int lim = max(max(p.kv_rows - 1, min(seq, -1)), max(min(__float_as_int(ks), -1), min(__float_as_int(vs), -1)));
#pragma unroll
    for (int t = 1; t <= STAGES; ++t)
#pragma unroll
      for (int i = 0; i < RPT; ++i) lim = max(lim, min(sidx[t][i], -1));
    const uint8_t* kc0 = p.k_cache + kvp * ROWB + gch * 16;
    const uint8_t* vc0 = p.v_cache + kvp * ROWB + gch * 16;
#pragma unroll
    for (int t = 0; t < STAGES - 1; ++t) {
      if (CYD && t >= cypre) break;
      uint8_t* kst = sm + t * C::STAGE_BYTES;
      if ((FRM || OKC_CY_TBL) && (split + p.nsplit * (DG ? TG * t + grp : t)) * TS >= p.max_pages * p.page_size) {
        cp_commit();
        continue;
      }
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = grb + (GN / 8) * i;
        const int off = DG ? grp * 2 * TILE_BYTES + toff<SW>(r, gch)
                           : TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, gch) : toff<SW>(r, gch);
        const int row = static_cast<int>(min(static_cast<unsigned>(sidx[t][i]), static_cast<unsigned>(lim)));
        cp_async16(kst + off, row_ptr(kc0, row, Hkv * HD));
        cp_async16(kst + VOFF + off, row_ptr(vc0, row, Hkv * HD));
      }
      cp_commit();
    }
  }
  const int hi = seq + L;
  const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
  constexpr int TQ = T * ST;
#if OKC_HD2
  constexpr int LTQ = __builtin_ctz(TQ), LTS = __builtin_ctz(TS);
  int rmini = 0;
  if constexpr (MINI && WG) {
    const unsigned spn = static_cast<unsigned>(hi - lo), qt = spn >> LTQ, rt = spn & (TQ - 1);
    if (spn > TQ && rt <= L && (p.nsplit == 1 || qt == __umulhi(qt, p.rnp) * static_cast<unsigned>(p.nsplit))) rmini = rt;
  }
#else
  const int rmini =
      MINI && WG && hi - lo > TQ && (hi - lo) % TQ <= L && ((hi - lo) / TQ) % p.nsplit == 0 ? (hi - lo) % TQ : 0;
#endif
  const int hie = hi - rmini;
#if OKC_NP_RCP
  const unsigned chx = static_cast<unsigned>(hie - lo + p.nsplit - 1);
#if OKC_HD2
  const int chunk = static_cast<int>(((p.nsplit == 1 ? chx : __umulhi(chx, p.rnp)) + TQ - 1) & ~static_cast<unsigned>(TQ - 1));
#else
  const int chunk = ((static_cast<int>(p.nsplit == 1 ? chx : __umulhi(chx, p.rnp)) + TQ - 1) / TQ) * TQ;
#endif
#else
  const int chunk = ((hie - lo + p.nsplit - 1) / p.nsplit + TQ - 1) / TQ * TQ;
#endif
  const int c_lo = CY ? lo : lo + split * chunk;
  const int c_hi = CY ? hie : min(hie, c_lo + chunk);
  const bool mini = rmini > 0 && c_lo < c_hi && c_hi == hie;
#if OKC_HD2
  const int ntiles = CY ? (hie > split * TS ? (hie - 1 - split * TS) / (p.nsplit * TS) + 1 : 0)
                        : c_lo < c_hi ? static_cast<int>(static_cast<unsigned>(c_hi - c_lo + TS - 1) >> LTS) : 0;
#else
  const int ntiles = CY ? (hie > split * TS ? (hie - 1 - split * TS) / (p.nsplit * TS) + 1 : 0)
                        : c_lo < c_hi ? (c_hi - c_lo + TS - 1) / TS : 0;
#endif
  const int c_old = min(c_hi, seq);
  if (dbg && tid == 0 && ntiles >= 0) dbg[1] = clock64();
#ifdef OKC_TL
  if (dbg && tid == 0) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[32] = smid;
    dbg[33] = split;
    dbg[35] = ntiles;
  }
#endif
  constexpr int GNT = DG ? NTH / TG : NTH;
  const int nst = DG ? (ntiles - grp + TG - 1) / TG : ntiles;
  auto pos_of = [&](int t) {
    return CY ? (split + p.nsplit * (DG ? TG * t + grp : t)) * TS : DG ? c_lo + (TG * t + grp) * T : c_lo + t * TS;
  };
  auto end_of = [&](int t) {
    return CY ? pos_of(t) + TS : DG ? c_lo + (TG * t + grp + 1) * T : c_lo + (t + 1) * TS;
  };
  auto row_j = [&](int h) { return L == 1 ? 0 : 2 * mt + h; };
  auto part_base = [&](int j) {
    return ((static_cast<size_t>(b) * np + split) * L + j) * Hq + kvp * 16 + hl * 8 + g;
  };
  constexpr int FRH = HS ? 8 : 16;
  auto fr_put = [&](int lr, int d4, float4 v, float m, float l, bool withl, size_t pb) {
    if (m == -INFINITY) return;
    if (fabsf(m) > FR_LIM) {
      if (withl) {
        reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(m, l);
        atomicOr(p.fr_mask + ((static_cast<size_t>(b) * gridDim.z + blockIdx.z) * (FRH * L) + lr) * 8 + (split >> 5),
                 1u << (split & 31));
      }
      st_part4(static_cast<float*>(p.part_o) + pb * HD + d4, v, 0.f);
      return;
    }
    const float f = ex2(m);
    const size_t row = (static_cast<size_t>(split & (p.fr_nc - 1)) * gridDim.y * gridDim.z + b * gridDim.z +
                        blockIdx.z) * (FRH * L) + lr;
    red_add4(p.fr_o + row * HD + d4, make_float4(v.x * f, v.y * f, v.z * f, v.w * f));
    if (withl) red_add(p.fr_l + row, l * f);
  };
  auto fr_finish = [&]() {
    const int gid = b * gridDim.z + blockIdx.z, first = p.fr_last ? 0 : split, step = p.fr_last ? 1 : np;
    const int hq0 = kvp * 16 + (HS ? hl * 8 : 0);
    uint2 graw = make_uint2(0, 0);
    if (tid < 16 * FRH * L && first + (tid >> 4) * step < FRH * L) {
      const int lr = first + (tid >> 4) * step;
      graw = __ldcg(reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(b * L + lr / FRH) * W +
                                                   (Hq + 2 * Hkv) * HD + (hq0 + lr % FRH) * HD + (tid & 15) * 4));
    }
    int* const sflag = reinterpret_cast<int*>(sm);
    __syncthreads();
    if (tid == 0) {
      unsigned* const cn = p.fr_cnt + gid * 8;
      const unsigned old = atom_add_acq_rel(cn, 1u), base = old - old % static_cast<unsigned>(np), target = base + np;
      const bool last = old + 1 == target;
#ifdef OKC_TL
      if (dbg) dbg[20] = gtimer_after(old);
#endif
      if (last && target >= (1u << 30)) asm volatile("st.release.gpu.global.u32 [%0], 0;" ::"l"(cn) : "memory");
      if (!p.fr_last && !last && split < FRH * L) fr_wait(cn, base, target);
#ifdef OKC_TL
      if (dbg) dbg[21] = gtimer();
#endif
      *sflag = last;
    }
    pdl_trigger();
    __syncthreads();
    if (p.fr_last ? !*sflag : split >= FRH * L) return;
    stamp(8);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[22] = gtimer();
    unsigned long long* const tl = dbg;
#else
    unsigned long long* const tl = nullptr;
#endif
    if (OKC_FR_ROW1 && !p.fr_last && np >= FRH * L && p.fr_nc == 8) fr_row1<L, FRH, 8>(p, gid, b, first, hq0, graw, tl);
    else if (OKC_FR_ROW1 && !p.fr_last && np >= FRH * L && p.fr_nc == 4)
      fr_row1<L, FRH, 4>(p, gid, b, first, hq0, graw, tl);
    else fr_rows<NTH, L, FRH>(p, gid, b, first, step, hq0, graw, tl);
    stamp(9);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[39] = gtimer();
#endif
  };
  auto finish = [&]() {
    if constexpr (FRM) {
      fr_finish();
      return;
    }
    if (!p.cnt) return;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      int* cn = p.cnt + (np * 32 + b) * gridDim.z + kvp;
      const int old = atomicAdd(cn, 1);
      wait_at_least(cn, old - old % np + np);
    }
    __syncthreads();
    stamp(8);
    merge_rows<L, NTH, PH>(p, b, kvp, split, reinterpret_cast<float*>(sm));
    stamp(9);
  };
  auto cl_finish = [&](int row, int qs, float4 acc, float mm, float ls) {
    if constexpr (CLM) {
      cluster_wait();
      int owner = row, k = 0;
      while (owner >= np) {
        owner -= np;
        ++k;
      }
      const uint32_t dst = cluster_map(recv + (k * np + split) * CL_ROW, owner);
      const uint32_t rbar = cluster_map(recv + CL_RECV, owner);
      if (qs == 0 && c == 0) st_async_f2(dst, mm, ls, rbar);
      st_async_f4(dst + 16 + 64 * qs + 16 * c, acc, rbar);
      stamp(6);
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[38] = gtimer();
#endif
      if (split + warp * np < RW) {
        auto waited = [&] {
          stamp(8);
#ifdef OKC_TL
          if (dbg && tid == 0) dbg[37] = gtimer();
#endif
        };
#if !OKC_CM_PRE
        mbar_wait(recv + CL_RECV, 0);
        waited();
#endif
        cluster_merge<C::NW, RW>(p, b, kvp, HS ? hl * 8 : 0, split, reinterpret_cast<const float*>(sm + CL_OFF),
                                 recv + CL_RECV, waited, vs, gpre);
      }
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[39] = gtimer();
#endif
    }
  };
  if (ntiles == 0) {
    late_wait(false);
    if constexpr (CY) cp_wait<0>();
    if constexpr (CLM) {
      cl_arm();
      cl_finish(HS ? g : hl * 8 + g, grp * 2 + sub, make_float4(0.f, 0.f, 0.f, 0.f), -INFINITY, 0.f);
      return;
    }
    if (!FRM && sub == 0 && grp == 0 && wsel == 0) {
#pragma unroll
      for (int h = 0; h < (L == 1 ? 1 : 2); ++h) {
        const size_t pb = part_base(row_j(h));
        if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(-INFINITY, 0.f);
        part_tt<PH>* dst = pto<PH>(p) + pb * HD + 16 * c;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_part4(dst + 4 * q, make_float4(0.f, 0.f, 0.f, 0.f), 0.f);
      }
    }
    finish();
    return;
  }
  constexpr bool HH = HS && OKC_HS_HALF;
  constexpr int TPR = HH ? 4 : 8, RPTC = RPT * TPR / 8, RS = GNT / TPR;
  const int gtid = DG ? tid % GNT : tid, ch = HH ? hl * 4 + (gtid & 3) : gtid & 7, rbase = gtid >> (HH ? 2 : 3);
  const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  const int rowstride = Hkv * HD;
  const uint8_t* kc = p.k_cache + kvp * ROWB + ch * 16;
  const uint8_t* vc = p.v_cache + kvp * ROWB + ch * 16;
  int soff[RPTC];
  auto soff_fill = [&]() {
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int r = rbase + RS * i;
      soff[i] = DG ? grp * 2 * TILE_BYTES + toff<SW>(r, ch)
                   : TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, ch) : toff<SW>(r, ch);
    }
  };
  if constexpr (CY || SPC || OKC_HEAD_ORD < 2) soff_fill();
  auto load_idx = [&](int t, int (&idx)[RPTC]) {
    if (OKC_DEV_BITS && (p.variant & 8)) return;
#if OKC_IDX_EARLY
    if constexpr (!SPC) {
      if (t >= nst) {
#pragma unroll
        for (int i = 0; i < RPTC; ++i) idx[i] = -1;
        return;
      }
    }
#endif
    const int pos0 = pos_of(t) + rbase;
    if constexpr (SPC && OKC_SPEC != 3) {
      if (t == 0 && seq == sg) {
#pragma unroll
        for (int i = 0; i < RPTC; ++i) {
          const int ge = OKC_SPEC == 1 ? gi[i] : *reinterpret_cast<const int*>(gsm + 4 * (rbase + RS * i));
          idx[i] = t < nst && pos0 + RS * i < c_old ? ge : -1;
        }
        return;
      }
    }
    if (PS1 && t < nst && end_of(t) <= c_old) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) idx[i] = __ldg(pt + pos0 + RS * i);
      return;
    }
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int pos = pos0 + RS * i;
      int r = -1;
      if (t < nst && pos < c_old) {
        if (PS1) r = __ldg(pt + pos);
        else r = __ldg(pt + pos / p.page_size) * p.page_size + pos % p.page_size;
      }
      idx[i] = r;
    }
  };
  auto issue = [&](int t, const int (&idx)[RPTC], bool fill_new) {
    if (t >= nst || (OKC_DEV_BITS && (p.variant & 8))) return;
    uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES;
    uint8_t* vst = kst + VOFF;
    if (end_of(t) <= c_old) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) {
        cp_async16(kst + soff[i], row_ptr(kc, idx[i], rowstride));
        cp_async16(vst + soff[i], row_ptr(vc, idx[i], rowstride));
      }
      return;
    }
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int r = rbase + RS * i, pos = pos_of(t) + r, off = soff[i];
      if (idx[i] >= 0) {
        cp_async16(kst + off, row_ptr(kc, idx[i], rowstride));
        cp_async16(vst + off, row_ptr(vc, idx[i], rowstride));
      } else if (pos >= c_hi) {
        *reinterpret_cast<uint4*>(kst + off) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + off) = make_uint4(0, 0, 0, 0);
      } else if (fill_new) {
        *reinterpret_cast<uint4*>(kst + off) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
        *reinterpret_cast<uint4*>(vst + off) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
      }
    }
  };
  int idxA[RPTC], idxB[RPTC];
  {
    if constexpr (SPC && OKC_SPEC == 2) {
      if (sg >= 0) {
        cp_wait<0>();
        __syncthreads();
      }
    }
    int idx0[STAGES - 1][RPTC];
    if (sp_fast) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i] = -1;
#pragma unroll
      for (int t = 1; t < STAGES - 1; ++t) cp_commit();
    } else {
    if constexpr (!CY) {
#pragma unroll
      for (int t = 0; t < STAGES - 1; ++t) load_idx(t, idx0[t]);
    }
    if constexpr (CY) {
#pragma unroll
      for (int i = 0; i < RPTC; ++i) {
        const int r = rbase + RS * i;
        idxA[i] = STAGES - 1 < nst && pos_of(STAGES - 1) + r < c_old ? sidx[STAGES - 1][i] : -1;
        idxB[i] = STAGES < nst && pos_of(STAGES) + r < c_old ? sidx[STAGES][i] : -1;
      }
    } else if constexpr (OKC_HEAD_ORD == 0 || OKC_HEAD_ORD == 3) {
      load_idx(STAGES - 1, idxA);
      load_idx(STAGES, idxB);
    }
    if constexpr (!CY) {
      if constexpr (!SPC && OKC_HEAD_ORD >= 2) soff_fill();
#pragma unroll
      for (int t = 0; t < STAGES - 1; ++t) {
        issue(t, idx0[t], false);
        cp_commit();
      }
      if constexpr (OKC_HEAD_ORD == 1 || OKC_HEAD_ORD == 2) {
        load_idx(STAGES - 1, idxA);
        load_idx(STAGES, idxB);
      }
    }
    }
  }
  late_wait(true);
  if constexpr (CYD) {
    constexpr int GN = DG ? NTH / TG : NTH;
    const int gt = DG ? tid % GN : tid, gch = gt & 7, grb = gt >> 3;
    const uint8_t* kc0 = p.k_cache + kvp * ROWB + gch * 16;
    const uint8_t* vc0 = p.v_cache + kvp * ROWB + gch * 16;
#pragma unroll
    for (int t = 0; t < STAGES - 1; ++t) {
      if (t < cypre) continue;
      uint8_t* kst = sm + t * C::STAGE_BYTES;
      if ((FRM || OKC_CY_TBL) && (split + p.nsplit * (DG ? TG * t + grp : t)) * TS >= p.max_pages * p.page_size) {
        cp_commit();
        continue;
      }
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = grb + (GN / 8) * i;
        const int off = DG ? grp * 2 * TILE_BYTES + toff<SW>(r, gch)
                           : TG > 1 ? (r / T) * 2 * TILE_BYTES + toff<SW>(r % T, gch) : toff<SW>(r, gch);
        const int row = static_cast<int>(min(static_cast<unsigned>(sidx[t][i]), static_cast<unsigned>(p.kv_rows - 1)));
        cp_async16(kst + off, row_ptr(kc0, row, Hkv * HD));
        cp_async16(kst + VOFF + off, row_ptr(vc0, row, Hkv * HD));
      }
      cp_commit();
    }
  }
#if defined(OKC_TL) && OKC_TL_ROWS0
  if (!CY && tid == 0) {
    cp_wait<STAGES - 2>();
    stamp(14);
  }
#endif
  stamp(2);
  if (RLK && p.rope) {
    for (int i = tid; i < L * 32; i += NTH) {
      float s, co;
      rope_sincos(static_cast<float>(seq + (i >> 5)) * ifr, &s, &co);
      cs[i] = make_float2(co, s);
    }
    __syncthreads();
  }
  float rks = 1.f / ks, rvs = 1.f / vs;
#ifdef OKC_TL
  stamp(8);
#endif
  if (XTMA) mbar_wait(xbar, 0);
#ifdef OKC_TL
  stamp(9);
#endif
  constexpr bool ILP = PIL && UPT > 1;
  if constexpr (ILP) asm volatile("" : "+f"(rks), "+f"(rvs));
  uint4 wv[UPT];
  if constexpr (ILP) {
#pragma unroll
    for (int k = 0; k < UPT; ++k) {
      const int u = tid + k * NTH, r = u >> 2, qq = u & 3;
      const bool allq = (k + 1) * NTH <= (HS ? 32 : 64) * L;
      const bool pq = allq || r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L, live = allq || u < PU;
      const int j = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
      const int ph = HS ? (pq ? 8 * hl + (r & 7) : hl) : pq ? r & 15 : r & 1;
      if (XTMA && live) {
        const uint4* x = reinterpret_cast<const uint4*>(
            sm + C::XS_OFF + j * C::XS_TOK + (pq ? ph : pk ? 16 + ph : 18 + ph) * HD * 2) + 2 * qq;
        xr[k][0] = x[0];
        xr[k][1] = x[1];
      }
    }
    auto units = [&](auto rl, auto sc) {
#pragma unroll
      for (int k = 0; k < UPT; ++k) {
        const int u = tid + k * NTH, r = u >> 2, qq = u & 3;
        const bool allq = (k + 1) * NTH <= (HS ? 32 : 64) * L;
        const bool pq = allq || r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L, live = allq || u < PU;
        const int j = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
        const bool rope = p.rope && (pq || pk) && live;
        wv[k] = prologue_unit<true, RLK && decltype(rl)::value, decltype(sc)::value>(
            xr[k], pq || pk, rope, pq ? 1.f : pk ? rks : rvs, cs + (rope ? j * 32 + 8 * qq : 0), p.rope);
      }
    };
    using T = std::true_type;
    using F = std::false_type;
    if (!OKC_PRO_O68) units(T(), T());
    else if (p.rope) (p.variant & VAR_SCALED) ? units(T(), T()) : units(T(), F());
    else (p.variant & VAR_SCALED) ? units(F(), T()) : units(F(), F());
  }
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = tid + k * NTH, r = u >> 2, qq = u & 3;
    const bool allq = (k + 1) * NTH <= (HS ? 32 : 64) * L;
    const bool pq = allq || r < (HS ? 8 : 16) * L, pk = !pq && r < (HS ? 9 : 18) * L, live = allq || u < PU;
    const int j = HS ? (pq ? r >> 3 : r - (pk ? 8 * L : 9 * L)) : pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = HS ? (pq ? 8 * hl + (r & 7) : hl) : pq ? r & 15 : r & 1;
    if (!ILP && XTMA && live) {
      const uint4* x = reinterpret_cast<const uint4*>(
          sm + C::XS_OFF + j * C::XS_TOK + (pq ? ph : pk ? 16 + ph : 18 + ph) * HD * 2) + 2 * qq;
      xr[k][0] = x[0];
      xr[k][1] = x[1];
    }
    const uint4 w = ILP ? wv[k]
                        : prologue_unit_l<false, RLK>(p.rope, p.variant & VAR_SCALED, xr[k], pq || pk,
                                          p.rope && (pq || pk) && live, pq ? 1.f : pk ? rks : rvs, cs + j * 32 + 8 * qq);
    if (live) {
      if (pq) {
        const int ql = ph;
#ifdef OKC_QDUMP
        reinterpret_cast<uint4*>(p.dbg)[((static_cast<size_t>(b) * L + j) * 16 * (HS ? gridDim.z >> 1 : gridDim.z) +
                                         kvp * 16 + ql) * 4 + qq] = w;
#endif
        if (WG) {
          const int rr = j * 8 + (ql & 7);
          *reinterpret_cast<uint4*>(q_s + (ql >> 3) * R * HD + (rr >> 3) * 512 + (rr & 7) * 16 + qq * 128) = w;
        } else {
          *reinterpret_cast<uint4*>(q_s + ((ql >> 3) * R + j * 8 + (ql & 7)) * HD + qq * 16) = w;
        }
      } else {
        const int h = ph;
        *reinterpret_cast<uint4*>((pk ? newk : newv) + j * ROWB + h * HD + qq * 16) = w;
        const int pos = seq + j;
        if (CY ? (pos / TS) % p.nsplit == split : pos >= c_lo && pos < (mini ? hi : c_hi))
          *reinterpret_cast<uint4*>((pk ? p.k_cache : p.v_cache) + cloc[k] * rowstride + (kvp * 2 + h) * HD +
                                    qq * 16) = w;
      }
    }
  }
  __syncthreads();
  stamp(3);
  if constexpr (CY) {
    bool fix = nst < STAGES - 1;
#pragma unroll
    for (int t = 0; t < STAGES - 1; ++t)
#pragma unroll
      for (int i = 0; i < RPTC; ++i) fix |= pos_of(t) + rbase + RS * i >= seq;
    if (fix) cp_wait<0>();
  }
#pragma unroll
  for (int t = 0; t < STAGES - 1; ++t) {
    if (t >= nst) break;
    uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES;
    uint8_t* vst = kst + VOFF;
#pragma unroll
    for (int i = 0; i < RPTC; ++i) {
      const int pos = pos_of(t) + rbase + RS * i;
      if (pos >= c_old && pos < c_hi) {
        *reinterpret_cast<uint4*>(kst + soff[i]) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
        *reinterpret_cast<uint4*>(vst + soff[i]) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
      } else if (CY && pos >= c_hi) {
        *reinterpret_cast<uint4*>(kst + soff[i]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + soff[i]) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  const float sl2 = p.sm_scale * ks * LOG2E;
  if constexpr (WG) {
    constexpr bool LZF = (OKC_LZ == 2 && L == 8 && CY && !HS && ST == 1 && TG == 1) || (OKC_LZ == 3 && L == 8 && !HS);
    constexpr bool LZP = OKC_LZ == 4 && L == 8 && !HS;
    constexpr bool LZ = OKC_LZ && L == 8 && CY;
    const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + hl * R * HD));
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
    const int tkq = mt >> 1, thalf = mt & 1;
    const int lrow = lane & 7, lmat = lane >> 3;
    uint32_t lzb[2] = {lz_u(__float2half2_rn(-60000.f)), lz_u(__float2half2_rn(-60000.f))};
    bool bigl = false, big = false;
    float wm[2] = {-INFINITY, -INFINITY}, wo[36], wt[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) wo[i] = wt[i] = 0.f;
    constexpr int KS = 2 * ST;
    uint8_t* const vtg = vt + grp * 2 * C::VT_BUF;
    for (int i = tid & 127; i < 2 * KS * 2 * 8; i += 128) {
      const int bf = i / (KS * 16), ks2 = (i >> 4) % KS, hf = (i >> 3) & 1, rr = i & 7;
      if (HS && ks2 != wsel) continue;
      *reinterpret_cast<uint4*>(vtg + bf * C::VT_BUF + (hl * KS + ks2) * C::VT_STEP + 8 * 256 + hf * 128 + rr * 16) =
          rr == 0 ? make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u) : make_uint4(0, 0, 0, 0);
    }
    const uint64_t qd0 = wg_desc(qbase, 128, 512, 0), qd1 = wg_desc(qbase + 256, 128, 512, 0);
    const uint64_t kd = wg_desc(sbase + grp * 2 * TILE_BYTES + 64 * hl, 16, 1024, 1);
    const uint32_t vtgbase = vtbase + grp * 2 * C::VT_BUF;
    const uint64_t vd0 = wg_desc(vtgbase + (hl * KS + wsel) * C::VT_STEP, 128, 256, 0);
    const uint64_t vd1 = wg_desc(vtgbase + (hl * KS + 1) * C::VT_STEP, 128, 256, 0);
    int lds_off[2];
#pragma unroll
    for (int cbp = 0; cbp < 2; ++cbp)
      lds_off[cbp] = HS ? TILE_BYTES + toff<SW>(32 * wsel + 16 * thalf + 8 * (lmat & 1) + lrow,
                                                hl * 4 + 2 * tkq + (lmat >> 1))
                        : grp * 2 * TILE_BYTES + VOFF +
                              toff<SW>(16 * mt + 8 * (lmat & 1) + lrow, hl * 4 + 2 * cbp + (lmat >> 1));
    uint8_t* const vh = HS ? vtg + (hl * 2 + wsel) * C::VT_STEP + thalf * 128 + lrow * 16 + lmat * 256 + tkq * 1024
                           : vtg + (hl * KS + tkq) * C::VT_STEP + thalf * 128 + lrow * 16 + lmat * 256;
    const bool mg = mini && grp == (ntiles >= TG ? TG - 1 : 0);
    uint8_t* const kn = vtg + C::VT_BUF + (hl * KS + 1) * C::VT_STEP;
    uint8_t* const vn = vtg + C::VT_BUF + (hl * KS + 0) * C::VT_STEP;
    if (mg) {
      const int wt = tid & 127;
      if (wt < 32) {
        const int key = wt >> 2, kc = wt & 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (key < rmini) v = *reinterpret_cast<const uint4*>(newk + (L - rmini + key) * ROWB + hl * HD + kc * 16);
        *reinterpret_cast<uint4*>(kn + kc * 128 + key * 16) = v;
      }
      {
        const int ng = wt >> 4, half = (wt >> 3) & 1, gr = wt & 7, dim = 16 * (ng >> 1) + 2 * gr + (ng & 1);
        uint32_t wd[4] = {0u, 0u, 0u, 0u};
        if (half == 0) {
#pragma unroll
          for (int cq = 0; cq < 4; ++cq)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int key = 2 * cq + e;
              if (key < rmini)
                wd[cq] |= static_cast<uint32_t>(newv[(L - rmini + key) * ROWB + hl * HD + dim]) << (8 * e);
            }
        }
        *reinterpret_cast<uint4*>(vn + 16 * wt) = make_uint4(wd[0], wd[1], wd[2], wd[3]);
      }
    }
    const uint32_t knb = static_cast<uint32_t>(__cvta_generic_to_shared(kn));
    const uint64_t vnd = wg_desc(static_cast<uint32_t>(__cvta_generic_to_shared(vn)), 128, 256, 0);
    float sn[4];
    auto mini_qk = [&]() {
      wgmma_e4m3_n8_ss(sn, qd0, wg_desc(knb, 128, 512, 0), 0);
      wgmma_e4m3_n8_ss(sn, qd1, wg_desc(knb + 256, 128, 512, 0), 1);
      wg_commit();
    };
    auto mini_pv = [&]() {
      reg_fence(sn);
      TL_STAMP(10, tid == (TG - 1) * (NTH / TG));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pmax = seq + 2 * mt + h;
        const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = 2 * c + e, pos = hie + key;
          if (key >= rmini || pos > pmax || pos < pmin) sn[2 * h + e] = -INFINITY;
        }
        float mx = fmaxf(sn[2 * h], sn[2 * h + 1]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(wm[h], LZF ? ceilf(mx * sl2 * 8.f) * 0.125f : mx * sl2);
        const float base = m_new == -INFINITY ? 0.f : m_new;
        const float alpha = ex2(wm[h] - base);
        const float pbase = base - (LZF || LZP ? LZ_OFFSET : P_OFFSET);
        wm[h] = m_new;
        if constexpr (LZF) {
          lzb[h] = lz_u(__float2half2_rn(m_new == -INFINITY ? -60000.f : 1080.f - 8.f * f16_mo(m_new - LZ_OFFSET, bigl)));
          if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) sn[2 * h + e] = ex2(fmaf(sn[2 * h + e], sl2, -pbase));
        if (__any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] *= alpha;
            wo[4 * i + 2 * h + 1] *= alpha;
          }
        }
      }
      uint32_t pm[4] = {e4m3x4(sn[0], sn[1], 0.f, 0.f), e4m3x4(sn[2], sn[3], 0.f, 0.f), 0u, 0u};
      reg_fence(wo);
      wg_fence();
      wgmma_e4m3_n72(wo, pm, vnd);
      wg_commit();
      reg_fence(wo);
      reg_fence(pm);
      TL_STAMP(11, tid == (TG - 1) * (NTH / TG));
    };
    if (DG && mg) {
      fence_proxy_async();
      if (grp == 0) {
        if (hl == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
      } else {
        if (hl == 0) asm volatile("bar.sync 3, 128;" ::: "memory");
        else asm volatile("bar.sync 4, 128;" ::: "memory");
      }
      wg_fence();
      mini_qk();
      wg_wait0();
      mini_pv();
      wg_wait0();
      reg_fence(wo);
    }
#ifdef OKC_TL
    unsigned long long tl_w = 0, tl_f1 = 0, tl_f2 = 0;
#endif
    stamp(4);
    if ((CY || (ATT_HINT1G && !HS)) && !DG && nst <= 0) __builtin_unreachable();
    for (int t = 0; t < nst; ++t) {
      if (t + p.lead == nst) pdl_trigger();
      pstamp(t, nst, 0);
#ifdef OKC_TL
      const unsigned long long tl_a = clock64();
#endif
      cp_wait<STAGES - 2>();
#ifdef OKC_TL
      const unsigned long long tl_b = clock64();
#endif
      fence_proxy_async();
#ifdef OKC_TL
      const unsigned long long tl_c = clock64();
      tl_w += tl_b - tl_a;
      tl_f1 += tl_c - tl_b;
#endif
      pstamp(t, nst, 1);
      if (!DG) __syncthreads();
      else if (grp == 0) asm volatile("bar.sync 5, 256;" ::: "memory");
      else asm volatile("bar.sync 6, 256;" ::: "memory");
      pstamp(t, nst, 2);
      TL_STAMP(15, tid == 0 && t == 0);
      TL_TILES(t, nst);
      auto next_copies = [&]() {
        issue(t + STAGES - 1, idxA, true);
        cp_commit();
#pragma unroll
        for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i];
        load_idx(t + STAGES + 1, idxB);
      };
      if (O9O == 0) next_copies();
      pstamp(t, nst, 3);
      if (OKC_DEV_BITS && O9O == 0 && (p.variant & 1)) continue;
      const int stg = t % STAGES, vb = t & 1;
      const uint8_t* stage = sm + stg * C::STAGE_BYTES;
      const int tile_lo = pos_of(t);
      constexpr int NI = HS ? 4 : 8 * ST;
      float sacc[LZF ? 1 : 4 * NI];
      uint32_t scf[LZF || LZP ? 2 * NI : 1];
      wg_fence();
      if (!DG && mg && t == 0) mini_qk();
      {
        const uint64_t kb = kd + static_cast<uint64_t>(stg * (C::STAGE_BYTES >> 4));
        if constexpr (LZF) {
          if constexpr (ST == 2) {
            wgmma_f16_n128_ss(scf, qd0, kb, 0);
            wgmma_f16_n128_ss(scf, qd1, kb + 2, 1);
          } else {
            wgmma_f16_n64_ss(scf, qd0, kb, 0);
            wgmma_f16_n64_ss(scf, qd1, kb + 2, 1);
          }
        } else if constexpr (HS) {
          wgmma_e4m3_n32_ss(sacc, qd0, kb + 256 * wsel, 0);
          wgmma_e4m3_n32_ss(sacc, qd1, kb + 256 * wsel + 2, 1);
        } else if constexpr (ST == 2) {
          wgmma_e4m3_n128_ss(sacc, qd0, kb, 0);
          wgmma_e4m3_n128_ss(sacc, qd1, kb + 2, 1);
        } else {
          wgmma_e4m3_n64_ss(sacc, qd0, kb, 0);
          wgmma_e4m3_n64_ss(sacc, qd1, kb + 2, 1);
        }
      }
      wg_commit();
      if (!DG && mg && t == 0) {
        wg_wait0();
        mini_pv();
      }
      if (O9O == 1) next_copies();
      pstamp(t, nst, 4);
      constexpr int NCB = HS ? 1 : 2;
      uint32_t vr[OKC_VT_HOIST ? ST : 1][NCB][4];
      if constexpr (OKC_VT_HOIST == 1) {
#pragma unroll
        for (int st = 0; st < ST; ++st)
#pragma unroll
          for (int cbp = 0; cbp < NCB; ++cbp) ldsm_x4_trans(stage + lds_off[cbp] + st * TILE_BYTES, vr[st][cbp]);
      }
#pragma unroll
      for (int st = 0; st < ST; ++st)
#pragma unroll
        for (int cbp = 0; cbp < NCB; ++cbp) {
          uint32_t* r = vr[OKC_VT_HOIST ? st : 0][OKC_VT_HOIST ? cbp : 0];
          if constexpr (!OKC_VT_HOIST) ldsm_x4_trans(stage + lds_off[cbp] + st * TILE_BYTES, vr[0][0]);
          stsm_x4(vh + vb * C::VT_BUF + st * 2 * C::VT_STEP + cbp * 1024, prmt(r[0], r[1], 0x6420),
                  prmt(r[0], r[1], 0x7531), prmt(r[2], r[3], 0x6420), prmt(r[2], r[3], 0x7531));
        }
      if (O9O == 2) next_copies();
      pstamp(t, nst, 5);
      pstamp(t, nst, 6);
      wg_wait0();
      if constexpr (LZF) reg_fence(scf);
      else reg_fence(sacc);
      reg_fence(wo);
      if constexpr (PVF) pv_fold(wo, wt);
      pstamp(t, nst, 7);
      const int hlo = tile_lo + 32 * wsel;
      const bool need_mask = hlo + 8 * NI > min(c_hi, seq + 1) || (p.window && hlo < seq + L - p.window);
      if (need_mask) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pmax = seq + 2 * mt + h;
          const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
          for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int pos = hlo + 8 * i + 2 * c + e;
              if (pos >= c_hi || pos > pmax || pos < pmin) {
                if constexpr (LZF) scf[2 * i + h] = (scf[2 * i + h] & (e ? 0x0000ffffu : 0xffff0000u)) | (e ? 0xfc000000u : 0x0000fc00u);
                else sacc[4 * i + 2 * h + e] = -INFINITY;
              }
            }
        }
      }
      if (PP) {
        if (grp == 0) {
          if (t > 0) asm volatile("bar.sync 7, 512;" ::: "memory");
        } else {
          asm volatile("bar.sync 8, 512;" ::: "memory");
        }
      }
      if constexpr (LZF) {
        float lm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t mt8[NI];
#pragma unroll
          for (int i = 0; i < NI; ++i) mt8[i] = scf[2 * i + h];
          if constexpr (NI == 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mt8[i] = lz_u(__hmax2(lz_h(mt8[i]), lz_h(mt8[i + 8])));
          }
#pragma unroll
          for (int w = 4; w >= 1; w >>= 1)
#pragma unroll
            for (int i = 0; i < w; ++i) mt8[i] = lz_u(__hmax2(lz_h(mt8[i]), lz_h(mt8[i + w])));
          lm[h] = fmaxf(__low2float(lz_h(mt8[0])), __high2float(lz_h(mt8[0]))) * sl2;
        }
        if (__any_sync(0xffffffffu, lm[0] > wm[0] + LZ2_BOUND || lm[1] > wm[1] + LZ2_BOUND)) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float m = lm[h];
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float alpha = 1.f;
            if (m > wm[h] + LZ2_BOUND) {
              m = ceilf(m * 8.f) * 0.125f;
              alpha = ex2(wm[h] - m);
              wm[h] = m;
              lzb[h] = lz_u(__float2half2_rn(1080.f - 8.f * f16_mo(m - LZ_OFFSET, bigl)));
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
              wo[4 * i + 2 * h] *= alpha;
              wo[4 * i + 2 * h + 1] *= alpha;
            }
          }
          if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
        }
        const __half2 c8h = __float2half2_rn(8.f * sl2), lo2 = __float2half2_rn(1024.f);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < NI; ++i) scf[2 * i + h] = lz_u(__hmax2(__hfma2(lz_h(scf[2 * i + h]), c8h, lz_h(lzb[h])), lo2));
        if (OKC_F16_GUARD && big) {
#pragma unroll
          for (int i = 0; i < 2 * NI; ++i) scf[i] = f16_cap(scf[i]);
        }
      } else if constexpr (LZP) {
        float lm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mt8[NI];
#pragma unroll
          for (int i = 0; i < NI; ++i) mt8[i] = fmaxf(sacc[4 * i + 2 * h], sacc[4 * i + 2 * h + 1]);
          if constexpr (NI == 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + 8]);
          }
#pragma unroll
          for (int w = (NI == 16 ? 8 : NI) / 2; w >= 1; w >>= 1)
#pragma unroll
            for (int i = 0; i < w; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + w]);
          lm[h] = mt8[0] * sl2;
        }
        if (__any_sync(0xffffffffu, lm[0] > wm[0] + LZ2_BOUND || lm[1] > wm[1] + LZ2_BOUND)) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float m = lm[h];
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float alpha = 1.f;
            if (m > wm[h] + LZ2_BOUND) {
              alpha = ex2(wm[h] - m);
              wm[h] = m;
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
              wo[4 * i + 2 * h] *= alpha;
              wo[4 * i + 2 * h + 1] *= alpha;
            }
          }
        }
        const float c8 = 8.f * sl2;
        const __half2 lo2 = __float2half2_rn(1024.f);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float b = wm[h] == -INFINITY ? -60000.f : 1080.f - 8.f * (wm[h] - LZ_OFFSET);
#pragma unroll
          for (int i = 0; i < NI; ++i)
            scf[2 * i + h] = lz_u(__hmax2(__floats2half2_rn(fmaf(sacc[4 * i + 2 * h], c8, b), fmaf(sacc[4 * i + 2 * h + 1], c8, b)), lo2));
        }
      } else if constexpr (LZ) {
        float lm[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mt8[NI];
#pragma unroll
          for (int i = 0; i < NI; ++i) mt8[i] = fmaxf(sacc[4 * i + 2 * h], sacc[4 * i + 2 * h + 1]);
          if constexpr (NI == 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + 8]);
          }
#pragma unroll
          for (int w = (NI == 16 ? 8 : NI) / 2; w >= 1; w >>= 1)
#pragma unroll
            for (int i = 0; i < w; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + w]);
          lm[h] = mt8[0] * sl2;
        }
        if (__any_sync(0xffffffffu, lm[0] > wm[0] + LZ_BOUND || lm[1] > wm[1] + LZ_BOUND)) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float m = lm[h];
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            float alpha = 1.f;
            if (m > wm[h] + LZ_BOUND) {
              alpha = ex2(wm[h] - m);
              wm[h] = m;
            }
#pragma unroll
            for (int i = 0; i < 9; ++i) {
              wo[4 * i + 2 * h] *= alpha;
              wo[4 * i + 2 * h + 1] *= alpha;
            }
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float pbase = (wm[h] == -INFINITY ? 0.f : wm[h]) - LZ_OFFSET;
#pragma unroll
          for (int i = 0; i < NI; ++i)
#pragma unroll
            for (int e = 0; e < 2; ++e) sacc[4 * i + 2 * h + e] = ex2(fmaf(sacc[4 * i + 2 * h + e], sl2, -pbase));
        }
      } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float mt8[NI];
#pragma unroll
        for (int i = 0; i < NI; ++i) mt8[i] = fmaxf(sacc[4 * i + 2 * h], sacc[4 * i + 2 * h + 1]);
        if constexpr (NI == 16) {
#pragma unroll
          for (int i = 0; i < 8; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + 8]);
        }
#pragma unroll
        for (int w = (NI == 16 ? 8 : NI) / 2; w >= 1; w >>= 1)
#pragma unroll
          for (int i = 0; i < w; ++i) mt8[i] = fmaxf(mt8[i], mt8[i + w]);
        float mx = mt8[0];
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float m_new = fmaxf(wm[h], mx * sl2);
        const float base = m_new == -INFINITY ? 0.f : m_new;
        const float alpha = ex2(wm[h] - base);
        const float pbase = base - P_OFFSET;
        wm[h] = m_new;
#pragma unroll
        for (int i = 0; i < NI; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) sacc[4 * i + 2 * h + e] = ex2(fmaf(sacc[4 * i + 2 * h + e], sl2, -pbase));
        if (__any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] *= alpha;
            wo[4 * i + 2 * h + 1] *= alpha;
          }
        }
      }
      }
      pstamp(t, nst, 8);
      uint32_t pa[NI / 4][4];
#pragma unroll
      for (int kq = 0; kq < NI / 4; ++kq) {
        if constexpr (LZF || LZP) {
          const uint32_t* s0 = scf + 8 * kq;
          pa[kq][0] = prmt(s0[0], s0[2], 0x6420);
          pa[kq][1] = prmt(s0[1], s0[3], 0x6420);
          pa[kq][2] = prmt(s0[4], s0[6], 0x6420);
          pa[kq][3] = prmt(s0[5], s0[7], 0x6420);
        } else {
        const float* s0 = sacc + 16 * kq;
        pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
        pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
        pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
        pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
        }
      }
      if (PP) {
        if (grp == 0) asm volatile("bar.arrive 8, 512;" ::: "memory");
        else asm volatile("bar.arrive 7, 512;" ::: "memory");
      }
#ifdef OKC_TL
      const unsigned long long tl_d = clock64();
#endif
      fence_proxy_async();
#ifdef OKC_TL
      tl_f2 += clock64() - tl_d;
#endif
      if (TG == 1 || grp == 0) {
        if ((HS ? wsel : hl) == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
        else asm volatile("bar.sync 2, 128;" ::: "memory");
      } else {
        if (hl == 0) asm volatile("bar.sync 3, 128;" ::: "memory");
        else asm volatile("bar.sync 4, 128;" ::: "memory");
      }
      const uint64_t vbo = static_cast<uint64_t>(vb * (C::VT_BUF >> 4));
      float (&pvd)[36] = PVF ? wt : wo;
      reg_fence(pvd);
      wg_fence();
      if constexpr (PVF) wgmma_e4m3_n72z(wt, pa[0], vd0 + vbo, 0);
      else wgmma_e4m3_n72(wo, pa[0], vd0 + vbo);
      if constexpr (!HS) wgmma_e4m3_n72(pvd, pa[1], vd1 + vbo);
      if constexpr (ST == 2) {
        wgmma_e4m3_n72(pvd, pa[2], vd1 + vbo + (C::VT_STEP >> 4));
        wgmma_e4m3_n72(pvd, pa[3], vd1 + vbo + 2 * (C::VT_STEP >> 4));
      }
      wg_commit();
      reg_fence(pvd);
#pragma unroll
      for (int kq = 0; kq < NI / 4; ++kq) reg_fence(pa[kq]);
      pstamp(t, nst, 9);
    }
    if (PP && !(OKC_DEV_BITS && (p.variant & 1))) {
      if (ntiles % 2 == 0) {
        if (grp == 0) asm volatile("bar.sync 7, 512;" ::: "memory");
      } else if (grp == 1) {
        asm volatile("bar.sync 8, 512;" ::: "memory");
      }
    }
    wg_wait0();
    reg_fence(wo);
    if constexpr (PVF) pv_fold(wo, wt);
    cp_wait<0>();
    stamp(5);
#ifdef OKC_TL
    if (dbg && tid == 0) {
      dbg[16] = tl_w;
      dbg[17] = tl_f1;
      dbg[18] = tl_f2;
      dbg[19] = nst;
    }
    if (dbg && TG > 1 && tid == NTH / TG) dbg[34] = clock64();
    if (dbg && tid == 128) dbg[36] = clock64();
    if (dbg && TG > 1 && tid == NTH / TG + 128) dbg[37] = clock64();
#endif
    const int mgrp = HS ? wsel : grp;
    if constexpr (TG > 1 || HS) {
      __syncthreads();
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[30] = clock64();
#endif
      float* const xw = reinterpret_cast<float*>(sm) + tid;
      const float* const xr = reinterpret_cast<const float*>(sm) + (tid ^ (NTH / 2));
      auto give = [&](auto hc) {
        constexpr int h = decltype(hc)::value;
        xw[0] = wm[h];
#pragma unroll
        for (int i = 0; i < 9; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) xw[(1 + 2 * i + e) * NTH] = wo[4 * i + 2 * h + e];
      };
      auto take = [&](auto hc) {
        constexpr int h = decltype(hc)::value;
        const float m2 = xr[0], mm = fmaxf(wm[h], m2);
        const float a1 = mm == -INFINITY ? 0.f : ex2(wm[h] - mm), a2 = mm == -INFINITY ? 0.f : ex2(m2 - mm);
        wm[h] = mm;
#pragma unroll
        for (int i = 0; i < 9; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            wo[4 * i + 2 * h + e] = fmaf(wo[4 * i + 2 * h + e], a1, xr[(1 + 2 * i + e) * NTH] * a2);
      };
      if (mgrp == 0) give(std::integral_constant<int, 1>());
      else give(std::integral_constant<int, 0>());
      __syncthreads();
#ifdef OKC_TL
      if (dbg && tid == 0) dbg[31] = clock64();
#endif
      if (mgrp == 0) take(std::integral_constant<int, 0>());
      else take(std::integral_constant<int, 1>());
    }
#if OKC_BULKPART
    static_assert(!PH, "bulk-copied partials: FP32");
    constexpr int HPC = HS ? 8 : 16;
    constexpr int XOFF = TG > 1 || HS ? (19 * NTH * 4 + 1023) / 1024 * 1024 : 0;
    static_assert(XOFF + L * HPC * HD * 4 <= STAGES * C::STAGE_BYTES, "partial staging in the stage ring");
    if constexpr (!(TG > 1 || HS)) __syncthreads();
    float* const xs = reinterpret_cast<float*>(sm + XOFF);
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if ((TG > 1 || HS) && h != mgrp) continue;
      const float l = wo[32 + 2 * h];
      if constexpr (FRM) {
        const int lr = (2 * mt + h) * FRH + (HS ? 0 : hl * 8) + g;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          fr_put(lr, 16 * q + 4 * c, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                                 wo[8 * q + 4 + 2 * h + 1]), wm[h], l, q == 0 && c == 0,
                 part_base(2 * mt + h));
        continue;
      }
      const size_t pb = part_base(2 * mt + h);
      if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], l);
#if OKC_BULKPART
      float* const xr = xs + ((2 * mt + h) * HPC + (HS ? 0 : hl * 8) + g) * HD + 4 * c;
      const int odd = g & 1;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int k1 = k ^ 1;
        const float4 v0 = make_float4(wo[8 * k + 2 * h], wo[8 * k + 4 + 2 * h], wo[8 * k + 2 * h + 1],
                                      wo[8 * k + 4 + 2 * h + 1]);
        const float4 v1 = make_float4(wo[8 * k1 + 2 * h], wo[8 * k1 + 4 + 2 * h], wo[8 * k1 + 2 * h + 1],
                                      wo[8 * k1 + 4 + 2 * h + 1]);
        *reinterpret_cast<float4*>(xr + 16 * (k ^ odd)) = odd ? v1 : v0;
      }
#else
      const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, l, lane & ~3)) : 0.f;
      part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                           wo[8 * q + 4 + 2 * h + 1]), il);
#endif
    }
#if OKC_BULKPART
    fence_proxy_async();
    __syncthreads();
    {
      const bool one = Hq == HPC;
      if (tid < (one ? 1 : L)) {
        const size_t o = (((static_cast<size_t>(b) * np + split) * L + tid) * Hq + kvp * 16 + (HS ? hl * 8 : 0)) * HD;
        bulk_s2g(static_cast<float*>(p.part_o) + o, static_cast<uint32_t>(__cvta_generic_to_shared(xs + tid * HPC * HD)),
                 (one ? L : 1) * HPC * HD * 4);
        bulk_commit_wait_read();
      }
    }
#endif
    stamp(6);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[38] = gtimer();
#endif
    finish();
    return;
  }
  if constexpr (SA) {
    uint32_t qb[4][2];
    {
      const uint8_t* q0 = q_s + (hl * R + g) * HD + 4 * c;
#pragma unroll
      for (int ch2 = 0; ch2 < 4; ++ch2) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(q0 + 16 * ch2);
        qb[ch2][0] = f16x2_e4m3x2(w);
        qb[ch2][1] = f16x2_e4m3x2(w >> 16);
      }
    }
    const int lrow8 = lane & 7, lmat8 = lane >> 3;
    const int n0 = 4 * sub;
    float m_run[2], l_run[2], o[4][4];
    m_run[0] = m_run[1] = -INFINITY;
    l_run[0] = l_run[1] = 0.f;
#pragma unroll
    for (int mo = 0; mo < 4; ++mo) o[mo][0] = o[mo][1] = o[mo][2] = o[mo][3] = 0.f;
    stamp(4);
    for (int t = 0; t < nst; ++t) {
      if (t + p.lead == nst) pdl_trigger();
      pstamp(t, nst, 0);
      cp_wait<STAGES - 2>();
      pstamp(t, nst, 1);
      if (!DG) __syncthreads();
      else if (grp == 0) asm volatile("bar.sync 5, %0;" ::"n"(NTH / TG) : "memory");
      else asm volatile("bar.sync 6, %0;" ::"n"(NTH / TG) : "memory");
      pstamp(t, nst, 2);
      TL_STAMP(15, tid == 0 && t == 0);
      TL_TILES(t, nst);
      issue(t + STAGES - 1, idxA, true);
      cp_commit();
#pragma unroll
      for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i];
      load_idx(t + STAGES + 1, idxB);
      pstamp(t, nst, 3);
      if (OKC_DEV_BITS && (p.variant & 1)) continue;
      const uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES + grp * 2 * TILE_BYTES;
      const uint8_t* vst = kst + TILE_BYTES;
      const int tile_lo = CY ? pos_of(t) + (DG ? 0 : grp * T) : DG ? pos_of(t) : c_lo + t * TS + grp * T;
      float s[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
#pragma unroll
        for (int cp2 = 0; cp2 < 2; ++cp2) {
          uint32_t kr[4];
          ldsm_x4(kst + toff<SW>(n0 * 8 + 16 * mi + 8 * (lmat8 & 1) + lrow8, hl * 4 + 2 * cp2 + (lmat8 >> 1)), kr);
#pragma unroll
          for (int h2 = 0; h2 < 2; ++h2) {
            const uint32_t a[4] = {f16x2_e4m3x2(kr[2 * h2]), f16x2_e4m3x2(kr[2 * h2 + 1]),
                                   f16x2_e4m3x2(kr[2 * h2] >> 16), f16x2_e4m3x2(kr[2 * h2 + 1] >> 16)};
            mma_f16(s[mi], a, qb[2 * cp2 + h2][0], qb[2 * cp2 + h2][1]);
          }
        }
      }
      pstamp(t, nst, 4);
      const bool need_mask = tile_lo + T > min(c_hi, seq + 1) || (p.window && tile_lo < seq + 1 - p.window);
      if (need_mask) {
        const int pmin = p.window ? seq - p.window + 1 : 0;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const int pos = tile_lo + n0 * 8 + 16 * mi + 8 * hh + g;
            if (pos >= c_hi || pos > seq || pos < pmin) s[mi][2 * hh] = s[mi][2 * hh + 1] = -INFINITY;
          }
      }
      float alpha[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float mx = fmaxf(fmaxf(s[0][e], s[0][2 + e]), fmaxf(s[1][e], s[1][2 + e]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        if (e == 0) pstamp(t, nst, 5);
        const float m_new = fmaxf(m_run[e], mx * sl2);
        const float base = m_new == -INFINITY ? 0.f : m_new;
        alpha[e] = ex2(m_run[e] - base);
        const float pbase = base - P_OFFSET;
        m_run[e] = m_new;
        float ls = 0.f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
#if OKC_ABL_DEXP
            const float pv = fmaf(s[mi][2 * hh + e], sl2, -pbase);
#else
            const float pv = ex2(fmaf(s[mi][2 * hh + e], sl2, -pbase));
#endif
            s[mi][2 * hh + e] = pv;
            ls += pv;
          }
        l_run[e] = l_run[e] * alpha[e] + ls;
      }
      pstamp(t, nst, 6);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int mo = 0; mo < 4; ++mo) {
          o[mo][0] *= alpha[0];
          o[mo][1] *= alpha[1];
          o[mo][2] *= alpha[0];
          o[mo][3] *= alpha[1];
        }
      }
      pstamp(t, nst, 7);
      uint32_t pb[2][2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        pb[mi][0] = movm_t(f16x2_f32(s[mi][0], s[mi][1]));
        pb[mi][1] = movm_t(f16x2_f32(s[mi][2], s[mi][3]));
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t r[4];
        ldsm_x4_trans(vst + toff<SW>(n0 * 8 + 16 * (q >> 1) + 8 * (lmat8 & 1) + lrow8, hl * 4 + 2 * (q & 1) + (lmat8 >> 1)),
                      r);
        if (q == 0) pstamp(t, nst, 8);
#pragma unroll
        for (int h2 = 0; h2 < 2; ++h2) {
          const uint32_t ev = prmt(r[2 * h2], r[2 * h2 + 1], 0x6420), od = prmt(r[2 * h2], r[2 * h2 + 1], 0x7531);
          const uint32_t a[4] = {f16x2_e4m3x2(ev), f16x2_e4m3x2(od), f16x2_e4m3x2(ev >> 16), f16x2_e4m3x2(od >> 16)};
          mma_f16(o[2 * (q & 1) + h2], a, pb[q >> 1][0], pb[q >> 1][1]);
        }
      }
      pstamp(t, nst, 9);
    }
    cp_wait<0>();
    stamp(5);
#ifdef OKC_TL
    if (dbg && TG > 1 && tid == NTH / TG) dbg[34] = clock64();
#endif
    float l[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      l[e] = l_run[e];
      l[e] += __shfl_xor_sync(0xffffffffu, l[e], 4);
      l[e] += __shfl_xor_sync(0xffffffffu, l[e], 8);
      l[e] += __shfl_xor_sync(0xffffffffu, l[e], 16);
    }
    constexpr int NS = 2 * TG, XR = 68, ROWS = HS ? 8 : 16;
    const int qs = grp * 2 + sub;
    __syncthreads();
    float* const xo = reinterpret_cast<float*>(sm);
    float2* const xml = reinterpret_cast<float2*>(sm + NS * 16 * XR * 4);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = hl * 8 + 2 * c + e;
#pragma unroll
      for (int mo = 0; mo < 4; ++mo)
        *reinterpret_cast<float2*>(xo + (qs * 16 + row) * XR + 16 * mo + 2 * g) = make_float2(o[mo][e], o[mo][2 + e]);
      if (g == 0) xml[qs * 16 + row] = make_float2(m_run[e], l[e]);
    }
    __syncthreads();
#pragma unroll
    for (int it = tid; it < ROWS * 16; it += NTH) {
      const int row = (HS ? hl * 8 : 0) + (it >> 4), dq = it & 15;
      float2 ml[NS];
      float mm = -INFINITY;
#pragma unroll
      for (int k = 0; k < NS; ++k) {
        ml[k] = xml[k * 16 + row];
        mm = fmaxf(mm, ml[k].x);
      }
      float ls = 0.f;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < NS; ++k) {
        const float a = mm == -INFINITY ? 0.f : exp2f(ml[k].x - mm);
        const float4 v = *reinterpret_cast<const float4*>(xo + (k * 16 + row) * XR + 4 * dq);
        ls = fmaf(ml[k].y, a, ls);
        acc.x = fmaf(v.x, a, acc.x);
        acc.y = fmaf(v.y, a, acc.y);
        acc.z = fmaf(v.z, a, acc.z);
        acc.w = fmaf(v.w, a, acc.w);
      }
      if constexpr (FRM) {
        fr_put(row, 4 * dq, acc, mm, ls, dq == 0, (static_cast<size_t>(b) * np + split) * Hq + kvp * 16 + row);
        continue;
      }
      const size_t pb = (static_cast<size_t>(b) * np + split) * Hq + kvp * 16 + row;
      if (dq == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(mm, ls);
      st_part4(pto<PH>(p) + pb * HD + 4 * dq, acc, part_il<PH>(ls));
    }
    stamp(6);
#ifdef OKC_TL
    if (dbg && tid == 0) dbg[38] = gtimer();
#endif
    finish();
    return;
  }
  uint32_t qa[2][4];
  {
    const uint8_t* q0 = q_s + (hl * R + 16 * mt + g) * HD + 4 * c;
    const bool r8 = 16 * mt + g + 8 < R;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      qa[kk][0] = *reinterpret_cast<const uint32_t*>(q0 + 32 * kk);
      qa[kk][2] = *reinterpret_cast<const uint32_t*>(q0 + 32 * kk + 16);
      qa[kk][1] = r8 ? *reinterpret_cast<const uint32_t*>(q0 + 8 * HD + 32 * kk) : 0u;
      qa[kk][3] = r8 ? *reinterpret_cast<const uint32_t*>(q0 + 8 * HD + 32 * kk + 16) : 0u;
    }
  }
  const int lrow8 = lane & 7, lmat8 = lane >> 3;
  const int n0 = L == 1 ? 4 * sub : 0;
  constexpr int NH = L == 1 ? 1 : 2;
  float m_run[2], l_run[2], o[8][4];
  m_run[0] = m_run[1] = -INFINITY;
  l_run[0] = l_run[1] = 0.f;
#pragma unroll
  for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  stamp(4);
  constexpr bool ARML = OKC_CM_ARMLATE == 2 || (OKC_CM_ARMLATE == 1 && HS);
  static_assert(!ARML || !DG, "D64: every thread reaches the arm only when decode's tile groups are coupled");
  if (!ARML) cl_arm();
  for (int t = 0; t < nst; ++t) {
    if (t + p.lead == nst) pdl_trigger();
    pstamp(t, nst, 0);
    if (ARML && OKC_CM_ARMLATE_T == 2 && t == nst - 1) cl_arm();
    cp_wait<STAGES - 2>();
    pstamp(t, nst, 1);
    if (!DG) __syncthreads();
    else if (grp == 0) asm volatile("bar.sync 5, %0;" ::"n"(NTH / TG) : "memory");
    else asm volatile("bar.sync 6, %0;" ::"n"(NTH / TG) : "memory");
    pstamp(t, nst, 2);
    TL_STAMP(15, tid == 0 && t == 0);
      TL_TILES(t, nst);
    if (ARML && OKC_CM_ARMLATE_T != 2 && t == (OKC_CM_ARMLATE_T ? nst - 1 : 0)) cl_arm();
    issue(t + STAGES - 1, idxA, true);
    cp_commit();
#pragma unroll
    for (int i = 0; i < RPTC; ++i) idxA[i] = idxB[i];
    load_idx(t + STAGES + 1, idxB);
    pstamp(t, nst, 3);
    if (OKC_DEV_BITS && (p.variant & 1)) continue;
    const uint8_t* kst = sm + (t % STAGES) * C::STAGE_BYTES + grp * 2 * TILE_BYTES;
    const uint8_t* vst = kst + TILE_BYTES;
    const int tile_lo = CY ? pos_of(t) + (DG ? 0 : grp * T) : DG ? pos_of(t) : c_lo + t * TS + grp * T;
    float sc[WN][4];
#pragma unroll
    for (int nt = 0; nt < WN; ++nt) {
      uint32_t kb[4];
      ldsm_x4(kst + toff<SW>((n0 + nt) * 8 + lrow8, hl * 4 + lmat8), kb);
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      mma_e4m3(sc[nt], qa[0], kb[0], kb[1]);
      mma_e4m3(sc[nt], qa[1], kb[2], kb[3]);
    }
    pstamp(t, nst, 4);
    const bool need_mask = tile_lo + T > min(c_hi, seq + 1) || (p.window && tile_lo < seq + L - p.window);
    if (need_mask) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pmax = seq + row_j(h);
        const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
        for (int nt = 0; nt < WN; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = tile_lo + (n0 + nt) * 8 + 2 * c + e;
            if (pos >= c_hi || pos > pmax || pos < pmin) sc[nt][2 * h + e] = -INFINITY;
          }
      }
    }
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < WN; ++nt) mx = fmaxf(mx, fmaxf(sc[nt][2 * h], sc[nt][2 * h + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (h == 0) pstamp(t, nst, 5);
      const float m_new = fmaxf(m_run[h], mx * sl2);
      const float base = m_new == -INFINITY ? 0.f : m_new;
      const float alpha = ex2(m_run[h] - base);
      const float pbase = base - P_OFFSET;
      m_run[h] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < WN; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(fmaf(sc[nt][2 * h + e], sl2, -pbase));
          sc[nt][2 * h + e] = pv;
          ls += pv;
        }
      l_run[h] = l_run[h] * alpha + ls;
      if (h == 0) pstamp(t, nst, 6);
      if (__any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][2 * h] *= alpha;
          o[n][2 * h + 1] *= alpha;
        }
      }
    }
    pstamp(t, nst, 7);
#pragma unroll
    for (int kq = 0; kq < WN / 4; ++kq) {
      uint32_t pa[4];
      const int n = 4 * kq;
      pa[0] = e4m3x4(sc[n][0], sc[n][1], sc[n + 1][0], sc[n + 1][1]);
      pa[2] = e4m3x4(sc[n + 2][0], sc[n + 2][1], sc[n + 3][0], sc[n + 3][1]);
      if (L == 1) {
        pa[1] = pa[3] = 0u;
      } else {
        pa[1] = e4m3x4(sc[n][2], sc[n][3], sc[n + 1][2], sc[n + 1][3]);
        pa[3] = e4m3x4(sc[n + 2][2], sc[n + 2][3], sc[n + 3][2], sc[n + 3][3]);
      }
      uint32_t b0[8], b1[8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t r[4];
        ldsm_x4_trans(vst + toff<SW>((n0 + 4 * kq) * 8 + 16 * (q >> 1) + 8 * (lmat8 & 1) + lrow8,
                                     hl * 4 + 2 * (q & 1) + (lmat8 >> 1)), r);
        uint32_t* bd = (q >> 1 ? b1 : b0) + 4 * (q & 1);
        bd[0] = prmt(r[0], r[1], 0x6420);
        bd[1] = prmt(r[0], r[1], 0x7531);
        bd[2] = prmt(r[2], r[3], 0x6420);
        bd[3] = prmt(r[2], r[3], 0x7531);
      }
      if (kq == 0) pstamp(t, nst, 8);
#pragma unroll
      for (int nn = 0; nn < 8; ++nn) mma_e4m3(o[nn], pa, b0[nn], b1[nn]);
    }
    pstamp(t, nst, 9);
  }
  cp_wait<0>();
  stamp(5);
#ifdef OKC_TL
  if (dbg && TG > 1 && tid == NTH / TG) dbg[34] = clock64();
#endif
  if constexpr (L != 1 && TG > 1) __trap();
  float l[2];
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    l[h] = l_run[h];
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 1);
    l[h] += __shfl_xor_sync(0xffffffffu, l[h], 2);
  }
  if constexpr (L == 1 && TG > 1) {
    constexpr int NS = 2 * TG;
    static_assert(NS == 4, "one dim quarter per state");
    const int qs = grp * 2 + sub, row = hl * 8 + g;
    __syncthreads();
    float4* const x4 = reinterpret_cast<float4*>(sm);
    float2* const xml = reinterpret_cast<float2*>(sm + NS * 4 * 16 * 4 * 16);
#pragma unroll
    for (int q = 0; q < 4; ++q)
      x4[((qs * 4 + q) * 16 + row) * 4 + c] = make_float4(o[2 * q][0], o[2 * q + 1][0], o[2 * q][1], o[2 * q + 1][1]);
    if (c == 0) xml[qs * 16 + row] = make_float2(m_run[0], l[0]);
    __syncthreads();
    float2 ml[NS];
    float mm = -INFINITY;
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      ml[k] = xml[k * 16 + row];
      mm = fmaxf(mm, ml[k].x);
    }
    float ls = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < NS; ++k) {
      const float a = mm == -INFINITY ? 0.f : exp2f(ml[k].x - mm);
      const float4 v = x4[((k * 4 + qs) * 16 + row) * 4 + c];
      ls = fmaf(ml[k].y, a, ls);
      acc.x = fmaf(v.x, a, acc.x);
      acc.y = fmaf(v.y, a, acc.y);
      acc.z = fmaf(v.z, a, acc.z);
      acc.w = fmaf(v.w, a, acc.w);
    }
    if constexpr (CLM) {
      cl_finish(HS ? g : row, qs, acc, mm, ls);
      return;
    }
    if constexpr (FRM) {
      fr_put(HS ? g : row, 4 * c + 16 * qs, acc, mm, ls, qs == 0 && c == 0, part_base(0));
    } else {
      const size_t pb = part_base(0);
      if (qs == 0 && c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(mm, ls);
      st_part4(pto<PH>(p) + pb * HD + 4 * c + 16 * qs, acc, part_il<PH>(ls));
    }
  } else if (L == 1) {
    constexpr int NS = 2 * TG;
    const int qs = grp * 2 + sub;
    __syncthreads();
    float* xm = reinterpret_cast<float*>(sm) + (hl * 8 + g) * (NS - 1) * 66;
    if (qs > 0) {
      float* xq = xm + (qs - 1) * 66;
      if (c == 0) {
        xq[0] = m_run[0];
        xq[1] = l[0];
      }
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        xq[2 + 16 * c + n] = o[n][0];
        xq[2 + 16 * c + 8 + n] = o[n][1];
      }
    }
    __syncthreads();
    if (qs == 0) {
      float mm = m_run[0];
#pragma unroll
      for (int k = 0; k < NS - 1; ++k) mm = fmaxf(mm, xm[k * 66]);
      const float a1 = mm == -INFINITY ? 0.f : exp2f(m_run[0] - mm);
      l[0] *= a1;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        o[n][0] *= a1;
        o[n][1] *= a1;
      }
#pragma unroll
      for (int k = 0; k < NS - 1; ++k) {
        const float* xq = xm + k * 66;
        const float a2 = mm == -INFINITY ? 0.f : exp2f(xq[0] - mm);
        l[0] = fmaf(xq[1], a2, l[0]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o[n][0] = fmaf(xq[2 + 16 * c + n], a2, o[n][0]);
          o[n][1] = fmaf(xq[2 + 16 * c + 8 + n], a2, o[n][1]);
        }
      }
      m_run[0] = mm;
    }
  }
  if (!(L == 1 && TG > 1) && sub == 0 && grp == 0) {
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      if constexpr (FRM) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
          fr_put(row_j(h) * 16 + hl * 8 + g, 16 * q + 4 * c, make_float4(o[2 * q][2 * h], o[2 * q + 1][2 * h],
                 o[2 * q][2 * h + 1], o[2 * q + 1][2 * h + 1]), m_run[h], l[h], q == 0 && c == 0,
                 part_base(row_j(h)));
        continue;
      }
      const size_t pb = part_base(row_j(h));
      if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(m_run[h], l[h]);
      part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
      const float il = part_il<PH>(l[h]);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_part4(dst + 16 * q, make_float4(o[2 * q][2 * h], o[2 * q + 1][2 * h], o[2 * q][2 * h + 1],
                                           o[2 * q + 1][2 * h + 1]), il);
    }
  }
  stamp(6);
#ifdef OKC_TL
  if (dbg && tid == 0) dbg[38] = gtimer();
#endif
  finish();
}
#ifndef OKC_WS_PREG4
#define OKC_WS_PREG4 56
#endif
template <int STAGES, bool SK = false, int NC = 2>
struct WsCfg {
#ifdef OKC_SK_QSMEM
  static constexpr bool QREG = false;
#else
  static constexpr bool QREG = SK && NC == 2;
#endif
  static constexpr int L = 8, R = 64, NTH = 128 * (1 + NC);
  static constexpr int STAGE_BYTES = 2 * TILE_BYTES;
  static constexpr int VT_STEP = 9 * 256, VT_BUF = 2 * 2 * VT_STEP;
  static constexpr int VT_OFF = STAGES * STAGE_BYTES;
#ifdef OKC_WS_NVT
  static constexpr int NVT = OKC_WS_NVT;
#else
  static constexpr int NVT = SK && !QREG ? 8 : 9;
#endif
  static constexpr int QSETS = SK && !QREG ? 2 : 1;
  static constexpr int Q_OFF = VT_OFF + NVT * VT_BUF;
  static constexpr int NEWK_OFF = Q_OFF + QSETS * 2 * R * HD;
  static constexpr int NEWV_OFF = NEWK_OFF + L * ROWB;
  static constexpr int CS_OFF = NEWV_OFF + L * ROWB;
  static constexpr int PLAN_OFF = CS_OFF + L * 32 * 8;
  static constexpr int IDX_OFF = PLAN_OFF + 128;
  static constexpr int BAR_OFF = IDX_OFF + 2 * STAGES * T * 4;
  static constexpr int TL_OFF = BAR_OFF + (3 * STAGES + NVT) * 8;
#if defined(OKC_TL) && !defined(OKC_PHASES)
  static constexpr int SMEM = TL_OFF + 24 * 8;
#else
  static constexpr int SMEM = TL_OFF;
#endif
  static constexpr int PREG = NC == 4 ? OKC_WS_PREG4 : 56, CREG = NC == 2 ? 224 : 104;
  static_assert(NC == 2 ? PREG + 2 * CREG == 3 * 168 : PREG + 4 * CREG <= 5 * 96, "setmaxnreg budget");
  static_assert(SMEM + SMEM_ALIGN <= 227 * 1024, "shared memory");
};
#ifndef OKC_WS_EARLYDEC
#define OKC_WS_EARLYDEC 1
#endif
#ifndef OKC_WS_NOREG
#define OKC_WS_NOREG 0
#endif
template <int STAGES, bool SK, int NC = 2>
__global__ void __launch_bounds__(128 * (1 + NC), 1) attn_verify_ws(const Params p) {
#if OKC_WGMMA
  using C = WsCfg<STAGES, SK, NC>;
  constexpr bool PH = OKC_F16R;
  constexpr bool MRG = NC == 4 && OKC_NC4MERGE;
  constexpr int PS = NC == 4 && !MRG ? 2 : 1;
  constexpr int L = C::L, R = C::R, NTH = C::NTH;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) &
                                           (SMEM_ALIGN - 1))) & (SMEM_ALIGN - 1));
  uint8_t* vt = sm + C::VT_OFF;
  uint8_t* q_s = sm + C::Q_OFF;
  uint8_t* newk = sm + C::NEWK_OFF;
  uint8_t* newv = sm + C::NEWV_OFF;
  float2* cs = reinterpret_cast<float2*>(sm + C::CS_OFF);
  const uint32_t sms = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(sm + C::BAR_OFF));
  auto full_bar = [&](int s) { return bar + 8 * s; };
  auto raw_bar = [&](int s) { return bar + 8 * (STAGES + s); };
  auto empty_bar = [&](int s) { return bar + 8 * (2 * STAGES + s); };
  auto vt_empty_bar = [&](int j) { return bar + 8 * (3 * STAGES + j); };
  auto stg = [](int t) { return static_cast<int>(static_cast<unsigned>(t) % STAGES); };
  auto par = [](int t) { return (static_cast<unsigned>(t) / STAGES) & 1; };
  auto vbuf = [](int t) { return static_cast<int>(static_cast<unsigned>(t) % C::NVT); };
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int wg = warp >> 2;
  const int g = lane >> 2, c = lane & 3;
  if (threadIdx.x == 0) {
    CTA_REC(0, 0);
    CTA_REC(0, 1);
  }
  if (p.variant & 1024) pdl_wait();
  if (threadIdx.x == 0) CTA_REC(0, 2);
  pdl_trigger();
  const DbgRow dbg{p};
  auto stamp = [&](int k) {
    if (dbg && tid == 0) dbg[k] = clock64();
  };
  if (dbg && tid == 0) dbg[7] = gtimer();
  stamp(0);
#if defined(OKC_TL) && !defined(OKC_PHASES)
  unsigned long long* const tls = reinterpret_cast<unsigned long long*>(sm + C::TL_OFF);
  if (tid < 24) tls[tid] = 0;
#define WS_STAMP(k, cond) \
  do {                    \
    if (cond) tls[k] = clock64(); \
  } while (0)
#define WS_PSTAMP(k) WS_STAMP(k, tid == 0)
#define WS_END()                                                                                     \
  do {                                                                                               \
    if (dbg && lane == 0) atomicMax(&dbg[39], (gtimer() & ~31ull) | static_cast<unsigned long long>(warp)); \
  } while (0)
#else
#define WS_STAMP(k, cond) TL_STAMP(k, cond)
#define WS_PSTAMP(k) stamp(k)
#define WS_END() ((void)0)
#endif
  if (tid == 0) {
    const int cwarps = NC == 2 && (p.variant & 256) ? 4 : 8;
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbar_init(full_bar(s), 64);
      mbar_init(raw_bar(s), 64);
      mbar_init(empty_bar(s), cwarps);
    }
#pragma unroll
    for (int j = 0; j < C::NVT; ++j) mbar_init(vt_empty_bar(j), cwarps);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int Hq = p.Hq, Hkv = p.Hkv, W = p.qkv_stride > 0 ? p.qkv_stride : (2 * Hq + 2 * Hkv) * HD;
  const int np = p.nsplit;
#define NS (MRG ? np + 1 : PS * np)
  int b, kvp, split, nsu, n0 = 0, b0 = 0, kvp0 = 0, nsu0 = 0, nseg = 1, seq, c_lo, c_hi;
  if (gridDim.y == 1 && gridDim.z == 1 && !(p.variant & 268435456)) {
    int* plan = reinterpret_cast<int*>(sm + C::PLAN_OFF);
    if (warp == 0) {
      const int kvps = Hkv / 2, U = p.B * kvps, G = gridDim.x, cta = blockIdx.x;
      const int ub = lane / kvps, ukvp = lane - ub * kvps;
      int tiles = 0, sq = 0, lo_l = 0;
      if (lane < U) {
        sq = p.seq_lens[ub];
        lo_l = p.window ? max(0, sq + 1 - p.window) : 0;
        tiles = (sq + L - lo_l + T - 1) / T;
      }
      WS_STAMP(10, lane == 0 && tiles >= 0);
      bool stream = false;
      if constexpr (SK) {
        stream = !p.window && !(p.variant & 4096);
        if (stream) {
          const int P = (tiles + 1) >> 1, V = lane < U ? P + ((p.variant >> 20) & 255) : 0;
          const int Vtot = __reduce_add_sync(0xffffffffu, V);
#if OKC_WS_RCP
          const float rG = 1.f / static_cast<float>(G), rV = 1.f / static_cast<float>(Vtot);
          auto div_r = [](unsigned n, unsigned d, float r) {
            const unsigned q = static_cast<unsigned>(static_cast<float>(n) * r);
            const int e = static_cast<int>(n - q * d);
            return q + (e >= static_cast<int>(d) ? 1u : 0u) - (e < 0 ? 1u : 0u);
          };
          const int share = static_cast<int>(div_r(Vtot + G - 1, G, rG));
          stream = Vtot <= (1 << 20) && G < 512 && __all_sync(0xffffffffu, lane >= U || P >= share + 3);
          auto cta_of = [&](int x) {
            return static_cast<int>(div_r(static_cast<unsigned>(x + 1) * G - 1, Vtot, rV));
          };
#else
          const int share = (Vtot + G - 1) / G;
          stream = static_cast<unsigned>(Vtot) <= 0xffffffffu / (G + 1) &&
                   __all_sync(0xffffffffu, lane >= U || P >= share + 3);
          auto cta_of = [&](int x) {
            return static_cast<int>((static_cast<unsigned>(x + 1) * G - 1) / static_cast<unsigned>(Vtot));
          };
#endif
          int Ri = P, Vi = V, Ptot = 0, cf = 0, cl = 0;
          if (stream) {
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
              const int a = __shfl_up_sync(0xffffffffu, Ri, o), v = __shfl_up_sync(0xffffffffu, Vi, o);
              if (lane >= o) {
                Ri += a;
                Vi += v;
              }
            }
            Ptot = __shfl_sync(0xffffffffu, Ri, 31);
            cf = cta_of(Vi - V);
            cl = cta_of(Vi - 1 - (V - P));
            stream = __all_sync(0xffffffffu, lane >= U || cl - cf < np);
          }
          const int Re = Ri - P, Ve = Vi - V;
          if (stream) {
            auto locate = [&](int x, int& r, int& ru) {
              const unsigned own = __ballot_sync(0xffffffffu, lane < U && x >= Ve && x < Vi);
              const int A = own ? __ffs(own) - 1 : 0;
              const int o = x - __shfl_sync(0xffffffffu, Ve, A), PA = __shfl_sync(0xffffffffu, P, A);
              const int f = o < PA - 1 ? o : o == PA - 1 ? PA - 2 : PA;
              r = own ? __shfl_sync(0xffffffffu, Re, A) + f : Ptot;
              ru = own ? (f == PA ? A + 1 : A) : U;
            };
            auto even_head = [&](int rp_u, int r, int ru) {
              const int RB = __shfl_sync(0xffffffffu, Re, ru & 31), PB = __shfl_sync(0xffffffffu, P, ru & 31);
              const int o = r - RB;
              return ru < U && rp_u < ru && o > 0 && (o & 1) ? (o + 1 <= PB - 2 ? r + 1 : r - 1) : r;
            };
            int r0, u0, r1, u1, r2, u2;
#if OKC_WS_RCP
            locate(static_cast<int>(div_r(static_cast<unsigned>(max(cta - 1, 0)) * Vtot, G, rG)), r0, u0);
            locate(static_cast<int>(div_r(static_cast<unsigned>(cta) * Vtot, G, rG)), r1, u1);
            locate(static_cast<int>(div_r(static_cast<unsigned>(cta + 1) * Vtot, G, rG)), r2, u2);
#else
            locate(static_cast<int>(static_cast<unsigned>(max(cta - 1, 0)) * Vtot / G), r0, u0);
            locate(static_cast<int>(static_cast<unsigned>(cta) * Vtot / G), r1, u1);
            locate(static_cast<int>(static_cast<unsigned>(cta + 1) * Vtot / G), r2, u2);
#endif
            const int rs = cta > 0 ? even_head(u0, r1, u1) : 0;
            const int re = even_head(u1, r2, u2);
            const unsigned om = __ballot_sync(0xffffffffu, lane < U && Re < re && Re + P > rs);
            if (lane == 0) plan[0] = __popc(om);
            if (om) {
              const int lo_u = __ffs(om) - 1, hi_u = 31 - __clz(om);
              if (lane == lo_u) {
                const int ta = 2 * (rs - Re), tb = min(tiles, 2 * (min(re, Re + P) - Re));
                plan[1] = ub;
                plan[10] = ukvp;
                plan[2] = cta - cf;
                plan[3] = cl - cf + 1;
                plan[12] = lo_l + ta * T;
                plan[13] = min(sq + L, lo_l + tb * T);
                plan[9] = sq;
              }
              if (hi_u != lo_u && lane == hi_u) {
                plan[6] = ub;
                plan[11] = ukvp;
                plan[7] = cl - cf + 1;
                plan[8] = 2 * (re - Re);
              }
            }
          }
        }
      }
      if (!stream) {
        const int total = __reduce_add_sync(0xffffffffu, tiles), tmax = __reduce_max_sync(0xffffffffu, tiles);
        int wlo = max(1, (total + G - 1) / G), whi = max(wlo, (tmax + G / U - 1) / (G / U));
        while (wlo < whi) {
          const int mid = (wlo + whi) >> 1;
          const int sum = __reduce_add_sync(0xffffffffu, lane < U ? min(np, (tiles + mid - 1) / mid) : 0);
          if (sum <= G) whi = mid;
          else wlo = mid + 1;
        }
        const int n = lane < U ? min(np, (tiles + wlo - 1) / wlo) : 0;
        const int chunk = ((sq + L - lo_l + max(n, 1) - 1) / max(n, 1) + T - 1) / T * T;
        int incl = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, incl, o);
          if (lane >= o) incl += v;
        }
        const int excl = incl - n;
        const unsigned own = __ballot_sync(0xffffffffu, n > 0 && cta >= excl && cta < incl);
        if (lane == 0) plan[0] = own ? 1 : 0;
        if (own && lane == __ffs(own) - 1) {
          const int cl0 = lo_l + (cta - excl) * chunk;
          plan[1] = ub;
          plan[10] = ukvp;
          plan[2] = cta - excl;
          plan[3] = n;
          plan[12] = cl0;
          plan[13] = min(sq + L, cl0 + chunk);
          plan[9] = sq;
        }
      }
    }
    WS_STAMP(11, tid == 0);
#ifdef OKC_ABL_PLAND
    if (warp == 0) {
      const unsigned long long t0_ = clock64();
      while (clock64() - t0_ < OKC_ABL_PLAND) {}
    }
#endif
    __syncthreads();
    WS_STAMP(12, tid == 0);
    nseg = plan[0];
    if (nseg == 0) {
      WS_END();
      return;
    }
    seq = plan[9];
    b = plan[1];
    kvp = plan[10];
    split = plan[2];
    nsu = plan[3];
    c_lo = plan[12];
    c_hi = plan[13];
    if (SK && nseg == 2) {
      b0 = plan[6];
      kvp0 = plan[11];
      nsu0 = plan[7];
      n0 = plan[8];
    }
  } else {
    split = blockIdx.x;
    b = blockIdx.y;
    kvp = blockIdx.z;
    nsu = np;
    seq = p.seq_lens[b];
    const int hi = seq + L, lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int chunk = ((hi - lo + nsu - 1) / nsu + T - 1) / T * T;
    c_lo = lo + split * chunk;
    c_hi = min(hi, c_lo + chunk);
  }
  auto fill_empty = [&](int i0, int n) {
#pragma unroll 1
    for (int k = 0; k < (SK ? nseg : 1); ++k) {
      const int fn = k ? nsu0 : nsu;
      if (fn >= np) continue;
      const int fb = k ? b0 : b, fkvp = k ? kvp0 : kvp, fsl = k ? 0 : split;
      const int rows = PS * (np - fn) * L, per = (rows + fn - 1) / fn, r0 = fsl * per, r1 = min(rows, r0 + per);
      for (int i = r0 * 16 * (HD / 4) + i0; i < r1 * 16 * (HD / 4); i += n) {
        const int rr = i / (16 * (HD / 4)), w = i % (16 * (HD / 4));
        const size_t pb = ((static_cast<size_t>(fb) * NS + PS * fn) * L + rr) * Hq + fkvp * 16;
        st_part4(pto<PH>(p) + pb * HD + 4 * w, make_float4(0.f, 0.f, 0.f, 0.f), 0.f);
        if (w < 16) reinterpret_cast<float2*>(p.part_ml)[pb + w] = make_float2(-INFINITY, 0.f);
      }
    }
  };
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const float ifr = p.rope ? __ldg(p.inv_freq + (tid & 31)) : 0.f;
  const int ntiles = n0 + (c_lo < c_hi ? (c_hi - c_lo + T - 1) / T : 0);
  const int c_old = min(c_hi, seq);
  int* const sgi = reinterpret_cast<int*>(sm + C::PLAN_OFF) + 16;
  if (SK && n0 && tid == 0) {
    sgi[0] = c_lo - n0 * T;
    sgi[1] = c_old;
    sgi[2] = c_hi;
    sgi[3] = seq;
    sgi[4] = kvp * ROWB;
    sgi[5] = b;
    sgi[6] = c_lo;
    sgi[7] = b0 * NS * L * Hq + kvp0 * 16;
  }
#if defined(OKC_TL) && !defined(OKC_PHASES)
  WS_STAMP(1, tid == 0 && ntiles >= 0);
  auto wsflush = [&]() {
    if (!dbg) return;
    unsigned long long* const row = &dbg[0];
    if (lane >= 1 && lane < 24 && (lane <= 4 || lane >= 10) && lane != 13 && tls[lane]) row[lane] = tls[lane];
    if (lane == 0) {
      row[32] = b * (Hkv / 2) + kvp;
      row[33] = split;
      row[34] = nsu;
      row[35] = ntiles;
      row[24] = n0;
      row[27] = b0 * (Hkv / 2) + kvp0;
      unsigned smid;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      row[28] = smid;
    }
  };
#else
  if (dbg && tid == 0 && ntiles >= 0) dbg[1] = clock64();
  if (dbg && tid == 0) {
    dbg[32] = b * (Hkv / 2) + kvp;
    dbg[33] = split;
    dbg[34] = nsu;
    dbg[35] = ntiles;
#ifndef OKC_PHASES
    dbg[24] = n0;
    dbg[27] = b0 * (Hkv / 2) + kvp0;
#endif
#ifdef OKC_TL
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[28] = smid;
#endif
  }
  auto wsflush = []() {};
#endif
  auto part_base = [&](int j, int hl, int e = 0) {
    return ((static_cast<size_t>(b) * NS + PS * split + (PS == 2 ? e : 0)) * L + j) * Hq + kvp * 16 + hl * 8 + g;
  };
  if (ntiles == 0) {
    if (wg > 0 && (!MRG || wg <= 2 || split == 0)) {
      const int mt = warp & 3;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        size_t pb = NC == 2 ? part_base(2 * mt + h, wg - 1) : part_base(2 * mt + h, (wg - 1) & 1, (wg - 1) >> 1);
        if (MRG && wg > 2) pb += static_cast<size_t>(np) * L * Hq;
        if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(-INFINITY, 0.f);
        part_tt<PH>* dst = pto<PH>(p) + pb * HD + 16 * c;
#pragma unroll
        for (int q = 0; q < 4; ++q) st_part4(dst + 4 * q, make_float4(0.f, 0.f, 0.f, 0.f), 0.f);
      }
    }
    fill_empty(tid, NTH);
    WS_END();
    return;
  }
  constexpr int PR = 8;
  const int ltid = tid & 63, ch = ltid & 7, rb = ltid >> 3;
  const bool loader = warp < 2;
  const int* pt = p.page_table + static_cast<size_t>(b) * p.max_pages;
  const int rowstride = Hkv * HD;
  int lc_lo = n0 ? 0 : c_lo, lc_old = n0 ? n0 * T : c_old, lc_hi = n0 ? n0 * T : c_hi;
  const uint8_t* kc = p.k_cache + (n0 ? kvp0 : kvp) * ROWB + ch * 16;
  const uint8_t* vc = p.v_cache + (n0 ? kvp0 : kvp) * ROWB + ch * 16;
  const int soff0 = toff<true>(rb, ch);
  const int frow = ((ltid & 31) >> 2) * 8 + (ltid >> 5) * 4 + (ltid & 3);
  const uint32_t fdst = sms + C::IDX_OFF + 4 * ((frow & 7) * 8 + (frow >> 3));
  const int* fsrc = (n0 ? p.page_table + static_cast<size_t>(b0) * p.max_pages : pt) + lc_lo + frow;
  int fpos = lc_lo + frow, fold = lc_old, fk = 0;
  auto fetch_switch = [&]() {
    fsrc = pt + c_lo + frow;
    fpos = c_lo + frow;
    fold = c_old;
  };
  auto issue_switch = [&]() {
    lc_lo = sgi[0];
    lc_old = sgi[1];
    lc_hi = sgi[2];
    kc = p.k_cache + sgi[4] + ch * 16;
    vc = p.v_cache + sgi[4] + ch * 16;
  };
  auto fetch_next = [&](bool chk) {
    if (SK && chk && fk == n0 && n0) fetch_switch();
    const bool cached = fpos < fold;
    cp_async4sz(fdst + (static_cast<unsigned>(fk) % (2 * STAGES)) * T * 4, cached ? fsrc : pt, cached ? 4 : 0);
    fsrc += T;
    fpos += T;
    ++fk;
  };
  auto issue = [&](int t, bool fill_new, bool chk) {
    if (SK && chk && t == n0 && n0) issue_switch();
    uint8_t* kst = sm + stg(t) * C::STAGE_BYTES;
    uint8_t* vst = kst + TILE_BYTES;
    const uint32_t kss = sms + stg(t) * C::STAGE_BYTES + soff0;
    const uint32_t is4 = sms + C::IDX_OFF + 4 * ((static_cast<unsigned>(t) % (2 * STAGES)) * T + rb * 8);
#if OKC_ABL_NOGATHER
    if (lc_lo + (t + 1) * T <= lc_old) return false;
#endif
    static_assert(PR == 8, "loader rows per thread");
    int is[8];
    asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(is[0]), "=r"(is[1]), "=r"(is[2]), "=r"(is[3]) : "r"(is4) : "memory");
    asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(is[4]), "=r"(is[5]), "=r"(is[6]), "=r"(is[7]) : "r"(is4 + 16) : "memory");
    if (lc_lo + (t + 1) * T <= lc_old) {
#pragma unroll
      for (int i = 0; i < PR; ++i) {
#if OKC_ABL_ZFILL
        const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(kst + soff0 + 8 * i * ROWB));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk), "l"(row_ptr(kc, is[i], rowstride)),
                     "n"(OKC_ABL_ZFILL == 2 ? 16 : 0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sk + TILE_BYTES), "l"(row_ptr(vc, is[i], rowstride)),
                     "n"(OKC_ABL_ZFILL == 3 ? 16 : 0));
#else
        cp_async16s(kss + 8 * i * ROWB, row_ptr(kc, is[i], rowstride));
        cp_async16s(kss + TILE_BYTES + 8 * i * ROWB, row_ptr(vc, is[i], rowstride));
#endif
      }
      return false;
    }
#pragma unroll
    for (int i = 0; i < PR; ++i) {
      const int pos = lc_lo + t * T + rb + 8 * i, off = soff0 + 8 * i * ROWB;
      if (pos < lc_old) {
        const int idx = is[i];
        cp_async16s(kss + 8 * i * ROWB, row_ptr(kc, idx, rowstride));
        cp_async16s(kss + TILE_BYTES + 8 * i * ROWB, row_ptr(vc, idx, rowstride));
      } else if (pos >= lc_hi) {
        *reinterpret_cast<uint4*>(kst + off) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(vst + off) = make_uint4(0, 0, 0, 0);
      } else if (fill_new) {
        *reinterpret_cast<uint4*>(kst + off) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
        *reinterpret_cast<uint4*>(vst + off) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
      }
    }
    return true;
  };
  auto arrive_raw = [&](int t, bool direct) {
    if (direct) {
      asm volatile("cp.async.wait_all;" ::: "memory");
      fence_proxy_async();
      mbar_arrive(raw_bar(stg(t)));
    } else {
      cp_async_arrive(raw_bar(stg(t)));
    }
  };
  const int npre_dev = static_cast<int>(static_cast<unsigned>(p.variant) >> 28);
  const int npre = min(npre_dev ? npre_dev : STAGES / 2, ntiles);
  const int t_new = c_old < c_hi ? n0 + (c_old - c_lo) / T : ntiles;
  if (wg == 0 && loader) {
#pragma unroll 8
    for (int k = 0; k < (OKC_WS_IDX2 ? STAGES / 2 : 2 * STAGES); ++k) fetch_next(true);
    cp_commit();
    WS_STAMP(17, tid == 0);
  }
  constexpr bool ED = OKC_WS_EARLYDEC && NC == 4;
  constexpr int NTHU = ED ? NTH - 128 : NTH;
  const int utid = ED ? tid - 128 : tid;
  constexpr int PU = 80 * L, PUX = SK ? 144 * L : PU, UPT = (PUX + NTHU - 1) / NTHU;
  const int pulim = n0 ? PUX : PU;
  uint4 xr[UPT][2];
  int64_t cloc[UPT];
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = utid + k * NTHU;
    const bool allq0 = SK && k * NTHU >= PU;
    const bool q0 = allq0 || (SK && (k + 1) * NTHU > PU && u >= PU);
    const int r = (q0 ? u - PU : u) >> 2;
    const bool pq = q0 || r < 16 * L, pk = !pq && r < 18 * L;
    const int pj = pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = pq ? r & 15 : r & 1;
    const int bb = q0 ? b0 : b, kp = q0 ? kvp0 : kvp;
    cloc[k] = 0;
    if (allq0 && !n0) continue;
    if (u < pulim && !(ED && wg == 0)) {
#if OKC_ABL_NOPRO
      xr[k][0] = xr[k][1] = make_uint4(0, 0, 0, 0);
#else
      const uint4* src = reinterpret_cast<const uint4*>(
          p.qkv + static_cast<size_t>(bb * L + pj) * W +
          (pq ? (kp * 16 + ph) * HD : (pk ? Hq : Hq + Hkv) * HD + (kp * 2 + ph) * HD)) + 2 * (u & 3);
      xr[k][0] = __ldcg(src);
      xr[k][1] = __ldcg(src + 1);
      if (!pq) cloc[k] = __ldg(p.cache_loc + b * L + pj);
#endif
    }
  }
#if defined(OKC_TL) && !defined(OKC_PHASES)
  if (tid == 128) {
    uint32_t d = xr[0][0].x;
    asm volatile("mov.b32 %0, %0;" : "+r"(d));
    tls[18] = clock64() + (d == 0x7f7f7f7fu);
  }
#endif
  auto loaders_start = [&]() {
    cp_wait<0>();
    WS_STAMP(14, tid == 0);
    asm volatile("bar.sync 3, 64;" ::: "memory");
    WS_STAMP(15, tid == 0);
#pragma unroll 1
    for (int t = 0; t < npre; ++t) {
      const bool direct = issue(t, false, true);
      if (t < t_new) arrive_raw(t, direct);
#if OKC_WS_IDX2
      if (t == 0) {
#pragma unroll
        for (int k = STAGES / 2; k < 2 * STAGES; ++k) fetch_next(true);
        cp_commit();
      }
#endif
    }
#if OKC_WS_IDX2
    if (npre == STAGES / 2 && t_new >= npre) cp_wait<STAGES / 2 - 1>();
    else asm volatile("cp.async.wait_all;" ::: "memory");
#endif
    WS_STAMP(16, tid == 0);
  };
  auto producer_roles = [&]() {
    if (loader) {
#pragma unroll 1
      for (int t = t_new; t < npre; ++t) {
        uint8_t* kst = sm + t * C::STAGE_BYTES;
        uint8_t* vst = kst + TILE_BYTES;
#pragma unroll
        for (int i = 0; i < PR; ++i) {
          const int pos = lc_lo + t * T + rb + 8 * i;
          if (pos >= lc_old && pos < lc_hi) {
            *reinterpret_cast<uint4*>(kst + soff0 + 8 * i * ROWB) = *reinterpret_cast<const uint4*>(newk + (pos - seq) * ROWB + ch * 16);
            *reinterpret_cast<uint4*>(vst + soff0 + 8 * i * ROWB) = *reinterpret_cast<const uint4*>(newv + (pos - seq) * ROWB + ch * 16);
          }
        }
        arrive_raw(t, true);
      }
#ifdef OKC_PHASES
      long long l_empty = 0, l_idx = 0, l0, l1;
#endif
      int tsw = ntiles;
      if (SK && n0) {
        const int tf = n0 - 2 * STAGES + npre;
        tsw = tf >= npre ? tf : n0 >= npre ? n0 : ntiles;
      }
      for (int t = npre; t < ntiles; ++t) {
        const int s = stg(t);
        if (SK && __builtin_expect(t == tsw, 0)) {
          if (fk == n0) fetch_switch();
          if (t == n0) issue_switch();
          tsw = t < n0 ? n0 : ntiles;
        }
        fetch_next(false);
        cp_commit();
#ifdef OKC_PHASES
        l0 = clock64();
#endif
        mbar_wait(empty_bar(s), par(t) ^ 1);
#ifdef OKC_PHASES
        l1 = clock64();
        l_empty += l1 - l0;
#endif
        cp_wait<STAGES - 1>();
        __syncwarp();
#ifdef OKC_PHASES
        l_idx += clock64() - l1;
#endif
        arrive_raw(t, issue(t, true, false));
      }
      fill_empty(ltid, 64);
      TL_STAMP(13, tid == 0);
      cp_wait<0>();
#if defined(OKC_TL) && !defined(OKC_PHASES)
      if (dbg && tid == 0) dbg[36] = gtimer();
#endif
#ifdef OKC_PHASES
      if (dbg && tid == 0) {
        dbg[36] = l_empty;
        dbg[37] = l_idx;
        dbg[39] = ntiles - npre;
      }
#endif
    } else {
      const int xh = warp & 1, lrow = lane & 7, lmat = lane >> 3;
      int xl_off[2];
#pragma unroll
      for (int cbp = 0; cbp < 2; ++cbp)
        xl_off[cbp] = TILE_BYTES + toff<true>(8 * (lmat & 1) + lrow, xh * 4 + 2 * cbp + (lmat >> 1));
      const uint32_t xs0 = static_cast<uint32_t>(__cvta_generic_to_shared(sm + xl_off[0]));
      const uint32_t xs1 = static_cast<uint32_t>(__cvta_generic_to_shared(sm + xl_off[1]));
      const uint32_t xds =
          static_cast<uint32_t>(__cvta_generic_to_shared(vt + xh * 2 * C::VT_STEP + lrow * 16 + lmat * 256));
#ifdef OKC_PHASES
      long long w_raw = 0, w_vt = 0, w_x = 0, c0 = clock64(), c1;
#define XSTAMP(acc) (c1 = clock64(), acc += c1 - c0, c0 = c1)
#else
#define XSTAMP(acc) ((void)0)
#endif
      for (int t = 0; t < ntiles; ++t) {
        const int s = stg(t);
        mbar_wait(raw_bar(s), par(t));
        WS_STAMP(19, tid == 64 && t == 0);
        WS_STAMP(22, tid == 96 && t == 0);
        XSTAMP(w_raw);
        if (t >= C::NVT) mbar_wait(vt_empty_bar(vbuf(t)), ((static_cast<unsigned>(t) / C::NVT) & 1) ^ 1);
        XSTAMP(w_vt);
#if !OKC_ABL_NOTRANS
        uint32_t r[8][4];
        const uint32_t vs0 = xs0 + s * C::STAGE_BYTES, vs1 = xs1 + s * C::STAGE_BYTES;
        const uint32_t dst = xds + vbuf(t) * C::VT_BUF;
#pragma unroll
        for (int k = 0; k < 8; ++k) ldsm_x4_trans_s((k & 1 ? vs1 : vs0) + 16 * (k >> 1) * ROWB, r[k]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int mt = k >> 1;
          stsm_x4_s(dst + (mt >> 1) * C::VT_STEP + (mt & 1) * 128 + (k & 1) * 1024, prmt(r[k][0], r[k][1], 0x6420),
                    prmt(r[k][0], r[k][1], 0x7531), prmt(r[k][2], r[k][3], 0x6420), prmt(r[k][2], r[k][3], 0x7531));
        }
#endif
        fence_proxy_async();
        mbar_arrive(full_bar(s));
        WS_STAMP(20, tid == 64 && t == 0);
        XSTAMP(w_x);
      }
#undef XSTAMP
#if defined(OKC_TL) && !defined(OKC_PHASES)
      if (dbg && tid == 64) dbg[37] = gtimer();
#endif
#ifdef OKC_PHASES
      if (dbg && tid == 64) {
        dbg[8] = w_x;
        dbg[30] = w_raw;
        dbg[31] = w_vt;
        dbg[9] = ntiles;
      }
#endif
    }
  };
  if constexpr (ED) {
    if (wg == 0) {
      setmaxnreg_dec<C::PREG>();
      WS_STAMP(23, tid == 64);
      if (loader) loaders_start();
      asm volatile("bar.sync 0;" ::: "memory");
      asm volatile("bar.sync 0;" ::: "memory");
      WS_PSTAMP(3);
      producer_roles();
      WS_END();
      return;
    }
    if constexpr (OKC_WS_EARLYDEC == 2) {
      setmaxnreg_inc<C::CREG>();
      WS_STAMP(21, tid == 128);
    }
  } else if (wg == 0 && loader) {
    loaders_start();
  }
#if OKC_WS_ZF
  if constexpr (NC == 4) {
    for (int i = utid; i < C::NVT * C::VT_BUF / C::VT_STEP * 16; i += NTHU) {
      const uint32_t w = (i & 7) == 0 ? 0x38383838u : 0u;
      *reinterpret_cast<uint4*>(vt + (i >> 4) * C::VT_STEP + 8 * 256 + (i & 15) * 16) = make_uint4(w, w, w, w);
    }
  } else
#endif
  for (int i = utid; i < C::NVT * C::VT_BUF / 16; i += NTHU) {
    const int off = (i * 16) % C::VT_STEP;
    const uint32_t w = (off == 8 * 256 || off == 8 * 256 + 128) ? 0x38383838u : 0u;
    *reinterpret_cast<uint4*>(vt + i * 16) = make_uint4(w, w, w, w);
  }
  WS_PSTAMP(2);
  if (p.rope) {
    for (int i = utid; i < L * 32; i += NTHU) {
      float s, co;
      rope_sincos(static_cast<float>(seq + (i >> 5)) * ifr, &s, &co);
      cs[i] = make_float2(co, s);
    }
  }
  __syncthreads();
  const float rks = 1.f / ks, rvs = 1.f / vs;
  const int qs1 = n0 && !C::QREG ? 2 * R * HD : 0;
  auto qstage = [&](int o) { return vt + (C::NVT - 1) * C::VT_BUF + (o >> 11) * C::VT_STEP + (o & 2047); };
#pragma unroll
  for (int k = 0; k < UPT; ++k) {
    const int u = utid + k * NTHU, qq = u & 3;
    const bool allq = (k + 1) * NTHU <= 64 * L;
    const bool allq0 = SK && k * NTHU >= PU;
    const bool q0 = allq0 || (SK && (k + 1) * NTHU > PU && u >= PU);
    if (allq0 && !n0) continue;
    const int r = (q0 ? u - PU : u) >> 2;
    const bool pq = allq || q0 || r < 16 * L, pk = !pq && r < 18 * L, live = allq || u < (q0 ? pulim : PU);
    const int j = pq ? r >> 4 : (r - (pk ? 16 * L : 18 * L)) >> 1;
    const int ph = pq ? r & 15 : r & 1;
    const uint4 w = prologue_unit_l(p.rope, p.variant & VAR_SCALED, xr[k], pq || pk, p.rope && !q0 && (pq || pk) && live,
                                    pq ? 1.f : pk ? rks : rvs, cs + j * 32 + 8 * qq);
    if (live) {
      if (pq) {
        const int ql = ph, rr = j * 8 + (ql & 7);
        const int o = (ql >> 3) * R * HD + (rr >> 3) * 512 + (rr & 7) * 16 + qq * 128;
        *reinterpret_cast<uint4*>(C::QREG && n0 && !q0 ? qstage(o) : q_s + (q0 ? 0 : qs1) + o) = w;
      } else {
        const int h = ph;
        *reinterpret_cast<uint4*>((pk ? newk : newv) + j * ROWB + h * HD + qq * 16) = w;
        const int pos = seq + j;
        if (pos >= c_lo && pos < c_hi)
          *reinterpret_cast<uint4*>((pk ? p.k_cache : p.v_cache) + cloc[k] * rowstride + (kvp * 2 + h) * HD +
                                    qq * 16) = w;
      }
    }
  }
  fence_proxy_async();
  __syncthreads();
  WS_PSTAMP(3);
  if (!ED && wg == 0) {
    if (!(OKC_WS_NOREG && NC == 4)) setmaxnreg_dec<C::PREG>();
    WS_STAMP(23, tid == 64);
    producer_roles();
    WS_END();
    return;
  }
  if constexpr (!(ED && OKC_WS_EARLYDEC == 2)) {
    if (!(OKC_WS_NOREG && NC == 4)) setmaxnreg_inc<C::CREG>();
    WS_STAMP(21, tid == 128);
  }
  if constexpr (NC == 4) {
    const int ci = wg - 1, hl = ci & 1, e = ci >> 1, mt = warp & 3, ctid = tid & 127;
#if OKC_ABL4_NOCONSUME
    for (int t = e; t < ntiles; t += 2) {
      mbar_wait(full_bar(stg(t)), par(t));
      if (lane == 0) {
        mbar_arrive(empty_bar(stg(t)));
        mbar_arrive(vt_empty_bar(vbuf(t)));
      }
    }
    if (ctid < 32 && ci == 0) wsflush();
    return;
#endif
    const float sl2 = p.sm_scale * ks * LOG2E;
    const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + hl * R * HD));
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
    float wm[2] = {-INFINITY, -INFINITY}, wo[36], wt[36];
#pragma unroll
    for (int i = 0; i < 36; ++i) wo[i] = wt[i] = 0.f;
    uint64_t qd0 = wg_desc(qbase, 128, 512, 0), qd1 = wg_desc(qbase + 256, 128, 512, 0);
    int m_lo = n0 ? 0 : c_lo, m_hi = n0 ? n0 * T : c_hi, m_seq = n0 ? n0 * T : seq;
    const uint64_t kd = wg_desc(sbase + 64 * hl, 16, 1024, 1);
    const uint64_t vd0 = wg_desc(vtbase + (hl * 2 + 0) * C::VT_STEP, 128, 256, 0);
    const uint64_t vd1 = wg_desc(vtbase + (hl * 2 + 1) * C::VT_STEP, 128, 256, 0);
#if OKC_WS4_F
    using ws4s_t = uint32_t[16];
    uint32_t lzb[2] = {lz_u(__float2half2_rn(-60000.f)), lz_u(__float2half2_rn(-60000.f))};
    bool bigl = false, big = false;
#else
    using ws4s_t = float[32];
#endif
    auto mask = [&](int t, ws4s_t& S) {
      const int tile_lo = m_lo + t * T;
      const bool need_mask = tile_lo + T > min(m_hi, m_seq + 1) || (p.window && tile_lo < m_seq + L - p.window);
      if (need_mask) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pmax = m_seq + 2 * mt + h;
          const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
          for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int x = 0; x < 2; ++x) {
              const int pos = tile_lo + 8 * i + 2 * c + x;
#if OKC_WS4_F
              if (pos >= m_hi || pos > pmax || pos < pmin) S[2 * i + h] = (S[2 * i + h] & (x ? 0x0000ffffu : 0xffff0000u)) | (x ? 0xfc000000u : 0x0000fc00u);
#else
              if (pos >= m_hi || pos > pmax || pos < pmin) S[4 * i + 2 * h + x] = -INFINITY;
#endif
            }
        }
      }
    };
    auto store_part = [&](size_t pb0) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float l = wo[32 + 2 * h];
        const size_t pb = pb0 + static_cast<size_t>(2 * mt + h) * Hq;
        if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], l);
        const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, l, lane & ~3)) : 0.f;
        part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
#pragma unroll
        for (int q = 0; q < 4; ++q)
          st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                             wo[8 * q + 4 + 2 * h + 1]), il);
      }
    };
    ws4s_t S;
    uint32_t pa[2][4];
    auto qk = [&](int t) {
      const uint64_t ka = kd + static_cast<uint64_t>(stg(t) * (C::STAGE_BYTES >> 4));
#if OKC_WS4_F
      wgmma_f16_n64_ss(S, qd0, ka, 0);
      wgmma_f16_n64_ss(S, qd1, ka + 2, 1);
#else
      wgmma_e4m3_n64_ss(S, qd0, ka, 0);
      wgmma_e4m3_n64_ss(S, qd1, ka + 2, 1);
#endif
      wg_commit();
    };
    auto pv = [&](int t) {
      const uint64_t va = static_cast<uint64_t>(vbuf(t) * (C::VT_BUF >> 4));
#if OKC_ABL4_NOPV
      (void)va;
#else
      if constexpr (PVF) {
        wgmma_e4m3_n72z(wt, pa[0], vd0 + va, 0);
        wgmma_e4m3_n72(wt, pa[1], vd1 + va);
      } else {
        wgmma_e4m3_n72(wo, pa[0], vd0 + va);
        wgmma_e4m3_n72(wo, pa[1], vd1 + va);
      }
#endif
      wg_commit();
    };
    auto soft = [&](int t, float (&alpha)[2]) {
      mask(t, S);
      float lm[2];
#if OKC_WS4_F
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __half2 m0 = __hmax2(__hmax2(lz_h(S[h]), lz_h(S[2 + h])), __hmax2(lz_h(S[4 + h]), lz_h(S[6 + h])));
        const __half2 m1 = __hmax2(__hmax2(lz_h(S[8 + h]), lz_h(S[10 + h])), __hmax2(lz_h(S[12 + h]), lz_h(S[14 + h])));
        const __half2 m2 = __hmax2(m0, m1);
        lm[h] = fmaxf(__low2float(m2), __high2float(m2)) * sl2;
      }
      const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS4_BOUND || lm[1] > wm[1] + WS4_BOUND);
      alpha[0] = alpha[1] = 1.f;
      if (resc) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float m = lm[h];
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          if (m > wm[h] + WS4_BOUND) {
            m = ceilf(m * 8.f) * 0.125f;
            alpha[h] = ex2(wm[h] - m);
            wm[h] = m;
            lzb[h] = lz_u(__float2half2_rn(1080.f - 8.f * f16_mo(m - WS4_OFF, bigl)));
          }
        }
        if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
      }
      const __half2 c8h = __float2half2_rn(8.f * sl2), lo2 = __float2half2_rn(1024.f);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) S[2 * i + h] = lz_u(__hmax2(__hfma2(lz_h(S[2 * i + h]), c8h, lz_h(lzb[h])), lo2));
      if (OKC_F16_GUARD && big) {
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] = f16_cap(S[i]);
      }
#else
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          m4[i] = fmaxf(fmaxf(S[8 * i + 2 * h], S[8 * i + 2 * h + 1]), fmaxf(S[8 * i + 4 + 2 * h], S[8 * i + 5 + 2 * h]));
        lm[h] = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3])) * sl2;
#if OKC_ABL4_NOMAX
        lm[h] = 0.f;
#endif
      }
      const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS_RESC || lm[1] > wm[1] + WS_RESC);
      alpha[0] = alpha[1] = 1.f;
      if (resc) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float m = lm[h];
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          if (m > wm[h] + WS_RESC) {
            alpha[h] = ex2(wm[h] - m);
            wm[h] = m;
          }
        }
      }
      const float pbase[2] = {(wm[0] == -INFINITY ? 0.f : wm[0]) - WS_P_OFFSET,
                              (wm[1] == -INFINITY ? 0.f : wm[1]) - WS_P_OFFSET};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#if OKC_ABL4_NOEXP
        S[4 * i + 0] = fmaf(S[4 * i + 0], sl2, -pbase[0]);
        S[4 * i + 1] = fmaf(S[4 * i + 1], sl2, -pbase[0]);
        S[4 * i + 2] = fmaf(S[4 * i + 2], sl2, -pbase[1]);
        S[4 * i + 3] = fmaf(S[4 * i + 3], sl2, -pbase[1]);
#else
        S[4 * i + 0] = ex2(fmaf(S[4 * i + 0], sl2, -pbase[0]));
        S[4 * i + 1] = ex2(fmaf(S[4 * i + 1], sl2, -pbase[0]));
        S[4 * i + 2] = ex2(fmaf(S[4 * i + 2], sl2, -pbase[1]));
        S[4 * i + 3] = ex2(fmaf(S[4 * i + 3], sl2, -pbase[1]));
#endif
      }
#endif
      return resc;
    };
    auto finish = [&](bool resc, const float (&alpha)[2]) {
      reg_fence(S);
#pragma unroll
      for (int kq = 0; kq < 2; ++kq) {
#if OKC_WS4_F
        const uint32_t* s0 = S + 8 * kq;
        pa[kq][0] = prmt(s0[0], s0[2], 0x6420);
        pa[kq][1] = prmt(s0[1], s0[3], 0x6420);
        pa[kq][2] = prmt(s0[4], s0[6], 0x6420);
        pa[kq][3] = prmt(s0[5], s0[7], 0x6420);
#else
        const float* s0 = S + 16 * kq;
        pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
        pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
        pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
        pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
#endif
      }
      if (resc) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] *= alpha[h];
            wo[4 * i + 2 * h + 1] *= alpha[h];
          }
      }
      reg_fence(wo);
      reg_fence(pa[0]);
      reg_fence(pa[1]);
    };
    reg_fence(wo);
    if (e < ntiles) {
      mbar_wait(full_bar(stg(e)), par(e));
      WS_STAMP(4, ctid == 0 && ci == 0);
      wg_fence();
      qk(e);
      wg_wait0();
      reg_fence(S);
      if (elect_one()) mbar_arrive(empty_bar(stg(e)));
      float alpha[2];
      const bool resc = soft(e, alpha);
      finish(resc, alpha);
    }
#pragma unroll 1
    for (int t = e + 2; t < ntiles; t += 2) {
      const bool sw = SK && n0 && __builtin_expect(t == n0 + e, 0);
      if (sw) {
        qd0 += (2 * R * HD) >> 4;
        qd1 += (2 * R * HD) >> 4;
      }
      mbar_wait(full_bar(stg(t)), par(t));
      wg_fence();
      qk(t);
      pv(t - 2);
      wg_wait1();
      reg_fence(S);
#if !OKC_WS_HOLDK
      if (elect_one()) mbar_arrive(empty_bar(stg(t)));
#endif
      if (sw) {
        wg_wait0();
        reg_fence(wo);
        if constexpr (PVF) {
          pv_fold(wo, wt);
#pragma unroll
          for (int i = 0; i < 36; ++i) wt[i] = 0.f;
        }
        store_part(sgi[7] + static_cast<size_t>(MRG && e ? np : e) * L * Hq + hl * 8 + g);
#pragma unroll
        for (int i = 0; i < 36; ++i) wo[i] = 0.f;
        wm[0] = wm[1] = -INFINITY;
#if OKC_WS4_F
        lzb[0] = lzb[1] = lz_u(__float2half2_rn(-60000.f));
#endif
        m_lo = sgi[0];
        m_hi = sgi[2];
        m_seq = sgi[3];
      }
      float alpha[2];
      const bool resc = soft(t, alpha);
#if OKC_WS_HOLDK
      if (elect_one()) mbar_arrive(empty_bar(stg(t)));
#endif
      wg_wait0();
      reg_fence(wo);
      if constexpr (PVF) pv_fold(wo, wt);
      if (elect_one()) mbar_arrive(vt_empty_bar(vbuf(t - 2)));
      finish(resc, alpha);
    }
    if (e < ntiles) {
      wg_fence();
      pv(e + ((ntiles - 1 - e) & ~1));
    }
    wg_wait0();
    reg_fence(wo);
    if constexpr (PVF) pv_fold(wo, wt);
    if (dbg && ctid == 0 && ci == 0) dbg[5] = clock64();
    if constexpr (MRG) {
      asm volatile("bar.sync 8, 512;" ::: "memory");
      uint32_t xa;
      asm volatile("{\n.reg .u64 t;\ncvta.to.shared.u64 t, %1;\ncvt.u32.u64 %0, t;\n}" : "=r"(xa) : "l"(smem_raw));
      xa = ((xa + SMEM_ALIGN - 1) & ~static_cast<uint32_t>(SMEM_ALIGN - 1)) + 4 * (hl * 38 * 128 + ctid);
      auto xst = [&](int k, float v) { asm volatile("st.shared.f32 [%0], %1;" ::"r"(xa + 512 * k), "f"(v) : "memory"); };
      auto xld = [&](int k) {
        float v;
        asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(xa + 512 * k) : "memory");
        return v;
      };
      size_t pb0 = part_base(0, hl);
      if (e == 1) {
#pragma unroll
        for (int i = 0; i < 36; ++i) xst(i, wo[i]);
        xst(36, wm[0]);
        xst(37, wm[1]);
        if (hl == 0) asm volatile("bar.arrive 9, 256;" ::: "memory");
        else asm volatile("bar.arrive 10, 256;" ::: "memory");
#pragma unroll
        for (int i = 0; i < 36; ++i) wo[i] = 0.f;
        wm[0] = wm[1] = -INFINITY;
#if OKC_WS4_F
        lzb[0] = lzb[1] = lz_u(__float2half2_rn(-60000.f));
#endif
        pb0 += static_cast<size_t>(np) * L * Hq;
      } else {
        if (hl == 0) asm volatile("bar.sync 9, 256;" ::: "memory");
        else asm volatile("bar.sync 10, 256;" ::: "memory");
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float m1 = xld(36 + h), m = fmaxf(wm[h], m1), mc = fmaxf(m, -1e30f);
          const float a0 = ex2(wm[h] - mc), a1 = ex2(m1 - mc);
#pragma unroll
          for (int i = 0; i < 9; ++i) {
            wo[4 * i + 2 * h] = fmaf(wo[4 * i + 2 * h], a0, xld(4 * i + 2 * h) * a1);
            wo[4 * i + 2 * h + 1] = fmaf(wo[4 * i + 2 * h + 1], a0, xld(4 * i + 2 * h + 1) * a1);
          }
          wm[h] = m;
        }
      }
      if (e == 0 || split == 0) store_part(pb0);
    } else {
      store_part(part_base(0, hl, e));
    }
    if (dbg && ctid == 0 && ci == 0) dbg[6] = clock64();
#ifdef OKC_TL
    if (dbg && ctid == 0 && ci == 0) dbg[38] = gtimer();
#if !defined(OKC_PHASES)
    if (dbg && ctid == 0 && ci > 0) dbg[28 + ci] = gtimer();
#endif
#endif
    if (ctid < 32 && ci == 0) wsflush();
    WS_END();
    if (ctid == 0 && ci == 0) CTA_REC(0, 3);
  } else {
  const int hl = wg - 1, mt = warp & 3, ctid = tid & 127;
#if OKC_ABL_NOCONSUME
  for (int t = 0; t < ntiles; ++t) {
    mbar_wait(full_bar(stg(t)), par(t));
    if (lane == 0) {
      mbar_arrive(empty_bar(stg(t)));
      mbar_arrive(vt_empty_bar(vbuf(t)));
    }
  }
  if (dbg && ctid == 0 && hl == 0) {
    dbg[6] = clock64();
#ifdef OKC_TL
    dbg[38] = gtimer();
#endif
  }
  if (ctid < 32 && hl == 0) wsflush();
  return;
#endif
  if ((p.variant & 256) && hl == 1) return;
  const float sl2 = p.sm_scale * ks * LOG2E;
  const uint32_t qbase = static_cast<uint32_t>(__cvta_generic_to_shared(q_s + hl * R * HD));
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
  const uint32_t vtbase = static_cast<uint32_t>(__cvta_generic_to_shared(vt));
  float wm[2] = {-INFINITY, -INFINITY}, wo[36], wt[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) wo[i] = wt[i] = 0.f;
  uint64_t qd0 = wg_desc(qbase, 128, 512, 0), qd1 = wg_desc(qbase + 256, 128, 512, 0);
  int m_lo = n0 ? 0 : c_lo, m_hi = n0 ? n0 * T : c_hi, m_seq = n0 ? n0 * T : seq;
  const uint64_t kd = wg_desc(sbase + 64 * hl, 16, 1024, 1);
  const uint64_t vd0 = wg_desc(vtbase + (hl * 2 + 0) * C::VT_STEP, 128, 256, 0);
  const uint64_t vd1 = wg_desc(vtbase + (hl * 2 + 1) * C::VT_STEP, 128, 256, 0);
#if OKC_WS4_F
  using ws4s_t = uint32_t[16];
  uint32_t lzb[2] = {lz_u(__float2half2_rn(-60000.f)), lz_u(__float2half2_rn(-60000.f))};
  bool bigl = false, big = false;
#else
  using ws4s_t = float[32];
#endif
  auto qk2 = [&](int t0, ws4s_t& Sa, ws4s_t& Sb) {
    const int t1 = t0 + 1, s0 = stg(t0), s1 = stg(t1);
    mbar_wait(full_bar(s0), par(t0));
    if (t1 < ntiles) mbar_wait(full_bar(s1), par(t1));
    wg_fence();
    const uint64_t ka = kd + static_cast<uint64_t>(s0 * (C::STAGE_BYTES >> 4));
    const uint64_t kb = kd + static_cast<uint64_t>(s1 * (C::STAGE_BYTES >> 4));
#if OKC_WS4_F
    wgmma_f16_n64_ss(Sa, qd0, ka, 0);
    wgmma_f16_n64_ss(Sa, qd1, ka + 2, 1);
    wgmma_f16_n64_ss(Sb, qd0, kb, 0);
    wgmma_f16_n64_ss(Sb, qd1, kb + 2, 1);
#else
    wgmma_e4m3_n64_ss(Sa, qd0, ka, 0);
    wgmma_e4m3_n64_ss(Sa, qd1, ka + 2, 1);
    wgmma_e4m3_n64_ss(Sb, qd0, kb, 0);
    wgmma_e4m3_n64_ss(Sb, qd1, kb + 2, 1);
#endif
    wg_commit();
  };
  auto mask = [&](int t, ws4s_t& S) {
    const int tile_lo = m_lo + t * T;
    const bool need_mask = tile_lo + T > min(m_hi, m_seq + 1) || (p.window && tile_lo < m_seq + L - p.window);
    if (need_mask) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pmax = m_seq + 2 * mt + h;
        const int pmin = p.window ? pmax - p.window + 1 : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = tile_lo + 8 * i + 2 * c + e;
#if OKC_WS4_F
            if (pos >= m_hi || pos > pmax || pos < pmin) S[2 * i + h] = (S[2 * i + h] & (e ? 0x0000ffffu : 0xffff0000u)) | (e ? 0xfc000000u : 0x0000fc00u);
#else
            if (pos >= m_hi || pos > pmax || pos < pmin) S[4 * i + 2 * h + e] = -INFINITY;
#endif
          }
      }
    }
  };
  auto pack = [&](const ws4s_t& S, uint32_t (&pa)[2][4]) {
#pragma unroll
    for (int kq = 0; kq < 2; ++kq) {
#if OKC_WS4_F
      const uint32_t* s0 = S + 8 * kq;
      pa[kq][0] = prmt(s0[0], s0[2], 0x6420);
      pa[kq][1] = prmt(s0[1], s0[3], 0x6420);
      pa[kq][2] = prmt(s0[4], s0[6], 0x6420);
      pa[kq][3] = prmt(s0[5], s0[7], 0x6420);
#else
      const float* s0 = S + 16 * kq;
      pa[kq][0] = e4m3x4(s0[0], s0[1], s0[4], s0[5]);
      pa[kq][1] = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
      pa[kq][2] = e4m3x4(s0[8], s0[9], s0[12], s0[13]);
      pa[kq][3] = e4m3x4(s0[10], s0[11], s0[14], s0[15]);
#endif
    }
  };
  const bool pingpong = !(p.variant & (128 | 256));
  const int npairs = (ntiles + 1) / 2;
#ifdef OKC_PHASES
  auto pstamp = [&](int u, int k) {
    if (dbg && ctid == 0 && u == npairs / 2) dbg[10 + 10 * hl + k] = clock64();
  };
#else
  auto pstamp = [](int, int) {};
#endif
  auto body = [&](auto more_c, int u, ws4s_t& Sa, ws4s_t& Sb, ws4s_t& Na, ws4s_t& Nb) {
    constexpr bool more = decltype(more_c)::value;
    const int t0 = 2 * u, t1 = t0 + 1;
    pstamp(u, 0);
    if constexpr (more) qk2(t0 + 2, Na, Nb);
    pstamp(u, 1);
    mask(t0, Sa);
    mask(t1, Sb);
#if OKC_WS4_F
    auto lmax = [&](const ws4s_t& S, int h) {
      const __half2 m0 = __hmax2(__hmax2(lz_h(S[h]), lz_h(S[2 + h])), __hmax2(lz_h(S[4 + h]), lz_h(S[6 + h])));
      const __half2 m1 = __hmax2(__hmax2(lz_h(S[8 + h]), lz_h(S[10 + h])), __hmax2(lz_h(S[12 + h]), lz_h(S[14 + h])));
      const __half2 m2 = __hmax2(m0, m1);
      return fmaxf(__low2float(m2), __high2float(m2));
    };
    const __half2 c8h = __float2half2_rn(8.f * sl2), lo2 = __float2half2_rn(1024.f);
    auto exps = [&](ws4s_t& S) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) S[2 * i + h] = lz_u(__hmax2(__hfma2(lz_h(S[2 * i + h]), c8h, lz_h(lzb[h])), lo2));
      if (OKC_F16_GUARD && big) {
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] = f16_cap(S[i]);
      }
    };
#else
    auto lmax = [&](const float (&S)[32], int h) {
      float m4[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        m4[i] = fmaxf(fmaxf(S[8 * i + 2 * h], S[8 * i + 2 * h + 1]), fmaxf(S[8 * i + 4 + 2 * h], S[8 * i + 5 + 2 * h]));
      return fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
    };
    auto exps = [&](float (&S)[32], const float (&pb)[2]) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        S[4 * i + 0] = ex2(fmaf(S[4 * i + 0], sl2, -pb[0]));
        S[4 * i + 1] = ex2(fmaf(S[4 * i + 1], sl2, -pb[0]));
        S[4 * i + 2] = ex2(fmaf(S[4 * i + 2], sl2, -pb[1]));
        S[4 * i + 3] = ex2(fmaf(S[4 * i + 3], sl2, -pb[1]));
      }
    };
#endif
    float lm[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) lm[h] = fmaxf(lmax(Sa, h), lmax(Sb, h)) * sl2;
#if OKC_ABL_NOMAX
    if (u > 0) lm[0] = lm[1] = -INFINITY;
#endif
#if OKC_WS4_F
    const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS4_BOUND || lm[1] > wm[1] + WS4_BOUND);
#else
    const bool resc = __any_sync(0xffffffffu, lm[0] > wm[0] + WS_RESC || lm[1] > wm[1] + WS_RESC);
#endif
    pstamp(u, 2);
    if (pingpong) {
      if (hl == 0) {
        if (u > 0) asm volatile("bar.sync 4, 256;" ::: "memory");
      } else {
        asm volatile("bar.sync 5, 256;" ::: "memory");
      }
    }
    pstamp(u, 3);
    float alpha[2] = {1.f, 1.f};
    if (resc) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float m = lm[h];
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
#if OKC_WS4_F
        if (m > wm[h] + WS4_BOUND) {
          m = ceilf(m * 8.f) * 0.125f;
          alpha[h] = ex2(wm[h] - m);
          wm[h] = m;
          lzb[h] = lz_u(__float2half2_rn(1080.f - 8.f * f16_mo(m - WS4_OFF, bigl)));
        }
#else
        if (m > wm[h] + WS_RESC) {
          alpha[h] = ex2(wm[h] - m);
          wm[h] = m;
        }
#endif
      }
#if OKC_WS4_F
      if (OKC_F16_GUARD) big = big || __any_sync(0xffffffffu, bigl);
#endif
    }
#if OKC_WS4_F
    exps(Sa);
    exps(Sb);
#else
    const float pbase[2] = {(wm[0] == -INFINITY ? 0.f : wm[0]) - WS_P_OFFSET,
                            (wm[1] == -INFINITY ? 0.f : wm[1]) - WS_P_OFFSET};
#if !OKC_ABL_NOEXP
    exps(Sa, pbase);
    exps(Sb, pbase);
#endif
#endif
    pstamp(u, 4);
    uint32_t pa[2][4], pb[2][4];
    pack(Sa, pa);
    pack(Sb, pb);
    if (pingpong) {
      if (hl == 0) asm volatile("bar.arrive 5, 256;" ::: "memory");
      else asm volatile("bar.arrive 4, 256;" ::: "memory");
    }
    pstamp(u, 5);
    if constexpr (more) wg_wait1();
    else wg_wait0();
    if (u > 0 && lane == 0) {
      mbar_arrive(vt_empty_bar(vbuf(t0 - 2)));
      mbar_arrive(vt_empty_bar(vbuf(t0 - 1)));
    }
    pstamp(u, 6);
    reg_fence(wo);
    if constexpr (PVF) pv_fold(wo, wt);
    if (resc) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 9; ++i) {
          wo[4 * i + 2 * h] *= alpha[h];
          wo[4 * i + 2 * h + 1] *= alpha[h];
        }
    }
    const uint64_t va = static_cast<uint64_t>(vbuf(t0) * (C::VT_BUF >> 4));
    const uint64_t vb = static_cast<uint64_t>(vbuf(t1) * (C::VT_BUF >> 4));
    float (&pvd)[36] = PVF ? wt : wo;
    reg_fence(pvd);
    wg_fence();
    if constexpr (PVF) wgmma_e4m3_n72z(wt, pa[0], vd0 + va, 0);
    else wgmma_e4m3_n72(wo, pa[0], vd0 + va);
    wgmma_e4m3_n72(pvd, pa[1], vd1 + va);
    wgmma_e4m3_n72(pvd, pb[0], vd0 + vb);
    wgmma_e4m3_n72(pvd, pb[1], vd1 + vb);
    wg_commit();
    reg_fence(pvd);
    reg_fence(pa[0]);
    reg_fence(pa[1]);
    reg_fence(pb[0]);
    reg_fence(pb[1]);
    pstamp(u, 7);
    if constexpr (more) {
      const int n0 = t0 + 2, n1 = t0 + 3;
      wg_wait1();
      reg_fence(Na);
      reg_fence(Nb);
      pstamp(u, 8);
      if (lane == 0) {
        mbar_arrive(empty_bar(stg(n0)));
        if (n1 < ntiles) mbar_arrive(empty_bar(stg(n1)));
      }
      pstamp(u, 9);
    } else {
      wg_wait0();
      reg_fence(wo);
      if constexpr (PVF) pv_fold(wo, wt);
    }
  };
  ws4s_t S0, S1, S2, S3;
  uint4 q1v[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  if (C::QREG && n0) {
    q1v[0] = *reinterpret_cast<const uint4*>(qstage(hl * R * HD + ctid * 32));
    q1v[1] = *reinterpret_cast<const uint4*>(qstage(hl * R * HD + ctid * 32 + 16));
  }
  const int kb1 = n0 ? n0 >> 1 : npairs + 2;
  qk2(0, S0, S1);
  wg_wait0();
  reg_fence(S0);
  reg_fence(S1);
  if (lane == 0) {
    mbar_arrive(empty_bar(0));
    if (1 < ntiles) mbar_arrive(empty_bar(1));
  }
  using More = std::true_type;
  using Last = std::false_type;
  auto qsite = [&](int u) {
    if constexpr (SK) {
      if (__builtin_expect(u + 1 != kb1, 1)) return;
      if constexpr (C::QREG) {
        if (hl == 0) asm volatile("bar.sync 6, 128;" ::: "memory");
        else asm volatile("bar.sync 7, 128;" ::: "memory");
        uint4* qd = reinterpret_cast<uint4*>(q_s + hl * R * HD + ctid * 32);
        qd[0] = q1v[0];
        qd[1] = q1v[1];
        fence_proxy_async();
        if (hl == 0) asm volatile("bar.sync 6, 128;" ::: "memory");
        else asm volatile("bar.sync 7, 128;" ::: "memory");
      } else {
        qd0 += (2 * R * HD) >> 4;
        qd1 += (2 * R * HD) >> 4;
      }
    }
  };
  int u = 0, sw = SK && n0 ? kb1 : -8;
  for (;;) {
    for (; u + 2 < npairs && (!SK || u != sw); u += 2) {
      body(More{}, u, S0, S1, S2, S3);
      qsite(u + 1);
      body(More{}, u + 1, S2, S3, S0, S1);
    }
    if constexpr (!SK) break;
    if (u != sw) break;
    sw = -8;
#ifdef OKC_SK_SWTL
    if (dbg && ctid == 0 && hl == 0) dbg[25] = clock64();
#endif
    wg_wait0();
    reg_fence(wo);
    if constexpr (PVF) {
      pv_fold(wo, wt);
#pragma unroll
      for (int i = 0; i < 36; ++i) wt[i] = 0.f;
    }
    const int pb0 = sgi[7] + hl * 8 + g;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int pb = pb0 + (2 * mt + h) * Hq;
      if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], wo[32 + 2 * h]);
      const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, wo[32 + 2 * h], lane & ~3)) : 0.f;
      part_tt<PH>* dst = pto<PH>(p) + static_cast<size_t>(pb) * HD + 4 * c;
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                           wo[8 * q + 4 + 2 * h + 1]), il);
    }
#pragma unroll
    for (int i = 0; i < 36; ++i) wo[i] = 0.f;
    reg_fence(wo);
    wm[0] = wm[1] = -INFINITY;
#if OKC_WS4_F
    lzb[0] = lzb[1] = lz_u(__float2half2_rn(-60000.f));
#endif
    m_lo = sgi[0];
    m_hi = sgi[2];
    m_seq = sgi[3];
#ifdef OKC_SK_SWTL
    if (dbg && ctid == 0 && hl == 0) dbg[26] = clock64();
#endif
  }
  if (u + 1 < npairs) {
    body(More{}, u, S0, S1, S2, S3);
    body(Last{}, u + 1, S2, S3, S0, S1);
  } else {
    body(Last{}, u, S0, S1, S2, S3);
  }
  if (pingpong && hl == 0) asm volatile("bar.sync 4, 256;" ::: "memory");
  reg_fence(wo);
  if (dbg && ctid == 0 && hl == 0) dbg[5] = clock64();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float l = wo[32 + 2 * h];
    const size_t pb = part_base(2 * mt + h, hl);
    if (c == 0) reinterpret_cast<float2*>(p.part_ml)[pb] = make_float2(wm[h], l);
    const float il = PH ? part_il<PH>(__shfl_sync(0xffffffffu, l, lane & ~3)) : 0.f;
    part_tt<PH>* dst = pto<PH>(p) + pb * HD + 4 * c;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      st_part4(dst + 16 * q, make_float4(wo[8 * q + 2 * h], wo[8 * q + 4 + 2 * h], wo[8 * q + 2 * h + 1],
                                         wo[8 * q + 4 + 2 * h + 1]), il);
  }
  if (dbg && ctid == 0 && hl == 0) dbg[6] = clock64();
#ifdef OKC_TL
  if (dbg && ctid == 0 && hl == 0) dbg[38] = gtimer();
#endif
  if (ctid < 32 && hl == 0) wsflush();
  WS_END();
  if (ctid == 0 && hl == 0) CTA_REC(0, 3);
  }
#endif
}
#undef WS_STAMP
#undef WS_END
#undef NS
#undef WS_PSTAMP
template <int G, int RPC, bool H = false>
__global__ void __launch_bounds__(16 * G * RPC) attn_combine(const CParams p) {
  __shared__ float red[RPC][G][2 + HD];
  const int t = threadIdx.x, rl = t / (16 * G), sg = (t / 16) % G, dp = t % 16;
  const int row = blockIdx.x * RPC + rl;
  const bool ok = row < p.rows;
  const int bj = row / p.Hq, hq = row % p.Hq, b = bj / p.L, j = bj % p.L;
  const int W = p.gate ? (p.Hq * HD) : ((2 * p.Hq + 2 * p.Hkv) * HD);
  uint2 graw = make_uint2(0, 0);
  if (ok && sg == 0) {
    const size_t g_off = p.gate ? (static_cast<size_t>(bj) * W + hq * HD + dp * 4)
                                : (static_cast<size_t>(bj) * W + (p.Hq + 2 * p.Hkv) * HD + hq * HD + dp * 4);
    const __nv_bfloat16* g_ptr = p.gate ? p.gate : p.qkv;
    pdl_wait();
    graw = __ldcg(reinterpret_cast<const uint2*>(g_ptr + g_off));
  }
  pdl_wait();
  pdl_trigger();
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
  const size_t stride = static_cast<size_t>(p.L) * p.Hq;
  const size_t first = (static_cast<size_t>(b) * p.np * p.L + j) * p.Hq + hq;
  float M = -INFINITY, Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (ok) {
#pragma unroll 8
    for (int s = sg; s < p.np; s += G) M = fmaxf(M, ml[first + s * stride].x);
    if (M != -INFINITY) {
#pragma unroll 8
      for (int s = sg; s < p.np; s += G) {
        const size_t pi = first + s * stride;
        const float2 v2 = ml[pi];
        const float4 v = ld_part4(static_cast<const part_tt<H>*>(p.part_o) + pi * HD + 4 * dp);
        const float w = ex2(v2.x - M);
        const float wv = H ? w * v2.y : w;
        acc[0] = fmaf(v.x, wv, acc[0]);
        acc[1] = fmaf(v.y, wv, acc[1]);
        acc[2] = fmaf(v.z, wv, acc[2]);
        acc[3] = fmaf(v.w, wv, acc[3]);
        Ls = fmaf(v2.y, w, Ls);
      }
    }
  }
  if (G > 1) {
    if (dp == 0) {
      red[rl][sg][0] = M;
      red[rl][sg][1] = Ls;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[rl][sg][2 + dp * 4 + i] = acc[i];
    __syncthreads();
    float mf = -INFINITY;
#pragma unroll
    for (int s = 0; s < G; ++s) mf = fmaxf(mf, red[rl][s][0]);
    Ls = 0.f;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
    for (int s = 0; s < G; ++s) {
      const float ms = red[rl][s][0];
      const float w = ms == -INFINITY ? 0.f : ex2(ms - mf);
      Ls += red[rl][s][1] * w;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += red[rl][s][2 + dp * 4 + i] * w;
    }
  }
  const float scale = __ldg(p.v_scale) / Ls;
  float y[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y[i] = bf16_round(acc[i] * scale);
    ss = fmaf(y[i], y[i], ss);
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!ok || sg != 0) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
  __nv_bfloat16 ob[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * (1.f / (1.f + __expf(-gt[i]))));
  *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(bj) * p.Hq * HD + hq * HD + dp * 4) =
      *reinterpret_cast<const uint2*>(ob);
}
template <int G, int RPC, int NPT, bool H = false>
__global__ void __launch_bounds__(16 * G * RPC) attn_combine2(const CParams p) {
  __shared__ float red[G > 1 ? RPC : 1][G][2 + HD];
  const int t = threadIdx.x, rl = t / (16 * G), sg = (t / 16) % G, dp = t % 16;
  const int row = blockIdx.x * RPC + rl;
  const bool ok = row < p.rows;
  const int bj = row / p.Hq, hq = row % p.Hq, b = bj / p.L, j = bj % p.L;
  const int W = p.gate ? (p.Hq * HD) : ((2 * p.Hq + 2 * p.Hkv) * HD);
  uint2 graw = make_uint2(0, 0);
  if (ok && sg == 0) {
    const size_t g_off = p.gate ? (static_cast<size_t>(bj) * W + hq * HD + dp * 4)
                                : (static_cast<size_t>(bj) * W + (p.Hq + 2 * p.Hkv) * HD + hq * HD + dp * 4);
    const __nv_bfloat16* g_ptr = p.gate ? p.gate : p.qkv;
    pdl_wait();
    graw = __ldcg(reinterpret_cast<const uint2*>(g_ptr + g_off));
  }
  const float vs = __ldg(p.v_scale);
  pdl_wait();
  pdl_trigger();
  const float2* ml = reinterpret_cast<const float2*>(p.part_ml);
  const size_t stride = static_cast<size_t>(p.L) * p.Hq;
  const size_t first = (static_cast<size_t>(b) * p.np * p.L + j) * p.Hq + hq;
  float2 m2[NPT];
  float4 v[NPT];
#pragma unroll
  for (int k = 0; k < NPT; ++k) {
    const int s = sg + k * G;
    m2[k] = make_float2(-INFINITY, 0.f);
    v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (ok && s < p.np) {
      const size_t pi = first + s * stride;
      m2[k] = __ldcg(ml + pi);
      v[k] = ld_part4(static_cast<const part_tt<H>*>(p.part_o) + pi * HD + 4 * dp);
    }
  }
  float M = -INFINITY;
#pragma unroll
  for (int k = 0; k < NPT; ++k) M = fmaxf(M, m2[k].x);
  const float Mc = fmaxf(M, -1e30f);
  float Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < NPT; ++k) {
    const float w = ex2(m2[k].x - Mc);
    const float wv = H ? w * m2[k].y : w;
    acc[0] = fmaf(v[k].x, wv, acc[0]);
    acc[1] = fmaf(v[k].y, wv, acc[1]);
    acc[2] = fmaf(v[k].z, wv, acc[2]);
    acc[3] = fmaf(v[k].w, wv, acc[3]);
    Ls = fmaf(m2[k].y, w, Ls);
  }
  if (G > 1) {
    float* rd = red[G > 1 ? rl : 0][sg];
    if (dp == 0) {
      rd[0] = M;
      rd[1] = Ls;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) rd[2 + dp * 4 + i] = acc[i];
    __syncthreads();
    if (sg == 0) {
      float mf = -INFINITY;
#pragma unroll
      for (int q = 0; q < G; ++q) mf = fmaxf(mf, red[rl][q][0]);
      mf = fmaxf(mf, -1e30f);
      Ls = 0.f;
      acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
      for (int q = 0; q < G; ++q) {
        const float w = ex2(red[rl][q][0] - mf);
        Ls = fmaf(red[rl][q][1], w, Ls);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = fmaf(red[rl][q][2 + dp * 4 + i], w, acc[i]);
      }
    }
  }
  const float scale = vs / Ls;
  float y[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    y[i] = bf16_round(acc[i] * scale);
    ss = fmaf(y[i], y[i], ss);
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!ok || sg != 0) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
  const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
  __nv_bfloat16 ob[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * (1.f / (1.f + __expf(-gt[i]))));
  *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(bj) * p.Hq * HD + hq * HD + dp * 4) =
      *reinterpret_cast<const uint2*>(ob);
}
#ifndef OKC_COMBINE_ONE
#define OKC_COMBINE_ONE 1
#endif
#ifndef OKC_COMBINE_ONE_WIDE
#define OKC_COMBINE_ONE_WIDE 0
#endif
#ifndef OKC_COMBINE_SHF
#define OKC_COMBINE_SHF 4
#endif
template <int G, int RPC, int NPT, bool H = false>
__global__ void __launch_bounds__(16 * G * RPC) attn_combine3(const CParams p) {
  constexpr bool ONE = OKC_COMBINE_ONE && RPC >= 4 &&
                       (NPT <= 8 || (OKC_COMBINE_ONE_WIDE && NPT <= 16) || ((OKC_COMBINE_SHF & 2) && G == 2 && NPT == 17));
#if OKC_COMBINE_SHF & 1
  __shared__ float red[2][G > 2 ? RPC : 1][G > 2 ? G / 2 : 1][2 + HD];
#else
  __shared__ float red[G > 1 ? RPC : 1][G][2 + HD];
#endif
  const int t = threadIdx.x, rl = t / (16 * G), sg = (t / 16) % G, dp = t % 16;
  const int row = blockIdx.x * RPC + rl;
  const bool ok = row < p.rows;
  const int bj = row / p.Hq, hq = row % p.Hq, b = bj / p.L, j = bj % p.L;
  const int W = (2 * p.Hq + 2 * p.Hkv) * HD;
  uint2 graw = make_uint2(0, 0);
  const uint2* const gsrc = reinterpret_cast<const uint2*>(p.qkv + static_cast<size_t>(bj) * W +
                                                           (p.Hq + 2 * p.Hkv) * HD + hq * HD + dp * 4);
  const float vs = __ldg(p.v_scale);
  const size_t stride = static_cast<size_t>(p.L) * p.Hq;
  const size_t first = (static_cast<size_t>(b) * p.np * p.L + j) * p.Hq + hq + static_cast<size_t>(sg) * stride;
  const float2* mlp = reinterpret_cast<const float2*>(p.part_ml) + first;
  const part_tt<H>* op = static_cast<const part_tt<H>*>(p.part_o) + first * HD + 4 * dp;
  const int nmine = ok ? (p.np - sg + G - 1) / G : 0;
#ifdef OKC_TL
  unsigned long long* const dbg = p.dbg && t == 0 ? p.dbg + 4 * blockIdx.x : nullptr;
  unsigned long long* const dbg2 = dbg ? p.dbg + 5 * 32768 + 2 * blockIdx.x : nullptr;
  if (dbg) dbg[0] = gtimer();
  if (dbg) {
    unsigned smid_;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_));
    p.dbg[4 * 32768 + blockIdx.x] = smid_;
  }
#endif
  if (p.trig == 2) pdl_trigger();
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
#ifdef OKC_TL
      if (dbg) dbg[3] = gtimer();
#endif
      if (p.trig == 3) pdl_trigger();
      pdl_wait();
      if (p.trig == 1) pdl_trigger();
      if (ok && sg == 0) graw = __ldcg(gsrc);
#ifdef OKC_TL
      if (dbg) dbg[1] = gtimer();
#endif
    }
    const int nload = pass == 1 ? nmine : 0;
    float2 m2[NPT];
    float4 v[NPT];
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
      m2[k] = make_float2(-INFINITY, 0.f);
      v[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (k < nload) {
        m2[k] = __ldcg(mlp + k * G * stride);
        v[k] = ld_part4(op + k * G * stride * HD);
      }
    }
    float M = -INFINITY;
    if (ONE) {
      int lim = p.rows;
#pragma unroll
      for (int k = 0; k < NPT; ++k) lim = max(lim, min(__float_as_int(v[k].x), -1));
      M = lim == p.rows ? -INFINITY : 0.f;
    }
#pragma unroll
    for (int k = 0; k < NPT; ++k) M = fmaxf(M, m2[k].x);
    const float Mc = fmaxf(M, -1e30f);
    float Ls = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < NPT; ++k) {
      const float w = ex2(m2[k].x - Mc);
      const float wv = H ? w * m2[k].y : w;
      acc[0] = fmaf(v[k].x, wv, acc[0]);
      acc[1] = fmaf(v[k].y, wv, acc[1]);
      acc[2] = fmaf(v[k].z, wv, acc[2]);
      acc[3] = fmaf(v[k].w, wv, acc[3]);
      Ls = fmaf(m2[k].y, w, Ls);
    }
#ifdef OKC_TL
    if (pass == 1 && dbg2) dbg2[0] = gtimer_after(__float_as_uint(Ls) ^ __float_as_uint(acc[0]) ^ __float_as_uint(acc[3]));
#endif
#if OKC_COMBINE_SHF & 1
    if (G > 1) {
      const float Mo = __shfl_xor_sync(0xffffffffu, M, 16);
      const float Mp = fmaxf(M, Mo), Mpc = fmaxf(Mp, -1e30f);
      const float ws = ex2(M - Mpc), wo = ex2(Mo - Mpc);
      Ls = fmaf(__shfl_xor_sync(0xffffffffu, Ls, 16), wo, Ls * ws);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = fmaf(__shfl_xor_sync(0xffffffffu, acc[i], 16), wo, acc[i] * ws);
      M = Mp;
      if (G > 2) {
        float (*rr)[2 + HD] = red[pass][G > 2 ? rl : 0];
        if (!(sg & 1)) {
          if (dp == 0) {
            rr[sg >> 1][0] = M;
            rr[sg >> 1][1] = Ls;
          }
#pragma unroll
          for (int i = 0; i < 4; ++i) rr[sg >> 1][2 + dp * 4 + i] = acc[i];
        }
        __syncthreads();
        if (sg == 0) {
          float mf = -INFINITY;
#pragma unroll
          for (int q = 0; q < G / 2; ++q) mf = fmaxf(mf, rr[q][0]);
          mf = fmaxf(mf, -1e30f);
          Ls = 0.f;
          acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
          for (int q = 0; q < G / 2; ++q) {
            const float w = ex2(rr[q][0] - mf);
            Ls = fmaf(rr[q][1], w, Ls);
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = fmaf(rr[q][2 + dp * 4 + i], w, acc[i]);
          }
        }
      }
    }
#else
    if (G == 2 && (OKC_COMBINE_SHF & 4)) {
      const float Mo = __shfl_xor_sync(0xffffffffu, M, 16);
      const float Mp = fmaxf(fmaxf(M, Mo), -1e30f);
      const float ws = ex2(M - Mp), wo = ex2(Mo - Mp);
      Ls = fmaf(__shfl_xor_sync(0xffffffffu, Ls, 16), wo, Ls * ws);
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = fmaf(__shfl_xor_sync(0xffffffffu, acc[i], 16), wo, acc[i] * ws);
    } else if (G > 1) {
      float* rd = red[G > 1 ? rl : 0][sg];
      if (pass == 1) __syncthreads();
      if (dp == 0) {
        rd[0] = M;
        rd[1] = Ls;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) rd[2 + dp * 4 + i] = acc[i];
      __syncthreads();
      if (sg == 0) {
        float mf = -INFINITY;
#pragma unroll
        for (int q = 0; q < G; ++q) mf = fmaxf(mf, red[rl][q][0]);
        mf = fmaxf(mf, -1e30f);
        Ls = 0.f;
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
#pragma unroll
        for (int q = 0; q < G; ++q) {
          const float w = ex2(red[rl][q][0] - mf);
          Ls = fmaf(red[rl][q][1], w, Ls);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[i] = fmaf(red[rl][q][2 + dp * 4 + i], w, acc[i]);
        }
      }
    }
#endif
#ifdef OKC_TL
    if (pass == 1 && dbg2) dbg2[1] = gtimer_after(__float_as_uint(Ls) ^ __float_as_uint(acc[0]));
#endif
    const float scale = vs * rcp_approx(Ls);
    float y[4], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      y[i] = bf16_round(acc[i] * scale);
      ss = fmaf(y[i], y[i], ss);
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float r = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
    const float gt[4] = {bf16lo(graw.x), bf16hi(graw.x), bf16lo(graw.y), bf16hi(graw.y)};
    __nv_bfloat16 ob[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ob[i] = __float2bfloat16_rn(y[i] * r * rcp_approx(1.f + ex2(gt[i] * -LOG2E)));
    if (pass == 1 && ok && sg == 0)
      *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(bj) * p.Hq * HD + hq * HD + dp * 4) =
          *reinterpret_cast<const uint2*>(ob);
  }
#ifdef OKC_TL
  if (dbg) dbg[2] = gtimer();
#endif
}
bool pdl_supported() {
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major >= 9;
}
template <typename... Params, typename... Args>
void launch_k(bool pdl, void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl && pdl_supported() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
template <int L, int STAGES, bool PS1, int TG = 1, int MAXR = 255, bool MINI = false, bool HS = false, bool SA = false,
          int ST = 1, bool CY = false>
int main_per_sm() {
  constexpr int smem = MainCfg<L, STAGES, TG, ST, HS && L == 1>::SMEM + SMEM_ALIGN;
  auto kern = attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY>;
  static int per_sm = -1;
  if (per_sm < 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH,
                                                                 smem));
  }
  return per_sm;
}
template <int L, int STAGES, bool PS1, int TG, int MAXR, bool MINI, bool HS, bool SA, int ST, bool CY, bool PIL, bool FRM>
int main_resident() {
  constexpr int smem = MainCfg<L, STAGES, TG, ST, HS && L == 1>::SMEM + SMEM_ALIGN;
  static int resident = -1;
  if (resident < 0) {
    auto kern = attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, PIL, FRM>;
    int dev = 0, sms = 0, per_sm = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH,
                                                                 smem));
    resident = per_sm * sms;
  }
  return resident;
}
template <int L, int STAGES, bool PS1, int TG = 1, int MAXR = 255, bool MINI = false, bool HS = false, bool SA = false,
          int ST = 1, bool CY = false, bool FRA = false>
bool launch_main(Params p, int B) {
  constexpr int smem0 = MainCfg<L, STAGES, TG, ST, HS && L == 1>::SMEM + SMEM_ALIGN;
  static int resident = -1, sms = 0, smem_sm = 0, resv = 0;
  if (resident < 0) {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&resv, cudaDevAttrReservedSharedMemoryPerBlock, dev));
    resident = main_per_sm<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY>() * sms;
  }
  int smem = smem0;
  if (p.variant & 1073741824) {
    const int per_sm = resident / sms;
    const long long grid = (long long)p.nsplit * B * (HS ? p.Hkv : p.Hkv / 2);
    const int k = (int)((grid + sms - 1) / sms);
    const int pad = smem_sm / (k + 1) - resv + 1024;
    if (k < per_sm && pad > smem0) smem = pad;
  }
  const dim3 grid(p.nsplit, B, HS ? p.Hkv : p.Hkv / 2), block(MainCfg<L, STAGES, TG, ST, HS && L == 1>::NTH);
  const int ctas = static_cast<int>(grid.x * grid.y * grid.z);
  constexpr bool PILK = OKC_PRO_ILP && L != 1 && TG == 1;
  const bool pil = PILK && ctas <= sms;
  auto launch_fr_spread = [&](auto kern, Params q) {
    int bytes = smem0;
    if (p.variant & 1073741824) {
      int per = 0;
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, block.x, smem0));
      const int need = (ctas + sms - 1) / sms;
      const int padded = smem_sm / (need + 1) - resv + 1024;
      if (need < per && padded > smem0) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, padded));
        int actual = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&actual, kern, block.x, padded));
        if (actual * sms >= ctas) bytes = padded;
      }
    }
    launch_k(bool(p.variant & 1024), kern, grid, block, bytes, q);
  };
  if constexpr (FRA) {
    if (p.fr_nc) {
      Params q = p;
      q.cnt = nullptr;
      TORCH_CHECK(part_half_now < 0 || part_half_now == (main_ph<L, PS1, TG, MINI, ST, true>()), "FR: attn_part_half");
      if constexpr (PILK) {
        if (pil) {
          if (ctas <= main_resident<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY, true, true>() || p.fr_last) {
            launch_fr_spread(attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, true, true>, q);
            return true;
          }
        }
      }
      if (!pil && (ctas <= main_resident<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, ST, CY, false, true>() || p.fr_last)) {
        launch_fr_spread(attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, false, true>, q);
        return true;
      }
    }
  }
  TORCH_CHECK(part_half_now < 0 || part_half_now == (main_ph<L, PS1, TG, MINI, ST, false>()),
              "attn_part_half disagrees with attn_main's partials (FR's fallback on an FP16-partial route?)");
  p.fr_nc = 0;
#if OKC_BULKPART
  const bool fused = false;
#else
  const bool fused = !HS && p.cnt && (L == 1) && (B == 1) && p.nsplit * B * (p.Hkv / 2) <= resident;
#endif
  if (!fused) p.cnt = nullptr;
  if constexpr (PILK) {
    if (pil) {
      auto kern = attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY, true>;
      static int smem_set = 0;
      if (smem > smem_set) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        smem_set = smem;
      }
      launch_k(bool(p.variant & 1024), kern, grid, block, smem, p);
      return fused;
    }
  }
  if (smem != smem0)
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  launch_k(bool(p.variant & 1024), attn_main<L, STAGES, PS1, TG, MAXR, MINI, HS, SA, false, ST, CY>, grid, block, smem, p);
  return fused;
}
constexpr int CL_DSMEM = (MainCfg<1, 3, 2>::SMEM + 127) / 128 * 128 + CL_SMEM + SMEM_ALIGN;
static_assert(MainCfg<1, 3, 2>::SMEM == MainCfg<1, 3, 2, 1, true>::SMEM, "the head split's shared memory");
template <bool HS>
cudaLaunchConfig_t cl_config(const Params& p, int B, cudaLaunchAttribute* attr) {
  auto kern = attn_main<1, 3, true, 2, 255, false, HS, false, true>;
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, CL_DSMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.nsplit, B, HS ? p.Hkv : p.Hkv / 2);
  cfg.blockDim = dim3(MainCfg<1, 3, 2, 1, HS>::NTH);
  cfg.dynamicSmemBytes = CL_DSMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = p.nsplit;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}
template <bool HS>
void launch_main_cl(Params p, int B) {
  p.cnt = nullptr;
  p.fr_nc = 0;
  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = cl_config<HS>(p, B, attr);
  if ((p.variant & 1024) && pdl_supported()) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_main<1, 3, true, 2, 255, false, HS, false, true>, p));
}
#ifndef OKC_WS_STAGES
#define OKC_WS_STAGES 8
#endif
constexpr int WS_STAGES = OKC_WS_STAGES;
bool ws_supported() {
  static int ok = -1;
  if (ok < 0) {
    int dev = 0, major = 0, minor = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    ok = major == 9 && minor == 0;
  }
  return ok;
}
template <bool SK, int NC>
int ws_per_sm_k() {
  using C = WsCfg<WS_STAGES, SK, NC>;
  constexpr int smem = C::SMEM + SMEM_ALIGN;
  static int per_sm = -1;
  if (per_sm < 0) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_verify_ws<WS_STAGES, SK, NC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, attn_verify_ws<WS_STAGES, SK, NC>, C::NTH, smem));
  }
  return per_sm;
}
int ws_per_sm(int64_t variant) {
  return (variant & 65536) ? min(ws_per_sm_k<false, 4>(), ws_per_sm_k<true, 4>())
                           : min(ws_per_sm_k<false, 2>(), ws_per_sm_k<true, 2>());
}
#ifndef OKC_VT_SCH
#define OKC_VT_SCH 1
#endif
#ifndef OKC_VT_O16
#define OKC_VT_O16 1
#endif
constexpr int VT_BLK = 1120, VT_OB = OKC_VT_O16 ? 512 : 1024, VT_TX = VT_OB + 32;
constexpr float VT_MINIT = -1.0e30f;
struct VtParams {
  const int* seq_lens;
  const int* page_table;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const __nv_bfloat16* qkv;
  const int64_t* cache_loc;
  const float* inv_freq;
  __nv_bfloat16* out;
  float c2;
  int trig;
  int sg;
};
struct VtSmem {
  uint8_t kt[128 * 128];
  uint8_t vt[128 * 128];
  uint8_t pt[64 * 128];
  uint8_t mrb[16 * VT_BLK];
  float2 tab[256];
  float kdec[8 * 65];
  float qdec[4 * 65];
  float vdec[8 * 64];
  float pp[4 * 8];
  uint8_t qs[64 * 160];
  alignas(16) uint32_t nks[128 * 8];
  alignas(8) unsigned long long mb;
};
__device__ __forceinline__ void vt_cp4(uint32_t s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void vt_cp8(uint32_t s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ uint32_t vt_e4m3x2(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
}
__device__ __forceinline__ uint32_t vt_e4m3x2h(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
__device__ __forceinline__ float2 vt_f2(uint32_t e2) {
  const uint32_t h = f16x2_e4m3x2(e2);
  return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ uint32_t vt_ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t vt_prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ __half2 vt_h(uint32_t x) { return *reinterpret_cast<const __half2*>(&x); }
__device__ __forceinline__ uint32_t vt_u(__half2 x) { return *reinterpret_cast<const uint32_t*>(&x); }
__device__ __forceinline__ void vt_qk0(uint32_t (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15]), "=r"(d[16]), "=r"(d[17]), "=r"(d[18]), "=r"(d[19]), "=r"(d[20]), "=r"(d[21]), "=r"(d[22]), "=r"(d[23]), "=r"(d[24]), "=r"(d[25]), "=r"(d[26]), "=r"(d[27]), "=r"(d[28]), "=r"(d[29]), "=r"(d[30]), "=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
__device__ __forceinline__ void vt_qk1(uint32_t (&d)[32], const uint32_t (&a)[4], uint64_t b) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "{%32,%33,%34,%35}, %36, p, 1, 1;\n}"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
#ifndef OKC_VT_SPEC
#define OKC_VT_SPEC 0
#endif
#ifndef OKC_VT_EARLYP
#define OKC_VT_EARLYP 1
#endif
#ifndef OKC_VT_LS16
#define OKC_VT_LS16 2
#endif
#ifndef OKC_VT_PV4
#define OKC_VT_PV4 1
#endif
static_assert(!OKC_VT_O16 || OKC_VT_PV4, "OKC_VT_O16 pushes in OKC_VT_PV4's order");
#ifndef OKC_VT_F32
#define OKC_VT_F32 0
#endif
__device__ __forceinline__ void vt_qk_f32(float (&d)[64], const uint32_t (&a)[4], uint64_t b, int acc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "{%64,%65,%66,%67}, %68, p, 1, 1;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(acc));
}
__global__ void __launch_bounds__(256, 1) attn_vt_kernel(const VtParams p) {
#if OKC_WGMMA
  extern __shared__ uint8_t smem_raw[];
  uint8_t* const raw = smem_raw + ((1024 - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & 1023)) & 1023);
  VtSmem& sm = *reinterpret_cast<VtSmem*>(raw);
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(raw));
  const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, w = (tid >> 5) & 3, g = lane >> 2, t = lane & 3;
  const int hk = blockIdx.x >> 4, rank = blockIdx.x & 15, otok = rank >> 1, oh0 = 8 * hk + 4 * (rank & 1);
  constexpr int W = 36 * 64;
#if OKC_VT_SPEC
  const int seq_top = ld4_now(p.seq_lens);
  int gr[4];
  {
    const int gp0 = min(p.sg, max(0, p.sg - 2047) + rank * 128);
#pragma unroll
#if OKC_VT_HALF
    for (int k = 0; k < 2; ++k) gr[k] = ld4_now(p.page_table + min(gp0 + (tid >> 2) + 64 * k, p.sg + 7));
#else
    for (int k = 0; k < 4; ++k) gr[k] = ld4_now(p.page_table + min(gp0 + (tid >> 3) + 32 * k, p.sg + 7));
#endif
  }
#endif
  const uint32_t s_kt = sb + __builtin_offsetof(VtSmem, kt), s_vt = sb + __builtin_offsetof(VtSmem, vt), s_pt = sb + __builtin_offsetof(VtSmem, pt);
  const uint32_t s_mrb = sb + __builtin_offsetof(VtSmem, mrb), s_mb = sb + __builtin_offsetof(VtSmem, mb);
  uint8_t* const mrb = sm.mrb;
  __nv_bfloat162 gate = __float2bfloat162_rn(0.f);
  if (tid == 0) {
    mbar_init(s_mb, 1);
    fence_mbar_init_cluster();
    mbar_arrive_tx(s_mb, 16 * VT_TX);
  }
  cluster_arrive_relaxed();
#if OKC_VT_SPEC
  const int seq = seq_top;
#else
  const int seq = p.seq_lens[0];
#endif
  const int lo = max(0, seq - 2047), p0 = min(seq, lo + rank * 128), p1 = min(seq, p0 + 128);
  const bool some = p1 > p0;
  const float ifr = __ldg(p.inv_freq + lane);
  {
#if OKC_VT_HALF
    constexpr int GNR = 2, GRS = 64;
    const int gch = hk * 4 + (tid & 3), grs = tid >> 2;
#else
    constexpr int GNR = 4, GRS = 32;
    const int gch = tid & 7, grs = tid >> 3;
#endif
    int rws[GNR];
#pragma unroll
    for (int k = 0; k < GNR; ++k) {
      const int pos = p0 + grs + GRS * k;
#if OKC_VT_SPEC
      rws[k] = pos < p1 ? (seq == p.sg ? gr[k] : p.page_table[pos]) : -1;
#else
      rws[k] = pos < p1 ? p.page_table[pos] : -1;
#endif
    }
#pragma unroll
    for (int k = 0; k < GNR; ++k) {
      const int gi = grs + GRS * k, off = gi * 128 + ((gch ^ (gi & 7)) << 4);
      if (rws[k] >= 0) {
        cp_async16s(s_kt + off, p.k_cache + static_cast<size_t>(rws[k]) * 128 + gch * 16);
        cp_async16s(s_vt + off, p.v_cache + static_cast<size_t>(rws[k]) * 128 + gch * 16);
      } else {
        *reinterpret_cast<uint4*>(sm.kt + off) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sm.vt + off) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_commit();
    pdl_wait();
    if (p.trig == 0) pdl_trigger();
    if (wg == 0) {
      const int qrow = tid >> 1, qh = tid & 1;
      const uint8_t* qsrc = reinterpret_cast<const uint8_t*>(p.qkv) + 2 * (static_cast<size_t>(qrow >> 3) * W + (8 * hk + (qrow & 7)) * 64) + 64 * qh;
#pragma unroll
      for (int c = 0; c < 4; ++c) cp_async16s(sb + __builtin_offsetof(VtSmem, qs) + qrow * 160 + 64 * qh + 16 * c, qsrc + 16 * c);
      cp_commit();
      gate = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + static_cast<size_t>(otok) * W + (20 + oh0 + w) * 64 + 2 * lane);
    }
    if (wg == 1) {
      const uint32_t d = sb + __builtin_offsetof(VtSmem, nks) + (tid & 127) * 32;
  #pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int j = w + 4 * i;
        vt_cp4(d + 4 * i, p.qkv + static_cast<size_t>(j) * W + (16 + hk) * 64 + 2 * lane);
        vt_cp4(d + 8 + 4 * i, p.qkv + static_cast<size_t>(j) * W + (18 + hk) * 64 + 2 * lane);
      }
      vt_cp4(d + 16, p.qkv + static_cast<size_t>(otok) * W + (oh0 + w) * 64 + 2 * lane);
      vt_cp8(d + 24, p.cache_loc + otok);
      cp_commit();
    }
  }
  {
    float sn, cs;
    rope_sincos(static_cast<float>(seq + (tid >> 5)) * ifr, &sn, &cs);
    sm.tab[tid] = make_float2(cs, sn);
  }
  cp_wait<0>();
  __syncthreads();
  uint32_t qf[2][4];
  if (wg == 0) {
    float x[2][16];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int tok = 2 * w + e;
      float ss = 0.f;
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        const uint2 raw2 = *reinterpret_cast<const uint2*>(sm.qs + (8 * tok + g) * 160 + 32 * c4 + 8 * t);
        x[e][4 * c4 + 0] = bf16lo(raw2.x); x[e][4 * c4 + 1] = bf16hi(raw2.x);
        x[e][4 * c4 + 2] = bf16lo(raw2.y); x[e][4 * c4 + 3] = bf16hi(raw2.y);
#pragma unroll
        for (int i = 0; i < 4; ++i) ss += x[e][4 * c4 + i] * x[e][4 * c4 + i];
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4)
#pragma unroll
        for (int i2 = 0; i2 < 2; ++i2) {
          const float2 a = sm.tab[tok * 32 + 8 * c4 + 2 * t + i2];
#if OKC_PRO_O66
          const float ev = bf16_round(x[e][4 * c4 + 2 * i2] * rn), od = bf16_round(x[e][4 * c4 + 2 * i2 + 1] * rn);
          x[e][4 * c4 + 2 * i2] = bf16_round(ev * a.x - od * a.y);
          x[e][4 * c4 + 2 * i2 + 1] = bf16_round(ev * a.y + od * a.x);
#else
          const float ev = x[e][4 * c4 + 2 * i2] * rn, od = x[e][4 * c4 + 2 * i2 + 1] * rn;
          x[e][4 * c4 + 2 * i2] = ev * a.x - od * a.y;
          x[e][4 * c4 + 2 * i2 + 1] = ev * a.y + od * a.x;
#endif
        }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int c4 = 2 * ks + hi;
          qf[ks][e + 2 * hi] = vt_e4m3x2(x[e][4 * c4], x[e][4 * c4 + 1]) | (vt_e4m3x2(x[e][4 * c4 + 2], x[e][4 * c4 + 3]) << 16);
        }
  } else {
    const uint32_t* s = &sm.nks[(tid & 127) * 8];
    const int64_t crow = *reinterpret_cast<const int64_t*>(s + 6);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = w + 4 * i;
      const float kx = bf16lo(s[i]), ky = bf16hi(s[i]);
      float ks = kx * kx + ky * ky;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ks += __shfl_xor_sync(0xffffffffu, ks, o);
      const float rn = rsqrtf(ks * (1.f / 64.f) + RMS_EPS);
      const float2 a = sm.tab[j * 32 + lane];
#if OKC_PRO_O66
      const float kxn = bf16_round(kx * rn), kyn = bf16_round(ky * rn);
      const uint32_t k8 = vt_e4m3x2(bf16_round(kxn * a.x - kyn * a.y), bf16_round(kxn * a.y + kyn * a.x));
#else
      const uint32_t k8 = vt_e4m3x2((kx * a.x - ky * a.y) * rn, (kx * a.y + ky * a.x) * rn);
#endif
      const uint32_t v8 = vt_e4m3x2(bf16lo(s[2 + i]), bf16hi(s[2 + i]));
      if (j == otok && !(rank & 1)) {
        *reinterpret_cast<uint16_t*>(p.k_cache + crow * 128 + hk * 64 + 2 * lane) = static_cast<uint16_t>(k8);
        *reinterpret_cast<uint16_t*>(p.v_cache + crow * 128 + hk * 64 + 2 * lane) = static_cast<uint16_t>(v8);
      }
      const float2 kd = vt_f2(k8), vd = vt_f2(v8);
      sm.kdec[j * 65 + 2 * lane] = kd.x;
      sm.kdec[j * 65 + 2 * lane + 1] = kd.y;
      *reinterpret_cast<float2*>(sm.vdec + j * 64 + 2 * lane) = vd;
    }
    const float qx = bf16lo(s[4]), qy = bf16hi(s[4]);
    float qs2 = qx * qx + qy * qy;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs2 += __shfl_xor_sync(0xffffffffu, qs2, o);
    const float rn = rsqrtf(qs2 * (1.f / 64.f) + RMS_EPS);
    const float2 a = sm.tab[otok * 32 + lane];
#if OKC_PRO_O66
    const float qxn = bf16_round(qx * rn), qyn = bf16_round(qy * rn);
    const float2 qd = vt_f2(vt_e4m3x2(bf16_round(qxn * a.x - qyn * a.y), bf16_round(qxn * a.y + qyn * a.x)));
#else
    const float2 qd = vt_f2(vt_e4m3x2((qx * a.x - qy * a.y) * rn, (qx * a.y + qy * a.x) * rn));
#endif
    sm.qdec[w * 65 + 2 * lane] = qd.x;
    sm.qdec[w * 65 + 2 * lane + 1] = qd.y;
  }
  cp_wait<0>();
  fence_proxy_async();
  __syncthreads();
  cluster_wait();
  if (wg == 0) {
    float mref[2] = {VT_MINIT, VT_MINIT};
    float la = 0.f, lb = 0.f;
    if (some) {
#if OKC_VT_F32
      float sf[64];
#pragma unroll
      for (int i = 0; i < 64; ++i) sf[i] = 0.f;
      const uint32_t kb = s_kt + 64 * hk;
      wg_fence();
      vt_qk_f32(sf, qf[0], wg_desc(kb, 16, 1024, 1), 0);
      vt_qk_f32(sf, qf[1], wg_desc(kb + 32, 16, 1024, 1), 1);
      wg_commit();
      wg_wait0();
      const int low_a = seq + 2 * w - 2047, low_b = low_a + 1;
      if (p0 < low_b) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = p0 + 2 * t + e;
          if (pos < low_a) sf[e] = -INFINITY;
          if (pos < low_b) sf[2 + e] = -INFINITY;
        }
      }
      if (p0 + 128 > p1) {
#pragma unroll
        for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            if (p0 + 8 * j8 + 2 * t + e >= p1) {
              sf[4 * j8 + e] = -INFINITY;
              sf[4 * j8 + 2 + e] = -INFINITY;
            }
          }
      }
      float mxa = -INFINITY, mxb = -INFINITY;
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          mxa = fmaxf(mxa, sf[4 * j8 + e]);
          mxb = fmaxf(mxb, sf[4 * j8 + 2 + e]);
        }
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
      mxa *= p.c2;
      mxb *= p.c2;
      if (mxa > -1.0e29f) mref[0] = mxa - 8.f;
      if (mxb > -1.0e29f) mref[1] = mxb - 8.f;
      const float ba = mref[0] > -1.0e29f ? mref[0] : 0.f, bb = mref[1] > -1.0e29f ? mref[1] : 0.f;
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          sf[4 * j8 + e] = ex2(fmaf(sf[4 * j8 + e], p.c2, -ba));
          sf[4 * j8 + 2 + e] = ex2(fmaf(sf[4 * j8 + 2 + e], p.c2, -bb));
          la += sf[4 * j8 + e];
          lb += sf[4 * j8 + 2 + e];
        }
      const int ra = 16 * w + g, rb = ra + 8;
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const float* s0 = sf + 8 * jj;
        const uint32_t wa = e4m3x4(s0[0], s0[1], s0[4], s0[5]), wb = e4m3x4(s0[2], s0[3], s0[6], s0[7]);
        *reinterpret_cast<uint32_t*>(sm.pt + ra * 128 + ((jj ^ (ra & 7)) << 4) + 4 * t) = wa;
        *reinterpret_cast<uint32_t*>(sm.pt + rb * 128 + ((jj ^ (rb & 7)) << 4) + 4 * t) = wb;
      }
#else
      uint32_t sc[32];
      const uint32_t kb = s_kt + 64 * hk;
      wg_fence();
      vt_qk0(sc, qf[0], wg_desc(kb, 16, 1024, 1));
      vt_qk1(sc, qf[1], wg_desc(kb + 32, 16, 1024, 1));
      wg_commit();
      wg_wait0();
      const int low_a = seq + 2 * w - 2047, low_b = low_a + 1;
      if (p0 < low_b) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = p0 + 2 * t + e;
          const uint32_t keep = e ? 0x0000ffffu : 0xffff0000u, neg = e ? 0xfc000000u : 0x0000fc00u;
          if (pos < low_a) sc[0] = (sc[0] & keep) | neg;
          if (pos < low_b) sc[1] = (sc[1] & keep) | neg;
        }
      }
      if (p0 + 128 > p1) {
#pragma unroll
        for (int j8 = 0; j8 < 16; ++j8)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint32_t keep = e ? 0x0000ffffu : 0xffff0000u, neg = e ? 0xfc000000u : 0x0000fc00u;
            if (p0 + 8 * j8 + 2 * t + e >= p1) {
              sc[2 * j8] = (sc[2 * j8] & keep) | neg;
              sc[2 * j8 + 1] = (sc[2 * j8 + 1] & keep) | neg;
            }
          }
      }
      __half2 ma = vt_h(sc[0]), mb2 = vt_h(sc[1]);
#pragma unroll
      for (int j8 = 1; j8 < 16; ++j8) {
        ma = __hmax2(ma, vt_h(sc[2 * j8]));
        mb2 = __hmax2(mb2, vt_h(sc[2 * j8 + 1]));
      }
      float mxa = fmaxf(__low2float(ma), __high2float(ma)), mxb = fmaxf(__low2float(mb2), __high2float(mb2));
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
      mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
      mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
      mxa *= p.c2;
      mxb *= p.c2;
      if (mxa > -1.0e29f) mref[0] = ceilf(mxa * 8.f) * 0.125f - 8.f;
      if (mxb > -1.0e29f) mref[1] = ceilf(mxb * 8.f) * 0.125f - 8.f;
#if OKC_VT_SCH
      const __half2 c8h = __float2half2_rn(8.f * p.c2), lo2 = __float2half2_rn(1024.f);
      constexpr bool VG = OKC_F16_GUARD == 1;
      bool bigl = false;
      const __half2 ba = __float2half2_rn(mref[0] > -1.0e29f ? 1080.f - 8.f * (VG ? f16_mo(mref[0], bigl) : mref[0]) : -60000.f);
      const __half2 bb = __float2half2_rn(mref[1] > -1.0e29f ? 1080.f - 8.f * (VG ? f16_mo(mref[1], bigl) : mref[1]) : -60000.f);
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8) {
        sc[2 * j8] = vt_u(__hmax2(__hfma2(vt_h(sc[2 * j8]), c8h, ba), lo2));
        sc[2 * j8 + 1] = vt_u(__hmax2(__hfma2(vt_h(sc[2 * j8 + 1]), c8h, bb), lo2));
      }
      if (VG && __any_sync(0xffffffffu, bigl)) {
#pragma unroll
        for (int i = 0; i < 32; ++i) sc[i] = f16_cap(sc[i]);
      }
#else
      const __half2 c1h = __float2half2_rn(p.c2);
      const __half2 ba = __float2half2_rn(mref[0] > -1.0e29f ? -mref[0] : -60000.f);
      const __half2 bb = __float2half2_rn(mref[1] > -1.0e29f ? -mref[1] : -60000.f);
#pragma unroll
      for (int j8 = 0; j8 < 16; ++j8) {
        sc[2 * j8] = vt_ex2h2(vt_u(__hfma2(vt_h(sc[2 * j8]), c1h, ba)));
        sc[2 * j8 + 1] = vt_ex2h2(vt_u(__hfma2(vt_h(sc[2 * j8 + 1]), c1h, bb)));
      }
#endif
      const int ra = 16 * w + g, rb = ra + 8;
#if OKC_VT_EARLYP
      uint32_t pw[8][2];
#endif
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
#if OKC_VT_SCH
        const uint32_t wa = vt_prmt(sc[4 * jj], sc[4 * jj + 2], 0x6420), wb = vt_prmt(sc[4 * jj + 1], sc[4 * jj + 3], 0x6420);
#else
        const uint32_t wa = vt_e4m3x2h(sc[4 * jj]) | (vt_e4m3x2h(sc[4 * jj + 2]) << 16);
        const uint32_t wb = vt_e4m3x2h(sc[4 * jj + 1]) | (vt_e4m3x2h(sc[4 * jj + 3]) << 16);
#endif
        *reinterpret_cast<uint32_t*>(sm.pt + ra * 128 + ((jj ^ (ra & 7)) << 4) + 4 * t) = wa;
        *reinterpret_cast<uint32_t*>(sm.pt + rb * 128 + ((jj ^ (rb & 7)) << 4) + 4 * t) = wb;
#if OKC_VT_EARLYP
        pw[jj][0] = wa;
        pw[jj][1] = wb;
      }
      fence_proxy_async();
      __threadfence_block();
      asm volatile("bar.arrive 1, 256;" ::: "memory");
#if OKC_VT_LS16
      {
        __half2 ha[4], hb[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          ha[q] = __hadd2(__hadd2(vt_h(f16x2_e4m3x2(pw[2 * q][0])), vt_h(f16x2_e4m3x2(pw[2 * q][0] >> 16))),
                          __hadd2(vt_h(f16x2_e4m3x2(pw[2 * q + 1][0])), vt_h(f16x2_e4m3x2(pw[2 * q + 1][0] >> 16))));
          hb[q] = __hadd2(__hadd2(vt_h(f16x2_e4m3x2(pw[2 * q][1])), vt_h(f16x2_e4m3x2(pw[2 * q][1] >> 16))),
                          __hadd2(vt_h(f16x2_e4m3x2(pw[2 * q + 1][1])), vt_h(f16x2_e4m3x2(pw[2 * q + 1][1] >> 16))));
        }
#if OKC_VT_LS16 == 2
        ha[0] = __hadd2(__hadd2(ha[0], ha[1]), __hadd2(ha[2], ha[3]));
        hb[0] = __hadd2(__hadd2(hb[0], hb[1]), __hadd2(hb[2], hb[3]));
        constexpr int NQ = 1;
#else
        constexpr int NQ = 4;
#endif
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          const float2 fa = __half22float2(ha[q]), fb = __half22float2(hb[q]);
          la += fa.x + fa.y;
          lb += fb.x + fb.y;
        }
      }
#endif
#pragma unroll
      for (int jj = 0; jj < 8 * !OKC_VT_LS16; ++jj) {
        const uint32_t wa = pw[jj][0], wb = pw[jj][1];
#endif
        const float2 a0 = vt_f2(wa), a1 = vt_f2(wa >> 16), b0 = vt_f2(wb), b1 = vt_f2(wb >> 16);
        la += a0.x + a0.y + a1.x + a1.y;
        lb += b0.x + b0.y + b1.x + b1.y;
      }
#endif
    }
#if OKC_VT_EARLYP && !OKC_VT_F32
    else {
      asm volatile("bar.arrive 1, 256;" ::: "memory");
    }
#endif
    la += __shfl_xor_sync(0xffffffffu, la, 1);
    la += __shfl_xor_sync(0xffffffffu, la, 2);
    lb += __shfl_xor_sync(0xffffffffu, lb, 1);
    lb += __shfl_xor_sync(0xffffffffu, lb, 2);
#if OKC_VT_O8
    if (t == 0) {
      sm.lrow[16 * w + g] = la;
      sm.lrow[16 * w + g + 8] = lb;
    }
    asm volatile("bar.arrive 3, 256;" ::: "memory");
#endif
#if !(OKC_VT_EARLYP && !OKC_VT_F32)
    fence_proxy_async();
    __threadfence_block();
    asm volatile("bar.arrive 1, 256;" ::: "memory");
#endif
    if (p.trig == 1) pdl_trigger();
    if (t == 0) {
      const int own_a = 4 * w + (g >> 2), own_b = own_a + 2, rib = g & 3;
      const uint32_t mslot = s_mrb + rank * VT_BLK + 1088 + rib * 4;
      const uint32_t da = cluster_map(mslot, own_a), ba2 = cluster_map(s_mb, own_a);
      const uint32_t db = cluster_map(mslot, own_b), bb2 = cluster_map(s_mb, own_b);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(da), "f"(mref[0]), "r"(ba2) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(db), "f"(mref[1]), "r"(bb2) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(da + 16), "f"(la), "r"(ba2) : "memory");
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(db + 16), "f"(lb), "r"(bb2) : "memory");
    }
    float nm, nl, no0 = 0.f, no1 = 0.f;
    {
      const int j = lane & 7, dq = 16 * (lane >> 3);
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) d += sm.qdec[w * 65 + dq + i] * sm.kdec[j * 65 + dq + i];
      d += __shfl_xor_sync(0xffffffffu, d, 8);
      d += __shfl_xor_sync(0xffffffffu, d, 16);
      const float sj = j <= otok ? p.c2 * d : VT_MINIT;
      float mx = sj;
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      const float pj = j <= otok ? ex2(sj - mx) : 0.f;
      float sl = pj;
      sl += __shfl_xor_sync(0xffffffffu, sl, 1);
      sl += __shfl_xor_sync(0xffffffffu, sl, 2);
      sl += __shfl_xor_sync(0xffffffffu, sl, 4);
      nm = mx;
      nl = sl;
      if (lane < 8) sm.pp[w * 8 + lane] = pj;
      __syncwarp();
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        const float q2 = sm.pp[w * 8 + jj];
        const float2 v = *reinterpret_cast<const float2*>(sm.vdec + jj * 64 + 2 * lane);
        no0 += q2 * v.x;
        no1 += q2 * v.y;
      }
    }
    mbar_wait(s_mb, 0);
    {
      const int sl = lane & 15;
      const float ms = *reinterpret_cast<const float*>(mrb + sl * VT_BLK + 1088 + w * 4);
      const float ls = *reinterpret_cast<const float*>(mrb + sl * VT_BLK + 1104 + w * 4);
      float m = fmaxf(ms, nm);
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      const float ws = ex2(ms - m);
      float l2 = ls * ws;
#if OKC_VT_O8
      const float wsl = l2;
#endif
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) l2 += __shfl_xor_sync(0xffffffffu, l2, o);
      const float wn = ex2(nm - m);
      l2 += nl * wn;
      float b0 = no0 * wn, b1 = no1 * wn;
#pragma unroll
      for (int src = 0; src < 16; ++src) {
#if OKC_VT_O8
        const float wt = __shfl_sync(0xffffffffu, wsl, src);
        const float2 ov = vt_f2(*reinterpret_cast<const uint16_t*>(mrb + src * VT_BLK + (w >> 1) * 128 + 4 * lane + 2 * (w & 1)));
#elif OKC_VT_O16
        const float wt = __shfl_sync(0xffffffffu, ws, src) * 512.f;
        const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(mrb + src * VT_BLK + (w >> 1) * 256 + 8 * lane + 4 * (w & 1)));
#elif OKC_VT_PV4
        const float wt = __shfl_sync(0xffffffffu, ws, src);
        const float2 ov = *reinterpret_cast<const float2*>(mrb + src * VT_BLK + (w >> 1) * 512 + 16 * lane + 8 * (w & 1));
#else
        const float wt = __shfl_sync(0xffffffffu, ws, src);
        const float2 ov = *reinterpret_cast<const float2*>(mrb + src * VT_BLK + w * 272 + 8 * lane);
#endif
        b0 += ov.x * wt;
        b1 += ov.y * wt;
      }
      const float inv = rcp_approx(l2);
#if OKC_PRO_O66
      b0 = bf16_round(b0 * inv);
      b1 = bf16_round(b1 * inv);
#else
      b0 *= inv;
      b1 *= inv;
#endif
      float ss = b0 * b0 + b1 * b1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float rn = rsqrtf(ss * (1.f / 64.f) + RMS_EPS);
      const float2 gf = __bfloat1622float2(gate);
      *reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(otok) * (16 * 64) + (oh0 + w) * 64 + 2 * lane) =
          __floats2bfloat162_rn(b0 * rn * rcp_approx(1.f + ex2(gf.x * -LOG2E)), b1 * rn * rcp_approx(1.f + ex2(gf.y * -LOG2E)));
    }
  } else {
    float o[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
    uint32_t va[4][4];
    if (some) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int key = 32 * ks + 8 * (lane >> 3) + (lane & 7);
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                     : "r"(s_vt + key * 128 + ((4 * hk + w) ^ (key & 7)) * 16));
        va[ks][0] = vt_prmt(r0, r1, 0x6420);
        va[ks][1] = vt_prmt(r0, r1, 0x7531);
        va[ks][2] = vt_prmt(r2, r3, 0x6420);
        va[ks][3] = vt_prmt(r2, r3, 0x7531);
      }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (some) {
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wgmma_e4m3_n64(o, va[ks], wg_desc(s_pt + 32 * ks, 16, 1024, 1), ks != 0);
      wg_commit();
      wg_wait0();
    }
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int own = 2 * jj + (t >> 1);
      const uint32_t bar = cluster_map(s_mb, own);
#if OKC_VT_O16
      {
        const __half2 h0 = __floats2half2_rn(o[4 * jj] * (1.f / 512.f), o[4 * jj + 2] * (1.f / 512.f));
        const __half2 h1 = __floats2half2_rn(o[4 * jj + 1] * (1.f / 512.f), o[4 * jj + 3] * (1.f / 512.f));
        const uint32_t dst = cluster_map(s_mrb + rank * VT_BLK + (t & 1) * 256 + (8 * w + g) * 8, own);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];" ::"r"(dst),
                     "r"(vt_u(h0)), "r"(vt_u(h1)), "r"(bar) : "memory");
      }
      continue;
#endif
#if OKC_VT_PV4
      const uint32_t dst = cluster_map(s_mrb + rank * VT_BLK + (t & 1) * 512 + (8 * w + g) * 16, own);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(dst),
                   "f"(o[4 * jj]), "f"(o[4 * jj + 2]), "f"(o[4 * jj + 1]), "f"(o[4 * jj + 3]), "r"(bar) : "memory");
      continue;
#endif
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int rib = 2 * (t & 1) + e;
        const uint32_t dst = cluster_map(s_mrb + rank * VT_BLK + rib * 272 + (16 * w + 2 * g) * 4, own);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1,%2}, [%3];" ::"r"(dst), "f"(o[4 * jj + e]),
                     "f"(o[4 * jj + 2 + e]), "r"(bar) : "memory");
      }
    }
  }
#endif
}
}
int64_t attn_per_sm(int64_t L, int64_t page_size, int64_t variant) {
  using namespace attn_ns;
  const int stages = (variant >> 1) & 3;
  if (page_size != 1) return L == 1 ? main_per_sm<1, 4, false>() : main_per_sm<8, 4, false>();
  if (L == 8 && page_size == 1 && ws_supported() && (variant & 64)) return ws_per_sm(variant);
  if (L == 1 && (variant & 262144)) return main_per_sm<1, 3, true, 1, 255, false, false, true>();
  if (stages == 1) return L == 1 ? main_per_sm<1, 3, true>() : main_per_sm<8, 3, true>();
  return L == 1 ? main_per_sm<1, 4, true>() : main_per_sm<8, 4, true>();
}
int64_t attn_part_half(int64_t L, int64_t page_size, int64_t variant, int64_t fr_nc, int64_t nsplit) {
  using namespace attn_ns;
  if (!OKC_F16R || L != 8 || page_size != 1) return 0;
  if (ws_supported() && (variant & 64)) return 1;
  if ((variant & 524288) && ws_supported()) return OKC_F16R == 2;
  if (variant & 16) return 1;
  if (OKC_F16R == 1) return 0;
  if (variant & 128) return (variant & 8192) ? 1 : 0;
  return fr_nc && nsplit <= FR_MAXSPLIT ? 0 : 1;
}
int64_t attn_max_clusters(int64_t nsplit) {
  using namespace attn_ns;
  if (!ws_supported() || nsplit < 1 || nsplit > 16) return 0;
  Params p{};
  p.nsplit = nsplit;
  p.rnp = static_cast<unsigned>((1ull << 32) / static_cast<unsigned>(nsplit) + 1);
  p.Hkv = 2;
  cudaLaunchAttribute attr[1];
  const cudaLaunchConfig_t cfg = cl_config<false>(p, 1, attr);
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&n, attn_main<1, 3, true, 2, 255, false, false, false, true>, &cfg));
  return n;
}
void attn_combine_fwd(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor qkv, torch::Tensor gate,
                      torch::Tensor v_scale, torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv,
                      int64_t nsplit, int64_t variant) {
  using namespace attn_ns;
  CParams cp;
  const bool ph = part_o.scalar_type() == at::kHalf;
  TORCH_CHECK(ph ? OKC_F16R : part_o.scalar_type() == at::kFloat, "part_o: FP16 (OKC_F16R) or FP32");
  cp.part_o = part_o.data_ptr();
  cp.part_ml = part_ml.data_ptr<float>();
  cp.qkv = qkv.numel() ? reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()) : nullptr;
  cp.gate = gate.numel() ? reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()) : nullptr;
  cp.v_scale = v_scale.data_ptr<float>();
  cp.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  cp.rows = B * L * Hq;
  cp.L = L;
  cp.Hq = Hq;
  cp.Hkv = Hkv;
  cp.np = nsplit;
  cp.dbg = nullptr;
  cp.trig = (int)((variant >> 32) & 3);
  const int np = cp.np;
  auto lean = [&](auto hc) -> bool {
    constexpr bool H = decltype(hc)::value;
    if (variant & 131072) {
      if (np <= 16) { launch_k(true, attn_combine3<1, 8, 16, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
      if (np <= 24) { launch_k(true, attn_combine3<1, 8, 24, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
      if (np <= 32) { launch_k(true, attn_combine3<1, 8, 32, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
    }
    if (np <= 4) { launch_k(true, attn_combine3<1, 8, 4, H>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return true; }
    if (np <= 8) { launch_k(true, attn_combine3<2, 4, 4, H>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return true; }
#if OKC_COMBINE_SHF & 2
    if (false)
#endif
    if (np <= 16 && cp.rows <= 512) { launch_k(true, attn_combine3<8, 1, 2, H>, dim3(cp.rows), dim3(128), 0, cp); return true; }
    if (np <= 16) { launch_k(true, attn_combine3<2, 4, 8, H>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return true; }
    if (np <= 32) { launch_k(true, attn_combine3<8, 1, 4, H>, dim3(cp.rows), dim3(128), 0, cp); return true; }
#if OKC_COMBINE_SHF & 2
    if (np <= 34) { launch_k(true, attn_combine3<2, 4, 17, H>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return true; }
#endif
    if (np <= 40) { launch_k(true, attn_combine3<8, 2, 5, H>, dim3((cp.rows + 1) / 2), dim3(256), 0, cp); return true; }
    if (np <= 64) { launch_k(true, attn_combine3<8, 2, 8, H>, dim3((cp.rows + 1) / 2), dim3(256), 0, cp); return true; }
    if (np <= 128) { launch_k(true, attn_combine3<16, 1, 8, H>, dim3(cp.rows), dim3(256), 0, cp); return true; }
    if (np <= 288) { launch_k(true, attn_combine3<32, 1, 9, H>, dim3(cp.rows), dim3(512), 0, cp); return true; }
    return false;
  };
  if (variant & 32768) {
#if OKC_F16R
    if (ph ? lean(std::true_type()) : lean(std::false_type())) return;
#else
    if (lean(std::false_type())) return;
#endif
  }
  TORCH_CHECK(!ph, "FP16 partials: the lean combine only (<= 288 partials)");
  if (!(variant & 32)) {
  if (np <= 4) { launch_k(true, attn_combine2<1, 8, 4>, dim3((cp.rows + 7) / 8), dim3(128), 0, cp); return; }
  if (np <= 8) { launch_k(true, attn_combine2<2, 4, 4>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return; }
  if (np <= 16 && cp.rows <= 512) { launch_k(true, attn_combine2<4, 2, 4>, dim3((cp.rows + 1) / 2), dim3(128), 0, cp); return; }
  if (np <= 16) { launch_k(true, attn_combine2<2, 4, 8>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp); return; }
  if (np <= 32) { launch_k(true, attn_combine2<8, 1, 4>, dim3(cp.rows), dim3(128), 0, cp); return; }
  if (np <= 64) { launch_k(true, attn_combine2<8, 2, 8>, dim3((cp.rows + 1) / 2), dim3(256), 0, cp); return; }
  if (np <= 128) { launch_k(true, attn_combine2<16, 1, 8>, dim3(cp.rows), dim3(256), 0, cp); return; }
  if (np <= 288) { launch_k(true, attn_combine2<32, 1, 9>, dim3(cp.rows), dim3(512), 0, cp); return; }
  }
  if (np <= 8) launch_k(true, attn_combine<2, 4>, dim3((cp.rows + 3) / 4), dim3(128), 0, cp);
  else if (np <= 32) launch_k(true, attn_combine<8, 1>, dim3(cp.rows), dim3(128), 0, cp);
  else if (np <= 128) launch_k(true, attn_combine<16, 1>, dim3(cp.rows), dim3(256), 0, cp);
  else launch_k(true, attn_combine<32, 1>, dim3(cp.rows), dim3(512), 0, cp);
}
void attn_vt(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
             torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double c2, int64_t trig, bool pdl) {
  attn_ns::VtParams p;
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.c2 = static_cast<float>(c2);
  p.trig = static_cast<int>(trig);
  p.sg = static_cast<int>(page_table.size(1)) - 8;
  constexpr int smem = sizeof(attn_ns::VtSmem) + 1024;
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_ns::attn_vt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_ns::attn_vt_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(32, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 16;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_ns::attn_vt_kernel, p));
}
void attn_fwd(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
              torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_ml,
              torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
              int64_t nsplit, int64_t rope, double sm_scale, int64_t G, int64_t variant, torch::Tensor dbg,
              torch::Tensor cnt, torch::Tensor gate, int64_t qkv_stride, bool only_main, torch::Tensor fr_o,
              torch::Tensor fr_l, torch::Tensor fr_cnt, torch::Tensor fr_mask, int64_t fr_nc, int64_t fr_last) {
  using namespace attn_ns;
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.positions = positions.data_ptr<int64_t>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = rope ? inv_freq.data_ptr<float>() : nullptr;
  const bool ph = attn_part_half(L, page_size, variant, fr_nc, nsplit);
  TORCH_CHECK(part_o.scalar_type() == (ph ? at::kHalf : at::kFloat), "part_o: FP16 on attn_part_half's routes, else FP32");
  part_half_now = ph;
  p.part_o = part_o.data_ptr();
  p.part_ml = part_ml.data_ptr<float>();
  p.B = B;
  p.Hq = Hq;
  p.Hkv = Hkv;
  p.page_size = page_size;
  p.max_pages = page_table.size(1);
  p.window = window;
  p.kv_rows = static_cast<int>(k_cache.numel() / (Hkv * 64));
  p.nsplit = nsplit;
  p.rnp = static_cast<unsigned>((1ull << 32) / static_cast<unsigned>(nsplit) + 1);
  p.rope = rope;
  p.sm_scale = sm_scale;
  p.variant = variant;
  p.lead = (int)((variant >> 40) & 255);
  p.dbg = dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr()) : nullptr;
  p.cnt = cnt.numel() ? cnt.data_ptr<int>() : nullptr;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.qkv_stride = (int)qkv_stride;
  TORCH_CHECK(fr_nc >= 0 && fr_nc <= FR_MAXNC && (fr_nc & (fr_nc - 1)) == 0, "FR copies: 0 or a power of 2 <= 8");
  p.fr_nc = fr_nc && page_size == 1 && nsplit <= FR_MAXSPLIT ? static_cast<int>(fr_nc) : 0;
  TORCH_CHECK(!(OKC_PRO_O69 && p.fr_nc && rope), "FR: full layers, no RoPE (O69: its build has no RoPE code)");
  TORCH_CHECK(!(p.fr_nc && gate.numel()), "FR: the gate logits are read from qkv");
  p.fr_last = static_cast<int>(fr_last);
  p.fr_o = fr_nc ? fr_o.data_ptr<float>() : nullptr;
  p.fr_l = fr_nc ? fr_l.data_ptr<float>() : nullptr;
  p.fr_cnt = fr_nc ? reinterpret_cast<unsigned*>(fr_cnt.data_ptr<int>()) : nullptr;
  p.fr_mask = fr_nc ? reinterpret_cast<unsigned*>(fr_mask.data_ptr<int>()) : nullptr;
  const bool ps1 = page_size == 1;
  const int stages = (variant >> 1) & 3;
  TORCH_CHECK(L == 1 || L == 8, "q_len must be 1 or 8");
  bool fused;
  int64_t pslots = nsplit;
  if (!ps1) {
    if (L == 1) fused = launch_main<1, 4, false>(p, B);
    else fused = launch_main<8, 4, false>(p, B);
  } else if (L == 1) {
    if (variant & 16384) {
      TORCH_CHECK(ws_supported() && (variant & 16) && !(variant & 262144) && nsplit >= 1 && nsplit <= 16,
                  "cluster merge: decode tile groups, 1..16 splits, sm_90a");
      if (variant & 524288) launch_main_cl<true>(p, B);
      else launch_main_cl<false>(p, B);
      return;
    }
    TORCH_CHECK(!(variant & 512) || (window == 0 && !(OKC_PRO_O69 && rope) && (variant & 262144)),
                "cyclic splits: full layers (O69: no RoPE), the swapped-operand step");
    TORCH_CHECK(!(variant & 524288) || ((variant & 16) && !(variant & (262144 | 512))),
                "head split decode: tile groups, no SA / CY");
    if (variant & 512) {
      if (variant & 16) fused = launch_main<1, 3, true, 2, 255, false, false, true, 1, true>(p, B);
      else fused = launch_main<1, 3, true, 1, 255, false, false, true, 1, true, true>(p, B);
    } else if (variant & 524288) fused = launch_main<1, 3, true, 2, 255, false, true>(p, B);
    else if ((variant & 16) && (variant & 262144)) fused = launch_main<1, 3, true, 2, 255, false, false, true>(p, B);
    else if (variant & 262144) fused = launch_main<1, 3, true, 1, 255, false, false, true, 1, false, true>(p, B);
    else if (variant & 16) fused = launch_main<1, 3, true, 2>(p, B);
    else if (stages == 1) fused = launch_main<1, 3, true>(p, B);
    else if (stages == 2) fused = launch_main<1, 2, true>(p, B);
    else if (stages == 3) fused = launch_main<1, 5, true>(p, B);
    else fused = launch_main<1, 4, true>(p, B);
  } else if (ws_supported() && (variant & 64)) {
    const int per_sm = ws_per_sm(variant);
    p.cnt = nullptr;
    p.fr_nc = 0;
    fused = false;
    static int sms = 0;
    if (!sms) {
      int dev = 0;
      C10_CUDA_CHECK(cudaGetDevice(&dev));
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    }
    const int ctas = per_sm * sms;
    const bool balanced = !(variant & 268435456) && B * (p.Hkv / 2) <= 32 && B * (p.Hkv / 2) <= ctas;
    const dim3 grid = balanced ? dim3(ctas) : dim3(p.nsplit, B, p.Hkv / 2);
    const bool sk = balanced && (variant & 2048);
    if (variant & 65536) {
      pslots = OKC_NC4MERGE ? nsplit + 1 : 2 * nsplit;
      if (sk) launch_k(bool(p.variant & 1024), attn_verify_ws<WS_STAGES, true, 4>, grid, dim3(640), WsCfg<WS_STAGES, true, 4>::SMEM + SMEM_ALIGN, p);
      else launch_k(bool(p.variant & 1024), attn_verify_ws<WS_STAGES, false, 4>, grid, dim3(640), WsCfg<WS_STAGES, false, 4>::SMEM + SMEM_ALIGN, p);
    } else if (sk) {
      launch_k(bool(p.variant & 1024), attn_verify_ws<WS_STAGES, true>, grid, dim3(384), WsCfg<WS_STAGES, true>::SMEM + SMEM_ALIGN, p);
    } else {
      launch_k(bool(p.variant & 1024), attn_verify_ws<WS_STAGES, false>, grid, dim3(384), WsCfg<WS_STAGES, false>::SMEM + SMEM_ALIGN, p);
    }
  } else if ((variant & 524288) && ws_supported()) {
    fused = launch_main<8, 3, true, 1, 255, false, true>(p, B);
  } else {
    if (variant & 16) {
      TORCH_CHECK(!(variant & 512) || (window == 0 && !(OKC_PRO_O69 && rope) && nsplit > 8 && !(variant & 8192)),
                  "cyclic splits: full layers (O69: no RoPE), > 8 splits, no mini-step");
      if (variant & 512) fused = launch_main<8, 3, true, 2, 255, false, false, false, 1, true>(p, B);
      else if (nsplit <= 8 && (variant & 8192)) fused = launch_main<8, 3, true, 2, 112, true>(p, B);
      else if (nsplit <= 8) fused = launch_main<8, 3, true, 2, 112>(p, B);
      else fused = launch_main<8, 3, true, 2>(p, B);
    } else if (variant & 128) {
      TORCH_CHECK(ws_supported(), "two-tile verify steps: sm_90a");
      if (variant & 8192) fused = launch_main<8, 3, true, 1, 255, true, false, false, 2>(p, B);
      else if (p.fr_nc) fused = launch_main<8, 3, true, 1, 255, false, false, false, 2, false, true>(p, B);
      else fused = launch_main<8, 3, true, 1, 255, false, false, false, 2>(p, B);
    } else if (variant & 512) {
      TORCH_CHECK(window == 0 && !(OKC_PRO_O69 && rope) && nsplit > 8, "cyclic splits: full layers, > 8 splits");
      fused = launch_main<8, OKC_CY_STAGES, true, 1, 255, false, false, false, 1, true, true>(p, B);
    } else if (p.fr_nc) {
      fused = launch_main<8, 3, true, 1, 255, false, false, false, 1, false, true>(p, B);
    } else if (stages == 1) fused = launch_main<8, 3, true>(p, B);
    else if (stages == 2) fused = launch_main<8, 6, true>(p, B);
    else if (stages == 3) fused = launch_main<8, 5, true>(p, B);
    else if (variant & 8192) fused = launch_main<8, 3, true, 1, 255, true>(p, B);
    else fused = launch_main<8, 4, true>(p, B);
  }
  if (fused || only_main) return;
  attn_combine_fwd(part_o, part_ml, qkv, gate, v_scale, out, B, L, Hq, Hkv, pslots, variant);
}
// ==== MOE ====
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#ifndef OPTB_NW_HELPERS
#define OPTB_NW_HELPERS
__device__ __forceinline__ float nw1(unsigned u) { return 1.f + __uint_as_float(u); }
__device__ __forceinline__ float4 nw4(const void* p) {
  const uint2 r = __ldg(reinterpret_cast<const uint2*>(p));
  return make_float4(nw1(r.x << 16), nw1(r.x & 0xFFFF0000u), nw1(r.y << 16), nw1(r.y & 0xFFFF0000u));
}
__device__ __forceinline__ float2 nw2(const void* p) {
  const unsigned r = __ldg(reinterpret_cast<const unsigned*>(p));
  return make_float2(nw1(r << 16), nw1(r & 0xFFFF0000u));
}
__device__ __forceinline__ float nw1l(const __nv_bfloat16* p) {
  return 1.f + __bfloat162float(__ldg(p));
}
struct NwP {
  void* p;
  operator const __nv_bfloat16*() const { return reinterpret_cast<const __nv_bfloat16*>(p); }
  operator const float*() const { return reinterpret_cast<const float*>(p); }
};
#endif
namespace moe_ns {
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
__device__ __forceinline__ uint32_t bf16x2_fma0(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void place6(uint32_t q, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t d = __funnelshift_r(q, q, 6);
  a[0] = q & M;
  a[1] = (q << 4) & M;
  a[2] = d & M;
  a[3] = lop3_or_and((q << 6) & 0x00400040u, d << 4, 0x81808180u);
}
__device__ __forceinline__ void dequant(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t (&a)[4]) {
  uint32_t p[4];
  place6(q, p);
  a[0] = bf16x2_fma0(p[0], sg);
  a[1] = bf16x2_fma0(p[1], sg8);
  a[2] = bf16x2_fma0(p[2], sg);
  a[3] = bf16x2_fma0(p[3], sg8);
}
__device__ __forceinline__ uint32_t bf16x2_mul_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 b;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 b, {l, l};\n\t"
      "fma.rn.bf16x2 %0, %1, b, %3;\n\t}" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ uint32_t bf16x2_mul_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 b;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 b, {h, h};\n\t"
      "fma.rn.bf16x2 %0, %1, b, %3;\n\t}" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
__device__ __forceinline__ void dequant_sp(uint32_t q, uint32_t s, uint32_t (&a)[4]) {
  uint32_t p[4];
  place6(q, p);
  a[0] = bf16x2_mul_lo(p[0], s);
  a[1] = bf16x2_mul_hi(p[1], s);
  a[2] = bf16x2_mul_lo(p[2], s);
  a[3] = bf16x2_mul_hi(p[3], s);
}
template <bool FAST>
__device__ __forceinline__ uint32_t scale2(uint32_t s, int kt) {
  if (FAST) {
    uint32_t t = __byte_perm(s, 0, 0x4040 | (kt << 8) | kt);
    return t * 16u + 0x77807780u;
  } else {
    uint32_t b = (s >> (8 * kt)) & 0xFF;
    __nv_fp8_e4m3 f;
    f.__x = (__nv_fp8_storage_t)b;
    float v = float(f) * 6.646139978924579e+35f;
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    uint32_t u = *reinterpret_cast<uint16_t*>(&h);
    return u | (u << 16);
  }
}
template <bool FAST>
__device__ __forceinline__ uint32_t scale_pair(uint32_t sg, uint32_t sg8, int kt) {
  if (FAST) {
    uint32_t t;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t) : "r"(sg), "r"(sg8), "r"(kt | (8 | kt) << 4 | (4 + kt) << 8 | (12 + kt) << 12));
    return t * 16u + 0x77807780u;
  } else {
    return (scale2<false>(sg, kt) & 0xFFFFu) | (scale2<false>(sg8, kt) & 0xFFFF0000u);
  }
}
__device__ __forceinline__ void dequant_r9(uint32_t q, uint32_t s, uint32_t (&a)[4]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = bf16x2_mul_lo((q & 0x81808180u) | __umulhi(q & 0x40004000u, 1u << 24), s);
  a[1] = bf16x2_mul_hi((q << 6) & M, s);
  a[2] = bf16x2_mul_lo((q << 2) & M, s);
  a[3] = bf16x2_mul_hi(__funnelshift_r(q, q, 4) & M, s);
}
constexpr float R9_UNSCALE = 4194304.f;
__device__ __forceinline__ uint32_t e4m3_bf16_p104(uint32_t b) {
  __nv_fp8_e4m3 f;
  f.__x = (__nv_fp8_storage_t)b;
  __nv_bfloat16 h = __float2bfloat16_rn(float(f) * 2.028240960365167e+31f);
  return *reinterpret_cast<uint16_t*>(&h);
}
template <bool FAST>
__device__ __forceinline__ uint32_t scale_r9(uint2 s, int kt) {
  const uint32_t w = kt < 2 ? s.x : s.y;
  const uint32_t t = (kt & 1) ? __byte_perm(w, w, 0x2103) : w;
  if (FAST) {
    return (t & 0x0FF00FF0u) | 0x70007000u;
  } else {
    return e4m3_bf16_p104((t >> 4) & 0xFF) | e4m3_bf16_p104((t >> 20) & 0xFF) << 16;
  }
}
template <bool FAST, bool R9>
__device__ __forceinline__ uint32_t scale_kp(uint32_t sw, int i) {
  if (FAST) {
    const uint32_t t = __byte_perm(sw, 0, (2 * i) | 4 << 4 | (2 * i + 1) << 8 | 4 << 12);
    return t * 16u + (R9 ? 0x70007000u : 0x77807780u);
  } else {
    const uint32_t lo = (sw >> (16 * i)) & 0xFF, hi = (sw >> (16 * i + 8)) & 0xFF;
    if (R9) return e4m3_bf16_p104(lo) | e4m3_bf16_p104(hi) << 16;
    return (scale2<false>(lo, 0) & 0xFFFFu) | (scale2<false>(hi, 0) & 0xFFFF0000u);
  }
}
__device__ __forceinline__ void bd_scales(uint32_t w, uint32_t c, float (&f)[4]) {
  constexpr uint32_t M = 0x07F00000u;
  f[0] = __uint_as_float(lop3_or_and(c, w, M));
  f[1] = __uint_as_float(lop3_or_and(c, w << 7, M));
  f[2] = __uint_as_float(lop3_or_and(c, w << 14, M));
  f[3] = __uint_as_float(lop3_or_and(c, __funnelshift_r(w, w, 7), M));
}
constexpr uint32_t BD_PRE = 0x5F805F80u;
constexpr float BD_UNSCALE = 1.1805916207174113e21f;
template <bool GATED, bool FAST, int VAR>
__host__ __device__ constexpr bool bd_compact_x() {
  return (VAR & 1) && (VAR & 1024) && !(VAR & (2 | 8388608)) && (GATED || (VAR & 2048)) && FAST && (VAR & 8192);
}
constexpr int BD_XSTAGE = 448;
template <bool GATED, bool FAST, int VAR>
__host__ __device__ constexpr bool bd_resident() {
  return bd_compact_x<GATED, FAST, VAR>() && (VAR & 67108864);
}
constexpr int BDR_CH = 8, BDR_REC = 608;
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_z(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%10,%10,%10};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f));
}
__device__ __forceinline__ float bf16_round(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
}
namespace moe_ns {
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int atom_add_acq_rel(int* p, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_at_least(const int* p, int target) {
  if (ld_acquire(p) >= target) return;
  for (uint32_t n = 0; ld_relaxed(p) < target; ++n) {
    if (n > (1u << 24)) __trap();
    __nanosleep(128);
  }
  ld_acquire(p);
}
__device__ __forceinline__ void fence_acquire_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  asm volatile("fence.acquire.gpu;" ::: "memory");
#else
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
}
__device__ __forceinline__ void wait_relaxed(const int* p, int target) {
  for (uint32_t n = 0; ld_relaxed(p) < target; ++n) {
    if (n > (1u << 24)) __trap();
    __nanosleep(128);
  }
  fence_acquire_gpu();
}
constexpr int G2F_STRIDE = 32;
constexpr int K2_CNT_OFF = 1 << 19;
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void group_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}
template <int KS, int THREADS>
__device__ __forceinline__ void slice_sync(int ks) {
  static_assert(KS >= 1 && KS <= 8, "1-8 K slices");
  if (KS == 1 || ks == 0) asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory");
  else if (KS == 2 || ks == 1) asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");
  else if (KS <= 4) {
    if (ks == 2) asm volatile("bar.sync 3, %0;" ::"n"(THREADS) : "memory");
    else asm volatile("bar.sync 4, %0;" ::"n"(THREADS) : "memory");
  } else {
    if (ks == 2) asm volatile("bar.sync 3, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 3) asm volatile("bar.sync 4, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 4) asm volatile("bar.sync 5, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 5) asm volatile("bar.sync 6, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 6) asm volatile("bar.sync 7, %0;" ::"n"(THREADS) : "memory");
    else asm volatile("bar.sync 8, %0;" ::"n"(THREADS) : "memory");
  }
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void prefetch_l2(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#endif
}
constexpr int PF_D = 8;
constexpr int PF_G = 4;
constexpr int SELF_PMAX = 512;
constexpr int SMEM_ALIGN = 128;
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;\n\tfence.proxy.async.shared::cta;" ::: "memory");
#endif
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%3], %2;\n\t"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void bulk_load_tx(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%3], %2;\n\t"
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t done = 0;
  for (uint32_t n = 0;; ++n) {
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    if (done) break;
    if (n > (1u << 26)) __trap();
  }
#endif
}
__device__ __forceinline__ void mbar_init_cta(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_inval_cta(uint32_t bar) {
  asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared.b64 st, [%0];\n\t}" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cta(uint32_t bar, uint32_t parity) {
  for (uint32_t n = 0;; ++n) {
    uint32_t done;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
        : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#else
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
#endif
    if (done) break;
    if (n > (1u << 26)) __trap();
  }
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
bool pdl_supported() {
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major >= 9;
}
template <typename... Params, typename... Args>
void launch_k(bool pdl, void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl && pdl_supported() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
template <typename... Params, typename... Args>
void launch_pdl(void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  launch_k(true, kern, grid, block, smem, args...);
}
constexpr int NORM_H_DEV = 4096;
struct NormArgs {
  const int* ids;
  const float* tw;
  const __nv_bfloat16* nw;
  __nv_bfloat16* out;
  float* ssp;
  int* cnt;
  int M;
  float eps;
  int tail;
  int* g2f_cnt;
  int rr;
};
constexpr bool ROUTE_CG = false;
constexpr int RR_OFF = K2_CNT_OFF - G2F_STRIDE;
struct RouteP {
  const int* p;
  __host__ __device__ RouteP(const int* q) : p(q) {}
  __device__ __forceinline__ int operator[](int i) const { return ROUTE_CG ? __ldcg(p + i) : p[i]; }
  __device__ __forceinline__ const int* operator+(int i) const { return p + i; }
};
template <bool GATED, int VAR>
constexpr bool row_loop() {
  return GATED && (VAR & 1048576) && ((VAR & 2) || ((VAR & 1024) && !(VAR & 8388608))) && !(VAR & 4194304);
}
constexpr int HOTF = 1 << 30;
constexpr int HOT_REC = 1152;
constexpr int HOT_MAXT = (1 << 14) - 1;
#ifndef OKC_DQT17
#define OKC_DQT17 1
#endif
#ifndef HOT_ILV64
#define HOT_ILV64 true
#endif
#ifndef HOT_ILV128
#define HOT_ILV128 true
#endif
#ifndef HOT_ILV16
#define HOT_ILV16 true
#endif
#ifndef HOT_NA64
#define HOT_NA64 2
#endif
#ifndef HOT_NA128
#define HOT_NA128 2
#endif
#ifndef HOT_NA16
#define HOT_NA16 2
#endif
#ifndef HOT_KU16
#define HOT_KU16 1
#endif
#ifndef HOT_S16
#define HOT_S16 4
#endif
#ifndef HOT_G2S
#define HOT_G2S 4
#endif
#ifndef HOT_G2NA
#define HOT_G2NA 2
#endif
#ifndef HOT_NODENSE
#define HOT_NODENSE 0
#endif
#ifndef SASW_W5
#define SASW_W5 1
#endif
#ifndef SASW_DD
#define SASW_DD 1
#endif
#ifndef SASW_DU
#define SASW_DU 1
#endif
#ifndef SASW_XQ
#define SASW_XQ 1
#endif
#ifndef SASW_OPA16
#define SASW_OPA16 1
#endif
#ifndef BDR_FULL
#define BDR_FULL 0
#endif
#ifndef BDR_SPLIT
#define BDR_SPLIT 0
#endif
#ifndef HOT_MINB16
#define HOT_MINB16 1
#endif
template <int NTILE, int N, int KU, int S>
struct HotCfg {
  static constexpr int RPC = NTILE / 2, NTH = NTILE * 32;
  static constexpr int BSUB = N * 128, BST = KU * BSUB, WK = RPC * HOT_REC, WST = KU * WK, ST = BST + WST;
  static constexpr int SMEM = S * ST + 16 * S + 1024;
};
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ uint64_t hot_desc(uint32_t addr) {
  return uint64_t((addr >> 4) & 0x3fffu) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
__device__ __forceinline__ uint64_t hot_desc_lo(uint32_t lo) {
  return uint64_t(lo) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}
template <int R>
__device__ __forceinline__ void hot_fence_acc(float (&d)[R]) {
#pragma unroll
  for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
#define HOT_R8(b) "+f"(d[b]), "+f"(d[b + 1]), "+f"(d[b + 2]), "+f"(d[b + 3]), "+f"(d[b + 4]), "+f"(d[b + 5]), \
                  "+f"(d[b + 6]), "+f"(d[b + 7])
#define HOT_R32(b) HOT_R8(b), HOT_R8(b + 8), HOT_R8(b + 16), HOT_R8(b + 24)
template <int N>
__device__ __forceinline__ void hot_wgmma(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t db) {
  static_assert(N == 64 || N == 128, "n64 / n128 token tiles");
  if constexpr (N == 64) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,"
                 "%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
                 : HOT_R32(0) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
  } else {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,"
                 "%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,"
                 "%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
                 : HOT_R32(0), HOT_R32(32) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
  }
}
#undef HOT_R8
#undef HOT_R32
#endif
template <bool GATED, bool FAST, int NTILE, int N, int KU, int S, bool ILV, int NA>
__device__ __forceinline__ void moe_dense_cta(const __nv_bfloat16* __restrict__ act, const char* __restrict__ Wp,
                                              const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out,
                                              RouteP sorted, int* __restrict__ tcnt, int e, int slot0,
                                              int nvalid, int local_start, int NC, int K, int c, uint32_t smem_s) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = HotCfg<NTILE, N, KU, S>;
  constexpr int RPC = C::RPC, NTH = C::NTH, ND = N / 2, NJ = N / 8;
  constexpr int XP = N * 8 * KU / NTH;
  constexpr int WPC = KU * RPC * (HOT_REC / 16);
  constexpr int WP = (WPC + NTH - 1) / NTH;
  static_assert(NTILE % 4 == 0 && XP * NTH == N * 8 * KU && S >= NA + 1 && (NA == 1 || NA == 2),
                "warpgroups of 4 warps, whole token pieces, a stage to refill");
  const int nch = K / (64 * KU);
  const int eg = e + local_start, kc64 = K / 64;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), g = lane >> 2;
  const int ti = GATED ? warp / RPC : warp & 1, rr = GATED ? warp % RPC : warp >> 1;
  const uint32_t b_s = (smem_s + 1023u) & ~1023u;
  const uint32_t w_s = b_s + S * C::BST;
  const uint32_t full_s = w_s + S * C::WST, empty_s = full_s + 8 * S;
  if (tid == 0) {
#pragma unroll
    for (int st = 0; st < S; ++st) {
      mbar_init_cta(full_s + 8 * st, NTH);
      mbar_init_cta(empty_s + 8 * st, NTILE);
    }
  }
  constexpr int RS8 = NTH / 8, NR = N / RS8;
  static_assert(NR * RS8 == N && RS8 % 8 == 0 && XP == NR * KU, "token rows per thread");
  const char* const xbase = reinterpret_cast<const char*>(act) + (tid & 7) * 16;
  const uint32_t xd0 = (tid >> 3) * 128 + (((tid & 7) ^ ((tid >> 3) & 7)) << 4);
  uint32_t xo[NR], xm = 0;
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int n = (tid >> 3) + i * RS8;
    const bool v = n < nvalid;
    const int row = !v ? 0 : GATED ? sorted[slot0 + n] / 8 : slot0 + n;
    xo[i] = (uint32_t)row * (uint32_t)(K * 2);
    xm |= (v ? 1u : 0u) << i;
  }
  const int tpe = NC / (GATED ? 16 : 32);
  const char* const wsrc = Wp + (size_t)(eg * tpe + c * RPC) * kc64 * HOT_REC;
  uint32_t wso[WP], wdo[WP];
#pragma unroll
  for (int i = 0; i < WP; ++i) {
    const int v = tid + i * NTH, h = v / (RPC * 72), r = (v / 72) % RPC, p = v % 72;
    wso[i] = (uint32_t)((r * kc64 + h) * HOT_REC + p * 16);
    wdo[i] = v < WPC ? (uint32_t)(h * C::WK + r * HOT_REC + p * 16) : 0xffffffffu;
  }
  const char* xq[NR];
  const char* wq[WP];
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    xq[i] = xbase + xo[i];
    if constexpr (SASW_XQ) asm("" : "+l"(xq[i]));
  }
#pragma unroll
  for (int i = 0; i < WP; ++i) {
    wq[i] = wsrc + wso[i];
    if constexpr (SASW_XQ) asm("" : "+l"(wq[i]));
  }
  auto load_x = [&](int s, int st) {
    const char* const src = xbase + (size_t)s * KU * 128;
#pragma unroll
    for (int h = 0; h < KU; ++h)
#pragma unroll
      for (int i = 0; i < NR; ++i)
        if (xm >> i & 1)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                       ::"r"(b_s + st * C::BST + h * C::BSUB + i * RS8 * 128 + xd0),
                       "l"(SASW_XQ ? xq[i] + ((size_t)s * KU * 128 + h * 128) : src + xo[i] + h * 128));
  };
  auto load_w = [&](int s, int st) {
#pragma unroll
    for (int i = 0; i < WP; ++i)
      if (WPC % NTH == 0 || wdo[i] != 0xffffffffu)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(w_s + st * C::WST + wdo[i]),
                     "l"(SASW_XQ ? wq[i] + (size_t)s * KU * HOT_REC : wsrc + wso[i] + (size_t)s * KU * HOT_REC));
  };
  __syncthreads();
  if (!GATED) {
#pragma unroll
    for (int st = 0; st < S - NA; ++st) load_w(st, st);
    if (tid == 0) wait_at_least(tcnt, K / 16);
    __syncthreads();
  }
#pragma unroll
  for (int st = 0; st < S - NA; ++st) {
    load_x(st, st);
    if (GATED) load_w(st, st);
    cp_async_arrive(full_s + 8 * st);
  }
  float d[ND];
#pragma unroll
  for (int i = 0; i < ND; ++i) d[i] = 0.f;
  uint32_t a0[4 * KU][4], a1[NA == 2 ? 4 * KU : 1][4];
  const uint32_t r_codes = rr * HOT_REC + ti * 512 + lane * 16, r_sc = rr * HOT_REC + 1024 + ti * 64 + g * 8;
  const uint32_t dlo_b = SASW_DD ? (uint32_t)hot_desc(b_s) : 0u;
  auto stepc = [&](int st, int ns, int rs, bool rf, bool we, uint32_t pe, uint32_t pf, bool ar, int as,
                   uint32_t (&a)[4 * KU][4]) {
    if (rf) {
      if (we) mbar_wait_cta(empty_s + 8 * rs, pe);
      load_x(ns, rs);
      load_w(ns, rs);
      cp_async_arrive(full_s + 8 * rs);
    }
    mbar_wait_cta(full_s + 8 * st, pf);
    uint4 q[KU];
    uint2 sv[KU];
    const uint32_t wa = w_s + st * C::WST;
#pragma unroll
    for (int h = 0; h < KU; ++h) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q[h].x), "=r"(q[h].y), "=r"(q[h].z), "=r"(q[h].w)
                   : "r"(wa + h * C::WK + r_codes));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sv[h].x), "=r"(sv[h].y) : "r"(wa + h * C::WK + r_sc));
    }
    if (!ILV) {
#pragma unroll
      for (int kt = 0; kt < 4 * KU; ++kt)
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    hot_fence_acc(d);
    if (!ILV) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t bd = b_s + st * C::BST;
    const uint32_t dlo = dlo_b + st * (C::BST / 16);
#pragma unroll
    for (int kt = 0; kt < 4 * KU; ++kt) {
      if (ILV) {
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      }
      const uint32_t off = (kt / 4) * C::BSUB + (kt % 4) * 32;
      hot_wgmma<N>(d, a[kt], SASW_DD ? hot_desc_lo(dlo + off / 16) : hot_desc(bd + off));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if (NA == 2) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    hot_fence_acc(d);
    if (ar) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_s + 8 * as);
    }
  };
  auto step = [&](int s, uint32_t (&a)[4 * KU][4]) {
    const int st = s % S;
    {
      const int ns = s + S - NA, rs = ns % S;
      if (ns < nch) {
        if (ns >= S) mbar_wait_cta(empty_s + 8 * rs, ((ns / S) - 1) & 1);
        load_x(ns, rs);
        load_w(ns, rs);
        cp_async_arrive(full_s + 8 * rs);
      }
    }
    mbar_wait_cta(full_s + 8 * st, (s / S) & 1);
    uint4 q[KU];
    uint2 sv[KU];
    const uint32_t wa = w_s + st * C::WST;
#pragma unroll
    for (int h = 0; h < KU; ++h) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q[h].x), "=r"(q[h].y), "=r"(q[h].z), "=r"(q[h].w)
                   : "r"(wa + h * C::WK + r_codes));
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sv[h].x), "=r"(sv[h].y) : "r"(wa + h * C::WK + r_sc));
    }
    if (!ILV) {
#pragma unroll
      for (int kt = 0; kt < 4 * KU; ++kt)
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    hot_fence_acc(d);
    if (!ILV) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    const uint32_t bd = b_s + st * C::BST;
#pragma unroll
    for (int kt = 0; kt < 4 * KU; ++kt) {
      if (ILV) {
        dequant_sp((&q[kt / 4].x)[kt % 4], scale_pair<FAST>(sv[kt / 4].x, sv[kt / 4].y, kt % 4), a[kt]);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      }
      const uint32_t off = (kt / 4) * C::BSUB + (kt % 4) * 32;
      hot_wgmma<N>(d, a[kt], SASW_DD ? hot_desc_lo(dlo_b + (st * C::BST + off) / 16) : hot_desc(bd + off));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if (NA == 2) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    hot_fence_acc(d);
    if (s >= NA - 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty_s + 8 * ((s + S - NA + 1) % S));
    }
  };
  int s = 0;
  if constexpr (SASW_DU && NA == 2 && S == 4) {
    uint32_t ph = 0;
    do {
      const bool more = s + S < nch, nf = s > 0;
      stepc(0, s + 2, 2, true, nf, ph ^ 1, ph, nf, 3, a0);
      stepc(1, s + 3, 3, true, nf, ph ^ 1, ph, true, 0, a1);
      stepc(2, s + 4, 0, more, true, ph, ph, true, 1, a0);
      stepc(3, s + 5, 1, more, true, ph, ph, true, 2, a1);
      ph ^= 1u;
      s += S;
    } while (s < nch);
  } else if constexpr (NA == 2) {
    do {
      step(s, a0);
      step(s + 1, a1);
      s += 2;
    } while (s < nch);
  } else {
    do {
      step(s, a0);
    } while (++s < nch);
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  hot_fence_acc(d);
  if (!GATED) pdl_trigger();
  const float gs = gscale[eg] * 128.f;
  constexpr int COLS = GATED ? NTILE * 8 : NTILE * 16;
  constexpr int ES = GATED ? COLS * 4 + 16 : COLS * 2 + 16;
  static_assert(N * ES <= S * C::BST, "the exchange fits the token stages");
  __syncthreads();
  const int wi = warp & 3, t = lane & 3;
  const int col = GATED ? rr * 16 + g : (warp >> 2) * 64 + wi * 16 + g;
#pragma unroll
  for (int j = 0; j < NJ; ++j)
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int n = 8 * j + 2 * t + cc;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const unsigned short v = __bfloat16_as_ushort(__float2bfloat16_rn(d[4 * j + 2 * h + cc] * gs));
        const uint32_t a = GATED ? b_s + n * ES + (col + 8 * h) * 4 + ti * 2 : b_s + n * ES + (col + 8 * h) * 2;
        asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v) : "memory");
      }
    }
  __syncthreads();
  constexpr int PR = COLS / 8;
  for (int v = tid; v < nvalid * PR; v += NTH) {
    const int n = v / PR, qq = v % PR;
    uint4 o;
    if (GATED) {
      uint32_t e8[8];
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(e8[0]), "=r"(e8[1]), "=r"(e8[2]), "=r"(e8[3])
                   : "r"(b_s + n * ES + qq * 32));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(e8[4]), "=r"(e8[5]), "=r"(e8[6]), "=r"(e8[7])
                   : "r"(b_s + n * ES + qq * 32 + 16));
      uint32_t ow[4];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float gt = __uint_as_float(e8[i] << 16), up = __uint_as_float(e8[i] & 0xFFFF0000u);
        const uint32_t ob = __bfloat16_as_ushort(__float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up));
        ow[i / 2] = i & 1 ? ow[i / 2] | ob << 16 : ob;
      }
      o = make_uint4(ow[0], ow[1], ow[2], ow[3]);
      *reinterpret_cast<uint4*>(out + (size_t)(slot0 + n) * NC + c * COLS + qq * 8) = o;
    } else {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(o.x), "=r"(o.y), "=r"(o.z), "=r"(o.w)
                   : "r"(b_s + n * ES + qq * 16));
      *reinterpret_cast<uint4*>(out + (size_t)sorted[slot0 + n] * NC + c * COLS + qq * 8) = o;
    }
  }
  if (GATED) {
    __syncthreads();
    if (tid == 0) red_release_add(tcnt, COLS / 16);
  }
#else
  __trap();
#endif
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__device__ __forceinline__ bool moe_gemm_row(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, RouteP sorted,
    RouteP bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na, int row) {
  constexpr int NT = GATED || (VAR & 2048) ? 2 : 1;
  constexpr int NJ = BT / 8;
  constexpr int KC = 64 * KU;
  constexpr int LDX = KC + 8;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int GT = NTILE * 32;
  constexpr bool XONE = (VAR & 32768) && (VAR & 1024);
  constexpr int XR = XONE ? 1 : BT;
  constexpr bool BDX = bd_compact_x<GATED, FAST, VAR>();
  constexpr int X_STAGE = BDX ? BD_XSTAGE : XR * LDX;
  constexpr int ZR = XONE ? STAGES * X_STAGE * 2 : 0;
  constexpr int REC = NT * 576;
  constexpr int W_STAGE = KU * REC;
  constexpr int NCP = W_STAGE / 16;
  constexpr bool NFIRST = VAR & 2, EARLY = VAR & 8, WFIRST = VAR & 128, TRIG0 = VAR & 256;
  constexpr bool SPAIR = VAR & 512, DIRECT = VAR & 1024, PAIR = !GATED && (VAR & 2048);
  static_assert(!DIRECT || BT == 8, "at most 8 tokens: one block of 8 slots per expert");
  constexpr bool XPIPE = (VAR & 32768) && !(VAR & 1024);
  constexpr bool WSL = VAR & 16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  constexpr bool BULK = false;
#else
  constexpr bool BULK = WSL;
#endif
  constexpr bool BLKX = BULK && XPIPE, BLKE = BULK && !XPIPE && KSPLIT > 1, BLKS = BULK && !XPIPE && KSPLIT == 1;
  constexpr bool NO_MATH = VAR & 32, NO_REFILL = (VAR & 64) && !(GATED && bd_compact_x<GATED, FAST, VAR>());
  constexpr bool LOOK = false;
  constexpr bool HOT = VAR & 4096;
  static_assert(!HOT || ((VAR & 2) && (VAR & 4) && KSPLIT == 1 && (BT == 16 || BT == 32) && NTILE == BT / 4 &&
                         !(VAR & (1 | 1024 | 4194304 | 524288))),
                "dense tiles: N-first block rows with G2F, one K slice, 4 warps at BT16, 8 at BT32");
  static_assert(!XPIPE || (KSPLIT == 1 && STAGES >= 2 && !LOOK && !EARLY && !NO_REFILL && !(VAR & 33554432)),
                "x pipeline: one K slice, the plain refill order");
  static_assert(!WSL || (!LOOK && !EARLY && !NO_REFILL && !WFIRST), "bulk weights: the plain refill order, the "
                "weights issued after the routing");
  constexpr bool GDISP = (VAR & 8192) && NJ > 1;
  constexpr bool R9 = VAR & 16384;
  constexpr bool KPERM = VAR & 65536;
  static_assert(!KPERM || R9 || SPAIR, "K-permuted lanes use the scale-pair dequant forms");
  constexpr bool XB = (VAR & 67108864) && NFIRST;
  constexpr bool OPB = XB && GATED;
  constexpr bool OPA = (!GATED && BT == 8 && (NTILE == 2 || (NTILE == 1 && STAGES == 4) || ((VAR & 1) && NFIRST))) || OPB ||
                       (SASW_OPA16 && !GATED && BT == 16 && (VAR & 4096) && (VAR & 4) && (VAR & 2048) && NFIRST);
  constexpr bool NO_DEQ = VAR & 131072, NO_MMA = VAR & 262144;
  constexpr bool NO_X = VAR & 33554432;
#ifdef OKC_G0_NOW
  constexpr bool G0_NOW = true;
#else
  constexpr bool G0_NOW = false;
#endif
#ifdef OKC_G0_NOX
  constexpr bool G0_NOX = true;
#else
  constexpr bool G0_NOX = false;
#endif
  constexpr bool XCA = VAR & 134217728;
  constexpr bool GD2 = (VAR & 268435456) && GDISP && NJ > 2;
  constexpr bool GD3 = (VAR & 536870912) && GD2 && NJ > 3;
  constexpr bool EX2 = GD2 || (GDISP && NJ == 2);
  constexpr bool TIMELINE = VAR & 1073741824;
  unsigned long long tl_entry = 0, tl_route = 0;
  if (TIMELINE) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl_entry));
  constexpr bool FNORM = VAR & 524288;
  constexpr bool NOZF = VAR & 2097152;
  constexpr bool SELF = (VAR & 4194304) && !DIRECT;
  constexpr bool TSA = (VAR & 1048576) && !DIRECT && !SELF && !NFIRST;
  constexpr bool TSB = (VAR & 67108864) && !DIRECT && !SELF && !NFIRST;
  constexpr bool COMPACT = (VAR & 8388608) && !DIRECT && !SELF && !NFIRST;
  constexpr bool DMULTI = DIRECT && ((VAR & 8388608) || NFIRST);
  constexpr bool DCOMPACT = DMULTI && !NFIRST;
  constexpr bool BD = (VAR & 1) && DIRECT && !DMULTI && NT == 2 && FAST;
  static_assert(!BD || (KPERM && KU == 2 && BT == 8 && NTILE == 1 && !XONE && !XPIPE && !LOOK && !EARLY &&
                        !NOZF && !(VAR & (131072 | 262144))),
                "BD: KP with k128 stages, one warp per K slice, the zero-once x rows");
  static_assert(BDX == (BD && (VAR & 8192)), "BD's compact x stages");
  constexpr bool BDR = bd_resident<GATED, FAST, VAR>();
  constexpr bool BDRF = BDR && (BDR_FULL >> (GATED ? 0 : 1) & 1);
  constexpr int BDR_PRE = BDR && (BDR_SPLIT >> (GATED ? 0 : 1) & 1) ? STAGES - 1 : BDR_CH;
  constexpr bool PNORM = (VAR & 64) && GATED && BDX && !BDR;
  static_assert(!PNORM || (KSPLIT == 4 && NTILE == 1 && KU == 2 && STAGES <= 8), "PNORM: four K slices of 1024");
  constexpr int XSL = BDR ? BDR_CH * BDR_REC : STAGES * X_STAGE * 2;
  static_assert(XSL % SMEM_ALIGN == 0 || !BDR, "BDR: the weight stages stay aligned");
  constexpr bool BDM_CFG = (VAR & 1) && BT == 8 && NFIRST && !SELF && (DMULTI || !DIRECT);
  constexpr bool BDM = BDM_CFG && NT == 2 && FAST;
  static_assert(!BDM || (KPERM && KU == 2 && !XONE && !XPIPE && !WSL && !LOOK && !EARLY && !NOZF && !WFIRST &&
                         !GDISP && !(VAR & (131072 | 262144 | 4096))),
                "BDM: KP with k128 stages, the zero-once x rows, the weights issued after the routing");
  constexpr bool GRP = (VAR & 1) && NFIRST && !DIRECT && !SELF && !BDM_CFG;
  static_assert(!((COMPACT || GRP) && FNORM), "the fused norm indexes N tiles by blockIdx");
  constexpr bool SIGNAL = (VAR & 16777216) && !GATED && !FNORM;
  constexpr bool G2F = (VAR & 4) && !TSA && !TSB;
  static_assert(!(G2F && (SIGNAL || FNORM)), "na.cnt holds either the block counters or the token counters");
  constexpr bool EACQ = XB && !GATED && G2F;
  static_assert(!EACQ || !(GRP || COMPACT || TSA || TSB || SELF), "EACQ reads the block's counter before the routing");
  constexpr int ACQ_TID = (NW - 1) * 32;
  constexpr bool CG = (VAR & 8388608) && NFIRST && !GATED && G2F;
  constexpr bool RX = (VAR & 268435456) && BT == 8;
  static_assert(!RX || !(SELF || XONE || XPIPE || BULK || BDX || FNORM),
                "RX: no other user of the rows' barrier (SELF's prs, XONE's zero rows, the mbarrier inits, BDX's row 0)");
  constexpr bool RLOOP = row_loop<GATED, VAR>();
  static_assert(!RLOOP || !(GRP || FNORM), "the row loop walks plain block rows");
  constexpr bool KHALF = (VAR & 1048576) && !GATED && NFIRST && PAIR && G2F && (BT >= 16 || (BT == 8 && NTILE == 2 && KSPLIT == 2 && STAGES == 3 && !TIMELINE)) && !FNORM && !SIGNAL && !GRP &&
                         !SELF && !DIRECT && (!WSL || KSPLIT == 1);
  constexpr bool NPART = (VAR & 1048576) && !GATED && BT == 8 && PAIR && (DIRECT || NFIRST) && !FNORM && !SIGNAL &&
                         !SELF && !TIMELINE;
  const bool g2f = G2F && na.g2f_cnt != nullptr;
  if (!GATED && g2f && blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) pdl_wait();
  extern __shared__ __align__(16) unsigned char smem_raw[];
  unsigned char* const smem =
      smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & (SMEM_ALIGN - 1))) &
                  (SMEM_ALIGN - 1));
  __shared__ int rows[BT];
  __shared__ int prs[SELF ? BT : 1];
  __shared__ int rcnt[SELF ? 32 : 1], rsel[SELF ? 3 : 1], rchk[SELF ? SELF_PMAX / 32 : 1];
  if (FNORM && GATED && part == 0) {
    const int nc = gridDim.x * gridDim.y;
    for (int T = blockIdx.y * gridDim.x + blockIdx.x; T < na.M; T += nc) {
      bool any = false;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int e = __ldcg(na.ids + T * 8 + k) - local_start;
        any |= e >= 0 && e < LC;
      }
      if (!any)
        for (int i = threadIdx.x; i < K / 8; i += blockDim.x)
          reinterpret_cast<uint4*>(na.out + (size_t)T * K)[i] = make_uint4(0, 0, 0, 0);
    }
  }
  uint2 pnw[PNORM ? 8 : 1];
  if constexpr (PNORM) {
    const __nv_bfloat16* const wl = na.nw + (threadIdx.x >> 5) * (K / KSPLIT) + 4 * (threadIdx.x & 31);
#pragma unroll
    for (int c = 0; c < 8; ++c) pnw[c] = __ldg(reinterpret_cast<const uint2*>(wl + c * KC));
  }
  if (GATED && !SELF && !TSB) pdl_wait();
  if (row == 0 && na.rr != 0 && na.g2f_cnt != nullptr) {
    if (GATED) {
      if (!SELF && !TSB && part == 0 && threadIdx.x == 0) {
        if (na.rr & 4) {
          if (blockIdx.x == 0 && blockIdx.y == 0) {
            pdl_trigger();
            red_release_add(na.g2f_cnt + RR_OFF, 1);
          }
        } else if (blockIdx.x == gridDim.x - 1 && blockIdx.y == gridDim.y - 1) {
          red_release_add(na.g2f_cnt + RR_OFF, 1);
        }
      }
    } else if ((na.rr & 3) == 3) {
      pdl_wait();
    } else if ((na.rr & 3) == 1) {
      if (threadIdx.x == 0) {
        if (na.rr & 8) {
          for (uint32_t n = 0; ld_relaxed(na.g2f_cnt + RR_OFF) < 1; ++n) {
            if (n > (1u << 24)) __trap();
            __nanosleep(128);
          }
        } else {
          wait_at_least(na.g2f_cnt + RR_OFF, 1);
        }
      }
      __syncthreads();
    } else if (na.rr & 3) {
      if ((threadIdx.x & 31) == 0) wait_at_least(na.g2f_cnt + RR_OFF, 1);
      __syncwarp();
    }
  }
  const int rb = RLOOP ? row * (int)(NFIRST ? gridDim.y : gridDim.x) : 0;
  int blk = ((NFIRST ? blockIdx.y : blockIdx.x) + rb) * nparts + part;
  int ntb = NFIRST ? blockIdx.x : blockIdx.y;
  if (TSB) {
    const int used = bexp[maxb], i = blockIdx.y * gridDim.x + blockIdx.x;
    const int L = used * (int)(gridDim.y / 2), T = (na.tail < L / 2 ? na.tail : L / 2) / used * used;
    if (i >= 2 * T) {
      if (i == 0) pdl_wait();
      return false;
    }
    const int t = L - T + i / 2;
    blk = t % used;
    ntb = 2 * (t / used) + (i & 1);
  } else if (GRP) {
    const int gx = gridDim.x, i = blockIdx.y * gx + blockIdx.x, b = i / gx;
    const int eb = b < maxb ? bexp[b] : -1;
    if (eb >= 0) {
      int b0 = b, b1 = b + 1;
      while (b0 > 0 && bexp[b0 - 1] == eb) --b0;
      while (b1 < maxb && bexp[b1] == eb) ++b1;
      const int r = i - b0 * gx;
      blk = b0 + r % (b1 - b0);
      ntb = r / (b1 - b0);
    }
  } else if (COMPACT || TSA) {
    const int used = bexp[maxb], i = blockIdx.y * gridDim.x + blockIdx.x;
    const int L = used * (int)gridDim.y, T = !TSA ? 0 : (na.tail < L / 2 ? na.tail : L / 2) / used * used;
    if (i >= L - T) return false;
    blk = i % used;
    ntb = i / used;
  }
  int kj = -1;
  if (KHALF && na.tail > 0 && (BT != 8 || (int)blockIdx.y >= 10)) {
    const int used = CG ? __ldcg(bexp + maxb) : bexp[maxb], gx = gridDim.x;
    if ((int)blockIdx.y >= used - na.tail) {
      const int l = threadIdx.x & 31, nmax = min(min(na.tail, 31), min(used, maxb - used));
      bool ok = false;
      if (l < nmax) {
        const int b = used - 1 - l, eb = CG ? __ldcg(bexp + b) : bexp[b];
        ok = !(eb & HOTF) && (b == 0 || (CG ? __ldcg(bexp + b - 1) : bexp[b - 1]) != eb) &&
             (b + 1 == used || (CG ? __ldcg(bexp + b + 1) : bexp[b + 1]) != eb);
      }
      const int s0 = __ffs(~__ballot_sync(0xffffffffu, ok)) - 1, b0 = BT == 8 ? max(used - s0, 10) : used - s0, s = used - b0;
      if ((int)blockIdx.y >= b0) {
        const int j = ((int)blockIdx.y - b0) * gx + (int)blockIdx.x;
        if (j >= 2 * s * gx) return false;
        kj = j;
        blk = b0 + (j >> 1) / gx;
        ntb = (j >> 1) % gx;
      }
    }
  }
  int e;
  bool solo = true;
  int nused = 0;
  int pb = 0;
  unsigned pm0 = 0, pm1 = 0;
  if (DIRECT && !DMULTI) {
    const int l = threadIdx.x & 31;
    const int id = l < 8 ? sorted[l] : -1;
    const unsigned loc = __ballot_sync(0xffffffffu, l < 8 && id >= local_start && id < local_start + LC);
    if (RLOOP) nused = __popc(loc);
    if (blk >= __popc(loc)) return false;
    pb = __fns(loc, 0, blk + 1);
    e = __shfl_sync(0xffffffffu, id, pb) - local_start;
  } else if (DIRECT) {
    const int l = threadIdx.x & 31, P = na.M * 8;
    const int i0 = l < P ? (CG ? __ldcg(sorted + l) : sorted[l]) - local_start : -1;
    const int i1 = l + 32 < P ? (CG ? __ldcg(sorted + l + 32) : sorted[l + 32]) - local_start : -1;
    const bool v0 = i0 >= 0 && i0 < LC, v1 = i1 >= 0 && i1 < LC;
    const unsigned em = __reduce_or_sync(0xffffffffu, (v0 ? 1u << i0 : 0u) | (v1 ? 1u << i1 : 0u));
    const int used = __popc(em);
    if (RLOOP) nused = used;
    if (DCOMPACT) {
      const int i = blockIdx.y * gridDim.x + blockIdx.x;
      if (i >= used * (int)gridDim.y) return false;
      blk = i % used;
      ntb = i / used;
    } else if (blk >= used) {
      return false;
    }
    e = __fns(em, 0, blk + 1);
    pm0 = __ballot_sync(0xffffffffu, v0 && i0 == e);
    pm1 = __ballot_sync(0xffffffffu, v1 && i1 == e);
  } else if (SELF) {
    constexpr int MAXCK = (SELF_PMAX / 32 + NW - 1) / NW;
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int P = na.M * 8, nck = (P + 31) / 32;
    if (blk >= maxb) return false;
    int pe[MAXCK];
    if (threadIdx.x < 32) rcnt[threadIdx.x] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MAXCK; ++i) {
      const int c = w + i * NW, p = c * 32 + l;
      const int ex = p < P ? __ldcg(na.ids + p) - local_start : -1;
      pe[i] = ex >= 0 && ex < LC ? ex : -1;
      if (c < nck) {
        const unsigned m = __match_any_sync(0xffffffffu, pe[i]);
        if (pe[i] >= 0 && l == __ffs(m) - 1) atomicAdd(&rcnt[pe[i]], __popc(m));
      }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
      const int n = l < LC ? rcnt[l] : 0, nb = (n + BT - 1) / BT;
      int sc = nb;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sc, d);
        if (l >= d) sc += a;
      }
      const bool mine = blk >= sc - nb && blk < sc;
      if (mine) rsel[0] = l, rsel[1] = (blk - (sc - nb)) * BT, rsel[2] = n;
      if (!__ballot_sync(0xffffffffu, mine) && l == 0) rsel[0] = -1;
    }
    __syncthreads();
    e = rsel[0];
    if (e < 0) return false;
    const int r0 = rsel[1];
    unsigned bal[MAXCK];
#pragma unroll
    for (int i = 0; i < MAXCK; ++i) {
      const int c = w + i * NW;
      bal[i] = __ballot_sync(0xffffffffu, pe[i] == e);
      if (c < nck && l == 0) rchk[c] = __popc(bal[i]);
    }
    if (threadIdx.x < BT) prs[threadIdx.x] = -1;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < MAXCK; ++i) {
      const int c = w + i * NW;
      if (c < nck && pe[i] == e) {
        int rk = __popc(bal[i] & ((1u << l) - 1));
        for (int cc = 0; cc < c; ++cc) rk += rchk[cc];
        if (rk >= r0 && rk < r0 + BT) prs[rk - r0] = c * 32 + l;
      }
    }
    __syncthreads();
  } else {
    if (blk >= maxb) return false;
    if (RLOOP) nused = bexp[maxb];
    e = CG ? __ldcg(bexp + blk) : bexp[blk];
    if (BDM) solo = blk == 0 || (CG ? __ldcg(bexp + blk - 1) : bexp[blk - 1]) != e;
    if (e < 0) return false;
  }
  const bool more = RLOOP && blk + (int)(NFIRST ? gridDim.y : gridDim.x) * nparts < nused;
  auto dpair = [&](int r) -> int {
    if (!DMULTI) return r == 0 ? pb : -1;
    const int n0 = __popc(pm0);
    if (r < n0) return __fns(pm0, 0, r + 1);
    return r - n0 < __popc(pm1) ? 32 + __fns(pm1, 0, r - n0 + 1) : -1;
  };
  if (TRIG0 && (!RLOOP || row == 0)) pdl_trigger();
  if constexpr (HOT) {
    if (!HOT_NODENSE && (e & HOTF)) {
      constexpr int NTOK = BT == 32 ? 128 : 64;
      const int pairs = (e >> 16) & HOT_MAXT, off = (e >> 6) & 1023, ex = e & 63;
      const int cpt = N / (GATED ? NTILE * 8 : NTILE * 16);
      const int q = off * (int)gridDim.x + (int)blockIdx.x, tl = q / cpt, c = q % cpt;
      if (tl * NTOK >= pairs) return false;
      const int nv = min(NTOK, pairs - tl * NTOK), b0 = blk - off, slot0 = b0 * BT + tl * NTOK;
      int* const tc = na.g2f_cnt + (b0 + tl * (NTOK / BT)) * G2F_STRIDE;
      const uint32_t sm = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
      const char* const wp = reinterpret_cast<const char*>(S);
      if constexpr (BT == 32) {
        if (nv <= 64)
          moe_dense_cta<GATED, FAST, 8, 64, 2, GATED ? 4 : HOT_G2S, HOT_ILV64, GATED ? HOT_NA64 : HOT_G2NA>(
              act, wp, gscale, out, sorted, tc, ex, slot0, nv, local_start, N, K, c, sm);
        else
          moe_dense_cta<GATED, FAST, 8, 128, 1, GATED ? 4 : HOT_G2S, HOT_ILV128, GATED ? HOT_NA128 : HOT_G2NA>(
              act, wp, gscale, out, sorted, tc, ex, slot0, nv, local_start, N, K, c, sm);
      } else {
        moe_dense_cta<GATED, FAST, 4, 64, HOT_KU16, HOT_S16, HOT_ILV16, HOT_NA16>(act, wp, gscale, out, sorted, tc, ex,
                                                                                slot0, nv, local_start, N, K, c, sm);
      }
      return false;
    }
  }
  int g2v = 0;
  if (EACQ && g2f && threadIdx.x == ACQ_TID) g2v = ld_relaxed(na.g2f_cnt + blk * G2F_STRIDE);
  if (TIMELINE) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl_route));
  const int eg = e + local_start;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int ks = warp / NTILE, wi = warp % NTILE;
  const int gtid = tid - ks * GT;
  const int nt = ntb * NTILE + wi;
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint32_t xs_s = smem_base + ks * XSL;
  if (OPA) asm("" : "+r"(xs_s));
  const uint32_t zr_s = smem_base + KSPLIT * XSL;
  constexpr int WSS = BULK ? NW * W_STAGE : W_STAGE;
  const uint32_t ws0_s = zr_s + ZR;
  const uint32_t ws_s = ws0_s + warp * (BULK ? W_STAGE : STAGES * W_STAGE);
  const int kc64 = K / 64;
  const int krange = (KHALF && kj >= 0 ? K / 2 : K) / KSPLIT;
  const int nch = krange / KC;
  const int kbase = (KHALF && kj >= 0 && (kj & 1) ? K / 2 : 0) + ks * krange;
  const int tpe = N / (PAIR ? 32 : 16);
  const char* wcta = reinterpret_cast<const char*>(W) + (size_t)(eg * tpe + ntb * NTILE) * kc64 * REC +
                     (size_t)(KHALF && kj >= 0 && (kj & 1) ? K / 2 / KC : 0) * (NW * W_STAGE);
  constexpr int WCH = WSL ? NW * W_STAGE : W_STAGE;
  const char* wsrc = WSL ? wcta + warp * W_STAGE
                         : reinterpret_cast<const char*>(W) + ((size_t)(eg * tpe + nt) * kc64 + kbase / 64) * REC;
  auto cp16 = [](uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(n));
  };
  uint32_t bd_wd = ws_s + lane * 16;
  if constexpr (BDX || OPB) asm("" : "+r"(bd_wd));
  constexpr bool W5 = SASW_W5 && !BULK && NCP % 32 != 0;
  const uint32_t w5_o = W5 ? (NCP / 32 * 32 + lane % (NCP % 32 == 0 ? 32 : NCP % 32)) * 16 : 0;
  uint32_t w5_d = ws_s + w5_o;
  const char* w5_src = wsrc + w5_o;
  if constexpr (W5) {
    asm("" : "+r"(w5_d));
    asm("" : "+l"(w5_src));
  }
  const uint32_t xbar_s = ws0_s + NW * STAGES * W_STAGE, wbar_s = xbar_s;
  auto load_w = [&](int c, int st) {
    if (BULK) {
      if (tid == 0) {
        if (BLKX)
          bulk_load_tx(ws0_s + st * WSS, wcta + (size_t)c * (NW * W_STAGE), NW * W_STAGE, xbar_s + st * 8);
        else
          bulk_load(ws0_s + st * WSS, wcta + (size_t)c * (NW * W_STAGE), NW * W_STAGE, wbar_s + st * 8);
      }
      return;
    }
#pragma unroll
    for (int r = 0; r < (NCP + 31) / 32; ++r) {
      const int v = lane + r * 32;
      if (W5 && r == NCP / 32) {
        cp16(w5_d + st * WSS, w5_src + (size_t)c * WCH, 16);
      } else if (NCP % 32 == 0 || v < NCP) {
        if constexpr (BDX || OPB)
          cp16(bd_wd + st * WSS + r * 512, wsrc + (size_t)c * WCH + v * 16, 16);
        else
          cp16(ws_s + st * WSS + v * 16, wsrc + (size_t)c * WCH + v * 16, 16);
      }
    }
  };
  constexpr int PRO = BDRF ? STAGES : STAGES - 1;
  auto load_w_prologue = [&]() {
#pragma unroll
    for (int st = 0; st < PRO; ++st)
      if (st < nch) load_w(st, st);
  };
  if (WFIRST) load_w_prologue();
  if (XPIPE && tid == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      if (RLOOP && row > 0) {
        mbar_inval_cta(xbar_s + st * 8);
        mbar_inval_cta(xbar_s + (STAGES + st) * 8);
      }
      mbar_init_cta(xbar_s + st * 8, GT);
      mbar_init_cta(xbar_s + (STAGES + st) * 8, NTILE);
    }
    if (BULK) mbar_fence_init();
  }
  if ((BLKS || BLKE) && tid == 0) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      if (RLOOP && row > 0) {
        mbar_inval_cta(wbar_s + st * 8);
        if (BLKE) mbar_inval_cta(wbar_s + (STAGES + st) * 8);
      }
      mbar_init(wbar_s + st * 8, 1);
      if (BLKE) mbar_init(wbar_s + (STAGES + st) * 8, NW);
    }
    mbar_fence_init();
  }
  int rxv = -1;
  if (RX) {
    const int p = lane >= BT ? -1 : DIRECT ? dpair(lane) : CG ? __ldcg(sorted + blk * BT + lane) : sorted[blk * BT + lane];
    rxv = p < 0 ? -1 : (GATED ? p / 8 : blk * BT + lane);
  } else {
    for (int r = tid; r < BT; r += NW * 32) {
      const int p = DIRECT ? dpair(r) : SELF ? prs[r] : CG ? __ldcg(sorted + blk * BT + r) : sorted[blk * BT + r];
      rows[r] = p < 0 ? -1 : (GATED ? p / 8 : blk * BT + r);
    }
  }
  if (XONE)
    for (int i = tid; i < ZR / 16; i += NW * 32)
      reinterpret_cast<uint4*>(smem + KSPLIT * STAGES * X_STAGE * 2)[i] = make_uint4(0, 0, 0, 0);
  if (!RX) __syncthreads();
  int nvalid = 0;
  if (RX) {
    nvalid = __popc(__ballot_sync(0xffffffffu, rxv >= 0));
  } else {
#pragma unroll
    for (int r = 0; r < BT; ++r) nvalid += rows[r] >= 0;
  }
  const bool bdb = BDM && nvalid == 1 && solo && static_cast<const void*>(S) != static_cast<const void*>(W);
  if (BDM && bdb) {
    wsrc = reinterpret_cast<const char*>(S) + (wsrc - reinterpret_cast<const char*>(W));
    w5_src = wsrc + w5_o;
    if constexpr (W5) asm("" : "+l"(w5_src));
  }
  constexpr int XPT = (XR * KC / 8 + GT - 1) / GT;
  const char* xsrc[XPT];
  uint32_t xdst[XPT];
  int xsize[XPT];
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = gtid + i * GT;
    const int r = v / (KC / 8), col = (v % (KC / 8)) * 8;
    const bool in = v < XR * KC / 8;
    int rxr = 0;
    if (RX) rxr = __shfl_sync(0xffffffffu, rxv, r & (BT - 1));
    const int row = in ? (RX ? rxr : rows[r]) : -1;
    xsrc[i] = reinterpret_cast<const char*>(act + (size_t)(row < 0 ? 0 : row) * K + kbase + col);
    xdst[i] = in ? (r * LDX + col) * 2 : 0;
    xsize[i] = !in ? -1 : row >= 0 ? 16 : NOZF ? -1 : 0;
  }
  if (!NOZF && !NO_X && !BDX) {
#pragma unroll
    for (int i = 0; i < XPT; ++i)
      if (xsize[i] == 0) {
#pragma unroll
        for (int st = 0; st < STAGES; ++st)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(xs_s + st * X_STAGE * 2 + xdst[i]), "r"(0)
                       : "memory");
        xsize[i] = -1;
      }
  }
  constexpr int BD_B = BDR ? 0 : LDX * 2, BD_Z = 544, BD_BYTES = BD_Z + 64;
  if constexpr (BDR) {
    static_assert(BD_BYTES == BDR_REC && BDR_CH * 4 <= 32, "BDR: one record per interleaved B, one zero piece a lane");
    if (lane < BDR_CH * 4)
      asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(xs_s + (lane >> 2) * BDR_REC + BD_Z +
                                                                      (lane & 3) * 16), "r"(0) : "memory");
  } else if constexpr (BD || BDM) {
    static_assert(BD_B + BD_BYTES <= X_STAGE * 2, "the interleaved B fits the zero rows");
    if (BD || bdb) {
#pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        const uint32_t z = xs_s + st * X_STAGE * 2 + BD_B;
        asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(z + lane * 16), "r"(0) : "memory");
        if (lane < BD_BYTES / 16 - 32)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(z + (lane + 32) * 16), "r"(0) : "memory");
      }
    }
  }
  const char* const bdx_src = reinterpret_cast<const char*>(act + (size_t)(rows[0] < 0 ? 0 : rows[0]) * K + kbase) +
                              lane * 8;
  uint32_t bdx_dst = xs_s + lane * 8;
  if constexpr (BDX) asm("" : "+r"(bdx_dst));
  uint2 xq[PNORM ? 8 : 1], xr[PNORM ? 8 : 1];
  if constexpr (PNORM) {
#pragma unroll
    for (int c = 0; c < 8; ++c)
      asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];" : "=r"(xr[c].x), "=r"(xr[c].y) : "l"(bdx_src + (size_t)c * KC * 2));
  }
  auto load_x = [&](int c, int st) {
    if (NO_X || BDR || PNORM) return;
    if constexpr (BDX) {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(bdx_dst + st * X_STAGE * 2),
                   "l"(bdx_src + (size_t)c * KC * 2));
      return;
    }
#pragma unroll
    for (int i = 0; i < XPT; ++i)
      if (xsize[i] >= 0) {
        if (XCA)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(xs_s + st * X_STAGE * 2 + xdst[i]),
                       "l"(xsrc[i] + (size_t)c * KC * 2));
        else
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(xs_s + st * X_STAGE * 2 + xdst[i]),
                       "l"(xsrc[i] + (size_t)c * KC * 2));
      }
  };
  auto load_stage = [&](int c, int st) {
    if (!G0_NOX) load_x(c, st);
    if (!BULK && !G0_NOW) load_w(c, st);
  };
  float acc[NT][NJ][4];
#pragma unroll
  for (int i = 0; i < NT; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.f;
  const uint32_t xlane = XONE ? ((lane & 7) || (lane >> 4) ? zr_s - xs_s : 0u) + ((lane >> 3) & 1) * 16
                              : ((((lane >> 4) & 1) * 8 + (lane & 7)) * LDX + ((lane >> 3) & 1) * 8) * 2;
  uint32_t wlane = ws_s + lane * 16, slane = ws_s + NT * 512 + lane * 2 * NT;
  if (OPA) {
    asm("" : "+r"(wlane));
    asm("" : "+r"(slane));
  }
  auto ld_rec = [&](int st, int u, uint4 (&w)[NT], uint2 (&s)[NT]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const uint32_t wa = OPA ? wlane + st * WSS + u * REC + i * 512
                              : ws_s + st * WSS + u * REC + i * 512 + lane * 16;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(w[i].x), "=r"(w[i].y), "=r"(w[i].z), "=r"(w[i].w) : "r"(wa));
      if (!KPERM) {
        const uint32_t sa = ws_s + st * WSS + u * REC + NT * 512 + i * 64 + g * 8;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s[i].x), "=r"(s[i].y) : "r"(sa));
      }
    }
    if (KPERM) {
      const uint32_t sa = OPA ? slane + st * WSS + u * REC
                              : ws_s + st * WSS + u * REC + NT * 512 + lane * 2 * NT;
      if (NT == 2) {
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(s[0].x) : "r"(sa));
      } else {
        uint16_t h;
        asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h) : "r"(sa));
        s[0].x = h;
      }
    }
  };
  const uint32_t xlk = (XONE ? (g ? zr_s - xs_s : 0u) : (uint32_t)(g * LDX * 2)) + t * 32;
  uint32_t sink = 0;
  auto mma_or_keep = [&](float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if (NO_MMA)
      sink ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ b0 ^ b1;
    else
      mma(c, a, b0, b1);
  };
  uint32_t bd_w = ws_s + lane * 16, bd_s = ws_s + 2048 + lane * 8, bd_x = xs_s + lane * 8;
  uint32_t bd_p = xs_s + BD_B + 4 * (16 * (lane >> 2) + 4 * (lane & 3) + (lane >= 16));
  uint32_t bd_b = xs_s + BD_B + (g == t ? 64 * t : g == t + 4 ? 64 * g : BD_Z);
  uint32_t bd_c = 0x38000000u;
  if constexpr (BD) {
    asm("" : "+r"(bd_w));
    asm("" : "+r"(bd_s));
    if constexpr (!BDR) {
      asm("" : "+r"(bd_x));
      asm("" : "+r"(bd_p));
    }
    asm("" : "+r"(bd_b));
    asm("" : "+r"(bd_c));
  }
  auto bd_stage = [&](int st, int c, uint2 xv) {
    if constexpr (BD || BDM) {
      const uint32_t ws = st * WSS, xs = BDR ? c * BDR_REC : st * X_STAGE * 2;
      uint4 w[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(w[i][h].x), "=r"(w[i][h].y), "=r"(w[i][h].z), "=r"(w[i][h].w)
                       : "r"(bd_w + ws + i * 1024 + h * 512));
      uint2 sw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(sw.x), "=r"(sw.y) : "r"(bd_s + ws));
      if constexpr (!BDR) {
        uint2 v = xv;
        if constexpr (!PNORM) asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(bd_x + xs));
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(bd_p + xs), "r"(bf16x2_fma0(v.x, BD_PRE)) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(bd_p + xs + 8), "r"(bf16x2_fma0(v.y, BD_PRE)) : "memory");
        __syncwarp();
      }
      uint4 bq[4];
#pragma unroll
      for (int h = 0; h < 4; ++h)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bq[h].x), "=r"(bq[h].y), "=r"(bq[h].z), "=r"(bq[h].w)
                     : "r"(bd_b + xs + h * 16));
      float d[2][4];
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t a[4];
          place6((&w[i][j >> 2].x)[j & 3], a);
          const uint32_t b0 = (&bq[j >> 1].x)[(j & 1) * 2], b1 = (&bq[j >> 1].x)[(j & 1) * 2 + 1];
          if (j == 0)
            mma_z(d[i], a, b0, b1);
          else
            mma(d[i], a, b0, b1);
        }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float f[4];
        bd_scales(i ? sw.y : sw.x, bd_c, f);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[i][0][r] = fmaf(d[i][r], f[r], acc[i][0][r]);
      }
    }
  };
  auto compute = [&](int NJV, int st, const uint4 (&w0)[NT], const uint2 (&s0)[NT]) {
    if constexpr (BD) {
      bd_stage(st, 0, make_uint2(0u, 0u));
      return;
    }
    const uint32_t xb = xs_s + st * X_STAGE * 2 + xlane;
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      uint4 w[NT];
      uint2 s[NT];
      if (LOOK && u == 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i) w[i] = w0[i], s[i] = s0[i];
      } else {
        ld_rec(st, u, w, s);
      }
      if (KPERM) {
        uint32_t sp[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) sp[i] = scale_kp<FAST, R9>(s[0].x, i);
        uint4 bq[NJ][2];
#pragma unroll
        for (int j = 0; j < NJV; ++j) {
          if (NJV > 1 && !((EX2 && NJV == 2) || (GD3 && NJV == 3)) && j > 0 && j * 8 >= nvalid) break;
          const uint32_t a = xs_s + st * X_STAGE * 2 + xlk + (j * 8 * LDX + u * 64) * 2;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(bq[j][0].x), "=r"(bq[j][0].y), "=r"(bq[j][0].z), "=r"(bq[j][0].w) : "r"(a));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(bq[j][1].x), "=r"(bq[j][1].y), "=r"(bq[j][1].z), "=r"(bq[j][1].w) : "r"(a + 16));
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            uint32_t a[4];
            if (NO_DEQ)
              a[0] = a[1] = a[2] = a[3] = (&w[i].x)[kt];
            else if (R9)
              dequant_r9((&w[i].x)[kt], sp[i], a);
            else
              dequant_sp((&w[i].x)[kt], sp[i], a);
#pragma unroll
            for (int j = 0; j < NJV; ++j)
              if (NJV == 1 || ((EX2 && NJV == 2) || (GD3 && NJV == 3)) || j == 0 || j * 8 < nvalid)
                mma_or_keep(acc[i][j], a, (&bq[j][kt >> 1].x)[(kt & 1) * 2], (&bq[j][kt >> 1].x)[(kt & 1) * 2 + 1]);
          }
        }
        continue;
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const int k0 = u * 64 + kt * 16;
        uint32_t b[NJ][2];
#pragma unroll
        for (int j = 0; j < NJV; j += 2) {
          if (NJV > 1 && !((EX2 && NJV == 2) || (GD3 && NJV == 3)) && j > 0 && j * 8 >= nvalid) break;
          const uint32_t a = xb + (j * 8 * LDX + k0) * 2;
          if (j + 1 < NJV) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j + 1 < NJ ? j + 1 : j][0]),
                           "=r"(b[j + 1 < NJ ? j + 1 : j][1])
                         : "r"(a));
          } else {
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[j][0]), "=r"(b[j][1]) : "r"(a));
          }
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t a[4];
          if (NO_DEQ)
            a[0] = a[1] = a[2] = a[3] = (&w[i].x)[kt];
          else if (R9)
            dequant_r9((&w[i].x)[kt], scale_r9<FAST>(s[i], kt), a);
          else if (SPAIR)
            dequant_sp((&w[i].x)[kt], scale_pair<FAST>(s[i].x, s[i].y, kt), a);
          else
            dequant((&w[i].x)[kt], scale2<FAST>(s[i].x, kt), scale2<FAST>(s[i].y, kt), a);
#pragma unroll
          for (int j = 0; j < NJV; ++j)
            if (NJV == 1 || ((EX2 && NJV == 2) || (GD3 && NJV == 3)) || j == 0 || j * 8 < nvalid) mma_or_keep(acc[i][j], a, b[j][0], b[j][1]);
        }
      }
    }
  };
  if (!WFIRST && !GATED) load_w_prologue();
  if (EACQ && g2f) {
    if (tid == ACQ_TID) {
      if (g2v >= K / 16)
        fence_acquire_gpu();
      else
        wait_relaxed(na.g2f_cnt + blk * G2F_STRIDE, K / 16);
    }
    __syncthreads();
  } else if (!GATED && g2f) {
    if (tid == 0) wait_at_least(na.g2f_cnt + blk * G2F_STRIDE, K / 16);
    __syncthreads();
  } else if (!GATED && !TSB) {
    pdl_wait();
  }
  if (!GATED && TSA) pdl_trigger();
  uint2 bdr_x[BDR ? BDR_CH : 1];
  if constexpr (BDR) {
#pragma unroll
    for (int c = 0; c < BDR_CH; ++c)
      if (c < nch)
        asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];" : "=r"(bdr_x[c].x), "=r"(bdr_x[c].y)
                     : "l"(bdx_src + (size_t)c * KC * 2));
  }
#pragma unroll
  for (int st = 0; st < PRO; ++st) {
    if (st < nch) {
      if (GATED && BULK) load_w(st, st);
      if (XPIPE) {
        load_x(st, st);
        cp_async_arrive(xbar_s + st * 8);
      }
      if (GATED && !WFIRST && !BULK) load_w(st, st);
      if (!XPIPE) load_x(st, st);
    }
    if (!BLKX) cp_commit();
  }
  auto bdr_pass = [&](int c0, int c1) {
    const bool hi = lane >= 16;
#pragma unroll
    for (int c = c0; c < c1; ++c)
      if (c < nch) {
        const uint32_t p0 = bf16x2_fma0(bdr_x[c].x, BD_PRE), p1 = bf16x2_fma0(bdr_x[c].y, BD_PRE);
        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(xs_s + c * BDR_REC + lane * 16),
                     "r"(hi ? 0u : p0), "r"(hi ? p0 : 0u), "r"(hi ? 0u : p1), "r"(hi ? p1 : 0u) : "memory");
      }
  };
  if constexpr (BDR) {
    bdr_pass(0, BDR_PRE);
    __syncwarp();
  }
  auto main_loop = [&](auto njv) {
    uint32_t ph = 0;
    uint4 wl[NT];
    uint2 sl[NT];
    for (int c0 = 0; c0 < nch; c0 += STAGES, ph ^= 1) {
#pragma unroll
      for (int st = 0; st < STAGES; ++st) {
        const int c = c0 + st;
        if (c < nch) {
          if (BDRF && c == 0) cp_wait<STAGES - 1>();
          else if (!BLKX) cp_wait<LOOK ? STAGES - 3 : STAGES - 2>();
          if (XPIPE) mbar_wait_cta(xbar_s + st * 8, ph);
          else if (NTILE == 1) __syncwarp();
          else slice_sync<KSPLIT, GT>(ks);
          const int nc = NO_REFILL ? nch : c + STAGES - 1;
          const int rs = (st + STAGES - 1) % STAGES;
          if (BLKS && nc < nch) load_w(nc, rs);
          if (EARLY) {
            if (nc < nch) load_stage(nc, rs);
            cp_commit();
          }
          if ((BLKS || BLKE) && (!NO_REFILL || c < STAGES - 1)) mbar_wait(wbar_s + st * 8, ph);
          uint4 wn[NT];
          uint2 sn[NT];
          if (LOOK) {
            if (c == 0) ld_rec(st, 0, wl, sl);
            if (c + 1 < nch) ld_rec((st + 1) % STAGES, 0, wn, sn);
          }
          if (!NO_MATH) {
            if constexpr (PNORM)
              bd_stage(st, c, xq[st]);
            else if constexpr (BDR || decltype(njv)::value == 0)
              bd_stage(st, c, make_uint2(0u, 0u));
            else
              compute(decltype(njv)::value, st, wl, sl);
          }
          if (LOOK) {
#pragma unroll
            for (int i = 0; i < NT; ++i) wl[i] = wn[i], sl[i] = sn[i];
          }
          if (XPIPE) {
            __syncwarp();
            if (lane == 0) mbar_arrive(xbar_s + (STAGES + st) * 8);
            if (nc < nch) {
              if (c > 0) mbar_wait_cta(xbar_s + (STAGES + rs) * 8, st == 0 ? ph ^ 1 : ph);
              if (BLKX) load_w(nc, rs);
              if (!G0_NOX) load_x(nc, rs);
              cp_async_arrive(xbar_s + rs * 8);
              if (!BLKX && !G0_NOW) load_w(nc, rs);
            }
            if (!BLKX) cp_commit();
          } else if (!EARLY) {
            if (BLKE) {
              __syncwarp();
              if (lane == 0) mbar_arrive(wbar_s + (STAGES + st) * 8);
              if (tid == 0 && nc < nch) {
                if (c > 0) mbar_wait(wbar_s + (STAGES + rs) * 8, st == 0 ? ph ^ 1 : ph);
                load_w(nc, rs);
              }
            }
            if (!(BDRF && c == 0)) {
              if (nc < nch) load_stage(nc, rs);
              cp_commit();
            }
          }
          if (BDR_PRE < BDR_CH && c == 0) bdr_pass(BDR_PRE, BDR_CH);
        }
      }
      if constexpr (PNORM) {
#pragma unroll
        for (int i = 0; i + STAGES < 8; ++i) xq[i] = xq[i + STAGES];
      }
    }
  };
  float npw[NPART ? NT : 1][2];
  if constexpr (NPART) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) npw[i][h] = nw1l(na.nw + nt * 32 + g + i * 16 + h * 8);
  }
  if constexpr (PNORM) {
    __shared__ float pn_red[16];
    float gs[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float v[4] = {__uint_as_float(xr[c].x << 16), __uint_as_float(xr[c].x & 0xFFFF0000u),
                          __uint_as_float(xr[c].y << 16), __uint_as_float(xr[c].y & 0xFFFF0000u)};
      float e = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) e = fmaf(v[i], v[i], e);
      float g = __shfl_sync(0xffffffffu, e, lane & ~1);
#pragma unroll
      for (int i = 0; i < 4; ++i) g = fmaf(v[i], v[i], g);
      gs[c] = g;
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float a = __shfl_sync(0xffffffffu, gs[2 * q], 2 * (lane & 15) + 1);
      const float b = __shfl_sync(0xffffffffu, gs[2 * q + 1], 2 * (lane & 15) + 1);
      float ss = lane < 16 ? a : b;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
      if (lane == 0) pn_red[4 * ks + q] = ss;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += pn_red[w];
    const float rrms = rsqrtf(tot * (1.0f / 4096) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const uint32_t r[2] = {xr[c].x, xr[c].y}, wq[2] = {pnw[c].x, pnw[c].y};
      uint32_t o[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __nv_bfloat16 lo = __float2bfloat16_rn(__uint_as_float(r[h] << 16) * rrms * nw1(wq[h] << 16));
        const __nv_bfloat16 hi = __float2bfloat16_rn(__uint_as_float(r[h] & 0xFFFF0000u) * rrms * nw1(wq[h] & 0xFFFF0000u));
        o[h] = (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
      }
      xq[c] = make_uint2(o[0], o[1]);
    }
  }
  if (BDM && bdb) {
    asm("" : "+r"(bd_w));
    asm("" : "+r"(bd_s));
    asm("" : "+r"(bd_x));
    asm("" : "+r"(bd_p));
    asm("" : "+r"(bd_b));
    asm("" : "+r"(bd_c));
    main_loop(std::integral_constant<int, 0>{});
  } else if (GDISP && nvalid <= 8)
    main_loop(std::integral_constant<int, 1>{});
  else if (GD2 && nvalid <= 16)
    main_loop(std::integral_constant<int, GD2 ? 2 : NJ>{});
  else if (GD3 && nvalid <= 24)
    main_loop(std::integral_constant<int, GD3 ? 3 : NJ>{});
  else
    main_loop(std::integral_constant<int, NJ>{});
  if (!TRIG0 && (!RLOOP || row == 0)) pdl_trigger();
  if (NO_MMA && sink == 0x9E3779B9u) acc[0][0][0] = 1.f;
  constexpr bool DQ17 = OKC_DQT17 && BD && KSPLIT > 1 && !(FNORM && !GATED);
  if constexpr (DQ17) {
    static_assert(NT == 2, "DQT-17: two tiles a warp");
    float rv;
    {
      float r[2][2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float r0 = acc[i][0][0] + acc[i][0][1], r1 = acc[i][0][2] + acc[i][0][3];
        r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
        r[i][0] = r0;
        r[i][1] = r1;
      }
      rv = (t >> 1) ? ((t & 1) ? r[1][1] : r[1][0]) : ((t & 1) ? r[0][1] : r[0][0]);
    }
    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    if (ks > 0) red[((ks - 1) * NTILE + wi) * 32 + lane] = rv;
    __syncthreads();
    if (ks > 0) return more;
#pragma unroll
    for (int kk = 1; kk < KSPLIT; ++kk) rv += red[((kk - 1) * NTILE + wi) * 32 + lane];
    const float v1 = __shfl_down_sync(0xffffffffu, rv, 1), v2 = __shfl_down_sync(0xffffffffu, rv, 2);
    const float v3 = __shfl_down_sync(0xffffffffu, rv, 3);
    acc[0][0][0] = rv;
    acc[0][0][2] = v1;
    acc[1][0][0] = v2;
    acc[1][0][2] = v3;
  } else if (KSPLIT > 1) {
    constexpr int R = NT * NJ * 4;
    cp_wait<0>();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    if (ks > 0) {
      float* dst = red + ((ks - 1) * NTILE + wi) * R * 32;
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) dst[((i * NJ + j) * 4 + r) * 32 + lane] = acc[i][j][r];
    }
    __syncthreads();
    if (ks > 0 && !(FNORM && !GATED)) return more;
#pragma unroll
    for (int kk = 1; kk < (ks == 0 ? KSPLIT : 1); ++kk) {
      const float* src = red + ((kk - 1) * NTILE + wi) * R * 32;
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[i][j][r] += src[((i * NJ + j) * 4 + r) * 32 + lane];
    }
  }
  if constexpr (KHALF) {
    if (kj >= 0) {
      __shared__ int khs;
      const int kt = kj >> 1, kp = kj & 1;
      int* const kc = na.g2f_cnt + K2_CNT_OFF + kt;
      float4* const part = reinterpret_cast<float4*>(na.ssp) + (BT == 8 ? 16384 : 0) + (size_t)kt * 2 * NT * NJ * GT + gtid;
      if (tid == 0) khs = ld_acquire(kc);
      slice_sync<1, GT>(0);
      if (khs == 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int j = 0; j < NJ; ++j)
            part[(size_t)((kp * NT + i) * NJ + j) * GT] = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
        slice_sync<1, GT>(0);
        if (tid == 0) khs = atom_add_acq_rel(kc, 1);
        slice_sync<1, GT>(0);
        if (khs == 0) return more;
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const float4 o = __ldcg(part + (size_t)(((1 - kp) * NT + i) * NJ + j) * GT);
          acc[i][j][0] += o.x;
          acc[i][j][1] += o.y;
          acc[i][j][2] += o.z;
          acc[i][j][3] += o.w;
        }
      if (tid == 0) *kc = 0;
    }
  }
  if constexpr (BD || BDM) {
    if (!DQ17 && (BD || bdb)) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        float r0 = acc[i][0][0] + acc[i][0][1], r1 = acc[i][0][2] + acc[i][0][3];
        r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
        acc[i][0][0] = r0;
        acc[i][0][2] = r1;
      }
    }
  }
  const float gs = gscale[eg] * (BD || (BDM && bdb) ? BD_UNSCALE : R9 ? R9_UNSCALE : 128.f);
  const int n0 = nt * (PAIR ? 32 : 16) + g;
  constexpr bool FN = FNORM && !GATED;
  float nwv[NT][2], sq[NJ][2];
  int sqp[NPART ? NJ : 1][2];
  if (FN) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) nwv[i][h] = 1.f + __bfloat162float(na.nw[n0 + i * 16 + h * 8]);
  }
  if constexpr (NPART) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) nwv[i][h] = npw[i][h];
  }
  if (ks == 0) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        sq[j][cc] = 0.f;
        const int slot = blk * BT + j * 8 + 2 * t + cc;
        const int p = DIRECT ? dpair(slot - blk * BT) : SELF ? prs[slot - blk * BT] : sorted[slot];
        if constexpr (NPART) sqp[j][cc] = p;
        if (p < 0) continue;
        const size_t orow = GATED ? (size_t)slot : (size_t)p;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          if (GATED) {
            const float gt = bf16_round(acc[0][j][h * 2 + cc] * gs);
            const float up = bf16_round(acc[1][j][h * 2 + cc] * gs);
            out[orow * N + n0 + h * 8] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
          } else {
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const __nv_bfloat16 yb = __float2bfloat16_rn(acc[i][j][h * 2 + cc] * gs);
              out[orow * N + n0 + i * 16 + h * 8] = yb;
              if (FN || NPART) {
                const float v = __bfloat162float(yb) * nwv[i][h];
                sq[j][cc] += v * v;
              }
            }
          }
        }
      }
    }
  }
  if constexpr (NPART) {
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        sq[j][cc] += __shfl_xor_sync(0xffffffffu, sq[j][cc], 4);
        sq[j][cc] += __shfl_xor_sync(0xffffffffu, sq[j][cc], 8);
        sq[j][cc] += __shfl_xor_sync(0xffffffffu, sq[j][cc], 16);
      }
    if (g == 0)
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc)
          if (sqp[j][cc] >= 0) na.ssp[(size_t)sqp[j][cc] * (N / 32) + nt] = sq[j][cc];
  }
  if (GATED && g2f) {
    slice_sync<1, GT>(0);
    if (tid == 0) red_release_add(na.g2f_cnt + blk * G2F_STRIDE, NTILE);
  }
  if (TSB) pdl_wait();
  if constexpr (TIMELINE) {
    if (tid == 0) {
      unsigned long long t1;
      unsigned smid;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
      unsigned long long* d = reinterpret_cast<unsigned long long*>(na.ssp) + 4 * (blockIdx.y * gridDim.x + blockIdx.x);
      d[0] = tl_entry;
      d[1] = tl_route;
      d[2] = t1;
      d[3] = ((unsigned long long)smid << 16) | (unsigned)blk;
    }
  }
  if constexpr (SIGNAL) {
    slice_sync<1, GT>(0);
    if (tid < BT) {
      const int p = DIRECT ? dpair(tid) : SELF ? prs[tid] : sorted[blk * BT + tid];
      if (p >= 0) red_release_add(na.cnt + p / 8, 1);
    }
  }
  if constexpr (FN) {
    constexpr int NTH = NW * 32, H = NORM_H_DEV;
    __shared__ float fred[NTILE][BT];
    __shared__ int fin[BT];
    __shared__ float fsc[8];
    if (ks == 0) {
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
          float v = sq[j][cc];
          v += __shfl_xor_sync(0xffffffffu, v, 4);
          v += __shfl_xor_sync(0xffffffffu, v, 8);
          v += __shfl_xor_sync(0xffffffffu, v, 16);
          if (g == 0) fred[wi][j * 8 + 2 * t + cc] = v;
        }
    }
    __threadfence();
    __syncthreads();
    const int nnt = N / ((PAIR ? 32 : 16) * NTILE);
    const int ntb = NFIRST ? blockIdx.x : blockIdx.y;
    if (tid < BT) {
      const int p = DIRECT ? dpair(tid) : sorted[blk * BT + tid];
      int f = -1;
      if (p >= 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < NTILE; ++w) tot += fred[w][tid];
        na.ssp[(size_t)p * nnt + ntb] = tot;
        const int T = p / 8;
        int nl = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = __ldcg(na.ids + T * 8 + k) - local_start;
          nl += e >= 0 && e < LC;
        }
        __threadfence();
        if (atomicAdd(&na.cnt[T], 1) == nl * nnt - 1) f = T;
      }
      fin[tid] = f;
    }
    __syncthreads();
    for (int r = 0; r < BT; ++r) {
      const int T = fin[r];
      if (T < 0) continue;
      __threadfence();
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int e = __ldcg(na.ids + T * 8 + k) - local_start;
        if (!(e >= 0 && e < LC)) continue;
        float v = 0.f;
        for (int i = tid; i < nnt; i += NTH) v += __ldcg(na.ssp + (size_t)(T * 8 + k) * nnt + i);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
        float* wred = &fred[0][0];
        if (lane == 0) wred[warp] = v;
        __syncthreads();
        if (tid == 0) {
          float tot = 0.f;
          for (int w = 0; w < NW; ++w) tot += wred[w];
          fsc[k] = __ldcg(na.tw + T * 8 + k) * rsqrtf(tot / H + na.eps);
        }
        __syncthreads();
      }
      for (int c = tid * 8; c < H; c += NTH * 8) {
        float o[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) o[i] = 0.f;
        const float4 wa = nw4(na.nw + c);
        const float4 wb = nw4(na.nw + c + 4);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = __ldcg(na.ids + T * 8 + k) - local_start;
          if (!(e >= 0 && e < LC)) continue;
          const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(out + (size_t)(T * 8 + k) * H + c));
          const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
          for (int i = 0; i < 8; ++i) o[i] += fsc[k] * (__bfloat162float(hv[i]) * wv[i]);
        }
        uint4 ov;
        __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
        for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(o[i]);
        *reinterpret_cast<uint4*>(na.out + (size_t)T * H + c) = ov;
      }
      if (tid == 0) na.cnt[T] = 0;
      __syncthreads();
    }
  }
  return more;
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__device__ __noinline__ void moe_gemm_more_rows(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, RouteP sorted,
    RouteP bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  for (int row = 1;; ++row) {
    __syncthreads();
    if (!moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                       local_start, LC, N, K, part, nparts, maxb, na,
                                                                       row))
      return;
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32) moe_gemm_kernel(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, RouteP sorted,
    RouteP bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  if constexpr (!row_loop<GATED, VAR>()) {
    moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp, local_start,
                                                                  LC, N, K, part, nparts, maxb, na, 0);
  } else if (moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                           local_start, LC, N, K, part, nparts, maxb,
                                                                           na, 0)) {
    moe_gemm_more_rows<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                        local_start, LC, N, K, part, nparts, maxb, na);
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32, BT == 16 ? HOT_MINB16 : 2) moe_gemm_hot_kernel(
    const __nv_bfloat16* __restrict__ act, const uint4* __restrict__ W, const uint2* __restrict__ S,
    const float* __restrict__ gscale, __nv_bfloat16* __restrict__ out, RouteP sorted,
    RouteP bexp, int local_start, int LC, int N, int K, int part, int nparts, int maxb,
    NormArgs na) {
  if constexpr (!row_loop<GATED, VAR>()) {
    moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp, local_start,
                                                                  LC, N, K, part, nparts, maxb, na, 0);
  } else if (moe_gemm_row<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp,
                                                                           local_start, LC, N, K, part, nparts, maxb,
                                                                           na, 0)) {
    moe_gemm_more_rows<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, (VAR & ~4096)>(
        act, W, S, gscale, out, sorted, bexp, local_start, LC, N, K, part, nparts, maxb, na);
  }
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
void launch_tiled(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S, const torch::Tensor& gscale,
                  torch::Tensor& out, const torch::Tensor& sorted, const torch::Tensor& bexp, int local_start, int LC,
                  int N, int K, int part, int nparts, const NormArgs& na) {
  constexpr int NT = GATED || (VAR & 2048) ? 2 : 1;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int KC = 64 * KU;
  constexpr int XR = (VAR & 32768) && (VAR & 1024) ? 1 : BT;
  constexpr bool XPIPE = (VAR & 32768) && !(VAR & 1024);
  constexpr int XST = bd_compact_x<GATED, FAST, VAR>() ? BD_XSTAGE : XR * (KC + 8);
  constexpr int WBARS = (VAR & 16) && !XPIPE ? (KSPLIT > 1 ? 2 : 1) * STAGES : 0;
  constexpr bool BDR = bd_resident<GATED, FAST, VAR>();
  if constexpr (BDR) TORCH_CHECK(K <= KSPLIT * KC * BDR_CH, "resident B: at most BDR_CH chunks per K slice");
  int smem_bytes = KSPLIT * (BDR ? BDR_CH * BDR_REC : STAGES * XST * 2) +
                   (XR == 1 && BT > 1 ? STAGES * (KC + 8) * 2 : 0) +
                   NW * STAGES * NT * KU * (32 * 16 + 8 * 8) + (XPIPE ? 2 * STAGES * 8 : 0) + WBARS * 8 + SMEM_ALIGN;
  if constexpr ((VAR & 4096) != 0) {
    constexpr int S32 = GATED ? 4 : HOT_G2S;
    constexpr int hs = BT == 32 ? std::max(HotCfg<8, 64, 2, S32>::SMEM, HotCfg<8, 128, 1, S32>::SMEM)
                                : HotCfg<4, 64, HOT_KU16, HOT_S16>::SMEM;
    smem_bytes = std::max(smem_bytes, hs + SMEM_ALIGN);
    TORCH_CHECK(K % (SASW_DU ? 512 : 256) == 0 && N % (NTILE * 16) == 0,
                "dense tiles: K a multiple of 256 (DU: 512, whole trips of S stages)");
  }
  constexpr bool NFIRST = VAR & 2;
  constexpr int TW = !GATED && (VAR & 2048) ? 32 : 16;
  decltype(&moe_gemm_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>) kern;
  if constexpr ((VAR & 4096) != 0) kern = moe_gemm_hot_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>;
  else kern = moe_gemm_kernel<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>;
  TORCH_CHECK(K % (KSPLIT * KC) == 0 && N % (TW * NTILE) == 0, "shape does not fit the tile config");
  if constexpr (!GATED && NFIRST && (BT >= 16 || (BT == 8 && NTILE == 2 && KSPLIT == 2 && STAGES == 3)) && (VAR & 1048576) && (VAR & 2048) && (VAR & 4) && !(VAR & 1024))
    TORCH_CHECK(K % (2 * KSPLIT * KC) == 0 && nparts == 1 && na.tail <= 31 &&
                    (na.tail <= 0 || (na.g2f_cnt != nullptr && na.ssp != nullptr)),
                "K halves: K a multiple of two slices' chunks, one partition, counters and partials");
  if constexpr (!GATED && BT == 8 && (VAR & 1048576) && (VAR & 2048) && (VAR & (2 | 1024)) &&
                !(VAR & (524288 | 16777216 | 4194304 | 1073741824)))
    TORCH_CHECK(na.ssp != nullptr && na.nw != nullptr && N % 32 == 0, "NPART: partials and (1 + w)");
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  if constexpr (GATED && BT < 32 && (VAR & 536870912))
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  const int maxb = bexp.size(0) - 1;
  int nb = (maxb - part + nparts - 1) / nparts;
  if (row_loop<GATED, VAR>() && na.tail > 0) nb = std::min(nb, (na.tail - part + nparts - 1) / nparts);
  if (nb <= 0) return;
  const dim3 grid = NFIRST ? dim3(N / (TW * NTILE), nb) : dim3(nb, N / (TW * NTILE));
  NormArgs nk = na;
  if (VAR & 1024) nk.M = (int)(sorted.numel() / 8);
  launch_k(!(GATED && (VAR & 4194304)), kern, grid, dim3(NW * 32), smem_bytes,
           (const __nv_bfloat16*)act.data_ptr(), (const uint4*)W.data_ptr(), (const uint2*)S.data_ptr(),
           gscale.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), sorted.data_ptr<int>(),
           bexp.data_ptr<int>(), local_start, LC, N, K, part, nparts, maxb, nk);
}
template <bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES, int VAR>
void launch(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S, const torch::Tensor& gscale,
            torch::Tensor& out, const torch::Tensor& sorted, const torch::Tensor& bexp, int local_start, int LC,
            int N, int K, int part, int nparts, const NormArgs& na) {
  constexpr bool BDBIT = (VAR & 1) && (VAR & 1024) && !(VAR & (2 | 8388608));
  constexpr bool BDMBIT = (VAR & 1) && BT == 8 && (VAR & 2) && !(VAR & 4194304);
  if constexpr ((BDBIT || BDMBIT) && !(FAST && (GATED || (VAR & 2048)))) {
    TORCH_CHECK(false, "a BD / BDM config (VAR 1) needs fast scales and two n16 tiles per warp");
  } else {
    launch_tiled<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, VAR>(act, W, S, gscale, out, sorted, bexp, local_start,
                                                                 LC, N, K, part, nparts, na);
  }
}
constexpr int NORM_H = 4096, NORM_THREADS = 512;
__global__ void __launch_bounds__(NORM_THREADS) norm_sum_kernel(
    const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids, const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, int local_start, int LC, float eps,
    int* __restrict__ cnt, int nnt, int nzero, int early, int* __restrict__ rr) {
  constexpr int NWARP = NORM_THREADS / 32;
  __shared__ float red[8][NWARP];
  if (nnt < 0) {
    pdl_wait();
    return;
  }
  const int t = blockIdx.x, tid = threadIdx.x;
  const int c0 = tid * 8;
  float w[8];
  {
    const float4 a = nw4(nw + c0);
    const float4 b = nw4(nw + c0 + 4);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  }
  bool loc[8];
  float twk[8];
  auto routing = [&]() {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int e = __ldcg(ids + t * 8 + k) - local_start;
      loc[k] = e >= 0 && e < LC;
      twk[k] = __ldcg(tw + t * 8 + k);
    }
  };
  if (rr != nullptr && nnt == 0) {
    if (tid == 0) wait_at_least(rr, 1);
    __syncthreads();
    routing();
  }
  if (nnt > 0) {
    routing();
    if (early) pdl_trigger();
    if (tid == 0) {
      int nl = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k) nl += loc[k];
      if (nl) {
        while (ld_acquire(cnt + t) < nl * nnt) __nanosleep(32);
        cnt[t] = 0;
      }
    }
    __syncthreads();
  } else {
    if (early) pdl_trigger();
    pdl_wait();
    if (rr == nullptr) routing();
    if (t == 0)
      for (int b = tid; b < nzero; b += NORM_THREADS) cnt[b * G2F_STRIDE] = 0;
  }
  if (!early) pdl_trigger();
  float v[8][8], ss[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ss[k] = 0.f;
    if (loc[k]) {
      const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + k) * NORM_H + c0));
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[k][i] = __bfloat162float(h[i]) * w[i];
        ss[k] += v[k][i] * v[k][i];
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!loc[k]) continue;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], d);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss[k];
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!loc[k]) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NWARP; ++i) tot += red[k][i];
    const float sc = twk[k] * rsqrtf(tot / NORM_H + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += sc * v[k][i];
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * NORM_H + c0) = o;
}
constexpr int NORM_LEAN_MIN = 8;
__global__ void __launch_bounds__(NORM_THREADS, 2) norm_lean_kernel(
    const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids, const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, int local_start, int LC, float eps,
    int* __restrict__ cnt, int nnt, int nzero, int early, int* __restrict__ rr) {
  constexpr int NWARP = NORM_THREADS / 32;
  __shared__ float red[8][NWARP];
  if (nnt < 0) {
    pdl_wait();
    return;
  }
  const int t = blockIdx.x, tid = threadIdx.x;
  const int c0 = tid * 8;
  auto weights = [&](float (&w)[8]) {
    const float4 a = nw4(nw + c0);
    const float4 b = nw4(nw + c0 + 4);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
  };
  __shared__ float s_tw[8];
  __shared__ unsigned s_loc;
  auto routing = [&]() {
    if (tid < 32) {
      const int e = tid < 8 ? __ldcg(ids + t * 8 + tid) - local_start : -1;
      const unsigned m = __ballot_sync(0xffffffffu, e >= 0 && e < LC);
      if (tid < 8) s_tw[tid] = __ldcg(tw + t * 8 + tid);
      if (tid == 0) s_loc = m;
    }
    __syncthreads();
    return s_loc;
  };
  unsigned locm = 0;
  if (rr != nullptr && nnt == 0) {
    if (tid == 0) wait_at_least(rr, 1);
    __syncwarp();
    locm = routing();
  }
  if (nnt > 0) {
    locm = routing();
    if (early) pdl_trigger();
    if (tid == 0 && locm) {
      while (ld_acquire(cnt + t) < __popc(locm) * nnt) __nanosleep(32);
      cnt[t] = 0;
    }
    __syncthreads();
  } else {
    if (early) pdl_trigger();
    pdl_wait();
    if (t == 0)
      for (int b = tid; b < nzero; b += NORM_THREADS) cnt[b * G2F_STRIDE] = 0;
    if (rr == nullptr) locm = routing();
  }
  if (!early) pdl_trigger();
  auto bf = [](const uint4& r, int i) {
    const uint32_t x = i < 2 ? r.x : i < 4 ? r.y : i < 6 ? r.z : r.w;
    return __uint_as_float(i & 1 ? x & 0xFFFF0000u : x << 16);
  };
  uint4 raw[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    if (locm >> k & 1) raw[k] = __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + k) * NORM_H + c0));
  float w[8];
  weights(w);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!(locm >> k & 1)) continue;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float v = bf(raw[k], i) * w[i];
      ss += v * v;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    if ((tid & 31) == 0) red[k][tid >> 5] = ss;
  }
  __syncthreads();
  weights(w);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (!(locm >> k & 1)) continue;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NWARP; ++i) tot += red[k][i];
    const float sc = s_tw[k] * rsqrtf(tot / NORM_H + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += sc * (bf(raw[k], i) * w[i]);
  }
  uint4 o;
  __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int i = 0; i < 8; ++i) oh[i] = __float2bfloat16_rn(acc[i]);
  *reinterpret_cast<uint4*>(out + (size_t)t * NORM_H + c0) = o;
}
constexpr int NPART_SL = NORM_H / 32;
constexpr int NPART_NC = 4;
template <int CT> struct NPartY { using V = uint4; };
template <> struct NPartY<4> { using V = uint2; };
template <int CT, int T>
__global__ void __launch_bounds__(T, 1) norm_part_kernel(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ part, const int* __restrict__ ids,
    const float* __restrict__ tw, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, int local_start,
    int LC, float eps, int* __restrict__ cnt, int nzero, int early, int* __restrict__ rr) {
  static_assert((CT == 4 || CT == 8) && T % 32 == 0 && NORM_H % (CT * T) == 0 && NPART_SL == 128,
                "4 or 8 channels per thread, whole warps, a float4 of partials per lane");
  constexpr int NV = CT / 2;
  using YV = typename NPartY<CT>::V;
  const int t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
  const int c0 = (blockIdx.x * T + tid) * CT;
  float w[CT];
#pragma unroll
  for (int i = 0; i < CT; i += 2) {
    const float2 a = nw2(nw + c0 + i);
    w[i] = a.x;
    w[i + 1] = a.y;
  }
  int e = -1;
  float twl = 0.f;
  auto routing = [&]() {
    e = lane < 8 ? __ldcg(ids + t * 8 + lane) - local_start : -1;
    twl = lane < 8 ? __ldcg(tw + t * 8 + lane) : 0.f;
  };
  if (rr != nullptr) {
    if (lane == 0) wait_at_least(rr, 1);
    __syncwarp();
    routing();
  }
  __nv_bfloat16* dst = out + (size_t)t * NORM_H + c0;
  if (nzero < 0) {
    float s = twl + (float)e;
#pragma unroll
    for (int i = 0; i < CT; ++i) s += w[i];
    *dst = __float2bfloat16_rn(s);
    return;
  }
  if (early) pdl_trigger();
  pdl_wait();
  if (!early) pdl_trigger();
  if (rr == nullptr) routing();
  const unsigned locm = __ballot_sync(0xffffffffu, e >= 0 && e < LC);
  float acc[CT];
#pragma unroll
  for (int i = 0; i < CT; ++i) acc[i] = 0.f;
  if (locm != 0) {
    const int nl = __popc(locm), s0 = __ffs(locm) - 1;
    const __nv_bfloat16* yt = y + (size_t)t * 8 * NORM_H + c0;
    const float* pt = part + (size_t)t * 8 * NPART_SL + 4 * lane;
    auto sum = [&](const YV& r, float sc) {
      const uint32_t* x = reinterpret_cast<const uint32_t*>(&r);
#pragma unroll
      for (int i = 0; i < CT; ++i)
        acc[i] += sc * (__uint_as_float(i & 1 ? x[i / 2] & 0xFFFF0000u : x[i / 2] << 16) * w[i]);
    };
    auto scale = [&](const float4& p, int s) {
      float ss = (p.x + p.y) + (p.z + p.w);
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
      return __shfl_sync(0xffffffffu, twl, s) * rsqrtf(ss / NORM_H + eps);
    };
    unsigned m = locm;
    int sj[NPART_NC];
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) {
      sj[j] = m ? __ffs(m) - 1 : s0;
      m &= m - 1;
    }
    YV r[NPART_NC];
    float4 p[NPART_NC];
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) {
      r[j] = __ldcg(reinterpret_cast<const YV*>(yt + sj[j] * NORM_H));
      p[j] = __ldcg(reinterpret_cast<const float4*>(pt + sj[j] * NPART_SL));
    }
    float sc[NPART_NC];
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) sc[j] = scale(p[j], sj[j]);
#pragma unroll
    for (int j = 0; j < NPART_NC; ++j) sum(r[j], j < nl ? sc[j] : 0.f);
    for (; m; m &= m - 1) {
      const int s = __ffs(m) - 1;
      const YV rs = __ldcg(reinterpret_cast<const YV*>(yt + s * NORM_H));
      sum(rs, scale(__ldcg(reinterpret_cast<const float4*>(pt + s * NPART_SL)), s));
    }
  }
  uint32_t o[NV];
#pragma unroll
  for (int i = 0; i < NV; ++i) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    o[i] = *reinterpret_cast<const uint32_t*>(&b);
  }
  if constexpr (CT == 8)
    *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
  else
    *reinterpret_cast<uint2*>(dst) = make_uint2(o[0], o[1]);
  if (t == 0)
    for (int b = blockIdx.x * T + tid; b < nzero; b += gridDim.x * T) cnt[b * G2F_STRIDE] = 0;
}
template <bool HOT>
__device__ __forceinline__ void align_body(const int* __restrict__ ids, int P, int local_start, int LC, int BT, int maxb,
                                           int* __restrict__ sorted, int* __restrict__ bexp, int lpt, int hot_t) {
  __shared__ int cnt[64], nblk[64], boff[64], fill[64], order[64];
  const int tid = threadIdx.x;
  constexpr int ALIGN_PPT = 4;
  int ev[ALIGN_PPT];
#pragma unroll
  for (int i = 0; i < ALIGN_PPT; ++i) {
    const int p = tid + i * blockDim.x;
    const int e = p < P ? __ldcg(ids + p) - local_start : -1;
    ev[i] = e >= 0 && e < LC ? e : -1;
  }
  if (tid < 64) { cnt[tid] = 0; fill[tid] = 0; }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ALIGN_PPT; ++i)
    if (ev[i] >= 0) atomicAdd(&cnt[ev[i]], 1);
  for (int p = tid + ALIGN_PPT * blockDim.x; p < P; p += blockDim.x) {
    const int e = __ldcg(ids + p) - local_start;
    if (e >= 0 && e < LC) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid < 64) {
    int r = tid;
    if (lpt && tid < LC) {
      r = 0;
      for (int e = 0; e < LC; ++e) r += cnt[e] > cnt[tid] || (cnt[e] == cnt[tid] && e < tid);
    }
    order[r] = tid;
  }
  __syncthreads();
  if (tid < 32) {
    const int e0 = order[tid], e1 = order[tid + 32];
    int nb0 = e0 < LC ? (cnt[e0] + BT - 1) / BT : 0;
    int nb1 = e1 < LC ? (cnt[e1] + BT - 1) / BT : 0;
    int s0 = nb0, s1 = nb1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, s0, d), b = __shfl_up_sync(0xffffffffu, s1, d);
      if (tid >= d) { s0 += a; s1 += b; }
    }
    const int tot0 = __shfl_sync(0xffffffffu, s0, 31), tot1 = __shfl_sync(0xffffffffu, s1, 31);
    nblk[e0] = nb0; boff[e0] = s0 - nb0;
    nblk[e1] = nb1; boff[e1] = tot0 + s1 - nb1;
    if (tid == 0) bexp[maxb] = tot0 + tot1;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < ALIGN_PPT; ++i)
    if (ev[i] >= 0) sorted[boff[ev[i]] * BT + atomicAdd(&fill[ev[i]], 1)] = tid + i * blockDim.x;
  for (int p = tid + ALIGN_PPT * blockDim.x; p < P; p += blockDim.x) {
    const int e = __ldcg(ids + p) - local_start;
    if (e >= 0 && e < LC) sorted[boff[e] * BT + atomicAdd(&fill[e], 1)] = p;
  }
  if (tid < LC) {
    const int b0 = boff[tid], nb = nblk[tid];
    const bool hot = HOT && cnt[tid] > (hot_t & 0xffff) && cnt[tid] <= HOT_MAXT &&
                     ((hot_t >> 16) <= 0 || boff[order[LC - 1]] + nblk[order[LC - 1]] <= (hot_t >> 16));
    for (int b = b0; b < b0 + nb; ++b) bexp[b] = hot ? HOTF | cnt[tid] << 16 | (b - b0) << 6 | tid : tid;
    for (int s = b0 * BT + cnt[tid]; s < (b0 + nb) * BT; ++s) sorted[s] = -1;
  }
  const int used = boff[order[LC - 1]] + nblk[order[LC - 1]];
  for (int b = used + tid; b < maxb; b += blockDim.x) bexp[b] = -1;
}
template <bool HOT>
__global__ void align_kernel(const int* __restrict__ ids, int P, int local_start, int LC, int BT, int maxb,
                             int* __restrict__ sorted, int* __restrict__ bexp, int lpt, int hot_t) {
  pdl_wait();
  pdl_trigger();
  align_body<HOT>(ids, P, local_start, LC, BT, maxb, sorted, bexp, lpt, hot_t);
}
template <int P, bool GATED, bool FAST, int BT, int NTILE, int KSPLIT, int KU, int STAGES>
void launch_sel(const torch::Tensor& act, const torch::Tensor& W, const torch::Tensor& S, const torch::Tensor& gscale,
                torch::Tensor& out, const torch::Tensor& sorted, const torch::Tensor& bexp, int local_start, int LC,
                int N, int K, int part, int nparts, const NormArgs& na) {
  launch<GATED, FAST, BT, NTILE, KSPLIT, KU, STAGES, P>(act, W, S, gscale, out, sorted, bexp, local_start, LC, N, K,
                                                        part, nparts, na);
}
}
void moe_norm_sum(torch::Tensor y, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor out,
                  int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt, int64_t nnt,
                  int64_t nzero, bool early_trigger) {
  using namespace moe_ns;
  int* const rr = ((nzero >> 30) & 1) && cnt.numel() > RR_OFF ? cnt.data_ptr<int>() + RR_OFF : nullptr;
  nzero &= (1 << 30) - 1;
  TORCH_CHECK(y.size(1) == NORM_H && ids.size(1) == 8, "norm_sum expects H = 4096, top_k = 8");
  TORCH_CHECK(!(nnt > 0 && nzero > 0) && nzero * G2F_STRIDE <= cnt.numel(), "norm_sum: bad counter arguments");
  const auto kern = out.size(0) > NORM_LEAN_MIN ? norm_lean_kernel : norm_sum_kernel;
  launch_pdl(kern, dim3(out.size(0)), dim3(NORM_THREADS), 0,
             (const __nv_bfloat16*)y.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), NwP{nw.data_ptr()},
             (__nv_bfloat16*)out.data_ptr(), (int)local_start, (int)local_count, (float)eps,
             nnt > 0 || nzero > 0 ? cnt.data_ptr<int>() : nullptr, (int)nnt, (int)nzero, early_trigger ? 1 : 0, rr);
}
void moe_norm_part(torch::Tensor y, torch::Tensor part, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw,
                   torch::Tensor out, int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt,
                   int64_t nzero, int64_t ct, int64_t threads, bool early_trigger) {
  using namespace moe_ns;
  int* const rr = ((nzero >> 30) & 1) && cnt.numel() > RR_OFF ? cnt.data_ptr<int>() + RR_OFF : nullptr;
  nzero &= (1 << 30) - 1;
  TORCH_CHECK(y.size(1) == NORM_H && ids.size(1) == 8 && part.numel() >= y.size(0) * NPART_SL,
              "norm_part expects H = 4096, top_k = 8 and [pairs, H / 32] partials");
  TORCH_CHECK(nzero * G2F_STRIDE <= cnt.numel(), "norm_part: bad counter arguments");
  decltype(&norm_part_kernel<8, 64>) kern = nullptr;
#define NPART_CASE(C, TH) \
  if (ct == C && threads == TH) kern = norm_part_kernel<C, TH>;
  NPART_CASE(8, 128) NPART_CASE(8, 64) NPART_CASE(8, 32) NPART_CASE(4, 128) NPART_CASE(4, 64) NPART_CASE(4, 32)
#undef NPART_CASE
  TORCH_CHECK(kern != nullptr, "norm_part: no kernel for ", ct, " channels x ", threads, " threads");
  launch_pdl(kern, dim3(NORM_H / (ct * threads), out.size(0)), dim3(threads), 0, (const __nv_bfloat16*)y.data_ptr(),
             part.data_ptr<float>(), ids.data_ptr<int>(), tw.data_ptr<float>(), NwP{nw.data_ptr()},
             (__nv_bfloat16*)out.data_ptr(), (int)local_start, (int)local_count, (float)eps,
             nzero > 0 ? cnt.data_ptr<int>() : nullptr, (int)nzero, early_trigger ? 1 : 0, rr);
}
void moe_align(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, torch::Tensor sorted,
               torch::Tensor bexp, bool lpt) {
  using namespace moe_ns;
  TORCH_CHECK(local_count <= 64, "at most 64 local experts");
  launch_pdl(align_kernel<false>, dim3(1), dim3(1024), 0,
             ids.data_ptr<int>(), (int)ids.numel(), (int)local_start, (int)local_count, (int)bt,
             (int)(bexp.size(0) - 1), sorted.data_ptr<int>(), bexp.data_ptr<int>(), lpt ? 1 : 0, 0);
}
void moe_align_hot(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt,
                   torch::Tensor sorted, torch::Tensor bexp, bool lpt, int64_t hot_t) {
  using namespace moe_ns;
  TORCH_CHECK(local_count <= 64, "at most 64 local experts");
  TORCH_CHECK(hot_t <= 0 || (hot_t >= bt && bexp.size(0) - 1 <= 1024), "dense tiles: threshold >=BT, <=1024 blocks");
  const auto kern=hot_t>0 ? align_kernel<true> : align_kernel<false>;
  launch_pdl(kern, dim3(1), dim3(1024), 0,
             ids.data_ptr<int>(), (int)ids.numel(), (int)local_start, (int)local_count, (int)bt,
             (int)(bexp.size(0) - 1), sorted.data_ptr<int>(), bexp.data_ptr<int>(), lpt ? 1 : 0, (int)hot_t);
}
#define LAUNCH_ARGS act, W, S, gscale, out, sorted, bexp, local_start, local_count, N, K, part, nparts, na
void moe_gemm(torch::Tensor act, torch::Tensor W, torch::Tensor S, torch::Tensor gscale, torch::Tensor out,
              torch::Tensor sorted, torch::Tensor bexp, int64_t local_start, int64_t local_count, int64_t N, int64_t K,
              bool gated, bool fast, int64_t bt, int64_t ntile, int64_t ksplit, int64_t ku, int64_t stages, int64_t pers,
              int64_t part, int64_t nparts, torch::Tensor nids, torch::Tensor ntw, torch::Tensor nnw, torch::Tensor nout,
              torch::Tensor nssp, torch::Tensor ncnt, double eps, int64_t tail, torch::Tensor g2f_cnt) {
  using namespace moe_ns;
  const NormArgs na{nids.numel() ? nids.data_ptr<int>() : nullptr, ntw.numel() ? ntw.data_ptr<float>() : nullptr,
                    nnw.numel() ? reinterpret_cast<const __nv_bfloat16*>(nnw.data_ptr()) : nullptr,
                    nout.numel() ? (__nv_bfloat16*)nout.data_ptr() : nullptr,
                    nssp.numel() ? nssp.data_ptr<float>() : nullptr, ncnt.numel() ? ncnt.data_ptr<int>() : nullptr,
                    (int)nout.size(0), (float)eps, (int)(tail & 0xffff),
                    g2f_cnt.numel() ? g2f_cnt.data_ptr<int>() : nullptr, (int)(tail >> 16)};
  TORCH_CHECK(na.rr == 0 || g2f_cnt.numel() > RR_OFF, "moe_gemm: routing ready needs the counter buffer");
  TORCH_CHECK(!(gated && (pers & 64) && (pers & 8192) && (pers & 1) && (pers & 1024) && !(pers & (2 | 8388608))) ||
                  (K == 4096 && ksplit == 4 && nnw.numel() == K),
              "moe_gemm: PNORM (MOE-54) needs K 4096, four K slices and the norm weights");
#ifdef OKC_ONLY_FAST
#define CASES_G1(BT, NTILE, KSPLIT, KU, STAGES, P)                                                   \
  if (bt == BT && ntile == NTILE && ksplit == KSPLIT && ku == KU && stages == STAGES && pers == P) { \
    TORCH_CHECK(fast, "built without the general scale path");                                       \
    return launch_sel<P, true, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);                    \
  }
#define CASES_G2(BT, NTILE, KSPLIT, KU, STAGES, P)                                                   \
  if (bt == BT && ntile == NTILE && ksplit == KSPLIT && ku == KU && stages == STAGES && pers == P) { \
    TORCH_CHECK(fast, "built without the general scale path");                                       \
    return launch_sel<P, false, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);                   \
  }
#else
#define CASES_G1(BT, NTILE, KSPLIT, KU, STAGES, P)                                                   \
  if (bt == BT && ntile == NTILE && ksplit == KSPLIT && ku == KU && stages == STAGES && pers == P) { \
    if (fast) return launch_sel<P, true, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);          \
    return launch_sel<P, true, false, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);                   \
  }
#define CASES_G2(BT, NTILE, KSPLIT, KU, STAGES, P)                                                   \
  if (bt == BT && ntile == NTILE && ksplit == KSPLIT && ku == KU && stages == STAGES && pers == P) { \
    if (fast) return launch_sel<P, false, true, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);         \
    return launch_sel<P, false, false, BT, NTILE, KSPLIT, KU, STAGES>(LAUNCH_ARGS);                  \
  }
#endif
  if (gated) {
    G1_CONFIGS
  } else {
    G2_CONFIGS
  }
  TORCH_CHECK(false, "no kernel for this tile config");
}
#include <torch/types.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <mutex>
#include <map>
#include <cuda.h>
#include <cudaTypedefs.h>
#ifdef GLUE_PROBE
__device__ unsigned long long g_probe_min[64], g_probe_max[64];
__device__ __forceinline__ void glue_probe(int slot) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  atomicMin(&g_probe_min[slot], t);
  atomicMax(&g_probe_max[slot], t);
}
#else
__device__ __forceinline__ void glue_probe(int) {}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define GV_DEVICE_OK 0
#else
#define GV_DEVICE_OK 1
#endif
#ifndef GV_NA
#define GV_NA 0
#endif
namespace w12_gv_layer {
constexpr int TG = 8;
constexpr int NTHR = 32 * (TG + 2);
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_dep(uint64_t* bar, uint32_t zero_dep) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar) + zero_dep) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
}
__device__ __forceinline__ uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_cluster_v4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint32_t remote_bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote_bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t@!p bra "
      "W_%=;\n\t}" ::"r"(su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2,
                                            uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
          dst),
      "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void lds64(uint32_t (&d)[2], uint32_t a) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ float lds_bf16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return __uint_as_float((uint32_t)v << 16);
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void bar_consumers() { asm volatile("bar.sync 1, %0;" ::"n"(32 * TG) : "memory"); }
__device__ __forceinline__ void decode_w12(uint32_t (&a)[4], uint32_t L0, uint32_t L1, uint32_t C, uint32_t K) {
  const uint32_t h0 = ((C & 0x07070707u) + K) | ((C << 4) & 0x80808080u);
  const uint32_t h1 = (((C >> 4) & 0x07070707u) + K) | (C & 0x80808080u);
  a[0] = __byte_perm(L0, h0, 0x5140);
  a[1] = __byte_perm(L0, h0, 0x7362);
  a[2] = __byte_perm(L1, h1, 0x5140);
  a[3] = __byte_perm(L1, h1, 0x7362);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
template <int BM, int TGT, int MODE>
__global__ void __launch_bounds__(NTHR, 2) gv_kernel(const __grid_constant__ CUtensorMap tmx,
                                                     const unsigned char* __restrict__ W, void* __restrict__ out, int M,
                                                     int N, int K, int stages, int cl,
                                                     const __nv_bfloat16* __restrict__ xg,
                                                     const uint32_t* __restrict__ ktab, const uint2* __restrict__ esc,
                                                     int wpre) {
#if GV_DEVICE_OK
  constexpr int TGK = TG / TGT;
  constexpr int REC = MODE == 2 ? 4096 : MODE == 0 ? 2048 : 1536;
  constexpr bool W12 = MODE == 1 || MODE == 4;
  constexpr int XR = MODE == 4 ? 1 : 0;
  constexpr int NL = TGT + XR;
  static_assert(MODE != 4 || TGT == 1, "MODE 4: one 16-row tile + the pair per group");
  constexpr int W_UNIT = (TG + XR) * REC;
  constexpr int X_UNIT = TGK * BM * 128;
  constexpr int NJ = BM == 1 ? 1 : BM / 8;
  constexpr int GROWS = TGT * 16;
  constexpr int NV = BM * GROWS / 4;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  const uint32_t xs = su32(smem);
  const uint32_t wsm = xs + stages * ((X_UNIT + 1023) & ~1023);
  float* red = reinterpret_cast<float*>(smem);
  float4* slots = reinterpret_cast<float4*>(smem + stages * (((X_UNIT + 1023) & ~1023) + W_UNIT));
  float* corr = reinterpret_cast<float*>(slots + (cl - 1) * NV);
  unsigned char* lst = reinterpret_cast<unsigned char*>(corr + (W12 ? NL * BM * 16 : 0));
  uint32_t* xe = reinterpret_cast<uint32_t*>(lst + (W12 ? NL * 512 : 0));
  uint32_t* einfo = xe + (W12 ? 64 * BM : 0);
  float* ed = reinterpret_cast<float*>(einfo + (W12 ? 64 : 0));
  uint64_t* full = reinterpret_cast<uint64_t*>(ed + (W12 ? 64 : 0));
  uint64_t* empty = full + stages;
  uint64_t* lbar = empty + stages;
  uint64_t* cbar = lbar + 1;
  const uint32_t xstride = (X_UNIT + 1023) & ~1023;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kcb_n = K / (64 * TGK);
  const int gi = blockIdx.x / cl, rank = blockIdx.x % cl;
  const int u0 = gi * kcb_n + rank * (kcb_n / cl), u1 = u0 + kcb_n / cl;
  if (tid == 0) {
    for (int s = 0; s < stages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], TG);
    }
    mbar_init(lbar, 1);
    mbar_init(cbar, cl > 1 ? (cl - 1) * 32 * TG : 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (cl > 1) cluster_arrive();
  if (warp == TG) {
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      const int npre = (wpre & 1) ? ((u1 - u0) < stages ? (u1 - u0) : stages) : 0;
      for (int i = 0; i < npre; ++i) {
        mbar_expect_tx(&full[i], W_UNIT + X_UNIT);
        bulk_load(wsm + i * W_UNIT, W + (size_t)(u0 + i) * W_UNIT, W_UNIT, &full[i]);
      }
      {
        const int pfu = wpre >> 1;
        const int pe = (npre + pfu) < (u1 - u0) ? (npre + pfu) : (u1 - u0);
        for (int i = npre; i < pe; ++i)
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(W + (size_t)(u0 + i) * W_UNIT), "r"((unsigned)W_UNIT)
                       : "memory");
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      glue_probe(10);
      if constexpr (W12) {
        if (rank == 0) {
          mbar_expect_tx(lbar, NL * 512);
          bulk_load(su32(lst), esc + (size_t)gi * NL * 64, NL * 512, lbar);
        }
      }
      int s = 0, kc0 = (u0 - gi * kcb_n) * TGK;
      uint32_t ph = 0;
      for (int i = 0; i < npre; ++i) {
        tma_load_3d(xs + i * xstride, &tmx, 0, 0, kc0, &full[i]);
        kc0 += TGK;
        if (++s == stages) {
          s = 0;
          ph ^= 1;
        }
      }
      for (int u = u0 + npre; u < u1; ++u, kc0 += TGK) {
        mbar_wait(&empty[s], ph ^ 1);
#ifdef GV_NO_X
        mbar_expect_tx(&full[s], W_UNIT);
        bulk_load(wsm + s * W_UNIT, W + (size_t)u * W_UNIT, W_UNIT, &full[s]);
#else
        mbar_expect_tx(&full[s], W_UNIT + X_UNIT);
        bulk_load(wsm + s * W_UNIT, W + (size_t)u * W_UNIT, W_UNIT, &full[s]);
        tma_load_3d(xs + s * xstride, &tmx, 0, 0, kc0, &full[s]);
#endif
        if (++s == stages) {
          s = 0;
          ph ^= 1;
        }
      }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (cl > 1) cluster_wait();
    return;
  }
  if (warp == TG + 1) {
    if constexpr (W12) {
      if (rank == 0) {
        for (int i = lane; i < NL * BM * 16; i += 32) corr[i] = 0.f;
        __syncwarp();
        asm volatile("griddepcontrol.wait;" ::: "memory");
        mbar_wait(lbar, 0);
        const uint2* lst_s = reinterpret_cast<const uint2*>(lst);
        int cum[NL + 1];
        cum[0] = 0;
#pragma unroll
        for (int tt = 0; tt < NL; ++tt) cum[tt + 1] = cum[tt] + (int)lst_s[tt * 64].x;
        const uint32_t xe0 = su32(xe);
#ifdef GV_NO_ESC
        cum[NL] = 0;
#endif
#pragma unroll 1
        for (int p0 = 0; p0 < cum[NL]; p0 += 64) {
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int idx = p0 + h * 32 + lane;
            if (idx < cum[NL]) {
              int tt = 0;
#pragma unroll
              for (int q = 1; q < NL; ++q) tt += idx >= cum[q];
              const uint2 e = lst_s[tt * 64 + 1 + idx - cum[tt]];
              const int k = e.x & 0xFFFF;
              einfo[h * 32 + lane] = (uint32_t)(tt * 16 + (e.x >> 16)) | (uint32_t)(k & 1) << 16;
              ed[h * 32 + lane] =
                  __uint_as_float(e.y << 16) - __uint_as_float((__ldg(ktab + gi * NL + tt) & 0xFFu) << 24);
              for (int tk = 0; tk < M; ++tk)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(xe0 + ((h * 32 + lane) * BM + tk) * 4),
                             "l"(xg + (size_t)tk * K + (k & ~1))
                             : "memory");
            }
          }
          asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
          __syncwarp();
          const int ne = min(64, cum[NL] - p0);
          if (lane < M) {
#pragma unroll 4
            for (int i = 0; i < ne; ++i) {
              const uint32_t inf = einfo[i];
              const uint32_t xw = xe[i * BM + lane];
              const float xv = __uint_as_float((inf >> 16) ? (xw & 0xFFFF0000u) : (xw << 16));
              const int tr = inf & 0xFFFF, tt = tr >> 4, row = tr & 15;
              corr[(tt * BM + lane) * 16 + row] += xv * ed[i];
            }
          }
          __syncwarp();
        }
        __syncwarp();
        asm volatile("bar.arrive 2, %0;" ::"n"(32 * TG + 32) : "memory");
      }
    }
    if (cl > 1) cluster_wait();
    return;
  }
  const int g = lane >> 2, t = lane & 3;
  const int kk = warp % TGK;
  constexpr int NA = GV_NA > 0 ? GV_NA : (NJ >= 4 ? 1 : NJ == 2 ? 2 : 4);
  float acc[NA][NJ][4];
  constexpr int NP = XR ? (NJ + 1) / 2 : 0;
  float acc2[NA][NP > 0 ? NP : 1][4];
  uint32_t xo0[NJ], xo1[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int r = BM == 1 ? 0 : j * 8 + g;
    const int L = kk * BM + r;
    xo0[j] = L * 128 + (((2 * t) ^ (L & 7)) << 4);
    xo1[j] = L * 128 + (((2 * t + 1) ^ (L & 7)) << 4);
  }
  const uint32_t wo = warp * REC + lane * 16;
  const uint32_t wpo = TG * REC + kk * 192 + (lane & 7) * 16, wpc = TG * REC + kk * 192 + 128 + (lane & 7) * 8;
  const uint32_t zmask = (uint32_t)M >> 31;
  uint32_t kw = 0, kx = 0;
  int s = 0;
  uint32_t ph = 0;
  if constexpr (W12) kw = __ldg(ktab + gi * NL + warp / TGK);
  if constexpr (XR) kx = __ldg(ktab + gi * NL + TGT);
#pragma unroll
  for (int i = 0; i < NA * NJ; ++i) acc[i / NJ][i % NJ][0] = acc[i / NJ][i % NJ][1] = acc[i / NJ][i % NJ][2] =
      acc[i / NJ][i % NJ][3] = 0.f;
#pragma unroll
  for (int i = 0; i < NA * NP; ++i) acc2[i / NP][i % NP][0] = acc2[i / NP][i % NP][1] = acc2[i / NP][i % NP][2] =
      acc2[i / NP][i % NP][3] = 0.f;
#pragma unroll 1
  for (int u = u0; u < u1; ++u) {
    mbar_wait(&full[s], ph);
#ifdef GV_NO_MMA
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
    if (++s == stages) {
      s = 0;
      ph ^= 1;
    }
    continue;
#endif
    const uint32_t xb = xs + s * xstride, wb = wsm + s * W_UNIT + wo;
    uint32_t b[NJ][8];
    uint32_t dep = 0;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#ifdef GV_NO_XLDS
#pragma unroll
      for (int i = 0; i < 8; ++i) b[j][i] = (uint32_t)(lane + u) * 0x00010001u + i;
#else
      lds128(*reinterpret_cast<uint32_t(*)[4]>(&b[j][0]), xb + xo0[j]);
      lds128(*reinterpret_cast<uint32_t(*)[4]>(&b[j][4]), xb + xo1[j]);
      dep ^= b[j][0] ^ b[j][4];
#endif
    }
    if constexpr (W12) {
      uint32_t l01[4], l23[4], cw[4];
      lds128(l01, wb);
      lds128(l23, wb + 512);
      lds128(cw, wb + 1024);
      dep ^= l01[0] ^ l23[0] ^ cw[0];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t a[4];
#ifdef GV_NO_DECODE
        a[0] = l01[kt]; a[1] = l23[kt]; a[2] = cw[kt]; a[3] = kw;
#else
        decode_w12(a, kt < 2 ? l01[2 * kt] : l23[2 * kt - 4], kt < 2 ? l01[2 * kt + 1] : l23[2 * kt - 3], cw[kt], kw);
#endif
#pragma unroll
        for (int j = 0; j < NJ; ++j) mma16816(acc[kt % NA][j], a, b[j][2 * kt], b[j][2 * kt + 1]);
      }
    }
    if constexpr (XR) {
      const uint32_t pw = wsm + s * W_UNIT;
      uint32_t pl[4], pc[2], pb[8];
      lds128(pl, pw + wpo);
      lds64(pc, pw + wpc);
      dep ^= pl[0] ^ pc[0];
      decode_w12(*reinterpret_cast<uint32_t(*)[4]>(&pb[0]), pl[0], pl[1], pc[0], kx);
      decode_w12(*reinterpret_cast<uint32_t(*)[4]>(&pb[4]), pl[2], pl[3], pc[1], kx);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt)
#pragma unroll
        for (int jp = 0; jp < NP; ++jp) {
          const int j0 = NJ == 1 ? 0 : 2 * jp, j1 = NJ == 1 ? 0 : 2 * jp + 1;
          const uint32_t xa[4] = {b[j0][2 * kt], b[j1][2 * kt], b[j0][2 * kt + 1], b[j1][2 * kt + 1]};
          mma16816(acc2[kt % NA][jp], xa, pb[2 * kt], pb[2 * kt + 1]);
        }
    }
#pragma unroll
    for (int kt = 0; kt < (W12 ? 0 : 4); ++kt) {
      uint32_t a[4];
      lds128(a, wb + kt * 512);
      dep ^= a[0];
#pragma unroll
      for (int j = 0; j < NJ; ++j) mma16816(acc[kt % NA][j], a, b[j][2 * kt], b[j][2 * kt + 1]);
      if constexpr (MODE == 2) {
        uint32_t al[4];
        lds128(al, wb + 2048 + kt * 512);
        dep ^= al[0];
#pragma unroll
        for (int j = 0; j < NJ; ++j) mma16816(acc[(kt + NA / 2) % NA][j], al, b[j][2 * kt], b[j][2 * kt + 1]);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive_dep(&empty[s], dep & zmask);
    if (++s == stages) {
      s = 0;
      ph ^= 1;
    }
  }
#ifdef GV_NO_FLUSH
  if (acc[0][0][0] == 12345.f) static_cast<float*>(out)[tid] = acc[0][0][1];
  return;
#endif
#pragma unroll
  for (int i = 1; i < NA; ++i)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[0][j][c] += acc[i][j][c];
#pragma unroll
  for (int i = 1; i < NA; ++i)
#pragma unroll
    for (int j = 0; j < NP; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc2[0][j][c] += acc2[i][j][c];
  bar_consumers();
  float* rw = red + warp * BM * 16;
  if constexpr (BM == 1) {
    if (t == 0) {
      rw[g] = acc[0][0][0];
      rw[g + 8] = acc[0][0][2];
    }
  } else {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int tk = j * 8 + 2 * t;
      rw[tk * 16 + g] = acc[0][j][0];
      rw[(tk + 1) * 16 + g] = acc[0][j][1];
      rw[tk * 16 + g + 8] = acc[0][j][2];
      rw[(tk + 1) * 16 + g + 8] = acc[0][j][3];
    }
  }
  if constexpr (XR) {
    float* rp = red + TG * BM * 16 + warp * BM * 2;
    if (t == 0 && (BM > 1 || g == 0)) {
#pragma unroll
      for (int jp = 0; jp < NP; ++jp) {
        const int tk = BM == 1 ? 0 : jp * 16 + g;
        rp[tk * 2] = acc2[0][jp][0];
        rp[tk * 2 + 1] = acc2[0][jp][1];
        if constexpr (BM >= 16) {
          rp[(tk + 8) * 2] = acc2[0][jp][2];
          rp[(tk + 8) * 2 + 1] = acc2[0][jp][3];
        }
      }
    }
  }
  bar_consumers();
  if (cl > 1) cluster_wait();
  if (rank != 0) {
    const uint32_t dst = mapa(su32(slots + (rank - 1) * NV), 0);
    for (int v = tid; v < NV; v += 32 * TG) {
      const int tk = v / (GROWS / 4), q = v % (GROWS / 4), tt = q >> 2, r4 = (q & 3) * 4;
      if (tk >= M) continue;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k2 = 0; k2 < TGK; ++k2) {
        const float4 p = *reinterpret_cast<const float4*>(red + ((tt * TGK + k2) * BM + tk) * 16 + r4);
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
      }
      st_cluster_v4(dst + v * 16, sum);
    }
    mbar_arrive_cluster(mapa(su32(cbar), 0));
    return;
  }
  if constexpr (W12) asm volatile("bar.sync 2, %0;" ::"n"(32 * TG + 32) : "memory");
  if (cl > 1) mbar_wait_cluster(cbar, 0);
  const int f_base = gi * GROWS;
  for (int v = tid; v < NV + XR * BM; v += 32 * TG) {
    if (XR && v >= NV) {
      const int tk = v - NV;
      if (tk >= M) continue;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int w = 0; w < TG; ++w) {
        const float2 p = *reinterpret_cast<const float2*>(red + TG * BM * 16 + (w * BM + tk) * 2);
        s0 += p.x;
        s1 += p.y;
      }
      s0 += corr[(TGT * BM + tk) * 16];
      s1 += corr[(TGT * BM + tk) * 16 + 1];
      *reinterpret_cast<uint32_t*>(static_cast<__nv_bfloat16*>(out) + (size_t)tk * N + gridDim.x * GROWS + 2 * gi) =
          pack_bf16x2(s0, s1);
      continue;
    }
    const int tk = v / (GROWS / 4), q = v % (GROWS / 4), tt = q >> 2, r4 = (q & 3) * 4;
    if (tk >= M) continue;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k2 = 0; k2 < TGK; ++k2) {
      const float4 p = *reinterpret_cast<const float4*>(red + ((tt * TGK + k2) * BM + tk) * 16 + r4);
      sum.x += p.x;
      sum.y += p.y;
      sum.z += p.z;
      sum.w += p.w;
    }
    for (int r = 1; r < cl; ++r) {
      const float4 p = slots[(r - 1) * NV + v];
      sum.x += p.x;
      sum.y += p.y;
      sum.z += p.z;
      sum.w += p.w;
    }
    if constexpr (W12) {
      const float4 c4 = *reinterpret_cast<const float4*>(corr + (tt * BM + tk) * 16 + r4);
      sum.x += c4.x;
      sum.y += c4.y;
      sum.z += c4.z;
      sum.w += c4.w;
    }
    const size_t o = (size_t)tk * N + f_base + tt * 16 + r4;
    if constexpr (MODE == 2) {
      *reinterpret_cast<float4*>(static_cast<float*>(out) + o) = sum;
    } else {
      *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + o) =
          make_uint2(pack_bf16x2(sum.x, sum.y), pack_bf16x2(sum.z, sum.w));
    }
  }
#else
  __trap();
#endif
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int bm, int tgk) {
  CUtensorMap m;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)bm, (cuuint32_t)tgk};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
struct Prepared {
  CUtensorMap tmx;
  uintptr_t xptr;
  int M,N,K,bm,tgt,st,cl;
  size_t smem;
};
template<int BM,int TGT,int MODE=1>
Prepared prepare_cached(torch::Tensor x,int N,int stages,int cl) {
  constexpr int TGK=TG/TGT,REC=1536,X_UNIT=TGK*BM*128,NV=BM*TGT*16/4,XR=MODE==4?1:0,NL=TGT+XR;
  static_assert(MODE==1||MODE==4,"W12 cached modes");
  static_assert(TG*BM*(16+2*XR)*4<=((X_UNIT+1023)&~1023)+TG*REC,"partials alias stage 0");
  const int M=x.size(0),K=x.size(1),st=stages;
  TORCH_CHECK(cl==1 && st>=1 && st<=12, "W12 cached production config");
  TORCH_CHECK(M<=BM && N%(16*TGT+2*XR)==0 && K%(64*TGK)==0,"W12 cached shape");
  const size_t smem=(size_t)st*(((X_UNIT+1023)&~1023)+(TG+XR)*REC)+(size_t)(cl-1)*NV*16+
    NL*BM*16*4+NL*512+64*BM*4+512+2*st*8+16+1024;
  auto kern=gv_kernel<BM,TGT,MODE>;
  static std::mutex mu;
  static std::map<int,size_t> configured;
  {
    std::lock_guard<std::mutex> lock(mu);
    const int dev=c10::cuda::current_device();
    if(smem>configured[dev]){
      C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem));
#ifdef GVX_CARVEOUT
      if constexpr(MODE==4)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern,cudaFuncAttributePreferredSharedMemoryCarveout,cudaSharedmemCarveoutMaxShared));
#endif
      configured[dev]=smem;
    }
  }
  Prepared p{};p.tmx=make_xmap(x.data_ptr(),M,K,BM,TGK);p.xptr=(uintptr_t)x.data_ptr();
  p.M=M;p.N=N;p.K=K;p.bm=BM;p.tgt=TGT;p.st=st;p.cl=cl;p.smem=smem;
  return p;
}
template<int BM,int TGT,int MODE=1>
void launch_cached(const Prepared&p,torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor kt,torch::Tensor esc,int wpre) {
  cudaLaunchConfig_t cfg={};cfg.blockDim=dim3(NTHR);
  cfg.gridDim=dim3(MODE==4?p.N/(16*TGT+2):p.N/(16*TGT)*p.cl);
  cfg.dynamicSmemBytes=p.smem;cfg.stream=at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=attr;cfg.numAttrs=1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,gv_kernel<BM,TGT,MODE>,p.tmx,
    reinterpret_cast<const unsigned char*>(W.data_ptr()),out.data_ptr(),p.M,p.N,p.K,p.st,p.cl,
    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),reinterpret_cast<const uint32_t*>(kt.data_ptr<int>()),
    reinterpret_cast<const uint2*>(esc.data_ptr<int>()),wpre));
}
}
torch::Tensor w12_gv_prepare(torch::Tensor x,int64_t N,int64_t tgt,int64_t stages,int64_t cl) {
  TORCH_CHECK(x.is_cuda()&&x.scalar_type()==torch::kBFloat16&&x.dim()==2&&x.is_contiguous(),"W12 prepare BF16 input");
  const int M=x.size(0),bm=M==1?1:M<=8?8:M<=16?16:32;
  TORCH_CHECK(M>=1&&M<=32,"W12 cached M1..32");
  w12_gv_layer::Prepared p;
#define PREP(B,T) if(bm==B&&tgt==T)p=w12_gv_layer::prepare_cached<B,T>(x,N,stages,cl);else
  PREP(1,1) PREP(8,1) PREP(16,1) PREP(16,2) PREP(16,4) PREP(32,1) PREP(32,2) PREP(32,4)
  {TORCH_CHECK(false,"W12 uncompiled prepared config");}
#undef PREP
  auto result=torch::empty({(int64_t)sizeof(w12_gv_layer::Prepared)},torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  std::memcpy(result.data_ptr(),&p,sizeof(p));return result;
}
void w12_gv_run_x(torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor kt,torch::Tensor esc,int64_t bm,int64_t tgt,int64_t stages,int64_t wpre) {
  TORCH_CHECK(x.is_cuda()&&x.scalar_type()==torch::kBFloat16&&x.dim()==2&&x.is_contiguous(),"W12 run_x BF16 input");
  TORCH_CHECK(out.scalar_type()==torch::kBFloat16&&out.is_contiguous()&&out.size(0)==x.size(0),"W12 run_x BF16 output");
  const int64_t N=out.size(1);
  w12_gv_layer::Prepared p;
#define PREPX(B,T) if(bm==B&&tgt==T)p=w12_gv_layer::prepare_cached<B,T>(x,N,stages,1);else
  PREPX(1,1) PREPX(8,1) PREPX(8,2) PREPX(16,2) PREPX(32,1) PREPX(32,2) PREPX(32,4)
  {TORCH_CHECK(false,"W12 run_x uncompiled config");}
#undef PREPX
#define RUNX(B,T) if(p.bm==B&&p.tgt==T){w12_gv_layer::launch_cached<B,T>(p,x,W,out,kt,esc,(int)wpre);return;}
  RUNX(1,1) RUNX(8,1) RUNX(8,2) RUNX(16,2) RUNX(32,1) RUNX(32,2) RUNX(32,4)
#undef RUNX
  TORCH_CHECK(false,"W12 run_x uncompiled launch");
}
void w12_gv_run(torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor plan,torch::Tensor kt,torch::Tensor esc,int64_t wpre) {
  TORCH_CHECK(plan.device().is_cpu()&&plan.scalar_type()==torch::kUInt8&&plan.is_contiguous()&&plan.numel()==sizeof(w12_gv_layer::Prepared),"W12 prepared descriptor");
  w12_gv_layer::Prepared p;std::memcpy(&p,plan.data_ptr(),sizeof(p));
  TORCH_CHECK((uintptr_t)x.data_ptr()==p.xptr&&x.size(0)==p.M&&x.size(1)==p.K&&out.size(0)==p.M&&out.size(1)==p.N,"W12 fixed input storage/shape");
  TORCH_CHECK(x.scalar_type()==torch::kBFloat16&&out.scalar_type()==torch::kBFloat16&&x.is_contiguous()&&out.is_contiguous(),"W12 BF16/contiguous");
#define RUN(B,T) if(p.bm==B&&p.tgt==T){w12_gv_layer::launch_cached<B,T>(p,x,W,out,kt,esc,(int)wpre);return;}
  RUN(1,1) RUN(8,1) RUN(16,1) RUN(16,2) RUN(16,4) RUN(32,1) RUN(32,2) RUN(32,4)
#undef RUN
  TORCH_CHECK(false,"W12 uncompiled cached launch");
}
void w12_gvx_run_x(torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor kt,torch::Tensor esc,int64_t bm,int64_t stages,int64_t wpre) {
  TORCH_CHECK(x.is_cuda()&&x.scalar_type()==torch::kBFloat16&&x.dim()==2&&x.is_contiguous(),"W12 gvx BF16 input");
  TORCH_CHECK(out.scalar_type()==torch::kBFloat16&&out.is_contiguous()&&out.size(0)==x.size(0),"W12 gvx BF16 output");
  const int64_t N=out.size(1),K=x.size(1);
  TORCH_CHECK(x.size(0)<=16&&N%18==0&&K%512==0&&kt.numel()==N/18*2&&esc.numel()==N/18*256&&
              W.numel()*W.element_size()==K/512*(N/18)*9*1536,"W12 gvx shapes");
  w12_gv_layer::Prepared p;
#define RUNXX(B) if(bm==B){p=w12_gv_layer::prepare_cached<B,1,4>(x,N,stages,1);w12_gv_layer::launch_cached<B,1,4>(p,x,W,out,kt,esc,(int)wpre);return;}
  RUNXX(1) RUNXX(8) RUNXX(16)
#undef RUNXX
  TORCH_CHECK(false,"W12 gvx uncompiled config");
}
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cublasLt.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define GW_DEVICE_OK 0
#else
#define GW_DEVICE_OK 1
#endif
#ifndef OKC_GWR3_W34
#define OKC_GWR3_W34 0
#endif
#ifndef OPTB_NW_HELPERS
#define OPTB_NW_HELPERS
__device__ __forceinline__ float nw1(unsigned u) { return 1.f + __uint_as_float(u); }
__device__ __forceinline__ float4 nw4(const void* p) {
  const uint2 r = __ldg(reinterpret_cast<const uint2*>(p));
  return make_float4(nw1(r.x << 16), nw1(r.x & 0xFFFF0000u), nw1(r.y << 16), nw1(r.y & 0xFFFF0000u));
}
__device__ __forceinline__ float2 nw2(const void* p) {
  const unsigned r = __ldg(reinterpret_cast<const unsigned*>(p));
  return make_float2(nw1(r << 16), nw1(r & 0xFFFF0000u));
}
__device__ __forceinline__ float nw1l(const __nv_bfloat16* p) {
  return 1.f + __bfloat162float(__ldg(p));
}
struct NwP {
  void* p;
  operator const __nv_bfloat16*() const { return reinterpret_cast<const __nv_bfloat16*>(p); }
  operator const float*() const { return reinterpret_cast<const float*>(p); }
};
#endif
namespace gw_layer {
constexpr int BK = 64;
constexpr int WT = 64 * 128;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#if GW_DEVICE_OK
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          su32(bar)),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                   su32(dst)),
               "l"(src), "r"(bytes), "r"(su32(bar))
               : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          su32(dst)),
      "l"(map), "r"(c0), "r"(c1), "r"(su32(bar))
      : "memory");
}
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void wgmma_n8(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n16(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n128(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(da), "l"(db), "r"(1));
}
template <int BM>
__device__ __forceinline__ void wgmma_bm(float* d, uint64_t da, uint64_t db) {
  if constexpr (BM == 8) wgmma_n8(d, da, db);
  else if constexpr (BM == 16) wgmma_n16(d, da, db);
  else if constexpr (BM == 32) wgmma_n32(d, da, db);
  else if constexpr (BM == 64) wgmma_n64(d, da, db);
  else wgmma_n128(d, da, db);
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void lds128(uint32_t (&v)[4], uint32_t addr) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}
#endif
template <int BM>
__device__ __forceinline__ void store_out(const float (&acc)[BM / 2], __nv_bfloat16* __restrict__ out, int rb, int t,
                                          int M, int N, int sh) {
#if GW_DEVICE_OK
  const int w = t >> 5, l = t & 31, g = l >> 2, odd = g & 1;
  const int r0 = rb * 64 + w * 16 + (g & ~1);
#pragma unroll
  for (int j = 0; j < BM / 8; ++j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = acc[4 * j + 2 * h], v1 = acc[4 * j + 2 * h + 1];
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const int c = 8 * j + 2 * (l & 3) + odd;
      const int tok = 8 * j >= BM / 2 ? c - sh : c;
      const uint32_t pr = odd ? pack_bf16x2(o, v1) : pack_bf16x2(v0, o);
      if (tok < M && (8 * j < BM / 2 || tok >= BM / 2))
        *reinterpret_cast<uint32_t*>(out + (size_t)tok * N + r0 + 8 * h) = pr;
    }
  }
#endif
}
struct FbArgs {
  const float* s_in;
  const __nv_bfloat16* pw;
  const float* a2;
  const float* b2;
  const __nv_bfloat16* nw;
  float* s_out;
  float* part;
  unsigned* bar;
};
template <int BM, int KS, int SW, int SPLIT, int FB = 0>
__global__ void __launch_bounds__(256, 1) gw_kernel(const __grid_constant__ CUtensorMap tmx,
                                                     const unsigned char* __restrict__ wp,
                                                     __nv_bfloat16* __restrict__ out, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, int M, int N, int K, int skew,
                                                     int pollb, int wpre, const FbArgs fb) {
#if GW_DEVICE_OK
  constexpr int XB = BM * 128;
  constexpr int ST = KS * (WT + XB);
  constexpr bool HALVES = BM >= 64;
  const int sh = HALVES ? BM - M : 0;
  constexpr int NA = BM / 2;
  constexpr int NQ = BM / 8;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * KS * WT;
  uint64_t* full = reinterpret_cast<uint64_t*>(xbuf + SW * KS * XB);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x;
  const int rb = blockIdx.x / SPLIT, sp = blockIdx.x % SPLIT;
  const int KB = K / BK, NU = KB / KS, base = (NU - skew) / SPLIT;
  const int kb0 = sp * base * KS, nst = sp == SPLIT - 1 ? NU - sp * base : base;
  if (tid == 0) {
    CTA_REC(N < 4096 ? 2 : 3, 0);
    CTA_REC(N < 4096 ? 2 : 3, 1);
  }
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < 128) {
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      const unsigned char* src = wp + ((size_t)rb * KB + kb0) * WT;
      const int npre = wpre ? min(nst, SW) : 0;
      for (int i = 0; i < npre; ++i) {
        mbar_expect_tx(&full[i], (uint32_t)ST);
        bulk_load(wbuf + i * KS * WT, src + (size_t)i * KS * WT, (uint32_t)(KS * WT), &full[i]);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      CTA_REC(N < 4096 ? 2 : 3, 2);
      for (int i = 0; i < nst; ++i) {
        const int s = i % SW;
        if (i >= npre) {
          if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
          mbar_expect_tx(&full[s], (uint32_t)ST);
          bulk_load(wbuf + s * KS * WT, src + (size_t)i * KS * WT, (uint32_t)(KS * WT), &full[s]);
        }
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[s]);
          if constexpr (HALVES)
            tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[s]);
        }
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  const int t = tid - 128;
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
  constexpr int NP = SPLIT > 1 ? SPLIT - 1 : 1;
  constexpr bool PREF = NP * NQ <= 16;
  float4 part[PREF ? NP : 1][PREF ? NQ : 1];
  float4* slots = ws + (size_t)rb * NP * NQ * 128 + t;
  const int ipoll = SPLIT > 1 && sp == SPLIT - 1 ? max(0, nst - 1 - pollb) : -1;
  int ps = 0;
  for (int i = 0; i < nst; ++i) {
    const int s = i % SW;
    mbar_wait(&full[s], (uint32_t)((i / SW) & 1));
    const uint32_t a0 = su32(wbuf + s * KS * WT), b0 = su32(xbuf + s * KS * XB);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
        wgmma_bm<BM>(acc, make_desc(a0 + kb * WT + k16 * 32), make_desc(b0 + kb * XB + k16 * 32));
    wg_commit();
    if (SPLIT > 1 && i == ipoll) {
      if (t == 0) {
        unsigned v;
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + rb) : "memory");
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          if (t1 - t0 > 1000000000ull) __trap();
        } while ((int)v < SPLIT - 1);
      }
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if constexpr (PREF) {
#pragma unroll
        for (int r = 0; r < NP; ++r)
#pragma unroll
          for (int q = 0; q < NQ; ++q) part[r][q] = __ldcg(slots + ((size_t)r * NQ + q) * 128);
      }
    }
    wg_wait<1>();
    if (i > 0 && t == 0) mbar_arrive(&empty[ps]);
    ps = s;
  }
  wg_wait<0>();
  if constexpr (SPLIT > 1) {
    if (sp < SPLIT - 1) {
#pragma unroll
      for (int q = 0; q < NQ; ++q)
        __stcg(slots + ((size_t)sp * NQ + q) * 128, make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3]));
      __threadfence();
      asm volatile("bar.sync 1, 128;" ::: "memory");
      if (t == 0) atomicAdd(cnt + rb, 1u);
      if (t == 0) CTA_REC(N < 4096 ? 2 : 3, 3);
      return;
    }
    if (t == 0) cnt[rb] = 0u;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float4 sum = PREF ? part[0][PREF ? q : 0] : __ldcg(slots + (size_t)q * 128);
#pragma unroll
      for (int r = 1; r < NP; ++r) {
        const float4 v = PREF ? part[PREF ? r : 0][PREF ? q : 0] : __ldcg(slots + ((size_t)r * NQ + q) * 128);
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
      }
      acc[4 * q] += sum.x;
      acc[4 * q + 1] += sum.y;
      acc[4 * q + 2] += sum.z;
      acc[4 * q + 3] += sum.w;
    }
  }
  static_assert(FB == 0, "FB: the in-grid boundaries are out of src (LOG 366)");
  store_out<BM>(acc, out, rb, t, M, N, sh);
  if (t == 0) CTA_REC(N < 4096 ? 2 : 3, 3);
#else
  __trap();
#endif
}
#if GW_DEVICE_OK
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar)
               : "memory");
}
__device__ __forceinline__ void stmatrix_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
__device__ __forceinline__ uint4 lds128_t(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
  return v;
}
template <int ID, int N>
__device__ __forceinline__ void bar_sync_n() {
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
}
template <int NT>
__device__ __forceinline__ void stage_copy_out(uint32_t tile, __nv_bfloat16* __restrict__ out, int rb, int ti, int M,
                                               int N, int sh) {
  constexpr int R = 1024 / NT;
  uint4 v[R];
  int tok[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int q = ti + r * NT;
    tok[r] = q >> 3;
    const int col = tok[r] + (tok[r] >= 64 ? sh : 0);
    v[r] = lds128_t(tile + col * 144 + (q & 7) * 16);
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
    if (tok[r] < M) *reinterpret_cast<uint4*>(out + (size_t)tok[r] * N + rb * 64 + (((ti + r * NT) & 7) << 3)) = v[r];
}
#endif
template <int BM>
__device__ __forceinline__ void store_out_rng(const float (&acc)[BM / 2], __nv_bfloat16* __restrict__ out, int rb, int t,
                                              int M, int N, int sh, int jlo, int jhi) {
#if GW_DEVICE_OK
  const int w = t >> 5, l = t & 31, g = l >> 2, odd = g & 1;
  const int r0 = rb * 64 + w * 16 + (g & ~1);
#pragma unroll
  for (int j = 0; j < BM / 8; ++j) {
    if (j < jlo || j >= jhi) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float v0 = acc[4 * j + 2 * h], v1 = acc[4 * j + 2 * h + 1];
      const float o = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
      const int c = 8 * j + 2 * (l & 3) + odd;
      const int tok = 8 * j >= BM / 2 ? c - sh : c;
      const uint32_t pr = odd ? pack_bf16x2(o, v1) : pack_bf16x2(v0, o);
      if (tok < M && (8 * j < BM / 2 || tok >= BM / 2))
        *reinterpret_cast<uint32_t*>(out + (size_t)tok * N + r0 + 8 * h) = pr;
    }
  }
#endif
}
template <int BM, int KS, int SW, int SPLIT, int CL, int EP>
__global__ void __launch_bounds__(256, 1) gw_v72_kernel(const __grid_constant__ CUtensorMap tmx,
                                                         const unsigned char* __restrict__ wp,
                                                         __nv_bfloat16* __restrict__ out, int M, int N, int K,
                                                         int skew) {
#if GW_DEVICE_OK
  static_assert(BM == 128 && ((CL == 4 && SPLIT > 1 && SPLIT <= 3 && EP == 0) || (CL == 0 && SPLIT == 1 && EP == 3)),
                "gw_v72: the cluster form (split 2 / 3) or the staged epilogue with the ramp (split 1), BM 128");
  static_assert(EP == 0 || BM * 144 <= KS * (WT + BM * 128), "EP: the staged tile fits the first stage");
  constexpr int XB = BM * 128;
  constexpr int ST = KS * (WT + XB);
  const int sh = BM - M;
  constexpr int NA = BM / 2;
  constexpr int NQ = BM / 8;
  constexpr int NCT = 128;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * KS * WT;
  uint64_t* full = reinterpret_cast<uint64_t*>(xbuf + SW * KS * XB);
  uint64_t* empty = full + SW;
  [[maybe_unused]] uint64_t* rbar = empty + SW;
  [[maybe_unused]] float4* rbuf =
      reinterpret_cast<float4*>((reinterpret_cast<uintptr_t>(rbar + 1) + 127) & ~static_cast<uintptr_t>(127));
  const int tid = threadIdx.x;
  const int rb = blockIdx.x / SPLIT, sp = blockIdx.x % SPLIT;
  const int KB = K / BK, NU = KB / KS, base = (NU - skew) / SPLIT;
  const int kb0 = sp * base * KS, nst = sp == SPLIT - 1 ? NU - sp * base : base;
  if (tid == 0) {
    CTA_REC(N < 4096 ? 2 : 3, 0);
    CTA_REC(N < 4096 ? 2 : 3, 1);
  }
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 1);
    }
    if constexpr (CL == 4) mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (EP & 2) {
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      const unsigned char* src0 = wp + ((size_t)rb * KB + kb0) * WT;
      const int n0 = min(nst, SW);
      auto issue_w = [&](int i) {
        mbar_expect_tx(&full[i], (uint32_t)ST);
        bulk_load(wbuf + i * KS * WT, src0 + (size_t)i * KS * WT, (uint32_t)(KS * WT), &full[i]);
      };
      auto issue_x = [&](int i) {
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          tma_load_2d(xbuf + (i * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[i]);
          tma_load_2d(xbuf + (i * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[i]);
        }
      };
      issue_w(0);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      CTA_REC(N < 4096 ? 2 : 3, 2);
      issue_x(0);
#pragma unroll 1
      for (int i = 1; i < n0; ++i) {
        issue_w(i);
        issue_x(i);
      }
    }
  }
  __syncthreads();
  if constexpr (CL == 4) {
    if (tid == 0)
      mbar_expect_tx(rbar, (uint32_t)((SPLIT - 1) * ((sp + 1) * NQ / SPLIT - sp * NQ / SPLIT) * NCT * 16));
    __syncwarp();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (tid < 128) {
    if (tid == 0) {
      if constexpr (!(EP & 2)) {
        asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
        asm volatile("griddepcontrol.wait;" ::: "memory");
        CTA_REC(N < 4096 ? 2 : 3, 2);
      }
      const unsigned char* src = wp + ((size_t)rb * KB + kb0) * WT;
      for (int i = (EP & 2) ? min(nst, SW) : 0; i < nst; ++i) {
        const int s = i % SW;
        if (i >= SW) mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
        mbar_expect_tx(&full[s], (uint32_t)ST);
        bulk_load(wbuf + s * KS * WT, src + (size_t)i * KS * WT, (uint32_t)(KS * WT), &full[s]);
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, (kb0 + i * KS + kb) * BK, 0, &full[s]);
          tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, (kb0 + i * KS + kb) * BK, M - BM / 2, &full[s]);
        }
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if constexpr (EP & 1) {
      __syncwarp();
      bar_sync_n<0, 256>();
      stage_copy_out<256>(su32(smem), out, rb, tid, M, N, sh);
    }
    return;
  }
  const int t = tid - 128;
  float acc[NA];
#pragma unroll
  for (int j = 0; j < NA; ++j) acc[j] = 0.f;
  int ps = 0;
  for (int i = 0; i < nst; ++i) {
    const int s = i % SW;
    mbar_wait(&full[s], (uint32_t)((i / SW) & 1));
    const uint32_t a0 = su32(wbuf + s * KS * WT), b0 = su32(xbuf + s * KS * XB);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
        wgmma_bm<BM>(acc, make_desc(a0 + kb * WT + k16 * 32), make_desc(b0 + kb * XB + k16 * 32));
    wg_commit();
    wg_wait<1>();
    if (i > 0 && t == 0) mbar_arrive(&empty[ps]);
    ps = s;
  }
  wg_wait<0>();
  if constexpr (EP & 1) {
    const uint32_t tile = su32(smem);
    bar_sync_n<1, NCT>();
    const int w = t >> 5, l = t & 31;
    const uint32_t row = tile + (l & 7) * 144 + ((l >> 3) & 1) * 16 + w * 32;
#pragma unroll
    for (int j = 0; j < BM / 8; ++j)
      stmatrix_x2_t(row + j * 8 * 144, pack_bf16x2(acc[4 * j], acc[4 * j + 1]), pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]));
    bar_sync_n<0, 256>();
    stage_copy_out<256>(tile, out, rb, tid, M, N, sh);
    if (t == 0) CTA_REC(N < 4096 ? 2 : 3, 3);
    return;
  }
  if constexpr (CL == 4) {
    constexpr int S = SPLIT, QS = (NQ + S - 1) / S;
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    auto push = [&](auto rank) {
      constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
      if (P == sp) return;
      const int slot = sp < P ? sp : sp - 1;
      const uint32_t dst = mapa_u32(su32(rbuf + slot * QS * NCT + t), P), bar = mapa_u32(su32(rbar), P);
#pragma unroll
      for (int j = 0; j < hi - lo; ++j)
        st_async(dst + j * NCT * 16,
                 make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2], acc[4 * (lo + j) + 3]),
                 bar);
    };
    push(std::integral_constant<int, 0>{});
    push(std::integral_constant<int, 1>{});
    if constexpr (S > 2) push(std::integral_constant<int, 2>{});
    mbar_wait(rbar, 0);
    auto red = [&](auto rank) {
      constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
#pragma unroll
      for (int j = 0; j < hi - lo; ++j) {
        float4 v[S];
#pragma unroll
        for (int r = 0; r < S; ++r)
          v[r] = r == P ? make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2],
                                      acc[4 * (lo + j) + 3])
                        : rbuf[((r < P ? r : r - 1) * QS + j) * NCT + t];
        float4 sum = v[0];
#pragma unroll
        for (int r = 1; r < S - 1; ++r) {
          sum.x += v[r].x;
          sum.y += v[r].y;
          sum.z += v[r].z;
          sum.w += v[r].w;
        }
        acc[4 * (lo + j)] = v[S - 1].x + sum.x;
        acc[4 * (lo + j) + 1] = v[S - 1].y + sum.y;
        acc[4 * (lo + j) + 2] = v[S - 1].z + sum.z;
        acc[4 * (lo + j) + 3] = v[S - 1].w + sum.w;
      }
    };
    if (sp == 0) red(std::integral_constant<int, 0>{});
    else if (sp == 1) red(std::integral_constant<int, 1>{});
    else if constexpr (S > 2) red(std::integral_constant<int, S - 1>{});
    store_out_rng<BM>(acc, out, rb, t, M, N, sh, sp * NQ / S, (sp + 1) * NQ / S);
    if (t == 0) CTA_REC(N < 4096 ? 2 : 3, 3);
    return;
  }
#else
  __trap();
#endif
}
template <int KS, int SW>
__global__ void __launch_bounds__(288, 1) gwr_kernel(const __grid_constant__ CUtensorMap tmx,
                                                     const unsigned char* __restrict__ wp, float* __restrict__ out,
                                                     int M, int N, int K) {
#if GW_DEVICE_OK
  constexpr int BM = 128, S = 3;
  constexpr int WB = 128 * 128;
  constexpr int XB = BM * 128;
  constexpr int ST = KS * (WB + XB);
  constexpr int NQ = BM / 8;
  constexpr int QS = (NQ + S - 1) / S;
  constexpr int NCT = 256;
  const int sh = BM - M;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SW * KS * WB;
  uint64_t* full = reinterpret_cast<uint64_t*>(xbuf + SW * KS * XB);
  uint64_t* empty = full + SW;
  uint64_t* rbar = empty + SW;
  float4* rbuf = reinterpret_cast<float4*>((reinterpret_cast<uintptr_t>(rbar + 1) + 127) & ~static_cast<uintptr_t>(127));
  const int tid = threadIdx.x;
  const int rb = blockIdx.x / S, sp = blockIdx.x % S;
  const int KB = K / BK, NU = KB / KS;
  const int u0 = sp * NU / S, nst = (sp + 1) * NU / S - u0;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 2);
    }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0)
    mbar_expect_tx(rbar, (uint32_t)((S - 1) * ((sp + 1) * NQ / S - sp * NQ / S) * NCT * 16));
  __syncwarp();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid >= NCT) {
    if (tid == NCT) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      const unsigned char* src = wp + ((size_t)rb * KB + (size_t)u0 * KS) * WB;
      const int n0 = min(nst, SW);
      auto issue_x = [&](int i, int s) {
#pragma unroll
        for (int kb = 0; kb < KS; ++kb) {
          const int c = ((u0 + i) * KS + kb) * BK;
          tma_load_2d(xbuf + (s * KS + kb) * XB, &tmx, c, 0, &full[s]);
          tma_load_2d(xbuf + (s * KS + kb) * XB + XB / 2, &tmx, c, M - BM / 2, &full[s]);
        }
      };
      for (int i = 0; i < n0; ++i) {
        mbar_expect_tx(&full[i], (uint32_t)ST);
        bulk_load(wbuf + i * KS * WB, src + (size_t)i * KS * WB, (uint32_t)(KS * WB), &full[i]);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < n0; ++i) issue_x(i, i);
#pragma unroll 1
      for (int i = SW; i < nst; ++i) {
        const int s = i % SW;
        mbar_wait(&empty[s], (uint32_t)((i / SW - 1) & 1));
        mbar_expect_tx(&full[s], (uint32_t)ST);
        bulk_load(wbuf + s * KS * WB, src + (size_t)i * KS * WB, (uint32_t)(KS * WB), &full[s]);
        issue_x(i, s);
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  const int g = tid >> 7, t = tid & 127;
  float acc[BM / 2];
#pragma unroll
  for (int j = 0; j < BM / 2; ++j) acc[j] = 0.f;
  int ps = 0;
#pragma unroll 1
  for (int i = 0; i < nst; ++i) {
    const int s = i % SW;
    mbar_wait(&full[s], (uint32_t)((i / SW) & 1));
    const uint32_t a0 = su32(wbuf + s * KS * WB) + g * WT, b0 = su32(xbuf + s * KS * XB);
    wg_fence();
#pragma unroll
    for (int kb = 0; kb < KS; ++kb)
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16)
        wgmma_n128(acc, make_desc(a0 + kb * WB + k16 * 32), make_desc(b0 + kb * XB + k16 * 32));
    wg_commit();
    wg_wait<1>();
    if (i > 0 && t == 0) mbar_arrive(&empty[ps]);
    ps = s;
  }
  wg_wait<0>();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  auto push = [&](auto rank) {
    constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
    if (P == sp) return;
    const int slot = sp < P ? sp : sp - 1;
    const uint32_t dst = mapa_u32(su32(rbuf + slot * QS * NCT + tid), P), bar = mapa_u32(su32(rbar), P);
#pragma unroll
    for (int j = 0; j < hi - lo; ++j)
      st_async(dst + j * NCT * 16,
               make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2], acc[4 * (lo + j) + 3]),
               bar);
  };
  push(std::integral_constant<int, 0>{});
  push(std::integral_constant<int, 1>{});
  push(std::integral_constant<int, 2>{});
  mbar_wait(rbar, 0);
  auto red = [&](auto rank) {
    constexpr int P = decltype(rank)::value, lo = P * NQ / S, hi = (P + 1) * NQ / S;
#pragma unroll
    for (int j = 0; j < hi - lo; ++j) {
      float4 v[S];
#pragma unroll
      for (int r = 0; r < S; ++r)
        v[r] = r == P ? make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2], acc[4 * (lo + j) + 3])
                      : rbuf[((r < P ? r : r - 1) * QS + j) * NCT + tid];
      acc[4 * (lo + j)] = v[2].x + (v[0].x + v[1].x);
      acc[4 * (lo + j) + 1] = v[2].y + (v[0].y + v[1].y);
      acc[4 * (lo + j) + 2] = v[2].z + (v[0].z + v[1].z);
      acc[4 * (lo + j) + 3] = v[2].w + (v[0].w + v[1].w);
    }
  };
  if (sp == 0) red(std::integral_constant<int, 0>{});
  else if (sp == 1) red(std::integral_constant<int, 1>{});
  else red(std::integral_constant<int, 2>{});
  const int w = t >> 5, l = t & 31;
  const int r0 = rb * 128 + g * 64 + w * 16 + (l >> 2);
  const int jlo = sp * NQ / S, jhi = (sp + 1) * NQ / S;
#pragma unroll
  for (int j = 0; j < NQ; ++j) {
    if (j < jlo || j >= jhi) continue;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int c = 8 * j + 2 * (l & 3) + (e & 1);
      const int tok = 8 * j >= BM / 2 ? c - sh : c;
      if (tok < M && (8 * j < BM / 2 || tok >= BM / 2)) out[(size_t)tok * N + r0 + 8 * (e >> 1)] = acc[4 * j + e];
    }
  }
#else
  __trap();
#endif
}
#if GW_DEVICE_OK
template <int I, int N, typename F>
__device__ __forceinline__ void static_for(F&& f) {
  if constexpr (I < N) {
    f(std::integral_constant<int, I>{});
    static_for<I + 1, N>(f);
  }
}
__device__ __forceinline__ void wgmma_n72(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]),
                 "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]),
                 "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]),
                 "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
               : "l"(da), "l"(db), "r"(1));
}
template <int N>
__device__ __forceinline__ void wgmma_nn(float* d, uint64_t da, uint64_t db) {
  if constexpr (N == 72) wgmma_n72(d, da, db);
  else if constexpr (N == 128) wgmma_n128(d, da, db);
  else static_assert(N < 0, "wgmma_nn: N 72 or 128");
}
#endif
template <int NR, int S, int SWW, int SWX>
__global__ void __launch_bounds__(320, 1) gwr3_kernel(const __grid_constant__ CUtensorMap tmx,
                                                      const unsigned char* __restrict__ wp, float* __restrict__ out,
                                                      int M, int N, int K) {
#if GW_DEVICE_OK
  constexpr int WB = NR * 128;
  constexpr int XB = 2 * 64 * 128;
  constexpr int NG = NR / 8;
  constexpr int QS = (NG + S - 1) / S;
  constexpr int NCT = 256;
  static_assert(NR % 8 == 0 && NR <= 256, "NR: a multiple of 8, at most 256");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  unsigned char* wbuf = smem;
  unsigned char* xbuf = wbuf + SWW * WB;
  uint64_t* fullw = reinterpret_cast<uint64_t*>(xbuf + SWX * XB);
  uint64_t* emptyw = fullw + SWW;
  uint64_t* fullx = emptyw + SWW;
  uint64_t* emptyx = fullx + SWX;
  uint64_t* rbar = emptyx + SWX;
  float4* rbuf = reinterpret_cast<float4*>((reinterpret_cast<uintptr_t>(rbar + 1) + 127) & ~static_cast<uintptr_t>(127));
  const int tid = threadIdx.x;
  const int rb = blockIdx.x / S, sp = blockIdx.x % S;
  const int KB = K / BK;
  const int u0 = sp * KB / S, nst = (sp + 1) * KB / S - u0;
  if (tid == 0) {
    for (int s = 0; s < SWW; ++s) {
      mbar_init(&fullw[s], 1);
      mbar_init(&emptyw[s], 2);
    }
    for (int s = 0; s < SWX; ++s) {
      mbar_init(&fullx[s], 1);
      mbar_init(&emptyx[s], 2);
    }
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if OKC_GWR3_W34
  for (int i = tid; i < SWW * WB / 16; i += blockDim.x) reinterpret_cast<uint4*>(wbuf)[i] = make_uint4(0, 0, 0, 0);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  __syncthreads();
  if (tid == 0)
    mbar_expect_tx(rbar, (uint32_t)((S - 1) * ((sp + 1) * NG / S - sp * NG / S) * NCT * 16));
  __syncwarp();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid >= NCT) {
    if (tid == NCT) {
      const unsigned char* src = wp + (size_t)rb * KB * WB + (size_t)u0 * WB;
      for (int i = 0; i < nst; ++i) {
        const int s = i % SWW;
        if (i >= SWW) mbar_wait(&emptyw[s], (uint32_t)((i / SWW - 1) & 1));
        const uint32_t WBC = OKC_GWR3_W34 && (rb + 1) * NR <= 4096 ? WB / 4 * 3 : WB;
        static_assert(WB / 4 * 3 % 16 == 0, "bulk copies: 16 B multiples");
        mbar_expect_tx(&fullw[s], WBC);
        bulk_load(wbuf + s * WB, src + (size_t)i * WB, WBC, &fullw[s]);
      }
    } else if (tid == NCT + 32) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = 0; i < nst; ++i) {
        const int s = i % SWX;
        if (i >= SWX) mbar_wait(&emptyx[s], (uint32_t)((i / SWX - 1) & 1));
        mbar_expect_tx(&fullx[s], (uint32_t)XB);
        tma_load_2d(xbuf + s * XB, &tmx, (u0 + i) * BK, 0, &fullx[s]);
        tma_load_2d(xbuf + s * XB + XB / 2, &tmx, (u0 + i) * BK, M - 64, &fullx[s]);
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
  }
  const int g = tid >> 7, t = tid & 127;
  float acc[NR / 2];
#pragma unroll
  for (int j = 0; j < NR / 2; ++j) acc[j] = 0.f;
  int pw = 0, px = 0;
#pragma unroll 1
  for (int i = 0; i < nst; ++i) {
    const int sw = i % SWW, sx = i % SWX;
    mbar_wait(&fullw[sw], (uint32_t)((i / SWW) & 1));
    mbar_wait(&fullx[sx], (uint32_t)((i / SWX) & 1));
    const uint32_t a0 = su32(xbuf + sx * XB) + g * 8192, b0 = su32(wbuf + sw * WB);
    wg_fence();
#pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) wgmma_nn<NR>(acc, make_desc(a0 + k16 * 32), make_desc(b0 + k16 * 32));
    wg_commit();
    wg_wait<1>();
    if (i > 0 && t == 0) {
      mbar_arrive(&emptyw[pw]);
      mbar_arrive(&emptyx[px]);
    }
    pw = sw;
    px = sx;
  }
  wg_wait<0>();
  const int w = t >> 5, l = t & 31;
  const int r0 = 16 * w + (l >> 2), tok0 = g == 0 ? r0 : M - 64 + r0;
  const bool ok0 = g == 0 || tok0 >= 64, ok1 = g == 0 || tok0 + 8 >= 64;
  auto store_group = [&](int j, float4 v) {
    float* o = out + (size_t)tok0 * N + rb * NR + 8 * j + 2 * (l & 3);
    if (ok0) *reinterpret_cast<float2*>(o) = make_float2(v.x, v.y);
    if (ok1) *reinterpret_cast<float2*>(o + (size_t)8 * N) = make_float2(v.z, v.w);
  };
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  static_for<0, S>([&](auto rank) {
    constexpr int P = decltype(rank)::value, lo = P * NG / S, hi = (P + 1) * NG / S;
    if (P == sp) return;
    const int slot = sp < P ? sp : sp - 1;
    const uint32_t dst = mapa_u32(su32(rbuf + slot * QS * NCT + tid), P), bar = mapa_u32(su32(rbar), P);
#pragma unroll
    for (int j = 0; j < hi - lo; ++j)
      st_async(dst + j * NCT * 16,
               make_float4(acc[4 * (lo + j)], acc[4 * (lo + j) + 1], acc[4 * (lo + j) + 2], acc[4 * (lo + j) + 3]), bar);
  });
  mbar_wait(rbar, 0);
  static_for<0, S>([&](auto rank) {
    constexpr int P = decltype(rank)::value, lo = P * NG / S, hi = (P + 1) * NG / S;
    if (P != sp) return;
#pragma unroll
    for (int j = 0; j < hi - lo; ++j) {
      const int q = lo + j;
      float4 v[S];
#pragma unroll
      for (int r = 0; r < S; ++r)
        v[r] = r == P ? make_float4(acc[4 * q], acc[4 * q + 1], acc[4 * q + 2], acc[4 * q + 3])
                      : rbuf[((r < P ? r : r - 1) * QS + j) * NCT + tid];
      float4 sum = v[0];
#pragma unroll
      for (int r = 1; r < S - 1; ++r) {
        sum.x += v[r].x;
        sum.y += v[r].y;
        sum.z += v[r].z;
        sum.w += v[r].w;
      }
      store_group(q, make_float4(v[S - 1].x + sum.x, v[S - 1].y + sum.y, v[S - 1].z + sum.z, v[S - 1].w + sum.w));
    }
  });
#else
  __trap();
#endif
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int box_rows) {
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {(cuuint32_t)BK, (cuuint32_t)box_rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}
template <int BM, int KS, int SW, int SPLIT, int FB = 0>
void launch(const void* x, const void* W, void* out, float* ws, unsigned* cnt, int M, int N, int K, int skew, int pollb,
            int wpre, const FbArgs& fb = FbArgs{}, bool carve = false) {
  const size_t smem = (size_t)SW * KS * WT + (size_t)SW * KS * BM * 128 + 2 * SW * 8 + 1024;
  static_assert(!FB || 128 * BM * 4 + 5 * BM * 4 <= SW * KS * (WT + BM * 128), "FB: the partials must fit the ring");
  auto kern = gw_kernel<BM, KS, SW, SPLIT, FB>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  static bool carved = false;
  if (carve != carved) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        carve ? (int)cudaSharedmemCarveoutMaxShared : (int)cudaSharedmemCarveoutDefault));
    carved = carve;
  }
  const CUtensorMap tmx = make_xmap(x, M, K, BM >= 64 ? BM / 2 : BM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64 * SPLIT);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<__nv_bfloat16*>(out), reinterpret_cast<float4*>(ws), cnt, M, N, K,
                                    skew, pollb, wpre, fb));
}
template <int BM, int KS, int SW, int SPLIT, int CL, int EP>
void launch_v72(const void* x, const void* W, void* out, int M, int N, int K, int skew, bool carve) {
  const size_t smem = (size_t)SW * KS * WT + (size_t)SW * KS * BM * 128 + 2 * SW * 8 + 1024 +
                      (CL == 4 ? 256 + (size_t)(SPLIT - 1) * ((BM / 8 + SPLIT - 1) / SPLIT) * 128 * 16 : 0);
  auto kern = gw_v72_kernel<BM, KS, SW, SPLIT, CL, EP>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  static bool carved = false;
  if (carve != carved) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        carve ? (int)cudaSharedmemCarveoutMaxShared : (int)cudaSharedmemCarveoutDefault));
    carved = carve;
  }
  const CUtensorMap tmx = make_xmap(x, M, K, BM / 2);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64 * SPLIT);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = SPLIT;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = CL ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W),
                                    static_cast<__nv_bfloat16*>(out), M, N, K, skew));
}
template <int KS, int SW>
void launch_gwr(const void* x, const void* W, float* out, int M, int N, int K) {
  const size_t smem = (size_t)SW * KS * (128 * 128 + 128 * 128) + 2 * SW * 8 + 1024 + 256 + (size_t)2 * 6 * 256 * 16;
  auto kern = gwr_kernel<KS, SW>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, 64);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128 * 3);
  cfg.blockDim = dim3(288);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = 3;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W), out, M, N, K));
}
template <int NR, int S, int SWW, int SWX>
void launch_gwr3(const void* x, const void* W, float* out, int M, int N, int K) {
  constexpr int QS = (NR / 8 + S - 1) / S;
  const size_t smem = (size_t)SWW * NR * 128 + (size_t)SWX * 2 * 64 * 128 + 2 * (SWW + SWX) * 8 + 1024 + 256 +
                      (size_t)(S - 1) * QS * 256 * 16;
  auto kern = gwr3_kernel<NR, S, SWW, SWX>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  const CUtensorMap tmx = make_xmap(x, M, K, 64);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / NR * S);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = S;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, tmx, static_cast<const unsigned char*>(W), out, M, N, K));
}
}
void gwr_rp_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t sw) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(M > 64 && M <= 128 && N % 128 == 0 && K % 64 == 0 && out.size(0) == M && x.is_contiguous() &&
                  out.is_contiguous() && out.scalar_type() == torch::kFloat32 && x.scalar_type() == torch::kBFloat16 &&
                  W.numel() * W.element_size() == (int64_t)N * K * 2 &&
                  N / 128 * 3 <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "gwr_rp_run: 64 < M <= 128, N % 128, K % 64, FP32 out, the packed W, one wave");
  if (sw == 5) gw_layer::launch_gwr<1, 5>(x.data_ptr(), W.data_ptr(), out.data_ptr<float>(), M, N, K);
  else if (sw == 4) gw_layer::launch_gwr<1, 4>(x.data_ptr(), W.data_ptr(), out.data_ptr<float>(), M, N, K);
  else TORCH_CHECK(false, "gwr_rp_run: sw 4 or 5");
}
void gwr3_rp_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t cfg) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(M > 64 && M <= 128 && N % 72 == 0 && K % 128 == 0 && out.size(0) == M && x.is_contiguous() &&
                  out.is_contiguous() && out.scalar_type() == torch::kFloat32 && x.scalar_type() == torch::kBFloat16 &&
                  W.numel() * W.element_size() == (int64_t)N * K * 2 &&
                  N / 72 * 2 <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "gwr3_rp_run: 64 < M <= 128, N % 72, K % 128, FP32 out, the packed W, one wave");
  if (cfg == 0) gw_layer::launch_gwr3<72, 2, 8, 8>(x.data_ptr(), W.data_ptr(), out.data_ptr<float>(), M, N, K);
  else if (cfg == 1) gw_layer::launch_gwr3<72, 2, 8, 7>(x.data_ptr(), W.data_ptr(), out.data_ptr<float>(), M, N, K);
  else TORCH_CHECK(false, "gwr3_rp_run: cfg 0 or 1");
}
void gw_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t ks,
            int64_t sw, int64_t split, int64_t skew, int64_t pollb, int64_t wpre) {
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  if (pollb == 203 || pollb == 303) {
    TORCH_CHECK(M > 64 && M <= 128 && N % 64 == 0 && K % 128 == 0 && ks == 2 && sw == 4 && skew >= 0 &&
                    N / 64 * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
                "gw_run v72: 64 < M <= 128, N % 64, K % 128, ks 2, sw 4, one wave");
    if (pollb == 203) {
      TORCH_CHECK(split == 3 && (K / 128 - skew) / 3 >= 1, "gw_run CL 4: split 3, (K / 128 - skew) / 3 >= 1");
      gw_layer::launch_v72<128, 2, 4, 3, 4, 0>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, (int)skew, wpre & 2);
    } else {
      TORCH_CHECK(split == 1 && skew == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
                  "gw_run EP 3: split 1, skew 0, out 16 B aligned");
      gw_layer::launch_v72<128, 2, 4, 1, 0, 3>(x.data_ptr(), W.data_ptr(), out.data_ptr(), M, N, K, 0, wpre & 2);
    }
    return;
  }
  TORCH_CHECK(M >= 1 && M <= 128 && N % 64 == 0 && K % (64 * ks) == 0 && skew >= 0 &&
                  (K / (64 * ks) - skew) / split >= 1,
              "gw_run: M <= 128, N % 64, K % 64 ks, (K / 64 ks - skew) / split >= 1");
  const int bm = M <= 8 ? 8 : M <= 16 ? 16 : M <= 32 ? 32 : M <= 64 ? 64 : 128;
  TORCH_CHECK(split == 1 || (ws.numel() >= (int64_t)N / 64 * (split - 1) * 64 * bm && cnt.numel() >= N / 64),
              "gw_run: ws / cnt");
  TORCH_CHECK(N / 64 * split <= at::cuda::getCurrentDeviceProperties()->multiProcessorCount,
              "gw_run: one wave (the owner waits for its row block's other CTAs)");
  float* wsp = split > 1 ? ws.data_ptr<float>() : nullptr;
  unsigned* cp = split > 1 ? reinterpret_cast<unsigned*>(cnt.data_ptr<int>()) : nullptr;
  const int wp = (int)(wpre & 1);
  const bool carve = wpre & 2;
#define GW_LAUNCH(BM_, KS_, SW_, SP_) \
  gw_layer::launch<BM_, KS_, SW_, SP_>(x.data_ptr(), W.data_ptr(), out.data_ptr(), wsp, cp, M, N, K, (int)skew, (int)pollb, wp, \
                                       gw_layer::FbArgs{}, carve)
#define GW_CASE(KS_, SW_, SP_)                                     \
  if (bm <= 32 && ks == KS_ && sw == SW_ && split == SP_) {        \
    if (bm == 8) GW_LAUNCH(8, KS_, SW_, SP_);                      \
    else if (bm == 16) GW_LAUNCH(16, KS_, SW_, SP_);               \
    else GW_LAUNCH(32, KS_, SW_, SP_);                             \
    return;                                                        \
  }
#define GW_CASE1(BM_, KS_, SW_, SP_)                               \
  if (bm == BM_ && ks == KS_ && sw == SW_ && split == SP_) {       \
    GW_LAUNCH(BM_, KS_, SW_, SP_);                                 \
    return;                                                        \
  }
  GW_CASE(2, 6, 1)
  GW_CASE(2, 6, 3)
  GW_CASE1(64, 2, 6, 1)
  GW_CASE1(64, 1, 8, 3)
  GW_CASE1(128, 2, 4, 1)
  GW_CASE1(128, 2, 4, 3)
#undef GW_CASE1
#undef GW_CASE
#undef GW_LAUNCH
  TORCH_CHECK(false, "gw_run: unsupported ks/sw/split");
}
namespace rp_lt {
struct Plan {
  cublasLtMatmulDesc_t d = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo;
  int64_t M = 0, N = 0, K = 0;
  int is_tn = 1;
  bool bf16_out = false;
  size_t ws = 0;
};
std::vector<Plan> plans;
constexpr size_t SEARCH_WS = 64ull << 20;
}
int64_t lt_add(int64_t M, int64_t N, int64_t K, int64_t is_tn, int64_t bf16_out, int64_t base, int64_t algo_id,
               int64_t tile, int64_t stages, int64_t cluster, int64_t splitk, int64_t red, int64_t swz, int64_t custom,
               int64_t inner, int64_t batch) {
  cublasLtHandle_t lt = at::cuda::getCurrentCUDABlasLtHandle();
  rp_lt::Plan p;
  p.M = M, p.N = N, p.K = K;
  p.is_tn = (int)is_tn;
  p.bf16_out = bf16_out != 0;
  if (is_tn < 0 || is_tn > 2 || batch < 1 || N % batch || (batch > 1 && is_tn == 2)) return -1;
  const bool row = is_tn == 2;
  const cudaDataType_t ct = p.bf16_out ? CUDA_R_16BF : CUDA_R_32F;
  const cublasOperation_t opA = is_tn == 1 ? CUBLAS_OP_T : CUBLAS_OP_N, opB = CUBLAS_OP_N;
  bool ok = cublasLtMatmulDescCreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulDescSetAttribute(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)) == CUBLAS_STATUS_SUCCESS;
  if (ok && row) {
    const cublasLtOrder_t ord = CUBLASLT_ORDER_ROW;
    ok = cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, M, K, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, N, N) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&p.c, ct, M, N, N) == CUBLAS_STATUS_SUCCESS;
    for (auto l : {p.a, p.b, p.c})
      ok = ok && cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord)) == CUBLAS_STATUS_SUCCESS;
  } else if (ok) {
    ok = (is_tn ? cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N / batch, K)
                : cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, N / batch, K, N)) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&p.c, ct, N / batch, M, N) == CUBLAS_STATUS_SUCCESS;
    if (ok && batch > 1) {
      const int count = (int)batch;
      const int64_t off_a = is_tn ? K * (N / batch) : N / batch, off_b = 0, off_c = N / batch;
      for (auto l : {p.a, p.b, p.c})
        ok = ok && cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &count, sizeof(count)) == CUBLAS_STATUS_SUCCESS;
      ok = ok && cublasLtMatrixLayoutSetAttribute(p.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &off_a, sizeof(off_a)) == CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutSetAttribute(p.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &off_b, sizeof(off_b)) == CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutSetAttribute(p.c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &off_c, sizeof(off_c)) == CUBLAS_STATUS_SUCCESS;
    }
  }
  auto fail = [&]() {
    if (p.a) cublasLtMatrixLayoutDestroy(p.a);
    if (p.b) cublasLtMatrixLayoutDestroy(p.b);
    if (p.c) cublasLtMatrixLayoutDestroy(p.c);
    if (p.d) cublasLtMatmulDescDestroy(p.d);
    return (int64_t)-1;
  };
  if (!ok) return fail();
  cublasLtMatmulPreference_t pref;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return fail();
  size_t wsz = rp_lt::SEARCH_WS;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz));
  cublasLtMatmulHeuristicResult_t heur[64];
  int nh = 0;
  const auto hs = cublasLtMatmulAlgoGetHeuristic(lt, p.d, p.a, p.b, p.c, p.c, pref, 64, heur, &nh);
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatmulAlgo_t al;
  if (base < 0) {
    if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)algo_id, &al) !=
        CUBLAS_STATUS_SUCCESS)
      return fail();
  } else {
    if (hs != CUBLAS_STATUS_SUCCESS || base >= nh || heur[base].state != CUBLAS_STATUS_SUCCESS) return fail();
    al = heur[base].algo;
    int32_t id = -1;
    size_t sz = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&al, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof(id), &sz);
    if (algo_id >= 0 && id != algo_id) return fail();
  }
  if (algo_id < 0) {
    if (base < 0 || heur[base].workspaceSize > rp_lt::SEARCH_WS) return fail();
    p.algo = al;
    p.ws = heur[base].workspaceSize;
    rp_lt::plans.push_back(p);
    return (int64_t)rp_lt::plans.size() - 1;
  }
  const uint32_t t = (uint32_t)tile, st = (uint32_t)stages, rd = (uint32_t)red, sw = (uint32_t)swz, cu = (uint32_t)custom;
  const uint16_t cl = (uint16_t)cluster, in = (uint16_t)inner;
  const int32_t sk = (int32_t)splitk;
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &t, sizeof(t));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st));
  if (cluster >= 0) cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rd, sizeof(rd));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
  cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu));
  if (inner >= 0) cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, sizeof(in));
  cublasLtMatmulHeuristicResult_t chk;
  if (cublasLtMatmulAlgoCheck(lt, p.d, p.a, p.b, p.c, p.c, &al, &chk) != CUBLAS_STATUS_SUCCESS ||
      chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > rp_lt::SEARCH_WS)
    return fail();
  p.algo = chk.algo;
  p.ws = chk.workspaceSize;
  rp_lt::plans.push_back(p);
  return (int64_t)rp_lt::plans.size() - 1;
}
int64_t rp_lt_add(int64_t M, int64_t N, int64_t K, int64_t base, int64_t algo_id, int64_t tile, int64_t stages,
                  int64_t cluster, int64_t splitk, int64_t red, int64_t swz, int64_t custom, int64_t inner) {
  return lt_add(M, N, K, 1, 0, base, algo_id, tile, stages, cluster, splitk, red, swz, custom, inner, 1);
}
int64_t rp_lt_ws(int64_t h) {
  TORCH_CHECK(h >= 0 && h < (int64_t)rp_lt::plans.size(), "rp_lt_ws: bad handle");
  return (int64_t)rp_lt::plans[h].ws;
}
void rp_lt_fwd(int64_t h, torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws) {
  TORCH_CHECK(h >= 0 && h < (int64_t)rp_lt::plans.size(), "rp_lt_fwd: bad handle");
  const rp_lt::Plan& p = rp_lt::plans[h];
  const bool row = p.is_tn == 2, wt = p.is_tn != 1;
  TORCH_CHECK(x.size(0) == p.M && x.size(1) == p.K && W.size(0) == (wt ? p.K : p.N) && W.size(1) == (wt ? p.N : p.K) &&
                  out.size(0) == p.M && out.size(1) == p.N && x.is_contiguous() && W.is_contiguous() &&
                  out.is_contiguous() &&
                  out.scalar_type() == (p.bf16_out ? torch::kBFloat16 : torch::kFloat32) && (size_t)ws.numel() >= p.ws,
              "rp_lt_fwd: shapes / layout / workspace");
  const float one = 1.f, zero = 0.f;
  const auto st = cublasLtMatmul(at::cuda::getCurrentCUDABlasLtHandle(), p.d, &one, row ? x.data_ptr() : W.data_ptr(),
                                 p.a, row ? W.data_ptr() : x.data_ptr(), p.b, &zero, out.data_ptr(), p.c,
                                 out.data_ptr(), p.c, &p.algo, p.ws ? ws.data_ptr() : nullptr, p.ws,
                                 at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "rp_lt_fwd: cublasLtMatmul failed ", (int)st);
}
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define TS_TMA 0
#else
#define TS_TMA 1
#endif
#ifndef TS_UNROLL
#define TS_UNROLL 2
#endif
#ifndef TS_NACC
#define TS_NACC 1
#endif
namespace ts_layer {
constexpr int TU = 768;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void lds64(uint32_t (&d)[2], uint32_t a) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if TS_TMA && !defined(TS_TESTWAIT)
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void dec8(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* b) {
  const uint32_t cm = C & 0x77777777u;
  const uint32_t e03 = prmt(T0, T1, cm), e47 = prmt(T0, T1, cm >> 16);
  b[0] = prmt(L0, e03, 0x5140u) | ((C << 12) & 0x80008000u);
  b[1] = prmt(L0, e03, 0x7362u) | ((C << 8) & 0x80008000u);
  b[2] = prmt(L1, e47, 0x5140u) | ((C << 4) & 0x80008000u);
  b[3] = prmt(L1, e47, 0x7362u) | (C & 0x80008000u);
}
template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int N, int K>
struct Geo {
  static constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW, NST = K / (64 * UPS), NCTA = N / R;
  static constexpr int WBY = NW * UPW * NT * TU;
  static constexpr int XMAX = UPS * MT * 16 * 128;
  static constexpr int SST = (XMAX + WBY + 1023) / 1024 * 1024;
  static constexpr int RP = R + (40 - R % 32) % 32;
  static constexpr int RED = WSK * MT * 16 * RP * 4;
  static constexpr int CP = R + 1;
  static constexpr int SMEM = 1024 + NS * SST + 16 * NS + 16 + 128 + (MT * 16 * CP * 4 + 15) / 16 * 16;
  static_assert(K % (64 * UPS) == 0 && N % R == 0 && NST >= NS && R <= 256 && K < (1 << 23), "ts: geometry");
  static_assert(RED <= NS * SST, "ts: the reduction reuses the ring");
};
template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int N, int K>
__global__ void __launch_bounds__((NWR * WSK + 2) * 32, 1)
    ts_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wst,
              const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, const int2* __restrict__ esc,
              int ecap, int m, uint32_t T0, uint32_t T1, int wpre) {
  using G = Geo<MT, NT, NWR, WSK, UPW, NS, N, K>;
  constexpr int NW = G::NW, R = G::R, UPS = G::UPS, NST = G::NST, WBY = G::WBY, XMAX = G::XMAX, SST = G::SST;
  constexpr int CP = G::CP, NTHR = (NW + 1) * 32;
  extern __shared__ unsigned char smem_raw[];
  const uint32_t sraw = su32(smem_raw), ring = (sraw + 1023u) & ~1023u;
  const uint32_t full0 = ring + NS * SST, empty0 = full0 + 8 * NS, ebar = empty0 + 8 * NS, zrow = ebar + 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cta = blockIdx.x;
  const uint32_t xby = (uint32_t)(UPS * m * 128);
  float* corr = reinterpret_cast<float*>(smem_raw + (zrow + 128 - sraw));
  const uint32_t zmask = (uint32_t)m >> 31;
  int4* es4 = reinterpret_cast<int4*>(corr + (MT * 16 * CP + 3) / 4 * 4);
  const bool ramp = TS_TMA && (wpre & 2);
#if TS_TMA
  auto wcopy = [&](int st) {
    const uint32_t s0 = ring + (st % NS) * SST, fb = full0 + 8 * (st % NS);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fb), "r"(WBY + xby) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     s0 + XMAX), "l"(wst + ((size_t)st * G::NCTA + cta) * WBY), "r"(WBY), "r"(fb) : "memory");
  };
#endif
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; ++i) {
      mbar_init(full0 + 8 * i, TS_TMA ? 1 : 32);
      mbar_init(empty0 + 8 * i, NW + 1);
    }
    mbar_init(ebar, 1);
#if TS_TMA
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (ramp) {
#pragma unroll 1
      for (int st = 0; st < NS; ++st) {
        wcopy(st);
        if (st == 0) {
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ebar), "r"(ecap * 8) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                           su32(es4)), "l"(esc + (size_t)cta * ecap), "r"(ecap * 8), "r"(ebar) : "memory");
        }
      }
    }
#endif
  }
  if (threadIdx.x < 32) asm volatile("st.shared.u32 [%0], %1;" ::"r"(zrow + 4 * threadIdx.x), "r"(0u) : "memory");
  __syncthreads();
  if (warp == NW) {
#if TS_TMA
    if (lane == 0) {
      asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
      const int npre = wpre ? NS : 0;
      if (!ramp)
        for (int st = 0; st < npre; ++st) wcopy(st);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int st = 0; st < NST; ++st) {
        const int slot = st % NS;
        if (st >= npre) {
          if (st >= NS) mbar_wait(empty0 + 8 * slot, ((st / NS) - 1) & 1);
          wcopy(st);
        }
        asm volatile(
            "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
            "[%5];" ::"r"(ring + slot * SST), "l"(&xmap), "r"(0), "r"(0), "r"(st * UPS), "r"(full0 + 8 * slot)
            : "memory");
      }
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#else
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NS;
      const uint32_t s0 = ring + slot * SST;
      if (st >= NS) mbar_wait(empty0 + 8 * slot, ((st / NS) - 1) & 1);
      const int4* src = reinterpret_cast<const int4*>(wst + ((size_t)st * G::NCTA + cta) * WBY);
      for (int i = lane; i < WBY / 16; i += 32) {
        const int4 v = src[i];
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + XMAX + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z),
                     "r"(v.w) : "memory");
      }
      for (int i = lane; i < UPS * m * 8; i += 32) {
        const int c = i & 7, p = i >> 3, u = p / m, r = p % m;
        const int4 v = *reinterpret_cast<const int4*>(x + (size_t)r * K + (st * UPS + u) * 64 + 8 * c);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + 128 * p + 16 * (c ^ (p & 7))), "r"(v.x),
                     "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      mbar_arrive(full0 + 8 * slot);
    }
#endif
    return;
  }
  constexpr int RP = G::RP;
  float* red = reinterpret_cast<float*>(smem_raw + (ring - sraw));
  if (warp == NW + 1) {
    if (!ramp) {
      const int4* eq = reinterpret_cast<const int4*>(esc + (size_t)cta * ecap);
      for (int i = lane; i < ecap / 2; i += 32) es4[i] = __ldg(eq + i);
    }
    for (int i = lane; i < MT * 16 * CP; i += 32) corr[i] = 0.f;
    if (ramp) mbar_wait(ebar, 0);
    __syncwarp();
    const int2* es = reinterpret_cast<const int2*>(es4);
    int2 e = es[0];
    int ep = 0;
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NS, kend = (st + 1) * UPS * 64;
      mbar_wait(full0 + 8 * slot, (st / NS) & 1);
      const uint32_t s0 = ring + slot * SST;
      uint32_t dep = 0;
      while ((e.x >> 8) < kend) {
        const int2 en = es[++ep];
#ifndef TS_NOESC
        if (lane < m) {
          const int kl = (e.x >> 8) - st * UPS * 64, c = kl & 63, p = (kl >> 6) * m + lane;
          unsigned short xv;
          asm volatile("ld.shared.u16 %0, [%1];"
                       : "=h"(xv) : "r"(s0 + 128 * p + (((c >> 3) ^ (p & 7)) << 4) + 2 * (c & 7)));
          dep ^= xv;
          corr[lane * CP + (e.x & 255)] += __int_as_float(e.y) * __uint_as_float((uint32_t)xv << 16);
        }
#endif
        e = en;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot + (dep & zmask));
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  } else {
  const int wr = warp / WSK, wk = warp % WSK;
  int tok[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) tok[mt] = mt * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int chi = lane >> 4;
  constexpr int NA = TS_NACC;
  float acc[NA][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NA; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
  constexpr int UNR = TS_UNROLL;
#pragma unroll UNR
  for (int st = 0; st < NST; ++st) {
    const int slot = st % NS;
    mbar_wait(full0 + 8 * slot, (st / NS) & 1);
    const uint32_t s0 = ring + slot * SST, wb = s0 + XMAX + warp * (UPW * NT * TU) + lane * 16;
    uint32_t dep = 0;
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int u = wk * UPW + uu;
      uint32_t lw[NT][4], cw[NT][2];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        lds128(lw[nt], wb + (uu * NT + nt) * TU);
        lds64(cw[nt], wb + (uu * NT + nt) * TU + 512 - lane * 8);
        dep ^= lw[nt][0] ^ cw[nt][0];
      }
      uint32_t a[4][MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int p = u * m + tok[mt];
        const uint32_t rb = s0 + 128 * p, sw = (uint32_t)(p & 7);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ldsm4(a[j][mt], tok[mt] < m ? rb + ((((uint32_t)(2 * j + chi)) ^ sw) << 4) : zrow);
          dep ^= a[j][mt][0];
        }
      }
      if (uu == UPW - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot + (dep & zmask));
      }
      uint32_t b[NT][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        dec8(lw[nt][0], lw[nt][1], cw[nt][0], T0, T1, &b[nt][0]);
        dec8(lw[nt][2], lw[nt][3], cw[nt][1], T0, T1, &b[nt][4]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) mma(acc[(uu * 4 + j) % NA][mt][nt], a[j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
    }
  }
#pragma unroll
  for (int c = 1; c < NA; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[0][mt][nt][e] += acc[c][mt][nt][e];
  const int g = lane >> 2, t = lane & 3;
  asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        *reinterpret_cast<float2*>(red + (wk * MT * 16 + mt * 16 + g + 8 * h) * RP + (wr * NT + nt) * 8 + 2 * t) =
            make_float2(acc[0][mt][nt][2 * h], acc[0][mt][nt][2 * h + 1]);
  asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  }
  for (int i = warp > NW ? threadIdx.x - 32 : threadIdx.x; i < m * (R / 8); i += NTHR) {
    const int tk = i / (R / 8), c8 = (i % (R / 8)) * 8;
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = 0.f;
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p0 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8);
      const float4 p1 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8 + 4);
      v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
      v[4] += p1.x; v[5] += p1.y; v[6] += p1.z; v[7] += p1.w;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] += corr[tk * CP + c8 + e];
    uint4 o;
    __nv_bfloat162 q0 = __floats2bfloat162_rn(v[0], v[1]), q1 = __floats2bfloat162_rn(v[2], v[3]),
                   q2 = __floats2bfloat162_rn(v[4], v[5]), q3 = __floats2bfloat162_rn(v[6], v[7]);
    o.x = *reinterpret_cast<uint32_t*>(&q0); o.y = *reinterpret_cast<uint32_t*>(&q1);
    o.z = *reinterpret_cast<uint32_t*>(&q2); o.w = *reinterpret_cast<uint32_t*>(&q3);
    *reinterpret_cast<uint4*>(out + (size_t)tk * N + cta * R + c8) = o;
  }
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int ups) {
  CUtensorMap mp;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)M, (cuuint32_t)ups};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return mp;
}
template <int MT, int NT, int NWR, int WSK, int UPW, int NS, int N, int K>
void launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc, int64_t ecap,
            int64_t t01, int64_t wpre) {
  using G = Geo<MT, NT, NWR, WSK, UPW, NS, N, K>;
  const int m = x.size(0);
  TORCH_CHECK(m >= 1 && m <= 16 * MT && x.size(1) == K && out.size(1) == N && out.size(0) == m, "ts: shapes");
  TORCH_CHECK(W.numel() == (int64_t)N * K * 3 / 2 && esc.numel() == (int64_t)G::NCTA * ecap * 2, "ts: packs");
  auto kern = ts_kernel<MT, NT, NWR, WSK, UPW, NS, N, K>;
  const int smem = G::SMEM + (int)ecap * 8;
  TORCH_CHECK(smem <= (int)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin, "ts: shared memory ", smem,
              " B over the limit");
  static int attr = 0;
  if (attr < smem) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = smem;
  }
  static bool carved = false;
  const bool carve = (wpre & 4) != 0;
  if (carve != carved) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        carve ? (int)cudaSharedmemCarveoutMaxShared : (int)cudaSharedmemCarveoutDefault));
    carved = carve;
  }
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device());
  CUtensorMap xm = {};
  if (major >= 9) xm = make_xmap(x.data_ptr(), m, K, G::UPS);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G::NCTA);
  cfg.blockDim = dim3((G::NW + 2) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr_pdl[1];
  attr_pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr_pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr_pdl;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, reinterpret_cast<const uint8_t*>(W.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                    reinterpret_cast<const int2*>(esc.data_ptr()), (int)ecap, m,
                                    (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32), (int)(wpre & 3)));
}
}
#define TS_CONFIGS(X)                     \
  X(0, 2, 4, 1, 4, 2, 3, 4096, 8192)      \
  X(1, 2, 4, 2, 2, 2, 3, 8192, 4096)      \
  X(2, 2, 3, 1, 8, 1, 4, 2304, 8192)      \
  X(3, 1, 3, 1, 4, 2, 4, 2304, 8192)      \
  X(4, 1, 2, 2, 2, 4, 3, 4096, 8192)      \
  X(5, 1, 4, 2, 2, 2, 3, 8192, 4096)
void ts_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t ecap,
            int64_t t01, int64_t wpre) {
#define TS_CASE(ID, MT, NT, NWR, WSK, UPW, NS, N, K) \
  if (id == ID) return ts_layer::launch<MT, NT, NWR, WSK, UPW, NS, N, K>(x, W, out, esc, ecap, t01, wpre);
  TS_CONFIGS(TS_CASE)
#ifdef TS_EXTRA
  TS_EXTRA(TS_CASE)
#endif
#undef TS_CASE
  TORCH_CHECK(false, "ts_fwd: unknown config ", id);
}
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define TS2_TMA 0
#else
#define TS2_TMA 1
#endif
#ifndef TS2_SHORT
#define TS2_SHORT 0
#endif
namespace ts2_layer {
constexpr int TU = 768;
constexpr int EC = 4;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void lds128(uint32_t (&d)[4], uint32_t a) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a));
}
__device__ __forceinline__ void lds64(uint32_t (&d)[2], uint32_t a) {
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(a));
}
__device__ __forceinline__ uint32_t lds16(uint32_t a) {
  unsigned short v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, uint32_t pred) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\t@p mbarrier.arrive.shared::cta.b64 _, [%0];\n\t}" ::"r"(bar),
               "r"(pred) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if TS2_TMA
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          bar), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void pdl_wait() {
#if TS2_TMA
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if TS2_TMA
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void dec9(uint32_t L0, uint32_t L1, uint32_t C, uint32_t tb, uint32_t* b) {
  const uint32_t h0 = (C & 0x87878787u) + tb, h1 = (__funnelshift_r(C, C, 4) & 0x87878787u) + tb;
  b[0] = prmt(L0, h0, 0x5140u);
  b[1] = prmt(L0, h0, 0x7362u);
  b[2] = prmt(L1, h1, 0x5140u);
  b[3] = prmt(L1, h1, 0x7362u);
}
template <int UU, int NT, int MT, int NACC, int UPW>
__device__ __forceinline__ void unit_math(float (&acc)[NACC][MT][NT][4], const uint32_t (&lw)[UPW][NT][4],
                                          const uint32_t (&cw)[UPW][NT][2], const uint32_t (&a)[UPW][4][MT][4],
                                          uint32_t tb) {
  uint32_t b[NT][8];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    dec9(lw[UU][nt][0], lw[UU][nt][1], cw[UU][nt][0], tb, &b[nt][0]);
    dec9(lw[UU][nt][2], lw[UU][nt][3], cw[UU][nt][1], tb, &b[nt][4]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) mma(acc[(UU * 4 + j) % NACC][mt][nt], a[UU][j][mt], b[nt][2 * j], b[nt][2 * j + 1]);
}
template <int B, int E, int NT, int MT, int NACC, int UPW>
__device__ __forceinline__ void units_math(float (&acc)[NACC][MT][NT][4], const uint32_t (&lw)[UPW][NT][4],
                                           const uint32_t (&cw)[UPW][NT][2], const uint32_t (&a)[UPW][4][MT][4],
                                           uint32_t tb) {
  if constexpr (B < E) {
    unit_math<B>(acc, lw, cw, a, tb);
    units_math<B + 1, E>(acc, lw, cw, a, tb);
  }
}
template <int MT, int XM, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NESC, int PERM>
struct Geo {
  static constexpr int NW = NWR * WSK, R = NWR * NT * 8, UPS = WSK * UPW, NST = K / (64 * UPS), NCTA = N / R;
  static constexpr int WBY = NW * UPW * NT * TU;
  static constexpr int XMAX = UPS * XM * 128;
  static constexpr int FOFF = XMAX + WBY;
  static constexpr int SST = (FOFF + 16 + 1023) / 1024 * 1024;
  static constexpr int RP = R + (40 - R % 32) % 32;
  static constexpr int RED = WSK * MT * 16 * RP * 4;
  static constexpr int CP = R + 1;
  static constexpr int CSZ = (MT * 16 * CP + 3) / 4 * 4;
  static constexpr int HB = PERM ? (R / 4 + 3) / 4 * 16 : 0;
  static constexpr int FIXED = 1024 + NS * SST + 16 + NESC * CSZ * 4;
  static_assert(K % (64 * UPS) == 0 && N % R == 0 && NST >= NS && R <= 256 && K < (1 << 23), "ts2: geometry");
  static_assert(RED <= NS * SST, "ts2: the reduction reuses the ring");
  static_assert(NESC >= 1 && NESC <= 8 && XM >= 8 && XM <= 16 * MT && (XM == 8 ? MT == 1 : XM == 16 * MT), "ts2: shape");
};
template <int MT, int XM, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NACC, int NESC, int OFF, int PERM,
          int NB, int REL>
__global__ void __launch_bounds__((NWR * WSK + 1 + NESC) * 32, NB)
    ts2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wst,
               const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out, const uint8_t* __restrict__ esc,
               int ecap, int m, uint32_t tb) {
  using G = Geo<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NESC, PERM>;
  constexpr int NW = G::NW, R = G::R, UPS = G::UPS, NST = G::NST, WBY = G::WBY, XMAX = G::XMAX, SST = G::SST;
  constexpr int CP = G::CP, CSZ = G::CSZ, RP = G::RP, HB = G::HB, FOFF = G::FOFF;
  constexpr int NTHR = (NW + NESC) * 32;
  static_assert(OFF || NS % NESC == 0, "ts2: a ring slot needs one owner");
  extern __shared__ unsigned char smem_raw[];
  const uint32_t sraw = su32(smem_raw), ring = (sraw + 1023u) & ~1023u;
  const uint32_t ring_end = ring + NS * SST, ebar = ring_end, blob = ebar + 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cta = blockIdx.x;
  const int blobB = HB + NESC * ecap * 8;
  if (threadIdx.x == 0) { CTA_REC(N < 4096 ? 2 : 3, 0); CTA_REC(N < 4096 ? 2 : 3, 1); }
  unsigned char* const blobp = smem_raw + (blob - sraw);
  float* const corr0 = reinterpret_cast<float*>(blobp + blobB);
  const uint32_t xby = (uint32_t)(UPS * m * 128);
  const uint32_t zmask = (uint32_t)m >> 31;
#if TS2_TMA
  constexpr int WBC = (TS2_SHORT && N >= 4096) ? ((WBY * TS2_SHORT / 12) & ~15) : WBY;
  auto wissue = [&](int st, uint32_t s0) {
    const uint32_t fb = s0 + FOFF;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(fb), "r"((uint32_t)WBC + xby) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     s0 + XMAX), "l"(wst + ((size_t)st * G::NCTA + cta) * WBY), "r"(WBC), "r"(fb) : "memory");
  };
  auto xissue = [&](int st, uint32_t s0) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
        "[%5];" ::"r"(s0), "l"(&xmap), "r"(0), "r"(0), "r"(st * UPS), "r"(s0 + FOFF) : "memory");
  };
#endif
  if (threadIdx.x == 0) {
#if TS2_TMA
    asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
#endif
    for (int i = 0; i < NS; ++i) {
      mbar_init(ring + i * SST + FOFF, TS2_TMA ? 1 : 32);
      mbar_init(ring + i * SST + FOFF + 8, OFF ? NW : NW + 1);
    }
    mbar_init(ebar, TS2_TMA ? 1 : 32);
#if TS2_TMA
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    wissue(0, ring);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(ebar), "r"(blobB) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(blob),
                 "l"(esc + (size_t)cta * blobB), "r"(blobB), "r"(ebar) : "memory");
#pragma unroll 1
    for (int st = 1; st < NS; ++st) wissue(st, ring + st * SST);
#endif
  }
  __syncthreads();
  if (warp == NW) {
#if TS2_TMA
    if (lane == 0) {
      pdl_wait();
      CTA_REC(N < 4096 ? 2 : 3, 2);
#pragma unroll 1
      for (int st = 0; st < NS; ++st) xissue(st, ring + st * SST);
      uint32_t s0 = ring, ph = 0;
#pragma unroll 1
      for (int st = NS; st < NST; ++st) {
        mbar_wait(s0 + FOFF + 8, ph);
        wissue(st, s0);
        xissue(st, s0);
        s0 += SST;
        if (s0 == ring_end) s0 = ring, ph ^= 1;
      }
      pdl_trigger();
    }
#else
    {
      const int4* src = reinterpret_cast<const int4*>(esc + (size_t)cta * blobB);
      for (int i = lane; i < blobB / 16; i += 32) {
        const int4 v = src[i];
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(blob + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z),
                     "r"(v.w) : "memory");
      }
      mbar_arrive(ebar);
    }
    for (int st = 0; st < NST; ++st) {
      const int slot = st % NS;
      const uint32_t s0 = ring + slot * SST;
      if (st >= NS) mbar_wait(s0 + FOFF + 8, ((st / NS) - 1) & 1);
      const int4* src = reinterpret_cast<const int4*>(wst + ((size_t)st * G::NCTA + cta) * WBY);
      for (int i = lane; i < WBY / 16; i += 32) {
        const int4 v = src[i];
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + XMAX + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z),
                     "r"(v.w) : "memory");
      }
      for (int i = lane; i < UPS * m * 8; i += 32) {
        const int c = i & 7, p = i >> 3, u = p / m, r = p % m;
        const int4 v = *reinterpret_cast<const int4*>(x + (size_t)r * K + (st * UPS + u) * 64 + 8 * c);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(s0 + 128 * p + 16 * (c ^ (p & 7))), "r"(v.x),
                     "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      mbar_arrive(s0 + FOFF);
    }
#endif
    return;
  }
  float* const red = reinterpret_cast<float*>(smem_raw + (ring - sraw));
  if (warp > NW) {
    const int ow = warp - NW - 1;
    float* const corr = corr0 + ow * CSZ;
    for (int i = lane; i < m * CP; i += 32) corr[i] = 0.f;
    mbar_wait(ebar, 0);
    __syncwarp();
    const int2* const es = reinterpret_cast<const int2*>(blobp + HB) + (size_t)ow * ecap;
    if (OFF) {
      pdl_wait();
      if (lane < m) {
        const unsigned short* const xr = reinterpret_cast<const unsigned short*>(x) + (size_t)lane * K;
        constexpr int EB = OFF == 1 ? 8 : OFF > 1 ? OFF : 1;
#pragma unroll 1
        for (int i = 0;; i += EB) {
          int2 e[EB];
          unsigned short xv[EB];
#pragma unroll
          for (int j = 0; j < EB; ++j) {
            e[j] = es[i + j];
            const int k = e[j].x >> 8;
            xv[j] = k < K ? __ldcg(xr + k) : (unsigned short)0;
          }
          bool more = true;
#pragma unroll
          for (int j = 0; j < EB; ++j) {
            if ((e[j].x >> 8) < K)
              corr[lane * CP + (e[j].x & 255)] += __int_as_float(e[j].y) * __uint_as_float((uint32_t)xv[j] << 16);
            else
              more = false;
          }
          if (!more) break;
        }
      }
    } else {
      int ep = 0;
      uint32_t sl = ow, ph = 0;
      for (int st = ow; st < NST; st += NESC) {
        const uint32_t s0 = ring + sl * SST;
        mbar_wait(s0 + FOFF, ph);
        const int kbeg = st * UPS * 64, kend = kbeg + UPS * 64;
        uint32_t dep = 0;
        while (true) {
          int2 e[EC];
          uint32_t xv[EC];
          int cnt = 0;
#pragma unroll
          for (int j = 0; j < EC; ++j) e[j] = es[ep + j];
#pragma unroll
          for (int j = 0; j < EC; ++j) {
            xv[j] = 0;
            if ((e[j].x >> 8) < kend) {
              ++cnt;
              if (lane < m) {
                const int kl = (e[j].x >> 8) - kbeg, c = kl & 63, p = (kl >> 6) * m + lane;
                xv[j] = lds16(s0 + 128 * p + ((((uint32_t)c >> 3) ^ (uint32_t)(p & 7)) << 4) + 2 * (c & 7));
                dep ^= xv[j];
              }
            }
          }
          if (cnt < EC) {
            mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane == 0);
          }
          if (lane < m) {
#pragma unroll
            for (int j = 0; j < EC; ++j)
              if (j < cnt)
                corr[lane * CP + (e[j].x & 255)] += __int_as_float(e[j].y) * __uint_as_float(xv[j] << 16);
          }
          ep += cnt;
          if (cnt < EC) break;
        }
        sl += NESC;
        if (sl >= NS) sl -= NS, ph ^= 1;
      }
    }
    __syncwarp();
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  } else {
    const int wr = warp / WSK, wk = warp % WSK;
    uint32_t xb[UPW];
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int tok = XM >= 16 ? (lane & 7) + 8 * ((lane >> 3) & 1) : (lane & 7);
      const int p = (wk * UPW + uu) * m + tok;
      xb[uu] = 128u * p + ((uint32_t)((lane >> 4) ^ (p & 7)) << 4);
    }
    uint32_t wo = XMAX + warp * (UPW * NT * TU) + lane * 16;
    uint32_t wc = XMAX + warp * (UPW * NT * TU) + 512 + lane * 8;
    uint32_t lane0 = lane == 0;
    uint32_t ringc = ring, ringe = ring_end;
    asm volatile("" : "+r"(wo), "+r"(wc), "+r"(lane0), "+r"(ringc), "+r"(ringe));
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) asm volatile("" : "+r"(xb[uu]));
    float acc[NACC][MT][NT][4];
#pragma unroll
    for (int c = 0; c < NACC; ++c)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
    uint32_t s0 = ringc, ph = 0;
    for (int st = 0; st < NST; ++st) {
      mbar_wait(s0 + FOFF, ph);
      uint32_t lw[UPW][NT][4], cw[UPW][NT][2], a[UPW][4][MT][4];
      uint32_t dep = 0;
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          lds128(lw[uu][nt], s0 + wo + (uu * NT + nt) * TU);
          lds64(cw[uu][nt], s0 + wc + (uu * NT + nt) * TU);
        }
        const uint32_t base = s0 + xb[uu];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) ldsm4(a[uu][j][mt], (base ^ (uint32_t)(j << 5)) + mt * 2048);
      }
#pragma unroll
      for (int uu = 0; uu < UPW; ++uu) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) dep ^= lw[uu][nt][0] ^ cw[uu][nt][0];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) dep ^= a[uu][j][mt][0];
      }
      if constexpr (REL == 0) {
        mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane0);
        if (__builtin_expect(zmask == 0, 1)) units_math<0, UPW>(acc, lw, cw, a, tb);
      } else if constexpr (REL == 1) {
        units_math<0, UPW>(acc, lw, cw, a, tb);
        mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane0);
      } else {
        units_math<0, UPW - 1>(acc, lw, cw, a, tb);
        mbar_arrive_if(s0 + FOFF + 8 + (dep & zmask), lane0);
        if (__builtin_expect(zmask == 0, 1)) units_math<UPW - 1, UPW>(acc, lw, cw, a, tb);
      }
      s0 += SST;
      if (s0 == ringe) s0 = ringc, ph ^= 1;
    }
#pragma unroll
    for (int c = 1; c < NACC; ++c)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[0][mt][nt][e] += acc[c][mt][nt][e];
    const int g = lane >> 2, t = lane & 3;
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          *reinterpret_cast<float2*>(red + (wk * MT * 16 + mt * 16 + g + 8 * h) * RP + (wr * NT + nt) * 8 + 2 * t) =
              make_float2(acc[0][mt][nt][2 * h], acc[0][mt][nt][2 * h + 1]);
    asm volatile("bar.sync 1, %0;" ::"n"(NTHR) : "memory");
  }
  const int tid2 = warp > NW ? (int)threadIdx.x - 32 : (int)threadIdx.x;
  if (PERM) {
    const int* const rmap = reinterpret_cast<const int*>(blobp);
#pragma unroll 1
    for (int i = tid2; i < m * (R / 4); i += NTHR) {
      const int tk = i / (R / 4), gi = i % (R / 4);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < WSK; ++w) {
        const float4 p = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + gi * 4);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
#pragma unroll
      for (int w = 0; w < NESC; ++w) {
        const float* cs = corr0 + w * CSZ + tk * CP + gi * 4;
        v.x += cs[0]; v.y += cs[1]; v.z += cs[2]; v.w += cs[3];
      }
      __nv_bfloat162 q0 = __floats2bfloat162_rn(v.x, v.y), q1 = __floats2bfloat162_rn(v.z, v.w);
      uint2 o;
      o.x = *reinterpret_cast<uint32_t*>(&q0);
      o.y = *reinterpret_cast<uint32_t*>(&q1);
      *reinterpret_cast<uint2*>(out + (size_t)tk * N + rmap[gi] * 4) = o;
    }
  } else {
#pragma unroll 1
    for (int i = tid2; i < m * (R / 8); i += NTHR) {
      const int tk = i / (R / 8), c8 = (i % (R / 8)) * 8;
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; ++w) {
        const float4 p0 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8);
        const float4 p1 = *reinterpret_cast<const float4*>(red + (w * MT * 16 + tk) * RP + c8 + 4);
        v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
        v[4] += p1.x; v[5] += p1.y; v[6] += p1.z; v[7] += p1.w;
      }
#pragma unroll
      for (int w = 0; w < NESC; ++w)
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] += corr0[w * CSZ + tk * CP + c8 + e];
      uint4 o;
      __nv_bfloat162 q0 = __floats2bfloat162_rn(v[0], v[1]), q1 = __floats2bfloat162_rn(v[2], v[3]),
                     q2 = __floats2bfloat162_rn(v[4], v[5]), q3 = __floats2bfloat162_rn(v[6], v[7]);
      o.x = *reinterpret_cast<uint32_t*>(&q0); o.y = *reinterpret_cast<uint32_t*>(&q1);
      o.z = *reinterpret_cast<uint32_t*>(&q2); o.w = *reinterpret_cast<uint32_t*>(&q3);
      *reinterpret_cast<uint4*>(out + (size_t)tk * N + cta * R + c8) = o;
    }
  }
  CTA_REC_MAX(N < 4096 ? 2 : 3, 3);
}
PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
CUtensorMap make_xmap(const void* ptr, int M, int K, int ups, bool wide) {
  CUtensorMap mp;
  const cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)K / 64};
  const cuuint64_t strides[2] = {(cuuint64_t)K * 2, 128};
  const cuuint32_t box[3] = {64, (cuuint32_t)M, (cuuint32_t)ups};
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            wide ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return mp;
}
template <int MT, int XM, int NT, int NWR, int WSK, int UPW, int NS, int N, int K, int NACC, int NESC, int OFF, int PERM,
          int NB, int REL, int XP>
void launch(const torch::Tensor& x, const torch::Tensor& W, torch::Tensor& out, const torch::Tensor& esc, int64_t ecap,
            int64_t tb) {
  using G = Geo<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NESC, PERM>;
  const int m = x.size(0);
  const int64_t blobB = G::HB + (int64_t)NESC * ecap * 8;
  TORCH_CHECK(m >= 1 && m <= XM && x.size(1) == K && out.size(1) == N && out.size(0) == m, "ts2: shapes");
  TORCH_CHECK(W.numel() == (int64_t)N * K * 3 / 2 && (int64_t)esc.nbytes() == (int64_t)G::NCTA * blobB && ecap % 8 == 0, "ts2: packs");
  auto kern = ts2_kernel<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL>;
  const int smem = G::FIXED + (int)blobB;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, x.get_device());
  CUtensorMap xm = {};
  if (major >= 9) xm = make_xmap(x.data_ptr(), m, K, G::UPS, XP != 0);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G::NCTA);
  cfg.blockDim = dim3((G::NW + 1 + NESC) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr_pdl[1];
  attr_pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr_pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr_pdl;
  cfg.numAttrs = major >= 9 ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, xm, reinterpret_cast<const uint8_t*>(W.data_ptr()),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                    reinterpret_cast<const uint8_t*>(esc.data_ptr()), (int)ecap, m, (uint32_t)tb));
}
}
#define TS2_CONFIGS(X)                                               \
  X(0, 1, 8, 3, 1, 4, 2, 5, 2304, 8192, 2, 4, 1, 1, 1, 0, 0)               \
  X(10, 1, 8, 3, 1, 4, 2, 3, 2304, 8192, 2, 4, 1, 1, 1, 0, 0)              \
  X(11, 1, 16, 3, 1, 4, 2, 2, 2304, 8192, 2, 2, 0, 1, 1, 0, 0)             \
  X(12, 2, 32, 3, 1, 4, 2, 1, 2304, 8192, 1, 1, 0, 1, 1, 0, 0)             \
  X(40, 2, 32, 3, 1, 4, 2, 4, 2304, 8192, 1, 4, 0, 1, 1, 1, 0)             \
  X(43, 1, 16, 3, 1, 4, 2, 5, 2304, 8192, 2, 5, 0, 1, 1, 2, 0)             \
  X(66, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 4, 1, 1, 1, 1, 0)               \
  X(167, 2, 32, 2, 2, 2, 2, 5, 4096, 8192, 2, 5, 0, 0, 1, 1, 0)              \
  X(202, 1, 16, 4, 1, 4, 1, 4, 8192, 4096, 2, 4, 0, 1, 1, 1, 0)             \
  X(203, 1, 8, 3, 1, 4, 2, 4, 2304, 8192, 2, 2, 2, 1, 1, 1, 0)              \
  X(204, 1, 16, 3, 1, 4, 2, 4, 2304, 8192, 1, 2, 2, 1, 1, 1, 0)             \
  X(213, 1, 8, 2, 1, 4, 2, 4, 4096, 8192, 2, 2, 2, 1, 1, 1, 0)              \
  X(13, 1, 8, 3, 1, 4, 2, 3, 2304, 8192, 2, 2, 2, 1, 1, 0, 0)               \
  X(14, 1, 16, 3, 1, 4, 2, 2, 2304, 8192, 1, 2, 2, 1, 1, 0, 0)
int64_t ts2_smem(int64_t id, int64_t ecap) {
#define TS2_CASE(ID, MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL, XP)                              \
  if (id == ID) {                                                                                                   \
    using G = ts2_layer::Geo<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NESC, PERM>;                                      \
    return (int64_t)G::FIXED + G::HB + (int64_t)NESC * ecap * 8;                                                    \
  }
  TS2_CONFIGS(TS2_CASE)
#undef TS2_CASE
  return 1 << 30;
}
void ts2_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t ecap,
             int64_t tb) {
#define TS2_CASE(ID, MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL, XP) \
  if (id == ID) return ts2_layer::launch<MT, XM, NT, NWR, WSK, UPW, NS, N, K, NACC, NESC, OFF, PERM, NB, REL, XP>(x, W, out, esc, ecap, tb);
  TS2_CONFIGS(TS2_CASE)
#undef TS2_CASE
  TORCH_CHECK(false, "ts2_fwd: unknown config ", id);
}
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
namespace w12rs_ns {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define W12RS_DEVICE_OK 0
#else
#define W12RS_DEVICE_OK 1
#endif
#ifndef OKC_W12RS_CUR
#define OKC_W12RS_CUR 1
#endif
constexpr int UB = 6144, XB = 16384, ST = UB + XB, NCT = 256;
constexpr int ESC_CAP = 32;
constexpr int ESC_LANE = 4;
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
#if W12RS_DEVICE_OK
__device__ __forceinline__ void init_a(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void wait_a(uint32_t a, uint32_t ph) {
  asm volatile("{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}"
               ::"r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void expect_a(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void arrive_a(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void bulk_a(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d_a(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
__device__ __forceinline__ void arrive_remote(uint32_t a) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(a) : "memory");
}
__device__ __forceinline__ void st_async(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int ID, int N>
__device__ __forceinline__ void bar_sync_n() {
  asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(N) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
__device__ __forceinline__ void dec9(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hlo = (C & 0x87878787u) + Tb, hhi = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hlo, 0x5140u);
  a[1] = prmt(L0, hlo, 0x7362u);
  a[2] = prmt(L1, hhi, 0x5140u);
  a[3] = prmt(L1, hhi, 0x7362u);
}
__device__ __forceinline__ void patch(uint32_t* A, uint32_t e, bool h) {
  const uint32_t r = h ? (e >> 8) & 15u : 16u, xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (r == (uint32_t)i) A[i] ^= xr;
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void stmatrix_x2_t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(addr), "r"(r0), "r"(r1)
               : "memory");
}
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_rs64(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
template <bool NOESC>
__device__ __forceinline__ void dec_esc(const uint4& w0, const uint4& w1, const uint4& w2, uint32_t tb, int j, uint32_t& q0,
                                        uint32_t& q1, uint32_t& q2, uint32_t& q3, uint32_t* a) {
  uint32_t H[8];
  H[0] = (w2.x & 0x87878787u) + tb; H[1] = (__funnelshift_r(w2.x, w2.x, 4) & 0x87878787u) + tb;
  H[2] = (w2.y & 0x87878787u) + tb; H[3] = (__funnelshift_r(w2.y, w2.y, 4) & 0x87878787u) + tb;
  H[4] = (w2.z & 0x87878787u) + tb; H[5] = (__funnelshift_r(w2.z, w2.z, 4) & 0x87878787u) + tb;
  H[6] = (w2.w & 0x87878787u) + tb; H[7] = (__funnelshift_r(w2.w, w2.w, 4) & 0x87878787u) + tb;
  if constexpr (!NOESC) {
    while ((q0 >> 18) == (uint32_t)j) {
      const uint32_t r = (q0 >> 8) & 15u, xr = (q0 & 0x7Fu) << (16 * (r & 1u) + 8 * ((q0 >> 7) & 1u)), ri = r >> 1;
      asm volatile(
          "{\n\t.reg .pred p;\n\t"
          "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\tsetp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
          "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\tsetp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
          "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\tsetp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
          "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\tsetp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
          : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
          : "r"(ri), "r"(xr));
      q0 = q1; q1 = q2; q2 = q3; q3 = ~0u;
    }
  }
  a[0] = prmt(w0.x, H[0], 0x5140u); a[1] = prmt(w0.x, H[0], 0x7362u);
  a[2] = prmt(w0.y, H[1], 0x5140u); a[3] = prmt(w0.y, H[1], 0x7362u);
  a[4] = prmt(w0.z, H[2], 0x5140u); a[5] = prmt(w0.z, H[2], 0x7362u);
  a[6] = prmt(w0.w, H[3], 0x5140u); a[7] = prmt(w0.w, H[3], 0x7362u);
  a[8] = prmt(w1.x, H[4], 0x5140u); a[9] = prmt(w1.x, H[4], 0x7362u);
  a[10] = prmt(w1.y, H[5], 0x5140u); a[11] = prmt(w1.y, H[5], 0x7362u);
  a[12] = prmt(w1.z, H[6], 0x5140u); a[13] = prmt(w1.z, H[6], 0x7362u);
  a[14] = prmt(w1.w, H[7], 0x5140u); a[15] = prmt(w1.w, H[7], 0x7362u);
}
#endif
template <int SW, int VAR, int CL = 1, bool PDL = false>
__global__ void __launch_bounds__(NCT + 32, 1) w12_kernel(const __grid_constant__ CUtensorMap tmx,
                                                          const unsigned char* __restrict__ units,
                                                          const uint32_t* __restrict__ esc,
                                                          __nv_bfloat16* __restrict__ out, int M, int N, int nk, int S,
                                                          uint32_t tb) {
#if W12RS_DEVICE_OK
  constexpr bool NOEPI = VAR & 1, NOESC = VAR & 2, NOX = VAR & 8, XHALF = VAR & 4, XNONE = VAR & 16, NOW = VAR & 128,
                 TRACE = VAR & 512, CUR = VAR & 2048;
  static_assert(SW % 2 == 0 && SW >= 6, "two warpgroups splitting K: slot parity = k-block parity = warpgroup");
  static_assert(CL == 1 || (CL == 2 && !NOX), "CL 2: the K slices of a feature tile as a cluster pair");
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  unsigned long long* tr = TRACE ? reinterpret_cast<unsigned long long*>(out + (size_t)M * N) + blockIdx.x * 16 : nullptr;
  auto gtime = []() { unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; };
  if constexpr (TRACE)
    if (threadIdx.x == 0) { tr[0] = gtime(); tr[1] = clock64(); }
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(ring + (size_t)SW * ST);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x, c = blockIdx.x, ft = c / S, sp = c % S;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty), rx0 = e0 + 8 * SW;
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), 1); }
    if constexpr (CL == 2)
      for (int i = 0; i < 4; ++i) init_a(rx0 + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (CL == 2) { expect_a(rx0 + 16, 8192); expect_a(rx0 + 24, 8192); }
  }
  __syncthreads();
  if constexpr (CL == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (tid == NCT) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = units + (size_t)c * nk * UB;
    int s = 0, k0 = sp * nk * 64;
    uint32_t ph = 1;
    int i0 = 0;
    if constexpr (PDL) {
      static_assert(!NOW && !XNONE && !XHALF, "PDL: production loads only");
      for (int i = 0; i < SW; ++i) {
        expect_a(f0 + 8 * i, ST);
        bulk_a(r0 + i * ST, src + (size_t)i * UB, UB, f0 + 8 * i);
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      for (int i = 0; i < SW; ++i) {
        tma2d_a(r0 + i * ST + UB, &tmx, k0 + 64 * i, 0, f0 + 8 * i);
        tma2d_a(r0 + i * ST + UB + 8192, &tmx, k0 + 64 * i, M - 64, f0 + 8 * i);
      }
      i0 = SW;
      src += (size_t)SW * UB;
      k0 += 64 * SW;
      ph = 0;
    }
    for (int i = i0; i < nk; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * ST;
      if constexpr (NOW && XNONE) arrive_a(fb);
      else expect_a(fb, ST - (NOW ? UB : 0) - (XNONE ? XB : XHALF ? 8192 : 0));
      if constexpr (!NOW) bulk_a(st, src, UB, fb);
      if constexpr (!XNONE) tma2d_a(st + UB, &tmx, k0, 0, fb);
      if constexpr (!XHALF && !XNONE) tma2d_a(st + UB + 8192, &tmx, k0, M - 64, fb);
      src += UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
      if constexpr (TRACE)
        if (i == 0) tr[2] = gtime();
    }
    if constexpr (TRACE) tr[3] = gtime();
    return;
  }
  if (tid > NCT) return;
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  float acc[64];
#pragma unroll
  for (int j = 0; j < 64; ++j) acc[j] = 0.f;
  uint32_t A[2][16];
  const uint32_t wo = warp * 1536 + lane * 16;
  static_assert(ESC_LANE == 4, "the queue is q0..q3");
  uint32_t q0 = ~0u, q1 = ~0u, q2 = ~0u, q3 = ~0u;
  if constexpr (!NOESC) {
    const uint32_t my_e = __ldg(esc + ((size_t)(c * 2 + g) * 4 + warp) * ESC_CAP + lane);
#pragma unroll
    for (int i = ESC_CAP - 1; i >= 0; --i) {
      const uint32_t v = __shfl_sync(0xffffffffu, my_e, i);
      if (v != ~0u && ((v >> 13) & 31u) == (uint32_t)lane) { q3 = q2; q2 = q1; q1 = q0; q0 = v; }
    }
  }
  if constexpr (CL == 2) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  const int jsig = (nk - SW) / 2 + 1;
  int s = g, sprev = -1, j = 0;
  uint32_t ph = 0;
  long long tclk = 0;
  if constexpr (TRACE)
    if (t == 0) { tr[4 + 5 * g] = gtime(); tclk = clock64(); }
  auto step = [&](uint32_t(&a)[16]) {
    wait_a(f0 + 8 * s, ph);
    if constexpr (TRACE)
      if (j == 0 && t == 0) tr[5 + 5 * g] = gtime();
    const uint32_t st = r0 + s * ST;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    if constexpr (CUR) {
      dec_esc<NOESC>(w0, w1, w2, tb, j, q0, q1, q2, q3, a);
    } else {
    dec9(w0.x, w0.y, w2.x, tb, a + 0);
    dec9(w0.z, w0.w, w2.y, tb, a + 4);
    dec9(w1.x, w1.y, w2.z, tb, a + 8);
    dec9(w1.z, w1.w, w2.w, tb, a + 12);
    if constexpr (!NOESC) {
      bool h = (q0 >> 18) == (uint32_t)j;
      while (__any_sync(0xffffffffu, h)) {
        patch(a, q0, h);
        if (h) { q0 = q1; q1 = q2; q2 = q3; q3 = ~0u; }
        h = (q0 >> 18) == (uint32_t)j;
      }
    }
    }
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs(acc, a + 4 * q, make_desc(st + UB + q * 32));
    wg_commit();
    wg_wait<1>();
    if (sprev >= 0 && t == 0) arrive_a(e0 + 8 * sprev);
    if constexpr (CL == 2 && !NOEPI)
      if (j == jsig && t == 0) arrive_remote(mapa_u32(rx0 + 8 * g, 1 - sp));
    sprev = s;
    ++j;
    s += 2;
    if (s >= SW) { s -= SW; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i < nk / 2; i += 2) {
    step(A[0]);
    step(A[1]);
  }
  wg_wait<0>();
  if constexpr (TRACE)
    if (t == 0) { tr[6 + 5 * g] = gtime(); tr[8 + 5 * g] = clock64() - tclk; }
  if constexpr (NOEPI) {
    float q = 0.f;
#pragma unroll
    for (int j2 = 0; j2 < 64; ++j2) q += acc[j2];
    if (q == 1.2345e-30f) out[0] = __float2bfloat16_rn(q);
    if constexpr (TRACE)
      if (t == 0) tr[7 + 5 * g] = gtime();
    return;
  }
  const uint32_t tile = r0 + (2 + g) * ST;
  const uint32_t row = tile + (lane & 7) * 144 + ((lane >> 3) & 1) * 16 + warp * 32;
  auto finish = [&](auto own_c, auto qq_c) {
    constexpr int own = decltype(own_c)::value;
    if constexpr (!NOX) {
      constexpr int send = 32 - own;
      float4* xs = reinterpret_cast<float4*>(ring + (size_t)g * ST) + t;
      const float4* xr = reinterpret_cast<const float4*>(ring + (size_t)(1 - g) * ST) + t;
#pragma unroll
      for (int q = 0; q < 8; ++q)
        xs[q * 128] = make_float4(acc[send + 4 * q], acc[send + 4 * q + 1], acc[send + 4 * q + 2], acc[send + 4 * q + 3]);
      bar_sync_n<1, NCT>();
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float4 v = xr[q * 128];
        acc[own + 4 * q] += v.x; acc[own + 4 * q + 1] += v.y; acc[own + 4 * q + 2] += v.z; acc[own + 4 * q + 3] += v.w;
      }
    }
    if constexpr (CL == 2) {
      constexpr int qq = decltype(qq_c)::value, qs = own + 16 * (1 - qq), qo = own + 16 * qq;
      const uint32_t rs = r0 + ((nk - SW + g) % SW) * ST;
      wait_a(rx0 + 8 * g, 0);
      const uint32_t dst = mapa_u32(rs, 1 - sp) + t * 16, bar = mapa_u32(rx0 + 16 + 8 * g, 1 - sp);
#pragma unroll
      for (int q = 0; q < 4; ++q)
        st_async(dst + q * 2048, make_float4(acc[qs + 4 * q], acc[qs + 4 * q + 1], acc[qs + 4 * q + 2], acc[qs + 4 * q + 3]),
                 bar);
      wait_a(rx0 + 16 + 8 * g, 0);
      const float4* rv = reinterpret_cast<const float4*>(ring + (size_t)((nk - SW + g) % SW) * ST) + t;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 v = rv[q * 128];
        acc[qo + 4 * q] += v.x; acc[qo + 4 * q + 1] += v.y; acc[qo + 4 * q + 2] += v.z; acc[qo + 4 * q + 3] += v.w;
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
        stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[qo + 4 * q], acc[qo + 4 * q + 1]),
                      pack_bf16x2(acc[qo + 4 * q + 2], acc[qo + 4 * q + 3]));
    } else {
#pragma unroll
      for (int q = 0; q < 8; ++q)
        stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[own + 4 * q], acc[own + 4 * q + 1]),
                      pack_bf16x2(acc[own + 4 * q + 2], acc[own + 4 * q + 3]));
    }
  };
  using I0 = std::integral_constant<int, 0>;
  using I1 = std::integral_constant<int, 1>;
  using I32 = std::integral_constant<int, 32>;
  if (g == 0) {
    if (CL == 2 && sp == 1) finish(I0{}, I1{});
    else finish(I0{}, I0{});
    bar_sync_n<2, 128>();
  } else {
    if (CL == 2 && sp == 1) finish(I32{}, I1{});
    else finish(I32{}, I0{});
    bar_sync_n<3, 128>();
  }
  const int sh = 128 - M, c0 = 64 * g + (CL == 2 ? 32 * sp : 0);
#pragma unroll
  for (int r = 0; r < 4 / CL; ++r) {
    const int p = t + r * 128, cc = c0 + (p >> 3), tk = cc >= 64 ? cc - sh : cc;
    const uint4 v = lds128(tile + (p >> 3) * 144 + (p & 7) * 16);
    if (g == 0 || tk >= 64) *reinterpret_cast<uint4*>(out + (size_t)tk * N + ft * 64 + ((p & 7) << 3)) = v;
  }
  if constexpr (TRACE)
    if (t == 0) tr[7 + 5 * g] = gtime();
#else
  __trap();
#endif
}
__device__ __forceinline__ void wgmma_rs32(float* d, const uint32_t* a, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
constexpr int XB32 = 4096, ST32 = UB + XB32;
template <int SW, int VAR>
__global__ void __launch_bounds__(NCT + 32, 1) w12s_kernel(const __grid_constant__ CUtensorMap tmx,
                                                           const unsigned char* __restrict__ units,
                                                           const uint32_t* __restrict__ esc,
                                                           __nv_bfloat16* __restrict__ out, int M, int N, int nk,
                                                           uint32_t tb) {
#if W12RS_DEVICE_OK
  constexpr bool NOEPI = VAR & 1, NOESC = VAR & 2, CUR = VAR & 2048;
  static_assert(SW % 2 == 0 && SW >= 4, "two warpgroups splitting K; the epilogue stages through slots 0..3");
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(ring + (size_t)SW * ST32);
  uint64_t* empty = full + SW;
  const int tid = threadIdx.x, c = blockIdx.x;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty);
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == NCT) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = units + (size_t)c * nk * UB;
    int s = 0, k0 = 0, i0 = 0;
    uint32_t ph = 1;
    for (int i = 0; i < SW; ++i) {
      expect_a(f0 + 8 * i, ST32);
      bulk_a(r0 + i * ST32, src + (size_t)i * UB, UB, f0 + 8 * i);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    for (int i = 0; i < SW; ++i) tma2d_a(r0 + i * ST32 + UB, &tmx, 64 * i, 0, f0 + 8 * i);
    i0 = SW;
    src += (size_t)SW * UB;
    k0 = 64 * SW;
    ph = 0;
    for (int i = i0; i < nk; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * ST32;
      expect_a(fb, ST32);
      bulk_a(st, src, UB, fb);
      tma2d_a(st + UB, &tmx, k0, 0, fb);
      src += UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
    }
    return;
  }
  if (tid > NCT) return;
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  float acc[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) acc[j] = 0.f;
  uint32_t A[2][16];
  const uint32_t wo = warp * 1536 + lane * 16;
  uint32_t q0 = ~0u, q1 = ~0u, q2 = ~0u, q3 = ~0u;
  if constexpr (!NOESC) {
    const uint4 qe = __ldg(reinterpret_cast<const uint4*>(esc) + ((size_t)(c * 2 + g) * 4 + warp) * 32 + lane);
    q0 = qe.x; q1 = qe.y; q2 = qe.z; q3 = qe.w;
  }
  int s = g, sprev = -1, j = 0;
  uint32_t ph = 0;
  auto step = [&](uint32_t(&a)[16]) {
    wait_a(f0 + 8 * s, ph);
    const uint32_t st = r0 + s * ST32;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    if constexpr (CUR) {
      dec_esc<NOESC>(w0, w1, w2, tb, j, q0, q1, q2, q3, a);
    } else {
    dec9(w0.x, w0.y, w2.x, tb, a + 0);
    dec9(w0.z, w0.w, w2.y, tb, a + 4);
    dec9(w1.x, w1.y, w2.z, tb, a + 8);
    dec9(w1.z, w1.w, w2.w, tb, a + 12);
    if constexpr (!NOESC) {
      bool h = (q0 >> 18) == (uint32_t)j;
      while (__any_sync(0xffffffffu, h)) {
        patch(a, q0, h);
        if (h) { q0 = q1; q1 = q2; q2 = q3; q3 = ~0u; }
        h = (q0 >> 18) == (uint32_t)j;
      }
    }
    }
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) wgmma_rs32(acc, a + 4 * q, make_desc(st + UB + q * 32));
    wg_commit();
    wg_wait<1>();
    if (sprev >= 0 && t == 0) arrive_a(e0 + 8 * sprev);
    sprev = s;
    ++j;
    s += 2;
    if (s >= SW) { s -= SW; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i < nk / 2; i += 2) {
    step(A[0]);
    step(A[1]);
  }
  wg_wait<0>();
  if constexpr (NOEPI) {
    float q = 0.f;
#pragma unroll
    for (int j2 = 0; j2 < 16; ++j2) q += acc[j2];
    if (q == 1.2345e-30f) out[0] = __float2bfloat16_rn(q);
    return;
  }
  const uint32_t tile = r0 + (2 + g) * ST32;
  const uint32_t row = tile + (lane & 7) * 144 + ((lane >> 3) & 1) * 16 + warp * 32;
  auto finish = [&](auto own_c) {
    constexpr int own = decltype(own_c)::value, send = 8 - own;
    float4* xs = reinterpret_cast<float4*>(ring + (size_t)g * ST32) + t;
    const float4* xr = reinterpret_cast<const float4*>(ring + (size_t)(1 - g) * ST32) + t;
#pragma unroll
    for (int q = 0; q < 2; ++q)
      xs[q * 128] = make_float4(acc[send + 4 * q], acc[send + 4 * q + 1], acc[send + 4 * q + 2], acc[send + 4 * q + 3]);
    bar_sync_n<1, NCT>();
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const float4 v = xr[q * 128];
      acc[own + 4 * q] += v.x; acc[own + 4 * q + 1] += v.y; acc[own + 4 * q + 2] += v.z; acc[own + 4 * q + 3] += v.w;
    }
#pragma unroll
    for (int q = 0; q < 2; ++q)
      stmatrix_x2_t(row + q * 8 * 144, pack_bf16x2(acc[own + 4 * q], acc[own + 4 * q + 1]),
                    pack_bf16x2(acc[own + 4 * q + 2], acc[own + 4 * q + 3]));
  };
  if (g == 0) {
    finish(std::integral_constant<int, 0>{});
    bar_sync_n<2, 128>();
  } else {
    finish(std::integral_constant<int, 8>{});
    bar_sync_n<3, 128>();
  }
  const int tk = 16 * g + (t >> 3);
  const uint4 v = lds128(tile + (t >> 3) * 144 + (t & 7) * 16);
  if (tk < M) *reinterpret_cast<uint4*>(out + (size_t)tk * N + c * 64 + ((t & 7) << 3)) = v;
#else
  __trap();
#endif
}
template <int SW, int SS, int NT>
__global__ void __launch_bounds__(NCT + 64, 1) w12q_kernel(const __grid_constant__ CUtensorMap tmx,
                                                           const __grid_constant__ CUtensorMap tmo,
                                                           const unsigned char* __restrict__ units,
                                                           const uint32_t* __restrict__ esc,
                                                           __nv_bfloat16* __restrict__ out,
                                                           unsigned long long* __restrict__ cnt, int M, int N, int nk,
                                                           uint32_t tb) {
#if W12RS_DEVICE_OK
  constexpr int STR = 2 * UB + NT * 128, SLAB = NT * 128;
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  const int tid = threadIdx.x, c = blockIdx.x, ft = c / SS, sp = c % SS;
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(ring + (size_t)SW * STR);
  uint64_t* empty = full + SW;
  unsigned* flag = reinterpret_cast<unsigned*>(empty + SW);
  const int kb0 = sp * nk / SS, nkc = (sp + 1) * nk / SS - kb0;
  const uint32_t r0 = su32(ring), f0 = su32(full), e0 = su32(empty), fa = su32(flag);
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(su32(&full[s]), 1); init_a(su32(&empty[s]), 2); }
    *flag = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid >= NCT + 32) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int z = tid - (NCT + 32), z0 = sp * M / SS, nz = (sp + 1) * M / SS - z0;
    __nv_bfloat16* zb = out + (size_t)z0 * N + ft * 128;
    for (int p = z; p < nz * 16; p += 32)
      *reinterpret_cast<uint4*>(zb + (size_t)(p / 16) * N + ((p % 16) << 3)) = make_uint4(0, 0, 0, 0);
    __threadfence();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    if (z == 0) {
      unsigned long long old, v;
      asm volatile("atom.release.gpu.global.add.u64 %0, [%1], 1;" : "=l"(old) : "l"(cnt + ft) : "memory");
      const unsigned long long want = (old / SS + 1) * SS;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(cnt + ft) : "memory");
      } while (v < want);
      asm volatile("st.release.cta.shared.u32 [%0], 1;" ::"r"(fa) : "memory");
    }
    return;
  }
  if (tid == NCT) {
    uint64_t polw, polx;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(polx));
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = units + ((size_t)ft * nk + kb0) * 2 * UB;
    const uint32_t bytes = 2 * UB + M * 128;
    int k0 = kb0 * 64;
    for (int i = 0; i < SW; ++i) {
      const uint32_t fb = f0 + 8 * i, st = r0 + i * STR;
      expect_a(fb, bytes);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(st), "l"(src + (size_t)i * 2 * UB), "r"(2 * UB), "r"(fb), "l"(polw) : "memory");
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < SW; ++i)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(r0 + i * STR + 2 * UB), "l"(&tmx), "r"(k0 + 64 * i), "r"(0), "r"(f0 + 8 * i), "l"(polx) : "memory");
    src += (size_t)SW * 2 * UB;
    k0 += 64 * SW;
    int s = 0;
    uint32_t ph = 0;
    for (int i = SW; i < nkc; ++i) {
      wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * STR;
      expect_a(fb, bytes);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(st), "l"(src), "r"(2 * UB), "r"(fb), "l"(polw) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(st + 2 * UB), "l"(&tmx), "r"(k0), "r"(0), "r"(fb), "l"(polx) : "memory");
      src += 2 * UB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }
  if (tid > NCT) return;
  const int g = tid >> 7, t = tid & 127, warp = t >> 5, lane = tid & 31;
  auto bar_g = [&]() {
    if (g == 0) bar_sync_n<1, 128>();
    else bar_sync_n<2, 128>();
  };
  float acc[NT / 2];
#pragma unroll
  for (int j = 0; j < NT / 2; ++j) acc[j] = 0.f;
  uint32_t A[2][16];
  const uint32_t wo = g * UB + warp * 1536 + lane * 16;
  const uint4 eq = *reinterpret_cast<const uint4*>(esc + ((((size_t)(2 * ft + g) * SS + sp) * 4 + warp) * 32 + lane) * 4);
  uint32_t q0 = eq.x, q1 = eq.y, q2 = eq.z, q3 = eq.w;
  int s = 0, sprev = -1, j = 0;
  uint32_t ph = 0;
  auto step = [&](uint32_t(&a)[16]) {
    wait_a(f0 + 8 * s, ph);
    const uint32_t st = r0 + s * STR;
    const uint4 w0 = lds128(st + wo), w1 = lds128(st + wo + 512), w2 = lds128(st + wo + 1024);
    dec_esc<false>(w0, w1, w2, tb, j, q0, q1, q2, q3, a);
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      if constexpr (NT == 128) wgmma_rs(acc, a + 4 * q, make_desc(st + 2 * UB + q * 32));
      else wgmma_rs32(acc, a + 4 * q, make_desc(st + 2 * UB + q * 32));
    }
    wg_commit();
    wg_wait<1>();
    if (sprev >= 0 && t == 0)
      asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(e0 + 8 * sprev) : "memory");
    sprev = s;
    ++j;
    if (++s == SW) { s = 0; ph ^= 1; }
  };
#pragma unroll 1
  for (int i = 0; i + 1 < nkc; i += 2) {
    step(A[0]);
    step(A[1]);
  }
  if (nkc & 1) step(A[0]);
  wg_wait<0>();
  bar_sync_n<3, NCT>();
  const uint32_t ch = warp * 2 + ((lane >> 3) & 1), slab = r0 + g * SLAB, row = slab + (lane & 7) * 128 + ((ch ^ (lane & 7)) << 4);
#pragma unroll
  for (int cg = 0; cg < NT / 8; ++cg)
    stmatrix_x2_t(row + cg * 8 * 128, pack_bf16x2(acc[4 * cg], acc[4 * cg + 1]), pack_bf16x2(acc[4 * cg + 2], acc[4 * cg + 3]));
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  bar_g();
  if (t == 0) {
    unsigned f;
    do {
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(fa) : "memory");
    } while (!f);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                 ::"l"(&tmo), "r"(ft * 128 + g * 64), "r"(0), "r"(slab) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  bar_g();
#else
  __trap();
#endif
}
}
#ifndef W12RS_NO_HOST
static PFN_cuTensorMapEncodeTiled_v12000 w12rs_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(q == cudaDriverEntryPointSuccess && p, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}
void w12rs_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, bool pdl) {
  const int64_t S = 1;
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  const int ctas = N / 64 * (int)S, nk = K / 64 / (int)S;
  TORCH_CHECK(M >= 65 && M <= 128 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
              reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "w12: x [65..128][K] BF16, 16 B aligned");
  constexpr int SW = 10;
  TORCH_CHECK((S == 1 || S == 2) && N % 64 == 0 && nk % 4 == 0 && nk >= SW && K == nk * 64 * (int)S &&
              (S == 1 || ((nk - SW) % SW >= 4 && (nk - SW) % SW < SW - 1)) &&
              units.numel() == (int64_t)ctas * nk * w12rs_ns::UB && esc.numel() == (int64_t)ctas * 8 * w12rs_ns::ESC_CAP,
              "w12: geometry");
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, 64};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = w12rs_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12: cuTensorMapEncodeTiled failed: ", (int)r);
  const int smem = SW * w12rs_ns::ST + 2 * SW * 8 + 32 + 1024;
  const unsigned char* u = static_cast<const unsigned char*>(units.data_ptr());
  const uint32_t* e = static_cast<const uint32_t*>(esc.data_ptr());
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(w12rs_ns::NCT + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  if (pdl) {
    auto kern = w12rs_ns::w12_kernel<SW, OKC_W12RS_CUR ? 2048 : 0, 1, true>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, u, e, o, M, N, nk, (int)S, (uint32_t)tb));
  } else {
    auto kern = w12rs_ns::w12_kernel<SW, OKC_W12RS_CUR ? 2048 : 0, 1, false>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, u, e, o, M, N, nk, (int)S, (uint32_t)tb));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void w12s_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, int64_t var) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  const int ctas = N / 64, nk = K / 64;
  constexpr int SW = 12;
  TORCH_CHECK(M >= 1 && M <= 32 && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
              reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && N % 64 == 0 && K == nk * 64 && nk >= SW &&
              units.numel() == (int64_t)ctas * nk * w12rs_ns::UB && esc.numel() == (int64_t)ctas * 8 * 32 * 4, "w12s: geometry");
  CUtensorMap m;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, 32};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = w12rs_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12s: cuTensorMapEncodeTiled failed: ", (int)r);
  const int smem = SW * w12rs_ns::ST32 + 2 * SW * 8 + 1024;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas);
  cfg.blockDim = dim3(w12rs_ns::NCT + 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto go = [&](auto kern) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, static_cast<const unsigned char*>(units.data_ptr()), static_cast<const uint32_t*>(esc.data_ptr()),
                                      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, N, nk, (uint32_t)tb));
  };
  if (var == 2048) go(w12rs_ns::w12s_kernel<SW, 2048>); else go(w12rs_ns::w12s_kernel<SW, 0>);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void w12q_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, torch::Tensor cnt, int64_t tb,
              int64_t S, int64_t sw, int64_t nt) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1), nk = K / 64;
  TORCH_CHECK(M >= 1 && M <= nt && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && out.dim() == 2 && out.size(0) == M &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && out.is_contiguous() &&
                  out.scalar_type() == torch::kBFloat16 && N % 128 == 0 && K % 64 == 0 && nk / S >= sw &&
                  units.numel() == (int64_t)N / 128 * nk * 2 * w12rs_ns::UB && esc.numel() == (int64_t)N / 64 * S * 4 * 128 &&
                  cnt.scalar_type() == torch::kLong && cnt.numel() >= N / 128,
              "w12q: geometry");
  CUtensorMap m, mo;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
  const cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)M};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = w12rs_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12q: cuTensorMapEncodeTiled failed: ", (int)r);
  const cuuint64_t dimso[2] = {(cuuint64_t)N, (cuuint64_t)M};
  const cuuint64_t stro[1] = {(cuuint64_t)N * 2};
  r = w12rs_encode()(&mo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dimso, stro, box, estr,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "w12q: out's cuTensorMapEncodeTiled failed: ", (int)r);
  const int STR = 2 * w12rs_ns::UB + (int)nt * 128;
  const int smem = (int)sw * STR + 2 * (int)sw * 8 + 16 + 1024;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 128 * (int)S);
  cfg.blockDim = dim3(w12rs_ns::NCT + 64);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto go = [&](auto kern) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, mo, static_cast<const unsigned char*>(units.data_ptr()),
                                      static_cast<const uint32_t*>(esc.data_ptr()),
                                      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                      reinterpret_cast<unsigned long long*>(cnt.data_ptr()), M, N, nk, (uint32_t)tb));
  };
  if (S == 7 && sw == 5 && nt == 128) go(w12rs_ns::w12q_kernel<5, 7, 128>);
  else if (S == 7 && sw == 6 && nt == 32) go(w12rs_ns::w12q_kernel<6, 7, 32>);
  else TORCH_CHECK(false, "w12q: no instance for S ", S, " sw ", sw, " nt ", nt);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
namespace w12rs_ns {
#if W12RS_DEVICE_OK
__device__ __forceinline__ void wgmma_ss144(float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71}, %72, %73, p, 1, 1, 0, 0;\n}"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                 "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
                 "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
                 "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
                 "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
                 "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
                 "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
               : "l"(da), "l"(db), "r"(1));
}
#endif
constexpr int QC_WB = 18432, QC_ST = QC_WB + 8192, QC_NN = 144;
template <int SW>
__global__ void __launch_bounds__(256, 1) qc_kernel(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo,
                                                    const unsigned char* __restrict__ W, __nv_bfloat16* __restrict__ out,
                                                    unsigned* __restrict__ cnt, int M, int N, int ntt, int nh) {
#if W12RS_DEVICE_OK
  extern __shared__ __align__(1024) unsigned char sm_raw[];
  unsigned char* ring = sm_raw + ((1024 - (su32(sm_raw) & 1023)) & 1023);
  const uint32_t r0 = su32(ring), f0 = r0 + SW * QC_ST, e0 = f0 + 8 * SW, fa = e0 + 8 * SW;
  const int tid = threadIdx.x, c = blockIdx.x, pr = c >> 1, sp = c & 1, tt = pr % ntt, ft = pr / ntt;
  const int xs = min(tt * 64, M - 64);
  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { init_a(f0 + 8 * s, 1); init_a(e0 + 8 * s, 1); }
    asm volatile("st.shared.u32 [%0], 0;" ::"r"(fa) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tmx) : "memory");
    const unsigned char* src = W + (size_t)(ft * 2 + sp) * nh * QC_WB;
    int s = 0, k0 = sp * nh * 64;
    uint32_t ph = 1;
    for (int i = 0; i < nh; ++i) {
      if (i >= SW) wait_a(e0 + 8 * s, ph);
      const uint32_t fb = f0 + 8 * s, st = r0 + s * QC_ST;
      expect_a(fb, QC_ST);
      bulk_a(st, src, QC_WB, fb);
      tma2d_a(st + QC_WB, &tmx, k0, xs, fb);
      src += QC_WB;
      k0 += 64;
      if (++s == SW) { s = 0; ph ^= 1; }
    }
  } else if (tid >= 32 && tid < 64) {
    const int z = tid - 32, rb = tt * 64 + sp * 32;
    __nv_bfloat16* zb = out + (size_t)rb * N + ft * QC_NN;
    for (int p = z; p < 32 * (QC_NN / 8); p += 32)
      if (rb + p / (QC_NN / 8) < M)
        *reinterpret_cast<uint4*>(zb + (size_t)(p / (QC_NN / 8)) * N + (p % (QC_NN / 8)) * 8) = make_uint4(0, 0, 0, 0);
    __threadfence();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncwarp();
    if (z == 0) {
      unsigned old, v;
      asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + pr) : "memory");
      const unsigned want = (old / 2 + 1) * 2;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt + pr) : "memory");
      } while (v < want);
      asm volatile("st.release.cta.shared.u32 [%0], 1;" ::"r"(fa) : "memory");
    }
  } else if (tid >= 128) {
    const int t = tid & 127;
    float acc[QC_NN / 2];
#pragma unroll
    for (int j = 0; j < QC_NN / 2; ++j) acc[j] = 0.f;
    int s = 0, ps = 0;
    uint32_t ph = 0;
    for (int i = 0; i < nh; ++i) {
      wait_a(f0 + 8 * s, ph);
      const uint32_t st = r0 + s * QC_ST;
      wg_fence();
#pragma unroll
      for (int k16 = 0; k16 < 4; ++k16) wgmma_ss144(acc, make_desc(st + QC_WB + k16 * 32), make_desc(st + k16 * 32));
      wg_commit();
      wg_wait<1>();
      if (i > 0 && t == 0) arrive_a(e0 + 8 * ps);
      ps = s;
      if (++s == SW) { s = 0; ph ^= 1; }
    }
    wg_wait<0>();
    const int rw = (t >> 5) * 16 + ((t & 31) >> 2), ov = tt * 64 - xs;
    const uint32_t sb = r0 + rw * (2 * QC_NN) + 4 * (t & 3);
    const bool z0 = rw < ov, z1 = rw + 8 < ov;
#pragma unroll
    for (int j = 0; j < QC_NN / 8; ++j) {
      asm volatile("st.shared.b32 [%0], %1;" ::"r"(sb + 16 * j), "r"(z0 ? 0u : pack_bf16x2(acc[4 * j], acc[4 * j + 1])) : "memory");
      asm volatile("st.shared.b32 [%0], %1;" ::"r"(sb + 8 * 2 * QC_NN + 16 * j),
                   "r"(z1 ? 0u : pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3])) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bar_sync_n<1, 128>();
    if (t == 0) {
      unsigned f;
      do {
        asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(fa) : "memory");
      } while (!f);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                   ::"l"(&tmo), "r"(ft * QC_NN), "r"(xs), "r"(r0) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
  }
  __syncthreads();
#else
  __trap();
#endif
}
}
#ifndef W12RS_NO_HOST
void qc_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor cnt, int64_t sw) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1), nh = K / 128, ntt = (M + 63) / 64, nft = N / 144;
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, x.get_device()));
  TORCH_CHECK(M >= 64 && M <= 256 && K % 128 == 0 && N % 144 == 0 && x.is_contiguous() && out.is_contiguous() &&
                  x.scalar_type() == torch::kBFloat16 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && W.numel() * W.element_size() == (int64_t)nft * 2 * nh * w12rs_ns::QC_WB &&
                  cnt.numel() >= (int64_t)nft * ntt && 2 * nft * ntt <= sms && nh >= sw && (sw == 7 || sw == 8),
              "qc: geometry");
  CUtensorMap mx, mo;
  const cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M}, strides[1] = {(cuuint64_t)K * 2};
  const cuuint32_t box[2] = {64, 64}, estr[2] = {1, 1};
  CUresult r = w12rs_encode()(&mx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "qc: cuTensorMapEncodeTiled failed: ", (int)r);
  const cuuint64_t dimso[2] = {(cuuint64_t)N, (cuuint64_t)M}, stro[1] = {(cuuint64_t)N * 2};
  const cuuint32_t boxo[2] = {(cuuint32_t)w12rs_ns::QC_NN, 64};
  r = w12rs_encode()(&mo, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dimso, stro, boxo, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
                   CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "qc: out's cuTensorMapEncodeTiled failed: ", (int)r);
  auto go = [&](auto kern, int swv) {
    const int smem = swv * w12rs_ns::QC_ST + 2 * swv * 8 + 16 + 1024;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<2 * nft * ntt, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        mx, mo, static_cast<const unsigned char*>(W.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<unsigned*>(cnt.data_ptr()), M, N, ntt, nh);
  };
  if (sw == 8) go(w12rs_ns::qc_kernel<8>, 8);
  else go(w12rs_ns::qc_kernel<7>, 7);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
#include <cuda_bf16.h>
#include <torch/types.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
#include <algorithm>
#include <string>
#include <vector>
#ifndef OPTB_NW_HELPERS
#define OPTB_NW_HELPERS
__device__ __forceinline__ float nw1(unsigned u) { return 1.f + __uint_as_float(u); }
__device__ __forceinline__ float4 nw4(const void* p) {
  const uint2 r = __ldg(reinterpret_cast<const uint2*>(p));
  return make_float4(nw1(r.x << 16), nw1(r.x & 0xFFFF0000u), nw1(r.y << 16), nw1(r.y & 0xFFFF0000u));
}
__device__ __forceinline__ float2 nw2(const void* p) {
  const unsigned r = __ldg(reinterpret_cast<const unsigned*>(p));
  return make_float2(nw1(r << 16), nw1(r & 0xFFFF0000u));
}
__device__ __forceinline__ float nw1l(const __nv_bfloat16* p) {
  return 1.f + __bfloat162float(__ldg(p));
}
struct NwP {
  void* p;
  operator const __nv_bfloat16*() const { return reinterpret_cast<const __nv_bfloat16*>(p); }
  operator const float*() const { return reinterpret_cast<const float*>(p); }
};
#endif
namespace layer_ns {
constexpr int SMEM_ALIGN = 128;
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
#if defined(GLUE_DIAG_C) || defined(GLUE_DIAG_Q) || defined(GLUE_DIAG_E) || defined(GLUE_DIAG_W)
__device__ int g_diag[33 * 32];
__device__ int g_giveup;
__device__ unsigned long long g_prev_end;
__device__ int g_overlap;
__device__ __forceinline__ void diag_print_timeline(int T, int value, int target, int what) {
  printf("GLUE DIAG %s timeout T=%d value=%d target=%d | counts: o-proj past wait %d done %d | boundary entry %d wait-returned %d done %d | router entry %d flag-seen %d | overlapping replays %d\n",
         what == 0 ? "router(h flag)" : "route(partials)", T, value, target, g_diag[T * 32 + 0], g_diag[T * 32 + 1],
         g_diag[T * 32 + 2], g_diag[T * 32 + 3], g_diag[T * 32 + 4], g_diag[T * 32 + 5], g_diag[T * 32 + 6], g_overlap);
  const int slots[] = {20, 9, 0, 2, 3, 4, 6, 7, 11, 12, 14, 15, 10};
  const char* names[] = {"qkv start", "o-proj past wait", "o-proj done", "boundary wait returned", "boundary a loaded",
                         "boundary reduction 1", "boundary reduction 2", "boundary done", "router flag seen",
                         "router released", "route released seen", "route top-8", "pooler wait returned"};
  const unsigned long long t0 = g_probe_min[20];
  for (int i = 0; i < 13; ++i) {
    const unsigned long long lo = g_probe_min[slots[i]], hi = g_probe_max[slots[i]];
    if (hi == 0ull) printf("  %-24s -\n", names[i]);
    else printf("  %-24s first %8.2f us last %8.2f us (after qkv start)\n", names[i], (double)((long long)lo - (long long)t0) * 1e-3, (double)((long long)hi - (long long)t0) * 1e-3);
  }
}
#else
__device__ int g_diag_unused;
#endif
#ifdef GLUE_DIAG_C
#define DIAG(T, k) atomicAdd(&g_diag[(T) * 32 + (k)], 1)
#else
#define DIAG(T, k) ((void)0)
#endif
constexpr int CNT_H = 0;
constexpr int CNT_RARR = 32;
constexpr int CNT_RDONE = 64;
constexpr int CNT_RT = 96;
constexpr int CNT_OBT = 128;
constexpr int CNT_OBA = 160;
constexpr int CNT_STRIPE = 192;
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_reach(const int* p, int target, int diag_t = 0) {
  if ((int)(ld_acquire(p) - target) >= 0) return;
  for (uint32_t n = 0; (int)(ld_relaxed(p) - target) < 0; ++n) {
#ifdef GLUE_DIAG_W
    if (n > (1u << 21)) {
      if (atomicExch(&g_giveup, 1) == 0) diag_print_timeline(diag_t, ld_relaxed(p), target, diag_t < 0 ? 1 : 0);
      __trap();
    }
#endif
    if (n > (1u << 25)) {
      printf("glue wait_reach timeout: block (%d,%d,%d) thread %d counter %p value %d target %d\n", blockIdx.x,
             blockIdx.y, blockIdx.z, threadIdx.x, (const void*)p, ld_relaxed(p), target);
#ifdef GLUE_DEBUG_NOTRAP
      return;
#else
      __trap();
#endif
    }
    __nanosleep(64);
  }
  ld_acquire(p);
}
bool pdl_supported() {
  static int major = -1;
  if (major < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  return major >= 9;
}
template <typename... Params, typename... Args>
void launch_k(bool pdl, void (*kern)(Params...), dim3 grid, dim3 block, size_t smem, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl && pdl_supported() ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
__device__ __forceinline__ void cp_async16_cg(uint32_t smem, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem), "l"(gmem));
}
__device__ __forceinline__ void cp_async16_ca(uint32_t smem, const void* gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(smem), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
template <int KS, int THREADS>
__device__ __forceinline__ void slice_sync(int ks) {
  if constexpr (THREADS <= 32) {
    __syncwarp();
  } else {
    if (KS == 1 || ks == 0) asm volatile("bar.sync 1, %0;" ::"n"(THREADS) : "memory");
    else if (KS == 2 || ks == 1) asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 2) asm volatile("bar.sync 3, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 3) asm volatile("bar.sync 4, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 4) asm volatile("bar.sync 5, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 5) asm volatile("bar.sync 6, %0;" ::"n"(THREADS) : "memory");
    else if (ks == 6) asm volatile("bar.sync 7, %0;" ::"n"(THREADS) : "memory");
    else asm volatile("bar.sync 8, %0;" ::"n"(THREADS) : "memory");
  }
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
struct ObArgs {
  const float* s_in;
  const float* alpha;
  const float* beta;
  const float* pre_w;
  float* s_out;
  __nv_bfloat16* h_out;
  float4* part;
  int* cnt;
};
template <bool IS_ROUTER, int BM, int NTILE, int NR, int KSPLIT, int STAGES, bool OB = false, int XF = 0, bool SA = false, int XP = 1>
__global__ void __launch_bounds__(NTILE * KSPLIT * 32) proj_main_kernel(
    const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ W, void* __restrict__ out,
    float* __restrict__ part, int M, int N, int K, int GKS, int pdl_flags, int* __restrict__ cnt,
    const char* __restrict__ pf, unsigned long long pf_bytes, ObArgs ob) {
  constexpr int NJ = (BM == 1) ? 1 : (BM / 8);
  constexpr int XR = BM;
  constexpr int KC = 64;
  constexpr int XE = XF ? 4 : 2;
  constexpr int LDX = XF ? KC + 4 : KC + 8;
  constexpr int X_STAGE_BYTES = ((XP * XR * LDX * XE + 127) & ~127);
  constexpr int CPR = KC * XE / 16;
  constexpr int EPC = 16 / XE;
  static_assert((!XF && !SA) || IS_ROUTER, "XF / SA: the router only");
  static_assert(XF == 0 || XF == 2 || XF == 3, "XF: 0, 2 or 3 planes");
  static_assert(XP == 1 || ((XP == 2 || XP == 3) && IS_ROUTER && !XF && !SA), "XP: the BF16 router, 2 or 3 planes");
  constexpr int NPL = XF ? XF : XP;
  constexpr int HL = IS_ROUTER ? 2 : 1;
  constexpr int REC = 2048 * HL;
  constexpr int W_STAGE = NR * REC;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int GT = NTILE * 32;
  constexpr int BN = 16 * NTILE * NR;
  constexpr int BN_STRIDE = BN + 4;
  static_assert(!OB, "OB: out of src (LOG 366)");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  unsigned char* const smem =
      smem_raw + ((SMEM_ALIGN - (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) & (SMEM_ALIGN - 1))) &
                  (SMEM_ALIGN - 1));
  const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ks = warp / NTILE;
  const int wi = warp % NTILE;
  const int gtid = tid - ks * GT;
  const int ntb = blockIdx.x;
  const int mb = blockIdx.y;
  const int gks = blockIdx.z;
  const int m_base = mb * BM;
  const int n_base = ntb * BN;
  const int kc64 = K / 64;
  const int total_slices = GKS * KSPLIT;
  const int slice_id = gks * KSPLIT + ks;
  const int k64_per_slice = (kc64 + total_slices - 1) / total_slices;
  const int k64_start = slice_id * k64_per_slice < kc64 ? slice_id * k64_per_slice : kc64;
  const int k64_end = (k64_start + k64_per_slice) < kc64 ? (k64_start + k64_per_slice) : kc64;
  const int nch = k64_end - k64_start;
  const int kbase = k64_start * 64;
  const uint32_t xs_s = smem_base + ks * STAGES * X_STAGE_BYTES;
  const uint32_t ws_s = smem_base + KSPLIT * STAGES * X_STAGE_BYTES + warp * STAGES * W_STAGE;
  const char* wsrc[NR];
#pragma unroll
  for (int nr = 0; nr < NR; ++nr) {
    const int nt = (ntb * NTILE + wi) * NR + nr;
    wsrc[nr] = reinterpret_cast<const char*>(W) + ((size_t)nt * kc64 + k64_start) * REC + lane * 16;
  }
  constexpr int X_COPIES = XP * XR * CPR;
  constexpr int XPT = (X_COPIES + GT - 1) / GT;
  const char* xsrc[XPT];
  uint32_t xdst[XPT];
  bool xvalid[XPT];
#pragma unroll
  for (int i = 0; i < XPT; ++i) {
    const int v = gtid + i * GT;
    const bool in = v < X_COPIES;
    const int rp = v / CPR, pl = rp / XR, r = rp % XR;
    const int col = (v % CPR) * EPC;
    const int m_clamped = (m_base + r < M) ? (m_base + r) : (M - 1);
    const char* xb = (XP > 1 && pl > 0) ? pf + (size_t)(pl - 1) * M * K * XE : reinterpret_cast<const char*>(x);
    xsrc[i] = xb + ((size_t)m_clamped * K + kbase + col) * XE;
    xdst[i] = (rp * LDX + col) * XE;
    xvalid[i] = in;
  }
  auto load_w = [&](int c, int st) {
    const uint32_t wst = ws_s + st * W_STAGE + lane * 16;
#pragma unroll
    for (int nr = 0; nr < NR; ++nr) {
      const char* src = wsrc[nr] + (size_t)c * REC;
      const uint32_t dst = wst + nr * REC;
#pragma unroll
      for (int idx = 0; idx < 4 * HL; ++idx) {
        cp_async16_cg(dst + idx * 512, src + idx * 512);
      }
    }
  };
  auto load_x = [&](int c, int st) {
    const uint32_t xst = xs_s + st * X_STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < XPT; ++i) {
      if (X_COPIES % GT == 0 || xvalid[i]) {
        cp_async16_ca(xst + xdst[i], xsrc[i] + (size_t)c * (KC * XE));
      }
    }
  };
  float acc[NR][NJ][4];
#pragma unroll
  for (int nr = 0; nr < NR; ++nr)
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[nr][j][r] = 0.f;
  constexpr int XA = NPL > 1 ? 2 * NPL - 1 : 1;
  float xa[XA][NR][NJ][4];
#pragma unroll
  for (int p = 0; p < XA; ++p)
#pragma unroll
    for (int nr = 0; nr < NR; ++nr)
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) xa[p][nr][j][r] = 0.f;
  const uint32_t xlk = ((BM == 1) ? 0u : static_cast<uint32_t>(g * LDX * XE)) + t * (16 * XE);
  auto compute = [&](int st) {
    const uint32_t xst = xs_s + st * X_STAGE_BYTES + xlk;
    const uint32_t wst = ws_s + st * W_STAGE + lane * 16;
    if constexpr (XF) {
      uint32_t bw[XF][NJ][8];
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const uint32_t a = xst + j * 8 * LDX * XE;
        float f[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                       : "=f"(f[4 * q]), "=f"(f[4 * q + 1]), "=f"(f[4 * q + 2]), "=f"(f[4 * q + 3]) : "r"(a + 16 * q));
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          const uint32_t h0 = pack_bf16x2(f[2 * w], f[2 * w + 1]);
          const float r0 = f[2 * w] - __uint_as_float(h0 << 16), r1 = f[2 * w + 1] - __uint_as_float(h0 & 0xffff0000u);
          const uint32_t h1 = pack_bf16x2(r0, r1);
          bw[0][j][w] = h0;
          bw[1][j][w] = h1;
          if constexpr (XF == 3) {
            const float q0 = r0 - __uint_as_float(h1 << 16), q1 = r1 - __uint_as_float(h1 & 0xffff0000u);
            bw[XF - 1][j][w] = pack_bf16x2(q0, q1);
          }
        }
      }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int nr = 0; nr < NR; ++nr) {
          const uint32_t wa = wst + nr * REC + kt * 512;
          uint32_t a_hi[4], a_lo[4];
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(wa));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(wa + 2048));
#pragma unroll
          for (int j = 0; j < NJ; ++j) {
            mma_bf16(acc[nr][j], a_hi, bw[0][j][2 * kt], bw[0][j][2 * kt + 1]);
            mma_bf16(xa[0][nr][j], a_lo, bw[0][j][2 * kt], bw[0][j][2 * kt + 1]);
            mma_bf16(xa[1 % XA][nr][j], a_hi, bw[1][j][2 * kt], bw[1][j][2 * kt + 1]);
            mma_bf16(xa[2 % XA][nr][j], a_lo, bw[1][j][2 * kt], bw[1][j][2 * kt + 1]);
            if constexpr (XF == 3) {
              mma_bf16(xa[3 % XA][nr][j], a_hi, bw[XF - 1][j][2 * kt], bw[XF - 1][j][2 * kt + 1]);
              mma_bf16(xa[4 % XA][nr][j], a_lo, bw[XF - 1][j][2 * kt], bw[XF - 1][j][2 * kt + 1]);
            }
          }
        }
      }
      return;
    }
    if constexpr (XP > 1) {
      uint4 bp[XP][NJ][2];
#pragma unroll
      for (int pl = 0; pl < XP; ++pl)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const uint32_t a = xst + (pl * XR + j * 8) * LDX * 2;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(bp[pl][j][0].x), "=r"(bp[pl][j][0].y), "=r"(bp[pl][j][0].z), "=r"(bp[pl][j][0].w) : "r"(a));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(bp[pl][j][1].x), "=r"(bp[pl][j][1].y), "=r"(bp[pl][j][1].z), "=r"(bp[pl][j][1].w) : "r"(a + 16));
        }
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int nr = 0; nr < NR; ++nr) {
          const uint32_t wa = wst + nr * REC + kt * 512;
          uint32_t a_hi[4], a_lo[4];
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(wa));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(wa + 2048));
#pragma unroll
          for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int pl = 0; pl < XP; ++pl) {
              const uint4& q = bp[pl][j][kt >> 1];
              const uint32_t b0 = (kt & 1) ? q.z : q.x, b1 = (kt & 1) ? q.w : q.y;
              mma_bf16(pl == 0 ? acc[nr][j] : xa[(2 * pl - 1) % XA][nr][j], a_hi, b0, b1);
              mma_bf16(xa[(2 * pl) % XA][nr][j], a_lo, b0, b1);
            }
          }
        }
      }
      return;
    }
    uint4 bq[NJ][2];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const uint32_t a = xst + j * 8 * LDX * 2;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bq[j][0].x), "=r"(bq[j][0].y), "=r"(bq[j][0].z), "=r"(bq[j][0].w) : "r"(a));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(bq[j][1].x), "=r"(bq[j][1].y), "=r"(bq[j][1].z), "=r"(bq[j][1].w) : "r"(a + 16));
    }
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
      for (int nr = 0; nr < NR; ++nr) {
        const uint32_t wa = wst + nr * REC + kt * 512;
        uint32_t a_hi[4];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(wa));
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const uint32_t b0 = (kt < 2) ? ((kt == 0) ? bq[j][0].x : bq[j][0].z)
                                       : ((kt == 2) ? bq[j][1].x : bq[j][1].z);
          const uint32_t b1 = (kt < 2) ? ((kt == 0) ? bq[j][0].y : bq[j][0].w)
                                       : ((kt == 2) ? bq[j][1].y : bq[j][1].w);
          mma_bf16(acc[nr][j], a_hi, b0, b1);
        }
        if constexpr (IS_ROUTER) {
          uint32_t a_lo[4];
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(wa + 2048));
#pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const uint32_t b0 = (kt < 2) ? ((kt == 0) ? bq[j][0].x : bq[j][0].z)
                                         : ((kt == 2) ? bq[j][1].x : bq[j][1].z);
            const uint32_t b1 = (kt < 2) ? ((kt == 0) ? bq[j][0].y : bq[j][0].w)
                                         : ((kt == 2) ? bq[j][1].y : bq[j][1].w);
            mma_bf16(SA ? xa[0][nr][j] : acc[nr][j], a_lo, b0, b1);
          }
        }
      }
    }
  };
  const bool early = IS_ROUTER && (pdl_flags & 8);
  const bool pre_all = IS_ROUTER && (pdl_flags & 512);
  if (early || pre_all) {
    for (int c = 0; c < nch; ++c) load_w(c, c);
    cp_commit();
    if (early) {
      pdl_trigger();
      if (tid == 0) {
        DIAG(M, 5);
        const int e = atomicAdd(cnt + CNT_RARR, 1) / (int)(gridDim.x * gridDim.y * gridDim.z);
        wait_reach(cnt + CNT_H, (e + 1) * M, M);
        glue_probe(11);
        DIAG(M, 6);
      }
    } else {
      if (pdl_flags & 32) pdl_trigger();
      if (pdl_flags & 1) pdl_wait();
    }
    __syncthreads();
    for (int c = 0; c < nch; ++c) load_x(c, c);
    cp_commit();
    cp_wait<0>();
    slice_sync<KSPLIT, GT>(ks);
    for (int c = 0; c < nch; ++c) compute(c);
    __syncthreads();
  } else {
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < nch) load_w(st, st);
    }
#ifdef GLUE_DIAG_Q
    if ((pdl_flags & 64) && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && tid == 0) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
      if (t < *(volatile unsigned long long*)&g_prev_end) atomicAdd(&g_overlap, 1);
      for (int i = 0; i < 64; ++i) { g_probe_min[i] = ~0ull; g_probe_max[i] = 0ull; }
      __threadfence();
      glue_probe(20);
    }
#endif
    if (pdl_flags & (128 | 256)) {
      const int nct = gridDim.x * gridDim.y * gridDim.z;
      const int cid = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      if ((pdl_flags & 128) && lane == 0 && nch > 0) {
#pragma unroll
        for (int nr = 0; nr < NR; ++nr) {
          const int nt = (ntb * NTILE + wi) * NR + nr;
          const char* base = reinterpret_cast<const char*>(W) + ((size_t)nt * kc64 + k64_start) * REC;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base), "r"((unsigned)(nch * REC)) : "memory");
#endif
        }
      }
      if ((pdl_flags & 256) && pf != nullptr && warp == 0 && lane == 0) {
        unsigned long long per = ((pf_bytes + nct - 1) / nct + 15ull) & ~15ull;
        const unsigned long long off = (unsigned long long)cid * per;
        if (off < pf_bytes) {
          const unsigned long long len = (pf_bytes - off) < per ? (pf_bytes - off) : per;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pf + off), "r"((unsigned)len) : "memory");
#endif
        }
      }
    }
    if (pdl_flags & 32) pdl_trigger();
    if (pdl_flags & 1) pdl_wait();
    if ((pdl_flags & 32) && tid == 0) {
      glue_probe(9);
      DIAG(M, 0);
    }
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < nch) load_x(st, st);
      cp_commit();
    }
    for (int c = 0; c < nch; ++c) {
      const int st = c % STAGES;
      const int next = c + STAGES - 1;
      if (next < nch) {
        load_w(next, next % STAGES);
        load_x(next, next % STAGES);
      }
      cp_commit();
      cp_wait<STAGES - 1>();
      slice_sync<KSPLIT, GT>(ks);
      compute(st);
      slice_sync<KSPLIT, GT>(ks);
    }
    cp_wait<0>();
    __syncthreads();
    if (pdl_flags & 4) pdl_wait();
    if (!(pdl_flags & (2 | 32))) pdl_trigger();
  }
  if constexpr (NPL > 1 || SA) {
#pragma unroll
    for (int nr = 0; nr < NR; ++nr)
#pragma unroll
      for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if constexpr (NPL == 3)
            acc[nr][j][r] += (xa[0][nr][j][r] + xa[1 % XA][nr][j][r]) +
                             ((xa[2 % XA][nr][j][r] + xa[3 % XA][nr][j][r]) + xa[4 % XA][nr][j][r]);
          else if constexpr (NPL == 2)
            acc[nr][j][r] += (xa[0][nr][j][r] + xa[1 % XA][nr][j][r]) + xa[2 % XA][nr][j][r];
          else
            acc[nr][j][r] += xa[0][nr][j][r];
        }
  }
  float* const smem_red = reinterpret_cast<float*>(smem);
  if constexpr (BM == 1) {
    if (t == 0) {
      float* dst = smem_red + ks * BN_STRIDE + wi * NR * 16;
#pragma unroll
      for (int nr = 0; nr < NR; ++nr) {
        dst[nr * 16 + g] = acc[nr][0][0];
        dst[nr * 16 + g + 8] = acc[nr][0][2];
      }
    }
  } else {
    float* base = smem_red + ks * (BM * BN_STRIDE);
#pragma unroll
    for (int nr = 0; nr < NR; ++nr) {
      const int c0 = (wi * NR + nr) * 16 + g;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int r0 = j * 8 + 2 * t;
        base[r0 * BN_STRIDE + c0] = acc[nr][j][0];
        base[(r0 + 1) * BN_STRIDE + c0] = acc[nr][j][1];
        base[r0 * BN_STRIDE + c0 + 8] = acc[nr][j][2];
        base[(r0 + 1) * BN_STRIDE + c0 + 8] = acc[nr][j][3];
      }
    }
  }
  __syncthreads();
  {
  constexpr int VECS_PER_ROW = BN / 4;
  constexpr int TOTAL_VECS = BM * VECS_PER_ROW;
#pragma unroll
  for (int i = 0; i < (TOTAL_VECS + NW * 32 - 1) / (NW * 32); ++i) {
    const int idx = tid + i * (NW * 32);
    if (TOTAL_VECS % (NW * 32) != 0 && idx >= TOTAL_VECS) continue;
    const int r = idx / VECS_PER_ROW;
    const int c = (idx % VECS_PER_ROW) * 4;
    const int m_idx = m_base + r;
    if (BM > 1 && m_idx >= M) continue;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int k = 0; k < KSPLIT; ++k) {
      const float* src = smem_red + (k * BM + r) * BN_STRIDE + c;
      s0 += src[0];
      s1 += src[1];
      s2 += src[2];
      s3 += src[3];
    }
    const size_t out_off = (size_t)m_idx * N + n_base + c;
    if (GKS == 1 && !IS_ROUTER) {
      uint2 v;
      v.x = pack_bf16x2(s0, s1);
      v.y = pack_bf16x2(s2, s3);
      *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + out_off) = v;
    } else {
      *reinterpret_cast<float4*>(part + (size_t)gks * M * N + out_off) = make_float4(s0, s1, s2, s3);
    }
  }
  }
  if ((pdl_flags & 2) && !(pdl_flags & 32)) {
    __syncthreads();
    pdl_trigger();
  }
  if (early) {
    __syncthreads();
    if (tid == 0) {
      red_release_add(cnt + CNT_RDONE, 1);
      glue_probe(12);
    }
  }
  if (pdl_flags & 32) {
    __syncthreads();
    if (tid == 0) {
      glue_probe(0);
      DIAG(M, 1);
    }
  }
}
template <int GKS>
__global__ void __launch_bounds__(256) proj_combine_kernel(
    const float* __restrict__ part, __nv_bfloat16* __restrict__ out, int MN, int GKS_rt, int early_trigger) {
  if (early_trigger) pdl_trigger();
  pdl_wait();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int elem = idx * 8;
  if (elem >= MN) return;
  const int gks_cnt = (GKS > 0) ? GKS : GKS_rt;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
#pragma unroll
  for (int g = 0; g < (GKS > 0 ? GKS : 1); ++g) {
    if constexpr (GKS > 0) {
      const float4 v0 = __ldcg(reinterpret_cast<const float4*>(part + (size_t)g * MN + elem));
      const float4 v1 = __ldcg(reinterpret_cast<const float4*>(part + (size_t)g * MN + elem + 4));
      s0 += v0.x; s1 += v0.y; s2 += v0.z; s3 += v0.w;
      s4 += v1.x; s5 += v1.y; s6 += v1.z; s7 += v1.w;
    } else {
      for (int gr = 0; gr < gks_cnt; ++gr) {
        const float4 v0 = __ldcg(reinterpret_cast<const float4*>(part + (size_t)gr * MN + elem));
        const float4 v1 = __ldcg(reinterpret_cast<const float4*>(part + (size_t)gr * MN + elem + 4));
        s0 += v0.x; s1 += v0.y; s2 += v0.z; s3 += v0.w;
        s4 += v1.x; s5 += v1.y; s6 += v1.z; s7 += v1.w;
      }
    }
  }
  uint4 u;
  u.x = pack_bf16x2(s0, s1);
  u.y = pack_bf16x2(s2, s3);
  u.z = pack_bf16x2(s4, s5);
  u.w = pack_bf16x2(s6, s7);
  *reinterpret_cast<uint4*>(out + elem) = u;
  if (!early_trigger) {
    __syncthreads();
    pdl_trigger();
  }
}
template <bool IS_ROUTER, int BM, int NTILE, int NR, int KSPLIT, int STAGES, bool OB = false, int XF = 0, bool SA = false, int XP = 1>
void run_proj_cfg(const __nv_bfloat16* x, const uint4* W, __nv_bfloat16* out, float* part,
                  int M, int N, int K, int gks, bool skip_combine, int pdl_flags, int* cnt = nullptr,
                  const char* pf = nullptr, unsigned long long pf_bytes = 0, ObArgs ob = ObArgs{}) {
  constexpr int XR = BM;
  constexpr int XE = XF ? 4 : 2;
  constexpr int LDX = XF ? 64 + 4 : 64 + 8;
  constexpr int X_STAGE_BYTES = ((XP * XR * LDX * XE + 127) & ~127);
  constexpr int HL = IS_ROUTER ? 2 : 1;
  constexpr int W_STAGE = NR * 2048 * HL;
  constexpr int NW = NTILE * KSPLIT;
  constexpr int BN = 16 * NTILE * NR;
  constexpr int BN_STRIDE = BN + 4;
  const size_t loop_smem = (size_t)KSPLIT * STAGES * X_STAGE_BYTES + (size_t)NW * STAGES * W_STAGE;
  const size_t red_smem = (size_t)KSPLIT * BM * BN_STRIDE * sizeof(float);
  const size_t smem = (loop_smem > red_smem ? loop_smem : red_smem) + SMEM_ALIGN;
  auto kern = proj_main_kernel<IS_ROUTER, BM, NTILE, NR, KSPLIT, STAGES, OB, XF, SA, XP>;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  dim3 grid(N / BN, (M + BM - 1) / BM, gks);
  dim3 block(NW * 32);
  const bool use_pdl = (pdl_flags & (1 | 2 | 4)) != 0;
  if (pdl_flags & (8 | 512)) {
    const int kc64_ = K / 64, slices_ = gks * KSPLIT;
    TORCH_CHECK(IS_ROUTER && ((pdl_flags & 8) == 0 || cnt != nullptr) && (kc64_ + slices_ - 1) / slices_ <= STAGES,
                "early router needs all K chunks of a slice resident (stages >= chunks)");
  }
  launch_k(use_pdl, kern, grid, block, smem, x, W, (void*)out, part, M, N, K, gks, pdl_flags, cnt, pf, pf_bytes, ob);
  if (gks > 1 && !skip_combine && !IS_ROUTER) {
    const int MN = M * N;
    const int blocks = (MN / 8 + 255) / 256;
    dim3 cgrid(blocks), cblock(256);
    const int et = (pdl_flags & 16) ? 1 : 0;
    if (gks == 2) launch_k(true, proj_combine_kernel<2>, cgrid, cblock, 0, part, out, MN, gks, et);
    else if (gks == 3) launch_k(true, proj_combine_kernel<3>, cgrid, cblock, 0, part, out, MN, gks, et);
    else if (gks == 4) launch_k(true, proj_combine_kernel<4>, cgrid, cblock, 0, part, out, MN, gks, et);
    else if (gks == 6) launch_k(true, proj_combine_kernel<6>, cgrid, cblock, 0, part, out, MN, gks, et);
    else if (gks == 8) launch_k(true, proj_combine_kernel<8>, cgrid, cblock, 0, part, out, MN, gks, et);
    else if (gks == 16) launch_k(true, proj_combine_kernel<16>, cgrid, cblock, 0, part, out, MN, gks, et);
    else launch_k(true, proj_combine_kernel<0>, cgrid, cblock, 0, part, out, MN, gks, et);
  }
}
constexpr int BOUND_D = 8192;
constexpr int BOUND_THREADS = 512;
#ifdef BND21_FAULT
constexpr bool kBnd21Fault = true;
#else
constexpr bool kBnd21Fault = false;
#endif
__device__ __forceinline__ float bnd_tail_partial(const float* a2, const float* sf) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = a2[i] * sf[i];
    ss = fmaf(v, v, ss);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  return ss;
}
__device__ __forceinline__ void bnd_planes(const float (&hv)[16], __nv_bfloat16* dst, size_t pstride, int hp_n) {
  uint32_t p1[8], p2[8];
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const uint32_t h0 = pack_bf16x2(hv[2 * w], hv[2 * w + 1]);
    const float r0 = hv[2 * w] - __uint_as_float(h0 << 16), r1 = hv[2 * w + 1] - __uint_as_float(h0 & 0xffff0000u);
    p1[w] = pack_bf16x2(r0, r1);
    p2[w] = pack_bf16x2(r0 - __uint_as_float(p1[w] << 16), r1 - __uint_as_float(p1[w] & 0xffff0000u));
  }
  *reinterpret_cast<uint4*>(dst) = make_uint4(p1[0], p1[1], p1[2], p1[3]);
  *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p1[4], p1[5], p1[6], p1[7]);
  if (hp_n > 1) {
    *reinterpret_cast<uint4*>(dst + pstride) = make_uint4(p2[0], p2[1], p2[2], p2[3]);
    *reinterpret_cast<uint4*>(dst + pstride + 8) = make_uint4(p2[4], p2[5], p2[6], p2[7]);
  }
}
template <int TRIG, bool PUBLISH, bool PF, int MINB, bool TAIL = false>
__global__ void __launch_bounds__(BOUND_THREADS, MINB) attn_boundary_kernel(
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ s_in,
    const float* __restrict__ alpha1,
    const float* __restrict__ beta1,
    const __nv_bfloat16* __restrict__ pre_ffn_w,
    float* __restrict__ s_out,
    __nv_bfloat16* __restrict__ h_out,
    int wait_pdl,
    int* __restrict__ h_flag,
    const float* __restrict__ alpha2,
    float* __restrict__ tail,
    float* __restrict__ hf_out,
    __nv_bfloat16* __restrict__ hp_out, int hp_n) {
  __shared__ float s_red[2][BOUND_THREADS / 32];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 16;
  const size_t row_off = static_cast<size_t>(t) * BOUND_D + c0;
  if (tid == 0) {
    CTA_REC(1, 0);
    CTA_REC(1, 1);
  }
  float sf[16], al[16], be[16], pf[16], a2[16];
  auto ldnc4 = [](const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
  };
  auto load_consts = [&]() {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 sv = MINB == 1 ? ldnc4(s_in + row_off + 4 * q) : *reinterpret_cast<const float4*>(s_in + row_off + 4 * q);
      const float4 av = MINB == 1 ? ldnc4(alpha1 + c0 + 4 * q) : __ldg(reinterpret_cast<const float4*>(alpha1 + c0 + 4 * q));
      const float4 bv = MINB == 1 ? ldnc4(beta1 + c0 + 4 * q) : __ldg(reinterpret_cast<const float4*>(beta1 + c0 + 4 * q));
      const float4 pv = MINB == 1 ? nw4(pre_ffn_w + c0 + 4 * q) : nw4(pre_ffn_w + c0 + 4 * q);
      sf[4 * q + 0] = sv.x; sf[4 * q + 1] = sv.y; sf[4 * q + 2] = sv.z; sf[4 * q + 3] = sv.w;
      al[4 * q + 0] = av.x; al[4 * q + 1] = av.y; al[4 * q + 2] = av.z; al[4 * q + 3] = av.w;
      be[4 * q + 0] = bv.x; be[4 * q + 1] = bv.y; be[4 * q + 2] = bv.z; be[4 * q + 3] = bv.w;
      pf[4 * q + 0] = pv.x; pf[4 * q + 1] = pv.y; pf[4 * q + 2] = pv.z; pf[4 * q + 3] = pv.w;
      if constexpr (TAIL) {
        if (warp >= 2) {
          const float4 tv = MINB == 1 ? ldnc4(alpha2 + c0 + 4 * q) : __ldg(reinterpret_cast<const float4*>(alpha2 + c0 + 4 * q));
          a2[4 * q + 0] = tv.x; a2[4 * q + 1] = tv.y; a2[4 * q + 2] = tv.z; a2[4 * q + 3] = tv.w;
        }
      }
    }
  };
  if constexpr (PF) {
    asm volatile("prefetch.global.L1 [%0];" ::"l"(s_in + row_off));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(s_in + row_off + 8));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(alpha1 + c0));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(beta1 + c0));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(pre_ffn_w + c0));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(alpha1 + c0 + 8));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(beta1 + c0 + 8));
    asm volatile("prefetch.global.L1 [%0];" ::"l"(pre_ffn_w + c0 + 8));
    if constexpr (TAIL) {
      if (warp >= 2) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(alpha2 + c0));
        asm volatile("prefetch.global.L1 [%0];" ::"l"(alpha2 + c0 + 8));
      }
    }
  } else {
    load_consts();
    if constexpr (MINB == 1) __syncthreads();
  }
  if constexpr (TRIG == 1) pdl_trigger();
  if (tid == 0) DIAG((int)gridDim.x, 2);
  if (wait_pdl) pdl_wait();
  if (tid == 0) {
    glue_probe(2);
    CTA_REC(1, 2);
    DIAG((int)gridDim.x, 3);
  }
  if constexpr (TRIG == 2) pdl_trigger();
  if constexpr (PF) load_consts();
  const uint4 a_raw0 = __ldcg(reinterpret_cast<const uint4*>(a + row_off));
  const uint4 a_raw1 = __ldcg(reinterpret_cast<const uint4*>(a + row_off + 8));
  const __nv_bfloat16* av0 = reinterpret_cast<const __nv_bfloat16*>(&a_raw0);
  const __nv_bfloat16* av1 = reinterpret_cast<const __nv_bfloat16*>(&a_raw1);
  float af[16];
  float ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    af[i] = __bfloat162float(av0[i]);
    af[i + 8] = __bfloat162float(av1[i]);
    ss1 = fmaf(af[i], af[i], ss1);
    ss1 = fmaf(af[i + 8], af[i + 8], ss1);
  }
  if (tid == 0) glue_probe(3);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, d);
  if (lane == 0) s_red[0][warp] = ss1;
  __syncthreads();
  if (tid == 0) glue_probe(4);
  if constexpr (TRIG == 3) pdl_trigger();
  float tot1 = 0.f;
#pragma unroll
  for (int w = 0; w < BOUND_THREADS / 32; ++w) tot1 += s_red[0][w];
  const float rrms1 = rsqrtf(tot1 * (1.0f / BOUND_D) + 1e-8f);
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    sf[i] = al[i] * sf[i] + be[i] * (af[i] * rrms1);
    ss2 = fmaf(sf[i], sf[i], ss2);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    *reinterpret_cast<float4*>(s_out + row_off + 4 * q) =
        make_float4(sf[4 * q + 0], sf[4 * q + 1], sf[4 * q + 2], sf[4 * q + 3]);
  }
  if constexpr (TAIL) {
    if (warp >= 2) {
      const float tp = bnd_tail_partial(a2, sf);
      if (lane == 0 && !kBnd21Fault) tail[t * 16 + warp] = tp;
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, d);
  if (lane == 0) s_red[1][warp] = ss2;
  __syncthreads();
  if (tid == 0) glue_probe(6);
  float tot2 = 0.f;
#pragma unroll
  for (int w = 0; w < BOUND_THREADS / 32; ++w) tot2 += s_red[1][w];
  const float rrms2 = rsqrtf(tot2 * (1.0f / BOUND_D) + 1e-5f);
  uint4 ho0, ho1;
  __nv_bfloat16* hov0 = reinterpret_cast<__nv_bfloat16*>(&ho0);
  __nv_bfloat16* hov1 = reinterpret_cast<__nv_bfloat16*>(&ho1);
  float hv[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = 4 * q + j;
      hv[idx] = sf[idx] * rrms2 * pf[idx];
      const __nv_bfloat16 val = __float2bfloat16_rn(hv[idx]);
      if (idx < 8) hov0[idx] = val;
      else hov1[idx - 8] = val;
    }
  }
  *reinterpret_cast<uint4*>(h_out + row_off) = ho0;
  *reinterpret_cast<uint4*>(h_out + row_off + 8) = ho1;
  if (hf_out != nullptr) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<float4*>(hf_out + row_off + 4 * q) = make_float4(hv[4 * q], hv[4 * q + 1], hv[4 * q + 2], hv[4 * q + 3]);
  }
  if (hp_out != nullptr) bnd_planes(hv, hp_out + row_off, (size_t)gridDim.x * BOUND_D, hp_n);
  __syncthreads();
  if constexpr (PUBLISH) {
    if (tid == 0) red_release_add(h_flag, 1);
  }
  if (tid == 0) {
    glue_probe(7);
    CTA_REC(1, 3);
    DIAG((int)gridDim.x, 4);
  }
  if constexpr (TRIG == 0) pdl_trigger();
}
constexpr int POOL_D = 4096;
constexpr int ROUTE_THREADS = 512;
constexpr int RP_LD = 4608;
struct RpAlign {
  int* sorted;
  int* bexp;
  int* arrive;
  int LC, BT, maxb, lpt, hot_t;
};
constexpr int RCNT_NW = 16;
__device__ __forceinline__ void rcnt_add(int* rcnt, int out_idx, int lid) {
  const int E = static_cast<int>(gridDim.x) * 8, CH = ((E + RCNT_NW * 32 - 1) / (RCNT_NW * 32)) * 32;
  if (lid < 32) atomicAdd(rcnt + (out_idx / CH) * 32 + lid, 1);
}
template <bool ALIGN, bool HOT, bool SEL = false, bool BLK = false>
__global__ void __launch_bounds__(ROUTE_THREADS, 2) pooler_route_epilogue_kernel(
    const float* __restrict__ c,
    const __nv_bfloat16* __restrict__ pre_expert_w,
    const float* __restrict__ router_bias,
    const int* __restrict__ local_start_ptr,
    __nv_bfloat16* __restrict__ p_out,
    int* __restrict__ topk_ids,
    int* __restrict__ local_ids,
    float* __restrict__ topk_weights,
    int* __restrict__ g2f_cnt,
    float router_scale,
    int wait_pdl,
    RpAlign al,
    int* __restrict__ rr_flag,
    int* __restrict__ rcnt) {
  __shared__ float s_red[ROUTE_THREADS / 32];
  __shared__ float s_biased[256];
  __shared__ float s_score[256];
  __shared__ __align__(16) float s_wmax[8];
  __shared__ int s_nc;
  __shared__ __align__(16) float s_cv[256];
  __shared__ __align__(16) int s_ci[256];
  __shared__ float s_sel[8];
  __shared__ int s_sel_id[8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ca = BLK ? tid * 4 : tid * 8, cb = BLK ? POOL_D / 2 + tid * 4 : tid * 8 + 4;
  const float* crow = c + static_cast<size_t>(t) * RP_LD;
  const float4 ew0 = nw4(pre_expert_w + ca);
  const float4 ew1 = nw4(pre_expert_w + cb);
  const float bias = tid < 256 ? __ldg(router_bias + tid) : 0.f;
  const int ls = tid < 32 ? __ldg(local_start_ptr) : 0;
  if constexpr (SEL) {
    if (tid == 0) s_nc = 0;
    if (tid < 256) s_cv[tid] = -INFINITY;
  }
  if (wait_pdl) pdl_wait();
  if (t == 0 && tid < 64) g2f_cnt[tid * 32] = 0;
  if (t == 0 && tid == 64 && rr_flag) *rr_flag = 0;
  const float4 c_lo = __ldcg(reinterpret_cast<const float4*>(crow + ca));
  const float4 c_hi = __ldcg(reinterpret_cast<const float4*>(crow + cb));
  const float raw[8] = {c_lo.x, c_lo.y, c_lo.z, c_lo.w, c_hi.x, c_hi.y, c_hi.z, c_hi.w};
  float pf[8];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pf[i] = __bfloat162float(__float2bfloat16_rn(raw[i]));
    ss = fmaf(pf[i], pf[i], ss);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  if (lane == 0) s_red[warp] = ss;
  float score = 0.f, biased = 0.f;
  if (tid < 256) {
    float logit = 0.f;
    logit += __ldcg(crow + POOL_D + tid);
    logit += __ldcg(crow + POOL_D + 256 + tid);
    score = 1.0f / (1.0f + expf(-logit * router_scale));
    biased = score + bias;
    s_score[tid] = score;
    s_biased[tid] = biased;
    if constexpr (SEL) {
      float mx = biased;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
      if (lane == 0) s_wmax[warp] = mx;
    }
  }
  __syncthreads();
  pdl_trigger();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < ROUTE_THREADS / 32; ++w) tot += s_red[w];
  const float rrms = rsqrtf(tot * (1.0f / POOL_D) + 1e-5f);
  const float ew[8] = {ew0.x, ew0.y, ew0.z, ew0.w, ew1.x, ew1.y, ew1.z, ew1.w};
  uint4 po;
  __nv_bfloat16* pov = reinterpret_cast<__nv_bfloat16*>(&po);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pov[i] = __float2bfloat16_rn(pf[i] * rrms * ew[i]);
  }
  __nv_bfloat16* prow = p_out + static_cast<size_t>(t) * POOL_D;
  if constexpr (BLK) {
    *reinterpret_cast<uint2*>(prow + ca) = make_uint2(po.x, po.y);
    *reinterpret_cast<uint2*>(prow + cb) = make_uint2(po.z, po.w);
  } else {
    *reinterpret_cast<uint4*>(prow + ca) = po;
  }
  if constexpr (SEL) {
    const float4 m0 = reinterpret_cast<const float4*>(s_wmax)[0], m1 = reinterpret_cast<const float4*>(s_wmax)[1];
    const float th = fminf(fminf(fminf(m0.x, m0.y), fminf(m0.z, m0.w)), fminf(fminf(m1.x, m1.y), fminf(m1.z, m1.w)));
    const bool cand = tid < 256 && biased >= th;
    if (cand) {
      const int k = atomicAdd(&s_nc, 1);
      s_cv[k] = biased;
      s_ci[k] = tid;
    }
    __syncthreads();
    if (cand) {
      const int nc4 = (s_nc + 3) >> 2;
      int r = 0;
#pragma unroll 2
      for (int k = 0; k < nc4; ++k) {
        const float4 v = reinterpret_cast<const float4*>(s_cv)[k];
        const int4 id = reinterpret_cast<const int4*>(s_ci)[k];
        r += (v.x > biased || (v.x == biased && id.x < tid)) + (v.y > biased || (v.y == biased && id.y < tid)) +
             (v.z > biased || (v.z == biased && id.z < tid)) + (v.w > biased || (v.w == biased && id.w < tid));
      }
      if (r < 8) {
        s_sel[r] = score;
        s_sel_id[r] = tid;
      }
    }
    __syncthreads();
    if (tid < 8) {
      const float w_sum = ((s_sel[0] + s_sel[4]) + (s_sel[2] + s_sel[6])) + ((s_sel[1] + s_sel[5]) + (s_sel[3] + s_sel[7]));
      const int id = s_sel_id[tid];
      const int out_idx = t * 8 + tid;
      topk_ids[out_idx] = id;
      local_ids[out_idx] = (id - ls) & 255;
      topk_weights[out_idx] = s_sel[tid] / (w_sum + 1e-15f);
      if (rcnt) rcnt_add(rcnt, out_idx, (id - ls) & 255);
    }
  } else if (tid < 32) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s_biased[tid + 32 * i];
    int my_id = 0;
    float my_score = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float best_v = v[0];
      int best_id = tid;
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        if (v[i] > best_v) {
          best_v = v[i];
          best_id = tid + 32 * i;
        }
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oid = __shfl_xor_sync(0xffffffffu, best_id, d);
        if (ov > best_v || (ov == best_v && oid < best_id)) {
          best_v = ov;
          best_id = oid;
        }
      }
      if (tid == k) {
        my_id = best_id;
        my_score = s_score[best_id];
      }
      if ((best_id & 31) == tid) {
        v[best_id >> 5] = -INFINITY;
      }
    }
    float w_sum = my_score;
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 4);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 2);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 1);
    if (tid < 8) {
      const int out_idx = t * 8 + tid;
      topk_ids[out_idx] = my_id;
      local_ids[out_idx] = (my_id - ls) & 255;
      topk_weights[out_idx] = my_score / (w_sum + 1e-15f);
      if (rcnt) rcnt_add(rcnt, out_idx, (my_id - ls) & 255);
    }
  }
  if constexpr (ALIGN) {
    __shared__ int s_last;
    if (tid < 8) __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(al.arrive, 1) == static_cast<int>(gridDim.x) - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid == 0) *al.arrive = 0;
    moe_ns::align_body<HOT>(local_ids, static_cast<int>(gridDim.x) * 8, 0, al.LC, al.BT, al.maxb, al.sorted, al.bexp,
                            al.lpt, al.hot_t);
  }
}
template <int GKS>
__global__ void __launch_bounds__(ROUTE_THREADS, 2) pre_expert_norm_kernel(
    const float* __restrict__ proj_part,
    const __nv_bfloat16* __restrict__ p_raw,
    const __nv_bfloat16* __restrict__ pre_expert_w,
    __nv_bfloat16* __restrict__ p_out,
    int M,
    int wait_pdl,
    int early_trigger) {
  __shared__ float s_red[ROUTE_THREADS / 32];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 8;
  const size_t p_off = static_cast<size_t>(t) * POOL_D + c0;
  const float4 ew0 = nw4(pre_expert_w + c0);
  const float4 ew1 = nw4(pre_expert_w + c0 + 4);
  if (early_trigger) pdl_trigger();
  if (wait_pdl) pdl_wait();
  float pf[8];
  if constexpr (GKS == 2) {
    const size_t MN = static_cast<size_t>(M) * POOL_D;
    const float4 v0_0 = __ldcg(reinterpret_cast<const float4*>(proj_part + p_off));
    const float4 v0_1 = __ldcg(reinterpret_cast<const float4*>(proj_part + p_off + 4));
    const float4 v1_0 = __ldcg(reinterpret_cast<const float4*>(proj_part + MN + p_off));
    const float4 v1_1 = __ldcg(reinterpret_cast<const float4*>(proj_part + MN + p_off + 4));
    pf[0] = __bfloat162float(__float2bfloat16_rn(v0_0.x + v1_0.x));
    pf[1] = __bfloat162float(__float2bfloat16_rn(v0_0.y + v1_0.y));
    pf[2] = __bfloat162float(__float2bfloat16_rn(v0_0.z + v1_0.z));
    pf[3] = __bfloat162float(__float2bfloat16_rn(v0_0.w + v1_0.w));
    pf[4] = __bfloat162float(__float2bfloat16_rn(v0_1.x + v1_1.x));
    pf[5] = __bfloat162float(__float2bfloat16_rn(v0_1.y + v1_1.y));
    pf[6] = __bfloat162float(__float2bfloat16_rn(v0_1.z + v1_1.z));
    pf[7] = __bfloat162float(__float2bfloat16_rn(v0_1.w + v1_1.w));
  } else {
    const uint4 praw = __ldcg(reinterpret_cast<const uint4*>(p_raw + p_off));
    const __nv_bfloat16* pv = reinterpret_cast<const __nv_bfloat16*>(&praw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      pf[i] = __bfloat162float(pv[i]);
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ss = fmaf(pf[i], pf[i], ss);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < ROUTE_THREADS / 32; ++w) tot += s_red[w];
  const float rrms = rsqrtf(tot * (1.0f / POOL_D) + 1e-5f);
  const float ew[8] = {ew0.x, ew0.y, ew0.z, ew0.w, ew1.x, ew1.y, ew1.z, ew1.w};
  uint4 po;
  __nv_bfloat16* pov = reinterpret_cast<__nv_bfloat16*>(&po);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pov[i] = __float2bfloat16_rn(pf[i] * rrms * ew[i]);
  }
  *reinterpret_cast<uint4*>(p_out + p_off) = po;
}
template <int GKS, bool MIDP = false>
__global__ void __launch_bounds__(256, 4) route_standalone_kernel(
    const float* __restrict__ router_part,
    const float* __restrict__ router_bias,
    const int* __restrict__ local_start_ptr,
    int* __restrict__ topk_ids,
    int* __restrict__ local_ids,
    float* __restrict__ topk_weights,
    float* __restrict__ top8_biased,
    float* __restrict__ top8_scores,
    int* __restrict__ ninth_ids,
    float* __restrict__ ninth_biased,
    float* __restrict__ ninth_scores,
    int* __restrict__ g2f_cnt,
    int T,
    float router_scale,
    int wait_pdl,
    int* __restrict__ cnt,
    int nr_total,
    int early_trigger,
    int* __restrict__ rr_flag,
    unsigned long long* __restrict__ mid_ids) {
  __shared__ float s_biased[256];
  __shared__ float s_score[256];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (t == 0 && tid < 64 && g2f_cnt) {
    g2f_cnt[tid * 32] = 0;
  }
  if (t == 0 && tid == 64 && rr_flag) *rr_flag = 0;
  const float bias = __ldg(router_bias + tid);
  const int ls = tid < 32 ? __ldg(local_start_ptr) : 0;
  if (cnt != nullptr) {
    pdl_trigger();
    if (tid == 0) {
      const int e = atomicAdd(cnt + CNT_RT, 1) / (int)gridDim.x;
      wait_reach(cnt + CNT_RDONE, (e + 1) * nr_total, (int)gridDim.x);
      glue_probe(14);
    }
    __syncthreads();
  } else {
    if (early_trigger) pdl_trigger();
    if (wait_pdl) pdl_wait();
  }
  float logit = 0.f;
  const size_t r_stride = static_cast<size_t>(T) * 256;
  const float* rp = router_part + static_cast<size_t>(t) * 256 + tid;
#pragma unroll
  for (int s = 0; s < GKS; ++s) {
    logit += __ldcg(rp + s * r_stride);
  }
  const float score = 1.0f / (1.0f + expf(-logit * router_scale));
  s_score[tid] = score;
  s_biased[tid] = score + bias;
  __syncthreads();
  if (tid < 32) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = s_biased[tid + 32 * i];
    int my_id = 0;
    float my_score = 0.f;
    float my_biased = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float best_v = v[0];
      int best_id = tid;
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        if (v[i] > best_v) {
          best_v = v[i];
          best_id = tid + 32 * i;
        }
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oid = __shfl_xor_sync(0xffffffffu, best_id, d);
        if (ov > best_v || (ov == best_v && oid < best_id)) {
          best_v = ov;
          best_id = oid;
        }
      }
      if (tid == k) {
        my_id = best_id;
        my_score = s_score[best_id];
        my_biased = best_v;
      }
      if ((best_id & 31) == tid) {
        v[best_id >> 5] = -INFINITY;
      }
    }
    float w_sum = my_score;
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 4);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 2);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 1);
    if (tid == 0) glue_probe(15);
    if (tid < 8) {
      const int out_idx = t * 8 + tid;
      topk_ids[out_idx] = my_id;
      local_ids[out_idx] = (my_id - ls) & 255;
      topk_weights[out_idx] = my_score / (w_sum + 1e-15f);
      if (top8_biased) top8_biased[out_idx] = my_biased;
      if (top8_scores) top8_scores[out_idx] = my_score;
    } else if (tid == 8 && ninth_ids) {
      ninth_ids[t] = my_id;
      ninth_biased[t] = my_biased;
      ninth_scores[t] = my_score;
    }
    if (MIDP) {
      unsigned long long pk = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        pk |= (unsigned long long)(unsigned)__shfl_sync(0xffffffffu, (my_id - ls) & 255, k) << (8 * k);
      if (tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(mid_ids + t), "l"(pk) : "memory");
    }
  }
}
template <bool FFN>
__global__ void __launch_bounds__(BOUND_THREADS, 1) bnd_blk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ s_in,
    const float* __restrict__ k0,
    const float* __restrict__ k1,
    const float* __restrict__ k2, const float* __restrict__ k3, float* __restrict__ s_out,
    __nv_bfloat16* __restrict__ out) {
  __shared__ float s_red1[BOUND_THREADS / 32], s_red2[BOUND_THREADS / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t row = static_cast<size_t>(blockIdx.x) * BOUND_D;
  float ka[16], kb[16], kc[16], kd[16], sv[16], xv[16];
  auto put4 = [](float* v, float4 w) { v[0] = w.x; v[1] = w.y; v[2] = w.z; v[3] = w.w; };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int c = 2048 * q + 4 * tid;
    if constexpr (FFN) put4(ka + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k0) + c));
    else put4(ka + 4 * q, __ldg(reinterpret_cast<const float4*>(k0 + c)));
    put4(kb + 4 * q, __ldg(reinterpret_cast<const float4*>(k1 + c)));
    if constexpr (FFN) put4(kc + 4 * q, __ldg(reinterpret_cast<const float4*>(k2 + c)));
    else put4(kc + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k2) + c));
    if constexpr (FFN) put4(kd + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k3) + c));
    put4(sv + 4 * q, __ldcs(reinterpret_cast<const float4*>(s_in + row + c)));
    const uint2 r = __ldcg(reinterpret_cast<const uint2*>(x + row + c));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
    xv[4 * q] = f0.x; xv[4 * q + 1] = f0.y; xv[4 * q + 2] = f1.x; xv[4 * q + 3] = f1.y;
  }
  float ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float v = FFN ? xv[i] * ka[i] : xv[i];
    ss1 = fmaf(v, v, ss1);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, d);
  if (lane == 0) s_red1[warp] = ss1;
  __syncthreads();
  float tot1 = 0.f;
#pragma unroll
  for (int w = 0; w < BOUND_THREADS / 32; ++w) tot1 += s_red1[w];
  const float rrms1 = rsqrtf(tot1 * (1.0f / BOUND_D) + 1e-8f);
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float v;
    if constexpr (FFN) {
      const float ff = xv[i] * ka[i];
      v = kb[i] * sv[i];
      v += kc[i] * (ff * rrms1);
    } else {
      v = ka[i] * sv[i] + kb[i] * (xv[i] * rrms1);
    }
    sv[i] = v;
    ss2 = fmaf(v, v, ss2);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q)
    __stcs(reinterpret_cast<float4*>(s_out + row + 2048 * q + 4 * tid),
           make_float4(sv[4 * q], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, d);
  if (lane == 0) s_red2[warp] = ss2;
  __syncthreads();
  float tot2 = 0.f;
#pragma unroll
  for (int w = 0; w < BOUND_THREADS / 32; ++w) tot2 += s_red2[w];
  const float rrms2 = rsqrtf(tot2 * (1.0f / BOUND_D) + 1e-5f);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    __nv_bfloat16 o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) o[e] = __float2bfloat16_rn(sv[4 * q + e] * rrms2 * (FFN ? kd[4 * q + e] : kc[4 * q + e]));
    *reinterpret_cast<uint2*>(out + row + 2048 * q + 4 * tid) = *reinterpret_cast<const uint2*>(o);
  }
  if constexpr (!FFN) pdl_trigger();
}
template <bool FFN, bool FIT, int NTH = 512, int TRIG = 0>
__global__ void __launch_bounds__(NTH, 1) __maxnreg__((NTH > 512 ? 64 : (FIT ? 80 : 255))) bnd_blk_pdl_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ s_in, const float* __restrict__ k0,
    const float* __restrict__ k1, const float* __restrict__ k2, const float* __restrict__ k3, float* __restrict__ s_out,
    __nv_bfloat16* __restrict__ out) {
  constexpr int NQ = BOUND_D / (4 * NTH);
  constexpr int NE = 4 * NQ;
  constexpr int QS = 4 * NTH;
  constexpr int NW = NTH / 32;
  constexpr bool LATE = FIT || NTH > 512;
  static_assert(TRIG == 0 || (TRIG == 2 && !FFN), "bnd_blk_pdl_kernel: TRIG 2 is the attention boundary's (BND-31)");
  __shared__ float s_red1[NW], s_red2[NW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t row = static_cast<size_t>(blockIdx.x) * BOUND_D;
  float ka[NE], kb[NE], kc[NE], kd[NE], sv[NE], xv[NE];
  auto put4 = [](float* v, float4 w) { v[0] = w.x; v[1] = w.y; v[2] = w.z; v[3] = w.w; };
  auto ldv4 = [](const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
  };
  auto ld_s = [&]() {
#pragma unroll
    for (int q = 0; q < NQ; ++q) put4(sv + 4 * q, __ldcs(reinterpret_cast<const float4*>(s_in + row + QS * q + 4 * tid)));
  };
  auto ld_last = [&](float* v, const float* k) {
#pragma unroll
    for (int q = 0; q < NQ; ++q) put4(v + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k) + QS * q + 4 * tid));
  };
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const int c = QS * q + 4 * tid;
    if constexpr (FFN) put4(ka + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k0) + c));
    else put4(ka + 4 * q, ldv4(k0 + c));
    put4(kb + 4 * q, ldv4(k1 + c));
    if constexpr (FFN) put4(kc + 4 * q, ldv4(k2 + c));
    else if (!LATE) put4(kc + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k2) + c));
    if (FFN && !LATE) put4(kd + 4 * q, nw4(reinterpret_cast<const __nv_bfloat16*>(k3) + c));
    if constexpr (TRIG == 2) put4(sv + 4 * q, ldv4(s_in + row + c));
  }
  __syncthreads();
  pdl_wait();
  if constexpr (TRIG == 2) pdl_trigger();
  if (!FFN || !FIT) {
    if constexpr (TRIG != 2) ld_s();
  }
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const uint2 r = __ldcg(reinterpret_cast<const uint2*>(x + row + QS * q + 4 * tid));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
    xv[4 * q] = f0.x; xv[4 * q + 1] = f0.y; xv[4 * q + 2] = f1.x; xv[4 * q + 3] = f1.y;
  }
  float ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < NE; ++i) {
    if constexpr (FFN) xv[i] = xv[i] * ka[i];
    ss1 = fmaf(xv[i], xv[i], ss1);
  }
  if constexpr (FFN && FIT) ld_s();
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, d);
  if (lane == 0) s_red1[warp] = ss1;
  __syncthreads();
  float tot1 = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) tot1 += s_red1[w];
  const float rrms1 = rsqrtf(tot1 * (1.0f / BOUND_D) + 1e-8f);
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < NE; ++i) {
    float v;
    if constexpr (FFN) {
      v = kb[i] * sv[i];
      v += kc[i] * (xv[i] * rrms1);
    } else {
      v = ka[i] * sv[i] + kb[i] * (xv[i] * rrms1);
    }
    sv[i] = v;
    ss2 = fmaf(v, v, ss2);
  }
  float* const kl = FFN ? kd : kc;
  if constexpr (LATE) ld_last(kl, FFN ? k3 : k2);
#pragma unroll
  for (int q = 0; q < NQ; ++q)
    __stcs(reinterpret_cast<float4*>(s_out + row + QS * q + 4 * tid),
           make_float4(sv[4 * q], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, d);
  if (lane == 0) s_red2[warp] = ss2;
  __syncthreads();
  float tot2 = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) tot2 += s_red2[w];
  const float rrms2 = rsqrtf(tot2 * (1.0f / BOUND_D) + 1e-5f);
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    __nv_bfloat16 o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) o[e] = __float2bfloat16_rn(sv[4 * q + e] * rrms2 * kl[4 * q + e]);
    *reinterpret_cast<uint2*>(out + row + QS * q + 4 * tid) = *reinterpret_cast<const uint2*>(o);
  }
  if constexpr (!FFN && TRIG == 0) pdl_trigger();
}
template <bool FFN>
bool bnd_stage_launch(int code, const torch::Tensor& x, const torch::Tensor& s_in, const float* k0, const float* k1,
                      const float* k2, const float* k3, torch::Tensor& s_out, torch::Tensor& out) {
  const int T = s_in.size(0);
  if (code == 3) {
    if (x.size(1) != BOUND_D) return false;
    launch_k(false, bnd_blk_kernel<FFN>, dim3(T), dim3(BOUND_THREADS), 0,
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), s_in.data_ptr<float>(), k0, k1, k2, k3,
             s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    return true;
  }
  if (code == 5 || code == 6) {
    if (x.size(1) != BOUND_D) return false;
    launch_k(true, code == 6 ? bnd_blk_pdl_kernel<FFN, true> : bnd_blk_pdl_kernel<FFN, false>, dim3(T),
             dim3(BOUND_THREADS), 0, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), s_in.data_ptr<float>(), k0,
             k1, k2, k3, s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    return true;
  }
  if (code == 7) {
    if constexpr (FFN) {
      if (x.size(1) != BOUND_D) return false;
      launch_k(true, bnd_blk_pdl_kernel<true, false, 1024>, dim3(T), dim3(1024), 0,
               reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), s_in.data_ptr<float>(), k0, k1, k2, k3,
               s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
      return true;
    }
    return false;
  }
  if (code == 8 || code == 9) {
    if constexpr (!FFN) {
      if (x.size(1) != BOUND_D) return false;
      if (code == 8)
        launch_k(true, bnd_blk_pdl_kernel<false, true, 512, 2>, dim3(T), dim3(512), 0,
                 reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), s_in.data_ptr<float>(), k0, k1, k2, k3,
                 s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
      else
        launch_k(true, bnd_blk_pdl_kernel<false, false, 1024, 2>, dim3(T), dim3(1024), 0,
                 reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), s_in.data_ptr<float>(), k0, k1, k2, k3,
                 s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
      return true;
    }
    return false;
  }
  return false;
}
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define BND_CL_OK 1
#else
#define BND_CL_OK 0
#endif
__device__ __forceinline__ int bnd_cl_rank() {
  uint32_t r = 0;
#if BND_CL_OK
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
#endif
  return static_cast<int>(r);
}
__device__ __forceinline__ int bnd_cl_id() {
  uint32_t r = 0;
#if BND_CL_OK
  asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r));
#endif
  return static_cast<int>(r);
}
__device__ __forceinline__ void bnd_cl_sync() {
#if BND_CL_OK
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void bnd_cl_wait() {
#if BND_CL_OK
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void bnd_cl_arrive_release() {
#if BND_CL_OK
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void bnd_cl_st(float* p, int rank, float v) {
#if BND_CL_OK
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(r), "f"(v) : "memory");
#else
  (void)p; (void)rank; (void)v;
#endif
}
template <int CL, bool TAIL = false>
__global__ void __launch_bounds__(BOUND_THREADS / CL) attn_boundary_bc_kernel(
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ s_in,
    const float* __restrict__ alpha1,
    const float* __restrict__ beta1,
    const __nv_bfloat16* __restrict__ pre_ffn_w,
    float* __restrict__ s_out,
    __nv_bfloat16* __restrict__ h_out,
    int wait_pdl,
    const float* __restrict__ alpha2,
    float* __restrict__ tail,
    float* __restrict__ hf_out,
    __nv_bfloat16* __restrict__ hp_out, int hp_n) {
  (void)alpha2;
  (void)tail;
  constexpr int NW = BOUND_THREADS / 32;
  __shared__ float red[2][NW];
  const int rank = bnd_cl_rank(), t = bnd_cl_id();
  const int tid = rank * (BOUND_THREADS / CL) + threadIdx.x, lane = threadIdx.x & 31;
  const int gw = tid >> 5;
  const int c0 = gw * 512 + lane * 4;
  const size_t row_off = static_cast<size_t>(t) * BOUND_D + c0;
  float sf[16], al[16], be[16], pf[16], a2[16];
  auto ldnc4 = [](const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
  };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 sv = ldnc4(s_in + row_off + 128 * q);
    const float4 av = ldnc4(alpha1 + c0 + 128 * q);
    const float4 bv = ldnc4(beta1 + c0 + 128 * q);
    const float4 pv = nw4(pre_ffn_w + c0 + 128 * q);
    sf[4 * q + 0] = sv.x; sf[4 * q + 1] = sv.y; sf[4 * q + 2] = sv.z; sf[4 * q + 3] = sv.w;
    al[4 * q + 0] = av.x; al[4 * q + 1] = av.y; al[4 * q + 2] = av.z; al[4 * q + 3] = av.w;
    be[4 * q + 0] = bv.x; be[4 * q + 1] = bv.y; be[4 * q + 2] = bv.z; be[4 * q + 3] = bv.w;
    pf[4 * q + 0] = pv.x; pf[4 * q + 1] = pv.y; pf[4 * q + 2] = pv.z; pf[4 * q + 3] = pv.w;
    if constexpr (TAIL) {
      if (gw >= 2) {
        const float4 tv = ldnc4(alpha2 + c0 + 128 * q);
        a2[4 * q + 0] = tv.x; a2[4 * q + 1] = tv.y; a2[4 * q + 2] = tv.z; a2[4 * q + 3] = tv.w;
      }
    }
  }
  bnd_cl_sync();
  if (wait_pdl) pdl_wait();
  if (tid == 0) glue_probe(2);
  pdl_trigger();
  float af[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint2 raw = __ldcg(reinterpret_cast<const uint2*>(a + row_off + 128 * q));
    const __nv_bfloat16* v = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) af[4 * q + j] = __bfloat162float(v[j]);
  }
  float ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ss1 = fmaf(af[i], af[i], ss1);
    ss1 = fmaf(af[i + 8], af[i + 8], ss1);
  }
  if (tid == 0) glue_probe(3);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, d);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < CL; ++r) bnd_cl_st(&red[0][gw], r, ss1);
  }
  bnd_cl_sync();
  if (tid == 0) glue_probe(4);
  float tot1 = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) tot1 += red[0][w];
  const float rrms1 = rsqrtf(tot1 * (1.0f / BOUND_D) + 1e-8f);
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    sf[i] = al[i] * sf[i] + be[i] * (af[i] * rrms1);
    ss2 = fmaf(sf[i], sf[i], ss2);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    *reinterpret_cast<float4*>(s_out + row_off + 128 * q) =
        make_float4(sf[4 * q + 0], sf[4 * q + 1], sf[4 * q + 2], sf[4 * q + 3]);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, d);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < CL; ++r) bnd_cl_st(&red[1][gw], r, ss2);
  }
  if constexpr (TAIL) {
    bnd_cl_arrive_release();
    if (gw >= 2) {
      const float tp = bnd_tail_partial(a2, sf);
      if (lane == 0 && !kBnd21Fault) tail[t * 16 + gw] = tp;
    }
    bnd_cl_wait();
  } else {
    bnd_cl_sync();
  }
  if (tid == 0) glue_probe(6);
  float tot2 = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) tot2 += red[1][w];
  const float rrms2 = rsqrtf(tot2 * (1.0f / BOUND_D) + 1e-5f);
  uint4 ho0, ho1;
  __nv_bfloat16* hov0 = reinterpret_cast<__nv_bfloat16*>(&ho0);
  __nv_bfloat16* hov1 = reinterpret_cast<__nv_bfloat16*>(&ho1);
  float hv[16];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = 4 * q + j;
      hv[idx] = sf[idx] * rrms2 * pf[idx];
      const __nv_bfloat16 val = __float2bfloat16_rn(hv[idx]);
      if (idx < 8) hov0[idx] = val;
      else hov1[idx - 8] = val;
    }
  }
  *reinterpret_cast<uint2*>(h_out + row_off) = make_uint2(ho0.x, ho0.y);
  *reinterpret_cast<uint2*>(h_out + row_off + 128) = make_uint2(ho0.z, ho0.w);
  *reinterpret_cast<uint2*>(h_out + row_off + 256) = make_uint2(ho1.x, ho1.y);
  *reinterpret_cast<uint2*>(h_out + row_off + 384) = make_uint2(ho1.z, ho1.w);
  if (hf_out != nullptr) {
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<float4*>(hf_out + row_off + 128 * q) = make_float4(hv[4 * q], hv[4 * q + 1], hv[4 * q + 2], hv[4 * q + 3]);
  }
  if (hp_out != nullptr) {
    const size_t ps = (size_t)(gridDim.x / CL) * BOUND_D;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      uint32_t p1[2], p2[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = 4 * q + 2 * j;
        const uint32_t h0 = pack_bf16x2(hv[i], hv[i + 1]);
        const float r0 = hv[i] - __uint_as_float(h0 << 16), r1 = hv[i + 1] - __uint_as_float(h0 & 0xffff0000u);
        p1[j] = pack_bf16x2(r0, r1);
        p2[j] = pack_bf16x2(r0 - __uint_as_float(p1[j] << 16), r1 - __uint_as_float(p1[j] & 0xffff0000u));
      }
      *reinterpret_cast<uint2*>(hp_out + row_off + 128 * q) = make_uint2(p1[0], p1[1]);
      if (hp_n > 1) *reinterpret_cast<uint2*>(hp_out + row_off + ps + 128 * q) = make_uint2(p2[0], p2[1]);
    }
  }
  if (tid == 0) glue_probe(7);
}
__global__ void __launch_bounds__(64) ffn_finish_kernel(
    const __nv_bfloat16* __restrict__ f_in,
    const float* __restrict__ s_in,
    const float* __restrict__ tail,
    const __nv_bfloat16* __restrict__ post_ffn_w,
    const float* __restrict__ alpha2,
    const float* __restrict__ beta2,
    const __nv_bfloat16* __restrict__ next_pre_attn_w,
    float* __restrict__ s_out,
    __nv_bfloat16* __restrict__ out,
    int wait_pdl) {
  __shared__ float s_red[2][2];
  __shared__ float s_tail[16];
  const int j = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int c0 = tid * 16;
  const size_t head_off = static_cast<size_t>(t) * BOUND_D + c0;
  const size_t own_off = head_off + 1024 * j;
  float pw[16], be[16], alh[16], al[16], nwv[16];
  auto ldnc4 = [](const float* p) {
    float4 v;
    asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
  };
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 hv = ldnc4(alpha2 + c0 + 4 * q);
    alh[4 * q + 0] = hv.x; alh[4 * q + 1] = hv.y; alh[4 * q + 2] = hv.z; alh[4 * q + 3] = hv.w;
    const float4 bv = ldnc4(beta2 + c0 + 4 * q);
    be[4 * q + 0] = bv.x; be[4 * q + 1] = bv.y; be[4 * q + 2] = bv.z; be[4 * q + 3] = bv.w;
    const float4 pv = nw4(post_ffn_w + c0 + 4 * q);
    pw[4 * q + 0] = pv.x; pw[4 * q + 1] = pv.y; pw[4 * q + 2] = pv.z; pw[4 * q + 3] = pv.w;
    const float4 nw = nw4(next_pre_attn_w + 1024 * j + c0 + 4 * q);
    nwv[4 * q + 0] = nw.x; nwv[4 * q + 1] = nw.y; nwv[4 * q + 2] = nw.z; nwv[4 * q + 3] = nw.w;
    if (j > 0) {
      const float4 av = ldnc4(alpha2 + 1024 * j + c0 + 4 * q);
      al[4 * q + 0] = av.x; al[4 * q + 1] = av.y; al[4 * q + 2] = av.z; al[4 * q + 3] = av.w;
    }
  }
  __syncthreads();
  if (wait_pdl) pdl_wait();
  float sh[16], so[16], fr[16];
  {
    const size_t f_off = static_cast<size_t>(t) * 1024 + c0;
    const uint4 f_raw0 = __ldcg(reinterpret_cast<const uint4*>(f_in + f_off));
    const uint4 f_raw1 = __ldcg(reinterpret_cast<const uint4*>(f_in + f_off + 8));
    const __nv_bfloat16* fv0 = reinterpret_cast<const __nv_bfloat16*>(&f_raw0);
    const __nv_bfloat16* fv1 = reinterpret_cast<const __nv_bfloat16*>(&f_raw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      fr[i] = __bfloat162float(fv0[i]);
      fr[i + 8] = __bfloat162float(fv1[i]);
    }
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const float4 sv4 = __ldcg(reinterpret_cast<const float4*>(s_in + head_off + 4 * q));
    sh[4 * q + 0] = sv4.x; sh[4 * q + 1] = sv4.y; sh[4 * q + 2] = sv4.z; sh[4 * q + 3] = sv4.w;
  }
  if (j > 0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float4 sv4 = __ldcg(reinterpret_cast<const float4*>(s_in + own_off + 4 * q));
      so[4 * q + 0] = sv4.x; so[4 * q + 1] = sv4.y; so[4 * q + 2] = sv4.z; so[4 * q + 3] = sv4.w;
    }
  }
  if (tid >= 2 && tid < 16) s_tail[tid] = __ldcg(tail + t * 16 + tid);
  float sv[16];
  if (j > 0) {
#pragma unroll
    for (int i = 0; i < 16; ++i) sv[i] = al[i] * so[i];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<float4*>(s_out + own_off + 4 * q) =
          make_float4(sv[4 * q + 0], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]);
  }
  float ff[16];
  float ss1 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    ff[i] = fr[i] * pw[i];
    ss1 = fmaf(ff[i], ff[i], ss1);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss1 += __shfl_xor_sync(0xffffffffu, ss1, d);
  if (lane == 0) s_red[0][warp] = ss1;
  __syncthreads();
  const float tot1 = s_red[0][0] + s_red[0][1];
  const float rrms1 = rsqrtf(tot1 * (1.0f / BOUND_D) + 1e-8f);
  float vh[16];
  float ss2 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float v = __fmul_rn(alh[i], sh[i]);
    v = __fmaf_rn(be[i], __fmul_rn(ff[i], rrms1), v);
    vh[i] = v;
    ss2 = fmaf(v, v, ss2);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, d);
  if (lane == 0) s_red[1][warp] = ss2;
  __syncthreads();
  if (j == 0) {
#pragma unroll
    for (int i = 0; i < 16; ++i) sv[i] = vh[i];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      *reinterpret_cast<float4*>(s_out + own_off + 4 * q) =
          make_float4(sv[4 * q + 0], sv[4 * q + 1], sv[4 * q + 2], sv[4 * q + 3]);
  }
  float tot2 = 0.f;
  tot2 += s_red[1][0];
  tot2 += s_red[1][1];
#pragma unroll
  for (int w = 2; w < BOUND_THREADS / 32; ++w) tot2 += s_tail[w];
  const float rrms2 = rsqrtf(tot2 * (1.0f / BOUND_D) + 1e-5f);
  uint4 oo0, oo1;
  __nv_bfloat16* oov0 = reinterpret_cast<__nv_bfloat16*>(&oo0);
  __nv_bfloat16* oov1 = reinterpret_cast<__nv_bfloat16*>(&oo1);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float n[4];
    n[0] = nwv[4 * q]; n[1] = nwv[4 * q + 1]; n[2] = nwv[4 * q + 2]; n[3] = nwv[4 * q + 3];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int idx = 4 * q + jj;
      const __nv_bfloat16 val = __float2bfloat16_rn(sv[idx] * rrms2 * n[jj]);
      if (idx < 8) oov0[idx] = val;
      else oov1[idx - 8] = val;
    }
  }
  *reinterpret_cast<uint4*>(out + own_off) = oo0;
  *reinterpret_cast<uint4*>(out + own_off + 8) = oo1;
}
template <typename... Params, typename... Args>
void launch_cl(bool pdl, int cl, void (*kern)(Params...), dim3 grid, dim3 block, Args... args) {
  if (cl > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cl;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl && pdl_supported() ? 2 : 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, static_cast<Params>(args)...));
}
__device__ __forceinline__ uint32_t sl_su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void sl_mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\nW_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W_%=;\n\t}" ::"r"(
          sl_su32(bar)),
      "r"(parity)
      : "memory");
}
template <int BM, int T, int KC, bool EARLY, int NB = 0>
__global__ void __launch_bounds__(256, T == 2 ? 2 : 1) sl_kernel(const unsigned char* __restrict__ W,
                                                                 const __nv_bfloat16* x, __nv_bfloat16* __restrict__ out,
                                                                 int M, int N, int nb_arg) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  constexpr int NJ = BM == 1 ? 1 : BM / 8;
  constexpr int REC = 2048, K = KC * 64, ROWS = T * 16;
  constexpr uint32_t CTA_BYTES = T * KC * REC;
  const int nb = NB ? NB : nb_arg;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  unsigned char* sm = smem_raw + ((128 - (sl_su32(smem_raw) & 127)) & 127);
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + CTA_BYTES);
  const uint32_t wsm = sl_su32(sm);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  if (tid == 0) {
    const uint32_t piece = CTA_BYTES / nb;
    const unsigned char* src = W + (size_t)blockIdx.x * CTA_BYTES;
    for (int i = 0; i < nb; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sl_su32(&bar[i])) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < nb; ++i) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(sl_su32(&bar[i])), "r"(piece)
                   : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                       wsm + i * piece),
                   "l"(src + (size_t)i * piece), "r"(piece), "r"(sl_su32(&bar[i]))
                   : "memory");
    }
  }
  if (EARLY) pdl_trigger();
  uint32_t b[KC / 8][NJ][8];
  pdl_wait();
#pragma unroll
  for (int j = 0; j < KC / 8; ++j)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      const int tok = nj * 8 + g;
      uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
      if (tok < M) {
        const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)tok * K + (warp + 8 * j) * 64 + t * 16);
        v0 = __ldcg(p);
        v1 = __ldcg(p + 1);
      }
      b[j][nj][0] = v0.x, b[j][nj][1] = v0.y, b[j][nj][2] = v0.z, b[j][nj][3] = v0.w;
      b[j][nj][4] = v1.x, b[j][nj][5] = v1.y, b[j][nj][6] = v1.z, b[j][nj][7] = v1.w;
    }
  __syncthreads();
  float acc[T][NJ][4];
#pragma unroll
  for (int i = 0; i < T * NJ; ++i)
    acc[i / NJ][i % NJ][0] = acc[i / NJ][i % NJ][1] = acc[i / NJ][i % NJ][2] = acc[i / NJ][i % NJ][3] = 0.f;
  const int L = T * KC / nb;
#pragma unroll
  for (int tt = 0; tt < T; ++tt)
#pragma unroll
    for (int j = 0; j < KC / 8; ++j) {
      const int r = tt * KC + warp + 8 * j;
      sl_mbar_wait(&bar[r / L], 0);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t a[4];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                     : "r"(wsm + r * REC + kt * 512 + lane * 16));
#pragma unroll
        for (int nj = 0; nj < NJ; ++nj) mma_bf16(acc[tt][nj], a, b[j][nj][2 * kt], b[j][nj][2 * kt + 1]);
      }
    }
  if (!EARLY) pdl_trigger();
  __syncthreads();
  float* red = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int tt = 0; tt < T; ++tt)
#pragma unroll
    for (int nj = 0; nj < NJ; ++nj) {
      const int c0 = nj * 8 + 2 * t, r0 = tt * 16 + g;
      float* p = red + (warp * BM) * ROWS;
      if (BM == 1) {
        if (t == 0) p[r0] = acc[tt][nj][0], p[r0 + 8] = acc[tt][nj][2];
      } else {
        p[c0 * ROWS + r0] = acc[tt][nj][0];
        p[(c0 + 1) * ROWS + r0] = acc[tt][nj][1];
        p[c0 * ROWS + r0 + 8] = acc[tt][nj][2];
        p[(c0 + 1) * ROWS + r0 + 8] = acc[tt][nj][3];
      }
    }
  __syncthreads();
#pragma unroll
  for (int q = 0; q < (ROWS * BM + 255) / 256; ++q) {
    const int i = tid + q * 256, tok = i / ROWS, row = i % ROWS;
    if (tok < M) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) s += red[(w * BM + tok) * ROWS + row];
      out[(size_t)tok * N + blockIdx.x * ROWS + row] = __float2bfloat16(s);
    }
  }
#else
  __trap();
#endif
}
}
void sl_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t t, int64_t nb, bool early) {
  using namespace layer_ns;
  const int M = x.size(0), K = x.size(1), N = out.size(1);
  const int bm = M <= 1 ? 1 : 8;
  TORCH_CHECK(M <= 8 && N % (16 * t) == 0 && (t * (K / 64)) % nb == 0 && nb <= 16 && W.numel() * W.element_size() >= (int64_t)N * K * 2,
              "sl_fwd: shape");
#define SL_CASE(BM_, T_, KC_)                                                                                         \
  if (bm == BM_ && t == T_ && K == KC_ * 64) {                                                                        \
    const size_t smem = (size_t)T_ * KC_ * 2048 + 128 + 17 * 8;                                                       \
    auto kern = early ? sl_kernel<BM_, T_, KC_, true> : sl_kernel<BM_, T_, KC_, false>;                               \
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));             \
    launch_k(true, kern, dim3(N / (16 * T_)), dim3(256), smem, static_cast<const unsigned char*>(W.data_ptr()),      \
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), \
             M, N, (int)nb);                                                                                          \
    return;                                                                                                           \
  }
#ifndef SL_NBC_OFF
  if (nb == 8 && t == 1 && K == 4096 && bm == 1) {
    const size_t smem = (size_t)64 * 2048 + 128 + 17 * 8;
    auto kern = early ? sl_kernel<1, 1, 64, true, 8> : sl_kernel<1, 1, 64, false, 8>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    launch_k(true, kern, dim3(N / 16), dim3(256), smem, static_cast<const unsigned char*>(W.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M,
             N, (int)nb);
    return;
  }
#endif
  SL_CASE(1, 1, 64) SL_CASE(8, 1, 64)
  SL_CASE(1, 2, 16) SL_CASE(8, 2, 16)
#undef SL_CASE
  TORCH_CHECK(false, "sl_fwd: unsupported (m, t, K)");
}
void proj_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor part, torch::Tensor out,
              int64_t N, int64_t K, bool is_router, bool skip_combine,
              int64_t bm, int64_t ntile, int64_t nr, int64_t ksplit, int64_t gks, int64_t stages,
              int64_t pdl_flags, torch::Tensor pf) {
  using namespace layer_ns;
  const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* w_ptr = reinterpret_cast<const uint4*>(W.data_ptr());
  auto* out_ptr = out.numel() ? reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) : nullptr;
  float* part_ptr = part.numel() ? part.data_ptr<float>() : nullptr;
  const char* pf_ptr = pf.numel() ? reinterpret_cast<const char*>(pf.data_ptr()) : nullptr;
  const unsigned long long pf_bytes = pf.numel() ? (unsigned long long)pf.numel() * pf.element_size() : 0ull;
  const int M = x.size(0);
  if (x.scalar_type() == torch::kFloat32) {
    TORCH_CHECK(is_router && x.is_contiguous() && x.size(1) == K && !(pdl_flags & (8 | 512)) && ntile == 1 && nr == 1 &&
                ksplit == 4 && stages == 3 && (bm == 1 || bm == 8), "proj_fwd: an FP32 x is the T <= 8 router only");
    const bool p2 = pdl_flags & 4096;
#define XF_CASE(BM_, P_) \
    if (bm == BM_ && (P_ == 2) == p2) { run_proj_cfg<true, BM_, 1, 1, 4, 3, false, P_>(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, gks, skip_combine, pdl_flags, nullptr, pf_ptr, pf_bytes); return; }
    XF_CASE(1, 3) XF_CASE(8, 3) XF_CASE(1, 2) XF_CASE(8, 2)
#undef XF_CASE
    return;
  }
  if (is_router && pf_ptr != nullptr && !(pdl_flags & (8 | 256 | 512))) {
    const int64_t npl = 1 + pf.numel() / ((int64_t)M * K);
    TORCH_CHECK(pf.scalar_type() == torch::kBFloat16 && pf.is_contiguous() && pf.numel() == (npl - 1) * M * K && (npl == 2 || npl == 3) &&
                ntile == 1 && nr == 1 && ksplit == 4 && stages == 3 && (bm == 1 || bm == 8), "proj_fwd: the router's planes (RUL-14)");
#define XP_CASE(BM_, P_) \
    if (bm == BM_ && npl == P_) { run_proj_cfg<true, BM_, 1, 1, 4, 3, false, 0, false, P_>(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, gks, skip_combine, pdl_flags, nullptr, pf_ptr, pf_bytes); return; }
    XP_CASE(1, 3) XP_CASE(8, 3) XP_CASE(1, 2) XP_CASE(8, 2)
#undef XP_CASE
  }
  if (is_router && (pdl_flags & 2048) && stages == 3) {
#define SA_CFG(BM_, NT_, NR_, KS_) \
    if (bm == (BM_) && ntile == (NT_) && nr == (NR_) && ksplit == (KS_)) { run_proj_cfg<true, BM_, NT_, NR_, KS_, 3, false, 0, true>(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, gks, skip_combine, pdl_flags, nullptr, pf_ptr, pf_bytes); return; }
    SA_CFG(1, 1, 1, 4) SA_CFG(8, 1, 1, 4) SA_CFG(16, 1, 1, 4) SA_CFG(32, 2, 1, 2)
#undef SA_CFG
  }
#define DISPATCH_CFG(R, BM_, NT_, NR_, KS_, ST_) \
  if (is_router == (R) && bm == (BM_) && ntile == (NT_) && nr == (NR_) && ksplit == (KS_) && stages == (ST_)) { \
    run_proj_cfg<(R) != 0, BM_, NT_, NR_, KS_, ST_>(x_ptr, w_ptr, out_ptr, part_ptr, M, N, K, gks, skip_combine, pdl_flags, nullptr, pf_ptr, pf_bytes); \
    return; \
  }
  DISPATCH_CFG(true, 1, 1, 1, 4, 3)
  DISPATCH_CFG(true, 8, 1, 1, 4, 3)
  DISPATCH_CFG(true, 16, 1, 1, 4, 3)
  DISPATCH_CFG(true, 32, 2, 1, 2, 3)
  DISPATCH_CFG(true, 1, 1, 1, 4, 4)
  DISPATCH_CFG(true, 8, 1, 1, 4, 4)
  DISPATCH_CFG(true, 16, 1, 1, 4, 4)
  DISPATCH_CFG(true, 32, 2, 1, 2, 4)
  DISPATCH_CFG(false, 1, 1, 1, 4, 3)
  DISPATCH_CFG(false, 1, 1, 2, 4, 3)
  DISPATCH_CFG(false, 8, 1, 1, 4, 3)
  DISPATCH_CFG(false, 8, 1, 2, 4, 3)
  DISPATCH_CFG(false, 16, 1, 1, 4, 3)
  DISPATCH_CFG(false, 16, 2, 1, 2, 3)
  DISPATCH_CFG(false, 32, 1, 1, 4, 3)
  DISPATCH_CFG(false, 32, 2, 1, 2, 3)
  DISPATCH_CFG(false, 32, 2, 2, 2, 3)
#undef DISPATCH_CFG
  TORCH_CHECK(false, "Unsupported proj_fwd config");
}
void attn_boundary_fwd(torch::Tensor a, torch::Tensor s_in, torch::Tensor alpha1, torch::Tensor beta1,
                       torch::Tensor pre_ffn_w, torch::Tensor s_out, torch::Tensor h_out, bool wait_pdl,
                       torch::Tensor cnt, int64_t early_trigger) {
  using namespace layer_ns;
  const int trig = early_trigger % 10;
  const int clc = static_cast<int>((early_trigger / 1000) % 10);
  const int stc = static_cast<int>((early_trigger / 100000) % 10);
  TORCH_CHECK(stc && (!wait_pdl || stc >= 8) && !cnt.numel() && trig == 0 && !clc,
              "attn_boundary: only bnd_stage_launch's forms remain (LOG 366), code ", early_trigger);
  TORCH_CHECK(bnd_stage_launch<false>(stc, a, s_in, alpha1.data_ptr<float>(), beta1.data_ptr<float>(),
                                      NwP{pre_ffn_w.data_ptr()}, nullptr, s_out, h_out),
              "attn_boundary: stage code ", stc, " does not fit a [T, 8192] input");
}
void pooler_route_epilogue_fwd(torch::Tensor c, torch::Tensor pre_expert_w, torch::Tensor router_bias,
                               torch::Tensor local_start, torch::Tensor p_out, torch::Tensor topk_ids,
                               torch::Tensor local_ids, torch::Tensor topk_weights, torch::Tensor g2f_cnt,
                               double router_scale, bool wait_pdl, torch::Tensor al_sorted, torch::Tensor al_bexp,
                               torch::Tensor al_arrive, int64_t al_lc, int64_t al_bt, bool al_lpt, int64_t al_hot,
                               int64_t mode, torch::Tensor rcnt) {
  using namespace layer_ns;
  const int T = c.size(0);
  TORCH_CHECK(rcnt.numel() == 0 || (rcnt.numel() >= RCNT_NW * 32 && rcnt.scalar_type() == torch::kInt32),
              "pooler_route_epilogue: bad rcnt");
  TORCH_CHECK(c.size(1) == RP_LD && c.is_contiguous() && c.scalar_type() == torch::kFloat32, "pooler_route_epilogue: bad c");
  TORCH_CHECK(mode >= 0 && mode <= 3 && (mode == 0 || al_arrive.numel() == 0), "pooler_route_epilogue: bad mode");
  const bool aligned = al_arrive.numel() > 0;
  TORCH_CHECK(!aligned || (al_lc <= 64 && (al_hot <= 0 || (al_hot >= al_bt && al_bexp.size(0) - 1 <= 1024))),
              "pooler_route_epilogue: bad align arguments");
  const RpAlign al{aligned ? al_sorted.data_ptr<int>() : nullptr, aligned ? al_bexp.data_ptr<int>() : nullptr,
                   aligned ? al_arrive.data_ptr<int>() : nullptr, (int)al_lc, (int)al_bt,
                   aligned ? (int)(al_bexp.size(0) - 1) : 0, al_lpt ? 1 : 0, (int)al_hot};
  const auto kern = aligned      ? (al_hot > 0 ? pooler_route_epilogue_kernel<true, true> : pooler_route_epilogue_kernel<true, false>)
                    : mode == 1 ? pooler_route_epilogue_kernel<false, false, true, false>
                    : mode == 2 ? pooler_route_epilogue_kernel<false, false, false, true>
                    : mode == 3 ? pooler_route_epilogue_kernel<false, false, true, true>
                                : pooler_route_epilogue_kernel<false, false>;
  launch_k(wait_pdl, kern, dim3(T), dim3(ROUTE_THREADS), 0,
           c.data_ptr<float>(),
           NwP{pre_expert_w.data_ptr()},
           router_bias.data_ptr<float>(),
           local_start.data_ptr<int>(),
           reinterpret_cast<__nv_bfloat16*>(p_out.data_ptr()),
           topk_ids.data_ptr<int>(),
           local_ids.data_ptr<int>(),
           topk_weights.data_ptr<float>(),
           g2f_cnt.data_ptr<int>(),
           (float)router_scale, wait_pdl ? 1 : 0, al,
           g2f_cnt.numel() > moe_ns::RR_OFF ? g2f_cnt.data_ptr<int>() + moe_ns::RR_OFF : nullptr,
           rcnt.numel() > 0 ? rcnt.data_ptr<int>() : nullptr);
}
void pre_expert_norm_fwd(torch::Tensor proj_part, torch::Tensor p_raw, torch::Tensor pre_expert_w, torch::Tensor p_out, int64_t gks, bool wait_pdl, bool early_trigger) {
  using namespace layer_ns;
  const int T = p_out.size(0);
  const float* part_ptr = proj_part.numel() ? proj_part.data_ptr<float>() : nullptr;
  const __nv_bfloat16* raw_ptr = p_raw.numel() ? reinterpret_cast<const __nv_bfloat16*>(p_raw.data_ptr()) : nullptr;
  if (gks == 2) {
    launch_k(wait_pdl, pre_expert_norm_kernel<2>, dim3(T), dim3(ROUTE_THREADS), 0,
             part_ptr, raw_ptr, NwP{pre_expert_w.data_ptr()},
             reinterpret_cast<__nv_bfloat16*>(p_out.data_ptr()), T, wait_pdl ? 1 : 0, early_trigger ? 1 : 0);
  } else {
    launch_k(wait_pdl, pre_expert_norm_kernel<0>, dim3(T), dim3(ROUTE_THREADS), 0,
             part_ptr, raw_ptr, NwP{pre_expert_w.data_ptr()},
             reinterpret_cast<__nv_bfloat16*>(p_out.data_ptr()), T, wait_pdl ? 1 : 0, early_trigger ? 1 : 0);
  }
}
void route_standalone_fwd(torch::Tensor router_part, torch::Tensor router_bias, torch::Tensor local_start,
                          torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor topk_weights,
                          torch::Tensor top8_biased, torch::Tensor top8_scores, torch::Tensor ninth_ids,
                          torch::Tensor ninth_biased, torch::Tensor ninth_scores, int64_t max_prune,
                          int64_t gks, double router_scale, bool wait_pdl, torch::Tensor g2f_cnt,
                          torch::Tensor cnt, int64_t nr_total, bool early_trigger, torch::Tensor mid_ids) {
  using namespace layer_ns;
  const int T = router_bias.size(0) > 0 ? topk_ids.size(0) : 0;
  int* cnt_ptr = cnt.numel() ? cnt.data_ptr<int>() : nullptr;
  const bool pdl = cnt_ptr ? true : wait_pdl;
  float* t8b_ptr = top8_biased.numel() ? top8_biased.data_ptr<float>() : nullptr;
  float* t8s_ptr = top8_scores.numel() ? top8_scores.data_ptr<float>() : nullptr;
  int* nids_ptr = ninth_ids.numel() ? ninth_ids.data_ptr<int>() : nullptr;
  float* nb_ptr = ninth_biased.numel() ? ninth_biased.data_ptr<float>() : nullptr;
  float* ns_ptr = ninth_scores.numel() ? ninth_scores.data_ptr<float>() : nullptr;
  int* g2f_ptr = g2f_cnt.numel() ? g2f_cnt.data_ptr<int>() : nullptr;
  unsigned long long* mid_ptr = mid_ids.numel() ? reinterpret_cast<unsigned long long*>(mid_ids.data_ptr()) : nullptr;
  auto call = [&](auto kern) {
    launch_k(pdl, kern, dim3(T), dim3(256), 0,
             router_part.data_ptr<float>(),
             router_bias.data_ptr<float>(),
             local_start.data_ptr<int>(),
             topk_ids.data_ptr<int>(),
             local_ids.data_ptr<int>(),
             topk_weights.data_ptr<float>(),
             t8b_ptr, t8s_ptr, nids_ptr, nb_ptr, ns_ptr, g2f_ptr,
             T, (float)router_scale, wait_pdl ? 1 : 0, cnt_ptr, (int)nr_total, early_trigger ? 1 : 0,
             g2f_cnt.numel() > moe_ns::RR_OFF ? g2f_cnt.data_ptr<int>() + moe_ns::RR_OFF : nullptr,
             mid_ptr);
  };
  if (gks == 1) mid_ptr ? call(route_standalone_kernel<1, true>) : call(route_standalone_kernel<1>);
  else if (gks == 2) mid_ptr ? call(route_standalone_kernel<2, true>) : call(route_standalone_kernel<2>);
  else if (gks == 4) mid_ptr ? call(route_standalone_kernel<4, true>) : call(route_standalone_kernel<4>);
  else if (gks == 8) mid_ptr ? call(route_standalone_kernel<8, true>) : call(route_standalone_kernel<8>);
  else if (gks == 16) mid_ptr ? call(route_standalone_kernel<16, true>) : call(route_standalone_kernel<16>);
  else TORCH_CHECK(false, "unsupported router gks");
}
std::string graph_dump(int64_t gptr) {
  std::string out;
#ifdef GLUE_PROBE
  cudaGraph_t g = reinterpret_cast<cudaGraph_t>(gptr);
  size_t n = 0;
  C10_CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n);
  C10_CUDA_CHECK(cudaGraphGetNodes(g, nodes.data(), &n));
  auto label = [&](cudaGraphNode_t nd) {
    cudaGraphNodeType ty;
    cudaGraphNodeGetType(nd, &ty);
    std::string s = "node" + std::to_string(std::find(nodes.begin(), nodes.end(), nd) - nodes.begin()) + ":";
    if (ty == cudaGraphNodeTypeKernel) {
      cudaKernelNodeParams kp;
      cudaGraphKernelNodeGetParams(nd, &kp);
      const char* nm = nullptr;
      if (cudaFuncGetName(&nm, kp.func) == cudaSuccess && nm) s += std::string(nm).substr(0, 70);
      else s += "kernel";
    } else {
      s += "type" + std::to_string((int)ty);
    }
    return s;
  };
  size_t ne = 0;
  C10_CUDA_CHECK(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &ne));
  std::vector<cudaGraphNode_t> from(ne), to(ne);
  std::vector<cudaGraphEdgeData> ed(ne);
  C10_CUDA_CHECK(cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &ne));
  out += std::to_string(n) + " nodes, " + std::to_string(ne) + " edges\n";
  for (size_t i = 0; i < ne; ++i)
    out += label(from[i]) + "  ->  " + label(to[i]) + "   [type " + std::to_string((int)ed[i].type) + " from_port " +
           std::to_string((int)ed[i].from_port) + " to_port " + std::to_string((int)ed[i].to_port) + "]\n";
#endif
  return out;
}
void glue_probe_reset() {
#ifdef GLUE_PROBE
  unsigned long long mn[64], mx[64];
  for (int i = 0; i < 64; ++i) { mn[i] = ~0ull; mx[i] = 0ull; }
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_probe_min, mn, sizeof(mn)));
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_probe_max, mx, sizeof(mx)));
  void* rec;
  C10_CUDA_CHECK(cudaGetSymbolAddress(&rec, g_cta_rec));
  C10_CUDA_CHECK(cudaMemset(rec, 0, sizeof(g_cta_rec)));
#endif
}
torch::Tensor glue_probe_read() {
  auto out = torch::zeros({2, 64}, torch::TensorOptions().dtype(torch::kInt64));
#ifdef GLUE_PROBE
  unsigned long long mn[64], mx[64];
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(mn, g_probe_min, sizeof(mn)));
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(mx, g_probe_max, sizeof(mx)));
  auto a = out.accessor<int64_t, 2>();
  for (int i = 0; i < 64; ++i) { a[0][i] = (int64_t)mn[i]; a[1][i] = (int64_t)mx[i]; }
#endif
  return out;
}
torch::Tensor glue_cta_read() {
  auto out = torch::zeros({4, 2048, 4}, torch::TensorOptions().dtype(torch::kInt64));
#ifdef GLUE_PROBE
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(out.data_ptr(), g_cta_rec, sizeof(g_cta_rec)));
#endif
  return out;
}
void ffn_boundary_fwd(torch::Tensor f_in, torch::Tensor s_in, torch::Tensor post_ffn_w,
                      torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor next_pre_attn_w,
                      torch::Tensor s_out, torch::Tensor out, bool sliced, bool wait_pdl, bool wide,
                      torch::Tensor f_part, int64_t f_gks, int64_t cl, int64_t mode) {
  using namespace layer_ns;
  (void)wide;
  (void)f_part;
  const int stc = static_cast<int>((mode >> 1) & 7);
  TORCH_CHECK(stc && (!wait_pdl || stc >= 5) && !sliced && f_gks == 0 && !cl,
              "ffn_boundary: only bnd_stage_launch's forms remain (LOG 366), mode ", mode);
  TORCH_CHECK(bnd_stage_launch<true>(stc, f_in, s_in, NwP{post_ffn_w.data_ptr()}, alpha2.data_ptr<float>(),
                                     beta2.data_ptr<float>(), NwP{next_pre_attn_w.data_ptr()}, s_out, out),
              "ffn_boundary: stage code ", stc, " does not fit a [T, 8192] input");
}
void attn_boundary_tail_fwd(torch::Tensor a, torch::Tensor s_in, torch::Tensor alpha1, torch::Tensor beta1,
                            torch::Tensor pre_ffn_w, torch::Tensor alpha2, torch::Tensor s_out, torch::Tensor h_out,
                            torch::Tensor tail, bool wait_pdl, int64_t early_trigger, torch::Tensor hf_out, torch::Tensor hp_out) {
  using namespace layer_ns;
  const int T = a.size(0);
  const int hp_n = hp_out.numel() ? (int)(hp_out.numel() / ((int64_t)T * BOUND_D)) : 0;
  TORCH_CHECK(!hp_out.numel() || (hp_out.scalar_type() == torch::kBFloat16 && hp_out.is_contiguous() && (hp_n == 1 || hp_n == 2) &&
                                  hp_out.numel() == (int64_t)hp_n * T * BOUND_D),
              "attn_boundary_tail: hp_out is empty or a BF16 [1 or 2, T, 8192] buffer (RUL-14)");
  __nv_bfloat16* const hp_ptr = hp_out.numel() ? reinterpret_cast<__nv_bfloat16*>(hp_out.data_ptr()) : nullptr;
  TORCH_CHECK(!hf_out.numel() || (hf_out.scalar_type() == torch::kFloat32 && hf_out.is_contiguous() && hf_out.numel() == (int64_t)T * BOUND_D),
              "attn_boundary_tail: hf_out is empty or an FP32 [T, 8192] buffer (RUL-14)");
  float* const hf_ptr = hf_out.numel() ? hf_out.data_ptr<float>() : nullptr;
  const int trig = static_cast<int>(early_trigger % 10);
  const bool pf = (early_trigger / 10) % 10 == 1;
  const bool wide = (early_trigger / 100) % 10 == 1;
  const int clc = static_cast<int>((early_trigger / 1000) % 10);
  const bool x80_form = trig == 3 && pf && wide && clc == 0;
  const bool bc_form = trig == 2 && !pf && wide && clc == 4;
  TORCH_CHECK(early_trigger >= 0 && early_trigger < 10000 && (x80_form || bc_form),
              "attn_boundary_tail: unsupported placement code ", early_trigger);
  TORCH_CHECK(T >= 1 && T <= 8 && tail.scalar_type() == torch::kFloat32 && tail.numel() >= (int64_t)T * 16,
              "attn_boundary_tail: T <= 8 and a [T, 16] FP32 tail buffer");
  auto callc = [&](auto kern) {
    launch_cl(wait_pdl, 8, kern, dim3(T * 8), dim3(BOUND_THREADS / 8),
              reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), s_in.data_ptr<float>(), alpha1.data_ptr<float>(),
              beta1.data_ptr<float>(), NwP{pre_ffn_w.data_ptr()}, s_out.data_ptr<float>(),
              reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), wait_pdl ? 1 : 0, alpha2.data_ptr<float>(),
              tail.data_ptr<float>(), hf_ptr, hp_ptr, hp_n);
  };
  if (bc_form) {
    callc(attn_boundary_bc_kernel<8, true>);
  } else {
    launch_k(wait_pdl, attn_boundary_kernel<3, false, true, 1, true>, dim3(T), dim3(BOUND_THREADS), 0,
             reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), s_in.data_ptr<float>(), alpha1.data_ptr<float>(),
             beta1.data_ptr<float>(), NwP{pre_ffn_w.data_ptr()}, s_out.data_ptr<float>(),
             reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()), wait_pdl ? 1 : 0, static_cast<int*>(nullptr),
             alpha2.data_ptr<float>(), tail.data_ptr<float>(), hf_ptr, hp_ptr, hp_n);
  }
}
void ffn_finish_fwd(torch::Tensor f_in, torch::Tensor s_in, torch::Tensor tail, torch::Tensor post_ffn_w,
                    torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor next_pre_attn_w, torch::Tensor s_out,
                    torch::Tensor out, bool wait_pdl) {
  using namespace layer_ns;
  const int T = s_in.size(0);
  TORCH_CHECK(T >= 1 && T <= 8 && f_in.size(0) == T && f_in.size(1) == 1024 && s_in.size(1) == BOUND_D &&
                  tail.scalar_type() == torch::kFloat32 && tail.numel() >= (int64_t)T * 16,
              "ffn_finish: T <= 8, f [T, 1024], s1 [T, 8192], tail [T, 16]");
  launch_k(wait_pdl, ffn_finish_kernel, dim3(8, T), dim3(64), 0,
           reinterpret_cast<const __nv_bfloat16*>(f_in.data_ptr()), s_in.data_ptr<float>(), tail.data_ptr<float>(),
           NwP{post_ffn_w.data_ptr()}, alpha2.data_ptr<float>(), beta2.data_ptr<float>(),
           NwP{next_pre_attn_w.data_ptr()}, s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
           wait_pdl ? 1 : 0);
}
// ==== MOE MAIN ====
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define MOE_MAIN_DEVICE_OK 0
#else
#define MOE_MAIN_DEVICE_OK 1
#endif
#define OKC_EPI4 0
#define OKC_DQ7 1
#define OKC_PRMTSC 1
#define OKC_NS 3
#define OKC_NSF 3
#if !defined(MOE_FAMILY_BUILD)
#define OKC_NW 16
#define OKC_FAST1 0
#define OKC_WGS 1
#define OKC_MFIN 1
#define OKC_INLR 1
#define OKC_INLF 1
#elif MOE_FAMILY_BUILD == 1
#define OKC_NW 8
#define OKC_TINY 1
#define OKC_FAST1 2
#define OKC_L2H 0
#define OKC_NACC 4
#define OKC_UWARP 0
#define OKC_WS 1
#define OKC_WSB 1
#define OKC_WSBL 2
#define OKC_WSBLK 2
#define OKC_FINPF 1
#elif MOE_FAMILY_BUILD == 2
#define OKC_NW 8
#define OKC_TINY 1
#define OKC_CPF 0
#define OKC_FAST1 2
#define OKC_NACC 4
#define OKC_UWARP 0
#define OKC_WS 1
#define OKC_WSB 1
#define OKC_WSBL 2
#define OKC_WSBLK 2
#define OKC_FINPF 1
#define OKC_DF 1
#define OKC_WSPW 2
#define OKC_NOFAT 1
#endif
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
#define OKC_FINCOL 1
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define OKC_CPFF 1
#define OKC_FCOSTBB OKC_FCOSTB
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_SPLIT 0
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#define OKC_FCOSTB 40
#ifndef OKC_WS
#define OKC_WS 0
#endif
#define OKC_EJ 0
#define OKC_FAR 0
#define REL_FENCE() __threadfence()
#define REL_SYNCWARP() do { __threadfence(); __syncwarp(); } while (0)
#define OKC_WSP1 0
#define OKC_NOWB 0
#ifndef OKC_WSPW
#define OKC_WSPW 0
#endif
#define OKC_WSX2 0
#define OKC_WS2 0
#define OKC_WSDRY 0
#define OKC_EJPF 0
#define OKC_EJG 0
#define OKC_WGSX 0
#define OKC_WGSEARLY 0
#define OKC_SKEL 0
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#ifndef OKC_RCNT
#define OKC_RCNT OKC_WGS
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#define OKC_WGSDYN 0
#define OKC_WGSDC 4
#define OKC_FIN1R 1
#define OKC_YB16 0
#define OKC_NOXPF2 0
#ifndef OKC_INLF
#define OKC_INLF 0
#endif
#ifndef OKC_INLR
#define OKC_INLR 0
#endif
#define OKC_INLW 0
#define OKC_DFNS 32
#ifndef OKC_DF
#define OKC_DF 0
#endif
#define OKC_WGSMIX 0
#ifndef OKC_MFIN
#define OKC_MFIN 0
#endif
#define OKC_MFTK 0
#define OKC_MFWARM 1
#define OKC_WGSWARM 1
#define OKC_WGSWNO 0
#define OKC_BD 0
#define OKC_WSNR 4
#define OKC_NOLOAD 0
namespace moe_main_ns {
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
static_assert(!OKC_RCNT || NW == 16, "RTE-20: the router epilogue counts 16 warp chunks (layer_ops.cu RCNT_NW)");
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_WSPW ? 64 : 32) : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#if OKC_WS || OKC_WGS
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
#define OKC_MMAX 384
constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int DF_ROWS = 256;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  int* mfl;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
  int* rcnt;
};
#define OKC_WSNB 0
#define OKC_WSER 0
struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[OKC_EJ ? 8 : 4];
#endif
#if OKC_WGS
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#else
  uint64_t bars[12];
#endif
#if OKC_WGS
  int wgr[4];
#if OKC_WGSLO
  int wlo;
#endif
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
#if OKC_WGS && OKC_WGSWARM
  int warm;
#endif
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
#define DBGX(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] += (unsigned long long)(v); } while (0)
#define DBGXS(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] = (unsigned long long)(v); } while (0)
#define DWAIT(k, cond, stmt) do { stmt; } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
#if OKC_RCNT
  const bool rcd = p.rcnt != nullptr;
  const int rcv = (rcd && tid < NW * 32) ? __ldcg(p.rcnt + tid) : 0;
#else
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#endif
#if OKC_RLOAD && OKC_WGS
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldcg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldcg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
#if OKC_RCNT
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = rcv;
#endif
  CTA_SYNC();
#if OKC_RCNT
  if (!rcd) {
#endif
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
#if OKC_RCNT
  }
#endif
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      const int fq = fj + q;
      S.jE[fq] = lane; S.jS[fq] = off + q * FT_T; S.jC[fq] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
#define OKC_L2SPL 0
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
#if OKC_L2SPL && OKC_SPLIT && OKC_L2H
  const unsigned long long pol = S.cnt[S.jE[j]] > SK_T ? (OKC_L2SPL == 2 ? 0x14F0000000000000ull : 0x1000000000000000ull)
                                                       : 0x12F0000000000000ull;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = __ldcg(src + c * 8);
        x[2 * c + 1] = __ldcg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
#if OKC_DF
__device__ __forceinline__ uint32_t df_unwritten(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) r |= (uint32_t)((w[i] & 0xFFFFu) == 0xFFFFu) | (uint32_t)((w[i] >> 16) == 0xFFFFu);
  return r;
}
__device__ __forceinline__ void load_x_polled(const Params& p, const Smem& S, int j, int lane, int warp,
                                              uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const bool used = g < S.jC[j];
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + (used ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0; spin < (1 << 18); ++spin) {
    uint32_t unwritten = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = used ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = used ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      unwritten |= df_unwritten(x[2 * c]) | df_unwritten(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, unwritten != 0)) break;
    if (OKC_DFNS) __nanosleep(OKC_DFNS);
  }
}
#endif
constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = __ldcg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];
  uint32_t keep = 0;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t K92 = 0x6D806D80u;
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);
}
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      CTA_SYNC();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}
template <bool PB>
#if OKC_INLF
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;
#endif
  if (OKC_FATSTATIC && S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}
#if OKC_WS
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
static_assert(!OKC_EJ || (OKC_WS && !SKDYN), "OKC_EJ: the warp-specialized ring, static shares only");
static_assert(!OKC_WSP1 || OKC_WS, "OKC_WSP1: the warp-specialized ring");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  auto unit_at = [&](int i) { return v0 + i; };
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
  bool bdj = OKC_BD == 3;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  const int ist = ((OKC_WSDRY >> PB) & 1) && nU > 0 ? -1 : 0;
  static_assert(!OKC_WS2 || (OKC_NS >= 4 && OKC_NW == 8 && !OKC_WSER && !OKC_WSNB && !OKC_BD && !OKC_EJ && !OKC_WSX2 && NRB >= 4),
                "OKC_WS2: NS >= 4, NW 8, NRB >= 4; no WSER / WSNB / BD / EJ / WSX2");
  int nb = 1;
  for (int i = ist; i < nU; i += nb) {
    const bool dry = i < 0;
    const int v = unit_at(dry ? 0 : i);
    const int j = njF + v / rbs;
    nb = (OKC_WS2 && !dry && i + 1 < nU && njF + unit_at(i + 1) / rbs == j) ? 2 : 1;
    if (PB && !dry && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (!dry && j != curj) {
      curj = j;
      if (!OKC_DF && PB) {
        if (!OKC_NOWB && lane == 0) { DWAIT(2, warp == 0, while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64)); }
        __syncwarp();
      }
#if OKC_DF
      static_assert(OKC_WS && !OKC_WSP1 && !OKC_BD && !OKC_EJ && !OKC_WS2 && !OKC_WSDRY, "OKC_DF: the base WS loop");
      if (PB) DWAIT(2, warp == 0, load_x_polled(p, S, j, lane, warp, x0));
      else load_x_regs<false>(p, S, j, lane, warp, x0);
#else
      load_x_regs<PB>(p, S, j, lane, warp, x0);
#endif
    }
    const int q = seq0 + (dry ? 0 : i);
    const int sl = q % OKC_NS;
    if (!dry) DWAIT(0, tid == 0, mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1)));
    if (OKC_DEBUG && i == 0 && tid == 0) DBGXS(PB ? 6 : 12, gtimer());
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    {
#pragma unroll
    for (int rep = 0; rep < (OKC_WSX2 ? 2 : 1); ++rep) {
    static_assert(!OKC_WSX2 || (OKC_NW == 8 && OKC_WSER != 1), "OKC_WSX2: NW 8, WSER != 1");
    const unsigned char* sp = rep ? ring + ((sl + 1) % OKC_NS) * UNIT_BYTES : slot;
    const uint4 scr = rep ? *reinterpret_cast<const uint4*>(sp + UNIT_CODES + warp * 512 + lane * 16) : sc;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(sp + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t swd = c < 4 ? (c < 2 ? scr.x : scr.y) : (c < 6 ? scr.z : scr.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
    }
#if OKC_WSPW == 2
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    const int bb = q % NRB;
    DWAIT(1, tid == 0, mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1)));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (OKC_WSPW == 1) { if (q + OKC_NS < N) mbar_arrive1(S.wse + sl); }
      else if (!OKC_WSPW && !OKC_WSER && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = unit_at(ul), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  if (OKC_DEBUG && tid == 0) DBGX(PB ? 8 : 7, nU);
  seq = seq0 + nU;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0), nB = b1 - b0;
  const int njF = S.njF;
  if (lane == 0 && !(OKC_WS2 == 2 && nA > 0) && !OKC_WSPW)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nB) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && (!OKC_WSB || OKC_WSER == 3) && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    DWAIT(3, lane == 0, mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1)));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (!OKC_DF && q == nA - 1) {
        REL_SYNCWARP();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();
}
#if OKC_WSPW
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  static_assert(OKC_WS && !OKC_WSER && !OKC_EJ && !OKC_WS2 && !OKC_WSRF, "OKC_WSPW: the base WS loop");
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], b0 = S.wsr[2], nA = S.wsr[1] - a0, N = nA + (S.wsr[3] - b0);
  if (lane == 0) {
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
    for (int q = 0; q + OKC_NS < N; ++q) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
  }
  __syncwarp();
  WS_JOIN();
}
#endif
#endif
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}
#if OKC_WGS
#define OKC_WGSNX 3
#define OKC_WGSNS 3
constexpr int WGS_NS = OKC_WGSNS;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = OKC_WGSDYN ? 320 : 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_ARR = 64, MF_EXIT = 66, MF_TK = 68, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "OKC_MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* wgs_xready(const Params& p, const Smem& S) { return p.xready + (OKC_MFIN ? mf_gen(S) * MF_XRS : 0); }
__device__ __forceinline__ int* wgs_doneas(const Params& p, const Smem& S) { return p.doneAs + (OKC_MFIN ? mf_gen(S) * (JMAX * 16) : 0); }
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA);
constexpr unsigned long long WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSLO 0
#if OKC_WGSLO
constexpr unsigned long long WGS_LPA = OKC_WGSLAP, WGS_LPB = OKC_WGSLBP;
#define WGS_COST(S, pb, cnt) ((int)((((pb) ? ((S).wlo ? WGS_LPB : WGS_PB) : ((S).wlo ? WGS_LPA : WGS_PA)) >> (8 * ((((cnt) + 7) >> 3) - 1))) & 255ull))
#else
#define WGS_COST(S, pb, cnt) wgs_cost((pb), (cnt))
#endif
#define OKC_WGSREORD 1
#define OKC_GATHB 8
#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3
#define OKC_WGSGS 2
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
#if OKC_INLR
__device__ __forceinline__ void wgs_ranges(const Params& p, Smem& S);
#else
__device__ void wgs_ranges(const Params& p, Smem& S);
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
    auto issue = [&](int gs) {
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) DWAIT(4, true, wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs));
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      if ((OKC_WGSX & 8192) && j > 0 && S.jE[j - 1] == S.jE[j]) { mbar_arrive1(bar); if (++ws == WGS_NS) { ws = 0; wph ^= 1; } return; }
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    };
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      issue(gs);
    }
  }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
    auto stage = [&](int gs) {
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) DWAIT(5, true, wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs));
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & (8 | 64))) { DWAIT(2, true, while (ld_acquire(wgs_xready(p, S) + j) < npad) __nanosleep(32)); }
      }
      if (pb && !(OKC_WGSX & (8 | 64))) { DWAIT(2, true, while (ld_acquire(wgs_doneas(p, S) + j * 16 + st) < 8) __nanosleep(32)); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      if ((OKC_WGSX & 16) || ((OKC_WGSX & 16384) && (gs & 1))) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
      } else {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      }
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    };
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      stage(gs);
    }
  }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldcg(xs32), __ldcg(xs32 + 32), __ldcg(xs32 + 64), __ldcg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  CTA_SYNC();
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_xready(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        if (!(OKC_WGSX & 2048))
          st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                       __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt && !(OKC_WGSX & 1024)) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
#if OKC_MFIN
  if (pd.kind == 5) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + pd.slot), "r"(1) : "memory");
    if (OKC_DEBUG && wt == 0 && p.dbg) atomicMax(p.dbg + gridDim.x * 24 + (pd.slot & 31), gtimer());
    pd.kind = 0;
    return;
  }
#endif
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_doneas(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  }
  if (DF && !(OKC_WGSDYN && pd.kind == 4)) {
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
  } else {
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt && !(OKC_WGSX & 4096); nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
#if OKC_MFIN
  if (PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
    if (OKC_DEBUG && wt == 0 && p.dbg) atomicMax(p.dbg + gridDim.x * 24 + S.jE[j], gtimer());
  }
#endif
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_doneas(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    DWAIT(0, threadIdx.x == 0, wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq));
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    DWAIT(1, threadIdx.x == 0, wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq));
    if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) {
      unsigned long long* c = p.dbg + gridDim.x * 8 + blockIdx.x * 16;
      if (seq == 0) c[12] = gtimer();
      if (PB && !c[6]) c[6] = gtimer();
    }
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scs;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS && !(OKC_SKEL & 1); ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT && !(OKC_WGSX & 512); ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(PB && OKC_WGSDYN && slot > (int)gridDim.x) ? 4
                 : (((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
#if OKC_MFIN
  else pd = WgsPend{5, u, mf_gen(S) * 32 + S.jE[j], 0};
#endif
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; }
      else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
    accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
#if OKC_INLR
__device__ __forceinline__
#else
__device__ __noinline__
#endif
void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
#if OKC_WGSLO
  S.wlo = p.M < OKC_WGSLO;
#endif
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
}
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
}
#if OKC_WGS && OKC_WGSFINSS
#define YB16_NW(...)
#if OKC_MFIN
#define MF_NW(...) , __VA_ARGS__
#else
#define MF_NW(...)
#endif
__device__ __noinline__
void wgs_final(const float* ybuf, const float* topk_w, __nv_bfloat16* out, const short* pos, float* red, int tk0,
               int tk1, bool dry YB16_NW(const __nv_bfloat16* normw) MF_NW(const Smem& S, const int* ce, int* tkc)) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  for (int tk = tk0; tk < tk1; tk += gridDim.x) {
#if OKC_MFIN
    if (!dry) {
      if (tid < 8 && pos[tk * 8 + tid] >= 0) {
        const int e = S.eid[tk * 8 + tid], tot = S.cnt[e], target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
        for (int n = 0; ld_acquire(ce + e) < target && n < (1 << 22); ++n) {}
      }
      CTA_SYNC();
    }
#endif
    int qv[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) qv[sl] = pos[tk * 8 + sl];
    float ps[8];
    float4 ya[8], yb[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0 && !(OKC_WGSX & 32)) {
        const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[sl] * HD) + tid * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        ya[sl] = a; yb[sl] = b;
        ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      }
    }
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
      }
    if (lane == 0) {
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
    }
    CTA_SYNC();
    if (tid < 8) {
      float tsum = 0.f;
      for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
      red[NW * 8 + tid] = tsum;
    }
    CTA_SYNC();
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
        const float r = topk_w[tk * 8 + sl] * rsqrtf((OKC_WGSX & 32 ? 1.f : red[NW * 8 + sl]) * (1.f / HD) + 1e-8f);
        static_assert(!(OKC_WGSX & 32), "OKC_FIN1R keeps the rows of the sum-of-squares pass");
        const float4 a = ya[sl], b = yb[sl];
        acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
        acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
      }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    if (!dry) *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
    CTA_SYNC();
  }
}
#endif
template <bool BIG>
#define OKC_MINB 1
#define OKC_CPS 1
__global__ void __launch_bounds__(NTL, OKC_MINB) moe_fused(Params p) {
#if MOE_MAIN_DEVICE_OK
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  if (OKC_DEBUG && tid == 0) DBGXS(9, clock64());
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) {
#if OKC_WSPW
    if (tid >= NT + 32) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  if (tid >= NT - 32) {
    const int ln = tid & 31;
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldcg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldcg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, OKC_WSPW == 1 ? 1 : NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSNB) ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldcg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
    if (ln == 0) {
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  for (int li = blockIdx.x * NT + tid; !OKC_NOXPF2 && li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if OKC_MFIN
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
#else
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
#endif
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  DBG(1);
#if OKC_MFIN
  {
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 34 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 34) { if (i == 32 + o) { p.mfl[MF_ARR + o] = 0; p.mfl[MF_TK + o] = 0; } }
      else if (i < 34 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 34)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 34 - MF_XRS)] = 0;
    }
  }
#else
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
#if OKC_WS
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  if (OKC_DEBUG && tid == 0) { DBGXS(7, S.wgr[1] - S.wgr[0]); DBGXS(8, S.wgr[3] - S.wgr[2]); }
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();
#endif
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldcg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
#if OKC_MFIN
  static_assert(OKC_WGS && OKC_WGSFINSS && !OKC_WGSDYN && !OKC_YB16, "OKC_MFIN: MAIN's final pass, no pool");
  CTA_SYNC();
  if (tid == 0) {
    const int o_ = atomicAdd(p.mfl + MF_ARR + S.gen, 1);
    S.warm = (o_ < OKC_WGSWARM ? 1 : 0) | (OKC_RCNT && o_ == (int)gridDim.x - 1 ? 2 : 0);
  }
  CTA_SYNC();
#if OKC_RCNT
  if ((S.warm & 2) && p.rcnt != nullptr && tid < NW * 32) p.rcnt[tid] = 0;
#endif
  if ((S.warm & 1) && p.M > 0) wgs_final(p.ybuf, p.topk_w, p.out, S.pos, reinterpret_cast<float*>(xbuf), 0, 1, true, S, p.mfl + MF_CE + S.gen * 32, p.mfl + MF_TK + S.gen);
  CTA_SYNC();
  DBG(4);
#else
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    REL_FENCE();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSWARM
    S.warm = old < OKC_WGSWARM && old < (int)gridDim.x - 1;
  }
  CTA_SYNC();
  if (!OKC_WGSWNO && S.warm && p.M > 0) wgs_final(p.ybuf, p.topk_w, p.out, S.pos, reinterpret_cast<float*>(xbuf), 0, 1, true YB16_NW(p.normw));
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
#endif
    DWAIT(11, true, while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64));
  }
  CTA_SYNC();
  DBG(4);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
#if OKC_DF
    const int nj = S.njF + S.njS, rows = nj > 0 ? S.jS[nj - 1] + S.jC[nj - 1] : 0;
    for (int i = i0; i < rows * (ID / 8); i += G * NT)
      reinterpret_cast<uint4*>(p.inter)[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
#endif
  }
#endif
  if (OKC_WGSX & 256) return;
#if OKC_WGS && OKC_WGSFINSS
  wgs_final(p.ybuf, p.topk_w, p.out, S.pos, reinterpret_cast<float*>(xbuf), blockIdx.x, p.M, false YB16_NW(p.normw) MF_NW(S, p.mfl + MF_CE + S.gen * 32, p.mfl + MF_TK + S.gen));
#elif OKC_FINCOL
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  if (OKC_DEBUG && tid == 0) DBGXS(10, clock64());
  DBG(5);
#else
  __trap();
#endif
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
  size_t base = ((sizeof(moe_main_ns::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)moe_main_ns::WGS_NS * moe_main_ns::UNIT_BYTES + (size_t)moe_main_ns::WGS_NX * moe_main_ns::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * moe_main_ns::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)moe_main_ns::NW * 8 * moe_main_ns::X1P * 2 : 0);
#ifndef OKC_NOFAT
#define OKC_NOFAT 0
#endif
#if OKC_TINY && (OKC_CPS > 1 || OKC_NOFAT)
  return base + xa;
#endif
  size_t xb = (size_t)moe_main_ns::NSF * moe_main_ns::UNIT_BYTES + 2 * (size_t)moe_main_ns::FT_T * moe_main_ns::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}
void moe_main_fwd(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid, bool pdl) {
  moe_main_ns::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)moe_main_ns::EMAX + (size_t)moe_main_ns::EMAX * moe_main_ns::HD + moe_main_ns::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + moe_main_ns::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + moe_main_ns::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_DF
  TORCH_CHECK(p.M * 8 <= moe_main_ns::DF_ROWS, "OKC_DF: more entries than marked rows");
  p.inter += (size_t)scratch[2].numel() - (size_t)moe_main_ns::DF_ROWS * moe_main_ns::HD;
#endif
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)moe_main_ns::EMAX + 2 * (size_t)moe_main_ns::WGS_XROWS) * moe_main_ns::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)moe_main_ns::EMAX * moe_main_ns::HD;
  p.xB = p.xA + (size_t)moe_main_ns::WGS_XROWS * moe_main_ns::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)moe_main_ns::EMAX * moe_main_ns::HD + (size_t)2 * moe_main_ns::WGS_SLOTS * 4 * moe_main_ns::WGS_FIXW) + 2 * moe_main_ns::WGS_SLOTS * 4;
#if OKC_MFIN
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + moe_main_ns::EMAX + moe_main_ns::MF_INTS), "OKC_MFIN: scratch[0] needs the flag region");
  p.mfl = ib + 8 + 1024 + moe_main_ns::EMAX;
  p.xready = p.mfl + moe_main_ns::MF_XR;
  p.doneAs = p.mfl + moe_main_ns::MF_DA;
#endif
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  p.rcnt = (OKC_RCNT && scratch.size() > 5 && scratch[5].numel() >= moe_main_ns::NW * 32) ? (int*)scratch[5].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(moe_main_ns::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(moe_main_ns::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(grid * OKC_CPS));
    cfg.blockDim = dim3(moe_main_ns::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, moe_main_ns::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, moe_main_ns::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) moe_main_ns::moe_fused<true><<<(int)grid, moe_main_ns::NTL, sm, st>>>(p);
  else moe_main_ns::moe_fused<false><<<(int)grid, moe_main_ns::NTL, sm, st>>>(p);
}
// ==== MOE MID ====
#if defined(MOE_MID_BUILD)
#define OKC_NW 8
#define OKC_TINY 1
#define OKC_SPLIT 1
#define OKC_CPF 0
#define OKC_EPI4 0
#define OKC_FAST1 2
#define OKC_NACC 4
#define OKC_UWARP 0
#define OKC_WS 1
#define OKC_WSB 1
#define OKC_WSBL 2
#define OKC_WSBLK 1
#define OKC_FINPF 1
#define OKC_WSPW 2
#define OKC_WSH0 1
#define OKC_DF 1
#define OKC_EARLY 2
#define OKC_NOFAT 1
#define OKC_L2SPL 1
#define OKC_DQ7 1
#define OKC_PRMTSC 1
#define OKC_NS 3
#define OKC_NSF 3
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
#define OKC_FINCOL 1
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define EARLY_P(p) ((p).rids != nullptr)
#define OKC_CPFF 1
#define OKC_FCOSTBB OKC_FCOSTB
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#ifndef OKC_MDYN
#define OKC_MDYN 0
#endif
#ifndef OKC_MDYNA
#define OKC_MDYNA 4
#endif
#ifndef OKC_MDYNB
#define OKC_MDYNB 4
#endif
#define WSBL_ON (OKC_WSBL && !OKC_MDYN)
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#define OKC_FCOSTB 40
#define OKC_EJ 0
#define OKC_NOXPF2 0
#define OKC_DFNS 32
#define OKC_FAR 0
#define REL_FENCE() __threadfence()
#define REL_SYNCWARP() do { __threadfence(); __syncwarp(); } while (0)
#define OKC_WSP1 0
#ifndef OKC_NOWB
#define OKC_NOWB 0
#endif
#define OKC_WSX2 0
#define OKC_WS2 0
#define OKC_WSDRY 0
#define OKC_EJPF 0
#define OKC_EJG 0
#define OKC_WGSX 0
#ifndef OKC_SKEL
#define OKC_SKEL 0
#endif
#define OKC_WGS 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) ((t) >> 5)
#define OKC_BD 0
#define OKC_WSNR 4
#define OKC_NOLOAD 0
#ifndef OKC_MEM12
#define OKC_MEM12 0
#endif
#ifndef OKC_PNORM
#define OKC_PNORM 0
#endif
#ifndef OKC_XSMEM
#define OKC_XSMEM 0
#endif
namespace moe_main_ns {
#define OKC_L2H 1
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_WSPW ? 64 : 32) : 0);
#define TIDX ((int)((threadIdx.x + NT) % NTL))
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
#define OKC_REDW8 0
constexpr int RED_W = OKC_SKT > 8 || OKC_REDW8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8 || (OKC_SKT == 16 && OKC_SPLIT), "OKC_WS: single-tile skinny jobs, or MID's 16");
#define WS16 (OKC_WS && OKC_SKT > 8)
#define OKC_J16W 20
#define OKC_J16WB OKC_J16W
#define OKC_J16PR 0
#define OKC_J16NI 0
#define OKC_J16CA 0
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
__device__ __forceinline__ int mdyn_pool(int nS, int G, bool PB) {
  if (!OKC_MDYN) return dyn_pool(nS, G);
  const int d = G * (PB ? OKC_MDYNB : OKC_MDYNA);
  return d < nS ? d : nS;
}
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int DF_ROWS = 256;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
  unsigned long long* rids;
#if OKC_PNORM
  const __nv_bfloat16* pnw;
#endif
#if OKC_PNORM == 2
  const float* pnss;
#endif
};
#define OKC_WSNB 0
#define OKC_WSER 0
struct Smem {
  uint32_t lut[256];
  float red[NRB][NW][32][RED_W];
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[OKC_EJ ? 8 : 4];
  uint64_t bars[12];
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
#if OKC_MDYN
  int qu[16];
#endif
#if OKC_PNORM == 1
  float pnr[SK_T][16];
  alignas(16) __nv_bfloat16 pnx[NW][512];
#endif
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
#define DBGX(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] += (unsigned long long)(v); } while (0)
#define DBGXS(k, v) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] = (unsigned long long)(v); } while (0)
#define DWAIT(k, cond, stmt) do { stmt; } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned long long ld_relaxed_u64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  if (!EARLY_P(p)) {
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldcg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  const unsigned long long pol = S.cnt[S.jE[j]] > SK_T ? (OKC_L2SPL == 2 ? 0x14F0000000000000ull : 0x1000000000000000ull)
                                                       : 0x12F0000000000000ull;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
}
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = __ldcg(src + c * 8);
        x[2 * c + 1] = __ldcg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}
__device__ __forceinline__ uint32_t df_unwritten(const uint4& v) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  uint32_t r = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) r |= (uint32_t)((w[i] & 0xFFFFu) == 0xFFFFu) | (uint32_t)((w[i] >> 16) == 0xFFFFu);
  return r;
}
__device__ __forceinline__ void load_x_polled(const Params& p, const Smem& S, int j, int lane, int warp,
                                              uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const bool used = g < S.jC[j];
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + (used ? g : 0)) * ID + warp * (64 * NCH) + 16 * t);
  for (int spin = 0; spin < (OKC_NOWB ? 1 : 1 << 18); ++spin) {
    uint32_t unwritten = 0;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = used ? __ldcg(src + c * 8) : make_uint4(0, 0, 0, 0);
      x[2 * c + 1] = used ? __ldcg(src + c * 8 + 1) : make_uint4(0, 0, 0, 0);
      unwritten |= df_unwritten(x[2 * c]) | df_unwritten(x[2 * c + 1]);
    }
    if (!__any_sync(0xffffffffu, unwritten != 0)) break;
    if (OKC_DFNS) __nanosleep(OKC_DFNS);
  }
}
constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = __ldcg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}
#if OKC_PNORM == 1
__device__ __forceinline__ void load_x_pnorm(const Params& p, Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int cnt = S.jC[j], st = S.jS[j], k0 = warp * 512 + 16 * lane;
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(p.pnw + k0)), w1 = __ldg(reinterpret_cast<const uint4*>(p.pnw + k0) + 1);
#pragma unroll
  for (int r0 = 0; r0 < SK_T; r0 += SK_T / 2) {
    if (r0 < cnt) {
      uint4 ra[SK_T / 2], rb[SK_T / 2];
#pragma unroll
      for (int r = 0; r < SK_T / 2; ++r) {
        if (r0 + r < cnt) {
          const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[st + r0 + r] >> 3) * HD + k0);
          ra[r] = __ldca(src);
          rb[r] = __ldca(src + 1);
        }
      }
#pragma unroll
      for (int r = 0; r < SK_T / 2; ++r) {
        if (r0 + r < cnt) {
          const uint32_t a[8] = {ra[r].x, ra[r].y, ra[r].z, ra[r].w, rb[r].x, rb[r].y, rb[r].z, rb[r].w};
          float s0 = 0.f, s1 = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            s0 = fmaf(__uint_as_float(a[i] << 16), __uint_as_float(a[i] << 16), s0);
            s0 = fmaf(__uint_as_float(a[i] & 0xFFFF0000u), __uint_as_float(a[i] & 0xFFFF0000u), s0);
            s1 = fmaf(__uint_as_float(a[4 + i] << 16), __uint_as_float(a[4 + i] << 16), s1);
            s1 = fmaf(__uint_as_float(a[4 + i] & 0xFFFF0000u), __uint_as_float(a[4 + i] & 0xFFFF0000u), s1);
          }
#pragma unroll
          for (int d = 8; d > 0; d >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, d);
            s1 += __shfl_xor_sync(0xffffffffu, s1, d);
          }
          if ((lane & 15) == 0) S.pnr[r0 + r][2 * warp + (lane >> 4)] = s0 + s1;
        }
      }
    }
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
  CTA_SYNC();
  const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  __nv_bfloat16* xs = S.pnx[warp];
#pragma unroll 1
  for (int r = 0; r < cnt; ++r) {
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < 16; ++q) tot += S.pnr[r][q];
    const float rrms = rsqrtf(tot * (1.0f / HD) + 1e-5f);
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[st + r] >> 3) * HD + k0);
    const uint4 va = __ldca(src), vb = __ldca(src + 1);
    const uint32_t a[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const __nv_bfloat16 lo = __float2bfloat16_rn(__uint_as_float(a[i] << 16) * rrms * (1.f + __uint_as_float(wv[i] << 16)));
      const __nv_bfloat16 hi = __float2bfloat16_rn(__uint_as_float(a[i] & 0xFFFF0000u) * rrms * (1.f + __uint_as_float(wv[i] & 0xFFFF0000u)));
      o[i] = (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(xs + 16 * lane) = make_uint4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<uint4*>(xs + 16 * lane + 8) = make_uint4(o[4], o[5], o[6], o[7]);
    __syncwarp();
    if (g == r) {
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = *reinterpret_cast<const uint4*>(xs + 64 * c + 16 * t);
        x[2 * c + 1] = *reinterpret_cast<const uint4*>(xs + 64 * c + 16 * t + 8);
      }
    }
  }
}
#elif OKC_PNORM == 2
__device__ __forceinline__ uint32_t pn2_scale(uint32_t a, uint32_t w, float rrms) {
  const __nv_bfloat16 lo = __float2bfloat16_rn(__uint_as_float(a << 16) * rrms * (1.f + __uint_as_float(w << 16)));
  const __nv_bfloat16 hi = __float2bfloat16_rn(__uint_as_float(a & 0xFFFF0000u) * rrms * (1.f + __uint_as_float(w & 0xFFFF0000u)));
  return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}
__device__ __forceinline__ void load_x_pn2(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  if (g < cnt) {
    const int tok = S.ent[st + g] >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)tok * HD + warp * (64 * NCH) + 16 * t);
    const uint4* wsrc = reinterpret_cast<const uint4*>(p.pnw + warp * (64 * NCH) + 16 * t);
    const float rrms = rsqrtf(__ldcg(p.pnss + tok) * (1.0f / HD) + 1e-5f);
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) {
      const uint4 v = __ldcg(src + (c >> 1) * 8 + (c & 1)), w = __ldg(wsrc + (c >> 1) * 8 + (c & 1));
      x[c] = make_uint4(pn2_scale(v.x, w.x, rrms), pn2_scale(v.y, w.y, rrms), pn2_scale(v.z, w.z, rrms), pn2_scale(v.w, w.w, rrms));
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
  }
}
#endif
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (TIDX == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];
  uint32_t keep = 0;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t K92 = 0x6D806D80u;
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);
}
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
      }
    }
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      CTA_SYNC();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
  return;
  if (OKC_FATSTATIC && S.njF > 0) {
    if (TIDX == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  const int n = min(OKC_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
static_assert(!OKC_EJ || (OKC_WS && !SKDYN), "OKC_EJ: the warp-specialized ring, static shares only");
static_assert(!OKC_WSP1 || OKC_WS, "OKC_WSP1: the warp-specialized ring");
#define OKC_WSRF 0
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
#define WS_LASTSEG
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  int nU = v1 - v0;
  auto unit_at = [&](int i) { return v0 + i; };
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
  bool bdj = false;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  const int ist = ((OKC_WSDRY >> PB) & 1) && nU > 0 ? -1 : 0;
  static_assert(!OKC_WS2 || (OKC_NS >= 4 && OKC_NW == 8 && !OKC_WSER && !OKC_WSNB && !OKC_BD && !OKC_EJ && !OKC_WSX2 && NRB >= 4),
                "OKC_WS2: NS >= 4, NW 8, NRB >= 4; no WSER / WSNB / BD / EJ / WSX2");
  int nb = 1;
  static_assert(!OKC_MDYN || (!OKC_WSDRY && !OKC_WS2 && OKC_WSPW == 2 && OKC_DF && OKC_WSB && !OKC_WSER),
                "OKC_MDYN: the base WS loop with the producer warp (WSPW 2) and the data flag");
  for (int i = ist; OKC_MDYN || i < nU; i += nb) {
    const bool dry = i < 0;
#if OKC_MDYN
    int um;
    {
      const int qq = seq0 + i;
      mbar_wait(bars + qq % OKC_NS, (uint32_t)((qq / OKC_NS) & 1));
      um = reinterpret_cast<volatile const int*>(S.qu)[qq & 15];
      if (um < 0 || ((um & BFLAG) != 0) != PB) {
        nU = i;
        if (PB && um < 0 && tid == 0) {
          const int bb = qq % NRB;
          mbar_wait(S.wsre + bb, (uint32_t)(((qq / NRB) & 1) ^ 1));
          mbar_arrive1(S.wsrf + bb);
        }
        break;
      }
    }
    const int v = um & ~BFLAG;
#else
    const int v = unit_at(dry ? 0 : i);
#endif
    const int j = njF + v / rbs;
    nb = (OKC_WS2 && !dry && i + 1 < nU && njF + unit_at(i + 1) / rbs == j) ? 2 : 1;
    if (WSBL_ON && PB && !dry && WS_LASTSEG warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (!dry && j != curj) {
      curj = j;
      static_assert(OKC_WS && !OKC_WSP1 && !OKC_BD && !OKC_EJ && !OKC_WS2, "OKC_DF: the base WS loop");
      if (PB) DWAIT(2, warp == 0, load_x_polled(p, S, j, lane, warp, x0));
#if OKC_PNORM == 1
      else if (p.pnw != nullptr) load_x_pnorm(p, S, j, lane, warp, x0);
#elif OKC_PNORM == 2
      else if (p.pnw != nullptr) load_x_pn2(p, S, j, lane, warp, x0);
#endif
      else load_x_regs<false>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + (dry ? 0 : i);
    const int sl = q % OKC_NS;
    if (!dry) DWAIT(0, tid == 0, mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1)));
    if (OKC_DEBUG && i == 0 && tid == 0) DBGXS(PB ? 6 : 12, gtimer());
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    {
#pragma unroll
    for (int rep = 0; rep < (OKC_WSX2 ? 2 : 1); ++rep) {
    static_assert(!OKC_WSX2 || (OKC_NW == 8 && OKC_WSER != 1), "OKC_WSX2: NW 8, WSER != 1");
    const unsigned char* sp = rep ? ring + ((sl + 1) % OKC_NS) * UNIT_BYTES : slot;
    const uint4 scr = rep ? *reinterpret_cast<const uint4*>(sp + UNIT_CODES + warp * 512 + lane * 16) : sc;
#pragma unroll
    for (int c = 0; c < (OKC_SKEL == 1 ? 0 : NCH); ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(sp + (warp * NCH + c) * 512 + lane * 16);
      const uint32_t swd = c < 4 ? (c < 2 ? scr.x : scr.y) : (c < 6 ? scr.z : scr.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    const int bb = q % NRB;
    DWAIT(1, tid == 0, mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1)));
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (OKC_WSPW == 1) { if (q + OKC_NS < N) mbar_arrive1(S.wse + sl); }
      else if (!OKC_WSPW && !OKC_WSER && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(WSBL_ON && PB && WS_LASTSEG i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
    }
  }
  if (WSBL_ON && PB && WS_LASTSEG warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = unit_at(ul), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
  if (OKC_DEBUG && tid == 0) DBGX(PB ? 8 : 7, nU);
  seq = seq0 + nU;
}
#undef WS_LASTSEG
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0), nB = b1 - b0;
  const int njF = S.njF;
  if (lane == 0 && !(OKC_WS2 == 2 && nA > 0) && !OKC_WSPW)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && WSBL_ON) ? N - min(OKC_WSBLK, nB) : N;
  for (int q = 0; OKC_MDYN || q < Nh; ++q) {
    if (!OKC_WSRF && (!OKC_WSB || OKC_WSER == 3) && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const int bb = q % NRB;
    DWAIT(3, lane == 0, mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1)));
#if OKC_MDYN
    __syncwarp();
    const int um = reinterpret_cast<volatile const int*>(S.qu)[q & 15];
    if (um < 0) break;
    const bool PB = (um & BFLAG) != 0;
    const int v = um & ~BFLAG;
#else
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
#endif
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (!OKC_DF && q == nA - 1) {
        REL_SYNCWARP();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();
}
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  static_assert(OKC_WS && !OKC_WSER && !OKC_EJ && !OKC_WS2 && !OKC_WSRF, "OKC_WSPW: the base WS loop");
  const int lane = threadIdx.x & 31;
  WS_JOIN();
  const int a0 = S.wsr[0], b0 = S.wsr[2], nA = S.wsr[1] - a0, N = nA + (S.wsr[3] - b0);
#if OKC_MDYN
  if (lane == 0) {
    const int G = gridDim.x;
    const int nAt = S.njS * RB_A, nBt = S.njS * RB_B;
    const int nAs = nAt - mdyn_pool(nAt, G, false), nBs = nBt - mdyn_pool(nBt, G, true);
    int stg = 0, ia = a0 + S.preissued, ib = b0;
    const int a1 = S.wsr[1], b1 = S.wsr[3];
    auto next = [&]() -> int {
      if (stg == 0) { if (ia < a1) return ia++; stg = 1; }
      if (stg == 1) { const int v = nAs + atomicAdd(p.ctr + 0, 1); if (v < nAt) return v; stg = 2; }
      if (stg == 2) { if (ib < b1) return BFLAG | ib++; stg = 3; }
      if (stg == 3) { const int v = nBs + atomicAdd(p.ctr + 1, 1); if (v < nBt) return BFLAG | v; stg = 4; }
      return -1;
    };
    auto issue = [&](int q) -> bool {
      const int u = next(), sl = q % OKC_NS;
      reinterpret_cast<volatile int*>(S.qu)[q & 15] = u;
      if (u < 0) { mbar_arrive1(S.bars + sl); return false; }
      if (u & BFLAG) ring_issue<true>(p, S, u & ~BFLAG, ring + sl * UNIT_BYTES, S.bars + sl);
      else ring_issue<false>(p, S, u, ring + sl * UNIT_BYTES, S.bars + sl);
      return true;
    };
    bool more = true;
    int q = S.preissued;
    for (; more && q < OKC_NS; ++q) more = issue(q);
    for (; more; ++q) {
      const int r = q - OKC_NS;
      mbar_wait(S.wse + r % OKC_NS, (uint32_t)((r / OKC_NS) & 1));
      more = issue(q);
    }
  }
  (void)N;
#else
  if (lane == 0) {
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
    for (int q = 0; q + OKC_NS < N; ++q) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
  }
#endif
  __syncwarp();
  WS_JOIN();
}
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  if (nF > 0) __trap();
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - mdyn_pool(nS, G, PB);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
}
__device__ __forceinline__ float* ss_cur() {
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  DBG(0);
  if (OKC_DEBUG && tid == 0) DBGXS(9, clock64());
  const bool early = EARLY_P(p);
  if (!early) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    static_assert(FAST1_ON && OKC_SPLIT && !OKC_WGS, "OKC_EARLY 2: the FAST1 warp of the split build polls the ids");
  }
  if (tid >= NT) {
    if (tid >= NT + 32) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  if (tid >= NT - 32) {
    const int ln = tid & 31;
    S.fcnt[ln] = 0;
    if (early) {
      for (int t = ln; t < p.M; t += 32) {
        unsigned long long v;
        for (uint32_t n = 0; (v = ld_relaxed_u64(p.rids + t)) == ~0ull; ++n) {
          if (n > (1u << 26)) __trap();
          __nanosleep(64);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int e = (int)((v >> (8 * k)) & 255) - p.lo;
          S.eid[t * 8 + k] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
        }
      }
    }
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (early) { if (i < p.M * 8) e = S.eid[i]; } else
      if (i < p.M * 8) { e = __ldcg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - mdyn_pool(njob * RB_A, gridDim.x, false);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#if OKC_MEM12
    const int npf = max(0, min(OKC_MEM12, v11 - v01 - n1));
    int pex[OKC_MEM12];
#pragma unroll
    for (int i = 0; i < OKC_MEM12; ++i) {
      const int jj = (v01 + n1 + i) >> RB_A_LOG;
      pex[i] = i < npf ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#endif
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, OKC_WSPW == 1 ? 1 : NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSNB) ? 1 : NW); mbar_init(S.wsre + k, 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      const int v0 = v01, n = n1;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
#if OKC_MDYN
        S.qu[i] = v;
#endif
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
#if OKC_MEM12
      for (int i = 0; i < npf; ++i) {
        const int v = v01 + n1 + i;
        const unsigned char* src = p.wAu + ((size_t)pex[i] * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(UNIT_BYTES) : "memory");
      }
#endif
    }
  }
  for (int li = blockIdx.x * NT + tid; !OKC_NOXPF2 && !early && li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    if (!early) {
      const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
    }
  }
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  DBG(1);
  if (!early) {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  if (tid == 0) {
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A - mdyn_pool(S.njS * RB_A, G, false), nB = S.njS * RB_B - mdyn_pool(S.njS * RB_B, G, true);
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
  if (early) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    if (tid == 0) {
      const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
    }
    CTA_SYNC();
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
  WS_JOIN();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldcg(p.topk_w + tkp * 8 + s) : 0.f;
  }
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    REL_FENCE();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    DWAIT(11, true, while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64));
  }
  CTA_SYNC();
  DBG(4);
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    if (i0 < p.M && early) p.rids[i0] = ~0ull;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
    const int nj = S.njF + S.njS, rows = nj > 0 ? S.jS[nj - 1] + S.jC[nj - 1] : 0;
    for (int i = i0; i < rows * (ID / 8); i += G * NT)
      reinterpret_cast<uint4*>(p.inter)[i] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  }
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
  if (OKC_DEBUG && tid == 0) DBGXS(10, clock64());
  DBG(5);
}
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
  size_t base = ((sizeof(moe_main_ns::Smem) + 127) / 128) * 128;
  size_t xa = (size_t)OKC_NS * moe_main_ns::UNIT_BYTES + (OKC_SKT > 8 && !OKC_WS ? (size_t)moe_main_ns::NW * 8 * moe_main_ns::X1P * 2 : 0);
  xa += OKC_XSMEM;
  return base + xa;
  size_t xb = (size_t)moe_main_ns::NSF * moe_main_ns::UNIT_BYTES + 2 * (size_t)moe_main_ns::FT_T * moe_main_ns::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}
void moe_main_fwd(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid, bool pdl) {
  moe_main_ns::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
  p.wAs = nullptr; p.wBs = nullptr;
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + moe_main_ns::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + moe_main_ns::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  TORCH_CHECK(p.M * 8 <= moe_main_ns::DF_ROWS, "OKC_DF: more entries than marked rows");
  p.inter += (size_t)scratch[2].numel() - (size_t)moe_main_ns::DF_ROWS * moe_main_ns::HD;
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
#if OKC_PNORM
  p.pnw = w.size() > 14 ? (const __nv_bfloat16*)w[14].data_ptr() : nullptr;
  TORCH_CHECK(p.pnw == nullptr || (w[14].numel() == moe_main_ns::HD && w[14].scalar_type() == torch::kBFloat16),
              "MID: w[14] is pre_expert_w, 4096 bf16");
#if OKC_PNORM == 2
  TORCH_CHECK(p.pnw == nullptr || (w.size() > 15 && w[15].scalar_type() == torch::kFloat && w[15].numel() >= p.M),
              "MID (OKC_PNORM 2): w[15] holds each token's sum of squares, FP32");
  p.pnss = p.pnw != nullptr ? (const float*)w[15].data_ptr() : nullptr;
#endif
#else
  TORCH_CHECK(w.size() <= 14, "MID: pre_expert_w given, but this build has no OKC_PNORM");
#endif
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(moe_main_ns::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(moe_main_ns::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    (void)e0; (void)e1;
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  p.rids = nullptr;
  if (pdl) {
    if (scratch.size() > 4) {
      TORCH_CHECK(scratch[4].scalar_type() == torch::kLong && scratch[4].numel() >= p.M, "scratch[4]: int64, M words");
      p.rids = reinterpret_cast<unsigned long long*>(scratch[4].data_ptr());
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(moe_main_ns::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, moe_main_ns::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, moe_main_ns::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) moe_main_ns::moe_fused<true><<<(int)grid, moe_main_ns::NTL, sm, st>>>(p);
  else moe_main_ns::moe_fused<false><<<(int)grid, moe_main_ns::NTL, sm, st>>>(p);
}
#endif
"""
CPP_DECL = """
int64_t attn_per_sm(int64_t L, int64_t page_size, int64_t variant);
int64_t attn_part_half(int64_t L, int64_t page_size, int64_t variant, int64_t fr_nc, int64_t nsplit);
void attn_vt(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
             torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor inv_freq, torch::Tensor out, double c2, int64_t trig, bool pdl);
void attn_fwd(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
              torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
              torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor part_o, torch::Tensor part_ml,
              torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window,
              int64_t nsplit, int64_t rope, double sm_scale, int64_t G, int64_t variant, torch::Tensor dbg,
              torch::Tensor cnt, torch::Tensor gate, int64_t qkv_stride, bool only_main, torch::Tensor fr_o,
              torch::Tensor fr_l, torch::Tensor fr_cnt, torch::Tensor fr_mask, int64_t fr_nc, int64_t fr_last);
void attn_combine_fwd(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor qkv, torch::Tensor gate,
                      torch::Tensor v_scale, torch::Tensor out, int64_t B, int64_t L, int64_t Hq, int64_t Hkv,
                      int64_t nsplit, int64_t variant);
void moe_gemm(torch::Tensor act, torch::Tensor W, torch::Tensor S, torch::Tensor gscale, torch::Tensor out,
              torch::Tensor sorted, torch::Tensor bexp, int64_t local_start, int64_t local_count, int64_t N, int64_t K,
              bool gated, bool fast, int64_t bt, int64_t ntile, int64_t ksplit, int64_t ku, int64_t stages, int64_t pers,
              int64_t part, int64_t nparts, torch::Tensor nids, torch::Tensor ntw, torch::Tensor nnw, torch::Tensor nout,
              torch::Tensor nssp, torch::Tensor ncnt, double eps, int64_t tail, torch::Tensor g2f_cnt);
void moe_align(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, torch::Tensor sorted,
               torch::Tensor bexp, bool lpt);
void moe_align_hot(torch::Tensor ids, int64_t local_start, int64_t local_count, int64_t bt, torch::Tensor sorted,
                   torch::Tensor bexp, bool lpt, int64_t hot_t);
void moe_norm_sum(torch::Tensor y, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw, torch::Tensor out,
                  int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt, int64_t nnt,
                  int64_t nzero, bool early_trigger);
void moe_norm_part(torch::Tensor y, torch::Tensor part, torch::Tensor ids, torch::Tensor tw, torch::Tensor nw,
                   torch::Tensor out, int64_t local_start, int64_t local_count, double eps, torch::Tensor cnt,
                   int64_t nzero, int64_t ct, int64_t threads, bool early_trigger);
void proj_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor part, torch::Tensor out,
              int64_t N, int64_t K, bool is_router, bool skip_combine,
              int64_t bm, int64_t ntile, int64_t nr, int64_t ksplit, int64_t gks, int64_t stages,
              int64_t pdl_flags, torch::Tensor pf);
void attn_boundary_fwd(torch::Tensor a, torch::Tensor s_in, torch::Tensor alpha1, torch::Tensor beta1,
                       torch::Tensor pre_ffn_w, torch::Tensor s_out, torch::Tensor h_out, bool wait_pdl,
                       torch::Tensor cnt, int64_t early_trigger);
std::string graph_dump(int64_t gptr);
void glue_probe_reset();
torch::Tensor glue_probe_read();
torch::Tensor glue_cta_read();
void pooler_route_epilogue_fwd(torch::Tensor c, torch::Tensor pre_expert_w, torch::Tensor router_bias,
                               torch::Tensor local_start, torch::Tensor p_out, torch::Tensor topk_ids,
                               torch::Tensor local_ids, torch::Tensor topk_weights, torch::Tensor g2f_cnt,
                               double router_scale, bool wait_pdl, torch::Tensor al_sorted, torch::Tensor al_bexp,
                               torch::Tensor al_arrive, int64_t al_lc, int64_t al_bt, bool al_lpt, int64_t al_hot,
                               int64_t mode, torch::Tensor rcnt);
void pre_expert_norm_fwd(torch::Tensor proj_part, torch::Tensor p_raw, torch::Tensor pre_expert_w, torch::Tensor p_out, int64_t gks, bool wait_pdl, bool early_trigger);
void route_standalone_fwd(torch::Tensor router_part, torch::Tensor router_bias, torch::Tensor local_start,
                          torch::Tensor topk_ids, torch::Tensor local_ids, torch::Tensor topk_weights,
                          torch::Tensor top8_biased, torch::Tensor top8_scores, torch::Tensor ninth_ids,
                          torch::Tensor ninth_biased, torch::Tensor ninth_scores, int64_t max_prune,
                          int64_t gks, double router_scale, bool wait_pdl, torch::Tensor g2f_cnt,
                          torch::Tensor cnt, int64_t nr_total, bool early_trigger, torch::Tensor mid_ids);
void ffn_boundary_fwd(torch::Tensor f_in, torch::Tensor s_in, torch::Tensor post_ffn_w,
                      torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor next_pre_attn_w,
                      torch::Tensor s_out, torch::Tensor out, bool sliced, bool wait_pdl, bool wide,
                      torch::Tensor f_part, int64_t f_gks, int64_t cl, int64_t mode);
void sl_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t t, int64_t nb, bool early);
// ---- FFN boundary per range of T (BND-21 / BND-30) ----
void attn_boundary_tail_fwd(torch::Tensor a, torch::Tensor s_in, torch::Tensor alpha1, torch::Tensor beta1,
                            torch::Tensor pre_ffn_w, torch::Tensor alpha2, torch::Tensor s_out, torch::Tensor h_out,
                            torch::Tensor tail, bool wait_pdl, int64_t early_trigger, torch::Tensor hf_out, torch::Tensor hp_out);
void ffn_finish_fwd(torch::Tensor f_in, torch::Tensor s_in, torch::Tensor tail, torch::Tensor post_ffn_w,
                    torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor next_pre_attn_w, torch::Tensor s_out,
                    torch::Tensor out, bool wait_pdl);
// ---- end of the FFN boundary block ----

torch::Tensor w12_gv_prepare(torch::Tensor x,int64_t N,int64_t tgt,int64_t stages,int64_t cl);
void w12_gv_run(torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor plan,torch::Tensor kt,torch::Tensor esc,int64_t wpre);
void w12_gv_run_x(torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor kt,torch::Tensor esc,int64_t bm,int64_t tgt,int64_t stages,int64_t wpre);
void w12_gvx_run_x(torch::Tensor x,torch::Tensor W,torch::Tensor out,torch::Tensor kt,torch::Tensor esc,int64_t bm,int64_t stages,int64_t wpre);
void gw_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t ks,
            int64_t sw, int64_t split, int64_t skew, int64_t pollb, int64_t wpre);
void gwr_rp_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t sw);
void gwr3_rp_run(torch::Tensor x, torch::Tensor W, torch::Tensor out, int64_t cfg);
void ts_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t ecap,
            int64_t t01, int64_t wpre);
void ts2_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor esc, int64_t id, int64_t ecap,
             int64_t tb);
int64_t ts2_smem(int64_t id, int64_t ecap);
int64_t rp_lt_add(int64_t M, int64_t N, int64_t K, int64_t base, int64_t algo_id, int64_t tile, int64_t stages,
                  int64_t cluster, int64_t splitk, int64_t red, int64_t swz, int64_t custom, int64_t inner);
int64_t lt_add(int64_t M, int64_t N, int64_t K, int64_t is_tn, int64_t bf16_out, int64_t base, int64_t algo_id,
               int64_t tile, int64_t stages, int64_t cluster, int64_t splitk, int64_t red, int64_t swz, int64_t custom,
               int64_t inner, int64_t batch);
int64_t rp_lt_ws(int64_t h);
void rp_lt_fwd(int64_t h, torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor ws);
void moe_main_fwd(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                  torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid, bool pdl);
void w12rs_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, bool pdl);
void w12s_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, int64_t tb, int64_t var);
void w12q_fwd(torch::Tensor x, torch::Tensor units, torch::Tensor esc, torch::Tensor out, torch::Tensor cnt, int64_t tb,
              int64_t S, int64_t sw, int64_t nt);
void qc_fwd(torch::Tensor x, torch::Tensor W, torch::Tensor out, torch::Tensor cnt, int64_t sw);
"""
QC_QKV = (129, 256, 8)
USE_ATTN_V8O = True
ATT_HINT1G = False
USE_W12_GV = True
COMPOSED_VERSION = "x98bs"
_ext = {}
LEGACY_ATTN_CUDA = r""""""
def _build(attention_v8o=None):
    global _ext
    if attention_v8o is None:
        attention_v8o = USE_ATTN_V8O
    key = bool(attention_v8o)
    if key not in _ext:
        from torch.utils.cpp_extension import load_inline
        cap = torch.cuda.get_device_capability()
        optin = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
        flags = ["-O3", "-lineinfo", "-DOKC_ONLY_FAST", "--ftz=true", "--prec-div=false", "--prec-sqrt=false"]
        if FAST_MATH_LIB:
            flags += ["--use_fast_math"]
        if cap == (9, 0):
            flags += ["-gencode=arch=compute_90a,code=sm_90a"]
        g1_cfgs = list(G1_CONFIGS)
        if optin < 110 * 1024:
            g1_cfgs = [c if c[4] == 3 or c[0] < 32 else c[:4] + (3,) + c[5:] for c in g1_cfgs]
        g1_cases = "\n".join("    CASES_G1({}, {}, {}, {}, {}, {})".format(*c) for c in g1_cfgs)
        g2_cases = "\n".join("    CASES_G2({}, {}, {}, {}, {}, {})".format(*c) for c in G2_CONFIGS)
        selected = CUDA_SRC
        if not key:
            if not LEGACY_ATTN_CUDA:
                raise RuntimeError("USE_ATTN_V8O False needs a build with the legacy attention (tools/build.py --legacy)")
            begin = selected.index("// ==== ATTN ====") + len("// ==== ATTN ====")
            end = selected.index("// ==== MOE ====", begin)
            selected = selected[:begin] + LEGACY_ATTN_CUDA + selected[end:]
        src = selected.replace("G1_CONFIGS", g1_cases).replace("G2_CONFIGS", g2_cases)
        if ATT_NOWAIT_BOUND:
            i0 = src.index("// ==== ATTN ===="); i1 = src.index('__device__ __forceinline__ void pdl_wait() {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.wait;" ::: "memory");\n#endif\n}\n', i0)
            assert i1 < src.index("// ==== MOE ====", i0)
            src = src[:i1] + src[i1:].replace("  asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n", "", 1)
        if GLUE_DEBUG_NOTRAP:
            src = "#define GLUE_DEBUG_NOTRAP 1\n" + src
        if GLUE_PROBE:
            src = "#define GLUE_PROBE 1\n" + src
        if GVX_CARVEOUT:
            src = "#define GVX_CARVEOUT 1\n" + src
        if BND21_FAULT:
            src = "#define BND21_FAULT 1\n" + src
        if ATT_HINT1G:
            src = "#define ATT_HINT1G 1\n" + src
        if TS2_SHORT:
            src = "#define TS2_SHORT %d\n" % TS2_SHORT + src
        cy = ("" if (ATT_CY_PRE, ATT_CY_MASK, ATT_CY_LS) == (1, 3, 3) else
              "_cy%sm%dl%d" % ("a" if ATT_CY_PRE < 0 else ATT_CY_PRE, ATT_CY_MASK, ATT_CY_LS))
        if cy:
            src = "#define OKC_CY_PRE %d\n#define OKC_CY_MASK %d\n#define OKC_CY_LS %d\n" % (ATT_CY_PRE, ATT_CY_MASK, ATT_CY_LS) + src
        if GLUE_DIAG:
            src = "#define GLUE_PROBE 1\n" + "".join("#define GLUE_DIAG_%s 1\n" % c.upper() for c in GLUE_DIAG_PARTS) + src
        tags = (("_anw" if ATT_NOWAIT_BOUND else "") + ("_probe" if GLUE_PROBE else "") + ("_flt" if BND21_FAULT else "")
                + ("_h1g" if ATT_HINT1G else "") + cy + (("_diag" + GLUE_DIAG_PARTS) if GLUE_DIAG else "")
                + ("_ts2s%d" % TS2_SHORT if TS2_SHORT else ""))
        for ns in ("attn_ns", "moe_ns", "layer_ns", "w12_gv_layer", "gw_layer", "ts_layer", "ts2_layer", "moe_main_ns", "w12rs_ns"):
            src = src.replace(ns, ns + "_" + COMPOSED_VERSION + tags + "_a" + str(int(key)))
        _ext[key] = load_inline(
            "okc_decode_layer_" + COMPOSED_VERSION + tags + "_a" + str(int(key)),
            cpp_sources=CPP_DECL,
            cuda_sources=src,
            functions=[
                "attn_per_sm",
                "attn_part_half",
                "attn_fwd",
                "attn_vt",
                "attn_combine_fwd",
                "moe_gemm",
                "moe_align",
                "moe_align_hot",
                "moe_norm_sum",
                "moe_norm_part",
                "proj_fwd",
                "w12_gv_prepare",
                "w12_gv_run",
                "w12_gv_run_x",
                "w12_gvx_run_x",
                "gw_run",
                "gwr_rp_run",
                "gwr3_rp_run",
                "rp_lt_add",
                "lt_add",
                "rp_lt_ws",
                "rp_lt_fwd",
                "ts_fwd",
                "ts2_fwd",
                "ts2_smem",
                "attn_boundary_fwd",
                "graph_dump",
                "glue_probe_reset",
                "glue_probe_read",
                "glue_cta_read",
                "pooler_route_epilogue_fwd",
                "pre_expert_norm_fwd",
                "route_standalone_fwd",
                "ffn_boundary_fwd",
                "sl_fwd",
                "attn_boundary_tail_fwd",
                "ffn_finish_fwd",
                "moe_main_fwd",
                "w12rs_fwd",
                "w12s_fwd",
                "w12q_fwd",
                "qc_fwd",
            ],
            extra_cuda_cflags=flags,
            verbose=False,
        )
    return _ext[key]
_R9_POS = [
    [(14, 7, 8, 15), (30, 23, 24, 31)],
    [(0, 1, 2, 9), (16, 17, 18, 25)],
    [(4, 5, 6, 13), (20, 21, 22, 29)],
    [(10, 11, 12, 19), (26, 27, 28, 3)],
]
_BD_POS = [[[sl if r == 0 else sl - 4 if r == 1 else (sl + 6) % 32 if r == 2 else sl - 6 if sl in (6, 22) else (sl + 2) % 32
             for sl in (6 + 16 * h, 7 + 16 * h, 8 + 16 * h, 15 + 16 * h)] for h in range(2)] for r in range(4)]
def _repack_moe(w, sf, gated, paired=False, r9=False, kp=False):
    e_count, n, kh = w.shape
    k = kh * 2
    dev = w.device
    nt, kc = n // 16, k // 64
    out = torch.empty((e_count, n * kh + n * k // 16), dtype=torch.uint8, device=dev)
    pos = torch.tensor(_BD_POS, dtype=torch.int32, device=dev)
    r9_pos = torch.tensor(_R9_POS, dtype=torch.int64, device=dev)
    cbit = torch.arange(4, dtype=torch.int64, device=dev)
    for e in range(e_count):
        b = w[e]
        codes = torch.stack((b & 0xF, b >> 4), dim=-1)
        if kp:
            codes = codes.view(nt, 2, 8, kc, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
        else:
            codes = codes.view(nt, 2, 8, kc, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
        codes = codes.reshape(nt, kc, 32, 4, 4, 2).to(torch.int32)
        if r9:
            bits = ((codes.unsqueeze(-1).long() >> cbit) & 1) << r9_pos
            word = bits.sum(dim=(-3, -2, -1)).to(torch.int32)
        else:
            word = torch.zeros(codes.shape[:-2], dtype=torch.int64, device=dev)
            for cb in range(4):
                word += (((codes >> cb) & 1) << pos[:, :, cb]).sum(dim=(-2, -1), dtype=torch.int64)
            word = word.to(torch.int32)
        cw = word.view(torch.uint8).reshape(nt, kc, 512)
        s = sf[e].view(torch.uint8).view(nt, 2, 8, kc, 4).permute(0, 3, 2, 1, 4)
        if kp:
            s = s.permute(0, 1, 2, 4, 3).reshape(nt, kc, 32, 2)
            if gated:
                h = nt // 2
                rec = torch.cat((cw[:h], cw[h:], torch.stack((s[:h], s[h:]), dim=-2).reshape(h, kc, 128)), dim=-1)
            elif paired:
                rec = torch.cat(
                    (cw[0::2], cw[1::2], torch.stack((s[0::2], s[1::2]), dim=-2).reshape(nt // 2, kc, 128)),
                    dim=-1,
                )
            else:
                rec = torch.cat((cw, s.reshape(nt, kc, 64)), dim=-1)
            out[e] = rec.reshape(-1)
            continue
        if r9:
            s = s.long()
            words = []
            for ke in (0, 2):
                a, b_s, c, d = s[..., 0, ke], s[..., 1, ke], s[..., 0, ke + 1], s[..., 1, ke + 1]
                words.append(
                    (a << 4) | (b_s << 20) | ((c & 15) << 28) | (c >> 4) | ((d & 15) << 12) | ((d >> 4) << 16)
                )
            s = torch.stack(words, dim=-1).to(torch.int32).contiguous().view(torch.uint8)
        s = s.reshape(nt, kc, 64)
        if gated:
            h = nt // 2
            rec = torch.cat((cw[:h], cw[h:], s[:h], s[h:]), dim=-1)
        elif paired:
            rec = torch.cat((cw[0::2], cw[1::2], s[0::2], s[1::2]), dim=-1)
        else:
            rec = torch.cat((cw, s), dim=-1)
        out[e] = rec.reshape(-1)
    return out
def _repack_bd(w, sf, gated, paired=False):
    e_count, n, kh = w.shape
    k = kh * 2
    dev = w.device
    nt, kq = n // 16, k // 128
    out = torch.empty((e_count, n * kh + n * k // 16), dtype=torch.uint8, device=dev)
    pos = torch.tensor(_BD_POS, dtype=torch.int32, device=dev)
    for e in range(e_count):
        b = w[e]
        codes = torch.stack((b & 0xF, b >> 4), dim=-1).to(torch.int32)
        codes = codes.view(nt, 2, 8, kq, 2, 4, 2, 4, 2).permute(0, 3, 6, 2, 5, 7, 4, 1, 8)
        codes = codes.reshape(nt, kq, 2, 32, 4, 4, 2)
        word = torch.zeros(codes.shape[:-2], dtype=torch.int64, device=dev)
        for cb in range(4):
            word += (((codes >> cb) & 1) << pos[:, :, cb]).sum(dim=(-2, -1), dtype=torch.int64)
        cw = word.to(torch.int32).contiguous().view(torch.uint8).reshape(nt, kq, 1024)
        sc = (sf[e].view(torch.uint8).view(nt, 2, 8, kq, 4, 2).permute(0, 3, 2, 4, 1, 5) & 0x7F).to(torch.int64)
        v0, v1, v2, v3 = sc[..., 0, 0], sc[..., 0, 1], sc[..., 1, 0], sc[..., 1, 1]
        sw = (v0 << 20) | (v1 << 13) | (v2 << 6) | ((v3 & 31) << 27) | (v3 >> 5)
        sw = sw.reshape(nt, kq, 32).to(torch.int32)
        if gated:
            h = nt // 2
            t0, t1 = slice(0, h), slice(h, nt)
        else:
            assert paired, "BD: two n16 tiles per record"
            t0, t1 = slice(0, nt, 2), slice(1, nt, 2)
        swb = torch.stack((sw[t0], sw[t1]), dim=-1).contiguous().view(torch.uint8).reshape(nt // 2, kq, 256)
        out[e] = torch.cat((cw[t0], cw[t1], swb), dim=-1).reshape(-1)
    return out
def _fast_scales(sf):
    b = sf.view(torch.uint8)
    exp = (b >> 3) & 0xF
    return bool(((b & 0x80) == 0).all() and (exp > 0).all() and (b != 0x7F).all())
def _repack_bf16_kperm(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    return (
        w.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
        .permute(0, 3, 5, 2, 4, 6, 1, 7)
        .contiguous()
        .view(n // 16, k // 64, 4, 32, 8)
    )
def _repack_fp32_pair_kperm(w: torch.Tensor) -> torch.Tensor:
    wf = w.float().contiguous()
    w_hi = wf.to(torch.bfloat16)
    w_lo = (wf - w_hi.float()).to(torch.bfloat16)
    return torch.stack((_repack_bf16_kperm(w_hi), _repack_bf16_kperm(w_lo)), dim=2).contiguous()
def _wkey(gated, paired, r9, kp=False, bd=False):
    if bd:
        return "w13bd" if gated else "w2pbd"
    return ("w13" if gated else "w2p" if paired else "w2") + ("r9" if r9 else "") + ("kp" if kp else "")
def _wskey(key, cfg):
    return f"{key}ws{cfg[1]}.{cfg[2]}.{cfg[3]}"
def _wfor(state, cfg, gated):
    key = _wkey(gated, not gated and bool(cfg[5] & 2048), bool(cfg[5] & 16384), bool(cfg[5] & 65536), _bd(cfg))
    return state[_wskey(key, cfg) if cfg[5] & WSB else key]
def _ws_ok(c, gated, state):
    if not c[5] & WSB:
        return c
    key = _wkey(gated, not gated and bool(c[5] & 2048), bool(c[5] & 16384), bool(c[5] & 65536), _bd(c))
    return c if c in TILE_CONFIGS and _wskey(key, c) in state else c[:5] + (c[5] & ~WSB,)
def _repack_ws(rec, cfg, tpe, kc64):
    _, ntile, ksplit, ku, _, _ = cfg
    e = rec.shape[0]
    nch = kc64 // (ksplit * ku)
    v = rec.view(e, tpe // ntile, ntile, ksplit, nch, rec.shape[1] // (tpe * ksplit * nch))
    return v.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, -1)
def _nsplit(b, l, hkv, page_size, window, max_seq, sms, variant, per_sm_cache):
    pairs = hkv // 2
    span = min(max_seq, window - 1 + l) if window else max_seq
    tiles = max(1, (span + 63) // 64)
    if window and b >= 4 and tiles <= 36:
        return min(tiles, max(1, sms // (b * pairs)))
    per_sm = per_sm_cache[(l, page_size, variant & 64)]
    if l == 1 and not window and b == 1:
        return min(128, tiles, sms * B1_FULL_WAVES)
    if l == 1 and not window and b >= 16:
        return min(tiles, 384 // (b * pairs))
    if l == 8 and (variant & 64) and not window and b >= 4 and b * pairs <= min(32, sms):
        return sms // (b * pairs) + 2
    waves = 1 if (b * pairs <= 8 and tiles <= 64) or (l == 1 and not window and b >= 16) else 2
    target = max(1, waves * per_sm * sms // (b * pairs))
    return max(1, min(128, tiles, (tiles + 1) // 2, target))
def _v10_tiles(length, window, max_len, mini=False):
    span = min(window + length - 1, max_len) if window else max_len
    tiles = (span + 63) // 64
    if mini and length > 1 and span > 64 and 1 <= span % 64 <= length:
        tiles -= 1
    return tiles
def _v10_plan(batch, length, window, max_len, kv_pairs, sms, per_sm, mini=False):
    tiles = _v10_tiles(length, window, max_len, mini)
    work = batch * kv_pairs
    if work * tiles >= 8 * per_sm * sms:
        ctas = per_sm * sms
    elif length == 1 or work * tiles >= 9 * sms:
        ctas = 2 * sms
    else:
        ctas = sms
    nsplit = max(1, min(ctas // work, tiles, 128))
    groups = 1 if nsplit <= 4 else 2 if nsplit <= 16 else 4 if nsplit <= 64 else 8
    return nsplit, groups
def _attn_plan_v10(batch, length, hkv, page, window, max_len, sms, rope, sm90, per_sm):
    variant = 0
    if length == 8 and page == 1 and batch * (hkv // 2) * _v10_tiles(length, window, max_len) >= _V10_WS_TILES * sms:
        variant |= 64
        if _V10_WS_NC4 and batch * (hkv // 2) * _v10_tiles(length, window, max_len) >= _V10_WS_NC4_TILES * sms:
            variant |= 65536
    ps0 = per_sm(length, page, variant)
    nsplit, groups = _v10_plan(batch, length, window, max_len, hkv // 2, sms, ps0)
    tiles = _v10_tiles(length, window, max_len)
    if _V10_SWAB and length == 1 and page == 1 and (_V10_SWAB_B1_FULL or batch > 1 or window):
        ps = per_sm(length, page, variant | 262144)
        ns, gs = _v10_plan(batch, length, window, max_len, hkv // 2, sms, ps)
        if tiles >= (_V10_SWAB_TILES if batch * (hkv // 2) * ns <= 2 * sms else _V10_SWAB_TILES_FULL) * ns:
            variant |= 262144
            ps0, nsplit, groups = ps, ns, gs
    if length == 8 and not variant & 64 and sm90:
        t2 = _v10_tiles(length, window, max_len, True)
        n2, g2 = _v10_plan(batch, length, window, max_len, hkv // 2, sms, ps0, True)
        if t2 < tiles and t2 % n2 == 0 and t2 // n2 < -(-tiles // nsplit):
            nsplit, groups, tiles = n2, g2, t2
            variant |= 8192
    work = batch * (hkv // 2)
    if page == 1 and _V10_TILE_GROUPS and not variant & 64 and nsplit * work <= sms:
        if length == 1:
            variant |= 16
            if tiles < 4 * nsplit:
                nsplit = (nsplit + 1) // 2
        elif _V10_TG_VERIFY and tiles >= _V10_TG_VERIFY_TILES * nsplit and sm90:
            variant |= 16
    if variant & 64 and not variant & ATT_DEV_UNIFORM and work <= min(32, sms):
        nsplit = sms // work + 2
        if _V10_STREAM and not window and not rope and sms < 9 * work:
            variant |= 2048 | (_V10_SK_D << 20)
            nsplit += 1
    if LEAN_COMBINE:
        variant |= 32768
        if _V10_ONEWAVE_COMBINE and variant & 64:
            variant |= 131072
    if (_V10_HEAD_SPLIT and page == 1 and length == 8 and not variant & (64 | 16 | 8192)
            and 2 * work * nsplit <= sms and sm90):
        variant |= 524288
    if (_V10_ST2_VERIFY and page == 1 and length == 8 and not variant & (64 | 16 | 524288) and work * nsplit <= sms
            and tiles >= _V10_ST2_TILES * nsplit and -(-tiles // nsplit) % 2 == 0 and sm90):
        variant |= 128
    if (_V10_CLUSTER_DEC and length == 1 and page == 1 and variant & 16 and not variant & 262144 and nsplit <= 16
            and _V10_CLD_WORK[0] <= work <= _V10_CLD_WORK[1] and sm90):
        variant |= 16384
    if (_V10_HEAD_SPLIT_DEC and length == 1 and page == 1 and variant & 16 and not variant & (262144 | 16384)
            and 2 * work * nsplit <= sms):
        variant |= 524288
        if _V10_HS_CLUSTER and nsplit <= 16 and sm90:
            variant |= 16384
    if (_V10_CYCLIC and page == 1 and not window and variant & 16 and not variant & (64 | 8192 | 16384)
            and (variant & 262144 if length == 1 else nsplit > 8)):
        variant |= 512
    np_ = (nsplit + 1 if _V10_NC4MERGE else 2 * nsplit) if variant & 64 and variant & 65536 else nsplit
    return variant, nsplit, groups, np_
FR_MAXSPLIT = 256
def _fr_check():
    for name, tab, fr in (("_O76", _O76_TILES, _O76_FR), ("_O75", _O75_TILES, _O75_FR)):
        assert isinstance(tab, tuple), f"{name}_TILES: a tuple of (lo, hi) bands of tiles"
        assert fr in (0, 1, 2, 4, 8), f"{name}_FR: 0, 1, 2, 4 or 8 workspace copies"
        prev = 0
        for band in tab:
            assert isinstance(band, tuple) and len(band) == 2, f"{name}_TILES entry {band}: (lo, hi)"
            lo, hi = band
            assert prev < lo <= hi, f"{name}_TILES entry {band}: sorted disjoint bands, 1 <= lo <= hi"
            prev = hi
    assert _V8ST == (0, 0) or 1 <= _V8ST[0] <= _V8ST[1], "_V8ST: (0, 0) or an inclusive range of tiles"
    assert _V8ST_FR in (0, 1, 2, 4, 8), "_V8ST_FR: 0, 1, 2, 4 or 8 workspace copies"
def _fr_route(batch, length, page, window, rope, max_len, sms, cc):
    if batch != 1 or page != 1 or window or rope or length not in (1, 8):
        return None
    tab, fr, cy, arch = (_O76_TILES, _O76_FR, _O76_CY, _O76_ARCH) if length == 1 else (_O75_TILES, _O75_FR, _O75_CY, _O75_ARCH)
    tiles = _v10_tiles(length, window, max_len)
    if length == 8 and _V8ST[0] <= tiles <= _V8ST[1] and tuple(cc) == (9, 0):
        k = 2 * -(-tiles // (2 * min(_V8ST_SPLITS, sms)))
        nsplit = -(-tiles // k)
        if -(-tiles // nsplit) % 2 == 0 and nsplit <= sms:
            return 128 | (32768 if LEAN_COMBINE else 0), nsplit, _V8ST_FR
    if not any(lo <= tiles <= hi for lo, hi in tab) or (arch is not None and tuple(cc) != arch):
        return None
    nsplit = max(1, min(tiles, 2 * sms * 21 // 22))
    assert nsplit <= FR_MAXSPLIT, f"FR route: {nsplit} splits (the row masks hold {FR_MAXSPLIT})"
    variant = (262144 if length == 1 else 0) | (512 if cy and nsplit > 8 else 0) | (32768 if LEAN_COMBINE else 0)
    return variant, nsplit, fr
def _fr_prepare(dev, state):
    state["fr_ws"] = {}
    lens = [ln for ln, tab, fr in ((1, _O76_TILES, _O76_FR), (8, _O75_TILES or _V8ST != (0, 0), _O75_FR or _V8ST_FR)) if tab and fr]
    if not lens and ATT_FR_B == (0, 0):
        return
    pool = torch.cuda.MemPool()
    state["fr_pool"] = pool
    groups = NUM_KV_HEADS // 2
    with torch.cuda.use_mem_pool(pool):
        for ln in lens:
            rows = NUM_KV_HEADS * 8 * ln
            cnt = torch.zeros((FR_MAXSPLIT + 1, groups * 8), dtype=torch.int32, device=dev)
            state["fr_ws"][ln] = (torch.zeros(8 * rows * HEAD_DIM, dtype=torch.float32, device=dev),
                                  torch.zeros(8 * rows, dtype=torch.float32, device=dev),
                                  [cnt[n] for n in range(FR_MAXSPLIT + 1)], torch.zeros(rows * 8, dtype=torch.int32, device=dev))
        if ATT_FR_B != (0, 0):
            rows = ATT_FR_B[1] * NUM_KV_HEADS * 8
            cnt = torch.zeros((FR_MAXSPLIT + 1, ATT_FR_B[1] * groups * 8), dtype=torch.int32, device=dev)
            state["fr_b"] = (torch.zeros(ATT_FR_COPIES * rows * HEAD_DIM, dtype=torch.float32, device=dev),
                             torch.zeros(ATT_FR_COPIES * rows, dtype=torch.float32, device=dev),
                             [cnt[n] for n in range(FR_MAXSPLIT + 1)], torch.zeros(rows * 8, dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
def _legacy_nsplit(b, l, hkv, page_size, window, max_seq, sms, variant, per_sm_cache):
    pairs = hkv // 2
    span = min(max_seq, window - 1 + l) if window else max_seq
    tiles = max(1, (span + 63) // 64)
    if window and b >= 4 and tiles <= 36:
        return min(tiles, max(1, sms // (b * pairs)))
    per_sm = per_sm_cache[(l, page_size, variant & 64)]
    if l == 1 and not window and b == 1:
        return min(tiles, sms * B1_FULL_WAVES)
    if l == 1 and not window and b >= 16:
        return min(tiles, 384 // (b * pairs))
    waves = 1 if (b * pairs <= 8 and tiles <= 64) or (l == 1 and not window and b >= 16) else 2
    target = max(1, waves * per_sm * sms // (b * pairs))
    return max(1, min(tiles, (tiles + 1) // 2, target))
MAX_PART_ELEMS = 64 * 256 * 8 * 16
MAX_STATIC_T = 512
W12_REC=1536
W12_ESC_CAP=63
def _gv_pack(rec: torch.Tensor, tgt: int) -> torch.Tensor:
    nt, kc = rec.shape[:2]
    tgk = 8 // tgt
    r = rec.reshape(nt, kc, -1)
    return r.view(nt // tgt, tgt, kc // tgk, tgk, r.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
def _compress_w12(w: torch.Tensor):
    p = _repack_bf16_kperm(w)
    nt, kc = p.shape[:2]
    u = p.view(torch.int16).to(torch.int32) & 0xFFFF
    hi, lo = u >> 8, u & 0xFF
    e7, sign = hi & 0x7F, hi >> 7
    tile = torch.arange(nt, device=w.device, dtype=torch.int64).view(nt, 1, 1, 1, 1)
    cnt = torch.bincount((tile * 128 + e7).flatten(), minlength=nt * 128).view(nt, 128)
    cs = F.pad(cnt.cumsum(1), (1, 0))
    e0 = (cs[:, 8:] - cs[:, :-8]).argmax(1).to(torch.int32)
    idx = e7 - e0.view(nt, 1, 1, 1, 1)
    ok = (idx >= 0) & (idx <= 7)
    esc = ~ok
    n_esc = esc.view(nt, -1).sum(-1)
    if int(n_esc.max()) > W12_ESC_CAP:
        return None
    code = torch.where(ok, (sign << 3) | idx, 0)
    lowb = torch.where(ok, lo, 0)
    lowp = lowb.view(nt, kc, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nt, kc, 1024)
    codep = (code[..., :4] | (code[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nt, kc, 512)
    rec = torch.cat([lowp, codep], dim=2).to(torch.uint8).contiguous()
    tab = torch.zeros(nt, W12_ESC_CAP + 1, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = n_esc.to(torch.int32)
    ei = esc.nonzero()
    if len(ei):
        t_, c_, kt, ln, el = ei.unbind(1)
        rank = torch.arange(len(ei), device=w.device) - torch.searchsorted(t_, t_)
        row = 8 * ((el >> 1) & 1) + (ln >> 2)
        k = 64 * c_ + 16 * (ln & 3) + 4 * kt + 2 * (el >> 2) + (el & 1)
        tab[t_, 1 + rank, 0] = (k | (row << 16)).to(torch.int32)
        tab[t_, 1 + rank, 1] = u[t_, c_, kt, ln, el]
    return rec, (e0 * 0x01010101).contiguous(), tab
def _w12_pair(w: torch.Tensor):
    n2, k = w.shape
    p = n2 // 2
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(p, 2, k // 64, 4, 16)
    hi, lo = u >> 8, u & 0xFF
    e7, sign = hi & 0x7F, hi >> 7
    pid = torch.arange(p, device=w.device, dtype=torch.int64).view(p, 1, 1, 1, 1)
    cnt = torch.bincount((pid * 128 + e7).flatten(), minlength=p * 128).view(p, 128)
    cs = F.pad(cnt.cumsum(1), (1, 0))
    e0 = (cs[:, 8:] - cs[:, :-8]).argmax(1).to(torch.int32)
    idx = e7 - e0.view(p, 1, 1, 1, 1)
    ok = (idx >= 0) & (idx <= 7)
    esc = ~ok
    n_esc = esc.view(p, -1).sum(-1)
    if int(n_esc.max()) > W12_ESC_CAP:
        return None
    code = torch.where(ok, (sign << 3) | idx, 0).view(p, 2, k // 64, 4, 2, 2, 4)
    low = torch.where(ok, lo, 0).permute(0, 2, 1, 3, 4).reshape(p, k // 64, 128)
    cw = (code[..., 0, :] | (code[..., 1, :] << 4)).permute(0, 2, 1, 3, 4, 5).reshape(p, k // 64, 64)
    rec = torch.cat([low, cw], dim=2).to(torch.uint8).reshape(p, k // 512, 1536).contiguous()
    tab = torch.zeros(p, W12_ESC_CAP + 1, 2, dtype=torch.int32, device=w.device)
    tab[:, 0, 0] = n_esc.to(torch.int32)
    ei = esc.nonzero()
    if len(ei):
        p_, g_, c_, t_, e_ = ei.unbind(1)
        rank = torch.arange(len(ei), device=w.device) - torch.searchsorted(p_, p_)
        tab[p_, 1 + rank, 0] = (64 * c_ + 16 * t_ + e_ | (g_ << 16)).to(torch.int32)
        tab[p_, 1 + rank, 1] = u[p_, g_, c_, t_, e_]
    return rec, (e0 * 0x01010101).contiguous(), tab
def _gvx_pack(w: torch.Tensor):
    n, k = w.shape
    if n % 18 or k % 512:
        return None
    g = n // 18
    r, q = _compress_w12(w[: 16 * g]), _w12_pair(w[16 * g:])
    if r is None or q is None:
        return None
    units = torch.cat([_gv_pack(r[0], 1).view(g, k // 512, 8 * 1536), q[0]], dim=2).contiguous()
    return units, torch.stack([r[1], q[1]], 1).contiguous(), torch.stack([r[2], q[2]], 1).contiguous()
DR_SIGN_POS = (3, 19, 7, 23, 11, 27, 15, 31)
DR_IDX_POS4 = (0, 8, 16, 24, 4, 12, 20, 28)
DR_SIGN_POS4 = (7, 15, 23, 31, 11, 19, 27, 3)
def _dr_units(w: torch.Tensor, nat: bool = False) -> torch.Tensor:
    n, k = w.shape
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if nat:
        u = u.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7)
    else:
        u = u.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
    return u.reshape(n // 16, k // 64, 32, 32)
def _dr_code_pos(fmt: int):
    return (tuple(4 * i for i in range(8)), DR_SIGN_POS) if fmt == 1 else (DR_IDX_POS4, DR_SIGN_POS4)
def _dr_w12(v: torch.Tensor, fmt: int = 1):
    nt, kc = v.shape[:2]
    lo, sign, e7 = v & 255, v >> 15, (v >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    d = e7 - base
    ok = (d >= 0) & (d < 8)
    d = torch.where(ok, d, 0).view(nt, kc, 32, 4, 8).long()
    ipos, spos = _dr_code_pos(fmt)
    sh = torch.tensor(ipos, device=v.device)
    pos = torch.tensor(spos, device=v.device)
    code = ((d << sh) | (sign.view(nt, kc, 32, 4, 8).long() << pos)).sum(-1)
    code = (code - (code >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.uint8).view(nt, kc, 32, 16)
    lo8 = lo.to(torch.uint8)
    units = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(nt, kc, 1536)
    t01 = sum((base + i) << (8 * i) for i in range(8))
    er, ec, el, ev = (~ok).nonzero().unbind(1)
    return units, t01 - (1 << 64) if t01 >= 1 << 63 else t01, (er, ec, el, ev, (e7[er, ec, el, ev] ^ base).long())
def _w12rs_pack(w: torch.Tensor, s: int = 1, cap: int = 32, lane_cap: int = 4):
    n, k = w.shape
    nft, nk = n // 64, k // 64 // s
    units, t01, (er, ec, el, ev, x7) = _dr_w12(_dr_units(w, nat=True), 4)
    st = units.view(nft, 4, s, nk, 1536).permute(0, 2, 3, 1, 4).contiguous().view(-1)
    esc = torch.full((nft * s * 8, cap), -1, dtype=torch.int32, device=w.device)
    if len(er):
        sp, i = ec // nk, ec % nk
        lid = ((er // 4 * s + sp) * 2 + i % 2) * 4 + er % 4
        j = i // 2
        o = torch.argsort(lid * 4096 + j, stable=True)
        lid, j, el, ev, x7 = lid[o], j[o], el[o], ev[o], x7[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(lid, lid)
        if int(rank.max()) >= cap or int(torch.bincount(lid.long() * 32 + el.long()).max()) > lane_cap:
            return None
        ent = (j.long() << 18) | (el.long() << 13) | ((ev // 2).long() << 8) | ((ev % 2).long() << 7) | x7.long()
        esc[lid, rank] = (ent - (ent >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return st, esc, (t01 & 255) * 0x01010101
def _w12s_esc(esc: torch.Tensor):
    nl = esc.shape[0]
    li, ri = (esc != -1).nonzero().unbind(1)
    q = torch.full((nl * 32, 4), -1, dtype=torch.int32, device=esc.device)
    if len(li):
        key = li * 32 + ((esc.long()[li, ri] & 0xFFFFFFFF) >> 13) % 32
        o = torch.argsort(key, stable=True)
        key, li, ri = key[o], li[o], ri[o]
        rank = torch.arange(len(o), device=esc.device) - torch.searchsorted(key, key)
        if int(rank.max()) >= 4:
            return None
        q[key, rank] = esc[li, ri]
    return q
def _w12s_esc_ok(q: torch.Tensor) -> bool:
    e, v = q.long() & 0xFFFFFFFF, q != -1
    lane = torch.arange(q.shape[0], device=q.device) % 32
    st = torch.where(v, e >> 18, torch.full_like(e, 1 << 40))
    return bool(((((e >> 13) & 31) == lane[:, None]) | ~v).all()) and bool((v[:, 1:] <= v[:, :-1]).all()) and \
        bool((st[:, 1:] >= st[:, :-1]).all())
def _w12rs_unpack(st: torch.Tensor, esc: torch.Tensor, tb: int, n: int, k: int, s: int = 1) -> torch.Tensor:
    nt, kc, nft = n // 16, k // 64, n // 64
    nk = kc // s
    u = st.view(nft, s, nk, 4, 3, 32, 16).to(torch.int32)
    lo = torch.cat([u[:, :, :, :, 0], u[:, :, :, :, 1]], dim=-1)
    cb = u[:, :, :, :, 2].view(nft, s, nk, 4, 32, 4, 4)
    cw = (cb[..., 0] | cb[..., 1] << 8 | cb[..., 2] << 16 | cb[..., 3].long() << 24).long()
    base = tb & 255
    vals = torch.empty(nft, s, nk, 4, 32, 32, dtype=torch.int64, device=st.device)
    for q in range(4):
        word = cw[..., q]
        rot = ((word >> 4) | (word << 28)) & 0xFFFFFFFF
        hl = ((word & 0x87878787) + base * 0x01010101) & 0xFFFFFFFF
        hh = ((rot & 0x87878787) + base * 0x01010101) & 0xFFFFFFFF
        for e in range(8):
            hb = ((hl if e < 4 else hh) >> (8 * (e % 4))) & 0xFF
            vals[..., 8 * q + e] = (hb << 8) | lo[..., 8 * q + e]
    li, ri = (esc != -1).nonzero().unbind(1)
    if len(li):
        ent = esc.long()[li, ri] & 0xFFFFFFFF
        jj, ln, rg, hf, xx = ent >> 18, (ent >> 13) & 31, (ent >> 8) & 15, (ent >> 7) & 1, ent & 127
        w_, g_, cta = li % 4, (li // 4) % 2, li // 8
        vals[cta // s, cta % s, 2 * jj + g_, w_, ln, 2 * rg + hf] ^= xx << 8
    v = vals.permute(0, 3, 1, 2, 4, 5).reshape(nt, kc, 32, 32)
    wv = v.view(nt, kc, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 4, 5, 3, 7).reshape(n, k)
    return (wv - (wv >= 1 << 15).long() * (1 << 16)).to(torch.int16)
def _w12q_kb(nk: int, s: int) -> list:
    return [sp * nk // s for sp in range(s + 1)]
def _w12q_pack(w: torch.Tensor, s: int, g: int = 2):
    n, k = w.shape
    nk, nft = k // 64, n // 64
    units, t01, (er, ec, el, ev, x7) = _dr_w12(_dr_units(w, nat=True), 4)
    st = units.view(nft // g, g, 4, nk, 1536).permute(0, 3, 1, 2, 4).contiguous().view(-1)
    q = torch.full((nft * s * 4, 32, 4), -1, dtype=torch.int32, device=w.device)
    if len(er):
        kb = torch.tensor(_w12q_kb(nk, s), device=w.device)
        sp = torch.searchsorted(kb, ec.long(), right=True) - 1
        j = ec.long() - kb[sp]
        lid = (((er.long() // 4) * s + sp) * 4 + er.long() % 4) * 32 + el.long()
        o = torch.argsort(lid * 4096 + j, stable=True)
        lid, j, el, ev, x7 = lid[o], j[o], el[o], ev[o], x7[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(lid, lid)
        if int(rank.max()) >= 4:
            return None
        ent = (j << 18) | (el.long() << 13) | ((ev // 2).long() << 8) | ((ev % 2).long() << 7) | x7.long()
        q[lid // 32, lid % 32, rank] = (ent - (ent >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return st, q, (t01 & 255) * 0x01010101
def _qc_pack(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    lg = w.contiguous().view(n // 144, 144, 2, k // 128, 8, 8).permute(0, 2, 3, 1, 4, 5)
    ri = torch.arange(144, device=w.device)[:, None]
    return lg[:, :, :, ri, torch.arange(8, device=w.device)[None, :] ^ (ri % 8)].contiguous()
def _qc_unpack(q: torch.Tensor, n: int, k: int) -> torch.Tensor:
    ri = torch.arange(144, device=q.device)[:, None]
    lg = q.view(n // 144, 2, k // 128, 144, 8, 8)[:, :, :, ri, torch.arange(8, device=q.device)[None, :] ^ (ri % 8)]
    return lg.permute(0, 3, 1, 2, 4, 5).reshape(n, k)
def _w12q_unpack(st: torch.Tensor, q: torch.Tensor, tb: int, n: int, k: int, s: int, g: int = 2) -> torch.Tensor:
    nk, nft = k // 64, n // 64
    st1 = st.view(nft // g, nk, g, 6144).permute(0, 2, 1, 3).contiguous().view(-1)
    li, ln, ri = (q != -1).nonzero().unbind(1)
    esc = torch.full((nft * 8, 512), -1, dtype=torch.int32, device=q.device)
    if len(li):
        ent = q.long()[li, ln, ri] & 0xFFFFFFFF
        tile, sp, wp = li // (4 * s), (li // 4) % s, li % 4
        kb = torch.tensor(_w12q_kb(nk, s)[:s], device=q.device)
        i = kb[sp] + (ent >> 18)
        ent1 = ((i // 2) << 18) | (ent & ((1 << 18) - 1))
        l1 = (tile * 2 + i % 2) * 4 + wp
        o = torch.argsort(l1, stable=True)
        l1, ent1 = l1[o], ent1[o]
        rank = torch.arange(len(o), device=q.device) - torch.searchsorted(l1, l1)
        esc[l1, rank] = (ent1 - (ent1 >= 1 << 31).long() * (1 << 32)).to(torch.int32)
    return _w12rs_unpack(st1, esc, tb, n, k, 1)
def _w12q_check():
    assert isinstance(W12Q_QKV, tuple), "W12Q_QKV: a tuple of (lo, hi, S, SW)"
    prev = 0
    for ent in W12Q_QKV:
        assert isinstance(ent, tuple) and len(ent) == 4, f"W12Q_QKV entry {ent}: (lo, hi, S, SW)"
        lo, hi, sk, sw = ent
        assert prev < lo <= hi and (hi <= 32 or (65 <= lo and hi <= 128)), \
            f"W12Q_QKV entry {ent}: sorted disjoint ranges, 1 <= lo <= hi <= 32 or 65 <= lo <= hi <= 128"
        assert (sk, sw, 32 if hi <= 32 else 128) in _W12Q_INST, f"W12Q_QKV entry {ent}: instances (S, SW, nt) {sorted(_W12Q_INST)}"
        prev = hi
def _w12q_pick(state, t: int):
    for e in state.get("w12q") or ():
        if e[0] <= t <= e[1]:
            return e
    return None
def _ts_pack(w: torch.Tensor, nt: int, nwr: int, wsk: int, upw: int):
    n, k = w.shape
    r8, ups = nwr * nt, wsk * upw
    if n % (8 * r8) or k % (64 * ups) or 8 * r8 > 256:
        return None
    nr, kc, nw = n // 8, k // 64, nwr * wsk
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(nr, 8, kc, 4, 2, 4, 2)
    u = u.permute(0, 2, 1, 5, 3, 4, 6).reshape(nr, kc, 32, 16)
    lo, sign, e7 = u & 255, u >> 15, (u >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    d = e7 - base
    ok = (d >= 0) & (d < 8)
    d = torch.where(ok, d, 0).view(nr, kc, 32, 2, 8).long()
    sh = torch.arange(8, device=w.device) * 4
    pos = torch.tensor(DR_SIGN_POS, device=w.device)
    code = ((d << sh) | (sign.view(nr, kc, 32, 2, 8).long() << pos)).sum(-1)
    code = (code - (code >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.uint8).view(nr, kc, 256)
    units = torch.cat([lo.to(torch.uint8).reshape(nr, kc, 512), code], dim=2)
    t01 = sum((base + i) << (8 * i) for i in range(8))
    r = torch.arange(nr, device=w.device).view(nr, 1)
    c = torch.arange(kc, device=w.device).view(1, kc)
    cta, wr, ti = r // r8, (r % r8) // nt, r % nt
    st, wk, uu = c // ups, (c % ups) // upw, c % upw
    stream = torch.empty(kc // ups, n // (8 * r8), nw, upw, nt, 768, dtype=torch.uint8, device=w.device)
    sh_ = (nr, kc)
    stream[st.expand(sh_), cta.expand(sh_), (wr * wsk + wk).expand(sh_), uu.expand(sh_), ti.expand(sh_)] = units
    er, ec, el, ev = (~ok).nonzero().unbind(1)
    kk = ec * 64 + 16 * (ev // 4) + 8 * ((ev // 2) % 2) + 2 * (el % 4) + ev % 2
    row = er * 8 + el // 4
    dec = ((sign[er, ec, el, ev] << 15) | (base << 8) | lo[er, ec, el, ev]).to(torch.int16).view(torch.bfloat16)
    delta = (w[row, kk].double() - dec.double()).float()
    ncta = n // (8 * r8)
    ce = row // (8 * r8)
    cnt = torch.bincount(ce, minlength=ncta)
    ecap = (int(cnt.max()) + 1 + 31) // 32 * 32 if len(ce) else 32
    esc = torch.zeros((ncta, ecap, 2), dtype=torch.int32, device=w.device)
    esc[:, :, 0] = 0x7FFFFFFF
    if len(ce):
        o = torch.argsort(ce.long() * (1 << 24) + kk, stable=True)
        ce, kk, row, delta = ce[o], kk[o], row[o], delta[o]
        rank = torch.arange(len(o), device=w.device) - torch.searchsorted(ce, ce)
        esc[ce, rank, 0] = ((kk << 8) | (row % (8 * r8))).to(torch.int32)
        esc[ce, rank, 1] = delta.view(torch.int32)
    return stream.reshape(-1), esc, ecap, t01 - (1 << 64) if t01 >= 1 << 63 else t01
def _ts_pick(state, layer: str, t: int):
    if layer not in TS_LAYERS:
        return None
    c = next((c for lo, hi, c in TS_CFG.get(layer, ()) if lo <= t <= hi and (lo > 16 or layer in TS_LOW)), None)
    r = state.get("ts", {}).get((layer, c[1:])) if c is not None else None
    return r + (c[0],) if r is not None else None
def _ts_wpre(t: int) -> int:
    return int(TS_WPRE) | (2 if t <= TS_RAMP_MAXT else 0)
TS2_GEO = {
    0: (3, 1, 4, 2, 4, 1, 1), 43: (3, 1, 4, 2, 5, 0, 1), 40: (3, 1, 4, 2, 4, 0, 1), 66: (3, 1, 4, 2, 4, 1, 1), 167: (2, 2, 2, 2, 5, 0, 0),
    10: (3, 1, 4, 2, 4, 1, 1), 11: (3, 1, 4, 2, 2, 0, 1), 12: (3, 1, 4, 2, 1, 0, 1),
    202: (4, 1, 4, 1, 4, 0, 1), 203: (3, 1, 4, 2, 2, 2, 1), 204: (3, 1, 4, 2, 2, 2, 1), 13: (3, 1, 4, 2, 2, 2, 1),
    14: (3, 1, 4, 2, 2, 2, 1), 213: (2, 1, 4, 2, 2, 2, 1),
}
TS2_LOCAL = {0: 10, 43: 11, 40: 12, 66: 10, 203: 13, 204: 14}
def _ts2_stream(w: torch.Tensor, nt: int, nwr: int, wsk: int, upw: int, perm: int):
    n, k = w.shape
    r8, ups = nwr * nt, wsk * upw
    rr = 8 * r8
    if n % rr or k % (64 * ups) or rr > 256 or k >= 1 << 23:
        return None
    nr, kc, nw, ncta = n // 8, k // 64, nwr * wsk, n // rr
    dev = w.device
    w16 = w.contiguous().view(torch.int16)
    e7 = (w16.to(torch.int32) >> 8) & 127
    cs = F.pad(torch.bincount(e7.flatten(), minlength=128).cumsum(0), (1, 0))
    base = int((cs[8:] - cs[:-8]).argmax())
    rows = gm = None
    if perm:
        d = e7 - base
        gcnt = ((d < 0) | (d >= 8)).sum(1).view(n // 4, 4).sum(1)
        ng = n // 4
        i = torch.arange(ng, device=dev)
        pos = i % ncta
        snake = torch.where((i // ncta) % 2 == 0, pos, ncta - 1 - pos)
        cta_of = torch.empty(ng, dtype=torch.long, device=dev)
        cta_of[torch.argsort(gcnt, descending=True, stable=True)] = snake
        gm = torch.argsort(cta_of * ng + i).view(ncta, rr // 4)
        rows = (gm.unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(n)
        w16 = w16[rows]
        del d, gcnt
    del e7
    u = (w16.to(torch.int32) & 0xFFFF).view(nr, 8, kc, 4, 2, 4, 2)
    u = u.permute(0, 2, 1, 5, 3, 4, 6).reshape(nr, kc, 32, 16)
    lo, sign, ex = u & 255, u >> 15, (u >> 8) & 127
    dd = ex - base
    ok = (dd >= 0) & (dd < 8)
    dd = torch.where(ok, dd, 0).view(nr, kc, 32, 2, 8).long()
    sh = torch.tensor(DR_IDX_POS4, device=dev)
    pos = torch.tensor(DR_SIGN_POS4, device=dev)
    code = ((dd << sh) | (sign.view(nr, kc, 32, 2, 8).long() << pos)).sum(-1)
    del dd
    code = (code - (code >= 1 << 31).long() * (1 << 32)).to(torch.int32).view(torch.uint8).view(nr, kc, 256)
    units = torch.cat([lo.to(torch.uint8).reshape(nr, kc, 512), code], dim=2)
    r = torch.arange(nr, device=dev).view(nr, 1)
    c = torch.arange(kc, device=dev).view(1, kc)
    cta, wr, ti = r // r8, (r % r8) // nt, r % nt
    st, wk, uu = c // ups, (c % ups) // upw, c % upw
    stream = torch.empty(kc // ups, ncta, nw, upw, nt, 768, dtype=torch.uint8, device=dev)
    sh_ = (nr, kc)
    stream[st.expand(sh_), cta.expand(sh_), (wr * wsk + wk).expand(sh_), uu.expand(sh_), ti.expand(sh_)] = units
    er, ec, el, ev = (~ok).nonzero().unbind(1)
    kk = ec * 64 + 16 * (ev // 4) + 8 * ((ev // 2) % 2) + 2 * (el % 4) + ev % 2
    row = er * 8 + el // 4
    dec = ((sign[er, ec, el, ev] << 15) | (base << 8) | lo[er, ec, el, ev]).to(torch.int16).view(torch.bfloat16)
    delta = ((w16.view(torch.bfloat16)[row, kk]).double() - dec.double()).float()
    o = torch.argsort((row // rr).long() * (1 << 24) + kk, stable=True)
    row, kk, delta = row[o], kk[o], delta[o]
    del u, lo, sign, ex, ok, code, units
    tb = base * 0x01010101
    st_ = stream.view(kc // ups, ncta, nw, upw, nt, 768)
    un = st_[st.expand(sh_), cta.expand(sh_), (wr * wsk + wk).expand(sh_), uu.expand(sh_), ti.expand(sh_)]
    lo = un[..., :512].reshape(nr, kc, 32, 16).long()
    cw = un[..., 512:].reshape(nr, kc, 32, 2, 4).long()
    word = cw[..., 0] | (cw[..., 1] << 8) | (cw[..., 2] << 16) | (cw[..., 3] << 24)
    m32 = 0xFFFFFFFF
    h0 = ((word & 0x87878787) + tb) & m32
    h1 = ((((word >> 4) | (word << 28)) & m32 & 0x87878787) + tb) & m32
    hi = torch.stack([(h >> (8 * j)) & 255 for h in (h0, h1) for j in range(4)], -1).view(nr, kc, 32, 16)
    pat = ((hi << 8) | lo).view(nr, kc, 8, 4, 4, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape(n, k)
    del un, lo, cw, word, h0, h1, hi
    exp = w16.long() & 0xFFFF
    dpos = (pat != exp).flatten().nonzero().flatten()
    if not torch.equal(dpos, torch.sort(row * k + kk)[0]):
        return None
    pf = pat.flatten()[dpos]
    wf = exp.flatten()[dpos]
    decv = (pf.to(torch.int32) << 16).view(torch.float32).double()
    wv = (wf.to(torch.int32) << 16).view(torch.float32).double()
    srt = torch.argsort(row * k + kk)
    if not bool((decv + delta[srt].double() == wv).all()):
        return None
    return dict(stream=stream.reshape(-1), gm=gm, rows=rows, tb=tb, row=row, kk=kk, delta=delta)
def _ts2_lists(sd, n: int, k: int, nt: int, nwr: int, wsk: int, upw: int, nesc: int, off: int, perm: int):
    ups = wsk * upw
    rr = 8 * nwr * nt
    ncta = n // rr
    dev = sd["row"].device
    row, kk, delta = sd["row"], sd["kk"], sd["delta"]
    ce = row // rr
    rank = torch.arange(len(row), device=dev) - torch.searchsorted(ce, ce)
    ow = ((kk // (ups * 64)) % nesc) if not off else (rank % nesc)
    o = torch.argsort(ce.long() * nesc + ow, stable=True)
    ce, kk, row, delta, ow = ce[o], kk[o], row[o], delta[o], ow[o]
    grp = ce.long() * nesc + ow
    rank = torch.arange(len(o), device=dev) - torch.searchsorted(grp, grp)
    cnt = torch.bincount(grp, minlength=ncta * nesc)
    ecap = (int(cnt.max()) + 8 + 7) // 8 * 8
    lst = torch.zeros((ncta, nesc, ecap, 2), dtype=torch.int32, device=dev)
    lst[..., 0] = 0x7FFFFFFF
    lst[ce, ow, rank, 0] = ((kk << 8) | (row % rr)).to(torch.int32)
    lst[ce, ow, rank, 1] = delta.view(torch.int32)
    hb = 4 * ((rr // 4 + 3) // 4) if perm else 0
    blob = torch.zeros((ncta, hb + nesc * ecap * 2), dtype=torch.int32, device=dev)
    if perm:
        blob[:, : rr // 4] = sd["gm"].to(torch.int32)
    blob[:, hb:] = lst.reshape(ncta, -1)
    bl = blob.view(ncta, -1)
    if perm:
        gm = bl[:, : rr // 4].long()
        if not torch.equal(gm, sd["gm"]) or not torch.equal(torch.sort(gm.flatten())[0], torch.arange(n // 4, device=dev)):
            return None
    rd = bl[:, hb:].view(ncta, nesc, ecap, 2)
    valid = rd[..., 0] != 0x7FFFFFFF
    kcol = (rd[..., 0] >> 8).long()
    prow = (torch.arange(ncta, device=dev).view(ncta, 1, 1) * rr + (rd[..., 0] & 255)).long()
    got = torch.sort(prow[valid] * k + kcol[valid])[0]
    if not torch.equal(got, torch.sort(sd["row"] * k + sd["kk"])[0]):
        return None
    o1, o2 = torch.argsort(prow[valid] * k + kcol[valid]), torch.argsort(sd["row"] * k + sd["kk"])
    if not torch.equal(rd[..., 1][valid][o1], sd["delta"].view(torch.int32)[o2]):
        return None
    kz = torch.where(valid, kcol, 1 << 30)
    if not bool((kz[..., 1:] >= kz[..., :-1]).all()):
        return None
    if not off and not bool((((kcol // (ups * 64)) % nesc == torch.arange(nesc, device=dev).view(1, nesc, 1)) | ~valid).all()):
        return None
    return blob.reshape(-1), ecap
def _ts2_check():
    assert isinstance(TS2_QKV_T, tuple), "TS2_QKV_T: a tuple of (t_lo, t_hi, ts2 config id)"
    prev = 0
    for ent in TS2_QKV_T:
        assert isinstance(ent, tuple) and len(ent) == 3, f"TS2_QKV_T entry {ent}: (t_lo, t_hi, ts2 config id)"
        lo, hi, cid = ent
        assert cid in TS2_QKV_XM and prev < lo <= hi <= TS2_QKV_XM[cid] and lo >= 1, \
            f"TS2_QKV_T entry {ent}: config in {sorted(TS2_QKV_XM)}, sorted disjoint ranges, 1 <= lo <= hi <= {TS2_QKV_XM.get(cid)}"
        prev = hi
_TS2_KEEP = []
def _ts2_build(ext, w: torch.Tensor, hopper: bool, status: dict, keep: list | None = None):
    n, k = w.shape
    if (n, k) != (QKV_GATE_OUT, D_MODEL):
        status["ts2_qkv"] = "off: shape"
        return []
    if not (hasattr(torch.cuda, "MemPool") and hasattr(torch.cuda, "use_mem_pool")):
        status["ts2_qkv"] = "off: no private memory pool"
        return []
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        ent = _ts2_build_packs(ext, w, hopper, status)
    kept, home = {}, torch.cuda.MemPool()
    def out(x):
        if x.data_ptr() not in kept:
            kept[x.data_ptr()] = x.clone()
        return kept[x.data_ptr()]
    with torch.cuda.use_mem_pool(home):
        ent = [(lo, hi, cid, (out(pk[0]), out(pk[1]), pk[2], pk[3])) for lo, hi, cid, pk in ent]
    torch.cuda.synchronize()
    del kept, pool
    (keep if keep is not None else _TS2_KEEP).append(home)
    return ent
def _kept_build(fn, keep: list):
    pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        r = fn()
    if isinstance(r, tuple):
        home = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(home):
            r = tuple(x.clone() if torch.is_tensor(x) else x for x in r)
        keep.append(home)
    torch.cuda.synchronize()
    del pool
    return r
def _ts2_build_packs(ext, w: torch.Tensor, hopper: bool, status: dict):
    n, k = w.shape
    optin = torch.cuda.get_device_properties(w.device).shared_memory_per_block_optin
    streams, packs, ent = {}, {}, []
    for lo, hi, cid in TS2_QKV_T:
        ecid = cid if hopper else TS2_LOCAL[cid]
        geo = TS2_GEO[ecid]
        if geo not in packs:
            key = geo[:4] + geo[6:]
            if key not in streams:
                streams[key] = _ts2_stream(w, *geo[:4], geo[6])
            sd = streams[key]
            r = _ts2_lists(sd, n, k, *geo) if sd is not None else None
            fits = r is not None and ext.ts2_smem(ecid, r[1]) <= optin
            packs[geo] = (sd["stream"], r[0], r[1], sd["tb"]) if fits else None
        if packs[geo] is not None:
            ent.append((lo, hi, ecid, packs[geo]))
        status[f"ts2_qkv_{lo}_{hi}"] = f"id {ecid}" if packs[geo] is not None else "off: pack, proof or shared memory"
    return ent
def _ts2_pool_build(ext, w: torch.Tensor, status: dict, keep: list, cid: int = 167, key: str = "ts2_pool"):
    if w.shape not in ((D_POOL, D_MODEL), (D_MODEL, D_EXPERT)):
        return None
    geo, pool = TS2_GEO[cid], torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        sd = _ts2_stream(w, *geo[:4], geo[6])
        r = _ts2_lists(sd, *w.shape, *geo) if sd is not None else None
    if r is None or ext.ts2_smem(cid, r[1]) > torch.cuda.get_device_properties(w.device).shared_memory_per_block_optin:
        status[key] = "off: pack, proof or shared memory"
        return None
    home = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(home):
        pk = (sd["stream"].clone(), r[0].clone(), r[1], sd["tb"])
    torch.cuda.synchronize()
    keep.append(home)
    status[key] = f"id {cid}"
    return pk
def _ts2_pick(state, t: int):
    for lo, hi, cid, pk in state.get("ts2", ()):
        if lo <= t <= hi:
            return cid, pk
    return None
def _wga_pack(w: torch.Tensor, bn: int) -> torch.Tensor:
    n, k = w.shape
    t = w.view(n // bn, bn, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(bn, device=w.device).view(bn, 1)
    src_chunk = torch.arange(8, device=w.device).view(1, 8) ^ (r % 8)
    return torch.gather(t, 3, src_chunk.view(1, 1, bn, 8, 1).expand(t.shape)).contiguous()
def _bnd_stage(t):
    if BND_STAGE == 3 and BND_BLK_PDL and t <= BND_BLK_PDL_MAXT:
        return 6 if BND_BLK_FIT else 5
    return int(BND_STAGE)
def _check_o_attn_settings():
    assert isinstance(GW_O_WPRE_T, tuple) and len(GW_O_WPRE_T) == 2, "GW_O_WPRE_T: a (lo, hi) tuple"
    assert GW_O_WPRE_T == (0, 0) or 9 <= GW_O_WPRE_T[0] <= GW_O_WPRE_T[1] <= 32, "GW_O_WPRE_T: (0, 0) or a range inside T 9-32"
    assert GWR_RP_T == (0, 0) or 65 <= GWR_RP_T[0] <= GWR_RP_T[1] <= 128, "GWR_RP_T: (0, 0) or a range inside T 65-128"
    assert GWR_SW in (4, 5), "GWR_SW: 4 or 5"
    assert GWR3_RP_T == (0, 0) or 65 <= GWR3_RP_T[0] <= GWR3_RP_T[1] <= 128, "GWR3_RP_T: (0, 0) or a range inside T 65-128"
    assert GWR3_CFG in (0, 1), "GWR3_CFG: 0 or 1"
    assert BND_ATT_TRIG_T == (0, 0) or 33 <= BND_ATT_TRIG_T[0] <= BND_ATT_TRIG_T[1] <= BND_BLK_PDL_MAXT, "BND_ATT_TRIG_T: (0, 0) or a range inside T 33-128"
    assert ATT_BND_1_8 == "bc", f"ATT_BND_1_8: {ATT_BND_1_8!r}, only 'bc' remains (LOG 366)"
    for form in (ATT_BND_9_16, ATT_BND_17_32):
        assert form in ("blk", "blk1k"), f"ATT_BND_*: {form!r}, only 'blk' / 'blk1k' remain (LOG 366)"
    assert FFN_ROW_FORM in ("blk", "blk1k") and BND_STAGE == 3, "FFN_ROW_FORM / BND_STAGE: only the bnd_blk forms remain (LOG 366)"
def _check_moe_tier_settings():
    lo, hi = MOE_TIER_T["main"]
    assert (lo, hi) == (0, 0) or 17 <= lo <= hi <= min(MOE_MAIN_MAX_T, MAX_STATIC_T), "MOE_TIER_T['main']: (0, 0) or inside T 17-384"
    assert all(isinstance(r, tuple) and len(r) == 2 and r[0] <= r[1] for r in MOE_MAIN_PDL_T), "MOE_MAIN_PDL_T: (lo, hi) ranges"
    for r in (MOE_MAIN_SLIDING_T, MOE_MAIN_FULL_T):
        assert r == (0, 0) or 17 <= r[0] <= r[1] <= min(MOE_MAIN_MAX_T, MAX_STATIC_T), "MOE_MAIN_SLIDING_T / FULL_T: inside T 17-384"
        assert r == (0, 0) or MOE_TIER_T["main"] != (0, 0), "MOE_MAIN_SLIDING_T / FULL_T need MAIN prepared (MOE_TIER_T['main'])"
    small = [r for r in (MOE_TINY_T, MOE_TINY2_T) if r != (0, 0)]
    assert all(1 <= lo <= hi <= 8 for lo, hi in small), "MOE_TINY_T / MOE_TINY2_T: (0, 0) or inside T 1-8"
    assert len(small) < 2 or MOE_TINY_T[1] < MOE_TINY2_T[0] or MOE_TINY2_T[1] < MOE_TINY_T[0], "MOE_TINY_T, MOE_TINY2_T overlap"
    assert MOE_MID_T == (0, 0) or 5 <= MOE_MID_T[0] <= MOE_MID_T[1] <= 31, "MOE_MID_T: (0, 0) or inside T 5-31 (moe's MID_MAX_M; T 5-8 early only, moe LOG 443)"
def _moe_tier(state, t: int, sliding: bool):
    mm = state.get("moe_main")
    if mm is None or not mm["launch"]:
        return None
    lt = MOE_MAIN_SLIDING_T if sliding else MOE_MAIN_FULL_T
    if lt[0] <= t <= lt[1]:
        return "main"
    for tier, (lo, hi) in (("main", MOE_TIER_T["main"]), ("tiny", MOE_TINY_T), ("tiny2", MOE_TINY2_T), ("mid", MOE_MID_T)):
        if lo <= t <= hi and (tier == "main" or tier in mm["small"]):
            return tier
    return None
def _moe_small_tiers():
    return [k for k, r in (("tiny", MOE_TINY_T), ("tiny2", MOE_TINY2_T), ("mid", MOE_MID_T)) if r != (0, 0)]
def _moe_small_build(tier, flags):
    from torch.utils.cpp_extension import load_inline
    tag = COMPOSED_VERSION + "_" + tier
    if tier == "mid":
        assert "// ==== MOE MID ====" in CUDA_SRC, "MOE_MID_T needs src/moe_mid.cu (tools/moe_main_port.py --mid)"
        src = "#define MOE_MID_BUILD 1\n" + CUDA_SRC[CUDA_SRC.index("// ==== MOE MID ===="):]
        if MID_DEV_DEFS:
            import re
            for d in MID_DEV_DEFS.split(","):
                k, v = d.split("=", 1)
                src, n = re.subn(r"^#define %s [^ \n]+" % k, "#define %s %s" % (k, v), src, count=1, flags=re.M)
                if not n:
                    flags = flags + ["-D" + d]
            tag += "_d" + "".join(c if c.isalnum() else "_" for c in MID_DEV_DEFS)
        flags = flags + (["-DOKC_PNORM=2"] if MOE54_MID2 else ["-DOKC_PNORM=1"] if MOE54_MID else []) + ([f"-DOKC_XSMEM={MOE54_XSMEM}"] if MOE54_XSMEM else []) + ([f"-DOKC_MEM12={MOE_MEM12}"] if MOE_MEM12 else [])
    else:
        src = "#define MOE_FAMILY_BUILD %d\n" % {"tiny": 1, "tiny2": 2}[tier] + CUDA_SRC[CUDA_SRC.index("// ==== MOE MAIN ===="):]
    i = CPP_DECL.index("void moe_main_fwd(")
    return load_inline("okc_decode_layer_moe_" + tag, cpp_sources=CPP_DECL[i:CPP_DECL.index(");", i) + 2],
                       cuda_sources=src.replace("moe_main_ns", "moe_main_ns_" + tag), functions=["moe_main_fwd"],
                       extra_cuda_cflags=flags, verbose=False)
FAST_MATH_LIB = True
def _moe_small_flags(cc):
    return (["-O3", "-lineinfo", "--ftz=true", "--prec-div=false", "--prec-sqrt=false"] + (["--use_fast_math"] if FAST_MATH_LIB else [])
            + (["-gencode=arch=compute_90a,code=sm_90a"] if cc == (9, 0) else []))
def _moe_small_start():
    tiers, cc = _moe_small_tiers(), torch.cuda.get_device_capability()
    if not tiers or (_MOE_MAIN_ARCH is not None and cc != _MOE_MAIN_ARCH):
        return {}
    import concurrent.futures
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=len(tiers))
    fs = {k: ex.submit(_moe_small_build, k, _moe_small_flags(cc)) for k in tiers}
    ex.shutdown(wait=False)
    return fs
_MM_EMAX = MOE_MAIN_MAX_T * TOP_K
_MM_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_MM_XROWS = _MM_EMAX + 8 * (32 + _MM_EMAX // 32 + 8)
_MM_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]
_MOE_MAIN_ARCH = (9, 0)
def _mm_stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                pos[(R, up, b)] = (o + (0, 28, 22, 18 if b == 2 else 26)[R]) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos
_MM_POS = _mm_stored_pos()
def _mm_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    return torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1), c.shape[0]
def _mm_scatter(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << _MM_POS[(reg, up, b)]
    return word
def _mm_pack_codes(codes, rows):
    nib, R = _mm_nibbles(codes, rows)
    n = nib.view(R // 16, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_MM_REG_HJ):
        for up in range(2):
            word = _mm_scatter(word, n[..., h, j0 + up], Rg, up)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)
def _mm_pack_scales(sf, rows):
    s = sf.view(torch.uint8).index_select(0, rows)
    return s.view(s.shape[0] // 16, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).contiguous().view(-1)
def _mm_fat_order(codes, scales):
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous().view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)
def _mm_unit_order(codes, scales):
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    return torch.cat([codes.contiguous().view(torch.uint8).view(nblk, 32768), scales.contiguous().view(nblk, 4096)],
                     dim=1).contiguous().view(-1)
def _mm_pack_codes_nat(codes, rows):
    nib, R = _mm_nibbles(codes, rows)
    n = nib.view(R // 16, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = _mm_scatter(word, n[..., h, q, up], Rg, up)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)
def _mm_kperm_src():
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k
def _mm_kperm_codes(codes):
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _mm_kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
def _mm_kperm_rows(rowsA):
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _mm_kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)
def _mm_wgs_copy(codes, sf, rows):
    wn = _mm_pack_codes_nat(_mm_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows).view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)
def _mm_expert(weights, e, rowsA, rowsAk, rowsB):
    cA, sA = _mm_pack_codes(weights["w13"][e], rowsA), _mm_pack_scales(weights["w13_sf"][e], rowsA)
    cB, sB = _mm_pack_codes(weights["w2"][e], rowsB), _mm_pack_scales(weights["w2_sf"][e], rowsB)
    return (cA, sA, cB, sB, _mm_fat_order(cA, sA), _mm_fat_order(cB, sB), _mm_unit_order(cA, sA), _mm_unit_order(cB, sB),
            _mm_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsAk), _mm_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB))
def _moe_main_prepare(state, weights, status):
    if MOE_TIER_T["main"] == (0, 0) and not _moe_small_tiers():
        return None
    if _MOE_MAIN_ARCH is not None and state["cc"] != _MOE_MAIN_ARCH:
        status["moe_main"] = "off: arch"
        return None
    if not state["moe_fast"]:
        status["moe_main"] = "off: scale bytes"
        return None
    if not (hasattr(torch.cuda, "MemPool") and hasattr(torch.cuda, "use_mem_pool")):
        status["moe_main"] = "off: no private memory pool"
        return None
    assert weights["post_expert_norm"].dtype == torch.bfloat16 and weights["w13"].shape[0] == LOCAL_EXPERTS
    dev = weights["w13"].device
    I, H = weights["w13"].shape[1] // 2, weights["w2"].shape[1]
    assert I == D_POOL and H == D_POOL
    pool, home = torch.cuda.MemPool(), torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(pool):
        rb, g = torch.arange(I // 8, device=dev), torch.arange(8, device=dev)
        rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
        rowsB = torch.arange(H, device=dev)
        rowsAk = _mm_kperm_rows(rowsA)
        first = _mm_expert(weights, 0, rowsA, rowsAk, rowsB)
        lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
               * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        lut = (lut | (lut << 16)).to(torch.int32)
    with torch.cuda.use_mem_pool(home):
        recs = [torch.empty(LOCAL_EXPERTS * r.numel(), dtype=r.dtype, device=dev) for r in first]
        small = (weights["w13_gs"][:LOCAL_EXPERTS].contiguous().clone(), weights["w2_gs"][:LOCAL_EXPERTS].contiguous().clone(),
                 lut.clone(), weights["post_expert_norm"].contiguous().clone())
        scratch = [torch.zeros(8 + 1024 + _MM_EMAX + 4096, dtype=torch.int32, device=dev),
                   torch.zeros(_MM_EMAX + _MM_EMAX * D_POOL + _MM_FIXF, dtype=torch.float32, device=dev),
                   torch.zeros((_MM_EMAX + 2 * _MM_XROWS + 256) * D_POOL, dtype=torch.bfloat16, device=dev),
                   torch.empty(0, dtype=torch.int32, device=dev),
                   torch.full((64,), -1, dtype=torch.int64, device=dev)]
        rcnt = torch.zeros(16 * 32, dtype=torch.int32, device=dev)
        scratch[2][(_MM_EMAX + 2 * _MM_XROWS) * D_POOL:].view(torch.int16).fill_(-1)
    for e in range(LOCAL_EXPERTS):
        with torch.cuda.use_mem_pool(pool):
            part = first if e == 0 else _mm_expert(weights, e, rowsA, rowsAk, rowsB)
            for out, r in zip(recs, part):
                out[e * r.numel():(e + 1) * r.numel()].copy_(r)
        del part
    torch.cuda.synchronize()
    del first, lut, rowsA, rowsAk, rowsB, rb, g, pool
    cA, sA, cB, sB, fA, fB, uA, uB, wA, wB = recs
    gsA, gsB, lut, normw = small
    status["moe_main"] = "prepared"
    return {"w": [cA, sA, gsA, cB, sB, gsB, lut, normw, fA, fB, uA, uB, wA, wB], "scratch": scratch, "grid": state["sms"],
            "launch": state["cc"] == (9, 0), "pool": home, "small": {}, "rcnt": rcnt}
def _moe_main_run(ext, state, t, x, ids, w, y, tier="main", pn=False, rcnt=False):
    mm = state["moe_main"]
    sc = mm["scratch"] + [mm["rcnt"]] if rcnt else mm["scratch"]
    (ext if tier == "main" else mm["small"][tier]).moe_main_fwd(mm["w_pn"] if pn else mm["w"], sc, x, ids, w, y, 0, LOCAL_EXPERTS, mm["grid"],
                     MOE_MID_EARLY if tier == "mid" else any(lo <= t <= hi for lo, hi in MOE_MAIN_PDL_T))
def _gw_pdl(layer):
    return GW_VERIFY_PDL is True or (isinstance(GW_VERIFY_PDL, tuple) and layer in GW_VERIFY_PDL)
def _w12rs_pick(state, t: int):
    lo, hi = W12RS_UNPOOL_T
    return state.get("w12rs") if lo <= t <= hi else None
def _gw_pick(state, layer: str, t: int):
    g = state.get("gw", {}).get(layer)
    if g is None:
        return None
    for lo, hi, c in GW_CFG[layer]:
        if lo <= t <= hi:
            if layer == "qkv_gate" and PRJ34_QKV_CL_T[0] <= t <= PRJ34_QKV_CL_T[1]:
                c = (2, 4, 3, PRJ34_QKV_CL_SKEW, 203)
            elif layer == "o" and PRJ34_O_EP_T[0] <= t <= PRJ34_O_EP_T[1]:
                c = (2, 4, 1, 0, 303)
            return g[0], g[1], g[2], c
    return None
def _decode_w12_ref(rec: torch.Tensor, ktab: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
    nt, kc = rec.shape[:2]
    r = rec.to(torch.int32)
    low = r[:, :, :1024].view(nt, kc, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(nt, kc, 4, 32, 8)
    cb = r[:, :, 1024:].view(nt, kc, 32, 4, 4).permute(0, 1, 3, 2, 4)
    code = torch.cat([cb & 15, cb >> 4], dim=-1)
    e0 = (ktab & 0xFF).view(nt, 1, 1, 1, 1)
    u = ((code >> 3) << 15) | (((code & 7) + e0) << 8) | low
    w = (u.view(nt, kc, 4, 8, 4, 2, 2, 2).permute(0, 6, 3, 1, 4, 2, 5, 7).reshape(nt * 16, kc * 64))
    n_esc = tab[:, 0, 0]
    tt = torch.arange(nt, device=rec.device).repeat_interleave(n_esc.long())
    jj = torch.cat([torch.arange(int(n), device=rec.device) for n in n_esc.tolist()]) + 1 if len(tt) else tt
    if len(tt):
        ent = tab[tt, jj]
        w[tt * 16 + (ent[:, 0] >> 16), ent[:, 0] & 0xFFFF] = ent[:, 1]
    return w.to(torch.int16).view(torch.bfloat16)
W12_GV_CONFIG = {('pooler', 1): (1, 6, 1), ('pooler', 8): (1, 4, 1), ('pooler', 16): (2, 6, 1), ('pooler', 32): (2, 6, 1), ('unpooler', 16): (2, 3, 1), ('unpooler', 32): (4, 6, 1)}
def _prepare_composed_base(weights: Weights):
    ext = _build()
    dev = weights["qkv_gate"].device
    props = torch.cuda.get_device_properties(dev)
    sms = props.multi_processor_count
    small_smem = props.shared_memory_per_block_optin < 110 * 1024
    moe_w = {}
    g1_lay = {(bool(c[5] & 16384), bool(c[5] & 65536)) for c in G1_CONFIGS if not _bd(c)}
    g2_lay = {(bool(c[5] & 2048), bool(c[5] & 16384), bool(c[5] & 65536)) for c in G2_CONFIGS if not _bd(c)}
    g1_lay.add((False,False))
    g2_lay.add((True,False,False))
    for r, k in sorted(g1_lay):
        moe_w[_wkey(True, False, r, k)] = _repack_moe(weights["w13"], weights["w13_sf"], True, r9=r, kp=k)
    for p, r, k in sorted(g2_lay):
        moe_w[_wkey(False, p, r, k)] = _repack_moe(weights["w2"], weights["w2_sf"], False, paired=p, r9=r, kp=k)
    moe_fast = _fast_scales(weights["w13_sf"]) and _fast_scales(weights["w2_sf"])
    if moe_fast:
        if any(_bd(c) and not c[5] & 2048 for c in G1_CONFIGS + G2_CONFIGS) or (BD_MT & 1) or (BD_M1 & 1):
            moe_w[_wkey(True, False, False, False, True)] = _repack_bd(weights["w13"], weights["w13_sf"], True)
        if any(_bd(c) and c[5] & 2048 for c in G1_CONFIGS + G2_CONFIGS) or (BD_MT & 2) or (BD_M1 & 2):
            moe_w[_wkey(False, True, False, False, True)] = _repack_bd(weights["w2"], weights["w2_sf"], False, paired=True)
    for g, c in sorted(_WS_CFGS):
        key = _wkey(g == 0, g == 1 and bool(c[5] & 2048), bool(c[5] & 16384), bool(c[5] & 65536), _bd(c))
        src = weights["w13" if g == 0 else "w2"]
        if key in moe_w and _wskey(key, c) not in moe_w:
            moe_w[_wskey(key, c)] = _repack_ws(moe_w[key], c, src.shape[1] // 32, src.shape[2] * 2 // 64)
    moe_w["moe_fast"] = moe_fast
    moe_w["k2part"] = torch.empty(K2_PART, dtype=torch.float32, device=dev)
    per_sm_cache = {}
    for l in (1, 8):
        for ps in (1, 16, 64):
            for v64 in (0, 64):
                per_sm_cache[(l, ps, v64)] = ext.attn_per_sm(l, ps, v64)
    per_sm_v10 = {}
    for l in (1, 8):
        for ps in (1, 16, 64):
            for v in (0, 64, 64 | 65536, 262144):
                per_sm_v10[(l, ps, v)] = ext.attn_per_sm(l, ps, v | 2)
    inv_freq = (1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=dev) / HEAD_DIM))).contiguous()
    alpha1, beta1 = _residual_coeffs(weights["attn_residual_gate"])
    alpha2, beta2 = _residual_coeffs(weights["ffn_residual_gate"])
    max_moe_blocks = MAX_STATIC_T * TOP_K + LOCAL_EXPERTS
    return {
        **moe_w,
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "post_expert_w": weights["post_expert_norm"].clone().contiguous(),
        "qkv_w": _repack_bf16_kperm(weights["qkv_gate"][:1280].contiguous()),
        "gate_w": _repack_bf16_kperm(weights["qkv_gate"][1280:].contiguous()),
        "qkv_gate_w": _repack_bf16_kperm(weights["qkv_gate"]),
        "o_w": _repack_bf16_kperm(weights["o"]),
        "pooler_w": _repack_bf16_kperm(weights["pooler"]),
        "unpooler_w": _repack_bf16_kperm(weights["unpooler"]),
        "router_w": _repack_fp32_pair_kperm(weights["router"]),
        "qkv_orig": weights["qkv_gate"][:1280].contiguous(),
        "gate_orig": weights["qkv_gate"][1280:].contiguous(),
        "qkv_gate_orig": weights["qkv_gate"],
        "o_orig": weights["o"],
        "pooler_orig": weights["pooler"],
        "unpooler_orig": weights["unpooler"],
        "unpooler_slice_orig": weights["unpooler"][:UNPOOL_SLICE].contiguous(),
        "alpha1": alpha1,
        "beta1": beta1,
        "pre_ffn_w": weights["pre_ffn_norm"].clone().contiguous(),
        "pre_expert_w": weights["pre_expert_norm"].clone().contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "post_ffn_w": weights["post_ffn_norm"].clone().contiguous(),
        "alpha2": alpha2,
        "beta2": beta2,
        "next_pre_attn_w": weights["next_pre_attn_norm"].clone().contiguous(),
        "sms": sms,
        "composed_ext": ext,
        "composed_attention": bool(USE_ATTN_V8O),
        "composed_features": {"attention_v8o": bool(USE_ATTN_V8O), "moe_hot": bool(USE_MOE_HOT), "w12_gv": bool(USE_W12_GV)},
        "moe_hot_enabled": USE_MOE_HOT and props.major == 9 and props.minor == 0,
        "small_smem": small_smem,
        "per_sm_cache": per_sm_cache,
        "per_sm_v10": per_sm_v10,
        "sm90": torch.cuda.get_device_capability(dev) == (9, 0),
        "inv_freq": inv_freq,
        "part_o": torch.empty(MAX_PART_ELEMS * HEAD_DIM, dtype=torch.float32, device=dev),
        "part_half": {},
        "part_ml": torch.empty(MAX_PART_ELEMS * 2, dtype=torch.float32, device=dev),
        "proj_part": torch.empty(8 * MAX_STATIC_T * D_MODEL, dtype=torch.float32, device=dev),
        "gate_part": torch.empty(8 * MAX_STATIC_T * 1024, dtype=torch.float32, device=dev),
        "router_part": torch.empty(16 * MAX_STATIC_T * N_EXPERTS, dtype=torch.float32, device=dev),
        "qkv_buf": torch.empty((MAX_STATIC_T, QKV_GATE_OUT), dtype=torch.bfloat16, device=dev),
        "attn_out_buf": torch.empty((MAX_STATIC_T, NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=dev),
        "a_buf": torch.empty((MAX_STATIC_T, D_MODEL), dtype=torch.bfloat16, device=dev),
        "s1_buf": torch.empty((MAX_STATIC_T, D_MODEL), dtype=torch.float32, device=dev),
        "bnd_tail_buf": torch.zeros((UNPOOL_SLICE_MAX_TOKENS, 16), dtype=torch.float32, device=dev),
        "h_buf": torch.empty((MAX_STATIC_T, D_MODEL), dtype=torch.bfloat16, device=dev),
        "p_raw_buf": torch.empty((MAX_STATIC_T, D_POOL), dtype=torch.bfloat16, device=dev),
        "p_out_buf": torch.empty((MAX_STATIC_T, D_POOL), dtype=torch.bfloat16, device=dev),
        "local_ids_buf": torch.empty((MAX_STATIC_T, TOP_K), dtype=torch.int32, device=dev),
        "topk_weights_buf": torch.empty((MAX_STATIC_T, TOP_K), dtype=torch.float32, device=dev),
        "sorted_ids_buf": torch.empty(max_moe_blocks * 32, dtype=torch.int32, device=dev),
        "bexp_buf": torch.empty(max_moe_blocks + 1, dtype=torch.int32, device=dev),
        "inter_buf": torch.empty((max_moe_blocks * 32, D_EXPERT), dtype=torch.bfloat16, device=dev),
        "y_moe_buf": torch.empty((MAX_STATIC_T * TOP_K, D_POOL), dtype=torch.bfloat16, device=dev),
        "y_buf": torch.empty((MAX_STATIC_T, D_POOL), dtype=torch.bfloat16, device=dev),
        "f_slice_buf": torch.empty((UNPOOL_SLICE_MAX_TOKENS, UNPOOL_SLICE), dtype=torch.bfloat16, device=dev),
        "f_full_buf": torch.empty((MAX_STATIC_T, D_MODEL), dtype=torch.bfloat16, device=dev),
        "topk_ids_buf": torch.empty((MAX_STATIC_T, TOP_K), dtype=torch.int32, device=dev),
        "top8_biased_buf": torch.empty((MAX_STATIC_T, TOP_K), dtype=torch.float32, device=dev),
        "top8_scores_buf": torch.empty((MAX_STATIC_T, TOP_K), dtype=torch.float32, device=dev),
        "ninth_ids_buf": torch.empty(MAX_STATIC_T, dtype=torch.int32, device=dev),
        "ninth_biased_buf": torch.empty(MAX_STATIC_T, dtype=torch.float32, device=dev),
        "ninth_scores_buf": torch.empty(MAX_STATIC_T, dtype=torch.float32, device=dev),
        "s2_buf": torch.empty((MAX_STATIC_T, D_MODEL), dtype=torch.float32, device=dev),
        "out_buf": torch.empty((MAX_STATIC_T, D_MODEL), dtype=torch.bfloat16, device=dev),
        "ncnt": torch.zeros(32768 * G2F_STRIDE, dtype=torch.int32, device=dev),
        "rp_arrive": torch.zeros(1, dtype=torch.int32, device=dev),
        "ssp_buf": torch.zeros((MAX_STATIC_T * TOP_K, 128), dtype=torch.float32, device=dev),
        "norm_cnt": torch.zeros(MAX_STATIC_T, dtype=torch.int32, device=dev),
        "attn_cnt": torch.zeros(16384, dtype=torch.int32, device=dev),
        "empty_f": torch.empty(0, dtype=torch.float32, device=dev),
        "empty_u64": torch.empty(0, dtype=torch.uint64, device=dev),
        "empty_i": torch.empty(0, dtype=torch.int32, device=dev),
        "empty_b": torch.empty(0, dtype=torch.bfloat16, device=dev),
        "route_stream": torch.cuda.Stream(device=dev),
    }
def _rflags(r_in, h):
    if r_in is not h:
        return 4096 if RUL14_PLANES == 2 else 0
    return 2048 if ROUTER_SPLIT_ACC else 0
def kernel_fn(data: Inputs, state):
    ext = state["composed_ext"]
    cfg = data["config"]
    b = cfg["batch"]
    l = cfg["q_len"]
    window = cfg["window"]
    sliding = window > 0
    page_size = cfg["page_size"]
    t = b * l
    x = data["attn_input"].view(t, D_MODEL)
    dev = x.device
    use_custom_proj = t <= PROJ_MAX_T
    if t <= MAX_STATIC_T:
        qkv = state["qkv_buf"][:t]
        attn_out = state["attn_out_buf"][:t]
        a = state["a_buf"][:t]
        s1 = state["s1_buf"][:t]
        h = state["h_buf"][:t]
        p_raw = state["p_raw_buf"][:t]
        p_out = state["p_out_buf"][:t]
        local_ids = state["local_ids_buf"][:t]
        topk_weights = state["topk_weights_buf"][:t]
        y_moe = state["y_moe_buf"][:t * TOP_K]
        y = state["y_buf"][:t]
        proj_part = state["proj_part"]
        router_part = state["router_part"]
    else:
        qkv = torch.empty((t, QKV_GATE_OUT), dtype=torch.bfloat16, device=dev)
        attn_out = torch.empty((t, NUM_Q_HEADS * HEAD_DIM), dtype=torch.bfloat16, device=dev)
        a = torch.empty((t, D_MODEL), dtype=torch.bfloat16, device=dev)
        s1 = torch.empty((t, D_MODEL), dtype=torch.float32, device=dev)
        h = torch.empty((t, D_MODEL), dtype=torch.bfloat16, device=dev)
        p_raw = torch.empty((t, D_POOL), dtype=torch.bfloat16, device=dev)
        p_out = torch.empty((t, D_POOL), dtype=torch.bfloat16, device=dev)
        local_ids = torch.empty((t, TOP_K), dtype=torch.int32, device=dev)
        topk_weights = torch.empty((t, TOP_K), dtype=torch.float32, device=dev)
        y_moe = torch.empty((t * TOP_K, D_POOL), dtype=torch.bfloat16, device=dev)
        y = torch.empty((t, D_POOL), dtype=torch.bfloat16, device=dev)
        proj_part = torch.empty(8 * t * D_MODEL, dtype=torch.float32, device=dev)
        router_part = torch.empty(16 * t * N_EXPERTS, dtype=torch.float32, device=dev)
    qg = state.get("w12_qkv") if (QKV_GV and use_custom_proj and t <= QKV_GV_MAX_T) else None
    gvx_ok = QKV_GVX and use_custom_proj and t <= 16 and (sliding or l > 1 or b not in QKV_GVX_SKIP_FULL_B)
    qx = state.get("w12_qkvx") if gvx_ok else None
    gq = _gw_pick(state, "qkv_gate", t) if use_custom_proj or "qkv_gate" in GW_VERIFY else None
    pdl_qkv = use_custom_proj or (gq is not None and _gw_pdl("qkv_gate"))
    tq = _ts_pick(state, "qkv_gate", t)
    pdl_qkv = pdl_qkv or tq is not None
    sd_off = sliding and l == 1 and TS2_QKV_SD_OFF[0] <= t <= TS2_QKV_SD_OFF[1]
    t2 = (_ts2_pick(state, t) if state.get("ts2") and use_custom_proj and not sd_off and x.is_contiguous() and x.data_ptr() % 16 == 0
          else None)
    pdl_qkv = pdl_qkv or t2 is not None
    wq = (_w12q_pick(state, t) if state.get("w12q") and x.is_contiguous() and x.data_ptr() % 16 == 0 and qkv.data_ptr() % 16 == 0
          else None)
    pdl_qkv = pdl_qkv or wq is not None
    qc = state.get("qc_qkv")
    qc_on = (qc is not None and QC_QKV[0] <= t <= QC_QKV[1] and x.is_contiguous()
             and x.data_ptr() % 16 == 0 and qkv.is_contiguous() and qkv.data_ptr() % 16 == 0)
    if qc_on:
        pdl_qkv = False
    if _dsk("qkv"):
        pass
    elif qc_on:
        ext.qc_fwd(x, qc[0], qkv, qc[1], QC_QKV[2])
    elif wq is not None:
        ext.w12q_fwd(x, wq[5], wq[6], qkv, wq[8], wq[7], wq[2], wq[3], wq[4])
    elif t2 is not None:
        ext.ts2_fwd(x, t2[1][0], qkv, t2[1][1], t2[0], t2[1][2], t2[1][3])
    elif tq is not None:
        ext.ts_fwd(x, tq[0], qkv, tq[1], tq[4], tq[2], tq[3], _ts_wpre(t))
    elif qx is not None:
        bm_g = 1 if t == 1 else 8 if t <= 8 else 16
        ext.w12_gvx_run_x(x, qx[0], qkv, qx[1], qx[2], bm_g, QKV_GVX_CFG[bm_g], GV_WPRE)
    elif qg is not None:
        bm_g = 1 if t == 1 else 8 if t <= 8 else 16 if t <= 16 else 32
        tgt_g, st_g = QKV_GV_CFG[bm_g]
        ext.w12_gv_run_x(x, qg["packs"][tgt_g], qkv, qg["kt"], qg["esc"], bm_g, tgt_g, st_g, GV_WPRE)
    elif gq is not None:
        ext.gw_run(x, gq[0], qkv, gq[1], gq[2], *gq[3], int(GW_WPRE))
    elif use_custom_proj:
        bm_q, nt_q, nr_q, ks_q, gks_q, st_q = _proj_cfg("qkv_gate", t, QKV_GATE_OUT)
        ext.proj_fwd(
            x, state["qkv_gate_w"], proj_part, qkv, QKV_GATE_OUT, D_MODEL, False, False,
            bm_q, nt_q, nr_q, ks_q, gks_q, st_q, (16 if X8_QKV_COMBINE else 0) | (64 if GLUE_DIAG else 0),
            state["empty_b"],
        )
    elif (lt := state.get("lt", {}).get(("qkv_gate", t))) is not None:
        ext.rp_lt_fwd(lt[0], x, lt[1], qkv, state["rp_lt_wsbuf"])
    else:
        F.linear(x, state["qkv_gate_orig"], out=qkv)
    max_seq = data["page_table"].shape[1] * page_size
    np_attn = None
    o_behind_merge = False
    fr_nc, fr_ws = 0, (state["empty_f"],) * 4
    fr_route = (_fr_route(b, l, page_size, window, 1 if sliding else 0, max_seq, state["sms"], state["cc"])
                if state["composed_attention"] and ATT_PLAN_V10 and (_O75_TILES or _O76_TILES) else None)
    if fr_route is not None:
        attn_var, nsplit, fr_nc = fr_route
        np_attn = nsplit
        if fr_nc:
            w_o, w_l, w_cnt, w_mask = state["fr_ws"][l]
            fr_ws = (w_o, w_l, w_cnt[nsplit], w_mask)
        else:
            o_behind_merge = bool(ATT_COMBINE3_TRIG) and bool(attn_var & 32768)
        attn_var |= 2 | (1024 if pdl_qkv else 0)
    elif state["composed_attention"] and ATT_PLAN_V10:
        pv = state["per_sm_v10"]
        attn_var, nsplit, _, np_attn = _attn_plan_v10(
            b, l, NUM_KV_HEADS, page_size, window, max_seq, state["sms"], 1 if sliding else 0, state["sm90"],
            lambda ql, ps, v: pv[(ql, ps, v & (64 | 65536 | 262144))])
        o_behind_merge = bool(ATT_COMBINE3_TRIG) and bool(attn_var & 32768) and not attn_var & 16384
        if (ATT_FR_B[0] <= b <= ATT_FR_B[1] and "fr_b" in state and page_size == 1 and l == 1 and not window and attn_var & 262144
                and not attn_var & (16 | 16384) and nsplit <= FR_MAXSPLIT):
            w_o, w_l, w_cnt, w_mask = state["fr_b"]
            fr_nc, fr_ws, o_behind_merge = ATT_FR_COPIES, (w_o, w_l, w_cnt[nsplit], w_mask), False
            attn_var |= 512 if ATT_FR_CY else 0
        st2 = l == 1 and window and page_size == 1 and _V10_ST_DEC2[0] <= b <= _V10_ST_DEC2[1]
        attn_var |= (4 if st2 else 2) | (1024 if pdl_qkv else 0)
    elif state["composed_attention"]:
        attn_var = (64 if not sliding and b >= 4 else 0) | (1024 if pdl_qkv else 0) | (2 if b == 1 or STAGE3_ALL else 0) | (32768 if LEAN_COMBINE else 0)
        if attn_var & 64:
            span = min(window - 1 + l, max_seq) if window else max_seq
            attention_tiles = (span + 63) // 64
            if l != 8 or page_size != 1 or b * (NUM_KV_HEADS // 2) * attention_tiles < 32 * state["sms"]:
                attn_var &= ~64
        nsplit = _nsplit(b, l, NUM_KV_HEADS, page_size, window, max_seq, state["sms"], attn_var, state["per_sm_cache"])
        if l == 1 and b == 1 and window == 0 and page_size == 1 and nsplit <= state["sms"]:
            attn_var |= 16
    else:
        attn_var = (64 if not sliding and b >= 4 else 0) | (1024 if pdl_qkv else 0) | (2 if b == 1 or STAGE3_ALL else 0) | (32768 if LEAN_COMBINE else 0)
        nsplit = _legacy_nsplit(b, l, NUM_KV_HEADS, page_size, window, max_seq, state["sms"], attn_var, state["per_sm_cache"])
    if GW_VERIFY_SPREAD and pdl_qkv and not use_custom_proj:
        attn_var |= 1073741824
    if ATT_SPREAD and pdl_qkv and use_custom_proj and state["sm90"]:
        attn_var |= 1073741824
    if ATT_SPEC and b == 1 and l == 1 and page_size == 1 and attn_var & 524288 and window and max_seq >= window:
        sp_ = ((max_seq - max(0, max_seq - l + 1 - window) + nsplit - 1) // nsplit + 63) // 64
        if sp_ <= 255 and window % (nsplit * 64 * 2) == 0:
            attn_var |= (1 << 31) | (sp_ << 20)
    if ATT_PRE_WAIT and (use_custom_proj or (GW_VERIFY_PREWAIT and pdl_qkv)) and state["composed_attention"]:
        attn_var |= 536870912
    need = b * (np_attn or nsplit) * l * NUM_Q_HEADS
    hk = (l, page_size, attn_var, fr_nc, nsplit)
    ph = state["part_half"].get(hk)
    if ph is None:
        ph = state["part_half"][hk] = bool(ext.attn_part_half(*hk))
    if need <= MAX_PART_ELEMS:
        part_o = (state["part_o"].view(torch.float16) if ph else state["part_o"])[:need * HEAD_DIM]
        part_ml = state["part_ml"][:need * 2]
    else:
        part_o = torch.empty(need * HEAD_DIM, dtype=torch.float16 if ph else torch.float32, device=dev)
        part_ml = torch.empty(need * 2, dtype=torch.float32, device=dev)
    kc = data["k_cache"]
    vc = data["v_cache"]
    if (ATT_VT and b == 1 and l == 8 and page_size == 1 and window == 2048 and sliding and state["cc"] == (9, 0) and state["sm90"]
            and NUM_Q_HEADS == 16 and NUM_KV_HEADS == 2 and cfg["kv_scale"] == 1.0):
        ext.attn_vt(qkv, data["cache_loc"], data["seq_lens"], data["page_table"], kc, vc, state["inv_freq"], attn_out,
                    cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, ATT_VT_TRIG, bool(pdl_qkv))
    else:
        ext.attn_fwd(
            qkv,
            data["positions"],
            data["cache_loc"],
            data["seq_lens"],
            data["page_table"],
            kc.view(-1, NUM_KV_HEADS, HEAD_DIM),
            vc.view(-1, NUM_KV_HEADS, HEAD_DIM),
            data["k_scale"],
            data["v_scale"],
            state["inv_freq"] if sliding else state["empty_f"],
            part_o,
            part_ml,
            attn_out,
            b,
            l,
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            page_size,
            window,
            nsplit,
            1 if sliding else 0,
            cfg["sm_scale"] * cfg["qk_scale_factor"],
            1,
            attn_var | ((SCH21_TRIG | ((SCH21_LEAD if sliding else SCH21_LEAD_F) << 8)) << 32 if o_behind_merge and (l == 1 or not SCH21_L1) and (SCH21_T if sliding else SCH21_T_F)[0] <= t <= (SCH21_T if sliding else SCH21_T_F)[1] else (ATT_COMBINE3_TRIG << 32) | (ATT_FR_LEAD << 40 if fr_nc and b > 1 else 0)),
            state["empty_u64"],
            state["attn_cnt"] if FUSED_B1 and sliding and (ATT_V10_FUSED_B1 or not ATT_PLAN_V10) else state["empty_i"],
            state["empty_b"],
            0,
            ATT36_BOUND and b > 1,
            *fr_ws,
            fr_nc,
            0,
        )
    bm_r, nt_r, nr_r, ks_r, gks_r, st_r = _proj_cfg("router", t, N_EXPERTS)
    topk_ids = state["topk_ids_buf"][:t] if t <= MAX_STATIC_T else torch.empty((t, TOP_K), dtype=torch.int32, device=dev)
    cfg1, cfg2 = _moe_tiles(t, state["small_smem"])
    tier = _moe_tier(state, t, sliding)
    if not state["moe_fast"]:
        cfg1, cfg2 = _M1 if t <= 1 else (c[:5] + (c[5] & ~BDIAG,) if _bd(c) or _bdm(c) else c for c in (cfg1, cfg2))
    row_cap = 0
    if MOE2_TIERS_OLD:
        if USE_ROW_LOOP and 1 < t <= 40:
            cfg1 = cfg1[:5] + (cfg1[5] | ROW_LOOP,)
            row_cap = 12 if t <= 8 else 16 if t <= 16 else 26
    elif _row_loop(cfg1):
        row_cap = _row_cap(t, LOCAL_EXPERTS)
    bt = cfg1[0]
    p = t * TOP_K
    maxb = min(p, (p + min(LOCAL_EXPERTS, p) * (bt - 1)) // bt)
    if cfg1[5] & DIRECT_ROUTE:
        maxb = min(maxb, LOCAL_EXPERTS)
    hot_t = _hot_t(t) if state["moe_hot_enabled"] and maxb <= 1024 else 0
    if hot_t:
        cfg1,cfg2 = (c[:5]+(c[5]|MOE_HOT,) for c in (cfg1,cfg2))
    if t <= MAX_STATIC_T:
        bexp = state["bexp_buf"][:maxb + 1]
        inter = state["inter_buf"][:maxb * bt]
        sorted_ids = local_ids if (cfg1[5] & DIRECT_ROUTE) else state["sorted_ids_buf"][:maxb * bt]
    else:
        bexp = torch.empty(maxb + 1, dtype=torch.int32, device=dev)
        inter = torch.empty((maxb * bt, D_EXPERT), dtype=torch.bfloat16, device=dev)
        sorted_ids = local_ids if (cfg1[5] & DIRECT_ROUTE) else torch.empty(maxb * bt, dtype=torch.int32, device=dev)
    cur_stream = torch.cuda.current_stream()
    route_stream = state["route_stream"]
    prj56_route = False
    def moe_align_step():
        if tier is None and not (cfg1[5] & DIRECT_ROUTE):
            if hot_t:
                ext.moe_align_hot(local_ids,0,LOCAL_EXPERTS,bt,sorted_ids,bexp,t>192 or MOE_HOT_LPT,hot_t | (row_cap << 16))
            else:
                ext.moe_align(local_ids, 0, LOCAL_EXPERTS, bt, sorted_ids, bexp, t > 192 if MOE2_TIERS_OLD else _lpt(t))
    def route_chain(router_here=True):
        with torch.cuda.stream(route_stream):
            if router_here:
                ext.proj_fwd(
                    r_in, state["router_w"], router_part, state["empty_b"], N_EXPERTS, D_MODEL, True, True,
                    bm_r, nt_r, nr_r, ks_r, gks_r, st_r, _rflags(r_in, h), r_pl,
                )
            if t <= MAX_STATIC_T:
                t8b = state["top8_biased_buf"][:t]
                t8s = state["top8_scores_buf"][:t]
                n_ids = state["ninth_ids_buf"][:t]
                n_b = state["ninth_biased_buf"][:t]
                n_s = state["ninth_scores_buf"][:t]
            else:
                t8b = torch.empty((t, TOP_K), dtype=torch.float32, device=dev)
                t8s = torch.empty((t, TOP_K), dtype=torch.float32, device=dev)
                n_ids = torch.empty(t, dtype=torch.int32, device=dev)
                n_b = torch.empty(t, dtype=torch.float32, device=dev)
                n_s = torch.empty(t, dtype=torch.float32, device=dev)
            ext.route_standalone_fwd(
                router_part, state["router_bias"], data["local_start"],
                topk_ids, local_ids, topk_weights,
                t8b, t8s, n_ids, n_b, n_s, 0,
                gks_r, ROUTER_SCALE, False, state["ncnt"],
                state["empty_i"], 0, X8_ROUTE,
                state["moe_main"]["scratch"][4] if tier == "mid" and MOE_MID_EARLY else state["empty_i"],
            )
            moe_align_step()
    pf_ok = use_custom_proj and (sliding or not X1_PF_SLIDING_ONLY)
    pf_o, pf_r = pf_ok and X1_PF_O, pf_ok and X1_PF_ROUTER
    go = _gw_pick(state, "o", t) if (use_custom_proj or "o" in GW_VERIFY) and not pf_r else None
    if SL_O and use_custom_proj and t == 1 and state["sm90"] and not pf_r:
        ext.sl_fwd(attn_out, state["o_w"], a, *SL_CFG["o"])
    elif W12S_O_T[0] <= t <= W12S_O_T[1] and state.get("w12s_o") is not None and attn_out.is_contiguous() and attn_out.data_ptr() % 16 == 0:
        ext.w12s_fwd(attn_out, state["w12s_o"][0], state["w12s_o"][1], a, state["w12s_o"][2], W12S_VAR)
    elif go is not None:
        o_wpre = GW_O_WPRE_T[0] <= t <= GW_O_WPRE_T[1] and (o_behind_merge or (GW_O_WPRE_FR and fr_nc)) and (l == 1 or not SCH21_L1)
        ext.gw_run(attn_out, go[0], a, go[1], go[2], *go[3],
                   int(GW_WPRE or o_wpre) | (2 if GW_CARVEOUT_T32 and t > PROJ_MAX_T else 0))
    elif use_custom_proj:
        bm_o, nt_o, nr_o, ks_o, gks_o, st_o = _proj_cfg("o", t, D_MODEL)
        ext.proj_fwd(
            attn_out, state["o_w"], proj_part, a, D_MODEL, NUM_Q_HEADS * HEAD_DIM, False, False,
            bm_o, nt_o, nr_o, ks_o, gks_o, st_o,
            3 | (32 if X8_O else 0) | (128 if pf_o else 0) | (256 if pf_r else 0),
            state["router_w"] if pf_r else state["empty_b"],
        )
    else:
        F.linear(attn_out, state["o_orig"], out=a)
    tail_ok = False
    r_in = h
    r_pl = state["empty_b"]
    att_code = ((int(X8_BOUNDARY) + (10 if X1_BND_PREFETCH else 0) + (100 if X1_BND_WIDE else 0)
                 + (1000 * {8: 1, 4: 2, 16: 3}[BND_CLUSTER] if BND_CLUSTER and X1_BND_WIDE and state["sm90"] else 0))
                if use_custom_proj else ((BND_VERIFY_ATT if state["sm90"] else BND_VERIFY_ATT % 1000) if t <= BND_WIDE_MAX_T else 0)
                + (10000 if GW_VERIFY_SPREAD and go is not None and _gw_pdl("o") else 0)
                + (100000 * (8 if BND_ATT_TRIG_T[0] <= t <= BND_ATT_TRIG_T[1] else _bnd_stage(t)) if not use_custom_proj else 0))
    bnd_form = ATT_BND_9_16 if 9 <= t <= 16 else ATT_BND_17_32 if 17 <= t <= 32 else ""
    if bnd_form and use_custom_proj:
        att_code = {"cl2": 1102, "bc": 4102, "row": 102, "blk": 800000, "blk1k": 900000}[bnd_form]
        if att_code in (1102, 4102) and not state["sm90"]:
            att_code = 102
    if (BND21_FINISH and t <= UNPOOL_SLICE_MAX_TOKENS and use_custom_proj
            and att_code % 10 == 3 and att_code // 10 % 10 == 1 and att_code // 100 % 10 == 1 and att_code // 1000 in (0, 1)):
        tail_code = att_code
        if ATT_BND_1_8 and att_code // 1000 == 1:
            tail_code = {"cl2": 1102, "bc": 4102}[ATT_BND_1_8]
        rf = ROUTER_FP32_T and t <= ROUTER_FP32_T
        hf = state["hf_buf"][:t] if rf and "hf_buf" in state else state["empty_f"]
        hp = state["hp_buf"][:(RUL14_PLANES - 1) * t * D_MODEL] if rf and "hp_buf" in state else state["empty_b"]
        if not (BND32_BOUND and t <= 4):
            ext.attn_boundary_tail_fwd(a, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_w"], state["alpha2"],
                                   s1, h, state["bnd_tail_buf"], True, tail_code, hf, hp)
        tail_ok = True
        if hf.numel() and RUL14_DEV != 1:
            r_in = hf
        elif hp.numel() and RUL14_DEV != 1:
            r_pl = hp
    else:
        ext.attn_boundary_fwd(
            a, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_w"], s1, h,
            use_custom_proj or (go is not None and _gw_pdl("o")),
            state["empty_i"], att_code,
        )
    rc_on = False
    merged_rp = MERGE_RP and state["rp_ok"] and t >= MERGE_RP_MIN_T
    if merged_rp:
        c_rp = state["rp_c_buf"][:t] if t <= MAX_STATIC_T else torch.empty((t, 4608), dtype=torch.float32, device=dev)
        if _dsk("pooler"):
            pass
        elif GWR3_RP_T[0] <= t <= GWR3_RP_T[1] and state.get("rp_wp3") is not None:
            ext.gwr3_rp_run(h, state["rp_wp3"], c_rp, GWR3_CFG)
        elif GWR_RP_T[0] <= t <= GWR_RP_T[1] and state.get("rp_wp") is not None:
            ext.gwr_rp_run(h, state["rp_wp"], c_rp, GWR_SW)
        elif (lt := state.get("rp_lt", {}).get(t)) is not None:
            ext.rp_lt_fwd(lt, h, state["rp_w"], c_rp, state["rp_lt_wsbuf"])
        else:
            torch.mm(h, state["rp_wt"], out_dtype=torch.float32, out=c_rp)
        rp_al = RP_ALIGN and not (cfg1[5] & DIRECT_ROUTE) and tier is None
        rc_on = RTE20 and tier == "main" and LOCAL_EXPERTS == 32 and "rcnt" in state["moe_main"]
        ext.pooler_route_epilogue_fwd(
            c_rp, state["pre_expert_w"], state["router_bias"], data["local_start"], p_out, topk_ids, local_ids,
            topk_weights, state["ncnt"], ROUTER_SCALE, True,
            sorted_ids if rp_al else state["empty_i"], bexp if rp_al else state["empty_i"],
            state["rp_arrive"] if rp_al else state["empty_i"], LOCAL_EXPERTS, bt,
            (t > 192 or MOE_HOT_LPT) if hot_t else (t > 192 if MOE2_TIERS_OLD else _lpt(t)),
            (hot_t | (row_cap << 16)) if hot_t else 0, 0 if rp_al else RP_EPI,
            state["moe_main"]["rcnt"] if rc_on else state["empty_i"],
        )
        if not rp_al:
            moe_align_step()
    elif ROUTER_FIRST and use_custom_proj:
        pre_all = (ROUTER_PREALL and not state["small_smem"] and -(-(D_MODEL // 64) // (gks_r * ks_r)) <= X1_ROUTER_STAGES
                   and r_in is h and not r_pl.numel())
        (_NoLaunch() if _dsk("router") else ext).proj_fwd(
            r_in, state["router_w"], router_part, state["empty_b"], N_EXPERTS, D_MODEL, True, True,
            bm_r, nt_r, nr_r, ks_r, gks_r, X1_ROUTER_STAGES if pre_all else st_r,
            ROUTER_FIRST_FLAGS | (512 if pre_all else 0) | _rflags(r_in, h), r_pl,
        )
        if PRJ56_SER and t <= 32:
            prj56_route = True
        else:
            route_stream.wait_stream(cur_stream)
            route_chain(router_here=False)
    else:
        route_stream.wait_stream(cur_stream)
        route_chain()
    pn_skip = MOE54_BOUND and t <= 32 and not merged_rp
    pn_fold = (MOE54_T1 and t == 1 and tier is None and _bd(cfg1) and not cfg1[5] & WSB
               and cfg1[:5] + (cfg1[5] | PNORM,) in G1_CONFIGS)
    if pn_fold:
        cfg1, pn_skip = cfg1[:5] + (cfg1[5] | PNORM,), True
    pn_mid = (MOE54_MID or MOE54_MID2) and tier == "mid" and not merged_rp and "mid" in state["moe_main"]["small"]
    pn_skip = pn_skip or pn_mid
    _px = _NoLaunch() if _dsk("pooler") else ext
    if merged_rp:
        pass
    elif TS2_POOL_LO[0] <= t <= TS2_POOL_LO[1] and state.get("ts2_pl") is not None and h.is_contiguous() and h.data_ptr() % 16 == 0:
        _px.ts2_fwd(h, state["ts2_pl"][0], p_raw, state["ts2_pl"][1], TS2_POOL_LO[2], state["ts2_pl"][2], state["ts2_pl"][3])
        pn_skip or ext.pre_expert_norm_fwd(state["empty_f"],p_raw,state["pre_expert_w"],p_out,0,True,X8_PRENORM)
    elif TS2_POOL_T[0] <= t <= TS2_POOL_T[1] and state.get("ts2_p") is not None and h.is_contiguous() and h.data_ptr() % 16 == 0:
        _px.ts2_fwd(h, state["ts2_p"][0], p_raw, state["ts2_p"][1], 167, state["ts2_p"][2], state["ts2_p"][3])
        pn_skip or ext.pre_expert_norm_fwd(state["empty_f"],p_raw,state["pre_expert_w"],p_out,0,True,X8_PRENORM)
    elif (tp := _ts_pick(state, "pooler", t)) is not None:
        _px.ts_fwd(h, tp[0], p_raw, tp[1], tp[4], tp[2], tp[3], _ts_wpre(t))
        pn_skip or ext.pre_expert_norm_fwd(state["empty_f"],p_raw,state["pre_expert_w"],p_out,0,True,X8_PRENORM)
    elif ("pooler",t) in state["w12_gv_plans"]:
        pack,kt,esc=state["w12_gv_weights"][("pooler",t)]
        _px.w12_gv_run(h,pack,p_raw,state["w12_gv_plans"][("pooler",t)],kt,esc,int(GV_WPRE)|(GV_PF_POOLER<<1))
        pn_skip or ext.pre_expert_norm_fwd(state["empty_f"],p_raw,state["pre_expert_w"],p_out,0,True,X8_PRENORM)
    elif use_custom_proj:
        bm_p, nt_p, nr_p, ks_p, gks_p, st_p = _proj_cfg("pooler", t, D_POOL)
        _px.proj_fwd(
            h, state["pooler_w"], proj_part, p_raw, D_POOL, D_MODEL, False, gks_p == 2,
            bm_p, nt_p, nr_p, ks_p, gks_p, st_p, 3, state["empty_b"],
        )
        if (pn_fold or pn_mid) and gks_p < 2:
            pass
        else:
            ext.pre_expert_norm_fwd(proj_part, p_raw, state["pre_expert_w"], p_out, gks_p, True, X8_PRENORM)
            cfg1, pn_skip, pn_mid = cfg1[:5] + (cfg1[5] & ~PNORM,), False, False
    else:
        F.linear(h, state["pooler_orig"], out=p_raw)
        ext.pre_expert_norm_fwd(state["empty_f"], p_raw, state["pre_expert_w"], p_out, 0, False, False)
        cfg1, pn_skip, pn_mid = cfg1[:5] + (cfg1[5] & ~PNORM,), False, False
    if pn_skip:
        p_out = p_raw
    if prj56_route:
        route_stream = cur_stream
        route_chain(router_here=False)
    if not merged_rp:
        cur_stream.wait_stream(route_stream)
    if tier is not None:
        _moe_main_run(ext, state, t, p_out, local_ids, topk_weights, y, tier, pn_mid, rc_on)
    else:
        cfg1, cfg2 = _ws_ok(cfg1, True, state), _ws_ok(cfg2, False, state)
        w1 = _wfor(state, cfg1, True)
        w2 = _wfor(state, cfg2, False)
        g2f = bool(cfg1[5] & G2F)
        rr = RR_MODE if t > 1 or RR_MODE_T1 is None else RR_MODE_T1
        rr |= (4 if rr and RR_REL else 0) | (8 if rr and RR_DIAG else 0)
        nacq = 1 << 30 if rr and RR_NORM else 0
        assert maxb * G2F_STRIDE < K2_CNT_OFF - G2F_STRIDE
        cnt_buf = state["ncnt"] if g2f or rr else state["empty_i"]
        nargs = (
            state["empty_i"],
            state["empty_f"],
            state["empty_f"],
            state["empty_b"],
            state["empty_f"],
            state["empty_i"],
            POST_NORM_EPS,
            row_cap | rr << 16,
            cnt_buf,
        )
        s1w,s2w = (state["w13"],state["w2p"]) if hot_t else (w1,w2)
        if _bdm(cfg1):
            s1w = state[_wkey(True, False, False, False, True)]
        if _bdm(cfg2):
            s2w = state[_wkey(False, True, False, False, True)]
        nargs2 = nargs[:7] + (rr << 16,) + nargs[8:]
        k2 = _k2(t) if (g2f and cfg2[5] & 2 and not MOE2_TIERS_OLD) else 0
        if k2:
            cfg2 = cfg2[:5] + (cfg2[5] | KHALF,)
            gx = D_POOL // (32 * cfg2[1])
            assert k2 <= 16 and cfg2[5] & 2048 and k2 * gx * 2 * cfg2[0] * cfg2[1] * 32 <= state["k2part"].numel()
            assert cfg2[0] != 8 or 65536 + k2 * gx * 2 * cfg2[0] * cfg2[1] * 32 <= state["ssp_buf"].numel()
            assert maxb * G2F_STRIDE <= K2_CNT_OFF and K2_CNT_OFF + k2 * gx <= state["ncnt"].numel()
            nargs2 = nargs[:4] + (state["k2part"],) + nargs[5:7] + (k2 | rr << 16,) + nargs[8:]
        npm = NPART_MODE == 3 and t <= min(NPART_MAXM, MAX_STATIC_T) and (not k2 or cfg2[0] == 8) and not cfg2[5] & SIGNAL and (
            cfg2[:5] + (cfg2[5] | NPART,) in _NPART_CFGS)
        if npm:
            cfg2 = cfg2[:5] + (cfg2[5] | NPART,)
            nargs2 = nargs2[:2] + (state["post_expert_w"],) + nargs2[3:4] + (state["ssp_buf"],) + nargs2[5:]
        if t <= min(MOE2_TRIG0_MAXM, MOE2_TRIG0_BUILD) and cfg2[:5] + (cfg2[5] | 256,) in _G2_TRIG0:
            cfg2 = cfg2[:5] + (cfg2[5] | 256,)
        nargs1 = nargs[:2] + (state["pre_expert_w"],) + nargs[3:] if cfg1[5] & PNORM and _bd(cfg1) else nargs
        ext.moe_gemm(p_out, w1, s1w, state["w13_gs"], inter, sorted_ids, bexp, 0, LOCAL_EXPERTS, D_EXPERT, D_POOL, True, True, *cfg1, 0, 1, *nargs1)
        ext.moe_gemm(inter, w2, s2w, state["w2_gs"], y_moe, sorted_ids, bexp, 0, LOCAL_EXPERTS, D_POOL, D_EXPERT, False, True, *cfg2, 0, 1, *nargs2)
        if npm:
            (_NoLaunch() if _dsk("npart") else ext).moe_norm_part(
                y_moe, state["ssp_buf"], local_ids, topk_weights, state["post_expert_w"], y, 0, LOCAL_EXPERTS,
                POST_NORM_EPS, cnt_buf, (maxb if g2f else 0) | nacq, NPART_CT, NPART_T,
                X8_POSTNORM and (use_custom_proj or t <= POSTNORM_EARLY_MAXT),
            )
        else:
            ext.moe_norm_sum(
                y_moe, local_ids, topk_weights, state["post_expert_w"], y, 0, LOCAL_EXPERTS, POST_NORM_EPS,
                cnt_buf, 0, (maxb if g2f else 0) | nacq,
                X8_POSTNORM and (use_custom_proj or t <= POSTNORM_EARLY_MAXT),
            )
    sliced = t <= UNPOOL_SLICE_MAX_TOKENS
    fuse_f = False
    ffn_gw_pdl = False
    s2 = state["s2_buf"][:t] if t <= MAX_STATIC_T else torch.empty((t, D_MODEL), dtype=torch.float32, device=dev)
    out = state["out_buf"][:t] if t <= MAX_STATIC_T else torch.empty((t, D_MODEL), dtype=torch.bfloat16, device=dev)
    if sliced:
        f = state["f_slice_buf"][:t]
        unpool_n = UNPOOL_SLICE
    else:
        f = state["f_full_buf"][:t] if t <= MAX_STATIC_T else torch.empty((t, D_MODEL), dtype=torch.bfloat16, device=dev)
        unpool_n = D_MODEL
    if _dsk("unpool"):
        pass
    elif SL_UNPOOL and sliced and use_custom_proj and state["sm90"]:
        ext.sl_fwd(y, state["unpooler_w"], f, *SL_CFG["unpooler"])
    elif not sliced and TS2_UNP[0] <= t <= TS2_UNP[1] and state.get("ts2_u") is not None and y.is_contiguous() and y.data_ptr() % 16 == 0:
        ext.ts2_fwd(y, state["ts2_u"][0], f, state["ts2_u"][1], TS2_UNP[2], state["ts2_u"][2], state["ts2_u"][3])
    elif not sliced and state["sm90"] and (wr := _w12rs_pick(state, t)) is not None:
        ext.w12rs_fwd(y, wr[0], wr[1], f, wr[2], W12RS_PDL)
    elif GW_UNPOOL and not sliced and (gu := _gw_pick(state, "unpooler", t)) is not None:
        ext.gw_run(y, gu[0], f, gu[1], gu[2], *gu[3],
                   int(GW_UNPOOL_WPRE) | (2 if GW_CARVEOUT_T32 and t > PROJ_MAX_T else 0))
        ffn_gw_pdl = FFN_GW_PDL
    elif not sliced and (tu := _ts_pick(state, "unpooler", t)) is not None:
        ext.ts_fwd(y, tu[0], f, tu[1], tu[4], tu[2], tu[3],
                   _ts_wpre(t) | (4 if TS_CARVEOUT_T[0] <= t <= TS_CARVEOUT_T[1] else 0))
    elif ("unpooler",t) in state["w12_gv_plans"]:
        pack,kt,esc=state["w12_gv_weights"][("unpooler",t)]
        ext.w12_gv_run(y,pack,f,state["w12_gv_plans"][("unpooler",t)],kt,esc,int(GV_WPRE)|(GV_PF_UNPOOLER<<1))
    elif use_custom_proj:
        bm_u, nt_u, nr_u, ks_u, gks_u, st_u = _proj_cfg("unpooler", t, unpool_n)
        fuse_f = X9_FUSE_COMBINE and sliced and gks_u > 1
        ext.proj_fwd(
            y, state["unpooler_w"], proj_part, f, unpool_n, D_POOL, False, fuse_f,
            bm_u, nt_u, nr_u, ks_u, gks_u, st_u, 3 | (16 if X8_COMBINE else 0), state["empty_b"],
        )
    elif not sliced and (lt := state.get("lt", {}).get(("unpooler", t))) is not None:
        ext.rp_lt_fwd(lt[0], y, lt[1], f, state["rp_lt_wsbuf"])
    else:
        F.linear(y, state["unpooler_slice_orig"] if sliced else state["unpooler_orig"], out=f)
    ffn_wide = X1_FFN_WIDE and use_custom_proj and t <= X1_FFN_WIDE_MAX_T
    ffn_row = (FFN_ROW_T[0] <= t <= FFN_ROW_T[1] and not sliced and use_custom_proj and not fuse_f)
    ffn_row_stc = {"row": 0, "blk": 5, "blk1k": 7}[FFN_ROW_FORM] if ffn_row else 0
    if tail_ok and sliced and not fuse_f:
        (_NoLaunch() if _dsk("ffnfin") else ext).ffn_finish_fwd(
            f, s1, state["bnd_tail_buf"], state["post_ffn_w"], state["alpha2"], state["beta2"], state["next_pre_attn_w"],
            s2, out, use_custom_proj or ffn_gw_pdl,
        )
    else:
        ext.ffn_boundary_fwd(
            f, s1, state["post_ffn_w"], state["alpha2"], state["beta2"], state["next_pre_attn_w"],
            s2, out, sliced, use_custom_proj or ffn_gw_pdl, ffn_wide or ffn_row or (not use_custom_proj and t <= BND_WIDE_MAX_T),
            proj_part if fuse_f else state["empty_f"], gks_u if fuse_f else 0,
            0 if ffn_row else
            FFN_CLUSTER if ffn_wide and state["sm90"] else
            BND_VERIFY_FFN_CL if not use_custom_proj and t <= BND_WIDE_MAX_T and state["sm90"] else 0,
            int(ffn_gw_pdl and FFN_GW_SPREAD) | (2 * _bnd_stage(t) if not use_custom_proj else 0) | (2 * ffn_row_stc),
        )
    return out, s2, topk_ids
def _lt_autotune(ext, mats, dev, reps=LT_AUTOTUNE_REPS):
    flush = torch.ones(256 << 20, dtype=torch.uint8, device=dev)
    sink = torch.zeros(1, device=dev)
    g0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0):
        sink.add_(1)
    def replay(g):
        flush.max()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        return e0, e1
    evs = [replay(g0) for _ in range(31)]
    torch.cuda.synchronize()
    ovh = sorted(a.elapsed_time(b) for a, b in evs)[15]
    choice, sums = {}, {}
    for layer, rngs in LT_RANGES.items():
        if layer not in mats:
            continue
        w, wt, f32 = mats[layer]
        n, k = w.shape
        for lo, hi, cands, samples in rngs:
            tot = [0.0] * len(cands)
            for t in samples:
                x = (torch.randn(t, k, device=dev) * 0.5).to(torch.bfloat16)
                o = torch.empty((t, n), dtype=torch.float32 if f32 else torch.bfloat16, device=dev)
                gs = []
                for i, cand in enumerate(cands):
                    if tot[i] is None:
                        gs.append(None)
                        continue
                    if cand == "lin":
                        fn = (lambda: torch.mm(x, w.t(), out_dtype=torch.float32, out=o)) if f32 else \
                            (lambda: F.linear(x, w, out=o))
                    else:
                        c = LT_PLAN[cand]
                        h = int(ext.lt_add(t, n, k, c[0], int(not f32), *c[1:])) if c[0] == 1 or wt is not None else -1
                        if h < 0:
                            tot[i] = None
                            gs.append(None)
                            continue
                        wsb = torch.empty(max(int(ext.rp_lt_ws(h)), 16), dtype=torch.uint8, device=dev)
                        fn = lambda h=h, wsb=wsb, ww=(w if c[0] == 1 else wt): ext.rp_lt_fwd(h, x, ww, o, wsb)
                    fn()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        fn()
                    gs.append(g)
                live = [i for i, g in enumerate(gs) if g is not None]
                ts = {i: [] for i in live}
                for rep in range(reps):
                    evs = [(i, *replay(gs[i])) for i in (live[(j + rep) % len(live)] for j in range(len(live)))]
                    torch.cuda.synchronize()
                    for i, a, b in evs:
                        ts[i].append(a.elapsed_time(b))
                for i in live:
                    tot[i] += max(sorted(ts[i])[reps // 2] - ovh, 0.0) * 1e3
                del gs
            best = 0
            for i in range(1, len(cands)):
                if tot[i] is not None and tot[i] < LT_BAR * tot[0] and tot[i] < tot[best]:
                    best = i
            choice[(layer, lo)] = cands[best]
            sums[(layer, lo)] = [None if v is None else round(v, 2) for v in tot]
    return choice, sums
def _lt_setup(ext, state, weights, dev, status):
    state["rp_lt"], state["lt"] = {}, {}
    mats = {}
    if state.get("rp_ok"):
        mats["rp"] = (state["rp_w"], None, True)
    for layer in ("qkv_gate", "unpooler"):
        if layer in LT_RANGES:
            needs_t = any(c != "lin" and LT_PLAN[c][0] != 1 for _, _, cands, _ in LT_RANGES[layer] for c in cands)
            if needs_t and layer + "_t" not in state:
                state[layer + "_t"] = weights[layer].t().contiguous()
            mats[layer] = (weights[layer], state.get(layer + "_t"), False)
    choice, sums = _lt_autotune(ext, mats, dev)
    status["lt_choice"] = {f"{l}:{lo}": c for (l, lo), c in choice.items()}
    status["lt_sums_us"] = {f"{l}:{lo}": v for (l, lo), v in sums.items()}
    hs = []
    for layer, rngs in LT_RANGES.items():
        if layer not in mats:
            continue
        w, wt, f32 = mats[layer]
        n, k = w.shape
        for lo, hi, _, _ in rngs:
            cand = choice.get((layer, lo), "lin")
            if cand == "lin":
                continue
            c = LT_PLAN[cand]
            for t in range(lo, hi + 1):
                h = int(ext.lt_add(t, n, k, c[0], int(not f32), *c[1:]))
                if h < 0:
                    continue
                hs.append(h)
                if layer == "rp":
                    state["rp_lt"][t] = h
                else:
                    state["lt"][(layer, t)] = (h, w if c[0] == 1 else wt)
    wsb = max([int(ext.rp_lt_ws(h)) for h in hs] + [0])
    state["rp_lt_wsbuf"] = torch.empty(max(wsb, 16), dtype=torch.uint8, device=dev)
    status["rp_lt"] = sorted(state["rp_lt"])
    status["lt"] = sorted({f"{l}:{t}" for l, t in state["lt"]})
def prepare(weights: Weights):
    _prj34_check()
    _ts2_check()
    _check_o_attn_settings()
    _check_moe_tier_settings()
    _fr_check()
    _w12q_check()
    dev=weights["qkv_gate"].device
    with torch.cuda.device(dev):
        small_f=_moe_small_start()
        state=_prepare_composed_base(weights)
        plans={};packs={};status={}
        props=torch.cuda.get_device_properties(dev)
        state["cc"]=(props.major,props.minor)
        state["rp_ok"]=False
        if MERGE_RP:
            try:
                probe=torch.mm(torch.zeros((2,8),dtype=torch.bfloat16,device=dev),torch.zeros((8,4),dtype=torch.bfloat16,device=dev),out_dtype=torch.float32)
                if probe.dtype==torch.float32:
                    wr=weights["router"].float()
                    hi=wr.to(torch.bfloat16)
                    lo=(wr-hi.float()).to(torch.bfloat16)
                    state["rp_w"]=torch.cat((weights["pooler"],hi,lo),dim=0).contiguous()
                    state["rp_wt"]=state["rp_w"].t()
                    state["rp_c_buf"]=torch.empty((MAX_STATIC_T,4608),dtype=torch.float32,device=dev)
                    state["rp_ok"]=True
                    if GWR_RP_T!=(0,0) and GW_ON and props.major==9 and props.minor==0:
                        state["rp_wp"]=_wga_pack(state["rp_w"],128)
                        status["gwr_rp"]="prepared"
                    if GWR3_RP_T!=(0,0) and GW_ON and props.major==9 and props.minor==0:
                        state["rp_wp3"]=_wga_pack(state["rp_w"],72)
                        status["gwr3_rp"]="prepared"
            except Exception as exc:
                status["merged_rp"]="unavailable: "+type(exc).__name__
        state["rp_lt"],state["lt"]={},{}
        if state["sm90"] and LT_RANGES:
            _lt_setup(state["composed_ext"],state,weights,dev,status)
        if state["composed_features"]["w12_gv"] and props.major==9 and props.minor==0:
            ext=state["composed_ext"]
            for layer,buffer in (("pooler","h_buf"),("unpooler","y_buf")):
                compressed=_compress_w12(weights[layer])
                if compressed is None:
                    status[layer]="raw_fallback_escape_overflow"
                    continue
                rec,kt,esc=compressed
                by_tgt={}
                for t in range(1,33):
                    bm=1 if t==1 else 8 if t<=8 else 16 if t<=16 else 32
                    config=W12_GV_CONFIG.get((layer,bm))
                    if config is None:continue
                    tgt,st,cl=config
                    if tgt not in by_tgt:by_tgt[tgt]=_gv_pack(rec,tgt)
                    plans[(layer,t)]=ext.w12_gv_prepare(state[buffer][:t],weights[layer].shape[0],tgt,st,cl)
                    packs[(layer,t)]=(by_tgt[tgt],kt,esc)
                status[layer]="fixed12_lossless_prepared"
        state["w12_gv_plans"]=plans
        state["w12_gv_weights"]=packs
        state["w12_gv_status"]=status
        state["w12_qkv"]=None
        if QKV_GV and props.major==9 and props.minor==0:
            compressed=_compress_w12(weights["qkv_gate"])
            if compressed is None:
                status["qkv_gate"]="raw_fallback_escape_overflow"
            else:
                rec,kt,esc=compressed
                state["w12_qkv"]={"packs":{tgt:_gv_pack(rec,tgt) for tgt in sorted({c[0] for c in QKV_GV_CFG.values()})},"kt":kt,"esc":esc}
                status["qkv_gate"]="fixed12_lossless_prepared"
        state["w12_qkvx"]=_gvx_pack(weights["qkv_gate"]) if QKV_GVX and props.major==9 and props.minor==0 else None
        status["qkv_gate_x"]="prepared" if state["w12_qkvx"] is not None else "off"
        state["gw"]={}
        if GW_ON and props.major==9 and props.minor==0:
            for lay,rngs in GW_CFG.items():
                if lay=="unpooler" and not GW_UNPOOL:
                    continue
                n,k=weights[lay].shape
                split=max(c[2] for _,_,c in rngs)
                bm=max(8 if hi<=8 else 16 if hi<=16 else 32 if hi<=32 else 64 if hi<=64 else 128 for _,hi,_ in rngs)
                if n%64 or any(k%(64*c[0]) for _,_,c in rngs) or n//64*split>props.multi_processor_count:
                    status["gw_"+lay]="off: shape"
                    continue
                state["gw"][lay]=(_wga_pack(weights[lay],64),
                                  torch.empty(max(n//64*(split-1)*64*bm,1),dtype=torch.float32,device=dev),
                                  torch.zeros(max(n//64,1),dtype=torch.int32,device=dev))
                status["gw_"+lay]="prepared"
        state["drn_pool"]=[]
        state["w12rs"]=None
        if W12RS_UNPOOL_T!=(0,0) and (_W12RS_ARCH is None or state["cc"]==_W12RS_ARCH):
            def w12rs_pack():
                w=weights["unpooler"]
                n,k=w.shape
                if n%64 or k%256:
                    return "off: shape"
                r=_w12rs_pack(w)
                if r is None:
                    return "off: escape cap"
                return r if torch.equal(_w12rs_unpack(*r,n,k),w.contiguous().view(torch.int16)) else "off: proof failed"
            r=_kept_build(w12rs_pack,state["drn_pool"])
            if isinstance(r,str):
                status["w12rs_unpooler"]=r
            else:
                state["w12rs"]=r
                status["w12rs_unpooler"]="prepared"
            del r
        elif W12RS_UNPOOL_T!=(0,0):
            status["w12rs_unpooler"]="off: arch"
        state["ts"]={}
        if TS_LAYERS and props.major==9 and props.minor==0:
            for lay in TS_LAYERS:
                for lo,_,c in TS_CFG.get(lay,()):
                    if (lo>16 or lay in TS_LOW) and (lay,c[1:]) not in state["ts"]:
                        r=_ts_pack(weights[lay],*c[1:])
                        if r is not None:
                            state["ts"][(lay,c[1:])]=r
                        status["ts_"+lay+"_"+"x".join(map(str,c[1:]))]="prepared" if r is not None else "off: shape"
        state["moe_main"]=_moe_main_prepare(state,weights,status)
        small={k:f.result() for k,f in small_f.items()}
        if state["moe_main"] is not None:
            state["moe_main"]["small"]=small
            status["moe_small"]=",".join(small) or "off"
            state["moe_main"]["w_pn"]=state["moe_main"]["w"]+[state["pre_expert_w"]]
            if MOE54_MID2:
                state["pn_ss"]=torch.full((MAX_STATIC_T,),float(D_POOL),dtype=torch.float32,device=dev)
                state["moe_main"]["w_pn"].append(state["pn_ss"])
        state["ts2"]=[]
        if TS2_QKV_T and (props.major==9 and props.minor==0 or props.major==8):
            state["ts2_pool"]=[]
            state["ts2"]=_ts2_build(state["composed_ext"],weights["qkv_gate"],props.major==9,status,state["ts2_pool"])
        if TS2_POOL_T!=(0,0) and props.major==9 and props.minor==0:
            state.setdefault("ts2_pool",[])
            state["ts2_p"]=_ts2_pool_build(state["composed_ext"],weights["pooler"],status,state["ts2_pool"])
        if TS2_POOL_LO[2] and props.major==9 and props.minor==0:
            assert TS2_POOL_LO[2] == 213 and 1 <= TS2_POOL_LO[0] <= TS2_POOL_LO[1] <= 8, "TS2_POOL_LO: (lo, hi, 213) within T 1-8"
            state.setdefault("ts2_pool",[])
            state["ts2_pl"]=_ts2_pool_build(state["composed_ext"],weights["pooler"],status,state["ts2_pool"],TS2_POOL_LO[2],"ts2_pool_lo")
        if TS2_UNP[2] and props.major==9 and props.minor==0:
            state.setdefault("ts2_pool",[])
            state["ts2_u"]=_ts2_pool_build(state["composed_ext"],weights["unpooler"],status,state["ts2_pool"],TS2_UNP[2],"ts2_unp")
        if W12S_O_T!=(0,0) and props.major==9 and props.minor==0:
            r=_w12rs_pack(weights["o"],1)
            q=_w12s_esc(r[1]) if r is not None else None
            if q is not None and _w12s_esc_ok(q) and torch.equal(_w12rs_unpack(r[0],q.view(-1,128),r[2],*weights["o"].shape,1),weights["o"].contiguous().view(torch.int16)):
                state["w12s_o"]=(r[0],q,r[2])
        state["w12q"]=None
        if W12Q_QKV:
            if props.major==9 and props.minor==0:
                wq=weights["qkv_gate"]
                n,k=wq.shape
                state["w12q_pool"],packs,ent=[],{},[]
                for lo,hi,sk,sw in W12Q_QKV:
                    if n%128 or k%64 or n//128*sk>props.multi_processor_count or k//64//sk<sw:
                        status[f"w12q_qkv_{lo}_{hi}"]="off: shape"
                        continue
                    if sk not in packs:
                        def w12q_pack():
                            r=_w12q_pack(wq,sk)
                            if r is None:
                                return "off: escape cap"
                            if not torch.equal(_w12q_unpack(*r,n,k,sk),wq.contiguous().view(torch.int16)):
                                return "off: proof failed"
                            return r+(torch.zeros(n//128,dtype=torch.int64,device=dev),)
                        packs[sk]=_kept_build(w12q_pack,state["w12q_pool"])
                    if isinstance(packs[sk],str):
                        status[f"w12q_qkv_{lo}_{hi}"]=packs[sk]
                    else:
                        ent.append((lo,hi,sk,sw,32 if hi<=32 else 128)+packs[sk])
                        status[f"w12q_qkv_{lo}_{hi}"]="prepared"
                state["w12q"]=ent or None
            else:
                status["w12q_qkv"]="off: arch"
        _fr_prepare(dev,state)
        if ROUTER_FP32_T:
            assert 1<=ROUTER_FP32_T<=UNPOOL_SLICE_MAX_TOKENS, "ROUTER_FP32_T: within the TAIL boundary's T 1-8"
            assert RUL14_FORM in ("planes","fp32") and RUL14_PLANES in (2,3), "RUL14_FORM / RUL14_PLANES"
            state["hf_pool"]=torch.cuda.MemPool()
            with torch.cuda.use_mem_pool(state["hf_pool"]):
                if RUL14_FORM=="fp32":
                    state["hf_buf"]=torch.zeros((ROUTER_FP32_T,D_MODEL),dtype=torch.float32,device=dev)
                else:
                    state["hp_buf"]=torch.zeros((RUL14_PLANES-1)*ROUTER_FP32_T*D_MODEL,dtype=torch.bfloat16,device=dev)
            torch.cuda.synchronize()
        state["qc_qkv"] = None
        if QC_QKV[:2] != (0, 0) and props.major == 9 and props.minor == 0:
            lo, hi, sw = QC_QKV
            assert 129 <= lo <= hi <= 256 and sw in (7, 8), "QC_QKV range / ring"
            n, k = weights["qkv_gate"].shape
            if n % 144 == 0 and k % 128 == 0 and 2 * (n // 144) * ((hi + 63) // 64) <= props.multi_processor_count:
                state["qc_pool"] = torch.cuda.MemPool()
                with torch.cuda.use_mem_pool(state["qc_pool"]):
                    q = _qc_pack(weights["qkv_gate"])
                    assert torch.equal(_qc_unpack(q, n, k).view(torch.int16), weights["qkv_gate"].contiguous().view(torch.int16)), "QC lossless pack"
                    state["qc_qkv"] = (q, torch.zeros(n // 144 * 4, dtype=torch.int32, device=dev))
                torch.cuda.synchronize()
                status["qc_qkv"] = "prepared"
        return state

