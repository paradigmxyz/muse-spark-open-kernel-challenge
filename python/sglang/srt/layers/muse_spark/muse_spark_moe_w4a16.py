"""Routed experts for Muse Spark's w4a16 checkpoints on SM 9.0, in place of Marlin."""

import hashlib
import logging
import subprocess

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import KERNEL_PATH, cache_once, load_jit
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
# The Triton passes take 8 routes a token and the CUDA kernels one warp lane per local expert.
TOP_K = 8
LOCAL_COUNT = 32
# The lean grid runs calls up to this many rows; timed against the grouped grid on one H200.
LEAN_MAX_M = 320
# _prep runs at 4 warps up to 512 tokens and at 8 above.
PREP_WIDE_M = 512
# Routes a lean tile holds; at 64 the kernel spills past 80 registers a thread at 3 CTAs an SM.
LEAN_CAP = 48
# Lean calls of 96 rows or more hold 64 routes a tile, in a second module of the same header.
LEAN_WIDE_M = 96
LEAN_WIDE_CAP = 64
# Calls of up to 16 rows run on the skinny kernels, which accept 1 to 40 rows.
SKINNY_MAX_M = 16
# SK_GRID in the CUDA source; a device with fewer SMs keeps the lean grid.
SKINNY_GRID = 128
# A grouped call of at most 1,024 tokens fits the 127 tile counters in sync[1:128].
SLICE_M = 1024
# Calls of 1,536 rows or more run whole on the heavy grid; timed on one H200.
HEAVY_MIN_M = 1536
# The owner push takes passes of more than 4,096 tokens, a bound set by scratch capacity.
SLICE_G = 4096
# _prep prefetches into L2 the first K step of each of the first 3 x SM-count lean tickets.
PL2_W = 3
_PL2_ASM = tl.constexpr(
    "{ .reg .pred p; .reg .u32 t; mov.u32 t, %tid.x; "
    "setp.eq.u32 p, t, $3; setp.ne.and.u32 p, $2, 0, p; "
    "@p cp.async.bulk.prefetch.L2.global [$1], 18432; mov.u32 $0, 0; }"
)
# Routes a grouped tile holds: the grouped kernel's widest body (97 to 128 routes).
GTC = 128
# An expert's last 128 routes or fewer run on the grouped grid as one tile, so the bound cannot exceed GTC.
HEAVY_TAIL = 128
# _heavy_gather without the norm only copies rows and counts integers, so its warp count cannot change a value.
HGATHER_COPY_WARPS = 2
# The heavy plan counts routes in blocks of 32 tokens, 256 route ids a program.
HEAVY_BLOCK = 32
# NCCL's ring all-gather runs 24 CTAs; own_shard's heavy grid beside it leaves them their SMs.
GATHER_CTAS = 24
# Migration cost model: link bytes a second and one route's time on the grids.
MIGR_LINK_BYTES_PER_S = 400e9
MIGR_ROUTE_S = 0.14e-6
# A moved expert's returned rows travel in 16 chunks, setting the push and land grids.
MIGR_CHUNKS = 16


def _migrate_sizes(ranks, plan):
    share = plan * TOP_K // ranks
    rows = 3 * share // 4
    slots = rows // (2 * share // LOCAL_COUNT)
    return rows, slots, ranks * slots // 2


_HEADER = "moe/muse_spark_moe_w4a16.cuh"


@cache_once
def _module(cap=LEAN_CAP):
    return load_jit(
        "muse_spark_moe_w4a16"
        if cap == LEAN_CAP
        else f"muse_spark_moe_w4a16_lcap{cap}",
        cuda_files=[_HEADER],
        cuda_wrappers=[
            ("grouped", "moe_w4a16_grouped"),
            ("heavy", "moe_w4a16_heavy"),
            ("skinny", "moe_w4a16_skinny"),
        ],
        extra_cuda_cflags=[f"-DGTC={GTC}", f"-DLCAP={cap}", f"-DHTAIL={HEAVY_TAIL}"],
    )


_BUILD_ERRORS = (RuntimeError, OSError, subprocess.SubprocessError)


@cache_once
def _available():
    try:
        _module()
        _module(LEAN_WIDE_CAP)
        return True
    except _BUILD_ERRORS as e:
        logger.warning(
            f"Failed to load the JIT moe_w4a16 kernels, keeping the Marlin experts: {e}"
        )
        return False


@cache_once
def _migrate_module():
    return load_jit(
        "muse_spark_moe_migrate",
        cuda_files=["moe/muse_spark_moe_migrate.cuh"],
        cuda_wrappers=[
            ("pull", "moe_migr_pull"),
            ("push", "moe_migr_push"),
            ("land", "moe_migr_land"),
        ],
    )


@cache_once
def _migrate_available():
    try:
        _migrate_module()
        return True
    except _BUILD_ERRORS as e:
        logger.warning(
            f"Failed to build the moe_w4a16 migration kernels, running without expert migration: {e}"
        )
        return False


_SCRATCH = {}
_MIGR = {}
_PUSH = {}
_SENT = {}


def _scratch(device, plan_tokens):
    if device not in _SCRATCH:
        pmax = SLICE_G * TOP_K
        plan = -(-plan_tokens // SLICE_M) * SLICE_M
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        _SCRATCH[device] = {
            "cnt": torch.empty(LOCAL_COUNT, dtype=torch.int32, device=device),
            "lists": torch.empty(LOCAL_COUNT * pmax, dtype=torch.int32, device=device),
            "xg": torch.empty(pmax, 4096, dtype=torch.bfloat16, device=device),
            "inter": torch.empty(pmax, 4096, dtype=torch.bfloat16, device=device),
            "y32": torch.empty(
                SKINNY_MAX_M * TOP_K, 4096, dtype=torch.float32, device=device
            ),
            "y16": torch.empty(pmax, 4096, dtype=torch.bfloat16, device=device),
            "sync": torch.zeros((128 + 32 * 128,), dtype=torch.int32, device=device),
            "itab": torch.empty(
                (96 * (-(-LEAN_MAX_M * TOP_K // LEAN_CAP) + LOCAL_COUNT), 4),
                dtype=torch.int32,
                device=device,
            ),
            "pl2fw": PL2_W * sms,
            "sms": sms,
            "plan": plan,
            "gsync": torch.zeros(
                (triton.next_power_of_2(1 + pmax // GTC + LOCAL_COUNT),),
                dtype=torch.int32,
                device=device,
            ),
            "sub": torch.empty(
                (SLICE_G // SLICE_M, LOCAL_COUNT), dtype=torch.int32, device=device
            ),
            "hsync": torch.empty(
                triton.next_power_of_2(1 + plan * TOP_K // 256 + LOCAL_COUNT),
                dtype=torch.int32,
                device=device,
            ),
            "hagg": torch.zeros(
                max(64, -(-plan // (32 * HEAVY_BLOCK))) * LOCAL_COUNT,
                dtype=torch.int64,
                device=device,
            ),
            "hep": torch.zeros(2, dtype=torch.int32, device=device),
            "nodst": torch.empty(0, dtype=torch.int32, device=device),
            "nopeers": torch.empty(0, dtype=torch.int64),
        }
    return _SCRATCH[device]


def _owner_push(device, group, plan):
    """The owners' receive buffer, every layer's: rank r's slot t * 8 + s holds route s of its t-th token."""
    if device not in _PUSH:
        import torch.distributed._symmetric_memory as symm_mem

        rows = plan // group.world_size * TOP_K
        buf = symm_mem.empty(rows, 4096, dtype=torch.bfloat16, device=device)
        handle = symm_mem.rendezvous(buf, group.device_group.group_name)
        ptrs = [
            handle.get_buffer(r, buf.shape, buf.dtype).data_ptr()
            for r in range(group.world_size)
        ]
        _PUSH[device] = {
            "buf": buf,
            "handle": handle,
            "peers": torch.tensor(ptrs, dtype=torch.int64),
            "dst": torch.empty(plan * TOP_K, dtype=torch.int32, device=device),
            "rank": group.rank_in_group,
            "world": group.world_size,
        }
    return _PUSH[device]


def _sent(comm):
    if not _SENT:
        _SENT.update(
            {
                "peers_ptr": torch.tensor(
                    [w.data_ptr() for w in comm._push_workspaces],
                    dtype=torch.int64,
                    device=comm.device,
                ),
                "counter_ptr": comm._push_counter,
                "R": comm.rank,
                "W": comm.world_size,
                "S": comm.max_push_size,
            }
        )
    return _SENT


def _peers(ptrs, group):
    from sglang.kernels.ops.communication.all_reduce import IPCManager

    if "ipc" not in _MIGR:
        _MIGR["ipc"] = IPCManager()
    ipc = _MIGR["ipc"]
    local = [(list(h), int(o)) for h, o in ipc.batch_get_handles(ptrs)]
    got = [None] * group.world_size
    torch.distributed.all_gather_object(got, local, group=group.cpu_group)
    rows = [
        ptrs if r == group.rank_in_group else list(ipc.batch_open_handles(got[r]))
        for r in range(group.world_size)
    ]
    return torch.tensor(
        [[rows[r][i] for r in range(group.world_size)] for i in range(len(ptrs))],
        dtype=torch.int64,
        device=torch.cuda.current_device(),
    )


def _peer_access(group, ptr):
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    tp = get_parallel().tp_group
    return (
        group.world_size > 1
        and group.world_size & (group.world_size - 1) == 0
        and group.world_size == tp.world_size
        and tp.ca_comm is not None
        and not getattr(tp.ca_comm, "disabled", True)
        and not is_vmm_pointer(ptr)
    )


def _migrates(group, ptr):
    # The plan follows the batch's route counts, so summed partials would change with batching.
    if group.world_size == 1 or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return False
    if "on" not in _MIGR:
        access = _peer_access(group, ptr)
        built = access and _migrate_available()
        ok = torch.tensor([int(built)])
        torch.distributed.all_reduce(
            ok, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
        _MIGR["on"] = bool(ok.item())
        why = (
            "on"
            if _MIGR["on"]
            else "off: no peer access"
            if not access
            else "off: its kernels did not build"
            if not built
            else "off: another rank cannot migrate"
        )
        logger.info(
            f"moe_w4a16 expert migration {why} (EP rank {group.rank_in_group} of {group.world_size})"
        )
    return _MIGR["on"]


def _migr(device, group, gw13, gw2, hdim):
    if device not in _MIGR:
        ne = LOCAL_COUNT * group.world_size
        rows, slots, moves = _migrate_sizes(group.world_size, _SCRATCH[device]["plan"])
        pull = round(
            (gw13[0].nbytes + gw2[0].nbytes) / MIGR_LINK_BYTES_PER_S / MIGR_ROUTE_S, -2
        )
        ret = torch.empty(rows, hdim, dtype=torch.bfloat16, device=device)
        arr = torch.zeros(ne * MIGR_CHUNKS + 1, dtype=torch.int32, device=device)
        _MIGR[device] = {
            "ne": ne,
            "pull": int(pull),
            "ret": ret,
            "rows": rows,
            "slots": slots,
            "moves": moves,
            "xym": torch.empty(rows, hdim, dtype=torch.bfloat16, device=device),
            "inter_mig": torch.empty(rows, hdim, dtype=torch.bfloat16, device=device),
            "arr": arr,
            "expv": torch.zeros(ne * MIGR_CHUNKS, dtype=torch.int32, device=device),
            "peers": _peers([ret.data_ptr(), arr.data_ptr()], group),
            "w13": torch.empty(
                (slots, *gw13.shape[1:]), dtype=gw13.dtype, device=device
            ),
            "w2": torch.empty((slots, *gw2.shape[1:]), dtype=gw2.dtype, device=device),
            "gs13": torch.empty(slots, dtype=torch.float32, device=device),
            "gs2": torch.empty(slots, dtype=torch.float32, device=device),
            "gcnt": torch.zeros(ne, dtype=torch.int32, device=device),
            "gplan": torch.empty(3 * ne, dtype=torch.int32, device=device),
            "run": torch.empty(2 * LOCAL_COUNT, dtype=torch.int32, device=device),
            "smap": torch.empty(ne, dtype=torch.int32, device=device),
            "sexp": torch.empty(slots, dtype=torch.int32, device=device),
            "skip": torch.empty(slots, dtype=torch.int32, device=device),
            "side": torch.cuda.Stream(device),
        }
    return _MIGR[device]


def _rotation(reg, bit):
    if reg == 3:
        return 14 if bit % 16 == 8 else 6
    return (0, 4, 10)[reg]


def _word_bit_positions():
    """[(h, j)] x [code bit] -> bit of the 32-bit word, for the 8 codes of one lane's k16 step."""
    pos = []
    for h in range(2):
        for j in range(4):
            reg, half = h + 2 * (j >> 1), j & 1
            pos.append(
                [
                    (16 * half + off - _rotation(reg, 16 * half + off)) % 32
                    for off in (6, 7, 8, 15)
                ]
            )
    flat = [b for p in pos for b in p]
    assert sorted(flat) == list(range(32))
    return pos


def _dq_rows(dq):
    m = 0x81C081C0
    cols = [dq(1 << j) for j in range(32)]
    return [
        sum(((cols[j][o] >> b) & 1) << j for j in range(32))
        for o in range(4)
        for b in range(32)
        if m >> b & 1
    ]


def _rotl(x, k):
    return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF


def _dq_old(q):
    m = 0x81C081C0
    return (
        q & m,
        (q * 16) & m,
        _rotl(q, 10) & m,
        ((q * 64) & 0x80C080C0) | (_rotl(q, 14) & 0x01000100),
    )


def _dq_new(q):
    m = 0x81C081C0
    ax = _rotl(q, 3)
    bx = q ^ ax
    return q & m, ax & m, (bx << 5) & m, _rotl(bx, 11) & m


def _recode_groups():
    rows = [list(r) for r in zip(_dq_rows(_dq_new), _dq_rows(_dq_old))]
    for c in range(32):
        p = next(i for i in range(c, 32) if rows[i][0] >> c & 1)
        rows[c], rows[p] = rows[p], rows[c]
        for i in range(32):
            if i != c and rows[i][0] >> c & 1:
                rows[i] = [rows[i][0] ^ rows[c][0], rows[i][1] ^ rows[c][1]]
    masks = [0] * 32
    for i in range(32):
        for j in range(32):
            if rows[i][1] >> j & 1:
                masks[(i - j) % 32] |= 1 << j
    return [(d, m) for d, m in enumerate(masks) if m]


_RECODE = _recode_groups()


def _recode(word):
    out = torch.zeros_like(word)
    for d, m in _RECODE:
        t = word & m
        out ^= ((t << d) | (t >> (32 - d))) & 0xFFFFFFFF
    return out


def _pack_grouped(codes, sf, gate_up):
    """Pack one expert's codes [R, 2048] and E4M3 scales [R, 256] into [R / 16, 36864] uint8 units."""
    rows = codes.shape[0]
    units = rows // 16
    dev = codes.device
    if gate_up:
        u = torch.arange(units, device=dev)[:, None] * 8 + torch.arange(8, device=dev)
        order = torch.stack([u, rows // 2 + u], 1).reshape(-1)
    else:
        order = torch.arange(rows, device=dev)
    c = codes[order]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(
        units, 2, 8, 16, 4, 4, 4, 4
    )  # u h g ks b t s j
    nib = (
        nib.permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(-1, 8).to(torch.int64)
    )  # [u ks b g t s], (h j)
    word = torch.zeros(nib.shape[0], dtype=torch.int64, device=dev)
    for el, bits in enumerate(_word_bit_positions()):
        for i, b in enumerate(bits):
            word |= ((nib[:, el] >> i) & 1) << b
    word = _recode(word).to(torch.int32).view(torch.uint8).reshape(units, 16, 2048)
    s = sf.view(torch.uint8)[order].reshape(units, 2, 8, 16, 4, 4)  # u h g ks b t
    s = s.permute(0, 3, 2, 5, 4, 1).reshape(units, 16, 256)  # u ks g t b h
    return torch.cat((word, s), 2).reshape(units, 36864)


@triton.jit
def _lean_tickets(
    c,
    itab_ptr,
    pid,
    G,
    E: tl.constexpr,
    TB: tl.constexpr,
    CAP: tl.constexpr,
    NP=1,
    PW: tl.constexpr = 1,
):
    ex = tl.arange(0, E)
    nt = (c + CAP - 1) // CAP
    nw = (c + CAP - 1 - 8) // CAP
    incl = tl.cumsum(nt, 0)
    wincl = tl.cumsum(nw, 0)
    cincl = tl.cumsum(c, 0)
    T = tl.sum(nt, axis=0)
    W = tl.sum(nw, axis=0)
    tk = pid * TB + tl.arange(0, TB)
    glu = tk < T * 64
    w = tl.where(glu, tk, tk - T * 64)
    st = tl.where(glu, w >> 6, w >> 5)
    rb = tl.where(glu, w & 63, w & 31)
    wide = st < W
    q = tl.where(wide, st, st - W)
    e = tl.sum(
        (
            tl.where(wide[:, None], wincl[None, :], (incl - wincl)[None, :])
            <= q[:, None]
        ).to(tl.int32),
        axis=1,
    )
    oh = ex[None, :] == e[:, None]
    ts = tl.sum(tl.where(oh, (incl - nt)[None, :], 0), axis=1)
    tile = tl.where(
        wide,
        ts + q - tl.sum(tl.where(oh, (wincl - nw)[None, :], 0), axis=1),
        tl.sum(tl.where(oh, incl[None, :], 0), axis=1) - 1,
    )
    j0 = (tile - ts) * CAP
    cn = tl.minimum(tl.sum(tl.where(oh, c[None, :], 0), axis=1) - j0, CAP)
    r0 = tl.sum(tl.where(oh, (cincl - c)[None, :], 0), axis=1) + j0
    m = tk < G
    tl.store(
        itab_ptr + tk * 4, tl.where(st < T, (glu.to(tl.int32) << 16) | e, -1), mask=m
    )
    tl.store(itab_ptr + tk * 4 + 1, tile, mask=m)
    tl.store(itab_ptr + tk * 4 + 2, (rb << 8) | cn, mask=m)
    tl.store(itab_ptr + tk * 4 + 3, (j0 << 16) | r0, mask=m)
    tk2 = pid + NP * tl.arange(0, PW)
    glu2 = tk2 < T * 64
    w2 = tl.where(glu2, tk2, tk2 - T * 64)
    st2 = tl.where(glu2, w2 >> 6, w2 >> 5)
    wide2 = st2 < W
    q2 = tl.where(wide2, st2, st2 - W)
    e2 = tl.sum(
        (
            tl.where(wide2[:, None], wincl[None, :], (incl - wincl)[None, :])
            <= q2[:, None]
        ).to(tl.int32),
        axis=1,
    )
    return (
        tl.where(st2 < T, (glu2.to(tl.int32) << 16) | e2, -1),
        tl.where(glu2, w2 & 63, w2 & 31),
        tk2,
        cincl,
    )


@triton.jit
def _l2_prefetch(w13_ptr, w2_ptr, xe, rb, tk, FW, PW: tl.constexpr, slot):
    glu = (xe >> 16) == 1
    off = ((xe & 0xFFFF) * tl.where(glu, 64, 32) + rb).to(tl.int64) * 294912
    a = tl.where(glu, w13_ptr + off, w2_ptr + off)
    ok = ((xe >= 0) & (tk < FW)).to(tl.int32)
    tl.inline_asm_elementwise(
        _PL2_ASM, "=r,l,r,r", [a, ok, slot], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _counts(
    ids_ptr, sub_ptr, P, PS: tl.constexpr, E: tl.constexpr, LO: tl.constexpr = 0
):
    s = tl.program_id(0)
    j = s * PS + tl.arange(0, PS)
    ids = tl.load(ids_ptr + j, mask=j < P, other=-1) - LO
    ex = tl.arange(0, E)
    hb = tl.histogram(tl.where((ids >= 0) & (ids < E), ids, E), 2 * E)
    tl.store(sub_ptr + s * E + ex, tl.gather(hb, ex, axis=0))


@triton.jit
def _prep(
    ids_ptr,
    cnt_ptr,
    lists_ptr,
    x_ptr,
    xg_ptr,
    sync_ptr,
    itab_ptr,
    P,
    G,
    w13_ptr,
    w2_ptr,
    FW,
    pw_ptr,
    pre_eps,
    E: tl.constexpr,
    PB: tl.constexpr,
    K: tl.constexpr,
    TB: tl.constexpr,
    CAP: tl.constexpr,
    PW: tl.constexpr,
    LO: tl.constexpr = 0,
    NORM: tl.constexpr = 1,
    sub_ptr=None,
    SUB: tl.constexpr = 0,
    NS: tl.constexpr = 1,
    NZ: tl.constexpr = 128,
):
    tl.extra.cuda.gdc_wait()
    m = tl.program_id(0)
    if SUB > 0:
        b0 = (m // SUB) * SUB * 8
        j = b0 + tl.arange(0, PB)
        ids = tl.load(ids_ptr + j, mask=j < tl.minimum(P, b0 + SUB * 8), other=-1) - LO
    else:
        j = tl.arange(0, PB)
        ids = tl.load(ids_ptr + j, mask=j < P, other=-1) - LO
    sv = tl.arange(0, 8)
    ev = tl.load(ids_ptr + m * 8 + sv, mask=m * 8 + sv < P, other=-1) - LO
    local = (ids >= 0) & (ids < E)
    if m == 0:
        o = tl.arange(0, NZ)
        tl.store(sync_ptr + o, tl.zeros([NZ], dtype=tl.int32), mask=o > 0)
    q = tl.arange(0, K)
    r = q % 16
    src = (
        (q // 64) * 64
        + ((r % 8) // 2) * 16
        + ((q // 16) % 4) * 4
        + (r % 2)
        + 2 * (r // 8)
    )
    xr = x_ptr + m.to(tl.int64) * K
    row = tl.load(xr + src, mask=m * 8 < P, other=0.0)
    # The pre-expert norm is F.rms_norm's BF16 value from torch's FP32 operations in its order.
    if NORM:
        t = tl.arange(0, 128)
        ss = tl.zeros([128], dtype=tl.float32)
        for k in tl.static_range(K // 512):
            for ii in tl.static_range(4):
                v = tl.load(xr + (k * 128 + t) * 4 + ii, mask=m * 8 < P, other=0.0)
                v = v.to(tl.float32)
                ss = ss + v * v
        for h in tl.static_range(5):
            ss = tl.sum(tl.reshape(ss, [4, 2, 16 >> h]), axis=1)
        ss = tl.sum(tl.sum(tl.reshape(ss, [2, 2]), axis=0), axis=0)
        rstd = tl.rsqrt(tl.math.div_rn(ss, K * 1.0) + pre_eps)
        g = tl.load(pw_ptr + src).to(tl.float32)
        row = (g * (rstd * row.to(tl.float32))).to(tl.bfloat16)
    ex = tl.arange(0, E)
    hb = tl.histogram(tl.where(local, ids + tl.where(j < m * 8, E, 0), 2 * E), 4 * E)
    pre = tl.gather(hb, ex + E, axis=0)
    c = tl.gather(hb, ex, axis=0) + pre
    if SUB > 0:
        sb = tl.arange(0, NS)[:, None]
        cs = tl.load(
            sub_ptr + sb * E + ex[None, :], mask=sb * SUB < tl.num_programs(0), other=0
        )
        pre += tl.sum(tl.where(sb < m // SUB, cs, 0), axis=0)
        c = tl.sum(cs, axis=0)
    xe, rb, tk, cincl = _lean_tickets(
        c, itab_ptr, m, G, E, TB, CAP, tl.num_programs(0), PW
    )
    _l2_prefetch(w13_ptr, w2_ptr, xe, rb, tk, FW, PW, tl.arange(0, PW))
    tl.store(cnt_ptr + ex, c, mask=ex % tl.num_programs(0) == m)
    lv = (ev >= 0) & (ev < E)
    ec = tl.where(lv, ev, 0)
    pos = tl.gather(pre, ec, axis=0) + tl.sum(
        ((ev[None, :] == ev[:, None]) & (sv[None, :] < sv[:, None])).to(tl.int32),
        axis=1,
    )
    rw = tl.gather(cincl - c, ec, axis=0) + pos
    tl.store(lists_ptr + ev * P + pos, m * 8 + sv, mask=lv)
    tl.store(
        xg_ptr + rw.to(tl.int64)[:, None] * K + q[None, :],
        tl.broadcast_to(row[None, :], (8, K)),
        mask=lv[:, None],
    )


@triton.jit
def _route(acc, x, w, nw, eps, H: tl.constexpr):
    """One route of stock's fused_post_expert_norm_weighted_sum (weight first), in its expression order."""
    y = x.to(tl.float32) * nw
    y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
    return acc + y * w


@triton.jit
def _combine(
    y_ptr,
    rrow_ptr,
    ids_ptr,
    wt_ptr,
    nw_ptr,
    out_ptr,
    eps,
    E: tl.constexpr,
    H: tl.constexpr,
    LO: tl.constexpr = 0,
    RROW: tl.constexpr = False,
    peers_ptr=None,
    counter_ptr=None,
    R: tl.constexpr = -1,
    W: tl.constexpr = 8,
    S: tl.constexpr = 0,
):
    """Stock's finalize over this rank's live slots in slot order, rounded once."""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    nw = tl.load(nw_ptr + cols).to(tl.float32)
    lv, ws, rows, ys = (), (), (), ()
    for k in tl.static_range(8):
        e = tl.load(ids_ptr + t * 8 + k) - LO
        lv = lv + ((e >= 0) & (e < E),)
        ws = ws + (tl.load(wt_ptr + t * 8 + k),)
        rows = rows + (
            tl.load(rrow_ptr + t * 8 + k, mask=lv[k], other=0) if RROW else t * 8 + k,
        )
    tl.extra.cuda.gdc_wait()
    acc = tl.zeros([H], dtype=tl.float32)
    if RROW:
        for k in tl.static_range(8):
            if lv[k]:
                x = tl.load(y_ptr + rows[k].to(tl.int64) * H + cols)
                acc = _route(acc, x, ws[k], nw, eps, H)
    else:
        for k in tl.static_range(8):
            ys = ys + (
                tl.load(y_ptr + rows[k].to(tl.int64) * H + cols, mask=lv[k], other=0.0),
            )
        for k in tl.static_range(8):
            if lv[k]:
                acc = _route(acc, ys[k], ws[k], nw, eps, H)
    y = acc.to(tl.bfloat16)
    tl.store(out_ptr + t * H + cols, y)
    if R >= 0:
        lo, hi = tl.split(tl.reshape(y.to(tl.int16, bitcast=True), (H // 2, 2)))
        w = (hi.to(tl.int32) << 16) | (lo.to(tl.int32) & 0xFFFF)
        w = tl.where(w == 0x7F817F81, 0x7FFF7FFF, tl.where(w == 0, 0x7F817F81, w))
        # word g is in 16-byte vector g // 4, owned by rank vector // chunk
        g = t * (H // 2) + tl.arange(0, H // 2)
        chunk = (tl.num_programs(0) * (H // 8) + W - 1) // W
        o = g // (4 * chunk)
        at = (
            tl.load(peers_ptr + o)
            + (R + (tl.load(counter_ptr).to(tl.int64) & 1) * W) * S
        )
        at += (g - o * 4 * chunk) * 4
        tl.store(at.to(tl.pointer_type(tl.int32)), w, mask=o != R)


@triton.jit
def _heavy_count_scan(
    ids_ptr,
    pre_ptr,
    tab_ptr,
    agg_ptr,
    hep_ptr,
    hsync_ptr,
    sync_ptr,
    skip_ptr,
    smap_ptr,
    idm_ptr,
    gcnt_ptr,
    P,
    NB,
    E: tl.constexpr,
    RB: tl.constexpr,
    CH: tl.constexpr,
    NP: tl.constexpr,
    NS: tl.constexpr,
    TAIL: tl.constexpr,
    SKIP: tl.constexpr,
    NE: tl.constexpr,
    REMAP: tl.constexpr,
    GCOUNT: tl.constexpr,
    LO: tl.constexpr = 0,
):
    """Prefix-sum the routes of each local slot over blocks, in a ticketed multi-program scan.

    Every output is an int32 sum of the same terms as a one-program scan's.
    """
    p = tl.atomic_add(hep_ptr + 1, 1)
    ex = tl.arange(0, E)
    rr = tl.arange(0, CH)
    ep = tl.load(hep_ptr).to(tl.int64) + 1
    j = tl.arange(0, CH * RB)
    g = p * CH * RB + j
    v = tl.load(ids_ptr + g, mask=g < P, other=-1)
    if REMAP:
        ok = (v >= 0) & (v < NE)
        v = tl.load(smap_ptr + tl.where(ok, v, 0), mask=ok, other=-1)
        tl.store(idm_ptr + g, v, mask=g < P)
    if GCOUNT:
        hg = tl.histogram(v, NE, mask=(v >= 0) & (v < NE))
        tl.atomic_add(gcnt_ptr + tl.arange(0, NE), hg, sem="relaxed")
    v -= LO
    # one histogram of (block, expert) before the wait; per-block histograms after it dropped counts
    h = tl.reshape(
        tl.histogram((j // RB) * E + v, CH * E, mask=(v >= 0) & (v < E)), [CH, E]
    )
    own = tl.sum(h, axis=0)
    tl.store(agg_ptr + p * E + ex, (ep << 32) | own.to(tl.int64), cache_modifier=".cg")
    q = agg_ptr + tl.arange(0, NP)[:, None] * E + ex[None, :]
    before = (tl.arange(0, NP) < p)[:, None]
    # The loop carries only the pending count and loads the words once after it, so no stale word is summed.
    pend = 1
    while pend > 0:
        tag = tl.load(q, mask=before, other=ep << 32, volatile=True) >> 32
        pend = tl.sum(tl.where(tag == ep, 0, 1))
    word = tl.load(q, mask=before, other=ep << 32, volatile=True)
    run = tl.sum(tl.where(before, (word & 0xFFFFFFFF).to(tl.int32), 0), axis=0)
    if SKIP:
        run -= tl.load(skip_ptr + ex, mask=ex < SKIP, other=0)
    bb = p * CH + rr
    tl.store(
        pre_ptr + bb[:, None] * E + ex[None, :],
        tl.cumsum(h, 0) - h + run[None, :],
        mask=(bb < NB)[:, None],
    )
    if p == tl.num_programs(0) - 1:
        c = run + own
        cr = c - tl.minimum(c, ((c + 255 - TAIL) // 256) * 256)
        tl.store(tab_ptr + ex, c)
        tl.store(tab_ptr + E + ex, tl.cumsum(c, 0) - c)
        tl.store(tab_ptr + 2 * E + ex, cr)
        tl.store(tab_ptr + 3 * E + ex, tl.cumsum(cr, 0) - cr)
        tl.store(hsync_ptr + tl.arange(0, NS), tl.zeros([NS], dtype=tl.int32))
        o = tl.arange(0, 2 * E)
        tl.store(sync_ptr + o, tl.zeros([2 * E], dtype=tl.int32), mask=o > 0)
        tl.store(hep_ptr, ep.to(tl.int32))
        tl.store(hep_ptr + 1, 0)


@triton.jit
def _migration_plan(
    gcnt_ptr,
    tab_ptr,
    gplan_ptr,
    run_ptr,
    smap_ptr,
    sexp_ptr,
    skip_ptr,
    me,
    NE: tl.constexpr,
    R: tl.constexpr,
    E: tl.constexpr,
    SLOTS: tl.constexpr,
    SP: tl.constexpr,
    ROWS: tl.constexpr,
    PULL: tl.constexpr,
    MOVES: tl.constexpr,
    SPLIT: tl.constexpr,
    TAKEN,
):
    ev = tl.arange(0, NE)
    rv = tl.arange(0, R)
    c = tl.load(gcnt_ptr + ev)
    # the next call's _heavy_count_scan adds its counts to zeros
    tl.store(gcnt_ptr + ev, c * 0)
    own = ev // E
    load = tl.sum(tl.where(own[None, :] == rv[:, None], c[None, :], 0), axis=1)
    recv = tl.full([NE], -1, tl.int32)
    slot = tl.zeros([NE], tl.int32)
    off = tl.zeros([NE], tl.int32)
    keep = tl.zeros([NE], tl.int32)
    taken = tl.zeros([R], tl.int32)
    r_in = tl.zeros([R], tl.int32)
    r_out = tl.zeros([R], tl.int32)
    cost = (c * TAKEN) // 64 + PULL
    left = MOVES
    while left > 0:
        cur = tl.max(load, 0)
        d = tl.argmax(load, 0)
        q = tl.argmin(load, 0)
        isd = rv == d
        isq = rv == q
        other = tl.max(tl.where(isd | isq, 0, load), 0)
        ld = tl.sum(tl.where(isd, load, 0))
        lq = tl.sum(tl.where(isq, load, 0))
        nq = tl.sum(tl.where(isq, taken, 0))
        iq = tl.sum(tl.where(isq, r_in, 0))
        od = tl.sum(tl.where(isd, r_out, 0))
        if SPLIT:
            size = tl.where((own == d) & (recv < 0) & (nq < SLOTS), c, 0)
            ce = tl.max(size, 0)
            e = tl.argmax(size, 0)
            want = tl.minimum(((ld - lq - PULL) * 64) // (64 + TAKEN), ROWS - iq)
            kp = tl.minimum(((tl.maximum(ce - want, 0) + 255) // 256) * 256, ce)
            x = ce - kp
            best = tl.maximum(tl.maximum(other, ld - x), lq + (x * TAKEN) // 64 + PULL)
            go = (x > 0) & (best < cur)
        else:
            ok = (
                (own == d)
                & (recv < 0)
                & (c > 0)
                & (nq < SLOTS)
                & (iq + c <= ROWS)
                & (od + c <= ROWS)
            )
            new = tl.where(
                ok, tl.maximum(tl.maximum(other, ld - c), lq + cost), 2147483647
            )
            best = tl.min(new, 0)
            e = tl.argmin(new, 0)
            go = best < cur
            x = tl.sum(tl.where(ev == e, c, 0))
            kp = 0
        hit = (ev == e) & go
        recv = tl.where(hit, q, recv)
        slot = tl.where(hit, nq, slot)
        off = tl.where(hit, od, off)
        keep = tl.where(hit, kp, keep)
        load = (
            load
            - tl.where(isd & go, x, 0)
            + tl.where(isq & go, (x * TAKEN) // 64 + PULL, 0)
        )
        taken += tl.where(isq & go, 1, 0)
        r_in += tl.where(isq & go, x, 0)
        r_out += tl.where(isd & go, x, 0)
        left = tl.where(go, left - 1, 0)
    tl.store(gplan_ptr + ev, recv)
    tl.store(gplan_ptr + NE + ev, slot)
    tl.store(gplan_ptr + 2 * NE + ev, off)
    ex = tl.arange(0, E)
    mine = tl.sum(
        tl.where(ev[None, :] == me * E + ex[:, None], recv[None, :] + 1, 0), axis=1
    )
    kept = tl.sum(
        tl.where(ev[None, :] == me * E + ex[:, None], keep[None, :], 0), axis=1
    )
    tl.store(run_ptr + ex, tl.where(mine > 0, kept, tl.load(tab_ptr + ex)))
    tl.store(run_ptr + E + ex, tl.where(mine > 0, 0, tl.load(tab_ptr + 2 * E + ex)))
    tl.store(smap_ptr + ev, tl.where(recv == me, slot, -1))
    sv = tl.arange(0, SP)
    sk = tl.sum(
        tl.where(
            (recv[None, :] == me) & (slot[None, :] == sv[:, None]), keep[None, :], 0
        ),
        axis=1,
    )
    tl.store(skip_ptr + sv, sk, mask=sv < SLOTS)
    se = tl.sum(
        tl.where(
            (recv[None, :] == me) & (slot[None, :] == sv[:, None]), ev[None, :] + 1, 0
        ),
        axis=1,
    )
    tl.store(sexp_ptr + sv, se - 1, mask=sv < SLOTS)


@triton.jit
def _heavy_slabs(
    tab_ptr,
    r0_ptr,
    r1_ptr,
    out_ptr,
    S,
    E: tl.constexpr,
    NSL: tl.constexpr,
    W: tl.constexpr,
):
    ex = tl.arange(0, E)
    c = tl.load(tab_ptr + ex)
    cr = tl.load(tab_ptr + 2 * E + ex)
    r0 = tl.load(r0_ptr + ex)
    r1 = tl.load(r1_ptr + ex)
    sid = tl.zeros([E], dtype=tl.int32)
    k = 0
    fill = 0
    for e in tl.static_range(E):
        ce = tl.sum(tl.where(ex == e, c, 0), axis=0)
        k = tl.where(fill + ce > S, k + 1, k)
        fill = tl.where(fill + ce > S, 0, fill) + ce
        sid = tl.where(ex == e, k, sid)
    for j in tl.static_range(NSL):
        o = out_ptr + j * W
        ck = tl.where(sid == j, c, 0)
        crk = tl.where(sid == j, cr, 0)
        tl.store(o + ex, ck)
        tl.store(o + E + ex, tl.cumsum(ck, 0) - ck)
        tl.store(o + 2 * E + ex, crk)
        tl.store(o + 3 * E + ex, tl.cumsum(crk, 0) - crk)
        tl.store(o + 4 * E + ex, tl.where(sid == j, r0, 0))
        tl.store(o + 5 * E + ex, tl.where(sid == j, r1, 0))
        z = tl.arange(0, W)
        tl.store(o + z, tl.zeros([W], dtype=tl.int32), mask=z >= 6 * E)


@triton.jit
def _heavy_gather(
    ids_ptr,
    pre_ptr,
    tab_ptr,
    rrow_ptr,
    lists_ptr,
    x_ptr,
    xy_ptr,
    xt_ptr,
    pw_ptr,
    pre_eps,
    dst_ptr,
    shard,
    row0,
    E: tl.constexpr,
    HB: tl.constexpr,
    K: tl.constexpr,
    TAIL: tl.constexpr,
    NORM: tl.constexpr,
    PUSH: tl.constexpr,
    LO: tl.constexpr = 0,
):
    m = tl.program_id(0)
    sv = tl.arange(0, 8)
    ev = tl.load(ids_ptr + m * 8 + sv) - LO
    lv = (ev >= 0) & (ev < E)
    lv = lv & (tl.load(tab_ptr + tl.where(lv, ev, 0)) > 0)
    if tl.sum(lv.to(tl.int32), axis=0) == 0:
        return
    b = m // HB
    j = b * HB * 8 + tl.arange(0, HB * 8)
    ids = tl.load(ids_ptr + j, mask=j < m * 8, other=-1) - LO
    xr = x_ptr + m.to(tl.int64) * K
    if NORM:
        n, xo, to = K, xy_ptr, xt_ptr
        q = tl.arange(0, K)
        r = q % 16
        src = (
            (q // 64) * 64
            + ((r % 8) // 2) * 16
            + ((q // 16) % 4) * 4
            + (r % 2)
            + 2 * (r // 8)
        )
        row = tl.load(xr + src)
        t = tl.arange(0, 128)
        ss = tl.zeros([128], dtype=tl.float32)
        for k in tl.static_range(K // 512):
            for ii in tl.static_range(4):
                v = tl.load(xr + (k * 128 + t) * 4 + ii).to(tl.float32)
                ss = ss + v * v
        for h in tl.static_range(5):
            ss = tl.sum(tl.reshape(ss, [4, 2, 16 >> h]), axis=1)
        ss = tl.sum(tl.sum(tl.reshape(ss, [2, 2]), axis=0), axis=0)
        rstd = tl.rsqrt(tl.math.div_rn(ss, K * 1.0) + pre_eps)
        row = (tl.load(pw_ptr + src).to(tl.float32) * (rstd * row.to(tl.float32))).to(
            tl.bfloat16
        )
    else:
        n = K // 4
        xo = xy_ptr.to(tl.pointer_type(tl.int64))
        to = xt_ptr.to(tl.pointer_type(tl.int64))
        q = tl.arange(0, K // 4)
        x4 = xr.to(tl.pointer_type(tl.int32)) + (
            (q // 16) * 32 + (q % 2) * 16 + ((q // 4) % 4) * 2 + (q % 4) // 2
        )
        row = (tl.load(x4 + 8).to(tl.int64) << 32) | (
            tl.load(x4).to(tl.int64) & 0xFFFFFFFF
        )
    ec = tl.where(lv, ev, 0)
    pos = (
        tl.load(pre_ptr + b * E + ec)
        + tl.sum((ids[None, :] == ev[:, None]).to(tl.int32), axis=1)
        + tl.sum(
            ((ev[None, :] == ev[:, None]) & (sv[None, :] < sv[:, None])).to(tl.int32),
            axis=1,
        )
    )
    lv = lv & (pos >= 0)
    rw = tl.load(tab_ptr + E + ec) + pos
    tp = pos - (tl.load(tab_ptr + ec) - tl.load(tab_ptr + 2 * E + ec))
    tail = lv & (tp >= 0)
    rt = tl.load(tab_ptr + 3 * E + ec) + tp
    tl.store(rrow_ptr + m * 8 + sv, rw, mask=lv)
    if PUSH:
        owner = (m + row0) // shard
        tl.store(
            dst_ptr + rw, (owner << 24) | ((m + row0 - owner * shard) * 8 + sv), mask=lv
        )
    tl.store(lists_ptr + ec * TAIL + tp, rw, mask=tail)
    for g in tl.static_range(8):
        hit = sv == g
        if tl.sum((hit & lv).to(tl.int32), axis=0) > 0:
            off = (
                tl.sum(tl.where(hit, tl.where(tail, rt, rw), 0), axis=0).to(tl.int64)
                * n
            )
            if tl.sum((hit & tail).to(tl.int32), axis=0) > 0:
                tl.store(to + off + q, row)
            else:
                tl.store(xo + off + q, row)


def _positive_normal(sf):
    b = sf.view(torch.uint8)
    return bool(((b & 0x80 == 0) & (b & 0x78 != 0) & (b != 0x7F)).all())


def _step_major(packed):
    return packed.view(-1, 8, 16, 2304).permute(0, 2, 1, 3).reshape(-1, 36864)


def _table(layer):
    from sglang.srt.runtime_context import get_parallel

    table = torch.tensor(
        [
            int(
                not (
                    _positive_normal(layer.gate_up_proj_weight_scale.data)
                    and _positive_normal(layer.down_proj_weight_scale.data)
                )
            )
        ]
    )
    group = get_parallel().moe_ep_group
    if group.world_size > 1:
        torch.distributed.all_reduce(
            table, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
        )
    return bool(table.item())


def _unserved(layer):
    w13, w2 = layer.gate_up_proj, layer.down_proj
    if envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        return "deterministic inference"
    if not w13.is_cuda or torch.cuda.get_device_capability(w13.device) != (9, 0):
        return "not an SM 9.0 GPU"
    if layer.top_k != TOP_K:
        return f"top-{layer.top_k} routing"
    if layer.params_dtype != torch.bfloat16:
        return f"{layer.params_dtype} activations"
    shapes = (tuple(w13.shape), tuple(w2.shape))
    if shapes != ((LOCAL_COUNT, 8192, 2048), (LOCAL_COUNT, 4096, 2048)):
        return f"expert weights {shapes[0]} and {shapes[1]}"
    if _table(layer):
        return "a scale byte that is not a positive normal"
    agreed = _agreed_builds()
    if not _available():
        return "the kernels failed to build"
    if not agreed:
        return "the kernels failed to build on another EP rank"
    return None


@cache_once
def _agreed_builds():
    from sglang.srt.runtime_context import get_parallel

    built = torch.tensor([int(_available())])
    group = get_parallel().moe_ep_group
    if group.world_size > 1:
        torch.distributed.all_reduce(
            built, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
        )
    return bool(built[0])


_PATHS = set()


def supports(layer):
    why = _unserved(layer)
    if why not in _PATHS:
        _PATHS.add(why)
        if why is None:
            source = (KERNEL_PATH / "csrc" / _HEADER).read_bytes()
            logger.info(
                f"Routed experts on the moe_w4a16 kernels, source sha256 {hashlib.sha256(source).hexdigest()[:12]}"
            )
        else:
            logger.info(f"Routed experts on the Marlin kernels: {why}")
    return why is None


@torch.no_grad()
def prepare(layer, plan_tokens):
    w13, s13 = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, s2 = layer.down_proj.data, layer.down_proj_weight_scale.data
    E = w13.shape[0]
    device = w13.device
    gw13 = torch.empty((E, 512, 36864), dtype=torch.uint8, device=device)
    gw2 = torch.empty((E, 256, 36864), dtype=torch.uint8, device=device)
    for e in range(E):
        gw13[e] = _step_major(_pack_grouped(w13[e], s13[e], True))
        gw2[e] = _step_major(_pack_grouped(w2[e], s2[e], False))
    state = {
        "skinny": _scratch(device, plan_tokens)["sms"] >= SKINNY_GRID,
        "ext": _module(),
        "scratch": _scratch(device, plan_tokens),
        "gw13": gw13,
        "gw2": gw2,
        "lo": layer.local_expert_offset,
        "gs13": layer.gate_up_proj_weight_scale_2.data[:, 0].float().contiguous(),
        "gs2": layer.down_proj_weight_scale_2.data.float().contiguous(),
    }
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group
    from sglang.srt.environ import envs

    # In an SP chunk on 8 ranks the grids send each route's output row to its token's owner.
    if group.world_size == 8 and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get():
        state["push"] = _owner_push(device, group, state["scratch"]["plan"])
    if _migrates(group, gw13.data_ptr()):
        state["migr"] = _migr(device, group, gw13, gw2, w2.shape[1])
        state["peers"] = _peers(
            [
                gw13.data_ptr(),
                gw2.data_ptr(),
                state["gs13"].data_ptr(),
                state["gs2"].data_ptr(),
            ],
            group,
        )
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported while the moe_w4a16 experts migrate between ranks: the other "
            "ranks keep this layer's weight addresses."
        )
    gs = layer.gate_up_proj_weight_scale_2.data
    if gs.dim() == 2 and gs.shape[1] >= 2 and not torch.allclose(gs[:, 0], gs[:, 1]):
        logger.warning(
            "w1_weight_scale_2 must match w3_weight_scale_2. Accuracy may be affected."
        )
    path = "skinny kernels" if state["skinny"] else "lean grid"
    if path not in _PATHS:
        _PATHS.add(path)
        logger.info(f"moe_w4a16 steps of at most {SKINNY_MAX_M} tokens on the {path}")
    torch.cuda.synchronize(device)
    return state


def _grouped(state, x, ids, wt, nw, eps, pw, pre_eps, out, sent=None):
    m, hdim = x.shape
    sc = state["scratch"]
    E = LOCAL_COUNT
    p = m * TOP_K
    lean = m <= LEAN_MAX_M
    cap = LEAN_WIDE_CAP if lean and m >= LEAN_WIDE_M else LEAN_CAP
    maxt = min(p, -(-p // cap) + E) if lean else min(p, -(-p // GTC) + E)
    g = 96 * maxt if lean else 0
    lists, xg = sc["lists"][: E * p], sc["xg"][:p]
    programs = max(m, sc["sms"])
    sub = SLICE_M if m > SLICE_M else 0
    sync = sc["gsync"] if sub else sc["sync"]
    if sub:
        _counts[(-(-m // sub),)](
            ids, sc["sub"], p, PS=sub * TOP_K, E=E, LO=state["lo"], num_warps=8
        )
    _prep[(programs,)](
        ids,
        sc["cnt"],
        lists,
        x,
        xg,
        sync,
        sc["itab"],
        p,
        g,
        state["gw13"],
        state["gw2"],
        sc["pl2fw"] if lean else 0,
        x if pw is None else pw,
        0.0 if pw is None else pre_eps,
        E=E,
        PB=triton.next_power_of_2(sub * TOP_K if sub else p),
        K=hdim,
        TB=triton.next_power_of_2(max(1, -(-g // programs))),
        CAP=cap,
        PW=triton.next_power_of_2(-(-sc["pl2fw"] // programs)),
        LO=state["lo"],
        NORM=0 if pw is None else 1,
        sub_ptr=sc["sub"],
        SUB=sub,
        NS=SLICE_G // SLICE_M,
        NZ=sync.numel() if sub else 128,
        num_warps=8 if m > PREP_WIDE_M else 4,
    )
    y = sc["y16"][:p]
    (state["ext"] if cap == LEAN_CAP else _module(cap)).grouped(
        state["gw13"],
        state["gw2"],
        state["gs13"],
        state["gs2"],
        sc["cnt"],
        sc["cnt"],
        lists,
        xg,
        sc["inter"][:p],
        y,
        sync,
        sc["itab"],
        p,
        maxt,
        lean,
        sc["nodst"],
        sc["nopeers"],
    )
    _combine[(m,)](
        y,
        ids,
        ids,
        wt,
        nw,
        out,
        eps,
        E=E,
        H=hdim,
        LO=state["lo"],
        **(sent or {}),
        num_warps=8,
        launch_pdl=True,
    )


@triton.jit
def _owner_combine(
    recv_ptr,
    ids_ptr,
    wt_ptr,
    nw_ptr,
    out_ptr,
    eps,
    OFF,
    NE: tl.constexpr,
    H: tl.constexpr,
):
    """An owned token's 8 route rows summed in slot order in FP32 and rounded once."""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    b = (OFF + t) * 8
    nw = tl.load(nw_ptr + cols).to(tl.float32)
    lv, ws, ys = (), (), ()
    for k in tl.static_range(8):
        e = tl.load(ids_ptr + b + k)
        lv = lv + ((e >= 0) & (e < NE),)
        ws = ws + (tl.load(wt_ptr + b + k),)
        ys = ys + (
            tl.load(
                recv_ptr + (t * 8 + k).to(tl.int64) * H + cols, mask=lv[k], other=0.0
            ),
        )
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):
        if lv[k]:
            acc = _route(acc, ys[k], ws[k], nw, eps, H)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


def _heavy_plan(state, ids, lo, m, skip=None, count=False, idm=None):
    sc = state["scratch"]
    mg = {"smap": ids, "gcnt": ids, "ne": 2}
    if count or idm is not None:
        mg = state["migr"]
    E = LOCAL_COUNT
    nb = -(-m // HEAVY_BLOCK)
    plan = torch.empty((nb + 4) * E, dtype=torch.int32, device=ids.device)
    pre, tab = plan[: nb * E], plan[nb * E :]
    # 4 to 32 blocks a program, about 64 programs
    ch = min(32, max(4, triton.next_power_of_2(-(-nb // 64))))
    nprog = -(-nb // ch)
    _heavy_count_scan[(nprog,)](
        ids,
        pre,
        tab,
        sc["hagg"],
        sc["hep"],
        sc["hsync"],
        sc["sync"],
        ids if skip is None else skip,
        mg["smap"],
        ids if idm is None else idm,
        mg["gcnt"],
        m * TOP_K,
        nb,
        E=E,
        RB=HEAVY_BLOCK * TOP_K,
        CH=ch,
        NP=triton.next_power_of_2(nprog),
        NS=sc["hsync"].numel(),
        TAIL=HEAVY_TAIL,
        SKIP=0 if skip is None else skip.numel(),
        NE=mg["ne"],
        REMAP=idm is not None,
        GCOUNT=count,
        LO=lo,
        num_warps=8,
    )
    rrow = torch.empty(m * TOP_K, dtype=torch.int32, device=ids.device)
    return tab, pre, rrow, (tab[:E], tab[2 * E : 3 * E])


def _heavy_grids(
    state,
    x,
    ids,
    lo,
    pw,
    pre_eps,
    tab,
    pre,
    rrow,
    xy,
    inter,
    w,
    run,
    push=None,
    own=None,
    sy=None,
):
    sc = state["scratch"]
    hsync, gsync = sy or (sc["hsync"], sc["sync"])
    E = LOCAL_COUNT
    m, hdim = x.shape
    shard, row0 = own if own else (0 if push is None else m // push["world"], 0)
    lists, xt, it = (
        sc["lists"][: E * HEAVY_TAIL],
        sc["xg"][: E * HEAVY_TAIL],
        sc["inter"][: E * HEAVY_TAIL],
    )
    _heavy_gather[(m,)](
        ids,
        pre,
        tab,
        rrow,
        lists,
        x,
        xy,
        xt,
        x if pw is None else pw,
        0.0 if pw is None else pre_eps,
        rrow if push is None else push["dst"],
        shard,
        row0,
        E=E,
        HB=HEAVY_BLOCK,
        K=hdim,
        TAIL=HEAVY_TAIL,
        NORM=0 if pw is None else 1,
        PUSH=0 if push is None else 1,
        LO=lo,
        num_warps=8 if pw is not None else HGATHER_COPY_WARPS,
    )
    state["ext"].heavy(
        *w,
        tab[:E],
        run[0],
        xy,
        inter,
        hsync,
        sc["sms"] - GATHER_CTAS if own else sc["sms"],
        sc["nodst"] if push is None else push["dst"],
        sc["nopeers"] if push is None else push["peers"],
    )
    state["ext"].grouped(
        *w,
        tab[2 * E : 3 * E],
        run[1],
        lists,
        xt,
        it,
        xy,
        gsync,
        sc["itab"],
        HEAVY_TAIL,
        E,
        False,
        sc["nodst"] if push is None else push["dst"],
        sc["nopeers"] if push is None else push["peers"],
    )


def _migrate(state, x, ids, pw, pre_eps, push=None):
    mg = state["migr"]
    m = x.shape[0]
    if push is None:
        _migration_pull(state)
    else:
        torch.cuda.current_stream().wait_stream(mg["side"])
    idm = torch.empty_like(ids)
    tab, pre, rrow, run = _heavy_plan(
        state, ids, 0, m, None if push is None else mg["skip"], idm=idm
    )
    xy, inter = mg["xym"], mg["inter_mig"]
    w = (mg["w13"], mg["w2"], mg["gs13"], mg["gs2"])
    _heavy_grids(state, x, idm, 0, pw, pre_eps, tab, pre, rrow, xy, inter, w, run, push)
    if push is None:
        _migrate_module().push(
            xy, tab, mg["sexp"], mg["gplan"], mg["peers"], mg["arr"], MIGR_CHUNKS
        )


def _migration_pull(state):
    mg = state["migr"]
    _migrate_module().pull(
        state["peers"], mg["sexp"], mg["w13"], mg["w2"], mg["gs13"], mg["gs2"]
    )


def _migration_runs(state, ids, tab, lo, taken, split, pull):
    mg = state["migr"]
    E = LOCAL_COUNT
    _migration_plan[(1,)](
        mg["gcnt"],
        tab,
        mg["gplan"],
        mg["run"],
        mg["smap"],
        mg["sexp"],
        mg["skip"],
        lo // E,
        NE=mg["ne"],
        R=mg["ne"] // E,
        E=E,
        SLOTS=mg["slots"],
        SP=triton.next_power_of_2(mg["slots"]),
        ROWS=mg["rows"],
        PULL=pull,
        MOVES=mg["moves"],
        SPLIT=split,
        TAKEN=taken,
        num_warps=4,
    )
    return mg["run"][:E], mg["run"][E:]


def _heavy(state, x, ids, wt, nw, eps, pw, pre_eps, out):
    m, hdim = x.shape
    E = LOCAL_COUNT
    p = m * TOP_K
    lo = state["lo"]
    # A call of SLICE_G rows or fewer does not migrate.
    migr = "migr" in state and m > SLICE_G
    tab, pre, rrow, run = _heavy_plan(state, ids, lo, m, count=migr)
    if migr:
        mg = state["migr"]
        run = _migration_runs(state, ids, tab, lo, 81, 0, mg["pull"])
    xy = torch.empty((p, hdim), dtype=torch.bfloat16, device=x.device)
    inter = torch.empty((p, hdim), dtype=torch.bfloat16, device=x.device)
    w = (state["gw13"], state["gw2"], state["gs13"], state["gs2"])
    _heavy_grids(state, x, ids, lo, pw, pre_eps, tab, pre, rrow, xy, inter, w, run)
    del inter
    if migr:
        _migrate(state, x, ids, pw, pre_eps)
        _migrate_module().land(
            xy, tab, mg["gplan"], mg["ret"], mg["arr"], mg["expv"], lo, MIGR_CHUNKS
        )
    _combine[(m,)](
        xy,
        rrow,
        ids,
        wt,
        nw,
        out,
        eps,
        E=E,
        H=hdim,
        LO=lo,
        RROW=True,
        num_warps=8,
        maxnreg=64,
        launch_pdl=True,
    )


def _skinny(state, x, ids, wt, nw, eps, pw, pre_eps, out, sent=None):
    m, hdim = x.shape
    sc = state["scratch"]
    state["ext"].skinny(
        x,
        ids,
        state["gw13"],
        state["gw2"],
        state["gs13"],
        state["gs2"],
        sc["inter"],
        sc["y32"],
        state["lo"],
        x if pw is None else pw,
        0.0 if pw is None else pre_eps,
        pw is not None,
    )
    _combine[(m,)](
        sc["y32"],
        ids,
        ids,
        wt,
        nw,
        out,
        eps,
        E=LOCAL_COUNT,
        H=hdim,
        LO=state["lo"],
        **(sent or {}),
        num_warps=8,
        launch_pdl=True,
    )


def _own_rows(state):
    return state["scratch"]["y16"].shape[0] // (2 * TOP_K)


def own_shard(state, x, ids, stream):
    """Run the local-expert routes of the first _own_rows tokens on stream."""
    shard = x.shape[0]
    m = min(shard, _own_rows(state))
    lo, push, sc = state["lo"], state["push"], state["scratch"]
    if "own shard" not in _PATHS:
        _PATHS.add("own shard")
        logger.info(
            "moe_w4a16 owner push: each rank's own shard runs beside the experts' input gather"
        )
    w = (state["gw13"], state["gw2"], state["gs13"], state["gs2"])
    p = m * TOP_K
    with torch.cuda.stream(stream):
        ids = ids[:m].to(torch.int32).contiguous()
        tab, pre, rrow, run = _heavy_plan(state, ids, lo, m)
        xy, inter = sc["y16"][:p], sc["y16"][p : 2 * p]
        own = (shard, push["rank"] * shard)
        _heavy_grids(
            state,
            x[:m],
            ids,
            lo,
            None,
            0.0,
            tab,
            pre,
            rrow,
            xy,
            inter,
            w,
            run,
            push,
            own,
        )


@triton.jit
def _skip(ids_ptr, out_ptr, shard, rows, P, E: tl.constexpr, RB: tl.constexpr):
    j = tl.program_id(0) * RB + tl.arange(0, RB)
    t = j // 8
    lo = (t // shard) * E
    ids = tl.load(ids_ptr + j, mask=j < P, other=-1)
    mine = (ids >= lo) & (ids < lo + E) & (t % shard < rows)
    tl.store(out_ptr + j, tl.where(mine, -1, ids), mask=j < P)


def _skip_own(ids, shard, rows):
    out = torch.empty_like(ids)
    p = ids.numel()
    _skip[(triton.cdiv(p, 2048),)](
        ids, out, shard, rows, p, E=LOCAL_COUNT, RB=2048, num_warps=4
    )
    return out


def _heavy_push(state, x, ids, wt, nw, eps, pw, pre_eps):
    m, hdim = x.shape
    E = LOCAL_COUNT
    lo, push = state["lo"], state["push"]
    shard = m // push["world"]
    routes = ids
    ids = _skip_own(ids, shard, _own_rows(state))
    tab, pre, rrow, run = _heavy_plan(state, ids, lo, m, count="migr" in state)
    # An expert holds at most m routes, so a closed slab of 4.5m holds over 3.5m and two slabs take all 8m routes.
    s = 9 * m // 2
    xy = torch.empty((s, hdim), dtype=torch.bfloat16, device=x.device)
    inter = torch.empty_like(xy)
    w = (state["gw13"], state["gw2"], state["gs13"], state["gs2"])
    if "migr" in state:
        run = _migration_runs(state, ids, tab, lo, 67, 1, 0)
        # The pull runs on its own stream and _migrate joins it; a captured graph records both edges.
        side = state["migr"]["side"]
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _migration_pull(state)
    ns = triton.next_power_of_2(1 + s // 256 + E)
    wd = triton.next_power_of_2(8 * E + ns)
    slabs = torch.empty((2, wd), dtype=torch.int32, device=x.device)
    _heavy_slabs[(1,)](tab, run[0], run[1], slabs, s, E=E, NSL=2, W=wd, num_warps=4)
    sp = dict(push, dst=torch.empty(s, dtype=torch.int32, device=x.device))
    for t in slabs:
        rk = (t[4 * E : 5 * E], t[5 * E : 6 * E])
        sy = (t[8 * E : 8 * E + ns], t[6 * E : 8 * E])
        _heavy_grids(
            state, x, ids, lo, pw, pre_eps, t, pre, rrow, xy, inter, w, rk, sp, sy=sy
        )
    del inter
    if "migr" in state:
        _migrate(state, x, ids, pw, pre_eps, push)
    # Every rank's grids store each route row to its owner before this barrier, so after it buf holds every route
    # of this rank's tokens; grouped_kernel waits on heavy_kernel at entry. A rank pushes the next layer's
    # rows only after that layer's expert gather, which waits for every owner's sum of this layer.
    push["handle"].barrier(channel=0)
    out = torch.empty((shard, hdim), dtype=torch.bfloat16, device=x.device)
    _owner_combine[(shard,)](
        push["buf"],
        routes,
        wt,
        nw,
        out,
        eps,
        push["rank"] * shard,
        NE=E * push["world"],
        H=hdim,
        num_warps=8,
    )
    return out


def owner_push(state, m):
    """Whether the owner push takes a sequence-parallel pass of m gathered rows."""
    return "push" in state and m % 512 == 0 and SLICE_G < m <= state["scratch"]["plan"]


def forward(
    state,
    x,
    topk_ids,
    topk_weights,
    norm_weight,
    eps,
    pre_weight,
    pre_eps,
    owner_sum=False,
    sent=None,
):
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    wt = topk_weights.to(torch.float32).contiguous()
    m = x.shape[0]
    nrm = (norm_weight, eps, pre_weight, pre_eps)
    if owner_sum:
        return _heavy_push(state, x, ids, wt, *nrm)
    out = torch.empty_like(x)
    if sent is not None:
        sent = _sent(sent)
    if 0 < m <= SKINNY_MAX_M and state["skinny"]:
        _skinny(state, x, ids, wt, *nrm, out, sent)
        return out
    if m < HEAVY_MIN_M:
        _grouped(state, x, ids, wt, *nrm, out, sent)
        return out
    plan = state["scratch"]["plan"]
    for s in range(0, m, plan):
        e = min(s + plan, m)
        _heavy(state, x[s:e], ids[s:e], wt[s:e], *nrm, out[s:e])
    return out


# Online expert balance. SP prompt passes count each layer's routes per expert. Once the server's prefill budget
# of rows is counted, every rank sums the counts over gloo and computes the same placement: experts packed largest
# first, 32 to a rank, each group on the rank that already holds most of it. Ranks compare a hash of every plan
# before any weight moves and keep the old placement on a mismatch. Weights move byte for byte and the router's
# mapping renames the moved experts, so only the rank grouping of a token's route sum changes.
_BAL = {}


def balances(state):
    return state is not None and "migr" in state


def balance_rows(device):
    """The device count of real rows in the current pass, which _tally reads; 0 stops the count."""
    if device not in _BAL:
        _BAL[device] = torch.zeros(1, dtype=torch.int32, device=device)
    return _BAL[device]


@triton.jit
def _tally(ids_ptr, cnt_ptr, real_ptr, base, rows, K: tl.constexpr, RB: tl.constexpr):
    r = tl.program_id(0) * RB + tl.arange(0, RB)
    ok = (r < rows) & (base + r < tl.load(real_ptr))
    for k in tl.static_range(K):
        e = tl.load(ids_ptr + r * K + k, mask=ok, other=0)
        tl.atomic_add(cnt_ptr + e, 1, mask=ok)


def tally(counts, ids, rank):
    """Add this rank's shard of an SP pass to counts: rows whose global index is under balance_rows()."""
    rows = ids.shape[0]
    _tally[(triton.cdiv(rows, 1024),)](
        ids, counts, balance_rows(ids.device), rank * rows, rows, K=TOP_K, RB=1024
    )


def _placement(cnt, ranks):
    """occ[s] = the expert whose weights slot s holds after the balance; slot s is on rank s // (len(cnt) // ranks)."""
    ne = len(cnt)
    n, w = ne // ranks, cnt
    load, size, group = [0] * ranks, [0] * ranks, [0] * ne
    for e in sorted(range(ne), key=lambda e: (-w[e], e)):
        q = min((r for r in range(ranks) if size[r] < n), key=lambda r: (load[r], r))
        group[e] = q
        load[q] += w[e]
        size[q] += 1
    held = sorted(
        (
            (sum(group[e] == g for e in range(n * r, n * r + n)), g, r)
            for g in range(ranks)
            for r in range(ranks)
        ),
        reverse=True,
    )
    rank_of, taken = {}, set()
    for _, g, r in held:
        if g not in rank_of and r not in taken:
            rank_of[g] = r
            taken.add(r)
    occ = [e if rank_of[group[e]] == e // n else -1 for e in range(ne)]
    free = [[s for s in range(n * r, n * r + n) if occ[s] < 0] for r in range(ranks)]
    for e in range(ne):
        if rank_of[group[e]] != e // n:
            occ[free[rank_of[group[e]]].pop(0)] = e
    busiest = lambda o: max(
        sum(cnt[o[s]] for s in range(n * r, n * r + n)) for r in range(ranks)
    )
    return occ if busiest(occ) < busiest(range(ne)) else list(range(ne))


def _stages(state):
    sc, gw13, gw2 = state["scratch"], state["gw13"], state["gw2"]
    b13, b2 = gw13[0].nbytes, gw2[0].nbytes
    y = sc["y16"].view(torch.uint8).view(-1)
    half = y.numel() // b2 // 2
    out = []
    for i, name in enumerate(("xg", "inter")):
        x = sc[name].view(torch.uint8).view(-1)
        k = min(x.numel() // b13, half)
        out.append(
            (
                x[: k * b13].view(k, *gw13.shape[1:]),
                y[i * half * b2 : (i * half + k) * b2].view(k, *gw2.shape[1:]),
            )
        )
    out.append((state["migr"]["w13"], state["migr"]["w2"]))
    return out


def _incoming(occ, rank):
    return [
        s
        for s in range(rank * LOCAL_COUNT, rank * LOCAL_COUNT + LOCAL_COUNT)
        if occ[s] != s
    ]


def _take(state, occ, rank):
    device = state["gw13"].device
    mine = _incoming(occ, rank)
    landed = []
    for w13, w2 in _stages(state):
        take, mine = mine[: w13.shape[0]], mine[w13.shape[0] :]
        if take:
            gs = torch.empty(2, len(take), dtype=torch.float32, device=device)
            sexp = torch.tensor(
                [occ[s] for s in take], dtype=torch.int32, device=device
            )
            _migrate_module().pull(state["peers"], sexp, w13, w2, gs[0], gs[1])
            landed.append((take, w13, w2, gs))
    assert not mine, "the expert balance's stages hold fewer experts than a rank takes"
    return landed


def _land(state, landed):
    for take, w13, w2, gs in landed:
        j = torch.tensor(
            [s % LOCAL_COUNT for s in take], dtype=torch.int64, device=w13.device
        )
        state["gw13"].index_copy_(0, j, w13[: len(take)])
        state["gw2"].index_copy_(0, j, w2[: len(take)])
        state["gs13"].index_copy_(0, j, gs[0])
        state["gs2"].index_copy_(0, j, gs[1])


@torch.no_grad()
def balance(moes):
    """Run the placement on every rank at the same pass; moes are the layers whose router maps experts to slots."""
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group
    rank, ranks = group.rank_in_group, group.world_size
    device = moes[0].route_counts.device
    balance_rows(device).zero_()
    torch.cuda.synchronize(device)
    counts = torch.stack([m.route_counts for m in moes]).cpu()
    torch.distributed.all_reduce(counts, group=group.cpu_group)
    occs = [_placement(cnt, ranks) for cnt in counts.tolist()]
    room = [sum(w13.shape[0] for w13, _ in _stages(m.experts.moe_w4a16)) for m in moes]
    short = int(any(len(_incoming(occ, rank)) > k for occ, k in zip(occs, room)))
    h = int.from_bytes(hashlib.sha256(repr(occs).encode()).digest()[:7], "big")
    check = torch.tensor([h, -h, short], dtype=torch.int64)
    torch.distributed.all_reduce(
        check, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
    )
    if check[0].item() != -check[1].item() or check[2].item():
        logger.warning(
            "moe_w4a16 expert balance kept the load-time placement: ranks planned different moves or lack stage room"
        )
        return
    moved = 0
    for m, occ in zip(moes, occs):
        state = m.experts.moe_w4a16
        landed = _take(state, occ, rank)
        # every rank has read the weights it takes before any rank overwrites them
        torch.cuda.synchronize(device)
        torch.distributed.barrier(group=group.cpu_group)
        _land(state, landed)
        slot_of = [0] * len(occ)
        for s, e in enumerate(occ):
            slot_of[e] = s
        m.slot_of.copy_(torch.tensor(slot_of, dtype=torch.int32))
        m.expert_of_slot.copy_(torch.tensor(occ, dtype=torch.int32))
        moved += sum(occ[s] != s for s in range(len(occ)))
    torch.cuda.synchronize(device)
    torch.distributed.barrier(group=group.cpu_group)
    logger.info(
        f"moe_w4a16 expert balance: {moved} experts moved over {len(moes)} layers"
    )
