"""Sequence-parallel layer boundaries for large Muse Spark prefill chunks, on only when a boot probe finds them bitwise
equal to the TP all-reduce (below).

Stock all-reduces each row-parallel output, then runs the boundary (post-norm, residual add, next pre-norm) on all
T rows on every rank. Here the reduction is a reduce-scatter that sums each element in the order NCCL's ring
all-reduce does, so each rank gets stock's exact values for its T / world rows; the boundary runs on those rows and
an all-gather rebuilds the full rows before the next GEMM.

The ring order is measured, not configured: at boot every rank all-reduces a hashed pattern (any rank can compute
any peer's values) through the stock all-reduce, the channel split and ring order that reproduce it are searched,
and then, at every probe size and both widths, the reduce-scatter itself must return the stock result bitwise and
every boundary must give the same bits on own rows as on all rows. The path runs only for chunks at or above the
smallest probe size from which every check passed on every rank; else it is off (stock forward).
"""
import contextlib
import itertools
import logging

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs: the torch chain below
    triton = None

MIN_TOKENS = 2049  # at or below 16 MiB stock all-reduces leave NCCL for the custom all-reduce: not a ring
PROBE_T = (2049, 4097, 12345)  # plus the chunk cap
BUFFSIZE = 1 << 22  # NCCL_BUFFSIZE default
GRAIN, MIN_TRAFFIC = 512, 32 << 10
_S = None  # the group and plan once boot succeeded on every rank
_PARTS = {}  # element count -> its channel split as an int64 [n, 4] device tensor
_PAD = {}  # (row shape, dtype) -> this forward's zero [T, ...] buffer for at_offset
_WARM = set()  # row counts whose eager forward ran: begin may enter the path under graph capture
ACTIVE = False  # this forward runs the sequence-parallel boundaries
T = 0  # its rows
MIN_T = MAX_TOKENS = 0  # the verified row range
_LIVE = {}  # this rank's probe outcome, for live()
_SEEN = {}  # until live(): (rows, under capture) of every in-range forward -> ACTIVE


def _divup(a, b):
    return -(-a // b)


def cbd_partition(count, nch, elem=2):
    """[(channel, offset, count, chunk)] of one ring/SIMPLE all-reduce: NCCL 2.30's per-channel split"""
    tpc = _divup(max(MIN_TRAFFIC, count * elem * 2) // nch, 16) * 16
    cell = _divup(_divup(MIN_TRAFFIC, 2), 16) * 16
    epc = cell // elem
    cells = _divup(count * elem, cell)
    cpc = min(cells, _divup(tpc, cell * 2))
    ch = 0
    lo = cells if nch == 1 else cpc
    nmid, hi = (cells - lo) // cpc, (cells - lo) % cpc
    if nch < (1 if lo else 0) + nmid + (1 if hi else 0):
        nmid = nch - 2
        cpc = (cells - lo) // (nmid + 1)
        hi = cpc + (cells - lo) % (nmid + 1)
    if hi == 0 and nmid != 0:
        hi, nmid = cpc, nmid - 1
    if lo == 0:
        ch += 1
        if nmid == 0:
            lo, hi = hi, 0
        else:
            lo, nmid = cpc, nmid - 1
    cnts = [lo * epc] + [cpc * epc] * nmid + ([hi * epc] if hi else [])
    cnts[-1 if hi else 0] -= cells * epc - count
    chunk = (BUFFSIZE // 8 * 4) // GRAIN * GRAIN // elem
    parts, off = [], 0
    for k, cnt in enumerate(cnts):
        if cnt:
            parts.append((ch + k, off, cnt, chunk))
            off += cnt
    return parts if off == count else []


def _owner_pos(idx, parts, world):
    """(channel, ring position of the rank that finishes the sum) of int64 element indices"""
    k = torch.searchsorted(parts[:, 1].contiguous(), idx, right=True) - 1
    chan, off, cnt, cc = parts[k].unbind(1)
    e = idx - off
    loop = world * cc
    base = e // loop * loop
    rem = cnt - base
    cc = torch.where(rem < loop, ((rem + world - 1) // world + 7) // 8 * 8, cc)  # the last, partial loop
    return chan, (e - base) // cc


if triton is not None:

    @triton.jit
    def _chain_kernel(recv, out, rings, parts, lo, n, NPART: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
        """out[l] = ring chain of element lo + l over recv[r, l] (rank r's partial), r in ring order; l < n"""
        l = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = l < n
        i = lo + l
        chan = tl.zeros([BLOCK], tl.int64)
        off = tl.zeros([BLOCK], tl.int64)
        cnt = tl.zeros([BLOCK], tl.int64)
        cc = tl.zeros([BLOCK], tl.int64)
        for k in tl.static_range(NPART):
            o = tl.load(parts + k * 4 + 1)
            hit = i >= o
            chan = tl.where(hit, tl.load(parts + k * 4), chan)
            off = tl.where(hit, o, off)
            cnt = tl.where(hit, tl.load(parts + k * 4 + 2), cnt)
            cc = tl.where(hit, tl.load(parts + k * 4 + 3), cc)
        e = i - off
        loop = R * cc
        base = e // loop * loop
        rem = cnt - base
        cc = tl.where(rem < loop, ((rem + R - 1) // R + 7) // 8 * 8, cc)
        p = (e - base) // cc
        acc = tl.zeros([BLOCK], tl.float32)
        for k in tl.static_range(1, R + 1):
            src = tl.load(rings + chan * R + (p + k) % R, mask=m, other=0)
            v = tl.load(recv + src * n + l, mask=m, other=0.0).to(tl.float32)
            if k == 1:
                acc = v
            else:
                acc = (acc + v).to(tl.bfloat16).to(tl.float32)
        tl.store(out + l, acc.to(tl.bfloat16), mask=m)


def _chain(recv, rings, parts, lo, n, world, out, step=1 << 20):
    """torch form of _chain_kernel (CPU, tests)"""
    flat, res = recv.view(world, -1), out.view(-1)
    for s in range(0, n, step):
        l = torch.arange(s, min(s + step, n), device=out.device)
        chan, pos = _owner_pos(lo + l, parts, world)
        acc = None
        for k in range(1, world + 1):
            v = flat[rings[chan, (pos + k) % world], l]
            acc = v if acc is None else acc + v  # bf16 + bf16: one rounding, as NCCL's sum
        res[s : s + l.numel()] = acc


def pattern(rank, idx):
    """bf16 partial of `rank` at int64 indices: deterministic, exponents 2^-6..2^6, never 0/inf/nan"""
    h = (idx * 0x9E3779B1 + (rank + 1) * 0x85EBCA77) & 0xFFFFFFFF
    h = (h ^ (h >> 15)) * 0x2C1B3C6D & 0xFFFFFFFF
    h = h ^ (h >> 12)
    mant = ((h & 0xFFFF).float() / 65536.0 + 0.5) * torch.where((h >> 16) & 1 == 1, 1.0, -1.0)
    return (mant * torch.exp2(((h >> 17) % 13).float() - 6)).bfloat16()


def fill(rank, count, device):
    step = 1 << (22 if torch.device(device).type == "cuda" else 20)  # elements per pass of the index math
    out = torch.empty(count, dtype=torch.bfloat16, device=device)
    for s in range(0, count, step):
        out[s : s + step] = pattern(rank, torch.arange(s, min(s + step, count), device=device))
    return out


def _sums(idx, src, world):
    """ring chains of the patterns at idx; src(k) = the rank adding the k-th term, per index"""
    vals = torch.stack([pattern(r, idx) for r in range(world)])
    col = torch.arange(idx.numel(), device=idx.device)
    acc = vals[src(1), col]
    for k in range(2, world + 1):
        acc = acc + vals[src(k), col]
    return acc


def find_plan(y, world, sample=512):
    """(nch, ring per channel) reproducing y bitwise at 512 points per channel, or None; rings start at rank 0.
    init's reduce-scatter check then compares every element."""
    cands = torch.tensor([[0, *p] for p in itertools.permutations(range(1, world))], device=y.device)
    for nch in range(1, 65):
        parts = cbd_partition(y.numel(), nch)
        if len(parts) != nch:
            continue
        pt = torch.tensor(parts, device=y.device)
        rings = []
        for _, off, cnt, _ in parts:
            k = min(sample, cnt)
            idx = (off + torch.arange(k, device=y.device) * (cnt - 1) // max(k - 1, 1)).unique()
            pos = _owner_pos(idx, pt, world)[1]
            acc = _sums(idx, lambda k: cands[:, (pos + k) % world], world)  # [candidates, k]
            ok = (acc.view(torch.int16) == y[idx].view(torch.int16)).all(1).nonzero().flatten()
            if ok.numel() != 1:
                break
            rings.append(cands[ok[0]].tolist())
        else:
            return nch, rings
    return None


class _Plan:
    def __init__(self, group, nch, rings, device):
        self.group, self.nch, self.world, self.rank = group, nch, group.world_size, group.rank_in_group
        self.rings = torch.tensor(rings, device=device)

    def parts(self, count):
        p = _PARTS.get(count)
        if p is None:
            q = cbd_partition(count, self.nch)  # fewer parts than nch at small counts: pad rows never hit, so NPART
            q += [(0, 1 << 62, 1, 1)] * (self.nch - len(q))  # is nch at every size (one chain kernel, compiled at boot)
            pin = self.rings.is_cuda  # pinned staging: a pageable copy would wait for the batch still on the stream
            p = _PARTS[count] = torch.tensor(q, pin_memory=pin).to(self.rings.device, non_blocking=pin)
        return p


def _min(v, group, dev):
    """min over the group's ranks of the int v"""
    f = torch.tensor([v], device=dev)
    torch.distributed.all_reduce(f, op=torch.distributed.ReduceOp.MIN, group=getattr(group, "device_group", None))
    return int(f.item())


def _same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _check(fn, t, h, dtypes, dev):
    """fn(stream, branch) -> tuple of row-wise outputs gives the same bits on this rank's rows as on all rows"""
    g = torch.Generator(device=dev).manual_seed(t)
    s, b = (torch.randn(t, h, generator=g, device=dev).to(d) for d in dtypes)
    n = max(0, min(rows(t), t - _S.rank * rows(t)))
    own = fn(my_rows(s, t).clone(), my_rows(b, t).clone())  # clones: a boundary may update its stream in place
    return all(x is None or torch.equal(my_rows(x, t)[:n], y[:n]) for x, y in zip(fn(s, b), own))


def init(group, widths, max_tokens, boundaries=(), dtypes=(torch.float32, torch.bfloat16), device=None, linears=()):
    """Probe the stock all-reduce and the reduce-scatter at both widths, check every boundary fn; all ranks, at load"""
    global _S, MIN_T, MAX_TOKENS
    world, rank = group.world_size, group.rank_in_group
    if world < 2 or max_tokens < MIN_TOKENS:
        return False
    dev = device or torch.device("cuda", torch.cuda.current_device())
    _S = None
    _PARTS.clear()
    _WARM.clear()
    _LIVE.clear()
    _SEEN.clear()
    sizes = sorted({max_tokens, *(x for x in PROBE_T if x < max_tokens)})
    good, why = dict.fromkeys(sizes, True), "no ring plan"
    try:
        for h in widths:
            for t in sizes[::-1]:  # the cap first: it finds the plan
                x = fill(rank, t * h, dev).view(t, h)
                y = group.all_reduce(x.clone())
                if _S is None and h == widths[0] and t == max_tokens:  # once, on every rank
                    plan = find_plan(y.view(-1), world)
                    if not _min(plan is not None, group, dev):  # every rank runs the reduce-scatters below, or none
                        raise RuntimeError(why)
                    _S = _Plan(group, plan[0], plan[1], dev)
                good[t] &= _same(reduce_scatter(x), my_rows(y, t))  # also compiles the chain kernel before serving
                del x, y
        why = "reduce-scatter or boundary mismatch"
        for t in sizes:
            good[t] = good[t] and all(_check(fn, t, widths[0], dtypes, dev) for fn in boundaries)
    except Exception as e:  # noqa: BLE001 - a failed probe is the stock path, not a failed boot
        logging.getLogger(__name__).warning("muse_spark_sprs probe failed: %r", e)
        good = dict.fromkeys(sizes, False)
        try:
            _LIVE["raised"] = repr(e)
        except Exception:  # noqa: BLE001 - live() is a log line
            pass
    lo = next((t for i, t in enumerate(sizes) if all(good[u] for u in sizes[i:])), max_tokens + 1)
    MIN_T = -_min(-lo, group, dev)  # the largest floor over ranks: every check passed on every rank above it
    if MIN_T > max_tokens:
        _S = None
    MAX_TOKENS = max_tokens if _S else 0
    try:
        _LIVE.update(why=why, passed=[t for t in sizes if good[t]], floor=MIN_T, boot=True)
    except Exception:  # noqa: BLE001 - live() is a log line
        pass
    _M0.clear()
    if _S:  # v5: row-staged o_proj / qkv GEMMs, [(key, fn, in features, dtype, gather)]
        _stage_init(linears, max_tokens, [t for t in sizes if t >= MIN_T], dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if rank == 0:
        logging.getLogger(__name__).info("muse_spark_sprs: %s", f"on, {_S.nch} channels, rows {MIN_T}..{max_tokens}" if _S else f"off ({why})")
    return _S is not None


def live():
    """This rank's state in one line for the post-capture boot log (the probe's own line is far up the log): the
    probe outcome, which boot forwards ran the path eagerly and which captured graphs recorded it. Reads state the
    probe and the forwards already left; runs no collective"""
    if not _LIVE:
        return "off (no probe: one rank or a small chunk cap)"
    _LIVE["boot"] = False
    if _S is None:
        return "off (%s; sizes passed here %s, floor over ranks %d%s)" % (
            _LIVE["why"], _LIVE["passed"], _LIVE["floor"], "; raised " + _LIVE["raised"] if "raised" in _LIVE else "")
    span = lambda v: "%d (%d..%d)" % (len(v), v[0], v[-1]) if v else "0"
    eager, cap, miss = (sorted(t for (t, c), a in _SEEN.items() if c == wc and a == wa)
                        for wc, wa in ((False, True), (True, True), (True, False)))
    return (f"on, {_S.nch} channels, rows {MIN_T}..{MAX_TOKENS}, staged M0 {sorted(str(v) for v in _M0.values())}, "
            f"eager sizes {span(eager)}, captured with the path {span(cap)}, captured without {span(miss)}")


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def begin(t):
    """Enter the path for a t-row forward if it applies (same decision on every rank). Under CUDA graph capture only
    for a t whose eager forward already ran (the prefill graph runner warms each bucket eagerly before capturing it),
    so the plan tensors, side stream and kernels exist and the graph records this path, not the all-reduce"""
    global ACTIVE, T
    ACTIVE = (
        _S is not None
        and MIN_T <= t <= MAX_TOKENS
        and not torch.compiler.is_compiling()
        and (t in _WARM or not _capturing())
    )
    T = t
    try:  # until live() is logged
        if _LIVE.get("boot") and _S is not None and MIN_T <= t <= MAX_TOKENS:
            _SEEN[(t, _capturing())] = ACTIVE
    except Exception:  # noqa: BLE001 - live() is a log line
        pass
    return ACTIVE


def end():
    global ACTIVE
    if ACTIVE and not _capturing():
        _WARM.add(T)
    ACTIVE = False
    _PAD.clear()


def rows(t=None):
    """rows each rank owns (the last rank's are zero padded)"""
    return _divup(T if t is None else t, _S.world)


def my_rows(x, t=None):
    """this rank's rows of a full [t, ...] tensor, zero padded to rows(t)"""
    t = x.shape[0] if t is None else t
    c = rows(t)
    part = x[_S.rank * c : min((_S.rank + 1) * c, t)]
    if part.shape[0] == c:
        return part.contiguous()
    out = x.new_zeros((c,) + x.shape[1:])
    out[: part.shape[0]] = part
    return out


def at_offset(x):
    """this rank's rows x at their place in a zero [T, ...] tensor (one per forward, other rows stay zero): a GEMM
    over it has stock's M and row positions, so its rows on this rank are stock's bits"""
    b = _PAD.get((x.shape[1:], x.dtype))
    if b is None:
        b = _PAD[(x.shape[1:], x.dtype)] = x.new_zeros((T,) + x.shape[1:])
    lo = _S.rank * rows()
    n = min(rows(), T - lo)
    b[lo : lo + n] = x[:n]
    return b


def reduce_scatter(x):
    """this rank's rows of the stock all-reduce of the [T, h] partial x (zero padded to rows(T))"""
    s, (t, h) = _S, x.shape
    c = rows(t)
    cnt = [max(0, min(c, t - r * c)) for r in range(s.world)]  # real rows per rank: no padded copy of x
    n = cnt[s.rank] * h
    recv = x.new_empty((s.world * cnt[s.rank], h))  # [world, own rows, h]: every rank's partial of our rows
    torch.distributed.all_to_all_single(
        recv.view(torch.uint8), x.contiguous().view(torch.uint8), [cnt[s.rank]] * s.world, cnt, group=s.group.device_group
    )
    out = x.new_empty((c, h))
    out.view(-1)[n:].zero_()
    if n:
        _reduce(recv, out, s.parts(t * h), s.rank * c * h, n)
    return out


def _reduce(recv, out, parts, lo, n):
    """out[l] = the ring chain of element lo + l of the stock all-reduce over recv [world, n] (l < n)"""
    if out.is_cuda:
        _chain_kernel[(_divup(n, 1024),)](recv, out, _S.rings, parts, lo, n, NPART=len(parts), R=_S.world, BLOCK=1024)
    else:
        _chain(recv, _S.rings, parts, lo, n, _S.world, out)


def all_gather(x, t=None):
    """the full [t, ...] rows from every rank's own rows"""
    out = x.new_empty((x.shape[0] * _S.world,) + x.shape[1:])
    _S.group.all_gather_into_tensor(out, x.contiguous())
    return out[: T if t is None else t]


STAGES, STAGE_T = 4, 8192  # row stages per staged GEMM; below STAGE_T rows the per-stage collective latency wins
_M0 = {}  # staged GEMM key -> M from which its rows equal its rows at the cap (None: not staged)
_SIDE = []


def key(linear, gather):
    return (gather,) + tuple(linear.weight.shape)


def _bounds(t, k):
    """row stages [(a, b)] of the own rows, each GEMM over every owner's rows a..b (M = world * (b - a) >= M0); [] = unstaged"""
    m0 = _M0.get(k)
    if m0 is None or t < max(m0, STAGE_T):
        return []
    c = rows(t)
    for n in range(STAGES, 1, -1):
        q = _divup(c, n)
        st = [(a, min(a + q, c)) for a in range(0, c, q)]
        if len(st) > 1 and _S.world * (st[-1][1] - st[-1][0]) >= m0:
            return st
    return []


def _fork(x):
    """(main, side) with the side stream after all main work so far; (None, None) on CPU"""
    if not x.is_cuda:
        return None, None
    if not _SIDE:
        _SIDE.append(torch.cuda.Stream(x.device))
    main = torch.cuda.current_stream(x.device)
    _SIDE[0].wait_stream(main)
    return main, _SIDE[0]


def _on(st):
    return contextlib.nullcontext() if st is None else torch.cuda.stream(st)


def linear_rs(fn, x, k):
    """reduce_scatter(fn(x)) of full rows x, fn in row stages: stage i's all-to-all and chain run on a side stream
    under stage i+1's GEMM (every element gets reduce_scatter's chain)"""
    st = _bounds(x.shape[0], k)
    if not st:
        return reduce_scatter(fn(x))
    s, (t, kin) = _S, x.shape
    c = rows(t)
    mine = max(0, min(c, t - s.rank * c))
    if t < s.world * c:
        x = torch.cat([x, x.new_zeros((s.world * c - t, kin))])
    xv, out, main = x.view(s.world, c, kin), None, None
    for a, b in st:
        y = fn(xv[:, a:b].reshape(-1, kin))
        h = y.shape[1]
        if out is None:
            out, parts = y.new_empty((c, h)), s.parts(t * h)
            out[mine:].zero_()
        main, side = _fork(y)
        if side is not None:
            y.record_stream(side)
        with _on(side):
            recv = torch.empty_like(y)
            torch.distributed.all_to_all_single(recv.view(torch.uint8), y.view(torch.uint8), group=s.group.device_group)
            n = max(0, min(b, mine) - a)
            if n:
                r = recv.view(s.world, b - a, h)
                _reduce(r if n == b - a else r[:, :n].contiguous(), out[a:], parts, (s.rank * c + a) * h, n * h)
    if main is not None:
        main.wait_stream(_SIDE[0])
    return out


def gather_linear(fn, x, k, t=None):
    """fn(all_gather(x, t)) of this rank's rows x, fn in row stages: every stage's all-gather is issued on a side
    stream first, and stage i's GEMM starts once stage i has landed"""
    t = T if t is None else t
    st = _bounds(t, k)
    if not st:
        return fn(all_gather(x, t))
    w, c, x = _S.world, x.shape[0], x.contiguous()
    gs = [x.new_empty((w * (b - a), x.shape[1])) for a, b in st]
    main, side = _fork(x)
    ev, out = [], None
    with _on(side):
        for g, (a, b) in zip(gs, st):
            _S.group.all_gather_into_tensor(g, x[a:b])
            ev.append(None if side is None else side.record_event())
    for e, g, (a, b) in zip(ev, gs, st):
        if e is not None:
            main.wait_event(e)
        y = fn(g)
        if out is None:
            out = y.new_empty((w, c, y.shape[1]))
        out[:, a:b] = y.view(w, b - a, -1)
    return out.view(w * c, -1)[:t]


def _calibrate(fn, kin, dtype, cap, dev):
    """1 + the largest M whose first 16 rows differ from the rows at the cap"""
    g = torch.Generator(device=dev).manual_seed(kin)
    x = torch.randn(cap, kin, generator=g, device=dev).to(dtype)
    ref = fn(x)[:16]
    top = _S.world * _divup(rows(cap), 2)  # the largest stage M
    ms = sorted(m for m in {*range(16, 4097), *range(4157, cap, 61), *range(4096, top + 1, _S.world), cap - 1} if m <= cap)
    bad = torch.stack([(fn(x[:m])[:16] != ref).any() for m in ms]).nonzero().flatten().tolist()
    return ms[bad[-1]] + 1 if bad else 16


def _stage_init(linears, cap, sizes, dev):
    """M0 of every staged GEMM, then staged == unstaged at every probe size; MAX / MIN over ranks (fail closed)"""
    log = logging.getLogger(__name__)
    for k, fn, kin, dtype, gather in linears:
        try:
            m0 = _calibrate(fn, kin, dtype, cap, dev)
        except Exception as e:  # noqa: BLE001
            log.warning("muse_spark_sprs calibration %s failed: %r", k, e)
            m0 = cap + 1
        m0 = -_min(-m0, _S.group, dev)
        _M0[k] = m0 if m0 <= cap // 2 else None
        ok = True
        for t in sizes if _M0[k] else ():
            if not _bounds(t, k):
                continue
            g = torch.Generator(device=dev).manual_seed(t)
            x = torch.randn(t, kin, generator=g, device=dev).to(dtype)
            try:
                if gather:
                    own = my_rows(x, t)
                    ok &= _same(gather_linear(fn, own, k, t), fn(all_gather(own, t)))  # rider_gate: ok boot
                else:
                    ok &= _same(linear_rs(fn, x, k), reduce_scatter(fn(x)))
            except Exception as e:  # noqa: BLE001
                log.warning("muse_spark_sprs staged check %s T=%d failed: %r", k, t, e)
                ok = False
        if _M0[k] and not _min(ok, _S.group, dev):
            _M0[k] = None
        if _S.rank == 0:
            log.info("muse_spark_sprs staged %s: M0 %s", k, _M0[k])
