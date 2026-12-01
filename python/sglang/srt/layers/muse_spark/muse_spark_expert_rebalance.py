from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

RANKS = 8
LOCAL = 32
EXPERTS = RANKS * LOCAL
TOP_K = 8
WIDTH = 4096
PER_DONOR = 1
CAP = 8192
ROW_BYTES = WIDTH * 2
SSQ_BYTES = 256 * 4
SLOT_PARTS = (
    ("codes13", torch.int32, (512, 64, 32, 4)),
    ("scales13", torch.int16, (512, 64, 32)),
    ("codes2", torch.int32, (256, 64, 32, 4)),
    ("scales2", torch.int16, (256, 64, 32)),
    ("gs13", torch.float32, ()),
    ("gs2", torch.float32, ()),
)


def plan_moves(ids: torch.Tensor, rank: int, *, cap: int = CAP, **options) -> dict:
    from sglang.srt.layers.muse_spark.muse_spark_rebalance_plan import plan_moves

    return plan_moves(ids, rank, cap=cap, **options)


def _copy_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def copy_rows(
        src,
        src_pick,
        src_off,
        dst,
        dst_pick,
        dst_off,
        count_ptr,
        fence_ptr,
        ROW_WORDS: tl.constexpr,
        BLOCK: tl.constexpr,
        SRC_PEER: tl.constexpr,
        DST_PEER: tl.constexpr,
        FENCE: tl.constexpr,
    ):
        row = tl.program_id(0)
        part = tl.program_id(1)
        count = tl.load(count_ptr)
        s = tl.load(src_pick)
        d = tl.load(dst_pick)
        if (row < count) & (s >= 0) & (d >= 0):
            if SRC_PEER:
                source = tl.load(src + s).to(tl.pointer_type(tl.int32))
            else:
                source = src
            if DST_PEER:
                target = tl.load(dst + d).to(tl.pointer_type(tl.int32))
            else:
                target = dst
            words = part * BLOCK + tl.arange(0, BLOCK)
            keep = words < ROW_WORDS
            at = row.to(tl.int64) * ROW_WORDS + words
            value = tl.load(source + src_off + at, mask=keep)
            tl.store(target + dst_off + at, value, mask=keep)
            if FENCE:
                tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")

    return copy_rows


_COPY = None


def _words(tensor: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if tensor.dtype == torch.int64 and tensor.dim() == 1 and tensor.numel() == RANKS:
        return tensor, True
    return tensor.view(-1).view(torch.int32), False


def copy_rows(
    src, src_pick, src_word, dst, dst_pick, dst_word, count, rows, row_words, fence=None
) -> None:
    global _COPY
    if _COPY is None:
        _COPY = _copy_kernels()
    src, src_peer = _words(src)
    dst, dst_peer = _words(dst)
    block = min(4096, 1 << (row_words - 1).bit_length())
    _COPY[(rows, -(-row_words // block))](
        src,
        src_pick,
        src_word,
        dst,
        dst_pick,
        dst_word,
        count,
        count if fence is None else fence,
        ROW_WORDS=row_words,
        BLOCK=block,
        SRC_PEER=src_peer,
        DST_PEER=dst_peer,
        FENCE=fence is not None,
    )


def slot_views(buffer: torch.Tensor, per_donor: int) -> dict:
    views, at = {}, 0
    for name, dtype, shape in SLOT_PARTS:
        n = per_donor * dtype.itemsize
        for size in shape:
            n *= size
        views[name] = buffer[at : at + n].view(dtype).view(per_donor, *shape)
        at += -(-n // 256) * 256
    return views


def slot_bytes(per_donor: int) -> int:
    total = 0
    for _, dtype, shape in SLOT_PARTS:
        n = per_donor * dtype.itemsize
        for size in shape:
            n *= size
        total += -(-n // 256) * 256
    return total


def arena_bytes(cap: int = CAP, per_donor: int = PER_DONOR) -> int:
    return slot_bytes(per_donor) + cap * (ROW_BYTES + SSQ_BYTES)


def symmetric_arena(group, device, nbytes: int):
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        _allocate_symmetric_memory,
    )

    return _allocate_symmetric_memory(
        nbytes,
        device,
        group.cpu_group,
        all_ready=lambda ready: all(group.all_gather_object(ready)),
    )


class Rebalancer:
    def __init__(
        self,
        rank,
        device,
        peers,
        *,
        barrier=None,
        kernels=None,
        cap: int = CAP,
        per_donor: int = PER_DONOR,
    ):
        self.rank = rank
        self.cap = cap
        self.per_donor = per_donor
        self.slot = slot_bytes(per_donor)
        self.table = torch.tensor(
            [p.data_ptr() for p in peers], dtype=torch.int64, device=device
        )
        mine = peers[rank]
        self.export = slot_views(mine[: self.slot], per_donor)
        self.inbox_word = self.slot // 4
        self.inbox_ssq_word = (self.slot + cap * ROW_BYTES) // 4
        y_end = self.slot + cap * ROW_BYTES
        self.inbox_y = mine[self.slot : y_end].view(torch.bfloat16).view(cap, WIDTH)
        self.inbox_ssq = mine[y_end : y_end + cap * SSQ_BYTES].view(torch.float32)
        self.imported = torch.empty(self.slot, dtype=torch.uint8, device=device)
        self.helper = slot_views(self.imported, per_donor)
        rows = cap + (per_donor + 2) * 256
        xg = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device)
        self.buf = {
            "route": torch.empty(160 + LOCAL * 16, dtype=torch.int32, device=device),
            "list": torch.empty(LOCAL * 16384, dtype=torch.int32, device=device),
            "inv": torch.empty(TOP_K * 16384, dtype=torch.int32, device=device),
            "plist": torch.empty(rows, dtype=torch.int32, device=device),
            "pslot": torch.empty(rows, dtype=torch.int32, device=device),
            "xg": xg,
            "y": xg,
            "act": torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device),
            "ssq": torch.empty((cap, 256), dtype=torch.float32, device=device),
            "tokens": 16384,
        }
        self.zero = torch.zeros(1, dtype=torch.int32, device=device)
        self.one = torch.ones(1, dtype=torch.int32, device=device)
        self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        self.barrier = barrier
        if kernels is None:
            from sglang.kernels.kda_kernels.muse_spark_sm90 import experts_wide

            kernels = experts_wide
        self.kernels = kernels

    @classmethod
    def for_group(cls, group, device, **options):
        nbytes = arena_bytes(
            options.get("cap", CAP), options.get("per_donor", PER_DONOR)
        )
        keep, symm = symmetric_arena(group, device, nbytes)
        if keep is None:
            return None
        try:
            peers = [symm.get_buffer(i, [nbytes], torch.uint8) for i in range(RANKS)]
            token = torch.zeros(4, dtype=torch.int32, device=device)
            comm = group.pynccl_comm

            def barrier():
                token.zero_()
                with comm.change_state(enable=True):
                    comm.all_reduce(token)

            made = cls(group.rank_in_group, device, peers, barrier=barrier, **options)
            made._keep = keep
        except Exception:  # noqa: BLE001
            return None
        torch.cuda.synchronize(device)
        return made

    def run(self, wide, x, topk_ids, topk_weights, pre_norm, before_second_pass=None):
        m = x.shape[0]
        out = torch.empty((m, WIDTH), dtype=torch.bfloat16, device=x.device)
        x = x.contiguous()
        topk_ids = topk_ids.to(torch.int32).contiguous()
        topk_weights = topk_weights.to(torch.float32).contiguous()
        limit, count = self.kernels.MAX_PASS, getattr(before_second_pass, "parts", 0)
        size = m // count if count else -(-m // -(-m // limit))
        parts = None if size == m else self.kernels.scratch(size, x.device)
        for at in range(0, m, size):
            end = at + size
            state = self.start(wide, topk_ids[at:end])
            self.barrier()
            # The previous pass is combined; its scatter overlaps this pass's
            # GEMMs, and settle() orders it before the return barrier (one comm).
            if at and before_second_pass is not None:
                before_second_pass(out[at - size : at])
            self.middle(state, wide, x[at:end], pre_norm, parts)
            if at and count:
                before_second_pass.settle()
            self.barrier()
            self.finish(state, wide, topk_weights[at:end], out[at:end])
        return out

    def start(self, wide, ids) -> dict:
        plan = plan_moves(ids, self.rank, cap=self.cap, per_donor=self.per_donor)
        share = wide["share"]
        for name in self.export:
            torch.index_select(share[name], 0, plan["export"], out=self.export[name])
        return plan

    def middle(self, plan, wide, x, pre_norm, workspace) -> None:
        roles = plan["roles"]
        source, incoming = roles[0:1], roles[1:2]
        wanted = torch.where(incoming > 0, self.zero, self.zero - 1)
        copy_rows(
            self.table, source, 0, self.imported, wanted, 0, self.one, 1, self.slot // 4
        )
        helper = dict(wide["share"])
        helper.update(self.helper)
        self.kernels.gemms(
            {"share": helper, "sms": wide["sms"]},
            x,
            plan["helper_ids"],
            pre_norm,
            self.buf,
            self.zero,
        )
        for local, word, size in (
            (self.buf["y"], self.inbox_word, ROW_BYTES),
            (self.buf["ssq"], self.inbox_ssq_word, SSQ_BYTES),
        ):
            copy_rows(
                local,
                self.zero,
                0,
                self.table,
                source,
                word,
                incoming,
                self.cap,
                size // 4,
                fence=self.fence,
            )
        m = x.shape[0]
        own = self.kernels.scratch(m, x.device) if workspace is None else workspace
        self.kernels.gemms(
            wide, x, plan["owner_ids"], pre_norm, own, wide["share"]["start_tensor"]
        )
        plan["own"] = own

    def finish(self, plan, wide, weights, out) -> None:
        own, base, outgoing = plan.pop("own"), plan["tail_base"], plan["roles"][3:4]
        for inbox, local, size in (
            (self.inbox_y, own["y"], ROW_BYTES),
            (self.inbox_ssq, own["ssq"], SSQ_BYTES),
        ):
            copy_rows(
                inbox,
                self.zero,
                0,
                local,
                self.zero,
                base * size // 4,
                outgoing,
                self.cap,
                size // 4,
            )
        m = weights.shape[0]
        inv = own["inv"][: TOP_K * m]
        rows = plan["donor_rows"]
        torch.where(rows >= 0, rows + base, inv, out=inv)
        self.kernels.combine(wide, own, weights, out, m)


def _skip(*_):
    pass


def _self_test(rb, module, device, all_ready=None) -> tuple[bool, int]:
    ready = False
    try:
        from sglang.kernels.kda_kernels.muse_spark_sm90 import experts_wide

        experts = module.experts
        wide = experts.kda_experts["wide"]
        pre = experts._kda_pre_norm_weight_for(module.pre_expert_norm)
        cpu = torch.Generator().manual_seed(4093)
        weight = torch.ones(EXPERTS, dtype=torch.float64)
        weight[3 * LOCAL : 4 * LOCAL] = 6.0
        weight[3 * LOCAL] = 40.0
        hook = type("Hook", (), {"parts": 2, "__call__": _skip, "settle": _skip})()
        full = experts_wide.MAX_PASS
        cases = ((full, None), (rb.cap + 512, None), (2 * full, None), (2 * full, hook))
        ready = True
    except Exception:  # noqa: BLE001
        if all_ready is None:
            raise
    if all_ready is not None and not all_ready(ready):
        return False, 0
    real, done = rb.barrier, []
    rb.barrier = lambda: done.append(real())
    same, moved = True, 0
    try:
        for m, h in cases:
            ids = torch.multinomial(weight.expand(m, -1), TOP_K, generator=cpu)
            x = (torch.randn((m, WIDTH), generator=cpu) / 16).to(torch.bfloat16)
            w = torch.rand((m, TOP_K), generator=cpu)
            ids, x, w = ids.to(device, torch.int32), x.to(device), w.to(device)
            expected = experts_wide.experts(
                wide,
                x=x,
                topk_ids=ids,
                topk_weights=w,
                pre_norm=pre,
                before_second_pass=h,
            )
            same &= torch.equal(expected, rb.run(wide, x, ids, w, pre, h))
            if m == full:
                plan = plan_moves(ids, rb.rank, cap=rb.cap, per_donor=rb.per_donor)
                moved = int(plan["moved"].sum())
        plan_moves(ids[: full // 2], rb.rank, cap=rb.cap, per_donor=rb.per_donor)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        same = False
    rb.barrier = real
    for _ in range(2 * sum(-(-m // full) for m, _ in cases) - len(done)):
        real()
    return same, moved


def _packed_as_slot(share) -> bool:
    return all(
        name in share
        and share[name].dtype == dtype
        and tuple(share[name].shape) == (LOCAL, *shape)
        and share[name].is_contiguous()
        for name, dtype, shape in SLOT_PARTS
    )


def bind(model) -> None:
    from sglang.srt.environ import envs
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.runtime_context import get_exec, get_parallel

    if not getattr(get_exec().kernel, "enable_muse_spark_expert_rebalance", False):
        return
    from sglang.srt.models.muse_spark import MuseSpark1xMoE

    parallel = get_parallel()
    group = parallel.tp_group
    device = torch.device("cuda", torch.cuda.current_device())
    cap = envs.SGLANG_MUSE_SPARK_REBALANCE_CAP.get()
    per_donor = envs.SGLANG_MUSE_SPARK_REBALANCE_EXPERTS.get()
    ready = (
        parallel.tp_size == RANKS
        and parallel.moe_ep_size == RANKS
        and layernorm_sp.layernorm_sp_enabled()
        and layernorm_sp.sp_local_experts()
        and torch.cuda.get_device_capability(device) == (9, 0)
        and group.pynccl_comm is not None
        and group.pynccl_comm.available
        and 512 <= cap <= 16384
        and cap % 256 == 0
        and 1 <= per_donor <= 2
    )
    modules = {
        m.layer_idx: m
        for m in model.modules()
        if isinstance(m, MuseSpark1xMoE)
        and m.nvfp4_checkpoint
        and getattr(m.experts, "kda_experts", None) is not None
        and m.experts.kda_experts.get("wide") is not None
        and _packed_as_slot(m.experts.kda_experts["wide"]["share"])
    }
    recipe = (cap, per_donor, tuple(sorted(modules))) if ready else None
    votes = group.all_gather_object(recipe)
    layers = set()
    if all(v is not None and v[:2] == votes[0][:2] for v in votes):
        layers = set(votes[0][2]).intersection(*(v[2] for v in votes))
    rb, same, moved = None, False, 0
    if layers:
        rb = Rebalancer.for_group(group, device, cap=cap, per_donor=per_donor)
    if layers and all(group.all_gather_object(rb is not None)):
        same, moved = _self_test(
            rb,
            modules[min(layers)],
            device,
            all_ready=lambda ready: all(group.all_gather_object(ready)),
        )
    votes = group.all_gather_object((same and moved > 0, moved))
    if not all(vote[0] for vote in votes):
        logger.warning("Muse Spark expert rebalance: off (votes %s)", votes)
        return
    for layer in layers:
        modules[layer].experts.rebalancer = rb
    if group.rank_in_group == 0:
        logger.info(
            "Muse Spark expert rebalance: on for %d layers (%d pairs moved in the "
            "self-test)",
            len(layers),
            moved,
        )
