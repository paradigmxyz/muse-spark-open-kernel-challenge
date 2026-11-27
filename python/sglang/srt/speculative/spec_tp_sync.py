from __future__ import annotations

import logging
from enum import IntEnum

import torch

from sglang.kernels.ops.speculative.muse_spark_dflash_topk import (
    try_pull_broadcast_accept_bonus,
    try_pull_broadcast_commit_accept,
)
from sglang.srt.environ import envs
from sglang.srt.utils import get_available_gpu_memory

logger = logging.getLogger(__name__)


class SpecTpSyncSite(IntEnum):
    """Every place a speculative step broadcasts a decision from rank 0.

    Number and slug are the stable handles ``SGLANG_SPEC_TP_SYNC`` selects by.
    """

    # -- DSpark --
    DSPARK_MEM = 1  # gates the draft graph capture
    DSPARK_PLAN = 7
    DSPARK_ACCEPT_GREEDY = 8
    DSPARK_ACCEPT_SAMPLE = 9
    DSPARK_ACCEPT_GRAPH = 10
    DSPARK_TARGET = 11
    # A fresh number, so the retired 2-6 cannot silently select it.
    DSPARK_DRAFT = 17

    # -- DFlash --
    DFLASH_MEM = 12
    DFLASH_SELECTOR = 13
    DFLASH_ACCEPT_SAMPLE = 14
    DFLASH_ACCEPT_GREEDY = 15
    DFLASH_TARGET = 16

    @property
    def slug(self) -> str:
        return self.name.lower().replace("_", "-")


_ALL = frozenset(SpecTpSyncSite)
_INIT = frozenset({SpecTpSyncSite.DSPARK_MEM, SpecTpSyncSite.DFLASH_MEM})
# Sites that draw from the RNG, so they can differ under identical logits.
_RNG = frozenset(
    {
        SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        SpecTpSyncSite.DSPARK_TARGET,
        SpecTpSyncSite.DFLASH_SELECTOR,
        SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE,
        SpecTpSyncSite.DFLASH_TARGET,
    }
)

_PRESETS = {
    "all": _ALL,
    "off": frozenset(),
    "none": frozenset(),
    # The one input measured to differ across ranks.
    "init": _INIT,
    "rng": _INIT | _RNG,
}

_BY_SLUG = {site.slug: site for site in SpecTpSyncSite}
_BY_NUMBER = {str(int(site)): site for site in SpecTpSyncSite}
# Retired handles of the per-path DSpark draft sites, merged into DSPARK_DRAFT.
_RETIRED = {
    token: SpecTpSyncSite.DSPARK_DRAFT
    for token in (
        "dspark-draft-greedy",
        "dspark-draft-sample",
        "dspark-draft-multinomial",
        "dspark-graph-sample",
        "dspark-graph-greedy",
        "2",
        "3",
        "4",
        "5",
        "6",
    )
}
assert not _RETIRED.keys() & (_BY_SLUG.keys() | _BY_NUMBER.keys())


def _resolve(name: str) -> frozenset[SpecTpSyncSite]:
    if name in _PRESETS:
        return _PRESETS[name]
    if name in _RETIRED:
        site = _RETIRED[name]
        logger.warning(
            "SGLANG_SPEC_TP_SYNC token %r is retired; it selects %r.",
            name,
            site.slug,
        )
        return frozenset({site})
    site = _BY_SLUG.get(name) or _BY_NUMBER.get(name)
    if site is None:
        raise ValueError(
            f"SGLANG_SPEC_TP_SYNC: unknown token {name!r}. "
            f"Presets: {sorted(_PRESETS)}. "
            f"Sites: {[(int(s), s.slug) for s in SpecTpSyncSite]}."
        )
    return frozenset({site})


def parse_spec_tp_sync(spec: str) -> frozenset[SpecTpSyncSite]:
    """Parse ``SGLANG_SPEC_TP_SYNC``; see its comment in environ.py for the syntax."""
    sites: frozenset[SpecTpSyncSite] = frozenset()
    for token in spec.replace(" ", "").replace("_", "-").lower().split(","):
        if not token:
            continue
        negate = token.startswith("-")
        value = _resolve(token[1:] if negate else token)
        sites = sites - value if negate else sites | value
    return sites


class SpecTpSync:
    """Broadcasts a speculative decision from rank 0 to its TP group."""

    def __init__(self, tp_group) -> None:
        self._tp_group = tp_group
        self._packed_pair_buf: torch.Tensor | None = None
        self._dummy_i32: torch.Tensor | None = None
        # Parsed even on a single rank so a typo fails on every deployment.
        sites = parse_spec_tp_sync(envs.SGLANG_SPEC_TP_SYNC.get())
        self._sites = sites if tp_group.world_size > 1 else frozenset()
        if sites != _ALL and tp_group.world_size > 1 and tp_group.rank_in_group == 0:
            logger.warning(
                "Speculative TP sync limited to %s.",
                [f"{int(s)}:{s.slug}" for s in sorted(sites)] or "no site",
            )

    def enabled(self, site: SpecTpSyncSite) -> bool:
        return site in self._sites

    def sync(self, site: SpecTpSyncSite, values: torch.Tensor) -> torch.Tensor:
        if site in self._sites:
            n = int(values.numel())
            if (
                values.is_cuda
                and values.dtype == torch.int64
                and values.is_contiguous()
                and 0 < n <= 4096
            ):
                dummy = self._dummy_i32
                if (
                    dummy is None
                    or dummy.shape[0] < n
                    or dummy.device != values.device
                ):
                    if not torch.cuda.is_current_stream_capturing():
                        cap = (
                            max(256, n)
                            if dummy is None
                            else max(n, int(dummy.shape[0]) * 2)
                        )
                        dummy = torch.zeros(
                            (cap,), dtype=torch.int32, device=values.device
                        )
                        self._dummy_i32 = dummy
                    else:
                        dummy = None
                if dummy is not None and try_pull_broadcast_accept_bonus(
                    dummy[:n], values.view(-1), self._tp_group
                ):
                    return values
            self._tp_group.broadcast(values, src=0)
        return values

    def sync_accept_bonus(
        self,
        site: SpecTpSyncSite,
        accept_len: torch.Tensor,
        bonus: torch.Tensor,
    ) -> None:
        if site not in self._sites:
            return
        if try_pull_broadcast_accept_bonus(accept_len, bonus, self._tp_group):
            return
        bs = int(accept_len.numel())
        if (
            bs <= 0
            or accept_len.ndim != 1
            or bonus.shape != accept_len.shape
            or accept_len.device != bonus.device
        ):
            self._tp_group.broadcast(accept_len, src=0)
            self._tp_group.broadcast(bonus, src=0)
            return
        buf = self._packed_pair_buf
        if buf is None or buf.shape[0] < bs or buf.device != bonus.device:
            cap = bs if buf is None else max(bs, int(buf.shape[0]) * 2)
            buf = torch.empty((cap, 2), dtype=torch.int64, device=bonus.device)
            self._packed_pair_buf = buf
        view = buf[:bs]
        if self._tp_group.rank_in_group == 0:
            view[:, 0].copy_(accept_len)
            view[:, 1].copy_(bonus)
        self._tp_group.broadcast(view, src=0)
        if self._tp_group.rank_in_group != 0:
            accept_len.copy_(view[:, 0])
            bonus.copy_(view[:, 1])

    def sync_and_commit_accept(
        self,
        site: SpecTpSyncSite,
        accept_len: torch.Tensor,
        bonus: torch.Tensor,
        candidates: torch.Tensor,
        prefix_lens: torch.Tensor,
        commit_lens_out: torch.Tensor,
        out_tokens_out: torch.Tensor,
        new_seq_lens_out: torch.Tensor,
    ) -> bool:
        """Broadcast `(accept_len, bonus)` and materialize committed outputs in one op."""
        if site not in self._sites:
            return False
        if try_pull_broadcast_commit_accept(
            accept_len,
            bonus,
            candidates,
            prefix_lens,
            commit_lens_out,
            out_tokens_out,
            new_seq_lens_out,
            self._tp_group,
        ):
            return True
        self.sync_accept_bonus(site, accept_len, bonus)
        return False

    def available_memory_gb(self, site: SpecTpSyncSite, device, gpu_id, *, group):
        """Free GPU memory, reduced to the group minimum when ``site`` is on."""
        distributed = self.enabled(site) and group.world_size > 1
        return get_available_gpu_memory(
            device,
            gpu_id,
            distributed=distributed,
            cpu_group=group.cpu_group if distributed else None,
        )
