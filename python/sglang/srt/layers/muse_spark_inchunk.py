# SPDX-License-Identifier: Apache-2.0
"""In-chunk expert balancing for Muse Spark SP prefill (MUSE_SPARK_INCHUNK).

On gathered SP tokens every EP rank runs its 32 local experts, so the busiest rank sets the layer time. Each rank
counts the chunk's routes per expert on the device and derives the same integer plan (moe_inchunk.cuh): an idle
rank copies a hot expert's bank block from its owner's GPU (cudaIpc) into a replica slot and runs part of its rows.
Weights, routes and kernels are stock's; only which rank's partial sum holds a route changes.

Serving adds no host sync or collective. Startup self-tests and gloo votes decide once, before graph capture; any
failure leaves every rank on the stock path.
"""

from __future__ import annotations

import functools
import logging
import time
from datetime import timedelta
from typing import Any, List, Optional

import torch
import torch.distributed as dist

from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.muse_spark_switches import (
    MUSE_SPARK_CONV_PREFILL_ROWS_PER_EXPERT,
    MUSE_SPARK_INCHUNK_PULL_ROWS,
    MUSE_SPARK_INCHUNK_SLOTS,
)

logger = logging.getLogger(__name__)

# Covers a cold JIT build before the first vote; a rank that never arrives makes the others time out (stock path).
_VOTE_TIMEOUT = timedelta(seconds=600)
_RANKS, _LOCAL, _TOP_K, _HIDDEN, _CLASSES = 8, 32, 8, 4096, 64
_EXPERTS = _RANKS * _LOCAL
_PIECE = 1 << 16  # the pull copies whole 64 KiB pieces


class InChunkBalancer:
    """The FP4 MoE layers' in-chunk balancing; ``why`` is None when every rank passed and the layers are bound."""

    def __init__(self, moe_layers: List[Any]):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.slots = MUSE_SPARK_INCHUNK_SLOTS
        self.lanes = _LOCAL + self.slots
        self.num_fp4, self.layers, self.on = len(moe_layers), [], False
        self.tests = {"ipc": "-", "pull": 0.0, "eq": "-", "plan": "-", "part": "-"}
        try:
            self.why = self._unsupported(moe_layers) or self._setup(moe_layers)
        except (
            Exception
        ) as e:  # e.g. a vote timed out: this rank stays on the stock path
            self.why = f"setup {type(e).__name__}"
            logger.warning("MSPDIAG ic r%d setup: %.200r", self.rank, e)
        if self.why is None:
            self.on = True
            for k, moe in enumerate(self.layers):
                moe.inchunk = functools.partial(self.forward, k)

    def log(self) -> None:
        """One line per rank after startup: bound / FP4 layers, slots, self-tests, us per pulled block."""
        t = self.tests
        logger.info(
            f"MSPDIAG ic r{self.rank} st on={int(self.on)} L={len(self.layers)}/{self.num_fp4} R={self.slots} "
            f"ipc={t['ipc']} pull={t['pull']:.0f} eq={t['eq']} plan={t['plan']} part={t['part']}"
            + ("" if self.on else f" why={self.why}")
        )

    # ---- startup
    def _unsupported(self, moe_layers) -> Optional[str]:
        """Static configuration, the same answer on every rank (before any collective)."""
        if not moe_layers or self.slots < 1 or self.lanes > 64:
            return "no FP4 MoE layer or replica slots outside 1..32"
        m = moe_layers[0]
        if m.moe_tp_size != 1 or m.use_megamoe or m.ep_size != _RANKS:
            return "needs EP 8 without expert TP or MegaMoE"
        if m.num_local_experts != _LOCAL or m.top_k != _TOP_K:
            return "needs 32 local experts and top-8 routes"
        if not dist.is_initialized() or dist.get_world_size() != m.ep_size:
            return "needs one EP group spanning the world"
        if dist.get_rank() != m.ep_rank or not layernorm_sp.muse_marlin_bridge():
            return "needs EP rank = rank and SP prefill on gathered tokens"
        from sglang.srt.runtime_context import get_parallel

        if get_parallel().attn_dp_size > 1 or not torch.cuda.is_available():
            return "needs CUDA and no DP attention"
        return None

    def _setup(self, moe_layers) -> Optional[str]:
        """Three votes on every rank whatever happened locally: holdings, self-tests, commit. A rank that lost a vote
        takes no later one, so the commit fails on the others too; only a half-failed commit splits them."""
        self.group = dist.new_group(backend="gloo", timeout=_VOTE_TIMEOUT)
        held = self._vote(self._guarded(self._describe, moe_layers))
        if isinstance(held, str):
            return held
        tested = self._vote(self._guarded(self._bind_and_test, moe_layers, held))
        if isinstance(tested, str):
            return tested
        total = [sum(x["claim"][e] for x in tested) for e in range(_EXPERTS)]
        part = total == tested[self.rank]["want"]
        self.tests["part"] = "ok" if part else "fail"
        failed = [
            f"{name}@r{r}"
            for r, x in enumerate(tested)
            for name in ("ipc", "eq", "plan")
            if x[name] != "ok"
        ] + ([] if part else ["part"])
        if failed:
            return f"self-test {','.join(failed)[:60]}"
        committed = self._vote({"commit": 1})
        return committed if isinstance(committed, str) else None

    def _guarded(self, step, *args) -> dict:
        try:
            return step(*args)
        except Exception as e:
            logger.warning("MSPDIAG ic r%d %s: %.300r", self.rank, step.__name__, e)
            return {"err": f"{step.__name__} {type(e).__name__}"}

    def _vote(self, mine: dict):
        """Every rank's dict, or the first rank's error."""
        every: List[Any] = [None] * _RANKS
        dist.all_gather_object(every, mine, group=self.group)
        for r, x in enumerate(every):
            if x.get("err"):
                return f"r{r} {x['err']}"
        return every

    def _block_sums(self, bank, block: int) -> List[int]:
        """Expert block ``block`` of the gate-up and down banks, summed as int32 words."""
        return [
            int(b.view(self.lanes, -1)[block].view(torch.int32).sum(dtype=torch.int64))
            for b in bank
        ]

    def _describe(self, moe_layers) -> dict:
        """Per FP4 layer the scale bits (0: no usable bank); for usable layers both banks' cudaIpc handles, the
        global scales and one block's sums. Builds the kernels."""
        from sglang.kernels.ops.communication.all_reduce import IPCManager
        from sglang.kernels.ops.moe.muse_spark_moe_grouped import moe_grouped_module
        from sglang.kernels.ops.moe.muse_spark_moe_inchunk import moe_inchunk_module
        from sglang.srt.layers.moe.muse_spark_moe import _grouped_pre_norm
        from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

        bits, ptrs, scales, sums = [], [], [], []
        for k, moe in enumerate(moe_layers):
            st = getattr(moe.experts, "_muse_spark_moe_state", None) or {}
            bank = st.get("bank_x", ())
            ok = (
                st.get("conv_prefill") is not None
                and len(bank) == 2
                and all(b.numel() % (self.lanes * _PIECE) == 0 for b in bank)
                and _grouped_pre_norm(moe.pre_expert_norm)
                and moe.experts.post_expert_norm is st.get("post_norm")
            )
            bits.append(int(st["scale_bits"]) if ok else 0)
            if ok:
                ptrs += [b.data_ptr() for b in bank]
                scales.append([g.tolist() for g in st["gs"]])
                sums.append(self._block_sums(bank, k % _LOCAL))
                moe_grouped_module(st["conv_prefill"]["smem"], bits[-1], self.lanes)
        if not ptrs:
            return {"err": "no FP4 bank with replica slots"}
        # cudaIpc exports whole cudaMalloc allocations; the expandable-segments allocator has none.
        if any(is_vmm_pointer(p) for p in ptrs):
            return {"err": "bank memory is VMM-backed (expandable segments)"}
        self.mod = moe_inchunk_module(self.slots)
        self.ipc = IPCManager()  # keeps the peers' banks mapped
        handles = [(list(h), int(o)) for h, o in self.ipc.batch_get_handles(ptrs)]
        return {"bits": bits, "ipc": handles, "gs": scales, "sums": sums}

    def _bind_and_test(self, moe_layers, held) -> dict:
        """Map every rank's banks of the layers all ranks hold alike, then run the self-tests."""
        mine = held[self.rank]["bits"]
        keep = [
            k for k, b in enumerate(mine) if b and all(x["bits"][k] == b for x in held)
        ]
        if not keep:
            return {"err": "no layer has the same bank on every rank"}
        self.layers = [moe_layers[k] for k in keep]
        states = [m.experts._muse_spark_moe_state for m in self.layers]
        dev = states[0]["bank_x"][0].device
        peers = torch.zeros((len(keep), 2, _RANKS), dtype=torch.int64)
        scales = torch.zeros((len(keep), 2, _EXPERTS), dtype=torch.float32)
        sums = []
        for r, x in enumerate(held):
            own = [k for k, b in enumerate(x["bits"]) if b]
            at = [own.index(k) for k in keep]
            if r == self.rank:
                ptrs = [b.data_ptr() for st in states for b in st["bank_x"]]
            else:
                handles = [x["ipc"][2 * i + j] for i in at for j in (0, 1)]
                ptrs = [int(p) for p in self.ipc.batch_open_handles(handles)]
            peers[:, :, r] = torch.tensor(ptrs, dtype=torch.int64).view(-1, 2)
            scales[:, :, r * _LOCAL : (r + 1) * _LOCAL] = torch.tensor(
                [x["gs"][i] for i in at], dtype=torch.float32
            )
            sums.append([x["sums"][i] for i in at])
        self.peers, self.scales = peers.to(dev), scales.to(dev)
        # The kernel's global scales per layer: local experts', then replica slots' (set by each plan).
        self.gs = [
            tuple(torch.cat((g, g.new_zeros(self.slots))) for g in st["gs"])
            for st in states
        ]
        ipc, us = self._test_pull(keep, states, sums)
        self.tests.update(ipc=ipc, pull=us, eq=self._test_equal(states[0]))
        plan, claim, want = self._test_plan(states[0])
        self.tests["plan"] = plan
        torch.cuda.empty_cache()  # the tests' temporaries, back before the KV pool is sized
        return {
            "ipc": ipc,
            "eq": self.tests["eq"],
            "plan": plan,
            "claim": claim,
            "want": want,
        }

    def _test_pull(self, keep, states, sums):
        """Every peer's bank of every layer: one block pulled into the first replica slot has the owner's sums."""
        dev, ok, us = self.peers.device, True, []
        for i, (k, st) in enumerate(zip(keep, states)):
            for r in range(_RANKS):
                if r == self.rank:
                    continue
                src = [r * _LOCAL + k % _LOCAL] + [-1] * (self.slots - 1)
                src = torch.tensor(src, dtype=torch.int32, device=dev)
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                self.mod.pull(src, self.peers[i], *st["bank_x"])
                torch.cuda.synchronize(dev)
                us.append(1e6 * (time.perf_counter() - t0))
                ok &= self._block_sums(st["bank_x"], _LOCAL) == sums[r][i]
        return ("ok" if ok else "fail"), sorted(us)[len(us) // 2]

    def _home_table(self, dev) -> torch.Tensor:
        """Route table of the stock split: this rank runs all routes of its local experts."""
        table = torch.zeros(_EXPERTS, dtype=torch.int32, device=dev)
        lo = self.rank * _LOCAL
        table[lo : lo + _LOCAL] = torch.arange(_LOCAL, device=dev) | _CLASSES << 16
        return table

    def _test_equal(self, st) -> str:
        """First layer, 256 rows per local expert (full tiles: rows do not depend on row order): the stock call
        and the wide build, with the stock split and with experts served from replica slots, give the same bits."""
        from sglang.kernels.ops.moe.muse_spark_moe_grouped import moe_grouped
        from sglang.srt.layers.moe.muse_spark_moe import _conv_norm_deltas

        moe, dev, lo = self.layers[0], self.peers.device, self.rank * _LOCAL
        g = torch.Generator().manual_seed(20261116)
        tokens = 4 * 256
        x = torch.randn((tokens, _HIDDEN), generator=g).to(dev, torch.bfloat16)
        weights = (torch.rand((tokens, _TOP_K), generator=g) + 0.1).to(dev)
        ids = torch.arange(tokens)[:, None] % 4 + 4 * torch.arange(_TOP_K)[None, :]
        ids = (ids + lo).to(dev, torch.int32)
        pre, post = _conv_norm_deltas(state=st, pre_norm=moe.pre_expert_norm)
        run = functools.partial(
            moe_grouped,
            x=x,
            topk_ids=ids,
            topk_weights=weights,
            pre_delta=pre.contiguous(),
            post_delta=post.contiguous(),
            smem=st["conv_prefill"]["smem"],
            scale_bits=st["scale_bits"],
        )
        ref = run(bank=st["bank"], global_scales=st["gs"], local_start=lo)
        wide = functools.partial(
            run,
            bank=st["bank_x"],
            global_scales=self.gs[0],
            local_start=0,
            lanes=self.lanes,
        )
        table = self._home_table(dev)
        same = torch.equal(ref, wide(table=table))
        picks = [lo + (3 + 14 * j) % _LOCAL for j in range(self.slots)]
        src = torch.tensor(picks, dtype=torch.int32, device=dev)
        self.mod.pull(src, self.peers[0], *st["bank_x"])
        for j, e in enumerate(picks):
            table[e] = (_LOCAL + j) | _CLASSES << 16
            for own, kernel in zip(st["gs"], self.gs[0]):
                kernel[_LOCAL + j] = own[e - lo]
        same &= torch.equal(ref, wide(table=table))
        return "ok" if same else "fail"

    def _test_plan(self, st):
        """Count and plan kernels vs Python on skewed, even and empty routes; then the routes this rank claims of a
        fixed table (all ranks' claims must cover each route exactly once)."""
        from sglang.kernels.ops.moe.muse_spark_moe_grouped import moe_grouped_module
        from sglang.kernels.ops.moe.muse_spark_moe_inchunk import plan_reference

        dev, lo = self.peers.device, self.rank * _LOCAL
        g = torch.Generator().manual_seed(20261117)
        tokens = 4096
        keys = 2.5 * torch.randn(_EXPERTS, generator=g) - torch.log(
            -torch.log(torch.rand((tokens, _EXPERTS), generator=g))
        )
        ids = keys.topk(_TOP_K, dim=1).indices.to(dev, torch.int32)
        want = torch.bincount(ids.flatten().long(), minlength=_EXPERTS).tolist()
        cnt = torch.zeros(_EXPERTS, dtype=torch.int32, device=dev)
        self.mod.count(ids, cnt)
        ok = cnt.tolist() == want
        even = [tokens * _TOP_K // _EXPERTS] * _EXPERTS
        hot = [0] * _EXPERTS
        hot[5], hot[77] = 3000, 900
        table = src = None
        for counts in (even, hot, [0] * _EXPERTS, want):
            cnt = torch.tensor(counts, dtype=torch.int32, device=dev)
            table, src = self._plan(0, cnt)
            ok &= (table.tolist(), src.tolist()) == plan_reference(
                counts, self.rank, self.slots, MUSE_SPARK_INCHUNK_PULL_ROWS
            )
            for j, e in enumerate(src.tolist()):
                if e >= 0:  # the pulled expert's global scales follow it
                    ok &= all(
                        float(kernel[_LOCAL + j]) == float(self.scales[0, i, e])
                        for i, kernel in enumerate(self.gs[0])
                    )
        # `want` was planned last: the routes the grouped kernel assigns to this rank under that plan.
        lid = torch.empty((tokens, _TOP_K), dtype=torch.int32, device=dev)
        pos = torch.empty_like(lid)
        per_lane = torch.zeros(self.lanes, dtype=torch.int32, device=dev)
        wide = moe_grouped_module(
            st["conv_prefill"]["smem"], st["scale_bits"], self.lanes
        )
        wide.assign_routes(ids, lid, pos, per_lane, table)
        mine = lid >= 0
        holds = torch.cat((torch.arange(_LOCAL, device=dev) + lo, src))
        ok &= bool((holds[lid[mine].long()] == ids[mine]).all())
        claim = torch.bincount(ids[mine].long(), minlength=_EXPERTS).tolist()
        return ("ok" if ok else "fail"), claim, want

    # ---- serving
    def _plan(self, k: int, cnt: torch.Tensor):
        """This rank's route table and the experts its replica slots pull, from routes per expert ``cnt``."""
        table = torch.empty(_EXPERTS, dtype=torch.int32, device=cnt.device)
        src = torch.empty(self.slots, dtype=torch.int32, device=cnt.device)
        self.mod.plan(
            cnt,
            self.scales[k],
            *self.gs[k],
            table,
            src,
            self.rank,
            MUSE_SPARK_INCHUNK_PULL_ROWS,
        )
        return table, src

    def forward(
        self, k: int, x: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """Layer ``k``'s experts on an SP chunk's gathered tokens: this rank's partial sum under the chunk's plan,
        or None (stock path) for a batch the grouped kernel does not take. Fixed shapes, no host sync: capturable."""
        from sglang.kernels.ops.moe.muse_spark_moe_grouped import moe_grouped
        from sglang.srt.layers.moe.muse_spark_moe import _conv_norm_deltas

        tokens = x.shape[0]
        if (
            x.dtype != torch.bfloat16
            or x.shape[-1] != _HIDDEN
            or topk_ids.shape != (tokens, _TOP_K)
            or tokens * _TOP_K < MUSE_SPARK_CONV_PREFILL_ROWS_PER_EXPERT * _EXPERTS
        ):
            return None
        moe = self.layers[k]
        st = moe.experts._muse_spark_moe_state
        ids = topk_ids.to(torch.int32).contiguous()
        cnt = torch.zeros(_EXPERTS, dtype=torch.int32, device=x.device)
        self.mod.count(ids, cnt)
        table, src = self._plan(k, cnt)
        self.mod.pull(src, self.peers[k], *st["bank_x"])
        pre, post = _conv_norm_deltas(state=st, pre_norm=moe.pre_expert_norm)
        return moe_grouped(
            x=x.contiguous(),
            topk_ids=ids,
            topk_weights=topk_scores,
            pre_delta=pre.contiguous(),
            post_delta=post.contiguous(),
            bank=st["bank_x"],
            global_scales=self.gs[k],
            local_start=0,
            smem=st["conv_prefill"]["smem"],
            scale_bits=st["scale_bits"],
            lanes=self.lanes,
            table=table,
        )
