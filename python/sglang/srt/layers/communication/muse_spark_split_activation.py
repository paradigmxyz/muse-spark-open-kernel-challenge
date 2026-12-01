import logging
from dataclasses import dataclass

import torch
from tvm_ffi import use_torch_stream

from sglang.kernels.kda_kernels.muse_spark_sm90.experts_wide import MAX_PASS, WIDTH
from sglang.kernels.ops.communication.sp_collective import _jit_module
from sglang.kernels.ops.moe.muse_spark_experts import _WIDE_MIN_TOKENS, _mid_answers
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.communication.muse_spark_sp_collectives import available

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SplitActivation:
    gather: object
    shard: torch.Tensor
    output: torch.Tensor
    side: torch.cuda.Stream
    split_rank: int
    mode: str
    launch: object

    @classmethod
    def prepare(cls, model, arena, mode):
        group = arena.group
        layers = tuple(layer.mlp for layer in model.layers if layer.is_moe_layer)
        shard = arena.o_partials.flatten()[: arena.rows // group.world_size * WIDTH]
        if mode == "chunked":
            ChunkedExperts.admit(layers, group, shard.view(-1, WIDTH))
            return None
        return cls.admit(layers, group, shard.view(-1, WIDTH), arena.transfer, mode)

    @classmethod
    def admit(cls, layer, group, shard, side, mode):
        layers = layer if isinstance(layer, tuple) else (layer,)
        plan = None
        try:
            for layer in layers:
                plan = cls.local_plan(layer, group, shard, side, mode)
                if plan is None:
                    break
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            plan = None
        key = (
            (
                mode,
                plan.gather.blocks,
                plan.split_rank,
                tuple(plan.output.shape),
                tuple(getattr(layer, "layer_idx", None) for layer in layers),
            )
            if plan
            else None
        )
        return (
            plan if group.all_gather_object(key) == [key] * group.world_size else None
        )

    def bind(self, layer, group, shard):
        plan = self.local_plan(layer, group, shard, self.side, self.mode)
        if plan is None or plan.gather is not self.gather:
            raise RuntimeError("Split expert input failed capture admission")
        return plan

    @classmethod
    def local_plan(cls, layer, group, shard, side, mode):
        gather = available(group)
        experts = layer.experts
        if (
            mode not in ("serial", "overlap")
            or gather is None
            or group.world_size != 8
            or not layer.nvfp4_checkpoint
            or not experts.use_marlin
            or experts.kda_experts is None
            or not experts.kda_experts["wide"]["share"]["post_norm"][1]
            or experts._post_expert_norm is not experts.post_expert_norm
            or (
                layer.pre_expert_norm is not None
                and (
                    experts._kda_pre_norm is not layer.pre_expert_norm
                    or experts._kda_pre_norm_weight is None
                )
            )
            or shard.ndim != 2
            or shard.dtype != torch.bfloat16
            or shard.device != gather.comm.device
            or not shard.is_contiguous()
            or shard.data_ptr() % 16
            or gather.comm.owns_pull_tensor(shard)
            or side is None
            or side.device != shard.device
            or side == torch.cuda.current_stream(shard.device)
        ):
            return None
        local_rows, width = shard.shape
        rows = local_rows * group.world_size
        if (
            rows != 2 * MAX_PASS
            or width != WIDTH
            or MAX_PASS % local_rows
            or rows < _WIDE_MIN_TOKENS
            or _mid_answers(experts.kda_experts, rows)
        ):
            return None
        output = gather.output(rows, width)
        if output is None:
            return None
        launch = _jit_module(group.world_size, split=True).all_gather_direct_phase
        return cls(gather, shard, output, side, MAX_PASS // local_rows, mode, launch)

    def phase(self, first, stop):
        with use_torch_stream():
            self.launch(
                self.gather.comm.obj,
                self.shard.view(-1),
                self.output.view(-1),
                self.gather.multicast_base,
                self.gather.blocks,
                512,
                first,
                stop,
            )

    def start(self, shard, join_qkv):
        if shard is not self.shard:
            raise ValueError("The split expects its preflighted input object")
        self.phase(0, self.split_rank)
        if join_qkv is not None:
            join_qkv()
        return self.output

    def enqueue_b(self):
        main = torch.cuda.current_stream(self.shard.device)
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            self.phase(self.split_rank, self.gather.comm.world_size)

        def join(_=None):
            main.wait_stream(self.side)

        if self.mode == "serial":
            join()
            return None
        return join


def _chunked_min_rows():
    minimum = envs.SGLANG_MUSE_SPARK_CHUNKED_MIN_ROWS.get()
    return MAX_PASS + 1 if minimum is None else minimum


class ChunkedExperts:
    plan = None

    def __init__(self, group, gather, side, launch, layers, parts):
        self.group, self.gather, self.side = group, gather, side
        self.launch, self.layers, self.parts = launch, layers, parts

    @classmethod
    def admit(cls, layers, group, shard):
        cls.plan = None
        side = torch.cuda.Stream(device=shard.device, priority=-1)
        parts = envs.SGLANG_MUSE_SPARK_CHUNKED_PARTS.get()
        try:
            ids = tuple(
                layer.layer_idx
                for layer in layers
                if SplitActivation.local_plan(layer, group, shard, side, "serial")
            )
            gather = available(group)
            minimum = _chunked_min_rows()
            room = gather.output(2 * MAX_PASS, WIDTH) is not None
            ok = room and 2 <= parts <= 8 and minimum > MAX_PASS // 2
            key = (ids, gather.blocks, minimum, parts) if ok else None
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            key = None
        votes = group.all_gather_object(key)
        if key and key[0] and votes == [key] * group.world_size:
            launch = _jit_module(group.world_size, split=True).all_gather_direct_phase
            cls.plan = cls(group, gather, side, launch, frozenset(key[0]), parts)
        if group.rank_in_group == 0:
            logger.info(
                "Chunked expert collectives: %s",
                f"{len(key[0])} layers, {parts} parts from {key[2]} rows"
                if cls.plan
                else "off",
            )

    @classmethod
    def begin(cls, layer, shard, join_qkv):
        plan = cls.plan
        if plan is None or layer.layer_idx not in plan.layers:
            return None
        local_rows = shard.shape[0]
        rows = local_rows * plan.group.world_size
        # Only row counts and the admitted plan decide, so every rank agrees.
        if (
            shard.ndim != 2
            or shard.shape[1] != WIDTH
            or shard.dtype != torch.bfloat16
            or local_rows % plan.parts
            or rows < _chunked_min_rows()
            or rows > 2 * MAX_PASS
        ):
            return None
        output = plan.gather.output(rows, WIDTH)
        shard = shard.contiguous()
        if shard.data_ptr() % 16 or plan.gather.comm.owns_pull_tensor(shard):
            shard = shard.clone()
        return _ChunkedCall(plan, shard, output, join_qkv)


class _ChunkedCall:
    def __init__(self, plan, shard, output, join_qkv):
        self.plan, self.shard, self.output = plan, shard, output
        self.parts, self.done = plan.parts, 0
        self.main = torch.cuda.current_stream(shard.device)
        self.reduced = torch.empty_like(shard)
        self._gather(0)
        plan.side.wait_stream(self.main)
        with torch.cuda.stream(plan.side):
            for index in range(1, self.parts):
                self._gather(index)
        if join_qkv is not None:
            join_qkv()

    def _slice(self, tensor, index):
        size = tensor.shape[0] // self.parts
        return tensor[index * size : (index + 1) * size]

    def _gather(self, index):
        gather = self.plan.gather
        target = self._slice(self.output, index)
        with use_torch_stream():
            self.plan.launch(
                gather.comm.obj,
                self._slice(self.shard, index).view(-1),
                target.view(-1),
                gather.multicast_base
                + target.data_ptr()
                - gather.workspace().data_ptr(),
                gather.blocks,
                512,
                0,
                gather.comm.world_size,
            )

    def order(self, routing):
        world = self.plan.group.world_size
        return (
            routing.view(world, self.parts, -1, routing.shape[-1])
            .transpose(0, 1)
            .reshape(routing.shape)
        )

    def __call__(self, done):
        side = self.plan.side
        self.main.wait_stream(side)
        side.wait_stream(self.main)
        with torch.cuda.stream(side):
            layernorm_sp.sp_reduce_scatter(
                done, out=self._slice(self.reduced, self.done)
            )
        self.done += 1

    def settle(self):
        self.main.wait_stream(self.plan.side)

    def finish(self, output):
        if self.done != self.parts - 1:
            raise RuntimeError("chunked experts ran an unexpected number of passes")
        self.main.wait_stream(self.plan.side)
        layernorm_sp.sp_reduce_scatter(
            self._slice(output, self.done), out=self._slice(self.reduced, self.done)
        )
        return self.reduced
