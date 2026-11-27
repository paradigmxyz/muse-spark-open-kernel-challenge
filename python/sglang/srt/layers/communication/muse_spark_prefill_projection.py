from contextlib import contextmanager

import torch

from sglang.kernels.ops.gemm.bf16_projection_lt import projection_module
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    fused_norm_residual_regional,
)


class MuseSparkPrefillProjection:
    def __init__(self, group, rows, qkv_weight, o_weight, fold_orders):
        world = group.world_size
        if world != 8 or rows <= 0 or rows % world or group.pynccl_comm is None:
            raise ValueError("Projected attention requires a complete TP8 bucket")
        local_rows = rows // world
        qkv_columns, hidden = qkv_weight.shape
        out_columns, head = o_weight.shape
        if hidden != out_columns or hidden % 256:
            raise ValueError("Incompatible attention projection widths")
        self.group, self.comm = group, group.pynccl_comm
        self.rows = rows
        self.qkv_shape, self.o_shape = qkv_weight.shape, o_weight.shape
        self.device = qkv_weight.device
        if self.device.type != "cuda" or self.device != self.comm.device:
            raise ValueError(
                "Projection tensors and communicator must share a CUDA device"
            )
        self.validate_weights(qkv_weight, o_weight)
        if (
            fold_orders.shape != (local_rows * hidden // 256,)
            or fold_orders.dtype != torch.int32
            or fold_orders.device != self.device
            or not fold_orders.is_contiguous()
        ):
            raise ValueError("Invalid packed O fold table for this projection bucket")
        if local_rows * qkv_columns < hidden * head or qkv_columns > hidden:
            raise ValueError("Projection bucket is too small for its aliased arena")
        self.fold_orders = fold_orders
        limit = 64 << 20
        with torch.cuda.device(self.device):
            self.module = projection_module()
            self.qkv_plan = self.module.plan(
                rows, qkv_columns, local_rows, qkv_columns, hidden, world, True, limit
            )
            self.o_plan = self.module.plan(
                rows, hidden, local_rows, hidden, head, world, False, limit
            )
            scratch = max(
                self.module.workspace(self.qkv_plan), self.module.workspace(self.o_plan)
            )
            self.scratch = qkv_weight.new_empty((scratch,), dtype=torch.uint8)
            self.transfer = torch.cuda.Stream(device=self.device)
        self.qkv_weights = qkv_weight.new_empty((world, *self.qkv_shape))
        self.qkv_send = qkv_weight.new_empty((world, local_rows, qkv_columns))
        self.o_input = qkv_weight.new_empty((world, local_rows, head))
        self.o_partials = qkv_weight.new_empty((world, local_rows, hidden))
        self.o_weights = self.qkv_send.flatten()[: world * o_weight.numel()].view(
            world, *self.o_shape
        )
        self.qkv_receive = self.o_partials.flatten()[: rows * qkv_columns].view(
            rows, qkv_columns
        )

        self.fp8_qkv = None

    def enable_fp8(self, weight_slot):
        head = self.o_shape[1]
        kv_size = self.rows * (self.qkv_shape[0] // 2 - head)
        sizes = (self.rows * head, kv_size, kv_size)
        storage = self.qkv_receive.flatten().view(torch.float8_e4m3fn)
        self.fp8_qkv = tuple(
            tuple(plane.view(self.rows, -1) for plane in slab.split(sizes))
            for slab in storage[: 2 * sum(sizes)].chunk(2)
        )
        self.local_gate = self.qkv_send.flatten(0, 1)[:, -head:]
        self.o_weights = weight_slot

    def validate_weights(self, qkv_weight, o_weight):
        for weight, shape in ((qkv_weight, self.qkv_shape), (o_weight, self.o_shape)):
            if (
                weight.shape != shape
                or weight.device != self.device
                or weight.dtype != torch.bfloat16
                or not weight.is_contiguous()
            ):
                raise ValueError("Unsupported weight layout for projected attention")

    def _collective(self, operation, destination, source):
        self.transfer.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.transfer), self.comm.change_state(enable=True):
            operation(destination.view(-1), source.view(-1))

    def join(self):
        torch.cuda.current_stream(self.device).wait_stream(self.transfer)

    def prefetch(self, weight):
        self._collective(self.comm.all_gather, self.qkv_weights, weight)

    def qkv(self, activation):
        self._project_qkv(activation)
        return self._exchange_qkv()

    def qkv_fp8(self, activation, norm, positions, cos_sin):
        self._project_qkv(activation)
        send, receive = self.fp8_qkv
        if cos_sin is not None:
            world = self.group.world_size
            positions = positions.chunk(world)[self.group.rank_in_group].repeat(world)
        norm._forward_triton(
            self.qkv_send.flatten(0, 1),
            positions,
            cos_sin,
            value_out=send[2],
            qk_out=send[:2],
        )
        self.transfer.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.transfer), self.comm.change_state(enable=True):
            self.comm.group_start()
            try:
                for dst, src in zip(receive, send, strict=True):
                    self.comm.all_to_all_single(
                        dst.view(torch.uint8).flatten(), src.view(torch.uint8).flatten()
                    )
            finally:
                self.comm.group_end()
        self.join()
        return receive

    def _project_qkv(self, activation):
        self.join()
        self.module.run(
            self.qkv_plan, activation, self.qkv_weights, self.qkv_send, self.scratch
        )

    def _exchange_qkv(self):
        self._collective(self.comm.all_to_all_single, self.qkv_receive, self.qkv_send)
        self.join()
        return self.qkv_receive

    @contextmanager
    def attention_weights(self, weight):
        self._collective(self.comm.all_gather, self.o_weights, weight)
        # Attention still reads QKV from the prefix. The O GEMM writes
        # the full slab only after attention returns on the compute stream.
        kv_workspace = self.o_partials.flatten()[self.qkv_receive.numel() :]
        try:
            yield kv_workspace.view(torch.uint8)
        finally:
            self.join()

    def output(self, activation, next_qkv=None, norm_gate=None):
        activation = activation.contiguous()
        self._collective(self.comm.all_to_all_single, self.o_input, activation)
        self.join()
        if next_qkv is not None:
            self.prefetch(next_qkv)
        o_input = self.o_input
        if norm_gate is not None:
            o_input = norm_gate(o_input.flatten(0, 1), self.local_gate).view_as(o_input)
        self.module.run(
            self.o_plan, o_input, self.o_weights, self.o_partials, self.scratch
        )
        return self.o_partials

    def fold(self, boundary, partials, stream):
        args = boundary.jit_kernel_kwargs()
        if args.pop("post_norm_is_input_scale") or args.pop("post_weight") is not None:
            raise ValueError("Unsupported post-attention norm for the regional fold")
        output, stream = fused_norm_residual_regional(
            partials, stream, self.fold_orders, **args
        )
        return output, stream, None
