"""Large EXTEND only. Retain Marlin parameters and share immutable packing plans."""

import copy
import json

import torch

MIN_TOKENS = 8192
ROWS = 2048
GROUP = 2
MAX_OUTPUT_BYTES = 1 << 30
MAX_SCRATCH_BYTES = 1_500_000_000


def workspace_bytes(tokens, experts, hidden, intermediate, group=GROUP):
    # Two ping-pong BF16 activation buffers, route IDs and masks, counts and scan.
    activations = (
        group * ROWS * 2 * (max(hidden, 2 * intermediate) + max(hidden, intermediate))
    )
    routing = 8 * experts * tokens + 8 * experts * ((tokens + 127) // 128) + 4 * experts
    return activations + routing + 32 * group * ROWS


def _bind(proj):
    # One invocation owns every mutable buffer. Graph pools reuse its storage
    # between layers; separate streams/graphs cannot overwrite another holder.
    original = proj.holder
    holder = copy.copy(original)
    holder._parameters = original._parameters.copy()
    holder._buffers = original._buffers.copy()
    for name in (proj.weight_name, proj.scale_name):
        registry = holder._parameters if name in holder._parameters else holder._buffers
        registry[name] = torch.empty_like(
            getattr(original, name), device=proj.weights.device
        )
    holder._buffers["locks"] = torch.zeros_like(original.locks)
    return holder


def activation_buffers(x, i):
    h = x.shape[1]
    a = x.new_empty(GROUP * ROWS * max(h, 2 * i))
    b = x.new_empty(GROUP * ROWS * max(h, i))
    return (
        a[: GROUP * ROWS * 2 * i].view(-1, 2 * i),
        a[: GROUP * ROWS * h].view(-1, h),
        b[: GROUP * ROWS * h].view(-1, h),
        b[: GROUP * ROWS * i].view(-1, i),
    )


class Plan:
    def __init__(self, meta, device, experts, h, i):
        from humming.layer import HummingMethod
        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.srt.layers.muse_spark import humming_kernels as kernels
        from sglang.srt.layers.muse_spark.humming_layout import qualify

        self.kernels, self.silu = kernels, silu_and_mul
        self.gemm = HummingMethod.forward_layer
        self.compute = json.dumps(
            {"gemm_type": "grouped_masked", "use_f16_accum": False}
        )
        self.projections = (
            qualify("w13", meta.layout13, device),
            qualify("w2", meta.layout2, device),
        )
        persistent = sum(
            v.nbytes
            for proj in self.projections
            for v in (*proj.arrays(), *proj.holder.state_dict().values())
            if not v.is_meta
        )
        mutable = sum(
            v.nbytes
            for proj in self.projections
            for v in (
                getattr(proj.holder, proj.weight_name),
                getattr(proj.holder, proj.scale_name),
                proj.holder.locks,
            )
        )
        self.scratch_bytes = (
            persistent
            + mutable
            + workspace_bytes(MAX_OUTPUT_BYTES // (2 * h * 8), experts, h, i)
            + (8 << 20)
        )  # small routing temporaries, per-layer scales and allocator rounding
        if self.scratch_bytes + MAX_OUTPUT_BYTES > MAX_SCRATCH_BYTES:
            raise ValueError("Humming scratch exceeds per-rank budget")

    def project(self, which, holder, x, y, counts):
        self.gemm(
            layer=holder,
            inputs=x,
            outputs=y,
            input_scale=None,
            # The runner uses this static estimate for tuning. Device counts
            # carry the exact number of valid rows for each expert.
            valid_shape_m=GROUP * ROWS,
            expert_layout=counts,
            compute_config=self.compute,
            tuning_config=self.projections[which].tuning,
            sublayer_name=self.projections[which].which,
        )

    def evaluate(self, layer, x, ids, meta):
        t, h = x.shape
        i, k = layer.intermediate_size_per_partition, ids.shape[1]
        experts = layer.num_local_experts
        tokens, masks, counts = self.kernels.route(ids, experts)
        output = x.new_empty((t, k, h))
        gate, down, inputs, act = activation_buffers(x, i)
        row_ids = torch.arange(ROWS, dtype=torch.int32, device=x.device)
        holders = [_bind(proj) for proj in self.projections]
        for base in range(0, experts, GROUP):
            group = slice(base, base + GROUP)
            for proj, holder in zip(self.projections, holders):
                self.kernels.repack(
                    getattr(layer, proj.which + "_weight")[group],
                    getattr(layer, proj.which + "_weight_scale")[group],
                    proj,
                    holder,
                )
            gs13, gs2 = meta.gs13[group], meta.gs2[group]
            for start in range(0, t, ROWS):
                valid = (counts[group] - start).clamp_(0, ROWS)
                self.kernels.move(
                    x, tokens, masks, valid, gs13, inputs, start, base, ROWS, h, k, 0
                )
                self.project(0, holders[0], inputs, gate, valid)
                self.kernels.move(
                    gate,
                    tokens,
                    masks,
                    valid,
                    gs13,
                    gate,
                    start,
                    base,
                    ROWS,
                    2 * i,
                    k,
                    1,
                )
                live = (row_ids[None, :] < valid[:, None]).to(torch.int32) - 1
                self.silu(gate, act, expert_ids=live.reshape(-1), expert_step=1)
                self.project(1, holders[1], act, down, valid)
                self.kernels.move(
                    down, tokens, masks, valid, gs2, output, start, base, ROWS, h, k, 2
                )
        return output


def compare_to_marlin(candidate, first, second):
    """Use two legal Marlin tilings to measure noise on these very same routes."""
    maximum = 0.0
    accepted = True
    for a, b, c in zip(candidate.split(32), first.split(32), second.split(32)):
        diff = (a.float() - b.float()).flatten(0, -2)
        noise = (c.float() - b.float()).flatten(0, -2)
        if not torch.isfinite(diff).all() or not torch.isfinite(noise).all():
            return False, None
        peak = diff.abs().amax(dim=-1)
        maximum = max(maximum, peak.max().item())
        accepted &= bool(
            (
                (peak <= noise.abs().amax(dim=-1))
                & (diff.norm(dim=-1) <= noise.norm(dim=-1))
            ).all()
        )
    return accepted, maximum


def _self_test(plan, layer, meta, graph_check):
    device = layer.w13_weight.device
    n = MIN_TOKENS if graph_check else 256
    gen = torch.Generator(device=device).manual_seed(1119)
    x = torch.randn(
        (n, layer.hidden_size), generator=gen, device=device, dtype=torch.bfloat16
    )
    ids = torch.arange(n * layer.top_k, device=device, dtype=torch.int32).view(
        n, layer.top_k
    )
    ids.remainder_(layer.num_local_experts)
    # Validate samples from every row window without holding full-size Marlin
    # intermediates alongside the Humming graph. Expert GEMMs are row independent.
    sample = torch.arange(256, device=device) * ((n // 256) | 1) % n
    scores = torch.ones((256, layer.top_k), device=device, dtype=torch.float32)

    def compare(actual):
        global_ids = ids.index_select(0, sample) + layer.local_expert_offset
        selected = x.index_select(0, sample)
        first, _ = layer._marlin_expert_outputs(
            selected, scores, global_ids, reference_block_size=16
        )
        second, _ = layer._marlin_expert_outputs(
            selected, scores, global_ids, reference_block_size=64
        )
        return compare_to_marlin(actual.index_select(0, sample), first, second)

    if graph_check:
        # Qualify the installed Humming binary (including zero-count experts)
        # before a serving capture. Mutate both routing and values on replay.
        plan.evaluate(layer, x, ids, meta)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = plan.evaluate(layer, x, ids, meta)
        graph.replay()
        ok, maximum = compare(actual)
        if not ok:
            return ok, maximum
        ids.copy_(torch.arange(layer.top_k, device=device).expand_as(ids))
        x.neg_()
        graph.replay()
        ok, other = compare(actual)
        return ok, max(maximum, other) if other is not None else None
    return compare(plan.evaluate(layer, x, ids, meta))


class Session:
    def __init__(self, status):
        self.status = status
        self.plan = None
        self.calls = None

    def eligible(self, x, ids):
        return (
            self.plan is not None
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
            and ids.shape[1] == 8
            and x.shape[0] >= MIN_TOKENS
            and x.numel() * 16 <= MAX_OUTPUT_BYTES
        )

    def run(self, layer, x, ids):
        self.plan.kernels.count_call(self.calls)
        return self.plan.evaluate(layer, x, ids, layer._muse_humming_meta)

    def prepare_local(self, layer):
        device = layer.w13_weight.device
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
            raise ValueError("requires SM90")
        import humming  # noqa: F401
        from sglang.srt.layers.muse_spark import nvfp4_marlin_dequant as dec

        if (
            layer.num_local_experts % GROUP
            or layer.top_k != 8
            or getattr(layer, "with_bias", False)
        ):
            raise ValueError("unsupported expert geometry")
        meta = dec._prepare_candidate(layer)
        signature = (
            layer.num_local_experts,
            layer.hidden_size,
            layer.intermediate_size_per_partition,
        )
        if self.plan is not None and signature != self.signature:
            raise ValueError("heterogeneous expert geometry")
        # Processed scale bytes are monotone through the finite positive range.
        codes = dec.decode_marlin_fp4_scale_bytes(
            torch.arange(256, device="cpu").to(torch.uint8)
        )
        valid = codes.to(torch.float8_e4m3fn).view(torch.uint8) < 127
        limit = next((i for i, ok in enumerate(valid.tolist()) if not ok), 256)
        for weight in (layer.w13_weight_scale, layer.w2_weight_scale):
            if weight.view(torch.uint8).amax().item() >= limit:
                raise ValueError("invalid Marlin block scale")
        first = self.plan is None
        if first:
            self.plan = Plan(meta, device, *signature)
            self.signature = signature
            self.calls = torch.zeros((), device=device, dtype=torch.int64)
        self.status["humming_scratch_bytes"] = self.plan.scratch_bytes
        ok, maximum = _self_test(self.plan, layer, meta, first)
        if maximum is not None:
            self.status["humming_selftest_maxdiff"] = max(
                self.status["humming_selftest_maxdiff"] or 0.0, maximum
            )
        if not ok:
            raise ValueError("real-weight output exceeds paired Marlin noise")
        layer._muse_humming_meta = meta
