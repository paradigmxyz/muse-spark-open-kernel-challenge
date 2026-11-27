"""SP MoE all-to-all of the Muse Spark FP4 experts over torch symmetric memory (H100 eager prefill, no NCCL p2p
buffers): each token row crosses NVLink once, into the routed rows of the ranks with a local route, and the home
rank sums those ranks' partial rows in FP32 in rank order. Routes, tiles and partials equal the gathered path's."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dispatch(bases, o_x, slot_rows, routed, flag, S, T, H: tl.constexpr, K: tl.constexpr):
    # Scrambled token order: in token (= source rank) order all ranks would read one source at a time.
    t = (tl.program_id(0).to(tl.int64) * 1000003 % T).to(tl.int32)
    live = tl.max(tl.load(slot_rows + t * K + tl.arange(0, K)), 0) >= 0
    tl.store(flag + t, live.to(tl.int32))
    if live:
        h, c = t // S, tl.arange(0, H)
        src = (tl.load(bases + h) + o_x).to(tl.pointer_type(tl.bfloat16)) + (t - h * S).to(tl.int64) * H
        v = tl.load(tl.multiple_of(src, 16) + c, cache_modifier=".cg")  # without the hint: 2-byte loads
        for k in tl.static_range(K):
            r = tl.load(slot_rows + t * K + k)
            tl.store(routed + tl.maximum(r, 0) * H + c, v, mask=(c < H) & (r >= 0))


@triton.jit
def _combine(bases, o_part, o_flag, out, t0, H: tl.constexpr, W: tl.constexpr):
    i = tl.program_id(0)
    t, c = (t0 + i).to(tl.int64), tl.arange(0, H)
    acc = tl.zeros([H], tl.float32)
    for d in tl.static_range(W):  # fixed rank order; ranks without a local route hold zero rows
        b = tl.load(bases + d)
        live = tl.load((b + o_flag + t * 4).to(tl.pointer_type(tl.int32)), cache_modifier=".cg") != 0
        src = tl.multiple_of((b + o_part).to(tl.pointer_type(tl.bfloat16)) + t * H, 16)
        acc += tl.load(src + c, (c < H) & live, 0.0, cache_modifier=".cg").to(tl.float32)
    tl.store(out + i.to(tl.int64) * H + c, acc.to(tl.bfloat16))


class SpMoeA2A:
    """Symmetric buffers of a TP group (x shard, partials, routes, flags) for up to max_tokens gathered tokens."""

    def __init__(self, tp, max_tokens: int, hidden: int, topk: int):
        import torch.distributed._symmetric_memory as symm_mem

        w, self.rank, self.h, self.k = tp.world_size, tp.rank_in_group, hidden, topk
        self.w, self.sl = w, -(-max_tokens // w)
        sl, o = self.sl, [0]
        for n in (sl * hidden * 2, sl * w * hidden * 2, sl * topk * 4, sl * topk * 4, sl * w * 4):
            o.append(o[-1] + n)  # x, part, ids, scores, flag
        buf = symm_mem.empty(o[-1], dtype=torch.uint8, device=torch.cuda.current_device())
        self.hdl, self.o = symm_mem.rendezvous(buf, tp.device_group.group_name), o
        peers = [self.hdl.get_buffer(r, (o[-1],), torch.uint8) for r in range(w)]
        self.bases = torch.tensor([p.data_ptr() for p in peers], device=buf.device)

        def view(n, dtype, cols, p=buf):
            return p[o[n] : o[n + 1]].view(dtype).view(-1, cols)

        self.x, self.part = view(0, torch.bfloat16, hidden), view(1, torch.bfloat16, hidden)
        self.flag = view(4, torch.int32, 1)
        self.ids, self.sc = ([view(n, dt, topk, p) for p in peers] for n, dt in ((2, torch.int32), (3, torch.float)))

    def eligible(self, shard_tokens: int, min_tokens: int) -> bool:
        """Same on all ranks: equal shards, collective capture."""
        cap = torch.cuda.is_current_stream_capturing()
        return min_tokens <= shard_tokens * self.w and shard_tokens <= self.sl and not cap

    def __call__(self, experts, x, scores, ids) -> torch.Tensor:
        """The gathered SP experts over the all-to-all: this rank's rows of the rank-summed outputs."""
        from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import (
            fused_post_expert_norm_weighted_sum as finalize,
        )

        s, w, h, k, o = x.shape[0], self.w, self.h, self.k, self.o
        t = s * w
        for dst, src in ((self.x, x), (self.ids[self.rank], ids), (self.sc[self.rank], scores)):
            dst[:s].copy_(src)
        self.hdl.barrier(channel=0)
        ids, scores = (torch.cat([p[:s] for p in peers]) for peers in (self.ids, self.sc))
        emap = experts._expert_map
        local = ids if emap is None else torch.where(ids < 0, -1, emap[ids.clamp(min=0)])

        def gather(slot_rows, rows):  # the route's row gather: one NVLink read per token with a local route
            routed = x.new_empty((rows, h))
            _dispatch[(t,)](self.bases, o[0], slot_rows, routed, self.flag, s, t, H=h, K=k, num_warps=4)
            return routed

        gather.device = x.device
        out, slot_rows = experts._grouped_bf16_expert_outputs(gather, local)
        norm = experts.post_expert_norm
        if experts._post_expert_norm is not norm:
            experts.set_post_expert_norm(norm)
        args = (experts._post_expert_norm_weight, experts._post_expert_norm_eps, experts._post_expert_norm_weight_first)
        finalize(out, scores, *args, slot_rows=slot_rows, out=self.part[:t])
        self.hdl.barrier(channel=1)
        out = x.new_empty((s, h))
        _combine[(s,)](self.bases, o[1], o[4], out, self.rank * s, H=h, W=w, num_warps=4)
        return out
