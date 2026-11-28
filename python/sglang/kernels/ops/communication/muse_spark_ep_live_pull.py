import triton
import triton.language as tl

MAX_TENSORS = 8
DESC_WIDTH = 5
_DESC = tl.constexpr(DESC_WIDTH)
PULL_BLOCK = 8192
PULL_WARPS = 8


@triton.jit(do_not_specialize=["me"])
def _pull_kernel(
    ptrs_ptr, desc_ptr, world, me, num_tensors, BLOCK: tl.constexpr, T: tl.constexpr
):  # fmt: skip
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    ptrs_ptr += tl.program_id(1) * num_tensors * world
    desc_ptr += tl.program_id(1) * num_tensors * _DESC
    for d in tl.static_range(T):
        if d < num_tensors:
            t = tl.load(desc_ptr + d * _DESC)
            holder = tl.load(desc_ptr + d * _DESC + 1)
            src_off = tl.load(desc_ptr + d * _DESC + 2)
            dst_off = tl.load(desc_ptr + d * _DESC + 3)
            words = tl.load(desc_ptr + d * _DESC + 4)
            src = tl.load(ptrs_ptr + t * world + holder).to(tl.pointer_type(tl.int16))
            dst = tl.load(ptrs_ptr + t * world + me).to(tl.pointer_type(tl.int16))
            for start in range(pid * BLOCK, words, nprog * BLOCK):
                offs = start + tl.arange(0, BLOCK)
                mask = offs < words
                v = tl.load(src + src_off + offs, mask=mask, cache_modifier=".cg")
                tl.store(dst + dst_off + offs, v, mask=mask)


def ep_live_pull(ptrs, desc, rank: int, ctas: int) -> None:
    if desc.shape[-1] != DESC_WIDTH or desc.shape[-2] > MAX_TENSORS:
        raise ValueError(f"desc must be [<= {MAX_TENSORS}, {DESC_WIDTH}]: {desc.shape}")
    if ptrs.shape[:-1] != desc.shape[:-1] or not 0 <= rank < ptrs.shape[-1]:
        raise ValueError(f"ptrs / desc / rank mismatch: {ptrs.shape}, {rank}")
    _pull_kernel[(ctas, desc[..., 0, 0].numel())](
        ptrs, desc, ptrs.shape[-1], rank, desc.shape[-2], BLOCK=PULL_BLOCK, T=MAX_TENSORS, num_warps=PULL_WARPS
    )  # fmt: skip
