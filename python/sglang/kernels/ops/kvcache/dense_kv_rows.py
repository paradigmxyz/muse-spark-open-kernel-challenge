import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n"])
def _rows(ks, vs, kd, vd, slots, n, W: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0) * B + tl.arange(0, B)
    m = (r < n)[:, None]
    c = tl.arange(0, W)[None, :]
    s = tl.load(slots + r, mask=r < n, other=0)[:, None] * W + c
    d = r[:, None].to(tl.int64) * W + c
    tl.store(kd + d, tl.load(ks + s, mask=m), mask=m)
    tl.store(vd + d, tl.load(vs + s, mask=m), mask=m)


def dense_kv_rows(k_pool, v_pool, k, v, slots) -> None:
    """Copy rows ``slots`` of ``k_pool`` and ``v_pool`` into ``k`` and ``v``."""
    _rows[(triton.cdiv(slots.shape[0], 64),)](
        k_pool.view(torch.int64),
        v_pool.view(torch.int64),
        k.view(torch.int64),
        v.view(torch.int64),
        slots,
        slots.shape[0],
        W=k[0].numel() * k.element_size() // 8,
        B=64,
    )
