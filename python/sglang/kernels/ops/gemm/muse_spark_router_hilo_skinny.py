"""Split-BF16 router logits ``x @ hi.T + x @ lo.T`` (FP32 accumulation) on the Hopper skinny GEMM in one launch.

Expert e's hi / lo are rows 2e, 2e + 1 of one ``[2E, K]`` weight; this store adds each pair.
"""

from functools import cache

import torch

from sglang.kernels.ops.gemm import hopper_skinny_gemm as sk

# The skinny GEMM's tiling for the same BF16 [512, 8192] shape (the pre-expert slice); 9..32 rows beat cuBLAS on H200.
_CONFIGS = {(512, 8192): sk.SkinnyGemmConfig(1, 1, 4, 8, 4)}
MIN_M = 9


def use_router_hilo_skinny(m: int, w_pair: torch.Tensor) -> bool:
    return MIN_M <= m <= sk.MAX_M and tuple(w_pair.shape) in _CONFIGS and sk._arch_supported()


@cache
def _compile(tl):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int64

    from sglang.kernels.ops.attention.muse_spark_verify_attention_cutedsl import _fake, _stream

    P = sk._ptx()

    class PairSum(sk._kernel_type()):
        def store(self, out_base, by, e, x, y):
            half = self.tl.rows_cta // 2
            idx = Int64(e // half) * (self.tl.n // 2) + Int64(by * half + e % half)
            cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[out_base + idx * 4, P.add(x, y)])

    sym = cute.sym_int
    x = _fake(cutlass.BFloat16, (sym(), tl.k), (cute.sym_int64(divisibility=8), 1))
    w = _fake(cutlass.BFloat16, (tl.n, tl.k), (tl.k, 1))
    out = _fake(Float32, (sym(), tl.n // 2), (tl.n // 2, 1), 4)
    return cute.compile(PairSum(tl), x, w, out, _stream(), options="--enable-tvm-ffi")


def router_hilo_skinny(x: torch.Tensor, w_pair: torch.Tensor) -> torch.Tensor:
    """FP32 [M, E] logits of BF16 x [M, K] (unit column stride, 16-byte aligned rows) and w_pair [2E, K]."""
    n, k = w_pair.shape
    out = torch.empty((x.shape[0], n // 2), dtype=torch.float32, device=x.device)
    tl = sk._Tiling(False, n, k, _CONFIGS[(n, k)], sk.m_blocks(x.shape[0]))
    _compile(tl)(x, w_pair, out)
    return out
