from sglang.kernels.jit.utils import cache_once, is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.jit.utils.occupancy import get_max_active_clusters
_TILE_ROWS = 64
_MAX_SPLIT = 8
def token_tiles(m):
    return -(-m // _TILE_ROWS)
def split_k(n, k):
    row_tiles = n // _TILE_ROWS
    for split in range(min(_MAX_SPLIT, k // (2 * _TILE_ROWS)), 1, -1):
        if get_max_active_clusters(split, 1) >= row_tiles:
            return split
    return 1
@cache_once
def _jit_module(tiles, split):
    args = make_cpp_args(tiles, split, is_arch_support_pdl())
    return load_jit("bf16_gemm_splitk_sm90", *args, cuda_files=["gemm/bf16_gemm_splitk_sm90.cuh"], cuda_wrappers=[("run", f"Bf16GemmSplitKSm90<{args}>::run")])
def bf16_gemm_splitk_sm90(x, w):
    out = x.new_empty(x.shape[0], w.shape[0])
    _jit_module(token_tiles(x.shape[0]), split_k(*w.shape)).run(x, w, out)
    return out
