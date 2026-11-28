import functools
import logging

import torch

from sglang.kernels.jit.utils import get_jit_cuda_arch, load_jit, parallel_compile
from sglang.srt.layers.muse_spark.hopper import MOE_REP_CUT_PASSES
from sglang.srt.layers.muse_spark.hopper.capabilities import require_hopper_kernels

# PGN_WSET bits = item widths a build compiles (pg.cuh PG_IF): 1:64 2:128 8:32 16:16
# 32:8 + overlap 64:192 128:96 512:224 rows. 153: the 128-row build (256 < T <= 3,072), 56: the 64-row (T <= 256).
_PG_NARROW_FNS = ("gather", "gg1", "gg2", "route")


def _pg_load(name, fns, defines=(), src="pg"):
    require_hopper_kernels(name)
    return load_jit(
        name,
        cuda_files=[f"muse_spark/{src}.cuh"],
        cuda_wrappers=[(f, f) for f in fns],
        extra_dependencies=["cutlass"],
        extra_cuda_cflags=[
            "--use_fast_math",
            f"-DPG_REP_CUT_PASSES={MOE_REP_CUT_PASSES}",
            *defines,
        ],
    )


@functools.cache
def pg_ext():
    return _pg_load("muse_spark_pg_moe", ("align", "gather", "gg1", "gg2", "rows_mc"))


@functools.cache
def pg_narrow_ext():
    return _pg_load(
        "muse_spark_pg_moe_narrow", _PG_NARROW_FNS, ["-DPGN_WSET=153", "-DPGN_NST=4"]
    )


@functools.cache
def pg_narrow64_ext():
    return _pg_load(
        "muse_spark_pg_moe_narrow64",
        _PG_NARROW_FNS,
        ["-DPGN_WSET=56", "-DPGN_NST=4", "-DPGN_XNT=64"],
    )


@functools.cache
def pg_rs_ext(narrow: bool):
    return _pg_load(
        "muse_spark_pg_moe_narrow_rs" if narrow else "muse_spark_pg_moe_rs",
        ("gg2", "m1_recv"),
        ["-DPGN_WSET=153", "-DPGN_NST=4", "-DPG_M1RS"] if narrow else ["-DPG_M1RS"],
    )


@functools.cache
def fmha_ext():
    return _pg_load(
        "muse_spark_prefill_fmha",
        ("fmha4n_split", "combine", "gatherp", "vfa", "busy"),
        src="fmha",
    )


@functools.cache
def built() -> bool:
    """Build the pg and FMHA variants and return whether every TP rank succeeded."""
    from sglang.srt.layers.muse_spark.hopper.ext_coll import agree

    device = torch.cuda.current_device()
    builders = (
        pg_ext,
        pg_narrow_ext,
        pg_narrow64_ext,
        functools.partial(pg_rs_ext, False),
        functools.partial(pg_rs_ext, True),
        fmha_ext,
    )

    def build_on_device(builder):
        torch.cuda.set_device(device)
        return builder()

    try:
        get_jit_cuda_arch()
        parallel_compile(
            [functools.partial(build_on_device, builder) for builder in builders]
        )
        ok = True
    except Exception as e:  # noqa: BLE001
        logging.getLogger(__name__).warning(
            "Hopper JIT build failed: %s", str(e)[-4000:]
        )
        ok = False
    return agree(ok) if torch.distributed.is_initialized() else ok
