from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.kernels.jit.utils.compile.loader import load_jit
from sglang.kernels.jit.utils.compile.toolchain import cuda_home


@cache
def projection_module():
    if torch.version.cuda is None:
        raise RuntimeError("BF16 projection JIT requires CUDA")
    major = torch.version.cuda.split(".", 1)[0]
    wheel_dir = Path(torch.__file__).resolve().parents[1] / "nvidia"
    roots = (wheel_dir / f"cu{major}", wheel_dir / "cublas", Path(cuda_home()))
    for root in roots:
        header = root / "include" / "cublasLt.h"
        libraries = [
            root / subdir / f"libcublasLt.so.{major}" for subdir in ("lib", "lib64")
        ]
        library = next((path for path in libraries if path.is_file()), None)
        if header.is_file() and library is not None:
            break
    else:
        raise RuntimeError(f"The CUDA {major} cuBLASLt JIT dependency is unavailable")
    module = load_jit(
        "bf16_projection_lt",
        cuda_files=["gemm/bf16_projection_lt.cuh"],
        cuda_wrappers=[
            ("plan", "sglang::host::make_bf16_projection_lt"),
            ("workspace", "sglang::host::bf16_projection_lt_workspace"),
            ("run", "sglang::host::run_bf16_projection_lt"),
        ],
        extra_include_paths=[str(header.parent)],
        extra_ldflags=[str(library)],
    )

    def plan(*geometry):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare the BF16 projection plan before graph capture")
        return module.plan(*geometry)

    return SimpleNamespace(plan=plan, workspace=module.workspace, run=module.run)
