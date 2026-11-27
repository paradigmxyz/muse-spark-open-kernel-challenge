"""Two-stage Muse router GEMM. All device entry points are bound before capture."""

import ctypes as C

import torch
from torch import Tensor

from .prefill_nvrtc import _api, _check, _library, compile_cubin

EXPERTS, HIDDEN, MAX_ROWS = 256, 8192, 112
VERIFY_ROWS = (7, 14, 28, 56, 112)
IEEE, TF_EVEN, TF_AWAY, SPLIT2 = range(4)
_NAMES = ("rsk_ieee", "rsk_tf_even", "rsk_tf_away", "rsk_split2")
_MODULES = {}


def split_count(rows):
    if rows <= 8:
        return 64
    if rows <= 24:
        return 32
    return 16 if rows <= 64 else 8


class _Module:
    def __init__(self, capability):
        arch = f"sm_{capability[0]}{capability[1]}"
        image = compile_cubin("router_splitk.cuh", arch)
        ptr, uint = C.c_void_p, C.c_uint
        self.driver = _library("cuda", ("libcuda.so.1", "nvcuda.dll"))
        load = _api(self.driver, "cuModuleLoadData", C.POINTER(ptr), ptr)
        get = _api(self.driver, "cuModuleGetFunction", C.POINTER(ptr), ptr, C.c_char_p)
        self.launch = _api(
            self.driver,
            "cuLaunchKernel",
            ptr,
            uint,
            uint,
            uint,
            uint,
            uint,
            uint,
            uint,
            ptr,
            C.POINTER(ptr),
            ptr,
        )
        self.module = ptr()
        _check(load(C.byref(self.module), image), "cuModuleLoadData")
        self.functions = {}
        for name in (*(_NAMES if capability >= (8, 0) else _NAMES[:1]), "rsk_reduce"):
            function = ptr()
            _check(get(C.byref(function), self.module, name.encode()), name)
            self.functions[name] = function

    def run(self, name, grid, threads, stream, tensors, *dims):
        args = [C.c_void_p(t.data_ptr()) for t in tensors] + [C.c_int(i) for i in dims]
        params = (C.c_void_p * len(args))(*(C.addressof(arg) for arg in args))
        _check(
            self.launch(
                self.functions[name], *grid, threads, 1, 1, 0, stream, params, None
            ),
            name,
        )


def prepare_native(device, *, test_sm75=False):
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((8, 9), (9, 0)) and not (test_sm75 and capability == (7, 5)):
        raise ValueError("requires SM89 or SM90")
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        if index not in _MODULES:
            # Context creation can otherwise be deferred until the first allocation.
            torch.empty(1, device=device)
            _MODULES[index] = _Module(capability)


def supported(x, weight, lo, split2):
    dtype = torch.bfloat16 if split2 else torch.float32
    return (
        x.is_cuda
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == HIDDEN
        and x.dtype == weight.dtype == dtype
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and weight.shape == ((HIDDEN, EXPERTS) if split2 else (EXPERTS, HIDDEN))
        and (lo is not None) == split2
        and (
            lo is None
            or (
                lo.shape == weight.shape
                and lo.dtype == dtype
                and lo.device == x.device
                and lo.is_contiguous()
            )
        )
    )


@torch.library.custom_op(
    "sglang::muse_router_splitk", mutates_args=(), device_types="cuda"
)
def project(x: Tensor, weight: Tensor, lo: Tensor | None, mode: int) -> Tensor:
    split2 = mode == SPLIT2
    if mode not in (IEEE, TF_EVEN, TF_AWAY, SPLIT2) or not supported(
        x, weight, lo, split2
    ):
        raise ValueError("unsupported split-K operands")
    # Imported CUDA buffers can have an unaligned base even at storage offset 0.
    operands = (x, weight, lo) if split2 else (x, weight)
    if any(t.data_ptr() % 16 for t in operands):
        if split2:
            return torch.mm(x, weight, out_dtype=torch.float32).add_(
                torch.mm(x, lo, out_dtype=torch.float32)
            )
        return torch.nn.functional.linear(x, weight)
    m = x.shape[0]
    splits = split_count(m)
    with torch.cuda.device(x.device):
        module = _MODULES[x.device.index]
        stream = torch.cuda.current_stream(x.device).cuda_stream
        part = x.new_empty((splits, m, EXPERTS), dtype=torch.float32)
        out = x.new_empty((m, EXPERTS), dtype=torch.float32)
        if mode == IEEE:
            grid = (EXPERTS // 4, (m + 3) // 4, splits)
        else:
            grid = (EXPERTS // 64, (m + 7) // 8, splits)
        module.run(_NAMES[mode], grid, 128, stream, (*operands, part), m)
        module.run(
            "rsk_reduce", (EXPERTS // 32, m, 1), 256, stream, (part, out), m, splits
        )
    return out


@project.register_fake
def _fake_project(x, weight, lo, mode):
    return x.new_empty((x.shape[0], EXPERTS), dtype=torch.float32)


def precision_probe(device):
    """A single nonzero product per output reveals actual cuBLAS conversion.

    Both operands are probed, including below/above-half and even/odd ties.
    Comparing to the mode flag alone would misclassify SIMT GEMV shapes.
    """
    values = [1.0, 1 + 3 / 8192, 1 + 5 / 8192, 1 + 1 / 2048, 1 + 3 / 2048]
    x = torch.zeros((MAX_ROWS, HIDDEN), device=device, dtype=torch.float32)
    w = torch.zeros((EXPERTS, HIDDEN), device=device, dtype=torch.float32)
    p = torch.tensor(values, device=device, dtype=torch.float32)
    x[:, 0] = 1
    x[:, 1:6] = p
    w[:5, 0] = p
    w[5:10, 1:6] = torch.eye(5, device=device)
    return x, w


def detect_precision(probe, rows):
    x, w = probe
    actual = torch.nn.functional.linear(x[:rows], w)[0, :10].tolist()
    ulp = 1 / 1024
    patterns = (
        (IEEE, [1.0, 1 + 3 / 8192, 1 + 5 / 8192, 1 + 1 / 2048, 1 + 3 / 2048]),
        (TF_EVEN, [1.0, 1.0, 1 + ulp, 1.0, 1 + 2 * ulp]),
        (TF_AWAY, [1.0, 1.0, 1 + ulp, 1 + ulp, 1 + 2 * ulp]),
    )
    return next((mode for mode, pattern in patterns if pattern * 2 == actual), None)


def compare(actual, stock, ids):
    # A row-scaled absolute budget handles cancellation near zero. The startup
    # gate independently requires every ordered expert ID to agree.
    if (
        actual.shape != stock.shape
        or actual.dtype != stock.dtype
        or actual.dtype != torch.float32
        or actual.device != stock.device
    ):
        raise ValueError("router logits contract changed")
    diff = (actual - stock).abs()
    limit = 1e-6 + 3e-4 * stock.abs().amax(dim=1, keepdim=True)
    # A fused routing op can reuse its output storage on the next invocation.
    candidate_ids = ids(actual).clone()
    mismatch = (candidate_ids != ids(stock)).any(dim=1).sum().item()
    return (
        bool((diff <= limit).all() and stock.isfinite().all()),
        diff.max().item(),
        int(mismatch),
    )
