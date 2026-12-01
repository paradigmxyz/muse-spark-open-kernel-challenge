"""WGMMA MoE engine for calls of at most MAX_TOKENS tokens, on the weight state prepared by muse_spark_moe_kernels.

Three kernels (route, persistent fused gate/up then down, combine) on the prepared L8 weight words and scale bytes. It runs passes of
up to 64 tokens: register-sourced WGMMA for passes of more than 8 tokens and mma.sync for the others. A CTA running a pass of at most
8 tokens may claim two consecutive work items at once. From 33 tokens per pass the next group's block scales are staged through shared
memory. Combine uses two CTAs per token (column halves). Extra state per layer: the global scales in the raw FP32
form its route reads (the prepared state's BF16(gs) * 2^119 times 2^-119, exact, so Marlin's BF16 rounding of the global
scale is kept; the route rounds them to BF16 again, a no-op) and one device int32 local_start (0).

Work claiming is queue-only: every CTA takes every item from the route-zeroed atomic counter, so a phase-2 item only waits
for lower-numbered items owned by running CTAs, with no co-residency assumption (kernels on other streams, e.g. NCCL, may
hold SMs). Expert ids outside [local_start, local_start + local_count) are remote. The route ranks an expert's slots in slot
order (per-warp counts, a prefix over warps, __match_any_sync inside a warp) rather than atomic order: atomic ranks change
the row order inside an expert from run to run, which for an expert with more than 64 local tokens decides which tokens fall
into its last <= 8-token pass (mma.sync, another summation order than register-sourced WGMMA), so outputs would differ by about 1e-4
relative between runs. Deterministic ranks make the outputs bitwise repeatable.
Combine accumulates as Marlin's fused finalize does at every call size (FMA). The variance is a separate mul + add of
the per-tile partials, whose form depends on the call size (see muse_spark_moe_wgmma_source).
"""
import numpy as np
import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc as _nvrtc
from sglang.srt.layers.muse_spark.muse_spark_moe_wgmma_source import cuda_source

H = 4096
I = 4096
SMEM_FUSED = 2 * 8 * 4096 + 64 + 257 * 32 + 4096   # two stages, queue slots, ActInfo table, per-thread scale slots: 77,920 B
SMEM_ROUTE = 96 * 1024                              # route_kernel dynamic shared memory limit (4 B per slot rank)
MAX_TOKENS = 2048                                   # 4 * 8 * M + 128 * local_count <= SMEM_ROUTE


def _chk(res, what):
    err = res[0]
    if int(err) != 0:
        raise RuntimeError(f"muse_spark_moe_wgmma: {what} failed: {err}")
    return res[1] if len(res) == 2 else res[1:]


def _nvrtc_cubin(src):
    prog = _chk(_nvrtc.nvrtcCreateProgram(src.encode(), b"muse_spark_moe_wgmma.cu", 0, [], []), "nvrtcCreateProgram")
    opts = [b"--std=c++17", b"--gpu-architecture=sm_90a"]
    err, = _nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(err) != 0:
        n = _chk(_nvrtc.nvrtcGetProgramLogSize(prog), "nvrtcGetProgramLogSize")
        log = b" " * n
        _nvrtc.nvrtcGetProgramLog(prog, log)
        raise RuntimeError("muse_spark_moe_wgmma: NVRTC compile failed: " + log.decode(errors="replace")[-2000:])
    n = _chk(_nvrtc.nvrtcGetCUBINSize(prog), "nvrtcGetCUBINSize")
    cubin = b" " * n
    _chk(_nvrtc.nvrtcGetCUBIN(prog, cubin), "nvrtcGetCUBIN")
    _nvrtc.nvrtcDestroyProgram(prog)
    return cubin


class _Mod:
    """The kernels of one build, loaded from an NVRTC cubin."""

    def __init__(self, src, dev_index):
        cubin = _nvrtc_cubin(src)
        with torch.cuda.device(dev_index):
            torch.empty(1, device=f"cuda:{dev_index}")  # makes the primary context current
            self.module = _chk(cu.cuModuleLoadData(cubin), "cuModuleLoadData")
            self.fns = {}
            for n in ("route_kernel", "fused_kernel", "combine_kernel"):
                f = _chk(cu.cuModuleGetFunction(self.module, n.encode()), "cuModuleGetFunction")
                smem = SMEM_FUSED if n == "fused_kernel" else (SMEM_ROUTE if n == "route_kernel" else 0)
                if smem:
                    err, = cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f"muse_spark_moe_wgmma: cuFuncSetAttribute failed: {err}")
                self.fns[n] = f
            self.occ = int(_chk(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.fns["fused_kernel"], 256, SMEM_FUSED),
                                "cuOccupancyMaxActiveBlocksPerMultiprocessor"))


_MODS = {}


def _module(dev_index):
    m = _MODS.get(dev_index)
    if m is None:
        m = _MODS[dev_index] = _Mod(cuda_source(), dev_index)
    return m


def attach(st):
    """Add this engine to a prepared state (prepare time, outside capture).
    Returns True when attached, False when this state or device cannot run it."""
    w13, w2 = st["w13_w"], st["w2_w"]
    dev = w13.device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (9, 0):
        return False
    if (w13.shape[0] > 256 or tuple(w13.shape[1:]) != (512, 64, 32, 4) or tuple(w2.shape[1:]) != (256, 64, 32, 4)
            or tuple(st["w13_s"].shape[1:]) != (512, 8, 32, 16) or tuple(st["w2_s"].shape[1:]) != (256, 8, 32, 16)):
        return False
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _module(didx)
    if mod.occ < 1:
        return False
    gs1 = (st["w13_gs"] * 2.0 ** -119).contiguous()   # exact: undoes the state's 2^119 encoding, keeps BF16(gs)
    gs2 = (st["w2_gs"] * 2.0 ** -119).contiguous()
    st["wgmma"] = {"mod": mod,
                 "sms": torch.cuda.get_device_properties(dev).multi_processor_count,
                 "gs1": gs1, "gs2": gs2, "ls": torch.zeros(1, dtype=torch.int32, device=dev)}
    return True


def forward(x, ids, tw, st, lc, launch):
    """Route, fused and combine for contiguous x BF16 [M, 4096], ids int32 [M, 8], tw FP32 [M, 8] (checked by the
    caller). launch: the caller's kernel launcher (fn, grid, block, smem, stream_ptr, args, pdl=...). Scratch tensors
    come from the active torch allocator, as in muse_spark_moe_kernels; route is a plain launch (completion boundary)."""
    g = st["wgmma"]
    fns = g["mod"].fns
    dev = x.device
    M = x.shape[0]
    P = M * 8
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty((P, 256), dtype=torch.float32, device=dev)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    xp = torch.empty_like(x)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    pdl = bool(st.get("pdl", False))
    ls = g["ls"].data_ptr()
    w13, s13, w2, s2 = st["w13_w"].data_ptr(), st["w13_s"].data_ptr(), st["w2_w"].data_ptr(), st["w2_s"].data_ptr()
    with torch.cuda.device(dev):
        launch(fns["route_kernel"], min(64, g["sms"]), 1024, 4 * P + 128 * lc, sp,
               (ids.data_ptr(), i32(M), ls, i32(lc), meta.data_ptr(), ss.data_ptr(), g["gs1"].data_ptr(),
                g["gs2"].data_ptr(), x.data_ptr(), xp.data_ptr()))
        # The fused kernel's second W/S arguments repeat the same weights, and its qoff argument is 0: every CTA takes every item from the queue.
        launch(fns["fused_kernel"], 2 * g["sms"], 256, SMEM_FUSED, sp,
               (w13, s13, x.data_ptr(), inter.data_ptr(), w2, s2, y.data_ptr(), st["nw"].data_ptr(), ss.data_ptr(),
                meta.data_ptr(), ls, i32(M), ids.data_ptr(), i32(lc), w13, s13, w2, s2, g["gs1"].data_ptr(),
                g["gs2"].data_ptr(), i32(0), xp.data_ptr()), pdl=pdl)
        launch(fns["combine_kernel"], 2 * M, 256, 0, sp,
               (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr()),
               pdl=pdl)
    return out
