"""Muse Spark NVFP4 routed experts for prefill-sized calls on Hopper (SM90): one EP rank's 32 local experts.

Motivation
    At prefill chunk sizes (16,384 tokens) the MoE is compute-bound; the WGS module's large path runs RS-wgmma with
    weights dequantized in registers per 32-token job, so it re-decodes every weight tile for each job of an expert.

Modifications
    A large-M grouped GEMM over the WGS module's resident expert layout (no second copy of the weights): per token slice
    a device kernel cuts the slice into windows of <= CAP local routes; per window route -> gather (activations sorted
    by expert) -> GEMM1 (gate/up, SwiGLU) -> GEMM2 -> finalize (post-expert norm, top-k sum). In the GEMMs a producer
    warpgroup dequantizes each weight tile once into swizzled shared memory and consumer warpgroups run SS wgmma
    m64n128k16 over 256-row expert-sorted activation tiles (BM 256 x BN 128), persistent, heaviest expert first.
    The layer uses this path for T >= MIN_T (8,192) tokens: with 8 routes per token over 256 experts the average
    expert then holds 8192 * 8 / 256 = 256 rows, one full BM tile; below that the 256-row tiles run mostly empty and
    the WGS module's kernels are used. Same rounding points as the WGS module (stock Marlin's BF16 roundings, FP32
    accumulation) and deterministic (fixed-order reductions), but not bitwise equal to it: the SS wgmma's k order
    differs. Scratch (gathered activations / y, intermediate, FP32 norm partials:
    17 KiB per route row, CAP rows) is allocated per call, so inside a captured graph it comes from the graph pool.
    The window pass count is fixed by the slice size (ceil(slice / (CAP / 8))), with no host-side route count;
    passes past the last token find empty windows and exit at once. CAP = 2.5 x slice holds real routing in one
    window (at most 2.005 x T local routes measured over two layers and 8 EP ranks at T 16,384); skewed routing that
    puts more on one rank takes extra passes, slower but exact.

Validation (single H200, real checkpoint weights)
    - Error against an FP32 reference equal to the WGS path's on every op case; global-id routing (base 96) against
      the WGS forward rel 1.3e-5..8.5e-5; 1 / 4 / 16 window passes, eager and graph capture-and-replay, bitwise.
    - 1.34x geomean (1.23-1.47) the WGS large path at T 16,384 and 1.20x (1.03-1.35) at T 8,192, two layers x 8 EP
      ranks, real routing, CUDA-graph timed.
    - Server time to first token -9.0% against the same stack without this module (3 paired AB/BA runs, 90% interval
      -10.4%..-7.3%; 81,920-token first turn, one GPU); KV pool -0.38% (per-call scratch from the graph pool).
"""
import logging
import pathlib
import time

import torch

logger = logging.getLogger(__name__)
HERE = pathlib.Path(__file__).resolve().parent
HD = 4096
SLICE = 16384   # tokens per slice: the window kernel holds a slice's route prefix in shared memory (<= 16,384 tokens)
CAP = (int(2.5 * SLICE) + 255) // 256 * 256   # route rows of the scratch (40,960)
BN = 128        # GEMM N tile; BM = 32768 // BN = 256 rows. BN 256 needs more registers than the 8-deep producer ring leaves
NS = 4          # shared-memory stages of the GEMM pipeline
PF = 0          # L2 prefetch distance of the producer's weight words (off)
NBUF = 8        # producer register ring: weight words NBUF - 1 k-iterations ahead
MIN_T = 8192    # T * 8 routes / 256 experts >= BM: the average expert fills one 256-row tile
BM = 32768 // BN


def _wgmma(n):
    """wgmma_ss<n>: one m64n{n}k16 SS wgmma, BF16 x BF16 -> FP32 in place, A / B K-major (no transpose)."""
    nr = n // 2
    regs = ", ".join(f"%{i}" for i in range(nr))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
    return ("template <> __device__ __forceinline__ void wgmma_ss<%d>(float (&d)[%d], uint64_t da, uint64_t db, int sd) {\n"
            '    asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"\n'
            '                 "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n'
            '                 : %s\n'
            '                 : "l"(da), "l"(db), "r"(sd));\n}\n') % (n, nr, nr + 2, n, regs, nr, nr + 1, outs)


def cuda_source():
    src = (HERE / "muse_spark_prefill_moe.cu").read_text()   # shipped copy: no env override of the kernel source
    gen = ("template <int N> __device__ __forceinline__ void wgmma_ss(float (&d)[N / 2], uint64_t da, uint64_t db, int sd);\n"
           + _wgmma(128) + _wgmma(256))
    assert src.count("// @@WGMMA@@") == 1 and src.count("constexpr int NBUF = 4;") == 1
    src = src.replace("constexpr int NBUF = 4;", f"constexpr int NBUF = {NBUF};")   # producer ring depth (build knob)
    return src.replace("// @@WGMMA@@", gen + "// generated above:")   # the rest of the marker line stays a comment


CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

int pm_gemm_launch(int ph, int bn, int ns, const uint8_t* wimg, const float* gs, const void* A, long long a_rows, void* out,
                   const int* meta, const float* w1, float* ss_part, int pf, int grid, cudaStream_t stream);
int pm_window_launch(const int* ids, int base, int T, int C, int NW, int* prefix, int* tb, cudaStream_t stream);
void pm_route_launch(const int* ids, int base, const int* tb, int w, int TC, int* meta, int* sorted_pair, int* pair_pos,
                     cudaStream_t stream);
void pm_gather_launch(const void* X, const int* meta, const int* sorted_pair, void* xg, cudaStream_t stream);
void pm_finalize_launch(const void* y, const int* pair_pos, const float* topk_w, const float* w1, const float* ss_part,
                        void* out, float eps, const int* tb, int w, cudaStream_t stream);
int pm_probe_launch(const uint8_t* img_e, int bn, int nt, int kit, void* out, cudaStream_t stream);
int pm_gemm_attrs(int ph, int bn, int ns, int* regs, int* local_bytes);

static void chk(const torch::Tensor& t, torch::ScalarType dt, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dt, name, ": CUDA, contiguous, dtype");
}
void gemm(int64_t ph, int64_t bn, int64_t ns, torch::Tensor wimg, torch::Tensor gs, torch::Tensor A, torch::Tensor out,
          torch::Tensor meta, torch::Tensor w1, torch::Tensor ss_part, int64_t pf, int64_t grid) {
    chk(wimg, torch::kUInt8, "wimg"); chk(gs, torch::kFloat32, "gs"); chk(A, torch::kBFloat16, "A");
    chk(out, torch::kBFloat16, "out"); chk(meta, torch::kInt32, "meta"); chk(w1, torch::kFloat32, "w1");
    chk(ss_part, torch::kFloat32, "ss_part");
    const int64_t per_e = (ph == 1 ? 8192 : 4096) / 256 * 16 * 4 * 9216;
    TORCH_CHECK(wimg.numel() == 32 * per_e, "wimg: 32 experts of ", per_e, " bytes");
    TORCH_CHECK(A.dim() == 2 && A.size(1) == 4096 && out.dim() == 2 && out.size(1) == 4096 && out.size(0) == A.size(0), "A / out");
    TORCH_CHECK(ss_part.numel() >= A.size(0) * 256 && gs.numel() == 32 && w1.numel() == 4096 && meta.numel() >= 136, "sizes");
    const int rc = pm_gemm_launch((int)ph, (int)bn, (int)ns, wimg.data_ptr<uint8_t>(), gs.data_ptr<float>(), A.data_ptr(),
                                  (long long)A.size(0), out.data_ptr(), meta.data_ptr<int>(), w1.data_ptr<float>(),
                                  ss_part.data_ptr<float>(), (int)pf, (int)grid, at::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(rc == 0, "pm_gemm_launch failed: ", rc);
}
void window(torch::Tensor ids, int64_t base, int64_t C, int64_t NW, torch::Tensor prefix, torch::Tensor tb) {
    chk(ids, torch::kInt32, "ids"); chk(prefix, torch::kInt32, "prefix"); chk(tb, torch::kInt32, "tb");
    const int64_t T = ids.size(0);
    TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 8 && C >= 8 && NW >= 1 && prefix.numel() >= T + 1 && tb.numel() >= NW + 1
                && NW * (C / 8) >= T, "window sizes: NW * (C / 8) must cover T");
    const int rc = pm_window_launch(ids.data_ptr<int>(), (int)base, (int)T, (int)C, (int)NW, prefix.data_ptr<int>(),
                                    tb.data_ptr<int>(), at::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(rc == 0, "pm_window_launch failed (T <= 16384 per slice): ", rc);
}
void route(torch::Tensor ids, int64_t base, torch::Tensor tb, int64_t w, int64_t TC, torch::Tensor meta, torch::Tensor sorted_pair,
           torch::Tensor pair_pos) {
    chk(ids, torch::kInt32, "ids"); chk(tb, torch::kInt32, "tb"); chk(meta, torch::kInt32, "meta");
    TORCH_CHECK(pair_pos.numel() >= ids.numel() && meta.numel() >= 136 && w + 1 < tb.numel(), "route sizes");
    pm_route_launch(ids.data_ptr<int>(), (int)base, tb.data_ptr<int>(), (int)w, (int)TC, meta.data_ptr<int>(),
                    sorted_pair.data_ptr<int>(), pair_pos.data_ptr<int>(), at::cuda::getCurrentCUDAStream().stream());
}
void gather(torch::Tensor X, torch::Tensor meta, torch::Tensor sorted_pair, torch::Tensor xg) {
    chk(X, torch::kBFloat16, "X"); chk(xg, torch::kBFloat16, "xg");
    TORCH_CHECK(X.size(1) == 4096 && sorted_pair.numel() >= xg.size(0), "gather sizes");
    pm_gather_launch(X.data_ptr(), meta.data_ptr<int>(), sorted_pair.data_ptr<int>(), xg.data_ptr(),
                     at::cuda::getCurrentCUDAStream().stream());
}
void finalize(torch::Tensor y, torch::Tensor pair_pos, torch::Tensor topk_w, torch::Tensor w1, torch::Tensor ss_part,
              torch::Tensor out, double eps, torch::Tensor tb, int64_t w) {
    chk(y, torch::kBFloat16, "y"); chk(topk_w, torch::kFloat32, "topk_w"); chk(out, torch::kBFloat16, "out");
    TORCH_CHECK(topk_w.numel() == out.size(0) * 8 && pair_pos.numel() >= out.size(0) * 8 && w + 1 < tb.numel(),
                "finalize sizes");
    pm_finalize_launch(y.data_ptr(), pair_pos.data_ptr<int>(), topk_w.data_ptr<float>(), w1.data_ptr<float>(),
                       ss_part.data_ptr<float>(), out.data_ptr(), (float)eps, tb.data_ptr<int>(), (int)w,
                       at::cuda::getCurrentCUDAStream().stream());
}
std::vector<int64_t> attrs(int64_t ph, int64_t bn, int64_t ns) {
    int regs = 0, local_bytes = 0;
    const int rc = pm_gemm_attrs((int)ph, (int)bn, (int)ns, &regs, &local_bytes);
    TORCH_CHECK(rc == 0, "pm_gemm_attrs failed: ", rc);
    return {regs, local_bytes};
}
void probe(torch::Tensor img_e, int64_t bn, int64_t nt, int64_t kit, torch::Tensor out) {
    chk(img_e, torch::kUInt8, "img_e"); chk(out, torch::kUInt8, "out");
    TORCH_CHECK(out.numel() == bn * 128, "probe out: bn * 128 bytes");
    const int rc = pm_probe_launch(img_e.data_ptr<uint8_t>(), (int)bn, (int)nt, (int)kit, out.data_ptr(),
                                   at::cuda::getCurrentCUDAStream().stream());
    TORCH_CHECK(rc == 0, "pm_probe_launch failed: ", rc);
}
"""


_EXT = None
_EXT_ERROR = None


def ext():
    """Build once per process (per-device build directory); a failed build is remembered and re-raised."""
    global _EXT, _EXT_ERROR
    if _EXT_ERROR is not None:
        raise RuntimeError(f"Muse prefill MoE extension build failed earlier: {_EXT_ERROR}")
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        from sglang.kernels.ops.moe.muse_spark_w4a16_moe import build_directory

        t0 = time.time()
        try:
            _EXT = load_inline(name="muse_spark_prefill_moe", build_directory=build_directory("muse_spark_prefill_moe"),
                               cpp_sources=[CPP_SRC], cuda_sources=[cuda_source()],
                               functions=["gemm", "window", "route", "gather", "finalize"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
                               extra_cflags=["-O3"])
        except Exception as exc:
            _EXT_ERROR = f"{type(exc).__name__}: {str(exc)[-2000:]}"
            raise
        logger.info("Muse prefill MoE extension ready in %.1f s", time.time() - t0)
    return _EXT


def n_windows(t, cap):
    """Window passes for a slice of t tokens: each window holds >= cap // 8 tokens until the last token."""
    return max(1, -(-t // (cap // 8)))


def _alloc(dev, slice_t, cap):
    return {"slice": slice_t, "cap": cap,
            "a": torch.empty((cap, HD), dtype=torch.bfloat16, device=dev),       # gathered A, then y
            "inter": torch.empty((cap, HD), dtype=torch.bfloat16, device=dev),
            "ss": torch.empty(cap * 256, dtype=torch.float32, device=dev),
            "meta": torch.zeros(136, dtype=torch.int32, device=dev),
            "sp": torch.empty(cap, dtype=torch.int32, device=dev),
            "pp": torch.empty(slice_t * 8, dtype=torch.int32, device=dev),
            "prefix": torch.empty(slice_t + 1, dtype=torch.int32, device=dev),
            "tb": torch.empty(n_windows(slice_t, cap) + 1, dtype=torch.int32, device=dev)}


def forward(x: torch.Tensor, local_ids: torch.Tensor, topk_weights: torch.Tensor, state: dict,
            expert_base: int = 0) -> torch.Tensor:
    """sum over local slots of topk_weights * rms_norm((1 + w) * y_s), BF16 [T, 4096], with muse_spark_wgs_moe.forward's
    contract and state: ids int32 [T, 8], a pick is local when id - expert_base is in [0, 32) (local ids with base 0,
    or the router's global ids with the rank's base). Graph-capturable (no host syncs)."""
    T = x.shape[0]
    out = torch.empty((T, HD), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    s = _alloc(x.device, min(T, SLICE), CAP)
    x = x.contiguous()
    ids = local_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    w, w1, nsm = state["w"], state["norm_w1"], state["nsm"]
    e = ext()
    for s0 in range(0, T, s["slice"]):
        s1 = min(T, s0 + s["slice"])
        nw = n_windows(s1 - s0, s["cap"])
        e.window(ids[s0:s1], expert_base, s["cap"], nw, s["prefix"], s["tb"])
        for wi in range(nw):
            e.route(ids[s0:s1], expert_base, s["tb"], wi, BM, s["meta"], s["sp"], s["pp"])
            e.gather(x[s0:s1], s["meta"], s["sp"], s["a"])
            e.gemm(1, BN, NS, w[12], w[2], s["a"], s["inter"], s["meta"], w1, s["ss"], PF, nsm)
            e.gemm(2, BN, NS, w[13], w[5], s["inter"], s["a"], s["meta"], w1, s["ss"], PF, nsm)
            e.finalize(s["a"], s["pp"], tw[s0:s1], w1, s["ss"], out[s0:s1], 1e-8, s["tb"], wi)
    return out
