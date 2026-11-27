# okc: problem=muse_moe_w4a16
# SPDX-License-Identifier: Apache-2.0
# Origins: vjeux/okc-2026; alygg77/okc-muse-spark-kernels (an idea: the K permutation)
"""Routed experts of Muse Spark's MoE layer on H200: NVFP4 W4A16 weights, top-8 of 256 experts (32 local under EP8),
width 4096, SwiGLU. One persistent CUDA kernel per launch computes out bf16 [M, 4096] = sum over each token's local
routes of topk_w x RMSNorm((1 + post_norm_w) x SwiGLU(x @ W13^T) @ W2^T).

Pipeline (every CTA, one per SM, one launch): routing (per-expert token lists and jobs, computed redundantly by each
CTA), phase A (gate + up GEMM, SwiGLU into a bf16 intermediate), phase B (down GEMM and the post-norm sums of squares)
over cost-balanced work units, then the final pass (RMSNorm, route weights, the sum per token). The time is the NVFP4
weight stream at HBM rate: the decode (7 ALU + 2 IMAD per 8 weights, PRMT scale decode) keeps pace with it.

Builds: moe.cu compiled with each row's -D flags; `run` picks the row by the token count M (VARIANTS):
    M        build   kernel                                                        scored loads (M)
    1-4      tiny    skinny mma.sync ring: a helper warp issues the TMA ring and   decode 1 (1)
                     the epilogues; bitwise sums of squares (MOE_SSDET)
    5-8      tiny2   the same, a shorter helper-warp tail                          verify 1 (8)
    9-16     mid     the same, experts of > 8 tokens split into 8-token jobs       decode 16 (16)
    17-63    d32     RS-wgmma: 4 consumer warpgroups split K of 64-row units,      decode 32 (32)
                     stream-K split units, TMA producer warps, no grid barrier
    >= 64    vb2     the same with a warm warp and one batched final pass          verify 16 (128), verify 32 (256)
M is served in slices of CHUNK_TOKENS (the scratch bound). The PRMT scale decode (every build above) is exact only
when every block-scale byte of the local experts is a positive normal e4m3 value (0x08..0x7E); otherwise prepare
selects VARIANTS_LUT (the shared-memory LUT decode, mma.sync builds only: tiny_lut, tiny2_lut, mid_lut, and mma_lut
for M >= 17). A layer's PDL form (pdl=True) is the same table minus LAYER_OFF's features plus LAYER_ON's.

Numerics: the weights are only repacked (bit and byte permutations, never requantized): the e2m1 codes in the layouts
the builds read, K permuted inside every 256-K stage for d32 / vb2 (MOE_KPERM: a lane's scale pairs are decoded once
per stage), and d32's block scales as a lossless 5-bit code with an escape (MOE_SCZ; decoded back and compared at
pack). Weights are decoded to BF16 (code x block scale) and multiplied with BF16 activations on tensor cores with
FP32 accumulation; the per-expert global scale is applied in FP32 in the epilogue. The gate / up and down GEMM outputs
are rounded to BF16 where SGLang's kernel keeps BF16; RMSNorm and the weighted sum are FP32.

Entry points: `prepare(weights, local_start, count, *, pdl=False)` builds the selected rows concurrently, packs,
configures the launches and checks every build against an FP32 reference (`verify`); `run(state, x, ids, wts, out)`
launches on the current stream; `kernel_fn(data, state)` is the judge adapter. State: persistent scratch (grid-barrier
counters, launch generations, flags, stream-K fix-ups) lives in `state`, so a state is not reentrant across concurrent
streams; the kernels synchronize across CTAs (persistent grid, one CTA per SM: prepare asserts the occupancy).

Derived from vjeux/okc-2026 muse_moe_w4a16.py (revision f35a41e), by vjeux (Christopher Chedeau), licensed under the
Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified by agol: the builds compiled in
parallel in prepare, the development diagnostics removed, the gate / up and down GEMM outputs rounded to BF16 as
SGLang's kernel keeps them, and the MOE_* features of moe.cu (routing, scheduling, synchronization, data layouts and
the d32 / vb2 / skinny build tables). The K permutation (MOE_KPERM) follows an idea published in
alygg77/okc-muse-spark-kernels (Apache License, Version 2.0). Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND.

This file is generated from modular sources (the kernel module, its CUDA source and the shared helpers it imports)
by one command; edit those, not this file.

Contents (one banner each, "# ==== <name> ===="):
  1. shared: muse_kernels.build, muse_kernels.build_all, muse_kernels.formats.nvfp4
  2. moe: the kernel module (its CUDA source, moe_CUDA, has its own contents list)
  3. judge entry points: prepare(weights), kernel_fn(data, state)
"""
import torch
from torch.utils.cpp_extension import load_inline

# ==== shared: muse_kernels.build ====
# Building a kernel module's CUDA extension, the same way for every module.

FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-Xcompiler", "-fno-gnu-unique"]
# The host launchers' return codes: 0 on success, a CUDA status (> 0: the runtime's cudaError_t, or the driver's
# CUresult from tensor-map encoding), or one of the launchers' own checks below (< 0).
LAUNCH_ERRORS = {
    -2: "the device query failed",
    -5: "the token count (or split count) is outside the kernel's range",
    -6: "the dynamic shared memory is above the device limit or could not be set",
    -7: "the occupancy query failed",
    -99: "no kernel instance for these arguments",
    -100: "the driver has no cuTensorMapEncodeTiled",
}


def check_launch(what: str, rc: int) -> None:
    """Raises `<what> failed: <meaning>` for a nonzero host launcher return code (LAUNCH_ERRORS)."""
    if rc > 0:
        rt = torch.cuda.cudart()
        raise RuntimeError(f"{what} failed: CUDA error {rc} ({rt.cudaGetErrorString(rt.cudaError(rc))})")
    if rc:
        raise RuntimeError(f"{what} failed: {LAUNCH_ERRORS.get(rc, f'code {rc}')}")




def build(name: str, cpp: str, cuda: str | None, functions: list[str] | None, extra: tuple[str, ...] = (),
          torch_headers: bool = False, **kwargs):
    """load_inline with FLAGS (+ extra) under `<name>_<hash of sources and flags>`: two versions of a module loaded in
    one process (a layer board's candidate and control) never share an extension, while identical copies do. name:
    short (the pinned image fails to import modules whose name reaches ~220 characters). cuda None: a host-only C++
    extension (e.g. cuBLASLt glue in a `.cpp` file, `cuda_source(__file__, ".cpp")`). kwargs: passed through (e.g.
    extra_ldflags for a library)."""
    import hashlib
    assert len(name) < 48, name
    key = repr((cpp, cuda, functions, FLAGS, extra, torch_headers, sorted(kwargs.items())))
    name = f"{name}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"
    return load_inline(name, cpp, cuda_sources=cuda, functions=functions, extra_cuda_cflags=FLAGS + list(extra),
                       no_implicit_headers=not torch_headers, with_pytorch_error_handling=False, verbose=False,
                       **kwargs)

# ==== shared: muse_kernels.build_all ====
# Building every kernel module of a layer at once (muse_kernels/README.md section 1): a layer's prepare calls each

def build_all(builders: list) -> list:
    """Run the zero-argument callables (e.g. `lambda: qkv1_build(pdl=True)`) concurrently and return their results in
    order; the first failure is re-raised. Threads suffice: load_inline runs nvcc / ninja in subprocesses."""
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max(1, len(builders))) as ex:
        return [f.result() for f in [ex.submit(b) for b in builders]]

# ==== shared: muse_kernels.formats.nvfp4 ====
# NVFP4 weights: E2M1 codes two per byte (element 2i in the low nibble), one E4M3 block scale per 16 values along K,

STAGE = 256  # K per KPERM stage
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # magnitude of each 3-bit code (bit 3 is the sign)


def nibbles(codes):
    """uint8 [..., K/2] -> uint8 [..., K]: one E2M1 code per entry, low nibble first."""
    return torch.stack((codes & 0xF, codes >> 4), -1).reshape(*codes.shape[:-1], codes.shape[-1] * 2)


def pack_nibbles(nib):
    """The inverse of nibbles: uint8 [..., K] (values < 16) -> uint8 [..., K/2]."""
    return (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)


def dequantize(codes, sf, gs):
    """FP32 [..., K] = e2m1(code) * block scale * tensor scale (sf float8_e4m3fn [..., K/16], gs a scalar)."""
    nib = nibbles(codes).long()
    mag = torch.tensor(E2M1, dtype=torch.float32, device=codes.device)[nib & 7]
    v = torch.where(nib >= 8, -mag, mag)
    k = v.shape[-1]
    v = v.view(*v.shape[:-1], k // 16, 16) * (sf.float() * torch.as_tensor(gs, dtype=torch.float32)).unsqueeze(-1)
    return v.view(*v.shape[:-2], k)


def kperm_pos(k):
    """KPERM position of k inside its stage (int or integer tensor): the formula the kernels use."""
    return ((k >> 2) & 3) * 64 + ((k >> 4) & 3) * 16 + ((k >> 1) & 1) * 8 + (k >> 6) * 2 + (k & 1)


def kperm_src(k, device=None):
    """LongTensor [k]: the original k held by each KPERM position (k a multiple of STAGE)."""
    if k % STAGE:
        raise ValueError(f"KPERM: K = {k} is not a multiple of {STAGE}")
    p = torch.arange(STAGE, device=device)
    lg, j, q, t, e = p >> 6, (p >> 4) & 3, (p >> 3) & 1, (p >> 1) & 3, p & 1
    src = 16 * (4 * t + j) + 4 * lg + 2 * q + e
    return (torch.arange(0, k, STAGE, device=device)[:, None] + src[None, :]).reshape(-1)


def kperm_codes(codes):
    """Packed E2M1 codes uint8 [rows, K/2] -> the same codes with K permuted inside every stage (KPERM), checked
    exact by the inverse (kperm_pos): RuntimeError if any code moved elsewhere."""
    nib = nibbles(codes)
    k = nib.shape[-1]
    out = pack_nibbles(nib[..., kperm_src(k, codes.device)])
    ks = torch.arange(k, device=codes.device)
    if not torch.equal(nibbles(out)[..., ks - ks % STAGE + kperm_pos(ks % STAGE)], nib):
        raise RuntimeError("KPERM: the code permutation is not exact")
    return out

# ==== moe: m>=1 moe ====
# Derived from vjeux/okc-2026 (Apache-2.0); MOE_KPERM follows an idea of alygg77/okc-muse-spark-kernels
# (Apache-2.0): the notice is in this file's docstring.

moe_CUDA = r"""// Routed experts of an NVFP4 W4A16 MoE layer on H200 (sm_90a), one persistent kernel per launch:
// out bf16 [M, 4096] = sum over each token's local top-8 routes of
// topk_w x RMSNorm((1 + post_norm_w) * SwiGLU(x @ W13^T) @ W2^T).
// One source, several builds: the host module compiles it with each build's -D flags (its VARIANTS table).
// Derived from vjeux/okc-2026 (Apache-2.0); MOE_KPERM follows an idea of alygg77/okc-muse-spark-kernels (Apache-2.0).
//
// Contents (one banner each, "// ==== <n>. <name> ===="):
//   1. knobs                                              7. fat path: 256-row units (mma.sync builds)
//   2. features                                           8. warp-specialized skinny ring (tiny, tiny2, mid)
//   3. constants, Params, shared memory, device helpers   9. WGS: RS-wgmma for every job (d32, vb2)
//   4. routing prologue                                  10. the kernel: moe_fused
//   5. unit epilogues                                    11. host: launch configuration and okc_run
//   6. skinny path: the shared-memory weight ring

// ==== 1. knobs ====
// Two flag families: OKC_* are the knobs of the inherited source (vjeux/okc-2026), MOE_* (section 2) this source's
// own features. Each build's values come from the host module's VARIANTS table; the defaults below apply otherwise.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
// final pass items: (token, column slice) spread over the CTAs; 0: one whole token per CTA
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
// skinny-only builds (FAST1_ON): the last warp issues the CTA's first OKC_FAST1 phase-A units before routing
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY)
// the phase-A ring's prefetch of phase-B units (OKC_CPF) also runs when the launch has fat jobs
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
// a fat unit's cost in skinny units for the static split (skinny_split): FCOST / FCOSTSB in phases A / B below
// OKC_BIGM tokens, FCOSTB / FCOSTBB from OKC_BIGM; values inherited unchanged from vjeux/okc-2026
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
// SKDYN (mma.sync builds with 8-token skinny jobs): the last OKC_DYNK skinny units per CTA of a phase are claimed at
// run time (dyn_pool)
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define SKDYN (!OKC_TINY && OKC_SKT == 8)
// fixed: a fat job's token tile (experts of more tokens are split into 64-token jobs; FT_T / 8 n-tiles size the fat
// accumulators and the WGS x slots)
#define OKC_FT_T 64
// skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (mid)
#ifndef OKC_SPLIT
#define OKC_SPLIT 0
#endif
// skinny-only builds (tiny, tiny2, mid): every job has <= SK_T tokens, no fat path
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
// compute warps per CTA (WGS builds: 16, four consumer warpgroups)
#ifndef OKC_NW
#define OKC_NW 8
#endif
// mma.sync builds without FAST1: units of its phase-A range a CTA issues as soon as the job table exists
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
// fixed: from 64 tokens moe_fused<BIG> inlines the fat stream and the split charges FCOSTB / FCOSTBB; below, the fat
// stream is a __noinline__ call (fat_stream_ni)
#define OKC_BIGM 64
// the phase-A skinny ring's last slots prefetch the CTA's first phase-B units
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
// skinny builds: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#ifndef OKC_WS
#define OKC_WS 0
#endif
// RS-wgmma builds (d32, vb2): 4 consumer warpgroups split K of 64-row units, plus TMA producer warps
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
// warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
// the PRMT + IMAD block-scale decode (SCD: exact for scale bytes 0x08..0x7E); 0: the shared-memory LUT decode
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
// skinny builds: the final item's topk_w / pos loaded before the barrier, ss + ybuf loads batched
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp (>= OKC_WSBLK)
// Passed by the builds, no default: OKC_NS / OKC_NSF the skinny / fat ring's slots; WS builds: OKC_WSB (the helper warp
// issues no refills; one arrival per partial buffer), OKC_WSBL / OKC_WSBLK (the last WSBLK phase-B units' epilogues
// run in the compute warps).

// columns per thread in the skinny final pass (tiny2: 2, with MOE_SSDFACTOR)
#ifndef MOE_SSDCOLS
#define MOE_SSDCOLS 4
#endif
// broadcast inverse norm from existing SSDET warp reduction; weight multiply stays postbarrier
#ifndef MOE_SSDFACTOR
#define MOE_SSDFACTOR 0
#endif

// ==== 2. features (default off; the host module's VARIANTS says which build turns each on) ====
// tiny: units strided over the CTAs (CTA c: c + i G) in both phases, so each CTA's phase B starts with the jobs whose
// phase A ends first; a stager warp polls each job's doneA and copies its inter rows into shared memory ahead of use
#ifndef MOE_JSB
#define MOE_JSB 0
#endif
// tiny (JSB): the helper warp keeps the current job's global scale in a register (one load per job), so its unit
// epilogue, which paces the job credits phase B waits on, has no dependent global load
#ifndef MOE_HGS
#define MOE_HGS 0
#endif
// tiny (JSB): the stager polls a job's credits with acquire loads, no fence.acq_rel.gpu before the inter copy
#ifndef MOE_SACQ
#define MOE_SACQ 0
#endif
// tiny: the FAST1 warp loads the route weights beside its topk_ids loads (into smem), so the final item's weights are
// no cold load in front of the grid barrier's fence
#ifndef MOE_FWEARLY
#define MOE_FWEARLY 0
#endif
// M=1 uses a compiler-constant token count, removing unreachable generic shape control.
#ifndef MOE_EXACT1
#define MOE_EXACT1 0
#endif
// the weights producer issues stage 2 only once stage 0 has landed (a smaller start burst)
#ifndef MOE_S0WAIT
#define MOE_S0WAIT 0
#endif
// phase B's epilogue forms each route's sum of squares (shuffles + red.add); final items are (token, 1024 columns),
// one load round trip, the first item's route weights loaded in routing
#ifndef MOE_EPISS
#define MOE_EPISS 0
#endif
// lane 0 of the weights producer runs the final pass dry (no stores) after its stream: warm code
#ifndef MOE_WPDRY
#define MOE_WPDRY 0
#endif
// phase B's designated finisher of a split unit keeps its own partial in registers
#ifndef MOE_BFIN
#define MOE_BFIN 0
#endif
// no grid barrier: the final pass waits per route on its expert's phase-B count (doneB); per-launch flags are double
// buffered
#ifndef MOE_NOGBAR
#define MOE_NOGBAR 0
#endif
// K permuted inside each 256-K stage (weights repacked, x / inter written to match): a lane's 4 scale pairs decode once
// per stage
#ifndef MOE_KPERM
#define MOE_KPERM 0
#endif
// KPERM's x gather permutes at the loads (4 x 4 B loads, one 16 B store); 0: at the stores
#ifndef MOE_KPERM_XLOAD
#define MOE_KPERM_XLOAD 0
#endif
// KPERM's phase-A epilogue: lanes g, g ^ 1 swap one value, each stores one bf16x2 of xB
#ifndef MOE_XBP
#define MOE_XBP 0
#endif
// the launch-generation reads move from thread 0 to the last consumer warp
#ifndef MOE_GENWARP
#define MOE_GENWARP 0
#endif
// every consumer thread loads the launch generation at the start, thread 0 stores it after routing
#ifndef MOE_GENLATE
#define MOE_GENLATE 0
#endif
// the stage ranges by the whole x-producer warp (lane = job: <= 32 jobs, M <= 63)
#ifndef MOE_WRANGES
#define MOE_WRANGES 0
#endif
// the x gather finds a row's job by one ballot (lane = job: <= 32 jobs), warp 0 releases xready
#ifndef MOE_GBALLOT
#define MOE_GBALLOT 0
#endif
// a third producer warp (warm warp) walks the kernel's end dry; the end is the function wgs_end
#ifndef MOE_WARMEND
#define MOE_WARMEND 0
#endif
// skinny ring (WS builds): rows g, g + 8 of a chunk's scales in one PRMT + IMAD word (PRMT decode only)
#ifndef MOE_SCPAIR
#define MOE_SCPAIR 0
#endif
// skinny ring (WS builds): thread 0's ring refill reads no shared memory after the per-unit CTA barrier
#ifndef MOE_EARLYRF
#define MOE_EARLYRF 0
#endif
// skinny ring (WS builds): the static split charges a CTA for each job boundary in its range (the switch's x reload;
// phase B: also the doneA read), so straddling CTAs take fewer units
#ifndef MOE_CSPLIT
#define MOE_CSPLIT 0
#endif
// skinny ring: the helper's unit job / row block by shifts; its ss sums by a fire-and-forget global red
#ifndef MOE_HSLIM
#define MOE_HSLIM 0
#endif
// skinny ring (WS builds): a refill warp issues every ring refill, its source computed ahead, as soon as each compute
// warp released the slot after its last read (S.wse), not behind the per-unit barrier on thread 0's path
#ifndef MOE_RWARP
#define MOE_RWARP 0
#endif
// tiny2 / mid: jobs split into an early and a late group; each CTA runs its share of the early group's phase-A units,
// then the late group's, then the same for phase B. A stager warp copies x's token rows (tiny2) and the phase-B
// switches' inter rows
#ifndef MOE_G2
#define MOE_G2 0
#endif
// mid (G2): the stager copies a staged switch's rows with one lane's bulk copies (not 16 cp.async per lane and row)
// and ends its phase-B credit poll in one acquire load (no fence.acq_rel.gpu): with few jobs phase B waits on them
#ifndef MOE_G2BULK
#define MOE_G2BULK 0
#endif
// tiny / tiny2: moe_fused's body is also a device function, moe_skinny_entry, that a caller's persistent kernel runs
// after its own phase: MoE's shared memory starts MOE_SOFF bytes in and its named barriers are MOE_BAR_*
#ifndef MOE_ENTRY
#define MOE_ENTRY 0
#endif
#if MOE_ENTRY
// the byte offset of MoE's shared memory (Smem, then the weight ring and x / inter buffers): a multiple of 128
#ifndef MOE_SOFF
#define MOE_SOFF 0
#endif
// the compute warps' CTA barrier (NT threads)
#ifndef MOE_BAR_CTA
#define MOE_BAR_CTA 1
#endif
// the join of the compute and role warps (NTL threads)
#ifndef MOE_BAR_JOIN
#define MOE_BAR_JOIN 2
#endif
// the helper warp's own barrier (32 threads)
#ifndef MOE_BAR_HLP
#define MOE_BAR_HLP 15
#endif
// the refill warp's own barrier (32 threads)
#ifndef MOE_BAR_RFL
#define MOE_BAR_RFL 14
#endif
#endif
// skinny ring: each phase-B unit stores its routes' sums of squares in its own slot; the final pass sums a route's 256
// slots in one fixed order (bitwise-stable replays)
#ifndef MOE_SSDET
#define MOE_SSDET 0
#endif
// the experts' global scales (x 2^62) in shared memory, copied by the weights producer before the join
#ifndef MOE_GS
#define MOE_GS 0
#endif
// host side only: prepare stores each MOE_SCZ word rotated right by 5 bits, the one form the decode below reads
// (pair 0 is then the word itself, its escape test one compare)
#ifndef MOE_SCZR
#define MOE_SCZR 0
#endif
// the weights stream reads w[14] / w[15]: the KPERM copies with a lane's 8 block-scale bytes of a stage as 5-bit
// offsets from 0x60 (5 B instead of 8); offset 31 escapes the record (raw bytes from w[12] / w[13])
#ifndef MOE_SCZ
#define MOE_SCZ 0
#endif
// phase A order: trailing partial, whole units but the last, leading partial, last unit: the unit ends fall at
// (g1 % 16) + 16 k stages, spread over the CTAs, not at the range length mod 16 for all
#ifndef MOE_ADISP
#define MOE_ADISP 0
#endif
// ybuf as bf16 pair rows (rows g, g + 8 side by side): whole 32 B sectors, 1 + post_norm_w in the final
#ifndef MOE_YBP
#define MOE_YBP 0
#endif
// phase A's whole-unit doneAs releases by the warm warp (the consumers arrive on a named barrier and
// go on): the release's GPU fence does not hold a warpgroup at its next wgmma
#ifndef MOE_RELW
#define MOE_RELW 0
#endif
// wgs_end's grid barrier: each CTA arrives with one red.release; CTA 0 bumps the launch generation after it
#ifndef MOE_EBAR
#define MOE_EBAR 0
#endif
// the XBP / YBP unit epilogues read the job's tables and build the store address once per unit, not per n-tile
// (st_keep's memory clobber forces a reload after every store); SiLU's exp flushes denormals
#ifndef MOE_EPIF
#define MOE_EPIF 0
#endif
// the weights slot's release without the proxy fence: the arrive depends on the slot's last loaded word
#ifndef MOE_NOPF
#define MOE_NOPF 0
#endif
// one full barrier per stage for the weights and the x slot (both producers arrive): one wait per stage
#ifndef MOE_FULL1
#define MOE_FULL1 0
#endif
// the stage loop's bookkeeping: the stage count rides on seq, the x descriptor is one multiply-add
#ifndef MOE_BOOK
#define MOE_BOOK 0
#endif
// MOE_BFIN's finisher at the CTA's end: the weights producer copies the other shares' partials into the next weight
// slot
#ifndef MOE_BPRE
#define MOE_BPRE 0
#endif
// wgs_end: (1 + post_norm_w) of a thread's 8 features in one 16 B load issued before the grid barrier
#ifndef MOE_FINW
#define MOE_FINW 0
#endif
// the phase-B epilogue forms each route's sum of squares per 16-row block into a fixed slot [route][256] (no atomics)
#ifndef MOE_FINSS
#define MOE_FINSS 0
#endif
// MOE_FINSS's epilogue reads post_norm_w from shared memory (bf16 pairs stored by the x gather over S.eid / S.ent)
#ifndef MOE_FINSM
#define MOE_FINSM 0
#endif
// MOE_BOOK's rotated x-slot empty barriers alone (slot s's at BX_E + (s + 1) % 3)
#ifndef MOE_XROT
#define MOE_XROT 0
#endif
// d32's phase-A per-stage cost row (OKC_WGSA): the default row's n-tile surcharges x 1.75, since multi-tile jobs
// (d32's popular experts: 9-32 tokens) cost more per stage than the row fitted on larger batches charges
#ifndef MOE_CTAB
#define MOE_CTAB 0
#endif
// d32: a fix-up warp counts / finishes the split shares (consumers only add partials, no L2 round trips held)
#ifndef MOE_FXW
#define MOE_FXW 0
#endif
// d32: the fix-up warp also releases phase A's whole units (MOE_RELW's hand-off: no warpgroup holds the release fence)
#ifndef MOE_FXWU
#define MOE_FXWU 0
#endif
// d32 (layer form): a smaller wgs_flush, which is inlined at every piece end: phase B's only pending work is a count
// (no finisher path), phase A's read-back runs one epilogue copy for its two tiles and one doneA release
#ifndef MOE_FLSLIM
#define MOE_FLSLIM 0
#endif
// tiny (layer form): the L2 hint on the weight copies only (evict first); the inter / ybuf stores stay plain, so the
// layer's next kernel keeps its own lines
#ifndef MOE_L2HW
#define MOE_L2HW 0
#endif
// layer form: start code sized for the build's M range (less code to fetch in a layer): routing's loops rolled, no LUT
// fill; d32 (M <= 63): x rows 2 at a time, one job-row scan pass, wgs_cta_of in 32 bits; skinny builds (M <= 16): no
// fat-job code in routing, the helper's ring prologue rolled; tiny / tiny2: the FAST1 warp's barrier inits rolled
#ifndef MOE_SLIM
#define MOE_SLIM 0
#endif
// vb2 (layer form): MOE_SLIM's rolled routing loops and no LUT fill (not its 32-bit wgs_cta_of: it re-schedules vb2's
// stage loops), and rolled job-row scan, fat-job table, final-pass token and zeroing loops: less code to fetch
#ifndef MOE_VSLIM
#define MOE_VSLIM 0
#endif
// vb2: its own per-stage cost rows (OKC_WGSA / OKC_WGSB), fitted to vb2's per-CTA phase times in a layer
#ifndef MOE_VROW
#define MOE_VROW 0
#endif
// vb2 start: x gather by token owner (CTA c: tokens c + h G, its final-pass tokens): the x producer bulk-copies those
// rows + post_norm_w into the third x slot before routing; after routing the consumers store each local route's chunks
// into xA; xready counts the row gather's totals (each job's row 0 also counts the padding)
#ifndef MOE_GTOK
#define MOE_GTOK 0
#endif
// MOE_GTOK's xready is released by the warm warp: the consumers leave each route's job in shared memory, arrive on
// barrier 8 and go on to WS_JOIN; the warm warp waits on barrier 8, releases, then waits for the ranges (barrier 9)
#ifndef MOE_GREL
#define MOE_GREL 0
#endif
// vb2 start: routing's warp 0 also forms the jobs' padded-row bases (S.jrow); the consumers arrive on barrier 7 (the x
// producer's ranges) right after the job tables, before the entry scatter
#ifndef MOE_RTE
#define MOE_RTE 0
#endif
// vb2 start: the weights producer streams once the x producer's stage ranges are ready (barrier 9), not at WS_JOIN
#ifndef MOE_WEARLY
#define MOE_WEARLY 0
#endif
// vb2 start: MOE_WRANGES's one-chunk warp ranges (inline in the x producer) when the jobs fit one warp, else wgs_ranges
#ifndef MOE_WRG
#define MOE_WRG 0
#endif
// wgs_end: per-job readiness (doneB: two copies in p.doneA[264..], by the launch counter p.doneA[256]) instead of the
// grid barrier: each CTA counts its phase-B units (stage 0 in its range) per job and arrives without waiting; warp
// e % 16 reads entry e's row and slots once its job's 16 units are counted; only blocks 0..2 (the flag zeroing) wait
// for the barrier, after their output stores
#ifndef MOE_FINR
#define MOE_FINR 0
#endif
#define MOE_ANY                                                                                                    \
  (MOE_CTAB || MOE_XROT || MOE_GTOK || MOE_GREL || MOE_RTE || MOE_WEARLY || MOE_WRG || MOE_FINR || MOE_FINSM ||    \
   MOE_FINW || MOE_FINSS || MOE_FULL1 || MOE_BOOK || MOE_NOPF || MOE_BPRE || MOE_EPIF || MOE_EBAR || MOE_S0WAIT || \
   MOE_EPISS || MOE_WPDRY || MOE_BFIN || MOE_NOGBAR || MOE_KPERM || MOE_GENWARP || MOE_GENLATE || MOE_WRANGES ||   \
   MOE_GBALLOT || MOE_WARMEND || MOE_YBP || MOE_GS || MOE_RELW || MOE_ADISP || MOE_SCZ || MOE_FXW ||               \
   MOE_VROW || MOE_FXWU || MOE_VSLIM || MOE_FLSLIM)
#if MOE_ANY && !OKC_WGS
#error "these MOE_* features are changes of the WGS build"
#endif
#if MOE_JSB && !(OKC_TINY && OKC_WS && OKC_WSB && FAST1_ON && !OKC_SPLIT && !MOE_CSPLIT && !MOE_EARLYRF && !SKDYN)
#error "MOE_JSB is a change of the tiny build's WS ring (FAST1 preissue, static split)"
#endif
#if MOE_SACQ && !MOE_JSB
#error "MOE_SACQ is a change of MOE_JSB's stager"
#endif
#if MOE_ENTRY && !(OKC_TINY && OKC_WS && !OKC_SPLIT && (MOE_JSB || MOE_G2) && !MOE_EXACT1)
#error "MOE_ENTRY: the tiny / tiny2 builds' body (JSB or G2 ring, M from Params)"
#endif
#if MOE_HGS && !MOE_JSB
#error "MOE_HGS is a change of MOE_JSB's helper warp"
#endif
#if (MOE_SCPAIR || MOE_EARLYRF || MOE_CSPLIT || MOE_HSLIM) && !OKC_WS
#error "MOE_SCPAIR / MOE_EARLYRF / MOE_CSPLIT / MOE_HSLIM are changes of the skinny ring with the helper warp (OKC_WS)"
#endif
#if MOE_SSDCOLS != 4 && !(MOE_SSDFACTOR && MOE_SSDET && OKC_WS && OKC_TINY && OKC_FINCOL && OKC_FINPF && !OKC_WGS)
#error "MOE_SSDCOLS: final-only inverse SSDET skinny column pass"
#endif
#if MOE_G2BULK && !(MOE_G2 && OKC_SPLIT)
#error "MOE_G2BULK is a change of mid's G2 stager"
#endif
#if MOE_G2 && !(MOE_RWARP && OKC_TINY && FAST1_ON && OKC_SPLIT == MOE_CSPLIT && !SKDYN)
#error "MOE_G2 is a change of the tiny2 / mid builds' WS ring with the refill warp (FAST1 preissue, static split)"
#endif
#if MOE_RWARP && !(OKC_WS && OKC_WSB && !MOE_JSB && !MOE_EARLYRF)
#error "MOE_RWARP: the WS ring's refills by a refill warp (thread 0's refill path without JSB / EARLYRF)"
#endif
#if MOE_SSDFACTOR && !MOE_SSDET
#error "MOE_SSDFACTOR needs SSDET routewarp mapping and both SSDET callers"
#endif
#if MOE_SSDET && !(OKC_WS && OKC_TINY && OKC_FINCOL && OKC_FINPF && OKC_NW == 8)
#error "MOE_SSDET: the skinny ring with the helper warp (OKC_WS, tiny builds) and the column final pass, 8 warps"
#endif
#if MOE_CSPLIT && !(OKC_SPLIT && !SKDYN)
#error "MOE_CSPLIT replaces the static split of the SPLIT (mid) build's FAST1 preissue, helper ranges and run_phase"
#endif
#if MOE_EPISS != MOE_NOGBAR
#error "MOE_EPISS's final pass waits on MOE_NOGBAR's doneB counts (and MOE_NOGBAR has no other final pass)"
#endif
#if MOE_WPDRY && !MOE_EPISS
#error "MOE_WPDRY runs MOE_EPISS's final pass dry"
#endif
#if MOE_YBP != MOE_WARMEND
#error "MOE_WARMEND's final pass reads MOE_YBP's bf16 pair rows (and MOE_YBP has no other reader)"
#endif
#if (MOE_KPERM_XLOAD || MOE_XBP || MOE_SCZ) && !MOE_KPERM
#error "MOE_KPERM_XLOAD / MOE_XBP / MOE_SCZ are forms of MOE_KPERM"
#endif
#if MOE_GENWARP && MOE_GENLATE
#error "MOE_GENWARP and MOE_GENLATE move the same generation read"
#endif
#if MOE_WARMEND && (MOE_NOGBAR || MOE_WPDRY)
#error "MOE_WARMEND keeps the grid barrier, in its own end"
#endif
#if MOE_EBAR && !MOE_WARMEND
#error "MOE_EBAR is a change of MOE_WARMEND's wgs_end"
#endif
#if MOE_EPIF && !(MOE_XBP && MOE_YBP && MOE_GS)
#error "MOE_EPIF is a form of the MOE_XBP / MOE_YBP epilogues with MOE_GS's scales"
#endif
#if (MOE_FINW || MOE_FINSS) && !(MOE_WARMEND && MOE_YBP)
#error "MOE_FINW / MOE_FINSS are changes of MOE_WARMEND's final pass (YBP rows)"
#endif
#if MOE_FINSS && !(MOE_EPIF && MOE_FINW)
#error "MOE_FINSS's epilogue is a form of MOE_EPIF's; its final pass keeps MOE_FINW's early norm-weight load"
#endif
#if MOE_FINSM && !MOE_FINSS
#error "MOE_FINSM is a form of MOE_FINSS's epilogue"
#endif
#if MOE_BPRE && !MOE_BFIN
#error "MOE_BPRE prefetches MOE_BFIN's designated finisher's partials"
#endif
#if MOE_RELW && !MOE_WARMEND
#error "MOE_RELW's releases run in MOE_WARMEND's warm warp"
#endif
#if MOE_SLIM && !OKC_PRMTSC
#error "MOE_SLIM drops the LUT fill: a build with the PRMT scale decode"
#endif
#if MOE_VSLIM && !(OKC_WGS && OKC_PRMTSC && MOE_RTE && !MOE_SLIM)
#error "MOE_VSLIM: vb2's start (RTE routing, PRMT scale decode), instead of MOE_SLIM"
#endif
#if MOE_FLSLIM && (MOE_FXW || MOE_RELW || MOE_EPIF)
#error "MOE_FLSLIM: d32's layer-form flush (no fix-up / warm-warp releases; phase B's finisher in wgs_seg)"
#endif
#if MOE_FXWU && !(MOE_FXW && MOE_ADISP)
#error "MOE_FXWU's releases run in MOE_FXW's fix-up warp, in MOE_ADISP's piece order"
#endif
#if MOE_GTOK && !(MOE_KPERM_XLOAD && MOE_FINSM && MOE_WARMEND && !MOE_GBALLOT)
#error "MOE_GTOK is a form of the KPERM_XLOAD gather with MOE_FINSM's table (vb2)"
#endif
#if MOE_GREL && !(MOE_GTOK && MOE_RELW)
#error "MOE_GREL moves MOE_GTOK's releases into MOE_RELW's warm warp"
#endif
#if MOE_RTE && !(OKC_WGS && MOE_GENLATE)
#error "MOE_RTE: vb2's routing"
#endif
#if MOE_WEARLY && !(MOE_WARMEND && MOE_GS)
#error "MOE_WEARLY: vb2's weights producer"
#endif
#if MOE_WRG && MOE_WRANGES
#error "MOE_WRG is MOE_WRANGES with a fallback"
#endif
#if MOE_FINR && !(MOE_FINSS && MOE_EBAR && MOE_GENLATE)
#error "MOE_FINR is a change of MOE_FINSS / MOE_EBAR's end (vb2)"
#endif

// ==== 3. constants, Params, shared memory, device helpers ====
namespace okc {

// L2 cache hints on the weight copies and the inter / ybuf stores (0: none)
#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights evict first; inter and ybuf (re-read later) evict last
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
#if MOE_L2HW
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#else
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)),
               "l"(0x14F0000000000000ull)
               : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#endif
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
// launched: NT compute threads + helper warp (WS) | weights and x producer warps (WGS; + the warm warp, MOE_WARMEND)
constexpr int NTL = NT + (OKC_WGS  ? (MOE_WARMEND || MOE_FXW ? 96 : 64)
                          : OKC_WS ? (MOE_G2                 ? 96
                                      : MOE_JSB || MOE_RWARP ? 64
                                                             : 32)
                                   : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#if OKC_WS || OKC_WGS
// CTA_SYNC: a barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier
// 2). Barriers 2 (WS_JOIN), 7 and 9 are reached by different warps at different instructions, so they use the
// non-aligned barrier.sync / barrier.arrive (bar.sync is .aligned: every thread at one instruction); the helper and
// refill warps first pass a barrier of their own (count 32): ptxas then knows them converged (no divergent path).
// MOE_ENTRY: the skinny builds' ids are MOE_BAR_*
#if MOE_ENTRY
#define MOE_STR_(x) #x
#define MOE_STR(x) MOE_STR_(x)  // (ids spliced into the asm text: an "n" operand reorders the code around it)
#define CTA_SYNC() asm volatile("bar.sync " MOE_STR(MOE_BAR_CTA) ", %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("barrier.sync " MOE_STR(MOE_BAR_JOIN) ", %0;\n" ::"n"(NTL) : "memory")
#define WS_ARRIVE() asm volatile("barrier.arrive " MOE_STR(MOE_BAR_JOIN) ", %0;\n" ::"n"(NTL) : "memory")
#define HLP_SYNC() asm volatile("bar.sync " MOE_STR(MOE_BAR_HLP) ", 32;\n" ::: "memory")
#define RFL_SYNC() asm volatile("bar.sync " MOE_STR(MOE_BAR_RFL) ", 32;\n" ::: "memory")
#else
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("barrier.sync 2, %0;\n" ::"n"(NTL) : "memory")
#define WS_ARRIVE() asm volatile("barrier.arrive 2, %0;\n" ::"n"(NTL) : "memory")
#define HLP_SYNC() asm volatile("bar.sync 15, 32;\n" ::: "memory")
#define RFL_SYNC() asm volatile("bar.sync 14, 32;\n" ::: "memory")
#endif
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
#define OKC_SKT 8  // fixed: a skinny job's tokens (one 8-token n-tile)
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) {
  const int d = G * OKC_DYNK;
  return SKDYN ? (d < nS ? d : nS) : 0;
}
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA;
  const uint4* sA;
  const float* gsA;
  const uint4* wB;
  const uint4* sB;
  const float* gsB;
  const uint32_t* lut;
  const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf;
  const unsigned char* wBf;
  const unsigned char* wAu;
  const unsigned char* wBu;
  const unsigned char* wAn;
  const unsigned char* wBn;  // the K-permuted copies (w[12], w[13]): SCZ escapes
  const unsigned char* wAs;
  const unsigned char* wBs;
  __nv_bfloat16* xA;
  __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;
  int* doneAs;        // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  uint32_t zero;
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  int M, lo, nloc;
  int* ctr;              // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;             // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
#if MOE_G2
  int wsr[8];
  uint64_t gxful, gxemp;
  int gxsw[NW];
#else
  int wsr[4];
#endif
#if MOE_JSB
  uint64_t xful[2], xemp[2];
  int jcred;
#endif
#endif
#if OKC_WGS
#if MOE_FXWU
  uint64_t bars[25];  // + WGS_RELF
#else
  uint64_t bars[24];   // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
#endif
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];
#if MOE_EPISS
  float fw[8];
#endif
#if MOE_NOGBAR
  int* fl;
#endif
  float gsc[2][32];
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;         // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
#if MOE_SSDET
  float ssd[8];
#endif
#if MOE_FWEARLY
  float fwt[32];  // the route weights topk_w[M][8] (M <= 4), loaded at the start by the FAST1 warp
#endif
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};

// floor(a * c / G) without an integer divide: a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p)
    --q;
  else if ((q + 1) * G <= p)
    ++q;
  return q;
}
#if MOE_CSPLIT
// the first unit of CTA c in a phase of nj jobs of 2^lg units each, on a cost axis in quarter units where every job
// boundary costs sw more (T c < 2^24: nj <= 48 for M <= 16)
constexpr int CSW_A = 3, CSW_B = 5;
__device__ __forceinline__ int cpos(int b, int lg, int sw) {
  const int jc = (4 << lg) + sw;
  int k = __float2int_rz((float)b * __fdividef(1.f, (float)jc));
  if (k * jc > b)
    --k;
  else if ((k + 1) * jc <= b)
    ++k;
  return (k << lg) + min((b - k * jc) >> 2, 1 << lg);
}
__device__ __forceinline__ int csplit(int nj, int lg, int sw, int c, int G, float rG) {
  if (nj == 0) return 0;
  return cpos(muldiv_g(nj * ((4 << lg) + sw) - sw, c, G, rG), lg, sw);
}
#if MOE_G2
// G2 on mid: CTA c's ranges (S.wsr): phase A's early group by csplit, its late group the rest of the CTA's whole-phase
// share; phase B likewise (its late range gets the rest unless the late group has < 2 units per CTA)
__device__ __forceinline__ void g2_csplit(int nj, int c, int G, float rG, int* r) {
  constexpr int JCA = (4 << RB_A_LOG) + CSW_A, JCB = (4 << RB_B_LOG) + CSW_B;
  const int je = (nj + 1) >> 1;
  const int a0 = csplit(nj, RB_A_LOG, CSW_A, c, G, rG), a1 = csplit(nj, RB_A_LOG, CSW_A, c + 1, G, rG);
  r[0] = csplit(je, RB_A_LOG, CSW_A, c, G, rG);
  r[1] = csplit(je, RB_A_LOG, CSW_A, c + 1, G, rG);
  r[2] = (je << RB_A_LOG) + a0 - r[0];
  r[3] = (je << RB_A_LOG) + a1 - r[1];
  r[4] = csplit(je, RB_B_LOG, CSW_B, c, G, rG);
  r[5] = csplit(je, RB_B_LOG, CSW_B, c + 1, G, rG);
  int b0, b1;
  if (((nj - je) << RB_B_LOG) >= 2 * G) {
    const int tot = nj * (JCA + JCB) - CSW_B;
    b0 = cpos(muldiv_g(tot, c, G, rG) - ((a0 >> RB_A_LOG) * JCA + 4 * (a0 & (RB_A - 1))), RB_B_LOG, CSW_B);
    b1 = cpos(muldiv_g(tot, c + 1, G, rG) - ((a1 >> RB_A_LOG) * JCA + 4 * (a1 & (RB_A - 1))), RB_B_LOG, CSW_B);
  } else {
    b0 = csplit(nj, RB_B_LOG, CSW_B, c, G, rG);
    b1 = csplit(nj, RB_B_LOG, CSW_B, c + 1, G, rG);
  }
  r[6] = (je << RB_B_LOG) + b0 - r[4];
  r[7] = (je << RB_B_LOG) + b1 - r[5];
}
#endif
#endif
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
extern __shared__ __align__(16) unsigned char smem_raw[];
#if MOE_ENTRY
#define MOE_SMEM (smem_raw + MOE_SOFF)  // MoE's shared memory: Smem, then the ring and the x / inter buffers
static_assert(MOE_SOFF % 128 == 0, "MOE_SOFF: Smem's and the ring's alignment");
#else
#define MOE_SMEM smem_raw
#endif
__device__ __forceinline__ float* ss_cur();
#if MOE_FINSM
// post_norm_w as bf16 pairs [16-row block][g] = (row g, row g + 8), 8 KB over S.eid / S.ent (free after the x gather)
constexpr size_t FINSM_OFF = (offsetof(Smem, eid) + 15) & ~(size_t)15;
static_assert(FINSM_OFF + 8192 <= offsetof(Smem, pos), "MOE_FINSM: the pair table fits S.eid + S.ent");
__device__ __forceinline__ uint32_t* finsm_tab() { return reinterpret_cast<uint32_t*>(smem_raw + FINSM_OFF); }
#endif
#if MOE_SSDET
// the per-unit sums of squares, [route][phase-B row block], in ybuf rows the skinny builds never reach (M <= 16)
__device__ __forceinline__ float* ssd_part(const Params& p) { return p.ybuf + (size_t)(EMAX - 8) * HD; }
static_assert(16 * 8 * RB_B <= 8 * HD, "MOE_SSDET slots: 128 routes of RB_B");
#endif
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126). Prepacked
// bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M, r3 = (rotl(q,4) & 0x81808180) |
// (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights; r0 bits as stored, r1 = word << 4, r2 =
  // rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift; as a multiply it runs on the FMA pipe
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}

// ==== 4. routing prologue (every CTA, identical result) ====
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_WGS
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#if MOE_EPISS
    const int tkw = blockIdx.x >> 2;
    const float fwv = (tid >= NT - 8 && tkw < p.M) ? __ldg(p.topk_w + tkw * 8 + (tid & 7)) : 0.f;
    if (tid >= NT - 8) S.fw[tid & 7] = fwv;
#endif
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#if MOE_SLIM
#pragma unroll 1
#else
#pragma unroll 8
#endif
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
#if MOE_SLIM || MOE_VSLIM
#pragma unroll 1
#endif
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj =
        (tot + SK_T - 1) / SK_T;
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
#if MOE_SLIM && OKC_TINY
    // (skinny builds: no fat job; tiny / tiny2: tot <= M <= 8 = SK_T, mid: split jobs)
    int si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) si += v2;
    }
    const int nfTot = 0, nsTot = __shfl_sync(0xffffffffu, si, 31);
    int sj = si - nsj;
#else
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) {
        fi += v1;
        si += v2;
      }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
#if MOE_VSLIM
#pragma unroll 1
#endif
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane;
      S.jS[fj + q] = off + q * FT_T;
      S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#endif
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) {
      S.jE[sj + q] = lane;
      S.jS[sj + q] = off + q * SK_T;
      S.jC[sj + q] = min(SK_T, tot - q * SK_T);
    }
#else
    if (nsj) {
      S.jE[sj] = lane;
      S.jS[sj] = off;
      S.jC[sj] = tot;
    }
#endif
    if (lane == 0) {
      S.njF = nfTot;
      S.njS = nsTot;
    }
    __syncwarp();
#if MOE_RTE
    {
      const int nj = nfTot + nsTot;
      int carry = 0;
#if MOE_VSLIM
#pragma unroll 1
#endif
      for (int j0 = 0; j0 < nj; j0 += 32) {
        const int j = j0 + lane;
        const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
        int incl = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += t;
        }
        if (j < nj) S.jrow[j] = carry + incl - v;
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (lane == 0) S.jrow[nj] = carry;
    }
#endif
#if !OKC_WGS && !(MOE_SLIM && OKC_TINY)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
#if MOE_RTE
  __threadfence_block();
  asm volatile("barrier.arrive 7, %0;\n" ::"n"(NT + (MOE_WARMEND ? 64 : 32))
               : "memory");
#endif
  early_issue(p, S);
#if MOE_SLIM || MOE_VSLIM
#pragma unroll 1
#endif
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}

// ==== 5. unit epilogues (one 16-row block, tokens 2 t, 2 t + 1 of an n-tile) ====
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) { return v; }
// A GEMM output rounded to BF16 (round to nearest even), where SGLang's kernel stores BF16: gate and up before SiLU,
// the down output before the post-norm.
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc,
                                      const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = bf16r(r[h] * gsc), up = bf16r(r[2 + h] * gsc);
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc,
                                      const float* r, float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = bf16r(r[h] * gsc) * w0, v1 = bf16r(r[2 + h] * gsc) * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}

// ==== 6. skinny path: the shared-memory weight ring ====
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory. Units
// stream through OKC_NS smem slots (TMA bulk copies); all 8 warps work on the same unit, each on its own 512-K range,
// with x for that range in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the ALU
// pipe
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

#if MOE_EARLYRF || MOE_RWARP
__device__ __forceinline__ void ring_copy(const unsigned char* src, unsigned char* slot, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
               : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
               " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(slot)),
               "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar))L2H_ARG
               : "memory");
}
#endif

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
#if MOE_EARLYRF
  ring_copy(src, slot, bar);
#else
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
               : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
               " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(slot)),
               "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar))L2H_ARG
               : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot,
                                               uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
#if MOE_EXACT1
  const int cnt = (p.M == 1 ? 1 : S.jC[j]), st = S.jS[j];
#else
  const int cnt = S.jC[j], st = S.jS[j];
#endif
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB)
        row = p.inter + (size_t)(st + r) * ID;
      else
        row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

// skinny_ring exists twice: the SKDYN variant claims tail units from a run-time atomic pool, the #else variant issues a
// fixed static range. Keep them in sync by hand.
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) {
      exh = true;
      pend = -2;
      return -1;
    }
    pend = atomicAdd(pctr, 1);
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj);
      jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) {
      ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = v;
    } else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) {
        ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
        ++snext;
      } else
        refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg));
    nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg));
      nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) {
          while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64);
        }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 =
        *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
      acc[0] += acc2[0];
      acc[1] += acc2[1];
      acc[2] += acc2[2];
      acc[3] += acc2[3];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      if (i + OKC_NS < nU) {
        ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
        ++snext;
      } else
        refill(sl);
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = bf16r(s0 * gsc), up = bf16r(s1 * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg),
                       __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = bf16r(s0 * gsc) * nwc0, v1f = bf16r(s1 * gsc) * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0;
    nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {
        const int k = S.dync[jj];
        if (k) {
          atomicAdd(p.doneA + jj, k);
          S.dync[jj] = 0;
        }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU)
      ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  float nwc0 = 0.f, nwc1 = 0.f;
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) {
    const int rbq = v0 % rbs;
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg));
    nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg));
      nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) {
          while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64);
        }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0   ? acc
                   : st == 1 ? acc2
                   : st == 2 ? acc3
                             : acc4,
                   MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (i + OKC_NS < nU)
      ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = bf16r(s0 * gsc), up = bf16r(s1 * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg),
                       __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = bf16r(s0 * gsc) * nwc0, v1f = bf16r(s1 * gsc) * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
    nwc0 = nwn0;
    nwc1 = nwn1;
  }
  seq = seq0 + nU;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ==== 7. fat path: 256-row units (mma.sync builds) ====
// A fat unit is 256 rows x full K for <= 64 tokens: 16 k-stages of 36 KB (16 row blocks x 4 chunks + their scales)
// through ring slots 0..2; the stage's x tile is staged by cp.async into two buffers in slots 3..4.
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (PB ? p.wBf : p.wAf) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
                 : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
                 " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(slot)),
                 "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar))L2H_ARG
                 : "memory");
  }
}

// wgmma (sm_90a) helpers (the WGS path): A from registers, B (x) from shared memory
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2),
                   sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2),
                   sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0);
        a0[h][1] = bmul2(r1, sg80);
        a0[h][2] = bmul2(r2, sg0);
        a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1);
        a1[h][1] = bmul2(r1, sg81);
        a1[h][2] = bmul2(r2, sg1);
        a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

// fat units: one continuous stream per CTA; the next unit is claimed when the current one starts, so the refills of the
// last k-stages already fetch its weights
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) {
    const int jq = uu / UBS;
    ub = uu - jq * UBS;
    j = S.forder[jq];
  };
  auto wait_A = [&](int j) {
    if (PB) {
      if (tid == 0) {
        while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64);
      }
      CTA_SYNC();
    }
  };
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB)
        xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else
        xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;
  int xq = 0;
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k)
    fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF);
  wait_A(j);
  prep_x(j);
  stage_xp(0, 0);
  while (true) {
    const int un = u + gridDim.x;
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc0[i][k] = 0.f;
        acc1[i][k] = 0.f;
      }
    for (int ks = 0; ks < NKS; ++ks) {
      if (ks + 1 < NKS)
        stage_xp(ks + 1, (xq + 1) & 1);
      else if (un < nF) {
        wait_A(jn);
        prep_x(jn);
        stage_xp(0, (xq + 1) & 1);
      } else
        cp_commit();
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
      CTA_SYNC();
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      switch (ntc) {
        case 1:
          fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 2:
          fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 3:
          fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 4:
          fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 5:
          fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 6:
          fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        case 7:
          fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1);
          break;
        default:
          fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1);
          break;
      }
      CTA_SYNC();
      ++xq;
      const int kn = ks + NSF;
      if (kn < NKS)
        fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl);
      else if (un < nF)
        fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl);
    }
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0];
          sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un;
    j = jn;
    ub = ubn;
  }
  cp_wait<0>();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}

// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;
#endif
  if (S.njF > 0) {
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS =
      S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; skinny_ring's prologue issues the
  // rest
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) {
      ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
      S.uslot[i] = v0 + i;
    }
    S.preissued = n > 0 ? n : 0;
  }
}

// ==== 8. warp-specialized skinny ring (OKC_WS: tiny, tiny2, mid) ====
#if OKC_WS
// The NW compute warps wait for data, compute, release the slot and hand their partial sums over; the helper warp
// (threads NT..NT+31) issues every TMA copy once all compute warps released a slot and runs every unit's epilogue (no
// CTA-wide barrier per unit). The last WSBLK units keep their partial buffers until the compute warps' own epilogues:
// WSBLK > WSNR deadlocks the partial ring
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#if MOE_JSB || MOE_G2
constexpr int JSB_XP = ID * 2 + 32;
constexpr int JSB_XS = 4 * JSB_XP;
constexpr int G2_XS = 8 * JSB_XP;
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#endif
#if MOE_JSB
// the number of units c + i G (i >= 0) below n
__device__ __forceinline__ int jsb_count(int n, int c, int G, float rG) {
  return c < n ? muldiv_g(n - 1 - c, 1, G, rG) + 1 : 0;
}
// ring unit q of this CTA: phase-A unit c + q G for q < nA, then phase-B unit c + (q - nA) G
__device__ __forceinline__ void jsb_issue(const Params& p, Smem& S, int q, int nA, unsigned char* ring) {
  const int sl = q % OKC_NS, c = blockIdx.x, G = gridDim.x;
  if (q < nA)
    ring_issue<false>(p, S, c + q * G, ring + sl * UNIT_BYTES, S.bars + sl);
  else
    ring_issue<true>(p, S, c + (q - nA) * G, ring + sl * UNIT_BYTES, S.bars + sl);
}
#endif
#if MOE_JSB || MOE_G2
// a phase-B job's x fragments from its inter buffer (the layout load_x_regs reads from global memory)
__device__ __forceinline__ void jsb_load_x(const unsigned char* xb, int cnt, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  if (g < cnt) {
    const uint4* src = reinterpret_cast<const uint4*>(xb + g * JSB_XP + warp * 1024 + t * 32);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      x[2 * c] = src[c * 8];
      x[2 * c + 1] = src[c * 8 + 1];
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
  }
}
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
#if MOE_G2 && OKC_SPLIT
// the stager's barriers (lane 0 of the FAST1 warp, before the init fence) and the switch counters
__device__ __forceinline__ void g2_init(Smem& S) {
#if MOE_G2BULK
  mbar_init(&S.gxful, 1);
#else
  mbar_init(&S.gxful, 32);
#endif
  mbar_init(&S.gxemp, NW);
  for (int w = 0; w < NW; ++w) S.gxsw[w] = 0;
}
// a compute warp's staged switch: wait for the stager's rows (gxful phase k + k0), load them, free the buffer
__device__ __forceinline__ void g2_take(Smem& S, const unsigned char* xs, int cnt, int k0, int lane, int warp,
                                        uint4 (&x)[2 * NCH]) {
  const int k = S.gxsw[warp];
  mbar_wait(&S.gxful, (uint32_t)((k + k0) & 1));
  jsb_load_x(xs, cnt, lane, warp, x);
  __syncwarp();
  if (lane == 0) {
    S.gxsw[warp] = k + 1;
    mbar_arrive1(&S.gxemp);
  }
}
// the stager's copy of one 8 KB row (16 B per lane and 512 B chunk), arriving on gxful when it lands
__device__ __forceinline__ void g2_row(unsigned char* dst, const char* src, int lane) {
#pragma unroll
  for (int c = 0; c < ID * 2 / 512; ++c) cp_async16(dst + c * 512 + lane * 16, src + c * 512 + lane * 16, true);
}
// the stager: wait until every CTA credited phase-A job j's units (relaxed polls, one acquire fence at the end)
__device__ __forceinline__ void g2_wait_done(const Params& p, int j, int lane) {
  if (lane == 0) {  // relaxed polls (no L1 invalidation per poll), one acquire fence once the count is reached
    while (ld_relaxed(p.doneA + j) < RB_A) __nanosleep(128);
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  }
  __syncwarp();
}
#endif
#if MOE_G2
// this CTA's unit sequence: phase A's early-group range, its late-group range, then phase B's two (S.wsr)
struct G2Seq {
  int a0, nE, a2, nA, b0, nBE, b2, N;
  __device__ __forceinline__ explicit G2Seq(const Smem& S)
      : a0(S.wsr[0]),
        nE(S.wsr[1] - S.wsr[0]),
        a2(S.wsr[2]),
        nA(nE + S.wsr[3] - S.wsr[2]),
        b0(S.wsr[4]),
        nBE(S.wsr[5] - S.wsr[4]),
        b2(S.wsr[6]),
        N(nA + nBE + S.wsr[7] - S.wsr[6]) {}
  __device__ __forceinline__ int unit(int q, bool& pb) const {
    pb = q >= nA;
    const int r = pb ? q - nA : q, n1 = pb ? nBE : nE;
    return r < n1 ? (pb ? b0 : a0) + r : (pb ? b2 : a2) + r - n1;
  }
};
#endif
#if MOE_SCPAIR && OKC_PRMTSC
#define PRL(r, s) bmul2l(r, s)
#define PRH(r, s) bmul2h(r, s)
#else
#define PRL(r, s) bmul2(r, s)
#define PRH(r, s) bmul2(r, s)
#endif
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                               int v2 = 0, int v3 = 0) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
#if MOE_G2
  const int n1 = v1 - v0, nU = n1 + v3 - v2;
  const unsigned char* xs = ring + OKC_NS * UNIT_BYTES;
#if !OKC_SPLIT
  const int jlA = njF + ((nU > n1 ? v3 - 1 : v1 - 1) >> RB_A_LOG);
  if (!PB && nU == 0) {
    __syncwarp();
    if (lane == 0) mbar_arrive1(&S.gxemp);
  }
#endif
#else
  const int nU = v1 - v0;
#endif
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if MOE_JSB
  const int G = gridDim.x, c = blockIdx.x;
  const unsigned char* xs = ring + OKC_NS * UNIT_BYTES;
  int xsl = -1;
#endif
#if MOE_EARLYRF
  const int wa0 = S.wsr[0], wnA = S.wsr[1] - wa0, wb0 = S.wsr[2],
            wN = wnA + S.wsr[3] - wb0;
#endif
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  for (int i = 0; i < nU; ++i) {
#if MOE_JSB
    const int v = c + i * G;
#elif MOE_G2
    const int v = i < n1 ? v0 + i : v2 + i - n1;
#else
    const int v = v0 + i;
#endif
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]);
      lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
#if MOE_JSB
      if (PB) {
        ++xsl;
        mbar_wait(S.xful + (xsl & 1), (uint32_t)((xsl >> 1) & 1));
        jsb_load_x(xs + (xsl & 1) * JSB_XS, p.M == 1 ? 1 : S.jC[j], lane, warp, x0);
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.xemp + (xsl & 1));
      } else if (!(p.M == 1 && curj >= 0)) {
        load_x_regs<false>(p, S, j, lane, warp, x0);
      }
      curj = j;
#elif MOE_G2
      curj = j;
#if OKC_SPLIT
      if (PB || i > 0)
        g2_take(S, xs, S.jC[j], 0, lane, warp, x0);
      else
        load_x_regs<false>(p, S, j, lane, warp, x0);
#else
      if (PB) {
        const int k = S.gxsw[warp];
        mbar_wait(&S.gxful, (uint32_t)((k + 1) & 1));
        jsb_load_x(xs, S.jC[j], lane, warp, x0);
        __syncwarp();
        if (lane == 0) {
          S.gxsw[warp] = k + 1;
          mbar_arrive1(&S.gxemp);
        }
      } else {
        if (i == 0) mbar_wait(&S.gxful, 0u);
        const int g = lane >> 2, st = S.jS[j], cnt = S.jC[j];
        jsb_load_x(xs + (g < cnt ? (S.ent[st + g] >> 3) - g : 0) * JSB_XP, cnt, lane, warp, x0);
        if (j == jlA) {
          __syncwarp();
          if (lane == 0) mbar_arrive1(&S.gxemp);
        }
      }
#endif
#else
      curj = j;
      if (PB) {
        if (lane == 0) {
          while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64);
        }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
#endif
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
#if MOE_EARLYRF
    // the refill of this slot (unit q + NS): its expert is read before the math, off the post-barrier path
    const int rq = q + OKC_NS;
    const bool rpb = rq >= wnA;
    const int rv = rpb ? wb0 + rq - wnA : wa0 + rq;
    const int re = (tid == 0 && rq < wN) ? S.jE[njF + (rpb ? rv >> RB_B_LOG : rv >> RB_A_LOG)] : 0;
#endif
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if MOE_RWARP
      if (c == NCH - 1) {
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.wse + sl);
      }
#endif
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if MOE_SCPAIR
      const uint32_t sg = __byte_perm(swd, 0u, 0x4040u | (2u * (c & 1)) | ((2u * (c & 1) + 1u) << 8)) * k16 +
                          0x5C005C00u,
                     sg8 = sg;
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x,     x0[2 * c].y,     x0[2 * c].z,     x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0   ? acc
                 : st == 1 ? acc2
                 : st == 2 ? acc3
                           : acc4,
                 PRL(r0, sg), PRH(r1, sg8), PRL(r2, sg), PRH(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
#if MOE_EARLYRF
      if (rq < wN)
        ring_copy(rpb ? p.wBu + ((size_t)re * RB_B + (rv & (RB_B - 1))) * UNIT_BYTES
                      : p.wAu + ((size_t)re * RB_A + (rv & (RB_A - 1))) * UNIT_BYTES,
                  ring + sl * UNIT_BYTES, bars + sl);
#else
#if MOE_JSB
      const int nA = S.wsr[0], N = nA + S.wsr[1];
      if (q + OKC_NS < N) jsb_issue(p, S, q + OKC_NS, nA, ring);
#elif !MOE_RWARP
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
#endif
#endif
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK))
        mbar_arrive1(S.wsrf + bb);
    }
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
#if MOE_JSB
    const int v = c + ul * G, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
#elif MOE_G2
    const int v = ul < n1 ? v0 + ul : v2 + ul - n1, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
#else
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
#endif
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x;
      sm.y += t.y;
      sm.z += t.z;
      sm.w += t.w;
    }
#if MOE_EXACT1
    const int cnt = (p.M == 1 ? 1 : S.jC[j]), st = S.jS[j], ce = S.jE[j];
#else
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
#endif
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = bf16r((h ? sm.y : sm.x) * gsc) * nw0, v1f = bf16r((h ? sm.w : sm.z) * gsc) * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if MOE_SSDET
      if (gg == 0 && tk < cnt) st_keep_f32(ssd_part(p) + (size_t)(st + tk) * RB_B + rb, sq);
#else
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
    }
  }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA)
    ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else
    ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  HLP_SYNC();
  WS_JOIN();
#if MOE_JSB
  const int nA = S.wsr[0], N = nA + S.wsr[1];
  const int njF = S.njF, c = blockIdx.x, G = gridDim.x;
  if (lane == 0)
#if MOE_SLIM
#pragma unroll 1
#endif
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) jsb_issue(p, S, q, nA, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = N - min(OKC_WSBLK, N - nA);
  int run = 0;
#if MOE_HGS
  int hjob = -1;    // the phase (JMAX for B) + job whose global scale hgs holds
  float hgs = 0.f;  // its global scale x 2^62
#endif
  for (int q = 0; q < Nh; ++q) {
    const bool PB = q >= nA;
    const int v = c + (PB ? q - nA : q) * G;
#elif MOE_G2
  const G2Seq sq(S);
  const int nA = sq.nA, N = sq.N;
  const int njF = S.njF;
  if (lane == 0)
#if MOE_SLIM
#pragma unroll 1
#endif
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) {
      bool qb;
      const int v = sq.unit(q, qb);
      if (qb)
        ring_issue<true>(p, S, v, ring + (q % OKC_NS) * UNIT_BYTES, S.bars + q % OKC_NS);
      else
        ring_issue<false>(p, S, v, ring + (q % OKC_NS) * UNIT_BYTES, S.bars + q % OKC_NS);
    }
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = N - min(OKC_WSBLK, N - nA);
  for (int q = 0; q < Nh; ++q) {
    bool PB;
    const int v = sq.unit(q, PB);
#else
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSB && lane == 0 &&
        q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
#endif
#if MOE_HSLIM
    const int lg = PB ? RB_B_LOG : RB_A_LOG;
    const int j = njF + (v >> lg), rb = v & ((1 << lg) - 1);
#else
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x;
      sm.y += t.y;
      sm.z += t.z;
      sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
#if MOE_EXACT1
    const int cnt = (p.M == 1 ? 1 : S.jC[j]), st = S.jS[j], ce = S.jE[j];
#else
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
#endif
#if MOE_HGS
    if (const int hk = PB ? JMAX + j : j; hk != hjob) {
      hgs = (PB ? p.gsB : p.gsA)[ce] * TWO62;
      hjob = hk;
    }
#endif
    if (!PB) {
#if MOE_HGS
      const float gsc = hgs;
#else
      const float gsc = p.gsA[ce] * TWO62;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = bf16r((h ? sm.y : sm.x) * gsc), up = bf16r((h ? sm.w : sm.z) * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg),
                       __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
#if MOE_JSB
      ++run;
      if (q == nA - 1 || ((v + G) >> RB_A_LOG) != (v >> RB_A_LOG)) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");            // (release: no SC fence on the last job's chain)
        __syncwarp();
        if (lane == 0) {
          atomicAdd(p.doneA + j, run);
          *reinterpret_cast<volatile int*>(&S.jcred) = j + 1;
        }
        run = 0;
      }
#elif MOE_G2
      if (q == sq.nE - 1 || q == nA - 1) {
        const int a0 = q < sq.nE ? sq.a0 : sq.a2, a1 = a0 + (q < sq.nE ? sq.nE : nA - sq.nE);
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
#else
      if (q == nA - 1) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
#endif
    } else {
#if MOE_HGS
      const float gsc = hgs;
#else
      const float gsc = p.gsB[ce] * TWO62;
#endif
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = bf16r((h ? sm.y : sm.x) * gsc) * nw0, v1f = bf16r((h ? sm.w : sm.z) * gsc) * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if MOE_SSDET
        if (gg == 0 && tk < cnt) st_keep_f32(ssd_part(p) + (size_t)(st + tk) * RB_B + rb, sq);
#else
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
      }
    }
  }
  __threadfence();
  WS_ARRIVE();
}
#if MOE_RWARP
// the refill warp: unit q + NS's source while the compute warps read unit q's slot, its copy once every compute warp
// released it
__device__ void ws_refill(const Params& p, Smem& S, unsigned char* ring) {
  RFL_SYNC();
  WS_JOIN();
#if MOE_G2
  const G2Seq sq(S);
  const int N = sq.N;
#else
  const int a0 = S.wsr[0], nA = S.wsr[1] - a0, b0 = S.wsr[2], N = nA + (S.wsr[3] - b0);
#endif
  const int njF = S.njF;
  const bool l0 = (threadIdx.x & 31) == 0;
  for (int q = 0; q < N; ++q) {
    const int rq = q + OKC_NS;
    const unsigned char* src = nullptr;
    if (l0 && rq < N) {
#if MOE_G2
      bool pb;
      const int v = sq.unit(rq, pb);
#else
      const bool pb = rq >= nA;
      const int v = pb ? b0 + (rq - nA) : a0 + rq;
#endif
      src = pb ? p.wBu + ((size_t)S.jE[njF + (v >> RB_B_LOG)] * RB_B + (v & (RB_B - 1))) * UNIT_BYTES
               : p.wAu + ((size_t)S.jE[njF + (v >> RB_A_LOG)] * RB_A + (v & (RB_A - 1))) * UNIT_BYTES;
    }
    mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
    if (src != nullptr) ring_copy(src, ring + (q % OKC_NS) * UNIT_BYTES, S.bars + q % OKC_NS);
  }
  WS_ARRIVE();
}
#endif
#if MOE_G2
// the stager warp: every token's x row (row = token) while the CTA routes, then, for every phase-B job switch (S.wsr's
// ranges 2 and 3, in order), once the buffer is free and every CTA credited the job's phase-A units: its inter rows
// into rows 0 .. cnt - 1
__device__ void g2_stager(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  unsigned char* xs = ring + OKC_NS * UNIT_BYTES;
#if OKC_SPLIT
  // mid: every job switch but the first, in order
  WS_JOIN();
  const int njF = S.njF;
  bool own = S.wsr[1] > S.wsr[0] || S.wsr[3] > S.wsr[2];
  int k = 0;
  for (int s = 0; s < 4; ++s) {
    const int lg = s < 2 ? RB_A_LOG : RB_B_LOG, lo = S.wsr[2 * s], hi = S.wsr[2 * s + 1];
    for (int j = njF + (lo >> lg); lo < hi && j <= njF + ((hi - 1) >> lg); ++j) {
      if (own) {
        own = false;
        continue;
      }
#if MOE_G2BULK
      if (k > 0) {
        mbar_wait(&S.gxemp, (uint32_t)((k - 1) & 1));
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // the compute warps' reads, then the refill
      }
      const int cnt = S.jC[j], st = S.jS[j];
      if (cnt > 8) __trap();
      if (lane == 0) {
        if (s >= 2) {  // relaxed polls, one acquire load once the count is reached; the inter rows are read by TMA
          while (ld_relaxed(p.doneA + j) < RB_A) __nanosleep(128);
          (void)ld_acquire(p.doneA + j);
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&S.gxful)),
                     "r"(cnt * ID * 2)
                     : "memory");
        for (int r = 0; r < cnt; ++r)
          asm volatile(
              "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                  smem_u32(xs + r * JSB_XP)),
              "l"(s < 2 ? reinterpret_cast<const char*>(p.x + (size_t)(S.ent[st + r] >> 3) * HD)
                        : reinterpret_cast<const char*>(p.inter + (size_t)(st + r) * ID)),
              "r"(ID * 2), "r"(smem_u32(&S.gxful))
              : "memory");
      }
      __syncwarp();
#else
      if (k > 0) mbar_wait(&S.gxemp, (uint32_t)((k - 1) & 1));
      if (s >= 2) g2_wait_done(p, j, lane);
      const int cnt = S.jC[j], st = S.jS[j];
      if (cnt > 8) __trap();
      for (int r = 0; r < cnt; ++r)
        g2_row(xs + r * JSB_XP,
               s < 2 ? reinterpret_cast<const char*>(p.x + (size_t)(S.ent[st + r] >> 3) * HD)
                     : reinterpret_cast<const char*>(p.inter + (size_t)(st + r) * ID),
               lane);
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(&S.gxful)) : "memory");
#endif
      ++k;
    }
  }
#else
  if (p.M > 8) __trap();
  for (int t = 0; t < p.M; ++t) {
    const char* src = reinterpret_cast<const char*>(p.x + (size_t)t * HD);
#pragma unroll
    for (int c = 0; c < HD * 2 / 512; ++c)
      cp_async16(xs + t * JSB_XP + c * 512 + lane * 16, src + c * 512 + lane * 16, true);
  }
  WS_JOIN();
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(&S.gxful)) : "memory");
  const int njF = S.njF;
  int k = 0;
  for (int s = 2; s < 4; ++s) {
    const int lo = S.wsr[2 * s], hi = S.wsr[2 * s + 1];
    for (int j = njF + (lo >> RB_B_LOG); lo < hi && j <= njF + ((hi - 1) >> RB_B_LOG); ++j, ++k) {
      mbar_wait(&S.gxemp, (uint32_t)(k & 1));
      if (lane == 0) {
        while (ld_relaxed(p.doneA + j) < RB_A) __nanosleep(128);
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      }
      __syncwarp();
      const int cnt = S.jC[j], st = S.jS[j];
      if (cnt > 8) __trap();
      for (int r = 0; r < cnt; ++r) {
        const char* src = reinterpret_cast<const char*>(p.inter + (size_t)(st + r) * ID);
#pragma unroll
        for (int c = 0; c < ID * 2 / 512; ++c)
          cp_async16(xs + r * JSB_XP + c * 512 + lane * 16, src + c * 512 + lane * 16, true);
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(&S.gxful)) : "memory");
    }
  }
#endif
  __syncwarp();
  WS_ARRIVE();
}
#endif
#if MOE_JSB
// the stager warp (lane 0): per phase-B job of this CTA, in order, wait for every CTA's phase-A credits, then copy its
// inter rows into inter buffer s & 1 (free once the compute warps took slice s - 2)
__device__ void jsb_stager(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  const int nB = S.wsr[1];
  if ((threadIdx.x & 31) == 0 && nB > 0) {
    const int c = blockIdx.x, G = gridDim.x, njF = S.njF;
    if (G > RB_B) __trap();  // (every job between the first and the last is visited: a stride below a job's units)
    const int jb0 = njF + (c >> RB_B_LOG), jb1 = njF + ((c + (nB - 1) * G) >> RB_B_LOG);
    unsigned char* xs = ring + OKC_NS * UNIT_BYTES;
    for (int s = 0; s <= jb1 - jb0; ++s) {
      const int j = jb0 + s, b = s & 1;
      if (s >= 2) mbar_wait(S.xemp + b, (uint32_t)(((s - 2) >> 1) & 1));
      // poll relaxed once this CTA credited its own units (an acquire load per poll invalidates the SM's L1); one
      // acquire fence when the count is reached (MOE_SACQ: acquire loads, no fence)
      while (*reinterpret_cast<volatile int*>(&S.jcred) <= j) __nanosleep(256);
#if MOE_SACQ
      while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(128);
#else
      while (ld_relaxed(p.doneA + j) < RB_A) __nanosleep(128);
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // the inter rows (generic stores) are read by TMA
      const int cnt = p.M == 1 ? 1 : S.jC[j], st = S.jS[j];
      if (cnt > 4) __trap();
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.xful + b)),
                   "r"(cnt * ID * 2)
                   : "memory");
      for (int r = 0; r < cnt; ++r)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                         smem_u32(xs + b * JSB_XS + r * JSB_XP)),
                     "l"(p.inter + (size_t)(st + r) * ID), "r"(ID * 2), "r"(smem_u32(S.xful + b))
                     : "memory");
    }
  }
  __syncwarp();
  WS_ARRIVE();
}
#endif
#endif

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T =
      (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1);
  if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q);
  if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long {
    return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB;
  };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0,
    // nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c);
    v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG);
    v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

// ==== 9. WGS: RS-wgmma for every job (OKC_WGS: d32, vb2) ====
#if OKC_WGS
// Row split, stream-K. Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage =
// 36 KB of weights, for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane] [4 words] (natural mma k order) +
// 1 KB scales [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B
// core matrices [n8][32 k8][8 rows][16 B]) sits in its own ring.
// Warpgroup q accumulates its 64 rows with wgmma m64nNk16 (A = dequantized codes in registers) and runs its own
// epilogue. Stage ranges are cost-weighted (stream-K): a unit cut between two CTAs adds its partial sums into a global
// buffer; the second contributor runs the epilogue.
#define OKC_WGSNX 3  // fixed: the WGS x ring's slots
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE_RAW = 9216;  // one warpgroup's weights in a stage of w[12] / w[13]: 8 KB codes, 1 KB scales
constexpr int WGS_PIECE = MOE_SCZ ? 8832 : WGS_PIECE_RAW;  // ... of the stream (MOE_SCZ: 8 KB codes, 128 offset words,
                                                           // 128 offset bytes)
constexpr int WGS_STAGE = 4 * WGS_PIECE;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(!MOE_FULL1 || WGS_NS == WGS_NX, "MOE_FULL1: a stage's weights and x slots share an index");
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_BPRE_NT = 4;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
#if MOE_NOGBAR
// the per-launch flags live in the last phase-B fix-up slot (unused: grid < WGS_SLOTS): [0] the launch generation of
// this build, then two copies (alternating per launch; each launch zeroes the other at its start) of xready [0, 32),
// doneAs [32, 544), doneB [544, 576) (M <= 63: one job per expert, at most 32 jobs)
constexpr int FLAG_COPY = 576;
__device__ __forceinline__ int* flag_base(const Params& p) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)(2 * WGS_SLOTS - 1) * 4 * WGS_FIXW);
}
__device__ __forceinline__ int* flags_cur() {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n"
               : "=l"(v)
               : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->fl)));
  return reinterpret_cast<int*>(v);
}
#define WGS_XREADY(p) flags_cur()
#define WGS_DONEAS(p) (flags_cur() + 32)
#else
#define WGS_XREADY(p) (p).xready
#define WGS_DONEAS(p) (p).doneAs
#endif
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// The stage ranges' per-stage cost by the job's n-tile count (1..8): OKC_WGSA phase A, OKC_WGSB phase B, relative
// units 1..255, fitted on H200. Default rows: inherited, fitted to per-CTA phase times at 96-256 tokens (the A row then
// a tuner's pick); MOE_VROW's: fitted to vb2's per-CTA phase times in a layer; MOE_CTAB's A row (d32): the default's
// n-tile surcharges x 1.75, its last two entries lowered to fit 8 bits
#if MOE_CTAB
#define OKC_WGSA 112, 152, 161, 193, 219, 240, 250, 255
#elif MOE_VROW
#define OKC_WGSA 112, 127, 132, 155, 170, 181, 195, 202
#else
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#endif
#if MOE_VROW
#define OKC_WGSB 100, 112, 122, 131, 141, 162, 176, 196
#else
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
// WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3  // WGS: a segment's deferred work runs behind commit group 3 of the next one's first stage
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4: ptxas serializes the N=16..32 variants)
// wgmma position of k (0..255) inside its stage: position 64 lg + 16 j + 8 q + 2 t + e holds k = 16 (4 t + j) + 4 lg +
// 2 q + e, so lane t's k16 step j reads scale group 4 t + j in every load group lg (host packing:
// muse_kernels/formats/nvfp4.py kperm_src). Two spellings of the same function: each build keeps its own.
__device__ __forceinline__ int kperm_pos(int k) {
#if MOE_KPERM_XLOAD
  return ((k >> 2) & 3) * 64 + ((k >> 4) & 3) * 16 + ((k >> 1) & 1) * 8 + (k >> 6) * 2 + (k & 1);
#else
  const int t = k >> 6, j = (k >> 4) & 3, lg = (k >> 2) & 3, q = (k >> 1) & 1, e = k & 1;
  return 16 * (4 * lg + j) + 8 * q + 2 * t + e;
#endif
}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
template <int NTT>
struct WGSMMA;
template <>
struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "%12, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, "
        "%12, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, "
        "{%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
          "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
          "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, "
        "1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
          "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, "
        "1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
          "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <>
struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, "
        "%34, %35}, %36, 0, 1, 1, 0;\n"
        : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
          "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
          "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
          "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]),
          "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint64_t desc) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, "
        "%13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, "
        "%34, %35}, %36, 1, 1, 1, 0;\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
          "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
          "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
          "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units
// Phase A runs a CTA's trailing partial unit first, then the rest of its range in order (the holder of a unit's first
// stages otherwise reaches them last and pays its read-back and epilogue exposed). Returns where the first sub-range
// starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the order (its first stages wait for phase
// A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
#if MOE_ADISP
// phase A's 4-piece order of [g0, g1) (wgs_next): a trailing partial, a leading partial and two whole units or more
__device__ __forceinline__ bool wgs_four(int g0, int g1) {
  const int sp = wgs_split(0, g0, g1), lb = (g0 + 15) & ~15;
  return sp > g0 && lb > g0 && sp - lb >= 32;
}
// the piece of phase pb's order of [g0, g1) after the one ending at ge: [gs, ge); false after the last. Phase A with a
// trailing partial (sp > g0), a leading partial (lb > g0) and two whole units or more: [sp, g1), [lb, sp - 16), [g0,
// lb), [sp - 16, sp); otherwise wgs_split's [sp, g1), [g0, sp).
__device__ __forceinline__ bool wgs_next(int pb, int g0, int g1, int& gs, int& ge) {
  const int sp = wgs_split(pb, g0, g1), lb = (g0 + 15) & ~15;
#if MOE_FXWU
  if (pb == 0 && wgs_four(g0, g1)) {
#else
  if (pb == 0 && sp > g0 && lb > g0 && sp - lb >= 32) {  // (wgs_four's test; inlined, the builds without MOE_FXWU)
#endif
    if (ge == g1) {
      gs = lb;
      ge = sp - 16;
      return true;
    }
    if (ge == sp - 16) {
      gs = g0;
      ge = lb;
      return true;
    }
    if (ge == lb) {
      gs = sp - 16;
      ge = sp;
      return true;
    }
    return false;
  }
  if (ge == g1 && sp > g0) {
    gs = g0;
    ge = sp;
    return true;
  }
  return false;
}
#endif
__device__ void wgs_ranges(const Params& p, Smem& S);
#if MOE_WARMEND
__device__ __noinline__ void wgs_end(int tid, bool dry);
struct WgsEndArgs {
  int* ctr;
  int* doneA;
  int* xready;
  int* doneAs;
  const float* ybuf;
  const float* topk_w;
  const __nv_bfloat16* normw;
  __nv_bfloat16* out;
  __nv_bfloat16* inter;
  unsigned long long* dbg;
  int M;
};
static_assert(160 * 4 + sizeof(WgsEndArgs) <= 256 * 4, "WgsEndArgs in S.lut");
#endif
#if MOE_GTOK
// staging of MOE_GTOK's early copies in the ring: the last x slot (3 tokens' chunks, then post_norm_w)
constexpr int gtok_stage_off() { return WGS_NS * UNIT_BYTES + (WGS_NX - 1) * WGS_XS; }
constexpr int WGS_GTOKB = 22;
static_assert(WGS_NX >= 3 && 4 * 8192 <= WGS_XS, "MOE_GTOK staging: the third x slot, 32 KB");
#endif
constexpr int WGS_B7 = NT + (MOE_WARMEND ? 64 : 32);
constexpr int WGS_B9 =
    32 + (MOE_GREL ? 32 : 0) + (MOE_WEARLY ? 32 : 0);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  if (const int l = threadIdx.x & 31; l < p.nloc) {
    S.gsc[0][l] = __ldg(p.gsA + l) * TWO62;
    S.gsc[1][l] = __ldg(p.gsB + l) * TWO62;
  }
#if MOE_WEARLY
  asm volatile("barrier.arrive 2, %0;\n" ::"n"(NTL) : "memory");
  asm volatile("barrier.sync 9, %0;\n" ::"n"(WGS_B9) : "memory");
#else
  WS_JOIN();
#endif
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#if MOE_ADISP
    int ge = g1;
#endif
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
#if MOE_ADISP
      if (gs == ge) wgs_next(pb, g0, g1, gs, ge);
#else
      if (gs == g1) gs = g0;
#endif
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if MOE_S0WAIT
      if (n == 2) wgs_wait(S.bars + BW_F, 0u, 0);
#endif
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STAGE;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STAGE)
                   : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
                   " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(ring + ws * UNIT_BYTES)),
                   "l"(src), "r"(WGS_STAGE), "r"(smem_u32(bar))L2H_ARG
                   : "memory");
      if (++ws == WGS_NS) {
        ws = 0;
        wph ^= 1;
      }
    }
  }
  // this CTA's phase B ends on a designated finisher (its last segment holds stage 0 of a split unit): the other
  // shares' partials go into the next weight slot as one more stage [warpgroup][n-tile][128 threads][4] (wgs_seg reads
  // them at the segment's end)
  const int b0 = S.wgr[2], b1 = S.wgr[3], u = (b1 - 1) >> 4, s1 = b1 - (u << 4);
  if (b1 > b0 && s1 < 16 && (u << 4) >= b0) {
    const int ntt = (S.jC[u >> 4] + 7) >> 3;
    if (ntt <= WGS_BPRE_NT) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 0);
      const int* fc = wgs_cnt(p, 1) + blockIdx.x * 4;
#pragma unroll 1
      for (int w = 0; w < 4; ++w) {
        while (ld_acquire(fc + w) < 16 - s1) __nanosleep(32);
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const uint32_t bytes = (uint32_t)ntt * 2048u;
      mbar_arrive1(bar);  // (the partials come without x: this arrival stands in for the x producer's)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(4u * bytes)
                   : "memory");
#pragma unroll 1
      for (int w = 0; w < 4; ++w)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                         smem_u32(ring + ws * UNIT_BYTES + w * bytes)),
                     "l"(wgs_fix(p, 1) + (size_t)(blockIdx.x * 4 + w) * WGS_FIXW), "r"(bytes), "r"(smem_u32(bar))
                     : "memory");
    }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
static_assert((sizeof(Smem) + 127) / 128 * 128 + WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS <= 232448, "MOE_GS smem");
// the stage ranges by the whole x-producer warp (lane = job): a warp scan for the cost prefixes and one ballot per
// range end; the same S.wcp / S.wtot / S.wgr values as wgs_ranges
__device__ __forceinline__ int wgs_stage_at_warp(int lane, int nj, uint32_t pre, uint32_t cs, int pb, uint32_t x) {
  const unsigned m = __ballot_sync(0xffffffffu, lane < nj && pre <= x);
  const int lo = 31 - __clz(m);
  const uint32_t plo = __shfl_sync(0xffffffffu, pre, lo), clo = __shfl_sync(0xffffffffu, cs, lo);
  return (lo << (9 - pb)) + (int)((x - plo) / clo);
}
__device__ __forceinline__ void wgs_ranges_warp(Smem& S) {
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS, c = blockIdx.x, G = gridDim.x;
  const int cnt = lane < nj ? S.jC[lane] : 0;
  const uint32_t ca = lane < nj ? (uint32_t)wgs_cost(0, cnt) : 0u, cb = lane < nj ? (uint32_t)wgs_cost(1, cnt) : 0u;
  uint32_t a = ca << 9, b = cb << 8;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t a2 = __shfl_up_sync(0xffffffffu, a, d), b2 = __shfl_up_sync(0xffffffffu, b, d);
    if (lane >= d) {
      a += a2;
      b += b2;
    }
  }
  const uint32_t pa = a - (ca << 9), pb = b - (cb << 8);
  const uint32_t ta = __shfl_sync(0xffffffffu, a, 31), tb = __shfl_sync(0xffffffffu, b, 31);
  if (lane <= nj) {
    S.wcp[lane] = (int)pa;
    S.wcpB[lane] = (int)pb;
  }
  if (lane == 0) {
    S.wcp[nj] = (int)ta;
    S.wcpB[nj] = (int)tb;
    S.wtot = ta;
    S.wtotB = tb;
  }
  const int a0 = wgs_stage_at_warp(lane, nj, pa, ca, 0, ta * (uint32_t)c / (uint32_t)G);
  // every range end is the stage at its cost position (the last CTA's at the total: nj << 9, nj << 8), so with no
  // local job (every cost 0) both ends of each range are one value: every range is empty and the launch runs no unit
  const int a1 = wgs_stage_at_warp(lane, nj, pa, ca, 0, c == G - 1 ? ta : ta * (uint32_t)(c + 1) / (uint32_t)G);
  const int b0 = wgs_stage_at_warp(lane, nj, pb, cb, 1, tb * (uint32_t)c / (uint32_t)G);
  const int b1 = wgs_stage_at_warp(lane, nj, pb, cb, 1, c == G - 1 ? tb : tb * (uint32_t)(c + 1) / (uint32_t)G);
  if (lane == 0) {
    S.wgr[0] = a0;
    S.wgr[1] = a1;
    S.wgr[2] = b0;
    S.wgr[3] = b1;
  }
}
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if MOE_GTOK
  // (MOE_GTOK) at once: this CTA's token rows (c + h G, h < 3) and post_norm_w into the staging slot (bulk copies, one
  // mbarrier)
  if ((threadIdx.x & 31) == 0) {
    uint64_t* bar = S.bars + WGS_GTOKB;
    mbar_init(bar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    const int G = gridDim.x, c = blockIdx.x, T = p.M > c ? (p.M - 1 - c) / G + 1 : 0;
    const uint32_t stg = smem_u32(ring + gtok_stage_off());
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),
                 "r"((uint32_t)(T + 1) * 8192u)
                 : "memory");
#pragma unroll 1
    for (int h = 0; h < T; ++h)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];\n" ::"r"(
                       stg + h * 8192),
                   "l"(p.x + (size_t)(c + h * G) * HD), "r"(smem_u32(bar))
                   : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 8192, [%2];\n" ::"r"(
                     stg + 3 * 8192),
                 "l"(p.normw), "r"(smem_u32(bar))
                 : "memory");
  }
  __syncwarp();
  asm volatile("bar.arrive 13, %0;\n" ::"n"(NT + 32) : "memory");
#endif
#if MOE_WARMEND  // (the warm warp syncs on barrier 7 too)
  asm volatile("barrier.sync 7, %0;\n" ::"n"(WGS_B7) : "memory");
#else
  asm volatile("bar.sync 7, %0;\n" ::"n"(WGS_B7) : "memory");
#endif
#if MOE_WRANGES
  wgs_ranges_warp(S);
#elif MOE_WRG
  if (S.njF + S.njS <= 32)
    wgs_ranges_warp(S);
  else if ((threadIdx.x & 31) == 0)
    wgs_ranges(p, S);
#endif
  __syncwarp();
#if MOE_GREL || MOE_WEARLY
  asm volatile("barrier.arrive 9, %0;\n" ::"n"(WGS_B9)
               : "memory");
#endif
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#if MOE_ADISP
    int ge = g1;
#endif
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
#if MOE_ADISP
      if (gs == ge) wgs_next(pb, g0, g1, gs, ge);
#else
      if (gs == g1) gs = g0;
#endif
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + (xs == WGS_NX - 1 ? 0 : xs + 1), xph ^ 1, 0);
#if MOE_WARMEND
      if (n == WGS_NX + 1 && !pb) mbar_arrive1(S.bars + 20);
#endif
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) {
          while (ld_acquire(WGS_XREADY(p) + j) < npad) __nanosleep(32);
        }
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb) {
        while (ld_acquire(WGS_DONEAS(p) + j * 16 + st) < 8) __nanosleep(32);
      }
      uint64_t* bar = S.bars + BW_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
                   : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                       smem_u32(xring + xs * WGS_XS)),
                   "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar))
                   : "memory");
      if (++xs == WGS_NX) {
        xs = 0;
        xph ^= 1;
      }
    }
#if MOE_WARMEND
    if (!pb && n <= WGS_NX + 1) mbar_arrive1(S.bars + 20);
#endif
  }
#if MOE_NOGBAR
  // after its last x load: arrive on this launch's counter; the last arrival bumps both launch generations
  if (atomicAdd(p.ctr + 4 + (S.gen & 1), 1) == (int)gridDim.x - 1) {
    atomicAdd(p.ctr + 3, 1);
    atomicAdd(flag_base(p), 1);
  }
#endif
}
// phase A's x gather (every consumer thread, once, at the start): this CTA's share of the jobs' padded rows into xA's
// per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
#if MOE_GBALLOT
  const int lane = tid & 31, jr = lane < nj ? S.jrow[lane] : 0x7fffffff;
#else
  int j = 0;
#endif
  // all of a batch's row loads first, then the stores (the next row's load cannot move above the previous row's store:
  // they may alias)
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
#if MOE_SLIM
  constexpr int GB = 2;  // (1-2 rows per CTA at M <= 63)
#else
  constexpr int GB = OKC_GATHB;
#endif
#if MOE_KPERM && MOE_KPERM_XLOAD
  // this thread's 16 B chunk (stage tid >> 5, k8 position tid & 31) holds 4 k pairs 64 apart from kpb on
  const int kpb = ((tid >> 1) & 3) * 16 + ((tid >> 3) & 3) * 4 + (tid & 1) * 2;
#endif
#if MOE_FINSM
  const uint4 nwv =
      __ldg(reinterpret_cast<const uint4*>(p.normw) + tid);
#endif
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
#if MOE_KPERM && !MOE_KPERM_XLOAD
    uint32_t* d[GB];
#else
    uint4* d[GB];
#endif
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
#if MOE_GBALLOT
        const int j = 31 - __clz(__ballot_sync(0xffffffffu, jr <= q));
#else
        while (S.jrow[j + 1] <= q) ++j;
#endif
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
#if MOE_KPERM && !MOE_KPERM_XLOAD
          d[k] = reinterpret_cast<uint32_t*>(p.xA + (size_t)S.jrow[j] * HD) +
                 (((tid >> 5) * ntt + (r >> 3)) * 32) * 32 + (r & 7) * 4;
#else
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
                 ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
#endif
#if MOE_KPERM && MOE_KPERM_XLOAD
          const uint32_t* xr =
              reinterpret_cast<const uint32_t*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256 + kpb);
          v[k] = make_uint4(__ldg(xr), __ldg(xr + 32), __ldg(xr + 64), __ldg(xr + 96));
#else
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
#endif
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
#if MOE_KPERM && !MOE_KPERM_XLOAD
      if (d[k]) {
        const uint32_t w4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const int kl = kperm_pos((tid & 31) * 8 + 2 * w);
          d[k][(kl >> 3) * 32 + ((kl & 7) >> 1)] = w4[w];
        }
      }
#else
      if (d[k]) *d[k] = v[k];
#endif
  }
  CTA_SYNC();
#if MOE_FINSM
  {  // row 8 h + g of block b -> half h of pair word b * 8 + g, over S.ent (every thread's reads of it are behind the
     // barrier above; the consumers read the table after WS_JOIN)
    unsigned short* t16 = reinterpret_cast<unsigned short*>(finsm_tab()) + (tid >> 1) * 16 + (tid & 1);
    const uint32_t nw[4] = {nwv.x, nwv.y, nwv.z, nwv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      t16[4 * i] = (unsigned short)(nw[i] & 0xFFFFu);
      t16[4 * i + 2] = (unsigned short)(nw[i] >> 16);
    }
  }
#endif
#if MOE_GBALLOT
  if (tid < 32 && lane < nj) {  // this CTA's rows of job lane (release: the CTA's stores are ordered by the barrier)
    const int lo = max(q0, jr), hi = min(q1, S.jrow[lane + 1]);
    if (lo < hi)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p) + lane), "r"(hi - lo) : "memory");
  }
#else
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
#endif
}
#if MOE_GTOK
// (MOE_GREL) route (h, s)'s job | increment << 8, or -1: 24 ints in S.wc (free after routing)
__device__ __forceinline__ int* gtok_rel() {
  return reinterpret_cast<int*>(&reinterpret_cast<Smem*>(smem_raw)->wc[0][0]) + 128;
}
// (MOE_GTOK) this CTA's tokens' x rows (bulk-copied by the x producer at the start) into xA at each local route
// (KPERM_XLOAD order)
__device__ __forceinline__ void wgs_gather_tok(__nv_bfloat16* xA, int* xready, int M) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x, lane = tid & 31, nj = S.njF + S.njS, G = gridDim.x;
  const unsigned char* stg = smem_raw + ((sizeof(Smem) + 127) / 128) * 128 + gtok_stage_off();
  // this thread's 16 B chunk of a row: 4 k pairs 64 apart (KPERM_XLOAD order, as wgs_gather's loads)
  const int kw = (tid >> 5) * 128 + ((tid >> 1) & 3) * 8 + ((tid >> 3) & 3) * 2 + (tid & 1);
  asm volatile("bar.sync 13, %0;\n" ::"n"(NT + 32) : "memory");
  mbar_wait(S.bars + WGS_GTOKB, 0u);
  int jrec = -1, jinc = 0;
  // lane k < 24 holds route k = (token k / 8, slot k % 8)'s entry row; then one uniform pass per local route: its job
  // by ballot
  int qk = -1;
  if (lane < 24) {
    const int t = (int)blockIdx.x + (lane >> 3) * G;
    if (t < M) qk = S.pos[t * 8 + (lane & 7)];
  }
#pragma unroll 1
  for (unsigned vm = __ballot_sync(0xffffffffu, qk >= 0); vm; vm &= vm - 1) {
    const int k = __ffs(vm) - 1, q = __shfl_sync(0xffffffffu, qk, k);
    int js = 0, jc = 0, jr = 0, j = 0;
#pragma unroll 1
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int jj = j0 + lane;
      const int a = jj < nj ? S.jS[jj] : 0x7fffffff, c = jj < nj ? S.jC[jj] : 0, w = jj < nj ? S.jrow[jj] : 0;
      const unsigned bm = __ballot_sync(0xffffffffu, a <= q && q < a + c);
      if (bm) {
        const int l = __ffs(bm) - 1;
        j = j0 + l;
        js = __shfl_sync(0xffffffffu, a, l);
        jc = __shfl_sync(0xffffffffu, c, l);
        jr = __shfl_sync(0xffffffffu, w, l);
        break;
      }
    }
    const int r = q - js, ntt = (jc + 7) >> 3;
    uint4* d = reinterpret_cast<uint4*>(xA + (size_t)jr * HD) +
               ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
    const uint32_t* rw = reinterpret_cast<const uint32_t*>(stg + (k >> 3) * 8192) + kw;
    *d = make_uint4(rw[0], rw[32], rw[64], rw[96]);
    if (tid == k) {
      jrec = j;
      jinc = r == 0 ? 1 + ntt * 8 - jc : 1;
    }
  }
  if (tid < 24) gtok_rel()[tid] = jrec >= 0 ? (jrec | (jinc << 8)) : -1;
  asm volatile("bar.arrive 8, %0;\n" ::"n"(NT + 32) : "memory");  // (orders the stores before the warm warp's releases)
  {
    unsigned short* t16 = reinterpret_cast<unsigned short*>(finsm_tab()) + (tid >> 1) * 16 + (tid & 1);
    const uint4 nwv = *reinterpret_cast<const uint4*>(stg + 3 * 8192 + tid * 16);
    const uint32_t nw[4] = {nwv.x, nwv.y, nwv.z, nwv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      t16[4 * i] = (unsigned short)(nw[i] & 0xFFFFu);
      t16[4 * i + 2] = (unsigned short)(nw[i] >> 16);
    }
  }
}
#endif
// Work left from the previous segment, done after the next segment's first wgmma group: kind 1 = release doneA for job
// j (phase A), kind 2 = add the stage count of a split unit's share and, if that completes it, read the summed partials
// back and run its epilogue.
struct WgsPend {
  int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = S.gsc[0][e];
#if MOE_XBP
    const int kp = kperm_pos(col & 254), odd = g & 1;
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = bf16r(d4[h] * gsc), up = bf16r(d4[2 + h] * gsc);
      v[h] = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
    }
    const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const int tk = nt * 8 + 2 * t + odd;
    if (tk < cnt) {
      const __nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
      st_keep_f32(
          reinterpret_cast<float*>(p.xB + (size_t)S.jrow[j] * HD + (kp & 7) +
                                   (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + (kp >> 3)) * 64 + (tk & 7) * 8)),
          __uint_as_float(*reinterpret_cast<const uint32_t*>(&pr)));
    }
#else
    const int kl = kperm_pos(col & 255);
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (kl & 7);
#define XB_K8 (kl >> 3)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = bf16r(d4[h] * gsc), up = bf16r(d4[2 + h] * gsc);
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + XB_K8) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
#undef XB_K8
#endif
  } else {
#if MOE_YBP
    // y rows as bf16 pairs (rows g, g + 8 of the 16-row block at slot 2 g): 8 lanes write one whole 32 B sector per
    // token; the (1 + post_norm_w) FP32 scale moves to the final pass (ybp_row8)
    const int tok0 = nt * 8 + 2 * t;
    const float gsc = S.gsc[1][e];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(d4[h] * gsc, d4[2 + h] * gsc);
        st_keep_f32(reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(jst + tk) * HD +
                                             r16 * 16 + 2 * g),
                    __uint_as_float(*reinterpret_cast<const uint32_t*>(&v)));
      }
    }
#elif MOE_EPISS
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = S.gsc[1][e];
    const float w0 = 1.f + __bfloat162float(__ldg(p.normw + n0)), w1 = 1.f + __bfloat162float(__ldg(p.normw + n0 + 8));
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      const float va = bf16r(d4[h] * gsc) * w0, vb = bf16r(d4[2 + h] * gsc) * w1;
      sq[h] = va * va + vb * vb;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), va);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), vb);
      }
    }
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      sq[0] += __shfl_xor_sync(0xffffffffu, sq[0], o);
      sq[1] += __shfl_xor_sync(0xffffffffu, sq[1], o);
    }
    if (g == 0) {
      float* ssb = ss_cur() + jst + tok0;
      if (tok0 < cnt) asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(ssb), "f"(sq[0]) : "memory");
      if (tok0 + 1 < cnt) asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(ssb + 1), "f"(sq[1]) : "memory");
    }
#endif
  }
}
#if MOE_EPIF
// a unit epilogue's per-thread context (n-tile 0's store address, the expert's scale, the job's tokens), read before
// its first store. (MOE_FINSS) the per-(route, 16-row block) sums of squares, in the FP32 ybuf's upper half (YBP rows
// use the lower one)
__device__ __forceinline__ float* finss_slots(const Params& p) { return p.ybuf + (size_t)EMAX * HD / 2; }
struct WgsEpi {
  __nv_bfloat16* base;
  float gsc;
  int cnt, tk0;
  uint32_t wpk;
};
template <bool PB>
__device__ __forceinline__ WgsEpi wgs_epi_ctx(const Params& p, const Smem& S, int j, int r16) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, cnt = S.jC[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3, kp = kperm_pos(col & 254), tk0 = 2 * t + (g & 1);
    return WgsEpi{
        p.xB + (size_t)S.jrow[j] * HD + (kp & 7) + (size_t)((((col >> 8) * ntt) * 32 + (kp >> 3)) * 64 + tk0 * 8),
        S.gsc[0][e], cnt, tk0, 0u};
  }
  const uint32_t wpk = finsm_tab()[r16 * 8 + g];
  return WgsEpi{reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(S.jS[j] + 2 * t) * HD + r16 * 16 + 2 * g,
                S.gsc[1][e], cnt, 2 * t, wpk};
}
__device__ __forceinline__ float ex2_ftz(float x) {  // (= __expf's ex2 but for denormal results, which add 0 to 1 here)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
// wgs_epi_tile's XBP / YBP stores of n-tile nt (the same values at the same addresses)
template <bool PB>
__device__ __forceinline__ void wgs_epi_fast(const Params& p, const WgsEpi& c, int nt, const float* d4) {
  if (!PB) {
    const int odd = (threadIdx.x >> 2) & 1;
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float gt = bf16r(d4[h] * c.gsc), up = bf16r(d4[2 + h] * c.gsc);
      v[h] = SILU_DIV(gt, 1.f + ex2_ftz(gt * -1.4426950408889634f)) * up;
    }
    const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    if (nt * 8 + c.tk0 < c.cnt) {
      const __nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
      st_keep_f32(reinterpret_cast<float*>(c.base + nt * 2048),
                  __uint_as_float(*reinterpret_cast<const uint32_t*>(&pr)));
    }
  } else {
    // the stores as below, then the block's sums of squares of tokens 2 t, 2 t + 1 over its 16 rows ((bf16 y) x (1 + w)
    // in FP32, the final pass's values): one exchange leaves token (g & 1) on lane g, two more sum the 8 g lanes
    const float w0 = 1.f + __uint_as_float(c.wpk << 16), w1 = 1.f + __uint_as_float(c.wpk & 0xFFFF0000u);
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162 v = __floats2bfloat162_rn(d4[h] * c.gsc, d4[2 + h] * c.gsc);
      if (nt * 8 + c.tk0 + h < c.cnt)
        st_keep_f32(reinterpret_cast<float*>(c.base + (size_t)(nt * 8 + h) * HD),
                    __uint_as_float(*reinterpret_cast<const uint32_t*>(&v)));
      const float va = __low2float(v) * w0, vb = __high2float(v) * w1;
      sq[h] = va * va + vb * vb;
    }
    const int odd = (threadIdx.x >> 2) & 1;
    float s = odd ? sq[1] : sq[0];
    s += __shfl_xor_sync(0xffffffffu, odd ? sq[0] : sq[1], 4);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    if ((threadIdx.x & 24) == 0 && nt * 8 + c.tk0 + odd < c.cnt)
      st_keep_f32(finss_slots(p) +
                      ((reinterpret_cast<const char*>(c.base) - reinterpret_cast<const char*>(p.ybuf)) >> 5) +
                      odd * 256 + nt * 2048,
                  s);
  }
}
#endif
#if MOE_RELW || MOE_FXWU
// phase A's whole units are released by the warm warp (MOE_RELW) or the fix-up warp (MOE_FXWU), one release per whole
// unit of this CTA's range in the consumers' order. The consumers arrive on named barrier WGS_RELB after the unit's
// epilogue stores (bar.arrive orders them before it completes; +4: one count per warpgroup); the warp marks each
// barrier passed on mbarrier WGS_RELF, and the consumers arrive for the next unit only after that: a barrier never
// mixes two units
constexpr int WGS_RELB = 12, WGS_RELF = MOE_FXWU ? 24 : 21;
__device__ __forceinline__ void wgs_relw_unit(const Params& p, Smem& S, int u) {
  asm volatile("bar.sync %0, %1;\n" ::"n"(WGS_RELB), "n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) {
    mbar_arrive1(S.bars + WGS_RELF);
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + (u >> 5) * 16 + ((u & 31) >> 1)),
                 "r"(4)
                 : "memory");
  }
}
#endif
#if MOE_RELW
__device__ __forceinline__ void wgs_relw(const Params& p, Smem& S) {
#pragma unroll 1
  for (int u = (S.wgr[0] + 15) >> 4, ue = S.wgr[1] >> 4; u < ue; ++u) wgs_relw_unit(p, S, u);
}
#endif
#if MOE_FXW
constexpr int WGS_FXB = BX_E + WGS_NX;  // 12 mbarriers: [k][warpgroup] split share k's partials are added (k 0, 1:
                                        // phase A's, k 2: phase B's without stage 0)
static_assert(WGS_FXB + 12 <= 24, "MOE_FXW barriers");
constexpr int WGS_FXRB = 2;  // warpgroups per read-back batch of the fix-up warp (4: its 64 floats spill)
#endif
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
#if MOE_RELW || MOE_FXWU
  if (pd.kind == 1) {
    const int k = pd.u - ((S.wgr[0] + 15) >> 4);
    if (k > 0) mbar_wait(S.bars + WGS_RELF, (uint32_t)(k - 1) & 1u);
    asm volatile("bar.arrive %0, %1;\n" ::"n"(WGS_RELB), "n"(NT + 32) : "memory");
    pd.kind = 0;
    return;
  }
#endif
#if MOE_FXW
  if (PB && pd.kind == 2) {  // phase B's share without stage 0 (this CTA's first piece): wgs_fxw counts it
    mbar_arrive1(S.bars + WGS_FXB + 8 + wg);
    pd.kind = 0;
    return;
  }
#endif
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
#if MOE_FLSLIM
  static_assert(!PB || ((OKC_WGSDFIN >> 1) & 1), "MOE_FLSLIM: phase B's stage-0 share finishes in wgs_seg");
  if (PB) {  // a share without stage 0 (wgs_seg's designated finisher holds stage 0): count it
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(pd.nst)
                   : "memory");
    pd.kind = 0;
    return;
  }
  if (pd.kind == 2) {  // (kind 1: the release below)
#else
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
    pd.kind = 0;
    return;
  }
#endif
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
    // designated finisher (kind 3): the share processed last in time (phase A: the one holding the unit's last stage;
    // phase B: stage 0). The others count with a fire-and-forget release; the finisher waits for their counts
    if (pd.kind == 2) {
      if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
      pd.kind = 0;
      return;
    }
    if (wt == 0) {
      while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32);
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    pd.kind = 0;
  } else {
    if (wt == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
      S.wglast[wg] = old + pd.nst == 16;
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    const bool last = S.wglast[wg];
    pd.kind = 0;
    if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
#if MOE_EPIF
  const WgsEpi ec = wgs_epi_ctx<PB>(p, S, j, r16);
#endif
  // two n-tiles' loads in flight before their zeroing stores (a load may alias the previous tile's stores)
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#if MOE_FLSLIM
#pragma unroll 1
    for (int k = 0; k < 2 && nt0 + k < ntt; ++k) {
      const float4 vk = k ? v[1] : v[0];
      *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      const float d4[4] = {vk.x, vk.y, vk.z, vk.w};
      wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
    }
#else
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#if MOE_EPIF
        wgs_epi_fast<PB>(p, ec, nt0 + k, d4);
#else
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
#endif
      }
#endif
  }
  if (wt == 0) *fc = 0;
#if MOE_FLSLIM
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  }
  // a whole unit (kind 1) or a finished split one: release (cumulative over the warpgroup's epilogue stores ordered by
  // the barrier); pairs with the producer's acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage
  // ub / 2
  if (wt == 0)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                 : "memory");
  pd.kind = 0;
#else
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
  }
#endif
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
#if MOE_SCZ
  const uint32_t sczb = 0x62006200u + p.zero;
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas serializes
  // every wgmma if a pipeline does not fit, so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first, int st) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#if MOE_BOOK
    const uint64_t xd = (uint64_t)(uint32_t)xs * (uint32_t)(WGS_XS >> 4) + xd0;
#else
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#endif
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint32_t sgp4[4];
    auto raw_pairs = [&](const uint2 sc) {
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        const uint32_t sb = (uint32_t)(js & 1) * 2u;
        sgp4[js] = __byte_perm(js < 2 ? sc.x : sc.y, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
      }
    };
#if MOE_SCZ
    {  // offsets o (scale byte 0x60 + o): pair j's (o_g, o_g+8) at bits 4-8 / 20-24, OR the bf16 bits of 0x60 x 2^64
       // (no carry), from the word as prepare rotates it (MOE_SCZR): j = 0 the word, 1 rotr 5, 2 rotl 6, 3 the
       // byte's nibbles << 4 / << 20 and word bits 3 / 19 (moe.py _scz_offsets)
      const uint32_t ow = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4);
      const uint32_t ob = pc[8704 + wp * 32 + lane];
      constexpr uint32_t OM = 0x01F001F0u;
      sgp4[0] = (ow & OM) | sczb;
      sgp4[1] = (__funnelshift_r(ow, ow, 5) & OM) | sczb;
      sgp4[2] = (__funnelshift_l(ow, ow, 6) & OM) | sczb;
      sgp4[3] = ((ob * 0x10010u) & 0x00F000F0u) | ((ow * 32u) & 0x01000100u) | sczb;
      // an escaped record (offset 31): this stage's raw scale bytes from w[12] / w[13]; a warp-uniform branch around a
      // one-trip loop
      const bool esc = sgp4[0] >= 0x63F00000u;  // pair 0's upper offset is 31 (a valid one is <= 30: <= 0x63E0)
      if (__any_sync(0xffffffffu, esc)) {
#pragma unroll 1
        for (uint32_t once = 0; once <= p.zero; ++once)
          if (esc)
            raw_pairs(__ldg(reinterpret_cast<const uint2*>(
                (PB ? p.wBn : p.wAn) +
                ((size_t)(((S.jE[u >> UBL] << UBL) + (u & ((1 << UBL) - 1))) * 16 + st)) * UNIT_BYTES +
                wg * WGS_PIECE_RAW + 8192 + (wp * 32 + lane) * 8)));
      }
    }
#else
    raw_pairs(*reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8));
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if MOE_NOPF
      } else {
        __syncwarp();  // (the arrive takes the last load's word as an operand: it issues after that LDS returned)
        if (lane == 0)
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BW_E + ws)), "r"(cwg.w)
                       : "memory");
      }
#else
      } else {
        // the generic loads complete before the slot's async-proxy refill can land (the arrive alone does not wait)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);
      }
#endif
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = sgp4[js];
          af[ci & 1][jj][0] = bmul2l(r0, sgp);
          af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp);
          af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          // the previous stage's last group just retired: its x slot is free (a segment's first stage has none: the
          // previous segment freed its last slot at its end). Slot s's empty barrier sits at BX_E + (s + 1) % 3, so the
          // previous slot's is at this slot's index
          if (!FIRST && lane == 0) mbar_arrive1(S.bars + BX_E + xs);
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
        // the designated finisher reads the other shares' count once, here (acquire): S.wglast
        if (PB && FIRST && ci == OKC_WGSFCI && slot >= 0 && s0 == 0 && wt == 0)
          S.wglast[wg] = ld_acquire(wgs_cnt(p, PB) + slot * 4 + wg) >= 16 - (s1 - s0);
      }
    }
    ++seq;
  };
#if MOE_BOOK
  const int seq_end = seq + (s1 - s0);
  stage(std::true_type{}, s0);
#pragma unroll 1
  while (seq < seq_end) stage(std::false_type{}, s1 - (seq_end - seq));
#else
  stage(std::true_type{}, s0);
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{}, st);
#endif
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + seq % WGS_NX);
  if (PB && ((OKC_WGSDFIN >> 1) & 1) && slot >= 0 && s0 == 0) {
    // phase B's designated finisher: its own partial stays in registers; the other shares added theirs into the fixup
    // buffer
    int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    float4 v[NTT];
    if (NTT <= WGS_BPRE_NT) {
      wgs_wait(S.bars + BW_F + seq % WGS_NS, (uint32_t)(seq / WGS_NS) & 1u, 0);
      const unsigned char* pv = ring + (seq % WGS_NS) * UNIT_BYTES + wg * NTT * 2048 + wt * 16;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = *reinterpret_cast<const float4*>(pv + nt * 2048);
    } else {
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      if (!S.wglast[wg]) {
        if (wt == 0) {
          while (ld_acquire(fc) < 16 - (s1 - s0)) __nanosleep(32);
        }
        asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      d[nt][0] += v[nt].x;
      d[nt][1] += v[nt].y;
      d[nt][2] += v[nt].z;
      d[nt][3] += v[nt].w;
    }
    if (wt == 0) *fc = 0;
  } else if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3])
                   : "memory");
#if MOE_FXW
    if (!PB) {  // (a CTA's phase-A range holds at most one split share with stage 0 and one without)
      mbar_arrive1(S.bars + WGS_FXB + (s0 != 0 ? 4 : 0) + wg);
      return;
    }
#endif
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#if MOE_EPIF
  const WgsEpi ec = wgs_epi_ctx<PB>(p, S, j, r16);
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_fast<PB>(p, ec, nt, d[nt]);
#else
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
#endif
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
#if MOE_ADISP
      if (!wgs_next(PB, S.wgr[2 * PB], S.wgr[2 * PB + 1], gs, ge)) break;
#else
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) {
        gs = a0;
        ge = sp;
      } else
        break;
#endif
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1:
        wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 2:
        wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 3:
        wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 4:
        wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 5:
        wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 6:
        wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 7:
        wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      default:
        wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
#if MOE_NOGBAR
  if (PB) {  // doneB: each warpgroup once per unit whose epilogue this CTA ran (stage 0 in its range), lane = unit
    const int lane = threadIdx.x & 31, warp = WARP_IDX(threadIdx.x), u = ((S.wgr[2] + 15) >> 4) + lane;
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + (warp >> 2)) : "memory");
    if ((warp & 3) == 0 && u * 16 < S.wgr[3])
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(flags_cur() + 544 + S.jE[u >> 4]), "r"(1)
                   : "memory");
  }
#endif
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB), all
// 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132)
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc;
    S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc;
  S.wcpB[nj] = (int)accB;
  S.wtot = acc;
  S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if ((uint32_t)pre[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] +
                      (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
#if MOE_SLIM
  int c = (int)((xe - 1) * (uint32_t)G / tot);  // (tot * G < 2^32: wgs_prefix's bound)
#else
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
#endif
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#if MOE_FXW
// the CTA holding stage s of phase pb, at most c0: wgs_cta_of's search down from c0 (32-bit: a 64-bit divide is a
// shared subroutine call whose register interface reaches the consumers' call sites)
__device__ __forceinline__ int wgs_cta_below(const Smem& S, int pb, int s, int c0, int G) {
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] +
                      (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  int c = c0;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
// the fix-up warp: this CTA's phase-A split shares in wgs_phase's order (k 0: the one holding its unit's stage 0, run
// first; k 1: the leading partial). Once a share's 4 warpgroups added their partials (S.bars[WGS_FXB + 4 k + wg]), the
// 4 stage counts at once (lane wg) and, for each warpgroup whose count completes the unit, the summed partials'
// read-back, zeroing and epilogue (as wgs_flush), then its doneA release: the 4 warpgroups' chains overlap. MOE_FXWU:
// the whole units' releases in between, in the consumers' order. Then phase B's share without stage 0 (counted for its
// designated finisher, as wgs_flush's kind 2)
#if MOE_FXWU
// the releases of phase A's whole units [lb, ue) in the consumers' order (wgs_next): part 0 the ones run before the
// leading partial (all but the last under the 4-piece order, else none), part 1 the rest
__device__ __forceinline__ void wgs_fxw_whole(const Params& p, Smem& S, int part) {
  const int g0 = S.wgr[0], g1 = S.wgr[1], lb = (g0 + 15) >> 4, ue = g1 >> 4, um = wgs_four(g0, g1) ? ue - 1 : lb;
#pragma unroll 1
  for (int u = part ? um : lb, e = part ? ue : um; u < e; ++u) wgs_relw_unit(p, S, u);
}
#endif
__device__ __forceinline__ void wgs_fxw(const Params& p, Smem& S) {
  WS_JOIN();
  const int lane = threadIdx.x & 31;
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
#if MOE_FXWU
    if (k == 1) wgs_fxw_whole(p, S, 0);
#endif
    const int g0 = S.wgr[0], g1 = S.wgr[1];  // (re-read per share: no state live across the loop)
    if (k == 0 ? (g1 & 15) == 0 || ((g1 >> 4) << 4) < g0 : (g0 & 15) == 0 || g0 >= g1) continue;
    const int u = (k == 0 ? g1 : g0) >> 4, s0 = k == 0 ? 0 : g0 & 15, nst = k == 0 ? g1 & 15 : min(16 - s0, g1 - g0);
    const int j = u >> 5, ub = u & 31, ntt = (S.jC[j] + 7) >> 3;
    const int slot = k == 0 ? (int)blockIdx.x : wgs_cta_below(S, 0, u << 4, blockIdx.x, gridDim.x);
#pragma unroll
    for (int wg = 0; wg < 4; ++wg) mbar_wait(S.bars + WGS_FXB + 4 * k + wg, 0u);  // (they end the share together)
    int last = 0;  // lane wg < 4: warpgroup wg's count, then whether it completed the unit
    if (lane < 4) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
                   : "=r"(old)
                   : "l"(wgs_cnt(p, false) + slot * 4 + lane), "r"(nst)
                   : "memory");
      last = old + nst == 16;
    }
    const uint32_t lm = __ballot_sync(0xffffffffu, last);  // the warpgroups this share finishes
    if (!lm) continue;
    __syncwarp();  // (orders every lane's read-back after its warpgroup's lane's acquire: no fence.acq_rel round trip)
    float* fb = wgs_fix(p, false) + (size_t)slot * 4 * WGS_FIXW + lane * 4;
#pragma unroll 1
    for (int b = 0; b < ntt * (4 / WGS_FXRB); ++b) {  // n-tile nt of WGS_FXRB warpgroups' 16-row blocks, by lane
      const int nt = b / (4 / WGS_FXRB), w0 = b % (4 / WGS_FXRB) * WGS_FXRB;
      float4 v[WGS_FXRB][4];
#pragma unroll
      for (int i = 0; i < WGS_FXRB; ++i)
#pragma unroll
        for (int wp = 0; wp < 4; ++wp)
          if ((lm >> (w0 + i)) & 1u)
            v[i][wp] = __ldcg(reinterpret_cast<const float4*>(fb + (w0 + i) * WGS_FIXW + wp * 128 + nt * 512));
#pragma unroll
      for (int i = 0; i < WGS_FXRB; ++i)
        if ((lm >> (w0 + i)) & 1u)
#pragma unroll
          for (int wp = 0; wp < 4; ++wp) {
            float* f = fb + (w0 + i) * WGS_FIXW + wp * 128 + nt * 512;
            *reinterpret_cast<float4*>(f) = make_float4(0.f, 0.f, 0.f, 0.f);
            const float d4[4] = {v[i][wp].x, v[i][wp].y, v[i][wp].z, v[i][wp].w};
            wgs_epi_tile<false>(p, S, j, ub * 16 + (w0 + i) * 4 + wp, nt, d4);
          }
    }
    __syncwarp();
    if (last) {
      wgs_cnt(p, false)[slot * 4 + lane] = 0;
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_DONEAS(p) + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
    }
  }
#if MOE_FXWU
  wgs_fxw_whole(p, S, 1);
#endif
  const int g0 = S.wgr[2], g1 = S.wgr[3];  // phase B's split share without stage 0: its counts, for the finisher
  if ((g0 & 15) != 0 && g0 < g1) {
    const int slot = wgs_cta_below(S, 1, (g0 >> 4) << 4, blockIdx.x, gridDim.x);
#pragma unroll
    for (int wg = 0; wg < 4; ++wg) mbar_wait(S.bars + WGS_FXB + 8 + wg, 0u);
    if (lane < 4)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_cnt(p, true) + slot * 4 + lane),
                   "r"(min(16 - (g0 & 15), g1 - g0))
                   : "memory");
  }
}
#endif
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) {
    if (BIG)
      fat_stream<PB, true>(p, S, xbuf, nF, ubs);
    else
      fat_stream_ni<PB>(p, S, xbuf, nF, ubs);
  }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
#if MOE_JSB
  (void)nSs;
  v0 = 0;
  v1 = S.wsr[PB ? 1 : 0];
#elif MOE_CSPLIT
  (void)nSs;
  v0 = S.wsr[PB ? 2 : 0];
  v1 = S.wsr[PB ? 3 : 1];
#else
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
#endif
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf;
  (void)cBn;
#if MOE_G2
  (void)v0;
  (void)v1;
  const int s0 = PB ? 4 : 0;
  skinny_ring_ws<PB>(p, S, S.wsr[s0], S.wsr[s0 + 1], reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                     S.wsr[s0 + 2], S.wsr[s0 + 3]);
#else
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#endif
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf,
                  cB0, cBn, nS, nSs);
#endif
}

#if MOE_SSDET
// warp w sums route slot w's 256 unit sums (8 per lane in order, then a xor butterfly): a route's ss is one fixed-order
// sum whatever order phase B ran in; every thread of the CTA calls it
__device__ __forceinline__ void ssd_sum(const Params& p, float* ssd, const int* q, float* ssv) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int qw = -1;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (s == w) qw = q[s];
  if (qw >= 0) {
    const float4* src = reinterpret_cast<const float4*>(ssd_part(p) + (size_t)qw * RB_B) + lane * 2;
    const float4 a = __ldcg(src), b = __ldcg(src + 1);
    float t = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
    for (int o = 16; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
#if MOE_SSDFACTOR
    if (lane == 0) ssd[w] = rsqrtf(t * (1.f / HD) + 1e-8f);
#else
    if (lane == 0) ssd[w] = t;
#endif
  }
  CTA_SYNC();
#pragma unroll
  for (int s = 0; s < 8; ++s) ssv[s] = q[s] >= 0 ? ssd[s] : 0.f;
}
#endif

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n"
               : "=l"(v)
               : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(MOE_SMEM)->ssp;
#endif
}
#if MOE_WARMEND
static_assert(OKC_PRMTSC,
              "EW: S.lut (unused with the PRMT scale decode) holds the dry walk's reduction and WgsEndArgs");
// (MOE_YBP) ybuf rows are bf16 pairs: rows g and g + 8 of the 16-row block side by side at slot 2 g; half h of a pair
// block gives features 8 h .. 8 h + 7, scaled by 1 + post_norm_w in FP32 (bit for bit the value an FP32 ybuf row would
// hold)
__device__ __forceinline__ void ybp_row8(const unsigned char* blk, int h, const float* w1p, float (&v)[8],
                                         bool gmem = false) {
  uint4 a, b;
  if (gmem) {
    a = __ldcg(reinterpret_cast<const uint4*>(blk));
    b = __ldcg(reinterpret_cast<const uint4*>(blk) + 1);
  } else {
    a = reinterpret_cast<const uint4*>(blk)[0];
    b = reinterpret_cast<const uint4*>(blk)[1];
  }
  const uint32_t wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int g = 0; g < 8; ++g) v[g] = __uint_as_float(h ? (wd[g] & 0xFFFF0000u) : (wd[g] << 16)) * w1p[g];
}
constexpr int FINR_GEN = 256;  // p.doneA[256]: vb2's launch counter, [264 + 128 k, + JMAX): doneB copy k (no build uses
static_assert(JMAX <= 120 && FINR_GEN + 8 + 128 + JMAX <= 512,
              "MOE_FINR: doneB in p.doneA[256, 512)");  // doneA >= 256)
__device__ __noinline__ void wgs_end(int tid, bool dry) {
  // (no Params reference: an addressable kernel parameter block would be copied to the stack and every parameter read
  // would become a local load; the pointers it needs sit in S.lut, see WgsEndArgs)
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  const WgsEndArgs& ea = *reinterpret_cast<const WgsEndArgs*>(S.lut + 160);
  float* red = reinterpret_cast<float*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const uint32_t bid = dry ? 10u : 1u, bcnt = dry ? 32u : (uint32_t)NT;
#define ESYNC() asm volatile("bar.sync %0, %1;\n" ::"r"(bid), "r"(bcnt) : "memory")
  if (dry) red = reinterpret_cast<float*>(S.lut);
  // (1 + post_norm_w) of this thread's 8 features: an input, so its load (one 16 B word) runs under the grid barrier
  const uint4 nwr = __ldg(reinterpret_cast<const uint4*>(ea.normw) + tid);
  ESYNC();
  // doneB's own launch counter p.doneA[FINR_GEN] (vb2 launches only: other builds share the scratch and bump ctr[3]),
  // read by the warm warp with its table (tab[120]); copy (vgen & 1) is this launch's, the other one is zeroed after
  // the barrier
  asm volatile("bar.sync %0, %1;\n" ::"r"(dry ? 10u : 11u), "r"(dry ? 32u : (uint32_t)(NT + 32)) : "memory");
  const int vgen = dry ? 0 : reinterpret_cast<const int*>(&S.wc[0][0])[120];
  // doneB: one count per phase-B unit whose epilogue this CTA ran (release: the epilogue stores are ordered before by
  // ESYNC), then the grid barrier's arrival; its wait comes after the output stores
  int* const doneB = ea.doneA + FINR_GEN + 8 + (vgen & 1) * 128;
  if (!dry && tid < 32) {
#pragma unroll 1
    for (int u = ((S.wgr[2] + 15) >> 4) + tid; u * 16 < S.wgr[3]; u += 32)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(doneB + (u >> 4)), "r"(1) : "memory");
    if (tid == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(ea.ctr + 4 + (S.gen & 1)), "r"(1) : "memory");
  }
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos], every token of this CTA at once
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    constexpr int ECAP = 12;
    static_assert((size_t)ECAP * 8192 + (NW * 24 + 24) * 4 <= (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS,
                  "final pass slices in the ring");
    const int* tab =
        reinterpret_cast<const int*>(&S.wc[0][0]);  // [0..24) row, [24..48) weight bits, [48..52) bounds, 52 T
    const int lane = tid & 31, warp = WARP_IDX(tid);
    const int T = dry ? 1 : tab[52], E = dry ? 8 : tab[48 + T];
    unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
    unsigned char* cb = dry ? reinterpret_cast<unsigned char*>(S.lut) : ring;
    const int cst = dry ? 0 : 8192, cto = dry ? (tid & 3) * 16 : tid * 16, cbk = cto & ~31;
    float w1p[8];
    {
      const uint32_t nw[4] = {nwr.x, nwr.y, nwr.z, nwr.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w1p[2 * i] = 1.f + __uint_as_float(nw[i] << 16);
        w1p[2 * i + 1] = 1.f + __uint_as_float(nw[i] & 0xFFFF0000u);
      }
    }
    float* red = dry ? reinterpret_cast<float*>(S.lut) + 32 : reinterpret_cast<float*>(ring + (size_t)ECAP * 8192);
    // entry e's ybuf row slices staged (E <= ECAP; more entries read their rows from global) while warp e % NW sums its
    // 256 block slots (8 per lane in order, then a xor butterfly: one fixed order) into red[e] = route weight x
    // rsqrt(ss / HD + eps); one CTA barrier, then load, multiply-add, store. (MOE_FINR) warp e % NW waits for entry e's
    // job before copying the row
#pragma unroll 1
    for (int e = warp; e < E; e += NW) {
      if (!dry && lane == 0) {
        const int* db = doneB + tab[56 + e];
        while (ld_acquire(db) < 16) __nanosleep(32);
      }
      __syncwarp();
      if (E <= ECAP) {
        const unsigned char* src = reinterpret_cast<const unsigned char*>(
            reinterpret_cast<const __nv_bfloat16*>(ea.ybuf) + (size_t)(dry ? 0 : tab[e]) * HD);
#pragma unroll
        for (int k = 0; k < NT / 32; ++k) {
          const int ck = lane + 32 * k;
          const uint32_t dst = smem_u32(cb + (size_t)e * cst + (dry ? (ck & 3) * 16 : ck * 16));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src + ck * 16) : "memory");
        }
      }
      const float4* src =
          reinterpret_cast<const float4*>(ea.ybuf + (size_t)EMAX * HD / 2 + (size_t)(dry ? 0 : tab[e]) * 256) +
          lane * 2;
      const float4 a = __ldcg(src), b = __ldcg(src + 1);
      float t = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
      if (lane == 0) red[e] = (dry ? 0.f : __int_as_float(tab[24 + e])) * rsqrtf(t * (1.f / HD) + 1e-8f);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    ESYNC();
#if MOE_VSLIM
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int h = 0; h < 3; ++h) {
      if (h < T) {
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
        const int e0 = dry ? 0 : tab[48 + h], e1 = dry ? 8 : tab[48 + h + 1];
#pragma unroll 1
        for (int e = e0; e < e1; ++e) {
          const float r = red[e];
          float v[8];
          const unsigned char* yrow = reinterpret_cast<const unsigned char*>(
              reinterpret_cast<const __nv_bfloat16*>(ea.ybuf) + (size_t)tab[e] * HD);
          ybp_row8((E <= ECAP ? cb + (size_t)e * cst : yrow) + cbk, tid & 1, w1p, v, E > ECAP);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += r * v[i];
        }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        __nv_bfloat16* orow = dry ? ea.inter : ea.out + (size_t)(blockIdx.x + h * gridDim.x) * HD;
        *reinterpret_cast<uint4*>(orow + tid * 8) = o;
      }
    }
    // the grid barrier (every CTA past phase B), then this CTA's share of the zeroing: only blocks 0..2 wait, the
    // others exit
    if (!dry && (int)blockIdx.x * NT < JMAX * 16) {
      if (tid == 0) {
        const int* bc = ea.ctr + 4 + (S.gen & 1);
        while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
        if (blockIdx.x == 0) {
          atomicAdd(ea.ctr + 3, 1);
          atomicAdd(ea.doneA + FINR_GEN, 1);
        }
      }
      ESYNC();
      const int G = gridDim.x, i0 = (int)blockIdx.x * NT + tid;
      if (i0 < 2) ea.ctr[i0] = 0;                                               // dynamic pool counters
      if (i0 < JMAX) ea.doneA[FINR_GEN + 8 + ((vgen + 1) & 1) * 128 + i0] = 0;
#if MOE_VSLIM
#pragma unroll 1
#endif
      for (int i = i0; i < JMAX; i += G * NT) ea.xready[i] = 0;
#if MOE_VSLIM
#pragma unroll 1
#endif
      for (int i = i0; i < JMAX * 16; i += G * NT) ea.doneAs[i] = 0;
    }
  }
#undef ESYNC
}
#endif

// ==== 10. the kernel: moe_fused ====
#if MOE_ENTRY
// the routed entry's start: lane 0 of each warp polls the caller's ready counter until it reaches want (gpu-scope
// acquire, wrap-safe); the warp barrier orders the other lanes' reads after it
__device__ __forceinline__ void entry_wait(const int* ready, int want) {
  if ((threadIdx.x & 31) == 0)
    while ((int)((unsigned)ld_acquire(ready) - (unsigned)want) < 0) __nanosleep(32);
  __syncwarp();
}

// moe_fused's body, also the routed entry's (READY: wait for the caller's ready counter, not the previous grid)
template <bool BIG, bool READY>
__device__ __forceinline__ void moe_main(Params p, const int* ready, int want) {  // (by value, as the kernel's)
#else
#if MOE_EXACT1
template <bool BIG, int FIXM = 0>
#else
template <bool BIG>
#endif
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
#endif
#if MOE_EXACT1
  if constexpr (FIXM != 0) p.M = FIXM;
#endif
  Smem& S = *reinterpret_cast<Smem*>(MOE_SMEM);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(MOE_SMEM + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
#if MOE_ENTRY
  if constexpr (READY)
    entry_wait(ready, want);
  else
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
#if MOE_JSB
  if (tid >= NT + 32) {
    jsb_stager(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if MOE_G2
  if (tid >= NT + 64) {
    g2_stager(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if MOE_RWARP
  if (tid >= NT + 32) {
    ws_refill(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
  if (tid >= NT) {
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#if MOE_WARMEND
    else if (tid < NT + 64)
      wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else {
      asm volatile("barrier.sync 7, %0;\n" ::"n"(WGS_B7) : "memory");
      asm volatile("barrier.arrive 2, %0;\n" ::"n"(NTL) : "memory");
      asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 32) : "memory");
      if (const int ln = tid & 31; ln < 24) {
        const int v = gtok_rel()[ln];
        if (v >= 0)
          asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(WGS_XREADY(p) + (v & 255)), "r"(v >> 8)
                       : "memory");
      }
      asm volatile("barrier.sync 9, %0;\n" ::"n"(WGS_B9) : "memory");
      wgs_relw(p, S);
      mbar_wait(S.bars + 20, 0);
      wgs_end(tid & 31, true);
      {
        const int ln = tid & 31;
        const char* nwb = reinterpret_cast<const char*>(p.normw);
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(nwb + ln * 128));
        asm volatile("prefetch.global.L2 [%0];\n" ::"l"(nwb + 4096 + ln * 128));
      }
      {
        const int ln = tid & 31, G = gridDim.x, c = blockIdx.x;
        const int T = p.M > c ? (p.M - 1 - c) / G + 1 : 0;
        // (T <= 3: run asserts ceil(chunk / grid) <= 3)
        const int h = ln >> 3, tk = c + h * G;
        const int q = (ln < 24 && h < T) ? (int)S.pos[tk * 8 + (ln & 7)] : -1;
        const unsigned bal = __ballot_sync(0xffffffffu, q >= 0);
        int* tab = reinterpret_cast<int*>(&S.wc[0][0]);
        if (q >= 0) {
          const int rk = __popc(bal & ((1u << ln) - 1u));
          tab[rk] = q;
          tab[24 + rk] = __float_as_int(__ldg(p.topk_w + tk * 8 + (ln & 7)));
          {
            int jb = 0;
            const int nj = S.njF + S.njS;
#pragma unroll 1
            for (int jj = 0; jj < nj; ++jj)
              if (S.jS[jj] <= q && q < S.jS[jj] + S.jC[jj]) jb = jj;
            tab[56 + rk] = jb;
          }
        }
        if (ln < 4) tab[48 + ln] = __popc(bal & ((1u << (8 * ln)) - 1u));
        if (ln == 0) tab[52] = T;
        if (ln == 0) tab[120] = *reinterpret_cast<volatile const int*>(p.doneA + FINR_GEN);
        __syncwarp();
        __threadfence_block();
        asm volatile("bar.arrive 11, %0;\n" ::"n"(NT + 32) : "memory");
      }
    }
#else
#if MOE_FXW
    else if (tid >= NT + 64)
      wgs_fxw(p, S);
#endif
    else
      wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#endif
#if MOE_WPDRY
    if (tid != NT) return;
  } else {
#else
    return;
  }
#endif
#endif
#if FAST1_ON
    // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
    // from the touched-expert mask alone; the last warp issues them before routing
    if (tid >= NT - 32) {
      const int ln = tid & 31;
#if OKC_SPLIT
      S.fcnt[ln] = 0;
      __syncwarp();
      for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
        const int i = i0 + ln;
        int e = -1;
        if (i < p.M * 8) {
          e = __ldg(p.topk_ids + i) - p.lo;
          if (e < 0 || e >= p.nloc) e = -1;
        }
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
      }
      __syncwarp();
      int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, jincl, d);
        if (ln >= d) jincl += v;
      }
      const int njob = __shfl_sync(0xffffffffu, jincl, 31);
#if !MOE_CSPLIT
      const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
#endif
      const float rG1 = __fdividef(1.f, (float)gridDim.x);
#if MOE_CSPLIT && MOE_G2
      const int v01 = csplit((njob + 1) >> 1, RB_A_LOG, CSW_A, blockIdx.x, gridDim.x, rG1);
      const int v11 = csplit((njob + 1) >> 1, RB_A_LOG, CSW_A, blockIdx.x + 1, gridDim.x, rG1);
#elif MOE_CSPLIT
      const int v01 = csplit(njob, RB_A_LOG, CSW_A, blockIdx.x, gridDim.x, rG1);
      const int v11 = csplit(njob, RB_A_LOG, CSW_A, blockIdx.x + 1, gridDim.x, rG1);
#else
      const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
#endif
      const int n1 = min(OKC_FAST1, v11 - v01);
      int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        const int jj = (v01 + i) >> RB_A_LOG;
        fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
      }
#else
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
#if MOE_FWEARLY
    const float fw0 = ln < E8 ? __ldg(p.topk_w + ln) : 0.f;
#endif
    if (ln == 0) {
#if MOE_SLIM
#pragma unroll 1
#endif
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) {
        mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW);
        mbar_init(S.wsre + k, 1);
      }
#if MOE_JSB
      for (int k = 0; k < 2; ++k) {
        mbar_init(S.xful + k, 1);
        mbar_init(S.xemp + k, NW);
      }
      S.jcred = 0;
#endif
#if MOE_G2
      mbar_init(&S.gxful, 32);
      mbar_init(&S.gxemp, NW);
      for (int w = 0; w < NW; ++w) S.gxsw[w] = 0;
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) {
      const int e = ev0 - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    if (ln + 32 < E8) {
      const int e = ev1 - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    for (int i = ln + 64; i < E8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
      if (ln == 0) {
#if OKC_SPLIT
        for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
        for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
        for (int k = 0; k < NRB; ++k) {
          mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW);
          mbar_init(S.wsre + k, 1);
        }
#if MOE_G2
        g2_init(S);
#endif
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
        const int v0 = v01, n = n1;
#else
#if MOE_JSB
      const int n =
          min(OKC_FAST1, jsb_count(__popc(m) * RB_A, blockIdx.x, gridDim.x, __fdividef(1.f, (float)gridDim.x)));
#elif MOE_G2
      const int nS = ((__popc(m) + 1) >> 1) * RB_A;
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#else
      const int nS =
          __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
#endif
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
        for (int i = 0; i < OKC_FAST1; ++i) {
          if (i >= n) break;
          const int v = v0 + i;
          const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
#if MOE_JSB
        const int v = blockIdx.x + i * gridDim.x;
#else
        const int v = v0 + i;
#endif
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
          const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
          unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)),
                       "r"(UNIT_BYTES)
                       : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
                       " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(slot)),
                       "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG
                       : "memory");
        }
        S.preissued = n > 0 ? n : 0;
      }
#if MOE_FWEARLY
      S.fwt[ln] = fw0;
#endif
    }
#endif
#if !MOE_GTOK
    for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
#if !MOE_SLIM && !MOE_VSLIM
    for (int i = tid; i < (OKC_PRMTSC ? 0 : 256);
         i += NT) {
      const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
      uint32_t b;
      if (ex == 15 && mt == 7) {
        b = 0xFFFFu;
      } else {
        float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
        v *= 0x1p64f;
        b = __float_as_uint(sgn ? -v : v) >> 16;
      }
      S.lut[i] = b | (b << 16);
    }
#endif
#if MOE_GENLATE
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
#define LAUNCH_GEN gen
#else
#define LAUNCH_GEN S.gen
#endif
    if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
      // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
      // partial buffer free (the epilogue warpgroup)
      for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 2 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#if MOE_FXW
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + WGS_FXB + k, 128);
#endif
#if MOE_WARMEND
      mbar_init(S.bars + 20, 1);
#endif
#if MOE_RELW || MOE_FXWU
      mbar_init(S.bars + WGS_RELF, 1);
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      S.preissued = 0;
#endif
      S.seq = 0;
      S.fseq = 0;
#if MOE_WARMEND
      *reinterpret_cast<WgsEndArgs*>(S.lut + 160) =
          WgsEndArgs{p.ctr, p.doneA, p.xready, p.doneAs, p.ybuf, p.topk_w, p.normw, p.out, p.inter, p.dbg, p.M};
#endif
      S.preissuedB = 0;
      S.xbuf_ptr = xbuf;
#if MOE_GENWARP
    }
    if (tid == NT - 32) {
#endif
#if !MOE_GENLATE
#if MOE_NOGBAR
#else
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
#endif
      const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
#if MOE_NOGBAR
      S.fl = flag_base(p) + 64 + (*reinterpret_cast<volatile const int*>(flag_base(p)) & 1) * FLAG_COPY;
#endif
    }
#if SKDYN
    for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
    route(p, S);
#if MOE_GENLATE
    if (tid == 0) {
      S.gen = gen;
      S.ssp = (gen & 1) ? p.ss1 : p.ss;
    }
#endif
#if OKC_WGS && !MOE_RTE
    __threadfence_block();
    asm volatile("barrier.arrive 7, %0;\n" ::"n"(WGS_B7) : "memory");
#endif
    {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
      float* other = (LAUNCH_GEN & 1) ? p.ss : p.ss1;
      for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
      if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((LAUNCH_GEN + 1) & 1)] = 0;

#if MOE_NOGBAR
      int* flo = S.fl == flag_base(p) + 64 ? S.fl + FLAG_COPY : flag_base(p) + 64;
      if (blockIdx.x * NT + tid < FLAG_COPY) flo[blockIdx.x * NT + tid] = 0;
#endif
#undef LAUNCH_GEN
    }
#if OKC_WS
    if (tid == 0) {
      const int G = gridDim.x, c = blockIdx.x;
      const float rG = __fdividef(1.f, (float)G);
#if MOE_CSPLIT && MOE_G2
      g2_csplit(S.njS, c, G, rG, S.wsr);
#elif MOE_CSPLIT
    S.wsr[0] = csplit(S.njS, RB_A_LOG, CSW_A, c, G, rG);
    S.wsr[1] = csplit(S.njS, RB_A_LOG, CSW_A, c + 1, G, rG);
    S.wsr[2] = csplit(S.njS, RB_B_LOG, CSW_B, c, G, rG);
    S.wsr[3] = csplit(S.njS, RB_B_LOG, CSW_B, c + 1, G, rG);
#else
      const int nA = S.njS * RB_A, nB = S.njS * RB_B;
#if MOE_JSB
      S.wsr[0] = jsb_count(nA, c, G, rG);
      S.wsr[1] = jsb_count(nB, c, G, rG);
#elif MOE_G2
      const int jE = (S.njS + 1) >> 1;
      const int nAE = jE * RB_A, nBE = jE * RB_B;
      S.wsr[0] = muldiv_g(nAE, c, G, rG);
      S.wsr[1] = muldiv_g(nAE, c + 1, G, rG);
      S.wsr[2] = nAE + muldiv_g(nA, c, G, rG) - S.wsr[0];
      S.wsr[3] = nAE + muldiv_g(nA, c + 1, G, rG) - S.wsr[1];
      S.wsr[4] = muldiv_g(nBE, c, G, rG);
      S.wsr[5] = muldiv_g(nBE, c + 1, G, rG);
      const bool tb = nB - nBE >= 2 * G;
      const int bt0 = tb ? muldiv_g(nA + nB, c, G, rG) - muldiv_g(nA, c, G, rG) : muldiv_g(nB, c, G, rG);
      const int bt1 = tb ? muldiv_g(nA + nB, c + 1, G, rG) - muldiv_g(nA, c + 1, G, rG) : muldiv_g(nB, c + 1, G, rG);
      S.wsr[6] = nBE + bt0 - S.wsr[4];
      S.wsr[7] = nBE + bt1 - S.wsr[5];
#else
      S.wsr[0] = muldiv_g(nA, c, G, rG);
      S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
      S.wsr[2] = muldiv_g(nB, c, G, rG);
      S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#endif
#endif
    }
    WS_JOIN();
#endif
#if OKC_WGS
#if !MOE_RTE
    if (tid < 32) {
      const int nj = S.njF + S.njS;
      int carry = 0;
#if MOE_SLIM
      for (int j0 = 0; j0 < 32; j0 += 32) {  // (M <= 63: one job per local expert at most, nj <= 32)
#else
      for (int j0 = 0; j0 < nj; j0 += 32) {
#endif
        const int j = j0 + tid;
        const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
        int incl = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, incl, d);
          if (tid >= d) incl += t;
        }
        if (j < nj) S.jrow[j] = carry + incl - v;
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (tid == 0) S.jrow[nj] = carry;
    }
    CTA_SYNC();
#endif
    // phase A's x into xA (this CTA's share of the rows), before the producers start
#if MOE_GTOK
    wgs_gather_tok(p.xA, WGS_XREADY(p), p.M);
#else
  wgs_gather(p, S);
#endif
    WS_JOIN();
    {
      unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
      int seq = 0;
      wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
      wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    }
#else
  run_phase<false, BIG>(p, S, xbuf);
  run_phase<true, BIG>(p, S, xbuf);
#endif
#if OKC_WS
    WS_JOIN();
#endif
    // programmatic dependent launch: the next kernel may start its prologue now (its griddepcontrol.wait still waits
    // for this grid)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    // grid barrier on this launch's counter (two, by generation: the other was zeroed by this launch); the last arriver
    // bumps the generation
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
    // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
#if MOE_SSDCOLS == 4
    constexpr int FSEGP = HD / (NT * 4);
#else
  constexpr int FSEGP = HD / (NT * MOE_SSDCOLS);
#endif
    const int itp = blockIdx.x;
    const bool hasp = itp < p.M * FSEGP;
    const int tkp = hasp ? itp / FSEGP : 0;
    int qvp[8];
    float wvp[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
#if MOE_FWEARLY
      wvp[s] = (qvp[s] >= 0) ? S.fwt[tkp * 8 + s] : 0.f;
#else
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
#endif
    }
#endif
#if MOE_WARMEND
    wgs_end(tid, false);
#else
#if !MOE_NOGBAR
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
  }
#endif
#if MOE_WPDRY
}
#endif
// final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS
// item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row, pass 2 re-reads
// the rows
{
  static_assert(HD == NT * 8, "8 columns per thread");
  float* red = reinterpret_cast<float*>(xbuf);
  const int lane = tid & 31, warp = WARP_IDX(tid);
  (void)red;
  (void)warp;
  constexpr int FSG = HD / (NT * 2);
  static_assert(FSG == 4, "4 items per token (S.fw indexing)");
  for (int it = blockIdx.x; it < p.M * FSG; it += gridDim.x) {
    const int tk = it >> 2, col = (it & 3) * (NT * 2) + (tid & (NT - 1)) * 2;
    int qv[8];
    float sv[8], wv[8];
    float2 yv[8];
    const float* ssb = ss_cur();
    // (MOE_NOGBAR) lanes 0..7 of warp 0 wait until route sl's expert finished phase B (16 units x 4 warpgroups
    // released), the other warps at the CTA barrier: one poller per CTA keeps the polls of a line off the weight
    // stream; the dry run reads each flag once
    if (tid < 8 || tid == NT) {
      const int e = S.eid[tk * 8 + lane];
      if (e >= 0) {
        while (ld_acquire(flags_cur() + 544 + e) < 64 && tid < NT) __nanosleep(64);
      }
    }
    if (tid < NT) CTA_SYNC();
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      qv[sl] = S.pos[tk * 8 + sl];
      sv[sl] = 1.f;
      wv[sl] = 0.f;
      yv[sl] = make_float2(0.f, 0.f);
      if (qv[sl] >= 0) {
        sv[sl] = __ldcg(ssb + qv[sl]);
        yv[sl] = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)qv[sl] * HD + col));
        wv[sl] = it == (int)blockIdx.x ? S.fw[sl] : __ldg(p.topk_w + tk * 8 + sl);
      }
    }
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
        const float r = wv[sl] * rsqrtf(sv[sl] * (1.f / HD) + 1e-8f);
        a0 += r * yv[sl].x;
        a1 += r * yv[sl].y;
      }
    __nv_bfloat162 o = __floats2bfloat162_rn(a0, a1);
    if (tid < NT) *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = o;
  }
}
#elif OKC_FINCOL
#if MOE_SSDCOLS == 4
  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
  if (hasp) {
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#if MOE_SSDET
#pragma unroll
    for (int s = 0; s < 8; ++s)
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    ssd_sum(p, S.ssd, qvp, ssv);
#else
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col))
                          : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#endif
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x;
        acc.y += r * yv[s].y;
        acc.z += r * yv[s].z;
        acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#if MOE_SSDET
    int qv[8];
    float ssv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) qv[s] = S.pos[tk * 8 + s];
    CTA_SYNC();
    ssd_sum(p, S.ssd, qv, ssv);
#endif
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
#if MOE_SSDET
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
#else
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
#endif
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x;
        acc.y += r * v.y;
        acc.z += r * v.z;
        acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  static_assert(MOE_SSDCOLS == 2 || MOE_SSDCOLS == 8, "final width is 2, 4 or 8");
  static_assert(HD % (NT * MOE_SSDCOLS) == 0, "whole row covered without tail");
  using FVec = float2;
  constexpr int FVEC = MOE_SSDCOLS == 8 ? 2 : 1;
  constexpr int FSEG = HD / (NT * MOE_SSDCOLS);
  int it0 = blockIdx.x;
  if (hasp) {
    const int tk = tkp;
    const int col = (itp % FSEG) * (NT * MOE_SSDCOLS) + tid * MOE_SSDCOLS;
    float ssv[8];
    FVec yv[8][FVEC];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
      for (int g = 0; g < FVEC; ++g)
        yv[s][g] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const FVec*>(p.ybuf + (size_t)qvp[s] * HD + col) + g) : FVec{};
    }
    ssd_sum(p, S.ssd, qvp, ssv);
    FVec acc[FVEC] = {};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * ssv[s];
#pragma unroll
        for (int g = 0; g < FVEC; ++g) {
          acc[g].x += r * yv[s][g].x;
          acc[g].y += r * yv[s][g].y;
        }
      }
    }

    const __nv_bfloat162 o = __floats2bfloat162_rn(acc[0].x, acc[0].y);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = o;
  }
  it0 += gridDim.x;
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * MOE_SSDCOLS) + tid * MOE_SSDCOLS;
    int qv[8];
    float ssv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) qv[s] = S.pos[tk * 8 + s];
    CTA_SYNC();
    ssd_sum(p, S.ssd, qv, ssv);
    FVec acc[FVEC] = {};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * ssv[s];
        FVec v[FVEC];
#pragma unroll
        for (int g = 0; g < FVEC; ++g) v[g] = __ldcg(reinterpret_cast<const FVec*>(p.ybuf + (size_t)q * HD + col) + g);
#pragma unroll
        for (int g = 0; g < FVEC; ++g) {
          acc[g].x += r * v[g].x;
          acc[g].y += r * v[g].y;
        }
      }
    }

    const __nv_bfloat162 o = __floats2bfloat162_rn(acc[0].x, acc[0].y);
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = o;
  }
#endif
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x;
          acc[4 * i + 1] += r * v.y;
          acc[4 * i + 2] += r * v.z;
          acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0];
    dst[1] = o[1];
  }
#endif
#endif
    // nothing to reset at exit: the flags were zeroed after the barrier (MOE_NOGBAR: double buffered), ss is double
    // buffered
  }
#if MOE_ENTRY

template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  moe_main<BIG, false>(p, nullptr, 0);
}

// The routed entry (M <= 8): moe_fused's work, run by threads 0 .. NTL - 1 of every CTA of a caller's persistent grid
// (one CTA per SM) once p's inputs (x, topk ids and weights) are written and released: *ready - want >= 0
__device__ __forceinline__ void moe_skinny_entry(const Params& p, const int* ready, int want) {
  moe_main<false, true>(p, ready, want);
}
#endif

}

// ==== 11. host: launch configuration and okc_run ====
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
#if MOE_ENTRY
  size_t base = MOE_SOFF + ((sizeof(okc::Smem) + 127) / 128) * 128;
#else
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#endif
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
#if MOE_JSB
  xa += 2 * (size_t)okc::JSB_XS;
#endif
#if MOE_G2
  xa += (size_t)okc::G2_XS;
#endif
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

// prepare's launch setup on the current device: the dynamic shared memory limit of both kernel instances, then their
// occupancy (>= 1)
int64_t okc_configure() {
  const int sm = (int)okc_smem_bytes();
  TORCH_CHECK(
      cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess &&
          cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess,
      "moe: cudaFuncSetAttribute (dynamic shared memory) failed");
  int b0 = 0, b1 = 0;
  TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, okc::moe_fused<false>, okc::NTL, sm) == cudaSuccess &&
                  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, okc::moe_fused<true>, okc::NTL, sm) == cudaSuccess,
              "moe: occupancy query failed");
#if MOE_EXACT1
  TORCH_CHECK(
      cudaFuncSetAttribute(okc::moe_fused<false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess,
      "moe: exact M=1 dynamic shared memory setup failed");
  int bExact = 0;
  TORCH_CHECK(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bExact, okc::moe_fused<false, 1>, okc::NTL, sm) == cudaSuccess,
      "moe: exact M=1 occupancy query failed");
  b0 = b0 < bExact ? b0 : bExact;
#endif
  return b0 < b1 ? b0 : b1;
}

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr();
  p.sA = (const uint4*)w[1].data_ptr();
  p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr();
  p.sB = (const uint4*)w[4].data_ptr();
  p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr();
  p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr();
  p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr();
  p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) {
    p.wAn = (const unsigned char*)w[12].data_ptr();
    p.wBn = (const unsigned char*)w[13].data_ptr();
  } else {
    p.wAn = p.wAf;
    p.wBn = p.wBf;
  }
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
#if MOE_SCZ
  TORCH_CHECK(w.size() > 15, "MOE_SCZ needs the scale-coded copies (w[14], w[15])");
  p.wAs = (const unsigned char*)w[14].data_ptr();
  p.wBs = (const unsigned char*)w[15].data_ptr();
#else
  p.wAs = (const unsigned char*)w[12].data_ptr();
  p.wBs = (const unsigned char*)w[13].data_ptr();
#endif
#else
  p.wAs = nullptr;
  p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.topk_ids = (const int*)ids.data_ptr();
  p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0);
  p.lo = (int)lo;
  p.nloc = (int)nloc;
#if OKC_WGS
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(),
              "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib;
  p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs =
      reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) +
      2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = nullptr;
  size_t sm = okc_smem_bytes();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
#if MOE_EXACT1
  if (p.M == 1) {
    okc::moe_fused<false, 1><<<(int)grid, okc::NTL, sm, st>>>(p);
    return;
  }
#endif
  if (p.M >= OKC_BIGM)
    okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else
    okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
}
"""

moe_HIDDEN = 4096  # d_hidden = d_expert (the CUDA has its own copies: HD / ID)
moe_TOP_K = 8
moe_LOCAL_EXPERTS = 32  # the kernels hold at most 32 local experts (32-bit expert masks, lane = job)
# (m range, layer): every token count from 1 (a range rule: run picks the build by M from VARIANTS); d_hidden = d_expert
# = 4096, top-8 of 256 experts with 32 local (ep8), NVFP4 weights
moe_SHAPES = {((1, None), "moe")}
moe_DETERMINISTIC = False  # float atomics: d32 sums squares / partials with red.add in arrival order; the skinny builds
# (MOE_SSDET) and vb2 are bitwise

moe_CHUNK_TOKENS = 384  # run's slices; the scratch is sized for this bound
moe_EMAX = moe_CHUNK_TOKENS * moe_TOP_K
moe_WGS_SLOTS, moe_WGS_FIXW = 160, 4096  # mirrors of the CUDA's stream-K fix-up area
moe_WGS_FIXF = 2 * moe_WGS_SLOTS * 4 * moe_WGS_FIXW + 2 * moe_WGS_SLOTS * 4 + 136 * 16
moe_WGS_XROWS = moe_EMAX + 8 * (32 + moe_EMAX // 32 + 8)

# ------------------------------------------------------------------ builds: each row's -D flags (OKC_*: the knobs of
# the inherited source, MOE_*: this module's features; each documented at its default in moe.cu sections 1 and 2)
moe_ALL = ("-DOKC_NSF=3",)  # every build: a 3-slot fat ring
moe_NS3 = ("-DOKC_NS=3",)  # a 3-slot skinny ring
moe_PRMT = ("-DOKC_PRMTSC=1",)  # the PRMT + IMAD scale decode (exact for scale bytes 0x08..0x7E)
# The skinny builds' common knobs: jobs of <= 8 tokens and no fat path (OKC_TINY), 8 compute warps, the helper-warp
# ring (OKC_WS), the final item's inputs loaded before the barrier (OKC_FINPF).
moe_SKINNY = (
    "-DOKC_NW=8",
    "-DOKC_TINY=1",
    "-DOKC_UWARP=0",
    "-DOKC_WS=1",
    "-DOKC_WSB=1",
    "-DOKC_WSBL=2",
    "-DOKC_FINPF=1",
)
# tiny (M 1-4): 2 units issued before routing, no L2 hints, the last 2 phase-B epilogues in the compute warps
moe_TINY = moe_SKINNY + ("-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_WSBLK=2")
# tiny2 (M 5-8): no phase-B prefetch in phase A's ring, a shorter helper-warp tail (1 epilogue in the compute warps)
moe_TINY2 = moe_SKINNY + ("-DOKC_FAST1=2", "-DOKC_CPF=0", "-DOKC_WSBLK=1")
# mid (M 9-16): experts of > 8 tokens split into 8-token jobs; 4 ring slots in the fat path's unused shared memory, all
# issued before routing (mid_lut's ring; mid's own is MID_ON's)
moe_MID = moe_SKINNY + (
    "-DOKC_SPLIT=1",
    "-DOKC_CPF=0",
    "-DOKC_WSBLK=2",
    "-DOKC_FAST1=4",
    "-DOKC_NS=4",
    "-DMOE_SCPAIR=1",
    "-DMOE_EARLYRF=1",
)
moe_WGS = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_WGS=1")  # RS-wgmma, 16 warps (PRMT decode only)
# mma_lut (M >= 17 without the PRMT decode): mma.sync with fat jobs; no phase-B prefetch, 7 dynamic tail units per CTA,
# 2 early units, fat-unit costs 35 / 36 from OKC_BIGM tokens, one token per CTA in the final pass (values inherited)
moe_MMA = (
    "-DOKC_CPF=0",
    "-DOKC_CPFF=0",
    "-DOKC_DYNK=7",
    "-DOKC_EARLYN=2",
    "-DOKC_FCOSTB=35",
    "-DOKC_FCOSTBB=36",
    "-DOKC_FINCOL=0",
)
# d32's features (M 17-63: at most 32 jobs, one per local expert): no grid barrier (the final pass waits per expert),
# K-permuted weights with 5-bit scale codes (KPERM, SCZ), its own phase-A cost row (CTAB), a fix-up warp (FXW, FXWU)
moe_D32 = (
    "-DMOE_S0WAIT=1",
    "-DMOE_EPISS=1",
    "-DMOE_WPDRY=1",
    "-DMOE_BFIN=1",
    "-DMOE_NOGBAR=1",
    "-DMOE_KPERM=1",
    "-DMOE_GENWARP=1",
    "-DMOE_WRANGES=1",
    "-DMOE_GBALLOT=1",
    "-DMOE_GS=1",
    "-DMOE_ADISP=1",
    "-DMOE_BPRE=1",
    "-DMOE_SCZ=1",
    "-DMOE_NOPF=1",
    "-DMOE_FULL1=1",
    "-DMOE_XROT=1",
    "-DMOE_CTAB=1",
    "-DMOE_SCZR=1",
    "-DMOE_FXW=1",
    "-DMOE_FXWU=1",
    "-DMOE_SLIM=1",
)
# vb2's features (M >= 64): a warm warp and one batched final pass (WARMEND, YBP, FINR), K-permuted weights (KPERM),
# x gathered by token owner (GTOK), its own cost rows (VROW)
moe_VB2 = (
    "-DMOE_WARMEND=1",
    "-DMOE_YBP=1",
    "-DMOE_GENLATE=1",
    "-DMOE_KPERM=1",
    "-DMOE_KPERM_XLOAD=1",
    "-DMOE_XBP=1",
    "-DMOE_RELW=1",
    "-DMOE_GS=1",
    "-DMOE_EBAR=1",
    "-DMOE_EPIF=1",
    "-DMOE_BFIN=1",
    "-DMOE_BPRE=1",
    "-DMOE_NOPF=1",
    "-DMOE_BOOK=1",
    "-DMOE_FULL1=1",
    "-DMOE_FINW=1",
    "-DMOE_FINSS=1",
    "-DMOE_FINSM=1",
    "-DMOE_GTOK=1",
    "-DMOE_GREL=1",
    "-DMOE_WEARLY=1",
    "-DMOE_WRG=1",
    "-DMOE_RTE=1",
    "-DMOE_FINR=1",
    "-DMOE_VROW=1",
    "-DMOE_VSLIM=1",
)
# every skinny build's features: the helper's unit indices by shifts (HSLIM), sums of squares in fixed slots summed in
# one order (SSDET: bitwise replays)
moe_SKINNY_ON = ("-DMOE_HSLIM=1", "-DMOE_SSDET=1")
# tiny's: a compile-time M = 1 path, the strided ring with a stager warp (JSB), the route weights loaded early
moe_TINY_ON = moe_SKINNY_ON + (
    "-DMOE_EXACT1=1",
    "-DMOE_JSB=1",
    "-DMOE_FWEARLY=1",
    "-DMOE_HGS=1",
    "-DMOE_SACQ=1",
    "-DMOE_SLIM=1",
)
# tiny2's: the early / late job groups with a refill warp (G2, RWARP), the final pass 2 columns per thread
moe_TINY2_ON = moe_SKINNY_ON + (
    "-DMOE_SSDFACTOR=1",
    "-DMOE_SSDCOLS=2",
    "-DMOE_RWARP=1",
    "-DMOE_G2=1",
    "-DMOE_SLIM=1",
)
# mid's: a refill warp (MOE_RWARP) replaces EARLYRF, 3 slots instead of MID's 4 (mid_lut keeps MID's)
moe_MID_ON = (
    "-DMOE_RWARP=1",
    "-DMOE_EARLYRF=0",
    "-DOKC_NS=3",
    "-DOKC_FAST1=3",
    "-DMOE_G2=1",
    "-DMOE_G2BULK=1",
    "-DMOE_SLIM=1",
)
# The size-band dispatch, tuned on H200: rows (m_lo, m_hi (None: open), build, -D flags) for the PRMT scale decode;
# `run` picks the row holding M. Boundaries: 4 | 5 the route weights tiny keeps in shared memory (M <= 4,
# MOE_FWEARLY); 8 | 9 SK_T, the 8 tokens of a skinny job (up to 8 no expert splits); 16 | 17 mid's split arithmetic
# (MOE_CSPLIT: <= 48 jobs); 63 | 64 d32's one job per local expert (<= 32 jobs, lane = job). Each scored load lies in
# the band of the build tuned for it (tiny at M = 1, tiny2 at 8, mid at 16, d32 at 32, vb2 at 128 and 256). To
# re-tune, time the neighbouring builds paired in one job at each M across a boundary (a bands sweep). M above
# CHUNK_TOKENS runs in CHUNK_TOKENS-token slices (the scratch bound); a scale byte outside the PRMT decode's exact
# range selects VARIANTS_LUT.
moe_VARIANTS = (
    (1, 4, "tiny", moe_TINY + moe_NS3 + moe_PRMT + moe_TINY_ON),
    (5, 8, "tiny2", moe_TINY2 + moe_NS3 + moe_PRMT + moe_TINY2_ON),
    (9, 16, "mid", moe_MID + moe_PRMT + ("-DMOE_CSPLIT=1",) + moe_SKINNY_ON + moe_MID_ON),
    (17, 63, "d32", moe_WGS + moe_NS3 + moe_PRMT + moe_D32),
    (64, None, "vb2", moe_WGS + moe_NS3 + moe_PRMT + moe_VB2),
)
# the LUT scale decode (some local scale byte outside 0x08..0x7E): mma.sync builds only
moe_VARIANTS_LUT = (
    (1, 4, "tiny_lut", moe_TINY + moe_NS3),
    (5, 8, "tiny2_lut", moe_TINY2 + moe_NS3),
    (9, 16, "mid_lut", moe_MID),
    (17, None, "mma_lut", moe_MMA + moe_NS3),
)
moe_KPERM_BUILDS = {"d32", "vb2"}  # builds that read the K-permuted WGS copies (w[12], w[13])
moe_SCZ_BASE = 0x60  # MOE_SCZ: a block-scale byte 0x60 + o (o = 0..30) is stored as o in 5 bits; 31 escapes the record

moe_CPP = (
    "#include <torch/extension.h>\n"
    "void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, "
    "torch::Tensor x, torch::Tensor ids,\n"
    "             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);\n"
    "int64_t okc_configure();\n"
)
moe_FUNCTIONS = ["okc_run", "okc_configure"]


def moe__pdl_flags(pdl):
    if pdl:
        raise ValueError("moe: this file carries no PDL form")
    return ()


def moe__pdl_defines(variant, defines):
    """A build's -D flags in its PDL form (a layer's): VARIANTS' flags minus LAYER_OFF's, plus LAYER_ON's."""
    raise ValueError("moe: this file carries no PDL form")


def moe_extension(name, defines, *, pdl=False):
    """One build of moe.cu (compile only) under `moe_<name>_<hash>`: every build's ALL flags + `defines`."""
    extra = tuple(defines) + moe_ALL + moe__pdl_flags(pdl)
    return build(f"moe_{name}", moe_CPP, moe_CUDA, moe_FUNCTIONS, extra=extra, torch_headers=True)


def moe_build_defines(variant, pdl=False):
    """A VARIANTS / VARIANTS_LUT row's -D flags in its form (standalone, or a layer's PDL form: LAYER_OFF)."""
    rows = {r[2]: r[3] for r in moe_VARIANTS + moe_VARIANTS_LUT}
    if variant not in rows:
        raise ValueError(f"moe: no build {variant!r} (VARIANTS / VARIANTS_LUT: {sorted(rows)})")
    return moe__pdl_defines(variant, rows[variant]) if pdl else rows[variant]


def moe_build(*, variant, pdl=False):
    """The extension of one VARIANTS / VARIANTS_LUT row by name. pdl: the launch allows programmatic stream
    serialization (the kernel's griddepcontrol.wait precedes every read of its inputs; its device code is the same)."""
    defines = moe_build_defines(variant, pdl)
    return moe_extension(variant, defines, pdl=pdl)


# ------------------------------------------------------------------ packing (lossless repacks of the judge's tensors)
moe__REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]  # register R of a lane's k-step word: rows g + 8 h, k = base + 4 s + j0


def moe__stored_pos():
    """(register, upper half, code bit) -> bit of the packed word (DQ7 layout: the kernel's dq4 reads register R from
    source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 except the e1 bits
    (rotl 14))."""
    pos = {}
    for R in range(4):
        for up in range(2):
            for b, o in {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}.items():
                pos[(R, up, b)] = (o + (0, 28, 22, 18 if b == 2 else 26)[R]) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


moe__POS = moe__stored_pos()


def moe__split_nibbles(codes, rows):
    c = codes.index_select(0, rows)
    return torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1), c.shape[0]


def moe__scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << moe__POS[(reg, up, b)]
    return word


def moe__pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert) in row order `rows` -> int32 words [rb][w][c][g][t][s] (mma.sync order)."""
    nib, R = moe__split_nibbles(codes, rows)
    n = nib.view(R // 16, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb w c g t s h j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(moe__REG_HJ):
        for up in range(2):
            word = moe__scatter_code_bits(word, n[..., h, j0 + up], Rg, up)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)


def moe__pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    return s.view(s.shape[0] // 16, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).contiguous().view(-1)


def moe__fat_order(codes, scales):
    """-> [256-row unit][16 k-stages][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = (
        codes.view(nub, 16, 8, 2, 4, 32, 4)
        .permute(0, 2, 3, 1, 4, 5, 6)
        .contiguous()
        .view(torch.uint8)
        .view(nub, 16, 32768)
    )
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def moe__unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes, then its 4 KB of scales (one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    return (
        torch.cat([codes.contiguous().view(torch.uint8).view(nblk, 32768), scales.contiguous().view(nblk, 4096)], dim=1)
        .contiguous()
        .view(-1)
    )


def moe__pack_codes_nat(codes, rows):
    """Like _pack_codes with the natural mma k order inside each 16-k step: word (rb, w, c, g, t, s) holds
    k = 64 c + 16 s + 8 q + 2 t + e of rows g (h = 0) / g + 8 (h = 1)."""
    nib, R = moe__split_nibbles(codes, rows)
    n = (
        nib.view(R // 16, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    )  # rb w c g t s h q e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = moe__scatter_code_bits(word, n[..., h, q, up], Rg, up)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)


def moe__wgs_kperm_copy(codes, sf, rows):
    """The WGS copy of K-permuted codes: [256-row unit][stage (16)][warpgroup q (4)][9216 B]; warpgroup q owns rows
    64 q .. 64 q + 63; codes [grp (4)][warp (4)][lane (32)][4 words] (word (grp, j) = k16 step 16 st + 4 grp + j), then
    scales [warp][g][t][j][h] (lane (warp, 4 g + t) loads its 8 bytes of a stage: scale groups 4 t + j, rows g,
    g + 8)."""
    wn = moe__pack_codes_nat(kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)  # rb16, k16 step, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows).view(nub, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, t, j
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).reshape(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def moe__rotl32(v, s):
    return ((v << s) | (v >> (32 - s))) & 0xFFFFFFFF


def moe__scz_offsets(word, byte, rotated=False):
    """MOE_SCZ's decode, bit for bit: (word, byte) int64 -> the offsets [..., pair j (4), row g / g + 8 (2)] (pair j's
    offsets land at bits 4-8 / 20-24). rotated (MOE_SCZR, the form moe.cu reads): j = 0 the word, 1 rotr 5, 2 rotl 6,
    3 the byte's nibbles << 4 / << 20 with word bits 3 / 19; else j = 0 word rotr 5, 1 rotr 10, 2 rotl 1, 3 the byte's
    nibbles with word bits 8 / 24."""
    if rotated:
        p = (
            torch.stack(
                (
                    word,
                    moe__rotl32(word, 27),
                    moe__rotl32(word, 6),
                    ((byte * 0x10010) & 0x00F000F0) | ((word << 5) & 0x01000100),
                ),
                -1,
            )
            & 0x01F001F0
        )
    else:
        p = (
            torch.stack(
                (
                    moe__rotl32(word, 27),
                    moe__rotl32(word, 22),
                    (word << 1) & 0xFFFFFFFF,
                    ((byte * 0x10010) & 0x00F000F0) | (word & 0x01000100),
                ),
                -1,
            )
            & 0x01F001F0
        )
    return torch.stack(((p >> 4) & 31, (p >> 20) & 31), -1)


def moe__wgs_scz_copy(kp, rotated=False):
    """MOE_SCZ's copy of a KPERM copy kp (w[12] / w[13] bytes): per (unit, stage, warpgroup) piece 8 KB codes as given,
    then 128 offset words, then 128 offset bytes (lane = warp x 32 + 4 g + t); a lane's 8 scale bytes [j][h] are
    offsets from SCZ_BASE (5 bits each) or, if any is outside SCZ_BASE..0x7E, all 31 (moe.cu reads that record's raw
    bytes from kp). Decoded back and compared with kp's bytes: raises on any difference."""
    pc = kp.view(-1, 9216)
    sc = pc[:, 8192:].reshape(-1, 128, 4, 2).to(torch.int64)
    o = sc - moe_SCZ_BASE
    esc = ((o < 0) | (o > 30)).flatten(2).any(-1)
    o = torch.where(esc[..., None, None], 31, o)
    word = (
        moe__rotl32(o[..., 0, 0], 9)
        | moe__rotl32(o[..., 0, 1], 25)
        | moe__rotl32(o[..., 1, 0], 14)
        | moe__rotl32(o[..., 1, 1], 30)
        | (o[..., 2, 0] << 3)
        | (o[..., 2, 1] << 19)
        | ((o[..., 3, 0] >> 4) << 8)
        | ((o[..., 3, 1] >> 4) << 24)
    )
    byte = (o[..., 3, 0] & 15) | ((o[..., 3, 1] & 15) << 4)
    if rotated:
        word = moe__rotl32(word, 27)  # the same 40-bit record; its first full pair is then the direct OM mask
    dec = moe__scz_offsets(word, byte, rotated)
    kesc = dec[..., 0, 1] == 31  # the kernel's escape test (pair 0's upper offset)
    if not (torch.equal(kesc, esc) and torch.equal(torch.where(kesc[..., None, None], sc, dec + moe_SCZ_BASE), sc)):
        raise RuntimeError("moe: the MOE_SCZ scale code does not decode back to the block-scale bytes")
    w32 = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(torch.uint8).view(-1, 512)
    return torch.cat([pc[:, :8192], w32, byte.to(torch.uint8)], dim=1).contiguous().view(-1)


# moe.cu's decode of offset o: (o << 4) | 0x6200 per half = bf16 bits of (SCZ_BASE + o) x 2^64 as the PRMT decode
# forms them
assert all((o << 4) | 0x6200 == ((moe_SCZ_BASE + o) << 4) + 0x5C00 for o in range(31))


def moe__rows(dev):
    """rowsA: gate and up rows interleaved in 8-row groups (the mma row group); rowsB: down rows in order."""
    rb, g = torch.arange(moe_HIDDEN // 8, device=dev), torch.arange(8, device=dev)
    return (
        torch.stack((8 * rb[:, None] + g[None, :], moe_HIDDEN + 8 * rb[:, None] + g[None, :]), 1).reshape(-1),
        torch.arange(moe_HIDDEN, device=dev),
    )


def moe_scales_prmt_exact(weights, local_start, count):
    """True if every block-scale byte of the local experts is a positive normal e4m3 value (0x08..0x7E)."""
    for k in ("w13_sf", "w2_sf"):
        b = weights[k][local_start : local_start + count].contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def moe_pack(weights, local_start, count, *, kperm=True, scz=False, sczr=False):
    """The tensors every build reads, in the launcher's order: w[0..5] packed gate/up codes, scales, global scales,
    packed down codes, scales, global scales; w[6] the e4m3 -> bf16x2 LUT; w[7] post_norm_w (bf16 as given); w[8..9]
    fat order; w[10..11] unit order; with kperm, w[12..13] the K-permuted WGS copies (d32 and vb2: one copy); with
    scz (needs kperm), w[14..15] their MOE_SCZ copies (scale offsets)."""
    dev, lo, cnt = weights["w13"].device, local_start, count
    rowsA, rowsB = moe__rows(dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(moe__pack_codes(weights["w13"][e], rowsA))
        sA.append(moe__pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(moe__pack_codes(weights["w2"][e], rowsB))
        sB.append(moe__pack_scales(weights["w2_sf"][e], rowsB))
    lut = (
        torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0**64
    ).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF  # bf16x2(value * 2^64)
    w = [
        torch.cat(wA),
        torch.cat(sA),
        weights["w13_gs"][lo : lo + cnt].contiguous(),
        torch.cat(wB),
        torch.cat(sB),
        weights["w2_gs"][lo : lo + cnt].contiguous(),
        (lut | (lut << 16)).to(torch.int32).contiguous(),
        weights["post_norm_w"].contiguous(),
        torch.cat([moe__fat_order(a, b) for a, b in zip(wA, sA)]),
        torch.cat([moe__fat_order(a, b) for a, b in zip(wB, sB)]),
        torch.cat([moe__unit_order(a, b) for a, b in zip(wA, sA)]),
        torch.cat([moe__unit_order(a, b) for a, b in zip(wB, sB)]),
    ]
    if kperm:
        experts = range(lo, lo + cnt)
        w.append(torch.cat([moe__wgs_kperm_copy(weights["w13"][e], weights["w13_sf"][e], rowsA) for e in experts]))
        w.append(torch.cat([moe__wgs_kperm_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in experts]))
    if scz:
        w += [moe__wgs_scz_copy(w[12], sczr), moe__wgs_scz_copy(w[13], sczr)]
    return {"w": w}


def moe__scratch(dev):
    """Persistent scratch, sized for CHUNK_TOKENS (the launcher indexes it): [0] int32: 8 counters + 1024 doneA /
    xready slots + the second ss copy; [1] fp32: ss + ybuf (EMAX x HIDDEN) + the WGS stream-K fix-ups (and d32's
    flags); [2] bf16: inter + WGS xA / xB. Zeroed once: the kernels re-zero what they need between launches."""
    return [
        torch.zeros(8 + 1024 + moe_EMAX, dtype=torch.int32, device=dev),
        torch.zeros(moe_EMAX + moe_EMAX * moe_HIDDEN + moe_WGS_FIXF, dtype=torch.float32, device=dev),
        torch.zeros((moe_EMAX + 2 * moe_WGS_XROWS) * moe_HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


# ------------------------------------------------------------------ setup and launch
def moe_variant_of(variants, m):
    """The build name of the row holding m."""
    for lo, hi, name, _ in variants:
        if lo <= m and (hi is None or m <= hi):
            return name
    raise ValueError(f"moe: M = {m} is outside SHAPES")




def moe_prepare(weights, local_start, count, *, pdl=False):
    """Build the variants this weight set selects (concurrently), pack, configure the launches (shared memory,
    occupancy), allocate the persistent scratch, verify (one launch of every build)."""
    w13 = weights["w13"]
    if (
        count != moe_LOCAL_EXPERTS
        or local_start < 0
        or local_start + count > w13.shape[0]
        or tuple(w13.shape[1:]) != (2 * moe_HIDDEN, moe_HIDDEN // 2)
        or tuple(weights["w2"].shape[1:]) != (moe_HIDDEN, moe_HIDDEN // 2)
        or weights["post_norm_w"].dtype != torch.bfloat16
        or weights["w13_gs"].dtype != torch.float32
        or weights["w2_gs"].dtype != torch.float32
        or not w13.is_cuda
    ):
        raise ValueError(
            "moe: needs CUDA NVFP4 experts [n, 8192, 2048] / [n, 4096, 2048], fp32 global scales, bf16 "
            f"post_norm_w and {moe_LOCAL_EXPERTS} local experts (SHAPES)"
        )
    dev = w13.device
    prmt = moe_scales_prmt_exact(weights, local_start, count)
    variants = moe_VARIANTS if prmt else moe_VARIANTS_LUT
    names = [r[2] for r in variants]
    with torch.cuda.device(dev):
        exts = build_all([lambda v=v: moe_build(pdl=pdl, variant=v) for v in names])
        grid = torch.cuda.get_device_properties(dev).multi_processor_count
        if "d32" in names and not 64 <= grid < moe_WGS_SLOTS:
            raise RuntimeError(f"moe d32: needs 64 <= SMs < {moe_WGS_SLOTS} (its flags sit in the last fix-up slot)")
        if "vb2" in names and -(-moe_CHUNK_TOKENS // grid) > 3:
            raise RuntimeError(
                "moe vb2: its final pass holds 3 tokens per CTA (needs ceil(CHUNK_TOKENS / SMs) <= 3)"
            )
        for v, ext in zip(names, exts):
            if ext.okc_configure() < 1:
                raise RuntimeError(
                    f"moe {v}: one CTA per SM does not fit (the persistent grid needs every CTA resident)"
                )
        scz = any("-DMOE_SCZ=1" in moe_build_defines(v, pdl) for v in names)  # (a layer's form may leave it off)
        sczr = any("-DMOE_SCZR=1" in moe_build_defines(v, pdl) for v in names)
        state = moe_pack(weights, local_start, count, kperm=bool(moe_KPERM_BUILDS & set(names)), scz=scz, sczr=sczr)
        state.update(
            ext=dict(zip(names, exts)),
            variants=variants,
            lo=local_start,
            cnt=count,
            grid=grid,
            scratch=moe__scratch(dev),
        )
        moe_verify(state, weights)
        torch.cuda.synchronize(dev)
    return state


def moe_run(state, x, ids, wts, out):
    """out[M, 4096] bf16 for x bf16 [M, 4096], ids int32 [M, 8] (global expert ids; 16-byte aligned, contiguous),
    wts fp32 [M, 8], on the current stream; the build by M (state's table), in CHUNK_TOKENS slices."""
    M = x.shape[0]
    if (
        x.dtype != torch.bfloat16
        or tuple(x.shape[1:]) != (moe_HIDDEN,)
        or not x.is_contiguous()
        or ids.dtype != torch.int32
        or tuple(ids.shape) != (M, moe_TOP_K)
        or not ids.is_contiguous()
        or ids.data_ptr() & 15
        or wts.dtype != torch.float32
        or tuple(wts.shape) != (M, moe_TOP_K)
        or not wts.is_contiguous()
        or out.dtype != torch.bfloat16
        or tuple(out.shape) != (M, moe_HIDDEN)
        or not out.is_contiguous()
    ):
        raise ValueError(
            "moe.run: x / out bf16 [M, 4096], ids int32 [M, 8] (16 B aligned), wts fp32 [M, 8], contiguous"
        )
    name = moe_variant_of(state["variants"], M)
    ext = state["ext"][name]
    for m0 in range(0, M, moe_CHUNK_TOKENS):
        m1 = min(M, m0 + moe_CHUNK_TOKENS)
        ext.okc_run(
            state["w"],
            state["scratch"],
            x[m0:m1],
            ids[m0:m1],
            wts[m0:m1],
            out[m0:m1],
            state["lo"],
            state["cnt"],
            state["grid"],
        )
    return out


def moe__reference(weights, x, ids, wts, lo, cnt):
    """FP32 reference from the original weights (muse_kernels.formats.nvfp4.dequantize), one expert at a time."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    xf, w1 = x.float(), 1.0 + weights["post_norm_w"].float()
    for e in torch.unique(ids).tolist():
        if not lo <= e < lo + cnt:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = xf[tok] @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        y = (
            (torch.nn.functional.silu(h[:, :moe_HIDDEN]) * h[:, moe_HIDDEN:])
            @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
            * w1
        )
        out.index_add_(0, tok, y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8) * wts[tok, slot].unsqueeze(1))
    return out


def moe_verify(state, weights, rel_l2=1e-2):
    """Every build of the state, launched once on seeded inputs (M = its row's lower bound, and a 2-slice M for the
    open row), against an FP32 reference from the original weights: rel L2 <= rel_l2 (2/3 of the judge's 1.5e-2)
    over the output and <= 5 x rel_l2 per row (the judge's checks' shape). Raises on a miss."""
    dev, lo, cnt = state["w"][0].device, state["lo"], state["cnt"]
    g = torch.Generator(device=dev).manual_seed(1234)
    for m_lo, m_hi, name, _ in state["variants"]:
        for M in (m_lo,) + ((moe_CHUNK_TOKENS + 16,) if m_hi is None else ()):
            x = torch.randn((M, moe_HIDDEN), generator=g, device=dev).to(torch.bfloat16)
            bias = torch.zeros(weights["w13"].shape[0], device=dev)
            bias[lo : lo + cnt] = 0.75  # most routes local
            top = (torch.rand((M, bias.numel()), generator=g, device=dev) + bias).topk(moe_TOP_K, dim=-1)
            ids = top.indices.to(torch.int32).contiguous()
            wts = (top.values / top.values.sum(-1, keepdim=True)).float().contiguous()
            out = moe_run(state, x, ids, wts, torch.empty((M, moe_HIDDEN), dtype=torch.bfloat16, device=dev))
            ref = moe__reference(weights, x, ids, wts, lo, cnt)
            err = (out.float() - ref).norm() / ref.norm().clamp_min(1e-30)
            row = ((out.float() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30))[ref.norm(dim=-1) > 0]
            if not (err <= rel_l2 and (row.numel() == 0 or row.max() <= 5 * rel_l2)):
                raise RuntimeError(
                    f"moe {name} (M = {M}): rel L2 {float(err):.3g}, worst row "
                    f"{float(row.max()) if row.numel() else 0:.3g} (limit {rel_l2:g})"
                )


def moe_kernel_fn(data, state):
    """The judge adapter: a fresh out per call; run on the current stream."""
    cfg = data["config"]
    if cfg["local_start"] != state["lo"] or cfg["local_count"] != state["cnt"]:
        raise ValueError("moe: the call's local expert range differs from prepare's")
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    wts = data["topk_weights"].to(torch.float32).contiguous()
    return moe_run(state, x, ids, wts, torch.empty((x.shape[0], moe_HIDDEN), dtype=torch.bfloat16, device=x.device))


# ==== judge entry points ====
def prepare(weights):
    return moe_prepare(weights, 0, 32)


def kernel_fn(data, state):
    return moe_kernel_fn(data, state)
