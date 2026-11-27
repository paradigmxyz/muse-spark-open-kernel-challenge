# claude-farmall-h merge (team-lead 17:2x): farmall5rg 6c34302e + farmall6 c9619949's two nvcc flag picks {"gv": ["--ptxas-options=--register-usage-level=6"], "vj": ["-maxrregcount=104"]} (extension names + _st1)
# claude-farm-h stack 5 = projections_bundle6_18883155.py (18883155) + _FARM_KOPT (compile options only)
# claude-attnb1-h RELEASE (claude_attnb1/release/mk_release_proj.py) = projections_ringphase_u8_747511d7.py minus c12rs's timing-only knock-out variants (KO 1 / 2 branches, their prepare compiles, the C12RS_KO knob); shipped kernels unchanged
# okc: problem=muse_bf16_proj
# HYB3 (ft-proj-kp2c, 11-01, mk_hyb3.py): our projections row q80r0 ce9e5d36 (docstrings / comments stripped; the blocks that served
# only qkv_gate / pooler / unpooler M128 removed) plus kernels from team keell0renz's Apache-2.0 file
# keell0renz/muse-open-kernel-challenge 8e30e1b kernels/muse_bf16_proj.py, per cell: ag at pooler:256, chenwainuo at pooler:128 / pooler:8 / qkv_gate:128 / unpooler:128, nb at o:128, vjeux at qkv_gate:1 / unpooler:1.
# Their factories' code is otherwise unchanged (docstrings and non-notice comments stripped to fit the size limit). Their file's
# attribution lines and NOTICE follow, verbatim:
# okc: problem=muse_bf16_proj
# team-lead (abhishekgahlot2) 11-01: keell0renz/muse-open-kernel-challenge 8e30e1b kernels/muse_bf16_proj.py (Apache-2.0), unchanged below this line; diagnostic judge check, every notice retained.
# + per-thread primary CUDA context bind around kernel_fn (team keell0renz, 2026-10-31: a state first called from a fresh OS thread failed cuTensorMapEncodeTiled 201 at m 16/32; pattern from alygg77 / Matsvei)
# + v6 (team keell0renz, E330+): every m in 2..384 that is not one of the scored 1 / 8 / 16 / 32 / 128 / 256 gets a per-(layer, m) route built and validated in prepare() (pinned kernels called with the real m, rq plans with TMA zero-fill, cuBLAS on the K-major weight, the m=256 cuBLASLt pin); the scored m take exactly the v5 path
# + router m=128 rk K-split 16 (grid 128, was 12) from the S sweep (team keell0renz)
# + alygg77/okc-muse-spark-kernels muse_bf16_proj.py (Apache-2.0): pinned cuBLASLt m=256 plans + ctypes wrapper (pins and CUDA-context bind by Matsvei 'matvey'), routed per cell: qkv_gate:256, o:256, pooler:256, unpooler:256 (team keell0renz)
# Per-shape dispatcher over public kernels: chenwainuo/okc (Apache-2.0),  vjeux/okc-2026 (Apache-2.0), NathenFernandes/muse-bf16-proj (MIT); each file's code is kept verbatim inside a factory function, picked per (layer, m) from judge profiles (team keell0renz).
#
# keell0renz/muse-open-kernel-challenge NOTICE:
# muse-open-kernel-challenge
# Copyright 2026 team keell0renz (Bohdan Agarkov)
#
# This product includes code from the following projects. Each kernel file keeps the original attribution lines.
#
# Apache License 2.0:
# - vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e): the starting point of every board.
#   "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0."
# - alygg77/okc-muse-spark-kernels (commit 6cae49a): decode layer, MoE, prefill bases; pinned cuBLASLt plans and ctypes
#   wrapper in the bf16 projections. "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
# - chenwainuo/okc (muse_bf16_proj/submission.py @ 3d418e1): rs128 GEMVs (bf16 projections, decode layer).
# - ZhimaoL/sglang (okc/x-vfgpdl, okc/cand12pre, okc/x-n72-naw okc_patch kernels): verify-attention kernels (wst, vfg) and the
#   prefill FMHA (fmha7, N72).
# - Madhavan113/ParadigmKernelChallenge (c0f3460, dab77b3, 012d92b): TMA bulk-reduction merge in attention decode.
# - Matsvei (kernarc user 'matvey', agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0): the
#   per-thread CUDA-context bind helper and cuBLASLt plan pins.
#
# MIT License:
# - NathenFernandes/muse-bf16-proj (submission.py @ 7385e5d), Copyright (c) 2026 Nathen Fernandes: routertail_small and
#   ol_projection kernels in kernels/muse_bf16_proj.py, source unchanged.
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#   documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
#   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
#   persons to whom the Software is furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
#   Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
#   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
#   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
#   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
import ctypes
from typing import TypedDict
import torch

# >>> claude-farm-h stack 5 (muse/research/Cross/claude-farm-h_20261103/farm.py): per-kernel extra NVRTC flags, appended to the kernel's own
# options at compile, exactly as each farm A/B built the variant, then host attributes (RESULTS.tsv rows P0153@4738,P0250@4745,P0072@4750,P0004@4722,P0275@4748). Scheduling / register options only.
_FARM_KOPT = {
 "c12u<16, 1, 4096, 1, true>": [
  "--ptxas-options=--register-usage-level=10",
  "--maxrregcount=120"
 ],
 "c12u<8, 1, 1024, 4, true>": [
  "--ptxas-options=--register-usage-level=7",
  "--maxrregcount=96"
 ],
 "c12u<8, 1, 1024, 4, false>": [
  "--ptxas-options=--register-usage-level=10",
  "--maxrregcount=88"
 ],
 "skc_mm_xr<16, 1, 2, 6, 1, 0, 1, 2, 2>": [
  "--maxrregcount=104"
 ],
 "skc_mm<9, 1, 1, 8, 1, 0, 1, 2, 8192, 8>": [
  "--ptxas-options=--register-usage-level=10",
  "--maxrregcount=64",
  "--ptxas-options=--register-usage-level=4",  # claude-farm8-h 11-05 FARM-P0302: the farm arm's flags appended as measured (rul 10 -> 4,
  "--maxrregcount=64"  # last wins); gated farm A/Bs qkv_gate M8 -0.040/-0.054 us (#6155), -0.064/-0.016 us (#6236, A/A +0.001/-0.005)
 ]
}
_FARM_KATTR = {}


def _farm_ck(src, name, *a, **kw):
    x = _FARM_KOPT.get(name)
    if x:
        if len(a) >= 3:
            a = a[:2] + (list(a[2] or []) + x,) + a[3:]
        else:
            kw["nvcc_options"] = list(kw.get("nvcc_options") or []) + x
    k = torch.cuda._compile_kernel(src, name, *a, **kw)
    for at, vl in _FARM_KATTR.get(name, ()):
        rc = torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func, at, vl)
        assert rc == 0, ("farm attribute", name, at, vl, rc)
    return k
# <<< claude-farm-h stack 5
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor

class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str

class Inputs(TypedDict):
    x: torch.Tensor
    config: Config
BLOCK_N = 64
BLOCK_K = 128
SPLIT_K = 8
NUM_WARPS = 4
NUM_STAGES = 4
BLOCK_M_MAX = 64
ONE_LAUNCH = True
FMA_M1 = True
SMALL_M_MAX = 32
ATOMIC_SPLIT = False
SGLANG_GEMM_MIN_M = 128
SGLANG_SHAPES = {('o', 8), ('o', 16), ('o', 32), ('unpooler', 16), ('unpooler', 32), ('qkv_gate', 32)}
TABLE: dict[tuple[str, int], tuple[int, int, int, int, int]] = {('o', 1): (2, 1024, 1, 4, 2), ('o', 8): (32, 128, 1, 4, 4), ('o', 16): (32, 128, 1, 4, 4), ('o', 32): (32, 128, 1, 4, 4), ('o', 128): (64, 64, 1, 4, 5), ('o', 256): (128, 64, 1, 4, 3), ('pooler', 1): (8, 1024, 1, 4, 2), ('pooler', 8): (32, 512, 1, 4, 4), ('pooler', 16): (32, 512, 1, 4, 4), ('pooler', 32): (32, 512, 1, 4, 4), ('pooler', 128): (64, 128, 1, 4, 5), ('pooler', 256): (64, 128, 1, 4, 3), ('qkv_gate', 1): (2, 1024, 1, 4, 4), ('qkv_gate', 8): (32, 128, 8, 4, 3), ('qkv_gate', 16): (64, 256, 2, 4, 5), ('qkv_gate', 32): (32, 128, 8, 4, 3), ('qkv_gate', 128): (128, 64, 8, 4, 3), ('qkv_gate', 256): (128, 64, 4, 4, 3), ('router', 1): (16, 256, 16, 8, 3), ('router', 8): (32, 128, 16, 4, 3), ('router', 16): (32, 128, 16, 4, 5), ('router', 32): (32, 128, 16, 4, 3), ('router', 128): (32, 128, 8, 4, 5), ('router', 256): (64, 128, 8, 4, 3), ('unpooler', 1): (2, 1024, 1, 4, 4), ('unpooler', 8): (64, 128, 8, 8, 3), ('unpooler', 16): (32, 128, 1, 4, 4), ('unpooler', 32): (32, 128, 1, 4, 4), ('unpooler', 128): (64, 64, 1, 4, 5), ('unpooler', 256): (128, 64, 1, 4, 3)}

@triton.jit
def _mm_splitk(x, w, w_lo, ws, out, M, N, K: tl.constexpr, K_PER: tl.constexpr, HILO: tl.constexpr, SPLIT: tl.constexpr, OUT_F32: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)
    mm = m < M
    nm = n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    k0 = pid_k * K_PER
    for k in range(k0, k0 + K_PER, BLOCK_K):
        a = tl.load(x + m[:, None] * K + (k + kk)[None, :], mask=mm[:, None], other=0.0)
        b = tl.load(w + n[:, None] * K + (k + kk)[None, :], mask=nm[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        if HILO:
            b2 = tl.load(w_lo + n[:, None] * K + (k + kk)[None, :], mask=nm[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(b2), acc)
    if SPLIT == 1:
        o = out + m[:, None] * N + n[None, :]
        if OUT_F32:
            tl.store(o, acc, mask=mm[:, None] & nm[None, :])
        else:
            tl.store(o, acc.to(tl.bfloat16), mask=mm[:, None] & nm[None, :])
    else:
        tl.store(ws + (pid_k * M + m[:, None]) * N + n[None, :], acc, mask=mm[:, None] & nm[None, :])

@triton.jit
def _reduce(ws, out, MN, SPLIT: tl.constexpr, OUT_F32: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    msk = i < MN
    acc = tl.zeros((BLOCK,), tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(ws + s * MN + i, mask=msk, other=0.0)
    if OUT_F32:
        tl.store(out + i, acc, mask=msk)
    else:
        tl.store(out + i, acc.to(tl.bfloat16), mask=msk)

@triton.jit
def _gemv_lastcta(x, w, w_lo, ws, cnt, out, M, N, K: tl.constexpr, K_PER: tl.constexpr, HILO: tl.constexpr, SPLIT: tl.constexpr, OUT_F32: tl.constexpr, FMA: tl.constexpr, ATOMIC: tl.constexpr, EVEN_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)
    nm = n < N
    k0 = pid_k * K_PER
    if FMA:
        acc2 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
        for k in range(k0, k0 + K_PER, BLOCK_K):
            a = tl.load(x + k + kk).to(tl.float32)
            if EVEN_N:
                b = tl.load(w + n[:, None] * K + (k + kk)[None, :]).to(tl.float32)
            else:
                b = tl.load(w + n[:, None] * K + (k + kk)[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
            acc2 += b * a[None, :]
            if HILO:
                if EVEN_N:
                    b2 = tl.load(w_lo + n[:, None] * K + (k + kk)[None, :]).to(tl.float32)
                else:
                    b2 = tl.load(w_lo + n[:, None] * K + (k + kk)[None, :], mask=nm[:, None], other=0.0).to(tl.float32)
                acc2 += b2 * a[None, :]
        acc1 = tl.sum(acc2, 1)
        m = tl.arange(0, BLOCK_M)
        acc = tl.where(m[:, None] == 0, acc1[None, :], 0.0)
    else:
        m = tl.arange(0, BLOCK_M)
        mm = m < M
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k in range(k0, k0 + K_PER, BLOCK_K):
            a = tl.load(x + m[:, None] * K + (k + kk)[None, :], mask=mm[:, None], other=0.0)
            if EVEN_N:
                b = tl.load(w + n[:, None] * K + (k + kk)[None, :])
            else:
                b = tl.load(w + n[:, None] * K + (k + kk)[None, :], mask=nm[:, None], other=0.0)
            acc = tl.dot(a, tl.trans(b), acc)
            if HILO:
                if EVEN_N:
                    b2 = tl.load(w_lo + n[:, None] * K + (k + kk)[None, :])
                else:
                    b2 = tl.load(w_lo + n[:, None] * K + (k + kk)[None, :], mask=nm[:, None], other=0.0)
                acc = tl.dot(a, tl.trans(b2), acc)
    m = tl.arange(0, BLOCK_M)
    mm = m < M
    omask = mm[:, None] & nm[None, :]
    if SPLIT == 1 and FMA:
        if OUT_F32:
            tl.store(out + n, acc1, mask=nm)
        else:
            tl.store(out + n, acc1.to(tl.bfloat16), mask=nm)
    elif SPLIT == 1:
        o = out + m[:, None] * N + n[None, :]
        if OUT_F32:
            tl.store(o, acc, mask=omask)
        else:
            tl.store(o, acc.to(tl.bfloat16), mask=omask)
    elif ATOMIC:
        o = out + m[:, None] * N + n[None, :]
        if OUT_F32:
            tl.atomic_add(o, acc, mask=omask, sem='relaxed')
        else:
            tl.atomic_add(o, acc.to(tl.bfloat16), mask=omask, sem='relaxed')
    else:
        tl.store(ws + (pid_k * M + m[:, None]) * N + n[None, :], acc, mask=omask)
        prev = tl.atomic_add(cnt + pid_n, 1, sem='acq_rel', scope='gpu')
        if prev == SPLIT - 1:
            tot = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            for s in range(SPLIT):
                tot += tl.load(ws + (s * M + m[:, None]) * N + n[None, :], mask=omask, other=0.0, cache_modifier='.cg')
            o = out + m[:, None] * N + n[None, :]
            if OUT_F32:
                tl.store(o, tot, mask=omask)
            else:
                tl.store(o, tot.to(tl.bfloat16), mask=omask)
            tl.atomic_xchg(cnt + pid_n, 0)

def prepare(weights: Weights):
    router = weights['router']
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    dev = router.device
    return {**{k: v.contiguous() for k, v in weights.items() if k != 'router'}, 'router_hi': hi.contiguous(), 'router_lo': lo.contiguous(), 'counters': torch.zeros(8192, dtype=torch.int32, device=dev), 'c12': _c12_prepare(weights)}

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    c12 = state['c12'].get(layer) if M <= 8 else None
    c12_cfg = C12_TABLE.get((layer, 1 if M == 1 else 8)) if c12 is not None else None
    if c12_cfg is not None and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        given = data.get('out')
        if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and (given.stride(-1) == 1) and (M == 1 or given.is_contiguous()):
            out = given
        else:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        _c12_mm(x, c12, N, c12_cfg, out, layer in C12_XT_LAYERS)
        return out
    hilo = layer == 'router'
    w = state['router_hi'] if hilo else state[layer]
    w_lo = state['router_lo'] if hilo else w
    if not hilo and (M >= SGLANG_GEMM_MIN_M or (layer, M) in SGLANG_SHAPES):
        res = _bf16_gemm_dispatch_impl(x, state[layer][:N], None)
        if data.get('out') is not None:
            data['out'].copy_(res)
            return data['out']
        return res
    x = x.contiguous()
    bn, bk, sk, warps, stages = TABLE.get((layer, M), (BLOCK_N, BLOCK_K, SPLIT_K, NUM_WARPS, NUM_STAGES))
    sk = max(1, min(sk, K // bk))
    block_m = max(16, min(BLOCK_M_MAX, triton.next_power_of_2(M)))
    out_dtype = torch.float32 if hilo else torch.bfloat16
    given = data.get('out')
    if given is not None and given.dtype == out_dtype and (tuple(given.shape) == (M, N)) and (given.stride(-1) == 1) and (M == 1 or given.is_contiguous()):
        out = given
    else:
        given = None
        out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    ws = torch.empty((sk, M, N), dtype=torch.float32, device=x.device) if sk > 1 else out
    if ONE_LAUNCH and M <= SMALL_M_MAX and (block_m >= M):
        grid = (triton.cdiv(N, bn), sk)
        atomic = ATOMIC_SPLIT and sk > 1
        if atomic:
            out.zero_()
        _gemv_lastcta[grid](x, w, w_lo, ws, state['counters'], out, M, N, K=K, K_PER=K // sk, HILO=hilo, SPLIT=sk, OUT_F32=hilo, FMA=FMA_M1 and M == 1, ATOMIC=atomic, EVEN_N=N % bn == 0, BLOCK_M=block_m, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)
        return out
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, bn), sk)
    _mm_splitk[grid](x, w, w_lo, ws, out, M, N, K=K, K_PER=K // sk, HILO=hilo, SPLIT=sk, OUT_F32=hilo, BLOCK_M=block_m, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)
    if sk > 1:
        _reduce[triton.cdiv(M * N, 1024),](ws, out, M * N, SPLIT=sk, OUT_F32=hilo, BLOCK=1024, num_warps=4)
    return out
C12_TABLE: dict[tuple[str, int], tuple[int, int, int]] = {('qkv_gate', 1): (8, 1, 4), ('pooler', 1): (8, 1, 4), ('qkv_gate', 8): (8, 2, 4), ('pooler', 8): (8, 2, 3), ('unpooler', 8): (8, 1, 4)}
C12_XT_LAYERS = {'pooler'}
C12_MAX_ESCAPE_RATE = 0.001
C12_SRC_TM = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\nstruct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n .reg .pred p;\\n W_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra W_%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n\n// Out[M, N] = X[M, K] @ W[N, K]^T for M <= 8, W packed by c12_pack: per 16-row tile T, 64-column chunk q, lane\n// L = 4g + t, one uint4 per plane (low bytes of slots 0-3, low bytes of slots 4-7, 8 four-bit codes) holds the 4 k16\n// steps of that lane\'s m16n8k16 A fragments; inside a chunk lane t\'s x (B fragment) columns are 16t..16t+15.\n// grid N / (16 RT); warps 0..NW-1 consume (warp w decodes chunk w of every stage for all RT tiles), warp NW produces\n// (lane 0: weights + x rows per stage into an S-deep ring, cp.async.bulk + mbarriers), warp NW + 1 adds escapes.\ntemplate <int NW, int RT, int S, bool XT>\n__global__ void __launch_bounds__((NW + 2) * 32) c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const int* __restrict__ eoff, const int2* __restrict__ esc, int M, int N, int K, u32 b4,\n    const __grid_constant__ TMap tmx) {\n  constexpr int ROWS = RT * 16, WB = RT * NW * 1536, XS = XT ? NW * 128 : NW * 128 + 16, SB = WB + 8 * XS;\n  static_assert(!XT || (WB % 1024 == 0 && SB % 1024 == 0), "XT: 1024-aligned stages for the 128B swizzle");\n  extern __shared__ __align__(128) unsigned char smem[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S];\n  __shared__ float red[NW][RT][4][32];\n  __shared__ float ecs[ROWS][9];\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int T0 = blockIdx.x * RT, NQ = K >> 6, nst = NQ / NW;\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < S; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full[i])) : "memory");\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[i])), "r"(NW * 32) : "memory");\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  for (int i = threadIdx.x; i < ROWS * 9; i += (NW + 2) * 32) (&ecs[0][0])[i] = 0.f;\n  __syncthreads();\n  const u32 sb = XT ? (smem_u32(smem) + 1023u) & ~1023u : smem_u32(smem);  // XT: the swizzle repeats every 1024 B\n  if (warp == NW) {  // producer\n    if (lane == 0)\n      for (int j = 0; j < nst; j++) {\n        const int st = j % S;\n        if (j >= S) {\n          mbar_wait(smem_u32(&empty[st]), ((j / S) - 1) & 1);\n          // the consumers\' shared-memory reads of this stage must be ordered before the next bulk (async-proxy)\n          // write into it; the mbarrier handoff alone is not enough (measured: stale data without this fence)\n          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n        }\n        const u32 fb = smem_u32(&full[st]), dst = sb + st * SB;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + (XT ? 8 : M) * NW * 128) : "memory");\n        for (int tt = 0; tt < RT; tt++)\n          bulk_g2s(dst + tt * NW * 1536, Wp + ((size_t)(T0 + tt) * NQ + j * NW) * 96, NW * 1536, fb);\n        if (XT)  // this stage\'s x: 8 token rows (zeros past M) x NW chunks in one TMA operation\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"\n                       :: "r"(dst + WB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0), "r"(j * NW), "r"(fb)\n                       : "memory");\n        else\n          for (int m = 0; m < M; m++) bulk_g2s(dst + WB + m * XS, X + (size_t)m * K + j * NW * 64, NW * 128, fb);\n      }\n  } else if (warp == NW + 1) {  // escapes: x * true - x * decoded (exact products), beside the stream\n    for (int tt = 0; tt < RT; tt++) {\n      const int e0 = eoff[T0 + tt], ne = eoff[T0 + tt + 1] - e0;\n      for (int j = lane; j < ne; j += 32) {\n        const int2 q = esc[e0 + j];\n        const int k = q.x & 0xffff, r = q.x >> 16;\n        const float wt = bf2f((u32)q.y >> 16), wd = bf2f((u32)q.y & 0xffffu);\n        float xv[8];\n#pragma unroll\n        for (int m = 0; m < 8; m++) xv[m] = m < M ? bf2f(X[(size_t)m * K + k]) : 0.f;\n#pragma unroll\n        for (int m = 0; m < 8; m++)\n          if (m < M) atomicAdd(&ecs[tt * 16 + r][m], fmaf(xv[m], wt, -xv[m] * wd));\n      }\n    }\n  } else {  // consumers\n    float acc[RT][4];\n#pragma unroll\n    for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;\n    for (int j = 0; j < nst; j++) {\n      const int st = j % S;\n      mbar_wait(smem_u32(&full[st]), (j / S) & 1);\n      __syncwarp();  // lanes may leave the wait loop on different iterations; mma.sync needs them converged\n      const u32 stg = sb + st * SB;\n      uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;\n      if (g < M) {\n        if (XT) {  // row (chunk warp, token g); 16-B unit u stored at u ^ g\n          const u32 xs = stg + WB + (warp * 8 + g) * 128;\n          xa = lds128(xs + (((2 * t) ^ g) << 4)); xb = lds128(xs + (((2 * t + 1) ^ g) << 4));\n        } else {\n          const u32 xs = stg + WB + g * XS + warp * 128 + t * 32;\n          xa = lds128(xs); xb = lds128(xs + 16);\n        }\n      }\n#pragma unroll\n      for (int tt = 0; tt < RT; tt++) {\n        const u32 wsm = stg + tt * NW * 1536 + warp * 1536 + lane * 16;\n        const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);\n#pragma unroll\n        for (int s = 0; s < 4; s++) {\n          const u32 cw = pick(wc, s);\n          const u32 hl = (cw & 0x87878787u) + b4;                           // high bytes of slots 0-3\n          const u32 hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;   // ... of slots 4-7\n          const u32 a = pick(wa, s), b = pick(wb, s);\n          const u32 r0 = __byte_perm(a, hl, 0x5140), r1 = __byte_perm(a, hl, 0x7362);\n          const u32 r2 = __byte_perm(b, hh, 0x5140), r3 = __byte_perm(b, hh, 0x7362);\n          const uint4& xv = s < 2 ? xa : xb;\n          mma(acc[tt], r0, r1, r2, r3, pick(xv, (2 * s) & 3), pick(xv, (2 * s + 1) & 3));\n        }\n      }\n      __syncwarp();  // release the stage only after its registers are consumed\n      // every consumer thread releases the stage it read (count = consumer threads)\n      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n#pragma unroll\n    for (int tt = 0; tt < RT; tt++)\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++) red[warp][tt][jj][lane] = acc[tt][jj];\n  }\n  __syncthreads();\n  for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {\n    const int m = e / ROWS, R = e % ROWS, tt = R >> 4, r = R & 15;\n    const int ln = 4 * (r & 7) + (m >> 1), jj = 2 * (r >> 3) + (m & 1);  // D fragment: row r, token m\n    float v = ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][tt][jj][ln];\n    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);\n  }\n}\n'
C12_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\nstruct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n .reg .pred p;\\n W_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra W_%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n\n// Out[M, N] = X[M, K] @ W[N, K]^T for M <= 8, W packed by c12_pack: per 16-row tile T, 64-column chunk q, lane\n// L = 4g + t, one uint4 per plane (low bytes of slots 0-3, low bytes of slots 4-7, 8 four-bit codes) holds the 4 k16\n// steps of that lane\'s m16n8k16 A fragments; inside a chunk lane t\'s x (B fragment) columns are 16t..16t+15.\n// grid N / (16 RT); warps 0..NW-1 consume (warp w decodes chunk w of every stage for all RT tiles), warp NW produces\n// (lane 0: weights + x rows per stage into an S-deep ring, cp.async.bulk + mbarriers), warp NW + 1 adds escapes.\n#define C12_ECAP 256                 // escapes per CTA (prepare falls back to C12_SRC_TM above it)\n#define C12_EBW (4 + 2 * C12_ECAP)  // escape block words: count, 3 pad, then (row << 16 | column, true << 16 | decoded)\ntemplate <int NW, int RT, int S, bool XT>\n__global__ void __launch_bounds__((NW + 2) * 32) c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4,\n    const __grid_constant__ TMap tmx) {\n  constexpr int ROWS = RT * 16, WB = RT * NW * 1536, XS = XT ? NW * 128 : NW * 128 + 16, SB = WB + 8 * XS;\n  static_assert(!XT || (WB % 1024 == 0 && SB % 1024 == 0), "XT: 1024-aligned stages for the 128B swizzle");\n  extern __shared__ __align__(128) unsigned char smem[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S], ebar;\n  __shared__ float red[NW][RT * 16][9];  // [warp][row][token]: conflict-free reads in the epilogue\n  __shared__ float ecs[ROWS][9];\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int T0 = blockIdx.x * RT, NQ = K >> 6, nst = NQ / NW;\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < S; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full[i])) : "memory");\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[i])), "r"(NW * 32) : "memory");\n    }\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&ebar)) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  for (int i = threadIdx.x; i < ROWS * 9; i += (NW + 2) * 32) (&ecs[0][0])[i] = 0.f;\n  __syncthreads();\n  const u32 sb = XT ? (smem_u32(smem) + 1023u) & ~1023u : smem_u32(smem);  // XT: the swizzle repeats every 1024 B\n  if (warp == NW) {  // producer\n    if (lane == 0) {  // the CTA\'s escape block first, on its own barrier\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&ebar)), "r"(C12_EBW * 4) : "memory");\n      bulk_g2s(sb + S * SB, eblk + (size_t)blockIdx.x * C12_EBW, C12_EBW * 4, smem_u32(&ebar));\n    }\n    if (lane == 0)\n      for (int j = 0; j < nst; j++) {\n        const int st = j % S;\n        if (j >= S) {\n          mbar_wait(smem_u32(&empty[st]), ((j / S) - 1) & 1);\n          // the consumers\' shared-memory reads of this stage must be ordered before the next bulk (async-proxy)\n          // write into it; the mbarrier handoff alone is not enough (measured: stale data without this fence)\n          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n        }\n        const u32 fb = smem_u32(&full[st]), dst = sb + st * SB;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + (XT ? 8 : M) * NW * 128) : "memory");\n        bulk_g2s(dst, Wp + ((size_t)j * nts + T0) * (NW * 96), WB, fb);  // stage-major planes: the RT tiles are adjacent\n        if (XT)  // this stage\'s x: 8 token rows (zeros past M) x NW chunks in one TMA operation\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"\n                       :: "r"(dst + WB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0), "r"(j * NW), "r"(fb)\n                       : "memory");\n        else\n          for (int m = 0; m < M; m++) bulk_g2s(dst + WB + m * XS, X + (size_t)m * K + j * NW * 64, NW * 128, fb);\n      }\n  } else if (warp == NW + 1) {  // escapes: x * true - x * decoded (exact products), beside the stream\n    mbar_wait(smem_u32(&ebar), 0);  // this CTA\'s escape block (bulk-copied at the start)\n    const int* eb = reinterpret_cast<const int*>(smem + (sb - smem_u32(smem)) + S * SB);\n    const int ne = eb[0];\n    for (int e = lane; e < ne; e += 32) {\n      const int qx = eb[4 + 2 * e], qy = eb[5 + 2 * e];\n      const int r = qx >> 16, k = qx & 0xffff;\n      const float wt = bf2f((u32)qy >> 16), wd = bf2f((u32)qy & 0xffffu);\n      float xv[8];\n#pragma unroll\n      for (int m = 0; m < 8; m++) xv[m] = m < M ? bf2f(X[(size_t)m * K + k]) : 0.f;\n#pragma unroll\n      for (int m = 0; m < 8; m++)\n        if (m < M) atomicAdd(&ecs[r][m], fmaf(xv[m], wt, -xv[m] * wd));\n    }\n  } else {  // consumers\n    float acc[RT][4], acc2[RT][4];  // even / odd k16 steps: two independent mma chains\n#pragma unroll\n    for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;\n    for (int j = 0; j < nst; j++) {\n      const int st = j % S;\n      mbar_wait(smem_u32(&full[st]), (j / S) & 1);\n      __syncwarp();  // lanes may leave the wait loop on different iterations; mma.sync needs them converged\n      const u32 stg = sb + st * SB;\n      uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;\n      if (g < M) {\n        if (XT) {  // row (chunk warp, token g); 16-B unit u stored at u ^ g\n          const u32 xs = stg + WB + (warp * 8 + g) * 128;\n          xa = lds128(xs + (((2 * t) ^ g) << 4)); xb = lds128(xs + (((2 * t + 1) ^ g) << 4));\n        } else {\n          const u32 xs = stg + WB + g * XS + warp * 128 + t * 32;\n          xa = lds128(xs); xb = lds128(xs + 16);\n        }\n      }\n#pragma unroll\n      for (int tt = 0; tt < RT; tt++) {\n        const u32 wsm = stg + tt * NW * 1536 + warp * 1536 + lane * 16;\n        const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);\n#pragma unroll\n        for (int s = 0; s < 4; s++) {\n          const u32 cw = pick(wc, s);\n          const u32 hl = (cw & 0x87878787u) + b4;                           // high bytes of slots 0-3\n          const u32 hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;   // ... of slots 4-7\n          const u32 a = pick(wa, s), b = pick(wb, s);\n          const u32 r0 = __byte_perm(a, hl, 0x5140), r1 = __byte_perm(a, hl, 0x7362);\n          const u32 r2 = __byte_perm(b, hh, 0x5140), r3 = __byte_perm(b, hh, 0x7362);\n          const uint4& xv = s < 2 ? xa : xb;\n          mma((s & 1) ? acc2[tt] : acc[tt], r0, r1, r2, r3, pick(xv, (2 * s) & 3), pick(xv, (2 * s + 1) & 3));\n        }\n      }\n      __syncwarp();  // release the stage only after its registers are consumed\n      // every consumer thread releases the stage it read (count = consumer threads)\n      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n#pragma unroll\n    for (int tt = 0; tt < RT; tt++)\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++)  // D fragment jj of lane (g, t): row g + 8 (jj >> 1), token 2 t + (jj & 1)\n        red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];\n  }\n  __syncthreads();\n  for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {\n    const int m = e / ROWS, R = e % ROWS;\n    float v = ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);\n  }\n}\n'
_C12_KERNELS: dict = {}
C12_ECAP = 256
C12_EBW = 4 + 2 * C12_ECAP

def _c12_smem(cfg: tuple[int, int, int], xt: bool=False, tm: bool=False) -> int:
    nw, rt, st = cfg
    eb = 0 if tm else C12_EBW * 4
    if xt:
        return st * (rt * nw * 1536 + 8 * nw * 128) + 1024 + eb
    return st * (rt * nw * 1536 + 8 * (nw * 128 + 16)) + eb

def _c12_kernel(cfg: tuple[int, int, int], xt: bool=False, tm: bool=False, pl: bool=False):
    pl = int(bool(pl) and (not tm))
    k = _C12_KERNELS.get((cfg, xt, tm, pl))
    if k is None:
        for p_, s_ in ((0, C12_SRC_TM),) if tm else ((0, C12_SRC), (1, C12_SRC_PL)):
            k_ = _farm_ck(s_, 'c12_mm<%d,%d,%d,%s>' % (*cfg, 'true' if xt else 'false'))
            k_.set_shared_memory_config(max(_c12_smem(cfg, xt, tm), 48 * 1024))
            _C12_KERNELS[cfg, xt, tm, p_] = k_
        k = _C12_KERNELS[cfg, xt, tm, pl]
    return k
_C12_TMAPS: dict = {}
_C12_NO_TMAP = (ctypes.c_uint8 * 128)()

def _c12_x_tmap(x: torch.Tensor, nw: int):
    m, k = x.shape
    key = (x.data_ptr(), m, k, nw)
    tm = _C12_TMAPS.get(key)
    if tm is None:
        err, d = _cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _cuda.cuuint32_t(3), x.data_ptr(), [_cuda.cuuint64_t(64), _cuda.cuuint64_t(m), _cuda.cuuint64_t(k // 64)], [_cuda.cuuint64_t(k * 2), _cuda.cuuint64_t(128)], [_cuda.cuuint32_t(64), _cuda.cuuint32_t(8), _cuda.cuuint32_t(nw)], [_cuda.cuuint32_t(1)] * 3, _cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, _cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, _cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B, _cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        if err != _cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f'cuTensorMapEncodeTiled (c12 x): {err}')
        tm = _C12_TMAPS[key] = (ctypes.c_uint8 * 128).from_buffer_copy(ctypes.string_at(d.getPtr(), 128))
    return tm

def _c12_mm(x: torch.Tensor, P: dict, n: int, cfg: tuple[int, int, int], out: torch.Tensor, xt: bool=False) -> None:
    M, K = x.shape
    xt = xt and M >= 2
    sm = _c12_stage_major(P, cfg)
    tm = sm is None
    pl = bool(C12_PL) and (not tm) and (M == 1) and (P['N'] == 4096)
    kern = _c12_kernel(cfg, xt, tm, pl)
    lead = [ctypes.c_void_p(t.data_ptr()) for t in (P['w'], x, out, P['eoff'], P['esc'])] if tm else [ctypes.c_void_p(t.data_ptr()) for t in (sm[0], x, out, sm[1])] + [ctypes.c_int(P['N'] // 16)]
    args = lead + [ctypes.c_int(M), ctypes.c_int(n), ctypes.c_int(K), ctypes.c_uint(P['b4'] & 4294967295), _c12_x_tmap(x, cfg[0]) if xt else _C12_NO_TMAP]
    if pl:
        args = [args[i] for i in (0, 1, 3, 4, 5, 6, 7, 8, 2, 9)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, n // (16 * cfg[1]), 1, 1, (cfg[0] + 2) * 32, 1, 1, _c12_smem(cfg, xt, tm), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel c12_mm: {rc}')

def _c12_stage_major(P: dict, cfg: tuple[int, int, int]):
    nw, rt = (cfg[0], cfg[1])
    NT, NQ = (P['N'] // 16, P['K'] // 64)
    ekey = ('eblk', rt)
    if ekey not in P:
        ncta = NT // rt
        dev = P['w'].device
        n = P['n_esc']
        blk = torch.zeros((ncta, C12_EBW), dtype=torch.int64, device=dev)
        if n:
            e = P['esc'][:n].to(torch.int64) & 4294967295
            tile = torch.repeat_interleave(torch.arange(NT, device=dev), (P['eoff'][1:] - P['eoff'][:-1]).long())
            cta, r = (tile // rt, tile % rt * 16 + (e[:, 0] >> 16))
            tot = torch.bincount(cta, minlength=ncta)
            if int(tot.max()) > C12_ECAP:
                blk = None
            else:
                order = torch.argsort(cta, stable=True)
                start = torch.zeros(ncta + 1, dtype=torch.int64, device=dev)
                start[1:] = tot.cumsum(0)
                cs = cta[order]
                pos = torch.arange(n, device=dev) - start[cs]
                blk[:, 0] = tot
                blk[cs, 4 + 2 * pos] = (r << 16 | e[:, 0] & 65535)[order]
                blk[cs, 5 + 2 * pos] = e[:, 1][order]
        P[ekey] = None if blk is None else _wrap32(blk).contiguous()
    if P[ekey] is None:
        return None
    key = ('sm', nw)
    if key not in P:
        P[key] = P['w'].view(NT, NQ // nw, nw, 384).permute(1, 0, 2, 3).contiguous().view(-1, 4)
    return (P[key], P[ekey])

def _wrap32(v: torch.Tensor) -> torch.Tensor:
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def _c12_lay(v: torch.Tensor, NT: int, NQ: int) -> torch.Tensor:
    return v.view(NT, 2, 8, NQ, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(NT, NQ, 8, 4, 4, 8)

def _c12_unlay(v: torch.Tensor, NT: int, NQ: int) -> torch.Tensor:
    return v.view(NT, NQ, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(NT * 16, NQ * 64)

def c12_pack(w: torch.Tensor) -> dict:
    N, K = w.shape
    NT, NQ = (N // 16, K // 64)
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 65535
    e7 = bits >> 8 & 127
    base = int(torch.bincount(e7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    p = e7 - base
    ok = (p >= 0) & (p <= 7)
    code = torch.where(ok, bits >> 15 << 3 | p, 0)
    lb = bits & 255
    L, C = (_c12_lay(lb, NT, NQ), _c12_lay(code, NT, NQ))
    lba = L[..., 0] | L[..., 1] << 8 | L[..., 2] << 16 | L[..., 3] << 24
    lbb = L[..., 4] | L[..., 5] << 8 | L[..., 6] << 16 | L[..., 7] << 24
    pc, sc = (C & 7, C >> 3)
    cw = torch.zeros_like(lba)
    for c in range(4):
        cw |= (pc[..., c] | sc[..., 4 + c] << 3 | pc[..., 4 + (c + 1) % 4] << 4 | sc[..., c] << 7) << 8 * c
    planes = _wrap32(torch.stack([lba, lbb, cw], 2)).contiguous()
    en, ek = (~ok).nonzero(as_tuple=True)
    dec = base << 8 | lb
    eoff = torch.zeros(NT + 1, dtype=torch.int64, device=w.device)
    eoff[1:] = torch.cumsum(torch.bincount(en // 16, minlength=NT), 0)
    esc = torch.stack([en % 16 << 16 | ek, _wrap32(bits[en, ek] << 16 | dec[en, ek]).to(torch.int64)], 1)
    if esc.shape[0] == 0:
        esc = torch.zeros((1, 2), dtype=torch.int64, device=w.device)
    P = {'w': planes, 'eoff': eoff.to(torch.int32), 'esc': _wrap32(esc).contiguous(), 'b4': base * 16843009, 'N': N, 'K': K, 'n_esc': int(en.numel())}
    if not torch.equal(_c12_unpack(P), bits.to(torch.int32)):
        raise RuntimeError('c12: packed weights do not decode to the original bits')
    return P

def _c12_unpack(P: dict) -> torch.Tensor:
    NT, NQ = (P['N'] // 16, P['K'] // 64)
    m32 = 4294967295
    pl = P['w'].to(torch.int64) & m32
    a, b, c = (pl[:, :, 0], pl[:, :, 1], pl[:, :, 2])
    hl = (c & 2273806215) + P['b4'] & m32
    hh = ((c << 4 | c >> 28) & m32 & 2273806215) + P['b4'] & m32
    slots = [(hl >> 8 * i & 255) << 8 | a >> 8 * i & 255 for i in range(4)]
    slots += [(hh >> 8 * i & 255) << 8 | b >> 8 * i & 255 for i in range(4)]
    v = _c12_unlay(torch.stack(slots, -1), NT, NQ).clone()
    if P['n_esc']:
        e = P['esc'].to(torch.int64) & m32
        tile = torch.repeat_interleave(torch.arange(NT, device=v.device), (P['eoff'][1:] - P['eoff'][:-1]).long())
        rows, cols = (tile * 16 + (e[:, 0] >> 16), e[:, 0] & 65535)
        if not torch.equal(v[rows, cols], e[:, 1] & 65535):
            raise RuntimeError('c12: escape table disagrees with the packed planes')
        v[rows, cols] = e[:, 1] >> 16
    return v.to(torch.int32)

def _c12_verify_kernel(P: dict, w: torch.Tensor, cfg: tuple[int, int, int], xt: bool=False) -> None:
    N, K = w.shape
    x = torch.zeros((8, K), dtype=torch.bfloat16, device=w.device)
    out = torch.empty((8, N), dtype=torch.bfloat16, device=w.device)
    want = w.view(torch.int16).T
    bad = torch.zeros((), dtype=torch.bool, device=w.device)
    idx = torch.arange(8, device=w.device)
    for k0 in range(0, K, 8):
        x.zero_()
        x[idx, k0 + idx] = 1.0
        _c12_mm(x, P, N, cfg, out, xt)
        bad |= (out.view(torch.int16) != want[k0:k0 + 8]).any()
    if bool(bad):
        raise RuntimeError(f'c12: kernel {cfg} did not reproduce the weights bit for bit')

def _c12_prepare(weights: Weights) -> dict:
    packed = {}
    for layer in sorted({lay for lay, _ in C12_TABLE}):
        w = weights[layer]
        if w.dtype != torch.bfloat16 or w.shape[0] % 32 or w.shape[1] % 512 or (not bool(torch.isfinite(w).all())):
            continue
        try:
            P = c12_pack(w)
        except RuntimeError:
            continue
        if P['n_esc'] > C12_MAX_ESCAPE_RATE * w.numel():
            continue
        if all((_c12_proved(P, w, cfg, layer in C12_XT_LAYERS) for (lay, _), cfg in C12_TABLE.items() if lay == layer)):
            packed[layer] = P
    return packed

def _c12_proved(P: dict, w: torch.Tensor, cfg: tuple[int, int, int], xt: bool) -> bool:
    for _ in range(2):
        try:
            _c12_verify_kernel(P, w, cfg, xt)
            return True
        except RuntimeError as e:
            torch.cuda.synchronize()
            print(f"c12: proof of {cfg} failed ({e}); {('retrying' if _ == 0 else 'declining the layer to the plain path')}", file=__import__('sys').stderr, flush=True)
    return False
_c12_prepare_fn, _c12_kernel_fn = (prepare, kernel_fn)
SKC_SRC = '\n#define S0F 1  // lab s0x (box 8 mk_s0x.py)\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mma(float* c, const uint4& a, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void st_bf16(u16* p, float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); *p = r; }\n// 8 BF16 (16 B) added into BF16 memory (no flush to zero)\n__device__ __forceinline__ void red_bf16x8(u16* p, const uint4& v) {\n  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\n__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {\n  unsigned v;\n  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\n__device__ __forceinline__ u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }\n__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n.reg .pred p;\\nW%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n// xmc: the same bytes into dst of every CTA in mask (this cluster), each completing on its own mbarrier at bar\'s offset\n__device__ __forceinline__ void bulk_g2s_mc(u32 dst, const void* src, u32 bytes, u32 bar, unsigned short mask) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n// lane (g, t) holds rows g / g + 8 of each tile for tokens 2t, 2t + 1 of each group of 8 (m16n8 D fragment)\ntemplate <int TW, int G>\n__device__ __forceinline__ void store_frag(u16* __restrict__ OUT, const float (&v)[TW][G][4], int t0, int lane, int M, int N) {\n  const int r0 = lane >> 2, c2 = (lane & 3) * 2;\n#pragma unroll\n  for (int i = 0; i < TW; ++i)\n#pragma unroll\n    for (int g = 0; g < G; ++g) {\n      const int f = (t0 + i) * 16 + r0, tk = g * 8 + c2;\n      if (tk < M) { st_bf16(OUT + (size_t)tk * N + f, v[i][g][0]); st_bf16(OUT + (size_t)tk * N + f + 8, v[i][g][2]); }\n      if (tk + 1 < M) { st_bf16(OUT + (size_t)(tk + 1) * N + f, v[i][g][1]); st_bf16(OUT + (size_t)(tk + 1) * N + f + 8, v[i][g][3]); }\n    }\n}\n\n// W: c12 planes [N/16][K/64][3][32][16 B]; X: [M, K] bf16; OUT: [M, N] bf16; tcnt / flag: [N / (16 TT)] tickets and\n// zeroing counts of this (layer, TT, KP) config, never reset (KP tickets per row group per call; KP a power of two);\n// esc / eoff / etoff: _skc_escapes. Grid (N / (16 TT)) * KP,\n// block 32 * (TT / TW + 2): consumer warps 0 .. NWC - 1, producer NWC, escape warp NWC + 1.\nstruct alignas(64) TMap { unsigned long long v[16]; };\ntemplate <int TT, int TW, int G, int NB, int SPS, int XS, int CR, int MC>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm(const uint4* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ OUT, unsigned* __restrict__ tcnt,\n       unsigned* __restrict__ flag, const int* __restrict__ eoff, const int* __restrict__ etoff, const int2* __restrict__ esc,\n       int M, int N, int K, int KP, u32 b4, const __grid_constant__ TMap tmx) {\n  constexpr int NWC = TT / TW, WST = TT * SPS * 1536, ESB = 64, EBC = CR ? 128 : ESB;  // crow: entries per CTA\n  // XS: stage = weights, then at XOF (1024-aligned, as the 128B swizzle needs) the stage\'s x tile [8G][128 B]\n  constexpr int XOF = (WST + 1023) / 1024 * 1024, SST = XS ? (XOF + 8 * G * 128 + 1023) / 1024 * 1024 : WST;\n  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n  extern __shared__ __align__(128) unsigned char smem[];  // [8G][XS1] x rows, then the ring [NB][WST]\n  __shared__ __align__(8) unsigned long long full[NB], empty[NB], xbar;\n  __shared__ int2 eb[EBC];        // this CTA\'s first ESB escape entries (more: consumers read them from global)\n  __shared__ __align__(16) float ec[ESB][32];  // their corrections per token (CR: per compact row, summed)\n  __shared__ int et[CR ? TT * 4 : TT * 8 + 1];  // offsets per (tile-in-group, row & 7); CR: row ids, 1 B each\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int NQ = K / 64, KC = K / KP, Q = KC / 64, NST = Q / SPS, XS1 = 2 * KC + 16;  // XS1 = 16 mod 128\n  // xmc: MC = cluster size; MC consecutive blocks = row groups MC c .. MC c + MC - 1 of one K part (rank = rg % MC)\n  constexpr int CS = MC ? MC : 1;  // divisor that is never 0\n  const int rg = MC ? (int)(blockIdx.x / CS) / KP * CS + (int)(blockIdx.x % CS) : (int)blockIdx.x / KP;\n  const int kp = MC ? (int)(blockIdx.x / CS) % KP : (int)blockIdx.x - rg * KP, T0 = rg * TT;\n  const int lb = rg * KP + kp;  // the escape tables\' block index\n  if (tid == 0) {\n    for (int i = 0; i < NB; ++i) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), NWC); }\n    mbar_init(smem_u32(&xbar), 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (MC) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // xmc: this CTA\'s barriers are initialized\n  const u32 xsb = smem_u32(smem), sb = XS ? (xsb + 1023u) & ~1023u : xsb + (8 * G * XS1 + 127) / 128 * 128;\n  float acc[TW][G][4];\n#pragma unroll\n  for (int i = 0; i < TW; ++i)\n#pragma unroll\n    for (int g = 0; g < G; ++g)\n#pragma unroll\n      for (int e = 0; e < 4; ++e) acc[i][g][e] = 0.f;\n  if (warp == NWC) {  // producer: x rows of the K-part once, then the weight ring\n    const unsigned char* wbase = (const unsigned char*)W + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;\n    const unsigned char* xbase = (const unsigned char*)X + (size_t)kp * KC * 2;\n    const u32 xb = smem_u32(&xbar);\n    int j0 = 0;\n    if (!XS)\n      for (; j0 < S0F && j0 < NST && j0 < NB; ++j0) {  // lab s0x: the first S0F weight stages before the x rows\n        const u32 fb0 = smem_u32(&full[j0]), dst0 = sb + j0 * SST;\n        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb0), "r"(WST) : "memory");\n        __syncwarp();\n        for (int c = lane; c < TT; c += 32) bulk_g2s(dst0 + c * SPS * 1536, wbase + ((size_t)c * NQ + j0 * SPS) * 1536, SPS * 1536, fb0);\n      }\n    if (!XS) {\n      if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"(M * KC * 2) : "memory");\n      __syncwarp();\n      if (MC) {  // xmc: rows m = rank (mod MC), multicast to the cluster\'s MC CTAs (xbar above expects all M rows)\n        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every peer\'s xbar is initialized\n        for (int m = lane * CS + rg % CS; m < M; m += 32 * CS)\n          bulk_g2s_mc(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb, (unsigned short)((1u << MC) - 1));\n      } else\n        for (int m = lane; m < M; m += 32) bulk_g2s(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb);\n    }\n    for (int j = j0; j < NST; ++j) {\n      const int st = j % NB;\n      if (j >= NB) {\n        mbar_wait(smem_u32(&empty[st]), ((j / NB) - 1) & 1);\n        // order the consumers\' (generic-proxy) reads of this stage before the async-proxy refill\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      }\n      const u32 fb = smem_u32(&full[st]), dst = sb + st * SST;\n      if (lane == 0)\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WST + (XS ? 8 * G * 128 : 0)) : "memory");\n      __syncwarp();\n      for (int c = lane; c < TT; c += 32) bulk_g2s(dst + c * SPS * 1536, wbase + ((size_t)c * NQ + j * SPS) * 1536, SPS * 1536, fb);\n      if (XS && lane == 0)  // this stage\'s x tile: 8G token rows x 64 columns, rows past M read as zeros\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(dst + XOF), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(0), "r"(fb)\n                     : "memory");\n    }\n  } else if (warp == NWC + 1) {  // escape corrections ec[e][token] while the consumers stream, then barrier 1\n    unsigned lz_tk = 0;\n    if (KP > 1) {  // the row group\'s first ticket holder zeroes its block of OUT and publishes it; the others wait\n      unsigned tk = 0;\n      if (lane == 0) tk = atomicAdd(tcnt + rg, 1u);\n      tk = __shfl_sync(0xffffffffu, tk, 0);\n      lz_tk = tk;  // lz: the others check the flag late (below)\n    }\n    const int e0 = eoff[lb], n = min(eoff[lb + 1] - e0, EBC);\n    if (CR)  // crow: the (tile, row) -> compact row byte table\n      for (int i = lane; i < TT * 4; i += 32) et[i] = etoff[lb * TT * 4 + i];\n    else\n      for (int i = lane; i <= TT * 8; i += 32) et[i] = etoff[lb * TT * 8 + i] - e0;\n    for (int e = lane; e < n; e += 32) eb[e] = esc[e0 + e];\n    __syncwarp();\n    if (MC) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // xmc: pairs this thread\'s arrive\n    if (!XS) mbar_wait(smem_u32(&xbar), 0);\n    float rs = 0.f;  // crow: running sum of compact row rr for this lane\'s token\n    int rr = -1;\n    auto put = [&](int e, int hx, float v) {\n      if (!CR) { ec[e][lane] = v; return; }\n      const int r = (int)((u32)hx >> 24);\n      if (r != rr) { if (rr >= 0) ec[rr][lane] = rs; rs = v; rr = r; } else rs += v;\n    };\n    if (XS) {  // x from global, 16 independent loads per batch (lane = token): a few round trips, not one per escape\n      for (int e0 = 0; e0 < n; e0 += 16) {\n        float xv[16];\n#pragma unroll\n        for (int u = 0; u < 16; ++u) {\n          const int e = e0 + u;\n          xv[u] = (e < n && lane < M) ? bf2f(X[(size_t)lane * K + (eb[e].x & 0xffff)]) : 0.f;\n        }\n#pragma unroll\n        for (int u = 0; u < 16; ++u) {\n          const int e = e0 + u;\n          if (e < n) {\n            const int2 h = eb[e];\n            put(e, h.x, fmaf(xv[u], bf2f((u32)h.y >> 16), -xv[u] * bf2f((u32)h.y & 0xffffu)));\n          }\n        }\n      }\n    } else {\n      for (int e = 0; e < n; ++e) {  // lane = token\n        const int2 h = eb[e];\n        const int kl = (h.x & 0xffff) - kp * KC;\n        const float wt = bf2f((u32)h.y >> 16), wd = bf2f((u32)h.y & 0xffffu);\n        const float xv = lane < M ? bf2f(*(const u16*)(smem + (size_t)lane * XS1 + kl * 2)) : 0.f;\n        put(e, h.x, fmaf(xv, wt, -xv * wd));\n      }\n    }\n    if (CR && rr >= 0) ec[rr][lane] = rs;\n    __syncwarp();\n    asm volatile("bar.arrive 1, %0;" :: "r"(32 * (NWC + 1)) : "memory");\n    if (KP > 1) {  // lz: not the zeroing CTA: wait for the zeroing flag once stage NST - NB has landed (final phase)\n      if (lz_tk % KP == 0) {  // zl: the zeroing, after this CTA\'s escape corrections (off the initial weight burst)\n        for (int e = lane; e < M * TT * 2; e += 32) {  // 16-B pieces of rows 0..M-1, features 16 T0 .. 16 (T0 + TT) - 1\n          const int t = e / (TT * 2), c = e - t * TT * 2;\n          *(uint4*)(OUT + (size_t)t * N + T0 * 16 + c * 8) = make_uint4(0u, 0u, 0u, 0u);\n        }\n        asm volatile("bar.sync 15, 32;" ::: "memory");  // zeros, then lane 0\'s cumulative release (lt9: no per-lane fence)\n        if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + rg) : "memory");\n        __syncwarp();\n      } else {\n        const int jc = NST > NB ? NST - NB : 0;\n        mbar_wait(smem_u32(&full[jc % NB]), (jc / NB) & 1);\n        if (lane == 0) {  // count reached, compared modulo 2^(32 - log2 KP) (wrap-safe)\n          const unsigned want = lz_tk / KP + 1;\n          const int lg = __ffs(KP) - 1;\n          while ((int)((ld_acquire(flag + rg) - want) << lg) < 0) {}\n        }\n        __syncwarp();\n      }\n      asm volatile("bar.arrive 3, %0;" :: "r"(32 * (NWC + 1)) : "memory");\n    }\n  } else {  // consumers\n    const int g8 = lane >> 2, t4 = lane & 3;\n    if (MC) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // xmc: pairs this thread\'s arrive\n    if (!XS) mbar_wait(smem_u32(&xbar), 0);\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n      __syncwarp();\n      const u32 stg = sb + st * SST;\n#pragma unroll\n      for (int sp = 0; sp < SPS; ++sp) {\n        // c12 K order: block s4 of lane t4 covers columns 16 t4 + 4 s4 + 0..3 of the step (b0: +0, 1; b1: +2, 3)\n        uint4 xa[G], xb[G];\n#pragma unroll\n        for (int g = 0; g < G; ++g) {\n          if (g * 8 + g8 < M) {\n            if (XS) {  // 128B-swizzled tile: 16-B piece c of row r at r * 128 + ((c ^ (r & 7)) << 4)\n              const int r = g * 8 + g8;\n              const u32 xr = stg + XOF + r * 128;\n              xa[g] = lds128(xr + (((2 * t4) ^ (r & 7)) << 4)); xb[g] = lds128(xr + (((2 * t4 + 1) ^ (r & 7)) << 4));\n            } else {\n              const u32 xp = xsb + (g * 8 + g8) * XS1 + (j * SPS + sp) * 128 + t4 * 32;\n              xa[g] = lds128(xp); xb[g] = lds128(xp + 16);\n            }\n          } else {\n            xa[g] = make_uint4(0, 0, 0, 0); xb[g] = xa[g];\n          }\n        }\n        uint4 wa[TW], wb[TW], wc[TW];\n#pragma unroll\n        for (int i = 0; i < TW; ++i) {\n          const u32 wsm = stg + ((warp * TW + i) * SPS + sp) * 1536 + lane * 16;\n          wa[i] = lds128(wsm); wb[i] = lds128(wsm + 512); wc[i] = lds128(wsm + 1024);\n        }\n#pragma unroll\n        for (int s4 = 0; s4 < 4; ++s4) {\n          u32 A[TW][4];\n#pragma unroll\n          for (int i = 0; i < TW; ++i) {  // c12 decode (as in c12_mm): low bytes + high bytes from the 4-bit codes\n            const u32 cw = pick(wc[i], s4);\n            const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;\n            const u32 a = pick(wa[i], s4), b = pick(wb[i], s4);\n            A[i][0] = __byte_perm(a, hl, 0x5140); A[i][1] = __byte_perm(a, hl, 0x7362);\n            A[i][2] = __byte_perm(b, hh, 0x5140); A[i][3] = __byte_perm(b, hh, 0x7362);\n          }\n#pragma unroll\n          for (int g = 0; g < G; ++g) {\n            const uint4& xv = s4 < 2 ? xa[g] : xb[g];\n            const u32 b0 = pick(xv, (2 * s4) & 3), b1 = pick(xv, (2 * s4 + 1) & 3);\n#pragma unroll\n            for (int i = 0; i < TW; ++i) mma(acc[i][g], make_uint4(A[i][0], A[i][1], A[i][2], A[i][3]), b0, b1);\n          }\n        }\n      }\n      __syncwarp();  // release the stage only after its registers are consumed\n      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n    asm volatile("bar.sync 1, %0;" :: "r"(32 * (NWC + 1)) : "memory");  // escape corrections ready\n    if (CR) {  // crow: rows g8 and g8 + 8 of each tile take their compact row\'s summed corrections, if any\n      const unsigned char* rid = (const unsigned char*)et;\n#pragma unroll\n      for (int i = 0; i < TW; ++i) {\n        const int tl = (warp * TW + i) * 16 + g8, r0 = rid[tl], r1 = rid[tl + 8];\n#pragma unroll\n        for (int g = 0; g < G; ++g) {\n          if (r0 != 0xff) { const float2 c = *(const float2*)&ec[r0][g * 8 + 2 * t4]; acc[i][g][0] += c.x; acc[i][g][1] += c.y; }\n          if (r1 != 0xff) { const float2 c = *(const float2*)&ec[r1][g * 8 + 2 * t4]; acc[i][g][2] += c.x; acc[i][g][3] += c.y; }\n        }\n      }\n    } else {\n#pragma unroll\n    for (int i = 0; i < TW; ++i) {  // this lane\'s escapes: tile warp * TW + i, rows g8 and g8 + 8\n      const int tq = (warp * TW + i) * 8 + g8, lo = et[tq], hi = et[tq + 1];\n      for (int e = lo; e < hi; ++e) {\n        float d[G][2];\n        int hx;\n        if (e < ESB) {\n          hx = eb[e].x;\n#pragma unroll\n          for (int g = 0; g < G; ++g) { d[g][0] = ec[e][g * 8 + 2 * t4]; d[g][1] = ec[e][g * 8 + 2 * t4 + 1]; }\n        } else {  // more than ESB escapes in this CTA (not with these weights): compute here\n          const int2 h = esc[eoff[lb] + e];  // rare path: the list base only here\n          hx = h.x;\n          const int kl = (h.x & 0xffff) - kp * KC;\n          const float wt = bf2f((u32)h.y >> 16), wd = bf2f((u32)h.y & 0xffffu);\n#pragma unroll\n          for (int g = 0; g < G; ++g)\n#pragma unroll\n            for (int u = 0; u < 2; ++u) {\n              const int tk = g * 8 + 2 * t4 + u;\n              const float xv = tk >= M ? 0.f : XS ? bf2f(X[(size_t)tk * K + kp * KC + kl])\n                                                 : bf2f(*(const u16*)(smem + (size_t)tk * XS1 + kl * 2));\n              d[g][u] = fmaf(xv, wt, -xv * wd);\n            }\n        }\n        const int hi8 = (hx >> 19) & 1;  // row >= 8\n#pragma unroll\n        for (int g = 0; g < G; ++g) {\n          if (hi8) { acc[i][g][2] += d[g][0]; acc[i][g][3] += d[g][1]; }\n          else { acc[i][g][0] += d[g][0]; acc[i][g][1] += d[g][1]; }\n        }\n      }\n    }\n    }\n  }\n  const int t0 = T0 + warp * TW;\n  if (KP == 1) {\n    if (warp < NWC) store_frag<TW, G>(OUT, acc, t0, lane, M, N);\n    return;\n  }\n  if (warp >= NWC) return;\n  // consumers (past barrier 1, so after the escape warp\'s acquire of the zeroed block): stage this CTA\'s partials as\n  // BF16 [token][feature] (pitch 16 TT + 8) in the ring (every stage consumed), then add them into OUT, 16 B per red\n  u16* stg = (u16*)(smem + (sb - xsb));\n  const int PS = 16 * TT + 8, r0 = lane >> 2, c2 = (lane & 3) * 2;\n  asm volatile("bar.sync 2, %0;" :: "r"(32 * NWC) : "memory");  // every consumer is out of the ring\n#pragma unroll\n  for (int i = 0; i < TW; ++i) {  // STSM-X2: one stmatrix.x2.trans per token group; matrix (lane >> 3) & 1 = features + 0 / + 8\n#pragma unroll\n    for (int g = 0; g < G; ++g) {\n      const u32 ad = smem_u32(stg + (g * 8 + (lane & 7)) * PS + (warp * TW + i) * 16 + ((lane >> 3) & 1) * 8);\n      u32 p0, p1;\n      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[i][g][1]), "f"(acc[i][g][0]));\n      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[i][g][3]), "f"(acc[i][g][2]));\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(ad), "r"(p0), "r"(p1) : "memory");\n    }\n  }\n  asm volatile("bar.sync 2, %0;" :: "r"(32 * NWC) : "memory");\n  asm volatile("bar.sync 3, %0;" :: "r"(32 * (NWC + 1)) : "memory");  // lz: the zeroed block, acquired by the escape warp\n  for (int e = tid; e < M * TT * 2; e += 32 * NWC) {\n    const int t = e / (TT * 2), c = e - t * TT * 2;\n    red_bf16x8(OUT + (size_t)t * N + T0 * 16 + c * 8, *(const uint4*)(stg + t * PS + c * 8));\n  }\n}\n'
SKC_TABLE: dict[tuple[str, int], tuple[int, int, int, int, int]] = {('qkv_gate', 1): (9, 1, 8, 8, 1), ('qkv_gate', 2): (9, 1, 8, 8, 1), ('qkv_gate', 3): (9, 1, 8, 8, 1), ('qkv_gate', 4): (9, 1, 8, 8, 1), ('pooler', 2): (16, 2, 8, 6, 1), ('pooler', 3): (16, 2, 8, 6, 1), ('pooler', 4): (16, 2, 8, 6, 1), ('unpooler', 2): (16, 2, 4, 6, 1), ('unpooler', 3): (16, 2, 4, 6, 1), ('unpooler', 4): (16, 2, 4, 6, 1)}
SKC_MIN_M = {'qkv_gate': 8, 'pooler': 9, 'unpooler': 9}
_SKC_KERNELS: dict[tuple, object] = {}
SKC_XS = 1
SKC_XS_ON = {('qkv_gate', 3)}

def _skc_xs(cfg: tuple[int, int, int, int, int], layer: str | None=None, g: int=0) -> int:
    return int(bool(SKC_XS) and cfg[4] == 1 and ((layer, g) in SKC_XS_ON))

def _skc_smem(cfg: tuple[int, int, int, int, int], g: int, k: int, layer: str | None=None) -> int:
    tt, tw, kp, nb, sps = cfg
    if _skc_xs(cfg, layer, g):
        xof = (tt * 1536 + 1023) // 1024 * 1024
        return nb * ((xof + 8 * g * 128 + 1023) // 1024 * 1024) + 1024
    return (8 * g * (2 * k // kp + 16) + 127) // 128 * 128 + nb * tt * sps * 1536

def _skc_kernel(cfg: tuple[int, int, int, int, int], g: int, k: int, layer: str | None=None, cr: int=0, mc: int=0):
    key = (*cfg, g, _skc_xs(cfg, layer, g), cr, mc, SKC_REL, _skc_pl(layer))
    kern = _SKC_KERNELS.get(key)
    if kern is None:
        tt, tw, kp, nb, sps = cfg
        name = f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, {_skc_xs(cfg, layer, g)}, {cr}, {mc}>'
        for pl, s_ in ((0, SKC_SRC_REL if SKC_REL else SKC_SRC), (1, SKC_SRC_PL_REL if SKC_REL else SKC_SRC_PL)):
            _SKC_KERNELS[key[:-1] + (pl,)] = _farm_ck(s_, name, compute_capability='90a') if mc else _farm_ck(s_, name)
        kern = _SKC_KERNELS[key]
    need = max(_skc_smem(cfg, g, k, layer), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern

def _skc_escapes(C: dict, tt: int, kp: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    NT, K = (C['N'] // 16, C['K'])
    nb = NT // tt * kp
    dev = C['esc'].device
    if C['n_esc'] == 0:
        return (torch.zeros((1, 2), dtype=torch.int32, device=dev), torch.zeros(nb + 1, dtype=torch.int32, device=dev), torch.zeros(nb * tt * 8 + 1, dtype=torch.int32, device=dev))
    e = C['esc'][:C['n_esc']].to(torch.int64)
    tile = torch.repeat_interleave(torch.arange(NT, device=dev), (C['eoff'][1:] - C['eoff'][:-1]).long())
    col, row = (e[:, 0] & 65535, e[:, 0] >> 16 & 15)
    blk = tile // tt * kp + col // (K // kp)
    key = (blk * tt + tile % tt) * 8 + (row & 7)
    order = torch.argsort(key, stable=True)
    x0 = (tile % tt << 20 | e[:, 0] & 1048575)[order]
    out = torch.stack([x0, e[order, 1]], 1).to(torch.int32).contiguous()
    off = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(torch.bincount(blk, minlength=nb), 0)
    off8 = torch.zeros(nb * tt * 8 + 1, dtype=torch.int64, device=dev)
    off8[1:] = torch.cumsum(torch.bincount(key, minlength=nb * tt * 8), 0)
    return (out, off.to(torch.int32), off8.to(torch.int32))
SKC_CR = 1
SKC_EBC, SKC_CROWS = (128, 64)
SKC_MC = 2
SKC_MC_ON = {('qkv_gate', 1), ('qkv_gate', 2), ('qkv_gate', 4), ('pooler', 2), ('pooler', 3), ('pooler', 4), ('unpooler', 2), ('unpooler', 3), ('unpooler', 4)}

class _SkcLaunchAttr(ctypes.Structure):
    _fields_ = [('id', ctypes.c_int), ('pad', ctypes.c_char * 4), ('value', ctypes.c_uint32 * 16)]

class _SkcLaunchConfig(ctypes.Structure):
    _fields_ = [('grid', ctypes.c_uint * 3), ('block', ctypes.c_uint * 3), ('smem', ctypes.c_uint), ('stream', ctypes.c_void_p), ('attrs', ctypes.POINTER(_SkcLaunchAttr)), ('nattrs', ctypes.c_uint)]

def _skc_cluster_cfg(nblk: int, threads: int, smem: int, stream, cs: int) -> tuple:
    attr = _SkcLaunchAttr(id=4)
    attr.value[0], attr.value[1], attr.value[2] = (cs, 1, 1)
    cfg = _SkcLaunchConfig((ctypes.c_uint * 3)(nblk, 1, 1), (ctypes.c_uint * 3)(threads, 1, 1), smem, ctypes.c_void_p(stream), ctypes.pointer(attr), 1)
    return (cfg, attr)

def _skc_mc_ok(layer: str, g: int, cfg: tuple, n: int, k: int) -> int:
    tt, tw, kp, nb, sps = cfg
    cs = SKC_MC
    if not cs or (layer, g) not in SKC_MC_ON or _skc_xs(cfg, layer, g) or n // (16 * tt) % cs:
        return 0
    nblk = n // (16 * tt) * kp
    kern = _skc_kernel(cfg, g, k, layer, 1, cs)
    lc, keep = _skc_cluster_cfg(nblk, 32 * (tt // tw + 2), _skc_smem(cfg, g, k, layer), torch.cuda.current_stream().cuda_stream, cs)
    ncl = ctypes.c_int()
    rc = torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(ncl), kern.func, ctypes.byref(lc))
    return cs if rc == 0 and ncl.value * cs >= nblk else 0

def _skc_escapes_cr(C: dict, tt: int, kp: int):
    NT, K = (C['N'] // 16, C['K'])
    nb = NT // tt * kp
    dev = C['esc'].device
    rid = torch.full((nb, tt * 16), 255, dtype=torch.uint8, device=dev)
    if C['n_esc'] == 0:
        return (torch.zeros((1, 2), dtype=torch.int32, device=dev), torch.zeros(nb + 1, dtype=torch.int32, device=dev), rid.view(torch.int32).reshape(-1))
    e = C['esc'][:C['n_esc']].to(torch.int64)
    tile = torch.repeat_interleave(torch.arange(NT, device=dev), (C['eoff'][1:] - C['eoff'][:-1]).long())
    col, row = (e[:, 0] & 65535, e[:, 0] >> 16 & 15)
    blk = tile // tt * kp + col // (K // kp)
    rkey = (blk * tt + tile % tt) * 16 + row
    order = torch.argsort(rkey, stable=True)
    rk, bs = (rkey[order], blk[order])
    cnt = torch.bincount(blk, minlength=nb)
    off = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(cnt, 0)
    new = torch.ones_like(rk, dtype=torch.bool)
    new[1:] = rk[1:] != rk[:-1]
    cs = torch.cumsum(new.long(), 0) - 1
    cid = cs - cs[off[bs]]
    if int(cnt.max()) > SKC_EBC or int(cid.max()) + 1 > SKC_CROWS:
        return None
    rid[bs[new], rk[new] % (tt * 16)] = cid[new].to(torch.uint8)
    x0 = cid << 24 | (tile % tt << 20 | e[:, 0] & 1048575)[order]
    out = torch.stack([x0, e[order, 1]], 1).to(torch.int32).contiguous()
    return (out, off.to(torch.int32), rid.view(torch.int32).reshape(-1).contiguous())

def prepare(weights: Weights):
    state = _c12_prepare_fn(weights)
    skc = {}
    for (layer, g), cfg in SKC_TABLE.items():
        w = weights[layer]
        n, k = w.shape
        tt, tw, kp, nb, sps = cfg
        assert w.dtype == torch.bfloat16 and n % (16 * tt) == 0 and (k % (64 * kp * sps) == 0) and (tt % tw == 0)
        if layer not in state['c12']:
            continue
        P = skc.setdefault(layer, {})
        assert kp & kp - 1 == 0, 'power-of-two K parts (ticket epochs)'
        if (tt, kp) not in P:
            P[tt, kp] = _skc_escapes(state['c12'][layer], tt, kp)
            P['cr', tt, kp] = _skc_escapes_cr(state['c12'][layer], tt, kp) if SKC_CR else None
            P['tf', tt, kp] = torch.zeros(2 * (n // (16 * tt)), dtype=torch.int32, device=w.device)
        _skc_kernel(cfg, g, k, layer, int(P['cr', tt, kp] is not None))
        P['mc', g] = _skc_mc_ok(layer, g, cfg, n, k) if P['cr', tt, kp] is not None else 0
        if P['mc', g]:
            _skc_kernel(cfg, g, k, layer, 1, P['mc', g])
    torch.cuda.synchronize()
    state['skc'] = skc
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    g = (M + 7) // 8
    scfg = SKC_TABLE.get((layer, g)) if SKC_MIN_M.get(layer, 33) <= M <= 32 else None
    if scfg is None or layer not in state['skc'] or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _c12_kernel_fn(data, state)
    P, C = (state['skc'][layer], state['c12'][layer])
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous():
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    tt, tw, kp, nb, sps = scfg
    crl = P.get(('cr', tt, kp))
    esc, eoff, etoff = crl if crl is not None else P[tt, kp]
    tf = P['tf', tt, kp]
    nrg = N // (16 * tt)
    mc = int(crl is not None and P.get(('mc', g), 0))
    kern, smem = (_skc_kernel(scfg, g, K, layer, int(crl is not None), mc), _skc_smem(scfg, g, K, layer))
    tmap = _rt_x_tmap(x, 8 * g) if _skc_xs(scfg, layer, g) else (ctypes.c_uint8 * 128)()
    args = [ctypes.c_void_p(C['w'].data_ptr()), ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(tf[:nrg].data_ptr()), ctypes.c_void_p(tf[nrg:].data_ptr()), ctypes.c_void_p(eoff.data_ptr()), ctypes.c_void_p(etoff.data_ptr()), ctypes.c_void_p(esc.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(kp), ctypes.c_uint(C['b4']), tmap]
    args = (_skc_pl_args(args) if _skc_pl(layer) else args) + ([ctypes.c_int(1)] if DEC7_QKV and _skc_pl(layer) else [])
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    if mc:
        lc, keep = _skc_cluster_cfg(nrg * kp, 32 * (tt // tw + 2), smem, torch.cuda.current_stream().cuda_stream, mc)
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(lc), kern.func, arr, None)
    else:
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, nrg * kp, 1, 1, 32 * (tt // tw + 2), 1, 1, smem, torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0 and mc:
        P['mc', g] = 0
        return _skc_kernel_fn(data, state)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel skc_mm: {rc}')
    return out
NEARBY_SGLANG = True
_skc_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    if NEARBY_SGLANG and layer != 'router' and (1 < M < SGLANG_GEMM_MIN_M) and ((layer, M) not in TABLE):
        g = (M + 7) // 8
        c12_ok = M <= 8 and layer in state['c12'] and ((layer, 8) in C12_TABLE)
        skc_ok = SKC_MIN_M.get(layer, 33) <= M <= 32 and (layer, g) in SKC_TABLE and (layer in state['skc'])
        if not c12_ok and (not skc_ok):
            res = _bf16_gemm_dispatch_impl(data['x'], state[layer][:N], None)
            if data.get('out') is not None:
                data['out'].copy_(res)
                return data['out']
            return res
    return _skc_kernel_fn(data, state)
import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as _pipeline
import cutlass.utils.hopper_helpers as _sm90
from cutlass.cute.nvgpu import cpasync as _cpasync, warpgroup as _wgmma
from cutlass.cute.runtime import from_dlpack as _from_dlpack
from cutlass.memory import SmemAllocator as _SmemAllocator
from cutlass.tensor_utils import LayoutEnum as _LayoutEnum
_BIGM_BK = 64
_BIGM_SMEM = 232448

class _BigM:

    def __init__(self, tm: int, bn: int, cm: int=1, kp: int=1, tc: bool=False):
        assert tm in (128, 256) and bn % 16 == 0 and (bn <= 256) and (cm == 1 or kp == 1)
        self.tm, self.bn, self.cm, self.kp, self.tc = (tm, bn, cm, kp, tc)
        self.threads = 384
        self.epi_tile = (128, min(32, bn))
        self.epi_stage = 4 if kp == 1 else 1
        self.stages = (_BIGM_SMEM - 1024 - self.epi_tile[0] * self.epi_tile[1] * 2 * self.epi_stage) // ((tm + bn) * _BIGM_BK * 2)
        self.n_acc = tm * bn // 256
        self.n_own = -(-8 // kp)
        self.slot = 32 * self.n_acc * 4
        assert self.n_acc % 4 == 0 and (kp == 1 or ((kp - 1) * self.n_own + 8) * self.slot <= self.stages * (tm + bn) * _BIGM_BK * 2)

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, out: cute.Tensor, stream: _cuda.CUstream):
        bf16 = cutlass.BFloat16
        kmaj = cute.nvgpu.OperandMajorMode.K
        self.mma = _sm90.make_trivial_tiled_mma(bf16, bf16, kmaj, kmaj, cutlass.Float32, (2, 1, 1), tiler_mn=(64, self.bn))
        self.tile = (self.tm, self.bn, _BIGM_BK)
        self.lay_o = _LayoutEnum.from_tensor(out)
        sA = _sm90.make_smem_layout_a(_LayoutEnum.from_tensor(x), self.tile, bf16, self.stages)
        sB = _sm90.make_smem_layout_b(_LayoutEnum.from_tensor(w), self.tile, bf16, self.stages)
        sC = _sm90.make_smem_layout_epi(bf16, self.lay_o, self.epi_tile, self.epi_stage)
        opB = _cpasync.CopyBulkTensorTileG2SMulticastOp() if self.cm > 1 else _cpasync.CopyBulkTensorTileG2SOp()
        tma_a, tA = _cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileG2SOp(), x, cute.slice_(sA, (None, None, 0)), (self.tm, _BIGM_BK))
        tma_b, tB = _cpasync.make_tiled_tma_atom(opB, w, cute.slice_(sB, (None, None, 0)), (self.bn, _BIGM_BK), num_multicast=self.cm)
        tma_c, tC = _cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileS2GOp(), out, cute.slice_(sC, (None, None, 0)), self.epi_tile)

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 8]
            a: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sA)], 1024]
            b: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sB)], 1024]
            c: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sC)], 1024]
        self.storage = Storage
        gm = (cute.size(x, mode=[0]) + self.tm - 1) // self.tm
        gm = (gm + self.cm - 1) // self.cm * self.cm
        self.kernel(tma_a, tA, tma_b, tB, tma_c, tC, out, self.mma, sA, sB, sC).launch(grid=(gm, (cute.size(out, mode=[1]) + self.bn - 1) // self.bn, self.kp), block=(self.threads, 1, 1), cluster=None if self.nocl and self.cm == 1 and (self.kp == 1) else (self.cm, 1, self.kp), stream=stream)

    @cute.kernel
    def kernel(self, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom, mB: cute.Tensor, tma_c: cute.CopyAtom, mC: cute.Tensor, mO: cute.Tensor, mma: cute.TiledMma, sA_l: cute.ComposedLayout, sB_l: cute.ComposedLayout, sC_l: cute.ComposedLayout):
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp == 0:
            _cpasync.prefetch_descriptor(tma_a)
            _cpasync.prefetch_descriptor(tma_b)
            _cpasync.prefetch_descriptor(tma_c)
        cl = cute.make_layout((self.cm, 1, self.kp))
        cl_coord = cl.get_flat_coord(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
        mask_b = cute.make_layout_image_mask(cl, cl_coord, mode=0) if self.cm > 1 else 0
        tx = cute.size_in_bytes(cutlass.BFloat16, cute.slice_(sA_l, (None, None, 0))) + cute.size_in_bytes(cutlass.BFloat16, cute.slice_(sB_l, (None, None, 0)))
        st = _SmemAllocator().allocate(self.storage)
        if cutlass.const_expr(self.kp > 1):
            if tidx == 0:
                for i in cutlass.range_constexpr(8):
                    cute.arch.mbarrier_init(st.rbar.data_ptr() + i, 1)
        pipe = _pipeline.PipelineTmaAsync.create(barrier_storage=st.bars.data_ptr(), num_stages=self.stages, producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread), consumer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread, self.cm * 8), tx_count=tx, cta_layout_vmnk=cute.make_layout((1, self.cm, 1, self.kp)), defer_sync=True)
        _pipeline.pipeline_init_arrive(cluster_shape_mn=(self.cm, 1), is_relaxed=True)
        sA = st.a.get_tensor(sA_l.outer, swizzle=sA_l.inner)
        sB = st.b.get_tensor(sB_l.outer, swizzle=sB_l.inner)
        sC = st.c.get_tensor(sC_l.outer, swizzle=sC_l.inner)
        gA = cute.local_tile(mA, cute.slice_(self.tile, (None, 0, None)), (bx, None, 0))
        if cutlass.const_expr(self.tc):
            gB = cute.local_tile(mB, cute.slice_(self.tile, (0, None, None)), (None, 0, 0))
        else:
            gB = cute.local_tile(mB, cute.slice_(self.tile, (0, None, None)), (by, None, 0))
        gC = cute.local_tile(mC, cute.slice_(self.tile, (None, None, 0)), (bx, by, 0))
        tAsA, tAgA = _cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2))
        tBsB, tBgB = _cpasync.tma_partition(tma_b, cl_coord[0], cute.make_layout(self.cm), cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2))
        k_all = cute.size(gA, mode=[2])
        k_cnt = k_all // self.kp
        k_rem = k_all - k_cnt * self.kp
        k_beg = bz * k_cnt + (bz if bz < k_rem else k_rem)
        if bz < k_rem:
            k_cnt = k_cnt + 1
        k_w = k_beg + (by * k_all if self.tc else 0)
        wg = cute.arch.make_warp_uniform(tidx // 128)
        thr = mma.get_slice(tidx - 128)
        tCrA = mma.make_fragment_A(thr.partition_A(sA))
        tCrB = mma.make_fragment_B(thr.partition_B(sB))
        acc = cute.make_rmem_tensor(thr.partition_C(gC).shape, cutlass.Float32)
        _pipeline.pipeline_init_wait(cluster_shape_mn=(self.cm, 1))
        if wg == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp == 0:
                prod = _pipeline.make_pipeline_state(_pipeline.PipelineUserType.Producer, self.stages)
                for kt in range(k_cnt):
                    pipe.producer_acquire(prod)
                    bar = pipe.producer_get_barrier(prod)
                    cute.copy(tma_a, tAgA[None, k_beg + kt], tAsA[None, prod.index], tma_bar_ptr=bar)
                    cute.copy(tma_b, tBgB[None, k_w + kt], tBsB[None, prod.index], tma_bar_ptr=bar, mcast_mask=mask_b)
                    pipe.producer_commit(prod)
                    prod.advance()
                pipe.producer_tail(prod)
            if cutlass.const_expr(self.kp > 1):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
        else:
            cute.arch.setmaxregister_increase(232)
            rd = _pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer, self.stages)
            rl = _pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer, self.stages)
            nkb = cute.size(tCrA, mode=[2])
            acc.fill(0.0)
            mma.set(_wgmma.Field.ACCUMULATE, True)
            _wgmma.fence()
            pipe.consumer_wait(rd)
            for kb in cutlass.range_constexpr(nkb):
                cute.gemm(mma, acc, tCrA[None, None, kb, rd.index], tCrB[None, None, kb, rd.index], acc)
            _wgmma.commit_group()
            rd.advance()
            for kt in range(1, k_cnt):
                pipe.consumer_wait(rd)
                for kb in cutlass.range_constexpr(nkb):
                    cute.gemm(mma, acc, tCrA[None, None, kb, rd.index], tCrB[None, None, kb, rd.index], acc)
                _wgmma.commit_group()
                _wgmma.wait_group(1)
                pipe.consumer_release(rl)
                rl.advance()
                rd.advance()
            _wgmma.wait_group(0)
            pipe.consumer_release(rl)
            rl.advance()
            if cutlass.const_expr(self.kp > 1):
                n_acc = cute.size(acc)
                recv = (self.kp - 1) * self.n_own * self.slot
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                ring = cute.recast_ptr(st.a.data_ptr(), dtype=cutlass.Float32)
                lb = cute.arch.inline_ptx('mov.u32 {$w0}, {$r0};', write_only_types=[cutlass.Int32], read_only_args=[ring])
                wi = warp - 4
                lane = tidx % 32
                owner = wi * self.kp // 8
                li = wi - (owner * 8 + self.kp - 1) // self.kp
                if owner != bz:
                    stg = lb + recv + wi * self.slot
                    for j in cutlass.range_constexpr(n_acc // 4):
                        cute.arch.inline_ptx('st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};', read_only_args=[stg + j * 512 + lane * 16, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    cute.arch.sync_warp()
                    if lane == 0:
                        sp = bz - (1 if bz > owner else 0)
                        dst = cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Int32], read_only_args=[lb + (sp * self.n_own + li) * self.slot, owner])
                        rbar = cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Int32], read_only_args=[st.rbar.data_ptr() + li, owner])
                        cute.arch.inline_ptx('cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];', read_only_args=[dst, stg, cutlass.Int32(self.slot), rbar])
                        cute.arch.inline_ptx('cp.async.bulk.commit_group;')
                        cute.arch.inline_ptx('cp.async.bulk.wait_group.read 0;')
                else:
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(st.rbar.data_ptr() + li, (self.kp - 1) * self.slot)
                    cute.arch.mbarrier_wait(st.rbar.data_ptr() + li, 0)
                    for sp in cutlass.range_constexpr(self.kp - 1):
                        base = lb + (sp * self.n_own + li) * self.slot + lane * 16
                        for j in cutlass.range_constexpr(n_acc // 4):
                            v0, v1, v2, v3 = cute.arch.inline_ptx('ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];', write_only_types=[cutlass.Float32] * 4, read_only_args=[base + j * 512])
                            acc[4 * j] = acc[4 * j] + v0
                            acc[4 * j + 1] = acc[4 * j + 1] + v1
                            acc[4 * j + 2] = acc[4 * j + 2] + v2
                            acc[4 * j + 3] = acc[4 * j + 3] + v3
                    ldm = cute.size(mO, mode=[1])
                    nrow = cute.size(mO, mode=[0])
                    obase = mO.iterator.toint()
                    row0 = bx * self.tm + (wg - 1) * 64 + wi % 4 * 16 + lane // 4
                    col0 = by * self.bn + lane % 4 * 2
                    for p2 in cutlass.range_constexpr(n_acc // 2):
                        v1, v2, mi = (p2 % 2, p2 // 2 % (self.bn // 8), p2 // self.bn)
                        r = row0 + 128 * mi + 8 * v1
                        c = col0 + 8 * v2
                        pk = cute.arch.inline_ptx('cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Int32], read_only_args=[acc[2 * p2 + 1], acc[2 * p2]])
                        cute.arch.inline_ptx('st.global.b32 [{$r0}], {$r1};', read_only_args=[obase + cutlass.Int64(r * ldm + c) * 2, pk], predicate=(r < nrow) & (c < ldm))
            if cutlass.const_expr(self.kp == 1):
                r2s = cute.make_tiled_copy_S(_sm90.get_smem_store_op(self.lay_o, elem_ty_d=cutlass.BFloat16, elem_ty_acc=cutlass.Float32), cute.make_tiled_copy_C_atom(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.lay_o.is_m_major_c(), 4), cutlass.BFloat16), mma))
                thr_r2s = r2s.get_slice(tidx - 128)
                tRS_sD = thr_r2s.partition_D(sC)
                tRS_acc = r2s.retile(acc)
                rd_shape = cute.make_layout(cute.shape(thr_r2s.partition_S(sC))[:3]).shape
                rD = cute.make_rmem_tensor(rd_shape, cutlass.Float32)
                rDo = cute.make_rmem_tensor(rd_shape, cutlass.BFloat16)
                n_rd = cute.size(rD)
                gC_epi = cute.zipped_divide(gC, self.epi_tile)
                bSG_sD, bSG_gD = _cpasync.tma_partition(tma_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), gC_epi)
                epi_shape = gC_epi.shape[1]
                epi_order = cute.make_layout(epi_shape, stride=(epi_shape[1], 1))
                epi_bar = _pipeline.NamedBarrier(barrier_id=1, num_threads=256)
                store_pipe = _pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread, 256))
                for e in cutlass.range_constexpr(cute.size(gC_epi, mode=[1])):
                    for v in cutlass.range_constexpr(n_rd):
                        rD[v] = tRS_acc[e * n_rd + v]
                    rDo.store(rD.load().to(cutlass.BFloat16))
                    eb = e % self.epi_stage
                    cute.copy(r2s, rDo, tRS_sD[None, None, None, eb])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    epi_bar.arrive_and_wait()
                    if warp == 4:
                        cute.copy(tma_c, bSG_sD[None, eb], bSG_gD[None, epi_order.get_hier_coord(e)])
                        store_pipe.producer_commit()
                        store_pipe.producer_acquire()
                    epi_bar.arrive_and_wait()
                store_pipe.producer_tail()

def _bigm_ct(t: torch.Tensor):
    return _from_dlpack(t.unsqueeze(-1), assumed_align=16).mark_layout_dynamic(leading_dim=1)
BIGM_TABLE: dict[tuple[str, int], tuple[int, int, int, int, bool]] = {('qkv_gate', 128): (128, 96, 1, 4, False), ('pooler', 128): (128, 64, 1, 2, True), ('o', 128): (128, 64, 1, 1, True), ('o', 256): (128, 128, 2, 1, True), ('unpooler', 128): (128, 64, 1, 1, True), ('unpooler', 256): (128, 128, 2, 1, True), ('pooler', 256): (128, 64, 2, 1, True)}
_bigm_prepare_fn, _bigm_prev_kernel_fn = (prepare, kernel_fn)
_BIGM_COMPILED: dict = {}

def _bigm_tc(w: torch.Tensor, bn: int) -> torch.Tensor:
    n, k = w.shape
    return w.view(n // bn, bn, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)

def prepare(weights: Weights):
    state = _bigm_prepare_fn(weights)
    compiled = {}
    stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for (layer, m), cfg in BIGM_TABLE.items():
        w = state[layer]
        n, k = w.shape
        if w.dtype != torch.bfloat16 or w.data_ptr() % 16 or n % cfg[1] or k % (_BIGM_BK * cfg[3]) or m % cfg[0]:
            continue
        if cfg[4]:
            tk = f'{layer}_tc{cfg[1]}'
            if tk not in state:
                state[tk] = _bigm_tc(w, cfg[1])
            w = state[tk]
        key = (layer, m, cfg)
        if key not in _BIGM_COMPILED:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
            _BIGM_COMPILED[key] = cute.compile(_BigM(*cfg), _bigm_ct(x), _bigm_ct(w), _bigm_ct(out), stream)
        compiled[layer, m] = _BIGM_COMPILED[key]
    state['bigm'] = compiled
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    f = state['bigm'].get((layer, M))
    if f is None or N != state[layer].shape[0] or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _bigm_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _, bn, _, _, tc = BIGM_TABLE[layer, M]
    w = state[f'{layer}_tc{bn}'] if tc else state[layer]
    f(_bigm_ct(x), _bigm_ct(w), _bigm_ct(out), _cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return out
RT_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ float4 ldg_f4(const void* p) {\n  float4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint2 ldg_u2(const void* p) {\n  uint2 v;\n  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint4 ldg_w(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint4 ldg_x(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, const uint4& a, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");\n}\n__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {\n  unsigned v;\n  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\n__host__ __device__ constexpr int ilog2(int v) { return v <= 1 ? 0 : 1 + ilog2(v / 2); }\n\n// out[M][256] = X[M][8192] (BF16) @ W[256][8192]^T (FP32 as given), FP32 FMA; CTA b owns rows 2b, 2b + 1, whole K.\ntemplate <int M, int NT>\n__global__ void __launch_bounds__(NT) rt_ffma(const float* __restrict__ W, const u16* __restrict__ X, float* __restrict__ out) {\n  constexpr int K = 8192, N = 256, CH = K / 4 / NT, V = 2 * M, NW = NT / 32;\n  constexpr int VP = V <= 2 ? 2 : V <= 4 ? 4 : 8, SH = VP == 2 ? 4 : VP == 4 ? 3 : 2;\n  __shared__ float red[NW][VP];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * 2;\n  float4 w[2][CH];\n  uint2 xr[M][CH];\n#pragma unroll\n  for (int j = 0; j < CH; ++j)\n#pragma unroll\n    for (int r = 0; r < 2; ++r) w[r][j] = ldg_f4(W + (size_t)(r0 + r) * K + (tid + j * NT) * 4);\n#pragma unroll\n  for (int j = 0; j < CH; ++j)\n#pragma unroll\n    for (int m = 0; m < M; ++m) xr[m][j] = ldg_u2(X + (size_t)m * K + (tid + j * NT) * 4);\n  float v[VP];\n#pragma unroll\n  for (int i = 0; i < VP; ++i) v[i] = 0.f;\n#pragma unroll\n  for (int j = 0; j < CH; ++j)\n#pragma unroll\n    for (int m = 0; m < M; ++m) {\n      const float x0 = __uint_as_float(xr[m][j].x << 16), x1 = __uint_as_float(xr[m][j].x & 0xffff0000u);\n      const float x2 = __uint_as_float(xr[m][j].y << 16), x3 = __uint_as_float(xr[m][j].y & 0xffff0000u);\n#pragma unroll\n      for (int r = 0; r < 2; ++r) {\n        float a = v[r * M + m];\n        a = fmaf(w[r][j].x, x0, a); a = fmaf(w[r][j].y, x1, a); a = fmaf(w[r][j].z, x2, a); a = fmaf(w[r][j].w, x3, a);\n        v[r * M + m] = a;\n      }\n    }\n  // warp reduce-scatter: afterwards lane L holds the warp sum of value L >> SH\n#pragma unroll\n  for (int n = VP, o = 16; n > 1; n >>= 1, o >>= 1) {\n    const bool up = lane & o;\n#pragma unroll\n    for (int i = 0; i < n / 2; ++i) {\n      const float send = up ? v[i] : v[i + n / 2], keep = up ? v[i + n / 2] : v[i];\n      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);\n    }\n  }\n  float s = v[0];\n#pragma unroll\n  for (int o = 16 / VP; o >= 1; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);\n  if ((lane & ((1 << SH) - 1)) == 0) red[warp][lane >> SH] = s;\n  __syncthreads();\n  if (tid < V) {\n    float t = 0.f;\n#pragma unroll\n    for (int i = 0; i < NW; ++i) t += red[i][tid];\n    const int r = tid / M, m = tid - r * M;\n    out[(size_t)m * N + r0 + r] = t;\n  }\n}\n\n// out[M][256] = X @ (W_hi + W_lo)^T on mma.sync, K split in KP parts merged by red.add (see the notes above).\n// W: _rt_pack layout [16 tiles][128 chunks of 64 columns][4 k16 steps][hi, lo][32 lanes] uint4 = lane (g, t)\'s A\n// fragment, physical columns 64q + 16t + 4s + {0,1 | 2,3}; the B fragment (x) uses the same K permutation, so lane t\'s x\n// columns of a chunk are 16t .. 16t + 15 (two 16-B loads). Grid (256 / 16 TR) * TGN * KP; block 32 (NWC + 1): consumer\n// warp w owns tile w % TR and chunks (w / TR) * CPW .. + CPW - 1 of its K part; warp NWC zeroes / waits (KP > 1).\ntemplate <int TR, int G, int KP, int NWC>\n__global__ void __launch_bounds__(32 * (NWC + 1)) rt_mma(const uint4* __restrict__ W, const u16* __restrict__ X,\n    float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {\n  constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, KSPLIT = NWC / TR, CPW = NQ / KSPLIT, NT = 32 * (NWC + 1);\n  constexpr int NA = G == 1 ? 2 : 1, RP = 20;  // NA: one token group -> two accumulator chains (MMA latency)\n  static_assert(NWC % TR == 0 && NQ % KSPLIT == 0 && (KP & (KP - 1)) == 0, "config");\n  extern __shared__ __align__(16) float red[];  // [NWC][G][8 tokens][RP] partial sums\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rg = cid / TGN;\n  const int t0 = tg * 8 * G, mloc = min(8 * G, M - t0), r0 = rg * TR * 16;\n  if (warp < NWC) {\n    const int ti = warp % TR, ks = warp / TR, g8 = lane >> 2, t4 = lane & 3, q0 = kp * NQ + ks * CPW;\n    uint4 a[CPW][4][2], xa[CPW][G], xb[CPW][G];\n#pragma unroll\n    for (int c = 0; c < CPW; ++c)\n#pragma unroll\n      for (int s = 0; s < 4; ++s)\n#pragma unroll\n        for (int h = 0; h < 2; ++h) a[c][s][h] = ldg_w(W + ((((size_t)(rg * TR + ti) * 128 + q0 + c) * 4 + s) * 2 + h) * 32 + lane);\n#pragma unroll\n    for (int c = 0; c < CPW; ++c)\n#pragma unroll\n      for (int g = 0; g < G; ++g) {\n        const int tk = g * 8 + g8;\n        if (tk < mloc) {\n          const u16* p = X + (size_t)(t0 + tk) * K + (q0 + c) * 64 + t4 * 16;\n          xa[c][g] = ldg_x(p); xb[c][g] = ldg_x(p + 8);\n        } else {\n          xa[c][g] = make_uint4(0, 0, 0, 0); xb[c][g] = xa[c][g];\n        }\n      }\n    u32 dep = 0;  // every MMA input depends on every load through a runtime zero: all loads issue first\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n#pragma unroll\n      for (int s = 0; s < 4; ++s) dep ^= a[c][s][0].x ^ a[c][s][1].x;\n#pragma unroll\n      for (int g = 0; g < G; ++g) dep ^= xa[c][g].x ^ xb[c][g].x;\n    }\n    dep &= (u32)M >> 24;\n    float acc[NA][G][4];\n#pragma unroll\n    for (int n = 0; n < NA; ++n)\n#pragma unroll\n      for (int g = 0; g < G; ++g) acc[n][g][0] = acc[n][g][1] = acc[n][g][2] = acc[n][g][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c)\n#pragma unroll\n      for (int g = 0; g < G; ++g) {\n        xa[c][g].x ^= dep; xb[c][g].x ^= dep;\n#pragma unroll\n        for (int s = 0; s < 4; ++s) {\n          const uint4& xv = s < 2 ? xa[c][g] : xb[c][g];\n          const u32 b0 = pick(xv, (2 * s) & 3), b1 = pick(xv, (2 * s + 1) & 3);\n          mma(acc[s % NA][g], a[c][s][0], b0, b1);\n          mma(acc[s % NA][g], a[c][s][1], b0, b1);\n        }\n      }\n#pragma unroll\n    for (int g = 0; g < G; ++g) {  // D fragment (rows g8 / g8 + 8, tokens 2 t4 / 2 t4 + 1) -> [token][row]\n      float* rp = red + ((warp * G + g) * 8 + 2 * t4) * RP + g8;\n      float v0 = acc[0][g][0], v1 = acc[0][g][1], v2 = acc[0][g][2], v3 = acc[0][g][3];\n      if (NA == 2) { v0 += acc[NA - 1][g][0]; v1 += acc[NA - 1][g][1]; v2 += acc[NA - 1][g][2]; v3 += acc[NA - 1][g][3]; }\n      rp[0] = v0; rp[RP] = v1; rp[8] = v2; rp[RP + 8] = v3;\n    }\n  } else if (KP > 1) {\n    // ticket t on cnt[cid]: every call adds exactly KP per cid, so t / KP + 1 is this call\'s count. The first ticket\n    // holder of the group (t % KP == 0, a running CTA) zeroes the out block and publishes it; the others wait for it.\n    unsigned tk = 0;\n    if (lane == 0) tk = atomicAdd(cnt + cid, 1u);\n    tk = __shfl_sync(0xffffffffu, tk, 0);\n    const unsigned want = tk / KP + 1;\n    if (tk % KP == 0) {\n      for (int e = lane; e < mloc * TR * 4; e += 32) {\n        const int m = e / (TR * 4), q = e - m * TR * 4;\n        *reinterpret_cast<float4*>(out + (size_t)(t0 + m) * N + r0 + q * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n      }\n      asm volatile("bar.sync 15, 32;" ::: "memory");  // zeros, then lane 0\'s cumulative release (lt9: no per-lane fence)\n      if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");\n    } else if (lane == 0) {  // compared modulo 2^(32 - log2 KP), the ring the ticket epoch lives in (wrap-safe)\n      while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}\n    }\n  }\n  __syncthreads();\n  for (int it = tid; it < TR * G * 32; it += NT) {  // item = (tile i, group g, token u, row quad r4)\n    const int r4 = it & 3, u = (it >> 2) & 7, g = (it >> 5) % G, i = (it >> 5) / G, tok = g * 8 + u;\n    if (tok >= mloc) continue;\n    float v[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int k2 = 0; k2 < KSPLIT; ++k2) {\n      const float4 q = *reinterpret_cast<const float4*>(red + (((k2 * TR + i) * G + g) * 8 + u) * RP + r4 * 4);\n      v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;\n    }\n    float* p = out + (size_t)(t0 + tok) * N + r0 + i * 16 + r4 * 4;\n    if (KP > 1) red_v4(p, v[0], v[1], v[2], v[3]);\n    else *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);\n  }\n}\n'

def _wg_mma_src(n: int) -> str:
    nreg = n // 2
    regs = ', '.join((f'%{i}' for i in range(nreg)))
    outs = ', '.join((f'"+f"(d[{i}])' for i in range(nreg)))
    return f'template <> struct WG<{n}> {{\n  static __device__ __forceinline__ void mma(float* d, unsigned long long da, unsigned long long db) {{\n    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n                 : {outs}\n                 : "l"(da), "l"(db), "r"(1));\n  }}\n}};\n'
RT_WG_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n.reg .pred p;\\nW%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void cp16(u32 dst, const void* src, u32 src_bytes) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");\n}\n__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");\n}\n__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {\n  unsigned v;\n  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\n__host__ __device__ constexpr int ilog2(int v) { return v <= 1 ? 0 : 1 + ilog2(v / 2); }\n__device__ __forceinline__ unsigned long long opaque64(unsigned long long v) {  // keeps ptxas from recomputing it later\n  unsigned long long r;\n  asm volatile("mov.b64 %0, %1;" : "=l"(r) : "l"(v));\n  return r;\n}\n// 128B-swizzled K-major operand descriptor: start >> 4, LBO 16 B (unused here), SBO 1024 B (8-row groups), 128B swizzle\n__device__ __forceinline__ unsigned long long sw128(u32 saddr) {\n  return (unsigned long long)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n}\ntemplate <int NN> struct WG;\n' + ''.join((_wg_mma_src(n) for n in (16, 32, 64, 128, 256))) + '\n// out[M][256] = X @ (W_hi + W_lo)^T, 33-256 tokens (see the notes above). Wimg: _rt_wgpack images [4 row tiles][128\n// chunks of 64 columns][hi, lo][8 KB]; x tile r\'s 16-B piece c at r * 128 + ((c ^ (r & 7)) << 4) (128B swizzle).\n// Grid 4 * TGN * KP, block 160: warps 0-3 = the wgmma warpgroup, warp 4 = ticket / zeroing / flag wait.\ntemplate <int T, int KP>\n__global__ void __launch_bounds__(160) rt_wg(const unsigned char* __restrict__ Wimg, const u16* __restrict__ X,\n    float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {\n  constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, AB = 8192, SB = 2 * AB + T * 128, RPW = 68;\n  static_assert(NQ <= 8 && (KP & (KP - 1)) == 0, "wait_group immediates; power-of-two K parts (epoch compare)");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ __align__(8) unsigned long long wbar[NQ];\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rt = cid / TGN;\n  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;\n  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;\n  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));\n  if (tid == 0) {\n    for (int j = 0; j < NQ; ++j) mbar_init(smem_u32(&wbar[j]), 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    for (int j = 0; j < NQ; ++j) {\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&wbar[j])), "r"(2 * AB) : "memory");\n#pragma unroll\n      for (int h = 0; h < 2; ++h)\n        bulk_g2s(sbase + j * SB + h * AB, Wimg + ((size_t)((rt * 128 + kp * NQ + j) * 2 + h)) * AB, AB, smem_u32(&wbar[j]));\n    }\n  }\n  if (warp == 4) {  // the group\'s first ticket holder zeroes this block of out and publishes it; the others wait for it\n    if (KP > 1) {\n      unsigned tk = 0;\n      if (lane == 0) tk = atomicAdd(cnt + cid, 1u);\n      tk = __shfl_sync(0xffffffffu, tk, 0);\n      const unsigned want = tk / KP + 1;\n      if (tk % KP == 0) {\n        for (int e = lane; e < mloc * 16; e += 32)\n          *reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n        asm volatile("bar.sync 15, 32;" ::: "memory");  // zeros, then lane 0\'s cumulative release (lt9: no per-lane fence)\n        if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");\n      } else if (lane == 0) {\n        while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}\n      }\n    }\n  } else {\n    for (int j = 0; j < NQ; ++j) {  // x chunk j -> its swizzled [T][64] tile, one cp.async group per chunk\n      for (int u = tid; u < T * 8; u += 128) {\n        const int r = u >> 3, c = u & 7;\n        const bool ok = r < mloc;\n        cp16(sbase + j * SB + 2 * AB + r * 128 + ((c ^ (r & 7)) << 4),\n             X + (size_t)(t0 + (ok ? r : 0)) * K + kp * KC + j * 64 + c * 8, ok ? 16u : 0u);\n      }\n      asm volatile("cp.async.commit_group;" ::: "memory");\n    }\n    unsigned long long da[NQ][4][2], db[NQ][4];\n    const unsigned long long d0 = sw128(sbase);\n#pragma unroll\n    for (int j = 0; j < NQ; ++j)\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        db[j][s] = opaque64(d0 + ((j * SB + 2 * AB + s * 32) >> 4));\n#pragma unroll\n        for (int h = 0; h < 2; ++h) da[j][s][h] = opaque64(d0 + ((j * SB + h * AB + s * 32) >> 4));\n      }\n    float d[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) d[i] = 0.f;\n#pragma unroll\n    for (int j = 0; j < NQ; ++j) {\n      switch (NQ - 1 - j) {  // this thread\'s x copies of chunk j are done\n        case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;\n        case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;\n        case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;\n        case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;\n        case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;\n        case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;\n        case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;\n        default: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;\n      }\n      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // cp.async (generic proxy) -> wgmma (async proxy)\n      asm volatile("bar.sync 1, 128;" ::: "memory");\n      mbar_wait(smem_u32(&wbar[j]), 0);\n      if (j == 0) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n      for (int s = 0; s < 4; ++s)\n#pragma unroll\n        for (int h = 0; h < 2; ++h) WG<T>::mma(d, da[j][s][h], db[j][s]);\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    asm volatile("bar.sync 1, 128;" ::: "memory");  // operands no longer read: the ring holds the transpose\n    float* P = reinterpret_cast<float*>(sgen);\n    const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);  // D fragment: rows rw / rw + 8, tokens cb / cb + 1\n#pragma unroll\n    for (int jn = 0; jn < T / 8; ++jn) {\n      float* p = P + (jn * 8 + cb) * RPW + rw;\n      p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];\n    }\n  }\n  __syncthreads();  // transposed partials in shared memory; this group\'s out block is zeroed / visible\n  const float* P = reinterpret_cast<const float*>(sgen);\n  for (int e = tid; e < mloc * 16; e += 160) {\n    const float4 v = *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4);\n    float* o = out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4;\n    if (KP > 1) red_v4(o, v.x, v.y, v.z, v.w);\n    else *reinterpret_cast<float4*>(o) = v;\n  }\n}\n'
RT_WR_SRC = RT_WG_SRC[:RT_WG_SRC.index('// out[M][256] = X @ (W_hi + W_lo)^T, 33-256 tokens')] + '\nstruct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\n// Grid 4 * TGN * KP in clusters of 2 (K parts kp, kp ^ 1), block 192: warps 0-3 = the wgmma warpgroup, warp 4 = loads,\n// warp 5 = rt_wg\'s ticket / zeroing / flag protocol. tmx: TMA descriptor of X [M][8192] BF16 (T x 64 boxes, 128B swizzle,\n// rows past M read as zeros).\ntemplate <int T, int KP, int S>\n__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(192, 1) rt_wr(const unsigned char* __restrict__ Wimg,\n    const __grid_constant__ TMap tmx, float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag,\n    int M, int TGN) {\n  constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, AB = 8192, XB = T * 128, SB = 2 * AB + XB, RPW = 68;\n  constexpr int HB = T / 2 * RPW * 4, NCP = 4, CB = HB / NCP;  // half of the padded transpose, sent as NCP bulk copies\n  static_assert((KP & (KP - 1)) == 0 && KP >= 2 && SB % 1024 == 0 && T * RPW * 4 <= S * SB && HB % (16 * NCP) == 0, "config");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S], rbar;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rt = cid / TGN, rank = kp & 1;\n  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;\n  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;\n  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));\n  if (tid == 0) {\n    for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 128); }\n    mbar_init(smem_u32(&rbar), 1);\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&rbar)), "r"(HB) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // waited for before the pair exchange\n  if (warp == 4) {\n    if (lane == 0) {\n      const unsigned char* wsrc = Wimg + ((size_t)rt * 128 + kp * NQ) * 2 * AB;\n      for (int j = 0; j < NQ; ++j) {\n        const int s = j % S;\n        if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);\n        const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");\n        bulk_g2s(st, wsrc + (size_t)j * 2 * AB, 2 * AB, fb);  // hi + lo images of these 64 columns are adjacent\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(st + 2 * AB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(t0), "r"(fb)\n                     : "memory");\n      }\n    }\n  } else if (warp == 5) {  // the group\'s first ticket holder zeroes this block of out and publishes it; the others wait for it\n    unsigned tk = 0;\n    if (lane == 0) tk = atomicAdd(cnt + cid, 1u);\n    tk = __shfl_sync(0xffffffffu, tk, 0);\n    const unsigned want = tk / KP + 1;\n    if (tk % KP == 0) {\n      for (int e = lane; e < mloc * 16; e += 32)\n        *reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n      asm volatile("bar.sync 15, 32;" ::: "memory");  // zeros, then lane 0\'s cumulative release (lt9: no per-lane fence)\n      if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");\n    } else if (lane == 0) {\n      while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}\n    }\n  } else {\n    float d[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) d[i] = 0.f;\n    const unsigned long long d0 = sw128(sbase);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    for (int j = 0; j < NQ; ++j) {\n      const int s = j % S;\n      mbar_wait(smem_u32(&full[s]), (j / S) & 1);\n      const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + ((2 * AB) >> 4);\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        WG<T>::mma(d, da + 2 * k, db + 2 * k);\n        WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));  // every consumer thread (count 128)\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    asm volatile("bar.sync 1, 128;" ::: "memory");  // operands no longer read and every load landed: the ring holds the transpose\n    float* P = reinterpret_cast<float*>(sgen);\n    const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);\n#pragma unroll\n    for (int jn = 0; jn < T / 8; ++jn) {\n      float* p = P + (jn * 8 + cb) * RPW + rw;\n      p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the transpose (generic) -> the pair copy\'s reads\n  }\n  __syncthreads();  // transposed partial in shared memory; this group\'s out block is zeroed / visible\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // the partner\'s receive mbarrier is initialized\n  const int own0 = rank * (T / 2), send0 = (T / 2) - own0;\n  if (tid < NCP) {\n    u32 dst, rb;\n    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sbase + S * SB + tid * CB), "r"(rank ^ 1));\n    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&rbar)), "r"(rank ^ 1));\n    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                 :: "r"(dst), "r"(sbase + send0 * RPW * 4 + tid * CB), "r"(CB), "r"(rb) : "memory");\n    asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n  }\n  mbar_wait(smem_u32(&rbar), 0);  // the partner\'s half of my tokens landed (it waits for mine: neither exits early)\n  const float* P = reinterpret_cast<const float*>(sgen);\n  const float* R = reinterpret_cast<const float*>(sgen + S * SB);\n  const int nown = max(0, min(T / 2, mloc - own0));\n  for (int e = tid; e < nown * 16; e += 192) {\n    const float4 a = *reinterpret_cast<const float4*>(P + (own0 + (e >> 4)) * RPW + (e & 15) * 4);\n    const float4 b = *reinterpret_cast<const float4*>(R + (e >> 4) * RPW + (e & 15) * 4);\n    red_v4(out + (size_t)(t0 + own0 + (e >> 4)) * N + r0 + (e & 15) * 4, a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);\n  }\n  if (tid < NCP) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // my transpose stays until copied\n}\n'
RT_WP_SRC = RT_WR_SRC[:RT_WR_SRC.index('// Grid 4 * TGN * KP in clusters of 2')] + '\n// The pair exchange in register-fragment order: each warpgroup thread stores the D fragments of the partner-owned token\n// half as float4s ([jn][thread] order) into the free ring, one bulk DSMEM copy per quarter sends them to the partner,\n// which adds them into its own fragments thread for thread and transposes only the half it owns.\ntemplate <int T, int OWNJ>\n__device__ __forceinline__ void wp_exchange(float (&d)[T / 2], float4* S, const float4* R, int tid, u32 rbar) {\n  constexpr int HJ = T / 16, SENDJ = HJ - OWNJ;  // fragments per half; OWNJ = first owned jn (0 or HJ)\n#pragma unroll\n  for (int jj = 0; jj < HJ; ++jj) {\n    const int jn = SENDJ + jj;\n    S[jj * 128 + tid] = make_float4(d[4 * jn], d[4 * jn + 1], d[4 * jn + 2], d[4 * jn + 3]);  // [jn][thread]: conflict-free\n  }\n}\ntemplate <int T, int OWNJ>\n__device__ __forceinline__ void wp_add(float (&d)[T / 2], const float4* R, int tid) {\n  constexpr int HJ = T / 16;\n#pragma unroll\n  for (int jj = 0; jj < HJ; ++jj) {\n    const int jn = OWNJ + jj;\n    const float4 b = R[jj * 128 + tid];\n    d[4 * jn] += b.x; d[4 * jn + 1] += b.y; d[4 * jn + 2] += b.z; d[4 * jn + 3] += b.w;\n  }\n}\ntemplate <int T, int OWNJ>\n__device__ __forceinline__ void wp_transpose(const float (&d)[T / 2], float* P, int warp, int lane) {\n  constexpr int HJ = T / 16, RPW = 68;\n  const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);\n#pragma unroll\n  for (int jj = 0; jj < HJ; ++jj) {\n    const int jn = OWNJ + jj;\n    float* p = P + (jj * 8 + cb) * RPW + rw;\n    p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];\n  }\n}\ntemplate <int T, int KP, int S>\n__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(192, 1) rt_wp(const unsigned char* __restrict__ Wimg,\n    const __grid_constant__ TMap tmx, float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag,\n    int M, int TGN) {\n  constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, AB = 8192, XB = T * 128, SB = 2 * AB + XB, RPW = 68;\n  constexpr int HB = T * 128, NCP = 4, CB = HB / NCP, PO = HB;  // fragments sent (bytes); P after the send buffer\n  static_assert((KP & (KP - 1)) == 0 && KP >= 2 && SB % 1024 == 0 && PO + T / 2 * RPW * 4 <= S * SB && CB % 16 == 0, "config");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S], rbar;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rt = cid / TGN, rank = kp & 1;\n  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;\n  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;\n  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));\n  if (tid == 0) {\n    for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 128); }\n    mbar_init(smem_u32(&rbar), 1);\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&rbar)), "r"(HB) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // waited for before the pair exchange\n  if (warp == 4) {\n    if (lane == 0) {\n      const unsigned char* wsrc = Wimg + ((size_t)rt * 128 + kp * NQ) * 2 * AB;\n      for (int j = 0; j < NQ; ++j) {\n        const int s = j % S;\n        if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);\n        const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");\n        bulk_g2s(st, wsrc + (size_t)j * 2 * AB, 2 * AB, fb);\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(st + 2 * AB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(t0), "r"(fb)\n                     : "memory");\n      }\n    }\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  } else if (warp == 5) {\n    unsigned tk = 0;\n    if (lane == 0) tk = atomicAdd(cnt + cid, 1u);\n    tk = __shfl_sync(0xffffffffu, tk, 0);\n    const unsigned want = tk / KP + 1;\n    if (tk % KP == 0) {\n      for (int e = lane; e < mloc * 16; e += 32)\n        *reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n      asm volatile("bar.sync 15, 32;" ::: "memory");  // zeros, then lane 0\'s cumulative release (lt9: no per-lane fence)\n      if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");\n    } else if (lane == 0) {\n      while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}\n    }\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  } else {\n    float d[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) d[i] = 0.f;\n    const unsigned long long d0 = sw128(sbase);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    for (int j = 0; j < NQ; ++j) {\n      const int s = j % S;\n      mbar_wait(smem_u32(&full[s]), (j / S) & 1);\n      const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + ((2 * AB) >> 4);\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        WG<T>::mma(d, da + 2 * k, db + 2 * k);\n        WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));  // every consumer thread (count 128)\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    asm volatile("bar.sync 1, 128;" ::: "memory");  // operands no longer read and every load landed: the ring is free\n    float4* SND = reinterpret_cast<float4*>(sgen);\n    const float4* RCV = reinterpret_cast<const float4*>(sgen + S * SB);\n    if (rank == 0) wp_exchange<T, 0>(d, SND, RCV, tid, 0); else wp_exchange<T, T / 16>(d, SND, RCV, tid, 0);\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // fragment stores (generic) -> the pair copy\'s reads\n    asm volatile("bar.sync 1, 128;" ::: "memory");\n    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // the partner\'s receive mbarrier is initialized\n    if (tid < NCP) {\n      u32 dst, rb;\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sbase + S * SB + tid * CB), "r"(rank ^ 1));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&rbar)), "r"(rank ^ 1));\n      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                   :: "r"(dst), "r"(sbase + tid * CB), "r"(CB), "r"(rb) : "memory");\n      asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n    }\n    mbar_wait(smem_u32(&rbar), 0);  // the partner\'s fragments of my tokens landed (it waits for mine: neither exits early)\n    float* P = reinterpret_cast<float*>(sgen + PO);\n    if (rank == 0) { wp_add<T, 0>(d, RCV, tid); wp_transpose<T, 0>(d, P, warp, lane); }\n    else { wp_add<T, T / 16>(d, RCV, tid); wp_transpose<T, T / 16>(d, P, warp, lane); }\n  }\n  __syncthreads();  // my owned half (summed with the partner\'s) transposed; this group\'s out block is zeroed / visible\n  const int own0 = rank * (T / 2);\n  const float* P = reinterpret_cast<const float*>(sgen + PO);\n  const int nown = max(0, min(T / 2, mloc - own0));\n  for (int e = tid; e < nown * 16; e += 192) {\n    const float4 a = *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4);\n    red_v4(out + (size_t)(t0 + own0 + (e >> 4)) * N + r0 + (e & 15) * 4, a.x, a.y, a.z, a.w);\n  }\n  if (tid < NCP) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // my fragments stay until copied\n}\n'
RT_FFMA_MAX_M = 4
RT_FFMA_THREADS = 1024
RT_MMA_MAX_M = 16
RT_WR_MIN_M = 33
RT_WR_STAGES = {64: 4, 128: 4, 256: 3}
RT_MAX_M = 256
RT_WG_KP = 32
RT_WG_TILES = (32, 64, 128, 256)
RT_TABLE: dict[int, tuple[int, int, int]] = {1: (2, 16, 16), 2: (2, 16, 16)}
_RT_KERNELS: dict[str, object] = {}

def _rt_kernel(name: str, smem: int=0):
    k = _RT_KERNELS.get(name)
    if k is None:
        if name.startswith('rt_wg'):
            k = _farm_ck(RT_WG_SRC, name, compute_capability='90a')
        elif name.startswith('rt_wr'):
            k = _farm_ck(RT_WR_SRC, name, compute_capability='90a')
        elif name.startswith('rt_wp'):
            k = _farm_ck(RT_WP_SRC, name, compute_capability='90a')
        else:
            k = _farm_ck(RT_SRC, name)
        _RT_KERNELS[name] = k
    if smem >= 48 * 1024 and smem > k._max_shared_mem_bytes:
        k.set_shared_memory_config(smem)
    return k

def _rt_pack(w32: torch.Tensor) -> torch.Tensor:
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)

    def lay(h):
        v = h.view(torch.int16).to(torch.int64) & 65535
        v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).reshape(16, 128, 4, 32, 4, 2)
        return v[..., 0] | v[..., 1] << 16
    return _wrap32(torch.stack([lay(hi), lay(lo)], 3)).contiguous()

def _rt_wgpack(w32: torch.Tensor) -> torch.Tensor:
    hi = w32.to(torch.bfloat16)
    lo = (w32 - hi.float()).to(torch.bfloat16)
    r = torch.arange(64, device=w32.device)
    idx = (torch.arange(8, device=w32.device)[None, :] ^ r[:, None] & 7)[None, None, :, :, None].expand(4, 128, 64, 8, 8)

    def img(h):
        return torch.gather(h.view(4, 64, 128, 8, 8).permute(0, 2, 1, 3, 4), 3, idx)
    return torch.stack([img(hi), img(lo)], 2).contiguous().view(torch.uint8)

def _rt_wg_t(m: int) -> int:
    return next((t for t in RT_WG_TILES if m <= t))

def _rt_wg_smem(t: int) -> int:
    return 8192 // RT_WG_KP // 64 * (16384 + t * 128) + 1024

def _rt_wr_smem(t: int) -> int:
    return RT_WR_STAGES[t] * (16384 + t * 128) + 1024 + t // 2 * 68 * 4
RT_WP_TILES = {128: 4}

def _rt_wp_smem(t: int) -> int:
    return RT_WP_TILES[t] * (16384 + t * 128) + t * 128 + 1024

def _rt_x_tmap(x: torch.Tensor, t: int):
    m, k = x.shape
    err, tm = _cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _cuda.cuuint32_t(2), x.data_ptr(), [_cuda.cuuint64_t(k), _cuda.cuuint64_t(m)], [_cuda.cuuint64_t(k * 2)], [_cuda.cuuint32_t(64), _cuda.cuuint32_t(t)], [_cuda.cuuint32_t(1), _cuda.cuuint32_t(1)], _cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, _cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, _cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B, _cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != _cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuTensorMapEncodeTiled: {err}')
    return (ctypes.c_uint8 * 128).from_buffer_copy(ctypes.string_at(tm.getPtr(), 128))

def _rt_wr_launch(img: torch.Tensor, x: torch.Tensor, out: torch.Tensor, cnt: torch.Tensor, flag: torch.Tensor, t: int) -> None:
    m = x.shape[0]
    tgn = (m + t - 1) // t
    k = _rt_kernel(f'rt_wr<{t}, {RT_WG_KP}, {RT_WR_STAGES[t]}>', _rt_wr_smem(t))
    args = [ctypes.c_void_p(img.data_ptr()), _rt_x_tmap(x, t), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(m), ctypes.c_int(tgn)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func, 4 * tgn * RT_WG_KP, 1, 1, 192, 1, 1, _rt_wr_smem(t), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wr: {rc}')

def _rt_wp_launch(img: torch.Tensor, x: torch.Tensor, out: torch.Tensor, cnt: torch.Tensor, flag: torch.Tensor, t: int) -> None:
    m = x.shape[0]
    tgn = (m + t - 1) // t
    k = _rt_kernel(f'rt_wp<{t}, {RT_WG_KP}, {RT_WP_TILES[t]}>', _rt_wp_smem(t))
    args = [ctypes.c_void_p(img.data_ptr()), _rt_x_tmap(x, t), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(m), ctypes.c_int(tgn)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func, 4 * tgn * RT_WG_KP, 1, 1, 192, 1, 1, _rt_wp_smem(t), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wp: {rc}')

def _rt_group(m: int) -> int:
    return 1 if m <= 8 else 2

def _rt_prepare(weights: Weights) -> dict:
    w = weights['router']
    rt = {'w32': w.contiguous()}
    if w.dtype != torch.float32 or tuple(w.shape) != (256, 8192) or w.data_ptr() % 16:
        return rt
    rt['pk'] = _rt_pack(rt['w32'])
    for g, (tr, kp, nwc) in RT_TABLE.items():
        rt[g] = (torch.zeros(4096, dtype=torch.int32, device=w.device), torch.zeros(4096, dtype=torch.int32, device=w.device))
        _rt_kernel(f'rt_mma<{tr}, {g}, {kp}, {nwc}>', nwc * g * 8 * 20 * 4)
    for m in range(1, RT_FFMA_MAX_M + 1):
        _rt_kernel(f'rt_ffma<{m}, {RT_FFMA_THREADS}>')
    rt['img'] = _rt_wgpack(rt['w32'])
    for t in RT_WG_TILES:
        rt[f'wg{t}'] = (torch.zeros(4096, dtype=torch.int32, device=w.device), torch.zeros(4096, dtype=torch.int32, device=w.device))
        _rt_kernel(f'rt_wg<{t}, {RT_WG_KP}>', _rt_wg_smem(t))
    for t in RT_WR_STAGES:
        rt[f'wr{t}'] = (torch.zeros(4096, dtype=torch.int32, device=w.device), torch.zeros(4096, dtype=torch.int32, device=w.device))
        _rt_kernel(f'rt_wr<{t}, {RT_WG_KP}, {RT_WR_STAGES[t]}>', _rt_wr_smem(t))
    for t in RT_WP_TILES:
        rt[f'wp{t}'] = (torch.zeros(4096, dtype=torch.int32, device=w.device), torch.zeros(4096, dtype=torch.int32, device=w.device))
        _rt_kernel(f'rt_wp<{t}, {RT_WG_KP}, {RT_WP_TILES[t]}>', _rt_wp_smem(t))
    return rt
_rt_prev_prepare_fn = prepare

def prepare(weights: Weights):
    state = _rt_prev_prepare_fn(weights)
    state['rt'] = _rt_prepare(weights)
    torch.cuda.synchronize()
    return state
_rt_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    x = data['x']
    M = cfg['m']
    rt = state.get('rt', {})
    if cfg['layer'] != 'router' or M > RT_MAX_M or 'pk' not in rt or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _rt_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.float32 and (tuple(given.shape) == (M, 256)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
    if M <= RT_FFMA_MAX_M:
        _rt_kernel(f'rt_ffma<{M}, {RT_FFMA_THREADS}>')(grid=(128, 1, 1), block=(RT_FFMA_THREADS, 1, 1), args=[rt['w32'], x, out])
        return out
    if M >= RT_WR_MIN_M:
        t = _rt_wg_t(M)
        if t in RT_WP_TILES:
            cnt, flag = rt[f'wp{t}']
            _rt_wp_launch(rt['img'], x, out, cnt, flag, t)
            return out
        cnt, flag = rt[f'wr{t}']
        _rt_wr_launch(rt['img'], x, out, cnt, flag, t)
        return out
    if M > RT_MMA_MAX_M:
        t = _rt_wg_t(M)
        cnt, flag = rt[f'wg{t}']
        _rt_kernel(f'rt_wg<{t}, {RT_WG_KP}>', _rt_wg_smem(t))(grid=(4 * RT_WG_KP, 1, 1), block=(160, 1, 1), args=[rt['img'], x, out, cnt, flag, M, 1], shared_mem=_rt_wg_smem(t))
        return out
    g = _rt_group(M)
    tr, kp, nwc = RT_TABLE[g]
    tgn = (M + 8 * g - 1) // (8 * g)
    cnt, flag = rt[g]
    smem = nwc * g * 8 * 20 * 4
    _rt_kernel(f'rt_mma<{tr}, {g}, {kp}, {nwc}>', smem)(grid=(256 // (16 * tr) * tgn * kp, 1, 1), block=(32 * (nwc + 1), 1, 1), args=[rt['pk'], x, out, cnt, flag, M, tgn], shared_mem=smem)
    return out
SKD_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mma(float* c, const uint4& a, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void st_bf16(u16* p, float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); *p = r; }\n__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n.reg .pred p;\\nW%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ void st_peer4(u32 a, u32 rank, const float4& v) {\n  u32 r;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));\n  asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(r), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n}\n__device__ __forceinline__ void store4(u16* __restrict__ OUT, int sl, int G, int T0, int M, int N, const float4& v) {\n  // slot sl = (tile * G + g) * 32 + l holds rows 16 (T0 + tile) + l / 4 (+ 8) for tokens 8 g + 2 (l & 3) (+ 1)\n  const int l = sl & 31, tg = sl >> 5, tile = tg / G, g = tg - tile * G;\n  const int f = (T0 + tile) * 16 + (l >> 2), tk = g * 8 + 2 * (l & 3);\n  if (tk < M) { st_bf16(OUT + (size_t)tk * N + f, v.x); st_bf16(OUT + (size_t)tk * N + f + 8, v.z); }\n  if (tk + 1 < M) { st_bf16(OUT + (size_t)(tk + 1) * N + f, v.y); st_bf16(OUT + (size_t)(tk + 1) * N + f + 8, v.w); }\n}\n\n// W: c12 planes [N/16][K/64][3][32][16 B]; X: [M, K] bf16; OUT: [M, N] bf16; esc / eoff: _skd_escapes(RT, 2) lists per\n// CTA (block = row group * 2 + K half). Grid N / (16 RT) * 2 in clusters of 2, block 32 (NWK NWT + 2): consumer warps\n// 0 .. NWK NWT - 1, producer NWK NWT, escape warp NWK NWT + 1. Stage j = NWK 64-column chunks of the CTA\'s RT tiles\n// ([RT][NWK][1536] B) and of x ([8G][NWK * 128 + 16] B); consumer warp (wk, wt) takes chunk wk of every stage for tiles\n// wt RTW .. wt RTW + RTW - 1. Dynamic shared memory: ring [S][SB] (P[NWK][NSL] float4 after the loop) | corrections\n// [NSL] float4 | peer\'s half [NSL / 2] float4. one = 1 (a runtime value keeps the decode adds on IMAD).\ntemplate <int RT, int NWK, int NWT, int G, int S>\n__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(32 * (NWK * NWT + 2), 1)\nskd_mm(const uint4* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ OUT, const int* __restrict__ eoff,\n       const int2* __restrict__ esc, int M, int N, int K, u32 b4, u32 one) {\n  constexpr int NWC = NWK * NWT, RTW = RT / NWT, NTH = 32 * (NWC + 2);\n  constexpr int XS = NWK * 128 + 16, WSB = RT * NWK * 1536, SB = (WSB + 8 * G * XS + 127) / 128 * 128;\n  constexpr int NSL = RT * G * 32, H = NSL / 2;  // float4 slots of the CTA\'s partial (m16n8 D fragment order)\n  constexpr int RINGB = S * SB > NWK * NSL * 16 ? S * SB : NWK * NSL * 16;\n  extern __shared__ __align__(128) unsigned char smem[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S], rcv;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int NQ = K >> 6, NQC = NQ / 2, NST = NQC / NWK;\n  const int rg = blockIdx.x >> 1, kh = blockIdx.x & 1, T0 = rg * RT, q0 = kh * NQC;\n  const int e0 = eoff[blockIdx.x], ne = eoff[blockIdx.x + 1] - e0;\n  const u32 sb = smem_u32(smem);\n  float4* const Pc = (float4*)(smem + RINGB);  // escape corrections\n  float4* const Rv = Pc + NSL;                 // the peer\'s half of the pair\'s sum\n  if (tid == 0) {\n    for (int i = 0; i < S; ++i) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), NWC * 32); }\n    mbar_init(smem_u32(&rcv), NTH);  // every peer thread arrives once its pushes are written\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  for (int i = tid; i < NSL; i += NTH) Pc[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n  __syncthreads();\n  // split-phase cluster barrier: its wait (before the first remote access) guarantees the peer\'s rcv is set up\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  float acc[RTW][G][4];\n#pragma unroll\n  for (int i = 0; i < RTW; ++i)\n#pragma unroll\n    for (int g = 0; g < G; ++g)\n#pragma unroll\n      for (int e = 0; e < 4; ++e) acc[i][g][e] = 0.f;\n  if (warp == NWC) {  // producer: weight tiles and x rows of every stage, from t = 0\n    const unsigned char* wb = (const unsigned char*)W + ((size_t)T0 * NQ + q0) * 1536;\n    const unsigned char* xb = (const unsigned char*)X + (size_t)q0 * 128;\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % S;\n      if (j >= S) {\n        mbar_wait(smem_u32(&empty[st]), ((j / S) - 1) & 1);\n        // order the consumers\' (generic-proxy) reads of this stage before the async-proxy refill\n        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n      }\n      const u32 fb = smem_u32(&full[st]), dst = sb + st * SB;\n      if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WSB + M * NWK * 128) : "memory");\n      __syncwarp();\n      for (int c = lane; c < RT + M; c += 32) {\n        if (c < RT) bulk_g2s(dst + c * NWK * 1536, wb + ((size_t)c * NQ + j * NWK) * 1536, NWK * 1536, fb);\n        else bulk_g2s(dst + WSB + (c - RT) * XS, xb + (size_t)(c - RT) * K * 2 + j * NWK * 128, NWK * 128, fb);\n      }\n    }\n  } else if (warp == NWC + 1) {  // escape corrections into Pc, off the ring (lane = token)\n    float* const pc = (float*)Pc;\n    for (int b = 0; b < ne; b += 32) {  // 32 entries at a time: one coalesced entry load, then 32 independent x loads\n      const int2 h = b + lane < ne ? esc[e0 + b + lane] : make_int2(0, 0);\n      const int cnt = ne - b < 32 ? ne - b : 32;\n      float xv[32];\n#pragma unroll\n      for (int u = 0; u < 32; ++u) {\n        const int col = __shfl_sync(0xffffffffu, h.x, u) & 0xffff;\n        xv[u] = (lane < M && u < cnt) ? bf2f(X[(size_t)lane * K + col]) : 0.f;\n      }\n#pragma unroll\n      for (int u = 0; u < 32; ++u) {\n        const int hx = __shfl_sync(0xffffffffu, h.x, u), hy = __shfl_sync(0xffffffffu, h.y, u), r = (hx >> 16) & 15;\n        // token lane -> slot (tile * G + lane / 8) * 32 + 4 (r & 7) + (lane & 7) / 2, element 2 (r >> 3) + (lane & 1)\n        if (lane < M && u < cnt)\n          pc[((((hx >> 20) * G + (lane >> 3)) * 32 + 4 * (r & 7) + ((lane & 7) >> 1)) << 2) + 2 * (r >> 3) + (lane & 1)]\n              += fmaf(xv[u], bf2f((u32)hy >> 16), -xv[u] * bf2f((u32)hy & 0xffffu));\n      }\n    }\n  } else {  // consumers\n    const int wk = warp % NWK, wt = warp / NWK, g8 = lane >> 2, t4 = lane & 3;\n    const u32 lw = (u32)((wt * RTW * NWK + wk) * 1536 + lane * 16), lx = (u32)(WSB + g8 * XS + wk * 128 + t4 * 32);\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % S;\n      mbar_wait(smem_u32(&full[st]), (j / S) & 1);\n      __syncwarp();  // lanes may leave the wait on different iterations; mma.sync needs them converged\n      u32 stg = sb + st * SB;\n      asm("" : "+r"(stg));  // opaque stage base: lane offsets stay immediate, no per-step address rebuild\n      uint4 xa[G], xb[G];\n#pragma unroll\n      for (int g = 0; g < G; ++g) {  // c12 K order: lane t4 needs columns 16 t4 .. 16 t4 + 15 of the chunk\n        if (g * 8 + g8 < M) {\n          xa[g] = lds128(stg + lx + g * 8 * XS); xb[g] = lds128(stg + lx + g * 8 * XS + 16);\n        } else {\n          xa[g] = make_uint4(0, 0, 0, 0); xb[g] = xa[g];\n        }\n      }\n#pragma unroll\n      for (int i = 0; i < RTW; ++i) {\n        const u32 wsm = stg + lw + i * NWK * 1536;\n        const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);\n#pragma unroll\n        for (int s4 = 0; s4 < 4; ++s4) {  // c12 decode: low bytes kept, high bytes from the 4-bit codes\n          const u32 cw = pick(wc, s4);\n          const u32 hl = (cw & 0x87878787u) * one + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) * one + b4;\n          const u32 a = pick(wa, s4), b = pick(wb, s4);\n          const uint4 A = make_uint4(__byte_perm(a, hl, 0x5140), __byte_perm(a, hl, 0x7362),\n                                     __byte_perm(b, hh, 0x5140), __byte_perm(b, hh, 0x7362));\n#pragma unroll\n          for (int g = 0; g < G; ++g) {\n            const uint4& xv = s4 < 2 ? xa[g] : xb[g];\n            mma(acc[i][g], A, pick(xv, (2 * s4) & 3), pick(xv, (2 * s4 + 1) & 3));\n          }\n        }\n      }\n      __syncwarp();  // release the stage only after its registers are consumed\n      // every consumer thread releases the stage it read (count = consumer threads)\n      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n  }\n  __syncthreads();  // every stage consumed: the ring becomes P[NWK][NSL] float4\n  float4* const P = (float4*)smem;\n  if (warp < NWC) {\n    const int wk = warp % NWK, wt = warp / NWK;\n#pragma unroll\n    for (int i = 0; i < RTW; ++i)\n#pragma unroll\n      for (int g = 0; g < G; ++g)\n        P[wk * NSL + ((wt * RTW + i) * G + g) * 32 + lane] = make_float4(acc[i][g][0], acc[i][g][1], acc[i][g][2], acc[i][g][3]);\n  }\n  __syncthreads();\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  // pass 0: the peer\'s half of this CTA\'s sum, pushed into the peer\'s Rv; pass 1: own half, kept in registers\n  constexpr int MYS = (H + NTH - 1) / NTH;\n  float4 mine[MYS];\n#pragma unroll\n  for (int p = 0; p < 2; ++p) {\n    for (int o = tid; o < H; o += NTH) {\n      const int sl = (p == 0 ? kh ^ 1 : kh) * H + o;\n      float4 v = Pc[sl];\n#pragma unroll\n      for (int w = 0; w < NWK; ++w) { const float4 u = P[w * NSL + sl]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n      if (p == 0) st_peer4(smem_u32(Rv + o), (u32)(kh ^ 1), v);\n      else mine[o / NTH] = v;\n    }\n    if (p == 0) {  // this thread\'s pushes are written: arrive (release, cluster scope) on the peer\'s rcv\n      u32 r;\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(&rcv)), "r"((u32)(kh ^ 1)));\n      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");\n    }\n  }\n  // the peer\'s pushes into Rv are complete: wait (acquire, cluster scope) on this CTA\'s rcv; then store own half\n  asm volatile("{\\n.reg .pred p;\\nR%=:\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\\n@!p bra R%=;\\n}\\n"\n               :: "r"(smem_u32(&rcv)) : "memory");\n  for (int o = tid; o < H; o += NTH) {\n    float4 v = mine[o / NTH];\n    const float4 u = Rv[o];\n    v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;\n    store4(OUT, kh * H + o, G, T0, M, N, v);\n  }\n}\n'
SKD_TABLE: dict[tuple[str, int], tuple[int, int, int, int]] = {}
SKD_MIN_M = 9
_SKD_KERNELS: dict[tuple, object] = {}

def _skd_smem(cfg: tuple[int, int, int, int], g: int) -> int:
    rt, nwk, nwt, s = cfg
    sb = (rt * nwk * 1536 + 8 * g * (nwk * 128 + 16) + 127) // 128 * 128
    nsl = rt * g * 32
    return max(s * sb, nwk * nsl * 16) + nsl * 16 + nsl // 2 * 16

def _skd_kernel(cfg: tuple[int, int, int, int], g: int):
    key = (*cfg, g)
    kern = _SKD_KERNELS.get(key)
    if kern is None:
        rt, nwk, nwt, s = cfg
        kern = _farm_ck(SKD_SRC, f'skd_mm<{rt}, {nwk}, {nwt}, {g}, {s}>')
        _SKD_KERNELS[key] = kern
    need = max(_skd_smem(cfg, g), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern

def _skd_mm(x: torch.Tensor, C: dict, E: tuple, n: int, cfg: tuple, out: torch.Tensor) -> None:
    M, K = x.shape
    rt, nwk, nwt, s = cfg
    g = (M + 7) // 8
    esc, eoff = E
    _skd_kernel(cfg, g)(grid=(n // (16 * rt) * 2, 1, 1), block=(32 * (nwk * nwt + 2), 1, 1), args=[C['w'], x, out, eoff, esc, M, n, K, C['b4'], 1], shared_mem=_skd_smem(cfg, g))

def _skd_escapes(C: dict, rt: int) -> tuple[torch.Tensor, torch.Tensor]:
    NT, K = (C['N'] // 16, C['K'])
    nb = NT // rt * 2
    dev = C['esc'].device
    if C['n_esc'] == 0:
        return (torch.zeros((1, 2), dtype=torch.int32, device=dev), torch.zeros(nb + 1, dtype=torch.int32, device=dev))
    e = C['esc'][:C['n_esc']].to(torch.int64)
    tile = torch.repeat_interleave(torch.arange(NT, device=dev), (C['eoff'][1:] - C['eoff'][:-1]).long())
    blk = tile // rt * 2 + (e[:, 0] & 65535) // (K // 2)
    order = torch.argsort(blk, stable=True)
    x0 = (tile % rt << 20 | e[:, 0] & 1048575)[order]
    out = torch.stack([x0, e[order, 1]], 1).to(torch.int32).contiguous()
    off = torch.zeros(nb + 1, dtype=torch.int64, device=dev)
    off[1:] = torch.cumsum(torch.bincount(blk, minlength=nb), 0)
    return (out, off.to(torch.int32))

def _skd_verify(C: dict, E: tuple, w: torch.Tensor, cfg: tuple, g: int) -> None:
    n, K = w.shape
    rows = 8 * g
    x = torch.zeros((rows, K), dtype=torch.bfloat16, device=w.device)
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=w.device)
    want = w.view(torch.int16).T
    bad = torch.zeros((), dtype=torch.bool, device=w.device)
    idx = torch.arange(rows, device=w.device)
    for k0 in range(0, K, rows):
        nv = min(rows, K - k0)
        x.zero_()
        x[idx[:nv], k0 + idx[:nv]] = 1.0
        _skd_mm(x, C, E, n, cfg, out)
        bad |= (out[:nv].view(torch.int16) != want[k0:k0 + nv]).any()
    if bool(bad):
        raise RuntimeError(f'skd: kernel {cfg} G={g} did not reproduce the weights bit for bit')
_skd_prev_prepare, _skd_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _skd_prev_prepare(weights)
    skd = {}
    for (layer, g), cfg in SKD_TABLE.items():
        C = state['c12'].get(layer)
        if C is None:
            continue
        rt, nwk, nwt, s = cfg
        w = weights[layer]
        n, k = w.shape
        assert n % (16 * rt) == 0 and k % (128 * nwk) == 0 and (rt % nwt == 0) and (_skd_smem(cfg, g) <= 220 * 1024)
        L = skd.setdefault(layer, {})
        if rt not in L:
            L[rt] = _skd_escapes(C, rt)
        try:
            _skd_verify(C, L[rt], w, cfg, g)
        except RuntimeError:
            try:
                _skd_verify(C, L[rt], w, cfg, g)
            except RuntimeError as e:
                print(f'skd: proof of {cfg} failed twice ({e}); {layer} at 9-16 tokens uses the next path', file=__import__('sys').stderr, flush=True)
                skd.pop(layer, None)
    torch.cuda.synchronize()
    state['skd'] = skd
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    scfg = SKD_TABLE.get((layer, (M + 7) // 8)) if SKD_MIN_M <= M <= 32 else None
    L = state['skd'].get(layer) if scfg is not None else None
    if L is None or scfg[0] not in L or N != state['c12'][layer]['N'] or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _skd_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous():
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _skd_mm(x, state['c12'][layer], L[scfg[0]], N, scfg, out)
    return out
UP_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ uint4 ldg_w(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint4 ldg_x(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, const uint4& a, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n// Grid N / 8, block 32 NW. Lane (g, t): weight row r0 + g (B operand), token g (A operand; tokens 8-15 are zero).\n// W: _up_pack layout [N / 8][K / 64][2][32 lanes][8]: lane (g, t)\'s 16-B piece of row 8b + g, columns 64q + 32h + 8t.\ntemplate <int NW, int K>\n__global__ void __launch_bounds__(NW * 32) up_mma(const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ out,\n                                                  int M, int N) {\n  constexpr int NQ = K / 64, CPW = NQ / NW;\n  static_assert(NQ % NW == 0, "config");\n  __shared__ float red[NW][2][32];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, r0 = blockIdx.x * 8;\n  const int q0 = ((warp + blockIdx.x) % NW) * CPW;\n  uint4 wv[CPW][2], xv[CPW][2];\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) wv[c][h] = ldg_w(W + (((size_t)blockIdx.x * NQ + q0 + c) * 2 + h) * 256 + lane * 8);\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) xv[c][h] = g < M ? ldg_x(X + (size_t)g * K + (q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);\n  u32 dep = 0;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) dep ^= wv[c][0].x ^ wv[c][1].x ^ xv[c][0].x ^ xv[c][1].x;\n  dep &= (u32)M >> 24;\n  float acc[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) {\n    xv[c][0].x ^= dep;\n#pragma unroll\n    for (int s = 0; s < 4; ++s) {  // k-step s: this lane\'s elements 4s .. 4s + 3 of its 16 (b0: +0, 1; b1: +2, 3)\n      const uint4& xs = xv[c][s >> 1];\n      const uint4& ws = wv[c][s >> 1];\n      const uint4 a = make_uint4(pick(xs, (2 * s) & 3), 0u, pick(xs, (2 * s + 1) & 3), 0u);  // tokens g; g + 8 = 0\n      mma(acc, a, pick(ws, (2 * s) & 3), pick(ws, (2 * s + 1) & 3));\n    }\n  }\n  red[warp][0][lane] = acc[0];  // D: (token g, row 2t) and (token g, row 2t + 1); rows of tokens 8-15 are zero\n  red[warp][1][lane] = acc[1];\n  __syncthreads();\n  if (tid < 64) {\n    const int e = tid >> 5, ln = tid & 31, tok = ln >> 2, row = 2 * (ln & 3) + e;\n    float v = 0.f;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) v += red[w][e][ln];\n    if (tok < M) {\n      u16 r;\n      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));\n      out[(size_t)tok * N + r0 + row] = r;\n    }\n  }\n}\n'
UP_MAX_M = 8
UP_NW = 16
_UP_KERNELS: dict = {}

def _up_kernel(k: int):
    kern = _UP_KERNELS.get(k)
    if kern is None:
        kern = _farm_ck(UP_SRC, f'up_mma<{UP_NW}, {k}>')
        _UP_KERNELS[k] = kern
    return kern
UP_ROWS = 1024

def _up_pack(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    return w.reshape(n // 8, 8, k // 64, 2, 4, 8).permute(0, 2, 3, 1, 4, 5).contiguous()
_up_prev_prepare_fn = prepare

def prepare(weights: Weights):
    state = _up_prev_prepare_fn(weights)
    w = state['unpooler']
    if w.dtype == torch.bfloat16 and w.shape[0] >= UP_ROWS and (w.shape[1] % (64 * UP_NW) == 0):
        state['up'] = _up_pack(w[:UP_ROWS])
        _up_kernel(w.shape[1])
    return state
_up_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    wp = state.get('up') if layer == 'unpooler' else None
    if wp is None or M > UP_MAX_M or N != UP_ROWS or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _up_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and (given.stride(-1) == 1) and (M == 1 or given.is_contiguous()):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _up_kernel(x.shape[1])(grid=(N // 8, 1, 1), block=(UP_NW * 32, 1, 1), args=[wp, x, out, M, N])
    return out
MWC_SRC = RT_WG_SRC[:RT_WG_SRC.index('template <int NN> struct WG;')] + 'template <int NN> struct WG;\n' + _wg_mma_src(72) + '\nstruct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\n' + 'template <int R, int C, int S>\n__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(160, 1) mwc(const unsigned char* __restrict__ Wimg, const __grid_constant__ TMap tmx,\n    unsigned short* __restrict__ out, int M, int N, int K) {\n  constexpr int XB = 8192, WB = R * 128, SB = XB + WB, PR = R + 4;  // PR: FP32 pitch of the staged partial\n  static_assert(R % 8 == 0 && SB % 1024 == 0 && (C == 2 || C == 4), "config");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S], rbar;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int kp = blockIdx.x % C, cid = blockIdx.x / C, r0 = cid * R;\n  const int NQ = K / C / 64, G = (M + C - 1) / C;  // G tokens per owner group\n  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;\n  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));\n  const u32 rbuf = sbase + S * SB;  // C - 1 receive slots of G x PR floats, outside the ring (peers may write early)\n  if (tid == 0) {\n    for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 128); }\n    mbar_init(smem_u32(&rbar), 1);\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&rbar)), "r"((C - 1) * G * PR * 4) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // waited for before the first DSMEM copy\n  float d[R / 2];\n#pragma unroll\n  for (int i = 0; i < R / 2; ++i) d[i] = 0.f;\n  if (warp == 4) {\n    if (lane == 0) {\n      const unsigned char* wsrc = Wimg + ((size_t)cid * (K / 64) + kp * NQ) * WB;\n      for (int j = 0; j < NQ; ++j) {\n        const int s = j % S;\n        if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);\n        const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");\n        bulk_g2s(st + XB, wsrc + (size_t)j * WB, WB, fb);\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(st), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"((kp * NQ + j) * 64), "r"(0), "r"(fb)\n                     : "memory");\n      }\n    }\n  } else {\n    const unsigned long long d0 = sw128(sbase);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    for (int j = 0; j < NQ; ++j) {\n      const int s = j % S;\n      mbar_wait(smem_u32(&full[s]), (j / S) & 1);\n      const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + (XB >> 4);\n#pragma unroll\n      for (int k = 0; k < 4; ++k) WG<R>::mma(d, da + 2 * k, db + 2 * k);\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));  // every consumer thread (count 128)\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    asm volatile("bar.sync 1, 128;" ::: "memory");  // every load landed, no wgmma reads left: the ring holds the partial\n    // D fragment: tokens ta = 16 warp + lane / 4 and ta + 8; rows 8 j + 2 (lane % 4) + {0, 1}\n    float* P = reinterpret_cast<float*>(sgen);\n    const int ta = warp * 16 + (lane >> 2), c2 = 2 * (lane & 3);\n#pragma unroll\n    for (int j = 0; j < R / 8; ++j) {\n      if (ta < M) *reinterpret_cast<float2*>(P + ta * PR + 8 * j + c2) = make_float2(d[4 * j], d[4 * j + 1]);\n      if (ta + 8 < M) *reinterpret_cast<float2*>(P + (ta + 8) * PR + 8 * j + c2) = make_float2(d[4 * j + 2], d[4 * j + 3]);\n    }\n    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // the staged partial (generic) -> the DSMEM copies\' reads\n  }\n  __syncthreads();\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every peer\'s receive mbarrier is initialized\n  if (tid < C && tid != kp) {  // send peer q = tid its token group (rows G q .. of the staged partial)\n    const int q = tid, slot = kp < q ? kp : kp - 1;\n    const int nq = max(0, min(G, M - G * q));\n    u32 dst, rb;\n    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(rbuf + slot * G * PR * 4), "r"(q));\n    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&rbar)), "r"(q));\n    // a full G x PR slot always goes (rows past M are never read): the receiver expects a fixed byte count\n    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n                 :: "r"(dst), "r"(sbase + G * q * PR * 4), "r"(G * PR * 4), "r"(rb) : "memory");\n    asm volatile("cp.async.bulk.commit_group;" ::: "memory");\n    (void)nq;\n  }\n  mbar_wait(smem_u32(&rbar), 0);  // the C - 1 peers\' partials of my token group landed\n  const float* P = reinterpret_cast<const float*>(sgen);\n  const float* Rv = reinterpret_cast<const float*>(sgen + S * SB);\n  const int g0 = G * kp, ng = max(0, min(G, M - g0));\n  for (int e = tid; e < ng * (R / 2); e += 160) {\n    const int t = e / (R / 2), c = (e % (R / 2)) * 2;\n    float2 v = *reinterpret_cast<const float2*>(P + (g0 + t) * PR + c);\n#pragma unroll\n    for (int p = 0; p < C - 1; ++p) {\n      const float2 w = *reinterpret_cast<const float2*>(Rv + (p * G + t) * PR + c);\n      v.x += w.x; v.y += w.y;\n    }\n    u32 h;\n    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(v.y), "f"(v.x));\n    *reinterpret_cast<u32*>(out + (size_t)(g0 + t) * N + r0 + c) = h;\n  }\n  if (tid < C && tid != kp) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");  // my partial stays until read\n}\n'
MWC_R, MWC_C, MWC_S = (72, 4, 5)
MWC_MIN_M, MWC_MAX_M = (25, 24)
MWC_GMAX = 64
_MWC_KERNEL: list = []

def _mwc_smem() -> int:
    return MWC_S * (8192 + MWC_R * 128) + 1024 + (MWC_C - 1) * (MWC_GMAX // MWC_C) * (MWC_R + 4) * 4

def _mwc_kernel():
    if not _MWC_KERNEL:
        k = _farm_ck(MWC_SRC, f'mwc<{MWC_R}, {MWC_C}, {MWC_S}>', compute_capability='90a')
        k.set_shared_memory_config(_mwc_smem())
        _MWC_KERNEL.append(k)
    return _MWC_KERNEL[0]

def _mwc_pack(w: torch.Tensor) -> torch.Tensor:
    n, k, r = (w.shape[0], w.shape[1], MWC_R)
    rr = torch.arange(r, device=w.device)
    idx = (torch.arange(8, device=w.device)[None, :] ^ rr[:, None] & 7)[None, None, :, :, None].expand(n // r, k // 64, r, 8, 8)
    return torch.gather(w.view(n // r, r, k // 64, 8, 8).permute(0, 2, 1, 3, 4), 3, idx).contiguous()
_mwc_prev_prepare_fn = prepare

def prepare(weights: Weights):
    state = _mwc_prev_prepare_fn(weights)
    w = state['qkv_gate']
    if w.dtype == torch.bfloat16 and w.data_ptr() % 16 == 0 and (w.shape[0] % MWC_R == 0) and (w.shape[1] % (64 * MWC_C) == 0):
        state['mwc'] = _mwc_pack(w)
        _mwc_kernel()
    return state
_mwc_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    img = state.get('mwc') if layer == 'qkv_gate' and MWC_MIN_M <= M <= MWC_MAX_M else None
    if img is None or N != state['qkv_gate'].shape[0] or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _mwc_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 4 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    k = _mwc_kernel()
    args = [ctypes.c_void_p(img.data_ptr()), _rt_x_tmap(x, 64), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(x.shape[1])]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func, N // MWC_R * MWC_C, 1, 1, 160, 1, 1, _mwc_smem(), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel mwc: {rc}')
    return out
LT_TABLE: dict[tuple[str, int], tuple[int, int, int, int]] = {('qkv_gate', 256): (124, 35, 2, 0), ('pooler', 256): (18, 35, 2, 0), ('o', 8): (393, 35, 4, 7), ('o', 32): (16, 35, 4, 5)}
_LT_ALGO_ID, _LT_COMPUTE_32F, _LT_R_32F, _LT_R_16BF = (66, 68, 0, 14)
_LT_CFG_TILE, _LT_CFG_SPLITK, _LT_CFG_REDUCTION, _LT_CFG_SWIZZLE, _LT_CFG_CUSTOM, _LT_CFG_STAGES, _LT_CFG_CLUSTER = (1, 2, 3, 4, 5, 6, 8)
_LT_LIB: list = []

class _LtAlgo(ctypes.Structure):
    _fields_ = [('data', ctypes.c_uint64 * 8)]

class _LtHeur(ctypes.Structure):
    _fields_ = [('algo', _LtAlgo), ('workspace', ctypes.c_size_t), ('state', ctypes.c_int), ('waves', ctypes.c_float), ('reserved', ctypes.c_int * 4)]

def _lt_lib():
    if not _LT_LIB:
        try:
            lt = ctypes.CDLL('libcublasLt.so.13')
        except OSError:
            return None
        handle = ctypes.c_void_p()
        if lt.cublasLtCreate(ctypes.byref(handle)) != 0:
            return None
        _LT_LIB.extend((lt, handle))
    return _LT_LIB

def _lt_plan(lt, handle, n, k, t, cfg):
    vp, ci, u64, sz = (ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_size_t)
    desc, la, lb, lc = (vp(), vp(), vp(), vp())
    ok = lt.cublasLtMatmulDescCreate(ctypes.byref(desc), ci(_LT_COMPUTE_32F), ci(_LT_R_32F)) == 0
    for attr, op in ((3, 1), (4, 0)):
        v = ci(op)
        ok = ok and lt.cublasLtMatmulDescSetAttribute(desc, ci(attr), ctypes.byref(v), sz(4)) == 0
    for lay, rows, cols, ld in ((la, k, n, k), (lb, k, t, k), (lc, n, t, n)):
        ok = ok and lt.cublasLtMatrixLayoutCreate(ctypes.byref(lay), ci(_LT_R_16BF), u64(rows), u64(cols), ctypes.c_int64(ld)) == 0
    algo = _LtAlgo()
    ok = ok and lt.cublasLtMatmulAlgoInit(handle, ci(_LT_COMPUTE_32F), ci(_LT_R_32F), *[ci(_LT_R_16BF)] * 4, ci(_LT_ALGO_ID), ctypes.byref(algo)) == 0
    tile, stages, cluster, custom = cfg
    for attr, value in ((_LT_CFG_TILE, tile), (_LT_CFG_STAGES, stages), (_LT_CFG_CLUSTER, cluster), (_LT_CFG_CUSTOM, custom), (_LT_CFG_SPLITK, 1), (_LT_CFG_REDUCTION, 0), (_LT_CFG_SWIZZLE, 0)):
        need = sz(0)
        lt.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), ci(attr), None, sz(0), ctypes.byref(need))
        v = u64(value)
        ok = ok and lt.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), ci(attr), ctypes.byref(v), need) == 0
    heur = _LtHeur()
    ok = ok and lt.cublasLtMatmulAlgoCheck(handle, desc, la, lb, lc, lc, ctypes.byref(algo), ctypes.byref(heur)) == 0
    if not ok:
        return None
    ws = torch.empty(max(heur.workspace, 16), dtype=torch.uint8, device='cuda')
    return (desc, la, lb, lc, algo, ws)

def _lt_run(lt, handle, plan, x, w, out):
    desc, la, lb, lc, algo, ws = plan
    alpha, beta = (ctypes.c_float(1.0), ctypes.c_float(0.0))
    st = lt.cublasLtMatmul(handle, desc, ctypes.byref(alpha), ctypes.c_void_p(w.data_ptr()), la, ctypes.c_void_p(x.data_ptr()), lb, ctypes.byref(beta), ctypes.c_void_p(out.data_ptr()), lc, ctypes.c_void_p(out.data_ptr()), lc, ctypes.byref(algo), ctypes.c_void_p(ws.data_ptr()), ctypes.c_size_t(ws.numel()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if st != 0:
        raise RuntimeError(f'cublasLtMatmul: status {st}')
_lt_prev_prepare_fn, _lt_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _lt_prev_prepare_fn(weights)
    plans, lib = ({}, _lt_lib())
    gen = torch.Generator(device='cuda').manual_seed(0)
    for (layer, m), cfg in LT_TABLE.items():
        w = state.get(layer)
        if lib is None or w is None or w.dtype != torch.bfloat16 or (not w.is_contiguous()) or w.data_ptr() % 16:
            continue
        n, k = w.shape
        plan = _lt_plan(*lib, n, k, m, cfg)
        if plan is None:
            continue
        x = torch.randn((m, k), generator=gen, device=w.device).to(torch.bfloat16)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        _lt_run(*lib, plan, x, w, out)
        want = _bf16_gemm_dispatch_impl(x, w, None).float()
        if float((out.float() - want).norm() / want.norm()) <= 0.001:
            plans[layer, m] = plan
    state['lt'] = plans
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    plan = state['lt'].get((layer, M))
    if plan is None or N != state[layer].shape[0] or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _lt_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _lt_run(*_LT_LIB, plan, x, state[layer], out)
    return out
_upo_prev_prepare_fn, _upo_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _upo_prev_prepare_fn(weights)
    w = state.get('o')
    if w is not None and w.dtype == torch.bfloat16 and (tuple(w.shape) == (8192, 1024)) and w.is_contiguous():
        state['upo'] = _up_pack(w)
        _up_kernel(1024)
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    wp = state.get('upo')
    if layer != 'o' or wp is None or M > UP_MAX_M or (N != 8192) or (K != 1024) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _upo_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and (given.stride(-1) == 1) and (M == 1 or given.is_contiguous()):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _up_kernel(K)(grid=(N // 8, 1, 1), block=(UP_NW * 32, 1, 1), args=[wp, x, out, M, N])
    return out
UPM_SRC = UP_SRC.split('// Grid N / 8')[0] + '\ntemplate <int NW, int K, int MT, int RT>\n__global__ void __launch_bounds__(NW * 32) upm(const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ out,\n                                               int M, int N) {\n  constexpr int NQ = K / 64, CPW = NQ / NW, NV = MT * RT * 4;\n  static_assert(NQ % NW == 0, "config");\n  __shared__ float red[NW][NV][32];\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, b0 = blockIdx.x * RT;\n  const int q0 = ((warp + blockIdx.x) % NW) * CPW;\n  uint4 wv[CPW][RT][2], xv[CPW][2][2 * MT];\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int r = 0; r < RT; ++r)\n#pragma unroll\n      for (int h = 0; h < 2; ++h) wv[c][r][h] = ldg_w(W + ((((size_t)(b0 + r)) * NQ + q0 + c) * 2 + h) * 256 + lane * 8);\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n#pragma unroll\n      for (int i = 0; i < 2 * MT; ++i) {\n        const int tok = g + 8 * i;\n        xv[c][h][i] = tok < M ? ldg_x(X + (size_t)tok * K + (q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);\n      }\n  u32 dep = 0;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) dep ^= wv[c][RT - 1][1].x ^ xv[c][1][2 * MT - 1].x;\n  dep &= (u32)M >> 24;\n  float acc[MT][RT][4];\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n    for (int r = 0; r < RT; ++r)\n#pragma unroll\n      for (int e = 0; e < 4; ++e) acc[mt][r][e] = 0.f;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) {\n    xv[c][0][0].x ^= dep;\n#pragma unroll\n    for (int s = 0; s < 4; ++s) {  // k-step s: this lane\'s elements 4s .. 4s + 3 of its 16 (as up_mma)\n#pragma unroll\n      for (int mt = 0; mt < MT; ++mt) {\n        const uint4& lo = xv[c][s >> 1][2 * mt];\n        const uint4& hi = xv[c][s >> 1][2 * mt + 1];\n        const uint4 a = make_uint4(pick(lo, (2 * s) & 3), pick(hi, (2 * s) & 3), pick(lo, (2 * s + 1) & 3), pick(hi, (2 * s + 1) & 3));\n#pragma unroll\n        for (int r = 0; r < RT; ++r) mma(acc[mt][r], a, pick(wv[c][r][s >> 1], (2 * s) & 3), pick(wv[c][r][s >> 1], (2 * s + 1) & 3));\n      }\n    }\n  }\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n    for (int r = 0; r < RT; ++r)\n#pragma unroll\n      for (int e = 0; e < 4; ++e) red[warp][(mt * RT + r) * 4 + e][lane] = acc[mt][r][e];\n  __syncthreads();\n  for (int idx = tid; idx < NV * 32; idx += NW * 32) {  // D: (token 16 mt + g + 8 (e >> 1), row 8 (b0 + r) + 2 t + (e & 1))\n    const int v = idx >> 5, ln = idx & 31, e = v & 3, r = (v >> 2) % RT, mt = (v >> 2) / RT;\n    float sum = 0.f;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) sum += red[w][v][ln];\n    const int tok = 16 * mt + (ln >> 2) + 8 * (e >> 1);\n    if (tok < M) {\n      u16 o;\n      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(sum));\n      out[(size_t)tok * N + 8 * (b0 + r) + 2 * (ln & 3) + (e & 1)] = o;\n    }\n  }\n}\n'
UPM_MIN_M, UPM_MAX_M = (9, 16)
UPM_NW16, UPM_RT16 = (16, 4)
UPM_NW32, UPM_RT32 = (8, 2)
_UPM_KERNELS: dict[tuple, object] = {}

def _upm_kernel(nw: int, mt: int, rt: int):
    k = _UPM_KERNELS.get((nw, mt, rt))
    if k is None:
        k = _UPM_KERNELS[nw, mt, rt] = _farm_ck(UPM_SRC, f'upm<{nw}, 1024, {mt}, {rt}>')
    return k
_upm_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    wp = state.get('upo')
    if layer != 'o' or wp is None or (not UPM_MIN_M <= M <= UPM_MAX_M) or (N != 8192) or (K != 1024) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _upm_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous():
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    nw, mt, rt = (UPM_NW16, 1, UPM_RT16) if M <= 16 else (UPM_NW32, 2, UPM_RT32)
    _upm_kernel(nw, mt, rt)(grid=(N // (8 * rt), 1, 1), block=(nw * 32, 1, 1), args=[wp, x, out, M, N])
    return out
C12U_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ uint4 ldg_w(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint4 ldg_x(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint2 ldg_e(const void* p) {\n  uint2 v;\n  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n// Grid N / (16 RT), block 32 NW. Wp: c12_pack planes [N / 16][K / 64][3][32 lanes] (uint4): lane L = 4g + t holds the A\n// fragments (rows g, g + 8) of the chunk\'s 4 k16 steps; its x (B fragment, token g) columns are 64q + 16t .. + 15.\n// eblk: 32 entries of 2 words per CTA: entry 0 = (escape count <= 31, 0), entry i = (row << 16 | column, true << 16 |\n// decoded) of escape i, row within the CTA\'s RT * 16. Warp 0 loads the block after its weights and stores\n// x * true - x * decoded (exact products) per escape and token in slot i while the weight loads are in flight; the\n// epilogue adds the slots of its row in block order (no atomics).\ntemplate <int NW, int RT, int K, int MINB, bool SLOTS>\n__global__ void __launch_bounds__(NW * 32, MINB) c12u(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const u32* __restrict__ eblk, int M, int N, u32 b4) {\n  constexpr int NQ = K / 64, CPW = NQ / NW;\n  static_assert(NQ % NW == 0, "config");\n  __shared__ float red[NW][RT * 16][9];  // [warp][row][token]: conflict-free reads in the epilogue\n  // SLOTS: escape i\'s corrections in slot i (plain stores; the epilogue gathers its row\'s slots); else per output row\n  // (shared atomics; one read in the epilogue). Measured: atomics better at 1 token, slots at 2-8.\n  __shared__ float ecs[SLOTS ? 32 : RT * 16][9];\n  __shared__ int erow[32], nesc;\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int T0 = blockIdx.x * RT, q0 = ((warp + blockIdx.x) % NW) * CPW;\n  uint4 wv[CPW][RT][3], xv[CPW][2];\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt)\n#pragma unroll\n      for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane);\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      xv[c][h] = g < M ? ldg_x(X + (size_t)g * K + (q0 + c) * 64 + t * 16 + h * 8) : make_uint4(0, 0, 0, 0);\n  u32 dep = 0u;  // a runtime zero that depends on every weight / x load: ptxas keeps them all at entry (as up_mma)\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) {\n    dep ^= xv[c][0].x ^ xv[c][1].x;\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) dep ^= wv[c][tt][0].x ^ wv[c][tt][1].x ^ wv[c][tt][2].x;\n  }\n  dep &= (u32)M >> 24;\n  if (warp == 0) {  // escapes: x * true - x * decoded into ecs, while the weight loads are in flight\n    const uint2 ev = ldg_e(eblk + ((size_t)blockIdx.x * 32 + lane) * 2);  // after the weights (first measured slower)\n    const int ne = __shfl_sync(0xffffffffu, (int)ev.x, 0);\n    const bool mine = lane >= 1 && lane <= ne;\n    const int er = (int)(ev.x >> 16), ek = (int)(ev.x & 0xffffu);\n    float xe[8];\n#pragma unroll\n    for (int m = 0; m < 8; m++) xe[m] = (mine && m < M) ? bf2f(X[(size_t)m * K + ek]) : 0.f;\n    if (SLOTS) {\n      if (mine) {\n        const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);\n#pragma unroll\n        for (int m = 0; m < 8; m++) ecs[lane][m] = fmaf(xe[m], wt, -xe[m] * wd);\n        erow[lane] = er;\n      }\n      if (lane == 0) nesc = ne;\n    } else {\n      for (int i = lane; i < RT * 16 * 9; i += 32) (&ecs[0][0])[i] = 0.f;\n      __syncwarp();  // ecs zeroed by every lane before any lane adds\n      if (mine) {\n        const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);\n#pragma unroll\n        for (int m = 0; m < 8; m++)\n          if (m < M) atomicAdd(&ecs[er][m], fmaf(xe[m], wt, -xe[m] * wd));\n      }\n      __syncwarp();\n    }\n  }\n  float acc[RT][4], acc2[RT][4];  // even / odd k16 steps: two independent mma chains\n#pragma unroll\n  for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) {\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        const u32 cw = pick(wv[c][tt][2], s) ^ dep;\n        const u32 hl = (cw & 0x87878787u) + b4;                           // high bytes of slots 0-3\n        const u32 hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;   // ... of slots 4-7\n        const u32 a = pick(wv[c][tt][0], s), b = pick(wv[c][tt][1], s);\n        const u32 r0 = __byte_perm(a, hl, 0x5140), r1 = __byte_perm(a, hl, 0x7362);\n        const u32 r2 = __byte_perm(b, hh, 0x5140), r3 = __byte_perm(b, hh, 0x7362);\n        const uint4& xs = xv[c][s >> 1];\n        mma((s & 1) ? acc2[tt] : acc[tt], r0, r1, r2, r3, pick(xs, (2 * s) & 3), pick(xs, (2 * s + 1) & 3));\n      }\n    }\n#pragma unroll\n  for (int tt = 0; tt < RT; tt++)\n#pragma unroll\n    for (int jj = 0; jj < 4; jj++)  // D fragment jj of lane (g, t): row g + 8 (jj >> 1), token 2 t + (jj & 1)\n      red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];\n  __syncthreads();\n  for (int e = threadIdx.x; e < RT * 16 * M; e += NW * 32) {\n    const int m = e / (RT * 16), R = e % (RT * 16);\n    float v = SLOTS ? 0.f : ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (SLOTS)\n      for (int i = 1; i <= nesc; ++i)  // this CTA\'s escapes, in block order (deterministic)\n        if (erow[i] == R) v += ecs[i][m];\n    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);\n  }\n}\n'
C12U_ON = True
C12U_TABLE: dict[tuple[str, int], tuple[int, int, int]] = {('o', 1): (8, 1, 0), ('o', 8): (8, 1, 1)}
C12U_ECAP = 31
_C12U_KERNELS: dict = {}

def _c12u_kernel(nw: int, rt: int, slots: int):
    k = _C12U_KERNELS.get((nw, rt, slots))
    if k is None:
        minb = -(-(8192 // (16 * rt)) // 132)
        k = _C12U_KERNELS[nw, rt, slots] = _farm_ck(C12U_SRC, f"c12u<{nw}, {rt}, 1024, {minb}, {('true' if slots else 'false')}>")
    return k

def _c12u_blocks(P: dict, rt: int):
    NT = P['N'] // 16
    ncta = NT // rt
    dev = P['w'].device
    blk = torch.zeros((ncta, 32, 2), dtype=torch.int64, device=dev)
    n = P['n_esc']
    if n:
        e = P['esc'][:n].to(torch.int64) & 4294967295
        tile = torch.repeat_interleave(torch.arange(NT, device=dev), (P['eoff'][1:] - P['eoff'][:-1]).long())
        cta = tile // rt
        tot = torch.bincount(cta, minlength=ncta)
        if int(tot.max()) > C12U_ECAP:
            return None
        order = torch.argsort(cta, stable=True)
        start = torch.zeros(ncta + 1, dtype=torch.int64, device=dev)
        start[1:] = tot.cumsum(0)
        cs = cta[order]
        pos = 1 + torch.arange(n, device=dev) - start[cs]
        blk[:, 0, 0] = tot
        blk[cs, pos, 0] = (tile % rt * 16 + (e[:, 0] >> 16) << 16 | e[:, 0] & 65535)[order]
        blk[cs, pos, 1] = e[:, 1][order]
    return _wrap32(blk).contiguous()

def _c12u_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    nw, rt, slots = C12U_TABLE['o', 1 if M == 1 else 8]
    _c12u_kernel(nw, rt, slots)(grid=(8192 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=[cu['P']['w'], x, out, cu['blk'][rt], M, 8192, cu['P']['b4'] & 4294967295])

def _c12u_verify(cu: dict, w: torch.Tensor, mc: int) -> bool:
    N, K = w.shape
    m = 1 if mc == 1 else 8
    x = torch.zeros((m, K), dtype=torch.bfloat16, device=w.device)
    out = torch.empty((m, N), dtype=torch.bfloat16, device=w.device)
    want = w.view(torch.int16).T
    bad = torch.zeros((), dtype=torch.bool, device=w.device)
    idx = torch.arange(m, device=w.device)
    for k0 in range(0, K, m):
        x.zero_()
        x[idx, k0 + idx] = 1.0
        _c12u_mm(x, cu, out)
        bad |= (out.view(torch.int16) != want[k0:k0 + m]).any()
    return not bool(bad)
_c12u_prev_prepare_fn, _c12u_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _c12u_prev_prepare_fn(weights)
    w = state.get('o')
    if C12U_ON and w is not None and (w.dtype == torch.bfloat16) and (tuple(w.shape) == (8192, 1024)) and w.is_contiguous() and bool(torch.isfinite(w).all()):
        try:
            P = state['c12'].get('o') or c12_pack(w)
        except RuntimeError:
            P = None
        if P is not None and P['n_esc'] <= C12_MAX_ESCAPE_RATE * w.numel():
            cu = {'P': P, 'blk': {}}
            for _, rt, _ in C12U_TABLE.values():
                if rt not in cu['blk']:
                    cu['blk'][rt] = _c12u_blocks(P, rt)
            if all((b is not None for b in cu['blk'].values())) and all((_c12u_verify(cu, w, mc) for _, mc in C12U_TABLE)):
                state['c12u'] = cu
            else:
                print('c12u: o stays on up_mma (escape block overflow or a failed one-hot proof)', file=__import__('sys').stderr, flush=True)
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    cu = state.get('c12u')
    if not C12U_ON or cu is None or layer != 'o' or (M > 8) or (N != 8192) or (K != 1024) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _c12u_prev_kernel_fn(data, state)
    ucfg = C12U_TABLE.get(('o', 1 if M == 1 else 8))
    if ucfg is None:
        return _c12u_prev_kernel_fn(data, state)
    rt = ucfg[1]
    if rt not in cu['blk']:
        cu['blk'][rt] = _c12u_blocks(cu['P'], rt)
    if cu['blk'][rt] is None:
        return _c12u_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and (given.stride(-1) == 1) and (M == 1 or given.is_contiguous()):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _c12u_mm(x, cu, out)
    return out
C12UU_ON = True
C12UU_TABLE: dict[tuple[str, int], tuple[int, int, int]] = {('unpooler', 1): (16, 1, 0), ('unpooler', 8): (16, 1, 1)}
_C12UU_KERNELS: dict = {}

def _c12uu_kernel(nw: int, rt: int, slots: int):
    k = _C12UU_KERNELS.get((nw, rt, slots))
    if k is None:
        k = _C12UU_KERNELS[nw, rt, slots] = _farm_ck(C12U_SRC, f"c12u<{nw}, {rt}, 4096, 1, {('true' if slots else 'false')}>")
    return k

def _c12uu_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    nw, rt, slots = C12UU_TABLE['unpooler', 1 if M == 1 else 8]
    _c12uu_kernel(nw, rt, slots)(grid=(1024 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=[cu['P']['w'], x, out, cu['blk'][rt], M, 1024, cu['P']['b4'] & 4294967295])

def _c12uu_verify(cu: dict, w: torch.Tensor, mc: int) -> bool:
    K = w.shape[1]
    m = 1 if mc == 1 else 8
    x = torch.zeros((m, K), dtype=torch.bfloat16, device=w.device)
    out = torch.empty((m, 1024), dtype=torch.bfloat16, device=w.device)
    want = w[:1024].view(torch.int16).T
    bad = torch.zeros((), dtype=torch.bool, device=w.device)
    idx = torch.arange(m, device=w.device)
    for k0 in range(0, K, m):
        x.zero_()
        x[idx, k0 + idx] = 1.0
        _c12uu_mm(x, cu, out)
        bad |= (out.view(torch.int16) != want[k0:k0 + m]).any()
    return not bool(bad)
_c12uu_prev_prepare_fn, _c12uu_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _c12uu_prev_prepare_fn(weights)
    w = state.get('unpooler')
    P = state['c12'].get('unpooler')
    if C12UU_ON and P is not None and (w is not None) and (tuple(w.shape) == (8192, 4096)):
        cu = {'P': P, 'blk': {}}
        for _, rt, _ in C12UU_TABLE.values():
            if rt not in cu['blk']:
                cu['blk'][rt] = _c12u_blocks(P, rt)
        if all((b is not None for b in cu['blk'].values())) and all((_c12uu_verify(cu, w, mc) for _, mc in C12UU_TABLE)):
            state['c12uu'] = {'blk': cu['blk']}
        else:
            print('c12uu: the unpooler slice stays on up_mma (escape block overflow or a failed one-hot proof)', file=__import__('sys').stderr, flush=True)
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    cu = state.get('c12uu')
    if cu is not None:
        cu = {'P': state['c12']['unpooler'], 'blk': cu['blk']}
    ucfg = C12UU_TABLE.get(('unpooler', 1 if M == 1 else 8))
    if not C12UU_ON or cu is None or ucfg is None or (layer != 'unpooler') or (M > 8) or (N != 1024) or (K != 4096) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _c12uu_prev_kernel_fn(data, state)
    if ucfg[1] not in cu['blk']:
        cu['blk'][ucfg[1]] = _c12u_blocks(cu['P'], ucfg[1])
    if cu['blk'][ucfg[1]] is None:
        return _c12uu_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and (given.stride(-1) == 1) and (M == 1 or given.is_contiguous()):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _c12uu_mm(x, cu, out)
    return out
BFO_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\nstruct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_init(u32 a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n.reg .pred p;\\nW%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");\n}\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ u32 bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }\n\n// Out[M, 8192] = X[M, 1024] @ W^T. Wp: [128 CTAs][16 chunks][4 warps][4 k16 steps][32 lanes][16 B] (_bfo_pack): lane\n// (g, t)\'s 16 B at step s = {b0, b1} of n8 tile 0, then of n8 tile 1 (features 16 w + 8 j + g, columns 16 s + 2 t (+8)).\ntemplate <int MT, int KH, int TS, int KS>\n__global__ void __launch_bounds__(32 * (4 * TS * KH + 1), 1) bfo(const uint4* __restrict__ Wp, u16* __restrict__ Out,\n    int M, const __grid_constant__ TMap tmx) {\n  constexpr int NQ = 16, NWC = 4 * TS * KH, TOK = 16 * MT, WB = 8192, SB = WB + TOK * 128, MPW = MT / TS;\n  static_assert(SB % 1024 == 0, "x boxes 1024-aligned for the 128B swizzle");\n  static_assert(MT % TS == 0 && NWC <= 16, "TS splits the m16 tiles; at most 16 consumer warps");\n  static_assert(!KS || (4 % KH == 0), "KS: the K warps split each chunk\'s 4 k16 steps");\n  // KS 0: warp kh takes whole chunks q = kh (mod KH); KS 1: every chunk, k16 steps s = kh (mod KH) of it\n  extern __shared__ __align__(1024) unsigned char smem[];\n  __shared__ __align__(8) unsigned long long full[NQ];\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, c = blockIdx.x;\n  const u32 sb = (smem_u32(smem) + 1023u) & ~1023u;\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < NQ; ++i) mbar_init(smem_u32(&full[i]), 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (warp == NWC) {  // producer: every chunk at entry (each slot is used once per call, so no empty barriers)\n    if (lane == 0) {\n      for (int j = 0; j < NQ; ++j) {\n        const u32 fb = smem_u32(&full[j]), dst = sb + j * SB;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");\n        bulk_g2s(dst, Wp + ((size_t)c * NQ + j) * (WB / 16), WB, fb);\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(dst + WB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(j * 64), "r"(0), "r"(fb)\n                     : "memory");\n      }\n    }\n    return;\n  }\n  // warp = wt + 4 (tsi + TS kh): features 16 wt .. + 15, m16 tiles [MPW tsi, MPW (tsi + 1)), k chunks q = kh (mod KH)\n  const int wt = warp & 3, tsi = (warp >> 2) % TS, kh = (warp >> 2) / TS, grp = wt + 4 * tsi;\n  const int r_in = (lane & 7) + 8 * ((lane >> 3) & 1), kc = lane >> 4;  // ldmatrix.x4 row / 16-B chunk of this lane\n  float acc[MPW][2][4];\n#pragma unroll\n  for (int mt = 0; mt < MPW; ++mt)\n#pragma unroll\n    for (int j = 0; j < 2; ++j) acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.f;\n  for (int q = KS ? 0 : kh; q < NQ; q += KS ? 1 : KH) {\n    mbar_wait(smem_u32(&full[q]), 0);\n    __syncwarp();\n    const u32 stg = sb + q * SB, wsm = stg + wt * 2048 + lane * 16;\n    constexpr int S0 = 0, SN = KS ? 4 / KH : 4;  // k16 steps per visit: s = s1 * KSTEP + soff\n    const int soff = KS ? kh : 0;\n    constexpr int KSTEP = KS ? KH : 1;\n    uint4 bw[SN];\n#pragma unroll\n    for (int s1 = S0; s1 < SN; ++s1) bw[s1] = lds128(wsm + (s1 * KSTEP + soff) * 512);\n#pragma unroll\n    for (int s1 = S0; s1 < SN; ++s1)\n#pragma unroll\n      for (int mt = 0; mt < MPW; ++mt) {\n        const int r = 16 * (MPW * tsi + mt) + r_in, s = s1 * KSTEP + soff;\n        u32 a0, a1, a2, a3;\n        ldsm4(stg + WB + r * 128 + (((2 * s + kc) ^ (r & 7)) << 4), a0, a1, a2, a3);\n        mma(acc[mt][0], a0, a1, a2, a3, bw[s1].x, bw[s1].y);\n        mma(acc[mt][1], a0, a1, a2, a3, bw[s1].z, bw[s1].w);\n      }\n  }\n  if (KH > 1) {  // the group\'s other K warps hand their FP32 fragments to its kh 0 warp, added in kh order (no CTA barrier)\n    __shared__ float4 red[4 * TS][KH > 1 ? KH - 1 : 1][2 * MPW][32];\n    if (kh > 0) {\n#pragma unroll\n      for (int mt = 0; mt < MPW; ++mt)\n#pragma unroll\n        for (int j = 0; j < 2; ++j)\n          red[grp][kh - 1][2 * mt + j][lane] = make_float4(acc[mt][j][0], acc[mt][j][1], acc[mt][j][2], acc[mt][j][3]);\n    }\n    asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(32 * KH) : "memory");\n    if (kh > 0) return;\n#pragma unroll\n    for (int k = 0; k < KH - 1; ++k)\n#pragma unroll\n      for (int mt = 0; mt < MPW; ++mt)\n#pragma unroll\n        for (int j = 0; j < 2; ++j) {\n          const float4 v = red[grp][k][2 * mt + j][lane];\n          acc[mt][j][0] += v.x; acc[mt][j][1] += v.y; acc[mt][j][2] += v.z; acc[mt][j][3] += v.w;\n        }\n  }\n  // D fragment (mt, j): [0..1] = token 16 mt + g, features 2 t, 2 t + 1 of n8 tile j; [2..3] = token + 8\n  const int f0 = 64 * c + 16 * wt + 2 * t;\n#pragma unroll\n  for (int mt = 0; mt < MPW; ++mt)\n#pragma unroll\n    for (int hf = 0; hf < 2; ++hf) {\n      const int tok = 16 * (MPW * tsi + mt) + g + 8 * hf;\n      if (tok < M) {\n#pragma unroll\n        for (int j = 0; j < 2; ++j)\n          *reinterpret_cast<u32*>(Out + (size_t)tok * 8192 + f0 + 8 * j) = bf2(acc[mt][j][2 * hf], acc[mt][j][2 * hf + 1]);\n      }\n    }\n}\n'
BFO_ON = True
BFO_KH = 2
BFO_TS = 1
BFO_KS = 0
BFO_MIN_M, BFO_MAX_M = (9, 32)
_BFO_KERNELS: dict = {}
_BFO_TMAPS: dict = {}

def _bfo_smem(mt: int) -> int:
    return 16 * (8192 + 16 * mt * 128) + 1024

def _bfo_kernel(mt: int, kh: int, ts: int, ks: int):
    key = (mt, kh, ts, ks)
    k = _BFO_KERNELS.get(key)
    if k is None:
        k = _farm_ck(BFO_SRC, f'bfo<{mt}, {kh}, {ts}, {ks}>', compute_capability='90a')
        k.set_shared_memory_config(_bfo_smem(mt))
        _BFO_KERNELS[key] = k
    return k

def _bfo_pack(w: torch.Tensor) -> torch.Tensor:
    return w.view(128, 4, 2, 8, 16, 4, 2, 4, 2).permute(0, 4, 1, 5, 3, 7, 2, 6, 8).contiguous()

def _bfo_x_tmap(x: torch.Tensor, mt: int):
    m, k = x.shape
    key = (x.data_ptr(), m, k, mt)
    tm = _BFO_TMAPS.get(key)
    if tm is None:
        err, d = _cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _cuda.cuuint32_t(2), x.data_ptr(), [_cuda.cuuint64_t(k), _cuda.cuuint64_t(m)], [_cuda.cuuint64_t(k * 2)], [_cuda.cuuint32_t(64), _cuda.cuuint32_t(16 * mt)], [_cuda.cuuint32_t(1)] * 2, _cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, _cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, _cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B, _cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
        if err != _cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f'cuTensorMapEncodeTiled (bfo x): {err}')
        tm = _BFO_TMAPS[key] = (ctypes.c_uint8 * 128).from_buffer_copy(ctypes.string_at(d.getPtr(), 128))
    return tm

def _bfo_mm(x: torch.Tensor, state, out: torch.Tensor) -> None:
    M = x.shape[0]
    mt = 1 if M <= 16 else 2
    ts = BFO_TS if mt == 2 else 1
    kern = _bfo_kernel(mt, BFO_KH, ts, BFO_KS if BFO_KH > 1 else 0)
    args = [ctypes.c_void_p(state['bfo_w'].data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(M), _bfo_x_tmap(x, mt)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, 128, 1, 1, 32 * (4 * ts * BFO_KH + 1), 1, 1, _bfo_smem(mt), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel bfo: {rc}')
_bfo_prev_prepare_fn, _bfo_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _bfo_prev_prepare_fn(weights)
    w = state.get('o')
    if w is not None and w.dtype == torch.bfloat16 and (tuple(w.shape) == (8192, 1024)) and w.is_contiguous():
        state['bfo_w'] = _bfo_pack(w)
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    if not BFO_ON or 'bfo_w' not in state or layer != 'o' or (not BFO_MIN_M <= M <= BFO_MAX_M) or (N != 8192) or (K != 1024) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _bfo_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _bfo_mm(x, state, out)
    return out
RTN_ON = True
RTN256_ON = True
RTN_T, RTN_KP, RTN_S = (64, 16, 8)
RTN256_T, RTN256_S = (128, 7)
RTN_SRC = RT_WR_SRC[:RT_WR_SRC.index('// Grid 4 * TGN * KP in clusters of 2')] + '\ntemplate <int T, int KP, int S>\n__global__ void __launch_bounds__(192, 1) rt_wn(const unsigned char* __restrict__ Wimg, const __grid_constant__ TMap tmx,\n    float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {\n  constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, HQ = NQ / 2, AB = 8192, XB = T * 128, SB = 2 * AB + XB, RPW = 68;\n  static_assert((KP & (KP - 1)) == 0 && KP >= 2 && NQ % 2 == 0 && SB % 1024 == 0 && T * RPW * 4 <= S * SB, "config");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S];\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int tg = blockIdx.x % TGN, kp = (blockIdx.x / TGN) % KP, rt = blockIdx.x / (TGN * KP), cid = rt * TGN + tg;\n  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;\n  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;\n  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));\n  if (tid == 0) {\n    for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 128); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (warp == 4) {\n    if (lane == 0) {\n      const unsigned char* wsrc = Wimg + ((size_t)rt * 128 + kp * NQ) * 2 * AB;\n      for (int j = 0; j < NQ; ++j) {\n        const int s = j % S;\n        if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);\n        const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");\n        bulk_g2s(st, wsrc + (size_t)j * 2 * AB, 2 * AB, fb);  // hi + lo images of these 64 columns are adjacent\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(st + 2 * AB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(t0), "r"(fb)\n                     : "memory");\n      }\n    }\n  } else if (warp == 5) {  // rt_wr\'s protocol: the group\'s first ticket holder zeroes this block of out and publishes it\n    unsigned tk = 0;\n    if (lane == 0) tk = atomicAdd(cnt + cid, 1u);\n    tk = __shfl_sync(0xffffffffu, tk, 0);\n    const unsigned want = tk / KP + 1;\n    if (tk % KP == 0) {\n      for (int e = lane; e < mloc * 16; e += 32)\n        *reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n      asm volatile("bar.sync 15, 32;" ::: "memory");\n      if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");\n    } else if (lane == 0) {\n      while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}\n    }\n  } else {\n    float d[T / 2], e2[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; }\n    const unsigned long long d0 = sw128(sbase);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n#pragma unroll\n    for (int j = 0; j < NQ; ++j) {\n      const int s = j % S;\n      mbar_wait(smem_u32(&full[s]), (j / S) & 1);\n      const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + ((2 * AB) >> 4);\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        if (j < HQ) {  // first 256 columns = rt_wp\'s even K part\n          WG<T>::mma(d, da + 2 * k, db + 2 * k);\n          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n        } else {       // second 256 columns = its odd partner\n          WG<T>::mma(e2, da + 2 * k, db + 2 * k);\n          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);\n        }\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));  // every consumer thread (count 128)\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) d[i] += e2[i];  // the pair sum (FP32 addition commutes: = rt_wp\'s own + partner)\n    asm volatile("bar.sync 1, 128;" ::: "memory");  // operands no longer read and every load landed: the ring holds the transpose\n    float* P = reinterpret_cast<float*>(sgen);\n    const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);\n#pragma unroll\n    for (int jn = 0; jn < T / 8; ++jn) {\n      float* p = P + (jn * 8 + cb) * RPW + rw;\n      p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];\n    }\n  }\n  __syncthreads();  // the transposed pair sum in shared memory; this group\'s out block is zeroed / visible\n  const float* P = reinterpret_cast<const float*>(sgen);\n  for (int e = tid; e < mloc * 16; e += 192) {\n    const float4 a = *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4);\n    red_v4(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4, a.x, a.y, a.z, a.w);\n  }\n}\n'
_RTN_NAME = f'rt_wn<{RTN_T}, {RTN_KP}, {RTN_S}>'
_RTN_SMEM = RTN_S * (16384 + RTN_T * 128) + 1024
_RTN256_NAME = f'rt_wn<{RTN256_T}, {RTN_KP}, {RTN256_S}>'
_RTN256_SMEM = RTN256_S * (16384 + RTN256_T * 128) + 1024
_RTN_CFG = {RTN_T: (_RTN_NAME, _RTN_SMEM), RTN256_T: (_RTN256_NAME, _RTN256_SMEM)}

def _rtn_kernel(t: int=RTN_T):
    name, smem = _RTN_CFG[t]
    k = _RT_KERNELS.get(name)
    if k is None:
        k = _farm_ck(RTN_SRC, name, compute_capability='90a')
        k.set_shared_memory_config(smem)
        _RT_KERNELS[name] = k
    return k

def _rtn_launch(img: torch.Tensor, x: torch.Tensor, out: torch.Tensor, cnt: torch.Tensor, flag: torch.Tensor, t: int=RTN_T) -> None:
    m = x.shape[0]
    tgn = (m + t - 1) // t
    args = [ctypes.c_void_p(img.data_ptr()), _rt_x_tmap(x, t), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(m), ctypes.c_int(tgn)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_rtn_kernel(t).func, 4 * tgn * RTN_KP, 1, 1, 192, 1, 1, _RTN_CFG[t][1], torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wn: {rc}')
_rtn_prev_prepare_fn, _rtn_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _rtn_prev_prepare_fn(weights)
    rt = state.get('rt', {})
    if 'img' in rt:
        for t in _RTN_CFG:
            rt[f'wn{t}'] = (torch.zeros(4096, dtype=torch.int32, device=rt['img'].device), torch.zeros(4096, dtype=torch.int32, device=rt['img'].device))
            _rtn_kernel(t)
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    x = data['x']
    M = cfg['m']
    rt = state.get('rt', {})
    t = RTN_T if RTN_ON and RTN_T < M <= 2 * RTN_T else RTN256_T if RTN256_ON and RTN256_T < M <= 2 * RTN256_T else 0
    if not t or cfg['layer'] != 'router' or f'wn{t}' not in rt or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _rtn_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.float32 and (tuple(given.shape) == (M, 256)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
    cnt, flag = rt[f'wn{t}']
    _rtn_launch(rt['img'], x, out, cnt, flag, t)
    return out
RTN32_ON = True
RTN32_T, RTN32_S = (16, 8)
_RTN_CFG[RTN32_T] = (f'rt_wn<{RTN32_T}, {RTN_KP}, {RTN32_S}>', RTN32_S * (16384 + RTN32_T * 128) + 1024)
_rtnh_prev_prepare_fn, _rtnh_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _rtnh_prev_prepare_fn(weights)
    rt = state.get('rt', {})
    if 'img' in rt:
        rt[f'wn{RTN32_T}'] = (torch.zeros(4096, dtype=torch.int32, device=rt['img'].device), torch.zeros(4096, dtype=torch.int32, device=rt['img'].device))
        _rtn_kernel(RTN32_T)
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    x = data['x']
    M = cfg['m']
    rt = state.get('rt', {})
    if not RTN32_ON or cfg['layer'] != 'router' or (not RT_MMA_MAX_M < M <= 2 * RTN32_T) or (f'wn{RTN32_T}' not in rt) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _rtnh_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.float32 and (tuple(given.shape) == (M, 256)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
    cnt, flag = rt[f'wn{RTN32_T}']
    _rtn_launch(rt['img'], x, out, cnt, flag, RTN32_T)
    return out
RTP4_ON = True
RTP4_T, RTP4_KP, RTP4_S = (64, 8, 8)

def _rtp4_patch(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, old[:70]
    return src.replace(old, new)
RTP4_SRC = RTN_SRC
for _old, _new in (('__launch_bounds__(192, 1) rt_wn(', '__launch_bounds__(192, 1) rt_wp4('), ('NQ % 2 == 0 && SB % 1024 == 0', 'NQ % 4 == 0 && SB % 1024 == 0'), ('    float d[T / 2], e2[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; }\n', '    float d[T / 2], e2[T / 2], f[T / 2], g[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; f[i] = 0.f; g[i] = 0.f; }\n'), ("        if (j < HQ) {  // first 256 columns = rt_wp's even K part\n          WG<T>::mma(d, da + 2 * k, db + 2 * k);\n          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n        } else {       // second 256 columns = its odd partner\n          WG<T>::mma(e2, da + 2 * k, db + 2 * k);\n          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);\n        }\n", "        if (j < NQ / 4) {             // columns 0-255: rt_wn's d of its K part 2 kp\n          WG<T>::mma(d, da + 2 * k, db + 2 * k);\n          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n        } else if (j < HQ) {          // 256-511: its e2\n          WG<T>::mma(e2, da + 2 * k, db + 2 * k);\n          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);\n        } else if (j < 3 * NQ / 4) {  // 512-767: rt_wn's d of K part 2 kp + 1\n          WG<T>::mma(f, da + 2 * k, db + 2 * k);\n          WG<T>::mma(f, da + (AB >> 4) + 2 * k, db + 2 * k);\n        } else {                      // 768-1023: its e2\n          WG<T>::mma(g, da + 2 * k, db + 2 * k);\n          WG<T>::mma(g, da + (AB >> 4) + 2 * k, db + 2 * k);\n        }\n"), ("    for (int i = 0; i < T / 2; ++i) d[i] += e2[i];  // the pair sum (FP32 addition commutes: = rt_wp's own + partner)", "    for (int i = 0; i < T / 2; ++i) { d[i] += e2[i]; f[i] += g[i]; d[i] += f[i]; }  // rt_wn's two pair sums, then their sum")):
    RTP4_SRC = _rtp4_patch(RTP4_SRC, _old, _new)
_RTP4_NAME = f'rt_wp4<{RTP4_T}, {RTP4_KP}, {RTP4_S}>'
_RTP4_SMEM = RTP4_S * (16384 + RTP4_T * 128) + 1024

def _rtp4_kernel():
    k = _RT_KERNELS.get(_RTP4_NAME)
    if k is None:
        k = _farm_ck(RTP4_SRC, _RTP4_NAME, compute_capability='90a')
        k.set_shared_memory_config(_RTP4_SMEM)
        _RT_KERNELS[_RTP4_NAME] = k
    return k
_rtp4_prev_prepare_fn, _rtp4_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _rtp4_prev_prepare_fn(weights)
    rt = state.get('rt', {})
    if 'img' in rt:
        rt['wp4'] = (torch.zeros(4096, dtype=torch.int32, device=rt['img'].device), torch.zeros(4096, dtype=torch.int32, device=rt['img'].device))
        _rtp4_kernel()
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    x = data['x']
    M = cfg['m']
    rt = state.get('rt', {})
    if not RTP4_ON or cfg['layer'] != 'router' or (not RTN256_T < M <= 2 * RTN256_T) or ('wp4' not in rt) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _rtp4_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.float32 and (tuple(given.shape) == (M, 256)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
    cnt, flag = rt['wp4']
    tgn = (M + RTP4_T - 1) // RTP4_T
    args = [ctypes.c_void_p(rt['img'].data_ptr()), _rt_x_tmap(x, RTP4_T), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(M), ctypes.c_int(tgn)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_rtp4_kernel().func, 4 * tgn * RTP4_KP, 1, 1, 192, 1, 1, _RTP4_SMEM, torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wp4: {rc}')
    return out
RTP5_ON = True
RTP5_T = 32
_RTP5_NAME = f'rt_wp4<{RTP5_T}, {RTP4_KP}, {RTP4_S}>'
_RTP5_SMEM = RTP4_S * (16384 + RTP5_T * 128) + 1024

def _rtp5_kernel():
    k = _RT_KERNELS.get(_RTP5_NAME)
    if k is None:
        k = _farm_ck(RTP4_SRC, _RTP5_NAME, compute_capability='90a')
        k.set_shared_memory_config(_RTP5_SMEM)
        _RT_KERNELS[_RTP5_NAME] = k
    return k
_rtp5_prev_prepare_fn, _rtp5_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _rtp5_prev_prepare_fn(weights)
    rt = state.get('rt', {})
    if 'img' in rt:
        rt['wp5'] = (torch.zeros(4096, dtype=torch.int32, device=rt['img'].device), torch.zeros(4096, dtype=torch.int32, device=rt['img'].device))
        _rtp5_kernel()
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    x = data['x']
    M = cfg['m']
    rt = state.get('rt', {})
    if not RTP5_ON or cfg['layer'] != 'router' or (not RTN_T < M <= 2 * RTN_T) or ('wp5' not in rt) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _rtp5_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.float32 and (tuple(given.shape) == (M, 256)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
    cnt, flag = rt['wp5']
    tgn = (M + RTP5_T - 1) // RTP5_T
    args = [ctypes.c_void_p(rt['img'].data_ptr()), _rt_x_tmap(x, RTP5_T), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(M), ctypes.c_int(tgn)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_rtp5_kernel().func, 4 * tgn * RTP4_KP, 1, 1, 192, 1, 1, _RTP5_SMEM, torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wp4 T32: {rc}')
    return out
SKC_XB_ON = 2
SKC_XB_SET = {('pooler', 4), ('unpooler', 4)}
SKC_XB_FULL = True

def _skcxb_patch(s: str, old: str, new: str) -> str:
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
SKC_XB_SRC = SKC_SRC
_JCQ_OLD = '  asm volatile("bar.sync 2, %0;" :: "r"(32 * NWC) : "memory");  // every consumer is out of the ring\n'
_JCQ_NEW = '  // JOIN-COMPRESS: no bar.sync 2 here: bar.sync 1 already joined every consumer after its last ring read (every full wait done)\n'
assert SKC_SRC.count(_JCQ_OLD) == 1
SKC_SRC = SKC_SRC.replace(_JCQ_OLD, _JCQ_NEW)
for _old, _new in (('struct alignas(64) TMap { unsigned long long v[16]; };\n', 'struct alignas(64) TMap { unsigned long long v[16]; };\n// skcxb: byte offset of x element (row r, K-part column kl) in the x box; 128-B segment s, 16-B piece c, 128B swizzle.\n// XL 1 (per-row): s = r (Q + 1) + block; XL 2 (core matrices, wgmma K-major SW128): s = block R + r, R = 8G rows\n__device__ __forceinline__ unsigned xbo(int r, int kl, int Q, int R, int XL) {\n  const int s = XL == 1 ? r * (Q + 1) + (kl >> 6) : (kl >> 6) * R + r, c = (kl >> 3) & 7;\n  return (unsigned)(s * 128 + ((c ^ (s & 7)) << 4) + (kl & 7) * 2);\n}\n'), ('template <int TT, int TW, int G, int NB, int SPS, int XS, int CR, int MC>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm(const uint4*', 'template <int TT, int TW, int G, int NB, int SPS, int XS, int CR, int MC, int XL>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm_xb(const uint4*'), ('  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n', '  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n  static_assert(!XS && (XL == 1 ? MC == 0 : (MC == 0 || MC == 2)) && (XL == 1 || XL == 2),\n                "skcxb: the x box replaces the x-first rows (XS 0; XL 1 MC 0; XL 2 MC 0 or 2)");\n  constexpr int XSEG = 8 * G;  // rows in the box (8G)\n'), ('const u32 xsb = smem_u32(smem), sb = XS ? (xsb + 1023u) & ~1023u : xsb + (8 * G * XS1 + 127) / 128 * 128;', 'const u32 xsb = smem_u32(smem), xb0 = (xsb + 1023u) & ~1023u, sb = xb0 + (XL == 1 ? XSEG * (Q + 1) : Q * XSEG) * 128;  // skcxb: x box at xb0'), ('      if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"(M * KC * 2) : "memory");\n      __syncwarp();\n      if (MC) {  // xmc: rows m = rank (mod MC), multicast to the cluster\'s MC CTAs (xbar above expects all M rows)\n        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every peer\'s xbar is initialized\n        for (int m = lane * CS + rg % CS; m < M; m += 32 * CS)\n          bulk_g2s_mc(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb, (unsigned short)((1u << MC) - 1));\n      } else\n        for (int m = lane; m < M; m += 32) bulk_g2s(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb);\n', '      if (MC) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // xmc: every peer\'s xbar is initialized\n      if (lane == 0) {  // skcxb: the K part\'s x rows as ONE tensor box (XL 1 [8G][Q + 1][128 B], XL 2 [Q][8G][128 B]), 128B swizzle\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((XL == 1 ? XSEG * (Q + 1) : Q * XSEG) * 128) : "memory");\n        if (MC) {  // xmc (XL 2): rank rg % MC lands its Q / MC blocks (all rows) in every CTA of the cluster\n          const int rk = rg % CS;\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3, %4}], [%5], %6;"\n                       :: "r"(xb0 + rk * (Q / CS) * XSEG * 128), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0),\n                          "r"(kp * Q + rk * (Q / CS)), "r"(xb), "h"((unsigned short)((1u << MC) - 1)) : "memory");\n        } else {\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"\n                       :: "r"(xb0), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(XL == 1 ? kp * Q : 0), "r"(XL == 1 ? 0 : kp * Q), "r"(xb) : "memory");\n        }\n      }\n      __syncwarp();\n'), ('              const u32 xp = xsb + (g * 8 + g8) * XS1 + (j * SPS + sp) * 128 + t4 * 32;\n              xa[g] = lds128(xp); xb[g] = lds128(xp + 16);', '              const int s = XL == 1 ? (g * 8 + g8) * (Q + 1) + j * SPS + sp : (j * SPS + sp) * XSEG + g * 8 + g8;  // skcxb: box segment\n              const u32 xr = xb0 + s * 128;\n              xa[g] = lds128(xr + (((2 * t4) ^ (s & 7)) << 4)); xb[g] = lds128(xr + (((2 * t4 + 1) ^ (s & 7)) << 4));'), ('const float xv = lane < M ? bf2f(*(const u16*)(smem + (size_t)lane * XS1 + kl * 2)) : 0.f;', 'const float xv = lane < M ? bf2f(*(const u16*)(smem + (xb0 - xsb) + xbo(lane, kl, Q, XSEG, XL))) : 0.f;'), (': bf2f(*(const u16*)(smem + (size_t)tk * XS1 + kl * 2));', ': bf2f(*(const u16*)(smem + (xb0 - xsb) + xbo(tk, kl, Q, XSEG, XL)));')):
    SKC_XB_SRC = _skcxb_patch(SKC_XB_SRC, _old, _new)
_SKCXB_KERNELS: dict = {}

def _skcxb_smem(cfg: tuple, g: int, k: int, xl: int) -> int:
    tt, tw, kp, nb, sps = cfg
    q = k // kp // 64
    return 1024 + 8 * g * (q + 1 if xl == 1 else q) * 128 + nb * tt * sps * 1536

def _skcxb_kernel(cfg: tuple, g: int, k: int, cr: int, xl: int, mc: int=0):
    key = (*cfg, g, cr, xl, mc, SKC_REL, SKC_PL)
    kern = _SKCXB_KERNELS.get(key)
    if kern is None:
        tt, tw, kp, nb, sps = cfg
        name = f'skc_mm_xb<{tt}, {tw}, {g}, {nb}, {sps}, 0, {cr}, {mc}, {xl}>'
        for pl, s_ in ((0, SKC_XB_SRC_REL if SKC_REL else SKC_XB_SRC), (1, SKC_XB_SRC_PL_REL if SKC_REL else SKC_XB_SRC_PL)):
            _SKCXB_KERNELS[key[:-1] + (pl,)] = _farm_ck(s_, name, compute_capability='90a') if mc else _farm_ck(s_, name)
        kern = _SKCXB_KERNELS[key]
    need = max(_skcxb_smem(cfg, g, k, xl), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern

def _skcxb_tmap(x: torch.Tensor, k: int, q: int, g: int, xl: int, mc: int=0):
    m = x.shape[0]
    dims = [64, k // 64, m] if xl == 1 else [64, m, k // 64]
    strides = [128, k * 2] if xl == 1 else [k * 2, 128]
    box = [64, q + 1, 8 * g] if xl == 1 else [64, 8 * g, q // mc if mc else q]
    err, tm = _cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _cuda.cuuint32_t(3), x.data_ptr(), [_cuda.cuuint64_t(d) for d in dims], [_cuda.cuuint64_t(s) for s in strides], [_cuda.cuuint32_t(b) for b in box], [_cuda.cuuint32_t(1), _cuda.cuuint32_t(1), _cuda.cuuint32_t(1)], _cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, _cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, _cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B, _cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    if err != _cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f'cuTensorMapEncodeTiled (skcxb): {err}')
    return (ctypes.c_uint8 * 128).from_buffer_copy(ctypes.string_at(tm.getPtr(), 128))
_skcxb_parent_prepare, _skcxb_parent_fn = (prepare, _skc_kernel_fn)

def prepare(weights: Weights):
    state = _skcxb_parent_prepare(weights)
    for (layer, g), cfg in SKC_TABLE.items():
        if layer in state.get('skc', {}) and (not _skc_xs(cfg, layer, g)) and ((layer, g) in SKC_XB_SET):
            P = state['skc'][layer]
            tt, tw, kp, nb, sps = cfg
            cr, k = (int(P.get(('cr', tt, kp)) is not None), weights[layer].shape[1])
            for xl in (1, 2):
                _skcxb_kernel(cfg, g, k, cr, xl)
            if cr and P.get(('mc', g), 0):
                _skcxb_kernel(cfg, g, k, cr, 2, P['mc', g])
    torch.cuda.synchronize()
    return state

def _skcxb_kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    g = (M + 7) // 8
    scfg = SKC_TABLE.get((layer, g)) if SKC_MIN_M.get(layer, 33) <= M <= 32 else None
    if not SKC_XB_ON or scfg is None or (layer, g) not in SKC_XB_SET or (SKC_XB_FULL and M != 8 * g) or (layer not in state['skc']) or (not x.is_contiguous()) or x.data_ptr() % 16 or _skc_xs(scfg, layer, g):
        return _skcxb_parent_fn(data, state)
    P, C = (state['skc'][layer], state['c12'][layer])
    tt, tw, kp, nb, sps = scfg
    xl = int(SKC_XB_ON)
    crl = P.get(('cr', tt, kp))
    mc = int(crl is not None and P.get(('mc', g), 0))
    if mc and (xl != 2 or K // kp // 64 % mc):
        return _skcxb_parent_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous():
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    esc, eoff, etoff = crl if crl is not None else P[tt, kp]
    tf = P['tf', tt, kp]
    nrg = N // (16 * tt)
    kern, smem = (_skcxb_kernel(scfg, g, K, int(crl is not None), xl, mc), _skcxb_smem(scfg, g, K, xl))
    tmap = _skcxb_tmap(x, K, K // kp // 64, g, xl, mc)
    args = [ctypes.c_void_p(C['w'].data_ptr()), ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(tf[:nrg].data_ptr()), ctypes.c_void_p(tf[nrg:].data_ptr()), ctypes.c_void_p(eoff.data_ptr()), ctypes.c_void_p(etoff.data_ptr()), ctypes.c_void_p(esc.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(kp), ctypes.c_uint(C['b4']), tmap]
    args = _skc_pl_args(args) if SKC_PL else args
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    if mc:
        lc, keep = _skc_cluster_cfg(nrg * kp, 32 * (tt // tw + 2), smem, torch.cuda.current_stream().cuda_stream, mc)
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(lc), kern.func, arr, None)
    else:
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, nrg * kp, 1, 1, 32 * (tt // tw + 2), 1, 1, smem, torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0 and mc:
        P['mc', g] = 0
        return _skcxb_kernel_fn(data, state)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel skc_mm_xb: {rc}')
    return out
_skc_kernel_fn = _skcxb_kernel_fn

def _wrap32(v: torch.Tensor) -> torch.Tensor:
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)

def lay_n(v: torch.Tensor, NT: int, NQ: int) -> torch.Tensor:
    return v.view(NT, 2, 8, NQ, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(NT, NQ, 8, 4, 4, 8)

def unlay_n(v: torch.Tensor, NT: int, NQ: int) -> torch.Tensor:
    return v.view(NT, NQ, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 4, 5, 3, 7).reshape(NT * 16, NQ * 64)

def c12n_pack(w: torch.Tensor) -> dict:
    N, K = w.shape
    NT, NQ = (N // 16, K // 64)
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 65535
    e7 = bits >> 8 & 127
    base = int(torch.bincount(e7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    p = e7 - base
    ok = (p >= 0) & (p <= 7)
    code = torch.where(ok, bits >> 15 << 3 | p, 0)
    lb = bits & 255
    L, C = (lay_n(lb, NT, NQ), lay_n(code, NT, NQ))
    lba = L[..., 0] | L[..., 1] << 8 | L[..., 2] << 16 | L[..., 3] << 24
    lbb = L[..., 4] | L[..., 5] << 8 | L[..., 6] << 16 | L[..., 7] << 24
    pc, sc = (C & 7, C >> 3)
    cw = torch.zeros_like(lba)
    for c in range(4):
        cw |= (pc[..., c] | sc[..., 4 + c] << 3 | pc[..., 4 + (c + 1) % 4] << 4 | sc[..., c] << 7) << 8 * c
    planes = _wrap32(torch.stack([lba, lbb, cw], 2).reshape(NT, NQ, 3, 32, 4)).contiguous()
    en, ek = (~ok).nonzero(as_tuple=True)
    dec = base << 8 | lb
    eoff = torch.zeros(NT + 1, dtype=torch.int64, device=w.device)
    eoff[1:] = torch.cumsum(torch.bincount(en // 16, minlength=NT), 0)
    esc = torch.stack([en % 16 << 16 | ek, _wrap32(bits[en, ek] << 16 | dec[en, ek]).to(torch.int64)], 1)
    if esc.shape[0] == 0:
        esc = torch.zeros((1, 2), dtype=torch.int64, device=w.device)
    P = {'w': planes, 'eoff': eoff.to(torch.int32), 'esc': _wrap32(esc).contiguous(), 'b4': base * 16843009, 'N': N, 'K': K, 'n_esc': int(en.numel())}
    if not torch.equal(unpack_n(P), bits.to(torch.int32)):
        raise RuntimeError('c12n: packed weights do not decode to the original bits')
    return P

def unpack_n(P: dict) -> torch.Tensor:
    NT, NQ = (P['N'] // 16, P['K'] // 64)
    m32 = 4294967295
    pl = P['w'].to(torch.int64).view(NT, NQ, 3, 8, 4, 4) & m32
    a, b, c = (pl[:, :, 0], pl[:, :, 1], pl[:, :, 2])
    hl = (c & 2273806215) + P['b4'] & m32
    hh = ((c << 4 | c >> 28) & m32 & 2273806215) + P['b4'] & m32
    slots = [(hl >> 8 * i & 255) << 8 | a >> 8 * i & 255 for i in range(4)]
    slots += [(hh >> 8 * i & 255) << 8 | b >> 8 * i & 255 for i in range(4)]
    v = unlay_n(torch.stack(slots, -1), NT, NQ).clone()
    if P['n_esc']:
        e = P['esc'].to(torch.int64) & m32
        tile = torch.repeat_interleave(torch.arange(NT, device=v.device), (P['eoff'][1:] - P['eoff'][:-1]).long())
        rows, cols = (tile * 16 + (e[:, 0] >> 16), e[:, 0] & 65535)
        if not torch.equal(v[rows, cols], e[:, 1] & 65535):
            raise RuntimeError('c12n: escape table disagrees with the planes')
        v[rows, cols] = e[:, 1] >> 16
    return v.to(torch.int32)
EOFF = 132
ECAP = 380
EBLK = EOFF + ECAP
C12RS_PTX = '{\n.reg .b32 hl, hh, t;\nand.b32 hl, {$r2}, 0x87878787;\nadd.u32 hl, hl, {$r3};\nshf.l.wrap.b32 t, {$r2}, {$r2}, 4;\nand.b32 hh, t, 0x87878787;\nadd.u32 hh, hh, {$r3};\nprmt.b32 {$w0}, {$r0}, hl, 0x5140;\nprmt.b32 {$w1}, {$r0}, hl, 0x7362;\nprmt.b32 {$w2}, {$r1}, hh, 0x5140;\nprmt.b32 {$w3}, {$r1}, hh, 0x7362;\n}'

def _cuda_asm(ptx: str) -> str:
    s = ptx.replace('%', '%%')
    for i in range(4):
        s = s.replace('{$w%d}' % i, '%%%d' % i).replace('{$r%d}' % i, '%%%d' % (4 + i))
    return s.replace('\n', '\\n')
C12RS_CUDA = '\n// c12rs (shared, c12rs.py): 8 weights of one k16 block -> the 4 wgmma / m16n8k16 A-fragment words of this lane.\n__device__ __forceinline__ void c12rs_decode(unsigned a, unsigned b, unsigned c, unsigned b4, unsigned* w) {\n  asm("%s" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(a), "r"(b), "r"(c), "r"(b4));\n}\n// One escape entry ((row_in_cta * 64 + col_in_chunk) << 16 | true bits) into the A registers f[16] of the warp that owns\n// 16-row tile tl of the CTA (f[4 j + i] = k16 block j\'s word i), if this lane holds that element.\n__device__ __forceinline__ void c12rs_patch(unsigned* f, int ent, int tl, int lane) {\n  const int pos = (ent >> 16) & 0xFFFF, r64 = pos / 64, c64 = pos % 64, r16 = r64 % 16, cc = c64 % 16;\n  if (r64 / 16 == tl && lane == 4 * (r16 % 8) + (cc % 8) / 2) {\n    const int widx = 4 * (c64 / 16) + 2 * (cc / 8) + r16 / 8, sh = (cc % 2) * 16;\n    // static 16-way select: a runtime f[widx] index puts the A registers in local memory (proj-midm 10-26: 128 B stack,\n    // 88 STL / LDL, ptxas C7519 injected warpgroup.arrive); the unrolled compare keeps them in registers (as the DSL form)\n#pragma unroll\n    for (int q = 0; q < 16; ++q)\n      if (q == widx) f[q] = (f[q] & ~(0xFFFFu << sh)) | ((unsigned)(ent & 0xFFFF) << sh);\n  }\n}\n'.replace('%s', _cuda_asm(C12RS_PTX), 1)

def c12rs_decode_dsl(a, b, c, b4):
    import cutlass
    import cutlass.cute as cute
    return cute.arch.inline_ptx(C12RS_PTX, write_only_types=[cutlass.Int32] * 4, read_only_args=[a, b, c, b4])

def k_split(k_all: int, kp: int, z: int) -> tuple[int, int]:
    cnt, rem = (k_all // kp, k_all % kp)
    return (z * cnt + min(z, rem), cnt + (1 if z < rem else 0))

def c12rs_pack(w: torch.Tensor, rows: int, kp: int) -> dict:
    assert rows % 16 == 0
    N, K = w.shape
    NR, NQ = (-(-N // rows), K // 64)
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 65535
    base = int(torch.bincount((bits >> 8 & 127).flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax())
    wp = w
    if NR * rows != N:
        fill = torch.full((NR * rows - N, K), base << 8, dtype=torch.int32, device=w.device).to(torch.int16).view(torch.bfloat16)
        wp = torch.cat([w, fill], 0)
    P = c12n_pack(wp)
    assert P['b4'] == base * 16843009
    planes = P['w'].view(NR, rows // 16, NQ, 3, 32, 4).permute(0, 2, 1, 3, 4, 5).contiguous().view(-1)
    n = P['n_esc']
    dev = w.device
    blocks = torch.zeros((NR * kp, EBLK), dtype=torch.int64, device=dev)
    if n:
        e = P['esc'][:n].to(torch.int64) & 4294967295
        tile = torch.repeat_interleave(torch.arange(NR * rows // 16, device=dev), (P['eoff'][1:] - P['eoff'][:-1]).long())
        row, col = (tile * 16 + (e[:, 0] >> 16), e[:, 0] & 65535)
        rt, q = (row // rows, col // 64)
        ent_all = row % rows * 64 + col % 64 << 16 | e[:, 1] >> 16
        for z in range(kp):
            beg, cnt = k_split(NQ, kp, z)
            sel = (q >= beg) & (q < beg + cnt)
            for r in torch.unique(rt[sel]).tolist():
                m = sel & (rt == r)
                qq = q[m] - beg
                order = torch.argsort(qq, stable=True)
                ents = ent_all[m][order]
                if ents.numel() > ECAP:
                    raise RuntimeError(f'c12rs: {ents.numel()} escapes in one CTA > {ECAP}')
                off = torch.zeros(cnt + 1, dtype=torch.int64, device=dev)
                off[1:] = torch.cumsum(torch.bincount(qq, minlength=cnt), 0)
                blocks[r * kp + z, :cnt + 1] = off
                blocks[r * kp + z, EOFF:EOFF + ents.numel()] = ents
    blocks = torch.where(blocks >= 2 ** 31, blocks - 2 ** 32, blocks).to(torch.int32).contiguous()
    return {'w': planes, 'eblk': blocks.view(-1), 'b4': P['b4'], 'n_esc': n, 'N': N}

def c12rs_unpack(P: dict, rows: int, kp: int, K: int) -> torch.Tensor:
    NQ = K // 64
    NR = P['w'].numel() // (NQ * (rows // 16) * 3 * 32 * 4)
    pl = P['w'].view(NR, NQ, rows // 16, 3, 32, 4).permute(0, 2, 1, 3, 4, 5).reshape(NR * rows // 16, NQ, 3, 32, 4)
    Q = {'w': pl.contiguous(), 'N': NR * rows, 'K': K, 'b4': P['b4'], 'n_esc': 0}
    v = unpack_n(Q).to(torch.int64).clone()
    eb = P['eblk'].view(NR * kp, EBLK).to(torch.int64) & 4294967295
    for r in range(NR):
        for z in range(kp):
            beg, cnt = k_split(NQ, kp, z)
            blk = eb[r * kp + z]
            for ch in range(cnt):
                for i in range(int(blk[ch]), int(blk[ch + 1])):
                    ent = int(blk[EOFF + i])
                    pos = ent >> 16 & 65535
                    v[r * rows + pos // 64, (beg + ch) * 64 + pos % 64] = ent & 65535
    return v[:P['N']].to(torch.int32)

def c12rs_pack_raw(w: torch.Tensor, rows: int) -> dict:
    N, K = w.shape
    T, NQ = (rows // 16, K // 64)
    assert rows % 16 == 0 and N % rows == 0 and (T * NQ <= 64), 'c12rs_pack_raw: whole CTAs, one 64-bit unit mask per CTA'
    NR, dev = (N // rows, w.device)
    P = c12rs_pack(w, rows, 1)
    eb = P['eblk'].view(NR, EBLK).to(torch.int64) & 4294967295
    flag = torch.zeros((NR, NQ, T), dtype=torch.bool, device=dev)
    for r in torch.nonzero(eb[:, NQ]).flatten().tolist():
        n = int(eb[r, NQ])
        q = torch.searchsorted(eb[r, 1:NQ + 1].contiguous(), torch.arange(n, device=dev), right=True)
        flag[r, q, (eb[r, EOFF:EOFF + n] >> 16) // 64 // 16] = True
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    raw = lay_n(bits, N // 16, NQ).permute(0, 1, 4, 2, 3, 5).reshape(NR, T, NQ, 4, 32, 8).permute(0, 2, 1, 3, 4, 5)
    raw = raw.to(torch.int16).contiguous().view(torch.uint8).view(NR, NQ, T, 2048)
    unit = torch.zeros((NR, NQ, T, 2048), dtype=torch.uint8, device=dev)
    unit[..., :1536] = P['w'].view(torch.uint8).view(NR, NQ, T, 1536)
    unit = torch.where(flag[..., None], raw, unit)
    size = torch.where(flag, 2048, 1536)
    cta = size.view(NR, -1).sum(1)
    mask = (flag.view(NR, -1).to(torch.int64) << torch.arange(NQ * T, device=dev)).sum(1)
    return {'u': unit[torch.arange(2048, device=dev) < size[..., None]].contiguous(), 'mask': mask, 'base': torch.cumsum(cta, 0) - cta, 'b4': P['b4'], 'n_raw': int(flag.sum()), 'N': N}

def c12rs_unpack_raw(R: dict, rows: int, K: int) -> torch.Tensor:
    N, T, NQ = (R['N'], rows // 16, K // 64)
    NR, dev = (N // rows, R['u'].device)
    flag = (R['mask'][:, None] >> torch.arange(NQ * T, device=dev) & 1).bool().view(NR, NQ, T)
    size = torch.where(flag, 2048, 1536)
    unit = torch.zeros((NR, NQ, T, 2048), dtype=torch.uint8, device=dev)
    unit[torch.arange(2048, device=dev) < size[..., None]] = R['u']
    pl = unit[..., :1536].contiguous().view(torch.int32).view(NR, NQ, T, 3, 32, 4).permute(0, 2, 1, 3, 4, 5)
    dec = unpack_n({'w': pl.reshape(N // 16, NQ, 3, 32, 4).contiguous(), 'N': N, 'K': K, 'b4': R['b4'], 'n_esc': 0})
    raw = unit.view(torch.int16).view(NR, NQ, T, 4, 32, 8).to(torch.int32) & 65535
    raw = unlay_n(raw.permute(0, 2, 1, 4, 3, 5).reshape(N // 16, NQ, 8, 4, 4, 8), N // 16, NQ)
    fl = flag.permute(0, 2, 1).reshape(N // 16, 1, NQ, 1).expand(N // 16, 16, NQ, 64).reshape(N, K)
    return torch.where(fl, raw, dec.to(torch.int32) & 65535)

def _rs_wr_src(n: int) -> str:
    nreg = n // 2
    regs = ', '.join((f'%{i}' for i in range(nreg)))
    outs = ', '.join((f'"+f"(d[{i}])' for i in range(nreg)))
    a = ', '.join((f'%{nreg + i}' for i in range(4)))
    return f'template <> struct WR<{n}> {{\n  static __device__ __forceinline__ void mma(float* d, const u32* a, unsigned long long db) {{\n    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"\n                 : {outs}\n                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));\n  }}\n}};\n'
RS_SRC = RT_WG_SRC[:RT_WG_SRC.index('template <int NN> struct WG;')] + 'template <int NN> struct WR;\n' + ''.join((_rs_wr_src(n) for n in (16, 32))) + '\nstruct alignas(64) TMap { unsigned long long v[16]; };\nstruct RsMeta { unsigned long long mask[128]; unsigned base[128]; };  // per CTA: raw-unit bits (4 q + w), first byte of its W\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n' + C12RS_CUDA + '\n// Out[M, 8192] = X[M, 1024] @ W^T, 9-32 tokens. Wc: c12rs_pack_raw(W, 64) units, per CTA c, chunk q, warp w one unit (1536 B\n// planes or 2048 B raw), packed back to back from meta.base[c]. Grid 128, block 288: warps 0-3 = WG0 (even chunks), 4-7 = WG1\n// (odd), 8 = producer.\ntemplate <int MT, int KO>\n__global__ void __launch_bounds__(288, 1) c12rs(const unsigned char* __restrict__ Wc, u16* __restrict__ Out, int M,\n    const __grid_constant__ TMap tmx, const __grid_constant__ RsMeta meta, u32 b4) {\n  constexpr int NQ = 16, NN = 16 * MT, XB = NN * 128, WSB = 8192, SB = WSB + XB, PITCH = 72, PN = NN + 4;\n  static_assert(SB % 1024 == 0 && NN * PITCH * 2 <= SB, "slot layout");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ __align__(8) unsigned long long full[NQ];\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = blockIdx.x;\n  const unsigned long long mk = meta.mask[c];\n  const u32 sb = (smem_u32(smem_raw) + 1023u) & ~1023u;\n  unsigned char* sgen = smem_raw + (sb - smem_u32(smem_raw));\n  if (tid == 0) {\n    for (int i = 0; i < NQ; ++i) mbar_init(smem_u32(&full[i]), 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (warp == 8) {  // producer: every stage at entry (each slot is used once per call)\n    if (lane == 0) {\n      size_t off = meta.base[c];\n      for (int j = 0; j < NQ; ++j) {\n        const u32 wb = 6144u + 512u * (u32)__popc((unsigned)(mk >> (4 * j)) & 0xFu);\n        const u32 fb = smem_u32(&full[j]), dst = sb + j * SB;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(wb + XB) : "memory");\n        bulk_g2s(dst, Wc + off, wb, fb);\n        off += wb;\n        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"\n                     :: "r"(dst + WSB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(j * 64), "r"(0), "r"(fb) : "memory");\n      }\n    }\n    return;\n  }\n  const int wg = warp >> 2, w = warp & 3;\n  float d[NN / 2];\n#pragma unroll\n  for (int i = 0; i < NN / 2; ++i) d[i] = 0.f;\n  u32 a0[16], a1[16];\n  const unsigned long long d0 = sw128(sb);\n#pragma unroll\n  for (int i = 0; i < NQ / 2; ++i) {  // unrolled: a0 / a1 by i\'s parity stay in registers\n    const int q = 2 * i + wg, qs = q;\n    mbar_wait(smem_u32(&full[qs]), 0);\n    __syncwarp();  // lanes leave the wait loop on different iterations; the .aligned wgmma ops need them converged\n    const unsigned bits = (unsigned)(mk >> (4 * qs)) & 0xFu;\n    const u32 ua = sb + qs * SB + 1536u * w + 512u * (u32)__popc(bits & ((1u << w) - 1u)) + lane * 16;\n    u32* a = (i & 1) ? a1 : a0;\n    if ((bits >> w) & 1u) {  // raw BF16 unit (holds an escape): the A fragments as stored\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        const uint4 v = lds128(ua + s * 512);\n        a[4 * s] = v.x; a[4 * s + 1] = v.y; a[4 * s + 2] = v.z; a[4 * s + 3] = v.w;\n      }\n    } else {\n      const uint4 pa = lds128(ua), pb = lds128(ua + 512), pc = lds128(ua + 1024);\n      c12rs_decode(pa.x, pb.x, pc.x, b4, a);\n      c12rs_decode(pa.y, pb.y, pc.y, b4, a + 4);\n      c12rs_decode(pa.z, pb.z, pc.z, b4, a + 8);\n      c12rs_decode(pa.w, pb.w, pc.w, b4, a + 12);\n    }\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    const unsigned long long db = d0 + ((u32)(qs * SB + WSB) >> 4);\n#pragma unroll\n    for (int s = 0; s < 4; ++s) WR<NN>::mma(d, a + 4 * s, db + 2 * s);\n    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // the other A buffer\'s MMAs are done\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n  // WG1 hands its FP32 accumulators to WG0 through a dedicated region after the 16 stage slots ([64][PN] floats), so no\n  // stage slot is rewritten while another warp may still be reading it (racecheck 0; kit run midm_c12rs32 had 28 there)\n  float* P1 = reinterpret_cast<float*>(sgen + NQ * SB);\n  const int rw = w * 16 + (lane >> 2), cb = 2 * (lane & 3);  // D fragment: rows rw / rw + 8, tokens 8 jn + cb / + 1\n  if (wg == 1) {\n#pragma unroll\n    for (int jn = 0; jn < NN / 8; ++jn) {\n      const int t = 8 * jn + cb;\n      P1[rw * PN + t] = d[4 * jn]; P1[rw * PN + t + 1] = d[4 * jn + 1];\n      P1[(rw + 8) * PN + t] = d[4 * jn + 2]; P1[(rw + 8) * PN + t + 1] = d[4 * jn + 3];\n    }\n  }\n  asm volatile("bar.sync 1, 256;" ::: "memory");\n  if (wg == 1) return;\n  u16* P = reinterpret_cast<u16*>(sgen);  // slot 0 (WG0\'s first chunk, done): [token][64 features] BF16\n#pragma unroll\n  for (int jn = 0; jn < NN / 8; ++jn) {\n    const int t = 8 * jn + cb;\n    P[t * PITCH + rw] = f2bf(d[4 * jn] + P1[rw * PN + t]);\n    P[(t + 1) * PITCH + rw] = f2bf(d[4 * jn + 1] + P1[rw * PN + t + 1]);\n    P[t * PITCH + rw + 8] = f2bf(d[4 * jn + 2] + P1[(rw + 8) * PN + t]);\n    P[(t + 1) * PITCH + rw + 8] = f2bf(d[4 * jn + 3] + P1[(rw + 8) * PN + t + 1]);\n  }\n  asm volatile("bar.sync 2, 128;" ::: "memory");\n  for (int e = tid; e < M * 8; e += 128) {\n    const int t = e >> 3, qq = e & 7;\n    *reinterpret_cast<uint4*>(Out + (size_t)t * 8192 + 64 * c + qq * 8) = *reinterpret_cast<const uint4*>(P + t * PITCH + qq * 8);\n  }\n}\n'
C12RS_ON = True
C12RS_MIN_M = 17
_RS_KERNELS: dict = {}

class _RsMeta(ctypes.Structure):
    _fields_ = [('mask', ctypes.c_uint64 * 128), ('base', ctypes.c_uint32 * 128)]

def _rs_smem(mt: int) -> int:
    return 16 * (8192 + 16 * mt * 128) + 1024 + 64 * (16 * mt + 4) * 4

def _rs_kernel(mt: int, ko: int):
    k = _RS_KERNELS.get((mt, ko))
    if k is None:
        k = _RS_KERNELS[mt, ko] = _farm_ck(RS_SRC, f'c12rs<{mt}, {ko}>', compute_capability='90a')
        k.set_shared_memory_config(_rs_smem(mt))
    return k
_rs_prev_prepare_fn, _rs_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _rs_prev_prepare_fn(weights)
    w = state.get('o')
    if w is not None and w.dtype == torch.bfloat16 and (tuple(w.shape) == (8192, 1024)) and w.is_contiguous():
        try:
            R = c12rs_pack_raw(w, 64)
        except RuntimeError:
            R = None
        if R is not None:
            meta = _RsMeta()
            for i, (m, b) in enumerate(zip(R['mask'].tolist(), R['base'].tolist())):
                meta.mask[i], meta.base[i] = (m & 18446744073709551615, b)
            state['c12rs'] = {'w': R['u'], 'meta': meta, 'b4': R['b4'], 'raw_units': R['n_raw'], 'bytes': int(R['u'].numel())}
            _rs_kernel(2, 0)
            torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    rs = state.get('c12rs')
    if not C12RS_ON or rs is None or layer != 'o' or (not max(BFO_MIN_M, C12RS_MIN_M) <= M <= BFO_MAX_M) or (N != 8192) or (K != 1024) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _rs_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    mt = 1 if M <= 16 else 2
    args = [ctypes.c_void_p(rs['w'].data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(M), _bfo_x_tmap(x, mt), rs['meta'], ctypes.c_uint32(rs['b4'])]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_rs_kernel(mt, 0).func, 128, 1, 1, 288, 1, 1, _rs_smem(mt), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel c12rs: {rc}')
    return out
SKC_RS_ON = True
SKC_RS_SET = {('pooler', 4)}

def _skcrs_patch(s: str, old: str, new: str) -> str:
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
_SKCRS_LOOP_START = '    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n      __syncwarp();\n      const u32 stg = sb + st * SST;\n'
_SKCRS_LOOP_END = '      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n'
_SKCRS_LOOP = '    // skcrs: warpgroup warp / 4 owns one m64 tile = skc tiles 4 (warp / 4) .. + 3 (TW 1: tile = warp); A = this warp\'s 16 rows\n    // decoded from its natural-K c12n planes, B = stage j\'s 64-column block of the XL 2 x box (K-major SW128, SBO 1024)\n    float dd[4 * G];\n#pragma unroll\n    for (int i = 0; i < 4 * G; ++i) dd[i] = 0.f;\n    u32 a0[16], a1[16];\n    const unsigned long long db0 = sw128(xb0);\n    for (int j = 0; j < NST; j += 2) {  // NST even (prepare checks): a0 / a1 by the stage\'s parity stay registers\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int jj = j + h, st = jj % NB;\n        u32* a = h ? a1 : a0;\n        mbar_wait(smem_u32(&full[st]), (jj / NB) & 1);\n        __syncwarp();\n        const u32 ua = sb + st * SST + warp * 1536 + lane * 16;\n        const uint4 pa = lds128(ua), pb = lds128(ua + 512), pc = lds128(ua + 1024);\n        c12rs_decode(pa.x, pb.x, pc.x, b4, a);\n        c12rs_decode(pa.y, pb.y, pc.y, b4, a + 4);\n        c12rs_decode(pa.z, pb.z, pc.z, b4, a + 8);\n        c12rs_decode(pa.w, pb.w, pc.w, b4, a + 12);\n        __syncwarp();  // the slot\'s planes are in registers and B comes from the resident x box: release the slot now\n        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n        const unsigned long long db = db0 + (unsigned long long)((jj * XSEG * 128) >> 4);\n#pragma unroll\n        for (int s = 0; s < 4; ++s) WR<8 * G>::mma(dd, a + 4 * s, db + 2 * s);\n        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // the other A buffer\'s MMAs are done\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n    for (int g = 0; g < G; ++g)\n#pragma unroll\n      for (int e = 0; e < 4; ++e) acc[0][g][e] = dd[4 * g + e];  // wgmma D fragment = the m16n8 accumulator layout\n'
SKC_RS_SRC = _skcrs_patch(SKC_XB_SRC, '  return (unsigned)(s * 128 + ((c ^ (s & 7)) << 4) + (kl & 7) * 2);\n}\n', '  return (unsigned)(s * 128 + ((c ^ (s & 7)) << 4) + (kl & 7) * 2);\n}\n' + C12RS_CUDA + 'template <int NN> struct WR;\n' + _rs_wr_src(32) + '\n// skcrs: 128B-swizzled K-major operand descriptor (start >> 4, LBO 16 B, SBO 1024 B = 8 rows, 128B swizzle)\n__device__ __forceinline__ unsigned long long sw128(u32 saddr) {\n  return (unsigned long long)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n}\n')
SKC_RS_SRC = _skcrs_patch(SKC_RS_SRC, '__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm_xb(const uint4*', '__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm_xr(const uint4*')
SKC_RS_SRC = _skcrs_patch(SKC_RS_SRC, '  constexpr int XSEG = 8 * G;  // rows in the box (8G)\n', '  constexpr int XSEG = 8 * G;  // rows in the box (8G)\n  static_assert(TW == 1 && SPS == 1 && XL == 2 && G == 4 && TT % 4 == 0, "skcrs: 16-row tile per warp, m64 per WG, XL 2 box");\n')
_i = SKC_RS_SRC.index(_SKCRS_LOOP_START)
_j = SKC_RS_SRC.index(_SKCRS_LOOP_END, _i) + len(_SKCRS_LOOP_END)
assert SKC_RS_SRC.count(_SKCRS_LOOP_START) == 1
SKC_RS_SRC = SKC_RS_SRC[:_i] + _SKCRS_LOOP + SKC_RS_SRC[_j:]
_SKCRS_KERNELS: dict = {}

def _skcrs_cfg(cfg: tuple) -> tuple:
    tt, tw, kp, nb, sps = cfg
    return (tt, 1, kp, nb, sps)
_XR_COMPILE = _farm_ck
def _skcrs_kernel(cfg: tuple, g: int, k: int, cr: int, mc: int):
    key = (*cfg, g, cr, mc, SKC_REL, SKC_PL)
    kern = _SKCRS_KERNELS.get(key)
    if kern is None:
        tt, tw, kp, nb, sps = cfg
        for pl, s_ in ((0, SKC_RS_SRC_REL if SKC_REL else SKC_RS_SRC), (1, SKC_RS_SRC_PL_REL if SKC_REL else SKC_RS_SRC_PL)):
            _SKCRS_KERNELS[key[:-1] + (pl,)] = _XR_COMPILE(s_, f'skc_mm_xr<{tt}, 1, {g}, {nb}, {sps}, 0, {cr}, {mc}, 2>', compute_capability='90a')
        kern = _SKCRS_KERNELS[key]
    need = max(_skcxb_smem(cfg, g, k, 2), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern
_skcrs_parent_prepare, _skcrs_parent_fn = (prepare, _skc_kernel_fn)

def prepare(weights: Weights):
    state = _skcrs_parent_prepare(weights)
    rs = {}
    for layer, g in sorted(SKC_RS_SET):
        cfg = SKC_TABLE.get((layer, g))
        if cfg is None or layer not in state.get('skc', {}) or (layer, g) not in SKC_XB_SET or _skc_xs(cfg, layer, g):
            continue
        tt, tw, kp, nb, sps = cfg
        n, k = weights[layer].shape
        if tt % 4 or sps != 1 or k // kp // 64 % 2:
            continue
        try:
            C = c12n_pack(weights[layer])
        except RuntimeError:
            continue
        crl = _skc_escapes_cr(C, tt, kp) if SKC_CR else None
        rcfg, cr = (_skcrs_cfg(cfg), int(crl is not None))
        mc = 0
        if cr and state['skc'][layer].get(('mc', g), 0):
            kern = _skcrs_kernel(rcfg, g, k, cr, SKC_MC)
            nblk = n // (16 * tt) * kp
            lc, keep = _skc_cluster_cfg(nblk, 32 * (tt + 2), _skcxb_smem(rcfg, g, k, 2), torch.cuda.current_stream().cuda_stream, SKC_MC)
            ncl = ctypes.c_int()
            rc = torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(ncl), kern.func, ctypes.byref(lc))
            mc = SKC_MC if rc == 0 and ncl.value * SKC_MC >= nblk else 0
        _skcrs_kernel(rcfg, g, k, cr, mc)
        rs[layer] = {'C': C, 'lists': crl if crl is not None else _skc_escapes(C, tt, kp), 'cr': cr, 'mc': mc}
    torch.cuda.synchronize()
    state['skcrs'] = rs
    return state

def _skcrs_kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    g = (M + 7) // 8
    R = state.get('skcrs', {}).get(layer)
    scfg = SKC_TABLE.get((layer, g)) if SKC_MIN_M.get(layer, 33) <= M <= 32 else None
    if not SKC_RS_ON or R is None or scfg is None or ((layer, g) not in SKC_RS_SET) or (M != 8 * g) or (int(SKC_XB_ON) != 2) or (not x.is_contiguous()) or x.data_ptr() % 16 or (R['mc'] and K // scfg[2] // 64 % R['mc']):
        return _skcrs_parent_fn(data, state)
    tt, tw, kp, nb, sps = scfg
    rcfg, mc, cr = (_skcrs_cfg(scfg), R['mc'], R['cr'])
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous():
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    esc, eoff, etoff = R['lists']
    tf = state['skc'][layer]['tf', tt, kp]
    nrg = N // (16 * tt)
    kern, smem = (_skcrs_kernel(rcfg, g, K, cr, mc), _skcxb_smem(rcfg, g, K, 2))
    tmap = _skcxb_tmap(x, K, K // kp // 64, g, 2, mc)
    args = [ctypes.c_void_p(R['C']['w'].data_ptr()), ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(tf[:nrg].data_ptr()), ctypes.c_void_p(tf[nrg:].data_ptr()), ctypes.c_void_p(eoff.data_ptr()), ctypes.c_void_p(etoff.data_ptr()), ctypes.c_void_p(esc.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(kp), ctypes.c_uint(R['C']['b4']), tmap]
    args = _skc_pl_args(args) if SKC_PL else args
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    if mc:
        lc, keep = _skc_cluster_cfg(nrg * kp, 32 * (tt + 2), smem, torch.cuda.current_stream().cuda_stream, mc)
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(lc), kern.func, arr, None)
    else:
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, nrg * kp, 1, 1, 32 * (tt + 2), 1, 1, smem, torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0 and mc:
        R['mc'] = 0
        return _skcrs_kernel_fn(data, state)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel skc_mm_xr: {rc}')
    return out
_skc_kernel_fn = _skcrs_kernel_fn
_BigM.nocl = False
SKC_QKV_MIN = 8
BIGM128_MIN = 128
BIGM256_MIN = 256
BIGM_NOCL = False
SKC_G5_MAX = 32
SKC5_TABLE = {'qkv_gate': (9, 1, 8, 8, 1), 'pooler': (16, 2, 8, 5, 1), 'unpooler': (16, 2, 4, 5, 1)}
SKC5_SRC = SKC_SRC
for _old, _new in (('  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n', '  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n  static_assert(!XS && G == 5, "SKC5: the x-staged path and 40 token rows only");\n  constexpr int TKN = 8 * G;  // tokens with escape corrections: lane and lane + 32\n'), ('  __shared__ __align__(16) float ec[ESB][32];', '  __shared__ __align__(16) float ec[ESB][TKN];'), ("    float rs = 0.f;  // crow: running sum of compact row rr for this lane's token\n", "    float rs = 0.f, rs2 = 0.f;  // crow: running sums of compact row rr for this lane's tokens lane, lane + 32\n"), ('    auto put = [&](int e, int hx, float v) {\n      if (!CR) { ec[e][lane] = v; return; }\n      const int r = (int)((u32)hx >> 24);\n      if (r != rr) { if (rr >= 0) ec[rr][lane] = rs; rs = v; rr = r; } else rs += v;\n    };\n', '    auto put = [&](int e, int hx, float v, float v2) {\n      if (!CR) { ec[e][lane] = v; if (lane + 32 < TKN) ec[e][lane + 32] = v2; return; }\n      const int r = (int)((u32)hx >> 24);\n      if (r != rr) {\n        if (rr >= 0) { ec[rr][lane] = rs; if (lane + 32 < TKN) ec[rr][lane + 32] = rs2; }\n        rs = v; rs2 = v2; rr = r;\n      } else { rs += v; rs2 += v2; }\n    };\n'), ('            put(e, h.x, fmaf(xv[u], bf2f((u32)h.y >> 16), -xv[u] * bf2f((u32)h.y & 0xffffu)));', '            put(e, h.x, fmaf(xv[u], bf2f((u32)h.y >> 16), -xv[u] * bf2f((u32)h.y & 0xffffu)), 0.f);  // XS: not in SKC5'), ('      for (int e = 0; e < n; ++e) {  // lane = token\n', "      const u16* xr0 = (const u16*)(smem + (size_t)lane * XS1);  // SKC5: this lane's token rows, lane and lane + 32\n      const u16* xr1 = (const u16*)(smem + (size_t)(lane + 32) * XS1);\n      for (int e = 0; e < n; ++e) {  // lane = token\n"), ('        const float xv = lane < M ? bf2f(*(const u16*)(smem + (size_t)lane * XS1 + kl * 2)) : 0.f;\n        put(e, h.x, fmaf(xv, wt, -xv * wd));\n', '        const float xv = lane < M ? bf2f(xr0[kl]) : 0.f;\n        const float xv2 = lane + 32 < M ? bf2f(xr1[kl]) : 0.f;\n        put(e, h.x, fmaf(xv, wt, -xv * wd), fmaf(xv2, wt, -xv2 * wd));\n'), ('    if (CR && rr >= 0) ec[rr][lane] = rs;\n', '    if (CR && rr >= 0) { ec[rr][lane] = rs; if (lane + 32 < TKN) ec[rr][lane + 32] = rs2; }\n')):
    assert SKC5_SRC.count(_old) == 1, _old[:60]
    SKC5_SRC = SKC5_SRC.replace(_old, _new)
_SKC5_KERNELS: dict = {}

def _skc5_kernel(cfg: tuple, k: int, cr: int):
    key = (*cfg, cr, SKC_REL)
    kern = _SKC5_KERNELS.get(key)
    if kern is None:
        tt, tw, kp, nb, sps = cfg
        kern = _farm_ck(SKC5_SRC_REL if SKC_REL else SKC5_SRC, f'skc_mm<{tt}, {tw}, 5, {nb}, {sps}, 0, {cr}, 0>')
        _SKC5_KERNELS[key] = kern
    need = max(_skc_smem(cfg, 5, k), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern
BFO3_MAX = 32
RT_HI_MAX = 512
SKC_G5_MAX_BY = {}
BIGM128_MIN_BY = {'qkv_gate': 113}
BIGM256_MIN_BY = {'qkv_gate': 248, 'pooler': 192}
RANGE_BAND_LO = 129
_RANGE_LT_BAND: dict = {}
_range_prev_prepare, _range_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _range_prev_prepare(weights)
    stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    nocl = {}
    for (layer, m), cfg in BIGM_TABLE.items():
        if cfg[2] != 1 or cfg[3] != 1 or (layer, m) not in state.get('bigm', {}):
            continue
        key = (layer, m, cfg, 'nocl')
        if key not in _BIGM_COMPILED:
            w = state[f'{layer}_tc{cfg[1]}'] if cfg[4] else state[layer]
            n, k = state[layer].shape
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
            out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
            b = _BigM(*cfg)
            b.nocl = True
            _BIGM_COMPILED[key] = cute.compile(b, _bigm_ct(x), _bigm_ct(w), _bigm_ct(out), stream)
        nocl[layer, m] = _BIGM_COMPILED[key]
    state['bigm_nocl'] = nocl
    band, lib = (_RANGE_LT_BAND, _lt_lib())
    gen = torch.Generator(device='cuda').manual_seed(0)
    for (layer, m), cfg in LT_TABLE.items():
        if m != 256 or lib is None or (layer, m) not in state.get('lt', {}) or any((k[0] == layer for k in band)):
            continue
        w = state[layer]
        n, k = w.shape
        for t in range(RANGE_BAND_LO, 256):
            plan = _lt_plan(*lib, n, k, t, cfg)
            if plan is None:
                continue
            x = torch.randn((t, k), generator=gen, device=w.device).to(torch.bfloat16)
            out = torch.empty((t, n), dtype=torch.bfloat16, device=w.device)
            _lt_run(*lib, plan, x, w, out)
            want = _bf16_gemm_dispatch_impl(x, w, None).float()
            if float((out.float() - want).norm() / want.norm()) <= 0.001:
                band[layer, t] = plan
    state['lt_band'] = band
    for layer, cfg in SKC5_TABLE.items():
        P = state.get('skc', {}).get(layer)
        if P is not None and (cfg[0], cfg[2]) in P:
            _skc5_kernel(cfg, state[layer].shape[1], int(P.get(('cr', cfg[0], cfg[2])) is not None))
    if 'bfo_w' in state:
        _bfo_kernel(3, 1, 1, 0)
    rt = state.get('rt', {})
    if 'img' in rt:
        rt['r6'] = (torch.zeros(4096, dtype=torch.int32, device=rt['img'].device), torch.zeros(4096, dtype=torch.int32, device=rt['img'].device))
    torch.cuda.synchronize()
    return state

def _range_out(data, M, N, x, dtype=torch.bfloat16):
    given = data.get('out')
    if given is not None and given.dtype == dtype and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        return given
    return torch.empty((M, N), dtype=dtype, device=x.device)

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    SKC_MIN_M['qkv_gate'] = SKC_QKV_MIN
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    rt = state.get('rt', {})
    if layer == 'router' and 256 < M <= RT_HI_MAX and ('r6' in rt) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        out = _range_out(data, M, 256, x, torch.float32)
        cnt, flag = rt['r6']
        tgn = (M + RTP4_T - 1) // RTP4_T
        args = [ctypes.c_void_p(rt['img'].data_ptr()), _rt_x_tmap(x, RTP4_T), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(M), ctypes.c_int(tgn)]
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_rtp4_kernel().func, 4 * tgn * RTP4_KP, 1, 1, 192, 1, 1, _RTP4_SMEM, torch.cuda.current_stream()._as_parameter_, arr, None)
        if rc != 0:
            raise RuntimeError(f'cuLaunchKernel rt_wp4 (R6): {rc}')
        return out
    if layer == 'o' and 33 <= M <= BFO3_MAX and ('bfo_w' in state) and (N == 8192) and (cfg['k'] == 1024) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        out = _range_out(data, M, N, x)
        args = [ctypes.c_void_p(state['bfo_w'].data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(M), _bfo_x_tmap(x, 3)]
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_bfo_kernel(3, 1, 1, 0).func, 128, 1, 1, 32 * 5, 1, 1, _bfo_smem(3), torch.cuda.current_stream()._as_parameter_, arr, None)
        if rc != 0:
            raise RuntimeError(f'cuLaunchKernel bfo MT 3 (R2): {rc}')
        return out
    P5 = state.get('skc', {}).get(layer) if 33 <= M <= SKC_G5_MAX_BY.get(layer, SKC_G5_MAX) and layer in SKC5_TABLE else None
    if P5 is not None and (SKC5_TABLE[layer][0], SKC5_TABLE[layer][2]) in P5 and (N == state[layer].shape[0]) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        tt, tw, kp, nb, sps = cfg5 = SKC5_TABLE[layer]
        K, C = (cfg['k'], state['c12'][layer])
        out = _range_out(data, M, N, x)
        crl = P5.get(('cr', tt, kp))
        esc, eoff, etoff = crl if crl is not None else P5[tt, kp]
        tf = P5['tf', tt, kp]
        nrg = N // (16 * tt)
        kern = _skc5_kernel(cfg5, K, int(crl is not None))
        args = [ctypes.c_void_p(C['w'].data_ptr()), ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(tf[:nrg].data_ptr()), ctypes.c_void_p(tf[nrg:].data_ptr()), ctypes.c_void_p(eoff.data_ptr()), ctypes.c_void_p(etoff.data_ptr()), ctypes.c_void_p(esc.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(kp), ctypes.c_uint(C['b4']), (ctypes.c_uint8 * 128)()]
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, nrg * kp, 1, 1, 32 * (tt // tw + 2), 1, 1, _skc_smem(cfg5, 5, K), torch.cuda.current_stream()._as_parameter_, arr, None)
        if rc != 0:
            raise RuntimeError(f'cuLaunchKernel skc_mm G5 (R2): {rc}')
        return out
    hi = 128 if BIGM128_MIN_BY.get(layer, BIGM128_MIN) <= M < 128 else 256 if BIGM256_MIN_BY.get(layer, BIGM256_MIN) <= M < 256 else None
    if hi is not None and layer != 'router' and (N == state[layer].shape[0]) and x.is_contiguous() and (x.data_ptr() % 16 == 0):
        plan = state.get('lt_band', {}).get((layer, M)) if hi == 256 else None
        if plan is not None:
            out = _range_out(data, M, N, x)
            _lt_run(*_LT_LIB, plan, x, state[layer], out)
            return out
        f = state['bigm'].get((layer, hi))
        if f is not None and (not (hi == 256 and (layer, 256) in state.get('lt', {}))):
            out = _range_out(data, M, N, x)
            _, bn, _, _, tc = BIGM_TABLE[layer, hi]
            w = state[f'{layer}_tc{bn}'] if tc else state[layer]
            f(_bigm_ct(x), _bigm_ct(w), _bigm_ct(out), _cuda.CUstream(torch.cuda.current_stream().cuda_stream))
            return out
    if BIGM_NOCL:
        key = (layer, M)
        f = state.get('bigm_nocl', {}).get(key)
        if f is not None and state['bigm'].get(key) is not None:
            saved = state['bigm'][key]
            state['bigm'][key] = f
            try:
                return _range_prev_kernel_fn(data, state)
            finally:
                state['bigm'][key] = saved
    return _range_prev_kernel_fn(data, state)
SKC_PL = 1
LKP_LINE = '  const int LKP = __ffs(KP) - 1;  // PL-SKC: KP is a power of two (prepare asserts it): shifts, not divisions\n'
_PL_PAIRS = (('const u16* __restrict__ X, u16* __restrict__ OUT, unsigned* __restrict__ tcnt,\n       unsigned* __restrict__ flag, const int* __restrict__ eoff, const int* __restrict__ etoff, const int2* __restrict__ esc,\n       int M, int N, int K, int KP, u32 b4, const __grid_constant__ TMap tmx) {', 'const u16* __restrict__ X, unsigned* __restrict__ tcnt, const int* __restrict__ eoff,\n       int M, int KP, int K, int N, u16* __restrict__ OUT, unsigned* __restrict__ flag, const int* __restrict__ etoff,\n       const int2* __restrict__ esc, u32 b4, const __grid_constant__ TMap tmx) {  // PL-SKC: the first 48 bytes first'), ('  const int NQ = K / 64, KC = K / KP, Q = KC / 64, NST = Q / SPS, XS1 = 2 * KC + 16;  // XS1 = 16 mod 128\n', LKP_LINE + '  const int NQ = K >> 6, KC = K >> LKP, Q = KC >> 6, NST = Q / SPS, XS1 = 2 * KC + 16;  // XS1 = 16 mod 128\n'), ('  const int rg = MC ? (int)(blockIdx.x / CS) / KP * CS + (int)(blockIdx.x % CS) : (int)blockIdx.x / KP;\n  const int kp = MC ? (int)(blockIdx.x / CS) % KP : (int)blockIdx.x - rg * KP, T0 = rg * TT;\n', '  const int rg = MC ? ((int)(blockIdx.x / CS) >> LKP) * CS + (int)(blockIdx.x % CS) : (int)blockIdx.x >> LKP;\n  const int kp = MC ? (int)(blockIdx.x / CS) & (KP - 1) : (int)blockIdx.x - rg * KP, T0 = rg * TT;\n'), ('      if (lz_tk % KP == 0) {', '      if ((lz_tk & (KP - 1)) == 0) {'), ('          const unsigned want = lz_tk / KP + 1;', '          const unsigned want = (lz_tk >> LKP) + 1;'))

def _pl_edit(s: str) -> str:
    for old, new in _PL_PAIRS:
        assert s.count(old) == 1, old[:80]
        s = s.replace(old, new)
    return s
SKC_RS_SRC_PL = _pl_edit(SKC_RS_SRC)
_PL_ORDER = (0, 1, 3, 5, 8, 11, 10, 9, 2, 4, 6, 7, 12, 13)

def _skc_pl_args(args: list) -> list:
    return [args[i] for i in _PL_ORDER]
C12_PL = 1
_C12_PL_OLD = 'c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4,\n    const __grid_constant__ TMap tmx) {'
_C12_PL_NEW = 'c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4, u16* __restrict__ Out,\n    const __grid_constant__ TMap tmx) {  // PL-C12: the first 48 bytes first'
assert C12_SRC.count(_C12_PL_OLD) == 1
C12_SRC_PL = C12_SRC.replace(_C12_PL_OLD, _C12_PL_NEW)
SKC_PL_LAYERS = ('qkv_gate',)
SKC_SRC_PL, SKC_XB_SRC_PL = (_pl_edit(SKC_SRC), _pl_edit(SKC_XB_SRC))

def _skc_pl(layer: str | None) -> int:
    return int(bool(SKC_PL) and layer in SKC_PL_LAYERS)

class _BigMK8:

    def __init__(self, tm: int, bn: int, cm: int=1, kp: int=1, tc: bool=False):
        assert tm in (128, 256) and bn % 16 == 0 and (bn <= 256) and (cm == 1 or kp == 1)
        self.tm, self.bn, self.cm, self.kp, self.tc = (tm, bn, cm, kp, tc)
        self.threads = 384
        self.epi_tile = (128, min(32, bn))
        self.epi_stage = 4 if kp == 1 else 1
        self.stages = (_BIGM_SMEM - 1024 - self.epi_tile[0] * self.epi_tile[1] * 2 * self.epi_stage) // ((tm + bn) * _BIGM_BK * 2)
        self.n_acc = tm * bn // 256
        self.n_own = -(-8 // kp)
        self.slot = 32 * self.n_acc * 4
        assert self.n_acc % 4 == 0 and (kp == 1 or ((kp - 1) * self.n_own + 8) * self.slot <= self.stages * (tm + bn) * _BIGM_BK * 2)

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, out: cute.Tensor, stream: _cuda.CUstream):
        bf16 = cutlass.BFloat16
        kmaj = cute.nvgpu.OperandMajorMode.K
        self.mma = _sm90.make_trivial_tiled_mma(bf16, bf16, kmaj, kmaj, cutlass.Float32, (2, 1, 1), tiler_mn=(64, self.bn))
        self.tile = (self.tm, self.bn, _BIGM_BK)
        self.lay_o = _LayoutEnum.from_tensor(out)
        sA = _sm90.make_smem_layout_a(_LayoutEnum.from_tensor(x), self.tile, bf16, self.stages)
        sB = _sm90.make_smem_layout_b(_LayoutEnum.from_tensor(w), self.tile, bf16, self.stages)
        sC = _sm90.make_smem_layout_epi(bf16, self.lay_o, self.epi_tile, self.epi_stage)
        opB = _cpasync.CopyBulkTensorTileG2SMulticastOp() if self.cm > 1 else _cpasync.CopyBulkTensorTileG2SOp()
        tma_a, tA = _cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileG2SOp(), x, cute.slice_(sA, (None, None, 0)), (self.tm, _BIGM_BK))
        tma_b, tB = _cpasync.make_tiled_tma_atom(opB, w, cute.slice_(sB, (None, None, 0)), (self.bn, _BIGM_BK), num_multicast=self.cm)
        tma_c, tC = _cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileS2GOp(), out, cute.slice_(sC, (None, None, 0)), self.epi_tile)

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, self.stages * 2]
            rbar: cute.struct.MemRange[cutlass.Int64, 8]
            a: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sA)], 1024]
            b: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sB)], 1024]
            c: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(sC)], 1024]
        self.storage = Storage
        gm = (cute.size(x, mode=[0]) + self.tm - 1) // self.tm
        gm = (gm + self.cm - 1) // self.cm * self.cm
        self.kernel(tma_a, tA, tma_b, tB, tma_c, tC, out, self.mma, sA, sB, sC).launch(grid=(gm, (cute.size(out, mode=[1]) + self.bn - 1) // self.bn, self.kp), block=(self.threads, 1, 1), cluster=None if self.nocl and self.cm == 1 and (self.kp == 1) else (self.cm, 1, self.kp), stream=stream)

    @cute.kernel
    def kernel(self, tma_a: cute.CopyAtom, mA: cute.Tensor, tma_b: cute.CopyAtom, mB: cute.Tensor, tma_c: cute.CopyAtom, mC: cute.Tensor, mO: cute.Tensor, mma: cute.TiledMma, sA_l: cute.ComposedLayout, sB_l: cute.ComposedLayout, sC_l: cute.ComposedLayout):
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp == 0:
            _cpasync.prefetch_descriptor(tma_a)
            _cpasync.prefetch_descriptor(tma_b)
            _cpasync.prefetch_descriptor(tma_c)
        cl = cute.make_layout((self.cm, 1, self.kp))
        cl_coord = cl.get_flat_coord(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
        mask_b = cute.make_layout_image_mask(cl, cl_coord, mode=0) if self.cm > 1 else 0
        tx = cute.size_in_bytes(cutlass.BFloat16, cute.slice_(sA_l, (None, None, 0))) + cute.size_in_bytes(cutlass.BFloat16, cute.slice_(sB_l, (None, None, 0)))
        st = _SmemAllocator().allocate(self.storage)
        if cutlass.const_expr(self.kp > 1):
            if tidx == 0:
                for i in cutlass.range_constexpr(8):
                    cute.arch.mbarrier_init(st.rbar.data_ptr() + i, 1)
        pipe = _pipeline.PipelineTmaAsync.create(barrier_storage=st.bars.data_ptr(), num_stages=self.stages, producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread), consumer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread, self.cm * 8), tx_count=tx, cta_layout_vmnk=cute.make_layout((1, self.cm, 1, self.kp)), defer_sync=True)
        _pipeline.pipeline_init_arrive(cluster_shape_mn=(self.cm, 1), is_relaxed=True)
        sA = st.a.get_tensor(sA_l.outer, swizzle=sA_l.inner)
        sB = st.b.get_tensor(sB_l.outer, swizzle=sB_l.inner)
        sC = st.c.get_tensor(sC_l.outer, swizzle=sC_l.inner)
        gA = cute.local_tile(mA, cute.slice_(self.tile, (None, 0, None)), (bx, None, 0))
        if cutlass.const_expr(self.tc):
            gB = cute.local_tile(mB, cute.slice_(self.tile, (0, None, None)), (None, 0, 0))
        else:
            gB = cute.local_tile(mB, cute.slice_(self.tile, (0, None, None)), (by, None, 0))
        gC = cute.local_tile(mC, cute.slice_(self.tile, (None, None, 0)), (bx, by, 0))
        tAsA, tAgA = _cpasync.tma_partition(tma_a, 0, cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA, 0, 2))
        tBsB, tBgB = _cpasync.tma_partition(tma_b, cl_coord[0], cute.make_layout(self.cm), cute.group_modes(sB, 0, 2), cute.group_modes(gB, 0, 2))
        k_all = cute.size(gA, mode=[2])
        k_cnt = k_all // self.kp
        k_rem = k_all - k_cnt * self.kp
        k_beg = bz * k_cnt + (bz if bz < k_rem else k_rem)
        if bz < k_rem:
            k_cnt = k_cnt + 1
        k_w = k_beg + (by * k_all if self.tc else 0)
        wg = cute.arch.make_warp_uniform(tidx // 128)
        thr = mma.get_slice(tidx - 128)
        tCrA = mma.make_fragment_A(thr.partition_A(sA))
        tCrB = mma.make_fragment_B(thr.partition_B(sB))
        acc = cute.make_rmem_tensor(thr.partition_C(gC).shape, cutlass.Float32)
        _pipeline.pipeline_init_wait(cluster_shape_mn=(self.cm, 1))
        if wg == 0:
            cute.arch.setmaxregister_decrease(40)
            if warp == 0:
                prod = _pipeline.make_pipeline_state(_pipeline.PipelineUserType.Producer, self.stages)
                for kt in range(k_cnt):
                    pipe.producer_acquire(prod)
                    bar = pipe.producer_get_barrier(prod)
                    cute.copy(tma_b, tBgB[None, k_w + kt], tBsB[None, prod.index], tma_bar_ptr=bar, mcast_mask=mask_b)
                    cute.copy(tma_a, tAgA[None, k_beg + kt], tAsA[None, prod.index], tma_bar_ptr=bar)
                    pipe.producer_commit(prod)
                    prod.advance()
                pipe.producer_tail(prod)
            if cutlass.const_expr(self.kp > 1):
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
        else:
            cute.arch.setmaxregister_increase(232)
            rd = _pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer, self.stages)
            rl = _pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer, self.stages)
            nkb = cute.size(tCrA, mode=[2])
            acc.fill(0.0)
            mma.set(_wgmma.Field.ACCUMULATE, True)
            _wgmma.fence()
            pipe.consumer_wait(rd)
            for kb in cutlass.range_constexpr(nkb):
                cute.gemm(mma, acc, tCrA[None, None, kb, rd.index], tCrB[None, None, kb, rd.index], acc)
            _wgmma.commit_group()
            rd.advance()
            for kt in cutlass.range(1, k_cnt, unroll=2):
                pipe.consumer_wait(rd)
                for kb in cutlass.range_constexpr(nkb):
                    cute.gemm(mma, acc, tCrA[None, None, kb, rd.index], tCrB[None, None, kb, rd.index], acc)
                _wgmma.commit_group()
                _wgmma.wait_group(1)
                pipe.consumer_release(rl)
                rl.advance()
                rd.advance()
            _wgmma.wait_group(0)
            pipe.consumer_release(rl)
            rl.advance()
            if cutlass.const_expr(self.kp > 1):
                n_acc = cute.size(acc)
                recv = (self.kp - 1) * self.n_own * self.slot
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                ring = cute.recast_ptr(st.a.data_ptr(), dtype=cutlass.Float32)
                lb = cute.arch.inline_ptx('mov.u32 {$w0}, {$r0};', write_only_types=[cutlass.Int32], read_only_args=[ring])
                wi = warp - 4
                lane = tidx % 32
                owner = wi * self.kp // 8
                li = wi - (owner * 8 + self.kp - 1) // self.kp
                if owner != bz:
                    stg = lb + recv + wi * self.slot
                    for j in cutlass.range_constexpr(n_acc // 4):
                        cute.arch.inline_ptx('st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};', read_only_args=[stg + j * 512 + lane * 16, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    cute.arch.sync_warp()
                    if lane == 0:
                        sp = bz - (1 if bz > owner else 0)
                        dst = cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Int32], read_only_args=[lb + (sp * self.n_own + li) * self.slot, owner])
                        rbar = cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Int32], read_only_args=[st.rbar.data_ptr() + li, owner])
                        cute.arch.inline_ptx('cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];', read_only_args=[dst, stg, cutlass.Int32(self.slot), rbar])
                        cute.arch.inline_ptx('cp.async.bulk.commit_group;')
                        cute.arch.inline_ptx('cp.async.bulk.wait_group.read 0;')
                else:
                    if lane == 0:
                        cute.arch.mbarrier_arrive_and_expect_tx(st.rbar.data_ptr() + li, (self.kp - 1) * self.slot)
                    cute.arch.mbarrier_wait(st.rbar.data_ptr() + li, 0)
                    for sp in cutlass.range_constexpr(self.kp - 1):
                        base = lb + (sp * self.n_own + li) * self.slot + lane * 16
                        for j in cutlass.range_constexpr(n_acc // 4):
                            v0, v1, v2, v3 = cute.arch.inline_ptx('ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];', write_only_types=[cutlass.Float32] * 4, read_only_args=[base + j * 512])
                            acc[4 * j] = acc[4 * j] + v0
                            acc[4 * j + 1] = acc[4 * j + 1] + v1
                            acc[4 * j + 2] = acc[4 * j + 2] + v2
                            acc[4 * j + 3] = acc[4 * j + 3] + v3
                    ldm = cute.size(mO, mode=[1])
                    nrow = cute.size(mO, mode=[0])
                    obase = mO.iterator.toint()
                    row0 = bx * self.tm + (wg - 1) * 64 + wi % 4 * 16 + lane // 4
                    col0 = by * self.bn + lane % 4 * 2
                    for p2 in cutlass.range_constexpr(n_acc // 2):
                        v1, v2, mi = (p2 % 2, p2 // 2 % (self.bn // 8), p2 // self.bn)
                        r = row0 + 128 * mi + 8 * v1
                        c = col0 + 8 * v2
                        pk = cute.arch.inline_ptx('cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};', write_only_types=[cutlass.Int32], read_only_args=[acc[2 * p2 + 1], acc[2 * p2]])
                        cute.arch.inline_ptx('st.global.b32 [{$r0}], {$r1};', read_only_args=[obase + cutlass.Int64(r * ldm + c) * 2, pk], predicate=(r < nrow) & (c < ldm))
            if cutlass.const_expr(self.kp == 1):
                r2s = cute.make_tiled_copy_S(_sm90.get_smem_store_op(self.lay_o, elem_ty_d=cutlass.BFloat16, elem_ty_acc=cutlass.Float32), cute.make_tiled_copy_C_atom(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.lay_o.is_m_major_c(), 4), cutlass.BFloat16), mma))
                thr_r2s = r2s.get_slice(tidx - 128)
                tRS_sD = thr_r2s.partition_D(sC)
                tRS_acc = r2s.retile(acc)
                rd_shape = cute.make_layout(cute.shape(thr_r2s.partition_S(sC))[:3]).shape
                rD = cute.make_rmem_tensor(rd_shape, cutlass.Float32)
                rDo = cute.make_rmem_tensor(rd_shape, cutlass.BFloat16)
                n_rd = cute.size(rD)
                gC_epi = cute.zipped_divide(gC, self.epi_tile)
                bSG_sD, bSG_gD = _cpasync.tma_partition(tma_c, 0, cute.make_layout(1), cute.group_modes(sC, 0, 2), gC_epi)
                epi_shape = gC_epi.shape[1]
                epi_order = cute.make_layout(epi_shape, stride=(epi_shape[1], 1))
                epi_bar = _pipeline.NamedBarrier(barrier_id=1, num_threads=256)
                store_pipe = _pipeline.PipelineTmaStore.create(num_stages=self.epi_stage, producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread, 256))
                for e in cutlass.range_constexpr(cute.size(gC_epi, mode=[1])):
                    for v in cutlass.range_constexpr(n_rd):
                        rD[v] = tRS_acc[e * n_rd + v]
                    rDo.store(rD.load().to(cutlass.BFloat16))
                    eb = e % self.epi_stage
                    cute.copy(r2s, rDo, tRS_sD[None, None, None, eb])
                    cute.arch.fence_proxy('async.shared', space='cta')
                    epi_bar.arrive_and_wait()
                    if warp == 4:
                        cute.copy(tma_c, bSG_sD[None, eb], bSG_gD[None, epi_order.get_hier_coord(e)])
                        store_pipe.producer_commit()
                        store_pipe.producer_acquire()
                    epi_bar.arrive_and_wait()
                store_pipe.producer_tail()
_BigMK8.nocl = False
C12UER_ON = True
_C12UER_KERNELS: dict = {}
C12UER_SRC = C12U_SRC
for _a, _b in (('  uint4 wv[CPW][RT][3], xv[CPW][2];\n', "  const uint2 evr = ldg_e(eblk + ((size_t)blockIdx.x * 32 + lane) * 2);  // this lane's escape entry (0: count)\n  uint4 wv[CPW][RT][3], xv[CPW][2];\n"), ('  u32 dep = 0u;  // a runtime zero that depends on every weight / x load: ptxas keeps them all at entry (as up_mma)\n', '  u32 pk0 = 0xffffffffu, pv0 = 0u, pk1 = 0xffffffffu, pv1 = 0u;  // up to two patches per lane: chunk | step << 4 | tile << 8 | reg << 12 | half << 14, value\n  u32 smask = 0u;  // warp-uniform: bit (c * RT + tt) * 4 + s set when any lane has an escape in that step\n  {\n    const int ne = __shfl_sync(0xffffffffu, (int)evr.x, 0);\n    const int kl = (int)(evr.x & 0xffffu);\n    unsigned bal = __ballot_sync(0xffffffffu, lane >= 1 && lane <= ne && (unsigned)((kl >> 6) - q0) < (unsigned)CPW);\n    while (bal) {\n      const int src_ = __ffs(bal) - 1;\n      bal &= bal - 1;\n      const u32 ex = __shfl_sync(0xffffffffu, evr.x, src_), ey = __shfl_sync(0xffffffffu, evr.y, src_);\n      const int k = (int)(ex & 0xffffu), r = (int)(ex >> 16), kk = k & 63, u = kk & 3;\n      smask |= 1u << (((((k >> 6) - q0) * RT + (r >> 4)) << 2) | ((kk >> 2) & 3));\n      if (lane == 4 * (r & 7) + (kk >> 4)) {\n        const u32 p_ = (u32)((k >> 6) - q0) | ((u32)((kk >> 2) & 3) << 4) | ((u32)(r >> 4) << 8)\n           | ((u32)(((r >> 3) & 1) | ((u >> 1) << 1)) << 12) | ((u32)(u & 1) << 14);\n        const u32 v_ = (u & 1) ? (ey & 0xffff0000u) : (ey >> 16);\n        if (pk0 == 0xffffffffu) { pk0 = p_; pv0 = v_; } else { pk1 = p_; pv1 = v_; }\n      }\n    }\n  }\n  u32 dep = 0u;  // a runtime zero that depends on every weight / x load: ptxas keeps them all at entry (as up_mma)\n'), ('  if (warp == 0) {  // escapes:', '  if (false) {  // c12uer: escapes are patched into the A fragments instead:'), ('        const u32 r0 = __byte_perm(a, hl, 0x5140), r1 = __byte_perm(a, hl, 0x7362);\n        const u32 r2 = __byte_perm(b, hh, 0x5140), r3 = __byte_perm(b, hh, 0x7362);\n', '        u32 r0 = __byte_perm(a, hl, 0x5140), r1 = __byte_perm(a, hl, 0x7362);\n        u32 r2 = __byte_perm(b, hh, 0x5140), r3 = __byte_perm(b, hh, 0x7362);\n        if (smask & (1u << ((c * RT + tt) * 4 + s))) {  // warp-uniform skip; then the owning lane swaps in the true BF16\n          const u32 cs_ = (u32)(c | (s << 4) | (tt << 8));\n          if ((pk0 & 0xfffu) == cs_) er_patch(r0, r1, r2, r3, pk0, pv0);\n          if ((pk1 & 0xfffu) == cs_) er_patch(r0, r1, r2, r3, pk1, pv1);\n        }\n'), ('__device__ __forceinline__ u32 pick(', '__device__ __forceinline__ void er_patch(u32& r0, u32& r1, u32& r2, u32& r3, u32 pk, u32 pv) {\n  const u32 pm = ((pk >> 14) & 1u) ? 0xffff0000u : 0x0000ffffu, pr = (pk >> 12) & 3u;\n  if (pr == 0) r0 = (r0 & ~pm) | pv; else if (pr == 1) r1 = (r1 & ~pm) | pv;\n  else if (pr == 2) r2 = (r2 & ~pm) | pv; else r3 = (r3 & ~pm) | pv;\n}\n__device__ __forceinline__ u32 pick('), ('    float v = SLOTS ? 0.f : ecs[R][m];\n', '    float v = 0.f;\n'), ('      for (int i = 1; i <= nesc; ++i)', '      for (int i = 1; i <= 0; ++i)')):
    assert C12UER_SRC.count(_a) == 1, _a[:60]
    C12UER_SRC = C12UER_SRC.replace(_a, _b)

def _c12uer_kernel(nw: int, rt: int, slots: int):
    k = _C12UER_KERNELS.get((nw, rt, slots))
    if k is None:
        minb = -(-(8192 // (16 * rt)) // 132)
        k = _C12UER_KERNELS[nw, rt, slots] = _farm_ck(C12UER_SRC, f"c12u<{nw}, {rt}, 1024, {minb}, {('true' if slots else 'false')}>", nvcc_options=['--maxrregcount=102'] if (nw, rt, slots) == (8, 1, 0) else None)
    return k

def _c12uer_one_per_lane(blk: torch.Tensor, nw: int, rt: int) -> bool:
    b = blk.view(blk.shape[0], 32, 2).long() & 4294967295
    cnt = b[:, 0, 0]
    j = torch.arange(32, device=b.device)
    valid = (j[None, :] >= 1) & (j[None, :] <= cnt[:, None])
    r, k = (b[:, :, 0] >> 16, b[:, :, 0] & 65535)
    cta = torch.arange(b.shape[0], device=b.device)[:, None]
    w = ((k >> 6) // (1024 // 64 // nw) - cta) % nw
    key = ((cta * nw + w) * 32 + 4 * (r & 7) + ((k & 63) >> 4))[valid]
    return key.numel() == 0 or int(torch.unique(key, return_counts=True)[1].max()) <= 2
_c12uer_prev_mm, _c12uer_prev_prepare_fn = (_c12u_mm, prepare)

def _c12u_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    nw, rt, slots = C12U_TABLE['o', 1 if M == 1 else 8]
    if C12UER_ON and cu.get('er', {}).get((nw, rt, slots)):
        _c12uer_kernel(nw, rt, slots)(grid=(8192 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=[cu['P']['w'], x, out, cu['blk'][rt], M, 8192, cu['P']['b4'] & 4294967295])
    else:
        _c12uer_prev_mm(x, cu, out)

def prepare(weights: Weights):
    global C12UER_ON
    state = _c12uer_prev_prepare_fn(weights)
    cu, w = (state.get('c12u'), state.get('o'))
    if cu is not None:
        cu['er'] = {}
        on0, C12UER_ON = (C12UER_ON, True)
        try:
            for mc, cfg in C12U_TABLE.items():
                blk = cu['blk'].get(cfg[1])
                if blk is not None and _c12uer_one_per_lane(blk, cfg[0], cfg[1]):
                    cu['er'][cfg] = True
                    if not _c12u_verify(cu, w, mc[1]):
                        cu['er'][cfg] = False
                        print(f'c12uer: {mc} stays on c12u (one-hot proof failed)', file=__import__('sys').stderr, flush=True)
        finally:
            C12UER_ON = on0
        torch.cuda.synchronize()
    return state
C12RS_MIN_M = 9
SKC_REL = 1
_REL_INIT = ('mbar_init(smem_u32(&empty[i]), NWC); }', 'mbar_init(smem_u32(&empty[i]), NWC * 32); }  // SKC-REL: every consumer lane arrives')
_REL_ARRIVE = ('if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");', 'asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");  // SKC-REL: all lanes')
_REL2_XR_OLD = '        __syncwarp();  // the slot\'s planes are in registers and B comes from the resident x box: release the slot now\n        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n'
_REL2_XR_COMMIT = '        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n'

def _skc_rel(s: str) -> str:
    assert s.count(_REL_INIT[0]) == 1 and s.count(_REL_ARRIVE[0]) == 1 and (s.count('&empty[') == 3), 'SKC-REL anchors'
    return s.replace(*_REL_INIT).replace(*_REL_ARRIVE)

def _skc_rel2_xr(s: str) -> str:
    assert s.count(_REL_INIT[0]) == 1 and s.count(_REL2_XR_OLD) == 1 and (s.count(_REL2_XR_COMMIT) == 1) and (s.count('&empty[') == 3), 'REL2 anchors'
    return s.replace(*_REL_INIT).replace(_REL2_XR_OLD, '').replace(_REL2_XR_COMMIT, _REL2_XR_COMMIT + '        ' + _REL_ARRIVE[1] + '  // REL2: after the MMAs are issued\n')
SKC_SRC_REL, SKC_SRC_PL_REL, SKC_XB_SRC_REL, SKC_XB_SRC_PL_REL, SKC5_SRC_REL = map(_skc_rel, (SKC_SRC, SKC_SRC_PL, SKC_XB_SRC, SKC_XB_SRC_PL, SKC5_SRC))
SKC_RS_SRC_REL, SKC_RS_SRC_PL_REL = map(_skc_rel2_xr, (SKC_RS_SRC, SKC_RS_SRC_PL))
BIGM_K8_SHAPES = {('qkv_gate', 128), ('o', 128), ('unpooler', 128), ('unpooler', 256)}
_BIGM_K8_ALL = (('qkv_gate', 128), ('o', 128), ('unpooler', 128), ('unpooler', 256))
C12UU_M8_RREG = 136
_k8s_prev_prepare, _k8s_prev_kernel_fn = (prepare, kernel_fn)

def _c12uu_kernel(nw: int, rt: int, slots: int):
    k = _C12UU_KERNELS.get((nw, rt, slots))
    if k is None:
        opts = [f'--maxrregcount={C12UU_M8_RREG}'] if C12UU_M8_RREG and (nw, rt, slots) == C12UU_TABLE.get(('unpooler', 8)) else None
        k = _C12UU_KERNELS[nw, rt, slots] = _farm_ck(C12U_SRC, f"c12u<{nw}, {rt}, 4096, 1, {('true' if slots else 'false')}>", nvcc_options=opts)
    return k

def prepare(weights: Weights):
    state = _k8s_prev_prepare(weights)
    k8 = {}
    stream = _cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for layer, m in _BIGM_K8_ALL:
        cfg = BIGM_TABLE.get((layer, m))
        if cfg is None or (layer, m) not in state.get('bigm', {}):
            continue
        w = state[f'{layer}_tc{cfg[1]}'] if cfg[4] else state[layer]
        n, k = state[layer].shape
        key = ('k8s', layer, m, cfg)
        if key not in _BIGM_COMPILED:
            x = torch.zeros((m, k), dtype=torch.bfloat16, device=w.device)
            o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
            _BIGM_COMPILED[key] = cute.compile(_BigMK8(*cfg), _bigm_ct(x), _bigm_ct(w), _bigm_ct(o), stream)
        k8[layer, m] = _BIGM_COMPILED[key]
    state['k8s'] = k8
    torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    layer, M, N = (cfg['layer'], cfg['m'], cfg['n'])
    x = data['x']
    f = state.get('k8s', {}).get((layer, M)) if (layer, M) in BIGM_K8_SHAPES else None
    if f is None or N != state[layer].shape[0] or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _k8s_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _, bn, _, _, tc = BIGM_TABLE[layer, M]
    w = state[f'{layer}_tc{bn}'] if tc else state[layer]
    f(_bigm_ct(x), _bigm_ct(w), _bigm_ct(out), _cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return out
DEC7_QKV = 1
DEC7_QKV_LAYERS = ('qkv_gate',)
_D7_HELPER = '__device__ __forceinline__ unsigned d7_s2(unsigned c) {  // DEC7-RT: c & 0x78787878 through an opaque and (box9:\n  unsigned s; asm("and.b32 %0, %1, 0x78787878;" : "=r"(s) : "r"(c)); return s;  // plain C refolds c - s2 to c & 0x87878787)\n}\n'
_D7_OLD = 'const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;'
_D7_NEW = 'const u32 s2 = d7_s2(cw), hl = (cw - s2) + b4, hh = __funnelshift_l(s2, s2, 4) + b4;  // DEC7-RT: DEC7 v2, 7 ops'
_D7_LOOP = '    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n'
_D7_END = '    asm volatile("bar.sync 1, %0;" :: "r"(32 * (NWC + 1)) : "memory");  // escape corrections ready\n'

def _dec7rt(s: str) -> str:
    assert s.count('TMap tmx) {') == 1 and s.count(_D7_LOOP) == 1 and (s.count(_D7_END) == 1) and (s.count(_D7_OLD) == 1) and ('d7' not in s), 'DEC7-RT anchors'
    a = s.index(_D7_LOOP)
    b = s.index(_D7_END, a)
    loop = s[a:b]
    assert loop.count(_D7_OLD) == 1, 'the decode sits in the consumer loop'
    s = s[:a] + '    if (d7) {  // DEC7-RT: the 7-op decode copy (d7 is a kernel argument: uniform, read once)\n' + loop.replace(_D7_OLD, _D7_NEW) + "    } else {  // DEC7-RT: today's loop\n" + loop + '    }\n' + s[b:]
    return _D7_HELPER + s.replace('TMap tmx) {', 'TMap tmx, int d7) {')
_D7Q_NAMES = ('SKC_SRC_PL', 'SKC_SRC_PL_REL')
_D7Q_SRC = {False: {n: globals()[n] for n in _D7Q_NAMES}}
_D7Q_SRC[True] = {n: _dec7rt(v) for n, v in _D7Q_SRC[False].items()}

class _PlqCache(dict):

    def get(self, k, d=None):
        return super().get(k, _D7Q_CACHE[False]['_SKC_KERNELS'].get(k, d) if k[-1] == 0 else d)
_D7Q_CACHE = {False: {'_SKC_KERNELS': _SKC_KERNELS}}
_D7Q_CACHE[True] = {'_SKC_KERNELS': _PlqCache()}

def _d7q_arm(on: bool) -> None:
    globals().update(_D7Q_SRC[on])
    globals().update(_D7Q_CACHE[on])
_d7q_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    _d7q_arm(bool(DEC7_QKV))
    try:
        return _d7q_prev_kernel_fn(data, state)
    finally:
        _d7q_arm(False)
DEC7_PLQ_MODE = True
SKC_XR_U2 = True
_XR_U2_LOOP = '    for (int j = 0; j < NST; j += 2) {'
assert SKC_RS_SRC_PL_REL.count(_XR_U2_LOOP) == 1
SKC_RS_SRC_PL_REL_U2 = SKC_RS_SRC_PL_REL.replace(_XR_U2_LOOP, '#pragma unroll 2\n' + _XR_U2_LOOP)

def _skcrs_kernel(cfg: tuple, g: int, k: int, cr: int, mc: int):
    key = (*cfg, g, cr, mc, SKC_REL, SKC_PL)
    kern = _SKCRS_KERNELS.get(key)
    if kern is None:
        tt, tw, kp, nb, sps = cfg
        pl_src = (SKC_RS_SRC_PL_REL_U2 if SKC_XR_U2 else SKC_RS_SRC_PL_REL) if SKC_REL else SKC_RS_SRC_PL
        for pl, s_ in ((0, SKC_RS_SRC_REL if SKC_REL else SKC_RS_SRC), (1, pl_src)):
            _SKCRS_KERNELS[key[:-1] + (pl,)] = _XR_COMPILE(s_, f'skc_mm_xr<{tt}, 1, {g}, {nb}, {sps}, 0, {cr}, {mc}, 2>', compute_capability='90a')
        kern = _SKCRS_KERNELS[key]
    need = max(_skcxb_smem(cfg, g, k, 2), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern
SKC_RS_SET = {('pooler', 4), ('unpooler', 4)}
RLOT_V2_M128 = True
_RLM_END = '      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));  // every consumer thread (count 128)\n    }\n'
_RLM_SUM = "    for (int i = 0; i < T / 2; ++i) { d[i] += e2[i]; f[i] += g[i]; d[i] += f[i]; }  // rt_wn's two pair sums, then their sum"
_RLM_FOLD_E = "      if (j == HQ) {  // RLOT v1: this step's wait_group 1 retired groups 0 .. HQ - 1, so e2 is final: fold it into d now\n#pragma unroll\n        for (int i = 0; i < T / 2; ++i) d[i] += e2[i];\n      }\n"
_RLM_FOLD_F = '      if (j == 3 * NQ / 4) {  // RLOT v2: groups 0 .. 3 NQ / 4 - 1 retired, so f is final: fold it into d\n#pragma unroll\n        for (int i = 0; i < T / 2; ++i) d[i] += f[i];\n      }\n'

def _rlm_edit(s: str, old: str, new: str) -> str:
    assert s.count(old) == 1, (s.count(old), old[:60])
    return s.replace(old, new)
RTP5_SRC_V2 = _rlm_edit(_rlm_edit(RTP4_SRC, _RLM_END, _RLM_END[:-6] + _RLM_FOLD_E + _RLM_FOLD_F + '    }\n'), _RLM_SUM, '    for (int i = 0; i < T / 2; ++i) d[i] += g[i];  // RLOT v2: ((d + e2) + f) + g')

def _rtp5_kernel():
    k = _RT_KERNELS.get(_RTP5_NAME)
    if k is None:
        k = _farm_ck(RTP5_SRC_V2 if RLOT_V2_M128 else RTP4_SRC, _RTP5_NAME, compute_capability='90a')
        k.set_shared_memory_config(_RTP5_SMEM)
        _RT_KERNELS[_RTP5_NAME] = k
    return k
C12UU_V68 = True
C12UU_V68_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ uint4 ldg_w(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint4 ldg_x(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint2 ldg_e(const void* p) {\n  uint2 v;\n  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n// Grid N / (16 RT), block 32 NW. Wp: c12_pack planes [N / 16][K / 64][3][32 lanes] (uint4): lane L = 4g + t holds the A\n// fragments (rows g, g + 8) of the chunk\'s 4 k16 steps; its x (B fragment, token g) columns are 64q + 16t .. + 15.\n// eblk: 32 entries of 2 words per CTA: entry 0 = (escape count <= 31, 0), entry i = (row << 16 | column, true << 16 |\n// decoded) of escape i, row within the CTA\'s RT * 16. Warp 0 loads the block after its weights and stores\n// x * true - x * decoded (exact products) per escape and token in slot i while the weight loads are in flight; the\n// epilogue adds the slots of its row in block order (no atomics).\ntemplate <int NW, int RT, int K, int MINB, bool SLOTS>\n__global__ void __launch_bounds__(NW * 32, MINB) c12u(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const u32* __restrict__ eblk, int M, int N, u32 b4) {\n  constexpr int NQ = K / 64, CPW = NQ / NW;\n  static_assert(NQ % NW == 0, "config");\n  __shared__ float red[NW][RT * 16][9];  // [warp][row][token]: conflict-free reads in the epilogue\n  // SLOTS: escape i\'s corrections in slot i (plain stores; the epilogue gathers its row\'s slots); else per output row\n  // (shared atomics; one read in the epilogue). Measured: atomics better at 1 token, slots at 2-8.\n  __shared__ float ecs[SLOTS ? 32 : RT * 16][9];\n  __shared__ int erow[32], nesc;\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int T0 = blockIdx.x * RT, q0 = ((warp + blockIdx.x) % NW) * CPW;\n  uint4 wv[CPW][RT][3], xv[CPW][2];\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt)\n#pragma unroll\n      for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane);\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      xv[c][h] = g < M ? ldg_x(X + (size_t)g * K + (q0 + c) * 64 + t * 16 + h * 8) : make_uint4(0, 0, 0, 0);\n  u32 dep = 0u;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) dep ^= wv[c][tt][0].x ^ wv[c][tt][1].x ^ wv[c][tt][2].x;\n  dep &= (u32)M >> 24;\n  asm volatile("" ::: "memory");\n  if (warp == 0) {  // escapes: x * true - x * decoded into ecs, while the weight loads are in flight\n    const uint2 ev = ldg_e(eblk + ((size_t)blockIdx.x * 32 + lane) * 2);  // after the weights (first measured slower)\n    const int ne = __shfl_sync(0xffffffffu, (int)ev.x, 0);\n    const bool mine = lane >= 1 && lane <= ne;\n    const int er = (int)(ev.x >> 16), ek = (int)(ev.x & 0xffffu);\n    float xe[8];\n#pragma unroll\n    for (int m = 0; m < 8; m++) xe[m] = (mine && m < M) ? bf2f(X[(size_t)m * K + ek]) : 0.f;\n    if (SLOTS) {\n      if (mine) {\n        const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);\n#pragma unroll\n        for (int m = 0; m < 8; m++) ecs[lane][m] = fmaf(xe[m], wt, -xe[m] * wd);\n        erow[lane] = er;\n      }\n      if (lane == 0) nesc = ne;\n    } else {\n      for (int i = lane; i < RT * 16 * 9; i += 32) (&ecs[0][0])[i] = 0.f;\n      __syncwarp();  // ecs zeroed by every lane before any lane adds\n      if (mine) {\n        const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);\n#pragma unroll\n        for (int m = 0; m < 8; m++)\n          if (m < M) atomicAdd(&ecs[er][m], fmaf(xe[m], wt, -xe[m] * wd));\n      }\n      __syncwarp();\n    }\n  }\n  float acc[RT][4], acc2[RT][4];  // even / odd k16 steps: two independent mma chains\n#pragma unroll\n  for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) {\n      u32 R[4][4];\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        const u32 cw = pick(wv[c][tt][2], s) ^ ((c == 0 && s == 0) ? dep : 0u);\n        const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;\n        const u32 a = pick(wv[c][tt][0], s), b = pick(wv[c][tt][1], s);\n        R[s][0] = __byte_perm(a, hl, 0x5140); R[s][1] = __byte_perm(a, hl, 0x7362);\n        R[s][2] = __byte_perm(b, hh, 0x5140); R[s][3] = __byte_perm(b, hh, 0x7362);\n      }\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        mma((s & 1) ? acc2[tt] : acc[tt], R[s][0], R[s][1], R[s][2], R[s][3], pick(xv[c][s >> 1], (2 * s) & 3), pick(xv[c][s >> 1], (2 * s + 1) & 3));\n      }\n    }\n#pragma unroll\n  for (int tt = 0; tt < RT; tt++)\n#pragma unroll\n    for (int jj = 0; jj < 4; jj++)  // D fragment jj of lane (g, t): row g + 8 (jj >> 1), token 2 t + (jj & 1)\n      red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];\n  __syncthreads();\n  for (int e = threadIdx.x; e < RT * 16 * M; e += NW * 32) {\n    const int m = e / (RT * 16), R = e % (RT * 16);\n    float v = SLOTS ? 0.f : ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (SLOTS)\n      for (int i = 1; i <= nesc; ++i)  // this CTA\'s escapes, in block order (deterministic)\n        if (erow[i] == R) v += ecs[i][m];\n    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);\n  }\n}\n'
_C12UU_V68_KERNELS: dict = {}
_c12uu_v68_prev_kernel = _c12uu_kernel

def _c12uu_kernel(nw: int, rt: int, slots: int):
    if not (C12UU_V68 and (nw, rt, slots) == C12UU_TABLE.get(('unpooler', 8))):
        return _c12uu_v68_prev_kernel(nw, rt, slots)
    k = _C12UU_V68_KERNELS.get((nw, rt, slots))
    if k is None:
        opts = [f'--maxrregcount={C12UU_M8_RREG}'] if C12UU_M8_RREG and (nw, rt, slots) == C12UU_TABLE.get(('unpooler', 8)) else None
        k = _C12UU_V68_KERNELS[nw, rt, slots] = _farm_ck(C12UU_V68_SRC, f"c12u<{nw}, {rt}, 4096, 1, {('true' if slots else 'false')}>", nvcc_options=opts)
    return k
RT_M3_G2 = True
_RT_M3_NAME = 'rt_mma<2, 2, 16, 16>'
_RT_M3_NA = '  constexpr int NA = G == 1 ? 2 : 1, RP = 20;'
assert RT_SRC.count(_RT_M3_NA) == 1, "M3: rt_mma's NA line"
RT_SRC_M3 = RT_SRC.replace(_RT_M3_NA, '  constexpr int NA = 2, RP = 20;  // RLOT m3: two chains at every G')
_m3_prev_rt_kernel = _rt_kernel

def _rt_kernel(name: str, smem: int=0):
    if RT_M3_G2 and name == _RT_M3_NAME and (name not in _RT_KERNELS):
        _RT_KERNELS[name] = _farm_ck(RT_SRC_M3, name)
    return _m3_prev_rt_kernel(name, smem)
XRM_VAR = 1
_XRM_SET = (('pooler', 2), ('unpooler', 2))
_XRM_SA = 'static_assert(TW == 1 && SPS == 1 && XL == 2 && G == 4 && TT % 4 == 0,'
_XRM_WR = 'template <int NN> struct WR;\n'

def _xrm_g2(s: str) -> str:
    assert s.count(_XRM_SA) == 1 and s.count(_XRM_WR) == 1 and ('struct WR<16>' not in s)
    return s.replace(_XRM_SA, _XRM_SA.replace('G == 4', '(G == 2 || G == 4)')).replace(_XRM_WR, _XRM_WR + _rs_wr_src(16))
assert SKC_REL == 1 and SKC_XR_U2
_XRM_SRC = (_xrm_g2(SKC_RS_SRC_REL), _xrm_g2(SKC_RS_SRC_PL_REL_U2))
_XRM_KERNELS: dict = {}
_xrm_prev_kernel, _xrm_prev_prepare, _xrm_prev_fn = (_skcrs_kernel, prepare, _skc_kernel_fn)

def _skcrs_kernel(cfg: tuple, g: int, k: int, cr: int, mc: int):
    if g != 2:
        return _xrm_prev_kernel(cfg, g, k, cr, mc)
    key = (*cfg, g, cr, mc, SKC_PL)
    kern = _XRM_KERNELS.get(key)
    if kern is None:
        tt, tw, kp, nb, sps = cfg
        for pl, s_ in enumerate(_XRM_SRC):
            _XRM_KERNELS[key[:-1] + (pl,)] = _XR_COMPILE(s_, f'skc_mm_xr<{tt}, 1, {g}, {nb}, {sps}, 0, {cr}, {mc}, 2>', compute_capability='90a')
        kern = _XRM_KERNELS[key]
    need = max(_skcxb_smem(cfg, g, k, 2), 48 * 1024)
    if need > kern._max_shared_mem_bytes:
        kern.set_shared_memory_config(need)
    return kern

def prepare(weights: Weights):
    state = _xrm_prev_prepare(weights)
    rs = {}
    for layer, g in _XRM_SET:
        cfg = SKC_TABLE.get((layer, g))
        if cfg is None or layer not in state.get('skc', {}) or _skc_xs(cfg, layer, g):
            continue
        tt, tw, kp, nb, sps = cfg
        n, k = weights[layer].shape
        if tt % 4 or sps != 1 or k // kp // 64 % 2:
            continue
        try:
            C = c12n_pack(weights[layer])
        except RuntimeError:
            continue
        crl = _skc_escapes_cr(C, tt, kp) if SKC_CR else None
        rcfg, cr = (_skcrs_cfg(cfg), int(crl is not None))
        mc = 0
        if cr and state['skc'][layer].get(('mc', g), 0):
            kern = _skcrs_kernel(rcfg, g, k, cr, SKC_MC)
            nblk = n // (16 * tt) * kp
            lc, keep = _skc_cluster_cfg(nblk, 32 * (tt + 2), _skcxb_smem(rcfg, g, k, 2), torch.cuda.current_stream().cuda_stream, SKC_MC)
            ncl = ctypes.c_int()
            rc = torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(ncl), kern.func, ctypes.byref(lc))
            mc = SKC_MC if rc == 0 and ncl.value * SKC_MC >= nblk else 0
        _skcrs_kernel(rcfg, g, k, cr, mc)
        rs[layer] = {'C': C, 'lists': crl if crl is not None else _skc_escapes(C, tt, kp), 'cr': cr, 'mc': mc}
    torch.cuda.synchronize()
    state['xrm16'] = {'skcrs': rs, 'keys': tuple(state)}
    return state

def _xrm_view(state) -> dict:
    x16 = state['xrm16']
    view = {k: state[k] for k in x16['keys']}
    view['skcrs'] = x16['skcrs']
    return view

def _xrm_kernel_fn(data: Inputs, state) -> torch.Tensor:
    global SKC_RS_SET
    cfg = data['config']
    layer, M = (cfg['layer'], cfg['m'])
    if XRM_VAR and M == 16 and ((layer, 2) in _XRM_SET) and (layer in state.get('xrm16', {}).get('skcrs', {})):
        keep = SKC_RS_SET
        SKC_RS_SET = set(keep) | {(layer, 2)}
        try:
            return _skcrs_kernel_fn(data, _xrm_view(state))
        finally:
            SKC_RS_SET = keep
    return _xrm_prev_fn(data, state)
_skc_kernel_fn = _xrm_kernel_fn
DEC4_ON = 1
_DEC4_UU_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\n__device__ __forceinline__ uint4 ldg_w(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint4 ldg_x(const void* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ uint2 ldg_e(const void* p) {\n  uint2 v;\n  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n// Grid N / (16 RT), block 32 NW. Wp: c12_pack planes [N / 16][K / 64][3][32 lanes] (uint4): lane L = 4g + t holds the A\n// fragments (rows g, g + 8) of the chunk\'s 4 k16 steps; its x (B fragment, token g) columns are 64q + 16t .. + 15.\n// eblk: 32 entries of 2 words per CTA: entry 0 = (escape count <= 31, 0), entry i = (row << 16 | column, true << 16 |\n// decoded) of escape i, row within the CTA\'s RT * 16. Warp 0 loads the block after its weights and stores\n// x * true - x * decoded (exact products) per escape and token in slot i while the weight loads are in flight; the\n// epilogue adds the slots of its row in block order (no atomics).\ntemplate <int NW, int RT, int K, int MINB, bool SLOTS>\n__global__ void __launch_bounds__(NW * 32, MINB) c12u(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const u32* __restrict__ eblk, int M, int N, u32 b4) {\n  constexpr int NQ = K / 64, CPW = NQ / NW;\n  static_assert(NQ % NW == 0, "config");\n  __shared__ float red[NW][RT * 16][9];  // [warp][row][token]: conflict-free reads in the epilogue\n  // SLOTS: escape i\'s corrections in slot i (plain stores; the epilogue gathers its row\'s slots); else per output row\n  // (shared atomics; one read in the epilogue). Measured: atomics better at 1 token, slots at 2-8.\n  __shared__ float ecs[SLOTS ? 32 : RT * 16][9];\n  __shared__ int erow[32], nesc;\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int T0 = blockIdx.x * RT, q0 = ((warp + blockIdx.x) % NW) * CPW;\n  uint4 wv[CPW][RT][3], xv[CPW][2];\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt)\n#pragma unroll\n      for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane);\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      xv[c][h] = g < M ? ldg_x(X + (size_t)g * K + (q0 + c) * 64 + t * 16 + h * 8) : make_uint4(0, 0, 0, 0);\n  u32 dep = 0u;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) dep ^= wv[c][tt][0].x ^ wv[c][tt][1].x ^ wv[c][tt][2].x;\n  dep &= (u32)M >> 24;\n  asm volatile("" ::: "memory");\n  if (warp == 0) {  // escapes: x * true - x * decoded into ecs, while the weight loads are in flight\n    const uint2 ev = ldg_e(eblk + ((size_t)blockIdx.x * 32 + lane) * 2);  // after the weights (first measured slower)\n    const int ne = __shfl_sync(0xffffffffu, (int)ev.x, 0);\n    const bool mine = lane >= 1 && lane <= ne;\n    const int er = (int)(ev.x >> 16), ek = (int)(ev.x & 0xffffu);\n    float xe[8];\n#pragma unroll\n    for (int m = 0; m < 8; m++) xe[m] = (mine && m < M) ? bf2f(X[(size_t)m * K + ek]) : 0.f;\n    if (SLOTS) {\n      if (mine) {\n        const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);\n#pragma unroll\n        for (int m = 0; m < 8; m++) ecs[lane][m] = fmaf(xe[m], wt, -xe[m] * wd);\n        erow[lane] = er;\n      }\n      if (lane == 0) nesc = ne;\n    } else {\n      for (int i = lane; i < RT * 16 * 9; i += 32) (&ecs[0][0])[i] = 0.f;\n      __syncwarp();  // ecs zeroed by every lane before any lane adds\n      if (mine) {\n        const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);\n#pragma unroll\n        for (int m = 0; m < 8; m++)\n          if (m < M) atomicAdd(&ecs[er][m], fmaf(xe[m], wt, -xe[m] * wd));\n      }\n      __syncwarp();\n    }\n  }\n  float acc[RT][4], acc2[RT][4];  // even / odd k16 steps: two independent mma chains\n#pragma unroll\n  for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;\n#pragma unroll\n  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) {\n      u32 R[4][4];\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        const u32 cw = pick(wv[c][tt][2], s) ^ ((c == 0 && s == 0) ? dep : 0u);\n        const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;\n        const u32 a = pick(wv[c][tt][0], s), b = pick(wv[c][tt][1], s);\n        R[s][0] = __byte_perm(a, hl, 0x5140); R[s][1] = __byte_perm(a, hl, 0x7362);\n        R[s][2] = __byte_perm(b, hh, 0x5140); R[s][3] = __byte_perm(b, hh, 0x7362);\n      }\n#pragma unroll\n      for (int s = 0; s < 4; ++s) {\n        mma((s & 1) ? acc2[tt] : acc[tt], R[s][0], R[s][1], R[s][2], R[s][3], pick(xv[c][s >> 1], (2 * s) & 3), pick(xv[c][s >> 1], (2 * s + 1) & 3));\n      }\n    }\n#pragma unroll\n  for (int tt = 0; tt < RT; tt++)\n#pragma unroll\n    for (int jj = 0; jj < 4; jj++)  // D fragment jj of lane (g, t): row g + 8 (jj >> 1), token 2 t + (jj & 1)\n      red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];\n  __syncthreads();\n  for (int e = threadIdx.x; e < RT * 16 * M; e += NW * 32) {\n    const int m = e / (RT * 16), R = e % (RT * 16);\n    float v = SLOTS ? 0.f : ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (SLOTS)\n      for (int i = 1; i <= nesc; ++i)  // this CTA\'s escapes, in block order (deterministic)\n        if (erow[i] == R) v += ecs[i][m];\n    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);\n  }\n}\n'
_DEC4_MM_SRC = '\ntypedef unsigned int u32;\ntypedef unsigned short u16;\nstruct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }\n__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }\n__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }\n__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {\n  asm volatile("{\\n .reg .pred p;\\n W_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra W_%=;\\n}\\n"\n               :: "r"(bar), "r"(parity) : "memory");\n}\n__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\n\n// Out[M, N] = X[M, K] @ W[N, K]^T for M <= 8, W packed by c12_pack: per 16-row tile T, 64-column chunk q, lane\n// L = 4g + t, one uint4 per plane (low bytes of slots 0-3, low bytes of slots 4-7, 8 four-bit codes) holds the 4 k16\n// steps of that lane\'s m16n8k16 A fragments; inside a chunk lane t\'s x (B fragment) columns are 16t..16t+15.\n// grid N / (16 RT); warps 0..NW-1 consume (warp w decodes chunk w of every stage for all RT tiles), warp NW produces\n// (lane 0: weights + x rows per stage into an S-deep ring, cp.async.bulk + mbarriers), warp NW + 1 adds escapes.\n#define C12_ECAP 256                 // escapes per CTA (prepare falls back to C12_SRC_TM above it)\n#define C12_EBW (4 + 2 * C12_ECAP)  // escape block words: count, 3 pad, then (row << 16 | column, true << 16 | decoded)\ntemplate <int NW, int RT, int S, bool XT>\n__global__ void __launch_bounds__((NW + 2) * 32) c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n    u16* __restrict__ Out, const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4,\n    const __grid_constant__ TMap tmx) {\n  constexpr int ROWS = RT * 16, WB = RT * NW * 1536, XS = XT ? NW * 128 : NW * 128 + 16, SB = WB + 8 * XS;\n  static_assert(!XT || (WB % 1024 == 0 && SB % 1024 == 0), "XT: 1024-aligned stages for the 128B swizzle");\n  extern __shared__ __align__(128) unsigned char smem[];\n  __shared__ __align__(8) unsigned long long full[S], empty[S], ebar;\n  __shared__ float red[NW][RT * 16][9];  // [warp][row][token]: conflict-free reads in the epilogue\n  __shared__ float ecs[ROWS][9];\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int T0 = blockIdx.x * RT, NQ = K >> 6, nst = NQ / NW;\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < S; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full[i])) : "memory");\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[i])), "r"(NW * 32) : "memory");\n    }\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&ebar)) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  for (int i = threadIdx.x; i < ROWS * 9; i += (NW + 2) * 32) (&ecs[0][0])[i] = 0.f;\n  __syncthreads();\n  const u32 sb = XT ? (smem_u32(smem) + 1023u) & ~1023u : smem_u32(smem);  // XT: the swizzle repeats every 1024 B\n  if (warp == NW) {  // producer\n    if (lane == 0) {  // the CTA\'s escape block first, on its own barrier\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&ebar)), "r"(C12_EBW * 4) : "memory");\n      bulk_g2s(sb + S * SB, eblk + (size_t)blockIdx.x * C12_EBW, C12_EBW * 4, smem_u32(&ebar));\n    }\n    if (lane == 0)\n      for (int j = 0; j < nst; j++) {\n        const int st = j % S;\n        if (j >= S) {\n          mbar_wait(smem_u32(&empty[st]), ((j / S) - 1) & 1);\n          // the consumers\' shared-memory reads of this stage must be ordered before the next bulk (async-proxy)\n          // write into it; the mbarrier handoff alone is not enough (measured: stale data without this fence)\n          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n        }\n        const u32 fb = smem_u32(&full[st]), dst = sb + st * SB;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + (XT ? 8 : M) * NW * 128) : "memory");\n        bulk_g2s(dst, Wp + ((size_t)j * nts + T0) * (NW * 96), WB, fb);  // stage-major planes: the RT tiles are adjacent\n        if (XT)  // this stage\'s x: 8 token rows (zeros past M) x NW chunks in one TMA operation\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"\n                       :: "r"(dst + WB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0), "r"(j * NW), "r"(fb)\n                       : "memory");\n        else\n          for (int m = 0; m < M; m++) bulk_g2s(dst + WB + m * XS, X + (size_t)m * K + j * NW * 64, NW * 128, fb);\n      }\n  } else if (warp == NW + 1) {  // escapes: x * true - x * decoded (exact products), beside the stream\n    mbar_wait(smem_u32(&ebar), 0);  // this CTA\'s escape block (bulk-copied at the start)\n    const int* eb = reinterpret_cast<const int*>(smem + (sb - smem_u32(smem)) + S * SB);\n    const int ne = eb[0];\n    for (int e = lane; e < ne; e += 32) {\n      const int qx = eb[4 + 2 * e], qy = eb[5 + 2 * e];\n      const int r = qx >> 16, k = qx & 0xffff;\n      const float wt = bf2f((u32)qy >> 16), wd = bf2f((u32)qy & 0xffffu);\n      float xv[8];\n#pragma unroll\n      for (int m = 0; m < 8; m++) xv[m] = m < M ? bf2f(X[(size_t)m * K + k]) : 0.f;\n#pragma unroll\n      for (int m = 0; m < 8; m++)\n        if (m < M) atomicAdd(&ecs[r][m], fmaf(xv[m], wt, -xv[m] * wd));\n    }\n  } else {  // consumers\n    float acc[RT][4], acc2[RT][4];  // even / odd k16 steps: two independent mma chains\n#pragma unroll\n    for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;\n    for (int j = 0; j < nst; j++) {\n      const int st = j % S;\n      mbar_wait(smem_u32(&full[st]), (j / S) & 1);\n      __syncwarp();  // lanes may leave the wait loop on different iterations; mma.sync needs them converged\n      const u32 stg = sb + st * SB;\n      uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;\n      if (g < M) {\n        if (XT) {  // row (chunk warp, token g); 16-B unit u stored at u ^ g\n          const u32 xs = stg + WB + (warp * 8 + g) * 128;\n          xa = lds128(xs + (((2 * t) ^ g) << 4)); xb = lds128(xs + (((2 * t + 1) ^ g) << 4));\n        } else {\n          const u32 xs = stg + WB + g * XS + warp * 128 + t * 32;\n          xa = lds128(xs); xb = lds128(xs + 16);\n        }\n      }\n#pragma unroll\n      for (int tt = 0; tt < RT; tt++) {\n        const u32 wsm = stg + tt * NW * 1536 + warp * 1536 + lane * 16;\n        const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);\n        u32 R[4][4];\n#pragma unroll\n        for (int s = 0; s < 4; s++) {\n          const u32 cw = pick(wc, s);\n          const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;\n          const u32 a = pick(wa, s), b = pick(wb, s);\n          R[s][0] = __byte_perm(a, hl, 0x5140); R[s][1] = __byte_perm(a, hl, 0x7362);\n          R[s][2] = __byte_perm(b, hh, 0x5140); R[s][3] = __byte_perm(b, hh, 0x7362);\n        }\n#pragma unroll\n        for (int s = 0; s < 4; s++) {\n          const uint4& xv = s < 2 ? xa : xb;\n          mma((s & 1) ? acc2[tt] : acc[tt], R[s][0], R[s][1], R[s][2], R[s][3], pick(xv, (2 * s) & 3), pick(xv, (2 * s + 1) & 3));\n        }\n      }\n      __syncwarp();  // release the stage only after its registers are consumed\n      // every consumer thread releases the stage it read (count = consumer threads)\n      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n#pragma unroll\n    for (int tt = 0; tt < RT; tt++)\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++)  // D fragment jj of lane (g, t): row g + 8 (jj >> 1), token 2 t + (jj & 1)\n        red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];\n  }\n  __syncthreads();\n  for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {\n    const int m = e / ROWS, R = e % ROWS;\n    float v = ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);\n  }\n}\n'
_DEC4_K: dict = {}
_dec4_prev_c12uu_kernel = _c12uu_kernel

def _c12uu_kernel(nw: int, rt: int, slots: int):
    if not (DEC4_ON and (nw, rt, slots) == C12UU_TABLE.get(('unpooler', 1))):
        return _dec4_prev_c12uu_kernel(nw, rt, slots)
    k = _DEC4_K.get(('uu', nw, rt, slots))
    if k is None:
        k = _DEC4_K['uu', nw, rt, slots] = _farm_ck(_DEC4_UU_SRC, f"c12u<{nw}, {rt}, 4096, 1, {('true' if slots else 'false')}>")
    return k
_dec4_prev_c12_kernel = _c12_kernel

def _c12_kernel(cfg: tuple[int, int, int], xt: bool=False, tm: bool=False, pl: bool=False):
    if not (DEC4_ON and (not tm) and (not xt) and (tuple(cfg) == (8, 1, 4))):
        return _dec4_prev_c12_kernel(cfg, xt, tm, pl)
    pl = int(bool(pl))
    k = _DEC4_K.get(('mm', tuple(cfg), pl))
    if k is None:
        s = _DEC4_MM_SRC
        if pl:
            assert s.count(_C12_PL_OLD) == 1, 'PL anchor'
            s = s.replace(_C12_PL_OLD, _C12_PL_NEW)
        k = _farm_ck(s, 'c12_mm<%d,%d,%d,false>' % tuple(cfg))
        k.set_shared_memory_config(max(_c12_smem(cfg, False, False), 48 * 1024))
        _DEC4_K['mm', tuple(cfg), pl] = k
    return k
import hashlib as _fg_hl
FULLG_VAR = 0
_FG_OLD = '          if (g * 8 + g8 < M) {\n'
_FG_NEW = '          if (!XS || g * 8 + g8 < M) {  // FULLG-KO: no token predicate on the x-first path (M = 8G only)\n'
_FG_TWINS: dict[tuple, object] = {}
_FG_ROUTE: dict[int, object] = {}
_fg_prev_skc_kernel = _skc_kernel

class _FGKernel:
    __slots__ = ('_k',)

    def __init__(self, ks):
        object.__setattr__(self, '_k', ks)

    def __getattr__(self, n):
        return getattr(self._k[FULLG_VAR], n)

    def __setattr__(self, n, v):
        for k in self._k:
            setattr(k, n, v)

    def set_shared_memory_config(self, n):
        for k in self._k:
            k.set_shared_memory_config(n)

def _skc_kernel(cfg: tuple[int, int, int, int, int], g: int, k: int, layer: str | None=None, cr: int=0, mc: int=0):
    base = _fg_prev_skc_kernel(cfg, g, k, layer, cr, mc)
    xs = _skc_xs(cfg, layer, g)
    if xs:
        return base
    r = _FG_ROUTE.get(id(base))
    if r is None:
        s = (SKC_SRC_PL_REL if SKC_REL else SKC_SRC_PL) if _skc_pl(layer) else SKC_SRC_REL if SKC_REL else SKC_SRC
        assert s.count(_FG_OLD) == (2 if 'int d7) {' in s else 1), "FULLG anchors (DEC7's two-loop form holds the loop twice)"
        ed = s.replace(_FG_OLD, _FG_NEW)
        tt, tw, kp, nb, sps = cfg
        name = f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, {xs}, {cr}, {mc}>'
        tk = (name, _fg_hl.md5(ed.encode()).hexdigest(), mc)
        if tk not in _FG_TWINS:
            _FG_TWINS[tk] = _farm_ck(ed, name, compute_capability='90a') if mc else _farm_ck(ed, name)
        r = _FG_ROUTE[id(base)] = _FGKernel((base, _FG_TWINS[tk]))
    need = max(_skc_smem(cfg, g, k, layer), 48 * 1024)
    if need > r._k[1]._max_shared_mem_bytes:
        r._k[1].set_shared_memory_config(need)
    return r
SKC_FULLG = 1
_fgs_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    global FULLG_VAR
    FULLG_VAR = int(bool(SKC_FULLG) and data['config']['m'] % 8 == 0)
    try:
        return _fgs_prev_kernel_fn(data, state)
    finally:
        FULLG_VAR = 0
SKC_G5_MAX = 40
SKC_G5_MAX_BY = {'pooler': 32, 'unpooler': 38}
import hashlib as _r4_hl
REL_VAR = 0
_R4_TAIL = '        ' + _REL_ARRIVE[1] + '  // REL2: after the MMAs are issued\n'
_R4_INIT = _REL_INIT[1]
_R4_NEW = '        {  // REL4b: the warpgroup\'s 4 warps meet at a named barrier (bar.sync, modelled by racecheck both ways), then one empty arrive\n          asm volatile("bar.sync %0, 128;" :: "r"(8u + (unsigned)(warp >> 2)) : "memory");\n          if ((warp & 3) == 0 && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n        }\n'

def _r4(s: str) -> str:
    assert s.count(_R4_TAIL) == 1 and s.count(_R4_INIT) == 1
    return s.replace(_R4_TAIL, _R4_NEW).replace(_R4_INIT, 'mbar_init(smem_u32(&empty[i]), NWC / 4); }  // REL4: one arrive per consumer warpgroup')
_R4_TAB = {_r4_hl.md5(s.encode()).hexdigest(): _r4(s) for s in (SKC_RS_SRC_PL_REL_U2, _XRM_SRC[1])}
_r4_compile = _farm_ck
class _R4Kernel:
    __slots__ = ('_k',)

    def __init__(self, ks):
        object.__setattr__(self, '_k', ks)

    def __getattr__(self, n):
        return getattr(self._k[REL_VAR], n)

    def __setattr__(self, n, v):
        for k in self._k:
            setattr(k, n, v)

    def set_shared_memory_config(self, n):
        for k in self._k:
            k.set_shared_memory_config(n)

    def __call__(self, *a, **kw):
        return self._k[REL_VAR](*a, **kw)

def _r4_compile_kernel(kernel_source, kernel_name, compute_capability=None, cuda_include_dirs=None, nvcc_options=None):
    base = _r4_compile(kernel_source, kernel_name, compute_capability, cuda_include_dirs, nvcc_options)
    v = _R4_TAB.get(_r4_hl.md5(kernel_source.encode()).hexdigest()) if kernel_name.startswith('skc_mm_xr<') else None
    if v is None:
        return base
    return _R4Kernel([base, _r4_compile(v, kernel_name, compute_capability, cuda_include_dirs, nvcc_options)])
REL4B_SET = [('pooler', 32), ('unpooler', 16), ('unpooler', 32)]
_r4m_prev_kernel_fn = kernel_fn

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    global REL_VAR
    c = data['config']
    REL_VAR = int((c['layer'], c['m']) in REL4B_SET)
    try:
        return _r4m_prev_kernel_fn(data, state)
    finally:
        REL_VAR = 0
_R4_SERVED = [0]
_R4R_OK: set = set()

def _r4_compile_kernel(kernel_source, kernel_name, compute_capability=None, cuda_include_dirs=None, nvcc_options=None):
    base = _r4_compile(kernel_source, kernel_name, compute_capability, cuda_include_dirs, nvcc_options)
    if not kernel_name.startswith('skc_mm_xr<') or kernel_source not in (SKC_RS_SRC_PL_REL_U2, _XRM_SRC[1]):
        return base
    return _R4Kernel([base, _r4_compile(_r4(kernel_source), kernel_name, compute_capability, cuda_include_dirs, nvcc_options)])
_r4r_getattr = _R4Kernel.__getattr__

def _r4r_served(self, n):
    if n == 'func' and REL_VAR == 1:
        _R4_SERVED[0] += 1
    return _r4r_getattr(self, n)
_R4Kernel.__getattr__ = _r4r_served
_r4r_prev_skcrs_kernel = _skcrs_kernel

def _skcrs_kernel(cfg: tuple, g: int, k: int, cr: int, mc: int):
    global _XR_COMPILE
    prev = _XR_COMPILE
    _XR_COMPILE = _r4_compile_kernel
    try:
        return _r4r_prev_skcrs_kernel(cfg, g, k, cr, mc)
    finally:
        _XR_COMPILE = prev
_r4r_prev_kernel_fn = kernel_fn

def _r4r_xr_expected(data, state):
    c, x = (data['config'], data['x'])
    layer, m, k = (c['layer'], c['m'], c['k'])
    g = (m + 7) // 8
    active = (layer, g) in SKC_RS_SET
    r = state.get('skcrs', {}).get(layer)
    if XRM_VAR and m == 16 and ((layer, 2) in _XRM_SET):
        nested = state.get('xrm16', {}).get('skcrs', {}).get(layer)
        if nested is not None:
            r, active = (nested, True)
    cfg = SKC_TABLE.get((layer, g)) if SKC_MIN_M.get(layer, 33) <= m <= 32 else None
    return bool(SKC_RS_ON and r is not None and (cfg is not None) and active and (m == 8 * g) and (int(SKC_XB_ON) == 2) and x.is_contiguous() and (x.data_ptr() % 16 == 0) and (not (r['mc'] and k // cfg[2] // 64 % r['mc'])))

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    c = data['config']
    key = (c['layer'], c['m'])
    if key not in REL4B_SET or key in _R4R_OK or (not _r4r_xr_expected(data, state)):
        return _r4r_prev_kernel_fn(data, state)
    _R4_SERVED[0] = 0
    out = _r4r_prev_kernel_fn(data, state)
    if not _R4_SERVED[0]:
        raise RuntimeError(f"REL4b-R: {key} is in REL4B_SET but launched no REL4b skc_mm_xr build (an edit to xr's sources lost the twin)")
    _R4R_OK.add(key)
    return out
T_OLD = 'template <int TT, int TW, int G, int NB, int SPS, int XS, int CR, int MC>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm('
T_NEW = 'template <int TT, int TW, int G, int NB, int SPS, int XS, int CR, int MC, int KK = 0, int KPP = 0>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm('
S_OLD = '       int M, int KP, int K, int N, u16* __restrict__ OUT, unsigned* __restrict__ flag, const int* __restrict__ etoff,\n'
S_NEW = '       int M, int KP_rt, int K_rt, int N, u16* __restrict__ OUT, unsigned* __restrict__ flag, const int* __restrict__ etoff,\n'
B_OLD = '  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int LKP = __ffs(KP) - 1;'
B_NEW = '  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int KP = KPP ? KPP : KP_rt, K = KK ? KK : K_rt;  // CRUMBS SKC-DIET2: K / KP folded at the judged qkv instances (exact)\n  const int LKP = KPP ? (KPP >= 16 ? 4 : KPP >= 8 ? 3 : KPP >= 4 ? 2 : KPP >= 2 ? 1 : 0) : __ffs(KP) - 1;'
L_OLD = '    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n'
L_NEW = '#pragma unroll 2\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n'

def _fq_fold(src: str, unroll2: bool=False) -> str:
    for old, new, n in ((T_OLD, T_NEW, 1), (S_OLD, S_NEW, 1), (B_OLD, B_NEW, 1)) + (((L_OLD, L_NEW, -1),) if unroll2 else ()):
        c = src.count(old)
        assert c == n if n > 0 else c >= 1, ('fold anchor', c, old[:60])
        src = src.replace(old, new)
    assert 'KPP ? (KPP >= 16' in src and 'KPP <= 16' not in src
    return src
FOLDG14 = 1
FOLD_VAR = 0
_FQ_ROUTE: dict = {}

class _FQKernel:
    __slots__ = ('_r', '_f')

    def __init__(self, r, f):
        object.__setattr__(self, '_r', r)
        object.__setattr__(self, '_f', f)

    def _sel(self):
        return self._f if FOLD_VAR and FULLG_VAR == 1 else self._r

    def __getattr__(self, n):
        return getattr(self._sel(), n)

    def __setattr__(self, n, v):
        setattr(self._r, n, v)
        setattr(self._f, n, v)

    def set_shared_memory_config(self, n):
        self._r.set_shared_memory_config(n)
        self._f.set_shared_memory_config(n)
_fq_prev_skc_kernel = _skc_kernel
_fq_prev_kernel_fn = kernel_fn

def _skc_kernel(cfg: tuple[int, int, int, int, int], g: int, k: int, layer: str | None=None, cr: int=0, mc: int=0):
    r = _fq_prev_skc_kernel(cfg, g, k, layer, cr, mc)
    if layer != 'qkv_gate' or g not in (1, 4) or (not isinstance(r, _FGKernel)):
        return r
    w = _FQ_ROUTE.get(id(r))
    if w is None:
        s = (SKC_SRC_PL_REL if SKC_REL else SKC_SRC_PL) if _skc_pl(layer) else SKC_SRC_REL if SKC_REL else SKC_SRC
        ed = s.replace(_FG_OLD, _FG_NEW)
        assert any((key[1] == _fg_hl.md5(ed.encode()).hexdigest() for key in _FG_TWINS)), "FOLD-G14: not FULLGS's twin source"
        tt, tw, kp, nb, sps = cfg
        name = f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, {cr}, {mc}, {k}, {kp}>'
        fs = _fq_fold(ed, g == 1)
        f = _farm_ck(fs, name, compute_capability='90a', nvcc_options={'skc_mm<9, 1, 1, 8, 1, 0, 1, 2, 8192, 8>': ['--ptxas-options=--minnctapersm=2'], 'skc_mm<9, 1, 4, 8, 1, 0, 1, 2, 8192, 8>': ['--maxrregcount=74']}.get(name)) if mc else _farm_ck(fs, name)
        w = _FQ_ROUTE[id(r)] = _FQKernel(r, f)
    need = max(_skc_smem(cfg, g, k, layer), 48 * 1024)
    if need > w._f._max_shared_mem_bytes:
        w._f.set_shared_memory_config(need)
    return w

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    global FOLD_VAR
    FOLD_VAR = int(bool(FOLDG14) and data['config']['m'] % 8 == 0)
    try:
        return _fq_prev_kernel_fn(data, state)
    finally:
        FOLD_VAR = 0
_EM_EDITS = (('template <int MT, int KO>\n__global__ void __launch_bounds__(288, 1) c12rs(', 'template <int MT, int KO, int EM = 0>\n__global__ void __launch_bounds__(288, 1) c12rs('), ("  if (wg == 1) return;\n  u16* P = reinterpret_cast<u16*>(sgen);  // slot 0 (WG0's first chunk, done): [token][64 features] BF16\n", "  if (wg == 1) return;\n  if constexpr (EM == 3) {  // C12RS-EM 3F: WG0 adds as today (d0 + d1) and stores fragment-direct; no P staging, no bar.sync 2\n    u16* O = Out + 64 * c;\n#pragma unroll\n    for (int jn = 0; jn < NN / 8; ++jn) {\n      const int t = 8 * jn + cb;\n      const float v0 = d[4 * jn] + P1[rw * PN + t], v1 = d[4 * jn + 1] + P1[rw * PN + t + 1];\n      const float v2 = d[4 * jn + 2] + P1[(rw + 8) * PN + t], v3 = d[4 * jn + 3] + P1[(rw + 8) * PN + t + 1];\n      if (t < M) { O[(size_t)t * 8192 + rw] = f2bf(v0); O[(size_t)t * 8192 + rw + 8] = f2bf(v2); }\n      if (t + 1 < M) { O[(size_t)(t + 1) * 8192 + rw] = f2bf(v1); O[(size_t)(t + 1) * 8192 + rw + 8] = f2bf(v3); }\n    }\n    return;\n  }\n  u16* P = reinterpret_cast<u16*>(sgen);  // slot 0 (WG0's first chunk, done): [token][64 features] BF16\n"))

def _em_apply(src: str) -> str:
    for old, new in _EM_EDITS:
        assert src.count(old) == 1, ('C12RS-EM 3F anchor', src.count(old), old[:60])
        src = src.replace(old, new)
    return src
RS_SRC_EM = _em_apply(RS_SRC)
C12RS_EM = 3
_em_prev_rs_kernel = _rs_kernel

def _rs_kernel(mt: int, ko: int):
    em = int(C12RS_EM)
    if ko != 0 or em != 3:
        return _em_prev_rs_kernel(mt, ko)
    k = _RS_KERNELS.get((mt, 0, em))
    if k is None:
        k = _RS_KERNELS[mt, 0, em] = _farm_ck(RS_SRC_EM, f'c12rs<{mt}, 0, {em}>', compute_capability='90a')
        k.set_shared_memory_config(_rs_smem(mt))
    return k
BIGM_K8_SHAPES = BIGM_K8_SHAPES - {('qkv_gate', 128), ('o', 128)}
import time
SMJ = 2
_SMJ_TARGETS = {('unpooler', 32), ('pooler', 32)}
_SMJ_WB = '    const unsigned char* wbase = (const unsigned char*)W + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;\n'
_SMJ_C0 = ('bulk_g2s(dst0 + c * SPS * 1536, wbase + ((size_t)c * NQ + j0 * SPS) * 1536, SPS * 1536, fb0);', 'bulk_g2s(dst0 + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)j0 * sj_, SPS * 1536, fb0);  // SMAJ')
_SMJ_C1 = ('bulk_g2s(dst + c * SPS * 1536, wbase + ((size_t)c * NQ + j * SPS) * 1536, SPS * 1536, fb);', 'bulk_g2s(dst + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)j * sj_, SPS * 1536, fb);  // SMAJ')
_SMJ_VARS = '  const bool smj_ = ((size_t)W & (size_t)1) != 0;  // SMAJ: bit 0 = the stage-major image\n  const unsigned char* w8_ = (const unsigned char*)((size_t)W & ~(size_t)3);  // bits 0-1 are arm flags\n  const size_t sc_ = smj_ ? (size_t)SPS * 1536 : (size_t)NQ * 1536;  // tile step\n  const size_t sj_ = smj_ ? (size_t)gridDim.x * TT * SPS * 1536 : (size_t)SPS * 1536;  // stage step\n  const unsigned char* wbase = smj_ ? w8_ + ((size_t)rg * KP + kp) * TT * SPS * 1536\n                                    : w8_ + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;\n'
_SMJ_LB = "  const int lb = rg * KP + kp;  // the escape tables' block index\n"
_SMJ_PIN = '  // PINIT2 (web-latency #3570): bit 1 = the producer warp inits its own full[] and issues the S0F head before the CTA barrier\n  const bool pin_ = !XS && ((size_t)W & (size_t)2) != 0;  // the x-first (!XS) path only\n  int pj0_ = 0;\n  if (pin_ && warp == NWC) {\n    if (lane == 0) {\n      for (int i = 0; i < NB; ++i) mbar_init(smem_u32(&full[i]), 1);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    __syncwarp();\n    const u32 psb_ = smem_u32(smem) + (8 * G * XS1 + 127) / 128 * 128;  // = sb on the !XS path\n    for (; pj0_ < S0F && pj0_ < NST && pj0_ < NB; ++pj0_) {\n      const u32 fb0 = smem_u32(&full[pj0_]), dst0 = psb_ + pj0_ * SST;\n      if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb0), "r"(WST) : "memory");\n      __syncwarp();\n      for (int c = lane; c < TT; c += 32) bulk_g2s(dst0 + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)pj0_ * sj_, SPS * 1536, fb0);\n    }\n  }\n'
_SMJ_INIT = ('{ mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), ', '{ if (!pin_) mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), ')
_SMJ_J0 = ('    int j0 = 0;\n', '    int j0 = pj0_;  // PINIT2: the head stages already issued before the barrier\n')
_SMJ_PATCHED = []

def _smj_skc(name: str, s: str) -> str:
    n = [s.count(a) for a in (_SMJ_WB, _SMJ_C0[0], _SMJ_C1[0], _SMJ_LB, _SMJ_INIT[0], _SMJ_J0[0])]
    if n == [0] * 6:
        return s
    assert n == [1] * 6, ('SMAJ / PINIT2 skc anchors', name, n)
    s = s.replace(_SMJ_WB, '    // SMAJ / PINIT2: wbase is set at function scope\n')
    s = s.replace(_SMJ_LB, _SMJ_LB + _SMJ_VARS + _SMJ_PIN)
    for a, b in (_SMJ_C0, _SMJ_C1, _SMJ_INIT, _SMJ_J0):
        s = s.replace(a, b)
    _SMJ_PATCHED.append(name + ' (skc: SMAJ + PINIT2)')
    return s

def _smj_xr(name: str, s: str) -> str:
    n = [s.count(a) for a in (_SMJ_WB, _SMJ_C0[0], _SMJ_C1[0])]
    if n == [0] * 3:
        return s
    assert n == [1] * 3, ('SMAJ xr anchors', name, n)
    s = s.replace(_SMJ_WB, '  ' + _SMJ_VARS.replace('\n  ', '\n    '))
    for a, b in (_SMJ_C0, _SMJ_C1):
        s = s.replace(a, b)
    _SMJ_PATCHED.append(name + ' (xr: SMAJ)')
    return s
_SMJ_SKC_NAMES = ('SKC_SRC', 'SKC_SRC_REL', 'SKC_SRC_PL', 'SKC_SRC_PL_REL')
_SMJ_XR_NAMES = ('SKC_RS_SRC', 'SKC_RS_SRC_REL', 'SKC_RS_SRC_PL', 'SKC_RS_SRC_PL_REL', 'SKC_RS_SRC_PL_REL_U2')
_SMJ_CACHE_NAMES = ('_SKC_KERNELS', '_FG_TWINS', '_FG_ROUTE', '_FQ_ROUTE', '_SKCRS_KERNELS', '_XRM_KERNELS')
_SMJ_PROD = {n: globals()[n] for n in _SMJ_SKC_NAMES + _SMJ_XR_NAMES + _SMJ_CACHE_NAMES + ('_XRM_SRC', '_D7Q_SRC', '_D7Q_CACHE')}
_SMJ_TWIN = {n: _smj_skc(n, globals()[n]) for n in _SMJ_SKC_NAMES}
_SMJ_TWIN.update({n: _smj_xr(n, globals()[n]) for n in _SMJ_XR_NAMES})
_SMJ_TWIN['_XRM_SRC'] = tuple((_smj_xr(f'_XRM_SRC[{i}]', s) for i, s in enumerate(_XRM_SRC)))
_SMJ_TWIN['_D7Q_SRC'] = {k: {n: _smj_skc(f'_D7Q_SRC[{k}][{n}]', v) for n, v in d.items()} for k, d in _D7Q_SRC.items()}
_SMJ_TWIN.update({n: {} for n in _SMJ_CACHE_NAMES})
_SMJ_TWIN['_D7Q_CACHE'] = {False: {'_SKC_KERNELS': _SMJ_TWIN['_SKC_KERNELS']}, True: {'_SKC_KERNELS': _PlqCache()}}
assert {'SKC_SRC_PL_REL (skc: SMAJ + PINIT2)', '_D7Q_SRC[True][SKC_SRC_PL_REL] (skc: SMAJ + PINIT2)', 'SKC_RS_SRC_PL_REL_U2 (xr: SMAJ)', '_XRM_SRC[1] (xr: SMAJ)'} <= set(_SMJ_PATCHED), _SMJ_PATCHED

def _smj_image(planes, n: int, k: int, tt: int, kp: int, sps: int):
    nrg, nst = (n // (16 * tt), k // 64 // kp // sps)
    b = planes.view(torch.uint8).reshape(-1)
    assert b.numel() == n * k * 3 // 2 and nrg * 16 * tt == n and (nst * kp * sps * 64 == k), ('SMAJ planes', b.numel(), n, k)
    return b.view(nrg, tt, kp, nst, sps * 1536).permute(3, 0, 2, 1, 4).contiguous().view(-1)
_smj_prev_prepare, _smj_prev_kernel_fn = (prepare, kernel_fn)

def _smj_planes(state, layer: str) -> dict:
    return state['c12']['qkv_gate'] if layer == 'qkv_gate' else state['skcrs'][layer]['C']

def prepare(weights):
    state = _smj_prev_prepare(weights)
    t0 = time.perf_counter()
    imgs, extra = ({}, 0)
    for layer in sorted({l_ for l_, _ in _SMJ_TARGETS}):
        cfgs = {SKC_TABLE[l_, g] for l_, g in SKC_TABLE if l_ == layer}
        assert len(cfgs) == 1, ('SMAJ: one skc config per layer', layer, cfgs)
        tt, tw, kp, nb, sps = cfgs.pop()
        if (state.get('c12', {}).get(layer) if layer == 'qkv_gate' else state.get('skcrs', {}).get(layer, {}).get('C')) is None:
            continue
        n, k = weights[layer].shape
        imgs[layer] = _smj_image(_smj_planes(state, layer)['w'], n, k, tt, kp, sps)
        extra += imgs[layer].numel()
    torch.cuda.synchronize()
    state['smaj_img'] = imgs
    state['smaj_info'] = {'extra_bytes': extra, 'prepare_s': time.perf_counter() - t0}
    return state

def kernel_fn(data, state):
    cfg = data['config']
    arm = int(SMJ)
    if not arm or (cfg['layer'], cfg['m']) not in _SMJ_TARGETS or (not state.get('smaj_img')):
        return _smj_prev_kernel_fn(data, state)
    assert arm == 2, 'SMAJ merge form: Z only'
    swap = [(_smj_planes(state, layer), img) for layer, img in state['smaj_img'].items()]
    previous = [(C, C['w']) for C, _ in swap]
    try:
        globals().update(_SMJ_TWIN)
        for C, img in swap:
            C['w'] = img[1:]
        return _smj_prev_kernel_fn(data, state)
    finally:
        globals().update(_SMJ_PROD)
        for C, weight in previous:
            C['w'] = weight
_smjlf_prev_kernel_fn = kernel_fn

def kernel_fn(data, state):
    cfg = data['config']
    if SMJ and (cfg['layer'], cfg['m']) in _SMJ_TARGETS:
        changed = [n for n, v in _SMJ_PROD.items() if globals()[n] is not v]
        if changed:
            raise RuntimeError(f"SMAJ: {changed} changed after the SMAJ block loaded; rebuild _SMJ_TWIN and _SMJ_PROD from today's globals")
    return _smjlf_prev_kernel_fn(data, state)
import time
SMQ = 2
SMQ_FORM = 'C'
_SMQ_TARGETS = {('qkv_gate', 16), ('qkv_gate', 8)}
_SMQ_OLD = ('    const unsigned char* wbase = (const unsigned char*)W + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;\n', 'bulk_g2s(dst0 + c * SPS * 1536, wbase + ((size_t)c * NQ + j0 * SPS) * 1536, SPS * 1536, fb0);', 'bulk_g2s(dst + c * SPS * 1536, wbase + ((size_t)c * NQ + j * SPS) * 1536, SPS * 1536, fb);')
if SMQ_FORM == 'R':
    _SMQ_NEW = ('    const bool smj_ = ((size_t)W & (size_t)1) != 0;  // SMAJQ-R: bit 0 set by the host = the stage-major image\n    const unsigned char* w8_ = (const unsigned char*)((size_t)W & ~(size_t)1);\n    const size_t sc_ = smj_ ? (size_t)SPS * 1536 : (size_t)NQ * 1536;  // tile step\n    const size_t sj_ = smj_ ? (size_t)gridDim.x * TT * SPS * 1536 : (size_t)SPS * 1536;  // stage step\n    const unsigned char* wbase = smj_ ? w8_ + ((size_t)rg * KP + kp) * TT * SPS * 1536\n                                      : w8_ + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;\n', 'bulk_g2s(dst0 + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)j0 * sj_, SPS * 1536, fb0);  // SMAJQ-R', 'bulk_g2s(dst + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)j * sj_, SPS * 1536, fb);  // SMAJQ-R')
else:
    _SMQ_NEW = ('    const unsigned char* wbase = (const unsigned char*)W + ((size_t)rg * KP + kp) * TT * SPS * 1536;  // SMAJQ-C: the image\n', 'bulk_g2s(dst0 + c * SPS * 1536, wbase + ((size_t)c + (size_t)j0 * gridDim.x * TT) * SPS * 1536, SPS * 1536, fb0);  // SMAJQ-C', 'bulk_g2s(dst + c * SPS * 1536, wbase + ((size_t)c + (size_t)j * gridDim.x * TT) * SPS * 1536, SPS * 1536, fb);  // SMAJQ-C')
_SMQ_PATCHED = []

def _smq_skc(name: str, s: str) -> str:
    n = [s.count(a) for a in _SMQ_OLD]
    if n == [0, 0, 0]:
        return s
    assert n == [1, 1, 1], ('SMAJQ anchors', name, n)
    for a, b in zip(_SMQ_OLD, _SMQ_NEW):
        s = s.replace(a, b)
    _SMQ_PATCHED.append(name)
    return s
_SMQ_SKC_NAMES = ('SKC_SRC', 'SKC_SRC_REL', 'SKC_SRC_PL', 'SKC_SRC_PL_REL')
_SMQ_CACHE_NAMES = ('_SKC_KERNELS', '_FG_TWINS', '_FG_ROUTE', '_FQ_ROUTE')
_SMQ_PROD = {n: globals()[n] for n in _SMQ_SKC_NAMES + _SMQ_CACHE_NAMES + ('_D7Q_SRC', '_D7Q_CACHE')}
_SMQ_TWIN = {n: _smq_skc(n, globals()[n]) for n in _SMQ_SKC_NAMES}
_SMQ_TWIN['_D7Q_SRC'] = {k: {n: _smq_skc(f'_D7Q_SRC[{k}][{n}]', v) for n, v in d.items()} for k, d in _D7Q_SRC.items()}
_SMQ_TWIN.update({n: {} for n in _SMQ_CACHE_NAMES})
_SMQ_TWIN['_D7Q_CACHE'] = {False: {'_SKC_KERNELS': _SMQ_TWIN['_SKC_KERNELS']}, True: {'_SKC_KERNELS': _PlqCache()}}
assert {'SKC_SRC_PL_REL', '_D7Q_SRC[True][SKC_SRC_PL_REL]'} <= set(_SMQ_PATCHED), _SMQ_PATCHED

def _smq_image(planes, n: int, k: int, tt: int, kp: int, sps: int):
    nrg, nst = (n // (16 * tt), k // 64 // kp // sps)
    b = planes.view(torch.uint8).reshape(-1)
    assert b.numel() == n * k * 3 // 2 and nrg * 16 * tt == n and (nst * kp * sps * 64 == k), ('SMAJ planes', b.numel(), n, k)
    return b.view(nrg, tt, kp, nst, sps * 1536).permute(3, 0, 2, 1, 4).contiguous().view(-1)
_smq_prev_prepare, _smq_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights):
    state = _smq_prev_prepare(weights)
    t0 = time.perf_counter()
    cfgs = {SKC_TABLE[l_, g] for l_, g in SKC_TABLE if l_ == 'qkv_gate'}
    assert len(cfgs) == 1, ('SMAJQ: one skc config at qkv_gate', cfgs)
    tt, tw, kp, nb, sps = cfgs.pop()
    C = state.get('c12', {}).get('qkv_gate')
    if C is None:
        return state
    n, k = weights['qkv_gate'].shape
    img = _smq_image(C['w'], n, k, tt, kp, sps)
    torch.cuda.synchronize()
    state['smaq_img'] = img
    state['smaq_info'] = {'extra_bytes': img.numel(), 'prepare_s': time.perf_counter() - t0}
    return state

def kernel_fn(data, state):
    cfg = data['config']
    arm = int(SMQ)
    if not arm or (cfg['layer'], cfg['m']) not in _SMQ_TARGETS or 'smaq_img' not in state:
        return _smq_prev_kernel_fn(data, state)
    changed = [n for n, v in _SMQ_PROD.items() if globals()[n] is not v]
    if changed:
        raise RuntimeError(f"SMAJQ: {changed} changed after the SMAJQ block loaded; rebuild _SMQ_TWIN and _SMQ_PROD from today's globals")
    assert arm == 2, 'SMAJQ merge form: Z only'
    C = state['c12']['qkv_gate']
    img, prod = (state['smaq_img'], C['w'])
    try:
        globals().update(_SMQ_TWIN)
        C['w'] = img[1:] if SMQ_FORM == 'R' else img
        return _smq_prev_kernel_fn(data, state)
    finally:
        globals().update(_SMQ_PROD)
        C['w'] = prod
SX16 = 2
_SX16_TARGETS = {('pooler', 16), ('unpooler', 16)}
_sx16_prev_prepare, _sx16_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights):
    state = _sx16_prev_prepare(weights)
    t0 = time.perf_counter()
    imgs, srcs, extra, how = ({}, {}, 0, [])
    for layer in sorted({l_ for l_, _ in _SX16_TARGETS}):
        C16 = state.get('xrm16', {}).get('skcrs', {}).get(layer, {}).get('C')
        if C16 is None:
            continue
        C32 = state.get('skcrs', {}).get(layer, {}).get('C')
        m32 = state.get('smaj_img', {}).get(layer)
        p16 = C16['w'].view(torch.uint8).reshape(-1)
        if m32 is not None and C32 is not None and (SKC_TABLE[layer, 2] == SKC_TABLE[layer, 4]) and torch.equal(p16, C32['w'].view(torch.uint8).reshape(-1)):
            srcs[layer], h = ('smaj', 'the M32 image')
        else:
            tt, tw, kp, nb, sps = SKC_TABLE[layer, 2]
            n, k = weights[layer].shape
            imgs[layer] = _smj_image(C16['w'], n, k, tt, kp, sps)
            extra += imgs[layer].numel()
            srcs[layer], h = ('own', 'its own image')
        how.append(f'{layer}: {h}')
    torch.cuda.synchronize()
    state['smax16_img'], state['smax16_src'] = (imgs, srcs)
    state['smax16_info'] = {'extra_bytes': extra, 'prepare_s': time.perf_counter() - t0, 'images': how}
    return state

def kernel_fn(data, state):
    cfg = data['config']
    layer = cfg['layer']
    if not SX16 or (layer, cfg['m']) not in _SX16_TARGETS or layer not in state.get('smax16_src', {}):
        return _sx16_prev_kernel_fn(data, state)
    changed = [n for n, v in _SMJ_PROD.items() if globals()[n] is not v]
    if changed:
        raise RuntimeError(f"SMAJ-XR16: {changed} changed after the SMAJ block loaded; rebuild _SMJ_TWIN and _SMJ_PROD from today's globals")
    img = state['smaj_img'][layer] if state['smax16_src'][layer] == 'smaj' else state['smax16_img'][layer]
    C = state['xrm16']['skcrs'][layer]['C']
    prod = C['w']
    try:
        globals().update(_SMJ_TWIN)
        C['w'] = img[1:]
        return _sx16_prev_kernel_fn(data, state)
    finally:
        globals().update(_SMJ_PROD)
        C['w'] = prod
SPAIR = 1
_SPR_F1 = 0
_SPR_Q32 = ('qkv_gate', 32)
_C12EPI_EDITS = (('__device__ __forceinline__ uint4 lds128(u32 a) {', '__device__ __forceinline__ float lds_f32(u32 a) {  // C12-EPI F1: an ordered shared load\n  float v;\n  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {'), ('  if (warp == NW) {  // producer\n', "  // C12-EPI F1: when the epilogue fits one warp (ROWS * M <= 32), the escape warp's lanes own it and address it before the barrier\n  const bool f1 = ROWS * M <= 32;\n  u32 ae0 = 0, ar0 = 0;\n  bool own0 = false;  // set only by the owning escape lanes: a flag ptxas can't re-derive from TID below the barrier\n  u16* o0 = Out;\n  if (warp == NW) {  // producer\n"), ('        if (m < M) atomicAdd(&ecs[r][m], fmaf(xv[m], wt, -xv[m] * wd));\n    }\n  } else {  // consumers\n', "        if (m < M) atomicAdd(&ecs[r][m], fmaf(xv[m], wt, -xv[m] * wd));\n    }\n    if (f1 && lane < ROWS * M) {  // C12-EPI F1: this lane's output (token m0, row R0), addressed before the barrier\n      const int m0 = lane / ROWS, R0 = lane % ROWS;\n      ae0 = smem_u32(&ecs[R0][m0]);\n      ar0 = smem_u32(&red[0][R0][m0]);\n      o0 = Out + (size_t)m0 * N + T0 * 16 + R0;\n      own0 = true;\n    }\n  } else {  // consumers\n"), ('  __syncthreads();\n  for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {', "  __syncthreads();\n  if (f1) {  // C12-EPI F1: today's sum (ecs, then warps 0..NW-1 in order), today's store, from the escape warp's addresses\n    if (own0) {\n      float v = lds_f32(ae0);\n#pragma unroll\n      for (int w = 0; w < NW; w++) v += lds_f32(ar0 + w * (ROWS * 9 * 4));\n      *o0 = f2bf(v);\n    }\n    return;\n  }\n  for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {"))
_SPR_EDITS = _C12EPI_EDITS
del _C12EPI_EDITS
_SPR_K: dict = {}

def _spr_c12epi_src(pl: bool) -> str:
    t = _DEC4_MM_SRC
    if pl:
        assert t.count(_C12_PL_OLD) == 1, 'PL anchor'
        t = t.replace(_C12_PL_OLD, _C12_PL_NEW)
    for old, new in _SPR_EDITS:
        assert t.count(old) == 1, ('C12-EPI anchor', old[:60])
        t = t.replace(old, new)
    return t

def _spr_c12epi_kernel(cfg, pl):
    key = (tuple(cfg), int(bool(pl)))
    k = _SPR_K.get(key)
    if k is None:
        k = _farm_ck(_spr_c12epi_src(bool(pl)), 'c12_mm<%d,%d,%d,false>' % tuple(cfg), nvcc_options=['--ptxas-options=--minnctapersm=2'] if tuple(cfg) == (8, 1, 4) and pl else None)
        k.set_shared_memory_config(max(_c12_smem(cfg, False, False), 48 * 1024))
        _SPR_K[key] = k
    return k
_spr_prev_c12_kernel = _c12_kernel

def _c12_kernel(cfg: tuple[int, int, int], xt: bool=False, tm: bool=False, pl: bool=False):
    if _SPR_F1 and DEC4_ON and (not tm) and (not xt) and (tuple(cfg) == (8, 1, 4)):
        return _spr_c12epi_kernel(cfg, pl)
    return _spr_prev_c12_kernel(cfg, xt, tm, pl)
_spr_prev_kernel_fn = kernel_fn

def kernel_fn(data, state):
    global _SPR_F1, _SMQ_TARGETS
    cfg = data['config']
    key = (cfg['layer'], cfg['m'])
    if not SPAIR:
        return _spr_prev_kernel_fn(data, state)
    if key == ('pooler', 1):
        _SPR_F1 = 1
        try:
            return _spr_prev_kernel_fn(data, state)
        finally:
            _SPR_F1 = 0
    if key == _SPR_Q32:
        keep = _SMQ_TARGETS
        _SMQ_TARGETS = keep | {_SPR_Q32}
        try:
            return _spr_prev_kernel_fn(data, state)
        finally:
            _SMQ_TARGETS = keep
    return _spr_prev_kernel_fn(data, state)
PFX = 1
_PFX_RERUNS: list = []

def _pfx_alt(w: torch.Tensor, b4: int) -> torch.Tensor:
    base = b4 & 255
    bits = w.view(torch.int16).to(torch.int32) & 65535
    e7 = bits >> 8 & 127
    r, c = ((e7 < base) | (e7 > base + 7)).nonzero(as_tuple=True)
    out = w.clone()
    if r.numel():
        wt = w[r, c].float()
        wd = (base << 8 | bits[r, c] & 255).to(torch.int16).view(torch.bfloat16).float()
        out[r, c] = (wd + (wt - wd)).to(torch.bfloat16)
    return out
_pfx_prev_c12_verify_kernel, _pfx_prev_c12u_verify, _pfx_prev_c12uu_verify = (_c12_verify_kernel, _c12u_verify, _c12uu_verify)

def _c12_verify_kernel(P: dict, w: torch.Tensor, cfg: tuple[int, int, int], xt: bool=False) -> None:
    try:
        _pfx_prev_c12_verify_kernel(P, w, cfg, xt)
    except RuntimeError:
        wa = _pfx_alt(w, P['b4']) if PFX else w
        if wa is w or torch.equal(wa.view(torch.int16), w.view(torch.int16)):
            raise
        try:
            _pfx_prev_c12_verify_kernel(P, wa, cfg, xt)
        except RuntimeError:
            _PFX_RERUNS.append(('c12', cfg, False))
            raise
        _PFX_RERUNS.append(('c12', cfg, True))

def _c12u_verify(cu: dict, w: torch.Tensor, mc: int) -> bool:
    if _pfx_prev_c12u_verify(cu, w, mc):
        return True
    wa = _pfx_alt(w, cu['P']['b4']) if PFX else w
    if wa is w or torch.equal(wa.view(torch.int16), w.view(torch.int16)):
        return False
    ok = _pfx_prev_c12u_verify(cu, wa, mc)
    _PFX_RERUNS.append(('c12u', mc, ok))
    return ok

def _c12uu_verify(cu: dict, w: torch.Tensor, mc: int) -> bool:
    if _pfx_prev_c12uu_verify(cu, w, mc):
        return True
    wa = _pfx_alt(w, cu['P']['b4']) if PFX else w
    if wa is w or torch.equal(wa.view(torch.int16), w.view(torch.int16)):
        return False
    ok = _pfx_prev_c12uu_verify(cu, wa, mc)
    _PFX_RERUNS.append(('c12uu', mc, ok))
    return ok
PL2 = 2
_PL2_RTN_OLD = 'rt_wn(const unsigned char* __restrict__ Wimg, const __grid_constant__ TMap tmx,\n    float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {'
_PL2_RTN_NEW = 'rt_wn(const unsigned char* __restrict__ Wimg, float* __restrict__ out,\n    unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN, const __grid_constant__ TMap tmx) {  // PL2: every scalar in 0x210-0x237'
_PL2_RS_EDITS = (('template <int MT, int KO, int EM = 0>\n__global__ void __launch_bounds__(288, 1) c12rs(', 'struct RsMeta2 { struct { unsigned long long mask; unsigned base, pad; } e[128]; };  // PL2: one 16-B record per CTA\ntemplate <int MT, int KO, int EM = 0>\n__global__ void __launch_bounds__(288, 1) c12rs('), ('c12rs(const unsigned char* __restrict__ Wc, u16* __restrict__ Out, int M,\n    const __grid_constant__ TMap tmx, const __grid_constant__ RsMeta meta, u32 b4) {', 'c12rs(const unsigned char* __restrict__ Wc, u16* __restrict__ Out, int M, u32 b4,\n    const __grid_constant__ TMap tmx, const __grid_constant__ RsMeta2 meta) {  // PL2: b4 in line 0x200, meta as records'), ('const unsigned long long mk = meta.mask[c];', 'const unsigned long long mk = meta.e[c].mask;'), ('size_t off = meta.base[c];', 'size_t off = meta.e[c].base;'))

def _pl2_src():
    assert RTN_SRC.count(_PL2_RTN_OLD) == 1, 'PL2 rt_wn signature anchor'
    rtn = RTN_SRC.replace(_PL2_RTN_OLD, _PL2_RTN_NEW)
    rs2 = RS_SRC_EM
    for a, b in _PL2_RS_EDITS:
        assert rs2.count(a) == 1, ('PL2 c12rs anchor', rs2.count(a), a[:50])
        rs2 = rs2.replace(a, b)
    return (rtn, rs2)
RTN_SRC_PL2, RS_SRC_EM_PL2 = _pl2_src()
_PL2_KERNELS: dict = {}

class _PL2Rec(ctypes.Structure):
    _fields_ = [('mask', ctypes.c_uint64), ('base', ctypes.c_uint32), ('pad', ctypes.c_uint32)]

class _PL2Meta(ctypes.Structure):
    _fields_ = [('e', _PL2Rec * 128)]

def _pl2_rtn_kernel(t: int):
    name, smem = _RTN_CFG[t]
    k = _PL2_KERNELS.get(('rtn', name))
    if k is None:
        k = _PL2_KERNELS['rtn', name] = _farm_ck(RTN_SRC_PL2, name, compute_capability='90a')
        k.set_shared_memory_config(smem)
    return k

def _pl2_rs_kernel(mt: int):
    k = _PL2_KERNELS.get(('rs', mt))
    if k is None:
        k = _PL2_KERNELS['rs', mt] = _farm_ck(RS_SRC_EM_PL2, f'c12rs<{mt}, 0, 3>', compute_capability='90a', nvcc_options=['--maxrregcount=108'] if mt == 2 else None)
        k.set_shared_memory_config(_rs_smem(mt))
    return k
_pl2_prev_rtn_launch = _rtn_launch

def _rtn_launch(img: torch.Tensor, x: torch.Tensor, out: torch.Tensor, cnt: torch.Tensor, flag: torch.Tensor, t: int=RTN_T) -> None:
    if int(PL2) != 2 or t != RTN32_T:
        return _pl2_prev_rtn_launch(img, x, out, cnt, flag, t)
    m = x.shape[0]
    tgn = (m + t - 1) // t
    args = [ctypes.c_void_p(img.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(m), ctypes.c_int(tgn), _rt_x_tmap(x, t)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_pl2_rtn_kernel(t).func, 4 * tgn * RTN_KP, 1, 1, 192, 1, 1, _RTN_CFG[t][1], torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wn (PL2): {rc}')
_pl2_prev_prepare, _pl2_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights):
    state = _pl2_prev_prepare(weights)
    rs = state.get('c12rs')
    if rs is not None:
        m2 = _PL2Meta()
        for i in range(128):
            m2.e[i].mask, m2.e[i].base, m2.e[i].pad = (rs['meta'].mask[i], rs['meta'].base[i], 0)
        bad = [i for i in range(128) if m2.e[i].mask != rs['meta'].mask[i] or m2.e[i].base != rs['meta'].base[i]]
        assert not bad, ("PL2: meta2 records differ from today's mask / base at CTAs", bad[:8])
        state['pl2_meta'] = m2
        for mt in (1, 2):
            _pl2_rs_kernel(mt)
        _pl2_rtn_kernel(RTN32_T)
        torch.cuda.synchronize()
    return state

def kernel_fn(data, state):
    cfg = data['config']
    layer, M, N, K = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
    x = data['x']
    rs, m2 = (state.get('c12rs'), state.get('pl2_meta'))
    if int(PL2) != 2 or layer != 'o' or rs is None or (m2 is None) or (not C12RS_ON) or (int(C12RS_EM) != 3) or (not max(BFO_MIN_M, C12RS_MIN_M) <= M <= BFO_MAX_M) or (N != 8192) or (K != 1024) or (not x.is_contiguous()) or (x.data_ptr() % 16):
        return _pl2_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.bfloat16 and (tuple(given.shape) == (M, N)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    mt = 1 if M <= 16 else 2
    args = [ctypes.c_void_p(rs['w'].data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(M), ctypes.c_uint32(rs['b4']), _bfo_x_tmap(x, mt), m2]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_pl2_rs_kernel(mt).func, 128, 1, 1, 288, 1, 1, _rs_smem(mt), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel c12rs (PL2): {rc}')
    return out
BDRAIN = 1
_BDR_TARGETS = {('qkv_gate', 128), ('pooler', 128)}
XHOIST = 1
_XH_N = [0]
_XH_HEAD = '    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n'
_XH_HEAD_NEW = "    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      uint4 xha[G], xhb[G];  // XHOIST: this stage's x pieces from xsb (resident since xbar), loaded under the W wait\n      if (!XS && SPS == 1) {\n#pragma unroll\n        for (int g = 0; g < G; ++g) {\n          const u32 xq = xsb + (g * 8 + g8) * XS1 + j * 128 + t4 * 32;\n          xha[g] = lds128(xq); xhb[g] = lds128(xq + 16);\n        }\n      }\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n"
_XH_XL = '              xa[g] = lds128(xp); xb[g] = lds128(xp + 16);\n'
_XH_XL_NEW = '              if (SPS == 1) { xa[g] = xha[g]; xb[g] = xhb[g]; }  // XHOIST: loaded before the wait (same address: sp = 0)\n              else { xa[g] = lds128(xp); xb[g] = lds128(xp + 16); }\n'

def _xh_src(src: str) -> str:
    n = src.count(_XH_HEAD)
    assert n >= 1 and src.count(_XH_XL) == n and (src.count('(j * SPS + sp) * 128 + t4 * 32') == n), ('XHOIST anchors', n)
    return src.replace(_XH_HEAD, _XH_HEAD_NEW).replace(_XH_XL, _XH_XL_NEW)

class _XHKernel:
    __slots__ = ('_r', '_x')

    def __init__(self, r, x):
        object.__setattr__(self, '_r', r)
        object.__setattr__(self, '_x', x)

    def _sel(self):
        r = self._r
        on = FULLG_VAR == 1 and (FOLD_VAR if isinstance(r, _FQKernel) else True)
        return self._x if XHOIST and on else r

    def __getattr__(self, n):
        return getattr(self._sel(), n)

    def __setattr__(self, n, v):
        setattr(self._r, n, v)
        setattr(self._x, n, v)

    def set_shared_memory_config(self, n):
        self._r.set_shared_memory_config(n)
        self._x.set_shared_memory_config(n)
_XH_ROUTE: dict = {}
_xh_prev_skc_kernel = _skc_kernel

def _skc_kernel(cfg: tuple[int, int, int, int, int], g: int, k: int, layer: str | None=None, cr: int=0, mc: int=0):
    r = _xh_prev_skc_kernel(cfg, g, k, layer, cr, mc)
    if layer != 'qkv_gate' or g != 2 or _skc_xs(cfg, layer, g) or (not isinstance(r, (_FQKernel, _FGKernel))):
        return r
    w = _XH_ROUTE.get(id(r))
    if w is None:
        s0 = (SKC_SRC_PL_REL if SKC_REL else SKC_SRC_PL) if _skc_pl(layer) else SKC_SRC_REL if SKC_REL else SKC_SRC
        ed = s0.replace(_FG_OLD, _FG_NEW)
        tt, tw, kp, nb, sps = cfg
        if isinstance(r, _FQKernel):
            src = _fq_fold(ed, g == 1)
            name = f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, {cr}, {mc}, {k}, {kp}>'
            opts = {'skc_mm<9, 1, 1, 8, 1, 0, 1, 2, 8192, 8>': ['--ptxas-options=--minnctapersm=2'], 'skc_mm<9, 1, 4, 8, 1, 0, 1, 2, 8192, 8>': ['--maxrregcount=74']}.get(name)
        else:
            src, name, opts = (ed, f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, {cr}, {mc}>', None)
        x = _farm_ck(_xh_src(src), name, compute_capability='90a', nvcc_options=opts) if mc else _farm_ck(_xh_src(src), name)
        _XH_N[0] += 1
        w = _XH_ROUTE[id(r)] = _XHKernel(r, x)
    need = max(_skc_smem(cfg, g, k, layer), 48 * 1024)
    if need > w._x._max_shared_mem_bytes:
        w._x.set_shared_memory_config(need)
    return w
XH32 = 1
_X3_N = [0]
_X3_HEAD = '    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n'
_X3_HEAD_NEW = "    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      uint4 xha[G], xhb[G];  // XHOIST: this stage's x pieces from xsb (resident since xbar), loaded under the W wait\n      if (!XS && SPS == 1) {\n#pragma unroll\n        for (int g = 0; g < (G > 2 ? 2 : G); ++g) {  // XH32: groups 0-1 only (register budget)\n          const u32 xq = xsb + (g * 8 + g8) * XS1 + j * 128 + t4 * 32;\n          xha[g] = lds128(xq); xhb[g] = lds128(xq + 16);\n        }\n      }\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n"
_X3_XL = '              xa[g] = lds128(xp); xb[g] = lds128(xp + 16);\n'
_X3_XL_NEW = '              if (SPS == 1 && g < (G > 2 ? 2 : G)) { xa[g] = xha[g]; xb[g] = xhb[g]; }  // XH32: hoisted half\n              else { xa[g] = lds128(xp); xb[g] = lds128(xp + 16); }\n'

def _x3_src(src: str) -> str:
    n = src.count(_X3_HEAD)
    assert n >= 1 and src.count(_X3_XL) == n and (src.count('(j * SPS + sp) * 128 + t4 * 32') == n), ('XHOIST anchors', n)
    return src.replace(_X3_HEAD, _X3_HEAD_NEW).replace(_X3_XL, _X3_XL_NEW)

class _X3Kernel:
    __slots__ = ('_r', '_x')

    def __init__(self, r, x):
        object.__setattr__(self, '_r', r)
        object.__setattr__(self, '_x', x)

    def _sel(self):
        r = self._r
        on = FULLG_VAR == 1 and (FOLD_VAR if isinstance(r, _FQKernel) else True)
        return self._x if XH32 and on else r

    def __getattr__(self, n):
        return getattr(self._sel(), n)

    def __setattr__(self, n, v):
        setattr(self._r, n, v)
        setattr(self._x, n, v)

    def set_shared_memory_config(self, n):
        self._r.set_shared_memory_config(n)
        self._x.set_shared_memory_config(n)
_X3_ROUTE: dict = {}
_x3_prev_skc_kernel = _skc_kernel

def _skc_kernel(cfg: tuple[int, int, int, int, int], g: int, k: int, layer: str | None=None, cr: int=0, mc: int=0):
    r = _x3_prev_skc_kernel(cfg, g, k, layer, cr, mc)
    if layer != 'qkv_gate' or g != 4 or _skc_xs(cfg, layer, g) or (not isinstance(r, (_FQKernel, _FGKernel))):
        return r
    w = _X3_ROUTE.get(id(r))
    if w is None:
        s0 = (SKC_SRC_PL_REL if SKC_REL else SKC_SRC_PL) if _skc_pl(layer) else SKC_SRC_REL if SKC_REL else SKC_SRC
        ed = s0.replace(_FG_OLD, _FG_NEW)
        tt, tw, kp, nb, sps = cfg
        if isinstance(r, _FQKernel):
            src = _fq_fold(ed, g == 1)
            name = f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, {cr}, {mc}, {k}, {kp}>'
            opts = {'skc_mm<9, 1, 1, 8, 1, 0, 1, 2, 8192, 8>': ['--ptxas-options=--minnctapersm=2'], 'skc_mm<9, 1, 4, 8, 1, 0, 1, 2, 8192, 8>': ['--maxrregcount=74']}.get(name)
        else:
            src, name, opts = (ed, f'skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, {cr}, {mc}>', None)
        x = _farm_ck(_x3_src(src), name, compute_capability='90a', nvcc_options=opts) if mc else _farm_ck(_x3_src(src), name)
        _X3_N[0] += 1
        w = _X3_ROUTE[id(r)] = _X3Kernel(r, x)
    need = max(_skc_smem(cfg, g, k, layer), 48 * 1024)
    if need > w._x._max_shared_mem_bytes:
        w._x.set_shared_memory_config(need)
    return w
CRUMB_B1 = 0
CRUMB_B2 = 1
CRUMB_B3 = 0
CRUMB_B4 = 1
CRUMB_B5 = 1
_CRUMB_AT = [None]
_C1_OLD = '    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (warp == 4) {'
_C1_NEW = '    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  if (warp != 5) asm volatile("bar.sync 2, 160;" ::: "memory");  // RT5-EARLY (#4973): warps 0-4 join here; helper warp 5 starts its ticket / zero / acquire at once\n  if (warp == 4) {'
_C1_K: list = []
_c1_prev_rtp5_kernel = _rtp5_kernel

def _rtp5_kernel():
    k = _c1_prev_rtp5_kernel()
    if not _C1_K:
        src = RTP5_SRC_V2 if RLOT_V2_M128 else RTP4_SRC
        assert k is _RT_KERNELS[_RTP5_NAME] and src.count(_C1_OLD) == 1, 'CRUMB B1: RT5E anchor'
        t = _farm_ck(src.replace(_C1_OLD, _C1_NEW), _RTP5_NAME, compute_capability='90a')
        t.set_shared_memory_config(_RTP5_SMEM)
        _C1_K.append(t)
    return _C1_K[0] if CRUMB_B1 and _CRUMB_AT[0] == ('router', 128) else k
_XD_N = [0]
_XD_WAIT = '        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // the other A buffer\'s MMAs are done\n'
_XD_LDS = '        const uint4 pa = lds128(ua), pb = lds128(ua + 512), pc = lds128(ua + 1024);\n'
_XD_NEW = '        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");  // XR-D2: retire step jj - 1\'s group (this A buffer\'s last reader) after this stage\'s wait and loads\n'

def _xd_src(src: str):
    if src.count(_XD_WAIT) != 1 or src.count(_XD_LDS) != 1:
        return None
    return src.replace(_XD_WAIT, '').replace(_XD_LDS, _XD_LDS + _XD_NEW)

class _XdKernel:
    __slots__ = ('_k',)

    def __init__(self, ks):
        object.__setattr__(self, '_k', ks)

    def _sel(self):
        return self._k[1] if CRUMB_B3 and _CRUMB_AT[0] == ('unpooler', 16) else self._k[0]

    def __getattr__(self, n):
        return getattr(self._sel(), n)

    def __setattr__(self, n, v):
        for k in self._k:
            setattr(k, n, v)

    def set_shared_memory_config(self, n):
        for k in self._k:
            k.set_shared_memory_config(n)

    def __call__(self, *a, **kw):
        return self._sel()(*a, **kw)
_xd_compile_base = _r4_compile

def _xd_compile(kernel_source, kernel_name, compute_capability=None, cuda_include_dirs=None, nvcc_options=None):
    base = _xd_compile_base(kernel_source, kernel_name, compute_capability, cuda_include_dirs, nvcc_options)
    v = _xd_src(kernel_source) if kernel_name.startswith('skc_mm_xr<') else None
    if v is None:
        return base
    _XD_N[0] += 1
    return _XdKernel([base, _xd_compile_base(v, kernel_name, compute_capability, cuda_include_dirs, nvcc_options)])
_xd_prev_skcrs_kernel = _skcrs_kernel

def _skcrs_kernel(cfg: tuple, g: int, k: int, cr: int, mc: int):
    global _r4_compile
    if _CRUMB_AT[0] != ('unpooler', 16):
        return _xd_prev_skcrs_kernel(cfg, g, k, cr, mc)
    prev = _r4_compile
    _r4_compile = _xd_compile
    try:
        return _xd_prev_skcrs_kernel(cfg, g, k, cr, mc)
    finally:
        _r4_compile = prev
_C4_ARGS = ((8, 2, 3), True, False, 0)
_C4_OPTS = ['--maxrregcount=48']
_C4_K: list = []
_c4_prev_c12_kernel = _c12_kernel

def _c12_kernel(cfg: tuple[int, int, int], xt: bool=False, tm: bool=False, pl: bool=False):
    k = _c4_prev_c12_kernel(cfg, xt, tm, pl)
    if (tuple(cfg), bool(xt), bool(tm), int(bool(pl) and (not tm))) != _C4_ARGS:
        return k
    if not _C4_K:
        assert k is _C12_KERNELS[_C4_ARGS], "CRUMB B4: pooler M8's c12_mm is not the base getter's C12_SRC build"
        t = _farm_ck(C12_SRC, 'c12_mm<%d,%d,%d,true>' % _C4_ARGS[0], nvcc_options=_C4_OPTS)
        t.set_shared_memory_config(max(_c12_smem(_C4_ARGS[0], True, False), 48 * 1024))
        _C4_K.append(t)
    return _C4_K[0] if CRUMB_B4 and _CRUMB_AT[0] == ('pooler', 8) else k
_C5_NAME = f'rt_ffma<1, {RT_FFMA_THREADS}>'
_C5_OPTS = ['--ptxas-options=--register-usage-level=6']
_C5_K: list = []
_c5_prev_rt_kernel = _rt_kernel

def _rt_kernel(name: str, smem: int=0):
    k = _c5_prev_rt_kernel(name, smem)
    if name != _C5_NAME:
        return k
    if not _C5_K:
        assert k is _RT_KERNELS[name], "CRUMB B5: rt_ffma<1> is not the base getter's RT_SRC build"
        _C5_K.append(_farm_ck(RT_SRC, name, nvcc_options=_C5_OPTS))
    return _C5_K[0] if CRUMB_B5 and _CRUMB_AT[0] == ('router', 1) else k
_crumb_prev_kernel_fn = kernel_fn

def kernel_fn(data, state):
    c = data['config']
    prev = _CRUMB_AT[0]
    _CRUMB_AT[0] = (c['layer'], c['m'])
    try:
        return _crumb_prev_kernel_fn(data, state)
    finally:
        _CRUMB_AT[0] = prev
XADJ_ON = 1
_XADJ_OLD = 'const int tg = blockIdx.x % TGN, kp = (blockIdx.x / TGN) % KP, rt = blockIdx.x / (TGN * KP), cid = rt * TGN + tg;'
_XADJ_NEW = 'const int tg = blockIdx.x % TGN, rt = (blockIdx.x / TGN) % 4, kp = blockIdx.x / (TGN * 4), cid = rt * TGN + tg;'
_XADJ_K: list = []

def _xadj_kernel():
    if not _XADJ_K:
        assert RTP4_SRC.count(_XADJ_OLD) == 1, 'XADJ anchor'
        k = _farm_ck(RTP4_SRC.replace(_XADJ_OLD, _XADJ_NEW), _RTP4_NAME, compute_capability='90a')
        k.set_shared_memory_config(_RTP4_SMEM)
        _XADJ_K.append(k)
    return _XADJ_K[0]
_xadj_prev_prepare_fn, _xadj_prev_kernel_fn = (prepare, kernel_fn)

def prepare(weights: Weights):
    state = _xadj_prev_prepare_fn(weights)
    rt = state.get('rt', {})
    if 'img' in rt:
        rt['xadj'] = (torch.zeros(4096, dtype=torch.int32, device=rt['img'].device), torch.zeros(4096, dtype=torch.int32, device=rt['img'].device))
        _xadj_kernel()
        torch.cuda.synchronize()
    return state

def kernel_fn(data: Inputs, state) -> torch.Tensor:
    cfg = data['config']
    x = data['x']
    M = cfg['m']
    rt = state.get('rt', {})
    if not XADJ_ON or not RTN256_T < M <= 2 * RTN256_T or cfg['layer'] != 'router' or ('xadj' not in rt) or (not x.is_contiguous()) or x.data_ptr() % 16:
        return _xadj_prev_kernel_fn(data, state)
    given = data.get('out')
    if given is not None and given.dtype == torch.float32 and (tuple(given.shape) == (M, 256)) and given.is_contiguous() and (given.data_ptr() % 16 == 0):
        out = given
    else:
        out = torch.empty((M, 256), dtype=torch.float32, device=x.device)
    cnt, flag = rt['xadj']
    tgn = (M + RTP4_T - 1) // RTP4_T
    args = [ctypes.c_void_p(rt['img'].data_ptr()), _rt_x_tmap(x, RTP4_T), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()), ctypes.c_void_p(flag.data_ptr()), ctypes.c_int(M), ctypes.c_int(tgn)]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(_xadj_kernel().func, 4 * tgn * RTP4_KP, 1, 1, 192, 1, 1, _RTP4_SMEM, torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel rt_wp4 XADJ: {rc}')
    return out
EPI_ON = 1
EDIT_DECL = ('  __shared__ int erow[32], nesc;\n', '  __shared__ u32 emask[RT * 16];  // EPI: per-row masks of the escape slots (bit i = slot i), from prepare\n')
EDIT_LOAD = ('  const uint2 ev = ldg_e(eblk + ((size_t)blockIdx.x * 32 + lane) * 2);  // after the weights (first measured slower)\n', "  const uint4 ev = ldg_x(eblk + ((size_t)blockIdx.x * 32 + lane) * 4);  // EPI: 4-word entries; word 2 = row lane's mask\n")
EDIT_EROW = ('        erow[lane] = er;\n', '')
EDIT_NESC = ('      if (lane == 0) nesc = ne;\n', '      if (lane < RT * 16) emask[lane] = ev.z;\n')
EDIT_ROWMASK = ("    if (SLOTS)\n      for (int i = 1; i <= nesc; ++i)  // this CTA's escapes, in block order (deterministic)\n        if (erow[i] == R) v += ecs[i][m];\n", "    if (SLOTS)\n      for (u32 mk = emask[R]; mk; mk &= mk - 1u)  // EPI: this row's slots only, in block order (bitwise == the scan)\n        v += ecs[__ffs((int)mk) - 1][m];\n")
_EPI_N = [0]
_EPI_K: dict = {}
_EPI_ROWMASK = (EDIT_DECL, EDIT_LOAD, EDIT_EROW, EDIT_NESC, EDIT_ROWMASK)

def _epi_src(edits) -> str:
    src = C12UU_V68_SRC
    for old, new in edits:
        assert src.count(old) == 1, f'EPI: {old[:60]}'
        src = src.replace(old, new)
    return src
_EPI_SRC = {1: _epi_src(_EPI_ROWMASK)}

def _epi_kernel(form: int, nw: int, rt: int):
    k = _EPI_K.get((form, nw, rt))
    if k is None:
        opts = [f'--maxrregcount={C12UU_M8_RREG}'] if C12UU_M8_RREG else None
        k = _EPI_K[form, nw, rt] = _farm_ck(_EPI_SRC[form], f'c12u<{nw}, {rt}, 4096, 1, true>', nvcc_options=opts)
    return k

def _epi_blocks(blk: torch.Tensor, rt: int) -> torch.Tensor:
    b = blk.to(torch.int64) & 4294967295
    slot = torch.arange(32, dtype=torch.int64, device=b.device)
    live = (slot[None, :] >= 1) & (slot[None, :] <= b[:, 0, 0][:, None])
    row = b[:, :, 0] >> 16
    out = torch.zeros((b.shape[0], 32, 4), dtype=torch.int64, device=b.device)
    out[:, :, :2] = b
    for r in range(16 * rt):
        out[:, r, 2] = ((live & (row == r)).to(torch.int64) << slot).sum(1)
    return _wrap32(out).contiguous()
_epi_prev_c12uu_mm = _c12uu_mm

def _c12uu_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    nw, rt, slots = C12UU_TABLE['unpooler', 1 if M == 1 else 8]
    eb = cu['blk'].get('epi')
    if not (EPI_ON in _EPI_SRC and M > 1 and slots and C12UU_V68 and (eb is not None)):
        return _epi_prev_c12uu_mm(x, cu, out)
    _EPI_N[0] += 1
    _epi_kernel(EPI_ON, nw, rt)(grid=(1024 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=[cu['P']['w'], x, out, eb, M, 1024, cu['P']['b4'] & 4294967295])
_epi_prev_prepare = prepare

def prepare(weights: Weights):
    global EPI_ON
    state = _epi_prev_prepare(weights)
    cu = state.get('c12uu')
    P = state.get('c12', {}).get('unpooler')
    w = state.get('unpooler')
    nw, rt, slots = C12UU_TABLE['unpooler', 8]
    if cu is not None and P is not None and (w is not None) and slots and (rt * 16 <= 32) and (cu['blk'].get(rt) is not None):
        cu['blk']['epi'] = _epi_blocks(cu['blk'][rt], rt)
        was, ok = (EPI_ON, True)
        try:
            for form in _EPI_SRC:
                EPI_ON = form
                ok = ok and _c12uu_verify({'P': P, 'blk': cu['blk']}, w, 8)
        finally:
            EPI_ON = was
        if not ok:
            cu['blk']['epi'] = None
            print('EPI: unpooler M2-8 stays on v68 (failed one-hot proof)', file=__import__('sys').stderr, flush=True)
        torch.cuda.synchronize()
    return state
EPF_ON = 1
_EPF_EDITS = {'epf': ("    float v = SLOTS ? 0.f : ecs[R][m];\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (SLOTS)\n      for (u32 mk = emask[R]; mk; mk &= mk - 1u)  // EPI: this row's slots only, in block order (bitwise == the scan)\n        v += ecs[__ffs((int)mk) - 1][m];\n", "    float v = SLOTS ? 0.f : ecs[R][m];\n    u32 mk = SLOTS ? emask[R] : 0u;  // EPF: the row's first 3 slots, read before the partial chain (their latency hides under it)\n    const int i0 = __ffs((int)mk) - 1;\n    mk &= mk - 1u;\n    const int i1 = __ffs((int)mk) - 1;\n    mk &= mk - 1u;\n    const int i2 = __ffs((int)mk) - 1;\n    mk &= mk - 1u;\n    const float s0 = i0 >= 0 ? ecs[i0][m] : 0.f, s1 = i1 >= 0 ? ecs[i1][m] : 0.f, s2 = i2 >= 0 ? ecs[i2][m] : 0.f;\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (i0 >= 0) v += s0;  // EPF: block order after the partials, as EPI's loop (no + 0.f: it would turn -0 into +0)\n    if (i1 >= 0) v += s1;\n    if (i2 >= 0) v += s2;\n    for (; mk; mk &= mk - 1u) v += ecs[__ffs((int)mk) - 1][m];  // EPF: a row's 4th+ slots (rare), EPI's loop\n")}
_EPF_N = [0]
_EPF_K: dict = {}
_EPF_EXACT = (1,)
_EPF_ALL = (1,)
_EPF_SAME = ()
_EPF_SRC = {(1, True): _EPI_SRC[1]}
for _n in ('epf',):
    assert _EPF_SRC[1, True].count(_EPF_EDITS[_n][0]) == 1, f'EPF {_n}'
    _EPF_SRC[1, True] = _EPF_SRC[1, True].replace(*_EPF_EDITS[_n])

def _epf_kernel():
    k = _EPF_K.get(1)
    if k is None:
        opts = [f'--maxrregcount={C12UU_M8_RREG}'] if C12UU_M8_RREG else None
        k = _EPF_K[1] = _farm_ck(_EPF_SRC[1, True], 'c12u<16, 1, 4096, 1, true>', nvcc_options=opts)
    return k
_epf_prev_c12uu_mm = _c12uu_mm

def _c12uu_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    eb = cu['blk'].get('epi')
    if not (EPF_ON == 1 and M > 1 and (eb is not None) and cu['blk'].get('epf')):
        return _epf_prev_c12uu_mm(x, cu, out)
    _EPF_N[0] += 1
    _epf_kernel()(grid=(64, 1, 1), block=(512, 1, 1), args=[cu['P']['w'], x, out, eb, M, 1024, cu['P']['b4'] & 4294967295])
_epf_prev_prepare = prepare

def prepare(weights: Weights):
    global EPF_ON
    state = _epf_prev_prepare(weights)
    cu = state.get('c12uu')
    P = state.get('c12', {}).get('unpooler')
    w = state.get('unpooler')
    if cu is not None and P is not None and (w is not None) and (cu['blk'].get(1) is not None) and (cu['blk'].get('epi') is not None):
        cu['blk']['epf'] = 1
        was, ok = (EPF_ON, True)
        try:
            EPF_ON = 1
            ok = _c12uu_verify({'P': P, 'blk': cu['blk']}, w, 8)
        finally:
            EPF_ON = was
        if not ok:
            cu['blk']['epf'] = 0
            print("EPF: failed one-hot proof: unpooler M2-8 keeps the parent's path", file=__import__('sys').stderr, flush=True)
        torch.cuda.synchronize()
    return state
EPF2_ON = 2
_EPF2_EDITS = {'esr': ('  __shared__ float ecs[SLOTS ? 32 : RT * 16][9];\n', '  __shared__ float ecs[SLOTS ? 32 : RT * 16][9];\n  __shared__ float esr[3][8][RT * 16];  // EPF2: rank-k correction of row R, token m at esr[k][m][R] (k < 3; ranks from prepare)\n'), 'esr1': ('  __shared__ float ecs[SLOTS ? 32 : RT * 16][9];\n', '  __shared__ float ecs[32][9];  // S1P: slots at every M\n  __shared__ float esr[3][8][RT * 16];  // EPF2: rank-k correction of row R, token m at esr[k][m][R] (k < 3; ranks from prepare)\n'), 'store': ('        for (int m = 0; m < 8; m++) ecs[lane][m] = fmaf(xe[m], wt, -xe[m] * wd);\n', "        if (ev.w < 3u) {  // EPF2: the row's rank-k correction (word 3, prepare) at its fixed slot\n#pragma unroll\n          for (int m = 0; m < 8; m++) esr[ev.w][m][er] = fmaf(xe[m], wt, -xe[m] * wd);\n        } else {  // a row's 4th+ escape (rare): slot lane, read through the row mask\n#pragma unroll\n          for (int m = 0; m < 8; m++) ecs[lane][m] = fmaf(xe[m], wt, -xe[m] * wd);\n        }\n"), 'slots1': ('    if (SLOTS) {\n      if (mine) {\n', '    if (true) {  // S1P: slots at every M (the zeroing / CAS branch below never runs)\n      if (mine) {\n'), 'epi': ("    float v = SLOTS ? 0.f : ecs[R][m];\n    u32 mk = SLOTS ? emask[R] : 0u;  // EPF: the row's first 3 slots, read before the partial chain (their latency hides under it)\n    const int i0 = __ffs((int)mk) - 1;\n    mk &= mk - 1u;\n    const int i1 = __ffs((int)mk) - 1;\n    mk &= mk - 1u;\n    const int i2 = __ffs((int)mk) - 1;\n    mk &= mk - 1u;\n    const float s0 = i0 >= 0 ? ecs[i0][m] : 0.f, s1 = i1 >= 0 ? ecs[i1][m] : 0.f, s2 = i2 >= 0 ? ecs[i2][m] : 0.f;\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (i0 >= 0) v += s0;  // EPF: block order after the partials, as EPI's loop (no + 0.f: it would turn -0 into +0)\n    if (i1 >= 0) v += s1;\n    if (i2 >= 0) v += s2;\n    for (; mk; mk &= mk - 1u) v += ecs[__ffs((int)mk) - 1][m];  // EPF: a row's 4th+ slots (rare), EPI's loop\n", "    u32 mk = emask[R];  // EPF2: the row's first 3 corrections at fixed addresses; the mask gives their count and the 4th+ slots\n    const float s0 = esr[0][m][R], s1 = esr[1][m][R], s2 = esr[2][m][R];\n    const int n = __popc(mk);\n    mk &= mk - 1u;\n    mk &= mk - 1u;\n    mk &= mk - 1u;\n    float v = 0.f;\n    if (!SLOTS) {  // S1P, 1 token: the row's corrections first, in block order (the parent's zeroed ecs[R][m] + CAS-loop adds)\n      if (n > 0) v += s0;\n      if (n > 1) v += s1;\n      if (n > 2) v += s2;\n      for (; mk; mk &= mk - 1u) v += ecs[__ffs((int)mk) - 1][m];\n    }\n#pragma unroll\n    for (int w = 0; w < NW; w++) v += red[w][R][m];\n    if (SLOTS) {  // 2-8 tokens: after the partials, in block order (EPI's order; no + 0.f: it would turn -0 into +0)\n      if (n > 0) v += s0;\n      if (n > 1) v += s1;\n      if (n > 2) v += s2;\n      for (; mk; mk &= mk - 1u) v += ecs[__ffs((int)mk) - 1][m];\n    }\n")}
_EPF2_FORMS = {2: (('esr1', 'store', 'slots1', 'epi'), ('esr', 'store', 'epi'))}
_EPF2_N = [0]
_EPF2_K: dict = {}
_EPF2_EXACT = (2,)
_EPF2_ALL = (2,)
_EPF2_SAME = ()

def _epf2_src(names) -> str:
    src = _EPF_SRC[1, True]
    for n in names:
        old, new = _EPF2_EDITS[n]
        assert src.count(old) == 1, f'EPF2 {n}: {old[:60]}'
        src = src.replace(old, new)
    return src
_EPF2_SRC = {(f, sl): _epf2_src(_EPF2_FORMS[f][int(sl)]) for f in _EPF2_FORMS for sl in (False, True) if _EPF2_FORMS[f][int(sl)]}

def _epf2_kernel(form: int, slots: bool):
    k = _EPF2_K.get((form, slots))
    if k is None:
        opts = [f'--maxrregcount={C12UU_M8_RREG}'] if slots and C12UU_M8_RREG else None
        k = _EPF2_K[form, slots] = _farm_ck(_EPF2_SRC[form, slots], f"c12u<16, 1, 4096, 1, {('true' if slots else 'false')}>", nvcc_options=opts)
    return k

def _epf2_ranks(blk1: torch.Tensor, epi: torch.Tensor) -> torch.Tensor:
    b = blk1.to(torch.int64) & 4294967295
    slot = torch.arange(32, dtype=torch.int64, device=b.device)
    live = (slot[None, :] >= 1) & (slot[None, :] <= b[:, 0, 0][:, None])
    row = b[:, :, 0] >> 16
    before = (row[:, :, None] == row[:, None, :]) & live[:, None, :] & (slot[None, None, :] < slot[None, :, None])
    out = epi.to(torch.int64) & 4294967295
    out[:, :, 3] = before.sum(2) * live
    return _wrap32(out).contiguous()
_epf2_prev_c12uu_mm = _c12uu_mm

def _c12uu_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    eb = cu['blk'].get('epi2')
    if not (EPF2_ON in _EPF2_FORMS and (EPF2_ON, M > 1) in _EPF2_SRC and (eb is not None) and cu['blk'].get('epf2')):
        return _epf2_prev_c12uu_mm(x, cu, out)
    _EPF2_N[0] += 1
    _epf2_kernel(EPF2_ON, M > 1)(grid=(64, 1, 1), block=(512, 1, 1), args=[cu['P']['w'], x, out, eb, M, 1024, cu['P']['b4'] & 4294967295])
_epf2_prev_prepare = prepare

def prepare(weights: Weights):
    global EPF2_ON
    state = _epf2_prev_prepare(weights)
    cu = state.get('c12uu')
    P = state.get('c12', {}).get('unpooler')
    w = state.get('unpooler')
    if cu is not None and P is not None and (w is not None) and (cu['blk'].get(1) is not None) and (cu['blk'].get('epi') is not None) and cu['blk'].get('epf'):
        cu['blk']['epi2'] = _epf2_ranks(cu['blk'][1], cu['blk']['epi'])
        cu['blk']['epf2'] = 1
        was, ok = (EPF2_ON, True)
        try:
            for form in _EPF2_EXACT:
                EPF2_ON = form
                ok = ok and all((_c12uu_verify({'P': P, 'blk': cu['blk']}, w, mc) for mc in (1, 8) if (form, mc > 1) in _EPF2_SRC))
        finally:
            EPF2_ON = was
        if not ok:
            cu['blk']['epf2'] = 0
            print("EPF2: failed one-hot proof: unpooler M1-8 keeps the parent's path", file=__import__('sys').stderr, flush=True)
        torch.cuda.synchronize()
    return state
FX11 = 1
_FX_EDITS = (('__device__ __forceinline__ uint4 lds128(u32 a) {', '__device__ __forceinline__ uint2 lds64(u32 a) {  // FX11: code words 0-1\n  uint2 v;\n  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ u32 lds32(u32 a) {  // FX11: code word 2\n  u32 v;\n  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");\n  return v;\n}\n__device__ __forceinline__ uint4 lds128(u32 a) {'), ('WB = RT * NW * 1536,', 'WB = RT * NW * 1408,'), ('  __shared__ float ecs[ROWS][9];\n', "  __shared__ float ecs[ROWS][9];\n  __shared__ float ecs2[ROWS][9];  // FX11: the escapes' x * true, added last\n"), ('  u32 ae0 = 0, ar0 = 0;\n', '  u32 ae0 = 0, ar0 = 0, ae1 = 0;\n'), ('"r"(smem_u32(&ebar)), "r"(C12_EBW * 4) : "memory");', '"r"(smem_u32(&ebar)), "r"(FX_EBB) : "memory");'), ('bulk_g2s(sb + S * SB, eblk + (size_t)blockIdx.x * C12_EBW, C12_EBW * 4, smem_u32(&ebar));', 'bulk_g2s(sb + S * SB, eblk + (size_t)blockIdx.x * (FX_EBB / 4), FX_EBB, smem_u32(&ebar));'), ('Wp + ((size_t)j * nts + T0) * (NW * 96), WB, fb);', 'Wp + ((size_t)j * nts + T0) * (NW * 88), WB, fb);'), ('    const int* eb = reinterpret_cast<const int*>(smem + (sb - smem_u32(smem)) + S * SB);\n    const int ne = eb[0];\n    for (int e = lane; e < ne; e += 32) {\n      const int qx = eb[4 + 2 * e], qy = eb[5 + 2 * e];\n      const int r = qx >> 16, k = qx & 0xffff;\n      const float wt = bf2f((u32)qy >> 16), wd = bf2f((u32)qy & 0xffffu);\n      float xv[8];\n#pragma unroll\n      for (int m = 0; m < 8; m++) xv[m] = m < M ? bf2f(X[(size_t)m * K + k]) : 0.f;\n#pragma unroll\n      for (int m = 0; m < 8; m++)\n        if (m < M) atomicAdd(&ecs[r][m], fmaf(xv[m], wt, -xv[m] * wd));\n    }\n', '    static_assert(RT == 1, "FX11: one 16-row tile per CTA");\n    // FX11 block: 16-B header (records, gap offset), 32 lane words (first record << 16 | count), u16 true values, u8 gaps\n    const unsigned char* eb = smem + (sb - smem_u32(smem)) + S * SB;\n#if FX_XMODE == 2\n    {  // FX11-W: this warp copies x row 0 into its own smem (16 B per lane per step), then every lookup is an LDS\n      const u32 xsa = sb + S * SB + FX_EBB;\n      for (int i = lane; i < (K >> 3); i += 32) {\n        const uint4 v = __ldg(reinterpret_cast<const uint4*>(X) + i);\n        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(xsa + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n      }\n      __syncwarp();\n    }\n    const u16* xs = reinterpret_cast<const u16*>(eb + FX_EBB);\n#define FX_X(c) bf2f(xs[c])\n#else\n#define FX_X(c) bf2f(X[c])\n#endif\n    const u32 mt = reinterpret_cast<const u32*>(eb + 16)[lane];\n    const int ne = FX_NOESC ? 0 : (int)(mt & 0xffffu);\n    const u16* ev = reinterpret_cast<const u16*>(eb + 144) + (mt >> 16);\n    const unsigned char* eg = eb + reinterpret_cast<const u32*>(eb)[1] + (mt >> 16);\n    const u32 bh = (b4 & 0xffu) << 8;  // an escape decodes as sign 0, pair index 0: bh | its low byte\n    int col = (lane >> 4) * (K >> 1) - 1;\n    float ap = 0.f, an = 0.f;  // x * true and -(x * decoded): one exact product per record each\n#if FX_XMODE == 1\n    for (int e0 = 0; e0 < ne; e0 += 16) {  // FX11-G: 16 records\' columns first, then their 16 x loads in flight together\n      int cc[16];\n      u32 vv[16];\n      float xv[16];\n#pragma unroll\n      for (int i = 0; i < 16; i++) {\n        const bool in = e0 + i < ne;\n        vv[i] = in ? ev[e0 + i] : 0u;\n        col += in ? eg[e0 + i] + 1 : 0;\n        cc[i] = col;\n      }\n#pragma unroll\n      for (int i = 0; i < 16; i++) xv[i] = FX_X(cc[i]) * (e0 + i < ne ? 1.f : 0.f);  // past ne: x 0, an exact zero term\n#pragma unroll\n      for (int i = 0; i < 16; i++) {\n        ap = fmaf(xv[i], bf2f(vv[i]), ap);\n        an = fmaf(-xv[i], bf2f(bh | (vv[i] & 0xffu)), an);\n      }\n    }\n#else\n#pragma unroll 4\n    for (int e = 0; e < ne; e++) {\n      const u32 v = ev[e];\n      col += eg[e] + 1;\n      const float xv = FX_X(col);  // M == 1\n      ap = fmaf(xv, bf2f(v), ap);\n      an = fmaf(-xv, bf2f(bh | (v & 0xffu)), an);\n    }\n#endif\n#undef FX_X\n    ap += __shfl_xor_sync(0xffffffffu, ap, 16);  // the row\'s other K half\n    an += __shfl_xor_sync(0xffffffffu, an, 16);\n    if (lane < 16) {\n      ecs[lane][0] = an;\n      ecs2[lane][0] = ap;\n    }\n'), ('      ae0 = smem_u32(&ecs[R0][m0]);\n', '      ae0 = smem_u32(&ecs[R0][m0]);\n      ae1 = smem_u32(&ecs2[R0][m0]);\n'), ('        const u32 wsm = stg + tt * NW * 1536 + warp * 1536 + lane * 16;\n        const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);\n        u32 R[4][4];\n#pragma unroll\n        for (int s = 0; s < 4; s++) {\n          const u32 cw = pick(wc, s);\n          const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;\n', '        const u32 wsm = stg + tt * NW * 1408 + warp * 1408;  // FX11: low bytes A, low bytes B, code words 0-1, code word 2\n        const uint4 wa = lds128(wsm + lane * 16), wb = lds128(wsm + 512 + lane * 16);\n        const uint2 wq = lds64(wsm + 1024 + lane * 8);\n        const u32 w2 = lds32(wsm + 1280 + lane * 4);\n        u32 R[4][4];\n#pragma unroll\n        for (int s = 0; s < 4; s++) {\n          const u32 cw = s == 0 ? wq.x : s == 1 ? wq.y : w2;\n          const u32 hl = s < 3 ? (cw & 0x83838383u) + b4 : ((wq.x >> 2) & 0x03030303u) + ((w2 << 5) & 0x80808080u) + b4;\n          const u32 hh = s < 3 ? (__funnelshift_l(cw, cw, 3) & 0x83838383u) + b4\n                               : ((wq.y >> 2) & 0x03030303u) + ((w2 << 4) & 0x80808080u) + b4;\n'), ('      for (int w = 0; w < NW; w++) v += lds_f32(ar0 + w * (ROWS * 9 * 4));\n      *o0 = f2bf(v);\n', '      for (int w = 0; w < NW; w++) v += lds_f32(ar0 + w * (ROWS * 9 * 4));\n      v += lds_f32(ae1);  // FX11\n      *o0 = f2bf(v);\n'))
_FX_K: dict = {}
_FX_N = [0]
_FX_S, _FX_XS, _FX_W, _FX_XR = (4, 8 * 1040, 11264, 2 * 8192)
_FX_KEYS = {1: (0, 0), 2: (1, 0), 5: (0, 1), 6: (0, 2)}
_FX_PROVE = ((0, 0), (0, 1), (0, 2))

def _fx_key(key) -> tuple[int, int]:
    return (int(key), 0) if isinstance(key, bool) else tuple(key)

def _fx_src(ebb: int, key) -> str:
    noesc, xmode = _fx_key(key)
    s = _spr_c12epi_src(True)
    for old, new in _FX_EDITS:
        assert s.count(old) == 1, ('FX11 anchor', old[:60])
        s = s.replace(old, new)
    return f'#define FX_EBB {int(ebb)}\n#define FX_NOESC {noesc}\n#define FX_XMODE {xmode}\n' + s

def _fx_smem(ebb: int, key=False) -> int:
    return _FX_S * (_FX_W + _FX_XS) + ebb + (_FX_XR if _fx_key(key)[1] == 2 else 0)

def _fx_kernel(ebb: int, key):
    key = _fx_key(key)
    k = _FX_K.get((ebb, key))
    if k is None:
        k = _farm_ck(_fx_src(ebb, key), 'c12_mm<8,1,4,false>', nvcc_options=['--ptxas-options=--minnctapersm=2'])
        k.set_shared_memory_config(max(_fx_smem(ebb, key), 48 * 1024))
        _FX_K[ebb, key] = k
    return k

def _fx_pack(w: torch.Tensor) -> dict:
    N, K = w.shape
    if N % 16 or K % 512:
        raise RuntimeError('FX11: shape')
    NT, NQ, H = (N // 16, K // 64, K // 2)
    m32 = 4294967295
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 65535
    e7 = bits >> 8 & 127
    base = int(torch.bincount(e7.flatten(), minlength=128).unfold(0, 4, 1).sum(1).argmax())
    ok = (e7 >= base) & (e7 <= base + 3)
    idx, sg, lb = (torch.where(ok, e7 - base, 0), torch.where(ok, bits >> 15, 0), bits & 255)
    L, I, S = (_c12_lay(v, NT, NQ).reshape(NT, NQ, 32, 4, 8) for v in (lb, idx, sg))
    lba = sum((L[..., c] << 8 * c for c in range(4)))
    lbb = sum((L[..., 4 + c] << 8 * c for c in range(4)))
    cw = [sum(((I[..., s, c] | S[..., s, c] << 7 | S[..., s, 4 + c] << 4 | I[..., s, 4 + (c + 1) % 4] << 5) << 8 * c for c in range(4))) for s in range(3)]
    cw[0] = cw[0] | sum((I[..., 3, c] << 8 * c + 2 for c in range(4)))
    cw[1] = cw[1] | sum((I[..., 3, 4 + c] << 8 * c + 2 for c in range(4)))
    cw[2] = cw[2] | sum(((S[..., 3, c] << 2 | S[..., 3, 4 + c] << 3) << 8 * c for c in range(4)))
    planes = torch.cat([lba.reshape(NT, NQ, 128), lbb.reshape(NT, NQ, 128), torch.stack(cw[:2], -1).reshape(NT, NQ, 64), cw[2].reshape(NT, NQ, 32)], -1)
    a4, b4w = (planes[..., :128].reshape(NT, NQ, 32, 4), planes[..., 128:256].reshape(NT, NQ, 32, 4))
    w01 = planes[..., 256:320].reshape(NT, NQ, 32, 2)
    w0, w1, w2 = (w01[..., 0], w01[..., 1], planes[..., 320:352])
    B4 = base * 16843009
    rot3 = lambda v: (v << 3 | v >> 29) & m32
    slots = []
    for s in range(4):
        if s < 3:
            c_ = (w0, w1, w2)[s]
            hl, hh = ((c_ & 2206434179) + B4 & m32, (rot3(c_) & 2206434179) + B4 & m32)
        else:
            hl = (w0 >> 2 & 50529027) + (w2 << 5 & m32 & 2155905152) + B4 & m32
            hh = (w1 >> 2 & 50529027) + (w2 << 4 & m32 & 2155905152) + B4 & m32
        a_, b_ = (a4[..., s], b4w[..., s])
        slots.append(torch.stack([(hl >> 8 * c & 255) << 8 | a_ >> 8 * c & 255 for c in range(4)] + [(hh >> 8 * c & 255) << 8 | b_ >> 8 * c & 255 for c in range(4)], -1))
    dec = _c12_unlay(torch.stack(slots, -2).reshape(NT, NQ, 8, 4, 4, 8), NT, NQ)
    if not torch.equal(dec, torch.where(ok, bits, base << 8 | lb)):
        raise RuntimeError('FX11: the planes do not decode as designed')
    en, ek = (~ok).nonzero(as_tuple=True)
    n = int(en.numel())
    hk = (ek >= H).long()
    g = en // 16 * 32 + hk * 16 + en % 16
    cl = ek - hk * H
    order = torch.argsort(g * K + cl)
    g, cl, val = (g[order], cl[order], bits[en, ek][order])
    first = torch.ones(n, dtype=torch.bool, device=w.device)
    first[1:] = g[1:] != g[:-1]
    prev = torch.cat([cl.new_full((1,), -1), cl[:-1]])
    prev = torch.where(first, -1, prev)
    d = cl - prev
    nsk = (d - 1) // 256
    cnt = nsk + 1
    rep = torch.repeat_interleave(torch.arange(n, device=w.device), cnt)
    j = torch.arange(int(rep.numel()), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[rep]
    real = j == nsk[rep]
    gap = torch.where(real, d[rep] - 1 - 256 * nsk[rep], 255)
    rv = torch.where(real, val[rep], base << 8)
    rg = g[rep]
    nrec = int(rep.numel())
    per = torch.bincount(rg, minlength=NT * 32).view(NT, 32)
    if int(per.max()) > 65535:
        raise RuntimeError('FX11: lane record count')
    tot = per.sum(1)
    lstart = torch.cumsum(per, 1) - per
    goff = 144 + (2 * tot + 15) // 16 * 16
    size = (goff + tot + 15) // 16 * 16
    ebb = int(size.max())
    if int(tot.max()) > 65535 or ebb > 32768:
        raise RuntimeError('FX11: escape block size')
    blk = torch.zeros((NT, ebb), dtype=torch.int64, device=w.device)
    for i in range(4):
        blk[:, i] = tot >> 8 * i & 255
        blk[:, 4 + i] = goff >> 8 * i & 255
    mt = lstart << 16 | per
    for i in range(4):
        blk[:, 16 + 4 * torch.arange(32, device=w.device) + i] = mt >> 8 * i & 255
    ct = rg // 32
    loc = torch.arange(nrec, device=w.device) - (torch.cumsum(tot, 0) - tot)[ct]
    blk[ct, 144 + 2 * loc] = rv & 255
    blk[ct, 145 + 2 * loc] = rv >> 8
    blk[ct, goff[ct] + loc] = gap
    hb = blk.to(torch.uint8)
    word = lambda o: sum((hb[:, o + i].to(torch.int64) << 8 * i for i in range(4)))
    t_, go_ = (word(0), word(4))
    if not (torch.equal(t_, tot) and torch.equal(go_, goff)):
        raise RuntimeError('FX11: block header')
    mts = torch.stack([word(16 + 4 * ln) for ln in range(32)], 1)
    rst, rcn = (mts >> 16, mts & 65535)
    lane_of = rg % 32
    li = loc - rst[ct, lane_of]
    if not (bool((li >= 0).all()) and bool((li < rcn[ct, lane_of]).all())):
        raise RuntimeError('FX11: lane words')
    v_k = hb[ct, 144 + 2 * loc].to(torch.int64) | hb[ct, 145 + 2 * loc].to(torch.int64) << 8
    g_k = hb[ct, go_[ct] + loc].to(torch.int64)
    lane_first = torch.ones(nrec, dtype=torch.bool, device=w.device)
    lane_first[1:] = rg[1:] != rg[:-1]
    steps = g_k + 1
    cs = torch.cumsum(steps, 0)
    run0 = torch.cummax(torch.where(lane_first, torch.arange(nrec, device=w.device), 0), 0).values
    colk = lane_of // 16 * H - 1 + cs - (cs - steps)[run0]
    rows = ct * 16 + lane_of % 16
    if bool((colk >= (lane_of // 16 + 1) * H).any()):
        raise RuntimeError('FX11: a record column leaves its K half')
    want_dec = base << 8 | v_k & 255
    fix = v_k != want_dec
    if not torch.equal(dec[rows[fix], colk[fix]], want_dec[fix]):
        raise RuntimeError("FX11: a record's decoded value differs from the stream's")
    if int(fix.sum()) != n:
        raise RuntimeError('FX11: record count')
    out = dec.clone()
    out[rows[fix], colk[fix]] = v_k[fix]
    if not torch.equal(out, bits):
        raise RuntimeError('FX11: packed weights do not decode to the original bits')
    sm = _wrap32(planes.view(NT, NQ // 8, 8, 352).permute(1, 0, 2, 3).contiguous().view(-1)).contiguous()
    eb = _wrap32((blk[:, 0::4] | blk[:, 1::4] << 8 | blk[:, 2::4] << 16 | blk[:, 3::4] << 24).view(-1)).contiguous()
    rate = (NT * NQ * 1408 + NT * ebb) * 8 / (N * K)
    print(f'FX11: pack {N}x{K} base {base}, {n} escapes ({n / (N * K):.4%}), {nrec} records ({nrec - n} skips), block {ebb} B per CTA, {rate:.4f} bits per weight', file=__import__('sys').stderr, flush=True)
    return {'fx11_w': sm, 'fx11_eb': eb, 'fx11_ebb': ebb, 'fx11_b4': base * 16843009, 'fx11_nesc': n, 'fx11_rate': rate}

def _fx_launch(x: torch.Tensor, P: dict, n: int, out: torch.Tensor, key) -> None:
    kern = _fx_kernel(P['fx11_ebb'], key)
    K = x.shape[1]
    assert _fx_key(key)[1] != 2 or 2 * K == _FX_XR, 'FX11-W: the smem x row is sized for K 8192'
    args = [ctypes.c_void_p(P['fx11_w'].data_ptr()), ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(P['fx11_eb'].data_ptr()), ctypes.c_int(P['N'] // 16), ctypes.c_int(1), ctypes.c_int(n), ctypes.c_int(K), ctypes.c_uint(P['fx11_b4'] & 4294967295), ctypes.c_void_p(out.data_ptr()), _C12_NO_TMAP]
    arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func, n // 16, 1, 1, 10 * 32, 1, 1, _fx_smem(P['fx11_ebb'], key), torch.cuda.current_stream()._as_parameter_, arr, None)
    if rc != 0:
        raise RuntimeError(f'cuLaunchKernel FX11: {rc}')
_fx_prev_c12_mm = _c12_mm

def _c12_mm(x: torch.Tensor, P: dict, n: int, cfg: tuple[int, int, int], out: torch.Tensor, xt: bool=False) -> None:
    if FX11 in _FX_KEYS and _SPR_F1 and (x.shape[0] == 1) and (tuple(cfg) == (8, 1, 4)) and (P.get('fx11_w') is not None) and (P['N'] == n == 4096):
        _FX_N[0] += 1
        return _fx_launch(x, P, n, out, _FX_KEYS[FX11])
    return _fx_prev_c12_mm(x, P, n, cfg, out, xt)

def _fx_prove(P: dict, w: torch.Tensor, key=False) -> None:
    N, K = w.shape
    x = torch.zeros((1, K), dtype=torch.bfloat16, device=w.device)
    out = torch.empty((1, N), dtype=torch.bfloat16, device=w.device)
    want = w.view(torch.int16).T.contiguous()
    bad = torch.zeros((), dtype=torch.int64, device=w.device)
    for k in range(K):
        x.zero_()
        x[0, k] = 1.0
        _fx_launch(x, P, N, out, key)
        bad += (out.view(torch.int16)[0] != want[k]).sum()
    torch.cuda.synchronize()
    if int(bad):
        raise RuntimeError(f'FX11: the kernel {_fx_key(key)} missed {int(bad)} weights on one-hot inputs')
_fx_prev_prepare = prepare

def prepare(weights: Weights):
    state = _fx_prev_prepare(weights)
    P = state.get('c12', {}).get('pooler')
    w = state.get('pooler')
    if P is not None and w is not None and (w.dtype == torch.bfloat16) and (tuple(w.shape) == (4096, 8192)) and (P.get('N') == 4096):
        try:
            P.update(_fx_pack(w))
            for key in _FX_PROVE:
                _fx_prove(P, w, key)
            for key in _FX_KEYS.values():
                _fx_kernel(P['fx11_ebb'], key)
        except RuntimeError as e:
            for k in [k for k in P if isinstance(k, str) and k.startswith('fx11_')]:
                del P[k]
            print(f"FX11: {e}; pooler M1 keeps the bank's path", file=__import__('sys').stderr, flush=True)
        torch.cuda.synchronize()
    return state
FX11 = 6
_FX_KEYS = {6: (0, 2)}
_FX_PROVE = ((0, 2),)
O2B = 1
_O2B_KERNELS: dict = {}
_O2B_N = [0]
C12UB_SRC = C12UER_SRC
for _a, _b in (('  constexpr int NQ = K / 64, CPW = NQ / NW;\n', '  constexpr int NQ = K / 64, CPW = NQ / NW, CPW1 = (CPW + 1) / 2;  // O2B: chunks [0, CPW1) at entry, the rest after batch 1\n'), ('  for (int c = 0; c < CPW; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt)\n#pragma unroll\n      for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane);\n', '  for (int c = 0; c < CPW1; ++c)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt)\n#pragma unroll\n      for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane);\n'), ('  u32 pk0 = 0xffffffffu, pv0 = 0u, pk1 = 0xffffffffu, pv1 = 0u;', '  u32 dep1 = 0u;  // O2B: a runtime zero that depends on batch 1 only (chunk < CPW1 W planes + every x load)\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) {\n    dep1 ^= xv[c][0].x ^ xv[c][1].x;\n#pragma unroll\n    for (int tt = 0; tt < (c < CPW1 ? RT : 0); ++tt) dep1 ^= wv[c][tt][0].x ^ wv[c][tt][1].x ^ wv[c][tt][2].x;\n  }\n  dep1 &= (u32)M >> 24;\n#pragma unroll\n  for (int c = CPW1; c < CPW; ++c)  // O2B batch 2: issued once batch 1 has landed (address + dep1)\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt)\n#pragma unroll\n      for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane + dep1);\n  u32 pk0 = 0xffffffffu, pv0 = 0u, pk1 = 0xffffffffu, pv1 = 0u;'), ('  u32 dep = 0u;  // a runtime zero that depends on every weight / x load: ptxas keeps them all at entry (as up_mma)\n#pragma unroll\n  for (int c = 0; c < CPW; ++c) {\n    dep ^= xv[c][0].x ^ xv[c][1].x;\n#pragma unroll\n    for (int tt = 0; tt < RT; ++tt) dep ^= wv[c][tt][0].x ^ wv[c][tt][1].x ^ wv[c][tt][2].x;\n  }\n  dep &= (u32)M >> 24;\n', "  const u32 dep = dep1;  // O2B: chunk 0's decode waits for batch 1 only; chunk 1's waits for its own planes\n")):
    assert C12UB_SRC.count(_a) == 1, _a[:70]
    C12UB_SRC = C12UB_SRC.replace(_a, _b)

def _o2b_kernel(nw: int, rt: int, slots: int):
    k = _O2B_KERNELS.get((nw, rt, slots))
    if k is None:
        minb = -(-(8192 // (16 * rt)) // 132)
        k = _O2B_KERNELS[nw, rt, slots] = _farm_ck(C12UB_SRC, f"c12u<{nw}, {rt}, 1024, {minb}, {('true' if slots else 'false')}>", nvcc_options=['--maxrregcount=102'] if (nw, rt, slots) == (8, 1, 0) else None)
    return k
_o2b_prev_mm = _c12u_mm

def _c12u_mm(x: torch.Tensor, cu: dict, out: torch.Tensor) -> None:
    M = x.shape[0]
    nw, rt, slots = C12U_TABLE['o', 1 if M == 1 else 8]
    if O2B and C12UER_ON and cu.get('er', {}).get((nw, rt, slots)) and cu.get('o2b', {}).get((nw, rt, slots)):
        _o2b_kernel(nw, rt, slots)(grid=(8192 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=[cu['P']['w'], x, out, cu['blk'][rt], M, 8192, cu['P']['b4'] & 4294967295])
        _O2B_N[0] += 1
    else:
        _o2b_prev_mm(x, cu, out)
_o2b_prev_prepare = prepare

def prepare(weights: Weights):
    state = _o2b_prev_prepare(weights)
    cu = state.get('c12u')
    if cu is not None:
        cu['o2b'] = {}
        for mc, cfg in C12U_TABLE.items():
            if mc[0] != 'o' or not cu.get('er', {}).get(cfg):
                continue
            nw, rt, slots = cfg
            dev = cu['P']['w'].device
            gen = torch.Generator(device=dev).manual_seed(4100 + mc[1])
            ok = True
            for _ in range(2):
                x = torch.randn((mc[1], 1024), generator=gen, device=dev).to(torch.bfloat16)
                a = torch.empty((mc[1], 8192), dtype=torch.bfloat16, device=dev)
                b = torch.empty_like(a)
                args = [cu['P']['w'], x, None, cu['blk'][rt], mc[1], 8192, cu['P']['b4'] & 4294967295]
                _c12uer_kernel(nw, rt, slots)(grid=(8192 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=args[:2] + [a] + args[3:])
                _o2b_kernel(nw, rt, slots)(grid=(8192 // (16 * rt), 1, 1), block=(nw * 32, 1, 1), args=args[:2] + [b] + args[3:])
                torch.cuda.synchronize()
                ok = ok and torch.equal(a.view(torch.int16), b.view(torch.int16))
            cu['o2b'][cfg] = bool(ok)
            if not ok:
                print(f'O2B: {mc} stays on C12UER (bitwise proof failed)', file=__import__('sys').stderr, flush=True)
    return state


# ------------------------------------------------------------------------------------------------------------------------
# HYB block: team keell0renz's factories (Apache-2.0 / MIT, see the notices at the top of this file), called per cell.
# ------------------------------------------------------------------------------------------------------------------------
# _make_chenwainuo: attribution lines from the original factory, verbatim:
#   Based on github.com/chenwainuo/okc muse_bf16_proj/submission.py @ 3d418e1 (Apache-2.0). Copied for the OKC starting point.
#   16-B cp.async of the slice issued up front in NSTG commit groups (or a ring of NBUF 64-k slots when NBUF < NSTG),
#   (rsk BN 64 x KR 256, one wait), kept as the in-run reference. pw23 (rsk2): the K slice in NSTG commit groups issued up
def _make_chenwainuo():
    from typing import TypedDict
    import math
    import statistics
    import time
    import torch
    _T0 = time.time()
    from torch.utils.cpp_extension import load_inline

    def _NC(layer, m):
        return not _PRUNE or _TABLE.get('%s:%d' % (layer, m), _DEFAULT) == 'chenwainuo'

    def _NCR(layer, ms):
        return any((_NC(layer, m_) for m_ in ms))

    class Weights(TypedDict):
        qkv_gate: torch.Tensor
        o: torch.Tensor
        pooler: torch.Tensor
        unpooler: torch.Tensor
        router: torch.Tensor

    class Config(TypedDict):
        m: int
        n: int
        k: int
        layer: str

    class Inputs(TypedDict):
        x: torch.Tensor
        config: Config
    CUDA = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#ifndef WPC\n#define WPC 16\n#endif\n#ifndef V7\n#define V7 0\n#endif\n#ifndef RSN\n#define RSN 2\n#endif\n#ifndef CUN\n#define CUN 2\n#endif\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n#define TMA 1\n#else\n#define TMA 0\n#endif\n\n__device__ __forceinline__ void mma(float* c, const uint4& a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ uint4 lds(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }\n__device__ __forceinline__ void mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(b), "r"(n)); }\n__device__ __forceinline__ void mbwait(uint32_t b, uint32_t ph) {\n#if TMA\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n#else\n  asm volatile("{\\n.reg .pred p;\\nW: mbarrier.test_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra W;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n#endif\n}\n__device__ __forceinline__ void cp16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(s), "l"(g)); }\n\nstruct Q {\n  const uint8_t* A; const uint8_t* A2; const __nv_bfloat16* x; void* out; float* ws; int* cnt;\n  int M, N, K, MT, KC, TB, f32;\n};\n\n__device__ __forceinline__ void put(const Q& q, int tok, int row, float v) {\n  if (q.f32) ((float*)q.out)[(size_t)tok * q.N + row] = v; else ((__nv_bfloat16*)q.out)[(size_t)tok * q.N + row] = __float2bfloat16(v);\n}\n\n// Each warp streams an equal contiguous range of (tile, unit) work through its own RS-deep TMA ring; a unit is CU\n// consecutive 64-wide K chunks (2 KB of A fragments each; the router\'s lo half rides along). Partial tiles are\n// summed with fp32 red.add into ws; a PDL-launched finalize kernel converts ws to the output and clears it.\ntemplate <int NT, bool HL, int RS, int CU>\n__global__ void __launch_bounds__(WPC * 32, 1) skinny(Q q) {\n  constexpr int SB = (HL ? 2 : 1) * CU * 2048;\n  constexpr int CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);\n  extern __shared__ __align__(128) uint8_t smem[];\n  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const int W = gridDim.x * WPC, gw = blockIdx.x * WPC + wid;\n  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + wid * RS * SB;\n  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(smem) + WPC * RS * SB + wid * RS * 8;\n#if TMA\n  if (lane < RS) mbinit(bars + lane * 8, 1);\n  asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");  // let the finalize kernel get scheduled early\n#else\n  if (lane < RS) mbinit(bars + lane * 8, 32);\n#endif\n  __syncwarp();\n  const int KU = q.KC / CU;\n  const long long U = (long long)q.TB * q.MT * KU;\n  const long long L0 = U * gw / W, Le = U * (gw + 1) / W;\n  if (L0 >= Le) return;\n  long long pu = L0;\n  auto issue = [&](int slot) {\n    if (pu < Le) {\n      const long long tile = pu / KU; const int cu = (int)(pu - tile * KU), mt = (int)(tile % q.MT);\n      const size_t off = ((size_t)mt * q.KC + cu * CU) * 2048;\n      const uint32_t d = ring + slot * SB, bar = bars + slot * 8;\n#if TMA\n      if (lane == 0) {\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "n"(SB) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(d), "l"(q.A + off), "n"(CU * 2048), "r"(bar) : "memory");\n        if (HL) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(d + CU * 2048), "l"(q.A2 + off), "n"(CU * 2048), "r"(bar) : "memory");\n      }\n#else\n#pragma unroll\n      for (int k = 0; k < 4 * CU; k++) cp16(d + k * 512 + lane * 16, q.A + off + k * 512 + lane * 16);\n      if (HL) {\n#pragma unroll\n        for (int k = 0; k < 4 * CU; k++) cp16(d + CU * 2048 + k * 512 + lane * 16, q.A2 + off + k * 512 + lane * 16);\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" :: "r"(bar) : "memory");\n#endif\n    } else {\n#if !TMA\n      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(bars + slot * 8) : "memory");\n#endif\n    }\n    pu++;\n  };\n#pragma unroll\n  for (int i = 0; i < RS - 1; i++) issue(i);\n  uint4 b0[NT][2], b1[NT][2];\n  auto ldb = [&](long long cg, uint4 (&b)[NT][2]) {  // cg: global chunk index tile * KC + c\n    const long long tile = cg / q.KC; const int c = (int)(cg - tile * q.KC), tb = (int)(tile / q.MT);\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const int tok = min(tb * 32 + n * 8 + g, q.M - 1);\n      const uint4* xr = (const uint4*)(q.x + (size_t)tok * q.K) + t * 2 + c * 8;\n      b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);\n    }\n  };\n  const long long CE = Le * CU;  // chunk range end\n  ldb(L0 * CU, b0);\n  float acc[NT][CH][4];\n  int qn = 0;\n  long long u = L0;\n  while (u < Le) {\n    const long long tile = u / KU; const int u0 = (int)(u - tile * KU);\n    const int u1 = (int)min((long long)KU, u0 + (Le - u));\n#pragma unroll\n    for (int n = 0; n < NT; n++)\n#pragma unroll\n      for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;\n    for (int uu = u0; uu < u1; uu++, u++, qn++) {\n      const int slot = qn % RS;\n      mbwait(bars + slot * 8, (qn / RS) & 1);\n      __syncwarp();\n      issue((qn + RS - 1) % RS);\n#pragma unroll\n      for (int i = 0; i < CU; i++) {\n        const long long cg = u * CU + i;\n        if (cg + 1 < CE) ldb(cg + 1, b1);\n        const uint32_t sa = ring + slot * SB + i * 2048 + lane * 16;\n#pragma unroll\n        for (int j = 0; j < 4; j++) {\n          const uint4 a = lds(sa + j * 512);\n          uint4 h; if (HL) h = lds(sa + CU * 2048 + j * 512);\n#pragma unroll\n          for (int n = 0; n < NT; n++) {\n            const uint32_t* bb = (const uint32_t*)&b0[n][j >> 1];\n            mma(acc[n][j % CH], a, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n            if (HL) mma(acc[n][(j + 1) % CH], h, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n          }\n        }\n#pragma unroll\n        for (int n = 0; n < NT; n++) { b0[n][0] = b1[n][0]; b0[n][1] = b1[n][1]; }\n      }\n    }\n    const int tb = (int)(tile / q.MT), mt = (int)(tile - (long long)tb * q.MT), row0 = mt * 16 + g, mrem = min(32, q.M - tb * 32);\n    float* w = q.ws + (size_t)tb * 32 * q.N;\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      float f[4];\n#pragma unroll\n      for (int i2 = 0; i2 < 4; i2++) { f[i2] = 0.f;\n#pragma unroll\n        for (int h = 0; h < CH; h++) f[i2] += acc[n][h][i2]; }\n      const int tk = n * 8 + 2 * t;\n      if (tk < mrem) { atomicAdd(w + (size_t)tk * q.N + row0, f[0]); atomicAdd(w + (size_t)tk * q.N + row0 + 8, f[2]); }\n      if (tk + 1 < mrem) { atomicAdd(w + (size_t)(tk + 1) * q.N + row0, f[1]); atomicAdd(w + (size_t)(tk + 1) * q.N + row0 + 8, f[3]); }\n    }\n#if V7\n    {  // the last warp to add into this tile writes it out and clears ws (no finalize kernel)\n      auto wof = [&](long long uu) { return (int)(((uu + 1) * W - 1) / U); };  // warp streaming unit uu\n      const long long t0u = tile * KU, t1u = t0u + KU - 1;\n      const int nc = wof(t1u) - wof(t0u) + 1;\n      __syncwarp();\n      int last = 0;\n      if (lane == 0) { int v; asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(v) : "l"(q.cnt + tile) : "memory"); last = v == nc - 1; }\n      last = __shfl_sync(0xffffffffu, last, 0);\n      if (last) {\n        for (int e = lane; e < 16 * mrem; e += 32) {\n          const int tok = e >> 4, row = mt * 16 + (e & 15);\n          if (row < q.N) { float* wp = w + (size_t)tok * q.N + row; put(q, tb * 32 + tok, row, __ldcg(wp)); *wp = 0.f; }\n        }\n        if (lane == 0) q.cnt[tile] = 0;\n      }\n    }\n#endif\n  }\n}\n\n// ws (fp32 sums, [M][N]) -> out; ws cleared for the next call. Launched as a programmatic dependent.\n__global__ void __launch_bounds__(256) fin(Q q) {\n#if TMA\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#endif\n  const int n4 = q.M * q.N / 4;\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {\n    float4* p = (float4*)q.ws + i;\n    const float4 v = __ldcg(p);\n    *p = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (q.f32) ((float4*)q.out)[i] = v;\n    else { __nv_bfloat162 o[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)}; ((uint2*)q.out)[i] = *(uint2*)o; }\n  }\n}\n\nstatic int g_grid = 0;\ntemplate <int NT, bool HL> static void go(const Q& q, cudaStream_t st) {\n  constexpr int RS = HL ? 3 : RSN, CU = HL ? 1 : CUN;\n  const size_t sm = (size_t)WPC * RS * (HL ? 2 : 1) * CU * 2048 + WPC * RS * 8;\n  static bool once = false;\n  if (!once) { cudaFuncSetAttribute(skinny<NT, HL, RS, CU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); once = true; }\n  skinny<NT, HL, RS, CU><<<g_grid, WPC * 32, sm, st>>>(q);\n}\nvoid run(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {\n  if (!g_grid) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_grid, cudaDevAttrMultiProcessorCount, dev); }\n  Q q;\n  q.A = (const uint8_t*)A.data_ptr(); q.A2 = A2.numel() ? (const uint8_t*)A2.data_ptr() : nullptr;\n  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();\n  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)((N + 15) / 16); q.KC = q.K / 64; q.TB = (q.M + 31) / 32;\n  q.f32 = out.scalar_type() == torch::kFloat32;\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int nt = q.M >= 32 ? 4 : (q.M + 7) / 8;\n  if (q.A2) { if (nt <= 1) go<1, true>(q, st); else if (nt <= 2) go<2, true>(q, st); else go<4, true>(q, st); }\n  else { if (nt <= 1) go<1, false>(q, st); else if (nt <= 2) go<2, false>(q, st); else go<4, false>(q, st); }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(std::min(g_grid * 4, (q.M * q.N / 4 + 255) / 256)); cfg.blockDim = dim3(256); cfg.stream = st;\n  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;\n  static int major = 0; if (!major) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev); }\n  cfg.attrs = at; cfg.numAttrs = major >= 9 ? 1 : 0;\n  if (!V7) cudaLaunchKernelEx(&cfg, fin, q);\n}\n\n// ---------------------------------------------------------------- v6: deep per-CTA TMA ring (stream over 16 KB stages)\n// A stage is 8 consecutive 2 KB units (one 16-row tile, 8 K chunks); CTA c streams stages [ST c / G, ST (c + 1) / G)\n// through an NS-deep ring filled by a producer warp, so most of a CTA\'s bytes are in flight at once. Consumer warp w\n// takes unit w of every stage; at a tile\'s end the 8 partials meet in smem, and a tile shared by CTAs is summed in\n// ws with fp32 atomics, the last arriver writing the output.\n#ifndef NSG\n#define NSG 12\n#endif\n__device__ __forceinline__ void mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\ntemplate <int NT, bool HL>\n__global__ void __launch_bounds__(288, 1) gemv(Q q) {\n  constexpr int SB = (HL ? 2 : 1) * 16384, NS = HL ? NSG / 2 : NSG, CH = NT == 1 ? 4 : (NT == 2 ? 2 : 1);\n  extern __shared__ __align__(128) uint8_t smem[];\n  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;\n  const uint32_t base = (uint32_t)__cvta_generic_to_shared(smem);\n  const uint32_t full = base + NS * SB, empty = full + NS * 8;\n  float* red = (float*)(smem + NS * SB + NS * 16);\n  if (threadIdx.x < NS) { mbinit(full + threadIdx.x * 8, TMA ? 1 : 32); mbinit(empty + threadIdx.x * 8, 8); }\n#if TMA\n  asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n  __syncthreads();\n  const int SPT = q.KC / 8;  // stages per tile\n  const int ST = q.MT * SPT, G = gridDim.x, c = blockIdx.x;\n  const int s0 = (int)((long long)ST * c / G), s1 = (int)((long long)ST * (c + 1) / G);\n  if (wid == 8) {  // producer\n#if !TMA\n    for (int i = s0; i < s1; i++) {\n      const int k = i - s0, slot = k % NS;\n      if (k >= NS) mbwait(empty + slot * 8, ((k / NS) - 1) & 1);\n      for (int o = lane * 16; o < 16384; o += 512) {\n        cp16(base + slot * SB + o, q.A + (size_t)i * 16384 + o);\n        if (HL) cp16(base + slot * SB + 16384 + o, q.A2 + (size_t)i * 16384 + o);\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" :: "r"(full + slot * 8) : "memory");\n    }\n    asm volatile("cp.async.wait_all;\\n" ::: "memory");\n#endif\n    if (lane == 0) {\n      for (int i = s0; i < s1 && TMA; i++) {\n        const int k = i - s0, slot = k % NS;\n        if (k >= NS) mbwait(empty + slot * 8, ((k / NS) - 1) & 1);\n#if TMA\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(full + slot * 8), "n"(SB) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(base + slot * SB), "l"(q.A + (size_t)i * 16384), "n"(16384), "r"(full + slot * 8) : "memory");\n        if (HL) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(base + slot * SB + 16384), "l"(q.A2 + (size_t)i * 16384), "n"(16384), "r"(full + slot * 8) : "memory");\n#endif\n      }\n    }\n    return;\n  }\n  const int tb = 0;\n  float acc[NT][CH][4];\n#pragma unroll\n  for (int n = 0; n < NT; n++)\n#pragma unroll\n    for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;\n  uint4 b0[NT][2];\n  auto ldb = [&](int i, uint4 (&b)[NT][2]) {\n    const int ch = (i % SPT) * 8 + wid;\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const int tok = min(tb * 32 + n * 8 + g, q.M - 1);\n      const uint4* xr = (const uint4*)(q.x + (size_t)tok * q.K) + t * 2 + ch * 8;\n      b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);\n    }\n  };\n  if (s0 < s1) ldb(s0, b0);\n  for (int i = s0; i < s1; i++) {\n    const int k = i - s0, slot = k % NS;\n    uint4 b1[NT][2];\n    if (i + 1 < s1) ldb(i + 1, b1);\n    mbwait(full + slot * 8, (k / NS) & 1);\n    const uint32_t sa = base + slot * SB + wid * 2048 + lane * 16;\n#pragma unroll\n    for (int j = 0; j < 4; j++) {\n      const uint4 a = lds(sa + j * 512);\n      uint4 h; if (HL) h = lds(sa + 16384 + j * 512);\n#pragma unroll\n      for (int n = 0; n < NT; n++) {\n        const uint32_t* bb = (const uint32_t*)&b0[n][j >> 1];\n        mma(acc[n][j % CH], a, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n        if (HL) mma(acc[n][(j + 1) % CH], h, bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbarrive(empty + slot * 8);\n#pragma unroll\n    for (int n = 0; n < NT; n++) { b0[n][0] = b1[n][0]; b0[n][1] = b1[n][1]; }\n    const int tile = i / SPT;\n    if (i + 1 == s1 || (i + 1) % SPT == 0) {  // tile ends here (for this CTA): reduce the 8 warps\' partials\n#pragma unroll\n      for (int n = 0; n < NT; n++) {\n        float f[4];\n#pragma unroll\n        for (int i2 = 0; i2 < 4; i2++) { f[i2] = 0.f;\n#pragma unroll\n          for (int h = 0; h < CH; h++) f[i2] += acc[n][h][i2]; }\n        ((float4*)red)[(n * 8 + wid) * 32 + lane] = make_float4(f[0], f[1], f[2], f[3]);\n#pragma unroll\n        for (int h = 0; h < CH; h++) acc[n][h][0] = acc[n][h][1] = acc[n][h][2] = acc[n][h][3] = 0.f;\n      }\n      asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n      const int t0s = tile * SPT, t1s = t0s + SPT;\n      const bool own = t0s >= s0 && t1s <= s1;\n      const int row0 = tile * 16 + g;\n      for (int n = wid; n < NT; n += 8) {\n        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n        for (int w2 = 0; w2 < 8; w2++) { const float4 v = ((float4*)red)[(n * 8 + w2) * 32 + lane]; sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w; }\n        const int tk = n * 8 + 2 * t;\n        const float fv[4] = {sum.x, sum.y, sum.z, sum.w};\n#pragma unroll\n        for (int e = 0; e < 4; e++) {\n          const int tok = tk + (e & 1), row = row0 + (e >> 1) * 8;\n          if (tok >= q.M || row >= q.N) continue;\n          if (own) put(q, tok, row, fv[e]);\n          else atomicAdd(q.ws + (size_t)tok * q.N + row, fv[e]);\n        }\n      }\n      if (!own) {\n        __threadfence();\n        asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n        __shared__ int lastf;\n        if (threadIdx.x == 0) {\n          auto cta = [&](int st2) { return (int)(((long long)(st2 + 1) * G - 1) / ST); };  // CTA streaming stage st2\n          const int nc = cta(t1s - 1) - cta(t0s) + 1;\n          lastf = atomicAdd(q.cnt + tile, 1) == nc - 1;\n        }\n        asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n        if (lastf) {\n          __threadfence();\n          for (int e = threadIdx.x; e < 16 * q.M; e += 256) {\n            const int tok = e >> 4, row = tile * 16 + (e & 15);\n            if (row < q.N) { float* wp = q.ws + (size_t)tok * q.N + row; put(q, tok, row, __ldcg(wp)); *wp = 0.f; }\n          }\n          if (threadIdx.x == 0) q.cnt[tile] = 0;\n        }\n      }\n      asm volatile("bar.sync 1, 256;\\n" ::: "memory");\n    }\n  }\n}\ntemplate <int NT, bool HL> static void go2(const Q& q, cudaStream_t st) {\n  constexpr int NS = HL ? NSG / 2 : NSG;\n  const size_t sm = (size_t)NS * (HL ? 32768 : 16384) + NS * 16 + 8 * 32 * 16 * NT;\n  static bool once = false;\n  if (!once) { cudaFuncSetAttribute(gemv<NT, HL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); once = true; }\n  gemv<NT, HL><<<g_grid, 288, sm, st>>>(q);\n}\nvoid run2(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {\n  if (!g_grid) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&g_grid, cudaDevAttrMultiProcessorCount, dev); }\n  Q q;\n  q.A = (const uint8_t*)A.data_ptr(); q.A2 = A2.numel() ? (const uint8_t*)A2.data_ptr() : nullptr;\n  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();\n  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)((N + 15) / 16); q.KC = q.K / 64; q.TB = 1;\n  q.f32 = out.scalar_type() == torch::kFloat32;\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int nt = (q.M + 7) / 8;\n  if (q.A2) { if (nt <= 1) go2<1, true>(q, st); else if (nt <= 2) go2<2, true>(q, st); else go2<4, true>(q, st); }\n  else { if (nt <= 1) go2<1, false>(q, st); else if (nt <= 2) go2<2, false>(q, st); else go2<4, false>(q, st); }\n}\n// ---------------------------------------------------------------- router (N 256, K 8192, m <= 32)\n// CTA (ks, mt) owns row tile mt and 16 consecutive 64-wide K chunks, one per warp. Every warp loads its hi + lo A\n// fragments and its x chunk straight into registers in one round trip (64 KB per CTA in flight); the 16 warp partials\n// meet in smem and the last of the KS CTAs on a tile sums their partials (no atomics on the output, no second kernel).\n#define RPART (1 << 20)\n#define RCNT 2048\n__device__ __forceinline__ uint4 ldnc(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\ntemplate <int NT>\n__global__ void __launch_bounds__(512, 1) rtr(Q q) {\n  __shared__ float red[16 * 512];\n  __shared__ int last;\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n  const int ks = blockIdx.x, mt = blockIdx.y, KS = gridDim.x, c = ks * 16 + w;\n  const uint8_t* ah = q.A + ((size_t)mt * q.KC + c) * 2048 + lane * 16;\n  const uint8_t* al = q.A2 + ((size_t)mt * q.KC + c) * 2048 + lane * 16;\n  uint4 a[4], h[4], b[NT][2];\n#pragma unroll\n  for (int j = 0; j < 4; j++) { a[j] = ldnc(ah + j * 512); h[j] = ldnc(al + j * 512); }\n#pragma unroll\n  for (int n = 0; n < NT; n++) {\n    const uint4* xr = (const uint4*)(q.x + (size_t)min(n * 8 + g, q.M - 1) * q.K + c * 64) + t * 2;\n    b[n][0] = __ldg(xr); b[n][1] = __ldg(xr + 1);\n  }\n  float acc[NT][4];\n#pragma unroll\n  for (int n = 0; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;\n#pragma unroll\n  for (int j = 0; j < 4; j++)\n#pragma unroll\n    for (int n = 0; n < NT; n++) {\n      const uint32_t* bb = (const uint32_t*)&b[n][j >> 1];\n      mma(acc[n], a[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n      mma(acc[n], h[j], bb[(j & 1) * 2], bb[(j & 1) * 2 + 1]);\n    }\n#pragma unroll\n  for (int n = 0; n < NT; n++) {\n    float* r = red + w * 512 + g * 32 + n * 8 + 2 * t;\n    *(float2*)r = make_float2(acc[n][0], acc[n][1]);\n    *(float2*)(r + 8 * 32) = make_float2(acc[n][2], acc[n][3]);\n  }\n  __syncthreads();\n  const int row = tid >> 5, tok = tid & 31;  // this thread\'s output (row of the tile, token)\n  float s = 0.f;\n  if (tok < NT * 8) {\n#pragma unroll\n    for (int ww = 0; ww < 16; ww++) s += red[ww * 512 + tid];\n  }\n  float* P = q.ws + RPART + (size_t)mt * KS * 512;\n  P[ks * 512 + tid] = s;\n  __threadfence();\n  __syncthreads();\n  if (tid == 0) last = atomicAdd(q.cnt + RCNT + mt, 1) == KS - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  float tot = 0.f;\n  for (int k2 = 0; k2 < KS; k2++) tot += __ldcg(P + k2 * 512 + tid);\n  if (tok < q.M) ((float*)q.out)[(size_t)tok * q.N + mt * 16 + row] = tot;\n  if (tid == 0) q.cnt[RCNT + mt] = 0;\n}\nvoid run3(torch::Tensor A, torch::Tensor A2, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N) {\n  Q q;\n  q.A = (const uint8_t*)A.data_ptr(); q.A2 = (const uint8_t*)A2.data_ptr();\n  q.x = (const __nv_bfloat16*)x.data_ptr(); q.out = out.data_ptr(); q.ws = ws.data_ptr<float>(); q.cnt = cnt.data_ptr<int>();\n  q.M = x.size(0); q.K = x.size(1); q.N = (int)N; q.MT = (int)(N / 16); q.KC = q.K / 64; q.TB = 1; q.f32 = 1;\n  const dim3 grid(q.KC / 16, q.MT);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int nt = (q.M + 7) / 8;\n  if (nt <= 1) rtr<1><<<grid, 512, 0, st>>>(q); else if (nt <= 2) rtr<2><<<grid, 512, 0, st>>>(q); else rtr<4><<<grid, 512, 0, st>>>(q);\n}\n'
    GVCU = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nstruct G { const uint4* W; const uint4* W2; const __nv_bfloat16* x; void* out; const uint32_t* esc; float4* ws; int* cnt; int m, N, K, KC; uint32_t T0, T1, U0, U1; };\n\n__device__ __forceinline__ uint4 gnc(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\ntemplate <int XP> __device__ __forceinline__ uint4 gxp(const void* p);  // pw16 x load policy (defined below)\n__device__ __forceinline__ uint4 gx(const void* p) {\n  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;\n}\ntemplate <int XP> __device__ __forceinline__ uint4 gxp(const void* p) {\n  uint4 v;\n  if constexpr (XP == 1) asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  else if constexpr (XP == 2) asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  else v = gx(p);\n  return v;\n}\n__device__ __forceinline__ uint4 lds4(uint32_t a) {\n  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;\n}\n__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\n// V & 1 == 0: nibble v = offset of value v (byte-permute table T0:T1 = base .. base + 7), signs at bits 3, 11, 19, 27 (values 0-3)\n// and 7, 15, 23, 31 (values 4-7): 11 ops / 8 values\n__device__ __forceinline__ void dec0(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {\n  const uint32_t cm = C & 0x77777777u;\n  const uint32_t hl = prmt(T0, T1, cm) | ((C << 4) & 0x80808080u), hh = prmt(T0, T1, cm >> 16) | (C & 0x80808080u);\n  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);\n}\n// V & 1 == 1: C byte i: bits 0-2 offset of value i, bit 7 its sign, bits 4-6 offset of value 4 + i, bit 3 the sign of value 4 + (i + 3) % 4,\n// so (C & 0x87878787) + base and the same on C rotated by 4 are the high bytes of values 0-3 and 4-7 (window base <= 120)\n__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t, uint32_t* a) {\n  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;\n  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);\n}\n__device__ __forceinline__ void sto(__nv_bfloat16* d, float v) { *d = __float2bfloat16(v); }\n__device__ __forceinline__ void sto(float* d, float v) { *d = v; }\ntemplate <typename O>\n__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {\n  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);\n  O* o = (O*)p.out + (size_t)tok * p.N + row;\n  sto(o, v.x); sto(o + 8, v.z);\n  if (tok + 1 < p.m) { sto(o + p.N, v.y); sto(o + p.N + 8, v.w); }\n}\n// pw27: split-K partial added into an output the caller zeroed (a memset node in the same graph); fp32 (router) or bf16\n__device__ __forceinline__ void reda(float* d, float v) { atomicAdd(d, v); }\n__device__ __forceinline__ void reda2(__nv_bfloat16* d, float a, float b) {  // native packed bf16x2 reduction (no return value)\n  const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);\n  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\\n" :: "l"(d), "r"(*(const uint32_t*)&h) : "memory");\n}\ntemplate <typename O>\n__device__ __forceinline__ void redemit(const G& p, int idx, int row0, float4 v, int MT) {\n  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);\n  O* o = (O*)p.out + (size_t)tok * p.N + row;\n  if constexpr (std::is_same<O, float>::value) {\n    reda(o, v.x); reda(o + 8, v.z);\n    if (tok + 1 < p.m) { reda(o + p.N, v.y); reda(o + p.N + 8, v.w); }\n  } else {  // bf16: rows (g, g+1) of lanes l, l ^ 4 (same tokens, same liveness) as one native packed bf16x2 red.add\n    const unsigned am = __activemask();\n    const float px = __shfl_xor_sync(am, v.x, 4), py = __shfl_xor_sync(am, v.y, 4), pz = __shfl_xor_sync(am, v.z, 4), pw = __shfl_xor_sync(am, v.w, 4);\n    if (((l >> 2) & 1) == 0) {  // even row g: the pair starts at an even column (4-B aligned: row0 % 16 == 0, N even)\n      reda2(o, v.x, px); reda2(o + 8, v.z, pz);\n      if (tok + 1 < p.m) { reda2(o + p.N, v.y, py); reda2(o + p.N + 8, v.w, pw); }\n    }\n  }\n}\n__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }\n__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }\n\n// ---- pw18: codec E v3, routine copied from proj_rsi/tools/codec_e.py CODEC_E_CUH ----\n// ---- codec E v3 device decode (proj_rsi/tools/CODEC_E_LAYOUT.md v3) ------------------------------------------------\n// K = 1, 2 or 4 independent substreams per lane; substream s owns steps j in [s*4/K, (s+1)*4/K) of every unit.\n// Per lane and substream: lo, hi = 64-bit bit buffer (next code at bit 0 of lo); V = valid bits mod 128 (bits 8+ carry\n// garbage from V -= len; only (V & 0x60) and (V & 31) are read); pb = bytes taken from the substream\'s lane stream;\n// iss = words issued into the ring; nw = prefetched refill word.\n// Code length: the first 3 bits of every code determine its length, so len = byte (lo & 7) of the 8-byte table (t0, t1):\n// LOP3 + PRMT. The bit-position chain (LOP3 -> PRMT -> SHF) has no memory access. The value (both exponents) comes from\n// lut[lo & 0xff] (LDS, off the chain); A = lop3(e, 0x807f807f, plane bytes, 0xb8) (bits 0-6 and 15 from the plane).\n// Stream: per segment, K substream regions of P * 32 words; word q of lane l of substream s at soff + (s * P + q) * 32 + l\n// (4 B pieces: coalesced 128 B per warp, padding to a word). Ring per warp and substream: ES = ED / K word slots x 32\n// lanes ([s][slot][lane], 128 B per slot: one bank per lane, conflict-free); word q in slot q % ES.\n// Per unit: ce_issue for each substream (NI = 4 / K predicated 4 B cp.async), one commit_group, wait_group(2) (the\n// prologue issues 3 rounds); then ce_unit. A substream\'s first refill word of the unit is read after the wait, the\n// others are prefetched one step ahead (same landed set, no issue in between).\nstruct CeS { uint32_t lo, hi, V, pb, iss, nw; };\n__device__ __forceinline__ uint32_t ce_lds(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }\n__device__ __forceinline__ uint32_t ce_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n__device__ __forceinline__ uint32_t ce_sel(uint32_t e, uint32_t d) {  // (e & ~0x807f807f) | (d & 0x807f807f): immLut b ? c : a = 0xb8\n  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xb8;" : "=r"(r) : "r"(e), "r"(0x807f807fu), "r"(d)); return r;\n}\n// smem address of the word at substream byte pb: rl = ring_s + lane * 4, ring_s aligned to ES * 128\ntemplate <int ES>\n__device__ __forceinline__ uint32_t ce_addr(uint32_t rl, uint32_t pb) { return rl | ((pb << 5) & ((ES - 1) << 7)); }\n// NI predicated 4 B cp.async; gsrc = stream + (soff[gw] + s * P * 32 + lane) * 4 (word 0 of this lane and substream)\ntemplate <int ES, int NI>\n__device__ __forceinline__ void ce_issue(CeS& b, uint32_t P, const uint8_t* gsrc, uint32_t rl) {\n#pragma unroll\n  for (int k = 0; k < NI; k++) {\n    const bool go = b.iss < P && b.iss < (b.pb >> 2) + ES;\n    asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0;\\n @p cp.async.ca.shared.global [%0], [%1], 4; }\\n"\n                 :: "r"(rl | ((b.iss % ES) << 7)), "l"(gsrc + (size_t)b.iss * 128), "r"((uint32_t)go));\n    b.iss += go;\n  }\n}\n__device__ __forceinline__ void ce_refill(CeS& b, uint32_t w) {\n  const bool need = (b.V & 0x60u) == 0u;\n  w = need ? w : 0u;\n  const uint32_t at = b.V & 31u;\n  b.lo |= w << at; b.hi |= __funnelshift_l(w, 0u, at);\n  b.V += need ? 32u : 0u; b.pb += need ? 4u : 0u;\n}\n// one unit: the K substreams\' chains interleaved (independent), 16 A registers in r6 order A[4 j + i];\n// rl = ring of substream 0 + lane * 4 (substream s at + s * ES * 128); LS = LUT index shift (2 single, 7 lane-replicated)\ntemplate <int ES, int LS, int K>\n__device__ __forceinline__ void ce_unit(CeS* b, uint32_t lut, uint32_t rl, uint32_t t0, uint32_t t1, uint4 q0, uint4 q1, uint32_t* A) {\n  constexpr int NS = 4 / K;\n  const uint32_t L[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};\n#pragma unroll\n  for (int t = 0; t < NS; t++) {\n#pragma unroll\n    for (int s = 0; s < K; s++) {\n      const uint32_t rs = rl + s * ES * 128;\n      ce_refill(b[s], t == 0 ? ce_lds(ce_addr<ES>(rs, b[s].pb)) : b[s].nw);\n      if (t + 1 < NS) b[s].nw = ce_lds(ce_addr<ES>(rs, b[s].pb));\n    }\n#pragma unroll\n    for (int i = 0; i < 4; i++)\n#pragma unroll\n      for (int s = 0; s < K; s++) {\n        const int j = s * NS + t;\n        const uint32_t len = ce_prmt(t0, t1, b[s].lo & 7u);\n        const uint32_t e = ce_lds(lut + ((b[s].lo & 0xffu) << LS));\n        b[s].lo = __funnelshift_r(b[s].lo, b[s].hi, len); b[s].hi = __funnelshift_r(b[s].hi, 0u, len); b[s].V -= len;\n        A[4 * j + i] = ce_sel(e, ce_prmt(L[2 * j + (i >> 1)], 0u, (i & 1) ? 0x3322u : 0x1100u));\n      }\n  }\n}\n// escapes (r6 walk, unchanged except the XOR field): A[r] ^= (nx & 0xff) << (7 + 16 * ((nx >> 10) & 1))\n// pw20: one step t (4 A registers) of ce_unit<ES, LS, 1>, identical operations in identical order (refill, prefetch for\n// step t + 1, 4 pairs), so a caller can decode and consume a unit step by step with 4 A registers live instead of 16\ntemplate <int ES, int LS>\n__device__ __forceinline__ void ce_step1(CeS& b, uint32_t lut, uint32_t rl, uint32_t t0, uint32_t t1, uint32_t Lw0, uint32_t Lw1, int t, uint32_t* A) {\n  ce_refill(b, t == 0 ? ce_lds(ce_addr<ES>(rl, b.pb)) : b.nw);\n  if (t < 3) b.nw = ce_lds(ce_addr<ES>(rl, b.pb));\n#pragma unroll\n  for (int i = 0; i < 4; i++) {\n    const uint32_t len = ce_prmt(t0, t1, b.lo & 7u);\n    const uint32_t e = ce_lds(lut + ((b.lo & 0xffu) << LS));\n    b.lo = __funnelshift_r(b.lo, b.hi, len); b.hi = __funnelshift_r(b.hi, 0u, len); b.V -= len;\n    A[i] = ce_sel(e, ce_prmt((i >> 1) ? Lw1 : Lw0, 0u, (i & 1) ? 0x3322u : 0x1100u));\n  }\n}\n\n// pw12: per-warp private bulk-copy ring for W (V bit 3). V bits 4-5: slots NS = 2 << code; bits 6-7: chunks per slot\n// CU = 1 << code; bit 8: refill without fence.proxy.async (the slot\'s values are consumed by the decode, in program\n// order, before the __syncwarp and the refill; CUTLASS-style release). Lane 0 of each warp fills its own slots with cp.async.bulk (one copy per row tile and matrix, CU\n// contiguous 64-k chunks) on a per-slot mbarrier; the warp waits on it, reads its fragments with ld.shared.v4 at the\n// offsets r6\'s ld.global.v4 used, and lane 0 refills the slot after the warp has decoded its last chunk.\ntemplate <int FMT, int MT, int WR, int WK, int KU, int S, int RT, int XS, int V>\nstruct GL {\n  static constexpr int NL = FMT == 4 ? 2 : ((FMT & 1) ? 3 : 4), NA = (FMT == 2 || FMT == 3) ? 2 : 1, NW = WR * WK, NI = WR * RT * MT * 32;\n  // pw18 codec E v3 (FMT 4): V bits 22-23 = log2 substreams CK (1/2/4); bit 19 = ring 32 words per lane (else 16), split\n  // into ES = CED / CK slots per substream; bit 20 = LUT replicated per lane (32 KB, conflict-free); smem = per-warp ring\n  // (2048-aligned) + LUT, after the slab / reduction buffers\n  static constexpr int CK = 1 << ((V >> 22) & 3), CED = ((V >> 19) & 1) ? 32 : 16, CES = CED / CK;\n  static constexpr int CLUT = FMT == 4 ? (((V >> 20) & 1) ? 32768 : 1024) : 0;\n  static constexpr int CAL = CES * 128 > 2048 ? CES * 128 : 2048;  // ring alignment (ring_s | slot offset)\n  static constexpr int CRING = FMT == 4 ? NW * 32 * CED * 4 + CAL : 0;  // + CAL: alignment slack\n  static constexpr bool BK = (V & 8) != 0;\n  static constexpr int CU = BK ? 1 << ((V >> 6) & 3) : 1, G = KU / CU, NS0 = BK ? 2 << ((V >> 4) & 3) : 1;\n  static constexpr int NS = NS0 < G ? NS0 : G, SB = RT * NA * CU * NL * 512;\n  static constexpr int SLAB = XS == 1 ? WK * KU * MT * 8 * 128 : 0, REDB = (WK > 1 || S > 1) ? (WK + 1) * NI * 16 : 0;\n  static constexpr int BAR = BK ? ((NW * NS * 8 + 127) / 128) * 128 : 0, RING = BK ? NW * NS * SB : 0;\n  static constexpr int SMEM = SLAB + REDB + BAR + RING + CLUT + CRING;\n};\n__device__ __forceinline__ void gxwait(uint32_t b, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nGXW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra GXW;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n}\n\ntemplate <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>\n__global__ void __launch_bounds__(WR * WK * 32, ((V >> 12) & 7) ? ((V >> 12) & 7) : (XS == 2 && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1)) gv(G p) {\n  // pw14 probes only (never registered as paths): V bits 9-11 = ladder level LAD (1: W loads only, 2: + x loads,\n  // 3: + decode, 4: + mma; no reduction / store); bits 12-14 = __launch_bounds__ minBlocks override (register cap).\n  constexpr int LAD = (V >> 9) & 7;\n  constexpr bool LX = LAD != 1, LDEC = LAD == 0 || LAD >= 3, LMMA = LAD == 0 || LAD == 4;\n  uint32_t sk = 0;\n  constexpr bool C12 = FMT & 1, HL = FMT == 2 || FMT == 3, CE = FMT == 4;\n  constexpr int NL = CE ? 2 : (C12 ? 3 : 4), NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;\n  constexpr int NC = (MT * RT * NA >= 2 || (CE && ((V >> 24) & 1))) ? 1 : 2, XB = XS ? 1 : ST;  // pw20 lite: one accumulator set (register budget)  // XS 2: x straight from global at use (L1), no ring\n  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;\n  extern __shared__ __align__(16) uint8_t smem[];\n  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;\n  constexpr bool XZ = ((V >> 29) & 1) != 0;  // P1 (V bit 29): grid.z plane 0 = zeroer CTAs (one per tile), the K splits follow\n  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z - (XZ ? 1 : 0), GX = gridDim.y;\n  if constexpr (XZ) {\n    if (by < 0) {  // dispatched first (lowest z): zero this tile of the output, publish, exit; no W, no x\n      O* o = (O*)p.out + (size_t)bz * TK * p.N + bx * WR * RT * 16;\n      const int R = WR * RT * 16, mm = min(TK, p.m - bz * TK);\n      for (int i = threadIdx.x; i < mm * R; i += WR * WK * 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n      __threadfence(); __syncthreads();\n      if (threadIdx.x == 0) atomicAdd(p.cnt + 2 * (bz * GX + bx) + 1, 1);\n      return;\n    }\n  }\n  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);\n  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;\n  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;\n  const __nv_bfloat16* xp[MT];\n#pragma unroll\n  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;\n  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];\n  using L = GL<FMT, MT, WR, WK, KU, S, RT, XS, V>;\n  static_assert(KU % L::CU == 0, "chunks per slot must divide KU");\n  auto ld = [&](int s, int u) {\n    if constexpr (!L::BK) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n#pragma unroll\n        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);\n    }\n    if (!XS && LX) {\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xb[s % XB][n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n  };\n  uint32_t bbar = 0, bring = 0;\n  auto bissue = [&](int slot, int grp) {  // lane 0 only: fill one slot with slot-group grp (CU chunks per row tile / matrix)\n    const uint32_t bar = bbar + slot * 8;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "n"(L::SB) : "memory");\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                     :: "r"(bring + slot * L::SB + (j * NA + h) * L::CU * NL * 512),\n                        "l"((h ? p.W2 : p.W) + (wo - lane) + j * js + (size_t)grp * L::CU * NL * 32), "n"(L::CU * NL * 512), "r"(bar) : "memory");\n  };\n  if constexpr (L::BK) {\n    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    bbar = s0 + w * L::NS * 8;\n    bring = s0 + L::BAR + w * L::NS * L::SB;\n    if (lane == 0) {\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(bbar + k * 8));\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) bissue(k, k);\n    }\n    __syncwarp();\n  }\n  int tk = 0;\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // P1 (V bit 27): no memset node; the split-0 CTA of the tile zeroes it, then raises a flag\n    if (w == 0) {\n      const int tile = bz * GX + bx, R = WR * RT * 16;\n      if (lane == 0) tk = atomicAdd(p.cnt + 2 * tile, 1);\n      if (by == 0 && !XZ) {\n        O* o = (O*)p.out + row0;\n        for (int i = lane; i < p.m * R; i += 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n        __threadfence(); __syncwarp();\n        if (lane == 0) atomicAdd(p.cnt + 2 * tile + 1, 1);\n      }\n    }\n  }\n#pragma unroll\n  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);\n  CeS ceb[CE ? L::CK : 1];\n  uint32_t cP = 0u, crl = 0u, clut = 0u, ct0 = 0u, ct1 = 0u;\n  const uint8_t* cgs = nullptr;\n  if constexpr (CE) {  // pw18: segment start, ring prologue (3 issue rounds, one commit group each), LUT + length table\n#pragma unroll\n    for (int s = 0; s < L::CK; s++) ceb[s] = CeS{0u, 0u, 0u, 0u, 0u, 0u};\n    const uint32_t gw = (uint32_t)((by * GX + bx) * NW + w);\n    const uint32_t* soff = (const uint32_t*)(((uint64_t)p.U1 << 32) | p.U0);\n    const uint32_t s0 = __ldg(soff + gw);\n    cP = (__ldg(soff + gw + 1) - s0) / (32u * L::CK);\n    cgs = (const uint8_t*)p.W2 + ((size_t)s0 + lane) * 4;  // word 0 of this lane, substream 0 (substream s: + s * P * 128 B)\n    const uint32_t cs00 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    const uint32_t cs0 = (cs00 + L::CAL - 1u) & ~(uint32_t)(L::CAL - 1);  // ring_s | slot offset needs ES * 128 alignment\n    crl = cs0 + (w * 32 * L::CED + lane) * 4;\n    clut = cs0 + NW * 32 * L::CED * 4 + (((V >> 20) & 1) ? lane * 4 : 0);\n    const uint32_t* gl = (const uint32_t*)(((uint64_t)p.T1 << 32) | p.T0);\n    ct0 = __ldg(gl + 256); ct1 = __ldg(gl + 257);\n#pragma unroll\n    for (int k = 0; k < 3; k++) {\n#pragma unroll\n      for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n    }\n    uint32_t* sl = (uint32_t*)(smem + L::SLAB + L::REDB + (cs0 - cs00) + NW * 32 * L::CED * 4);\n    constexpr int NE = (256 + NT - 1) / NT;  // LUT entries per thread: all loads in flight at once, then the stores\n    uint32_t lv[NE];\n#pragma unroll\n    for (int k = 0; k < NE; k++) lv[k] = threadIdx.x + k * NT < 256 ? __ldg(gl + threadIdx.x + k * NT) : 0u;\n#pragma unroll\n    for (int k = 0; k < NE; k++) {\n      const int x = threadIdx.x + k * NT;\n      if (x < 256) {\n        if constexpr (((V >> 20) & 1) != 0) {  // entry x for lane l at word 32 x + l: 8 x 16 B per entry\n#pragma unroll\n          for (int q = 0; q < 8; q++) ((uint4*)(sl + x * 32))[q] = make_uint4(lv[k], lv[k], lv[k], lv[k]);\n        } else sl[x] = lv[k];\n      }\n    }\n    __syncthreads();\n  }\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);\n  if (XS == 1) {\n    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {\n      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),\n                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));\n    }\n    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");\n  }\n  uint32_t e = ~0u, nx = ~0u;\n  int ep = 0;\n  if ((C12 || CE) && LDEC) { e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane]; nx = __shfl_sync(~0u, e, 0); }\n  if (XS == 1) __syncthreads();\n  float acc[RT][MT][NC][4];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++)\n#pragma unroll\n      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;\n  auto step = [&](const int u, const int s) {\n    if constexpr (CE && ((V >> 24) & 1)) {  // pw20 lite (V bit 24): K = 1, decode and consume one k16 step at a time\n      static_assert(RT == 1 && NA == 1 && XS != 1 && L::CK == 1, "pw20 lite path: RT 1, one substream, x not in a slab");\n      ce_issue<L::CES, 4>(ceb[0], cP, cgs, crl);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n      asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n      const uint4 q0 = wb[s][0][0][0], q1 = wb[s][0][0][1];\n      uint32_t B[MT][8];\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        uint4 b0, b1;\n        if (XS == 2) { b0 = gxp<(V >> 15) & 3>(xp[n] + u * 64); b1 = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n        else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n        B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n      }\n      if (u + ST < KU) ld(s, u + ST);\n      const uint32_t Lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++) {\n        uint32_t A4[4];\n        ce_step1<L::CES, ((V >> 20) & 1) ? 7 : 2>(ceb[0], clut, crl, ct0, ct1, Lw[2 * jj], Lw[2 * jj + 1], jj, A4);\n        uint32_t n3 = nx;  // this unit\'s escape run (warp-uniform), applied to step jj\'s registers\n        int e3 = ep;\n        while ((n3 >> 20) == (uint32_t)u) {\n          if (lane == (int)((n3 >> 15) & 31) && (int)((n3 >> 13) & 3) == jj) {\n            const uint32_t r = (n3 >> 11) & 3, xr = (n3 & 0xffu) << (7 + ((n3 >> 10) & 1) * 16);\n#pragma unroll\n            for (int i = 0; i < 4; i++) if (i == (int)r) A4[i] ^= xr;\n          }\n          n3 = ++e3 < 32 ? __shfl_sync(~0u, e, e3) : ~0u;\n        }\n        if (jj == 3) { nx = n3; ep = e3; }\n#pragma unroll\n        for (int n = 0; n < MT; n++) hmma(acc[0][n][jj % NC], A4, B[n][2 * jj], B[n][2 * jj + 1]);\n      }\n      return;\n    }\n    uint32_t A[RT][NA][16], B[MT][8];\n    uint4 xd[XS == 2 ? MT : 1][2];\n    if (XS == 2 && LX && !((V >> 25) & 1)) {  // pw21: the router token loop loads x at use\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xd[n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xd[n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++) {\n        uint4 qv[NL];\n        if constexpr (L::BK) {\n          const int grp = u / L::CU, ci = u % L::CU, slot = grp % L::NS;\n          if (ci == 0 && j == 0 && h == 0) gxwait(bbar + slot * 8, (grp / L::NS) & 1);\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = lds4(bring + slot * L::SB + ((j * NA + h) * L::CU + ci) * NL * 512 + i * 512 + lane * 16);\n        } else {\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = wb[s][j][h][i];\n        }\n        const uint4* q = qv;\n        if constexpr (!LDEC) {  // ladder L0/L1: consume the W words with a cheap XOR, no decode\n#pragma unroll\n          for (int i = 0; i < NL; i++) sk ^= q[i].x ^ q[i].y ^ q[i].z ^ q[i].w;\n        } else if constexpr (CE) {  // pw18: one issue round + commit per unit (u, j); the words this unit reads have landed\n#pragma unroll\n          for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n          asm volatile("cp.async.commit_group;\\n" ::: "memory");\n          asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n          ce_unit<L::CES, ((V >> 20) & 1) ? 7 : 2, L::CK>(ceb, clut, crl, ct0, ct1, q[0], q[1], A[j][h]);\n        } else if (C12) {\n          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;\n          if (V & 1) {\n            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          } else {\n            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }\n        }\n      }\n    if constexpr (((V >> 25) & 1) != 0) {  // pw21 router m=128/256 (V bit 25): the decoded W chunk (hi + lo) in registers\n      // multiplies every n8 token tile of the CTA in turn; tile n\'s x fragment is loaded at use (ld.global.nc, L1 shared\n      // by the CTA\'s row-tile warps); one accumulator per (row tile, token tile)\n      static_assert(XS == 2 && !L::BK, "token loop: x at use, register W ring");\n      if (u + ST < KU) ld(s, u + ST);\n      if ((C12 || CE) && LDEC) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n          while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n            if (lane == (int)((nx >> 15) & 31)) {\n              const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n#pragma unroll\n              for (int h = 0; h < NA; h++)\n#pragma unroll\n                for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;\n            }\n            nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n          }\n      }\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        const __nv_bfloat16* xq = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + (c0 + u) * 64 + t * 16;\n        const uint4 b0 = gx(xq), b1 = gx(xq + 8);\n        const uint32_t Bq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n        for (int q = 0; q < 4; q++)\n#pragma unroll\n          for (int j = 0; j < RT; j++)\n#pragma unroll\n            for (int h = 0; h < NA; h++) hmma(acc[j][n][0], A[j][h] + 4 * q, Bq[2 * q], Bq[2 * q + 1]);\n      }\n      return;\n    }\n    if constexpr (L::BK) {  // the slot\'s last chunk is decoded into registers: refill it with the group NS ahead\n      const int grp = u / L::CU;\n      if (u % L::CU == L::CU - 1 && grp + L::NS < L::G) {\n        __syncwarp();\n        if (lane == 0) {\n          if constexpr (!(V & 256)) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // V bit 8: no proxy fence\n          bissue(grp % L::NS, grp + L::NS);\n        }\n      }\n    }\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      uint4 b0, b1;\n      if (XS == 1) {\n        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;\n        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));\n      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }\n      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n    }\n    if constexpr (LAD == 2 || LAD == 3) {  // ladder L1/L2: consume x (and the decoded A) instead of the mma\n#pragma unroll\n      for (int n = 0; n < MT; n++)\n#pragma unroll\n        for (int i = 0; i < 8; i++) sk ^= B[n][i];\n      if constexpr (LAD == 3) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n#pragma unroll\n          for (int h = 0; h < NA; h++)\n#pragma unroll\n            for (int i = 0; i < 16; i++) sk ^= A[j][h][i];\n      }\n    }\n    if (u + ST < KU) ld(s, u + ST);\n    if ((C12 || CE) && LDEC) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n        while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n          if (lane == (int)((nx >> 15) & 31)) {\n            const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = CE ? (nx & 0xffu) << (7 + ((nx >> 10) & 1) * 16) : (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n#pragma unroll\n            for (int h = 0; h < NA; h++)\n#pragma unroll\n              for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;\n          }\n          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n        }\n    }\n    if constexpr (LMMA) {\n#pragma unroll\n    for (int q = 0; q < 4; q++)\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);\n    }\n  };\n  if (V & 2) {  // rolled: small code (cold instruction fetch), no cross-group load hoisting\n#pragma unroll 1\n    for (int u0 = 0; u0 < KU; u0 += ST)\n#pragma unroll\n      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);\n  } else {\n#pragma unroll\n    for (int u = 0; u < KU; u++) step(u, u % ST);\n  }\n  if constexpr (LAD != 0) {  // ladder: keep the work alive with a store that never happens in practice, then exit\n    if constexpr (LAD == 4) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int c = 0; c < NC; c++) sk ^= __float_as_uint(acc[j][n][c][0]) ^ __float_as_uint(acc[j][n][c][1]) ^ __float_as_uint(acc[j][n][c][2]) ^ __float_as_uint(acc[j][n][c][3]);\n    }\n    if (sk == (p.T0 ^ 0x9e3779b9u)) ((float*)p.ws)[threadIdx.x] = __uint_as_float(sk);\n    return;\n  }\n  float4 f[RT][MT];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);\n#pragma unroll\n      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));\n    }\n  if (WK == 1 && S == 1) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);\n    return;\n  }\n  float4* cs = red + WK * NI;\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // acquire-poll the tile\'s zero flag (H100 probe: 0.35 us under volatile + fence)\n    if (threadIdx.x == 0) {\n      const int* fl = p.cnt + 2 * (bz * GX + bx) + 1, tgt = tk / S + 1;\n      unsigned spins_ = 0;  // critic (pw27h): bounded wait; a stuck zeroer aborts visibly instead of hanging to the timeout\n      while (true) { int v_; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(v_) : "l"(fl) : "memory"); if (v_ >= tgt) break; if (++spins_ > (1u << 24)) asm volatile("trap;"); }\n    }\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (((V >> 28) & 1) != 0) asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // P1 (V bit 28): PDL zero kernel done\n#endif\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = red[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);\n    if (S == 1) emit<O>(p, idx, row0, v, MT);\n    else if constexpr (((V >> 26) & 15) != 0) redemit<O>(p, idx, row0, v, MT);  // pw27: K split reduced by red.add, no cluster\n    else {\n      cs[idx] = v;\n      if constexpr ((V & 4) != 0) __stcg(p.ws + ((size_t)(bz * GX + bx) * S + by) * NI + idx, v);  // pw11 (B): partial to its ws slot\n    }\n  }\n  if (S == 1) return;\n  if constexpr (((V >> 26) & 15) != 0) return;\n  if constexpr ((V & 4) != 0) {  // pw11 (B): no cluster; the last-arriving CTA of the n-block sums the KS partials from L2\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // release this thread\'s partial stores (lighter than __threadfence\'s fence.sc)\n    __syncthreads();\n    __shared__ int gxlast;\n    if (threadIdx.x == 0) gxlast = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n    __syncthreads();\n    if (!gxlast) return;\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // acquire the other CTAs\' partials\n    const float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n    for (int idx = threadIdx.x; idx < NI; idx += NT) {\n      if (!live(idx, MT, p.m)) continue;\n      float4 v = cs[idx];\n#pragma unroll\n      for (int q = 0; q < S; q++) if (q != by) add4(v, __ldcg(wsp + q * NI + idx));\n      emit<O>(p, idx, row0, v, MT);\n    }\n    if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;  // self-cleaning for graph replay\n  } else {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n  constexpr int PER = (NI + S - 1) / S;\n  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);\n  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v[S];\n#pragma unroll\n    for (int q = 0; q < S; q++) {\n      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));\n      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");\n    }\n#pragma unroll\n    for (int q = 1; q < S; q++) add4(v[0], v[q]);\n    emit<O>(p, idx, row0, v[0], MT);\n  }\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n#else\n  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];\n  __threadfence();\n  __syncthreads();\n  __shared__ int last;\n  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = __ldcg(wsp + idx);\n    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));\n    emit<O>(p, idx, row0, v, MT);\n  }\n  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;\n#endif\n  }\n}\n\n// Predicated format1 repair; source inputs are copied before any output write.\n__device__ __forceinline__ void gv_fix_pred(uint32_t (&a)[16],uint32_t r,uint32_t xr,int lane,uint32_t target,uint32_t hm){\n  asm volatile("{ .reg .b32 ri, mask; .reg .pred pl, pa, pr; mov.b32 ri, %16; mov.b32 mask, %17; setp.eq.u32 pl, %18, %19; setp.eq.and.u32 pa, %20, 0, pl; setp.eq.and.u32 pr, ri, 0, pa; @pr xor.b32 %0, %0, mask; setp.eq.and.u32 pr, ri, 1, pa; @pr xor.b32 %1, %1, mask; setp.eq.and.u32 pr, ri, 2, pa; @pr xor.b32 %2, %2, mask; setp.eq.and.u32 pr, ri, 3, pa; @pr xor.b32 %3, %3, mask; setp.eq.and.u32 pr, ri, 4, pa; @pr xor.b32 %4, %4, mask; setp.eq.and.u32 pr, ri, 5, pa; @pr xor.b32 %5, %5, mask; setp.eq.and.u32 pr, ri, 6, pa; @pr xor.b32 %6, %6, mask; setp.eq.and.u32 pr, ri, 7, pa; @pr xor.b32 %7, %7, mask; setp.eq.and.u32 pr, ri, 8, pa; @pr xor.b32 %8, %8, mask; setp.eq.and.u32 pr, ri, 9, pa; @pr xor.b32 %9, %9, mask; setp.eq.and.u32 pr, ri, 10, pa; @pr xor.b32 %10, %10, mask; setp.eq.and.u32 pr, ri, 11, pa; @pr xor.b32 %11, %11, mask; setp.eq.and.u32 pr, ri, 12, pa; @pr xor.b32 %12, %12, mask; setp.eq.and.u32 pr, ri, 13, pa; @pr xor.b32 %13, %13, mask; setp.eq.and.u32 pr, ri, 14, pa; @pr xor.b32 %14, %14, mask; setp.eq.and.u32 pr, ri, 15, pa; @pr xor.b32 %15, %15, mask; }" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]), "+r"(a[6]), "+r"(a[7]), "+r"(a[8]), "+r"(a[9]), "+r"(a[10]), "+r"(a[11]), "+r"(a[12]), "+r"(a[13]), "+r"(a[14]), "+r"(a[15]) : "r"(r),"r"(xr),"r"(lane),"r"(target),"r"(hm));\n}\n\ntemplate <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>\n__global__ void __launch_bounds__(WR * WK * 32, ((V >> 12) & 7) ? ((V >> 12) & 7) : (XS == 2 && WR * WK * 32 < 512 ? 512 / (WR * WK * 32) : 1)) gv_predxor(G p) {\n  static_assert((FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 && S == 1 && RT == 1 && XS == 0 && V == 3) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 1 && WK == 4 && KU == 16 && S == 1 && RT == 1 && XS == 2 && V == 1) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1), "GVpredxor only seven reviewed format1 templates");\n  // pw14 probes only (never registered as paths): V bits 9-11 = ladder level LAD (1: W loads only, 2: + x loads,\n  // 3: + decode, 4: + mma; no reduction / store); bits 12-14 = __launch_bounds__ minBlocks override (register cap).\n  constexpr int LAD = (V >> 9) & 7;\n  constexpr bool LX = LAD != 1, LDEC = LAD == 0 || LAD >= 3, LMMA = LAD == 0 || LAD == 4;\n  uint32_t sk = 0;\n  constexpr bool C12 = FMT & 1, HL = FMT == 2 || FMT == 3, CE = FMT == 4;\n  constexpr int NL = CE ? 2 : (C12 ? 3 : 4), NA = HL ? 2 : 1, NW = WR * WK, NT = NW * 32, NI = WR * RT * MT * 32, CH = WK * KU, TK = MT * 8;\n  constexpr int NC = (MT * RT * NA >= 2 || (CE && ((V >> 24) & 1))) ? 1 : 2, XB = XS ? 1 : ST;  // pw20 lite: one accumulator set (register budget)  // XS 2: x straight from global at use (L1), no ring\n  using O = typename std::conditional<HL, float, __nv_bfloat16>::type;\n  extern __shared__ __align__(16) uint8_t smem[];\n  float4* red = (float4*)(smem + (XS == 1 ? CH * TK * 128 : 0));\n  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;\n  constexpr bool XZ = ((V >> 29) & 1) != 0;  // P1 (V bit 29): grid.z plane 0 = zeroer CTAs (one per tile), the K splits follow\n  const int bz = blockIdx.x, bx = blockIdx.y, by = (int)blockIdx.z - (XZ ? 1 : 0), GX = gridDim.y;\n  if constexpr (XZ) {\n    if (by < 0) {  // dispatched first (lowest z): zero this tile of the output, publish, exit; no W, no x\n      O* o = (O*)p.out + (size_t)bz * TK * p.N + bx * WR * RT * 16;\n      const int R = WR * RT * 16, mm = min(TK, p.m - bz * TK);\n      for (int i = threadIdx.x; i < mm * R; i += WR * WK * 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n      __threadfence(); __syncthreads();\n      if (threadIdx.x == 0) atomicAdd(p.cnt + 2 * (bz * GX + bx) + 1, 1);\n      return;\n    }\n  }\n  p.x += (size_t)bz * TK * p.K; p.out = (uint8_t*)p.out + (size_t)bz * TK * p.N * sizeof(O); p.m = min(TK, p.m - bz * TK);\n  const int cb = by * CH, c0 = cb + wk * KU, row0 = bx * WR * RT * 16;\n  const size_t wo = ((size_t)(bx * WR + wr) * RT * p.KC + c0) * (NL * 32) + lane, js = (size_t)p.KC * NL * 32;\n  const __nv_bfloat16* xp[MT];\n#pragma unroll\n  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;\n  uint4 wb[ST][RT][NA][NL], xb[XB][MT][2];\n  using L = GL<FMT, MT, WR, WK, KU, S, RT, XS, V>;\n  static_assert(KU % L::CU == 0, "chunks per slot must divide KU");\n  auto ld = [&](int s, int u) {\n    if constexpr (!L::BK) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n#pragma unroll\n        for (int i = 0; i < NL; i++) wb[s][j][h][i] = gnc((h ? p.W2 : p.W) + wo + j * js + (u * NL + i) * 32);\n    }\n    if (!XS && LX) {\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xb[s % XB][n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n  };\n  uint32_t bbar = 0, bring = 0;\n  auto bissue = [&](int slot, int grp) {  // lane 0 only: fill one slot with slot-group grp (CU chunks per row tile / matrix)\n    const uint32_t bar = bbar + slot * 8;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "n"(L::SB) : "memory");\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++)\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                     :: "r"(bring + slot * L::SB + (j * NA + h) * L::CU * NL * 512),\n                        "l"((h ? p.W2 : p.W) + (wo - lane) + j * js + (size_t)grp * L::CU * NL * 32), "n"(L::CU * NL * 512), "r"(bar) : "memory");\n  };\n  if constexpr (L::BK) {\n    const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    bbar = s0 + w * L::NS * 8;\n    bring = s0 + L::BAR + w * L::NS * L::SB;\n    if (lane == 0) {\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(bbar + k * 8));\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#pragma unroll\n      for (int k = 0; k < L::NS; k++) bissue(k, k);\n    }\n    __syncwarp();\n  }\n  int tk = 0;\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // P1 (V bit 27): no memset node; the split-0 CTA of the tile zeroes it, then raises a flag\n    if (w == 0) {\n      const int tile = bz * GX + bx, R = WR * RT * 16;\n      if (lane == 0) tk = atomicAdd(p.cnt + 2 * tile, 1);\n      if (by == 0 && !XZ) {\n        O* o = (O*)p.out + row0;\n        for (int i = lane; i < p.m * R; i += 32) sto(o + (size_t)(i / R) * p.N + i % R, 0.f);\n        __threadfence(); __syncwarp();\n        if (lane == 0) atomicAdd(p.cnt + 2 * tile + 1, 1);\n      }\n    }\n  }\n#pragma unroll\n  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);\n  CeS ceb[CE ? L::CK : 1];\n  uint32_t cP = 0u, crl = 0u, clut = 0u, ct0 = 0u, ct1 = 0u;\n  const uint8_t* cgs = nullptr;\n  if constexpr (CE) {  // pw18: segment start, ring prologue (3 issue rounds, one commit group each), LUT + length table\n#pragma unroll\n    for (int s = 0; s < L::CK; s++) ceb[s] = CeS{0u, 0u, 0u, 0u, 0u, 0u};\n    const uint32_t gw = (uint32_t)((by * GX + bx) * NW + w);\n    const uint32_t* soff = (const uint32_t*)(((uint64_t)p.U1 << 32) | p.U0);\n    const uint32_t s0 = __ldg(soff + gw);\n    cP = (__ldg(soff + gw + 1) - s0) / (32u * L::CK);\n    cgs = (const uint8_t*)p.W2 + ((size_t)s0 + lane) * 4;  // word 0 of this lane, substream 0 (substream s: + s * P * 128 B)\n    const uint32_t cs00 = (uint32_t)__cvta_generic_to_shared(smem) + L::SLAB + L::REDB;\n    const uint32_t cs0 = (cs00 + L::CAL - 1u) & ~(uint32_t)(L::CAL - 1);  // ring_s | slot offset needs ES * 128 alignment\n    crl = cs0 + (w * 32 * L::CED + lane) * 4;\n    clut = cs0 + NW * 32 * L::CED * 4 + (((V >> 20) & 1) ? lane * 4 : 0);\n    const uint32_t* gl = (const uint32_t*)(((uint64_t)p.T1 << 32) | p.T0);\n    ct0 = __ldg(gl + 256); ct1 = __ldg(gl + 257);\n#pragma unroll\n    for (int k = 0; k < 3; k++) {\n#pragma unroll\n      for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n    }\n    uint32_t* sl = (uint32_t*)(smem + L::SLAB + L::REDB + (cs0 - cs00) + NW * 32 * L::CED * 4);\n    constexpr int NE = (256 + NT - 1) / NT;  // LUT entries per thread: all loads in flight at once, then the stores\n    uint32_t lv[NE];\n#pragma unroll\n    for (int k = 0; k < NE; k++) lv[k] = threadIdx.x + k * NT < 256 ? __ldg(gl + threadIdx.x + k * NT) : 0u;\n#pragma unroll\n    for (int k = 0; k < NE; k++) {\n      const int x = threadIdx.x + k * NT;\n      if (x < 256) {\n        if constexpr (((V >> 20) & 1) != 0) {  // entry x for lane l at word 32 x + l: 8 x 16 B per entry\n#pragma unroll\n          for (int q = 0; q < 8; q++) ((uint4*)(sl + x * 32))[q] = make_uint4(lv[k], lv[k], lv[k], lv[k]);\n        } else sl[x] = lv[k];\n      }\n    }\n    __syncthreads();\n  }\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem);\n  if (XS == 1) {\n    for (int e = threadIdx.x; e < CH * TK * 8; e += NT) {\n      const int s8 = e & 7, tok = (e >> 3) % TK, ch = e / (TK * 8);\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(sb + ((ch * TK + tok) * 8 + (s8 ^ (tok & 7))) * 16),\n                   "l"(p.x + (size_t)min(tok, p.m - 1) * p.K + (cb + ch) * 64 + s8 * 8));\n    }\n    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");\n  }\n  uint32_t e = ~0u, nx = ~0u;\n  int ep = 0;\n  if ((C12 || CE) && LDEC) { e = p.esc[((size_t)(by * GX + bx) * NW + w) * 32 + lane]; nx = __shfl_sync(~0u, e, 0); }\n  if (XS == 1) __syncthreads();\n  float acc[RT][MT][NC][4];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++)\n#pragma unroll\n      for (int c = 0; c < NC; c++) acc[j][n][c][0] = acc[j][n][c][1] = acc[j][n][c][2] = acc[j][n][c][3] = 0.f;\n  auto step = [&](const int u, const int s) {\n    if constexpr (CE && ((V >> 24) & 1)) {  // pw20 lite (V bit 24): K = 1, decode and consume one k16 step at a time\n      static_assert(RT == 1 && NA == 1 && XS != 1 && L::CK == 1, "pw20 lite path: RT 1, one substream, x not in a slab");\n      ce_issue<L::CES, 4>(ceb[0], cP, cgs, crl);\n      asm volatile("cp.async.commit_group;\\n" ::: "memory");\n      asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n      const uint4 q0 = wb[s][0][0][0], q1 = wb[s][0][0][1];\n      uint32_t B[MT][8];\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        uint4 b0, b1;\n        if (XS == 2) { b0 = gxp<(V >> 15) & 3>(xp[n] + u * 64); b1 = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n        else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n        B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n      }\n      if (u + ST < KU) ld(s, u + ST);\n      const uint32_t Lw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};\n#pragma unroll\n      for (int jj = 0; jj < 4; jj++) {\n        uint32_t A4[4];\n        ce_step1<L::CES, ((V >> 20) & 1) ? 7 : 2>(ceb[0], clut, crl, ct0, ct1, Lw[2 * jj], Lw[2 * jj + 1], jj, A4);\n        uint32_t n3 = nx;  // this unit\'s escape run (warp-uniform), applied to step jj\'s registers\n        int e3 = ep;\n        while ((n3 >> 20) == (uint32_t)u) {\n          if (lane == (int)((n3 >> 15) & 31) && (int)((n3 >> 13) & 3) == jj) {\n            const uint32_t r = (n3 >> 11) & 3, xr = (n3 & 0xffu) << (7 + ((n3 >> 10) & 1) * 16);\n#pragma unroll\n            for (int i = 0; i < 4; i++) if (i == (int)r) A4[i] ^= xr;\n          }\n          n3 = ++e3 < 32 ? __shfl_sync(~0u, e, e3) : ~0u;\n        }\n        if (jj == 3) { nx = n3; ep = e3; }\n#pragma unroll\n        for (int n = 0; n < MT; n++) hmma(acc[0][n][jj % NC], A4, B[n][2 * jj], B[n][2 * jj + 1]);\n      }\n      return;\n    }\n    uint32_t A[RT][NA][16], B[MT][8];\n    uint4 xd[XS == 2 ? MT : 1][2];\n    if (XS == 2 && LX && !((V >> 25) & 1)) {  // pw21: the router token loop loads x at use\n#pragma unroll\n      for (int n = 0; n < MT; n++) { xd[n][0] = gxp<(V >> 15) & 3>(xp[n] + u * 64); xd[n][1] = gxp<(V >> 15) & 3>(xp[n] + u * 64 + 8); }\n    }\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int h = 0; h < NA; h++) {\n        uint4 qv[NL];\n        if constexpr (L::BK) {\n          const int grp = u / L::CU, ci = u % L::CU, slot = grp % L::NS;\n          if (ci == 0 && j == 0 && h == 0) gxwait(bbar + slot * 8, (grp / L::NS) & 1);\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = lds4(bring + slot * L::SB + ((j * NA + h) * L::CU + ci) * NL * 512 + i * 512 + lane * 16);\n        } else {\n#pragma unroll\n          for (int i = 0; i < NL; i++) qv[i] = wb[s][j][h][i];\n        }\n        const uint4* q = qv;\n        if constexpr (!LDEC) {  // ladder L0/L1: consume the W words with a cheap XOR, no decode\n#pragma unroll\n          for (int i = 0; i < NL; i++) sk ^= q[i].x ^ q[i].y ^ q[i].z ^ q[i].w;\n        } else if constexpr (CE) {  // pw18: one issue round + commit per unit (u, j); the words this unit reads have landed\n#pragma unroll\n          for (int s = 0; s < L::CK; s++) ce_issue<L::CES, 4 / L::CK>(ceb[s], cP, cgs + (size_t)s * cP * 128, crl + s * L::CES * 128);\n          asm volatile("cp.async.commit_group;\\n" ::: "memory");\n          asm volatile("cp.async.wait_group 2;\\n" ::: "memory");\n          ce_unit<L::CES, ((V >> 20) & 1) ? 7 : 2, L::CK>(ceb, clut, crl, ct0, ct1, q[0], q[1], A[j][h]);\n        } else if (C12) {\n          const uint32_t T0 = h ? p.U0 : p.T0, T1 = h ? p.U1 : p.T1;\n          if (V & 1) {\n            dec1(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec1(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec1(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec1(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          } else {\n            dec0(q[0].x, q[0].y, q[2].x, T0, T1, A[j][h]); dec0(q[0].z, q[0].w, q[2].y, T0, T1, A[j][h] + 4);\n            dec0(q[1].x, q[1].y, q[2].z, T0, T1, A[j][h] + 8); dec0(q[1].z, q[1].w, q[2].w, T0, T1, A[j][h] + 12);\n          }\n        } else {\n#pragma unroll\n          for (int i = 0; i < 4; i++) { A[j][h][4 * i] = q[i].x; A[j][h][4 * i + 1] = q[i].y; A[j][h][4 * i + 2] = q[i].z; A[j][h][4 * i + 3] = q[i].w; }\n        }\n      }\n    if constexpr (((V >> 25) & 1) != 0) {  // pw21 router m=128/256 (V bit 25): the decoded W chunk (hi + lo) in registers\n      // multiplies every n8 token tile of the CTA in turn; tile n\'s x fragment is loaded at use (ld.global.nc, L1 shared\n      // by the CTA\'s row-tile warps); one accumulator per (row tile, token tile)\n      static_assert(XS == 2 && !L::BK, "token loop: x at use, register W ring");\n      if (u + ST < KU) ld(s, u + ST);\n      if ((C12 || CE) && LDEC) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n          while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n            if (lane == (int)((nx >> 15) & 31)) {\n              const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n#pragma unroll\n              for (int h = 0; h < NA; h++)\n#pragma unroll\n                for (int i = 0; i < 16; i++) if (i == (int)r && h == (int)hm) A[j][h][i] ^= xr;\n            }\n            nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n          }\n      }\n#pragma unroll\n      for (int n = 0; n < MT; n++) {\n        const __nv_bfloat16* xq = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + (c0 + u) * 64 + t * 16;\n        const uint4 b0 = gx(xq), b1 = gx(xq + 8);\n        const uint32_t Bq[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n#pragma unroll\n        for (int q = 0; q < 4; q++)\n#pragma unroll\n          for (int j = 0; j < RT; j++)\n#pragma unroll\n            for (int h = 0; h < NA; h++) hmma(acc[j][n][0], A[j][h] + 4 * q, Bq[2 * q], Bq[2 * q + 1]);\n      }\n      return;\n    }\n    if constexpr (L::BK) {  // the slot\'s last chunk is decoded into registers: refill it with the group NS ahead\n      const int grp = u / L::CU;\n      if (u % L::CU == L::CU - 1 && grp + L::NS < L::G) {\n        __syncwarp();\n        if (lane == 0) {\n          if constexpr (!(V & 256)) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // V bit 8: no proxy fence\n          bissue(grp % L::NS, grp + L::NS);\n        }\n      }\n    }\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      uint4 b0, b1;\n      if (XS == 1) {\n        const uint32_t a = sb + ((wk * KU + u) * TK + n * 8 + g) * 128;\n        b0 = lds4(a + (((2 * t) ^ g) << 4)); b1 = lds4(a + (((2 * t + 1) ^ g) << 4));\n      } else if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }\n      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }\n      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;\n    }\n    if constexpr (LAD == 2 || LAD == 3) {  // ladder L1/L2: consume x (and the decoded A) instead of the mma\n#pragma unroll\n      for (int n = 0; n < MT; n++)\n#pragma unroll\n        for (int i = 0; i < 8; i++) sk ^= B[n][i];\n      if constexpr (LAD == 3) {\n#pragma unroll\n        for (int j = 0; j < RT; j++)\n#pragma unroll\n          for (int h = 0; h < NA; h++)\n#pragma unroll\n            for (int i = 0; i < 16; i++) sk ^= A[j][h][i];\n      }\n    }\n    if (u + ST < KU) ld(s, u + ST);\n    if ((C12 || CE) && LDEC) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n        while ((nx >> 20) == (uint32_t)(u * RT + j)) {\n          const uint32_t r = (nx >> 11) & 15, hm = (nx >> 9) & 1, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);\n          gv_fix_pred(A[j][0],r,xr,lane,(nx>>15)&31,hm);\n          nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;\n        }\n    }\n    if constexpr (LMMA) {\n#pragma unroll\n    for (int q = 0; q < 4; q++)\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int h = 0; h < NA; h++) hmma(acc[j][n][(q * NA + h) % NC], A[j][h] + 4 * q, B[n][2 * q], B[n][2 * q + 1]);\n    }\n  };\n  if (V & 2) {  // rolled: small code (cold instruction fetch), no cross-group load hoisting\n#pragma unroll 1\n    for (int u0 = 0; u0 < KU; u0 += ST)\n#pragma unroll\n      for (int s = 0; s < ST; s++) if (u0 + s < KU) step(u0 + s, s);\n  } else {\n#pragma unroll\n    for (int u = 0; u < KU; u++) step(u, u % ST);\n  }\n  if constexpr (LAD != 0) {  // ladder: keep the work alive with a store that never happens in practice, then exit\n    if constexpr (LAD == 4) {\n#pragma unroll\n      for (int j = 0; j < RT; j++)\n#pragma unroll\n        for (int n = 0; n < MT; n++)\n#pragma unroll\n          for (int c = 0; c < NC; c++) sk ^= __float_as_uint(acc[j][n][c][0]) ^ __float_as_uint(acc[j][n][c][1]) ^ __float_as_uint(acc[j][n][c][2]) ^ __float_as_uint(acc[j][n][c][3]);\n    }\n    if (sk == (p.T0 ^ 0x9e3779b9u)) ((float*)p.ws)[threadIdx.x] = __uint_as_float(sk);\n    return;\n  }\n  float4 f[RT][MT];\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) {\n      f[j][n] = make_float4(acc[j][n][0][0], acc[j][n][0][1], acc[j][n][0][2], acc[j][n][0][3]);\n#pragma unroll\n      for (int c = 1; c < NC; c++) add4(f[j][n], make_float4(acc[j][n][c][0], acc[j][n][c][1], acc[j][n][c][2], acc[j][n][c][3]));\n    }\n  if (WK == 1 && S == 1) {\n#pragma unroll\n    for (int j = 0; j < RT; j++)\n#pragma unroll\n      for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit<O>(p, ((wr * RT + j) * MT + n) * 32 + lane, row0, f[j][n], MT);\n    return;\n  }\n  float4* cs = red + WK * NI;\n#pragma unroll\n  for (int j = 0; j < RT; j++)\n#pragma unroll\n    for (int n = 0; n < MT; n++) red[wk * NI + ((wr * RT + j) * MT + n) * 32 + lane] = f[j][n];\n  if constexpr (((V >> 27) & 1) != 0 || XZ) {  // acquire-poll the tile\'s zero flag (H100 probe: 0.35 us under volatile + fence)\n    if (threadIdx.x == 0) {\n      const int* fl = p.cnt + 2 * (bz * GX + bx) + 1, tgt = tk / S + 1;\n      unsigned spins_ = 0;  // critic (pw27h): bounded wait; a stuck zeroer aborts visibly instead of hanging to the timeout\n      while (true) { int v_; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(v_) : "l"(fl) : "memory"); if (v_ >= tgt) break; if (++spins_ > (1u << 24)) asm volatile("trap;"); }\n    }\n  }\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  if constexpr (((V >> 28) & 1) != 0) asm volatile("griddepcontrol.wait;\\n" ::: "memory");  // P1 (V bit 28): PDL zero kernel done\n#endif\n  __syncthreads();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = red[idx];\n#pragma unroll\n    for (int q = 1; q < WK; q++) add4(v, red[q * NI + idx]);\n    if (S == 1) emit<O>(p, idx, row0, v, MT);\n    else if constexpr (((V >> 26) & 15) != 0) redemit<O>(p, idx, row0, v, MT);  // pw27: K split reduced by red.add, no cluster\n    else {\n      cs[idx] = v;\n      if constexpr ((V & 4) != 0) __stcg(p.ws + ((size_t)(bz * GX + bx) * S + by) * NI + idx, v);  // pw11 (B): partial to its ws slot\n    }\n  }\n  if (S == 1) return;\n  if constexpr (((V >> 26) & 15) != 0) return;\n  if constexpr ((V & 4) != 0) {  // pw11 (B): no cluster; the last-arriving CTA of the n-block sums the KS partials from L2\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // release this thread\'s partial stores (lighter than __threadfence\'s fence.sc)\n    __syncthreads();\n    __shared__ int gxlast;\n    if (threadIdx.x == 0) gxlast = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n    __syncthreads();\n    if (!gxlast) return;\n    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");  // acquire the other CTAs\' partials\n    const float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n    for (int idx = threadIdx.x; idx < NI; idx += NT) {\n      if (!live(idx, MT, p.m)) continue;\n      float4 v = cs[idx];\n#pragma unroll\n      for (int q = 0; q < S; q++) if (q != by) add4(v, __ldcg(wsp + q * NI + idx));\n      emit<O>(p, idx, row0, v, MT);\n    }\n    if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;  // self-cleaning for graph replay\n  } else {\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n  uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n  constexpr int PER = (NI + S - 1) / S;\n  const uint32_t ca = (uint32_t)__cvta_generic_to_shared(cs);\n  for (int idx = rk * PER + threadIdx.x; idx < min(NI, (int)(rk + 1) * PER); idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v[S];\n#pragma unroll\n    for (int q = 0; q < S; q++) {\n      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(ca + idx * 16), "r"(q));\n      asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\\n" : "=f"(v[q].x), "=f"(v[q].y), "=f"(v[q].z), "=f"(v[q].w) : "r"(ra) : "memory");\n    }\n#pragma unroll\n    for (int q = 1; q < S; q++) add4(v[0], v[q]);\n    emit<O>(p, idx, row0, v[0], MT);\n  }\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n#else\n  float4* wsp = p.ws + (size_t)(bz * GX + bx) * S * NI;\n  for (int idx = threadIdx.x; idx < NI; idx += NT) wsp[by * NI + idx] = cs[idx];\n  __threadfence();\n  __syncthreads();\n  __shared__ int last;\n  if (threadIdx.x == 0) last = atomicAdd(p.cnt + bz * GX + bx, 1) == S - 1;\n  __syncthreads();\n  if (!last) return;\n  __threadfence();\n  for (int idx = threadIdx.x; idx < NI; idx += NT) {\n    if (!live(idx, MT, p.m)) continue;\n    float4 v = __ldcg(wsp + idx);\n    for (int q = 1; q < S; q++) add4(v, __ldcg(wsp + q * NI + idx));\n    emit<O>(p, idx, row0, v, MT);\n  }\n  if (threadIdx.x == 0) p.cnt[bz * GX + bx] = 0;\n#endif\n  }\n}\n\n\n__global__ void p1zero(uint4* o, int n16) {  // P1 (V bit 28): the PDL primary, lets the gv grid launch at once\n#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n  asm volatile("griddepcontrol.launch_dependents;\\n");\n#endif\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) o[i] = make_uint4(0u, 0u, 0u, 0u);\n}\ntemplate <int FMT, int MT, int ST, int WR, int WK, int KU, int S, int RT, int XS, int V>\nstatic int64_t gvl(const G& p, cudaStream_t st, int occ) {\n  constexpr int NI = WR * RT * MT * 32;\n  auto k = gv<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;\n  if constexpr ((FMT == 1 && MT == 1 && ST == 1 && WR == 2 && WK == 16 && KU == 8 && S == 1 && RT == 1 && XS == 0 && V == 3) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 0) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 2 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1) ||\n      (FMT == 1 && MT == 2 && ST == 2 && WR == 1 && WK == 4 && KU == 16 && S == 1 && RT == 1 && XS == 2 && V == 1) ||\n      (FMT == 1 && MT == 1 && ST == 2 && WR == 1 && WK == 8 && KU == 16 && S == 1 && RT == 1 && XS == 0 && V == 1)) {\n    const bool pooler = p.N == 4096 && p.K == 8192 && ((MT == 1 && (p.m == 1 || p.m == 8)) || (MT == 2 && p.m == 16));\n    const bool unpooler = MT == 2 && p.N == 8192 && p.K == 4096 && p.m == 16;\n    if (pooler || unpooler) k = gv_predxor<FMT, MT, ST, WR, WK, KU, S, RT, XS, V>;\n  }\n  if (p.N % (16 * WR * RT) || p.K != S * WK * KU * 64 || p.m < 1) return -1;\n  const size_t sm = (XS == 1 ? (size_t)WK * KU * MT * 8 * 128 : 0) + ((WK > 1 || S > 1) ? (size_t)(WK + 1) * NI * 16 : 0)\n                  + (size_t)(GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::BAR + GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::RING)\n                  + (size_t)(GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::CLUT + GL<FMT, MT, WR, WK, KU, S, RT, XS, V>::CRING);\n  static bool once = false;\n  if (!once) {\n    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    if ((V >> 17) & 1) { cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 0); cudaGetLastError(); }  // pw16\n    if (S > 8) { cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaGetLastError(); }\n    once = true;\n  }\n  static int cc = 0;\n  if (!cc) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev); }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((p.m + 8 * MT - 1) / (8 * MT), p.N / (16 * WR * RT), S + (((V >> 29) & 1) ? 1 : 0)); cfg.blockDim = dim3(WR * WK * 32); cfg.dynamicSmemBytes = sm; cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  const bool clu = S > 1 && cc >= 9 && !(V & 4) && !((V >> 26) & 15);  // pw11: V bit 2 = global last-arriver reduction, no cluster\n  if (occ == 2) { cudaFuncAttributes fa; if (cudaFuncGetAttributes(&fa, k) != cudaSuccess) { cudaGetLastError(); return -1; } return fa.numRegs; }  // pw14\n  if (occ) {  // pw11: how many CTAs of this launch can be co-resident (clusters: cudaOccupancyMaxActiveClusters)\n    int n = 0;\n    if (clu) {\n      at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1;\n      if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) { cudaGetLastError(); return -1; }\n      return (int64_t)n * S;\n    }\n    int dev, sms; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, WR * WK * 32, sm) != cudaSuccess) { cudaGetLastError(); return -1; }\n    return (int64_t)n * sms;\n  }\n  if (clu) { at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = S; cfg.attrs = at; cfg.numAttrs = 1; }\n  if constexpr (((V >> 28) & 1) != 0) {\n    const int n16 = (int)(((size_t)p.m * p.N * sizeof(typename std::conditional<FMT == 2 || FMT == 3, float, __nv_bfloat16>::type)) / 16);\n    p1zero<<<(n16 + 255) / 256 < 8 ? (n16 + 255) / 256 : 8, 256, 0, st>>>((uint4*)p.out, n16);\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; cfg.attrs = at; cfg.numAttrs = 1;\n  }\n  const cudaError_t r = cudaLaunchKernelEx(&cfg, k, p);\n  if (r != cudaSuccess) cudaGetLastError();\n  return (int64_t)r;\n}\n\n// FP32 router, small m: CTA = R full rows (no cross-CTA reduction), 512 threads split K, fp32 weights read once\ntemplate <int M, int R, int NT = 512>\n__global__ void __launch_bounds__(NT) rr(const float4* W, const __nv_bfloat16* x, float* out, int m, int N, int K) {\n  __shared__ float red[NT / 32][R * M];\n  const int t = threadIdx.x, lane = t & 31, w = t >> 5, K4 = K >> 2, row0 = blockIdx.x * R;\n  constexpr int NI = 2048 / NT;  // float4 per thread per row (K = 8192)\n  float4 wv[R][NI];\n#pragma unroll\n  for (int r = 0; r < R; r++)\n#pragma unroll\n    for (int i = 0; i < NI; i++) { const uint4 u = gnc(W + (size_t)(row0 + r) * K4 + t + i * NT); wv[r][i] = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w)); }\n  float acc[R][M];\n#pragma unroll\n  for (int r = 0; r < R; r++)\n#pragma unroll\n    for (int q = 0; q < M; q++) acc[r][q] = 0.f;\n#pragma unroll\n  for (int i = 0; i < NI; i++)\n#pragma unroll\n    for (int q = 0; q < M; q++) {\n      if (q < m) {\n        const uint2 xv = __ldg((const uint2*)(x + (size_t)q * K) + t + i * NT);\n        const float2 a = __bfloat1622float2(*(const __nv_bfloat162*)&xv.x), b = __bfloat1622float2(*(const __nv_bfloat162*)&xv.y);\n#pragma unroll\n        for (int r = 0; r < R; r++) acc[r][q] = fmaf(wv[r][i].w, b.y, fmaf(wv[r][i].z, b.x, fmaf(wv[r][i].y, a.y, fmaf(wv[r][i].x, a.x, acc[r][q]))));\n      }\n    }\n#pragma unroll\n  for (int r = 0; r < R; r++)\n#pragma unroll\n    for (int q = 0; q < M; q++) {\n      float v = acc[r][q];\n#pragma unroll\n      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);\n      if (lane == 0) red[w][r * M + q] = v;\n    }\n  __syncthreads();\n  if (t < R * M && t % M < m) {\n    float v = 0.f;\n#pragma unroll\n    for (int i = 0; i < NT / 32; i++) v += red[i][t];\n    out[(size_t)(t % M) * N + row0 + t / M] = v;\n  }\n}\n\n// ---------------------------------------------------------------- pw22: router m = 128 / 256 as a split-K GEMM\n// out[tok][n] (fp32) = sum_k x[tok][k] (hi[n][k] + lo[n][k]), hi / lo = the BF16 split of the FP32 router weights, both\n// products accumulated in fp32 by the same mma.sync (as SGLang above 8 tokens). CTA (n tile of BN, K split of KR, token\n// block of 128): every x row slice (128 x KR) and hi / lo row slice (BN x KR) is requested up front with 16-B cp.async\n// into XOR-swizzled smem (16-B chunk c of row r at r*KR*2 + ((c ^ (r & 7)) << 4): ldmatrix rows hit distinct banks),\n// one wait, then KR/16 k16 steps of ldmatrix.x4 + mma.sync m16n8k16 (A = x rows, B = W rows: both K-major). 8 warps:\n// warp w owns tokens 32 (w & 3) .. +31 and n 0.5 BN (w >> 2) .. +0.5 BN. Rows >= m are zero-filled (src-size 0).\n// RED 0: red.global.add.v2.f32 into an output zeroed by the caller (a memset node in the same graph);\n// RED 1: fp32 partial to a workspace slot, per-(token block, n tile) counter, the last arriving CTA sums the KS slots.\n__device__ __forceinline__ void rs_cpa(uint32_t dst, const void* src, uint32_t sz) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");\n}\n__device__ __forceinline__ void rs_ldm4(uint32_t a, uint32_t* r) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));\n}\n__device__ __forceinline__ void rs_red2(float* a, float x, float y) {\n  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\\n" :: "l"(a), "f"(x), "f"(y) : "memory");\n}\ntemplate <int BN, int KR, int RED>\n__global__ void __launch_bounds__(256, 1) rsk(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,\n                                            float4* ws, int* cnt, int m, int N, int K) {\n  constexpr int TOK = 128, CH = KR / 8, WN = BN / 2, NT8 = WN / 8, RB = KR * 2;\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOK * RB, sl = sh + BN * RB;\n  const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;\n  const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOK;\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n  for (int i = tid; i < TOK * CH; i += 256) {\n    const int r = i / CH, c = i - r * CH, tok = t0 + r;\n    rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);\n  }\n  for (int i = tid; i < BN * CH; i += 256) {\n    const int r = i / CH, c = i - r * CH;\n    const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;\n    const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);\n    rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);\n  }\n  asm volatile("cp.async.commit_group;\\ncp.async.wait_all;\\n" ::: "memory");\n  __syncthreads();\n  const int wt = w & 3, wn = w >> 2;\n  float acc[2][NT8][4];\n#pragma unroll\n  for (int i = 0; i < 2; i++)\n#pragma unroll\n    for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;\n  const int ar = lane & 15, ac = lane >> 4;                 // A: row (lane & 15) of the m16 tile, k chunk + (lane >> 4)\n  const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;  // B: n row of the n16 pair, k chunk + (j & 1)\n#pragma unroll 4\n  for (int q = 0; q < KR / 16; q++) {\n    uint32_t a[2][4];\n#pragma unroll\n    for (int mi = 0; mi < 2; mi++) {\n      const int r = wt * 32 + mi * 16 + ar, c = 2 * q + ac;\n      rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);\n    }\n#pragma unroll\n    for (int h = 0; h < 2; h++)\n#pragma unroll\n      for (int nb = 0; nb < NT8 / 2; nb++) {\n        const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;\n        uint32_t b[4];\n        rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);\n#pragma unroll\n        for (int mi = 0; mi < 2; mi++) {\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n            : "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])\n            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n            : "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])\n            : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));\n        }\n      }\n  }\n  if constexpr (RED == 0) {\n#pragma unroll\n    for (int mi = 0; mi < 2; mi++)\n#pragma unroll\n      for (int j = 0; j < NT8; j++) {\n        const int tok = t0 + wt * 32 + mi * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;\n        if (tok < m) rs_red2(out + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);\n        if (tok + 8 < m) rs_red2(out + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);\n      }\n  } else {\n    constexpr int NF = 2 * NT8 * 32 * 8;  // float4 fragments per CTA partial (8 warps)\n    float4* slot = ws + ((size_t)(tb * NTL + nt) * KS + ks) * NF;\n#pragma unroll\n    for (int mi = 0; mi < 2; mi++)\n#pragma unroll\n      for (int j = 0; j < NT8; j++) __stcg(slot + ((w * 2 + mi) * NT8 + j) * 32 + lane, make_float4(acc[mi][j][0], acc[mi][j][1], acc[mi][j][2], acc[mi][j][3]));\n    __threadfence();\n    __syncthreads();\n    __shared__ int last;\n    if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;\n    __syncthreads();\n    if (!last) return;\n    __threadfence();\n    const float4* base = ws + (size_t)(tb * NTL + nt) * KS * NF;\n    for (int i = tid; i < NF; i += 256) {\n      float4 v = __ldcg(base + i);\n      for (int k2 = 1; k2 < KS; k2++) { const float4 u = __ldcg(base + (size_t)k2 * NF + i); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }\n      const int l = i & 31, f = i >> 5, j = f % NT8, mi = (f / NT8) & 1, ww = f / NT8 / 2;\n      const int tok = t0 + (ww & 3) * 32 + mi * 16 + (l >> 2), n = n0 + (ww >> 2) * WN + j * 8 + 2 * (l & 3);\n      if (tok < m) { out[(size_t)tok * N + n] = v.x; out[(size_t)tok * N + n + 1] = v.y; }\n      if (tok + 8 < m) { out[(size_t)(tok + 8) * N + n] = v.z; out[(size_t)(tok + 8) * N + n + 1] = v.w; }\n    }\n    if (tid == 0) cnt[tb * NTL + nt] = 0;  // self-cleaning for graph replay\n  }\n}\n// ---------------------------------------------------------------- pw23: pipelined router split-K (rsk2)\n// rsk with (1) the K slice loaded in NSTG commit groups, all issued up front; stage s is multiplied after\n// cp.async.wait_group(NSTG - 1 - s) + a CTA barrier, so the mma of stage s overlaps the landing of s + 1 ..;\n// (2) TOKS = 128 or 256 tokens per CTA: at m = 256 one CTA holds both 128-token blocks and every ldmatrix\'d W fragment\n// feeds MI = TOKS / 64 m16 tiles per warp (the W chain is not doubled); (3) RED 0 = red.add into an output zeroed by a\n// memset node; RED 2 = red.add into a persistent fp32 workspace (zero at prepare), then per output tile a counter: the\n// CTA that completes the tile copies it ws -> out and re-zeroes its ws tile and the counter (self-cleaning).\ntemplate <int BN, int KR, int NSTG, int TOKS, int RED, int MINB>\n__global__ void __launch_bounds__(256, MINB) rsk2(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out,\n                                                 float* ws, int* cnt, int m, int N, int K) {\n  constexpr int CH = KR / 8, CS = CH / NSTG, WN = BN / 2, NT8 = WN / 8, RB = KR * 2, MI = TOKS / 64, QS = KR / 16 / NSTG;\n  static_assert(CH % NSTG == 0 && NT8 % 2 == 0, "stages / n tiles");\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sx = (uint32_t)__cvta_generic_to_shared(smem), sh = sx + TOKS * RB, sl = sh + BN * RB;\n  const int nt = blockIdx.x, ks = blockIdx.y, tb = blockIdx.z, NTL = gridDim.x, KS = gridDim.y;\n  const int n0 = nt * BN, k0 = ks * KR, t0 = tb * TOKS;\n  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n#pragma unroll\n  for (int s = 0; s < NSTG; s++) {  // stage s = 16-B chunks [s CS, (s + 1) CS) of every row\n    for (int i = tid; i < TOKS * CS; i += 256) {\n      const int r = i / CS, c = s * CS + i - (i / CS) * CS, tok = t0 + r;\n      rs_cpa(sx + r * RB + ((c ^ (r & 7)) << 4), x + (size_t)min(tok, m - 1) * K + k0 + c * 8, tok < m ? 16u : 0u);\n    }\n    for (int i = tid; i < BN * CS; i += 256) {\n      const int r = i / CS, c = s * CS + i - (i / CS) * CS;\n      const size_t o = (size_t)(n0 + r) * K + k0 + c * 8;\n      const uint32_t d = r * RB + ((c ^ (r & 7)) << 4);\n      rs_cpa(sh + d, hi + o, 16u); rs_cpa(sl + d, lo + o, 16u);\n    }\n    asm volatile("cp.async.commit_group;\\n" ::: "memory");\n  }\n  const int wt = w & 3, wn = w >> 2;\n  float acc[MI][NT8][4];\n#pragma unroll\n  for (int i = 0; i < MI; i++)\n#pragma unroll\n    for (int j = 0; j < NT8; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;\n  const int ar = lane & 15, ac = lane >> 4;\n  const int bj = lane >> 3, br = (bj >> 1) * 8 + (lane & 7), bc = bj & 1;\n#pragma unroll\n  for (int s = 0; s < NSTG; s++) {\n    if (s == 0) asm volatile("cp.async.wait_group %0;\\n" :: "n"(NSTG - 1) : "memory");\n    else if (s == 1) asm volatile("cp.async.wait_group %0;\\n" :: "n"(NSTG > 1 ? NSTG - 2 : 0) : "memory");\n    else if (s == 2) asm volatile("cp.async.wait_group %0;\\n" :: "n"(NSTG > 2 ? NSTG - 3 : 0) : "memory");\n    else asm volatile("cp.async.wait_group 0;\\n" ::: "memory");\n    __syncthreads();\n#pragma unroll 2\n    for (int qq = 0; qq < QS; qq++) {\n      const int q = s * QS + qq;\n      uint32_t a[MI][4];\n#pragma unroll\n      for (int mi = 0; mi < MI; mi++) {  // warp wt owns tokens 32 wt .. of each 128-token block: mi = (block, m16)\n        const int r = (mi >> 1) * 128 + wt * 32 + (mi & 1) * 16 + ar, c = 2 * q + ac;\n        rs_ldm4(sx + r * RB + ((c ^ (r & 7)) << 4), a[mi]);\n      }\n#pragma unroll\n      for (int h = 0; h < 2; h++)\n#pragma unroll\n        for (int nb = 0; nb < NT8 / 2; nb++) {\n          const int r = wn * WN + nb * 16 + br, c = 2 * q + bc;\n          uint32_t b[4];\n          rs_ldm4((h ? sl : sh) + r * RB + ((c ^ (r & 7)) << 4), b);\n#pragma unroll\n          for (int mi = 0; mi < MI; mi++) {\n            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n              : "+f"(acc[mi][2 * nb][0]), "+f"(acc[mi][2 * nb][1]), "+f"(acc[mi][2 * nb][2]), "+f"(acc[mi][2 * nb][3])\n              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[0]), "r"(b[1]));\n            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n              : "+f"(acc[mi][2 * nb + 1][0]), "+f"(acc[mi][2 * nb + 1][1]), "+f"(acc[mi][2 * nb + 1][2]), "+f"(acc[mi][2 * nb + 1][3])\n              : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[2]), "r"(b[3]));\n          }\n        }\n    }\n  }\n  float* dst = RED == 0 ? out : ws;\n#pragma unroll\n  for (int mi = 0; mi < MI; mi++)\n#pragma unroll\n    for (int j = 0; j < NT8; j++) {\n      const int tok = t0 + (mi >> 1) * 128 + wt * 32 + (mi & 1) * 16 + g, n = n0 + wn * WN + j * 8 + 2 * t;\n      if (tok < m) rs_red2(dst + (size_t)tok * N + n, acc[mi][j][0], acc[mi][j][1]);\n      if (tok + 8 < m) rs_red2(dst + (size_t)(tok + 8) * N + n, acc[mi][j][2], acc[mi][j][3]);\n    }\n  if constexpr (RED == 2) {  // the CTA completing this (token block, n tile) copies it to out and re-zeroes it\n    __threadfence();\n    __syncthreads();\n    __shared__ int last;\n    if (tid == 0) last = atomicAdd(cnt + tb * NTL + nt, 1) == KS - 1;\n    __syncthreads();\n    if (!last) return;\n    __threadfence();\n    const int rows = min(TOKS, m - t0);\n    for (int i = tid; i < rows * (BN / 4); i += 256) {\n      const int r = i / (BN / 4), c4 = i - r * (BN / 4);\n      float4* src = (float4*)(ws + (size_t)(t0 + r) * N + n0) + c4;\n      const float4 v = __ldcg(src);\n      __stcg(src, make_float4(0.f, 0.f, 0.f, 0.f));\n      ((float4*)(out + (size_t)(t0 + r) * N + n0))[c4] = v;\n    }\n    if (tid == 0) cnt[tb * NTL + nt] = 0;\n  }\n}\ntemplate <int BN, int KR, int NSTG, int TOKS, int RED, int MINB>\nstatic int rs2_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float* ws, long long wsn, int* cnt, int cntn,\n                  int m, int N, int K, cudaStream_t st) {\n  constexpr int SM = (TOKS + 2 * BN) * KR * 2;\n  if (N % BN || K % KR || m < 1) return -4;\n  const int TB = (m + TOKS - 1) / TOKS, KS = K / KR, NTL = N / BN;\n  if (RED == 2 && ((long long)TB * TOKS * N > wsn || TB * NTL > cntn)) return -5;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(rsk2<BN, KR, NSTG, TOKS, RED, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  rsk2<BN, KR, NSTG, TOKS, RED, MINB><<<dim3(NTL, KS, TB), 256, SM, st>>>(x, hi, lo, out, ws, cnt, m, N, K);\n  return (int)cudaGetLastError();\n}\n// variant: 0 = pw22\'s rs64k32 (in-run reference); 5-11 = rsk2 (see RSP in the Python part)\ntemplate <int BN, int KR, int RED>\nstatic int rs_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float4* ws, long long wsn, int* cnt, int cntn,\n                 int m, int N, int K, cudaStream_t st) {\n  constexpr int SM = (128 + 2 * BN) * KR * 2;\n  if (N % BN || K % KR || m < 1) return -4;\n  const int TB = (m + 127) / 128, KS = K / KR, NTL = N / BN;\n  if (RED == 1 && ((long long)TB * NTL * KS * (BN / 16) * 2 * 32 * 8 > wsn || TB * NTL > cntn)) return -5;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(rsk<BN, KR, RED>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  rsk<BN, KR, RED><<<dim3(NTL, KS, TB), 256, SM, st>>>(x, hi, lo, out, ws, cnt, m, N, K);\n  return (int)cudaGetLastError();\n}\nint rs_launch(int v, const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, float4* ws, long long wsn, int* cnt, int cntn,\n              int m, int N, int K, cudaStream_t st) {\n  switch (v) {\n    case 0: return rs_go<64, 256, 0>(x, hi, lo, out, ws, wsn, cnt, cntn, m, N, K, st);\n    case 5: return rs2_go<64, 256, 4, 128, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 6: return rs2_go<64, 256, 2, 128, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 7: return rs2_go<64, 128, 2, 128, 0, 2>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 8: return rs2_go<64, 256, 4, 128, 2, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 9: return rs2_go<64, 256, 4, 256, 0, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 10: return rs2_go<64, 128, 2, 256, 0, 2>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n    case 11: return rs2_go<64, 256, 4, 256, 2, 1>(x, hi, lo, out, (float*)ws, wsn * 4, cnt, cntn, m, N, K, st);\n  }\n  return -2;\n}\n// ---------------------------------------------------------------- pw27 PROBE ladder for the 6-8 MB regime (no paths)\n// pr_ldg: G CTAs x 256 threads, every 16-B load of the CTA\'s share issued at launch (NL per thread, ld.global.nc\n// .L1::no_allocate), then RED 0: nothing; 1: 64 fp32 atomicAdds per CTA into a zeroed 8 KB output; 2: cluster-8 DSMEM\n// sum of 64 floats per CTA, rank 0 writes. pr_blk: G CTAs, one lane issues the CTA\'s share as CHK-byte cp.async.bulk\n// copies on one mbarrier at launch, then waits.\ntemplate <int NL, int RED>\n__global__ void __launch_bounds__(256) pr_ldg(const uint4* buf, long long n16, float* out, uint32_t* sink) {\n  const long long T = (long long)gridDim.x * 256, t = (long long)blockIdx.x * 256 + threadIdx.x;\n  uint4 v[NL];\n#pragma unroll\n  for (int i = 0; i < NL; i++) { const long long j = t + (long long)i * T; v[i] = j < n16 ? gnc(buf + j) : make_uint4(0u, 0u, 0u, 0u); }\n  uint32_t a = 0;\n#pragma unroll\n  for (int i = 0; i < NL; i++) a ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;\n  if constexpr (RED == 1) {\n    __shared__ uint32_t sa[256];\n    sa[threadIdx.x] = a;\n    __syncthreads();\n    if (threadIdx.x < 64) atomicAdd(out + (blockIdx.x * 64 + threadIdx.x) % 2048, (float)((sa[threadIdx.x] ^ sa[threadIdx.x + 64]) & 1u));\n  } else if constexpr (RED == 2) {\n    __shared__ float red[64];\n    __shared__ uint32_t sa[256];\n    sa[threadIdx.x] = a;\n    __syncthreads();\n    if (threadIdx.x < 64) red[threadIdx.x] = (float)((sa[threadIdx.x] ^ sa[threadIdx.x + 64]) & 1u);\n    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n    uint32_t rk; asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n    if (rk == 0 && threadIdx.x < 64) {\n      float s = 0.f;\n      const uint32_t la = (uint32_t)__cvta_generic_to_shared(red + threadIdx.x);\n#pragma unroll\n      for (int q = 0; q < 8; q++) {\n        uint32_t ra; float f;\n        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(la), "r"(q));\n        asm volatile("ld.shared::cluster.f32 %0, [%1];\\n" : "=f"(f) : "r"(ra) : "memory");\n        s += f;\n      }\n      out[(blockIdx.x / 8 * 64 + threadIdx.x) % 2048] = s;\n    }\n    asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n  }\n  if (a == 0x9e3779b9u) sink[blockIdx.x] = a;\n}\ntemplate <int CHK>\n__global__ void __launch_bounds__(32) pr_blk(const uint8_t* buf, long long per, uint32_t* sink) {\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem), bar = sb + (uint32_t)per;\n  if (threadIdx.x == 0) {\n    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\\n" :: "r"(bar));\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "r"((uint32_t)per) : "memory");\n    for (long long o = 0; o < per; o += CHK)\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   :: "r"(sb + (uint32_t)o), "l"(buf + blockIdx.x * per + o), "r"(CHK), "r"(bar) : "memory");\n  }\n  __syncwarp();\n  asm volatile("{\\n.reg .pred p;\\nPRB_W:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\\n@!p bra PRB_W;\\n}\\n" :: "r"(bar) : "memory");\n  uint32_t a; asm volatile("ld.shared.u32 %0, [%1];\\n" : "=r"(a) : "r"(sb + threadIdx.x * 4));\n  if (a == 0x9e3779b9u) sink[blockIdx.x] = a;\n}\n// kind: 0-3 ldg NL 16 / 8 / 4 / 2 (no reduction), 4 ldg NL 8 + red, 5 ldg NL 8 + cluster-8 DSMEM, 6 bulk 8 KB, 7 bulk 16 KB\nint pr_launch(int kind, int G, const void* buf, long long bytes, float* out, uint32_t* sink, cudaStream_t st) {\n  const long long n16 = bytes / 16;\n  switch (kind) {\n    case 0: pr_ldg<16, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 1: pr_ldg<8, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 2: pr_ldg<4, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 3: pr_ldg<2, 0><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 4: pr_ldg<8, 1><<<G, 256, 0, st>>>((const uint4*)buf, n16, out, sink); break;\n    case 5: {\n      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(G); cfg.blockDim = dim3(256); cfg.stream = st;\n      cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;\n      at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1;\n      if (cudaLaunchKernelEx(&cfg, pr_ldg<8, 2>, (const uint4*)buf, n16, out, sink) != cudaSuccess) { cudaGetLastError(); return -3; }\n      break;\n    }\n    case 6: case 7: {\n      const long long per = bytes / G;\n      const int chk = kind == 6 ? 8192 : 16384;\n      if (per % chk || per > 200 * 1024) return -4;\n      auto k = kind == 6 ? pr_blk<8192> : pr_blk<16384>;\n      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)per + 64) != cudaSuccess) { cudaGetLastError(); return -6; }\n      k<<<G, 32, (int)per + 64, st>>>((const uint8_t*)buf, per, sink);\n      break;\n    }\n    default: return -2;\n  }\n  return (int)cudaGetLastError();\n}\nint64_t rrrun(int64_t inst, torch::Tensor W, torch::Tensor x, torch::Tensor out) {\n  const int m = x.size(0), K = x.size(1), N = out.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const float4* w = (const float4*)W.data_ptr(); const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr(); float* o = out.data_ptr<float>();\n  if (K != 8192) return -1;\n  switch (inst) {\n    case 0: if (m > 1) return -1; rr<1, 1><<<N, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 1: if (m > 1) return -1; rr<1, 2><<<N / 2, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 2: if (m > 8) return -1; rr<8, 2><<<N / 2, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 3: if (m > 8) return -1; rr<8, 4><<<N / 4, 512, 0, st>>>(w, xp, o, m, N, K); break;\n    case 4: if (m > 1) return -1; rr<1, 1, 256><<<N, 256, 0, st>>>(w, xp, o, m, N, K); break;\n    case 5: if (m > 1) return -1; rr<1, 2, 256><<<N / 2, 256, 0, st>>>(w, xp, o, m, N, K); break;\n    case 6: if (m > 1) return -1; rr<1, 1, 1024><<<N, 1024, 0, st>>>(w, xp, o, m, N, K); break;\n    case 7: if (m > 1) return -1; rr<1, 2, 1024><<<N / 2, 1024, 0, st>>>(w, xp, o, m, N, K); break;\n    default: return -2;\n  }\n  const cudaError_t r = cudaGetLastError();\n  return (int64_t)r;\n}\n\nstatic int64_t gvgo(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U, int O) {\n  G p;\n  p.W = (const uint4*)W.data_ptr(); p.W2 = (const uint4*)W2.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = out.data_ptr();\n  p.esc = (const uint32_t*)esc.data_ptr(); p.ws = (float4*)ws.data_ptr(); p.cnt = cnt.data_ptr<int>();\n  p.m = x.size(0); p.K = x.size(1); p.N = out.size(1); p.KC = p.K / 64;\n  p.T0 = (uint32_t)(T & 0xffffffff); p.T1 = (uint32_t)((uint64_t)T >> 32); p.U0 = (uint32_t)(U & 0xffffffff); p.U1 = (uint32_t)((uint64_t)U >> 32);\n  auto st = at::cuda::getCurrentCUDAStream();\n  const int occ = O;\n  switch (inst) {\n@@CASES@@\n  }\n  return -2;\n}\nint64_t gvrun(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {\n  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 0);\n}\nint64_t gvocc(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {\n  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 1);\n}\nint64_t prrun(int64_t kind, int64_t G, torch::Tensor buf, torch::Tensor out, torch::Tensor sink) {\n  return (int64_t)pr_launch((int)kind, (int)G, buf.data_ptr(), (long long)buf.numel() * buf.element_size(), out.data_ptr<float>(),\n                            (uint32_t*)sink.data_ptr(), at::cuda::getCurrentCUDAStream());\n}\nint64_t rsrun(int64_t v, torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt) {\n  if (x.size(1) != hi.size(1) || out.size(0) != x.size(0) || out.size(1) != hi.size(0)) return -10;\n  return (int64_t)rs_launch((int)v, (const __nv_bfloat16*)x.data_ptr(), (const __nv_bfloat16*)hi.data_ptr(), (const __nv_bfloat16*)lo.data_ptr(),\n                            out.data_ptr<float>(), (float4*)ws.data_ptr(), (long long)(ws.numel() / 4), cnt.data_ptr<int>(), (int)cnt.numel(),\n                            (int)x.size(0), (int)out.size(1), (int)x.size(1), at::cuda::getCurrentCUDAStream());\n}\nint64_t gvregs(int64_t inst, torch::Tensor W, torch::Tensor W2, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t T, int64_t U) {\n  return gvgo(inst, W, W2, x, out, esc, ws, cnt, T, U, 2);\n}\n'
    _0, _1, _01 = ((0,), (1,), (0, 1))
    GVC = {('qkv_gate', 1): [((2, 16, 8, 1, 1, 2), _1), ((1, 8, 16, 1, 1, 0), _1), ((1, 16, 8, 1, 1, 2, 1), (1 | 2 << 12,)), ((1, 4, 16, 2, 1, 0), _01), ((1, 4, 8, 4, 1, 0), _1)], ('qkv_gate', 2): [((2, 8, 16, 1, 1, 0, 2), _1), ((1, 4, 16, 2, 1, 0), _1), ((1, 4, 8, 4, 1, 2), (1, 3)), ((1, 4, 16, 2, 1, 2), _01), ((1, 4, 16, 2, 1, 2, 1), _1), ((1, 4, 8, 4, 1, 2, 1), _1), ((2, 16, 8, 1, 1, 2), (3,)), ((1, 16, 8, 1, 1, 2, 1), (1 | 2 << 12,))], ('qkv_gate', 4): [((1, 8, 16, 1, 1, 2), _01), ((1, 4, 16, 2, 1, 2), _01), ((2, 4, 16, 2, 1, 2), _1), ((1, 4, 8, 4, 1, 2, 1), _01), ((1, 4, 8, 4, 1, 2), _1), ((1, 4, 16, 2, 1, 2, 1), _1)], ('o', 1): [((1, 8, 2, 1, 1, 0), _1), ((1, 8, 2, 1, 1, 0), _0), ((2, 4, 4, 1, 1, 0), _1), ((1, 4, 4, 1, 1, 0), _1)], ('o', 2): [((1, 8, 2, 1, 1, 0), _1), ((1, 8, 2, 1, 1, 0), _0), ((1, 8, 2, 1, 1, 2), _1), ((2, 4, 4, 1, 1, 0), _1), ((2, 4, 4, 1, 1, 2), _1), ((1, 4, 4, 1, 1, 2, 1), _1)], ('o', 4): [((1, 4, 4, 1, 1, 2), _01), ((2, 4, 4, 1, 1, 2), _01), ((1, 8, 2, 1, 1, 0), _1), ((1, 4, 4, 1, 1, 2, 1), _01), ((1, 8, 2, 1, 1, 2), _1), ((1, 8, 2, 1, 1, 2, 1), _1)], ('pooler', 1): [((2, 16, 8, 1, 1, 0), (3,)), ((2, 8, 16, 1, 1, 0), _1), ((2, 8, 16, 1, 1, 0), _0), ((1, 8, 16, 1, 1, 0), _1)], ('pooler', 2): [((2, 8, 16, 1, 1, 0), _1), ((2, 8, 16, 1, 1, 0), _0), ((1, 8, 16, 1, 1, 2), _1), ((1, 8, 16, 1, 1, 0), _1)], ('pooler', 4): [((1, 8, 16, 1, 1, 2), _0), ((1, 8, 16, 1, 1, 2), _1), ((1, 4, 16, 2, 1, 2), _1), ((2, 4, 16, 2, 1, 2), _1)], ('unpooler_s', 1): [((1, 16, 4, 1, 1, 0), _0), ((1, 16, 4, 1, 1, 0), _1), ((1, 8, 2, 4, 1, 0), _1), ((1, 8, 4, 2, 1, 0), _1), ((1, 16, 4, 1, 1, 2), _1)], ('unpooler', 2): [((1, 4, 16, 1, 1, 2), _1), ((1, 4, 16, 1, 1, 2), _0), ((1, 4, 16, 1, 1, 0), _1), ((1, 8, 8, 1, 1, 0), _1)], ('unpooler', 4): [((1, 4, 16, 1, 1, 2), _1), ((1, 4, 16, 1, 1, 2), _0), ((2, 4, 16, 1, 1, 2), _1), ((1, 8, 8, 1, 1, 2), _1)], ('router', 1): [((1, 8, 2, 8, 1, 0), _0), ((1, 8, 1, 16, 1, 0), _0), ((1, 4, 2, 16, 1, 0), _0)], ('router', 2): [((1, 8, 2, 8, 1, 0), _0), ((1, 8, 1, 16, 1, 0), _0), ((1, 4, 2, 16, 1, 0), _0), ((1, 8, 2, 8, 1, 0), (1 << 26,)), ((1, 8, 2, 8, 1, 0), (1 << 13,)), ((1, 8, 4, 4, 1, 0), _0), ((2, 8, 2, 8, 1, 0), _0)], ('router', 4): [((1, 4, 2, 16, 1, 0), _0), ((1, 8, 2, 8, 1, 0), _0), ((1, 8, 1, 16, 1, 0), _0), ((1, 4, 2, 16, 1, 0), (1 << 26,)), ((1, 4, 4, 8, 1, 0), _0)]}
    PROVEN_GV = {('qkv_gate', 1): '1.1.1.2.16.8.1.1.2.1', ('qkv_gate', 8): '1.1.1.2.16.8.1.1.2.1', ('qkv_gate', 16): '1.2.2.2.8.16.1.1.0.1', ('qkv_gate', 32): 'v12', ('o', 1): '1.1.2.1.8.2.1.1.0.1', ('o', 8): '1.1.2.1.8.2.1.1.0.1', ('o', 16): '1.2.2.1.8.2.1.1.0.1', ('o', 32): 'v12', ('pooler', 1): '1.1.1.2.16.8.1.1.0.3', ('pooler', 8): '1.1.1.2.16.8.1.1.0.3', ('pooler', 16): '1.2.2.2.8.16.1.1.0.1', ('pooler', 32): '1.4.2.1.8.16.1.1.2.0', ('unpooler', 1): '1.1.2.1.16.4.1.1.0.0', ('unpooler', 8): '1.1.2.1.16.4.1.1.0.1', ('unpooler', 16): '1.2.2.1.4.16.1.1.2.1', ('unpooler', 32): '1.4.2.1.4.16.1.1.2.1', ('router', 1): 'rr6', ('router', 8): '2.1.2.1.8.2.8.1.0.0', ('router', 16): '2.2.2.1.8.2.8.1.0.0', ('router', 32): '2.4.2.1.4.2.16.1.0.0'}
    FORCE_GX = {('unpooler', 8)}
    PROVEN_GX = {('unpooler', 1): 'uk-s4x', ('unpooler', 8): 'uk-s4x', ('router', 8): 'rk-s16w8x', ('router', 16): 'rk-s16w8z', ('router', 32): 'rk-s8z'}
    PROVEN_RQ32 = {('qkv_gate', 32): 't32s6hze-k7', ('qkv_gate', 16): 't16s4hze-k7', ('o', 32): 't32s6hze-k2', ('pooler', 32): 't32s7hze-k4', ('unpooler', 32): 't32s6hze-k2'}
    GVRB = []
    GVB = {1: 1, 8: 1, 16: 2, 32: 4}

    def _gvst(geo):
        if len(geo) == 7:
            return geo[6]
        wr, wk, ku, s, rt, xs = geo
        return 1 if wr * wk >= 32 else 3 if xs == 1 and rt == 1 else 2

    def _gvinst():
        out = []
        for (key, mt), geos in GVC.items():
            for k, (geo, vs) in enumerate(geos):
                if key == 'router':
                    out.append((2, mt, _gvst(geo)) + geo[:6] + (0,))
                    continue
                out += [(1, mt, _gvst(geo)) + geo[:6] + (v,) for v in vs] + ([(0, mt, _gvst(geo)) + geo[:6] + (0,)] if k == 0 else [])
        return list(dict.fromkeys(out))
    GX = True
    GXP = []
    GX11 = False
    for _ms, _xs in (((1, 8), 0), ((16, 32), 2)):
        for _wr in (9, 8):
            for _ab, _v in (('a', 1), ('b', 5)):
                if _ab == 'a':
                    continue
                _ms2 = tuple((m_ for m_ in _ms if not (_wr == 8 and m_ == 32)))
                if _ms2:
                    GXP.append(('gx-q%d%s' % (16 * _wr, _ab), 'qkv_gate', _ms2, (1, _wr, 1, 16, 8, 1, _xs), _v))
    for _ab, _v in (('a', 1), ('b', 5)):
        if _ab == 'b':
            GXP.append(('gx-q144%s-s' % _ab, 'qkv_gate', (32,), (1, 9, 1, 16, 8, 1, 1), _v))
        GXP.append(('gx-p128%s' % _ab, 'pooler', (16,), (1, 8, 2, 16, 4, 1, 2), _v))
        GXP.append(('gx-p128%s-s' % _ab, 'pooler', (32,), (1, 8, 2, 16, 4, 1, 1), _v))
        GXP.append(('gx-u128%s' % _ab, 'unpooler', (16,), (1, 8, 2, 16, 2, 1, 2), _v))
        GXP.append(('gx-u128%s-s' % _ab, 'unpooler', (32,), (1, 8, 2, 16, 2, 1, 1), _v))
    GXP.append(('gx-o64-s', 'o', (16, 32), (1, 4, 4, 4, 1, 1, 1), 1))
    GXP.append(('gx-r12g8', 'router', (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5))
    if not GX11:
        GXP = []

    def _bv(v, ns, cu=1, fence=False):
        return v | 8 | {2: 0, 4: 1, 8: 2, 16: 3}[ns] << 4 | {1: 0, 2: 1, 4: 2}[cu] << 6 | (0 if fence else 256)
    GB = True
    for _nm, _ly, _ms, _g, _v, _vars in (('q', 'qkv_gate', (1, 8), (1, 1, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1))), ('q144b', 'qkv_gate', (1, 8), (1, 9, 1, 16, 8, 1, 0), 5, ((8, 1),)), ('q', 'qkv_gate', (16,), (1, 1, 4, 8, 4, 1, 2, 1), 1, ((4, 1), (8, 1))), ('q144b', 'qkv_gate', (16, 32), (1, 9, 1, 16, 8, 1, 2), 5, ((8, 1),)), ('q', 'qkv_gate', (32,), (1, 1, 4, 16, 2, 1, 2, 1), 1, ((4, 1), (8, 1))), ('o', 'o', (1, 8), (1, 1, 8, 2, 1, 1, 0), 0, ((4, 1),)), ('o', 'o', (16,), (1, 1, 8, 2, 1, 1, 0), 1, ((4, 1),)), ('o64-s', 'o', (16, 32), (1, 4, 4, 4, 1, 1, 1), 1, ((4, 1),)), ('p', 'pooler', (1, 8), (1, 2, 16, 8, 1, 1, 0), 3, ((4, 1),)), ('p16w', 'pooler', (1, 8, 16), (1, 2, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1), (4, 2))), ('p', 'pooler', (32,), (1, 1, 8, 16, 1, 1, 2), 1, ((4, 1), (8, 1))), ('p128b', 'pooler', (16, 32), (1, 8, 2, 16, 4, 1, 2), 5, ((4, 1),)), ('u', 'unpooler', (1, 8), (1, 1, 16, 4, 1, 1, 0), 1, ((4, 1),)), ('u', 'unpooler', (16,), (1, 1, 4, 16, 1, 1, 2), 1, ((4, 1), (8, 1))), ('u', 'unpooler', (32,), (1, 1, 4, 16, 1, 1, 2), 0, ((4, 1), (8, 1))), ('u128b', 'unpooler', (16, 32), (1, 8, 2, 16, 2, 1, 2), 5, ((4, 1),)), ('r', 'router', (1, 8, 16), (2, 1, 8, 2, 8, 1, 0), 0, ((4, 1),)), ('r', 'router', (32,), (2, 1, 4, 2, 16, 1, 0), 0, ((4, 1),)), ('r12g8', 'router', (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5, ((4, 1),))):
        for _ns, _cu in _vars if GB else ():
            if True:
                continue
            GXP.append(('gb-%s-n%d%s' % (_nm, _ns, 'c%d' % _cu if _cu > 1 else ''), _ly, _ms, _g, _bv(_v, _ns, _cu)))
    GE = False
    _ER, _EK2, _EK4 = (1 << 20, 1 << 22, 2 << 22)
    _GEG = {('qkv_gate', 1): (4, 1, 8, 16, 1, 1, 0), ('qkv_gate', 8): (4, 1, 8, 16, 1, 1, 0), ('qkv_gate', 16): (4, 1, 8, 16, 1, 1, 0), ('pooler', 1): (4, 2, 8, 16, 1, 1, 0), ('pooler', 8): (4, 2, 8, 16, 1, 1, 0), ('pooler', 16): (4, 2, 8, 16, 1, 1, 0), ('unpooler', 1): (4, 1, 4, 16, 1, 1, 0), ('unpooler', 8): (4, 1, 4, 16, 1, 1, 0), ('unpooler', 16): (4, 1, 4, 16, 1, 1, 2)}
    _GEV = (('', 0), ('r', _ER), ('r-k2', _ER | _EK2), ('r-k4', _ER | _EK4))
    _GEN = {'qkv_gate': 'q', 'pooler': 'p512', 'unpooler': 'u'}
    GEP = [('ge-%s%s' % (_GEN[ly] if not (ly == 'unpooler' and m <= 8) else 'u16', sfx), ly, (m,), g, 1 | b | (2 << 12 if ly == 'qkv_gate' else 0)) for (ly, m), g in _GEG.items() for sfx, b in _GEV if not (ly != 'unpooler' and m == 16 and b & 3 << 22)] if GE else []
    _EL = 1 << 24
    GEPL = [('ge-l%s' % nm, ly, (m,), g, 1 | 2 | 1024 // nt << 12 | _EL) for nm, ly, g, nt in (('p1k', 'pooler', (4, 2, 16, 8, 1, 1, 0, 1), 1024), ('p16', 'pooler', (4, 1, 16, 8, 1, 1, 0, 1), 512), ('q16', 'qkv_gate', (4, 1, 16, 8, 1, 1, 0, 1), 512), ('q8', 'qkv_gate', (4, 1, 8, 16, 1, 1, 0, 1), 256), ('u8', 'unpooler', (4, 1, 8, 8, 1, 1, 0, 1), 256)) for m in (1, 8)] if GE else []
    GEP += GEPL
    GXP += GEP
    _RD = 1 << 26
    _ZF, _PZ, _XZ = (1 << 27, 1 << 28, 1 << 29)
    GRD = []
    for _nm, _g, _ms, _vs in (('rk-s8', (2, 1, 8, 2, 8, 1, 0, 2), (8, 16, 32), 'z'), ('rk-s16w8', (2, 1, 8, 1, 16, 1, 0, 1), (8, 16, 32), 'z'), ('rk-s16w8', (2, 1, 8, 1, 16, 1, 0, 1), (8, 16), 'x'), ('rk-s32', (2, 1, 4, 1, 32, 1, 0, 1), (8, 16), 'x'), ('rk-s16w16', (2, 1, 16, 1, 8, 1, 0, 1), (8,), 'z')):
        for _c in _vs:
            GRD.append((_nm + _c, 'router', _ms, _g, {'z': _ZF, 'x': _XZ, 'p': _PZ}[_c]))
    for _nm, _ly, _g, _vs in (('uk-s4', 'unpooler', (1, 1, 8, 2, 4, 1, 0, 2), 'zx'), ('uk-s4w4', 'unpooler', (1, 1, 4, 4, 4, 1, 0, 4), 'x')):
        for _c in _vs:
            GRD.append((_nm + _c, _ly, (1, 8), _g, 1 | {'z': _ZF, 'x': _XZ}[_c]))
    GXP += GRD
    GXP += [('q144k16', 'qkv_gate', (1, 8), (1, 1, 16, 8, 1, 1, 2), 1 | 2 << 12)]
    GL_P = (1, 2, 16, 8, 1, 1, 0)
    GL_P4 = (1, 1, 8, 16, 1, 1, 2)
    GL_Q = (1, 1, 8, 16, 1, 1, 0)
    GL_Q4 = (1, 1, 4, 16, 2, 1, 2, 1)
    GLAD = [('pooler', 1, GL_P, 3 | 1 << 9, 'L0'), ('pooler', 1, GL_P, 3 | 4 << 9, 'L3'), ('qkv_gate', 1, GL_Q, 1 | 1 << 9, 'L0'), ('qkv_gate', 1, GL_Q, 1 | 4 << 9, 'L3')]
    GLAD += [(ly, 4, g, 1 | k << 9, 'L%d' % (k - 1)) for ly, g in (('pooler', GL_P4), ('qkv_gate', GL_Q4)) for k in (1, 2, 3, 4)]
    GLAD += [('pooler', 4, GL_P4, 1 | 4 << 12, 'cap64'), ('pooler', 4, GL_P4, 1 | 1 << 12, 'cap255'), ('qkv_gate', 4, GL_Q4, 1 | 1 << 12, 'cap255'), ('pooler', 4, GL_P4, 1 | 8 | 2 << 4 | 256 | 1 << 9, 'L0-bulk8')]
    GLAD = []
    GCX = (('-xcg', 1 << 15), ('-xel', 2 << 15), ('-L1', 1 << 17), ('-xelL1', 2 << 15 | 1 << 17))
    for _nm, _ly, _m, _g, _v in (('p', 'pooler', 16, (1, 2, 8, 16, 1, 1, 0), 1), ('p', 'pooler', 32, (1, 1, 8, 16, 1, 1, 2), 1), ('u', 'unpooler', 16, (1, 1, 4, 16, 1, 1, 2), 1), ('u', 'unpooler', 32, (1, 1, 4, 16, 1, 1, 2), 0), ('q', 'qkv_gate', 16, (1, 1, 4, 8, 4, 1, 2, 1), 1), ('q', 'qkv_gate', 32, (1, 1, 4, 16, 2, 1, 2, 1), 1)):
        for _sfx, _b in ():
            GXP.append(('gc-%s%s' % (_nm, _sfx), _ly, (_m,), _g, _v | _b))

    def _gxinst(geo7, v, bm):
        fmt, wr, wk, ku, s, rt, xs = geo7[:7]
        return (fmt, GVB.get(bm, 16), geo7[7] if len(geo7) > 7 else _gvst((wr, wk, ku, s, rt, xs)), wr, wk, ku, s, rt, xs, v)
    GVI = list(dict.fromkeys(_gvinst() + [_gxinst(g, v, bm) for _, _, ms, g, v in GXP for bm in ms] + [_gxinst(g, v, {1: 1, 2: 16, 4: 32}[mt]) for _, mt, g, v, _ in GLAD]))
    _gvmod = None

    def _gvext():
        nonlocal _gvmod
        if _gvmod is None:
            cases = '\n'.join(('    case %d: return gvl<%s>(p, st, occ);' % (i, ','.join(map(str, c))) for i, c in enumerate(GVI)))
            _gvmod = load_inline('gvp45_predxor_v2_st1_%x' % (hash(tuple(GVI)) & 4294967295), cpp_sources='int64_t gvrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t gvocc(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t gvregs(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t); int64_t rrrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor); int64_t rsrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor); int64_t prrun(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor);', cuda_sources=GVCU.replace('@@CASES@@', cases), functions=['gvrun', 'gvocc', 'gvregs', 'rrrun', 'rsrun', 'prrun'], extra_cuda_cflags=['-O3', '-lineinfo'] + ['--ptxas-options=--register-usage-level=6'], verbose=False)
        return _gvmod
    _OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
    _SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))

    def _c12(fr, dv=1):
        T, KC = fr.shape[:2]
        dev = fr.device
        b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 65535
        h7, sg = (b >> 8 & 127, b >> 15)
        win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
        B = int(win.argmax())
        d = h7 - B
        inw = (d >= 0) & (d < 8)
        d = torch.where(inw, d, 0).long()
        C = (d << torch.tensor(_OS[dv], device=dev) | sg.long() << torch.tensor(_SS[dv], device=dev)).sum(-1)
        C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
        lo = (b & 255).to(torch.uint8)
        p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
        data = torch.stack((p0, p1, p2), 2).contiguous()
        ei = (~inw).nonzero()
        esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
        tab = B * 16843009 if dv else sum((B + i << 8 * i for i in range(8)))
        if not torch.equal(_unc12(data, tab, esc, dv), b):
            return None
        return (data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc)

    def _unc12(data, tab, esc, dv):
        T, KC = data.shape[:2]
        dev = data.device
        w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 4294967295
        L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
        C = w[:, :, 2].permute(0, 1, 3, 2)
        off = C[..., None] >> torch.tensor(_OS[dv], device=dev) & 7
        sgn = C[..., None] >> torch.tensor(_SS[dv], device=dev) & 1
        tb = torch.tensor([tab >> 8 * i & 255 for i in range(8)], device=dev)
        hi = ((tab & 255) + off if dv else tb[off]) | sgn << 7
        lob = L.permute(0, 1, 2, 4, 3)[..., None] >> 8 * torch.arange(4, device=dev) & 255
        val = hi << 8 | lob.reshape(T, KC, 4, 32, 8)
        if len(esc):
            t, c, j, l, vv, x = esc.t()
            val[t, c, j, l, vv] ^= x << 8
        return val.int()

    def _gvesc(esc, T, geo):
        wr, wk, ku, s, rt, xs = geo
        gx, nw = (T // (wr * rt), wr * wk)
        out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=esc.device)
        e = esc[esc[:, 0] < T]
        if len(e):
            t, c, j, l, v, x, h = e.t()
            gw = (c // (wk * ku) * gx + t // (wr * rt)) * nw + c // ku % wk * wr + t // rt % wr
            seq = c % ku * rt + t % rt
            o = torch.argsort(gw * 4096 + seq)
            gw, ent = (gw[o], (seq << 20 | l << 15 | j * 4 + v // 2 << 11 | v % 2 << 10 | h << 9 | x)[o])
            rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
            if int(rank.max()) >= 32:
                return None
            out[gw * 32 + rank] = ent
        return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

    def _bk(m):
        return 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m == 128 else 256 if m == 256 else 0

    def _tm(fn, flush, it=15):
        g = _capture(fn)
        ts = _replay({'a': g}, it)['a']
        ts.sort()
        return ts[len(ts) // 2]

    def _tmp(fn, base, flush, it=15):
        ratio, bmed, cmed, ov = _paired(fn, base, max(2, it // 2))
        _LAST[0] = (ratio, bmed, cmed, ov)
        return bmed / ratio

    def _gvok(st, plan, exact, w, mr):
        ext, n, K = (_gvext(), exact.shape[0], exact.shape[1])
        mm = (8 if plan[0] in (1002, 1003) else 1) if plan[0] >= 1000 else 8 * GVI[plan[0]][1]
        dt = exact.dtype
        eye = torch.eye(K, dtype=torch.bfloat16, device=w.device).view(K // mm, mm, K)
        got = torch.empty((K // mm, mm, n), dtype=dt, device=w.device)
        for i in range(K // mm):
            if _gvcall(st, plan, eye[i], got[i]):
                return False
        if not torch.equal(got.view(K, n), exact.t()):
            return False
        x = torch.randn((max(mm, mr), K), device=w.device).to(torch.bfloat16)
        out = torch.empty((max(mm, mr), n), dtype=dt, device=w.device)
        _gvcall(st, plan, x, out)
        ref = x.double() @ w.double().T
        return bool(torch.isfinite(out).all()) and float((out.double() - ref).norm() / ref.norm()) < (2e-05 if dt == torch.float32 else 0.004)
    RRB = {1: (6, 7)}

    def _name(i):
        return 'rr%d' % (i - 1000) if i >= 1000 else '.'.join(map(str, GVI[i]))

    def _gvcall(st, p, x, out):
        if 0 <= p[0] < 1000 and GVI[p[0]][9] >> 26 & 1:
            out.zero_()
        if 0 <= p[0] < 1000 and GVI[p[0]][9] >> 27 & 5:
            c = st.setdefault('p1cnt', {}).get(p[0])
            if c is None:
                c = st['p1cnt'][p[0]] = torch.zeros((2048,), dtype=torch.int32, device=x.device)
            return _gvext().gvrun(p[0], p[1], p[5], x, out, p[2], st['gvws'], c, p[3], p[6])
        if p[0] == -7:
            return _rscall(st, p, x, out)
        if p[0] >= 1000:
            return _gvext().rrrun(p[0] - 1000, p[1], x, out)
        return _gvext().gvrun(p[0], p[1], p[5], x, out, p[2], st['gvws'], st['gvcnt'], p[3], p[6])

    def _gvprep(st, flush):
        dev = flush.device
        st['gvws'] = torch.zeros((1 << 24,), dtype=torch.float32, device=dev)
        st['gvcnt'] = torch.zeros((1 << 16,), dtype=torch.int32, device=dev)
        noesc = torch.full((1 << 16,), -1, dtype=torch.int32, device=dev)
        st['gvlog'] = []
        ok = {}
        z = torch.zeros(1, device=dev)
        off = _tm(lambda: z.zero_(), flush, 31)
        for layer in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router'):
            hl = layer == 'router'
            if not _NCR(layer, [bm_ for bm_, _mt in list(GVB.items()) + (GVRB if hl else [])]):
                continue
            frs = list(st[layer]) if hl else [st[layer][0]]
            css = [[_c12(f, dv) for f in frs] if GVC12 and (not hl) else [None] for dv in (0, 1)]
            c12 = all((c is not None for cs in css for c in cs))
            if c12:
                esc = torch.cat([torch.cat((c[2], torch.full_like(c[2][:, :1], h)), 1) for h, c in enumerate(css[1])])
                st.setdefault('gvc12', {})[layer] = (css, esc)
            Tf, KC = frs[0].shape[:2]
            w = st[layer + '_raw']
            for bm, mt in list(GVB.items()) + (GVRB if hl else []):
                if not _NC(layer, bm):
                    continue
                key = 'unpooler_s' if layer == 'unpooler' and bm <= 8 else layer
                n = 1024 if key == 'unpooler_s' else Tf * 16
                T, wn = (n // 16, w[:n])
                exact = wn.to(torch.bfloat16).float() + (wn - wn.to(torch.bfloat16).float()).to(torch.bfloat16).float() if hl else wn
                cands = []
                for k, (geo, vs) in enumerate(GVC.get((key, mt), [])):
                    if not c12 and k and (not hl):
                        break
                    if geo[1] * geo[2] * geo[3] != KC or T % (geo[0] * geo[4]):
                        continue
                    e = _gvesc(esc, T, geo[:6]) if c12 else noesc
                    for v in vs if c12 else (0,):
                        fmt = 1 if c12 else 2 if hl else 0
                        i = GVI.index((fmt, mt, _gvst(geo)) + geo[:6] + (v,))
                        if e is None:
                            continue
                        cs = css[v & 1]
                        src = [c[0] for c in cs] if fmt & 1 else frs
                        plan = (i, src[0], e, cs[0][1] if fmt & 1 else 0, n, src[-1], cs[-1][1] if fmt & 1 else 0)
                        if (i, n, bm > 8 * mt) not in ok:
                            ok[i, n, bm > 8 * mt] = _gvok(st, plan, exact, wn, bm)
                        if ok[i, n, bm > 8 * mt]:
                            cands.append(plan)
                for i in RRB.get(bm, ()) if hl else ():
                    plan = (1000 + i, wn.contiguous(), noesc, 0, n, wn, 0)
                    if (plan[0], n, 0) not in ok:
                        ok[plan[0], n, 0] = _gvok(st, plan, wn, wn, bm)
                    if ok[plan[0], n, 0]:
                        cands.append(plan)
                x = torch.randn((bm, KC * 64), device=dev).to(torch.bfloat16)
                dt = torch.float32 if hl else torch.bfloat16
                out = torch.empty((bm, n), dtype=dt, device=dev)
                v12 = lambda: _v12(x, layer, n, st)
                t12 = _tm(v12, flush)
                res = [(layer, bm, 'v12', t12 - off)]
                pv = PROVEN_GV.get((layer, bm))
                prov = next((p for p in cands if _name(p[0]) == pv), None)
                refn, refp, refmed, reffn = ('v12', None, t12, v12)
                cands2, done = ([], set())
                if prov is not None:
                    done.add(id(prov))
                    tp = _tmp(lambda: _gvcall(st, prov, x, out), v12, flush)
                    res.append((layer, bm, _name(prov[0]), tp - off))
                    rn, rm, isp = _refsel(_name(prov[0]), tp, 'v12', t12, GWIN)
                    if isp:
                        refn, refp, refmed, reffn = (rn, prov, rm, lambda: _gvcall(st, prov, x, out))
                    else:
                        cands2.append((_name(prov[0]), prov, t12 / tp))
                for p in cands:
                    if id(p) in done:
                        continue
                    us = _tmp(lambda: _gvcall(st, p, x, out), reffn, flush)
                    res.append((layer, bm, _name(p[0]), us - off))
                    cands2.append((_name(p[0]), p, refmed / us))
                bp = _pickrule((refn, refp, refmed), cands2, GVMARGIN)
                best = (bp[2], bp[1])
                st['gvlog'] += res
                print('gv %s m%d v12 %.2f best %s %.2f (ref %s %.2f)' % (layer, bm, (t12 - off) * 1000.0, _name(best[1][0]) if best[1] is not None else 'v12', (best[0] - off) * 1000.0, refn, (refmed - off) * 1000.0), flush=True)
                print('  ' + ' '.join(('%s:%.2f' % (r[2], r[3] * 1000.0) for r in res)), flush=True)
                if best[1] is not None:
                    st['gv'][layer, bm] = best[1]
                if P1ALT and hl and (bm == 1) and (best[1] is not None) and (best[1][0] >= 1001):
                    p0 = next((p_ for p_ in cands if p_[0] == 1000), None)
                    if p0 is not None:
                        ta, tb = ([], [])
                        for _ in range(3):
                            ta.append(_tm(lambda: _gvcall(st, best[1], x, out), flush, 21))
                            tb.append(_tm(lambda: _gvcall(st, p0, x, out), flush, 21))
                        print('PROBE p1alt router m=1 %s %.2f rr0=%.2f delta=%+.2f' % (_name(best[1][0]), min(ta) * 1000.0, min(tb) * 1000.0, (min(ta) - min(tb)) * 1000.0), flush=True)
    _mod = None
    LTCPP = "\n// ---------------------------------------------------------------- cuBLASLt with an algorithm picked in prepare()\n// layout bit 0: row-major descriptors with x as A (else column-major, W as A); bit 1: W pre-transposed [K, N] (packed)\n// algorithm handle = layout * 100000 + index into that plan's list (heuristic results, then configs added by lt_add)\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cublasLt.h>\n#include <map>\n#include <tuple>\n#include <vector>\nstruct LtPlan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; std::vector<cublasLtMatmulHeuristicResult_t> algos; };\nstatic cublasLtHandle_t g_lt = nullptr;\nstatic void* g_ltws = nullptr;\nstatic const size_t LTWS = 64ull << 20;\nstatic std::map<std::tuple<int, int, int, int, int>, LtPlan> g_plans;\nstatic cublasLtHandle_t lth() { if (!g_lt) { cublasLtCreate(&g_lt); cudaMalloc(&g_ltws, LTWS); } return g_lt; }\nstatic LtPlan& ltplan(int m, int n, int k, int f32, int lay) {\n  auto key = std::make_tuple(m, n, k, f32, lay);\n  auto it = g_plans.find(key);\n  if (it != g_plans.end()) return it->second;\n  lth();\n  const bool row = lay & 1, pk = lay & 2;\n  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;\n  LtPlan p;\n  cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);\n  cublasOperation_t ta = !row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N, tb = row && !pk ? CUBLAS_OP_T : CUBLAS_OP_N;\n  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));\n  cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));\n  if (row) {\n    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, m, k, k);\n    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, pk ? k : n, pk ? n : k, pk ? n : k);\n    cublasLtMatrixLayoutCreate(&p.c, ct, m, n, n);\n    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;\n    for (auto d : {p.a, p.b, p.c}) cublasLtMatrixLayoutSetAttribute(d, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o));\n  } else {\n    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, pk ? n : k, pk ? k : n, pk ? n : k);\n    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k);\n    cublasLtMatrixLayoutCreate(&p.c, ct, n, m, n);\n  }\n  cublasLtMatmulPreference_t pref;\n  cublasLtMatmulPreferenceCreate(&pref);\n  size_t ws = LTWS;\n  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));\n  p.algos.resize(32);\n  int cnt = 0;\n  if (cublasLtMatmulAlgoGetHeuristic(g_lt, p.op, p.a, p.b, p.c, p.c, pref, 32, p.algos.data(), &cnt) != CUBLAS_STATUS_SUCCESS) cnt = 0;\n  p.algos.resize(cnt);\n  cublasLtMatmulPreferenceDestroy(pref);\n  return g_plans.emplace(key, p).first->second;\n}\nint64_t lt_algos(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t lay) { return (int64_t)ltplan(m, n, k, f32, lay).algos.size(); }\nstd::vector<int64_t> lt_caps(int64_t f32, int64_t id) {\n  cublasLtMatmulAlgo_t a;\n  std::vector<int64_t> r;\n  if (cublasLtMatmulAlgoInit(lth(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,\n                             f32 ? CUDA_R_32F : CUDA_R_16BF, f32 ? CUDA_R_32F : CUDA_R_16BF, (int)id, &a) != CUBLAS_STATUS_SUCCESS) return r;\n  for (auto cap : {CUBLASLT_ALGO_CAP_TILE_IDS, CUBLASLT_ALGO_CAP_STAGES_IDS}) {\n    size_t bytes = 0;\n    cublasLtMatmulAlgoCapGetAttribute(&a, cap, nullptr, 0, &bytes);\n    std::vector<uint32_t> v(bytes / 4);\n    if (bytes) cublasLtMatmulAlgoCapGetAttribute(&a, cap, v.data(), bytes, &bytes);\n    r.push_back((int64_t)v.size());\n    for (auto x : v) r.push_back(x);\n  }\n  for (auto cap : {CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK}) {\n    uint32_t v = 0; size_t w = 0;\n    cublasLtMatmulAlgoCapGetAttribute(&a, cap, &v, sizeof(v), &w);\n    r.push_back(v);\n  }\n  return r;\n}\nstatic bool ltset(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {\n  if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }\n  uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;\n}\n// cfg: CUBLASLT_ALGO_CONFIG_{ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE_ID, CLUSTER_SHAPE_ID}\nint64_t lt_add(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t lay, std::vector<int64_t> cfg) {\n  if (cfg.size() != 9) return -1;\n  LtPlan& p = ltplan(m, n, k, f32, lay);\n  cublasLtMatmulAlgo_t a;\n  const cudaDataType_t ct = f32 ? CUDA_R_32F : CUDA_R_16BF;\n  if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &a) != CUBLAS_STATUS_SUCCESS) return -1;\n  for (int i = 1; i < 9; i++) if (!ltset(a, i, cfg[i]) && cfg[i]) return -1;\n  if (cfg[2] > 1 && cfg[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;\n  uint64_t fl = 0; size_t w = 0;\n  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &fl, sizeof(fl), &w) != CUBLAS_STATUS_SUCCESS) return -1;\n  if ((fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F || (fl & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)) return -1;\n  cublasLtMatmulHeuristicResult_t r{};\n  if (cublasLtMatmulAlgoCheck(g_lt, p.op, p.a, p.b, p.c, p.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS || r.workspaceSize > LTWS) return -1;\n  r.algo = a;\n  p.algos.push_back(r);\n  return lay * 100000 + (int64_t)p.algos.size() - 1;\n}\nstd::vector<int64_t> lt_cfg(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t code) {\n  LtPlan& p = ltplan(m, n, k, f32, code / 100000);\n  std::vector<int64_t> r;\n  const auto& a = p.algos.at(code % 100000).algo;\n  for (int i = 0; i < 9; i++) {\n    size_t w = 0;\n    if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); r.push_back(v); }\n    else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); r.push_back(v); }\n  }\n  return r;\n}\nint64_t lt_mm(torch::Tensor x, torch::Tensor w, torch::Tensor wt, torch::Tensor out, int64_t n, int64_t code) {\n  const int m = x.size(0), k = x.size(1), f32 = out.scalar_type() == torch::kFloat32, lay = (int)(code / 100000);\n  LtPlan& p = ltplan(m, (int)n, k, f32, lay);\n  const float alpha = 1.f, beta = 0.f;\n  const void* wp = (lay & 2) ? wt.data_ptr() : w.data_ptr();\n  const void* a = (lay & 1) ? x.data_ptr() : wp;\n  const void* b = (lay & 1) ? wp : x.data_ptr();\n  const auto& al = p.algos.at(code % 100000);\n  return (int64_t)cublasLtMatmul(g_lt, p.op, &alpha, a, p.a, b, p.b, &beta, out.data_ptr(), p.c, out.data_ptr(), p.c,\n                 &al.algo, g_ltws, LTWS, at::cuda::getCurrentCUDAStream());\n}\n"
    _DBG = []
    RTR = True
    GV = True
    GVC12 = True
    GVMARGIN = 0.97
    TUNE = True
    V6 = False

    def _big():
        pr = torch.cuda.get_device_properties(0)
        sm = getattr(pr, 'shared_memory_per_block_optin', None)
        return sm >= 180000 if sm else (pr.major, pr.minor) in ((9, 0), (10, 0))

    def _ext():
        nonlocal _mod
        if _mod is None:
            wpc = next((int(d[6:]) for d in _DBG if d.startswith('-DWPC=')), 16 if _big() else 8)
            _mod = load_inline('skinny_v20_%d' % wpc + ''.join(_DBG).replace('-', '_').replace('=', ''), cpp_sources=LTCPP + 'void run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t); void run2(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t); void run3(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t);', cuda_sources=CUDA, functions=['run', 'run2', 'run3', 'lt_algos', 'lt_mm', 'lt_caps', 'lt_add', 'lt_cfg'], extra_cuda_cflags=['-O3', '--use_fast_math', '-lineinfo', '-DWPC=%d' % wpc] + ([] if _big() else ['-DNSG=4']) + [d for d in _DBG if not d.startswith('-DWPC=')], extra_ldflags=_ltflags(), verbose=False)
        return _mod

    def _ltflags():
        import glob, os
        try:
            import nvidia.cublas as nc
            d = os.path.join(list(nc.__path__)[0], 'lib')
        except Exception:
            d = os.path.join(os.environ.get('CUDA_HOME', '/usr/local/cuda'), 'lib64')
        so = sorted(glob.glob(os.path.join(d, 'libcublasLt.so*')))
        return ['-L' + d, '-l:' + os.path.basename(so[0]) if so else '-lcublasLt', '-Wl,-rpath,' + d]

    def _tune(st, flush):
        ext = _ext()
        tm = lambda fn, it=12: _tm(fn, flush, it)
        dev = flush.device
        jobs = []
        for layer, (N, K) in (('qkv_gate', (2304, 8192)), ('o', (8192, 1024)), ('pooler', (4096, 8192)), ('unpooler', (8192, 4096))):
            for m in (1, 8, 16, 32, 128, 256):
                if _cublas(layer, m) and _NC(layer, m):
                    jobs.append((layer, m, 1024 if layer == 'unpooler' and m <= 8 else N, K, st[layer + '_raw'], st.get(layer + '_t'), torch.bfloat16))
        for m in (128, 256):
            if _NC('router', m):
                jobs.append(('router', m, 512, 8192, st['router_hl'], st['router_hl_t'], torch.float32))
        t0 = time.time()
        for layer, m, n, K, W, Wt, dt in jobs:
            x = torch.randn((m, K), device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=dt, device=dev)
            ref = torch.mm(x.float(), W[:n].float().T)
            f32 = int(dt == torch.float32)
            torch_fn = (lambda: torch.mm(x, W[:n].T, out_dtype=dt)) if f32 else lambda: torch.mm(x, W[:n].T)
            ok = lambda c: ext.lt_mm(x, W, Wt if Wt is not None else W, out, n, c) == 0 and _close(out, ref)
            run = lambda c: ext.lt_mm(x, W, Wt if Wt is not None else W, out, n, c)
            if m < 128 or not LTSEARCH or Wt is None:
                best = (tm(torch_fn), -1)
                for i in range(ext.lt_algos(m, n, K, f32, 0)):
                    if ok(i):
                        best = min(best, (tm(lambda: run(i)), i))
                if best[1] >= 0:
                    st['lt'][layer, m] = best[1]
                continue
            st['lt'][layer, m] = _ltsearch(ext, layer, m, n, K, f32, ok, run, torch_fn, flush, t0)
    LTSEARCH = True
    LTBUDGET = 8.0 if _PRUNE else 22.0
    LTW = {'qkv_gate': 1.6, 'o': 0.3, 'pooler': 1.0, 'unpooler': 0.7, 'router': 1.6}
    _LTSEED = [(2, [66, 17, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 18, 1, 0, 0, 3, 35, 0, 5]), (3, [66, 20, 1, 0, 0, 4, 35, 0, 2]), (0, [66, 92, 1, 0, 0, 0, 35, 0, 5]), (0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 4, 35, 0, 2]), (3, [66, 18, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 1, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 0, 35, 0, 4]), (2, [66, 18, 1, 0, 0, 4, 35, 0, 2]), (3, [66, 18, 1, 0, 0, 2, 35, 0, 5]), (3, [66, 18, 1, 0, 0, 5, 35, 0, 2]), (2, [66, 15, 1, 0, 0, 2, 35, 0, 5]), (2, [66, 18, 1, 0, 0, 0, 35, 0, 2]), (2, [66, 18, 1, 0, 0, 6, 35, 0, 5])]

    def _close(out, ref):
        torch.cuda.synchronize()
        return bool(torch.isfinite(out).all()) and float((out.float() - ref).norm() / ref.norm()) < 0.01

    def _ltsearch(ext, layer, m, n, K, f32, ok, run, torch_fn, flush, t0):
        if not _LTDONE and (not _LT0):
            _LT0.append(time.time())
        t0 = _LT0[0]
        order = [(l, mm) for l in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router') for mm in (128, 256) if _NC(l, mm)]
        wsum = sum((LTW[l] for l, _ in order))
        dl = t0 + LTBUDGET * sum((LTW[l] for l, mm in order[:order.index((layer, m)) + 1])) / wsum
        njob = wsum / LTW[layer]
        tried, res = (set(), [])

        def tryc(code):
            if code < 0 or code in tried:
                return
            tried.add(code)
            if ok(code):
                res.append((_tm(lambda: run(code), flush, 5), code))

        def addc(lay, cfg):
            c = ext.lt_add(m, n, K, f32, lay, cfg)
            if c >= 0:
                cfg2 = tuple(ext.lt_cfg(m, n, K, f32, c))
                if (lay, cfg2) in seen:
                    return
                seen.add((lay, cfg2))
                tryc(c)
        seen = set()
        t_torch = _tm(torch_fn, flush, 9)
        for lay in range(4):
            for i in range(min(ext.lt_algos(m, n, K, f32, lay), 8)):
                seen.add((lay, tuple(ext.lt_cfg(m, n, K, f32, lay * 100000 + i))))
                tryc(lay * 100000 + i)
        for lay, cfg in _LTSEED:
            addc(lay, cfg)
        caps = ext.lt_caps(f32, 66)
        if caps:
            nt = caps[0]
            tiles = caps[1:1 + nt]
            ns = caps[1 + nt]
            stages = caps[2 + nt:2 + nt + ns]
            cmax, ksup, swz = (caps[2 + nt + ns], caps[3 + nt + ns], caps[4 + nt + ns])
            stg = [35] if 35 in stages else stages[:1] or [0]
            for lay in (2, 0, 3, 1):
                for tile in tiles:
                    if time.time() > dl - 0.4 * LTBUDGET / njob:
                        break
                    for cl in (2, 5):
                        addc(lay, [66, tile, 1, 0, 0, 0, stg[0], 0, cl])
            res.sort()
            for _, code in res[:4]:
                if time.time() > dl:
                    break
                lay, cfg = (code // 100000, list(ext.lt_cfg(m, n, K, f32, code)))
                if cfg[0] != 66:
                    continue
                for cu in range(min(cmax, 7) + 1):
                    for cl in (0, 2, 3, 4, 5, 6):
                        if time.time() > dl:
                            break
                        addc(lay, cfg[:5] + [cu] + cfg[6:8] + [cl])
                if ksup:
                    for sk in (2, 3, 4):
                        addc(lay, cfg[:2] + [sk, 2] + cfg[4:])
                for sg in stages[::max(1, len(stages) // 6)]:
                    if time.time() > dl:
                        break
                    addc(lay, cfg[:6] + [sg] + cfg[7:])
        res.sort()
        best = (t_torch, -1)
        for _, code in res[:3]:
            a = _tm(lambda: run(code), flush, 15)
            t_torch = min(t_torch, _tm(torch_fn, flush, 15))
            if a < best[0]:
                best = (a, code)
        if best[1] >= 0 and best[0] > t_torch * 0.99:
            best = (t_torch, -1)
        _LTDONE.append((layer, m))
        cfg = 'torch' if best[1] < 0 else '%d:%s' % (best[1] // 100000, '.'.join(map(str, ext.lt_cfg(m, n, K, f32, best[1]))))
        print('lt %s m%d heur %.2f best %s %.2f (%d tried, %.1fs)' % (layer, m, t_torch * 1000.0, cfg, best[0] * 1000.0, len(tried), time.time() - t0), flush=True)
        return best[1] if best[1] >= 0 else None
    _LTDONE, _LT0 = ([], [])

    def _cublas(layer, m):
        return layer != 'router' and (m > 1 or layer == 'o') and (not (layer == 'unpooler' and m == 1))

    def _pack(w):
        N, K = w.shape
        W = w.view(N // 16, 16, K // 64, 4, 4, 4)
        lo, hi = (W[:, :8], W[:, 8:])
        fr = torch.stack((lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1)
        return fr.permute(0, 2, 4, 1, 3, 5).contiguous()

    def prepare(weights):
        st = {}
        if weights['qkv_gate'].device.type != 'cuda':
            return {'cpu': True, 'raw': dict(weights)}
        rqt = _rqstart() if RQ else None
        rqt2 = _rqstart(RQPROD2, _rqmod2, _rqthr2, 'rq32') if RQ and RQS else None
        _thr = {}
        if _PRUNE:
            import threading
            for nm_, fn_ in (('gv', _gvext), ('flush', _flushext)):

                def _bg(fn_=fn_):
                    try:
                        fn_()
                    except Exception:
                        pass
                _thr[nm_] = threading.Thread(target=_bg, daemon=True)
                _thr[nm_].start()
        for k, w in weights.items():
            if k == 'router':
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                st[k] = (_pack(hi), _pack(lo))
                st['router_hl_t'] = torch.cat((hi, lo)).t().contiguous()
                st['router_hl'] = torch.cat((hi, lo)).contiguous()
            else:
                st[k] = (_pack(w), None)
                st[k + '_t'] = w.t().contiguous()
            st[k + '_raw'] = w
        dev = weights['qkv_gate'].device
        st['ws'] = torch.zeros((256 * 8192,), dtype=torch.float32, device=dev)
        st['cnt'] = torch.zeros((8 * 512,), dtype=torch.int32, device=dev)
        st['none'] = torch.empty(0, dtype=torch.bfloat16, device=dev)
        _ext()
        if 'flush' in _thr:
            _thr['flush'].join()
        _flushext()
        _flush_validate()
        _fixed_cost()
        print('PREP flush+fixed done at %.0fs' % (time.time() - _T0), flush=True)
        st['lt'] = {}
        if TUNE:
            _tune(st, torch.empty(64 << 20, dtype=torch.float32, device=dev))
        st['gv'] = {}
        if 'gv' in _thr:
            _thr['gv'].join()
        if GV:
            _gvprep(st, torch.empty(64 << 20, dtype=torch.float32, device=dev))
        print('PREP r6 done in %.0fs' % (time.time() - _T0), flush=True)
        st['sel'] = {}
        st['rq'] = {}
        if RQ and rqt is not None:
            try:
                _rqbake(st, rqt)
            except Exception as error:
                st['rq'] = {}
                print('PREP rq bake failed: %s' % str(error).splitlines()[-1][:200], flush=True)
            finally:
                torch.cuda.synchronize()
        print('PREP phase rq done at %.0fs' % (time.time() - _T0), flush=True)
        if GV and GX:
            try:
                _gxbake(st)
            except Exception as error:
                st['sel'] = {}
                print('PREP gx bake failed: %s' % str(error).splitlines()[-1][:200], flush=True)
        print('PREP phase gx done at %.0fs' % (time.time() - _T0), flush=True)
        if RQ and RQS and (rqt2 is not None):
            try:
                _rqsbake(st, rqt2)
            except Exception as error:
                for k_ in [k_ for k_ in st['rq'] if k_[1] in (16, 32)]:
                    del st['rq'][k_]
                print('PREP rq32 bake failed: %s' % str(error).splitlines()[-1][:200], flush=True)
            finally:
                torch.cuda.synchronize()
        print('PREP phase rq32 done at %.0fs' % (time.time() - _T0), flush=True)
        st.pop('rq_pk', None)
        if PR27 and GV and GX and (time.time() - _T0 < PREPARE_BUDGET_S - 30):
            try:
                _pr27(st)
            except Exception as error:
                print('PROBE rd8 failed: %s' % str(error).splitlines()[-1][:200], flush=True)
        if GV and GX and _NCR('router', (128, 256)) and (time.time() - _T0 < PREPARE_BUDGET_S - 20):
            try:
                _rsbake(st)
            except Exception as error:
                for b_ in (128, 256):
                    st['sel'].pop(('router', b_), None)
                print('PREP rs bake failed: %s' % str(error).splitlines()[-1][:200], flush=True)
            finally:
                if torch.cuda.is_current_stream_capturing():
                    print('PROBE l2scratch capture_left_open', flush=True)
                torch.cuda.synchronize()
        print('PREP phase router done at %.0fs' % (time.time() - _T0), flush=True)
        st.pop('gvc12', None)
        st.pop('gepk', None)
        print('PREP done in %.0fs' % (time.time() - _T0), flush=True)
        return st
    PREPARE_BUDGET_S = 240.0
    MARGIN = 0.99
    MARGIN_RQ128 = 0.98
    RQPICK128 = {('pooler', 128): 'd2s6hzwPg', ('qkv_gate', 128): 'd2s5hzwPg', ('unpooler', 128): 'd2s6hzwPg'}  # RQ-REDG (claude-proj 11-02): RG copies of the 11-01 picks  # ft-proj-kp2c 11-01: ring depth 6 at pooler, unpooler M128 (was d2s5hzwP, ST 5), RQV3 exp #8822
    RQPICK32 = {('pooler', 32): 't32s6hzw-k4', ('qkv_gate', 32): 't32s6hzw-k7', ('unpooler', 32): 't32s6hzw-k2'}
    RQPICK16 = {('qkv_gate', 16): 't16s5hzw-k7'}
    RQPICK32B = {('o', 32): 'h32s5hze2-k2'}
    MARGIN_RQ32 = 0.97
    MARGIN_RS = 0.98
    MARGIN_GX = 0.97
    TOL = {'bf16': 0.004, 'f32': 2e-05}
    _EYE = {}
    FLUSH_MB = 128
    FLUSH_BLOCKS, FLUSH_THREADS = (1056, 256)
    HBM_RATE_TBPS = 3.35
    PROBE_BYTES = 6300032
    DISCRIM_BYTES = 16 << 20
    PAIRS = 8
    FLUSH_CUDA = "\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n#include <c10/cuda/CUDAStream.h>\n\n// READ flush: every 16-byte line is loaded (default .ca policy, so it allocates in L2 and evicts whatever was there).\n// The XOR accumulator is kept live by a comparison that is never true in practice, so no store is needed.\n__global__ void flush_read_kernel(const uint4* __restrict__ p, long n4, float* sink) {\n  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;\n  const long stride = (long)gridDim.x * blockDim.x;\n  unsigned a = 0u, b = 0u, c = 0u, d = 0u;\n  for (; i < n4; i += stride) {\n    uint4 v = p[i];\n    a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;\n  }\n  if ((a & b & c & d) == 0xFFFFFFFFu) sink[0] = 1.0f;\n}\n\n// probe: same access pattern, result written so the loads are live.\n__global__ void probe_read_kernel(const uint4* __restrict__ p, long n4, float* out) {\n  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;\n  const long stride = (long)gridDim.x * blockDim.x;\n  unsigned a = 0u, b = 0u, c = 0u, d = 0u;\n  for (; i < n4; i += stride) {\n    uint4 v = p[i];\n    a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;\n  }\n  if ((a & b & c & d) == 0xFFFFFFFFu) out[0] = 1.0f;\n}\n\n// empty kernel for the graph fixed-cost measurement (132 CTAs, like the judge's probe graph).\n__global__ void nop_kernel(float* p) {\n  if (threadIdx.x == 1024) p[0] = 1.0f;\n}\n\nvoid flush_read(torch::Tensor buf, torch::Tensor sink, int64_t blocks, int64_t threads) {\n  long n4 = (long)(buf.numel() * buf.element_size() / 16);\n  flush_read_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)buf.data_ptr(), n4, sink.data_ptr<float>());\n}\nvoid probe_read(torch::Tensor buf, torch::Tensor out, int64_t blocks, int64_t threads) {\n  long n4 = (long)(buf.numel() * buf.element_size() / 16);\n  probe_read_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)buf.data_ptr(), n4, out.data_ptr<float>());\n}\nvoid nop(torch::Tensor out, int64_t blocks, int64_t threads) {\n  nop_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>());\n}\n"
    FLUSH_CPP = '\n#include <torch/extension.h>\nvoid flush_read(torch::Tensor buf, torch::Tensor sink, int64_t blocks, int64_t threads);\nvoid probe_read(torch::Tensor buf, torch::Tensor out, int64_t blocks, int64_t threads);\nvoid nop(torch::Tensor out, int64_t blocks, int64_t threads);\n'
    _flext = [None]

    def _flushext():
        if _flext[0] is None:
            t0 = time.time()
            _flext[0] = load_inline(name='pw57_flush', cpp_sources=FLUSH_CPP, cuda_sources=FLUSH_CUDA, functions=['flush_read', 'probe_read', 'nop'], extra_cuda_cflags=['-O3', '--use_fast_math'], verbose=False)
            print('BUILD pw57_flush %.1fs' % (time.time() - t0), flush=True)
        return _flext[0]

    class _Flusher:

        def __init__(self, mb=FLUSH_MB):
            self.ext = _flushext()
            self.buf = torch.empty(mb << 20, dtype=torch.uint8, device='cuda')
            self.sink = torch.zeros((), dtype=torch.float32, device='cuda')

        def __call__(self):
            self.ext.flush_read(self.buf, self.sink, FLUSH_BLOCKS, FLUSH_THREADS)
    _FL = [None]
    _OV = [0.0]
    _LAST = [None]

    def _flush():
        if _FL[0] is None:
            _FL[0] = _Flusher()
        return _FL[0]

    def _ev_median(fn, reps=20, fl=True):
        ts = []
        for _ in range(reps):
            if fl:
                _flush()()
            a, b = (torch.cuda.Event(True), torch.cuda.Event(True))
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2]

    def _flush_validate():
        ext = _flushext()
        _flush()
        out = torch.zeros((), dtype=torch.float32, device='cuda')
        print('FLUSH_VALIDATE probes %.2f MB and %.2f MB; cold must be <= %.2f TB/s (pick on the larger probe)' % (PROBE_BYTES / 1000000.0, DISCRIM_BYTES / 1000000.0, HBM_RATE_TBPS), flush=True)
        ok_all = True
        for nb in (PROBE_BYTES, DISCRIM_BYTES):
            buf = torch.empty(nb, dtype=torch.uint8, device='cuda')
            buf.view(torch.float32).normal_()
            fn = lambda: ext.probe_read(buf, out, 528, 256)
            t = _ev_median(fn, fl=False)
            print('FLUSH_VALIDATE %-16s %6.2f MB %7.2f us %6.2f TB/s' % ('warm(no flush)', nb / 1000000.0, t, nb / 1000000000.0 / (t * 1e-06) / 1000.0), flush=True)
            t = _ev_median(fn)
            tb = nb / 1000000000.0 / (t * 1e-06) / 1000.0
            ok = tb <= HBM_RATE_TBPS
            if nb == DISCRIM_BYTES:
                ok_all = ok
            print('FLUSH_VALIDATE %-16s %6.2f MB %7.2f us %6.2f TB/s  %s' % ('read/%dMB' % FLUSH_MB, nb / 1000000.0, t, tb, 'COLD ok' if ok else 'WARM reject'), flush=True)
        print('FLUSH_PICK read/%d %s' % (FLUSH_MB, 'ok' if ok_all else 'WARNING no cold flush'), flush=True)
        return ok_all

    def _capture(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            g.capture_begin()
            fn()
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        return g

    def _replay(graphs, pairs):
        names = list(graphs)
        ev = {n: [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(pairs)] for n in names}
        for p in range(pairs):
            for n in names if p % 2 == 0 else names[::-1]:
                _flush()()
                a, b = ev[n][p]
                a.record()
                graphs[n].replay()
                b.record()
        torch.cuda.synchronize()
        return {n: [a.elapsed_time(b) * 1000.0 for a, b in ev[n]] for n in names}

    def _fixed_cost(pairs=PAIRS):
        ext = _flushext()
        out = torch.zeros((), dtype=torch.float32, device='cuda')
        one = _capture(lambda: ext.nop(out, 132, 128))
        two = _capture(lambda: (ext.nop(out, 132, 128), ext.nop(out, 132, 128)))
        t = _replay({'one': one, 'two': two}, pairs)
        o, w = (statistics.median(t['one']), statistics.median(t['two']))
        _OV[0] = 2 * o - w
        print('FIXED_COST one_node %.2f us two_node %.2f us overhead %.2f us' % (o, w, _OV[0]), flush=True)
        return _OV[0]

    def _paired(fn, base, pairs=PAIRS):
        ga, gb = (_capture(fn), _capture(base))
        t = _replay({'a': ga, 'b': gb}, pairs)
        ta, tb = (t['a'], t['b'])
        ov = _OV[0]
        lim = 0.5 * min(statistics.median(ta), statistics.median(tb))
        if ov > lim:
            print('PAIR ov %.2f clamped to %.2f (times %.2f/%.2f)' % (ov, lim, statistics.median(ta), statistics.median(tb)), flush=True)
            ov = max(0.0, lim)
        r = [(b - ov) / max(a - ov, 0.001) for a, b in zip(ta, tb)]
        pr = [math.sqrt(r[i] * r[i + 1]) for i in range(0, len(r) - 1, 2)]
        return (statistics.median(pr), statistics.median(tb), statistics.median(ta), ov)

    def _time_us(fn, x, out, flush, sink, it=15, base=None):
        if base is None:
            g = _capture(lambda: fn(x, out))
            ts = _replay({'a': g}, it)['a']
            ts.sort()
            return ts[len(ts) // 2]
        ratio, bmed, cmed, ov = _paired(lambda: fn(x, out), lambda: base(x, out), max(2, it // 2))
        _LAST[0] = (ratio, bmed, cmed, ov)
        return bmed / ratio
    RWIN128 = 1.01
    RWIN32 = 1.015
    RWIN_RS = 1.01
    RWIN_GX = 1.015
    GWIN = 1.015

    def _refsel(prov_name, prov_med, base_name, base_med, window):
        if prov_name is not None and prov_med is not None and (prov_med <= base_med * window):
            return (prov_name, prov_med, True)
        return (base_name, base_med, False)

    def _pickrule(ref, cands, margin):
        best = None
        for nm, plan, r in cands:
            if best is None or r > best[2]:
                best = (nm, plan, r)
        if best is not None and best[2] > 1.0 / margin:
            return (best[0], best[1], ref[2] / best[2])
        return ref

    def _validate(fn, w, m, n, f32, gen, exact=None, m_odd=None):
        K = w.shape[1]
        dt = torch.float32 if f32 else torch.bfloat16
        out = torch.empty((m, n), dtype=dt, device=w.device)
        exact = (exact if exact is not None else w)[:n].t().to(dt)
        rows = max(m, 1)
        if K not in _EYE:
            _EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
        eye = _EYE[K]
        for start in range(0, K, rows):
            x = eye[start:start + rows]
            if x.shape[0] < rows:
                x = torch.cat((x, torch.zeros((rows - x.shape[0], K), dtype=x.dtype, device=x.device)))
            fn(x, out)
            got = out[:min(rows, K - start)]
            want = exact[start:start + got.shape[0]] * 8.0
            if not torch.isfinite(got).all() or not torch.equal(got.to(torch.float32), want.to(torch.float32)):
                return (False, 'one-hot mismatch at column %d' % start)
        tol = TOL['f32' if f32 else 'bf16']
        for mm in (rows,) + ((m_odd,) if m_odd else ()):
            x = torch.randn((mm, K), generator=gen, device=w.device).to(torch.bfloat16)
            o = torch.empty((mm, n), dtype=dt, device=w.device)
            fn(x, o)
            ref = x.double() @ w[:n].double().t()
            err = float((o.double() - ref).norm() / ref.norm())
            row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
            if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
                return (False, 'random m=%d rel L2 %.2e row %.2e > %.0e' % (mm, err, row, tol))
        return (True, 'ok')
    ESC_MAX = 0.0004
    LMAX = 8
    PK = 3

    def _package_merge(cnt, L):
        n = len(cnt)
        if n == 1:
            return [1]
        leaves = sorted(((float(q), (i,)) for i, q in enumerate(cnt)))
        cur = list(leaves)
        for _ in range(L - 1):
            pk = [(cur[2 * i][0] + cur[2 * i + 1][0], cur[2 * i][1] + cur[2 * i + 1][1]) for i in range(len(cur) // 2)]
            cur = sorted(leaves + pk, key=lambda t: t[0])
        ln = [0] * n
        for _, syms in cur[:2 * n - 2]:
            for s in syms:
                ln[s] += 1
        return ln

    def _canonical_lsb(lengths):
        order = sorted(range(len(lengths)), key=lambda s: (lengths[s], s))
        code, prev, out = (0, None, [0] * len(lengths))
        for s in order:
            l = lengths[s]
            if prev is not None:
                code = code + 1 << l - prev
            prev = l
            out[s] = int(format(code, '0%db' % l)[::-1], 2)
        return out

    def _geo(geo):
        wr, wk, ku, s, rt = geo[:5]
        return (wr, wk, ku, s, rt)

    def _to_segments(x, T, KC, geo):
        wr, wk, ku, s, rt = _geo(geo)
        gx = T // (wr * rt)
        rest = x.shape[5:]
        x = x.reshape(gx, wr, rt, s, wk, ku, 4, 32, 4, *rest)
        nd = len(rest)
        x = x.permute(3, 0, 4, 1, 7, 5, 2, 6, 8, *range(9, 9 + nd))
        return x.reshape(s * gx * wk * wr, 32, ku * rt * 16, *rest)

    def _gvesc_e(t, c, j, l, v, x, T, geo, dev):
        wr, wk, ku, s, rt = _geo(geo)
        gx, nw = (T // (wr * rt), wr * wk)
        out = torch.full((gx * s * nw * 32,), -1, dtype=torch.int64, device=dev)
        if len(t):
            gw = (c // (wk * ku) * gx + t // (wr * rt)) * nw + c // ku % wk * wr + t // rt % wr
            seq = c % ku * rt + t % rt
            o = torch.argsort(gw * 4096 + seq)
            gw, ent = (gw[o], (seq << 20 | l << 15 | j * 4 + v // 2 << 11 | v % 2 << 10 | x)[o])
            rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
            if int(rank.max()) >= 32:
                return None
            out[gw * 32 + rank] = ent
        return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()

    def _prefix_code(cnt, k=PK, L=LMAX):
        n, P = (len(cnt), 2 ** k)
        order = sorted(range(n), key=lambda s: (-cnt[s], s))
        p = [float(cnt[s]) for s in order]
        cum = [0.0]
        for x in p:
            cum.append(cum[-1] + x)
        INF = float('inf')
        D = [[INF] * (P + 1) for _ in range(n + 1)]
        B = [[None] * (P + 1) for _ in range(n + 1)]
        D[0][0] = 0.0
        for i in range(n):
            for u in range(P + 1):
                d = D[i][u]
                if d == INF:
                    continue
                for l in range(1, k + 1):
                    w = 2 ** (k - l)
                    if u + w <= P and d + p[i] * l < D[i + 1][u + w]:
                        D[i + 1][u + w], B[i + 1][u + w] = (d + p[i] * l, (i, u, 's', l))
                if u + 1 <= P:
                    for lb in range(k + 1, L + 1):
                        j = min(n, i + 2 ** (lb - k))
                        v = d + (cum[j] - cum[i]) * lb
                        if v < D[j][u + 1]:
                            D[j][u + 1], B[j][u + 1] = (v, (i, u, 'b', lb))
        u = min(range(P + 1), key=lambda q: D[n][q])
        assert D[n][u] < INF, 'no prefix code fits'
        items, i = ([], n)
        while i > 0:
            pi, pu, kind, l = B[i][u]
            items.append((kind, l, order[pi:i]))
            i, u = (pi, pu)
        items.reverse()
        items.sort(key=lambda it: it[1] if it[0] == 's' else k)
        lengths, codes, tab = ([0] * n, [0] * n, [L] * P)
        code, prev = (0, None)
        for kind, l, syms in items:
            vl = l if kind == 's' else k
            if prev is not None:
                code = code + 1 << vl - prev
            prev = vl
            pre = int(format(code, '0%db' % vl)[::-1], 2)
            if kind == 's':
                lengths[syms[0]], codes[syms[0]] = (l, pre)
                for w in range(P):
                    if w & 2 ** l - 1 == pre:
                        tab[w] = l
            else:
                tab[pre] = l
                for j, s in enumerate(syms):
                    lengths[s], codes[s] = (l, pre | j << k)
        return (lengths, codes, tab)

    def _wpp(ilp):
        return 1

    def _substreams(x, ilp):
        nseg, _, n = x.shape[:3]
        rest = x.shape[3:]
        x = x.reshape(nseg, 32, n // 16, ilp, 16 // ilp, *rest)
        x = x.permute(0, 3, 1, 2, 4, *range(5, 5 + len(rest)))
        return x.reshape(nseg, ilp, 32, n // ilp, *rest)

    def pack_e(fr, geo, layer='?', verbose=True, ilp=1):
        t0 = time.time()
        dev = fr.device
        T, KC = fr.shape[:2]
        wr, wk, ku, s, rt = _geo(geo)
        assert wk * ku * s == KC and T % (wr * rt) == 0 and (ilp in (1, 2, 4)), (geo, T, KC, ilp)
        b = fr.reshape(T, KC, 4, 32, 8).contiguous().view(torch.int16).int() & 65535
        e8 = b >> 7 & 255
        plane = b >> 8 & 128 | b & 127
        n = b.numel()
        cnt = torch.bincount(e8.flatten(), minlength=256)
        val = torch.argsort(cnt, descending=True, stable=True)
        rank = torch.empty(256, dtype=torch.long, device=dev)
        rank[val] = torch.arange(256, device=dev)
        rk = rank[e8].view(T, KC, 4, 32, 4, 2)
        pid = rk[..., 0] * 256 + rk[..., 1]
        pc = torch.bincount(pid.flatten(), minlength=65536)
        order = torch.argsort(pc, descending=True, stable=True)
        npos = int((pc > 0).sum())
        pcf = pc.view(256, 256)
        N = None
        for cand in list(range(16, 256, 8)) + [256]:
            cand = min(cand, npos)
            C = torch.zeros(65536, dtype=torch.bool, device=dev)
            C[order[:cand]] = True
            C = C.view(256, 256)
            one = C.any(1)[:, None] | C.any(0)[None, :]
            esc = int((pcf * ~C * (2 - one.long())).sum())
            if esc <= ESC_MAX * n or cand == npos:
                N = cand
                break
        syms = order[:N]
        C = torch.zeros(65536, dtype=torch.bool, device=dev)
        C[syms] = True
        Cm = C.view(256, 256)
        a_i = torch.arange(256, device=dev)
        rowbest = torch.where(Cm, pcf, -1).argmax(1)
        colbest = torch.where(Cm, pcf, -1).argmax(0)
        A, B = torch.meshgrid(a_i, a_i, indexing='ij')
        ph = torch.where(Cm, A * 256 + B, torch.where(Cm.any(1)[:, None], A * 256 + rowbest[:, None], torch.where(Cm.any(0)[None, :], colbest[None, :] * 256 + B, syms[0].expand(256, 256))))
        ph = ph.flatten()
        eff = torch.bincount(ph[pid.flatten()], minlength=65536)
        symlist = syms.tolist()
        ln, code, tab = _prefix_code([max(int(eff[x]), 1) for x in symlist])
        sym_len = torch.zeros(65536, dtype=torch.long, device=dev)
        sym_code = torch.zeros(65536, dtype=torch.long, device=dev)
        sym_len[syms] = torch.tensor(ln, device=dev)
        sym_code[syms] = torch.tensor(code, device=dev)
        x = torch.arange(256, device=dev)
        sv = torch.tensor(symlist, device=dev)
        ent = val[sv // 256] << 7 | val[sv % 256] << 23 | torch.tensor(ln, device=dev)
        hit = x[None, :] & 2 ** torch.tensor(ln, device=dev)[:, None] - 1 == torch.tensor(code, device=dev)[:, None]
        assert bool((hit.sum(0) <= 1).all())
        lut = (hit.long() * ent[:, None]).sum(0)
        tabv = sum((t << 8 * i for i, t in enumerate(tab)))
        lut = torch.cat((lut, torch.tensor([tabv & 4294967295, tabv >> 32], device=dev)))
        php = ph[pid]
        pr = torch.stack((php // 256, php % 256), -1)
        mis = pr != rk
        ei = mis.nonzero()
        t_, c_, j_, l_, i_, h_ = ei.unbind(1)
        xr = (val[rk[mis]] ^ val[pr[mis]]).long()
        escl = _gvesc_e(t_, c_, j_, l_, 2 * i_ + h_, xr, T, geo, dev)
        if escl is None:
            if verbose:
                print('STATS_E %s escape list overflow (esc=%.5f)' % (layer, len(ei) / n))
            return None
        L = _substreams(_to_segments(sym_len[php], T, KC, geo), ilp)
        V = _substreams(_to_segments(sym_code[php], T, KC, geo), ilp)
        nseg = L.shape[0]
        wpp = _wpp(ilp)
        off = torch.cumsum(L, 3) - L
        tot = L.sum(3)
        P = (tot.flatten(1).max(1).values + 32 * wpp - 1) // (32 * wpp)
        soff = torch.zeros(nseg + 1, dtype=torch.long, device=dev)
        soff[1:] = torch.cumsum(P * 32 * ilp * wpp, 0)
        nwords = int(soff[-1])
        wd, sh = (off >> 5, off & 31)
        lane = torch.arange(32, device=dev)[None, None, :, None]
        sub = torch.arange(ilp, device=dev)[None, :, None, None]
        rot = lane >> 3 & 3 if wpp == 4 else 0
        gword = lambda w: soff[:-1, None, None, None] + ((sub * P[:, None, None, None] + w // wpp) * 32 + lane) * wpp + (w % wpp ^ rot)
        words = torch.zeros(nwords + 4, dtype=torch.long, device=dev)
        words.scatter_add_(0, gword(wd).flatten(), (V << sh & 4294967295).flatten())
        spill = sh + L > 32
        words.scatter_add_(0, gword(wd + 1)[spill], (V >> 32 - sh)[spill])
        words = words[:nwords]
        stream = torch.where(words >= 2 ** 31, words - 2 ** 32, words).int()
        pl = plane.to(torch.uint8)
        p0 = pl[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        p1 = pl[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
        planeb = torch.stack((p0, p1), 2).contiguous()
        lut32 = torch.where(lut >= 2 ** 31, lut - 2 ** 32, lut).int()
        stream_bits = nwords * 32
        pad_bits = stream_bits - int(tot.sum())
        total_bits = 8 * n + stream_bits + 32 * (nseg + 1) + 32 * 258 + 32 * escl.numel()
        st = dict(bits=total_bits / n, esc=len(ei) / n, maxpad=pad_bits / stream_bits, maxpad_bits=pad_bits / n, N=N, code_bits=float(tot.sum()) / n, secs=time.time() - t0)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
            st['secs'] = time.time() - t0
        if verbose:
            print('STATS_E %s ilp%d bits=%.4f esc=%.5f maxpad=%.4f (code %.4f, pad %.4f bits/w, alphabet %d, len tab %s, %.2f s)' % (layer, ilp, st['bits'], st['esc'], st['maxpad'], 8 + st['code_bits'], st['maxpad_bits'], N, ''.join(map(str, tab)), st['secs']))
        return dict(plane=planeb, lut=lut32, stream=stream, soff=soff.int(), esc=escl, ilp=ilp, stats=st)

    def unpack_e(pk, T, KC, geo, ED=16):
        dev = pk['stream'].device
        wr, wk, ku, s, rt = _geo(geo)
        K = pk['ilp']
        NS = 4 // K
        M32 = 4294967295
        words = pk['stream'].long() & M32
        lut = pk['lut'].long() & M32
        tab = torch.tensor([int(lut[256 + i // 4]) >> 8 * (i % 4) & 255 for i in range(8)], device=dev)
        lut = lut[:256]
        soff = pk['soff'].long()
        nseg = soff.numel() - 1
        wpp = _wpp(K)
        P = (soff[1:] - soff[:-1]) // (32 * K * wpp)
        lane = torch.arange(32, device=dev)[None, None, :]
        sub = torch.arange(K, device=dev)[None, :, None]
        rot = lane >> 3 & 3 if wpp == 4 else 0
        z = torch.zeros(nseg, K, 32, dtype=torch.long, device=dev)
        lo, hi, Vr, ptr, iss = (z.clone(), z.clone(), z.clone(), z.clone(), z.clone())
        NU = ku * rt
        E = torch.zeros(nseg, K, 32, NU, NS, 4, dtype=torch.long, device=dev)
        Pl = P[:, None, None].expand_as(z)
        groups = []
        ES, NI = (ED // K, NS)

        def issue():
            nonlocal iss
            for _ in range(NI):
                go = (iss < Pl) & (iss < ptr // wpp + ES)
                iss = iss + go.long()
            groups.append(iss.clone())
        for _ in range(3):
            issue()
        for un in range(NU):
            issue()
            landed = groups[len(groups) - 1 - 2]
            for t in range(NS):
                need = Vr & 96 == 0
                pc = ptr // wpp
                inb = pc < Pl
                rd = need & inb
                assert bool((pc < landed)[rd].all()), 'ring: piece not landed'
                assert bool((pc + ES > iss - 1)[rd].all()), 'ring: slot overwritten'
                gi = soff[:-1, None, None] + ((sub * P[:, None, None] + pc) * 32 + lane) * wpp + (ptr % wpp ^ rot)
                w = torch.where(need & inb, words[gi.clamp(max=words.numel() - 1)], 0)
                at = Vr & 31
                lo = torch.where(need, lo | w << at & M32, lo)
                hi = torch.where(need, hi | (w >> 32 - at) * (at > 0), hi)
                Vr = torch.where(need, Vr + 32 & M32, Vr)
                ptr = ptr + need.long()
                for q in range(4):
                    n_ = tab[lo & 7]
                    E[..., un, t, q] = lut[lo & 255]
                    lo, hi = ((lo >> n_ | hi << 32 - n_) & M32, hi >> n_)
                    Vr = Vr - n_ & M32
        E = E.permute(0, 2, 3, 1, 4, 5).reshape(nseg, 32, NU, 4, 4)
        gx = T // (wr * rt)
        E = E.view(s, gx, wk, wr, 32, ku, rt, 4, 4).permute(1, 3, 6, 0, 2, 5, 7, 4, 8).reshape(T, KC, 4, 32, 4)
        pl = pk['plane'].long()
        pb = pl.view(T, KC, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(T, KC, 4, 32, 8)
        lowh, hih = (pb[..., 0::2], pb[..., 1::2])
        dup0, dup1 = (lowh | lowh << 8, hih | hih << 8)
        m = 32895
        v0 = E & ~m & 65535 | dup0 & m
        v1 = E >> 16 & ~m & 65535 | dup1 & m
        vals = torch.stack((v0, v1), -1).reshape(T, KC, 4, 32, 8)
        esc = pk['esc'].long() & M32
        ent = esc[esc != M32]
        if len(ent):
            gwi = (esc != M32).nonzero().flatten() // 32
            seq, ln_, r, half, x = (ent >> 20, ent >> 15 & 31, ent >> 11 & 15, ent >> 10 & 1, ent & 255)
            nw = wr * wk
            wwr, wwk, g2 = (gwi % nw % wr, gwi % nw // wr, gwi // nw)
            bx, by = (g2 % gx, g2 // gx)
            t = (bx * wr + wwr) * rt + seq % rt
            c = (by * wk + wwk) * ku + seq // rt
            v = r % 4 * 2 + half
            vals[t, c, r // 4, ln_, v] ^= x << 7
        return vals.int()

    def _frag_bits(fr):
        return fr.reshape(*fr.shape[:2], 4, 32, 8).contiguous().view(torch.int16).int() & 65535

    def _gepack(st, layer, inst, n):
        fmt, mt, stg, wr, wk, ku, s, rt, xs, v = inst
        ed = 32 if v >> 19 & 1 else 16
        ilp = 1 << (v >> 22 & 3)
        geo = (wr, wk, ku, s, rt)
        cache = st.setdefault('gepk', {})
        key = (layer, n, geo, ilp, ed)
        if key in cache:
            return cache[key]
        t0 = time.time()
        fr = st[layer][0][:n // 16]
        T, KC = fr.shape[:2]
        tag = '%s n=%d g%d.%d.%d.%d.%d' % (layer, n, wr, wk, ku, s, rt)
        base = (layer, n, geo, ilp)
        if base not in cache:
            cache[base] = pack_e(fr, geo, tag, ilp=ilp)
            if fr.is_cuda:
                torch.cuda.synchronize()
            print('PREP gepack %s ilp%d pack_e %.2fs' % (tag, ilp, time.time() - t0), flush=True)
        pk = cache[base]
        if pk is not None:
            if pk['stats']['bits'] >= 12.0:
                print('GE %s ilp%d: %.3f bits >= 12, not served' % (tag, ilp, pk['stats']['bits']), flush=True)
                pk = None
            else:
                try:
                    good = torch.equal(unpack_e(pk, T, KC, geo, ed), _frag_bits(fr))
                except AssertionError as err:
                    print('GE %s ilp%d ed%d: %s, not served' % (tag, ilp, ed, err), flush=True)
                    good = False
                if not good:
                    print('GE %s ilp%d ed%d: reference unpack failed, not served' % (tag, ilp, ed), flush=True)
                    pk = None
        cache[key] = pk
        if fr.is_cuda:
            torch.cuda.synchronize()
        print('PREP gepack %s ilp%d ed%d %s in %.2fs' % (tag, ilp, ed, 'proven bit-exact' if pk is not None else 'declined', time.time() - t0), flush=True)
        return pk

    def _gxplan(st, layer, inst, n, packs):
        fmt, mt, stg, wr, wk, ku, s, rt, xs, v = inst
        if fmt == 4:
            pk = _gepack(st, layer, inst, n)
            if pk is None:
                return None
            return (GVI.index(inst), pk['plane'], pk['esc'], pk['lut'].data_ptr(), n, pk['stream'], pk['soff'].data_ptr(), pk)
        if not fmt & 1:
            frs = list(st[layer]) if fmt == 2 else [st[layer][0]]
            return (GVI.index(inst), frs[0], st['gvnoesc'], 0, n, frs[-1], 0)
        if layer not in packs:
            return None
        css, esc = packs[layer]
        e = _gvesc(esc, n // 16, (wr, wk, ku, s, rt, xs))
        if e is None:
            return None
        cs = css[v & 1]
        src = [c[0] for c in cs]
        return (GVI.index(inst), src[0], e, cs[0][1], n, src[-1], cs[-1][1])

    def _gxbake(st):
        ext = _gvext()
        dev = st['qkv_gate_raw'].device
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(1234)
        packs = dict(st.get('gvc12', {}))
        frs = list(st['router'])
        rc = [[_c12(f, dv) for f in frs] for dv in (0, 1)] if _NCR('router', (1, 8, 16, 32, 128, 256)) else [[None]]
        if all((c is not None for cs in rc for c in cs)):
            packs['router'] = (rc, torch.cat([torch.cat((c[2], torch.full_like(c[2][:, :1], h)), 1) for h, c in enumerate(rc[1])]))
            print('GX router c12 escapes hi %d lo %d' % (len(rc[1][0][2]), len(rc[1][1][2])), flush=True)
        st['gvnoesc'] = torch.full((1 << 16,), -1, dtype=torch.int32, device=dev)
        res_all = {}
        rw = st['router_raw']
        rexact = rw.to(torch.bfloat16).float() + (rw - rw.to(torch.bfloat16).float()).to(torch.bfloat16).float()
        todo = []
        for layer in ('qkv_gate', 'o', 'pooler', 'unpooler', 'router'):
            for m in (1, 8, 16, 32, 128, 256):
                ps = [(nm, g, v) for nm, ly, ms, g, v in GXP if ly == layer and m in ms]
                if ps and _NC(layer, m):
                    todo.append((layer, m, ps))
        for layer, m, ps in todo:
            f32 = layer == 'router'
            w = st[layer + '_raw']
            K = w.shape[1]
            n = 1024 if layer == 'unpooler' and m <= 8 else w.shape[0]
            x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.float32 if f32 else torch.bfloat16, device=dev)
            r6 = lambda xx, oo, layer=layer, n=n: _r6(xx, layer, n, st)
            best = ('r6', None, _time_us(r6, x, out, flush, sink))
            cands = []
            print('BAKE %s m=%d r6 %.2f (ref)' % (layer, m, best[2]), flush=True)
            for name, geo, v in ps:
                if time.time() - _T0 > PREPARE_BUDGET_S:
                    print('BAKE %s m=%d %s skipped-budget' % (layer, m, name), flush=True)
                    continue
                try:
                    inst = _gxinst(geo, v, m)
                    plan = _gxplan(st, layer, inst, n, packs)
                    if plan is None:
                        print('BAKE %s m=%d %s declined-%s' % (layer, m, name, 'pack' if inst[0] == 4 else 'escapes'), flush=True)
                        continue
                    a = (plan[1], plan[5], x, out, plan[2], st['gvws'], st['gvcnt'], plan[3], plan[6])
                    grid = (m + 8 * inst[1] - 1) // (8 * inst[1]) * (n // (16 * inst[3] * inst[7])) * inst[6]
                    res = int(ext.gvocc(plan[0], *a))
                    if inst[6] > 1 and (not v & 4) and (not v >> 26 & 15) and (res < grid):
                        print('BAKE %s m=%d %s declined-occ %d<%d' % (layer, m, name, res, grid), flush=True)
                        continue
                    if _gvcall(st, plan, x, out) != 0:
                        print('BAKE %s m=%d %s ERROR launch' % (layer, m, name), flush=True)
                        continue
                    fn = lambda xx, oo, plan=plan: _gvcall(st, plan, xx, oo)
                    ok, msg = _validate(fn, w, m, n, f32, gen, rexact if f32 else None, {8: 5, 16: 9, 32: 17, 128: 121, 256: 250}.get(m))
                    if not ok:
                        print('BAKE %s m=%d %s INVALID %s' % (layer, m, name, msg), flush=True)
                        continue
                    us = _time_us(fn, x, out, flush, sink)
                except Exception as error:
                    print('BAKE %s m=%d %s ERROR %s' % (layer, m, name, str(error).splitlines()[-1][:160]), flush=True)
                    continue
                print('BAKE %s m=%d %s %.2f (ref r6 %.2f)%s' % (layer, m, name, us, best[2], '' if res >= grid else ' (res %d<%d)' % (res, grid)), flush=True)
                res_all[layer, m, name] = (us, fn)
                cands.append((us, name, plan))
            prov = next((c for c in cands if c[1] == PROVEN_GX.get((layer, m))), None)
            refn, refp, refmed = ('r6', None, best[2])
            if prov is not None:
                rn, rm, isp = _refsel(prov[1], prov[0], 'r6', best[2], RWIN_GX)
                if isp:
                    refn, refp, refmed = (rn, prov[2], rm)
            cl = [(c[1], c[2], refmed / c[0]) for c in cands if not (refp is not None and c is prov)]
            best = _pickrule((refn, refp, refmed), cl, MARGIN_GX)
            if _PRUNE and (layer, m) in FORCE_GX and (prov is not None):
                best = (prov[1], prov[2], prov[0])
            if best[1] is not None:
                st['sel'][layer, m] = best[1]
            print('PICK %s m=%d %s %.2f (ref %s %.2f)' % (layer, m, best[0], best[2], refn, refmed), flush=True)
            if P1ALT and best[1] is not None and (layer in ('router', 'unpooler')) and (m <= 32) and (time.time() - _T0 < PREPARE_BUDGET_S - 30):
                fb = lambda xx, oo, plan=best[1]: _gvcall(st, plan, xx, oo)
                tb, tr = ([], [])
                for _ in range(3):
                    tb.append(_time_us(fb, x, out, flush, sink, 21))
                    tr.append(_time_us(r6, x, out, flush, sink, 21))
                print('PROBE p1alt %s m=%d %s %.2f r6=%.2f delta=%+.2f' % (layer, m, best[0], min(tb), min(tr), min(tb) - min(tr)), flush=True)
            if layer == 'pooler' and m in (1, 16):
                cand = sorted(((v_[0], k[2], v_[1]) for k, v_ in res_all.items() if k[:2] == (layer, m) and k[2].startswith('ge-')))
                if not cand:
                    print('PROBE ecod pooler m=%d none' % m, flush=True)
                elif time.time() - _T0 > PREPARE_BUDGET_S:
                    print('PROBE ecod pooler m=%d skipped-budget' % m, flush=True)
                else:
                    tb, tr = ([], [])
                    for _ in range(3):
                        tb.append(_time_us(cand[0][2], x, out, flush, sink, 21))
                        tr.append(_time_us(r6, x, out, flush, sink, 21))
                    print('PROBE ecod pooler m=%d %s %.2f r6=%.2f delta=%+.2f' % (m, cand[0][1], min(tb), min(tr), min(tb) - min(tr)), flush=True)
    RWCU = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_bf16.h>\n#include <cuda.h>\n#include <stdint.h>\n@@WG@@\n__device__ __forceinline__ void rw_cpa(uint32_t dst, const void* src, uint32_t sz) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");\n}\n__device__ __forceinline__ void rw_cpwait(int n) {  // n is a constant after unrolling: the switch folds\n  switch (n) {\n    case 7: asm volatile("cp.async.wait_group 7;\\n" ::: "memory"); break;\n    case 6: asm volatile("cp.async.wait_group 6;\\n" ::: "memory"); break;\n    case 5: asm volatile("cp.async.wait_group 5;\\n" ::: "memory"); break;\n    case 4: asm volatile("cp.async.wait_group 4;\\n" ::: "memory"); break;\n    case 3: asm volatile("cp.async.wait_group 3;\\n" ::: "memory"); break;\n    case 2: asm volatile("cp.async.wait_group 2;\\n" ::: "memory"); break;\n    case 1: asm volatile("cp.async.wait_group 1;\\n" ::: "memory"); break;\n    default: asm volatile("cp.async.wait_group 0;\\n" ::: "memory"); break;\n  }\n}\n// K-major, 128B swizzle: start >> 4, LBO 1 (unused), SBO 1024 B (8 rows x 128 B), base offset 0, mode 1 << 62\n__device__ __forceinline__ uint64_t rw_desc(uint32_t a) {\n  return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n}\n__device__ __forceinline__ void rw_red4(float* a, float4 v) {\n  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n}\ntemplate <int NA> __device__ __forceinline__ void rw_keep(float* d) {\n#pragma unroll\n  for (int i = 0; i < NA; i++) asm volatile("" : "+f"(d[i]) :: "memory");\n}\ntemplate <int WN> __device__ __forceinline__ void rw_mma(float* d, uint64_t a, uint64_t b) {\n  if constexpr (WN == 128) rw_mma128(d, a, b); else rw_mma256(d, a, b);\n}\n// slot = one 64-k chunk: x rows [0, TOKS), hi rows [TOKS, TOKS + 64), lo rows [TOKS + 64, TOKS + 128), 128 B each;\n// 16-B column c of row r at slot + r * 128 + ((c ^ (r & 7)) << 4) (TOKS % 8 == 0: the hi / lo tiles keep the phase).\n// MODE bits: 1 loads only (ladder), 2 no reductions (ladder), 4 self-zeroing (no memset node: the first CTA of each\n// output tile to arrive in a call zeroes the tile and releases a per-tile flag; the others acquire it before their\n// reds; per-tile arrival counters are monotonic across calls, so nothing is reset). CL > 1: cluster of CL K-splits\n// pre-reduces its partials through DSMEM, each CTA then reds 1/CL of the token rows.\n__device__ __forceinline__ int rw_ldacq(const int* p) {\n  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory"); return v;\n}\n__device__ __forceinline__ void rw_strel(int* p, int v) {\n  asm volatile("st.release.gpu.global.s32 [%0], %1;\\n" :: "l"(p), "r"(v) : "memory");\n}\n__device__ __forceinline__ unsigned long long rw_gt() {\n  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;\\n" : "=l"(t) :: "memory"); return t;\n}\n__device__ __forceinline__ void rw_csync() {\n  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");\n}\ntemplate <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>\n__global__ void __launch_bounds__(128, MINB) rwk(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ hi,\n                                                 const __nv_bfloat16* __restrict__ lo, float* out, int m, int N, int K,\n                                                 int* cnt, int slot) {\n#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  __trap();  // an unexpected plain sm_90 pass compiles to a stub instead of failing the extension\n#else\n  constexpr bool RING = NBUF < NSTG;\n  constexpr int QT = KR / 16, QS = QT / NSTG, CPS = 2 * QS, NSLOT = RING ? NBUF : KR / 64;\n  constexpr int ROWS = TOKS + 128, SB = ROWS * 128, NA = TOKS / 2, NH = TOKS / WN, SP = 68, LI = ROWS * CPS / 128;\n  static_assert(KR % 64 == 0 && QT % NSTG == 0 && (ROWS * CPS) % 128 == 0, "stages");\n  static_assert(RING ? QS == 4 : NBUF == NSTG, "a ring stage is one 64-k chunk");\n  static_assert(TOKS % WN == 0 && TOKS * SP * 4 <= NSLOT * SB, "epilogue staging");\n  extern __shared__ uint8_t rw_smem[];\n  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rw_smem), base = (raw + 1023u) & ~1023u;\n  float* sd = (float*)(rw_smem + (base - raw));\n  const int n0 = blockIdx.x * 64, k0 = blockIdx.y * KR, t0 = blockIdx.z * TOKS, tid = threadIdx.x;\n  constexpr bool ST = (MODE & 16) != 0;  // MODE 16: globaltimer stamps by thread 0 into cnt[8192..] (8 x u64 per CTA)\n  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n  if (ST && tid == 0) ts[0] = rw_gt();\n  auto load = [&](int s) {\n#pragma unroll\n    for (int it = 0; it < LI; it++) {\n      const int i = tid + it * 128, r = i / CPS, cc = s * CPS + i % CPS, c = cc & 7;\n      const uint32_t dst = base + ((cc >> 3) % NSLOT) * SB + r * 128 + ((c ^ (r & 7)) << 4);\n      if (r < TOKS) {\n        const int tok = t0 + r;\n        rw_cpa(dst, x + (size_t)min(tok, m - 1) * K + k0 + cc * 8, tok < m ? 16u : 0u);\n      } else if (r < TOKS + 64) {\n        rw_cpa(dst, hi + (size_t)(n0 + r - TOKS) * K + k0 + cc * 8, 16u);\n      } else {\n        rw_cpa(dst, lo + (size_t)(n0 + r - TOKS - 64) * K + k0 + cc * 8, 16u);\n      }\n    }\n  };\n  float d[NA];\n#pragma unroll\n  for (int i = 0; i < NA; i++) d[i] = 0.f;\n#pragma unroll\n  for (int s = 0; s < (RING ? NBUF : NSTG); s++) {\n    load(s);\n    asm volatile("cp.async.commit_group;\\n" ::: "memory");\n  }\n  if (ST && tid == 0) ts[1] = rw_gt();\n  const int rows = min(TOKS, m - t0);\n  int* ctr = cnt + (slot * 64 + blockIdx.x + gridDim.x * blockIdx.z) * 2;  // per-tile arrival counter (monotonic)\n  int arrived = 0;\n  if constexpr ((MODE & 4) != 0) {  // self-zeroing: each of the G K-split CTAs zeroes 1/G of the tile, then arrives\n    const int G = (int)gridDim.y, E = rows * 16, e0 = (int)blockIdx.y * E / G, e1 = ((int)blockIdx.y + 1) * E / G;\n    for (int i = e0 + tid; i < e1; i += 128) {\n      const int r = i >> 4, c4 = i & 15;\n      *(float4*)(out + (size_t)(t0 + r) * N + n0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    __syncthreads();\n    if (tid == 0) asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(arrived) : "l"(ctr) : "memory");\n  }\n  rw_keep<NA>(d);\n  asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n#pragma unroll\n  for (int s = 0; s < NSTG; s++) {\n    rw_cpwait(RING ? (s == 0 ? NBUF - 1 : NBUF - 2) : NSTG - 1 - s);  // stage s landed (this thread\'s copies)\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");     // generic (cp.async) writes -> wgmma reads\n    __syncthreads();\n    if (ST && tid == 0 && s == 0) ts[2] = rw_gt();\n    if (ST && tid == 0 && s == NSTG - 1) ts[3] = rw_gt();\n#pragma unroll\n    for (int qq = 0; qq < QS; qq++) {\n      const int q = s * QS + qq;\n      const uint32_t sb = base + ((q >> 2) % NSLOT) * SB + (q & 3) * 32;\n      const uint64_t dh = rw_desc(sb + TOKS * 128), dl = rw_desc(sb + (TOKS + 64) * 128);\n#pragma unroll\n      for (int h = 0; h < NH; h++) {\n        const uint64_t db = rw_desc(sb + h * WN * 128);\n        if constexpr (!(MODE & 1)) {  // MODE 1 (ladder): loads only, no wgmma\n          rw_mma<WN>(d + h * (WN / 2), dh, db);\n          rw_mma<WN>(d + h * (WN / 2), dl, db);\n        }\n      }\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    if constexpr (RING) {\n      if (s >= 1) {  // stage s - 1\'s wgmmas done in every warp -> refill its slot with stage s - 1 + NBUF\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        __syncthreads();\n        if (s - 1 + NBUF < NSTG) load(s - 1 + NBUF);\n        asm volatile("cp.async.commit_group;\\n" ::: "memory");  // possibly empty: keeps the group count uniform\n        rw_keep<NA>(d);\n        asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n      }\n    }\n  }\n  if constexpr ((MODE & 4) != 0) {  // every slice of this call\'s tile zeroed (arrivals of a call are contiguous); polled\n    if (tid == 0) {                 // while the last wgmmas run, ordered before the reds by the staging barriers\n      const int G = (int)gridDim.y, target = (arrived / G + 1) * G;\n      while (rw_ldacq(ctr) < target) { }\n    }\n    __syncwarp();\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n  rw_keep<NA>(d);\n  __syncthreads();  // every warp\'s wgmmas are done before the staging overwrites the tiles\n  if (ST && tid == 0) ts[4] = rw_gt();\n  const int lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n#pragma unroll\n  for (int h = 0; h < NH; h++)\n#pragma unroll\n    for (int i = 0; i < WN / 8; i++) {  // D: d[4i + e] = (row 16w + g (+8 for e >= 2), token 8i + 2t (+1 for odd e))\n      const int tok = h * WN + 8 * i + 2 * t, n = 16 * w + g;\n      const float* e = d + h * (WN / 2) + 4 * i;\n      sd[tok * SP + n] = e[0]; sd[(tok + 1) * SP + n] = e[1];\n      sd[tok * SP + n + 8] = e[2]; sd[(tok + 1) * SP + n + 8] = e[3];\n    }\n  if constexpr (CL > 1) rw_csync(); else __syncthreads();\n  if (ST && tid == 0) ts[5] = rw_gt();\n  const int nr = (MODE & 2) ? 0 : rows;  // MODE 2 (ladder): no reductions\n  if constexpr (CL == 1) {\n    // MODE 8: rotate the row order by K split, so the G CTAs of a tile (finishing together) hit different lines\n    const int rot = (MODE & 8) ? (int)blockIdx.y * (nr / (int)gridDim.y + 1) : 0;\n    for (int i = tid; i < nr * 16; i += 128) {\n      int r = (i >> 4) + rot;\n      r = (MODE & 8) ? r % nr : r;\n      const int c4 = i & 15;\n      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, *(const float4*)(sd + r * SP + 4 * c4));\n    }\n  } else {\n    uint32_t rk;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n    uint32_t rem[CL];\n#pragma unroll\n    for (int q = 0; q < CL; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rem[q]) : "r"(base), "r"(q));\n    const int mine = nr > (int)rk ? (nr - (int)rk + CL - 1) / CL : 0;  // token rows rk, rk + CL, ...\n    for (int i = tid; i < mine * 16; i += 128) {\n      const int r = (int)rk + CL * (i >> 4), c4 = i & 15;\n      const uint32_t off = (uint32_t)(r * SP + 4 * c4) * 4u;\n      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n      for (int q = 0; q < CL; q++) {\n        float4 v;\n        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rem[q] + off) : "memory");\n        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;\n      }\n      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, a);\n    }\n    rw_csync();  // no CTA leaves while a peer may still read its staging\n  }\n  if constexpr (ST) {\n    __syncthreads();\n    if (tid == 0) {\n      ts[6] = rw_gt();\n      unsigned long long* dbg = (unsigned long long*)(cnt + 16384) + 8 * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));\n#pragma unroll\n      for (int j = 0; j < 7; j++) dbg[j] = ts[j];\n      uint32_t sm; asm volatile("mov.u32 %0, %%smid;\\n" : "=r"(sm));\n      dbg[7] = sm;\n    }\n  }\n#endif\n}\ntemplate <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>\nstatic int rw_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, int m, int N, int K,\n                 int* cnt, int slot, cudaStream_t st) {\n  constexpr int NSLOT = NBUF < NSTG ? NBUF : KR / 64, SM = NSLOT * (TOKS + 128) * 128 + 1024;\n  if (N % 64 || K % KR || m < 1 || (K / KR) % CL || (N / 64) * ((m + TOKS - 1) / TOKS) > 64) return -4;\n  auto kern = rwk<KR, NSTG, NBUF, TOKS, WN, MINB, MODE, CL>;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3(128, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at;\n  cfg.numAttrs = CL > 1 ? 1 : 0;\n  if (cudaLaunchKernelEx(&cfg, kern, x, hi, lo, out, m, N, K, cnt, slot) != cudaSuccess) return (int)cudaGetLastError();\n  return (int)cudaGetLastError();\n}\ntemplate <int KR, int NSTG, int NBUF, int TOKS, int WN, int MINB, int MODE, int CL>\nstatic int rw_occ(int m, int N, int K) {  // max co-resident clusters (CL > 1) or CTAs per SM (CL == 1)\n  constexpr int NSLOT = NBUF < NSTG ? NBUF : KR / 64, SM = NSLOT * (TOKS + 128) * 128 + 1024;\n  auto kern = rwk<KR, NSTG, NBUF, TOKS, WN, MINB, MODE, CL>;\n  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n  int n = -1;\n  if (CL == 1) {\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 128, SM) != cudaSuccess) { cudaGetLastError(); return -7; }\n    return n;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3(128, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = CL; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -8; }\n  return n;\n}\n// ---- pw29m: rtk = warp-specialised TMA router. Warps 0-3: the consumer warpgroup (wgmma, self-zeroing, epilogue);\n// warp 4 lane 0: producer issuing per 64-k stage three 2D TMA boxes (x {64, TOKS}, hi {64, 64}, lo {64, 64}, 128B\n// swizzle, x rows >= m zero-filled) into an NBUF-slot ring guarded by full / empty mbarriers. Slot layout, descriptors,\n// wgmma and epilogue are rwk\'s. MODE: 4 self-zeroing, 16 stamps (as rwk).\nstruct alignas(64) RtMap { unsigned long long v[16]; };\n__device__ __forceinline__ void rt_mbinit(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(b), "r"(n) : "memory"); }\n__device__ __forceinline__ void rt_mbwait(uint32_t b, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nRT_WAIT_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra RT_WAIT_%=;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rt_mbarrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n__device__ __forceinline__ void rt_mbexpect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(b), "r"(tx) : "memory"); }\n__device__ __forceinline__ void rt_tile(uint32_t dst, const RtMap* tm, int k, int row, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k), "r"(row), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void rt_tile_mc(uint32_t dst, const RtMap* tm, int k, int row, uint32_t bar, uint16_t mask) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k), "r"(row), "r"(bar), "h"(mask) : "memory");\n}\n__device__ __forceinline__ void rt_rarrive(uint32_t bar, uint32_t rank) {  // arrive on the same mbarrier in CTA `rank`\n  uint32_t r;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(r) : "r"(bar), "r"(rank));\n  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\\n" :: "r"(r) : "memory");\n}\n__device__ __forceinline__ void rt_cbar() { asm volatile("bar.sync 1, 128;\\n" ::: "memory"); }  // consumer warpgroup only\n__device__ __forceinline__ void rt_kcsync() { asm volatile("barrier.cluster.arrive.relaxed;\\nbarrier.cluster.wait.acquire;\\n" ::: "memory"); }\ntemplate <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>\n__global__ void __launch_bounds__((MODE & 4) ? 192 : 160, MINB) rtk(const __grid_constant__ RtMap tx, const __grid_constant__ RtMap th,\n                                                 const __grid_constant__ RtMap tl, float* out, int m, int N, int K,\n                                                 int* cnt, int slot) {\n#if defined(__CUDA_ARCH__) && !defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  __trap();\n#else\n  constexpr int NSTG = KR / 64, ROWS = TOKS + 128, SB = ROWS * 128, NA = TOKS / 2, NH = TOKS / WN, SP = 68;\n  constexpr int NSLOT = NBUF < NSTG ? NBUF : NSTG;\n  static_assert(KR % 64 == 0 && TOKS % WN == 0 && TOKS * SP * 4 <= NSLOT * SB && SB % 1024 == 0, "rtk");\n  constexpr bool ST = (MODE & 16) != 0;\n  constexpr bool MC = (MODE & 32) != 0;  // cluster of CL n-tiles: each CTA multicasts 1/CL of the x box to all CL\n  constexpr int CL = (MODE & 512) ? 2 : 4;  // MODE 512: cluster of 2 n-tiles (half the x traffic, 2x the clusters)\n  constexpr bool KC = (MODE & 2048) != 0;   // MODE 2048: cluster of CLK K-splits, partials pre-reduced in DSMEM\n  constexpr int CLK = (MODE & 4096) ? 4 : 2;  // MODE 4096: CLK 4 (else 2)\n  static_assert(!MC || TOKS % 32 == 0, "mc");\n  extern __shared__ uint8_t rw_smem[];\n  const uint32_t raw = (uint32_t)__cvta_generic_to_shared(rw_smem), base = (raw + 1023u) & ~1023u;\n  const uint32_t bars = base + NSLOT * SB;  // full[NSLOT], empty[NSLOT]\n  float* sd = (float*)(rw_smem + (base - raw));\n  const int n0 = blockIdx.x * 64, k0 = blockIdx.y * KR, t0 = blockIdx.z * TOKS, tid = threadIdx.x;\n  unsigned long long ts[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n  if (ST && tid == 0) ts[0] = rw_gt();\n  if ((MODE & 64) && tid == 128) {  // MODE 64: fetch the three tensor maps before the barrier setup\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&th) : "memory");\n    asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tl) : "memory");\n  }\n  constexpr bool ET = (MODE & 128) != 0;  // MODE 128: the producer lane owns the full barriers and issues stage 0\n  if (ET) {                               // before the CTA-wide sync, so the first TMA is in flight during it\n    if (tid == 128) {\n      for (int i = 0; i < NSLOT; i++) rt_mbinit(bars + 8 * i, 1);\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n      const uint32_t fb = bars;\n      rt_mbexpect(fb, (uint32_t)SB);\n      rt_tile(base, &tx, k0, t0, fb);\n      rt_tile(base + TOKS * 128, &th, k0, n0, fb);\n      rt_tile(base + (TOKS + 64) * 128, &tl, k0, n0, fb);\n    }\n    if (tid == 0) {\n      for (int i = 0; i < NSLOT; i++) rt_mbinit(bars + 8 * (NSLOT + i), MC ? 4 * CL : 4);\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n  } else if (tid == 0) {\n    for (int i = 0; i < NSLOT; i++) { rt_mbinit(bars + 8 * i, 1); rt_mbinit(bars + 8 * (NSLOT + i), MC ? 4 * CL : 4); }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  if constexpr (MC) rw_csync(); else __syncthreads();  // MC: every CTA\'s barriers exist before any multicast / remote arrive\n  const int rows = min(TOKS, m - t0);\n  if (tid >= 160) {  // MODE 4: the zeroing warp (off the consumers\' critical path): zero 1/G of the tile, arrive with\n    int* ctr = cnt + (slot * 64 + blockIdx.x + gridDim.x * blockIdx.z) * 2;  // release, poll the call\'s G arrivals,\n    const int G = (int)gridDim.y, E = rows * 16, e0 = (int)blockIdx.y * E / G, e1 = ((int)blockIdx.y + 1) * E / G;\n    const int ln = tid - 160;                                                // then meet the consumers before the reds\n    for (int i = e0 + ln; i < e1; i += 32) {\n      const int r = i >> 4, c4 = i & 15;\n      *(float4*)(out + (size_t)(t0 + r) * N + n0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    __syncwarp();\n    if (ln == 0) {\n      int arrived;\n      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;\\n" : "=r"(arrived) : "l"(ctr) : "memory");\n      const int target = (arrived / G + 1) * G;\n      while (rw_ldacq(ctr) < target) { }\n    }\n    __syncwarp();\n    asm volatile("bar.sync 2, 160;\\n" ::: "memory");\n    if constexpr (MC) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\n    if constexpr (KC) { rt_kcsync(); rt_kcsync(); }  // both cluster barriers: the peers read this CTA\'s staging\n    return;\n  }\n  if (tid >= 128) {  // producer warp\n    if (tid == 128) {\n      for (int s = ET ? 1 : 0; s < NSTG; s++) {\n        const int sl = s % NSLOT;\n        if (s >= NSLOT) rt_mbwait(bars + 8 * (NSLOT + sl), (uint32_t)((s / NSLOT - 1) & 1));\n        const uint32_t fb = bars + 8 * sl, dst = base + sl * SB;\n        rt_mbexpect(fb, (uint32_t)SB);\n        if constexpr (MC) {\n          uint32_t rk;\n          asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n          rt_tile_mc(dst + rk * (TOKS / CL) * 128, &tx, k0 + 64 * s, t0 + (int)rk * (TOKS / CL), fb, (uint16_t)((1u << CL) - 1));\n        } else {\n          rt_tile(dst, &tx, k0 + 64 * s, t0, fb);\n        }\n        rt_tile(dst + TOKS * 128, &th, k0 + 64 * s, n0, fb);\n        rt_tile(dst + (TOKS + 64) * 128, &tl, k0 + 64 * s, n0, fb);\n      }\n    }\n    if constexpr (MC) asm volatile("barrier.cluster.arrive.relaxed;\\n" ::: "memory");\n    if constexpr (KC) { rt_kcsync(); rt_kcsync(); }\n    return;\n  }\n  if (ST && tid == 0) ts[1] = rw_gt();\n  float d[NA];\n#pragma unroll\n  for (int i = 0; i < NA; i++) d[i] = 0.f;\n  rw_keep<NA>(d);\n  asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n#pragma unroll 1\n  for (int s = 0; s < NSTG; s++) {\n    const int sl = s % NSLOT;\n    rt_mbwait(bars + 8 * sl, (uint32_t)((s / NSLOT) & 1));\n    if (ST && tid == 0 && s == 0) ts[2] = rw_gt();\n    if (ST && tid == 0 && s == NSTG - 1) ts[3] = rw_gt();\n#pragma unroll\n    for (int q = 0; q < 4; q++) {\n      const uint32_t sb = base + sl * SB + q * 32;\n      const uint64_t dh = rw_desc(sb + TOKS * 128), dl = rw_desc(sb + (TOKS + 64) * 128);\n#pragma unroll\n      for (int h = 0; h < NH; h++) {\n        const uint64_t db = rw_desc(sb + h * WN * 128);\n        rw_mma<WN>(d + h * (WN / 2), dh, db);\n        rw_mma<WN>(d + h * (WN / 2), dl, db);\n      }\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    if (s >= 1) {\n      asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");  // stage s - 1 retired in this warp\n      rw_keep<NA>(d);\n      if ((tid & 31) == 0 && s - 1 + NSLOT < NSTG) {\n        if constexpr (MC) {\n#pragma unroll\n          for (uint32_t q = 0; q < CL; q++) rt_rarrive(bars + 8 * (NSLOT + (s - 1) % NSLOT), q);\n        } else {\n          rt_mbarrive(bars + 8 * (NSLOT + (s - 1) % NSLOT));\n        }\n      }\n      asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n    }\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n  rw_keep<NA>(d);\n  rt_cbar();\n  if (ST && tid == 0) ts[4] = rw_gt();\n  const int lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;\n#pragma unroll\n  for (int h = 0; h < NH; h++)\n#pragma unroll\n    for (int i = 0; i < WN / 8; i++) {\n      const int tok = h * WN + 8 * i + 2 * t, n = 16 * w + g;\n      const float* e = d + h * (WN / 2) + 4 * i;\n      sd[tok * SP + n] = e[0]; sd[(tok + 1) * SP + n] = e[1];\n      sd[tok * SP + n + 8] = e[2]; sd[(tok + 1) * SP + n + 8] = e[3];\n    }\n  if constexpr ((MODE & 4) != 0) asm volatile("bar.sync 2, 160;\\n" ::: "memory");  // staged + this call\'s tile zeroed\n  else rt_cbar();\n  if constexpr (MC) asm volatile("barrier.cluster.arrive.relaxed;\\nbarrier.cluster.wait.acquire;\\n" ::: "memory");\n  if constexpr (KC) rt_kcsync();\n  if (ST && tid == 0) ts[5] = rw_gt();\n  if constexpr (KC) {  // MODE 2048: sum the CLK partials of this cluster in DSMEM, then one red per CLK rows\n    uint32_t rk;\n    asm volatile("mov.u32 %0, %%cluster_ctarank;\\n" : "=r"(rk));\n    uint32_t rem[CLK];\n#pragma unroll\n    for (int q = 0; q < CLK; q++) asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(rem[q]) : "r"(base), "r"(q));\n    const int mine = rows > (int)rk ? (rows - (int)rk + CLK - 1) / CLK : 0;\n    for (int i = tid; i < mine * 16; i += 128) {\n      const int r = (int)rk + CLK * (i >> 4), c4 = i & 15;\n      const uint32_t off = (uint32_t)(r * SP + 4 * c4) * 4u;\n      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n      for (int q = 0; q < CLK; q++) {\n        float4 v;\n        asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];\\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rem[q] + off) : "memory");\n        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;\n      }\n      rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, a);\n    }\n    rt_kcsync();  // no CTA leaves while a peer may still read its staging\n  } else {\n  const int rot = (MODE & 1024) ? (int)blockIdx.y * (rows / (int)gridDim.y + 1) : 0;  // MODE 1024: rotate the row order\n  for (int i = tid; i < rows * 16; i += 128) {\n    int r = i >> 4;\n    if (MODE & 1024) r = (r + rot) % rows;\n    const int c4 = i & 15;\n    rw_red4(out + (size_t)(t0 + r) * N + n0 + 4 * c4, *(const float4*)(sd + r * SP + 4 * c4));\n  }\n  }\n  if constexpr (ST) {\n    rt_cbar();\n    if (tid == 0) {\n      ts[6] = rw_gt();\n      unsigned long long* dbg = (unsigned long long*)(cnt + 16384) + 8 * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));\n#pragma unroll\n      for (int j = 0; j < 7; j++) dbg[j] = ts[j];\n      uint32_t smid; asm volatile("mov.u32 %0, %%smid;\\n" : "=r"(smid));\n      dbg[7] = smid;\n    }\n  }\n#endif\n}\ntypedef CUresult (*RtEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,\n                               const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,\n                               CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\nstatic_assert(sizeof(CUtensorMap) == sizeof(RtMap), "CUtensorMap size");\nstatic int rt_map(RtMap& tm, const void* p, int rows, int K, int box_rows) {\n  static RtEncodeFn enc = nullptr;\n  if (!enc) {\n    void* fn = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }\n    enc = (RtEncodeFn)fn;\n  }\n  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};\n  cuuint64_t strides[1] = {(cuuint64_t)K * 2};\n  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};\n  cuuint32_t estr[2] = {1, 1};\n  return enc((CUtensorMap*)&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;\n}\ntemplate <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>\nstatic int rt_go(const __nv_bfloat16* x, const __nv_bfloat16* hi, const __nv_bfloat16* lo, float* out, int m, int N, int K,\n                 int* cnt, int slot, cudaStream_t st) {\n  constexpr int NSTG = KR / 64, NSLOT = NBUF < NSTG ? NBUF : NSTG, SM = NSLOT * (TOKS + 128) * 128 + 1024 + 16 * NSLOT;\n  if (N % 64 || K % KR || m < 1 || (N / 64) * ((m + TOKS - 1) / TOKS) > 64) return -4;\n  auto kern = rtk<KR, NBUF, TOKS, WN, MINB, MODE>;\n  static bool once = false;\n  static int slots = 0;  // co-resident CTAs (self-zeroing waits across the K splits of a tile: never launch a 2-wave grid)\n  if (!once) {\n    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    int per = 0, dev = 0, sms = 0;\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, (MODE & 4) ? 192 : 160, SM) != cudaSuccess) { cudaGetLastError(); return -7; }\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);\n    slots = per * sms;\n    once = true;\n  }\n  constexpr int CL = (MODE & 512) ? 2 : 4;\n  constexpr int CLK = (MODE & 4096) ? 4 : 2;\n  if ((MODE & 2048) && (K / KR) % CLK) return -4;\n  if ((MODE & 4) && ((MODE & 32) || (MODE & 2048))) {  // clustered + self-zeroing: every cluster must be co-resident\n    cudaLaunchConfig_t oc = {};\n    oc.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n    oc.blockDim = dim3(192, 1, 1);\n    oc.dynamicSmemBytes = SM;\n    cudaLaunchAttribute oa[1];\n    oa[0].id = cudaLaunchAttributeClusterDimension;\n    oa[0].val.clusterDim.x = (MODE & 32) ? CL : 1; oa[0].val.clusterDim.y = (MODE & 2048) ? CLK : 1; oa[0].val.clusterDim.z = 1;\n    oc.attrs = oa; oc.numAttrs = 1;\n    int maxcl = -1;\n    if (cudaOccupancyMaxActiveClusters(&maxcl, kern, &oc) != cudaSuccess) { cudaGetLastError(); return -31; }\n    const int need = (MODE & 32) ? (N / 64 / CL) * (K / KR) * ((m + TOKS - 1) / TOKS) : (N / 64) * (K / KR / CLK) * ((m + TOKS - 1) / TOKS);\n    if (maxcl < need) return -31;\n  }\n  if ((MODE & 4) && (N / 64) * (K / KR) * ((m + TOKS - 1) / TOKS) > slots) return -30;\n  constexpr bool MC = (MODE & 32) != 0;\n  RtMap tx, th, tl;\n  int r = rt_map(tx, x, m, K, MC ? TOKS / CL : TOKS);\n  if (!r) r = rt_map(th, hi, N, K, 64);\n  if (!r) r = rt_map(tl, lo, N, K, 64);\n  if (r) return r;\n  if (MC && (N / 64) % CL) return -4;\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3((MODE & 4) ? 192 : 160, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cfg.stream = st;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = MC ? CL : 1; at[0].val.clusterDim.y = (MODE & 2048) ? CLK : 1; at[0].val.clusterDim.z = 1;\n  cfg.attrs = at;\n  cfg.numAttrs = (MC || (MODE & 2048)) ? 1 : 0;\n  if (cudaLaunchKernelEx(&cfg, kern, tx, th, tl, out, m, N, K, cnt, slot) != cudaSuccess) return (int)cudaGetLastError();\n  return (int)cudaGetLastError();\n}\ntemplate <int KR, int NBUF, int TOKS, int WN, int MINB, int MODE>\nstatic int rt_occ(int m, int N, int K) {  // co-resident clusters of 4 (MODE 32) or CTAs per SM\n  constexpr int NSTG = KR / 64, NSLOT = NBUF < NSTG ? NBUF : NSTG, SM = NSLOT * (TOKS + 128) * 128 + 1024 + 16 * NSLOT;\n  auto kern = rtk<KR, NBUF, TOKS, WN, MINB, MODE>;\n  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM) != cudaSuccess) { cudaGetLastError(); return -6; }\n  const int nt = (MODE & 4) ? 192 : 160;\n  int n = -1;\n  if (!(MODE & 32) && !(MODE & 2048)) {\n    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, nt, SM) != cudaSuccess) { cudaGetLastError(); return -7; }\n    return n;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(N / 64, K / KR, (m + TOKS - 1) / TOKS);\n  cfg.blockDim = dim3(nt, 1, 1);\n  cfg.dynamicSmemBytes = SM;\n  cudaLaunchAttribute at[1];\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = (MODE & 32) ? ((MODE & 512) ? 2 : 4) : 1;\n  at[0].val.clusterDim.y = (MODE & 2048) ? ((MODE & 4096) ? 4 : 2) : 1;\n  at[0].val.clusterDim.z = 1;\n  cfg.attrs = at; cfg.numAttrs = 1;\n  if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -8; }\n  return n;\n}\nint64_t rwocc(int64_t v, int64_t m, int64_t N, int64_t K) {\n  switch (v) {\n@@RTOCC@@\n@@RWOCC@@\n  }\n  return -2;\n}\nint64_t rwrun(int64_t v, torch::Tensor x, torch::Tensor hi, torch::Tensor lo, torch::Tensor out, torch::Tensor cnt) {\n  if (x.size(1) != hi.size(1) || out.size(0) != x.size(0) || out.size(1) != hi.size(0) || !x.is_contiguous() || !out.is_contiguous()) return -10;\n  if (((uintptr_t)out.data_ptr() & 15) || ((uintptr_t)x.data_ptr() & 15)) return -11;\n  if (cnt.numel() < 128 * 64 * 2) return -12;\n  if (v >= 20000 && cnt.numel() < 16384 + 2 * 8 * 1024) return -13;\n  const __nv_bfloat16 *xp = (const __nv_bfloat16*)x.data_ptr(), *h = (const __nv_bfloat16*)hi.data_ptr(), *l = (const __nv_bfloat16*)lo.data_ptr();\n  float* o = out.data_ptr<float>();\n  int* c = cnt.data_ptr<int>();\n  const int m = x.size(0), N = out.size(1), K = x.size(1);\n  auto st = at::cuda::getCurrentCUDAStream();\n  switch (v) {\n@@RWCASES@@\n@@RTCASES@@\n  }\n  return -2;\n}\n'
    RWFLAGS = ['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a', '-DNDEBUG']
    RWV = {100: (256, 4, 4, 128, 128, 1), 101: (256, 8, 8, 128, 128, 1), 102: (128, 4, 4, 128, 128, 2), 103: (512, 8, 6, 128, 128, 1), 110: (256, 4, 4, 256, 256, 1), 111: (256, 8, 8, 256, 256, 1), 112: (128, 4, 4, 256, 256, 2), 113: (256, 8, 8, 256, 128, 1), 114: (512, 8, 4, 256, 256, 1)}
    RWV = {k: v + (0, 1) for k, v in RWV.items()}
    RWV.update({104: (256, 4, 3, 128, 128, 2, 0, 1), 105: (256, 4, 2, 128, 128, 2, 0, 1), 106: (256, 4, 2, 128, 128, 2, 4, 1), 120: RWV[100][:6] + (4, 1), 121: RWV[100][:6] + (0, 2), 123: RWV[100][:6] + (4, 2), 126: RWV[101][:6] + (4, 1), 127: RWV[102][:6] + (4, 1), 107: (256, 4, 3, 128, 128, 2, 4, 1), 140: (256, 4, 3, 128, 128, 2, 4, 2), 141: (256, 4, 3, 128, 128, 2, 0, 2), 142: RWV[101][:6] + (4, 2), 150: RWV[101][:6] + (12, 1), 151: (256, 4, 3, 128, 128, 2, 12, 1), 152: (256, 4, 4, 128, 128, 1, 12, 1), 130: RWV[113][:6] + (4, 1), 131: RWV[113][:6] + (0, 2), 136: RWV[112][:6] + (4, 1)})
    RWV.update({108: (512, 8, 3, 128, 128, 2, 0, 1)})
    RWST = (101, 104, 107, 103, 108, 113, 130)
    RWV.update({v + 20000: RWV[v][:6] + (RWV[v][6] | 16, RWV[v][7]) for v in RWST})
    RTV = {200: (512, 6, 128, 128, 1, 4), 201: (256, 3, 128, 128, 2, 4), 202: (256, 4, 256, 128, 1, 4), 203: (512, 4, 256, 128, 1, 4), 204: (1024, 6, 128, 128, 1, 4), 206: (512, 6, 128, 128, 1, 0), 210: (256, 4, 128, 128, 1, 4), 211: (256, 3, 128, 128, 2, 4), 230: (512, 6, 128, 128, 1, 32), 231: (256, 3, 128, 128, 2, 32), 232: (256, 4, 128, 128, 1, 32), 240: (512, 6, 128, 128, 1, 68), 241: (256, 3, 128, 128, 2, 68), 242: (256, 4, 128, 128, 1, 68), 250: (128, 3, 128, 128, 2, 4), 251: (256, 3, 128, 128, 2, 132), 252: (512, 3, 128, 128, 2, 4), 253: (256, 3, 128, 128, 2, 196), 254: (128, 3, 128, 128, 2, 132), 255: (512, 3, 128, 128, 2, 132), 256: (256, 3, 128, 128, 1, 548), 257: (512, 3, 128, 128, 1, 548), 258: (512, 3, 128, 128, 1, 32), 261: (256, 3, 128, 128, 2, 36), 262: (256, 3, 128, 128, 2, 548), 263: (256, 4, 128, 128, 2, 36), 264: (512, 3, 128, 128, 2, 36), 265: (256, 3, 128, 128, 2, 1028), 266: (256, 3, 128, 128, 2, 1156), 267: (256, 3, 128, 128, 2, 1220), 268: (256, 4, 128, 128, 1, 132), 269: (256, 4, 128, 128, 1, 1156), 270: (256, 3, 128, 128, 2, 2180), 271: (256, 3, 128, 128, 2, 6276), 272: (256, 3, 128, 128, 2, 2052), 273: (256, 3, 128, 128, 2, 6148), 274: (512, 3, 128, 128, 2, 6276), 275: (256, 3, 128, 128, 2, 3076), 276: (256, 3, 128, 128, 2, 2116), 277: (256, 4, 128, 128, 1, 2052), 278: (256, 3, 64, 64, 1, 4), 282: (512, 6, 128, 128, 1, 2052), 283: (512, 6, 128, 128, 1, 3076), 284: (512, 6, 128, 128, 1, 6148), 285: (256, 2, 128, 128, 2, 132), 286: (256, 2, 128, 128, 2, 4), 288: (256, 3, 128, 128, 2, 3204), 289: (256, 3, 128, 128, 2, 3140), 290: (256, 4, 128, 128, 1, 1156)}
    RTV.update({v + 20000: c[:5] + (c[5] | 16,) for v, c in list(RTV.items())})
    RWLAD = True
    if RWLAD:
        RWV.update({k + 1000 * md: RWV[k][:6] + (md, 1) for k in (101, 104) for md in (1, 2, 3)})

    def _rwwg(n):
        r = n // 2
        regs = ', '.join(('%%%d' % i for i in range(r)))
        outs = ', '.join(('"+f"(d[%d])' % i for i in range(r)))
        return '__device__ __forceinline__ void rw_mma%d(float* d, uint64_t a, uint64_t b) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  asm volatile("wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, 1, 1, 1, 0, 0;\\n"\n    : %s : "l"(a), "l"(b));\n#endif\n}\n' % (n, n, regs, r, r + 1, outs)

    def _rwsrc():
        use = {v: c for v, c in RWV.items() if RWALL or v in {p[1] for p in RSP}}
        ruse = {v: c for v, c in RTV.items() if RWALL or v in {p[1] for p in RSP}}
        rtc = '\n'.join(('    case %d: return rt_go<%s>(xp, h, l, o, m, N, K, c, %d, st);' % (v, ', '.join(map(str, c)), 64 + i) for i, (v, c) in enumerate(sorted(RTV.items())) if v in ruse))
        cases = '\n'.join(('    case %d: return rw_go<%s>(xp, h, l, o, m, N, K, c, %d, st);' % (v, ', '.join(map(str, c)), i) for i, (v, c) in enumerate(sorted(RWV.items())) if v in use))
        occ = '\n'.join(('    case %d: return rw_occ<%s>(m, N, K);' % (v, ', '.join(map(str, c))) for v, c in sorted(use.items())))
        return RWCU.replace('@@WG@@', _rwwg(128) + _rwwg(256)).replace('@@RWCASES@@', cases).replace('@@RWOCC@@', occ).replace('@@RTCASES@@', rtc).replace('@@RTOCC@@', '\n'.join(('    case %d: return rt_occ<%s>(m, N, K);' % (v, ', '.join(map(str, c))) for v, c in sorted(ruse.items()))))
    _rwmod = []

    def _rwext():
        if not _rwmod:
            import zlib
            t = time.time()
            src = _rwsrc()
            import os
            arch = os.environ.get('TORCH_CUDA_ARCH_LIST')
            os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
            try:
                _rwmod.append(load_inline('rw29_%x' % zlib.crc32(src.encode()), cpp_sources='int64_t rwrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor); int64_t rwocc(int64_t, int64_t, int64_t, int64_t);', cuda_sources=src, functions=['rwrun', 'rwocc'], extra_cuda_cflags=RWFLAGS, verbose=False))
            finally:
                if arch is None:
                    os.environ.pop('TORCH_CUDA_ARCH_LIST', None)
                else:
                    os.environ['TORCH_CUDA_ARCH_LIST'] = arch
            print('PREP rw compiled in %.0fs (at %.0fs)' % (time.time() - t, time.time() - _T0), flush=True)
        return _rwmod[0]
    RSPALL = [('rs64k32', 0, True, (128, 256)), ('rp64k32s4', 5, True, (128,)), ('rp64k32s2', 6, True, (128,)), ('rp64k64x2', 7, True, (128,)), ('rp64k32sc', 8, False, (128,)), ('rv64k32', 9, True, (256,)), ('rv64k64x2', 10, True, (256,)), ('rv64k32sc', 11, False, (256,)), ('rw64k32s4', 100, True, (128,)), ('rw64k32s8', 101, True, (128, 256)), ('rw64k64s4x2', 102, True, (128, 256)), ('rw64k16r6', 103, True, (128,)), ('rwv64k32s4', 110, True, (256,)), ('rwv64k32s8', 111, True, (256,)), ('rwv64k64s4x2', 112, True, (256,)), ('rwv64k32s8h2', 113, True, (256,)), ('rwv64k16r4', 114, True, (256,)), ('rw64k32s4z', 120, False, (128,)), ('rw64k32s4c2', 121, True, (128,)), ('rw64k32s4zc2', 123, False, (128,)), ('rw64k32s8z', 126, False, (128, 256)), ('rw64k64s4x2z', 127, False, (128, 256)), ('rw64k32r3x2', 104, True, (128, 256)), ('rw64k32r2x2', 105, True, (128, 256)), ('rw64k32r2x2z', 106, False, (128, 256)), ('rw64k32r3x2z', 107, False, (128, 256)), ('rw64k16r3x2', 108, True, (128, 256)), ('rw64k32r3x2zc2', 140, False, (128, 256)), ('rw64k32r3x2c2', 141, True, (128, 256)), ('rw64k32s8zc2', 142, False, (128,)), ('rw64k32s8zr', 150, False, (128, 256)), ('rw64k32r3x2zr', 151, False, (128, 256)), ('rw64k32s4zr', 152, False, (128,)), ('rt64k16b6z', 200, False, (128, 256)), ('rt64k32b3x2z', 201, False, (128, 256)), ('rtv64k32b4z', 202, False, (256,)), ('rtv64k16b4z', 203, False, (256,)), ('rt64k8b6z', 204, False, (128, 256)), ('rt64k16b6', 206, True, (128, 256)), ('rt64k32b4z', 210, False, (128, 256)), ('rt64k32b3x2bz', 211, False, (128,)), ('rt64k16b6m', 230, True, (128, 256)), ('rt64k32b3x2m', 231, True, (128, 256)), ('rt64k32b4m', 232, True, (128,)), ('rt64k16b6zp', 240, False, (128, 256)), ('rt64k32b3x2zp', 241, False, (128, 256)), ('rt64k32b4zp', 242, False, (128,)), ('rwv64k32s8h2z', 130, False, (256,)), ('rwv64k32s8h2c2', 131, True, (256,)), ('rwv64k64s4x2z', 136, False, (256,))]
    RSP = [p for p in RSPALL if p[0] in ('rw64k32s8z', 'rw64k32r3x2z', 'rt64k32b4z', 'rt64k32b3x2bz', 'rt64k32b3x2z', 'rt64k16b6z')]
    RSP = [(nm, v, zf, {'rw64k32s8z': (128,), 'rt64k32b4z': (128,), 'rt64k32b3x2bz': (128,), 'rw64k32r3x2z': (256,), 'rt64k16b6z': (256,)}.get(nm, ms)) for nm, v, zf, ms in RSP]
    RSP = RSP + [('rt64k32b4x2ze', 268, False, (128,)), ('rt64k32b3x2zk2pr', 289, False, (128, 256))]
    RSP = sorted(RSP, key=lambda p: 0 if p[0] == 'rt64k32b3x2z' else 1)
    RWALL = False
    P1ALT = True
    PR27 = False

    def _pr27(st):
        dev = st['pooler_raw'].device
        ext = _gvext()
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink32 = torch.empty((), dtype=torch.float32, device=dev)
        nb = 8 << 20
        buf = torch.randint(0, 255, (nb,), dtype=torch.uint8, device=dev)
        out = torch.zeros((2048,), dtype=torch.float32, device=dev)
        sink = torch.zeros((1024,), dtype=torch.int32, device=dev)
        x0 = torch.empty((1, 1), device=dev)
        zero = lambda: out.zero_()
        for name, kind, G, z in (('ldg-g128-nl16', 0, 128, False), ('ldg-g132-nl16', 0, 132, False), ('ldg-g264-nl8', 1, 264, False), ('ldg-g528-nl4', 2, 528, False), ('ldg-g1056-nl2', 3, 1056, False), ('ldg-g264-red', 4, 264, True), ('ldg-g264-c8', 5, 264, False), ('blk8k-g128', 6, 128, False), ('blk16k-g128', 7, 128, False), ('blk8k-g256', 6, 256, False)):
            try:

                def fn(xx, oo, kind=kind, G=G, z=z):
                    if z:
                        zero()
                    return ext.prrun(kind, G, buf, out, sink)
                code = fn(x0, out)
                if code:
                    print('PROBE rd8 %s launch-error %d' % (name, code), flush=True)
                    continue
                us = _time_us(fn, x0, out, flush, sink32)
                print('PROBE rd8 %s %.2f %.2f tbs' % (name, us, nb / us / 1000000.0), flush=True)
            except Exception as error:
                print('PROBE rd8 %s ERROR %s' % (name, str(error).splitlines()[-1][:120]), flush=True)
        print('PROBE rd8 empty-memset %.2f' % _time_us(lambda xx, oo: zero(), x0, out, flush, sink32), flush=True)

    def _rscall(st, p, x, out):
        if p[2]:
            out.zero_()
        if p[1] >= 100:
            return _rwext().rwrun(p[1], x if x.data_ptr() % 16 == 0 else x.clone(), st['rs_hi'], st['rs_lo'], out, st['rw_cnt'])
        return _gvext().rsrun(p[1], x, st['rs_hi'], st['rs_lo'], out, st['rs_ws'], st['rs_cnt'])

    def _rsbake(st):
        dev = st['router_raw'].device
        st['rs_hi'], st['rs_lo'] = (st['router_hl'][:256].contiguous(), st['router_hl'][256:].contiguous())
        st['rs_ws'] = torch.zeros((256 * 256,), dtype=torch.float32, device=dev)
        st['rs_cnt'] = torch.zeros((64,), dtype=torch.int32, device=dev)
        st['rw_cnt'] = torch.zeros((16384 + 2 * 8 * 1024,), dtype=torch.int32, device=dev)
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(4242)
        w = st['router_raw']
        rexact = st['rs_hi'].float() + st['rs_lo'].float()
        n, K = w.shape
        rw = False
        r6pre = {}
        for m in (128, 256):
            xx = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            oo = torch.empty((m, n), dtype=torch.float32, device=dev)
            r6pre[m] = _time_us(lambda a, b: _r6(a, 'router', n, st), xx, oo, flush, sink)
        if time.time() - _T0 < PREPARE_BUDGET_S - 60:
            try:
                _rwext()
                rw = True
            except Exception as error:
                print('PREP rw build failed: %s' % str(error).splitlines()[-1][:200], flush=True)
        else:
            print('PREP rw skipped-budget', flush=True)
        for m in (128, 256):
            x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
            out = torch.empty((m, n), dtype=torch.float32, device=dev)
            r6 = lambda xx, oo: _r6(xx, 'router', n, st)
            r6med = _time_us(r6, x, out, flush, sink)
            print('BAKE router m=%d r6 %.2f (pre %.2f) at %.0fs' % (m, r6med, r6pre[m], time.time() - _T0), flush=True)

            def _try(name, v, zf):
                plan = (-7, v, zf, None, n, None, None)
                fn = lambda xx, oo, plan=plan: _rscall(st, plan, xx, oo)
                try:
                    if fn(x, out) != 0:
                        print('BAKE router m=%d %s ERROR launch' % (m, name), flush=True)
                        return None
                    ok, msg = _validate(fn, w, m, n, True, gen, rexact, {128: 121, 256: 250}[m])
                    if not ok:
                        print('BAKE router m=%d %s INVALID %s' % (m, name, msg), flush=True)
                        return None
                except Exception as error:
                    print('BAKE router m=%d %s ERROR %s' % (m, name, str(error).splitlines()[-1][:160]), flush=True)
                    return None
                return (fn, plan)
            prov = next((p for p in RSP if p[0] == 'rt64k32b3x2z' and m in p[3] and (not (p[1] >= 100 and (not rw)))), None)
            refn, refp, refmed, reffn = ('r6', None, r6med, r6)
            cands, done = ([], set())
            if prov is not None:
                done.add(prov[0])
                got = _try(prov[0], prov[1], prov[2])
                if got is not None:
                    fn, plan = got
                    us = _time_us(fn, x, out, flush, sink, base=r6)
                    print('BAKE router m=%d %s %.2f (ratio %.4f vs r6 %.2f) at %.0fs' % (m, prov[0], us, _LAST[0][0], r6med, time.time() - _T0), flush=True)
                    rn, rm, isp = _refsel(prov[0], us, 'r6', r6med, RWIN_RS)
                    if isp:
                        refn, refp, refmed, reffn = (rn, plan, rm, fn)
                    else:
                        cands.append((prov[0], plan, _LAST[0][0]))
            for name, v, zf, ms in RSP:
                if m not in ms or (v >= 100 and (not rw)) or name in done:
                    continue
                if time.time() - _T0 > PREPARE_BUDGET_S:
                    print('BAKE router m=%d %s skipped-budget' % (m, name), flush=True)
                    continue
                got = _try(name, v, zf)
                if got is None:
                    continue
                fn, plan = got
                us = _time_us(fn, x, out, flush, sink, base=reffn)
                print('BAKE router m=%d %s %.2f (ratio %.4f vs %s %.2f) at %.0fs' % (m, name, us, _LAST[0][0], refn, refmed, time.time() - _T0), flush=True)
                cands.append((name, plan, _LAST[0][0]))
            best = _pickrule((refn, refp, refmed), cands, MARGIN_RS)
            if m == 128:
                print('PROBE rszero router m=128 %.2f' % _time_us(lambda xx, oo: oo.zero_(), x, out, flush, sink), flush=True)
            if best[1] is not None:
                st['sel']['router', m] = best[1]
            print('PICK router m=%d %s %.2f (ref %s %.2f)' % (m, best[0], best[2], refn, refmed), flush=True)
        st['rs_ws'].zero_()
        st['rs_cnt'].zero_()
        torch.cuda.synchronize()

    def _gxladder(st):
        ext = _gvext()
        dev = st['qkv_gate_raw'].device
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(4321)
        packs = dict(st.get('gvc12', {}))
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        for layer in ('pooler', 'qkv_gate'):
            for m in (1, 8, 16, 32):
                if time.time() - _T0 > PREPARE_BUDGET_S:
                    print('PROBE gvlad %s m=%d skipped-budget' % (layer, m), flush=True)
                    continue
                w = st[layer + '_raw']
                n, K = w.shape
                x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                for ly, mt, geo, v, step in GLAD:
                    if ly != layer or GVB[m] != mt:
                        continue
                    try:
                        inst = _gxinst(geo, v, m)
                        plan = _gxplan(st, layer, inst, n, packs)
                        if plan is None:
                            print('PROBE gvlad %s m=%d %s declined' % (layer, m, step), flush=True)
                            continue
                        a = (plan[1], plan[5], x, out, plan[2], st['gvws'], st['gvcnt'], plan[3], plan[6])
                        if _gvcall(st, plan, x, out) != 0:
                            print('PROBE gvlad %s m=%d %s launch-error' % (layer, m, step), flush=True)
                            continue
                        us = _time_us(lambda xx, oo, plan=plan: _gvcall(st, plan, xx, oo), x, out, flush, sink)
                        print('PROBE gvlad %s m=%d %s %.2f regs=%d ctas/sm=%.2f' % (layer, m, step, us, int(ext.gvregs(plan[0], *a)), int(ext.gvocc(plan[0], *a)) / sms), flush=True)
                    except Exception as error:
                        print('PROBE gvlad %s m=%d %s ERROR %s' % (layer, m, step, str(error).splitlines()[-1][:120]), flush=True)
                us = _time_us(lambda xx, oo: _r6(xx, layer, n, st), x, out, flush, sink)
                p = st['gv'].get((layer, _bk(m)))
                info = ''
                if p is not None and p[0] < 1000:
                    a = (p[1], p[5], x, out, p[2], st['gvws'], st['gvcnt'], p[3], p[6])
                    info = ' %s regs=%d ctas/sm=%.2f' % (_name(p[0]), int(ext.gvregs(p[0], *a)), int(ext.gvocc(p[0], *a)) / sms)
                print('PROBE gvlad %s m=%d L4 %.2f%s' % (layer, m, us, info or ' v12'), flush=True)

    def kernel_fn(data, state):
        cfg = data['config']
        layer, n = (cfg['layer'], cfg['n'])
        x = data['x']
        if 'cpu' in state:
            w = state['raw'][layer]
            return x.float() @ w[:n].float().t() if layer == 'router' else x @ w[:n].t()
        rp = state.get('rq', {}).get((layer, x.shape[0]))
        if rp is not None and rp['n'] == n:
            out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
            if _rqcall(state, rp, x.contiguous(), out) == 0:
                return out
        p = state['sel'].get((layer, _bk(x.shape[0])))
        if p is not None and p[4] == n:
            out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
            _gvcall(state, p, x.contiguous(), out)
            return out
        return _r6(x, layer, n, state)

    def _r6(x, layer, n, state):
        p = state['gv'].get((layer, _bk(x.shape[0])))
        if p is not None and p[4] == n:
            out = torch.empty((x.shape[0], n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
            _gvcall(state, p, x.contiguous(), out)
            return out
        return _v12(x, layer, n, state)

    def _v12(x, layer, n, state):
        m = x.shape[0]
        if _cublas(layer, m):
            i = state['lt'].get((layer, m))
            if i is None:
                return x @ state[layer + '_raw'][:n].T
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _ext().lt_mm(x.contiguous(), state[layer + '_raw'], state[layer + '_t'], out, n, i)
            return out
        if layer == 'router' and m > 32:
            i = state['lt'].get(('router', m))
            if i is None:
                a = torch.mm(x, state['router_hl_t'], out_dtype=torch.float32)
            else:
                a = torch.empty((m, 2 * n), dtype=torch.float32, device=x.device)
                _ext().lt_mm(x.contiguous(), state['router_hl'], state['router_hl_t'], a, 2 * n, i)
            return a[:, :n] + a[:, n:]
        A, A2 = state[layer]
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        if layer == 'router' and m <= 32 and RTR:
            _ext().run3(A, A2, x.contiguous(), out, state['ws'], state['cnt'], n)
            return out
        (_ext().run2 if V6 and m <= 32 else _ext().run)(A, A2 if A2 is not None else state['none'], x.contiguous(), out, state['ws'], state['cnt'], n)
        return out
    RQV = [('f12', 128, 8, 1, 5, 0, 0, 0), ('f12x', 128, 8, 1, 6, 0, 0, 0), ('s0', 128, 8, 1, 1, 0, 0, 0), ('s1', 128, 8, 1, 2, 0, 0, 0), ('s2', 128, 8, 1, 3, 0, 0, 0), ('s3', 128, 8, 1, 4, 0, 0, 0), ('s3g2', 128, 8, 2, 4, 0, 0, 0), ('s3m1', 128, 8, 1, 4, 1, 0, 0), ('s3m2', 128, 8, 1, 4, 2, 0, 0), ('s3m2s7', 128, 7, 1, 4, 2, 0, 0), ('s3s6', 128, 6, 1, 4, 0, 0, 0), ('s3s5', 128, 5, 1, 4, 0, 0, 0), ('s3s4', 128, 4, 1, 4, 0, 0, 0), ('s3s6h', 128, 6, 1, 4, 0, 0, 1), ('s3s5h', 128, 5, 1, 4, 0, 0, 1), ('s3s6g2', 128, 6, 2, 4, 0, 0, 0), ('s1s6', 128, 6, 1, 2, 0, 0, 0), ('s1s5', 128, 5, 1, 2, 0, 0, 0), ('s4s6z', 128, 6, 1, 0, 0, 0, 2), ('s4s5z', 128, 5, 1, 0, 0, 0, 2), ('s4s6hz', 128, 6, 1, 0, 0, 0, 3), ('s4s5hz', 128, 5, 1, 0, 0, 0, 3), ('s4s5hzi', 128, 5, 1, 0, 0, 1, 3), ('s4s5zi', 128, 5, 1, 0, 0, 1, 2), ('s4s5zni', 128, 5, 1, 0, 0, 1, 2097154), ('s4s5zwi', 128, 5, 1, 0, 0, 1, 9437186), ('s4hz', 128, 8, 1, 0, 0, 0, 3), ('n256s5hz', 256, 5, 1, 0, 0, 0, 3), ('n256s4hz', 256, 4, 1, 0, 0, 0, 3), ('n256s5z', 256, 5, 1, 0, 0, 0, 2), ('n256s5m1hzmEH', 256, 5, 1, 0, 1, 0, 65603), ('n256s5m1hzm', 256, 5, 1, 0, 1, 0, 67), ('s3s7', 128, 7, 1, 4, 0, 0, 0), ('s3h', 128, 8, 1, 4, 0, 0, 1), ('s3m2h', 128, 8, 1, 4, 2, 0, 1), ('s4m2z', 128, 8, 1, 0, 2, 0, 3), ('r8m2', 128, 8, 1, 8, 2, 0, 0), ('s3m2i', 128, 8, 1, 4, 2, 1, 0), ('s3g2m1', 128, 8, 2, 4, 1, 0, 0), ('s4', 128, 8, 1, 0, 0, 0, 1), ('s4m1', 128, 8, 1, 0, 1, 0, 1), ('s4z', 128, 8, 1, 0, 0, 0, 3), ('s4m1z', 128, 8, 1, 0, 1, 0, 3), ('s4g2m1z', 128, 8, 2, 0, 1, 0, 3), ('ep', 128, 8, 1, 7, 0, 0, 0), ('epst', 128, 8, 1, 7, 0, 0, 4), ('ep0', 128, 8, 1, 7, 0, 0, 8), ('s4st', 128, 8, 1, 0, 0, 0, 5), ('s4zi', 128, 8, 1, 0, 0, 1, 3), ('r8', 128, 8, 1, 8, 0, 0, 0), ('r10', 128, 8, 1, 10, 0, 0, 0), ('r8m1', 128, 8, 1, 8, 1, 0, 0), ('s3i', 128, 8, 1, 4, 0, 1, 0), ('s3m1i', 128, 8, 1, 4, 1, 1, 0), ('s4m1zi', 128, 8, 1, 0, 1, 1, 3), ('t32s5z', 32, 5, 1, 0, 0, 0, 2), ('t32s5hz', 32, 5, 1, 0, 0, 0, 3), ('t32s8z', 32, 8, 1, 0, 0, 0, 2), ('t32s8hz', 32, 8, 1, 0, 0, 0, 3), ('t32s12z', 32, 12, 1, 0, 0, 0, 2), ('t32s12hz', 32, 12, 1, 0, 0, 0, 3), ('t32g2s8z', 32, 8, 2, 0, 0, 0, 2), ('t32m2s8z', 32, 8, 1, 0, 2, 0, 2), ('t32s8zi', 32, 8, 1, 0, 0, 1, 2), ('h32s8', 32, 8, 1, 0, 0, 0, 20), ('h32s8z', 32, 8, 1, 0, 0, 0, 18), ('h32s12', 32, 12, 1, 0, 0, 0, 20), ('h32s12z', 32, 12, 1, 0, 0, 0, 18), ('t16s5z', 16, 5, 1, 0, 0, 0, 2), ('t16s5hz', 16, 5, 1, 0, 0, 0, 3), ('t16s8z', 16, 8, 1, 0, 0, 0, 2), ('t16s8hz', 16, 8, 1, 0, 0, 0, 3), ('t16s12z', 16, 12, 1, 0, 0, 0, 2), ('t16s12hz', 16, 12, 1, 0, 0, 0, 3), ('t16g2s8z', 16, 8, 2, 0, 0, 0, 2), ('t16m2s8z', 16, 8, 1, 0, 2, 0, 2), ('t16s8zi', 16, 8, 1, 0, 0, 1, 2), ('h16s8', 16, 8, 1, 0, 0, 0, 20), ('h16s8z', 16, 8, 1, 0, 0, 0, 18), ('h16s12', 16, 12, 1, 0, 0, 0, 20), ('h16s12z', 16, 12, 1, 0, 0, 0, 18), ('t32s3z', 32, 3, 1, 0, 0, 0, 2), ('t32s3hz', 32, 3, 1, 0, 0, 0, 3), ('t32s4z', 32, 4, 1, 0, 0, 0, 2), ('t32s4hz', 32, 4, 1, 0, 0, 0, 3), ('t32s5hzi', 32, 5, 1, 0, 0, 1, 3), ('t16s3z', 16, 3, 1, 0, 0, 0, 2), ('t16s3hz', 16, 3, 1, 0, 0, 0, 3), ('t16s4z', 16, 4, 1, 0, 0, 0, 2), ('t16s4hz', 16, 4, 1, 0, 0, 0, 3), ('t16s5hzi', 16, 5, 1, 0, 0, 1, 3), ('t32s5hze', 32, 5, 1, 0, 0, 0, 35), ('t32s5ze', 32, 5, 1, 0, 0, 0, 34), ('t32s6hze', 32, 6, 1, 0, 0, 0, 35), ('t32s6hz', 32, 6, 1, 0, 0, 0, 3), ('t32s5hzei', 32, 5, 1, 0, 0, 1, 35), ('t32s6hzei', 32, 6, 1, 0, 0, 1, 35), ('t16s5hze', 16, 5, 1, 0, 0, 0, 35), ('t16s5ze', 16, 5, 1, 0, 0, 0, 34), ('t16s6hze', 16, 6, 1, 0, 0, 0, 35), ('t16s6hz', 16, 6, 1, 0, 0, 0, 3), ('t16s5hzei', 16, 5, 1, 0, 0, 1, 35), ('t16s6hzei', 16, 6, 1, 0, 0, 1, 35), ('h128s8e', 128, 8, 1, 0, 0, 0, 52), ('h128s5e', 128, 5, 1, 0, 0, 0, 52), ('h32s4e', 32, 4, 1, 0, 0, 0, 52), ('h32s5e', 32, 5, 1, 0, 0, 0, 52), ('s4s5hze', 128, 5, 1, 0, 0, 0, 35), ('s4s5hzem', 128, 5, 1, 0, 0, 0, 99), ('s4s5hzer', 128, 5, 1, 0, 0, 0, 163), ('s4s5hzemr', 128, 5, 1, 0, 0, 0, 227), ('s4s5hzen', 128, 5, 1, 0, 0, 0, 547), ('s4s5hzem2', 128, 5, 1, 0, 2, 0, 35), ('s4s5hzemf', 128, 5, 1, 0, 0, 0, 16483), ('s4s5hzemi', 128, 5, 1, 0, 0, 1, 99), ('s4s5hzeri', 128, 5, 1, 0, 0, 1, 163), ('s4s5hzemfi', 128, 5, 1, 0, 0, 1, 16483), ('s4s5hzew', 128, 5, 1, 0, 0, 0, 32803), ('s4s5hzewi', 128, 5, 1, 0, 0, 1, 32803), ('s4s5hzemw', 128, 5, 1, 0, 0, 0, 32867), ('s4s5hzemwi', 128, 5, 1, 0, 0, 1, 32867), ('s4s5hzeni', 128, 5, 1, 0, 0, 1, 547), ('h128s5', 128, 5, 1, 0, 0, 0, 20), ('h128s5z', 128, 5, 1, 0, 0, 0, 18), ('h128s8', 128, 8, 1, 0, 0, 0, 20), ('h128s8z', 128, 8, 1, 0, 0, 0, 18), ('s4s5zw', 128, 5, 1, 0, 0, 0, 9437186), ('s4s5hzw', 128, 5, 1, 0, 0, 0, 9437187), ('s4s5zn', 128, 5, 1, 0, 0, 0, 2097154), ('s4s5hzn', 128, 5, 1, 0, 0, 0, 2097155), ('s4s5zEH', 128, 5, 1, 0, 0, 0, 65538), ('s4s5hzEH', 128, 5, 1, 0, 0, 0, 65539), ('t32s5hzw', 32, 5, 1, 0, 0, 0, 9437187), ('t32s6hzw', 32, 6, 1, 0, 0, 0, 9437187), ('t32s5zw', 32, 5, 1, 0, 0, 0, 9437186), ('h32s5hzw', 32, 5, 1, 0, 0, 0, 9437204), ('h32s4hzw', 32, 4, 1, 0, 0, 0, 9437204), ('t32s5hzwE', 32, 5, 1, 0, 0, 0, 9437219), ('t32s6hzwE', 32, 6, 1, 0, 0, 0, 9437219), ('t32s5hzn', 32, 5, 1, 0, 0, 0, 2097155), ('t32s6hzn', 32, 6, 1, 0, 0, 0, 2097155), ('t32s5zn', 32, 5, 1, 0, 0, 0, 2097154), ('h32s5hzn', 32, 5, 1, 0, 0, 0, 2097156), ('h32s4hzn', 32, 4, 1, 0, 0, 0, 2097156), ('t32s5hzwi', 32, 5, 1, 0, 0, 1, 9437187), ('t32s5hzni', 32, 5, 1, 0, 0, 1, 2097155), ('t16s4hzw', 16, 4, 1, 0, 0, 0, 9437187), ('t16s5hzw', 16, 5, 1, 0, 0, 0, 9437187), ('h16s5hzw2', 16, 5, 1, 0, 0, 0, 9438227), ('t16s4hzn', 16, 4, 1, 0, 0, 0, 2097155), ('t16s5hzn', 16, 5, 1, 0, 0, 0, 2097155), ('t16s5hzwi', 16, 5, 1, 0, 0, 1, 9437187), ('t16s5hzni', 16, 5, 1, 0, 0, 1, 2097155), ('s4s6hze', 128, 6, 1, 0, 0, 0, 35), ('s4s7hze', 128, 7, 1, 0, 0, 0, 35), ('s4s8hze', 128, 8, 1, 0, 0, 0, 35), ('s4s8hzeEH', 128, 8, 1, 0, 0, 0, 65571), ('s4s5hzeEH', 128, 5, 1, 0, 0, 0, 65571), ('s4s6hzeEH', 128, 6, 1, 0, 0, 0, 65571), ('s4s5hzem1', 128, 5, 1, 0, 1, 0, 35), ('s4s5hzem2', 128, 5, 1, 0, 2, 0, 35), ('h128s6e', 128, 6, 1, 0, 0, 0, 52), ('h128s10e', 128, 10, 1, 0, 0, 0, 52), ('h128s8eg2', 128, 8, 2, 0, 0, 0, 52), ('h128s10eg2', 128, 10, 2, 0, 0, 0, 52), ('h128s8em1', 128, 8, 1, 0, 1, 0, 52), ('s4s5hze2', 128, 5, 2, 0, 0, 0, 35), ('s4s6hze2', 128, 6, 2, 0, 0, 0, 35), ('s4s5hzei', 128, 5, 1, 0, 0, 1, 35), ('h128s8ei', 128, 8, 1, 0, 0, 1, 52), ('h32s5hze2', 32, 5, 1, 0, 0, 0, 1075), ('h32s5hze2i', 32, 5, 1, 0, 0, 1, 1075), ('h32s6hze2', 32, 6, 1, 0, 0, 0, 1075), ('h32s8hze2', 32, 8, 1, 0, 0, 0, 1075), ('h32s5ze2', 32, 5, 1, 0, 0, 0, 1074), ('h32s4hze2', 32, 4, 1, 0, 0, 0, 1075), ('h32s7hze2', 32, 7, 1, 0, 0, 0, 1075), ('f32s5hze2', 32, 5, 1, 0, 0, 0, 2083), ('f32s5hze2i', 32, 5, 1, 0, 0, 1, 2083), ('h16s5hze2', 16, 5, 1, 0, 0, 0, 1075), ('h16s5hze2i', 16, 5, 1, 0, 0, 1, 1075), ('h16s8hze2', 16, 8, 1, 0, 0, 0, 1075), ('h16s4hze2', 16, 4, 1, 0, 0, 0, 1075), ('h16s6hze2', 16, 6, 1, 0, 0, 0, 1075), ('h16s7hze2', 16, 7, 1, 0, 0, 0, 1075), ('f16s5hze2', 16, 5, 1, 0, 0, 0, 2083), ('d1s5hze', 128, 5, 1, 0, 0, 0, 4131), ('d2s5hze', 128, 5, 1, 0, 0, 0, 12323), ('d2s5hzw', 128, 5, 1, 0, 0, 0, 9449507), ('d2s5hzwP', 128, 5, 1, 0, 0, 0, 42999939), ('s4s5hzwP', 128, 5, 1, 0, 0, 0, 42991619), ('d1s5hzei', 128, 5, 1, 0, 0, 1, 4131), ('d2s5hzei', 128, 5, 1, 0, 0, 1, 12323), ('d0s5hzen', 128, 5, 1, 0, 0, 0, 4643), ('d0s5hzeni', 128, 5, 1, 0, 0, 1, 4643), ('t32d1s5hze', 32, 5, 1, 0, 0, 0, 4131), ('t32d2s5hze', 32, 5, 1, 0, 0, 0, 12323), ('t32d1s5hzei', 32, 5, 1, 0, 0, 1, 4131), ('m2s3m1hz', 128, 3, 2, 0, 1, 0, 3), ('m2s4m1hz', 128, 4, 2, 0, 1, 0, 3), ('m2s3m1h', 128, 3, 2, 0, 1, 0, 1), ('m2s4m1h', 128, 4, 2, 0, 1, 0, 1), ('m2s3m1hze', 128, 3, 2, 0, 1, 0, 35), ('m2s4m1hze', 128, 4, 2, 0, 1, 0, 35), ('m2s3m2hz', 128, 3, 2, 0, 2, 0, 3), ('m2s4m2hz', 128, 4, 2, 0, 2, 0, 3), ('m2s3m1z', 128, 3, 2, 0, 1, 0, 2), ('m2s4m1z', 128, 4, 2, 0, 1, 0, 2), ('m2s3m1zEH', 128, 3, 2, 0, 1, 0, 65538), ('m2s4m1zEH', 128, 4, 2, 0, 1, 0, 65538), ('m2s3m1hzEH', 128, 3, 2, 0, 1, 0, 65539), ('m2s4m1hzEH', 128, 4, 2, 0, 1, 0, 65539), ('g2s5z', 128, 5, 2, 0, 0, 0, 2), ('g2s5hz', 128, 5, 2, 0, 1, 0, 3), ('g2s5hze', 128, 5, 2, 0, 1, 0, 35), ('g2s6hz', 128, 6, 2, 0, 1, 0, 3), ('g2s4hz', 128, 4, 2, 0, 1, 0, 3), ('s4s6hzew1', 128, 6, 1, 0, 1, 0, 35), ('s4s7hzew1', 128, 7, 1, 0, 1, 0, 35), ('s4s8hzew1', 128, 8, 1, 0, 1, 0, 35), ('m2s3m1hzi', 128, 3, 2, 0, 1, 1, 3), ('m2s4m1hzi', 128, 4, 2, 0, 1, 1, 3), ('d2s5z', 128, 5, 1, 0, 0, 0, 12322), ('d2s4hze', 128, 4, 1, 0, 0, 0, 12323), ('d2s6hze', 128, 6, 1, 0, 0, 0, 12323), ('d2s5hzem2', 128, 5, 1, 0, 2, 0, 12323), ('d2s3hze', 128, 3, 1, 0, 0, 0, 12323), ('d2s4z', 128, 4, 1, 0, 0, 0, 12322), ('t32s4hze', 32, 4, 1, 0, 0, 0, 35), ('t32s7hze', 32, 7, 1, 0, 0, 0, 35), ('t16s4hze', 16, 4, 1, 0, 0, 0, 35), ('t16s7hze', 16, 7, 1, 0, 0, 0, 35), ('d2s6hzwP', 128, 6, 1, 0, 0, 0, 42999939), ('d2s5hzwPg', 128, 5, 1, 0, 0, 0, 59777155), ('d2s6hzwPg', 128, 6, 1, 0, 0, 0, 59777155), ('d2s6hzwPgw3', 128, 6, 1, 0, 3, 0, 59777155), ('d2s6hzwPgx', 128, 6, 1, 0, 0, 0, 261103747)]
    RQMS = {nm: 2 for nm in ('m2s3m1hz', 'm2s4m1hz', 'm2s3m1h', 'm2s4m1h', 'm2s3m1hze', 'm2s4m1hze', 'm2s3m2hz', 'm2s4m2hz', 'm2s3m1z', 'm2s4m1z', 'm2s3m1zEH', 'm2s4m1zEH', 'm2s3m1hzEH', 'm2s4m1hzEH', 'm2s3m1hzi', 'm2s4m1hzi')}
    RQI = {v[0]: i for i, v in enumerate(RQV)}
    RQTOL = {1: 0.004, 2: 0.005, 3: 0.006, 4: 0.006, 5: 0.007, 6: 0.007, 7: 0.008, 8: 0.008, 9: 0.008}
    RQKS = {'pooler': 4, 'unpooler': 2, 'o': 2, 'qkv_gate': 7}
    RQPROD = ['s4s5z', 's4s5hz', 's4s5hze', 'd2s5hze', 'n256s4hz', 'n256s5hz', 'n256s5z', 's4s5zEH', 's4s5hzEH']
    RQI = {v[0]: i for i, v in enumerate(RQV)}
    RQCUR = {RQI[n] for n in ('d2s6hzwPgw3', 'd2s6hzwPgx', 'd2s5hzwPg', 'd2s6hzwPg', 's4s5zw', 's4s5hzw', 'd2s5hzwP', 'd2s6hzwP', 's4s5hzwP', 't32s5hzw', 't32s6hzw', 't32s5zw', 'h32s5hzw', 'h32s4hzw', 't32s5hzwE', 't32s6hzwE', 't32s5hzwi', 't16s4hzw', 't16s5hzw', 'h16s5hzw2', 't16s5hzwi')}
    RQTOL = {1: 0.004, 2: 0.005, 3: 0.006, 4: 0.006, 5: 0.007, 6: 0.007, 7: 0.008, 8: 0.008, 9: 0.008}
    RQCU = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <type_traits>\nstruct alignas(64) RqTmap { unsigned long long v[16]; };\nstruct RqP {\n  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]\n  const uint32_t* esc;               // escape entries, [KS][NB][8][ecap] sentinel-terminated lists (+32 sentinels)\n  const uint32_t* esc2;              // FL bit 20: per-(warp,lane) sub-lists [KS][NB][8][32][4], sentinel-terminated\n  int ecap;                          // entries per (ks, nb, warp) list slot: fixed stride, so no offset load\n  __nv_bfloat16* out;                // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)\n  int* cnt;                          // [2][NB] zero / poll counters (FL bit 1), all zero between launches\n  unsigned long long* prof;          // INS stamps [KS][NB][2 WG][16]\n  uint32_t* sink;\n  int m, N, K, KC, NB, walias, ncnt;\n  uint32_t Tb;\n};\n__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {\n  asm volatile("{\\n.reg .pred p;\\nRQ_W_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n@!p bra RQ_W_%=;\\n}\\n" :: "r"(b), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n// wf_rq128b: relaxed (non-release) arrive. The x/W slots are only ever *read* by the consumer (LDS + wgmma, the latter\n// retired by wait_group), so the release ordering of the default arrive -- which makes the arrive wait for the LDS just\n// issued (P4: 95 clk) -- is not needed.\n__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\\n" :: "r"(b) : "memory"); }\n__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" :: "r"(b), "r"(tx) : "memory"); }\n__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");\n}\n__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\\n"\n               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");\n}\n__device__ __forceinline__ uint4 rq_lds(uint32_t a) {\n  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;\n}\n__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }\n// r6 c12 decode (variant 1), pw10 pw_dec / pw_unit unchanged\n__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {\n  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;\n  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);\n}\n__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {\n  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);\n  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);\n}\n// wf_dilp DILP (FL bit 12): the same 36 ALU ops, written as four independent 3-deep chains: every (hl, hh) pair is\n// computed first (8 words, 20 ops, all independent), then the 16 PRMTs (all independent). rq_unit\'s per-dec form makes the\n// compiler walk the four sub-blocks in order (each PRMT waits on its own LDS->LOP3->IADD chain); here the four chains\'\n// latencies overlap. Same values, same order of A[] writes.\n__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {\n  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;\n  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;\n  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;\n  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;\n  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);\n  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);\n  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);\n  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);\n  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);\n  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);\n  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);\n  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);\n}\n// wf_rq128b WK: apply one patch-table word (bit 15 valid, 11:8 reg, 7 half, 6:0 xor7) to a decoded A fragment. The\n// predicate is per-lane but the *instruction count* is warp-uniform, so the wgmma.fence no longer waits for a walker.\n__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {\n  if (w & 0x8000u) {\n    const int r = (int)((w >> 8) & 15);\n    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);\n#pragma unroll\n    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n  }\n}\n// wf_rq128b FX2: the same walk with a fixed iteration count (warp-uniform instruction count, so the wgmma.fence of the\n// warpgroup no longer waits for the warp that happens to walk the longest list). K must be >= the max hits per stage.\n__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {\n#pragma unroll\n  for (int it = 0; it < 2; it++) {\n    if (nxs == (uint32_t)seq) {\n      const int r = (int)((nx >> 8) & 15);\n      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n      const bool me = lane == (int)((nx >> 12) & 31);\n#pragma unroll\n      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;\n      ++ei;\n      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);\n      nx = __shfl_sync(0xffffffffu, ec, ei & 31);\n      nxs = nx >> 17;\n    }\n  }\n}\n// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within\n// the CTA\'s range. The warp\'s list is cached in registers, 32 entries per lane-spread window (entry i in lane i % 32), read\n// by shfl: no dependent global load per hit (pw10 reloaded the next entry from L2 after every hit, ~600 clk per escape).\n__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {\n  while (nxs == (uint32_t)seq) {\n    if (lane == (int)((nx >> 12) & 31)) {\n      const int r = (int)((nx >> 8) & 15);\n      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n#pragma unroll\n      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n    }\n    ++ei;\n    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);\n    nx = __shfl_sync(0xffffffffu, ec, ei & 31);\n    nxs = nx >> 17;\n  }\n}\n// wf_dilp WPF (FL bit 13): the same walk with the next entry\'s shfl issued before the current entry\'s 16 predicated XORs,\n// so the shfl latency (the only dependent chain in the walk) hides under the apply instead of stalling the wgmma.fence.\n__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {\n  while (nxs == (uint32_t)seq) {\n    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);\n    if (lane == (int)((nx >> 12) & 31)) {\n      const int r = (int)((nx >> 8) & 15);\n      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n#pragma unroll\n      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n    }\n    ++ei;\n    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }\n    nx = nxn;\n    nxs = nx >> 17;\n  }\n}\n// FL bit 20: per-thread staged cursor.  E holds this thread\'s own escape entries sorted by stage (head = E.x),\n// hs = E.x >> 17 kept pre-shifted so the common path is one compare + one branch; no shfl, no cross-lane dependency.\n// The apply needs a runtime register index, so it is either 16 predicated XORs (if-converted -> 32 instrs EVERY stage,\n// measured: loop body 2120 vs 1120 no-escape) or a real branch around them.  asm volatile cannot be if-converted, so\n// rq_xor16 keeps the branch: common path = ISETP + BRA.  FL bit 22 = the __any_sync (warp-uniform branch) flavour.\n__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {\n  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;\n  asm volatile(\n      "{\\n\\t.reg .pred p;\\n\\t"\n      "setp.eq.u32 p, %16, 0;\\n\\t@p xor.b32 %0, %0, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 1;\\n\\t@p xor.b32 %1, %1, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 2;\\n\\t@p xor.b32 %2, %2, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 3;\\n\\t@p xor.b32 %3, %3, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 4;\\n\\t@p xor.b32 %4, %4, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 5;\\n\\t@p xor.b32 %5, %5, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 6;\\n\\t@p xor.b32 %6, %6, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 7;\\n\\t@p xor.b32 %7, %7, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 8;\\n\\t@p xor.b32 %8, %8, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 9;\\n\\t@p xor.b32 %9, %9, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 10;\\n\\t@p xor.b32 %10, %10, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 11;\\n\\t@p xor.b32 %11, %11, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 12;\\n\\t@p xor.b32 %12, %12, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 13;\\n\\t@p xor.b32 %13, %13, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 14;\\n\\t@p xor.b32 %14, %14, %17;\\n\\t"\n      "setp.eq.u32 p, %16, 15;\\n\\t@p xor.b32 %15, %15, %17;\\n\\t}"\n      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),\n        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])\n      : "r"(r), "r"(xr));\n}\n__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }\n__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {  // if-convertible 16-way select\n  const int r = (int)((nx >> 8) & 15);\n  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);\n#pragma unroll\n  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;\n}\n__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 20: real branch\n  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }\n}\n__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 22: warp-uniform\n  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {\n    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }\n  }\n}\n// bit 23: warp-uniform branch (__any_sync) around the asm apply -> the apply is neither if-converted nor hoisted out of\n// the loop (micro: loop body 107 vs 101 no-escape, 115 vote+select, 199 asm alone), so wgmma.fence has nothing to wait for\n__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {\n  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {\n    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }\n  }\n}\n// FL bit 25 (wf_escur3 H2b, ported): patch the 8 hi-byte registers instead of the 16 A registers.\n// rq_unit_ilp builds A[4g+0]=PRMT(q0,hl_g,0x5140) A[4g+1]=PRMT(q0,hl_g,0x7362) A[4g+2]=PRMT(q0,hh_g,0x5140)\n// A[4g+3]=PRMT(q0,hh_g,0x7362), so entry (reg, half) -> H[reg>>1], byte (reg&1)*2 + half => 8 predicated XORs\n// instead of 16 (half the apply block, so the taken branch over it is cheap).\n__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {\n  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;\n  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;\n  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;\n  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;\n}\n__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {\n  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);\n  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);\n  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);\n  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);\n  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);\n  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);\n  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);\n  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);\n}\n__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {\n  const uint32_t r = (nx >> 8) & 15u;\n  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));\n  const uint32_t ri = r >> 1;\n  asm volatile(\n      "{\\n\\t.reg .pred p;\\n\\t"\n      "setp.eq.u32 p, %8, 0;\\n\\t@p xor.b32 %0, %0, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 1;\\n\\t@p xor.b32 %1, %1, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 2;\\n\\t@p xor.b32 %2, %2, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 3;\\n\\t@p xor.b32 %3, %3, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 4;\\n\\t@p xor.b32 %4, %4, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 5;\\n\\t@p xor.b32 %5, %5, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 6;\\n\\t@p xor.b32 %6, %6, %9;\\n\\t"\n      "setp.eq.u32 p, %8, 7;\\n\\t@p xor.b32 %7, %7, %9;\\n\\t}"\n      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])\n      : "r"(ri), "r"(xr));\n}\n__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {\n  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {\n    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }\n  }\n}\n__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0\n  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\ntemplate <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {\n#pragma unroll\n  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");\n}\n__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {\n#pragma unroll\n  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");\n}\n__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline (P4)\n  uint32_t d;\n  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\\n" : "=r"(d) : "f"(hi), "f"(lo));\n  return d;\n}\ntemplate <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);\ntemplate <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);\n@@WGMMA@@\n\ntemplate <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>\nstruct RqC {\n  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;  // FL bit 4 (rs32): HALF, 64 W rows per CTA\n  static constexpr int XBS = MS * XB, WBS = MS * WB;  // MS k64 stages per ring slot (MS = 2: merged k128 slot)\n  static constexpr int PTW = 68;  // u32 per (slot, warp): hdr, u0 mask, u1 mask, 2 patch words per lane\n  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);  // WK patch table\n};\n\n// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier\n// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes; pw24h P4 lesson), a W empty barrier\n// (released by every math warp right after its LDS: W is dead once in registers) and an x empty barrier (released after\n// the wait_group that retires the slot\'s wgmmas). The W lane may refill a slot before the x lane: its next arrive on the\n// slot\'s full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),\n// so phases never mix. Consumers run GS k64 stages per round: GS full waits, one wgmma.fence, 4*GS wgmma, one commit,\n// one wait_group 1 (P4: k128 rounds amortise the per-round bookkeeping).\ntemplate <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>\n__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {\n#if defined(__CUDA_ARCH_FEAT_SM90_ALL)\n  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;\n  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;\n  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;\n  constexpr bool MRG = (FL & 64) != 0;    // one empty barrier per slot: the x release is folded into the W release\n  constexpr bool RLAX = (FL & 128) != 0;  // relaxed (non-release) empty arrive\n  constexpr bool NOE = (FL & 512) != 0;   // PROBE: no escape walk (wrong output, times the floor)\n  constexpr bool FX2 = (FL & 16384) != 0;  // fixed-iteration uniform escape loop (bit 14: bit 10 is pw47\'s H2)\n  constexpr bool WK = (FL & 32768) != 0;   // patch-table walker (warp PW+3) instead of the per-warp escape list walk (bit 15: bit 11 is pw47\'s F2)\n  constexpr bool DILP = (FL & 4096) != 0; // wf_dilp: 4 independent decode chains (rq_unit_ilp)\n  constexpr bool WPF = (FL & 8192) != 0;  // wf_dilp: escape walk with the next-entry shfl prefetched\n  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");  // ZI: in-kernel zeroing of out (no memset node)\n  constexpr bool RES = PRB == 8 || PRB == 10;                           // resident: no TMA, no barriers\n  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;       // x streamed\n  constexpr bool WON = PRB != 7 && !RES;                               // W streamed\n  constexpr bool SELF = PRB == 5 || PRB == 6;                          // producers self-paced (no consumer)\n  // rs32 HALF (FL bit 4): one math warpgroup, 64 W rows per CTA (= half h of the 128-row pack block: tiles 4h..4h+3, a\n  // contiguous 6,144 B within each 12,288 B chunk); grid x = 2 NB; math WG1 exits at once; NW = math warps\n  constexpr bool HALF = (FL & 16) != 0;\n  static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))\n                || (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");\n  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;\n  // wf_rq32b: 2 CTAs per SM. FL bit 10 (H2): 256-thread CTA = 4 math warps + W lane + x lane + 2 zeroing warps, HALF\n  // (64 W rows) only, launch cap 128 regs, math 216 / producer 40. FL bit 11 (F2): 384 threads, full 128 rows, launch\n  // cap 84 regs, math 104 / producer 40 (KS must double so the grid still fills 2 x 132 SMs).\n  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;\n  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");\n  constexpr int PW = H2 ? 4 : 8;                       // first producer warp (W lane = PW, x lane = PW+1, zero = PW+2..)\n  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);     // math-warp setmaxnreg target (H2 pool = 256*128, F2 = 384*80)\n  // rs32 EARLY (FL bit 5): the W lane thread itself inits the barriers and issues the first min(ST, KCS) W chunks and x\n  // tiles before the CTA-wide __syncthreads (consumers touch the barriers only after it); the lanes resume at stage ST\n  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;\n  // MS (k64 stages per ring slot): one full/empty barrier pair, one MS*12 KB W bulk and MS x tiles per slot; the consumer\n  // round must cover a whole slot (GS == MS) so a slot is released exactly once per round\n  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");\n  extern __shared__ __align__(1024) uint8_t smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;\n  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;\n  const uint32_t ptab = bars + 24 * ST + 16;  // WK patch table: [slot][warp][hdr + 2 words per lane]\n  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;\n  const int cb = nb * 128 + 64 * hh;  // first out column of this CTA\n  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;\n  const unsigned long long gt0 = INS ? rq_gt() : 0;\n  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,\n                 VASM = (FL & 8388608) != 0;\n  constexpr bool CURP = (FL & 33554432) != 0;  // wf_escur3 H2b: cursor + 8-way hi-byte apply (rq_hi8/rq_fixp8/rq_prmtA)\n  // escape-list window issued before the producers start the W flood (a load issued after it waits behind ~28 MB)\n  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;\n  // wf_rq32 FL bit 8 (ESPLIT): the entry x tiles are issued by the x lane (warp 9) in parallel with the W lane\'s bulks\n  // (one bar.sync 6,64 after the init fence); bit 9 (EFENCE): the epilogue\'s fence.proxy.async.global is dropped (the\n  // zeroing warp already fenced its own stores before publishing zflag).  Both measured within noise (batch 3):\n  // ESPLIT -0.06..+0.11 us, EFENCE -0.22..+0.05 us on qkv m=32/16 -> no RQV entry uses them (dead code, kept for the\n  // record; FL 35 is unchanged).\n  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;\n  constexpr bool RG = (FL & 16777216) != 0;  // RQ-REDG (claude-proj): per-thread red.global merge from the slab\n  static_assert(!RG || (!(FL & 65536) && !(FL & 12) && PRB == 0), "RG: non-EH reduce-add epilogue only");\n  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;\n  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);\n  if (CUR && warp < NW)  // 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait\n    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);\n  uint32_t hs = E4.x >> 17;\n  if (ESPLIT && EARLY) {\n    if (warp == PW && lane == 0) {\n      for (int i = 0; i < ST; i++) {\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wempty + 8 * i), "r"(NW));\n        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xempty + 8 * i), "r"(NW));\n      }\n      asm volatile("st.shared.u32 [%0], 0;\\n" :: "r"(zflag) : "memory");\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\\n" ::: "memory");\n    if (warp == PW && lane == 0) {\n      const int nbw = p.walias ? nb % p.walias : nb;\n      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;\n      uint64_t pw = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n      for (int s = 0; s < ST && s < KCS; s++) {\n        rq_expect(full + 8 * s, WB);\n        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);\n        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);\n      }\n    }\n    if (warp == PW + 1 && lane == 0 && XON) {\n      uint64_t px = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      for (int s = 0; s < ST && s < KCS; s++) {\n        rq_expect(full + 8 * s, XB);\n        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);\n        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);\n      }\n    }\n  } else if (tid == (EARLY ? PW * 32 : 0)) {\n    for (int i = 0; i < ST; i++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(wempty + 8 * i), "r"(NW));\n      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(xempty + 8 * i), "r"(NW));\n    }\n    asm volatile("st.shared.u32 [%0], 0;\\n" :: "r"(zflag) : "memory");\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    if (EARLY) {\n      const int nbw = p.walias ? nb % p.walias : nb;\n      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;\n      uint64_t pw = 0, px = 0;\n      if (HINT) {\n        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pw));\n        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(px));\n      }\n      for (int s = 0; s < MS * ST && s < KCS; s += MS) {\n        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;\n        rq_expect(full + 8 * slot, n * WB);  // two arrivals (count 2), as the W and x lanes would make\n        rq_expect(full + 8 * slot, n * XB);\n        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);\n        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);\n        for (int j = 0; j < n; j++) {\n          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);\n          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);\n        }\n      }\n    }\n  }\n  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\\n" :: "l"((unsigned long long)&tx) : "memory");\n  __syncthreads();\n  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;\n  uint32_t ec0 = 0xffffffffu;\n  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);\n  auto walk = [&]() {  // WK patch-table walker (warp PW+3): lane l walks math warp l\'s escape list and publishes\n    // (hdr, 2 words per lane) into the slot\'s table before arriving on the slot\'s full barrier\n    const int lw = lane & 7;\n    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;\n    uint32_t* const tb0 = ptabp + lw * C::PTW;\n    int ei = 0, slot = 0, r = 0;\n    uint32_t ec = ec0, u0 = 0, u1 = 0;\n    for (int s = 0; s < KCS; s++) {\n      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);\n      uint32_t* const tb = tb0 + slot * 8 * C::PTW;\n      if (lane < 8) {  // clear the words this slot\'s previous fill set (the consumer is done with them: xempty)\n        uint32_t q0 = tb[1], q1 = tb[2];\n        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }\n        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }\n        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;\n      }\n      while (lane < 8 && (ec >> 17) == (uint32_t)s) {\n        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);\n        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);\n        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;\n        ++ei;\n        ec = __ldg(myel + ei);\n      }\n      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }\n      __syncwarp();\n      if (lane == 0) rq_arrive(full + 8 * slot);\n      if (++slot == ST) { slot = 0; r++; }\n    }\n  };\n  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW+1)\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\\n");\n    if (warp == PW && lane == 0 && WON) {\n      const int nbw = p.walias ? nb % p.walias : nb;\n      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;\n      uint64_t pol = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\\n" : "=l"(pol));\n      unsigned long long tw = 0;\n      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued\n      int slot = 0, r = EARLY ? 1 : 0;\n      for (int s = se; s < KCS; s += MS) {\n        const int n = (KCS - s < MS) ? KCS - s : MS;\n        if (s >= MS * ST) {\n          const unsigned long long t0 = INS ? clock64() : 0;\n          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);\n          if (INS) tw += clock64() - t0;\n        }\n        if constexpr (!(FL & (1 << 26))) rq_expect(full + 8 * slot, n * WB);\n        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);\n        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);\n        if constexpr (FL & (1 << 26)) rq_expect(full + 8 * slot, n * WB);\n        if (++slot == ST) { slot = 0; r++; }\n      }\n      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);\n      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }\n    } else if (warp == PW + 1 && lane == 0 && XON) {\n      uint64_t pol = 0;\n      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\\n" : "=l"(pol));\n      unsigned long long tw = 0;\n      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued\n      int slot = 0, r = EARLY ? 1 : 0;\n      for (int s = se; s < KCS; s += MS) {\n        const int n = (KCS - s < MS) ? KCS - s : MS;\n        if (s >= MS * ST) {\n          const unsigned long long t0 = INS ? clock64() : 0;\n          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);\n          if (INS) tw += clock64() - t0;\n        }\n        if constexpr (!(FL & (1 << 27))) rq_expect(full + 8 * slot, n * XB);\n        for (int j = 0; j < n; j++) {\n          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);\n          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);\n        }\n        if constexpr (FL & (1 << 27)) rq_expect(full + 8 * slot, n * XB);\n        if (++slot == ST) { slot = 0; r++; }\n      }\n      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);\n      if (INS) p.prof[cta * 32 + 10] = tw;\n    } else if (ZI && warp >= PW + 2) {  // in-kernel zeroing: this CTA\'s 1/KS token slice of its row block\'s 128 out columns,\n      // then a release increment of the block\'s counter; every reduce-add into the block first acquires counter == KS\n      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);\n      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {\n        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;\n        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\\n" :: "l"(d), "r"(0) : "memory");\n      }\n      asm volatile("fence.proxy.async.global;\\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds\n      asm volatile("bar.sync 4, 64;\\n" ::: "memory");\n      if (t == 0) {\n        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\\n" :: "l"(p.cnt + blockIdx.x) : "memory");\n        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it\n        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.\n        uint32_t c = 0;\n        for (int it = 0; it < (1 << 22); it++) {\n          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");\n          if ((int)c >= KS) break;\n          __nanosleep(128);\n        }\n        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n        asm volatile("st.release.cta.shared.u32 [%0], 1;\\n" :: "r"(zflag) : "memory");\n        // the last of the block\'s KS pollers resets both counters for the next launch (the kernel boundary orders it)\n        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }\n      }\n      if (WK && warp == PW + 3) walk();\n    } else if (WK && warp == PW + 3) {\n      walk();\n    }\n    return;\n  }\n  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)\n  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\\n");\n  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\\n");\n  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n");\n  if (SELF || (HALF && warp >= 4)) return;\n  const int g = warp >> 2, w = warp & 3;\n  int ei = 0;\n  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;\n  uint32_t Tb = p.Tb;\n  asm volatile("" : "+r"(Tb));\n  const uint32_t wl = wring + warp * 1536 + lane * 16;\n  const uint64_t xd0 = rq_desc(xring);\n  float D[ND];  // never zero-filled: scale-d 0 on the CTA\'s first k16 (a generic write would serialise the pipe, C7515)\n  uint32_t A0[GS][16], A1[GS][16];\n#pragma unroll\n  for (int j = 0; j < GS; j++)\n#pragma unroll\n    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;\n  uint4 Q[GS][3];\n#pragma unroll\n  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);\n  uint32_t sink = 0;\n  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;\n#define RQ_T0() do { if (INS) tq = clock64(); } while (0)\n#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)\n  if (INS) { tq0 = clock64(); tq = tq0; }\n  const unsigned long long gtl0 = INS ? rq_gt() : 0;\n  unsigned long long gtw0 = 0;\n  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds\n  // round G = stages GS*G .. GS*G + GS - 1 (the last round may be partial)\n  auto ldr = [&](int G) {  // full waits, LDS of this warp\'s 48 B per lane per stage, W slots released\n#pragma unroll\n    for (int j = 0; j < GS; j++) {\n      const int s = GS * G + j;\n      if (s < KCS) {\n        const int slot = RES ? 0 : (s / MS) % ST;\n        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);\n        if (PRB != 1 && PRB != 2) {\n          const uint32_t a = wl + slot * WBS + (s % MS) * WB;\n          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);\n        }\n      }\n    }\n    RQ_T1(1);\n    if (!RES && !MRG) {\n      __syncwarp();\n      if (lane == 0) {\n#pragma unroll\n        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));\n      }\n    }\n    RQ_T1(2);\n  };\n  auto xrel = [&](int G) {\n    if (!RES) {\n      __syncwarp();\n      if (lane == 0) {\n#pragma unroll\n        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {\n          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);\n          if (RLAX) rq_arrive_r(b); else rq_arrive(b);\n        }\n      }\n    }\n    RQ_T1(7);\n  };\n  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {\n    if (INS) {  // force the LDS results in: time the data wait separately from the decode ALU work\n      uint32_t t = 0;\n#pragma unroll\n      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;\n      asm volatile("" : "+r"(t));\n      sink += t & 1;\n      RQ_T1(4);\n    }\n#pragma unroll\n    for (int j = 0; j < GS; j++) {\n      if (j < ns) {\n        if (PRB == 10) {\n#pragma unroll\n          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;\n        } else {\n          if constexpr (CURP) {\n            uint32_t H[8];\n            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);\n            rq_fixp8(H, GS * G + j, E4, hs);\n            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);\n          } else {\n          const uint32_t* const tb = ptabp + ((((GS * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;\n          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;\n          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);\n          if (WK) {\n            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }\n          } else if constexpr (CUR && VASM) rq_fixw(A[j], GS * G + j, E4, hs);\n          else if constexpr (CUR && VOTE) rq_fixv(A[j], GS * G + j, E4, hs);\n          else if constexpr (CUR) rq_fixc(A[j], GS * G + j, E4, hs);\n          else if (NOE) { } else if (FX2) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n          else if (WPF) rq_fixp(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n          else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);\n          }\n        }\n      }\n    }\n    RQ_T1(3);\n  };\n  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {  // NSC: compile-time stage count of this round\n    constexpr int NS = decltype(NSC)::value;\n    rq_facc<ND>(D);\n    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");\n#pragma unroll\n    for (int j = 0; j < NS; j++) {\n      const int s = GS * G + j;\n      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);\n#pragma unroll\n      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");\n    rq_facc<ND>(D);\n    if (INS && G == 0) gtw0 = rq_gt();\n    RQ_T1(5);\n  };\n  auto fa = [&](uint32_t (&A)[GS][16]) {\n#pragma unroll\n    for (int j = 0; j < GS; j++) rq_fa(A[j]);\n  };\n  if (PRB == 1 || PRB == 2 || PRB == 3) {\n#pragma unroll 1\n    for (int G = 0; G < NGT; G++) {\n      ldr(G);\n      if (PRB == 3) {\n        dec(G, KCS - GS * G, A0);\n#pragma unroll\n        for (int j = 0; j < GS; j++)\n#pragma unroll\n          for (int i = 0; i < 16; i++) sink ^= A0[j][i];\n      }\n      if (PRB != 1) xrel(G);\n    }\n  } else if (PRB == 0 || PRB == 4 || RES) {\n    // WM 0: dec(G) -> issue(G) -> LDS(G+1) -> wait_group 1 -> release x(G-1)  (decode on the wait->issue chain)\n    // WM 1: issue(G) -> LDS(G+1) + dec(G+1) under wgmma(G) -> wait_group 0 -> release x(G) at once\n    // WM 2: issue(G) -> LDS(G+1) + dec(G+1) -> wait_group 1 -> release x(G-1): the decode of the next round runs under\n    //       the two queued groups; A triple-buffered (G-1 still in flight, G queued, G+1 being written)\n    uint32_t A2[GS][16];\n#pragma unroll\n    for (int j = 0; j < GS; j++)\n#pragma unroll\n      for (int i = 0; i < 16; i++) A2[j][i] = 0u;\n    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {\n      if (WM == 0) {\n        dec(G, decltype(NSC)::value, A);\n        mma(G, NSC, A);\n        if (G + 1 < NGT) ldr(G + 1);\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        fa(Ap);\n        RQ_T1(6);\n        if (G > 0) xrel(G - 1);\n      } else if (WM == 3) {  // RQ-SB (claude-proj-h #3849): the x release is never behind a full wait\n        dec(G, decltype(NSC)::value, A);\n        mma(G, NSC, A);\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        fa(Ap);\n        RQ_T1(6);\n        if (G > 0) xrel(G - 1);\n        if (G + 1 < NGT) ldr(G + 1);\n      } else if (WM == 1) {\n        mma(G, NSC, A);\n        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }\n        asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n        fa(A);\n        RQ_T1(6);\n        xrel(G);\n      } else {\n        mma(G, NSC, A);\n        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }\n        asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");\n        fa(Ap);\n        RQ_T1(6);\n        if (G > 0) xrel(G - 1);\n      }\n    };\n    using FULLR = std::integral_constant<int, GS>;\n    using ONER = std::integral_constant<int, 1>;\n    ldr(0);\n    if (WM == 1 || WM == 2) dec(0, GS, A0);\n    int G = 0;\n    if (WM == 2) {  // buffer of round G = G % 3; host guarantees KCS >= GS\n      round(0, FULLR{}, A0, A1, A2);\n      G = 1;\n#pragma unroll 1\n      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }\n      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }\n      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }\n      if (GS > 1 && NGT > NGF) {\n        const int b = G % 3;\n        if (b == 0) round(G, ONER{}, A0, A1, A2);\n        else if (b == 1) round(G, ONER{}, A1, A2, A0);\n        else round(G, ONER{}, A2, A0, A1);\n        G++;\n      }\n    } else {\n      round(0, FULLR{}, A0, A1, A1);\n      G = 1;\n#pragma unroll 1\n      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }\n      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }\n      if (GS > 1 && NGT > NGF) {  // partial last round (KCS % GS stages; GS = 2: one stage), buffer parity by G\n        if (G & 1) round(G, ONER{}, A1, A0, A0);\n        else round(G, ONER{}, A0, A1, A1);\n        G++;\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");\n    rq_facc<ND>(D);\n    fa(A0); fa(A1); fa(A2);\n    if (WM != 1) xrel(NGT - 1);\n  }\n  if (INS) pc[0] = clock64() - tq0;\n  const unsigned long long gtl1 = INS ? rq_gt() : 0;\n  RQ_T0();\n  if (PRB == 0 || PRB == 7) {  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add\n    if (PRB == 7) {\n#pragma unroll\n      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;\n    }\n    if constexpr (FL & 65536) {\n    const unsigned long long ce0 = INS ? clock64() : 0;\n    unsigned long long ce[5] = {0, 0, 0, 0, 0};\n    asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free\n    if (INS) ce[0] = clock64() - ce0;\n    const uint32_t slab = xring + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n    // rs128b FL bit 16 (EH): two token halves per warpgroup slab, the first half\'s reduce-add issued before the second\n    // half\'s stmatrix (the TMA read of half 0 overlaps the stmatrix of half 1); the out map\'s box is NT / 2 tokens.\n    // FL bit 17 (EP): the issuing thread polls the zero flag before its stmatrix instead of after the slab barrier.\n    constexpr bool EH = (FL & 65536) != 0, EP = false;  // EH only: historical EP is deliberately unported\n    const bool issuer = (w == 0 && lane == 0);\n    auto zpoll = [&]() {\n      if (ZI) {  // the block\'s zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)\n        uint32_t f = 0;\n        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n        if (!f) asm volatile("trap;");\n        asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      }\n    };\n    if (EP && issuer) zpoll();\n    auto stsm = [&](int pp) {\n      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n    };\n    auto issue = [&](int tok0, uint32_t src) {\n      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n"\n                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");\n      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");\n    };\n    if (EH) {\n#pragma unroll\n      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n      if (issuer) {\n        if (!EP) zpoll();\n        issue(0, slab);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n      }\n#pragma unroll\n      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n      if (INS) ce[1] = clock64() - ce0;\n      if (issuer) {\n        if (INS) ce[2] = clock64() - ce0;\n        issue(NT / 2, slab + (NT / 2) * 128);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n        if (INS) ce[3] = clock64() - ce0;\n        asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        if (INS) ce[4] = clock64() - ce0;\n      }\n    } else {\n#pragma unroll\n      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n      asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n      if (INS) ce[1] = clock64() - ce0;\n      if (issuer) {\n        if (!EP) zpoll();\n        if (INS) ce[2] = clock64() - ce0;\n        issue(0, slab);\n        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n        if (INS) ce[3] = clock64() - ce0;\n        asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n        if (INS) ce[4] = clock64() - ce0;\n      }\n    }\n    RQ_T1(8);\n    if (INS && g == 0 && w == 0 && lane == 0) {\n#pragma unroll\n      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];\n    }\n    } else {\n    const unsigned long long ce0 = INS ? clock64() : 0;\n    unsigned long long ce[5] = {0, 0, 0, 0, 0};\n    asm volatile("bar.sync 1, %0;\\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free\n    if (INS) ce[0] = clock64() - ce0;\n    const uint32_t slab = xring + g * XB;\n    const int j = lane >> 3, rr = lane & 7;\n#pragma unroll\n    for (int pp = 0; pp < NT / 16; pp++) {\n      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;\n      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);\n      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);\n      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);\n      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n    }\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    asm volatile("bar.sync %0, 128;\\n" :: "r"(2 + g) : "memory");\n    if (INS) ce[1] = clock64() - ce0;\n    if constexpr (RG) {  // RQ-REDG: every thread of the WG reads 16 B chunks of the slab and reduce-adds them from registers (generic proxy)\n      if (ZI) {  // the block\'s zeroing is complete (flag set long before; bounded spin, trap on timeout); generic reds need no proxy fence\n        uint32_t f = 0;\n        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n        if (!f) asm volatile("trap;");\n      }\n      if (INS) ce[2] = clock64() - ce0;\n      const int tw = w * 32 + lane;\n#pragma unroll\n      for (int it = 0; it < NT * 8 / 128; it++) {\n        const int idx = it * 128 + tw, tok = idx >> 3, ch = idx & 7;\n        if (tok < p.m) {\n          uint32_t v0, v1, v2, v3;\n          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\\n" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "r"(slab + tok * 128 + ((ch ^ (tok & 7)) << 4)) : "memory");\n          __nv_bfloat16* d = p.out + (size_t)tok * p.N + cb + 64 * g + 8 * ch;\n          asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\\n" :: "l"(d), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");\n        }\n      }\n      if (INS) { ce[3] = clock64() - ce0; ce[4] = ce[3]; }\n    } else if (w == 0 && lane == 0) {\n      if (ZI) {  // the block\'s zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)\n        uint32_t f = 0;\n        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(f) : "r"(zflag) : "memory");\n        if (!f) asm volatile("trap;");\n        if (!EFENCE) asm volatile("fence.proxy.async.global;\\n" ::: "memory");\n      }\n      if (INS) ce[2] = clock64() - ce0;\n      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\\n"\n                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\\n"\n                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");\n      asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");\n      if (INS) ce[3] = clock64() - ce0;\n      asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory");\n      if (INS) ce[4] = clock64() - ce0;\n    }\n    RQ_T1(8);\n    if (INS && g == 0 && w == 0 && lane == 0) {\n#pragma unroll\n      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];\n    }\n    }\n  } else {\n    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;\n  }\n  if (INS && w == 0 && lane == 0) {\n#pragma unroll\n    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];\n    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }\n  }\n#undef RQ_T0\n#undef RQ_T1\n#endif\n}\n\ntypedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,\n                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,\n                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);\nstatic_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");\n// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written\nstatic int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {\n  static RqEnc enc = nullptr;\n  if (!enc) {\n    void* fn = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }\n    enc = (RqEnc)fn;\n  }\n  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;\n  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};\n  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};\n  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};\n  cuuint32_t estr[2] = {1, 1};\n  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;\n}\ntemplate <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>\nstatic int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {\n  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;\n  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;\n  if (info) {\n    cudaFuncAttributes a;\n    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }\n    if (info == 4) {  // wf_rq32b: CTAs per SM at this launch geometry (regs + smem)\n      int nb = 0;\n      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);\n      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }\n      return nb;\n    }\n    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;\n  }\n  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;\n  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {\n    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;\n  }\n  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;\n  RqTmap tx, to;\n  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);\n  if (r) return r;\n  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);\n  if (r) return r;\n  static bool once = false;\n  if (!once) {\n    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }\n    once = true;\n  }\n  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);\n  const cudaError_t e = cudaGetLastError();\n  return e == cudaSuccess ? 0 : (int)e;\n}\nint64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,\n              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {\n  RqP p = {};\n  if (!info) {\n    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;\n    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;\n    const int64_t nl = KS * W.size(0) * 8;\n    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;\n    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;\n    p.ncnt = (int)cnt.numel();\n    if (esc2.numel() && esc2.numel() < nl * 128) return -14;\n    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);\n    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;\n    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();\n    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;\n    p.sink = (uint32_t*)sink.data_ptr();\n    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);\n    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff);\n  }\n  switch (v) {\n@@CASES@@\n  }\n  return -2;\n}\n'

    def _rqwg(n):
        nd = n // 2
        d = ', '.join(('%%%d' % i for i in range(nd)))
        a = ', '.join(('%%%d' % (nd + i) for i in range(4)))
        outs = ', '.join(('"+f"(D[%d])' % i for i in range(nd)))
        return 'template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n"\n    : %s\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));\n}\n' % (n, nd, nd + 5, n, d, a, nd + 4, outs)

    def _rqss(n):
        nd = n // 2
        d = ', '.join(('%%%d' % i for i in range(nd)))
        outs = ', '.join(('"+f"(D[%d])' % i for i in range(nd)))
        return 'template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n"\n    : %s\n    : "l"(da), "l"(db), "r"(scd));\n}\n' % (n, nd, nd + 2, n, d, nd, nd + 1, outs)

    def _rqsrc(vs):
        cases = '\n'.join(('    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);' % (i, ', '.join((str(a) for a in v[1:8] + (RQMS.get(v[0], 1),)))) for i, v in enumerate(vs)))
        return RQCU.replace('@@WGMMA@@', _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)).replace('@@CASES@@', cases)
    RQFLAGS = ['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr']
    _rqmod = [None, None]
    _rqmod2 = [None, None]

    def _rqext(vs=None, verbose=False, slot=None):
        vs = RQV if vs is None else vs
        src = _rqsrc(vs)
        slot = _rqmod if slot is None else slot
        if slot[0] is None or slot[1] != src:
            import os
            tag = ('rq128_%x' if slot is _rqmod else 'rq32_%x') % (hash(src) & 4294967295)
            flags = RQFLAGS + (['-Xptxas=-v'] if verbose else [])
            slot[0] = load_inline(tag + ('v' if verbose else ''), cpp_sources='int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);', cuda_sources=src, functions=['rqrun'], extra_cuda_cflags=flags, verbose=verbose)
            slot[1] = src
        return slot[0]

    def _pack_nat(w):
        N, K = w.shape
        W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
        return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()

    def _rqpack(w):
        N, K = w.shape
        c = _c12(_pack_nat(w), 1)
        if c is None or N % 128:
            return None
        data, tab, esc = c
        T, KC = data.shape[:2]
        lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
        return (lay, tab, esc)

    def _rqunpack(lay, tab, esc, N, K):
        NB, KC = lay.shape[:2]
        data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
        v = _unc12(data, tab, esc, 1)
        W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
        return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)

    def _rqesc(esc6, NB, KC, KS, dev):
        G = KS * NB * 8
        if len(esc6):
            tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
            nb, wt = (tile // 8, tile % 8)
            s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
            ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
            u = ch - s0[ks]
            ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
            gw = (ks * NB + nb) * 8 + wt
            o = torch.argsort(gw * 65536 + u)
            gw, ent = (gw[o], ent[o])
            rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
            cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
        else:
            cap = 32
        arr = torch.full((G * cap + 32,), 4294967295, dtype=torch.long, device=dev)
        if len(esc6):
            arr[gw * cap + rank] = ent
        arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
        return (arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev))

    def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
        G = KS * NB * 8
        if not len(esc6):
            return (torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.int32, device=dev), 0)
        tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
        nb, wt = (tile // 8, tile % 8)
        s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
        ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
        u = ch - s0[ks]
        ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
        slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
        o = torch.argsort(slot * 65536 + u)
        slot, ent = (slot[o], ent[o])
        rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
        mx = int(rank.max()) + 1
        if mx > CAPT:
            return (None, mx)
        arr = torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.long, device=dev)
        arr[slot * CAPT + rank] = ent
        return (torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx)
    RQKS = {'pooler': 4, 'unpooler': 2, 'o': 2, 'qkv_gate': 7}
    RQPROD = ['s4s5hze', 'd2s5hze', 'd2s6hze', 'd2s5hzem2', 's4s5hzeEH', 'n256s5m1hzmEH', 'n256s5m1hzm', 'd2s5hzwP', 's4s5hzw', 'd2s6hzwP', 'd2s5hzwPg', 'd2s6hzwPg', 'd2s6hzwPgw3', 'd2s6hzwPgx']
    RQKSV = {'h128s8e': 1, 'h128s6e': 1, 'h128s10e': 1, 'h128s8em1': 1, 'h128s8eg2': 1, 'h128s10eg2': 1}
    RQBAKE_L = {('unpooler', 128): ['d2s5hze', 'd2s6hzwPg', 'd2s6hzwP', 's4s5hzw', 's4s5hzeEH', 's4s5hze', 'd2s6hze'], ('pooler', 128): ['d2s5hze', 'd2s6hzwPg', 'd2s6hzwP', 's4s5hzw', 's4s5hzeEH', 'd2s6hze'], ('qkv_gate', 128): ['d2s5hze', 'd2s5hzwPg', 'd2s5hzwP', 's4s5hzw', 's4s5hzeEH', 'd2s6hze'], ('qkv_gate', 256): ['n256s5m1hzmEH', 'n256s5m1hzm'], ('pooler', 256): ['n256s5m1hzmEH', 'n256s5m1hzm']}
    RQBAKE = {128: [], 256: []}
    RQLAYERS = ('pooler', 'qkv_gate', 'unpooler', 'o')
    RQ = True
    _rqthr = []

    def _rqstart(prod=None, slot=None, thr=None, tag='rq'):
        import threading
        prod = RQPROD if prod is None else prod
        thr = _rqthr if thr is None else thr

        def build():
            try:
                _rqext([RQV[RQI[nm]] for nm in prod], slot=slot)
                thr.append('ok')
                thr.append(time.time() - _T0)
            except Exception as error:
                thr.append('failed: %s' % (str(error).splitlines()[-1][:200] if str(error) else type(error).__name__))
        t = threading.Thread(target=build, daemon=True)
        t.start()
        print('PREP %s thread started at %.0fs' % (tag, time.time() - _T0), flush=True)
        return t

    def _rqcall(st, p, x, out):
        e2 = p.get('esc2')
        if e2 is None:
            e2 = st.get('rq_e2e')
            if e2 is None:
                e2 = st['rq_e2e'] = torch.empty(0, dtype=torch.int32, device=x.device)
        return p.get('mod', _rqmod[0]).rqrun(p['i'], p['lay'], x, out, p['esc'], e2, p['cnt'], p['KS'], p['tab'], 0, st['rq_e'], st['rq_sink'], 0)

    def _rqval(fn, w, m, n, gen, tol):
        K = w.shape[1]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
        exact = w[:n].t()
        if K not in _EYE:
            _EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
        eye = _EYE[K]
        for start in range(0, K, m):
            x = eye[start:start + m]
            if x.shape[0] < m:
                x = torch.cat((x, torch.zeros((m - x.shape[0], K), dtype=x.dtype, device=x.device)))
            if fn(x.contiguous(), out) != 0:
                return (False, 'launch error')
            got = out[:min(m, K - start)]
            want = exact[start:start + got.shape[0]] * 8.0
            if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
                return (False, 'one-hot mismatch at column %d' % start)
        for dist in (1.0, 30.0):
            x = torch.randn((m, K), generator=gen, device=w.device)
            if dist != 1.0:
                x[:, torch.randperm(K, generator=gen, device=w.device)[:K // 100]] *= dist
            x = x.to(torch.bfloat16)
            o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
            fn(x, o)
            ref = x.double() @ w[:n].double().t()
            err = float((o.double() - ref).norm() / ref.norm())
            row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
            if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
                return (False, 'random rel L2 %.2e row %.2e > %.0e' % (err, row, tol))
        return (True, 'ok %.1e' % err)

    def _rqbake(st, thr):
        st['rq'] = {}
        if time.time() - _T0 > PREPARE_BUDGET_S - 45:
            print('BAKE rq skipped-budget %.0fs' % (time.time() - _T0), flush=True)
            return
        thr.join(timeout=max(1.0, PREPARE_BUDGET_S - 45 - (time.time() - _T0)))
        if not _rqthr or _rqthr[0] != 'ok' or _rqmod[0] is None:
            print('BAKE rq build %s' % (_rqthr[0] if _rqthr else 'not finished'), flush=True)
            return
        print('PREP rq thread ready at %.0fs (bake starts at %.0fs)' % (_rqthr[1], time.time() - _T0), flush=True)
        names = [v[0] for v in [RQV[RQI[nm]] for nm in RQPROD]]
        dev = st['pooler_raw'].device
        st['rq_e'] = torch.empty(0, dtype=torch.int64, device=dev)
        st['rq_sink'] = torch.zeros(4, dtype=torch.int32, device=dev)
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(12828)
        for layer in RQLAYERS:
            if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                print('BAKE rq %s skipped-budget' % layer, flush=True)
                continue
            ms_ = tuple((m_ for m_ in (128, 256) if _NC(layer, m_)))
            if not ms_:
                continue
            w = st[layer + '_raw']
            n, K = w.shape
            xs, r6a = ({}, {})
            for m in ms_:
                xs[m] = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
                o6 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                r6a[m] = _time_us(lambda xx, oo: _r6(xx, layer, n, st), xs[m], o6, flush, sink)
            pk = _rqpack(w)
            if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
                print('BAKE rq %s pack not exact' % layer, flush=True)
                continue
            lay, tab, esc6 = pk
            st.setdefault('rq_pk', {})[layer] = pk
            KS = RQKS[layer]
            _bl = RQBAKE_L.get((layer, 128), RQBAKE[128]) + RQBAKE_L.get((layer, 256), RQBAKE[256])
            ESC = {}
            for _kk in sorted(set([KS] + [RQKSV.get(nm, KS) for nm in _bl])):
                ESC[_kk] = _rqesc(esc6, lay.shape[0], lay.shape[1], _kk, dev)[0]
            esc = ESC[KS]
            esc2, mx2 = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
            print('BAKE rq %s esc2 slots max=%d %s' % (layer, mx2, 'ok' if esc2 is not None else 'OVERFLOW'), flush=True)
            cnt = torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev)
            _time_us(lambda xx, oo: _r6(xx, layer, n, st), xs[128], torch.empty((128, n), dtype=torch.bfloat16, device=dev), flush, sink, it=7)
            keep = False
            for m in ms_:
                x = xs[m]
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                r6 = lambda xx, oo: _r6(xx, layer, n, st)
                r6med = _time_us(r6, x, out, flush, sink)
                print('BAKE %s m=%d r6 %.2f at %.0fs' % (layer, m, r6med, time.time() - _T0), flush=True)

                def _try(nm):
                    ksv = RQKSV.get(nm, KS)
                    if esc2 is None and RQI[nm] in RQCUR:
                        return None
                    p = {'i': names.index(nm), 'lay': lay, 'esc': ESC[ksv], 'esc2': esc2, 'cnt': cnt, 'KS': ksv, 'tab': tab, 'n': n}
                    fn = lambda xx, oo, p=p: _rqcall(st, p, xx, oo)
                    try:
                        r = fn(x, out)
                        torch.cuda.synchronize()
                        if r != 0:
                            print('BAKE %s m=%d rq:%s ERROR launch %d' % (layer, m, nm, r), flush=True)
                            return None
                        ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
                        torch.cuda.synchronize()
                        if int(cnt.abs().sum()):
                            cnt.zero_()
                            ok, msg = (False, 'counters not reset')
                        if not ok:
                            print('BAKE %s m=%d rq:%s INVALID %s' % (layer, m, nm, msg), flush=True)
                            return None
                    except Exception as error:
                        print('BAKE %s m=%d rq:%s ERROR %s' % (layer, m, nm, str(error).splitlines()[-1][:160]), flush=True)
                        return None
                    return (fn, p)
                names_m = RQBAKE_L.get((layer, m), RQBAKE[m])
                pv = names_m[0] if names_m else None
                refn, refp, refmed, reffn = ('r6', None, r6med, r6)
                cands, done = ([], set())
                if pv is not None:
                    done.add(pv)
                    got = _try(pv)
                    if got is not None:
                        fn, p = got
                        us = _time_us(fn, x, out, flush, sink, base=r6)
                        print('BAKE %s m=%d rq:%s %.2f (ratio %.4f vs r6 %.2f) at %.0fs' % (layer, m, pv, us, _LAST[0][0], r6med, time.time() - _T0), flush=True)
                        rn, rm, isp = _refsel('rq:' + pv, us, 'r6', r6med, RWIN128)
                        if isp:
                            refn, refp, refmed, reffn = (rn, p, rm, fn)
                        else:
                            cands.append(('rq:' + pv, p, _LAST[0][0]))
                for nm in names_m:
                    if nm in done:
                        continue
                    if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                        print('BAKE %s m=%d rq:%s skipped-budget %.0fs' % (layer, m, nm, time.time() - _T0), flush=True)
                        continue
                    got = _try(nm)
                    if got is None:
                        continue
                    fn, p = got
                    us = _time_us(fn, x, out, flush, sink, base=reffn)
                    print('BAKE %s m=%d rq:%s %.2f (ratio %.4f vs %s %.2f) at %.0fs' % (layer, m, nm, us, _LAST[0][0], refn, refmed, time.time() - _T0), flush=True)
                    cands.append(('rq:' + nm, p, _LAST[0][0]))
                best = _pickrule((refn, refp, refmed), cands, MARGIN_RQ128)
                if best[1] is not None:
                    st['rq'][layer, m] = best[1]
                    keep = True
                print('PICK %s m=%d %s %.2f (ref %s %.2f)' % (layer, m, best[0], best[2], refn, refmed), flush=True)
                _fo = RQPICK128.get((layer, m))
                if _fo is not None:
                    for _t, _p, _r in cands:
                        if _t == 'rq:' + _fo:
                            st['rq'][layer, m] = _p
                            print('PICK %s m=%d rq:%s (forced: cursor + short apply, resident -0.26/-0.13/-0.32 us, bake ratio %.4f)' % (layer, m, _fo, _r), flush=True)
                            break
            if not keep:
                del lay, esc, cnt
        torch.cuda.synchronize()
    RQS = True
    RQSBAKE = {('qkv_gate', 32): [('t32s6hzw', 7), ('t32s5hzw', 7), ('t32s6hzwE', 7), ('t32s5hzwE', 7), ('t32s6hze', 7), ('t32s5hze', 7)], ('qkv_gate', 16): [('t16s4hze', 7), ('t16s5hze', 7), ('t16s6hze', 7), ('h16s5hze2', 7), ('h16s5hze2', 6), ('h16s5hze2', 8), ('t16s4hzw', 7), ('t16s5hzw', 7), ('h16s5hzw2', 7)], ('o', 32): [('t32s6hzw', 2), ('t32s5hzw', 2), ('t32s6hze', 2), ('t32s5hze', 2), ('h32s5hze2', 1), ('h32s5hze2', 2)], ('o', 16): [('t16s5hze', 2), ('t16s6hze', 2), ('t16s5ze', 2), ('h16s5hze2', 2)], ('o', 128): [], ('pooler', 32): [('t32s6hzw', 4), ('t32s5hzw', 4), ('t32s6hzwE', 4), ('t32s5hzwE', 4), ('t32s6hze', 4), ('t32s5hze', 4)], ('pooler', 16): [('t16s5hze', 4), ('t16s4hze', 4), ('t16s6hze', 4), ('t16s7hze', 4), ('h16s5hze2', 3), ('h16s5hze2', 5)], ('unpooler', 32): [('t32s6hzw', 2), ('t32s5hzw', 2), ('t32s6hzwE', 2), ('t32s5hzwE', 2), ('t32s6hze', 2), ('t32s5hze', 2)], ('unpooler', 16): [('t16s5hze', 2), ('t16s4hze', 2), ('t16s6hze', 2), ('t16s7hze', 2), ('h16s5hze2', 1), ('h16s5hze2', 3)]}
    RQCAP = {('o', 32): 6, ('pooler', 32): 6, ('qkv_gate', 32): 6, ('unpooler', 32): 6}
    RQPROD2 = list(dict.fromkeys((nm for ky, ps in RQSBAKE.items() if _NC(*ky) for nm, _ in ps)))
    RQPROD = [nm for nm in RQPROD if not nm.startswith('n256') or _NCR('qkv_gate', (256,)) or _NCR('pooler', (256,)) or _NCR('unpooler', (256,))]
    globals()['_RQ_PROD_FINAL'] = list(RQPROD)  # BUNDLE: instance order after the prune
    _rqthr2 = []

    def _rqsbake(st, thr):
        if time.time() - _T0 > PREPARE_BUDGET_S - 30:
            print('BAKE rq32 skipped-budget %.0fs' % (time.time() - _T0), flush=True)
            return
        thr.join(timeout=max(1.0, PREPARE_BUDGET_S - 30 - (time.time() - _T0)))
        if not _rqthr2 or _rqthr2[0] != 'ok' or _rqmod2[0] is None:
            print('BAKE rq32 build %s' % (_rqthr2[0] if _rqthr2 else 'not finished'), flush=True)
            return
        print('PREP rq32 thread ready at %.0fs' % _rqthr2[1], flush=True)
        names = RQPROD2
        dev = st['pooler_raw'].device
        st.setdefault('rq_e', torch.empty(0, dtype=torch.int64, device=dev))
        st.setdefault('rq_sink', torch.zeros(4, dtype=torch.int32, device=dev))
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        sink = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(3216)
        print('PREP rq32 bake starts at %.0fs' % (time.time() - _T0), flush=True)
        for layer in RQLAYERS:
            if not _NCR(layer, (32, 16, 128)):
                continue
            if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                print('BAKE rq32 %s skipped-budget' % layer, flush=True)
                continue
            w = st[layer + '_raw']
            n, K = w.shape
            pk = st.get('rq_pk', {}).get(layer)
            if pk is None:
                pk = _rqpack(w)
                if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 65535):
                    print('BAKE rq32 %s pack not exact' % layer, flush=True)
                    continue
            lay, tab, esc6 = pk
            escs = {}
            cnt = torch.zeros(4 * lay.shape[0], dtype=torch.int32, device=dev)
            for m in (32, 16, 128):
                ps = RQSBAKE.get((layer, m), [])
                if not ps or not _NC(layer, m):
                    continue
                x = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                sp = st['sel'].get((layer, _bk(m)))
                rp0 = st['rq'].get((layer, m))
                if rp0 is not None:
                    inc, iname = (lambda xx, oo, rp0=rp0: _rqcall(st, rp0, xx, oo), 'rq128')
                elif sp is not None and sp[4] == n:
                    inc, iname = (lambda xx, oo, sp=sp: _gvcall(st, sp, xx, oo), 'sel')
                else:
                    inc, iname = (lambda xx, oo: _r6(xx, layer, n, st), 'r6')
                _time_us(inc, x, out, flush, sink, it=5)
                imed = _time_us(inc, x, out, flush, sink)
                print('BAKE %s m=%d %s %.2f at %.0fs' % (layer, m, iname, imed, time.time() - _T0), flush=True)

                def _try(nm, KS):
                    if KS not in escs:
                        escs[KS] = _rqesc(esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
                    p = {'i': names.index(nm), 'lay': lay, 'esc': escs[KS], 'cnt': cnt, 'KS': KS, 'tab': tab, 'n': n, 'mod': _rqmod2[0]}
                    if RQI[nm] in RQCUR:
                        if ('e2', KS) not in escs:
                            _a2, _mx = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
                            escs['e2', KS] = _a2
                            print('BAKE rq32 %s esc2 ks=%d slots max=%d %s' % (layer, KS, _mx, 'ok' if _a2 is not None else 'OVERFLOW'), flush=True)
                        if escs['e2', KS] is None:
                            print('BAKE %s m=%d rq:%s esc2 OVERFLOW' % (layer, m, nm, KS), flush=True)
                            return None
                        p['esc2'] = escs['e2', KS]
                    fn = lambda xx, oo, p=p: _rqcall(st, p, xx, oo)
                    tag = '%s-k%d' % (nm, KS)
                    if nm.endswith('2'):
                        e0 = st['rq_e']
                        if _rqmod2[0].rqrun(p['i'], e0, e0, e0, e0, e0, e0, 0, 0, 0, e0, e0, 4) < 2:
                            print('BAKE %s m=%d rq:%s SKIP occ<2' % (layer, m, tag), flush=True)
                            return None
                    try:
                        r = fn(x, out)
                        torch.cuda.synchronize()
                        if r != 0:
                            print('BAKE %s m=%d rq:%s ERROR launch %d' % (layer, m, tag, r), flush=True)
                            return None
                        ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
                        torch.cuda.synchronize()
                        if int(cnt.abs().sum()):
                            cnt.zero_()
                            ok, msg = (False, 'counters not reset')
                        if not ok:
                            print('BAKE %s m=%d rq:%s INVALID %s' % (layer, m, tag, msg), flush=True)
                            return None
                    except Exception as error:
                        print('BAKE %s m=%d rq:%s ERROR %s' % (layer, m, tag, str(error).splitlines()[-1][:160]), flush=True)
                        return None
                    return (fn, p, tag)
                _fo = RQPICK32.get((layer, m))
                _fmsg = 'NT=32 cursor, resident -0.70..-1.38 us'
                if _fo is None:
                    _fo = RQPICK16.get((layer, m))
                    _fmsg = 'NT=16 cursor, resident -0.66 us'
                if _fo is None:
                    _fo = RQPICK32B.get((layer, m))
                    _fmsg = 'resident -0.64 us, judge-proven pw58'
                if _fo is not None:
                    _fnm, _fks = _fo.rsplit('-k', 1)
                    got = _try(_fnm, int(_fks))
                    if got is not None:
                        fn, p, tag = got
                        us = _time_us(fn, x, out, flush, sink, base=inc)
                        st['rq'][layer, m] = p
                        print('PICK %s m=%d rq:%s (forced: %s, bake %.2f vs %s %.2f)' % (layer, m, tag, _fmsg, us, iname, imed), flush=True)
                        continue
                    print('BAKE %s m=%d rq:%s forced variant INVALID -> sweep' % (layer, m, _fo), flush=True)
                pv = PROVEN_RQ32.get((layer, m))
                refn, refp, refmed, reffn = (iname, None, imed, inc)
                cands, done = ([], set())
                if pv is not None:
                    for nm, KS in ps[:RQCAP.get((layer, m), 6)]:
                        if '%s-k%d' % (nm, KS) != pv:
                            continue
                        done.add(pv)
                        got = _try(nm, KS)
                        if got is not None:
                            fn, p, tag = got
                            us = _time_us(fn, x, out, flush, sink, base=inc)
                            print('BAKE %s m=%d rq:%s %.2f (ratio %.4f vs %s %.2f) at %.0fs' % (layer, m, tag, us, _LAST[0][0], iname, imed, time.time() - _T0), flush=True)
                            rn, rm, isp = _refsel('rq:' + tag, us, iname, imed, RWIN32)
                            if isp:
                                refn, refp, refmed, reffn = (rn, p, rm, fn)
                            else:
                                cands.append(('rq:' + tag, p, _LAST[0][0]))
                        break
                for nm, KS in ps[:RQCAP.get((layer, m), 6)]:
                    tag = '%s-k%d' % (nm, KS)
                    if tag in done:
                        continue
                    if time.time() - _T0 > PREPARE_BUDGET_S - 30:
                        print('BAKE %s m=%d rq:%s skipped-budget %.0fs' % (layer, m, tag, time.time() - _T0), flush=True)
                        continue
                    got = _try(nm, KS)
                    if got is None:
                        continue
                    fn, p, tag = got
                    us = _time_us(fn, x, out, flush, sink, base=reffn)
                    print('BAKE %s m=%d rq:%s %.2f (ratio %.4f vs %s %.2f) at %.0fs' % (layer, m, tag, us, _LAST[0][0], refn, refmed, time.time() - _T0), flush=True)
                    cands.append(('rq:' + tag, p, _LAST[0][0]))
                best = _pickrule((refn, refp, refmed), cands, MARGIN_RQ32)
                if best[1] is not None:
                    st['rq'][layer, m] = best[1]
                print('PICK %s m=%d %s %.2f (ref %s %.2f)' % (layer, m, best[0], best[2], refn, refmed), flush=True)
    return {'prepare': prepare, 'kernel_fn': kernel_fn, 'rqcall': _rqcall}

# _make_ag: attribution lines from the original factory, verbatim:
#   Pinned cuBLASLt plans for the large-m GEMMs, adapted from github.com/alygg77/okc-muse-spark-kernels
#   kernels/muse_bf16_proj.py (Apache-2.0): the _KLargeLt ctypes wrapper, the per-thread CUDA-context bind and the
#   pins (algo 66 tile / custom option / cluster per (layer, m)) come from there, which credits Matsvei (kernarc user
def _make_ag():
    import ctypes as C
    import threading
    import torch

    class _Ptr(C.c_void_p):

        def __deepcopy__(self, memo):
            return self
    P, I, SZ = (_Ptr, C.c_int, C.c_size_t)
    TLS = threading.local()
    CUDA = []

    def ctx_bind(x):
        if getattr(TLS, 'device', None) == x.device.index:
            return
        if not CUDA:
            cu = C.CDLL('libcuda.so.1')
            for name, args in (('cuCtxGetCurrent', [C.POINTER(C.c_void_p)]), ('cuDeviceGet', [C.POINTER(C.c_int), C.c_int]), ('cuDevicePrimaryCtxRetain', [C.POINTER(C.c_void_p), C.c_int]), ('cuCtxSetCurrent', [C.c_void_p])):
                fn = getattr(cu, name)
                fn.argtypes, fn.restype = (args, C.c_int)
            CUDA.append(cu)
        cu = CUDA[0]
        ctx = C.c_void_p()
        cu.cuCtxGetCurrent(C.byref(ctx))
        if not ctx.value:
            dev, primary = (C.c_int(), C.c_void_p())
            if cu.cuDeviceGet(C.byref(dev), x.device.index or 0) == 0 and cu.cuDevicePrimaryCtxRetain(C.byref(primary), dev) == 0:
                cu.cuCtxSetCurrent(primary)
        TLS.device = x.device.index

    class Algo(C.Structure):
        _fields_ = [('data', C.c_uint64 * 8)]

    class Heur(C.Structure):
        _fields_ = [('algo', Algo), ('workspaceSize', C.c_size_t), ('state', C.c_int), ('wavesCount', C.c_float), ('reserved', C.c_int * 4)]

    def load_lib():
        for name in ('libcublasLt.so.13', 'libcublasLt.so.12', 'libcublasLt.so'):
            try:
                return C.CDLL(name)
            except OSError:
                pass
        raise RuntimeError('no libcublasLt')

    class Lt:

        def __init__(self):
            self.lib = load_lib()
            sigs = {'cublasLtCreate': [C.POINTER(P)], 'cublasLtMatmulDescCreate': [C.POINTER(P), I, I], 'cublasLtMatmulDescSetAttribute': [P, I, P, SZ], 'cublasLtMatrixLayoutCreate': [C.POINTER(P), I, C.c_uint64, C.c_uint64, C.c_int64], 'cublasLtMatrixLayoutSetAttribute': [P, I, P, SZ], 'cublasLtMatmul': [P] * 12 + [C.POINTER(Algo), P, SZ, P], 'cublasLtMatmulAlgoInit': [P, I, I, I, I, I, I, I, C.POINTER(Algo)], 'cublasLtMatmulAlgoConfigSetAttribute': [C.POINTER(Algo), I, P, SZ], 'cublasLtMatmulAlgoCheck': [P, P, P, P, P, P, C.POINTER(Algo), C.POINTER(Heur)]}
            for name, argtypes in sigs.items():
                fn = getattr(self.lib, name)
                fn.argtypes, fn.restype = (argtypes, I)
            self.handle = P()
            self.call('cublasLtCreate', C.byref(self.handle))
            self.desc = {}
            for mode, transpose in (('tn', 1), ('nn', 0)):
                desc = P()
                self.call('cublasLtMatmulDescCreate', C.byref(desc), 68, 0)
                op = I(transpose)
                self.call('cublasLtMatmulDescSetAttribute', desc, 3, C.byref(op), C.sizeof(op))
                self.desc[mode] = desc
            self.workspace = torch.empty(0, device='cuda', dtype=torch.uint8)
            self.required_workspace = 0
            self.alpha, self.beta = (C.c_float(1), C.c_float(0))

        def __deepcopy__(self, memo):
            clone = self.__class__.__new__(self.__class__)
            clone.lib, clone.handle, clone.desc = (self.lib, self.handle, dict(self.desc))
            clone.workspace = self.workspace.clone()
            clone.required_workspace = self.required_workspace
            clone.alpha, clone.beta = (self.alpha, self.beta)
            return clone

        def call(self, name, *args):
            status = getattr(self.lib, name)(*args)
            if status:
                raise RuntimeError(f'{name} status {status}')

        def layouts(self, mode, m, n, k):
            specs = ((k, n, k, k * n), (k, m, k, 0), (n, m, n, n))
            if mode == 'nn':
                specs = ((n, k, n, n),) + specs[1:]
            elif mode == 'rownn':
                specs = ((m, k, k, 0), (k, n, n, 0), (m, n, n, 0))
            out = []
            for rows, cols, ld, stride in specs:
                desc = P()
                self.call('cublasLtMatrixLayoutCreate', C.byref(desc), 14, rows, cols, ld)
                if mode == 'rownn':
                    order = I(1)
                    self.call('cublasLtMatrixLayoutSetAttribute', desc, 1, C.byref(order), C.sizeof(order))
                count, offset = (I(1), C.c_int64(stride))
                self.call('cublasLtMatrixLayoutSetAttribute', desc, 5, C.byref(count), C.sizeof(count))
                self.call('cublasLtMatrixLayoutSetAttribute', desc, 6, C.byref(offset), C.sizeof(offset))
                out.append(desc)
            return out

        def plan(self, mode, m, n, k, cfg):
            layouts = self.layouts(mode, m, n, k)
            algo = Algo()
            self.call('cublasLtMatmulAlgoInit', self.handle, 68, 0, 14, 14, 14, 14, 66, C.byref(algo))
            for name, attr, ctype in (('tile', 1, C.c_uint32), ('splitk', 2, C.c_int32), ('red', 3, C.c_uint32), ('swz', 4, C.c_uint32), ('custom', 5, C.c_uint32), ('stages', 6, C.c_uint32), ('cluster', 8, C.c_uint16)):
                value = ctype(cfg[name])
                status = self.lib.cublasLtMatmulAlgoConfigSetAttribute(C.byref(algo), attr, C.byref(value), C.sizeof(value))
                if status:
                    raise RuntimeError(f'ag config {name} status {status}')
            result = Heur()
            status = self.lib.cublasLtMatmulAlgoCheck(self.handle, self.desc['nn' if mode == 'rownn' else mode], *layouts, layouts[2], C.byref(algo), C.byref(result))
            if status:
                raise RuntimeError(f'ag AlgoCheck status {status}')
            self.required_workspace = max(self.required_workspace, int(result.workspaceSize))
            return (mode, layouts, algo)

        def run(self, x, weight, n, plan):
            ctx_bind(x)
            mode, (a, b, c), algo = plan
            out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
            ap = P(x.data_ptr() if mode == 'rownn' else weight.data_ptr())
            bp = P(weight.data_ptr() if mode == 'rownn' else x.data_ptr())
            self.call('cublasLtMatmul', self.handle, self.desc['nn' if mode == 'rownn' else mode], C.byref(self.alpha), ap, a, bp, b, C.byref(self.beta), P(out.data_ptr()), c, P(out.data_ptr()), c, C.byref(algo), P(self.workspace.data_ptr()), self.workspace.numel(), P(torch.cuda.current_stream().cuda_stream))
            return out

    def cfg_of(tile, custom, cluster):
        return {'tile': tile, 'stages': 35, 'splitk': 1, 'red': 0, 'swz': 0, 'custom': custom, 'cluster': cluster}
    PINS = {('qkv_gate', 256): ('tn', 124, 0, 2), ('pooler', 256): ('rownn', 18, 0, 2), ('o', 256): ('tn', 20, 6, 2), ('unpooler', 256): ('rownn', 20, 4, 2), ('pooler', 128): ('nn', 15, 4, 2)}
    TRANSPOSED = {('unpooler', 256), ('pooler', 256), ('pooler', 128)}

    def prepare(weights):
        lt = Lt()
        st = {'lt': lt, 'plans': {}, 'w': {}}
        wt = {}
        for key, (mode, tile, custom, cluster) in PINS.items():
            layer, m = key
            w = weights[layer]
            n, k = w.shape
            try:
                plan = lt.plan(mode, m, n, k, cfg_of(tile, custom, cluster))
                if key in TRANSPOSED:
                    if layer not in wt:
                        wt[layer] = w.t().contiguous()
                    weight = wt[layer]
                else:
                    weight = w
                lt.workspace = torch.empty(max(lt.required_workspace, lt.workspace.numel()), device='cuda', dtype=torch.uint8)
                g = torch.Generator(device=w.device).manual_seed(7 + m)
                x = torch.randn((m, k), generator=g, device=w.device).to(torch.bfloat16)
                got = lt.run(x, weight, n, plan)
                torch.cuda.synchronize()
                ref = x.float() @ w.float().T
                if bool(torch.isfinite(got).all()) and float((got.float() - ref).norm() / ref.norm()) < 0.01:
                    st['plans'][key] = plan
                    st['w'][key] = weight
                else:
                    print(f'AG pin {key} failed the self-test', flush=True)
            except Exception as error:
                print(f'AG pin {key} unavailable: {str(error)[:120]}', flush=True)
        return st

    def kernel_fn(data, state):
        x = data['x']
        key = (data['config']['layer'], x.shape[0])
        return state['lt'].run(x, state['w'][key], data['config']['n'], state['plans'][key])
    DIMS = {'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192), 'unpooler': (8192, 4096)}

    def extra_plan(st, layer, m):
        key = (layer, m)
        if key in st['plans']:
            return True
        if (layer, 256) not in st['plans'] or (layer, 256) not in PINS or layer not in DIMS:
            return False
        mode, tile, custom, cluster = PINS[layer, 256]
        n, k = DIMS[layer]
        try:
            lt = st['lt']
            plan = lt.plan(mode, m, n, k, cfg_of(tile, custom, cluster))
            if lt.required_workspace > lt.workspace.numel():
                lt.workspace = torch.empty(lt.required_workspace, device='cuda', dtype=torch.uint8)
        except Exception:
            return False
        st['plans'][key] = plan
        st['w'][key] = st['w'][layer, 256]
        return True
    return {'prepare': prepare, 'kernel_fn': kernel_fn, 'has': lambda state, key: key in state['plans'], 'extra_plan': extra_plan}

# _make_vjeux: attribution lines from the original factory, verbatim:
#   Based on github.com/vjeux/okc-2026 muse_bf16_proj.py (Apache-2.0). Copied for the OKC starting point.
def _make_vjeux():
    import importlib.util
    import os
    import sys
    import threading
    from typing import TypedDict
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load_inline
    _SK2_DELAY = int(os.environ.get('SK2_DELAY_ESC', '0'))
    EXPONENT_WINDOW = 8
    EXPONENT_VALUES = 128
    MAX_ESCAPE_DENOMINATOR = 200
    BASE4_REPLICATE = 16843009
    TMA_MIN_STAGES = 2
    TMA_MAX_STAGES = 8
    SM90_SMEM_BUDGET_BYTES = 112 * 1024
    SM80_SMEM_BUDGET_BYTES = 40 * 1024
    SK2_MIN_STAGES = 2
    SK2_MAX_STAGES = 16
    SELFTEST_SEED = 1234
    AUTOTUNE_SEED = 4321
    AUTOTUNE_REPS = 24
    L2_FLUSH_ROWS = 65536
    SK2_DEFAULT_RING_CAP_KB = 200
    SK2_RING_SMEM_BUDGET_BYTES = 232448

    class Weights(TypedDict):
        qkv_gate: torch.Tensor
        o: torch.Tensor
        pooler: torch.Tensor
        unpooler: torch.Tensor
        router: torch.Tensor

    class Config(TypedDict):
        m: int
        n: int
        k: int
        layer: str

    class Inputs(TypedDict):
        x: torch.Tensor
        config: Config
    CUDA_SRC = '\n#include <ATen/core/Tensor.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n\n__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                         uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));\n  return d;\n}\n\n__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {\n  // c ? b : a, bitwise\n  uint32_t d;\n  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));\n  return d;\n}\n\n// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw\n// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).\n// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).\n__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {\n  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;\n  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;\n  r[0] = prmt(lw0, ha, 0x5140);\n  r[1] = prmt(lw0, ha, 0x7362);\n  r[2] = prmt(lw1, hb, 0x5140);\n  r[3] = prmt(lw1, hb, 0x7362);\n}\n\ntemplate <typename T> __device__ __forceinline__ T cvt_out(float v);\ntemplate <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }\ntemplate <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }\n\n// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.\n// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low\n//   bytes of the lane\'s 32 weights of 4 k-steps, part 2 = their 32 codes.\n// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).\n// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).\n// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).\n// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).\n@@MBAR@@\n@@BODY@@\n'
    MBAR_HELPERS = '\n// ------------------------------------------------------------------ mbarrier / bulk copy helpers\n__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {\n  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");\n}\n__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {\n  uint32_t ok;\n  asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  return ok != 0;\n}\n__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {\n  while (!mbar_test(bar, parity)) {}\n}\n// escape correction from the stored original BF16 weight t: its 12-bit decode keeps the sign and low byte and clamps the\n// exponent into [base, base + 7]; the exact difference (asserted in prepare) is formed here in FP32\n__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling\n__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {\n  uint32_t ok = 0;\n  do {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");\n  } while (!ok);\n}\n__device__ __forceinline__ void mbar_arrive(uint32_t bar) {\n  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.shared.b64 st, [%0];\\n}\\n" :: "r"(bar) : "memory");\n}\n__device__ __forceinline__ void named_bar(int id, int n) {\n  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");\n}\n__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {\n  asm volatile("{\\n .reg .b64 st;\\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\\n}\\n" :: "r"(bar), "r"(bytes) : "memory");\n}\n// L2 policies (v132: used by the 2-D TMA boxes of the m >= 33 routes only - gq/gqx/gemm90/wide): weights evict_first,\n// x evict_last\n__device__ __forceinline__ uint64_t l2_pol_ef() {\n  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;\n}\n__device__ __forceinline__ uint64_t l2_pol_el() {\n  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;\n}\n__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"\n               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\n// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)\n__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {\n  uint32_t ok = 0;\n  do {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\\n"\n                 " selp.u32 %0, 1, 0, p;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");\n  } while (!ok);\n}\n\n'
    WG_HELPERS = '\n// ---------------------------------------------------------------- wgmma helpers (sm_90a)\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }\ntemplate <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }\n__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n\n\n// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)\n__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {\n  uint64_t d = 0;\n  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);\n  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)\n  d |= (uint64_t)(1024 >> 4) << 32;       // SBO\n  d |= (uint64_t)1 << 62;                 // 128B swizzle\n  return d;\n}\n\n\n'

    def wgmma_rs_defs(bns):
        out = []
        for bn in bns:
            nacc = bn // 2
            regs = ', '.join((f'%{i}' for i in range(nacc)))
            a0 = nacc
            cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
            pi = a0 + 5
            out.append(f'\n    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\n    wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n      asm volatile("{{\\n"\n          ".reg .pred p;\\n"\n          "setp.ne.b32 p, %{pi}, 0;\\n"\n          "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n          "{{{regs}}}, {{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n"\n          "}}\\n"\n          : {cons}\n          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));\n    }}')
        return '\n'.join(out)
    TMA_SRC = '\n// Weights: per-warp contiguous layout, uncompressed [nrg][S][32][16B], compressed [nrg][S/4][3][32][16B].\n// One stage = KS k-steps (uncompressed) or KS/4 units (compressed) for every consumer warp.\n// Warps 0..NW-1 consume, warp NW produces (one elected lane issues bulk copies on sm_90;\ntemplate <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>\n__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)\nskinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,\n                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,\n                  const int2* __restrict__ ptab, int pmax, uint32_t base4,\n                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {\n  constexpr int NW = RG * WS;\n  constexpr int NC = NW * 32;                       // consumer threads\n  constexpr int TOK = MT * 8;\n  constexpr int TOKP = TOK + 1;  // padded red row (bank-conflict-free epilogue reads)\n  // bytes per warp per stage (HL: router hi and lo tiles of the same k-step back to back)\n  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);\n  constexpr int SLOT = NW * CHUNK;\n  extern __shared__ __align__(128) unsigned char smem_raw[];\n  // layout: [bars: full NSTAGE, empty NSTAGE, xbar XP (pad 256)] [ring NSTAGE*SLOT] [x rows M*XS*2 + zero row] [red]\n  constexpr int XP = 4;\n  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;\n  const uint32_t ring = sb + 256;\n  const int Kc = Kp / splits;\n  const int XS = Kc + 8;\n  // WGM: x as 128B-swizzled K-major tiles [Kc/64][TOK rows][128 B] (wgmma B operand), 1024-aligned\n  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)\n                           : (size_t)256 + NSTAGE * SLOT;   // WGM: absolute shared address 1024-aligned\n  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);\n  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);\n  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);\n  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));\n\n  const int lane = threadIdx.x & 31;\n  const int warp = threadIdx.x >> 5;\n  const int rb = blockIdx.x;\n  const int sp = blockIdx.y;\n  const int k0 = sp * Kc;\n  const int S = Kp >> 4;\n  const int NS = Kc / (16 * WS);       // k-steps per consumer warp\n  const int nst = NS / KS;              // stages\n  // WS == 1: stream is [rb][stage over all K][warp][chunk] (shared with the wide kernel); else [cta][stage][warp][chunk]\n  const char* wsrc = reinterpret_cast<const char*>(Wp) +\n      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;\n\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < NSTAGE; ++i) {\n      mbar_init(full0 + 8 * i, 1);\n      mbar_init(empty0 + 8 * i, NW);\n    }\n    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    // first stages go out right away (no wait for the CTA barrier)\n    for (int st = 0; st < NSTAGE && st < nst; ++st) {\n      mbar_expect_tx(full0 + 8 * st, SLOT);\n      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);\n    }\n  }\n  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;  // zero row\n  __syncthreads();\n\n  if (warp == NW) {\n    // ---------------- producer: this CTA\'s weight stream is contiguous\n    const int st0 = NSTAGE < nst ? NSTAGE : nst;   // already issued by thread 0\n    for (int st = st0; st < nst; ++st) {\n      const int slot = st % NSTAGE;\n      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);\n      const uint32_t dst = ring + slot * SLOT;\n      const char* src = wsrc + (size_t)st * SLOT;\n      if (lane == 0) {\n        mbar_expect_tx(full0 + 8 * slot, SLOT);\n        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);\n      }\n    }\n    return;\n  }\n\n  // ---------------- consumers\n  const int rg = rb * RG + warp % RG;   // warps of a warpgroup: 4 consecutive row groups, same k range\n  const int wsub = warp / RG;\n  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));\n  if (COMP && dg < 2) {\n    // this CTA\'s exact-correction entries -> smem (tracked by x part 0\'s mbarrier below)\n    const int cta = blockIdx.y * gridDim.x + blockIdx.x;\n    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);\n    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);\n    for (int i = threadIdx.x; i < pmax / 2; i += NC)\n      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");\n  }\n  // x chunk in XP parts, each completion tracked by its own mbarrier (no CTA-wide wait)\n  if (dg < 2) {\n    const int kx0 = k0 % Kx;\n    const int pch = Kc / 8 / XP;  // 16-byte chunks per token row per part\n    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);\n    for (int p = 0; p < XP; ++p) {\n      if constexpr (WGM) {\n        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {\n          int t = idx / pch, c = p * pch + (idx - t * pch);   // c: 16-byte chunk index along k\n          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));\n          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");\n        }\n      } else {\n        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {\n          int t = idx / pch, c = p * pch + (idx - t * pch);\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::\n                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");\n        }\n      }\n      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");\n    }\n  }\n  int xp_ready = -1;\n  const int kpart = Kc / XP;  // k per part\n\n  float acc[MT][4];\n#pragma unroll\n  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;\n  float wacc[WGM ? TOK / 2 : 1];\n#pragma unroll\n  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;\n  uint32_t afrag[2][4];\n\n  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);\n  const int lrow = lane & 7, lmat = lane >> 3;\n  const int kw0 = wsub * NS * 16;\n  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);\n  uint32_t xs_row[MT];\n  uint32_t xs_adv[MT];\n#pragma unroll\n  for (int j = 0; j < MT; ++j) {\n    const int t = j * 8 + lrow;\n    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;\n    xs_adv[j] = t < M ? 32u : 0u;   // bytes per k-step pair... per k-step: 32 B\n  }\n\n  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n    {\n      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;  // x part holding this stage\'s last k\n      if (need > xp_ready && dg < 2) {\n        mbar_wait(xbar0 + 8 * need, 0);\n        xp_ready = need;\n        if constexpr (WGM) fence_async_smem();   // cp.async (generic proxy) writes -> wgmma (async proxy) reads\n      }\n    }\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    // pull this warp\'s stage data into registers, then hand the slot back to the producer at once\n    constexpr int NL = CHUNK / 512;  // 16-byte loads per lane per stage\n    uint4 wr[NL];\n    {\n      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;\n#pragma unroll\n      for (int q = 0; q < NL; ++q)\n        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n    if constexpr (!COMP && HL) {\n#pragma unroll\n      for (int j2 = 0; j2 < KS; j2 += 2) {\n        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];\n        const int s = st * KS + j2;\n        uint32_t b[MT][4];\n#pragma unroll\n        for (int j = 0; j < MT; ++j)\n          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);\n#pragma unroll\n        for (int j = 0; j < MT; ++j) {\n          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);\n          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);\n          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);\n          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);\n        }\n      }\n    } else if constexpr (!COMP) {\n#pragma unroll\n      for (int j2 = 0; j2 < KS; j2 += 2) {\n        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];\n        const int s = st * KS + j2;\n        uint32_t b[MT][4];\n#pragma unroll\n        for (int j = 0; j < MT; ++j)\n          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);\n#pragma unroll\n        for (int j = 0; j < MT; ++j) {\n          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);\n          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);\n        }\n      }\n    } else if constexpr (WGM) {\n#pragma unroll\n      for (int u = 0; u < KS / 4; ++u) {\n        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];\n        const int kl = kw0 + (st * KS + u * 4) * 16;   // local k of this unit\'s first k-step (multiple of 64)\n        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);\n#pragma unroll\n        for (int j = 0; j < 4; ++j) {\n          uint32_t* af = afrag[j & 1];\n          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),\n                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),\n                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);\n#pragma unroll\n          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");\n          wg_fence();\n          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));\n          wg_commit();\n          wg_wait<1>();   // the wgmma that used afrag[(j+1)&1] is done -> it can be overwritten next step\n#pragma unroll\n          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");\n        }\n      }\n    } else {\n#pragma unroll\n      for (int u = 0; u < KS / 4; ++u) {\n        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];\n        uint32_t a[16];\n        decode8(L0.x, L0.y, C.x, base4, a + 0);\n        decode8(L0.z, L0.w, C.y, base4, a + 4);\n        decode8(L1.x, L1.y, C.z, base4, a + 8);\n        decode8(L1.z, L1.w, C.w, base4, a + 12);\n        const int s = st * KS + u * 4;\n#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n          uint32_t b[MT][4];\n#pragma unroll\n          for (int j = 0; j < MT; ++j)\n            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);\n#pragma unroll\n          for (int j = 0; j < MT; ++j) {\n            const uint32_t* a0 = a + 8 * h;\n            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);\n            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);\n          }\n        }\n      }\n    }\n  }\n  if constexpr (WGM) {\n    wg_wait<0>();\n#pragma unroll\n    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");\n  }\n\n  if constexpr (WGM) {\n#pragma unroll\n    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }\n  }\n  // per-warp partials -> shared memory: red[w][row16][TOK]\n  {\n    const int g = lane >> 2, t = lane & 3;\n    float* r = red + warp * 16 * TOKP;\n#pragma unroll\n    for (int j = 0; j < MT; ++j) {\n      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];\n      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];\n      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];\n      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];\n    }\n  }\n  if constexpr (COMP) {\n    // all x parts and the patch table are in smem; apply exact corrections in parallel (smem atomics)\n    mbar_wait(xbar0 + 8 * (XP - 1), 0);\n    named_bar(1, NC);\n    const int cnt = ptab_s[0].x;\n    for (int p = 1 + warp; p <= cnt; p += NW) {\n      const int2 e = ptab_s[p];\n      const int rl = e.x >> 16, kl = e.x & 0xFFFF;\n      const float d = __int_as_float(e.y);\n      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;   // warp (wsub 0, row group rl/16)\n      for (int t = lane; t < M; t += 32) {\n        float xv;\n        if constexpr (WGM) {   // swizzled K-major tiles [Kc/64][TOK][128 B]\n          const int c = kl >> 3;\n          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(\n              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));\n        } else {\n          xv = __bfloat162float(xs[t * XS + kl]);\n        }\n        atomicAdd(r + t, xv * d);\n      }\n    }\n  }\n  named_bar(1, NC);\n  const int rows = RG * 16;\n  const int row0 = rb * rows;\n  if (splits == 1) {\n    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {\n      int t = idx / rows, rr = idx - t * rows;\n      int grp = rr >> 4, r16 = rr & 15;\n      float v = 0.f;\n#pragma unroll\n      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];\n      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);\n    }\n    return;\n  }\n  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {\n    int t = idx / rows, rr = idx - t * rows;\n    int grp = rr >> 4, r16 = rr & 15;\n    float v = 0.f;\n#pragma unroll\n    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];\n    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);\n  }\n  __threadfence();\n  named_bar(1, NC);\n  // dist: all `splits` CTAs of this row block are co-resident (grid fits the GPU at once): monotonic-counter\n  // barrier, then each reduces its own slice of the row block.  Otherwise the last-arriving CTA reduces all.\n  // Counters only ever increase (both modes), so the modes can share them.\n  __shared__ int s_last;\n  if (threadIdx.x == 0) {\n    const int old = atomicAdd(counters + rb, 1);\n    s_last = (old % splits) == splits - 1;\n    if (dist) {\n      const int target = (old / splits + 1) * splits;\n      while (*((volatile int*)(counters + rb)) - target < 0) __nanosleep(20);\n    }\n  }\n  named_bar(1, NC);\n  if (dist || s_last) {\n  __threadfence();\n  {\n    const int r4n = rows / 4;\n    const int nch = M * r4n;\n    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;\n    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;\n    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {\n      float4 acc4[2];\n      int tt[2], rr[2];\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        const int c = c0 + u * NC;\n        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;\n        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);\n      }\n      for (int q = 0; q < splits; q += 4) {\n        float4 v[2][4];\n#pragma unroll\n        for (int u = 0; u < 2; ++u)\n#pragma unroll\n          for (int qq = 0; qq < 4; ++qq) {\n            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);\n            if (c0 + u * NC < c_hi && q + qq < splits)\n              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));\n          }\n#pragma unroll\n        for (int u = 0; u < 2; ++u)\n#pragma unroll\n          for (int qq = 0; qq < 4; ++qq) {\n            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;\n          }\n      }\n#pragma unroll\n      for (int u = 0; u < 2; ++u) {\n        if (c0 + u * NC < c_hi) {\n          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];\n          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);\n          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);\n        }\n      }\n    }\n  }\n  }  // dist || s_last\n}\n\ntemplate <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>\nstatic void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,\n                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,\n                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {\n  constexpr int NW = RG * WS;\n  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);\n  int Kc = Kp / splits;\n  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);\n  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;\n  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    int dev = 0, optin = 0;\n    cudaGetDevice(&dev);\n    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n    attr_done = true;\n  }\n  dim3 grid(N / (RG * 16), splits);\n  int dev = 0, nsm = 0, per_sm = 0;\n  cudaGetDevice(&dev);\n  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);\n  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);\n  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;\n  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const uint4*>(Wp.data_ptr()),\n      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),\n      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,\n      M, N, Kp, Kx, splits, nrg, dist, dg);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,\n                at::Tensor ptab, int64_t pmax, int64_t base4,\n                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,\n                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {\n  bool out_f32 = out.scalar_type() == at::kFloat;\n  @@TMA_DISPATCH@@\n  TORCH_CHECK(false, "skinny_tma: no config");\n}\n'
    MAP_SRC = '\n#include <cudaTypedefs.h>\n#include <cstring>\n__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");\n}\n__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());\n}\n__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());\n}\n__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");\n}\nstatic PFN_cuTensorMapEncodeTiled_v12000 get_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    cudaDriverEntryPointQueryResult q;\n    void* p = nullptr;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);\n    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);\n  }\n  return fn;\n}\n\n// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]\nstatic CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {\n  CUtensorMap mp;\n  cuuint64_t dims[3] = {64, m, k / 64};\n  cuuint64_t strides[2] = {k * 2, 128};\n  cuuint32_t box[3] = {64, box_rows, units};\n  cuuint32_t estr[3] = {1, 1, 1};\n  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,\n                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);\n  return mp;\n}\n\nstatic CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {\n  CUtensorMap m;\n  cuuint64_t dims[2] = {cols, rows};\n  cuuint64_t strides[1] = {cols * 2};\n  cuuint32_t box[2] = {64, box_rows};\n  cuuint32_t estr[2] = {1, 1};\n  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,\n                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n  return m;\n}\n\n'
    GEMM_SRC = '\n\n@@WGMMA_SS_DEFS@@\n\ntemplate <int NWG, int BN, int STAGES, bool AS, typename OutT>\n__global__ void __launch_bounds__(NWG * 128 + 128, 1)\ngemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,\n              const uint8_t* __restrict__ Wst,\n              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,\n              int M, int N, int Kp, int Kx, int splits) {\n  constexpr int BM = NWG * 64;\n  constexpr int A_BYTES = BM * 128;       // BM rows x 64 bf16\n  constexpr int B_BYTES = BN * 128;       // BN rows x 64 bf16\n  constexpr int ST_BYTES = A_BYTES + B_BYTES;\n  constexpr int NACC = BN / 2;\n  constexpr int NT = NWG * 128;           // consumer threads\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t bars = sbase + STAGES * ST_BYTES;          // full[STAGES], empty[STAGES]\n  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;\n\n  const int tid = threadIdx.x;\n  const int warp = tid >> 5, lane = tid & 31;\n  const int rb = blockIdx.x, sp = blockIdx.y;\n  const int nkb_all = Kp >> 6;\n  const int kb0 = (int)(((long long)sp * nkb_all) / splits);\n  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);\n  const int nkb = kb1 - kb0;\n\n  if (tid == 0) {\n    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));\n  }\n  __syncthreads();\n\n  if (warp >= NWG * 4) {\n    // ---------------- producer warp (one lane)\n    if (warp == NWG * 4 && lane == 0) {\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");\n      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");\n      for (int i = 0; i < nkb; ++i) {\n        const int slot = i % STAGES;\n        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);\n        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);\n        const int kg = (kb0 + i) * 64;\n          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);\n        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);\n      }\n    }\n    return;\n  }\n\n  // ---------------- consumers\n  const int wg = warp >> 2;\n  float acc[NACC];\n#pragma unroll\n  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;\n\n  for (int i = 0; i < nkb; ++i) {\n    const int slot = i % STAGES;\n    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);\n    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);\n    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j)\n      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));\n    wg_commit();\n    // release the previous stage once its wgmmas are done (keep one group in flight)\n    wg_wait<1>();\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  const int g = lane >> 2, t4 = lane & 3;\n  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;\n  if (splits == 1) {\n#pragma unroll\n    for (int j = 0; j < BN / 8; ++j) {\n      const int t0 = 8 * j + 2 * t4;\n      if (t0 < M) {\n        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);\n        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);\n      }\n      if (t0 + 1 < M) {\n        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);\n        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);\n      }\n    }\n    return;\n  }\n  {\n    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;\n#pragma unroll\n    for (int j = 0; j < NACC / 4; ++j)\n      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));\n  }\n  __threadfence();\n  named_bar(1, NT);\n  if (tid == 0) {\n    int old = atomicAdd(counters + rb, 1);\n    int target = (old / splits + 1) * splits;\n    while (true) {\n      int v = *((volatile int*)(counters + rb));\n      if (v - target >= 0) break;\n      __nanosleep(32);\n    }\n  }\n  named_bar(1, NT);\n  __threadfence();\n  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);\n  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);\n  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;\n  for (int j = j0; j < j1; ++j) {\n    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);\n    int q = 0;\n    for (; q + 4 <= splits; q += 4) {\n      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);\n      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);\n      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);\n      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);\n      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;\n      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;\n    }\n    for (; q < splits; ++q) {\n      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);\n      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;\n    }\n    const int t0 = 8 * j + 2 * t4;\n    if (t0 < M) {\n      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);\n      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);\n    }\n    if (t0 + 1 < M) {\n      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);\n      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);\n    }\n  }\n}\n\ntemplate <int NWG, int BN, int STAGES, bool AS, typename OutT>\nstatic void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,\n                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {\n  constexpr int BM = NWG * 64;\n  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;\n  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    attr_done = true;\n  }\n  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);\n  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);\n  dim3 grid(N / BM, splits);\n  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(\n      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),\n      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),\n      M, N, Kp, Kx, splits);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,\n            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {\n  bool out_f32 = out.scalar_type() == at::kFloat;\n  @@GEMM_DISPATCH@@\n  TORCH_CHECK(false, "gemm90: no config");\n}\n'
    SK2_SRC = '\n\n#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))\n#define SK2_DIAG 0\n// ============================================================================ sk2 (m <= 32): swapped operands\n// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),\n// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole\n// K: no cross-CTA reduction.  Warps split the CTA\'s rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).\n// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA\'s weights.\ntemplate <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,\n          bool PK>\n__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)\nsk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,\n           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,\n           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,\n           unsigned long long* __restrict__ dbg) {\n  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds\n  constexpr int NW = NWR * WSK;\n  constexpr int NC = NW * 32;\n  constexpr int R = NWR * NT * 8;\n  constexpr int UPS = WSK * UPW;\n  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);\n  constexpr int WBY = NW * UPW * NT * TU;\n  constexpr int XT = TOKR * 128;\n  constexpr int XBY = UPS * XT;\n  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out\n  constexpr int TOKS = 16 * MT;\n  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores\n  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * SST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;\n  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages\n  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");\n  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);\n  constexpr int CSZ = (TOKS * CP + 3) & ~3;\n  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums\n  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes\n  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)\n  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)\n  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M\n  // read zrow); else the full TOKR-row tile with compile-time addressing\n  const int Mb = PK ? M : TOKR;\n  const uint32_t XU = (uint32_t)Mb * 128u;\n  const uint32_t XBYr = UPS * XU;\n  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed\n\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0\n  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n  const int tst = K / (UPS * 64);                      // stages over all of K\n  const int gs0 = (crank * tst) / CL;                  // this CTA\'s first stage (uneven split for CL = 3)\n  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count\n  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)\n  const uint8_t* wsrc = Ws + (size_t)cta * WBY;\n  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;\n\n  if (tid == 0) {\n    // stage 0 first of all (the first bytes\' latency is the ramp of the whole kernel): the weight copy needs only\n    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster\n    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier\n    // is initialized and fenced before the first copy.\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");\n    mbar_init(full0, 1);\n    if constexpr (CL > 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n      mbar_init(pbar, 1);\n      mbar_init(cbar, 32 * NESC);\n      mbar_init(qbar, 1);\n      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);\n    bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);\n    if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);\n    if (COMP) {   // this CTA\'s escape table\n      if constexpr (CL == 1) {\n        mbar_init(pbar, 1);\n        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n      }\n      mbar_expect_tx(pbar, pmax * 8);\n      bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);\n    }\n    if constexpr (CL == 1) {\n      mbar_init(empty0, NW + (COMP ? NESC : 0));\n      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }\n      if (!COMP) mbar_init(pbar, 1);\n      mbar_init(cbar, 32 * NESC);\n      mbar_init(qbar, 1);\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n  }\n  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;\n  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0\'s qbar initialized before\n  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores\n  __syncthreads();\n  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above\n\n  if (warp == NW) {\n    // producer warp: lane 0 refills the ring\n    if (lane == 0) {\n      for (int st = 1; st < nst; ++st) {\n        const int slot = st % NSTAGE;\n        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);\n        const uint32_t s0 = sbase + slot * SST;\n        mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);\n        bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n        if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n  if (warp >= NW + 1) {\n    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the\n    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,\n    // so corr[t][row] accumulates with no atomics; each warp has its own copy\n    const int ew = warp - (NW + 1);\n    if (COMP) {\n      float* cr = corr + ew * CSZ;\n      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;\n      mbar_wait_sleep(pbar, 0);\n      const int cnt = ptab_s[0].x;\n      constexpr int KST = UPS * 64;\n      const uint32_t bq = base4 & 0xFFu;\n      int pe = 1;\n      for (int st = 0; st < nst; ++st) {\n        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;\n        const int slot = st % NSTAGE;\n        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY\n        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot\n        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a\n        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).\n        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);\n        if ((st % NESC) != ew) {   // another warp\'s stage: skip its escapes, hand the slot back\n          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;\n          __syncwarp();\n          if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n          continue;\n        }\n        const unsigned char* xs = gbase + slot * SST;\n        while (pe <= cnt) {\n          const int2 e = ptab_s[pe];\n          const int kk = e.x & 0xFFFF;\n          if (kk >= kend) break;\n          if (lane < M && kk >= kbeg) {\n            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;\n            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(\n                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);\n            cr[lane * CP + (e.x >> 16)] += esc_delta((uint32_t)e.y, bq) * __bfloat162float(v);\n          }\n          ++pe;\n        }\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n    }\n    mbar_arrive(cbar);\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n\n  // ---------------- consumers\n  const int wr = warp / WSK, wk = warp % WSK;\n  const int g = lane >> 2, t4 = lane & 3;\n  const int q = lane >> 3;\n  const int chi = q >> 1;\n  int trow[MT];\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);\n  float acc[NACC][MT][NT][4];\n#pragma unroll\n  for (int c = 0; c < NACC; ++c)\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;\n\n  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n    const uint32_t s0 = sbase + slot * SST;\n#pragma unroll\n    for (int uu = 0; uu < UPW; ++uu) {\n      const int ui = wk * UPW + uu;\n      const uint32_t xt = s0 + ui * XU;\n      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;\n      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)\n      uint4 lw[NT];\n      uint2 cw[NT];\n      uint32_t b[NT][8];\n      uint32_t bl[HL ? NT : 1][8];\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if constexpr (COMP) {\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));\n          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));\n        } else {\n          const uint32_t a0 = wb + nt * TU + lane * 32;\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));\n          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));\n          if constexpr (HL) {\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));\n            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));\n          }\n        }\n      }\n      uint32_t a[4][MT][4];\n      if (dgv & 16) {\n      } else {\n#pragma unroll\n        for (int j = 0; j < 4; ++j)\n#pragma unroll\n          for (int mt = 0; mt < MT; ++mt)\n            ldsm_x4((PK && trow[mt] >= M) ? zrow\n                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),\n                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);\n      }\n      // the stage\'s shared memory is in registers now: hand the slot back before decoding and multiplying\n      if (UPW == 1 && uu == 0) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n      }\n      // 2) decode\n      if constexpr (COMP) {\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) {\n          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);\n          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);\n        }\n      }\n      // 3) tensor-core work: independent accumulators per k-step\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n#pragma unroll\n        for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n          for (int nt = 0; nt < NT; ++nt) {\n            constexpr int HM = HL ? 2 : 1;\n            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);\n            if constexpr (HL)\n              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);\n          }\n    }\n    if (UPW > 1) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n    }\n  }\n\n  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)\n  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring\'s x tiles until it is done\n  if (CL > 1 && crank > 0) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0\'s qbar is initialized\n    // ranks > 0: every accumulator goes straight into rank 0\'s peer buffer (slot crank - 1) by st.async\n    // (completes rank 0\'s qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0\'s\n    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);\n    uint32_t peer_r, qbar_r;\n    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));\n    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));\n#pragma unroll\n    for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        const int row = (wr * NT + nt) * 8 + 2 * t4;\n        const int tok = mt * 16 + g;\n        float v[4];\n#pragma unroll\n        for (int e = 0; e < 4; ++e) {\n          v[e] = acc[0][mt][nt][e];\n#pragma unroll\n          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n        }\n        if (COMP && wk == 0) {\n          v[0] += corr[tok * CP + row];\n          v[1] += corr[tok * CP + row + 1];\n          if (tok + 8 < 32) {\n            v[2] += corr[(tok + 8) * CP + row];\n            v[3] += corr[(tok + 8) * CP + row + 1];\n          }\n        }\n        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"\n                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"\n                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");\n      }\n    return;\n  }\n  named_bar(1, NC);\n#pragma unroll\n  for (int mt = 0; mt < MT; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int row = (wr * NT + nt) * 8 + 2 * t4;\n      const int tok = mt * 16 + g;\n      float* r0 = red + (wk * TOKS + tok) * RP + row;\n      float v[4];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) {\n        v[e] = acc[0][mt][nt][e];\n#pragma unroll\n        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];\n      }\n      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);\n      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);\n    }\n  named_bar(1, NC);\n  if constexpr (CL > 1) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    mbar_wait_cluster(qbar, 0);\n  }\n  constexpr int R4 = R / 4;\n  for (int idx = tid; idx < R4 * M; idx += NC) {\n    const int tt = idx / R4, row = (idx - tt * R4) * 4;\n    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);\n    if constexpr (COMP) {\n#pragma unroll\n      for (int c = 0; c < NESC; ++c) {\n        v.x += corr[c * CSZ + tt * CP + row];\n        v.y += corr[c * CSZ + tt * CP + row + 1];\n        v.z += corr[c * CSZ + tt * CP + row + 2];\n        v.w += corr[c * CSZ + tt * CP + row + 3];\n      }\n    }\n#pragma unroll\n    for (int w = 0; w < WSK; ++w) {\n      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);\n      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;\n#pragma unroll\n      for (int c = 0; c < CL - 1; ++c) {\n        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);\n        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;\n      }\n    }\n    OutT* o = out + (size_t)tt * N + cta * R + row;\n    if (COMP && ptab_s[0].y != 0)   // escape-balanced row order (v135): 4-row groups moved whole, so they stay contiguous\n      o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];\n    if constexpr (sizeof(OutT) == 4) {\n      *reinterpret_cast<float4*>(o) = v;\n    } else {\n      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);\n      uint2 pk;\n      pk.x = *reinterpret_cast<uint32_t*>(&lo);\n      pk.y = *reinterpret_cast<uint32_t*>(&hi);\n      *reinterpret_cast<uint2*>(o) = pk;\n    }\n  }\n}\n\ntemplate <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT>\nstatic void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,\n                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {\n  constexpr int NW = NWR * WSK;\n  constexpr int R = NWR * NT * 8;\n  constexpr int UPS = WSK * UPW;\n  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);\n  constexpr int WBY = NW * UPW * NT * TU;\n  constexpr int XBY = UPS * TOKR * 128;\n  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;\n  constexpr int TOKS = 16 * MT;\n  constexpr int RP = R + ((40 - (R % 32)) % 32);\n  constexpr int CP = R + 1;\n  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;\n  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +\n                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;\n  auto go = [&](auto pkc) {\n    constexpr bool PK = decltype(pkc)::value;\n    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK>;\n    static bool attr_done = false;\n    if (!attr_done) {\n      int dev = 0, optin = 0;\n      cudaGetDevice(&dev);\n      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n      cudaFuncAttributes fa;\n      cudaFuncGetAttributes(&fa, kern);\n      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n      attr_done = true;\n    }\n    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);\n    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());\n    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());\n    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());\n    if constexpr (CL > 1) {\n      cudaLaunchConfig_t lc = {};\n      lc.gridDim = dim3(N / R * CL);\n      lc.blockDim = dim3((NW + 1 + NESC) * 32);\n      lc.dynamicSmemBytes = smem;\n      lc.stream = at::cuda::getCurrentCUDAStream();\n      cudaLaunchAttribute at_[1];\n      at_[0].id = cudaLaunchAttributeClusterDimension;\n      at_[0].val.clusterDim.x = CL;\n      at_[0].val.clusterDim.y = 1;\n      at_[0].val.clusterDim.z = 1;\n      lc.attrs = at_;\n      lc.numAttrs = 1;\n      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg));\n    } else {\n      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,\n                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg);\n      C10_CUDA_KERNEL_LAUNCH_CHECK();\n    }\n  };\n  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});\n}\n\nvoid sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {\n  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;\n  @@SK2_DISPATCH@@\n  TORCH_CHECK(false, "sk2: no config");\n}\n'
    WIDE_SRC = '\n// ============================================================================ wide kernel (m 33..128)\n// Weights: the per-row-block compressed stream [rb][unit][warp][1536 B] (unit = 16 rows x 64 k per warp),\n// one bulk copy per stage; x: one TMA tile [TOK x 64] (128B swizzle) per stage.  Consumers decode the\n// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check\n// path).  Split-K over units (uneven splits allowed); escapes corrected from a per-CTA table.\ntemplate <int NWG, int TOK, int STAGES, bool HLW, typename OutT>\n__global__ void __launch_bounds__(NWG * 128, 1)\nwide_kernel(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapA, const uint8_t* __restrict__ Wst,\n            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,\n            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,\n            int M, int N, int K, int splits, int dist) {\n  // No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):\n  // thread 0 issues the stage copies.\n  constexpr int NWARP = NWG * 4;\n  constexpr int NT = NWG * 128;\n  // per warp per 64-k unit: compressed 1536 B, or (HLW, router) BF16 hi tile 2 KB + lo tile 2 KB in fragment order\n  constexpr int WB = HLW ? 4096 : 1536;\n  constexpr int A_BYTES = NWARP * WB;\n  constexpr int B_BYTES = TOK * 128;\n  constexpr int ST_BYTES = A_BYTES + B_BYTES;\n  constexpr int NACC = TOK / 2;\n  static_assert(ST_BYTES % 1024 == 0, "stage alignment");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  __shared__ int s_last;\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;\n  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);\n  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);\n\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;\n  const int zh = blockIdx.z;                    // token block: rows [zh*TOK, zh*TOK + Mz) of x / out\n  const int t0z = zh * TOK;\n  const int Mz = min(TOK, M - t0z);\n  const int U = K >> 6;\n  const int u0 = (int)(((long long)sp * U) / splits);\n  const int u1 = (int)(((long long)(sp + 1) * U) / splits);\n  const int nst = u1 - u0;\n  const int cta = sp * nrb + rb;\n  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;\n\n  if (tid == 0) {\n    for (int i = 0; i < STAGES; ++i) {\n      mbar_init(full0 + 8 * i, 1);\n      mbar_init(empty0 + 8 * i, NWG);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));\n  }\n\n  // stage issue (sm_90: thread 0, TMA + one bulk copy; sm_80 check path: warp 0, cp.async)\n  auto issue = [&](int i) {\n    const int slot = i % STAGES;\n    const uint32_t st = sbase + slot * ST_BYTES;\n    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);\n    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);\n    if constexpr (HLW) {   // router: BF16 hi and lo tiles [64 rows x 64 k] by TMA (128B swizzle) from [hi | lo]\n      tma_load_2d_ef(st + B_BYTES, &mapA, full0 + 8 * slot, (u0 + i) * 64, rb * 64);\n      tma_load_2d_ef(st + B_BYTES + 8192, &mapA, full0 + 8 * slot, K + (u0 + i) * 64, rb * 64);\n    } else {\n      bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);\n    }\n  };\n  const bool producer = tid == 0;\n  if (producer) {   // thread 0: barriers are initialized (program order) -> issue before the CTA barrier\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");\n    if constexpr (HLW) asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");\n    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);\n  }\n  __syncthreads();\n  // escape table + the x values it needs -> shared memory (used after the main loop)\n  {\n    const int2* tab = ptab + (size_t)cta * pmax;\n    const int cnt = pmax ? tab[0].x : 0;\n    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];\n    for (int idx = tid; idx < cnt * TOK; idx += NT) {\n      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;\n      const int kl = tab[p].x & 0xFFFF;\n      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);\n    }\n  }\n\n  // ---------------- consumers\n  const int g = lane >> 2, t4 = lane & 3;\n  float acc[NACC];\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;\n  uint32_t afrag[2][4];\n  for (int i = 0; i < nst; ++i) {\n    const int slot = i % STAGES;\n    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);\n    const uint32_t st = sbase + slot * ST_BYTES;\n    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;\n    if constexpr (HLW) {\n      // router: SS-wgmma on the TMA\'d hi and lo tiles (no register-sourced operands: the wgmma pipeline stays full)\n#pragma unroll\n      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n      wg_fence();\n#pragma unroll\n      for (int j = 0; j < 4; ++j) wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + j * 32), make_desc_sw128(st + j * 32));\n#pragma unroll\n      for (int j = 0; j < 4; ++j)\n        wgmma_ss<TOK>(acc, make_desc_sw128(st + B_BYTES + 8192 + j * 32), make_desc_sw128(st + j * 32));\n      wg_commit();\n      wg_wait<1>();\n#pragma unroll\n      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    } else {\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      // k-step j: low bytes = 8 B at (j/2)*512 + (j%2)*8, codes = 4 B at 1024 + 4j (per-k-step loads: low pressure)\n      uint32_t lw0, lw1, cw;\n      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));\n      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));\n      uint32_t* af = afrag[j & 1];\n      decode8(lw0, lw1, cw, base4, af);\n#pragma unroll\n      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n      wg_fence();\n      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));\n      wg_commit();\n      wg_wait<1>();\n#pragma unroll\n      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");\n    }\n    }  // !HLW\n    // stage i-1\'s wgmmas are complete (one group in flight) -> its slot can be refilled\n    if (i > 0) {\n      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));\n      if (producer && i - 1 + STAGES < nst) {\n        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);\n        issue(i - 1 + STAGES);\n      }\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  // ---------------- exact corrections for escapes (table + x values staged at kernel start)\n  named_bar(1, NT);\n  {\n    const int cnt = pmax ? ptab_s[0].x : 0;\n    for (int p = 1; p <= cnt; ++p) {\n      const int2 e = ptab_s[p];\n      const int rl = e.x >> 16;\n      if ((rl >> 4) != warp) continue;\n      const int r16 = rl & 15;\n      if (g != (r16 & 7)) continue;\n      const float d = __int_as_float(e.y);\n      const __nv_bfloat16* xv = xpatch + p * TOK;\n      const bool hi = r16 >= 8;\n#pragma unroll\n      for (int jj = 0; jj < TOK / 8; ++jj) {\n        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);\n        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);\n        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }\n        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }\n      }\n    }\n  }\n\n  const int row_w = rb * (NWARP * 16) + warp * 16;\n  if (splits == 1) {\n#pragma unroll\n    for (int j = 0; j < TOK / 8; ++j) {\n      const int t0 = 8 * j + 2 * t4;\n      if (t0 < Mz) {\n        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);\n        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);\n      }\n      if (t0 + 1 < Mz) {\n        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);\n        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);\n      }\n    }\n    return;\n  }\n  {\n    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;\n#pragma unroll\n    for (int j = 0; j < NACC / 4; ++j)\n      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));\n  }\n  named_bar(1, NT);\n  if (tid == 0) {\n    // release: every thread\'s partial (ordered before the CTA barrier) is visible before the count; acquire on the\n    // spin makes the other CTAs\' partials visible to this CTA after the barrier below\n    int old;\n    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(counters + zh * nrb + rb) : "memory");\n    s_last = (old % splits) == splits - 1;\n    if (dist) {\n      const int target = (old / splits + 1) * splits;\n      int v;\n      do {\n        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(counters + zh * nrb + rb) : "memory");\n      } while (v - target < 0);\n    } else if (s_last) {\n      asm volatile("fence.acq_rel.gpu;" ::: "memory");\n    }\n  }\n  named_bar(1, NT);\n  if (!dist && !s_last) return;\n  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;\n  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;\n  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;\n  for (int j = j0; j < j1; ++j) {\n    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);\n    int q = 0;\n    for (; q + 4 <= splits; q += 4) {\n      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);\n      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);\n      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);\n      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);\n      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;\n      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;\n    }\n    for (; q < splits; ++q) {\n      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);\n      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;\n    }\n    const int t0 = 8 * j + 2 * t4;\n    if (t0 < Mz) {\n      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);\n      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);\n    }\n    if (t0 + 1 < Mz) {\n      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);\n      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);\n    }\n  }\n}\n\ntemplate <int NWG, int TOK, int STAGES, bool HLW, typename OutT>\nstatic void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,\n                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,\n                        int M, int N, int K, int splits) {\n  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;\n  const int nz = (M + TOK - 1) / TOK;   // token blocks (same weight stream: concurrent CTAs share it in L2)\n  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;\n  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;\n  int dev = 0;\n  cudaGetDevice(&dev);\n  static bool attr_done = false;\n  if (!attr_done) {\n    int optin = 0;\n    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n    cudaFuncAttributes fa;\n    cudaFuncGetAttributes(&fa, kern);\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);\n    attr_done = true;\n  }\n  int major = 0;\n  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);\n  CUtensorMap mB, mA;\n  memset(&mB, 0, sizeof(mB));\n  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);\n  mA = mB;\n  if (HLW && major >= 9) mA = make_map_2d(Wst.data_ptr(), (uint64_t)Wst.size(0), (uint64_t)Wst.size(1), 64);   // [hi | lo]\n  dim3 grid(N / (NWG * 64), splits, nz);\n  int nsm = 0, per_sm = 0;\n  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);\n  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);\n  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;\n  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(\n      mB, mA, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),\n      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,\n          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {\n  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;\n  @@WIDE_DISPATCH@@\n  TORCH_CHECK(false, "wide: no config");\n}\n'

    def wgmma_ss_defs(bns):
        out = []
        for bn in bns:
            nacc = bn // 2
            regs = ', '.join((f'%{i}' for i in range(nacc)))
            cons = ', '.join((f'"+f"(d[{i}])' for i in range(nacc)))
            a, b, p = (nacc, nacc + 1, nacc + 2)
            out.append(f'\n    template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type\n    wgmma_ss(float* d, uint64_t da, uint64_t db) {{\n      asm volatile("{{\\n"\n          ".reg .pred p;\\n"\n          "setp.ne.b32 p, %{p}, 0;\\n"\n          "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "\n          "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"\n          "}}\\n"\n          : {cons}\n          : "l"(da), "l"(db), "r"(1));\n    }}')
        return '\n'.join(out)
    CPP_SRC = '\nvoid skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,\n                torch::Tensor ptab, int64_t pmax, int64_t base4,\n                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,\n                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);\nvoid gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,\n            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);\nvoid wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,\n          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);\nvoid gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n        int64_t cl, int64_t nstage);\nvoid sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,\n         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);\nvoid rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);\nvoid sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);\nvoid cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth);\nvoid gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n         int64_t cl, int64_t nstage);\nvoid rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);\n'
    WEIGHT_ROWS = {'qkv_gate': 2304, 'o': 8192, 'pooler': 4096, 'unpooler': 8192, 'router': 256}
    COMPRESSED_LAYERS = {'qkv_gate', 'o', 'pooler', 'unpooler'}
    UNPOOLER_SLICE_ROWS = 1024
    _ext = None
    TMA_CONFIGS = {('pooler', 0): (1, 2, 8, 4), ('pooler', 1): (2, 4, 4, 4), ('pooler', 2): (4, 8, 2, 4), ('pooler', 4): (8, 16, 1, 4), ('unpooler', 0): (2, 1, 8, 4), ('unpooler', 1): (2, 1, 8, 4), ('unpooler', 2): (2, 8, 2, 4), ('unpooler', 4): (4, 16, 1, 4), ('qkv_gate', 0): (8, 9, 2, 4), ('qkv_gate', 1): (8, 9, 2, 4), ('qkv_gate', 2): (8, 9, 2, 4), ('qkv_gate', 4): (8, 9, 1, 8), ('o', 0): (1, 4, 4, 4), ('o', 1): (1, 4, 4, 4), ('o', 2): (1, 4, 4, 4), ('o', 4): (1, 4, 4, 4), ('router', 0): (8, 1, 8, 4), ('router', 1): (8, 1, 8, 4), ('router', 2): (8, 1, 8, 4), ('router', 4): (8, 1, 8, 4)}
    USE_WGM = True
    WGM_SM80_TEST = False

    def _tma_nstage(nw, comp, sm90, ks, hl=False):
        chunk = ks // 4 * 1536 if comp else ks * 512 * (2 if hl else 1)
        budget = SM90_SMEM_BUDGET_BYTES if sm90 else SM80_SMEM_BUDGET_BYTES
        return max(TMA_MIN_STAGES, min(TMA_MAX_STAGES, budget // (nw * chunk)))
    TMA_ALT = {('pooler', 8): (8, 16, 1, 4), ('pooler', 16): (8, 16, 1, 4), ('unpooler', 1): (8, 4, 1, 4), ('unpooler', 8): (8, 4, 1, 4), ('unpooler', 16): (4, 16, 1, 4), ('o', 16): (4, 16, 1, 4), ('o', 32): (4, 16, 1, 4)}

    def _tma_cfg_items():
        items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(TMA_CONFIGS.items())]
        items += [(('alt', layer, m), cfg) for (layer, m), cfg in sorted(TMA_ALT.items())]
        return items

    def _tma_srcs(sm90):
        lines = {}
        for key, (splits, rg, wsn, ks) in _tma_cfg_items():
            if key[0] == 'alt':
                layer, mtk = (key[1], _mt_key(key[2]))
            else:
                layer, mtk = key
            mt = max(mtk, 1)
            f32 = layer == 'router'
            ot = 'float' if f32 else '__nv_bfloat16'
            comp = 0 if f32 else 1
            hl = f32
            ns = _tma_nstage(rg * wsn, comp, sm90, ks, hl)
            if f32 and mt >= 4:
                ns = min(ns, 3)
            n_cfg = UNPOOLER_SLICE_ROWS if layer == 'unpooler' and mtk <= 1 else WEIGHT_ROWS[layer]
            wgm = bool((sm90 or WGM_SM80_TEST) and comp and USE_WGM and (rg % 4 == 0) and (mtk >= 2))
            line = f'if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) {{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}'
            lines.setdefault(line, []).append(key)
        return TMA_SRC.replace('@@TMA_DISPATCH@@', '\n  '.join(lines)).replace('@@TMA_NAME@@', 'skinny_tma_a')
    GEMM_CONFIGS = {('pooler', 64): (2, 4, 8), ('unpooler', 64): (2, 2, 8), ('qkv_gate', 64): (2, 7, 8), ('o', 64): (2, 2, 8), ('router', 64): (2, 32, 8), ('pooler', 128): (2, 4, 6), ('unpooler', 128): (2, 2, 6), ('qkv_gate', 128): (2, 7, 6), ('o', 128): (2, 2, 6), ('router', 128): (2, 32, 6), ('pooler', 256): (2, 4, 4), ('unpooler', 256): (2, 2, 4), ('qkv_gate', 256): (2, 7, 4), ('o', 256): (2, 2, 4), ('router', 256): (2, 32, 4)}
    GEMM_DIAG = False

    def _gemm_src(sm90):
        lines = []
        for (layer, bn), (nwg, splits, stages) in sorted(GEMM_CONFIGS.items()):
            f32 = layer == 'router'
            ot = 'float' if f32 else '__nv_bfloat16'
            for a_s in (0, 1) if not f32 and GEMM_DIAG else (0,):
                lines.append(f'if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) {{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}')
        bns = sorted({bn for _, bn in GEMM_CONFIGS})
        return GEMM_SRC.replace('@@WGMMA_SS_DEFS@@', wgmma_ss_defs(bns)).replace('@@GEMM_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
    GQ_SRC = '\n// ============================================================================ gq (m 33..256): BF16 weights, SS-wgmma\n// One CTA = BM = NWG*64 weight rows x BN tokens: W tile [BM x 64 k] and x tile [BN x 64 k] arrive by TMA (128B\n// swizzle) into a ring fed by a producer warp; warpgroup w multiplies rows [64w, 64w+64) of every stage (all share\n// the x tile, so x is read from L2 once per BM rows).  CL > 1: a cluster of CL CTAs splits K; ranks > 0 hand their\n// accumulators to rank 0 by st.async (completing rank 0\'s barrier transaction count); rank 0 adds and stores BF16.\ntemplate <int BN, int NWG, int NSTAGE, int CL>\n__global__ void __launch_bounds__(NWG * 128 + 32, 1)\ngq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,\n          __nv_bfloat16* __restrict__ out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int A_BYTES = BM * 128;\n  constexpr int B_BYTES = BN * 128;\n  constexpr int ST = A_BYTES + B_BYTES;\n  constexpr int NACC = BN / 2;\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * ST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;\n  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);   // [CL-1][NWG][NACC][128]\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;\n  const int U = K >> 6;\n  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;\n  const int nkb = u1 - u0;\n  const int xrows = min(M, BN);   // x rows actually loaded (rows >= M of the tile only feed outputs that are dropped)\n\n  if (tid == 0) {\n    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }\n    mbar_init(qbar, 1);\n    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);   // split epilogue: the peer\'s half of our rows\n    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    // the first ring of stages goes out right away (no cluster barrier in front of it: a cluster-scope release\n    // issued after a copy is in flight waits for it, and the stages only need this CTA\'s barriers)\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < NSTAGE && i < nkb; ++i) {\n      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);\n      const int kg = (u0 + i) * 64;\n      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);\n      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);\n    }\n  }\n  __syncthreads();\n  // cluster barrier: arrived here (relaxed: the barrier inits are fenced above), waited on only before remote stores\n  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n\n  if (warp == NWG * 4) {\n    if (lane == 0) {\n      for (int i = NSTAGE; i < nkb; ++i) {\n        const int slot = i % NSTAGE;\n        if (i >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait\n        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);\n        const int kg = (u0 + i) * 64;\n        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);\n        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    return;\n  }\n\n  const int wg = warp >> 2, t = tid & 127;\n  float acc[NACC];\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;\n  for (int i = 0; i < nkb; ++i) {\n    const int slot = i % NSTAGE;\n    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);\n    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);\n    const uint32_t b_st = sbase + slot * ST + A_BYTES;\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));\n    wg_commit();\n    wg_wait<1>();   // the previous stage\'s group is done: hand its slot back\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  if constexpr (CL <= 2) {\n    // CL = 2: rank r finishes rows half r of every warpgroup (warps 2r, 2r+1); the other two warps hand their sums\n    // to the peer by st.async (into [wg][warp][lane][NACC + 4]). The kept rows go out through a shared-memory\n    // staging tile [wg][token][rows] so that each token\'s rows are written as contiguous 16-byte chunks.\n    constexpr int RS = NACC + 4;\n    constexpr int KR = CL == 2 ? 32 : 64;          // kept rows per warpgroup\n    const int q = warp & 3;\n    const int keep_lo = CL == 2 ? 2 * crank : 0;   // first kept warp of the warpgroup\n    const bool keep = CL == 1 || (q >> 1) == crank;\n    if (CL == 2 && !keep) {\n      const int ql = q & 1;\n      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);\n      uint32_t rr, qb;\n      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer\'s qbar is initialized\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));\n#pragma unroll\n      for (int i = 0; i < NACC; i += 4)\n        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"\n                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),\n                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");\n      return;\n    }\n    if constexpr (CL == 2) {\n      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n      mbar_wait_cluster(qbar, 0);\n      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;\n#pragma unroll\n      for (int i = 0; i < NACC; i += 4) {\n        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);\n        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;\n      }\n    }\n    // stage BF16 [wg][token][KR rows] in the idle ring (every warpgroup\'s ring reads are over: wg_wait<0> above;\n    // the TMA writes all landed before the last full-barrier wait)\n    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));\n    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);\n    {\n      const int g = lane >> 2, t4 = lane & 3;\n      const int rk = (q - keep_lo) * 16;   // this warp\'s first kept row\n#pragma unroll\n      for (int j = 0; j < BN / 8; ++j) {\n        const int t0 = 8 * j + 2 * t4;\n        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;\n        s0[0] = __float2bfloat16_rn(acc[4 * j]);\n        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);\n        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);\n        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);\n      }\n    }\n    named_bar(2, NWG * (CL == 2 ? 64 : 128));\n    {\n      constexpr int CH = KR / 8;               // 16-byte chunks per token row\n      const int nkt = NWG * (CL == 2 ? 64 : 128);\n      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);\n      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {\n        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);\n        if (tt < M) {\n          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);\n          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;\n        }\n      }\n    }\n    return;\n  }\n}\n\ntemplate <int BN, int NWG, int NSTAGE, int CL>\nstatic void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int ST = BM * 128 + BN * 128;\n  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +\n                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);\n  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    attr_done = true;\n  }\n  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);\n  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));\n  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  if constexpr (CL > 1) {\n    cudaLaunchConfig_t lc = {};\n    lc.gridDim = dim3(N / BM * CL);\n    lc.blockDim = dim3(NWG * 128 + 32);\n    lc.dynamicSmemBytes = smem;\n    lc.stream = at::cuda::getCurrentCUDAStream();\n    cudaLaunchAttribute at_[1];\n    at_[0].id = cudaLaunchAttributeClusterDimension;\n    at_[0].val.clusterDim.x = CL;\n    at_[0].val.clusterDim.y = 1;\n    at_[0].val.clusterDim.z = 1;\n    lc.attrs = at_;\n    lc.numAttrs = 1;\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));\n  } else {\n  }\n}\n\nvoid gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n        int64_t cl, int64_t nstage) {\n  @@GQ_DISPATCH@@\n  TORCH_CHECK(false, "gq: no config");\n}\n'
    GQ_CONFIGS = {('pooler', 64): (1, 2, 10), ('pooler', 128): (1, 2, 8)}
    USE_GQ = True
    GQX_SRC = '\n// ============================================================================ gqx (m 33..256): BF16 weights, big tiles\n// CTA = BM = 64 NWG weight rows x BN tokens over 1/CL of K; a cluster of CL CTAs covers all of K for one row block.\n// Ring of TMA\'d W [BM x 64] and x [BN x 64] tiles (128B swizzle) fed by a producer warp; warpgroup w runs SS-wgmma\n// m64nBN on rows [64w, 64w + 64). Reduction: after every rank\'s main loop (cluster barrier: every ring is free), each\n// rank owns BN/CL tokens; every thread st.async\'s the other ranks\' token blocks of its accumulator fragment into the\n// owner\'s ring space ([src rank][thread][4 JR floats]) and sums the CL-1 incoming copies of its own block.\ntemplate <int BN, int NWG, int NSTAGE, int CL>\n__global__ void __launch_bounds__(NWG * 128 + 32, 1)\ngqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,\n           __nv_bfloat16* __restrict__ out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int A_BYTES = BM * 128;\n  constexpr int B_BYTES = BN * 128;\n  constexpr int ST = A_BYTES + B_BYTES;\n  constexpr int NACC = BN / 2;\n  constexpr int NTH = NWG * 128;\n  constexpr int NB = BN / 8;                 // 8-token blocks of the tile; rank r owns blocks [r NB / CL, (r+1) NB / CL)\n  constexpr int JM = (NB + CL - 1) / CL;     // most blocks a rank owns\n  static_assert(CL <= NB, "gqx: every rank owns at least one token block");\n  static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");\n  extern __shared__ __align__(1024) unsigned char smem_raw[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  unsigned char* gbase = smem_raw + (sbase - sraw);\n  const uint32_t bars = sbase + NSTAGE * ST;\n  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;\n  // CL > 1: this rank\'s accumulator fragments [NB][NTH] float4, outside the ring (written right after the main loop)\n  float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);\n  float* recv = reinterpret_cast<float*>(gbase);   // [CL][NTH][4 JM] (the ring, once every rank is done with it)\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  uint32_t crank = 0;\n  if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));\n  const int rb = blockIdx.x / CL;\n  const int U = K >> 6;\n  const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;\n  const int nkb = u1 - u0;\n  const int xrows = min(M, BN);\n\n  if (tid == 0) {\n    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }\n    mbar_init(rbar, 1);\n\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < NSTAGE && i < nkb; ++i) {\n      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);\n      const int kg = (u0 + i) * 64;\n      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);\n      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);\n    }\n  }\n  __syncthreads();\n\n  if (warp == NWG * 4) {   // producer: refills; then joins the cluster barrier\n    if (lane == 0) {\n      for (int i = NSTAGE; i < nkb; ++i) {\n        const int slot = i % NSTAGE;\n        mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);   // busy wait: a sleeping producer refills late\n        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);\n        const int kg = (u0 + i) * 64;\n        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);\n        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);\n      }\n    }\n    __syncwarp();\n    if constexpr (CL > 1) {   // the consumers\' two cluster barriers (fragments written, reads done)\n      asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n      asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    }\n    return;\n  }\n\n  const int wg = warp >> 2, t = tid & 127;\n  float acc[NACC];\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;\n  for (int i = 0; i < nkb; ++i) {\n    const int slot = i % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);\n    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);\n    const uint32_t b_st = sbase + slot * ST + A_BYTES;\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    wg_fence();\n#pragma unroll\n    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));\n    wg_commit();\n    wg_wait<1>();\n#pragma unroll\n    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");\n\n  const int g = lane >> 2, t4 = lane & 3;\n  if constexpr (CL > 1) {\n    // 1) fragments out right away (own area: no need to wait for the other ranks\' main loops), 2) one cluster\n    // barrier, 3) the owner of each token block sums the other ranks\' copies over DSMEM, stages BF16 [token][64 rows]\n    // in its own (free) ring and 4) writes each token\'s 64 rows as 128 contiguous bytes; 5) exit barrier\n#pragma unroll\n    for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);\n    asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);\n    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);   // [owned tokens][BM rows]\n    const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;\n    const int rl = wg * 64 + (warp & 3) * 16 + g;   // this thread\'s first row within the tile\n#pragma unroll\n    for (int r = 0; r < CL; ++r) {\n      if (r != (int)crank) continue;\n#pragma unroll\n      for (int j = 0; j < NB; ++j) {\n        if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;\n        float4 pv[CL];\n#pragma unroll\n        for (int r2 = 0; r2 < CL; ++r2) {\n          if (r2 == r) continue;\n          uint32_t ra;\n          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));\n          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"\n                       : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");\n        }\n        float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];\n#pragma unroll\n        for (int r2 = 0; r2 < CL; ++r2) {\n          if (r2 == r) continue;\n          v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;\n        }\n        const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;   // token within the owned slice\n        stg[tl * BM + rl] = __float2bfloat16_rn(v0);\n        stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);\n        stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);\n        stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);\n      }\n    }\n    named_bar(1, NTH);\n    {\n      constexpr int CH = BM / 8;                 // 16-byte chunks per token row\n      const int nt = 8 * (jhi - jlo);\n      for (int idx = tid; idx < nt * CH; idx += NTH) {\n        const int tt = idx / CH, c = idx - tt * CH;\n        const int tok = 8 * jlo + tt;\n        if (tok < M)\n          *reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =\n              *reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);\n      }\n    }\n    // nobody leaves while another rank may still read its fragments\n    asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n  } else {\n  }\n}\n\ntemplate <int BN, int NWG, int NSTAGE, int CL>\nstatic void launch_gqx(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {\n  constexpr int BM = NWG * 64;\n  constexpr int ST = BM * 128 + BN * 128;\n  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 + (CL > 1 ? (size_t)(BN / 8) * NWG * 128 * 16 : 0);\n  auto kern = gqx_kernel<BN, NWG, NSTAGE, CL>;\n  static bool attr_done = false;\n  if (!attr_done) {\n    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n    if (CL > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n    attr_done = true;\n  }\n  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);\n  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));\n  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  cudaLaunchConfig_t lc = {};\n  lc.gridDim = dim3(N / BM * CL);\n  lc.blockDim = dim3(NWG * 128 + 32);\n  lc.dynamicSmemBytes = smem;\n  lc.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute at_[1];\n  at_[0].id = cudaLaunchAttributeClusterDimension;\n  at_[0].val.clusterDim.x = CL;\n  at_[0].val.clusterDim.y = 1;\n  at_[0].val.clusterDim.z = 1;\n  lc.attrs = at_;\n  lc.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));\n}\n\nvoid gqx(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,\n         int64_t cl, int64_t nstage) {\n  @@GQX_DISPATCH@@\n  TORCH_CHECK(false, "gqx: no config");\n}\n'
    GQX_CONFIGS = {('qkv_gate', 128): (1, 3, 8)}
    USE_GQX = True
    TORCHT_LAYERS = ('unpooler', 'o')

    def _gqx_src(sm90):
        lines = []
        for (layer, bn), (nwg, cl, ns) in sorted(GQX_CONFIGS.items()):
            lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gqx<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
        return GQX_SRC.replace('@@GQX_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

    def _gqx_bn(m):
        return 128 if m <= 128 else 256

    def _run_gq_family(x, layer, m, n, k, state, configs, bn_of_m, method):
        bn = bn_of_m(m)
        nwg, cl, ns = configs[layer, bn]
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        getattr(_get_ext(), method)(state['raw'][layer], x, out, m, n, k, bn, nwg, cl, ns)
        return out

    def _run_gqx(x, layer, m, n, k, state):
        return _run_gq_family(x, layer, m, n, k, state, GQX_CONFIGS, _gqx_bn, 'gqx')
    RGEMV_SRC = '\n// ============================================================================ router GEMV (m = 1): FP32 weights\n// read directly (8.4 MB, no hi/lo split), ROWS rows per CTA, 256 threads; thread i owns k = 8i + 2048j (j < 4): every\n// weight and x load is issued before the first FMA; warp butterfly then a fixed-order cross-warp sum (deterministic).\ntemplate <int ROWS, int MMAX>\n__global__ void __launch_bounds__(256) rgemv_kernel(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,\n                                                    float* __restrict__ out, int M, int N) {\n  constexpr int K = 8192;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  float4 w[ROWS][8];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const float4* p = reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * K + j * 2048 + tid * 8);\n      w[r][2 * j] = __ldg(p); w[r][2 * j + 1] = __ldg(p + 1);\n    }\n  float acc[ROWS][MMAX];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int t = 0; t < MMAX; ++t) acc[r][t] = 0.f;\n#pragma unroll\n  for (int t = 0; t < MMAX; ++t) {\n    if (t >= M) break;\n    uint4 xv[4];\n#pragma unroll\n    for (int j = 0; j < 4; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + (size_t)t * K + j * 2048 + tid * 8));\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);\n      float xf[8];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(h[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }\n#pragma unroll\n      for (int r = 0; r < ROWS; ++r) {\n        const float4 a = w[r][2 * j], b = w[r][2 * j + 1];\n        float v = acc[r][t];\n        v = fmaf(a.x, xf[0], v); v = fmaf(a.y, xf[1], v); v = fmaf(a.z, xf[2], v); v = fmaf(a.w, xf[3], v);\n        v = fmaf(b.x, xf[4], v); v = fmaf(b.y, xf[5], v); v = fmaf(b.z, xf[6], v); v = fmaf(b.w, xf[7], v);\n        acc[r][t] = v;\n      }\n    }\n  }\n  __shared__ float red[ROWS][MMAX][8];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int t = 0; t < MMAX; ++t) {\n      float v = acc[r][t];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][t][warp] = v;\n    }\n  __syncthreads();\n  if (tid < ROWS * MMAX) {\n    const int r = tid / MMAX, t = tid % MMAX;\n    if (t < M) {\n      float v = 0.f;\n#pragma unroll\n      for (int q = 0; q < 8; ++q) v += red[r][t][q];\n      out[(size_t)t * N + r0 + r] = v;\n    }\n  }\n}\n\n\n// ============================================================================ cgemv (m = 1): 12-bit compressed GEMV\n// Lossless planes, row-major: L [N][K] low bytes, C [N][K/2] 4-bit codes (sign | exponent offset from base), byte j of\n// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are\n// corrected exactly by a dedicated escape warp from a per-CTA table (entry 0 = count; ((row << 16) | k, delta bits)).\n// Every weight and x load is issued before the first FMA; fixed-order reductions (deterministic).\n__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {\n  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);\n}\ntemplate <int ROWS, int NTH, int K>\n__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,\n    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    __nv_bfloat16* __restrict__ out, uint32_t base4) {\n  constexpr int PER = K / (16 * NTH);\n  constexpr int NWARP = NTH / 32;\n  static_assert(PER >= 1, "cgemv: K >= 16 NTH");\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  __shared__ float red[ROWS][NWARP + 1];\n  if (warp == NWARP) {   // escape warp: lane i takes entries 1 + i, 33 + i, ... (entry 0 = count); x[k] * delta per row\n    const int2* tb = etab + (size_t)blockIdx.x * pmax;\n    int2 mine = make_int2(0, 0);\n    if (lane < pmax) mine = __ldg(&tb[lane]);\n    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);\n    float ec[ROWS];\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;\n    for (int i0 = 0; i0 <= cnt; i0 += 32) {\n      const int i = i0 + lane;\n      int2 en = mine;\n      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);\n      if (i >= 1 && i <= cnt) {\n        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);\n        const int rl = en.x >> 16;\n#pragma unroll\n        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;\n      }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      float v = ec[r];\n#pragma unroll\n      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n      if (lane == 0) red[r][NWARP] = v;\n    }\n    __syncthreads();\n    return;\n  }\n  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) {\n      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;\n      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));\n      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));\n    }\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;\n    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));\n    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));\n  }\n  uint32_t dep = 0u;  // CGV4 dz: a runtime zero that depends on every W / x load (c12u\'s trick): ptxas issues them all at entry\n  if constexpr (NTH == 256 && K == 8192) {  // CGV4 dz at qkv M1 only (ft-proj-xhalf, exp #8975)\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    dep ^= xv[j][0].x ^ xv[j][1].x;\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) dep ^= lw[r][j].x ^ cw[r][j].x;\n  }\n  dep &= (uint32_t)pmax >> 24;  // pmax (escape-table pitch) < 2^24: zero at run time\n  }\n  float acc[ROWS];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    float xf[16];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }\n    }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};\n      const uint32_t cws[2] = {cw[r][j].x ^ dep, cw[r][j].y ^ dep};\n      float v = acc[r];\n#pragma unroll\n      for (int g = 0; g < 2; ++g) {           // 8-element groups: low bytes lws[2g], lws[2g+1]; codes cws[g]\n        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);         // hi bytes of elements 0..3\n        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);  // hi bytes of elements 4..7\n        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];\n        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);\n        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);\n        const float* xg = xf + 8 * g;\n        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);\n        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);\n        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);\n        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);\n      }\n      acc[r] = v;\n    }\n  }\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v = acc[r];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = __float2bfloat16_rn(v);\n  }\n}\n\nvoid cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,\n           int64_t rows, int64_t nth) {\n  const int N = out.size(1), K = L.size(1);\n  TORCH_CHECK(x.size(0) == 1 && N % rows == 0 && N <= L.size(0), "cgemv: m = 1");\n  auto st = at::cuda::getCurrentCUDAStream();\n  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();\n  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());\n  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());\n  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  const uint32_t b4 = (uint32_t)base4;\n  const int pm = (int)pmax;\n  if (K == 8192 && rows == 2 && nth == 256) cgemv_kernel<2, 256, 8192><<<N / 2, 256 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else if (K == 1024 && rows == 2 && nth == 64) cgemv_kernel<2, 64, 1024><<<N / 2, 64 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else if (K == 4096 && rows == 2 && nth == 128) cgemv_kernel<2, 128, 4096><<<N / 2, 128 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else if (K == 8192 && rows == 2 && nth == 512) cgemv_kernel<2, 512, 8192><<<N / 2, 512 + 32, 0, st>>>(a0, a1, xp, tp, pm, op, b4);\n  else TORCH_CHECK(false, "cgemv: no instantiation for K=", K, " rows=", rows, " nth=", nth);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n// BF16 GEMV (the unpooler slice at m = 1: W[:1024] bf16 [1024, 4096]): 4 rows per CTA, 512 threads, thread i owns\n// k = 8i (one 16 B load per row and one of x), fixed-order reductions.\ntemplate <int ROWS, int NTH, int K>\n__global__ void __launch_bounds__(NTH) sgemv_kernel(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x,\n                                                    __nv_bfloat16* __restrict__ out) {\n  constexpr int PER = K / NTH / 8;\n  constexpr int NWARP = NTH / 32;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int r0 = blockIdx.x * ROWS;\n  uint4 w[ROWS][PER], xv[PER];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r)\n#pragma unroll\n    for (int j = 0; j < PER; ++j) w[r][j] = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * K + j * (NTH * 8) + tid * 8));\n#pragma unroll\n  for (int j = 0; j < PER; ++j) xv[j] = __ldg(reinterpret_cast<const uint4*>(x + j * (NTH * 8) + tid * 8));\n  float acc[ROWS];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;\n#pragma unroll\n  for (int j = 0; j < PER; ++j) {\n    const __nv_bfloat162* hx = reinterpret_cast<const __nv_bfloat162*>(&xv[j]);\n    float xf[8];\n#pragma unroll\n    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(hx[e]); xf[2 * e] = f.x; xf[2 * e + 1] = f.y; }\n#pragma unroll\n    for (int r = 0; r < ROWS; ++r) {\n      const __nv_bfloat162* hw = reinterpret_cast<const __nv_bfloat162*>(&w[r][j]);\n      float v = acc[r];\n#pragma unroll\n      for (int e = 0; e < 4; ++e) { const float2 a = __bfloat1622float2(hw[e]); v = fmaf(a.x, xf[2 * e], v); v = fmaf(a.y, xf[2 * e + 1], v); }\n      acc[r] = v;\n    }\n  }\n  __shared__ float red[ROWS][NWARP];\n#pragma unroll\n  for (int r = 0; r < ROWS; ++r) {\n    float v = acc[r];\n#pragma unroll\n    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);\n    if (lane == 0) red[r][warp] = v;\n  }\n  __syncthreads();\n  if (tid < ROWS) {\n    float v = 0.f;\n#pragma unroll\n    for (int q = 0; q < NWARP; ++q) v += red[tid][q];\n    out[r0 + tid] = __float2bfloat16_rn(v);\n  }\n}\n\nvoid sgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N) {\n  TORCH_CHECK(W.size(1) == 4096 && x.size(0) == 1 && N % 4 == 0 && N <= W.size(0), "sgemv: m = 1, K = 4096");\n  sgemv_kernel<4, 512, 4096><<<(int)(N / 4), 512, 0, at::cuda::getCurrentCUDAStream()>>>(\n      reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\nvoid rgemv(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M) {\n  TORCH_CHECK(W.size(1) == 8192 && M == 1, "rgemv: K = 8192, m = 1");\n  rgemv_kernel<1, 1><<<(int)W.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>(\n      W.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), (int)M,\n      (int)W.size(0));\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'

    def _gq_src(sm90):
        lines = []
        for (layer, bn), (nwg, cl, ns) in sorted(GQ_CONFIGS.items()):
            lines.append(f'if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) {{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}')
        return GQ_SRC.replace('@@GQ_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))

    def _gq_bn(m):
        return 64 if m <= 64 else 128 if m <= 128 else 256

    def _run_gq(x, layer, m, n, k, state):
        return _run_gq_family(x, layer, m, n, k, state, GQ_CONFIGS, _gq_bn, 'gq')
    WIDE_CONFIGS = {('pooler', 64, 1): (1, 2, 8), ('unpooler', 64, 1): (1, 1, 8), ('qkv_gate', 64, 1): (1, 3, 8), ('o', 64, 1): (1, 1, 8), ('pooler', 128, 1): (1, 2, 7), ('unpooler', 128, 1): (1, 1, 7), ('qkv_gate', 128, 1): (1, 3, 7), ('o', 128, 1): (1, 1, 7), ('pooler', 128, 2): (2, 1, 5), ('unpooler', 128, 2): (4, 1, 4), ('qkv_gate', 128, 2): (1, 1, 7), ('o', 128, 2): (4, 1, 4), ('router', 64, 1): (1, 32, 4), ('router', 128, 1): (1, 32, 4), ('router', 128, 2): (1, 16, 4)}

    def _wide_key(m):
        return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)

    def _wide_src(sm90):
        lines = []
        for (layer, tok, nz), (nwg, splits, stages) in sorted(WIDE_CONFIGS.items()):
            hl = layer == 'router'
            ot = 'float' if hl else '__nv_bfloat16'
            lines.append(f'if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) {{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, M, N, K, splits); return; }}')
        return WIDE_SRC.replace('@@WIDE_DISPATCH@@', '\n  '.join(dict.fromkeys(lines)))
    RK_SRC = '\n// ============================================================================ rk: router GEMM, m 33..256 (sm_90)\n// out[M, 256] (FP32) = x[M, 8192] (BF16) @ (hi + lo)[256, 8192]^T on router_cat = [hi | lo] [256, 16384] (BF16).\n// CTA (192 threads) = 1 consumer warpgroup (SS-wgmma m64n64k16 on the hi tile, then the lo tile, of each 64-k block)\n// + 1 producer warp (TMA, RK_QS-stage ring of 24 KB: hi 8 KB | lo 8 KB | x 8 KB, 128B swizzle) + 1 helper warp.\n// Tile = 64 W rows x 64 tokens; split-K over S CTAs per tile (grid 4 x ntt x S <= 128: one CTA per SM, all resident).\n// Each CTA ADDS its partial tile into the FP32 output (smem-transposed, 16 B red.add.v4.f32): the reduction is\n// ORDER-DEPENDENT (run-to-run differences ~1e-7 relative, inside the router tolerance; POD item 6). The output is\n// cleared inside the kernel: every CTA\'s helper warp reads the grid counter of this grid size (generation =\n// value / grid: earlier launches\' counts are complete and this CTA has not counted yet), clears its slice of out,\n// counts it (release), waits (acquire, 2 s limit -> trap) until every CTA has counted, and releases the consumers\'\n// adds through a CTA mbarrier. Monotonic counters (one per token-tile count = per grid size): no host reset.\n#define RK_QS 6\n__device__ __forceinline__ uint64_t rk_desc(uint32_t addr) {   // K-major tile, 128 B rows, 128B swizzle, SBO 1024\n  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | (1ull << 62);\n}\n__device__ __forceinline__ void rk_mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }\n__device__ __forceinline__ void rk_mbar_expect(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }\n__device__ __forceinline__ void rk_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }\n__device__ __forceinline__ void rk_mbar_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n.reg .pred P1;\\nRKW_%=:\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\\n@!P1 bra RKW_%=;\\n}\\n" :: "r"(bar), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void rk_tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"\n               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\n__device__ __forceinline__ void rk_wgmma(float d[4][8], uint64_t da, uint64_t db) {\n  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 1, 1, 1, 0, 0;\\n"\n               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7])\n               : "l"(da), "l"(db));\n}\n\n__global__ void __launch_bounds__(192, 1) rk_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,\n                                                     float* __restrict__ out, int M, int S, int ntt, int* __restrict__ zcnt) {\n  constexpr int BM = 64, BN = 64, NJ = 4, QS = RK_QS;\n  constexpr int W_BYTES = 2 * BM * 128, ST = W_BYTES + BN * 128;\n  extern __shared__ __align__(1024) unsigned char rk_smem[];\n  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(rk_smem);\n  const uint32_t sbase = (sraw + 1023u) & ~1023u;\n  const uint32_t fullb = sbase + QS * ST, emptyb = fullb + 8 * QS, zbar = emptyb + 8 * QS;\n  const int rt = blockIdx.x & 3, tt = (blockIdx.x >> 2) % ntt, sp = (blockIdx.x >> 2) / ntt;\n  const int kb0 = (sp * 128) / S, nk = ((sp + 1) * 128) / S - kb0;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  if (tid == 0) {\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");\n    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");\n    for (int i = 0; i < QS; ++i) { rk_mbar_init(fullb + 8 * i, 1); rk_mbar_init(emptyb + 8 * i, 1); }\n    rk_mbar_init(zbar, 1);\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n  }\n  __syncthreads();\n  if (warp == 5) {   // helper: clear this CTA\'s slice of out, count it, wait for every slice, release the adds\n    int target = 0;\n    if (lane == 0) {\n      int v;\n      asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n      target = (v / (int)gridDim.x + 1) * (int)gridDim.x;\n    }\n    const int n4 = M * 64;   // float4s in out\n    const int per = (n4 + (int)gridDim.x - 1) / (int)gridDim.x;\n    const int z0 = blockIdx.x * per, z1 = min(n4, z0 + per);\n    for (int i = z0 + lane; i < z1; i += 32) reinterpret_cast<float4*>(out)[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n    __syncwarp();\n    if (lane == 0) {\n      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(zcnt) : "memory");\n      unsigned long long t0, t1;\n      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));\n      for (;;) {\n        int v;\n        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");\n        if (v - target >= 0) break;\n        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));\n        if (t1 - t0 > 2000000000ull) __trap();   // 2 s: a clear that never lands is a bug, never a slow node\n        __nanosleep(128);\n      }\n      rk_mbar_arrive(zbar);\n    }\n    return;\n  }\n  if (warp == 4) {   // producer\n    if (lane == 0) {\n      for (int i = 0; i < nk; ++i) {\n        const int s = i % QS;\n        if (i >= QS) rk_mbar_wait(emptyb + 8 * s, ((i / QS) - 1) & 1);\n        const uint32_t fb = fullb + 8 * s, st = sbase + s * ST;\n        rk_mbar_expect(fb, ST);\n        const int kb = kb0 + i;\n        rk_tma2d(st, &mapW, fb, kb * 64, rt * BM);\n        rk_tma2d(st + BM * 128, &mapW, fb, 8192 + kb * 64, rt * BM);\n        rk_tma2d(st + W_BYTES, &mapX, fb, kb * 64, tt * BN);\n      }\n    }\n    return;\n  }\n  // consumer warpgroup\n  float d[NJ][8];\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) d[j][e] = 0.f;\n  for (int i = 0; i < nk; ++i) {\n    const int s = i % QS;\n    rk_mbar_wait(fullb + 8 * s, (i / QS) & 1);\n    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n    const uint32_t a = sbase + s * ST, b = a + W_BYTES;\n#pragma unroll\n    for (int k16 = 0; k16 < 4; ++k16) {\n      rk_wgmma(d, rk_desc(a + 32 * k16), rk_desc(b + 32 * k16));\n      rk_wgmma(d, rk_desc(a + BM * 128 + 32 * k16), rk_desc(b + 32 * k16));\n    }\n    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n    if (i > 0 && tid == 0) rk_mbar_arrive(emptyb + 8 * ((i - 1) % QS));   // stage i-1\'s wgmmas are done\n  }\n  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int e = 0; e < 8; ++e) asm volatile("" : "+f"(d[j][e]) :: "memory");\n  // partial tile -> shared memory [token][row] (the ring is idle: every stage was waited for), then 16 B adds\n  constexpr int TP = 68;\n  float* T = reinterpret_cast<float*>(rk_smem + (sbase - sraw));\n  const int rl = (tid >> 5) * 16 + ((tid & 31) >> 2);\n#pragma unroll\n  for (int j = 0; j < NJ; ++j)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int cl = j * 16 + h * 8 + (tid & 3) * 2;\n      T[cl * TP + rl] = d[j][4 * h]; T[cl * TP + rl + 8] = d[j][4 * h + 2];\n      T[(cl + 1) * TP + rl] = d[j][4 * h + 1]; T[(cl + 1) * TP + rl + 8] = d[j][4 * h + 3];\n    }\n  asm volatile("bar.sync 1, 128;" ::: "memory");\n  rk_mbar_wait(zbar, 0);   // every CTA\'s slice of out is clear (acquired by the helper warp)\n  for (int idx = tid; idx < BN * 16; idx += 128) {\n    const int tk = idx >> 4, qd = idx & 15;\n    const int c = tt * BN + tk;\n    if (c < M) {\n      const float4 v = *reinterpret_cast<const float4*>(T + tk * TP + qd * 4);\n      asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"\n                   :: "l"(out + (size_t)c * 256 + rt * BM + qd * 4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");\n    }\n  }\n}\nstatic PFN_cuTensorMapEncodeTiled_v12000 rk_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    cudaDriverEntryPointQueryResult qr; void* p = nullptr;\n    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &qr);\n    TORCH_CHECK(p != nullptr, "rk: cuTensorMapEncodeTiled not found");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);\n  }\n  return fn;\n}\nstatic CUtensorMap rk_map(const void* ptr, uint64_t rows, uint64_t cols) {\n  CUtensorMap m;\n  cuuint64_t dims[2] = {cols, rows}; cuuint64_t strides[1] = {cols * 2};\n  cuuint32_t box[2] = {64, 64}; cuuint32_t estr[2] = {1, 1};\n  CUresult r = rk_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,\n                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "rk: cuTensorMapEncodeTiled failed: ", (int)r);\n  return m;\n}\nvoid rk(at::Tensor Wc, at::Tensor x, at::Tensor out, int64_t S, at::Tensor zc) {\n  const int M = x.size(0);\n  TORCH_CHECK(Wc.size(0) == 256 && Wc.size(1) == 16384 && x.size(1) == 8192 && M >= 1 && M <= 256, "rk: shape");\n  const int ntt = (M + 63) / 64;\n  const int grid = 4 * ntt * (int)S;\n  static int nsm = 0;\n  if (!nsm) { int dev = 0; C10_CUDA_CHECK(cudaGetDevice(&dev)); C10_CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev)); }\n  TORCH_CHECK(grid <= nsm, "rk: grid ", grid, " exceeds the SM count ", nsm, " (every CTA must be resident: one per SM)");\n  const CUtensorMap mw = rk_map(Wc.data_ptr(), 256, 16384), mx = rk_map(x.data_ptr(), M, 8192);\n  const int smem = 1024 + RK_QS * 24576 + 8 * (2 * RK_QS + 1) + 64;\n  static bool attr = false;\n  if (!attr) { C10_CUDA_CHECK(cudaFuncSetAttribute(rk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }\n  rk_kernel<<<grid, 192, smem, at::cuda::getCurrentCUDAStream()>>>(mw, mx, out.data_ptr<float>(), M, (int)S, ntt, zc.data_ptr<int>() + ntt);\n  C10_CUDA_CHECK(cudaGetLastError());\n}\n'

    def _rk_src(sm90):
        if sm90:
            return RK_SRC

    def _get_ext():
        nonlocal _ext
        if _ext is None:
            major, minor = torch.cuda.get_device_capability()
            sm90 = major >= 9
            arch = f'{major}{minor}a' if sm90 else f'{major}{minor}'
            skinny = CUDA_SRC.replace('@@MBAR@@', MBAR_HELPERS).replace('@@BODY@@', WG_HELPERS if sm90 else '')
            rs_defs = wgmma_rs_defs([8, 16, 32, 64, 128]) if sm90 else ''
            cuda_src = skinny + rs_defs + _tma_srcs(sm90) + MAP_SRC + _gemm_src(sm90) + _wide_src(sm90) + _sk2_src(sm90) + _gq_src(sm90) + _gqx_src(sm90) + RGEMV_SRC + _rk_src(sm90)
            _ext = load_inline(name=f'okc_bf16proj_v141_{arch}' + (f'_dly{_SK2_DELAY}' if _SK2_DELAY else '') + '_st1', cpp_sources='#include <torch/extension.h>\n' + CPP_SRC, cuda_sources=cuda_src, functions=['skinny_tma_a', 'gemm90', 'wide', 'sk2', 'gq', 'gqx', 'rgemv', 'sgemv', 'cgemv', 'rk'], extra_cuda_cflags=['-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}'] + ([f'-DSK2_DELAY_ESC={_SK2_DELAY}'] if _SK2_DELAY else []) + ['-maxrregcount=104'], no_implicit_headers=True, verbose=False)
        return _ext
    CUTLASS_LAYERS = set() if _PRUNE else {'pooler'}
    CUTLASS_BUILD_TIMEOUT = 170
    CUTLASS_SRC = '\n/***************************************************************************************************\n * The GEMM below instantiates NVIDIA CUTLASS 3.x/4.x templates (header-only, compiled from the CUTLASS headers that\n * ship in this image\'s FlashInfer package; nothing prebuilt is linked). Its type composition follows CUTLASS\'s Hopper\n * GEMM examples (examples/48_hopper_warp_specialized_gemm, 49_hopper_gemm_with_collective_builder), so it carries\n * CUTLASS\'s license notice:\n *\n * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n * SPDX-License-Identifier: BSD-3-Clause\n *\n * Redistribution and use in source and binary forms, with or without\n * modification, are permitted provided that the following conditions are met:\n *\n * 1. Redistributions of source code must retain the above copyright notice, this\n * list of conditions and the following disclaimer.\n *\n * 2. Redistributions in binary form must reproduce the above copyright notice,\n * this list of conditions and the following disclaimer in the documentation\n * and/or other materials provided with the distribution.\n *\n * 3. Neither the name of the copyright holder nor the names of its\n * contributors may be used to endorse or promote products derived from\n * this software without specific prior written permission.\n *\n * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"\n * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE\n * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE\n * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE\n * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL\n * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR\n * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER\n * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,\n * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE\n * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.\n **************************************************************************************************/\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cutlass/cutlass.h>\n#include <cute/tensor.hpp>\n#include <cutlass/gemm/device/gemm_universal_adapter.h>\n#include <cutlass/gemm/collective/collective_builder.hpp>\n#include <cutlass/epilogue/collective/collective_builder.hpp>\n#include <cutlass/gemm/kernel/gemm_universal.hpp>\n#include <cutlass/util/packed_stride.hpp>\nusing namespace cute;\nusing EA = cutlass::bfloat16_t; using LA = cutlass::layout::RowMajor;\nusing EB = cutlass::bfloat16_t; using LB = cutlass::layout::ColumnMajor;\nusing EC = cutlass::bfloat16_t; using LC = cutlass::layout::ColumnMajor;\nusing TileShape = Shape<_128, _64, _64>;\nusing ClusterShape = Shape<_1, _1, _1>;\nusing Epi = typename cutlass::epilogue::collective::CollectiveBuilder<\n    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,\n    cutlass::epilogue::collective::EpilogueTileAuto, float, float, EC, LC, 8, EC, LC, 8,\n    cutlass::epilogue::TmaWarpSpecialized>::CollectiveOp;\nusing Main = typename cutlass::gemm::collective::CollectiveBuilder<\n    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EB, LB, 8, float, TileShape, ClusterShape,\n    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,\n    cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;\nusing Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;\nusing Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;\nint64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out) {\n  const int M = W.size(0), K = W.size(1), N = x.size(0);\n  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));\n  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));\n  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));\n  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},\n      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},\n      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};\n  return (int64_t)Gemm::get_workspace_size(args);\n}\nvoid cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws) {\n  const int M = W.size(0), K = W.size(1), N = x.size(0);\n  auto sA = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, cute::make_shape(M, K, 1));\n  auto sB = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, cute::make_shape(N, K, 1));\n  auto sC = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideC{}, cute::make_shape(M, N, 1));\n  typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K, 1},\n      {reinterpret_cast<EA*>(W.data_ptr()), sA, reinterpret_cast<EB*>(x.data_ptr()), sB},\n      {{1.f, 0.f}, reinterpret_cast<EC*>(out.data_ptr()), sC, reinterpret_cast<EC*>(out.data_ptr()), sC}};\n  Gemm gemm;\n  TORCH_CHECK((size_t)ws.numel() >= Gemm::get_workspace_size(args), "cut_gemm: workspace");\n  auto st = at::cuda::getCurrentCUDAStream();\n  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "cut_gemm: cannot implement");\n  TORCH_CHECK(gemm.initialize(args, ws.data_ptr(), st) == cutlass::Status::kSuccess, "cut_gemm: init");\n  TORCH_CHECK(gemm.run(st) == cutlass::Status::kSuccess, "cut_gemm: run");\n}\n'
    _cut_ext = None
    _cut_err = None

    def _build_cutlass():
        nonlocal _cut_ext, _cut_err
        try:
            major, minor = torch.cuda.get_device_capability()
            spec = importlib.util.find_spec('flashinfer')
            if spec is None or not spec.submodule_search_locations:
                raise RuntimeError('flashinfer (CUTLASS headers) not installed')
            root = os.path.join(list(spec.submodule_search_locations)[0], 'data', 'cutlass')
            inc = [os.path.join(root, 'include'), os.path.join(root, 'tools', 'util', 'include')]
            if not all((os.path.isdir(d) for d in inc)):
                raise RuntimeError('CUTLASS headers missing under ' + root)
            _cut_ext = load_inline(name=f'okc_bf16proj_v141_cutlass_{major}{minor}a', cpp_sources='#include <torch/extension.h>\nint64_t cut_ws(at::Tensor W, at::Tensor x, at::Tensor out);\nvoid cut_gemm(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws);', cuda_sources=CUTLASS_SRC, functions=['cut_ws', 'cut_gemm'], extra_include_paths=inc, extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', f'-gencode=arch=compute_{major}{minor}a,code=sm_{major}{minor}a', '-DNDEBUG'], verbose=False)
        except Exception as e:
            _cut_ext, _cut_err = (None, f'{type(e).__name__}: {str(e)[:200]}')

    def _exponent_window(e71):
        hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
        win = torch.stack([hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)])
        base = int(win.argmax())
        return (base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1))

    def _escapes(e71, base):
        return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)

    def pack_fragments(w: torch.Tensor) -> torch.Tensor:
        n, k = w.shape
        t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
        t = t.permute(0, 3, 2, 5, 4, 1, 6)
        return t.contiguous().view(n // 16, k // 16, 32, 8)

    def pack_compressed(w: torch.Tensor):
        n, k = w.shape
        if n % 16 or k % 64:
            return None
        bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
        hi = bits >> 8
        e71 = hi & 127
        base, o = _exponent_window(e71)
        code = hi >> 7 << 3 | o
        dec_hi = hi >> 7 << 7 | base + o
        dec = (dec_hi << 8 | bits & 255).to(torch.int16).view(torch.bfloat16)
        esc = _escapes(e71, base)
        n_esc = int(esc.sum())
        if n_esc > n * k // MAX_ESCAPE_DENOMINATOR:
            return None
        rows, cols = esc.nonzero(as_tuple=True)
        wtrue = w[rows, cols].float()
        wdec = dec[rows, cols].float()
        delta = wtrue - wdec
        if not bool((wdec + delta == wtrue).all()):
            return None
        lo_f = pack_fragments((bits & 255).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 255
        cd_f = pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 15
        nrg, S = (n // 16, k // 16)
        lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
        cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
        lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
        cw = cd_f[..., 0:4] | cd_f[..., 4:8] << 4
        cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
        packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
        order = torch.argsort(rows * k + cols)
        rows, cols, delta = (rows[order], cols[order], delta[order])
        rg_idx = rows // 16
        poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
        poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
        return {'packed': packed, 'base4': base * BASE4_REPLICATE, 'poff': poff, 'pk': cols.to(torch.int32).contiguous(), 'pr': (rows % 16).to(torch.int32).contiguous(), 'pd': delta.to(torch.float32).contiguous(), 'n_esc': n_esc}

    def build_patch_table(c, n_cfg, k, splits, rg):
        dev = c['pk'].device
        rows_cta = rg * 16
        nrb = n_cfg // rows_cta
        nunits = k // 64
        poff = c['poff'].long()
        nrg_all = poff.numel() - 1
        rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
        rows = rgi * 16 + c['pr'].long()
        cols = c['pk'].long()
        keep = rows < n_cfg
        rows, cols, delta = (rows[keep], cols[keep], c['pd'][keep])
        unit = cols // 64
        spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
        k_start = spl * nunits // splits * 64
        cta = spl * nrb + rows // rows_cta
        ncta = nrb * splits
        counts = torch.bincount(cta, minlength=ncta)
        pmax = int(counts.max().item()) + 1 if rows.numel() else 1
        pmax += pmax % 2
        order = torch.argsort(cta, stable=True)
        cta, rows, cols, delta, k_start = (cta[order], rows[order], cols[order], delta[order], k_start[order])
        start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(counts, 0)
        slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
        tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
        tab[:, 0, 0] = counts.to(torch.int32)
        tab[cta, slot, 0] = (rows % rows_cta << 16 | cols - k_start).to(torch.int32)
        tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
        return (tab.contiguous(), pmax)

    def build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
        dev = src.device
        nw = rg * wsn
        nrb = n_cfg // 16 // rg
        ar = lambda n: torch.arange(n, device=dev)
        if wsn == 1:
            s_all = k // 16 // ks
            rb = ar(nrb).view(-1, 1, 1, 1)
            st = ar(s_all).view(1, -1, 1, 1)
            w = ar(nw).view(1, 1, -1, 1)
            rg_idx = rb * rg + w
            if comp:
                u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
                return src[rg_idx, u_idx].contiguous()
            s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
            return src[rg_idx, s_idx].contiguous()
        kc = k // splits
        ns = kc // (16 * wsn)
        nst = ns // ks
        sp = ar(splits).view(-1, 1, 1, 1, 1)
        rb = ar(nrb).view(1, -1, 1, 1, 1)
        st = ar(nst).view(1, 1, -1, 1, 1)
        w = ar(nw).view(1, 1, 1, -1, 1)
        rg_idx = rb * rg + w % rg
        if comp:
            ku = ar(ks // 4).view(1, 1, 1, 1, -1)
            u_idx = sp * (kc // 64) + w // rg * (ns // 4) + st * (ks // 4) + ku
            out = src[rg_idx, u_idx]
        else:
            j = ar(ks).view(1, 1, 1, 1, -1)
            s_idx = sp * (kc // 16) + w // rg * ns + st * ks + j
            out = src[rg_idx, s_idx]
        return out.contiguous()
    SK2_CONFIGS = [('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1), ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1), ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1), ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1), ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3), ('slice8_r192', 'unpooler', UNPOOLER_SLICE_ROWS, 8, 1, 1, 8, 2, 2, 1), ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1), ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1), ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1), ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1)]
    SK2_PICK = {('o', 8): 'o8h_r88', ('o', 16): 'o16t_r68', ('o', 32): 'o32h_r100', ('pooler', 8): 'pooler8h_r72', ('pooler', 16): 'pooler16t_r192', ('pooler', 32): 'pooler32_r144', ('qkv_gate', 8): 'qkv8t_r144', ('qkv_gate', 16): 'qkv16t_r200', ('qkv_gate', 32): 'qkv32_r208', ('router', 8): 'router', ('router', 16): 'router', ('router', 32): 'router', ('unpooler', 8): 'slice8_r192', ('unpooler', 16): 'unpooler16t_r72', ('unpooler', 32): 'unpooler32_r144'}
    SK2_K = {'pooler': 8192, 'unpooler': 4096, 'o': 1024, 'qkv_gate': 8192, 'router': 8192}
    USE_SK2 = True
    WIDE_BF16 = False

    def _sk2_name(layer, m):
        return SK2_PICK[layer, _sk2_tokr(m)]

    def _sk2_tokr(m):
        return 8 if m <= 8 else 16 if m <= 16 else 32

    def _sk2_geom(cfg, tokr):
        name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
        hl = layer == 'router'
        tu = 2048 if hl else 768
        ups = WSK * UPW
        wby = NWR * WSK * UPW * NT * tu
        xby = ups * tokr * 128
        sst = (xby + wby + 1023) // 1024 * 1024
        nst = -(-(SK2_K[layer] // (ups * 64)) // CL)
        mt = 2 if tokr == 32 else 1
        toks = 16 * mt
        cp = R + 1
        nesc = 4 if not hl else 1
        rp = R + (40 - R % 32) % 32
        extra = 1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0) + 64 * 8 + 128
        cap_kb = SK2_DEFAULT_RING_CAP_KB
        tail = name.rsplit('_r', 1)
        if len(tail) == 2 and tail[1].isdigit():
            cap_kb = int(tail[1])
        ring = min(cap_kb * 1024, SK2_RING_SMEM_BUDGET_BYTES - extra)
        nstage = max(SK2_MIN_STAGES, min(SK2_MAX_STAGES, nst, ring // sst))
        return (hl, nstage)

    def _sk2_src(sm90):
        lines = []
        for ci, cfg in enumerate(SK2_CONFIGS):
            name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
            for tokr in (8, 16, 32):
                if SK2_PICK.get((layer, tokr)) != name:
                    continue
                hl, nstage = _sk2_geom(cfg, tokr)
                mt = 2 if tokr == 32 else 1
                ot = 'float' if hl else '__nv_bfloat16'
                lines.append(f'if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, {str(not hl).lower()}, {str(hl).lower()}, {(1 if mt == 2 and (not hl) and (nstage >= 4) and (NT == 4) else NACC)}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}')
        return SK2_SRC.replace('@@SK2_DISPATCH@@', '\n  '.join(lines))

    def sk2_tileunits(w):
        n, k = w.shape
        t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
        return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

    def sk2_compress(w):
        n, k = w.shape
        tu = sk2_tileunits(w)
        bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
        hi = bits >> 8
        low = bits & 255
        e71 = hi & 127
        sign = hi >> 7
        base, o = _exponent_window(e71)
        code = sign << 3 | o
        esc = _escapes(e71, base)
        if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
            return None
        T, U = (n // 8, k // 64)
        c8 = code.to(torch.uint8)
        w0 = c8[..., 0:4] | c8[..., 4:8] << 4
        w1 = c8[..., 8:12] | c8[..., 12:16] << 4
        codes = torch.cat([w0, w1], dim=-1)
        packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
        idx = esc.nonzero()
        dec_bits = ((sign << 7 | base + o) << 8 | low)[esc]
        wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
        wtrue = tu[esc].float()
        delta = wtrue - wdec
        if not bool((wdec + delta == wtrue).all()):
            return None
        lane, v = (idx[:, 2], idx[:, 3])
        rows = idx[:, 0] * 8 + (lane >> 2)
        cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
        wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
        return {'packed': packed, 'base4': base * BASE4_REPLICATE, 'rows': rows, 'cols': cols, 'wbits': wbits}
    CG_CONFIGS = {'qkv_gate': (2, 256), 'o': (2, 64), 'unpooler': (2, 128), 'pooler': (2, 512)}

    def cg_compress(w, rows_per_cta):
        n, k = w.shape
        bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
        hi, low = (bits >> 8, bits & 255)
        e71, sign = (hi & 127, hi >> 7)
        base, o = _exponent_window(e71)
        code = (sign << 3 | o).to(torch.uint8)
        esc = _escapes(e71, base)
        if int(esc.sum()) > n * k // MAX_ESCAPE_DENOMINATOR:
            return None
        g = code.view(n, k // 8, 8)
        C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
        L = low.to(torch.uint8).contiguous()
        rows, cols = esc.nonzero(as_tuple=True)
        dec = ((sign[rows, cols] << 7 | base + o[rows, cols]) << 8 | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
        wtrue = w[rows, cols].float()
        delta = (wtrue - dec).contiguous()
        if not bool((dec + delta == wtrue).all()):
            return None
        ncta = n // rows_per_cta
        cta = rows // rows_per_cta
        counts = torch.bincount(cta, minlength=ncta)
        pmax = int(counts.max()) + 1 if rows.numel() else 1
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
        tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
        tab[:, 0, 0] = counts.to(torch.int32)
        tab[cta, pos, 0] = (rows - cta * rows_per_cta << 16 | cols).to(torch.int32)
        tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
        return {'L': L, 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'base4': base * BASE4_REPLICATE}

    def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
        dev = tub.device
        U = tub.shape[1]
        ups = WSK * UPW
        ar = lambda v: torch.arange(v, device=dev)
        s = ar(U // ups).view(-1, 1, 1, 1, 1)
        c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
        w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
        uu = ar(UPW).view(1, 1, 1, -1, 1)
        nt = ar(NT).view(1, 1, 1, 1, -1)
        tile = c * (R // 8) + w // WSK * NT + nt
        unit = s * ups + w % WSK * UPW + uu
        return tub[tile, unit].contiguous()
    SK2_BALANCE = True
    SK2_BALANCE_LAYERS = {'qkv_gate'}

    def sk2_balance_perm(w, n_rows, R):
        wl = w[:n_rows]
        bits = wl.contiguous().view(torch.int16).to(torch.int32) & 65535
        e71 = bits >> 8 & 127
        base, _ = _exponent_window(e71)
        cnt = _escapes(e71, base).sum(1)
        G4 = 4
        tcnt = cnt.view(n_rows // G4, G4).sum(1)
        order = torch.argsort(tcnt, descending=True, stable=True)
        TB = R // G4
        nb = n_rows // R
        i = torch.arange(n_rows // G4, device=w.device)
        rnd, pos = (i // nb, i % nb)
        blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
        tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
        tperm[blk * TB + rnd] = order
        return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)

    def sk2_table_add_perm(tab, pmax, perm, R):
        ncta = tab.shape[0]
        pm2 = pmax + R // 2
        pm2 += pm2 % 2
        out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
        out[:, :pmax] = tab
        out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
        out[:, 0, 1] = pmax
        return (out.contiguous(), pm2)

    def sk2_table(comp, n_cfg, R):
        dev = comp['rows'].device
        rows, cols, delta = (comp['rows'], comp['cols'], comp['wbits'])
        keep = rows < n_cfg
        rows, cols, delta = (rows[keep], cols[keep], delta[keep])
        ncta = n_cfg // R
        cta = rows // R
        counts = torch.bincount(cta, minlength=ncta)
        pmax = int(counts.max().item()) + 1 if rows.numel() else 1
        pmax += pmax % 2
        order = torch.argsort(cta.long() * 65536 + cols.long())
        cta, rows, cols, delta = (cta[order], rows[order], cols[order], delta[order])
        start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
        start[1:] = torch.cumsum(counts, 0)
        slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
        tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
        tab[:, 0, 0] = counts.to(torch.int32)
        tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
        tab[cta, slot, 1] = delta.to(torch.int32)
        return (tab.contiguous(), pmax)

    def sk2_prepare(weights, state):
        state['sk2'] = {}
        dev = weights['o'].device
        shared = {}
        for ci, cfg in enumerate(SK2_CONFIGS):
            name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
            w = weights[layer]
            if layer == 'router':
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                T, U = (w.shape[0] // 8, w.shape[1] // 64)
                tub = torch.cat([sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024), sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
                stream = sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
                tab, pmax, b4 = (state['dummy'], 0, 0)
            else:
                perm = None
                if SK2_BALANCE and CL == 1 and (layer in SK2_BALANCE_LAYERS):
                    pkey = (layer, n_rows, R)
                    bal = state.setdefault('sk2_bal', {})
                    if pkey not in bal:
                        pr = sk2_balance_perm(w, n_rows, R)
                        bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
                    perm, comp = bal[pkey]
                    if comp is None:
                        perm = None
                if perm is None:
                    comp = state.setdefault('sk2_comp', {}).get(layer)
                    if comp is None:
                        comp = sk2_compress(w.contiguous())
                        state['sk2_comp'][layer] = comp
                if comp is None:
                    continue
                lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)
                if lkey not in shared:
                    tab, pmax = sk2_table(comp, n_rows, R)
                    if perm is not None:
                        tab, pmax = sk2_table_add_perm(tab, pmax, perm, R)
                    shared[lkey] = (sk2_stream(comp['packed'], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
                stream, tab, pmax = shared[lkey]
                b4 = comp['base4']
            state['sk2'][name] = (ci, stream, tab, pmax, b4, n_rows)
        state.pop('sk2_comp', None)
        state.pop('sk2_bal', None)

    def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
        name = _sk2_name(layer, m)
        ci, stream, tab, pmax, b4, n_rows = state['sk2'][name]
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state['dummy'] if dbg is None else dbg)
        return out

    def _mt_key(m):
        return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8

    def _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg):
        key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
        if key not in state['streams']:
            state['streams'][key] = build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
        ckey = (name, splits, rgc, wsn, ks, n_cfg)
        if ckey not in state['cnt']:
            state['cnt'][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        if comp and (name, splits, rgc, n_cfg) not in state['tabs']:
            state['tabs'][name, splits, rgc, n_cfg] = build_patch_table(c, n_cfg, kk, splits, rgc)

    def prepare(weights):
        _get_ext()
        cut_thread = None
        if CUTLASS_LAYERS and torch.cuda.get_device_capability()[0] >= 9 and (_cut_ext is None) and (_cut_err is None):
            cut_thread = threading.Thread(target=_build_cutlass, daemon=True)
            cut_thread.start()
        dev = weights['qkv_gate'].device
        sm90_ = torch.cuda.get_device_capability()[0] >= 9
        old_paths = not (sm90_ and USE_SK2)
        state = {'raw': {}, 'cnt': {}, 'comp': {}, 'mid_cnt': {}, 'streams': {}, 'tabs': {}, 'base4': {}}
        state['dummy'] = torch.zeros(2, dtype=torch.int32, device=dev)
        ws_floats = 0
        for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
            mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
            ws_floats = max(ws_floats, splits * mmax * WEIGHT_ROWS[lname])
        for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
            ws_floats = max(ws_floats, splits * mm * WEIGHT_ROWS[lname])
        state['ws_shared'] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
        gemm_floats = 0
        for (lname, bn), (nwg, splits, stages) in GEMM_CONFIGS.items():
            gemm_floats = max(gemm_floats, WEIGHT_ROWS[lname] // (64 * nwg) * splits * (nwg * 128) * (bn // 2))
        for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
            gemm_floats = max(gemm_floats, nz * (WEIGHT_ROWS[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
        state['mid_ws_shared'] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
        for name, w in weights.items():
            if name == 'router':
                hi = w.to(torch.bfloat16)
                lo = (w - hi.float()).to(torch.bfloat16)
                state['router_hi_t'] = hi.t().contiguous()
                state['router_f32'] = w.float().contiguous()
                state['router_lo_t'] = lo.t().contiguous()
                state['router_cat'] = torch.cat([hi, lo], dim=1).contiguous()
                state['rk_zc'] = torch.zeros(8, dtype=torch.int32, device=w.device)
                src = torch.stack([pack_fragments(hi), pack_fragments(lo)], dim=2).contiguous()
                comp, kk = (False, w.shape[1])
                c = None
                nrg_r = w.shape[0] // 16
                u_all = w.shape[1] // 64
                t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
                nwg_r = WIDE_CONFIGS['router', 128, 1][0]
                t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
                del t
                for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                    if lname == 'router':
                        state['cnt']['router', 'wide', tok, nz] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
            else:
                w = w.contiguous()
                state['raw'][name] = w
                if name in CG_CONFIGS:
                    wc = w[:UNPOOLER_SLICE_ROWS] if name == 'unpooler' else w
                    cg = cg_compress(wc.contiguous(), CG_CONFIGS[name][0])
                    if cg is not None:
                        state.setdefault('cg', {})[name] = cg
                if name in TORCHT_LAYERS and sm90_:
                    state.setdefault('rawT', {})[name] = w.t().contiguous()
                c = pack_compressed(w) if name in COMPRESSED_LAYERS else None
                if c is not None:
                    src, comp = (c['packed'].transpose(0, 1).contiguous(), True)
                    state['base4'][name] = c['base4']
                    del c['packed']
                else:
                    src, comp = (pack_fragments(w), False)
                kk = w.shape[1]
            n = w.shape[0]
            state['comp'][name] = comp
            for (lname, mtk), (splits, rgc, wsn, ks) in TMA_CONFIGS.items():
                if lname != name or not old_paths:
                    continue
                n_cfg = UNPOOLER_SLICE_ROWS if name == 'unpooler' and mtk <= 1 else n
                _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
            if comp and old_paths:
                for (lname, mm), (splits, rgc, wsn, ks) in TMA_ALT.items():
                    if lname != name:
                        continue
                    n_cfg = UNPOOLER_SLICE_ROWS if name == 'unpooler' and mm <= 8 else n
                    _ensure_skinny_stream(state, name, src, comp, c, kk, n, dev, splits, rgc, wsn, ks, n_cfg)
            for (lname, tok, nz), (nwg, splits, stages) in WIDE_CONFIGS.items():
                if lname != name or not comp or (not (old_paths or WIDE_BF16)):
                    continue
                rgc = 4 * nwg
                key = (name, 0, rgc, 1, 4, n)
                if key not in state['streams']:
                    state['streams'][key] = build_stream(src, comp, n, kk, splits, rgc, 1, 4)
                if (name, splits, rgc, n) not in state['tabs']:
                    state['tabs'][name, splits, rgc, n] = build_patch_table(c, n, kk, splits, rgc)
                state['cnt'][name, 'wide', tok, nz] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
            del src
            state['mid_cnt'][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
        state['sm90'] = sm90_
        state['nsm'] = torch.cuda.get_device_properties(dev).multi_processor_count
        state['old_paths'] = old_paths
        sk2_prepare(weights, state)
        if cut_thread is not None:
            cut_thread.join(timeout=CUTLASS_BUILD_TIMEOUT)
            if cut_thread.is_alive():
                print(f'[okc] CUTLASS route off: build still running after {CUTLASS_BUILD_TIMEOUT} s', file=sys.stderr)
        if _cut_ext is not None and (cut_thread is None or not cut_thread.is_alive()):
            state['cut_ws'] = torch.zeros(1 << 20, dtype=torch.uint8, device=dev)
            state['cut_layers'] = set(CUTLASS_LAYERS) & set(state['raw'])
        elif _cut_err is not None:
            print(f'[okc] CUTLASS route off: {_cut_err}', file=sys.stderr)
        _selftest(weights, state)
        _autotune(weights, state)
        torch.cuda.empty_cache()
        return state
    ROUTE_BF16 = [(32, 'skinny'), (256, 'wide')]
    WIDE_SM80_TEST = False
    ROUTE_ROUTER = [(32, 'skinny'), (256, 'wide')]

    def _route(layer, m, sm90):
        for mmax, r in ROUTE_ROUTER if layer == 'router' else ROUTE_BF16:
            if m <= mmax:
                return r
        return 'torch'
    USE_RK = True

    def _route_key(layer, m, route):
        if route == 'sk2':
            return (layer, route, _sk2_name(layer, m), _sk2_tokr(m))
        if route == 'skinny':
            return (layer, route, _mt_key(m))
        if route == 'wide':
            return (layer, route) + _wide_key(m)
        if route == 'rk':
            return (layer, route, (m + 63) // 64)
        return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)
    SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)

    def _selftest(weights, state):
        state['disabled'] = set()
        g = torch.Generator(device=weights['o'].device)
        g.manual_seed(SELFTEST_SEED)
        for layer, w in weights.items():
            n, k = w.shape
            for m in SELFTEST_M:
                if _PRUNE and _TABLE.get('%s:%d' % (layer, m), _DEFAULT) != 'vjeux':
                    continue
                nn = UNPOOLER_SLICE_ROWS if layer == 'unpooler' and m <= 8 else n
                x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
                ref = x.double() @ w[:nn].double().T
                if layer != 'router':
                    ref = ref.to(torch.bfloat16).double()
                tol = 2e-05 if layer == 'router' else 0.005
                for ch in _candidates(layer, m, state):
                    if ch[0] == 'torch':
                        continue
                    key = ('skinny_alt', layer, m) if ch[0] == 'skinny' and ch[2][0] == 'alt' else _route_key(layer, m, ch[0])
                    try:
                        out = _run(ch, x, layer, m, nn, k, state).double()
                        torch.cuda.synchronize()
                        err = ((out - ref).norm() / ref.norm()).item()
                    except RuntimeError as e:
                        err = float('inf')
                        print(f'[okc] selftest {layer} m={m} {ch[0]}: {e}', file=sys.stderr)
                    if not err < tol:
                        state['disabled'].add(key)
                        print(f'[okc] selftest {layer} m={m} {ch[0]}: rel err {err:.3e} -> disabled', file=sys.stderr)

    def _run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
        splits, rg, wsn, ks = cfg
        mtk = _mt_key(m)
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        stream = state['streams'][layer, 0 if wsn == 1 else splits, rg, wsn, ks, n]
        cnt = state['cnt'][layer, splits, rg, wsn, ks, n]
        fn = _get_ext().skinny_tma_a
        if state['comp'][layer]:
            tab, pmax = state['tabs'][layer, splits, rg, n]
            fn(stream, x, out, state['ws_shared'], cnt, tab, pmax, state['base4'][layer], m, n, k, k, splits, max(mtk, 1), rg, wsn, 1, WEIGHT_ROWS[layer] // 16, ks, dg)
        else:
            fn(stream, x, out, state['ws_shared'], cnt, state['dummy'], 2, 0, m, n, k, k, splits, max(mtk, 1), rg, wsn, 0, WEIGHT_ROWS[layer] // 16, ks, dg)
        return out

    def _run_wide(x, layer, m, n, k, state):
        tok, nz = _wide_key(m)
        nwg, splits, _ = WIDE_CONFIGS[layer, tok, nz]
        rgc = 4 * nwg
        if layer == 'router':
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            tab, pmax, b4 = (state['dummy'], 0, 0)
        else:
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            (tab, pmax), b4 = (state['tabs'][layer, splits, rgc, n], state['base4'][layer])
        wst = state['router_cat'] if layer == 'router' else state['streams'][layer, 0, rgc, 1, 4, n]
        _get_ext().wide(wst, x, out, state['mid_ws_shared'], state['cnt'][layer, 'wide', tok, nz], tab, pmax, b4, m, n, k, splits, nwg, tok)
        return out

    def _run_gemm(x, layer, m, n, k, state):
        bn = 64 if m <= 64 else 128 if m <= 128 else 256
        nwg, splits, _ = GEMM_CONFIGS[layer, bn]
        out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
        w = state['router_cat'] if layer == 'router' else state['raw'][layer]
        _get_ext().gemm90(w, state['dummy'], x, out, state['mid_ws_shared'], state['mid_cnt'][layer], m, n, w.shape[1], k, splits, nwg, bn, 0)
        return out

    def _run_torch(x, layer, m, n, k, state):
        if layer == 'router':
            acc = torch.mm(x, state['router_hi_t'], out_dtype=torch.float32)
            acc += torch.mm(x, state['router_lo_t'], out_dtype=torch.float32)
            return acc
        return F.linear(x, state['raw'][layer][:n])

    def _run(choice, x, layer, m, n, k, state):
        kind = choice[0]
        if kind == 'skinny':
            return _run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
        if kind == 'wide':
            return _run_wide(x, layer, m, n, k, state)
        if kind == 'sk2':
            return _run_sk2(x, layer, m, n, k, state)
        if kind == 'gemm':
            return _run_gemm(x, layer, m, n, k, state)
        if kind == 'gq':
            return _run_gq(x, layer, m, n, k, state)
        if kind == 'gqx':
            return _run_gqx(x, layer, m, n, k, state)
        if kind == 'cgemv':
            cg = state['cg'][layer]
            rows, nth = CG_CONFIGS[layer]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_ext().cgemv(cg['L'], cg['C'], x, cg['tab'], cg['pmax'], out, cg['base4'], rows, nth)
            return out
        if kind == 'sgemv':
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_ext().sgemv(state['raw'][layer], x, out, n)
            return out
        if kind == 'rgemv':
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_ext().rgemv(state['router_f32'], x, out, m)
            return out
        if kind == 'cutlass':
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _cut_ext.cut_gemm(state['raw'][layer], x, out, state['cut_ws'])
            return out
        if kind == 'rk':
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_ext().rk(state['router_cat'], x, out, _rk_splits(m, state['nsm']), state['rk_zc'])
            return out
        if kind == 'torchT':
            return torch.mm(x, state['rawT'][layer])
        return _run_torch(x, layer, m, n, k, state)
    RK_SPLITS = {1: 16, 2: 16, 3: 10, 4: 8}

    def _rk_splits(m, nsm=132):
        ntt = (m + 63) // 64
        return max(1, min(RK_SPLITS[ntt], nsm // (4 * ntt)))

    def _static_choice(layer, m, state):
        route = _route(layer, m, state['sm90'])
        if not state.get('old_paths', True):
            if route == 'skinny':
                route = 'sk2' if _sk2_name(layer, m) in state.get('sk2', {}) and _route_key(layer, m, 'sk2') not in state.get('disabled', ()) else 'torch'
            elif route == 'wide' and layer != 'router' and (not WIDE_BF16):
                route = 'torch'
        if route != 'torch' and _route_key(layer, m, route) in state.get('disabled', ()):
            route = 'gemm' if layer == 'router' and route == 'wide' and state['sm90'] and (_route_key(layer, m, 'gemm') not in state['disabled']) else 'torch'
        if route == 'skinny':
            mtk = _mt_key(m)
            return ('skinny', TMA_CONFIGS[layer, mtk], (layer, mtk))
        return (route,)

    def _candidates(layer, m, state):
        c = [_static_choice(layer, m, state)]
        if c[0][0] == 'skinny' and (layer, m) in TMA_ALT and (('skinny_alt', layer, m) not in state['disabled']):
            c.append(('skinny', TMA_ALT[layer, m], ('alt', layer, m)))
        if c[0][0] == 'wide' and layer == 'router' and state['sm90'] and (_route_key(layer, m, 'gemm') not in state['disabled']):
            c.append(('gemm',))
        if m <= 32 and c[0][0] != 'sk2' and (_sk2_name(layer, m) in state.get('sk2', {})) and (_route_key(layer, m, 'sk2') not in state['disabled']):
            c.insert(0, ('sk2',))
        if USE_GQ and state['sm90'] and (32 < m <= 256) and (layer != 'router') and ((layer, _gq_bn(m)) in GQ_CONFIGS) and (_route_key(layer, m, 'gq') not in state['disabled']):
            c.insert(0, ('gq',))
        if USE_GQX and state['sm90'] and (32 < m <= 256) and (layer != 'router') and ((layer, _gqx_bn(m)) in GQX_CONFIGS) and (_route_key(layer, m, 'gqx') not in state['disabled']):
            c.insert(0, ('gqx',))
        if layer == 'router' and m == 1 and ('router_f32' in state):
            c.insert(0, ('rgemv',))
        if USE_RK and layer == 'router' and (32 < m <= 256) and state['sm90'] and ('rk_zc' in state) and (state.get('nsm', 0) >= 16) and (_route_key(layer, m, 'rk') not in state['disabled']):
            c.insert(0, ('rk',))
        if layer == 'unpooler' and m == 1:
            c.insert(0, ('sgemv',))
        if m == 1 and layer in state.get('cg', {}) and (_route_key(layer, m, 'cgemv') not in state['disabled']):
            c.insert(0, ('cgemv',))
        if layer in TORCHT_LAYERS and 32 < m <= 256 and (layer in state.get('rawT', {})):
            c.append(('torchT',))
        if 128 < m <= 256 and layer in state.get('cut_layers', ()) and (_cut_ext is not None) and (_route_key(layer, m, 'cutlass') not in state['disabled']):
            c.append(('cutlass',))
        if c[-1][0] != 'torch' and all((ch[0] != 'torch' for ch in c)):
            c.append(('torch',))
        return c
    AUTOTUNE = True
    TUNE_M = (1, 16, 32, 8, 128, 256)

    def _autotune(weights, state):
        state['choice'] = {}
        if not AUTOTUNE:
            return
        dev = weights['o'].device
        flush = torch.ones(L2_FLUSH_ROWS, 1024, dtype=torch.float32, device=dev)
        sink = torch.empty(flush.shape[1], dtype=torch.float32, device=dev)
        g = torch.Generator(device=dev)
        g.manual_seed(AUTOTUNE_SEED)
        reps = AUTOTUNE_REPS
        for m in TUNE_M:
            for layer, w in weights.items():
                if _PRUNE and _TABLE.get('%s:%d' % (layer, m), _DEFAULT) != 'vjeux':
                    continue
                n = UNPOOLER_SLICE_ROWS if layer == 'unpooler' and m <= 8 else w.shape[0]
                k = w.shape[1]
                cands = _candidates(layer, m, state)
                pin = [c for c in cands if c[0] == AR_PIN.get((layer, m))]
                if pin:  # AR-PIN (claude-projnext-h 11-04): fixed pick, no prepare-time coin flip (#4885: 1 of 6 processes picked sgemv)
                    state['choice'][layer, m] = pin[0]
                    print(f'[okc] pin {layer} m={m} -> {pin[0][0]}', file=sys.stderr)
                    continue
                if len(cands) < 2:
                    continue
                x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
                graphs = []
                for ch in cands:
                    _run(ch, x, layer, m, n, k, state)
                    torch.cuda.synchronize()
                    gr = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gr):
                        _run(ch, x, layer, m, n, k, state)
                    graphs.append(gr)
                evs = []
                for r in range(reps):
                    order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
                    for i in order:
                        torch.sum(flush, dim=0, out=sink)
                        e0 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        e0.record()
                        graphs[i].replay()
                        e1.record()
                        evs.append((i, e0, e1))
                torch.cuda.synchronize()
                per = [[] for _ in cands]
                for i, e0, e1 in evs:
                    per[i].append(e0.elapsed_time(e1))
                med = [sorted(v)[len(v) // 2] for v in per]
                best = min(range(len(cands)), key=lambda i: med[i])
                state['choice'][layer, m] = cands[best]
                alt = [i for i in range(len(cands)) if cands[i][0] != 'cutlass']
                if alt:
                    state.setdefault('choice_alt', {})[layer, m] = cands[min(alt, key=lambda i: med[i])]
                state.setdefault('tune_log', []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
                del graphs
        del flush
        torch.cuda.synchronize()
        for layer, m, tl in state.get('tune_log', []):
            ch = state['choice'][layer, m]
            desc = ' '.join((f"{name}{('/' + 'x'.join(map(str, c[1])) if c[0] == 'skinny' else '')}={t}" for (name, t), c in zip(tl, _candidates(layer, m, state))))
            pick = ch[0] + ('/' + 'x'.join(map(str, ch[1])) if ch[0] == 'skinny' else '')
            print(f'[okc] tune {layer} m={m}: {desc} -> {pick}', file=sys.stderr)
        print(f"[okc] disabled: {sorted(state['disabled'])}", file=sys.stderr)

    def _nearby_choice(layer, m, state):
        tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
        if not tm:
            return None
        if tm == 256 and m != 256 and (layer != 'router'):
            return ('torch',)
        ch = state.get('choice', {}).get((layer, tm))
        if ch is None:
            return None
        if ch[0] == 'cutlass' and m != tm:
            ch = state.get('choice_alt', {}).get((layer, tm))
            if ch is None:
                return None
        if ch[0] == 'gq' and (layer, _gq_bn(m)) not in GQ_CONFIGS:
            return None
        return ch

    def kernel_fn(data, state):
        x = data['x']
        cfg = data['config']
        layer, m, n, k = (cfg['layer'], cfg['m'], cfg['n'], cfg['k'])
        choice = state.get('choice', {}).get((layer, m)) or _nearby_choice(layer, m, state) or _static_choice(layer, m, state)
        out = _run(choice, x, layer, m, n, k, state)
        return out
    return {'prepare': prepare, 'kernel_fn': kernel_fn, 'warm': _get_ext}
_NB_C12 = False

# _make_nb: attribution lines from the original factory, verbatim:
#   Two kernels from github.com/NathenFernandes/muse-bf16-proj submission.py @ 7385e5d (MIT, Copyright (c) 2026
def _make_nb():
    import torch
    from torch.utils.cpp_extension import load_inline
    _RT_CUDA = '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <algorithm>\n#define RD __device__ __forceinline__\nRD uint32_t routertail_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nRD void routertail_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b),"r"(n):"memory"); }\nRD void routertail_expect(uint32_t b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b),"r"(n):"memory"); }\nRD void routertail_wait(uint32_t b, int ph) {\n  asm volatile("{ .reg .pred p; wait: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(b),"r"(ph):"memory");\n}\nRD void routertail_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" :::"memory"); }\nRD uint32_t routertail_map(uint32_t a, int r) { uint32_t b; asm("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(b):"r"(a),"r"(r));return b; }\nRD void routertail_push(uint32_t d, float4 v, uint32_t b) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" ::"r"(d),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");\n}\nRD float4 routertail_pull(uint32_t d) {\n  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(d):"memory");return v;\n}\nRD void routertail_add(float4& a,float4 b) { a.x+=b.x;a.y+=b.y;a.z+=b.z;a.w+=b.w; }\nRD uint64_t routertail_desc(uint32_t a) { return (uint64_t)((a&0x3ffff)>>4)|((uint64_t)64<<32)|((uint64_t)1<<62); }\nRD void routertail_tma(uint32_t dst, const void* tm, int k,int r,uint32_t bar) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2,%3}], [%4];" ::"r"(dst),"l"(tm),"r"(k),"r"(r),"r"(bar):"memory");\n}\n\ntemplate<int MT,int S,int WK>\n__global__ __launch_bounds__(WK*32) void routertail_small_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m) {\n  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;\n  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;\n  const int gw=(rank*16+row/16)*WK+warp;\n  extern __shared__ __align__(16) unsigned char sm[];\n  float4* recv=(float4*)sm;\n  float4* part=recv+PARTS*OWN;\n  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);\n  int4 w[KU][8];uint4 xx[KU][MT][2];\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n#pragma unroll\n    for(int j=0;j<8;j++) {\n      const int4* p=wp+((k*(16*S*WK)+gw)*8+j)*32+lane;\n      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j].x),"=r"(w[k][j].y),"=r"(w[k][j].z),"=r"(w[k][j].w):"l"(p));\n    }\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;\n#pragma unroll\n      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));\n    }\n  }\n  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}\n  __syncthreads();\n  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");\n  float c[2][MT][4]={};\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};\n#pragma unroll\n      for(int q=0;q<4;q++) {\n#pragma unroll\n        for(int h=0;h<2;h++) {\n          const int4 a=w[k][q+h*4];\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b[2*q]),"r"(b[2*q+1]));\n        }\n      }\n    }\n  }\n#pragma unroll\n  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);\n  __syncthreads();\n  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");\n  if(tid<NI) {\n    float4 sum=make_float4(0,0,0,0);\n#pragma unroll\n    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);\n    const int dst=tid/OWN,local=tid%OWN;\n    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));\n  }\n\n  if(rank<P && tid<OWN) {\n    routertail_wait(rb,0);\n    float4 sum=make_float4(0,0,0,0);\n#pragma unroll\n    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);\n    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);\n    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}\n    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}\n  }\n\n}\n\ntemplate<int MT,int S,int WK>\nint routertail_small_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query) {\n  auto fn=routertail_small_kernel<MT,S,WK>;\n  constexpr int bytes=(S*1/4+WK)*MT*512+16;\n  static bool configured=false;\n  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}\n  if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}\n  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;\n  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;\n  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m);\n}\nint routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {\n#define RSM(S,W) if(s==S && wk==W) {if(m<=8)return routertail_small_t<1,S,W>(w,x,out,m,stream,query);if(m<=16)return routertail_small_t<2,S,W>(w,x,out,m,stream,query);if(m<=32)return routertail_small_t<4,S,W>(w,x,out,m,stream,query);}\nRSM(8,8) RSM(16,8) RSM(16,4)\nreturn -99;\n}\n\n// ---- c12: the same kernel on lossless 12-bit planes (hi and lo BF16 of the FP32 router): per (16 rows x 64 k) warp tile and\n// plane the lane reads 3 x 16 B (2 low-byte words groups + 1 nibble group) instead of 4 x 16 B; exact escape corrections in an\n// extra warp. Plane layout [ku][S][16][WK][h][part 0..2][lane] int4; nibble = sign | (exp7 - base) (3 bits), 4 per byte pair.\nRD void rt12_decode8(uint32_t l0, uint32_t l1, uint32_t nw, uint32_t b4, uint32_t* r) {\n  const uint32_t ha = ((nw & 0x07070707u) + b4) | ((nw << 4) & 0x80808080u);\n  const uint32_t hb = (((nw >> 4) & 0x07070707u) + b4) | (nw & 0x80808080u);\n  r[0] = __byte_perm(l0, ha, 0x5140); r[1] = __byte_perm(l0, ha, 0x7362);\n  r[2] = __byte_perm(l1, hb, 0x5140); r[3] = __byte_perm(l1, hb, 0x7362);\n}\ntemplate<int MT,int S,int WK>\n__global__ __launch_bounds__(WK*32) void routertail_c12_kernel(const int4* wp,const __nv_bfloat16* x,float* out,int m,const unsigned* etab,uint32_t bqh,uint32_t bql) {\n  constexpr int KU=128/S/WK, NI=MT*32, P=4, OWN=NI/P, PARTS=S*1;\n  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,rank=blockIdx.x%S,row=blockIdx.x/S*16;\n  const int gw=(rank*16+row/16)*WK+warp;\n  extern __shared__ __align__(16) unsigned char sm[];\n  float4* recv=(float4*)sm;\n  float4* part=recv+PARTS*OWN;\n  const uint32_t rb=routertail_smem(sm+(PARTS*OWN+WK*NI)*16);\n  int4 w[KU][2][3];uint4 xx[KU][MT][2];\n  const unsigned eword=lane<16?__ldg(etab+(size_t)(blockIdx.x*WK+warp)*16+lane):0u;   // [cta][warp][16]: word 0 = count, then entries\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n#pragma unroll\n    for(int j=0;j<6;j++) {\n      const int4* p=wp+((k*(16*S*WK)+gw)*6+j)*32+lane;\n      asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];":"=r"(w[k][j/3][j%3].x),"=r"(w[k][j/3][j%3].y),"=r"(w[k][j/3][j%3].z),"=r"(w[k][j/3][j%3].w):"l"(p));\n    }\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      const __nv_bfloat16* p=x+min(n*8+(lane>>2),m-1)*8192+((rank*WK+warp)*KU+k)*64+(lane&3)*16;\n#pragma unroll\n      for(int h=0;h<2;h++) asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(xx[k][n][h].x),"=r"(xx[k][n][h].y),"=r"(xx[k][n][h].z),"=r"(xx[k][n][h].w):"l"(p+h*8));\n    }\n  }\n  if(rank<P && tid==0) {routertail_init(rb,1);asm volatile("fence.proxy.async.shared::cta;" :::"memory");}\n  __syncthreads();\n  if(rank<P && tid==0) {routertail_expect(rb,PARTS*OWN*16);asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");}\n  asm volatile("barrier.cluster.arrive.relaxed.aligned;" :::"memory");\n  float c[2][MT][4]={};\n  const int ecnt=__shfl_sync(0xffffffffu,(int)eword,0);\n  const uint32_t b4h=bqh*0x01010101u,b4l=bql*0x01010101u;\n#pragma unroll\n  for(int k=0;k<KU;k++) {\n    uint32_t a[2][4][4];\n#pragma unroll\n    for(int h=0;h<2;h++) {\n      const uint32_t b4=h?b4l:b4h;\n      rt12_decode8(w[k][h][0].x,w[k][h][0].y,w[k][h][2].x,b4,a[h][0]);\n      rt12_decode8(w[k][h][0].z,w[k][h][0].w,w[k][h][2].y,b4,a[h][1]);\n      rt12_decode8(w[k][h][1].x,w[k][h][1].y,w[k][h][2].z,b4,a[h][2]);\n      rt12_decode8(w[k][h][1].z,w[k][h][1].w,w[k][h][2].w,b4,a[h][3]);\n    }\n    // exact escapes: overwrite the mis-decoded element with the true BF16 (entry: lane 0-4, q 5-6, reg 7-8, half 9, h 10, k 11, bits 16-31)\n    for(int e=0;e<ecnt;e++) {\n      const unsigned en=__shfl_sync(0xffffffffu,(int)eword,e+1);\n      if(((en>>11)&1)!=(unsigned)k && KU>1) continue;\n      if((int)(en&31)!=lane) continue;\n      const int q=(en>>5)&3,rg=(en>>7)&3,hf=(en>>9)&1,hh=(en>>10)&1;\n      const uint32_t sh=hf*16,msk=0xFFFFu<<sh,val=(en>>16)<<sh;\n#pragma unroll\n      for(int hq=0;hq<2;hq++)\n#pragma unroll\n        for(int qq=0;qq<4;qq++)\n#pragma unroll\n          for(int rr=0;rr<4;rr++)\n            if(hq==hh && qq==q && rr==rg) a[hq][qq][rr]=(a[hq][qq][rr]&~msk)|val;\n    }\n#pragma unroll\n    for(int n=0;n<MT;n++) {\n      uint32_t b[8]={xx[k][n][0].x,xx[k][n][0].y,xx[k][n][0].z,xx[k][n][0].w,xx[k][n][1].x,xx[k][n][1].y,xx[k][n][1].z,xx[k][n][1].w};\n#pragma unroll\n      for(int q=0;q<4;q++) {\n#pragma unroll\n        for(int h=0;h<2;h++) {\n          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n                       :"+f"(c[h][n][0]),"+f"(c[h][n][1]),"+f"(c[h][n][2]),"+f"(c[h][n][3]):"r"(a[h][q][0]),"r"(a[h][q][1]),"r"(a[h][q][2]),"r"(a[h][q][3]),"r"(b[2*q]),"r"(b[2*q+1]));\n        }\n      }\n    }\n  }\n#pragma unroll\n  for(int n=0;n<MT;n++) part[warp*NI+n*32+lane]=make_float4(c[0][n][0]+c[1][n][0],c[0][n][1]+c[1][n][1],c[0][n][2]+c[1][n][2],c[0][n][3]+c[1][n][3]);\n  __syncthreads();\n  asm volatile("barrier.cluster.wait.acquire.aligned;" :::"memory");\n  if(tid<NI) {\n    float4 sum=make_float4(0,0,0,0);\n#pragma unroll\n    for(int k=0;k<WK;k++) routertail_add(sum,part[k*NI+tid]);\n    const int dst=tid/OWN,local=tid%OWN;\n    routertail_push(routertail_map(routertail_smem(recv+rank*OWN+local),dst),sum,routertail_map(rb,dst));\n  }\n\n  if(rank<P && tid<OWN) {\n    routertail_wait(rb,0);\n    float4 sum=make_float4(0,0,0,0);\n#pragma unroll\n    for(int k=0;k<PARTS;k++) routertail_add(sum,recv[k*OWN+tid]);\n    const int v=rank*OWN+tid,ln=v%32,tok=(v/32)*8+(ln&3)*2,wr=row+(ln>>2);\n    if(tok<m){out[tok*256+wr]=sum.x;out[tok*256+wr+8]=sum.z;}\n    if(tok+1<m){out[(tok+1)*256+wr]=sum.y;out[(tok+1)*256+wr+8]=sum.w;}\n  }\n}\ntemplate<int MT,int S,int WK>\nint routertail_c12_t(int64_t w,int64_t x,int64_t out,int m,int64_t etab,int bqh,int bql,int64_t stream) {\n  auto fn=routertail_c12_kernel<MT,S,WK>;\n  constexpr int bytes=(S*1/4+WK)*MT*512+16;\n  static bool configured=false;\n  if(!configured){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);configured=true;}\n  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(16*S);cfg.blockDim=dim3(WK*32);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;\n  cudaLaunchAttribute at;at.id=cudaLaunchAttributeClusterDimension;at.val.clusterDim={S,1,1};cfg.attrs=&at;cfg.numAttrs=1;\n  return (int)cudaLaunchKernelEx(&cfg,fn,(const int4*)w,(const __nv_bfloat16*)x,(float*)out,m,(const unsigned*)etab,(uint32_t)bqh,(uint32_t)bql);\n}\nint routertail_c12(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t etab,int bqh,int bql,int64_t stream) {\n#define RSC(S,W) if(s==S && wk==W) {if(m<=8)return routertail_c12_t<1,S,W>(w,x,out,m,etab,bqh,bql,stream);if(m<=16)return routertail_c12_t<2,S,W>(w,x,out,m,etab,bqh,bql,stream);if(m<=32)return routertail_c12_t<4,S,W>(w,x,out,m,etab,bqh,bql,stream);}\nRSC(8,8) RSC(16,8) RSC(16,4)\nreturn -99;\n}\n'
    _OL_CUDA = '\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#define OD __device__ __forceinline__\nOD uint32_t ol_addr(void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nOD void ol_wait(uint32_t b,int ph) {\n  asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph) : "memory");\n}\nOD void ol_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b) : "memory"); }\nOD uint64_t ol_desc(uint32_t a) { return uint64_t((a&0x3ffff)>>4) | (uint64_t(64)<<32) | (uint64_t(1)<<62); }\nOD void ol_tma(uint32_t d,const void* map,int row,int kb,uint32_t b,uint64_t p) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p) : "memory");\n}\nOD void ol_mma128(float* a,uint64_t w,uint64_t x) {\n          asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),"+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]),"+f"(a[32]),"+f"(a[33]),"+f"(a[34]),"+f"(a[35]),"+f"(a[36]),"+f"(a[37]),"+f"(a[38]),"+f"(a[39]),"+f"(a[40]),"+f"(a[41]),"+f"(a[42]),"+f"(a[43]),"+f"(a[44]),"+f"(a[45]),"+f"(a[46]),"+f"(a[47]),"+f"(a[48]),"+f"(a[49]),"+f"(a[50]),"+f"(a[51]),"+f"(a[52]),"+f"(a[53]),"+f"(a[54]),"+f"(a[55]),"+f"(a[56]),"+f"(a[57]),"+f"(a[58]),"+f"(a[59]),"+f"(a[60]),"+f"(a[61]),"+f"(a[62]),"+f"(a[63]) : "l"(w),"l"(x));\n        }\n\ntemplate<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int U=1>\n__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0)) void ol_projection(\n    const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,\n    const uint8_t* w,__nv_bfloat16* out,int m) {\n  constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;\n  constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);\n  extern __shared__ __align__(1024) uint8_t sm[];\n  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;\n  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;\n  uint64_t pw,px;\n  if constexpr(HINT) {\n    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));\n    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));\n  } else {\n    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;\n  }\n  auto load=[&](int i) {\n    int s=i%ST;\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB) : "memory");\n    if constexpr(PACK==1) {\n      const uint8_t* src=w+((long)nt*IT+i)*AB;\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw) : "memory");\n    } else if constexpr(PACK==2) ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);\n    else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);\n    ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);\n  };\n  if(tid==((PIPE&2)?CT:0)) {\n    #pragma unroll\n    for(int s=0;s<ST;s++) {\n      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");\n      if constexpr(PIPE&2) asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW) : "memory");\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    #pragma unroll\n    for(int i=0;i<ST && i<IT;i++) load(i);\n  }\n  __syncthreads();\n  if((PIPE&2) && tid>=CT) {\n    if(tid==CT) {\n      if constexpr(U==8) {\n        static_assert(ST==4 && IT==8);\n        ol_wait(empty+0*8,0);load(4);\n        ol_wait(empty+1*8,0);load(5);\n        ol_wait(empty+2*8,0);load(6);\n        ol_wait(empty+3*8,0);load(7);\n      } else {\n        #pragma unroll U\n        for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}\n      }\n    }\n  } else {\n    float a[BN/2];\n    #pragma unroll\n    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");\n    if constexpr(U==8) {\n      static_assert(ST==4 && IT==8);\n      auto step=[&]<int I>() {\n        constexpr int i=I;\n\n      int s=i%ST;\n      ol_wait(full+s*8,(i/ST)&1);\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n      #pragma unroll\n      for(int kk=0;kk<BK/16;kk++) {\n        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);\n        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);\n        if constexpr(BN==128) ol_mma128(a,aw,ax);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      int done=i-((PIPE&1)?1:0);\n      if(done>=0 && done+ST<IT && tid%128==0) {\n        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);\n        else load(done+ST);\n      }\n\n      };\n      step.template operator()<0>();step.template operator()<1>();\n      step.template operator()<2>();step.template operator()<3>();\n      step.template operator()<4>();step.template operator()<5>();\n      step.template operator()<6>();step.template operator()<7>();\n    } else {\n    #pragma unroll U\n    for(int i=0;i<IT;i++) {\n      int s=i%ST;\n      ol_wait(full+s*8,(i/ST)&1);\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n      #pragma unroll\n      for(int kk=0;kk<BK/16;kk++) {\n        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);\n        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);\n        if constexpr(BN==128) ol_mma128(a,aw,ax);\n      }\n      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n      if constexpr(PIPE&1) asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n      #pragma unroll\n      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n      int done=i-((PIPE&1)?1:0);\n      if(done>=0 && done+ST<IT && tid%128==0) {\n        if constexpr(PIPE&2) ol_arrive(empty+(done%ST)*8);\n        else load(done+ST);\n      }\n    }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n    #pragma unroll\n    for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");\n    asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");\n    #pragma unroll\n    for(int j=0;j<BN/8;j++) {\n      __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);\n      __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);\n      int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);\n      uint32_t d=base+2*(cb*72+rb);\n      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");\n    }\n  }\n  __syncthreads();\n  for(int q=tid;q<T*(R/8);q+=TH) {\n    int token=q/(R/8),row=(q%(R/8))*8;\n    if(mt*T+token<m) *(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);\n  }\n}\n\nusing OLEncode=decltype(&cuTensorMapEncodeTiled);\nint ol_map(CUtensorMap* tm,const void* ptr,int rows,int box,int bk,bool tiled=false) {\n  static OLEncode encode=nullptr;\n  if(!encode) {\n    cudaDriverEntryPointQueryResult q;\n    auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);\n    if(rc!=cudaSuccess || !encode) return -100;\n  }\n  uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};\n  uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};\n  return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));\n}\ntemplate<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW,int U=1>\nint ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {\n  constexpr int T=BN*TW,R=PACK==2?32:64;\n  constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;\n  auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW,U>;\n  {\n    int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;\n  }\n  if(query) {cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}\n  CUtensorMap tw,tx;\n  int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;\n  rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;\n  fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);\n  return int(cudaGetLastError());\n}\nint ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query) {\n  switch(id) {case 0: return ol_launch_t<128,128,4,3,1,1,1>(x,w,out,m,stream,query);\ncase 1: return ol_launch_t<128,64,5,3,1,1,2>(x,w,out,m,stream,query);\ncase 2: return ol_launch_t<128,128,4,3,1,1,1,2>(x,w,out,m,stream,query);\ncase 3: return ol_launch_t<128,128,4,3,1,1,1,4>(x,w,out,m,stream,query);\ncase 4: return ol_launch_t<128,128,4,3,1,1,1,8>(x,w,out,m,stream,query);\ndefault:return -99;}\n}\n'
    _CPP = '#include <stdint.h>\n#include <pybind11/pybind11.h>\nint routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);\nint routertail_c12(int64_t,int64_t,int64_t,int,int,int,int64_t,int,int,int64_t);\nint ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);\n'
    RT_CFG = {8: (16, 8), 16: (16, 8), 32: (16, 4)}
    OL_CFG = {128: 0}
    _ext = []
    _RT12_AT = _RT_CUDA.index('// ---- c12:')
    _RT_BASE, _RT12_SRC = (_RT_CUDA[:_RT12_AT], _RT_CUDA[_RT12_AT:])
    _CPP_BASE = _CPP.replace('int routertail_c12(int64_t,int64_t,int64_t,int,int,int,int64_t,int,int,int64_t);\n', '')

    def ext():
        global _NB_C12
        if not _ext:
            try:
                if not RT12:
                    raise RuntimeError('RT12 disabled')
                _ext.append(load_inline('okc_nb_v2', _CPP, cuda_sources=[_RT_CUDA, _OL_CUDA], functions=['routertail_small', 'ol_launch', 'routertail_c12'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False))
                _NB_C12 = True
            except Exception as error:
                print('RT12 off: %s' % str(error).splitlines()[-1][:200], flush=True)
                _NB_C12 = False
                _ext.append(load_inline('okc_nb_v1', _CPP_BASE, cuda_sources=[_RT_BASE, _OL_CUDA], functions=['routertail_small', 'ol_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True, with_pytorch_error_handling=False))
        return _ext[0]

    def _rt_pack(w, s, wk):
        hi = w.to(torch.bfloat16)
        lo = (w - hi.float()).to(torch.bfloat16)

        def units(v):
            v = v.view(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
            return v.permute(0, 1, 3, 2, 4)
        data = torch.cat([units(hi), units(lo)], dim=2).contiguous()
        ku = 128 // s // wk
        return data.view(16, s, wk, ku, 8, 32, 8).permute(3, 1, 0, 2, 4, 5, 6).contiguous()
    RT12 = False
    RT12_CAP = 16

    def _rt12_pack(r, s, wk):
        dev = r.device
        hi = r.to(torch.bfloat16)
        lo = (r - hi.float()).to(torch.bfloat16)
        ku = 128 // s // wk

        def tr(v):
            return v.reshape(16, 2, 8, 128, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(16, 128, 32, 4, 8)
        idr = tr(torch.arange(256, device=dev, dtype=torch.int32)[:, None].expand(256, 8192).contiguous())
        idk = tr(torch.arange(8192, device=dev, dtype=torch.int32)[None, :].expand(256, 8192).contiguous())
        planes, bases, ents = ([], [], [])
        lanei = torch.arange(32, device=dev).view(1, 1, 32, 1, 1).expand(16, 128, 32, 4, 8)
        qi = torch.arange(4, device=dev).view(1, 1, 1, 4, 1).expand(16, 128, 32, 4, 8)
        ii = torch.arange(8, device=dev).view(1, 1, 1, 1, 8).expand(16, 128, 32, 4, 8)
        for h, v in enumerate((hi, lo)):
            bits = tr(v.contiguous().view(torch.int16).reshape(256, 8192)).int() & 65535
            low, hib = (bits & 255, bits >> 8)
            mag, sg = (hib & 127, hib >> 7)
            cnt = torch.bincount(mag.flatten(), minlength=128).cpu()
            win = [int(cnt[b:b + 8].sum()) for b in range(121)]
            b0 = max(range(121), key=lambda b: win[b])
            esc = (mag < b0) | (mag > b0 + 7)
            nib = ((mag - b0).clamp(0, 7) | sg << 3).long()
            lw = low.reshape(16, 128, 32, 8, 4).long()
            lwords = lw[..., 0] | lw[..., 1] << 8 | lw[..., 2] << 16 | lw[..., 3] << 24
            nb_ = nib.reshape(16, 128, 32, 4, 2, 4)
            byt = nb_[..., 0, :] | nb_[..., 1, :] << 4
            cwords = byt[..., 0] | byt[..., 1] << 8 | byt[..., 2] << 16 | byt[..., 3] << 24
            x12 = torch.cat([lwords, cwords], -1)
            x12 = torch.where(x12 >= 2 ** 31, x12 - 2 ** 32, x12).int()
            planes.append(x12.reshape(16, 128, 32, 3, 4).permute(0, 1, 3, 2, 4))
            bases.append(b0)
            sel = esc
            rgi = torch.arange(16, device=dev).view(16, 1, 1, 1, 1).expand(16, 128, 32, 4, 8)[sel].long()
            chk = torch.arange(128, device=dev).view(1, 128, 1, 1, 1).expand(16, 128, 32, 4, 8)[sel].long()
            ln, q_, i_ = (lanei[sel].long(), qi[sel].long(), ii[sel].long())
            cta = rgi * s + chk // (wk * ku)
            warp = chk // ku % wk
            kk = chk % ku
            ent = ln | q_ << 5 | i_ // 2 << 7 | i_ % 2 << 9 | h << 10 | kk << 11 | bits[sel].long() << 16
            ents.append((cta * wk + warp, ent))
        data = torch.stack(planes, 2)
        data = data.reshape(16, s, wk, ku, 2, 3, 32, 4).permute(3, 1, 0, 2, 4, 5, 6, 7).contiguous()
        key = torch.cat([e[0] for e in ents])
        ent = torch.cat([e[1] for e in ents])
        o = torch.argsort(key, stable=True)
        key, ent = (key[o], ent[o])
        rank = torch.arange(len(key), device=dev) - torch.searchsorted(key, key)
        if len(key) and int(rank.max()) + 1 >= RT12_CAP:
            return None
        et = torch.zeros((16 * s * wk, RT12_CAP), dtype=torch.long, device=dev)
        et[key, rank + 1] = ent
        et[:, 0] = torch.bincount(key, minlength=16 * s * wk)
        et = torch.where(et >= 2 ** 31, et - 2 ** 32, et).int().contiguous()
        return (data, et, bases[0], bases[1], len(key))

    def _ol_pack(weight):
        columns = torch.arange(64, device=weight.device)[None, :] ^ (torch.arange(64, device=weight.device)[:, None] & 7) * 8
        tiled = weight.reshape(128, 64, 16, 64).permute(0, 2, 1, 3)
        return tiled.gather(-1, columns.expand(128, 16, 64, 64)).contiguous()

    def _rt(x, st, pin=None):
        m = x.shape[0]
        s, wk = RT_CFG[pin or m]
        out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
        rc = ext().routertail_small(st['rt', s, wk].data_ptr(), x.data_ptr(), out.data_ptr(), m, s, wk, torch.cuda.current_stream().cuda_stream, 0)
        if rc:
            raise RuntimeError(f'routertail launch failed: {rc}')
        return out

    def _ol(x, st):
        out = torch.empty((x.shape[0], 8192), device=x.device, dtype=torch.bfloat16)
        rc = ext().ol_launch((OLRING+1 if OLRING and x.shape[0]==128 else OL_CFG.get(x.shape[0], 0)), x.data_ptr(), st['ol'].data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream, 0)
        if rc:
            raise RuntimeError(f'olayer launch failed: {rc}')
        return out

    def _rt12(x, st, c):
        m = x.shape[0]
        s, wk = RT_CFG[m]
        data, et, bqh, bql = c
        out = torch.empty((m, 256), device=x.device, dtype=torch.float32)
        rc = ext().routertail_c12(data.data_ptr(), x.data_ptr(), out.data_ptr(), m, s, wk, et.data_ptr(), bqh, bql, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f'routertail c12 launch failed: {rc}')
        return out

    def _rt12_bake(st, r):
        dev = r.device
        flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(77)
        st['rt12_use'] = {}
        packs = {}
        for m in RT_CFG:
            s, wk = RT_CFG[m]
            if (s, wk) not in packs:
                pk = _rt12_pack(r, s, wk)
                if pk is None:
                    print('RT12 pack declined (escape table overflow) for S%d WK%d' % (s, wk), flush=True)
                packs[s, wk] = pk
            pk = packs[s, wk]
            if pk is None:
                continue
            c = pk[:4]
            x = torch.randn((m, 8192), generator=gen, device=dev).to(torch.bfloat16)
            x[:, ::97] *= 30.0
            ref = _rt(x, st)
            got = _rt12(x, st, c)
            torch.cuda.synchronize()
            err = float((got - ref).norm() / ref.norm())
            if not err < 1e-05:
                print('RT12 m=%d rejected: rel err %.2e' % (m, err), flush=True)
                continue
            gs = []
            for fn in (lambda: _rt(x, st), lambda: _rt12(x, st, c)):
                fn()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                gs.append(g)
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(2)]
            ts = [[], []]
            for rep in range(41):
                for i in (0, 1) if rep % 2 == 0 else (1, 0):
                    flush.sum()
                    ev[i][0].record()
                    gs[i].replay()
                    ev[i][1].record()
                    torch.cuda.synchronize()
                    if rep:
                        ts[i].append(ev[i][0].elapsed_time(ev[i][1]) * 1000.0)
            t0, t1 = (sorted(ts[0])[len(ts[0]) // 2], sorted(ts[1])[len(ts[1]) // 2])
            use = t1 < 0.98 * t0
            print('RT12 m=%d raw %.2f c12 %.2f (err %.1e, %d escapes) -> %s' % (m, t0, t1, err, pk[4], 'c12' if use else 'raw'), flush=True)
            if use:
                st['rt12_use'][m] = c
                st['rt12_keep'] = st.get('rt12_keep', []) + [c]

    def prepare(weights):
        ext()
        r = weights['router'].float().contiguous()
        st = {('rt',) + c: _rt_pack(r, *c) for c in set(RT_CFG.values())}
        st['ol'] = _ol_pack(weights['o'].contiguous())
        for m in RT_CFG:
            _rt(torch.zeros((m, 8192), device=r.device, dtype=torch.bfloat16), st)
        for m in OL_CFG:
            _ol(torch.zeros((m, 1024), device=r.device, dtype=torch.bfloat16), st)
        torch.cuda.synchronize()
        st['rt12_use'] = {}
        if RT12 and _NB_C12:
            try:
                _rt12_bake(st, r)
            except Exception as error:
                st['rt12_use'] = {}
                print('RT12 bake failed: %s' % str(error).splitlines()[-1][:200], flush=True)
            finally:
                torch.cuda.synchronize()
        return st

    def kernel_fn(data, state):
        x = data['x']
        layer, m = (data['config']['layer'], x.shape[0])
        assert x.is_contiguous()
        if layer == 'router' and m in RT_CFG:
            c = state['rt12_use'].get(m)
            return _rt(x, state) if c is None else _rt12(x, state, c)
        if layer == 'router' and 1 < m <= 32:
            return _rt(x, state, 8 if m <= 8 else 16 if m <= 16 else 32)
        assert layer == 'o'
        return _ol(x, state)
    ext()
    return {'prepare': prepare, 'kernel_fn': kernel_fn}

# team keell0renz's per-thread primary CUDA context bind (pattern from alygg77 / Matsvei), verbatim but for docstrings:
import ctypes as _CtxC
import threading as _CtxThreading
_CTX_TLS = _CtxThreading.local()
_CTX_API = None

def _ctx_api():
    global _CTX_API
    if _CTX_API is None:
        api = _CtxC.CDLL('libcuda.so.1')
        for name, args in (('cuCtxGetCurrent', [_CtxC.POINTER(_CtxC.c_void_p)]), ('cuCtxGetDevice', [_CtxC.POINTER(_CtxC.c_int)]), ('cuDeviceGet', [_CtxC.POINTER(_CtxC.c_int), _CtxC.c_int]), ('cuDevicePrimaryCtxRetain', [_CtxC.POINTER(_CtxC.c_void_p), _CtxC.c_int]), ('cuCtxSetCurrent', [_CtxC.c_void_p])):
            f = getattr(api, name)
            f.argtypes, f.restype = (args, _CtxC.c_int)
        _CTX_API = api
    return _CTX_API

def _ctx_check(status, op):
    if status:
        raise RuntimeError(f'{op} failed with CUDA driver status {status}')

def _ctx_bind(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_CTX_TLS, 'device', None) == index:
        return
    api = _ctx_api()
    ctx = _CtxC.c_void_p()
    _ctx_check(api.cuCtxGetCurrent(_CtxC.byref(ctx)), 'cuCtxGetCurrent')
    cur = _CtxC.c_int(-1)
    if ctx.value:
        _ctx_check(api.cuCtxGetDevice(_CtxC.byref(cur)), 'cuCtxGetDevice')
    if not ctx.value or cur.value != index:
        dev, primary = (_CtxC.c_int(), _CtxC.c_void_p())
        _ctx_check(api.cuDeviceGet(_CtxC.byref(dev), index), 'cuDeviceGet')
        _ctx_check(api.cuDevicePrimaryCtxRetain(_CtxC.byref(primary), dev), 'cuDevicePrimaryCtxRetain')
        _ctx_check(api.cuCtxSetCurrent(primary), 'cuCtxSetCurrent')
    _CTX_TLS.device = index

HYB = 1
_PRUNE = True
# AR-PIN (claude-projnext-h 11-04): vjeux cells whose prepare-time tune is pinned to one kernel (unpooler M1 picked sgemv
# over cgemv on a 0.06 us margin in 1 of 8 processes and ran +0.38 us, PUBRACE #4786; qkv M1 cgemv wins by ~7% every time).
# RGEMV-R1: router M1 on vjeux's rgemv_kernel<1,1> (256 CTAs x 256 threads, FP32 W, every load before the first FMA): -2.88%, #12758.
AR_PIN = {('unpooler', 1): 'cgemv', ('qkv_gate', 1): 'cgemv', ('router', 1): 'rgemv'}
_TABLE = {'router:1': 'vjeux', 'qkv_gate:128': 'chenwainuo', 'pooler:128': 'chenwainuo', 'unpooler:128': 'chenwainuo', 'pooler:256': 'ag', 'pooler:8': 'chenwainuo', 'unpooler:1': 'vjeux', 'qkv_gate:1': 'vjeux', 'o:128': 'nb'}
_DEFAULT = "q80r0"
_RQ_PROD_FINAL: list = []  # BUNDLE: filled by the chenwainuo factory while _KH is built
_KH = {"chenwainuo": _make_chenwainuo(), "ag": _make_ag(), "vjeux": _make_vjeux(), "nb": _make_nb()}
_HYB_N = {}
_hyb_prev_prepare, _hyb_prev_kernel_fn = prepare, kernel_fn


def prepare(weights):
    theirs = {name: k["prepare"](weights) for name, k in _KH.items()}
    state = _hyb_prev_prepare(weights)
    state["keell"] = theirs
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    name = _TABLE.get(f"{cfg['layer']}:{cfg['m']}") if HYB else None
    if name is not None and (name != "ag" or _KH["ag"]["has"](state["keell"]["ag"], (cfg["layer"], cfg["m"]))):
        _ctx_bind(data["x"])
        _HYB_N[name] = _HYB_N.get(name, 0) + 1
        return _KH[name]["kernel_fn"](data, state["keell"][name])
    return _hyb_prev_kernel_fn(data, state)

# RTFIX (ft-proj-merge, 11-01; mk_rtfix.py): __syncwarp() after the router zero-flag spin (census #8825: lane 0 spun alone while its warp
# reached an aligned CTA / cluster barrier, so red.adds could precede the zeroing). RTFIX_ZDELAY_NS is a test-only zeroer delay (0 shipped).
import re as _rtfix_re
RTFIX_ON = 1
RTFIX_ZDELAY_NS = 0
_RTFIX_PAT = _rtfix_re.compile(r"( *)\} else if \(lane == 0\) \{([^\n]*)\n( *)while \(\(int\)\(\(ld_acquire\(flag \+ cid\) - want\) << ilog2\(KP\)\) < 0\) \{\}\n( *)\}\n")
_RTFIX_ZSPIN = ("{ unsigned long long _rza, _rzb; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(_rza)); do { asm volatile("
                "\"mov.u64 %0, %%globaltimer;\" : \"=l\"(_rzb)); } while (_rzb - _rza < RTFIX_ZD_NSull); }  // RTFIX test-only zeroer delay\n")
_RTFIX_DONE: dict = {}
for _rtfix_n, _rtfix_v in list(globals().items()):
    if not (isinstance(_rtfix_v, str) and "__global__" in _rtfix_v and "ld_acquire(flag + cid)" in _rtfix_v):
        continue
    _rtfix_s, _rtfix_k = _rtfix_v, 0
    if RTFIX_ON:
        _rtfix_s, _rtfix_k = _RTFIX_PAT.subn(lambda m: m.group(0) + m.group(1) + "__syncwarp();  // RTFIX: the warp reaches the barrier only "
                                             "after lane 0 saw the zeroing flag\n", _rtfix_s)
    if RTFIX_ZDELAY_NS:
        _rtfix_s = _rtfix_s.replace("if (tk % KP == 0) {\n", "if (tk % KP == 0) {\n" + _RTFIX_ZSPIN.replace("RTFIX_ZD_NS", str(int(RTFIX_ZDELAY_NS))))
    if _rtfix_s != _rtfix_v:
        globals()[_rtfix_n] = _rtfix_s
        _RTFIX_DONE[_rtfix_n] = (_rtfix_k, _rtfix_v.count('while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}'))
assert not RTFIX_ON or all(k == n for k, n in _RTFIX_DONE.values()), ("RTFIX: a spin site the patch did not match", _RTFIX_DONE)


# ---------------------------------------------------------------------------------------------------------------------------
# RANGE (s-proj-kp2c, 11-02; okc/muse_bf16_proj/s_proj_kp2c/rng/mk_range.py): M-range dispatch for the pinned M128 cells. The hybrid table keys 'layer:m', so M +- 1 of a pinned
# cell fell to the small-M path (about 1.0x SGLang at pooler). chenwainuo's rq kernel takes any M <= 128 (TMA zero-fills the x rows beyond M and the reduce-add skips the out
# rows beyond M), so qkv_gate / pooler / unpooler with M in RQM_BAND run the M128 pick baked at prepare, masked to M rows. Each band starts at the lowest M where the sweep
# (exp #9740) measured it ahead of the small-M path; every judged M (1, 8, 16, 32, 128, 256) is outside them.
# ---------------------------------------------------------------------------------------------------------------------------
RQM_BAND = {'qkv_gate': (48, 127), 'pooler': (64, 127), 'unpooler': (96, 127)}
_RQM_N = [0]
_rqm_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    cfg = data["config"]
    band = RQM_BAND.get(cfg["layer"])
    if band is not None and band[0] <= cfg["m"] <= band[1]:
        st = state["keell"]["chenwainuo"]
        rp = st.get("rq", {}).get((cfg["layer"], 128))
        if rp is not None and rp["n"] == cfg["n"]:
            x = data["x"]
            _ctx_bind(x)
            out = torch.empty((cfg["m"], cfg["n"]), dtype=torch.bfloat16, device=x.device)
            if _KH["chenwainuo"]["rqcall"](st, rp, x.contiguous(), out) == 0:
                _RQM_N[0] += 1
                return out
    return _rqm_prev_kernel_fn(data, state)

# O128 ring-stage specialization only; runtime switch for same-module A/B.
OLRING = 3


# ---------------------------------------------------------------------------------------------------------------------------
# BUNDLE (claude-proj6-h, 11-03; okc/muse_bf16_proj/claude_proj6_h/bundle/mk_bundle.py): pooler M128 WM3 (#3849), unpooler M128 RQ-ISSUE-FIRST (#11438), router M32 RT-PACE d 300 (#11549),
# o M16 / M32 c12rs producer spaced 150 SM cycles per chunk (C12RS-RING, box K #4214). BND6 read per call: 0 = the release; 1 / 3 = the bundle; 2 = recompiled twins of the release's rt_wn and c12rs, no pacing (A/A).
# ---------------------------------------------------------------------------------------------------------------------------
BND6 = 1
_BND_ROUTE = {('pooler', 128): 'd2s6hzwPgw3', ('unpooler', 128): 'd2s6hzwPgx'}
_BND_N: dict = {}
_BND_K: dict = {}
_BND_PA = "        if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);\n"
_BND_PB = "      for (int j = 0; j < NQ; ++j) {\n        const int s = j % S;\n"
assert RTN_SRC_PL2.count(_BND_PA) == 1 and RTN_SRC_PL2.count(_BND_PB) == 1, 'BUNDLE: RT-PACE anchor'
_BND_RT_SRC = RTN_SRC_PL2.replace(_BND_PB, '      long long pc0 = 0;\n' + _BND_PB).replace(_BND_PA, _BND_PA + '        if (j == 0) pc0 = clock64(); else if (j < S) { while (clock64() - pc0 < (long long)j * 300) { } }\n')
_BND_RS_SRC = RS_SRC_EM_PL2
for _bnd_a, _bnd_b in (
    ('template <int MT, int KO, int EM = 0>\n__global__ void __launch_bounds__(288, 1) c12rs(', 'template <int MT, int KO, int EM = 0, int PD = 0>\n__global__ void __launch_bounds__(288, 1) c12rs('),
    ('      size_t off = meta.e[c].base;\n      for (int j = 0; j < NQ; ++j) {\n',
     '      size_t off = meta.e[c].base;\n      unsigned long long ring_t0 = 0;\n      for (int j = 0; j < NQ; ++j) {\n'
     '        if constexpr (PD > 0) {\n'
     '          if (j == 0) asm volatile("mov.u64 %0, %%clock64;" : "=l"(ring_t0));\n'
     '          else { unsigned long long ring_t; do { asm volatile("mov.u64 %0, %%clock64;" : "=l"(ring_t)); } while (ring_t - ring_t0 < (unsigned long long)j * PD); }\n'
     '        }\n'),
):
    assert _BND_RS_SRC.count(_bnd_a) == 1, ('BUNDLE: c12rs anchor', _bnd_a[:60])
    _BND_RS_SRC = _BND_RS_SRC.replace(_bnd_a, _bnd_b)
_bnd_prev_rtn_kernel = _pl2_rtn_kernel
_bnd_prev_rs_kernel = _pl2_rs_kernel
_bnd_prev_kernel_fn = kernel_fn
_bnd_prev_prepare = prepare


def _bnd_rt(on):
    name, smem = _RTN_CFG[RTN32_T]
    k = _BND_K.get((name, on))
    if k is None:
        k = _BND_K[name, on] = _farm_ck(_BND_RT_SRC if on else RTN_SRC_PL2, name, compute_capability='90a')
        k.set_shared_memory_config(smem)
    return k


def _bnd_rs(mt, pd):
    k = _BND_K.get(('rs', mt, pd))
    if k is None:
        k = _BND_K['rs', mt, pd] = _farm_ck(_BND_RS_SRC, f'c12rs<{mt}, 0, 3, {pd}>', compute_capability='90a', nvcc_options=['--maxrregcount=108'] if mt == 2 else None)
        k.set_shared_memory_config(_rs_smem(mt))
    return k


def _pl2_rtn_kernel(t: int):
    b = int(BND6)
    if b == 0 or t != RTN32_T:
        return _bnd_prev_rtn_kernel(t)
    _BND_N['rt', b] = _BND_N.get(('rt', b), 0) + 1
    return _bnd_rt(b != 2)


def _pl2_rs_kernel(mt: int):
    b = int(BND6)
    if b == 0:
        return _bnd_prev_rs_kernel(mt)
    _BND_N['rs', mt, b] = _BND_N.get(('rs', mt, b), 0) + 1
    return _bnd_rs(mt, 0 if b == 2 else 150)


def prepare(weights):
    st = _bnd_prev_prepare(weights)
    for mt in (1, 2):
        _bnd_rs(mt, 150)
    _bnd_rt(True)
    if BND6 == 0:  # the A/B form's A/A twins; the freeze form never launches them
        for mt in (1, 2):
            _bnd_rs(mt, 0)
        _bnd_rt(False)
    return st


def kernel_fn(data, state):
    cfg = data['config']
    nm = _BND_ROUTE.get((cfg['layer'], cfg['m'])) if int(BND6) in (1, 3) else None
    if nm is not None:
        st = state['keell']['chenwainuo']
        rp = st.get('rq', {}).get((cfg['layer'], cfg['m']))
        if rp is not None and rp['n'] == cfg['n']:
            x = data['x']
            _ctx_bind(x)
            out = torch.empty((cfg['m'], cfg['n']), dtype=torch.bfloat16, device=x.device)
            if _KH['chenwainuo']['rqcall'](st, {**rp, 'i': _RQ_PROD_FINAL.index(nm)}, x.contiguous(), out) == 0:
                _BND_N[nm] = _BND_N.get(nm, 0) + 1
                return out
    return _bnd_prev_kernel_fn(data, state)
