# okc: problem=muse_moe_w4a16
'''Routed experts on one GPU (NVFP4 weights stay NVFP4, BF16 activations): three CUDA kernels compiled
in-process with NVRTC through cupy (no external compiler process). Route is a plain launch; fused and combine use
programmatic dependent launch on capable devices/drivers/bindings. In the two smaller builds (M<=32), before waiting, every
fused CTA rebuilds route_kernel\'s deterministic per-expert table (counts, load order, row and pass offsets, BF16-rounded
global scales) in shared memory from the original topk_ids and the prepared global scales and, when the whole grid is
co-resident, prefetches its first work item\'s weight and scale bytes into L2; the larger build only hints one tile into L2
before waiting and reads the table after it. Combine retains independent norm/topk weights before waiting. Every read of
predecessor-produced metadata, counters, intermediates or results follows its dependency wait. The arithmetic is
unchanged.
Scratch tensors are allocated per call from the active torch allocator.

Three builds of the same source are compiled in prepare() (token-count classes M<=8, M<=32, larger); a call
uses the one matching its batch size, which keeps each kernel\'s code small (instruction-cache friendly).

route_kernel   one CTA: histogram of topk_ids over the local experts, experts sorted by load, per-pass
               work table and, per (token, slot), its row in an expert-sorted row space.
fused_kernel   persistent; runs the gate/up projection (phase 1) and then the down projection (phase 2) from one work queue.
               Phase 1: work item = (expert, 32-token pass, group of 16-row tiles). A tile is 8 gate rows
               plus the same 8 up rows over all K=4096. Weights stream HBM -> registers; each 32-bit word
               holds 8 E2M1 codes in a layout (L8) that expands to 4 BF16x2 mma A-fragment registers with
               8 integer ops (masks, two rotates, one carry-free multiply); the E4M3 block scale is applied with one BF16 multiply (exact: E2M1 x E4M3
               needs <= 6 significant bits). KS=1 with NT>=2 uses BF16 register-A WGMMA m64n{8NT}k16;
               NT1 and KS>1 retain b60 BF16 mma.sync m16n8k16 and its original word order. Both use FP32 accumulation, weights as the A
               operand and the routed tokens as B (swap-AB), so one decode serves up to 32 tokens. Epilogue in the baseline\'s
               (Marlin\'s) order: gate and up = BF16(BF16(acc) * BF16 global scale), then SwiGLU in FP32 written to correspond to
               the baseline\'s fast-math build (ex2.approx, approximate division; an intended numerical correspondence, not
               a claim of identical instructions) and one rounding to the BF16
               intermediate. Token rows are staged once per CTA in shared
               memory (cp.async, XOR-swizzled, eight 64-wide K chunks per barrier); optional split-K over warps (shared-memory reduction) when there
               are too few tiles to fill the GPU.
               Phase 2: same engine for the down projection; y = BF16(BF16(acc) * BF16 global scale) as in phase 1, stored as BF16;
               f = y * (1 + w) in FP32, with (1 + w) rounded to BF16 as the baseline does, is squared and summed per row (FP32
               atomics) in the baseline\'s form: every square rounded for M < 32 (torch finalize), and for M >= 32 (Triton
               finalize) fma(f[2c], f[2c], round(f[2c+1]^2)) per adjacent column pair.
               Work items: all phase-1 items are numbered before all phase-2 items. In the M<=32 builds, when the occupancy API says the grid
               is co-resident, CTA b < qoff (qoff = grid - FC_QTAIL[build]) starts with item b (static); every other item is qoff plus a
               value of one global atomic counter (zeroed by route_kernel every call), handed out in increasing order to whichever
               CTA asks (CTAs b >= qoff ask for their first item after the dependency wait; every CTA asks for its next item when
               it reaches the last group of its current one); otherwise qoff = 0 and every item comes from the counter. A phase-2
               item for expert e first waits (acquire load by one thread, then a CTA barrier) until the per-expert counter done[e]
               shows that every phase-1 item of e has finished and released its stores to the intermediate (CTA barrier, then
               red.release by one thread). Phase-2 items read nothing else that is written inside the kernel. A waiting item only
               waits for lower-numbered items: static ones are owned from the start by co-resident CTAs, counter ones were handed
               out earlier to running CTAs, and a CTA asks for its next item only after its current item has passed its wait, so
               it cannot deadlock.
combine_kernel per token, in the baseline\'s finalize order: u = f * rsqrt(mean(f^2) + eps), then times topk_weight, summed over
               the slots as the baseline does (M < 32: v_s = u * topk_weight rounded, 0 for another rank\'s slot, summed
               (((v0+v4)+(v1+v5))+(v2+v6))+(v3+v7) as torch\'s sum; M >= 32: acc = fma(u, topk_weight, acc) over the local slots
               in slot order as the Triton kernel), BF16 out.
Rounding differences left against the baseline: FP32 summation order inside the GEMMs and of the sum of squares
(accepted reduction-order drift), the baseline\'s FP32 subnormal range of its accumulator (|dot product| < 2^-7 in
units of the block scales, which this code keeps exact), and global scales outside [2^-126, 2^9), where the
baseline\'s BF16 scale * 2^119 underflows or overflows.

prepare() repacks the weights without dequantising them: the 4-bit codes of each (row, K-chunk) are reordered
so every mma lane loads 16 contiguous bytes, the bits of each 32-bit word are placed by the L8 table POS (a bit
permutation, checked over all 2^32 words to decode exactly as the previous layout), and each block\'s E4M3 scale is re-encoded as an 8-bit code that
expands to the BF16 multiplier with one integer multiply-add. This is a canonicalisation that preserves every
finite weight value (E2M1 code x E4M3 scale x FP32 global scale) exactly, up to the sign of zero, but it is not
reversible bit for bit: a zero scale (byte 0x00 or 0x80) maps to one code and its block\'s codes are cleared,
and a negative scale is folded into the sign of the block\'s codes. prepare() raises ValueError for a NaN
block scale (E4M3 has no infinity) or a global scale that is not finite in BF16 or has magnitude >= 2^100 (route_kernel scales it by 2^8), which the kernels do not
represent. Nonzero subnormal E4M3 block scales are retained exactly. Each token\'s top-k expert ids must be distinct (as top-k
routing guarantees); duplicate ids within a row are not supported.
The global per-expert FP32 scales are kept as given; route_kernel rounds them to BF16 (as the baseline stores them)
and the GEMM epilogues apply them. Nothing is stored dequantised.


KS=1 with NT>=2 uses canonical K order, two explicit 16-register decoded A banks and a rolling wait_group 1.
The entire K loop stays in one inline PTX scope; its C++ call chain through the epilogue is forceinline
into fused_kernel. C++ reads the accumulators only after the final wait_group 0. An eight-chunk stage
ends with wait_group 0 before either warpgroup can recycle its B storage; this is once per K=512,
not once per k16 or k64 step. The original 16-byte cp.async producer writes directly to the WGMMA
B layout, with no token permutation copies. Prepared scales are not duplicated within a layout.
NT1 at every KS and all KS>1 passes keep the original noinline b60 regstream engine, hoisted u32 shared addresses and packed-half scale
broadcasts. Its split-K reduction has both CTA barriers outside the ks branch. prepare retains
two lossless packed weight/scale layouts, selected at each actual NT dispatch; no derived activations are cached.
Performance and compiler-allocation expectations in this source\'s comments are predictions, not measurements.
'''
import ctypes
import struct
from typing import TypedDict

import numpy as np
import torch
from cuda.bindings import driver as cu

import cupy  # noqa: E402
from cupy.cuda import compiler as _cupy_compiler  # noqa: E402
from cupy.cuda import function as _cupy_function  # noqa: E402

# Source-only candidate. This generator builds inline PTX, never launches a
# compiler or device. The complete KS=1, NT>=2 K loop is ONE asm scope: ptxas sees
# both A banks and every accumulator use through their retirement waits.
def _rs_asm():
    result = []
    for nt in (2, 3, 4):
        nr = 4 * nt
        # Inputs after the nr read/write accumulator operands.
        inp = {name: f"%{nr + i}" for i, name in enumerate(
            ("wp", "sp", "bs", "bl", "bd", "sm", "qc", "qs", "tid"))}
        p = ["{", ".reg .pred accumulate, copy, more, claim;",
             ".reg .b32 wr<32>, aa<16>, bb<16>, sf<4>;",
             ".reg .b32 sgp, rr0, rr1, rr2, rr3, tmp;",
             ".reg .b32 grp, cur, dst, off, got;", ".reg .b64 dbase;",
             ".reg .b64 wp_, sp_, bp_, ptr_, desc;",
             "setp.ne.u32 accumulate, 1, 0;",
             f"mov.u64 wp_, {inp['wp']};", f"mov.u64 sp_, {inp['sp']};",
             f"mov.u64 bp_, {inp['bs']};", "mov.u32 grp, 0;", "mov.u32 got, 0;",
             f"setp.ne.u32 copy, {inp['bl']}, 0;"]
        # First B stage, exactly the original 16-byte segments and cp.async
        # policy. No token permutation, no shared weight stage.
        for h in range(8):
            p += [f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                  f"add.u32 dst, dst, {inp['bd']};",
                  f"add.u64 ptr_, bp_, {h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(8):
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {c * 512};",
                  f"ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];"]
        p += ["RS_GROUP:", "setp.lt.u32 more, grp, 7;",
              # Preserve late queue claim at the start of the last group.
              "setp.eq.u32 claim, grp, 7;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"setp.ne.and.u64 claim, {inp['qc']}, 0, claim;",
              f"@claim atom.global.add.u32 got, [{inp['qc']}], 1;",
              "and.b32 off, grp, 1;", f"mul.lo.u32 off, off, {8 * nt * 1024};",
              f"add.u32 cur, {inp['sm']}, off;", "shr.u32 dst, cur, 4;", "cvt.u64.u32 dbase, dst;", "or.b64 dbase, dbase, 0x4000004000010000;",
              "cp.async.wait_group 0;", "bar.sync 0;",
              "fence.proxy.async.shared::cta;",
              "xor.b32 off, grp, 1;", "and.b32 off, off, 1;",
              f"mul.lo.u32 off, off, {8 * nt * 1024};",
              f"add.u32 off, {inp['sm']}, off;",
              f"add.u32 off, off, {inp['bd']};",
              "and.pred copy, copy, more;"]
        for h in range(8):
            p += [f"add.u32 dst, off, {h * nt * 1024};",
                  f"add.u64 ptr_, bp_, {1024 + h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(8):
            bank = "aa" if c % 2 == 0 else "bb"
            # Two chunks' scale bytes per g in one LDG.128. Each quad of
            # lanes loads the same vector; the stored scale bytes are unique.
            if c % 2 == 0:
                p += [f"add.u64 ptr_, sp_, {(c // 2) * 128};",
                      "ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [ptr_];"]
            for s in range(4):
                q = 2 * (c % 2) + s // 2
                sel = "0x4140" if s % 2 == 0 else "0x4342"
                w = f"wr{4*c+s}"
                p += [f"prmt.b32 sgp, sf{q}, 0, {sel};",
                      "mad.lo.u32 sgp, sgp, 16, 0x76007600;",
                      f"and.b32 rr0, {w}, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr1, {w}, {w}, 10;", "and.b32 rr1, rr1, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr2, {w}, {w}, 13;", "and.b32 rr2, rr2, 0x81c081c0;",
                      f"and.b32 rr3, {w}, 0x001b001b;",
                      "mul.lo.u32 rr3, rr3, 0x4108;", "and.b32 rr3, rr3, 0x81c081c0;",
                      # Same ipm1 packed-half broadcasts, now per k16 word.
                      "{ .reg .b16 lo, hi; .reg .b32 sl, sh;",
                      "mov.b32 {lo,hi}, sgp;", "mov.b32 sl, {lo,lo};", "mov.b32 sh, {hi,hi};",
                      f"mul.rn.bf16x2 {bank}{4*s}, rr0, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+1}, rr1, sh;",
                      f"mul.rn.bf16x2 {bank}{4*s+2}, rr2, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+3}, rr3, sh;", "}"]
            # Raw packed weights are no longer needed, so refill their ring
            # slots before issuing this chunk. A banks remain untouched.
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {(8+c) * 512};",
                  f"@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];",
                  "wgmma.fence.sync.aligned;"]
            for s in range(4):
                # SW128, LBO=16, SBO=1024, base offset=0. The enclosing
                # pattern starts on a 1024-byte boundary, including NT=3.
                p += [f"add.s64 desc, dbase, {(c * nt * 1024 + s * 32) >> 4};"]
                outs = ",".join(f"%{i}" for i in range(nr))
                ars = ",".join(f"{bank}{4*s+i}" for i in range(4))
                p += [f"wgmma.mma_async.sync.aligned.m64n{8*nt}k16.f32.bf16.bf16 "
                      f"{{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;"]
            p += ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 1;"]
            # wait1 retires the preceding chunk. At c+1, its A bank is
            # still distinct; at c+2 it is safe to overwrite this bank.
        p += ["wgmma.wait_group.sync.aligned 0;",  # B stage retirement, once per 512 K
              "add.u64 wp_, wp_, 4096;", "add.u64 sp_, sp_, 512;",
              "add.u64 bp_, bp_, 1024;", "add.u32 grp, grp, 1;",
              "@more bra RS_GROUP;",
              f"setp.ne.u64 claim, {inp['qc']}, 0;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"@claim st.shared.u32 [{inp['qs']}], got;", "}"]
        body = "\n".join('      "' + line + '\\n"' for line in p)
        outputs = ", ".join(f'"+&f"(acc[{i}])' for i in range(nr))
        inputs = ('"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), '
                  '"r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)')
        for mode, policy in ((1, "ca"), (2, "cg")):
            result.append(f'''
__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,
    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,
    u32 sm, int* qc, u32 qs) {{
  asm volatile(
{body.replace('%CP%', policy)}
    : {outputs}
    : {inputs}
    : "memory");
}}
''')
    result.append('''
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, u32 sm, int* qc, u32 qs) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  }
}
''')
    return "\n".join(result)

H = 4096
I = 4096
EPS = 1e-8


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


CUDA_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2) {
  pdl_launch();  // PDL_A_ROUTE_TRIGGER: one CTA, unconditional, before any route outputs
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + 31) >> 5;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[local_start + ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[local_start + ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#define CH 8
#ifndef NWARPS_
#define NWARPS_ 8
#endif
#define STAGE_MAX (CH * (NTMAX_ == 2 ? 2048 : 4096))
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
%RS_ASM%

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || more) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  if constexpr (KS == 1 && NT >= 4) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
    cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  }
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri) {
  const int tg0 = 32 * p;
  const int ptok = min(32, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = NWARPS_ / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * (64 * 32) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + (lane >> 2);
  const uint4* wpo = Wo + tile * (64 * 32) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(32 * NWARPS_, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
  // Rebuild route_kernel\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  for (int j = tid; j < LC_MAX; j += blockDim.x) { f_cnt[j] = 0; f_ac[j] = 0; f_ae[j] = 0;
    if (j < local_count) { f_g1[j] = gs1[local_start + j]; f_g2[j] = gs2[local_start + j]; } }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = ids[i] - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + 31) >> 5; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == blockDim.x && tid == blockDim.x - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[blockDim.x] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (NWARPS_ / KS1));
  const int total2 = npass_total * (256 / (NWARPS_ / KS2));
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = NWARPS_ / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(32, s_info[lo].cnt - 32 * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = ids[blockIdx.x % P];
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (NWARPS_ / KS1));
  const int total2 = npass_total * (256 / (NWARPS_ / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, NWARPS_ / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END
  // Baseline finalize order: f = y * (1 + w), u = f * rsqrt(mean(f^2) + eps), then the routing weight, then the slot sum
  // (y the BF16 GEMM2 output, every step rounded to FP32 as the baseline does).
  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (int s = 0; s < 8; ++s) {
      const int r = pdl_load_i(pos + t * 8 + s);
      if (r >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
        const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
        const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
        const int r = pdl_load_i(pos + t * 8 + s);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (r >= 0) {
          const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
          const float sw = slot_w[s];
          const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
          const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
          const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
'''

_MODS = {}
_SMS = {}
SMEM_CTA = 2 * 8 * 4096 + 64 + 257 * 32
ROUTE_SMEM = 96 * 1024          # dynamic shared memory of the route kernel: 4 B per (token, slot) pair
M_MAX = ROUTE_SMEM // 32       # largest supported batch size (3072 tokens)
MINB = {1: 2, 2: 2, 4: 2}
FC_ON = {1: 1, 2: 1, 4: 0}      # per build: rebuilt route table + static first items before the dependency wait
PF_GROUPS = {1: 1, 2: 1, 4: 0}  # per build: groups of the static first item prefetched into L2 before the wait
FC_QTAIL = {1: 2, 2: 2, 4: 0}   # with a co-resident grid, the last FC_QTAIL CTAs take their first item from the queue


class _Mod:
    """The three kernels of one build, loaded from an NVRTC-compiled cubin."""

    def __init__(self, src, dev_index, block=256, smem=SMEM_CTA):
        self.block, self.smem = block, smem
        major, minor = torch.cuda.get_device_capability(dev_index)
        if major != 9 or minor != 0:
            raise RuntimeError("muse_moe_w4a16: this RS WGMMA candidate requires CUDA sm_90a")
        cubin, _ = _cupy_compiler.compile_using_nvrtc(src.replace("%RS_ASM%", _rs_asm()),
                                                   options=("--std=c++17", "--gpu-architecture=sm_90a"))
        with cupy.cuda.Device(dev_index):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {}
            for n in ("route_kernel", "fused_kernel", "combine_kernel"):
                f = self.module.get_function(n)
                smem = self.smem if n == "fused_kernel" else (ROUTE_SMEM if n == "route_kernel" else 0)  # route: 4 B per (token, slot) pair
                if smem:
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr),
                                                 cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f"cuFuncSetAttribute failed: {err}")
                self.fns[n] = f
            # fused CTAs per SM: static first items need the whole grid co-resident
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(cu.CUfunction(self.fns["fused_kernel"].ptr), self.block, self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {err}")
            self.occ = int(nb)

    def get_function(self, name):
        return self.fns[name]


def _module(ntmax, dev_index, half=False):
    key = (dev_index, ntmax, half)
    m = _MODS.get(key)
    if m is None:
        prefix = "#define NTMAX_ %d\n#define MINB_ %d\n#define KS_ALL %d\n#define FC_ON %d\n#define PF_GROUPS %d\n" % (
            ntmax, 4 if half else MINB[ntmax], 1 if ntmax == 1 else 0, FC_ON[ntmax], PF_GROUPS[ntmax])
        if half:
            prefix += "#define NWARPS_ 4\n"
        m = _Mod(prefix + (CUDA_SRC if half else _ORIGINAL_CUDA_SRC), dev_index,
                 128 if half else 256,
                 (2 * 8 * 2048 + 64 + 257 * 32) if half else SMEM_CTA)
        _MODS[key] = m
    return m


def _ntmax_for(M):
    # every token routes to an expert at most once, so an expert holds at most M tokens
    return 1 if M <= 8 else (2 if M <= 32 else 4)   # #15-A probe: 16-token passes up to M=32


# ---------------------------------------------------------------------------------------------
# prepare: repack
# POS[p][h] = word bit positions (sign, e1, e0, m) of the code that decodes into r_p, BF16 half h
POS = (((15, 8, 7, 6), (31, 24, 23, 22)),
       ((5, 30, 29, 28), (21, 14, 13, 12)),
       ((2, 27, 26, 25), (18, 11, 10, 9)),
       ((1, 0, 4, 3), (17, 16, 20, 19)))


def _scale_lut(device):
    lut = np.zeros(128, dtype=np.uint8)
    for b in range(128):
        if b >= 8:
            lut[b] = b + 16
        elif b == 0:
            lut[b] = 0
        else:
            v = float(b) * 2.0 ** 109
            f = struct.unpack("<I", struct.pack("<f", v))[0] >> 16
            d = f - 0x7600
            assert d >= 0 and d % 16 == 0 and d // 16 < 256, (b, f)
            lut[b] = d // 16
    return torch.from_numpy(lut).to(device)


def _unpack_codes(w):
    lo = w & 15
    hi = w >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def _repack(w, sf, kind, lut, canonical=False):
    """w uint8 [E, R, K/2], sf uint8 view of e4m3 [E, R, K/16].
    Words: int32 [E,T,64,32,4]. Original scales: uint8 [E,T,8,32,16];
    canonical scales: uint8 [E,T,32,8,16]. Both use 4096 scale bytes/tile."""
    E, R, K2 = w.shape
    K = K2 * 2
    dev = w.device
    codes = _unpack_codes(w).view(E, R, K // 16, 16)
    mag = sf & 0x7F
    neg = (sf >> 7) != 0
    codes = torch.where((mag == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
    codes = codes ^ (neg.unsqueeze(-1).to(torch.uint8) * 8)
    codes = codes.view(E, R, K)
    smap = lut[mag.long()]                                 # [E, R, K/16]
    if kind == "w13":
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
        rowA = tau                                         # [T, 8]
        rowB = tau + R // 2
    else:
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
        rowA = tau
        rowB = tau + 8
    if canonical:
        # [E,T,g,kc,s,hi,t,u]: K=64*kc+16*s+8*hi+2*t+u.
        # Permute to [E,T,g,kc,t,s,hi,u] for the unchanged bit encoder.
        CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2).permute(0, 1, 2, 3, 6, 4, 5, 7)
        CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2).permute(0, 1, 2, 3, 6, 4, 5, 7)
    else:
        CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)   # [E,T,g,kc,t,s,hi,u]
        CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
    word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
    for p in range(4):
        src = CA if p % 2 == 0 else CB
        hi = p // 2
        for h in range(2):
            c = src[..., hi, h].to(torch.int32)
            for b, pos in zip((3, 2, 1, 0), POS[p][h]):
                word |= ((c >> b) & 1) << pos
    out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()    # [E,T,kc,g,t,s]
    SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)    # [E,T,g,kc,t]
    SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
    if canonical:
        # Each g's LDG.128 contains two kc chunks, each with four (rowA,rowB)
        # scale pairs. No scale duplication in prepared storage.
        sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 32, 2, 4, 2)
        out_s = sc.permute(0, 1, 3, 2, 4, 5, 6).contiguous()
        return out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 32, 8, 16)
    sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 8, 8, 4, 2)   # [E,T,g,grp,c,t,rowsel]
    out_s = sc.permute(0, 1, 3, 2, 5, 4, 6).contiguous()   # [E,T,grp,g,t,c,rowsel]
    return out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 8, 32, 16)


def _check_weights(w):
    E = w["w13"].shape[0]
    want = {"w13": ((E, 2 * I, H // 2), torch.uint8), "w13_sf": ((E, 2 * I, H // 16), torch.float8_e4m3fn),
            "w13_gs": ((E,), torch.float32), "w2": ((E, H, I // 2), torch.uint8),
            "w2_sf": ((E, H, I // 16), torch.float8_e4m3fn), "w2_gs": ((E,), torch.float32),
            "post_norm_w": ((H,), torch.bfloat16)}
    dev = w["w13"].device
    for k, (shape, dt) in want.items():
        t = w[k]
        if tuple(t.shape) != shape or t.dtype != dt or not t.is_cuda:
            raise ValueError(f"muse_moe_w4a16: weights[{k!r}] must be a CUDA {dt} tensor of shape {shape}, got {tuple(t.shape)} {t.dtype}")
        if t.device != dev:
            raise ValueError(f"muse_moe_w4a16: weights[{k!r}] is on {t.device}, expected every weight tensor on {dev}")
    if not 1 <= E <= 256:
        raise ValueError(f"muse_moe_w4a16: expected 1..256 experts, got {E}")
    # the repacking below is only defined for finite scales: E4M3 has no infinity, its NaN has magnitude bits 0x7f
    for k in ("w13_sf", "w2_sf"):
        if bool(((w[k].view(torch.uint8) & 0x7F) == 0x7F).any()):
            raise ValueError(f"muse_moe_w4a16: weights[{k!r}] contains a NaN block scale")
    for k in ("w13_gs", "w2_gs"):
        # the kernels round the global scales to BF16 as the baseline does; they must stay finite there
        # route_kernel multiplies the BF16-rounded scale by 2^8 (exact), so it has to stay below 2^100 in magnitude
        gb = w[k].to(torch.bfloat16).float().abs()
        if not bool((torch.isfinite(gb) & (gb < 2.0 ** 100)).all()):
            raise ValueError(f"muse_moe_w4a16: weights[{k!r}] contains a global scale that is not finite in BF16 or has magnitude >= 2^100")


def prepare(weights):
    _check_weights(weights)
    dev = weights["w13"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    pdl = _pdl_capable(didx)
    for nt in (1, 2, 4):
        _module(nt, didx)
    _SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    lut = _scale_lut(dev)
    n_e = weights["w13"].shape[0]
    st = {"pdl": pdl}
    for name, kind in (("w13", "w13"), ("w2", "w2")):
        ws, ss_, old_ws, old_ss = [], [], [], []
        for e0 in range(0, n_e, 8):
            sl = slice(e0, min(e0 + 8, n_e))
            w = weights[name][sl]
            sf = weights[name + "_sf"][sl].view(torch.uint8)
            a, b = _repack(w, sf, kind, lut, canonical=True)
            ws.append(a)
            ss_.append(b)
            a, b = _repack(w, sf, kind, lut)
            old_ws.append(a)
            old_ss.append(b)
        st[name + "_w"] = torch.cat(ws).contiguous()
        st[name + "_s"] = torch.cat(ss_).contiguous()
        st[name + "_old_w"] = torch.cat(old_ws).contiguous()
        st[name + "_old_s"] = torch.cat(old_ss).contiguous()
        st[name + "_gs"] = weights[name + "_gs"].float().contiguous()
        del ws, ss_, old_ws, old_ss
    # effective post-norm weight, rounded to BF16 exactly as the baseline does
    st["nw"] = (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous()
    torch.cuda.synchronize()
    return st


# PDL_A_CAPABILITY_BEGIN
def _pdl_capable(didx):
    """Configuration metadata only; no kernel probe, result test or capture detection."""
    major, _ = torch.cuda.get_device_capability(didx)
    required = ("CUlaunchConfig", "CUlaunchAttribute", "CUlaunchAttributeID", "cuLaunchKernelEx")
    if major < 9 or not all(hasattr(cu, name) for name in required):
        return False
    if not hasattr(cu.CUlaunchAttributeID, "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION"):
        return False
    err, version = cu.cuDriverGetVersion()
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuDriverGetVersion failed: {err}")
    return version >= 12030
# PDL_A_CAPABILITY_END


def _launch(fn, grid, block, smem, stream_ptr, args, pdl=False):
    """Typed driver ABI from legacy v40; route always uses the original plain launch."""
    vals, types = [], []
    for a in args:
        if isinstance(a, np.integer):
            vals.append(int(a)); types.append(ctypes.c_int)
        else:
            vals.append(int(a)); types.append(ctypes.c_void_p)
    if pdl:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(stream_ptr)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
    else:
        err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, block, 1, 1, smem, cu.CUstream(stream_ptr),
                                 (tuple(vals), tuple(types)), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA kernel launch failed: {err}")


def _check_inputs(data, st):
    cfg = data["config"]
    x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    if x.dim() != 2 or x.shape[1] != H or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError(f"muse_moe_w4a16: hidden_states must be a CUDA bfloat16 [M, {H}] tensor")
    M = x.shape[0]
    if tuple(ids.shape) != (M, 8) or ids.dtype != torch.int32:
        raise ValueError("muse_moe_w4a16: topk_ids must be int32 [M, 8] (top_k = 8)")
    if tuple(tw.shape) != (M, 8) or tw.dtype != torch.float32:
        raise ValueError("muse_moe_w4a16: topk_weights must be float32 [M, 8]")
    dev = st["w13_w"].device
    if x.device != dev or ids.device != dev or tw.device != dev:
        raise ValueError(f"muse_moe_w4a16: hidden_states, topk_ids and topk_weights must be on the weights' device {dev}, "
                         f"got {x.device}, {ids.device}, {tw.device}")
    if M > M_MAX:
        raise ValueError(f"muse_moe_w4a16: batch size {M} exceeds the supported maximum of {M_MAX} tokens")
    if cfg.get("top_k", 8) != 8 or cfg.get("d_hidden", H) != H or cfg.get("d_expert", I) != I:
        raise ValueError("muse_moe_w4a16: only top_k = 8, d_hidden = d_expert = 4096 are supported")
    ls, lc = int(cfg["local_start"]), int(cfg["local_count"])
    n_exp = st["w13_gs"].shape[0]
    if not (0 <= lc <= 256 and ls >= 0 and ls + lc <= n_exp):
        raise ValueError(f"muse_moe_w4a16: local experts [{ls}, {ls + lc}) outside the {n_exp} prepared experts (at most 256 local)")
    return M, ls, lc


def kernel_fn(data, st):
    M, ls, lc = _check_inputs(data, st)
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    dev = x.device
    if M == 0:
        return torch.zeros((0, H), dtype=torch.bfloat16, device=dev)
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    half = 16 < M <= 32 and lc <= 128
    mod = _module(_ntmax_for(M), didx, half=half)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty(P, dtype=torch.float32, device=dev)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    x = x.contiguous(); ids = ids.contiguous(); tw = tw.contiguous()
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _SMS:
        _SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    nt = _ntmax_for(M)
    grid = _SMS[didx] * (4 if half else MINB[nt])
    # static first items (CTA b < qoff starts with item b) only in FC_ON builds and when the whole grid is co-resident
    qoff = max(grid - FC_QTAIL[nt], 0) if FC_ON[nt] and mod.occ * _SMS[didx] >= grid else 0
    with torch.cuda.device(dev):
        _launch(mod.get_function("route_kernel"), 1, 1024, 4 * P, sp,
                (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr()))
        _launch(mod.get_function("fused_kernel"), grid, mod.block, mod.smem, sp,
                (st["w13_w"].data_ptr(), st["w13_s"].data_ptr(), x.data_ptr(), inter.data_ptr(),
                 st["w2_w"].data_ptr(), st["w2_s"].data_ptr(), y.data_ptr(), st["nw"].data_ptr(), ss.data_ptr(),
                 meta.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
                 st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(),
                 i32(qoff)), pdl=st["pdl"])
        _launch(mod.get_function("combine_kernel"), M, 256, 0, sp,
                (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr(), i32(M)), pdl=st["pdl"])
    return out

# Preserve original kernel code exactly on every untouched shape/config.
_ORIGINAL_CUDA_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2) {
  pdl_launch();  // PDL_A_ROUTE_TRIGGER: one CTA, unconditional, before any route outputs
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + 31) >> 5;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[local_start + ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[local_start + ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#define CH 8
#define STAGE_MAX (CH * 4096)
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
%RS_ASM%

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || more) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  if constexpr (KS == 1 && NT >= 4) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
    cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  }
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri) {
  const int tg0 = 32 * p;
  const int ptok = min(32, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = 8 / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * (64 * 32) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + (lane >> 2);
  const uint4* wpo = Wo + tile * (64 * 32) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(256, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
  // Rebuild route_kernel\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  if (tid < LC_MAX) { f_cnt[tid] = 0; f_ac[tid] = 0; f_ae[tid] = 0;
    if (tid < local_count) { f_g1[tid] = gs1[local_start + tid]; f_g2[tid] = gs2[local_start + tid]; } }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = ids[i] - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + 31) >> 5; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == LC_MAX && tid == LC_MAX - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[LC_MAX] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = 8 / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(32, s_info[lo].cnt - 32 * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = ids[blockIdx.x % P];
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, 8 / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END
  // Baseline finalize order: f = y * (1 + w), u = f * rsqrt(mean(f^2) + eps), then the routing weight, then the slot sum
  // (y the BF16 GEMM2 output, every step rounded to FP32 as the baseline does).
  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (int s = 0; s < 8; ++s) {
      const int r = pdl_load_i(pos + t * 8 + s);
      if (r >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
        const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
        const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
        const int r = pdl_load_i(pos + t * 8 + s);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (r >= 0) {
          const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
          const float sw = slot_w[s];
          const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
          const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
          const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
'''

_FOURWARP_PREPARE = prepare

def prepare(weights):
    st = _FOURWARP_PREPARE(weights)
    device = weights["w13"].device
    _module(2, device.index if device.index is not None else torch.cuda.current_device(), half=True)
    return st

# Independent small-token engine. The pre-existing engine above is preserved
# verbatim as the fallback for M > 32. Only its packed representation is reused.
_fc2b_prepare = prepare
_fc2b_kernel_fn = kernel_fn

SMALL_CUDA_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define ST_MAX_E 256
#define ST_C_OFF 4
#define ST_B_OFF (ST_C_OFF + ST_MAX_E)
#define ST_A_OFF (ST_B_OFF + ST_MAX_E)
#define ST_R_OFF (ST_A_OFF + ST_MAX_E)
#define ST_SPLITS 1
#define ST_THREADS 128
#define ST_WARPS (ST_THREADS/32)
#define ST_RING 4
#define ST_CUT 2
#define ST_KC 64

__device__ __forceinline__ void stp_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void stp_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ float st_bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u32 st_f2bf(float v) {
  u16 b; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(v)); return b;
}
__device__ __forceinline__ u32 st_prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 st_mul_lo(u32 a, u32 b) {
  u32 d;
  asm("{ .reg .b16 lo, hi; .reg .b32 ss; mov.b32 {lo,hi}, %2; mov.b32 ss, {lo,lo}; mul.rn.bf16x2 %0, %1, ss; }"
      : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 st_mul_hi(u32 a, u32 b) {
  u32 d;
  asm("{ .reg .b16 lo, hi; .reg .b32 ss; mov.b32 {lo,hi}, %2; mov.b32 ss, {hi,hi}; mul.rn.bf16x2 %0, %1, ss; }"
      : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void st_decode(u32 W, u32 sf, u32& a0, u32& a1, u32& a2, u32& a3) {
  // Exactly the inherited lossless L8 encoding; no expanded weights are stored.
  const u32 r0 = W & 0x81c081c0u;
  const u32 r1 = __funnelshift_l(W,W,10) & 0x81c081c0u;
  const u32 r2 = __funnelshift_l(W,W,13) & 0x81c081c0u;
  const u32 r3 = ((W & 0x001b001bu) * 0x4108u) & 0x81c081c0u;
  a0=st_mul_lo(r0,sf); a1=st_mul_hi(r1,sf);
  a2=st_mul_lo(r2,sf); a3=st_mul_hi(r3,sf);
}
__device__ __forceinline__ void st_mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint4 st_ldw(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ float st_silu_mul(float x, float up) {
  float v;
  asm("{ .reg .f32 t,e,d,s; mul.ftz.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 e,t; add.ftz.f32 d,e,0f3F800000; div.approx.ftz.f32 s,%1,d; mul.ftz.f32 %0,s,%2; }"
      : "=f"(v) : "f"(x),"f"(up)); return v;
}


__device__ __forceinline__ uint4 st_load_scale(const u16* sf,int kc,int lane) {
 const u16* p=sf+(kc>>3)*256+lane*8;
 uint4 v;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));return v;
}
__device__ __forceinline__ uint4 st_shared4(const u32* p) {
  uint4 v;const u32 a=(u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(a));
  return v;
}

template<int PHASE,int KS>
__device__ __forceinline__ void st_grid(const uint4* W,const u16* S,const u16* X,u16* Y,
    const int* ids,int ls,const float* gs,const u16* nw,float* ss,
    u32* sx,float* partial,int n,u32 active) {
  constexpr int TILES=PHASE==1?512:256;
  constexpr int GROUPS=TILES*KS/8, KC=64/KS;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
  const int kpart=warp%KS,npart=warp/KS;
  for(int work=blockIdx.x;work<n*GROUPS;work+=gridDim.x) {
    const int a=work/GROUPS,group=work%GROUPS;
    u32 bits=active;
    for(int j=0;j<a;++j)bits&=bits-1;
    const int slot=__ffs(bits)-1,e=ids[slot];
    const int tau=group*(8/KS)+npart;
    const u64 tile=(u64)e*TILES+tau;
    const uint4* wp=W+tile*2048;
    const u16* sf=S+tile*2048;
    uint4 wr[ST_RING];uint4 scales0=st_load_scale(sf,kpart*KC,lane);
#pragma unroll
    for(int r=0;r<ST_RING;++r) {
      const int kc=kpart*KC+r;
      wr[r]=st_ldw(wp+kc*32+lane);
    }
    stp_wait();  // first predecessor activation read follows this wait
    // B\'s shared layout puts each lane\'s eight k64 operand words together.
    const uint4* src=(const uint4*)(X+(PHASE==1?0:(u64)slot*4096));
    for(int j=tid;j<512;j+=256) {
      const u32 dst=(u32)__cvta_generic_to_shared(sx+j*4);
      asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(dst),"l"(src+j) : "memory");
    }
    asm volatile("cp.async.commit_group;cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float c[4]={0.f,0.f,0.f,0.f};
#pragma unroll 1
    for(int kb=0;kb<KC;kb+=8) {
      uint4 scales1;if(kb+8<KC)scales1=st_load_scale(sf,kpart*KC+kb+8,lane);
#pragma unroll
      for(int r=0;r<8;++r) {
        const int kc=kpart*KC+kb+r;
        const uint4 v=wr[r%ST_RING];
        if(kb+r+ST_RING<KC) {
          wr[r%ST_RING]=st_ldw(wp+(kc+ST_RING)*32+lane);
        }
        const u32 sw[4]={scales0.x,scales0.y,scales0.z,scales0.w};
        const u32 words[4]={v.x,v.y,v.z,v.w};
        const u32 scale=st_prmt(sw[r>>1],0u,(r&1)?0x4342u:0x4140u)*16u+0x76007600u;
        const uint4 b0=st_shared4(sx+kc*32+t*8),b1=st_shared4(sx+kc*32+t*8+4);
        const u32 bv[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
#pragma unroll
        for(int s=0;s<4;++s) {
          u32 a0,a1,a2,a3;st_decode(words[s],scale,a0,a1,a2,a3);
          st_mma(c,a0,a1,a2,a3,bv[2*s],bv[2*s+1]);
        }
      }
      if(kb+8<KC)scales0=scales1;
    }
    if(t==0) {partial[warp*16+g]=c[0];partial[warp*16+g+8]=c[2];}
    __syncthreads();
    if(kpart==0) {
      float a=partial[npart*KS*16+g],b=partial[npart*KS*16+g+8];
#pragma unroll
      for(int k=1;k<KS;++k) {
        a=__fadd_rn(a,partial[(npart*KS+k)*16+g]);
        b=__fadd_rn(b,partial[(npart*KS+k)*16+g+8]);
      }
      const float scale=st_bf2f(st_f2bf(gs[e]))*256.f;
      const u32 y0=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(a)),scale));
      const u32 y1=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(b)),scale));
      if(PHASE==1) {
        if(t==0)Y[(u64)slot*4096+tau*8+g]=(u16)st_f2bf(st_silu_mul(st_bf2f(y0),st_bf2f(y1)));
      } else {
        const int col=tau*16+g;
        if(t==0){Y[(u64)slot*4096+col]=(u16)y0;Y[(u64)slot*4096+col+8]=(u16)y1;}
        const float f0=__fmul_rn(st_bf2f(y0),st_bf2f(nw[col]));
        const float f1=__fmul_rn(st_bf2f(y1),st_bf2f(nw[col+8]));
        float z=__fadd_rn(__fmul_rn(f0,f0),__fmul_rn(f1,f1));
#pragma unroll
        for(int d=4;d<=16;d*=2)z=__fadd_rn(z,__shfl_xor_sync(0xffffffffu,z,d));
        if(g==0&&t==0)ss[(u64)slot*256+tau]=z;
      }
    }
    __syncthreads();
  }
}
template<int PHASE>
__device__ __forceinline__ void st_work(const uint4* W,const u16* S,const u16* X,u16* Y,
    const int* ids,int ls,int lc,const float* gs,const u16* nw,float* ss,u32* sx,float* partial) {
  const int lane=threadIdx.x&31,id=lane<8?ids[lane]:-1;
  const u32 active=__ballot_sync(0xffffffffu,lane<8&&(unsigned)(id-ls)<(unsigned)lc);
  const int n=__popc(active);
  if(PHASE==1) {
    if(n<=1)st_grid<PHASE,4>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else if(n<=ST_CUT)st_grid<PHASE,2>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else st_grid<PHASE,1>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
  } else {
    if(n<=1)st_grid<PHASE,8>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else if(n<=ST_CUT)st_grid<PHASE,4>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else st_grid<PHASE,2>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
  }
}
extern "C" __global__ __launch_bounds__(256,2) void st_gemm1(
    const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,int ls,int lc,const float* gs,const u16* nw,float* ss) {
  stp_launch();
  __shared__ u32 sx[2048];__shared__ float partial[128];
  st_work<1>(W,S,X,(u16*)Y,ids,ls,lc,gs,nw,ss,sx,partial);
}
extern "C" __global__ __launch_bounds__(256,2) void st_gemm2(
    const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,int ls,int lc,const float* gs,const u16* nw,float* ss) {
  stp_launch();
  __shared__ u32 sx[2048];__shared__ float partial[128];
  st_work<2>(W,S,X,(u16*)Y,ids,ls,lc,gs,nw,ss,sx,partial);
}

extern "C" __global__ __launch_bounds__(256) void st_combine(
    const u16* Y,const float* ss,const int* ids,int ls,int lc,const float* tw,const u16* nw,u16* out,int M) {
  __shared__ int row[8];
  __shared__ float inv[8],sw[8];
  const int tok=blockIdx.x/16,tid=threadIdx.x,P=M*8;
  const int pfcol=(blockIdx.x%16)*256+tid;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(nw+pfcol) : "memory");
  stp_wait();  // before any predecessor-produced Y or norm pieces

  const int slot=tid>>5,lane=tid&31;
  const int rr=(unsigned)(ids[slot]-ls)<(unsigned)lc?slot:-1;
  float z=0.f;
  if(rr>=0) {
#pragma unroll
    for(int k=0;k<8;++k)z=__fadd_rn(z,ss[(u64)rr*256+lane+k*32]);
  }
#pragma unroll
  for(int d=16;d;d>>=1)z=__fadd_rn(z,__shfl_down_sync(0xffffffffu,z,d));
  if(lane==0) {
    row[slot]=rr;sw[slot]=tw[tok*8+slot];
    inv[slot]=rr>=0?rsqrtf(__fadd_rn(__fmul_rn(z,1.f/4096.f),1e-8f)):0.f;
  }
  __syncthreads();
#pragma unroll 1
  for(int i=0;i<1;++i) {
    const int col=tid+(blockIdx.x%16)*256;
    const float w=st_bf2f(nw[col]);
    float result=0.f;
    if(false) {
#pragma unroll
      for(int s=0;s<8;++s) if(row[s]>=0) {
        const float f=__fmul_rn(st_bf2f(Y[(u64)row[s]*4096+col]),w);
        result=__fmaf_rn(__fmul_rn(f,inv[s]),sw[s],result);
      }
    } else {
#pragma unroll
      for(int k=0;k<4;++k) {
        float v0=0.f,v1=0.f;
        if(row[k]>=0) v0=__fmul_rn(__fmul_rn(__fmul_rn(st_bf2f(Y[(u64)row[k]*4096+col]),w),inv[k]),sw[k]);
        if(row[k+4]>=0) v1=__fmul_rn(__fmul_rn(__fmul_rn(st_bf2f(Y[(u64)row[k+4]*4096+col]),w),inv[k+4]),sw[k+4]);
        const float pair=__fadd_rn(v0,v1);
        result=k==0?pair:__fadd_rn(result,pair);
      }
    }
    out[(u64)tok*4096+col]=(u16)st_f2bf(result);
  }
}
'''

_SMALL_MODS = {}

class _SmallMod:
    def __init__(self, didx):
        from cuda.bindings import nvrtc
        err, prog = nvrtc.nvrtcCreateProgram(SMALL_CUDA_SRC.encode(), b"small_t.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"small-T nvrtcCreateProgram failed: {err}")
        opts = [b"--std=c++17", b"--gpu-architecture=sm_90a"]
        try:
            err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
                log = b" " * sz
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError("small-T CUDA compilation failed:\n" + log.decode(errors="replace"))
            err, sz = nvrtc.nvrtcGetCUBINSize(prog)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"small-T nvrtcGetCUBINSize failed: {err}")
            cubin = b" " * sz
            err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"small-T nvrtcGetCUBIN failed: {err}")
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        with cupy.cuda.Device(didx):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {n: self.module.get_function(n) for n in (
                "st_gemm1", "st_gemm2", "st_combine")}

    def get_function(self, name):
        return self.fns[name]


def _small_module(didx):
    mod = _SMALL_MODS.get(didx)
    if mod is None:
        mod = _SmallMod(didx)
        _SMALL_MODS[didx] = mod
    return mod


def prepare(weights):
    st = _fc2b_prepare(weights)
    dev = weights["w13"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    _small_module(didx)
    st["small_grid"] = int(torch.cuda.get_device_properties(dev).multi_processor_count) * 4
    return st


def kernel_fn(data, st):
    M,ls,lc=_check_inputs(data,st)
    if M!=1:return _fc2b_kernel_fn(data,st)
    x=data["hidden_states"].contiguous();ids=data["topk_ids"].contiguous();tw=data["topk_weights"].contiguous()
    dev=x.device;didx=dev.index if dev.index is not None else torch.cuda.current_device()
    mod=_small_module(didx)
    inter=torch.empty((8,4096),dtype=torch.bfloat16,device=dev)
    y=torch.empty((8,4096),dtype=torch.bfloat16,device=dev)
    ss=torch.empty((8,256),dtype=torch.float32,device=dev)
    out=torch.empty((1,4096),dtype=torch.bfloat16,device=dev)
    sp=torch.cuda.current_stream(dev).cuda_stream;i32=np.int32;grid=st["small_grid"]
    with torch.cuda.device(dev):
        _launch(mod.get_function("st_gemm1"),grid,256,0,sp,
                (st["w13_old_w"].data_ptr(),st["w13_old_s"].data_ptr(),x.data_ptr(),inter.data_ptr(),ids.data_ptr(),i32(M),i32(ls),i32(lc),st["w13_gs"].data_ptr(),st["nw"].data_ptr(),ss.data_ptr()))
        _launch(mod.get_function("st_gemm2"),grid,256,0,sp,
                (st["w2_old_w"].data_ptr(),st["w2_old_s"].data_ptr(),inter.data_ptr(),y.data_ptr(),ids.data_ptr(),i32(M),i32(ls),i32(lc),st["w2_gs"].data_ptr(),st["nw"].data_ptr(),ss.data_ptr()), pdl=st["pdl"] and True)
        _launch(mod.get_function("st_combine"),16,256,0,sp,
                (y.data_ptr(),ss.data_ptr(),ids.data_ptr(),i32(ls),i32(lc),tw.data_ptr(),st["nw"].data_ptr(),out.data_ptr(),i32(M)), pdl=st["pdl"] and True)
    return out

# Reuse decoded weights for up to 64 tokens at larger batch sizes.
def _reuse64_rs_asm():
    result = []
    for nt in (2, 3, 4, 5, 6, 7, 8):
        ch = 4 if nt >= 5 else 8
        ng = 64 // ch
        nr = 4 * nt
        # Inputs after the nr read/write accumulator operands.
        inp = {name: f"%{nr + i}" for i, name in enumerate(
            (("wp", "sp", "bs", "bl", "bd", "sm", "qc", "qs", "tid", "bs1", "bl1", "bd1")
             if nt >= 5 else ("wp", "sp", "bs", "bl", "bd", "sm", "qc", "qs", "tid")))}
        p = ["{", ".reg .pred accumulate, copy, copy1, more, claim;",
             f".reg .b32 wr<{4*ch}>, aa<16>, bb<16>, sf<4>;",
             ".reg .b32 sgp, sf_late, rr0, rr1, rr2, rr3, tmp;",
             ".reg .b32 grp, cur, dst, off, got;", ".reg .b64 dbase;",
             ".reg .b64 wp_, sp_, bp_, bp1_, ptr_, desc;",
             "setp.ne.u32 accumulate, 1, 0;",
             f"mov.u64 wp_, {inp['wp']};", f"mov.u64 sp_, {inp['sp']};",
             f"mov.u64 bp_, {inp['bs']};", "mov.u32 grp, 0;", "mov.u32 got, 0;",
             f"setp.ne.u32 copy, {inp['bl']}, 0;"]
        if nt >= 5:
            p += [f"mov.u64 bp1_, {inp['bs1']};", f"setp.ne.u32 copy1, {inp['bl1']}, 0;"]
        if ch == 8:
            p += ["ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];"]
        # First B stage, exactly the original 16-byte segments and cp.async
        # policy. No token permutation, no shared weight stage.
        for h in range(ch):
            p += [f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                  f"add.u32 dst, dst, {inp['bd']};",
                  f"add.u64 ptr_, bp_, {h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
            if nt >= 5:
                p += [f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                      f"add.u32 dst, dst, {inp['bd1']};", f"add.u64 ptr_, bp1_, {h * 128};",
                      "@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(ch):
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {c * 512};",
                  f"ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];"]
        p += ["RS_GROUP:", f"setp.lt.u32 more, grp, {ng-1};",
              # Preserve late queue claim at the start of the last group.
              f"setp.eq.u32 claim, grp, {ng-1};",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"setp.ne.and.u64 claim, {inp['qc']}, 0, claim;",
              f"@claim atom.global.add.u32 got, [{inp['qc']}], 1;",
              "and.b32 off, grp, 1;", f"mul.lo.u32 off, off, {ch * nt * 1024};",
              f"add.u32 cur, {inp['sm']}, off;", "shr.u32 dst, cur, 4;", "cvt.u64.u32 dbase, dst;", "or.b64 dbase, dbase, 0x4000004000010000;",
              "cp.async.wait_group 0;", "bar.sync 0;",
              "fence.proxy.async.shared::cta;",
              "xor.b32 off, grp, 1;", "and.b32 off, off, 1;",
              f"mul.lo.u32 off, off, {ch * nt * 1024};",
              f"add.u32 off, {inp['sm']}, off;",
              f"add.u32 off, off, {inp['bd']};",
              "and.pred copy, copy, more;"]
        if nt >= 5:
            p += ["and.pred copy1, copy1, more;"]
        for h in range(ch):
            p += [f"add.u32 dst, off, {h * nt * 1024};",
                  f"add.u64 ptr_, bp_, {ch * 128 + h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
            if nt >= 5:
                p += ["xor.b32 dst, grp, 1;", "and.b32 dst, dst, 1;",
                      f"mul.lo.u32 dst, dst, {ch * nt * 1024};",
                      f"add.u32 dst, {inp['sm']}, dst;", f"add.u32 dst, dst, {inp['bd1']};",
                      f"add.u32 dst, dst, {h * nt * 1024};",
                      f"add.u64 ptr_, bp1_, {ch * 128 + h * 128};",
                      "@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(ch):
            bank = "aa" if c % 2 == 0 else "bb"
            # Old scales: one uint4/lane contains eight consecutive K64
            # pairs, shared across the four weight words of that chunk.
            if c == 0:
                if ch != 8:
                    p += ["shr.u32 tmp, grp, 1;", "mul.wide.u32 ptr_, tmp, 512;",
                          "add.u64 ptr_, sp_, ptr_;", "and.b32 tmp, grp, 1;",
                          "shl.b32 tmp, tmp, 3;", "cvt.u64.u32 desc, tmp;",
                          "add.u64 ptr_, ptr_, desc;",
                          "ld.global.nc.L1::no_allocate.v2.u32 {sf0,sf1}, [ptr_];"]
            q = c // 2
            sel = "0x4140" if c % 2 == 0 else "0x4342"
            if ch == 8 and c == 7:
                pass
            else:
                p += [f"prmt.b32 sgp, sf{q}, 0, {sel};",
                      "mad.lo.u32 sgp, sgp, 16, 0x76007600;"]
            if ch == 8 and c == 6:
                p += ["prmt.b32 sf_late, sf3, 0, 0x4342;",
                      "mad.lo.u32 sf_late, sf_late, 16, 0x76007600;",
                      "add.u64 sp_, sp_, 512;",
                      "@more ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];"]
            for s in range(4):
                w = f"wr{4*c+s}"
                p += [f"and.b32 rr0, {w}, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr1, {w}, {w}, 10;", "and.b32 rr1, rr1, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr2, {w}, {w}, 13;", "and.b32 rr2, rr2, 0x81c081c0;",
                      f"and.b32 rr3, {w}, 0x001b001b;",
                      "mul.lo.u32 rr3, rr3, 0x4108;", "and.b32 rr3, rr3, 0x81c081c0;",
                      # Same ipm1 packed-half broadcasts, now per k16 word.
                      "{ .reg .b16 lo, hi; .reg .b32 sl, sh;",
                      f"mov.b32 {{lo,hi}}, {'sf_late' if ch == 8 and c == 7 else 'sgp'};", "mov.b32 sl, {lo,lo};", "mov.b32 sh, {hi,hi};",
                      f"mul.rn.bf16x2 {bank}{4*s}, rr0, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+1}, rr1, sh;",
                      f"mul.rn.bf16x2 {bank}{4*s+2}, rr2, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+3}, rr3, sh;", "}"]
            # Raw packed weights are no longer needed, so refill their ring
            # slots before issuing this chunk. A banks remain untouched.
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {(ch+c) * 512};",
                  f"@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];",
                  "wgmma.fence.sync.aligned;"]
            for s in range(4):
                # SW128, LBO=16, SBO=1024, base offset=0. The enclosing
                # pattern starts on a 1024-byte boundary, including NT=3.
                p += [f"add.s64 desc, dbase, {(c * nt * 1024 + s * 32) >> 4};"]
                outs = ",".join(f"%{i}" for i in range(nr))
                ars = ",".join(f"{bank}{4*s+i}" for i in range(4))
                p += [f"wgmma.mma_async.sync.aligned.m64n{8*nt}k16.f32.bf16.bf16 "
                      f"{{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;"]
            p += ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 1;"]
            # wait1 retires the preceding chunk. At c+1, its A bank is
            # still distinct; at c+2 it is safe to overwrite this bank.
        p += ["wgmma.wait_group.sync.aligned 0;",  # B stage retirement, once per 512 K
              f"add.u64 wp_, wp_, {ch * 512};",
              f"add.u64 bp_, bp_, {ch * 128};", "add.u32 grp, grp, 1;",
              *(([f"add.u64 bp1_, bp1_, {ch * 128};"] if nt >= 5 else [])),
              "@more bra RS_GROUP;",
              f"setp.ne.u64 claim, {inp['qc']}, 0;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"@claim st.shared.u32 [{inp['qs']}], got;", "}"]
        body = "\n".join('      "' + line + '\\n"' for line in p)
        outputs = ", ".join(f'"+&f"(acc[{i}])' for i in range(nr))
        inputs = ('"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), '
                  '"r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)')
        if nt >= 5:
            inputs += ', "l"(bs1), "r"((u32)bl1), "r"(bd1)'
        extra_args = ', const char* bs1, bool bl1, u32 bd1' if nt >= 5 else '' 
        for mode, policy in ((1, "ca"), (2, "cg")):
            result.append(f'''
__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,
    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,
    u32 sm, int* qc, u32 qs{extra_args}) {{
  asm volatile(
{body.replace('%CP%', policy)}
    : {outputs}
    : {inputs}
    : "memory");
}}
''')
    result.append('''
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, const char* bs1, bool bl1, u32 bd1,
    u32 sm, int* qc, u32 qs) {
  static_assert(NT == 2 || NT == 3 || NT == 4 || NT == 5 || NT == 6 || NT == 7 || NT == 8, "RS WGMMA NT2/3/4/5/6/7/8");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 4) rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 5) rs_loop_1_5(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 6) rs_loop_1_6(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 7) rs_loop_1_7(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else rs_loop_1_8(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 4) rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 5) rs_loop_2_5(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 6) rs_loop_2_6(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 7) rs_loop_2_7(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else rs_loop_2_8(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
  }
}
''')
    return "\n".join(result)


_REUSE64_CUDA_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256
#if NTMAX_ == 4
#define PASS_TOK 64
#define PASS_SHIFT 6
#else
#define PASS_TOK 32
#define PASS_SHIFT 5
#endif

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2, const u32* __restrict__ x, u32* __restrict__ perm_x) {
  pdl_launch();  // All route and permutation CTAs trigger unconditionally.

  if (blockIdx.x != 0) {
    const int stride = (gridDim.x - 1) * blockDim.x;
    int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    const int k = i & 31;
    int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
    // The stride is a multiple of 32, so the within-K64 permutation is
    // invariant over this loop. These are original input reads only.
    for (; i < M * 2048; i += stride, old += stride) perm_x[i] = x[old];
    return;
  }
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + PASS_TOK - 1) >> PASS_SHIFT;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[local_start + ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[local_start + ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#define CH 8
#define STAGE_MAX (CH * 4096)
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
#if KS_ALL || NTMAX_ != 4
#error global_permutation_requires_reuse64_ks1_ntcap8
#endif
__device__ __forceinline__ int gperm_col(int c) {
  return (c & ~63) | ((c & 12) << 2) | ((c & 2) << 2) | ((c & 48) >> 3) | (c & 1);
}
extern "C" __global__ void __launch_bounds__(256)
permute_x_kernel(const u32* x, u32* xp, int M) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int k = i & 31;
  const int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
  xp[i] = x[old];
}
%RS_ASM%

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || more) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
        }
      }
    }
  }
}

// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    const char* __restrict__ bsrc1, bool bl1, int bd1,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT == 2 || NT == 3 || NT == 4 || NT == 5 || NT == 6 || NT == 7 || NT == 8, "RS WGMMA NT2/3/4/5/6/7/8");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0, bsrc1, bl1, (u32)bd1,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + gperm_col(8 * tau + g)] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
        }
      }
    }
  }
}

template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  if constexpr (KS == 1 && NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
    cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  }
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri) {
  const int tg0 = PASS_TOK * p;
  const int ptok = min(PASS_TOK, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = NTMAX_ == 4 && KS == 1 ? 8 : ((KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_);
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 4) {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 5) {
      if constexpr (NTCAP >= 5)
        run_pass<MODE, KS, 5>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 6) {
      if constexpr (NTCAP >= 6)
        run_pass<MODE, KS, 6>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 7) {
      if constexpr (NTCAP >= 7)
        run_pass<MODE, KS, 7>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 8)
        run_pass<MODE, KS, 8>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bperm, const char* __restrict__ bcanon,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = 8 / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // NTcap8 makes this one group of 1..8 token tiles in both phases.
  // Only phase1 needs two input tensors; inter rows already match phase2.
  const char* bin = (MODE == 1 && min(PASS_TOK, cnt - PASS_TOK * p) <= 8) ? bcanon : bperm;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * (64 * 32) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + lane;
  const uint4* wpo = Wo + tile * (64 * 32) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(256, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff, const char* xp) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
  // Rebuild route_kernel\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  if (tid < LC_MAX) { f_cnt[tid] = 0; f_ac[tid] = 0; f_ae[tid] = 0;
    if (tid < local_count) { f_g1[tid] = gs1[local_start + tid]; f_g2[tid] = gs2[local_start + tid]; } }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = ids[i] - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + PASS_TOK - 1) >> PASS_SHIFT; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == LC_MAX && tid == LC_MAX - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[LC_MAX] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = 8 / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(PASS_TOK, s_info[lo].cnt - PASS_TOK * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = ids[blockIdx.x % P];
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, xp, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, 8 / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END

  // Eight warps independently reduce the eight routing slots. Each norm
  // partial belongs to exactly one GEMM2 16-column tile; no initialisation or
  // atomics are needed. All reads follow the existing PDL wait above.
  __shared__ float partial_inv[8];
  const int nslot = tid >> 5, nlane = tid & 31;
  const int nrow = pdl_load_i(pos + t * 8 + nslot);
  float nsum = 0.f;
  if (nrow >= 0) {
    const float* np = ss + (long long)nrow * 256 + nlane;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) nsum += pdl_load_f(np + ni * 32);
    #pragma unroll
    for (int nd = 16; nd; nd >>= 1) nsum += __shfl_xor_sync(0xffffffffu, nsum, nd);
  }
  if (nlane == 0) partial_inv[nslot] = rsqrtf(__fadd_rn(__fmul_rn(nsum, 1.f / 4096.f), 1e-8f));
  __syncthreads();
  // Baseline finalize order: f = y * (1 + w), u = f * rsqrt(mean(f^2) + eps), then the routing weight, then the slot sum
  // (y the BF16 GEMM2 output, every step rounded to FP32 as the baseline does).
  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (int s = 0; s < 8; ++s) {
      const int r = pdl_load_i(pos + t * 8 + s);
      if (r >= 0) {
        const float inv = partial_inv[s];
        const float sw = slot_w[s];
        const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
        const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
        const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
        const int r = pdl_load_i(pos + t * 8 + s);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (r >= 0) {
          const float inv = partial_inv[s];
          const float sw = slot_w[s];
          const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
          const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
          const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
'''

def _reuse64_kernel_fn(data, st):
    M, ls, lc = _check_inputs(data, st)
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    dev = x.device
    if M == 0:
        return torch.zeros((0, H), dtype=torch.bfloat16, device=dev)
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _reuse64_module(didx)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty((P, 256), dtype=torch.float32, device=dev)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    xp = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    x = x.contiguous(); ids = ids.contiguous(); tw = tw.contiguous()
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _SMS:
        _SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    nt = _ntmax_for(M)
    grid = _SMS[didx] * MINB[nt]
    # static first items (CTA b < qoff starts with item b) only in FC_ON builds and when the whole grid is co-resident
    qoff = max(grid - FC_QTAIL[nt], 0) if FC_ON[nt] and mod.occ * _SMS[didx] >= grid else 0
    with torch.cuda.device(dev):
        _launch(mod.get_function("route_kernel"), min(64, _SMS[didx]), 1024, 4 * P, sp,
                (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(), x.data_ptr(), xp.data_ptr()))
        _launch(mod.get_function("fused_kernel"), grid, 256, SMEM_CTA, sp,
                (st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(), x.data_ptr(), inter.data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), y.data_ptr(), st["nw"].data_ptr(), ss.data_ptr(),
                 meta.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
                 st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(),
                 i32(qoff), xp.data_ptr()), pdl=st["pdl"])
        _launch(mod.get_function("combine_kernel"), M, 256, 0, sp,
                (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr(), i32(M)), pdl=st["pdl"])
    return out


_REUSE64_MODS = {}

def _reuse64_module(didx):
    m = _REUSE64_MODS.get(didx)
    if m is None:
        prefix = "#define NTMAX_ 4\n#define MINB_ 2\n#define KS_ALL 0\n#define FC_ON 0\n#define PF_GROUPS 0\n"
        src = prefix + _REUSE64_CUDA_SRC.replace("%RS_ASM%", _reuse64_rs_asm())
        m = _Mod(src, didx, 256, SMEM_CTA)
        with cupy.cuda.Device(didx):
            m.fns["permute_x_kernel"] = m.module.get_function("permute_x_kernel")
        _REUSE64_MODS[didx] = m
    return m

_reuse64_prepare_base = prepare
_reuse64_kernel_base = kernel_fn

def prepare(weights):
    st = _reuse64_prepare_base(weights)
    dev = weights["w13"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    _reuse64_module(didx)
    return st

def kernel_fn(data, st):
    if data["hidden_states"].shape[0] >= 128:
        return _reuse64_kernel_fn(data, st)
    return _reuse64_kernel_base(data, st)

_SMALL_SF6_SRC='''#ifndef S1_BASE1
#define S1_BASE1 0
#define S1_BASE2 0
#endif

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define ST_MAX_E 256
#define ST_C_OFF 4
#define ST_B_OFF (ST_C_OFF + ST_MAX_E)
#define ST_A_OFF (ST_B_OFF + ST_MAX_E)
#define ST_R_OFF (ST_A_OFF + ST_MAX_E)
#define ST_SPLITS 1
#define ST_THREADS 128
#define ST_WARPS (ST_THREADS/32)
#define ST_RING 4
#define ST_CUT 2
#define ST_KC 64

__device__ __forceinline__ void stp_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void stp_launch() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ float st_bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u32 st_f2bf(float v) {
  u16 b; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(v)); return b;
}
__device__ __forceinline__ u32 st_prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 st_mul_lo(u32 a, u32 b) {
  u32 d;
  asm("{ .reg .b16 lo, hi; .reg .b32 ss; mov.b32 {lo,hi}, %2; mov.b32 ss, {lo,lo}; mul.rn.bf16x2 %0, %1, ss; }"
      : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 st_mul_hi(u32 a, u32 b) {
  u32 d;
  asm("{ .reg .b16 lo, hi; .reg .b32 ss; mov.b32 {lo,hi}, %2; mov.b32 ss, {hi,hi}; mul.rn.bf16x2 %0, %1, ss; }"
      : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void st_decode(u32 W, u32 sf, u32& a0, u32& a1, u32& a2, u32& a3) {
  // Exactly the inherited lossless L8 encoding; no expanded weights are stored.
  const u32 r0 = W & 0x81c081c0u;
  const u32 r1 = __funnelshift_l(W,W,10) & 0x81c081c0u;
  const u32 r2 = __funnelshift_l(W,W,13) & 0x81c081c0u;
  const u32 r3 = ((W & 0x001b001bu) * 0x4108u) & 0x81c081c0u;
  a0=st_mul_lo(r0,sf); a1=st_mul_hi(r1,sf);
  a2=st_mul_lo(r2,sf); a3=st_mul_hi(r3,sf);
}
__device__ __forceinline__ void st_mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint4 st_ldw(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ float st_silu_mul(float x, float up) {
  float v;
  asm("{ .reg .f32 t,e,d,s; mul.ftz.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 e,t; add.ftz.f32 d,e,0f3F800000; div.approx.ftz.f32 s,%1,d; mul.ftz.f32 %0,s,%2; }"
      : "=f"(v) : "f"(x),"f"(up)); return v;
}



__device__ __forceinline__ uint3 st_load_scale(const u16* sf,int kc,int lane) {
 const u32* p=(const u32*)sf+(kc>>3)*96+lane;
 uint3 v;
 asm volatile("ld.global.nc.L1::no_allocate.u32 %0,[%3];\\n"
              "ld.global.nc.L1::no_allocate.u32 %1,[%3+128];\\n"
              "ld.global.nc.L1::no_allocate.u32 %2,[%3+256];"
              :"=r"(v.x),"=r"(v.y),"=r"(v.z):"l"(p));
 return v;
}
__device__ __forceinline__ uint4 st_shared4(const u32* p) {
  uint4 v;const u32 a=(u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(a));
  return v;
}

template<int PHASE,int KS>
__device__ __forceinline__ void st_grid(const uint4* W,const u16* S,const u16* X,u16* Y,
    const int* ids,int ls,const float* gs,const u16* nw,float* ss,
    u32* sx,float* partial,int n,u32 active) {
  constexpr int TILES=PHASE==1?512:256;
  constexpr int GROUPS=TILES*KS/8, KC=64/KS;
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,t=lane&3;
  const int kpart=warp%KS,npart=warp/KS;
  for(int work=blockIdx.x;work<n*GROUPS;work+=gridDim.x) {
    const int a=work/GROUPS,group=work%GROUPS;
    u32 bits=active;
    for(int j=0;j<a;++j)bits&=bits-1;
    const int slot=__ffs(bits)-1,e=ids[slot];
    const int tau=group*(8/KS)+npart;
    const u32 sf6_base=((PHASE==1?S1_BASE1:S1_BASE2)*16u+0x7600u)*0x10001u;
    const u64 tile=(u64)e*TILES+tau;
    const uint4* wp=W+tile*2048;
    const u16* sf=S+tile*1536;
    uint4 wr[ST_RING];uint3 scales0=st_load_scale(sf,kpart*KC,lane);
#pragma unroll
    for(int r=0;r<ST_RING;++r) {
      const int kc=kpart*KC+r;
      wr[r]=st_ldw(wp+kc*32+lane);
    }
    stp_wait();  // first predecessor activation read follows this wait
    // B\'s shared layout puts each lane\'s eight k64 operand words together.
    const uint4* src=(const uint4*)(X+(PHASE==1?0:(u64)slot*4096));
    for(int j=tid;j<512;j+=256) {
      const u32 dst=(u32)__cvta_generic_to_shared(sx+j*4);
      asm volatile("cp.async.ca.shared.global [%0],[%1],16;" :: "r"(dst),"l"(src+j) : "memory");
    }
    asm volatile("cp.async.commit_group;cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    float c[4]={0.f,0.f,0.f,0.f};
#pragma unroll 1
    for(int kb=0;kb<KC;kb+=8) {
      uint3 scales1;if(kb+8<KC)scales1=st_load_scale(sf,kpart*KC+kb+8,lane);
#pragma unroll
      for(int r=0;r<8;++r) {
        const int kc=kpart*KC+kb+r;
        const uint4 v=wr[r%ST_RING];
        if(kb+r+ST_RING<KC) {
          wr[r%ST_RING]=st_ldw(wp+(kc+ST_RING)*32+lane);
        }
        const u32 words[4]={v.x,v.y,v.z,v.w};
        const u32 sfx=scales0.x,sfy=scales0.y,sfz=scales0.z;
        const u32 q=r==0?sfx:r==1?(sfx>>12):r==2?((sfx>>24)|(sfy<<8)):
                    r==3?(sfy>>4):r==4?(sfy>>16):r==5?((sfy>>28)|(sfz<<4)):
                    r==6?(sfz>>8):(sfz>>20);
        const u32 codes=st_prmt(q,q>>6,0x4440u)&0x003f003fu;
        const u32 scale=codes*16u+sf6_base;
        const uint4 b0=st_shared4(sx+kc*32+t*8),b1=st_shared4(sx+kc*32+t*8+4);
        const u32 bv[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
#pragma unroll
        for(int s=0;s<4;++s) {
          u32 a0,a1,a2,a3;st_decode(words[s],scale,a0,a1,a2,a3);
          st_mma(c,a0,a1,a2,a3,bv[2*s],bv[2*s+1]);
        }
      }
      if(kb+8<KC)scales0=scales1;
    }
    if(t==0) {partial[warp*16+g]=c[0];partial[warp*16+g+8]=c[2];}
    __syncthreads();
    if(kpart==0) {
      float a=partial[npart*KS*16+g],b=partial[npart*KS*16+g+8];
#pragma unroll
      for(int k=1;k<KS;++k) {
        a=__fadd_rn(a,partial[(npart*KS+k)*16+g]);
        b=__fadd_rn(b,partial[(npart*KS+k)*16+g+8]);
      }
      const float scale=st_bf2f(st_f2bf(gs[e]))*256.f;
      const u32 y0=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(a)),scale));
      const u32 y1=st_f2bf(__fmul_rn(st_bf2f(st_f2bf(b)),scale));
      if(PHASE==1) {
        if(t==0)Y[(u64)slot*4096+tau*8+g]=(u16)st_f2bf(st_silu_mul(st_bf2f(y0),st_bf2f(y1)));
      } else {
        const int col=tau*16+g;
        if(t==0){Y[(u64)slot*4096+col]=(u16)y0;Y[(u64)slot*4096+col+8]=(u16)y1;}
        const float f0=__fmul_rn(st_bf2f(y0),st_bf2f(nw[col]));
        const float f1=__fmul_rn(st_bf2f(y1),st_bf2f(nw[col+8]));
        float z=__fadd_rn(__fmul_rn(f0,f0),__fmul_rn(f1,f1));
#pragma unroll
        for(int d=4;d<=16;d*=2)z=__fadd_rn(z,__shfl_xor_sync(0xffffffffu,z,d));
        if(g==0&&t==0)ss[(u64)slot*256+tau]=z;
      }
    }
    __syncthreads();
  }
}
template<int PHASE>
__device__ __forceinline__ void st_work(const uint4* W,const u16* S,const u16* X,u16* Y,
    const int* ids,int ls,int lc,const float* gs,const u16* nw,float* ss,u32* sx,float* partial) {
  const int lane=threadIdx.x&31,id=lane<8?ids[lane]:-1;
  const u32 active=__ballot_sync(0xffffffffu,lane<8&&(unsigned)(id-ls)<(unsigned)lc);
  const int n=__popc(active);
  if(PHASE==1) {
    if(n<=1)st_grid<PHASE,4>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else if(n<=ST_CUT)st_grid<PHASE,2>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else st_grid<PHASE,1>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
  } else {
    if(n<=1)st_grid<PHASE,8>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else if(n<=ST_CUT)st_grid<PHASE,4>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
    else st_grid<PHASE,2>(W,S,X,Y,ids,ls,gs,nw,ss,sx,partial,n,active);
  }
}
extern "C" __global__ __launch_bounds__(256,2) void st_gemm1(
    const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,int ls,int lc,const float* gs,const u16* nw,float* ss) {
  stp_launch();
  __shared__ u32 sx[2048];__shared__ float partial[128];
  st_work<1>(W,S,X,(u16*)Y,ids,ls,lc,gs,nw,ss,sx,partial);
}
extern "C" __global__ __launch_bounds__(256,2) void st_gemm2(
    const uint4* W,const u16* S,const u16* X,float* Y,const int* ids,int M,int ls,int lc,const float* gs,const u16* nw,float* ss) {
  stp_launch();
  __shared__ u32 sx[2048];__shared__ float partial[128];
  st_work<2>(W,S,X,(u16*)Y,ids,ls,lc,gs,nw,ss,sx,partial);
}

extern "C" __global__ __launch_bounds__(256) void st_combine(
    const u16* Y,const float* ss,const int* ids,int ls,int lc,const float* tw,const u16* nw,u16* out,int M) {
  __shared__ int row[8];
  __shared__ float inv[8],sw[8];
  const int tok=blockIdx.x/16,tid=threadIdx.x,P=M*8;
  const int pfcol=(blockIdx.x%16)*256+tid;
  asm volatile("prefetch.global.L2 [%0];" :: "l"(nw+pfcol) : "memory");
  stp_wait();  // before any predecessor-produced Y or norm pieces

  const int slot=tid>>5,lane=tid&31;
  const int rr=(unsigned)(ids[slot]-ls)<(unsigned)lc?slot:-1;
  float z=0.f;
  if(rr>=0) {
#pragma unroll
    for(int k=0;k<8;++k)z=__fadd_rn(z,ss[(u64)rr*256+lane+k*32]);
  }
#pragma unroll
  for(int d=16;d;d>>=1)z=__fadd_rn(z,__shfl_down_sync(0xffffffffu,z,d));
  if(lane==0) {
    row[slot]=rr;sw[slot]=tw[tok*8+slot];
    inv[slot]=rr>=0?rsqrtf(__fadd_rn(__fmul_rn(z,1.f/4096.f),1e-8f)):0.f;
  }
  __syncthreads();
#pragma unroll 1
  for(int i=0;i<1;++i) {
    const int col=tid+(blockIdx.x%16)*256;
    const float w=st_bf2f(nw[col]);
    float result=0.f;
    if(false) {
#pragma unroll
      for(int s=0;s<8;++s) if(row[s]>=0) {
        const float f=__fmul_rn(st_bf2f(Y[(u64)row[s]*4096+col]),w);
        result=__fmaf_rn(__fmul_rn(f,inv[s]),sw[s],result);
      }
    } else {
#pragma unroll
      for(int k=0;k<4;++k) {
        float v0=0.f,v1=0.f;
        if(row[k]>=0) v0=__fmul_rn(__fmul_rn(__fmul_rn(st_bf2f(Y[(u64)row[k]*4096+col]),w),inv[k]),sw[k]);
        if(row[k+4]>=0) v1=__fmul_rn(__fmul_rn(__fmul_rn(st_bf2f(Y[(u64)row[k+4]*4096+col]),w),inv[k+4]),sw[k+4]);
        const float pair=__fadd_rn(v0,v1);
        result=k==0?pair:__fadd_rn(result,pair);
      }
    }
    out[(u64)tok*4096+col]=(u16)st_f2bf(result);
  }
}
'''
class _S1Mod:
    def __init__(self, didx, base1, base2):
        from cuda.bindings import nvrtc
        err, prog = nvrtc.nvrtcCreateProgram((f"#define S1_BASE1 {base1}\n#define S1_BASE2 {base2}\n"+_SMALL_SF6_SRC).encode(), b"small_t.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"small-T nvrtcCreateProgram failed: {err}")
        opts = [b"--std=c++17", b"--gpu-architecture=sm_90a"]
        try:
            err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
                log = b" " * sz
                nvrtc.nvrtcGetProgramLog(prog, log)
                raise RuntimeError("small-T CUDA compilation failed:\n" + log.decode(errors="replace"))
            err, sz = nvrtc.nvrtcGetCUBINSize(prog)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"small-T nvrtcGetCUBINSize failed: {err}")
            cubin = b" " * sz
            err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"small-T nvrtcGetCUBIN failed: {err}")
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        with cupy.cuda.Device(didx):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {n: self.module.get_function(n) for n in (
                "st_gemm1", "st_gemm2", "st_combine")}

    def get_function(self, name):
        return self.fns[name]
def _s1_kernel(data, st):
    M,ls,lc=_check_inputs(data,st)
    if M!=1:return _fc2b_kernel_fn(data,st)
    x=data["hidden_states"].contiguous();ids=data["topk_ids"].contiguous();tw=data["topk_weights"].contiguous()
    dev=x.device;didx=dev.index if dev.index is not None else torch.cuda.current_device()
    mod=_s1_module(didx,st['_s1_bases'][0],st['_s1_bases'][1])
    inter=torch.empty((8,4096),dtype=torch.bfloat16,device=dev)
    y=torch.empty((8,4096),dtype=torch.bfloat16,device=dev)
    ss=torch.empty((8,256),dtype=torch.float32,device=dev)
    out=torch.empty((1,4096),dtype=torch.bfloat16,device=dev)
    sp=torch.cuda.current_stream(dev).cuda_stream;i32=np.int32;grid=st["small_grid"]
    with torch.cuda.device(dev):
        _launch(mod.get_function("st_gemm1"),grid,256,0,sp,
                (st["w13_old_w"].data_ptr(),st["_s1_sf1"].data_ptr(),x.data_ptr(),inter.data_ptr(),ids.data_ptr(),i32(M),i32(ls),i32(lc),st["_s1_gs1"].data_ptr(),st["nw"].data_ptr(),ss.data_ptr()))
        _launch(mod.get_function("st_gemm2"),grid,256,0,sp,
                (st["w2_old_w"].data_ptr(),st["_s1_sf2"].data_ptr(),inter.data_ptr(),y.data_ptr(),ids.data_ptr(),i32(M),i32(ls),i32(lc),st["_s1_gs2"].data_ptr(),st["nw"].data_ptr(),ss.data_ptr()), pdl=st["pdl"] and True)
        _launch(mod.get_function("st_combine"),16,256,0,sp,
                (y.data_ptr(),ss.data_ptr(),ids.data_ptr(),i32(ls),i32(lc),tw.data_ptr(),st["nw"].data_ptr(),out.data_ptr(),i32(M)), pdl=st["pdl"] and True)
    return out
def _s1_pack(s,gs):
    e=s.shape[0]
    si=s.reshape(e,-1,8,32,16).to(torch.int32)
    lo=int(si.min().item());hi=int(si.max().item())
    if hi-lo>63:return None,lo,hi
    delta=si-lo
    words=torch.zeros((*si.shape[:-1],3),dtype=torch.int32,device=s.device)
    for j in range(16):
        bit=j*6;w=bit//32;b=bit%32
        words[...,w]|=delta[...,j]<<b
        if b>26:words[...,w+1]|=delta[...,j]>>(32-b)
    return words.transpose(-1,-2).contiguous(),lo,hi
_S1_MODS={}
def _s1_module(didx,base1,base2):
    key=(didx,base1,base2)
    m=_S1_MODS.get(key)
    if m is None:
        m=_S1Mod(didx,base1,base2);_S1_MODS[key]=m
    return m
def _s1_prepare(st):
    a=_s1_pack(st['w13_old_s'],st['w13_gs'])
    b=_s1_pack(st['w2_old_s'],st['w2_gs'])
    st['_s1_on']=a[0] is not None and b[0] is not None
    st['_s1_ranges']=(a[1],a[2],b[1],b[2])
    if st['_s1_on']:
        st['_s1_sf1'],st['_s1_gs1']=a[0],st['w13_gs']
        st['_s1_sf2'],st['_s1_gs2']=b[0],st['w2_gs']
        st['_s1_bases']=(a[1],b[1])
        dev=st['w13_old_s'].device
        _s1_module(dev.index if dev.index is not None else torch.cuda.current_device(),a[1],b[1])
    return st
_s1_prepare_base=prepare
def prepare(weights):
    return _s1_prepare(_s1_prepare_base(weights))
_s1_kernel_base=kernel_fn
def kernel_fn(data,st):
    if data['hidden_states'].shape[0]==1 and st['_s1_on']:
        return _s1_kernel(data,st)
    return _s1_kernel_base(data,st)

import base64 as _lb_b64,zlib as _lb_zlib
_LB_CUDA_SRC='''#ifndef C2_WS_BASE1
#define C2_WS_BASE1 0
#define C2_WS_BASE2 0
#endif
#define PHASE_BASE(MODE) ((MODE)==1?C2_WS_BASE1:C2_WS_BASE2)

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2) {
  pdl_launch();  // PDL_A_ROUTE_TRIGGER: one CTA, unconditional, before any route outputs
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + 31) >> 5;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[local_start + ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[local_start + ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#if NTMAX_ == 1
#define C2_NWARPS 4
#undef MINB_
#define MINB_ 4
#undef KS_ALL
#define KS_ALL 0
#else
#define C2_NWARPS 8
#endif
#define CH 8
#define STAGE_MAX (NTMAX_ == 1 ? 26112 : (CH * 4096))
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
%RS_ASM%

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || more) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}
#if NTMAX_ == 1
__device__ __forceinline__ void c2_tma_copy3(u32 dst,const void* desc,int k,int n,u32 bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {0, %2, %3}], [%4];"
               :: "r"(dst),"l"(desc),"r"(k),"r"(n),"r"(bar) : "memory");
}
__device__ __forceinline__ void c2_tma_wait(u32 bar,int parity) {
  asm volatile("{ .reg .pred done;\\n"
               "TMA_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done,[%0],%1;\\n"
               "@!done bra TMA_WAIT; }"
               :: "r"(bar),"r"(parity) : "memory");
}


__device__ __forceinline__ void c2_linear_packet(u32 dst,u64 base,int tile,int group,u32 bar) {
  const u64 src=base+((u64)(tile>>2)*8+group)*17920;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0],[%1],17920,[%2];" :: "r"(dst),"l"(src),"r"(bar):"memory");
}
template<int MODE>
__device__ __forceinline__ void c2_tma_begin(char* sm,const uint4* wp) {
  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  if(threadIdx.x==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if(threadIdx.x==0) {
    const u64 wd=ctx[MODE==1?0:2],sd=ctx[MODE==1?1:3];
    const int tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
#pragma unroll
    for(int stage=0;stage<2;++stage) {
      const u32 bb=bar+stage*8;
      asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
      c2_linear_packet((u32)__cvta_generic_to_shared(sm+16384+stage*17920),wd,tile0,stage,bb);
    }
  }
}
template <int MODE>
__device__ __noinline__ void cta_pass_tma(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int NT=1,KS=1;
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }

  char* const wstage=sm+16384;
  char* const sstage=sm+32768;

  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  u64 wd=0,sd=0; int tile0=0;
  if(threadIdx.x==0) {
    wd=ctx[MODE==1?0:2];sd=ctx[MODE==1?1:3];
    tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
  }
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = (grp + 1 < NGRP);
    c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);
    const char* sfp=sstage+(grp&1)*17920+tp*384+lane*4;
    const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256);
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
          const int next=grp+1,stage=next&1;
          const u32 bb=bar+stage*8;
          asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
          c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
        }

        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq=lds128(wstage+(grp&1)*17920+tp*4096+c*512+lane*16);
      const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):
        c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20);
      const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
      const u32 sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
  if(threadIdx.x==0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");
  }

#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}
#endif


// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  if constexpr (KS == 1 && NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
#if NTMAX_ == 1
    if constexpr(KS==1&&NT==1) {
    cta_pass_tma<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
    } else
#endif
    {
    cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
    }
  }
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri) {
  const int tg0 = 32 * p;
  const int ptok = min(32, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = C2_NWARPS / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * (64 * 32) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + (lane >> 2);
  const uint4* wpo = Wo + tile * (64 * 32) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
#if NTMAX_ == 1
  if(KS==1)c2_tma_begin<MODE>(smem_all,wpo);
#endif
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(32 * C2_NWARPS, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff
#if NTMAX_ == 1
             ,const void* tmw1,const void* tms1,const void* tmw2,const void* tms2
#endif
             ) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if NTMAX_ == 1
  __shared__ __align__(8) u64 c2_prefetch_barriers[2];
  if(tid==0) {
    u64* ctx=(u64*)(smem_all+2*STAGE_MAX+8);
    ctx[6]=(u64)(u32)__cvta_generic_to_shared(c2_prefetch_barriers);
    ctx[0]=(u64)tmw1;ctx[1]=(u64)tms1;ctx[2]=(u64)tmw2;ctx[3]=(u64)tms2;
    ctx[4]=(u64)W1o;ctx[5]=(u64)W2o;
  }
#endif

#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
  // Rebuild route_kernel\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  for (int e = tid; e < LC_MAX; e += blockDim.x) {
    f_cnt[e] = 0; f_ac[e] = 0; f_ae[e] = 0;
    if (e < local_count) { f_g1[e] = gs1[local_start + e]; f_g2[e] = gs2[local_start + e]; }
  }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = ids[i] - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + 31) >> 5; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == LC_MAX && tid == LC_MAX - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[LC_MAX] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (C2_NWARPS / KS1));
  const int total2 = npass_total * (256 / (C2_NWARPS / KS2));
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = C2_NWARPS / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(32, s_info[lo].cnt - 32 * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
#if NTMAX_ == 1
    const char* packet=(const char*)(p1?tmw1:tmw2)+(tile>>2)*8*17920;
    for(int group=0;group<PF_GROUPS&&group<8;++group) {
      const uint4* wb=(const uint4*)(packet+group*17920+(tile&3)*4096);
      const uint4* sb=(const uint4*)(packet+group*17920+16384+(tile&3)*384);
#pragma unroll
      for(int k=0;k<4;++k)pdl_prefetch(wb+k*64+lane*2);
      if(lane<12)pdl_prefetch(sb+lane*2);
    }
#else
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
#endif
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = ids[blockIdx.x % P];
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (C2_NWARPS / KS1));
  const int total2 = npass_total * (256 / (C2_NWARPS / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, C2_NWARPS / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END
  // Baseline finalize order: f = y * (1 + w), u = f * rsqrt(mean(f^2) + eps), then the routing weight, then the slot sum
  // (y the BF16 GEMM2 output, every step rounded to FP32 as the baseline does).
  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (int s = 0; s < 8; ++s) {
      const int r = pdl_load_i(pos + t * 8 + s);
      if (r >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
        const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
        const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
        const int r = pdl_load_i(pos + t * 8 + s);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (r >= 0) {
          const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
          const float sw = slot_w[s];
          const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
          const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
          const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
'''

_LB_SMEM=54368
_LB_ROUTE_SMEM=96*1024
def _lb_rs_asm():
    result = []
    for nt in (2, 3, 4):
        nr = 4 * nt
        # Inputs after the nr read/write accumulator operands.
        inp = {name: f"%{nr + i}" for i, name in enumerate(
            ("wp", "sp", "bs", "bl", "bd", "sm", "qc", "qs", "tid"))}
        p = ["{", ".reg .pred accumulate, copy, more, claim;",
             ".reg .b32 wr<32>, aa<16>, bb<16>, sf<4>;",
             ".reg .b32 sgp, rr0, rr1, rr2, rr3, tmp;",
             ".reg .b32 grp, cur, dst, off, got;",
             ".reg .b64 wp_, sp_, bp_, ptr_, desc;",
             "setp.ne.u32 accumulate, 1, 0;",
             f"mov.u64 wp_, {inp['wp']};", f"mov.u64 sp_, {inp['sp']};",
             f"mov.u64 bp_, {inp['bs']};", "mov.u32 grp, 0;", "mov.u32 got, 0;",
             f"setp.ne.u32 copy, {inp['bl']}, 0;"]
        # First B stage, exactly the original 16-byte segments and cp.async
        # policy. No token permutation, no shared weight stage.
        for h in range(8):
            p += [f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                  f"add.u32 dst, dst, {inp['bd']};",
                  f"add.u64 ptr_, bp_, {h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(8):
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {c * 512};",
                  f"ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];"]
        p += ["RS_GROUP:", "setp.lt.u32 more, grp, 7;",
              # Preserve late queue claim at the start of the last group.
              "setp.eq.u32 claim, grp, 7;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"setp.ne.and.u64 claim, {inp['qc']}, 0, claim;",
              f"@claim atom.global.add.u32 got, [{inp['qc']}], 1;",
              "and.b32 off, grp, 1;", f"mul.lo.u32 off, off, {8 * nt * 1024};",
              f"add.u32 cur, {inp['sm']}, off;",
              "cp.async.wait_group 0;", "bar.sync 0;",
              "fence.proxy.async.shared::cta;",
              "xor.b32 off, grp, 1;", "and.b32 off, off, 1;",
              f"mul.lo.u32 off, off, {8 * nt * 1024};",
              f"add.u32 off, {inp['sm']}, off;",
              f"add.u32 off, off, {inp['bd']};",
              "and.pred copy, copy, more;"]
        for h in range(8):
            p += [f"add.u32 dst, off, {h * nt * 1024};",
                  f"add.u64 ptr_, bp_, {1024 + h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(8):
            bank = "aa" if c % 2 == 0 else "bb"
            # Two chunks' scale bytes per g in one LDG.128. Each quad of
            # lanes loads the same vector; the stored scale bytes are unique.
            if c % 2 == 0:
                p += [f"add.u64 ptr_, sp_, {(c // 2) * 128};",
                      "ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [ptr_];"]
            for s in range(4):
                q = 2 * (c % 2) + s // 2
                sel = "0x4140" if s % 2 == 0 else "0x4342"
                w = f"wr{4*c+s}"
                p += [f"prmt.b32 sgp, sf{q}, 0, {sel};",
                      "mad.lo.u32 sgp, sgp, 16, 0x76007600;",
                      f"and.b32 rr0, {w}, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr1, {w}, {w}, 10;", "and.b32 rr1, rr1, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr2, {w}, {w}, 13;", "and.b32 rr2, rr2, 0x81c081c0;",
                      f"and.b32 rr3, {w}, 0x001b001b;",
                      "mul.lo.u32 rr3, rr3, 0x4108;", "and.b32 rr3, rr3, 0x81c081c0;",
                      # Same ipm1 packed-half broadcasts, now per k16 word.
                      "{ .reg .b16 lo, hi; .reg .b32 sl, sh;",
                      "mov.b32 {lo,hi}, sgp;", "mov.b32 sl, {lo,lo};", "mov.b32 sh, {hi,hi};",
                      f"mul.rn.bf16x2 {bank}{4*s}, rr0, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+1}, rr1, sh;",
                      f"mul.rn.bf16x2 {bank}{4*s+2}, rr2, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+3}, rr3, sh;", "}"]
            # Raw packed weights are no longer needed, so refill their ring
            # slots before issuing this chunk. A banks remain untouched.
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {(8+c) * 512};",
                  f"@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];",
                  "wgmma.fence.sync.aligned;"]
            for s in range(4):
                # SW128, LBO=16, SBO=1024, base offset=0. The enclosing
                # pattern starts on a 1024-byte boundary, including NT=3.
                p += [f"add.u32 dst, cur, {c * nt * 1024 + s * 32};",
                      "shr.u32 dst, dst, 4;", "cvt.u64.u32 desc, dst;",
                      "or.b64 desc, desc, 0x4000004000010000;"]
                outs = ",".join(f"%{i}" for i in range(nr))
                ars = ",".join(f"{bank}{4*s+i}" for i in range(4))
                p += [f"wgmma.mma_async.sync.aligned.m64n{8*nt}k16.f32.bf16.bf16 "
                      f"{{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;"]
            p += ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 1;"]
            # wait1 retires the preceding chunk. At c+1, its A bank is
            # still distinct; at c+2 it is safe to overwrite this bank.
        p += ["wgmma.wait_group.sync.aligned 0;",  # B stage retirement, once per 512 K
              "add.u64 wp_, wp_, 4096;", "add.u64 sp_, sp_, 512;",
              "add.u64 bp_, bp_, 1024;", "add.u32 grp, grp, 1;",
              "@more bra RS_GROUP;",
              f"setp.ne.u64 claim, {inp['qc']}, 0;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"@claim st.shared.u32 [{inp['qs']}], got;", "}"]
        body = "\n".join('      "' + line + '\\n"' for line in p)
        outputs = ", ".join(f'"+&f"(acc[{i}])' for i in range(nr))
        inputs = ('"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), '
                  '"r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)')
        for mode, policy in ((1, "ca"), (2, "cg")):
            result.append(f'''
__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,
    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,
    u32 sm, int* qc, u32 qs) {{
  asm volatile(
{body.replace('%CP%', policy)}
    : {outputs}
    : {inputs}
    : "memory");
}}
''')
    result.append('''
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, u32 sm, int* qc, u32 qs) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  }
}
''')
    return "\n".join(result)
class _LBMod:
    """The three kernels of one build, loaded from an NVRTC-compiled cubin."""

    def __init__(self, src, dev_index, block=256, smem=_LB_SMEM):
        self.block, self.smem = block, smem
        major, minor = torch.cuda.get_device_capability(dev_index)
        if major != 9 or minor != 0:
            raise RuntimeError("muse_moe_w4a16: this RS WGMMA candidate requires CUDA sm_90a")
        cubin, _ = _cupy_compiler.compile_using_nvrtc(src.replace("%RS_ASM%", _lb_rs_asm()),
                                                   options=("--std=c++17", "--gpu-architecture=sm_90a"))
        with cupy.cuda.Device(dev_index):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {}
            for n in ("route_kernel", "fused_kernel", "combine_kernel"):
                f = self.module.get_function(n)
                smem = self.smem if n == "fused_kernel" else (_LB_ROUTE_SMEM if n == "route_kernel" else 0)  # route: 4 B per (token, slot) pair
                if smem:
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr),
                                                 cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f"cuFuncSetAttribute failed: {err}")
                self.fns[n] = f
            # fused CTAs per SM: static first items need the whole grid co-resident
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(cu.CUfunction(self.fns["fused_kernel"].ptr), self.block, self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {err}")
            self.occ = int(nb)

    def get_function(self, name):
        return self.fns[name]
def _lb_kernel(data, st):
    M, ls, lc = _check_inputs(data, st)
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    dev = x.device
    if M == 0:
        return torch.zeros((0, H), dtype=torch.bfloat16, device=dev)
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod=_lb_module(didx,st)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty(P, dtype=torch.float32, device=dev)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    x = x.contiguous(); ids = ids.contiguous(); tw = tw.contiguous()
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _LB_SMS:
        _LB_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    grid=_LB_SMS[didx]*4
    qoff=max(grid-2,0) if mod.occ>=4 else 0
    with torch.cuda.device(dev):
        _launch(mod.get_function("route_kernel"), 1, 1024, 4 * P, sp,
                (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr()))
        _launch(mod.get_function("fused_kernel"), grid, mod.block, mod.smem, sp,
                (st["w13_w"].data_ptr(), st["w13_s"].data_ptr(), x.data_ptr(), inter.data_ptr(),
                 st["w2_w"].data_ptr(), st["w2_s"].data_ptr(), y.data_ptr(), st["nw"].data_ptr(), ss.data_ptr(),
                 meta.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
                 st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(),
                 i32(qoff),st['_lb_ws1'].data_ptr(),st['_lb_ws1'].data_ptr(),
                 st['_lb_ws2'].data_ptr(),st['_lb_ws2'].data_ptr()), pdl=st["pdl"])
        _launch(mod.get_function("combine_kernel"), M, 256, 0, sp,
                (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr(), i32(M)), pdl=st["pdl"])
    return out
def _lb_prepare_pack(st):
    compressed=[];bases=[]
    for prefix,ntiles in [('w13',512),('w2',256)]:
        raw=st[prefix+'_old_s'].view(torch.uint8)
        lo=int(raw.min().item());hi=int(raw.max().item())
        if hi-lo>63:
            st['_lb_on']=False
            return st
        e=raw.shape[0]
        delta=raw.reshape(e,ntiles,8,32,16).to(torch.int32)-lo
        words=torch.zeros((*delta.shape[:-1],3),dtype=torch.int32,device=raw.device)
        for j in range(16):
            bit=j*6;word=bit//32;shift=bit%32
            words[...,word]|=delta[...,j]<<shift
            if shift>26:words[...,word+1]|=delta[...,j]>>(32-shift)
        compressed.append(words.transpose(-1,-2).contiguous().view(torch.uint8))
        bases.append(lo)
    st['_lb_bases']=tuple(bases);st['_lb_on']=True
    for k,prefix,ntiles in [(1,'w13',512),(2,'w2',256)]:
        w=st[prefix+'_old_w'].view(torch.uint8);s=compressed[k-1];e=w.shape[0]
        ww=w.reshape(e,ntiles//4,4,8,4096).permute(0,1,3,2,4).reshape(e,ntiles//4,8,16384)
        ss=s.reshape(e,ntiles//4,4,8,384).permute(0,1,3,2,4).reshape(e,ntiles//4,8,1536)
        st['_lb_ws'+str(k)]=torch.cat((ww,ss),dim=-1).contiguous()
    return st
_LB_MODS={};_LB_SMS={}
def _lb_module(didx,st):
    bases=tuple(st['_lb_bases']);key=(didx,bases)
    m=_LB_MODS.get(key)
    if m is None:
        prefix='#define NTMAX_ 1\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 1\n'
        prefix+=f'#define C2_WS_BASE1 {bases[0]}\n#define C2_WS_BASE2 {bases[1]}\n'
        m=_LBMod(prefix+_LB_CUDA_SRC,didx,128,_LB_SMEM);_LB_MODS[key]=m
    return m
_lb_prepare_base=prepare
def prepare(weights):
    st=_lb_prepare_pack(_lb_prepare_base(weights))
    if st['_lb_on']:
        dev=weights['w13'].device
        _lb_module(dev.index if dev.index is not None else torch.cuda.current_device(),st)
    return st
_lb_kernel_base=kernel_fn
def kernel_fn(data,st):
    m=data['hidden_states'].shape[0]
    if 2<=m<=8 and data['config']['local_count']==32 and st['_lb_on']:
        return _lb_kernel(data,st)
    return _lb_kernel_base(data,st)

import base64 as _l16p_b64,zlib as _l16p_zlib
_L16P_CUDA_SRC='''#ifndef C2_WS_BASE1
#define C2_WS_BASE1 0
#define C2_WS_BASE2 0
#endif
#define PHASE_BASE(MODE) ((MODE)==1?C2_WS_BASE1:C2_WS_BASE2)

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2) {
  pdl_launch();  // PDL_A_ROUTE_TRIGGER: one CTA, unconditional, before any route outputs
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + 31) >> 5;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[local_start + ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[local_start + ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#define CH 8
#ifndef NWARPS_
#define NWARPS_ 8
#endif
#define STAGE_MAX (NTMAX_ == 2 ? 26112 : (CH * 4096))
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
%RS_ASM%

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || more) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}

#if NTMAX_ == 2
__device__ __forceinline__ void c2_tma_copy3(u32 dst,const void* desc,int k,int n,u32 bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {0, %2, %3}], [%4];"
               :: "r"(dst),"l"(desc),"r"(k),"r"(n),"r"(bar) : "memory");
}
__device__ __forceinline__ void c2_tma_wait(u32 bar,int parity) {
  asm volatile("{ .reg .pred done;\\n"
               "TMA_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done,[%0],%1;\\n"
               "@!done bra TMA_WAIT; }"
               :: "r"(bar),"r"(parity) : "memory");
}

__device__ __forceinline__ void c2_linear_packet(u32 dst,u64 base,int tile,int group,u32 bar) {
  const u64 src=base+((u64)(tile>>2)*8+group)*17920;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0],[%1],17920,[%2];" :: "r"(dst),"l"(src),"r"(bar):"memory");
}
template<int MODE>
__device__ __forceinline__ void c2_tma_begin(char* sm,const uint4* wp) {
  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  if(threadIdx.x==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if(threadIdx.x==0) {
    const u64 wd=ctx[MODE==1?0:2],sd=ctx[MODE==1?1:3];
    const int tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
#pragma unroll
    for(int stage=0;stage<2;++stage) {
      const u32 bb=bar+stage*8;
      asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
      c2_linear_packet((u32)__cvta_generic_to_shared(sm+16384+stage*17920),wd,tile0,stage,bb);
    }
  }
}
template <int MODE>
__device__ __noinline__ void cta_pass_tma(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int NT=1,KS=1;
  if(cnt>8)c2_tma_begin<MODE>(sm,wp);
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }

  char* const wstage=sm+16384;
  char* const sstage=sm+32768;

  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  u64 wd=0,sd=0; int tile0=0;
  if(threadIdx.x==0) {
    wd=ctx[MODE==1?0:2];sd=ctx[MODE==1?1:3];
    tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
  }
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = (grp + 1 < NGRP);
    c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);
    const char* sfp=sstage+(grp&1)*17920+tp*384+lane*4;
    const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256);
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
          const int next=grp+1,stage=next&1;
          const u32 bb=bar+stage*8;
          asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
          c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
        }

        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq=lds128(wstage+(grp&1)*17920+tp*4096+c*512+lane*16);
      const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):
        c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20);
      const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
      const u32 sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
  if(threadIdx.x==0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");
  }

#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[base + ti], p);
        }
      }
    }
  }
}
#endif
template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  if constexpr (KS == 1 && NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
#if NTMAX_ == 2
    if constexpr(KS==1&&NT==1) {
    cta_pass_tma<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
    } else
#endif
    {
    cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
    }
  }
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri) {
  const int tg0 = 32 * p;
  const int ptok = min(32, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = NWARPS_ / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * (64 * 32) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + (lane >> 2);
  const uint4* wpo = Wo + tile * (64 * 32) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
#if NTMAX_ == 2
  if(KS==1&&cnt<=8)c2_tma_begin<MODE>(smem_all,wpo);
#endif
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(32 * NWARPS_, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff
#if NTMAX_ == 2
             ,const void* tmw1,const void* tms1,const void* tmw2,const void* tms2
#endif
             ) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if NTMAX_ == 2
  __shared__ __align__(8) u64 c2_prefetch_barriers[2];
  if(tid==0) {
    u64* ctx=(u64*)(smem_all+2*STAGE_MAX+8);
    ctx[6]=(u64)(u32)__cvta_generic_to_shared(c2_prefetch_barriers);
    ctx[0]=(u64)tmw1;ctx[1]=(u64)tms1;ctx[2]=(u64)tmw2;ctx[3]=(u64)tms2;
    ctx[4]=(u64)W1o;ctx[5]=(u64)W2o;
  }
#endif

#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
  // Rebuild route_kernel\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  for (int j = tid; j < LC_MAX; j += blockDim.x) { f_cnt[j] = 0; f_ac[j] = 0; f_ae[j] = 0;
    if (j < local_count) { f_g1[j] = gs1[local_start + j]; f_g2[j] = gs2[local_start + j]; } }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = ids[i] - local_start;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + 31) >> 5; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == blockDim.x && tid == blockDim.x - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[blockDim.x] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (NWARPS_ / KS1));
  const int total2 = npass_total * (256 / (NWARPS_ / KS2));
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = NWARPS_ / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(32, s_info[lo].cnt - 32 * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
    if(rs) {
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
    } else {
    const char* packet=(const char*)(p1?tmw1:tmw2)+(tile>>2)*8*17920;
    for(int group=0;group<PF_GROUPS&&group<8;++group) {
      const uint4* wb=(const uint4*)(packet+group*17920+(tile&3)*4096);
      const uint4* sb=(const uint4*)(packet+group*17920+16384+(tile&3)*384);
#pragma unroll
      for(int k=0;k<4;++k)pdl_prefetch(wb+k*64+lane*2);
      if(lane<12)pdl_prefetch(sb+lane*2);
    }
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = ids[blockIdx.x % P];
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (NWARPS_ / KS1));
  const int total2 = npass_total * (256 / (NWARPS_ / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, NWARPS_ / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int* pos = meta + META_POS;
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END
  // Baseline finalize order: f = y * (1 + w), u = f * rsqrt(mean(f^2) + eps), then the routing weight, then the slot sum
  // (y the BF16 GEMM2 output, every step rounded to FP32 as the baseline does).
  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (int s = 0; s < 8; ++s) {
      const int r = pdl_load_i(pos + t * 8 + s);
      if (r >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
        const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
        const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
        const int r = pdl_load_i(pos + t * 8 + s);
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (r >= 0) {
          const float inv = rsqrtf(__fadd_rn(__fmul_rn(pdl_load_f(ss + r), 1.f / 4096.f), 1e-8f));
          const float sw = slot_w[s];
          const uint4* yp = (const uint4*)(y + (long long)r * 4096 + tid * 16);
          const uint4 a = pdl_load_u4(yp), b = pdl_load_u4(yp + 1);
          const u32 yr[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
}
'''

_L16P_SMEM=53344
_L16P_ROUTE_SMEM=96*1024
def _l16p_rs_asm():
    result = []
    for nt in (2, 3, 4):
        nr = 4 * nt
        # Inputs after the nr read/write accumulator operands.
        inp = {name: f"%{nr + i}" for i, name in enumerate(
            ("wp", "sp", "bs", "bl", "bd", "sm", "qc", "qs", "tid"))}
        p = ["{", ".reg .pred accumulate, copy, more, claim;",
             ".reg .b32 wr<32>, aa<16>, bb<16>, sf<4>;",
             ".reg .b32 sgp, rr0, rr1, rr2, rr3, tmp;",
             ".reg .b32 grp, cur, dst, off, got;",
             ".reg .b64 wp_, sp_, bp_, ptr_, desc;",
             "setp.ne.u32 accumulate, 1, 0;",
             f"mov.u64 wp_, {inp['wp']};", f"mov.u64 sp_, {inp['sp']};",
             f"mov.u64 bp_, {inp['bs']};", "mov.u32 grp, 0;", "mov.u32 got, 0;",
             f"setp.ne.u32 copy, {inp['bl']}, 0;"]
        # First B stage, exactly the original 16-byte segments and cp.async
        # policy. No token permutation, no shared weight stage.
        for h in range(8):
            p += [f"add.u32 dst, {inp['sm']}, {h * nt * 1024};",
                  f"add.u32 dst, dst, {inp['bd']};",
                  f"add.u64 ptr_, bp_, {h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(8):
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {c * 512};",
                  f"ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];"]
        p += ["RS_GROUP:", "setp.lt.u32 more, grp, 7;",
              # Preserve late queue claim at the start of the last group.
              "setp.eq.u32 claim, grp, 7;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"setp.ne.and.u64 claim, {inp['qc']}, 0, claim;",
              f"@claim atom.global.add.u32 got, [{inp['qc']}], 1;",
              "and.b32 off, grp, 1;", f"mul.lo.u32 off, off, {8 * nt * 1024};",
              f"add.u32 cur, {inp['sm']}, off;",
              "cp.async.wait_group 0;", "bar.sync 0;",
              "fence.proxy.async.shared::cta;",
              "xor.b32 off, grp, 1;", "and.b32 off, off, 1;",
              f"mul.lo.u32 off, off, {8 * nt * 1024};",
              f"add.u32 off, {inp['sm']}, off;",
              f"add.u32 off, off, {inp['bd']};",
              "and.pred copy, copy, more;"]
        for h in range(8):
            p += [f"add.u32 dst, off, {h * nt * 1024};",
                  f"add.u64 ptr_, bp_, {1024 + h * 128};",
                  "@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;"]
        p += ["cp.async.commit_group;"]
        for c in range(8):
            bank = "aa" if c % 2 == 0 else "bb"
            # Two chunks' scale bytes per g in one LDG.128. Each quad of
            # lanes loads the same vector; the stored scale bytes are unique.
            if c % 2 == 0:
                p += [f"add.u64 ptr_, sp_, {(c // 2) * 128};",
                      "ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [ptr_];"]
            for s in range(4):
                q = 2 * (c % 2) + s // 2
                sel = "0x4140" if s % 2 == 0 else "0x4342"
                w = f"wr{4*c+s}"
                p += [f"prmt.b32 sgp, sf{q}, 0, {sel};",
                      "mad.lo.u32 sgp, sgp, 16, 0x76007600;",
                      f"and.b32 rr0, {w}, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr1, {w}, {w}, 10;", "and.b32 rr1, rr1, 0x81c081c0;",
                      f"shf.l.wrap.b32 rr2, {w}, {w}, 13;", "and.b32 rr2, rr2, 0x81c081c0;",
                      f"and.b32 rr3, {w}, 0x001b001b;",
                      "mul.lo.u32 rr3, rr3, 0x4108;", "and.b32 rr3, rr3, 0x81c081c0;",
                      # Same ipm1 packed-half broadcasts, now per k16 word.
                      "{ .reg .b16 lo, hi; .reg .b32 sl, sh;",
                      "mov.b32 {lo,hi}, sgp;", "mov.b32 sl, {lo,lo};", "mov.b32 sh, {hi,hi};",
                      f"mul.rn.bf16x2 {bank}{4*s}, rr0, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+1}, rr1, sh;",
                      f"mul.rn.bf16x2 {bank}{4*s+2}, rr2, sl;",
                      f"mul.rn.bf16x2 {bank}{4*s+3}, rr3, sh;", "}"]
            # Raw packed weights are no longer needed, so refill their ring
            # slots before issuing this chunk. A banks remain untouched.
            regs = ",".join(f"wr{4*c+i}" for i in range(4))
            p += [f"add.u64 ptr_, wp_, {(8+c) * 512};",
                  f"@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];",
                  "wgmma.fence.sync.aligned;"]
            for s in range(4):
                # SW128, LBO=16, SBO=1024, base offset=0. The enclosing
                # pattern starts on a 1024-byte boundary, including NT=3.
                p += [f"add.u32 dst, cur, {c * nt * 1024 + s * 32};",
                      "shr.u32 dst, dst, 4;", "cvt.u64.u32 desc, dst;",
                      "or.b64 desc, desc, 0x4000004000010000;"]
                outs = ",".join(f"%{i}" for i in range(nr))
                ars = ",".join(f"{bank}{4*s+i}" for i in range(4))
                p += [f"wgmma.mma_async.sync.aligned.m64n{8*nt}k16.f32.bf16.bf16 "
                      f"{{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;"]
            p += ["wgmma.commit_group.sync.aligned;", "wgmma.wait_group.sync.aligned 1;"]
            # wait1 retires the preceding chunk. At c+1, its A bank is
            # still distinct; at c+2 it is safe to overwrite this bank.
        p += ["wgmma.wait_group.sync.aligned 0;",  # B stage retirement, once per 512 K
              "add.u64 wp_, wp_, 4096;", "add.u64 sp_, sp_, 512;",
              "add.u64 bp_, bp_, 1024;", "add.u32 grp, grp, 1;",
              "@more bra RS_GROUP;",
              f"setp.ne.u64 claim, {inp['qc']}, 0;",
              f"setp.eq.and.u32 claim, {inp['tid']}, 0, claim;",
              f"@claim st.shared.u32 [{inp['qs']}], got;", "}"]
        body = "\n".join('      "' + line + '\\n"' for line in p)
        outputs = ", ".join(f'"+&f"(acc[{i}])' for i in range(nr))
        inputs = ('"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), '
                  '"r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)')
        for mode, policy in ((1, "ca"), (2, "cg")):
            result.append(f'''
__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,
    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,
    u32 sm, int* qc, u32 qs) {{
  asm volatile(
{body.replace('%CP%', policy)}
    : {outputs}
    : {inputs}
    : "memory");
}}
''')
    result.append('''
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, u32 sm, int* qc, u32 qs) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
  }
}
''')
    return "\n".join(result)
class _L16PMod:
    """The three kernels of one build, loaded from an NVRTC-compiled cubin."""

    def __init__(self, src, dev_index, block=256, smem=_L16P_SMEM):
        self.block, self.smem = block, smem
        major, minor = torch.cuda.get_device_capability(dev_index)
        if major != 9 or minor != 0:
            raise RuntimeError("muse_moe_w4a16: this RS WGMMA candidate requires CUDA sm_90a")
        cubin, _ = _cupy_compiler.compile_using_nvrtc(src.replace("%RS_ASM%", _l16p_rs_asm()),
                                                   options=("--std=c++17", "--gpu-architecture=sm_90a"))
        with cupy.cuda.Device(dev_index):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {}
            for n in ("route_kernel", "fused_kernel", "combine_kernel"):
                f = self.module.get_function(n)
                smem = self.smem if n == "fused_kernel" else (_L16P_ROUTE_SMEM if n == "route_kernel" else 0)  # route: 4 B per (token, slot) pair
                if smem:
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr),
                                                 cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f"cuFuncSetAttribute failed: {err}")
                self.fns[n] = f
            # fused CTAs per SM: static first items need the whole grid co-resident
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(cu.CUfunction(self.fns["fused_kernel"].ptr), self.block, self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed: {err}")
            self.occ = int(nb)

    def get_function(self, name):
        return self.fns[name]
def _l16p_kernel(data, st):
    M, ls, lc = _check_inputs(data, st)
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    dev = x.device
    if M == 0:
        return torch.zeros((0, H), dtype=torch.bfloat16, device=dev)
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod=_l16p_module(didx,st)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty(P, dtype=torch.float32, device=dev)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    x = x.contiguous(); ids = ids.contiguous(); tw = tw.contiguous()
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _L16P_SMS:
        _L16P_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    grid=_L16P_SMS[didx]*4
    qoff=max(grid-2,0) if mod.occ>=4 else 0
    with torch.cuda.device(dev):
        _launch(mod.get_function("route_kernel"), 1, 1024, 4 * P, sp,
                (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr()))
        _launch(mod.get_function("fused_kernel"), grid, mod.block, mod.smem, sp,
                (st["w13_w"].data_ptr(), st["w13_s"].data_ptr(), x.data_ptr(), inter.data_ptr(),
                 st["w2_w"].data_ptr(), st["w2_s"].data_ptr(), y.data_ptr(), st["nw"].data_ptr(), ss.data_ptr(),
                 meta.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
                 st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(),
                 i32(qoff),st['_l16p_ws1'].data_ptr(),st['_l16p_ws1'].data_ptr(),
                 st['_l16p_ws2'].data_ptr(),st['_l16p_ws2'].data_ptr()), pdl=st["pdl"])
        _launch(mod.get_function("combine_kernel"), M, 256, 0, sp,
                (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr(), i32(M)), pdl=st["pdl"])
    return out
def _l16p_prepare_pack(st):
    compressed=[];bases=[]
    for prefix,ntiles in [('w13',512),('w2',256)]:
        raw=st[prefix+'_old_s'].view(torch.uint8)
        lo=int(raw.min().item());hi=int(raw.max().item())
        if hi-lo>63:
            st['_l16p_on']=False
            return st
        e=raw.shape[0]
        delta=raw.reshape(e,ntiles,8,32,16).to(torch.int32)-lo
        words=torch.zeros((*delta.shape[:-1],3),dtype=torch.int32,device=raw.device)
        for j in range(16):
            bit=j*6;word=bit//32;shift=bit%32
            words[...,word]|=delta[...,j]<<shift
            if shift>26:words[...,word+1]|=delta[...,j]>>(32-shift)
        compressed.append(words.transpose(-1,-2).contiguous().view(torch.uint8))
        bases.append(lo)
    st['_l16p_bases']=tuple(bases);st['_l16p_on']=True
    for k,prefix,ntiles in [(1,'w13',512),(2,'w2',256)]:
        w=st[prefix+'_old_w'].view(torch.uint8);s=compressed[k-1];e=w.shape[0]
        ww=w.reshape(e,ntiles//4,4,8,4096).permute(0,1,3,2,4).reshape(e,ntiles//4,8,16384)
        ss=s.reshape(e,ntiles//4,4,8,384).permute(0,1,3,2,4).reshape(e,ntiles//4,8,1536)
        st['_l16p_ws'+str(k)]=torch.cat((ww,ss),dim=-1).contiguous()
    return st
_L16P_MODS={};_L16P_SMS={}
def _l16p_module(didx,st):
    bases=tuple(st['_l16p_bases']);key=(didx,bases)
    m=_L16P_MODS.get(key)
    if m is None:
        prefix='#define NTMAX_ 2\n#define NWARPS_ 4\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 1\n'
        prefix+=f'#define C2_WS_BASE1 {bases[0]}\n#define C2_WS_BASE2 {bases[1]}\n'
        m=_L16PMod(prefix+_L16P_CUDA_SRC,didx,128,_L16P_SMEM);_L16P_MODS[key]=m
    return m
_l16p_prepare_base=prepare
def prepare(weights):
    st=_l16p_prepare_base(weights)
    if st.get('_lb_on',False):
        st['_l16p_on']=True;st['_l16p_bases']=st['_lb_bases']
        st['_l16p_ws1']=st['_lb_ws1'];st['_l16p_ws2']=st['_lb_ws2']
    else:
        st=_l16p_prepare_pack(st)
    if st['_l16p_on']:
        dev=weights['w13'].device
        _l16p_module(dev.index if dev.index is not None else torch.cuda.current_device(),st)
    return st
_l16p_kernel_base=kernel_fn
def kernel_fn(data,st):
    m=data['hidden_states'].shape[0]
    if 9<=m<=16 and data['config']['local_count']==32 and st['_l16p_on']:
        return _l16p_kernel(data,st)
    return _l16p_kernel_base(data,st)


# ---- moe2 rot1 (2026-10-27): one rotate per decoded word instead of two (bit-identical) ----
# decode_word / st_decode / every RS-asm decode computes r1 = rotl(W,10) & M and r2 = rotl(W,13) & M with two SHF (ALU pipe,
# half rate on sm_90). Since every bit of M = 0x81C081C0 sits at position >= 3, rotl(W,13) & M == (rotl(W,10) << 3) & M,
# so r2 reuses r1's rotate and the shift by 3 is a multiply (IMAD on the FMA pipe). Same bits, one fewer ALU op per word.
# (Idea: the moe2 SE2 builder's decode search, 2026-10-27.)
_ROT1_CPP = [
    ("  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;\n  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;\n",
     "  const u32 t10 = __funnelshift_l(W, W, 10);\n  u32 r1 = t10 & MSK_ALL;\n  u32 r2 = (t10 * 8u) & MSK_ALL;   // rot1: == rotl(W,13) & MSK_ALL\n"),
    ("  const u32 r1 = __funnelshift_l(W,W,10) & 0x81c081c0u;\n  const u32 r2 = __funnelshift_l(W,W,13) & 0x81c081c0u;\n",
     "  const u32 t10 = __funnelshift_l(W,W,10);\n  const u32 r1 = t10 & 0x81c081c0u;\n  const u32 r2 = (t10 * 8u) & 0x81c081c0u;   // rot1\n"),
]


def _rot1_src(src):
    n = 0
    for old, new in _ROT1_CPP:
        k = src.count(old)
        src = src.replace(old, new)
        n += k
    if n == 0:
        raise RuntimeError("rot1: no decode site in source")
    return src


def _rot1_asm(asm):
    import re as _re
    sep = r'(\\n"\s*")'
    pat = _re.compile(r"shf\.l\.wrap\.b32 rr1, (\w+), \1, 10;" + sep + r"and\.b32 rr1, rr1, 0x81c081c0;" + sep +
                      r"shf\.l\.wrap\.b32 rr2, \1, \1, 13;" + sep + r"and\.b32 rr2, rr2, 0x81c081c0;")
    out, n = pat.subn(lambda m: ("shf.l.wrap.b32 rr1, %s, %s, 10;%smul.lo.u32 rr2, rr1, 8;%sand.b32 rr1, rr1, 0x81c081c0;%s"
                                 "and.b32 rr2, rr2, 0x81c081c0;" % (m.group(1), m.group(1), m.group(2), m.group(3), m.group(4))), asm)
    if n == 0:
        raise RuntimeError("rot1: no decode site in RS asm")
    return out


# ---- moe2 fk1 (2026-10-27, port of redesign's gp2var/fk1_inplace.py): whole-K B tile resident for NT1 KS1 items ----
# In the 8-warp builds (2 x 32 KB stage area) an NT1 KS1 item's activation tile (8 groups x 8 KB = 64 KB) is cp.async'd
# once and waited once instead of a cp_wait + __syncthreads + next-stage copy per 512-K group. Same math and registers.
# Applies to _REUSE64_CUDA_SRC (v128/v256 cold-expert NT1 passes) and _ORIGINAL_CUDA_SRC (8-warp base builds); NOT to the
# 4-warp half build CUDA_SRC (32 KB stage area).
_FK1 = [
    ('''#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }''', '''  constexpr bool fk = (NT == 1 && KS == 1);      // fk1: full-K B resident for NT1 KS1 items (64 KB = both stages)
  if (fk) {
    if (bl0) {
#pragma unroll 1
      for (int k = 0; k < NGRP; ++k) {
#pragma unroll
        for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
      }
    }
    cp_commit();
  } else {
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  }'''),
    ('  uint4 sq = ldg_stream(spc);\n', '  uint4 sq = ldg_stream(spc);\n  if (fk) { cp_wait<0>(); __syncthreads(); }\n'),
    ('    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;',
     '    const u32 so = fk ? (u32)grp * (u32)STAGE_BYTES : (u32)(grp & 1) * (u32)STAGE_BYTES;'),
    ('''      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();''', '''      if (c == 0 && !fk) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();'''),
]


def _fk1_patch(src):
    for old, new in _FK1:
        if src.count(old) != 1:
            raise RuntimeError("fk1 anchor x%d: %r" % (src.count(old), old[:60]))
        src = src.replace(old, new)
    return src


# ---- moe2 cmb2 (2026-10-27): combine_kernel with every slot read issued before any use ----
# S5's combine walks the 8 routing slots with a dependent chain per slot (pos -> branch -> ss/y loads -> math, and the
# torch-order k loop is `#pragma unroll 1`), i.e. up to 8-16 serial L2 round trips after the PDL wait (timeline: 2.4-3.4 us
# from comb_wait to comb_end). cmb2 loads pos[8] with two vector loads, then every live slot's ss and y row, then runs the
# original arithmetic operation for operation (bit-identical output). The reuse64 copy keeps its per-warp ss-partial
# reduction but issues the y loads first.
_CMB2_A = "  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads\n  // PDL_A_COMBINE_PROLOGUE_END\n"
_CMB2_B = "  uint4 o[2];\n  u32* op = (u32*)o;\n"

_CMB2_LOADS = '''  // CMB2: pos[8] in two vector loads, then every live slot\'s ss and y row before any use
  int rr[8];
  {
    int4 p0, p1;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p0.x), "=r"(p0.y), "=r"(p0.z), "=r"(p0.w) : "l"(pos + t * 8) : "memory");
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p1.x), "=r"(p1.y), "=r"(p1.z), "=r"(p1.w) : "l"(pos + t * 8 + 4) : "memory");
    rr[0] = p0.x; rr[1] = p0.y; rr[2] = p0.z; rr[3] = p0.w; rr[4] = p1.x; rr[5] = p1.y; rr[6] = p1.z; rr[7] = p1.w;
  }
  uint4 ya[8], yb[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ya[s] = make_uint4(0u, 0u, 0u, 0u); yb[s] = ya[s];
    if (rr[s] >= 0) {
      const uint4* yp = (const uint4*)(y + (long long)rr[s] * 4096 + tid * 16);
      ya[s] = pdl_load_u4(yp); yb[s] = pdl_load_u4(yp + 1);
    }
  }
'''

_CMB2_MATH = '''  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (rr[s] >= 0) {
        const float inv = %INV%;
        const float sw = slot_w[s];
        const u32 yr[8] = {ya[s].x, ya[s].y, ya[s].z, ya[s].w, yb[s].x, yb[s].y, yb[s].z, yb[s].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (rr[s] >= 0) {
          const float inv = %INV%;
          const float sw = slot_w[s];
          const u32 yr[8] = {ya[s].x, ya[s].y, ya[s].z, ya[s].w, yb[s].x, yb[s].y, yb[s].z, yb[s].w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
'''

_CMB2_SS_PLAIN = r'''  float ssv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) ssv[s] = (rr[s] >= 0) ? pdl_load_f(ss + rr[s]) : 0.f;
'''

_CMB2_SS_R64 = '''  // Eight warps independently reduce the eight routing slots (as before; the row comes from the vector pos load).
  __shared__ float partial_inv[8];
  const int nslot = tid >> 5, nlane = tid & 31;
  const int nrow = pdl_load_i(pos + t * 8 + nslot);
  float nsum = 0.f;
  if (nrow >= 0) {
    const float* np = ss + (long long)nrow * 256 + nlane;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) nsum += pdl_load_f(np + ni * 32);
    #pragma unroll
    for (int nd = 16; nd; nd >>= 1) nsum += __shfl_xor_sync(0xffffffffu, nsum, nd);
  }
  if (nlane == 0) partial_inv[nslot] = rsqrtf(__fadd_rn(__fmul_rn(nsum, 1.f / 4096.f), 1e-8f));
  __syncthreads();
'''


def _cmb2_patch(src, r64=False):
    i = src.index(_CMB2_A, src.index("combine_kernel("))
    j = src.index(_CMB2_B, i)
    old = src[i:j]
    if r64:
        assert "partial_inv[s]" in old and "__shared__ float partial_inv[8];" in old, "cmb2: unexpected reuse64 combine"
        new = _CMB2_A + _CMB2_LOADS + _CMB2_SS_R64 + _CMB2_MATH.replace("%INV%", "partial_inv[s]")
    else:
        assert "pdl_load_f(ss + r)" in old and "partial_inv" not in old, "cmb2: unexpected combine"
        new = (_CMB2_A + _CMB2_LOADS + _CMB2_SS_PLAIN +
               _CMB2_MATH.replace("%INV%", "rsqrtf(__fadd_rn(__fmul_rn(ssv[s], 1.f / 4096.f), 1e-8f))"))
    return src[:i] + new + src[j:]


# ---- moe2 S6 (rot1+fk1+cmb2): import-time patches of S5's kernel sources; S5's prepare() builds the patched modules ----
# rot1 only on the reuse64 (v128/v256) engine: C++ decode_word + its RS asm (H200: +0.4/+0.5% there, -1..-1.8% on NT1 paths)
_REUSE64_CUDA_SRC = _rot1_src(_REUSE64_CUDA_SRC)
_s6_reuse64_rs_asm = _reuse64_rs_asm
_S6_R64_ASM = []


def _reuse64_rs_asm():
    if not _S6_R64_ASM:
        _S6_R64_ASM.append(_rot1_asm(_s6_reuse64_rs_asm()))
    return _S6_R64_ASM[0]

# cmb2 only in the M < 128 builds (H200: d16 +0.54%, d32 +0.52%, v8 +0.87%; reuse64 -0.2% so it keeps its combine)
for _nm in ("CUDA_SRC", "_ORIGINAL_CUDA_SRC", "_LB_CUDA_SRC", "_L16P_CUDA_SRC"):
    globals()[_nm] = _cmb2_patch(globals()[_nm])

# op1: ptxas sank st_gemm2's ring-prefill LDGs below griddepcontrol.wait (ACQBULK); a never-taken branch on a runtime
# kernel argument is a basic-block boundary that keeps them in front of the wait (H100 in-situ d1 +1.9..2.8%)
_S6_OP1 = "    stp_wait();  // first predecessor activation read follows this wait\n"
if _SMALL_SF6_SRC.count(_S6_OP1) != 1:
    raise RuntimeError("S6 op1 anchor")
_SMALL_SF6_SRC = _SMALL_SF6_SRC.replace(_S6_OP1, "    if(ls==0x7fffffff) asm volatile(\"trap;\");   // op1 order point\n" + _S6_OP1)

_REUSE64_CUDA_SRC = _fk1_patch(_REUSE64_CUDA_SRC)
_ORIGINAL_CUDA_SRC = _fk1_patch(_ORIGINAL_CUDA_SRC)


# ---- moe2 cmb3 (2026-10-27): combine reads its routing inputs before the PDL wait (order point keeps them there) ----
# M < 128 builds (on top of cmb2): pos[8] is route_kernel's output; the combine grid launches only after every fused CTA
# passed its own griddepcontrol.wait on route (pdl_wait precedes pdl_launch in fused_kernel), so pos is complete and in L2
# when the combine starts; ld.global.cg never hits a stale L1 line. The two vector pos loads move above pdl_wait, and a
# never-taken branch on the kernel argument M keeps ptxas from sinking them below ACQBULK. After the wait only the y and
# ss loads remain (one round trip instead of two). Output bit-identical.
# S1 st_combine: ids[slot] and tw (call inputs) load before stp_wait (order point on ls); after the wait ss -> Y remain.
_CMB3_WAIT = "  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads\n  // PDL_A_COMBINE_PROLOGUE_END\n"
_CMB3_POS = ('''  // CMB2: pos[8] in two vector loads, then every live slot\'s ss and y row before any use
  int rr[8];
  {
    int4 p0, p1;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p0.x), "=r"(p0.y), "=r"(p0.z), "=r"(p0.w) : "l"(pos + t * 8) : "memory");
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p1.x), "=r"(p1.y), "=r"(p1.z), "=r"(p1.w) : "l"(pos + t * 8 + 4) : "memory");
    rr[0] = p0.x; rr[1] = p0.y; rr[2] = p0.z; rr[3] = p0.w; rr[4] = p1.x; rr[5] = p1.y; rr[6] = p1.z; rr[7] = p1.w;
  }
''')
_CMB3_OP = "  if (M == 0x7fffffff) asm volatile(\"trap;\");   // cmb3 order point: the pos loads stay before griddepcontrol.wait\n"
_CMB3_S1_OLD = ("  stp_wait();  // before any predecessor-produced Y or norm pieces\n\n  const int slot=tid>>5,lane=tid&31;\n"
                "  const int rr=(unsigned)(ids[slot]-ls)<(unsigned)lc?slot:-1;\n")
_CMB3_S1_NEW = ('''  const int slot=tid>>5,lane=tid&31;
  const int c3id=ids[slot];const float c3tw=tw[tok*8+slot];
  if(ls==0x7fffffff) asm volatile("trap;");   // cmb3 order point: ids/tw (call inputs) stay before the wait
  stp_wait();  // before any predecessor-produced Y or norm pieces

  const int rr=(unsigned)(c3id-ls)<(unsigned)lc?slot:-1;
''')
_CMB3_S1_TW_OLD = "    row[slot]=rr;sw[slot]=tw[tok*8+slot];\n"
_CMB3_S1_TW_NEW = "    row[slot]=rr;sw[slot]=c3tw;\n"


def _cmb3_patch(src):
    """src must already carry cmb2's combine (M < 128 builds)."""
    old = _CMB3_WAIT + _CMB3_POS
    if src.count(old) != 1:
        raise RuntimeError("cmb3 anchor x%d" % src.count(old))
    return src.replace(old, _CMB3_POS.replace("  // CMB2: pos[8] in two vector loads, then every live slot's ss and y row before any use\n",
                                              "  // CMB3: pos[8] (route output) before the wait; ss and y rows after it\n")
                       + _CMB3_OP + _CMB3_WAIT)


def _cmb3_s1_patch(src):
    for old, new in ((_CMB3_S1_OLD, _CMB3_S1_NEW), (_CMB3_S1_TW_OLD, _CMB3_S1_TW_NEW)):
        if src.count(old) != 1:
            raise RuntimeError("cmb3 S1 anchor x%d: %r" % (src.count(old), old[:50]))
        src = src.replace(old, new)
    return src

# reuse64 (M >= 128) combine: the per-warp slot row (pos, route output) loads before the wait (same argument and order point)
_CMB3_R64_OLD = ("  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads\n  // PDL_A_COMBINE_PROLOGUE_END\n")
_CMB3_R64_ROW = "  const int nrow = pdl_load_i(pos + t * 8 + nslot);\n"


def _cmb3_r64_patch(src):
    i = src.index("combine_kernel(")
    a = src.index(_CMB3_R64_OLD, i)
    b = src.index(_CMB3_R64_ROW, a)
    if src.count(_CMB3_R64_ROW) != 1 or src[i:].count(_CMB3_R64_OLD) != 1:
        raise RuntimeError("cmb3 r64 anchors")
    head = ("  const int nslot = tid >> 5, nlane = tid & 31;\n  const int nrow = pdl_load_i(pos + t * 8 + nslot);   // CMB3: route output, before the wait\n"
            "  if (M == 0x7fffffff) asm volatile(\"trap;\");   // cmb3 order point\n")
    mid = src[a + len(_CMB3_R64_OLD):b].replace("  const int nslot = tid >> 5, nlane = tid & 31;\n", "")
    return src[:a] + head + _CMB3_R64_OLD + mid + src[b + len(_CMB3_R64_ROW):]


# ---- moe2 cmb3 layer: combine routing inputs before the PDL wait (M < 128 builds + S1 st_combine) ----
for _nm in ("CUDA_SRC", "_ORIGINAL_CUDA_SRC", "_LB_CUDA_SRC", "_L16P_CUDA_SRC"):
    globals()[_nm] = _cmb3_patch(globals()[_nm])
_SMALL_SF6_SRC = _cmb3_s1_patch(_SMALL_SF6_SRC)
_REUSE64_CUDA_SRC = _cmb3_r64_patch(_REUSE64_CUDA_SRC)


# ---- moe2 S7 l16p32 layer: L16P engine for M 17..32 (16-token sub-passes inside an item) instead of the half build ----
# H200 CHECK 0e63d5ad: bs32 x1.0084 [1.0041,1.0133] vs the half build; H100 check_sweep bs 16..33 72 cases FAILS 0.
_s7_l16p32_base = kernel_fn


def kernel_fn(data, st):
    m = data["hidden_states"].shape[0]
    if 17 <= m <= 32 and data["config"]["local_count"] == 32 and st["_l16p_on"]:
        return _l16p_kernel(data, st)
    return _s7_l16p32_base(data, st)


# ---- moe2 NR1 (2026-10-27): no route kernel at M 2..32 (LB 2..8, L16P 9..16, h2 17..32; local_count == 32) ----
# The fused kernel is the call's first launch (plain, no griddepcontrol.wait). Warp 0 of every fused CTA rebuilds
# route_kernel's per-expert table (counts, count-descending order with ties by lower index, row/pass scans,
# BF16-rounded global scales) and a row -> (token, slot) map in shared memory from topk_ids and the prepared global
# scales: one 32x32 bit transpose (lane = token -> lane = expert), one 32-step shuffle rank, two shuffles per slot;
# every CTA computes identical values, rows of an expert in token order. Phase 2 writes y and the sum of squares in
# PAIR order (row t*8+s), so the combine needs no route output: a slot is live iff its topk id is local. Cross-call
# state (queue counter, done[], ss[256]) lives in prepare()-allocated, zeroed buffers; the combine, after its PDL
# wait (the fused grid is complete), zeroes the 8 ss entries its CTA read (after a CTA barrier) and CTA 0 resets the
# counter and done[]. Every NR fused launch is followed by its combine launch; other engines never touch the state.
# Patched COPIES of cand_c3's LB / L16P / CUDA_SRC sources; cand_c3's own modules are unchanged.
_NR_DECL_ANCHOR = "#define META_POS (META_DONE + LC_MAX + 8)\n"
_NR_DECL = _NR_DECL_ANCHOR + '''// NR1 persistent state (int32 buffer): work-queue counter and done[a], a < 32; zero at prepare, reset by combine CTA 0
#define NR_CTR 0
#define NR_DONE 32
__shared__ unsigned short nr_rp[256];   // NR1: row -> pair index t*8+s (rows of an expert in token order)
__shared__ int nr_n;                    // NR1: n_act
'''
_NR_A_BEGIN = "#if FC_ON\n  // PDL_A_FUSED_PROLOGUE_BEGIN\n"
_NR_A_END = "      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }\n  __syncthreads();\n"
_NR_A_NEW = '''#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // NR1: this kernel is the call\'s first launch (plain, no dependency wait). Warp 0 rebuilds route_kernel\'s table
  // (same counts, order, row and pass offsets, BF16-rounded scales) and the row -> pair map from topk_ids and the
  // prepared global scales; identical in every CTA. Host dispatch guarantees M <= 32 and local_count <= 32.
  if (M > 32 || local_count > 32) asm volatile("trap;");
  int n_act;
  if (warp == 0) {
    const unsigned FULL = 0xffffffffu;
    int ev[8];
    {
      int4 q0 = make_int4(-1, -1, -1, -1), q1 = q0;
      if (lane < M) { q0 = __ldg((const int4*)(ids + lane * 8)); q1 = __ldg((const int4*)(ids + lane * 8 + 4)); }
      ev[0] = q0.x; ev[1] = q0.y; ev[2] = q0.z; ev[3] = q0.w; ev[4] = q1.x; ev[5] = q1.y; ev[6] = q1.z; ev[7] = q1.w;
    }
    float g1 = 0.f, g2 = 0.f;
    if (lane < local_count) { g1 = __ldg(gs1 + local_start + lane); g2 = __ldg(gs2 + local_start + lane); }
    u32 tm = 0u;                         // local experts of token `lane`
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = ev[s] - local_start;
      const bool ok = (unsigned)e < (unsigned)local_count;
      ev[s] = ok ? e : -1;
      tm |= ok ? (1u << (e & 31)) : 0u;
    }
    u32 em = tm;                         // 32x32 bit transpose: lane e gets the tokens of local expert e
#pragma unroll
    for (int w = 16; w >= 1; w >>= 1) {
      const u32 m = (w == 16) ? 0x0000FFFFu : (w == 8) ? 0x00FF00FFu : (w == 4) ? 0x0F0F0F0Fu : (w == 2) ? 0x33333333u : 0x55555555u;
      const u32 o = __shfl_xor_sync(FULL, em, w);
      em = (lane & w) ? ((em & ~m) | ((o >> w) & m)) : ((em & m) | ((o << w) & ~m));
    }
    const int c = __popc(em);            // tokens of expert `lane` (0 for lane >= local_count)
    const int key = c > 0 ? ((c << 5) | (31 - lane)) : 0;   // route\'s order: count descending, ties by lower index
    int a = 0, base = 0, cpx = 0;        // sorted position, row offset, pass offset (32-token passes)
#pragma unroll 4
    for (int f = 0; f < 32; ++f) {   // unroll 4: full unroll hoists 32 SHFL and spills in L16P
      const int kf = __shfl_sync(FULL, key, f);
      if (kf > key) { const int cf = kf >> 5; ++a; base += cf; cpx += (cf + 31) >> 5; }
    }
    const int n = __popc(__ballot_sync(FULL, c > 0));
    int tv = c + (((c + 31) >> 5) << 16);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) tv += __shfl_xor_sync(FULL, tv, d);
    if (c > 0) {
      ActInfo ai; ai.e = lane; ai.cnt = c; ai.base = base; ai.cp = cpx;
      ai.sc1 = bf2f(f2bf(g1)) * 256.f; ai.sc2 = bf2f(f2bf(g2)) * 256.f; ai.pad0 = 0; ai.pad1 = 0;
      s_info[a] = ai;
    }
    if (lane == 0) {                     // sentinel after the last active expert: total rows and passes
      ActInfo sn; sn.e = 0; sn.cnt = 0; sn.base = tv & 0xffff; sn.cp = tv >> 16; sn.sc1 = 0.f; sn.sc2 = 0.f; sn.pad0 = 0; sn.pad1 = 0;
      s_info[n] = sn;
      nr_n = n;
    }
    const u32 lt = (1u << lane) - 1u;
#pragma unroll
    for (int s = 0; s < 8; ++s) {        // row of (token lane, slot s) = base of its expert + earlier tokens of that expert
      const int e = ev[s];
      const u32 me = __shfl_sync(FULL, em, e & 31);
      const int be = __shfl_sync(FULL, base, e & 31);
      if (e >= 0) nr_rp[be + __popc(me & lt)] = (unsigned short)(lane * 8 + s);
    }
  }
  __syncthreads();
  n_act = nr_n;
'''
_NR_B_OLD = ('''  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
''')
_NR_B_NEW = ('''  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs (NR1: no griddepcontrol.wait, this kernel is the call\'s first launch)
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + NR_CTR;     // NR1: persistent; zero before every call (prepare, then each call\'s combine)
  int* done = meta + NR_DONE;
  const int* row_tok = nullptr;      // NR1: B rows map through nr_rp in shared memory
''')
_NR_C_OLD = "      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);\n"
_NR_C_NEW = "      const long long row = (MODE == 1) ? (long long)(nr_rp[base + idx] >> 3) : (long long)(base + idx);   // NR1\n"
_NR_D_OLD = ("          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;\n          y[r] = (u16)yb0;\n"
             "          y[r + 8] = (u16)yb1;\n          if (g == 0) atomicAdd(&ss[base + ti], p);\n")
_NR_D_NEW = ("          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)\n"
             "          const long long r = (long long)nrp * 4096 + 16 * tau + g;\n          y[r] = (u16)yb0;\n"
             "          y[r + 8] = (u16)yb1;\n          if (g == 0) atomicAdd(&ss[nrp], p);\n")
_NR_E_SIG_OLD = ("combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,\n"
                 "               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {\n")
_NR_E_SIG_NEW = ("combine_kernel(const u16* __restrict__ y, float* __restrict__ ss, int* __restrict__ meta,\n"
                 "               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M,\n"
                 "               const int* __restrict__ ids, int local_start, int local_count) {\n")
_NR_E_POSDEF_OLD = "  const int* pos = meta + META_POS;\n"
_NR_E_POSDEF_NEW = "  // NR1: no pos[]; y and ss rows of token t are t*8+s\n"
_NR_E_POS_OLD = ('''  // CMB3: pos[8] (route output) before the wait; ss and y rows after it
  int rr[8];
  {
    int4 p0, p1;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p0.x), "=r"(p0.y), "=r"(p0.z), "=r"(p0.w) : "l"(pos + t * 8) : "memory");
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p1.x), "=r"(p1.y), "=r"(p1.z), "=r"(p1.w) : "l"(pos + t * 8 + 4) : "memory");
    rr[0] = p0.x; rr[1] = p0.y; rr[2] = p0.z; rr[3] = p0.w; rr[4] = p1.x; rr[5] = p1.y; rr[6] = p1.z; rr[7] = p1.w;
  }
''')
_NR_E_POS_NEW = ('''  // NR1: live slots from topk_ids (call input) before the wait; y and ss rows are pair-indexed (t*8+s)
  int rr[8];
  {
    int4 p0, p1;
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p0.x), "=r"(p0.y), "=r"(p0.z), "=r"(p0.w) : "l"(ids + t * 8) : "memory");
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p1.x), "=r"(p1.y), "=r"(p1.z), "=r"(p1.w) : "l"(ids + t * 8 + 4) : "memory");
    const int pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
    for (int s = 0; s < 8; ++s) rr[s] = ((unsigned)(pv[s] - local_start) < (unsigned)local_count) ? t * 8 + s : -1;
  }
''')
_NR_E_END_OLD = "  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);\n  dst[0] = o[0]; dst[1] = o[1];\n}\n"
_NR_E_END_NEW = ('''  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
  // NR1 cross-call state (the fused grid is complete: pdl_wait above). Every thread of this CTA loaded its 8 ss
  // values before this barrier; then the CTA zeroes them (non-local slots were never written and stay zero) and
  // CTA 0 resets the queue counter and done[]. The next call\'s fused kernel is a plain launch after this grid.
  __syncthreads();
  if (tid < 8) ss[t * 8 + tid] = 0.f;
  if (t == 0 && tid >= 32 && tid < 64) meta[NR_DONE + tid - 32] = 0;
  if (t == 0 && tid == 64) meta[NR_CTR] = 0;
}
''')


def _nr_rep(src, old, new, count=1, start=0):
    n = src.count(old, start)
    if n != count:
        raise RuntimeError("NR1 anchor x%d (want %d): %r" % (n, count, old[:70]))
    return src[:start] + src[start:].replace(old, new)


def _nr_patch(src, n_epi):
    """NR1 copy of one M <= 32 engine source (LB, L16P or the half build); raises on any missing anchor."""
    src = _nr_rep(src, _NR_DECL_ANCHOR, _NR_DECL)
    a = src.index(_NR_A_BEGIN)
    if src.count(_NR_A_BEGIN) != 1:
        raise RuntimeError("NR1 prologue anchor count")
    b = src.index(_NR_A_END, a) + len(_NR_A_END)
    old = src[a:b]
    for must in ("f_cnt", "atomicAdd(&f_cnt[e], 1)", "s_info[n_act] = ai;"):
        if must not in old:
            raise RuntimeError("NR1 prologue region: %r missing" % must)
    src = src[:a] + _NR_A_NEW + src[b:]
    src = _nr_rep(src, _NR_B_OLD, _NR_B_NEW)
    src = _nr_rep(src, _NR_C_OLD, _NR_C_NEW)
    src = _nr_rep(src, _NR_D_OLD, _NR_D_NEW, n_epi)
    i = src.index("combine_kernel(")
    src = _nr_rep(src, _NR_E_SIG_OLD, _NR_E_SIG_NEW, 1, i - 1)
    src = _nr_rep(src, _NR_E_POSDEF_OLD, _NR_E_POSDEF_NEW, 1, i)
    src = _nr_rep(src, _NR_E_POS_OLD, _NR_E_POS_NEW, 1, i)
    src = _nr_rep(src, _NR_E_END_OLD, _NR_E_END_NEW, 1, i)
    for gone in ("pos + t * 8", "row_tok + base", "meta + META_POS + M * 8;\n  if ((int)blockIdx.x >= qoff)"):
        if gone in src[src.index("fused_kernel("):]:
            raise RuntimeError("NR1: route read left: %r" % gone)
    return src


_NR_LB_SRC = _nr_patch(_LB_CUDA_SRC, 3)
_NR_L16P_SRC = _nr_patch(_L16P_CUDA_SRC, 3)
_NR_H2_SRC = _nr_patch(CUDA_SRC, 2)
_NR_MODS = {}
_NR_SMS = {}
_NR_H2_SMEM = 2 * 8 * 2048 + 64 + 257 * 32


def _nr_prefix(kind, st, pf=None):
    if kind == "lb":
        b = tuple(st["_lb_bases"])
        return ("#define NTMAX_ 1\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS %d\n"
                f"#define C2_WS_BASE1 {b[0]}\n#define C2_WS_BASE2 {b[1]}\n") % (1 if pf is None else pf), b
    if kind == "l16p":
        b = tuple(st["_l16p_bases"])
        return ("#define NTMAX_ 2\n#define NWARPS_ 4\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS %d\n"
                f"#define C2_WS_BASE1 {b[0]}\n#define C2_WS_BASE2 {b[1]}\n") % (1 if pf is None else pf), b
    if FC_ON[2] != 1:
        raise RuntimeError("NR1 needs the FC_ON half build")
    return ("#define NTMAX_ 2\n#define MINB_ 4\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS %d\n#define NWARPS_ 4\n"
            % (PF_GROUPS[2] if pf is None else pf)), ()


def _nr_module(kind, didx, st, src=None, pf=None):
    """NR1 build of one engine (cached for the default source/prefetch; src/pf variants are built fresh)."""
    prefix, b = _nr_prefix(kind, st, pf)
    key = (kind, didx, b) if src is None and pf is None else None
    m = _NR_MODS.get(key) if key is not None else None
    if m is None:
        if src is None:
            src = {"lb": _NR_LB_SRC, "l16p": _NR_L16P_SRC, "h2": _NR_H2_SRC}[kind]
        if kind == "lb":
            m = _LBMod(prefix + src, didx, 128, _LB_SMEM)
        elif kind == "l16p":
            m = _L16PMod(prefix + src, didx, 128, _L16P_SMEM)
        else:
            m = _Mod(prefix + src, didx, 128, _NR_H2_SMEM)
        if key is not None:
            _NR_MODS[key] = m
    return m


def _nr_setup(st, dev):
    """Persistent NR1 state (zeroed) and the NR1 modules; st['_nr_on'] only if every build loads with 4 CTAs/SM."""
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    st["_nr_meta"] = torch.zeros(64, dtype=torch.int32, device=dev)
    st["_nr_ss"] = torch.zeros(256, dtype=torch.float32, device=dev)
    _NR_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    kinds = ["h2"] + (["lb"] if st.get("_lb_on") else []) + (["l16p"] if st.get("_l16p_on") else [])
    st["_nr_kinds"] = tuple(k for k in kinds if _nr_module(k, didx, st).occ >= 4)
    st["_nr_on"] = len(st["_nr_kinds"]) > 0
    torch.cuda.synchronize()
    return st


def _nr_kind(data, st):
    """NR1 engine for this call or None (cand_c3 path)."""
    if not st.get("_nr_on"):
        return None
    m = data["hidden_states"].shape[0]
    if not (2 <= m <= 32) or int(data["config"]["local_count"]) != 32:
        return None
    kind = "lb" if m <= 8 else ("l16p" if m <= 16 else "h2")
    if kind not in st["_nr_kinds"]:
        return None
    if data["topk_ids"].data_ptr() % 16 or data["topk_weights"].data_ptr() % 16:
        return None
    return kind


def _nr_kernel(kind, data, st, mod=None):
    M, ls, lc = _check_inputs(data, st)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    dev = x.device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    if mod is None:
        mod = _nr_module(kind, didx, st)
    P = M * 8
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    nrm, nrss = st["_nr_meta"], st["_nr_ss"]
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _NR_SMS:
        _NR_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    nsm = _NR_SMS[didx]
    grid = nsm * 4
    if kind == "h2":
        qoff = max(grid - FC_QTAIL[2], 0) if FC_ON[2] and mod.occ * nsm >= grid else 0
    else:
        qoff = max(grid - 2, 0) if mod.occ >= 4 else 0
    args = (st["w13_w"].data_ptr(), st["w13_s"].data_ptr(), x.data_ptr(), inter.data_ptr(),
            st["w2_w"].data_ptr(), st["w2_s"].data_ptr(), y.data_ptr(), st["nw"].data_ptr(), nrss.data_ptr(),
            nrm.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
            st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(),
            st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(),
            i32(qoff))
    if kind == "lb":
        args += (st["_lb_ws1"].data_ptr(), st["_lb_ws1"].data_ptr(), st["_lb_ws2"].data_ptr(), st["_lb_ws2"].data_ptr())
    elif kind == "l16p":
        args += (st["_l16p_ws1"].data_ptr(), st["_l16p_ws1"].data_ptr(), st["_l16p_ws2"].data_ptr(), st["_l16p_ws2"].data_ptr())
    cargs = (y.data_ptr(), nrss.data_ptr(), nrm.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr(), i32(M),
             ids.data_ptr(), i32(ls), i32(lc))
    fused, comb = mod.get_function("fused_kernel"), mod.get_function("combine_kernel")
    with torch.cuda.device(dev):
        # no fallible host work between these two launches: the combine resets the state the fused kernel used
        _launch(fused, grid, mod.block, mod.smem, sp, args, pdl=False)
        _launch(comb, M, 256, 0, sp, cargs, pdl=st["pdl"])
    return out


def _nr_dispatch(base_kfn):
    def kfn(data, st):
        kind = _nr_kind(data, st)
        if kind is None:
            return base_kfn(data, st)
        return _nr_kernel(kind, data, st)
    return kfn


# ---- moe2 NR1S (rebased on S7L): S7L's engine choice at M 2..32 (local_count 32) with the NR1 twin of each engine ----
# LB at M 2..8 (_lb_on), L16P at M 9..32 (_l16p_on; at 17..32 S7L's l16p32 layer: up to 32 tokens per expert = one
# 32-token pass split into two 16-token sub-passes inside the item), the half build at 17..32 only when L16P is off.
# A case whose engine has no NR1 twin (build missing or below 4 CTAs/SM) runs cand_s7l's own code.
def _nr_kind(data, st):
    """NR1 engine for this call or None (cand_s7l path)."""
    if not st.get("_nr_on"):
        return None
    m = data["hidden_states"].shape[0]
    if not (2 <= m <= 32) or int(data["config"]["local_count"]) != 32:
        return None
    if m <= 8:
        kind = "lb" if st.get("_lb_on") else None
    elif m <= 16:
        kind = "l16p" if st.get("_l16p_on") else None
    else:
        kind = "l16p" if st.get("_l16p_on") else "h2"
    if kind is None or kind not in st["_nr_kinds"]:
        return None
    if data["topk_ids"].data_ptr() % 16 or data["topk_weights"].data_ptr() % 16:
        return None
    return kind


def _nr_setup(st, dev):
    """Persistent NR1 state (zeroed) and the NR1 builds S7L's dispatch can use; st['_nr_on'] if any loads at 4 CTAs/SM."""
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    st["_nr_meta"] = torch.zeros(64, dtype=torch.int32, device=dev)
    st["_nr_ss"] = torch.zeros(256, dtype=torch.float32, device=dev)
    _NR_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    kinds = (["lb"] if st.get("_lb_on") else []) + (["l16p"] if st.get("_l16p_on") else ["h2"])
    st["_nr_kinds"] = tuple(k for k in kinds if _nr_module(k, didx, st).occ >= 4)
    st["_nr_on"] = len(st["_nr_kinds"]) > 0
    torch.cuda.synchronize()
    return st


# ---- moe2 NR1 v2 prologue (2026-10-27): ballot rank instead of the 32-step shuffle rank loop ----
# M <= 32 (the prologue traps otherwise), so every expert count is <= 32 (6 bits) and every active expert has exactly one
# 32-token pass. Six ballots give the count bit-planes; an MSB-first compare gives, per expert lane, the mask of experts
# ahead of it in route's order (count descending, ties by lower index): its sorted position a = popc(mask), its row offset
# base = sum_k popc(mask & plane_k) << k, its pass offset = a. Same table as v1 (Python model scratch/model2.py, 6000
# routings vs route's rules). ~60 instructions instead of ~320 (32 x SHFL + compare + 3 predicated adds).
_NR_V2_OLD = '''    const int key = c > 0 ? ((c << 5) | (31 - lane)) : 0;   // route\'s order: count descending, ties by lower index
    int a = 0, base = 0, cpx = 0;        // sorted position, row offset, pass offset (32-token passes)
#pragma unroll 4
    for (int f = 0; f < 32; ++f) {   // unroll 4: full unroll hoists 32 SHFL and spills in L16P
      const int kf = __shfl_sync(FULL, key, f);
      if (kf > key) { const int cf = kf >> 5; ++a; base += cf; cpx += (cf + 31) >> 5; }
    }
    const int n = __popc(__ballot_sync(FULL, c > 0));
    int tv = c + (((c + 31) >> 5) << 16);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) tv += __shfl_xor_sync(FULL, tv, d);
    if (c > 0) {
      ActInfo ai; ai.e = lane; ai.cnt = c; ai.base = base; ai.cp = cpx;
'''
_NR_V2_NEW = '''    // v2 rank by ballots over the count bit-planes (counts <= M <= 32; one 32-token pass per active expert). route\'s
    // order: count descending, ties by lower index; `before` = the experts ahead of this lane\'s expert.
    const u32 lt = (1u << lane) - 1u;
    u32 ck[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) ck[k] = __ballot_sync(FULL, (c >> k) & 1);
    const u32 act = __ballot_sync(FULL, c > 0);
    u32 gt = 0u, eq = 0xffffffffu;
#pragma unroll
    for (int k = 5; k >= 0; --k) {
      const u32 mk = 0u - (u32)((c >> k) & 1);   // all ones if this lane\'s count has bit k
      gt |= eq & ck[k] & ~mk;                    // equal higher bits, they have bit k and this lane not: larger count
      eq &= ~(ck[k] ^ mk);
    }
    const u32 before = gt | (eq & act & lt);   // larger count, or equal count and lower expert index
    const int a = __popc(before);            // sorted position = pass offset (one pass per expert)
    int base = 0, tot = 0;                   // row offset; total rows
#pragma unroll
    for (int k = 0; k < 6; ++k) { base += __popc(before & ck[k]) << k; tot += __popc(ck[k]) << k; }
    const int n = __popc(act);
    if (c > 0) {
      ActInfo ai; ai.e = lane; ai.cnt = c; ai.base = base; ai.cp = a;
'''
_NR_V2_OLD2 = "      ActInfo sn; sn.e = 0; sn.cnt = 0; sn.base = tv & 0xffff; sn.cp = tv >> 16;"
_NR_V2_NEW2 = "      ActInfo sn; sn.e = 0; sn.cnt = 0; sn.base = tot; sn.cp = n;"
_NR_V2_OLD3 = "    const u32 lt = (1u << lane) - 1u;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {        // row of"
_NR_V2_NEW3 = "#pragma unroll\n    for (int s = 0; s < 8; ++s) {        // row of"


def _nr_a_v2(a):
    for old, new in ((_NR_V2_OLD, _NR_V2_NEW), (_NR_V2_OLD2, _NR_V2_NEW2), (_NR_V2_OLD3, _NR_V2_NEW3)):
        if a.count(old) != 1:
            raise RuntimeError("NR1 v2 anchor x%d: %r" % (a.count(old), old[:60]))
        a = a.replace(old, new)
    return a


# ---- v3 = v2 + branch-free row map: a non-local slot writes the scratch entry nr_rp[256 + lane] instead of skipping the
# store, so the 8 unrolled slots have no divergent regions (v2's per-slot BSSY/BSYNC + S2UR serialized them: 0.55 us). ----
_NR_V3_OLD = "      if (e >= 0) nr_rp[be + __popc(me & lt)] = (unsigned short)(lane * 8 + s);\n"
_NR_V3_NEW = "      nr_rp[e >= 0 ? be + __popc(me & lt) : 256 + lane] = (unsigned short)(lane * 8 + s);   // v3: scratch row if not local\n"
_NR_RP_DECL_OLD = "__shared__ unsigned short nr_rp[256];   // NR1: row -> pair index t*8+s (rows of an expert in token order)\n"
_NR_RP_DECL_NEW = "__shared__ unsigned short nr_rp[256 + 32];   // NR1: row -> pair index t*8+s (rows of an expert in token order); v3: +32 scratch\n"
# v3w: the table warp is the CTA's residency slot on its SM (grid = 4 x SMs; CTAs b, b+SMs, b+2 SMs, b+3 SMs share an SM),
# so the four resident CTAs build their tables on four different warp schedulers instead of all on warp 0's.
_NR_V3W_OLD = "  if (warp == 0) {\n    const unsigned FULL = 0xffffffffu;\n"
_NR_V3W_NEW = ("  if (warp == (((int)blockIdx.x / ((int)gridDim.x >> 2)) & 3)) {   // v3w: table warp = residency slot (blocks of >= 4 warps)\n"
               "    const unsigned FULL = 0xffffffffu;\n")


def _nr_a_v3(a):
    a = _nr_a_v2(a)
    if a.count(_NR_V3_OLD) != 1:
        raise RuntimeError("NR1 v3 anchor")
    return a.replace(_NR_V3_OLD, _NR_V3_NEW)


def _nr_a_v3w(a):
    a = _nr_a_v3(a)
    if a.count(_NR_V3W_OLD) != 1:
        raise RuntimeError("NR1 v3w anchor")
    return a.replace(_NR_V3W_OLD, _NR_V3W_NEW)


def _nr_src_v3(src):
    """Full-source part of v3: the scratch entries of nr_rp (call on a patched NR source)."""
    if src.count(_NR_RP_DECL_OLD) != 1:
        raise RuntimeError("NR1 v3 nr_rp declaration")
    return src.replace(_NR_RP_DECL_OLD, _NR_RP_DECL_NEW)


# NR1 v3 sources: the v3 prologue in every NR engine copy (v1 sources kept for the probe's A/B)
_NR_V1_SRCS = {"lb": _NR_LB_SRC, "l16p": _NR_L16P_SRC, "h2": _NR_H2_SRC}
_NR_A_V1 = _NR_A_NEW
_NR_A_NEW = _nr_a_v3(_NR_A_V1)
_NR_LB_SRC = _nr_patch(_LB_CUDA_SRC, 3)
_NR_L16P_SRC = _nr_patch(_L16P_CUDA_SRC, 3)
_NR_H2_SRC = _nr_patch(CUDA_SRC, 2)
_NR_LB_SRC = _nr_src_v3(_NR_LB_SRC)
_NR_L16P_SRC = _nr_src_v3(_NR_L16P_SRC)
_NR_H2_SRC = _nr_src_v3(_NR_H2_SRC)


# ---- moe2 NR1S dispatch: prepare() adds the zeroed NR1 state and builds; M 2..32 at local_count 32 run NR1 ----
_nr_prepare_base = prepare


def prepare(weights):
    st = _nr_prepare_base(weights)
    return _nr_setup(st, weights["w13"].device)


_nr_kernel_base = kernel_fn


def kernel_fn(data, st):
    kind = _nr_kind(data, st)
    if kind is None:
        return _nr_kernel_base(data, st)
    return _nr_kernel(kind, data, st)


# ---- moe2 g2c (2026-10-27): S1 with st_gemm2's grid = 2 x SMs (st_gemm1 keeps 4 x SMs) ----
# H200 T1 (S6p, E=2): st_combine's CTAs enter only 0.5 us AFTER the last st_gemm2 CTA ends (20.4 vs 19.9 us): its PDL
# launch needs every st_gemm2 CTA to have run griddepcontrol.launch_dependents, and the 4 x SMs grid's idle CTAs trickle
# through the 2-per-SM slots until the end. With 2 x SMs every st_gemm2 CTA is resident (and triggers) at once, so the 16
# combine CTAs can become resident and wait early. st_gemm1 keeps 4 x SMs (g264 for both grids lost 1.4%: an early gemm2
# launch costs gemm1). Items per st_gemm2 CTA are unchanged for E <= 4 (<= 256 items).
def _g2c_s1_kernel(data, st, grid2):
    M,ls,lc=_check_inputs(data,st)
    x=data["hidden_states"].contiguous();ids=data["topk_ids"].contiguous();tw=data["topk_weights"].contiguous()
    dev=x.device;didx=dev.index if dev.index is not None else torch.cuda.current_device()
    mod=_s1_module(didx,st['_s1_bases'][0],st['_s1_bases'][1])
    inter=torch.empty((8,4096),dtype=torch.bfloat16,device=dev)
    y=torch.empty((8,4096),dtype=torch.bfloat16,device=dev)
    ss=torch.empty((8,256),dtype=torch.float32,device=dev)
    out=torch.empty((1,4096),dtype=torch.bfloat16,device=dev)
    sp=torch.cuda.current_stream(dev).cuda_stream;i32=np.int32;grid=st["small_grid"]
    with torch.cuda.device(dev):
        _launch(mod.get_function("st_gemm1"),grid,256,0,sp,
                (st["w13_old_w"].data_ptr(),st["_s1_sf1"].data_ptr(),x.data_ptr(),inter.data_ptr(),ids.data_ptr(),i32(M),i32(ls),i32(lc),st["_s1_gs1"].data_ptr(),st["nw"].data_ptr(),ss.data_ptr()))
        _launch(mod.get_function("st_gemm2"),grid2,256,0,sp,
                (st["w2_old_w"].data_ptr(),st["_s1_sf2"].data_ptr(),inter.data_ptr(),y.data_ptr(),ids.data_ptr(),i32(M),i32(ls),i32(lc),st["_s1_gs2"].data_ptr(),st["nw"].data_ptr(),ss.data_ptr()), pdl=st["pdl"] and True)
        _launch(mod.get_function("st_combine"),16,256,0,sp,
                (y.data_ptr(),ss.data_ptr(),ids.data_ptr(),i32(ls),i32(lc),tw.data_ptr(),st["nw"].data_ptr(),out.data_ptr(),i32(M)), pdl=st["pdl"] and True)
    return out


def _g2c_kfn(base, mult):
    def kfn(data, st):
        if data['hidden_states'].shape[0] == 1 and st.get('_s1_on'):
            return _g2c_s1_kernel(data, st, mult * (st["small_grid"] // 4))
        return base(data, st)
    return kfn


# ---- moe2 S8 g2c layer: S1 st_gemm2 grid 2 x SMs (st_gemm1 keeps 4 x SMs) ----
_g2c_kernel_base = kernel_fn
kernel_fn = _g2c_kfn(_g2c_kernel_base, 2)


# ---- moe2 r64fc (2026-10-27): reuse64 (M >= 128) with its FC prologue on ----
# H200 timeline (probe27 TL r64, M=128): the fused CTAs' griddepcontrol.wait ends at 2.5 us but the first item starts at
# 4.6-4.8 us: after the wait every CTA reads n_act and the ActInfo table from route's meta and claims its first item from
# the global counter. The source already has the FC_ON prologue (route's table rebuilt in shared memory from topk_ids
# before the wait, same counts/order/scans with PASS_TOK/PASS_SHIFT, BF16-rounded scales) and static first items
# (CTA b < qoff starts item b); r64 was built with FC_ON 0 only to keep the static-item L2 prefetch free of NT8
# assumptions (RESULT-reuse64.md), so r64fc keeps PF_GROUPS 0 (no prefetch) and turns FC_ON on with qoff = grid.
_R64FC_MODS = {}


def _r64fc_module(didx):
    m = _R64FC_MODS.get(didx)
    if m is None:
        prefix = "#define NTMAX_ 4\n#define MINB_ 2\n#define KS_ALL 0\n#define FC_ON 1\n#define PF_GROUPS 0\n"
        m = _Mod(prefix + _REUSE64_CUDA_SRC.replace("%RS_ASM%", _reuse64_rs_asm()), didx, 256, SMEM_CTA)
        with cupy.cuda.Device(didx):
            m.fns["permute_x_kernel"] = m.module.get_function("permute_x_kernel")
        _R64FC_MODS[didx] = m
    return m


def _r64fc_kernel_fn(data, st):
    M, ls, lc = _check_inputs(data, st)
    x = data["hidden_states"]; ids = data["topk_ids"]; tw = data["topk_weights"]
    dev = x.device
    P = M * 8
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _r64fc_module(didx)
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=dev)
    ss = torch.empty((P, 256), dtype=torch.float32, device=dev)
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    xp = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    x = x.contiguous(); ids = ids.contiguous(); tw = tw.contiguous()
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _SMS:
        _SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    grid = _SMS[didx] * MINB[4]
    qoff = grid if mod.occ * _SMS[didx] >= grid else 0     # static first items only when the whole grid is co-resident
    with torch.cuda.device(dev):
        _launch(mod.get_function("route_kernel"), min(64, _SMS[didx]), 1024, 4 * P, sp,
                (ids.data_ptr(), i32(M), i32(ls), i32(lc), meta.data_ptr(), ss.data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(), x.data_ptr(), xp.data_ptr()))
        _launch(mod.get_function("fused_kernel"), grid, 256, SMEM_CTA, sp,
                (st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(), x.data_ptr(), inter.data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), y.data_ptr(), st["nw"].data_ptr(), ss.data_ptr(),
                 meta.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
                 st["w13_old_w"].data_ptr(), st["w13_old_s"].data_ptr(),
                 st["w2_old_w"].data_ptr(), st["w2_old_s"].data_ptr(), st["w13_gs"].data_ptr(), st["w2_gs"].data_ptr(),
                 i32(qoff), xp.data_ptr()), pdl=st["pdl"])
        _launch(mod.get_function("combine_kernel"), M, 256, 0, sp,
                (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st["nw"].data_ptr(), out.data_ptr(), i32(M)), pdl=st["pdl"])
    return out


def _r64fc_kfn(base):
    def kfn(data, st):
        if data["hidden_states"].shape[0] >= 128:
            return _r64fc_kernel_fn(data, st)
        return base(data, st)
    return kfn


# ---- moe2 S9 r64fc layer: reuse64 with the FC prologue (route table rebuilt before the wait) and static first items ----
_r64fc_prepare_base = prepare


def prepare(weights):
    st = _r64fc_prepare_base(weights)
    dev = weights["w13"].device
    _r64fc_module(dev.index if dev.index is not None else torch.cuda.current_device())
    return st


_r64fc_kernel_base = kernel_fn
kernel_fn = _r64fc_kfn(_r64fc_kernel_base)

# NT2T: original-layout TMA weight packets, decode once for both n8 groups.
def _nt2t_rep(src, old, new, n=1):
    if src.count(old) != n:
        raise RuntimeError('NT2T anchor x%d want %d: %r' % (src.count(old), n, old[:80]))
    return src.replace(old, new)


def _nt2t_patch(src):
    a = src.index('template <int MODE>\n__device__ __noinline__ void cta_pass_tma(')
    b = src.index('\n#endif\ntemplate <int MODE, int KS, int NT>', a)
    fn = src[a:b]
    fn = _nt2t_rep(fn, 'void cta_pass_tma(', 'void cta_pass_tma2(')
    fn = _nt2t_rep(fn, 'constexpr int NT=1,KS=1;', 'constexpr int NT=2,KS=1;')
    fn = _nt2t_rep(fn, 'if(cnt>8)c2_tma_begin<MODE>(sm,wp);', 'c2_tma_begin<MODE>(sm,wp);')
    fn = _nt2t_rep(fn, 'const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;',
                   'const u32 so = 0; // NT2T: one 16 KB B slab, reused only after all readers retire')
    old = '''        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();'''
    fn = _nt2t_rep(fn, old, '')
    old = '''    }
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;'''
    new = '''    }
    if (more) {
      // Every warp has consumed all B words. No cp.async may overwrite the slab before this barrier.
      __syncthreads();
      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
      }
      cp_commit();
    }
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;'''
    fn = _nt2t_rep(fn, old, new)
    src = src[:b] + '\n\n' + fn + src[b:]
    old = '''  if constexpr (KS == 1 && NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);'''
    new = '''  if constexpr (KS == 1 && NT == 2) {
    cta_pass_tma2<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else if constexpr (KS == 1 && NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);'''
    return _nt2t_rep(src, old, new)


_NT2T_SRC = _nt2t_patch(_NR_L16P_SRC)
_NT2T_MODS = {}


def _nt2t_module(didx, st):
    prefix, bases = _nr_prefix('l16p', st)
    key = (didx, bases)
    m = _NT2T_MODS.get(key)
    if m is None:
        m = _L16PMod(prefix + _NT2T_SRC, didx, 128, _L16P_SMEM)
        _NT2T_MODS[key] = m
    return m


def _nt2t_setup(st, dev):
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    st['_nt2t_on'] = (bool(st.get('_nr_on')) and 'l16p' in st.get('_nr_kinds', ())
                       and _nt2t_module(didx, st).occ >= 4)
    return st


def _nt2t_kfn(base_kfn):
    def kfn(data, st):
        if st.get('_nt2t_on') and _nr_kind(data, st) == 'l16p':
            dev = data['hidden_states'].device
            didx = dev.index if dev.index is not None else torch.cuda.current_device()
            return _nr_kernel('l16p', data, st, mod=_nt2t_module(didx, st))
        return base_kfn(data, st)
    return kfn

_nt2t_prepare_base = prepare
def prepare(weights):
    st = _nt2t_prepare_base(weights)
    _nt2t_setup(st, weights['w13'].device)
    return st
kernel_fn = _nt2t_kfn(kernel_fn)
# Exact SF6 pair expansion. Only prepared immutable weights determine decoder specialization.
_SF60_MODS={}

def _sf60_source(src):
    old='      const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;\n      const u32 sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);'
    new='''      u32 sgp;
      constexpr int kind=(MODE==1?SF60_KIND1:SF60_KIND2);
      if constexpr(kind==2) {
        const u32 spread=(q&0x00000fffu)*0x4010u;
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        asm volatile("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(sgp) : "r"(spread),"r"(bias));
      } else if constexpr(kind==1) {
        const u32 spread=((q&0x00000fffu)*0x4010u)&0x03f003f0u;
        sgp=spread+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      } else {
        const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
        sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      }'''
    n=src.count(old)
    assert n in (1,2),('SF60 decoder anchor',n)
    return src.replace(old,new)

_SF60_LB_SRC=_sf60_source(_NR_LB_SRC)
_SF60_NT2T_SRC=_sf60_source(_NT2T_SRC)

def _sf60_repack(st,kind,k,ntiles,newbase):
    phase='w13' if k==1 else 'w2'
    raw=st[phase+'_old_s'].view(torch.uint8);e=raw.shape[0]
    delta=raw.reshape(e,ntiles,8,32,16).to(torch.int32)-newbase
    words=torch.zeros((*delta.shape[:-1],3),dtype=torch.int32,device=raw.device)
    for j in range(16):
        bit=j*6;word=bit//32;shift=bit%32
        words[...,word]|=delta[...,j]<<shift
        if shift>26:words[...,word+1]|=delta[...,j]>>(32-shift)
    s=words.transpose(-1,-2).contiguous().view(torch.uint8)
    ss=s.reshape(e,ntiles//4,4,8,384).permute(0,1,3,2,4).reshape(e,ntiles//4,8,1536)
    old=st['_'+kind+'_ws'+str(k)]
    return torch.cat((old[...,:16384],ss),dim=-1).contiguous()

def _sf60_module(didx,kind,st,kinds):
    prefix,bases=_nr_prefix(kind,st);key=(didx,kind,bases,tuple(kinds))
    if key not in _SF60_MODS:
        prefix+='#define SF60_KIND1 %d\n#define SF60_KIND2 %d\n'%tuple(kinds)
        if kind=='lb':mod=_LBMod(prefix+_SF60_LB_SRC,didx,128,_LB_SMEM)
        else:mod=_L16PMod(prefix+_SF60_NT2T_SRC,didx,128,_L16P_SMEM)
        _SF60_MODS[key]=mod
    return _SF60_MODS[key]

def _sf60_setup(st,dev):
    didx=dev.index if dev.index is not None else torch.cuda.current_device()
    st['_sf60_variants']={}
    if not st.get('_nr_on'):return st
    for kind in ('lb','l16p'):
        if kind not in st.get('_nr_kinds',()):continue
        if kind=='l16p' and not st.get('_nt2t_on'):continue
        v={key:value for key,value in st.items() if key!='_sf60_variants'};bases=[];kinds=[];highs=[]
        for k,phase,ntiles in [(1,'w13',512),(2,'w2',256)]:
            b0=st['_'+kind+'_bases'][k-1]
            raw=st[phase+'_old_s'].view(torch.uint8)
            lo=int(raw.min().item());hi=int(raw.max().item());highs.append(hi)
            assert lo==b0,('SF60 base not min',kind,k,lo,b0)
            ba=((b0-32)//64)*64+32
            if 0<=lo-ba and hi-ba<=60:
                bases.append(ba);kinds.append(2)
                v['_'+kind+'_ws'+str(k)]=_sf60_repack(st,kind,k,ntiles,ba)
            else:
                bases.append(b0);kinds.append(1 if hi-b0<=60 else 0)
        if not any(kinds):continue
        v['_'+kind+'_bases']=tuple(bases)
        mod=_sf60_module(didx,kind,v,kinds)
        if mod.occ<4:continue
        st['_sf60_variants'][kind]=(v,mod)
        print('SF60',kind,'original',st['_'+kind+'_bases'],'highs',highs,'bases',bases,'kinds',kinds,'occ',mod.occ,'smem',mod.smem,flush=True)
    return st

def _sf60_kfn(base):
    def kfn(data,st):
        kind=_nr_kind(data,st)
        vmod=st.get('_sf60_variants',{}).get(kind) if kind=='l16p' else None
        if vmod is not None:
            v,mod=vmod
            return _nr_kernel(kind,data,v,mod=mod)
        return base(data,st)
    return kfn

_sf60_prepare_base=prepare
def prepare(weights):
    st=_sf60_prepare_base(weights)
    return _sf60_setup(st,weights['w13'].device)

kernel_fn=_sf60_kfn(kernel_fn)


# =====================================================================================================================
# ---- moe2 SE-T1 (2026-10-31): M = 1 as ONE persistent kernel (one CTA per SM, all co-resident) ----
# Prologue: every CTA reads topk_ids[0, 0..7] and builds the local (slot, expert) list in slot order (n = 0..8); n = 0
# writes zeros. P2 weights do not depend on any predecessor output, so each CTA issues TMA bulk copies
# (cp.async.bulk ... mbarrier::complete_tx) of the down-projection tiles it owns (the SAME 16-row output tiles of every
# local expert, tiles [c*256/G, (c+1)*256/G)) into shared memory (NSLOT slots; more tiles stream through the slots
# after the barrier). P1 (gate/up): the 512n tiles (8 gate + 8 up rows) are cut into G contiguous expert-major ranges;
# each warp owns one K slice of every tile, so its token B fragments sit in registers for the whole phase; weights
# stream HBM -> registers (ld.global.nc.L1::no_allocate, L2 evict_first) in an RD-tile ring from a CTA-contiguous tile
# layout ([warp K slice][lane][16 B] codes, then the tile's scale bytes). Decode = the entry's L8 layout (8 integer ops
# + 4 BF16 multiplies per 32-bit word, exact E2M1 x E4M3 products) and mma.sync m16n8k16 BF16 with FP32 accumulation.
# Cross-warp K reduction in shared memory; epilogue: gate/up * FP32 global scale, silu(gate)*up in FP32, one BF16
# rounding, store act. Grid barrier 1 (u64 epoch counter allocated in prepare and never reset: red.release.gpu +
# ld.acquire.gpu polling by one thread after __syncthreads). P2 from shared memory with B = act (BF16); y = acc * FP32
# global scale, f = y * (1 + post_norm_w) in FP32, per-expert partial sum of f^2 -> atomicAdd(ss). Grid barrier 2.
# Combine: out[col] = sum_slots tw * f * rsqrt(ss/4096 + POST_NORM_EPS), BF16. Weights are a lossless repack of the
# raw NVFP4 tensors (the entry's _repack canonicalisation: codes + E4M3 scale codes exact); nothing derived from the
# inputs survives a call (act/ss/out are per-call scratch; the counter only counts barrier arrivals).
# =====================================================================================================================
_T1_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#ifndef NW
#define NW 16
#endif
#define NTHR (NW * 32)
#define CPW (64 / NW)
#define TILE_B 36864
#define CODE_B 32768
#ifndef RD
#define RD 2
#endif
#ifndef NSLOT
#define NSLOT 5
#endif
#ifndef GRID
#define GRID 132
#endif
#ifndef TL
#define TL 0
#endif
#ifndef EF
#define EF 1
#endif
#ifndef PF2
#define PF2 0
#endif
#ifndef SLEEP_NS
#define SLEEP_NS 0
#endif
#ifndef LATE
#define LATE 0
#endif
#ifndef P2E
#define P2E 0
#endif
#ifndef LATEARR
#define LATEARR 0
#endif
#define MAXT1 ((4096 + GRID - 1) / GRID)
#define MAXTL ((256 + GRID - 1) / GRID)
#define MAXL2 (8 * MAXTL)
#define RBN (MAXT1 > MAXL2 ? MAXT1 : MAXL2)
#define OFF_MBAR (NSLOT * TILE_B)
#define OFF_RB (OFF_MBAR + 128)
#define OFF_F (OFF_RB + RBN * NW * 64)
#define OFF_NW (OFF_F + 8 * MAXTL * 64)
#define OFF_MISC (OFF_NW + MAXTL * 64)
#define SMEM_BYTES (OFF_MISC + 256)

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// L8 word layout (entry): r0 = W & M, r1 = rotl(W,10) & M, r2 = rotl(W,13) & M, r3 = ((W & 0x001B001B) * 0x4108) & M;
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1 * e4m3 * 2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#ifndef DEC
#define DEC 0
#endif
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 r0 = W & MSK_ALL;
#if DEC == 1
  // one rotation; rotl(W,13) & M == (rotl(W,10) << 3) & M (M has no bits 0-2), the shift as an IMAD
  const u32 R10 = __funnelshift_l(W, W, 10);
  const u32 r1 = R10 & MSK_ALL;
  u32 r2;
  asm("mad.lo.u32 %0, %1, 8, 0;" : "=r"(r2) : "r"(R10));
  r2 &= MSK_ALL;
#elif DEC == 2
  // rotations as 64-bit products on the FMA pipe: (W * 2^s) lo | hi == rotl(W, s)
  u32 l10, h10, l13, h13;
  asm("mul.lo.u32 %0, %2, 1024;\\n\\tmul.hi.u32 %1, %2, 1024;" : "=r"(l10), "=r"(h10) : "r"(W));
  asm("mul.lo.u32 %0, %2, 8192;\\n\\tmul.hi.u32 %1, %2, 8192;" : "=r"(l13), "=r"(h13) : "r"(W));
  const u32 r1 = (l10 | h10) & MSK_ALL;
  const u32 r2 = (l13 | h13) & MSK_ALL;
#else
  const u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  const u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
#endif
  const u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}
__device__ __forceinline__ float bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
__device__ __forceinline__ u64 pol_ef() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint4 ldw(const char* p, u64 pol) {
  uint4 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
__device__ __forceinline__ uint2 ldw2(const char* p, u64 pol) {
  uint2 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
  return v;
}
__device__ __forceinline__ uint4 ld_cg4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float ld_cgf(const float* p) {
  float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
__device__ __forceinline__ void red_rel_add64(u64* p, u64 v) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ u64 ld_acq64(const u64* p) {
  u64 v; asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 ld_rlx64(const u64* p) {
  u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_init(u32 a, u32 c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(u32 a, u32 tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ bool mbar_try(u32 a, u32 par) {
  u32 ok;
  asm volatile("{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n\\tselp.u32 %0, 1, 0, p;\\n\\t}"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void tma_g2s(u32 dst, const void* src, u32 bytes, u32 mbar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
__device__ __forceinline__ void pf_l2(const void* src, u32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
// One 16-row tile slice of this warp: CPW chunks x 4 words x (decode + mma), B fragments from registers.
#define NG (CPW / 4)
__device__ __forceinline__ void tile_mma(const uint4 (&wv)[CPW], const uint2 (&sv)[NG], const uint4 (&b)[CPW][2], float* a0, float* a1) {
#pragma unroll
  for (int c = 0; c < CPW; ++c) {
    const u32 q = (c & 2) ? sv[c >> 2].y : sv[c >> 2].x;
    const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
    u32 A0, A1, A2, A3;
    decode_word(wv[c].x, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, b[c][0].x, b[c][0].y);
    decode_word(wv[c].y, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, b[c][0].z, b[c][0].w);
    decode_word(wv[c].z, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, b[c][1].x, b[c][1].y);
    decode_word(wv[c].w, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, b[c][1].z, b[c][1].w);
  }
}
__device__ __forceinline__ void grid_sync(u64* ctr, u64 target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    red_rel_add64(ctr, 1ull);
    while (ld_acq64(ctr) < target) {
#if SLEEP_NS > 0
      __nanosleep(SLEEP_NS);
#endif
    }
  }
  __syncthreads();
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) se_t1(
    const char* __restrict__ w1p, const char* __restrict__ w2p,
    const u16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ gs1, const float* __restrict__ gs2, const u16* __restrict__ pnw,
    u16* __restrict__ act, float* __restrict__ ss, u64* __restrict__ ctr, u16* __restrict__ out,
    int ls, int lc, u64* __restrict__ tl) {
  extern __shared__ __align__(1024) char sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
#if TL
  u64 tv[12];
#pragma unroll
  for (int i = 0; i < 12; ++i) tv[i] = 0;
  tv[0] = gtime();
#endif
  float* rb = (float*)(sm + OFF_RB);          // per-warp K-slice partials [item][warp][16 rows]
  float* fbuf = (float*)(sm + OFF_F);
  int* s_exp = (int*)(sm + OFF_MISC);
  float* s_tw = (float*)(sm + OFF_MISC + 32);
  float* s_g1 = (float*)(sm + OFF_MISC + 64);
  float* s_g2 = (float*)(sm + OFF_MISC + 96);
  float* s_nw = (float*)(sm + OFF_NW);
  const u32 sbase = (u32)__cvta_generic_to_shared(sm);
  const u32 mb0 = sbase + OFF_MBAR;

  // ---- routing: every warp reads the 8 ids and builds the local list (slot order) in registers ----
  const int myid = lane < 8 ? __ldg(ids + lane) : -1;
  // the epoch counter and the token row are needed later; their (cold) loads go out first
  u64 cv = 0;
  if (tid == 0) cv = ld_rlx64(ctr);
  uint4 xb[CPW][2];
#pragma unroll
  for (int c = 0; c < CPW; ++c) {
    const uint4* xp = (const uint4*)(x + (warp * CPW + c) * 64 + t * 16);
    xb[c][0] = __ldg(xp);
    xb[c][1] = __ldg(xp + 1);
  }
  const bool loc = (lane < 8) && ((unsigned)(myid - ls) < (unsigned)lc);
  const unsigned m = __ballot_sync(0xffffffffu, loc);
  const int n = __popc(m);
  const int p0 = (cta * 256) / GRID, p1 = ((cta + 1) * 256) / GRID, ntl = p1 - p0;
  if (n == 0) {
    for (int i = tid; i < ntl * 16; i += NTHR) out[p0 * 16 + i] = 0;
    return;
  }
  int sl = 0;
  if (lane < n) {
    unsigned mm = m;
    for (int k = 0; k < lane; ++k) mm &= mm - 1;
    sl = __ffs(mm) - 1;
  }
  const int ej = __shfl_sync(0xffffffffu, myid, sl);   // expert of local ordinal `lane` (lane < n)

  // ---- P1 range and ring prologue ----
  const int T = n * 512;
  const int t0 = (cta * T) / GRID, t1 = ((cta + 1) * T) / GRID, nt1 = t1 - t0;
  const int j0 = t0 >> 9;
  const int e0 = __shfl_sync(0xffffffffu, ej, j0), e1 = __shfl_sync(0xffffffffu, ej, (j0 + 1) & 31);
  const u64 pol = pol_ef();
  const int woff = ((warp * CPW) * 32 + lane) * 16;
  const int soff = CODE_B + (warp * NG * 32 + lane) * 8;   // + gidx * 256
#define TPTR(TT) (w1p + ((size_t)((((TT) >> 9) == j0) ? e0 : e1) * 512 + ((TT) & 511)) * TILE_B)
  uint4 wr[RD][CPW];
  uint2 sr[RD][NG];
#pragma unroll
  for (int r = 0; r < RD; ++r) {
    if (r < nt1) {
      const char* p = TPTR(t0 + r);
#pragma unroll
      for (int c = 0; c < CPW; ++c) wr[r][c] = ldw(p + woff + c * 512, pol);
#pragma unroll
      for (int q = 0; q < NG; ++q) sr[r][q] = ldw2(p + soff + q * 256, pol);
    } else {
#pragma unroll
      for (int c = 0; c < CPW; ++c) wr[r][c] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int q = 0; q < NG; ++q) sr[r][q] = make_uint2(0u, 0u);
    }
  }
  const int nl = n * ntl;
  const int nsm = nl < NSLOT ? nl : NSLOT;                  // list entries that start in shared memory
  const int nlate = nsm > LATE ? nsm - LATE : 0;             // [nlate, nsm) issued after this CTA\'s P1
  const int nfirst = P2E < nlate ? P2E : nlate;              // [0, nfirst) issued now, [nfirst, nlate) during P1
  // ---- P2 weights do not depend on any predecessor ----
  if (warp == 0) {
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < NSLOT; ++i) mbar_init(mb0 + 8 * i, 1);
      fence_mbar_init();
    }
    __syncwarp();
    for (int i = 0; i < nfirst; ++i) {
      const int j = i / ntl, l = i - j * ntl;
      const int e = __shfl_sync(0xffffffffu, ej, j);
      if (lane == 0) {
        mbar_expect(mb0 + 8 * i, TILE_B);
        tma_g2s(sbase + i * TILE_B, w2p + ((size_t)e * 256 + p0 + l) * TILE_B, TILE_B, mb0 + 8 * i, pol);
      }
    }
#if PF2
    for (int i = NSLOT; i < nl; ++i) {
      const int j = i / ntl, l = i - j * ntl;
      const int e = __shfl_sync(0xffffffffu, ej, j);
      if (lane == 0) pf_l2(w2p + ((size_t)e * 256 + p0 + l) * TILE_B, TILE_B);
    }
#endif
    for (int cl = lane; cl < ntl * 16; cl += 32) s_nw[cl] = 1.f + bf2f(pnw[p0 * 16 + cl]);
    if (lane < 8) {
      s_exp[lane] = lane < n ? ej : 0;
      s_tw[lane] = lane < n ? tw[sl] : 0.f;
      s_g1[lane] = lane < n ? gs1[ej] : 0.f;
      s_g2[lane] = lane < n ? gs2[ej] : 0.f;
      if (cta == 0) ss[lane] = 0.f;
    }
  }
  __syncthreads();
  int inext = nfirst;                                         // thread 0: next P2 entry to issue

  // ---- P1: gate/up, weights HBM -> register ring ----
#pragma unroll 1
  for (int it = 0; it < nt1; it += RD) {
#pragma unroll
    for (int r = 0; r < RD; ++r) {
      const int k = it + r;
      if (k < nt1) {
        const bool more = (k + RD) < nt1;
        const char* pn = TPTR(t0 + k + RD);
        float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
        uint2 sv[NG];
#pragma unroll
        for (int q = 0; q < NG; ++q) sv[q] = sr[r][q];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
          const uint4 wv = wr[r][c];
          if (more) wr[r][c] = ldw(pn + woff + c * 512, pol);
          const u32 q = (c & 2) ? sv[c >> 2].y : sv[c >> 2].x;
          const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
          u32 A0, A1, A2, A3;
          decode_word(wv.x, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, xb[c][0].x, xb[c][0].y);
          decode_word(wv.y, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, xb[c][0].z, xb[c][0].w);
          decode_word(wv.z, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, xb[c][1].x, xb[c][1].y);
          decode_word(wv.w, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, xb[c][1].z, xb[c][1].w);
        }
        if (more) {
#pragma unroll
          for (int q = 0; q < NG; ++q) sr[r][q] = ldw2(pn + soff + q * 256, pol);
        }
        if (t == 0) {
          float* d = rb + (k * NW + warp) * 16;
          d[g] = a0[0] + a1[0];
          d[8 + g] = a0[2] + a1[2];
        }
        // P2 tiles spread over the P1 stream: entry i in [nfirst, nlate) goes out after P1 tile
        // ((i - nfirst + 1) * nt1) / (nlate - nfirst + 1) - 1
        if (tid == 0) {
          while (inext < nlate && ((inext - nfirst + 1) * nt1) / (nlate - nfirst + 1) - 1 <= k) {
            const int j = inext / ntl, l = inext - j * ntl;
            mbar_expect(mb0 + 8 * inext, TILE_B);
            tma_g2s(sbase + inext * TILE_B, w2p + ((size_t)s_exp[j] * 256 + p0 + l) * TILE_B, TILE_B,
                    mb0 + 8 * inext, pol);
            ++inext;
          }
        }
#if TL
        if (k == 0 && tid == 0) tv[1] = gtime();
#endif
      }
    }
  }
#if !LATEARR
  if (tid == 0) {    // late entries (and any not yet issued)
    for (int i = inext; i < nsm; ++i) {
      const int j = i / ntl, l = i - j * ntl;
      mbar_expect(mb0 + 8 * i, TILE_B);
      tma_g2s(sbase + i * TILE_B, w2p + ((size_t)s_exp[j] * 256 + p0 + l) * TILE_B, TILE_B, mb0 + 8 * i, pol);
    }
  }
#endif
  __syncthreads();
#if TL
  tv[2] = gtime();
#endif
  // ---- P1 epilogue: act = BF16(silu(gate * gs1) * (up * gs1)), K-slice partials summed in warp order ----
  for (int i = tid; i < nt1 * 8; i += NTHR) {
    const int k = i >> 3, r = i & 7, TT = t0 + k, j = TT >> 9, tau = TT & 511;
    const float* s0 = rb + k * NW * 16;
    float gt = 0.f, up = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) { gt += s0[w * 16 + r]; up += s0[w * 16 + 8 + r]; }
    const float sc = s_g1[j] * 256.f;
    gt *= sc; up *= sc;
    const float a = gt / (1.f + __expf(-gt)) * up;
    act[j * 4096 + tau * 8 + r] = f2bf(a);
  }
#if TL
  tv[3] = gtime();
#endif
  u64 base = 0;
  if (tid == 0) base = cv - cv % (u64)(2 * GRID);
#if LATEARR
  // barrier 1 with the late P2 copies issued between the arrive and the poll (the release must not wait for them)
  __syncthreads();
  if (tid == 0) {
    red_rel_add64(ctr, 1ull);
    for (int i = inext; i < nsm; ++i) {
      const int j = i / ntl, l = i - j * ntl;
      mbar_expect(mb0 + 8 * i, TILE_B);
      tma_g2s(sbase + i * TILE_B, w2p + ((size_t)s_exp[j] * 256 + p0 + l) * TILE_B, TILE_B, mb0 + 8 * i, pol);
    }
    while (ld_acq64(ctr) < base + GRID) {
#if SLEEP_NS > 0
      __nanosleep(SLEEP_NS);
#endif
    }
  }
  __syncthreads();
#else
  grid_sync(ctr, base + GRID);
#endif
#if TL
  tv[4] = gtime();
#endif

  // ---- P2: down projection, B = act (BF16), A = shared-memory tiles ----
  const int aoff = (warp * CPW) * 64 + t * 16;
  uint4 abA[CPW][2], abB[CPW][2];
#pragma unroll
  for (int c = 0; c < CPW; ++c) {
    const uint4* ap = (const uint4*)(act + aoff + c * 64);
    abA[c][0] = ld_cg4(ap); abA[c][1] = ld_cg4(ap + 1);
  }
  if (n > 1) {
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const uint4* ap = (const uint4*)(act + 4096 + aoff + c * 64);
      abB[c][0] = ld_cg4(ap); abB[c][1] = ld_cg4(ap + 1);
    }
  }
#pragma unroll 1
  for (int jj = 0; jj < n; jj += 2) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = jj + h;
      if (j < n) {
        for (int l = 0; l < ntl; ++l) {
          const int i = j * ntl + l;
          const int s = i % NSLOT;
          const u32 tb = sbase + s * TILE_B;
          while (!mbar_try(mb0 + 8 * s, (u32)((i / NSLOT) & 1))) {}
#if TL
          if (i == 0 && tid == 0) tv[5] = gtime();
#endif
          uint2 sv[NG];
#pragma unroll
          for (int q = 0; q < NG; ++q) sv[q] = lds64(tb + soff + q * 256);
          uint4 wv[CPW];
#pragma unroll
          for (int c = 0; c < CPW; ++c) wv[c] = lds128(tb + woff + c * 512);
          float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
          if (h == 0) tile_mma(wv, sv, abA, a0, a1); else tile_mma(wv, sv, abB, a0, a1);
          if (t == 0) {
            float* d = rb + (i * NW + warp) * 16;
            d[g] = a0[0] + a1[0];
            d[8 + g] = a0[2] + a1[2];
          }
          if (i + NSLOT < nl) {          // stream the next tile through this slot (large n)
            __syncthreads();
            if (tid == 0) {
              const int i2 = i + NSLOT, j2 = i2 / ntl, l2 = i2 - j2 * ntl;
              fence_proxy_async();
              mbar_expect(mb0 + 8 * s, TILE_B);
              tma_g2s(tb, w2p + ((size_t)s_exp[j2] * 256 + p0 + l2) * TILE_B, TILE_B, mb0 + 8 * s, pol);
            }
          }
        }
        if (j + 2 < n) {
#pragma unroll
          for (int c = 0; c < CPW; ++c) {
            const uint4* ap = (const uint4*)(act + (j + 2) * 4096 + aoff + c * 64);
            if (h == 0) { abA[c][0] = ld_cg4(ap); abA[c][1] = ld_cg4(ap + 1); }
            else { abB[c][0] = ld_cg4(ap); abB[c][1] = ld_cg4(ap + 1); }
          }
        }
      }
    }
  }
  __syncthreads();
#if TL
  tv[6] = gtime();
#endif
  // ---- P2 epilogue (warp j = expert j): y = acc * gs2, f = y * (1 + w), sum of f^2 over this CTA\'s columns ----
  if (warp < n) {
    const int j = warp;
    const float sc = s_g2[j] * 256.f;
    float sq = 0.f;
    for (int cl = lane; cl < ntl * 16; cl += 32) {
      const int li = j * ntl + (cl >> 4), r = cl & 15;
      const float* s0 = rb + li * NW * 16 + r;
      float y = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) y += s0[w * 16];
      const float f = (y * sc) * s_nw[cl];
      fbuf[j * (MAXTL * 16) + cl] = f;
      sq = fmaf(f, f, sq);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) atomicAdd(ss + j, sq);
  }
#if TL
  tv[7] = gtime();
#endif
  grid_sync(ctr, base + 2 * GRID);
#if TL
  tv[8] = gtime();
#endif
  // ---- combine: out = sum_slots tw * f * rsqrt(mean(f^2) + eps) ----
  if (tid < ntl * 16) {
    float sv8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) sv8[j] = (j < n) ? ld_cgf(ss + j) : 0.f;
    float o = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (j < n) o = fmaf(s_tw[j] * rsqrtf(sv8[j] * (1.f / 4096.f) + 1e-8f), fbuf[j * (MAXTL * 16) + tid], o);
    out[p0 * 16 + tid] = f2bf(o);
  }
#if TL
  if (tid == 0) {
    tv[9] = gtime();
    tv[10] = (u64)nt1; tv[11] = (u64)n;
#pragma unroll
    for (int i = 0; i < 12; ++i) tl[cta * 16 + i] = tv[i];
  }
#endif
}
'''


class _T1Mod:
    """NVRTC build of _T1_SRC for one device (GRID = its SM count) and one parameter set."""

    def __init__(self, didx, defs):
        from cuda.bindings import nvrtc
        src = "".join("#define %s %s\n" % (k, v) for k, v in sorted(defs.items())) + _T1_SRC
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"se_t1.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"SE-T1 nvrtcCreateProgram failed: {err}")
        opts = [b"--std=c++17", b"--gpu-architecture=sm_90a", b"--ptxas-options=-v"]
        try:
            err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * sz
            nvrtc.nvrtcGetProgramLog(prog, log)
            self.log = log.decode(errors="replace")
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError("SE-T1 CUDA compilation failed:\n" + self.log)
            err, sz = nvrtc.nvrtcGetCUBINSize(prog)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"SE-T1 nvrtcGetCUBINSize failed: {err}")
            cubin = b" " * sz
            err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"SE-T1 nvrtcGetCUBIN failed: {err}")
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        self.cubin = cubin
        nw = int(defs.get("NW", 16))
        self.block = nw * 32
        grid = int(defs["GRID"])
        nslot = int(defs.get("NSLOT", 5))
        maxt1 = (4096 + grid - 1) // grid
        maxtl = (256 + grid - 1) // grid
        rbn = max(maxt1, 8 * maxtl)
        self.smem = nslot * 36864 + 128 + rbn * nw * 64 + 8 * maxtl * 64 + maxtl * 64 + 256
        self.grid = grid
        with cupy.cuda.Device(didx):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fn = self.module.get_function("se_t1")
            f = cu.CUfunction(self.fn.ptr)
            err, = cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SE-T1 cuFuncSetAttribute failed: {err}")
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, self.block, self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SE-T1 occupancy query failed: {err}")
            self.occ = int(nb)
            err, self.regs = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
            err, self.lmem = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)


_T1_MODS = {}
_T1_DEFS = {"NW": 16, "RD": 2, "NSLOT": 5, "EF": 1, "PF2": 0, "SLEEP_NS": 0, "LATE": 2, "TL": 0, "DEC": 0, "P2E": 0, "LATEARR": 1}


def _t1_module(didx, sms, **over):
    defs = dict(_T1_DEFS)
    defs.update(over)
    defs["GRID"] = int(sms)
    key = (didx, tuple(sorted(defs.items())))
    m = _T1_MODS.get(key)
    if m is None:
        m = _T1Mod(didx, defs)
        _T1_MODS[key] = m
    return m


def _t1_pack(w, sf, kind, lut):
    '''Raw NVFP4 [E, R, K/2] codes + [E, R, K/16] E4M3 scales -> [E, T, 36864] uint8 CTA-contiguous tiles:
    32768 B of L8 code words [warp K slice 16][chunk 4][lane 32][4 words] (the entry\'s lossless _repack words), then
    4096 B of scale codes [warp 16][lane 32][chunk 4][rowA, rowB] (the entry\'s 8-bit codes, BF16 multiplier =
    code * 16 + 0x7600).'''
    words, scl = _repack(w, sf, kind, lut)                  # [E,T,64,32,4] int32, [E,T,8(grp),32(lane),16(c8,rowsel)]
    E, T = words.shape[:2]
    s = scl.view(E, T, 8, 8, 4, 2, 4, 2).permute(0, 1, 2, 5, 3, 4, 6, 7).reshape(E, T, 4096)
    return torch.cat((words.contiguous().view(torch.uint8).reshape(E, T, 32768), s), dim=-1).contiguous()


def _t1_build(weights, st, defs=None):
    dev = weights["w13"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    mod = _t1_module(didx, sms, **(defs or {}))
    if mod.occ < 1 or mod.lmem != 0:
        raise RuntimeError(f"SE-T1 kernel not usable: occupancy {mod.occ}, local memory {mod.lmem} B")
    lut = _scale_lut(dev)
    n_e = weights["w13"].shape[0]
    packs = {}
    for name, kind in (("w13", "w13"), ("w2", "w2")):
        parts = []
        for e0 in range(0, n_e, 8):
            sl = slice(e0, min(e0 + 8, n_e))
            parts.append(_t1_pack(weights[name][sl], weights[name + "_sf"][sl].view(torch.uint8), kind, lut))
        packs[name] = torch.cat(parts).contiguous()
        del parts
    st["_t1"] = {
        "w1p": packs["w13"], "w2p": packs["w2"],
        "gs1": weights["w13_gs"].float().contiguous(), "gs2": weights["w2_gs"].float().contiguous(),
        "pnw": weights["post_norm_w"].contiguous(),
        "ctr": torch.zeros(1, dtype=torch.int64, device=dev), "mod": mod, "n_e": n_e, "tl": None,
    }
    torch.cuda.synchronize()
    st["_t1_on"] = True
    return st


def _t1_kernel(data, st, mod=None):
    t = st["_t1"]
    mod = mod or t["mod"]
    cfg = data["config"]
    ls, lc = int(cfg["local_start"]), int(cfg["local_count"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    dev = x.device
    act = torch.empty((8, 4096), dtype=torch.bfloat16, device=dev)
    ss = torch.empty(8, dtype=torch.float32, device=dev)
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
    tl = t["tl"]
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    with torch.cuda.device(dev):
        _launch(mod.fn, mod.grid, mod.block, mod.smem, sp,
                (t["w1p"].data_ptr(), t["w2p"].data_ptr(), x.data_ptr(), ids.data_ptr(), tw.data_ptr(),
                 t["gs1"].data_ptr(), t["gs2"].data_ptr(), t["pnw"].data_ptr(), act.data_ptr(), ss.data_ptr(),
                 t["ctr"].data_ptr(), out.data_ptr(), i32(ls), i32(lc), tl.data_ptr() if tl is not None else 0))
    return out


def _t1_usable(data, st):
    if not st.get("_t1_on"):
        return False
    cfg = data["config"]
    x, ids, tw = data["hidden_states"], data["topk_ids"], data["topk_weights"]
    if int(cfg.get("bs", -1)) != 1 or x.dim() != 2 or x.shape[0] != 1 or x.shape[1] != 4096:
        return False
    if x.dtype != torch.bfloat16 or tuple(ids.shape) != (1, 8) or ids.dtype != torch.int32:
        return False
    if tuple(tw.shape) != (1, 8) or tw.dtype != torch.float32:
        return False
    if cfg.get("top_k", 8) != 8 or cfg.get("d_hidden", 4096) != 4096 or cfg.get("d_expert", 4096) != 4096:
        return False
    ls, lc = int(cfg["local_start"]), int(cfg["local_count"])
    dev = st["_t1"]["w1p"].device
    return 0 <= ls and 0 <= lc and ls + lc <= st["_t1"]["n_e"] and x.device == dev and ids.device == dev and tw.device == dev


_t1_prepare_base = prepare


def prepare(weights):
    st = _t1_prepare_base(weights)
    st["_t1_on"] = False
    try:
        _t1_build(weights, st)
        m = st["_t1"]["mod"]
        print("SE-T1 on: grid", m.grid, "block", m.block, "smem", m.smem, "regs", m.regs, "lmem", m.lmem,
              "occ", m.occ, flush=True)
    except Exception as ex:  # the entry's M=1 path stays in charge
        st.pop("_t1", None)
        st["_t1_on"] = False
        print("SE-T1 off:", repr(ex)[:300], flush=True)
    return st


_t1_kernel_base = kernel_fn


def kernel_fn(data, st):
    if _t1_usable(data, st):
        return _t1_kernel(data, st)
    return _t1_kernel_base(data, st)
# =====================================================================================================================
# ---- okc-kernels/K SP1 (2026-10-31): M = 1 MoE as ONE persistent kernel, pipelined across experts ----
# Fork of moe2's SE-T1 (same 36,864 B CTA-contiguous tiles from _t1_pack, same L8 decode, same mma.sync path).
# Differences:
#  * Per-CTA order P1(e0) P1(e1) P2(e0) P1(e2) P2(e1) ... P1(e_{n-1}) P2(e_{n-2}) P2(e_{n-1}): every CTA takes a slice of
#    EVERY expert's 512 gate/up tiles, so expert k's act is complete about one slice before any CTA needs it; P2(k)
#    compute (from shared memory) overlaps the HBM stream of P1(k+1) (the P1 register ring keeps prefetching across
#    the P2 insertion). Only the last expert's P2 compute sits after the stream.
#  * No grid barriers. act and the per-CTA sum of squares travel as LL records (NCCL LL protocol): one 8-byte store
#    holds 4 data bytes + a 4-byte epoch flag, so a reader that sees the flag sees the data (single-copy atomic 64-bit
#    access); readers poll only the records they need. Epoch = ep + 1 read at start; CTA 0 advances ep at its end
#    (every CTA has read ep by then, because CTA 0 waits for every CTA's last ss record).
#  * P2(k) weights are TMA'd into shared memory slot group k % 2 after the first tile of P1 slice k (not all at start).
#  * act B fragments live in shared memory (per-warp 512 B slice), so x stays in registers and the P1 ring stays live.
# Output: out[0, col] = BF16(sum_k tw_k * f_k[col] * rsqrt(mean(f_k^2) + 1e-8)), f_k = (W2_k act_k) * gs2_k * (1 + w).
# Nothing derived from the inputs survives a call: LL records carry this call's epoch only; ep counts calls.
# =====================================================================================================================
_SP1_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#ifndef NW
#define NW 16
#endif
#define NTHR (NW * 32)
#define CPW (64 / NW)
#ifndef SF6
#define SF6 0
#endif
#if SF6
// SF6 tile: 32768 B codes, then plane A [16 warps][32 lanes] u32, then plane B [16][32] u16 (6-bit scale deltas)
#define TILE_B 35840
#define SFA_B 32768
#define SFB_B 34816
#else
#define TILE_B 36864
#endif
#define CODE_B 32768
#ifndef RD
#define RD 2
#endif
#ifndef GRID
#define GRID 132
#endif
#ifndef TL
#define TL 0
#endif
#ifndef EF
#define EF 1
#endif
#ifndef ROT
#define ROT 41
#endif
#ifndef P2AT
#define P2AT 1
#endif
#ifndef SLEEP_NS
#define SLEEP_NS 0
#endif
#ifndef PT
#define PT 0
#endif
#ifndef STAG
#define STAG 0
#endif
#ifndef EA
#define EA 0
#endif
#define MAXP1 ((512 + GRID - 1) / GRID)
#define MAXP2 ((256 + GRID - 1) / GRID)
#define OFF_RB1 0
#define OFF_ACT (OFF_RB1 + 16 * MAXP1 * NW * 64)
#define OFF_XS (OFF_ACT + 8192)
#define OFF_F (OFF_XS + 8192)
#define OFF_NW (OFF_F + 8 * MAXP2 * 64)
#define OFF_MISC (OFF_NW + MAXP2 * 64)
#define SMEM_BYTES (OFF_MISC + 768)

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// L8 word layout (entry): r0 = W & M, r1 = rotl(W,10) & M, r2 = rotl(W,13) & M, r3 = ((W & 0x001B001B) * 0x4108) & M;
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1 * e4m3 * 2^-8 (exact).
#define MSK_ALL 0x81C081C0u
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 r0 = W & MSK_ALL;
  const u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  const u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  const u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}
__device__ __forceinline__ float bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
  u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ u64 pol_ef() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint4 ldw(const char* p, u64 pol) {
  uint4 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
__device__ __forceinline__ uint2 ldw2(const char* p, u64 pol) {
  uint2 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
  return v;
}
#if SF6
__device__ __forceinline__ uint2 lds_sf6(const char* p, int soffa, int soffb, u64 pol) {
  uint2 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v.x) : "l"(p + soffa), "l"(pol));
  { unsigned short h;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(h) : "l"(p + soffb), "l"(pol));
    v.y = h; }
#else
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v.x) : "l"(p + soffa));
  { unsigned short h; asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(h) : "l"(p + soffb)); v.y = h; }
#endif
  return v;
}
// planes -> the 8 scale-code deltas as bytes: x = (d0,d1,d2,d3), y = (d4..d7); A byte i = d_i | (d_{i+4} & 3) << 6,
// B nibble i = d_{i+4} >> 2
__device__ __forceinline__ uint2 sf6_expand(uint2 ab) {
  const u32 A = ab.x, B = ab.y;
  const u32 x = A & 0x3F3F3F3Fu;
  const u32 yl = (A >> 6) & 0x03030303u;
  const u32 tt = prmt(B, 0u, 0x1100u);                 // bytes (B0, B0, B1, B1)
  const u32 yh = ((tt & 0x000F000Fu) | ((tt >> 4) & 0x0F000F00u)) << 2;
  return make_uint2(x, yl | yh);
}
#endif
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
__device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// LL records: one single-copy-atomic 64-bit access carries 32 data bits + the 32-bit epoch flag.
__device__ __forceinline__ void st_ll(u64* p, u32 data, u32 flag) {
  const u64 v = ((u64)flag << 32) | (u64)data;
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void ld_ll2(const u64* p, u64& a, u64& b) {
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ u64 ld_ll(const u64* p) {
  u64 v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_init(u32 a, u32 c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(u32 a, u32 tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ bool mbar_try(u32 a, u32 par) {
  u32 ok;
  asm volatile("{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n\\tselp.u32 %0, 1, 0, p;\\n\\t}"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void tma_g2s(u32 dst, const void* src, u32 bytes, u32 mbar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}

// One 36,864 B tile from ring slot R: decode + mma; B fragments from registers (P1: the token row x) or from shared
// memory (P2: this warp\'s 256-value act slice). Prefetch tile `pn` (nullptr = none) into the same slot. Per-warp K-slice
// partial sums of the tile\'s 16 rows go to rbt[warp][16].
template <int R>
__device__ __forceinline__ void do_tile(uint4 (&wr)[RD][CPW], uint2 (&sr)[RD], u32 ab,
                                        const char* pn, int woff, int soff, u64 pol, float* rbt, int warp, int g,
                                        int t, u32 sbias) {
  float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#if SF6
  const uint2 sv = sf6_expand(sr[R]);
#else
  const uint2 sv = sr[R];
#endif
#pragma unroll
  for (int c = 0; c < CPW; ++c) {
    const uint4 wv = wr[R][c];
    if (pn != nullptr) wr[R][c] = ldw(pn + woff + c * 512, pol);
    const uint4 b0 = lds128(ab + c * 128), b1 = lds128(ab + c * 128 + 16);
    const u32 q = (c & 2) ? sv.y : sv.x;
    const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + sbias;
    u32 A0, A1, A2, A3;
    decode_word(wv.x, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, b0.x, b0.y);
    decode_word(wv.y, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, b0.z, b0.w);
    decode_word(wv.z, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, b1.x, b1.y);
    decode_word(wv.w, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, b1.z, b1.w);
  }
#if SF6
  if (pn != nullptr) sr[R] = lds_sf6(pn, soff, SFB_B + (soff - SFA_B) / 2, pol);
#else
  if (pn != nullptr) sr[R] = ldw2(pn + soff, pol);
#endif
  if (t == 0) {
    float* d = rbt + warp * 16;
    d[g] = a0[0] + a1[0];
    d[8 + g] = a0[2] + a1[2];
  }
}

// Segment s of this CTA\'s stream (n local experts): 0 = P1(0); 2n-1 = P2(n-1); odd = P1((s+1)/2); even >= 2 = P2(s/2-1).
struct Seg { int p2, k, cnt; const char* base; };
__device__ __forceinline__ Seg seg_of(int s, int n, const int* s_e, const int* s_lo, const int* s_cnt,
                                      const char* w1p, const char* w2p, int p0, int ntl) {
  Seg r;
  if (s == 2 * n - 1) { r.p2 = 1; r.k = n - 1; }
  else if (s == 0) { r.p2 = 0; r.k = 0; }
  else if (s & 1) { r.p2 = 0; r.k = (s + 1) >> 1; }
  else { r.p2 = 1; r.k = (s >> 1) - 1; }
  if (r.p2) { r.cnt = ntl; r.base = w2p + ((size_t)s_e[r.k] * 256 + p0) * TILE_B; }
  else { r.cnt = s_cnt[r.k]; r.base = w1p + ((size_t)s_e[r.k] * 512 + s_lo[r.k]) * TILE_B; }
  return r;
}

extern "C" __global__ void __launch_bounds__(NTHR, 1) sp1(
    const char* __restrict__ w1p, const char* __restrict__ w2p,
    const u16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ gs1, const float* __restrict__ gs2, const u16* __restrict__ pnw,
    u64* __restrict__ actll, u64* __restrict__ ssll, u64* __restrict__ ep, u16* __restrict__ out,
    int ls, int lc, u64* __restrict__ tl, u32 sb1, u32 sb2) {
  extern __shared__ __align__(1024) char sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
#if TL
  u64 tv[14];
#pragma unroll
  for (int i = 0; i < 14; ++i) tv[i] = 0;
  tv[0] = gtime();
#endif
  float* rb1 = (float*)(sm + OFF_RB1);          // [16 segments][MAXP1 tiles][NW warps][16 rows]
  float* fbuf = (float*)(sm + OFF_F);           // [8 experts][MAXP2*16 rows]
  float* s_nw = (float*)(sm + OFF_NW);          // [MAXP2*16] 1 + post_norm_w
  int* s_e = (int*)(sm + OFF_MISC);             // [8] expert id per local ordinal
  int* s_lo = (int*)(sm + OFF_MISC + 32);       // [8] first P1 tile of this CTA\'s slice
  int* s_cnt = (int*)(sm + OFF_MISC + 64);      // [8] P1 tiles in the slice
  float* s_tw = (float*)(sm + OFF_MISC + 96);   // [8]
  float* s_g1 = (float*)(sm + OFF_MISC + 128);  // [8] gs1 * 256
  float* s_g2 = (float*)(sm + OFF_MISC + 160);  // [8] gs2 * 256
  float* s_ss = (float*)(sm + OFF_MISC + 192);  // [8] total sum of squares
  u64* s_sbase = (u64*)(sm + OFF_MISC + 256);   // [16] segment base pointer
  int* s_scnt = (int*)(sm + OFF_MISC + 384);    // [16] segment tile count
  int* s_sp2k = (int*)(sm + OFF_MISC + 448);    // [16] (p2 << 8) | k
  int* s_done = (int*)(sm + OFF_MISC + 512);    // [16] warps finished per segment
  const u32 sbase = (u32)__cvta_generic_to_shared(sm);
  const u32 sact = sbase + OFF_ACT;
  const u32 sxs = sbase + OFF_XS;

  // ---- routing (every warp): local list in slot order ----
  const int myid = lane < 8 ? __ldg(ids + lane) : -1;
  const u64 epv = ld_ll(ep);                       // every thread: same value (written by the previous call\'s CTA 0)
  const uint4 xv = __ldg((const uint4*)(x + warp * 256 + lane * 8));   // this warp\'s 256-value K slice
  const u32 E = (u32)epv + 1u;
  sts128(sxs + warp * 512 + lane * 16, xv.x, xv.y, xv.z, xv.w);
  const bool loc = (lane < 8) && ((unsigned)(myid - ls) < (unsigned)lc);
  const unsigned m = __ballot_sync(0xffffffffu, loc);
  const int n = __popc(m);
  const int p0 = (cta * 256) / GRID, p1 = ((cta + 1) * 256) / GRID, ntl = p1 - p0;
  if (n == 0) {
    for (int i = tid; i < ntl * 16; i += NTHR) out[p0 * 16 + i] = 0;
    if (cta == 0 && tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(ep), "l"(epv + 1ull) : "memory");
    return;
  }
  int sl = 0;
  if (lane < n) {
    unsigned mm = m;
    for (int k = 0; k < lane; ++k) mm &= mm - 1;
    sl = __ffs(mm) - 1;
  }
  const int ej = __shfl_sync(0xffffffffu, myid, sl);   // expert of local ordinal `lane` (lane < n)
  const u64 pol = pol_ef();
  const int woff = ((warp * CPW) * 32 + lane) * 16;
#if SF6
  const int soff = SFA_B + (warp * 32 + lane) * 4;
#else
  const int soff = CODE_B + (warp * 32 + lane) * 8;
#endif
#if TL
  if (tid == 0) tv[11] = gtime();
#endif
  // ---- ring prologue right after the ids: segment 0 = P1(0), this CTA\'s slice starts at tile (cta * 512) / GRID
  // (rotation offset 0 for k = 0); every slice has >= 3 > RD tiles ----
  const int nseg = 2 * n;
  int cs = 0, ci = RD;
  uint4 wr[RD][CPW];
  uint2 sr[RD];
  const char* p_first = w1p + ((size_t)__shfl_sync(0xffffffffu, ej, 0) * 512 + (cta * 512) / GRID) * TILE_B;
#pragma unroll
  for (int r = 0; r < (STAG ? 1 : RD); ++r) {
#pragma unroll
    for (int c = 0; c < CPW; ++c) wr[r][c] = ldw(p_first + (size_t)r * TILE_B + woff + c * 512, pol);
#if SF6
    sr[r] = lds_sf6(p_first + (size_t)r * TILE_B, soff, SFB_B + (soff - SFA_B) / 2, pol);
#else
    sr[r] = ldw2(p_first + (size_t)r * TILE_B + soff, pol);
#endif
  }
#if TL
  if (tid == 0) tv[12] = gtime();
#endif
  // per-expert P1 slice of this CTA (rotated so the 4- vs 3-tile slices move between CTAs; k = 0 unrotated)
  if (warp == 0) {
    if (lane < 8) {
      const int k = lane;
      const int rc = (cta + k * ROT) % GRID;
      s_e[k] = k < n ? ej : 0;
      s_lo[k] = (rc * 512) / GRID;
      s_cnt[k] = ((rc + 1) * 512) / GRID - (rc * 512) / GRID;
      s_tw[k] = k < n ? tw[sl] : 0.f;
      s_g1[k] = k < n ? gs1[ej] * 256.f : 0.f;
      s_g2[k] = k < n ? gs2[ej] * 256.f : 0.f;
    }
    for (int cl = lane; cl < ntl * 16; cl += 32) s_nw[cl] = 1.f + bf2f(pnw[p0 * 16 + cl]);
  }
#if PT
  // pre-touch: one L2 prefetch per future segment\'s first and last tile (page walks start now, in parallel)
  if (warp == 1) {
    const int k = (lane >> 1) & 7, last = lane & 1;
    const int e = __shfl_sync(0xffffffffu, ej, k);   // all 32 lanes take part (k < 8 always)
    if (lane < 2 * n) {
    const int rc = (cta + k * ROT) % GRID;
    const int lo = (rc * 512) / GRID, hi = ((rc + 1) * 512) / GRID;
    const char* a1 = w1p + ((size_t)e * 512 + (last ? hi - 1 : lo)) * TILE_B;
    const char* a2 = w2p + ((size_t)e * 256 + p0 + (last ? ntl - 1 : 0)) * TILE_B;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a1));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a2));
    }
  }
#endif
  __syncthreads();
  if (tid < 2 * n) {
    const Seg sgx = seg_of(tid, n, s_e, s_lo, s_cnt, w1p, w2p, p0, ntl);
    s_sbase[tid] = (u64)sgx.base;
    s_scnt[tid] = sgx.cnt;
    s_sp2k[tid] = (sgx.p2 << 8) | sgx.k;
    s_done[tid] = 0;
  }
  __syncthreads();
#if STAG
  // staggered start: slot 0 went out right after the ids; the other prologue slots go out now, behind it in the
  // DRAM queues, so tile 0 lands early and its refill is issued while slot 1 still streams
#pragma unroll
  for (int r = 1; r < RD; ++r) {
#pragma unroll
    for (int c = 0; c < CPW; ++c) wr[r][c] = ldw(p_first + (size_t)r * TILE_B + woff + c * 512, pol);
#if SF6
    sr[r] = lds_sf6(p_first + (size_t)r * TILE_B, soff, SFB_B + (soff - SFA_B) / 2, pol);
#else
    sr[r] = ldw2(p_first + (size_t)r * TILE_B + soff, pol);
#endif
  }
#endif
  while (cs < nseg && ci >= s_scnt[cs]) { ci -= s_scnt[cs]; ++cs; }   // RD may equal a 3-tile slice

  // ---- the stream ----
  int it = 0;                        // stream tile index (ring slot = it & 1)
#if EA
  int ea_k = -1;
  u64 ea0 = 0, ea1 = 0, ea2 = 0, ea3 = 0;
#endif
#pragma unroll 1
  for (int s = 0; s < nseg; ++s) {
    const int sp2k = s_sp2k[s], scnt = s_scnt[s];
    const bool isp2 = (sp2k >> 8) != 0;
    const int k = sp2k & 255;
    if (isp2) {
      // act(k) B fragments: lanes poll 4 LL records each (this warp\'s 256-value K slice) and store the raw values
      const u64* rp = actll + k * 2048 + warp * 128 + lane * 4;
      u64 r0, r1, r2, r3;
      const u64 tw0 = gtime();
#if EA
      bool have = false;
      if (ea_k == k) {
        r0 = ea0; r1 = ea1; r2 = ea2; r3 = ea3;
        const bool ok0 = ((u32)(r0 >> 32) == E) & ((u32)(r1 >> 32) == E) & ((u32)(r2 >> 32) == E) &
                         ((u32)(r3 >> 32) == E);
        have = __all_sync(0xffffffffu, ok0);
      }
      if (!have)
#endif
      for (;;) {
        ld_ll2(rp, r0, r1); ld_ll2(rp + 2, r2, r3);
        const bool ok = ((u32)(r0 >> 32) == E) & ((u32)(r1 >> 32) == E) & ((u32)(r2 >> 32) == E) &
                        ((u32)(r3 >> 32) == E);
        if (__all_sync(0xffffffffu, ok)) break;
        if (gtime() - tw0 > 2000000000ull) __trap();   // watchdog: never hang the GPU
#if SLEEP_NS > 0
        __nanosleep(SLEEP_NS);
#endif
      }
      sts128(sact + warp * 512 + lane * 16, (u32)r0, (u32)r1, (u32)r2, (u32)r3);
      __syncwarp();
#if TL
      if (k == 0 && tid == 0) tv[3] = gtime();
      if (k == n - 1 && tid == 0) tv[7] = gtime();
#endif
    }
    const u32 ab = (isp2 ? sact : sxs) + warp * 512 + t * 32;
    float* rbk = rb1 + s * (MAXP1 * NW * 16);
#pragma unroll 1
    for (int q = 0; q < scnt; ++q, ++it) {
      const char* pn = nullptr;
      if (cs < nseg) pn = (const char*)s_sbase[cs] + (size_t)ci * TILE_B;
      float* rbt = rbk + q * NW * 16;
#if TL
      if (it == 0 && tid == 0) {
        u64 tfd;
        asm volatile("{\\n\\t.reg .u32 dd;\\n\\tmov.u32 dd, %1;\\n\\tmov.u64 %0, %%globaltimer;\\n\\t}" : "=l"(tfd) : "r"(wr[0][0].x));
        tl[cta * 16 + 14] = tfd;
      }
#endif
#if RD == 3
      const int rs = it % 3;
      if (rs == 0) do_tile<0>(wr, sr, ab, pn, woff, soff, pol, rbt, warp, g, t, isp2 ? sb2 : sb1);
      else if (rs == 1) do_tile<1>(wr, sr, ab, pn, woff, soff, pol, rbt, warp, g, t, isp2 ? sb2 : sb1);
      else do_tile<2>(wr, sr, ab, pn, woff, soff, pol, rbt, warp, g, t, isp2 ? sb2 : sb1);
#elif RD == 2
      if (it & 1) do_tile<1>(wr, sr, ab, pn, woff, soff, pol, rbt, warp, g, t, isp2 ? sb2 : sb1);
      else do_tile<0>(wr, sr, ab, pn, woff, soff, pol, rbt, warp, g, t, isp2 ? sb2 : sb1);
#else
      do_tile<0>(wr, sr, ab, pn, woff, soff, pol, rbt, warp, g, t, isp2 ? sb2 : sb1);
#endif
      if (cs < nseg) {
        if (++ci == s_scnt[cs]) {
          ++cs; ci = 0;
#if EA
          if (cs < nseg) {
            const int nk = s_sp2k[cs];
            if (nk >> 8) {     // the ring now streams P2(k\'): load this warp\'s act(k\') records ahead of use
              ea_k = nk & 255;
              const u64* rq = actll + ea_k * 2048 + warp * 128 + lane * 4;
              ld_ll2(rq, ea0, ea1); ld_ll2(rq + 2, ea2, ea3);
            }
          }
#endif
        }
      }
#if TL
      if (it == 0 && tid == 0) tv[1] = gtime();
#endif
    }
    // segment done for this warp: the LAST warp to finish it runs the epilogue; nobody else waits
    __syncwarp();
    __threadfence_block();
    int old = 0;
    if (lane == 0) old = atomicAdd(s_done + s, 1);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == NW - 1) {
      __threadfence_block();
      if (!isp2) {
        // P1(k) epilogue: act = BF16(silu(gate) * up), published as LL records (2 values per record)
        if (lane < scnt * 4) {
          const int qq = lane >> 2, rp2 = (lane & 3) * 2, tau = s_lo[k] + qq;
          const float* s0 = rbk + qq * NW * 16;
          float gt0 = 0.f, up0 = 0.f, gt1 = 0.f, up1 = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) {
            gt0 += s0[w * 16 + rp2]; up0 += s0[w * 16 + 8 + rp2];
            gt1 += s0[w * 16 + rp2 + 1]; up1 += s0[w * 16 + 8 + rp2 + 1];
          }
          const float sc = s_g1[k];
          gt0 *= sc; up0 *= sc; gt1 *= sc; up1 *= sc;
          const float a0 = gt0 / (1.f + __expf(-gt0)) * up0;
          const float a1 = gt1 / (1.f + __expf(-gt1)) * up1;
          st_ll(actll + k * 2048 + tau * 4 + (rp2 >> 1), f2bf2(a0, a1), E);
        }
#if TL
        if (k == 0 && lane == 0) tl[cta * 16 + 2] = gtime();
        if (k == n - 1 && lane == 0) tl[cta * 16 + 6] = gtime();
#endif
      } else {
        // P2(k) epilogue: y = acc * gs2 * 256, f = y * (1 + w), this CTA\'s sum of f^2 -> LL record
        const float sc = s_g2[k];
        float sq = 0.f;
        for (int cl = lane; cl < ntl * 16; cl += 32) {
          const float* s0 = rbk + (cl >> 4) * NW * 16 + (cl & 15);
          float y = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) y += s0[w * 16];
          const float f = (y * sc) * s_nw[cl];
          fbuf[k * (MAXP2 * 16) + cl] = f;
          sq = fmaf(f, f, sq);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
        if (lane == 0) st_ll(ssll + k * GRID + cta, __float_as_uint(sq), E);
#if TL
        if (k == 0 && lane == 0) tl[cta * 16 + 4] = gtime();
        if (k == n - 1 && lane == 0) tl[cta * 16 + 8] = gtime();
#endif
      }
    }
  }
  __syncthreads();
#if TL
  if (tid == 0) tv[5] = gtime();
#endif
  // ---- combine: warps 0..n-1 sum the GRID ss records of expert j, then every own column ----
  if (warp < n) {
    const u64* rp = ssll + warp * GRID;
    constexpr int NR = (GRID + 31) / 32;
    u64 v[NR];
    unsigned pend = 0;
#pragma unroll
    for (int i = 0; i < NR; ++i) if (lane + 32 * i < GRID) pend |= 1u << i;
    const u64 tw1 = gtime();
    while (__any_sync(0xffffffffu, pend != 0)) {
      if (gtime() - tw1 > 2000000000ull) __trap();   // watchdog
#pragma unroll
      for (int i = 0; i < NR; ++i) if ((pend >> i) & 1u) v[i] = ld_ll(rp + lane + 32 * i);
#pragma unroll
      for (int i = 0; i < NR; ++i) if (((pend >> i) & 1u) && (u32)(v[i] >> 32) == E) pend &= ~(1u << i);
#if SLEEP_NS > 0
      if (pend) __nanosleep(SLEEP_NS);
#endif
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < NR; ++i) if (lane + 32 * i < GRID) s += __uint_as_float((u32)v[i]);
#pragma unroll
    for (int d = 16; d; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (lane == 0) s_ss[warp] = s;
  }
  __syncthreads();
#if TL
  if (tid == 0) tv[9] = gtime();
#endif
  if (tid < ntl * 16) {
    float o = 0.f;
    for (int k = 0; k < n; ++k)
      o = fmaf(s_tw[k] * rsqrtf(s_ss[k] * (1.f / 4096.f) + 1e-8f), fbuf[k * (MAXP2 * 16) + tid], o);
    out[p0 * 16 + tid] = f2bf(o);
  }
  if (cta == 0 && tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(ep), "l"(epv + 1ull) : "memory");
#if TL
  if (tid == 0) {
    tv[10] = gtime();
    tv[13] = (u64)n;
#pragma unroll
    for (int i = 0; i < 14; ++i) if (i != 2 && i != 4 && i != 6 && i != 8) tl[cta * 16 + i] = tv[i];
  }
#endif
}
'''


class _SP1Mod:
    """NVRTC build of _SP1_SRC for one device (GRID = its SM count) and one parameter set."""

    def __init__(self, didx, defs):
        from cuda.bindings import nvrtc
        src = "".join("#define %s %s\n" % (k, v) for k, v in sorted(defs.items())) + _SP1_SRC
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"sp1.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"SP1 nvrtcCreateProgram failed: {err}")
        opts = [b"--std=c++17", b"--gpu-architecture=sm_90a", b"--ptxas-options=-v"]
        try:
            err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * sz
            nvrtc.nvrtcGetProgramLog(prog, log)
            self.log = log.decode(errors="replace")
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError("SP1 CUDA compilation failed:\n" + self.log)
            err, sz = nvrtc.nvrtcGetCUBINSize(prog)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"SP1 nvrtcGetCUBINSize failed: {err}")
            cubin = b" " * sz
            err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError(f"SP1 nvrtcGetCUBIN failed: {err}")
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        self.cubin = cubin
        self.sf6 = int(defs.get("SF6", 0)) != 0
        nw = int(defs.get("NW", 16))
        self.block = nw * 32
        grid = int(defs["GRID"])
        maxp1 = (512 + grid - 1) // grid
        maxp2 = (256 + grid - 1) // grid
        self.smem = 16 * maxp1 * nw * 64 + 8192 + 8192 + 8 * maxp2 * 64 + maxp2 * 64 + 768
        self.grid = grid
        with cupy.cuda.Device(didx):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fn = self.module.get_function("sp1")
            f = cu.CUfunction(self.fn.ptr)
            err, = cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP1 cuFuncSetAttribute failed: {err}")
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, self.block, self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP1 occupancy query failed: {err}")
            self.occ = int(nb)
            err, self.regs = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
            err, self.lmem = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)


_SP1_MODS = {}
_SP1_DEFS = {"NW": 16, "RD": 1, "EF": 1, "TL": 0, "ROT": 41, "SLEEP_NS": 0, "PT": 0, "STAG": 0, "EA": 0, "SF6": 0}


def _sp1_module(didx, sms, **over):
    defs = dict(_SP1_DEFS)
    defs.update(over)
    defs["GRID"] = int(sms)
    key = (didx, tuple(sorted(defs.items())))
    m = _SP1_MODS.get(key)
    if m is None:
        m = _SP1Mod(didx, defs)
        _SP1_MODS[key] = m
    return m


def _sp1_sf6_pack(p8):
    '''SE-T1 tiles [E, T, 36864] uint8 (32768 B codes + 4096 B 8-bit scale codes [warp 16][lane 32][8]) -> SF6 tiles
    [E, T, 35840] (codes + plane A u32 [16][32] + plane B u16 [16][32]) holding 6-bit deltas from the tensor\'s minimum
    non-zero code (a zero code marks an all-zero block, whose codes are zero, so any scale reproduces it). Lossless:
    returns (pack, base) or (None, None) if the non-zero codes span more than 64 values.'''
    E, T = p8.shape[:2]
    sc = p8[:, :, 32768:].reshape(E, T, 16, 32, 8)
    nz = sc != 0
    if not bool(nz.any()):
        return None, None
    lo = int(sc[nz].min().item()); hi = int(sc[nz].max().item())
    if hi - lo > 63:
        return None, None
    d = torch.where(nz, sc.to(torch.int32) - lo, torch.zeros_like(sc, dtype=torch.int32))
    x = d[..., 0] | (d[..., 1] << 8) | (d[..., 2] << 16) | (d[..., 3] << 24)
    lowy = (d[..., 4] & 3) | ((d[..., 5] & 3) << 8) | ((d[..., 6] & 3) << 16) | ((d[..., 7] & 3) << 24)
    A = x | (lowy << 6)
    B = (d[..., 4] >> 2) | ((d[..., 5] >> 2) << 4) | ((d[..., 6] >> 2) << 8) | ((d[..., 7] >> 2) << 12)
    a8 = A.contiguous().view(torch.uint8).reshape(E, T, 2048)
    b8 = B.to(torch.int16).contiguous().view(torch.uint8).reshape(E, T, 1024)
    out = torch.cat((p8[:, :, :32768], a8, b8), dim=-1).contiguous()
    # exactness check of the expansion (host model of sf6_expand) on all tiles
    Bu = B.to(torch.int64) & 0xFFFF
    tt = (Bu & 0xFF) | ((Bu & 0xFF) << 8) | (((Bu >> 8) & 0xFF) << 16) | (((Bu >> 8) & 0xFF) << 24)
    yh = (((tt & 0x000F000F) | ((tt >> 4) & 0x0F000F00)) << 2) & 0xFFFFFFFF
    yl = ((A.to(torch.int64) & 0xFFFFFFFF) >> 6) & 0x03030303
    xr = (A.to(torch.int64) & 0xFFFFFFFF) & 0x3F3F3F3F
    yr = yl | yh
    xe = (d[..., 0] | (d[..., 1] << 8) | (d[..., 2] << 16) | (d[..., 3] << 24)).to(torch.int64)
    ye = (d[..., 4] | (d[..., 5] << 8) | (d[..., 6] << 16) | (d[..., 7] << 24)).to(torch.int64)
    if not (torch.equal(xr, xe) and torch.equal(yr, ye)):
        raise RuntimeError("SP1 SF6 pack: expansion check failed")
    return out, lo


def _sp1_build(weights, st, defs=None):
    """Needs st['_t1'] (SE-T1 packs). Adds the SP1 module and its LL scratch (zero flags; epoch counter)."""
    t = st["_t1"]
    dev = t["w1p"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    defs = dict(defs or {})
    if "sf6_bases" not in t and int(defs.get("SF6", _SP1_DEFS.get("SF6", 0))):   # SF6 copy only when asked
        t["sf6_bases"] = None
        try:
            a, b1 = _sp1_sf6_pack(t["w1p"])
            b, b2 = _sp1_sf6_pack(t["w2p"]) if a is not None else (None, None)
            if a is not None and b is not None:
                t["w1p6"], t["w2p6"], t["sf6_bases"] = a, b, (b1, b2)
        except Exception as ex:  # noqa: BLE001
            print("SP1 SF6 off:", repr(ex)[:200], flush=True)
    if t.get("sf6_bases") is None:
        defs["SF6"] = 0
    mod = _sp1_module(didx, sms, **defs)
    if mod.occ < 1 or mod.lmem != 0:
        info = " | ".join(l.strip() for l in mod.log.splitlines() if "registers" in l or "spill" in l or "stack" in l)
        raise RuntimeError(f"SP1 kernel not usable: occupancy {mod.occ}, local memory {mod.lmem} B; ptxas: {info}")
    st["_sp1"] = {
        "mod": mod,
        "actll": torch.zeros((8, 2048), dtype=torch.int64, device=dev),
        "ssll": torch.zeros((8, sms), dtype=torch.int64, device=dev),
        "ep": torch.zeros(1, dtype=torch.int64, device=dev),
        "tl": None,
    }
    torch.cuda.synchronize()
    st["_sp1_on"] = True
    return st


def _sp1_kernel(data, st, mod=None):
    t = st["_t1"]
    s = st["_sp1"]
    mod = mod or s["mod"]
    cfg = data["config"]
    ls, lc = int(cfg["local_start"]), int(cfg["local_count"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    dev = x.device
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
    tl = s["tl"]
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    u32_ = np.uint32
    if mod.sf6:
        w1, w2 = t["w1p6"], t["w2p6"]
        b1, b2 = t["sf6_bases"]
        sb1, sb2 = ((b1 * 16 + 0x7600) * 0x10001) & 0xFFFFFFFF, ((b2 * 16 + 0x7600) * 0x10001) & 0xFFFFFFFF
    else:
        w1, w2 = t["w1p"], t["w2p"]
        sb1 = sb2 = 0x76007600
    with torch.cuda.device(dev):
        _launch(mod.fn, mod.grid, mod.block, mod.smem, sp,
                (w1.data_ptr(), w2.data_ptr(), x.data_ptr(), ids.data_ptr(), tw.data_ptr(),
                 t["gs1"].data_ptr(), t["gs2"].data_ptr(), t["pnw"].data_ptr(), s["actll"].data_ptr(),
                 s["ssll"].data_ptr(), s["ep"].data_ptr(), out.data_ptr(), i32(ls), i32(lc),
                 tl.data_ptr() if tl is not None else 0, u32_(sb1), u32_(sb2)))
    return out


_sp1_prepare_base = prepare


def prepare(weights):
    st = _sp1_prepare_base(weights)
    st["_sp1_on"] = False
    if st.get("_t1_on"):
        try:
            _sp1_build(weights, st)
            m = st["_sp1"]["mod"]
            print("SP1 on: grid", m.grid, "block", m.block, "smem", m.smem, "regs", m.regs, "lmem", m.lmem,
                  "occ", m.occ, flush=True)
        except Exception as ex:
            st.pop("_sp1", None)
            st["_sp1_on"] = False
            print("SP1 off:", repr(ex)[:300], flush=True)
    return st


_sp1_kernel_prev = kernel_fn


def kernel_fn(data, st):
    if st.get("_sp1_on") and _t1_usable(data, st):
        return _sp1_kernel(data, st)
    return _sp1_kernel_prev(data, st)


# =====================================================================================================================
# ---- okc-kernels/K SP1T (2026-10-31): SP1 with a TMA shared-memory ring. One producer warp streams every tile as 4
# pieces of 9,216 B (cp.async.bulk + per-piece mbarriers), keeping at most FLP pieces in flight per SM, into NST
# 36,864 B stages; 16 consumer warps decode from shared memory and release stages through per-stage empty mbarriers.
# Same stream order, LL act/ss records, segment epilogues and combine as SP1. Tiles are re-laid per warp (2 KB codes +
# 256 B scales contiguous) so a warp waits only for its own piece: a lossless re-layout of SE-T1's packs.
# =====================================================================================================================
_SP1T_SRC = '''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define NWC 16
#define NTHR ((NWC + 1) * 32)
#define CPW 4
#define TILE_B 36864
#define WSL 2304
#define PIECE_B 9216
#define NPC 4
#ifndef NST
#define NST 4
#endif
#ifndef FLP
#define FLP 4
#endif
#ifndef GRID
#define GRID 132
#endif
#ifndef TL
#define TL 0
#endif
#ifndef EF
#define EF 1
#endif
#ifndef ROT
#define ROT 41
#endif
#define MAXP1 ((512 + GRID - 1) / GRID)
#define MAXP2 ((256 + GRID - 1) / GRID)
#define NSS 8
#define OFF_ST 0
#define OFF_RB (NST * TILE_B)
#define OFF_ACT (OFF_RB + NSS * MAXP1 * NWC * 64)
#define OFF_XS (OFF_ACT + 8192)
#define OFF_F (OFF_XS + 8192)
#define OFF_NW (OFF_F + 8 * MAXP2 * 64)
#define OFF_MBAR (OFF_NW + MAXP2 * 64)
#define OFF_MISC (OFF_MBAR + (NST * NPC + NST) * 8)
#define SMEM_BYTES (OFF_MISC + 768)
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// L8 word layout (entry): r0 = W & M, r1 = rotl(W,10) & M, r2 = rotl(W,13) & M, r3 = ((W & 0x001B001B) * 0x4108) & M;
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1 * e4m3 * 2^-8 (exact).
#define MSK_ALL 0x81C081C0u
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 r0 = W & MSK_ALL;
  const u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  const u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  const u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}
__device__ __forceinline__ float bf2f(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
  u32 r; asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ u64 pol_ef() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint4 ldw(const char* p, u64 pol) {
  uint4 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
__device__ __forceinline__ uint2 ldw2(const char* p, u64 pol) {
  uint2 v;
#if EF
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
  return v;
}
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v;
}
__device__ __forceinline__ void sts128(u32 a, u32 x, u32 y, u32 z, u32 w) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
// LL records: one single-copy-atomic 64-bit access carries 32 data bits + the 32-bit epoch flag.
__device__ __forceinline__ void st_ll(u64* p, u32 data, u32 flag) {
  const u64 v = ((u64)flag << 32) | (u64)data;
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void ld_ll2(const u64* p, u64& a, u64& b) {
  asm volatile("ld.relaxed.gpu.global.v2.b64 {%0,%1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ u64 ld_ll(const u64* p) {
  u64 v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ u64 gtime() { u64 t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mbar_init(u32 a, u32 c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(u32 a, u32 tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(tx) : "memory");
}
__device__ __forceinline__ bool mbar_try(u32 a, u32 par) {
  u32 ok;
  asm volatile("{\\n\\t.reg .pred p;\\n\\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n\\tselp.u32 %0, 1, 0, p;\\n\\t}"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void tma_g2s(u32 dst, const void* src, u32 bytes, u32 mbar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}


__device__ __forceinline__ void mbar_arrive(u32 a) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mbar_wait(u32 a, u32 par) {
  const u64 t0 = gtime();
  while (!mbar_try(a, par)) {
    if (gtime() - t0 > 2000000000ull) __trap();
  }
}
__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, %0;" :: "r"(NWC * 32) : "memory"); }

// Segment s of this CTA\'s stream (n local experts): 0 = P1(0); 2n-1 = P2(n-1); odd = P1((s+1)/2); even >= 2 = P2(s/2-1).
struct Seg { int p2, k, cnt; const char* base; };
__device__ __forceinline__ Seg seg_of(int s, int n, const int* s_e, const int* s_lo, const int* s_cnt,
                                      const char* w1p, const char* w2p, int p0, int ntl) {
  Seg r;
  if (s == 2 * n - 1) { r.p2 = 1; r.k = n - 1; }
  else if (s == 0) { r.p2 = 0; r.k = 0; }
  else if (s & 1) { r.p2 = 0; r.k = (s + 1) >> 1; }
  else { r.p2 = 1; r.k = (s >> 1) - 1; }
  if (r.p2) { r.cnt = ntl; r.base = w2p + ((size_t)s_e[r.k] * 256 + p0) * TILE_B; }
  else { r.cnt = s_cnt[r.k]; r.base = w1p + ((size_t)s_e[r.k] * 512 + s_lo[r.k]) * TILE_B; }
  return r;
}

// tiles in the per-warp layout: warp w slice at w * 2304 = [4 chunks x 32 lanes x 16 B codes][32 lanes x 8 B scales]
extern "C" __global__ void __launch_bounds__(NTHR, 1) sp1t(
    const char* __restrict__ w1p, const char* __restrict__ w2p,
    const u16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ tw,
    const float* __restrict__ gs1, const float* __restrict__ gs2, const u16* __restrict__ pnw,
    u64* __restrict__ actll, u64* __restrict__ ssll, u64* __restrict__ ep, u16* __restrict__ out,
    int ls, int lc, u64* __restrict__ tl) {
  extern __shared__ __align__(1024) char sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
#if TL
  u64 tv[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) tv[i] = 0;
  tv[0] = gtime();
#endif
  float* rbase = (float*)(sm + OFF_RB);
  float* fbuf = (float*)(sm + OFF_F);
  float* s_nw = (float*)(sm + OFF_NW);
  int* s_e = (int*)(sm + OFF_MISC);
  int* s_lo = (int*)(sm + OFF_MISC + 32);
  int* s_cnt = (int*)(sm + OFF_MISC + 64);
  float* s_tw = (float*)(sm + OFF_MISC + 96);
  float* s_g1 = (float*)(sm + OFF_MISC + 128);
  float* s_g2 = (float*)(sm + OFF_MISC + 160);
  float* s_ss = (float*)(sm + OFF_MISC + 192);
  u64* s_sbase = (u64*)(sm + OFF_MISC + 256);
  int* s_scnt = (int*)(sm + OFF_MISC + 384);
  int* s_sp2k = (int*)(sm + OFF_MISC + 448);
  int* s_done = (int*)(sm + OFF_MISC + 512);
  const u32 sbase = (u32)__cvta_generic_to_shared(sm);
  const u32 sact = sbase + OFF_ACT, sxs = sbase + OFF_XS;
  const u32 fullb = sbase + OFF_MBAR;                 // [NST][NPC]
  const u32 emptyb = fullb + NST * NPC * 8;           // [NST]

  const int myid = lane < 8 ? __ldg(ids + lane) : -1;
  const u64 epv = ld_ll(ep);
  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
  if (warp < NWC) xv = __ldg((const uint4*)(x + warp * 256 + lane * 8));
  const u32 E = (u32)epv + 1u;
  const bool loc = (lane < 8) && ((unsigned)(myid - ls) < (unsigned)lc);
  const unsigned m = __ballot_sync(0xffffffffu, loc);
  const int n = __popc(m);
  const int p0 = (cta * 256) / GRID, p1 = ((cta + 1) * 256) / GRID, ntl = p1 - p0;
  if (n == 0) {
    for (int i = tid; i < ntl * 16; i += NTHR) out[p0 * 16 + i] = 0;
    if (cta == 0 && tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(ep), "l"(epv + 1ull) : "memory");
    return;
  }
  int sl = 0;
  if (lane < n) {
    unsigned mm = m;
    for (int k = 0; k < lane; ++k) mm &= mm - 1;
    sl = __ffs(mm) - 1;
  }
  const int ej = __shfl_sync(0xffffffffu, myid, sl);
#if TL
  if (tid == 0) tv[11] = gtime();
#endif
  if (warp < NWC) sts128(sxs + warp * 512 + lane * 16, xv.x, xv.y, xv.z, xv.w);
  volatile int* s_ready = (volatile int*)(sm + OFF_MISC + 640);
  if (tid < 16) s_done[tid] = 0;
  if (warp == NWC && lane == 0) {
    for (int i = 0; i < NST * NPC; ++i) mbar_init(fullb + 8 * i, 1);
    for (int i = 0; i < NST; ++i) mbar_init(emptyb + 8 * i, NWC);
    fence_mbar_init();
    *s_ready = 0;
  }
  __syncthreads();   // mbarriers initialised, x slices stored, s_ready = 0
  const int nseg = 2 * n;
  // segment 0 = P1(0) of this CTA, computable from the ids alone (rotation offset 0 for k = 0)
  const int lo0 = (cta * 512) / GRID, cnt0 = ((cta + 1) * 512) / GRID - lo0;
  const int e0 = __shfl_sync(0xffffffffu, ej, 0);

  // ---------------- producer warp: one thread streams every piece, <= FLP pieces in flight ----------------
  if (warp == NWC) {
    if (lane == 0) {
      const u64 pol = pol_ef();
      int i = 0, j = 0;
#if TL
      tv[12] = gtime();
#endif
      for (int s = 0; s < nseg; ++s) {
        const char* base;
        int cnt;
        if (s == 0) {
          base = w1p + ((size_t)e0 * 512 + lo0) * TILE_B;
          cnt = cnt0;
        } else {
          if (s == 1) {   // the tables are built by warp 0 while segment 0 streams
            const u64 tw2 = gtime();
            while (*s_ready == 0) { if (gtime() - tw2 > 2000000000ull) __trap(); }
            __threadfence_block();
          }
          base = (const char*)s_sbase[s];
          cnt = s_scnt[s];
        }
        for (int q = 0; q < cnt; ++q, ++i) {
          const int stg = i % NST;
          if (i >= NST) mbar_wait(emptyb + 8 * stg, (u32)(((i / NST) - 1) & 1));
#pragma unroll 1
          for (int pc = 0; pc < NPC; ++pc, ++j) {
            if (j >= FLP) {
              const int jj = j - FLP, ti = jj / NPC, pp = jj % NPC;
              mbar_wait(fullb + 8 * ((ti % NST) * NPC + pp), (u32)((ti / NST) & 1));
            }
            const u32 fb = fullb + 8 * (stg * NPC + pc);
            mbar_expect(fb, PIECE_B);
            tma_g2s(sbase + OFF_ST + stg * TILE_B + pc * PIECE_B, base + (size_t)q * TILE_B + pc * PIECE_B, PIECE_B, fb, pol);
          }
        }
      }
#if TL
      tl[cta * 16 + 13] = tv[12];
#endif
    }
    return;
  }

  // tables (warp 0) while the producer already streams segment 0
  if (warp == 0) {
    if (lane < 8) {
      const int k = lane;
      const int rc = (cta + k * ROT) % GRID;
      s_e[k] = k < n ? ej : 0;
      s_lo[k] = (rc * 512) / GRID;
      s_cnt[k] = ((rc + 1) * 512) / GRID - (rc * 512) / GRID;
      s_tw[k] = k < n ? tw[sl] : 0.f;
      s_g1[k] = k < n ? gs1[ej] * 256.f : 0.f;
      s_g2[k] = k < n ? gs2[ej] * 256.f : 0.f;
    }
    for (int cl = lane; cl < ntl * 16; cl += 32) s_nw[cl] = 1.f + bf2f(pnw[p0 * 16 + cl]);
    __syncwarp();
    if (lane < nseg) {
      const Seg sgx = seg_of(lane, n, s_e, s_lo, s_cnt, w1p, w2p, p0, ntl);
      s_sbase[lane] = (u64)sgx.base;
      s_scnt[lane] = sgx.cnt;
      s_sp2k[lane] = (sgx.p2 << 8) | sgx.k;
    }
    __syncwarp();
    __threadfence_block();
    if (lane == 0) *s_ready = 1;
  }

  // ---------------- consumer warps ----------------
  int i = 0;
  bool tready = false;
#pragma unroll 1
  for (int s = 0; s < nseg; ++s) {
    if (s > 0 && !tready) {
      const u64 tw3 = gtime();
      while (*s_ready == 0) { if (gtime() - tw3 > 2000000000ull) __trap(); }
      __threadfence_block();
      tready = true;
    }
    const int sp2k = s > 0 ? s_sp2k[s] : 0, scnt = s > 0 ? s_scnt[s] : cnt0;
    const bool isp2 = (sp2k >> 8) != 0;
    const int k = sp2k & 255;
    if (isp2) {
      const u64* rp = actll + k * 2048 + warp * 128 + lane * 4;
      u64 r0, r1, r2, r3;
      const u64 tw0 = gtime();
      for (;;) {
        ld_ll2(rp, r0, r1); ld_ll2(rp + 2, r2, r3);
        const bool ok = ((u32)(r0 >> 32) == E) & ((u32)(r1 >> 32) == E) & ((u32)(r2 >> 32) == E) &
                        ((u32)(r3 >> 32) == E);
        if (__all_sync(0xffffffffu, ok)) break;
        if (gtime() - tw0 > 2000000000ull) __trap();
      }
      sts128(sact + warp * 512 + lane * 16, (u32)r0, (u32)r1, (u32)r2, (u32)r3);
      __syncwarp();
#if TL
      if (k == 0 && tid == 0) tv[3] = gtime();
      if (k == n - 1 && tid == 0) tv[7] = gtime();
#endif
    }
    const u32 ab = (isp2 ? sact : sxs) + warp * 512 + t * 32;
    float* rbk = rbase + (s % NSS) * (MAXP1 * NWC * 16);
#pragma unroll 1
    for (int q = 0; q < scnt; ++q, ++i) {
      const int stg = i % NST;
      mbar_wait(fullb + 8 * (stg * NPC + (warp >> 2)), (u32)((i / NST) & 1));
#if TL
      if (i == 0 && tid == 0) tv[14] = gtime();
#endif
      const u32 tb = sbase + OFF_ST + stg * TILE_B + warp * WSL;
      const uint2 sv = lds64(tb + 2048 + lane * 8);
      float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int c = 0; c < CPW; ++c) {
        const uint4 wv = lds128(tb + c * 512 + lane * 16);
        const uint4 b0 = lds128(ab + c * 128), b1 = lds128(ab + c * 128 + 16);
        const u32 qv = (c & 2) ? sv.y : sv.x;
        const u32 sgp = prmt(qv, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
        u32 A0, A1, A2, A3;
        decode_word(wv.x, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, b0.x, b0.y);
        decode_word(wv.y, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, b0.z, b0.w);
        decode_word(wv.z, sgp, A0, A1, A2, A3); mma16816(a0, A0, A1, A2, A3, b1.x, b1.y);
        decode_word(wv.w, sgp, A0, A1, A2, A3); mma16816(a1, A0, A1, A2, A3, b1.z, b1.w);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(emptyb + 8 * stg);   // this warp is done with the stage
      if (t == 0) {
        float* d = rbk + q * NWC * 16 + warp * 16;
        d[g] = a0[0] + a1[0];
        d[8 + g] = a0[2] + a1[2];
      }
#if TL
      if (i == 0 && tid == 0) tv[1] = gtime();
#endif
    }
    // segment done for this warp: the LAST warp to finish it runs the epilogue
    __syncwarp();
    __threadfence_block();
    int old = 0;
    if (lane == 0) old = atomicAdd(s_done + s, 1);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old == NWC - 1) {
      if (!tready) {
        const u64 tw4 = gtime();
        while (*s_ready == 0) { if (gtime() - tw4 > 2000000000ull) __trap(); }
        tready = true;
      }
      __threadfence_block();
      if (!isp2) {
        if (lane < scnt * 4) {
          const int qq = lane >> 2, rp2 = (lane & 3) * 2, tau = s_lo[k] + qq;
          const float* s0 = rbk + qq * NWC * 16;
          float gt0 = 0.f, up0 = 0.f, gt1 = 0.f, up1 = 0.f;
#pragma unroll
          for (int w = 0; w < NWC; ++w) {
            gt0 += s0[w * 16 + rp2]; up0 += s0[w * 16 + 8 + rp2];
            gt1 += s0[w * 16 + rp2 + 1]; up1 += s0[w * 16 + 8 + rp2 + 1];
          }
          const float sc = s_g1[k];
          gt0 *= sc; up0 *= sc; gt1 *= sc; up1 *= sc;
          const float a0 = gt0 / (1.f + __expf(-gt0)) * up0;
          const float a1 = gt1 / (1.f + __expf(-gt1)) * up1;
          st_ll(actll + k * 2048 + tau * 4 + (rp2 >> 1), f2bf2(a0, a1), E);
        }
#if TL
        if (k == 0 && lane == 0) tl[cta * 16 + 2] = gtime();
        if (k == n - 1 && lane == 0) tl[cta * 16 + 6] = gtime();
#endif
      } else {
        const float sc = s_g2[k];
        float sq = 0.f;
        for (int cl = lane; cl < ntl * 16; cl += 32) {
          const float* s0 = rbk + (cl >> 4) * NWC * 16 + (cl & 15);
          float y = 0.f;
#pragma unroll
          for (int w = 0; w < NWC; ++w) y += s0[w * 16];
          const float f = (y * sc) * s_nw[cl];
          fbuf[k * (MAXP2 * 16) + cl] = f;
          sq = fmaf(f, f, sq);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
        if (lane == 0) st_ll(ssll + k * GRID + cta, __float_as_uint(sq), E);
#if TL
        if (k == 0 && lane == 0) tl[cta * 16 + 4] = gtime();
        if (k == n - 1 && lane == 0) tl[cta * 16 + 8] = gtime();
#endif
      }
    }
  }
  bar_cons();
#if TL
  if (tid == 0) tv[5] = gtime();
#endif
  if (warp < n) {
    const u64* rp = ssll + warp * GRID;
    constexpr int NR = (GRID + 31) / 32;
    u64 v[NR];
    unsigned pend = 0;
#pragma unroll
    for (int ii = 0; ii < NR; ++ii) if (lane + 32 * ii < GRID) pend |= 1u << ii;
    const u64 tw1 = gtime();
    while (__any_sync(0xffffffffu, pend != 0)) {
      if (gtime() - tw1 > 2000000000ull) __trap();
#pragma unroll
      for (int ii = 0; ii < NR; ++ii) if ((pend >> ii) & 1u) v[ii] = ld_ll(rp + lane + 32 * ii);
#pragma unroll
      for (int ii = 0; ii < NR; ++ii) if (((pend >> ii) & 1u) && (u32)(v[ii] >> 32) == E) pend &= ~(1u << ii);
    }
    float sacc = 0.f;
#pragma unroll
    for (int ii = 0; ii < NR; ++ii) if (lane + 32 * ii < GRID) sacc += __uint_as_float((u32)v[ii]);
#pragma unroll
    for (int d = 16; d; d >>= 1) sacc += __shfl_xor_sync(0xffffffffu, sacc, d);
    if (lane == 0) s_ss[warp] = sacc;
  }
  bar_cons();
#if TL
  if (tid == 0) tv[9] = gtime();
#endif
  if (tid < ntl * 16) {
    float o = 0.f;
    for (int kk = 0; kk < n; ++kk)
      o = fmaf(s_tw[kk] * rsqrtf(s_ss[kk] * (1.f / 4096.f) + 1e-8f), fbuf[kk * (MAXP2 * 16) + tid], o);
    out[p0 * 16 + tid] = f2bf(o);
  }
  if (cta == 0 && tid == 0) asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(ep), "l"(epv + 1ull) : "memory");
#if TL
  if (tid == 0) {
    tv[10] = gtime();
#pragma unroll
    for (int ii = 0; ii < 16; ++ii) if (ii != 2 && ii != 4 && ii != 6 && ii != 8 && ii != 13) tl[cta * 16 + ii] = tv[ii];
  }
#endif
}
'''


class _SP1TMod:
    """NVRTC build of _SP1T_SRC (kernel sp1t) for one device and one parameter set."""

    def __init__(self, didx, defs):
        from cuda.bindings import nvrtc
        src = "".join("#define %s %s\n" % (k, v) for k, v in sorted(defs.items())) + _SP1T_SRC
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"sp1t.cu", 0, [], [])
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"SP1T nvrtcCreateProgram failed: {err}")
        opts = [b"--std=c++17", b"--gpu-architecture=sm_90a", b"--ptxas-options=-v"]
        try:
            err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
            _, sz = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * sz
            nvrtc.nvrtcGetProgramLog(prog, log)
            self.log = log.decode(errors="replace")
            if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
                raise RuntimeError("SP1T CUDA compilation failed:\n" + self.log)
            err, sz = nvrtc.nvrtcGetCUBINSize(prog)
            cubin = b" " * sz
            err, = nvrtc.nvrtcGetCUBIN(prog, cubin)
        finally:
            nvrtc.nvrtcDestroyProgram(prog)
        self.cubin = cubin
        self.sf6 = False
        self.block = 17 * 32
        grid = int(defs["GRID"])
        nst = int(defs.get("NST", 4))
        maxp1 = (512 + grid - 1) // grid
        maxp2 = (256 + grid - 1) // grid
        self.smem = nst * 36864 + 8 * maxp1 * 16 * 64 + 8192 + 8192 + 8 * maxp2 * 64 + maxp2 * 64 + (nst * 4 + nst) * 8 + 768
        self.grid = grid
        with cupy.cuda.Device(didx):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fn = self.module.get_function("sp1t")
            f = cu.CUfunction(self.fn.ptr)
            err, = cu.cuFuncSetAttribute(f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                         self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"SP1T cuFuncSetAttribute failed: {err}")
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, self.block, self.smem)
            self.occ = int(nb)
            err, self.regs = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
            err, self.lmem = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)


_SP1T_MODS = {}
_SP1T_DEFS = {"NST": 4, "FLP": 6, "EF": 1, "TL": 0, "ROT": 41}


def _sp1t_module(didx, sms, **over):
    defs = dict(_SP1T_DEFS)
    defs.update(over)
    defs["GRID"] = int(sms)
    key = (didx, tuple(sorted(defs.items())))
    m = _SP1T_MODS.get(key)
    if m is None:
        m = _SP1TMod(didx, defs)
        _SP1T_MODS[key] = m
    return m


def _sp1t_wl(p8):
    """SE-T1 tiles [E, T, 36864] (codes [warp][2048 B], then scales [warp][256 B]) -> per-warp [warp][2048 + 256 B]."""
    E, T = p8.shape[:2]
    codes = p8[:, :, :32768].reshape(E, T, 16, 2048)
    scl = p8[:, :, 32768:].reshape(E, T, 16, 256)
    return torch.cat((codes, scl), dim=-1).reshape(E, T, 36864).contiguous()


def _sp1t_build(weights, st, defs=None):
    t = st["_t1"]
    dev = t["w1p"].device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    mod = _sp1t_module(didx, sms, **(defs or {}))
    if mod.occ < 1 or mod.lmem != 0:
        info = " | ".join(l.strip() for l in mod.log.splitlines() if "registers" in l or "spill" in l or "stack" in l)
        raise RuntimeError(f"SP1T kernel not usable: occupancy {mod.occ}, local memory {mod.lmem} B; ptxas: {info}")
    if "w1wl" not in t:
        t["w1wl"], t["w2wl"] = _sp1t_wl(t["w1p"]), _sp1t_wl(t["w2p"])
    st["_sp1t"] = {
        "mod": mod,
        "actll": torch.zeros((8, 2048), dtype=torch.int64, device=dev),
        "ssll": torch.zeros((8, sms), dtype=torch.int64, device=dev),
        "ep": torch.zeros(1, dtype=torch.int64, device=dev),
        "tl": None,
    }
    torch.cuda.synchronize()
    st["_sp1t_on"] = True
    return st


def _sp1t_kernel(data, st, mod=None):
    t = st["_t1"]
    s = st["_sp1t"]
    mod = mod or s["mod"]
    cfg = data["config"]
    ls, lc = int(cfg["local_start"]), int(cfg["local_count"])
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].contiguous()
    tw = data["topk_weights"].contiguous()
    dev = x.device
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
    tl = s["tl"]
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    with torch.cuda.device(dev):
        _launch(mod.fn, mod.grid, mod.block, mod.smem, sp,
                (t["w1wl"].data_ptr(), t["w2wl"].data_ptr(), x.data_ptr(), ids.data_ptr(), tw.data_ptr(),
                 t["gs1"].data_ptr(), t["gs2"].data_ptr(), t["pnw"].data_ptr(), s["actll"].data_ptr(),
                 s["ssll"].data_ptr(), s["ep"].data_ptr(), out.data_ptr(), i32(ls), i32(lc),
                 tl.data_ptr() if tl is not None else 0))
    return out


_sp1t_prepare_base = prepare


def prepare(weights):
    st = _sp1t_prepare_base(weights)
    st["_sp1t_on"] = False
    if st.get("_t1_on") and _SP1T_ON:
        try:
            _sp1t_build(weights, st)
            m = st["_sp1t"]["mod"]
            print("SP1T on: grid", m.grid, "block", m.block, "smem", m.smem, "regs", m.regs, "lmem", m.lmem,
                  "occ", m.occ, flush=True)
        except Exception as ex:  # noqa: BLE001
            st.pop("_sp1t", None)
            st["_sp1t_on"] = False
            print("SP1T off:", repr(ex)[:400], flush=True)
    return st


_SP1T_ON = True
_SP1T_TIMED = True   # kernel_fn at bs=1 uses SP1T (SP1 stays built as the fallback)
_sp1t_kernel_prev = kernel_fn


def kernel_fn(data, st):
    if _SP1T_TIMED and st.get("_sp1t_on") and _t1_usable(data, st):
        return _sp1t_kernel(data, st)
    return _sp1t_kernel_prev(data, st)



# ---- moe2 NTTRIM layer (2026-10-31; bundle config t2t4t6n1: H200 CHECK fc2bdc25 bs16 +0.65%, bs24 +0.29%, bs32 +0.57%; LB/T5 off: H200 bs8 0.99): fewer SASS instructions per weight word in the M<=32 hot loops, same numerics ----
# Targets the SF60 NT2T build (M 9..32: cta_pass_tma = NT1, cta_pass_tma2 = NT2) and the M 2..8 LB build (run through the
# SF60-LB module, NTT_T5). Module-level toggles (read at import for the module sources and at prepare for the tensors;
# a probe builds any other combination with _ntt_src() and swaps st['_sf60_variants'][kind] or calls _nr_kernel):
#   NTT_T2  scale fields re-packed so each chunk's two 6-bit deltas (base 96, 12 B/lane/group as before) already sit
#           under the sgp mask: SF60 decoder kind 3, 17 instructions per 8 chunks instead of 31 (kind 2) / 48 (LB's own).
#           New [e, G, 8, 17920] packet tensors (weight bytes copied, scale tail re-encoded, decode round trip checked).
#   NTT_T4  NT2T cta_pass_tma2: the next group's B source is one carried u64 pointer (LDGSTS [R.64+h*0x80]) instead of
#           a 32-bit offset, sign extension and 64-bit add per cp.async.
#   NTT_T6  per-group control in cta_pass_tma/_tma2: the group loop runs in pairs (stage offsets, barrier slot and LDS
#           immediates are constants; the barrier parity flips once per pair), the queue-claim test is hoisted, thread 0
#           forms its packet address inside its own block, and the B source is a carried pointer.
#   NTT_T5  M 2..8 run the SF60-LB module (kind 3 with NTT_T2, else the entry's kind 2) instead of _NR_LB_SRC.
# Every load (TMA packet issue, B cp.async, scale LDS) stays at its program point. Every sgp value is bit-identical to
# the entry's (raw*16 + 0x7600 per half); decode, MMA and FP32 accumulation order are unchanged.
NTT_T2 = True
NTT_T4 = True
NTT_T5 = False
NTT_T6_LB = False       # NTT6 in the LB build (only its NT1 loop is hot at M 2..8)
NTT_T6_NT2T = "nt1"    # NTT6 in the NT2T build: False, "nt1" (cta_pass_tma only) or True. H100: both loops unrolled lost
                        # 0.8-1.0% at bs 24/32 (NT1+NT2 loops then 35 KB of hot code vs 19 KB), so off by default
NTT_T6A = False         # no-unroll control trims (hoisted claim, elected packet issue) where NTT6 does not unroll; statically
                        # +0.09/word on NT1 (ptxas re-materialises addresses), kept for experiments only
NTT_T6 = bool(NTT_T6_LB or NTT_T6_NT2T)
NTT_T7 = False          # one packet in flight at item start: c2_tma_begin issues packet 0 only, packet 1 goes out after group
                        # 0's barrier (then g+1 at group g as before); fewer bytes in flight when packet 0 is latency-critical.
                        # Off until the H200 probe answers it (H200: a d1 kernel ran 9% faster with half the bytes in flight)
_NTT_SRC0 = {"nt2t": _SF60_NT2T_SRC, "lb": _SF60_LB_SRC}   # the entry's sources (kind 0/1/2 decoders)


def _ntt_rep(s, old, new, n, tag):
    c = s.count(old)
    if c != n:
        raise RuntimeError("NTT anchor %s: count %d, expected %d" % (tag, c, n))
    return s.replace(old, new)


def _ntt_span(src, name):
    """[start, end) of `template <int MODE>\\n__device__ __noinline__ void name(...) {...}` in src."""
    sig = "template <int MODE>\n__device__ __noinline__ void %s(\n" % name
    if src.count(sig) != 1:
        raise RuntimeError("NTT function %s: count %d" % (name, src.count(sig)))
    a = src.index(sig)
    k = src.index(") {\n", a) + 2
    d = 0
    for p in range(k, len(src)):
        if src[p] == "{":
            d += 1
        elif src[p] == "}":
            d -= 1
            if d == 0:
                return a, p + 1
    raise RuntimeError("NTT function %s: unbalanced braces" % name)


_NTT_DEC_OLD = "      u32 sgp;\n      constexpr int kind=(MODE==1?SF60_KIND1:SF60_KIND2);\n      if constexpr(kind==2) {\n"
_NTT_DEC_NEW = '''      u32 sgp;
      constexpr int kind=(MODE==1?SF60_KIND1:SF60_KIND2);
      if constexpr(kind==3) {
        // NTT2 layout (_ntt_repack): chunk c\'s rowA/rowB deltas at the sgp mask bits 4-9 / 20-25.
        // c 0,2,4: sx/sy/sz bits 4-9, 20-25. c 1,3,5: bits 10-15, 26-31. c 6/7: low nibbles at sx/sy bits 0-3, 16-19,
        // top two bits at sz bits 0-1, 16-17 (c 6) and 2-3, 18-19 (c 7). Same sgp bits as kinds 0..2.
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        static_assert(((PHASE_BASE(MODE)*16u+0x7600u)&0x83f0u)==0u,"NTT2 needs base = 32 mod 64");
        if (c < 6) {          // 1 LOP3 (+ 1 IMAD.HI = w >> 6 for odd c); bias in a register, mask immediate
          const u32 w0 = c < 2 ? sx : (c < 4 ? sy : sz);
          u32 w = w0;
          if (c & 1) asm("mul.hi.u32 %0, %1, 0x4000000;" : "=r"(w) : "r"(w0));
          asm("lop3.b32 %0, %1, 0x03f003f0, %2, 0xea;" : "=r"(sgp) : "r"(w), "r"(bias));
        } else {              // 2 LOP3 + 2 IMAD: (lo*16 + bias) + hi*(256 or 64), disjoint fields (no carries)
          const u32 lo = (c == 6 ? sx : sy) & 0x000f000fu;
          const u32 hi = sz & (c == 6 ? 0x00030003u : 0x000c000cu);
          u32 t;
          asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(t) : "r"(lo), "r"(bias));
          if (c == 6) asm("mad.lo.u32 %0, %1, 256, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
          else asm("mad.lo.u32 %0, %1, 64, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
        }
      } else if constexpr(kind==2) {
'''

_NTT_HELPERS = '''// NTT6 helpers: 32-bit shared load by address; one elected lane of warp 0 issues the next packet (address formed
// inside the branch; elect.sync keeps ptxas from predicating the block into every warp\'s path)
__device__ __forceinline__ bool ntt_elect() {
  u32 p; asm volatile("{\\n\\t.reg .pred e;\\n\\telect.sync _|e, 0xffffffff;\\n\\tselp.u32 %0, 1, 0, e;\\n\\t}" : "=r"(p)); return p != 0;
}
__device__ __forceinline__ u32 ntt_lds32(u32 a) {
  u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ void ntt_packet(char* wstage, u32 bar, int stage, u64 pk, int next) {
  const u32 bb = bar + stage * 8;
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
  u64 src;
  asm("mad.wide.u32 %0, %1, 17920, %2;" : "=l"(src) : "r"(next), "l"(pk));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],17920,[%2];"
               :: "r"((u32)__cvta_generic_to_shared(wstage + stage * 17920)), "l"(src), "r"(bb) : "memory");
}
'''

# group-loop head of the entry's cta_pass_tma (NT1) / cta_pass_tma2 (NT2), up to and including the weight LDS
_NTT_HEAD1 = '''  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = (grp + 1 < NGRP);
    c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);
    const char* sfp=sstage+(grp&1)*17920+tp*384+lane*4;
    const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256);
%SO%
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
          const int next=grp+1,stage=next&1;
          const u32 bb=bar+stage*8;
          asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
          c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
        }
%BCOPY%
      }
      const uint4 wq=lds128(wstage+(grp&1)*17920+tp*4096+c*512+lane*16);
'''
_NTT_SO1 = "    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;"
_NTT_SO2 = "    const u32 so = 0; // NT2T: one 16 KB B slab, reused only after all readers retire"
_NTT_BC1 = '''
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();'''
_NTT_BC2 = "\n"
_NTT_TAIL1 = "\n    }\n  }\n  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;"
_NTT_TAIL2 = '''
    }
    if (more) {
      // Every warp has consumed all B words. No cp.async may overwrite the slab before this barrier.
      __syncthreads();
      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
      }
      cp_commit();
    }
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;'''

# NTT6 head: same statements per group, in the same order; st = grp & 1 is a constant in each unrolled copy
_NTT_HEAD6 = '''  int claimed = 0;
  // NTT6: groups in pairs (st = grp & 1 is a constant in each copy), barrier parity flips once per pair, hoisted claim
  // test, the packet is issued by one elected lane of warp 0 with its address formed inside the branch, LDS addresses
  // are base + immediate. Every thread holds the packet base (warp 0\'s elected lane may be any lane).
  const bool ntt_w0p = (threadIdx.x >> 5) == 0;
  const bool ntt_cl = threadIdx.x == 0 && qctr != nullptr;
  const u64 ntt_pk = ctx[MODE==1?0:2] + (u64)((int)(((u64)wp - ctx[MODE==1?4:5]) >> 15) >> 2) * 143360ull;   // packet 0 of this item
  const u32 ntt_w0 = (u32)__cvta_generic_to_shared(wstage) + (u32)(tp * 4096 + lane * 16);
  const u32 ntt_s0 = (u32)__cvta_generic_to_shared(sstage) + (u32)(tp * 384 + lane * 4);
  const char* ntt_bn = bsrc0 + CH * 128;                          // B source of group grp + 1
  int ntt_par = 0;
  for (int ntt_gp = 0; ntt_gp < NGRP; ntt_gp += 2) {
#pragma unroll
  for (int ntt_st = 0; ntt_st < 2; ++ntt_st) {
    const int grp = ntt_gp + ntt_st;
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (ntt_st == 1 && ntt_gp == NGRP - 2 && ntt_cl) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = ntt_st == 0 || ntt_gp + 2 < NGRP;
    c2_tma_wait(bar + ntt_st * 8, ntt_par);
    const u32 ntt_sa = ntt_s0 + (u32)(ntt_st * 17920);
    const u32 sx = ntt_lds32(ntt_sa), sy = ntt_lds32(ntt_sa + 128u), sz = ntt_lds32(ntt_sa + 256u);
%SO%
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (ntt_w0p && (ntt_st == 0 ? ntt_gp != 0 : ntt_gp + 2 < NGRP)) { if (ntt_elect()) ntt_packet(wstage, bar, ntt_st ^ 1, ntt_pk, grp + 1); }
%BCOPY%
      }
      const uint4 wq = lds128s(ntt_w0 + (u32)(ntt_st * 17920 + c * 512));
'''
_NTT_SO6 = "    const u32 so = (u32)ntt_st * (u32)STAGE_BYTES;"
_NTT_BC6 = '''        if (more) {
          char* dst = sm + (ntt_st ^ 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, ntt_bn + h * 128);
          }
        }
        ntt_bn += CH * 128;
        cp_commit();'''
_NTT_TAIL61 = "\n    }\n  }\n  ntt_par ^= 1;\n  }\n  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;"
_NTT_TAIL62 = '''
    }
    if (more) {
      // Every warp has consumed all B words. No cp.async may overwrite the slab before this barrier.
      __syncthreads();
      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, %BSRC%);
      }
      cp_commit();
    }
    ntt_bn += CH * 128;
  }
  ntt_par ^= 1;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;'''
_NTT_BSRC0 = "bsrc0 + (CH * (grp + 1) + h) * 128"
_NTT_BSRC4 = "ntt_bn + h * 128"


_NTT_CLAIM0 = "    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop\n"
_NTT_CLAIMA = "    if (grp == NGRP - 1 && ntt_cl) claimed = atomicAdd(qctr, 1);   // result used after the loop (NTT6a: hoisted test)\n"
_NTT_PKT0 = '''        if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
          const int next=grp+1,stage=next&1;
          const u32 bb=bar+stage*8;
          asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
          c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
        }
'''
_NTT_PKTA = "        if (ntt_w0p && grp >= 1 && grp + 1 < NGRP) { if (ntt_elect()) ntt_packet(wstage, bar, (grp + 1) & 1, ntt_pk, grp + 1); }\n"
_NTT_DECLA = '''  // NTT6a (no unroll): hoisted claim test; the packet is issued by one elected lane of warp 0 with its address formed
  // inside the branch (no per-group packet pointer in every thread). Every thread holds the packet base.
  const bool ntt_w0p = (threadIdx.x >> 5) == 0;
  const bool ntt_cl = threadIdx.x == 0 && qctr != nullptr;
  const u64 ntt_pk = ctx[MODE==1?0:2] + (u64)((int)(((u64)wp - ctx[MODE==1?4:5]) >> 15) >> 2) * 143360ull;   // packet 0 of this item
'''


def _ntt_loop(fn, nt, t4, t6, t6a=False):
    """Rewrite the group loop of one cta_pass_tma (nt=1) / cta_pass_tma2 (nt=2) function text.
    t6: groups unrolled in pairs (NTT6); t6a (used only without t6): hoisted claim + elected packet issue, no unroll."""
    head = _NTT_HEAD1.replace("%SO%", _NTT_SO1 if nt == 1 else _NTT_SO2).replace("%BCOPY%", _NTT_BC1 if nt == 1 else _NTT_BC2)
    tail = _NTT_TAIL1 if nt == 1 else _NTT_TAIL2
    if fn.count(head) != 1 or fn.count(tail) != 1:
        raise RuntimeError("NTT loop anchors nt%d: head %d tail %d" % (nt, fn.count(head), fn.count(tail)))
    i = fn.index(head) + len(head)
    j = fn.index(tail, i)
    body = fn[i:j]
    if not body.startswith("      const u32 q=c==0?sx:") or body.count("mma16816(acc[j]") != 1:
        raise RuntimeError("NTT loop body nt%d" % nt)
    if t6:
        h6 = _NTT_HEAD6.replace("%SO%", _NTT_SO6 if nt == 1 else _NTT_SO2).replace("%BCOPY%", _NTT_BC6 if nt == 1 else "")
        t6s = _NTT_TAIL61 if nt == 1 else _NTT_TAIL62.replace("%BSRC%", _NTT_BSRC4 if t4 else _NTT_BSRC0)
        return fn[:fn.index(head)] + h6 + body + t6s + fn[j + len(tail):]
    h, t = head, tail
    if t6a:
        h = _NTT_DECLA + _ntt_rep(_ntt_rep(h, _NTT_CLAIM0, _NTT_CLAIMA, 1, "t6a claim"), _NTT_PKT0, _NTT_PKTA, 1, "t6a packet")
    if t4 and nt == 2:
        h = "  const char* ntt_bn = bsrc0 + CH * 128;   // NTT4: B source of group grp + 1\n" + h
        t = _ntt_rep(_ntt_rep(t, _NTT_BSRC0, _NTT_BSRC4, 1, "t4 bsrc"), "      cp_commit();\n    }\n  }\n",
                     "      cp_commit();\n    }\n    ntt_bn += CH * 128;\n  }\n", 1, "t4 bump")
    return fn[:fn.index(head)] + h + body + t + fn[j + len(tail):]


def _ntt_src(which, t2, t4, t6, t6a=False, t7=False):
    '''Patched SF60 source: which = \'nt2t\' (_SF60_NT2T_SRC) or \'lb\' (_SF60_LB_SRC); (False, False, False) = the entry\'s.
    t6: True (both loops unrolled in pairs), "nt1" (cta_pass_tma only) or False; t6a: no-unroll control trims for every
    loop that t6 leaves alone; t7: one packet at item start (packet 1 issued after group 0\'s barrier).'''
    src = _NTT_SRC0[which]
    if t2:
        src = _ntt_rep(src, _NTT_DEC_OLD, _NTT_DEC_NEW, 2 if which == "nt2t" else 1, "decoder " + which)
    fns = [("cta_pass_tma", 1)] + ([("cta_pass_tma2", 2)] if which == "nt2t" else [])
    helpers = False
    for name, nt in fns:
        u6 = t6 is True or (t6 == "nt1" and nt == 1)
        ua = bool(t6a) and not u6
        if u6 or ua or (t4 and nt == 2):
            a, b = _ntt_span(src, name)
            src = src[:a] + _ntt_loop(src[a:b], nt, t4, u6, ua) + src[b:]
            helpers = helpers or u6 or ua
    if helpers:
        a, _ = _ntt_span(src, "cta_pass_tma")
        src = src[:a] + _NTT_HELPERS + src[a:]
    if t7:
        src = _ntt_rep(src, "    for(int stage=0;stage<2;++stage) {\n      const u32 bb=bar+stage*8;",
                       "    for(int stage=0;stage<1;++stage) {   // NTT7: packet 0 only; packet 1 after group 0's barrier\n"
                       "      const u32 bb=bar+stage*8;", 1, "t7 begin")
        n0 = src.count("if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {")
        n6 = src.count("(ntt_st == 0 ? ntt_gp != 0 : ntt_gp + 2 < NGRP)")
        na = src.count("if (ntt_w0p && grp >= 1 && grp + 1 < NGRP)")
        if n0 + n6 + na != len(fns):
            raise RuntimeError("NTT7 packet anchors %d+%d+%d != %d" % (n0, n6, na, len(fns)))
        src = src.replace("if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {", "if(threadIdx.x==0&&grp+1<NGRP) {")
        src = src.replace("(ntt_st == 0 ? ntt_gp != 0 : ntt_gp + 2 < NGRP)", "(ntt_st == 0 || ntt_gp + 2 < NGRP)")
        src = src.replace("if (ntt_w0p && grp >= 1 && grp + 1 < NGRP)", "if (ntt_w0p && grp + 1 < NGRP)")
    return src


# the production sources: module globals compiled by _sf60_module at prepare
_SF60_NT2T_SRC = _ntt_src("nt2t", NTT_T2, NTT_T4, NTT_T6_NT2T, NTT_T6A, NTT_T7)
_SF60_LB_SRC = _ntt_src("lb", NTT_T2, False, NTT_T6_LB, NTT_T6A, NTT_T7)


def _ntt_repack(st, src, k, ntiles, base):
    """Kind-3 packets [e, ntiles//4, 8, 17920]: src's weight bytes (0..16383 of each packet) + the scale tail re-encoded
    from the raw scale bytes (delta = raw - base, 6 bits). Raises unless the device decode reproduces every delta."""
    phase = "w13" if k == 1 else "w2"
    raw = st[phase + "_old_s"].view(torch.uint8)
    e = raw.shape[0]
    d = raw.reshape(e, ntiles, 8, 32, 8, 2).to(torch.int32) - base          # [e, T, grp, lane, chunk, rowA/rowB]
    if int(d.min().item()) < 0 or int(d.max().item()) > 63:
        raise RuntimeError("NTT2 delta out of range")
    A = lambda c: d[..., c, 0].to(torch.int64)
    B = lambda c: d[..., c, 1].to(torch.int64)
    two = lambda c, s: (A(c) << s) | (B(c) << (s + 16))
    w0 = two(0, 4) | two(1, 10) | (A(6) & 15) | ((B(6) & 15) << 16)
    w1 = two(2, 4) | two(3, 10) | (A(7) & 15) | ((B(7) & 15) << 16)
    w2 = two(4, 4) | two(5, 10) | (A(6) >> 4) | ((B(6) >> 4) << 16) | ((A(7) >> 4) << 2) | ((B(7) >> 4) << 18)
    W = torch.stack((w0, w1, w2), dim=-2)                                    # [e, T, grp, word, lane] (word-major, as before)
    del w0, w1, w2
    if int(W.min().item()) < 0 or int(W.max().item()) >= (1 << 32):
        raise RuntimeError("NTT2 word range")
    x, y, z = W[..., 0, :], W[..., 1, :], W[..., 2, :]
    m = 0x03F003F0
    dec = (x & m, (x >> 6) & m, y & m, (y >> 6) & m, z & m, (z >> 6) & m,
           ((x & 0x000F000F) << 4) + ((z & 0x00030003) << 8), ((y & 0x000F000F) << 4) + ((z & 0x000C000C) << 6))
    for c in range(8):
        if not torch.equal(dec[c], (A(c) << 4) | (B(c) << 20)):
            raise RuntimeError("NTT2 round trip chunk %d" % c)
    del dec, x, y, z, d
    words = torch.where(W >= (1 << 31), W - (1 << 32), W).to(torch.int32).contiguous()
    del W
    s = words.view(torch.uint8).reshape(e, ntiles // 4, 4, 8, 384).permute(0, 1, 3, 2, 4).reshape(e, ntiles // 4, 8, 1536)
    return torch.cat((src[..., :16384], s), dim=-1).contiguous()


_ntt_sf60_setup0 = _sf60_setup


def _sf60_setup(st, dev):
    """NTT_T2: SF60 variants with the kind-3 scale layout (one re-packed tensor pair shared by lb and l16p when they alias);
    otherwise, when a scale range does not fit, or if the kind-3 build fails, the entry's setup (kinds 2/1/0)."""
    if not NTT_T2 or not st.get("_nr_on"):
        return _ntt_sf60_setup0(st, dev)
    try:
        return _ntt_setup3(st, dev)
    except Exception as e:  # noqa: BLE001
        print("NTT2 FALLBACK to the entry's SF60 setup:", type(e).__name__, str(e)[:200], flush=True)
        return _ntt_sf60_setup0(st, dev)


def _ntt_setup3(st, dev):
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    kinds = [kd for kd in ("lb", "l16p") if kd in st.get("_nr_kinds", ()) and (kd == "lb" or st.get("_nt2t_on"))]
    plan = {}
    for kd in kinds:
        for k, phase, ntiles in [(1, "w13", 512), (2, "w2", 256)]:
            b0 = st["_" + kd + "_bases"][k - 1]
            raw = st[phase + "_old_s"].view(torch.uint8)
            lo, hi = int(raw.min().item()), int(raw.max().item())
            ba = ((b0 - 32) // 64) * 64 + 32
            if not (lo == b0 and 0 <= lo - ba and hi - ba <= 60):
                print("NTT2 off: scale range", kd, k, lo, hi, b0, flush=True)
                return _ntt_sf60_setup0(st, dev)
            plan[(kd, k)] = (phase, ntiles, ba, lo, hi)
    st["_sf60_variants"] = {}
    made = {}
    for kd in kinds:
        v = {key: value for key, value in st.items() if key != "_sf60_variants"}
        bases, highs = [], []
        for k in (1, 2):
            phase, ntiles, ba, lo, hi = plan[(kd, k)]
            src = st["_" + kd + "_ws" + str(k)]
            key = (src.data_ptr(), k, ba)
            if key not in made:
                made[key] = _ntt_repack(st, src, k, ntiles, ba)
            v["_" + kd + "_ws" + str(k)] = made[key]
            bases.append(ba)
            highs.append(hi)
        v["_" + kd + "_bases"] = tuple(bases)
        mod = _sf60_module(didx, kd, v, (3, 3))
        if mod.occ < 4:
            print("NTT2", kd, "occ", mod.occ, "below 4: entry path", flush=True)
            continue
        st["_sf60_variants"][kd] = (v, mod)
        print("NTT", kd, "original", st["_" + kd + "_bases"], "highs", highs, "bases", bases, "kinds [3, 3] occ", mod.occ,
              "smem", mod.smem, "t4", int(NTT_T4), "t5", int(NTT_T5), "t6", NTT_T6_LB if kd == "lb" else NTT_T6_NT2T, "t7", int(NTT_T7), flush=True)
    torch.cuda.synchronize()
    return st


_ntt_kfn_base = kernel_fn


def kernel_fn(data, st):
    if NTT_T5:
        kind = _nr_kind(data, st)
        if kind == "lb":
            vm = st.get("_sf60_variants", {}).get("lb")
            if vm is not None:
                return _nr_kernel("lb", data, vm[0], mod=vm[1])
    return _ntt_kfn_base(data, st)


# ---- moe2 MID layer (2026-10-31): M 40..127 run the r64fc engine instead of the old base engine (nearby shapes;
# H200 CHECK 687af972ab3d4726 paired: bs40 +2.3%, 48 +4.4%, 64 +5.1%, 80 +5.0%, 96 +5.8%, 112 +6.8%, 127 +9.1%; removes
# the 127 -> 128 cliff). Scored shapes unchanged.
_mid_kernel_base = kernel_fn


def kernel_fn(data, st):
    m = data["hidden_states"].shape[0]
    if 40 <= m < 128:
        return _r64fc_kernel_fn(data, st)
    return _mid_kernel_base(data, st)

# ==== block t8wcmb (moe2 2026-10-29, moe2/t8wcmb/block.py; H200 CHECK dfb27e3b +1.39%/+1.04% at T8) appended by okc-kernels/I 2026-10-31 ====
# T8 WCMB: the layer LT8 two-columns/thread combine on standalone NR1.
# No route/weight/scale/GEMM edits. The standalone NR1 norms are persistent;
# the last of eight readers, rather than an arbitrary column CTA, resets them.
_T8WCMB_ON = bool(globals().get('_T8WCMB_ON_INIT', True))
_T8WCMB_MODS = {}


def _t8wcmb_source(src):
    start = src.index('extern "C" __global__ void __launch_bounds__(256)\ncombine_kernel(')
    old = src[start:]
    assert old.rstrip().endswith('if (t == 0 && tid == 64) meta[NR_CTR] = 0;\n}')
    assert old.count('pdl_wait();') == 1
    sig_end = old.index(' {\n') + 3
    sig = old[:sig_end]
    # Keep the standalone's call-input-before-wait contract. In the layer,
    # ids/tw are predecessor outputs; here they are original call inputs.
    prologue_start = old.index('  // PDL_A_COMBINE_PROLOGUE_BEGIN\n')
    prologue_end = old.index('  // PDL_A_COMBINE_PROLOGUE_END\n') + len('  // PDL_A_COMBINE_PROLOGUE_END\n')
    prologue = old[prologue_start:prologue_end]
    body = r'''  const int t = (int)blockIdx.x >> 3;
  const int tid = (int)threadIdx.x;
  const int col = (((int)blockIdx.x & 7) << 9) + (tid << 1);
  float wv[2];
  {
    const u32 wr = (u32)pdl_load_i((const int*)(nw + col));
    wv[0] = bf2f(wr & 0xffffu); wv[1] = bf2f(wr >> 16);
  }
'''
    body += prologue
    body += '''  u32 cy[8];
  float ssv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    cy[s] = 0u;
    if (rr[s] >= 0)
      cy[s] = (u32)pdl_load_i((const int*)(y + (long long)rr[s] * 4096 + col));
  }
#pragma unroll
  for (int s = 0; s < 8; ++s)
    ssv[s] = rr[s] >= 0 ? pdl_load_f(ss + rr[s]) : 0.f;
  float acc[2];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float v[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int s = k + 4 * h;
      v[h][0] = 0.f; v[h][1] = 0.f;
      if (rr[s] >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(ssv[s], 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        v[h][0] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(cy[s] & 0xffffu), wv[0]), inv), sw);
        v[h][1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(cy[s] >> 16), wv[1]), inv), sw);
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float pr = __fadd_rn(v[0][i], v[1][i]);
      acc[i] = k == 0 ? pr : __fadd_rn(acc[i], pr);
    }
  }
  *(u32*)(out + (long long)t * 4096 + col) = f2bf(acc[0]) | (f2bf(acc[1]) << 16);
  // All threads have consumed ss before any thread announces this CTA.
  // NR meta[1..8] is otherwise unused (queue at 0, done[32] at 32..63).
  // No polling: the last reader clears the norms and atomicInc wraps to 0.
  // A subsequent plain fused launch starts only after this whole grid ends.
  __syncthreads();
  if (tid == 0 && atomicInc((unsigned*)(meta + 1 + t), 7u) == 7u) {
#pragma unroll
    for (int s = 0; s < 8; ++s) ss[t * 8 + s] = 0.f;
  }
  if (blockIdx.x == 0 && tid >= 32 && tid < 64) meta[NR_DONE + tid - 32] = 0;
  if (blockIdx.x == 0 && tid == 64) meta[NR_CTR] = 0;
}
'''
    return src[:start] + sig + body


_T8WCMB_SRC = _t8wcmb_source(_NR_LB_SRC)


def _t8wcmb_module(didx, st):
    prefix, bases = _nr_prefix('lb', st)
    key = (didx, bases)
    mod = _T8WCMB_MODS.get(key)
    if mod is None:
        mod = _LBMod(prefix + _T8WCMB_SRC, didx, 128, _LB_SMEM)
        if mod.occ < 4:
            raise RuntimeError('T8 WCMB fused occupancy below 4')
        _T8WCMB_MODS[key] = mod
    return mod


_t8wcmb_retained = kernel_fn


def _t8wcmb_kernel(data, st):
    M, ls, lc = _check_inputs(data, st)
    assert M == 8 and _nr_kind(data, st) == 'lb'
    x = data['hidden_states'].contiguous()
    ids = data['topk_ids'].contiguous()
    tw = data['topk_weights'].contiguous()
    dev = x.device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _t8wcmb_module(didx, st)
    P = M * 8
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    nrm, nrss = st['_nr_meta'], st['_nr_ss']
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    grid = _NR_SMS[didx] * 4
    qoff = max(grid - 2, 0) if mod.occ >= 4 else 0
    args = (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(),
            st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), nrss.data_ptr(),
            nrm.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc),
            st['w13_old_w'].data_ptr(), st['w13_old_s'].data_ptr(),
            st['w2_old_w'].data_ptr(), st['w2_old_s'].data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(),
            i32(qoff), st['_lb_ws1'].data_ptr(), st['_lb_ws1'].data_ptr(),
            st['_lb_ws2'].data_ptr(), st['_lb_ws2'].data_ptr())
    cargs = (y.data_ptr(), nrss.data_ptr(), nrm.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(),
             i32(M), ids.data_ptr(), i32(ls), i32(lc))
    fused, combine = mod.get_function('fused_kernel'), mod.get_function('combine_kernel')
    with torch.cuda.device(dev):
        _launch(fused, grid, mod.block, mod.smem, sp, args, pdl=False)
        _launch(combine, M * 8, 256, 0, sp, cargs, pdl=st['pdl'])
    return out


_t8wcmb_prepare_base = prepare


def prepare(weights):
    st = _t8wcmb_prepare_base(weights)
    if st.get('_nr_on') and 'lb' in st.get('_nr_kinds', ()):
        dev = weights['w13'].device
        didx = dev.index if dev.index is not None else torch.cuda.current_device()
        _t8wcmb_module(didx, st)
    return st


def kernel_fn(data, st):
    if (_T8WCMB_ON and not st.get('_t8wcmb_off', False)
            and data['hidden_states'].shape[0] == 8 and _nr_kind(data, st) == 'lb'):
        return _t8wcmb_kernel(data, st)
    return _t8wcmb_retained(data, st)

# =====================================================================================================================
# ==== GP2D layer (okc-kernels/X for W, 2026-10-31): batches of 128..3072 tokens on the decoder's GP2P2 + MOEBLK2
# ==== MoE engine (route_kernel -> fused_kernel -> combine_kernel, module key (cil 1, s5 1, glu 0, warm 0, dsc 0)).
# The engine is our own muse_decode_layer MoE (decoder entry lineage u81p + moelayer's MOEBLK2 80eb4d60). Its code is
# stored below as one lzma + base85 payload (the decoder file, packed base 819b987c, plus the MOEBLK2 block) and exec'd
# into a PRIVATE namespace, so none of its names touch this file's globals; only the GP2 pieces are used: the lossless
# GP2 NVFP4 repack of the 32 local experts, the CIL interleave copy and one NVRTC module. Same arithmetic contract as
# the board: FP32 accumulation, BF16 inter / y, post-expert RMSNorm with weight-first bf16(1 + w) and eps 1e-8, FP32
# top-k weighted sum, BF16 out. prepare() self-checks it against the previous kernel_fn on random routings and keeps
# the previous path for every shape if anything fails; kernel_fn only takes ep8 (local_start 0, local_count 32, top 8).
# The decoder payload contains third-party code: the VJR attention kernel derives from team vjeux's repository
# https://github.com/vjeux/okc-2026 (commit 3fa2f6b8), licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0 . Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific language governing permissions and limitations under the
# License. (That attention code is not called by this file.)
# =====================================================================================================================
import time as _gp2d_time
_GP2D_ON = [bool(globals().get('_GP2D_ON_INIT', True))]
_GP2D_LO, _GP2D_HI = 128, 3072
_GP2D_KEY = (1, 1, 0, 0, 0)
_GP2D_INFO = {}
_GP2D = {}
_GP2D_PAYLOAD = '''# Readable standalone GP2 namespace: exact runtime-resolved dependencies.

import cupy.cuda.compiler as _cupy_compiler
import cupy.cuda.function as _cupy_function
import re as _mb_re
import ctypes as ctypes
import cuda.bindings.driver as cu
import cupy as cupy
import numpy as np
import struct as struct
import torch as torch

H = 4096
I = 4096
_C3_GP2_ACTIVE = True
_C3_GP2_PTRS = set()
_GP2_POS = (((15,
8,
7,
6,),
(31,
24,
23,
22,),),
((5,
30,
29,
28,),
(21,
14,
13,
12,),),
((2,
27,
26,
25,),
(18,
11,
10,
9,),),
((1,
0,
4,
3,),
(17,
16,
20,
19,),),)
_MB_DBG = [None]
_MB_MODS = {}
_MB_OPTS = (\'--std=c++17\',
\'--gpu-architecture=sm_90a\',)
_MB_PREFIX = \'\'\'#define NTMAX_ 4
#define MINB_ 2
#define KS_ALL 0
#define FC_ON 1
#define PF_GROUPS 0
\'\'\'
_MB_RS_DISPATCH = \'\'\'
template <int MODE, int NT>
__device__ __forceinline__ void rs_loop(float* acc, const uint4* wp, const uint4* sp,
    const char* bs, bool bl, u32 bd, const char* bs1, bool bl1, u32 bd1,
    u32 sm, int* qc, u32 qs) {
  static_assert(NT == 2 || NT == 3 || NT == 4 || NT == 5 || NT == 6 || NT == 7 || NT == 8, "RS WGMMA NT2/3/4/5/6/7/8");
  if constexpr (MODE == 1) {
    if constexpr (NT == 2) rs_loop_1_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_1_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 4) rs_loop_1_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 5) rs_loop_1_5(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 6) rs_loop_1_6(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 7) rs_loop_1_7(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else rs_loop_1_8(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
  } else {
    if constexpr (NT == 2) rs_loop_2_2(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 3) rs_loop_2_3(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 4) rs_loop_2_4(acc, wp, sp, bs, bl, bd, sm, qc, qs);
    else if constexpr (NT == 5) rs_loop_2_5(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 6) rs_loop_2_6(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else if constexpr (NT == 7) rs_loop_2_7(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
    else rs_loop_2_8(acc, wp, sp, bs, bl, bd, sm, qc, qs, bs1, bl1, bd1);
  }
}
\'\'\'
_MB_SOPTS = {1: {\'ssm\': True,
\'snt\': 5},
2: {\'ssm\': True,
\'snt\': 2},
3: {\'ssm\': True,
\'snt\': 5,
\'scg\': True}}
_MB_SRC = \'\'\'
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256
#define P2A_MAX 1024
__shared__ unsigned short g_p2a[P2A_MAX];
#if NTMAX_ == 4
#define PASS_TOK 64
#define PASS_SHIFT 6
#else
#define PASS_TOK 32
#define PASS_SHIFT 5
#endif

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\\\n\\\\t.reg .b16 hl, hh;\\\\n\\\\t.reg .b32 hb;\\\\n\\\\tmov.b32 {hl, hh}, %2;\\\\n\\\\tmov.b32 hb, {hl, hl};\\\\n\\\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\\\n\\\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\\\n\\\\t.reg .b16 hl, hh;\\\\n\\\\t.reg .b32 hb;\\\\n\\\\tmov.b32 {hl, hh}, %2;\\\\n\\\\tmov.b32 hb, {hh, hh};\\\\n\\\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\\\n\\\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, const int* __restrict__ ls_ptr, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2, const u32* __restrict__ x, u32* __restrict__ perm_x) {
  pdl_launch();  // All route and permutation CTAs trigger unconditionally.
  if (blockIdx.x != 0) {
    const int stride = (gridDim.x - 1) * blockDim.x;
    int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    const int k = i & 31;
    int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
    for (; i < M * 2048; i += stride, old += stride) perm_x[i] = x[old];
    return;
  }
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  const int local_start = *ls_ptr;  // layer: ids are global, the first local id comes from the device
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = (ids[i] - local_start) & 255;  // layer: (ids - ls) mod 256, as slf and the reference
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + PASS_TOK - 1) >> PASS_SHIFT;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = (ids[i] - local_start) & 255;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\\\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\\\n\\\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\\\n\\\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\\\n\\\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\\\n\\\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\\\n\\\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\\\n\\\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\\\n\\\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\\\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 1
#define NSTAGE 2
#define CH 8
#define STAGE_MAX (CH * 4096)
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif
// P2 (gp2p2): an NT1 item\\\'s late claim takes 2 consecutive items (slot value | P2_PAIRBIT) while
// item + P2_LEAD * gridDim.x < total; a same-pass NT1 pair then runs in one cta_pass call (B reuse, warm ring).
#ifndef P2_LEAD
#define P2_LEAD 3
#endif
#define P2_PAIRBIT (1 << 30)

// ---- GP2X CIL (moeblk): the module is compiled with GP2X_CIL 0 (base layout) or 1 (CTA-interleaved weights) ----
#ifndef GP2X_CIL
#define GP2X_CIL 0
#endif
#if GP2X_CIL
#define GP2X_CS (32 * 8)            // uint4 stride between a tile\\\'s consecutive 64-k chunks (8 tiles interleaved)
#define GP2X_SJ (32 + 7 * 256)      // scale step from a run\\\'s first tile\\\'s last group to tile tau + 8\\\'s first group
#define GP2X_TSTEP 8                // a P2 run\\\'s second tile
#define GP2X_WT(t) ((((t) & ~7ull) * 64 + ((t) & 7ull)) * 32)
#if PF_GROUPS
#error gp2x CIL: the static-item L2 prefetch assumes the plain weight layout
#endif
#else
#define GP2X_CS 32
#define GP2X_SJ 32
#define GP2X_TSTEP 1
#define GP2X_WT(t) ((t) * (64 * 32))
#endif
#ifndef GP2X_WARM
#define GP2X_WARM 0
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
#if KS_ALL || NTMAX_ != 4
#error global_permutation_requires_reuse64_ks1_ntcap8
#endif
__device__ __forceinline__ int gperm_col(int c) {
  return (c & ~63) | ((c & 12) << 2) | ((c & 2) << 2) | ((c & 48) >> 3) | (c & 1);
}
extern "C" __global__ void __launch_bounds__(256)
permute_x_kernel(const u32* x, u32* xp, int M) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int k = i & 31;
  const int old = (i & ~31) | ((k & 3) << 3) | ((k & 24) >> 2) | ((k & 4) >> 2);
  xp[i] = x[old];
}
%RS_ASM%


#if GP2X_WARM
__device__ __forceinline__ void gp2x_pf_bulk(const void* p, u32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
// warm (moeblk2): lanes 0..7 of warp 0 prefetch into L2 the first 8 weight chunks (4 KB) and the first scale group (512 B)
// of each of the 8 tiles item cl + qoff starts with (warp tp: tau = gi * 8 + tp, 2 tp in a non-CIL P2 run), NT1 or RS.
// Config written by fused_kernel: s_next[4..6] = total1, total, qoff; s_next[8..15] = W1o, S1o, W2o, S2o.
__device__ __forceinline__ void gp2x_warm_pf(const char* sm, int cl, bool pair, int lane) {
  const int* wc = (const int*)(sm + NSTAGE * STAGE_MAX) + 4;
  const int ni = cl + wc[2];
  if (ni >= wc[1] || lane >= 8) return;
  const bool p1 = ni < wc[0];
  const int it = p1 ? ni : ni - wc[0];
  const int ntiles = p1 ? 512 : 256, ipe = ntiles >> 3;
  const int ps = it / ipe, gi = it - ps * ipe;
  if (ps >= P2A_MAX) return;
  const ActInfo* si = (const ActInfo*)(sm + NSTAGE * STAGE_MAX + 64);
  const int a = g_p2a[ps];
  const bool nt1 = min(PASS_TOK, si[a].cnt - PASS_TOK * (ps - si[a].cp)) <= 8;
  const bool run = pair && nt1 && gi + 1 < ipe;
  const uint4* const* wq = (const uint4* const*)(wc + 4);
  const uint4* W = wq[p1 ? 0 : 2];
  const uint4* S = wq[p1 ? 1 : 3];
  const unsigned long long t0 = (unsigned long long)si[a].e * ntiles + (unsigned long long)gi * 8;
  const unsigned long long tile = t0 + (unsigned long long)((run && !GP2X_CIL) ? 2 * lane : lane);
#if GP2X_CIL
  gp2x_pf_bulk(W + GP2X_WT(t0) + lane * GP2X_CS, 4096u);   // chunk `lane` of the 8 interleaved tiles (4 KB)
#else
  gp2x_pf_bulk(W + GP2X_WT(tile), 4096u);                  // chunks 0..7 of tile `lane` (4 KB)
#endif
  gp2x_pf_bulk(S + tile * (8 * 32), 512u);                  // scale group 0 of tile `lane`
}
#endif
template <int MODE, int NT, int KS>
__device__ __noinline__ int cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
  constexpr bool fk = (NT == 1 && KS == 1);      // full-K B resident for NT1 KS1 items (64 KB = both stages)
  // P2 (gp2p2): tri bit 0 = finalize form. fk only: bit 1 = run: this warp computes tile tau and then tile tau + 1
  // (the CTA\\\'s pair of same-pass items: identical B rows and layout, so B stays resident with no reload, wait or
  // barrier between the tiles; the weight/scale stream continues into tau + 1, so the first tile\\\'s last group refills
  // the ring with tau + 1\\\'s first chunks and scale group); bit 2 = the late claim takes 2 consecutive items.
  // Returns the number of items computed (2 = run).
  const bool p2pair = fk && (tri & 4) != 0;
  bool nxt = fk && (tri & 2) != 0;
  if (fk) {
    if (bl0) {
#pragma unroll 1
      for (int k = 0; k < NGRP; ++k) {
#pragma unroll
        for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
      }
    }
    cp_commit();
  } else {
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  }
  const uint4* wpc = wp + ks * CPW * GP2X_CS;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * GP2X_CS);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  if (fk) { cp_wait<0>(); __syncthreads(); }
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\\\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0, nitem = 1;
#pragma unroll 1
  for (;;) {   // P2: one iteration per tile; a run (fk) iterates twice
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\\\'s next work item: take it from the queue at the start of the last group of this item
    // (P2: in a run only in its second tile: the CTA already owns the run\\\'s second item)
#if GP2X_WARM
    // warm: an NT1 item claims one group early; at its last group warp 0 L2-prefetches the next item\\\'s first ring chunks
    if (qctr != nullptr && !nxt && grp == (fk ? NGRP - 2 : NGRP - 1) && threadIdx.x == 0) claimed = atomicAdd(qctr, p2pair ? 2 : 1);   // result used after the loop
    if (fk && qctr != nullptr && !nxt && grp == NGRP - 1 && threadIdx.x < 32)
      gp2x_warm_pf(sm, __shfl_sync(0xffffffffu, claimed, 0), p2pair, lane);
#else
    if (qctr != nullptr && !nxt && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, p2pair ? 2 : 1);   // result used after the loop
#endif
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    const bool refill = more || nxt;   // P2 warm ring: a run\\\'s first tile streams on into tile tau + 1
    if (refill) sn = ldg_stream(spc + (more ? 32 : GP2X_SJ));   // P2: spc / wpc advance per group (same addresses as before)
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = fk ? (u32)grp * (u32)STAGE_BYTES : (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0 && !fk) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || refill) wr[c % WR] = ldg_stream(wpc + (c + WR) * GP2X_CS);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (refill) sq = sn;
    wpc += 8 * GP2X_CS;   // P2: running stream pointers; after the last group they point at tile tau + 1
    spc += (more ? 32 : GP2X_SJ);
  }
  const bool last = !nxt;   // P2: a run\\\'s first tile ends without any CTA barrier (B stays, read-only)
  if (last) {
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed | (p2pair ? P2_PAIRBIT : 0);     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
  }
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return nitem;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri & 1) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
        }
      }
    }
  }
  if (last) break;
  // P2: the run\\\'s second tile tau + 1 (wpc/spc already point at it): same B; its ring chunks 0-7 and scale
  // group 0 are already in flight
  tau += GP2X_TSTEP;
  nxt = false;
  ++nitem;
  }
  return nitem;
}

// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    const char* __restrict__ bsrc1, bool bl1, int bd1,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT == 2 || NT == 3 || NT == 4 || NT == 5 || NT == 6 || NT == 7 || NT == 8, "RS WGMMA NT2/3/4/5/6/7/8");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\\\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0, bsrc1, bl1, (u32)bd1,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + gperm_col(8 * tau + g)] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const long long r = (long long)(base + ti) * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) ss[(long long)(base + ti) * 256 + tau] = p;
        }
      }
    }
  }
}

template <int MODE, int KS, int NT>
__device__ __forceinline__ int run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 256 ? 2 : 1); ++u) {
    const int us = tid + 256 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)pdl_load_i(row_tok + base + idx) : (long long)(base + idx);
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  int used = 1;   // P2: items computed by this call (2 = a same-pass NT1 run)
  if constexpr (KS == 1 && NT >= 2) {
    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
    used = cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  }
  return used;
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri, int p2f, int& used) {
  const int tg0 = PASS_TOK * p;
  // P2: p2f bit 3 = the CTA already owns the next item (2-item claim): then only an NT1 run (bit 1, KS 1) claims, in
  // its second tile; bit 2 = an NT1 claim may take 2 items. RS items always claim 1 and never run.
  const int p2r = (KS == 1) ? (p2f & 2) : 0;
  int* const qc1 = ((p2f & 8) != 0 && p2r == 0) ? nullptr : qctr;
  int* const qcr = ((p2f & 8) != 0) ? nullptr : qctr;
  const int ptok = min(PASS_TOK, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = NTMAX_ == 4 && KS == 1 ? 8 : ((KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_);
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      used = run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qc1 : nullptr, qslot, tri | p2r | (p2f & 4));
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    } else if (nt == 4) {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    } else if (nt == 5) {
      if constexpr (NTCAP >= 5)
        run_pass<MODE, KS, 5>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    } else if (nt == 6) {
      if constexpr (NTCAP >= 6)
        run_pass<MODE, KS, 6>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    } else if (nt == 7) {
      if constexpr (NTCAP >= 7)
        run_pass<MODE, KS, 7>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 8)
        run_pass<MODE, KS, 8>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qcr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bperm, const char* __restrict__ bcanon,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri, int p2f, int& used) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = 8 / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
  const int a = g_p2a[ps];
  const int p = ps - s_info[a].cp;
  // P2: run (bit 1) iff the CTA owns the next item (p2f bit 3), it is in the same (phase, pass) (gi + 1 < ipe: same
  // expert, tokens and B rows) and the pass is NT1 (<= 8 tokens, KS 1). The pair\\\'s 16 tiles then go 2 per warp:
  // tiles 2 tp and 2 tp + 1, adjacent in memory, so each warp\\\'s weight/scale stream runs on from one to the other.
  const int p2 = p2f | (((p2f & 8) != 0 && KS == 1 && gi + 1 < ipe && min(PASS_TOK, s_info[a].cnt - PASS_TOK * p) <= 8)
                        ? 2 : 0);
  const int tau = gi * TPI + (((p2 & 2) && !GP2X_CIL) ? 2 * tp : tp);
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // NTcap8 makes this one group of 1..8 token tiles in both phases.
  // Only phase1 needs two input tensors; inter rows already match phase2.
  const char* bin = (MODE == 1 && min(PASS_TOK, cnt - PASS_TOK * p) <= 8) ? bcanon : bperm;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + GP2X_WT(tile) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + lane;
  const uint4* wpo = Wo + GP2X_WT(tile) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri, p2, used);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\\\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(256, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, const int* __restrict__ ls_ptr, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff, const char* xp) {
  const int ls_g = *ls_ptr; const int local_start = 0;  // layer: weights and scales are rank-local, ids are global
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs (topk_ids), prepared global scales and immutable weights. No meta/counter/workspace reads here.
  // Rebuild route_kernel\\\'s per-expert table exactly (same counts, order, scans, BF16-rounded scales) in shared memory;
  // scratch in stage 0, which no pass touches before the barrier ending the rebuild. blockDim.x == LC_MAX.
  int* f_cnt = (int*)smem_all; int* f_ac = f_cnt + LC_MAX; int* f_ae = f_ac + LC_MAX;
  float* f_g1 = (float*)(f_ae + LC_MAX); float* f_g2 = f_g1 + LC_MAX; int* f_wsum = (int*)(f_g2 + LC_MAX); int* f_nact = f_wsum + 16;
  const int P = M * 8;
  if (tid < LC_MAX) { f_cnt[tid] = 0; f_ac[tid] = 0; f_ae[tid] = 0;
    if (tid < local_count) { f_g1[tid] = gs1[local_start + tid]; f_g2[tid] = gs2[local_start + tid]; } }
  if (tid == 0) *f_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) { const int e = (ids[i] - ls_g) & 255;
    if ((unsigned)e < (unsigned)local_count) atomicAdd(&f_cnt[e], 1); }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) { const int c = f_cnt[e];
    if (c > 0) { int a = 0; for (int f = 0; f < local_count; ++f) { const int cf = f_cnt[f]; a += (cf > c) || (cf == c && f < e); }
      f_ac[a] = c; f_ae[a] = e; atomicAdd(f_nact, 1); } }
  __syncthreads();
  int n_act;
  { const int c = f_ac[tid], ps = (c + PASS_TOK - 1) >> PASS_SHIFT; int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; } }
    int xr = vr - c, xp = vp - ps;
    if (lane == 31) { f_wsum[warp] = vr; f_wsum[8 + warp] = vp; }
    __syncthreads();
    int offr = 0, offp = 0; for (int w = 0; w < warp; ++w) { offr += f_wsum[w]; offp += f_wsum[8 + w]; }
    xr += offr; xp += offp; n_act = *f_nact;
    if (tid < n_act) { ActInfo ai; ai.e = f_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      ai.sc1 = bf2f(f2bf(f_g1[ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(f_g2[ai.e])) * 256.f; ai.pad0 = 0; ai.pad1 = 0; s_info[tid] = ai;
      if (n_act == LC_MAX && tid == LC_MAX - 1) { ActInfo sent; sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps;
        sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0; s_info[LC_MAX] = sent; }
    } else if (tid == n_act) { ActInfo ai; ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f;
      ai.pad0 = 0; ai.pad1 = 0; s_info[n_act] = ai; } }
  __syncthreads();
  for (int i = tid; i < n_act; i += blockDim.x) { const int c0 = s_info[i].cp, c1 = s_info[i + 1].cp; for (int q = c0; q < c1 && q < P2A_MAX; ++q) g_p2a[q] = (unsigned short)i; }  // 97g: p2a in the FC path
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
#if GP2X_WARM
  if (tid == 0) {   // warm: next-item decode config for cta_pass (s_next[2..3] unused, s_next[4..15] free)
    s_next[4] = total1; s_next[5] = total; s_next[6] = qoff;
    const uint4** wq = (const uint4**)(s_next + 8); wq[0] = W1o; wq[1] = S1o; wq[2] = W2o; wq[3] = S2o;
  }
#endif
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = 8 / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }
    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(PASS_TOK, s_info[lo].cnt - PASS_TOK * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  const int* row_tok = meta + META_POS + M * 8;
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = (ids[blockIdx.x % P] - ls_g) & 255;
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  for (int i = tid; i < n_act; i += blockDim.x) { const int c0 = s_info[i].cp, c1 = s_info[i + 1].cp; for (int q = c0; q < c1 && q < P2A_MAX; ++q) g_p2a[q] = (unsigned short)i; }
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (8 / KS1));
  const int total2 = npass_total * (256 / (8 / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  // P2 (gp2p2): an NT1 item\\\'s claim takes 2 consecutive items while item + P2_LEAD * grid < total (the final waves
  // keep single items). The CTA computes them in order (a same-pass NT1 pair in one cta_pass call) and claims again
  // only in the second, so a CTA still claims only after its current item passed its wait. Deadlock freedom holds as
  // above: a pending item is always current + 1, so the smallest unfinished phase-1 item is always being computed and
  // a phase-1 item never waits; a pair whose first item is phase 2 has a phase-2 second item.
  int par = 1;   // bit 0: claim slot; bit 1 (P2): the CTA also owns item + 1 (2-item claim) and has not started it
  while (item < total) {
    int a = -1, used = 1;
    const int p2f = (item + P2_LEAD * (int)gridDim.x < total ? 4 : 0) | ((par & 2) << 2);
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, xp, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + (par & 1), tri, p2f, used);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + (par & 1), tri, p2f, used);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, used * (8 / KS1));   // all of the CTA\\\'s stores to inter[] precede this
    if ((par & 2) && used == 1) {
      // P2: the pair\\\'s second item did not run with the first (other pass, or RS): take it; no claim was made, so the
      // pair\\\'s slot (the other one) still holds the pair
      item = (s_next[(par & 1) ^ 1] & (P2_PAIRBIT - 1)) + 1 + (FC_ON ? qoff : 0);
      par &= 1;
    } else {
      const int v = s_next[par & 1];
      item = (v & (P2_PAIRBIT - 1)) + (FC_ON ? qoff : 0);
      par = ((par & 1) ^ 1) | ((v >> 30) << 1);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M) {
  const int t = blockIdx.x / 2;
  const int col_slice = blockIdx.x % 2;
  const int tid = threadIdx.x;
  const int col = (col_slice * 256 + tid) * 8;
  const int* pos = meta + META_POS;
  float wv[8];
  {
    const uint4* wp = (const uint4*)(nw + col);
    const uint4 a = pdl_load_u4(wp), b = make_uint4(0,0,0,0);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END


  // Every tensor produced by fused_kernel is first read after the PDL wait.
  // Issue the BF16 output reads while the independent norm partials reduce.
  uint4 py[8][2];
  unsigned int live = 0;
  const uint4 p0 = pdl_load_u4((const uint4*)(pos + t * 8));
  const uint4 p1 = pdl_load_u4((const uint4*)(pos + t * 8 + 4));
  const int rows[8] = {(int)p0.x,(int)p0.y,(int)p0.z,(int)p0.w,
                       (int)p1.x,(int)p1.y,(int)p1.z,(int)p1.w};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int row = rows[s];
    uint4 a = make_uint4(0,0,0,0), b = a;
    if (row >= 0) {
      live |= 1u << s;
      const uint4* yp = (const uint4*)(y + (long long)row * 4096 + col);
      a = pdl_load_u4(yp);
    }
    py[s][0] = a; py[s][1] = b;
  }
  __shared__ float partial_inv[8];
  const int nslot = tid >> 5, nlane = tid & 31;
  const int nrow = pdl_load_i(pos + t * 8 + nslot);
  float nsum = 0.f;
  if (nrow >= 0) {
    const float* np = ss + (long long)nrow * 256 + nlane;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) nsum += pdl_load_f(np + ni * 32);
#pragma unroll
    for (int nd = 16; nd; nd >>= 1) nsum += __shfl_xor_sync(0xffffffffu, nsum, nd);
  }
  if (nlane == 0) partial_inv[nslot] = rsqrtf(__fadd_rn(__fmul_rn(nsum, 1.f / 4096.f), 1e-8f));
  __syncthreads();
  // This module is dispatched only for M >= 65. Same large-M FP32 arithmetic.
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if ((live >> s) & 1u) {
      const float inv = partial_inv[s], sw = slot_w[s];
      const uint4 a = py[s][0], b = py[s][1];
      const u32 yr[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
        acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 4; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + col);
  dst[0] = o[0];
}

\'\'\'
_MX_ROUTE_SMEM = 98304
_MX_SMEM_CTA = 73824
_MX_SMS = {}

def _standalone_gp2_fn_0(fn, grid, block, smem, stream_ptr, args, pdl=False):
    vals, types = ([], [])
    for a in args:
        if isinstance(a, np.integer):
            vals.append(int(a))
            types.append(ctypes.c_int)
        else:
            vals.append(int(a))
            types.append(ctypes.c_void_p)
    if pdl:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (grid, 1, 1)
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = (block, 1, 1)
        cfg.sharedMemBytes = smem
        cfg.hStream = cu.CUstream(stream_ptr)
        attr = cu.CUlaunchAttribute()
        attr.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        attr.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [attr]
        cfg.numAttrs = 1
        err, = cu.cuLaunchKernelEx(cfg, cu.CUfunction(fn.ptr), (tuple(vals), tuple(types)), 0)
    else:
        err, = cu.cuLaunchKernel(cu.CUfunction(fn.ptr), grid, 1, 1, block, 1, 1, smem, cu.CUstream(stream_ptr), (tuple(vals), tuple(types)), 0)
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f\'CUDA kernel launch failed: {err}\')

_standalone_gp2_fn_0.__name__ = \'_mx_launch\'

def _standalone_gp2_fn_1(w, sf, kind, lut, canonical=False):
    """w uint8 [E, R, K/2], sf uint8 view of e4m3 [E, R, K/16].
    Words: int32 [E,T,64,32,4]. Original scales: uint8 [E,T,8,32,16];
    canonical scales: uint8 [E,T,32,8,16]. Both use 4096 scale bytes/tile."""
    E, R, K2 = w.shape
    K = K2 * 2
    dev = w.device
    codes = _gp2_unpack_codes(w).view(E, R, K // 16, 16)
    mag = sf & 127
    neg = sf >> 7 != 0
    codes = torch.where((mag == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
    codes = codes ^ neg.unsqueeze(-1).to(torch.uint8) * 8
    codes = codes.view(E, R, K)
    smap = lut[mag.long()]
    if kind == \'w13\':
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 8 + torch.arange(8, device=dev)[None, :]
        rowA = tau
        rowB = tau + R // 2
    else:
        T = R // 16
        tau = torch.arange(T, device=dev)[:, None] * 16 + torch.arange(8, device=dev)[None, :]
        rowA = tau
        rowB = tau + 8
    if canonical:
        CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2).permute(0, 1, 2, 3, 6, 4, 5, 7)
        CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 2, 4, 2).permute(0, 1, 2, 3, 6, 4, 5, 7)
    else:
        CA = codes[:, rowA.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
        CB = codes[:, rowB.reshape(-1)].view(E, T, 8, 64, 4, 4, 2, 2)
    word = torch.zeros((E, T, 8, 64, 4, 4), dtype=torch.int32, device=dev)
    for p in range(4):
        src = CA if p % 2 == 0 else CB
        hi = p // 2
        for h in range(2):
            c = src[..., hi, h].to(torch.int32)
            for b, pos in zip((3, 2, 1, 0), _GP2_POS[p][h]):
                word |= (c >> b & 1) << pos
    out_w = word.permute(0, 1, 3, 2, 4, 5).contiguous()
    SA = smap[:, rowA.reshape(-1)].view(E, T, 8, 64, 4)
    SBb = smap[:, rowB.reshape(-1)].view(E, T, 8, 64, 4)
    if canonical:
        sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 32, 2, 4, 2)
        out_s = sc.permute(0, 1, 3, 2, 4, 5, 6).contiguous()
        return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 32, 8, 16))
    sc = torch.stack((SA, SBb), dim=-1).view(E, T, 8, 8, 8, 4, 2)
    out_s = sc.permute(0, 1, 3, 2, 5, 4, 6).contiguous()
    return (out_w.view(E, T, 64, 32, 4), out_s.view(E, T, 8, 32, 16))

_standalone_gp2_fn_1.__name__ = \'_gp2_repack\'

def _standalone_gp2_fn_2(device):
    lut = np.zeros(128, dtype=np.uint8)
    for b in range(128):
        if b >= 8:
            lut[b] = b + 16
        elif b == 0:
            lut[b] = 0
        else:
            v = float(b) * 2.0 ** 109
            f = struct.unpack(\'<I\', struct.pack(\'<f\', v))[0] >> 16
            d = f - 30208
            assert d >= 0 and d % 16 == 0 and (d // 16 < 256), (b, f)
            lut[b] = d // 16
    return torch.from_numpy(lut).to(device)

_standalone_gp2_fn_2.__name__ = \'_gp2_scale_lut\'

def _standalone_gp2_fn_3(w):
    lo = w & 15
    hi = w >> 4
    return torch.stack((lo, hi), dim=-1).flatten(-2)

_standalone_gp2_fn_3.__name__ = \'_gp2_unpack_codes\'

def _standalone_gp2_fn_4(st):
    gx = st.get(\'_mbcil\')
    if gx is None:
        gx = {}
        for name in (\'w13\', \'w2\'):
            w = st[\'_gp2\'][name + \'_w\']
            E, T = (int(w.shape[0]), int(w.shape[1]))
            assert tuple(w.shape[2:]) == (64, 32, 4) and T % 8 == 0 and w.is_contiguous(), tuple(w.shape)
            gx[name] = w.view(E, T // 8, 8, 64, 32, 4).permute(0, 1, 3, 2, 4, 5).contiguous()
        st[\'_mbcil\'] = gx
    return gx

_standalone_gp2_fn_4.__name__ = \'_mb_cil_weights\'

def _standalone_gp2_fn_5(key):
    try:
        return _cupy_compiler.compile_using_nvrtc(_mb_source(key), options=_MB_OPTS)[0]
    except Exception as e:
        log = getattr(e, \'get_message\', None)
        raise RuntimeError(\'moeblk2 NVRTC %s: %s\' % (key, (log() if callable(log) else repr(e))[-1500:]))

_standalone_gp2_fn_5.__name__ = \'_mb_compile\'

def _standalone_gp2_fn_6(key, mod, st, didx, sp, M, x, xp, tw, meta, ss, ls, ids, inter, y, out, cnt=None):
    """fused_kernel + combine_kernel of module `mod` (cil: the interleaved weights; cnt: the GLU counter argument; dsc:
    combine discards the dead inter / y rows and x / xp after its reads)."""
    sub = st[\'_gp2\']
    if key[0]:
        gx = _mb_cil_weights(st)
        w13, w2 = (gx[\'w13\'], gx[\'w2\'])
    else:
        w13, w2 = (sub[\'w13_w\'], sub[\'w2_w\'])
    i32 = np.int32
    grid = _MX_SMS[didx] * 2
    qoff = grid if mod.occ * _MX_SMS[didx] >= grid else 0
    g = () if cnt is None else (cnt.data_ptr(),)
    d = (inter.data_ptr(), x.data_ptr(), xp.data_ptr()) if key[4] else ()
    _mx_launch(mod.get_function(\'fused_kernel\'), grid, 256, mod.smem, sp, (w13.data_ptr(), sub[\'w13_s\'].data_ptr(), x.data_ptr(), inter.data_ptr(), w2.data_ptr(), sub[\'w2_s\'].data_ptr(), y.data_ptr(), st[\'nw\'].data_ptr(), ss.data_ptr(), meta.data_ptr(), ls.data_ptr(), i32(M), ids.data_ptr(), i32(32), w13.data_ptr(), sub[\'w13_s\'].data_ptr(), w2.data_ptr(), sub[\'w2_s\'].data_ptr(), st[\'w13_gs\'].data_ptr(), st[\'w2_gs\'].data_ptr(), i32(qoff), xp.data_ptr()) + g, pdl=st[\'_mx\'][\'pdl\'])
    _mx_launch(mod.get_function(\'combine_kernel\'), M, 256, 0, sp, (y.data_ptr(), ss.data_ptr(), meta.data_ptr(), tw.data_ptr(), st[\'nw\'].data_ptr(), out.data_ptr(), i32(M)) + g + d, pdl=st[\'_mx\'][\'pdl\'])
    if _MB_DBG[0] is not None:
        _MB_DBG[0].append((key, inter, y))
    return out

_standalone_gp2_fn_6.__name__ = \'_mb_fc\'

def _standalone_gp2_fn_7(x, tw, meta, ss, st, key):
    """The GP2P2 _moe_gemms launch sequence (route_kernel, fused, combine) with module `key` (glu 0)."""
    M = x.shape[0]
    sub = st[\'_gp2\']
    ids, ls, routed_M = sub[\'cur\']
    sub[\'cur\'] = None
    assert routed_M == M
    dev = x.device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    mod = _mb_module(didx, key)
    P = M * 8
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    xp = torch.empty_like(x)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty_like(x)
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    _mx_launch(mod.get_function(\'route_kernel\'), min(64, _MX_SMS[didx]), 1024, 4 * P, sp, (ids.data_ptr(), i32(M), ls.data_ptr(), i32(32), meta.data_ptr(), ss.data_ptr(), st[\'w13_gs\'].data_ptr(), st[\'w2_gs\'].data_ptr(), x.data_ptr(), xp.data_ptr()))
    return _mb_fc(key, mod, st, didx, sp, M, x, xp, tw, meta, ss, ls, ids, inter, y, out)

_standalone_gp2_fn_7.__name__ = \'_mb_gemms\'

def _standalone_gp2_fn_8(didx, key):
    m = _MB_MODS.get((didx,) + key)
    if m is None:
        print(\'MOEBLK2 late build %s\' % (key,), flush=True)
        m = _MB_MODS[(didx,) + key] = _MBMod(_mb_compile(key), didx, key)
    return m

_standalone_gp2_fn_8.__name__ = \'_mb_module\'

def _standalone_gp2_fn_9(ssm=False, snt=5, soff=0, scg=False):
    """GP2\'s RS loop generator = rs2\'s _rs2_rs_asm without its x option (every option off: _gp2_rs_asm() byte for byte,
    asserted below). ssm (NT >= snt): each group\'s scales come from this thread\'s shared slot (byte soff + 8/16 tid of the
    dynamic smem) instead of a global load at the group start; its 8/16 B for group g + 1 are cp.async\'d in their own
    commit group after chunk 0\'s decode (the slot\'s old value is consumed by then) and read back (ld.shared) after group
    g + 1\'s cp.async.wait_group. scg (4-chunk groups with ssm): the slot holds a lane\'s 16 B scale pair (groups 2k,
    2k + 1), copied with cp.async.cg (L2 only) after chunk 0 of each odd group; ld.shared reads half grp & 1."""
    result = []
    for nt in (2, 3, 4, 5, 6, 7, 8):
        ch = 4 if nt >= 5 else 8
        ng = 64 // ch
        nr = 4 * nt
        sb = ch * nt * 1024
        S = bool(ssm) and nt >= snt
        CG = S and scg and (ch == 4)
        sbytes = 16 if ch == 8 or CG else 8
        names = (\'wp\', \'sp\', \'bs\', \'bl\', \'bd\', \'sm\', \'qc\', \'qs\', \'tid\') + ((\'bs1\', \'bl1\', \'bd1\') if nt >= 5 else ())
        inp = {name: f\'%{nr + i}\' for i, name in enumerate(names)}
        slot = [f\'mad.lo.u32 dst, {inp[\'tid\']}, {sbytes}, {inp[\'sm\']};\', f\'add.u32 dst, dst, {soff};\']
        p = [\'{\', \'.reg .pred accumulate, copy, copy1, more, claim;\', f\'.reg .b32 wr<{4 * ch}>, aa<16>, bb<16>, sf<4>;\', \'.reg .b32 sgp, sf_late, rr0, rr1, rr2, rr3, tmp;\', \'.reg .b32 grp, cur, dst, off, got;\', \'.reg .b64 dbase;\', \'.reg .b64 wp_, sp_, bp_, bp1_, ptr_, desc;\', \'setp.ne.u32 accumulate, 1, 0;\', f\'mov.u64 wp_, {inp[\'wp\']};\', f\'mov.u64 sp_, {inp[\'sp\']};\', f\'mov.u64 bp_, {inp[\'bs\']};\', \'mov.u32 grp, 0;\', \'mov.u32 got, 0;\', f\'setp.ne.u32 copy, {inp[\'bl\']}, 0;\']
        if nt >= 5:
            p += [f\'mov.u64 bp1_, {inp[\'bs1\']};\', f\'setp.ne.u32 copy1, {inp[\'bl1\']}, 0;\']
        if ch == 8 and (not S):
            p += [\'ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];\']
        for h in range(ch):
            p += [f\'add.u32 dst, {inp[\'sm\']}, {h * nt * 1024};\', f\'add.u32 dst, dst, {inp[\'bd\']};\', f\'add.u64 ptr_, bp_, {h * 128};\', \'@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;\']
            if nt >= 5:
                p += [f\'add.u32 dst, {inp[\'sm\']}, {h * nt * 1024};\', f\'add.u32 dst, dst, {inp[\'bd1\']};\', f\'add.u64 ptr_, bp1_, {h * 128};\', \'@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;\']
        if S:
            p += slot + [f\'cp.async.{(\'cg\' if CG else \'ca\')}.shared.global [dst], [sp_], {sbytes};\']
        p += [\'cp.async.commit_group;\']
        for c in range(ch):
            regs = \',\'.join((f\'wr{4 * c + i}\' for i in range(4)))
            p += [f\'add.u64 ptr_, wp_, {c * 512};\', f\'ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];\']

        def sgp_of(c):
            return [f\'prmt.b32 sgp, sf{c // 2}, 0, {(\'0x4140\' if c % 2 == 0 else \'0x4342\')};\', \'mad.lo.u32 sgp, sgp, 16, 0x76007600;\']

        def decode(c, sg):
            bank, out = (\'aa\' if c % 2 == 0 else \'bb\', [])
            for s in range(4):
                w = f\'wr{4 * c + s}\'
                out += [f\'and.b32 rr0, {w}, 0x81c081c0;\', f\'shf.l.wrap.b32 rr1, {w}, {w}, 10;\', \'shl.b32 rr2, rr1, 3;\', \'and.b32 rr1, rr1, 0x81c081c0;\', \'mov.b32 rr2, rr2;\', \'and.b32 rr2, rr2, 0x81c081c0;\', f\'and.b32 rr3, {w}, 0x001b001b;\', \'mul.lo.u32 rr3, rr3, 0x4108;\', \'and.b32 rr3, rr3, 0x81c081c0;\', \'{ .reg .b16 lo, hi; .reg .b32 sl, sh;\', f\'mov.b32 {{lo,hi}}, {sg};\', \'mov.b32 sl, {lo,lo};\', \'mov.b32 sh, {hi,hi};\', f\'mul.rn.bf16x2 {bank}{4 * s}, rr0, sl;\', f\'mul.rn.bf16x2 {bank}{4 * s + 1}, rr1, sh;\', f\'mul.rn.bf16x2 {bank}{4 * s + 2}, rr2, sl;\', f\'mul.rn.bf16x2 {bank}{4 * s + 3}, rr3, sh;\', \'}\']
            return out

        def mmas(c):
            bank, outs, q = (\'aa\' if c % 2 == 0 else \'bb\', \',\'.join((f\'%{i}\' for i in range(nr))), [])
            for s in range(4):
                ars = \',\'.join((f\'{bank}{4 * s + i}\' for i in range(4)))
                q += [f\'add.s64 desc, dbase, {c * nt * 1024 + s * 32 >> 4};\', f\'wgmma.mma_async.sync.aligned.m64n{8 * nt}k16.f32.bf16.bf16 {{{outs}}}, {{{ars}}}, desc, accumulate, 1, 1, 0;\']
            return q + [\'wgmma.commit_group.sync.aligned;\', \'wgmma.wait_group.sync.aligned 1;\']

        def wnext(c):
            regs = \',\'.join((f\'wr{4 * c + i}\' for i in range(4)))
            return [f\'add.u64 ptr_, wp_, {(ch + c) * 512};\', f\'@more ld.global.nc.L1::no_allocate.v4.u32 {{{regs}}}, [ptr_];\']

        def snext():
            if CG:
                return [\'shr.u32 tmp, grp, 1;\', \'add.u32 tmp, tmp, 1;\', \'mul.wide.u32 ptr_, tmp, 512;\', \'add.u64 ptr_, sp_, ptr_;\'] + slot + [\'and.b32 tmp, grp, 1;\', \'setp.ne.and.u32 claim, tmp, 0, more;\', \'@claim cp.async.cg.shared.global [dst], [ptr_], 16;\', \'cp.async.commit_group;\']
            q = [\'add.u64 ptr_, sp_, 512;\'] if ch == 8 else [\'add.u32 tmp, grp, 1;\', \'shr.u32 tmp, tmp, 1;\', \'mul.wide.u32 ptr_, tmp, 512;\', \'add.u64 ptr_, sp_, ptr_;\', \'add.u32 tmp, grp, 1;\', \'and.b32 tmp, tmp, 1;\', \'shl.b32 tmp, tmp, 3;\', \'cvt.u64.u32 desc, tmp;\', \'add.u64 ptr_, ptr_, desc;\']
            return q + slot + [f\'@more cp.async.ca.shared.global [dst], [ptr_], {sbytes};\', \'cp.async.commit_group;\']

        def scale_dec(c):
            if S:
                return sgp_of(c) + decode(c, \'sgp\')
            q = []
            if c == 0 and ch != 8:
                q += [\'shr.u32 tmp, grp, 1;\', \'mul.wide.u32 ptr_, tmp, 512;\', \'add.u64 ptr_, sp_, ptr_;\', \'and.b32 tmp, grp, 1;\', \'shl.b32 tmp, tmp, 3;\', \'cvt.u64.u32 desc, tmp;\', \'add.u64 ptr_, ptr_, desc;\', \'ld.global.nc.L1::no_allocate.v2.u32 {sf0,sf1}, [ptr_];\']
            if not (ch == 8 and c == 7):
                q += sgp_of(c)
            if ch == 8 and c == 6:
                q += [\'prmt.b32 sf_late, sf3, 0, 0x4342;\', \'mad.lo.u32 sf_late, sf_late, 16, 0x76007600;\', \'add.u64 sp_, sp_, 512;\', \'@more ld.global.nc.L1::no_allocate.v4.u32 {sf0,sf1,sf2,sf3}, [sp_];\']
            return q + decode(c, \'sf_late\' if ch == 8 and c == 7 else \'sgp\')

        def bcopies():
            q = [\'xor.b32 off, grp, 1;\', \'and.b32 off, off, 1;\', f\'mul.lo.u32 off, off, {sb};\', f\'add.u32 off, {inp[\'sm\']}, off;\', f\'add.u32 off, off, {inp[\'bd\']};\', \'and.pred copy, copy, more;\'] + ([\'and.pred copy1, copy1, more;\'] if nt >= 5 else [])
            for h in range(ch):
                q += [f\'add.u32 dst, off, {h * nt * 1024};\', f\'add.u64 ptr_, bp_, {ch * 128 + h * 128};\', \'@copy cp.async.%CP%.shared.global [dst], [ptr_], 16;\']
                if nt >= 5:
                    q += [\'xor.b32 dst, grp, 1;\', \'and.b32 dst, dst, 1;\', f\'mul.lo.u32 dst, dst, {sb};\', f\'add.u32 dst, {inp[\'sm\']}, dst;\', f\'add.u32 dst, dst, {inp[\'bd1\']};\', f\'add.u32 dst, dst, {h * nt * 1024};\', f\'add.u64 ptr_, bp1_, {ch * 128 + h * 128};\', \'@copy1 cp.async.%CP%.shared.global [dst], [ptr_], 16;\']
            return q + [\'cp.async.commit_group;\']

        def ldhalf():
            if not CG:
                return [\'ld.shared.v2.u32 {sf0,sf1}, [dst];\']
            return [\'and.b32 tmp, grp, 1;\', \'mad.lo.u32 dst, tmp, 8, dst;\', \'ld.shared.v2.u32 {sf0,sf1}, [dst];\']
        head = [\'RS_GROUP:\', f\'setp.lt.u32 more, grp, {ng - 1};\', f\'setp.eq.u32 claim, grp, {ng - 1};\', f\'setp.eq.and.u32 claim, {inp[\'tid\']}, 0, claim;\', f\'setp.ne.and.u64 claim, {inp[\'qc\']}, 0, claim;\', f\'@claim atom.global.add.u32 got, [{inp[\'qc\']}], 1;\', \'and.b32 off, grp, 1;\', f\'mul.lo.u32 off, off, {sb};\', f\'add.u32 cur, {inp[\'sm\']}, off;\', \'shr.u32 dst, cur, 4;\', \'cvt.u64.u32 dbase, dst;\', \'or.b64 dbase, dbase, 0x4000004000010000;\']
        p += head + [\'cp.async.wait_group 0;\'] + (slot + ([\'ld.shared.v4.u32 {sf0,sf1,sf2,sf3}, [dst];\'] if ch == 8 else ldhalf()) if S else [])
        p += [\'bar.sync 0;\', \'fence.proxy.async.shared::cta;\'] + bcopies()
        for c in range(ch):
            p += scale_dec(c) + (snext() if S and c == 0 else []) + wnext(c) + [\'wgmma.fence.sync.aligned;\'] + mmas(c)
        p += [\'wgmma.wait_group.sync.aligned 0;\'] + ([\'add.u64 sp_, sp_, 512;\'] if S and ch == 8 else [])
        p += [f\'add.u64 wp_, wp_, {ch * 512};\', f\'add.u64 bp_, bp_, {ch * 128};\', \'add.u32 grp, grp, 1;\', *([f\'add.u64 bp1_, bp1_, {ch * 128};\'] if nt >= 5 else []), \'@more bra RS_GROUP;\', f\'setp.ne.u64 claim, {inp[\'qc\']}, 0;\', f\'setp.eq.and.u32 claim, {inp[\'tid\']}, 0, claim;\', f\'@claim st.shared.u32 [{inp[\'qs\']}], got;\', \'}\']
        body = \'\\n\'.join((\'      "\' + line + \'\\\\n"\' for line in p))
        outputs = \', \'.join((f\'"+&f"(acc[{i}])\' for i in range(nr)))
        inputs = \'"l"(wp), "l"(sp), "l"(bs), "r"((u32)bl), "r"(bd), "r"(sm), "l"(qc), "r"(qs), "r"((u32)threadIdx.x)\'
        if nt >= 5:
            inputs += \', "l"(bs1), "r"((u32)bl1), "r"(bd1)\'
        extra_args = \', const char* bs1, bool bl1, u32 bd1\' if nt >= 5 else \'\'
        for mode, policy in ((1, \'ca\'), (2, \'cg\')):
            result.append(f\'\\n__device__ __forceinline__ void rs_loop_{mode}_{nt}(float* acc,\\n    const uint4* wp, const uint4* sp, const char* bs, bool bl, u32 bd,\\n    u32 sm, int* qc, u32 qs{extra_args}) {{\\n  asm volatile(\\n{body.replace(\'%CP%\', policy)}\\n    : {outputs}\\n    : {inputs}\\n    : "memory");\\n}}\\n\')
    result.append(_MB_RS_DISPATCH)
    return \'\\n\'.join(result)

_standalone_gp2_fn_9.__name__ = \'_mb_rs_asm\'

def _standalone_gp2_fn_10(s):
    s, n1 = _mb_re.subn(\'add\\\\.u64 ptr_, wp_, (\\\\d+);\', lambda m: \'add.u64 ptr_, wp_, %d;\' % (8 * int(m.group(1))), s)
    s, n2 = _mb_re.subn(\'add\\\\.u64 wp_, wp_, (\\\\d+);\', lambda m: \'add.u64 wp_, wp_, %d;\' % (8 * int(m.group(1))), s)
    if (n1, n2) != (160, 14):
        raise RuntimeError(\'moeblk CIL RS asm anchors %d/160 %d/14\' % (n1, n2))
    return s

_standalone_gp2_fn_10.__name__ = \'_mb_rs_cil\'

def _standalone_gp2_fn_11(fn, grid, block, smem, stream_ptr, args, pdl=False):
    if _C3_GP2_ACTIVE and int(fn.ptr) in _C3_GP2_PTRS:
        grid *= 2
    return _c3_gp2_launch_base(fn, grid, block, smem, stream_ptr, args, pdl=pdl)

_standalone_gp2_fn_11.__name__ = \'_mx_launch\'

def _standalone_gp2_fn_12(didx):
    major, _ = torch.cuda.get_device_capability(didx)
    required = (\'CUlaunchConfig\', \'CUlaunchAttribute\', \'CUlaunchAttributeID\', \'cuLaunchKernelEx\')
    if major < 9 or not all((hasattr(cu, name) for name in required)):
        return False
    if not hasattr(cu.CUlaunchAttributeID, \'CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION\'):
        return False
    err, version = cu.cuDriverGetVersion()
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f\'cuDriverGetVersion failed: {err}\')
    return version >= 12030

_standalone_gp2_fn_12.__name__ = \'_mx_pdl_capable\'

class _standalone_gp2_class_0:
    """A GP2P2 variant module from a cubin (as _MxMod) with its own fused_kernel dynamic smem (s5: + 4 KB of scale slots)."""

    def __init__(self, cubin, didx, key):
        self.key = key
        self.smem = _MX_SMEM_CTA + (4096 if key[1] else 0)
        with cupy.cuda.Device(didx):
            self.module = _cupy_function.Module()
            self.module.load(cubin)
            self.fns = {}
            for n in (\'route_kernel\', \'fused_kernel\', \'combine_kernel\') + ((\'glu_kernel\',) if key[2] else ()):
                f = self.module.get_function(n)
                sm_ = self.smem if n == \'fused_kernel\' else _MX_ROUTE_SMEM if n == \'route_kernel\' else 0
                if sm_:
                    err, = cu.cuFuncSetAttribute(cu.CUfunction(f.ptr), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, sm_)
                    if err != cu.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f\'moeblk2 cuFuncSetAttribute failed: {err}\')
                self.fns[n] = f
            fk = cu.CUfunction(self.fns[\'fused_kernel\'].ptr)
            err, nb = cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(fk, 256, self.smem)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f\'moeblk2 occupancy query failed: {err}\')
            self.occ = int(nb)
            self.regs = int(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, fk)[1])
            self.lmem = int(cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fk)[1])
        self.glu = self.fns.get(\'glu_kernel\')
        _C3_GP2_PTRS.add(int(self.fns[\'combine_kernel\'].ptr))

    def get_function(self, name):
        return self.fns[name]

_c3_gp2_launch_base = _standalone_gp2_fn_0
_gp2_repack = _standalone_gp2_fn_1
_gp2_scale_lut = _standalone_gp2_fn_2
_gp2_unpack_codes = _standalone_gp2_fn_3
_mb_cil_weights = _standalone_gp2_fn_4
_mb_compile = _standalone_gp2_fn_5
_mb_fc = _standalone_gp2_fn_6
_mb_gemms = _standalone_gp2_fn_7
_mb_module = _standalone_gp2_fn_8
_mb_rs_asm = _standalone_gp2_fn_9
_mb_rs_cil = _standalone_gp2_fn_10
_mx_launch = _standalone_gp2_fn_11
_mx_pdl_capable = _standalone_gp2_fn_12
_MBMod = _standalone_gp2_class_0

def _mb_source(key):
    if tuple(key) != (1,1,0,0,0):
        raise RuntimeError("This standalone namespace supports its original pinned GP2 key only")
    return _MB_PREFIX + \'#define GP2X_CIL 1\\n#define GP2X_WARM 0\\n\' + _MB_SRC.replace(\'%RS_ASM%\', _mb_rs(1,1))

def _mb_rs(cil,s):
    if (int(cil),int(s)) != (1,1):
        raise RuntimeError("Original pinned GP2 RS configuration required")
    r = _MB_RS.get((1,1))
    if r is None:
        r = _mb_rs_cil(_mb_rs_asm(soff=_MX_SMEM_CTA, **_MB_SOPTS[1]))
        _MB_RS[(1,1)] = r
    return r

_MB_RS = {}

'''


def _gp2d_ns():
    ns = _GP2D.get('ns')
    if ns is None:
        import lzma as _gl, base64 as _gb
        src = _GP2D_PAYLOAD
        # The decoder's Triton kernels are not on the GP2 path and Triton refuses @jit outside a real file: the private
        # copy defines them as plain (never called) functions.
        # Original outer-only decorator rewrite applied before expansion.
        ns = {'__name__': 'okc_gp2d_decoder', '__builtins__': __builtins__, '_gp2d_nojit': lambda f: f}
        exec(compile(src, '<gp2d-decoder>', 'exec'), ns)
        _GP2D['ns'] = ns
    return ns


def _gp2d_data(M, seed, dev):
    """A board-style ep8 input (top-8 of 256 by random scores plus a heavy-tailed per-expert popularity, ids rotated so
    experts 0-31 get the most pairs), for the prepare-time self-check only."""
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((M, 4096), generator=g, device=dev).to(torch.bfloat16)
    sc = torch.rand((M, 256), generator=g, device=dev)
    z = torch.randn((256,), generator=g, device=dev)
    u = torch.rand((256,), generator=g, device=dev).clamp(min=1e-12)
    sc = sc + 0.03 * z / (-u.log()).sqrt()
    r = sc.topk(8, dim=-1)
    ids = r.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {'hidden_states': x, 'topk_ids': ids.to(torch.int32).contiguous(),
            'topk_weights': (r.values / r.values.sum(-1, keepdim=True)).float().contiguous(),
            'config': {'bs': M, 'd_hidden': 4096, 'd_expert': 4096, 'n_experts': 256, 'local_start': 0,
                       'local_count': 32, 'top_k': 8, 'sharding': 'ep8'}}


def _gp2d_run(data, sd):
    ns = _GP2D['ns']
    x = data['hidden_states']
    M = x.shape[0]
    P = M * 8
    meta = torch.empty(8 + 257 * 8 + 264 + 2 * P, dtype=torch.int32, device=x.device)
    ss = torch.empty((P, 256), dtype=torch.float32, device=x.device)
    sd['_gp2']['cur'] = (data['topk_ids'], sd['_ls'], M)
    return ns['_mb_gemms'](x, data['topk_weights'], meta, ss, sd, _GP2D_KEY)


def _gp2d_ok(data, sd):
    if sd is None or not _GP2D_ON[0]:
        return False
    cfg = data.get('config', {})
    x, ids, tw = data.get('hidden_states'), data.get('topk_ids'), data.get('topk_weights')
    if x is None or ids is None or tw is None:
        return False
    M = x.shape[0]
    return (_GP2D_LO <= M <= _GP2D_HI and int(cfg.get('local_start', -1)) == 0 and int(cfg.get('local_count', -1)) == 32
            and int(cfg.get('top_k', 8)) == 8 and x.dtype == torch.bfloat16 and x.is_contiguous() and tuple(x.shape[1:]) == (4096,)
            and ids.dtype == torch.int32 and ids.is_contiguous() and tuple(ids.shape) == (M, 8)
            and tw.dtype == torch.float32 and tw.is_contiguous() and tuple(tw.shape) == (M, 8) and x.device == sd['_ls'].device)


_gp2d_prev_prepare = prepare


def prepare(weights):
    st = _gp2d_prev_prepare(weights)
    if not isinstance(st, dict):
        return st
    st['_gp2d'] = None
    if not _GP2D_ON[0]:
        return st
    t0 = _gp2d_time.time()
    try:
        dev = weights['w13'].device
        didx = dev.index if dev.index is not None else torch.cuda.current_device()
        ns = _gp2d_ns()
        ns['_MX_SMS'][didx] = torch.cuda.get_device_properties(dev).multi_processor_count
        E = 32
        sd = {}
        one = torch.ones((), dtype=torch.bfloat16, device=dev)
        sd['nw'] = (weights['post_norm_w'].to(torch.bfloat16) + one).contiguous()
        sd['w13_gs'] = weights['w13_gs'][:E].float().contiguous()
        sd['w2_gs'] = weights['w2_gs'][:E].float().contiguous()
        sd['_mx'] = {'pdl': ns['_mx_pdl_capable'](didx), 'cur': None}
        lut = ns['_gp2_scale_lut'](dev)
        sub = {'cur': None}
        for name in ('w13', 'w2'):
            ww, ss_ = [], []
            for e0 in range(0, E, 8):
                a, b = ns['_gp2_repack'](weights[name][e0:e0 + 8], weights[name + '_sf'][e0:e0 + 8].view(torch.uint8), name, lut,
                                         canonical=False)
                ww.append(a)
                ss_.append(b)
            sub[name + '_w'] = torch.cat(ww).contiguous()
            sub[name + '_s'] = torch.cat(ss_).contiguous()
            del ww, ss_
        sd['_gp2'] = sub
        sd['_gp2_fc'] = sd['_gp2_p2'] = True
        sd['_ls'] = torch.zeros(1, dtype=torch.int32, device=dev)
        mod = ns['_mb_module'](didx, _GP2D_KEY)
        ns['_mb_cil_weights'](sd)
        torch.cuda.synchronize(dev)
        if mod.occ < 2 or mod.lmem != 0:
            raise RuntimeError('GP2D module occ %d lmem %d' % (mod.occ, mod.lmem))
        worst = 0.0
        for M, seed in ((128, 9101), (256, 9102), (200, 9103), (3072, 9104)):
            d = _gp2d_data(M, seed, dev)
            a = _gp2d_prev_kernel_fn(d, st).float()
            b = _gp2d_run(d, sd).float()
            torch.cuda.synchronize(dev)
            if not bool(torch.isfinite(b).all()):
                raise RuntimeError('GP2D non-finite at M %d' % M)
            rel = float((a - b).norm() / a.norm().clamp_min(1e-30))
            worst = max(worst, rel)
            if rel > 2e-2:
                raise RuntimeError('GP2D self-check M %d rel %.3e' % (M, rel))
        st['_gp2d'] = sd
        _GP2D_INFO.update(check='ok worst rel %.2e' % worst, regs=mod.regs, occ=mod.occ, smem=mod.smem)
    except Exception as e:  # noqa: BLE001
        _GP2D_INFO['error'] = repr(e)[:400]
        st['_gp2d'] = None
    _GP2D_INFO['secs'] = round(_gp2d_time.time() - t0, 1)
    print('GP2D %s %s' % ('on' if st.get('_gp2d') is not None else 'OFF', _GP2D_INFO), flush=True)
    return st


_gp2d_prev_kernel_fn = kernel_fn


def kernel_fn(data, st):
    sd = st.get('_gp2d') if isinstance(st, dict) and not st.get('_gp2d_off') else None   # _gp2d_off: A/B toggle (tools)
    if _gp2d_ok(data, sd):
        return _gp2d_run(data, sd)
    return _gp2d_prev_kernel_fn(data, st)

_NT4S_ON = True
_NT4S_MODS = {}


def _nt4s_replace(source, old, new, expected=1):
    count = source.count(old)
    if count != expected:
        raise RuntimeError(f"NT4S anchor count {count}, expected {expected}: {old[:100]}")
    return source.replace(old, new)


def _nt4s_source(source):
    start, end = _ntt_span(source, "cta_pass_tma2")
    hot = source[start:end]
    hot = _nt4s_replace(hot, "void cta_pass_tma2(", "void cta_pass_tma4(")
    hot = _nt4s_replace(hot, "constexpr int NT=2,KS=1;", "constexpr int NT=4,KS=1;")
    hot = _nt4s_replace(hot, "c2_tma_begin<MODE>(sm,wp);", "nt4s_begin<MODE>(sm,wp);")
    hot = _nt4s_replace(hot, "char* const wstage=sm+16384;", "char* const wstage=sm+32768;")
    hot = _nt4s_replace(hot, "char* const sstage=sm+32768;", "char* const sstage=sm+49152;")
    hot = _nt4s_replace(hot, "c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);", "c2_tma_wait(bar,grp&1);")
    hot = _nt4s_replace(hot, "sstage+(grp&1)*17920", "sstage")
    hot = _nt4s_replace(hot, "wstage+(grp&1)*17920", "wstage")
    hot = _nt4s_replace(hot, '    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");\n', "")
    issue = '''        if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
          const int next=grp+1,stage=next&1;
          const u32 bb=bar+stage*8;
          asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
          c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
        }'''
    hot = _nt4s_replace(hot, issue, "")
    first_copy = """    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();"""
    first_copy_new = """    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + h * SUB + bd0, bsrc0 + h * 128);
    }
    if (bl1) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + h * SUB + bd1, bsrc1 + h * 128);
    }
    cp_commit();"""
    hot = _nt4s_replace(hot, first_copy, first_copy_new)
    next_copy = """      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, ntt_bn + h * 128);
      }
      cp_commit();"""
    next_copy_new = '''      if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bar) : "memory");
        c2_linear_packet((u32)__cvta_generic_to_shared(wstage),wd,tile0,grp+1,bar);
      }
      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, ntt_bn + h * 128);
      }
      if (bl1) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd1, bsrc1 + (CH * (grp + 1) + h) * 128);
      }
      cp_commit();'''
    hot = _nt4s_replace(hot, next_copy, next_copy_new)
    helper = '''
template<int MODE>
__device__ __forceinline__ void nt4s_begin(char* sm,const uint4* wp) {
  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  if(threadIdx.x==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if(threadIdx.x==0) {
    const u64 wd=ctx[MODE==1?0:2];
    const int tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bar) : "memory");
    c2_linear_packet((u32)__cvta_generic_to_shared(sm+32768),wd,tile0,0,bar);
  }
}
'''
    source = source[:end] + "\n" + helper + hot + source[end:]
    source = _nt4s_replace(source, "#define USE_NT3 1", "#define USE_NT3 0")
    source = _nt4s_replace(source, "const int us = tid + 256 * u;", "const int us = tid + 128 * u;")
    source = _nt4s_replace(source, "u < (NSEG > 256 ? 2 : 1)", "u < (NSEG > 128 ? 2 : 1)")
    source = _nt4s_replace(source, "constexpr int NTCAP = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;",
                            "constexpr int NTCAP = KS == 1 ? 4 : 2;")
    source = _nt4s_replace(source, "  } else if constexpr (KS == 1 && NT >= 2) {\n    cta_pass_rs<MODE, NT>(wp, sp, bs[0], bl[0], bd[0], sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);",
                            "  } else if constexpr (KS == 1 && NT >= 3) {\n    cta_pass_tma4<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);")
    return source


_NT4S_SRC = _nt4s_source(_SF60_NT2T_SRC)


def _nt4s_module(didx, state):
    prefix, bases = _nr_prefix("l16p", state)
    key = (didx, bases)
    if key not in _NT4S_MODS:
        prefix += "#define SF60_KIND1 3\n#define SF60_KIND2 3\n"
        module = _L16PMod(prefix + _NT4S_SRC, didx, 128, _L16P_SMEM)
        if module.occ < 4:
            raise RuntimeError(f"NT4S occupancy {module.occ} below 4")
        _NT4S_MODS[key] = module
    return _NT4S_MODS[key]


_nt4s_prepare_base = prepare
_nt4s_kernel_base = kernel_fn


def prepare(weights):
    state = _nt4s_prepare_base(weights)
    variant = state.get("_sf60_variants", {}).get("l16p")
    if variant is not None:
        variant_state, baseline_module = variant
        device = weights["w13"].device
        didx = device.index if device.index is not None else torch.cuda.current_device()
        key = (didx, "l16p", tuple(variant_state["_l16p_bases"]), (3, 3))
        if _SF60_MODS.get(key) is baseline_module:
            state["_nt4s_variant"] = (variant_state, _nt4s_module(didx, variant_state))
    return state


def kernel_fn(data, state):
    if _NT4S_ON and not state.get("_nt4s_off", False) and 17 <= data["hidden_states"].shape[0] <= 32:
        variant = state.get("_nt4s_variant")
        if variant is not None and _nr_kind(data, state) == "l16p":
            return _nr_kernel("l16p", data, variant[0], mod=variant[1])
    return _nt4s_kernel_base(data, state)


import hashlib as _directpass_hashlib


_DIRECTPASS_BANK_SHA = "f5566cb7e874472db6081b94b9faf47c2238d73081974d361636ce0db3afa6ec"
_DIRECTPASS_MODS = {}


def _directpass_source(source):
    if _directpass_hashlib.sha256(source.encode()).hexdigest() != _DIRECTPASS_BANK_SHA:
        raise RuntimeError("Direct pass dispatch requires exact corrected bank CUDA")
    search = '''  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
'''
    if source.count(search) != 1:
        raise RuntimeError("Expert lookup changed")
    source = source.replace(search, "#if FC_ON\n  const int a = ps;\n  const int p = 0;\n#else\n" + search + "#endif\n")
    prefetch_search = "    int lo = 0, hi = n_act - 1; while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1; }"
    prefetch_pass = "    const int p = ps - s_info[lo].cp; const int tau = gi * TPI + tp;"
    if source.count(prefetch_search) != 1 or source.count(prefetch_pass) != 1:
        raise RuntimeError("Initial prefetch lookup changed")
    source = source.replace(prefetch_search, "    const int lo = ps;")
    source = source.replace(prefetch_pass, "    const int p = 0; const int tau = gi * TPI + tp;")
    target = "      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;"
    if source.count(target) != 1:
        raise RuntimeError("Expert completion target changed")
    source = source.replace(target, "#if FC_ON\n      const int target = 512;\n#else\n" + target + "\n#endif")
    return source


_DIRECTPASS_SRC = _directpass_source(_NT4S_SRC)
_directpass_prepare_bank = prepare
_directpass_kernel_bank = kernel_fn


def prepare(weights):
    state = _directpass_prepare_bank(weights)
    variant = state.get("_nt4s_variant")
    if variant is not None:
        device = weights["w13"].device
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        prefix, bases = _nr_prefix("l16p", variant[0])
        if "#define FC_ON 1\n" not in prefix:
            raise RuntimeError("Direct pass specialization requires the NR1 route table")
        key = (device_index, bases)
        if key not in _DIRECTPASS_MODS:
            prefix += "#define SF60_KIND1 3\n#define SF60_KIND2 3\n"
            _DIRECTPASS_MODS[key] = _L16PMod(prefix + _DIRECTPASS_SRC, device_index, 128, _L16P_SMEM)
        state["_directpass_variant"] = (variant[0], _DIRECTPASS_MODS[key])
    return state


def kernel_fn(data, state):
    variant = state.get("_directpass_variant")
    if (variant is not None and not state.get("_directpass_off", False)
            and not state.get("_nt4k4s_off", False) and 17 <= data["hidden_states"].shape[0] <= 32
            and _nr_kind(data, state) == "l16p"):
        return _nr_kernel("l16p", data, variant[0], mod=variant[1])
    return _directpass_kernel_bank(data, state)


def _warp_packet_nr_kernel(kind, data, st, mod=None):
    M, ls, lc = _check_inputs(data, st)
    x = data['hidden_states'].contiguous()
    ids = data['topk_ids'].contiguous()
    tw = data['topk_weights'].contiguous()
    dev = x.device
    didx = dev.index if dev.index is not None else torch.cuda.current_device()
    if mod is None:
        mod = _nr_module(kind, didx, st)
    P = M * 8
    inter = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    nrm, nrss = (st['_nr_meta'], st['_nr_ss'])
    sp = torch.cuda.current_stream(dev).cuda_stream
    i32 = np.int32
    if didx not in _NR_SMS:
        _NR_SMS[didx] = torch.cuda.get_device_properties(dev).multi_processor_count
    nsm = _NR_SMS[didx]
    grid = nsm * 4
    if kind == 'h2':
        qoff = max(grid - FC_QTAIL[2], 0) if FC_ON[2] and mod.occ * nsm >= grid else 0
    else:
        qoff = max(grid - 2, 0) if mod.occ >= 4 else 0
    args = (st['w13_w'].data_ptr(), st['w13_s'].data_ptr(), x.data_ptr(), inter.data_ptr(), st['w2_w'].data_ptr(), st['w2_s'].data_ptr(), y.data_ptr(), st['nw'].data_ptr(), nrss.data_ptr(), nrm.data_ptr(), i32(ls), i32(M), ids.data_ptr(), i32(lc), st['w13_old_w'].data_ptr(), st['w13_old_s'].data_ptr(), st['w2_old_w'].data_ptr(), st['w2_old_s'].data_ptr(), st['w13_gs'].data_ptr(), st['w2_gs'].data_ptr(), i32(qoff))
    if kind == 'lb':
        args += (st['_lb_ws1'].data_ptr(), st['_lb_ws1'].data_ptr(), st['_lb_ws2'].data_ptr(), st['_lb_ws2'].data_ptr())
    elif kind == 'l16p':
        args += (st['_l16p_ws1'].data_ptr(), st['_warp_packet1'].data_ptr(), st['_l16p_ws2'].data_ptr(), st['_warp_packet2'].data_ptr())
    cargs = (y.data_ptr(), nrss.data_ptr(), nrm.data_ptr(), tw.data_ptr(), st['nw'].data_ptr(), out.data_ptr(), i32(M), ids.data_ptr(), i32(ls), i32(lc))
    fused, comb = (mod.get_function('fused_kernel'), mod.get_function('combine_kernel'))
    with torch.cuda.device(dev):
        _launch(fused, grid, mod.block, mod.smem, sp, args, pdl=False)
        _launch(comb, M, 256, 0, sp, cargs, pdl=st['pdl'])
    return out

import hashlib as _warp_packet_hashlib


_WARP_PACKET_BANK_SOURCE_SHA = "1530c14e1cd900cb1f3e63cbfc58a9e76c252c30ad0bebde4d53e49e516ec0fc"
_WARP_PACKET_MODS = {}


def _warp_packet_repack(packet):
    if packet.dtype != torch.uint8 or packet.shape[-1] != 17920:
        raise RuntimeError("Warp packets require the original byte packet")
    prefix_shape = tuple(packet.shape[:-1])
    weights = packet[..., :16384].reshape(*prefix_shape, 4, 4096)
    scales = packet[..., 16384:].reshape(*prefix_shape, 4, 384)
    return torch.cat((weights, scales), dim=-1).contiguous()


def _warp_packet_source(source):
    if _warp_packet_hashlib.sha256(source.encode()).hexdigest() != _WARP_PACKET_BANK_SOURCE_SHA:
        raise RuntimeError("Warp-private transport requires exact bcb CUDA")
    start = source.index("template<int MODE>\n__device__ __forceinline__ void nt4s_begin(")
    end = source.index("template <int MODE, int KS, int NT>", start)
    old = source[start:end]
    body_start = old.index("template <int MODE>\n__device__ __noinline__ void cta_pass_tma4(")
    body = old[body_start:]
    begin = '''template <int MODE>
__device__ __forceinline__ void warp_packet_issue(char* sm, const uint4* wp, int group) {
  const u64* ctx = (const u64*)(sm + 2 * STAGE_MAX + 8);
  const int warp_id = threadIdx.x >> 5;
  const u32 barrier = (u32)ctx[6] + (u32)(warp_id * 8);
  const int tile_id = (int)(((u64)wp - ctx[MODE == 1 ? 4 : 5]) >> 15);
  const u64 packet_base = ctx[MODE == 1 ? 1 : 3];
  const u64 packet_address = packet_base + ((u64)(tile_id >> 2) * 8 + group) * 17920 + (u64)(tile_id & 3) * 4480;
  const u32 destination = (u32)__cvta_generic_to_shared(sm + 32768 + warp_id * 4480);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],4480;" :: "r"(barrier) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],4480,[%2];"
               :: "r"(destination), "l"(packet_address), "r"(barrier) : "memory");
}
template <int MODE>
__device__ __forceinline__ void warp_packet_begin(char* sm, const uint4* wp) {
  const u64* ctx = (const u64*)(sm + 2 * STAGE_MAX + 8);
  const u32 barrier = (u32)ctx[6] + (u32)((threadIdx.x >> 5) * 8);
  if ((threadIdx.x & 31) == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(barrier) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp(0xffffffffu);
  if ((threadIdx.x & 31) == 0) warp_packet_issue<MODE>(sm, wp, 0);
}
'''
    replacements = (
        ("  nt4s_begin<MODE>(sm,wp);", "  warp_packet_begin<MODE>(sm,wp);"),
        ("  char* const wstage=sm+32768;\n  char* const sstage=sm+49152;",
         "  char* const wstage=sm+32768+tp*4480;\n  char* const sstage=wstage+4096;"),
        ("  const u32 bar=(u32)ctx[6];", "  const u32 bar=(u32)ctx[6]+tp*8;"),
        ("    const char* sfp=sstage+tp*384+lane*4;", "    const char* sfp=sstage+lane*4;"),
        ("      const uint4 wq=lds128(wstage+tp*4096+c*512+lane*16);",
         "      const uint4 wq=lds128(wstage+c*512+lane*16);"),
        ('''      if (threadIdx.x == 0) {
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bar) : "memory");
        c2_linear_packet((u32)__cvta_generic_to_shared(wstage),wd,tile0,grp+1,bar);
      }
''', ""),
        ("  if(threadIdx.x==0) {\n    asm volatile(\"mbarrier.inval.shared::cta.b64 [%0];\" :: \"r\"(bar) : \"memory\");\n  }",
         "  if((threadIdx.x & 31)==0) {\n    asm volatile(\"mbarrier.inval.shared::cta.b64 [%0];\" :: \"r\"(bar) : \"memory\");\n  }"),
    )
    for original, changed in replacements:
        if body.count(original) != 1:
            raise RuntimeError("NT4 transport anchor changed: " + original[:60])
        body = body.replace(original, changed)
    anchor = "      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};\n"
    if body.count(anchor) != 1:
        raise RuntimeError("Final NT4 register anchor changed")
    body = body.replace(anchor, anchor + '''      if (c == 7 && more) {
        __syncwarp(0xffffffffu);
        if ((threadIdx.x & 31) == 0) warp_packet_issue<MODE>(sm, wp, grp + 1);
      }
''')
    changed = source[:start] + begin + body + source[end:]
    barriers = "__shared__ __align__(8) u64 c2_prefetch_barriers[2];"
    if changed.count(barriers) != 1:
        raise RuntimeError("Original static barrier array changed")
    return changed.replace(barriers, "__shared__ __align__(8) u64 c2_prefetch_barriers[4];")


_WARP_PACKET_SRC = _warp_packet_source(_DIRECTPASS_SRC)
_warp_packet_prepare_bank = prepare
_warp_packet_nr_bank = _nr_kernel


class _WarpPacketMod(_L16PMod):
    pass


def prepare(weights):
    state = _warp_packet_prepare_bank(weights)
    variant = state.get("_directpass_variant")
    if variant is not None:
        variant_state = dict(variant[0])
        variant_state["_warp_packet1"] = _warp_packet_repack(variant_state["_l16p_ws1"])
        variant_state["_warp_packet2"] = _warp_packet_repack(variant_state["_l16p_ws2"])
        device = weights["w13"].device
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        prefix, bases = _nr_prefix("l16p", variant_state)
        key = (device_index, bases)
        if key not in _WARP_PACKET_MODS:
            prefix += "#define SF60_KIND1 3\n#define SF60_KIND2 3\n"
            _WARP_PACKET_MODS[key] = _WarpPacketMod(prefix + _WARP_PACKET_SRC, device_index, 128, _L16P_SMEM)
        state["_directpass_variant"] = (variant_state, _WARP_PACKET_MODS[key])
    return state


def _nr_kernel(kind, data, state, mod=None):
    if isinstance(mod, _WarpPacketMod):
        return _warp_packet_nr_kernel(kind, data, state, mod)
    return _warp_packet_nr_bank(kind, data, state, mod)


import hashlib as _warp_prefill_hashlib


_WARP_PREFILL_SOURCE_SHA = "15bd460d867cf37a3f195907481223c9faf1fd166fdd92971c13098e4ae467f1"
_WARP_PREFILL_MODS = {}


def _warp_prefill_source(source):
    if _warp_prefill_hashlib.sha256(source.encode()).hexdigest() != _WARP_PREFILL_SOURCE_SHA:
        raise RuntimeError("Register lookahead requires exact measured private-packet CUDA")
    start = source.index("__device__ __noinline__ void cta_pass_tma4(")
    end = source.index("template <int MODE, int KS, int NT>", start)
    body = source[start:end]
    loop = "#pragma unroll\n    for (int c = 0; c < 8; ++c) {"
    weight = "      const uint4 wq=lds128(wstage+c*512+lane*16);"
    release = "      if (c == 7 && more) {"
    if body.count(loop) != 1 or body.count(weight) != 1 or body.count(release) != 1:
        raise RuntimeError("Private-packet last-register anchors changed")
    body = body.replace(loop, "    uint4 pending_weight;\n" + loop)
    body = body.replace(weight, '''      if (c == 6) pending_weight = lds128(wstage + 7 * 512 + lane * 16);
      const uint4 wq = c == 7 ? pending_weight : lds128(wstage + c * 512 + lane * 16);''')
    body = body.replace(release, "      if (c == 6 && more) {")
    return source[:start] + body + source[end:]


_WARP_PREFILL_SRC = _warp_prefill_source(_WARP_PACKET_SRC)
_warp_prefill_prepare_bank = prepare


class _WarpPrefillMod(_WarpPacketMod):
    pass


def prepare(weights):
    state = _warp_prefill_prepare_bank(weights)
    variant = state.get("_directpass_variant")
    if variant is not None:
        device = weights["w13"].device
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        prefix, bases = _nr_prefix("l16p", variant[0])
        key = (device_index, bases)
        if key not in _WARP_PREFILL_MODS:
            prefix += "#define SF60_KIND1 3\n#define SF60_KIND2 3\n"
            _WARP_PREFILL_MODS[key] = _WarpPrefillMod(prefix + _WARP_PREFILL_SRC, device_index, 128, _L16P_SMEM)
        state["_directpass_variant"] = (variant[0], _WARP_PREFILL_MODS[key])
    return state


import base64 as _wp_addr_b64
import hashlib as _wp_addr_hashlib
import zlib as _wp_addr_zlib


_WP_ADDR_SRC = '''#ifndef C2_WS_BASE1
#define C2_WS_BASE1 0
#define C2_WS_BASE2 0
#endif
#define PHASE_BASE(MODE) ((MODE)==1?C2_WS_BASE1:C2_WS_BASE2)

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;

#define LC_MAX 256

__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) {
  u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 ldg_b(const uint4* p) {
  uint4 v;
  asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; u32 a = (u32)__cvta_generic_to_shared(p);
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
  u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src) : "memory");
}
// ipm1: shared-window addresses formed once per group; chunk/tile offsets are constants.
__device__ __forceinline__ uint4 lds128s(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
// Broadcast the selected scale half, retaining mul.rn.bf16x2 and its operands.
__device__ __forceinline__ u32 hmul2_lo(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hl, hl};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ u32 hmul2_hi(u32 a, u32 b) {
  u32 d;
  asm("{\\n\\t.reg .b16 hl, hh;\\n\\t.reg .b32 hb;\\n\\tmov.b32 {hl, hh}, %2;\\n\\tmov.b32 hb, {hh, hh};\\n\\t"
      "mul.rn.bf16x2 %0, %1, hb;\\n\\t}" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bf2f(u32 bits) { return __uint_as_float(bits << 16); }
__device__ __forceinline__ u32 f2bf(float v) {
  u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return (u32)r;
}

// meta layout (int32): header [0]=n_act, [1]=work-queue counter, [2]=unused, [3]=n_rows (8 ints);
//   ActInfo info[LC_MAX+1] (32 B each) @ META_INFO, done[LC_MAX] @ META_DONE (per expert: gemm1 tiles finished),
//   pos[M*8] @ META_POS, row_tok[M*8] @ META_POS + M*8
// Route is a plain launch, so previous combine completes before any next-call reset. Fused/combine may
// start independent input work early, but wait before every predecessor-produced read. Route re-zeroes
// the queue, done[] and ss each call. PDL never replaces the intra-fused release/acquire protocol.
struct ActInfo { int e; int cnt; int base; int cp; float sc1; float sc2; int pad0; int pad1; };
#define META_INFO 8
#define META_DONE (8 + (LC_MAX + 1) * 8)
#define META_POS (META_DONE + LC_MAX + 8)
// NR1 persistent state (int32 buffer): work-queue counter and done[a], a < 32; zero at prepare, reset by combine CTA 0
#define NR_CTR 0
#define NR_DONE 32
__shared__ unsigned short nr_rp[256 + 32];   // NR1: row -> pair index t*8+s (rows of an expert in token order); v3: +32 scratch
__shared__ int nr_n;                    // NR1: n_act

// PDL_A_HELPERS_BEGIN
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_prefetch(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) : "memory");
}
__device__ __forceinline__ uint4 pdl_load_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int pdl_load_i(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float pdl_load_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ ActInfo pdl_info(const ActInfo* p) {
  const uint4 a = pdl_load_u4((const uint4*)p), b = pdl_load_u4((const uint4*)p + 1);
  ActInfo v;
  v.e = (int)a.x; v.cnt = (int)a.y; v.base = (int)a.z; v.cp = (int)a.w;
  v.sc1 = __uint_as_float(b.x); v.sc2 = __uint_as_float(b.y);
  v.pad0 = (int)b.z; v.pad1 = (int)b.w;
  return v;
}
// PDL_A_HELPERS_END

extern "C" __global__ void __launch_bounds__(1024)
route_kernel(const int* __restrict__ ids, int M, int local_start, int local_count,
             int* __restrict__ meta, float* __restrict__ ss,
             const float* __restrict__ gs1, const float* __restrict__ gs2) {
  pdl_launch();  // PDL_A_ROUTE_TRIGGER: one CTA, unconditional, before any route outputs
  __shared__ int s_cnt[LC_MAX];
  __shared__ int s_apos[LC_MAX];
  __shared__ int s_ac[LC_MAX];
  __shared__ int s_ae[LC_MAX];
  __shared__ int s_base[LC_MAX];
  __shared__ int s_wsum[2][8];
  __shared__ int s_nact;
  extern __shared__ int s_rank[];   // M*8
  const int tid = threadIdx.x;
  const int lane = tid & 31, wid = tid >> 5;
  const int P = M * 8;
  int* pos = meta + META_POS;
  int* row_tok = meta + META_POS + P;
  ActInfo* info = (ActInfo*)(meta + META_INFO);
  if (tid < LC_MAX) { s_cnt[tid] = 0; s_apos[tid] = -1; s_ac[tid] = 0; s_ae[tid] = 0; meta[META_DONE + tid] = 0; }
  if (tid == 0) s_nact = 0;
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int e = ids[i] - local_start;
    int r = -1;
    if ((unsigned)e < (unsigned)local_count) r = atomicAdd(&s_cnt[e], 1);
    s_rank[i] = r;
  }
  __syncthreads();
  for (int e = tid; e < local_count; e += blockDim.x) {
    int c = s_cnt[e];
    if (c > 0) {
      int a = 0;
      for (int f = 0; f < local_count; ++f) {
        int cf = s_cnt[f];
        a += (cf > c) || (cf == c && f < e);
      }
      s_apos[e] = a; s_ac[a] = c; s_ae[a] = e;
      atomicAdd(&s_nact, 1);
    }
  }
  __syncthreads();
  // exclusive scans over a = 0..LC_MAX-1 (first 256 threads): rows (counts) and passes (ceil(cnt/32))
  int c = 0, ps = 0, xr = 0, xp = 0;
  if (tid < LC_MAX) {
    c = s_ac[tid]; ps = (c + 31) >> 5;
    int vr = c, vp = ps;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int tr = __shfl_up_sync(0xffffffffu, vr, d), tp_ = __shfl_up_sync(0xffffffffu, vp, d);
      if (lane >= d) { vr += tr; vp += tp_; }
    }
    xr = vr - c; xp = vp - ps;
    if (lane == 31) { s_wsum[0][wid] = vr; s_wsum[1][wid] = vp; }
  }
  __syncthreads();
  if (tid < LC_MAX) {
    int offr = 0, offp = 0;
    for (int w = 0; w < wid; ++w) { offr += s_wsum[0][w]; offp += s_wsum[1][w]; }
    xr += offr; xp += offp;
    s_base[tid] = xr;
    const int n = s_nact;
    if (tid < n) {
      ActInfo ai;
      ai.e = s_ae[tid]; ai.cnt = c; ai.base = xr; ai.cp = xp;
      // the baseline (Marlin) keeps the global scales in BF16: round them here (exact times 2^8, see the epilogues)
      ai.sc1 = bf2f(f2bf(gs1[local_start + ai.e])) * 256.f; ai.sc2 = bf2f(f2bf(gs2[local_start + ai.e])) * 256.f;
      ai.pad0 = 0; ai.pad1 = 0;
      info[tid] = ai;
      if (n == LC_MAX && tid == LC_MAX - 1) {          // all experts active: nobody else writes the sentinel
        ActInfo sent;
        sent.e = 0; sent.cnt = 0; sent.base = xr + c; sent.cp = xp + ps; sent.sc1 = 0.f; sent.sc2 = 0.f; sent.pad0 = 0; sent.pad1 = 0;
        info[LC_MAX] = sent;
      }
    } else if (tid == n) {
      ActInfo ai;
      ai.e = 0; ai.cnt = 0; ai.base = xr; ai.cp = xp; ai.sc1 = 0.f; ai.sc2 = 0.f; ai.pad0 = 0; ai.pad1 = 0;
      info[n] = ai;
    }
    if (tid == 0) { meta[0] = n; meta[1] = 0; meta[2] = 0; meta[3] = xr; }
  }
  __syncthreads();
  for (int i = tid; i < P; i += blockDim.x) {
    int r = s_rank[i];
    int p = -1;
    if (r >= 0) {
      int e = ids[i] - local_start;
      p = s_base[s_apos[e]] + r;
      row_tok[p] = i >> 3;
    }
    pos[i] = p;
    ss[i] = 0.f;
  }
}

// ---------------------------------------------------------------------------------------------
// Decode one 32-bit word (8 codes) into four BF16x2 A-fragment registers and multiply by scales.
// Word layout L8: code of register r_p, half h, has (sign,e1,e0,m) at POS[p][h] (see prepare: repack);
//   r0 = W & MSK, r1 = rotl(W,10) & MSK, r2 = rotl(W,13) & MSK, r3 = ((W & 0x001B001B) * 0x4108) & MSK
//   (the three shifted copies 3, 8, 14 in r3 never overlap, so the multiply has no carries)
// raw bf16 = e2m1 * 2^-126, scale bf16 = e4m3 * 2^118, product = e2m1*e4m3*2^-8 (exact).
#define MSK_ALL 0x81C081C0u
#define MSK_MAG 0x01C001C0u
#define MSK_SGN 0x80008000u

// ipm1: masked multiply forms r3; sgp packs the two original scale halves.
__device__ __forceinline__ void decode_word(u32 W, u32 sgp, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 r0 = W & MSK_ALL;
  u32 r1 = __funnelshift_l(W, W, 10) & MSK_ALL;
  u32 r2 = __funnelshift_l(W, W, 13) & MSK_ALL;
  u32 r3 = ((W & 0x001B001Bu) * 0x4108u) & MSK_ALL;
  a0 = hmul2_lo(r0, sgp);
  a1 = hmul2_hi(r1, sgp);
  a2 = hmul2_lo(r2, sgp);
  a3 = hmul2_hi(r3, sgp);
}

// SiLU(x) * up in FP32 written to correspond to the baseline\'s SwiGLU (built with --use_fast_math; not a claim of identical instructions):
// ex2.approx of x * -log2(e), + 1, approximate division, times up; the caller rounds once to BF16.
__device__ __forceinline__ float silu_mul(float x, float up) {
  float v;
  asm("{\\n\\t.reg .f32 sl_t, sl_e, sl_d, sl_s;\\n\\t"
      "mul.ftz.f32 sl_t, %1, 0fBFB8AA3B;\\n\\t"
      "ex2.approx.ftz.f32 sl_e, sl_t;\\n\\t"
      "add.ftz.f32 sl_d, sl_e, 0f3F800000;\\n\\t"
      "div.approx.ftz.f32 sl_s, %1, sl_d;\\n\\t"
      "mul.ftz.f32 %0, sl_s, %2;\\n\\t}" : "=f"(v) : "f"(x), "f"(up));
  return v;
}

// ---------------------------------------------------------------------------------------------
// CTA-cooperative GEMM with compile-time split-K (KS warps share one 16-row tile\'s K range; partial sums are
// added through shared memory). A CTA (8 warps) takes an item = (expert, 8/KS consecutive tiles). The token
// activations of a chunk are staged once per CTA in shared memory (cp.async, XOR-swizzled), the weights stream
// straight into registers.
#define KT1 1400
#define KT2 700
#define KMAXC 2
#define KSMODE 0
#define KSPEN 0.05f
#define WRING 8
#define WRING2 4
#ifndef NTMAX_
#define NTMAX_ 4
#endif
#ifndef KS_ALL
#define KS_ALL 1
#endif
#ifndef MINB_
#define MINB_ 2
#endif
#define USE_NT3 0
#define NSTAGE 2
#define CH 8
#ifndef NWARPS_
#define NWARPS_ 8
#endif
#define STAGE_MAX (NTMAX_ == 2 ? 26112 : (CH * 4096))
#ifndef PF_GROUPS
#define PF_GROUPS 2
#endif
#ifndef FC_ON
#define FC_ON 1
#endif

template <int MODE>
__device__ __forceinline__ void cp_b(void* dst, const void* src) {
  if (MODE == 1) cp_async_ca(dst, src); else cp_async_cg(dst, src);
}

// Generated full-loop PTX for KS=1, NT>=2. No C++ touches live A/C registers.
%RS_ASM%

template <int MODE, int NT, int KS>
__device__ __noinline__ void cta_pass(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }
  const uint4* wpc = wp + ks * CPW * 32;
  constexpr int WR = (KS == 1) ? WRING : WRING2;
  uint4 wr[WR];
#pragma unroll
  for (int i = 0; i < WR; ++i) wr[i] = ldg_stream(wpc + i * 32);
  const uint4* spc = sp + ks * NGRP * 32;
  uint4 sq = ldg_stream(spc);
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && WR <= 8 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    uint4 sn;
    const bool more = (grp + 1 < NGRP);
    if (more) sn = ldg_stream(spc + (grp + 1) * 32);
    const u32 sw[4] = {sq.x, sq.y, sq.z, sq.w};
    const u32 so = (u32)(grp & 1) * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int ii = grp * 8 + c;
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (more) {
          char* dst = sm + ((grp + 1) & 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, bsrc0 + (CH * (grp + 1) + h) * 128);
          }
        }
        cp_commit();
      }
      const uint4 wq = wr[c % WR];
      if ((c + WR < 8) || more) wr[c % WR] = ldg_stream(wpc + (ii + WR) * 32);
      const u32 q = sw[c >> 1];
      const u32 sgp = prmt(q, 0u, (c & 1) ? 0x4342u : 0x4140u) * 16u + 0x76007600u;
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) sq = sn;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)
          const long long r = (long long)nrp * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[nrp], p);
        }
      }
    }
  }
}

// Separate from the original noinline mma.sync engine above: the entire RS
// issue/fence/wait sequence must inline through run_pass/one_pass/do_item into
// fused_kernel, including the accumulator lifetime. Keep the same epilogues.
template <int MODE, int NT>
__device__ __forceinline__ void cta_pass_rs(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0,
    char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  static_assert(NT >= 2 && NT <= 4, "RS WGMMA is reserved for NT2..4");
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  // Each four-warp group shares a B descriptor. Each warp\'s tile supplies
  // rows 16*w..16*w+15, with the canonical PTX register-A g/t layout.
  // The asm retains both A banks, +&f accumulators, wait1 and stage-end wait0.
  rs_loop<MODE, NT>(&acc[0][0], wp, sp, bsrc0, bl0, (u32)bd0,
                   (u32)__cvta_generic_to_shared(sm), qctr,
                   (u32)__cvta_generic_to_shared(qslot));
  cp_wait<0>();
  __syncthreads();  // both warpgroups retired B before any stage/reduction reuse
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)
          const long long r = (long long)nrp * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[nrp], p);
        }
      }
    }
  }
}

#if NTMAX_ == 2
__device__ __forceinline__ void c2_tma_copy3(u32 dst,const void* desc,int k,int n,u32 bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
               "[%0], [%1, {0, %2, %3}], [%4];"
               :: "r"(dst),"l"(desc),"r"(k),"r"(n),"r"(bar) : "memory");
}
__device__ __forceinline__ void c2_tma_wait(u32 bar,int parity) {
  asm volatile("{ .reg .pred done;\\n"
               "TMA_WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done,[%0],%1;\\n"
               "@!done bra TMA_WAIT; }"
               :: "r"(bar),"r"(parity) : "memory");
}

__device__ __forceinline__ void c2_linear_packet(u32 dst,u64 base,int tile,int group,u32 bar) {
  const u64 src=base+((u64)(tile>>2)*8+group)*17920;
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0],[%1],17920,[%2];" :: "r"(dst),"l"(src),"r"(bar):"memory");
}
template<int MODE>
__device__ __forceinline__ void c2_tma_begin(char* sm,const uint4* wp) {
  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  if(threadIdx.x==0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar+8) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if(threadIdx.x==0) {
    const u64 wd=ctx[MODE==1?0:2],sd=ctx[MODE==1?1:3];
    const int tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
#pragma unroll
    for(int stage=0;stage<2;++stage) {
      const u32 bb=bar+stage*8;
      asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
      c2_linear_packet((u32)__cvta_generic_to_shared(sm+16384+stage*17920),wd,tile0,stage,bb);
    }
  }
}
// NTT6 helpers: 32-bit shared load by address; one elected lane of warp 0 issues the next packet (address formed
// inside the branch; elect.sync keeps ptxas from predicating the block into every warp\'s path)
__device__ __forceinline__ bool ntt_elect() {
  u32 p; asm volatile("{\\n\\t.reg .pred e;\\n\\telect.sync _|e, 0xffffffff;\\n\\tselp.u32 %0, 1, 0, e;\\n\\t}" : "=r"(p)); return p != 0;
}
__device__ __forceinline__ u32 ntt_lds32(u32 a) {
  u32 v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v;
}
__device__ __forceinline__ void ntt_packet(char* wstage, u32 bar, int stage, u64 pk, int next) {
  const u32 bb = bar + stage * 8;
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
  u64 src;
  asm("mad.wide.u32 %0, %1, 17920, %2;" : "=l"(src) : "r"(next), "l"(pk));
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],17920,[%2];"
               :: "r"((u32)__cvta_generic_to_shared(wstage + stage * 17920)), "l"(src), "r"(bb) : "memory");
}
template <int MODE>
__device__ __noinline__ void cta_pass_tma(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int NT=1,KS=1;
  if(cnt>8)c2_tma_begin<MODE>(sm,wp);
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }

  char* const wstage=sm+16384;
  char* const sstage=sm+32768;

  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  u64 wd=0,sd=0; int tile0=0;
  if(threadIdx.x==0) {
    wd=ctx[MODE==1?0:2];sd=ctx[MODE==1?1:3];
    tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
  }
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  int claimed = 0;
  // NTT6: groups in pairs (st = grp & 1 is a constant in each copy), barrier parity flips once per pair, hoisted claim
  // test, the packet is issued by one elected lane of warp 0 with its address formed inside the branch, LDS addresses
  // are base + immediate. Every thread holds the packet base (warp 0\'s elected lane may be any lane).
  const bool ntt_w0p = (threadIdx.x >> 5) == 0;
  const bool ntt_cl = threadIdx.x == 0 && qctr != nullptr;
  const u64 ntt_pk = ctx[MODE==1?0:2] + (u64)((int)(((u64)wp - ctx[MODE==1?4:5]) >> 15) >> 2) * 143360ull;   // packet 0 of this item
  const u32 ntt_w0 = (u32)__cvta_generic_to_shared(wstage) + (u32)(tp * 4096 + lane * 16);
  const u32 ntt_s0 = (u32)__cvta_generic_to_shared(sstage) + (u32)(tp * 384 + lane * 4);
  const char* ntt_bn = bsrc0 + CH * 128;                          // B source of group grp + 1
  int ntt_par = 0;
  for (int ntt_gp = 0; ntt_gp < NGRP; ntt_gp += 2) {
#pragma unroll
  for (int ntt_st = 0; ntt_st < 2; ++ntt_st) {
    const int grp = ntt_gp + ntt_st;
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (ntt_st == 1 && ntt_gp == NGRP - 2 && ntt_cl) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = ntt_st == 0 || ntt_gp + 2 < NGRP;
    c2_tma_wait(bar + ntt_st * 8, ntt_par);
    const u32 ntt_sa = ntt_s0 + (u32)(ntt_st * 17920);
    const u32 sx = ntt_lds32(ntt_sa), sy = ntt_lds32(ntt_sa + 128u), sz = ntt_lds32(ntt_sa + 256u);
    const u32 so = (u32)ntt_st * (u32)STAGE_BYTES;
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if (ntt_w0p && (ntt_st == 0 ? ntt_gp != 0 : ntt_gp + 2 < NGRP)) { if (ntt_elect()) ntt_packet(wstage, bar, ntt_st ^ 1, ntt_pk, grp + 1); }
        if (more) {
          char* dst = sm + (ntt_st ^ 1) * STAGE_BYTES;
          if (bl0) {
#pragma unroll
            for (int h = 0; h < CH; ++h) cp_b<MODE>(dst + h * SUB + bd0, ntt_bn + h * 128);
          }
        }
        ntt_bn += CH * 128;
        cp_commit();
      }
      const uint4 wq = lds128s(ntt_w0 + (u32)(ntt_st * 17920 + c * 512));
      const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):
        c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20);
      u32 sgp;
      constexpr int kind=(MODE==1?SF60_KIND1:SF60_KIND2);
      if constexpr(kind==3) {
        // NTT2 layout (_ntt_repack): chunk c\'s rowA/rowB deltas at the sgp mask bits 4-9 / 20-25.
        // c 0,2,4: sx/sy/sz bits 4-9, 20-25. c 1,3,5: bits 10-15, 26-31. c 6/7: low nibbles at sx/sy bits 0-3, 16-19,
        // top two bits at sz bits 0-1, 16-17 (c 6) and 2-3, 18-19 (c 7). Same sgp bits as kinds 0..2.
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        static_assert(((PHASE_BASE(MODE)*16u+0x7600u)&0x83f0u)==0u,"NTT2 needs base = 32 mod 64");
        if (c < 6) {          // 1 LOP3 (+ 1 IMAD.HI = w >> 6 for odd c); bias in a register, mask immediate
          const u32 w0 = c < 2 ? sx : (c < 4 ? sy : sz);
          u32 w = w0;
          if (c & 1) asm("mul.hi.u32 %0, %1, 0x4000000;" : "=r"(w) : "r"(w0));
          asm("lop3.b32 %0, %1, 0x03f003f0, %2, 0xea;" : "=r"(sgp) : "r"(w), "r"(bias));
        } else {              // 2 LOP3 + 2 IMAD: (lo*16 + bias) + hi*(256 or 64), disjoint fields (no carries)
          const u32 lo = (c == 6 ? sx : sy) & 0x000f000fu;
          const u32 hi = sz & (c == 6 ? 0x00030003u : 0x000c000cu);
          u32 t;
          asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(t) : "r"(lo), "r"(bias));
          if (c == 6) asm("mad.lo.u32 %0, %1, 256, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
          else asm("mad.lo.u32 %0, %1, 64, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
        }
      } else if constexpr(kind==2) {
        const u32 spread=(q&0x00000fffu)*0x4010u;
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        asm volatile("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(sgp) : "r"(spread),"r"(bias));
      } else if constexpr(kind==1) {
        const u32 spread=((q&0x00000fffu)*0x4010u)&0x03f003f0u;
        sgp=spread+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      } else {
        const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
        sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      }
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
  }
  ntt_par ^= 1;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
  if(threadIdx.x==0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");
  }

#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)
          const long long r = (long long)nrp * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[nrp], p);
        }
      }
    }
  }
}

template <int MODE>
__device__ __noinline__ void cta_pass_tma2(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int NT=2,KS=1;
  c2_tma_begin<MODE>(sm,wp);
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + k * STAGE_BYTES + h * SUB + bd0, bsrc0 + (CH * k + h) * 128);
    }
    cp_commit();
  }

  char* const wstage=sm+16384;
  char* const sstage=sm+32768;

  const u64* ctx=(const u64*)(sm+2*STAGE_MAX+8);
  const u32 bar=(u32)ctx[6];
  u64 wd=0,sd=0; int tile0=0;
  if(threadIdx.x==0) {
    wd=ctx[MODE==1?0:2];sd=ctx[MODE==1?1:3];
    tile0=(int)(((u64)wp-ctx[MODE==1?4:5])>>15);
  }
  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  const char* ntt_bn = bsrc0 + CH * 128;   // NTT4: B source of group grp + 1
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = (grp + 1 < NGRP);
    c2_tma_wait(bar+(grp&1)*8,(grp>>1)&1);
    const char* sfp=sstage+(grp&1)*17920+tp*384+lane*4;
    const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256);
    const u32 so = 0; // NT2T: one 16 KB B slab, reused only after all readers retire
    const u32 la = rdA + so, lb = rdB + so;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();
        if(threadIdx.x==0&&grp>=1&&grp+1<NGRP) {
          const int next=grp+1,stage=next&1;
          const u32 bb=bar+stage*8;
          asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],17920;" :: "r"(bb) : "memory");
          c2_linear_packet((u32)__cvta_generic_to_shared(wstage+stage*17920),wd,tile0,next,bb);
        }


      }
      const uint4 wq=lds128(wstage+(grp&1)*17920+tp*4096+c*512+lane*16);
      const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):
        c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20);
      u32 sgp;
      constexpr int kind=(MODE==1?SF60_KIND1:SF60_KIND2);
      if constexpr(kind==3) {
        // NTT2 layout (_ntt_repack): chunk c\'s rowA/rowB deltas at the sgp mask bits 4-9 / 20-25.
        // c 0,2,4: sx/sy/sz bits 4-9, 20-25. c 1,3,5: bits 10-15, 26-31. c 6/7: low nibbles at sx/sy bits 0-3, 16-19,
        // top two bits at sz bits 0-1, 16-17 (c 6) and 2-3, 18-19 (c 7). Same sgp bits as kinds 0..2.
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        static_assert(((PHASE_BASE(MODE)*16u+0x7600u)&0x83f0u)==0u,"NTT2 needs base = 32 mod 64");
        if (c < 6) {          // 1 LOP3 (+ 1 IMAD.HI = w >> 6 for odd c); bias in a register, mask immediate
          const u32 w0 = c < 2 ? sx : (c < 4 ? sy : sz);
          u32 w = w0;
          if (c & 1) asm("mul.hi.u32 %0, %1, 0x4000000;" : "=r"(w) : "r"(w0));
          asm("lop3.b32 %0, %1, 0x03f003f0, %2, 0xea;" : "=r"(sgp) : "r"(w), "r"(bias));
        } else {              // 2 LOP3 + 2 IMAD: (lo*16 + bias) + hi*(256 or 64), disjoint fields (no carries)
          const u32 lo = (c == 6 ? sx : sy) & 0x000f000fu;
          const u32 hi = sz & (c == 6 ? 0x00030003u : 0x000c000cu);
          u32 t;
          asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(t) : "r"(lo), "r"(bias));
          if (c == 6) asm("mad.lo.u32 %0, %1, 256, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
          else asm("mad.lo.u32 %0, %1, 64, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
        }
      } else if constexpr(kind==2) {
        const u32 spread=(q&0x00000fffu)*0x4010u;
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        asm volatile("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(sgp) : "r"(spread),"r"(bias));
      } else if constexpr(kind==1) {
        const u32 spread=((q&0x00000fffu)*0x4010u)&0x03f003f0u;
        sgp=spread+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      } else {
        const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
        sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      }
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) {
      // Every warp has consumed all B words. No cp.async may overwrite the slab before this barrier.
      __syncthreads();
      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, ntt_bn + h * 128);
      }
      cp_commit();
    }
    ntt_bn += CH * 128;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
  if(threadIdx.x==0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar+8) : "memory");
  }

#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)
          const long long r = (long long)nrp * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[nrp], p);
        }
      }
    }
  }
}

__device__ __forceinline__ void warp_packet_issue(u32 destination, u64 packet_address, u32 barrier) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _,[%0],4480;" :: "r"(barrier) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],4480,[%2];"
               :: "r"(destination), "l"(packet_address), "r"(barrier) : "memory");
}
__device__ __forceinline__ void warp_packet_begin(u32 destination, u64 packet_address, u32 barrier) {
  if ((threadIdx.x & 31) == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(barrier) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp(0xffffffffu);
  if ((threadIdx.x & 31) == 0) warp_packet_issue(destination, packet_address, barrier);
}
template <int MODE>
__device__ __noinline__ void cta_pass_tma4(
    const uint4* __restrict__ wp, const uint4* __restrict__ sp,
    const char* __restrict__ bsrc0, bool bl0, int bd0, const char* __restrict__ bsrc1, bool bl1, int bd1,
    int tp, int ks, char* sm, char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    float sc, int tau, int cnt, int base, int tg, int lane, int* qctr, int* qslot, int tri) {
  constexpr int NT=4,KS=1;
  const u64* packet_ctx = (const u64*)(sm + 2 * STAGE_MAX + 8);
  const u32 bar = (u32)packet_ctx[6] + (u32)(tp * 8);
  const u32 packet_destination = (u32)__cvta_generic_to_shared(sm + 32768 + tp * 4480);
  u64 packet_address = 0;
  if ((threadIdx.x & 31) == 0) {
    const int packet_tile = (int)(((u64)wp - packet_ctx[MODE == 1 ? 4 : 5]) >> 15);
    packet_address = packet_ctx[MODE == 1 ? 1 : 3] + (u64)(packet_tile >> 2) * 8 * 17920 + (u64)(packet_tile & 3) * 4480;
  }
  warp_packet_begin(packet_destination, packet_address, bar);
  constexpr int CPW = 64 / KS;
  constexpr int SUB = KS * NT * 1024;
  constexpr int STAGE_BYTES = CH * SUB;          // a stage holds CH consecutive 64-k chunks
  constexpr int NGRP = CPW / 8;
  const int g = lane >> 2, t = lane & 3;
  float acc[NT][4], acc2[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { acc[j][i] = 0.f; acc2[j][i] = 0.f; }
  }
#pragma unroll
  for (int k = 0; k < NSTAGE - 1; ++k) {
    if (bl0) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + h * SUB + bd0, bsrc0 + h * 128);
    }
    if (bl1) {
#pragma unroll
      for (int h = 0; h < CH; ++h) cp_b<MODE>(sm + h * SUB + bd1, bsrc1 + h * 128);
    }
    cp_commit();
  }

  char* const wstage=sm+32768+tp*4480;
  char* const sstage=wstage+4096;

  const int off0 = ((2 * t) ^ g) << 4, off1 = ((2 * t + 1) ^ g) << 4;
  // CH == 8 makes each group one stage; preserve the standalone\'s split-K/token strides.
  static_assert(CH == 8 && NSTAGE == 2 && NGRP * 8 == CPW, "ipm1 group loop assumes one 8-chunk stage per group");
  const u32 rd0 = (u32)__cvta_generic_to_shared(sm) + (u32)(ks * NT * 1024 + g * 128);
  const u32 rdA = rd0 + (u32)off0, rdB = rd0 + (u32)off1;
  const char* ntt_bn = bsrc0 + CH * 128;   // NTT4: B source of group grp + 1
  int claimed = 0;
  for (int grp = 0; grp < NGRP; ++grp) {
    // late binding of the CTA\'s next work item: take it from the queue at the start of the last group of this item
    if (qctr != nullptr && grp == NGRP - 1 && threadIdx.x == 0) claimed = atomicAdd(qctr, 1);   // result used after the loop
    const bool more = (grp + 1 < NGRP);
    c2_tma_wait(bar,grp&1);
    const char* sfp=sstage+lane*4;
    const u32 sx=*(const u32*)sfp,sy=*(const u32*)(sfp+128),sz=*(const u32*)(sfp+256);
    const u32 so = 0; // NT2T: one 16 KB B slab, reused only after all readers retire
    const u32 la = rdA + so, lb = rdB + so;
    uint4 pending_weight;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c == 0) {
        cp_wait<NSTAGE - 2>();
        __syncthreads();



      }
      if (c == 6) pending_weight = lds128(wstage + 7 * 512 + lane * 16);
      const uint4 wq = c == 7 ? pending_weight : lds128(wstage + c * 512 + lane * 16);
      const u32 q=c==0?sx:c==1?(sx>>12):c==2?((sx>>24)|(sy<<8)):
        c==3?(sy>>4):c==4?(sy>>16):c==5?((sy>>28)|(sz<<4)):c==6?(sz>>8):(sz>>20);
      u32 sgp;
      constexpr int kind=(MODE==1?SF60_KIND1:SF60_KIND2);
      if constexpr(kind==3) {
        // NTT2 layout (_ntt_repack): chunk c\'s rowA/rowB deltas at the sgp mask bits 4-9 / 20-25.
        // c 0,2,4: sx/sy/sz bits 4-9, 20-25. c 1,3,5: bits 10-15, 26-31. c 6/7: low nibbles at sx/sy bits 0-3, 16-19,
        // top two bits at sz bits 0-1, 16-17 (c 6) and 2-3, 18-19 (c 7). Same sgp bits as kinds 0..2.
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        static_assert(((PHASE_BASE(MODE)*16u+0x7600u)&0x83f0u)==0u,"NTT2 needs base = 32 mod 64");
        if (c < 6) {          // 1 LOP3 (+ 1 IMAD.HI = w >> 6 for odd c); bias in a register, mask immediate
          const u32 w0 = c < 2 ? sx : (c < 4 ? sy : sz);
          u32 w = w0;
          if (c & 1) asm("mul.hi.u32 %0, %1, 0x4000000;" : "=r"(w) : "r"(w0));
          asm("lop3.b32 %0, %1, 0x03f003f0, %2, 0xea;" : "=r"(sgp) : "r"(w), "r"(bias));
        } else {              // 2 LOP3 + 2 IMAD: (lo*16 + bias) + hi*(256 or 64), disjoint fields (no carries)
          const u32 lo = (c == 6 ? sx : sy) & 0x000f000fu;
          const u32 hi = sz & (c == 6 ? 0x00030003u : 0x000c000cu);
          u32 t;
          asm("mad.lo.u32 %0, %1, 16, %2;" : "=r"(t) : "r"(lo), "r"(bias));
          if (c == 6) asm("mad.lo.u32 %0, %1, 256, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
          else asm("mad.lo.u32 %0, %1, 64, %2;" : "=r"(sgp) : "r"(hi), "r"(t));
        }
      } else if constexpr(kind==2) {
        const u32 spread=(q&0x00000fffu)*0x4010u;
        const u32 bias=(PHASE_BASE(MODE)*16u+0x7600u)*0x10001u;
        asm volatile("lop3.b32 %0,%1,0x03f003f0,%2,0xea;" : "=r"(sgp) : "r"(spread),"r"(bias));
      } else if constexpr(kind==1) {
        const u32 spread=((q&0x00000fffu)*0x4010u)&0x03f003f0u;
        sgp=spread+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      } else {
        const u32 codes=prmt(q,q>>6,0x4440u)&0x003f003fu;
        sgp=codes*16u+((PHASE_BASE(MODE)*16u+0x7600u)*0x10001u);
      }
      u32 w4[4] = {wq.x, wq.y, wq.z, wq.w};
      if (c == 6 && more) {
        __syncwarp(0xffffffffu);
        if ((threadIdx.x & 31) == 0) {
          packet_address += 17920;
          warp_packet_issue(packet_destination, packet_address, bar);
        }
      }
// Decode two K=16 substeps, then stream one token fragment through both.
      // Each lds128 is still issued once. B live storage falls from 8*NT to 4
      // registers; decoded A grows by four. Accumulator operation order is unchanged.
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        u32 a0, a1, a2, a3, d0, d1, d2, d3;
        decode_word(w4[2 * pair], sgp, a0, a1, a2, a3);
        decode_word(w4[2 * pair + 1], sgp, d0, d1, d2, d3);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const uint4 bv = lds128s((pair == 0 ? la : lb) + (u32)(c * SUB + j * 1024));
          mma16816(acc[j], a0, a1, a2, a3, bv.x, bv.y);
          mma16816(acc2[j], d0, d1, d2, d3, bv.z, bv.w);
        }
      }
    }
    if (more) {
      // Every warp has consumed all B words. No cp.async may overwrite the slab before this barrier.
      __syncthreads();
      if (bl0) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd0, ntt_bn + h * 128);
      }
      if (bl1) {
#pragma unroll
        for (int h = 0; h < CH; ++h)
          cp_b<MODE>(sm + h * SUB + bd1, bsrc1 + (CH * (grp + 1) + h) * 128);
      }
      cp_commit();
    }
    ntt_bn += CH * 128;
  }
  if (qctr != nullptr && threadIdx.x == 0) *qslot = claimed;     // read by all threads after the CTA barrier that ends the item
  cp_wait<0>();
  __syncthreads();   // all warps done reading the stages
  if((threadIdx.x & 31)==0) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
  }

#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] += acc2[j][i];
  }
  if (KS > 1) {
    float* red = (float*)sm;   // [warp][lane][NT*4]
    const int warp = tp * KS + ks;
    if (ks > 0) {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[((warp * 32 + lane) * NT + j) * 4 + i] = acc[j][i];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int k2 = 1; k2 < KS; ++k2) {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[j][i] += red[(((warp + k2) * 32 + lane) * NT + j) * 4 + i];
      }
    }
    __syncthreads();
    if (ks > 0) return;
  }
  if (MODE == 1) {
    u16* inter = (u16*)outp;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        if (ti < cnt) {
          // baseline GEMM1 epilogue: BF16(BF16(acc) * BF16 global scale) for gate and up (sc = global scale * 2^8, the
          // accumulator holds the dot product * 2^-8, so the FP32 product of the two BF16 values is exact), then SwiGLU
          const float gt = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)));
          const float up = bf2f(f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc)));
          inter[(long long)(base + ti) * 4096 + 8 * tau + g] = (u16)f2bf(silu_mul(gt, up));
        }
      }
    }
  } else {
    u16* y = (u16*)outp;                     // GEMM2 output, materialised in BF16 as in the baseline
    const float n0 = bf2f(nw[16 * tau + g]), n1 = bf2f(nw[16 * tau + g + 8]);   // effective (1 + w), BF16
#pragma unroll
    for (int j = 0; j < NT; ++j) {
#pragma unroll
      for (int qq = 0; qq < 2; ++qq) {
        const int ti = tg + 8 * j + 2 * t + qq;
        // baseline GEMM2 epilogue: BF16(BF16(acc) * BF16 global scale), as in GEMM1
        const u32 yb0 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][qq])), sc)), yb1 = f2bf(__fmul_rn(bf2f(f2bf(acc[j][2 + qq])), sc));
        const float f0 = __fmul_rn(bf2f(yb0), n0), f1 = __fmul_rn(bf2f(yb1), n1);   // y * (1 + w) in FP32
        float p;
        if (tri) {
          // baseline finalize for M >= 32 (Triton): per adjacent column pair fma(f_even, f_even, f_odd^2 rounded).
          // Column c ^ 1 (same token) is held by lane ^ 4; the even-column lane forms the pair, the odd one adds 0.
          const float q0 = __fmul_rn(f0, f0), q1 = __fmul_rn(f1, f1);
          const float nq0 = __shfl_xor_sync(0xffffffffu, q0, 4), nq1 = __shfl_xor_sync(0xffffffffu, q1, 4);
          p = (g & 1) ? 0.f : __fadd_rn(__fmaf_rn(f0, f0, nq0), __fmaf_rn(f1, f1, nq1));
        } else {
          // baseline finalize for M < 32 (torch): every square rounded to FP32, no fused multiply-add
          p = __fadd_rn(__fmul_rn(f0, f0), __fmul_rn(f1, f1));
        }
        p += __shfl_xor_sync(0xffffffffu, p, 4);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (ti < cnt) {
          const int nrp = (int)nr_rp[base + ti];   // NR1: y and ss rows in pair order (t*8+s)
          const long long r = (long long)nrp * 4096 + 16 * tau + g;
          y[r] = (u16)yb0;
          y[r + 8] = (u16)yb1;
          if (g == 0) atomicAdd(&ss[nrp], p);
        }
      }
    }
  }
}
#endif
template <int MODE, int KS, int NT>
__device__ __forceinline__ void run_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int tg, int lane,
    int* qctr, int* qslot, int tri) {
  constexpr int CPW = 64 / KS;
  constexpr int NSEG = KS * NT * 64;
  // thread tid copies segments tid and tid+256 of the stage (segment = tile jt, row r, 16-byte part q)
  const char* bs[2] = {nullptr, nullptr};
  int bd[2] = {0, 0};
  bool bl[2] = {false, false};
#pragma unroll
  for (int u = 0; u < (NSEG > 128 ? 2 : 1); ++u) {
    const int us = tid + 128 * u;
    if (us < NSEG) {
      const int q = us & 7, r = (us >> 3) & 7, jt = us >> 6;
      const int j = jt % NT, kk = jt / NT;
      int idx = tg + 8 * j + r;
      idx = idx < cnt ? idx : cnt - 1;
      const long long row = (MODE == 1) ? (long long)(nr_rp[base + idx] >> 3) : (long long)(base + idx);   // NR1
      bs[u] = bin + row * 8192 + q * 16 + (long long)kk * CPW * 128;
      bd[u] = jt * 1024 + r * 128 + ((q ^ r) << 4);
      bl[u] = true;
    }
  }
  // NT is the actual pass choice, including NT1 experts inside NTMAX_=4.
  // Canonical scale pointers use lane>>2; original scale pointers use lane.
  if constexpr (KS == 1 && NT == 2) {
    cta_pass_tma2<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else if constexpr (KS == 1 && NT >= 3) {
    cta_pass_tma4<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
  } else {
#if NTMAX_ == 2
    if constexpr(KS==1&&NT==1) {
    cta_pass_tma<MODE>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
    } else
#endif
    {
    cta_pass<MODE, NT, KS>(wpo, spo, bs[0], bl[0], bd[0], bs[1], bl[1], bd[1], tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane, qctr, qslot, tri);
    }
  }
}

template <int MODE, int KS>
__device__ __forceinline__ void one_pass(
    const uint4* wp, const uint4* sp, const uint4* wpo, const uint4* spo,
    const char* bin, const int* row_tok, int tid, int tp, int ks,
    char* sm, char* wring_unused, char* outp, const u16* nw, float* ss, float sc, int tau, int cnt, int base, int p, int lane,
    int* qctr, int* qslot, int tri) {
  const int tg0 = 32 * p;
  const int ptok = min(32, cnt - tg0);          // tokens of this pass
  constexpr int NTCAP = KS == 1 ? 4 : 2;
  int t0 = 0;
  while (t0 < ptok) {
    const int tg = tg0 + t0;
    int nt = (ptok - t0 + 7) >> 3;
    nt = min(nt, NTCAP);
    if (!USE_NT3 && nt == 3) nt = 4;
    if (nt == 1) {
      run_pass<MODE, KS, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 2) {
      if constexpr (NTCAP >= 2)
        run_pass<MODE, KS, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else if (nt == 3) {
      if constexpr (NTCAP >= 3 && USE_NT3)
        run_pass<MODE, KS, 3>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    } else {
      if constexpr (NTCAP >= 3)
        run_pass<MODE, KS, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, sm, outp, nw, ss, sc, tau, cnt, base, tg, lane,
                         (t0 + 8 * nt >= ptok) ? qctr : nullptr, qslot, tri);
    }
    t0 += 8 * nt;
  }
}

// One work item of phase MODE (1 = gate/up projection, 2 = down projection) of the fused kernel. Returns the active
// expert index a of the item. Phase 2 first waits (acquire) until every phase-1 item of the same expert is done.
template <int MODE>
__device__ __forceinline__ int do_item(
    int item, int KS, const uint4* __restrict__ Wr, const uint4* __restrict__ Sr, const char* __restrict__ bin,
    const uint4* __restrict__ Wo, const uint4* __restrict__ So,
    char* __restrict__ outp, const u16* __restrict__ nw, float* __restrict__ ss,
    const ActInfo* s_info, int n_act, const int* __restrict__ row_tok, const int* done, int local_start,
    char* smem_all, int tid, int lane, int warp, int* qctr, int* qslot, int tri) {
  constexpr int NTILES = MODE == 1 ? 512 : 256;
  const int TPI = NWARPS_ / KS;
  const int ipe = NTILES / TPI;            // items per (expert, pass)
  const int tp = warp / KS, ks = warp % KS;
  const int ps = item / ipe;
  const int gi = item % ipe;
  // expert whose pass range contains ps: largest a with s_cp[a] <= ps
#if FC_ON
  const int a = ps;
  const int p = 0;
#else
  int lo = 0, hi = n_act - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_info[mid].cp <= ps) lo = mid; else hi = mid - 1;
  }
  const int a = lo;
  const int p = ps - s_info[a].cp;
#endif
  const int tau = gi * TPI + tp;
  const int e = local_start + s_info[a].e;
  const int cnt = s_info[a].cnt, base = s_info[a].base;
  // Keep both layouts until run_pass knows the actual NT. All global offsets
  // stay 64-bit; only shared-memory addresses are narrowed to u32.
  const unsigned long long tile = (unsigned long long)e * NTILES + tau;
  const uint4* wp = Wr + tile * (64 * 32) + lane;
  const uint4* sp = Sr + tile * (8 * 32) + (lane >> 2);
  const uint4* wpo = Wo + tile * (64 * 32) + lane;
  const uint4* spo = So + tile * (8 * 32) + lane;
  const float sc = (MODE == 1) ? s_info[a].sc1 : s_info[a].sc2;
#if NTMAX_ == 2
  if(KS==1&&cnt<=8)c2_tma_begin<MODE>(smem_all,wpo);
#endif
  if (MODE == 2) {
    // The only data this phase reads that is written inside this kernel are the rows of inter[] of expert a. Every
    // phase-1 item of expert a adds its tile count to done[a] with a release after its stores; 512 tiles per pass.
    if (tid == 0) {
#if FC_ON
      const int target = 512;
#else
      const int target = (s_info[a + 1].cp - s_info[a].cp) * 512;
#endif
      while (ld_acquire(done + a) < target) __nanosleep(64);
    }
    __syncthreads();
  }
#if KS_ALL
  if (KS == 1)
    one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else if (KS == 2)
    one_pass<MODE, 2>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
  else
    one_pass<MODE, 4>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#else
  one_pass<MODE, 1>(wp, sp, wpo, spo, bin, row_tok, tid, tp, ks, smem_all, nullptr, outp, nw, ss, sc, tau, cnt, base, p, lane, qctr, qslot, tri);
#endif
  return a;
}

// Persistent kernel: phase 1 (all gemm1 items) and phase 2 (all gemm2 items) form one numbered list of items g in
// [0, total1 + total2), phase-1 items first. CTAs b < qoff (static; the host uses qoff > 0 only when the occupancy API
// says the whole grid is co-resident) start with item b; every other item is qoff + a value of one global atomic
// counter, handed out in increasing order (CTAs b >= qoff take their first item after the dependency wait; every CTA
// takes its next item at the last group of its current one). qoff = 0 is the base\'s queue-only mode. Deadlock freedom:
// a phase-2 item waits only for phase-1 items, which have smaller numbers: static ones are owned from the start by
// co-resident CTAs, counter ones were handed out earlier to running CTAs; a CTA claims its next item only after its
// current item has passed its wait.
extern "C" __global__ void __launch_bounds__(32 * NWARPS_, MINB_)
fused_kernel(const uint4* W1, const uint4* S1, const char* x, char* inter,
             const uint4* W2, const uint4* S2, char* y, const u16* nw, float* ss,
             int* meta, int local_start, int M, const int* ids, int local_count,
             const uint4* W1o, const uint4* S1o, const uint4* W2o, const uint4* S2o,
             const float* gs1, const float* gs2, int qoff
#if NTMAX_ == 2
             ,const void* tmw1,const void* tms1,const void* tmw2,const void* tms2
#endif
             ) {
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  // SW128 pattern base offset zero requires actual 1024-byte alignment.
  extern __shared__ __align__(1024) char smem_all[];
  int* s_next = (int*)(smem_all + NSTAGE * STAGE_MAX);   // work-queue slots 0 and 1
  ActInfo* s_info = (ActInfo*)(smem_all + NSTAGE * STAGE_MAX + 64);
#if NTMAX_ == 2
  __shared__ __align__(8) u64 c2_prefetch_barriers[4];
  if(tid==0) {
    u64* ctx=(u64*)(smem_all+2*STAGE_MAX+8);
    ctx[6]=(u64)(u32)__cvta_generic_to_shared(c2_prefetch_barriers);
    ctx[0]=(u64)tmw1;ctx[1]=(u64)tms1;ctx[2]=(u64)tmw2;ctx[3]=(u64)tms2;
    ctx[4]=(u64)W1o;ctx[5]=(u64)W2o;
  }
#endif

#if FC_ON
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // NR1: this kernel is the call\'s first launch (plain, no dependency wait). Warp 0 rebuilds route_kernel\'s table
  // (same counts, order, row and pass offsets, BF16-rounded scales) and the row -> pair map from topk_ids and the
  // prepared global scales; identical in every CTA. Host dispatch guarantees M <= 32 and local_count <= 32.
  if (M > 32 || local_count > 32) asm volatile("trap;");
  int n_act;
  if (warp == 0) {
    const unsigned FULL = 0xffffffffu;
    int ev[8];
    {
      int4 q0 = make_int4(-1, -1, -1, -1), q1 = q0;
      if (lane < M) { q0 = __ldg((const int4*)(ids + lane * 8)); q1 = __ldg((const int4*)(ids + lane * 8 + 4)); }
      ev[0] = q0.x; ev[1] = q0.y; ev[2] = q0.z; ev[3] = q0.w; ev[4] = q1.x; ev[5] = q1.y; ev[6] = q1.z; ev[7] = q1.w;
    }
    float g1 = 0.f, g2 = 0.f;
    if (lane < local_count) { g1 = __ldg(gs1 + local_start + lane); g2 = __ldg(gs2 + local_start + lane); }
    u32 tm = 0u;                         // local experts of token `lane`
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = ev[s] - local_start;
      const bool ok = (unsigned)e < (unsigned)local_count;
      ev[s] = ok ? e : -1;
      tm |= ok ? (1u << (e & 31)) : 0u;
    }
    u32 em = tm;                         // 32x32 bit transpose: lane e gets the tokens of local expert e
#pragma unroll
    for (int w = 16; w >= 1; w >>= 1) {
      const u32 m = (w == 16) ? 0x0000FFFFu : (w == 8) ? 0x00FF00FFu : (w == 4) ? 0x0F0F0F0Fu : (w == 2) ? 0x33333333u : 0x55555555u;
      const u32 o = __shfl_xor_sync(FULL, em, w);
      em = (lane & w) ? ((em & ~m) | ((o >> w) & m)) : ((em & m) | ((o << w) & ~m));
    }
    const int c = __popc(em);            // tokens of expert `lane` (0 for lane >= local_count)
    // v2 rank by ballots over the count bit-planes (counts <= M <= 32; one 32-token pass per active expert). route\'s
    // order: count descending, ties by lower index; `before` = the experts ahead of this lane\'s expert.
    const u32 lt = (1u << lane) - 1u;
    u32 ck[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) ck[k] = __ballot_sync(FULL, (c >> k) & 1);
    const u32 act = __ballot_sync(FULL, c > 0);
    u32 gt = 0u, eq = 0xffffffffu;
#pragma unroll
    for (int k = 5; k >= 0; --k) {
      const u32 mk = 0u - (u32)((c >> k) & 1);   // all ones if this lane\'s count has bit k
      gt |= eq & ck[k] & ~mk;                    // equal higher bits, they have bit k and this lane not: larger count
      eq &= ~(ck[k] ^ mk);
    }
    const u32 before = gt | (eq & act & lt);   // larger count, or equal count and lower expert index
    const int a = __popc(before);            // sorted position = pass offset (one pass per expert)
    int base = 0, tot = 0;                   // row offset; total rows
#pragma unroll
    for (int k = 0; k < 6; ++k) { base += __popc(before & ck[k]) << k; tot += __popc(ck[k]) << k; }
    const int n = __popc(act);
    if (c > 0) {
      ActInfo ai; ai.e = lane; ai.cnt = c; ai.base = base; ai.cp = a;
      ai.sc1 = bf2f(f2bf(g1)) * 256.f; ai.sc2 = bf2f(f2bf(g2)) * 256.f; ai.pad0 = 0; ai.pad1 = 0;
      s_info[a] = ai;
    }
    if (lane == 0) {                     // sentinel after the last active expert: total rows and passes
      ActInfo sn; sn.e = 0; sn.cnt = 0; sn.base = tot; sn.cp = n; sn.sc1 = 0.f; sn.sc2 = 0.f; sn.pad0 = 0; sn.pad1 = 0;
      s_info[n] = sn;
      nr_n = n;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {        // row of (token lane, slot s) = base of its expert + earlier tokens of that expert
      const int e = ev[s];
      const u32 me = __shfl_sync(FULL, em, e & 31);
      const int be = __shfl_sync(FULL, base, e & 31);
      nr_rp[e >= 0 ? be + __popc(me & lt) : 256 + lane] = (unsigned short)(lane * 8 + s);   // v3: scratch row if not local
    }
  }
  __syncthreads();
  n_act = nr_n;
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (NWARPS_ / KS1));
  const int total2 = npass_total * (256 / (NWARPS_ / KS2));
  const int total = total1 + total2;
  int item = (int)blockIdx.x;      // static CTAs (blockIdx.x < qoff) start with item blockIdx.x
  if (item < qoff && item < total) {   // L2 prefetch of the first PF_GROUPS groups this warp reads in that item (layout as run_pass)
    const bool p1 = item < total1; const int KS = p1 ? KS1 : KS2; const int NTILES = p1 ? 512 : 256;
    const int it = p1 ? item : item - total1; const int TPI = NWARPS_ / KS, ipe = NTILES / TPI; const int tp = warp / KS, ks = warp % KS;
    const int ps = it / ipe, gi = it % ipe;
    const int lo = ps;
    const int p = 0; const int tau = gi * TPI + tp;
    const unsigned long long tile = (unsigned long long)(local_start + s_info[lo].e) * NTILES + tau;
    const int ptok = min(32, s_info[lo].cnt - 32 * p);
    const int ntcap = (KS == 4 ? 2 : 4) < NTMAX_ ? (KS == 4 ? 2 : 4) : NTMAX_;
    const bool rs = KS == 1 && min((ptok + 7) >> 3, ntcap) >= 2; const int CPW = 64 / KS, NGRP = CPW / 8;
    if(rs) {
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
    } else {
    const char* packet=(const char*)(p1?tmw1:tmw2)+(tile>>2)*8*17920;
    for(int group=0;group<PF_GROUPS&&group<8;++group) {
      const uint4* wb=(const uint4*)(packet+group*17920+(tile&3)*4096);
      const uint4* sb=(const uint4*)(packet+group*17920+16384+(tile&3)*384);
#pragma unroll
      for(int k=0;k<4;++k)pdl_prefetch(wb+k*64+lane*2);
      if(lane<12)pdl_prefetch(sb+lane*2);
    }
    }
  }
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs (NR1: no griddepcontrol.wait, this kernel is the call\'s first launch)
  // PDL_A_FUSED_PROLOGUE_END
  int* counter = meta + NR_CTR;     // NR1: persistent; zero before every call (prepare, then each call\'s combine)
  int* done = meta + NR_DONE;
  const int* row_tok = nullptr;      // NR1: B rows map through nr_rp in shared memory
  if ((int)blockIdx.x >= qoff) {     // queue CTAs take their first item from the counter
    if (tid == 0) s_next[0] = atomicAdd(counter, 1);
    __syncthreads();
    item = s_next[0] + qoff;
  }
#else
  // PDL_A_FUSED_PROLOGUE_BEGIN
  // Only original inputs and immutable weights. No meta/counter/workspace reads here.
  // One warp/CTA hints the first eight K chunks of one tile, plus its first scale group.
  if (warp == 0) {
    const int P = M * 8;
    const int e = ids[blockIdx.x % P];
    if ((unsigned)(e - local_start) < (unsigned)local_count && (lane & 7) == 0) {
      const int tau = (blockIdx.x / P) % 512;
      const uint4* wp = W1 + ((unsigned long long)e * 512 + tau) * (64 * 32) + lane;
      const uint4* sp = S1 + ((unsigned long long)e * 512 + tau) * (8 * 32) + lane;
#pragma unroll
      for (int k = 0; k < 8; ++k) pdl_prefetch(wp + k * 32);
      pdl_prefetch(sp);
    }
  }
  pdl_wait();  // PDL_A_FUSED_WAIT: before first route metadata/counter access
  pdl_launch();  // PDL_A_FUSED_TRIGGER: all CTAs, including those with no queue work
  // PDL_A_FUSED_PROLOGUE_END
  const ActInfo* ginfo = (const ActInfo*)(meta + META_INFO);
  int* counter = meta + 1;
  int* done = meta + META_DONE;
  if (tid == 0) s_next[0] = atomicAdd(counter, 1);       // first item of this CTA
  const int n_act = pdl_load_i(meta);                    // written by route_kernel in this call
  for (int i = tid; i <= n_act; i += blockDim.x) s_info[i] = pdl_info(ginfo + i);
  __syncthreads();
  const int tri = M >= 32;     // the baseline finalizes M >= 32 tokens with Triton, fewer with torch (sum-of-squares form)
  const int* row_tok = meta + META_POS + M * 8;
  const int npass_total = s_info[n_act].cp;
  int KS1 = 1, KS2 = 1;
#if KS_ALL
  {
    const int T1 = npass_total * 512, T2 = npass_total * 256;
    KS1 = T1 >= KT1 ? 1 : (T1 >= KT2 ? 2 : 4);
    KS2 = T2 >= KT1 ? 1 : (T2 >= KT2 ? 2 : 4);
    if (s_info[0].cnt > KMAXC) { KS1 = 1; KS2 = 1; }
  }
#endif
  const int total1 = npass_total * (512 / (NWARPS_ / KS1));
  const int total2 = npass_total * (256 / (NWARPS_ / KS2));
  const int total = total1 + total2;
  int item = s_next[0];
#endif
  int par = 1;
  while (item < total) {
    int a = -1;
    if (item < total1)
      a = do_item<1>(item, KS1, W1, S1, x, W1o, S1o, inter, nullptr, nullptr, s_info, n_act, row_tok, done, local_start,
                     smem_all, tid, lane, warp, counter, s_next + par, tri);
    else
      do_item<2>(item - total1, KS2, W2, S2, inter, W2o, S2o, y, nw, ss, s_info, n_act, row_tok, done, local_start,
                 smem_all, tid, lane, warp, counter, s_next + par, tri);
    __syncthreads();
    if (a >= 0 && tid == 0) red_release_add(done + a, NWARPS_ / KS1);   // all of the CTA\'s stores to inter[] precede this
    item = s_next[par] + (FC_ON ? qoff : 0);
    par ^= 1;
  }
}

extern "C" __global__ void __launch_bounds__(256)
combine_kernel(const u16* __restrict__ y, float* __restrict__ ss, int* __restrict__ meta,
               const float* __restrict__ tw, const u16* __restrict__ nw, u16* __restrict__ out, int M,
               const int* __restrict__ ids, int local_start, int local_count) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  // NR1: no pos[]; y and ss rows of token t are t*8+s
  float wv[16];
  {
    const uint4* wp = (const uint4*)(nw + tid * 16);
    const uint4 a = pdl_load_u4(wp), b = pdl_load_u4(wp + 1);
    const u32 wr_[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { wv[2 * i] = bf2f(wr_[i] & 0xffffu); wv[2 * i + 1] = bf2f(wr_[i] >> 16); }
  }
  // PDL_A_COMBINE_PROLOGUE_BEGIN
  float slot_w[8];
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[0]), "=f"(slot_w[1]), "=f"(slot_w[2]), "=f"(slot_w[3])
      : "l"(tw + t * 8) : "memory");
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
      : "=f"(slot_w[4]), "=f"(slot_w[5]), "=f"(slot_w[6]), "=f"(slot_w[7])
      : "l"(tw + t * 8 + 4) : "memory");
  // NR1: live slots from topk_ids (call input) before the wait; y and ss rows are pair-indexed (t*8+s)
  int rr[8];
  {
    int4 p0, p1;
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p0.x), "=r"(p0.y), "=r"(p0.z), "=r"(p0.w) : "l"(ids + t * 8) : "memory");
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(p1.x), "=r"(p1.y), "=r"(p1.z), "=r"(p1.w) : "l"(ids + t * 8 + 4) : "memory");
    const int pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
    for (int s = 0; s < 8; ++s) rr[s] = ((unsigned)(pv[s] - local_start) < (unsigned)local_count) ? t * 8 + s : -1;
  }
  if (M == 0x7fffffff) asm volatile("trap;");   // cmb3 order point: the pos loads stay before griddepcontrol.wait
  pdl_wait();  // PDL_A_COMBINE_WAIT: before pos[], ss[] or y[] reads
  // PDL_A_COMBINE_PROLOGUE_END
  uint4 ya[8], yb[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    ya[s] = make_uint4(0u, 0u, 0u, 0u); yb[s] = ya[s];
    if (rr[s] >= 0) {
      const uint4* yp = (const uint4*)(y + (long long)rr[s] * 4096 + tid * 16);
      ya[s] = pdl_load_u4(yp); yb[s] = pdl_load_u4(yp + 1);
    }
  }
  float ssv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) ssv[s] = (rr[s] >= 0) ? pdl_load_f(ss + rr[s]) : 0.f;
  float acc[16];
  if (M >= 32) {
    // Triton path of the baseline (M >= 32 tokens): acc = fma(u, topk_weight, acc) over the live slots in slot order
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (rr[s] >= 0) {
        const float inv = rsqrtf(__fadd_rn(__fmul_rn(ssv[s], 1.f / 4096.f), 1e-8f));
        const float sw = slot_w[s];
        const u32 yr[8] = {ya[s].x, ya[s].y, ya[s].z, ya[s].w, yb[s].x, yb[s].y, yb[s].z, yb[s].w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }
    }
  } else {
    // torch path of the baseline (M < 32 tokens): v_s = (f * inv) * topk_weight rounded, 0 for a slot of another
    // rank; out = ((v0 + v4) + (v1 + v5)) + (v2 + v6)) + (v3 + v7), the order of torch\'s sum over the 8 slots
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v[2][16];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = k + 4 * h;
#pragma unroll
        for (int i = 0; i < 16; ++i) v[h][i] = 0.f;
        if (rr[s] >= 0) {
          const float inv = rsqrtf(__fadd_rn(__fmul_rn(ssv[s], 1.f / 4096.f), 1e-8f));
          const float sw = slot_w[s];
          const u32 yr[8] = {ya[s].x, ya[s].y, ya[s].z, ya[s].w, yb[s].x, yb[s].y, yb[s].z, yb[s].w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v[h][2 * i] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw);
            v[h][2 * i + 1] = __fmul_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float pr = __fadd_rn(v[0][i], v[1][i]);
        acc[i] = (k == 0) ? pr : __fadd_rn(acc[i], pr);
      }
    }
  }
  uint4 o[2];
  u32* op = (u32*)o;
#pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = f2bf(acc[2 * i]) | (f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = (uint4*)(out + (long long)t * 4096 + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
  // NR1 cross-call state (the fused grid is complete: pdl_wait above). Every thread of this CTA loaded its 8 ss
  // values before this barrier; then the CTA zeroes them (non-local slots were never written and stay zero) and
  // CTA 0 resets the queue counter and done[]. The next call\'s fused kernel is a plain launch after this grid.
  __syncthreads();
  if (tid < 8) ss[t * 8 + tid] = 0.f;
  if (t == 0 && tid >= 32 && tid < 64) meta[NR_DONE + tid - 32] = 0;
  if (t == 0 && tid == 64) meta[NR_CTR] = 0;
}
'''
_WP_ADDR_SOURCE_SHA256 = "767985efb0ebb413b92c0db434c9be1c1d4e0f067e8cee4b43c5cc6722f52f63"
if _wp_addr_hashlib.sha256(_WP_ADDR_SRC.encode()).hexdigest() != _WP_ADDR_SOURCE_SHA256:
    raise RuntimeError("Frozen whole-packet address source changed")
_WP_ADDR_MODS = {}
_wp_addr_prepare_parent = prepare
_wp_addr_kernel_parent = kernel_fn


class _WarpPacketAddrMod(_WarpPrefillMod):
    pass


def prepare(weights):
    state = _wp_addr_prepare_parent(weights)
    variant = state.get("_directpass_variant")
    if variant is not None:
        original, parent_module = variant
        if not isinstance(parent_module, _WarpPrefillMod):
            raise RuntimeError("Require measured two-chunk prefill module ancestry")
        device = weights["w13"].device
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        prefix, bases = _nr_prefix("l16p", original)
        if "#define FC_ON 1\n" not in prefix:
            raise RuntimeError("Require original NR1 publication")
        key = (device_index, bases)
        bank_variant = (state["_nt4s_variant"][0], _DIRECTPASS_MODS[key])
        if key not in _WP_ADDR_MODS:
            prefix += "#define SF60_KIND1 3\n#define SF60_KIND2 3\n"
            _WP_ADDR_MODS[key] = _WarpPacketAddrMod(prefix + _WP_ADDR_SRC, device_index, 128, _L16P_SMEM)
        state["_wp_addr_control_variant"] = bank_variant
        state["_wp_addr_parent_variant"] = variant
        state["_directpass_variant"] = (original, _WP_ADDR_MODS[key])
        state["_wp_addr_variant"] = state["_directpass_variant"]
    return state


def kernel_fn(data, state):
    if state.get("_wp_addr_off", False) and state.get("_wp_addr_control_variant") is not None:
        control = dict(state)
        control["_directpass_variant"] = state["_wp_addr_control_variant"]
        return _wp_addr_kernel_parent(data, control)
    return _wp_addr_kernel_parent(data, state)


import hashlib as _count_packet_hashlib


_COUNT_PACKET_SOURCE_SHA = 'a2434c08c314190a6cc0dcb053bcef28af695fef292f25e4a6d9b86d0c18a03a'
_COUNT_PACKET_EDITS = (('''rs) {
    const uint4* wb = rs ? (p1 ? W1 : W2) + tile * 2048 : (p1 ? W1o : W2o) + tile * 2048 + ks * CPW * 32;
    const uint4* sb = rs ? (p1 ? S1 : S2) + tile * 256 : (p1 ? S1o : S2o) + tile * 256 + ks * NGRP * 32;
    for (int g = 0; g < PF_GROUPS && g < NGRP; ++g) {
#pragma unroll
      for (int k = 0; k < 4; ++k) pdl_prefetch(wb + g * 256 + k * 64 + lane * 2);
      if (lane < 16) pdl_prefetch(sb + g * 32 + lane * 2);
    }
    } else''', '!rs)'), ('''  if (warp == 0) {
    const unsigned FULL = 0xffffffffu;
    int ev[8];
    {
      int4 q0 = make_int4(-1, -1, -1, -1), q1 = q0;
      if (lane < M) { q0 = __ldg((const int4*)(ids + lane * 8)); q1 = __ldg((const int4*)(ids + lane * 8 + 4)); }
      ev[0] = q0.x; ev[1] = q0.y; ev[2] = q0.z; ev[3] = q0.w; ev[4] = q1.x; ev[5] = q1.y; ev[6] = q1.z; ev[7] = q1.w;
    }
    float g1 = 0.f, g2 = 0.f;
    if (lane < local_count) { g1 = __ldg(gs1 + local_start + lane); g2 = __ldg(gs2 + local_start + lane); }
    u32 tm = 0u;                         // local experts of token `lane`
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = ev[s] - local_start;
      const bool ok = (unsigned)e < (unsigned)local_count;
      ev[s] = ok ? e : -1;
      tm |= ok ? (1u << (e & 31)) : 0u;
    }
    u32 em = tm;                         // 32x32 bit transpose: lane e gets the tokens of local expert e
#pragma unroll
    for (int w = 16; w >= 1; w >>= 1) {
      const u32 m = (w == 16) ? 0x0000FFFFu : (w == 8) ? 0x00FF00FFu : (w == 4) ? 0x0F0F0F0Fu : (w == 2) ? 0x33333333u : 0x55555555u;
      const u32 o = __shfl_xor_sync(FULL, em, w);
      em = (lane & w) ? ((em & ~m) | ((o >> w) & m)) : ((em & m) | ((o << w) & ~m));
   ''', '''#if NWARPS_ != 4
#error NR1_count_warps_requires_four_warps
#endif
  volatile u32* nr_cw_scratch = (volatile u32*)s_info;
  {
    int2 nr_cw_ids = make_int2(-1, -1);
    if (lane < M) nr_cw_ids = __ldg((const int2*)(ids + lane * 8 + warp * 2));
    int nr_cw_first = nr_cw_ids.x - local_start;
    int nr_cw_second = nr_cw_ids.y - local_start;
    if ((unsigned)nr_cw_first >= (unsigned)local_count) nr_cw_first = -1;
    if ((unsigned)nr_cw_second >= (unsigned)local_count) nr_cw_second = -1;
    nr_cw_scratch[128 + tid] = (u32)(nr_cw_first + 1) | ((u32)(nr_cw_second + 1) << 8);
    u32 nr_cw_mask = (nr_cw_first >= 0 ? 1u << nr_cw_first : 0u)
                   | (nr_cw_second >= 0 ? 1u << nr_cw_second : 0u);
#pragma unroll
    for (int width = 16; width >= 1; width >>= 1) {
      const u32 stripe = width == 16 ? 0x0000ffffu : width == 8 ? 0x00ff00ffu
                       : width == 4 ? 0x0f0f0f0fu : width == 2 ? 0x33333333u : 0x55555555u;
      const u32 partner = __shfl_xor_sync(0xffffffffu, nr_cw_mask, width);
      nr_cw_mask = (lane & width) ? ((nr_cw_mask & ~stripe) | ((partner >> width) & stripe))
                                : ((nr_cw_mask & stripe) | ((partner << width) & ~stripe));
    }
    nr_cw_scratch[tid] = nr_cw_mask;
  }
  __syncthreads();
  if (warp == 0) {
    const unsigned FULL = 0xffffffffu;
    int ev[8];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const u32 encoded = nr_cw_scratch[128 + pair * 32 + lane];
      ev[2 * pair] = (int)(encoded & 255u) - 1;
      ev[2 * pair + 1] = (int)((encoded >> 8) & 255u) - 1;
    }
    u32 em = nr_cw_scratch[lane] | nr_cw_scratch[32 + lane]
           | nr_cw_scratch[64 + lane] | nr_cw_scratch[96 + lane];
    __syncwarp(FULL);
    float g1 = 0.f, g2 = 0.f;
    if (lane < local_count) { g1 = __ldg(gs1 + local_start + lane); g2 = __ldg(gs2 + local_start + lane);'''))
_COUNT_PACKET_MODS = {}
_count_packet_prepare_parent = prepare


def _count_packet_source(source):
    if _count_packet_hashlib.sha256(source.encode()).hexdigest() != '767985efb0ebb413b92c0db434c9be1c1d4e0f067e8cee4b43c5cc6722f52f63':
        raise RuntimeError('Require exact whole4480/address/c6-prefill source')
    for original, changed in _COUNT_PACKET_EDITS:
        if source.count(original) != 1:
            raise RuntimeError('Frozen count/consumed-hint anchor changed')
        source = source.replace(original, changed, 1)
    if _count_packet_hashlib.sha256(source.encode()).hexdigest() != _COUNT_PACKET_SOURCE_SHA:
        raise RuntimeError('Frozen NR1 count/whole-packet/consumed-hint source changed')
    return source


_COUNT_PACKET_SRC = _count_packet_source(_WP_ADDR_SRC)


class _CountPacketMod(_WarpPacketAddrMod):
    pass


def prepare(weights):
    state = _count_packet_prepare_parent(weights)
    variant = state.get('_directpass_variant')
    if variant is not None:
        original, parent_module = variant
        if not isinstance(parent_module, _WarpPrefillMod):
            raise RuntimeError('Require original private-packet prefill launch/context')
        device = weights['w13'].device
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        prefix, bases = _nr_prefix('l16p', original)
        if '#define FC_ON 1\n' not in prefix or '#define NWARPS_ 4\n' not in prefix:
            raise RuntimeError('Require original four-warp NR1 metadata layout')
        key = (device_index, bases)
        if key not in _COUNT_PACKET_MODS:
            prefix += '#define SF60_KIND1 3\n#define SF60_KIND2 3\n'
            _COUNT_PACKET_MODS[key] = _CountPacketMod(prefix + _COUNT_PACKET_SRC, device_index, 128, _L16P_SMEM)
        state['_directpass_variant'] = (original, _COUNT_PACKET_MODS[key])
        state['_wp_addr_variant'] = state['_directpass_variant']
        state['_count_packet_variant'] = state['_directpass_variant']
    return state


import hashlib as _gp2_factor_hashlib
import types as _gp2_factor_types


_GP2_FACTOR_PARENT_SOURCE_SHA = '3f5fbd374cfdfa635a12c02cfea24450401a2a42aa88af5bc5cc04d1fffb4e3f'
_GP2_FACTOR_MODS = {}
_GP2_FACTOR_GEMMS = {}
_GP2_FACTOR_EDITS = (('''      const float inv = partial_inv[s], sw = slot_w[s];
      const uint4 a = py[s][0], b = py[s][1];
      const u32 yr[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
        acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
      }''', '''      const float inv = partial_inv[s], sw = slot_w[s];
      const float factor = __fmul_rn(inv, sw);
      const u32 factor_exponent = __float_as_uint(factor) & 0x7f800000u;
      const bool factor_safe = factor_exponent > 0u && factor_exponent < 0x7f800000u;
      const uint4 a = py[s][0], b = py[s][1];
      const u32 yr[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
      if (factor_safe) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), factor, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), factor, acc[2 * i + 1]);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc[2 * i] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] & 0xffffu), wv[2 * i]), inv), sw, acc[2 * i]);
          acc[2 * i + 1] = __fmaf_rn(__fmul_rn(__fmul_rn(bf2f(yr[i] >> 16), wv[2 * i + 1]), inv), sw, acc[2 * i + 1]);
        }
      }'''),)


def _gp2_factor_source(source):
    if _gp2_factor_hashlib.sha256(source.encode()).hexdigest() != _GP2_FACTOR_PARENT_SOURCE_SHA:
        raise RuntimeError('GP2 factor requires the actual scored GP2 source')
    for original, changed in _GP2_FACTOR_EDITS:
        if source.count(original) != 1:
            raise RuntimeError('GP2 combine factor anchor changed')
        source = source.replace(original, changed, 1)
    return source


_gp2_factor_prepare_bank = prepare
_gp2_factor_kernel_bank = kernel_fn


def prepare(weights):
    state = _gp2_factor_prepare_bank(weights)
    substate = state.get('_gp2d')
    if substate is None:
        return state
    device = weights['w13'].device
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    namespace = _gp2d_ns()
    key = (device_index,) + _GP2D_KEY
    if key not in _GP2_FACTOR_MODS:
        source = _gp2_factor_source(namespace['_mb_source'](_GP2D_KEY))
        cubin = namespace['_cupy_compiler'].compile_using_nvrtc(source, options=namespace['_MB_OPTS'])[0]
        module = namespace['_MBMod'](cubin, device_index, _GP2D_KEY)
        _GP2_FACTOR_MODS[key] = module
        copied_globals = dict(namespace)
        copied_globals['_mb_module'] = lambda requested_device, requested_key: _GP2_FACTOR_MODS[(requested_device,) + requested_key]
        original = namespace['_mb_gemms']
        _GP2_FACTOR_GEMMS[key] = _gp2_factor_types.FunctionType(
            original.__code__, copied_globals, original.__name__, original.__defaults__, original.__closure__)
    state['_gp2_factor'] = (_GP2_FACTOR_MODS[key], _GP2_FACTOR_GEMMS[key])
    return state


def kernel_fn(data, state):
    variant = state.get('_gp2_factor') if isinstance(state, dict) and not state.get('_gp2_factor_off', False) else None
    substate = state.get('_gp2d') if isinstance(state, dict) and not state.get('_gp2d_off', False) else None
    if variant is None or not _gp2d_ok(data, substate):
        return _gp2_factor_kernel_bank(data, state)
    hidden = data['hidden_states']
    tokens = hidden.shape[0]
    pairs = tokens * 8
    metadata = torch.empty(8 + 257 * 8 + 264 + 2 * pairs, dtype=torch.int32, device=hidden.device)
    squares = torch.empty((pairs, 256), dtype=torch.float32, device=hidden.device)
    substate['_gp2']['cur'] = (data['topk_ids'], substate['_ls'], tokens)
    return variant[1](hidden, data['topk_weights'], metadata, squares, substate, _GP2D_KEY)
