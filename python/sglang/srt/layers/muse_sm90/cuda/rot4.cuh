// rot4.cuh: the NVFP4 decode of the v2 "rot4" weight encoding (E2M1 codes; the block scales as E5M3 bytes),
// A weight word holds 8 E2M1 codes placed so that 4 masks, shifts and rotates put each code's bits
// in a bf16's sign / exponent / mantissa; one bf16x2 multiply by the scale pair then gives two A-fragment values
// (x 2^-7: the accumulator is scaled back by 2^7 with the global scale). Exact: every weight is checked at prepare.
//
// Derived from bigboateng's implementation (https://github.com/operatorstack/open-kernel-challenge-solutions),
// MIT License:
//
// Copyright (c) 2026 bigboateng
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// v2 scale word [g_lo(r), g_hi(r), g_lo(r + 8), g_hi(r + 8)] (E5M3) -> bf16x2 pair registers [s(r) | s(r + 8)]
__device__ __forceinline__ void scale_pairs(u32 w, u32& se, u32& so) {
  asm("{ .reg .b32 t; and.b32 t, %2, 0x00FF00FF; mad.lo.u32 %0, t, 16, 0x70007000;"
      " and.b32 t, %2, 0xFF00FF00; shr.u32 t, t, 4; or.b32 %1, t, 0x70007000; }"
      : "=r"(se), "=r"(so)
      : "r"(w));
}
// rot4: word j of rows r (w) and r + 8 (w8) -> the A fragments of k16 steps 2j (o0..o3) and 2j + 1 (o4..o7)
__device__ __forceinline__ void dec_rot4(u32 w, u32 w8, u32 sp, u32 (&o)[8]) {
  asm("{ .reg .b32 t, w10, a4, a6, r2; .reg .b16 sl, sh; .reg .b32 s0, s1;\n"
      "mov.b32 {sl, sh}, %10; mov.b32 s0, {sl, sl}; mov.b32 s1, {sh, sh};\n"
      "shf.l.wrap.b32 w10, %8, %8, 10; shl.b32 a4, %8, 4; shl.b32 a6, %8, 6; shr.u32 r2, %8, 2;\n"
      "and.b32 t, %8, 0x81c081c0; mul.rn.bf16x2 %0, t, s0;\n"
      "and.b32 t, w10, 0x81c081c0; mul.rn.bf16x2 %2, t, s0;\n"
      "and.b32 t, a4, 0x81c081c0; mul.rn.bf16x2 %4, t, s0;\n"
      "xor.b32 t, a6, r2; and.b32 t, t, 0x81c081c0; mul.rn.bf16x2 %6, t, s0;\n"
      "shf.l.wrap.b32 w10, %9, %9, 10; shl.b32 a4, %9, 4; shl.b32 a6, %9, 6; shr.u32 r2, %9, 2;\n"
      "and.b32 t, %9, 0x81c081c0; mul.rn.bf16x2 %1, t, s1;\n"
      "and.b32 t, w10, 0x81c081c0; mul.rn.bf16x2 %3, t, s1;\n"
      "and.b32 t, a4, 0x81c081c0; mul.rn.bf16x2 %5, t, s1;\n"
      "xor.b32 t, a6, r2; and.b32 t, t, 0x81c081c0; mul.rn.bf16x2 %7, t, s1; }"
      : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]), "=r"(o[4]), "=r"(o[5]), "=r"(o[6]), "=r"(o[7])
      : "r"(w), "r"(w8), "r"(sp));
}
