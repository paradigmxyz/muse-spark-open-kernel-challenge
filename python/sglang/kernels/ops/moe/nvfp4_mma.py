# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

"""Inline-PTX main loops of the NVFP4 MoE kernels (nvfp4_mma_bindings.cuh): E2M1 codes times their block scales
become BF16 MMA operands, accumulated in FP32."""

import hashlib
import os
from tempfile import NamedTemporaryFile

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.jit.utils.compile.cache import cache_root


def _decode(word, outputs):
    """The eight E2M1 codes of `word` as four unscaled bf16x2 registers."""
    first, second, third, fourth = outputs
    return f"""
and.b32 {first},{word},0x81c081c0;
mul.lo.u32 {second},{word},16;
and.b32 {second},{second},0x81c081c0;
mul.lo.u32 t1,{word},64;
shr.u32 t0,{word},2;
lop3.b32 {third},t1,t0,0x81c081c0,0x28;
shf.r.wrap.b32 t0,{word},{word},6;
lop3.b32 {fourth},t1,t0,0x81c081c0,0x28;
"""


def _scales(word, shift):
    """Two 6-bit block scales of `word` as broadcast bf16x2 registers sl and sh: the lane's 16-K block of rows g and
    g + 8, shared by its four code words of a 64-K block (_pack permutes K so they hold that block)."""
    return f"""
shr.b32 t0,{word},{shift};
and.b32 t0,t0,0x03f003f0;
add.u32 t0,t0,0x43804380;
mov.b32 {{sl16,sh16}},t0;
mov.b32 sl,{{sl16,sl16}};
mov.b32 sh,{{sh16,sh16}};
"""


def _dequantize(codes, weights):
    ptx = _decode(codes, ["a0", "a1", "a2", "a3"])
    for i, weight in enumerate(weights):
        ptx += f"mul.rn.bf16x2 {weight},a{i},s{'lh'[i % 2]};\n"
    return ptx


def _wgmma_pair(tile, first, second, weights):
    """Two k16 WGMMAs on descriptors d0 and d1; leaves one group in flight."""
    ptx = "\nwgmma.fence.sync.aligned;\n"
    for index, accumulators in enumerate((first, second)):
        registers = ",".join(weights[4 * index : 4 * index + 4])
        ptx += f"wgmma.mma_async.sync.aligned.m64n{tile}k16.f32.bf16.bf16 "
        ptx += f"{{{accumulators}}},{{{registers}}},d{index},1,1,1,0;\n"
    return ptx + "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 1;\n"


def _stage_loop(tile, first, second, sm, full, empty, seq, steps, *layout):
    """`steps` stages of KT 64-K blocks, WGMMA on one or two accumulator chains."""
    code, scale, stage_bytes, stages, k_tiles, next_block = layout
    weights = [f"w{i}" for i in range(16)]

    def block_half(half):
        ptx = "ld.shared.v2.b32 {raw0,raw1},[cp];\n"
        for word in range(2):
            source = weights[8 * half + 4 * word : 8 * half + 4 * word + 4]
            ptx += _dequantize(f"raw{word}", source)
        ptx += "add.u32 lo1,lo,2;\nmov.b64 d0,{lo,hi};\nmov.b64 d1,{lo1,hi};\n"
        return ptx + _wgmma_pair(tile, first, second, weights[8 * half : 8 * half + 8])

    return f"""
{{.reg .b32 w<16>,raw0,raw1,sl,sh,t0,t1,a0,a1,a2,a3,scale,shift;
.reg .b16 sl16,sh16;
.reg .b32 seq,ki,sub,st,phase,ptr,cp,sp,oldbar,bar,addr,lo,lo1,hi;
.reg .b64 d0,d1;
.reg .pred ready,more,release;
mov.u32 hi,0x40000040;
mov.u32 shift,%%tid.x;
and.b32 shift,shift,1;
mul.lo.u32 shift,shift,6;
mov.u32 seq,{seq};
mov.u32 ki,0;
mov.u32 oldbar,0xffffffff;
rem.u32 st,seq,{stages};
div.u32 phase,seq,{stages};
and.b32 phase,phase,1;
wgmma.fence.sync.aligned;
STAGE: mad.lo.u32 bar,st,8,{full};
WAIT: mbarrier.try_wait.parity.shared::cta.b64 ready,[bar],phase;
@!ready bra WAIT;
mad.lo.u32 ptr,st,{stage_bytes},{sm};
add.u32 cp,ptr,{code};
add.u32 sp,ptr,{scale};
and.b32 addr,ptr,0x3ffff;
shr.u32 addr,addr,4;
or.b32 lo,addr,0x00010000;
mov.u32 sub,0;
SUB:
ld.shared.b32 scale,[sp];
{_scales("scale", "shift")}
{block_half(0)}
setp.ne.u32 release,oldbar,0xffffffff;
@release mbarrier.arrive.shared::cta.b64 _,[oldbar];
mov.u32 oldbar,0xffffffff;
add.u32 cp,cp,8;
add.u32 lo,lo,4;
{block_half(1)}
add.u32 cp,cp,2040;
add.u32 sp,sp,256;
add.u32 lo,lo,{next_block};
add.u32 sub,sub,1;
setp.lt.u32 more,sub,{k_tiles};
@more bra SUB;
mov.u32 addr,{empty};
setp.ne.u32 release,addr,0xffffffff;
@release mad.lo.u32 oldbar,st,8,addr;
add.u32 st,st,1;
setp.eq.u32 more,st,{stages};
@more mov.u32 st,0;
@more xor.b32 phase,phase,1;
add.u32 ki,ki,1;
setp.lt.u32 more,ki,{steps};
@more bra STAGE;
wgmma.wait_group.sync.aligned 0;
setp.ne.u32 release,oldbar,0xffffffff;
@release mbarrier.arrive.shared::cta.b64 _,[oldbar];
}}
"""


def _ring(
    tile,
    accumulators,
    _,
    sm,
    full,
    empty,
    seq,
    steps,
    code,
    scale,
    *unused,
    compact=False,
):
    """t32 ring at 3 CTAs/SM: four 128-K stages unrolled per pass (immediate offsets);
    mma.sync on ldmatrix fragments up to 16 rows, else one N32 WGMMA per word pair."""
    mma_sync = tile < 32
    stage_count = 4
    stage_shift = stage_count.bit_length() - 1
    words_per_stage = 16 if compact else 8

    def quad(prefix, first):
        return ",".join(f"{prefix}{first + i}" for i in range(4))

    ptx = f"""{{.reg .b32 c<4>,s0,shift,t<2>,sl,sh,a<4>,w<16>,f<16>,b<2>,cb,sb,ph,it;
.reg .b16 sl16,sh16;
.reg .b64 d<2>,db;
.reg .pred p,q;
mov.u32 t0,%%tid.x;
and.b32 shift,t0,1;
mul.lo.u32 shift,shift,6;
and.b32 t1,t0,7;
bfe.u32 t0,t0,3,2;
xor.b32 t0,t0,t1;
mad.lo.u32 t0,t1,8,t0;
mad.lo.u32 b0,t0,16,{sm};
xor.b32 b1,b0,64;
add.u32 cb,{sm},{code};
add.u32 sb,{sm},{scale};
shr.u32 t0,{sm},4;
cvt.u64.u32 db,t0;
add.s64 db,db,0x4000004000010000;
bfe.u32 ph,{seq},{stage_shift},1;
shr.u32 it,{steps},{stage_shift};
setp.ne.u32 q,it,it;
L:
"""
    for word in range(stage_count * words_per_stage):
        stage, half, column = (
            word // words_per_stage,
            word % words_per_stage // 4,
            word % 4,
        )
        stage_offset = (22528 if compact else 17408) * stage
        offset = stage_offset + (1024 if compact else 4096) * half
        if word % words_per_stage == 0:
            ptx += (
                f"W{stage}:mbarrier.try_wait.parity.shared::cta.b64 p,[{full}+{8 * stage}],ph;\n"
                f"vote.sync.all.pred p,p,0xffffffff;\n@!p bra.uni W{stage};\n"
            )
        if column == 0:
            ptx += (
                f"ld.shared.v4.b32 {{c0,c1,c2,c3}},[cb+{stage_offset + 2048 * half}];\n"
            )
            ptx += f"ld.shared.b32 s0,[sb+{stage_offset + 256 * half}];\n" + _scales(
                "s0", "shift"
            )
            for j in range(tile // 4 * mma_sync):
                fragments = (
                    f"{{{quad('f', 4 * j)}}},[b{j % 2}+{offset + j // 2 * 1024}]"
                )
                ptx += f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {fragments};\n"
        weights = quad("w", 4 * column).split(",")
        ptx += _dequantize(f"c{column}", weights)
        for block in range(tile // 8 * mma_sync):
            c, k = quad("%", 4 * block), 8 * block + 2 * column
            ptx += (
                f"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{c}}},"
                f"{{{quad('w', 4 * column)}}},{{f{k},f{k + 1}}},{{{c}}};\n"
            )
        if column % 2 and not mma_sync:
            ptx += f"add.s64 d0,db,{offset // 16 + 2 * column - 2};\n"
            ptx += f"add.s64 d1,db,{offset // 16 + 2 * column};"
            pair = [f"w{4 * column + i - 4}" for i in range(8)]
            ptx += _wgmma_pair(tile, accumulators, accumulators, pair)
        if word % words_per_stage == 1:
            release = f"[{empty}+{(stage - 1) % stage_count * 8}]"
            ptx += (
                f"{'@q ' * (stage == 0)}mbarrier.arrive.shared::cta.b64 _,{release};\n"
            )
    return (
        ptx
        + f"""xor.b32 ph,ph,1;
setp.eq.u32 q,it,it;
sub.u32 it,it,1;
setp.ne.u32 p,it,0;
@p bra.uni L;
wgmma.wait_group.sync.aligned 0;
mbarrier.arrive.shared::cta.b64 _,[{empty}+{8 * (stage_count - 1)}];}}"""
    )


_WIDE_INPUTS = [
    "L::CODE + consumer * L::CB + lt * 16",
    "L::SCALE + consumer * L::SB + (lt / 4) * 8 + (lt % 4 / 2) * 4",
    "L::STEP",
    "STAGES",
    "L::KT",
    "L::AB / 16 - 4",
]


def _statement(tile, chains, loop):
    """One asm statement: accumulators are %0.., then the register and immediate inputs."""
    count = tile // 2
    arrays = ["a", "b"] if chains == 2 else ["a"]
    inputs = ["sm", "full", "empty", "seq", "steps"] + _WIDE_INPUTS
    lists = [
        ",".join(f"%{i}" for i in range(start, start + count))
        for start in (0, count if chains == 2 else 0)
    ]
    operands = [f"%{count * len(arrays) + i}" for i in range(len(inputs))]
    ptx = loop(tile, *lists, *operands).splitlines()
    outputs = [f'"+f"({array}[{i}])' for array in arrays for i in range(count)]
    values = [f'"{"n" if i >= 7 else "r"}"({x})' for i, x in enumerate(inputs)]
    body = "\n".join("      " + line.strip() for line in ptx if line.strip())
    return (
        f'asm volatile(R"ptx(\n{body}\n    )ptx"\n'
        f"        : {', '.join(outputs)}\n"
        f"        : {', '.join(values)}\n"
        '        : "memory");'
    )


def binding_source():
    wide = [
        (8, 1),
        (16, 1),
        (32, 1),
        (64, 1),
        (96, 1),
        (128, 1),
        (128, 2),
        (160, 1),
    ]
    definitions = ["// SPDX-License-Identifier: Apache-2.0\n#pragma once\n"]
    for tile, chains in wide + [(8, 0), (16, 0), (32, 0), (8, -1)]:
        loop = _stage_loop if chains > 0 else _ring
        if chains == -1:
            from functools import partial

            loop = partial(_ring, compact=True)
        statement = _statement(tile, chains, loop)
        definitions.append(f"""template <>
struct Mma<{tile}, {chains}> {{
  template <class L, int STAGES>
  __device__ __forceinline__ static void run(
      float* a, float* b, unsigned sm, unsigned full, unsigned empty,
      int seq, int steps, int consumer, int lt) {{
    {statement}
  }}
}};
""")
    return "\n".join(definitions)


@cache_once
@torch.compiler.disable
def mma_include_path():
    source = binding_source()
    digest = hashlib.sha256(source.encode()).hexdigest()
    directory = cache_root() / "nvfp4_mma" / digest
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "nvfp4_mma_bindings.cuh"
    if not target.is_file() or target.read_text() != source:
        with NamedTemporaryFile(mode="w", dir=directory, delete=False) as temporary:
            temporary.write(source)
        os.replace(temporary.name, target)
    return str(directory)
