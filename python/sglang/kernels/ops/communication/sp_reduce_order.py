"""The order in which an all-reduce adds its ranks' values, found by asking it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Optional, Tuple

import torch

# Most ranks an addition tree is enumerated for: (2 * 8 - 3)!! = 135,135 trees.
MAX_WORLD = 8
# Pieces start at multiples of a cell; finer ones would need a table as large
# as the data.
_MIN_CELL_ELEMENTS = 64

# An addition tree as a program (a0, b0, a1, b1, ...): register r < world is
# rank r's value, addition i writes register MAX_WORLD + i, the last is the sum.
Program = Tuple[int, ...]


@dataclass(frozen=True)
class ReduceOrder:
    """Element ``e`` of the tensor is ``programs[cell_order[e // cell_elements]]``."""

    world: int
    num_elements: int
    cell_elements: int
    cell_order: torch.Tensor  # [cells] uint8
    programs: Tuple[Program, ...]
    shapes: Tuple[Program, ...]
    program_shape: torch.Tensor  # [programs] uint8: index into shapes
    leaves: torch.Tensor  # [programs, world] int32


def split_program(program: Program, world: int) -> Tuple[Program, Tuple[int, ...]]:
    """``(shape, leaves)``: ``program`` with rank ``leaves[k]`` renamed ``k``."""
    program = tuple(
        register
        for i in range(0, len(program), 2)
        for register in sorted(program[i : i + 2], reverse=True)
    )
    leaves = []
    for register in program:
        if register < MAX_WORLD and register not in leaves:
            leaves.append(register)
    shape = tuple(
        leaves.index(register) if register < MAX_WORLD else register
        for register in program
    )
    return shape, tuple(leaves)


def run_programs(values: torch.Tensor, programs: torch.Tensor) -> torch.Tensor:
    """``values`` ``[world, ...]`` bf16 added by each row of ``programs`` ``[n,
    2 * (world - 1)]``: ``[n, ...]``.
    """
    world = values.shape[0]
    n = programs.shape[0]
    registers = values.new_zeros((n, MAX_WORLD + world - 1, *values.shape[1:]))
    registers[:, :world] = values
    rows = torch.arange(n)
    for i in range(world - 1):
        a = registers[rows, programs[:, 2 * i]]
        b = registers[rows, programs[:, 2 * i + 1]]
        registers[:, MAX_WORLD + i] = (a.float() + b.float()).to(torch.bfloat16)
    return registers[:, MAX_WORLD + world - 2]


def _addition_trees(world: int):
    """Every way to add ``world`` values pairwise: nested pairs of ranks."""

    @lru_cache(maxsize=None)
    def trees(ranks):
        if len(ranks) == 1:
            return (ranks[0],)
        first, rest = ranks[0], ranks[1:]
        out = []
        for mask in range(1 << len(rest)):
            left = (first,) + tuple(r for i, r in enumerate(rest) if mask >> i & 1)
            right = tuple(r for i, r in enumerate(rest) if not mask >> i & 1)
            if right:
                out += [(a, b) for a in trees(left) for b in trees(right)]
        return tuple(out)

    return trees(tuple(range(world)))


def _program_of(tree) -> Program:
    program = []

    def emit(node):
        if isinstance(node, int):
            return node
        a, b = emit(node[0]), emit(node[1])
        program.extend((a, b))
        return MAX_WORLD + len(program) // 2 - 1

    emit(tree)
    return tuple(program)


# Probe inputs per rank, in units of 2**-10 (8-bit mantissas over six binades,
# both signs; a greedy pick among random vectors).
_PROBE_VALUES = {
    4: (
        (3280,-3984,-237,1624), (136,-2256,992,540), (3408,3504,-7552,390),
        (-2768,1064,2800,2992),
    ),
    8: (
        (664,-7424,976,290,1656,4224,-466,-340), (-900,4480,2288,-3936,322,151,-2240,133),
        (600,-1896,4448,556,161,540,-3952,-308), (272,6752,-5568,-192,-3904,296,-1792,7232),
        (-6208,398,237,1600,-1064,5344,207,414),
        (2400,-3664,-151,4016,1000,5248,-7520,-748),
        (3776,280,-7680,452,266,-592,1008,2544), (-600,636,-129,884,1048,-1048,-3616,1952),
        (1240,-484,776,-8128,7680,3184,552,-237), (-6304,300,1928,208,3568,240,768,-242),
        (680,-1352,-466,7392,-2464,494,246,2720), (-616,2080,2000,-500,2400,-5568,211,-249),
        (-352,218,2224,304,-2288,-1912,153,1020),
        (-3200,920,5952,-6880,1464,2592,-229,7008), (1200,392,338,5440,143,-5984,-1504,209),
        (390,240,422,210,940,-2832,964,129), (1952,1320,170,1032,-6080,-2128,1136,1096),
        (-360,370,173,1648,4704,7072,243,-7872), (-235,1744,1056,-2656,205,804,198,1304),
        (1384,1880,776,-169,1080,2288,128,-7104), (-1592,-326,183,3600,-490,490,215,704),
        (904,-1912,230,298,300,728,380,580), (-7392,-280,-772,4480,-4736,2256,976,-1232),
        (-320,-2000,-268,1288,2048,-2000,2096,-1528),
        (1072,888,-1840,8096,644,200,494,1624), (-484,-216,137,600,-2688,4160,243,-1680),
        (134,872,1984,-278,-1000,-2704,504,408), (-1616,212,784,184,500,1136,-198,-221),
        (3184,5600,-1272,-2368,466,176,-264,-2080),
        (2592,532,2544,-5856,336,3376,2656,-248), (2464,5120,-240,1184,340,756,137,1168),
        (-3248,-936,940,296,688,-2368,442,245),
    ),
}  # fmt: skip


@lru_cache(maxsize=None)
def _probe_design(world: int):
    """``(probes [P, world] bf16, {sums of the probes: program})`` for every
    addition tree over ``world`` ranks."""
    programs = [_program_of(tree) for tree in _addition_trees(world)]
    table = torch.tensor(programs, dtype=torch.long).view(len(programs), -1)
    probes = (torch.tensor(_PROBE_VALUES[world]) / 1024).to(torch.bfloat16)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        sums = run_programs(probes.t().contiguous(), table).view(torch.int16)
        keys = (sums.long() & 0xFFFF).view(len(programs), -1).tolist()
    finally:
        torch.set_num_threads(threads)
    decode = {tuple(key): program for key, program in zip(keys, programs)}
    if len(decode) != len(programs):
        raise RuntimeError(f"the probes do not separate the sums of {world} ranks")
    return probes, decode


def discover_reduce_order(
    all_reduce: Callable[[torch.Tensor], torch.Tensor],
    world: int,
    rank: int,
    shape,
    device,
) -> Optional[ReduceOrder]:
    """The addition trees ``all_reduce`` uses on a bf16 tensor of ``shape``."""
    if world not in _PROBE_VALUES:
        return None
    probes, decode = _probe_design(world)
    num_elements = math.prod(shape)
    scratch = torch.empty(shape, dtype=torch.bfloat16, device=device)
    starts, values = [], []
    for probe in probes:
        scratch.fill_(float(probe[rank]))
        out = all_reduce(scratch).reshape(-1).view(torch.int16)
        change = (out[1:] != out[:-1]).nonzero().view(-1) + 1
        start = torch.cat([change.new_zeros(1), change])
        starts.append(start)
        values.append(out[start].long() & 0xFFFF)
    bounds = torch.unique(torch.cat(starts))
    keys = torch.stack(
        [
            value[torch.searchsorted(start, bounds, right=True) - 1]
            for start, value in zip(starts, values)
        ],
        1,
    ).tolist()
    bounds = bounds.tolist()
    pieces = [decode.get(tuple(key)) for key in keys]
    if any(program is None for program in pieces):
        return None
    cell = math.gcd(num_elements, *bounds)
    if cell < _MIN_CELL_ELEMENTS:
        return None
    programs = tuple(sorted(set(pieces)))
    if len(programs) > 255:
        return None
    lengths = [
        (end - start) // cell for start, end in zip(bounds, bounds[1:] + [num_elements])
    ]
    cell_order = torch.repeat_interleave(
        torch.tensor([programs.index(p) for p in pieces], dtype=torch.uint8),
        torch.tensor(lengths),
    ).to(device)
    split = [split_program(program, world) for program in programs]
    shapes = tuple(sorted({shape for shape, _ in split}))
    return ReduceOrder(
        world=world,
        num_elements=num_elements,
        cell_elements=cell,
        cell_order=cell_order,
        programs=programs,
        shapes=shapes,
        program_shape=torch.tensor(
            [shapes.index(shape) for shape, _ in split],
            dtype=torch.uint8,
            device=device,
        ),
        leaves=torch.tensor(
            [leaves for _, leaves in split], dtype=torch.int32, device=device
        ),
    )
