import torch
import triton
import triton.language as tl
from sglang.srt.layers.muse_spark_opt.component import Component, run_in_cuda_graph
try:
    from triton.language.extra import libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice
ENABLED = True
_BLOCK = 1024
_MAX_SPLITS = 32
_TARGET_PROGRAMS = 4096
_SELF_TEST_ROWS = (1, 8, 24, 128, 256, 600)
_VOCAB_SHARD = 25256
@triton.jit
def _part_kernel(logits_ptr, part_ptr, row_stride, valid_width, chunk, nsplit, softcapping_value,
                 BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    sp = tl.program_id(1)
    lo = sp * chunk
    hi = tl.minimum(lo + chunk, valid_width)
    best_val = -float("inf")
    best_idx = 0
    for start in range(lo, hi, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < hi
        x = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
        x = tl.where(mask, x, -float("inf"))
        block_val, block_idx = tl.max(x, axis=0, return_indices=True, return_indices_tie_break_left=True)
        take = block_val > best_val
        best_idx = tl.where(take, start + block_idx, best_idx)
        best_val = tl.where(take, block_val, best_val)
    base = (row * nsplit + sp) * 2
    tl.store(part_ptr + base, best_val)
    tl.store(part_ptr + base + 1, best_idx.to(tl.float32))
@triton.jit
def _reduce_kernel(part_ptr, out_ptr, nsplit, col_offset, NS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, NS)
    m = s < nsplit
    v = tl.load(part_ptr + (row * nsplit + s) * 2, mask=m, other=-float("inf"))
    i = tl.load(part_ptr + (row * nsplit + s) * 2 + 1, mask=m, other=0.0)
    best_val, best_split = tl.max(v, axis=0, return_indices=True, return_indices_tie_break_left=True)
    best_idx = tl.sum(tl.where(s == best_split, i, 0.0), axis=0)
    tl.store(out_ptr + row * 2, best_val)
    tl.store(out_ptr + row * 2 + 1, best_idx + col_offset)
@triton.jit
def _rank_select_kernel(gathered_ptr, out_ptr, T, world, W: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, W)
    m = r < world
    v = tl.load(gathered_ptr + (r * T + t) * 2, mask=m, other=-float("inf"))
    i = tl.load(gathered_ptr + (r * T + t) * 2 + 1, mask=m, other=0.0)
    best_val, best_rank = tl.max(v, axis=0, return_indices=True, return_indices_tie_break_left=True)
    best_idx = tl.sum(tl.where(r == best_rank, i, 0.0), axis=0)
    tl.store(out_ptr + t, best_idx.to(tl.int64))
def _row_supported(logits: torch.Tensor, cap, valid_width: int, col_offset: int) -> bool:
    return (
        isinstance(cap, float)
        and cap > 0.0
        and logits.dtype == torch.float32
        and logits.dim() == 2
        and logits.shape[0] > 0
        and logits.stride(1) == 1
        and 0 < valid_width <= logits.shape[1]
        and col_offset + logits.shape[1] < 2**24
    )
def _row_argmax(logits: torch.Tensor, cap: float, valid_width: int, col_offset: int) -> torch.Tensor:
    rows = logits.shape[0]
    want = max(1, min(_MAX_SPLITS, triton.cdiv(_TARGET_PROGRAMS, rows)))
    chunk = triton.cdiv(triton.cdiv(valid_width, want), _BLOCK) * _BLOCK
    nsplit = triton.cdiv(valid_width, chunk)
    part = torch.empty(rows * nsplit * 2, dtype=torch.float32, device=logits.device)
    out = torch.empty(rows, 2, dtype=torch.float32, device=logits.device)
    _part_kernel[(rows, nsplit)](logits, part, logits.stride(0), valid_width, chunk, nsplit, cap,
                                 BLOCK_SIZE=_BLOCK, num_warps=4)
    _reduce_kernel[(rows,)](part, out, nsplit, float(col_offset), NS=_MAX_SPLITS, num_warps=1)
    return out
def _select_supported(gathered: torch.Tensor) -> bool:
    return (
        gathered.dtype == torch.float32
        and gathered.dim() == 3
        and gathered.shape[2] == 2
        and 0 < gathered.shape[0] <= 64
        and gathered.shape[1] > 0
        and gathered.is_contiguous()
    )
def _rank_select(gathered: torch.Tensor) -> torch.Tensor:
    world, rows, _ = gathered.shape
    out = torch.empty(rows, dtype=torch.int64, device=gathered.device)
    _rank_select_kernel[(rows,)](gathered, out, rows, world, W=triton.next_power_of_2(world), num_warps=1)
    return out
def _stock_select(gathered: torch.Tensor) -> torch.Tensor:
    best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
    return gathered[..., 1].gather(0, best_rank).squeeze(0).long()
def _run(op: str, *args):
    if op == "row":
        stock, logits, cap, valid_width, col_offset = args
        if not _row_supported(logits, cap, valid_width, col_offset):
            return stock(logits, cap, valid_width, col_offset)
        return _row_argmax(logits, cap, valid_width, col_offset)
    (gathered,) = args
    if not _select_supported(gathered):
        return _stock_select(gathered)
    return _rank_select(gathered)
def _build():
    return _run
def _logits_cases(rows: int, device, gen):
    base = torch.randn(rows, _VOCAB_SHARD, generator=gen, device=device)
    yield base * 3.0
    yield base * 90.0
    tied = base * 5.0
    top, _ = tied.max(dim=-1)
    cols = torch.randint(0, _VOCAB_SHARD, (rows, 4), generator=gen, device=device)
    yield tied.scatter(1, cols, top[:, None].expand(-1, 4))
def _self_test(run, **_) -> None:
    from sglang.kernels.ops.sampling.softcap_row_argmax import softcap_row_argmax
    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device)
    gen.manual_seed(4321)
    for rows in _SELF_TEST_ROWS:
        for k, logits in enumerate(_logits_cases(rows, device, gen)):
            for valid, offset in ((_VOCAB_SHARD, 7 * _VOCAB_SHARD), (_VOCAB_SHARD - 1000, 0)):
                want = softcap_row_argmax(logits, 20.0, valid, offset)
                got = run("row", softcap_row_argmax, logits, 20.0, valid, offset)
                if not torch.equal(got, want):
                    raise AssertionError(f"row argmax rows={rows} case={k} valid={valid}: not bit-equal to stock")
        logits = next(iter(_logits_cases(rows, device, gen)))
        want = softcap_row_argmax(logits, 20.0, _VOCAB_SHARD, 0)
        got = run_in_cuda_graph(lambda: run("row", softcap_row_argmax, logits, 20.0, _VOCAB_SHARD, 0))
        if not torch.equal(got, want):
            raise AssertionError(f"row argmax rows={rows}: not bit-equal to stock in a CUDA graph")
        for world in (8, 2, 1):
            gathered = torch.randn(world, rows, 2, generator=gen, device=device)
            gathered[..., 1] = torch.randint(0, 202048, (world, rows), generator=gen, device=device).float()
            gathered[world - 1, : (rows + 1) // 2, 0] = gathered[..., 0].max(dim=0).values[: (rows + 1) // 2]
            want = _stock_select(gathered)
            for got in (run("select", gathered), run_in_cuda_graph(lambda: run("select", gathered))):
                if not torch.equal(got, want):
                    raise AssertionError(f"rank select world={world} rows={rows}: not equal to stock")
COMPONENT = Component(name="verify_argmax", enabled=ENABLED, build=_build, self_test=_self_test)
def load() -> None:
    COMPONENT.load()
def row_argmax(stock, logits: torch.Tensor, cap, valid_width: int, col_offset: int) -> torch.Tensor:
    return COMPONENT.call(lambda op, *args: args[0](*args[1:]), "row", stock, logits, cap, valid_width, col_offset)
def rank_select(gathered: torch.Tensor) -> torch.Tensor:
    return COMPONENT.call(lambda op, g: _stock_select(g), "select", gathered)
