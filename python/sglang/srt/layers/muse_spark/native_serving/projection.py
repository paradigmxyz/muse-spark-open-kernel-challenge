"""Selected lossless GV projection packing for the TP8 rank-local unpool slice.

Pack arithmetic and kernel are copied from src/muse/gemm/projection/selected.py;
this adapter only binds the existing SGLang gemm_local boundary.
"""
from pathlib import Path
import torch
from .build import load_inline, source
GV_TOP = 112
_MODULE = None
_MODULE_WK8 = None

def _gv_words(code):
    """12-bit codes [tile, unit, lane, q, 8] to int32 [tile, unit, 3, lane, 4], the 96 x 16 B of a unit that gv_kernel reads."""
    c = code.unbind(-1)
    low = [v & 255 for v in c]
    top = [(v >> 11 & 1) << 7 | (v >> 8 & 7) for v in c]
    tops_a = sum(top[i] << (8 * i) for i in range(4))
    tops_b = sum(top[4 + i] << (8 * i) for i in range(4))
    a, b = sum(low[i] << (8 * i) for i in range(4)), sum(low[4 + i] << (8 * i) for i in range(4))
    tops = (tops_a | tops_b << 4 | tops_b >> 28) & 0xffffffff
    planes = [torch.stack([a[..., 0], b[..., 0], a[..., 1], b[..., 1]], -1), torch.stack([a[..., 2], b[..., 2], a[..., 3], b[..., 3]], -1), tops]
    return torch.stack(planes, 2).to(torch.int32)


def _gv_values(words):
    """What gv_unpack decodes from those words: 16-bit values [tile, unit, lane, q, 8], one code at a time."""
    words = words.long() & 0xffffffff
    a = torch.stack([words[:, :, 0, :, 0], words[:, :, 0, :, 2], words[:, :, 1, :, 0], words[:, :, 1, :, 2]], -1)
    b = torch.stack([words[:, :, 0, :, 1], words[:, :, 0, :, 3], words[:, :, 1, :, 1], words[:, :, 1, :, 3]], -1)
    c = words[:, :, 2]
    d = (c >> 4 | c << 28) & 0xffffffff
    low = [(v >> (8 * i)) & 255 for v in (a, b) for i in range(4)]
    high = [(((v >> (8 * i)) & 255) & 0x87) | 0x38 for v in (c, d) for i in range(4)]
    return torch.stack([lo | hi << 8 for lo, hi in zip(low, high)], -1)


def _gv_order(t):
    """Per-value [n, K] to [tile, unit, lane, q, 8], the order of a warp's registers: the last index is 2 * (register in the step) + half."""
    n, K = t.shape
    # row = tile * 16 + 8 rh + g, k = unit * 64 + 16 h + 4 q + 2 ch + cl; i = 4 ch + 2 rh + cl
    return t.reshape(n // 16, 2, 8, K // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, K // 64, 32, 4, 8)


def _gv_pack(w):
    """Compressed W for gv_kernel as a dict, or None if it can't be held exactly: not finite, denormal, or out of BF16's range once scaled, or n, K that don't divide."""
    n, K = w.shape
    if w.dtype != torch.bfloat16 or n % 16 or K % 64:
        return None
    place = torch.arange(n, device=w.device)
    w = w[place // 16 * 16 + 2 * (place % 8) + place % 16 // 8]  # tile row 8 rh + g holds W's row 2 g + rh
    bits = w.view(torch.uint16).int()
    sign, exp, man = bits >> 15, (bits >> 7) & 255, bits & 127
    base = int(torch.bincount(exp.flatten(), minlength=256).unfold(0, 16, 1).sum(1).argmax())  # 16 exponents with the most values
    zero = (exp == 0) & (man == 0)
    shifted = exp + GV_TOP - base
    if bool(((exp == 255) | ((exp == 0) & (man != 0))).any()) or bool((((shifted < 1) | (shifted > 254)) & ~zero).any()):
        return None
    e = (exp - base).clamp(0, 15)
    decoded = sign << 15 | (GV_TOP + e) << 7 | man
    target = sign << 15 | torch.where(zero, torch.zeros_like(exp), shifted) << 7 | man  # W times 2 ** (GV_TOP - base), as BF16 bits
    rows, cols = (decoded != target).nonzero(as_tuple=True)
    flips = ((decoded ^ target)[rows, cols] >> 7) & 255
    words = _gv_words(_gv_order((sign << 11 | e << 7 | man).long()))
    return {"words": words.contiguous(), "scale": 2.0 ** (base - GV_TOP), "base": base, "n": n, "K": K, "rows": rows, "cols": cols, "flips": flips, "target": target}


def _gv_table(pack, wk):
    """The table entries of every warp, int32 [tile * WK, 32], or None if a warp has more than its lanes can hold, or W doesn't decode back exactly."""
    n, K = pack["n"], pack["K"]
    ku = K // (64 * wk)
    rows, cols, flips = pack["rows"].long(), pack["cols"].long(), pack["flips"].long()
    tile, rh, g = rows // 16, (rows % 16) // 8, rows % 8
    unit, h, q, ch, cl = cols // 64, (cols % 64) // 16, (cols % 16) // 4, (cols % 4) // 2, cols % 2
    entries = (unit % ku) << 24 | (g * 4 + h) << 19 | (4 * q + 2 * ch + rh) << 15 | cl << 14 | flips
    warps = tile * wk + unit // ku
    order = torch.argsort(warps << 32 | entries)
    warps, entries = warps[order], entries[order]
    counts = torch.bincount(warps, minlength=(n // 16) * wk)
    if rows.numel() and int(counts.max()) > 32:
        return None
    slot = torch.arange(rows.numel(), device=rows.device) - (counts.cumsum(0) - counts)[warps]
    table = torch.full(((n // 16) * wk, 32), -1, dtype=torch.int32, device=rows.device)
    table[warps, slot] = (entries | slot << 8).to(torch.int32)

    # Decode back from what's stored, the way the kernel will.
    back = _gv_values(pack["words"])
    first = table.long() & 0xffffffff
    use = first != 0xffffffff
    warp_of = torch.arange((n // 16) * wk, device=rows.device)[:, None].expand_as(first)[use]
    entry = first[use]
    t_, u_, lane_, reg_, half_, flip_ = warp_of // wk, (warp_of % wk) * ku + (entry >> 24), entry >> 19 & 31, entry >> 15 & 15, entry >> 14 & 1, entry & 255
    back[t_, u_, lane_, reg_ >> 2, (reg_ & 3) * 2 + half_] ^= flip_ << 7
    if not (back == _gv_order(pack["target"].long())).all():
        print("gv: doesn't decode back exactly, no pack")
        return None
    return table.contiguous()


def _module():
    global _MODULE
    if _MODULE is None:
        cu = source(Path(__file__).with_name('projection_gv.cu'))
        cu = cu.replace('//GV_DISPATCH',
            'case 0: gv_launch<1,32,2,1,1,0,2,1,1,0>(x,w,esc,out,scale); return;\n'
            'case 1: gv_launch<1,32,2,1,1,0,2,1,1,1>(x,w,esc,out,scale); return;\n'
            'case 2: gv_launch<2,16,8,1,1,0,2,1,1,2>(x,w,esc,out,scale); return;\n'
            'case 3: gv_launch<2,16,8,1,1,0,2,1,1,0>(x,w,esc,out,scale); return;\n'
            'case 4: gv_launch<2,16,8,1,1,0,2,1,1,1>(x,w,esc,out,scale); return;\n'
            'case 5: gv_launch<2,16,8,2,1,0,1,1,1,0>(x,w,esc,out,scale); return;\n'
            'case 6: gv_launch<2,16,8,2,1,0,1,1,1,1>(x,w,esc,out,scale); return;')
        cu = cu.replace('//GV_INFO', '')
        _MODULE = load_inline('muse_serving_unpool_gv',
            cpp_sources=('void gv_run(at::Tensor x, at::Tensor w, at::Tensor esc, at::Tensor out, int64_t which, double scale);\n'
                         'void gv_run_canonical(at::Tensor x, at::Tensor w, at::Tensor out, int64_t which);'),
            cuda_sources=cu, functions=['gv_run', 'gv_run_canonical'],
            extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a'])
    return _MODULE


def _module_wk8():
    """Bound only the M1 canonical pooler registers; other GV entries stay original."""
    global _MODULE_WK8
    if _MODULE_WK8 is None:
        cu = source(Path(__file__).with_name('projection_gv.cu'))
        _MODULE_WK8 = load_inline('muse_serving_pooler_wk8_reg72',
            cpp_sources=('void gv_run(at::Tensor x, at::Tensor w, at::Tensor esc, at::Tensor out, int64_t which, double scale);\n'
                         'void gv_run_canonical(at::Tensor x, at::Tensor w, at::Tensor out, int64_t which);'),
            cuda_sources=cu, functions=['gv_run', 'gv_run_canonical'],
            extra_cuda_cflags=['-O3','-std=c++20','-gencode=arch=compute_90a,code=sm_90a',
                               '-DGV_WK8_REG72_ONLY=1'])
    return _MODULE_WK8


@torch.no_grad()
def prepare_rank_unpool(weight, rank, world_size):
    if (weight.ndim != 2 or tuple(weight.shape) != (8192, 4096)
            or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or not weight.is_contiguous() or world_size != 8 or rank not in range(8)
            or torch.cuda.get_device_capability(weight.device) != (9, 0)):
        return False
    _module()  # Build before CUDA graph capture.
    w_slice = weight[rank * 1024:(rank + 1) * 1024]
    pack = _gv_pack(w_slice)
    if pack is None:
        return False
    table = _gv_table(pack, 32)
    if table is None:
        return False
    weight._muse_rank_unpool = dict(
        words=pack['words'], table=table, scale=pack['scale'],
        rank=rank, world_size=world_size, shape=tuple(weight.shape),
        data_ptr=weight.data_ptr(), storage_ptr=weight.untyped_storage().data_ptr(),
        storage_offset=weight.storage_offset(), version=weight._version,
        slice_ptr=w_slice.data_ptr(), packed_bytes=(pack['words'].untyped_storage().nbytes()
                                                  + table.untyped_storage().nbytes()))
    return True


def try_rank_unpool(x, weight, rank, world_size, w_slice):
    state = getattr(weight, '_muse_rank_unpool', None)
    if (state is None or x.ndim != 2 or not 1 <= x.shape[0] <= 8
            or tuple(x.shape[1:]) != (4096,) or x.dtype != torch.bfloat16
            or not x.is_cuda or x.device != weight.device or not x.is_contiguous()
            or state['rank'] != rank or state['world_size'] != world_size
            or state['shape'] != tuple(weight.shape)
            or state['data_ptr'] != weight.data_ptr()
            or state['storage_ptr'] != weight.untyped_storage().data_ptr()
            or state['storage_offset'] != weight.storage_offset()
            or state['version'] != weight._version
            or state['slice_ptr'] != w_slice.data_ptr()
            or tuple(w_slice.shape) != (1024, 4096) or not w_slice.is_contiguous()):
        return None
    out = torch.empty((x.shape[0], 1024), dtype=torch.bfloat16, device=x.device)
    _module().gv_run(x, state['words'], state['table'], out,
                     1 if x.shape[0] == 8 else 0, state['scale'])
    return out


@torch.no_grad()
def prepare_pooler(weight):
    if (weight.ndim != 2 or tuple(weight.shape) != (4096, 8192)
            or weight.dtype != torch.bfloat16 or not weight.is_cuda
            or not weight.is_contiguous()
            or torch.cuda.get_device_capability(weight.device) != (9, 0)):
        return False
    _module()
    _module_wk8()  # Build the M1 specialization before graph capture.
    # The selected MMA now reads the original BF16 rows directly. No second
    # resident representation and no stock-path reconstruction are needed.
    weight._muse_pooler_gv = dict(
        shape=tuple(weight.shape), data_ptr=weight.data_ptr(),
        storage_ptr=weight.untyped_storage().data_ptr(),
        storage_offset=weight.storage_offset(), version=weight._version,
        packed_bytes=0, canonical=True)
    return True


def try_pooler(x, weight):
    state = getattr(weight, '_muse_pooler_gv', None)
    if (state is None or x.ndim != 2 or not 1 <= x.shape[0] <= 16
            or tuple(x.shape[1:]) != (8192,) or x.dtype != torch.bfloat16
            or not x.is_cuda or x.device != weight.device or not x.is_contiguous()
            or state['shape'] != tuple(weight.shape)
            or state['data_ptr'] != weight.data_ptr()
            or state['storage_ptr'] != weight.untyped_storage().data_ptr()
            or state['storage_offset'] != weight.storage_offset()
            or state['version'] != weight._version):
        return None
    m = x.shape[0]
    which = 2 if m == 1 else 3 if m < 8 else 4 if m == 8 else 5 if m < 16 else 6
    out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
    (_module_wk8() if m == 1 else _module()).gv_run_canonical(x, weight, out, which)
    return out


@torch.no_grad()
def prepare_qkv(weight):
    """Prepare the selected one-kernel M16 QKV path after checkpoint loading."""
    if (tuple(weight.shape) != (2304, 8192) or weight.dtype != torch.bfloat16
            or not weight.is_cuda or not weight.is_contiguous()
            or torch.cuda.get_device_capability(weight.device) != (9, 0)):
        return False
    _module()
    weight._muse_qkv_gv = dict(
        shape=tuple(weight.shape),
        data_ptr=weight.data_ptr(), storage_ptr=weight.untyped_storage().data_ptr(),
        storage_offset=weight.storage_offset(), version=weight._version,
        packed_bytes=0, canonical=True)
    return True


def try_qkv(x, weight):
    state = getattr(weight, '_muse_qkv_gv', None)
    if (state is None or x.shape[0] not in (1, 8, 16) or tuple(x.shape[1:]) != (8192,)
            or tuple(weight.shape) != (2304, 8192)
            or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16
            or not x.is_cuda or x.device != weight.device or not x.is_contiguous()
            or state['data_ptr'] != weight.data_ptr()
            or state['storage_ptr'] != weight.untyped_storage().data_ptr()
            or state['storage_offset'] != weight.storage_offset()
            or state['version'] != weight._version):
        return None
    out = torch.empty((x.shape[0], 2304), device=x.device, dtype=torch.bfloat16)
    _module().gv_run_canonical(x, weight, out,
                               7 if x.shape[0] == 1 else 4 if x.shape[0] == 8 else 6)
    return out
