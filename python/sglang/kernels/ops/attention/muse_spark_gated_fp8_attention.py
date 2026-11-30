"""SM90 fused gated FP8 attention kernel launcher for Muse Spark."""

from __future__ import annotations

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.jit.utils.nvrtc import Defines, load_nvrtc_kernel

# fmt: off
_SOURCE, _ARCH, _LOG2E = "muse_spark/gated_fp8_attention.cuh", "sm_90a", 1.4426950408889634
_HEAD_DIM, _ROWS, _BLOCK_N, _PAGE_SIZES, _MAX_Q_LEN, _MAX_HEAD_SPLIT = 64, 64, 64, (1, 64), 16, 2
_SPLIT_WARPS, _MAX_SPLITS, _PERSISTENT_THREADS, _PERSISTENT_HEADS = 8, 256, 384, 2
_PK = "STAGES V_SLOTS PREFETCH MIN_BLOCKS KV_POLICY MERGE_CTAS PRODUCER_REGS CONSUMER_REGS".split()
_PERSISTENT_DEFINES = tuple((f"GATED_ATTN_{k}", v) for k, v in zip(_PK, (4, 2, 4, 2, 1, 16, 32, 104)))
_COUNTER_REGIONS = _MAX_SPLITS.bit_length() + 1


class GatedFp8AttentionWorkspace(msgspec.Struct):
    counters: torch.Tensor
    unit_scale: torch.Tensor
    max_batch: int
    num_kv_heads: int
    ragged_cu_q: torch.Tensor
    ragged_prefix: torch.Tensor
    ragged_tree: torch.Tensor
    staged_key: object = None
    staged_any_tree: bool = False


def _head_split(*, num_q_heads, num_kv_heads, q_len):
    if not (1 <= q_len <= _MAX_Q_LEN and num_kv_heads >= 1 and num_q_heads % num_kv_heads == 0):
        return 0
    gqa = num_q_heads // num_kv_heads
    s = (gqa * q_len) // _ROWS if (gqa * q_len) % _ROWS == 0 else 0
    return s if 1 <= s <= _MAX_HEAD_SPLIT and gqa % s == 0 else 0
def _ragged_tile(num_q_heads, num_kv_heads):
    if num_kv_heads < 1 or num_q_heads % num_kv_heads != 0:
        return 0, 0, 0
    gqa = num_q_heads // num_kv_heads
    tq = _ROWS // gqa if _ROWS % gqa == 0 else 0
    return (1, tq, -(-_MAX_Q_LEN // tq)) if 4 <= tq <= _MAX_Q_LEN else (0, 0, 0)
def gated_fp8_attention_supported(*, num_q_heads, num_kv_heads, head_dim, page_size, q_len):
    return head_dim == _HEAD_DIM and page_size in _PAGE_SIZES and _head_split(num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, q_len=q_len) == 1
def gated_fp8_attention_tree_supported(*, num_q_heads, num_kv_heads, head_dim, page_size, q_len):
    return head_dim == _HEAD_DIM and page_size in _PAGE_SIZES and _head_split(num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, q_len=q_len) > 0
def create_gated_fp8_attention_workspace(*, max_batch, num_kv_heads, device):
    with torch.inference_mode(False):
        z, d = (lambda *s: torch.zeros(s, dtype=torch.int32, device=device)), torch.arange(_MAX_Q_LEN, dtype=torch.int32, device=device)
        return GatedFp8AttentionWorkspace(z(_COUNTER_REGIONS, max_batch * num_kv_heads * 128), torch.ones((), dtype=torch.float32, device=device), max_batch, num_kv_heads, z(max_batch + 2), z(max_batch), ((d << 16) | ((2 << d) - 1)).repeat(max_batch, 1).contiguous())
@cache_once
def _sm_count(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count
@cache_once
def _load_kernel(name, defines: Defines, smem, threads):
    k = load_nvrtc_kernel(_SOURCE, name, defines=defines, arch=_ARCH, max_dynamic_smem=smem)
    return k, k.max_active_blocks_per_sm(threads, smem)
def _defs(pairs) -> Defines:
    return tuple((f"GATED_ATTN_{k}", v) for k, v in pairs)


def _split_kernel(common, stages, prefetch, sliding, ragged, hp=(("GATED_ATTN_HEADS_PER_CTA", 1),)):
    sk = "RAGGED PERSISTENT STAGES MIN_BLOCKS KV_POLICY PREP_FIRST MERGE_CTAS".split()
    defs = common + hp + _defs(zip(sk, (ragged, 0, stages, 2, prefetch, int(sliding), 64)))
    smem = 2 * (-(-(stages * _BLOCK_N * 136 + _BLOCK_N * 128) // 1024) * 1024) + _ROWS * 192 + 48 * _HEAD_DIM + 1040
    return (*_load_kernel("gated_fp8_attention_split_kernel", defs, smem, 32 * _SPLIT_WARPS), smem)
def _launch_plan(common, batch, num_kv_heads, head_split, window, num_keys, sm_count, workspace, rag=False):
    groups = num_kv_heads // _PERSISTENT_HEADS
    if window == 0 and head_split == 1 and num_kv_heads % _PERSISTENT_HEADS == 0 and 8 <= batch * groups <= sm_count * 2:
        defs = common + _PERSISTENT_DEFINES + _defs((*((("RAGGED", 1),) if rag else ()), ("PERSISTENT", 1), ("HEADS_PER_CTA", _PERSISTENT_HEADS), ("BATCH", batch)))
        smem = 6 * _BLOCK_N * 256 + 14432 + 4 * ((12 * batch + 3) if rag else (6 * batch + 2))
        kernel, occ = _load_kernel("gated_fp8_attention_persistent_kernel", defs, smem, _PERSISTENT_THREADS)
        if occ >= 1 and 128 * 32 + 256 * 104 <= _PERSISTENT_THREADS * kernel.num_regs:
            ctas = sm_count * min(2, occ) // groups
            ws_rows = groups * (ctas + (2 * batch if rag else batch)) * _PERSISTENT_HEADS * _ROWS
            return kernel, smem, (ctas, groups, 1), (_PERSISTENT_THREADS, 1, 1), ws_rows, workspace.counters[-1], batch
    if rag:
        return None
    sliding = window > 0
    stages, waves, pf = (3, 6 if batch >= 8 else 4, 128) if not sliding else ((2, 1, 0) if 8 <= batch < 24 else (3 if 4 < batch < 8 else 2, 2, 0))
    kernel, occ, smem = _split_kernel(common, stages, pf, sliding, 0, (("GATED_ATTN_HEADS_PER_CTA", 1),))
    span, groups = max(window - 1 if sliding else num_keys, 1), num_kv_heads * head_split
    ctas = batch * groups
    num_splits = min(-(-sm_count * waves // ctas), -(-span // 128), _MAX_SPLITS, sm_count * occ // ctas)
    if num_splits < 1:
        return None
    num_splits = 1 << (num_splits.bit_length() - 1)
    chunk = -(-(-(-span // num_splits)) // (2 * _BLOCK_N)) * 2 * _BLOCK_N
    return kernel, smem, (num_splits, groups, batch), (32 * _SPLIT_WARPS, 1, 1), ctas * num_splits * _ROWS, workspace.counters[num_splits.bit_length() - 1], chunk
def gated_fp8_attention_forward(
    qkv, *, cache_loc, k_cache, v_cache, page_table, cache_seqlens, num_q_heads, num_kv_heads,
    page_size, window, cos_sin_cache=None, softmax_scale, eps, workspace, tree_attention_info=None, ragged_layout=None,
):
    batch, nt, w, rag = cache_seqlens.shape[0], qkv.shape[0], workspace, ragged_layout is not None
    hs, q_len, qb = _ragged_tile(num_q_heads, num_kv_heads) if rag else (0, nt // batch if batch >= 1 else 0, 1)
    tree = True if rag else tree_attention_info is not None
    if not rag:
        hs = _head_split(num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, q_len=q_len) if tree else int(num_kv_heads >= 1 and num_q_heads % num_kv_heads == 0 and (num_q_heads // num_kv_heads) * q_len == _ROWS)
    cs_bad = cos_sin_cache is not None and (cos_sin_cache.ndim != 2 or cos_sin_cache.shape[-1] != _HEAD_DIM or cos_sin_cache.shape[0] < 1)
    if hs == 0 or (not rag and nt != batch * q_len) or not (1 <= batch <= w.max_batch) or num_kv_heads != w.num_kv_heads or page_size not in _PAGE_SIZES or (tree and 0 < window <= _MAX_Q_LEN) or cs_bad:
        return None
    opt = ([("TREE", 1)] if tree else []) + ([("HEAD_SPLIT", hs)] if hs != 1 else [])
    if cos_sin_cache is not None:
        opt.append(("CS_MAX", cos_sin_cache.shape[0] - 1))
    ck = "Q_HEADS KV_HEADS GROUP Q_LEN PAGE_SIZE WINDOW ROPE MERGE_UNROLL".split()
    cv = (num_q_heads, num_kv_heads, num_q_heads // (num_kv_heads * hs), q_len, page_size, window, int(cos_sin_cache is not None), 8)
    common = _defs(tuple(opt) + tuple(zip(ck, cv))) + (("GATED_ATTN_M_TILES", _ROWS // 16), ("GATED_ATTN_BLOCK_N", _BLOCK_N), ("GATED_ATTN_WARPS", _SPLIT_WARPS))
    sm_cnt = _sm_count(qkv.device.index)
    if rag:
        same = type(k := w.staged_key) is tuple and k[0] is ragged_layout and k[1] is tree_attention_info
        if not same and not (qkv.is_cuda and torch.cuda.is_current_stream_capturing()):
            vl, cu_cpu = ragged_layout.verify_lens[:batch].to(torch.int32), torch.zeros(batch + 2, dtype=torch.int32)
            cu_cpu[0] = batch
            if (vlc := ragged_layout.verify_lens_cpu) is not None:
                for i_r, v_r in enumerate(vlc[:batch]):
                    cu_cpu[i_r + 2] = cu_cpu[i_r + 1] + int(v_r)
                w.ragged_cu_q[: batch + 2].copy_(cu_cpu, non_blocking=True)
            else:
                w.ragged_cu_q[:2].copy_(cu_cpu[:2], non_blocking=True)
                torch.cumsum(vl, dim=0, dtype=torch.int32, out=w.ragged_cu_q[2 : batch + 2])
            w.ragged_prefix[:batch].copy_(cache_seqlens[:batch] - vl)
            d = torch.arange(_MAX_Q_LEN, dtype=torch.int32, device=qkv.device)
            w.ragged_tree[:batch].copy_(tree_attention_info.view(batch, _MAX_Q_LEN) if tree_attention_info is not None else ((d << 16) | ((2 << d) - 1)))
            w.staged_key = (ragged_layout, tree_attention_info)
        pplan = _launch_plan(common, batch, num_kv_heads, hs, window, page_table.shape[1] * page_size, sm_cnt, w, True) if qb <= 2 else None
        if pplan is not None:
            kernel, smem, grid, block, ws_rows, counters, last_arg = pplan
            coop = True
        else:
            sliding = window > 0
            kernel, occ, smem = _split_kernel(common, 2 if sliding else 3, 0 if sliding else 128, sliding, 1)
            if occ < 1:
                return None
            ng = num_kv_heads * hs * qb
            mg = min(_MAX_SPLITS, (sm_cnt * occ) // ng)
            if mg < 1:
                return None
            g0, bp = 1 << (mg.bit_length() - 1), 1 << max(batch - 1, 0).bit_length()
            grid, coop = ((g0, ng, 1), True) if g0 >= bp else ((1, ng, batch), False)
            block, ws_rows, counters, last_arg = (32 * _SPLIT_WARPS, 1, 1), grid[0] * grid[1] * grid[2] * _ROWS, w.counters, 0
        seql, ti, mid = w.ragged_prefix, w.ragged_tree, (w.ragged_cu_q, w.counters.stride(0), nt)
    else:
        plan = _launch_plan(common, batch, num_kv_heads, hs, window, page_table.shape[1] * page_size, sm_cnt, w)
        if plan is None:
            return None
        kernel, smem, grid, block, ws_rows, counters, last_arg = plan
        seql, ti, mid, coop, nt = cache_seqlens, (tree_attention_info if tree else cache_seqlens), (), True, batch * q_len
    u, ne = w.unit_scale, qkv.new_empty
    out, ws_acc, ws_ml = ne((nt, num_q_heads * _HEAD_DIM), dtype=torch.bfloat16), ne((ws_rows, _HEAD_DIM), dtype=torch.float32), ne((ws_rows, 2), dtype=torch.float32)
    args = (
        qkv, k_cache, v_cache, page_table, seql, cache_loc.to(torch.int64), u if cos_sin_cache is None else cos_sin_cache,
        u, u, ws_acc, ws_ml, counters, out, ti, *mid, page_table.stride(0), float(softmax_scale * _LOG2E), float(eps), last_arg, page_table.shape[1],
    )
    kernel.launch(grid=grid, block=block, smem=smem, args=args, cooperative=coop)
    return out
# fmt: on
