"""Muse Spark's attention on the SM90 path."""

import math

import torch

from sglang.kernels.ops.moe import muse_spark_sm90 as sm90_ops
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.muse_spark_sm90 import moe
from sglang.srt.model_executor.forward_context import get_attn_backend

OWN_MAX_TOKENS = 1 << 16


def kernels():
    """The attention kernels."""
    return sm90_ops.kernels("attention")


_module = None


def build_extensions() -> None:
    global _module
    mod = kernels()
    _module = lambda: mod


class Sm90Attention:
    """One MuseSpark1xAttention's attention (its qkv_proj and o_proj stay stock)."""

    def __init__(self, attn):
        layer = attn.attn
        if (
            attn.head_dim != HEAD_DIM
            or attn.num_heads != GROUP * attn.num_kv_heads
            or attn.num_kv_heads % 2
        ):
            raise ValueError(
                "SM90 attention: heads per rank do not match the kernel's (64-wide, 8 per KV head, KV heads in pairs)"
            )
        self.layer = layer
        self.window = (
            layer.sliding_window_size + 1
            if layer.sliding_window_size is not None and layer.sliding_window_size >= 0
            else 0
        )
        self.theta = float(attn.rotary_emb.base) if attn.rotary_emb is not None else 0.0
        self.qk_scale = float(attn.scale_query_by)
        self.sm_scale = float(layer.scaling) / self.qk_scale
        self.cfg = {
            "num_q_heads": attn.num_heads,
            "num_kv_heads": attn.num_kv_heads,
            "head_dim": attn.head_dim,
            "window": self.window,
            "rope_theta": self.theta,
            "qk_scale_factor": self.qk_scale,
            "sm_scale": self.sm_scale,
        }
        self._ones = None

    def __call__(self, qkv: torch.Tensor, forward_batch):
        mode = forward_batch.forward_mode
        length = 8
        backend = get_attn_backend()
        if (
            not mode.is_target_verify()
            or not isinstance(backend, FlashAttentionBackend)
            or backend.topk > 1
        ):
            return None
        md = backend.forward_metadata
        pool = backend.token_to_kv_pool
        if (
            pool.dtype != torch.float8_e4m3fn
            or getattr(md, "local_attn_metadata", None) is not None
        ):
            return None
        batch = forward_batch.batch_size
        if qkv.shape[0] != batch * length:
            return None
        k_cache, v_cache = backend.get_paged_mha_kv_cache(self.layer)
        if not (k_cache.is_contiguous() and v_cache.is_contiguous()):
            return None
        page_table, loc = md.page_table, forward_batch.out_cache_loc
        if self.window and backend.use_sliding_window_kv_pool:
            page_table = (
                md.swa_page_table
                if md.swa_page_table is not None
                else pool.translate_loc_from_full_to_swa(md.page_table).to(torch.int32)
            )
            loc = md.swa_out_cache_loc
        if (
            self.layer.layer_id == 0
            or getattr(forward_batch, "_sm90_seq_lens", None) is None
        ):
            forward_batch._sm90_seq_lens = md.cache_seqlens_int32 - length
        seq_lens = forward_batch._sm90_seq_lens
        if self._ones is None:
            self._ones = torch.ones(1, dtype=torch.float32, device=qkv.device)
        ks = self.layer.k_scale if self.layer.k_scale is not None else self._ones
        vs = self.layer.v_scale if self.layer.v_scale is not None else self._ones
        data = {
            "config": dict(
                self.cfg, batch=batch, q_len=length, page_size=backend.page_size
            ),
            "page_table": page_table,
            "seq_lens": seq_lens,
            "cache_loc": loc,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "k_scale": ks,
            "v_scale": vs,
        }
        return _attention(data, qkv.view(batch, length, -1)).view(batch * length, -1)


def dense_extend(
    flash_attn_with_kvcache, key_cache, value_cache, page_table, max_seq_len_k, **kw
):
    b, lmax = page_table.shape[0], int(max_seq_len_k)
    pt = page_table[:, :lmax].contiguous()
    kd = torch.empty(
        (b, lmax) + tuple(key_cache.shape[-2:]),
        dtype=key_cache.dtype,
        device=key_cache.device,
    )
    vd = torch.empty(
        (b, lmax) + tuple(value_cache.shape[-2:]),
        dtype=value_cache.dtype,
        device=value_cache.device,
    )
    moe.kernels().dense_kv(key_cache, value_cache, pt, 1, kd, vd)
    return flash_attn_with_kvcache(
        k_cache=kd, v_cache=vd, page_table=None, **dict(kw, num_splits=1)
    )


_OWN: dict = {}


def own_workspace(device) -> dict:
    """The prefill kernel's plan (meta) and split-unit partials, allocated once (before any capture)."""
    if "meta" not in _OWN:
        ext = kernels()
        _OWN["meta"] = torch.zeros(
            (ext.attn_prefill_meta_ints(OWN_MAX_TOKENS, BS_MAX),),
            dtype=torch.int32,
            device=device,
        )
        _OWN["part"] = torch.empty(
            (ext.attn_prefill_part_floats(),), dtype=torch.float32, device=device
        )
        _OWN["one"] = torch.ones((1,), dtype=torch.float32, device=device)
    return _OWN


def _descale(t):
    if t.dim() == 2 and t.stride() == (0, 0):
        return t.as_strided((1,), (1,))
    return t.contiguous()


def full_prefill(fa, layer, metadata, key_cache, value_cache, page_table, kw):
    """A full-attention layer's eager prefill on the SM90 kernel (FA3 for the requests past its buffer) or on FA3 over
    dense keys; None for FA3 as it is (other key layouts, a capturing stream)."""
    if key_cache.shape[-2] * key_cache.shape[-1] * key_cache.element_size() != 128:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    if not layer.logit_cap and kw["q"].shape[0] <= OWN_MAX_TOKENS:
        rest = own_rest(
            page_table, kw["cache_seqlens"], kw["cu_seqlens_q"], metadata.max_seq_len_k
        )
        return own_extend(fa, key_cache, value_cache, page_table, rest, **kw)
    return dense_extend(
        fa,
        key_cache,
        value_cache,
        page_table,
        min(int(metadata.max_seq_len_k), page_table.shape[1]),
        **kw,
    )


def own_extend(
    flash_attn_with_kvcache, key_cache, value_cache, page_table, cuq_rest, **kw
):

    q, out = kw["q"], kw.get("out")
    if out is None:
        out = torch.empty(
            q.shape[:-1] + (value_cache.shape[-1],),
            dtype=torch.bfloat16,
            device=q.device,
        )
    ws = own_workspace(q.device)
    kd, vd = kv_buffers(q.device)
    n = OWN_KEYS * 128
    qd, kd_s, vd_s = (kw.get(k) for k in ("q_descale", "k_descale", "v_descale"))
    kernels().attn_prefill_full(
        q,
        key_cache,
        value_cache,
        page_table,
        kw["cache_seqlens"],
        kw["cu_seqlens_q"],
        ws["one"] if qd is None else _descale(qd),
        ws["one"] if kd_s is None else _descale(kd_s),
        ws["one"] if vd_s is None else _descale(vd_s),
        out,
        kd.view(-1).view(torch.uint8)[:n],
        vd.view(-1).view(torch.uint8)[:n],
        ws["meta"],
        ws["part"],
        float(kw["softmax_scale"]),
    )
    if cuq_rest is not None:
        flash_attn_with_kvcache(
            **dict(
                kw,
                out=out,
                num_splits=1,
                k_cache=key_cache,
                v_cache=value_cache,
                page_table=page_table,
                cu_seqlens_q=cuq_rest,
            )
        )
    return out


def own_rest(page_table, cache_seqlens, cu_seqlens_q, max_seq_len_k):
    """An eager call's FA3 ranges for the requests past the prefill kernel's buffer."""

    b = page_table.shape[0]
    if b * ((int(max_seq_len_k) + 319) // 320 * 320) <= OWN_KEYS:
        return None
    cu = cu_seqlens_q[: b + 1]
    pl = torch.where(cu[1:] - cu[:-1] > 0, (cache_seqlens[:b] + 319) // 320 * 320, 0)
    k_own = (torch.cumsum(pl, 0) <= OWN_KEYS).to(torch.int32).sum()
    idx = torch.arange(b + 1, device=cu.device)
    return torch.where(idx <= k_own, cu.gather(0, k_own.view(1).to(torch.int64)), cu)


HEAD_DIM = 64

GROUP = 8

BLOCK_KEYS = 64

PROGRAMS_PER_SM = 2

MAX_CLUSTER = 16

_INV_FREQ: dict = {}

_SMS: dict = {}

_DUMMY: dict = {}

_CLUSTERS: dict = {}

_COUNTERS: dict = {}

_BALANCE: dict = {}


def _sm_count(device) -> int:
    if device not in _SMS:
        _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _SMS[device]


def _max_clusters(module, length: int, page: int, size: int) -> int:
    key = (length, page, size)
    if key not in _CLUSTERS:
        _CLUSTERS[key] = module.max_clusters(length, page, size)
    return _CLUSTERS[key]


def _balance(device) -> torch.Tensor:
    if device not in _BALANCE:
        _BALANCE[device] = torch.zeros(512, dtype=torch.int32, device=device)
    return _BALANCE[device]


def _counters(device, n: int) -> torch.Tensor:
    if (device, n) not in _COUNTERS:
        _COUNTERS[(device, n)] = torch.zeros(n, dtype=torch.int32, device=device)
    return _COUNTERS[(device, n)]


def _dummy(device, dtype) -> torch.Tensor:
    key = (device, dtype)
    if key not in _DUMMY:
        _DUMMY[key] = torch.zeros(1, dtype=dtype, device=device)
    return _DUMMY[key]


def _inv_freq(theta: float, device) -> torch.Tensor:
    key = (theta, device)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = 1.0 / (
            theta ** (torch.arange(0, HEAD_DIM, 2, device=device).float() / HEAD_DIM)
        )
    return _INV_FREQ[key]


BALANCE_FW = 19

BALANCE_PEN = 6


def _attention(data, qkv: torch.Tensor) -> torch.Tensor:
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, page, window = (
        cfg["num_q_heads"],
        cfg["num_kv_heads"],
        cfg["page_size"],
        cfg["window"],
    )
    assert (
        cfg["head_dim"] == HEAD_DIM
        and hq == GROUP * hkv
        and hkv % 2 == 0
        and length in (1, 8)
    )
    module = _module()
    if qkv.data_ptr() % 16:
        qkv = qkv.clone()
    device = qkv.device
    pairs = hkv // 2
    rows = 2 * GROUP * length
    page_table = data["page_table"]
    capacity = page_table.shape[1] * page
    keys = min(capacity, window) if window else capacity
    base = batch * pairs
    splits = max(
        1, min(-(-keys // BLOCK_KEYS), PROGRAMS_PER_SM * _sm_count(device) // base)
    )
    if window:
        splits = next(
            (
                s
                for s in range(min(splits, MAX_CLUSTER), 0, -1)
                if base <= _max_clusters(module, length, page, s)
            ),
            1,
        )
    fits = splits <= MAX_CLUSTER and base <= _max_clusters(module, length, page, splits)
    if splits == 1 or fits:
        mode = 0
    elif splits > MAX_CLUSTER:
        clusters = max(
            1,
            min(
                MAX_CLUSTER,
                _max_clusters(module, length, page, MAX_CLUSTER) // base,
                splits // MAX_CLUSTER,
            ),
        )
        splits, mode = clusters * MAX_CLUSTER, 3
    else:
        mode = 2
    slots = PROGRAMS_PER_SM * (_sm_count(device) // pairs)
    if (
        mode == 2
        and BALANCE_FW
        and length == 8
        and not window
        and not cfg["rope_theta"]
        and batch <= 32
        and keys >= 2048 * splits
        and batch * (-(-capacity // BLOCK_KEYS) + BALANCE_PEN) * 16 * slots < 2**32
    ):
        splits, mode = slots + batch, 4
    out = torch.empty(
        (batch, length, hq * HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    f32 = _dummy(device, torch.float32)
    if mode or length > 1:
        n = (
            pairs * splits
            if mode == 4
            else base * (splits + (splits // MAX_CLUSTER if mode == 3 else 0))
        ) * rows
        part_acc = torch.empty(n * HEAD_DIM, dtype=torch.float32, device=device)
        part_m = torch.empty(n, dtype=torch.float32, device=device)
        part_l = torch.empty(n, dtype=torch.float32, device=device)
    else:
        part_acc = part_m = part_l = f32
    rope = bool(cfg["rope_theta"])
    module.attention(
        qkv,
        data["k_cache"],
        data["v_cache"],
        page_table,
        data["seq_lens"],
        data["cache_loc"],
        _inv_freq(cfg["rope_theta"], device) if rope else f32,
        data["k_scale"],
        data["v_scale"],
        out,
        part_acc,
        part_m,
        part_l,
        _counters(device, base * rows)
        if mode == 3
        else _balance(device)
        if mode == 4
        else _dummy(device, torch.int32),
        batch,
        length,
        page,
        hq,
        hkv,
        window,
        int(rope),
        splits,
        mode | (BALANCE_FW << 8) | (BALANCE_PEN << 16),
        float(cfg["sm_scale"]) * float(cfg["qk_scale_factor"]) / math.log(2.0),
    )
    return out


BS_MAX = 64
PACKED_KEYS = 1 << 20
OWN_KEYS = 6552 * 160
_ST = {}


def kv_buffers(device):
    if "kv" not in _ST:
        f8 = dict(dtype=torch.float8_e4m3fn, device=device)
        _ST["kv"] = (
            torch.empty((PACKED_KEYS, 2, 64), **f8),
            torch.empty((PACKED_KEYS, 2, 64), **f8),
        )
    return _ST["kv"]
