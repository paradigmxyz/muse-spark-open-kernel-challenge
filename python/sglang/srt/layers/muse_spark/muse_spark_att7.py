# Fused gated attention for Muse Spark's attention layers on target-verify steps (Hopper).
# The CUDA kernel (ATT7_CUDA_SRC), its C++ declaration, the launch plan (_plan7) and its tuned entries (_TUNED7) come
# from alygg77's okc-muse-spark-kernels kernels/muse_decode_layer.py (Apache-2.0, commit 6cae49a), as carried by
# keell0renz/muse-open-kernel-challenge (Apache-2.0, commit 8e30e1b); portions Copyright vjeux
# (https://github.com/vjeux/okc-2026, Apache-2.0). Changed: wired into SGLang's target-verify step, its
# experiment switches folded at their values.
"""ATT7: QK RMS norm (and RoPE on the sliding-window layers), the FP8 KV store, attention over the paged FP8 cache and
the output RMS norm with its sigmoid gate, in one kernel, on a target-verify step of 8 tokens per request. Serves the
full-attention layers (no RoPE, no window) and the sliding-window layers (RoPE, window). Replaces
MuseSpark1xAttention.gated_attention there; every other case keeps FA3.

Sliding-window layers keep their KV in the hybrid pool's SWA sub-pool: their page table and write slots are the ones
FA3 built for the step (its forward metadata), so the kernel reads and writes exactly the slots FA3 would.

QK^T runs on FP8 tensor cores with queries rounded to E4M3 and PV on an FP8 wgmma with P in E4M3, as SGLang's FA3
FP8 path does; splits merge in FP32. The launch plan depends only on the batch size, the window and the page table's
width, so a CUDA graph captured for one batch size stays valid for every context length.
Set SGLANG_ENABLE_MUSE_SPARK_ATT7_VERIFY=0 to turn it off.
"""

import hashlib
import logging

import torch

from sglang.kernels.jit.utils import KERNEL_PATH
from sglang.srt.environ import envs
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.speculative.dflash_info import DFlashVerifyInput

logger = logging.getLogger(__name__)

LOG2E = 1.4426950408889634
BLOCK = 8  # DFlash verify block (q_len)
HEAD_DIM = 64
NORM_EPS = 1e-5  # the kernel's RMS norm epsilon

# key share of the first CTA on each SM of a cooperative grid with two CTAs per SM, in 1/2048 of the pair's keys
# (1024 = even): single-request grids, flat grids
OKC_W0_PR = 1024
OKC_W0_L8 = 1090

ATT7_CUDA_SRC = (KERNEL_PATH / "csrc" / "muse_spark" / "att7.cu").read_text(
    encoding="utf-8"
)

ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor rope_table, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma, int64_t pf_ptr, int64_t pf_bytes);
"""


def _plan7(B, pairs, L, window, max_pages, P, device):
    """Launch plan for a verify step (q_len L = 8): n_splits CTAs per (request, KV pair) or, flat, per KV pair over
    all requests; nc workspace copies; coop: every CTA of a per-request grid finalizes a slice of the rows."""
    sms = _num_sms7(device)
    target = 2 * sms
    if not window and 1 < B <= 512:
        # full layer, several requests: equal shares of all requests' keys, one CTA pass per SM pair, one workspace
        # copy (the 16-byte merge atomics and the parity barriers keep the end-of-run contention low)
        return dict(n_splits=max(1, target // pairs), flat=1, nc=1)
    keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
    tiles = max(1, (keys_max + 63) // 64)
    reqs = B * pairs
    if not window:
        # one long request: plain split-KV over about two CTAs per SM, up to 8 workspace copies
        n = max(1, min(tiles, ((target * 21) // 22) // reqs))
        return dict(n_splits=n, flat=0, nc=max(1, min(n, 8)))
    # sliding window: plain split-KV with the cooperative finalize (every CTA normalizes a slice of the rows); about
    # two CTAs per SM, one per SM from 16 to 23 requests
    n = max(1, min(tiles, (sms if 16 <= reqs < 24 else target) // reqs))
    return dict(n_splits=n, flat=0, nc=1, coop=1)


_TUNED7 = {
    # 32 requests on a sliding-window layer: 4 splits per request (one CTA per SM) instead of the plan's 8
    (32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
}


_NUM_SMS7 = {}


def _num_sms7(device):
    key = str(device)
    if key not in _NUM_SMS7:
        _NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS7[key]


# layers: layer index -> (window, the layer's RoPE or None) for the layers ATT7 serves; first: the lowest such index
_STATE = {
    "mod": None,
    "failed": False,
    "bufs": {},
    "layers": {},
    "first": None,
    "fallbacks": set(),
    "served": False,
}


def enabled() -> bool:
    return envs.SGLANG_ENABLE_MUSE_SPARK_ATT7_VERIFY.get() and not _STATE["failed"]


def _build():
    from torch.utils.cpp_extension import load_inline

    cap = torch.cuda.get_device_capability()
    if cap[0] != 9:
        raise RuntimeError(f"ATT7 needs sm_90, got sm_{cap[0]}{cap[1]}")
    name = (
        "muse_spark_att7_"
        + hashlib.sha1((ATT7_CUDA_SRC + ATT7_CPP_SRC).encode()).hexdigest()[:16]
    )
    return load_inline(
        name,
        cpp_sources=ATT7_CPP_SRC,
        cuda_sources=ATT7_CUDA_SRC,
        functions=["run"],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--expt-relaxed-constexpr",
        ],
    )


def _bufs(device):
    """Per-device buffers, made once before any CUDA graph is captured: the split accumulators (zero between calls,
    the last CTA resets them), the unused cluster scratch, unit KV scales and the zero RoPE table of full layers."""
    key = str(device)
    b = _STATE["bufs"].get(key)
    if b is None:
        n = (
            1 << 15
        )  # workspace rows (batch x KV pairs x copies x q_len x 16); larger plans fall back to FA3
        b = dict(
            ws_acc=torch.zeros(n * 64, dtype=torch.float32, device=device),
            ws_l=torch.zeros(n, dtype=torch.float32, device=device),
            ws_cnt=torch.zeros(n, dtype=torch.int32, device=device),
            scratch=torch.zeros(1 << 20, dtype=torch.float32, device=device),
            bar=torch.zeros(1 << 12, dtype=torch.int32, device=device),
            one=torch.ones((), dtype=torch.float32, device=device),
            rope_table=torch.zeros((1, HEAD_DIM), dtype=torch.float32, device=device),
            rows=n,
        )
        _STATE["bufs"][key] = b
    return b


def _device():
    return torch.device("cuda", torch.cuda.current_device())


def prepare(device=None) -> bool:
    """Build the extension and its buffers; call before CUDA graph capture (model init). False if unavailable."""
    if not enabled():
        return False
    if _STATE["mod"] is None:
        try:
            dev = _device() if device is None else torch.device(device)
            _STATE["mod"] = _build()
            _bufs(dev)
            _num_sms7(dev)
        except Exception as exc:  # no nvcc, not Hopper, ...: stay on FA3
            _STATE["failed"] = True
            logger.warning(
                "ATT7 fused verify attention unavailable, using FA3: %s", exc
            )
            return False
    return True


def _layer_ok(layer) -> bool:
    return (
        layer.use_o_gate
        and layer.use_o_norm
        and layer.use_qk_norm
        and layer.head_dim == HEAD_DIM
        and layer.num_kv_heads == 2
        and layer.num_heads == 16
        and abs(layer.norm_eps - NORM_EPS) < 1e-12
        and layer.attn.k_scale is None
        and layer.attn.v_scale is None
    )


def _rope_ok(rope) -> bool:
    """Whether the kernel applies this RoPE: interleaved pairs (GPT-J / non-NeoX style) over the whole head, read
    from the module's cos / sin cache at the token's position, positions counted from 0."""
    return (
        type(rope).__name__ == "RotaryEmbedding"
        and not rope.is_neox_style
        and rope.rotary_dim == HEAD_DIM
        and rope.head_size == HEAD_DIM
        and rope.position_start == 0
    )


def _rope_table(rope, device):
    """The RoPE's [positions, 64] fp32 cos | sin cache, the table stock's fused QK norm reads, or None if it is not
    in the form the kernel reads. Taken at each call: the module may replace the tensor."""
    table = rope.cos_sin_cache
    if (
        table.dtype != torch.float32
        or table.dim() != 2
        or table.shape[1] != HEAD_DIM
        or table.device != device
        or not table.is_contiguous()
    ):
        return None
    return table


def register_layer(layer) -> bool:
    """Called by each attention layer at model init, once its RoPE and attention modules exist: records the layers
    ATT7 serves (full attention without RoPE, sliding window with RoPE) and builds ATT7. False: the layer keeps FA3."""
    if not enabled() or not _layer_ok(layer):
        return False
    sw = layer.attn.sliding_window_size
    if layer.rotary_emb is None and sw < 0:
        window = 0
    elif layer.rotary_emb is not None and sw > 0:
        window = (
            sw + 1
        )  # SGLang (FA3's left window) counts the keys before the query; ATT7's window includes it
    else:
        return False
    if not prepare():
        return False
    if window and not _rope_ok(layer.rotary_emb):
        return False
    _STATE["layers"][layer.layer_idx] = (window, layer.rotary_emb if window else None)
    first = _STATE["first"]
    _STATE["first"] = layer.layer_idx if first is None else min(first, layer.layer_idx)
    return True


def _swa_tables(backend: FlashAttentionBackend, B: int, T: int):
    """The SWA sub-pool's page table (B rows) and write slots (T) of this verify step, as FA3 built them, or None."""
    md = backend.forward_metadata
    if (
        md is None
        or not backend.use_sliding_window_kv_pool
        or backend.kv_index_translator.is_translating
    ):
        return None
    pt, loc = md.swa_page_table, md.swa_out_cache_loc
    if (
        pt is None
        or loc is None
        or pt.dtype != torch.int32
        or pt.dim() != 2
        or pt.shape[0] < B
        or loc.dtype != torch.int64
        or loc.dim() != 1
        or loc.shape[0] != T
        or not loc.is_contiguous()
    ):
        return None
    pt = pt[:B]
    if not pt.is_contiguous():
        return None
    return pt, loc


def _fallback(layer, reason: str):
    """FA3 for this layer on this step. Logged once per layer kind and reason: a fallback taken while a CUDA graph is
    captured holds for every replay of that graph, so a silent one would leave the run on FA3 unnoticed."""
    spec = _STATE["layers"].get(layer.layer_idx)
    kind = "unregistered" if spec is None else ("sliding" if spec[0] else "full")
    if (kind, reason) not in _STATE["fallbacks"]:
        _STATE["fallbacks"].add((kind, reason))
        logger.warning(
            "ATT7 off for %s layers on verify steps (%s), using FA3", kind, reason
        )
    return None


def _unsupported(layer, spec, qkv, positions, forward_batch, kv_pool, backend):
    """Why ATT7 cannot serve this verify step for the layer, or None."""
    if spec is None or not _layer_ok(layer):
        return "layer not registered"
    if not isinstance(backend, FlashAttentionBackend):
        return f"attention backend {type(backend).__name__}, not FA3"
    spec_info = forward_batch.spec_info
    if not isinstance(spec_info, DFlashVerifyInput):
        return "not a DFLASH verify step"
    T = qkv.shape[0]
    if spec_info.draft_token_num != BLOCK:
        return f"verify blocks of {spec_info.draft_token_num} tokens, the kernel serves {BLOCK}"
    if T == 0 or T % BLOCK or positions.shape[0] != T:
        return f"{T} tokens, not whole blocks of {BLOCK}"
    if (
        qkv.dtype != torch.bfloat16
        or not qkv.is_contiguous()
        or qkv.shape[1] != 2 * layer.q_size + 2 * layer.kv_size
    ):
        return "qkv layout"
    if (
        forward_batch.dcp_kv_mask is not None
        or kv_pool.page_size != 1
        or spec_info.ragged_verify_layout is not None
    ):
        return "decode context parallel, page size or ragged verify layout"
    if T // BLOCK > 512:
        return f"batch {T // BLOCK} over 512"
    cache_loc = forward_batch.out_cache_loc
    if cache_loc is None or cache_loc.shape[0] != T:
        return "out_cache_loc"
    # FA3's req_to_token holds the pool's physical slots unless a KV index translator is
    # active (unified pools, a fused draft); then the layer stays on FA3.
    if backend.kv_index_translator.is_translating:
        return "no physical req_to_token from FA3"
    return None


def _step_tables(layer, positions, forward_batch, backend, B: int):
    """The requests' prefix lengths (the block's first position), full-pool page tables and
    write slots. Built once per forward pass (in a captured graph: once per replay), at the
    first layer ATT7 serves; later layers reuse them."""
    if layer.layer_idx == _STATE["first"] or _STATE.get("meta_fb") is not forward_batch:
        seq = positions.view(B, BLOCK)[:, 0].to(torch.int32)
        pt = backend.req_to_token[forward_batch.req_pool_indices[:B]]
        if pt.dtype != torch.int32:
            pt = pt.to(torch.int32)
        _STATE["meta"] = (
            seq,
            pt.contiguous(),
            forward_batch.out_cache_loc.to(torch.int64),
        )
        _STATE["meta_fb"] = forward_batch
    return _STATE["meta"]


def _launch_flags(plan: dict, B: int, device) -> int:
    """The kernel's launch flags: bit 1 cooperative finalize, bits 2-13 w0."""
    n_splits, flat = plan["n_splits"], plan["flat"]
    if flat:
        coop = int(plan.get("coop", int(n_splits <= 2 * _num_sms7(device))))
    else:
        coop = int(
            plan.get(
                "coop",
                0 if n_splits < 64 else int(n_splits * B <= 2 * _num_sms7(device)),
            )
        )
    w0 = int(
        plan.get(
            "w0",
            OKC_W0_L8
            if (flat and coop)
            else (OKC_W0_PR if (coop and not flat and B == 1) else 1024),
        )
    )
    return (coop << 1) | (min(max(w0, 0), 4095) << 2)


def verify_attention(
    layer, qkv: torch.Tensor, positions: torch.Tensor, forward_batch, kv_pool, backend
):
    """ATT7 for one attention layer on a target-verify step, or None to fall back to FA3."""
    mod = _STATE["mod"]
    spec = _STATE["layers"].get(layer.layer_idx)
    if mod is None:
        return None  # not built: prepare() said why
    reason = _unsupported(layer, spec, qkv, positions, forward_batch, kv_pool, backend)
    if reason is not None:
        return _fallback(layer, reason)
    T = qkv.shape[0]
    B = T // BLOCK
    seq, pt, loc = _step_tables(layer, positions, forward_batch, backend, B)
    if seq.shape[0] != B:
        return _fallback(layer, "cached step metadata")
    window, rope = spec
    rope_table = None
    if window:
        swa = _swa_tables(backend, B, T)
        if swa is None:
            return _fallback(layer, "no SWA page table or write slots from FA3")
        pt, loc = swa
        rope_table = _rope_table(rope, qkv.device)
        if rope_table is None:
            return _fallback(layer, "RoPE cos / sin cache not a contiguous fp32 table")
    k_buf = kv_pool.get_key_buffer(layer.layer_idx)
    v_buf = kv_pool.get_value_buffer(layer.layer_idx)
    if (
        k_buf.dtype != torch.float8_e4m3fn
        or v_buf.dtype != torch.float8_e4m3fn
        or not k_buf.is_contiguous()
    ):
        return _fallback(layer, "KV cache not contiguous FP8 E4M3")
    device = qkv.device
    b = _bufs(device)
    plan = _plan7(B, 1, BLOCK, window, pt.shape[1], 1, device)
    tuned = _TUNED7.get((B, BLOCK, bool(window), 1))
    if tuned:
        plan = dict(plan, **tuned)
    n_splits, flat, nc = plan["n_splits"], plan["flat"], plan["nc"]
    if B * nc * BLOCK * 16 > b["rows"]:
        return _fallback(layer, "plan")
    if not _STATE["served"]:
        _STATE["served"] = True
        full = sum(1 for w, _ in _STATE["layers"].values() if not w)
        logger.info(
            "ATT7 serves verify attention on %d full and %d sliding layers",
            full,
            len(_STATE["layers"]) - full,
        )
    out = torch.empty(
        (B, BLOCK, layer.num_heads * HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    mod.run(
        qkv,
        seq,
        loc,
        k_buf.view(-1, 1, 2, HEAD_DIM),
        v_buf.view(-1, 1, 2, HEAD_DIM),
        pt,
        b["one"],
        b["one"],
        rope_table if window else b["rope_table"],
        out,
        b["ws_acc"],
        b["ws_l"],
        b["ws_cnt"],
        B,
        BLOCK,
        layer.num_heads,
        2,
        1,
        window,
        1 if window else 0,
        n_splits,
        flat,
        nc,
        float(layer.scaling) * LOG2E,
        None,
        0,
        1,
        b["scratch"],
        b["bar"],
        _launch_flags(plan, B, device),
        0,
        0,
    )
    return out.view(T, layer.num_heads * HEAD_DIM)
