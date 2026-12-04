"""Muse Spark gated attention for DFlash verify blocks (q_len 8) on Hopper.

One fused kernel per layer and verify step replaces FusedQKNorm + the FP8 KV store + flash_attn_with_kvcache +
FusedRMSNormGate: q / k RMS-normalized per head, interleaved RoPE on sliding layers, the block's K / V written to the
FP8 cache, causal attention inside the 8-token block over the paged FP8 cache (QK^T and PV on FP8 tensor cores, the
queries rounded to E4M3 as FA3 does), then rmsnorm(attention) * sigmoid(gate).

Launch plans depend only on (batch, window, page-table width), so a captured CUDA graph keeps its plan; every length is
read on the device. Derived from Open Kernel Challenge entries released under the Apache License 2.0
(alygg77/okc-muse-spark-kernels v298, with portions from vjeux/okc-2026).
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

HEAD_DIM = 64
Q_LEN = 8
_PAIR_Q_HEADS = 16  # the kernel's unit of work: one pair of KV heads, 16 query heads
_TILE_KEYS = 64
_LOG2E = 1.4426950408889634
_COOP_BIT, _PDL_BIT = 1, 16
# FP32 split-KV accumulator rows, at least: one copy per split needs batch * pairs * splits * 8 * 16 <= 2 * SMs * 128.
_WORKSPACE_ROWS = 1 << 15
# Per-request grids run slightly below the CTA target (finalize tail). Measured on H200.
_HEADROOM = (21, 22)

CUDA_FILE = "attention/muse_gated_attn_verify.cuh"


@cache_once
def _module():
    # P is FP8 with FA3's 2^8 headroom against each 64-key tile's row max, on every layer. FA3 offsets against its
    # running max in its own block order instead, so a key 18+ binades below a larger score can be kept by one and
    # dropped by the other, as it already can between FA3's own split plans.
    return load_jit(
        "muse_gated_attn_verify",
        cuda_files=[CUDA_FILE],
        cuda_wrappers=[("run", "sglang::MuseGatedAttnVerify::run")],
    )


def prepare(device=None, allow_coop=True) -> None:
    """Compile (with ``device``, also allocate) at load time, before graph capture."""
    if device is None:
        _module()
    else:
        MuseGatedAttnVerify.get(device, allow_coop)


def _plan(batch: int, pairs: int, window: int, max_pages: int, page: int, num_sms: int, allow_coop: bool) -> dict:
    """n_splits CTAs per (request, KV pair), or flat (one pass over all requests' keys: full layers with several
    requests); nc workspace copies, one per split, so the finalize adds the splits in a fixed order (bitwise
    deterministic); coop = grid-wide finalize (the host drops it when the grid cannot be resident)."""
    target = 2 * num_sms
    if not window and batch > 1:
        n = max(1, target // pairs)
        p = dict(n_splits=n, flat=1, nc=1, coop=int(n * pairs <= target))
    else:
        keys = min(window + Q_LEN - 1, max_pages * page) if window else max_pages * page
        tiles = max(1, (keys + _TILE_KEYS - 1) // _TILE_KEYS)
        reqs = batch * pairs
        if not window:
            n = max(1, min(tiles, (target * _HEADROOM[0] // _HEADROOM[1]) // reqs))
            p = dict(n_splits=n, flat=0, nc=n, coop=int(n >= 64 and n * reqs <= target))
        else:
            quota = target if reqs < 16 or reqs >= 24 else num_sms
            n = max(1, min(tiles, quota // reqs))
            p = dict(n_splits=n, flat=0, nc=n, coop=1)
    if not allow_coop:
        p["coop"] = 0
    return p


def verify_attention_supported(num_q_heads: int, num_kv_heads: int, head_dim: int) -> bool:
    return head_dim == HEAD_DIM and num_q_heads == 8 * num_kv_heads and num_kv_heads % 2 == 0


class MuseGatedAttnVerify:
    """Per-device state: the split-KV workspace (the last CTA of each (request, KV pair) re-zeroes its rows, so one
    workspace serves every layer and graph bucket) and the RoPE frequency tables."""

    _per_device: dict[torch.device, "MuseGatedAttnVerify"] = {}

    def __init__(self, device: torch.device, allow_coop: bool):
        self.device = device
        self.allow_coop = allow_coop
        self.num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.rows = max(_WORKSPACE_ROWS, 2 * self.num_sms * Q_LEN * _PAIR_Q_HEADS)
        self.ws = (
            torch.zeros(self.rows * HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(self.rows, dtype=torch.float32, device=device),
            torch.zeros(self.rows, dtype=torch.int32, device=device),
        )
        self.one = torch.ones((), dtype=torch.float32, device=device)
        self._inv_freq: dict[float, torch.Tensor] = {}
        _module()

    @classmethod
    def get(cls, device: torch.device, allow_coop: bool = True) -> "MuseGatedAttnVerify":
        if device not in cls._per_device:
            cls._per_device[device] = cls(device, allow_coop)
        return cls._per_device[device]

    def inv_freq(self, theta: float) -> torch.Tensor:
        if theta not in self._inv_freq:
            if theta:
                t = 1.0 / (theta ** (torch.arange(0, HEAD_DIM, 2, device=self.device).float() / HEAD_DIM))
            else:
                t = torch.zeros(HEAD_DIM // 2, device=self.device)
            self._inv_freq[theta] = t.float().contiguous()
        return self._inv_freq[theta]

    def __call__(
        self,
        qkv: torch.Tensor,
        seq_lens: torch.Tensor,
        cache_loc: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        page_table: torch.Tensor,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        window: int,
        rope_theta: float,
        softmax_scale: float,
        page_size: int = 1,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        rope_table: torch.Tensor | None = None,
        pdl: bool = False,
    ) -> torch.Tensor:
        """qkv bf16 [B * 8, (2 Hq + 2 Hkv) * 64] (q | k | v | gate); seq_lens int32 [B], cached tokens before the
        block (positions are seq_lens + 0..7); cache_loc int64 [B * 8], this layer's write rows; k_buf / v_buf the
        layer's FP8 pool buffers; page_table int32 [B, max_pages], this layer's (the SWA table on sliding layers);
        window 2048 or 0; rope_theta 0 = no RoPE; rope_table: SGLang's cos / sin cache, fp32 [positions, 64]
        (cos | sin), read instead of computing the angles from rope_theta. pdl: PDL launch; the kernel right before
        must be the one writing qkv, the only input read after the wait. Returns bf16 [B * 8, Hq * 64]."""
        rope, freqs = (1 if rope_theta else 0), self.inv_freq(float(rope_theta))
        if rope and rope_table is not None:
            if rope_table.dtype != torch.float32 or rope_table.shape[-1] != HEAD_DIM or not rope_table.is_contiguous():
                raise ValueError("the RoPE table must be contiguous fp32 [positions, 64]")
            rope, freqs = 2, rope_table
        batch = seq_lens.numel()
        pairs = num_kv_heads // 2
        p = _plan(batch, pairs, window, page_table.shape[1], page_size, self.num_sms, self.allow_coop)
        assert batch * pairs * p["nc"] * Q_LEN * _PAIR_Q_HEADS <= self.rows, "workspace too small"
        out = torch.empty((batch * Q_LEN, num_q_heads * HEAD_DIM), dtype=torch.bfloat16, device=qkv.device)
        kc = k_buf.view(-1, page_size, num_kv_heads, HEAD_DIM)
        vc = v_buf.view(-1, page_size, num_kv_heads, HEAD_DIM)
        _module().run(
            qkv, seq_lens, cache_loc, kc, vc, page_table, self.one if k_scale is None else k_scale,
            self.one if v_scale is None else v_scale, freqs, out,
            *self.ws, batch, num_q_heads, num_kv_heads, page_size, window, rope,
            p["n_splits"], p["flat"], p["nc"], softmax_scale * _LOG2E, p["coop"] << _COOP_BIT | int(pdl) << _PDL_BIT,
        )
        return out
