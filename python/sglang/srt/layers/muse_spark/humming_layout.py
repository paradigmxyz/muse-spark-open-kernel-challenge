"""Qualify the installed Humming packer once. Serving only reads layout tables.

The public ModelOpt converter owns the destination ABI. Infer independent
weight-nibble and scale-lane permutations, then check every byte against two
independently generated groups. Reject coupled or unrecognized encodings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


GROUP = 2


def pack_nibbles(x):
    return x[..., ::2] | (x[..., 1::2] << 4)


def unpack_nibbles(x):
    import numpy as np

    return np.stack((x & 15, x >> 4), axis=-1).reshape(GROUP, -1)


def _holder(which, q, s, device):
    import torch
    from humming import dtypes
    from humming.config import GemmType
    from humming.layer import HummingInputSchema, HummingMethod
    from humming.schema import BaseWeightSchema

    g, n, half_k = q.shape
    k = 2 * half_k
    holder = torch.nn.Module()
    holder.num_local_experts = holder.num_experts = g
    holder.hidden_size = k if which == "w13" else n
    holder.intermediate_size_per_partition = n // 2 if which == "w13" else k
    holder.param_dtype = holder.params_dtype = torch.bfloat16
    holder.with_bias = False
    schema = BaseWeightSchema.from_config(
        {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
    )
    schema, tensors = schema.convert_humming(
        tensors={
            "weight": torch.from_numpy(q).to(device),
            "weight_scale": torch.from_numpy(s).to(device).view(torch.float8_e4m3fn),
            # Apply the actual global scale AFTER the BF16 GEMM output.
            "weight_scale_2": torch.ones(g, dtype=torch.float32, device=device),
        },
        shape_n_stacks=[n // 2, n // 2] if which == "w13" else [n],
        shape_k_stacks=[k],
        num_experts=g,
        param_dtype=torch.bfloat16,
    )
    inputs = HummingInputSchema()
    holder.weight_schemas, holder.input_schemas = {which: schema}, {which: inputs}
    for name, tensor in tensors.items():
        holder.register_parameter(which + "_" + name, torch.nn.Parameter(tensor, False))
    HummingMethod.prepare_layer_meta(
        layer=holder,
        shape_n=n,
        shape_k=k,
        pad_n_to_multiple=256,
        pad_k_to_multiple=128,
        input_schema=inputs,
        weight_schema=schema,
        has_bias=False,
        num_experts=g,
        torch_dtype=torch.bfloat16,
        sublayer_name=which,
    )
    HummingMethod.transform_humming_layer(holder, sublayer_name=which)
    meta = holder.humming_metas[which]
    if meta.a_dtype != dtypes.bfloat16 or meta.c_dtype != dtypes.bfloat16:
        raise ValueError("Humming did not select BF16 inputs and outputs")
    holder.register_buffer("locks", torch.zeros(1024, dtype=torch.int32, device=device))
    tuning = HummingMethod.get_default_tuning_configs(
        layer=holder,
        use_f16_accum=False,
        gemm_type=GemmType.GROUPED_MASKED,
        sublayer_name=which,
    )
    return holder, json.dumps(tuning)


def _bytes(holder):
    import torch

    return {
        k: v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().copy()
        for k, v in holder.state_dict().items()
    }


def _changed(a, b):
    import numpy as np

    names = [k for k in a if not np.array_equal(a[k], b[k])]
    if len(names) != 1:
        raise ValueError(f"unsupported Humming layout, changed tensors {names}")
    return names[0]


def infer_lanes(length, alphabet, transform, low, high):
    """Recover a destination-to-source permutation and its discrete value LUT."""
    import numpy as np

    index = np.arange(length, dtype=np.int32)
    offsets = np.zeros(length, dtype=np.int32)
    a, b = (
        transform(np.full(length, low, np.uint8)),
        transform(np.full(length, high, np.uint8)),
    )
    if a.size != length or b.size != length or np.any(a == b):
        raise ValueError("Humming has padded or indistinguishable lanes")
    for bit in range((length - 1).bit_length()):
        labels = np.where(index & (1 << bit), high, low).astype(np.uint8)
        observed = transform(labels)
        one = observed == b
        if not np.all(one | (observed == a)):
            raise ValueError("Humming encoding couples adjacent lanes")
        offsets |= one.astype(np.int32) << bit
    if not np.array_equal(np.sort(offsets), index):
        raise ValueError("Humming layout is not a permutation")
    labels = (index % alphabet).astype(np.uint8)
    encoded = transform(labels)
    inv = np.empty_like(index)
    inv[offsets] = index
    lut = encoded[inv[:alphabet]].copy()
    if not np.array_equal(encoded, lut[labels[offsets]]):
        raise ValueError("position-dependent Humming value encoding")
    return offsets, lut


@dataclass
class PackedProjection:
    holder: object
    which: str
    tuning: str
    weight_name: str
    scale_name: str
    weights: torch.Tensor
    scales: torch.Tensor
    weight_lut: torch.Tensor
    scale_lut: torch.Tensor
    lane_dtype: torch.dtype

    def arrays(self):
        return (self.weights, self.scales, self.weight_lut, self.scale_lut)


def marlin_nibbles(index, n, k, tile):
    ni, ki = index // k, index % k
    return (ki // 16) * (n * 16) + (ni // 64) * 1024 + tile[ki % 16, ni % 64]


def marlin_scales(index, n, k):
    logical = (index % (k // 16)) * n + index // (k // 16)
    p = (logical // 64) * 64 + (logical % 8) * 8 + (logical % 64) // 8
    return (p // 4) * 4 + (p % 2) * 2 + (p % 4) // 2


def qualify(which, layout, device):
    import numpy as np
    import torch
    from sglang.srt.layers.muse_spark.nvfp4_marlin_dequant import (
        decode_marlin_fp4_scale_bytes,
    )

    n, k = layout.n, layout.k
    q = np.zeros((GROUP, n, k // 2), np.uint8)
    s = np.full((GROUP, n, k // 16), 56, np.uint8)
    holder, tuning = _holder(which, q, s, device)
    base = _bytes(holder)

    def encode(q, s):
        return _bytes(_holder(which, q, s, device)[0])

    wn = _changed(base, encode(np.full_like(q, 0x11), s))
    sn = _changed(base, encode(q, np.full_like(s, 57)))
    if wn == sn or base[wn].size != q.size:
        raise ValueError("Humming does not expose independently packed W4 and scales")
    lane = {1: np.uint8, 2: np.int16, 4: np.int32}.get(base[sn].size // s.size)
    if lane is None or base[sn].size != s.size * np.dtype(lane).itemsize:
        raise ValueError("unsupported Humming block-scale storage")

    def weights(labels):
        q[:] = pack_nibbles(labels.reshape(n, k))
        return unpack_nibbles(encode(q, s)[wn].reshape(GROUP, -1))[0]

    wi, wl = infer_lanes(n * k, 16, weights, 0, 1)
    q.fill(0)

    def scales(labels):
        s[:] = labels.reshape(n, k // 16)
        return encode(q, s)[sn].view(lane).reshape(GROUP, -1)[0]

    si, sl = infer_lanes(n * k // 16, 127, scales, 56, 57)
    rng = np.random.default_rng(23597)
    for _ in range(2):
        q[:] = rng.integers(256, size=q.shape, dtype=np.uint8)
        s[:] = rng.integers(127, size=s.shape, dtype=np.uint8)
        actual = encode(q, s)
        expected = dict(base)
        expected[wn] = pack_nibbles(wl[unpack_nibbles(q)[:, wi]]).reshape(-1)
        expected[sn] = sl[s.reshape(GROUP, -1)[:, si]].view(np.uint8).reshape(-1)
        if actual.keys() != expected.keys() or any(
            not np.array_equal(expected[key], value) for key, value in actual.items()
        ):
            raise ValueError("Humming packer failed independent group byte validation")

    # Compose the two permutations once. Replay directly gathers from Marlin.
    tile = layout.p.cpu().numpy()
    for begin in range(0, wi.size, 1 << 19):
        ix = wi[begin : begin + (1 << 19)]
        ix[:] = marlin_nibbles(ix, n, k, tile)
    si = marlin_scales(si, n, k)
    raw = torch.arange(256, dtype=torch.int32, device="cpu").to(torch.uint8)
    codes = (
        decode_marlin_fp4_scale_bytes(raw)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .numpy()
    )
    # Serialized finite E4M3 scales have codes 0..126. Reject any other
    # processed byte during per-layer preparation, before using this LUT.
    encoded_scales = sl[np.minimum(codes, 126)]
    td = {np.uint8: torch.uint8, np.int16: torch.int16, np.int32: torch.int32}[lane]
    for name in (wn, sn):
        tensor = getattr(holder, name)
        if not tensor.is_contiguous() or name not in {
            *holder._parameters,
            *holder._buffers,
        }:
            raise ValueError(f"unsupported Humming parameter {name}")
        # Keep only the descriptor; the captured invocation supplies its storage.
        shape_only = torch.empty_like(tensor, device="meta")
        if name in holder._parameters:
            shape_only = torch.nn.Parameter(shape_only, False)
        setattr(holder, name, shape_only)
    return PackedProjection(
        holder,
        which,
        tuning,
        wn,
        sn,
        torch.from_numpy(wi).to(device),
        torch.from_numpy(si).to(device),
        torch.from_numpy(wl.astype(np.int32)).to(device),
        torch.from_numpy(encoded_scales.astype(np.int32)).to(device),
        td,
    )
