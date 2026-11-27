"""Hardware- and shape-keyed launch configs for the Muse Spark Triton norm ops.

Mirrors the FlashInfer autotune-config pattern (a JSON per GPU, keyed on shape):
``configs/muse_spark/<hardware_key>.json`` next to this module holds, per op, an
ordered list of rules ``{"when": {...}, <launch_param>: <val>, ...}`` (first match
wins). Each op passes a portable default to :func:`resolve`, used whenever no
rule matches (including when no file exists for the GPU).

``<hardware_key>`` is the normalized device name on CUDA (``NVIDIA_GB300``).
``when`` keys are ``<param>`` (equality) or ``<param>_{lt,le,ge,gt,eq}``.
"""

from __future__ import annotations

import json
import logging
import operator
from functools import lru_cache
from pathlib import Path
from typing import Callable

import torch

logger = logging.getLogger(__name__)

_CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "muse_spark"
_METADATA_KEY = "_metadata"

# fmt: off
_FP4_SHAPE = {"local_experts": 32, "top_k": 8}
_H200 = {"muse_spark": {
    "hopper_bf16_cublaslt": [{"when": {"n": n, "k": k, "version": 130101}, "algo": 66, "m": m} for n, k, m in (
        (2304, 8192, {
            "144": [317, 3, 7], "240": [134, 2, 9], "320 352 384": [17, 0, 4], "416": [326, 1, 4], "448": [193, 2, 8],
            "480": [135, 2, 9], "704 768": [20, 3, 7], "1280": [495, 7, 5], "2304": [137, 2, 2], "2560": [404, 3, 5],
            "2816": [31, 6, 5], "3328": [459, 3, 5], "3840 7680": [409, 3, 2], "5120": [406, 3, 5], "6144": [460, 1, 3],
            "6656 13312": [407, 3, 5], "8704 14336": [457, 1, 2], "9728": [408, 3, 2], "10240 15872": [20, 0, 3],
            "10752 11776": [405, 1, 3], "12288": [460, 3, 5], "12800": [29, 3, 5], "13824": [403, 3, 5], "15360": [457, 3, 5], "16384": [493, 1, 2],
        }),
        (8192, 1024, {
            "448 512 704 768 1024 1280 1536": [20, 1, 3], "640 832 960 2560 11776 12800": [29, 1, 3],
            "896": [165, 0, 3], "1792 3584 4608 7168 8192 10752 13824 14848": [201, 2, 5],
            "2048 5632 7680 11264": [184, 2, 5], "2304": [184, 0, 3], "2816": [189, 2, 5], "3072": [166, 2, 5],
            "3328": [20, 2, 5], "3840": [184, 2, 2], "4096": [165, 2, 5], "5120": [460, 3, 5],
            "6144 12288 13312 14336": [409, 1, 3], "6656": [459, 3, 5], "8704": [20, 3, 5], "9216": [405, 3, 5],
            "9728": [406, 3, 5], "10240 16384": [408, 1, 3], "15360": [405, 1, 3], "15872": [406, 1, 3],
        }),
        (4096, 8192, {
            "288": [33, 1, 4], "352": [165, 0, 4], "384": [33, 3, 5], "416": [402, 5, 2], "480": [404, 5, 2],
            "576": [406, 7, 5], "704": [409, 5, 3], "768": [32, 5, 2], "832": [402, 1, 2], "896 8704": [403, 1, 3],
            "960 9216 10240 10752 12288 12800 13312": [404, 1, 3], "1024": [23, 5, 2], "1088": [405, 3, 5],
            "1216": [407, 1, 3], "1280 2560 3840": [248, 6, 5], "1344 6144": [408, 1, 3], "1408": [409, 3, 5],
            "1472 1536": [32, 5, 3], "1600": [184, 0, 3], "1664": [339, 3, 5], "1728 1856 1920 14336 14848": [29, 1, 3],
            "1792": [165, 2, 5], "3328": [197, 2, 5], "3584": [20, 2, 5], "5632": [189, 2, 5], "6656": [405, 1, 3],
            "7680": [127, 2, 2], "8192 15360 15872": [406, 1, 3], "9728": [30, 0, 3], "11264": [404, 3, 5], "13824": [493, 1, 2], "16384": [29, 3, 2],
        }),
        (8192, 4096, {
            "64": [27, 0, 4], "112": [398, 3, 5], "144": [399, 3, 5], "176": [401, 3, 5], "192": [33, 3, 5],
            "208": [402, 3, 5], "224": [403, 3, 5], "240": [404, 3, 5], "288 576 13824": [406, 1, 3],
            "416": [402, 1, 5], "480": [404, 1, 2], "640 1280 1856 1920 2560 12800": [29, 1, 3],
            "704 1408 6144": [409, 1, 3], "768": [20, 0, 3], "832": [402, 1, 2], "896": [403, 1, 3], "960": [159, 0, 2],
            "1024 4096": [197, 0, 2], "1088": [405, 1, 3], "1216": [407, 1, 3], "1344": [408, 1, 3],
            "1472": [336, 1, 2], "1664": [408, 3, 5], "1984 2048 3840 5632 7680 13312 15360 15872 16384": [184, 2, 5],
            "2816 4608": [189, 2, 5], "3072": [166, 0, 3], "3328 8704 9216 10240 14848": [20, 3, 5],
            "3584 7168 14336": [201, 2, 5], "5120": [460, 3, 5], "6656": [405, 1, 2], "8192": [197, 2, 5],
            "9728 10752": [20, 2, 5], "11264": [184, 0, 2], "11776": [184, 0, 5], "12288": [404, 1, 3],
        }),
    )],
    "hopper_bf16_splitk": [
        {"when": {"n": n, "k": k, "m_ge": lo, "m_le": hi}, "kernel": kernel, "split_k": split, "num_stages": stages}
        for n, k, lo, hi, kernel, split, stages in (
            (1024, 4096, 2, 8, "fused_reduce", 8, 3), (1024, 4096, 9, 32, "tma_split_reduce", 8, 4), (512, 8192, 2, 32, "tma_split_reduce", 16, 4),
            (2304, 8192, 2, 32, "tma_split_reduce", 8, 3), (8192, 1024, 9, 32, "tma_fused_reduce", 1, 4), (4096, 8192, 2, 16, "fused_reduce", 4, 3),
            (4096, 8192, 17, 32, "tma_split_reduce", 4, 3),
        )],
    "muse_spark_pool_rms_norm": [{"when": {"n": 4096, "m_ge": 1, "m_le": 256}, "num_warps": 4}],
}, "muse_spark_fp4_experts": {"muse_spark_fp4_experts": [
    {"when": {**_FP4_SHAPE, "m_ge": 4, "m_le": 8}, "kernel": "chunk", "rows": 8},
    {"when": {**_FP4_SHAPE, "m_ge": 9, "m_le": 32}, "kernel": "chunk", "rows": 16},
    {"when": {**_FP4_SHAPE, "m_ge": 33, "m_le": 127}, "kernel": "chunk", "rows": 32}, {"when": {**_FP4_SHAPE, "m_ge": 128, "m_le": 256}, "kernel": "chunk"},
    {"when": {**_FP4_SHAPE, "m_ge": 257, "m_le": 3072}, "kernel": "tile", "grid_cap": 0, "partial_tile_rule": 2, "dqf_up": 1},
    {"when": {**_FP4_SHAPE, "m_ge": 257}, "kernel": "tile", "grid_cap": 0, "partial_tile_rule": 2},
]}}
# fmt: on

_COMPARATORS = {
    "lt": operator.lt,
    "le": operator.le,
    "ge": operator.ge,
    "gt": operator.gt,
    "eq": operator.eq,
}


@lru_cache(maxsize=None)
def _hardware_key(device_index: int = 0) -> str | None:
    if not torch.cuda.is_available():
        return None
    return "_".join(torch.cuda.get_device_name(device_index).split())


def _make_predicate(when: dict) -> Callable[[dict], bool]:
    checks = []
    for field, expected in when.items():
        param, _, suffix = field.rpartition("_")
        if param and suffix in _COMPARATORS:
            checks.append((param, _COMPARATORS[suffix], expected))
        else:
            checks.append((field, operator.eq, expected))

    def predicate(shape: dict) -> bool:
        return all(p in shape and cmp(shape[p], exp) for p, cmp, exp in checks)

    return predicate


@lru_cache(maxsize=None)
def _load(hardware_key, config_dir=_CONFIG_DIR):
    if hardware_key is None:
        return {}
    path = config_dir / f"{hardware_key}.json"
    try:
        data = hardware_key == "NVIDIA_H200" and _H200.get(config_dir.name)
        data = data or json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    compiled: dict[str, list[tuple[Callable, dict]]] = {}
    for op_name, rules in data.items():
        if op_name == _METADATA_KEY:
            continue
        compiled[op_name] = [
            (
                _make_predicate(rule.get("when", {})),
                {k: v for k, v in rule.items() if k != "when"},
            )
            for rule in rules
        ]
    return compiled


def _resolve(
    hardware_key: str | None, op_name: str, defaults: dict, shape: dict
) -> dict:
    for predicate, config in _load(hardware_key).get(op_name, ()):
        if predicate(shape):
            return {**defaults, **config}
    return dict(defaults)


def resolve(op_name: str, defaults: dict, *, device_index: int = 0, **shape) -> dict:
    """First matching rule for this GPU + ``shape``, merged over ``defaults``."""
    return _resolve(_hardware_key(device_index), op_name, defaults, shape)


@lru_cache(maxsize=None)
def _rule_key(config_dir, hardware_key):
    if hardware_key == "NVIDIA_H200_NVL":
        if not (config_dir / f"{hardware_key}.json").exists():
            return "NVIDIA_H200"
    return hardware_key


def first_rule(config_dir, op_name, *, device_index=0, **shape):
    key = _rule_key(config_dir, _hardware_key(device_index))
    for predicate, config in _load(key, config_dir).get(op_name, ()):
        if predicate(shape):
            return config
    return None


def log_verdict(op, config_dir, reason=None, device_index=None, note=""):
    if device_index is None:
        device_index = torch.cuda.current_device() if torch.cuda.is_available() else 0
    _log_verdict_once(op, config_dir, reason, device_index, note)


@lru_cache(maxsize=None)
def _log_verdict_once(op, config_dir, reason, device_index, note):
    name, key = op.rpartition(".")[2], _hardware_key(device_index)
    rules, state = 0, "no CUDA device"
    if key is not None:
        rules = len(_load(_rule_key(config_dir, key), config_dir).get(name, ()))
        state = f"{rules} {name} rules"
    if reason is None and not rules:
        reason = f"no {name} rule for this GPU"
    verdict = "enabled" if reason is None else f"stock ({reason})"
    logger.info("%s on cuda:%s: %s; rule key %s: %s%s", op, device_index, verdict, key, state, note)


def deterministic_inference():
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)


def split_extra(config: dict, consumed: tuple[str, ...]) -> dict:
    """Config params not consumed positionally => extra Triton kwargs (drop None)."""
    return {k: v for k, v in config.items() if k not in consumed and v is not None}


def plain(t, dtype, shape=None, align=16):
    return (
        t is not None
        and t.is_cuda
        and t.dtype == dtype
        and (shape is None or tuple(t.shape) == tuple(shape))
        and t.is_contiguous()
        and not t.is_neg()
        and t.data_ptr() % align == 0
    )


def _bits(t):
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def same_bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def start_check(op, cases, got, want, device=None, same=same_bits, catch=()):
    try:
        for i, case in enumerate(cases):
            outs, refs = got(case), want(case)
            for out, ref in (zip(outs, refs) if isinstance(outs, (tuple, list)) else ((outs, refs),)):
                if not same(out, ref):
                    alike = out.shape == ref.shape and out.dtype == ref.dtype
                    n = int((_bits(out) != _bits(ref)).sum()) if alike else "shape"
                    return f"{case if isinstance(case, (int, str)) else f'case {i}'}: {n} outputs differ from stock"
    except catch as exc:
        if device is not None:
            torch.cuda.synchronize(device)
        return f"{op} check raised {type(exc).__name__}: {exc}"
    return None
