"""Bridge from Muse Spark's per-rank dense projections (qkv_gate, o, pooler, unpooler, router) to the register-fed GEMV kernels in .kernels.

Active on sm90 only (SGLANG_BF16_PROJ: 0 off, 1 on, 2 prepare only). The kernels read the model's own weights, so a layer keeps exactly one copy: the
small-batch routes below and the stock GEMMs that serve every other batch size (verify and prefill) use the same tensors. Anything that cannot be
proven at load time (a failed column check, an unexpected shape) leaves that layer on the stock path; at run time a shape without a route, or a
weight that is no longer the one that was checked, returns None and the caller runs the stock path. The router keeps its FP32 weight: m = 1 reads it
directly and the tail kernel splits it into BF16 hi + lo in registers, as the stock split GEMM does.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

logger = logging.getLogger(__name__)

SLICE_ROWS = 1024  # unpooler rows one TP8 rank owns at m <= 8
SHAPES = {
    "qkv_gate": (2304, 8192),
    "o": (8192, 1024),
    "pooler": (4096, 8192),
    "unpooler": (8192, 4096),
    "router": (256, 8192),
}
_ALL_LAYERS = tuple(SHAPES)


def _csv_ints(text: str) -> List[int]:
    return [int(t) for t in text.replace(";", ",").split(",") if t.strip()]


def _serving_ms() -> List[int]:
    spec = envs.SGLANG_BF16_PROJ_MS.get()
    return _csv_ints(spec) if spec else list(range(1, 33))  # decode batch sizes and the 8-token verify block


def _enabled_names() -> Tuple[str, ...]:
    spec = envs.SGLANG_BF16_PROJ_LAYERS.get()
    names = tuple(t.strip() for t in spec.split(",") if t.strip()) if spec else _ALL_LAYERS
    return tuple(n for n in names if n in SHAPES)


def _routes(kern, name: str, m: int, router_min_m: int) -> Optional[Tuple[str, int]]:
    """(kind, kernel instance) serving name at m tokens, or None for the stock path. The FP32 router keeps its exact stock path below
    router_min_m, except the m = 1 scalar kernel (exact FP32 products)."""
    if name == "router":
        if m == 1:
            return "scalar", 0
        return ("tail", 0) if max(router_min_m, kern.ROUTER_TAIL_MS[0]) <= m <= kern.ROUTER_TAIL_MS[1] else None
    for lo, hi, inst in kern.ROUTES.get(name, ()):
        if lo <= m <= hi:
            return "gemv", inst
    return None


class LayerProj:
    """The prepared state of one decoder layer: per (name, m) kernel routes over the layer's own weights."""

    def __init__(self, ext, kern, modules: Dict[str, torch.nn.Module], slice_row0: int):
        self.ext = ext
        self.kern = kern
        self.modules = modules
        self.slice_row0 = slice_row0
        self.ptr = {n: mod.weight.data_ptr() for n, mod in modules.items()}  # the weights the routes were checked against
        self.table: Dict[Tuple[str, int], Tuple[str, int]] = {}

    def weight_ptr(self, name: str) -> int:
        if name == "unpooler_slice":
            return self.ptr["unpooler"] + self.slice_row0 * SHAPES["unpooler"][1] * 2
        return self.ptr[name]

    def project(self, name: str, x: torch.Tensor) -> Optional[torch.Tensor]:
        """x @ W.T through a verified route, or None when the stock path has to run."""
        if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            return None
        route = self.table.get((name, x.shape[0]))
        base = "unpooler" if name == "unpooler_slice" else name
        if route is None or x.shape[1] != SHAPES[base][1] or x.data_ptr() % 16:
            return None  # a width the kernels were not built for would be read out of bounds
        if self.modules[base].weight.data_ptr() != self.ptr[base]:
            return None  # the weight was replaced after the check
        m = x.shape[0]
        n = SLICE_ROWS if name == "unpooler_slice" else SHAPES[name][0]
        out = torch.empty((m, n), device=x.device, dtype=torch.float32 if name == "router" else torch.bfloat16)
        rc = self.kern.launch(self.ext, route[0], self.weight_ptr(name), route[1], x, out, m)
        if rc:
            raise RuntimeError(f"bf16 projection launch failed: {name} m={m} rc={rc}")
        return out


class _ProjLinearMethod(UnquantizedLinearMethod):
    """Linear method for qkv_proj / o_proj: the kernel route first, the stock apply otherwise."""

    def __init__(self, proj: LayerProj, name: str):
        self._proj = proj
        self._name = name

    def apply(self, layer, x, bias=None):
        if bias is None:
            out = self._proj.project(self._name, x)
            if out is not None:
                return out
        return super().apply(layer, x, bias)


def _layer_modules(layer, moe_cls, names) -> Dict[str, torch.nn.Module]:
    """The modules whose weights have the shape and dtype the kernels expect."""
    attn, mlp = layer.self_attn, layer.mlp
    mods = {}
    if "qkv_gate" in names:
        mods["qkv_gate"] = attn.qkv_proj
    if "o" in names:
        mods["o"] = attn.o_proj
    if isinstance(mlp, moe_cls) and mlp.pre_expert_proj is not None:
        if "pooler" in names:
            mods["pooler"] = mlp.pre_expert_proj
        if "unpooler" in names:
            mods["unpooler"] = mlp.post_expert_proj
        if "router" in names:
            mods["router"] = mlp.gate
    for name, mod in list(mods.items()):
        w = mod.weight
        if tuple(w.shape) != SHAPES[name] or not w.is_contiguous() or w.dtype != (torch.float32 if name == "router" else torch.bfloat16):
            logger.warning("bf16-proj: layer weight %s has shape %s dtype %s, skipped", name, tuple(w.shape), w.dtype)
            del mods[name]
    return mods


def _prepare_layer(kern, mods, *, slice_row0, ms, router_min_m, check_stride) -> LayerProj:
    """Choose the route of every (projection, m) and check each kernel instance against the weights it will read."""
    ext = kern.extension()
    st = LayerProj(ext, kern, mods, slice_row0)
    exact = None
    if "router" in mods:
        r = mods["router"].weight.data
        exact = r.to(torch.bfloat16).float() + (r - r.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    names = [n for n in mods if n != "unpooler"]
    if "unpooler" in mods:
        names += ["unpooler"] + (["unpooler_slice"] if slice_row0 >= 0 else [])
    for name in names:
        base = "unpooler" if name == "unpooler_slice" else name
        groups: Dict[Tuple[str, int], List[int]] = {}
        for m in ms:
            route = _routes(kern, name, m, router_min_m)
            if route is not None:
                groups.setdefault(route, []).append(m)
        w = mods[base].weight.data
        for (kind, inst), mset in groups.items():
            if name == "unpooler_slice":
                want = w[slice_row0 : slice_row0 + SLICE_ROWS]
            else:
                want = exact if kind == "tail" else w
            ptr = st.weight_ptr(name)
            top, bottom = max(mset), min(mset)
            try:
                bad = kern.column_mismatches(ext, kind, ptr, inst, want, top, check_stride)
                if bottom < top:
                    bad = bad or kern.column_mismatches(ext, kind, ptr, inst, want, bottom, 97)
            except Exception as e:  # a route the hardware or the library refuses is dropped, not trusted
                logger.warning("bf16-proj: %s %s inst %d failed: %s", name, kind, inst, e)
                continue
            if bad:
                logger.warning("bf16-proj: %s %s inst %d column mismatches=%s, stock path", name, kind, inst, bad)
                continue
            for m in mset:
                st.table[(name, m)] = (kind, inst)
    return st


def _install_hooks(layer, moe_cls, proj: LayerProj) -> None:
    attn, mlp = layer.self_attn, layer.mlp
    if any(k[0] == "qkv_gate" for k in proj.table):
        attn.qkv_proj.quant_method = _ProjLinearMethod(proj, "qkv_gate")
    if any(k[0] == "o" for k in proj.table):
        attn.o_proj.quant_method = _ProjLinearMethod(proj, "o")
    if isinstance(mlp, moe_cls):
        mlp.bf16_proj = proj


@torch.no_grad()
def install_bf16_proj(model, moe_cls) -> Optional[List[LayerProj]]:
    """Check every decoder layer and hook the routes in; returns the states, or None on the stock path. No weight is copied."""
    mode = envs.SGLANG_BF16_PROJ.get()
    if mode == 0:
        return None
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        logger.info("bf16-proj: not an sm90 device, stock fallback (nothing prepared)")
        return None
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers.muse_spark.dense_proj import kernels as kern

    tp = get_tp_group()
    names, ms = _enabled_names(), _serving_ms()
    slice_row0 = tp.rank_in_group * SLICE_ROWS if tp.world_size == 8 else -1  # the m <= 8 unpooler slice needs the TP8 row split
    stride = max(1, envs.SGLANG_BF16_PROJ_CHECK_STRIDE.get())
    states, t0 = [], time.time()
    for idx, layer in enumerate(model.model.language_model.layers):
        mods = _layer_modules(layer, moe_cls, names)
        if not mods:
            continue
        try:
            proj = _prepare_layer(
                kern, mods, slice_row0=slice_row0, ms=ms, router_min_m=envs.SGLANG_BF16_PROJ_ROUTER_MIN_M.get(),
                check_stride=1 if not states else stride,
            )
        except Exception as e:
            logger.warning("bf16-proj: prepare failed on layer %d (%s), remaining layers stay stock", idx, e)
            break
        states.append(proj)
        if mode == 1:
            _install_hooks(layer, moe_cls, proj)
    torch.cuda.synchronize()
    logger.info("bf16-proj: %d layers checked in %.1fs, no extra weight memory, mode=%d (%s)", len(states), time.time() - t0, mode,
                "hooks on" if mode == 1 else "dry run, hooks off")
    return states
