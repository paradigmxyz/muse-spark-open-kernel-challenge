"""OKC routed-experts kernel (okc_moe_src.py) for Muse Spark's NVFP4 experts on Hopper: expert GEMMs, SiLU, post-expert norm and top-k sum in one persistent kernel on a repacked stage image (the only weight copy)."""

from __future__ import annotations

import fcntl
import hashlib
import os
import threading

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import okc_moe_place, okc_moe_src as src, okc_moe_whole
from sglang.srt.runtime_context import get_flags

logger = logging.getLogger(__name__)

HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
_BUILDS = ("main_base", "b4", "main", "wide") + ("whole",) * bool(okc_moe_whole.rows())
_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
_TWIN_SIZES = {"b4": (1, 8, 9, 24, 32), "main": (33, 64, 128, 384), "wide": (385, 512, 768, 896)}
WIDE_MAX_TOKENS = min(envs.SGLANG_OPT_MUSE_MOE_WIDE_TOKENS.get(), 1152) or 896
_TWIN_SIZES["wide"] += (WIDE_MAX_TOKENS,) * (WIDE_MAX_TOKENS > 896)
_WIDE_HUNKS = (("constexpr int MMAX = 384, EMAX = MMAX * 8", f"constexpr int MMAX = {WIDE_MAX_TOKENS}, EMAX = MMAX * 8"),
    ("MF_XRS = 96, MF_DA = 384, MF_INTS = 4096", f"MF_XRS = {-(-(40 + WIDE_MAX_TOKENS // 8) // 32) * 32}, MF_DA = 512, MF_INTS = 8192"),
    ("#define OKC_WGSNX 3", "#define OKC_WGSNX 2"))
_COUNT_HUNKS = (("int M, lo, nloc;\n", "int M, lo, nloc;\nint* ecnt;\n"),
    ("S.off[lane] = off;\n", "S.off[lane] = off;\nif (p.ecnt && blockIdx.x == 0 && tot) atomicAdd(p.ecnt + lane, 64 + tot);\n"),
    ('"local expert range");\n', '"local expert range");\nif (w.size() > 14) p.ecnt = w[14].data_ptr<int>();\n'))
_REF_TOL = 2e-2
PREFILL_MIN_TOKENS = WIDE_MAX_TOKENS + 1 if WIDE_MAX_TOKENS > 896 else 896
_PREFILL_CHECK_TOKENS = (896, 1040, 2048, 8704)
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_mods = {}
_scratch = {}
_lock = threading.Lock()


def supported(hidden_size: int, intermediate_size: int, top_k: int, num_local_experts: int) -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    return (hidden_size, intermediate_size, top_k, num_local_experts) == (HIDDEN, INTERMEDIATE, TOP_K, LOCAL_EXPERTS)


def _source(key: str) -> str:
    if key == "main_base":
        return _base()
    if key == "wide":
        s = _source("main")
        for old, new in _WIDE_HUNKS:
            s = src._hunk(s, old, new)
        return s
    s = _base()
    for old, new in src.MOE_BUILD_HUNKS[key]:
        s = src._hunk(s, old, new)
    return src._moe_gx(s)


def _base() -> str:
    s = src.MOE_CUDA_SRC
    for old, new in _COUNT_HUNKS if envs.SGLANG_OPT_MUSE_MOE_PLACEMENT.get() else ():
        s = src._hunk(s, old, new)
    return s


def _defines(key: str, sc6: bool) -> tuple:
    d = src.MOE_WGS_DEFINES
    if key == "b4":
        d = d + ("-DOKC_B4FIN=1",)
    d = d + src.MOE_PRMT_DEFINES + (src.MOE_SC6_DEFINES if sc6 else ())
    return d + (src.MOE_MAIN_EXTRA if key in ("main", "wide") else ())


def _load_locked(prefix: str, cpp: str, cuda: str | None, functions: list, flags: list, **kwargs):
    from torch.utils.cpp_extension import get_default_build_root, load_inline

    tag = hashlib.md5((cpp + (cuda or "") + repr(flags) + (repr(sorted(kwargs.items())) if kwargs else "")).encode()).hexdigest()
    name = f"{prefix}_{tag[:16]}"
    lock_dir = get_default_build_root()
    os.makedirs(lock_dir, mode=0o700, exist_ok=True)
    fd = os.open(os.path.join(lock_dir, name + ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return load_inline(name=name, cpp_sources=cpp, cuda_sources=cuda, functions=functions, extra_cuda_cflags=flags, verbose=False, **kwargs)
    finally:
        os.close(fd)


def _compile(key: str, sc6: bool):
    if key == "whole":
        return okc_moe_whole.compile(sc6, okc_moe_whole.rows()[1])
    flags = _FLAGS + list(_defines(key, sc6))
    mod = _load_locked("okc_moe_v2", src.MOE_CPP_SRC, _source(key), ["okc_run", "okc_set_pdl"], flags)
    mod.okc_set_pdl(1)
    return mod


def _modules(sc6: bool) -> dict:
    with _lock:
        todo = [k for k in _BUILDS if (k, sc6) not in _mods]
        built = {}

        def run(key):
            try:
                built[key] = _compile(key, sc6)
            except Exception as e:
                built[key] = e

        threads = [threading.Thread(target=run, args=(k,)) for k in todo]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for key in todo:
            if isinstance(built[key], Exception):
                if key not in ("wide", "whole"):
                    raise built[key]
                logger.warning("OKC MoE: build %s failed (%s); its calls stay on the other kernels", key, built[key])
                built[key] = None
            _mods[(key, sc6)] = built[key]
        return {k: _mods[(k, sc6)] for k in _BUILDS}


def _shared_scratch(dev: torch.device, wide: bool = False) -> list:
    key = (str(dev), wide)
    if key not in _scratch:
        if wide:
            e = WIDE_MAX_TOKENS * TOP_K
            xr = e + 8 * (32 + e // 32 + 8)
            sizes = ((8 + 1024 + e + 8192, torch.int32), (e + e * HIDDEN + src.WGS_FIXF, torch.float32))
            _scratch[key] = [torch.zeros(n, dtype=t, device=dev) for n, t in sizes]
            _scratch[key].append(src._df_inter(torch.zeros((e + 2 * xr) * HIDDEN, dtype=torch.bfloat16, device=dev)))
        else:
            _scratch[key] = src._ma_make_scratch(dev)
    return _scratch[key]


def _twin_err(st: dict, cand, ref, sizes: tuple, scratch: list | None = None) -> float:
    err = 0.0
    dev = st["w"][12].device
    for t in sizes:
        for seed in (4243, 4244):
            x, ids, tw = src._mf_gen_input(t, seed + t, dev)
            outs = []
            for mod, sc in ((ref, None), (cand, scratch)):
                o = torch.empty((t, HIDDEN), dtype=torch.bfloat16, device=dev)
                n = 1 if sc else -(-t // src._MA_MMAX)
                for i in range(n):
                    r = slice(i * t // n, (i + 1) * t // n)
                    mod.okc_run(st["w"], sc or st["scratch"], x[r], ids[r], tw[r], o[r], 0, 32, st["nsm"])
                outs.append(o.float())
            torch.cuda.synchronize()
            diff, peak = (outs[1] - outs[0]).abs().max(), outs[0].abs().max()
            if not bool(torch.isfinite(diff) & torch.isfinite(peak)):
                return float("inf")
            err = max(err, float(diff) / max(float(peak), 1e-6))
    return err


def _dequant(codes: torch.Tensor, sf: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1, dtype=torch.float32, device=codes.device)
    c = codes.view(torch.uint8).long()
    v = torch.stack((lut[c & 15], lut[c >> 4]), -1).reshape(c.shape[0], -1)
    return (v.view(v.shape[0], -1, 16) * (sf.float() * gs)[..., None]).reshape(v.shape)


def _ref_err(st: dict, mod, w13, w13_sf, gs13, w2, w2_sf, gs2) -> float:
    dev = w13.device
    x, ids, tw = src._mf_gen_input(8, 4247, dev)
    out = torch.empty((8, HIDDEN), dtype=torch.bfloat16, device=dev)
    mod.okc_run(st["w"], st["scratch"], x, ids, tw, out, 0, LOCAL_EXPERTS, st["nsm"])
    norm_w = 1.0 + st["w"][7].float()
    ref = torch.zeros(8, HIDDEN, dtype=torch.float32, device=dev)
    for e in ids[ids < LOCAL_EXPERTS].unique().tolist():
        t, k = (ids == e).nonzero(as_tuple=True)
        h = x[t].float() @ _dequant(w13[e], w13_sf[e], gs13[e]).T
        h = torch.nn.functional.silu(h[:, :INTERMEDIATE]) * h[:, INTERMEDIATE:]
        y = (h @ _dequant(w2[e], w2_sf[e], gs2[e]).T) * norm_w
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        ref.index_add_(0, t, y * tw[t, k, None])
    err = (out.float() - ref).norm() / ref.norm()
    return float(err) if bool(torch.isfinite(err)) else float("inf")


@torch.no_grad()
def pack(w13: torch.Tensor, w13_sf: torch.Tensor, w13_gs: torch.Tensor, w2: torch.Tensor, w2_sf: torch.Tensor,
    w2_gs: torch.Tensor, post_norm_w: torch.Tensor, local_start: int,
) -> dict:
    if not src._ma_scales_prmt_exact(w13_sf, w2_sf):
        raise ValueError("block-scale bytes outside 0x08..0x7E")
    sc6 = bool(src._sc6_ok(w13_sf, w2_sf))
    mods = _modules(sc6)
    dev = w13.device
    rb = torch.arange(INTERMEDIATE // 8, device=dev)
    g = torch.arange(8, device=dev)
    rows13 = torch.stack((8 * rb[:, None] + g[None, :], INTERMEDIATE + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rows13 = src._kperm_rows(rows13)
    rows2 = torch.arange(HIDDEN, device=dev)
    image13 = torch.cat([src._wgs_copy(w13[e].view(torch.uint8), w13_sf[e], rows13, sc6) for e in range(LOCAL_EXPERTS)])
    image2 = torch.cat([src._wgs_copy(w2[e].view(torch.uint8), w2_sf[e], rows2, sc6) for e in range(LOCAL_EXPERTS)])
    pw = ((post_norm_w.float() + 1.0).to(torch.bfloat16).float() - 1.0).to(torch.bfloat16)
    none = torch.empty(0, dtype=torch.int32, device=dev)
    w = [none, none, w13_gs.float().contiguous().clone(), none, none]
    w += [w2_gs.float().contiguous().clone(), none, pw.contiguous(), none, none, none, none]
    w += [image13, image2]
    st = {"w": w, "scratch": _shared_scratch(dev), "nsm": torch.cuda.get_device_properties(dev).multi_processor_count, "lo": int(local_start)}
    gs13, gs2 = w[2], w[5]
    err = _ref_err(st, mods["main_base"], w13, w13_sf, gs13, w2, w2_sf, gs2)
    if not err <= _REF_TOL:
        raise ValueError(f"MoE v2 differs from the fp32 reference by {err:.3g}")
    use = {"main_base": mods["main_base"]}
    for key in ("b4", "main"):
        err = _twin_err(st, mods[key], mods["main_base"], _TWIN_SIZES[key])
        use[key] = mods[key] if err <= src.MOE_TWIN_TOL else mods["main_base"]
        if use[key] is not mods[key]:
            logger.warning("OKC MoE: build %s differs from main_base by %.3g on this layer; using main_base", key, err)
    st["mods"] = use
    st["wide"] = None
    try:
        if mods["wide"] is not None:
            wide = _shared_scratch(dev, True)
            err = _twin_err(st, mods["wide"], mods["main_base"], _TWIN_SIZES["wide"], wide)
            if err <= src.MOE_TWIN_TOL:
                st["wide"] = (mods["wide"], wide)
            else:
                logger.warning("OKC MoE: build wide differs from main_base by %.3g on this layer; %d-token calls stay", err, src._MA_MMAX)
    except Exception:
        logger.exception("OKC MoE: build wide unusable on this layer; %d-token calls stay", src._MA_MMAX)
    st.update(sc6=sc6, ls=torch.tensor([int(local_start)], dtype=torch.int32, device=dev), gs13x=gs13 * 2048.0, gs2x=gs2 * 2048.0,
        none=torch.empty(0, dtype=torch.float32, device=dev),
        rep=None,
    )
    _check_prefill(st)
    st["whole"] = okc_moe_whole.make(st, mods["whole"], mods["main_base"], sc6) if mods.get("whole") else None
    if envs.SGLANG_OPT_MUSE_MOE_PLACEMENT.get() and not get_flags().dp.enabled:
        w.append(torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=dev))
        st["map"] = torch.arange(256, dtype=torch.int32, device=dev)
        okc_moe_place.LAYERS.append(st)
    return st


def _check_prefill(st: dict) -> None:
    from sglang.srt.layers import okc_moe_prefill

    errs = []
    for T in _PREFILL_CHECK_TOKENS:
        x, ids, tw = src._mf_gen_input(T, 4249, st["w"][12].device)
        ids = (ids + st["lo"]) % 256
        ref = _forward_decode(x, ids, tw, st).float()
        got = okc_moe_prefill.forward(x, ids, tw, st).float()
        errs.append(float((got - ref).norm() / ref.norm()))
    if not all(e <= _REF_TOL for e in errs):
        raise ValueError(f"MoE v2 prefill kernel differs from the decode kernel by {errs}")


def _build_for(num_tokens: int) -> str:
    return "b4" if num_tokens <= 32 else "main"


@torch.no_grad()
def forward(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, st: dict, *, out: torch.Tensor | None = None) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        raise TypeError(f"MoE v2 takes bf16 activations, got {x.dtype}")
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    w = topk_weights.to(torch.float32).contiguous()
    if (wh := st.get("whole")) and wh[0] <= x.shape[0] <= wh[1]:
        return okc_moe_whole.run(x, ids, w, st, out)
    if x.shape[0] >= (PREFILL_MIN_TOKENS if st.get("wide") else 896):
        from sglang.srt.layers import okc_moe_prefill

        got = okc_moe_prefill.forward(x, ids, w, st)
        return got if out is None else out.copy_(got)
    return _forward_decode(x, ids, w, st, out)


def _forward_decode(x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, st: dict, out: torch.Tensor | None = None) -> torch.Tensor:
    T = x.shape[0]
    if out is None:
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=x.device)
    elif out.shape != (T, HIDDEN) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError(f"out must be contiguous bf16 {(T, HIDDEN)}, got {out.dtype} {tuple(out.shape)}")
    if T == 0:
        return out
    if src._MA_MMAX < T <= WIDE_MAX_TOKENS and st.get("wide"):
        mod, scratch = st["wide"]
        mod.okc_run(st["w"], scratch, x, ids, w, out, st["lo"], LOCAL_EXPERTS, st["nsm"])
        return out
    n = -(-T // src._MA_MMAX)
    for i in range(n):
        m0, m1 = i * T // n, (i + 1) * T // n
        st["mods"][_build_for(m1 - m0)].okc_run(st["w"], st["scratch"], x[m0:m1], ids[m0:m1], w[m0:m1], out[m0:m1], st["lo"], LOCAL_EXPERTS, st["nsm"])
    return out
